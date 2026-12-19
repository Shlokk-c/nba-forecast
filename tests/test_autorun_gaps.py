"""A lock run's gaps when a game tips while the models run (autorun.save_with_report): the
model that hadn't saved that game yet is charged with it, the run's end record keeps each
model's newest lock time, and an error in either extra never costs the run its save.

Uses test_autorun's fakes (Steps for one try, its small database), as test_display uses
test_dashboard's. Nothing here downloads or shows a notification.
"""

import sqlite3

import pytest
from test_autorun import (D, JOB_ON, add_prediction, at, cfg, chicago, day_state, ended, game,  # noqa: F401
                          slate, steps)

from nbaforecast import autorun, autorun_entry, autorun_status, forecast

FIRST_TIP = at("2026-12-04T00:30Z")   # tonight's 7:30 PM ET game; the other tips at 8:00


def lock_open_games(conn, model, now):
    """Save `model`'s forecast for D's games still to tip at `now`, locked at `now`."""
    rows = conn.execute("SELECT game_id FROM games WHERE game_date = ? AND status = 'scheduled' AND tip_utc > ?",
                        (D.isoformat(), autorun.stamp(now))).fetchall()
    for (game_id,) in rows:
        add_prediction(conn, game_id, D.isoformat(), model, locked=autorun.stamp(now))
    conn.commit()
    return len(rows)


@pytest.fixture
def late_margin2(steps, monkeypatch):
    """Dec 13's run: elo and margin lock at 5:30 PM CST, the Mac sleeps while margin2 builds,
    and margin2 locks at 6:35 PM CST, after the 7:30 PM ET game tipped."""
    def run_and_lock(conn, cfg, *, lock=True, status=None, day=None):
        steps.calls.append("models")
        saved = {model: lock_open_games(conn, model, steps.now) for model in ("elo", "margin")}
        steps.now = at("2026-12-04T00:35Z")
        saved["margin2"] = lock_open_games(conn, "margin2", steps.now)
        return forecast.Models({name: None for name in saved}), saved

    monkeypatch.setattr(forecast, "run_and_lock", run_and_lock)
    return steps


def finish(steps, monkeypatch):
    """Finish the try as the check does after the child exits: the end record and any notices.
    Returns the notices sent and the end record."""
    sent = []
    monkeypatch.setattr(autorun_entry, "notify", lambda title, text: sent.append(text) or True)
    p = autorun.paths(steps.cfg)
    decision = autorun.Decision("lock", "2 open; first tip 7:30 PM ET; lock run 1 of 4", FIRST_TIP)
    autorun.finish_try(steps.cfg, p, D, decision, "r1", "abc123", autorun.read_result(p, "r1", D, 0))
    (end,) = [r for r in autorun_entry.read_records(p.runs) if r["event"] == "end"]
    return sent, end


def test_a_model_that_saves_after_a_tip_is_charged_with_that_game(late_margin2, monkeypatch):
    out = late_margin2.attempt()
    assert (out.outcome, out.detail) == ("saved", "elo 2, margin 2, margin2 1")
    assert out.gaps == {"elo": 0, "margin": 0, "margin2": 1} and out.tipped == {"margin2": 1}
    assert out.locked_at == {"elo": "2026-12-03T23:30:00Z", "margin": "2026-12-03T23:30:00Z",
                             "margin2": "2026-12-04T00:35:00Z"}
    sent, end = finish(late_margin2, monkeypatch)
    assert sent == ["Dec 3 saved, but margin2 missed 1 game(s) (finished after they tipped)."]
    assert (end["outcome"], end["gaps"], end["tipped"]) == ("saved", out.gaps, {"margin2": 1})
    assert end["locked_at"] == out.locked_at
    monkeypatch.setattr(autorun, "git_check", lambda root: "")
    assert autorun_status.status_lines(late_margin2.cfg, now=late_margin2.now, job=JOB_ON)   # the new keys read fine


def test_a_clean_save_still_sends_nothing(steps, monkeypatch):
    out = steps.attempt()   # every model saves both games at 5:30 PM CST
    assert out.gaps == {"elo": 0, "margin": 0, "margin2": 0} and out.tipped == {}
    sent, end = finish(steps, monkeypatch)
    assert sent == [] and (end["outcome"], end["tipped"]) == ("saved", {})
    assert end["locked_at"] == {"elo": "2026-12-03T23:31:00Z", "margin": "2026-12-03T23:31:00Z",
                                "margin2": "2026-12-03T23:31:00Z"}


def counted_only_without_to_tip(state, now, names, to_tip=None):
    if to_tip is not None:
        raise ValueError("bad state")
    return REAL_MISSING(state, now, names)


REAL_MISSING = autorun.missing_by_model


@pytest.mark.parametrize("seam, fake, line, gaps, tipped, locked", [
    ("ids_still_to_tip", None, "Couldn't list the games still to tip (RuntimeError: boom); going on without it.",
     {"elo": 0, "margin": 0, "margin2": 0}, {}, 3),
    ("missing_by_model", counted_only_without_to_tip,
     "Couldn't count the games that tipped during the run (ValueError: bad state); going on without it.",
     {"elo": 0, "margin": 0, "margin2": 0}, {}, 3),
    ("newest_locks", None,
     "Couldn't read the lock times (OperationalError: database is locked); going on without it.",
     {"elo": 0, "margin": 0, "margin2": 1}, {"margin2": 1}, 0),
])
def test_an_error_in_the_extra_counts_leaves_the_save_standing(seam, fake, line, gaps, tipped, locked, late_margin2,
                                                                monkeypatch):
    error = sqlite3.OperationalError("database is locked") if seam == "newest_locks" else RuntimeError("boom")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(autorun, seam, fake or fail)
    out = late_margin2.attempt()
    assert (out.outcome, out.detail) == ("saved", "elo 2, margin 2, margin2 1")   # not crashed, not db_locked
    assert line in late_margin2.lines
    assert (out.gaps, out.tipped, len(out.locked_at)) == (gaps, tipped, locked)
    sent, end = finish(late_margin2, monkeypatch)
    assert end["outcome"] == "saved" and not any("aren't saved" in text for text in sent)


def test_missing_by_model_counts_the_games_still_to_tip_when_the_models_started():
    state = day_state("2026-12-03", game("1", "2026-12-04T00:30Z", ("elo", "margin")),
                      game("2", "2026-12-04T01:00Z", ("elo", "margin", "margin2")), game("3", "2026-12-04T03:00Z"),
                      game("4", "2026-12-03T23:00Z"))   # tipped before the run: never counted
    now, names = at("2026-12-04T00:35Z"), ["elo", "margin", "margin2"]
    assert autorun.missing_by_model(state, now, names) == {"elo": 1, "margin": 1, "margin2": 1}
    assert autorun.missing_by_model(state, now, names, {"1", "2", "3"}) == {"elo": 1, "margin": 1, "margin2": 2}


@pytest.mark.parametrize("gaps, tipped, skipped, notice", [
    ({"margin2": 2}, {"margin2": 2}, {}, "Dec 3 saved, but margin2 missed 2 game(s) (finished after they tipped)."),
    ({"margin2": 3}, {"margin2": 1}, {}, "Dec 3 saved, but margin2 missed 3 game(s) (finished after 1 of them tipped)."),
    ({"margin2": 2}, {"margin2": 1}, {"margin2": "not locked: OperationalError: database is locked"},
     "Dec 3 saved, but margin2 missed 2 game(s) (not locked: OperationalError: database is locked)."),
    ({"elo": 1, "margin": 1, "margin2": 0}, {"elo": 1, "margin": 1}, {},       # every model that missed games
     "Dec 3 saved, but elo and margin missed 1 game(s) (finished after they tipped)."),
    ({"elo": 1, "margin": 1, "margin2": 3}, {"elo": 1, "margin": 1, "margin2": 1}, {},
     "Dec 3 saved, but elo and margin missed 1 game(s) (finished after they tipped) · margin2 missed 3 game(s) "
     "(finished after 1 of them tipped)."),
    ({"margin2": 2}, None, {}, "Dec 3 saved, but margin2 missed 2 game(s)."),    # a record from before this change
])
def test_the_warning_says_which_models_missed_games_and_why(gaps, tipped, skipped, notice, cfg):
    end = ended("saved", gaps=gaps, skipped=skipped, report_current=True)
    if tipped is not None:
        end["tipped"] = tipped
    assert autorun.saved_warning(cfg, D, end) == notice
