"""Runs the sleeping Mac broke, counted and reported honestly. On Dec 17, 2026 the lid was closed
on battery all evening: one run waited while the two 7:00 PM ET games tipped and recorded a quiet
'not_open_yet', and the next ran the models while the 9:00 PM ET game tipped and recorded 'saved
(elo 0, margin 0, margin2 0)', with a notice that only margin2 had missed a game.

Here on the test slate (Dec 3: games at 7:30, 8:00 and, added here, 10:00 PM ET). Uses
test_autorun's fakes, as test_autorun_gaps does. Nothing here downloads or shows a notification.
"""

import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import timedelta

import pytest
from test_autorun import (D, JOB_ON, SETTINGS, add_game, add_prediction, at, cfg, check, chicago, day_state,  # noqa: F401
                          ended, game, slate, steps, tried)

from nbaforecast import autorun, autorun_entry, autorun_status, forecast
from nbaforecast.autorun import Try

LATE_TIP = "2026-12-04T03:00:00Z"   # 10:00 PM ET
RUN_1 = "20261203T233000Z-101"       # started 5:30 PM CST
RUN_2 = "20261204T020000Z-102"       # started 8:00 PM CST


@pytest.fixture
def evening(steps, monkeypatch):
    """The slate with a third game at 10:00 PM ET, and notices caught."""
    with closing(sqlite3.connect(steps.cfg.database)) as conn:
        add_game(conn, "0022600103", D.isoformat(), LATE_TIP)
        conn.commit()
    steps.sent = []
    monkeypatch.setattr(autorun_entry, "notify", lambda title, text: steps.sent.append(text) or True)
    return steps


def slow_models(steps, monkeypatch, until):
    """The models run while the Mac sleeps: by the time they save, it is `until`."""
    def run_and_lock(conn, cfg, *, lock=True, status=None, day=None):
        steps.calls.append("models")
        steps.now = at(until)
        saved = {}
        for model in ("elo", "margin", "margin2"):
            rows = conn.execute("SELECT game_id FROM games WHERE game_date = ? AND tip_utc > ?",
                                (D.isoformat(), autorun.stamp(steps.now))).fetchall()
            for (game_id,) in rows:
                add_prediction(conn, game_id, D.isoformat(), model, autorun.stamp(steps.now))
            saved[model] = len(rows)
        conn.commit()
        return forecast.Models({name: None for name in saved}), saved

    monkeypatch.setattr(forecast, "run_and_lock", run_and_lock)


def add_backups(conn, game_ids, models=("elo", "margin", "margin2")):
    """The noon backup's rows for `game_ids`, for each of `models`."""
    for game_id in game_ids:
        for model in models:
            conn.execute(f"INSERT INTO {forecast.BACKUP_TABLE} (game_id, model, locked_at_utc, game_date, "
                         "home_team_id, away_team_id, home_prob, home_margin, settings) VALUES "
                         "(?, ?, '2026-12-03T17:01:00Z', ?, 1, 2, 0.5, 0.0, '{}')", (game_id, model, D.isoformat()))


def finish(steps, run_id, slept=None):
    """What the check does once the child exits: the start record it wrote first, then the end
    record and the notices. Returns the end record."""
    p = autorun.paths(steps.cfg)
    autorun_entry.append_record(p.runs, {"event": "start", "run_id": run_id, "day": D.isoformat(), "kind": "lock",
                                         "at": autorun.stamp(autorun.run_began(run_id))})
    result = autorun.read_result(p, run_id, D, 0)
    decision = autorun.Decision("lock", "3 open", at("2026-12-04T00:30Z"))
    autorun.finish_try(steps.cfg, p, D, decision, run_id, "abc123", {**result, **({"slept": slept} if slept else {})})
    return [r for r in autorun_entry.read_records(p.runs) if r["event"] == "end"][-1]


def test_games_that_tip_while_a_run_waits_are_its_gaps_and_its_outcome_says_so(evening):
    # Run 1 starts at 6:30 PM ET; the Mac sleeps, and the child gets to its window check at 8:05 PM ET:
    # both early games have tipped, and the 10:00 PM game's window opens at 9:00.
    evening.now = at("2026-12-04T01:05Z")
    out = evening.attempt(run_id=RUN_1)
    assert out.outcome == "tipped" and evening.calls == []
    assert out.detail == ("2 games from 7:30 PM ET (6:30 PM CST) tipped before this run could save them; saving starts at "
                          "9:00 PM ET (8:00 PM CST)")
    assert out.gaps == out.tipped == {"elo": 2, "margin": 2, "margin2": 2}
    end = finish(evening, RUN_1, slept=94)
    assert (end["outcome"], end["gaps"], end["slept"]) == ("tipped", out.gaps, 94)
    assert evening.sent == ["Dec 3: nothing saved: 2 games from 7:30 PM ET (6:30 PM CST) tipped before the run could save them (the "
                            "Mac slept 94 of the run's 95 minutes). Next try 8:00 PM CST. To be sure, run nba update "
                            "before 9:00 PM CST."]


def test_a_run_whose_models_finish_after_the_last_tip_saved_nothing(evening, monkeypatch):
    evening.now, evening.report_at = at("2026-12-04T02:00Z"), "2026-12-04T01:45:00Z"
    with closing(sqlite3.connect(evening.cfg.database)) as conn:   # the early games tipped long ago, unsaved
        conn.execute("UPDATE games SET status = 'final' WHERE tip_utc < ?", (LATE_TIP,))
        conn.commit()
    slow_models(evening, monkeypatch, "2026-12-04T03:05Z")
    out = evening.attempt(run_id=RUN_2)
    assert (out.outcome, out.detail) == ("tipped", "the game at 10:00 PM ET (9:00 PM CST) tipped before the models finished; nothing saved")
    assert out.saved == {"elo": 0, "margin": 0, "margin2": 0}
    assert out.gaps == out.tipped == {"elo": 1, "margin": 1, "margin2": 1}   # the early games were never this run's
    end = finish(evening, RUN_2, slept=64)
    assert evening.sent == ["Dec 3: nothing saved: the game at 10:00 PM ET (9:00 PM CST) tipped before the models finished (the Mac "
                            "slept 64 of the run's 65 minutes)."]
    assert (end["outcome"], end["slept"]) == ("tipped", 64)


def test_one_missed_notice_a_day_however_many_runs_lose_games(evening, monkeypatch):
    evening.now = at("2026-12-04T01:05Z")
    evening.attempt(run_id=RUN_1)
    finish(evening, RUN_1, slept=94)
    evening.now, evening.report_at = at("2026-12-04T02:00Z"), "2026-12-04T01:45:00Z"
    slow_models(evening, monkeypatch, "2026-12-04T03:05Z")
    evening.attempt(run_id=RUN_2)
    finish(evening, RUN_2, slept=64)
    assert len(evening.sent) == 1 and evening.sent[0].startswith("Dec 3: nothing saved: 2 games from 7:30 PM ET (6:30 PM CST)")
    p = autorun.paths(evening.cfg)
    assert [r["outcome"] for r in autorun_entry.read_records(p.runs) if r["event"] == "end"] == ["tipped", "tipped"]


def test_a_save_that_lost_a_game_for_every_model_names_them_all(evening, monkeypatch):
    # The models finish at 8:05 PM ET: the 7:30 and 8:00 games tipped, the 10:00 PM game is saved.
    evening.report_at = "2026-12-03T23:15:00Z"
    slow_models(evening, monkeypatch, "2026-12-04T01:05Z")
    out = evening.attempt(run_id=RUN_1)
    assert (out.outcome, out.detail) == ("saved", "elo 1, margin 1, margin2 1")
    assert out.gaps == out.tipped == {"elo": 2, "margin": 2, "margin2": 2}
    finish(evening, RUN_1, slept=94)
    assert evening.sent == ["Dec 3 saved, but elo, margin and margin2 missed 2 game(s) (finished after they tipped). "
                            "The Mac slept 94 of the run's 95 minutes."]


def test_the_missed_notice_says_the_backup_has_every_models_lost_games(evening, monkeypatch):
    # Dec 20, 2026 in small: the Mac sleeps in the 6:30 PM ET lock run. elo and margin save at 7:45, after the 7:30
    # game tipped, and margin2 at 8:05, after the 8:00 one too. The noon backup has both games for every model.
    with closing(sqlite3.connect(evening.cfg.database)) as conn:
        add_backups(conn, ("0022600101", "0022600102"))
        conn.commit()
    evening.report_at = "2026-12-03T23:15:00Z"

    def run_and_lock(conn, cfg, *, lock=True, status=None, day=None):
        evening.calls.append("models")
        saved = {}
        for model, until in (("elo", "2026-12-04T00:45Z"), ("margin", "2026-12-04T00:45Z"),
                             ("margin2", "2026-12-04T01:05Z")):
            evening.now = at(until)
            rows = conn.execute("SELECT game_id FROM games WHERE game_date = ? AND tip_utc > ?",
                                (D.isoformat(), autorun.stamp(evening.now))).fetchall()
            for (game_id,) in rows:
                add_prediction(conn, game_id, D.isoformat(), model, autorun.stamp(evening.now))
            saved[model] = len(rows)
        conn.commit()
        return forecast.Models({name: None for name in saved}), saved

    monkeypatch.setattr(forecast, "run_and_lock", run_and_lock)
    out = evening.attempt(run_id=RUN_1)
    assert out.gaps == out.tipped == {"elo": 1, "margin": 1, "margin2": 2}
    finish(evening, RUN_1, slept=94)
    assert evening.sent == ["Dec 3 saved, but elo and margin missed 1 game(s) (finished after they tipped) · margin2 "
                            "missed 2 game(s) (finished after they tipped). The Mac slept 94 of the run's 95 minutes. "
                            "The backup saved earlier today has both games that tipped, so they are still graded."]


@pytest.mark.parametrize("backed, tail", [
    (("0022600101", "0022600102"), "has both games that tipped, so they are still graded."),
    (("0022600101",), "has 1 of the 2 games that tipped, so that one is still graded."),   # one added after it ran
])
def test_the_backup_sentence_counts_games_that_tip_together(evening, monkeypatch, backed, tail):
    # Most evenings open with several games at one tip (Dec 21, 2026: three at 7:00 PM ET). Here the
    # 8:00 game moves to 7:30 too, and the models finish at 7:45, after both tipped.
    with closing(sqlite3.connect(evening.cfg.database)) as conn:
        conn.execute("UPDATE games SET tip_utc = '2026-12-04T00:30:00Z' WHERE game_id = '0022600102'")
        add_backups(conn, backed)
        conn.commit()
    evening.report_at = "2026-12-03T23:15:00Z"
    slow_models(evening, monkeypatch, "2026-12-04T00:45Z")
    out = evening.attempt(run_id=RUN_1)
    assert out.gaps == out.tipped == {"elo": 2, "margin": 2, "margin2": 2}
    finish(evening, RUN_1, slept=74)
    assert evening.sent == ["Dec 3 saved, but elo, margin and margin2 missed 2 game(s) (finished after they tipped). "
                            f"The Mac slept 74 of the run's 75 minutes. The backup saved earlier today {tail}"]


def test_a_save_that_left_an_open_game_unsaved_is_required_missing_not_tipped(evening, monkeypatch):
    # The models finish at 8:05 PM ET and save nothing: the 7:30 and 8:00 games tipped, but the
    # 10:00 PM game was still open, so the models failed on their own, not only because games tipped.
    evening.report_at = "2026-12-03T23:15:00Z"

    def run_and_lock(conn, cfg, *, lock=True, status=None, day=None):
        evening.calls.append("models")
        evening.now = at("2026-12-04T01:05Z")
        return forecast.Models({name: None for name in ("elo", "margin", "margin2")}), {"elo": 0, "margin": 0, "margin2": 0}

    monkeypatch.setattr(forecast, "run_and_lock", run_and_lock)
    out = evening.attempt(run_id=RUN_1)
    assert out.outcome == "saved" and out.tipped == {"elo": 2, "margin": 2, "margin2": 2}
    end = finish(evening, RUN_1)
    assert end["outcome"] == "required_missing"
    assert len(evening.sent) == 1 and evening.sent[0].startswith(
        "Dec 3: nothing saved: 2 games from 7:30 PM ET (6:30 PM CST) tipped before the models finished "
        f"({autorun.REASONS['required_missing']}")


def test_the_run_length_in_a_notice_is_rounded_not_cut(evening):
    # Dec 17's first run: 18 min 56 s long, asleep for 18 of them.
    tries = [Try("r1", "lock", at("2026-12-03T23:30:00Z"), "tipped")]
    end = {"run_id": "r1", "slept": 18}
    assert autorun.sleep_text(end, tries, at("2026-12-03T23:48:56Z")) == "the Mac slept 18 of the run's 19 minutes"


def test_a_run_started_by_hand_counts_from_its_own_start(evening, monkeypatch):
    evening.report_at = "2026-12-03T23:15:00Z"
    slow_models(evening, monkeypatch, "2026-12-04T00:45Z")   # the 7:30 PM game tips while the models run
    out = evening.attempt(run_id=None)
    assert out.outcome == "saved" and out.tipped == {"elo": 1, "margin": 1, "margin2": 1}


def test_a_run_that_crashed_is_counted_by_the_check(evening):
    # The child died with no result: the check counts the game that tipped during the run itself.
    evening.now = at("2026-12-04T00:45Z")
    p = autorun.paths(evening.cfg)
    autorun_entry.append_record(p.runs, {"event": "start", "run_id": RUN_1, "day": D.isoformat(), "kind": "lock",
                                         "at": "2026-12-03T23:30:00Z"})
    decision = autorun.Decision("lock", "3 open", at("2026-12-04T00:30Z"))
    autorun.finish_try(evening.cfg, p, D, decision, RUN_1, "abc123",
                       {"outcome": "crashed", "detail": "exit code 1", "slept": 14})
    end = [r for r in autorun_entry.read_records(p.runs) if r["event"] == "end"][-1]
    assert end["gaps"] == end["tipped"] == {"elo": 1, "margin": 1, "margin2": 1}
    assert evening.sent == ["Dec 3: the game at 7:30 PM ET (6:30 PM CST) tipped before the run could save it (the run "
                            "crashed; the Mac slept 14 of the run's 75 minutes). Next try 6:45 PM CST. To be sure, run "
                            "nba update before 7:00 PM CST."]


def test_a_clean_run_records_no_lost_games_and_no_sleep(check):
    assert check.tick() == 0
    (end,) = check.records("end")
    assert "slept" not in end and "tipped" not in end and check.sent == []


def test_the_check_measures_how_long_the_mac_slept(check):
    # The child 'runs' 65 minutes of wall-clock time while time.monotonic barely moves: the Mac slept.
    start_child = check.start_child

    def sleepy(argv, env, log_path):
        child = start_child(argv, env, log_path)
        finish_child = child.finish

        def finish_late():
            finish_child()
            check.now += timedelta(minutes=65)

        child.finish = finish_late
        return child

    check.start_child = sleepy
    autorun.start_child = sleepy   # Check patched the module's seam with its own method; patch it again
    try:
        check.tick()
    finally:
        autorun.start_child = start_child
    (end,) = check.records("end")
    assert end["slept"] in (64, 65)   # 65 minutes, less the moment the check really took


def test_slept_minutes_are_whole_and_never_negative():
    assert autorun.slept_minutes(timedelta(minutes=60), 62.6) == 58
    assert autorun.slept_minutes(timedelta(seconds=50), 18.0) == 0
    assert autorun.slept_minutes(timedelta(seconds=10), 41.5) == 0


def test_the_run_id_says_when_the_check_started_the_run():
    assert autorun.run_began("20261217T235453Z-16331") == at("2026-12-17T23:54:53Z")
    assert autorun.run_began("r1") is None and autorun.run_began(None) is None


@pytest.mark.parametrize("now", ["2026-12-04T01:05Z", "2026-12-04T01:58Z", "2026-12-04T02:00Z", "2026-12-04T02:15Z"])
def test_a_tipped_try_leaves_the_open_games_exactly_the_tries_they_had(now):
    # The 10:00 PM game is still open after the run that lost the early games: decide() and the next
    # try treat a 'tipped' try just as they treated the 'not_open_yet' it used to be recorded as.
    state = day_state("2026-12-03", game("1", "2026-12-04T00:30Z"), game("2", "2026-12-04T01:00Z"),
                      game("3", LATE_TIP))
    tips = [at(LATE_TIP)]
    before, after = [tried("2026-12-03T23:30Z", "not_open_yet")], [tried("2026-12-03T23:30Z", "tipped")]
    assert autorun.decide(at(now), state, after, SETTINGS) == autorun.decide(at(now), state, before, SETTINGS)
    assert autorun.next_try_at(SETTINGS, D, at(now), after, tips) == autorun.next_try_at(SETTINGS, D, at(now), before, tips)
    assert autorun.day_ended(after) == "" and "tipped" not in autorun.FINE


def test_a_tipped_try_with_nothing_lost_from_the_required_models_sends_no_missed_notice(cfg):
    end = ended("tipped", gaps={"margin2": 1}, tipped={"margin2": 1}, saved={})
    assert autorun.notices_due(cfg, D, at("2026-12-04T01:05Z"), end, [], [at(LATE_TIP)]) == []


def test_the_status_says_a_tipped_try_did_not_save_and_when_the_next_is(evening, monkeypatch):
    monkeypatch.setattr(autorun, "git_check", lambda root: "")
    evening.now = at("2026-12-04T01:05Z")
    evening.attempt(run_id=RUN_1)
    finish(evening, RUN_1, slept=94)
    autorun_entry.touch_heartbeat(autorun.paths(evening.cfg).folder, evening.now)
    view = autorun_status.look(evening.cfg, evening.now, JOB_ON)
    assert (view.level, view.text) == ("warn", "retrying 9:00 PM ET")
    assert view.line == "Dec 3: the last try didn't save (games tipped before it could save them); next try 8:00 PM CST"
    lines = autorun_status.status_lines(evening.cfg, evening.now, JOB_ON)
    assert any("lock tipped" in line and "2 games from 7:30 PM ET (6:30 PM CST) tipped" in line for line in lines)


def records_for(day, *tries):
    """A day's start and end records: (run id, start, end, outcome, extra end fields)."""
    out = []
    for run_id, start, stop, outcome, extra in tries:
        out += [{"event": "start", "run_id": run_id, "day": day, "kind": "lock", "at": start},
                {"event": "end", "run_id": run_id, "day": day, "kind": "lock", "at": stop, "outcome": outcome, **extra}]
    return out


def test_why_a_past_day_missed_games():
    day = D.isoformat()
    slept = records_for(day, ("a", "2026-12-03T23:30:00Z", "2026-12-03T23:50:00Z", "tipped", {"slept": 19}))
    estimated = records_for(day, ("e", "2026-12-03T23:30:00Z", "2026-12-04T00:30:00Z", "saved", {"seconds": 62.6}))
    awake = records_for(day, ("a", "2026-12-03T23:30:00Z", "2026-12-03T23:31:00Z", "download_failed", {"seconds": 59}),
                        ("b", "2026-12-03T23:45:00Z", "2026-12-04T00:05:00Z", "timed_out", {"seconds": 1200}))
    said = {"slept": 0}   # the new field wins over the estimate
    trusted = records_for(day, ("a", "2026-12-03T23:30:00Z", "2026-12-04T00:30:00Z", "saved", {"seconds": 6, **said}))
    why = lambda records: autorun_status.missed_why(autorun.read_tries(records, D))
    assert why(slept) == why(estimated) == autorun_status.ASLEEP
    assert why(awake) == "the run took too long"
    assert why([]) == autorun_status.NO_RUN
    assert why(trusted) == "no run saved them in time"
    assert [autorun_status.slept(t) for t in autorun.read_tries(estimated + awake, D)] == [58, 0, 0]


def test_last_game_days_mark_a_day_the_mac_slept_through(slate, monkeypatch):
    # Dec 3 (the slate, now over): no game saved, and its one run slept. Dec 2's two games were saved.
    with closing(sqlite3.connect(slate.database)) as conn:
        for game_id in ("0022600091", "0022600092"):
            for model in ("elo", "margin", "margin2"):
                add_prediction(conn, game_id, "2026-12-02", model, "2026-12-02T23:00:00Z")
        conn.commit()
    p = autorun.paths(slate)
    for record in [{"event": "installed", "at": "2026-12-01T12:00:00Z"},
                   *records_for(D.isoformat(), (RUN_1, "2026-12-03T23:30:00Z", "2026-12-04T01:05:00Z", "tipped",
                                                {"seconds": 18.0, "slept": 94}))]:
        autorun_entry.append_record(p.runs, record)
    with closing(sqlite3.connect(slate.database)) as conn:
        line, why = autorun_status.game_days(conn, slate, D + timedelta(days=1), at("2026-12-01T12:00:00Z"),
                                             autorun_entry.read_records(p.runs))
    assert line == "Last game days: Dec 3 0/2 (Mac asleep) · Dec 2 2/2"
    assert why == ("  Missed games: Dec 3: the Mac slept through saving. Keep the Mac awake with the lid open, "
                   "ideally plugged in, from when saving starts until it finishes.")
    off = replace(slate, margin2=replace(slate.margin2, enabled=False))
    with closing(sqlite3.connect(slate.database)) as conn:
        assert autorun_status.game_days(conn, off, D, None, [])[1] == ""   # nothing after an install: no line


def test_a_record_from_before_this_change_still_reads():
    old = Try("a", "lock", at("2026-12-03T23:30:00Z"), "saved", "",
              {"at": "2026-12-03T23:31:00Z", "outcome": "saved", "gaps": {"margin2": 1}, "seconds": 52.0})
    assert autorun_status.slept(old) == 0
    assert autorun_status.slept(Try("b", "lock", at("2026-12-03T23:30:00Z"), "interrupted")) == 0


def test_an_error_in_the_checks_count_never_costs_the_end_record(evening, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(autorun, "lost_tips", fail)
    evening.attempt(run_id=RUN_1)   # a clean save at 5:30 PM CST (its own count is guarded in the child)
    end = finish(evening, RUN_1)
    assert end["outcome"] == "saved" and evening.sent == []
    assert "Couldn't count the games that tipped during the run (RuntimeError: boom)." in \
        autorun.paths(evening.cfg).day_log(D).read_text()


def test_a_required_missing_run_that_lost_games_still_says_a_game_is_open_and_what_to_run(cfg):
    # finish_try turned a save into required_missing (a game is still open and unsaved) and a game
    # tipped during the same run: the notice must not say the day was saved, and the owner must
    # still be told to run nba update before the open game tips.
    tries = [tried("2026-12-04T01:20Z", "required_missing")]
    end = ended("required_missing", saved={"elo": 1, "margin": 0}, gaps={"elo": 1, "margin": 2},
                tipped={"elo": 1, "margin": 1})
    notices = autorun.notices_due(cfg, D, at("2026-12-04T01:25Z"), end, tries, [at("2026-12-04T01:30Z")])
    assert [kind for kind, _ in notices] == ["missed", "not_saved"]
    missed, not_saved = (text for _, text in notices)
    assert "saved, but" not in missed
    assert missed.startswith("Dec 3 isn't fully saved (a required model didn't save): elo missed 1 game(s)")
    assert not_saved.endswith("No more automatic tries in time today: run nba update before 7:30 PM CST.")


def test_a_partly_saved_run_with_no_hand_run_due_names_the_next_try(cfg):
    # The same run with time for another try: one 'missed' notice, ending with the next try.
    tries = [tried("2026-12-03T23:30Z", "required_missing")]
    end = ended("required_missing", saved={"elo": 1, "margin": 0}, gaps={"elo": 1, "margin": 2},
                tipped={"elo": 1, "margin": 1})
    ((kind, text),) = autorun.notices_due(cfg, D, at("2026-12-03T23:35Z"), end, tries, [at(LATE_TIP)])
    assert kind == "missed" and "saved, but" not in text
    assert text.endswith("Next try 8:00 PM CST. To be sure, run nba update before 9:00 PM CST.")
