"""The backup save: on a game day the automatic update also saves every open game earlier, from
12:00 PM ET, to a table of its own (forecast.BACKUP_TABLE). A backup is graded only for a game and
model with no regular save, so a game still counts when the Mac sleeps through the evening save
(Dec 12, 15 and 17, 2026 lost 5 games that way). Backups never count toward the switch rule.

Uses test_autorun's fakes (the slate: Dec 3, 2026, games at 7:30 and 8:00 PM ET). Nothing here
downloads or shows a notification.
"""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import timedelta

import pytest
from test_autorun import (D, DEC3, INSTALLED_DEC1, JOB_ON, SETTINGS, Child, add_game,  # noqa: F401
                          add_prediction, at, cfg, check, chicago, day_state, decide, ended, game, guard_passes,
                          slate, status_at, steps, tried)

from nbaforecast import autorun, autorun_entry, autorun_status, forecast
from nbaforecast.autorun import Try
from nbaforecast.config import AutoSettings
from nbaforecast.data import store

NOON = "2026-12-03T17:00Z"            # 12:00 PM ET on Dec 3
BACKED = ("elo", "margin")            # the required models


def add_backup(conn, game_id, day, model, locked="2026-12-03T17:01:00Z", prob=0.5):
    conn.execute(f"INSERT OR IGNORE INTO {forecast.BACKUP_TABLE} (game_id, model, locked_at_utc, game_date, "
                 "home_team_id, away_team_id, home_prob, home_margin, settings) VALUES (?, ?, ?, ?, 1, 2, ?, 0.0, '{}')",
                 (game_id, model, locked, day, prob))


def count(cfg, table):
    with closing(sqlite3.connect(cfg.database)) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# --- when it runs: decide() -----------------------------------------------------------------

@pytest.mark.parametrize("now, action, why", [
    ("2026-12-03T16:45Z", "wait", "runs from 6:30 PM ET (5:30 PM CST); backup from 12:00 PM ET (11:00 AM CST)"),
    ("2026-12-03T16:58Z", "backup", "backup save 1 of 2; lock runs from 6:30 PM ET (5:30 PM CST)"),   # 2 min early
    (NOON, "backup", "backup save 1 of 2; lock runs from 6:30 PM ET (5:30 PM CST)"),
    ("2026-12-03T22:45Z", "backup", "backup save 1 of 2; lock runs from 6:30 PM ET (5:30 PM CST)"),   # 5:45 PM ET
    ("2026-12-03T23:00Z", "wait", "runs from 6:30 PM ET (5:30 PM CST)"),   # 30 minutes before the window: too close
    ("2026-12-03T23:30Z", "lock", "lock run 1 of 4"),                       # never inside the window
])
def test_dec_3_backs_up_from_noon_until_half_an_hour_before_the_window(now, action, why):
    decision = decide(at(now), DEC3, [], SETTINGS)
    assert (decision.action, decision.reason) == (action, f"3 open; first tip 7:30 PM ET; {why}")
    assert decision.opens_at == (at("2026-12-03T23:30Z") if action == "wait" else None)   # only a wait has one


@pytest.mark.parametrize("day, tip, before, opens", [
    ("2026-12-25", "2026-12-25T17:00Z", "2026-12-25T12:58Z", "2026-12-25T13:00Z"),   # noon tip: 8:00 AM ET, exactly
    ("2026-12-13", "2026-12-13T19:30Z", "2026-12-13T15:15Z", "2026-12-13T15:30Z"),   # 2:30 PM tip: 4 hours before
    ("2027-01-17", "2027-01-17T15:30Z", "2027-01-17T12:45Z", "2027-01-17T13:00Z"),   # 10:30 AM tip (London): 8:00 AM
])
def test_an_early_first_tip_backs_up_4_hours_before_it_never_before_8_am_et(day, tip, before, opens):
    state = day_state(day, game("1", tip))
    assert decide(at(before), state, [], SETTINGS).action == "wait"
    assert decide(at(opens), state, [], SETTINGS).action == "backup"
    first = autorun.at_hour_et(state.day, 8)
    assert autorun.backup_opens_at(state.day, at(tip), SETTINGS) == max(min(at(tip) - autorun.BACKUP_LEAD,
                                                                            autorun.at_hour_et(state.day, 12)), first)


def test_christmas_skips_the_backup_within_30_minutes_of_its_11_am_window():
    xmas = day_state("2026-12-25", game("1", "2026-12-25T17:00Z"))
    assert decide(at("2026-12-25T15:15Z"), xmas, [], SETTINGS).action == "backup"   # 10:15 AM ET
    assert decide(at("2026-12-25T15:30Z"), xmas, [], SETTINGS).action == "wait"     # 10:30 AM ET


def test_a_later_backup_hour_moves_it_and_off_turns_it_off():
    assert decide(at(NOON), DEC3, [], AutoSettings(backup_hour_et=14)).action == "wait"
    assert decide(at("2026-12-03T19:00Z"), DEC3, [], AutoSettings(backup_hour_et=14)).action == "backup"
    assert {decide(at(f"2026-12-03T{h}:00Z"), DEC3, [], AutoSettings(backup=False)).action
            for h in range(13, 23)} == {"wait"}
    with pytest.raises(ValueError, match="backup_hour_et must be between 8 and 16"):
        AutoSettings(backup_hour_et=7)


def test_one_backup_holds_the_day_and_the_check_waits_for_the_window():
    backed = replace(DEC3, games=tuple(replace(g, backups=frozenset(BACKED)) for g in DEC3.games))
    decision = decide(at("2026-12-03T17:15Z"), backed, [tried(NOON, "saved", "backup")], SETTINGS)
    assert (decision.action, decision.reason) == ("wait", "3 open; first tip 7:30 PM ET; runs from 6:30 PM ET "
                                                          "(5:30 PM CST); backup saved")
    half = replace(DEC3, games=tuple(replace(g, backups=frozenset({"elo"})) for g in DEC3.games))   # margin failed
    assert decide(at("2026-12-03T17:15Z"), half, [tried(NOON, "required_missing", "backup")], SETTINGS).action == "backup"


def test_a_failed_backup_goes_again_10_minutes_later_once():
    failed = [tried(NOON, "download_failed", "backup")]
    soon = decide(at("2026-12-03T17:05Z"), DEC3, failed, SETTINGS)
    assert (soon.action, soon.reason.split("; ")[-1]) == ("wait", "backup from 12:10 PM ET (11:10 AM CST)")
    again = decide(at("2026-12-03T17:15Z"), DEC3, failed, SETTINGS)
    assert (again.action, again.reason.split("; ")[2]) == ("backup", "backup save 2 of 2")
    twice = failed + [tried("2026-12-03T17:15Z", "interrupted", "backup")]
    done = decide(at("2026-12-03T18:00Z"), DEC3, twice, SETTINGS)
    assert (done.action, done.reason.split("; ")[-1]) == ("wait", "no backup today (its 2 tries are used)")


@pytest.mark.parametrize("outcome", autorun.BACKUP_ENDS)
def test_a_backup_that_failed_for_good_isnt_tried_again(outcome):
    decision = decide(at("2026-12-03T17:30Z"), DEC3, [tried(NOON, outcome, "backup")], SETTINGS)
    assert (decision.action, decision.reason.split("; ")[-1]) == ("wait", f"no backup today ({autorun.REASONS[outcome]})")


def test_backups_never_use_the_4_tries_or_end_the_lock_runs():
    backups = [tried(NOON, "checks_failed", "backup"), tried("2026-12-03T17:15Z", "crashed", "backup")]
    assert autorun.day_ended(backups) == ""
    locks = [tried("2026-12-03T23:30Z", "deferred_no_report"), tried("2026-12-03T23:40Z", "download_failed"),
             tried("2026-12-03T23:50Z", "db_locked")]
    decision = decide(at("2026-12-04T00:00Z"), DEC3, backups + locks, SETTINGS)
    assert (decision.action, decision.last_chance) == ("lock", True)
    assert decision.reason.endswith("lock run 4 of 4 (last chance)")
    assert autorun.tries_text(backups + locks, SETTINGS).startswith("3 of 4: lock at 5:30 PM CST deferred_no_report")


def test_a_backup_counts_for_the_10_minutes_between_tries():
    window = AutoSettings(lead_minutes=180)   # the window opens at 4:30 PM ET
    started = [tried("2026-12-03T21:25Z", "saved", "backup")]
    assert decide(at("2026-12-03T21:30Z"), DEC3, started, window).action == "wait"
    assert decide(at("2026-12-03T21:35Z"), DEC3, started, window).action == "lock"


def test_a_day_with_nothing_open_refreshes_as_before_whatever_its_backups():
    saved = day_state("2026-12-03", game("1", "2026-12-04T00:30Z", models=BACKED, backups=BACKED), tomorrow=0)
    tries = [tried(NOON, "saved", "backup"), tried("2026-12-03T23:30Z", "saved")]
    assert decide(at("2026-12-04T00:00Z"), saved, tries, SETTINGS).reason.startswith("no game left to save today")


# --- the run ----------------------------------------------------------------------------------

def backups_saved_by(steps, monkeypatch):
    """run_and_lock, faked to save each open game to the table it's given, as the real one does."""
    def run_and_lock(conn, cfg, *, lock=True, status=None, day=None, table=forecast.LOG_TABLE):
        steps.calls.append("models")
        steps.lock_day, steps.table = day, table
        now = autorun.stamp(forecast.utc_now())
        rows = conn.execute("SELECT game_id FROM games WHERE game_date = ? AND status = 'scheduled' AND tip_utc > ?",
                            (day.isoformat(), now)).fetchall()
        for model in steps.saves:
            for (game_id,) in rows:
                conn.execute(f"INSERT OR IGNORE INTO {table} (game_id, model, locked_at_utc, game_date, home_team_id, "
                             "away_team_id, home_prob, home_margin, settings) VALUES (?, ?, ?, ?, 1, 2, 0.5, 0.0, '{}')",
                             (game_id, model, now, day.isoformat()))
        conn.commit()
        models = forecast.Models({name: None for name in steps.saves})
        return models, {name: len(rows) for name in steps.saves}

    monkeypatch.setattr(forecast, "run_and_lock", run_and_lock)


@pytest.fixture
def noon(steps, monkeypatch):
    steps.now = at(NOON)
    steps.report_at = "2026-12-03T16:45:00Z"   # 11:45 AM ET
    backups_saved_by(steps, monkeypatch)
    return steps


def test_a_backup_run_downloads_checks_fetches_the_report_and_saves_only_to_the_backup_table(noon):
    out = noon.attempt("backup")
    assert noon.calls == ["update", "checks", "report", "models"]
    assert (out.outcome, out.detail, out.saved) == ("saved", "elo 2, margin 2, margin2 2", {"elo": 2, "margin": 2,
                                                                                         "margin2": 2})
    assert (noon.table, noon.lock_day) == (forecast.BACKUP_TABLE, D)
    assert out.locked_at == {m: "2026-12-03T17:00:00Z" for m in ("elo", "margin", "margin2")}
    assert (out.report, out.report_current, out.gaps, out.tipped) == ("2026-12-03T16:45:00Z", True, {}, {})
    assert (count(noon.cfg, forecast.BACKUP_TABLE), count(noon.cfg, "predictions")) == (6, 0)
    result = json.loads(autorun.paths(noon.cfg).result.read_text())
    assert (result["kind"], result["outcome"]) == ("backup", "saved")
    assert "Backup save: 2 elo, 2 margin, 2 margin2 new forecast(s) saved." in noon.lines


def test_a_backup_never_waits_for_a_newer_injury_report(noon):
    noon.report_at = None
    out = noon.attempt("backup")
    assert (out.outcome, out.report, out.report_current) == ("saved", None, False)


def test_a_backup_run_gates_itself(noon):
    noon.now = at("2026-12-03T16:30Z")   # 11:30 AM ET
    out = noon.attempt("backup")
    assert (out.outcome, out.detail, noon.calls) == ("not_open_yet", "the backup save starts at 12:00 PM ET "
                                                                     "(11:00 AM CST)", [])
    noon.now = at(NOON)
    noon.cfg = replace(noon.cfg, auto=replace(noon.cfg.auto, backup=False))
    assert noon.attempt("backup").detail == "backup saves are off (auto.backup: false)"


def test_a_second_backup_finds_the_games_backed_up(noon):
    assert noon.attempt("backup").outcome == "saved"
    noon.calls.clear()
    out = noon.attempt("backup")
    assert (out.outcome, out.detail, noon.calls) == ("nothing_open", "every game left today has a backup", [])


def test_the_lock_window_opening_during_a_backup_doesnt_stop_it(noon):
    noon.now = at("2026-12-03T23:35Z")   # the Mac slept through the afternoon in the middle of the run
    assert noon.attempt("backup").outcome == "saved"
    assert count(noon.cfg, "predictions") == 0


def test_a_backup_doesnt_block_the_regular_save(noon, monkeypatch):
    noon.attempt("backup")
    noon.now = at("2026-12-03T23:30Z")
    noon.report_at = "2026-12-03T23:00:00Z"
    out = noon.attempt("lock")
    assert (out.outcome, out.saved, noon.table) == ("saved", {"elo": 2, "margin": 2, "margin2": 2}, forecast.LOG_TABLE)
    assert (count(noon.cfg, "predictions"), count(noon.cfg, forecast.BACKUP_TABLE)) == (6, 6)


# --- the check end to end ---------------------------------------------------------------------

class BackupChild(Child):
    """test_autorun's child, saving a backup run's forecasts to the backup table as the real one does."""

    def finish(self):
        if self.arg("--kind") != "backup":
            return super().finish()
        with closing(sqlite3.connect(self.cfg.database)) as conn:
            for model in ("elo", "margin", "margin2"):
                for (game_id,) in conn.execute("SELECT game_id FROM games WHERE game_date = ? AND tip_utc > ?",
                                               (self.arg("--day"), autorun.stamp(forecast.utc_now()))).fetchall():
                    add_backup(conn, game_id, self.arg("--day"), model, autorun.stamp(forecast.utc_now()))
            conn.commit()
        autorun.write_json(autorun.paths(self.cfg).result, {
            "run_id": self.arg("--run-id"), "day": self.arg("--day"), "kind": "backup", "outcome": "saved",
            "detail": "", "saved": {"elo": 2, "margin": 2, "margin2": 2}, "skipped": {}, "requests": 7, "seconds": 40.0})
        self.returncode = 0


@pytest.fixture
def day_of(check, monkeypatch):
    monkeypatch.setattr(check, "start_child", lambda argv, env, log_path: check.children.append(
        BackupChild(argv, env, log_path, check.cfg)) or check.children[-1])
    monkeypatch.setattr(autorun, "start_child", check.start_child)
    return check


def test_the_noon_check_backs_up_then_the_evening_check_locks(day_of):
    day_of.now = at(NOON)
    assert day_of.tick() == 0
    (child,) = day_of.children
    assert child.arg("--kind") == "backup" and "--last-chance" not in child.argv
    start, end = day_of.records()
    assert (start["kind"], start["number"], end["kind"], end["outcome"]) == ("backup", 1, "backup", "saved")
    assert day_of.sent == []
    day_of.now = at("2026-12-03T17:15Z")   # backed up: nothing more until the window
    assert day_of.tick() == 0 and len(day_of.children) == 1
    day_of.now = at("2026-12-03T23:30Z")
    assert day_of.tick() == 0 and day_of.children[-1].arg("--kind") == "lock"
    lock_start = day_of.records("start")[-1]
    assert (lock_start["kind"], lock_start["number"]) == ("lock", 1)   # the lock runs count apart from the backup
    assert (count(day_of.cfg, "predictions"), count(day_of.cfg, forecast.BACKUP_TABLE)) == (6, 6)


def test_a_backup_that_left_a_required_model_out_is_required_missing_and_sends_nothing(day_of, monkeypatch):
    finish = BackupChild.finish

    def margin_fails(self):
        finish(self)
        with closing(sqlite3.connect(self.cfg.database)) as conn:
            conn.execute(f"DELETE FROM {forecast.BACKUP_TABLE} WHERE model = 'margin'")
            conn.commit()

    monkeypatch.setattr(BackupChild, "finish", margin_fails)
    day_of.now = at(NOON)
    day_of.tick()
    (end,) = day_of.records("end")
    assert (end["outcome"], end["detail"]) == ("required_missing", "2 game(s) still to tip have no backup from margin")
    assert day_of.sent == []


# --- notices ----------------------------------------------------------------------------------

def test_a_backup_run_sends_no_notice_whatever_its_outcome(cfg):
    for outcome in ("download_failed", "crashed", "stale", "required_missing"):
        assert autorun.notices_due(cfg, D, at(NOON), ended(outcome, kind="backup"), [], [at(NOON)]) == []


def test_the_missed_notice_says_the_backup_still_has_the_lost_games(cfg):
    tip = at("2026-12-04T00:30Z")
    end = ended("tipped", tipped={"elo": 1, "margin": 1, "margin2": 1}, gaps={"elo": 1, "margin": 1, "margin2": 1})
    holds = {m: (["1"], ["1"]) for m in MODELS}   # game ids (holds_by_model)
    (kind, text), = autorun.notices_due(cfg, D, at("2026-12-04T01:00Z"), end, [], [], lost=[tip], holds=holds)
    assert kind == "missed"
    assert text == ("Dec 3: nothing saved: the game at 7:30 PM ET (6:30 PM CST) tipped before the run could save it. "
                    "The backup saved earlier today has the game that tipped, so it is still graded.")
    two = [tip, at("2026-12-04T01:00Z")]
    holds = {m: (["1", "2"], ["1"]) for m in MODELS}
    (_, some), = autorun.notices_due(cfg, D, at("2026-12-04T01:30Z"), end, [], [], lost=two, holds=holds)
    assert some.endswith("The backup saved earlier today has 1 of the 2 games that tipped, so that one is still graded.")


def test_a_notice_that_names_elo_and_margins_games_counts_only_theirs(cfg):
    # A crashed run: the check counted the gaps itself, and nothing_saved_text names the game elo and margin lost.
    # margin2 lost the 8:00 game too, but the notice doesn't name it, so the backup sentence leaves it out.
    t1, t2 = at("2026-12-04T00:30Z"), at("2026-12-04T01:00Z")
    end = ended("crashed", detail="exit code 1", tipped={"elo": 1, "margin": 1, "margin2": 2},
                gaps={"elo": 1, "margin": 1, "margin2": 2})
    holds = {"elo": (["1"], ["1"]), "margin": (["1"], ["1"]), "margin2": (["1", "2"], ["1", "2"])}
    (kind, text), = autorun.notices_due(cfg, D, at("2026-12-04T01:30Z"), end, [], [], lost=[t1], holds=holds)
    assert (kind, text) == ("missed", "Dec 3: the game at 7:30 PM ET (6:30 PM CST) tipped before the run could save it "
                                      "(the run crashed). The backup saved earlier today has the game that tipped, so "
                                      "it is still graded.")


def test_holds_are_each_models_lost_games_and_what_its_own_backup_has():
    state = day_state("2026-12-03", game("1", "2026-12-04T00:30Z", backups=BACKED),
                      game("2", "2026-12-04T01:00Z", backups=("elo",)),
                      game("3", "2026-12-04T01:30Z", models=("elo",), backups=("margin",)))
    to_tip = {"1", "2", "3"}
    now = at("2026-12-04T02:00Z")
    t1, t2, t3 = at("2026-12-04T00:30Z"), at("2026-12-04T01:00Z"), at("2026-12-04T01:30Z")
    assert autorun.lost_tips(state, now, to_tip) == [t1, t2, t3]
    assert autorun.holds_by_model(state, now, to_tip, MODELS) == {
        "elo": (["1", "2"], ["1", "2"]), "margin": (["1", "2", "3"], ["1", "3"]), "margin2": (["1", "2", "3"], [])}


# --- reading the database -----------------------------------------------------------------------

def test_read_day_reads_the_backups(slate):
    with closing(store.connect(slate.database)) as conn:
        add_backup(conn, "0022600101", "2026-12-03", "elo")
        add_backup(conn, "0022600101", "2026-12-03", "margin")
        conn.commit()
    with closing(autorun.open_db(slate.database)) as conn:
        state = autorun.read_day(conn, slate, D)
    assert [sorted(g.backups) for g in state.games] == [["elo", "margin"], []]
    assert [g.game_id for g in autorun.backup_games(state, at(NOON))] == ["0022600102"]


def test_a_database_from_before_the_backup_table_still_reads(check):
    with closing(sqlite3.connect(check.cfg.database)) as conn:
        conn.execute(f"DROP TABLE {forecast.BACKUP_TABLE}")
        add_prediction(conn, "0022600091", "2026-12-02", "margin")
        conn.commit()
    with closing(autorun.open_db(check.cfg.database)) as conn:
        assert all(g.backups == frozenset() for g in autorun.read_day(conn, check.cfg, D).games)
        log = forecast.prediction_log(conn, "margin")
        assert list(log["backup"]) == [False]
        assert forecast.head_to_head(conn, "margin", "margin2")["backup"] is None
    check.now = at(NOON)
    assert check.tick() == 0 and check.children[-1].arg("--kind") == "backup"   # the check doesn't skip
    with closing(store.connect(check.cfg.database)) as conn:   # and a run's store.connect makes the table
        assert forecast.has_backup_table(conn)


def test_backup_runs_count_as_runs_for_pairing():
    records = [{"event": "start", "run_id": "b", "kind": "backup", "at": "2026-12-03T17:00:00Z"},
               {"event": "end", "run_id": "b", "kind": "backup", "at": "2026-12-03T17:40:00Z"},
               {"event": "start", "run_id": "r", "kind": "refresh", "at": "2026-12-03T15:00:00Z"},
               {"event": "end", "run_id": "r", "kind": "refresh", "at": "2026-12-03T15:02:00Z"}]
    assert autorun.run_intervals(records) == [(at("2026-12-03T17:00Z"), at("2026-12-03T17:40Z"))]


def test_the_dry_run_and_backup_text(slate, monkeypatch):
    monkeypatch.setattr(autorun, "git_check", lambda root: "")
    lines = autorun.explain(slate, at(NOON))
    assert lines[3:6] == [
        "Backup today: due now",
        "Decision: backup. 2 open; first tip 7:30 PM ET; backup save 1 of 2; lock runs from 6:30 PM ET (5:30 PM CST).",
        "A backup save downloads, runs the data checks, fetches the injury report and saves every open game to the "
        "backup table, which is graded only for a game the lock runs don't save."]
    state = day_state("2026-12-03", game("1", "2026-12-04T00:30Z"), game("2", "2026-12-04T01:00Z"))
    text = lambda now, tries=(), s=SETTINGS, st=state: autorun.backup_text(st, list(tries), s, at(now))
    assert text("2026-12-03T15:00Z") == "from 12:00 PM ET (11:00 AM CST)"
    assert text("2026-12-03T17:05Z", [tried(NOON, "download_failed", "backup")]) == (
        "from 12:10 PM ET (11:10 AM CST); the last try didn't save (stats.nba.com didn't answer, 11:00 AM CST)")
    assert text(NOON, s=AutoSettings(backup=False)) == "off (auto.backup: false)"
    assert text("2026-12-03T23:00Z") == "none: the lock runs save from 6:30 PM ET (5:30 PM CST)"
    held = replace(state, games=tuple(replace(g, backups=frozenset(BACKED)) for g in state.games))
    saved = replace(tried(NOON, "saved", "backup"), end={"saved": {"elo": 2}})
    assert text("2026-12-03T18:00Z", [saved], st=held) == "2 of 2 game(s) saved at 11:00 AM CST"


# --- the log and the head-to-head ----------------------------------------------------------------

def test_lock_predictions_saves_to_either_table_and_no_other(conn):
    preds = DEC3_PREDICTIONS()
    now = at("2026-12-03T17:00Z")
    assert forecast.lock_predictions(conn, preds, AutoSettings(), now, model="margin", table=forecast.BACKUP_TABLE) == 1
    assert conn.execute(f"SELECT COUNT(*) FROM {forecast.BACKUP_TABLE}").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0
    assert forecast.lock_predictions(conn, preds, AutoSettings(), now, model="margin") == 1   # not blocked
    with pytest.raises(ValueError, match="not games"):
        forecast.lock_predictions(conn, preds, AutoSettings(), now, model="margin", table="games")


def DEC3_PREDICTIONS():
    import pandas as pd
    return pd.DataFrame([{"game_id": "g1", "status": "scheduled", "tip_utc": "2026-12-04T00:30:00Z",
                          "game_date": "2026-12-03", "home_team_id": 1, "away_team_id": 2, "home_prob": 0.6,
                          "home_margin": 2.5, "proj_home": None, "proj_away": None, "data_through": "2026-12-02"}])


def graded(conn, game_id, day="2026-12-03", home_pts=110, away_pts=100, status="final"):
    conn.execute("INSERT INTO games (game_id, season, game_date, tip_utc, game_type, status, home_team_id, away_team_id, "
                 "home_pts, away_pts) VALUES (?, 2026, ?, '2026-12-04T00:30:00Z', 'regular', ?, 1, 2, ?, ?)",
                 (game_id, day, status, home_pts if status == "final" else None,
                  away_pts if status == "final" else None))


def saved(conn, table, game_id, model, locked, prob):
    conn.execute(f"INSERT INTO {table} (game_id, model, locked_at_utc, tip_utc, game_date, home_team_id, away_team_id, "
                 "home_prob, home_margin, settings) VALUES (?, ?, ?, '2026-12-04T00:30:00Z', '2026-12-03', 1, 2, ?, 0.0, "
                 "'{}')", (game_id, model, locked, prob))


def test_the_log_takes_the_regular_save_and_falls_back_to_the_backup(conn):
    for gid in ("a", "b", "c"):
        graded(conn, gid)
    saved(conn, "predictions", "a", "margin", "2026-12-03T23:30:00Z", 0.6)
    saved(conn, forecast.BACKUP_TABLE, "a", "margin", "2026-12-03T17:00:00Z", 0.9)   # unused: a has a regular save
    saved(conn, forecast.BACKUP_TABLE, "b", "margin", "2026-12-03T17:00:00Z", 0.3)   # used: the evening save missed b
    saved(conn, forecast.BACKUP_TABLE, "c", "margin2", "2026-12-03T17:00:00Z", 0.7)  # another model's
    log = forecast.prediction_log(conn, "margin").sort_values("game_id")
    assert list(log["game_id"]) == ["a", "b"] and list(log["home_prob"]) == [0.6, 0.3]
    assert list(log["backup"]) == [False, True] and list(log["hit"]) == [True, False]
    assert forecast.log_summary(log)["graded"] == 2


def test_the_head_to_head_compares_backups_apart_and_never_mixes_them(conn):
    lock, backup = "predictions", forecast.BACKUP_TABLE
    evening, later, noon_, noon_late = ("2026-12-03T23:30:00Z", "2026-12-04T01:30:00Z", "2026-12-03T17:00:00Z",
                                        "2026-12-03T17:40:00Z")
    for gid in "abcdef":
        graded(conn, gid, status="scheduled" if gid == "f" else "final")
    for gid in "abcdef":   # every game has backups from both, a minute apart, except e's (40 minutes)
        saved(conn, backup, gid, "margin", noon_, 0.6)
        saved(conn, backup, gid, "margin2", noon_late if gid == "e" else "2026-12-03T17:01:00Z", 0.7)
    saved(conn, lock, "a", "margin", evening, 0.6)        # a: a regular pair in one run, so it counts as usual
    saved(conn, lock, "a", "margin2", "2026-12-03T23:31:00Z", 0.65)
    saved(conn, lock, "b", "margin", evening, 0.6)        # b: margin2 missed the evening: the backup pair
    saved(conn, lock, "c", "margin", evening, 0.6)        # c: a regular pair two hours apart: the backup pair
    saved(conn, lock, "c", "margin2", later, 0.6)
    saved(conn, lock, "d", "margin", evening, 0.6)        # d: margin's regular save never meets margin2's backup
    conn.execute(f"DELETE FROM {backup} WHERE game_id = 'd' AND model = 'margin'")
    h2h = forecast.head_to_head(conn, "margin", "margin2")
    assert (h2h["games"], h2h["apart"], h2h["only_a"], h2h["rule"]["games"]) == (1, 1, 2, 1)
    b = h2h["backup"]
    assert (b["games"], b["pending"], b["apart"], b["gone"]) == (2, 1, 1, 0)   # b and c graded, f pending, e apart
    assert b["b"]["brier"] == pytest.approx(0.09) and b["a"]["brier"] == pytest.approx(0.16)
    assert forecast.backup_line(h2h) == ("Backup saves (not counted toward the switch rule): margin vs margin2 on 2 "
                                         "graded games: Brier 0.1600 vs 0.0900 (difference -0.0700 ± 0.0000); 1 more pending; "
                                         "1 locked in different runs (left out)")
    runs = [(at("2026-12-03T16:59Z"), at("2026-12-03T17:45Z"))]   # e's two backups in one backup run
    assert forecast.head_to_head(conn, "margin", "margin2", runs)["backup"]["games"] == 3


def test_no_backups_no_backup_line(conn):
    graded(conn, "a")
    saved(conn, "predictions", "a", "margin", "2026-12-03T23:30:00Z", 0.6)
    saved(conn, "predictions", "a", "margin2", "2026-12-03T23:30:30Z", 0.6)
    h2h = forecast.head_to_head(conn, "margin", "margin2")
    assert h2h["backup"] is None and forecast.backup_line(h2h) == ""


# --- the status: `nba auto status`, `nba status`'s line and the dashboard's row -------------------

DEC2_GAMES, DEC3_GAMES = ("0022600091", "0022600092"), ("0022600101", "0022600102")   # the slate's
MODELS = ("elo", "margin", "margin2")


def backup_run(cfg, started, outcome="saved", saved=None):
    """A Dec 3 backup try in runs.jsonl, started at `started`: its start and end records."""
    p = autorun.paths(cfg)
    run_id = f"backup-{started}"
    autorun_entry.append_record(p.runs, {"event": "start", "run_id": run_id, "day": "2026-12-03", "kind": "backup",
                                         "at": started})
    autorun_entry.append_record(p.runs, {"event": "end", "run_id": run_id, "day": "2026-12-03", "kind": "backup",
                                         "outcome": outcome, **({"saved": saved} if saved else {})})


def backed_up(cfg, games=DEC3_GAMES, models=MODELS):
    """The noon backup of Dec 3's games, saved at 12:01 PM ET (11:01 AM CST)."""
    with closing(sqlite3.connect(cfg.database)) as conn:
        for game_id in games:
            for model in models:
                add_backup(conn, game_id, "2026-12-03", model)
        conn.commit()


def saved_late(cfg, games, day="2026-12-03", locked="2026-12-04T00:31:00Z", models=MODELS):
    """A regular save of `games`, by default at 7:31 PM ET (6:31 PM CST), after Dec 3's 7:30 game tipped."""
    with closing(sqlite3.connect(cfg.database)) as conn:
        for game_id in games:
            for model in models:
                add_prediction(conn, game_id, day, model, locked)
        conn.commit()


def test_a_failed_backup_never_makes_the_status_say_retrying_or_not_saved(slate, guard_passes):
    # 12:05 PM ET: the noon backup got no answer. The lock runs are still to come, so the row stays plain and
    # nba today says nothing; the Backup line says when the backup goes again.
    backup_run(slate, "2026-12-03T17:00:00Z", "download_failed")
    view, _, today, lines = status_at(slate, "2026-12-03T17:05Z")
    assert (view.level, view.text, today) == ("plain", "runs 6:30 PM ET", None)
    assert lines[1:4] == [
        "Today, Thu Dec 3 (ET): 2 game(s) · first tip 7:30 PM ET (6:30 PM CST) · 0 saved by elo and margin",
        "  Backup: from 12:10 PM ET (11:10 AM CST); the last try didn't save (stats.nba.com didn't answer, "
        "11:00 AM CST)",
        "  Tries: none yet (at most 4 a day)"]
    assert lines[-2] == "Problems: none"
    # Its second try failed too. The backups use none of the day's tries, even with one try a day.
    backup_run(slate, "2026-12-03T17:15:00Z", "download_failed")
    for config in (slate, replace(slate, auto=replace(slate.auto, tries_per_day=1))):
        view, _, today, lines = status_at(config, "2026-12-03T17:30Z")
        assert (view.level, view.text, today) == ("plain", "runs 6:30 PM ET", None)
        assert lines[2] == ("  Backup: none today (its 2 tries are used); the last try didn't save (stats.nba.com "
                            "didn't answer, 11:15 AM CST)")


def test_retrying_is_read_from_the_last_lock_try(cfg):
    # Games at 1:00 and 7:30 PM ET. The 9:00 AM backup failed, the noon lock run found no current report, the Mac
    # slept until 2:00 PM (the 1:00 game tipped unsaved), and a second backup saved the 7:30 game. At 2:05 PM the
    # last lock try didn't save, whatever the backup did since: retrying when the 7:30 game's window opens.
    state = day_state("2026-12-03", game("1", "2026-12-03T18:00Z"), game("2", "2026-12-04T00:30Z", backups=BACKED))
    tries = [tried("2026-12-03T14:00Z", "download_failed", "backup"), tried("2026-12-03T17:00Z", "deferred_no_report"),
             tried("2026-12-03T19:00Z", "saved", "backup")]
    now = at("2026-12-03T19:05Z")
    today = autorun_status.Today(D, state, autorun.open_games(state, now), 0, 1, tries, None, "")
    view = autorun_status.judge(cfg, today, now, None)
    assert (view.level, view.text) == ("warn", "retrying 6:30 PM ET")
    assert view.line == "Dec 3: the last try didn't save (no current injury report yet); next try 5:30 PM CST"
    # A backup that failed after a lock try that went as it should changes nothing.
    fine = [tried("2026-12-03T17:00Z", "nothing_open"), tried("2026-12-03T19:00Z", "download_failed", "backup")]
    assert autorun_status.judge(cfg, replace(today, tries=fine), now, None).text == "runs 6:30 PM ET"


def test_the_tries_line_counts_only_the_lock_runs_and_refreshes(cfg):
    backup = Try("b", "backup", at("2026-12-03T17:00Z"), "saved", "", {"requests": 7, "seconds": 40.0})
    lock = Try("a", "lock", at("2026-12-03T23:30Z"), "saved", "", {"requests": 8, "seconds": 52.0})
    assert autorun_status.tries_line([backup, lock], cfg) == "1 of 4 · 5:30 PM CST lock saved (8 requests, 52 s)"
    assert autorun_status.tries_line([backup], cfg) == "none yet (at most 4 a day)"


def test_auto_status_shows_the_backup_line_on_a_day_with_games(slate, guard_passes):
    backed_up(slate)
    backup_run(slate, "2026-12-03T17:00:00Z", saved={"elo": 2, "margin": 2, "margin2": 2})
    view, _, _, lines = status_at(slate, "2026-12-03T17:30Z")
    assert view.text == "runs 6:30 PM ET"   # the lock runs still save the day
    assert lines[1:4] == [
        "Today, Thu Dec 3 (ET): 2 game(s) · first tip 7:30 PM ET (6:30 PM CST) · 0 saved by elo and margin",
        "  Backup: 2 of 2 game(s) saved at 11:00 AM CST",
        "  Tries: none yet (at most 4 a day)"]
    off = replace(slate, auto=replace(slate.auto, backup=False))
    assert status_at(off, "2026-12-03T17:30Z")[3][2] == "  Backup: off (auto.backup: false)"
    # No games today (Sat Dec 5): no Backup line.
    lines = status_at(slate, "2026-12-05T17:00Z")[3]
    assert lines[1] == "Today, Sat Dec 5 (ET): no games stored" and not any("Backup:" in line for line in lines)


def test_a_game_the_regular_save_missed_but_the_backup_holds_is_graded_not_missed(slate, guard_passes):
    # The noon backup saved both games. The Mac slept through 6:30 PM ET and the lock run saved at 7:31 PM ET,
    # after the 7:30 game had tipped: that game is graded on its backup. Nothing is missed, and the day is amber.
    autorun_entry.append_record(autorun.paths(slate).runs, INSTALLED_DEC1)
    backed_up(slate)
    backup_run(slate, "2026-12-03T17:00:00Z", saved={"elo": 2, "margin": 2, "margin2": 2})
    saved_late(slate, DEC3_GAMES[1:])
    view, line, today, lines = status_at(slate, "2026-12-04T01:30Z")
    text = "Dec 3: 1 of 2 games saved at 6:31 PM CST; 1 tipped before the regular save and is graded on the backup"
    assert (view.level, view.text, view.line) == ("warn", "saved 7:31 PM ET · 1/2 · backup 1", text)
    assert (view.saved, view.missed, view.backed) == (1, 0, 1)
    assert line == f"Automatic update: on · {text}" and today == f"Automatic update: {text}"
    assert lines[2:4] == ["  Saved: elo, margin and margin2 1 of 2 at 6:31 PM CST · 1 graded on the backup",
                          "  Backup: 2 of 2 game(s) saved at 11:00 AM CST"]
    assert lines[-2] == f"Problems: {text}"
    assert autorun_status.summary(slate, at("2026-12-04T01:30Z"), JOB_ON)["backed"] == 1


def test_a_day_only_the_backup_saved_reads_amber_with_the_backups_time(slate, guard_passes):
    # Dec 17, 2026, had the noon backup run: the lid closed at 3:02 PM CST, no lock run saved, and every game
    # would have been graded on the backup.
    autorun_entry.append_record(autorun.paths(slate).runs, INSTALLED_DEC1)
    backed_up(slate)
    view, _, today, lines = status_at(slate, "2026-12-04T02:00Z")
    text = ("Dec 3: 0 of 2 games saved; 2 tipped before the regular save and are graded on the backup saved at "
            "11:01 AM CST")
    assert (view.level, view.text, view.line) == ("warn", "backup saved 12:01 PM ET · 2/2", text)
    assert (view.saved, view.missed, view.backed) == (0, 0, 2) and today == f"Automatic update: {text}"
    assert not any("Saved:" in line for line in lines) and lines[2] == "  Backup: 2 of 2 game(s) saved"


def test_a_game_neither_save_holds_is_still_missed(slate, guard_passes):
    autorun_entry.append_record(autorun.paths(slate).runs, INSTALLED_DEC1)
    backed_up(slate, DEC3_GAMES[1:])                     # the backup has the 8:00 PM game
    backed_up(slate, DEC3_GAMES[:1], models=("elo",))    # and only elo's forecast of the 7:30 one: not enough
    view = status_at(slate, "2026-12-04T02:00Z")[0]
    assert (view.level, view.text, view.missed, view.backed) == ("warn", "missed 1 of 2", 1, 1)
    assert view.line == "Dec 3: 0 of 2 games saved; 1 tipped before they could be; 1 other is graded on the backup"


def last_days(cfg, records=(INSTALLED_DEC1,)):
    """`nba auto status`'s 'Last game days' line and the line under it, seen from Dec 4 (installed Dec 1)."""
    with closing(sqlite3.connect(cfg.database)) as conn:
        return autorun_status.game_days(conn, cfg, D + timedelta(days=1), at(INSTALLED_DEC1["at"]), list(records))


def test_last_game_days_count_the_games_the_backup_filled_in(slate):
    # Dec 2 was saved as usual. On Dec 3 the lock run saved after the 7:30 game had tipped, so that game is graded
    # on its noon backup: nothing missed.
    saved_late(slate, DEC2_GAMES, day="2026-12-02", locked="2026-12-02T23:00:00Z")
    backed_up(slate)
    saved_late(slate, DEC3_GAMES[1:])
    assert last_days(slate) == ("Last game days: Dec 3 2/2 (1 from the backup) · Dec 2 2/2", "")
    # With no regular save at all (the Mac asleep through the lock run), the backup has both: still nothing missed.
    with closing(sqlite3.connect(slate.database)) as conn:
        conn.execute("DELETE FROM predictions WHERE game_date = '2026-12-03'")
        conn.commit()
    asleep = [{"event": "start", "run_id": "r", "day": "2026-12-03", "kind": "lock", "at": "2026-12-03T23:30:00Z"},
              {"event": "end", "run_id": "r", "day": "2026-12-03", "kind": "lock", "at": "2026-12-04T01:05:00Z",
               "outcome": "tipped", "seconds": 18.0, "slept": 94}]
    records = [INSTALLED_DEC1, *asleep]
    # The day says why the backup was needed (its lock run slept), but isn't missed: no line under it.
    assert last_days(slate, records) == ("Last game days: Dec 3 2/2 (2 from the backup, Mac asleep) · Dec 2 2/2", "")
    # Without margin's backup of the 7:30 game, that game is missed, and the day says why.
    with closing(sqlite3.connect(slate.database)) as conn:
        conn.execute(f"DELETE FROM {forecast.BACKUP_TABLE} WHERE game_id = '0022600101' AND model = 'margin'")
        conn.commit()
    line, why = last_days(slate, records)
    assert line == "Last game days: Dec 3 1/2 (1 from the backup, Mac asleep) · Dec 2 2/2"
    assert why.startswith("  Missed games: Dec 3: the Mac slept through saving. Keep the Mac awake")


def test_the_challenger_is_counted_on_its_own_backups_too(slate):
    # margin2 has only backups of Dec 3: both are graded on them (none is compared: a backup never pairs with a
    # regular save), so the day isn't missed, and the line says margin2 needed the backup for them.
    saved_late(slate, DEC2_GAMES, day="2026-12-02", locked="2026-12-02T23:00:00Z")
    saved_late(slate, DEC3_GAMES, locked="2026-12-03T23:31:00Z", models=BACKED)
    backed_up(slate, models=("margin2",))
    assert last_days(slate) == ("Last game days: Dec 3 2/2 (margin2 2 from the backup) · Dec 2 2/2", "")
    # Without a backup of the 8:00 PM game, margin2 has 1 of the 2 graded: short of the others, so missed.
    with closing(sqlite3.connect(slate.database)) as conn:
        conn.execute(f"DELETE FROM {forecast.BACKUP_TABLE} WHERE game_id = '0022600102'")
        conn.commit()
    line, why = last_days(slate)
    assert line == "Last game days: Dec 3 2/2 (margin2 1/2) · Dec 2 2/2"
    assert why.startswith("  Missed games: Dec 3: ")


def test_the_status_reads_a_database_without_the_backup_table(slate, guard_passes):
    saved_late(slate, DEC3_GAMES[1:])
    with closing(sqlite3.connect(slate.database)) as conn:
        conn.execute(f"DROP TABLE {forecast.BACKUP_TABLE}")
        conn.commit()
    assert last_days(slate)[0] == "Last game days: Dec 3 1/2 · Dec 2 0/2"
    autorun_entry.append_record(autorun.paths(slate).runs, INSTALLED_DEC1)
    view, _, _, lines = status_at(slate, "2026-12-04T02:00Z")
    assert (view.text, view.backed) == ("missed 1 of 2", 0)
    assert not any(line.startswith("Can't read") for line in lines)


def test_auto_status_says_so_when_no_game_day_came_before_today(cfg, guard_passes):
    # It used to give a string where two lines were expected, and the status said it couldn't read the database.
    with closing(store.connect(cfg.database)) as conn:
        add_game(conn, "0022600101", "2026-12-03", "2026-12-04T00:30:00Z")
        conn.commit()
    lines = status_at(cfg, NOON)[3]
    assert "Last game days: none" in lines and not any(line.startswith("Can't read") for line in lines)


# --- what the review found (Dec 19, 2026) ----------------------------------------------------------

def test_a_backup_the_git_guard_skips_sends_no_notice_and_leaves_the_day_to_the_lock_run(day_of):
    # Noon: config.yaml has uncommitted edits, so the backup is skipped. No notice: the day's one 'code' notice
    # must stay for the lock run, and the row stays plain (the lock runs may still save the day).
    day_of.git_problem = "uncommitted changes in config.yaml"
    day_of.now = at(NOON)
    assert day_of.tick() == 0 and day_of.children == []
    (skipped,) = day_of.records("skip")
    assert (skipped["kind"], skipped["reason"], day_of.sent) == ("backup", "code_not_committed", [])
    view = status_at(day_of.cfg, "2026-12-03T17:05Z")[0]
    assert (view.level, view.text) == ("plain", "runs 6:30 PM ET")
    day_of.now = at("2026-12-03T23:30Z")   # still uncommitted when the window opens: the lock run's skip says so
    day_of.tick()
    assert day_of.sent == ["Today's forecasts won't be saved automatically: uncommitted changes in config.yaml. "
                           "Commit on main, or run nba update yourself."]
    assert status_at(day_of.cfg, "2026-12-03T23:35Z")[0].text == "not saved: code not committed"


def ends_at(monkeypatch, check, when):
    """The backup child finishes at `when` (the Mac slept in it, or a download hung)."""
    finish = BackupChild.finish

    def late(self):
        finish(self)
        if self.arg("--kind") == "backup":
            check.now = at(when)

    monkeypatch.setattr(BackupChild, "finish", late)


def test_a_backup_the_mac_slept_in_is_followed_by_the_lock_run_in_the_same_check(day_of, monkeypatch):
    # The noon backup starts, the lid closes, and the Mac wakes at 6:50 PM ET, inside the window. launchd starts
    # no check while this one runs, so this check runs the lock run itself instead of leaving it to 7:00.
    ends_at(monkeypatch, day_of, "2026-12-03T23:50Z")
    day_of.now = at(NOON)
    assert day_of.tick() == 0
    assert [c.arg("--kind") for c in day_of.children] == ["backup", "lock"]
    assert [(r["kind"], r["number"]) for r in day_of.records("start")] == [("backup", 1), ("lock", 1)]
    assert [r["outcome"] for r in day_of.records("end")] == ["saved", "saved"]


def test_a_backup_that_ends_just_before_the_window_stays_up_for_it(day_of, monkeypatch):
    # The 5:45 PM ET backup ends at 6:20, after the 6:15 check that would have stayed up for the 6:30 window
    # (launchd skipped it): this check stays awake until 6:30 and runs the lock run.
    ends_at(monkeypatch, day_of, "2026-12-03T23:20Z")
    day_of.now = at("2026-12-03T22:45Z")
    day_of.tick()
    assert [c.arg("--kind") for c in day_of.children] == ["backup", "lock"]
    assert day_of.slept == [at("2026-12-03T23:30Z")] and day_of.awake == [autorun.AWAKE_CAP] * 2


def test_after_a_normal_backup_the_check_only_reads_again(day_of):
    day_of.now = at(NOON)
    day_of.tick()
    assert len(day_of.children) == 1 and day_of.slept == [] and day_of.awake == [autorun.AWAKE_CAP]


def test_no_backup_is_promised_when_its_start_is_within_30_minutes_of_the_window():
    early = day_state("2026-12-10", game("1", "2026-12-10T14:30Z"))   # 9:30 AM EST: the window opens at 8:30
    for now in ("2026-12-10T12:00Z", "2026-12-10T13:00Z"):          # the backup could only start at 8:00
        decision = decide(at(now), early, [], SETTINGS)
        assert decision.action == "wait" and "backup" not in decision.reason
    assert autorun.backup_text(early, [], SETTINGS, at("2026-12-10T12:00Z")) == (
        "none: the lock runs save from 8:30 AM ET (7:30 AM CST)")


def test_the_backup_line_says_what_happened_on_every_kind_of_day():
    tips = ("2026-12-04T00:30Z", "2026-12-04T01:00Z")
    text = lambda games, now, tries=(), s=SETTINGS: autorun.backup_text(day_state("2026-12-03", *games), list(tries),
                                                                         s, at(now))
    night = "2026-12-04T04:00Z"   # 11:00 PM ET: both games have tipped
    failed = [tried(NOON, "download_failed", "backup"), tried("2026-12-03T17:15Z", "download_failed", "backup")]
    assert text([game("1", tips[0]), game("2", tips[1])], night) == "none saved (none ran before the games tipped)"
    assert text([game("1", tips[0]), game("2", tips[1])], night, failed) == (
        "none saved; the last try didn't save (stats.nba.com didn't answer, 11:15 AM CST)")
    assert text([game("1", tips[0], models=BACKED), game("2", tips[1], models=BACKED)], night) == (
        "not needed (every game saved)")
    one = replace(tried(NOON, "saved", "backup"), end={"saved": {"elo": 1}, "locked_at": {"elo": "2026-12-03T17:01:10Z",
                                                                                         "margin": "2026-12-03T17:01:12Z"}})
    partly = [game("1", tips[0], backups=BACKED), game("2", tips[1])]   # a game added after the noon backup
    assert text(partly, "2026-12-03T17:15Z", [one]) == "1 of 2 game(s) saved at 11:01 AM CST; due now"
    stale = [one, tried("2026-12-03T23:30Z", "stale")]   # the lock runs have ended: no backup either
    assert text(partly, "2026-12-03T23:00Z", stale) == "1 of 2 game(s) saved at 11:01 AM CST; none today (no more " \
                                                       "automatic tries today)"


def test_a_missed_day_with_only_failed_backups_says_no_lock_run_started():
    backups = [tried(NOON, "download_failed", "backup"), tried("2026-12-03T17:15Z", "download_failed", "backup")]
    assert autorun_status.missed_why(backups) == autorun_status.NO_LOCK_RUN
    assert autorun_status.missed_why([]) == autorun_status.NO_RUN


def test_a_backup_counts_only_once_its_game_has_tipped(conn):
    # Between the noon backup and the lock run, the regular save may still come: the backup isn't the game's
    # forecast yet, anywhere (the log, the cards, the backup head-to-head).
    graded(conn, "a", status="scheduled")   # tips at 7:30 PM ET on Dec 3
    saved(conn, forecast.BACKUP_TABLE, "a", "margin", "2026-12-03T17:00:00Z", 0.6)
    saved(conn, forecast.BACKUP_TABLE, "a", "margin2", "2026-12-03T17:00:30Z", 0.7)
    before, after = at("2026-12-04T00:00Z"), at("2026-12-04T00:31Z")
    assert forecast.prediction_log(conn, "margin", now=before).empty
    assert list(forecast.prediction_log(conn, "margin", now=after)["backup"]) == [True]
    assert forecast.saved_picks(conn, "2026-12-03", "margin", now=before) == {}
    assert forecast.saved_picks(conn, "2026-12-03", "margin", now=after)["a"]["backup"] is True
    assert forecast.head_to_head(conn, "margin", "margin2", now=before)["backup"] is None
    assert forecast.head_to_head(conn, "margin", "margin2", now=after)["backup"]["pending"] == 1


def test_saved_picks_follow_a_game_moved_to_another_day(conn):
    # Saved on Dec 3, postponed to Dec 5 (same id): Dec 5's card grades the Dec 3 save, as nba log does.
    graded(conn, "a", day="2026-12-05")
    saved(conn, "predictions", "a", "margin", "2026-12-03T23:30:00Z", 0.6)
    saved(conn, forecast.BACKUP_TABLE, "a", "margin", "2026-12-03T17:00:00Z", 0.9)
    picks = forecast.saved_picks(conn, "2026-12-05", "margin", now=at("2026-12-06T12:00Z"))
    assert (picks["a"]["home_prob"], picks["a"]["backup"]) == (0.6, False)
    assert forecast.saved_picks(conn, "2026-12-03", "margin") == {}
    assert list(forecast.prediction_log(conn, "margin")["home_prob"]) == [0.6]


# --- what the recheck found ---------------------------------------------------------------------------

def test_the_check_writes_its_heartbeat_before_waiting_for_the_window_after_a_backup(day_of, monkeypatch):
    # The 5:45 PM ET backup ends at 6:20; the check then waits until 6:30. Without a fresh heartbeat the status
    # would read 'no check-in since 5:45 PM ET' (over 20 minutes) while it waits.
    ends_at(monkeypatch, day_of, "2026-12-03T23:20Z")
    beats, sleep = [], day_of.sleep_until
    monkeypatch.setattr(autorun, "sleep_until",
                        lambda moment: beats.append(autorun.last_heartbeat(autorun.paths(day_of.cfg))) or sleep(moment))
    day_of.now = at("2026-12-03T22:45Z")
    day_of.tick()
    assert beats == [at("2026-12-03T23:20Z")] and [c.arg("--kind") for c in day_of.children] == ["backup", "lock"]


def test_a_backup_that_ran_clears_an_earlier_code_skip_and_a_skipped_one_doesnt_count():
    skip = {"event": "skip", "day": "2026-12-03", "at": "2026-12-03T16:45:00Z", "reason": "code_not_committed",
            "kind": "lock", "detail": "uncommitted changes in config.yaml"}
    assert autorun_status.code_skip([skip], D, []) == "uncommitted changes in config.yaml"
    assert autorun_status.code_skip([skip], D, [tried(NOON, "saved", "backup")]) == ""   # it passed the git guard
    skipped_backup = {**skip, "at": "2026-12-03T17:15:00Z", "kind": "backup"}
    assert autorun_status.code_skip([skip, skipped_backup], D, []) == "uncommitted changes in config.yaml"
    assert autorun_status.code_skip([skipped_backup], D, []) == ""


@pytest.mark.parametrize("failed_at, now", [("2026-12-03T22:45Z", "2026-12-03T22:50Z"),    # retry from 5:55 PM ET
                                            ("2026-12-03T22:52Z", "2026-12-03T22:55Z")])   # retry from 6:02 PM ET
def test_no_retry_is_promised_that_no_check_could_start_in_time(failed_at, now):
    # The window opens at 6:30 PM ET, so the last check that may start a backup is 5:45: no quarter-hour check
    # after either retry time is more than 30 minutes before it.
    tries = [tried(failed_at, "download_failed", "backup")]
    decision = decide(at(now), DEC3, tries, SETTINGS)
    assert decision.action == "wait" and "backup" not in decision.reason
    assert autorun.backup_text(DEC3, tries, SETTINGS, at(now)).startswith(
        "none: the lock runs save from 6:30 PM ET (5:30 PM CST); the last try didn't save")


# --- what Dec 20-21, 2026 showed: a try still going, the challenger's backups, the next backup --------
# The first live backups each took about 95 minutes (the Mac asleep, Power Nap's short wakes carrying them),
# and Dec 20's lock run saved after the first tip: the noon backup had the games it lost, for every model.

def start(run_id, at_, kind="backup", day="2026-12-03"):
    return {"event": "start", "run_id": run_id, "day": day, "kind": kind, "at": at_}


def test_a_try_still_going_reads_running_only_while_the_automatic_update_holds_the_lock():
    holder = {"holder": autorun.AUTOMATIC, "pid": 1, "since": "2026-12-03T17:00:00Z"}
    outcomes = lambda records, h: [t.outcome for t in autorun.read_tries(records, D, h)]
    first = start("b1", "2026-12-03T17:00:05Z")
    assert outcomes([first], None) == ["interrupted"]                  # no holder asked: cut off, as before
    assert outcomes([first], holder) == ["running"]
    assert outcomes([first], {**holder, "holder": "nba update"}) == ["interrupted"]   # someone else holds it
    assert outcomes([first], {**holder, "since": "2026-12-03T17:15:00Z"}) == ["interrupted"]   # taken after it began
    assert outcomes([first, {"event": "end", "run_id": "b1", "outcome": "saved"}], holder) == ["saved"]
    # Only the newest start can be going: an older one with no end record was cut off.
    second = start("l1", "2026-12-03T23:30:05Z", kind="lock")
    assert outcomes([first, second], {**holder, "since": "2026-12-03T23:30:00Z"}) == ["interrupted", "running"]
    # The usual case: both stamped to the second, in the same one (Dec 21, 2026's lock and start: 17:13:18Z).
    assert outcomes([start("b2", "2026-12-03T17:00:00Z")], holder) == ["running"]
    # A holder with no readable since tells nothing, and a run going for another Eastern day isn't one of D's.
    assert outcomes([first], {"holder": autorun.AUTOMATIC, "pid": 1}) == ["interrupted"]
    tomorrow = start("x1", "2026-12-04T05:00:05Z", day="2026-12-04")
    assert outcomes([first, tomorrow], {**holder, "since": "2026-12-04T05:00:00Z"}) == ["interrupted"]


def test_a_check_decides_wait_while_a_try_is_still_going():
    going = [tried(NOON, autorun.RUNNING, "backup")]
    for now in ("2026-12-03T17:05Z", "2026-12-03T17:25Z"):   # within 10 minutes and after: never 'backup 2 of 2'
        decision = decide(at(now), DEC3, going, SETTINGS)
        assert (decision.action, decision.reason) == (
            "wait", "3 open; first tip 7:30 PM ET; a backup run has been going since 12:00 PM ET")
    lock = [tried("2026-12-03T23:30Z", autorun.RUNNING)]
    assert decide(at("2026-12-03T23:50Z"), DEC3, lock, SETTINGS).reason.endswith(
        "a lock run has been going since 6:30 PM ET")


def test_the_backup_line_says_running_not_cut_off_or_due_again():
    two = day_state("2026-12-03", game("1", "2026-12-04T00:30Z"), game("2", "2026-12-04T01:00Z"))
    going = [tried(NOON, autorun.RUNNING, "backup")]
    assert autorun.backup_text(two, going, SETTINGS, at("2026-12-03T17:25Z")) == "running since 11:00 AM CST"
    # Its models save as they finish: elo's and margin's backups are in, margin2's still to come.
    half = day_state("2026-12-03", game("1", "2026-12-04T00:30Z", backups=BACKED),
                     game("2", "2026-12-04T01:00Z", backups=BACKED))
    assert autorun.backup_text(half, going, SETTINGS, at("2026-12-03T17:25Z")) == (
        "2 of 2 game(s) saved; running since 11:00 AM CST")


def test_the_status_and_dry_run_show_a_backup_still_going(slate, guard_passes, monkeypatch):
    # 12:25 PM ET: the noon backup's check still holds the run lock (the Mac asleep in it, as on Dec 20).
    p = autorun.paths(slate)
    autorun_entry.append_record(p.runs, INSTALLED_DEC1)
    autorun_entry.append_record(p.runs, start("b1", "2026-12-03T17:00:05Z"))
    monkeypatch.setattr(forecast, "utc_now", lambda: at(NOON))   # when the check took the lock
    with autorun.run_lock(p.lock, autorun.AUTOMATIC, wait=False):
        view, _, _, lines = status_at(slate, "2026-12-03T17:25Z")
        dry = autorun.explain(slate, at("2026-12-03T17:25Z"), live=True)
        later = autorun.explain(slate, at("2026-12-03T23:30Z"))   # --at another moment: the lock says nothing of it
    assert view.text == "running since 12:00 PM ET"
    assert "Decision: lock. 2 open; first tip 7:30 PM ET; lock run 1 of 4." in later
    assert lines[2:4] == ["  Backup: running since 11:00 AM CST", "  Tries: none yet (at most 4 a day)"]
    assert "Backup today: running since 11:00 AM CST" in dry
    assert "Decision: wait. 2 open; first tip 7:30 PM ET; a backup run has been going since 12:00 PM ET." in dry
    # Once the lock is let go with no end record, the run was cut off, as before.
    lines = status_at(slate, "2026-12-03T17:25Z")[3]
    assert lines[2].startswith("  Backup: due now; the last try didn't save (the run was cut off")


def test_the_tries_line_says_a_lock_run_is_running(slate, guard_passes, monkeypatch):
    p = autorun.paths(slate)
    autorun_entry.append_record(p.runs, start("l1", "2026-12-03T23:30:05Z", kind="lock"))
    monkeypatch.setattr(forecast, "utc_now", lambda: at("2026-12-03T23:30Z"))
    with autorun.run_lock(p.lock, autorun.AUTOMATIC, wait=False):
        lines = status_at(slate, "2026-12-03T23:40Z")[3]
        dry = autorun.explain(slate, at("2026-12-03T23:40Z"), live=True)
    assert "  Tries: 1 of 4 · 5:30 PM CST lock running" in lines
    assert "Tries today: 1 of 4: lock at 5:30 PM CST running" in dry


def test_a_due_backup_names_the_git_guard_that_skips_it(slate, monkeypatch):
    two = day_state("2026-12-03", game("1", "2026-12-04T00:30Z"), game("2", "2026-12-04T01:00Z"))
    assert autorun.backup_text(two, [], SETTINGS, at(NOON), "uncommitted changes in src") == (
        "due now (the git guard skips it: uncommitted changes in src)")
    monkeypatch.setattr(autorun, "git_check", lambda root: "uncommitted changes in src")
    lines = status_at(slate, NOON)[3]
    assert "  Backup: due now (the git guard skips it: uncommitted changes in src)" in lines
    assert lines[-2] == ("Problems: the git guard would skip the automatic runs: uncommitted changes in src "
                         "(commit on main)")


def test_the_next_line_gives_the_backup_time_too(slate):
    with closing(sqlite3.connect(slate.database)) as conn:
        line = lambda cfg: autorun_status.next_day_line(conn, cfg, D - timedelta(days=1), at("2026-12-03T03:00Z"))
        assert line(slate) == ("Next: Thu Dec 3 · 2 game(s) · backup from 12:00 PM ET (11:00 AM CST) · runs from "
                               "6:30 PM ET (5:30 PM CST)")
        assert line(replace(slate, auto=AutoSettings(backup=False))) == (
            "Next: Thu Dec 3 · 2 game(s) · runs from 6:30 PM ET (5:30 PM CST)")


def test_dec_20s_holds_and_backup_sentence():
    # Dec 20, 2026 in small: no regular save of the 7:30 game, and only elo's and margin's of the 8:00 one.
    state = day_state("2026-12-03", game("1", "2026-12-04T00:30Z", backups=MODELS),
                      game("2", "2026-12-04T01:00Z", models=BACKED, backups=MODELS))
    to_tip, now = {"1", "2"}, at("2026-12-04T02:00Z")
    t1, t2 = at("2026-12-04T00:30Z"), at("2026-12-04T01:00Z")
    assert autorun.lost_tips(state, now, to_tip) == [t1]   # the required models'
    holds = autorun.holds_by_model(state, now, to_tip, MODELS)
    assert holds == {"elo": (["1"], ["1"]), "margin": (["1"], ["1"]), "margin2": (["1", "2"], ["1", "2"])}
    assert autorun.backed_text(holds) == (" The backup saved earlier today has both games that tipped, so they are "
                                          "still graded.")


def test_games_that_tip_together_count_one_by_one():
    # Most evenings open with several games at one tip: Dec 21, 2026 had three at 7:00 PM ET and
    # Dec 17 two. The backup sentence counts the games, not their tips.
    tip = "2026-12-04T00:30Z"

    def holds(*backed):   # both 7:30 games lost by every model; `backed` (game id, models) says whose backup has each
        has = dict(backed)
        state = day_state("2026-12-03", *(game(g, tip, backups=has.get(g, ())) for g in ("1", "2")))
        return autorun.holds_by_model(state, at("2026-12-04T01:00Z"), {"1", "2"}, MODELS)

    both = holds(("1", MODELS), ("2", MODELS))
    assert both == {m: (["1", "2"], ["1", "2"]) for m in MODELS}
    assert autorun.backed_text(both) == (" The backup saved earlier today has both games that tipped, so they are "
                                         "still graded.")
    # A game added to the schedule after the backup ran: the backup has only the other one.
    assert autorun.backed_text(holds(("1", MODELS))) == (" The backup saved earlier today has 1 of the 2 games that "
                                                         "tipped, so that one is still graded.")
    # margin2's backup lacks one of the two that elo's and margin's have.
    assert autorun.backed_text(holds(("1", MODELS), ("2", BACKED))) == (
        " The backup saved earlier today has elo's and margin's, and 1 of margin2's 2, so those are still graded.")


def test_the_backup_sentence_says_whose_when_it_has_some_models_games_and_not_others():
    # Dec 20 with margin2 left out of the backup: elo's and margin's lost game is still graded on theirs.
    none = {"elo": (["1"], ["1"]), "margin": (["1"], ["1"]), "margin2": (["1", "2"], [])}
    assert autorun.backed_text(none) == (" The backup saved earlier today has elo's and margin's, so those are still "
                                         "graded, but not margin2's.")
    some = {"elo": (["1"], ["1"]), "margin": (["1"], ["1"]), "margin2": (["1", "2"], ["2"])}
    assert autorun.backed_text(some) == (" The backup saved earlier today has elo's and margin's, and 1 of margin2's "
                                         "2, so those are still graded.")


@pytest.mark.parametrize("games, kept, tail", [
    (1, 1, "has the game that tipped, so it is still graded."),
    (2, 2, "has both games that tipped, so they are still graded."),
    (3, 3, "has all 3 games that tipped, so they are still graded."),
    (2, 1, "has 1 of the 2 games that tipped, so that one is still graded."),
    (3, 2, "has 2 of the 3 games that tipped, so those are still graded."),
])
def test_the_backup_sentence_counts_whole_games(games, kept, tail):
    ids = [str(i) for i in range(1, games + 1)]
    holds = {m: (ids, ids[:kept]) for m in MODELS}   # each game in every model's backup, or in none
    assert autorun.backed_text(holds) == f" The backup saved earlier today {tail}"
    assert autorun.backed_text({m: (ids, []) for m in MODELS}) == ""
    assert autorun.backed_text({}) == ""


def test_a_warning_about_the_challengers_lost_game_says_its_backup_has_it(cfg):
    tip = at("2026-12-04T00:30Z")
    end = ended("saved", saved={"elo": 2, "margin": 2, "margin2": 1}, gaps={"margin2": 1}, tipped={"margin2": 1})
    holds = {"margin2": (["1"], ["1"])}
    (kind, text), = autorun.notices_due(cfg, D, at("2026-12-04T01:00Z"), end, [], [], lost=[], holds=holds)
    assert kind == "warning"
    assert text == ("Dec 3 saved, but margin2 missed 1 game(s) (finished after they tipped). The backup saved earlier "
                    "today has the game that tipped, so it is still graded.")
    # A warning that names no missed game (only an old injury report) says nothing of the backup.
    stale = ended("saved", saved={"elo": 2, "margin": 2, "margin2": 2}, report_current=False)
    (_, text), = autorun.notices_due(cfg, D, at("2026-12-04T01:00Z"), stale, [], [], holds=holds)
    assert "backup" not in text


def test_the_challengers_line_says_its_backup_has_the_game_it_lacks(slate, guard_passes):
    # elo and margin saved both games at 6:20 PM CST; margin2 only the 8:00 one at 6:32, after the 7:30 tipped.
    autorun_entry.append_record(autorun.paths(slate).runs, INSTALLED_DEC1)
    backed_up(slate)
    saved_late(slate, DEC3_GAMES, locked="2026-12-04T00:20:00Z", models=BACKED)
    saved_late(slate, DEC3_GAMES[1:], locked="2026-12-04T00:32:00Z", models=("margin2",))
    view = status_at(slate, "2026-12-04T02:00Z")[0]
    assert (view.level, view.text) == ("warn", "saved 7:20 PM ET · 2/2 · margin2 1/2")
    assert view.line == ("Dec 3: 2 of 2 games saved at 6:20 PM CST; margin2 saved 1 of 2 at 6:32 PM CST (1 tipped "
                         "before it saved); its backup has the game margin saved and it didn't, so it is still graded")


def test_dec_20_reads_graded_on_the_backup_not_missed(slate):
    # The lock run slept; elo and margin saved the 8:00 game after the 7:30 tipped, margin2 neither. The noon
    # backup had both games for every model: every game is graded, so the day isn't missed, and it says why.
    saved_late(slate, DEC2_GAMES, day="2026-12-02", locked="2026-12-02T23:00:00Z")
    backed_up(slate)
    saved_late(slate, DEC3_GAMES[1:], models=BACKED)
    asleep = [{"event": "start", "run_id": "r", "day": "2026-12-03", "kind": "lock", "at": "2026-12-03T23:30:00Z"},
              {"event": "end", "run_id": "r", "day": "2026-12-03", "kind": "lock", "at": "2026-12-04T00:47:00Z",
               "outcome": "saved", "seconds": 60.0, "slept": 76}]
    assert last_days(slate, [INSTALLED_DEC1, *asleep]) == (
        "Last game days: Dec 3 2/2 (1 from the backup, margin2 2 from the backup, Mac asleep) · Dec 2 2/2", "")


def test_today_says_when_margin2_has_no_forecast_of_a_game_graded_on_the_others_backup(slate, guard_passes):
    # margin2 was left out of the backup of the 7:30 game, which elo and margin are graded on (no regular save),
    # and saved neither game itself; its backup has the 8:00 one, which elo and margin saved at 6:31 PM CST.
    autorun_entry.append_record(autorun.paths(slate).runs, INSTALLED_DEC1)
    backed_up(slate, DEC3_GAMES[:1], models=BACKED)
    backed_up(slate, DEC3_GAMES[1:])
    saved_late(slate, DEC3_GAMES[1:], models=BACKED)
    view = status_at(slate, "2026-12-04T02:00Z")[0]
    assert (view.level, view.text) == ("warn", "saved 7:31 PM ET · 1/2 · backup 1 · margin2 0/2")
    assert view.line == ("Dec 3: 1 of 2 games saved at 6:31 PM CST; 1 tipped before the regular save and is graded on "
                         "the backup; margin2 saved none; its backup has the game margin saved and it didn't, so it is "
                         "still graded; it has no forecast of the game graded on the others' backup")
    # The next day agrees: margin2 has 1 of the 2 graded, so the day is missed for it.
    line, why = last_days(slate)
    assert line == "Last game days: Dec 3 2/2 (1 from the backup, margin2 1/2) · Dec 2 0/2"
    assert why.startswith("  Missed games: ")


def test_margin2s_line_counts_only_the_games_margin_saved_and_it_didnt(slate, guard_passes):
    autorun_entry.append_record(autorun.paths(slate).runs, INSTALLED_DEC1)
    saved_late(slate, DEC3_GAMES, locked="2026-12-04T00:20:00Z", models=BACKED)
    backed_up(slate, DEC3_GAMES[1:], models=("margin2",))   # its backup has the 8:00 game, not the 7:30
    view = status_at(slate, "2026-12-04T02:00Z")[0]
    assert view.line.endswith("; margin2 saved none; its backup has 1 of the 2 games margin saved and it didn't, so "
                              "that one is still graded")


def test_the_next_line_reads_the_next_day_from_its_own_midnight(slate):
    # Fri Dec 4: a game at the NBA's 12:00 AM ET placeholder time counts as tipped, as its own checks will read it,
    # so the 7:00 PM game sets the times. Sat Dec 5: a 9:30 AM ET first tip leaves the backup no time before its window.
    with closing(sqlite3.connect(slate.database)) as conn:
        add_game(conn, "0022600111", "2026-12-04", "2026-12-04T05:00:00Z")
        add_game(conn, "0022600112", "2026-12-04", "2026-12-05T00:00:00Z")
        add_game(conn, "0022600121", "2026-12-05", "2026-12-05T14:30:00Z")
        conn.commit()
        assert autorun_status.next_day_line(conn, slate, D, at("2026-12-04T03:00Z")) == (
            "Next: Fri Dec 4 · 2 game(s) · backup from 12:00 PM ET (11:00 AM CST) · runs from 6:00 PM ET (5:00 PM CST)")
        assert autorun_status.next_day_line(conn, slate, D + timedelta(days=1), at("2026-12-05T03:00Z")) == (
            "Next: Sat Dec 5 · 1 game(s) · runs from 8:30 AM ET (7:30 AM CST)")
