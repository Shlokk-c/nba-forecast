"""The automatic update (autorun.py and autorun_entry.py): the rule (decide), one try (attempt),
one check (tick), its notices, the run lock and the entry module launchd starts.

Nothing here downloads, starts a launchd job or shows a notification: conftest's session guard
refuses every system seam, and each test that needs one passes its own fake. Times shown in
"this Mac's zone" read as Chicago's (CST), whatever zone runs the tests.
"""

import ast
import json
import os
import plistlib
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import yaml
from conftest import ABBR, BOS, LAL, MIN, NYK

from nbaforecast import autorun, autorun_entry, autorun_status, forecast, launchd
from nbaforecast.autorun import DayState, Game, Try, decide
from nbaforecast.config import PROJECT_ROOT, AutoSettings, load_config
from nbaforecast.data import injuries, store
from nbaforecast.data.fetch import FetchError
from nbaforecast.data.update import SeasonResult, SuspectData, UpdateReport

# The real seams, kept before conftest's session guard replaces them (pytest imports every test
# module before any fixture runs), for the tests that check them with fakes inside.
REAL_NOTIFY = autorun_entry.notify
REAL_RUN_TOOL = autorun.run_tool
REAL_RUN_CHECK = autorun.run_check
JOB_ON = launchd.JobState(True, True, True, False)   # installed here, loaded, switched on

UTC = timezone.utc
SETTINGS = AutoSettings()
D = date(2026, 12, 3)                                       # Thursday, Dec 3, 2026
TIPS = ("2026-12-04T00:30:00Z", "2026-12-04T01:00:00Z")    # 7:30 and 8:00 PM ET


def at(text: str) -> datetime:
    moment = datetime.fromisoformat(text)
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def game(game_id, tip, models=(), status="scheduled", backups=()):
    return Game(game_id, at(tip) if tip else None, status, frozenset(models), frozenset(backups))


def day_state(day, *games, required=("elo", "margin"), newest=None, tomorrow=0, nearby=20):
    return DayState(date.fromisoformat(day), tuple(games), required, at(newest) if newest else None, tomorrow, nearby)


def tried(started, outcome, kind="lock"):
    started = at(started) if isinstance(started, str) else started
    return Try(started.isoformat(), kind, started, outcome)


# Dec 3, 2026: games at 7:30, 8:00 and 10:00 PM ET, none saved yet.
DEC3 = day_state("2026-12-03", game("1", "2026-12-04T00:30Z"), game("2", "2026-12-04T01:00Z"),
                 game("3", "2026-12-04T03:00Z"))


@pytest.fixture(autouse=True)
def chicago(monkeypatch):
    monkeypatch.setattr(autorun, "LOCAL_ZONE", ZoneInfo("America/Chicago"))


@pytest.fixture
def cfg(tmp_path):
    """The project's settings with the database (and so data/auto) in a temp folder."""
    return replace(load_config(), database=tmp_path / "data" / "nba.sqlite", raw_cache_dir=tmp_path / "data" / "raw",
                   main_model="margin")


# --- a small database ---------------------------------------------------------------------

def add_game(conn, game_id, day, tip, status="scheduled", home=LAL, away=MIN):
    conn.execute("INSERT INTO games (game_id, season, game_date, tip_utc, game_type, status, home_team_id, "
                 "away_team_id) VALUES (?, 2026, ?, ?, 'regular', ?, ?, ?)", (game_id, day, tip, status, home, away))


def add_prediction(conn, game_id, day, model, locked="2026-12-03T23:31:00Z"):
    conn.execute("INSERT OR IGNORE INTO predictions (game_id, model, locked_at_utc, game_date, home_team_id, "
                 "away_team_id, home_prob, home_margin, settings) VALUES (?, ?, ?, ?, 1, 2, 0.5, 0.0, '{}')",
                 (game_id, model, locked, day))


def add_download(conn, when, from_cache=0, kind="schedule"):
    conn.execute("INSERT OR REPLACE INTO fetch_log VALUES (?, 2026, 'Regular Season', ?, 10, ?)", (kind, when, from_cache))


def add_report(conn, published, day, player="Doe, John"):
    conn.execute("INSERT OR IGNORE INTO injury_reports (published_utc, game_date, team_name, player_name, status) "
                 "VALUES (?, ?, 'Lakers', ?, 'Out')", (published, day, player))


def save_open_games(conn, day, model):
    """Save a forecast from `model` for each of `day`'s games still to tip (as a lock run would)."""
    now = forecast.utc_stamp(forecast.utc_now())
    rows = conn.execute("SELECT game_id FROM games WHERE game_date = ? AND status = 'scheduled' AND tip_utc > ?",
                        (day.isoformat(), now)).fetchall()
    for (game_id,) in rows:
        add_prediction(conn, game_id, day.isoformat(), model)
    conn.commit()
    return len(rows)


def locked_count(cfg) -> int:
    with closing(sqlite3.connect(cfg.database)) as conn:
        return conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]


@pytest.fixture
def slate(cfg):
    """Dec 3, 2026: last night's two games final, tonight's two (7:30 and 8:00 PM ET) to play."""
    conn = store.connect(cfg.database)
    store.upsert(conn, "team_seasons", pd.DataFrame([{"season": 2026, "team_id": t, "team_abbr": a, "team_name": a}
                                                     for t, a in ABBR.items()]), ["season", "team_id"])
    add_game(conn, "0022600091", "2026-12-02", "2026-12-03T00:30:00Z", "final", LAL, MIN)
    add_game(conn, "0022600092", "2026-12-02", "2026-12-03T01:00:00Z", "final", BOS, NYK)
    add_game(conn, "0022600101", "2026-12-03", TIPS[0], "scheduled", LAL, BOS)
    add_game(conn, "0022600102", "2026-12-03", TIPS[1], "scheduled", MIN, NYK)
    conn.commit()
    conn.close()
    return cfg


# --- the window and decide() on the plan's examples -----------------------------------------

@pytest.mark.parametrize("now, action, opens, last", [
    ("2026-12-03T05:15Z", "wait", "2026-12-03T23:30Z", False),   # 12:15 AM ET
    ("2026-12-03T23:15Z", "wait", "2026-12-03T23:30Z", False),   # 6:15 PM ET: the window opens in 15 minutes
    ("2026-12-03T23:28Z", "lock", None, False),                  # 2 minutes early counts as on time
    ("2026-12-03T23:30Z", "lock", None, False),                  # 6:30 PM ET
    ("2026-12-04T00:15Z", "lock", None, True),                   # 7:15 PM ET: the next check would be too late
])
def test_dec_3_runs_from_an_hour_before_the_first_tip(now, action, opens, last):
    decision = decide(at(now), DEC3, [], SETTINGS)
    assert (decision.action, decision.opens_at, decision.last_chance) == (action, at(opens) if opens else None, last)
    assert decision.first_tip == at("2026-12-04T00:30Z") and decision.open_games == 3


@pytest.mark.parametrize("now, last", [
    ("2026-12-03T23:40Z", False),   # 6:40 PM ET: the check after it (6:55) still comes 35 minutes before 7:30
    ("2026-12-03T23:41Z", True),    # 6:41 PM ET: the check after it would come 34 minutes before
    ("2026-12-03T23:45Z", True),    # 6:45 PM ET, the walkthrough's second try
])
def test_after_one_deferral_the_next_try_is_the_last_chance(now, last):
    # 6:30 PM ET deferred (no current report). The last chance is a try after which the next check
    # would come less than 35 minutes before the first tip, so a day defers at most once.
    deferred = [tried("2026-12-03T23:30Z", "deferred_no_report")]
    decision = decide(at(now), DEC3, deferred, SETTINGS)
    assert (decision.action, decision.last_chance) == ("lock", last)
    assert decision.reason.endswith("lock run 2 of 4" + (" (last chance)" if last else ""))


def test_with_two_tries_a_day_the_second_is_the_last_chance():
    settings = AutoSettings(tries_per_day=2, lead_minutes=180)   # a long window: only the count decides
    state = day_state("2026-12-03", game("1", "2026-12-04T03:00Z"))
    first = decide(at("2026-12-04T00:00Z"), state, [], settings)
    second = decide(at("2026-12-04T00:15Z"), state, [tried("2026-12-04T00:00Z", "deferred_no_report")], settings)
    assert (first.last_chance, second.last_chance) == (False, True)


def test_a_noon_tip_on_christmas_opens_at_11_am_et():
    xmas = day_state("2026-12-25", game("1", "2026-12-25T17:00Z"), game("2", "2026-12-25T19:30Z"))
    assert decide(at("2026-12-25T15:45Z"), xmas, [], SETTINGS).action == "wait"
    assert decide(at("2026-12-25T16:00Z"), xmas, [], SETTINGS).action == "lock"


@pytest.mark.parametrize("day, tip, before, opens", [
    ("2027-01-17", "2027-01-17T15:30Z", "2027-01-17T14:15Z", "2027-01-17T14:30Z"),   # 10:30 AM EST
    ("2027-03-14", "2027-03-14T16:00Z", "2027-03-14T14:45Z", "2027-03-14T15:00Z"),   # noon EDT, the day clocks go forward
    ("2027-11-06", "2027-11-06T23:30Z", "2027-11-06T22:15Z", "2027-11-06T22:30Z"),   # 7:30 PM EDT
    ("2027-11-08", "2027-11-09T00:30Z", "2027-11-08T23:15Z", "2027-11-08T23:30Z"),   # 7:30 PM EST, after Nov 7
])
def test_the_lead_is_an_hour_of_real_time_across_daylight_saving(day, tip, before, opens):
    state = day_state(day, game("1", tip))
    waiting = decide(at(before), state, [], SETTINGS)
    assert (waiting.action, waiting.opens_at) == ("wait", at(opens))
    assert decide(at(opens), state, [], SETTINGS).action == "lock"


@pytest.mark.parametrize("day, eight_am", [
    ("2026-12-10", "2026-12-10T13:00Z"), ("2027-03-13", "2027-03-13T13:00Z"), ("2027-03-14", "2027-03-14T12:00Z"),
    ("2027-11-06", "2027-11-06T12:00Z"), ("2027-11-07", "2027-11-07T13:00Z"),
])
def test_8_am_et_follows_daylight_saving(day, eight_am):
    assert autorun.at_hour_et(date.fromisoformat(day), 8) == at(eight_am)


def test_the_8_am_et_floor_is_exact():
    early = day_state("2026-12-10", game("1", "2026-12-10T13:30Z"))   # 8:30 AM EST
    waiting = decide(at("2026-12-10T12:58Z"), early, [], SETTINGS)   # no 2-minute grace before 8:00
    assert (waiting.action, waiting.opens_at) == ("wait", at("2026-12-10T13:00Z"))
    running = decide(at("2026-12-10T13:00Z"), early, [], SETTINGS)
    assert (running.action, running.last_chance) == ("lock", True)   # the only check before an 8:30 tip


def test_a_2_am_et_tip_never_runs():
    night = day_state("2026-12-10", game("1", "2026-12-10T07:00Z"))   # 2:00 AM EST: before the 8 AM floor
    checks = [at("2026-12-10T05:00Z") + timedelta(minutes=15 * i) for i in range(40)]   # midnight to 9:45 AM ET
    assert {decide(now, night, [], SETTINGS).action for now in checks} == {"wait"}


def test_after_midnight_the_next_slate_waits_for_its_evening():
    dec4 = day_state("2026-12-04", game("1", "2026-12-05T00:00Z"), game("2", "2026-12-05T03:00Z"))
    decision = decide(at("2026-12-04T05:20Z"), dec4, [], SETTINGS)
    assert (decision.action, decision.opens_at) == ("wait", at("2026-12-04T23:00Z"))


def test_a_late_wake_saves_the_games_still_to_tip():
    # The Mac slept through 6:30 PM ET. At 7:40 the first game is on: the other two are saved,
    # at the last chance. Woken at 8:10 instead, only the 10:00 PM game is open: it waits for 9:00,
    # once a backup holds it (the Mac slept through noon too, so the backup runs now, 50 minutes
    # before that game's window).
    late = decide(at("2026-12-04T00:40Z"), DEC3, [], SETTINGS)
    assert (late.action, late.last_chance, late.open_games, late.first_tip) == ("lock", True, 2, at("2026-12-04T01:00Z"))
    assert (decide(at("2026-12-04T01:10Z"), DEC3, [], SETTINGS).action) == "backup"
    backed = replace(DEC3, games=DEC3.games[:2] + (game("3", "2026-12-04T03:00Z", backups=("elo", "margin")),))
    later = decide(at("2026-12-04T01:10Z"), backed, [tried("2026-12-04T00:55Z", "saved", "backup")], SETTINGS)
    assert (later.action, later.opens_at, later.open_games) == ("wait", at("2026-12-04T02:00Z"), 1)
    assert later.reason.endswith("runs from 9:00 PM ET (8:00 PM CST); backup saved")


# --- which games are open -------------------------------------------------------------------

@pytest.mark.parametrize("required, saved_by, still_open", [
    (("elo", "margin"), {"elo", "margin"}, False),    # margin2 missing: the challenger never keeps a day open
    (("elo", "margin"), {"elo"}, True),
    (("elo", "margin2"), {"elo", "margin"}, True),    # after the switch margin2 is required, and margin isn't
    (("elo", "margin2"), {"elo", "margin2"}, False),
])
def test_a_game_is_open_until_every_required_model_saved_it(required, saved_by, still_open):
    state = day_state("2026-12-03", game("1", "2026-12-04T00:30Z", saved_by), required=required)
    assert bool(autorun.open_games(state, at("2026-12-03T23:30Z"))) == still_open


@pytest.mark.parametrize("main_model, required", [("margin", ("elo", "margin")), ("margin2", ("elo", "margin2")),
                                                  ("elo", ("elo",))])
def test_the_required_models_are_elo_and_the_main_model(main_model, required, cfg):
    assert autorun.required_models(replace(cfg, main_model=main_model)) == required


def test_unreadable_past_and_placeholder_tips_are_not_open():
    state = day_state("2026-12-10",
                      Game("a", autorun.parse_stamp("None"), "scheduled"),
                      Game("b", autorun.parse_stamp("nan"), "scheduled"),
                      Game("c", autorun.parse_stamp(float("nan")), "scheduled"),
                      game("d", "2026-12-10T14:00Z"),    # tipped an hour ago: being played
                      game("e", "2026-12-10T05:00Z"))    # 12:00 AM ET, the schedule's placeholder: counts as tipped
    assert autorun.open_games(state, at("2026-12-10T15:00Z")) == []
    assert autorun.parse_stamp("2026-12-10T05:00:00Z") == at("2026-12-10T05:00Z")
    assert autorun.parse_stamp("2026-12-10") is None and autorun.parse_stamp(None) is None


# --- tries ----------------------------------------------------------------------------------

def test_lock_runs_and_refreshes_share_the_four_tries():
    tries = [tried("2026-12-03T15:00Z", "refreshed", "refresh"), tried("2026-12-03T23:30Z", "download_failed"),
             tried("2026-12-03T23:45Z", "db_locked"), tried("2026-12-04T00:00Z", "deferred_no_report")]
    decision = decide(at("2026-12-04T00:15Z"), DEC3, tries, SETTINGS)
    assert decision.action == "wait" and decision.reason.endswith("all 4 tries used today")


def test_the_fourth_try_is_the_last_chance():
    settings = AutoSettings(lead_minutes=180)   # a long window, so the time rule doesn't decide it
    state = day_state("2026-12-03", game("1", "2026-12-04T03:00Z"))
    tries = [tried(f"2026-12-04T00:{m:02d}Z", "deferred_no_report") for m in (0, 15, 30)]
    third = decide(at("2026-12-04T00:30Z"), state, tries[:2], settings)
    fourth = decide(at("2026-12-04T00:45Z"), state, tries, settings)
    assert (third.action, third.last_chance) == ("lock", False)
    assert (fourth.action, fourth.last_chance) == ("lock", True)
    assert fourth.reason.endswith("lock run 4 of 4 (last chance)")


def test_a_try_starts_at_least_10_minutes_after_the_last():
    last = [tried("2026-12-03T23:30Z", "download_failed")]
    assert decide(at("2026-12-03T23:35Z"), DEC3, last, SETTINGS).action == "wait"
    assert decide(at("2026-12-03T23:40Z"), DEC3, last, SETTINGS).action == "lock"


def test_only_todays_starts_are_tries():
    records = [
        {"event": "start", "run_id": "a", "day": "2026-12-02", "kind": "lock", "at": "2026-12-02T23:30:00Z"},
        {"event": "end", "run_id": "a", "outcome": "saved"},
        {"event": "skip", "day": "2026-12-03", "at": "2026-12-03T23:15:00Z", "reason": "busy", "kind": "lock"},
        {"event": "start", "run_id": "b", "day": "2026-12-03", "kind": "lock", "at": "2026-12-03T23:30:00Z"},
        {"event": "start", "run_id": "c", "day": "2026-12-03", "kind": "lock", "at": "2026-12-03T23:45:00Z"},
        {"event": "end", "run_id": "c", "outcome": "download_failed", "detail": "timed out"},
        {"event": "notice", "kind": "job", "day": "2026-12-03"},
    ]
    tries = autorun.read_tries(records, D)
    # yesterday's run and the skip don't count; a start without an end was cut off
    assert [(t.run_id, t.outcome, t.detail) for t in tries] == [("b", "interrupted", ""),
                                                                ("c", "download_failed", "timed out")]


@pytest.mark.parametrize("outcomes, ended", [
    (["stale"], "stale"),
    (["day_over"], "day_over"),
    (["checks_failed"], ""),
    (["checks_failed", "suspect_data"], "suspect_data"),
    (["crashed", "download_failed", "crashed"], "crashed"),
    (["suspect_data", "interrupted", "checks_failed"], "checks_failed"),
    (["saved", "refreshed", "nothing_open", "required_missing", "interrupted", "download_failed", "db_locked",
      "timed_out", "deferred_no_report", "not_open_yet"], ""),
])
def test_what_ends_the_days_lock_runs(outcomes, ended):
    tries = [tried(at("2026-12-03T12:00Z") + timedelta(minutes=10 * i), o) for i, o in enumerate(outcomes)]
    assert autorun.day_ended(tries) == ended


def test_a_day_that_ended_waits_even_in_its_window():
    decision = decide(at("2026-12-03T23:45Z"), DEC3, [tried("2026-12-03T23:30Z", "stale")], SETTINGS)
    assert decision.action == "wait"
    assert decision.reason.endswith("no more automatic tries today (a recent game has no final score)")


# --- the off-day refresh --------------------------------------------------------------------

@pytest.mark.parametrize("now, newest, tomorrow, nearby, action, why", [
    ("2026-12-08T14:45Z", "2026-12-07T22:00Z", 0, 20, "wait", "a download would wait until 10:00 AM ET (9:00 AM CST)"),
    ("2026-12-08T15:00Z", "2026-12-07T22:00Z", 0, 20, "refresh", ""),
    ("2026-12-08T15:00Z", None, 0, 20, "refresh", ""),
    ("2026-12-08T15:00Z", "2026-12-08T04:30Z", 0, 20, "refresh", ""),    # 11:30 PM ET the night before
    ("2026-12-08T15:00Z", "2026-12-08T05:30Z", 0, 20, "wait", "already downloaded today (12:30 AM ET)"),
    ("2026-12-08T15:00Z", "2026-12-07T22:00Z", 6, 20, "wait", "tomorrow has 6 game(s) stored, and its own run downloads"),
    # the offseason (no game stored within 7 days): a download only when the last is a week old
    ("2026-07-20T15:00Z", "2026-07-15T15:00Z", 0, 0, "wait", "offseason, and the last download (Jul 15) is under 7 days old"),
    ("2026-07-20T15:00Z", "2026-07-13T15:00Z", 0, 0, "refresh", ""),
    ("2026-07-20T13:45Z", "2026-07-01T15:00Z", 0, 0, "wait", "a download would wait until 10:00 AM ET (9:00 AM CDT)"),
])
def test_the_off_day_refresh(now, newest, tomorrow, nearby, action, why):
    state = day_state(at(now).astimezone(forecast.EASTERN).date().isoformat(), newest=newest, tomorrow=tomorrow,
                      nearby=nearby)
    decision = decide(at(now), state, [], SETTINGS)
    assert decision.action == action
    assert decision.reason == (f"no games today; {why}" if why else
                               "no games today; one download for the next game days (refresh 1 of 4)")


def test_a_day_with_an_open_game_never_refreshes():
    for now in ("2026-12-03T15:00Z", "2026-12-03T20:00Z"):   # 10:00 AM and 3:00 PM ET (the backup's hours)
        assert decide(at(now), DEC3, [], SETTINGS).action != "refresh"
        assert decide(at(now), DEC3, [], AutoSettings(backup=False)).action == "wait"


def test_a_refresh_is_a_try_and_never_ends_the_day():
    # The spec's case, as decide() sees it: nothing stored for Dec 8 at 10 AM ET; the refresh
    # stores a 7 PM game; that game's window opens at 6 PM and its lock run is try 2 of 4.
    morning = day_state("2026-12-08", newest="2026-12-07T22:00Z")
    assert decide(at("2026-12-08T15:00Z"), morning, [], SETTINGS).action == "refresh"
    tries = [tried("2026-12-08T15:00Z", "refreshed", "refresh")]
    evening = day_state("2026-12-08", game("1", "2026-12-09T00:00Z"), newest="2026-12-08T15:01Z")
    assert decide(at("2026-12-08T15:15Z"), evening, tries, SETTINGS).opens_at == at("2026-12-08T23:00Z")
    run = decide(at("2026-12-08T23:00Z"), evening, tries, SETTINGS)
    assert run.action == "lock" and run.reason.endswith("lock run 2 of 4")


@pytest.mark.parametrize("outcome, action", [
    ("download_failed", "refresh"), ("db_locked", "refresh"), ("timed_out", "refresh"), ("interrupted", "refresh"),
    ("crashed", "wait"), ("refreshed", "wait"),
])
def test_a_refresh_cut_short_goes_again_despite_its_own_downloads(outcome, action):
    # The 10 AM ET refresh logged a download at 10:00:30 (each request is logged as it's made),
    # then stopped. Cut short (no answer, a busy database, a time limit, sleep), it goes again at
    # 10:15; one that finished, or crashed (a code problem), doesn't.
    state = day_state("2026-12-08", newest="2026-12-08T15:00:30Z")
    tries = [tried("2026-12-08T15:00Z", outcome, "refresh")]
    decision = decide(at("2026-12-08T15:15Z"), state, tries, SETTINGS)
    assert decision.action == action
    if action == "wait":
        assert decision.reason == "no games today; already downloaded today (10:00 AM ET)"


# --- reading the database -------------------------------------------------------------------

def test_read_day(cfg):
    conn = store.connect(cfg.database)
    add_game(conn, "0022600101", "2026-12-03", "2026-12-04T01:00:00Z")
    add_game(conn, "0022600100", "2026-12-03", "2026-12-04T00:30:00Z")
    add_game(conn, "0022600102", "2026-12-03", "None")
    add_game(conn, "0022600110", "2026-12-04", "2026-12-05T00:00:00Z")
    add_game(conn, "0022600090", "2026-11-27", "2026-11-28T00:30:00Z", status="final")
    add_game(conn, "0022600050", "2026-11-20", "2026-11-21T00:30:00Z", status="final")   # more than 7 days before
    add_prediction(conn, "0022600100", "2026-12-03", "elo")
    add_prediction(conn, "0022600100", "2026-12-03", "margin")
    add_download(conn, "2026-12-03T05:13:59+00:00", kind="schedule")
    add_download(conn, "2026-12-03T09:00:00+00:00", from_cache=1, kind="team_log")   # read from the cache
    conn.commit()
    state = autorun.read_day(conn, cfg, D)
    assert [(g.game_id, g.status) for g in state.games] == [("0022600100", "scheduled"), ("0022600101", "scheduled"),
                                                             ("0022600102", "scheduled")]
    assert state.games[0].models == {"elo", "margin"} and state.games[1].models == frozenset()
    assert state.games[0].tip == at("2026-12-04T00:30Z") and state.games[2].tip is None
    assert state.required == ("elo", "margin")
    assert state.newest_download == at("2026-12-03T05:13:59Z")
    assert (state.games_tomorrow, state.games_nearby) == (1, 5)


def test_a_game_moved_to_another_day_keeps_its_saved_forecasts(cfg):
    # Saved on Dec 2, then postponed to Dec 3 with the same game id. The predictions row keeps
    # Dec 2, and a game is saved once per model, so the game counts as saved on Dec 3.
    with closing(store.connect(cfg.database)) as conn:
        add_game(conn, "0022600095", "2026-12-03", "2026-12-04T00:30:00Z")
        for model in ("elo", "margin"):
            add_prediction(conn, "0022600095", "2026-12-02", model, locked="2026-12-02T23:31:00Z")
        conn.commit()
        state = autorun.read_day(conn, cfg, D)
    assert state.games[0].models == {"elo", "margin"} and autorun.open_games(state, at("2026-12-03T23:30Z")) == []
    today = autorun_status.read_today(cfg, [], at("2026-12-03T23:30Z"))
    assert (today.saved, today.saved_at) == (1, at("2026-12-02T23:31Z"))


@pytest.mark.parametrize("published, rows_for, current", [
    ("2026-12-03T23:00:00Z", "2026-12-03", True),     # 30 minutes old, listing today's games
    ("2026-12-03T22:30:00Z", "2026-12-03", True),     # exactly 60 minutes old
    ("2026-12-03T20:30:00Z", "2026-12-03", False),    # 3 hours old
    ("2026-12-03T23:00:00Z", "2026-12-04", False),    # recent, but only tomorrow's games
])
def test_a_report_is_current_when_recent_and_listing_today(published, rows_for, current, cfg):
    conn = store.connect(cfg.database)
    add_report(conn, published, rows_for)
    assert autorun.report_is_current(conn, D, at("2026-12-03T23:30Z"), 60) is current


def test_a_report_from_before_midnight_et_is_not_current(cfg):
    conn = store.connect(cfg.database)
    add_report(conn, "2026-12-04T04:50:00Z", "2026-12-04")   # 11:50 PM ET on Dec 3, listing Dec 4's games
    assert autorun.report_is_current(conn, date(2026, 12, 4), at("2026-12-04T05:20Z"), 60) is False
    assert autorun.newest_report(conn, date(2026, 12, 4)) == "2026-12-04T04:50:00Z"


def test_the_check_reads_a_database_left_half_written_by_a_killed_process(tmp_path):
    # A writer killed in the middle of a transaction leaves a "hot journal". A read-only open
    # can't roll it back and fails; the check's open (mode=rw, never creating the file) does.
    db = tmp_path / "nba.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE games (id INTEGER PRIMARY KEY, v TEXT)")
        conn.executemany("INSERT INTO games VALUES (?, ?)", [(i, "y" * 200) for i in range(20000)])
        conn.commit()
    writer_code = ("import sqlite3, sys, time\n"
                   "conn = sqlite3.connect(sys.argv[1])\n"
                   "conn.execute('BEGIN')\n"
                   "conn.execute('DELETE FROM games')\n"
                   "conn.executemany('INSERT INTO games VALUES (?, ?)', [(i, 'x' * 200) for i in range(20000)])\n"
                   "print('in the middle', flush=True)\n"
                   "time.sleep(60)\n")
    writer = subprocess.Popen([sys.executable, "-c", writer_code, str(db)], stdout=subprocess.PIPE, text=True)
    try:
        assert writer.stdout.readline().strip() == "in the middle"
    finally:
        writer.kill()
        writer.wait()
        writer.stdout.close()
    assert Path(str(db) + "-journal").exists()
    with pytest.raises(sqlite3.DatabaseError):
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as read_only:
            read_only.execute("SELECT COUNT(*) FROM games").fetchone()
    with closing(autorun.open_db(db)) as conn:
        assert conn.execute("SELECT COUNT(*), MIN(v) FROM games").fetchone() == (20000, "y" * 200)


def test_the_checks_open_never_creates_a_database(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        autorun.open_db(tmp_path / "missing.sqlite")
    assert not (tmp_path / "missing.sqlite").exists()


# --- one try: attempt() ---------------------------------------------------------------------

class Steps:
    """attempt()'s outside steps, faked. Each test sets what they do; `calls` lists them in order."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.calls = []
        self.update_error = None
        self.new_games = []                        # games the download stores (add_game's arguments)
        self.check_errors = 0
        self.report_at = "2026-12-03T23:00:00Z"    # the report fetch_latest stores (None: none listed)
        self.saves = ("elo", "margin", "margin2")  # the models run_and_lock saves
        self.skipped = {}
        self.fetcher = self.update_kwargs = self.holder = None
        self.lock_day = "not called"
        self.now = at("2026-12-03T23:30Z")
        self.lines = []

    def update(self, conn, fetcher, first_season, **kwargs):
        self.calls.append("update")
        self.fetcher, self.update_kwargs = fetcher, kwargs
        self.holder = autorun.lock_holder(autorun.paths(self.cfg).lock)
        if self.update_error:
            raise self.update_error
        for row in self.new_games:
            add_game(conn, *row)
        add_download(conn, self.now.isoformat())
        conn.commit()
        fetcher.requests_made += 6
        return UpdateReport([SeasonResult(2026, 2, 2, 0, 6)], 6)

    def checks(self, conn):
        self.calls.append("checks")
        return self.check_errors

    def fetch_latest(self, conn, fetcher, label):
        self.calls.append("report")
        if self.report_at is None:
            return None
        add_report(conn, self.report_at, forecast.eastern_today(self.now).isoformat())
        conn.commit()
        fetcher.downloads += 1
        return SimpleNamespace(published=autorun.parse_stamp(self.report_at).astimezone(forecast.EASTERN), rows=[1, 2])

    def run_and_lock(self, conn, cfg, *, lock=True, status=None, day=None):
        self.calls.append("models")
        self.lock_day = day
        models = forecast.Models({name: None for name in self.saves})
        models.skipped = dict(self.skipped)
        return models, {name: save_open_games(conn, day, name) for name in self.saves}

    def attempt(self, kind="lock", day=D, **kwargs):
        kwargs.setdefault("run_id", "r1")
        return autorun.attempt(self.cfg, day, kind, say=self.lines.append, show_checks=self.checks, **kwargs)


@pytest.fixture
def steps(slate, monkeypatch):
    fake = Steps(slate)
    monkeypatch.setattr(autorun, "run_update", fake.update)
    monkeypatch.setattr(injuries, "fetch_latest", fake.fetch_latest)
    monkeypatch.setattr(forecast, "run_and_lock", fake.run_and_lock)
    monkeypatch.setattr(forecast, "utc_now", lambda: fake.now)
    return fake


def test_a_lock_run_downloads_checks_fetches_the_report_then_saves(steps):
    out = steps.attempt()
    assert steps.calls == ["update", "checks", "report", "models"]
    assert (out.outcome, out.detail) == ("saved", "elo 2, margin 2, margin2 2")
    assert out.saved == {"elo": 2, "margin": 2, "margin2": 2} and out.gaps == {"elo": 0, "margin": 0, "margin2": 0}
    assert (out.report, out.report_current, out.requests) == ("2026-12-03T23:00:00Z", True, 7)
    assert steps.lock_day == D                                    # so nothing is saved once it's Dec 4
    assert steps.update_kwargs == {"today": D, "guard": True}     # the guard against a download that looks wrong
    assert steps.fetcher.max_retries == steps.cfg.auto.download_retries == 2
    assert steps.holder is None                                   # started by a check, which holds the lock
    result = autorun.paths(steps.cfg).result
    assert json.loads(result.read_text()) == {"run_id": "r1", "day": "2026-12-03", "kind": "lock", **asdict(out)}
    assert [f.name for f in result.parent.iterdir()] == ["attempt.json"]   # written atomically: no .tmp left


@pytest.mark.parametrize("error, outcome", [
    (FetchError("stats.nba.com didn't answer after 3 tries"), "download_failed"),
    (SuspectData("2026-27: 3 game(s) stored as final have no final score in the new download"), "suspect_data"),
    (sqlite3.OperationalError("database is locked"), "db_locked"),
])
def test_a_failed_download_stops_before_the_report_and_the_models(error, outcome, steps):
    steps.update_error = error
    out = steps.attempt()
    assert (out.outcome, out.detail) == (outcome, str(error))
    assert steps.calls == ["update"] and locked_count(steps.cfg) == 0


def test_any_other_database_error_is_a_crash(steps):
    steps.update_error = sqlite3.OperationalError("no such table: games")
    with pytest.raises(sqlite3.OperationalError):
        steps.attempt()


def test_a_database_busy_from_the_moment_it_connects_is_db_locked(steps, monkeypatch):
    # Connecting writes too (the schema script), so a writer holding the database all along
    # stops the run there: retried later, like a busy database during the download.
    monkeypatch.setattr(autorun, "DB_WAIT", 0.2)
    with closing(sqlite3.connect(steps.cfg.database)) as other:
        other.execute("BEGIN EXCLUSIVE")
        out = steps.attempt()
        other.rollback()
    assert (out.outcome, out.detail, steps.calls) == ("db_locked", "database is locked", [])
    assert json.loads(autorun.paths(steps.cfg).result.read_text())["outcome"] == "db_locked"


@pytest.mark.parametrize("error, outcome", [
    (FetchError("stats.nba.com didn't answer after 3 tries"), "download_failed"),
    (sqlite3.OperationalError("database is locked"), "db_locked"),
])
def test_a_run_stopped_partway_still_counts_its_requests(error, outcome, steps, monkeypatch):
    def three_then_stop(conn, fetcher, first_season, **kwargs):
        fetcher.requests_made += 3
        raise error

    monkeypatch.setattr(autorun, "run_update", three_then_stop)
    out = steps.attempt()
    assert (out.outcome, out.requests) == (outcome, 3)


def test_failed_data_checks_stop_the_run(steps):
    steps.check_errors = 2
    out = steps.attempt()
    assert (out.outcome, out.detail) == ("checks_failed", "2 data check error(s); run nba check")
    assert steps.calls == ["update", "checks"]


def test_a_refresh_downloads_and_checks_but_never_saves(steps):
    steps.now = at("2026-12-03T15:00Z")   # 10 AM ET: a refresh needs no window
    out = steps.attempt("refresh")
    assert (out.outcome, out.detail) == ("refreshed", "6 downloads")
    assert steps.calls == ["update", "checks"] and locked_count(steps.cfg) == 0


def test_a_missing_final_score_is_stale_and_names_the_game(steps):
    with closing(sqlite3.connect(steps.cfg.database)) as conn:
        conn.execute("UPDATE games SET status = 'scheduled' WHERE game_id = '0022600091'")
        conn.commit()
    out = steps.attempt()
    assert out.outcome == "stale" and steps.calls == ["update", "checks"]
    assert out.detail == ("MIN @ LAL (Dec 2) still has no final score. If it was postponed, saving stays blocked "
                          "through Dec 5")


@pytest.mark.parametrize("report_at, newest", [("2026-12-03T21:00:00Z", "Dec 3, 4:00 PM ET"), (None, "none")])
def test_without_a_current_injury_report_the_run_defers(report_at, newest, steps):
    steps.report_at = report_at
    out = steps.attempt()
    assert (out.outcome, out.report_current) == ("deferred_no_report", False)
    assert out.detail == f"no injury report with today's games from the last 60 minutes (newest: {newest})"
    assert steps.calls == ["update", "checks", "report"] and locked_count(steps.cfg) == 0


def test_at_the_last_chance_it_saves_without_a_current_report(steps):
    steps.report_at = "2026-12-03T21:00:00Z"
    out = steps.attempt(last_chance=True)
    assert (out.outcome, out.report, out.report_current) == ("saved", "2026-12-03T21:00:00Z", False)


def test_a_save_records_the_challengers_gaps_and_why(steps):
    steps.saves, steps.skipped = ("elo", "margin"), {"margin2": "not locked: OperationalError: database is locked"}
    out = steps.attempt()
    assert out.outcome == "saved" and out.saved == {"elo": 2, "margin": 2}
    assert out.gaps == {"elo": 0, "margin": 0, "margin2": 2}
    assert out.skipped == {"margin2": "not locked: OperationalError: database is locked"}


def test_a_manual_attempt_takes_the_run_lock_itself(steps):
    out = steps.attempt(run_id=None)
    assert out.outcome == "saved" and steps.holder["holder"] == "nba auto attempt"
    assert json.loads(autorun.paths(steps.cfg).result.read_text())["run_id"] is None


def test_a_manual_attempt_stops_while_another_run_holds_the_lock(steps):
    p = autorun.paths(steps.cfg)
    with autorun.run_lock(p.lock, "the automatic update", wait=False):
        out = steps.attempt(run_id=None)
    assert out.outcome == "busy" and out.detail.startswith(f"the automatic update (pid {os.getpid()}")
    assert steps.calls == [] and not p.result.exists()   # attempt.json belongs to the run holding the lock


def test_after_midnight_et_the_day_is_over(steps):
    steps.now = at("2026-12-04T05:10Z")   # 12:10 AM ET on Dec 4
    out = steps.attempt()
    assert (out.outcome, out.detail) == ("day_over", "it is no longer Thu Dec 3 in Eastern time")
    assert steps.calls == []


def test_an_attempt_gates_itself_by_the_window(steps):
    steps.now = at("2026-12-03T20:00Z")   # 3 PM ET
    out = steps.attempt()
    assert (out.outcome, out.detail) == ("not_open_yet", "saving starts at 6:30 PM ET (5:30 PM CST)")
    assert steps.calls == []


def test_with_every_game_saved_there_is_nothing_to_do(steps):
    with closing(sqlite3.connect(steps.cfg.database)) as conn:
        for model in ("elo", "margin"):
            save_open_games(conn, D, model)
    out = steps.attempt()
    assert (out.outcome, steps.calls) == ("nothing_open", [])


def test_games_that_tip_while_it_downloads_are_not_saved(steps, monkeypatch):
    def slow_download(*args, **kwargs):
        report = steps.update(*args, **kwargs)
        steps.now = at("2026-12-04T01:05Z")   # both games have tipped by now
        return report

    monkeypatch.setattr(autorun, "run_update", slow_download)
    out = steps.attempt(last_chance=True)
    assert out.outcome == "tipped" and "models" not in steps.calls   # not a quiet 'nothing_open'
    assert out.detail == "2 games from 7:30 PM ET (6:30 PM CST) tipped before this run could save them; nothing left to save"
    assert out.gaps == out.tipped == {"elo": 2, "margin": 2, "margin2": 2}
    assert out.requests == 7   # the 6 downloads and the injury report, counted though nothing was saved


def test_a_run_20_minutes_old_saves_nothing(steps):
    ticks = iter([0.0, 1201.0, 1202.0])
    out = steps.attempt(clock=lambda: next(ticks))
    assert (out.outcome, out.seconds) == ("timed_out", 1202.0)
    assert out.detail == "20 minutes passed before the models could run, so nothing was saved"
    assert steps.calls == ["update", "checks", "report"] and locked_count(steps.cfg) == 0


def test_a_refresh_that_stores_a_game_for_today_leads_to_its_lock_run(steps):
    # The spec's case, end to end: an off day (Dec 8) at 10 AM ET; the refresh's download adds a
    # 7:30 PM game (the Cup's knockout games are added like this); that evening's lock run saves it.
    p = autorun.paths(steps.cfg)
    day = date(2026, 12, 8)
    steps.now = at("2026-12-08T15:00Z")
    assert autorun.current_decision(steps.cfg, p, steps.now).action == "refresh"
    autorun_entry.append_record(p.runs, {"event": "start", "run_id": "a", "day": "2026-12-08", "kind": "refresh",
                                         "at": "2026-12-08T15:00:00Z"})
    steps.new_games = [("0022600120", "2026-12-08", "2026-12-09T00:30:00Z", "scheduled", LAL, NYK)]
    assert steps.attempt("refresh", day=day).outcome == "refreshed"
    autorun_entry.append_record(p.runs, {"event": "end", "run_id": "a", "outcome": "refreshed"})

    steps.now = at("2026-12-08T15:15Z")
    waiting = autorun.current_decision(steps.cfg, p, steps.now)
    assert (waiting.action, waiting.opens_at) == ("wait", at("2026-12-08T23:30Z"))
    steps.now = at("2026-12-08T23:30Z")
    run = autorun.current_decision(steps.cfg, p, steps.now)
    assert run.action == "lock" and run.reason.endswith("lock run 2 of 4")
    steps.report_at, steps.new_games = "2026-12-08T23:00:00Z", []
    out = steps.attempt("lock", day=day)
    assert out.outcome == "saved" and out.saved == {"elo": 1, "margin": 1, "margin2": 1}


# --- reading the child's result -------------------------------------------------------------

def test_the_check_trusts_only_this_runs_result(cfg):
    p = autorun.paths(cfg)
    autorun.write_json(p.result, {"run_id": "r1", "day": "2026-12-03", "outcome": "saved"})
    assert autorun.read_result(p, "r1", D, 0)["outcome"] == "saved"
    other_run = {"outcome": "crashed", "detail": "the result file is from another run"}
    assert autorun.read_result(p, "r2", D, 0) == other_run
    assert autorun.read_result(p, "r1", date(2026, 12, 4), 0) == other_run
    assert autorun.read_result(p, "r1", D, None) == {"outcome": "timed_out", "detail": "stopped after 30 minutes"}
    p.logs.mkdir(parents=True)
    p.day_log(D).write_text("Updated 1 season(s)\nTraceback (most recent call last):\nValueError: boom\n\n")
    assert autorun.read_result(p, "r1", D, 1) == {"outcome": "crashed", "detail": "exit code 1: ValueError: boom"}
    p.result.write_text("{cut off")
    assert autorun.read_result(p, "r1", D, 0) == {"outcome": "crashed", "detail": "the run left no result"}
    p.result.unlink()
    assert autorun.read_result(p, "r1", D, 0) == {"outcome": "crashed", "detail": "the run left no result"}


def test_the_child_runs_the_hidden_attempt_command_single_threaded():
    argv, env = autorun.child_command(D, "lock", True, "20261203T233000Z-42")
    assert argv == [sys.executable, "-m", "nbaforecast.cli", "auto", "attempt", "--day", "2026-12-03", "--kind", "lock",
                    "--run-id", "20261203T233000Z-42", "--last-chance"]
    assert (env["COLUMNS"], env["PYTHONUNBUFFERED"]) == ("120", "1")
    assert {env[name] for name in autorun.THREAD_VARIABLES} == {"1"}
    argv, _ = autorun.child_command(D, "refresh", False, "x")
    assert "--last-chance" not in argv and argv[argv.index("--kind") + 1] == "refresh"


# --- one check: tick() ----------------------------------------------------------------------

class Child:
    """The child process, faked. It 'runs' when waited on: logs a download and saves the open
    games (unless save=False), writes attempt.json with the run id and day from its command
    line and `outcome` (unless write=False; by default 'saved', or 'refreshed' for a refresh),
    adds a line to the day's log and exits with `code`. With hang=True it is still running at
    the hard stop; stubborn=True also ignores SIGTERM."""

    def __init__(self, argv, env, log_path, cfg, code=0, write=True, save=True, hang=False, stubborn=False,
                 outcome=None):
        self.argv, self.env, self.log_path, self.cfg = argv, env, log_path, cfg
        self.code, self.write, self.save, self.hang, self.stubborn = code, write, save, hang, stubborn
        self.outcome = outcome or ("refreshed" if self.arg("--kind") == "refresh" else "saved")
        self.returncode = None
        self.terminated = self.killed = False
        self.waits = []

    def arg(self, name):
        return self.argv[self.argv.index(name) + 1]

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.returncode is None and self.hang:
            raise subprocess.TimeoutExpired(self.argv, timeout)
        if self.returncode is None:
            self.finish()
        return self.returncode

    def finish(self):
        day = date.fromisoformat(self.arg("--day"))
        if self.save:
            with closing(sqlite3.connect(self.cfg.database)) as conn:
                add_download(conn, forecast.utc_now().isoformat())   # its download, as a real run logs it
                saved = {model: save_open_games(conn, day, model) for model in ("elo", "margin", "margin2")}
        if self.write:
            autorun.write_json(autorun.paths(self.cfg).result, {
                "run_id": self.arg("--run-id"), "day": self.arg("--day"), "kind": self.arg("--kind"),
                "outcome": self.outcome, "detail": "", "saved": saved if self.save else {}, "gaps": {}, "skipped": {},
                "report": "2026-12-03T23:00:00Z", "report_current": True, "requests": 7, "seconds": 41.5})
        with open(self.log_path, "a") as log:
            log.write("Traceback (most recent call last):\nValueError: boom\n" if self.code else "Outcome: saved\n")
        self.returncode = self.code

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        if not self.stubborn:
            self.hang, self.returncode = False, -signal.SIGTERM

    def kill(self):
        self.killed = True
        self.hang, self.returncode = False, -signal.SIGKILL


class Check:
    """tick() with the system seams faked: `children` lists the children started, `awake` the
    keep_awake calls, `slept` the sleep_until calls (which move the clock) and `sent` the notices."""

    def __init__(self, cfg, monkeypatch):
        self.cfg = cfg
        self.now = at("2026-12-03T23:30Z")
        self.child_options = {}
        self.children, self.awake, self.slept, self.sent, self.lowered = [], [], [], [], []
        self.network = True
        self.git_problem = ""
        monkeypatch.setattr(forecast, "utc_now", lambda: self.now)
        monkeypatch.setattr(autorun, "lower_priority", lambda: self.lowered.append(True))
        monkeypatch.setattr(autorun, "keep_awake", self.awake.append)
        monkeypatch.setattr(autorun, "sleep_until", self.sleep_until)
        monkeypatch.setattr(autorun, "network_ready", lambda: self.network)
        monkeypatch.setattr(autorun, "git_check", lambda root: self.git_problem)
        monkeypatch.setattr(autorun, "git_commit", lambda root: "abc123")
        monkeypatch.setattr(autorun, "start_child", self.start_child)
        monkeypatch.setattr(autorun_entry, "notify", lambda title, text: self.sent.append(text) or True)

    def sleep_until(self, moment):
        self.slept.append(moment)
        self.now = max(self.now, moment)

    def start_child(self, argv, env, log_path):
        child = Child(argv, env, log_path, self.cfg, **self.child_options)
        self.children.append(child)
        return child

    def tick(self):
        return autorun.tick(self.cfg)

    def records(self, event=None):
        rows = autorun_entry.read_records(autorun.paths(self.cfg).runs)
        return [r for r in rows if event is None or r["event"] == event]


@pytest.fixture
def check(slate, monkeypatch):
    return Check(slate, monkeypatch)


def run_id_at(text):
    return f"{at(text):%Y%m%dT%H%M%SZ}-{os.getpid()}"


def test_a_check_with_nothing_due_only_reads(check):
    check.now = at("2026-12-03T05:15Z")
    assert check.tick() == 0
    assert check.lowered and check.children == [] and check.awake == [] and check.records() == []


def test_a_due_check_starts_one_child_and_records_the_try(check):
    p = autorun.paths(check.cfg)
    run_id = run_id_at("2026-12-03T23:30Z")
    assert check.tick() == 0
    (child,) = check.children
    assert child.argv == [sys.executable, "-m", "nbaforecast.cli", "auto", "attempt", "--day", "2026-12-03",
                          "--kind", "lock", "--run-id", run_id]
    assert child.env["COLUMNS"] == "120" and {child.env[name] for name in autorun.THREAD_VARIABLES} == {"1"}
    assert child.log_path == p.day_log(D) and child.waits == [autorun.HARD_STOP.total_seconds()]
    assert check.lowered and check.awake == [autorun.AWAKE_CAP]
    start, end = check.records()
    assert start == {"event": "start", "run_id": run_id, "day": "2026-12-03", "kind": "lock",
                     "at": "2026-12-03T23:30:00Z", "number": 1, "last_chance": False, "commit": "abc123"}
    assert end == {"event": "end", "run_id": run_id, "day": "2026-12-03", "kind": "lock", "at": "2026-12-03T23:30:00Z",
                   "commit": "abc123", "outcome": "saved", "detail": "", "saved": {"elo": 2, "margin": 2, "margin2": 2},
                   "gaps": {}, "skipped": {}, "report": "2026-12-03T23:00:00Z", "report_current": True,
                   "requests": 7, "seconds": 41.5}
    assert check.sent == []   # a clean save sends nothing
    log = p.day_log(D).read_text()
    assert "--- 5:30 PM CST: lock: 2 open; first tip 7:30 PM ET; lock run 1 of 4\nOutcome: saved\n" in log
    assert log.endswith("--- 5:30 PM CST: saved\n")
    check.now = at("2026-12-03T23:45Z")   # the next check finds nothing open: no second run
    assert check.tick() == 0 and len(check.children) == 1


def test_a_check_15_minutes_early_stays_awake_and_runs_when_the_window_opens(check):
    check.now = at("2026-12-03T23:15Z")
    check.tick()
    assert check.slept == [at("2026-12-03T23:30Z")] and check.awake == [autorun.AWAKE_CAP]   # one caffeinate
    assert check.records("start")[0]["at"] == "2026-12-03T23:30:00Z" and len(check.children) == 1


def test_a_check_30_minutes_early_lets_the_mac_sleep(check):
    check.now = at("2026-12-03T23:00Z")
    check.tick()
    assert check.slept == [] and check.awake == [] and check.children == []


def test_the_last_chance_is_passed_to_the_child(check):
    check.now = at("2026-12-04T00:15Z")
    check.tick()
    assert check.children[0].argv[-1] == "--last-chance" and check.records("start")[0]["last_chance"] is True


def test_a_child_that_leaves_no_result_crashed(check):
    # attempt.json from an earlier run, even one with this very run id, is deleted before the child starts
    p = autorun.paths(check.cfg)
    autorun.write_json(p.result, {"run_id": run_id_at("2026-12-03T23:30Z"), "day": "2026-12-03", "outcome": "saved"})
    check.child_options = {"write": False, "save": False}
    check.tick()
    end = check.records("end")[0]
    assert (end["outcome"], end["detail"]) == ("crashed", "the run left no result")


def test_a_non_zero_exit_is_a_crash_whatever_the_file_says(check):
    check.child_options = {"code": 1}
    check.tick()
    end = check.records("end")[0]
    assert (end["outcome"], end["detail"]) == ("crashed", "exit code 1: ValueError: boom")


def test_a_child_past_the_hard_stop_is_stopped_and_timed_out(check):
    check.child_options = {"hang": True}
    check.tick()
    (child,) = check.children
    assert child.terminated and not child.killed and child.waits == [1800.0, autorun.KILL_GRACE]
    assert check.records("end")[0]["outcome"] == "timed_out"


def test_a_child_that_ignores_sigterm_is_killed(check):
    check.child_options = {"hang": True, "stubborn": True}
    check.tick()
    assert check.children[0].killed and check.records("end")[0]["outcome"] == "timed_out"


def test_no_network_is_a_skip_not_a_try(check):
    check.network = False
    assert check.tick() == 0
    assert check.children == []
    (skip,) = check.records()
    assert (skip["event"], skip["reason"], skip["kind"]) == ("skip", "network_down", "lock")
    assert skip["detail"] == "stats.nba.com couldn't be found for 2 minutes"
    assert autorun.read_tries(check.records(), D) == []


def test_a_refresh_cut_short_goes_again_at_the_next_check(check):
    # Dec 8, an off day. The 10 AM ET refresh logs a download, then stats.nba.com stops answering.
    # Its own download doesn't count as today's: the 10:15 check refreshes again. Once a refresh
    # has finished, the 10:30 check leaves it there.
    check.now = at("2026-12-08T15:00Z")
    check.child_options = {"outcome": "download_failed"}
    check.tick()
    check.now, check.child_options = at("2026-12-08T15:15Z"), {}
    check.tick()
    check.now = at("2026-12-08T15:30Z")
    check.tick()
    assert [child.arg("--kind") for child in check.children] == ["refresh", "refresh"]
    assert [r["outcome"] for r in check.records("end")] == ["download_failed", "refreshed"]


def test_a_check_that_ends_well_writes_the_heartbeat_again(check, monkeypatch):
    # The entry module wrote the heartbeat at 5:15 PM CST. The check stayed up for the window,
    # and its try ran until 5:36. Without a second heartbeat, status would see no check for 21
    # minutes at 5:36 and say the job had stopped.
    p = autorun.paths(check.cfg)
    check.now = at("2026-12-03T23:15Z")
    autorun_entry.touch_heartbeat(p.folder, check.now)
    real_finish = Child.finish

    def long_try(child):
        real_finish(child)
        check.now = at("2026-12-03T23:36Z")

    monkeypatch.setattr(Child, "finish", long_try)
    assert check.tick() == 0
    assert autorun.last_heartbeat(p) == at("2026-12-03T23:36Z")
    view = autorun_status.look(check.cfg, at("2026-12-03T23:36Z"), JOB_ON)
    assert (view.level, view.line) == ("ok", "Dec 3: 2 of 2 games saved at 5:31 PM CST")


def test_a_failing_check_leaves_the_heartbeat_and_status_names_the_error(check, monkeypatch):
    p = autorun.paths(check.cfg)
    autorun_entry.touch_heartbeat(p.folder, at("2026-12-03T23:30Z"))   # the entry module, as the check starts
    real_read_day = autorun.read_day

    def boom(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(autorun, "read_day", boom)
    check.now = at("2026-12-03T23:30:05Z")
    assert check.tick() == 1
    assert autorun.last_heartbeat(p) == at("2026-12-03T23:30Z")   # not written again: the check failed
    monkeypatch.setattr(autorun, "read_day", real_read_day)
    view = autorun_status.look(check.cfg, at("2026-12-03T23:31Z"), JOB_ON)
    assert (view.level, view.line) == ("bad", "the last check failed: RuntimeError: boom")
    autorun_entry.touch_heartbeat(p.folder, at("2026-12-03T23:45Z"))   # the next check has started since
    assert autorun_status.look(check.cfg, at("2026-12-03T23:45Z"), JOB_ON).line != view.line


def test_a_check_skips_while_another_command_holds_the_lock(check):
    with autorun.run_lock(autorun.paths(check.cfg).lock, "nba update", wait=False):
        assert check.tick() == 0
    (skip,) = check.records()
    assert skip["reason"] == "busy" and skip["detail"].startswith(f"nba update (pid {os.getpid()}, since ")
    assert check.children == [] and check.sent == []


def test_uncommitted_code_skips_the_run_with_one_notice_a_day(check):
    check.git_problem = "uncommitted changes in src"
    check.tick()
    check.now = at("2026-12-03T23:45Z")
    check.tick()
    assert check.children == [] and autorun.read_tries(check.records(), D) == []
    assert [r["reason"] for r in check.records("skip")] == ["code_not_committed", "code_not_committed"]
    assert check.sent == ["Today's forecasts won't be saved automatically: uncommitted changes in src. Commit on main, "
                          "or run nba update yourself."]


def test_a_save_missing_from_the_predictions_table_is_required_missing(check):
    check.child_options = {"save": False}   # attempt.json says saved; the table says otherwise
    check.tick()
    end = check.records("end")[0]
    assert (end["outcome"], end["detail"]) == ("required_missing",
                                               "2 game(s) still to tip have no forecast from elo or margin")
    assert check.sent == []   # one failed try, with more to come: no notice yet
    assert autorun.day_ended(autorun.read_tries(check.records(), D)) == ""


def test_the_decision_is_taken_again_under_the_lock(check, monkeypatch):
    real_lock = autorun.run_lock

    @contextmanager
    def lock_after_a_manual_update(path, holder, *, wait, on_wait=None):
        with closing(sqlite3.connect(check.cfg.database)) as conn:   # `nba update` saved everything meanwhile
            for model in ("elo", "margin"):
                save_open_games(conn, D, model)
            add_download(conn, "2026-12-03T23:29:00+00:00")
            conn.commit()
        with real_lock(path, holder, wait=wait, on_wait=on_wait):
            yield

    monkeypatch.setattr(autorun, "run_lock", lock_after_a_manual_update)
    assert check.tick() == 0
    assert check.children == [] and check.records() == []


def test_a_failing_check_exits_1_with_one_job_notice_a_day(check, monkeypatch, capsys):
    def boom(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(autorun, "read_day", boom)
    assert check.tick() == 1
    assert check.tick() == 1
    errors = check.records("error")
    assert [(e["where"], e["detail"]) for e in errors] == [("check", "RuntimeError: boom")] * 2
    assert len(check.sent) == 1
    assert check.sent[0].startswith("The automatic update can't run: RuntimeError: boom. Details: ")
    assert check.sent[0].endswith("launchd.log.") and "Traceback" in capsys.readouterr().err


def test_a_check_without_a_database_skips_and_creates_none(cfg, monkeypatch, capsys):
    assert Check(cfg, monkeypatch).tick() == 0
    assert not cfg.database.exists() and "check skipped: can't read the database" in capsys.readouterr().out


def test_the_keep_awake_cap_covers_the_longest_check():
    longest = autorun.KEEP_AWAKE_LEAD + autorun.HARD_STOP + timedelta(seconds=autorun.DNS_WAIT + autorun.KILL_GRACE)
    assert autorun.AWAKE_CAP == 3090 and autorun.AWAKE_CAP > longest.total_seconds()


def test_daily_logs_older_than_60_days_are_deleted(cfg):
    p = autorun.paths(cfg)
    p.logs.mkdir(parents=True)
    for day in ("2026-10-03", "2026-10-04", "2026-12-03"):
        p.day_log(date.fromisoformat(day)).write_text("x")
    autorun.delete_old_logs(p, D)
    assert sorted(f.stem for f in p.logs.iterdir()) == ["2026-10-04", "2026-12-03"]


def test_sigterm_becomes_system_exit_143():
    with pytest.raises(SystemExit) as stop:
        autorun.stop_on_sigterm(signal.SIGTERM, None)
    assert stop.value.code == autorun.TERMINATED == 143


def child_env():
    """A child Python that imports this copy of the project, single-threaded."""
    env = dict(os.environ, PYTHONPATH=str(Path(autorun.__file__).parents[1]))
    env.update({name: "1" for name in autorun.THREAD_VARIABLES})
    return env


def test_a_child_stopped_with_sigterm_runs_its_finally_blocks(tmp_path):
    # As the check stops a run past the hard stop: SIGTERM becomes SystemExit, so open database
    # transactions roll back before the process ends.
    code = ("import signal, sys, time\n"
            "from nbaforecast import autorun\n"
            "signal.signal(signal.SIGTERM, autorun.stop_on_sigterm)\n"
            "try:\n"
            "    print('running', flush=True)\n"
            "    time.sleep(60)\n"
            "finally:\n"
            "    open(sys.argv[1], 'w').write('cleaned up')\n")
    child = subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "done")], stdout=subprocess.PIPE, text=True,
                             env=child_env())
    try:
        assert child.stdout.readline().strip() == "running"
        autorun.stop_child(child)
    finally:
        child.kill()
        child.wait()
        child.stdout.close()
    assert child.returncode == 143 and (tmp_path / "done").read_text() == "cleaned up"


# --- notices --------------------------------------------------------------------------------

OPEN = [at("2026-12-04T00:30Z")]   # the tips still open after the try: tonight's 7:30 PM ET game


def ended(outcome, kind="lock", **extra):
    return {"event": "end", "kind": kind, "outcome": outcome, **extra}


def test_one_failed_try_with_more_to_come_sends_nothing(cfg):
    tries = [tried("2026-12-03T23:30Z", "download_failed")]
    assert autorun.notices_due(cfg, D, at("2026-12-03T23:32Z"), ended("download_failed"), tries, OPEN) == []


def test_the_second_failed_try_says_not_saved_and_when_the_next_is(cfg):
    tries = [tried("2026-12-03T23:30Z", "download_failed"), tried("2026-12-03T23:45Z", "db_locked")]
    assert autorun.notices_due(cfg, D, at("2026-12-03T23:47Z"), ended("db_locked"), tries, OPEN) == [
        ("not_saved", "Dec 3 forecasts aren't saved yet: stats.nba.com didn't answer; the database was busy "
                      "(5:30 PM CST and 5:45 PM CST). Next try 6:00 PM CST. To be sure, run nba update before "
                      "6:30 PM CST.")]


def test_a_failed_try_with_no_try_left_before_tip_says_so_at_once(cfg):
    tries = [tried("2026-12-04T00:15Z", "download_failed")]
    assert autorun.notices_due(cfg, D, at("2026-12-04T00:17Z"), ended("download_failed"), tries, OPEN) == [
        ("not_saved", "Dec 3 forecasts aren't saved yet: stats.nba.com didn't answer (6:15 PM CST). No more automatic "
                      "tries in time today: run nba update before 6:30 PM CST.")]


def test_a_failed_try_whose_next_try_comes_too_late_for_a_game_says_so_at_once(cfg):
    # Christmas: noon and 2:30 PM ET. A try at 11:50 AM ET (the Mac just woke) fails. The next
    # try that can save anything is at 1:30 PM ET, the 2:30 game's window: too late for noon.
    xmas = date(2026, 12, 25)
    tries = [tried("2026-12-25T16:50Z", "download_failed")]
    tips = [at("2026-12-25T17:00Z"), at("2026-12-25T19:30Z")]
    assert autorun.next_try_at(SETTINGS, xmas, at("2026-12-25T16:55Z"), tries, tips) == at("2026-12-25T18:30Z")
    assert autorun.notices_due(cfg, xmas, at("2026-12-25T16:55Z"), ended("download_failed"), tries, tips) == [
        ("not_saved", "Dec 25 forecasts aren't saved yet: stats.nba.com didn't answer (10:50 AM CST). Next try "
                      "12:30 PM CST, too late for the 11:00 AM CST game: run nba update before 11:00 AM CST.")]


def test_a_failed_try_with_nothing_left_open_sends_nothing(cfg):
    # the games tipped meanwhile (or a manual run saved them): there is nothing to warn about
    tries = [tried("2026-12-03T23:30Z", "download_failed"), tried("2026-12-03T23:45Z", "db_locked")]
    assert autorun.notices_due(cfg, D, at("2026-12-03T23:47Z"), ended("db_locked"), tries, []) == []


def test_no_next_try_once_the_day_has_ended_or_used_its_tries():
    late = [tried("2026-12-03T23:30Z", "stale")]
    used = [tried(f"2026-12-03T23:{m}Z", "download_failed") for m in ("00", "15", "30", "45")]
    for tries in (late, used):
        assert autorun.next_try_at(SETTINGS, D, at("2026-12-03T23:47Z"), tries, OPEN) is None


def test_late_games_names_one_game_or_counts_them():
    assert autorun.late_games(OPEN) == "the 6:30 PM CST game"
    assert autorun.late_games([*OPEN, at("2026-12-04T01:00Z")]) == "2 games from 6:30 PM CST"


@pytest.mark.parametrize("end, notices", [
    (ended("stale", detail="MIN @ LAL (Dec 2) still has no final score"),
     [("stale", "Nothing saved for Dec 3: MIN @ LAL (Dec 2) still has no final score.")]),
    (ended("saved", gaps={"elo": 0, "margin": 0, "margin2": 0}, skipped={}, report_current=True), []),
    (ended("saved", gaps={"margin2": 2}, skipped={"margin2": "not locked: OperationalError: database is locked"},
           report_current=True),
     [("warning", "Dec 3 saved, but margin2 missed 2 game(s) (not locked: OperationalError: database is locked).")]),
    (ended("saved", gaps={}, report="2026-12-03T21:00:00Z", report_current=False),
     [("warning", "Dec 3 saved, but without a current injury report (newest: Dec 3, 4:00 PM ET).")]),
    (ended("nothing_open"), []),
    (ended("not_open_yet"), []),
    (ended("day_over"), []),
    (ended("download_failed", kind="refresh"), []),
])
def test_what_each_outcome_sends(end, notices, cfg):
    tries = [tried("2026-12-03T23:30Z", "download_failed"), tried("2026-12-03T23:45Z", end["outcome"], end["kind"])]
    assert autorun.notices_due(cfg, D, at("2026-12-03T23:47Z"), end, tries, OPEN) == notices


def test_margin2_turned_off_is_not_worth_a_warning(cfg):
    off = replace(cfg, margin2=replace(cfg.margin2, enabled=False))
    end = ended("saved", gaps={"margin2": 2}, skipped={"margin2": forecast.MARGIN2_OFF}, report_current=True)
    assert autorun.notices_due(off, D, at("2026-12-03T23:32Z"), end, [], []) == []


def test_a_refresh_that_crashed_sends_the_job_notice(cfg):
    end = ended("crashed", kind="refresh", detail="exit code 1")
    ((kind, text),) = autorun.notices_due(cfg, D, at("2026-12-03T15:02Z"), end, [], [])
    assert kind == "job" and text.startswith("The automatic update's download failed: the run crashed (exit code 1). ")


def test_the_next_try_is_the_first_quarter_hour_10_minutes_after_the_last():
    tries = [tried("2026-12-03T23:30Z", "download_failed")]
    assert autorun.next_try(at("2026-12-03T23:32Z"), tries) == at("2026-12-03T23:45Z")
    assert autorun.next_try(at("2026-12-03T23:45Z"), tries) == at("2026-12-03T23:45Z")   # on the quarter hour
    assert autorun.next_try(at("2026-12-03T23:31Z"), [tried("2026-12-03T23:37Z", "crashed")]) == at("2026-12-04T00:00Z")


def test_a_notice_goes_out_once_per_kind_per_day_and_never_when_turned_off(cfg, monkeypatch):
    sent = []
    monkeypatch.setattr(autorun_entry, "notify", lambda title, text: sent.append((title, text)) or True)
    monkeypatch.setattr(forecast, "utc_now", lambda: at("2026-12-03T23:30Z"))
    p = autorun.paths(cfg)
    assert autorun.send_notice(cfg, p, "stale", D, "first")
    assert not autorun.send_notice(cfg, p, "stale", D, "second")
    assert autorun.send_notice(cfg, p, "not_saved", D, f"see {PROJECT_ROOT}/data/auto/logs/2026-12-03.log")
    assert autorun.send_notice(cfg, p, "stale", date(2026, 12, 4), "the next day")
    quiet = replace(cfg, auto=replace(cfg.auto, notify=False))
    assert not autorun.send_notice(quiet, p, "warning", D, "not sent")
    assert sent == [("NBA forecast", "first"), ("NBA forecast", "see data/auto/logs/2026-12-03.log"),
                    ("NBA forecast", "the next day")]
    notices = [(r["kind"], r["day"], r["text"]) for r in autorun_entry.read_records(p.runs)]
    assert notices == [("stale", "2026-12-03", "first"), ("not_saved", "2026-12-03", "see data/auto/logs/2026-12-03.log"),
                       ("stale", "2026-12-04", "the next day")]


def test_notify_passes_the_title_and_text_as_arguments_never_as_script(monkeypatch):
    seen = []

    def run(argv, **kwargs):
        seen.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(autorun_entry, "subprocess", SimpleNamespace(run=run, SubprocessError=subprocess.SubprocessError))
    text = 'MIN @ LAL "quoted" & end run'
    assert REAL_NOTIFY("NBA forecast", text) is True
    ((argv, kwargs),) = seen
    assert argv == ["/usr/bin/osascript", "-e", "on run argv",
                    "-e", "display notification (item 2 of argv) with title (item 1 of argv)",
                    "-e", "end run", "NBA forecast", text]
    assert kwargs["timeout"] == autorun_entry.NOTICE_TIMEOUT and kwargs["check"] is False


@pytest.mark.parametrize("error", [OSError("no osascript"), subprocess.TimeoutExpired(["osascript"], 15)])
def test_a_notification_that_fails_is_ignored(error, monkeypatch):
    def run(argv, **kwargs):
        raise error

    monkeypatch.setattr(autorun_entry, "subprocess", SimpleNamespace(run=run, SubprocessError=subprocess.SubprocessError))
    assert REAL_NOTIFY("NBA forecast", "text") is False


# --- the run lock ---------------------------------------------------------------------------

def test_a_held_run_lock_names_its_holder_and_is_released_on_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(forecast, "utc_now", lambda: at("2026-12-03T23:30Z"))
    lock = tmp_path / "auto" / "run.lock"
    assert autorun.lock_holder(lock) is None   # no file yet
    with autorun.run_lock(lock, "nba update", wait=False):
        with pytest.raises(autorun.Busy) as busy:
            with autorun.run_lock(lock, "the automatic update", wait=False):
                pass
        assert str(busy.value) == f"nba update (pid {os.getpid()}, since 5:30 PM CST)"
        assert autorun.lock_holder(lock) == {"holder": "nba update", "pid": os.getpid(), "since": "2026-12-03T23:30:00Z"}
    assert autorun.lock_holder(lock) is None
    with pytest.raises(RuntimeError):
        with autorun.run_lock(lock, "nba today", wait=False):
            raise RuntimeError("stopped")
    assert autorun.lock_holder(lock) is None


def test_waiting_for_the_run_lock_says_so_once(tmp_path):
    lock = tmp_path / "run.lock"
    waits = []
    held = autorun.run_lock(lock, "nba update", wait=False)
    held.__enter__()
    threading.Timer(0.3, lambda: held.__exit__(None, None, None)).start()
    with autorun.run_lock(lock, "nba today", wait=True, on_wait=waits.append):
        assert autorun.lock_holder(lock)["holder"] == "nba today"
    assert [w["holder"] for w in waits] == ["nba update"]


def test_a_lock_held_by_another_process_is_freed_when_it_is_killed(tmp_path):
    lock = tmp_path / "run.lock"
    code = ("import sys, time\n"
            "from pathlib import Path\n"
            "from nbaforecast import autorun\n"
            "with autorun.run_lock(Path(sys.argv[1]), 'nba update', wait=False):\n"
            "    print('held', flush=True)\n"
            "    time.sleep(60)\n")
    holder = subprocess.Popen([sys.executable, "-c", code, str(lock)], stdout=subprocess.PIPE, text=True,
                              env=child_env())
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(autorun.Busy, match=rf"^nba update \(pid {holder.pid}, since "):
            with autorun.run_lock(lock, "the automatic update", wait=False):
                pass
    finally:
        holder.kill()   # killed, as launchd or a crash would: the lock can't be left behind
        holder.wait()
        holder.stdout.close()
    with autorun.run_lock(lock, "the automatic update", wait=False):
        assert autorun.lock_holder(lock)["pid"] == os.getpid()


# --- the entry module -----------------------------------------------------------------------

def test_a_check_that_cannot_import_records_it_and_sends_one_notice_a_day(tmp_path, monkeypatch, capsys):
    sent = []
    monkeypatch.setattr(autorun_entry, "notify", lambda title, text: sent.append(text) or True)
    monkeypatch.setitem(sys.modules, "nbaforecast.autorun", None)   # as a syntax error or a broken package would
    auto = tmp_path / "auto"
    assert autorun_entry.main(["run"], auto_dir=auto) == 1
    assert autorun_entry.main(["run"], auto_dir=auto) == 1
    records = autorun_entry.read_records(auto / "runs.jsonl")
    assert [r["event"] for r in records] == ["error", "notice", "error"]
    assert records[0]["where"] == "import" and records[0]["detail"].startswith("ModuleNotFoundError: ")
    assert len(sent) == 1 and sent[0] == (f"The automatic update can't run: {records[0]['detail']}. "
                                          "Details: data/auto/launchd.log.")
    assert (auto / "last-check").read_text().strip().endswith("Z")   # the heartbeat comes first
    assert "Traceback" in capsys.readouterr().err                    # the whole traceback, for launchd.log
    dry = tmp_path / "dry"
    assert autorun_entry.main(["run", "--dry-run"], auto_dir=dry) == 1
    assert not dry.exists()   # a dry run writes nothing, not even the record


def test_a_check_that_cannot_start_records_it_and_sends_one_notice_a_day(tmp_path, monkeypatch, capsys):
    # The code imports, but the check fails before its own error handling (tick) is reached.
    sent = []
    monkeypatch.setattr(autorun_entry, "notify", lambda title, text: sent.append(text) or True)

    def cannot_start(dry_run=False):
        raise ValueError("auto.lead_minutes must be between 30 and 180, not 10")

    monkeypatch.setattr(autorun, "run_check", cannot_start)
    auto = tmp_path / "auto"
    assert autorun_entry.main(["run"], auto_dir=auto) == 1
    assert autorun_entry.main(["run"], auto_dir=auto) == 1
    records = autorun_entry.read_records(auto / "runs.jsonl")
    assert [(r["event"], r.get("where")) for r in records] == [("error", "start"), ("notice", None), ("error", "start")]
    assert records[0]["detail"] == "ValueError: auto.lead_minutes must be between 30 and 180, not 10"
    assert sent == ["The automatic update can't run: ValueError: auto.lead_minutes must be between 30 and 180, not "
                    "10. Details: data/auto/launchd.log."]
    assert "Traceback" in capsys.readouterr().err
    assert autorun_entry.main(["run", "--dry-run"], auto_dir=tmp_path / "dry") == 1
    assert not (tmp_path / "dry").exists()


def test_a_config_yaml_that_does_not_load_is_recorded(tmp_path, monkeypatch):
    def bad_config():
        raise ValueError("unknown auto setting: lead")

    monkeypatch.setattr(autorun, "run_check", REAL_RUN_CHECK)
    monkeypatch.setattr(autorun, "load_config", bad_config)
    monkeypatch.setattr(autorun_entry, "notify", lambda title, text: True)
    auto = tmp_path / "auto"
    assert autorun_entry.main(["run"], auto_dir=auto) == 1
    error, notice = autorun_entry.read_records(auto / "runs.jsonl")
    assert (error["where"], error["detail"], notice["kind"]) == ("start", "ValueError: unknown auto setting: lead", "job")


def test_a_check_writes_the_heartbeat_trims_the_log_and_runs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(autorun, "run_check", lambda dry_run=False: calls.append(dry_run) or 0)
    auto = tmp_path / "auto"
    auto.mkdir()
    (auto / "launchd.log").write_bytes(b"x" * (autorun_entry.LAUNCHD_LOG_LIMIT + 10))
    assert autorun_entry.main(["run"], auto_dir=auto) == 0
    assert (auto / "launchd.log").stat().st_size == autorun_entry.LAUNCHD_LOG_KEEP
    assert (auto / "last-check").exists()
    assert autorun_entry.main(["run", "--dry-run"], auto_dir=tmp_path / "dry") == 0
    assert calls == [False, True] and not (tmp_path / "dry").exists()


@pytest.mark.parametrize("argv", [[], ["go"], ["run", "--now"], ["run", "--dry-run", "extra"]])
def test_the_entry_module_refuses_anything_but_run(argv, tmp_path, capsys):
    assert autorun_entry.main(argv, auto_dir=tmp_path / "auto") == 2
    assert "usage:" in capsys.readouterr().err and not (tmp_path / "auto").exists()


def test_trim_log_keeps_the_end_of_a_long_log(tmp_path):
    log = tmp_path / "launchd.log"
    log.write_bytes(b"a" * 900 + b"b" * 200)
    assert autorun_entry.trim_log(log, limit=1000, keep=150)
    assert log.read_bytes() == b"b" * 150
    assert not autorun_entry.trim_log(log, limit=1000, keep=150)
    assert not autorun_entry.trim_log(tmp_path / "missing.log")


def test_read_records_skips_lines_that_are_not_records(tmp_path):
    runs = tmp_path / "runs.jsonl"
    runs.write_text('{"event": "start"}\n{"event": "end", "outc\n[1, 2]\n\n"text"\n{"event": "skip"}\n')
    assert autorun_entry.read_records(runs) == [{"event": "start"}, {"event": "skip"}]
    assert autorun_entry.read_records(tmp_path / "none.jsonl") == []


def test_the_entry_module_imports_only_the_standard_library():
    tree = ast.parse(Path(autorun_entry.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= set(sys.stdlib_module_names), imported - set(sys.stdlib_module_names)


def test_paths_are_shown_relative_to_the_project_or_with_a_tilde():
    home = str(Path.home())
    assert autorun_entry.tidy(f"{PROJECT_ROOT}/data/auto/launchd.log") == "data/auto/launchd.log"
    assert autorun_entry.tidy(f"{home}/elsewhere/nba.sqlite") == "~/elsewhere/nba.sqlite"
    assert autorun_entry.tilde(f"{PROJECT_ROOT}/data") == autorun_entry.tilde(str(PROJECT_ROOT)) + "/data"
    assert home not in autorun_entry.tilde(f"{home}/x")


# --- the git guard --------------------------------------------------------------------------

ROOT = Path("/tmp/project")
GIT_OK = {"xcode-select": (0, "/Library/Developer/CommandLineTools\n"), "status": (0, ""), "symbolic-ref": (0, "main\n"),
          "rev-parse": (0, "abc123\n")}


def fake_git(monkeypatch, **changes):
    """run_tool's stand-in, answering xcode-select and each git command; returns the calls made."""
    answers, calls = {**GIT_OK, **changes}, []

    def run_tool(argv, timeout=30):
        calls.append(argv)
        code, out = answers["xcode-select" if argv[0] == autorun.XCODE_SELECT else argv[4]]
        return subprocess.CompletedProcess(argv, code, out, "")

    monkeypatch.setattr(autorun, "run_tool", run_tool)
    return calls


def test_the_git_guard_passes_committed_code_on_main(monkeypatch):
    calls = fake_git(monkeypatch)
    assert autorun.git_check(ROOT) == ""
    assert calls == [
        ["/usr/bin/xcode-select", "-p"],
        ["/usr/bin/git", "--no-optional-locks", "-C", "/tmp/project", "status", "--porcelain", "--untracked-files=no",
         "--", "src", "config.yaml", "pyproject.toml", "uv.lock"],
        ["/usr/bin/git", "--no-optional-locks", "-C", "/tmp/project", "symbolic-ref", "--short", "HEAD"],
    ]


@pytest.mark.parametrize("changes, problem", [
    ({"status": (128, "")}, "git couldn't read the project"),
    ({"status": (0, " M src/nbaforecast/forecast.py\nM  config.yaml\n?? notes.txt\n")},
     "uncommitted changes in config.yaml, notes.txt, src"),
    ({"symbolic-ref": (128, "")}, "the project isn't on a branch (a detached HEAD)"),
    ({"symbolic-ref": (0, "autorun\n")}, "the project is on branch autorun, not main"),
])
def test_the_git_guard_says_what_is_wrong(changes, problem, monkeypatch):
    fake_git(monkeypatch, **changes)
    assert autorun.git_check(ROOT) == problem


def test_without_the_developer_tools_git_is_never_called(monkeypatch):
    calls = fake_git(monkeypatch, **{"xcode-select": (2, "")})
    assert autorun.git_check(ROOT) == "the developer tools (git) aren't installed"
    assert autorun.git_commit(ROOT) is None
    assert calls == [["/usr/bin/xcode-select", "-p"]] * 2


def test_git_commit_reads_head(monkeypatch):
    calls = fake_git(monkeypatch)
    assert autorun.git_commit(ROOT) == "abc123"
    assert calls[-1] == ["/usr/bin/git", "--no-optional-locks", "-C", "/tmp/project", "rev-parse", "HEAD"]
    fake_git(monkeypatch, **{"rev-parse": (128, "")})
    assert autorun.git_commit(ROOT) is None


def test_a_tool_that_cannot_start_counts_as_failed():
    assert REAL_RUN_TOOL(["/nonexistent/tool", "-p"]).returncode == 127


# --- manual saves while the job is on (decision 2) ------------------------------------------

@pytest.fixture
def job_on(monkeypatch):
    """The job is on (a fake launchd state) and its code is committed on main."""
    monkeypatch.setattr(launchd, "job_state", lambda root, uid=None: JOB_ON)
    monkeypatch.setattr(autorun, "git_check", lambda root: "")


def manual(cfg, command, now, monkeypatch, save_now=False, beat=None):
    """manual_save at `now`. The job's last check started at `beat` (by default `now`: it's alive)."""
    monkeypatch.setattr(forecast, "utc_now", lambda: at(now))
    autorun_entry.touch_heartbeat(autorun.paths(cfg).folder, at(beat or now))
    with closing(sqlite3.connect(cfg.database)) as conn:
        return autorun.manual_save(cfg, conn, command, save_now=save_now)


def test_while_the_job_is_off_manual_saves_are_as_before(slate, monkeypatch):
    for command in ("today", "update"):
        assert manual(slate, command, "2026-12-03T20:00Z", monkeypatch) == autorun.ManualSave(True)


@pytest.mark.parametrize("command, now, save_now, allowed, note", [
    ("today", "2026-12-03T20:00Z", False, False,
     "Not saved yet: the automatic update saves tonight's forecasts from 5:30 PM CST."),
    ("update", "2026-12-03T20:00Z", False, False,
     "Not saved yet: the automatic update saves tonight's forecasts from 5:30 PM CST. nba update --save-now saves "
     "them now."),
    ("update", "2026-12-03T20:00Z", True, True, ""),
    ("update", "2026-12-03T23:28Z", False, True, ""),    # the window, as a check sees it
    ("today", "2026-12-03T23:30Z", False, False,
     "Not saved yet: the automatic update saves tonight's forecasts at its next check. nba update saves them now."),
])
def test_while_the_job_is_on_manual_saves_wait_for_its_window(command, now, save_now, allowed, note, slate, job_on,
                                                              monkeypatch):
    gate = manual(slate, command, now, monkeypatch, save_now=save_now)
    assert (gate.allowed, gate.note) == (allowed, note)


def test_once_the_job_stops_for_the_day_the_note_names_the_command_that_saves(slate, job_on, monkeypatch):
    p = autorun.paths(slate)
    autorun_entry.append_record(p.runs, {"event": "start", "run_id": "a", "day": "2026-12-03", "kind": "lock",
                                         "at": "2026-12-03T17:00:00Z"})
    autorun_entry.append_record(p.runs, {"event": "end", "run_id": "a", "outcome": "stale"})
    assert manual(slate, "today", "2026-12-03T20:00Z", monkeypatch).note == (
        "Not saved: the automatic update has stopped for today. nba update --save-now saves tonight's forecasts.")
    assert manual(slate, "today", "2026-12-03T23:30Z", monkeypatch).note == (
        "Not saved: the automatic update has stopped for today. nba update saves tonight's forecasts.")


def test_a_day_stopped_by_a_missing_score_names_the_game(slate, job_on, monkeypatch):
    # No command can save until the score is in: the note says which game, not just "run nba update".
    with closing(sqlite3.connect(slate.database)) as conn:
        conn.execute("UPDATE games SET status = 'scheduled' WHERE game_id = '0022600091'")
        conn.commit()
    p = autorun.paths(slate)
    autorun_entry.append_record(p.runs, {"event": "start", "run_id": "a", "day": "2026-12-03", "kind": "lock",
                                         "at": "2026-12-03T23:30:00Z"})
    autorun_entry.append_record(p.runs, {"event": "end", "run_id": "a", "outcome": "stale"})
    assert manual(slate, "today", "2026-12-03T23:40Z", monkeypatch).note == (
        "Not saved: MIN @ LAL (Dec 2) still has no final score. If it was postponed, saving stays blocked through "
        "Dec 5. Once the score is in, nba update saves tonight's forecasts.")


@pytest.mark.parametrize("beat, error_at, git, trouble", [
    ("2026-12-03T20:00Z", None, "uncommitted changes in src", "uncommitted changes in src"),
    ("2026-12-03T09:00Z", None, "", "no check since 3:00 AM CST"),               # asleep, or the job stopped
    ("2026-12-03T19:45Z", "2026-12-03T19:45:03Z", "", "its last check failed"),
])
def test_a_held_save_says_when_the_job_may_not_save(beat, error_at, git, trouble, slate, job_on, monkeypatch):
    monkeypatch.setattr(autorun, "git_check", lambda root: git)
    if error_at:
        autorun_entry.append_record(autorun.paths(slate).runs, {"event": "error", "where": "check", "day": "2026-12-03",
                                                                "at": error_at, "detail": "RuntimeError: boom"})
    gate = manual(slate, "today", "2026-12-03T20:00Z", monkeypatch, beat=beat)
    assert (gate.allowed, gate.note) == (False, f"Not saved: the automatic update may not save tonight's forecasts "
                                                f"({trouble}). nba update --save-now saves them now.")


def test_with_no_check_yet_the_job_may_not_save(slate, job_on):
    assert autorun.job_trouble(slate, at("2026-12-03T20:00Z")) == "no check has run yet"


def test_with_nothing_open_today_saves_nothing_and_update_may_save(slate, job_on, monkeypatch):
    # nothing left to save: `nba today` says nothing more; `nba update` runs as before (the challenger's locks)
    assert manual(slate, "today", "2026-12-05T20:00Z", monkeypatch) == autorun.ManualSave(False, "")
    assert manual(slate, "update", "2026-12-05T20:00Z", monkeypatch) == autorun.ManualSave(True)


def test_a_daytime_slate_is_today_s_forecasts(slate, job_on, monkeypatch):
    with closing(sqlite3.connect(slate.database)) as conn:
        add_game(conn, "0022600130", "2026-12-04", "2026-12-04T17:00:00Z")   # noon ET
        conn.commit()
    assert manual(slate, "today", "2026-12-04T14:00Z", monkeypatch).note == (
        "Not saved yet: the automatic update saves today's forecasts from 10:00 AM CST.")


def failed_try_at(cfg, started):
    """A Dec 3 lock try that started at `started` and got no answer."""
    p = autorun.paths(cfg)
    autorun_entry.append_record(p.runs, {"event": "start", "run_id": "a", "day": "2026-12-03", "kind": "lock",
                                         "at": started})
    autorun_entry.append_record(p.runs, {"event": "end", "run_id": "a", "outcome": "download_failed"})


def test_inside_the_window_the_note_never_promises_a_try_that_comes_too_late(slate, job_on, monkeypatch):
    # Only the 7:30 PM ET game is open and the 7:15 try got no answer. At 7:22 the next check
    # (7:30) comes at tip-off, so the note says no try can, as the status line does.
    with closing(sqlite3.connect(slate.database)) as conn:
        for model in ("elo", "margin"):
            add_prediction(conn, "0022600102", "2026-12-03", model)
        conn.commit()
    failed_try_at(slate, "2026-12-04T00:15:00Z")
    assert manual(slate, "today", "2026-12-04T00:22Z", monkeypatch).note == (
        "Not saved: no automatic try can start in time. nba update saves tonight's forecasts now.")


def test_inside_the_window_the_note_names_the_game_the_next_try_misses(slate, job_on, monkeypatch):
    # Both games open, the 7:15 PM ET try failed: the 7:30 check can save the 8:00 game, not the 7:30 one.
    failed_try_at(slate, "2026-12-04T00:15:00Z")
    assert manual(slate, "today", "2026-12-04T00:17Z", monkeypatch).note == (
        "Not saved yet: the automatic update's next try (6:30 PM CST) is too late for the 6:30 PM CST game. "
        "nba update saves tonight's forecasts now.")


# --- the status after a failed try ----------------------------------------------------------

def status_after_a_failed_try(cfg, started, now):
    """The status at `now` (the job alive), after a lock try that started at `started` got no answer."""
    p = autorun.paths(cfg)
    autorun_entry.append_record(p.runs, {"event": "start", "run_id": "a", "day": "2026-12-03", "kind": "lock",
                                         "at": started})
    autorun_entry.append_record(p.runs, {"event": "end", "run_id": "a", "outcome": "download_failed"})
    autorun_entry.touch_heartbeat(p.folder, at(now))
    return autorun_status.look(cfg, at(now), JOB_ON)


def test_status_names_the_game_the_next_try_comes_too_late_for(slate):
    # 7:15 PM ET: the 7:30 game can't get another try; the 7:30 check can still save the 8:00 one
    view = status_after_a_failed_try(slate, "2026-12-04T00:15:00Z", "2026-12-04T00:17Z")
    assert (view.level, view.text) == ("warn", "retrying 7:30 PM ET")
    assert view.line == ("Dec 3: the last try didn't save (stats.nba.com didn't answer); next try 6:30 PM CST, too "
                         "late for the 6:30 PM CST game: run nba update before 6:30 PM CST")


def test_status_says_when_no_automatic_try_can_start_in_time(slate):
    with closing(sqlite3.connect(slate.database)) as conn:
        for model in ("elo", "margin"):
            add_prediction(conn, "0022600102", "2026-12-03", model)   # the 8:00 PM game is saved: only 7:30 is left
        conn.commit()
    view = status_after_a_failed_try(slate, "2026-12-04T00:15:00Z", "2026-12-04T00:17Z")
    assert (view.level, view.text) == ("bad", "not saved: run nba update")
    assert view.line == ("Dec 3: the last try didn't save (stats.nba.com didn't answer), and no automatic try can "
                         "start in time: run nba update before 6:30 PM CST")


def test_auto_status_names_uncommitted_code_before_the_window(slate, monkeypatch):
    # 3 PM ET, the window opens at 6:30 PM ET. No run has been skipped yet, but nba auto status
    # already says the git guard would skip one. The dashboard row stays as it was (it runs no git).
    monkeypatch.setattr(autorun, "git_check", lambda root: "uncommitted changes in src")
    now = at("2026-12-03T20:00Z")
    autorun_entry.touch_heartbeat(autorun.paths(slate).folder, now)
    lines = autorun_status.status_lines(slate, now=now, job=JOB_ON)
    assert lines[-2] == ("Problems: the git guard would skip the automatic runs: uncommitted changes in src "
                         "(commit on main)")
    assert autorun_status.summary(slate, now=now, job=JOB_ON)["text"] == "runs 6:30 PM ET"


def test_auto_status_names_a_skipped_run_once(slate, monkeypatch):
    # After the guard skipped the 6:30 PM ET run, the problem is listed once, not twice.
    monkeypatch.setattr(autorun, "git_check", lambda root: "uncommitted changes in src")
    autorun_entry.append_record(autorun.paths(slate).runs, {
        "event": "skip", "day": "2026-12-03", "at": "2026-12-03T23:30:00Z", "reason": "code_not_committed",
        "kind": "lock", "detail": "uncommitted changes in src"})
    now = at("2026-12-03T23:35Z")
    autorun_entry.touch_heartbeat(autorun.paths(slate).folder, now)
    problems = autorun_status.status_lines(slate, now=now, job=JOB_ON)[-2]
    assert problems.count("uncommitted changes in src") == 1
    assert problems == "Problems: Dec 3: not saved, uncommitted changes in src: commit on main or run nba update"


def test_auto_status_runs_no_git_while_the_job_is_off(slate):
    # The conftest guard refuses git (run_tool): the off view must not ask.
    lines = autorun_status.status_lines(slate, now=at("2026-12-03T20:00Z"), job=launchd.JobState(False))
    assert lines[0] == "Automatic update: off. nba auto install turns it on (macOS)."


# --- each model's saves: the challenger that fell short (Dec 13, 2026) -------------------------

INSTALLED = {"event": "installed", "at": "2026-12-11T05:45:20Z", "commit": "658fe1e"}   # 12:45 AM ET on Dec 11
INSTALLED_DEC1 = {"event": "installed", "at": "2026-12-01T12:00:00Z", "commit": "658fe1e"}   # before the slate's games
# Dec 13's one lock run, as runs.jsonl has it: started 1:29 PM CST and ended 2:37 PM CST, but its own clock
# (time.monotonic, which stops while the Mac sleeps) counted 65.5 seconds.
DEC13_RUN = [{"event": "start", "run_id": "r13", "day": "2026-12-13", "kind": "lock", "at": "2026-12-13T19:29:12Z",
              "number": 1, "last_chance": True},
             {"event": "end", "run_id": "r13", "day": "2026-12-13", "kind": "lock", "at": "2026-12-13T20:37:54Z",
              "outcome": "saved", "detail": "elo 6, margin 6, margin2 4",
              "saved": {"elo": 6, "margin": 6, "margin2": 4},
              "gaps": {"elo": 0, "margin": 0, "margin2": 0}, "skipped": {}, "report": "2026-12-13T19:15:00Z",
              "report_current": True, "requests": 7, "seconds": 65.5}]
# margin2's 4 came 42 minutes after margin's, but inside the run's start and end: the same run, so compared.
DEC13_LINE = "Dec 13: 6 of 6 games saved at 1:55 PM CST; margin2 saved 4 of 6 at 2:37 PM CST (2 tipped before it saved)"


def save_dec13(cfg, early=("elo", "margin"), late="margin2"):
    """Dec 8 to 14, 2026 as stored on the evening of Dec 13. Dec 13 has 6 games from 3:00 PM ET (2:00 PM CST);
    `early` saved all 6 at 1:55 PM CST, `late` only the last 4, at 2:37 PM CST, after BOS @ BKN (2:00) and
    TOR @ OKC (2:30) had tipped. Dec 12: one game tipped unsaved, the other saved by all three, 7 minutes
    apart. Dec 11's game and the games of Dec 10 and 8 (before the install) were never saved."""
    conn = store.connect(cfg.database)
    for game_id, day, tip in [("0022600320", "2026-12-08", "2026-12-09T00:00:00Z"),
                              ("0022600330", "2026-12-10", "2026-12-11T00:00:00Z"),
                              ("0022600331", "2026-12-10", "2026-12-11T01:00:00Z"),
                              ("0022600340", "2026-12-11", "2026-12-12T01:00:00Z"),
                              ("0022600341", "2026-12-12", "2026-12-12T22:00:00Z"),
                              ("0022600342", "2026-12-12", "2026-12-13T00:00:00Z")]:
        add_game(conn, game_id, day, tip, "final")
    for model, locked in [("elo", "2026-12-12T23:27:58Z"), ("margin", "2026-12-12T23:27:58Z"),
                          ("margin2", "2026-12-12T23:35:03Z")]:
        add_prediction(conn, "0022600342", "2026-12-12", model, locked)
    tips = ["2026-12-13T20:00:00Z", "2026-12-13T20:30:00Z", "2026-12-13T22:00:00Z", "2026-12-13T23:00:00Z",
            "2026-12-14T00:00:00Z", "2026-12-14T02:00:00Z"]
    for n, tip in enumerate(tips):
        game_id = f"00226003{49 + n}"   # 0022600349 (BOS @ BKN) to 0022600354
        add_game(conn, game_id, "2026-12-13", tip)
        for model in early:
            add_prediction(conn, game_id, "2026-12-13", model, "2026-12-13T19:55:30Z")
        if n >= 2:
            add_prediction(conn, game_id, "2026-12-13", late, "2026-12-13T20:37:54Z")
    add_game(conn, "0022600355", "2026-12-14", "2026-12-15T00:00:00Z")
    conn.commit()
    conn.close()
    for record in [INSTALLED, *DEC13_RUN]:
        autorun_entry.append_record(autorun.paths(cfg).runs, record)
    return cfg


@pytest.fixture
def guard_passes(monkeypatch):
    """The git guard finds nothing (a job that is on makes nba auto status ask it, and conftest refuses git)."""
    monkeypatch.setattr(autorun, "git_check", lambda root: "")


@pytest.fixture
def dec13(cfg, guard_passes):
    return save_dec13(cfg)


def status_at(cfg, now, job=JOB_ON):
    """The view, `nba status`'s line, `nba today`'s line and `nba auto status` at `now`, the job checking in."""
    autorun_entry.touch_heartbeat(autorun.paths(cfg).folder, at(now))
    return (autorun_status.look(cfg, at(now), job), autorun_status.status_line(cfg, at(now), job),
            autorun_status.today_line(cfg, at(now), job), autorun_status.status_lines(cfg, at(now), job))


def test_status_names_the_challenger_games_that_tipped(dec13):
    # 3:00 PM CST on Dec 13. elo and margin saved every game, so nothing is red, but margin2 saved 4 of 6:
    # 2 games had tipped by 2:37 PM. Its 4 came 42 minutes after margin's, in the same run.
    view, line, today, lines = status_at(dec13, "2026-12-13T21:00Z")
    assert (view.level, view.text) == ("warn", "saved 2:55 PM ET · 6/6 · margin2 4/6")
    assert view.line == DEC13_LINE
    assert line == f"Automatic update: on · {DEC13_LINE}" and today == f"Automatic update: {DEC13_LINE}"
    assert lines[1:5] == [
        "Today, Sun Dec 13 (ET): 6 game(s) · first tip 3:00 PM ET (2:00 PM CST) · 6 saved by elo and margin",
        "  Saved: elo and margin 6 of 6 at 1:55 PM CST · margin2 4 of 6 at 2:37 PM CST",
        "  Backup: not needed (no game left to save)",   # Dec 13, 2026 was before the backup save
        # The run's own clock counted 66 s; it ended 1 h 8 min after it started: the Mac slept in between.
        "  Tries: 1 of 4 · 1:29 PM CST lock saved (7 requests, 66 s of work over 1 h 8 min: the Mac slept)"]
    assert lines[-2] == f"Problems: {DEC13_LINE}"


def test_last_game_days_mark_the_challengers_short_day_and_group_the_days_before_install(dec13):
    view, _, _, lines = status_at(dec13, "2026-12-14T12:00Z")   # Monday morning: Dec 13 is the last game day
    assert view.text == "runs 6:00 PM ET"
    # Dec 13's run slept (66 s of work over 1 h 8 min); Dec 12 and 11 have no run in runs.jsonl at all.
    assert lines[-4] == ("Last game days: Dec 13 6/6 (margin2 4/6, Mac asleep) · Dec 12 1/2 · Dec 11 0/1 · before "
                         "install: Dec 10 0/2, Dec 8 0/1")
    assert lines[-3] == ("  Missed games: Dec 13: the Mac slept through saving · Dec 12, Dec 11: no run started before "
                         "the games tipped. Keep the Mac awake with the lid open, ideally plugged in, from when saving "
                         "starts until it finishes.")
    assert lines[-2] == "Problems: none"   # a past miss needs nothing done now
    # Without an install record every day is before it, and the tag is said once.
    with closing(sqlite3.connect(dec13.database)) as conn:
        days = autorun_status.recent_days(conn, dec13, date(2026, 12, 14), None)
    assert days == ("Last game days (before install): Dec 13 6/6 (margin2 4/6) · Dec 12 1/2 · Dec 11 0/1 · "
                    "Dec 10 0/2 · Dec 8 0/1")


def test_a_challenger_turned_off_is_never_short(dec13):
    off = replace(dec13, margin2=replace(dec13.margin2, enabled=False))
    view, _, today, lines = status_at(off, "2026-12-13T21:00Z")
    assert (view.level, view.text) == ("ok", "saved 2:55 PM ET · 6/6")
    assert view.line == "Dec 13: 6 of 6 games saved at 1:55 PM CST"
    assert today is None and lines[2] == "  Saved: elo and margin 6 of 6 at 1:55 PM CST"
    assert "margin2" not in status_at(off, "2026-12-14T12:00Z")[3][-4]


def test_after_a_switch_the_challenger_is_margin(cfg, guard_passes):
    # main_model: margin2. elo and margin2 must save every game; margin is the challenger, compared with margin2.
    switched = save_dec13(replace(cfg, main_model="margin2"), early=("elo", "margin2"), late="margin")
    view, _, _, lines = status_at(switched, "2026-12-13T21:00Z")
    assert (view.level, view.text) == ("warn", "saved 2:55 PM ET · 6/6 · margin 4/6")
    assert view.line == "Dec 13: 6 of 6 games saved at 1:55 PM CST; margin saved 4 of 6 at 2:37 PM CST (2 tipped before it saved)"
    assert lines[2] == "  Saved: elo and margin2 6 of 6 at 1:55 PM CST · margin 4 of 6 at 2:37 PM CST"


@pytest.mark.parametrize("margin2_at, level, text, line", [
    # 58 seconds after elo and margin, as on a normal day: green, and the three are named together.
    ("2026-12-03T23:31:58Z", "ok", "saved 6:31 PM ET · 2/2", "Dec 3: 2 of 2 games saved at 5:31 PM CST"),
    # 15 minutes exactly: still compared.
    ("2026-12-03T23:46:00Z", "ok", "saved 6:31 PM ET · 2/2", "Dec 3: 2 of 2 games saved at 5:31 PM CST"),
    ("2026-12-03T23:46:01Z", "warn", "saved 6:31 PM ET · 2/2 · margin2 late",
     "Dec 3: 2 of 2 games saved at 5:31 PM CST; margin2 saved 2 of 2 at 5:46 PM CST, in another run, more than 15 min after margin, "
     "so those 2 are left out of the head-to-head"),
])
def test_the_challenger_is_short_only_past_the_head_to_heads_15_minutes(margin2_at, level, text, line, slate,
                                                                       guard_passes):
    with closing(sqlite3.connect(slate.database)) as conn:
        for game_id in ("0022600101", "0022600102"):
            for model in ("elo", "margin"):
                add_prediction(conn, game_id, "2026-12-03", model)   # 5:31 PM CST
            add_prediction(conn, game_id, "2026-12-03", "margin2", margin2_at)
        conn.commit()
    autorun_entry.append_record(autorun.paths(slate).runs, INSTALLED_DEC1)
    view, _, _, lines = status_at(slate, "2026-12-04T00:00Z")
    assert (view.level, view.text, view.line) == (level, text, line)
    assert lines[2] == "  Saved: " + ("elo, margin and margin2 2 of 2 at 5:31 PM CST" if margin2_at < "2026-12-03T23:32"
                                      else f"elo and margin 2 of 2 at 5:31 PM CST · margin2 2 of 2 at "
                                           f"{autorun.local(at(margin2_at))}")


def test_a_challenger_that_saved_nothing_is_short_before_its_games_tip(slate):
    # The run saved elo and margin, and margin2 failed to build. Nothing more will save it today: amber at once.
    with closing(sqlite3.connect(slate.database)) as conn:
        for game_id in ("0022600101", "0022600102"):
            for model in ("elo", "margin"):
                add_prediction(conn, game_id, "2026-12-03", model)
        conn.commit()
    autorun_entry.append_record(autorun.paths(slate).runs, INSTALLED_DEC1)
    autorun_entry.touch_heartbeat(autorun.paths(slate).folder, at("2026-12-03T23:40Z"))
    view = autorun_status.look(slate, at("2026-12-03T23:40Z"), JOB_ON)
    assert (view.level, view.text) == ("warn", "saved 6:31 PM ET · 2/2 · margin2 0/2")
    assert view.line == "Dec 3: 2 of 2 games saved at 5:31 PM CST; margin2 saved none"
    # Games that tipped before the job was installed don't count against it: the same day reads green.
    today = autorun_status.read_today(slate, [INSTALLED], at("2026-12-03T23:40Z"))
    assert autorun_status.judge(slate, today, at("2026-12-03T23:40Z"), None).level == "ok"


def test_missed_games_come_before_the_challenger(dec13):
    # BOS @ BKN tipped with no forecast at all: that's the day's state, whatever margin2 did.
    with closing(sqlite3.connect(dec13.database)) as conn:
        conn.execute("DELETE FROM predictions WHERE game_id = '0022600349'")
        conn.commit()
    view, _, _, lines = status_at(dec13, "2026-12-13T21:00Z")
    assert (view.level, view.text) == ("warn", "missed 1 of 6")
    assert view.line == "Dec 13: 5 of 6 games saved; 1 tipped before they could be (the Mac slept during the run)"
    assert lines[2] == "  Saved: elo and margin 5 of 6 at 1:55 PM CST · margin2 4 of 6 at 2:37 PM CST · 1 missed"


@pytest.mark.parametrize("ended, seconds, shown", [
    (None, 41.5, "42 s"),                                    # no end time: the run's own count
    ("2026-12-03T23:31:12Z", 41.5, "42 s"),
    ("2026-12-03T23:35:41Z", 41.5, "42 s"),                  # 299.5 s unaccounted for: not enough to say
    ("2026-12-03T23:35:42Z", 41.5, "42 s of work over 5 min: the Mac slept"),   # 300.5 s
    ("2026-12-04T01:30:00Z", 150.1, "150 s of work over 2 h: the Mac slept"),
])
def test_the_tries_line_says_when_the_mac_slept_through_a_try(ended, seconds, shown, cfg):
    end = {"outcome": "saved", "requests": 7, "seconds": seconds, **({"at": ended} if ended else {})}
    try_ = Try("a", "lock", at("2026-12-03T23:30:00Z"), "saved", "", end)
    assert autorun_status.tries_line([try_], cfg) == f"1 of 4 · 5:30 PM CST lock saved (7 requests, {shown})"


# --- a job installed from another copy of the project (a second checkout) ------------------------

@pytest.fixture
def agents(tmp_path, monkeypatch):
    """A LaunchAgents folder of the test's own, and another copy of the project with its .venv."""
    monkeypatch.setattr(launchd, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    other = tmp_path / "Projects" / "NBA Model"
    python = Path(launchd.program_arguments(other)[0])
    python.parent.mkdir(parents=True)
    python.write_text("")
    return other


def install_plist(data: bytes):
    launchd.plist_path().parent.mkdir(parents=True, exist_ok=True)
    launchd.plist_path().write_bytes(data)


def test_a_job_installed_from_another_copy_names_it_and_asks_nothing_here(agents, cfg):
    # One job per Mac: installing or removing it here would take it from the other copy (and a copy off main
    # would have every run skipped), so nothing suggests either. This copy's own records aren't listed.
    install_plist(plistlib.dumps(launchd.plist_dict(agents)))
    other = autorun_entry.tilde(str(agents))   # '~/Projects/NBA Model' on the owner's Mac
    line = f"the job runs the copy in {other}, not this one; nothing needs doing here"
    now = at("2026-12-14T12:00Z")
    view = autorun_status.look(cfg, now)   # the plist only, as the dashboard reads it
    assert (view.state, view.level, view.text, view.line, view.folder) == (
        "elsewhere", "plain", "in another folder", line, other)
    assert autorun_status.summary(cfg, now)["folder"] == other
    assert autorun_status.status_line(cfg, now) == f"Automatic update: {line}"
    assert autorun_status.today_line(cfg, now) is None
    job = launchd.JobState(True, False, True, False)   # launchctl: loaded and switched on
    lines = autorun_status.status_lines(cfg, now, job)
    assert lines == [f"Automatic update: {line}", f"nba auto status in {other} shows the job's runs and saves"]
    assert not autorun.paths(cfg).folder.exists()   # nothing read or written here
    # launchd not running it is worth a look, though still nothing to do here.
    unloaded = launchd.JobState(True, False, False, False)
    stopped = autorun_status.look(cfg, now, unloaded)
    assert stopped.level == "warn"
    assert stopped.line == line + " (but launchd isn't running it: nba auto status there says why)"
    assert autorun_status.today_line(cfg, now, unloaded) == f"Automatic update: {stopped.line}"


@pytest.mark.parametrize("broken, problem", [
    ("no python", "the installed job runs the copy in {other}, which has no .venv/bin/python: run uv sync there"),
    ("gone", "the installed job runs the copy in {other}, which is gone: reinstall it (nba auto install) from the copy "
             "that should run it"),
    ("not a plist", "the installed job's plist doesn't name a copy of this project to run: reinstall it (nba auto "
                    "install) from the copy that should run it"),
])
def test_a_job_whose_other_copy_cannot_run_is_a_problem(broken, problem, agents, slate):
    install_plist(b"not a plist" if broken == "not a plist" else plistlib.dumps(launchd.plist_dict(agents)))
    if broken == "no python":
        Path(launchd.program_arguments(agents)[0]).unlink()
    if broken == "gone":
        shutil.rmtree(agents)
    problem = problem.format(other=autorun_entry.tilde(str(agents)))
    view = autorun_status.look(slate, at("2026-12-03T20:00Z"))
    assert (view.state, view.level, view.text, view.line) == ("problem", "bad", "not running", problem)
    # This copy's games, saves and tries aren't the job's, so `nba auto status` gives only the problem, which says
    # what fixes it: no check time, no 'Turn off: nba auto remove' and nothing to install here.
    lines = autorun_status.status_lines(slate, at("2026-12-03T20:00Z"), launchd.JobState(True, False, True, False))
    assert lines == [f"Automatic update: problem · {problem}"]
    assert lines[0] == autorun_status.status_line(slate, at("2026-12-03T20:00Z"))   # as `nba status` says it


def test_a_job_installed_from_this_copy_reads_as_before(agents, slate):
    install_plist(plistlib.dumps(launchd.plist_dict(PROJECT_ROOT)))
    autorun_entry.touch_heartbeat(autorun.paths(slate).folder, at("2026-12-03T20:00Z"))
    view = autorun_status.look(slate, at("2026-12-03T20:00Z"))
    assert (view.state, view.text, view.folder) == ("on", "runs 6:30 PM ET", None)


# --- the dry run ----------------------------------------------------------------------------

def test_the_dry_run_explains_the_decision_and_writes_nothing(slate, monkeypatch):
    monkeypatch.setattr(autorun, "git_check", lambda root: "")
    assert autorun.explain(slate, at("2026-12-03T23:30Z")) == [
        "Dry run at 6:30 PM ET on Thu Dec 3 (5:30 PM CST). Nothing is downloaded, written or started.",
        "Today (ET): Thu Dec 3 · 2 game(s) · first tip 7:30 PM ET (6:30 PM CST) · 0 saved by elo and margin",
        "Tries today: none (at most 4)",
        "Backup today: none: the lock runs save from 6:30 PM ET (5:30 PM CST)",
        "Decision: lock. 2 open; first tip 7:30 PM ET; lock run 1 of 4.",
        "A lock run downloads, runs the data checks, fetches the injury report and saves once an injury report from "
        "the last 60 minutes is in (or at its last chance).",
        "Git guard: committed on main.",
    ]
    assert not autorun.paths(slate).folder.exists()


def test_the_dry_run_shows_the_keep_awake_and_the_git_guard(slate, monkeypatch):
    monkeypatch.setattr(autorun, "git_check", lambda root: "uncommitted changes in src")
    early = autorun.explain(slate, at("2026-12-03T23:15Z"))
    assert early[4] == "Decision: wait. 2 open; first tip 7:30 PM ET; runs from 6:30 PM ET (5:30 PM CST)."
    assert early[5] == "The check would stay awake (caffeinate) until the window opens, then decide again."
    due = autorun.explain(slate, at("2026-12-03T23:30Z"))
    assert due[-1] == "Git guard: uncommitted changes in src, so this run would be skipped (code_not_committed)."


def test_the_dry_run_without_a_database(cfg):
    lines = autorun.explain(cfg, at("2026-12-03T23:30Z"))
    assert len(lines) == 2 and lines[1].startswith("Can't read the database (") and lines[1].endswith("a check would skip.")


def test_times_show_eastern_and_this_macs_zone(monkeypatch):
    moment = at("2026-12-03T23:30Z")
    assert autorun.both(moment) == "6:30 PM ET (5:30 PM CST)"
    monkeypatch.setattr(autorun, "LOCAL_ZONE", forecast.EASTERN)
    assert autorun.both(moment) == "6:30 PM ET"


# --- settings -------------------------------------------------------------------------------

def config_with(tmp_path, auto):
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text())
    raw["auto"] = auto
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(path)


def test_the_auto_block_in_config_yaml_holds_the_defaults(tmp_path):
    assert load_config().auto == AutoSettings()
    assert config_with(tmp_path, None).auto == AutoSettings()
    assert config_with(tmp_path, {"lead_minutes": 90, "notify": False}).auto == AutoSettings(lead_minutes=90,
                                                                                            notify=False)


@pytest.mark.parametrize("auto, message", [
    ({"lead": 60}, "unknown auto setting: lead"),
    ({"lead_minutes": 10}, "auto.lead_minutes must be between 30 and 180, not 10"),
    ({"tries_per_day": 0}, "auto.tries_per_day must be between 1 and 6, not 0"),
    ({"earliest_hour_et": 3}, "auto.earliest_hour_et must be between 5 and 12, not 3"),
    ({"notify": "yes"}, "auto.notify"),
    ({"lead_minutes": 60.5}, "auto.lead_minutes"),
])
def test_a_bad_auto_setting_is_an_error(auto, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        config_with(tmp_path, auto)


def test_without_the_runs_record_the_15_minutes_decide(cfg, guard_passes):
    # The same Dec 13 saves, but no record of the run they were in: 42 minutes apart, so left out, as before.
    save_dec13(cfg)
    autorun.paths(cfg).runs.write_text("")
    autorun_entry.append_record(autorun.paths(cfg).runs, INSTALLED)
    view = status_at(cfg, "2026-12-13T21:00Z")[0]
    assert view.line == (f"{DEC13_LINE}, in another run, more than 15 min after margin, so those 4 are left out of the "
                         "head-to-head")
