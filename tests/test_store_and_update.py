import sqlite3
from datetime import date

import pandas as pd
import pytest
from conftest import BOS, LAL, MIN, NYK, df, game_rows, players_for, schedule_row

from nbaforecast.data import store
from nbaforecast.data.fetch import Fetcher
from nbaforecast.data.update import SuspectData, requests_for_season, run_update


class FakeNBA:
    """Stands in for stats.nba.com. Returns tiny seasons and counts every call."""

    def __init__(self, seasons):
        self.seasons = seasons  # {"2024-25": {"team_log": rows, "player_log": rows, "schedule": rows}}
        self.calls = []

    def __call__(self, kind, label, season_type, timeout):
        self.calls.append((kind, label, season_type))
        if season_type == "IST" and kind == "team_log":   # the Cup log, when a test gives one
            return df(self.seasons.get(label, {}).get("ist_team_log", []))
        if season_type != "Regular Season" and kind != "schedule":
            return pd.DataFrame()
        return df(self.seasons.get(label, {}).get(kind, []))


def tiny_season(season_id="22024", prefix="00224", date_="2024-10-22", extra_schedule=()):
    gid1, gid2 = f"{prefix}00001", f"{prefix}00002"
    teams = game_rows(gid1, LAL, MIN, 110, 103, season_id=season_id, game_date=date_) + \
        game_rows(gid2, BOS, NYK, 99, 101, season_id=season_id, game_date=date_)
    players = players_for(gid1, LAL, 110) + players_for(gid1, MIN, 103) + \
        players_for(gid2, BOS, 99) + players_for(gid2, NYK, 101)
    for p in players:
        p["SEASON_ID"] = season_id
    sched = [schedule_row(gid1, LAL, MIN, date=date_), schedule_row(gid2, BOS, NYK, date=date_), *extra_schedule]
    return {"team_log": teams, "player_log": players, "schedule": sched}


def make_fetcher(tmp_path, fake):
    return Fetcher(tmp_path / "raw", delay_seconds=0, caller=fake, sleep=lambda s: None)


def test_upsert_twice_does_not_duplicate(conn):
    rows = pd.DataFrame([{"season": 2024, "team_id": LAL, "team_abbr": "LAL", "team_name": "Lakers"}])
    store.upsert(conn, "team_seasons", rows, ["season", "team_id"])
    store.upsert(conn, "team_seasons", rows, ["season", "team_id"])
    assert conn.execute("SELECT COUNT(*) FROM team_seasons").fetchone()[0] == 1


def test_update_is_safe_to_run_twice(tmp_path, conn):
    fake = FakeNBA({"2024-25": tiny_season()})
    today = date(2025, 1, 5)
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=today)
    first = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], conn.execute("SELECT COUNT(*) FROM player_box").fetchone()[0]
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=today)
    second = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], conn.execute("SELECT COUNT(*) FROM player_box").fetchone()[0]
    assert first == second == (2, 20)


def test_finished_seasons_are_downloaded_once_then_read_from_cache(tmp_path):
    fake = FakeNBA({"2023-24": tiny_season("22023", "00223", "2023-10-25"), "2024-25": tiny_season()})
    today = date(2025, 1, 5)
    c1 = store.connect(tmp_path / "a.sqlite")
    run_update(c1, make_fetcher(tmp_path, fake), first_season=2023, today=today)
    calls_2023 = [c for c in fake.calls if c[1] == "2023-24"]
    assert calls_2023, "first run downloads 2023-24"

    # A fresh database (say you deleted it) rebuilds 2023-24 from the cache with no downloads.
    fake.calls.clear()
    c2 = store.connect(tmp_path / "b.sqlite")
    run_update(c2, make_fetcher(tmp_path, fake), first_season=2023, today=today)
    assert not [c for c in fake.calls if c[1] == "2023-24"]
    assert [c for c in fake.calls if c[1] == "2024-25"], "the season in progress is always refreshed"
    assert c2.execute("SELECT COUNT(*) FROM games WHERE season = 2023").fetchone()[0] == 2


def test_scheduled_game_becomes_final(tmp_path, conn):
    upcoming = schedule_row("0022400003", LAL, BOS, status=1, date="2024-10-24")
    fake = FakeNBA({"2024-25": tiny_season(extra_schedule=[upcoming])})
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2024, 10, 23))
    assert conn.execute("SELECT status FROM games WHERE game_id = '0022400003'").fetchone()[0] == "scheduled"

    season = tiny_season(extra_schedule=[{**upcoming, "gameStatus": 3}])
    season["team_log"] += game_rows("0022400003", LAL, BOS, 105, 100, game_date="2024-10-24")
    season["player_log"] += players_for("0022400003", LAL, 105) + players_for("0022400003", BOS, 100)
    fake.seasons["2024-25"] = season
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2024, 10, 25))
    assert conn.execute("SELECT status, home_pts FROM games WHERE game_id = '0022400003'").fetchone() == ("final", 105)


def test_game_removed_from_source_is_removed_from_database(tmp_path, conn):
    upcoming = schedule_row("0022400003", LAL, BOS, status=1, date="2024-10-24")
    fake = FakeNBA({"2024-25": tiny_season(extra_schedule=[upcoming])})
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2024, 10, 23))
    assert conn.execute("SELECT COUNT(*) FROM games").fetchone()[0] == 3

    fake.seasons["2024-25"] = tiny_season()  # the scheduled game was postponed and dropped
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2024, 10, 24))
    assert conn.execute("SELECT COUNT(*) FROM games").fetchone()[0] == 2


def test_game_in_progress_stays_scheduled_until_it_is_over(tmp_path, conn):
    # The logs list a game from tip-off on, with its score so far and no result; the schedule
    # says it's on (2). It's a Cup game too, so it's in the Cup log as well.
    on_now = schedule_row("0022400003", LAL, BOS, status=2, date="2024-10-24")
    live = [dict(r, WL=None) for r in game_rows("0022400003", LAL, BOS, 49, 63, game_date="2024-10-24", minutes=120)]
    season = tiny_season(extra_schedule=[on_now])
    season["team_log"] += live
    season["ist_team_log"] = live
    season["player_log"] += players_for("0022400003", LAL, 49, minutes=120) + players_for("0022400003", BOS, 63, minutes=120)
    fake = FakeNBA({"2024-25": season})
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2024, 10, 24))
    game = lambda: conn.execute("SELECT status, home_pts, away_pts, cup_stage FROM games WHERE game_id = '0022400003'").fetchone()
    rows = lambda table: conn.execute(f"SELECT COUNT(*) FROM {table} WHERE game_id = '0022400003'").fetchone()[0]
    assert game() == ("scheduled", None, None, None), "as before tip-off (this schedule row doesn't mark it a Cup game)"
    assert rows("team_box") == rows("player_box") == 0
    assert conn.execute("SELECT COUNT(*) FROM games WHERE status = 'final'").fetchone()[0] == 2

    # Once it's over (status 3, a winner in the log), the next update stores the final score and box score.
    done = game_rows("0022400003", LAL, BOS, 101, 99, game_date="2024-10-24")
    season = tiny_season(extra_schedule=[{**on_now, "gameStatus": 3}])
    season["team_log"] += done
    season["ist_team_log"] = done
    season["player_log"] += players_for("0022400003", LAL, 101) + players_for("0022400003", BOS, 99)
    fake.seasons["2024-25"] = season
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2024, 10, 25))
    assert game() == ("final", 101, 99, "cup")
    assert (rows("team_box"), rows("player_box")) == (2, 10)


def test_game_that_ends_between_the_downloads_waits_for_the_next_update(tmp_path, conn):
    # The logs were downloaded 4 seconds before the buzzer (98-97, no result yet); the
    # schedule, downloaded seconds later, already says it's over (3).
    season = tiny_season(extra_schedule=[schedule_row("0022400003", LAL, BOS, status=3, date="2024-10-24")])
    season["team_log"] += [dict(r, WL=None) for r in game_rows("0022400003", LAL, BOS, 98, 97, game_date="2024-10-24", minutes=239.9)]
    season["player_log"] += players_for("0022400003", LAL, 98, minutes=239.9) + players_for("0022400003", BOS, 97, minutes=239.9)
    run_update(conn, make_fetcher(tmp_path, FakeNBA({"2024-25": season})), first_season=2024, today=date(2024, 10, 24))
    # Kept as scheduled, not dropped, so the freshness check still waits for its result.
    assert conn.execute("SELECT status, home_pts FROM games WHERE game_id = '0022400003'").fetchone() == ("scheduled", None)
    assert conn.execute("SELECT COUNT(*) FROM team_box WHERE game_id = '0022400003'").fetchone()[0] == 0


def test_new_season_before_its_first_game(tmp_path, conn):
    # From July 1 the new season is the current one, and until its first game its logs are empty.
    opener = [schedule_row("0022500001", LAL, MIN, status=1, date="2025-10-21"),
              schedule_row("0022500002", BOS, NYK, status=1, date="2025-10-21")]
    fake = FakeNBA({"2024-25": tiny_season(), "2025-26": {"schedule": opener}})
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2025, 10, 21))
    assert conn.execute("SELECT status, COUNT(*) FROM games WHERE season = 2025 GROUP BY status").fetchall() == [("scheduled", 2)]
    assert conn.execute("SELECT COUNT(*) FROM games WHERE season = 2024 AND status = 'final'").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM team_seasons WHERE season = 2025").fetchone()[0] == 0


def test_games_names_opponents_before_they_play_in_the_new_season(tmp_path, monkeypatch):
    # In a season's first days the newest season in team_seasons lists only the teams that have
    # played in it; `nba games` still names every opponent, by its latest abbreviation.
    from dataclasses import replace

    from rich.console import Console
    from typer.testing import CliRunner

    from nbaforecast import cli
    from nbaforecast.config import load_config
    from nbaforecast.data.transform import build_games, normalize_team_log

    db = tmp_path / "nba.sqlite"
    conn = store.connect(db)
    store.upsert(conn, "games", build_games(normalize_team_log(df(game_rows("0022400001", LAL, MIN, 110, 103))), None, set()),
                 ["game_id"])
    store.upsert(conn, "team_seasons", pd.DataFrame([
        {"season": 2024, "team_id": LAL, "team_abbr": "LAL", "team_name": "Lakers"},
        {"season": 2024, "team_id": MIN, "team_abbr": "MIN", "team_name": "Timberwolves"},
        {"season": 2025, "team_id": BOS, "team_abbr": "BOS", "team_name": "Celtics"}]), ["season", "team_id"])
    conn.close()
    monkeypatch.setattr(cli, "load_config", lambda: replace(load_config(), database=db))
    monkeypatch.setattr(cli, "console", Console(width=200))
    out = CliRunner().invoke(cli.app, ["games", "LAL"])
    assert out.exit_code == 0, out.output
    assert "vs MIN" in out.output and "?" not in out.output


def test_an_old_games_stale_schedule_status_is_ignored(tmp_path, conn):
    # A schedule status that never updates can hold a finished game back for two days at most.
    season = tiny_season()
    season["schedule"][0]["gameStatus"] = 1
    run_update(conn, make_fetcher(tmp_path, FakeNBA({"2024-25": season})), first_season=2024, today=date(2025, 1, 5))
    assert conn.execute("SELECT COUNT(*) FROM games WHERE status = 'final'").fetchone()[0] == 2


def test_postseason_requests_skipped_before_april_of_current_season():
    kinds = requests_for_season(2026, date(2026, 11, 28))
    assert ("team_log", "Playoffs") not in kinds and ("team_log", "IST") in kinds
    assert ("team_log", "Playoffs") in requests_for_season(2024, date(2026, 11, 28))
    assert ("team_log", "IST") not in requests_for_season(2010, date(2026, 11, 28))


# --- the automatic update's guard (guard=True): a download that looks wrong is not stored ------

def finals(conn):
    return conn.execute("SELECT COUNT(*) FROM games WHERE status = 'final'").fetchone()[0]


def test_a_download_that_loses_stored_final_scores_is_refused_with_the_guard(tmp_path, conn):
    fake = FakeNBA({"2024-25": tiny_season()})
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2025, 1, 5))
    cut_off = tiny_season()   # a game log cut off before the second game
    cut_off["team_log"] = [r for r in cut_off["team_log"] if r["GAME_ID"] != "0022400002"]
    cut_off["player_log"] = [r for r in cut_off["player_log"] if r["GAME_ID"] != "0022400002"]
    fake.seasons["2024-25"] = cut_off
    with pytest.raises(SuspectData, match=r"1 game\(s\) stored as final have no final score .*0022400002"):
        run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2025, 1, 6), guard=True)
    assert finals(conn) == 2   # the stored season is left as it was
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2025, 1, 6))
    assert finals(conn) == 1   # without the guard (`nba update`), stored as downloaded


def test_a_recent_schedule_final_missing_from_the_game_log_is_refused_with_the_guard(tmp_path, conn):
    season = tiny_season(extra_schedule=[schedule_row("0022400003", LAL, BOS, status=3, date="2024-10-22")])
    fake = FakeNBA({"2024-25": season})
    with pytest.raises(SuspectData, match=r"the schedule calls 1 recent game\(s\) final.*0022400003"):
        run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2024, 10, 23), guard=True)
    assert conn.execute("SELECT COUNT(*) FROM games").fetchone()[0] == 0
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2024, 10, 23))
    assert conn.execute("SELECT COUNT(*) FROM games WHERE game_id = '0022400003'").fetchone()[0] == 0   # dropped


def test_the_guard_lets_through_games_still_being_played(tmp_path, conn):
    # Yesterday's late game: the schedule says it just ended (3), the log has its score so far
    # and no result yet. It's held as scheduled, as without the guard.
    season = tiny_season(extra_schedule=[schedule_row("0022400003", LAL, BOS, status=3, date="2024-10-22")])
    season["team_log"] += [dict(r, WL=None) for r in game_rows("0022400003", LAL, BOS, 98, 97, game_date="2024-10-22",
                                                               minutes=239.9)]
    season["player_log"] += players_for("0022400003", LAL, 98, minutes=239.9) + \
        players_for("0022400003", BOS, 97, minutes=239.9)
    run_update(conn, make_fetcher(tmp_path, FakeNBA({"2024-25": season})), first_season=2024,
               today=date(2024, 10, 23), guard=True)
    assert conn.execute("SELECT status FROM games WHERE game_id = '0022400003'").fetchone()[0] == "scheduled"
    assert finals(conn) == 2


def test_the_guard_lets_through_a_new_season_before_its_first_game(tmp_path, conn):
    opener = [schedule_row("0022500001", LAL, MIN, status=1, date="2025-10-21")]
    fake = FakeNBA({"2024-25": tiny_season(), "2025-26": {"schedule": opener}})
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2025, 10, 21), guard=True)
    run_update(conn, make_fetcher(tmp_path, fake), first_season=2024, today=date(2025, 10, 22), guard=True)
    assert conn.execute("SELECT season, status FROM games WHERE season = 2025").fetchall() == [(2025, "scheduled")]


def test_connect_waits_as_long_as_it_is_told(tmp_path, monkeypatch):
    seen = []
    real = sqlite3.connect
    monkeypatch.setattr(store.sqlite3, "connect", lambda path, timeout: seen.append(timeout) or real(path))
    store.connect(tmp_path / "a.sqlite").close()
    store.connect(tmp_path / "a.sqlite", timeout=60).close()
    assert seen == [5.0, 60]
