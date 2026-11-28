from datetime import date

import pandas as pd
from conftest import BOS, LAL, MIN, NYK, df, game_rows, players_for, schedule_row

from nbaforecast.data import store
from nbaforecast.data.fetch import Fetcher
from nbaforecast.data.update import requests_for_season, run_update


class FakeNBA:
    """Stands in for stats.nba.com. Returns tiny seasons and counts every call."""

    def __init__(self, seasons):
        self.seasons = seasons  # {"2024-25": {"team_log": rows, "player_log": rows, "schedule": rows}}
        self.calls = []

    def __call__(self, kind, label, season_type, timeout):
        self.calls.append((kind, label, season_type))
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


def test_postseason_requests_skipped_before_april_of_current_season():
    kinds = requests_for_season(2026, date(2026, 11, 28))
    assert ("team_log", "Playoffs") not in kinds and ("team_log", "IST") in kinds
    assert ("team_log", "Playoffs") in requests_for_season(2024, date(2026, 11, 28))
    assert ("team_log", "IST") not in requests_for_season(2010, date(2026, 11, 28))
