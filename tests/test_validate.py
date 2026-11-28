from datetime import date

import pandas as pd
from conftest import BOS, LAL, MIN, NYK, df, game_rows, players_for

from nbaforecast.data import store
from nbaforecast.data.transform import (
    TEAM_BOX_COLUMNS, build_games, normalize_player_log, normalize_team_log, team_seasons,
)
from nbaforecast.data.transform import ARENAS_CSV
from nbaforecast.data.validate import run_checks

TODAY = date(2024, 10, 30)  # during the 2024-25 season, so season-count checks don't apply


def load(conn, team_rows, player_rows):
    log = normalize_team_log(df(team_rows))
    store.upsert(conn, "games", build_games(log, None, set()), ["game_id"])
    store.upsert(conn, "team_box", log[TEAM_BOX_COLUMNS], ["game_id", "team_id"])
    store.upsert(conn, "player_box", normalize_player_log(df(player_rows)), ["game_id", "player_id"])
    store.upsert(conn, "team_seasons", team_seasons(log), ["season", "team_id"])
    store.replace_table(conn, "arenas", pd.read_csv(ARENAS_CSV))


def clean_data():
    teams = game_rows("0022400001", LAL, MIN, 110, 103) + game_rows("0022400002", BOS, NYK, 99, 101)
    players = (players_for("0022400001", LAL, 110) + players_for("0022400001", MIN, 103)
               + players_for("0022400002", BOS, 99) + players_for("0022400002", NYK, 101))
    return teams, players


def checks_failed(conn):
    return {i.check for i in run_checks(conn, TODAY)}


def test_clean_data_passes_every_check(conn):
    load(conn, *clean_data())
    assert run_checks(conn, TODAY) == []


def test_missing_team_row_is_caught(conn):
    teams, players = clean_data()
    load(conn, teams, players)
    conn.execute("DELETE FROM team_box WHERE game_id = '0022400001' AND team_id = ?", (MIN,))
    assert "two_rows_per_game" in checks_failed(conn)


def test_two_home_teams_is_caught(conn):
    teams, players = clean_data()
    teams[1]["MATCHUP"] = "MIN vs. LAL"
    load(conn, teams, players)
    assert "orphan_team_rows" in checks_failed(conn)


def test_score_mismatch_is_caught(conn):
    load(conn, *clean_data())
    conn.execute("UPDATE games SET home_pts = 111 WHERE game_id = '0022400001'")
    assert "scores_match" in checks_failed(conn)


def test_player_points_mismatch_is_caught(conn):
    teams, players = clean_data()
    players[0]["PTS"] += 2
    load(conn, teams, players)
    assert "player_points" in checks_failed(conn)


def test_short_season_is_caught(conn):
    teams = [dict(r, SEASON_ID="22015") for r in game_rows("0021500001", LAL, MIN, 100, 90)]
    players = players_for("0021500001", LAL, 100) + players_for("0021500001", MIN, 90)
    load(conn, teams, players)
    failed = checks_failed(conn)
    assert "season_game_count" in failed and "games_per_team" in failed


def test_unlisted_venue_city_is_flagged(conn):
    load(conn, *clean_data())
    conn.execute("UPDATE games SET arena_city = 'Abu Dhabi' WHERE game_id = '0022400001'")
    assert "unlisted_venue" in checks_failed(conn)


def test_wrong_team_id_in_arena_table_is_caught(conn):
    load(conn, *clean_data())
    conn.execute("DELETE FROM arenas WHERE team_abbr = 'LAL'")
    assert "arena_coverage" in checks_failed(conn)
