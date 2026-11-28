"""Small hand-made NBA data for tests. Nothing here touches the network."""

import pandas as pd
import pytest

from nbaforecast.data import store

LAL, MIN, BOS, NYK = 1610612747, 1610612750, 1610612738, 1610612752
ABBR = {LAL: "LAL", MIN: "MIN", BOS: "BOS", NYK: "NYK"}

STAT_COLS = ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PF"]


def team_row(game_id, team, opp, home, pts, game_date="2024-10-22", season_id="22024", minutes=240):
    row = {
        "SEASON_ID": season_id, "TEAM_ID": team, "TEAM_ABBREVIATION": ABBR[team],
        "TEAM_NAME": f"{ABBR[team]} name", "GAME_ID": game_id, "GAME_DATE": game_date,
        "MATCHUP": f"{ABBR[team]} vs. {ABBR[opp]}" if home else f"{ABBR[team]} @ {ABBR[opp]}",
        "WL": None, "MIN": minutes, "PTS": pts, "PLUS_MINUS": 0,
    }
    row.update({c: 1 for c in STAT_COLS})
    return row


def game_rows(game_id, home, away, home_pts, away_pts, **kw):
    return [team_row(game_id, home, away, True, home_pts, **kw), team_row(game_id, away, home, False, away_pts, **kw)]


def player_row(game_id, player_id, team, pts, minutes, season_id="22024"):
    row = {
        "SEASON_ID": season_id, "PLAYER_ID": player_id, "PLAYER_NAME": f"Player {player_id}",
        "TEAM_ID": team, "TEAM_ABBREVIATION": ABBR[team], "TEAM_NAME": "x", "GAME_ID": game_id,
        "GAME_DATE": "2024-10-22", "MATCHUP": "x", "WL": None, "MIN": minutes, "PTS": pts, "PLUS_MINUS": 0,
    }
    row.update({c: 0 for c in STAT_COLS})
    return row


def players_for(game_id, team, team_pts, minutes=240):
    """Five players who split the team's points and minutes evenly."""
    each_pts, each_min = team_pts // 5, minutes / 5
    rows = [player_row(game_id, team * 10 + i, team, each_pts, each_min) for i in range(5)]
    rows[0]["PTS"] += team_pts - each_pts * 5
    return rows


def schedule_row(game_id, home, away, status=3, date="2024-10-22", city=None, neutral=False,
                 subtype="", sublabel=""):
    return {
        "gameId": game_id, "gameDateEst": f"{date}T00:00:00Z", "gameDateTimeUTC": f"{date}T23:30:00Z",
        "gameStatus": status, "gameLabel": "", "gameSubLabel": sublabel, "gameSubtype": subtype,
        "arenaName": f"{city} Arena" if city else None, "arenaCity": city, "arenaState": "",
        "isNeutral": neutral, "homeTeam_teamId": home, "awayTeam_teamId": away,
        "homeTeam_score": None, "awayTeam_score": None,
    }


@pytest.fixture
def conn():
    c = store.connect(":memory:")
    yield c
    c.close()


def df(rows):
    return pd.DataFrame(rows)
