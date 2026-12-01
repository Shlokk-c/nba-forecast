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
    """Both team rows of a game. A finished game has a winner (WL); for a game still being
    played, set WL back to None."""
    rows = [team_row(game_id, home, away, True, home_pts, **kw), team_row(game_id, away, home, False, away_pts, **kw)]
    if home_pts != away_pts:
        rows[0]["WL"], rows[1]["WL"] = ("W", "L") if home_pts > away_pts else ("L", "W")
    return rows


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


def synthetic_games(seasons=(2022, 2023), teams=6, days=40, seed=0, scheduled_days=0):
    """A small fake league in the shape of the games table.

    Each team has a hidden true strength; margins are strength difference + 3 for home +
    noise. Every day, the teams are paired off into games. The last `scheduled_days` of
    the final season are left unplayed (status "scheduled", no scores).
    """
    import random
    from datetime import date, timedelta

    rng = random.Random(seed)
    strength = {1000 + t: rng.gauss(0, 6) for t in range(teams)}
    rows, n = [], 0
    for season in seasons:
        start = date(season, 10, 20)
        for d in range(days):
            day = (start + timedelta(days=d)).isoformat()
            ids = list(strength)
            rng.shuffle(ids)
            unplayed = season == seasons[-1] and d >= days - scheduled_days
            for home, away in zip(ids[::2], ids[1::2]):
                n += 1
                margin = round(strength[home] - strength[away] + 3 + rng.gauss(0, 11)) or 1
                rows.append({
                    "game_id": f"002{season % 100:02d}{n:05d}", "season": season, "game_date": day,
                    "tip_utc": f"{day}T23:30:00Z", "game_type": "regular", "cup_stage": None,
                    "status": "scheduled" if unplayed else "final",
                    "home_team_id": home, "away_team_id": away,
                    "home_pts": None if unplayed else 110 + max(margin, 0),
                    "away_pts": None if unplayed else 110 + max(-margin, 0),
                    "neutral_site": 0,
                })
    return pd.DataFrame(rows)


def synthetic_team_box(games, seed=0):
    """Plausible box scores for every finished synthetic game (points add up)."""
    import random

    rng = random.Random(seed)
    rows = []
    for g in games[games["status"] == "final"].itertuples(index=False):
        for team, pts in ((g.home_team_id, g.home_pts), (g.away_team_id, g.away_pts)):
            fg3m, ftm = rng.randint(8, 16), rng.randint(12, 22)
            fgm = max((int(pts) - ftm - fg3m) // 2, 20)
            rows.append({"game_id": g.game_id, "team_id": team, "fgm": fgm, "fg3m": fg3m,
                         "fga": fgm + rng.randint(40, 50), "fta": ftm + rng.randint(3, 8), "ftm": ftm,
                         "oreb": rng.randint(7, 14), "dreb": rng.randint(30, 38), "tov": rng.randint(10, 17)})
    return pd.DataFrame(rows)


def synthetic_arenas(games):
    """Every synthetic team in its own city, spread across the US."""
    cities = [("Boston", 42.36, -71.06, "America/New_York"), ("Miami", 25.78, -80.19, "America/New_York"),
              ("Chicago", 41.88, -87.67, "America/Chicago"), ("Denver", 39.75, -105.0, "America/Denver"),
              ("Portland", 45.53, -122.67, "America/Los_Angeles"), ("Dallas", 32.79, -96.81, "America/Chicago"),
              ("Phoenix", 33.45, -112.07, "America/Phoenix"), ("Atlanta", 33.76, -84.40, "America/New_York"),
              ("Seattle", 47.62, -122.35, "America/Los_Angeles"), ("Toronto", 43.64, -79.38, "America/Toronto")]
    teams = sorted(set(games["home_team_id"]) | set(games["away_team_id"]))
    return pd.DataFrame([{"team_id": t, "team_abbr": f"T{i}", "first_season": 2000, "last_season": 9999,
                          "city": c[0], "latitude": c[1], "longitude": c[2], "timezone": c[3], "note": None}
                         for i, (t, c) in enumerate(zip(teams, cities))])


def with_home_cities(games, arenas):
    """Fill arena_city with the home team's city, as the real games table has."""
    city = dict(zip(arenas["team_id"], arenas["city"]))
    return games.assign(arena_city=games["home_team_id"].map(city))
