"""Puts every input for the margin model into one table: one row per game.

Each part is built one date at a time from earlier games only, and the combined row
keeps `data_through`, the latest result date any part used, so the no-peeking check
covers the whole table.
"""

import pandas as pd

from nbaforecast.config import EloSettings
from nbaforecast.features.availability import availability_features
from nbaforecast.features.rest_travel import rest_travel_features
from nbaforecast.features.team_strength import strength_features
from nbaforecast.models.elo import EloRun, load_games, run_elo


def load_team_box(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT game_id, team_id, fgm, fg3m, fga, fta, ftm, oreb, dreb, tov FROM team_box", conn)


def load_arenas(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM arenas", conn)


def load_player_box(conn) -> pd.DataFrame:
    return pd.read_sql_query("""SELECT game_id, player_id, team_id, minutes, pts, fgm, ftm, fga, fta, dreb, oreb,
                                       ast, stl, blk, pf, tov FROM player_box""", conn)


def load_injury_reports(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT published_utc, game_date, team_id, player_id, status FROM injury_reports", conn)


def load_player_names(conn) -> dict[int, str]:
    return dict(conn.execute("SELECT player_id, MAX(player_name) FROM player_box GROUP BY player_id"))


def build_features(games: pd.DataFrame, team_box: pd.DataFrame, arenas: pd.DataFrame,
                   elo_settings: EloSettings, elo_run: EloRun | None = None,
                   player_box: pd.DataFrame | None = None, injury_reports: pd.DataFrame | None = None,
                   player_names: dict[int, str] | None = None) -> pd.DataFrame:
    elo = (elo_run or run_elo(games, elo_settings)).predictions
    ppe = elo_settings.points_per_elo
    base = elo[["game_id", "season", "game_date", "tip_utc", "game_type", "cup_stage", "status",
                "home_team_id", "away_team_id", "neutral_site", "home_pts", "away_pts",
                "home_elo", "away_elo"]].copy()
    base["home_court_elo"] = elo["home_court"]
    base["elo_diff"] = (elo["home_elo"] - elo["away_elo"]) / ppe
    base["home_court"] = elo["home_court"] / ppe   # Elo's learned home court, in points (0 at neutral sites)
    base["league_total"] = elo["proj_home"] + elo["proj_away"]

    strength = strength_features(games, team_box)
    strength["adj_diff"] = strength["adj_home"] - strength["adj_away"]
    rest = rest_travel_features(games, arenas)
    out = base.merge(strength, on="game_id", how="left").merge(rest, on="game_id", how="left")
    extra = [c for c in ("cup_group", "overtime_periods") if c in games]
    if extra:
        out = out.merge(games[["game_id"] + extra], on="game_id", how="left")
    if player_box is not None:
        avail = availability_features(games, player_box, injury_reports, player_names)
        avail["inj_hind_diff"] = avail["inj_away_hind"] - avail["inj_home_hind"]
        avail["inj_rep_diff"] = avail["inj_away_rep"] - avail["inj_home_rep"]
        out = out.merge(avail, on="game_id", how="left")

    # The latest result date any part used. Both are strictly before the game's date.
    out["data_through"] = pd.concat([elo["data_through"], out["strength_through"]], axis=1).max(axis=1)
    out.loc[elo["data_through"].isna().values & out["strength_through"].isna().values, "data_through"] = None
    feature_cols = ["efg_diff", "tov_diff", "orb_diff", "ftr_diff", "form_diff", "form_home", "form_away", "adj_diff",
                    "b2b_home", "b2b_away", "rest_diff", "travel_diff", "tz_diff"]
    out[feature_cols] = out[feature_cols].fillna(0.0)
    return out.drop(columns=["strength_through"])


def build_from_db(conn, elo_settings: EloSettings, elo_run: EloRun | None = None) -> pd.DataFrame:
    games = load_games(conn)
    return build_features(games, load_team_box(conn), load_arenas(conn), elo_settings, elo_run,
                          load_player_box(conn), load_injury_reports(conn), load_player_names(conn))
