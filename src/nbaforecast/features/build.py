"""Puts every input for the margin models into one table: one row per game.

Each part is built one date at a time from earlier games only, and the combined row
keeps `data_through`, the latest result date any part used, so the no-peeking check
covers the whole table.

To build once and serve every model (elo, margin and margin2), load the raw tables once
(load_tables), build the plain table (build_from_tables), and add margin2's inputs to it
only when margin2 runs (add_margin2_from_tables). The plain table is all elo and margin
need, and margin gives the same forecasts on the plain table and on the margin2 one.
"""

import hashlib
from dataclasses import dataclass

import pandas as pd

from nbaforecast.config import EloSettings, Margin2Settings
from nbaforecast.features.availability import availability_features
from nbaforecast.features.availability_v2 import OUTPUT_COLUMNS as INJURY_V2_COLUMNS
from nbaforecast.features.availability_v2 import availability_v2_features
from nbaforecast.features.ensemble_components import COMPONENT_COLUMNS, ensemble_components
from nbaforecast.features.player_ratings import PLAYER_RATING_COLUMNS, player_rating_features
from nbaforecast.features.rest_travel import rest_travel_features
from nbaforecast.features.schedule_stakes import SCHEDULE_COLUMNS, schedule_stakes_features
from nbaforecast.features.team_strength import strength_features
from nbaforecast.models.elo import EloRun, load_games, run_elo

# Each margin2 part's latest result date; add_margin2_features folds them into data_through.
MARGIN2_THROUGH = ["pr_through", "inj2_through", "sched_through", "comp_through"]
# The columns add_margin2_features adds: every part's own, less game_id and its through-date.
MARGIN2_COLUMNS = [c for part in (PLAYER_RATING_COLUMNS, INJURY_V2_COLUMNS, SCHEDULE_COLUMNS, COMPONENT_COLUMNS)
                   for c in part if c != "game_id" and c not in MARGIN2_THROUGH]


def load_team_box(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT game_id, team_id, fgm, fg3m, fga, fta, ftm, oreb, dreb, tov FROM team_box", conn)


def load_arenas(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM arenas", conn)


def load_player_box(conn) -> pd.DataFrame:
    return pd.read_sql_query("""SELECT game_id, player_id, team_id, minutes, pts, fgm, ftm, fga, fta, fg3m, dreb, oreb,
                                       ast, stl, blk, pf, tov, plus_minus FROM player_box""", conn)


def load_team_seasons(conn) -> pd.DataFrame:
    """Each season's teams with that season's abbreviation (the stakes simulation reads conferences from it)."""
    return pd.read_sql_query("SELECT season, team_id, team_abbr, team_name FROM team_seasons", conn)


def load_injury_reports(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT published_utc, game_date, team_id, player_id, status FROM injury_reports", conn)


def load_player_names(conn) -> dict[int, str]:
    return dict(conn.execute("SELECT player_id, MAX(player_name) FROM player_box GROUP BY player_id"))


def build_features(games: pd.DataFrame, team_box: pd.DataFrame, arenas: pd.DataFrame,
                   elo_settings: EloSettings, elo_run: EloRun | None = None,
                   player_box: pd.DataFrame | None = None, injury_reports: pd.DataFrame | None = None,
                   player_names: dict[int, str] | None = None, team_seasons: pd.DataFrame | None = None,
                   margin2: Margin2Settings | None = None) -> pd.DataFrame:
    """The margin model's inputs, plus margin2's (add_margin2_features) when `margin2` is
    given and enabled and there are player box scores. margin2 also needs `team_seasons`."""
    with_margin2 = margin2 is not None and margin2.enabled and player_box is not None
    if with_margin2 and team_seasons is None:
        raise ValueError("margin2's stakes inputs need team_seasons (load_team_seasons)")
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
    out = out.drop(columns=["strength_through"])
    if with_margin2:
        out = add_margin2_features(out, games, player_box, injury_reports, arenas, team_seasons, margin2,
                                   player_names)
    return out


def add_margin2_features(features: pd.DataFrame, games: pd.DataFrame, player_box: pd.DataFrame,
                         injury_reports: pd.DataFrame | None, arenas: pd.DataFrame, team_seasons: pd.DataFrame,
                         settings: Margin2Settings, player_names: dict[int, str] | None = None) -> pd.DataFrame:
    """The build_features table plus margin2's inputs (models/margin2.py), one row per game:

        player ratings     pr_home, pr_away, pr_diff (features/player_ratings.py)
        injuries v2        inj2_m, inj2_bs, inj2_br, the hindsight inj2_m_hind (training only)
                           and the missing lists (features/availability_v2.py)
        schedule, stakes   mc_*, alt_*, fat_*, po_* (features/schedule_stakes.py)
        stack components   gp_*, pbox_*, ppm_*, f_margin (features/ensemble_components.py)

    Every builder gets the whole history in `games`, never recent seasons only: the stakes
    simulation runs one random stream through every season, and the P(plays) and injury
    models learn from all earlier seasons, so cutting old seasons would change today's numbers.

    Stakes and injuries v2 are made for the next game day. A game weeks ahead gets today's
    standings and lineups, and its numbers move as the days in between are played. That is
    fine because only today's games are ever locked into the prediction log.
    """
    b2b = features[["game_id", "b2b_home", "b2b_away"]]
    parts = [player_rating_features(games, player_box, injury_reports, settings.player_ratings),
             availability_v2_features(games, player_box, injury_reports, b2b, settings.injuries, player_names),
             schedule_stakes_features(games, arenas, team_seasons, features, settings.schedule),
             ensemble_components(games, player_box, settings.components)]
    out = features
    for part in parts:
        clash = (set(part.columns) & set(out.columns)) - {"game_id"}
        if clash:
            raise ValueError(f"margin2 inputs would overwrite {sorted(clash)}")
        if not (part["game_id"].is_unique and features["game_id"].isin(part["game_id"]).all()):
            raise ValueError("every margin2 part needs exactly one row per game")
        out = out.merge(part, on="game_id", how="left")
    out["pr_diff"] = out["pr_diff"].fillna(0.0)   # a team with no players on record yet: no gap
    # data_through becomes the latest result date any part used, margin2's included.
    used = out[["data_through", *MARGIN2_THROUGH]]
    out["data_through"] = used.max(axis=1).where(used.notna().any(axis=1), None)
    return out.drop(columns=MARGIN2_THROUGH)


def build_from_db(conn, elo_settings: EloSettings, elo_run: EloRun | None = None,
                  margin2: Margin2Settings | None = None) -> pd.DataFrame:
    games = load_games(conn)
    team_seasons = load_team_seasons(conn) if margin2 is not None else None
    return build_features(games, load_team_box(conn), load_arenas(conn), elo_settings, elo_run,
                          load_player_box(conn), load_injury_reports(conn), load_player_names(conn),
                          team_seasons, margin2)


@dataclass
class Tables:
    """The raw tables every model's inputs come from, read from the database once."""
    games: pd.DataFrame            # load_games: every game, finished and scheduled
    team_box: pd.DataFrame
    arenas: pd.DataFrame
    player_box: pd.DataFrame       # empty on a database with no player box scores yet
    injury_reports: pd.DataFrame
    player_names: dict[int, str]
    team_seasons: pd.DataFrame

    @property
    def has_player_box(self) -> bool:
        """margin2 needs player box scores from some season. A new season with none of its
        own yet is fine: its opening night is forecast from last season's rosters."""
        return not self.player_box.empty


def load_tables(conn) -> Tables:
    """Every raw table the feature builds read (about 2 seconds and 160 MB on the full database)."""
    return Tables(load_games(conn), load_team_box(conn), load_arenas(conn), load_player_box(conn),
                  load_injury_reports(conn), load_player_names(conn), load_team_seasons(conn))


def build_from_tables(tables: Tables, elo_settings: EloSettings, elo_run: EloRun | None = None,
                      margin2: Margin2Settings | None = None) -> pd.DataFrame:
    """build_from_db, from tables already loaded: the same table, with the same arguments."""
    return build_features(tables.games, tables.team_box, tables.arenas, elo_settings, elo_run,
                          tables.player_box, tables.injury_reports, tables.player_names,
                          tables.team_seasons if margin2 is not None else None, margin2)


def add_margin2_from_tables(features: pd.DataFrame, tables: Tables, settings: Margin2Settings) -> pd.DataFrame:
    """The plain table from build_from_tables(tables, ...) plus margin2's inputs, without
    loading or building anything twice. Equal to build_from_tables(tables, ..., margin2=settings)
    when margin2 is enabled and there are player box scores (this adds them regardless)."""
    return add_margin2_features(features, tables.games, tables.player_box, tables.injury_reports, tables.arenas,
                                tables.team_seasons, settings, tables.player_names)


# What inputs_fingerprint reads. Small tables and the current season's games in full; the
# big tables by counts, totals and their latest rows (MAX(rowid) moves with every insert).
# `nba update` swaps whole seasons in and logs each download in fetch_log, and injury
# reports only ever add a newer report or re-read one, so these see every real change.
_FINGERPRINT_QUERIES = (
    "SELECT COUNT(*), MAX(rowid), MAX(game_date), SUM(status = 'final'), MAX(season), TOTAL(home_pts), "
    "TOTAL(away_pts), TOTAL(overtime_periods) FROM games",
    "SELECT * FROM games WHERE season = (SELECT MAX(season) FROM games) ORDER BY game_id",
    "SELECT COUNT(*), MAX(rowid), MAX(game_id), TOTAL(pts) FROM team_box",
    "SELECT COUNT(*), MAX(rowid), MAX(game_id) FROM player_box",
    "SELECT COUNT(*), MAX(published_utc), TOTAL(player_id), TOTAL(team_id), TOTAL(LENGTH(status)) FROM injury_reports",
    "SELECT * FROM arenas ORDER BY team_id, first_season, city",
    "SELECT * FROM team_seasons ORDER BY season, team_id",
    "SELECT * FROM fetch_log ORDER BY kind, season, season_type",
)


def inputs_fingerprint(conn) -> str:
    """A cheap digest of everything the feature builds read (well under a second on the full
    database). It changes when games, box scores, injury reports, arenas or team seasons
    change, or anything new is downloaded, and NOT when only the prediction log or the meta
    table is written (each `nba today`, `nba update` lock, or `nba backtest`), so a cache keyed
    on it keeps its models across those writes."""
    digest = hashlib.sha256()
    for query in _FINGERPRINT_QUERIES:
        for row in conn.execute(query):
            digest.update(repr(row).encode())
        digest.update(b"|")
    return digest.hexdigest()
