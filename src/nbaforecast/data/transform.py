"""Turns raw stats.nba.com tables into the clean tables we store.

These are plain functions with no network or database access, so tests can feed them
small hand-made examples.

Example: the team log has two rows for every game, one per team:
    GAME_ID 0022400062  LAL  MATCHUP "LAL vs. MIN"  PTS 110   <- "vs." means LAL is home
    GAME_ID 0022400062  MIN  MATCHUP "MIN @ LAL"    PTS 103   <- "@" means MIN is away
build_games() joins them into one row: home LAL 110, away MIN 103.
"""

from datetime import date, timedelta
from functools import cache
from pathlib import Path

import pandas as pd

from nbaforecast.seasons import in_bubble

ARENAS_CSV = Path(__file__).with_name("arenas.csv")


@cache
def neutral_venue_cities() -> frozenset[str]:
    """Cities listed in arenas.csv with no team: international cities, Las Vegas, and so on."""
    arenas = pd.read_csv(ARENAS_CSV)
    return frozenset(arenas.loc[arenas["team_id"].isna(), "city"])

# The first three digits of a game ID say what kind of game it is.
GAME_TYPES = {"002": "regular", "004": "playoffs", "005": "playin", "006": "cup_final"}

TEAM_BOX_COLUMNS = [
    "game_id", "team_id", "team_abbr", "is_home", "minutes", "fgm", "fga", "fg3m", "fg3a",
    "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "pts", "plus_minus",
]
PLAYER_BOX_COLUMNS = [
    "game_id", "player_id", "player_name", "team_id", "minutes", "fgm", "fga", "fg3m",
    "fg3a", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "pts", "plus_minus",
]
GAME_COLUMNS = [
    "game_id", "season", "game_date", "tip_utc", "game_type", "status", "home_team_id",
    "away_team_id", "home_pts", "away_pts", "overtime_periods", "neutral_site", "arena_name",
    "arena_city", "cup_stage", "cup_group",
]


def _lowercase(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns=str.lower).rename(columns={"min": "minutes", "team_abbreviation": "team_abbr"})
    return out


def normalize_team_log(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, from any mix of season-type logs, with duplicates removed.

    Cup group games appear in both the regular-season log and the Cup ("IST") log, so the
    same (game, team) pair can show up twice; we keep one.
    """
    if raw.empty:  # what the logs return before a season's first game
        # is_home must stay boolean: build_games selects home rows with it.
        return pd.DataFrame(columns=TEAM_BOX_COLUMNS + ["season", "game_date", "team_name"]).astype({"is_home": bool})
    df = _lowercase(raw)
    df["game_id"] = df["game_id"].astype(str).str.zfill(10)
    df = df[df["game_id"].str[:3].isin(GAME_TYPES)]  # drop preseason and All-Star games
    df["season"] = df["season_id"].astype(str).str[1:].astype(int)
    df["is_home"] = df["matchup"].str.contains(" vs. ", regex=False)
    df["game_date"] = df["game_date"].astype(str).str[:10]
    # A game listed with 0 minutes was never played. Example: Celtics vs. Pacers on
    # April 16, 2013 was cancelled after the Boston Marathon bombing and never made up.
    df = df[df["minutes"].astype(float) > 0]
    df = df.drop_duplicates(subset=["game_id", "team_id"], keep="first")
    return df[TEAM_BOX_COLUMNS + ["season", "game_date", "team_name"]].reset_index(drop=True)


def resolve_home_teams(team_log: pd.DataFrame, schedule: pd.DataFrame | None) -> pd.DataFrame:
    """Fix home/away for neutral-site games, where the NBA lists both teams as away.

    Example: the 2024 Cup final in Las Vegas appears as "MIL @ OKC" and "OKC @ MIL", so
    neither row says "vs.". The schedule names the designated home team, so we use that.
    Games the schedule doesn't cover stay ambiguous, and the data checks flag them.
    """
    if schedule is None or schedule.empty or team_log.empty:
        return team_log
    by_game = team_log.groupby("game_id")["is_home"]
    ambiguous = (by_game.transform("count") == 2) & (by_game.transform("sum") != 1)
    if not ambiguous.any():
        return team_log
    home_of = dict(zip(schedule["gameId"].astype(str).str.zfill(10), schedule["homeTeam_teamId"]))
    out = team_log.copy()
    rows = out.index[ambiguous]
    out.loc[rows, "is_home"] = [home_of.get(g) == t for g, t in zip(out.loc[rows, "game_id"], out.loc[rows, "team_id"])]
    return out


def normalize_player_log(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(columns=PLAYER_BOX_COLUMNS)
    df = _lowercase(raw)
    df["game_id"] = df["game_id"].astype(str).str.zfill(10)
    df = df[df["game_id"].str[:3].isin(GAME_TYPES)]
    df = df.drop_duplicates(subset=["game_id", "player_id"], keep="first")
    return df[PLAYER_BOX_COLUMNS].reset_index(drop=True)


def team_seasons(team_log: pd.DataFrame) -> pd.DataFrame:
    """Which abbreviation and name each franchise used each season.

    Team IDs never change when a team moves or renames (Seattle and Oklahoma City share one
    ID), so the ID is how we follow a franchise through history.
    """
    cols = ["season", "team_id", "team_abbr", "team_name"]
    return team_log[cols].drop_duplicates(subset=["season", "team_id"], keep="last").reset_index(drop=True)


def _clean_city(city) -> str | None:
    """"Mexico City, Mexico" and "Mexico City" both appear; keep the part before the comma."""
    return city.split(",")[0].strip() if isinstance(city, str) and city.strip() else None


def _prepare_schedule(schedule: pd.DataFrame | None) -> pd.DataFrame:
    cols = ["game_id", "tip_utc", "arena_name", "arena_city", "is_neutral_flag", "subtype", "sublabel"]
    if schedule is None or schedule.empty:
        return pd.DataFrame(columns=cols)
    s = pd.DataFrame({
        "game_id": schedule["gameId"].astype(str).str.zfill(10),
        "tip_utc": schedule["gameDateTimeUTC"].astype(str),
        "arena_name": schedule["arenaName"],
        "arena_city": schedule["arenaCity"].map(_clean_city),
        "is_neutral_flag": schedule["isNeutral"].fillna(False).astype(bool),
        "subtype": schedule["gameSubtype"].fillna(""),
        "sublabel": schedule["gameSubLabel"].fillna(""),
    })
    return s.drop_duplicates(subset=["game_id"])


# Only games dated within this many days of an update are checked by games_not_over.
LIVE_WINDOW_DAYS = 2


def games_not_over(schedule: pd.DataFrame | None, team_log: pd.DataFrame | None, today: date,
                   window_days: int = LIVE_WINDOW_DAYS) -> set[str]:
    """Recent games that aren't over yet, by either of two signs:
    - the schedule says not started (status 1) or in progress (2);
    - the game log has a row for it with minutes played but no result (WL empty).

    The game logs list a game from tip-off on, with its score so far. Without this, an
    update during tonight's games would store them as final at that score (on Nov 30, 2026:
    Celtics 63, Mavericks 49, at halftime). The two signs come from downloads a few seconds
    apart, so a game that ends in between is still caught by the earlier one. `team_log` is
    the raw log, before normalize_team_log drops WL.

    Only games dated within `window_days` of `today` count: a game can still be on after
    midnight Eastern, and a sign that never updates can't hold a finished game back for
    longer than that.
    """
    cutoff = pd.Timestamp(today - timedelta(days=window_days))
    not_over = set()
    if schedule is not None and not schedule.empty and {"gameId", "gameDateEst", "gameStatus"} <= set(schedule.columns):
        recent = pd.to_datetime(schedule["gameDateEst"].astype(str).str[:10], errors="coerce") >= cutoff
        on = pd.to_numeric(schedule["gameStatus"], errors="coerce").isin([1, 2])
        not_over |= set(schedule.loc[recent & on, "gameId"].astype(str).str.zfill(10))
    if team_log is not None and not team_log.empty and {"GAME_ID", "GAME_DATE", "WL", "MIN"} <= set(team_log.columns):
        recent = pd.to_datetime(team_log["GAME_DATE"].astype(str).str[:10], errors="coerce") >= cutoff
        wl = team_log["WL"]
        no_result = (wl.isna() | (wl.astype(str).str.strip() == "")) & (pd.to_numeric(team_log["MIN"], errors="coerce") > 0)
        not_over |= set(team_log.loc[recent & no_result, "GAME_ID"].astype(str).str.zfill(10))
    return not_over


def build_games(team_log: pd.DataFrame, schedule: pd.DataFrame | None, cup_game_ids: set[str],
                neutral_cities: frozenset[str] | None = None, held: frozenset[str] | set[str] = frozenset()) -> pd.DataFrame:
    """One row per finished game, plus one per scheduled game that hasn't been played yet.

    `held` (from games_not_over, already removed from team_log) are stored as scheduled
    games even when the schedule already says they're over, so they never just disappear.
    """
    neutral_cities = neutral_venue_cities() if neutral_cities is None else neutral_cities
    sched = _prepare_schedule(schedule)

    # Keep only games with exactly one home row and one away row. Anything else is left
    # out here and reported by the data checks (as team rows with no matching game).
    shape = team_log.groupby("game_id")["is_home"].agg(["sum", "count"])
    clean_ids = shape.index[(shape["sum"] == 1) & (shape["count"] == 2)]
    clean = team_log[team_log["game_id"].isin(clean_ids)]
    home = clean[clean["is_home"]].set_index("game_id")
    away = clean[~clean["is_home"]].set_index("game_id")

    finals = pd.DataFrame({
        "game_id": home.index,
        "season": home["season"].values,
        "game_date": home["game_date"].values,
        "home_team_id": home["team_id"].values,
        "away_team_id": away.loc[home.index, "team_id"].values,
        "home_pts": home["pts"].values,
        "away_pts": away.loc[home.index, "pts"].values,
        "minutes": home["minutes"].values,
        "status": "final",
    })
    finals["overtime_periods"] = ((finals["minutes"].astype(float) - 240) / 25).round().clip(lower=0).astype(int)
    finals = finals.drop(columns="minutes")

    upcoming = _scheduled_games(schedule, set(finals["game_id"]), held)
    games = pd.concat([finals, upcoming], ignore_index=True) if not upcoming.empty else finals
    games = games.merge(sched, on="game_id", how="left")

    games["game_type"] = games["game_id"].str[:3].map(GAME_TYPES)
    games["neutral_site"] = _neutral_sites(games, neutral_cities)
    games["cup_stage"], games["cup_group"] = _cup_fields(games, cup_game_ids)
    return games[GAME_COLUMNS].sort_values(["game_date", "game_id"]).reset_index(drop=True)


def _scheduled_games(schedule: pd.DataFrame | None, finished_ids: set[str], held=frozenset()) -> pd.DataFrame:
    """Games on the schedule that haven't finished, plus `held` ones whatever their status.
    Knockout slots with no teams yet are skipped."""
    if schedule is None or schedule.empty:
        return pd.DataFrame()
    s = schedule.copy()
    s["game_id"] = s["gameId"].astype(str).str.zfill(10)
    s = s[s["game_id"].str[:3].isin(GAME_TYPES) & ~s["game_id"].isin(finished_ids)]
    s = s[((s["gameStatus"] != 3) | s["game_id"].isin(held)) & (s["homeTeam_teamId"] > 0) & (s["awayTeam_teamId"] > 0)]
    if s.empty:
        return pd.DataFrame()
    start_year = s["game_id"].str[3:5].astype(int) + 2000  # "00224..." -> 2024
    return pd.DataFrame({
        "game_id": s["game_id"],
        "season": start_year,
        "game_date": s["gameDateEst"].astype(str).str[:10],
        "home_team_id": s["homeTeam_teamId"].astype(int),
        "away_team_id": s["awayTeam_teamId"].astype(int),
        "home_pts": None,
        "away_pts": None,
        "overtime_periods": None,
        "status": "scheduled",
    })


def _neutral_sites(games: pd.DataFrame, neutral_cities: frozenset[str]) -> pd.Series:
    """A game is neutral-site if any of these is true:
    - the schedule says so (recent international games),
    - it was in the 2020 Orlando bubble,
    - it was played away from the home team's usual city AND in a listed neutral venue
      city (Mexico City, Paris, London, Las Vegas for the Cup, and so on; see arenas.csv).

    The second condition matters: the Spurs play a few home games a year in Austin, and the
    Hornets played some in Baton Rouge after Hurricane Katrina. Those are still home games
    for a home crowd, so they are not neutral. Any venue city not in arenas.csv triggers a
    data-check warning, so a new case gets looked at instead of guessed.
    Matching on city rather than arena name means an arena renamed mid-season (Staples
    Center became Crypto.com Arena in December 2021) isn't mistaken for a neutral site.
    """
    flag = games["is_neutral_flag"].fillna(False).astype(bool)
    bubble = games["game_date"].map(lambda d: in_bubble(date.fromisoformat(d))).astype(bool)

    usual_city = (
        games.dropna(subset=["arena_city"])
        .groupby(["season", "home_team_id"])["arena_city"]
        .agg(lambda cities: cities.mode().iloc[0])
        .rename("usual_city")
    )
    with_usual = games.join(usual_city, on=["season", "home_team_id"])
    away_from_home = (with_usual["arena_city"].notna() & (with_usual["arena_city"] != with_usual["usual_city"])
                      & with_usual["arena_city"].isin(neutral_cities)).astype(bool)
    return (flag | bubble | away_from_home).astype(int)


def _cup_fields(games: pd.DataFrame, cup_game_ids: set[str]) -> tuple[pd.Series, pd.Series]:
    stage = pd.Series(None, index=games.index, dtype=object)
    group = pd.Series(None, index=games.index, dtype=object)
    is_cup = games["game_id"].isin(cup_game_ids) | games["subtype"].fillna("").str.startswith("in-season")
    stage[is_cup & (games["subtype"] == "in-season")] = "group"
    stage[is_cup & (games["subtype"] == "in-season-knockout")] = "knockout"
    stage[is_cup & stage.isna()] = "cup"  # a Cup game whose stage the schedule didn't record
    stage[games["game_type"] == "cup_final"] = "final"
    group[stage == "group"] = games.loc[stage == "group", "sublabel"]
    return stage, group
