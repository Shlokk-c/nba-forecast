"""`nba update`: decides what to download, then cleans and stores it.

What a run does:
- Seasons never stored yet (for example the first run, 2004-05 onward) are filled in.
  Finished seasons are read from the local cache when it has them, so they're downloaded
  only once, ever.
- The season in progress is always re-downloaded. That's only 5 to 9 requests, because
  each request returns the whole season so far. It's simpler and safer than tracking
  individual days.
- A game still being played is in the logs with its score so far. It stays scheduled, with
  no score or box score, until the schedule says it's over and the log gives it a winner
  (transform.games_not_over).
- The automatic update (autorun.py) also turns on a guard (guard=True): a download that
  would lose final scores already stored, or drop a game the schedule calls final, raises
  SuspectData before anything of that season is stored. `nba update` runs without it.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd

from nbaforecast.data import store
from nbaforecast.data.fetch import Fetcher
from nbaforecast.data.transform import (
    ARENAS_CSV, GAME_TYPES, TEAM_BOX_COLUMNS, build_games, normalize_player_log, normalize_team_log,
    games_not_over, resolve_home_teams, team_seasons,
)
from nbaforecast.seasons import FIRST_CUP_SEASON, FIRST_PLAYIN_SEASON, current_season, season_label

RECENT_DAYS = 3   # the guard checks the schedule's finals from the last 3 days, as data_is_fresh does


class SuspectData(Exception):
    """A download that looks wrong, so it wasn't stored. Two cases:
    - a game the database holds as final isn't final in the new download (an empty or cut-off
      game log would otherwise wipe out stored results);
    - the schedule calls a recent game final, but the game log has no result for it (it would
      otherwise be dropped from the database)."""


@dataclass
class SeasonResult:
    season: int
    final_games: int
    scheduled_games: int
    player_rows: int
    downloads: int


@dataclass
class UpdateReport:
    seasons: list[SeasonResult] = field(default_factory=list)
    requests_made: int = 0


def requests_for_season(season: int, today: date) -> list[tuple[str, str]]:
    """The (kind, season type) pairs to fetch for one season."""
    types = ["Regular Season"]
    postseason_started = season < current_season(today) or today >= date(season + 1, 4, 1)
    if postseason_started:
        if season >= FIRST_PLAYIN_SEASON:
            types.append("PlayIn")
        types.append("Playoffs")
    if season >= FIRST_CUP_SEASON:
        types.append("IST")
    pairs = [(kind, t) for t in types for kind in ("team_log", "player_log")]
    pairs.append(("schedule", "Regular Season"))
    return pairs


def check_download(conn, season: int, games: pd.DataFrame, schedule: pd.DataFrame | None,
                   held: set[str], today: date) -> None:
    """The guard: raises SuspectData when the season just built (`games`) would lose a final
    score the database holds, or leaves out a recent game the schedule calls final."""
    yy = f"{season % 100:02d}"   # the season's digits in a game id, as replace_season deletes them
    stored = {row[0] for row in conn.execute(
        "SELECT game_id FROM games WHERE substr(game_id, 4, 2) = ? AND status = 'final'", (yy,))}
    finals = set(games.loc[games["status"] == "final", "game_id"])
    lost = sorted(stored - finals)
    if lost:
        raise SuspectData(f"{season_label(season)}: {len(lost)} game(s) stored as final have no final score in the "
                          f"new download (for example {lost[0]}), so it wasn't stored")
    dropped = sorted(schedule_finals(schedule, today) - finals - set(held))
    if dropped:
        raise SuspectData(f"{season_label(season)}: the schedule calls {len(dropped)} recent game(s) final, but the "
                          f"game log has no result for them (for example {dropped[0]}), so it wasn't stored")


def schedule_finals(schedule: pd.DataFrame | None, today: date) -> set[str]:
    """Game ids the schedule calls final (gameStatus 3) from the RECENT_DAYS days before
    `today`, both teams known, of a type the database stores."""
    needed = {"gameId", "gameDateEst", "gameStatus", "homeTeam_teamId", "awayTeam_teamId"}
    if schedule is None or schedule.empty or not needed <= set(schedule.columns):
        return set()
    ids = schedule["gameId"].astype(str).str.zfill(10)
    day = pd.to_datetime(schedule["gameDateEst"].astype(str).str[:10], errors="coerce")
    recent = (day >= pd.Timestamp(today - timedelta(days=RECENT_DAYS))) & (day < pd.Timestamp(today))
    final = pd.to_numeric(schedule["gameStatus"], errors="coerce") == 3
    teams = (pd.to_numeric(schedule["homeTeam_teamId"], errors="coerce") > 0) & \
        (pd.to_numeric(schedule["awayTeam_teamId"], errors="coerce") > 0)
    stored_type = ids.str[:3].isin(GAME_TYPES)
    return set(ids[recent & final & teams & stored_type])


def update_season(conn, fetcher: Fetcher, season: int, today: date, refresh: bool,
                  guard: bool = False) -> SeasonResult:
    label = season_label(season)
    team_frames, player_frames, cup_frames, schedule = [], [], [], None
    downloads = 0

    for kind, season_type in requests_for_season(season, today):
        df, from_cache = fetcher.get(kind, label, season_type, refresh=refresh)
        downloads += 0 if from_cache else 1
        store.log_fetch(conn, kind, season, season_type, len(df), from_cache)
        if kind == "schedule":
            schedule = df
        elif kind == "team_log":
            team_frames.append(df)
            if season_type == "IST":
                cup_frames.append(df)
        else:
            player_frames.append(df)

    raw_team_log = pd.concat(team_frames, ignore_index=True)
    team_log = resolve_home_teams(normalize_team_log(raw_team_log), schedule)
    players = normalize_player_log(pd.concat(player_frames, ignore_index=True))
    cup_ids = set(normalize_team_log(pd.concat(cup_frames, ignore_index=True))["game_id"]) if cup_frames else set()
    # Games not over yet: leave them exactly as they were before tip-off.
    held = games_not_over(schedule, raw_team_log, today)
    if held:
        team_log = team_log[~team_log["game_id"].isin(held)].reset_index(drop=True)
        players = players[~players["game_id"].isin(held)].reset_index(drop=True)
        cup_ids -= held
    games = build_games(team_log, schedule, cup_ids, held=held)
    if guard:
        check_download(conn, season, games, schedule, held, today)

    store.replace_season(conn, season, {
        "games": games,
        "team_box": team_log[TEAM_BOX_COLUMNS],
        "player_box": players,
        "team_seasons": team_seasons(team_log),
    })

    return SeasonResult(
        season=season,
        final_games=int((games["status"] == "final").sum()),
        scheduled_games=int((games["status"] == "scheduled").sum()),
        player_rows=len(players),
        downloads=downloads,
    )


def run_update(conn, fetcher: Fetcher, first_season: int, today: date | None = None,
               rebuild: bool = False,
               on_season: Callable[[int, int, int], None] | None = None,
               guard: bool = False) -> UpdateReport:
    """rebuild=True reprocesses every season (from the cache, so finished seasons aren't re-downloaded).
    guard=True checks each season before storing it (check_download) and raises SuspectData
    instead of storing a download that looks wrong; as with a failed download, the arenas and
    the download log were already written by then."""
    today = today or date.today()
    current = current_season(today)
    stored = store.seasons_stored(conn)
    todo = [s for s in range(first_season, current + 1) if rebuild or s == current or s not in stored]

    store.replace_table(conn, "arenas", pd.read_csv(ARENAS_CSV))
    report = UpdateReport()
    for i, season in enumerate(todo):
        if on_season:
            on_season(season, i, len(todo))
        report.seasons.append(update_season(conn, fetcher, season, today, refresh=(season == current), guard=guard))
    report.requests_made = fetcher.requests_made
    store.set_meta(conn, "last_update_date", today.isoformat())
    return report
