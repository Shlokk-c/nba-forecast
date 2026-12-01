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
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from nbaforecast.data import store
from nbaforecast.data.fetch import Fetcher
from nbaforecast.data.transform import (
    ARENAS_CSV, TEAM_BOX_COLUMNS, build_games, normalize_player_log, normalize_team_log,
    games_not_over, resolve_home_teams, team_seasons,
)
from nbaforecast.seasons import FIRST_CUP_SEASON, FIRST_PLAYIN_SEASON, current_season, season_label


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


def update_season(conn, fetcher: Fetcher, season: int, today: date, refresh: bool) -> SeasonResult:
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
               on_season: Callable[[int, int, int], None] | None = None) -> UpdateReport:
    """rebuild=True reprocesses every season (from the cache, so finished seasons aren't re-downloaded)."""
    today = today or date.today()
    current = current_season(today)
    stored = store.seasons_stored(conn)
    todo = [s for s in range(first_season, current + 1) if rebuild or s == current or s not in stored]

    store.replace_table(conn, "arenas", pd.read_csv(ARENAS_CSV))
    report = UpdateReport()
    for i, season in enumerate(todo):
        if on_season:
            on_season(season, i, len(todo))
        report.seasons.append(update_season(conn, fetcher, season, today, refresh=(season == current)))
    report.requests_made = fetcher.requests_made
    store.set_meta(conn, "last_update_date", today.isoformat())
    return report
