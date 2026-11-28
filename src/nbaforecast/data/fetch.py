"""Polite downloading from stats.nba.com with a local cache.

Three rules keep us friendly to the NBA's servers:
1. Wait at least `delay_seconds` between requests.
2. On an error, wait longer each time (5s, 10s, 20s, 40s) before retrying.
3. Save every response to disk. A saved response is reused instead of downloaded again,
   unless the caller asks for a refresh (only done for the season in progress).

One request returns a whole season (every team's or every player's box score), so all of
history is only about 150 requests.
"""

import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

# The kinds of data we download, and which stats.nba.com feed each comes from.
KINDS = ("team_log", "player_log", "schedule")

# Season types as stats.nba.com names them. "IST" is the NBA Cup.
SEASON_TYPES = ("Regular Season", "Playoffs", "PlayIn", "IST")

# The schedule feed has 200+ columns; we keep only the ones we use.
SCHEDULE_COLUMNS = [
    "gameId", "gameDateEst", "gameDateTimeUTC", "gameStatus", "gameLabel", "gameSubLabel",
    "gameSubtype", "arenaName", "arenaCity", "arenaState", "isNeutral",
    "homeTeam_teamId", "awayTeam_teamId", "homeTeam_score", "awayTeam_score",
]


class FetchError(RuntimeError):
    """stats.nba.com did not answer after every retry."""


def _call_nba_api(kind: str, season_label: str, season_type: str, timeout: float) -> pd.DataFrame:
    """The only function that actually talks to stats.nba.com."""
    from nba_api.stats.endpoints import leaguegamelog, scheduleleaguev2

    if kind == "schedule":
        df = scheduleleaguev2.ScheduleLeagueV2(season=season_label, timeout=timeout).get_data_frames()[0]
        return df[[c for c in SCHEDULE_COLUMNS if c in df.columns]]
    player_or_team = "T" if kind == "team_log" else "P"
    endpoint = leaguegamelog.LeagueGameLog(
        season=season_label,
        player_or_team_abbreviation=player_or_team,
        season_type_all_star=season_type,
        timeout=timeout,
    )
    return endpoint.get_data_frames()[0]


class Fetcher:
    def __init__(
        self,
        cache_dir: Path,
        delay_seconds: float = 1.5,
        timeout_seconds: float = 45,
        max_retries: int = 4,
        caller: Callable[[str, str, str, float], pd.DataFrame] = _call_nba_api,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.cache_dir = Path(cache_dir)
        self.delay_seconds = delay_seconds
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._caller = caller  # swapped for a fake in tests, so tests never hit the network
        self._sleep = sleep
        self._clock = clock
        self._last_request_at: float | None = None
        self.requests_made = 0

    def cache_path(self, kind: str, season_label: str, season_type: str) -> Path:
        slug = season_type.lower().replace(" ", "_")
        name = f"{season_label}.json" if kind == "schedule" else f"{season_label}_{slug}.json"
        return self.cache_dir / kind / name

    def get(self, kind: str, season_label: str, season_type: str = "Regular Season",
            refresh: bool = False) -> tuple[pd.DataFrame, bool]:
        """Returns (data, came_from_cache)."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        path = self.cache_path(kind, season_label, season_type)
        if path.exists() and not refresh:
            # dtype=False keeps IDs like "0022400062" as text instead of turning them into numbers
            return pd.read_json(path, orient="split", dtype=False), True

        df = self._download_with_retries(kind, season_label, season_type)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_json(path, orient="split", index=False)
        return df, False

    def _download_with_retries(self, kind: str, season_label: str, season_type: str) -> pd.DataFrame:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                self._sleep(5 * 2 ** (attempt - 1))  # 5s, 10s, 20s, 40s
            self._wait_for_turn()
            try:
                self.requests_made += 1
                return self._caller(kind, season_label, season_type, self.timeout_seconds)
            except Exception as error:  # timeouts, connection resets, bad JSON
                last_error = error
        raise FetchError(
            f"stats.nba.com didn't answer for {kind} {season_label} {season_type} after "
            f"{self.max_retries + 1} tries ({type(last_error).__name__}). Saved data is safe; "
            "try again later."
        ) from last_error

    def _wait_for_turn(self) -> None:
        now = self._clock()
        if self._last_request_at is not None:
            wait = self.delay_seconds - (now - self._last_request_at)
            if wait > 0:
                self._sleep(wait)
        self._last_request_at = self._clock()
