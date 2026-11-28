"""Rest and travel for each team going into each game.

These come from the schedule alone (dates and cities), which is public before tip-off,
so they never involve results.

    rest days   days since the team's last game, capped at 4. A back-to-back is 1.
                The first game of a season counts as fully rested.
    travel      miles from the city of the team's last game to this one.
                Example: Miami -> Portland is about 2,700 miles.
    time zones  hours of clock change since the last game. Miami -> Portland is 3.

Game inputs are home minus away, or away minus home where more is worse for the away
team, so a positive number always favors the home team:
    b2b_home, b2b_away   1 if that team played yesterday
    rest_diff            home rest days - away rest days
    travel_diff          (away miles - home miles) / 1000
    tz_diff              away time-zone change - home time-zone change
"""

import math
from datetime import date, datetime
from functools import cache
from zoneinfo import ZoneInfo

import pandas as pd

MAX_REST = 4
REST_COLUMNS = ["game_id", "b2b_home", "b2b_away", "rest_diff", "travel_diff", "tz_diff"]


def miles_between(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance (the haversine formula). Earth radius 3,959 miles."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 3959 * math.asin(math.sqrt(a))


@cache
def _utc_offset_hours(tz: str, day: str) -> float:
    moment = datetime.fromisoformat(day + "T19:00:00").replace(tzinfo=ZoneInfo(tz))
    return moment.utcoffset().total_seconds() / 3600


def rest_travel_features(games: pd.DataFrame, arenas: pd.DataFrame) -> pd.DataFrame:
    """One row per game (finished or scheduled)."""
    cities = {r.city: (r.latitude, r.longitude, r.timezone) for r in arenas.itertuples(index=False)}
    home_city = _home_cities(arenas)
    games = games.sort_values(["game_date", "game_id"])

    last: dict[int, tuple[int, date, str]] = {}  # team -> (season, date, city) of its last game
    rows = []
    for g in games.itertuples(index=False):
        city = g.arena_city if isinstance(g.arena_city, str) and g.arena_city in cities \
            else home_city(g.home_team_id, g.season)
        today = date.fromisoformat(g.game_date)
        rest, miles, tz_change = {}, {}, {}
        for team in (g.home_team_id, g.away_team_id):
            prev = last.get(team)
            if prev is None or prev[0] != g.season or prev[2] not in cities or city not in cities:
                rest[team], miles[team], tz_change[team] = MAX_REST, 0.0, 0.0
            else:
                rest[team] = min((today - prev[1]).days, MAX_REST)
                (lat1, lon1, tz1), (lat2, lon2, tz2) = cities[prev[2]], cities[city]
                miles[team] = miles_between(lat1, lon1, lat2, lon2)
                tz_change[team] = abs(_utc_offset_hours(tz2, g.game_date) - _utc_offset_hours(tz1, g.game_date))
            last[team] = (g.season, today, city)
        h, a = g.home_team_id, g.away_team_id
        rows.append((g.game_id, int(rest[h] == 1), int(rest[a] == 1), rest[h] - rest[a],
                     (miles[a] - miles[h]) / 1000, tz_change[a] - tz_change[h]))
    return pd.DataFrame(rows, columns=REST_COLUMNS)


def _home_cities(arenas: pd.DataFrame):
    """A team's main home city in a season (the first listed row, e.g. San Antonio, not Austin)."""
    teams = arenas.dropna(subset=["team_id"])

    def lookup(team_id: int, season: int) -> str | None:
        match = teams[(teams["team_id"] == team_id) & (teams["first_season"] <= season) & (teams["last_season"] >= season)]
        return match["city"].iloc[0] if not match.empty else None

    return cache(lookup)
