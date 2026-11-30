"""Schedule and stakes: altitude, tired legs, playoff games, and whether a game still matters.

Everything here comes from the schedule, which is public in advance, and from results of
earlier dates. Each input is signed so that a positive value favors the home team.

    alt_home    1 for a game in Denver or Salt Lake City, where the thin air tires visitors
                (not at a neutral site)
    alt_road    1 when Denver or Utah is the visitor (not at a neutral site): their rating
                includes a thin-air edge they don't have on the road
    fat_ot4     overtime periods played in the previous 4 days, away minus home
    fat_g8      games played in the previous 8 days, away minus home. Example: the visitors
                played 4 games in the last 8 days and the home team 2: fat_g8 = +2. A game
                still unplayed after later results came in was postponed and doesn't count.
    po_home     1 for a playoff game in the home team's arena: the playoffs' own home edge
    po_adj      the strength gap adj_diff again, on playoff games only, so it can count
                differently in the playoffs

Stakes, only in the last 30 days of a regular season. Before each date, the rest of the
regular season (that date's games included) is played out 2,000 times from the standings
so far. Each team plays at its point differential per game, shrunk as if it had also played
5 games at 0, with a home edge of 2.5 points and 12 points of noise per game. For each team
that gives

    P(in)     the chance it finishes in the playoff or play-in places: the top 8 of its
              conference through 2019-20, the top 10 since
    stakes    how much tonight moves its final place: half the total difference between
              its place distribution when it wins tonight and when it loses. 0 means
              tonight can't change anything, 1 means tonight decides it.

and three inputs:

    mc_rest     effectively in and locked into its place (P(in) >= 0.98, stakes <= 0.02),
                so likely to rest its stars: away minus home
    mc_elim     effectively out (P(in) <= 0.02): away minus home
    mc_dstakes  home stakes minus away stakes

Example: on the last night of the season, the visitors have the 2 seed locked up, and the
home team makes the play-in if it wins and misses it if it loses: mc_rest = +1 and
mc_dstakes = +1.

The season's end is the last regular-season date in the games table (the published
schedule), so the 66-game 2011-12 and 72-game 2020-21 seasons need nothing special.
2019-20 has no stakes before its suspension: its schedule then ran to 2020-04-15, and the
table holds only the bubble schedule drawn up later.

One random stream (seed 2024) runs through every season in order, so a season's numbers
depend on the schedules of all earlier seasons (never on their results): always simulate
from the first season. Stakes are made for the next game day; for a game further ahead,
the unplayed games before its date are neither in the standings nor played out.
"""

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from nbaforecast.features.rest_travel import _home_cities
from nbaforecast.seasons import EAST_TEAMS, SUSPENSIONS

SCHEDULE_COLUMNS = ["game_id", "mc_rest", "mc_elim", "mc_dstakes", "alt_home", "alt_road", "fat_ot4", "fat_g8",
                    "po_home", "po_adj", "sched_through"]
FIRST_TEN_PLACE_SEASON = 2020   # 2020-21 brought the play-in for places 7-10; before, the top 8 made the playoffs
TIE_BREAK = 1e-7                # a random nudge to each simulated win share, so equal records get an order


@dataclass(frozen=True)
class ScheduleSettings:
    # Altitude
    altitude_cities: tuple[str, ...] = ("Denver", "Salt Lake City")
    altitude_teams: tuple[int, ...] = (1610612743, 1610612762)   # Denver, Utah
    # Fatigue
    ot_window_days: int = 4          # overtime periods played in the previous 4 days
    games_window_days: int = 8       # games played in the previous 8 days
    # Stakes
    stakes_window_days: int = 30     # only this close to the end of the regular season
    stakes_sims: int = 2000
    stakes_home_edge: float = 2.5    # points
    stakes_noise: float = 12.0       # points: the spread of one game's margin
    stakes_shrink_games: float = 5.0  # point differential per game, as if the team had also played this many games at 0
    stakes_seed: int = 2024
    rest_min_pin: float = 0.98       # mc_rest: P(in) at least this ...
    rest_max_stakes: float = 0.02    # ... and stakes at most this
    elim_max_pin: float = 0.02       # mc_elim: P(in) at most this


def schedule_stakes_features(games: pd.DataFrame, arenas: pd.DataFrame, team_seasons: pd.DataFrame,
                             features: pd.DataFrame, settings: ScheduleSettings = ScheduleSettings()) -> pd.DataFrame:
    """One row per game in `games` (finished or scheduled), columns SCHEDULE_COLUMNS.

    `games` is the games table, arena_city and overtime_periods included. `team_seasons` gives
    each season's team abbreviations, for the conferences. `features` is the feature table;
    only its adj_diff is read. sched_through is the latest result date a row used (the
    standings behind its stakes, its overtime counts), or None.
    """
    s = settings
    games = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    not_neutral = (games["neutral_site"] == 0).to_numpy()
    playoff = (games["game_type"] == "playoffs").to_numpy()
    adj_diff = games["game_id"].map(features.set_index("game_id")["adj_diff"]).fillna(0.0).to_numpy(float)
    at_altitude = pd.Series(_game_cities(games, arenas)).isin(s.altitude_cities).to_numpy()
    stakes, fatigue = _stakes(games, team_seasons, s), _fatigue(games, s)
    return pd.DataFrame({
        "game_id": games["game_id"],
        "mc_rest": stakes["mc_rest"],
        "mc_elim": stakes["mc_elim"],
        "mc_dstakes": stakes["mc_dstakes"],
        "alt_home": (at_altitude & not_neutral).astype(float),
        "alt_road": (games["away_team_id"].isin(s.altitude_teams).to_numpy() & not_neutral).astype(float),
        "fat_ot4": fatigue["fat_ot4"],
        "fat_g8": fatigue["fat_g8"],
        "po_home": (playoff & not_neutral).astype(float),
        "po_adj": np.where(playoff, adj_diff, 0.0),
        "sched_through": [_latest(a, b) for a, b in zip(stakes["through"], fatigue["through"])],
    })


def _game_cities(games: pd.DataFrame, arenas: pd.DataFrame) -> list:
    """Where each game is played: its arena city if the arenas table knows it, else the home
    team's home city that season (the travel input's rule)."""
    known = set(arenas["city"])
    home_city = _home_cities(arenas)
    return [city if isinstance(city, str) and city in known else home_city(team, season)
            for city, team, season in zip(games["arena_city"], games["home_team_id"], games["season"])]


def _fatigue(games: pd.DataFrame, s: ScheduleSettings) -> pd.DataFrame:
    """fat_ot4 and fat_g8 per game, in `games` order, and the date of the latest finished game
    in the overtime counts.

    A team's own earlier games of the season count, from the window's first day through
    yesterday: finished games, and games after the latest result (the schedule ahead, for a
    forecast days away). A game still unplayed among later results was postponed, so it
    doesn't count. A game not played yet counts as 0 overtime periods.
    """
    keep_days = max(s.ot_window_days, s.games_window_days)
    final = games["status"] == "final"
    latest_result = games.loc[final, "game_date"].max() if final.any() else ""
    recent: dict[tuple, deque] = defaultdict(deque)   # (season, team) -> (day, overtime periods, date if final)
    rows = []
    for g in games.itertuples(index=False):
        today = date.fromisoformat(g.game_date).toordinal()
        overtime, played, finished = [], [], []
        for team in (g.home_team_id, g.away_team_id):
            past = recent[(g.season, team)]
            while past and past[0][0] < today - keep_days:
                past.popleft()
            in_ot_window = [(periods, on) for day, periods, on in past if today - s.ot_window_days <= day < today]
            overtime.append(float(sum(periods for periods, _ in in_ot_window)))
            played.append(sum(1 for day, _, _ in past if today - s.games_window_days <= day < today))
            finished += [on for _, on in in_ot_window if on]
        rows.append((overtime[1] - overtime[0], played[1] - played[0], max(finished, default=None)))
        if g.status != "final" and g.game_date <= latest_result:
            continue   # postponed: never played
        periods = 0.0 if pd.isna(g.overtime_periods) else float(g.overtime_periods)
        for team in (g.home_team_id, g.away_team_id):
            recent[(g.season, team)].append((today, periods, g.game_date if g.status == "final" else None))
    return pd.DataFrame(rows, columns=["fat_ot4", "fat_g8", "through"])


def _stakes(games: pd.DataFrame, team_seasons: pd.DataFrame, s: ScheduleSettings) -> pd.DataFrame:
    """mc_rest, mc_elim and mc_dstakes per game, in `games` order, and the latest result date
    in the standings behind them: 0 and None outside the stakes windows."""
    rng = np.random.default_rng(s.stakes_seed)   # one stream through every season, in order
    regular = games[games["game_type"] == "regular"]
    rows = []
    for season, season_games in regular.groupby("season", sort=True):
        rows += _Season(int(season), season_games, team_seasons, s).stakes(rng)
    numbers = ["pin_home", "stakes_home", "pin_away", "stakes_away"]
    found = pd.DataFrame(rows, columns=["row", *numbers, "through"]).astype(dict.fromkeys(numbers, float))
    found = found.set_index("row").reindex(games.index)

    def resting(side):   # effectively in, and tonight can't change its place
        return ((found[f"pin_{side}"] >= s.rest_min_pin) & (found[f"stakes_{side}"] <= s.rest_max_stakes)).astype(float)

    def eliminated(side):   # effectively out
        return (found[f"pin_{side}"] <= s.elim_max_pin).astype(float)

    return pd.DataFrame({"mc_rest": resting("away") - resting("home"),
                         "mc_elim": eliminated("away") - eliminated("home"),
                         "mc_dstakes": found["stakes_home"].fillna(0.0) - found["stakes_away"].fillna(0.0),
                         "through": found["through"]})


class _Season:
    """One regular season: its schedule, its conferences and the standings so far."""

    def __init__(self, season: int, games: pd.DataFrame, team_seasons: pd.DataFrame, s: ScheduleSettings):
        teams = sorted(set(team_seasons.loc[team_seasons["season"] == season, "team_id"])
                       | set(games["home_team_id"]) | set(games["away_team_id"]))
        number = {t: i for i, t in enumerate(teams)}
        east = _in_east(team_seasons, season, teams)
        self.conferences = (np.flatnonzero(east), np.flatnonzero(~east))
        self.places = 10 if season >= FIRST_TEN_PLACE_SEASON else 8
        self.season, self.s = season, s
        self.rows = games.index
        self.days = games["game_date"].to_numpy()
        self.home = games["home_team_id"].map(number).to_numpy()
        self.away = games["away_team_id"].map(number).to_numpy()
        self.edge = s.stakes_home_edge * (1 - games["neutral_site"].to_numpy(float))
        self.margin = (games["home_pts"] - games["away_pts"]).to_numpy(float)
        self.counted = (games["status"] == "final").to_numpy() & ~np.isnan(self.margin)
        self.wins, self.losses, self.points = np.zeros(len(teams)), np.zeros(len(teams)), np.zeros(len(teams))
        self.standings_date = None

    def stakes(self, rng: np.random.Generator) -> list[tuple]:
        """(row, home P(in), home stakes, away P(in), away stakes, standings date) for every
        game in the stakes window. Each date is played out before its results come in."""
        last_day, suspended = date.fromisoformat(self.days[-1]), SUSPENSIONS.get(self.season)
        rows = []
        for first, stop in _same_day_rows(self.days):
            day = date.fromisoformat(self.days[first])
            if (last_day - day).days <= self.s.stakes_window_days and not (suspended and day < suspended):
                home_won, place = self.play_out(first, rng)
                for j, i in enumerate(range(first, stop)):
                    rows.append((self.rows[i], *self.pin_and_stakes(place[:, self.home[i]], home_won[:, j]),
                                 *self.pin_and_stakes(place[:, self.away[i]], ~home_won[:, j]), self.standings_date))
            self.add_results(first, stop)
        return rows

    def play_out(self, first: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Play every game from row `first` on, s.stakes_sims times. Returns whether the home
        team won each game (sims x games) and each team's final place (sims x teams)."""
        s, home, away = self.s, self.home[first:], self.away[first:]
        played = self.wins + self.losses
        rating = self.points / (played + s.stakes_shrink_games)
        home_won = rng.random((s.stakes_sims, len(home))) < _normal_cdf(
            (rating[home] - rating[away] + self.edge[first:]) / s.stakes_noise)
        # hosts[g, t] = 1 when team t is at home in game g; visitors likewise
        hosts, visitors = np.zeros((len(home), len(rating))), np.zeros((len(home), len(rating)))
        hosts[np.arange(len(home)), home] = 1
        visitors[np.arange(len(home)), away] = 1
        won = home_won.astype(float)
        wins = self.wins + won @ hosts + (1 - won) @ visitors
        total = played + hosts.sum(0) + visitors.sum(0)
        share = wins / np.maximum(total, 1) + rng.random((s.stakes_sims, len(rating))) * TIE_BREAK
        return home_won, _final_places(share, self.conferences, self.places)

    def pin_and_stakes(self, place: np.ndarray, won: np.ndarray) -> tuple[float, float]:
        """A team's P(in) and stakes, from its simulated final places and whether it won tonight."""
        sims, places = self.s.stakes_sims, self.places
        chance = np.bincount(place, minlength=places + 2)[1:] / sims   # of each place: 1..places, then out
        n_won, n_lost = won.sum(), (~won).sum()
        if not (n_won and n_lost):
            return float(chance[:places].sum()), 0.0
        if_won = np.bincount(place[won], minlength=places + 2)[1:] / n_won
        if_lost = np.bincount(place[~won], minlength=places + 2)[1:] / n_lost
        return float(chance[:places].sum()), float(0.5 * np.abs(if_won - if_lost).sum())

    def add_results(self, first: int, stop: int) -> None:
        """Take in the results of rows first..stop - 1 (one date)."""
        for i in range(first, stop):
            if self.counted[i]:
                h, a, m = self.home[i], self.away[i], self.margin[i]
                self.wins[h] += m > 0
                self.losses[h] += m < 0
                self.points[h] += m
                self.wins[a] += m < 0
                self.losses[a] += m > 0
                self.points[a] -= m
                self.standings_date = self.days[i]


def _in_east(team_seasons: pd.DataFrame, season: int, teams: list) -> np.ndarray:
    """Which teams play in the East: by their abbreviation that season, or, for a team not
    listed yet (team_seasons fills in as teams play), by its latest earlier one."""
    listed = team_seasons[team_seasons["season"] <= season].sort_values("season", kind="stable")
    abbr = dict(zip(listed["team_id"], listed["team_abbr"]))
    return np.array([abbr.get(t) in EAST_TEAMS for t in teams], dtype=bool)


def _final_places(share: np.ndarray, conferences: tuple, places: int) -> np.ndarray:
    """Each team's final place in its conference in each simulation, best win share first.
    Every place after `places` counts as places + 1: out."""
    place = np.empty(share.shape, dtype=int)
    for members in conferences:
        rank = np.argsort(np.argsort(-share[:, members], axis=1), axis=1) + 1
        place[:, members] = np.minimum(rank, places + 1)
    return place


def _same_day_rows(days: np.ndarray):
    """(first, stop) row ranges of each date in a date-sorted array."""
    starts = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
    return zip(starts, np.r_[starts[1:], len(days)])


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf, otypes=[float])(x / math.sqrt(2.0)))


def _latest(*dates) -> str | None:
    known = [d for d in dates if isinstance(d, str)]
    return max(known) if known else None
