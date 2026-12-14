"""Elo ratings: the baseline model.

Every team starts at 1500. After each game the winner takes points from the loser.
An upset moves more points than an expected win, and a blowout moves more than a
one-point game (with diminishing returns).

Worked example (home court 70 for illustration; 26.8 Elo points per point of spread, as fitted in config.yaml):
    Boston 1650 hosts Charlotte 1450.
    gap = 1650 - 1450 + 70 = 270
    P(Boston wins) = 1 / (1 + 10^(-270/400)) = 82.6%
    spread = 270 / 26.8 = Boston by 10.1

The no-peeking rule lives in run_elo(): games are replayed one date at a time, and
every game on a date is predicted BEFORE any result from that date is applied. Each
prediction records `data_through`, the last date whose results it actually used, so a
check can confirm it is always earlier than the game itself.
"""

from collections import deque
from dataclasses import dataclass

import pandas as pd

from nbaforecast.config import EloSettings

PREDICTION_COLUMNS = [
    "game_id", "season", "game_date", "tip_utc", "game_type", "cup_stage", "status",
    "home_team_id", "away_team_id", "neutral_site", "home_pts", "away_pts",
    "home_elo", "away_elo", "home_court", "home_prob", "home_margin",
    "proj_home", "proj_away", "data_through",
]

# The average combined score of recent games sets the projected score. 500 games is
# roughly the last five weeks of the season.
LEAGUE_TOTAL_WINDOW = 500


def win_probability(elo_gap: float) -> float:
    """Chance the team with the `elo_gap` advantage wins. A gap of 0 is 50%."""
    return 1.0 / (1.0 + 10.0 ** (-elo_gap / 400.0))


def mov_multiplier(margin: float, winner_gap: float) -> float:
    """How much more a win counts because of its margin.

    Between even teams, a 1-point win counts 0.4x, a 10-point win about 1x and a 20-point
    win about 1.6x. The bottom of the fraction grows when the favorite wins, so a strong
    team beating a weak one by 20 doesn't gain as much as an underdog doing it.
    """
    return (abs(margin) + 3.0) ** 0.8 / (7.5 + 0.006 * winner_gap)


@dataclass
class EloRun:
    predictions: pd.DataFrame        # one row per game: the forecast made before it
    ratings: dict[int, float]        # every team's rating after the last finished game
    last_result_date: str | None     # the last date whose results went into `ratings`
    home_court: float                # the home-court bonus after the last finished game


def run_elo(games: pd.DataFrame, settings: EloSettings) -> EloRun:
    """Replay every game in date order and return the forecast made before each one.

    `games` is the games table: finished games update the ratings, scheduled games are
    only predicted.
    """
    games = games.sort_values(["game_date", "game_id"])
    ratings: dict[int, float] = {}
    team_season: dict[int, int] = {}
    recent_totals: deque[int] = deque(maxlen=LEAGUE_TOTAL_WINDOW)
    last_result_date: str | None = None
    home_court_now = settings.home_court  # learns from results when home_court_learning > 0
    rows: list[tuple] = []

    def start_season(team: int, season: int) -> None:
        if team not in ratings:
            ratings[team] = settings.initial
        elif season > team_season[team]:
            ratings[team] += settings.season_regression * (settings.initial - ratings[team])
        team_season[team] = season

    for game_date, day in games.groupby("game_date", sort=True):
        day_games = list(day.itertuples(index=False))

        # 1. Predict every game on this date using only results from earlier dates.
        league_total = sum(recent_totals) / len(recent_totals) if recent_totals else None
        for g in day_games:
            start_season(g.home_team_id, g.season)
            start_season(g.away_team_id, g.season)
            home_elo, away_elo = ratings[g.home_team_id], ratings[g.away_team_id]
            home_court = 0.0 if g.neutral_site else home_court_now
            gap = home_elo - away_elo + home_court
            margin = gap / settings.points_per_elo
            proj_home = proj_away = None
            if league_total is not None:
                proj_home, proj_away = league_total / 2 + margin / 2, league_total / 2 - margin / 2
            rows.append((
                g.game_id, g.season, g.game_date, g.tip_utc, g.game_type, g.cup_stage, g.status,
                g.home_team_id, g.away_team_id, int(g.neutral_site), g.home_pts, g.away_pts,
                home_elo, away_elo, home_court, win_probability(gap), margin,
                proj_home, proj_away, last_result_date,
            ))

        # 2. Only now apply this date's results.
        finished = [g for g in day_games if g.status == "final"]
        for g in finished:
            home_court = 0.0 if g.neutral_site else home_court_now
            gap = ratings[g.home_team_id] - ratings[g.away_team_id] + home_court
            expected_home = win_probability(gap)
            home_won = g.home_pts > g.away_pts
            winner_gap = gap if home_won else -gap
            shift = settings.k * mov_multiplier(g.home_pts - g.away_pts, winner_gap) * (home_won - expected_home)
            ratings[g.home_team_id] += shift
            ratings[g.away_team_id] -= shift
            recent_totals.append(g.home_pts + g.away_pts)
            if not g.neutral_site:
                # Home court learns too: home teams winning more often than expected
                # raises it a little, winning less often lowers it.
                home_court_now += settings.home_court_learning * (home_won - expected_home)
        if finished:
            last_result_date = game_date

    predictions = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
    check_no_peeking(predictions)
    return EloRun(predictions, ratings, last_result_date, home_court_now)


class PeekingError(AssertionError):
    """A prediction used a result from its own game date or later."""


def check_no_peeking(predictions: pd.DataFrame) -> None:
    """Every prediction must use only results from before its game date."""
    used = predictions["data_through"]
    bad = predictions[used.notna() & (used >= predictions["game_date"])]
    if not bad.empty:
        first = bad.iloc[0]
        raise PeekingError(f"{len(bad)} predictions used results from their own date or later; "
                           f"first: game {first.game_id} on {first.game_date} used data through {first.data_through}")


def load_games(conn) -> pd.DataFrame:
    """Every stored game, in the shape run_elo() expects."""
    return pd.read_sql_query(
        """SELECT game_id, season, game_date, tip_utc, game_type, cup_stage, status, home_team_id,
                  away_team_id, home_pts, away_pts, neutral_site, arena_city, cup_group, overtime_periods
           FROM games ORDER BY game_date, game_id""", conn)
