"""Quick team ratings for the ensemble stack (models/stack.py), built one date at a time.

The stack blends the margin model with ratings that look at a team differently:

    Pbox   how productive are the players a team has been using lately? Their Game Score
           per minute, weighted by the minutes each is expected to play, per 48 minutes.
    Ppm    the same players and minutes, rated by plus-minus per minute instead. Summed
           over the team's 240 minutes and divided by 5 (players on the floor), it is in
           points per game against an average opponent.
    F      a fast margin rating that forgets quickly (a memory of about 14 games), so it
           notices a team that has just got better or worse.
    gp     games each team has played this season; the stack trusts the season-long
           ratings less while these are few.

Expected minutes. After every game, a player's expected minutes move 35% of the way to
what he just played; a player who sits keeps 65% of his, and leaves the rotation below
half a minute. Example: a 34-minute starter who sits drops to 22.1, then 14.4; after 10
straight games out he is gone. A player who shows up for a new team moves there at once,
so a trade counts from his first game for his new team.

Player rates are pulled toward a prior worth a set number of minutes:

    Game Score per minute = (his Game Score + 200 x 0.8 x league rate) / (his minutes + 200)
    plus-minus per minute = (his plus-minus - 400 x 0.03) / (his minutes + 400)

Example: a player who is +150 in 1,500 minutes rates (150 - 12) / 1,900 = +0.073 per
minute; at 36 expected minutes he adds 36 x 0.073 / 5 = +0.52 points per game to Ppm. At
each new season every player's totals are halved, so last season still counts, but less.

Fast rating, in points. The forecast home margin is rating(home) - rating(away) + home
court, and after the game both ratings move 7% of the miss. Example: home +2, visitors -1
and home court 3 forecast home by 6. Home wins by 16, a miss of 10: home goes to +2.7,
the visitors to -1.7, and home court creeps up to 3.02. Between seasons each rating keeps
half of itself.

Every game on a date is forecast before any result from that date is learned;
comp_through records the latest result date used.
"""

import math
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

COMPONENT_COLUMNS = ["game_id", "gp_home", "gp_away", "pbox_home", "pbox_away", "ppm_home", "ppm_away",
                     "f_margin", "comp_through"]
GAME_MINUTES = 48.0
TEAM_MINUTES = 240.0   # five players on the floor for 48 minutes
ON_FLOOR = 5.0


@dataclass(frozen=True)
class EnsembleComponentSettings:
    # Expected minutes
    minutes_alpha: float = 0.35         # weight of a team's latest game in a player's expected minutes
    drop_minutes: float = 0.5           # a player expected to play less than this leaves the rotation
    # Player rates
    season_decay: float = 0.5           # share of a player's totals carried into each new season
    box_prior_minutes: float = 200.0    # a Game Score rate starts as this many minutes at the prior rate
    box_prior_fraction: float = 0.8     # the prior Game Score rate is this share of the league's so far
    pm_prior_minutes: float = 400.0     # a plus-minus rate starts as this many minutes at the prior rate
    pm_prior_per_minute: float = -0.03  # about -1.4 per 48 minutes: a newcomer is below average
    # Fast margin rating
    fast_k: float = 0.07                # share of each game's miss taken in (a memory of about 14 games)
    fast_regress: float = 0.5           # share of the rating kept between seasons
    fast_home_court: float = 3.0        # home court before any games, in points
    fast_home_k: float = 0.002          # share of each home game's miss that home court takes in


def game_score(box: pd.DataFrame) -> pd.Series:
    """John Hollinger's Game Score: a player's box-score line as one number (10 is an average night)."""
    return (box["pts"] + 0.4 * box["fgm"] - 0.7 * box["fga"] - 0.4 * (box["fta"] - box["ftm"])
            + 0.7 * box["oreb"] + 0.3 * box["dreb"] + box["stl"] + 0.7 * box["ast"] + 0.7 * box["blk"]
            - 0.4 * box["pf"] - box["tov"])


def ensemble_components(games: pd.DataFrame, player_box: pd.DataFrame,
                        settings: EnsembleComponentSettings = EnsembleComponentSettings()) -> pd.DataFrame:
    """One row per game (finished or scheduled) with COMPONENT_COLUMNS: games played this
    season, Pbox and Ppm (NaN while a team has no players on record), the fast rating's
    home margin, and comp_through, the latest result date used (None before any).

    `player_box` needs game_id, player_id, team_id, minutes, plus_minus and the box-score
    columns game_score() reads.
    """
    games = games.sort_values(["game_date", "game_id"])
    lines = _box_lines(player_box)
    rates, rotations, fast = _PlayerRates(settings), _Rotations(settings), _FastRating(settings)
    games_played: dict[int, int] = defaultdict(int)   # this season

    rows = []
    season = last_result_date = None
    for game_date, day in games.groupby("game_date", sort=True):
        day_season = int(day["season"].max())
        if season is None or day_season > season:
            if season is not None:
                rates.new_season()
                fast.new_season()
            games_played.clear()
            season = day_season
        day_games = list(day.itertuples(index=False))

        # 1. Forecast every game on this date from earlier results only.
        for g in day_games:
            home, away = int(g.home_team_id), int(g.away_team_id)
            pbox_home, ppm_home = rates.team_ratings(rotations.of(home))
            pbox_away, ppm_away = rates.team_ratings(rotations.of(away))
            rows.append((g.game_id, games_played[home], games_played[away], pbox_home, pbox_away,
                         ppm_home, ppm_away, fast.margin(home, away, g.neutral_site), last_result_date))

        # 2. Only now learn from this date's results.
        finished = [g for g in day_games if g.status == "final"]
        for g in finished:
            home, away = int(g.home_team_id), int(g.away_team_id)
            fast.learn(home, away, g.neutral_site, float(g.home_pts - g.away_pts))
            for team in (home, away):
                games_played[team] += 1
                team_lines = lines.get((g.game_id, team))
                if team_lines:
                    rotations.record_game(team, team_lines)
                    rates.record_game(team_lines)
        if finished:
            last_result_date = game_date

    out = pd.DataFrame(rows, columns=COMPONENT_COLUMNS)
    # The no-peeking rule, checked here too: no row may use a result from its own date or later.
    used = out["comp_through"]
    peeked = used.notna() & (used >= games["game_date"].to_numpy())
    if peeked.any():
        raise AssertionError(f"{int(peeked.sum())} ensemble component rows used results from their own date or later")
    return out


class _PlayerRates:
    """Every player's running totals (minutes, Game Score, plus-minus), and the league's."""

    def __init__(self, s: EnsembleComponentSettings):
        self.s = s
        self.minutes: dict[int, float] = defaultdict(float)
        self.game_score: dict[int, float] = defaultdict(float)
        self.plus_minus: dict[int, float] = defaultdict(float)
        self.pm_minutes: dict[int, float] = defaultdict(float)   # minutes with a plus-minus on record
        self.league_minutes = 0.0
        self.league_game_score = 0.0

    def new_season(self) -> None:
        for totals in (self.minutes, self.game_score, self.plus_minus, self.pm_minutes):
            for p in totals:
                totals[p] *= self.s.season_decay
        self.league_minutes *= self.s.season_decay
        self.league_game_score *= self.s.season_decay

    def record_game(self, lines: list[tuple]) -> None:
        """Add one team's box-score lines: (player, minutes, Game Score, plus-minus)."""
        for p, minutes, score, pm in lines:
            self.minutes[p] += minutes
            self.game_score[p] += score
            self.league_minutes += minutes
            self.league_game_score += score
            if not math.isnan(pm):
                self.plus_minus[p] += pm
                self.pm_minutes[p] += minutes

    def team_ratings(self, rotation: dict[int, float]) -> tuple[float, float]:
        """(Pbox, Ppm) of a team expected to play `rotation` (player -> minutes, rescaled to 240)."""
        if not rotation:
            return float("nan"), float("nan")
        s = self.s
        scale = TEAM_MINUTES / sum(rotation.values())
        box_prior = s.box_prior_fraction * (self.league_game_score / self.league_minutes)
        box = pm = 0.0
        for p, expected in rotation.items():
            minutes = expected * scale
            box += minutes * (self.game_score.get(p, 0.0) + box_prior * s.box_prior_minutes) / (
                self.minutes.get(p, 0.0) + s.box_prior_minutes)
            pm += minutes * (self.plus_minus.get(p, 0.0) + s.pm_prior_per_minute * s.pm_prior_minutes) / (
                self.pm_minutes.get(p, 0.0) + s.pm_prior_minutes)
        return GAME_MINUTES * box / TEAM_MINUTES, pm / ON_FLOOR


class _Rotations:
    """Each team's recent players and the minutes each is expected to play next game."""

    def __init__(self, s: EnsembleComponentSettings):
        self.s = s
        self.expected: dict[int, dict[int, float]] = defaultdict(dict)   # team -> player -> minutes
        self.team_of: dict[int, int] = {}

    def of(self, team: int) -> dict[int, float]:
        return self.expected.get(team, {})

    def record_game(self, team: int, lines: list[tuple]) -> None:
        played: dict[int, float] = defaultdict(float)
        for p, minutes, _, _ in lines:
            played[p] += minutes
        for p in played:
            old = self.team_of.get(p)
            if old is not None and old != team:
                self.expected[old].pop(p, None)   # he plays for this team now
            self.team_of[p] = team
        rotation = self.expected[team]
        keep = 1.0 - self.s.minutes_alpha
        for p in list(rotation):
            if p not in played:
                rotation[p] *= keep
                if rotation[p] < self.s.drop_minutes:
                    del rotation[p]
        for p, minutes in played.items():
            rotation[p] = keep * rotation[p] + self.s.minutes_alpha * minutes if p in rotation else minutes


class _FastRating:
    """A margin rating in points that forgets quickly."""

    def __init__(self, s: EnsembleComponentSettings):
        self.s = s
        self.rating: dict[int, float] = defaultdict(float)
        self.home_court = s.fast_home_court

    def margin(self, home: int, away: int, neutral) -> float:
        return self.rating[home] - self.rating[away] + (0.0 if neutral else self.home_court)

    def learn(self, home: int, away: int, neutral, margin: float) -> None:
        miss = margin - self.margin(home, away, neutral)
        self.rating[home] += self.s.fast_k * miss
        self.rating[away] -= self.s.fast_k * miss
        if not neutral:
            self.home_court += self.s.fast_home_k * miss

    def new_season(self) -> None:
        for team in self.rating:
            self.rating[team] *= self.s.fast_regress


def _box_lines(player_box: pd.DataFrame) -> dict[tuple, list[tuple]]:
    """(game_id, team_id) -> [(player, minutes, Game Score, plus-minus), ...] for everyone
    who got on the floor, in table order."""
    box = player_box[player_box["minutes"].fillna(0) > 0]
    lines: dict[tuple, list[tuple]] = defaultdict(list)
    for game, team, player, minutes, score, pm in zip(
            box["game_id"].to_numpy(), box["team_id"].to_numpy(), box["player_id"].to_numpy(),
            box["minutes"].to_numpy(float), game_score(box).to_numpy(float), box["plus_minus"].to_numpy(float)):
        lines[(game, int(team))].append((int(player), float(minutes), float(score), float(pm)))
    return lines
