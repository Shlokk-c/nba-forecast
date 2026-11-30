"""How strong is each team tonight, judged by the players expected to suit up?

Team strength built bottom-up: every player has a rating, and a team's strength for a
game adds up the ratings of its expected lineup, weighted by expected minutes:

    team rating = sum over the expected lineup of rating x expected minutes / 48

Example: a star rated +6 who is expected to play 36 minutes adds 6 x 36 / 48 = 4.5 points.

Built one date at a time: each game day, first forecast that day's games from the current
ratings and lineups (pre-game information only), then learn from that day's results.

Player ratings. Every finished game is one equation,

    home margin = home court + sum over home players of (minutes / 48) x rating
                             - sum over away players of (minutes / 48) x rating

solved by ridge regression, so a rating is in points per 48 minutes on the floor. Old
games fade (one two years old counts half), and every rating is pulled toward -1, where
a player with no games starts.

Expected lineup. Each player on a team's roster is expected to play

    P(plays | games missed in a row, minutes bucket) x his recent minutes,

rescaled so the team adds up to 240 minutes. P(plays) is counted from earlier seasons.
When an injury report published at least 30 minutes before tip-off exists (2019 on),
players listed Out or Doubtful get 0 minutes, and a player who has been sitting after
being listed, and is no longer listed, is expected back. A listing counts for a game only
if its report was out by that game's deadline, so a later game the same night, read on a
later report, can't reach an earlier tip-off. A traded player joins his new
team's roster the first time he plays for it, so when a team trades for a star, its
rating jumps after his first game with them instead of creeping up over weeks of results.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

PLAYER_RATING_COLUMNS = ["game_id", "pr_home", "pr_away", "pr_diff", "pr_through"]
GAME_MINUTES = 48.0
TEAM_MINUTES = 240.0   # five players on the floor for 48 minutes
NEVER = -10**9         # the day of something that hasn't happened


@dataclass(frozen=True)
class PlayerRatingSettings:
    # Player ratings
    half_life_days: float = 730.0   # a game this many days old counts half
    ridge: float = 16.0             # pull of each rating toward `prior`, in 48-minute games of evidence
    prior: float = -1.0             # rating of a player with no games, in points per 48 minutes
    home_ridge: float = 0.5         # pull of home court toward `home_prior` (weak: every game informs it)
    home_prior: float = 3.0         # home court before any games, in points
    active_days: int = 1100         # players unseen for longer keep their last rating
    # Expected lineup
    minutes_rate: float = 0.2       # weight of the latest game in a player's recent minutes
    drop_after_missed: int = 40     # missing more games in a row than this takes a player off the roster
    star_minutes: float = 20.0      # players with at least these recent minutes use the second row below
    # P(plays) by games missed in a row (0, 1, ..., 8 or more) before any counts: first row
    # for players under `star_minutes`, second for the rest. Counts from earlier seasons take over.
    play_prob_prior: tuple[tuple[float, ...], ...] = (
        (0.93, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.15),
        (0.97, 0.65, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.20),
    )
    play_prob_prior_games: float = 20.0   # the table above counts as this many games in each cell
    # Injury report
    use_reports: bool = True            # read the injury report when there is one
    out_statuses: tuple[str, ...] = ("Out", "Doubtful")   # listed like this: 0 minutes
    report_lead_minutes: float = 30.0   # only reports published at least this long before tip-off count
    returning_rule: bool = True         # sitting, listed before, no longer listed: expected back


def player_rating_features(games: pd.DataFrame, player_box: pd.DataFrame, injury_reports: pd.DataFrame | None,
                           settings: PlayerRatingSettings = PlayerRatingSettings()) -> pd.DataFrame:
    """One row per game (finished or scheduled): pr_home and pr_away, each team's
    expected-lineup rating in points (NaN while a team has no players on record); pr_diff,
    home minus away; and pr_through, the latest result date the ratings used (None before any).

    `player_box` needs game_id, player_id, team_id and minutes. `injury_reports` has
    published_utc, game_date, team_id, player_id and status; None means no reports.
    """
    games = games.sort_values(["game_date", "game_id"])
    box = player_box[["game_id", "player_id", "team_id", "minutes"]]
    on_floor = box[box["game_id"].isin(set(games["game_id"])) & (box["minutes"] > 0)]
    player_ids = np.sort(on_floor["player_id"].unique())
    number = {int(p): i for i, p in enumerate(player_ids)}   # players are numbered in id order
    lineups = _lineups_played(on_floor, number)
    reports = _reports_by_date(injury_reports, settings.out_statuses) if settings.use_reports else {}
    lead = timedelta(minutes=settings.report_lead_minutes)
    ratings, rosters = _Ratings(len(player_ids), settings), _Rosters(settings)

    rows = []
    season = last_result_date = None
    for game_date, day in games.groupby("game_date", sort=True):
        today = date.fromisoformat(game_date).toordinal()
        day_season = int(day["season"].max())
        if season is None or day_season > season:
            rosters.start_season(first=season is None)
            season = day_season
        ratings.move_to(today)

        # 1. Forecast every game on this date from what is known before tip-off.
        day_reports = reports.get(game_date)
        for g in day.itertuples(index=False):
            deadline = _utc(g.tip_utc) - lead if day_reports and isinstance(g.tip_utc, str) else None
            published, report = _report_before(day_reports, deadline)
            values, listed = [], set()
            for team in (int(g.home_team_id), int(g.away_team_id)):
                # A listed player who never gets on the floor has no number, and no roster spot to lose.
                out = set() if report is None else {number[p] for p in report.get(team, ()) if p in number}
                values.append(ratings.lineup_value(*rosters.expected_minutes(team, out, report is not None, deadline)))
                listed |= out
            rows.append((g.game_id, *values, last_result_date))
            rosters.note_listed(listed, published)
        rosters.end_of_day(today)

        # 2. Only now learn from this date's results.
        finished = day[day["status"] == "final"]
        for g in finished.itertuples(index=False):
            teams = lineups.get(g.game_id, {})
            home, away = int(g.home_team_id), int(g.away_team_id)
            if home in teams and away in teams:
                ratings.learn(teams[home], teams[away], 0.0 if g.neutral_site else 1.0,
                              float(g.home_pts - g.away_pts), today)
            for team in (home, away):
                if team in teams:
                    rosters.record_game(team, *teams[team], today)
        if len(finished):
            last_result_date = game_date

    out = pd.DataFrame(rows, columns=["game_id", "pr_home", "pr_away", "pr_through"])
    out["pr_diff"] = out["pr_home"] - out["pr_away"]
    return out[PLAYER_RATING_COLUMNS]


class _Ratings:
    """The ridge regression, kept as running sums so each game day costs one solve.

    xtx and xty are the regression's sums of squares and cross-products. Fading is lazy:
    the true sums are the stored ones times `scale`, which shrinks a little every day.
    """

    def __init__(self, players: int, s: PlayerRatingSettings):
        self.home = players   # home court is the last coefficient
        self.xtx = np.zeros((players + 1, players + 1))
        self.xty = np.zeros(players + 1)
        self.scale = 1.0
        self.fade = 0.5 ** (1.0 / s.half_life_days)
        self.penalty = np.append(np.full(players, s.ridge), s.home_ridge)
        self.prior = np.append(np.full(players, s.prior), s.home_prior)
        self.rating = self.prior.copy()
        self.last_seen = np.full(players, NEVER)
        self.active_days = s.active_days
        self.day = None
        self.stale = False

    def move_to(self, today: int) -> None:
        """Fade old games to today, then re-solve if results came in since the last solve."""
        if self.day is not None and today > self.day:
            self.scale *= self.fade ** (today - self.day)
            if self.scale < 1e-6:   # fold the fading into the sums before it underflows
                self.xtx *= self.scale
                self.xty *= self.scale
                self.scale = 1.0
        self.day = today
        if self.stale:
            self._solve(today)
            self.stale = False

    def _solve(self, today: int) -> None:
        """Re-solve home court and every player seen recently; the others keep their ratings."""
        import scipy.linalg as sla   # here, so importing the settings (config.py) stays quick

        active = np.append(np.flatnonzero(self.last_seen >= today - self.active_days), self.home)
        fixed = self.rating.copy()
        fixed[active] = 0.0
        lhs = self.scale * self.xtx[np.ix_(active, active)]
        lhs[np.diag_indices_from(lhs)] += self.penalty[active]
        rhs = self.scale * (self.xty[active] - self.xtx[active] @ fixed) + self.penalty[active] * self.prior[active]
        self.rating[active] = sla.cho_solve(sla.cho_factor(lhs, check_finite=False), rhs, check_finite=False)

    def learn(self, home: tuple, away: tuple, home_court: float, margin: float, today: int) -> None:
        """Add one finished game. `home` and `away` are (player numbers, minutes)."""
        (home_players, home_minutes), (away_players, away_minutes) = home, away
        players = np.concatenate([home_players, away_players])
        x = np.concatenate([home_minutes / GAME_MINUTES, -away_minutes / GAME_MINUTES, [home_court]])
        cols = np.append(players, self.home)
        self.xtx[np.ix_(cols, cols)] += np.outer(x, x) / self.scale
        self.xty[cols] += x * margin / self.scale
        self.last_seen[players] = today
        self.stale = True

    def lineup_value(self, players: np.ndarray, minutes: np.ndarray) -> float:
        """Points per game: rating x expected minutes / 48, summed (NaN for an empty roster)."""
        if len(players) == 0:
            return float("nan")
        return float(minutes @ self.rating[players] / GAME_MINUTES)


class _Rosters:
    """Each team's players, their recent minutes, and how likely each one is to play."""

    def __init__(self, s: PlayerRatingSettings):
        self.s = s
        # team -> player -> [recent minutes, games missed in a row]
        self.members: dict[int, dict[int, list]] = defaultdict(dict)
        self.team_of: dict[int, int] = {}
        self.recent_minutes: dict[int, float] = {}   # kept when a player leaves a roster
        self.last_played: dict[int, int] = {}
        self.last_listed: dict[int, int] = {}     # last earlier day listed Out or Doubtful before a game
        self.listed_today: dict[int, datetime] = {}   # listed today: when the first report listing him came out
        self.prior_table = np.array(s.play_prob_prior)
        self.table = self.prior_table.copy()
        self.max_missed = self.prior_table.shape[1] - 1
        # [played, games] by (minutes bucket, missed in a row): earlier seasons, this season
        self.counts_before = np.zeros(self.prior_table.shape + (2,))
        self.counts_now = np.zeros_like(self.counts_before)

    def start_season(self, first: bool) -> None:
        """Everyone starts the season healthy, and P(plays) takes in last season's counts."""
        if not first:
            self.counts_before += self.counts_now
            self.counts_now[:] = 0
            weight = self.s.play_prob_prior_games
            self.table = (self.counts_before[:, :, 0] + weight * self.prior_table) / (self.counts_before[:, :, 1] + weight)
        for roster in self.members.values():
            for state in roster.values():
                state[1] = 0

    def _cell(self, minutes: float, missed: int) -> tuple[int, int]:
        return int(minutes >= self.s.star_minutes), min(missed, self.max_missed)

    def expected_minutes(self, team: int, listed: set, has_report: bool,
                         deadline: datetime | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(players, expected minutes adding up to 240) for the team's next game. `deadline`
        is the game's report deadline (tip-off minus the report lead)."""
        roster = self.members.get(team, {})
        if not roster:
            return np.zeros(0, int), np.zeros(0)
        players = np.fromiter(roster, int, len(roster))
        expected = np.empty(len(roster))
        for j, (p, (minutes, missed)) in enumerate(roster.items()):
            if has_report and p in listed:
                expected[j] = 0.0
                continue
            if has_report and self.s.returning_rule and missed >= 1 and self._listed_since_played(p, deadline):
                missed = 0   # sat after being listed, and no longer listed: expected back
            expected[j] = self.table[self._cell(minutes, missed)] * minutes
        total = expected.sum()
        if total > 0:
            expected *= TEAM_MINUTES / total
        return players, expected

    def _listed_since_played(self, p: int, deadline: datetime) -> bool:
        """Listed Out or Doubtful since his last game: on an earlier day, or today on a report
        published by this game's deadline. Another game tonight may have read a later report
        than this game can (it tips later), so that listing alone doesn't count."""
        if self.last_listed.get(p, NEVER) >= self.last_played[p]:
            return True
        published = self.listed_today.get(p)
        return published is not None and published <= deadline

    def note_listed(self, players: set, published: datetime | None) -> None:
        """Players listed Out or Doubtful for a game today, on a report published at `published`."""
        for p in players:
            if p not in self.listed_today or published < self.listed_today[p]:
                self.listed_today[p] = published

    def end_of_day(self, today: int) -> None:
        """Today's games are all forecast: today's listings become earlier days' for the next date."""
        for p in self.listed_today:
            self.last_listed[p] = today
        self.listed_today.clear()

    def record_game(self, team: int, players: np.ndarray, minutes: np.ndarray, today: int) -> None:
        """After a game: count who played, update recent minutes, and move newcomers in."""
        rate = self.s.minutes_rate
        played = {int(p): float(m) for p, m in zip(players, minutes)}
        roster = self.members[team]
        for p, state in list(roster.items()):
            cell = self._cell(*state)
            self.counts_now[cell + (1,)] += 1
            if p in played:
                self.counts_now[cell + (0,)] += 1
                state[0] = (1 - rate) * state[0] + rate * played[p]
                state[1] = 0
            else:
                state[1] += 1
                if state[1] > self.s.drop_after_missed:
                    del roster[p]
        for p, m in played.items():
            if p not in roster:
                old = self.team_of.get(p)
                if old is not None and old != team:
                    self.members[old].pop(p, None)
                prev = self.recent_minutes.get(p)
                roster[p] = [m if prev is None else (1 - rate) * prev + rate * m, 0]
            self.team_of[p] = team
            self.recent_minutes[p] = roster[p][0]
            self.last_played[p] = today


def _lineups_played(on_floor: pd.DataFrame, number: dict[int, int]) -> dict[str, dict[int, tuple]]:
    """game_id -> {team_id: (player numbers, minutes)}, players in id order."""
    if on_floor.empty:
        return {}
    rows = on_floor.sort_values(["game_id", "team_id", "player_id"])
    game_ids, team_ids = rows["game_id"].to_numpy(), rows["team_id"].to_numpy()
    players = rows["player_id"].map(number).to_numpy()
    minutes = rows["minutes"].to_numpy(float)
    starts = np.flatnonzero(np.r_[True, (game_ids[1:] != game_ids[:-1]) | (team_ids[1:] != team_ids[:-1])])
    out: dict[str, dict[int, tuple]] = defaultdict(dict)
    for start, end in zip(starts, np.r_[starts[1:], len(rows)]):
        out[game_ids[start]][int(team_ids[start])] = (players[start:end], minutes[start:end])
    return out


def _reports_by_date(injury_reports: pd.DataFrame | None, statuses: tuple[str, ...]) -> dict[str, list]:
    """game_date -> [(published time, {team_id: player ids listed}), ...] in publishing order.

    A report counts even when it lists nobody from a team.
    """
    if injury_reports is None or injury_reports.empty:
        return {}
    rows = injury_reports.dropna(subset=["game_date", "published_utc", "team_id"])
    rows = rows.sort_values(["game_date", "published_utc"], kind="stable")
    listed = (rows["status"].isin(statuses) & rows["player_id"].notna()).to_numpy()
    out: dict[str, list] = {}
    key = None
    for game_date, published, team, player, is_listed in zip(
            rows["game_date"].to_numpy(), rows["published_utc"].to_numpy(), rows["team_id"].to_numpy(),
            rows["player_id"].to_numpy(), listed):
        if (game_date, published) != key:
            key = (game_date, published)
            teams: dict[int, set[int]] = {}
            out.setdefault(game_date, []).append((_utc(published), teams))
        if is_listed:
            teams.setdefault(int(team), set()).add(int(player))
    return out


def _report_before(day_reports: list | None, deadline: datetime | None) -> tuple:
    """(published time, {team_id: player ids listed}) of the latest report published by
    `deadline` (tip-off minus the report lead), or (None, None)."""
    latest = (None, None)
    if not day_reports or deadline is None:
        return latest
    for published, teams in day_reports:
        if published <= deadline:
            latest = (published, teams)
    return latest


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))
