"""Who's missing, and how much are they worth? The injury input.

Player value: PIE (Player Impact Estimate), the NBA's own all-in-one box-score stat. A
player's PIE is his share of everything good and bad that happened in his games:

    PIE numerator = PTS + FGM + FTM - FGA - FTA + DREB + 0.5 OREB + AST + STL + 0.5 BLK - PF - TOV
    PIE = his numerator / the numerator of everyone in the game

An average player is about 0.10 (ten players share each game). We count only value
above a replacement-level fill-in (0.07), scaled by the minutes he usually plays:

    value = max(PIE - 0.07, 0) x usual minutes / 48

Example: a star with PIE 0.18 who plays 36 minutes is worth 0.11 x 0.75 = 0.083; a
bench player at 0.08 and 15 minutes is worth 0.003. The margin model turns this into
points (its weight on this input).

Who counts as missing: a regular (played in at least 40% of his team's games this season,
or 3 of the last 5) who doesn't play. Two ways to know that:

    report     listed Out or Doubtful in the official injury report published at least
               30 minutes before tip-off. This is what's knowable before the game.
    hindsight  simply didn't appear in the box score. Only known after the game, so it
               flatters a backtest (late scratches, coaches' rest decisions). It's the
               only option before 2019, when the report archive starts, so the model
               learns its weight from hindsight; Phase 4 measures how much that flatters.

Values and regulars use only games from earlier dates, built one date at a time.
"""

from collections import defaultdict, deque
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

REPLACEMENT_PIE = 0.07
PRIOR_GAMES = 10          # last season's PIE counts as this many games early in a season
REGULAR_SHARE = 0.40
RECENT_GAMES = 5
RECENT_NEEDED = 3
REPORT_LEAD = timedelta(minutes=30)
MISSING_STATUSES = ("Out", "Doubtful")
AVAILABILITY_COLUMNS = ["game_id", "inj_home_hind", "inj_away_hind", "inj_home_rep", "inj_away_rep",
                        "has_report", "report_utc", "missing_home", "missing_away", "top8_home", "top8_away"]
PLAYOFF_ROTATION = 8
MAX_PLAYOFF_MINUTES = 44.0


def pie_numerator(df: pd.DataFrame) -> pd.Series:
    return (df["pts"] + df["fgm"] + df["ftm"] - df["fga"] - df["fta"] + df["dreb"] + 0.5 * df["oreb"]
            + df["ast"] + df["stl"] + 0.5 * df["blk"] - df["pf"] - df["tov"])


def availability_features(games: pd.DataFrame, player_box: pd.DataFrame,
                          injury_reports: pd.DataFrame | None = None, names: dict[int, str] | None = None) -> pd.DataFrame:
    """One row per game: value missing for each team, by report and by hindsight.

    `injury_reports` has published_utc, game_date, team_id, player_id, status.
    `names` (player_id -> name) is only used to list who's missing.
    """
    games = games.sort_values(["game_date", "game_id"])
    pb = player_box[player_box["minutes"] > 0].copy()
    pb["num"] = pie_numerator(pb)
    game_total = pb.groupby("game_id")["num"].sum()
    played: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for r in pb.itertuples(index=False):
        played[r.game_id][r.team_id].append((r.player_id, float(r.minutes), float(r.num)))

    reports = _reports_by_date(injury_reports)
    names = names or {}

    season = None
    num, den, mins, appearances = {}, {}, {}, {}       # per player, this season
    last_pie, last_min = {}, {}                          # per player, last season
    team_games: dict[int, int] = defaultdict(int)
    team_appear: dict[tuple[int, int], int] = defaultdict(int)
    recent: dict[int, deque] = defaultdict(lambda: deque(maxlen=RECENT_GAMES))
    rows = []

    def start_season(new: int) -> None:
        nonlocal season
        if season is not None:
            for p in num:
                if den[p] > 0:
                    last_pie[p] = num[p] / den[p]
                    last_min[p] = mins[p] / appearances[p]
        season = new
        num.clear(); den.clear(); mins.clear(); appearances.clear()
        team_games.clear(); team_appear.clear(); recent.clear()

    def value(p: int) -> float:
        prior_pie = last_pie.get(p, REPLACEMENT_PIE)
        g = appearances.get(p, 0)
        pie = (num.get(p, 0.0) / den[p] * g + prior_pie * PRIOR_GAMES) / (g + PRIOR_GAMES) if g and den.get(p) else prior_pie
        minutes = mins[p] / g if g else last_min.get(p, 0.0)
        return max(pie - REPLACEMENT_PIE, 0.0) * minutes / 48.0

    def top8_boost(team: int, regs: set[int]) -> float:
        """How much stronger a team gets when its top 8 play all 240 minutes (playoff style)
        instead of its regular-season minutes. Star-heavy teams gain most.

        Example: a star worth 0.004 per minute goes from 34 to 40 minutes: +0.024.
        """
        rated = []
        for p in regs:
            g = appearances.get(p, 0)
            minutes = mins[p] / g if g else last_min.get(p, 0.0)
            per_minute = value(p) / minutes if minutes else 0.0
            rated.append((minutes, per_minute))
        if not rated:
            return 0.0
        regular = sum(m * v for m, v in rated)
        top = sorted(rated, reverse=True)[:PLAYOFF_ROTATION]
        total = sum(m for m, _ in top)
        if total <= 0:
            return 0.0
        scale = 240.0 / total
        playoff = sum(min(m * scale, MAX_PLAYOFF_MINUTES) * v for m, v in top)
        return playoff - regular

    def regulars(team: int) -> set[int]:
        n = team_games[team]
        out = set()
        if n:
            for (t, p), count in team_appear.items():
                if t == team and count >= max(REGULAR_SHARE * n, 1):
                    out.add(p)
        recent_counts = defaultdict(int)
        for game_players in recent[team]:
            for p in game_players:
                recent_counts[p] += 1
        out |= {p for p, c in recent_counts.items() if c >= RECENT_NEEDED}
        return out

    for game_date, day in games.groupby("game_date", sort=True):
        day_season = int(day["season"].max())
        if season is None or day_season > season:
            start_season(day_season)
        day_reports = reports.get(game_date, [])

        for g in day.itertuples(index=False):
            report = _report_before(day_reports, g.tip_utc)
            hind, rep, listed, top8 = {}, {}, {}, {}
            for team in (g.home_team_id, g.away_team_id):
                regs = regulars(team)
                top8[team] = top8_boost(team, regs) if getattr(g, "game_type", "regular") in ("playoffs", "playin") else float("nan")
                if g.status == "final":
                    appeared = {p for p, _, _ in played[g.game_id].get(team, [])}
                    hind[team] = sum(value(p) for p in regs - appeared)
                else:
                    hind[team] = float("nan")
                if report is not None:
                    out_ids = report[1].get(team, set())
                    missing = regs & out_ids
                    rep[team] = sum(value(p) for p in missing)
                    listed[team] = ", ".join(f"{names.get(p, p)} ({value(p):.3f})"
                                             for p in sorted(missing, key=value, reverse=True) if value(p) > 0.005)
                else:
                    rep[team], listed[team] = float("nan"), ""
            h, a = g.home_team_id, g.away_team_id
            rows.append((g.game_id, hind[h], hind[a], rep[h], rep[a], int(report is not None),
                         report[0] if report else None, listed[h], listed[a], top8[h], top8[a]))

        # Only now learn from this date's games.
        for g in day.itertuples(index=False):
            if g.status != "final":
                continue
            total = float(game_total.get(g.game_id, 0.0))
            for team in (g.home_team_id, g.away_team_id):
                team_games[team] += 1
                ids = set()
                for p, minutes, n in played[g.game_id].get(team, []):
                    num[p] = num.get(p, 0.0) + n
                    den[p] = den.get(p, 0.0) + total
                    mins[p] = mins.get(p, 0.0) + minutes
                    appearances[p] = appearances.get(p, 0) + 1
                    team_appear[(team, p)] += 1
                    ids.add(p)
                recent[team].append(ids)

    return pd.DataFrame(rows, columns=AVAILABILITY_COLUMNS)


def _reports_by_date(injury_reports: pd.DataFrame | None) -> dict[str, list]:
    """game_date -> [(published_utc, {team_id: {player_ids Out or Doubtful}}), ...] oldest first."""
    if injury_reports is None or injury_reports.empty:
        return {}
    df = injury_reports.dropna(subset=["team_id"])
    out: dict[str, list] = {}
    for (game_date, published), grp in df.groupby(["game_date", "published_utc"], sort=True):
        missing = grp[grp["status"].isin(MISSING_STATUSES) & grp["player_id"].notna()]
        teams: dict[int, set] = defaultdict(set)
        for r in missing.itertuples(index=False):
            teams[int(r.team_id)].add(int(r.player_id))
        out.setdefault(game_date, []).append((published, dict(teams)))
    return out


def _report_before(day_reports: list, tip_utc) -> tuple | None:
    """The latest report published at least 30 minutes before tip-off."""
    if not day_reports or not isinstance(tip_utc, str):
        return None
    deadline = datetime.fromisoformat(tip_utc.replace("Z", "+00:00")) - REPORT_LEAD
    best = None
    for published, teams in day_reports:
        if datetime.fromisoformat(published.replace("Z", "+00:00")) <= deadline:
            best = (published, teams)
    return best
