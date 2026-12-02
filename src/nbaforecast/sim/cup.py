"""The NBA Cup: group standings, the knockout field, and a simulator.

Format (2026, checked on nba.com; earlier Cups differ only where noted):
    6 groups of 5 (three per conference); each team plays 4 group games.
    Advancing: the 3 group winners in each conference plus 1 wild card (the best
    second-place team). Seeds 1-3 are the group winners in order, the wild card is 4.
    Quarterfinals: 1 hosts 4, 2 hosts 3. Semifinals: the better seed hosts (in 2023-2025
    the semifinals were in Las Vegas, a neutral site). Final: neutral (Las Vegas through
    2025; Hinkle Fieldhouse in Indianapolis from 2026, where the Pacers would get a partial
    home edge).

Group tiebreakers, in order:
    1. head-to-head among the tied teams
    2. point differential in group games
    3. total points in group games
    4. previous season's regular-season record
    5. random draw
Overtime rule: overtime points don't count, so an overtime game is 0 point differential.
Wild card and seeding use the same list without head-to-head.

Total points for an overtime game: only regulation points count, and both teams had the
same score when regulation ended. Box scores give final totals only, so that score is
estimated as the lower final score minus 10 points per overtime period.

Why simulate margins: point differential decides many wild cards. Each simulated group
game's margin is the predicted margin plus noise (the margin model's margin_sigma), rounded
to whole points; a margin that rounds to 0 means overtime, so a winner is picked and 0 is
recorded.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nbaforecast.sim.season import Snapshot, conferences, normal_cdf

OT_POINTS_PER_PERIOD = 10
HINKLE_FROM = 2026
INDIANA = 1610612754
NEUTRAL_SEMIS_THROUGH = 2025


def counted_result(home_pts: float, away_pts: float, overtime: float) -> tuple[float, float, float]:
    """(home differential, home counted points, away counted points) under the Cup rules."""
    if overtime and overtime > 0:
        regulation = min(home_pts, away_pts) - OT_POINTS_PER_PERIOD * overtime
        return 0.0, regulation, regulation
    return float(home_pts - away_pts), float(home_pts), float(away_pts)


@dataclass
class GroupGame:
    group: str
    home: int
    away: int
    home_won: bool
    home_diff: float      # counted differential (0 for overtime)
    home_points: float
    away_points: float


def standings(games: list[GroupGame], prev_record: dict[int, float], tiebreak: dict[int, float],
              members: dict[int, str] | None = None) -> pd.DataFrame:
    """Group standings and each team's place in its group, with the Cup tiebreakers.

    `members` (team_id -> group) adds the teams with no game yet, at 0-0, after the others,
    so the teams that have played keep the order a full tie falls back on."""
    teams: dict[int, dict] = {}
    for g in games:
        for t in (g.home, g.away):
            teams.setdefault(t, {"team_id": t, "group": g.group, "wins": 0, "losses": 0, "diff": 0.0, "points": 0.0})
        teams[g.home]["wins" if g.home_won else "losses"] += 1
        teams[g.away]["losses" if g.home_won else "wins"] += 1
        teams[g.home]["diff"] += g.home_diff
        teams[g.away]["diff"] -= g.home_diff
        teams[g.home]["points"] += g.home_points
        teams[g.away]["points"] += g.away_points
    for t, group in (members or {}).items():
        teams.setdefault(t, {"team_id": t, "group": group, "wins": 0, "losses": 0, "diff": 0.0, "points": 0.0})
    if not teams:
        return pd.DataFrame(columns=["team_id", "group", "wins", "losses", "diff", "points", "prev", "draw", "place"])
    df = pd.DataFrame(teams.values())
    df["prev"] = df["team_id"].map(prev_record).fillna(0.5)
    df["draw"] = df["team_id"].map(tiebreak).fillna(0.0)
    places = {}
    for _, group_rows in df.groupby("group"):
        ordered = _order_group(group_rows, games)
        for k, t in enumerate(ordered):
            places[t] = k + 1
    df["place"] = df["team_id"].map(places)
    return df.sort_values(["group", "place"]).reset_index(drop=True)


def _order_group(group_rows: pd.DataFrame, games: list[GroupGame]) -> list[int]:
    rows = group_rows.set_index("team_id")
    order = []
    # Wins, then fewer losses: partway through the group stage that puts 1-0, 0-0, 0-1 in that
    # order. Once every team has played the same number of games, it is wins alone.
    record = lambda t: (-rows.loc[t, "wins"], rows.loc[t, "losses"])
    by_wins = sorted(rows.index, key=record)
    i = 0
    while i < len(by_wins):
        j = i
        while j < len(by_wins) and record(by_wins[j]) == record(by_wins[i]):
            j += 1
        tied = by_wins[i:j]
        if len(tied) > 1:
            tied_set = set(tied)
            h2h = {t: [0, 0] for t in tied}
            for g in games:
                if g.home in tied_set and g.away in tied_set:
                    winner, loser = (g.home, g.away) if g.home_won else (g.away, g.home)
                    h2h[winner][0] += 1
                    h2h[loser][1] += 1
            def key(t):
                w, l = h2h[t]
                pct = w / (w + l) if w + l else 0.5
                r = rows.loc[t]
                return (-pct, -r["diff"], -r["points"], -r["prev"], r["draw"])
            tied = sorted(tied, key=key)
        order.extend(tied)
        i = j
    return order


def knockout_field(table: pd.DataFrame) -> dict[str, list[int]]:
    """Seeds 1-4 per conference: group winners in order, then the best runner-up."""
    conf = conferences()
    table = table.assign(conference=table["team_id"].map(conf))
    key = ["wins", "diff", "points", "prev"]
    field = {}
    for c in ("East", "West"):
        t = table[table["conference"] == c]
        rank = lambda df: df.sort_values(key + ["draw"], ascending=[False, False, False, False, True])
        winners = rank(t[t["place"] == 1])["team_id"].tolist()
        wild = rank(t[t["place"] == 2])["team_id"].tolist()[:1]
        field[c] = winners + wild
    return field


@dataclass
class CupSetup:
    season: int
    groups: pd.DataFrame          # every group game: group, home, away, status, scores, overtime, margin_base
    prev_record: dict[int, float]
    league_total: float


def cup_setup(features: pd.DataFrame, season: int, as_of: str | None, live: bool,
              weights: dict[str, float] | None = None) -> CupSetup:
    """Group games of `season`. Games before `as_of` (or every finished game, live) keep
    their real result; the rest get simulated."""
    s = features[features["season"] == season]
    group = s[s["cup_stage"] == "group"].copy()
    w = weights or {}
    group["rest_margin"] = (w.get("b2b_home", 0.0) * group["b2b_home"] + w.get("b2b_away", 0.0) * group["b2b_away"]
                            + w.get("rest_diff", 0.0) * group["rest_diff"])
    if live:
        group["known"] = group["status"] == "final"
    else:
        group["known"] = (group["status"] == "final") & (group["game_date"] < as_of)
    prev = features[(features["season"] == season - 1) & (features["game_type"] == "regular") & (features["status"] == "final")]
    wins = pd.concat([prev.loc[prev.home_pts > prev.away_pts, "home_team_id"],
                      prev.loc[prev.home_pts < prev.away_pts, "away_team_id"]]).value_counts()
    games = pd.concat([prev["home_team_id"], prev["away_team_id"]]).value_counts()
    prev_record = (wins.reindex(games.index).fillna(0) / games).to_dict()
    total = s["league_total"].dropna()
    return CupSetup(season, group, prev_record, float(total.iloc[-1]) if len(total) else 225.0)


def real_standings(setup: CupSetup) -> pd.DataFrame:
    """Standings from the finished group games only (deterministic, no random draw used).
    Every group team is listed, at 0-0 until its first game (all of them before the Cup starts)."""
    g = setup.groups
    members = dict(zip(g["home_team_id"], g["cup_group"])) | dict(zip(g["away_team_id"], g["cup_group"]))
    games = [GroupGame(r.cup_group, r.home_team_id, r.away_team_id, r.home_pts > r.away_pts,
                       *counted_result(r.home_pts, r.away_pts, r.overtime_periods))
             for r in g[g["status"] == "final"].itertuples(index=False)]
    return standings(games, setup.prev_record, {}, members)


@dataclass
class CupResult:
    odds: pd.DataFrame
    sims: int


def simulate_cup(setup: CupSetup, snap: Snapshot, margin_sigma: float, sims: int = 10_000, tau: float = 2.0,
                 seed: int = 0) -> CupResult:
    """Play the rest of the group stage (margins), then the knockout rounds (winners)."""
    rng = np.random.default_rng(seed)
    conf = conferences()
    teams = sorted(set(setup.groups["home_team_id"]) | set(setup.groups["away_team_id"]))
    shock = {t: rng.normal(0.0, tau, sims) for t in teams}
    power = {t: snap.strength.get(t, 0.0) + shock[t] for t in teams}
    known = setup.groups[setup.groups["known"]]
    unknown = setup.groups[~setup.groups["known"]]
    fixed = [GroupGame(r.cup_group, r.home_team_id, r.away_team_id, r.home_pts > r.away_pts,
                       *counted_result(r.home_pts, r.away_pts, r.overtime_periods))
             for r in known.itertuples(index=False)]

    # Simulate every unknown group game's margin for all sims at once.
    sim_games = []
    for r in unknown.itertuples(index=False):
        base = (0.0 if r.neutral_site else snap.home_edge) + r.rest_margin
        mean = base + power[r.home_team_id] - power[r.away_team_id]
        margin = np.rint(mean + rng.normal(0.0, margin_sigma, sims))
        ot = margin == 0
        home_won = np.where(ot, rng.random(sims) < normal_cdf(mean / snap.sigma), margin > 0)
        sim_games.append((r.cup_group, r.home_team_id, r.away_team_id, margin, ot, home_won))

    counts = {t: {k: 0 for k in ("group_win", "wild_card", "quarters", "semis", "final", "champion")} for t in teams}
    half = setup.league_total / 2
    # Group stage over: the standings are known, so work them out once.
    settled = knockout_field(standings(fixed, setup.prev_record, {t: rng.random() for t in teams})) if not sim_games else None
    for s in range(sims):
        if settled is not None:
            field = settled
        else:
            games = list(fixed)
            for group, h, a, margin, ot, hw in sim_games:
                m = 0.0 if ot[s] else float(margin[s])
                games.append(GroupGame(group, h, a, bool(hw[s]), m, half + m / 2, half - m / 2))
            draw = {t: rng.random() for t in teams}
            field = knockout_field(standings(games, setup.prev_record, draw))
        for c, seeds in field.items():
            for k, t in enumerate(seeds):
                counts[t]["quarters"] += 1
                counts[t]["group_win" if k < 3 else "wild_card"] += 1
        champs = {}
        for c, (s1, s2, s3, s4) in field.items():
            w14 = _game(power, s1, s4, s, snap, home=s1, rng=rng)
            w23 = _game(power, s2, s3, s, snap, home=s2, rng=rng)
            for t in (w14, w23):
                counts[t]["semis"] += 1
            seed_of = {t: k for k, t in enumerate((s1, s2, s3, s4))}
            hi, lo = (w14, w23) if seed_of[w14] < seed_of[w23] else (w23, w14)
            semis_home = None if setup.season <= NEUTRAL_SEMIS_THROUGH else hi
            champs[c] = _game(power, hi, lo, s, snap, home=semis_home, rng=rng)
            counts[champs[c]]["final"] += 1
        east, west = champs["East"], champs["West"]
        home = INDIANA if setup.season >= HINKLE_FROM and INDIANA in (east, west) else None
        champion = _game(power, east, west, s, snap, home=home, rng=rng, edge_scale=0.5)
        counts[champion]["champion"] += 1

    odds = pd.DataFrame([{"team_id": t, "conference": conf.get(t), "strength": snap.strength.get(t, 0.0),
                          **{k: v / sims for k, v in c.items()}} for t, c in counts.items()])
    return CupResult(odds.sort_values("champion", ascending=False).reset_index(drop=True), sims)


def _game(power, a, b, s, snap: Snapshot, home, rng, edge_scale: float = 1.0) -> int:
    """One knockout game. `home` is the host (None = neutral site)."""
    edge = 0.0 if home is None else snap.home_edge * edge_scale * (1 if home == a else -1)
    p = normal_cdf(np.array([(power[a][s] - power[b][s] + edge) / snap.sigma]))[0]
    return a if rng.random() < p else b
