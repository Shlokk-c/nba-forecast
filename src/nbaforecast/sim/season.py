"""Season and playoff simulator: play the rest of the season 10,000 times.

1. Snapshot: every team's strength in points on a neutral court, from the margin model's
   own weights and each team's ratings as of the snapshot date (earlier games only):
       strength = w_adj x adjusted rating + w_elo x Elo (in points) + w_form x form
   A game's predicted margin = home strength - away strength + home court + rest effects.
   Example: strengths +4.0 and +1.0, home court 1.5, visitor on a back-to-back (+1.7):
   margin 6.2; with sigma 12.8 the home team wins NormalCDF(6.2 / 12.8) = 68%.
2. Uncertainty: in each simulated season every team gets a random strength shift
   (normal, spread `tau` points), the same for all its games. A team rated +2 in November
   might really be +5. Without it, title odds are overconfident; Phase 5 picks tau by
   backtesting past seasons.
3. Regular season: each remaining game is a weighted coin flip. Teams short of 82 games
   on the schedule (Cup knockout games not yet set) get the rest against a league-average
   opponent on a neutral court.
4. Seeding per conference by record; ties by head-to-head, then conference record, then
   a random draw (a known simplification of the NBA's full list).
5. Play-in (2020-21 on): 7 hosts 8, the winner is the 7 seed; 9 hosts 10, the loser is
   out; the loser of 7-8 hosts the winner of 9-10 for the 8 seed. Earlier seasons: top 8.
6. Playoffs: best of seven, 2-2-1-1-1. The better seed hosts games 1, 2, 5 and 7 (in the
   Finals, the better record). Playing all seven games picks the same winner as stopping
   at four wins, so each series is simulated as wins in 4 home + 3 road games.
"""

import math
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

TEAMS_CSV = Path(__file__).resolve().parents[1] / "data" / "teams.csv"
SEASON_GAMES = 82
FIRST_PLAYIN = 2020
AVERAGE = -1  # stand-in opponent id for unscheduled games
ROUNDS = ["make_playoffs", "second_round", "conf_finals", "finals", "title"]


@cache
def conferences() -> dict[int, str]:
    teams = pd.read_csv(TEAMS_CSV)
    return dict(zip(teams["team_id"], teams["conference"]))


@dataclass
class Snapshot:
    season: int
    as_of: str
    strength: dict[int, float]            # points on a neutral court
    home_edge: float                      # points
    sigma: float
    played: pd.DataFrame                  # home_team_id, away_team_id, home_won (regular season, before as_of)
    remaining: pd.DataFrame               # home_team_id, away_team_id, margin_base (no strength), neutral
    neutral_playoffs: bool = False        # the 2020 bubble


def take_snapshot(features: pd.DataFrame, weights: dict[str, float], sigma: float, season: int,
                  as_of: str, points_per_elo: float, live: bool = True) -> Snapshot:
    """Team strengths as of `as_of`, from each team's first game on or after that date.

    Those rows hold the pre-game ratings, which only use results from before as_of.
    live=True (today's forecast): every finished game counts as played, even one that ended
    today, and teams short of 82 scheduled games get filler games. live=False (backtests):
    games on or after as_of are replayed as if unknown, and seasons keep their real length.
    """
    all_games = features[features["season"] == season].sort_values(["game_date", "game_id"])
    season_games = all_games[all_games["game_type"] == "regular"]
    if live:
        played = season_games[season_games["status"] == "final"]
        future = season_games[season_games["status"] != "final"]
    else:
        played = season_games[(season_games["game_date"] < as_of) & (season_games["status"] == "final")]
        future = season_games[season_games["game_date"] >= as_of]

    w_adj, w_elo, w_form = weights.get("adj_diff", 0.0), weights.get("elo_diff", 0.0), weights.get("form_diff", 0.0)
    strength, home_courts = {}, []

    def take(rows):
        for g in rows.itertuples(index=False):
            for team, adj, elo, form in ((g.home_team_id, g.adj_home, g.home_elo, g.form_home),
                                         (g.away_team_id, g.adj_away, g.away_elo, g.form_away)):
                if team not in strength:
                    strength[team] = w_adj * adj + w_elo * (elo - 1500) / points_per_elo + w_form * form
            if not g.neutral_site and len(home_courts) < 30:
                home_courts.append(g.home_court)

    # Each team's first game (any type) on or after the snapshot holds its ratings as of then.
    take(all_games[all_games["game_date"] >= as_of])
    # Teams with no games left (e.g. missed the playoffs): their last pre-game ratings.
    take(all_games[all_games["game_date"] < as_of].iloc[::-1])
    home_edge = weights.get("home_court", 0.0) * (float(np.mean(home_courts)) if home_courts else 0.0)

    rest = (weights.get("b2b_home", 0.0) * future["b2b_home"] + weights.get("b2b_away", 0.0) * future["b2b_away"]
            + weights.get("rest_diff", 0.0) * future["rest_diff"])
    remaining = pd.DataFrame({
        "home_team_id": future["home_team_id"].to_numpy(), "away_team_id": future["away_team_id"].to_numpy(),
        "margin_base": (rest + np.where(future["neutral_site"] == 1, 0.0, home_edge)).to_numpy(),
    })
    # Teams short of 82 games: the rest against a league-average opponent, neutral court.
    counts = pd.concat([played["home_team_id"], played["away_team_id"],
                        remaining["home_team_id"], remaining["away_team_id"]]).value_counts()
    filler = [(t, AVERAGE, 0.0) for t, n in counts.items() if n < SEASON_GAMES for _ in range(SEASON_GAMES - n)] \
        if live else []  # off in backtests: 2011-12, 2019-20 and 2020-21 were short seasons
    if filler:
        remaining = pd.concat([remaining, pd.DataFrame(filler, columns=remaining.columns)], ignore_index=True)
    played_out = pd.DataFrame({"home_team_id": played["home_team_id"].to_numpy(),
                               "away_team_id": played["away_team_id"].to_numpy(),
                               "home_won": (played["home_pts"] > played["away_pts"]).to_numpy()})
    return Snapshot(season, as_of, strength, home_edge, sigma, played_out, remaining, neutral_playoffs=season == 2019)


def series_win_prob(p_home: float, p_road: float) -> float:
    """Exact chance the higher seed wins a best-of-seven (4 home games, 3 road games).

    Example from the plan: 60% at home and 48% on the road wins the series 60.6% of the time.
    """
    from math import comb
    return sum(comb(4, i) * p_home ** i * (1 - p_home) ** (4 - i) * comb(3, j) * p_road ** j * (1 - p_road) ** (3 - j)
               for i in range(5) for j in range(4) if i + j >= 4)


def normal_cdf(x: np.ndarray) -> np.ndarray:
    """Vectorised NormalCDF using the error function's polynomial approximation (error < 1.5e-7)."""
    z = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * np.exp(-z * z)
    return 0.5 * (1.0 + np.sign(x) * erf)


@dataclass
class SimResult:
    odds: pd.DataFrame                     # one row per team
    sims: int
    tau: float
    champions: np.ndarray = field(repr=False, default=None)


def simulate(snap: Snapshot, sims: int = 10_000, tau: float = 2.0, seed: int = 0) -> SimResult:
    rng = np.random.default_rng(seed)
    conf = conferences()
    teams = sorted(t for t in snap.strength if t in conf)
    index = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    avg = n  # the average opponent's slot
    strength = np.array([snap.strength[t] for t in teams] + [0.0])
    shock = np.concatenate([rng.normal(0.0, tau, (sims, n)), np.zeros((sims, 1))], axis=1)
    power = strength[None, :] + shock                                   # sims x (n + 1)

    # --- regular season ---
    wins = np.zeros((sims, n + 1), dtype=np.int32)
    h2h = np.zeros((sims, n + 1, n + 1), dtype=np.int16)
    conf_wins = np.zeros((sims, n + 1), dtype=np.int32)
    conf_games = np.zeros(n + 1, dtype=np.int32)
    is_east = np.array([conf[t] == "East" for t in teams] + [False])

    def slot(t):
        return avg if t == AVERAGE else index.get(t)

    for g in snap.played.itertuples(index=False):
        h, a = slot(g.home_team_id), slot(g.away_team_id)
        if h is None or a is None:
            continue
        winner, loser = (h, a) if g.home_won else (a, h)
        wins[:, winner] += 1
        h2h[:, winner, loser] += 1
        if h != avg and a != avg and is_east[h] == is_east[a]:
            conf_wins[:, winner] += 1
            conf_games[h] += 1
            conf_games[a] += 1

    rem = snap.remaining
    pairs = [(slot(h), slot(a), m) for h, a, m in zip(rem["home_team_id"], rem["away_team_id"], rem["margin_base"])]
    pairs = [p for p in pairs if p[0] is not None and p[1] is not None]
    hs = np.array([p[0] for p in pairs], dtype=int)
    as_ = np.array([p[1] for p in pairs], dtype=int)
    base = np.array([p[2] for p in pairs], dtype=float)
    if len(hs):
        margin = base[None, :] + power[:, hs] - power[:, as_]
        home_won = rng.random(margin.shape) < normal_cdf(margin / snap.sigma)
        for j in range(len(hs)):
            h, a = hs[j], as_[j]
            hw = home_won[:, j]
            wins[:, h] += hw
            wins[:, a] += ~hw
            h2h[:, h, a] += hw
            h2h[:, a, h] += ~hw
            if h != avg and a != avg and is_east[h] == is_east[a]:
                conf_wins[:, h] += hw
                conf_wins[:, a] += ~hw
                conf_games[h] += 1
                conf_games[a] += 1

    # --- seeding ---
    east = [index[t] for t in teams if conf[t] == "East"]
    west = [index[t] for t in teams if conf[t] == "West"]
    tiebreak = rng.random((sims, n + 1))
    conf_pct = conf_wins / np.maximum(conf_games, 1)[None, :]
    seeds = {name: np.array([_seed(wins[s], h2h[s], conf_pct[s], members, tiebreak[s]) for s in range(sims)])
             for name, members in (("East", east), ("West", west))}

    home_edge = 0.0 if snap.neutral_playoffs else snap.home_edge
    sigma = snap.sigma

    def game(home, away):
        p = normal_cdf((power[np.arange(sims), home] - power[np.arange(sims), away] + home_edge) / sigma)
        return np.where(rng.random(sims) < p, home, away)

    def series(hi, lo):
        diff = power[np.arange(sims), hi] - power[np.arange(sims), lo]
        p_home = normal_cdf((diff + home_edge) / sigma)
        p_road = normal_cdf((diff - home_edge) / sigma)
        hi_wins = rng.binomial(4, p_home) + rng.binomial(3, p_road)
        return np.where(hi_wins >= 4, hi, lo)

    reached = {r: np.zeros((sims, n + 1), dtype=bool) for r in ROUNDS}
    playin = np.zeros((sims, n + 1), dtype=bool)
    champs = {}
    rows = np.arange(sims)
    for name, order in seeds.items():
        if snap.season >= FIRST_PLAYIN:
            s7, s8, s9, s10 = order[:, 6], order[:, 7], order[:, 8], order[:, 9]
            for col in (s7, s8, s9, s10):
                playin[rows, col] = True
            w78 = game(s7, s8)
            l78 = np.where(w78 == s7, s8, s7)
            w910 = game(s9, s10)
            eighth = game(l78, w910)
            field8 = np.column_stack([order[:, :6], w78, eighth])
        else:
            field8 = order[:, :8]
        for k in range(8):
            reached["make_playoffs"][rows, field8[:, k]] = True
        a = series(field8[:, 0], field8[:, 7])
        b = series(field8[:, 3], field8[:, 4])
        c = series(field8[:, 2], field8[:, 5])
        d = series(field8[:, 1], field8[:, 6])
        for t in (a, b, c, d):
            reached["second_round"][rows, t] = True
        # In later rounds the better seed (lower seed number) hosts.
        rank = np.empty((sims, n + 1), dtype=int)
        for k in range(8):
            rank[rows, field8[:, k]] = k
        def better_first(x, y):
            x_better = rank[rows, x] < rank[rows, y]
            return np.where(x_better, x, y), np.where(x_better, y, x)
        e = series(*better_first(a, b))
        f = series(*better_first(c, d))
        for t in (e, f):
            reached["conf_finals"][rows, t] = True
        champs[name] = series(*better_first(e, f))
        reached["finals"][rows, champs[name]] = True

    # Finals: the better regular-season record hosts (ties: a coin flip).
    ew, ww = champs["East"], champs["West"]
    east_better = (wins[rows, ew] > wins[rows, ww]) | ((wins[rows, ew] == wins[rows, ww]) & (rng.random(sims) < 0.5))
    champion = series(np.where(east_better, ew, ww), np.where(east_better, ww, ew))
    reached["title"][rows, champion] = True

    odds = pd.DataFrame({
        "team_id": teams,
        "conference": [conf[t] for t in teams],
        "strength": strength[:n],
        "wins": wins[:, :n].mean(axis=0),
        "wins_low": np.percentile(wins[:, :n], 10, axis=0),
        "wins_high": np.percentile(wins[:, :n], 90, axis=0),
        "playin": playin[:, :n].mean(axis=0),
        **{r: reached[r][:, :n].mean(axis=0) for r in ROUNDS},
    })
    return SimResult(odds.sort_values("title", ascending=False).reset_index(drop=True), sims, tau,
                     np.array(teams)[champion])


def _seed(wins, h2h, conf_pct, members, tiebreak) -> list[int]:
    """Order a conference: record, then head-to-head among the tied teams, then
    conference record, then a random draw."""
    members = sorted(members, key=lambda t: -wins[t])
    out, i = [], 0
    while i < len(members):
        j = i
        while j < len(members) and wins[members[j]] == wins[members[i]]:
            j += 1
        group = members[i:j]
        if len(group) > 1:
            def key(t):
                h2h_w = sum(int(h2h[t, o]) for o in group if o != t)
                h2h_l = sum(int(h2h[o, t]) for o in group if o != t)
                pct = h2h_w / (h2h_w + h2h_l) if h2h_w + h2h_l else 0.5
                return (-pct, -conf_pct[t], tiebreak[t])
            group = sorted(group, key=key)
        out.extend(group)
        i = j
    return out
