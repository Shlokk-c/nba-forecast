"""Does the simulator know what it doesn't know? Backtest it on past seasons.

For each season, take a snapshot on December 1 (using only games before then), simulate
the rest of the season and the playoffs, and compare with what happened:

    make playoffs   Brier score over all 30 teams (did a team called 80% get in?)
    title           log loss of the actual champion's probability, and Brier over 30 teams
    wins            average miss in projected regular-season wins

A second snapshot on the day the playoffs start scores title odds with the regular
season known, so it isolates the playoff part of the simulator.
"""

import math

import numpy as np
import pandas as pd

from nbaforecast.models.margin import MarginRun
from nbaforecast.sim.season import simulate, take_snapshot


def outcomes(features: pd.DataFrame, season: int) -> tuple[set[int], int | None, dict[int, int], str | None]:
    """Playoff teams, champion, regular-season wins, and the first playoff date."""
    s = features[(features["season"] == season) & (features["status"] == "final")]
    po = s[s["game_type"] == "playoffs"].sort_values(["game_date", "game_id"])
    teams = set(po["home_team_id"]) | set(po["away_team_id"])
    champion = None
    if not po.empty:
        last = po.iloc[-1]
        champion = int(last.home_team_id if last.home_pts > last.away_pts else last.away_team_id)
    reg = s[s["game_type"] == "regular"]
    wins = pd.concat([reg.loc[reg.home_pts > reg.away_pts, "home_team_id"],
                      reg.loc[reg.home_pts < reg.away_pts, "away_team_id"]]).value_counts().to_dict()
    first_po = po["game_date"].min() if not po.empty else None
    # The play-in comes before the playoffs; the snapshot for title odds starts there.
    pi = s[s["game_type"] == "playin"]
    if not pi.empty:
        first_po = min(first_po, pi["game_date"].min()) if first_po else pi["game_date"].min()
    return teams, champion, wins, first_po


def backtest_simulator(features: pd.DataFrame, run: MarginRun, seasons: range, taus=(0.0, 1.0, 2.0, 3.0, 4.0),
                       points_per_elo: float = 26.8, sims: int = 5000) -> pd.DataFrame:
    fits = {f.season: f for f in run.fits}
    rows = []
    for season in seasons:
        if season not in fits:
            continue
        fit = fits[season]
        teams, champion, wins, first_po = outcomes(features, season)
        if champion is None:
            continue
        for snapshot_name, as_of in (("Dec 1", f"{season}-12-01"), ("playoffs start", first_po)):
            snap = take_snapshot(features, fit.weights, fit.sigma, season, as_of, points_per_elo, live=False)
            for tau in taus:
                odds = simulate(snap, sims, tau=tau, seed=season).odds
                made = odds["team_id"].isin(teams).astype(float)
                champ = (odds["team_id"] == champion).astype(float)
                p_champ = float(odds.loc[odds["team_id"] == champion, "title"].sum())
                rows.append({
                    "season": season, "snapshot": snapshot_name, "tau": tau,
                    "playoffs_brier": float(((odds["make_playoffs"] - made) ** 2).mean()),
                    "title_brier": float(((odds["title"] - champ) ** 2).mean()),
                    "champion_prob": p_champ,
                    "champion_log_loss": -math.log(max(p_champ, 1 / sims)),
                    "wins_error": float(np.mean(np.abs(odds["wins"] - odds["team_id"].map(wins).fillna(0)))),
                })
    return pd.DataFrame(rows)


def playoff_weighting_test(features: pd.DataFrame, run: MarginRun, tune: tuple[int, int],
                           validate: tuple[int, int]) -> pd.DataFrame:
    """Does rating teams by their top 8 at playoff minutes beat the plain model in the playoffs?

    For each season, the adjustment's weight is fit on earlier seasons' playoff games only:
        playoff margin = plain margin + beta x (home top-8 boost - away top-8 boost)
    It's kept only if it wins on both the tuning and the validation seasons.
    """
    from nbaforecast.models.margin import normal_cdf

    po = run.predictions[run.predictions["game_type"] == "playoffs"].merge(
        features[["game_id", "top8_home", "top8_away"]], on="game_id")
    po = po.assign(x=po["top8_home"] - po["top8_away"], won=(po["home_pts"] > po["away_pts"]).astype(int))
    po["resid"] = (po["home_pts"] - po["away_pts"]) - po["home_margin"]
    parts = []
    for season in sorted(po["season"].unique()):
        train, test = po[po["season"] < season], po[po["season"] == season].copy()
        if len(train) < 200:
            continue
        beta = float((train["x"] * train["resid"]).sum() / (train["x"] ** 2).sum())
        test["adj_prob"] = normal_cdf((test["home_margin"] + beta * test["x"]) / test["sigma"])
        test["beta"] = beta
        parts.append(test)
    d = pd.concat(parts)
    rows = []
    for name, (a, b) in (("tune", tune), ("validate", validate)):
        x = d[d["season"].between(a, b)]
        for label, col in (("plain model", "home_prob"), ("top-8 at playoff minutes", "adj_prob")):
            rows.append({"split": name, "model": label, "games": len(x),
                         "brier": float(((x[col] - x["won"]) ** 2).mean()),
                         "accuracy": float(((x[col] >= 0.5) == (x["won"] == 1)).mean()),
                         "beta": float(x["beta"].mean()) if col == "adj_prob" else float("nan")})
    return pd.DataFrame(rows)
