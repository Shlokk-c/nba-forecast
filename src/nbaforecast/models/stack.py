"""The ensemble stack: a second-level forecast on top of the margin model.

The margin model (the "first level") is one opinion about a game. The stack blends its
forecast margin with other quick opinions (features/ensemble_components.py) by a ridge
regression of final margins on six inputs:

    m_margin    the first level's forecast margin
    e_margin    Elo's margin: the Elo gap with home court, in points
    pbox_diff   Pbox, home minus away: box-score rating of each team's recent players
    ppm_diff    Ppm, home minus away: plus-minus rating of the same players
    f_margin    the fast margin rating's forecast (a memory of about 14 games)
    home_flag   1 for a home game, 0 at a neutral site

Each input also appears times the early-season weight

    e = max(0, 1 - games played / 30)       (games played averaged over the two teams)

which is 1 on opening night, 0.5 after 15 games and 0 from game 30 on, so the stack can
weigh the inputs differently while season-long ratings rest on few games. The forecast is

    home margin = a(e) x first-level margin + s_elo + s_pbox + s_ppm + s_fast + s_home

where a(e) = w + w_early x e for the first-level margin, and every s_ term is
(w + w_early x e) x its input, with weights in points per unit. Example: the weights fit
for 2023-24 give a(e) = 0.81 on opening night and 0.96 from game 30 on, so early in a
season the stack trusts the first level less and leans more on the other inputs.

Fit. The weights for season S come from the first level's walk-forward forecasts of
seasons S-6 to S-1 (each made before its game, from earlier seasons' fits), so the stack
learns how the first level really did on games it had not seen. The ridge pulls the
weights toward "first level only" (1 on m_margin, 0 on everything else) with the weight of
about 476 games per standardized input. With no training seasons the stack returns the
first level unchanged.

Win chance = NormalCDF(margin / sigma), where sigma (8 to 18 points, in 0.1 steps) best
predicts wins and losses on the training games. NormalCDF here is the research model's
Abramowitz-Stegun approximation (approx_normal_cdf), kept so the forecasts reproduce it.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ANCHOR = "m_margin"   # the first level's margin; its multiplier is a_e
# Every other input, and the predictions column holding its share of the margin.
CONTRIBUTIONS = {"e_margin": "s_elo", "pbox_diff": "s_pbox", "ppm_diff": "s_ppm", "f_margin": "s_fast",
                 "home_flag": "s_home"}
PREDICTION_COLUMNS = ["game_id", "season", "game_date", "home_margin", "home_prob", "sigma", "a_e", "early_e",
                      *CONTRIBUTIONS.values()]


@dataclass(frozen=True)
class StackSettings:
    inputs: tuple[str, ...] = ("m_margin", "e_margin", "pbox_diff", "ppm_diff", "f_margin", "home_flag")
    early_games: float = 30.0       # e = max(0, 1 - games played / early_games)
    # Pull toward "first level only", in pseudo-games per standardized input. The research
    # set a ridge of 100 on the logistic scale, where one game carries about 0.21 units of
    # information, so 100 / 0.21 = 476 games. Keep the exact quotient to reproduce it.
    prior_games: float = 100.0 / 0.21
    train_seasons: int = 6          # fit on this many earlier seasons of first-level forecasts


@dataclass
class StackFit:
    season: int
    weights: dict[str, float]   # points per unit of each input, then of each input x e ("<input>_early")
    sigma: float
    train_games: int


@dataclass
class StackRun:
    predictions: pd.DataFrame
    fits: list[StackFit] = field(default_factory=list)


def run_stack(first_level: pd.DataFrame, features: pd.DataFrame, components: pd.DataFrame,
              settings: StackSettings = StackSettings(), seasons: tuple[int, int] | None = None) -> StackRun:
    """Walk forward season by season: fit on earlier seasons' first-level forecasts, then
    forecast every game of this one.

    first_level  walk-forward forecasts: game_id, season, game_date, status, neutral_site,
                 home_pts, away_pts, home_margin, sigma, home_prob.
    features     features.build.build_features output (game_id, elo_diff, home_court).
    components   features.ensemble_components.ensemble_components output.
    seasons      (first, last) to forecast; default every season in first_level. Earlier
                 seasons of first_level still train the fits.

    The predictions have PREDICTION_COLUMNS, one row per first-level game of those seasons,
    and a_e x first-level margin + s_elo + s_pbox + s_ppm + s_fast + s_home = home_margin.
    """
    unknown = set(settings.inputs) - {ANCHOR, *CONTRIBUTIONS}
    if unknown or ANCHOR not in settings.inputs:
        raise ValueError(f"stack inputs must include {ANCHOR} and come from {[ANCHOR, *CONTRIBUTIONS]}")
    table = _stack_table(first_level, features, components, settings.early_games)
    x = _design(table, settings.inputs)
    season_of = table["season"].to_numpy()
    final = (table["status"] == "final").to_numpy()
    margin = (table["home_pts"] - table["away_pts"]).to_numpy(float)
    names = [*settings.inputs, *(f"{name}_early" for name in settings.inputs)]

    out, fits = [], []
    for season in sorted(set(season_of)):
        if seasons and not seasons[0] <= season <= seasons[1]:
            continue
        target = season_of == season
        train = final & (season_of >= season - settings.train_seasons) & (season_of < season)
        if not train.any():
            out.append(_first_level_only(table[target]))
            continue
        w = fit_stack(x[train], margin[train], settings.inputs.index(ANCHOR), settings.prior_games)
        sigma = fit_sigma(x[train] @ w, (margin[train] > 0).astype(float))
        out.append(_stacked(table[target], w, sigma, settings.inputs))
        fits.append(StackFit(int(season), dict(zip(names, map(float, w))), sigma, int(train.sum())))
    predictions = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=PREDICTION_COLUMNS)
    return StackRun(predictions, fits)


def fit_stack(x: np.ndarray, margin: np.ndarray, anchor: int, prior_games: float) -> np.ndarray:
    """Ridge weights in points per unit, pulled toward 1 on column `anchor` and 0 elsewhere.

    Inputs are scaled to equal spread first, so prior_games means the same for each. No
    intercept: equal teams at a neutral site come out at 0.
    """
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    z = x / scale
    prior = np.zeros(x.shape[1])
    prior[anchor] = scale[anchor]   # 1 point per point of first-level margin, in scaled units
    b = np.linalg.solve(z.T @ z + prior_games * np.eye(x.shape[1]), z.T @ margin + prior_games * prior)
    return b / scale


def approx_normal_cdf(x) -> np.ndarray:
    """P(Z <= x) for a standard normal, from Abramowitz and Stegun's formula 7.1.26 for erf.

    It is off by less than 1.5e-7. The research model used it, and keeping it reproduces
    those forecasts exactly; math.erf (models/margin.normal_cdf) would move them by up to that much.
    """
    z = np.asarray(x, dtype=float) / math.sqrt(2.0)
    a = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = np.sign(z) * (1.0 - poly * np.exp(-a * a))
    return 0.5 * (1.0 + erf)


def fit_sigma(margin: np.ndarray, home_won: np.ndarray) -> float:
    """The sigma (8 to 18 points, in 0.1 steps) with the lowest log loss on these games."""
    best, best_loss = 12.5, float("inf")
    for sigma in np.arange(8.0, 18.01, 0.1):
        p = np.clip(approx_normal_cdf(margin / sigma), 1e-9, 1 - 1e-9)
        loss = -np.mean(home_won * np.log(p) + (1 - home_won) * np.log(1 - p))
        if loss < best_loss:
            best, best_loss = float(sigma), loss
    return round(best, 1)


def _stack_table(first_level: pd.DataFrame, features: pd.DataFrame, components: pd.DataFrame,
                 early_games: float) -> pd.DataFrame:
    """One row per first-level forecast with every stack input, in date order."""
    t = first_level[["game_id", "season", "game_date", "status", "neutral_site", "home_pts", "away_pts",
                     "home_margin", "sigma", "home_prob"]].rename(
        columns={"home_margin": "m_margin", "sigma": "m_sigma", "home_prob": "m_prob"})
    t = t.merge(features[["game_id", "elo_diff", "home_court"]], on="game_id", how="left")
    t = t.merge(components[["game_id", "gp_home", "gp_away", "pbox_home", "pbox_away", "ppm_home", "ppm_away",
                            "f_margin"]], on="game_id", how="left")
    t["e_margin"] = t["elo_diff"] + t["home_court"]   # Elo's margin, home court included
    t["pbox_diff"] = (t["pbox_home"] - t["pbox_away"]).fillna(0.0)   # no players on record: no gap
    t["ppm_diff"] = (t["ppm_home"] - t["ppm_away"]).fillna(0.0)
    t["home_flag"] = 1.0 - t["neutral_site"].astype(float)
    games_played = 0.5 * (t["gp_home"].fillna(0) + t["gp_away"].fillna(0))
    t["early_e"] = np.clip(1.0 - games_played / early_games, 0.0, 1.0)
    return t.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def _design(table: pd.DataFrame, inputs: tuple[str, ...]) -> np.ndarray:
    """Each input, then each input times the early-season weight e."""
    x = table[list(inputs)].to_numpy(float)
    return np.hstack([x, x * table["early_e"].to_numpy(float)[:, None]])


def _stacked(rows: pd.DataFrame, w: np.ndarray, sigma: float, inputs: tuple[str, ...]) -> pd.DataFrame:
    """Forecasts of one season from its fitted weights, split into the parts of the margin."""
    e = rows["early_e"].to_numpy(float)
    multiplier = {name: w[i] + w[len(inputs) + i] * e for i, name in enumerate(inputs)}
    out = rows[["game_id", "season", "game_date"]].copy()
    out["a_e"] = multiplier[ANCHOR]
    out["early_e"] = e
    margin = out["a_e"].to_numpy() * rows[ANCHOR].to_numpy(float)
    for name, column in CONTRIBUTIONS.items():
        out[column] = multiplier[name] * rows[name].to_numpy(float) if name in multiplier else 0.0
        margin = margin + out[column].to_numpy()
    out["home_margin"] = margin
    out["sigma"] = sigma
    out["home_prob"] = approx_normal_cdf(margin / sigma)
    return out[PREDICTION_COLUMNS]


def _first_level_only(rows: pd.DataFrame) -> pd.DataFrame:
    """A season with no training history keeps the first level's forecasts."""
    out = rows[["game_id", "season", "game_date"]].copy()
    out["home_margin"] = rows["m_margin"].to_numpy(float)
    out["home_prob"] = rows["m_prob"].to_numpy(float)
    out["sigma"] = rows["m_sigma"].to_numpy(float)
    out["a_e"] = 1.0
    out["early_e"] = rows["early_e"].to_numpy(float)
    for column in CONTRIBUTIONS.values():
        out[column] = 0.0
    return out[PREDICTION_COLUMNS]
