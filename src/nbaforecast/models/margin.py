"""The margin model: predict the final score margin from a few readable inputs.

    predicted home margin = sum of (weight x input)

Each weight is in points, so every forecast breaks into readable reasons. Example: a
weight of -2.1 on "home team on a back-to-back" means a back-to-back costs the home team
about 2.1 points.

The weights are fit with ridge regression (least squares that slightly shrinks weights
toward zero, which keeps them stable when inputs overlap). The fit is redone at the start
of every season using only earlier seasons, so a forecast never benefits from its own
season's results through the weights.

From margin to win probability:
    P(home wins) = NormalCDF(predicted margin / sigma)
Example: predicted +5 with sigma 12.5 gives 65.5%.

Two spreads are measured on the training seasons:
    margin_sigma  how far final margins land from the prediction (about 12-13 points).
                  The Cup simulator needs this, because the Cup's tiebreakers use margins.
    sigma         the value that best predicts wins and losses (about 10.5-11.5). It is
                  smaller because a lot of margin noise is garbage time: a 12-point
                  prediction that ends +25 or +3 is still a win. Phase 3 tested both;
                  this one was better calibrated on the tuning seasons.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nbaforecast.config import MarginSettings
from nbaforecast.models.elo import check_no_peeking

# Inputs come in groups; a group is added to or left out of the model as a whole. The
# groups after "injuries" are margin2's (models/margin2.py, built by features/build.py).
FEATURE_GROUPS: dict[str, list[str]] = {
    "home": ["home_court"],
    "strength": ["adj_diff"],
    "four_factors": ["efg_diff", "tov_diff", "orb_diff", "ftr_diff"],
    "form": ["form_diff"],
    "rest": ["b2b_home", "b2b_away", "rest_diff"],
    "travel": ["travel_diff", "tz_diff"],
    "elo": ["elo_diff"],
    "injuries": ["inj_diff"],
    "player_strength": ["pr_diff"],
    "injuries_v2": ["inj2_m", "inj2_bs", "inj2_br"],
    "motivation": ["mc_rest", "mc_elim"],
    "stakes": ["mc_dstakes"],
    "altitude": ["alt_home", "alt_road"],
    "fatigue": ["fat_ot4", "fat_g8"],
    "playoff": ["po_home", "po_adj"],
}
GROUP_LABELS = {"home": "home", "strength": "strength", "four_factors": "four factors", "form": "form",
                "rest": "rest", "travel": "travel", "elo": "elo", "injuries": "injuries",
                "player_strength": "players", "injuries_v2": "injuries", "motivation": "motivation",
                "stakes": "stakes", "altitude": "altitude", "fatigue": "fatigue", "playoff": "playoffs"}
# Inputs whose weight is learned from a different column: who actually sat (hindsight,
# known only after the game), while forecasts use what is known before tip-off.
TRAIN_COLUMNS = {"inj_diff": "inj_train", "inj2_m": "inj2_m_hind"}
FIRST_TRAIN_SEASON = 2005  # 2004-05 is the warm-up season: every team starts from scratch


def feature_columns(groups: tuple[str, ...]) -> list[str]:
    return [f for g in groups for f in FEATURE_GROUPS[g]]


@dataclass
class SeasonFit:
    season: int
    train_first: int
    weights: dict[str, float]
    sigma: float
    margin_sigma: float
    train_games: int


@dataclass
class MarginRun:
    predictions: pd.DataFrame
    fits: list[SeasonFit] = field(default_factory=list)


def fit_ridge(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """Ridge without an intercept (a neutral game between equal teams should be 0).

    Inputs are scaled to equal spread before shrinking, then weights are converted back
    to points per unit of each input.
    """
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    z = x / scale
    w = np.linalg.solve(z.T @ z + ridge * np.eye(z.shape[1]), z.T @ y)
    return w / scale


def normal_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def fit_win_sigma(margin: np.ndarray, home_won: np.ndarray) -> float:
    """The sigma (8 to 18 points, in 0.1 steps) with the lowest log loss on these games."""
    best, best_loss = 12.5, float("inf")
    for sigma in np.arange(8.0, 18.01, 0.1):
        p = np.clip(normal_cdf(margin / sigma), 1e-9, 1 - 1e-9)
        loss = -np.mean(home_won * np.log(p) + (1 - home_won) * np.log(1 - p))
        if loss < best_loss:
            best, best_loss = float(sigma), loss
    return round(best, 1)


def run_margin(features: pd.DataFrame, settings: MarginSettings, seasons: tuple[int, int] | None = None) -> MarginRun:
    """Walk forward season by season: fit on earlier seasons, forecast every game of this one.

    `features` comes from features.build.build_features (one row per game).
    """
    cols = feature_columns(settings.groups)
    train_cols = [TRAIN_COLUMNS.get(c, c) for c in cols]
    # Injuries: the weight is learned from hindsight absences (the only kind before 2019);
    # forecasts use the injury report unless told otherwise. No report counts as nobody out.
    if "inj_hind_diff" in features:
        source = "inj_rep_diff" if settings.injury_source == "report" else "inj_hind_diff"
        features = features.assign(inj_diff=features[source].fillna(0.0),
                                   inj_train=features["inj_hind_diff"].fillna(0.0))
    # A missing input counts as 0 (no information), as in the research model behind margin2.
    missing = [c for c in dict.fromkeys(cols + train_cols) if features[c].isna().any()]
    if missing:
        features = features.assign(**{c: features[c].astype(float).fillna(0.0) for c in missing})
    finals = features[features["status"] == "final"]
    first = seasons[0] if seasons else FIRST_TRAIN_SEASON + 1
    last = seasons[1] if seasons else int(features["season"].max())
    out, fits = [], []
    for season in range(first, last + 1):
        target = features[features["season"] == season]
        if target.empty:
            continue
        train_first = max(FIRST_TRAIN_SEASON, season - settings.train_seasons)
        train = finals[finals["season"].between(train_first, season - 1)]
        if len(train) < 500:
            continue
        x = train[train_cols].to_numpy(float)
        y = (train["home_pts"] - train["away_pts"]).to_numpy(float)
        w = fit_ridge(x, y, settings.ridge)
        fitted = x @ w
        margin_sigma = float(np.sqrt(np.mean((y - fitted) ** 2)))
        sigma = fit_win_sigma(fitted, (y > 0).astype(float))
        train_pace = float(train["pace"].mean())

        xt = target[cols].to_numpy(float)
        margin = xt @ w
        game_sigma = np.full(len(target), sigma)
        if settings.pace_sigma:
            game_sigma = sigma * np.sqrt(target["pace"].fillna(train_pace).to_numpy(float) / train_pace)
        pred = target[["game_id", "season", "game_date", "tip_utc", "game_type", "cup_stage", "status",
                       "home_team_id", "away_team_id", "neutral_site", "home_pts", "away_pts",
                       "home_elo", "away_elo", "home_court_elo", "league_total", "data_through"]
                      + [c for c in ("missing_home", "missing_away", "report_utc", "has_report", "b2b_home", "b2b_away")
                         if c in target]].copy()
        pred["home_margin"] = margin
        pred["sigma"] = game_sigma
        pred["margin_sigma"] = margin_sigma
        pred["home_prob"] = normal_cdf(margin / game_sigma)
        pred["proj_home"] = pred["league_total"] / 2 + margin / 2
        pred["proj_away"] = pred["league_total"] / 2 - margin / 2
        for group in settings.groups:
            gcols = FEATURE_GROUPS[group]
            pred[f"c_{group}"] = target[gcols].to_numpy(float) @ np.array([w[cols.index(c)] for c in gcols])
        out.append(pred)
        fits.append(SeasonFit(season, train_first, dict(zip(cols, map(float, w))), sigma, margin_sigma, len(train)))
    predictions = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if not predictions.empty:
        check_no_peeking(predictions)
    return MarginRun(predictions, fits)


def reasons(row, groups: tuple[str, ...]) -> list[tuple[str, float]]:
    """The biggest parts of the predicted margin, from the favorite's side, in points.

    Example: "+4.1 strength, +1.6 home, -1.2 rest" for a home favorite whose opponent
    is better rested.
    """
    sign = 1 if row.home_margin >= 0 else -1
    parts = [("road" if g == "home" and sign < 0 else GROUP_LABELS[g], sign * getattr(row, f"c_{g}")) for g in groups]
    parts = [(label, v) for label, v in parts if abs(v) >= 0.05]
    return sorted(parts, key=lambda p: -abs(p[1]))
