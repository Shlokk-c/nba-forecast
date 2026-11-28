"""How good is a forecast? Plain functions that score probabilities against results.

    accuracy   how often the favorite won
    brier      average of (probability - result)^2. A coin flip scores 0.25; lower is better.
               Example: 80% on a team that wins costs (0.8 - 1)^2 = 0.04; if it loses, 0.64.
    log_loss   like Brier but punishes confident misses much harder. A coin flip scores 0.693.
    spread_mae average points the predicted margin missed by
"""

import numpy as np
import pandas as pd

TOO_GOOD_ACCURACY = 0.70  # NBA models top out near 68-70%; above this, suspect a leak


def score(prob: pd.Series, home_won: pd.Series) -> dict[str, float]:
    p = prob.to_numpy(dtype=float)
    y = home_won.to_numpy(dtype=float)
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "games": int(len(p)),
        "accuracy": float(np.mean((p > 0.5) == (y == 1))) if len(p) else float("nan"),
        "brier": float(np.mean((p - y) ** 2)) if len(p) else float("nan"),
        "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))) if len(p) else float("nan"),
    }


def spread_mae(predicted_margin: pd.Series, actual_margin: pd.Series) -> float:
    return float(np.mean(np.abs(predicted_margin.to_numpy(float) - actual_margin.to_numpy(float))))


def calibration(prob: pd.Series, home_won: pd.Series, width: float = 0.05) -> pd.DataFrame:
    """Group games by how confident the forecast was, then compare with what happened.

    Read from the favorite's side, so every game lands between 50% and 100%. Example row:
    bin 0.70, predicted 0.72, actual 0.71, games 1,204 means that of 1,204 games called at
    70-75%, the favorite won 71% of the time; a well-calibrated model sits on the diagonal.
    """
    p = prob.to_numpy(float)
    y = home_won.to_numpy(float)
    fav_prob = np.where(p >= 0.5, p, 1 - p)
    fav_won = np.where(p >= 0.5, y, 1 - y)
    bins = np.minimum(np.floor((fav_prob - 0.5) / width + 1e-9), (0.5 / width) - 1) * width + 0.5
    df = pd.DataFrame({"bin": np.round(bins, 3), "predicted": fav_prob, "actual": fav_won})
    out = df.groupby("bin").agg(predicted=("predicted", "mean"), actual=("actual", "mean"),
                                games=("actual", "size")).reset_index()
    return out


def calibration_gap(table: pd.DataFrame) -> float:
    """Average |predicted - actual| across bins, weighted by games. 0 is perfect."""
    return float(np.average((table["predicted"] - table["actual"]).abs(), weights=table["games"]))
