"""Which inputs earn a place in the margin model? Add them one at a time and measure.

Start from the simplest model (home court + opponent-adjusted strength). Then try each
input group in the plan's order. A group is kept only if it lowers the Brier score on the
tuning seasons by at least KEEP_THRESHOLD; the validation seasons are shown alongside
but never used to decide. Then the same test is applied to two settings: scaling the
spread by pace, and how many past seasons to train on.

Example row: "rest  tune 0.2072 (-0.0004)  keep" means adding rest lowered the tuning
Brier by 0.0004, which clears the bar, so rest stays in the model.
"""

from dataclasses import replace

import pandas as pd

from nbaforecast.config import EloSettings, MarginSettings, Splits
from nbaforecast.eval.backtest import backtest_margin
from nbaforecast.models.margin import FIRST_TRAIN_SEASON

BASE_GROUPS = ("home", "strength")
CANDIDATES = ("four_factors", "form", "rest", "travel", "elo")
KEEP_THRESHOLD = 0.0001
TRAIN_WINDOWS = (3, 10)  # compared against the default of 6


def input_experiment(features: pd.DataFrame, elo_settings: EloSettings, splits: Splits,
                     on_step=None) -> tuple[pd.DataFrame, MarginSettings]:
    tune = (FIRST_TRAIN_SEASON + 1, splits.tune[1])
    validate = splits.validate
    rows = []

    def measure(settings: MarginSettings):
        t = backtest_margin(features, settings, *tune, elo_settings)
        v = backtest_margin(features, settings, *validate, elo_settings)
        return t, v

    def add_row(step, settings, t, v, change, kept, model="margin"):
        th, vh = t.headline(model), v.headline(model)
        rows.append({"step": step, "groups": "+".join(settings.groups) if settings else "",
                     "tune_brier": th["brier"], "tune_change": change, "tune_accuracy": th["accuracy"],
                     "validate_brier": vh["brier"], "validate_accuracy": vh["accuracy"],
                     "validate_log_loss": vh["log_loss"], "validate_spread_mae": vh["spread_mae"], "kept": kept})
        if on_step:
            on_step(step)

    current = MarginSettings(groups=BASE_GROUPS)
    t, v = measure(current)
    add_row("Elo (reference)", None, t, v, float("nan"), "", model="elo")
    add_row("home + strength (start)", current, t, v, float("nan"), "start")
    best = t.headline()["brier"]

    def try_change(step: str, candidate: MarginSettings):
        nonlocal current, best
        ct, cv = measure(candidate)
        brier = ct.headline()["brier"]
        kept = brier <= best - KEEP_THRESHOLD
        add_row(step, candidate, ct, cv, brier - best, "keep" if kept else "drop")
        if kept:
            current, best = candidate, brier

    for group in CANDIDATES:
        try_change(f"+ {group.replace('_', ' ')}", replace(current, groups=current.groups + (group,)))
    try_change("pace-scaled spread", replace(current, pace_sigma=True))
    for window in TRAIN_WINDOWS:
        try_change(f"train on {window} seasons (not {current.train_seasons})", replace(current, train_seasons=window))
    return pd.DataFrame(rows), current
