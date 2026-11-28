"""Walk-forward backtest: replay history and score the forecast made before each game.

Elo is walk-forward by construction (run_elo predicts each date before applying it), so
the backtest is: run the model over every game since 2004, keep the forecasts for the
seasons being tested, and score them against two benchmarks:

    always home   pick the home team every time, with the home-win rate of the previous
                  three seasons as its probability (neutral sites get 50%)
    coin flip     50% on everything: Brier 0.25, log loss 0.693

The test seasons (2024-2026) are locked: the backtest refuses them unless asked for the
final test explicitly, so nothing gets tuned against them by accident.
"""

import csv
import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nbaforecast.config import EloSettings, Splits
from nbaforecast.eval.metrics import TOO_GOOD_ACCURACY, calibration, calibration_gap, score, spread_mae
from nbaforecast.models.elo import run_elo

HOME_BENCHMARK_SEASONS = 3


class LockedSeasonsError(ValueError):
    """The request touches the locked final-test seasons."""


def check_seasons_allowed(first: int, last: int, splits: Splits, final_test: bool) -> None:
    if final_test:
        return
    if last >= splits.test[0]:
        raise LockedSeasonsError(
            f"Seasons {splits.test[0]}-{splits.test[1]} are the locked final test. Use seasons up to "
            f"{splits.test[0] - 1} (validation is {splits.validate[0]}-{splits.validate[1]}), or pass "
            f"--final-test once the model is finished.")


@dataclass
class BacktestResult:
    first: int
    last: int
    settings: EloSettings
    games: pd.DataFrame                 # every scored game with both forecasts and the result
    summary: pd.DataFrame               # one row per model
    by_season: pd.DataFrame
    by_type: pd.DataFrame
    calibration: pd.DataFrame
    warnings: list[str] = field(default_factory=list)

    def headline(self, model: str = "elo") -> dict:
        return self.summary.set_index("model").loc[model].to_dict()


def home_benchmark_probs(predictions: pd.DataFrame) -> pd.Series:
    """Home-win rate over the previous three seasons, for each game's season. Neutral: 50%."""
    finals = predictions[(predictions["status"] == "final") & (predictions["neutral_site"] == 0)]
    rate_by_season = (finals["home_pts"] > finals["away_pts"]).groupby(finals["season"]).agg(["sum", "count"])

    def rate_before(season: int) -> float:
        prior = rate_by_season.loc[(rate_by_season.index < season) & (rate_by_season.index >= season - HOME_BENCHMARK_SEASONS)]
        return float(prior["sum"].sum() / prior["count"].sum()) if prior["count"].sum() else 0.5

    rates = {s: rate_before(s) for s in predictions["season"].unique()}
    probs = predictions["season"].map(rates)
    return probs.where(predictions["neutral_site"] == 0, 0.5)


def backtest_elo(games: pd.DataFrame, settings: EloSettings, first: int, last: int,
                 game_types: tuple[str, ...] | None = None) -> BacktestResult:
    run = run_elo(games, settings)
    preds = run.predictions
    preds = preds.assign(home_benchmark=home_benchmark_probs(preds))
    scored = preds[(preds["status"] == "final") & preds["season"].between(first, last)].copy()
    if game_types:
        scored = scored[scored["game_type"].isin(game_types)]
    scored["home_won"] = (scored["home_pts"] > scored["away_pts"]).astype(int)
    scored["actual_margin"] = scored["home_pts"] - scored["away_pts"]

    def summarize(df: pd.DataFrame) -> list[dict]:
        rows = [{"model": "elo", **score(df["home_prob"], df["home_won"]),
                 "spread_mae": spread_mae(df["home_margin"], df["actual_margin"])},
                {"model": "always_home", **score(df["home_benchmark"], df["home_won"]), "spread_mae": float("nan")},
                {"model": "coin_flip", **score(pd.Series(0.5, index=df.index), df["home_won"]), "spread_mae": float("nan")}]
        rows[2]["accuracy"] = float("nan")  # a coin flip has no favorite
        return rows

    summary = pd.DataFrame(summarize(scored))
    by_season = pd.DataFrame([{"season": s, **{f"{r['model']}_{k}": r[k] for r in summarize(df)[:2]
                                                for k in ("accuracy", "brier")}, "games": len(df)}
                              for s, df in scored.groupby("season")])
    by_type = pd.DataFrame([{"game_type": t, **summarize(df)[0]} for t, df in scored.groupby("game_type")])
    cal = calibration(scored["home_prob"], scored["home_won"])

    warnings = []
    elo_acc = summary.loc[summary["model"] == "elo", "accuracy"].item()
    if elo_acc > TOO_GOOD_ACCURACY:
        warnings.append(f"Accuracy {elo_acc:.1%} is above {TOO_GOOD_ACCURACY:.0%}. Treat this as a leak until proven otherwise.")
    return BacktestResult(first, last, settings, scored, summary, by_season, by_type, cal, warnings)


def shuffle_the_future(games: pd.DataFrame, settings: EloSettings, cutoff_date: str, seed: int = 0,
                       model=run_elo) -> int:
    """Scramble every result on or after `cutoff_date` and re-run the model.

    Forecasts for games up to and including the cutoff date must not change: none of them
    is allowed to know those results. Returns how many forecasts changed (0 = pass).
    """
    rng = random.Random(seed)
    scrambled = games.copy()
    future = (scrambled["game_date"] >= cutoff_date) & (scrambled["status"] == "final")
    pts = list(zip(scrambled.loc[future, "home_pts"], scrambled.loc[future, "away_pts"]))
    rng.shuffle(pts)
    pts = [(a, h) if rng.random() < 0.5 else (h, a) for h, a in pts]  # also flip winners
    if pts:
        scrambled.loc[future, ["home_pts", "away_pts"]] = pts

    before = model(games, settings).predictions
    after = model(scrambled, settings).predictions
    keep = before["game_date"] <= cutoff_date
    cols = ["home_prob", "home_margin"]
    a = before.loc[keep].set_index("game_id")[cols]
    b = after.set_index("game_id").loc[a.index, cols]
    return int((a - b).abs().gt(1e-12).any(axis=1).sum())


def log_experiment(path: Path, result: BacktestResult, note: str = "") -> None:
    """Append one row per run to reports/experiments.csv, so no run can be quietly dropped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    elo = result.headline("elo")
    home = result.headline("always_home")
    row = {
        "run_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "model": "elo",
        "settings": json.dumps(asdict(result.settings)),
        "seasons": f"{result.first}-{result.last}",
        "games": elo["games"],
        "accuracy": round(elo["accuracy"], 4),
        "brier": round(elo["brier"], 4),
        "log_loss": round(elo["log_loss"], 4),
        "spread_mae": round(elo["spread_mae"], 2),
        "calibration_gap": round(calibration_gap(result.calibration), 4),
        "home_accuracy": round(home["accuracy"], 4),
        "home_brier": round(home["brier"], 4),
        "note": note,
    }
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def tune_elo(games: pd.DataFrame, base: EloSettings, splits: Splits,
             k_values=(15, 20, 25, 30), home_values=(50, 60, 70, 80, 90, 100),
             regression_values=(0.25, 0.33, 0.5), learning_values=(0.0,), on_step=None) -> pd.DataFrame:
    """Try every combination on the tuning seasons only and rank them by Brier score."""
    first, last = splits.tune
    rows = []
    combos = [(k, h, r, lr) for k in k_values for h in home_values for r in regression_values
              for lr in learning_values]
    for i, (k, h, r, lr) in enumerate(combos):
        settings = EloSettings(base.initial, k, h, r, base.points_per_elo, lr)
        result = backtest_elo(games, settings, first, last)
        elo = result.headline("elo")
        rows.append({"k": k, "home_court": h, "season_regression": r, "home_court_learning": lr,
                     "brier": elo["brier"],
                     "log_loss": elo["log_loss"], "accuracy": elo["accuracy"]})
        if on_step:
            on_step(i, len(combos))
    return pd.DataFrame(rows).sort_values("brier").reset_index(drop=True)


def best_points_per_elo(result: BacktestResult) -> float:
    """The Elo-to-points conversion that best fits actual margins (least squares through 0).

    Example: if games with a 280-point Elo gap were won by 10 points on average, the
    divisor is 28.
    """
    gap = result.games["home_margin"] * result.settings.points_per_elo
    margin = result.games["actual_margin"]
    return float((gap * gap).sum() / (gap * margin).sum())
