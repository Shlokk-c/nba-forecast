"""Walk-forward backtest: replay history and score the forecast made before each game.

Elo is walk-forward by construction (run_elo predicts each date before applying it), so
the backtest is: run the model over every game since 2004, keep the forecasts for the
seasons being tested, and score them against two benchmarks:

    always home   pick the home team every time, with the home-win rate of the previous
                  three seasons as its probability (neutral sites get 50%)
    coin flip     50% on everything: Brier 0.25, log loss 0.693

The test seasons (2024-2026) are locked: the backtest refuses them unless asked for the
final test explicitly, so nothing gets tuned against them by accident.

margin2, the challenger, is scored the same way (backtest_margin2), but never on the test
seasons, final test or not (check_margin2_seasons_allowed): its one-time test-season check
is run only when the user asks for it, and whether it replaces margin is decided in the live
prediction log. Its no-peeking check deletes every result from a cutoff on and rebuilds
everything (truncation_check_margin2; truncation_passed reads the verdict).
"""

import csv
import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nbaforecast.config import EloSettings, Margin2Settings, Splits
from nbaforecast.eval.metrics import TOO_GOOD_ACCURACY, calibration, calibration_gap, score, spread_mae
from nbaforecast.models.elo import run_elo, win_probability
from nbaforecast.models.margin import FIRST_TRAIN_SEASON, MarginSettings, run_margin
from nbaforecast.models.margin2 import run_margin2

HOME_BENCHMARK_SEASONS = 3
RESULT_COLUMNS = ["status", "home_pts", "away_pts"]   # a game's own result, unknown until it is played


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


def check_margin2_seasons_allowed(last: int, splits: Splits, final_test: bool) -> None:
    """margin2 is never scored on the test seasons from here, with --final-test or without:
    its one-time test-season check is only run when the user asks for it, and the switch to
    margin2 is decided in the live prediction log. Use it before check_seasons_allowed."""
    if final_test or last >= splits.test[0]:
        raise LockedSeasonsError(
            f"margin2 is never backtested on the test seasons ({splits.test[0]}-{splits.test[1]}) from here, and "
            f"--final-test is not for it: its one-time test-season check is only run when you ask for it, and the "
            f"switch to margin2 is decided in the live prediction log (`nba log`). Use seasons up to "
            f"{splits.test[0] - 1} (validation is {splits.validate[0]}-{splits.validate[1]}).")


def truncation_passed(check: dict) -> bool:
    """A truncation_check_margin2 result passes when no forecast on or before the cutoff
    changed and some later one did (the positive control: the check can see a change)."""
    return check["changed"] == 0 and check["later_changed"] > 0


@dataclass
class BacktestResult:
    first: int
    last: int
    settings: object                    # the settings of the model being tested
    games: pd.DataFrame                 # every scored game with every forecast and the result
    summary: pd.DataFrame               # one row per model (the tested model first)
    by_season: pd.DataFrame
    by_type: pd.DataFrame
    calibration: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    model: str = "elo"
    vegas: pd.DataFrame | None = None   # the model vs Vegas on games that have a line

    def headline(self, model: str | None = None) -> dict:
        return self.summary.set_index("model").loc[model or self.model].to_dict()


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


def evaluate(preds: pd.DataFrame, first: int, last: int, model: str, settings,
             all_games: pd.DataFrame, elo_preds: pd.DataFrame | None = None,
             game_types: tuple[str, ...] | None = None) -> BacktestResult:
    """Score `preds` on the finished games of seasons first..last, next to the benchmarks.

    `all_games` (every game, all seasons) feeds the always-home benchmark. When `elo_preds`
    is given, Elo is scored on exactly the same games as an extra benchmark.
    """
    bench = all_games[["game_id"]].assign(home_benchmark=home_benchmark_probs(all_games).values)
    scored = preds[(preds["status"] == "final") & preds["season"].between(first, last)].copy()
    if game_types:
        scored = scored[scored["game_type"].isin(game_types)]
    scored = scored.merge(bench, on="game_id", how="left")
    if elo_preds is not None:
        scored = scored.merge(elo_preds[["game_id", "home_prob", "home_margin"]].rename(
            columns={"home_prob": "elo_prob", "home_margin": "elo_margin"}), on="game_id", how="left")
    scored["home_won"] = (scored["home_pts"] > scored["away_pts"]).astype(int)
    scored["actual_margin"] = scored["home_pts"] - scored["away_pts"]

    def summarize(df: pd.DataFrame) -> list[dict]:
        rows = [{"model": model, **score(df["home_prob"], df["home_won"]),
                 "spread_mae": spread_mae(df["home_margin"], df["actual_margin"])}]
        if elo_preds is not None:
            rows.append({"model": "elo", **score(df["elo_prob"], df["home_won"]),
                         "spread_mae": spread_mae(df["elo_margin"], df["actual_margin"])})
        rows.append({"model": "always_home", **score(df["home_benchmark"], df["home_won"]), "spread_mae": float("nan")})
        coin = {"model": "coin_flip", **score(pd.Series(0.5, index=df.index), df["home_won"]), "spread_mae": float("nan")}
        coin["accuracy"] = float("nan")  # a coin flip has no favorite
        return rows + [coin]

    def season_row(season, df):
        rows = {r["model"]: r for r in summarize(df)}
        out = {"season": season, "games": len(df), "accuracy": rows[model]["accuracy"], "brier": rows[model]["brier"],
               "home_accuracy": rows["always_home"]["accuracy"], "home_brier": rows["always_home"]["brier"]}
        out["elo_brier"] = rows["elo"]["brier"] if "elo" in rows and model != "elo" else float("nan")
        return out

    summary = pd.DataFrame(summarize(scored))
    by_season = pd.DataFrame([season_row(s, df) for s, df in scored.groupby("season")])
    by_type = pd.DataFrame([{"game_type": t, **summarize(df)[0]} for t, df in scored.groupby("game_type")])
    cal = calibration(scored["home_prob"], scored["home_won"])

    warnings = []
    acc = summary.loc[summary["model"] == model, "accuracy"].item()
    if acc > TOO_GOOD_ACCURACY:
        warnings.append(f"Accuracy {acc:.1%} is above {TOO_GOOD_ACCURACY:.0%}. Treat this as a leak until proven otherwise.")
    return BacktestResult(first, last, settings, scored, summary, by_season, by_type, cal, warnings, model)


def add_vegas(result: BacktestResult, odds: pd.DataFrame | None) -> BacktestResult:
    """When lines were imported, score the model and Vegas on the games that have one."""
    if odds is None or odds.empty:
        return result
    g = result.games.merge(odds, on="game_id", how="inner")
    if g.empty:
        return result
    rows = [{"model": result.model, **score(g["home_prob"], g["home_won"]),
             "spread_mae": spread_mae(g["home_margin"], g["actual_margin"])},
            {"model": "vegas", **score(g["vegas_prob"], g["home_won"]),
             "spread_mae": spread_mae(-g["home_spread"], g["actual_margin"])}]
    result.vegas = pd.DataFrame(rows)
    return result


def backtest_elo(games: pd.DataFrame, settings: EloSettings, first: int, last: int,
                 game_types: tuple[str, ...] | None = None) -> BacktestResult:
    preds = run_elo(games, settings).predictions
    return evaluate(preds, first, last, "elo", settings, preds, game_types=game_types)


def backtest_margin(features: pd.DataFrame, settings: MarginSettings, first: int, last: int,
                    elo_settings: EloSettings, game_types: tuple[str, ...] | None = None) -> BacktestResult:
    """Score the margin model, with Elo (built into `features`) as an extra benchmark."""
    preds = run_margin(features, settings, (first, last)).predictions
    return evaluate(preds, first, last, "margin", settings, features, elo_preds=_elo_benchmark(features, elo_settings),
                    game_types=game_types)


def backtest_margin2(features: pd.DataFrame, settings: Margin2Settings, first: int, last: int,
                     elo_settings: EloSettings, game_types: tuple[str, ...] | None = None) -> BacktestResult:
    """Score margin2 the same way. `features` needs margin2's inputs (build_features(..., margin2=...)).
    Checking that the seasons are allowed (check_margin2_seasons_allowed, then check_seasons_allowed)
    is the caller's job, as for margin. Seasons with no margin2 forecast of a finished game to
    score (too few seasons before them to train on) are a ValueError."""
    preds = run_margin2(features, settings, (first, last)).predictions
    if preds.empty or not ((preds["status"] == "final") & preds["season"].between(first, last)).any():
        raise ValueError(f"margin2 has no forecast of a finished game in {first}-{last} to score: it needs "
                         f"finished seasons before those to train on")
    return evaluate(preds, first, last, "margin2", settings, features, elo_preds=_elo_benchmark(features, elo_settings),
                    game_types=game_types)


def _elo_benchmark(features: pd.DataFrame, elo_settings: EloSettings) -> pd.DataFrame:
    """Elo's forecasts, rebuilt from the feature table: its margin in points and its win chance."""
    margin = features["elo_diff"] + features["home_court"]
    return features[["game_id"]].assign(
        home_margin=margin, home_prob=[win_probability(m * elo_settings.points_per_elo) for m in margin])


def scramble_future(games: pd.DataFrame, cutoff_date: str, seed: int = 0,
                    team_box: pd.DataFrame | None = None, player_box: pd.DataFrame | None = None):
    """Shuffle and randomly flip every result on or after `cutoff_date`.

    Box scores of those games are shuffled among themselves too (team and player), so
    inputs built from box scores (shooting, turnovers, player value) get scrambled as well.
    Returns (games, team_box, player_box).
    """
    rng = random.Random(seed)
    scrambled = games.copy()
    future = (scrambled["game_date"] >= cutoff_date) & (scrambled["status"] == "final")
    pts = list(zip(scrambled.loc[future, "home_pts"], scrambled.loc[future, "away_pts"]))
    rng.shuffle(pts)
    pts = [(a, h) if rng.random() < 0.5 else (h, a) for h, a in pts]  # also flip winners
    if pts:
        scrambled.loc[future, ["home_pts", "away_pts"]] = pts
    future_ids = set(scrambled.loc[future, "game_id"])

    def shuffle_rows(box, keys):
        if box is None:
            return None
        box = box.copy()
        rows = box.index[box["game_id"].isin(future_ids)]
        stats = [c for c in box.columns if c not in keys]
        order = list(rows)
        rng.shuffle(order)
        box.loc[rows, stats] = box.loc[order, stats].to_numpy()
        return box

    return scrambled, shuffle_rows(team_box, ("game_id", "team_id")), \
        shuffle_rows(player_box, ("game_id", "team_id", "player_id"))


def _changed(before: pd.DataFrame, after: pd.DataFrame, cutoff_date: str) -> int:
    keep = before["game_date"] <= cutoff_date
    cols = ["home_prob", "home_margin"]
    a = before.loc[keep].set_index("game_id")[cols]
    b = after.set_index("game_id").loc[a.index, cols]
    return int((a - b).abs().gt(1e-9).any(axis=1).sum())


def shuffle_the_future(games: pd.DataFrame, settings: EloSettings, cutoff_date: str, seed: int = 0,
                       model=run_elo) -> int:
    """Scramble every result on or after `cutoff_date` and re-run the model.

    Forecasts for games up to and including the cutoff date must not change: none of them
    is allowed to know those results. Returns how many forecasts changed (0 = pass).
    """
    scrambled, _, _ = scramble_future(games, cutoff_date, seed)
    return _changed(model(games, settings).predictions, model(scrambled, settings).predictions, cutoff_date)


def shuffle_the_future_margin(games: pd.DataFrame, team_box: pd.DataFrame, arenas: pd.DataFrame,
                              elo_settings: EloSettings, settings: MarginSettings, cutoff_date: str,
                              seed: int = 0, player_box: pd.DataFrame | None = None,
                              injury_reports: pd.DataFrame | None = None) -> int:
    """The same check for the margin model: every input is rebuilt from scrambled data.

    Injury reports are published before tip-off, so they are inputs, not results, and
    stay as they were.
    """
    from nbaforecast.features.build import build_features

    scrambled, box, pbox = scramble_future(games, cutoff_date, seed, team_box, player_box)
    before = run_margin(build_features(games, team_box, arenas, elo_settings, None, player_box, injury_reports),
                        settings).predictions
    after = run_margin(build_features(scrambled, box, arenas, elo_settings, None, pbox, injury_reports),
                       settings).predictions
    return _changed(before, after, cutoff_date)


def truncate_future(games: pd.DataFrame, team_box: pd.DataFrame, player_box: pd.DataFrame, cutoff_date: str):
    """The tables as they stood before `cutoff_date`: every game on or after it not played
    yet (status scheduled, no scores or overtimes) and its box scores gone. Injury reports
    are published before tip-off, so they stay. Returns (games, team_box, player_box)."""
    later = games["game_date"] >= cutoff_date
    cut = games.copy()
    cut.loc[later, "status"] = "scheduled"
    cut.loc[later, ["home_pts", "away_pts", "overtime_periods"]] = None
    gone = set(games.loc[later, "game_id"])
    return cut, team_box[~team_box["game_id"].isin(gone)], player_box[~player_box["game_id"].isin(gone)]


def truncation_check_margin2(games: pd.DataFrame, team_box: pd.DataFrame, player_box: pd.DataFrame,
                             injury_reports: pd.DataFrame | None, arenas: pd.DataFrame, team_seasons: pd.DataFrame,
                             elo_settings: EloSettings, settings: Margin2Settings, cutoff_date: str,
                             player_names: dict[int, str] | None = None, tolerance: float = 1e-9) -> dict:
    """The no-peeking check for margin2: delete every result from `cutoff_date` on, rebuild
    every input, and forecast every season up to the cutoff's again.

    No forecast dated on or before the cutoff, in any season, may change in any column but
    the game's own result: numbers by more than `tolerance` (player ratings number players
    by id, so a shorter player list can move values by about 1e-14), anything else (the
    missing lists, data_through) at all. Later forecasts of the cutoff's season are the
    positive control: most of their home_prob or home_margin should move, since they lost
    results they were entitled to. A pass is changed 0 with later_changed above 0.

    Returns checked (forecasts on or before the cutoff), changed (how many of them moved),
    changed_columns (the columns that moved there), max_diff (the largest move of a number
    there), later_games and later_changed. A cutoff with nothing to check is a ValueError.
    """
    from nbaforecast.features.build import build_features

    if not ((games["game_date"] <= cutoff_date).any() and (games["game_date"] >= cutoff_date).any()):
        raise ValueError(f"nothing to check at {cutoff_date}: it needs games before it and games from it on")
    season = int(games.loc[games["game_date"] >= cutoff_date, "season"].min())

    def forecasts(g: pd.DataFrame, tb: pd.DataFrame, pb: pd.DataFrame) -> pd.DataFrame:
        features = build_features(g, tb, arenas, elo_settings, None, pb, injury_reports, player_names,
                                  team_seasons, settings)
        predictions = run_margin2(features, settings, (FIRST_TRAIN_SEASON + 1, season)).predictions
        if predictions.empty or not (predictions["game_date"] <= cutoff_date).any():
            raise ValueError(f"nothing to check at {cutoff_date}: no margin2 forecast is dated on or before it")
        return predictions.set_index("game_id")

    full = forecasts(games, team_box, player_box)
    cut = forecasts(*truncate_future(games, team_box, player_box, cutoff_date)).reindex(full.index)
    before = full["game_date"] <= cutoff_date
    columns = [c for c in full.columns if c not in RESULT_COLUMNS]
    moved = pd.DataFrame({c: _moved(full[c], cut[c], tolerance) for c in columns})
    numbers = [c for c in columns if pd.api.types.is_numeric_dtype(full[c])]
    diffs = (full.loc[before, numbers].astype(float) - cut.loc[before, numbers].astype(float)).abs()
    return {"checked": int(before.sum()), "changed": int(moved[before].any(axis=1).sum()),
            "changed_columns": [c for c in columns if moved.loc[before, c].any()],
            "max_diff": float(diffs.max().max()),
            "later_games": int((~before).sum()),
            "later_changed": int(moved.loc[~before, ["home_prob", "home_margin"]].any(axis=1).sum())}


def _moved(old: pd.Series, new: pd.Series, tolerance: float) -> pd.Series:
    """Per row, whether a value changed: a number by more than `tolerance`, anything else at
    all. A value on one side only is a change; no value on either side is not."""
    old_gap, new_gap = old.isna(), new.isna()
    if pd.api.types.is_numeric_dtype(old) and pd.api.types.is_numeric_dtype(new):
        differ = (old.astype(float) - new.astype(float)).abs() > tolerance
    else:
        differ = old.astype(object) != new.astype(object)
    return (old_gap != new_gap) | (differ & ~old_gap & ~new_gap)


def log_experiment(path: Path, result: BacktestResult, note: str = "") -> None:
    """Append one row per run to reports/experiments.csv, so no run can be quietly dropped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    elo = result.headline()
    home = result.headline("always_home")
    row = {
        "run_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "model": result.model,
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
