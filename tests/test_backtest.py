import pandas as pd
import pytest
from conftest import synthetic_games

from nbaforecast.config import EloSettings, Splits
from nbaforecast.eval.backtest import (
    LockedSeasonsError, backtest_elo, check_seasons_allowed, home_benchmark_probs, log_experiment,
)
from nbaforecast.eval.metrics import calibration, calibration_gap, score

SETTINGS = EloSettings(1500, 20, 80, 0.33, 26.8, home_court_learning=0.5)


def test_coin_flip_scores_match_the_textbook():
    s = score(pd.Series([0.5] * 4), pd.Series([1, 0, 1, 0]))
    assert s["brier"] == 0.25
    assert s["log_loss"] == pytest.approx(0.6931, abs=1e-4)


def test_brier_example_from_the_docs():
    assert score(pd.Series([0.8]), pd.Series([1]))["brier"] == pytest.approx(0.04)
    assert score(pd.Series([0.8]), pd.Series([0]))["brier"] == pytest.approx(0.64)


def test_calibration_reads_from_the_favorites_side():
    # 30% on the home team is a 70% call on the away team.
    table = calibration(pd.Series([0.3, 0.72, 0.71, 0.74]), pd.Series([0, 1, 1, 0]))
    assert list(table["bin"]) == [0.70]
    assert table["actual"].iloc[0] == 0.75
    assert calibration_gap(table) == pytest.approx(abs(table["predicted"].iloc[0] - 0.75))


def test_test_seasons_are_locked():
    splits = Splits()
    check_seasons_allowed(2019, 2023, splits, final_test=False)
    with pytest.raises(LockedSeasonsError):
        check_seasons_allowed(2019, 2024, splits, final_test=False)
    check_seasons_allowed(2024, 2026, splits, final_test=True)


def test_home_benchmark_uses_only_earlier_seasons():
    games = synthetic_games(seasons=(2021, 2022, 2023))
    preds = games.assign(home_pts=games.home_pts, away_pts=games.away_pts)
    probs = home_benchmark_probs(preds)
    first = preds["season"] == 2021
    assert (probs[first] == 0.5).all()  # nothing earlier to learn from
    rate_2021 = (preds.loc[first, "home_pts"] > preds.loc[first, "away_pts"]).mean()
    assert probs[preds["season"] == 2022].iloc[0] == pytest.approx(rate_2021)


def test_elo_beats_coin_flip_on_a_league_with_real_differences():
    games = synthetic_games(seasons=(2020, 2021, 2022), days=80, seed=5)
    result = backtest_elo(games, SETTINGS, 2021, 2022)
    s = result.summary.set_index("model")
    assert s.loc["elo", "brier"] < s.loc["coin_flip", "brier"]
    assert set(result.games["season"]) == {2021, 2022}


def test_every_run_is_appended_to_the_experiment_log(tmp_path):
    games = synthetic_games()
    result = backtest_elo(games, SETTINGS, 2023, 2023)
    log = tmp_path / "experiments.csv"
    log_experiment(log, result, "first")
    log_experiment(log, result, "second")
    rows = pd.read_csv(log)
    assert list(rows["note"]) == ["first", "second"]
    assert rows["seasons"].iloc[0] == "2023-2023"
