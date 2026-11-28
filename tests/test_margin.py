import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_arenas, synthetic_games, synthetic_team_box, with_home_cities

from nbaforecast.config import EloSettings, MarginSettings
from nbaforecast.eval.backtest import shuffle_the_future_margin
from nbaforecast.features.build import build_features
from nbaforecast.models.margin import fit_ridge, fit_win_sigma, normal_cdf, reasons, run_margin

ELO = EloSettings(1500, 20, 80, 0.33, 26.8, 0.5)
SETTINGS = MarginSettings(groups=("home", "strength", "form", "rest", "elo"), train_seasons=3)


def test_plan_example_plus_five_is_65_percent():
    assert normal_cdf(np.array([5 / 12.5]))[0] == pytest.approx(0.655, abs=0.001)


def test_ridge_recovers_known_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5000, 2))
    y = 2.0 * x[:, 0] - 3.0 * x[:, 1] + rng.normal(scale=1.0, size=5000)
    w = fit_ridge(x, y, ridge=1.0)
    assert w == pytest.approx([2.0, -3.0], abs=0.05)


def test_win_sigma_is_recovered_from_wins_and_losses():
    rng = np.random.default_rng(1)
    predicted = rng.normal(0, 6, size=20000)
    actual = predicted + rng.normal(0, 11, size=20000)
    assert fit_win_sigma(predicted, (actual > 0).astype(float)) == pytest.approx(11, abs=0.5)


def data(**kw):
    games = synthetic_games(**kw)
    arenas = synthetic_arenas(games)
    games = with_home_cities(games, arenas)
    return games, synthetic_team_box(games), arenas


@pytest.fixture(scope="module")
def league():
    return data(seasons=(2004, 2005, 2006, 2007, 2008), teams=10, days=120, seed=2)


def test_each_season_is_fit_only_on_earlier_seasons(league):
    run = run_margin(build_features(*league, ELO), SETTINGS)
    assert run.fits
    for fit in run.fits:
        assert fit.train_first >= 2005 and fit.train_first < fit.season
    assert set(run.predictions["season"]) == {f.season for f in run.fits}


def test_reasons_add_up_to_the_margin(league):
    preds = run_margin(build_features(*league, ELO), SETTINGS).predictions
    row = preds.iloc[-1]
    assert sum(v for _, v in reasons(row, SETTINGS.groups)) == pytest.approx(abs(row.home_margin), abs=0.3)
    contrib = preds[[f"c_{g}" for g in SETTINGS.groups]].sum(axis=1)
    assert np.allclose(contrib, preds["home_margin"])


def test_margin_model_beats_a_coin_flip(league):
    preds = run_margin(build_features(*league, ELO), SETTINGS).predictions
    won = (preds.home_pts > preds.away_pts).astype(int)
    assert ((preds.home_prob - won) ** 2).mean() < 0.25


@pytest.mark.parametrize("cutoff", ["2007-11-15", "2008-12-01"])
def test_scrambling_the_future_changes_no_past_margin_forecast(league, cutoff):
    # Every input (strength, box-score factors, form, Elo) is rebuilt from scrambled data.
    assert shuffle_the_future_margin(*league, ELO, SETTINGS, cutoff) == 0


def test_margin_forecasts_record_only_earlier_data(league):
    preds = run_margin(build_features(*league, ELO), SETTINGS).predictions
    used = preds["data_through"].dropna()
    assert (used < preds.loc[used.index, "game_date"]).all()
