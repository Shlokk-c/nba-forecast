"""The no-peeking rule: a forecast for a game on date D may only use results from before D.

These tests are the guard rails from PLAN.md section 2. The last two prove the guard
rails have teeth: a model that cheats gets caught.
"""

import pandas as pd
import pytest
from conftest import synthetic_games

from nbaforecast.config import EloSettings
from nbaforecast.eval.backtest import shuffle_the_future
from nbaforecast.models.elo import EloRun, PeekingError, check_no_peeking, run_elo

SETTINGS = EloSettings(1500, 20, 80, 0.33, 26.8, home_court_learning=0.5)


def test_every_forecast_uses_only_earlier_dates():
    preds = run_elo(synthetic_games(), SETTINGS).predictions
    used = preds["data_through"].dropna()
    assert (used < preds.loc[used.index, "game_date"]).all()


@pytest.mark.parametrize("cutoff", ["2022-10-20", "2022-11-05", "2023-10-20", "2023-11-10"])
def test_scrambling_the_future_changes_no_past_forecast(cutoff):
    # Results on and after the cutoff are shuffled and flipped; earlier forecasts, and the
    # forecasts for the cutoff day itself, must not move at all.
    assert shuffle_the_future(synthetic_games(), SETTINGS, cutoff) == 0


def test_same_day_results_are_not_used():
    games = synthetic_games(days=3)
    first_day = games["game_date"].min()
    preds = run_elo(games, SETTINGS).predictions
    assert preds.loc[preds["game_date"] == first_day, "data_through"].isna().all()


def leaky_model(games, settings):
    """A cheating model: rates teams by their average margin over the WHOLE dataset,
    including games that haven't happened yet. This is the bug from the obstacle story."""
    margins = pd.concat([
        pd.DataFrame({"team": games.home_team_id, "m": games.home_pts - games.away_pts}),
        pd.DataFrame({"team": games.away_team_id, "m": games.away_pts - games.home_pts}),
    ]).groupby("team").m.mean()
    preds = games.copy()
    preds["home_margin"] = preds.home_team_id.map(margins) - preds.away_team_id.map(margins)
    preds["home_prob"] = 1 / (1 + 10 ** (-preds["home_margin"] / 15))
    return EloRun(preds, {}, None, 0.0)


def test_shuffle_test_catches_a_model_that_peeks():
    assert shuffle_the_future(synthetic_games(), SETTINGS, "2023-10-20", model=leaky_model) > 0


def test_date_check_catches_a_forecast_dated_after_its_data():
    preds = run_elo(synthetic_games(days=5), SETTINGS).predictions
    preds.loc[preds.index[-1], "data_through"] = preds["game_date"].iloc[-1]
    with pytest.raises(PeekingError):
        check_no_peeking(preds)
