import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from nbaforecast.models.stack import CONTRIBUTIONS, StackSettings, approx_normal_cdf, fit_sigma, run_stack

PARTS = list(CONTRIBUTIONS.values())


def stack_inputs(seasons=range(2014, 2022), games=360, first_noise=2.0, fast_noise=4.0, neutral_share=0.05, seed=0):
    """A fake league's first-level forecasts, Elo features and ensemble components.

    Every game has a hidden true edge for the home team; each input is that edge plus its
    own noise, and the final margin adds 12 points of luck. Twelve teams play six games a
    day, so every team's games played go up by one a day. About `neutral_share` of the games
    are at a neutral site.
    """
    rng = np.random.default_rng(seed)
    first, feats, comps = [], [], []
    for season in seasons:
        for i in range(games):
            gid, day = f"{season}{i:04d}", (date(season, 10, 25) + timedelta(days=i // 6)).isoformat()
            neutral = int(rng.random() < neutral_share)
            edge = rng.normal(0, 5) + 2.5 * (1 - neutral)
            margin = round(edge + rng.normal(0, 12)) or 1
            m = edge + rng.normal(0, first_noise)
            first.append({"game_id": gid, "season": season, "game_date": day, "status": "final",
                          "neutral_site": neutral, "home_pts": 100.0 + max(margin, 0),
                          "away_pts": 100.0 + max(-margin, 0), "home_margin": m, "sigma": 11.0,
                          "home_prob": 0.5 * (1 + math.erf(m / 11 / math.sqrt(2)))})
            feats.append({"game_id": gid, "elo_diff": edge - 2.5 * (1 - neutral) + rng.normal(0, 3),
                          "home_court": 2.6 * (1 - neutral)})
            comps.append({"game_id": gid, "gp_home": i // 6, "gp_away": i // 6,
                          "pbox_home": 15 + edge / 4 + rng.normal(0, 1), "pbox_away": 15.0,
                          "ppm_home": edge / 2 + rng.normal(0, 2), "ppm_away": 0.0,
                          "f_margin": edge + rng.normal(0, fast_noise)})
    return pd.DataFrame(first), pd.DataFrame(feats), pd.DataFrame(comps)


def with_first_level(predictions, first_level):
    return predictions.merge(first_level[["game_id", "home_margin", "home_prob", "sigma"]], on="game_id",
                             suffixes=("", "_first"))


def test_with_no_training_history_the_stack_returns_the_first_level():
    first_level, features, components = stack_inputs(seasons=[2015, 2016])
    run = run_stack(first_level, features, components)
    opening = with_first_level(run.predictions[run.predictions["season"] == 2015], first_level)
    assert len(opening) == 360
    for column in ("home_margin", "home_prob", "sigma"):
        assert (opening[column] == opening[f"{column}_first"]).all()
    assert (opening["a_e"] == 1.0).all() and (opening[PARTS] == 0.0).all().all()
    assert [f.season for f in run.fits] == [2016]


def test_with_an_enormous_ridge_the_stack_keeps_the_first_level_margin():
    first_level, features, components = stack_inputs()
    run = run_stack(first_level, features, components, StackSettings(prior_games=1e15))
    for fit in run.fits:
        assert fit.weights == pytest.approx({name: float(name == "m_margin") for name in fit.weights}, abs=1e-9)
    p = with_first_level(run.predictions, first_level)
    np.testing.assert_allclose(p["home_margin"], p["home_margin_first"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(p["a_e"], 1.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(p[PARTS], 0.0, rtol=0, atol=1e-8)
    # sigma is still fit on the training games: the win chance is the first-level margin over that sigma.
    stacked = p[p["season"] > 2014]
    np.testing.assert_allclose(stacked["home_prob"], approx_normal_cdf(stacked["home_margin_first"] / stacked["sigma"]),
                               rtol=0, atol=1e-9)


def test_weights_for_a_season_ignore_that_season_and_later():
    first_level, features, components = stack_inputs()
    season = 2019
    rng = np.random.default_rng(1)
    later = (first_level["season"] >= season).to_numpy()
    n = int(later.sum())
    scrambled = first_level.copy()
    scrambled.loc[later, "home_margin"] = rng.normal(0, 8, n)
    scrambled.loc[later, "home_prob"] = rng.random(n)
    scrambled.loc[later, "home_pts"] = 100.0 + rng.integers(0, 30, n)
    scrambled.loc[later, "away_pts"] = 100.0 + rng.integers(0, 30, n)
    noisy = components.copy()
    noisy.loc[later, ["pbox_home", "ppm_home", "f_margin"]] = rng.normal(0, 8, (n, 3))

    before = run_stack(first_level, features, components)
    after = run_stack(scrambled, features, noisy)
    fits_before, fits_after = {f.season: f for f in before.fits}, {f.season: f for f in after.fits}
    assert fits_after[season] == fits_before[season]
    last_season = [run.predictions[run.predictions["season"] == season - 1].reset_index(drop=True)
                   for run in (before, after)]
    pd.testing.assert_frame_equal(last_season[0], last_season[1], check_exact=True)
    # Positive control: the next season's fit learns from the scrambled games.
    nxt = season + 1
    assert max(abs(fits_after[nxt].weights[k] - fits_before[nxt].weights[k]) for k in fits_before[nxt].weights) > 0.05


def test_each_season_is_fit_on_up_to_six_earlier_seasons():
    first_level, features, components = stack_inputs()
    run = run_stack(first_level, features, components)
    assert [(f.season, f.train_games) for f in run.fits] == [(s, 360 * min(s - 2014, 6)) for s in range(2015, 2022)]
    # Forecasting only the last two seasons still trains on the ones before.
    tail = run_stack(first_level, features, components, seasons=(2020, 2021))
    assert tail.fits == run.fits[-2:]
    expected = run.predictions[run.predictions["season"] >= 2020].reset_index(drop=True)
    pd.testing.assert_frame_equal(tail.predictions, expected, check_exact=True)
    # The six is a setting.
    three = run_stack(first_level, features, components, StackSettings(train_seasons=3))
    assert [f.train_games for f in three.fits] == [360 * min(s - 2014, 3) for s in range(2015, 2022)]


def test_the_parts_add_up_to_the_margin():
    first_level, features, components = stack_inputs()
    run = run_stack(first_level, features, components)
    p = with_first_level(run.predictions, first_level)
    total = p["a_e"] * p["home_margin_first"]
    for part in PARTS:
        total = total + p[part]
    np.testing.assert_allclose(total, p["home_margin"], rtol=0, atol=1e-9)
    # Each part is (w + w_early x e) x its input, with the season's fitted weights.
    fit = run.fits[-1]
    rows = (p[p["season"] == fit.season].merge(first_level[["game_id", "neutral_site"]], on="game_id")
            .merge(features, on="game_id").merge(components, on="game_id"))

    def times(name):
        return fit.weights[name] + fit.weights[f"{name}_early"] * rows["early_e"]

    np.testing.assert_allclose(rows["a_e"], times("m_margin"))
    np.testing.assert_allclose(rows["s_elo"], times("e_margin") * (rows["elo_diff"] + rows["home_court"]))
    np.testing.assert_allclose(rows["s_pbox"], times("pbox_diff") * (rows["pbox_home"] - rows["pbox_away"]))
    np.testing.assert_allclose(rows["s_ppm"], times("ppm_diff") * (rows["ppm_home"] - rows["ppm_away"]))
    np.testing.assert_allclose(rows["s_fast"], times("f_margin") * rows["f_margin"])
    np.testing.assert_allclose(rows["s_home"], times("home_flag") * (1 - rows["neutral_site"]))
    np.testing.assert_allclose(rows["home_prob"], approx_normal_cdf(rows["home_margin"] / fit.sigma))


def test_early_season_weight_is_one_minus_games_played_over_30():
    first_level, features, components = stack_inputs(seasons=[2016, 2017])
    played = [(0, 0), (15, 15), (10, 20), (29, 31), (45, 15), (60, 70), (3, 0)]
    expected = [1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.95]   # max(0, 1 - average of the two / 30)
    opening = first_level.index[first_level["season"] == 2017][:len(played)]
    components.loc[opening, ["gp_home", "gp_away"]] = np.array(played)
    run = run_stack(first_level, features, components)
    rows = run.predictions.set_index("game_id").loc[first_level.loc[opening, "game_id"]]
    np.testing.assert_allclose(rows["early_e"], expected)
    w = run.fits[-1].weights
    np.testing.assert_allclose(rows["a_e"], w["m_margin"] + w["m_margin_early"] * np.array(expected))
    # The 30 is a setting: with 10, e is already 0 once the two teams average 10 games.
    ten = run_stack(first_level, features, components, StackSettings(early_games=10)).predictions
    np.testing.assert_allclose(ten.set_index("game_id").loc[rows.index, "early_e"], [1.0, 0, 0, 0, 0, 0, 0.85])


def test_the_stack_leans_on_an_input_that_knows_more():
    # The same league twice: once the fast rating nearly sees each game's true edge, once it is noise.
    sharp = run_stack(*stack_inputs(first_noise=4.0, fast_noise=1.0)).fits[-1].weights
    useless = run_stack(*stack_inputs(first_noise=4.0, fast_noise=20.0)).fits[-1].weights
    assert sharp["f_margin"] > 0.2 and abs(useless["f_margin"]) < 0.05
    assert sharp["m_margin"] < useless["m_margin"]


def test_approx_normal_cdf_is_within_1_5e_7_of_the_exact_one():
    x = np.linspace(-8, 8, 20001)
    exact = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    assert np.abs(approx_normal_cdf(x) - exact).max() < 1.5e-7
    assert approx_normal_cdf(5 / 12.5) == pytest.approx(0.655, abs=0.001)   # home by 5, sigma 12.5


def test_the_pull_toward_first_level_only_counts_as_476_games():
    # One input, every game past the 30th (e = 0), first-level margins averaging 0 over the
    # training games: the weight is the least-squares weight averaged with 1, the prior
    # counting as 100 / 0.21 = 476 games.
    first_level, features, components = stack_inputs(seasons=[2016, 2017])
    components[["gp_home", "gp_away"]] = 40
    train = first_level["season"] == 2016
    m = first_level.loc[train, "home_margin"] - first_level.loc[train, "home_margin"].mean()
    first_level.loc[train, "home_margin"] = m
    fit = run_stack(first_level, features, components, StackSettings(inputs=("m_margin",))).fits[0]
    margin = (first_level["home_pts"] - first_level["away_pts"])[train]
    least_squares, games, prior = (m @ margin) / (m @ m), train.sum(), 100 / 0.21
    assert fit.weights["m_margin"] == pytest.approx((games * least_squares + prior) / (games + prior), rel=1e-9)


def test_measuring_an_input_in_other_units_leaves_the_forecasts_alone():
    # Pbox in tenths of a point: its weight shrinks tenfold, and so does the pull on it, because
    # every input is scaled to the same spread before the pull applies.
    first_level, features, components = stack_inputs(seasons=[2016, 2017])
    tenths = components.assign(pbox_home=components["pbox_home"] * 10, pbox_away=components["pbox_away"] * 10)
    before, after = run_stack(first_level, features, components), run_stack(first_level, features, tenths)
    np.testing.assert_allclose(after.predictions["home_margin"], before.predictions["home_margin"], rtol=0, atol=1e-9)
    assert after.fits[0].weights["pbox_diff"] == pytest.approx(before.fits[0].weights["pbox_diff"] / 10)


def test_early_in_the_season_the_stack_trusts_a_shakier_first_level_less():
    # The first level misses by more while season-long ratings rest on few games: extra noise
    # that fades from 10 points on opening night to 0 by game 30.
    first_level, features, components = stack_inputs()
    early = np.clip(1 - components["gp_home"] / 30, 0, 1)   # both teams have always played as many games
    first_level["home_margin"] += np.random.default_rng(1).normal(0, 10, len(first_level)) * early
    p = run_stack(first_level, features, components).predictions
    stacked = p[p["season"] > 2014]
    opening_night = stacked[stacked["early_e"] == 1].groupby("season")["a_e"].first()
    from_game_30 = stacked[stacked["early_e"] == 0].groupby("season")["a_e"].first()
    assert len(opening_night) == 7 and (opening_night < from_game_30 - 0.2).all()


def test_training_seasons_without_neutral_site_games_still_get_a_stack():
    # 2004-05 to 2009-10 had no neutral-site games, so in the stack's first seasons home_flag is
    # 1 on every training game: an input with no spread to scale by.
    first_level, features, components = stack_inputs(neutral_share=0.0)
    run = run_stack(first_level, features, components)
    assert len(run.fits) == 7
    assert run.predictions[["home_margin", "home_prob", "a_e", *PARTS]].notna().all().all()


def test_a_game_never_played_is_left_out_of_training():
    first_level, features, components = stack_inputs(seasons=[2016, 2017])
    never_played = first_level.index[:3]   # say, postponed and never made up
    first_level.loc[never_played, ["status", "home_pts", "away_pts"]] = ["scheduled", np.nan, np.nan]
    run = run_stack(first_level, features, components)
    assert run.fits[0].train_games == 357
    assert run.predictions["home_margin"].notna().all()


def test_a_team_with_no_players_on_record_adds_no_pbox_or_ppm_gap():
    first_level, features, components = stack_inputs(seasons=[2016, 2017])
    opening = components["gp_home"] == 0   # each season's first day
    components.loc[opening, ["pbox_away", "ppm_away"]] = np.nan   # visitors with nobody on record yet
    p = run_stack(first_level, features, components).predictions.set_index("game_id")
    assert p[["home_margin", "home_prob"]].notna().all().all()
    assert (p.loc[first_level.loc[opening, "game_id"], ["s_pbox", "s_ppm"]] == 0).all().all()


@pytest.mark.parametrize("true_sigma, fitted", [(10.3, 10.3), (6.0, 8.0), (25.0, 18.0)],
                         ids=["inside-the-grid", "below-8", "above-18"])
def test_sigma_is_the_grid_value_with_the_lowest_log_loss(true_sigma, fitted):
    # At every margin the home team wins exactly NormalCDF(margin / true sigma) of the time, so
    # the log loss is lowest at the true sigma, or at the nearer end of the 8 to 18 grid.
    margins = np.linspace(-20, 20, 401)
    assert fit_sigma(margins, approx_normal_cdf(margins / true_sigma)) == fitted


def stack_margins(fit, rows):
    """The margins a season's fit gives `rows`: first-level forecasts merged with features and components."""
    e = np.clip(1 - 0.5 * (rows["gp_home"] + rows["gp_away"]) / 30, 0, 1)
    inputs = {"m_margin": rows["home_margin"], "e_margin": rows["elo_diff"] + rows["home_court"],
              "pbox_diff": rows["pbox_home"] - rows["pbox_away"], "ppm_diff": rows["ppm_home"] - rows["ppm_away"],
              "f_margin": rows["f_margin"], "home_flag": 1 - rows["neutral_site"]}
    return sum((fit.weights[name] + fit.weights[f"{name}_early"] * e) * x for name, x in inputs.items())


def test_sigma_is_fit_to_the_stacks_own_margins_on_its_training_games():
    first_level, features, components = stack_inputs()
    first_level["home_margin"] *= 0.5   # a timid first level: its margins alone would call for sigma 8
    rows = first_level.merge(features, on="game_id").merge(components, on="game_id")
    for fit in run_stack(first_level, features, components).fits:
        train = rows[(rows["season"] >= fit.season - 6) & (rows["season"] < fit.season)]
        home_won = (train["home_pts"] > train["away_pts"]).to_numpy(float)
        assert fit.sigma == fit_sigma(stack_margins(fit, train).to_numpy(), home_won)


def test_inputs_left_out_of_the_stack_cannot_move_its_forecasts():
    first_level, features, components = stack_inputs(seasons=[2016, 2017])
    only_two = StackSettings(inputs=("m_margin", "e_margin"))
    noise = np.random.default_rng(2).normal(0, 8, (len(components), 3))
    scrambled = components.assign(pbox_home=noise[:, 0], ppm_home=noise[:, 1], f_margin=noise[:, 2])
    before = run_stack(first_level, features, components, only_two).predictions
    pd.testing.assert_frame_equal(run_stack(first_level, features, scrambled, only_two).predictions, before)
    assert (before[["s_pbox", "s_ppm", "s_fast", "s_home"]] == 0).all().all()
