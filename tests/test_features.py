import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_arenas, synthetic_games, synthetic_team_box, with_home_cities

from nbaforecast.features.rest_travel import miles_between, rest_travel_features
from nbaforecast.features.team_strength import four_factors, strength_features


def test_miami_to_portland_is_about_2700_miles():
    assert miles_between(25.78, -80.19, 45.53, -122.67) == pytest.approx(2700, abs=50)


def test_four_factors_by_hand():
    # Own: 40-of-85 with 10 threes, 15 turnovers, 10 offensive boards, 18 FT made on 22.
    own = np.array([40, 10, 85, 22, 18, 10, 33, 15], dtype=float)
    opp = np.array([38, 12, 88, 20, 15, 11, 32, 13], dtype=float)
    efg, tov, orb, ftr = four_factors(own, opp)
    assert efg == pytest.approx((40 + 5) / 85 - (38 + 6) / 88)
    assert tov == pytest.approx(13 / (88 + 0.44 * 20 + 13) - 15 / (85 + 0.44 * 22 + 15))
    assert orb == pytest.approx(10 / (10 + 32) - 11 / (11 + 33))
    assert ftr == pytest.approx(18 / 85 - 15 / 88)


def league(**kw):
    games = synthetic_games(**kw)
    arenas = synthetic_arenas(games)
    return with_home_cities(games, arenas), arenas


def test_back_to_backs_and_rest_are_read_from_the_schedule():
    games, arenas = league(seasons=(2023,), days=3)
    feats = rest_travel_features(games, arenas).set_index("game_id")
    day1 = games[games.game_date == games.game_date.min()].game_id
    day2 = games[games.game_date == sorted(games.game_date.unique())[1]].game_id
    assert (feats.loc[day1, ["b2b_home", "b2b_away", "rest_diff"]] == 0).all().all()  # first game: rested
    assert (feats.loc[day2, ["b2b_home", "b2b_away"]] == 1).all().all()  # everyone played yesterday


def test_travel_counts_the_trip_from_the_last_city():
    arenas = synthetic_arenas(pd.DataFrame({"home_team_id": [1, 2, 3], "away_team_id": [2, 3, 1]}))
    games = pd.DataFrame([
        {"game_id": "a", "season": 2023, "game_date": "2023-10-20", "home_team_id": 2, "away_team_id": 3},  # in Miami
        {"game_id": "b", "season": 2023, "game_date": "2023-10-22", "home_team_id": 1, "away_team_id": 3},  # in Boston
    ])
    games = with_home_cities(games, arenas)
    feats = rest_travel_features(games, arenas).set_index("game_id")
    # Team 3 flew Miami -> Boston (about 1,260 miles); team 1 was home all along.
    assert feats.loc["b", "travel_diff"] == pytest.approx(1.26, abs=0.03)
    assert feats.loc["b", "rest_diff"] == 4 - 2


def test_strength_ratings_find_the_better_teams():
    games, _ = league(seasons=(2021, 2022), teams=8, days=80, seed=4)
    feats = strength_features(games, synthetic_team_box(games)).set_index("game_id")
    last_day = games[games.game_date == games.game_date.max()]
    margin = pd.concat([
        pd.DataFrame({"t": games.home_team_id, "m": games.home_pts - games.away_pts}),
        pd.DataFrame({"t": games.away_team_id, "m": games.away_pts - games.home_pts})]).groupby("t").m.mean()
    rating = {}
    for g in last_day.itertuples():
        rating[g.home_team_id] = feats.loc[g.game_id, "adj_home"]
        rating[g.away_team_id] = feats.loc[g.game_id, "adj_away"]
    assert rating[margin.idxmax()] > rating[margin.idxmin()]


def test_a_new_season_starts_from_last_seasons_ratings():
    games, _ = league(seasons=(2022, 2023), teams=6, days=40)
    feats = strength_features(games, synthetic_team_box(games), carry_over=0.6).merge(games, on="game_id")
    opening = feats[feats.game_date == feats[feats.season == 2023].game_date.min()]
    assert (opening[["adj_home", "adj_away"]].abs().sum(axis=1) > 0).all()  # not reset to zero
    first_ever = feats[feats.game_date == feats.game_date.min()]
    assert (first_ever[["adj_home", "adj_away"]] == 0).all().all()


def test_strength_inputs_use_only_earlier_dates():
    games, _ = league(seasons=(2023,), days=10)
    feats = strength_features(games, synthetic_team_box(games)).merge(games, on="game_id")
    used = feats.strength_through.dropna()
    assert (used < feats.loc[used.index, "game_date"]).all()
