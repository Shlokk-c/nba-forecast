import pandas as pd
import pytest
from conftest import synthetic_games

from nbaforecast.config import EloSettings
from nbaforecast.models.elo import mov_multiplier, run_elo, win_probability

FIXED = EloSettings(initial=1500, k=20, home_court=70, season_regression=0.25, points_per_elo=28)


def one_game(day="2024-10-22", season=2024, home=1, away=2, home_pts=110, away_pts=100, neutral=0,
             status="final", game_id="0022400001"):
    return {"game_id": game_id, "season": season, "game_date": day, "tip_utc": None, "game_type": "regular",
            "cup_stage": None, "status": status, "home_team_id": home, "away_team_id": away,
            "home_pts": home_pts if status == "final" else None,
            "away_pts": away_pts if status == "final" else None, "neutral_site": neutral}


def test_plan_worked_example():
    # Boston 1650 hosts Charlotte 1450: gap 200 + 70 home = 270.
    assert win_probability(270) == pytest.approx(0.826, abs=0.001)
    assert 270 / 28 == pytest.approx(9.6, abs=0.05)


def test_probability_is_symmetric_and_even_at_zero():
    assert win_probability(0) == 0.5
    assert win_probability(123) + win_probability(-123) == pytest.approx(1)


def test_bigger_wins_count_more_with_diminishing_returns():
    m1, m10, m20, m40 = (mov_multiplier(m, 0) for m in (1, 10, 20, 40))
    assert m1 < m10 < m20 < m40
    assert m40 - m20 < m20 - m1
    assert mov_multiplier(20, 300) < mov_multiplier(20, 0)  # favorite's blowout counts less


def test_first_game_is_a_coin_flip_plus_home_court():
    run = run_elo(pd.DataFrame([one_game()]), FIXED)
    row = run.predictions.iloc[0]
    assert row.home_prob == pytest.approx(win_probability(70))
    assert row.home_margin == pytest.approx(70 / 28)
    assert row.data_through is None


def test_points_move_from_loser_to_winner():
    run = run_elo(pd.DataFrame([one_game(home_pts=100, away_pts=110)]), FIXED)
    assert run.ratings[2] > 1500 > run.ratings[1]
    assert run.ratings[1] + run.ratings[2] == pytest.approx(3000)


def test_upset_moves_more_than_expected_win():
    expected = run_elo(pd.DataFrame([one_game(home_pts=110, away_pts=100)]), FIXED).ratings[1] - 1500
    upset = 1500 - run_elo(pd.DataFrame([one_game(home_pts=100, away_pts=110)]), FIXED).ratings[1]
    assert upset > expected > 0


def test_neutral_site_has_no_home_court():
    run = run_elo(pd.DataFrame([one_game(neutral=1)]), FIXED)
    assert run.predictions.iloc[0].home_prob == 0.5


def test_ratings_regress_toward_average_between_seasons():
    games = pd.DataFrame([
        one_game(day="2023-10-25", season=2023, home_pts=140, away_pts=100, game_id="0022300001"),
        one_game(day="2024-10-22", season=2024, game_id="0022400001"),
    ])
    run = run_elo(games, FIXED)
    end_of_2023 = run.predictions.iloc[0]  # before game 1
    first_2024 = run.predictions.iloc[1]
    gain = 1500 - run_elo(games.iloc[:1], FIXED).ratings[2]  # what team 1 won in game 1
    assert end_of_2023.home_elo == 1500
    assert first_2024.home_elo == pytest.approx(1500 + 0.75 * gain)


def test_scheduled_games_are_predicted_but_change_nothing():
    games = pd.DataFrame([one_game(), one_game(day="2024-10-24", status="scheduled", game_id="0022400002")])
    run = run_elo(games, FIXED)
    alone = run_elo(games.iloc[:1], FIXED)
    assert run.ratings == alone.ratings
    assert run.predictions.iloc[1].data_through == "2024-10-22"


def test_home_court_learns_when_home_teams_keep_winning():
    games = synthetic_games(days=30)
    games["home_pts"], games["away_pts"] = 120, 100  # home team wins every game
    learning = EloSettings(1500, 20, 70, 0.25, 28, home_court_learning=0.5)
    assert run_elo(games, learning).home_court > 70
    assert run_elo(games, FIXED).home_court == 70


def test_better_teams_end_up_rated_higher():
    games = synthetic_games(seasons=(2020, 2021, 2022), days=60, seed=3)
    run = run_elo(games, FIXED)
    margin = pd.concat([
        pd.DataFrame({"team": games.home_team_id, "m": games.home_pts - games.away_pts}),
        pd.DataFrame({"team": games.away_team_id, "m": games.away_pts - games.home_pts}),
    ]).groupby("team").m.mean()
    best, worst = margin.idxmax(), margin.idxmin()
    assert run.ratings[best] > run.ratings[worst]
