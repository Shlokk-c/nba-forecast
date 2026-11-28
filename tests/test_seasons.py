from datetime import date

from nbaforecast.seasons import (
    current_season, expected_games_per_team, expected_regular_games, in_bubble, season_label,
)


def test_season_label():
    assert season_label(2024) == "2024-25"
    assert season_label(2009) == "2009-10"
    assert season_label(1999) == "1999-00"


def test_current_season_switches_in_july():
    assert current_season(date(2026, 11, 28)) == 2026
    assert current_season(date(2027, 6, 15)) == 2026  # Finals are still last season
    assert current_season(date(2027, 7, 1)) == 2027


def test_expected_counts():
    assert expected_regular_games(2024) == 1230
    assert expected_regular_games(2011) == 990
    assert expected_games_per_team(2024) == 82
    assert expected_games_per_team(2011) == 66
    assert expected_games_per_team(2020) == 72
    assert expected_games_per_team(2019) is None  # COVID season: uneven
    assert expected_regular_games(2012) == 1229  # Celtics-Pacers game cancelled
    assert expected_games_per_team(2012, "BOS") == 81
    assert expected_games_per_team(2012, "LAL") == 82


def test_bubble_dates():
    assert in_bubble(date(2020, 8, 1))
    assert not in_bubble(date(2020, 3, 1))
    assert not in_bubble(date(2020, 12, 23))
