import pandas as pd
import pytest

from nbaforecast.data import store
from nbaforecast.data.odds import implied_from_moneyline, import_lines, load_odds, prob_from_spread


def test_moneyline_example_from_the_docs():
    assert implied_from_moneyline(-800, 550) == pytest.approx(0.852, abs=0.001)


def test_spread_example_from_the_docs():
    assert prob_from_spread(-5) == pytest.approx(0.655, abs=0.001)
    assert prob_from_spread(0) == 0.5


def test_lines_are_matched_to_games(conn, tmp_path):
    store.upsert(conn, "team_seasons", pd.DataFrame([
        {"season": 2022, "team_id": 1, "team_abbr": "PHI", "team_name": "76ers"},
        {"season": 2022, "team_id": 2, "team_abbr": "DET", "team_name": "Pistons"}]), ["season", "team_id"])
    store.upsert(conn, "games", pd.DataFrame([{
        "game_id": "0022200600", "season": 2022, "game_date": "2023-01-10", "game_type": "regular", "status": "final",
        "home_team_id": 1, "away_team_id": 2, "home_pts": 123, "away_pts": 111, "neutral_site": 0}]), ["game_id"])
    path = tmp_path / "lines.csv"
    path.write_text("date,home,away,home_spread,home_moneyline,away_moneyline\n"
                    "2023-01-11,PHI,DET,-11.5,-800,550\n"      # a day off (time zones) still matches
                    "2023-01-10,PHI,BOS,-3,,\n")
    stats = import_lines(conn, path, "lines.csv")
    assert stats["matched"] == 1 and stats["unmatched"] == ["2023-01-10 BOS@PHI"]
    odds = load_odds(conn)
    assert odds.iloc[0]["vegas_prob"] == pytest.approx(0.852, abs=0.001)


def test_a_file_without_the_needed_columns_is_refused(conn, tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("day,team\n2023-01-10,PHI\n")
    with pytest.raises(ValueError, match="missing column"):
        import_lines(conn, path, "bad.csv")
