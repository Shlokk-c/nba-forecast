from datetime import datetime, timezone

import pandas as pd
import pytest
from conftest import synthetic_games

from nbaforecast import forecast
from nbaforecast.config import EloSettings
from nbaforecast.data import store
from nbaforecast.models.elo import run_elo

SETTINGS = EloSettings(1500, 20, 80, 0.33, 26.8, home_court_learning=0.5)


def league_in(conn, scheduled_days=2):
    games = synthetic_games(seasons=(2023,), days=10, scheduled_days=scheduled_days)
    store.upsert(conn, "games", games.drop(columns=[]), ["game_id"])
    return games


def at(stamp):
    return datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)


def test_only_games_not_yet_tipped_are_locked(conn):
    games = league_in(conn)
    # 2023-10-28 is the first unplayed day (tip 23:30 UTC). At 12:00 UTC it hasn't started.
    run = run_elo(games, SETTINGS)
    saved = forecast.lock_predictions(conn, run.predictions, SETTINGS, now_utc=at("2023-10-28T12:00:00"))
    assert saved == 3  # today's 3 games; tomorrow's wait for tonight's results
    late = forecast.lock_predictions(conn, run.predictions, SETTINGS, now_utc=at("2023-10-29T00:00:00"))
    assert late == 0


def test_locked_forecasts_are_never_edited(conn):
    games = league_in(conn)
    now = at("2023-10-28T12:00:00")
    forecast.lock_predictions(conn, run_elo(games, SETTINGS).predictions, SETTINGS, now_utc=now)
    first = pd.read_sql_query("SELECT game_id, home_prob FROM predictions", conn)
    different = EloSettings(1500, 40, 200, 0.33, 26.8)
    assert forecast.lock_predictions(conn, run_elo(games, different).predictions, different, now_utc=now) == 0
    assert pd.read_sql_query("SELECT game_id, home_prob FROM predictions", conn).equals(first)


def test_nothing_is_locked_while_last_nights_scores_are_missing(conn):
    games = league_in(conn)
    conn.execute("UPDATE games SET status = 'scheduled', home_pts = NULL, away_pts = NULL "
                 "WHERE game_date = '2023-10-27'")
    fresh, why = forecast.data_is_fresh(conn, at("2023-10-28T12:00:00").date())
    assert not fresh and "nba update" in why
    assert forecast.lock_predictions(conn, run_elo(games, SETTINGS).predictions, SETTINGS, now_utc=at("2023-10-28T12:00:00")) == 0


def test_prediction_log_grades_finished_games(conn):
    games = league_in(conn)
    forecast.lock_predictions(conn, run_elo(games, SETTINGS).predictions, SETTINGS, now_utc=at("2023-10-28T12:00:00"))
    gid = conn.execute("SELECT game_id, home_prob FROM predictions ORDER BY game_id").fetchone()
    home_wins = gid[1] >= 0.5
    conn.execute("UPDATE games SET status='final', home_pts=?, away_pts=? WHERE game_id=?",
                 (110 if home_wins else 100, 100 if home_wins else 110, gid[0]))
    log = forecast.prediction_log(conn)
    summary = forecast.log_summary(log)
    assert summary["locked"] == 3 and summary["graded"] == 1 and summary["hits"] == 1


def test_reasons_add_up_to_the_spread():
    games = synthetic_games(days=20)
    row = run_elo(games, SETTINGS).predictions.iloc[-1]
    parts = forecast.reasons(row, SETTINGS)
    assert sum(v for _, v in parts) == pytest.approx(abs(row.home_margin))


def test_missing_players_are_shown_in_points():
    out = forecast.missing_in_points("LeBron James (0.022), Joel Embiid (0.018)", 80.0)
    assert out == [("LeBron James", pytest.approx(1.76)), ("Joel Embiid", pytest.approx(1.44))]
    assert forecast.missing_in_points("", 80.0) == [] and forecast.missing_in_points(None, 80.0) == []
