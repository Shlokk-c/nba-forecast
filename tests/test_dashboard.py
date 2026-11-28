"""Smoke test: every dashboard endpoint returns JSON-ready data from a small fake league.

It includes games with no score yet, the case that once crashed the log endpoint.
"""

import json
from dataclasses import replace
from datetime import datetime, timezone

import pandas as pd
import pytest
from conftest import synthetic_games

from nbaforecast import forecast
from nbaforecast.config import EloSettings, MarginSettings, Splits, load_config
from nbaforecast.data import store
from nbaforecast.dashboard import server


@pytest.fixture
def fake_db(tmp_path, monkeypatch):
    db = tmp_path / "nba.sqlite"
    conn = store.connect(db)
    games = synthetic_games(seasons=(2020, 2021, 2022, 2023), teams=10, days=120, scheduled_days=2)
    store.upsert(conn, "games", games, ["game_id"])
    teams = pd.DataFrame([{"season": 2023, "team_id": t, "team_abbr": f"T{t % 100}", "team_name": f"Team {t}"}
                          for t in sorted(set(games.home_team_id))])
    store.upsert(conn, "team_seasons", teams, ["season", "team_id"])
    settings = EloSettings(1500, 20, 80, 0.33, 26.8, 0.5)
    first_unplayed = games.loc[games.status == "scheduled", "game_date"].min()
    now = datetime.fromisoformat(f"{first_unplayed}T12:00:00").replace(tzinfo=timezone.utc)
    cfg = replace(load_config(), database=db, elo=settings, main_model="margin",
                  margin=MarginSettings(groups=("home", "strength", "rest", "elo"), train_seasons=3),
                  splits=Splits((2020, 2021), (2022, 2023), (2024, 2026)))
    saved = forecast.lock_all(conn, forecast.run_models(conn, cfg), now_utc=now)
    assert saved["margin"] == saved["elo"] == 5
    monkeypatch.setattr(server, "load_config", lambda: cfg)
    server._cache.clear()
    return first_unplayed


def test_every_endpoint_returns_json(fake_db):
    for payload in (server.status(), server.tonight(fake_db), server.health(), server.log()):
        json.dumps(payload)


def test_tonight_has_forecasts_and_reasons(fake_db):
    t = server.tonight(fake_db)
    assert t["games"] and all(g["reasons"] for g in t["games"])
    assert all(g["locked"] for g in t["games"])  # all five were saved before tip-off
    assert all(g["elo_home_prob"] is not None for g in t["games"])


def test_log_shows_pending_games_as_pending(fake_db):
    rows = server.log()["rows"]
    assert rows and all(r["hit"] is None and r["home_pts"] is None for r in rows)
