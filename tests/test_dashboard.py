"""Smoke test: every dashboard endpoint returns JSON-ready data from a small fake league.

It includes games with no score yet, the case that once crashed the log endpoint.
"""

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest
from conftest import synthetic_games

from nbaforecast import forecast
from nbaforecast.config import EloSettings, Margin2Settings, MarginSettings, Splits, load_config
from nbaforecast.data import store
from nbaforecast.dashboard import server


def fake_league(db):
    """A small fake league (games and team seasons only) in a new database at `db`, with elo's
    and margin's forecasts locked for its first unplayed day. Returns (config, that day)."""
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
    conn.close()
    return cfg, first_unplayed


@pytest.fixture
def fake_db(tmp_path, monkeypatch):
    cfg, first_unplayed = fake_league(tmp_path / "nba.sqlite")
    monkeypatch.setattr(server, "load_config", lambda: cfg)
    server._cache.clear()
    return first_unplayed


def test_every_endpoint_returns_json(fake_db):
    for payload in (server.status(), server.tonight(fake_db), server.health(), server.log()):
        json.dumps(payload)


def test_every_element_the_page_looks_up_is_in_index_html():
    # The page tests (test_dashboard_page.py) run app.js against a stand-in that makes up any element
    # it asks for, so they can't see one missing from index.html: the note above the cards
    # (#slate-note) would just never show. app.js fills these by id, and these classes by name.
    app, html = (server.STATIC / "app.js").read_text(), (server.STATIC / "index.html").read_text()
    ids = set(re.findall(r"\$\('([\w-]+)'\)", app)) | {"po-East", "po-West"}   # $('po-' + conf), each conference
    in_page = set(re.findall(r'\bid="([\w-]+)"', html))
    assert not ids - in_page, f"app.js looks up ids index.html doesn't have: {sorted(ids - in_page)}"
    assert "slate-note" in ids and "$('po-' + conf)" in app and len(ids) > 20   # the patterns still find them
    classes = set(re.findall(r"querySelectorAll\('\.([\w-]+)'\)", app))
    drawn = set(re.findall(r'class="([\w-]+)"', app))   # elements app.js draws itself, like each card's .chp
    in_page = {name for names in re.findall(r'class="([^"]+)"', html) for name in names.split()}
    assert not classes - drawn - in_page, f"app.js fills classes index.html doesn't have: {classes - drawn - in_page}"
    assert {"odds-model", "health-model"} <= classes - drawn


def test_tonight_has_forecasts_and_reasons(fake_db):
    t = server.tonight(fake_db)
    assert t["games"] and all(g["reasons"] for g in t["games"])
    assert all(g["locked"] for g in t["games"])  # all five were saved before tip-off
    assert all(g["elo_home_prob"] is not None for g in t["games"])


def test_log_shows_pending_games_as_pending(fake_db):
    rows = server.log()["rows"]
    assert rows and all(r["hit"] is None and r["home_pts"] is None for r in rows)


# --- the forecast saved before tip-off, next to the newest one -----------------------------------

def log_state(db) -> tuple[int, str]:
    """The prediction log's row count and a hash of every row in it."""
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY game_id, model").fetchall()
    return len(rows), hashlib.sha256(repr(rows).encode()).hexdigest()


def saved_rows(db, model: str) -> dict:
    """`model`'s saved forecasts as the endpoints should send them, rounded like the newest numbers."""
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("SELECT game_id, home_prob, home_margin, locked_at_utc FROM predictions WHERE model = ?",
                            (model,)).fetchall()
    return {gid: {"home_prob": round(p, 4), "home_margin": round(m, 1), "locked_at_utc": at} for gid, p, m, at in rows}


def made_up_margin2(monkeypatch, day: str, games=2):
    """margin2 as the challenger, made up from margin's forecasts (the fake league has no player box
    scores to build it from), with its own saved forecasts for `day`'s first `games` games: saved 41
    seconds after margin's, picking the other team."""
    margin = server._models()["margin"]
    preds = margin.predictions.assign(s_home=0.0, s_pbox=0.0, s_ppm=0.0, s_fast=0.0, s_elo=0.0, injury_points=0.0)
    fc = forecast.ModelForecast("margin2", preds, Margin2Settings(groups=server.load_config().margin.groups),
                                margin.last_result_date, margin.home_court_points, float("nan"))
    monkeypatch.setattr(server, "_margin2", lambda: (fc, None))
    with closing(sqlite3.connect(server.load_config().database)) as conn, conn:
        ids = [r[0] for r in conn.execute("SELECT game_id FROM predictions WHERE model = 'margin' AND game_date = ? "
                                          "ORDER BY tip_utc, game_id LIMIT ?", (day, games))]
        conn.executemany("INSERT INTO predictions SELECT game_id, 'margin2', ?, tip_utc, game_date, home_team_id, "
                         "away_team_id, 1 - home_prob, -home_margin, proj_away, proj_home, data_through, settings "
                         "FROM predictions WHERE model = 'margin' AND game_id = ?",
                         [(f"{day}T12:00:41Z", gid) for gid in ids])
    return ids


def test_tonight_and_the_challenger_send_each_models_own_saved_forecast(fake_db, monkeypatch):
    db = server.load_config().database
    games = server.tonight(fake_db)["games"]
    # The main model's saved forecast for each game, with when it was saved (all five, at noon UTC).
    assert len(games) == 5 and {g["game_id"]: g["locked_pick"] for g in games} == saved_rows(db, "margin")
    assert all(g["locked"] and g["locked_pick"]["locked_at_utc"] == f"{fake_db}T12:00:00Z" for g in games)
    # The day before was played, but nothing was saved for it: null, not the newest numbers.
    before = (date.fromisoformat(fake_db) - timedelta(days=1)).isoformat()
    past = server.tonight(before)["games"]
    assert past and all(g["status"] == "final" and g["locked_pick"] is None and not g["locked"] for g in past)
    # margin2's fold-out carries margin2's own saved forecasts (two games), not margin's.
    ids = made_up_margin2(monkeypatch, fake_db)
    challenger = server.challenger(fake_db)
    assert challenger["available"] and challenger["model"] == "margin2"
    picks = {g["game_id"]: g["locked_pick"] for g in challenger["games"]}
    assert len(picks) == 5 and {gid: p for gid, p in picks.items() if p is not None} == saved_rows(db, "margin2")
    assert sorted(saved_rows(db, "margin2")) == sorted(ids) and len(ids) == 2
    assert all(g["locked"] == (g["game_id"] in ids) for g in challenger["games"])
    assert all(picks[gid]["home_prob"] != saved_rows(db, "margin")[gid]["home_prob"] for gid in ids)
    assert {g["game_id"]: g["locked_pick"] for g in server.tonight(fake_db)["games"]} == saved_rows(db, "margin")
    assert all(g["locked_pick"] is None for g in server.challenger(before)["games"])
    json.dumps(challenger, allow_nan=False)


def test_showing_the_saved_forecasts_writes_nothing_to_the_prediction_log(fake_db, monkeypatch):
    db = server.load_config().database
    made_up_margin2(monkeypatch, fake_db)
    before_day = (date.fromisoformat(fake_db) - timedelta(days=1)).isoformat()
    state = log_state(db)
    for answer in (server.tonight(fake_db), server.tonight(before_day), server.tonight(),
                   server.challenger(fake_db), server.challenger(before_day), server.log(), server.status()):
        json.dumps(answer, allow_nan=False)
    assert log_state(db) == state and state[0] == 12   # elo's and margin's five, margin2's two


# --- margin2 on a database without player box scores, and what invalidates the cache --------------

def bump(db):
    """Move the file's modified time on, whatever the file system's time resolution."""
    st = db.stat()
    import os
    os.utime(db, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))


def test_margin2_is_skipped_with_its_reason_without_player_box_scores(fake_db):
    cfg = server.load_config()
    models = forecast.run_models(store.connect(cfg.database), cfg)
    reason = "no player box scores in the database yet (run `nba update`)"
    assert list(models) == ["elo", "margin"] and models.skipped == {"margin2": reason}
    assert server.status()["challenger"] == {"model": "margin2", "state": "computing", "no_peeking": "not run yet"}
    challenger = server.challenger(fake_db)
    assert challenger == {"available": False, "model": "margin2", "reason": reason, "date": fake_db, "games": [],
                          "notes": []}
    assert server.status()["challenger"]["state"] == f"failed: {reason}"
    assert server.health("margin2") == {"available": False, "model": "margin2", "reason": reason, "role": "challenger"}
    for payload in (server.status(), server.tonight(fake_db), server.log(), challenger):
        json.dumps(payload, allow_nan=False)
    assert server.tonight(fake_db)["games"] and server.log()["head_to_head"]["rule"]["verdict"] == \
        "not yet: 0 of 500 shared games"


def test_the_inputs_fingerprint_moves_with_the_input_tables_only(fake_db):
    from nbaforecast.features.build import inputs_fingerprint

    conn = store.connect(server.load_config().database)
    first = inputs_fingerprint(conn)
    conn.execute("INSERT INTO predictions SELECT game_id, 'test', locked_at_utc, tip_utc, game_date, home_team_id, "
                 "away_team_id, home_prob, home_margin, proj_home, proj_away, data_through, settings FROM predictions "
                 "WHERE model = 'elo'")
    store.set_meta(conn, "no_peeking_margin2", "pass 2026-11-30")
    assert inputs_fingerprint(conn) == first   # the prediction log and meta are not inputs
    writes = [
        "UPDATE games SET home_pts = home_pts + 1 WHERE game_id = (SELECT MIN(game_id) FROM games WHERE season = 2023)",
        "UPDATE games SET away_pts = away_pts + 1 WHERE game_id = (SELECT MIN(game_id) FROM games WHERE season = 2020)",
        "INSERT INTO team_box (game_id, team_id, is_home, pts) VALUES ('x', 1, 1, 100)",
        "INSERT INTO player_box (game_id, player_id, team_id) VALUES ('x', 1, 1)",
        "INSERT INTO injury_reports VALUES ('2026-11-30T12:00:00Z', '2026-11-30', 1, 'T', 5, 'A B', 'Out')",
        "UPDATE injury_reports SET player_id = 6",   # a report re-read, with a better name match
        "INSERT INTO arenas VALUES (1, 'T', 2000, 9999, 'Boston', 42.4, -71.1, 'America/New_York', NULL)",
        "UPDATE team_seasons SET team_name = 'Renamed' WHERE team_id = (SELECT MIN(team_id) FROM team_seasons)",
        "INSERT INTO fetch_log VALUES ('team_log', 2023, 'Regular Season', '2026-11-30T12:00:00+00:00', 10, 0)",
    ]
    seen = {first}
    for sql in writes:
        conn.execute(sql)
        conn.commit()
        seen.add(inputs_fingerprint(conn))
    assert len(seen) == len(writes) + 1   # every one of them moved it


def test_the_dashboard_keeps_its_models_across_log_and_meta_writes(fake_db):
    db = server.load_config().database
    features, models = server._features(), server._models()
    conn = store.connect(db)
    rows_before = len(server.log()["rows"])
    # What `nba today` and `nba backtest` write: a forecast locked, a no-peeking verdict saved.
    conn.execute("INSERT INTO predictions SELECT game_id, 'margin', '2023-12-01T00:00:00Z', tip_utc, game_date, "
                 "home_team_id, away_team_id, 0.5, 0.0, NULL, NULL, NULL, '{}' FROM games "
                 "WHERE status = 'scheduled' AND game_id NOT IN (SELECT game_id FROM predictions) LIMIT 1")
    store.set_meta(conn, "no_peeking_margin", "pass 2026-11-30")
    bump(db)
    mark = server._stamp["mark"]
    assert server._features() is features and server._models() is models   # nothing rebuilt
    assert server._stamp["mark"] != mark   # though the file change was seen
    assert len(server.log()["rows"]) == rows_before + 1 and server.status()["no_peeking"].startswith("pass")
    # A new result is an input: everything is rebuilt.
    conn.execute("UPDATE games SET status = 'final', home_pts = 101, away_pts = 99 WHERE game_id = "
                 "(SELECT MIN(game_id) FROM games WHERE status = 'scheduled')")
    conn.commit()
    bump(db)
    assert server._features() is not features and server._models() is not models


def test_status_carries_the_automatic_updates_row(fake_db, monkeypatch):
    # Read from the plist and data/auto only (no launchctl): off here, as no job is installed.
    from nbaforecast import autorun_status

    auto = server.status()["autorun"]
    assert (auto["state"], auto["level"], auto["text"]) == ("off", "dim", "off")
    json.dumps(auto)

    def broken(cfg, now=None, job=None):
        raise OSError("data/auto can't be read")

    monkeypatch.setattr(autorun_status, "summary", broken)
    assert server.status()["autorun"] == {"state": "unknown"}   # the page shows that; the endpoint never fails
