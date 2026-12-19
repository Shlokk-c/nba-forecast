"""Smoke test: every dashboard endpoint returns JSON-ready data from a small fake league.

It includes games with no score yet, the case that once crashed the log endpoint.
"""

import asyncio
import hashlib
import json
import re
import sqlite3
import xml.etree.ElementTree as ET
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest
from conftest import synthetic_games

from nbaforecast import autorun, autorun_entry, forecast
from nbaforecast.config import EloSettings, Margin2Settings, MarginSettings, SimSettings, Splits, load_config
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


def get(path: str) -> tuple[int, dict[str, str], bytes]:
    """GET `path` from the dashboard app as a browser would, with no server running (and no warm-up):
    the status, the headers and the body."""
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
             "path": path, "raw_path": path.encode(), "root_path": "", "query_string": b"", "headers": [],
             "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000)}
    sent = []

    async def run():
        done, asked = asyncio.Event(), []

        async def receive():   # the request, then the browser going away once the answer is sent
            if not asked:
                asked.append(True)
                return {"type": "http.request", "body": b"", "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                done.set()

        await asyncio.wait_for(server.app(scope, receive, send), timeout=10)

    asyncio.run(run())
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], {k.decode(): v.decode() for k, v in start["headers"]}, body


def test_the_browser_tab_gets_an_icon():
    # index.html links the icon, and /favicon.ico, which browsers ask for on their own, answers with it too
    # instead of a 404.
    icon = (server.STATIC / "favicon.svg").read_bytes()
    assert ET.fromstring(icon).tag == "{http://www.w3.org/2000/svg}svg"
    for path in ("/favicon.ico", "/static/favicon.svg"):
        status, headers, body = get(path)
        assert status == 200 and headers["content-type"].startswith("image/svg+xml") and body == icon, path
    status, _, page = get("/")
    assert status == 200 and b'<link rel="icon" href="/static/favicon.svg" type="image/svg+xml">' in page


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


def saved_rows(db, model: str, table: str = "predictions") -> dict:
    """`model`'s saved forecasts as the endpoints should send them, rounded like the newest numbers:
    the regular saves (the prediction log), or the backup saves (forecast.BACKUP_TABLE)."""
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute(f"SELECT game_id, home_prob, home_margin, locked_at_utc FROM {table} WHERE model = ?",
                            (model,)).fetchall()
    return {gid: {"home_prob": round(p, 4), "home_margin": round(m, 1), "locked_at_utc": at,
                  "backup": table == forecast.BACKUP_TABLE} for gid, p, m, at in rows}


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


def test_each_forecast_says_whose_side_its_reasons_are_told_from(fake_db, monkeypatch):
    # The cards' "Why BOS:" names the favourite of the forecast the reasons belong to: by the sign of
    # its own margin, as every model's reasons() decides it. So margin2's fold-out can name the other team.
    margin = server._models()["margin"]
    raw = margin.predictions.set_index("game_id")["home_margin"]   # before rounding
    games = server.tonight(fake_db)["games"]
    assert len(games) == 5 and all(g["reasons_side"] == ("home" if raw[g["game_id"]] >= 0 else "away") for g in games)
    # margin2 made up as margin's forecasts turned around: each game's reasons are told from the other side.
    preds = margin.predictions
    flipped = preds.assign(home_margin=-preds["home_margin"], home_prob=1 - preds["home_prob"],
                           s_home=0.0, s_pbox=0.0, s_ppm=0.0, s_fast=0.0, s_elo=0.0, injury_points=0.0)
    fc = forecast.ModelForecast("margin2", flipped, Margin2Settings(groups=server.load_config().margin.groups),
                                margin.last_result_date, margin.home_court_points, float("nan"))
    monkeypatch.setattr(server, "_margin2", lambda: (fc, None))
    challenger = server.challenger(fake_db)
    views = {g["game_id"]: g for g in challenger["games"]}
    assert challenger["available"] and len(views) == 5
    assert all(views[g["game_id"]]["reasons_side"] == {"home": "away", "away": "home"}[g["reasons_side"]] for g in games)
    json.dumps(challenger, allow_nan=False)


# --- the head-to-head as the page shows it: each day it left out, and why --------------------------

def save(conn, model: str, game_id: str, at: str, table: str = "predictions", prob: float = 0.6) -> None:
    """A made-up forecast of `model` for this stored game, saved at `at` (UTC) to the prediction log, or
    to the backup save's table."""
    conn.execute(f"INSERT INTO {table} SELECT game_id, ?, ?, tip_utc, game_date, home_team_id, away_team_id, "
                 "?, 2.5, 112, 109, NULL, '{}' FROM games WHERE game_id = ?", (model, at, prob, game_id))


def test_the_head_to_head_names_each_day_it_left_out(fake_db):
    # Games both models saved more than 15 minutes apart (in different runs, so maybe from different
    # data) are left out of the head-to-head. /api/log says which days, which model saved later and
    # by how much, from the same pairs and the same test as forecast.head_to_head, so the days add up
    # to its count. 15 minutes apart exactly is still one run.
    db = server.load_config().database
    before = (date.fromisoformat(fake_db) - timedelta(days=1)).isoformat()
    with closing(sqlite3.connect(db)) as conn, conn:
        today = [r[0] for r in conn.execute("SELECT game_id FROM predictions WHERE model = 'margin' AND game_date = ? "
                                            "ORDER BY game_id", (fake_db,))]   # margin saved them at 12:00:00
        played = [r[0] for r in conn.execute("SELECT game_id FROM games WHERE game_date = ? AND status = 'final' "
                                             "ORDER BY game_id", (before,))]
        assert len(today) == 5 and len(played) >= 4
        # margin2: 42 min 24 s later twice, 15 min later (one run), 15 min 1 s later, and 20 minutes earlier.
        for gid, clock in zip(today, ("12:42:24", "12:42:24", "12:15:00", "12:15:01", "11:40:00")):
            save(conn, "margin2", gid, f"{fake_db}T{clock}Z")
        # The day before: two saved in one run (now graded), one 3 h 5 min apart, one saved by margin only.
        for gid in played[:4]:
            save(conn, "margin", gid, f"{before}T12:00:00Z")
        for gid, clock in zip(played[:3], ("12:00:41", "12:00:41", "15:05:00")):
            save(conn, "margin2", gid, f"{before}T{clock}Z")
    state = log_state(db)
    with closing(store.connect(db)) as conn:
        h2h = server._head_to_head(conn, "margin", "margin2")
        assert not conn.in_transaction   # its read transaction is over
        plain = forecast.head_to_head(conn, "margin", "margin2")
        conn.execute("BEGIN")
        server._head_to_head(conn, "margin", "margin2")
        assert conn.in_transaction   # a caller's own transaction is left to the caller
        conn.rollback()
    days = h2h.pop("apart_days")
    assert days == [
        {"date": fake_db, "games": 1, "later": "margin", "earlier": "margin2", "min_seconds": 1200, "max_seconds": 1200},
        {"date": fake_db, "games": 3, "later": "margin2", "earlier": "margin", "min_seconds": 901, "max_seconds": 2544},
        {"date": before, "games": 1, "later": "margin2", "earlier": "margin", "min_seconds": 11100, "max_seconds": 11100}]
    assert sum(d["games"] for d in days) == plain["apart"] == 5
    assert (plain["games"], plain["pending"], plain["only_a"], plain["only_b"]) == (2, 1, 1, 0)
    # The numbers are forecast's, the line the one `nba log` prints, and its count of left-out games the same.
    assert h2h.pop("line") == forecast.head_to_head_line(plain) and h2h.pop("same_run_minutes") == 15
    assert h2h.pop("backup_line") == "" and plain["backup"] is None   # no backup saves here
    assert h2h == plain and "; 5 locked in different runs (left out)" in forecast.head_to_head_extras(plain)
    sent = server.log()["head_to_head"]
    assert sent["apart_days"] == days and sent["line"] == forecast.head_to_head_line(plain) and sent["apart"] == 5
    json.dumps(server.log(), allow_nan=False)
    assert log_state(db) == state   # it only read


def test_forecasts_saved_inside_one_automatic_run_are_the_same_run(fake_db):
    # Dec 13, 2026: the Mac slept inside one run, so margin2 saved 42 minutes after margin. The job's
    # runs.jsonl says both saves were inside that run (one download, one injury report), so the pair is
    # compared. A run with no end record (cut off) proves nothing, and with no runs the 15 minutes decide.
    db = server.load_config().database
    before = (date.fromisoformat(fake_db) - timedelta(days=1)).isoformat()
    with closing(sqlite3.connect(db)) as conn, conn:
        today = [r[0] for r in conn.execute("SELECT game_id FROM predictions WHERE model = 'margin' AND game_date = ? "
                                            "ORDER BY game_id", (fake_db,))]   # margin saved them at 12:00:00
        played = [r[0] for r in conn.execute("SELECT game_id FROM games WHERE game_date = ? AND status = 'final' "
                                             "ORDER BY game_id", (before,))]
        for gid, clock in zip(today, ("12:42:24", "12:42:24", "12:15:00", "12:15:01", "11:40:00")):
            save(conn, "margin2", gid, f"{fake_db}T{clock}Z")
        for gid in played[:3]:
            save(conn, "margin", gid, f"{before}T12:00:00Z")
        for gid, clock in zip(played[:3], ("12:00:41", "12:00:41", "15:05:00")):
            save(conn, "margin2", gid, f"{before}T{clock}Z")
    runs = autorun.paths(server.load_config()).runs
    for run_id, start, end in [("a", f"{before}T11:58:00Z", f"{before}T15:05:00Z"),    # all three of the day before
                               ("b", f"{fake_db}T11:59:00Z", f"{fake_db}T12:43:00Z"),  # all but the 11:40 save
                               ("c", f"{fake_db}T11:00:00Z", None)]:                   # cut off: no end record
        autorun_entry.append_record(runs, {"event": "start", "run_id": run_id, "kind": "lock", "at": start})
        if end:
            autorun_entry.append_record(runs, {"event": "end", "run_id": run_id, "kind": "lock", "at": end})
    intervals = autorun.run_intervals(autorun_entry.read_records(runs))
    assert len(intervals) == 2
    with closing(store.connect(db)) as conn:
        alone = forecast.head_to_head(conn, "margin", "margin2")
        paired = forecast.head_to_head(conn, "margin", "margin2", intervals)
        h2h = server._head_to_head(conn, "margin", "margin2", intervals)
    assert (alone["apart"], alone["games"], alone["pending"]) == (5, 2, 1)
    assert (paired["apart"], paired["games"], paired["pending"]) == (1, 3, 4)   # the 11:40 save is before run b
    assert h2h["apart_days"] == [{"date": fake_db, "games": 1, "later": "margin", "earlier": "margin2",
                                  "min_seconds": 1200, "max_seconds": 1200}]
    assert server.log()["head_to_head"]["apart"] == 1   # the page reads the job's record itself


def test_same_run_is_15_minutes_or_one_run():
    t = lambda clock: pd.Timestamp(f"2026-12-13T{clock}Z")
    a = pd.Series([t("19:55:30"), t("19:55:30"), t("19:55:30"), t("19:55:30")])
    b = pd.Series([t("20:10:30"), t("20:10:31"), t("20:37:54"), t("20:40:00")])
    assert forecast.same_run(a, b).tolist() == [True, False, False, False]
    run = [(t("19:29:12").to_pydatetime(), t("20:37:54").to_pydatetime())]
    assert forecast.same_run(a, b, run).tolist() == [True, True, True, False]   # both inside it, ends included


def test_a_head_to_head_with_nothing_shared_leaves_out_no_days(fake_db):
    with closing(store.connect(server.load_config().database)) as conn:
        h2h = server._head_to_head(conn, "margin", "margin2")
    assert h2h["apart_days"] == [] and h2h["apart"] == 0 and h2h["games"] == 0 and h2h["only_a"] == 5


# --- a game the regular save missed: shown and graded on the automatic update's backup save ------------

def test_a_game_the_regular_save_missed_is_shown_and_graded_on_its_backup(fake_db):
    # Today: margin's regular saves at noon UTC win over its backups from 11:00, except for a game whose regular
    # save is gone. The day before: no regular save, but margin's and margin2's backups of two played games.
    db = server.load_config().database
    before = (date.fromisoformat(fake_db) - timedelta(days=1)).isoformat()
    with closing(sqlite3.connect(db)) as conn, conn:
        today = [r[0] for r in conn.execute("SELECT game_id FROM predictions WHERE model = 'margin' AND game_date = ? "
                                            "ORDER BY game_id", (fake_db,))]
        played = [r[0] for r in conn.execute("SELECT game_id FROM games WHERE game_date = ? AND status = 'final' "
                                             "ORDER BY game_id", (before,))][:2]
        for gid in today:
            save(conn, "margin", gid, f"{fake_db}T11:00:00Z", forecast.BACKUP_TABLE, prob=0.4)
        conn.execute("DELETE FROM predictions WHERE model = 'margin' AND game_id = ?", (today[0],))
        for gid in played:
            save(conn, "margin", gid, f"{before}T17:01:00Z", forecast.BACKUP_TABLE)
            save(conn, "margin2", gid, f"{before}T17:01:40Z", forecast.BACKUP_TABLE, prob=0.7)
    regular, backups = saved_rows(db, "margin"), saved_rows(db, "margin", forecast.BACKUP_TABLE)
    picks = {g["game_id"]: g for g in server.tonight(fake_db)["games"]}
    assert picks[today[0]]["locked_pick"] == backups[today[0]] and picks[today[0]]["locked_pick"]["backup"] is True
    assert all(picks[gid]["locked_pick"] == regular[gid] and not picks[gid]["locked_pick"]["backup"]
               for gid in today[1:])
    # 'locked' is a regular save (the page's 'N locked'): a game graded on its backup isn't
    assert [gid for gid, g in picks.items() if not g["locked"]] == [today[0]]
    past = {g["game_id"]: g for g in server.tonight(before)["games"]}
    assert all(past[gid]["locked_pick"] == backups[gid] and not past[gid]["locked"] for gid in played)
    assert all(g["locked_pick"] is None for gid, g in past.items() if gid not in played)
    # The log grades the day before's two on their backups and marks them, as it marks today's backup.
    sent = server.log()
    rows = sent["rows"]
    assert sum(r["backup"] for r in rows) == 3
    assert [r["backup"] and r["hit"] is not None for r in rows if r["date"] == before] == [True, True]
    # Those two pairs of backups are compared apart, on a line of their own: never in the switch rule's numbers.
    h2h = sent["head_to_head"]
    assert (h2h["games"], h2h["rule"]["games"], h2h["backup"]["games"]) == (0, 0, 2)
    assert h2h["backup_line"].startswith("Backup saves (not counted toward the switch rule): margin vs margin2 on 2 "
                                         "graded games: Brier ")
    with closing(store.connect(db)) as conn:
        assert h2h["backup_line"] == forecast.backup_line(forecast.head_to_head(conn, "margin", "margin2"))
    json.dumps(sent, allow_nan=False)


def test_saved_picks_read_a_database_without_the_backup_table(fake_db):
    # The server's own connections make the table (store.connect); a database no write has opened since has none.
    db = server.load_config().database
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(f"DROP TABLE {forecast.BACKUP_TABLE}")
        assert not forecast.has_backup_table(conn)
        assert server._saved_picks(conn, fake_db, "margin") == saved_rows(db, "margin")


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


# --- the NBA Cup panel: a small league whose 2026 Cup goes as the real one did ---------------------

# abbreviation: (team id, name). Three groups of three in each conference (the real Cup has five
# teams a group), so the group winners and the wild card are the real 2026 field.
CUP_TEAMS = {
    "DET": (1610612765, "Detroit Pistons"), "BOS": (1610612738, "Boston Celtics"), "NYK": (1610612752, "New York Knicks"),
    "ATL": (1610612737, "Atlanta Hawks"), "MIA": (1610612748, "Miami Heat"), "CHI": (1610612741, "Chicago Bulls"),
    "PHI": (1610612755, "Philadelphia 76ers"), "TOR": (1610612761, "Toronto Raptors"), "ORL": (1610612753, "Orlando Magic"),
    "DAL": (1610612742, "Dallas Mavericks"), "SAS": (1610612759, "San Antonio Spurs"),
    "LAL": (1610612747, "Los Angeles Lakers"), "POR": (1610612757, "Portland Trail Blazers"),
    "GSW": (1610612744, "Golden State Warriors"), "DEN": (1610612743, "Denver Nuggets"),
    "MEM": (1610612763, "Memphis Grizzlies"), "PHX": (1610612756, "Phoenix Suns"), "OKC": (1610612760, "Oklahoma City Thunder"),
}
# Each group: the winner beats the other two by `by` points, the runner-up beats the third by `then`.
# The winners' margins seed them (DET, ATL, PHI; DAL, POR, MEM), and BOS and SAS are the best runners-up.
CUP_GROUPS = [("East Group A", "DET", "BOS", "NYK", 20, 18), ("East Group B", "ATL", "MIA", "CHI", 12, 3),
              ("East Group C", "PHI", "TOR", "ORL", 6, 2), ("West Group A", "DAL", "SAS", "LAL", 20, 18),
              ("West Group B", "POR", "GSW", "DEN", 12, 3), ("West Group C", "MEM", "PHX", "OKC", 6, 2)]
# The real 2026 knockout games, in date order: game id, date, home, away, points, arena, city.
CUP_KNOCKOUTS = [
    ("0022601202", "2026-12-04", "ATL", "PHI", 107, 98, "State Farm Arena", "Atlanta"),
    ("0022601203", "2026-12-04", "DAL", "SAS", 122, 129, "American Airlines Center", "Dallas"),
    ("0022601201", "2026-12-05", "DET", "BOS", 103, 117, "Little Caesars Arena", "Detroit"),
    ("0022601204", "2026-12-05", "POR", "MEM", 88, 102, "Moda Center", "Portland"),
    ("0022601229", "2026-12-08", "ATL", "BOS", 97, 111, "State Farm Arena", "Atlanta"),
    ("0022601230", "2026-12-08", "MEM", "SAS", 91, 109, "FedExForum", "Memphis"),
    ("0062600001", "2026-12-11", "BOS", "SAS", 94, 84, "Hinkle Fieldhouse", "Indianapolis"),
]


def cup_game(game_id, day, home, away, home_pts, away_pts, played=True, stage="group", group=None, arena=None, city=None):
    """One 2026 Cup game as the games table stores it (the final: game type cup_final, at a neutral site)."""
    return {"game_id": game_id, "season": 2026, "game_date": day, "tip_utc": f"{day}T23:30:00Z",
            "game_type": "cup_final" if stage == "final" else "regular", "status": "final" if played else "scheduled",
            "home_team_id": CUP_TEAMS[home][0], "away_team_id": CUP_TEAMS[away][0],
            "home_pts": home_pts if played else None, "away_pts": away_pts if played else None,
            "overtime_periods": 0 if played else None, "neutral_site": int(stage == "final"),
            "arena_name": arena, "arena_city": city, "cup_stage": stage, "cup_group": group}


def cup_league(db, played: int, groups_done: bool = True, sims: int = 2000):
    """A small league in a new database at `db`: 2024 and 2025 for the margin model to train on,
    then 2026, whose Cup goes as the real one did, with its first `played` knockout games final
    (of 7, the final last). As on the real schedule, a round's games are on it once the round
    before is over. groups_done=False leaves the last group game unplayed and no knockout game on
    the schedule. Returns the config, with `sims` simulated Cups."""
    league = synthetic_games(seasons=(2024, 2025, 2026), teams=len(CUP_TEAMS), days=30)
    real = dict(zip(sorted(set(league.home_team_id)), (tid for tid, _ in CUP_TEAMS.values())))
    league = league.assign(home_team_id=league.home_team_id.map(real), away_team_id=league.away_team_id.map(real))
    rows = []
    for k, (group, first, second, third, by, then) in enumerate(CUP_GROUPS):
        for j, (day, home, away, margin) in enumerate((("2026-11-20", first, second, by), ("2026-11-22", third, first, -by),
                                                       ("2026-11-24", second, third, then))):
            unplayed = not groups_done and k == len(CUP_GROUPS) - 1 and j == 2
            rows.append(cup_game(f"00226090{3 * k + j:02d}", day, home, away, 100 + max(margin, 0),
                                 100 + max(-margin, 0), played=not unplayed, group=group))
    on_schedule = 0 if not groups_done else 4 if played < 4 else 6 if played < 6 else 7
    for n, (game_id, day, home, away, home_pts, away_pts, arena, city) in enumerate(CUP_KNOCKOUTS[:on_schedule]):
        rows.append(cup_game(game_id, day, home, away, home_pts, away_pts, played=n < played,
                             stage="final" if n == 6 else "knockout", arena=arena, city=city))
    conn = store.connect(db)
    store.upsert(conn, "games", pd.concat([league, pd.DataFrame(rows)], ignore_index=True), ["game_id"])
    store.upsert(conn, "team_seasons", pd.DataFrame([{"season": 2026, "team_id": tid, "team_abbr": abbr, "team_name": name}
                                                     for abbr, (tid, name) in CUP_TEAMS.items()]), ["season", "team_id"])
    conn.close()
    return replace(load_config(), database=db, elo=EloSettings(1500, 20, 80, 0.33, 26.8, 0.5), main_model="margin",
                   margin=MarginSettings(groups=("home", "strength", "rest", "elo"), train_seasons=3),
                   simulator=SimSettings(sims, 2.0))


def cup_answer(folder, played: int, today: str, groups_done: bool = True, sims: int = 2000) -> dict:
    """/api/cup on a new cup_league (in `folder`) on Eastern date `today`, as the endpoint sends it."""
    cfg = cup_league(folder / "nba.sqlite", played, groups_done, sims)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(server, "load_config", lambda: cfg)
        patch.setattr(forecast, "eastern_today", lambda now_utc=None: date.fromisoformat(today))
        server._cache.clear()
        try:
            return json.loads(json.dumps(server.cup(), allow_nan=False))
        finally:
            server._cache.clear()


@pytest.fixture(scope="module")
def cup_answers(tmp_path_factory):
    """/api/cup at each stage of the small league's 2026 Cup: with one group game left (fewer
    simulations: each replays the group stage), the morning the knockouts began (Dec 4), after
    that day's two quarterfinals, and after the final."""
    answer = lambda played, today, **kw: cup_answer(tmp_path_factory.mktemp("cup"), played, today, **kw)
    return {"groups": answer(0, "2026-11-24", groups_done=False, sims=200), "before": answer(0, "2026-12-04"),
            "under way": answer(2, "2026-12-04"), "over": answer(7, "2026-12-13")}


def test_before_the_knockouts_the_cup_has_its_bracket_and_quarterfinals_to_play(cup_answers):
    cup = cup_answers["before"]
    pairs = {c: [[side["team"] for side in pair] for pair in b["quarters"]] for c, b in cup["bracket"].items()}
    assert pairs == {"East": [["DET", "BOS"], ["ATL", "PHI"]], "West": [["DAL", "SAS"], ["POR", "MEM"]]}
    # The quarterfinals are on the schedule, with no score and no winner yet: the odds are today's.
    assert [(g["round"], g["conference"], g["date"], g["away"]["team"], g["home"]["team"], g["arena"])
            for g in cup["knockouts"]] == [
        ("QF", "East", "2026-12-04", "PHI", "ATL", "State Farm Arena"),
        ("QF", "West", "2026-12-04", "SAS", "DAL", "American Airlines Center"),
        ("QF", "East", "2026-12-05", "BOS", "DET", "Little Caesars Arena"),
        ("QF", "West", "2026-12-05", "MEM", "POR", "Moda Center")]
    assert all(g["status"] == "scheduled" and g["winner"] is None and g["home"]["pts"] is None
               and g["away"]["pts"] is None for g in cup["knockouts"])
    assert cup["odds_as_of"] is None and cup["over"] is False and cup["group_games"] == {"played": 18, "total": 18}
    assert len(cup["contenders"]) == 8 and sum(c["champion"] for c in cup["contenders"]) == pytest.approx(1, abs=0.001)


def test_the_knockout_games_carry_their_round_score_and_winner(cup_answers):
    games = cup_answers["over"]["knockouts"]
    # A team's first knockout game is its quarterfinal, its second its semifinal.
    assert [(g["round"], g["conference"], g["away"]["team"], g["home"]["team"], g["winner"]) for g in games] == [
        ("QF", "East", "PHI", "ATL", "ATL"), ("QF", "West", "SAS", "DAL", "SAS"), ("QF", "East", "BOS", "DET", "BOS"),
        ("QF", "West", "MEM", "POR", "MEM"), ("SF", "East", "BOS", "ATL", "BOS"), ("SF", "West", "SAS", "MEM", "SAS"),
        ("final", None, "SAS", "BOS", "BOS")]
    assert games[-1] == {"game_id": "0062600001", "round": "final", "conference": None, "date": "2026-12-11",
                         "arena": "Hinkle Fieldhouse", "city": "Indianapolis", "neutral": True, "status": "final",
                         "home": {"id": 1610612738, "team": "BOS", "name": "Boston Celtics", "pts": 94},
                         "away": {"id": 1610612759, "team": "SAS", "name": "San Antonio Spurs", "pts": 84},
                         "winner": "BOS"}
    assert cup_answers["over"]["over"] is True
    # Partway: the two quarterfinals played have their score, the two still to play none.
    under_way = cup_answers["under way"]
    assert [(g["winner"], g["home"]["pts"], g["away"]["pts"]) for g in under_way["knockouts"]] == [
        ("ATL", 107, 98), ("SAS", 122, 129), (None, None, None), (None, None, None)]
    assert under_way["over"] is False


def test_once_a_knockout_game_is_played_the_odds_are_the_ones_from_before_the_knockouts(cup_answers):
    # The simulator plays every knockout game itself, so it can't follow their results. Once one is
    # played, the odds are the ones the page showed the morning the knockouts began (Dec 4), within
    # half a point: each team's strength is from before its first knockout game, and a Dec 5 team's
    # moves a little with the Dec 4 results. Today's odds after the final are 3 points off.
    before = {c["team"]: c for c in cup_answers["before"]["contenders"]}
    for stage in ("under way", "over"):
        cup = cup_answers[stage]
        assert cup["odds_as_of"] == "2026-12-04"
        odds = {c["team"]: c for c in cup["contenders"]}
        assert odds.keys() == before.keys()
        assert max(abs(odds[t][k] - before[t][k]) for t in odds for k in ("win_qf", "win_sf", "champion")) < 0.005
        # The bracket's chances are the same ones.
        sides = [side for b in cup["bracket"].values() for pair in b["quarters"] for side in pair]
        assert all(side["champion"] == odds[side["team"]]["champion"] for side in sides) and len(sides) == 8


def test_during_the_group_stage_the_cup_has_no_bracket_and_counts_the_group_games(cup_answers):
    cup = cup_answers["groups"]
    assert cup["available"] and cup["bracket"] is None and cup["knockouts"] == []
    assert cup["group_games"] == {"played": 17, "total": 18} and cup["odds_as_of"] is None and cup["over"] is False
    assert cup["contenders"] and cup["groups"]


def test_a_season_without_a_cup_says_so(fake_db):
    assert server.cup() == {"available": False, "model": "margin"}


def test_the_logs_challenger_column_never_pairs_a_regular_save_with_a_backup(fake_db):
    # The day before fake_db: margin's regular save of a played game, and margin2's only save of it a backup.
    # The log grades margin on its save, but leaves the margin2 column empty rather than set the two side by side.
    db = server.load_config().database
    before = (date.fromisoformat(fake_db) - timedelta(days=1)).isoformat()
    with closing(sqlite3.connect(db)) as conn, conn:
        gid = conn.execute("SELECT game_id FROM games WHERE game_date = ? AND status = 'final' ORDER BY game_id",
                           (before,)).fetchone()[0]
        conn.execute("DELETE FROM predictions WHERE game_id = ?", (gid,))
        save(conn, "margin", gid, f"{before}T23:00:00Z")
        save(conn, "margin2", gid, f"{before}T17:01:00Z", forecast.BACKUP_TABLE, prob=0.7)
        away, home = conn.execute("SELECT away_team_id, home_team_id FROM games WHERE game_id = ?", (gid,)).fetchone()
    teams = forecast.team_lookup(sqlite3.connect(db))
    (row,) = [r for r in server.log(limit=500)["rows"] if r["date"] == before and r["away"] == teams[away]["abbr"]
              and r["home"] == teams[home]["abbr"]]
    assert (row["backup"], row["challenger_prob"]) == (False, None)
