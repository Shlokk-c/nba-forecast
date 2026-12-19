"""margin2 in the product, next to elo and margin: locked by the same rule, shown by `nba
today`, `nba log`, `nba backtest` and the dashboard, and never costing elo or margin
anything when it fails or is turned off.

A small league in a temp database, as small as margin2 allows: 8 teams that all play every
day, a 126-day 2019-20 (504 games, just over the 500 a season's fit needs) and the first 40
days of 2020-21, whose last 6 are not played yet (2020-11-23 is "today"); player box scores
and injury reports throughout. With one earlier season, 2020-21 gets margin2's first level
only: its stack has no history yet (test_margin2.py covers the stack).
"""

import inspect
import io
import json
import random
import re
import shutil
import sqlite3
import threading
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_arenas, synthetic_games, synthetic_team_box, with_home_cities
from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from rich.console import Console
from typer.testing import CliRunner

from nbaforecast import cli, forecast
from nbaforecast.config import EloSettings, Splits, load_config
from nbaforecast.dashboard import server
from nbaforecast.data import store
from nbaforecast.eval import backtest
from nbaforecast.features import build
from nbaforecast.models import margin2 as margin2_model

SEASONS = (2019, 2020)
TODAY = "2020-11-23"                                    # the first day not played yet
LAST_NIGHT = "2020-11-22"
NOW = datetime(2020, 11, 23, 12, tzinfo=timezone.utc)   # 7 am Eastern: tonight's 4 games tip at 23:30 UTC
YELLOW = "\x1b[33m"                                     # how rich starts a [yellow] line
MINUTES = [38, 36, 34, 32, 30, 28, 24, 18]
SHARES = [0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05]
ABBRS = ["ATL", "BOS", "CHI", "MIA", "DAL", "DEN", "LAL", "PHX"]   # four East, four West: the stakes need both


def league(seed=3):
    """The raw tables, shaped as the database stores them."""
    games = pd.concat([synthetic_games((2019,), teams=8, days=126, seed=seed),
                       synthetic_games((2020,), teams=8, days=40, seed=seed, scheduled_days=6)], ignore_index=True)
    arenas = synthetic_arenas(games)
    games = with_home_cities(games, arenas).assign(overtime_periods=np.where(games["status"] == "final", 0.0, np.nan))
    rng = random.Random(seed)
    players, reports = [], []
    for g in games.itertuples(index=False):
        published = (datetime.fromisoformat(g.tip_utc[:-1]) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for team, pts, opp in ((g.home_team_id, g.home_pts, g.away_pts), (g.away_team_id, g.away_pts, g.home_pts)):
            for slot, (minutes, share) in enumerate(zip(MINUTES, SHARES)):
                player = team * 10 + slot
                sits = rng.random() < (0.15 if slot == 0 else 0.08)
                if (sits and rng.random() < 0.8) or rng.random() < 0.03:
                    reports.append({"published_utc": published, "game_date": g.game_date, "team_id": team,
                                    "team_name": f"Team {team}", "player_id": player, "player_name": f"Player {player}",
                                    "status": "Out" if sits else "Questionable"})
                if sits or g.status != "final":
                    continue
                points = round(pts * share)
                players.append({"game_id": g.game_id, "player_id": player, "player_name": f"Player {player}",
                                "team_id": team, "minutes": float(minutes), "pts": points, "fgm": points // 2,
                                "ftm": points % 2, "fga": points // 2 + 4, "fta": points % 2 + 1, "fg3m": 0, "dreb": 4,
                                "oreb": 1, "ast": 3, "stl": 1, "blk": 0, "pf": 2, "tov": 2,
                                "plus_minus": (pts - opp) * minutes / 48})
    teams = sorted(arenas["team_id"])
    team_seasons = pd.DataFrame([{"season": s, "team_id": t, "team_abbr": a, "team_name": f"Team {a}"}
                                 for s in SEASONS for t, a in zip(teams, ABBRS)])
    box = synthetic_team_box(games)
    box["is_home"] = (box["team_id"] == box["game_id"].map(games.set_index("game_id")["home_team_id"])).astype(int)
    return games, box, arenas, pd.DataFrame(players), pd.DataFrame(reports), team_seasons


def config_for(db, reports_dir, **changes):
    base = load_config()
    m2 = replace(base.margin2, schedule=replace(base.margin2.schedule, stakes_sims=100))   # quicker stakes
    cfg = replace(base, database=db, reports_dir=reports_dir, elo=EloSettings(1500, 20, 80, 0.33, 26.8, 0.5),
                  main_model="margin", margin2=m2, splits=Splits((2017, 2018), (2019, 2020), (2021, 2023)))
    return replace(cfg, **changes)


@pytest.fixture(scope="module")
def league_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("league") / "nba.sqlite"
    conn = store.connect(path)
    games, box, arenas, players, reports, team_seasons = league()
    store.upsert(conn, "games", games, ["game_id"])
    store.upsert(conn, "team_box", box, ["game_id", "team_id"])
    store.upsert(conn, "player_box", players, ["game_id", "player_id"])
    store.replace_table(conn, "injury_reports", reports)
    store.replace_table(conn, "arenas", arenas)
    store.upsert(conn, "team_seasons", team_seasons, ["season", "team_id"])
    conn.close()
    return path


@pytest.fixture(scope="module")
def models(league_db, tmp_path_factory):
    """run_models on the league, margin2 included: computed once, only read by the tests."""
    conn = store.connect(league_db)
    out = forecast.run_models(conn, config_for(league_db, tmp_path_factory.mktemp("reports")))
    conn.close()
    return out


@pytest.fixture
def db(league_db, tmp_path):
    """A copy of the league for a test that writes (locks, meta, reports)."""
    path = tmp_path / "nba.sqlite"
    shutil.copy(league_db, path)
    return path


@pytest.fixture
def run_cli(monkeypatch):
    """`nba ...` against the given config, printed wide enough that no line wraps."""
    monkeypatch.setattr(cli, "console", Console(width=400))

    def run(cfg, *args):
        monkeypatch.setattr(cli, "load_config", lambda: cfg)
        return CliRunner().invoke(cli.app, list(args))
    return run


@pytest.fixture
def dashboard(monkeypatch):
    def point_at(cfg):
        monkeypatch.setattr(server, "load_config", lambda: cfg)
        server._cache.clear()
        return server
    yield point_at
    server._cache.clear()


def as_json(payload):
    """What the endpoint sends: FastAPI's encoder, then a strict JSON response (no NaN)."""
    return json.loads(JSONResponse(jsonable_encoder(payload)).body)


def locked(conn):
    return pd.read_sql_query("SELECT * FROM predictions ORDER BY model, game_id", conn)


def test_margin2_runs_next_to_elo_and_margin_on_the_tables_loaded_once(league_db, models, tmp_path):
    cfg = config_for(league_db, tmp_path)
    assert list(models) == ["elo", "margin", "margin2"] and models.skipped == {}
    conn = store.connect(league_db)
    # margin2 for the latest season only, on the plain table plus margin2's inputs (elo and margin
    # are compared with a run without margin2 in test_turned_off_margin2_is_skipped_everywhere).
    full = build.build_from_db(conn, cfg.elo, None, cfg.margin2)
    alone = margin2_model.run_margin2(full, cfg.margin2, (2020, 2020)).predictions
    pd.testing.assert_frame_equal(models["margin2"].predictions, alone, check_exact=True)
    m2 = models["margin2"]
    assert m2.settings == cfg.margin2 and m2.last_result_date == models["elo"].last_result_date == LAST_NIGHT
    assert np.isnan(m2.injury_points)   # its points are per game: injury_points(fc, row)
    # build_from_db is unchanged, and the loaded-once path gives the very same tables.
    tables = build.load_tables(conn)
    plain = build.build_from_tables(tables, cfg.elo)
    assert build.build_from_db(conn, cfg.elo).equals(plain)
    assert build.add_margin2_from_tables(plain, tables, cfg.margin2).equals(full)
    assert tables.has_player_box and not replace(tables, player_box=tables.player_box.iloc[0:0]).has_player_box


def test_margin2_is_locked_with_the_others_under_the_same_rule(db, models):
    conn = store.connect(db)
    last_night = f"UPDATE games SET status = ? WHERE game_date = '{LAST_NIGHT}'"
    conn.execute(last_night, ("scheduled",))
    conn.commit()
    assert forecast.lock_all(conn, models, NOW) == {"elo": 0, "margin": 0, "margin2": 0}   # last night not final
    conn.execute(last_night, ("final",))
    conn.commit()
    assert forecast.lock_all(conn, models, NOW) == {"elo": 4, "margin": 4, "margin2": 4}
    rows = locked(conn)
    assert (rows["game_date"] == TODAY).all() and rows["locked_at_utc"].eq("2020-11-23T12:00:00Z").all()
    by_model = rows.groupby("model")["game_id"].apply(list)
    assert by_model["margin2"] == by_model["margin"] == by_model["elo"]
    mine = rows[rows["model"] == "margin2"].set_index("game_id")
    expected = models["margin2"].predictions.set_index("game_id").loc[mine.index]
    np.testing.assert_allclose(mine["home_prob"], expected["home_prob"], rtol=0, atol=0)
    assert json.loads(mine["settings"].iloc[0]) == json.loads(json.dumps(asdict(models["margin2"].settings)))
    # Insert-only, and nothing after tip-off or for tomorrow.
    assert forecast.lock_all(conn, models, NOW) == {"elo": 0, "margin": 0, "margin2": 0}
    assert forecast.lock_all(conn, models, datetime(2020, 11, 24, 12, tzinfo=timezone.utc)) == \
        {"elo": 0, "margin": 0, "margin2": 0}   # the 21st's games have no score yet: not fresh
    assert locked(conn).equals(rows)


def test_reasons_and_listed_players_for_margin2(models):
    fc = models["margin2"]
    tonight = forecast.slate(fc.predictions, TODAY)
    assert len(tonight) == 4
    listed = 0
    for row in tonight.itertuples():
        got = forecast.reasons_for(fc, row)
        assert got == margin2_model.reasons(row, fc.settings.groups) and got
        assert abs(sum(v for _, v in got) - abs(row.home_margin)) < 0.05 * 10
        assert forecast.injury_points(fc, row) == row.injury_points != 0.0
        for side in ("home", "away"):
            for name, points in forecast.missing_players(fc, row, side):
                value = float(getattr(row, f"missing_{side}").split(f"{name} (")[1].split(")")[0])
                assert points == pytest.approx(value * row.injury_points) and abs(points) >= 0.05
                listed += 1
    assert listed   # some player is listed tonight, worth more than 0.0 points
    margin = models["margin"]
    row = next(forecast.slate(margin.predictions, TODAY).itertuples())
    assert forecast.injury_points(margin, row) == margin.injury_points


@pytest.mark.parametrize("broken", ["inputs", "run"])
def test_a_margin2_failure_costs_elo_and_margin_nothing(broken, db, models, monkeypatch, tmp_path, run_cli, dashboard):
    def boom(*args, **kwargs):
        raise RuntimeError("boom in margin2")

    if broken == "inputs":
        monkeypatch.setattr(build, "add_margin2_features", boom)
    else:
        monkeypatch.setattr(margin2_model, "run_margin2", boom)
    cfg = config_for(db, tmp_path / "reports")
    conn = store.connect(db)
    failed = forecast.run_models(conn, cfg)
    assert list(failed) == ["elo", "margin"] and failed.skipped == {"margin2": "RuntimeError: boom in margin2"}
    for name in ("elo", "margin"):
        pd.testing.assert_frame_equal(failed[name].predictions, models[name].predictions, check_exact=True)
    assert forecast.lock_all(conn, failed, NOW) == {"elo": 4, "margin": 4}
    assert set(locked(conn)["model"]) == {"elo", "margin"}
    if broken == "run":
        return   # the command line and the dashboard once are enough

    out = run_cli(cfg, "today", "--date", TODAY)
    assert out.exit_code == 0, out.output
    assert "margin2 skipped: RuntimeError: boom in margin2" in out.output and "margin model" in out.output
    monkeypatch.setattr(forecast, "run_models", lambda *a, **k: failed)   # the same run, to save time
    out = run_cli(cfg, "today", "--model", "margin2", "--date", TODAY)
    assert out.exit_code == 1 and "No forecasts from model 'margin2': RuntimeError: boom in margin2" in out.output

    # `nba update` (downloads stubbed out) still locks elo and margin and prints the warning.
    from nbaforecast.data import injuries
    monkeypatch.setattr(cli, "run_update", lambda *a, **k: type("Report", (), {"seasons": [], "requests_made": 0})())
    monkeypatch.setattr(cli, "_print_checks", lambda conn: 0)
    monkeypatch.setattr(injuries, "fetch_latest", lambda *a, **k: None)
    monkeypatch.setattr(forecast, "lock_all", lambda conn, models, now_utc=None, **k: {name: 4 for name in models})
    out = run_cli(cfg, "update")
    assert out.exit_code == 0, out.output
    assert "Prediction log: 4 elo, 4 margin new forecast(s) saved." in out.output
    assert "margin2 skipped: RuntimeError: boom in margin2" in out.output

    api = dashboard(cfg)
    assert api.status()["challenger"]["state"] == "computing"   # not tried yet
    ch = api.challenger(TODAY)
    assert ch["available"] is False and ch["reason"] == "RuntimeError: boom in margin2"
    status = api.status()
    assert status["challenger"] == {"model": "margin2", "state": "failed: RuntimeError: boom in margin2",
                                    "no_peeking": "not run yet"}
    assert status["model"] == "margin"
    t = api.tonight(TODAY)
    assert len(t["games"]) == 4 and all(g["locked"] for g in t["games"])
    assert api.health("margin2")["available"] is False and api.health()["model"] == "margin"
    assert api.log()["rows"]


def test_margin2_through_the_command_line(db, models, tmp_path, run_cli, monkeypatch):
    cfg = config_for(db, tmp_path / "reports")
    conn = store.connect(db)
    forecast.lock_all(conn, models, NOW)
    monkeypatch.setattr(forecast, "run_models", lambda *a, **k: models)   # run_models has its own tests

    out = run_cli(cfg, "today", "--model", "margin2", "--date", TODAY)
    assert out.exit_code == 0, out.output
    assert "margin2 model" in out.output and "expected out:" in out.output and "Expected out:" in out.output
    assert "before margin2's correction for absences already in each team's results" in out.output
    shown = next(forecast.slate(models["margin2"].predictions, TODAY).itertuples())
    label, points = forecast.reasons_for(models["margin2"], shown)[0]
    assert f"{points:+.1f}".replace("-", "−") + f" {label}" in out.output   # a minus as Spread writes it
    # Each listed player costs his number times this game's injury_points (never the NaN scalar).
    fc = models["margin2"]
    lists = [(name, points) for row in forecast.slate(fc.predictions, TODAY).itertuples()
             for side in ("away", "home") for name, points in forecast.missing_players(fc, row, side)]
    assert lists and all(f"{name} {cli._cost(points)}" in out.output for name, points in lists)
    assert "+nan" not in out.output and "−nan" not in out.output
    out = run_cli(cfg, "today", "--date", TODAY)   # the main model, with margin2's chance next to Elo's
    assert out.exit_code == 0 and "margin model" in out.output and "the margin2 column margin2's" in out.output
    assert " margin2 " in out.output.splitlines()[[i for i, line in enumerate(out.output.splitlines())
                                                    if "Tip (ET)" in line][0]]

    out = run_cli(cfg, "log", "--model", "margin2")
    assert out.exit_code == 0, out.output
    assert "Prediction log (margin2): 0–0 on 0 graded (4 saved)" in out.output
    assert ("margin vs margin2 on 0 games both locked and graded: Brier — vs — (difference —); 4 more pending"
            in out.output)
    assert "not yet: 0 of 500 shared games" in out.output
    lines = out.output.splitlines()   # the dashboard's sentence, just above the numbers
    i = [n for n, line in enumerate(lines) if line.startswith("margin vs margin2 on 0 games")][0]
    assert lines[i - 1] == "Shared games so far: 0 of the 500 that decide the switch; too early to call."
    conn.execute("UPDATE games SET status = 'final', home_pts = 110, away_pts = 100 WHERE game_date = ?", (TODAY,))
    conn.commit()
    out = run_cli(cfg, "log")
    assert "margin vs margin2 on 4 games both locked and graded" in out.output and "not yet: 4 of 500" in out.output
    assert run_cli(cfg, "log", "--model", "elo").output.count("both locked") == 0   # only the main model and margin2
    assert run_cli(cfg, "log", "--model", "margn").exit_code == 1


@pytest.mark.parametrize("args, real_splits", [
    (["--final-test"], False), (["--seasons", "2019-2021"], False), (["--seasons", "2021"], False),
    (["--seasons", "2019-2020", "--final-test"], False),
    (["--seasons", "2019-2024"], True), (["--seasons", "2024-2026"], True),   # the real test seasons: 2024-2026
])
def test_backtest_refuses_the_test_seasons_for_margin2(args, real_splits, db, tmp_path, run_cli, monkeypatch):
    def no_work(*a, **k):
        raise AssertionError("refused before any work")
    monkeypatch.setattr(cli, "_connect", no_work)
    monkeypatch.setattr(build, "load_tables", no_work)
    cfg = config_for(db, tmp_path / "reports")
    if real_splits:
        cfg = replace(cfg, splits=load_config().splits)
        assert cfg.splits.test[0] == 2024
    out = run_cli(cfg, "backtest", "--model", "margin2", *args)
    assert out.exit_code == 1
    assert "one-time test-season check is only run when you ask for it" in out.output
    assert "the switch to margin2 is decided in the live prediction log" in out.output


def test_backtest_margin2_end_to_end(db, tmp_path, run_cli):
    cfg = config_for(db, tmp_path / "reports")
    out = run_cli(cfg, "backtest", "--model", "margin2")
    assert out.exit_code == 0, out.output
    assert "Backtest 2019-20 to 2020-21" in out.output and "By season" in out.output and "Calibration gap" in out.output
    assert out.output.count("later changed:") == 2 and "changed columns: none" in out.output
    assert "margin2 rebuilt): pass" in out.output
    conn = store.connect(db)
    assert store.get_meta(conn, "no_peeking_margin2").startswith("pass ")
    logged = pd.read_csv(cfg.reports_dir / "experiments.csv")
    assert list(logged["model"]) == ["margin2"] and list(logged["seasons"]) == ["2019-2020"]
    assert (cfg.reports_dir / "margin2_calibration_2019-2020.png").exists()


def test_the_dashboard_shows_the_challenger(db, models, tmp_path, dashboard):
    cfg = config_for(db, tmp_path / "reports")
    conn = store.connect(db)
    forecast.lock_all(conn, models, NOW)
    store.set_meta(conn, "no_peeking_margin2", "pass 2026-11-30")
    api = dashboard(cfg)
    before = api.status()
    assert before["challenger"] == {"model": "margin2", "state": "computing", "no_peeking": "pass 2026-11-30"}
    assert before["settings"]["groups"] == list(cfg.margin.groups) and before["odds_model"] == "margin"
    t = api.tonight(TODAY)
    assert t["model"] == "margin" and t["challenger"] == "margin2" and t["out_label"] == "out"
    assert "margin2" not in api._cache   # tonight never waits for margin2

    ch = as_json(api.challenger(TODAY))
    assert ch["available"] and ch["model"] == "margin2" and ch["date"] == TODAY and ch["out_label"] == "expected out"
    fc = models["margin2"]
    expected = forecast.slate(fc.predictions, TODAY)
    assert [g["game_id"] for g in ch["games"]] == list(expected["game_id"])
    for g, row in zip(ch["games"], expected.itertuples()):
        assert g["home_prob"] == round(row.home_prob, 4) and g["locked"]
        assert g["reasons"] == [{"label": k, "points": round(v, 1)} for k, v in forecast.reasons_for(fc, row)[:4]]
        listed = forecast.missing_players(fc, row, "home")
        assert g["out_home"] == [{"name": n, "points": round(v, 1)} for n, v in listed]
    assert any(g["out_home"] or g["out_away"] for g in ch["games"])
    assert api.status()["challenger"]["state"] == "ready"

    health = as_json(api.health("margin2"))
    assert health["available"] and health["label"] == "margin2 (challenger), validation 2019-20 to 2020-21"
    assert health["model"] == "margin2" and {"margin2", "elo", "always_home"} <= set(health["summary"])
    assert "final_test" not in health
    assert as_json(api.health())["model"] == "margin"
    with pytest.raises(HTTPException):
        api.health("elo")

    # One more locked pair where margin picks the road team (30% for the home team, margin2 45%).
    game = conn.execute("SELECT game_id, game_date, tip_utc, home_team_id, away_team_id FROM games "
                        "WHERE game_date = '2020-11-24' ORDER BY game_id LIMIT 1").fetchone()
    for model, prob in (("margin", 0.30), ("margin2", 0.45)):
        conn.execute("INSERT INTO predictions VALUES (?, ?, '2020-11-24T12:00:00Z', ?, ?, ?, ?, ?, -3.0, NULL, NULL, "
                     "'2020-11-23', '{}')", (game[0], model, game[2], game[1], game[3], game[4], prob))
    conn.commit()
    log = as_json(api.log())
    assert log["challenger"]["model"] == "margin2" and log["challenger"]["summary"]["locked"] == 5
    assert log["head_to_head"]["games"] == 0 and log["head_to_head"]["pending"] == 5
    assert log["head_to_head"]["rule"]["verdict"] == "not yet: 0 of 500 shared games"
    # Each row's margin2 chance is for the main model's pick: flipped when the pick is the road team.
    teams = forecast.team_lookup(conn)
    theirs = {(e.game_date, teams[e.home_team_id]["abbr"]): e.home_prob
              for e in forecast.prediction_log(conn, "margin2").itertuples()}
    road = [r for r in log["rows"] if r["pick"] == r["away"]]
    assert road and road[0]["challenger_prob"] == 0.55
    for r in log["rows"]:
        prob = theirs[(r["date"], r["home"])]
        assert r["challenger_prob"] == round(prob if r["pick"] == r["home"] else 1 - prob, 4)


def test_turned_off_margin2_is_skipped_everywhere(db, models, tmp_path, run_cli, dashboard, monkeypatch):
    cfg = config_for(db, tmp_path / "reports")
    cfg = replace(cfg, margin2=replace(cfg.margin2, enabled=False))
    conn = store.connect(db)
    off = forecast.run_models(conn, cfg)
    assert list(off) == ["elo", "margin"] and off.skipped == {}
    for name in ("elo", "margin"):   # with margin2 on, exactly the same
        pd.testing.assert_frame_equal(models[name].predictions, off[name].predictions, check_exact=True)
        assert models[name].injury_points == off[name].injury_points
    assert forecast.lock_all(conn, off, NOW) == {"elo": 4, "margin": 4}

    monkeypatch.setattr(forecast, "run_models", lambda *a, **k: off)   # the same run, to save time
    out = run_cli(cfg, "today", "--date", TODAY)
    assert out.exit_code == 0 and "skipped" not in out.output and "margin2" not in out.output
    out = run_cli(cfg, "today", "--model", "margin2", "--date", TODAY)
    assert out.exit_code == 1 and "turned off in config.yaml (margin2.enabled: false)" in out.output
    out = run_cli(cfg, "backtest", "--model", "margin2")
    assert out.exit_code == 1 and "turned off" in out.output

    api = dashboard(cfg)
    assert api.status()["challenger"]["state"] == "off"
    assert api.challenger(TODAY) == {"available": False, "model": "margin2", "reason": forecast.MARGIN2_OFF,
                                     "date": TODAY, "games": [], "notes": []}
    assert api.health("margin2")["available"] is False
    assert not {"margin2", "margin2_features", "health_margin2"} & set(api._cache)


# --- the no-peeking verdict: every way a cutoff can fail ---------------------------------------

CUTOFFS = ["2020-10-31", "2020-11-11"]
PASSED = {"checked": 90, "changed": 0, "changed_columns": [], "max_diff": 0.0, "later_games": 40, "later_changed": 33}


def test_a_truncation_check_passes_only_with_nothing_changed_and_teeth():
    assert backtest.truncation_passed(PASSED)
    assert not backtest.truncation_passed({**PASSED, "later_changed": 0})   # it couldn't have seen a leak
    assert not backtest.truncation_passed({**PASSED, "changed": 1, "changed_columns": ["home_prob"]})


@pytest.mark.parametrize("first, second, lines", [
    (PASSED, PASSED, ["pass", "pass"]),
    (PASSED, {**PASSED, "later_changed": 0}, ["pass", "FAIL"]),
    ({**PASSED, "changed": 2, "changed_columns": ["c_player_strength", "home_prob"]}, PASSED, ["FAIL", "pass"]),
    (ValueError("nothing to check at 2020-10-31: no margin2 forecast is dated on or before it"), PASSED,
     ["FAIL (ValueError: nothing to check at 2020-10-31", "pass"]),
    (KeyError("pr_diff"), KeyError("pr_diff"), ["FAIL (KeyError: 'pr_diff')", "FAIL (KeyError: 'pr_diff')"]),
])
def test_the_no_peeking_verdict_needs_both_cutoffs_to_pass(first, second, lines, league_db, monkeypatch):
    seen = []

    def check(*args):
        seen.append(args[8])
        result = (first, second)[len(seen) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(backtest, "truncation_check_margin2", check)
    monkeypatch.setattr(cli, "console", Console(width=400, file=io.StringIO()))
    cfg = config_for(league_db, None)
    passed = cli._margin2_no_peeking(build.load_tables(store.connect(league_db)), cfg, CUTOFFS)
    printed = cli.console.file.getvalue().splitlines()
    assert seen == CUTOFFS   # the second cutoff is checked even after the first fails
    assert passed == (lines == ["pass", "pass"])
    assert len(printed) == 2 and all(line.strip().startswith(f"{cutoff}: ") for line, cutoff in zip(printed, CUTOFFS))
    for line, verdict in zip(printed, lines):
        assert line.rstrip().endswith(verdict) if verdict in ("pass", "FAIL") else f": {verdict}" in line


def test_a_failed_no_peeking_check_is_saved_as_a_fail(db, tmp_path, run_cli, monkeypatch):
    conn = store.connect(db)
    store.set_meta(conn, "no_peeking_margin2", "pass 2026-11-01")   # an earlier pass is replaced
    toothless = iter([PASSED, {**PASSED, "later_changed": 0}])
    monkeypatch.setattr(backtest, "truncation_check_margin2", lambda *a, **k: next(toothless))
    cfg = config_for(db, tmp_path / "reports")
    out = run_cli(cfg, "backtest", "--model", "margin2")
    assert out.exit_code == 1 and isinstance(out.exception, SystemExit), out.output
    assert "margin2 rebuilt): FAIL" in out.output
    assert re.fullmatch(r"FAIL \d{4}-\d{2}-\d{2}", store.get_meta(conn, "no_peeking_margin2"))
    assert list(pd.read_csv(cfg.reports_dir / "experiments.csv")["model"]) == ["margin2"]   # the run is still logged


def test_a_planted_peek_at_the_next_days_results_fails_the_check(db, tmp_path, run_cli, monkeypatch):
    real = build.player_rating_features

    def peeking(games, *args, **kwargs):   # player ratings that also read the next day's results
        out = real(games, *args, **kwargs)
        finals = games[games["status"] == "final"]
        by_day = (finals["home_pts"] - finals["away_pts"]).groupby(finals["game_date"]).mean()
        next_day = (pd.to_datetime(games["game_date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
        peek = dict(zip(games["game_id"], next_day.map(by_day).fillna(0.0)))
        return out.assign(pr_diff=out["pr_diff"] + out["game_id"].map(peek).fillna(0.0) * 0.05)

    monkeypatch.setattr(build, "player_rating_features", peeking)
    cfg = config_for(db, tmp_path / "reports")
    out = run_cli(cfg, "backtest", "--model", "margin2")
    assert out.exit_code == 1, out.output
    changed = re.findall(r"checked, ([\d,]+) changed, changed columns: (.*), later changed: .* (pass|FAIL)$",
                         out.output, re.M)
    assert len(changed) == 2 and all(int(n.replace(",", "")) > 0 and "home_prob" in columns and verdict == "FAIL"
                                     for n, columns, verdict in changed)
    assert "margin2 rebuilt): FAIL" in out.output
    assert store.get_meta(store.connect(db), "no_peeking_margin2").startswith("FAIL ")


# --- `nba backtest --model margin2` on requests it can't serve --------------------------------

@pytest.mark.parametrize("seasons, message", [
    ("2024-26", "give seasons by start year"), ("19-20", "give seasons by start year"),
    ("2019-2020-2021", "give seasons by start year"), ("2020-2019", "the first season comes after the last"),
])
def test_backtest_refuses_seasons_it_cannot_read_before_any_work(seasons, message, db, tmp_path, run_cli, monkeypatch):
    def no_work(*a, **k):
        raise AssertionError("refused before any work")
    monkeypatch.setattr(cli, "_connect", no_work)
    for model in ("margin2", "margin", "elo"):
        out = run_cli(config_for(db, tmp_path / "reports"), "backtest", "--model", model, "--seasons", seasons)
        assert out.exit_code == 1 and isinstance(out.exception, SystemExit) and message in out.output, out.output


def test_backtest_without_anything_to_score_says_so(db, tmp_path, run_cli):
    cfg = config_for(db, tmp_path / "reports")
    out = run_cli(cfg, "backtest", "--model", "margin2", "--seasons", "2019")   # no season before 2019 to train on
    assert out.exit_code == 1 and isinstance(out.exception, SystemExit), out.output
    assert "No margin2 backtest: margin2 has no forecast of a finished game in 2019-2019 to score" in out.output
    conn = store.connect(db)
    conn.execute("DELETE FROM player_box")
    conn.commit()
    out = run_cli(cfg, "backtest", "--model", "margin2")
    assert out.exit_code == 1 and isinstance(out.exception, SystemExit), out.output
    assert "No margin2 backtest: no player box scores in the database yet" in out.output
    assert store.get_meta(conn, "no_peeking_margin2") is None and not (cfg.reports_dir / "experiments.csv").exists()


# --- locking: elo and margin first, then margin2 ------------------------------------------------

def test_elo_and_margin_are_locked_before_margin2_is_built(db, tmp_path, monkeypatch):
    cfg = config_for(db, tmp_path / "reports")
    conn = store.connect(db)
    clock = [NOW]
    monkeypatch.setattr(forecast, "utc_now", lambda: clock[0])
    real, seen = forecast.margin2_forecast, {}

    def margin2_forecast(*args, **kwargs):
        seen["locked so far"] = dict(conn.execute("SELECT model, COUNT(*) FROM predictions GROUP BY model"))
        clock[0] = NOW + timedelta(seconds=40)   # margin2 takes a while to build
        return real(*args, **kwargs)

    monkeypatch.setattr(forecast, "margin2_forecast", margin2_forecast)
    models, saved = forecast.run_and_lock(conn, cfg)
    assert seen["locked so far"] == {"elo": 4, "margin": 4} and saved == {"elo": 4, "margin": 4, "margin2": 4}
    stamps = dict(conn.execute("SELECT model, MAX(locked_at_utc) FROM predictions GROUP BY model"))
    assert stamps == {"elo": "2020-11-23T12:00:00Z", "margin": "2020-11-23T12:00:00Z",
                      "margin2": "2020-11-23T12:00:40Z"}
    assert list(models) == ["elo", "margin", "margin2"] and models.skipped == {}
    h2h = forecast.head_to_head(conn, "margin", "margin2")
    assert (h2h["pending"], h2h["apart"]) == (4, 0)   # one run: compared on all four


def test_a_hard_stop_while_margin2_is_built_keeps_elos_and_margins_locks(db, tmp_path, monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(forecast, "utc_now", lambda: NOW)
    monkeypatch.setattr(forecast, "margin2_forecast", interrupted)
    conn = store.connect(db)
    with pytest.raises(KeyboardInterrupt):
        forecast.run_and_lock(conn, config_for(db, tmp_path / "reports"))
    assert dict(conn.execute("SELECT model, COUNT(*) FROM predictions GROUP BY model")) == {"elo": 4, "margin": 4}


def test_today_for_an_unavailable_margin2_still_locks_elo_and_margin(db, tmp_path, run_cli, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom in margin2")
    monkeypatch.setattr(build, "add_margin2_features", boom)
    monkeypatch.setattr(forecast, "utc_now", lambda: NOW)
    out = run_cli(config_for(db, tmp_path / "reports"), "today", "--model", "margin2")
    assert out.exit_code == 1 and "No forecasts from model 'margin2': RuntimeError: boom in margin2" in out.output
    assert "Prediction log: 8 new forecast(s) saved (4 elo, 4 margin)." in out.output
    conn = store.connect(db)
    assert dict(conn.execute("SELECT model, COUNT(*) FROM predictions WHERE game_date = ? GROUP BY model",
                             (TODAY,))) == {"elo": 4, "margin": 4}


def test_a_missing_input_costs_margin2_that_game_only(db, models, tmp_path, run_cli, dashboard, monkeypatch):
    # One game on the last day of the schedule loses a stack part: margin2 leaves out that game, not the day.
    far = forecast.slate(models["margin2"].predictions, "2020-11-28")["game_id"].iloc[0]
    real = margin2_model.run_stack

    def blank(*args, **kwargs):
        run = real(*args, **kwargs)
        p = run.predictions
        gap = p["game_id"] == far   # as a missing f_margin: no fast-rating part, so no margin either
        return replace(run, predictions=p.assign(s_fast=p["s_fast"].mask(gap), home_margin=p["home_margin"].mask(gap)))

    monkeypatch.setattr(margin2_model, "run_stack", blank)
    monkeypatch.setattr(forecast, "utc_now", lambda: NOW)
    cfg = config_for(db, tmp_path / "reports")
    conn = store.connect(db)
    run = forecast.run_models(conn, cfg)
    fc = run["margin2"]
    assert run.skipped == {} and far not in set(fc.predictions["game_id"])
    others = models["margin2"].predictions
    pd.testing.assert_frame_equal(fc.predictions, others[others["game_id"] != far].reset_index(drop=True),
                                  check_exact=True)   # every other game exactly as before
    assert fc.notes == [f"no forecast for 1 game with a missing input: {far} (2020-11-28; s_fast, home_margin)"]
    assert forecast.lock_all(conn, run, NOW) == {"elo": 4, "margin": 4, "margin2": 4}   # tonight's games all locked

    shown = dashboard(cfg).challenger("2020-11-28")
    assert shown["notes"] == fc.notes and far not in {g["game_id"] for g in shown["games"]} and shown["games"]
    monkeypatch.setattr(forecast, "run_models", lambda *a, **k: run)
    out = run_cli(cfg, "today", "--date", TODAY)
    assert out.exit_code == 0 and f"margin2: no forecast for 1 game with a missing input: {far}" in out.output


# --- the dashboard: never waiting for margin2, roles after the switch, margin2's health -------

def test_the_dashboard_never_waits_for_margin2(db, models, tmp_path, dashboard, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    cfg = config_for(db, tmp_path / "reports")
    api = dashboard(cfg)
    api._features(), api._models()   # what warm_up builds first
    sections = {"status": api.status, "tonight": lambda: api.tonight(TODAY), "log": api.log, "health": api.health,
                "cup": api.cup, "playoffs": api.playoffs}

    def run(call):
        try:
            return call()
        except Exception as error:   # the 8-team league's playoff bracket is too small: not margin2's business
            return error

    for call in sections.values():   # one after the other: none of them builds margin2
        run(call)
    assert not {name for name in api._cache if "margin2" in name}

    started, release = threading.Event(), threading.Event()
    real = build.add_margin2_from_tables

    def held(*args, **kwargs):
        started.set()
        assert release.wait(60)
        return real(*args, **kwargs)

    monkeypatch.setattr(build, "add_margin2_from_tables", held)
    with ThreadPoolExecutor(max_workers=len(sections) + 1) as pool:
        slow = pool.submit(api.challenger, TODAY)
        assert started.wait(30)
        try:
            answers = {name: pool.submit(run, call) for name, call in sections.items()}
            for name, answer in answers.items():   # each answers while margin2 is being built
                assert answer.result(timeout=30) is not None, name
            assert api.status()["challenger"]["state"] == "computing" and not slow.done()
        finally:
            release.set()
        assert slow.result(timeout=60)["available"]
    assert api.status()["challenger"]["state"] == "ready"


def test_after_the_switch_each_model_is_named_by_its_role(db, models, tmp_path, dashboard, run_cli):
    cfg = config_for(db, tmp_path / "reports", main_model="margin2")
    conn = store.connect(db)
    assert forecast.lock_all(conn, models, NOW, challenger="margin") == {"elo": 4, "margin2": 4, "margin": 4}
    api = dashboard(cfg)
    status = api.status()   # margin2 isn't built yet; tonight waits for it, so it's the one shown
    assert (status["model"], status["main_model"], status["main_state"]) == ("margin2", "margin2", "computing")
    assert status["challenger"]["model"] == "margin" and status["settings"]["groups"] == list(cfg.margin2.groups)
    tonight = api.tonight(TODAY)
    assert (tonight["model"], tonight["challenger"], tonight["out_label"]) == ("margin2", "margin", "expected out")
    assert api.status()["main_state"] == "ready" and api.status()["challenger"]["state"] == "ready"
    challenger = api.challenger(TODAY)
    assert challenger["available"] and challenger["model"] == "margin" and challenger["out_label"] == "out"
    main, other = as_json(api.health()), as_json(api.health("margin"))
    assert (main["model"], main["role"], main["label"]) == ("margin2", "main model",
                                                            "margin2 (main model), validation 2019-20 to 2020-21")
    assert (other["model"], other["role"], other["label"]) == ("margin", "challenger",
                                                               "margin (challenger), validation 2019-20 to 2020-21")
    log = as_json(api.log())
    assert log["model"] == "margin2" and log["challenger"]["model"] == "margin"
    rule = log["head_to_head"]["rule"]
    assert not rule["applies"] and not rule["met"] and rule["verdict"].startswith("does not apply")
    out = run_cli(cfg, "log")
    assert out.exit_code == 0 and "margin2 vs margin on 0 games" in out.output
    assert "Switch rule: does not apply: it is for margin2 replacing margin, and main_model is margin2" in out.output
    assert "Shared games so far" not in out.output   # no progress to show toward a rule that doesn't apply


def test_margin2s_health_never_points_to_the_final_test(db, tmp_path, dashboard, monkeypatch):
    def no_backtest(*a, **k):
        raise AssertionError("never scored on a test season")
    monkeypatch.setattr(server, "backtest_margin2", no_backtest)
    cfg = config_for(db, tmp_path / "reports", splits=Splits((2017, 2018), (2019, 2020), (2020, 2023)))
    health = dashboard(cfg).health("margin2")
    assert health["available"] is False and "margin2 is never backtested on the test seasons" in health["reason"]
    assert "or pass --final-test" not in health["reason"]


# --- the commands' lock order, roles after the switch, and what `nba update` says ------------

@pytest.fixture
def no_downloads(monkeypatch):
    """`nba update` with nothing to download: no new games, every data check passing, no injury report."""
    from nbaforecast.data import injuries
    monkeypatch.setattr(cli, "run_update", lambda *a, **k: type("Report", (), {"seasons": [], "requests_made": 0})())
    monkeypatch.setattr(cli, "_print_checks", lambda conn: 0)
    monkeypatch.setattr(injuries, "fetch_latest", lambda *a, **k: None)


def locked_by_model(db):
    with closing(sqlite3.connect(db)) as look:
        return dict(look.execute("SELECT model, COUNT(*) FROM predictions GROUP BY model"))


@pytest.mark.parametrize("command", ["today", "update"])
def test_the_commands_lock_elo_and_margin_before_margin2_is_built(command, db, tmp_path, run_cli, no_downloads,
                                                                   monkeypatch):
    clock = [NOW]
    monkeypatch.setattr(forecast, "utc_now", lambda: clock[0])
    real, seen = forecast.margin2_forecast, []

    def margin2_forecast(*args, **kwargs):   # margin2's build starts: what is in the log by now?
        seen.append(locked_by_model(db))
        clock[0] = NOW + timedelta(seconds=40)   # and it takes a while
        return real(*args, **kwargs)

    monkeypatch.setattr(forecast, "margin2_forecast", margin2_forecast)
    out = run_cli(config_for(db, tmp_path / "reports", raw_cache_dir=tmp_path / "raw"), command)
    assert out.exit_code == 0, out.output
    assert seen == [{"elo": 4, "margin": 4}]   # built once, after elo and margin were locked
    with closing(sqlite3.connect(db)) as look:
        stamps = dict(look.execute("SELECT model, MAX(locked_at_utc) FROM predictions GROUP BY model"))
    assert stamps == {"elo": "2020-11-23T12:00:00Z", "margin": "2020-11-23T12:00:00Z",
                      "margin2": "2020-11-23T12:00:40Z"}   # margin2 on its own, later clock
    saved = {"today": "Prediction log: 12 new forecast(s) saved (4 elo, 4 margin, 4 margin2)",
             "update": "Prediction log: 4 elo, 4 margin, 4 margin2 new forecast(s) saved."}
    assert saved[command] in out.output
    assert "Locked for Nov 23: elo 4/4 · margin 4/4 · margin2 4/4" in out.output.splitlines()


@pytest.mark.parametrize("broken", ["margin", "margin2"])
def test_after_the_switch_a_lock_failure_is_isolated_by_role(broken, db, tmp_path, monkeypatch):
    # main_model: margin2 makes margin the challenger. Its lock failure is recorded and costs the
    # others nothing; margin2's, the main model's, is an error, raised once elo and margin are locked.
    monkeypatch.setattr(forecast, "utc_now", lambda: NOW)
    real = forecast.lock_predictions

    def lock(conn, predictions, settings, now_utc=None, model="elo", **kwargs):
        if model == broken:
            raise sqlite3.OperationalError("database is locked")
        return real(conn, predictions, settings, now_utc, model=model, **kwargs)

    monkeypatch.setattr(forecast, "lock_predictions", lock)
    cfg = config_for(db, tmp_path / "reports", main_model="margin2")
    conn = store.connect(db)
    if broken == "margin":
        models, saved = forecast.run_and_lock(conn, cfg)
        assert saved == {"elo": 4, "margin": 0, "margin2": 4} and list(models) == ["elo", "margin", "margin2"]
        assert models.skipped == {"margin": "not locked: OperationalError: database is locked"}
        assert locked_by_model(db) == {"elo": 4, "margin2": 4}
    else:
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            forecast.run_and_lock(conn, cfg)
        assert locked_by_model(db) == {"elo": 4, "margin": 4}


@pytest.mark.parametrize("case, reason", [
    ("stale", "Not saved to the prediction log: 4 recent game(s) have no final score yet; run `nba update`."),
    ("no games today", "Not saved to the prediction log: no games today."),
    ("all tipped off", "Not saved to the prediction log: every game today has tipped off."),
    ("already locked", "Not saved to the prediction log: every game left today is already locked."),
])
def test_update_says_why_nothing_was_saved(case, reason, db, tmp_path, run_cli, no_downloads, monkeypatch):
    now = NOW
    conn = store.connect(db)
    if case == "stale":
        conn.execute("UPDATE games SET status = 'scheduled', home_pts = NULL, away_pts = NULL WHERE game_date = ?",
                     (LAST_NIGHT,))
    elif case == "no games today":
        conn.execute("DELETE FROM games WHERE game_date = ?", (TODAY,))
    elif case == "all tipped off":
        now = datetime(2020, 11, 24, 1, tzinfo=timezone.utc)   # 8 pm Eastern: tonight's games tipped at 6:30
    conn.commit()
    monkeypatch.setattr(forecast, "utc_now", lambda: now)
    monkeypatch.setattr(cli, "console", Console(width=400, record=True))   # keeps the colours, to read them back
    cfg = config_for(db, tmp_path / "reports", raw_cache_dir=tmp_path / "raw")
    if case == "already locked":
        first = run_cli(cfg, "update")
        assert "Prediction log: 4 elo, 4 margin, 4 margin2 new forecast(s) saved." in first.output, first.output
    out = run_cli(cfg, "update")
    assert out.exit_code == 0, out.output
    assert reason in out.output and "new forecast(s) saved" not in out.output
    assert "skipped" not in out.output   # margin2 ran: nothing went wrong, there was nothing to lock
    # Only stale data is a warning (yellow): it needs `nba update`. The other reasons are plain.
    styled = [line for line in cli.console.export_text(styles=True).splitlines() if "Not saved" in line]
    assert len(styled) == 1 and styled[0].startswith(YELLOW) == (case == "stale") == (YELLOW in styled[0])


@pytest.mark.parametrize("failure", ["lock", "build"])
def test_update_names_the_models_it_found_locked_when_margin2_failed(failure, db, models, tmp_path, run_cli,
                                                                      no_downloads, monkeypatch):
    # The first run locks elo and margin; margin2 fails in both runs, so none of its games is locked.
    # "Every game left today is already locked" would be untrue of margin2: the reason names the others.
    monkeypatch.setattr(forecast, "utc_now", lambda: NOW)
    if failure == "lock":
        real = forecast.lock_predictions

        def lock(conn, predictions, settings, now_utc=None, model="elo", **kwargs):
            if model == "margin2":
                raise sqlite3.OperationalError("database is locked")
            return real(conn, predictions, settings, now_utc, model=model, **kwargs)

        monkeypatch.setattr(forecast, "lock_predictions", lock)
        monkeypatch.setattr(forecast, "run_models", lambda *a, **k: forecast.Models(models))   # its own `skipped`
        warning = "margin2 skipped: not locked: OperationalError: database is locked"
    else:
        def without_margin2(*args, **kwargs):
            run = forecast.Models({name: models[name] for name in ("elo", "margin")})
            run.skipped["margin2"] = "RuntimeError: boom in margin2"
            return run

        monkeypatch.setattr(forecast, "run_models", without_margin2)
        warning = "margin2 skipped: RuntimeError: boom in margin2"
    cfg = config_for(db, tmp_path / "reports", raw_cache_dir=tmp_path / "raw")
    first = run_cli(cfg, "update")
    assert first.exit_code == 0 and "Prediction log: 4 elo, 4 margin" in first.output, first.output
    assert "Locked for Nov 23: elo 4/4 · margin 4/4 · margin2 0/4" in first.output.splitlines()   # margin2's 0 shows
    out = run_cli(cfg, "update")
    assert out.exit_code == 0, out.output
    assert "Not saved to the prediction log: every game left today is already locked by elo and margin." in out.output
    assert warning in out.output and locked_by_model(db) == {"elo": 4, "margin": 4}


def test_after_the_switch_today_and_log_call_margin_the_challenger(db, models, tmp_path, run_cli, monkeypatch):
    cfg = config_for(db, tmp_path / "reports", main_model="margin2")
    conn = store.connect(db)
    forecast.lock_all(conn, models, NOW, challenger="margin")
    monkeypatch.setattr(forecast, "run_models", lambda *a, **k: models)   # run_models has its own tests
    header = lambda output: next(line for line in output.splitlines() if "Tip (ET)" in line)

    out = run_cli(cfg, "today", "--date", TODAY)   # margin2 leads; margin's chance sits next to Elo's
    assert out.exit_code == 0, out.output
    assert "margin2 model" in out.output and re.search(r"\bmargin\b", header(out.output))
    assert "margin2" not in header(out.output)
    assert "the margin column margin's (the challenger, compared with the main model in the live log)" in out.output
    assert "margin2 column" not in out.output and "margin2's (the challenger" not in out.output
    out = run_cli(cfg, "today", "--model", "elo", "--date", TODAY)
    assert out.exit_code == 0 and "the margin column margin's (the challenger" in out.output
    out = run_cli(cfg, "today", "--model", "margin", "--date", TODAY)   # the challenger itself: no column for it
    assert out.exit_code == 0 and "margin model" in out.output and "challenger" not in out.output
    assert not re.search(r"\bmargin2?\b", header(out.output))
    out = run_cli(cfg, "log", "--model", "margin")   # the challenger's log shows the head-to-head too
    assert out.exit_code == 0 and "margin2 vs margin on 0 games both locked and graded" in out.output
    assert "Switch rule: does not apply" in out.output


def test_margin2s_forecasts_after_the_next_game_day_are_marked_provisional(db, models, tmp_path, run_cli, dashboard,
                                                                           monkeypatch):
    monkeypatch.setattr(forecast, "utc_now", lambda: NOW)   # 2020-11-23, a day with games: the next game day
    monkeypatch.setattr(forecast, "run_models", lambda *a, **k: models)
    cfg = config_for(db, tmp_path / "reports")
    switched = replace(cfg, main_model="margin2")
    note = "provisional: margin2's stakes and injury inputs stop before the games of 2020-11-23"
    later = "2020-11-25"
    for config, args, shown in [
        (cfg, ["--date", later], True),                       # margin2's column next to margin's forecasts
        (cfg, ["--model", "margin2", "--date", later], True),
        (cfg, ["--model", "elo", "--date", later], True),
        (cfg, [], False), (cfg, ["--model", "margin2"], False),   # today is the next game day itself
        (cfg, ["--date", LAST_NIGHT], False),                 # a day already played
        (switched, ["--date", later], True),                  # margin2 as the main model
        (switched, ["--model", "margin", "--date", later], False),   # margin2 not shown at all
    ]:
        out = run_cli(config, "today", *args)
        assert out.exit_code == 0, out.output
        assert (note in out.output) == shown, (config.main_model, args)
        assert out.output.count("provisional") == shown

    api = dashboard(cfg)
    ch = as_json(api.challenger(later))
    assert ch["available"] and ch["date"] == later and ch["provisional"] is True and ch["provisional_note"] == note
    for day in (None, TODAY, LAST_NIGHT):
        ch = as_json(api.challenger(day))
        assert ch["available"] and ch["provisional"] is False and ch["provisional_note"] == "", day
    tonight = as_json(api.tonight(later))
    assert tonight["model"] == "margin" and tonight["provisional"] is False   # margin's own forecasts
    api = dashboard(switched)
    tonight = as_json(api.tonight(later))
    assert tonight["model"] == "margin2" and tonight["provisional"] is True and tonight["provisional_note"] == note
    assert as_json(api.tonight(TODAY))["provisional"] is False
    ch = as_json(api.challenger(later))
    assert ch["model"] == "margin" and ch["provisional"] is False


def test_with_a_score_missing_the_next_game_day_is_the_first_one_after_the_latest_result():
    # margin2's inputs stop at the latest result. With last night's scores missing, they are made
    # for last night, so tonight's forecasts are provisional too.
    def note(day, *games, today=TODAY):   # games: (date, status)
        return forecast.provisional_note(day, pd.DataFrame(games, columns=["game_date", "status"]), today=today)

    made_for = lambda day: forecast.PROVISIONAL.format(day=day)
    fresh = [("2020-11-21", "final"), ("2020-11-22", "final"), ("2020-11-23", "scheduled"), ("2020-11-25", "scheduled")]
    assert note("2020-11-23", *fresh) == "" and note("2020-11-25", *fresh) == made_for("2020-11-23")
    stale = [("2020-11-21", "final"), ("2020-11-22", "scheduled"), ("2020-11-23", "scheduled"),
             ("2020-11-25", "scheduled")]
    assert note("2020-11-23", *stale) == note("2020-11-25", *stale) == made_for("2020-11-22")
    assert note("2020-11-22", *stale) == ""
    # A game left unplayed before the latest result (postponed) holds nothing back.
    postponed = [("2020-11-20", "scheduled")] + fresh[1:]
    assert note("2020-11-23", *postponed) == "" and note("2020-11-25", *postponed) == made_for("2020-11-23")
    # Tonight, with the early games final and the late ones still to play: tonight is the next game day.
    evening = [("2020-11-22", "final"), ("2020-11-23", "final"), ("2020-11-23", "scheduled"),
               ("2020-11-25", "scheduled")]
    assert note("2020-11-23", *evening) == "" and note("2020-11-25", *evening) == made_for("2020-11-23")
    # Once tonight's games are all final, it is the next day with games; days off in between don't count.
    done = [("2020-11-22", "final"), ("2020-11-23", "final"), ("2020-11-25", "scheduled"), ("2020-11-26", "scheduled")]
    assert note("2020-11-25", *done) == "" and note("2020-11-26", *done) == made_for("2020-11-25")
    assert note("2020-11-25", *done, today="2020-11-24") == ""


def test_today_with_a_score_missing_marks_tonights_margin2_forecasts_provisional(db, models, tmp_path, run_cli,
                                                                                monkeypatch):
    conn = store.connect(db)
    conn.execute("UPDATE games SET status = 'scheduled', home_pts = NULL, away_pts = NULL WHERE game_date = ?",
                 (LAST_NIGHT,))
    conn.commit()
    elo = models["elo"]
    unplayed = elo.predictions["game_date"].eq(LAST_NIGHT)
    stale = forecast.Models(models, elo=replace(elo, predictions=elo.predictions.assign(
        status=elo.predictions["status"].mask(unplayed, "scheduled"))))
    monkeypatch.setattr(forecast, "utc_now", lambda: NOW)
    monkeypatch.setattr(forecast, "run_models", lambda *a, **k: stale)
    out = run_cli(config_for(db, tmp_path / "reports"), "today", "--model", "margin2")
    assert out.exit_code == 0, out.output
    assert forecast.PROVISIONAL.format(day=LAST_NIGHT) in out.output
    assert "Not saved to the prediction log: 4 recent game(s) have no final score yet" in out.output


def test_the_backtest_help_names_the_seasons_margin2_may_use():
    text = inspect.signature(cli.backtest).parameters["model"].default.help
    splits = load_config().splits
    last = splits.test[0] - 1
    assert f"margin2: seasons up to {last} only; takes a few minutes" in text and "validation" not in text
    backtest.check_margin2_seasons_allowed(last, splits, final_test=False)   # what the help says is allowed is
    with pytest.raises(backtest.LockedSeasonsError):
        backtest.check_margin2_seasons_allowed(last + 1, splits, final_test=False)
