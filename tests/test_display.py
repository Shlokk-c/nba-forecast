"""How results are shown: projected scores, final scores in the log, and the playoff tables'
order. (The dashboard page's playoff order is checked in test_dashboard_page.py.)"""

import re
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
from rich.console import Console
from test_forecast import SETTINGS, at, league_in
from typer.testing import CliRunner

from nbaforecast import cli, forecast
from nbaforecast.config import load_config
from nbaforecast.data import store
from nbaforecast.models.elo import run_elo


def test_projected_score_never_shows_a_favourite_tied():
    assert forecast.projected_score(113.3, 112.8) == (114, 113), "home a half point ahead: a point ahead, not 113-113"
    assert forecast.projected_score(112.8, 113.3) == (113, 114)
    assert forecast.projected_score(116.35, 109.65) == (116, 110), "no tie: each side rounded as before"
    assert forecast.projected_score(113.0, 113.0) == (113, 113), "only an exact tie shows as one"
    assert forecast.projected_score(None, 110.0) is None and forecast.projected_score(float("nan"), 110.0) is None


def cli_on(db, monkeypatch, *args):
    monkeypatch.setattr(cli, "load_config", lambda: replace(load_config(), database=db))
    monkeypatch.setattr(cli, "console", Console(width=200))
    out = CliRunner().invoke(cli.app, list(args))
    assert out.exit_code == 0, out.output
    return out.output


def test_the_log_prints_whole_scores_while_games_are_pending(tmp_path, monkeypatch):
    db = tmp_path / "nba.sqlite"
    conn = store.connect(db)
    games = league_in(conn)
    forecast.lock_predictions(conn, run_elo(games, SETTINGS).predictions, SETTINGS, now_utc=at("2023-10-28T12:00:00"))
    gid = conn.execute("SELECT game_id FROM predictions ORDER BY game_id").fetchone()[0]
    with conn:   # one game final, the other locked ones still pending
        conn.execute("UPDATE games SET status = 'final', home_pts = 110, away_pts = 100 WHERE game_id = ?", (gid,))
    conn.close()
    output = cli_on(db, monkeypatch, "log", "--model", "elo")
    assert "100–110" in output and "pending" in output and ".0–" not in output


def test_playoff_tables_list_teams_by_projected_record(tmp_path, monkeypatch):
    # Title odds and records disagree: IND has a sliver of a title chance, CHI none, but CHI projects better.
    teams = [(1, "IND", 28.4, 0.04, 0.001), (2, "CHI", 32.6, 0.15, 0.0), (3, "BOS", 54.2, 1.0, 0.12),
             (4, "NYK", 52.1, 0.99, 0.08), (5, "DET", 52.9, 0.99, 0.07)]
    odds = pd.DataFrame([{"team_id": t, "conference": "East", "wins": w, "wins_low": w - 6, "wins_high": w + 6,
                          "make_playoffs": p, "playin": 0.1, "second_round": p / 2, "conf_finals": p / 4,
                          "finals": p / 8, "title": title} for t, _, w, p, title in teams])
    monkeypatch.setattr(forecast, "season_odds", lambda conn, cfg, sims=None: (
        SimpleNamespace(odds=odds, sims=1000, tau=2.0), SimpleNamespace(played=[])))
    monkeypatch.setattr(forecast, "team_lookup", lambda conn: {t: {"abbr": a, "name": a} for t, a, *_ in teams})
    output = cli_on(tmp_path / "nba.sqlite", monkeypatch, "playoffs", "--conference", "East")
    assert re.findall(r"│ ([A-Z]{3}) ", output) == ["BOS", "DET", "NYK", "CHI", "IND"]
