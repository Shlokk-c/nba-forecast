"""The dashboard's back end: a small FastAPI app that serves numbers as JSON.

It only reads data/nba.sqlite and runs the same code as the `nba` commands; the page in
static/ fetches these endpoints and draws everything. It listens on 127.0.0.1 only, so
nothing is reachable from outside this Mac.

    /api/status    data freshness, games stored, no-peeking check, model settings
    /api/tonight   today's games (or the next day with games) with forecasts and reasons
    /api/health    validation backtest: scores, calibration, rolling Brier
    /api/log       the prediction log and its record
"""

from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from nbaforecast import forecast
from nbaforecast.config import load_config
from nbaforecast.data import store
from nbaforecast.eval.backtest import backtest_elo
from nbaforecast.eval.calibration import MIN_GAMES_TO_PLOT
from nbaforecast.eval.metrics import calibration_gap
from nbaforecast.models.elo import load_games
from nbaforecast.seasons import season_label

STATIC = Path(__file__).with_name("static")
ROLLING_GAMES = 500  # rolling Brier window: about five weeks of games

app = FastAPI(title="nba-forecast dashboard")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_cache: dict[str, tuple[float, object]] = {}


def _conn():
    return store.connect(load_config().database)


def _cached(name: str, build):
    """Recompute only when the database file changes (after `nba update`)."""
    stamp = load_config().database.stat().st_mtime
    hit = _cache.get(name)
    if hit and hit[0] == stamp:
        return hit[1]
    value = build()
    _cache[name] = (stamp, value)
    return value


def _round(x, digits=4):
    return None if pd.isna(x) else round(float(x), digits)


def _int(x):
    """Scores are missing (None or NaN) until a game is final."""
    return None if pd.isna(x) else int(x)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    cfg = load_config()
    conn = _conn()
    finals, scheduled = conn.execute(
        "SELECT SUM(status = 'final'), SUM(status = 'scheduled') FROM games").fetchone()
    last_game = conn.execute("SELECT MAX(game_date) FROM games WHERE status = 'final'").fetchone()[0]
    run = _cached("run", lambda: forecast.run_model(_conn(), cfg.elo))
    fresh, why = forecast.data_is_fresh(conn, forecast.eastern_today())
    peek = store.get_meta(conn, "no_peeking") or "not run yet"
    return {
        "last_update": store.get_meta(conn, "last_update_date"),
        "last_game": last_game,
        "games_final": finals or 0,
        "games_scheduled": scheduled or 0,
        "fresh": fresh,
        "fresh_detail": why,
        "no_peeking": peek,
        "settings": {"k": cfg.elo.k, "home_court_now": round(run.home_court, 1),
                     "home_court_points": round(run.home_court / cfg.elo.points_per_elo, 1),
                     "points_per_elo": cfg.elo.points_per_elo},
    }


@app.get("/api/tonight")
def tonight(date: str | None = None):
    cfg = load_config()
    conn = _conn()
    run = _cached("run", lambda: forecast.run_model(_conn(), cfg.elo))
    target = date or forecast.eastern_today().isoformat()
    games = forecast.slate(run.predictions, target)
    if games.empty and date is None:
        target = forecast.next_slate_date(run.predictions, target)
        games = forecast.slate(run.predictions, target) if target else games
    teams = forecast.team_lookup(conn)
    ids = list(games["game_id"])
    arenas = dict(conn.execute(f"SELECT game_id, arena_name FROM games WHERE game_id IN ({','.join('?' * len(ids))})", ids)) if ids else {}
    locked = {r[0] for r in conn.execute("SELECT game_id FROM predictions WHERE game_date = ?", (target,))}

    out = []
    for g in games.itertuples():
        tip = None
        if isinstance(g.tip_utc, str):
            tip = datetime.fromisoformat(g.tip_utc.replace("Z", "+00:00")).astimezone(forecast.EASTERN).strftime("%-I:%M %p")
        side = lambda tid, elo: {"id": int(tid), "abbr": teams.get(tid, {}).get("abbr", "?"),
                                 "name": teams.get(tid, {}).get("name", "?"), "elo": round(elo)}
        out.append({
            "game_id": g.game_id, "tip_et": tip, "arena": arenas.get(g.game_id),
            "game_type": g.game_type, "cup_stage": g.cup_stage if isinstance(g.cup_stage, str) else None,
            "neutral": bool(g.neutral_site),
            "home": side(g.home_team_id, g.home_elo), "away": side(g.away_team_id, g.away_elo),
            "home_prob": round(g.home_prob, 4), "home_margin": round(g.home_margin, 1),
            "proj_home": _round(g.proj_home, 0), "proj_away": _round(g.proj_away, 0),
            "reasons": [{"label": k, "points": round(v, 1)} for k, v in forecast.reasons(g, cfg.elo)],
            "status": g.status, "home_pts": _int(g.home_pts), "away_pts": _int(g.away_pts),
            "locked": g.game_id in locked,
        })
    return {"date": target, "data_through": run.last_result_date, "games": out}


def _health():
    cfg = load_config()
    first, last = cfg.splits.validate
    result = backtest_elo(load_games(_conn()), cfg.elo, first, last)
    g = result.games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    elo_err = (g["home_prob"] - g["home_won"]) ** 2
    home_err = (g["home_benchmark"] - g["home_won"]) ** 2
    rolling_elo = elo_err.rolling(ROLLING_GAMES).mean()
    rolling_home = home_err.rolling(ROLLING_GAMES).mean()
    step = max(1, len(g) // 80)
    points = [{"date": g.at[i, "game_date"], "season": int(g.at[i, "season"]),
               "elo": _round(rolling_elo[i]), "home": _round(rolling_home[i])}
              for i in range(ROLLING_GAMES - 1, len(g), step)]
    cal = result.calibration[result.calibration["games"] >= MIN_GAMES_TO_PLOT]
    summary = {r.model: {"games": int(r.games), "accuracy": _round(r.accuracy), "brier": _round(r.brier),
                         "log_loss": _round(r.log_loss), "spread_mae": _round(r.spread_mae, 2)}
               for r in result.summary.itertuples()}
    return {
        "seasons": f"{season_label(first)} to {season_label(last)}",
        "summary": summary,
        "calibration_gap": _round(calibration_gap(result.calibration)),
        "calibration": [{"predicted": _round(r.predicted), "actual": _round(r.actual), "games": int(r.games)}
                        for r in cal.itertuples()],
        "rolling": points,
        "rolling_window": ROLLING_GAMES,
        "by_season": [{"season": season_label(int(r.season)), "elo_accuracy": _round(r.elo_accuracy),
                       "elo_brier": _round(r.elo_brier), "home_brier": _round(r.always_home_brier)}
                      for r in result.by_season.itertuples()],
    }


@app.get("/api/health")
def health():
    return _cached("health", _health)


@app.get("/api/log")
def log(limit: int = 50):
    conn = _conn()
    entries = forecast.prediction_log(conn)
    teams = forecast.team_lookup(conn)
    abbr = lambda tid: teams.get(tid, {}).get("abbr", "?")
    rows = []
    for e in entries.head(limit).itertuples():
        home_fav = e.home_prob >= 0.5
        rows.append({
            "date": e.game_date, "away": abbr(e.away_team_id), "home": abbr(e.home_team_id),
            "pick": abbr(e.home_team_id) if home_fav else abbr(e.away_team_id),
            "prob": round(max(e.home_prob, 1 - e.home_prob), 4), "spread": round(abs(e.home_margin), 1),
            "status": e.status, "home_pts": _int(e.home_pts), "away_pts": _int(e.away_pts),
            "hit": None if pd.isna(e.hit) else bool(e.hit), "locked_at": e.locked_at_utc,
        })
    summary = forecast.log_summary(entries) if not entries.empty else {"locked": 0, "graded": 0, "hits": 0, "misses": 0}
    return {"summary": {k: _round(v) if isinstance(v, float) else v for k, v in summary.items()}, "rows": rows}
