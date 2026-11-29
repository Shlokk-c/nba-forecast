"""The dashboard's back end: a small FastAPI app that serves numbers as JSON.

It only reads data/nba.sqlite and runs the same code as the `nba` commands; the page in
static/ fetches these endpoints and draws everything. It listens on 127.0.0.1 only, so
nothing is reachable from outside this Mac.

    /api/status    data freshness, games stored, no-peeking check, model settings
    /api/tonight   today's games (or the next day with games) with forecasts and reasons
    /api/health    validation backtest: scores, calibration, rolling Brier (main model vs Elo vs home)
    /api/log       the prediction log and its record
    /api/playoffs  each team's odds to make the playoffs, reach each round, and win the title
    /api/cup       NBA Cup group standings, the knockout field, and each team's odds
"""

import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from nbaforecast import forecast
from nbaforecast.config import load_config
from nbaforecast.data import store
from nbaforecast.eval.backtest import backtest_margin
from nbaforecast.features.build import build_from_db
from nbaforecast.eval.calibration import MIN_GAMES_TO_PLOT
from nbaforecast.eval.metrics import calibration_gap
from nbaforecast.seasons import season_label

STATIC = Path(__file__).with_name("static")
ROLLING_GAMES = 500  # rolling Brier window: about five weeks of games

@asynccontextmanager
async def lifespan(_app):
    warm_up()
    yield


app = FastAPI(title="nba-forecast dashboard", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_cache: dict[str, tuple[float, object]] = {}
_locks: dict[str, threading.Lock] = {"features": threading.Lock(), "models": threading.Lock(),
                                     "health": threading.Lock(), "playoffs": threading.Lock(), "cup": threading.Lock()}


def _conn():
    return store.connect(load_config().database)


def _cached(name: str, build):
    """Recompute only when the database file changes (after `nba update`).

    The page asks for several sections at once; the lock makes them share one
    computation instead of each running the models.
    """
    with _locks.setdefault(name, threading.Lock()):
        stamp = load_config().database.stat().st_mtime
        hit = _cache.get(name)
        if hit and hit[0] == stamp:
            return hit[1]
        value = build()
        _cache[name] = (stamp, value)
        return value


def _features():
    return _cached("features", lambda: build_from_db(_conn(), load_config().elo))


def _models():
    return _cached("models", lambda: forecast.run_models(_conn(), load_config(), _features()))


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
    models = _models()
    fc = forecast.main_forecast(models, cfg)
    fresh, why = forecast.data_is_fresh(conn, forecast.eastern_today())
    peek = store.get_meta(conn, f"no_peeking_{fc.model}") or "not run yet"
    return {
        "last_update": store.get_meta(conn, "last_update_date"),
        "last_game": last_game,
        "games_final": finals or 0,
        "games_scheduled": scheduled or 0,
        "fresh": fresh,
        "fresh_detail": why,
        "no_peeking": peek,
        "model": fc.model,
        "settings": {"k": cfg.elo.k, "home_court_points": round(fc.home_court_points, 1),
                     "groups": list(cfg.margin.groups)},
    }


@app.get("/api/tonight")
def tonight(date: str | None = None):
    cfg = load_config()
    conn = _conn()
    models = _models()
    fc = forecast.main_forecast(models, cfg)
    elo_prob = models["elo"].predictions.set_index("game_id")["home_prob"]
    target = date or forecast.eastern_today().isoformat()
    games = forecast.slate(fc.predictions, target)
    if games.empty and date is None:
        target = forecast.next_slate_date(fc.predictions, target)
        games = forecast.slate(fc.predictions, target) if target else games
    teams = forecast.team_lookup(conn)
    ids = list(games["game_id"])
    arenas = dict(conn.execute(f"SELECT game_id, arena_name FROM games WHERE game_id IN ({','.join('?' * len(ids))})", ids)) if ids else {}
    locked = {r[0] for r in conn.execute("SELECT game_id FROM predictions WHERE game_date = ? AND model = ?",
                                          (target, fc.model))}

    out = []
    for g in games.itertuples():
        tip = None
        if isinstance(g.tip_utc, str):
            tip = datetime.fromisoformat(g.tip_utc.replace("Z", "+00:00")).astimezone(forecast.EASTERN).strftime("%-I:%M %p")
        side = lambda tid, elo, b2b: {"id": int(tid), "abbr": teams.get(tid, {}).get("abbr", "?"),
                                      "name": teams.get(tid, {}).get("name", "?"), "elo": round(elo),
                                      "b2b": bool(b2b) if b2b == b2b else False}
        out.append({
            "game_id": g.game_id, "tip_et": tip, "arena": arenas.get(g.game_id),
            "game_type": g.game_type, "cup_stage": g.cup_stage if isinstance(g.cup_stage, str) else None,
            "neutral": bool(g.neutral_site),
            "home": side(g.home_team_id, g.home_elo, getattr(g, "b2b_home", 0)),
            "away": side(g.away_team_id, g.away_elo, getattr(g, "b2b_away", 0)),
            "home_prob": round(g.home_prob, 4), "home_margin": round(g.home_margin, 1),
            "elo_home_prob": _round(elo_prob.get(g.game_id)),
            "proj_home": _round(g.proj_home, 0), "proj_away": _round(g.proj_away, 0),
            "reasons": [{"label": k, "points": round(v, 1)} for k, v in forecast.reasons_for(fc, g)[:4]],
            "status": g.status, "home_pts": _int(g.home_pts), "away_pts": _int(g.away_pts),
            "locked": g.game_id in locked,
            "out_home": [{"name": n, "points": round(v, 1)} for n, v in forecast.missing_in_points(getattr(g, "missing_home", ""), fc.injury_points)],
            "out_away": [{"name": n, "points": round(v, 1)} for n, v in forecast.missing_in_points(getattr(g, "missing_away", ""), fc.injury_points)],
            "tip_passed": isinstance(g.tip_utc, str) and g.tip_utc <= forecast.utc_stamp(datetime.now(timezone.utc)),
            "has_report": bool(getattr(g, "has_report", 0) or 0),
        })
    dates = sorted(fc.predictions.loc[fc.predictions["season"] == fc.predictions["season"].max(), "game_date"].unique())
    earlier = [d for d in dates if d < (target or "")]
    later = [d for d in dates if d > (target or "")]
    return {"date": target, "model": fc.model, "data_through": fc.last_result_date, "games": out,
            "today": forecast.eastern_today().isoformat(),
            "prev_date": earlier[-1] if earlier else None, "next_date": later[0] if later else None}


def _health():
    cfg = load_config()
    first, last = cfg.splits.validate
    result = backtest_margin(_features(), cfg.margin, first, last, cfg.elo)
    g = result.games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    roll = lambda prob: ((g[prob] - g["home_won"]) ** 2).rolling(ROLLING_GAMES).mean()
    margin_r, elo_r, home_r = roll("home_prob"), roll("elo_prob"), roll("home_benchmark")
    step = max(1, len(g) // 80)
    points = [{"date": g.at[i, "game_date"], "season": int(g.at[i, "season"]), "model": _round(margin_r[i]),
               "elo": _round(elo_r[i]), "home": _round(home_r[i])}
              for i in range(ROLLING_GAMES - 1, len(g), step)]
    cal = result.calibration[result.calibration["games"] >= MIN_GAMES_TO_PLOT]
    summary = {r.model: {"games": int(r.games), "accuracy": _round(r.accuracy), "brier": _round(r.brier),
                         "log_loss": _round(r.log_loss), "spread_mae": _round(r.spread_mae, 2)}
               for r in result.summary.itertuples()}
    return {
        "model": "margin",
        "seasons": f"{season_label(first)} to {season_label(last)}",
        "summary": summary,
        "calibration_gap": _round(calibration_gap(result.calibration)),
        "calibration": [{"predicted": _round(r.predicted), "actual": _round(r.actual), "games": int(r.games)}
                        for r in cal.itertuples()],
        "rolling": points,
        "rolling_window": ROLLING_GAMES,
        "by_season": [{"season": season_label(int(r.season)), "accuracy": _round(r.accuracy),
                       "brier": _round(r.brier), "elo_brier": _round(r.elo_brier), "home_brier": _round(r.home_brier)}
                      for r in result.by_season.itertuples()],
    }


@app.get("/api/health")
def health():
    out = dict(_cached("health", _health))
    final = load_config().reports_dir / "final_test.json"
    if final.exists():
        import json
        out["final_test"] = json.loads(final.read_text())
    return out


def warm_up():
    """Start the slow work (inputs, models, simulations) as soon as the server starts,
    so the first page load doesn't wait for all of it."""
    def run():
        for step in (_features, _models, health, playoffs, cup):
            try:
                step()
            except Exception:  # a failure shows up when the page asks; don't crash the server
                pass
    threading.Thread(target=run, daemon=True).start()


@app.get("/api/log")
def log(limit: int = 50):
    conn = _conn()
    cfg = load_config()
    entries = forecast.prediction_log(conn, cfg.main_model)
    elo_entries = forecast.prediction_log(conn, "elo")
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
    empty = {"locked": 0, "graded": 0, "hits": 0, "misses": 0}
    clean = lambda d: {k: _round(v) if isinstance(v, float) else v for k, v in d.items()}
    summary = forecast.log_summary(entries) if not entries.empty else empty
    elo_summary = forecast.log_summary(elo_entries) if not elo_entries.empty else empty
    return {"model": cfg.main_model, "summary": clean(summary), "elo_summary": clean(elo_summary), "rows": rows}


@app.get("/api/playoffs")
def playoffs():
    def build():
        cfg = load_config()
        conn = _conn()
        result, snap = forecast.season_odds(conn, cfg, _features())
        teams = forecast.team_lookup(conn)
        rows = [{"team": teams.get(r.team_id, {}).get("abbr", "?"), "name": teams.get(r.team_id, {}).get("name", "?"),
                 "conference": r.conference, "wins": round(r.wins, 1), "wins_low": int(r.wins_low),
                 "wins_high": int(r.wins_high), "playin": _round(r.playin), "make_playoffs": _round(r.make_playoffs),
                 "second_round": _round(r.second_round), "conf_finals": _round(r.conf_finals),
                 "finals": _round(r.finals), "title": _round(r.title)} for r in result.odds.itertuples()]
        return {"sims": result.sims, "tau": result.tau, "games_played": len(snap.played), "teams": rows}
    return _cached("playoffs", build)


@app.get("/api/cup")
def cup():
    def build():
        cfg = load_config()
        conn = _conn()
        out = forecast.cup_odds(conn, cfg, _features())
        if out is None:
            return {"available": False}
        result, table, field = out
        teams = forecast.team_lookup(conn)
        abbr = lambda t: teams.get(int(t), {}).get("abbr", "?")
        name = lambda t: teams.get(int(t), {}).get("name", "?")
        odds = {int(r.team_id): r for r in result.odds.itertuples()}
        def side(t):
            r = odds[int(t)]
            return {"team": abbr(t), "name": name(t), "win_qf": _round(r.semis), "win_sf": _round(r.final),
                    "champion": _round(r.champion)}
        bracket = None
        if field:
            bracket = {c: {"quarters": [[side(s[0]), side(s[3])], [side(s[1]), side(s[2])]], "seeds": [abbr(t) for t in s]}
                       for c, s in field.items()}
        groups = [{"group": g, "teams": [{"place": int(r.place), "team": abbr(r.team_id), "wins": int(r.wins),
                                          "losses": int(r.losses), "diff": int(r.diff)} for r in rows.itertuples()]}
                  for g, rows in table.groupby("group")]
        contenders = [dict(side(r.team_id), conference=r.conference) for r in result.odds.itertuples() if r.quarters > 0]
        return {"available": True, "sims": result.sims, "bracket": bracket, "groups": groups,
                "contenders": sorted(contenders, key=lambda c: -c["champion"])}
    return _cached("cup", build)
