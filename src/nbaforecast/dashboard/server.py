"""The dashboard's back end: a small FastAPI app that serves numbers as JSON.

It only reads data/nba.sqlite and runs the same code as the `nba` commands; the page in
static/ fetches these endpoints and draws everything. It listens on 127.0.0.1 only, so
nothing is reachable from outside this Mac.

    /api/status      data freshness, games stored, no-peeking checks, the shown model's settings,
                     the challenger's state (read from the cache, never waiting for it), and the
                     automatic update's state (autorun_status.summary; it never calls launchctl)
    /api/tonight     today's games (or the next day with games) with the main model's forecasts and reasons,
                     and the forecast it saved before tip-off for each game (locked_pick, null if none; the
                     automatic update's backup save, with backup true, for a game the regular save missed)
    /api/challenger  the challenger's forecasts for one day: margin2 (margin if main_model is margin2),
                     with its own saved forecasts (locked_pick, the backup's as on /api/tonight).
                     margin2 is computed apart, about a minute the first time, so nothing else waits for it.
                     margin2's forecasts of a day after the next game day are flagged provisional (both
                     endpoints, whichever role margin2 has)
    /api/health      validation backtest: scores, calibration, rolling Brier (model vs Elo vs home), the
                     main model's by default; ?model=margin or ?model=margin2 for either (margin2's is
                     computed apart too)
    /api/log         the prediction log and its record (a game the regular save missed is graded on its
                     backup save, marked backup), the challenger's record, and the head-to-head, with the
                     days it left out (both models saved, but in different runs) and the backup saves'
                     own line (backup_line), which never counts toward the switch rule
    /api/playoffs    each team's odds to make the playoffs, reach each round, and win the title (margin model)
    /api/cup         NBA Cup group standings, the knockout field, each team's odds (margin model), and the
                     knockout games on the schedule with their scores once played. Once a knockout game is
                     played, the odds are the ones from before the knockouts (odds_as_of): the simulator
                     plays every knockout game itself, so it can't follow the real results

Everything slow is computed once per state of the input tables: the cache key is a
fingerprint of games, box scores, injury reports, arenas, team seasons and downloads
(features.build.inputs_fingerprint), so locking forecasts or saving a no-peeking verdict
keeps the cached models. The lock state, the log and the status read the database on
every request, so they are always live.
"""

import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from nbaforecast import forecast
from nbaforecast.config import load_config
from nbaforecast.data import store
from nbaforecast.eval.backtest import backtest_margin, backtest_margin2, check_margin2_seasons_allowed
from nbaforecast.features.build import build_from_db, inputs_fingerprint
from nbaforecast.eval.calibration import MIN_GAMES_TO_PLOT
from nbaforecast.eval.metrics import calibration_gap
from nbaforecast.models import margin as margin_model
from nbaforecast.seasons import season_label
from nbaforecast.sim.cup import cup_setup, simulate_cup
from nbaforecast.sim.season import conferences, take_snapshot

STATIC = Path(__file__).with_name("static")
ROLLING_GAMES = 500  # rolling Brier window: about five weeks of games
ODDS_MODEL = "margin"  # playoff and Cup odds: margin2 has no margin spread to simulate with

@asynccontextmanager
async def lifespan(_app):
    warm_up()
    yield


app = FastAPI(title="nba-forecast dashboard", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_cache: dict[str, tuple[object, object]] = {}   # name -> (key, value)
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()
_building: set[str] = set()                    # entries being computed right now
_stamp: dict[str, object] = {}                 # the database file's last seen state and its fingerprint
_stamp_lock = threading.Lock()


def _conn():
    return store.connect(load_config().database)


def _lock(name: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(name, threading.Lock())


def _inputs_key() -> tuple[str, str]:
    """(database path, fingerprint of the input tables).

    The fingerprint is recomputed only when the database file has changed (a fraction of a
    second). Writes that only touch the prediction log or the meta table change the file
    but not the fingerprint, so the cached feature tables and models survive them.
    """
    path = load_config().database
    st = path.stat()
    mark = (str(path), st.st_mtime_ns, st.st_size)
    with _stamp_lock:
        if _stamp.get("mark") != mark:
            conn = _conn()
            try:
                _stamp["key"] = (str(path), inputs_fingerprint(conn))
            finally:
                conn.close()
            _stamp["mark"] = mark
        return _stamp["key"]


def _cached(name: str, build, extra=None):
    """Compute once per state of the input tables (and `extra`, e.g. the settings it uses).

    The page asks for several sections at once; each entry's lock makes them share one
    computation instead of each running the models. Entries have their own locks, so a slow
    one (margin2) never holds up the others.
    """
    with _lock(name):
        key = (_inputs_key(), extra)
        hit = _cache.get(name)
        if hit is not None and hit[0] == key:
            return hit[1]
        _building.add(name)
        try:
            value = build()
        finally:
            _building.discard(name)
        _cache[name] = (key, value)
        return value


def _cache_hit(name: str, extra=None):
    """The entry's value if it's computed for the current data, else None. Never computes it."""
    hit = _cache.get(name)
    return hit[1] if hit is not None and hit[0] == (_inputs_key(), extra) else None


def _features():
    """The plain feature table: everything elo and margin need."""
    return _cached("features", lambda: build_from_db(_conn(), load_config().elo))


def _models():
    """elo and margin. margin2 is computed apart (_margin2), so nothing here waits for it."""
    return _cached("models", lambda: forecast.run_models(_conn(), load_config(), _features(), include_margin2=False))


def _margin2_features():
    """(the plain table plus margin2's inputs, None) or (None, why there is none). About 40
    seconds on the full database, so it has its own entry; a failure is cached as well, so
    it isn't retried on every request."""
    cfg = load_config()

    def build():
        try:
            return forecast.margin2_inputs(_conn(), cfg, _features()), None
        except Exception as error:
            return None, forecast.skip_reason(error)
    return _cached("margin2_features", build, extra=cfg.margin2)


def _margin2():
    """(margin2's ModelForecast for the latest season, None) or (None, why it has none)."""
    cfg = load_config()

    def build():
        features, why = _margin2_features()
        if features is None:
            return None, why
        try:
            return forecast.margin2_forecast(_conn(), cfg, features, _models()["elo"]), None
        except Exception as error:
            return None, forecast.skip_reason(error)
    return _cached("margin2", build, extra=cfg.margin2)


def _main_models(wait: bool = True) -> dict:
    """elo and margin, plus margin2 when it is the main model: only then do the main
    forecasts need it. With wait=False, margin2 only if it's computed already."""
    cfg = load_config()
    models = dict(_models())
    if cfg.main_model == forecast.CHALLENGER and cfg.margin2.enabled:
        fc, _ = _margin2() if wait else (_cache_hit("margin2", cfg.margin2) or (None, None))
        if fc is not None:
            models[forecast.CHALLENGER] = fc
    return models


def _model_state(cfg, name: str) -> str:
    """A model's state: ready, computing, off, or 'failed: <reason>', from the cache alone
    (never computes).

    'computing' also covers "not computed for the current data yet": the page's next
    /api/challenger (or, for a main model, /api/tonight) request computes it.
    """
    if name == forecast.CHALLENGER:
        if not cfg.margin2.enabled:
            return "off"
        if {"margin2", "margin2_features"} & _building:
            return "computing"
        hit = _cache_hit("margin2", cfg.margin2)
        if hit is None:
            return "computing"
        fc, why = hit
        return "ready" if fc is not None else f"failed: {why}"
    models = _cache_hit("models")
    if models is None:
        return "computing"
    return "ready" if name in models else f"failed: no {name} forecasts for this season"


def _challenger_state(cfg) -> str:
    """The challenger's state (_model_state)."""
    return _model_state(cfg, forecast.challenger_model(cfg))


def _round(x, digits=4):
    return None if x is None or pd.isna(x) else round(float(x), digits)


def _int(x):
    """Scores are missing (None or NaN) until a game is final."""
    return None if pd.isna(x) else int(x)


def _projected(g) -> dict:
    """The projected score as the cards show it, rounded so a favourite is never shown tied."""
    score = forecast.projected_score(g.proj_home, g.proj_away)
    return {"proj_home": score[0] if score else None, "proj_away": score[1] if score else None}


def _clean(value):
    """Floats rounded (NaN as None), nested dicts and lists included, so it's JSON-ready."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float):
        return _round(value, 6)
    return value


def _slate_date(predictions: pd.DataFrame, date: str | None):
    """The day to show (today, or the next day with games when no date is asked) and its games."""
    target = date or forecast.eastern_today().isoformat()
    games = forecast.slate(predictions, target)
    if games.empty and date is None:
        target = forecast.next_slate_date(predictions, target)
        games = forecast.slate(predictions, target) if target else games
    return target, games


def _saved_picks(conn, day: str | None, model: str) -> dict[str, dict]:
    """`model`'s forecasts saved before tip-off for `day`'s games, by game id: {home_prob,
    home_margin, locked_at_utc, backup}, rounded like the newest numbers the cards show
    (forecast.saved_picks: the regular save, else, once the game has tipped, the automatic
    update's backup save, backup true, as forecast.prediction_log grades them). It only reads. The
    cards grade a finished game on this pick, not on the newest one."""
    return {game_id: {**pick, "home_prob": round(pick["home_prob"], 4), "home_margin": round(pick["home_margin"], 1)}
            for game_id, pick in forecast.saved_picks(conn, day, model).items()}


def _locked(saved: dict, game_id: str) -> bool:
    """Whether the game has a regular save in the prediction log: what 'locked' means on the page
    (its 'N locked' count), so a backup, which is graded only when that save is missing, isn't."""
    return game_id in saved and not saved[game_id].get("backup")


def _out(fc, g, side: str) -> list[dict]:
    """A team's listed missing players with this forecast's points for each (per game for margin2)."""
    return [{"name": n, "points": _round(v, 1)} for n, v in forecast.missing_players(fc, g, side)]


def _reasons_side(g) -> str:
    """The side a forecast's reasons are told from, for the cards' "Why BOS:": the favourite by
    the sign of the forecast's own margin, as every model's reasons() decides it ("home" at 0).
    margin2's favourite can differ from margin's, so each forecast says its own."""
    return "home" if g.home_margin >= 0 else "away"


def _provisional(fc, target: str | None) -> str:
    """forecast.provisional_note for margin2's forecasts of `target` ('' for any other model):
    a day after the next game day, read from Elo's forecasts (every stored game)."""
    if fc.model != forecast.CHALLENGER:
        return ""
    return forecast.provisional_note(target, _models()["elo"].predictions)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """The browser tab's icon, static/favicon.svg (index.html links it). Browsers also ask for /favicon.ico
    on their own, and this answers that instead of a 404 in the server's log."""
    return FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml")


@app.get("/api/status")
def status():
    cfg = load_config()
    conn = _conn()
    finals, scheduled = conn.execute(
        "SELECT SUM(status = 'final'), SUM(status = 'scheduled') FROM games").fetchone()
    last_game = conn.execute("SELECT MAX(game_date) FROM games WHERE status = 'final'").fetchone()[0]
    models = _main_models(wait=False)
    fresh, why = forecast.data_is_fresh(conn, forecast.eastern_today())
    # The model /api/tonight shows: the main one, or what it falls back to when the main one has
    # no forecasts. margin2 as main_model, not computed yet, counts as shown: tonight waits for it.
    main_state = _model_state(cfg, cfg.main_model)
    shown = forecast.main_forecast(models, cfg).model
    if cfg.main_model == forecast.CHALLENGER and main_state == "computing":
        shown = forecast.CHALLENGER
    settings = {"elo": cfg.elo, "margin": cfg.margin, forecast.CHALLENGER: cfg.margin2}.get(shown)
    other = forecast.challenger_model(cfg)
    try:   # the automatic update's row: read from its files and the plist, never from launchctl
        from nbaforecast import autorun_status
        autorun = autorun_status.summary(cfg)
    except Exception:
        autorun = {"state": "unknown"}
    return {
        "last_update": store.get_meta(conn, "last_update_date"),
        "last_game": last_game,
        "games_final": finals or 0,
        "games_scheduled": scheduled or 0,
        "fresh": fresh,
        "fresh_detail": why,
        "no_peeking": store.get_meta(conn, f"no_peeking_{shown}") or "not run yet",
        "model": shown,
        "main_model": cfg.main_model,
        "main_state": main_state,
        "settings": {"k": cfg.elo.k, "home_court_points": round(models["elo"].home_court_points, 1),
                     "groups": list(getattr(settings, "groups", ()))},
        "challenger": {"model": other, "state": _challenger_state(cfg),
                       "no_peeking": store.get_meta(conn, f"no_peeking_{other}") or "not run yet"},
        "odds_model": ODDS_MODEL,
        "autorun": autorun,
    }


@app.get("/api/tonight")
def tonight(date: str | None = None):
    cfg = load_config()
    conn = _conn()
    models = _main_models()
    fc = forecast.main_forecast(models, cfg)
    elo_prob = models["elo"].predictions.set_index("game_id")["home_prob"]
    target, games = _slate_date(fc.predictions, date)
    teams = forecast.team_lookup(conn)
    ids = list(games["game_id"])
    arenas = dict(conn.execute(f"SELECT game_id, arena_name FROM games WHERE game_id IN ({','.join('?' * len(ids))})", ids)) if ids else {}
    saved = _saved_picks(conn, target, fc.model)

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
            **_projected(g),
            "reasons": [{"label": k, "points": round(v, 1)} for k, v in forecast.reasons_for(fc, g)[:4]],
            "reasons_side": _reasons_side(g),
            "status": g.status, "home_pts": _int(g.home_pts), "away_pts": _int(g.away_pts),
            "locked": _locked(saved, g.game_id), "locked_pick": saved.get(g.game_id),
            "out_home": _out(fc, g, "home"),
            "out_away": _out(fc, g, "away"),
            "tip_passed": isinstance(g.tip_utc, str) and g.tip_utc <= forecast.utc_stamp(forecast.utc_now()),
            "has_report": bool(getattr(g, "has_report", 0) or 0),
        })
    dates = sorted(fc.predictions.loc[fc.predictions["season"] == fc.predictions["season"].max(), "game_date"].unique())
    earlier = [d for d in dates if d < (target or "")]
    later = [d for d in dates if d > (target or "")]
    note = _provisional(fc, target)   # margin2 as the main model, after the switch
    return {"date": target, "model": fc.model, "data_through": fc.last_result_date, "games": out,
            "out_label": "expected out" if fc.model == forecast.CHALLENGER else "out",
            "provisional": bool(note), "provisional_note": note,
            "challenger": forecast.challenger_model(cfg),
            "today": forecast.eastern_today().isoformat(),
            "prev_date": earlier[-1] if earlier else None, "next_date": later[0] if later else None}


@app.get("/api/challenger")
def challenger(date: str | None = None):
    """The challenger's forecasts for `date` (default: as /api/tonight picks it), for the
    game cards: its chance, margin, projected score, top reasons and listed missing players,
    the forecast it saved before tip-off (locked_pick, null if none),
    `notes` (games it left out for a missing input), and `provisional` with its one-line
    `provisional_note` (margin2's forecasts of a day after the next game day). margin2 takes
    about a minute the first time after new data; {available: false, reason} when it's off or
    has no forecasts."""
    cfg = load_config()
    name = forecast.challenger_model(cfg)
    if name == forecast.CHALLENGER and not cfg.margin2.enabled:
        fc, why = None, forecast.MARGIN2_OFF
    elif name == forecast.CHALLENGER:
        fc, why = _margin2()
    else:
        fc = _models().get(name)
        why = None if fc is not None else f"no {name} forecasts for this season"
    if fc is None:
        return {"available": False, "model": name, "reason": why, "date": date, "games": [], "notes": []}
    conn = _conn()
    target, games = _slate_date(fc.predictions, date)
    saved = _saved_picks(conn, target, name)
    out = [{"game_id": g.game_id, "home_prob": round(g.home_prob, 4), "home_margin": round(g.home_margin, 1),
            **_projected(g),
            "reasons": [{"label": k, "points": round(v, 1)} for k, v in forecast.reasons_for(fc, g)[:4]],
            "reasons_side": _reasons_side(g),
            "out_home": _out(fc, g, "home"), "out_away": _out(fc, g, "away"),
            "locked": _locked(saved, g.game_id), "locked_pick": saved.get(g.game_id)}
           for g in games.itertuples()]
    margin2 = name == forecast.CHALLENGER
    note = _provisional(fc, target)
    return {"available": True, "model": name, "reason": None, "date": target, "games": out,
            "out_label": "expected out" if margin2 else "out",
            "out_note": ("Points are each player's expected missing value tonight, before margin2's correction for "
                         "absences already in each team's results, so they need not match the injuries reason."
                         if margin2 else ""),
            "provisional": bool(note), "provisional_note": note,
            "notes": list(fc.notes)}


def _health_payload(result, model: str) -> dict:
    """A backtest result as the page draws it: scores, calibration, rolling Brier, by season."""
    first, last = result.first, result.last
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
        "model": model,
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


def _health():
    cfg = load_config()
    first, last = cfg.splits.validate
    out = _health_payload(backtest_margin(_features(), cfg.margin, first, last, cfg.elo), "margin")
    out["available"] = True
    return out


def _health_margin2():
    """margin2's validation backtest (cfg.splits.validate, never a test season), or why there is none."""
    cfg = load_config()
    first, last = cfg.splits.validate
    unavailable = lambda why: {"available": False, "model": forecast.CHALLENGER, "reason": why}
    try:
        check_margin2_seasons_allowed(last, cfg.splits, final_test=False)
        features, why = _margin2_features()
        if features is None:
            return unavailable(why)
        out = _health_payload(backtest_margin2(features, cfg.margin2, first, last, cfg.elo), forecast.CHALLENGER)
    except Exception as error:   # e.g. no margin2 forecast in those seasons to score
        return unavailable(f"the validation backtest failed: {forecast.skip_reason(error)}")
    out["available"] = True
    return out


@app.get("/api/health")
def health(model: str | None = None):
    """A model's validation backtest: the main model's by default, or ?model=margin or
    ?model=margin2 (margin2's is computed apart, about a minute the first time). Each answer
    says the model, its role (main model or challenger) and, when available, a label; margin's
    carries its one-time final test too (reports/final_test.json)."""
    cfg = load_config()
    main = cfg.main_model if cfg.main_model in ("margin", forecast.CHALLENGER) else "margin"
    name = model or main
    if name not in ("margin", forecast.CHALLENGER):
        raise HTTPException(404, f"no health backtest for model {model!r} (margin or margin2)")
    role = "main model" if name == main else "challenger"
    if name == forecast.CHALLENGER and not cfg.margin2.enabled:
        out = {"available": False, "model": name, "reason": forecast.MARGIN2_OFF}
    elif name == forecast.CHALLENGER:
        out = dict(_cached("health_margin2", _health_margin2, extra=cfg.margin2))
    else:
        out = dict(_cached("health", _health))
        final = cfg.reports_dir / "final_test.json"
        if final.exists():   # margin's one-time final test
            import json
            out["final_test"] = json.loads(final.read_text())
    out["role"] = role
    if out.get("available"):
        first, last = cfg.splits.validate
        out["label"] = f"{name} ({role}), validation {season_label(first)} to {season_label(last)}"
    return out


def warm_up():
    """Start the slow work (inputs, models, simulations) as soon as the server starts,
    so the first page load doesn't wait for all of it. margin2 comes last, after every
    section that doesn't need it (whichever role it has)."""
    def run():
        for step in (_features, _models, lambda: health("margin"), playoffs, cup, _margin2,
                     lambda: health(forecast.CHALLENGER)):
            try:
                step()
            except Exception:  # a failure shows up when the page asks; don't crash the server
                pass
    threading.Thread(target=run, daemon=True).start()


def _apart_days(conn, model_a: str, model_b: str, runs=()) -> list[dict]:
    """The games both models saved, but in different runs (more than forecast.SAME_RUN_MINUTES
    apart and not inside one of `runs`, the automatic runs' start and end times), which
    forecast.head_to_head leaves out of the comparison (its `apart`), by day and by which model
    saved later, newest day first: {date, games, later, earlier, min_seconds, max_seconds}, the
    seconds being the shortest and the longest wait between the two saves that day.

    The same pairs and the same test (forecast.same_run) as head_to_head, so the games add up
    to its `apart`. Example: on Dec 13, 2026 margin saved at 19:55:30 UTC and margin2 at
    20:37:54; with no runs known, that day's 4 shared games are left out: {date: 2026-12-13,
    games: 4, later: margin2, earlier: margin, min_seconds: 2544, max_seconds: 2544} (42
    minutes 24 seconds). With the job's runs.jsonl they're in: both saves fall inside the run
    from 19:29:12 to 20:37:54."""
    pairs = pd.read_sql_query("""
        SELECT a.game_date, a.locked_at_utc AS locked_a, b.locked_at_utc AS locked_b
        FROM predictions a JOIN predictions b ON b.game_id = a.game_id AND b.model = ?
        WHERE a.model = ?""", conn, params=(model_b, model_a))
    if pairs.empty:
        return []
    stamp = lambda column: pd.to_datetime(pairs[column], utc=True, format="ISO8601")
    between = stamp("locked_b") - stamp("locked_a")
    pairs["seconds"] = between.abs().dt.total_seconds().round().astype(int)
    pairs["later"] = [model_b if wait > pd.Timedelta(0) else model_a for wait in between]
    apart = pairs[~forecast.same_run(stamp("locked_a"), stamp("locked_b"), runs)]
    days = [{"date": day, "games": len(rows), "later": later, "earlier": model_a if later == model_b else model_b,
             "min_seconds": int(rows["seconds"].min()), "max_seconds": int(rows["seconds"].max())}
            for (day, later), rows in apart.groupby(["game_date", "later"])]
    return sorted(days, key=lambda d: d["date"], reverse=True)


def _head_to_head(conn, main: str, other: str, runs=()) -> dict:
    """forecast.head_to_head as /api/log sends it, with `line` (head_to_head_line, as `nba log`
    prints it), `backup_line` (backup_line: the games the regular saves don't pair, compared on
    their backup saves, never part of the switch rule; '' when there are none), the days it left
    out (`apart_days`, _apart_days) and `same_run_minutes`. The two are read in one read
    transaction, so a forecast saved in between can't make the days disagree with the count."""
    began = not conn.in_transaction
    if began:
        conn.execute("BEGIN")
    try:
        h2h = forecast.head_to_head(conn, main, other, runs)
        days = _apart_days(conn, main, other, runs)
    finally:
        if began:
            conn.rollback()   # it only read
    return {**h2h, "line": forecast.head_to_head_line(h2h), "backup_line": forecast.backup_line(h2h),
            "apart_days": days, "same_run_minutes": forecast.SAME_RUN_MINUTES}


def _run_intervals(cfg) -> list:
    """The automatic runs' (start, end) times from the job's runs.jsonl, for the head-to-head's
    same-run test ([] when there's no record, or it can't be read)."""
    from nbaforecast import autorun, autorun_entry
    try:
        return autorun.run_intervals(autorun_entry.read_records(autorun.paths(cfg).runs))
    except Exception:   # the page must never fail on the job's record
        return []


@app.get("/api/log")
def log(limit: int = 50):
    conn = _conn()
    cfg = load_config()
    main, other = cfg.main_model, forecast.challenger_model(cfg)
    entries = forecast.prediction_log(conn, main)
    elo_entries = forecast.prediction_log(conn, "elo")
    other_entries = forecast.prediction_log(conn, other)
    # the challenger's graded forecast of each game, and whether it is a backup: shown next to the main model's
    # only when both are the same kind, as the head-to-head pairs them (a regular save never meets a backup)
    other_prob = {g: (prob, bool(backup)) for g, prob, backup in
                  zip(other_entries["game_id"], other_entries["home_prob"], other_entries["backup"])}
    teams = forecast.team_lookup(conn)
    abbr = lambda tid: teams.get(tid, {}).get("abbr", "?")
    rows = []
    for e in entries.head(limit).itertuples():
        home_fav = e.home_prob >= 0.5
        theirs, kind = other_prob.get(e.game_id, (None, None))
        theirs = theirs if kind == bool(e.backup) else None
        rows.append({
            "date": e.game_date, "away": abbr(e.away_team_id), "home": abbr(e.home_team_id),
            "pick": abbr(e.home_team_id) if home_fav else abbr(e.away_team_id),
            "prob": round(max(e.home_prob, 1 - e.home_prob), 4), "spread": round(abs(e.home_margin), 1),
            # the challenger's locked chance for the same pick, when it locked this game too (both regular
            # saves, or both backups)
            "challenger_prob": None if theirs is None else round(theirs if home_fav else 1 - theirs, 4),
            "status": e.status, "home_pts": _int(e.home_pts), "away_pts": _int(e.away_pts),
            "hit": None if pd.isna(e.hit) else bool(e.hit), "locked_at": e.locked_at_utc,
            # no regular save of this game: graded on the automatic update's backup from earlier that day
            "backup": bool(e.backup),
        })
    empty = {"locked": 0, "graded": 0, "hits": 0, "misses": 0}
    summary = forecast.log_summary(entries) if not entries.empty else empty
    elo_summary = forecast.log_summary(elo_entries) if not elo_entries.empty else empty
    other_summary = forecast.log_summary(other_entries) if not other_entries.empty else empty
    return {"model": main, "summary": _clean(summary), "elo_summary": _clean(elo_summary),
            "challenger": {"model": other, "summary": _clean(other_summary)},
            "head_to_head": _clean(_head_to_head(conn, main, other, _run_intervals(cfg))),
            "rows": rows}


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
        return {"sims": result.sims, "tau": result.tau, "games_played": len(snap.played), "teams": rows,
                "model": ODDS_MODEL}
    return _cached("playoffs", build)


def _knockout_games(conn, season: int, teams: dict) -> list[dict]:
    """The season's Cup knockout games on the schedule, played or not, in date order, each with
    its round: a team's first knockout game is its quarterfinal (QF), the next its semifinal
    (SF), then the final. Each side's points, and the winner, once the game is final."""
    rows = conn.execute(
        "SELECT game_id, game_date, cup_stage, status, home_team_id, away_team_id, home_pts, away_pts, "
        "arena_name, arena_city, neutral_site FROM games WHERE season = ? AND cup_stage IN ('knockout', 'final') "
        "ORDER BY game_date, tip_utc, game_id", (season,)).fetchall()
    conf, seen, out = conferences(), set(), []
    for game_id, day, stage, status, home, away, home_pts, away_pts, arena, city, neutral in rows:
        played = status == "final" and home_pts is not None and away_pts is not None
        side = lambda t, pts: {"id": int(t), "team": teams.get(t, {}).get("abbr", "?"),
                               "name": teams.get(t, {}).get("name", "?"), "pts": int(pts) if played else None}
        out.append({
            "game_id": game_id, "round": "final" if stage == "final" else "SF" if {home, away} & seen else "QF",
            "conference": None if stage == "final" else conf.get(home), "date": day, "arena": arena,
            "city": city, "neutral": bool(neutral), "status": status,
            "home": side(home, home_pts), "away": side(away, away_pts),
            "winner": teams.get(home if home_pts > away_pts else away, {}).get("abbr", "?") if played else None,
        })
        seen |= {home, away}
    return out


def _cup_odds_before(cfg, features: pd.DataFrame, season: int, day: str):
    """The Cup odds from when the knockouts began, on `day`: forecast.cup_odds's steps, with each
    team's strength from its first game on or after that day (take_snapshot: for a team whose
    quarterfinal came a day later, `day`'s results count too) and every knockout game still to
    play (the Cup backtest's "knockouts start" snapshot). simulate_cup plays every knockout game
    itself, so once one is played, these are the odds the page shows, said to be from then."""
    fit = margin_model.run_margin(features, cfg.margin, (season, season)).fits[0]
    setup = cup_setup(features, season, day, live=False, weights=fit.weights)
    snap = take_snapshot(features, fit.weights, fit.sigma, season, day, cfg.elo.points_per_elo, live=False)
    return simulate_cup(setup, snap, fit.margin_sigma, cfg.simulator.sims, tau=cfg.simulator.tau)


@app.get("/api/cup")
def cup():
    def build():
        cfg = load_config()
        conn = _conn()
        features = _features()
        out = forecast.cup_odds(conn, cfg, features)
        if out is None:
            return {"available": False, "model": ODDS_MODEL}
        result, table, field = out
        teams = forecast.team_lookup(conn)
        season = int(features["season"].max())   # the season cup_odds simulates
        games = _knockout_games(conn, season, teams)
        # Once a knockout game is played, the odds from the day the knockouts began.
        odds_as_of = min(g["date"] for g in games) if any(g["winner"] for g in games) else None
        if odds_as_of:
            result = _cup_odds_before(cfg, features, season, odds_as_of)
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
        played, total = conn.execute("SELECT SUM(status = 'final'), COUNT(*) FROM games WHERE season = ? AND "
                                     "cup_stage = 'group'", (season,)).fetchone()
        contenders = [dict(side(r.team_id), conference=r.conference) for r in result.odds.itertuples() if r.quarters > 0]
        return {"available": True, "sims": result.sims, "bracket": bracket, "groups": groups,
                "group_games": {"played": played or 0, "total": total},
                "contenders": sorted(contenders, key=lambda c: -c["champion"]), "model": ODDS_MODEL,
                "knockouts": games, "odds_as_of": odds_as_of,
                "over": any(g["round"] == "final" and g["winner"] for g in games)}
    return _cached("cup", build)
