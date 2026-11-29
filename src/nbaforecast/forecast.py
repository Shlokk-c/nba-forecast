"""Today's forecasts, the reasons behind each pick, and the prediction log.

The prediction log is the second honest test (the backtest is the first): a forecast is
saved before tip-off, never edited, and scored once the game is final. Nothing about
it can be tuned after the fact.
"""

import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from nbaforecast.config import Config, EloSettings
from nbaforecast.eval.metrics import calibration, calibration_gap, score, spread_mae
from nbaforecast.models import margin as margin_model
from nbaforecast.models.elo import EloRun, load_games, run_elo

EASTERN = ZoneInfo("America/New_York")  # NBA game dates are US Eastern dates
MODEL = "elo"


@dataclass
class ModelForecast:
    """One model's forecasts for every game it covers, plus what's needed to explain them."""
    model: str                      # "elo" or "margin"
    predictions: pd.DataFrame
    settings: object
    last_result_date: str | None
    home_court_points: float        # Elo's current home-court bonus, in points
    injury_points: float = 0.0      # points per unit of missing player value (the margin model's weight)


def run_models(conn, cfg: Config, features: pd.DataFrame | None = None) -> dict[str, ModelForecast]:
    """Run Elo over all history, and the margin model for the latest season.

    Pass `features` (from features.build.build_from_db) to reuse inputs already built.
    """
    from nbaforecast.features.build import build_from_db

    games = load_games(conn)
    elo_run = run_elo(games, cfg.elo)
    hc = elo_run.home_court / cfg.elo.points_per_elo
    out = {"elo": ModelForecast("elo", elo_run.predictions, cfg.elo, elo_run.last_result_date, hc)}
    if games.empty:
        return out
    features = build_from_db(conn, cfg.elo, elo_run) if features is None else features
    season = int(games["season"].max())
    run = margin_model.run_margin(features, cfg.margin, (season, season))
    if not run.predictions.empty:
        weight = run.fits[-1].weights.get("inj_diff", 0.0) if run.fits else 0.0
        out["margin"] = ModelForecast("margin", run.predictions, cfg.margin, elo_run.last_result_date, hc, weight)
    return out


def main_forecast(models: dict[str, ModelForecast], cfg: Config) -> ModelForecast:
    return models.get(cfg.main_model) or models["elo"]


def reasons_for(fc: ModelForecast, row) -> list[tuple[str, float]]:
    if fc.model == "margin":
        return margin_model.reasons(row, fc.settings.groups)
    return reasons(row, fc.settings)


def lock_all(conn, models: dict[str, ModelForecast], now_utc: datetime | None = None) -> dict[str, int]:
    """Lock today's forecasts from every model, so the live log can compare them."""
    return {name: lock_predictions(conn, fc.predictions, fc.settings, now_utc, model=name)
            for name, fc in models.items()}


def eastern_today(now_utc: datetime | None = None) -> date:
    return (now_utc or datetime.now(timezone.utc)).astimezone(EASTERN).date()


def utc_stamp(moment: datetime) -> str:
    """The same format the schedule uses for tip-off, so the two compare as text."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def team_lookup(conn) -> dict[int, dict[str, str]]:
    """Each franchise's most recent abbreviation and name (Seattle shows as OKC)."""
    rows = conn.execute("""
        SELECT t.team_id, t.team_abbr, t.team_name FROM team_seasons t
        JOIN (SELECT team_id, MAX(season) AS season FROM team_seasons GROUP BY team_id) latest
          ON latest.team_id = t.team_id AND latest.season = t.season""")
    return {tid: {"abbr": abbr, "name": name} for tid, abbr, name in rows}


def reasons(row, settings: EloSettings) -> list[tuple[str, float]]:
    """Why the favorite is favored, in points, from the favorite's side.

    Example: BOS (1650) hosts CHA (1450) with home court 40 Elo points:
        +7.5 strength  (200 / 26.8)
        +1.5 home      (40 / 26.8)
    When the road team is favored, home court shows as a negative "road" reason.
    In Phase 2 Elo has only these two parts; Phase 3 adds rest, travel and more.
    """
    home_fav = row.home_margin >= 0
    sign = 1 if home_fav else -1
    strength = sign * (row.home_elo - row.away_elo) / settings.points_per_elo
    home = sign * row.home_court / settings.points_per_elo
    out = [("strength", strength)]
    if row.home_court:
        out.append(("home" if home_fav else "road", home))
    return out


def slate(predictions: pd.DataFrame, day: str) -> pd.DataFrame:
    return predictions[predictions["game_date"] == day].sort_values(["tip_utc", "game_id"])


def next_slate_date(predictions: pd.DataFrame, today: str) -> str | None:
    upcoming = predictions.loc[(predictions["game_date"] >= today) & (predictions["status"] == "scheduled"), "game_date"]
    return upcoming.min() if not upcoming.empty else None


def data_is_fresh(conn, today: date) -> tuple[bool, str]:
    """Forecasts are only locked when every recent game already has its final score.

    Otherwise a forecast would be missing last night's results, and the log would
    understate the model.
    """
    since = (today - timedelta(days=3)).isoformat()
    pending = conn.execute("SELECT COUNT(*) FROM games WHERE status = 'scheduled' AND game_date >= ? AND game_date < ?",
                           (since, today.isoformat())).fetchone()[0]
    if pending:
        return False, f"{pending} recent game(s) have no final score yet; run `nba update`"
    return True, "ok"


def lock_predictions(conn, predictions: pd.DataFrame, settings, now_utc: datetime | None = None,
                     model: str = MODEL) -> int:
    """Save forecasts for today's games that haven't tipped off.

    Only today's: tomorrow's forecast should include tonight's results, and a saved
    forecast can't be replaced. Insert-only: a game that already has a saved forecast
    keeps it, even if the model or the data changes later. Returns how many were saved.
    """
    now_utc = now_utc or datetime.now(timezone.utc)
    today = eastern_today(now_utc)
    fresh, _ = data_is_fresh(conn, today)
    if not fresh:
        return 0
    p = predictions
    now = utc_stamp(now_utc)
    window = (p["status"] == "scheduled") & p["tip_utc"].notna() & (p["tip_utc"] > now) \
        & (p["game_date"] == today.isoformat())
    rows = [(g.game_id, model, now, g.tip_utc, g.game_date, int(g.home_team_id), int(g.away_team_id),
             float(g.home_prob), float(g.home_margin),
             None if pd.isna(g.proj_home) else float(g.proj_home),
             None if pd.isna(g.proj_away) else float(g.proj_away),
             g.data_through, json.dumps(asdict(settings)))
            for g in p[window].itertuples(index=False)]
    with conn:
        before = conn.total_changes
        conn.executemany("INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        return conn.total_changes - before


def prediction_log(conn, model: str = MODEL) -> pd.DataFrame:
    """Every saved forecast, with the final score once the game has been played."""
    log = pd.read_sql_query("""
        SELECT p.*, g.status, g.home_pts, g.away_pts
        FROM predictions p LEFT JOIN games g ON g.game_id = p.game_id
        WHERE p.model = ? ORDER BY p.game_date DESC, p.tip_utc DESC""", conn, params=(model,))
    final = log["status"] == "final"
    log["home_won"] = (log["home_pts"] > log["away_pts"]).where(final)
    log["hit"] = ((log["home_prob"] >= 0.5) == log["home_won"]).where(final)
    return log


def log_summary(log: pd.DataFrame) -> dict:
    done = log[log["status"] == "final"]
    out = {"locked": int(len(log)), "graded": int(len(done)), "hits": int(done["hit"].sum()) if len(done) else 0}
    out["misses"] = out["graded"] - out["hits"]
    if len(done):
        out.update({k: v for k, v in score(done["home_prob"], done["home_won"].astype(int)).items() if k != "games"})
        out["spread_mae"] = spread_mae(done["home_margin"], done["home_pts"] - done["away_pts"])
        out["calibration_gap"] = calibration_gap(calibration(done["home_prob"], done["home_won"].astype(int)))
    return out


def missing_in_points(listed, points_per_value: float) -> list[tuple[str, float]]:
    """'LeBron James (0.022), Joel Embiid (0.018)' -> [('LeBron James', 1.7), ('Joel Embiid', 1.4)]."""
    import re
    if not isinstance(listed, str) or not listed:
        return []
    return [(name.strip(), float(value) * points_per_value) for name, value in re.findall(r"([^,(]+?) \(([0-9.]+)\)", listed)]


def season_odds(conn, cfg: Config, features: pd.DataFrame | None = None, sims: int | None = None):
    """Simulate the rest of the current season and the playoffs. Returns (SimResult, Snapshot)."""
    from nbaforecast.features.build import build_from_db
    from nbaforecast.sim.season import simulate, take_snapshot

    features = build_from_db(conn, cfg.elo) if features is None else features
    season = int(features["season"].max())
    run = margin_model.run_margin(features, cfg.margin, (season, season))
    fit = run.fits[0]
    snap = take_snapshot(features, fit.weights, fit.sigma, season, eastern_today().isoformat(),
                         cfg.elo.points_per_elo, live=True)
    return simulate(snap, sims or cfg.simulator.sims, tau=cfg.simulator.tau), snap


def cup_odds(conn, cfg: Config, features: pd.DataFrame | None = None, sims: int | None = None):
    """The current season's Cup: real group standings, the knockout field, and each team's odds.

    Returns (CupResult, standings table, field) or None if this season has no Cup games.
    """
    from nbaforecast.features.build import build_from_db
    from nbaforecast.sim.cup import cup_setup, knockout_field, real_standings, simulate_cup
    from nbaforecast.sim.season import take_snapshot

    features = build_from_db(conn, cfg.elo) if features is None else features
    season = int(features["season"].max())
    setup = cup_setup(features, season, None, live=True)
    if setup.groups.empty:
        return None
    fit = margin_model.run_margin(features, cfg.margin, (season, season)).fits[0]
    setup = cup_setup(features, season, None, live=True, weights=fit.weights)
    snap = take_snapshot(features, fit.weights, fit.sigma, season, eastern_today().isoformat(),
                         cfg.elo.points_per_elo, live=True)
    result = simulate_cup(setup, snap, fit.margin_sigma, sims or cfg.simulator.sims, tau=cfg.simulator.tau)
    table = real_standings(setup)
    field = knockout_field(table) if setup.groups["status"].eq("final").all() else None
    return result, table, field
