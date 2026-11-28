"""Today's forecasts, the reasons behind each pick, and the prediction log.

The prediction log is the second honest test (the backtest is the first): a forecast is
saved before tip-off, never edited, and scored once the game is final. Nothing about
it can be tuned after the fact.
"""

import json
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from nbaforecast.config import EloSettings
from nbaforecast.eval.metrics import calibration, calibration_gap, score, spread_mae
from nbaforecast.models.elo import EloRun, load_games, run_elo

EASTERN = ZoneInfo("America/New_York")  # NBA game dates are US Eastern dates
MODEL = "elo"


def eastern_today(now_utc: datetime | None = None) -> date:
    return (now_utc or datetime.now(timezone.utc)).astimezone(EASTERN).date()


def utc_stamp(moment: datetime) -> str:
    """The same format the schedule uses for tip-off, so the two compare as text."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_model(conn, settings: EloSettings) -> EloRun:
    return run_elo(load_games(conn), settings)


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


def lock_predictions(conn, run: EloRun, settings: EloSettings, now_utc: datetime | None = None) -> int:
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
    p = run.predictions
    now = utc_stamp(now_utc)
    window = (p["status"] == "scheduled") & p["tip_utc"].notna() & (p["tip_utc"] > now) \
        & (p["game_date"] == today.isoformat())
    rows = [(g.game_id, MODEL, now, g.tip_utc, g.game_date, int(g.home_team_id), int(g.away_team_id),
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
