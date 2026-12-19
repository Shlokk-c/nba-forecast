"""Today's forecasts, the reasons behind each pick, and the prediction log.

The prediction log is the second honest test (the backtest is the first): a forecast is
saved before tip-off, never edited, and scored once the game is final. Nothing about
it can be tuned after the fact.

Three models are locked side by side: elo, margin and margin2. main_model in config.yaml
(margin) leads, and the other of margin and margin2 is the challenger (challenger_model):
margin2 until a switch, margin after it. margin2 replaces margin only by the switch rule
below, judged on the live log, and only by a manual edit of main_model in config.yaml.

The automatic update also saves a backup earlier on each game day (BACKUP_TABLE, from 12:00 PM
ET). A game's forecast is the regular save when there is one, else, once the game has tipped
(no regular save can come any more), that backup (prediction_log): so a game still gets graded
when the regular save never happened. Backups never count toward the switch rule: head_to_head
compares them apart.
"""

import json
import math
import re
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from nbaforecast.config import Config, EloSettings
from nbaforecast.eval.metrics import calibration, calibration_gap, score, spread_mae
from nbaforecast.models import margin as margin_model
from nbaforecast.models.elo import EloRun, load_games, run_elo

EASTERN = ZoneInfo("America/New_York")  # NBA game dates are US Eastern dates
MODEL = "elo"
CHALLENGER = "margin2"
MARGIN2_OFF = "turned off in config.yaml (margin2.enabled: false)"
MIN_LISTED_POINTS = 0.05   # a listed player worth less than this isn't shown (it would read -0.0)
PROVISIONAL = "provisional: margin2's stakes and injury inputs stop before the games of {day}"

# THE AGREED SWITCH RULE (approved by the user on 2026-11-29): "margin2 replaces margin as
# main_model once both models have been locked on at least 500 of the same games and those
# games are graded, provided margin2's Brier score on those shared games is lower. Otherwise
# margin2 stays the challenger, and the comparison is looked at again at the end of the
# season." So it is decided once, on the first 500 shared graded games (switch_rule); later
# games are shown for the end-of-season look but don't re-decide it. Nothing is stored: the
# decision is recomputed from the prediction log on every call (switch_rule says when it can
# still change). The switch itself is a manual edit of main_model in config.yaml: this code
# only shows the progress toward the rule (head_to_head's "rule" block) and never switches.
SWITCH_MIN_SHARED_GAMES = 500
# Two models' forecasts of a game are compared only when locked in the same run: within this
# many minutes of each other (margin2 is locked about 30 seconds after elo and margin, once it
# is built), or both inside one automatic run's start and end, as the job's runs.jsonl records
# them (lock runs and backup runs). One run downloads once and reads one injury report, and holds
# the run lock, so nothing else saves in between, however long the Mac sleeps in it (Dec 13, 2026:
# margin2 42 minutes after margin). A forecast locked in a later run may know a newer injury report.
SAME_RUN_MINUTES = 15
LOG_TABLE = "predictions"              # the prediction log: the regular save before tip-off
BACKUP_TABLE = "backup_predictions"    # the automatic update's backup save, earlier the same day


@dataclass
class ModelForecast:
    """One model's forecasts for every game it covers, plus what's needed to explain them."""
    model: str                      # "elo", "margin" or "margin2"
    predictions: pd.DataFrame
    settings: object                # EloSettings, MarginSettings or Margin2Settings
    last_result_date: str | None
    home_court_points: float        # Elo's current home-court bonus, in points
    injury_points: float = 0.0      # margin's points per unit of missing player value (its weight). margin2's
                                    # differ by game: always read them with injury_points(fc, row)
    notes: list[str] = field(default_factory=list)   # warnings to show with the forecasts (games left out)


class Models(dict):
    """run_models' result: model name -> ModelForecast, in the order they are locked (elo,
    margin, margin2), plus `skipped`: model name -> why that model has no forecasts this time,
    and the plain feature table and raw tables it used (`features`, `tables`; add_margin2
    reuses them)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.skipped: dict[str, str] = {}
        self.features: pd.DataFrame | None = None
        self.tables = None


class ModelSkipped(Exception):
    """A model has no forecasts for an expected reason; str(error) says why."""


def skip_reason(error: BaseException) -> str:
    """One line for the warning that a model was skipped."""
    if isinstance(error, ModelSkipped):
        return str(error)
    text = " ".join(f"{type(error).__name__}: {error}".split())
    return text if len(text) <= 300 else text[:297] + "..."


def run_models(conn, cfg: Config, features: pd.DataFrame | None = None, *, include_margin2: bool = True,
               tables=None) -> Models:
    """Run Elo over all history, the margin model for the latest season, and margin2 for it
    when it can.

    The raw tables are loaded once (features.build.load_tables) and the plain feature table
    is built once; margin2 adds its inputs to that same table. Pass `features` (the plain
    table, from build_from_tables or build_from_db) and/or `tables` to reuse what's already
    loaded or built.

    elo and margin come out exactly as they would without margin2: margin2 runs last, and
    any error while building its inputs or running it leaves the others as they are. Its
    reason is then in the result's `skipped["margin2"]`, for callers to show (a database with
    no player box scores at all, or a latest season with no margin2 forecast, are skipped the
    same way). margin2 is left out without counting as skipped when include_margin2=False
    (add_margin2 adds it later; the dashboard computes it on its own, see margin2_forecast)
    or when it is turned off in config.yaml.
    """
    from nbaforecast.features.build import build_from_tables, load_tables

    if tables is None and features is None:
        tables = load_tables(conn)
    games = tables.games if tables is not None else load_games(conn)
    elo_run = run_elo(games, cfg.elo)
    hc = elo_run.home_court / cfg.elo.points_per_elo
    out = Models(elo=ModelForecast("elo", elo_run.predictions, cfg.elo, elo_run.last_result_date, hc))
    if games.empty:
        return out
    features = build_from_tables(tables, cfg.elo, elo_run) if features is None else features
    season = int(games["season"].max())
    run = margin_model.run_margin(features, cfg.margin, (season, season))
    if not run.predictions.empty:
        weight = run.fits[-1].weights.get("inj_diff", 0.0) if run.fits else 0.0
        out["margin"] = ModelForecast("margin", run.predictions, cfg.margin, elo_run.last_result_date, hc, weight)
    out.features, out.tables = features, tables
    if include_margin2:
        add_margin2(conn, cfg, out)
    return out


def add_margin2(conn, cfg: Config, models: Models) -> Models:
    """Add margin2's forecasts for the latest season to run_models' result (made with
    include_margin2=False), on the tables it already loaded and built. Any error while
    building margin2's inputs or running it goes to models.skipped["margin2"] and leaves the
    other models as they are. Nothing happens when margin2 is turned off or no games are stored."""
    if not cfg.margin2.enabled or models.features is None:
        return models
    try:
        models[CHALLENGER] = margin2_forecast(conn, cfg, models.features, models["elo"], models.tables)
    except Exception as error:   # the challenger never costs elo or margin their forecasts
        models.skipped[CHALLENGER] = skip_reason(error)
    return models


def run_and_lock(conn, cfg: Config, *, lock: bool = True, status=None,
                 day: date | None = None, table: str = LOG_TABLE) -> tuple[Models, dict[str, int]]:
    """Every model's forecasts (as run_models), locked in two steps: what `nba update` and
    `nba today` run.

    elo and margin are locked as soon as they are ready (about 10 s on the full database);
    then margin2 is built (about 30 s more) and locked with its own clock. So margin2's time,
    or a hard stop while it's built (Ctrl+C, the process killed), never costs the others their
    locks. A game that tips off in between is locked by the others only, and the head-to-head
    leaves it out. lock=False only runs the models. `status(text)`, when given, returns a
    context manager shown while each step runs (the command line's spinner). `day`, when
    given (the automatic update passes the Eastern day it is saving), makes both lock steps
    save nothing once it is no longer that day. `table` is where they are saved: the
    prediction log, or BACKUP_TABLE for the automatic update's backup run. Returns the models
    (skipped models in `skipped`) and how many forecasts each model saved.
    """
    status = status or (lambda text: nullcontext())
    challenger = challenger_model(cfg)
    with status("Running the models..."):
        models = run_models(conn, cfg, include_margin2=False)
    saved = lock_all(conn, models, challenger=challenger, day=day, table=table) if lock else {}
    ran = CHALLENGER in models or CHALLENGER in models.skipped
    if cfg.margin2.enabled and models.features is not None and not ran:
        with status("Running margin2 (under a minute on the full database)..."):
            add_margin2(conn, cfg, models)
        if lock and CHALLENGER in models:
            saved.update(lock_all(conn, models, challenger=challenger, only=(CHALLENGER,), day=day, table=table))
    return models, saved


def margin2_inputs(conn, cfg: Config, features: pd.DataFrame, tables=None) -> pd.DataFrame:
    """The feature table with margin2's inputs: `features` as is when it has them already,
    else the plain table plus add_margin2_from_tables (with `tables`, loaded from conn when
    not given). Raises ModelSkipped when margin2 is turned off or the database has no player
    box scores at all (a new season with none of its own yet is fine)."""
    from nbaforecast.features.build import MARGIN2_COLUMNS, add_margin2_from_tables, load_tables

    if not cfg.margin2.enabled:
        raise ModelSkipped(MARGIN2_OFF)
    if set(MARGIN2_COLUMNS) <= set(features.columns):
        return features
    tables = load_tables(conn) if tables is None else tables
    if not tables.has_player_box:
        raise ModelSkipped("no player box scores in the database yet (run `nba update`)")
    return add_margin2_from_tables(features, tables, cfg.margin2)


def margin2_forecast(conn, cfg: Config, features: pd.DataFrame, elo_forecast: ModelForecast,
                     tables=None) -> ModelForecast:
    """margin2's forecasts for the latest season (run_margin2 for that season only).

    `features` is the plain table or one with margin2's inputs already (margin2_inputs adds
    them when missing). `elo_forecast` gives the results date and Elo's home court for the
    display. Raises ModelSkipped when margin2 is off, the database has no player box scores,
    or it has no forecast for the latest season, and lets any other error through: run_models
    turns both into its `skipped` record. A game with a missing input is left out, not the
    whole season, and named in the forecast's `notes`.
    """
    from nbaforecast.models.margin2 import run_margin2
    from nbaforecast.seasons import season_label

    features = margin2_inputs(conn, cfg, features, tables)
    season = int(features["season"].max())
    run = run_margin2(features, cfg.margin2, (season, season), drop_gaps=True)
    if run.predictions.empty and not run.dropped.empty:
        raise ModelSkipped(f"no margin2 forecasts for {season_label(season)}: every game has a missing input "
                           f"({gap_note(run.dropped)})")
    if run.predictions.empty:
        raise ModelSkipped(f"no margin2 forecasts for {season_label(season)}: too few finished games in the "
                           f"seasons before it to train on")
    notes = [] if run.dropped.empty else [f"no forecast for {gap_note(run.dropped)}"]
    # NaN, not 0.0: margin2's points per unit differ by game (row.injury_points), so the scalar must never be used.
    return ModelForecast(CHALLENGER, run.predictions, cfg.margin2, elo_forecast.last_result_date,
                         elo_forecast.home_court_points, injury_points=float("nan"), notes=notes)


def gap_note(dropped: pd.DataFrame, shown: int = 3) -> str:
    """'2 games with a missing input: 0022601200 (2027-04-11; s_fast, home_margin), ...'."""
    games = [f"{g.game_id} ({g.game_date}; {g.missing})" for g in dropped.head(shown).itertuples()]
    more = f" and {len(dropped) - shown} more" if len(dropped) > shown else ""
    return f"{len(dropped)} game{'s' if len(dropped) != 1 else ''} with a missing input: " + ", ".join(games) + more


def main_forecast(models: dict[str, ModelForecast], cfg: Config) -> ModelForecast:
    """The main model's forecasts; if it has none this time, margin's, then Elo's."""
    return models.get(cfg.main_model) or models.get("margin") or models["elo"]


def challenger_model(cfg: Config) -> str:
    """The model compared with the main one: margin2 while it is the challenger, margin if
    main_model is margin2."""
    return "margin" if cfg.main_model == CHALLENGER else CHALLENGER


def reasons_for(fc: ModelForecast, row) -> list[tuple[str, float]]:
    if fc.model == CHALLENGER:
        from nbaforecast.models import margin2 as margin2_model
        return margin2_model.reasons(row, fc.settings.groups)
    if fc.model == "margin":
        return margin_model.reasons(row, fc.settings.groups)
    return reasons(row, fc.settings)


def injury_points(fc: ModelForecast, row) -> float:
    """Points per unit of a missing list's numbers in this game's forecast.

    margin2's differ by game (its injury weight that season times the game's stack scale,
    row.injury_points, about 31-37); margin's is one weight per season (fc.injury_points).
    """
    if fc.model == CHALLENGER:
        return float(row.injury_points)
    return fc.injury_points


def missing_players(fc: ModelForecast, row, side: str) -> list[tuple[str, float]]:
    """One team's listed missing players and the points each costs it in this forecast
    (side "home" or "away"); players worth under 0.05 points are left out.

    margin2's lists are tonight's expected missing value only ("expected out"): its injuries
    reason also nets out absences already baked into each team's results and counts players
    under 50% likely to sit, so the two need not match.
    """
    points = injury_points(fc, row)
    return [(name, value) for name, value in missing_in_points(getattr(row, f"missing_{side}", None), points)
            if abs(value) >= MIN_LISTED_POINTS]


def lock_all(conn, models: dict[str, ModelForecast], now_utc: datetime | None = None, *,
             challenger: str = CHALLENGER, only=None, day: date | None = None,
             table: str = LOG_TABLE) -> dict[str, int]:
    """Lock today's forecasts from the models in `models` (or only those named in `only`),
    under one rule and one clock.

    Each model gets lock_predictions with the same now_utc: today's games that haven't
    tipped off, only when the data is fresh, insert-only. So the log compares the models on
    the same games. `challenger` is the model compared with the main one (challenger_model(cfg):
    margin2 until the switch, margin after it). It is locked last, and a failure while locking
    it costs the others nothing: it is recorded in models.skipped when `models` came from
    run_models, and otherwise raised once the others are locked. Any other model's failure is
    raised at once. With `day` given, nothing is saved once that clock is past that Eastern day
    (wrong_day): a run that froze while the Mac slept can't save the next day's games. `table`
    is the table they go to (lock_predictions).
    """
    now_utc = now_utc or utc_now()
    if wrong_day(now_utc, day):
        return {name: 0 for name in models if only is None or name in only}
    names = [n for n in models if n != challenger] + [n for n in models if n == challenger]
    saved, unrecorded = {}, None
    for name in names:
        if only is not None and name not in only:
            continue
        fc = models[name]
        try:
            saved[name] = lock_predictions(conn, fc.predictions, fc.settings, now_utc, model=name, table=table)
        except Exception as error:
            if name != challenger:
                raise
            saved[name] = 0
            if isinstance(models, Models):
                models.skipped[name] = "not locked: " + skip_reason(error)
            else:
                unrecorded = error
    if unrecorded is not None:
        raise unrecorded
    return saved


def utc_now() -> datetime:
    """The current time in UTC: the one clock every lock and every 'today' reads."""
    return datetime.now(timezone.utc)


def eastern_today(now_utc: datetime | None = None) -> date:
    return (now_utc or utc_now()).astimezone(EASTERN).date()


def wrong_day(now_utc: datetime, day: date | None) -> bool:
    """True when a run meant for Eastern day `day` reads a clock that is already past it (or
    before it). `day=None` means any day is fine: what every manual command passes."""
    return day is not None and eastern_today(now_utc) != day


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


def projected_score(home, away) -> tuple[int, int] | None:
    """A projected score rounded for display, (home, away), or None when there isn't one.

    Rounding each side on its own can show a slight favourite as tied: 113.3 to 112.8 reads
    113-113. Games don't end tied, so when two different projections round to the same number,
    the favourite is put a point ahead, keeping the total about the same: 114-113.
    """
    if home is None or away is None or pd.isna(home) or pd.isna(away):
        return None
    h, a = round(home), round(away)
    if h == a and home != away:
        ahead = round((home + away + 1) / 2)
        h, a = (ahead, ahead - 1) if home > away else (ahead - 1, ahead)
    return int(h), int(a)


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


def provisional_note(day: str | None, schedule: pd.DataFrame, today: str | None = None) -> str:
    """The one-line note for margin2's forecasts of `day` when that day comes after the next
    game day; '' otherwise (callers show it only where margin2's forecasts are shown).

    The next game day is next_slate_date from today (US Eastern), or from the day after the
    latest result when that comes first, read from `schedule` (any model's predictions; Elo's
    cover every stored game). margin2's stakes and injuries-v2 inputs are made for that day,
    so a game further ahead learns nothing from the games in between. Example: on a Monday
    with games, Wednesday's margin2 forecasts are provisional and Monday's are not; on an off
    day, the next day with games is not provisional either. With a score still missing (stale
    data, which the commands warn about and never lock), the inputs stop at the latest result:
    if the weekend's games have no score yet, they are made for Saturday, so Monday's
    forecasts are provisional too. A game left unplayed before the latest result (postponed)
    doesn't hold the next game day back.
    """
    since = today or eastern_today().isoformat()
    results = schedule.loc[schedule["status"] == "final", "game_date"]
    if not results.empty:
        since = min(since, (date.fromisoformat(results.max()) + timedelta(days=1)).isoformat())
    next_day = next_slate_date(schedule, since)
    if day is None or next_day is None or day <= next_day:
        return ""
    return PROVISIONAL.format(day=next_day)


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


def why_nothing_saved(conn, now_utc: datetime | None = None, models: dict | None = None) -> str:
    """Why a run just now locked no new forecast (lock_all saved 0 for every model), in words
    for the command line. Same clock and rule as lock_predictions, in this order:

        data_is_fresh's message                     a recent game has no final score yet
        "no games today"                            none on today's schedule (US Eastern)
        "every game today has tipped off"           today's games have started or finished
        "every game left today is already locked"   an earlier run today locked them (the
                                                    log is insert-only)

    `models` is that run's result (run_and_lock's). When one of its models was skipped (it
    failed to build or to lock: models.skipped), the last reason isn't true of that model, so
    it names the ones it is true of: "every game left today is already locked by elo and margin".
    """
    now_utc = now_utc or utc_now()
    today = eastern_today(now_utc)
    fresh, why = data_is_fresh(conn, today)
    if not fresh:
        return why
    games, left = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(status = 'scheduled' AND tip_utc > ?), 0) FROM games WHERE game_date = ?",
        (utc_stamp(now_utc), today.isoformat())).fetchone()
    if not games:
        return "no games today"
    if not left:
        return "every game today has tipped off"
    skipped = getattr(models, "skipped", None) or {}
    locked_by = [name for name in (models or {}) if name not in skipped] if skipped else []
    if not locked_by:
        return "every game left today is already locked"
    names = locked_by[0] if len(locked_by) == 1 else ", ".join(locked_by[:-1]) + " and " + locked_by[-1]
    return f"every game left today is already locked by {names}"


def lock_predictions(conn, predictions: pd.DataFrame, settings, now_utc: datetime | None = None,
                     model: str = MODEL, *, day: date | None = None, table: str = LOG_TABLE) -> int:
    """Save forecasts for today's games that haven't tipped off.

    Only today's: tomorrow's forecast should include tonight's results, and a saved
    forecast can't be replaced. Insert-only: a game that already has a saved forecast
    keeps it, even if the model or the data changes later. Returns how many were saved.
    With `day` given, nothing is saved unless it is still that Eastern day (wrong_day).
    `table` is the prediction log (LOG_TABLE) or the backup save's table (BACKUP_TABLE), which
    has the same columns and the same rule: a backup row never blocks the regular save.
    """
    if table not in (LOG_TABLE, BACKUP_TABLE):
        raise ValueError(f"forecasts are saved to {LOG_TABLE} or {BACKUP_TABLE}, not {table}")
    now_utc = now_utc or utc_now()
    if wrong_day(now_utc, day):
        return 0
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
        conn.executemany(f"INSERT OR IGNORE INTO {table} VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        return conn.total_changes - before


def has_backup_table(conn) -> bool:
    """Whether the database has the backup table yet. store.connect makes it, so a database that
    no write has opened since the table was added has none: every reader of it asks first (the
    automatic update's check opens the database without the schema script)."""
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                        (BACKUP_TABLE,)).fetchone() is not None


# A backup row counts for a game only once the game, as the schedule has it now, has tipped or is
# final: before that the regular save may still come (lock_predictions saves only before tip-off).
BACKUP_USABLE = "(t.status = 'final' OR t.tip_utc <= ?)"


def prediction_log(conn, model: str = MODEL, now: datetime | None = None) -> pd.DataFrame:
    """Every saved forecast, with the final score once the game has been played.

    A game's forecast is the regular save (the prediction log) when there is one. Otherwise, once
    the game has tipped (by `now`, the current time by default), it is the automatic update's
    backup save of that day (BACKUP_TABLE), with `backup` True: no regular save can come after
    tip-off. Both were saved before tip-off, and which one counts depends only on which saves
    exist, never on a result. Example: on a day the Mac slept through the evening save, the noon
    backups are graded; on a normal day they are never shown.
    """
    backups = has_backup_table(conn)
    rows = "SELECT p.*, 0 AS backup FROM predictions p WHERE p.model = ?"
    params = [model]
    if backups:
        rows += f""" UNION ALL SELECT b.*, 1 AS backup FROM {BACKUP_TABLE} b JOIN games t ON t.game_id = b.game_id
                     WHERE b.model = ? AND {BACKUP_USABLE} AND NOT EXISTS
                     (SELECT 1 FROM predictions p WHERE p.game_id = b.game_id AND p.model = b.model)"""
        params += [model, utc_stamp(now or utc_now())]
    log = pd.read_sql_query(f"""
        SELECT s.*, g.status, g.home_pts, g.away_pts
        FROM ({rows}) s LEFT JOIN games g ON g.game_id = s.game_id
        ORDER BY s.game_date DESC, s.tip_utc DESC""", conn, params=params)
    log["backup"] = log["backup"].astype(bool)
    final = log["status"] == "final"
    log["home_won"] = (log["home_pts"] > log["away_pts"]).where(final)
    log["hit"] = ((log["home_prob"] >= 0.5) == log["home_won"]).where(final)
    return log


def saved_picks(conn, day: str, model: str, now: datetime | None = None) -> dict[str, dict]:
    """`model`'s graded forecast of each of `day`'s games, by game id: {home_prob, home_margin,
    locked_at_utc, backup}, by prediction_log's rule (the regular save, else once the game has
    tipped the backup). Games are matched by id through the schedule, as autorun.read_day matches
    them: a game moved to `day` after it was saved (postponed, same id) keeps the forecast that
    `nba log` grades. What `nba today` and the dashboard's cards grade a finished game on."""
    picks = {}
    for game_id, prob, margin, at in conn.execute(
            "SELECT p.game_id, p.home_prob, p.home_margin, p.locked_at_utc FROM predictions p JOIN games g "
            "ON g.game_id = p.game_id WHERE g.game_date = ? AND p.model = ?", (day, model)):
        picks[game_id] = {"home_prob": prob, "home_margin": margin, "locked_at_utc": at, "backup": False}
    if has_backup_table(conn):
        for game_id, prob, margin, at in conn.execute(
                f"SELECT b.game_id, b.home_prob, b.home_margin, b.locked_at_utc FROM {BACKUP_TABLE} b JOIN games t "
                f"ON t.game_id = b.game_id WHERE t.game_date = ? AND b.model = ? AND {BACKUP_USABLE}",
                (day, model, utc_stamp(now or utc_now()))):
            picks.setdefault(game_id, {"home_prob": prob, "home_margin": margin, "locked_at_utc": at, "backup": True})
    return picks


def log_summary(log: pd.DataFrame) -> dict:
    done = log[log["status"] == "final"]
    out = {"locked": int(len(log)), "graded": int(len(done)), "hits": int(done["hit"].sum()) if len(done) else 0}
    out["misses"] = out["graded"] - out["hits"]
    if len(done):
        out.update({k: v for k, v in score(done["home_prob"], done["home_won"].astype(int)).items() if k != "games"})
        out["spread_mae"] = spread_mae(done["home_margin"], done["home_pts"] - done["away_pts"])
        out["calibration_gap"] = calibration_gap(calibration(done["home_prob"], done["home_won"].astype(int)))
    return out


def same_run(locked_a: pd.Series, locked_b: pd.Series, runs=()) -> pd.Series:
    """Whether each pair of lock times (UTC) is from the same run: within SAME_RUN_MINUTES of
    each other, or both inside one of `runs`, the (start, end) times of the automatic runs
    (autorun.run_intervals). With no runs, the 15 minutes alone, as before runs were known."""
    same = (locked_b - locked_a).abs() <= pd.Timedelta(minutes=SAME_RUN_MINUTES)
    for start, end in runs:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        same |= locked_a.between(start, end) & locked_b.between(start, end)
    return same


def head_to_head(conn, model_a: str, model_b: str, runs=(), now: datetime | None = None) -> dict:
    """Two models on the games BOTH locked before tip-off, in the same run, that are now final.

    model_a is the main model and model_b the one compared with it (the challenger). A game
    only one of them locked is left out, and so is a game the two locked in different runs
    (maybe from different data): the two are scored on the same games, from the same
    information. Two lock times are the same run when they're within SAME_RUN_MINUTES of each
    other or both inside one of `runs`, the automatic runs' (start, end) times (same_run); the
    callers read those from the job's runs.jsonl. Returns

        games            shared games that are graded (final); pending: shared, not final yet
        apart            games both locked, but in different runs (left out): more than
                         SAME_RUN_MINUTES apart and not inside one automatic run
        gone             shared games no longer on the schedule (cancelled or renumbered)
        only_a, only_b   games locked by only one of the two (finished or not)
        a, b             each model's accuracy, brier, log_loss and spread_mae on the shared
                         graded games (None with no such games)
        brier_diff       b's Brier minus a's, game by game, averaged: below 0, b did better
        brier_diff_se    its standard error: the standard deviation of the per-game
                         differences / sqrt(games) (None under 2 games)
        decision         the first SWITCH_MIN_SHARED_GAMES shared graded games by date, the
                         ones the switch rule is decided on (None until there are that many):
                         games, through (the last one's date), brier_a, brier_b, brier_diff
                         and brier_diff_se on them
        rule             progress toward the agreed switch rule (switch_rule)
        backup           the same comparison on the backup saves, for games the regular saves
                         don't pair that have tipped by `now` (backup_head_to_head; None when
                         there are none): shown apart, and never part of the numbers above or of
                         the rule

    Only the regular saves (the prediction log) count above: the agreed rule was set on them.

    Example: on 2 games, a says 0.6 and 0.7 for the home team, b says 0.8 and 0.4, and the
    home team wins both. a's Brier is (0.16 + 0.09) / 2 = 0.125, b's (0.04 + 0.36) / 2 =
    0.2, so brier_diff = 0.075, from per-game differences -0.12 and 0.27.
    """
    def only(first: str, second: str) -> int:
        return conn.execute("""SELECT COUNT(*) FROM predictions p WHERE p.model = ? AND NOT EXISTS
                               (SELECT 1 FROM predictions q WHERE q.model = ? AND q.game_id = p.game_id)""",
                            (first, second)).fetchone()[0]

    same, apart, gone, done = _same_run_pairs(_pairs(conn, LOG_TABLE, model_a, model_b), runs)
    every = _compared(done)
    out = {"model_a": model_a, "model_b": model_b, "games": every["games"],
           "pending": int(len(same) - len(done) - gone), "apart": int(apart.sum()), "gone": gone,
           "only_a": int(only(model_a, model_b)), "only_b": int(only(model_b, model_a)),
           "a": every["a"], "b": every["b"], "brier_diff": every["brier_diff"],
           "brier_diff_se": every["brier_diff_se"], "decision": None}
    if len(done) >= SWITCH_MIN_SHARED_GAMES:
        first = done.head(SWITCH_MIN_SHARED_GAMES)
        decided = _compared(first)
        out["decision"] = {"games": decided["games"], "through": first["game_date"].iloc[-1],
                           "brier_a": decided["a"]["brier"], "brier_b": decided["b"]["brier"],
                           "brier_diff": decided["brier_diff"], "brier_diff_se": decided["brier_diff_se"]}
    out["rule"] = switch_rule(out)
    out["backup"] = backup_head_to_head(conn, model_a, model_b, set(same["game_id"]), runs, now)
    return out


def backup_head_to_head(conn, model_a: str, model_b: str, paired=(), runs=(),
                        now: datetime | None = None) -> dict | None:
    """The two models on their backup saves (BACKUP_TABLE), for the games the regular saves don't
    pair: one of the models has no regular save of the game, or the two were saved in different
    runs. `paired` holds the games head_to_head compares on the regular saves, which are left out
    here, and so is a game that hasn't tipped by `now` (its regular saves may still come) or is no
    longer on the schedule. A regular save is never paired with a backup: the two come from
    different downloads and injury reports. Two backups pair only when saved in the same run
    (same_run). None when no game has two backups to compare; otherwise games, pending (tipped,
    not final yet), apart, gone (always 0 here), a, b, brier_diff and brier_diff_se, as
    head_to_head has them. Never counted toward the switch rule."""
    if not has_backup_table(conn):
        return None
    pairs = _pairs(conn, BACKUP_TABLE, model_a, model_b)
    tipped = pairs["stored"].notna() & ((pairs["status"] == "final")
                                        | (pairs["tip_utc"].fillna("~") <= utc_stamp(now or utc_now())))
    pairs = pairs[tipped & ~pairs["game_id"].isin(set(paired))]
    if pairs.empty:
        return None
    same, apart, gone, done = _same_run_pairs(pairs, runs)
    scores = _compared(done)
    return {"games": scores["games"], "pending": int(len(same) - len(done) - gone), "apart": int(apart.sum()),
            "gone": gone, "a": scores["a"], "b": scores["b"], "brier_diff": scores["brier_diff"],
            "brier_diff_se": scores["brier_diff_se"]}


def _pairs(conn, table: str, model_a: str, model_b: str) -> pd.DataFrame:
    """The games both models have a forecast of in `table` (LOG_TABLE or BACKUP_TABLE): both
    forecasts and save times, and the game as the schedule has it now (stored is null for a game
    no longer on it)."""
    return pd.read_sql_query(f"""
        SELECT a.game_id, a.locked_at_utc AS locked_a, b.locked_at_utc AS locked_b,
               a.home_prob AS prob_a, a.home_margin AS margin_a, b.home_prob AS prob_b, b.home_margin AS margin_b,
               g.game_id AS stored, g.status, g.game_date, g.tip_utc, g.home_pts, g.away_pts
        FROM {table} a JOIN {table} b ON b.game_id = a.game_id AND b.model = ?
        LEFT JOIN games g ON g.game_id = a.game_id
        WHERE a.model = ?""", conn, params=(model_b, model_a))


def _same_run_pairs(pairs: pd.DataFrame, runs=()) -> tuple[pd.DataFrame, pd.Series, int, pd.DataFrame]:
    """Split _pairs' games: (the pairs saved in the same run, which pairs weren't (a mask over
    `pairs`), how many same-run games are no longer scheduled, and the same-run games that are
    graded, by date and tip-off)."""
    stamp = lambda column: pd.to_datetime(pairs[column], utc=True, format="ISO8601")
    apart = ~same_run(stamp("locked_a"), stamp("locked_b"), runs)
    same = pairs[~apart]
    gone = int(same["stored"].isna().sum())
    done = same[(same["status"] == "final") & same["home_pts"].notna() & same["away_pts"].notna()]
    return same, apart, gone, done.sort_values(["game_date", "tip_utc", "game_id"])


def _compared(done: pd.DataFrame) -> dict:
    """Both models' scores on these graded games (prob_a/margin_a and prob_b/margin_b), and b's
    Brier minus a's, game by game, averaged, with its standard error."""
    n = len(done)
    home_won = (done["home_pts"] > done["away_pts"]).astype(int)
    actual = done["home_pts"] - done["away_pts"]

    def side(prob: str, margin: str) -> dict:
        if not n:
            return {"accuracy": None, "brier": None, "log_loss": None, "spread_mae": None}
        s = score(done[prob], home_won)
        return {"accuracy": s["accuracy"], "brier": s["brier"], "log_loss": s["log_loss"],
                "spread_mae": spread_mae(done[margin], actual)}

    diff = (done["prob_b"] - home_won) ** 2 - (done["prob_a"] - home_won) ** 2
    return {"games": n, "a": side("prob_a", "margin_a"), "b": side("prob_b", "margin_b"),
            "brier_diff": float(diff.mean()) if n else None,
            "brier_diff_se": float(diff.std(ddof=1) / math.sqrt(n)) if n >= 2 else None}


def switch_rule(h2h: dict) -> dict:
    """Where head_to_head stands against the agreed switch rule (SWITCH_MIN_SHARED_GAMES).

    The rule is for margin2 (model_b) replacing margin (model_a), and it is decided once: on
    the first 500 shared graded games by date (h2h["decision"]), margin2 has the lower Brier
    or it doesn't. Games after those 500 by date don't change the verdict: "otherwise margin2
    stays the challenger, and the comparison is looked at again at the end of the season". The
    verdict adds them ("all N shared games: ...") for that end-of-season look. Nothing here
    changes main_model.

    The decision is not stored anywhere: head_to_head recomputes it from the prediction log
    on every call (each `nba log`, each dashboard refresh). So a verdict already shown can
    still change in two ways, both of which change which games are the first 500:
      - a counted game is removed from the schedule (cancelled, or renumbered by the
        league): it no longer counts, and the next shared graded game by date joins the 500
        (with no such game, the verdict goes back to "not yet: 499 of 500");
      - a shared game dated before the 500th is graded late (say, a postponed game that
        stayed on the schedule at its old date and gets its final score weeks later): it
        joins the 500 by its date, and the last of the 500 drops out.
    (A stored final score corrected later would change the numbers too.) A game that comes
    after the 500th by date and tip-off never changes the verdict, whenever it is graded.

        not yet: 212 of 500 shared games (margin2 ahead by 0.0040 ± 0.0030)
        rule met on the first 500 shared games (through 2027-02-11): margin2 ahead by 0.0040 ± 0.0030;
            consider setting main_model: margin2
        rule not met on the first 500 shared games (through 2027-02-11): margin2 behind by 0.0021 ± 0.0019;
            all 530 shared games: margin2 ahead by 0.0012 ± 0.0018; margin2 stays the challenger until
            the end-of-season review
    """
    a, b, n = h2h["model_a"], h2h["model_b"], h2h["games"]
    out = {"min_games": SWITCH_MIN_SHARED_GAMES, "games": n, "incumbent": a, "challenger": b,
           "applies": (a, b) == ("margin", CHALLENGER), "decided": False, "challenger_lower": None, "met": False}
    if not out["applies"]:
        out["verdict"] = f"does not apply: it is for {CHALLENGER} replacing margin, and main_model is {a}"
        return out
    decision = h2h.get("decision")
    if decision is None:
        gap = _gap(a, b, h2h["brier_diff"], h2h["brier_diff_se"])
        out["challenger_lower"] = None if h2h["brier_diff"] is None else bool(h2h["brier_diff"] < 0)
        out["verdict"] = f"not yet: {n} of {SWITCH_MIN_SHARED_GAMES} shared games" + (f" ({gap})" if gap else "")
        return out
    lower = bool(decision["brier_diff"] < 0)
    out.update(decided=True, challenger_lower=lower, met=lower)
    verdict = (f"rule {'met' if lower else 'not met'} on the first {decision['games']} shared games (through "
               f"{decision['through']}): {_gap(a, b, decision['brier_diff'], decision['brier_diff_se'])}")
    if n > decision["games"]:
        verdict += f"; all {n} shared games: {_gap(a, b, h2h['brier_diff'], h2h['brier_diff_se'])}"
    out["verdict"] = verdict + (f"; consider setting main_model: {b}" if lower else
                                f"; {b} stays the challenger until the end-of-season review")
    return out


def _gap(a: str, b: str, diff: float | None, se: float | None) -> str:
    """'margin2 ahead by 0.0040 ± 0.0030' (b's Brier minus a's below 0: b ahead); '' with no games."""
    if diff is None:
        return ""
    if diff == 0:
        return f"{b} level with {a}"
    spread = f" ± {se:.4f}" if se is not None else ""
    return f"{b} {'ahead' if diff < 0 else 'behind'} by {abs(diff):.4f}{spread}"


def head_to_head_line(h2h: dict) -> str:
    """'margin vs margin2 on 212 games both locked and graded: Brier 0.2140 vs 0.2100 (difference -0.0040 ± 0.0030)'."""
    a, b, n = h2h["model_a"], h2h["model_b"], h2h["games"]
    fmt = lambda x: "—" if x is None else f"{x:.4f}"
    diff = "—" if h2h["brier_diff"] is None else f"{h2h['brier_diff']:+.4f}"
    if h2h["brier_diff_se"] is not None:
        diff += f" ± {h2h['brier_diff_se']:.4f}"
    return (f"{a} vs {b} on {n} games both locked and graded: Brier {fmt(h2h['a']['brier'])} vs "
            f"{fmt(h2h['b']['brier'])} (difference {diff})")


def head_to_head_extras(h2h: dict) -> str:
    """'; 4 more pending; 1 locked in different runs (left out); 2 no longer scheduled', the
    shared games not in head_to_head_line's numbers ('' when there are none)."""
    parts = [f"{h2h['pending']} more pending" if h2h["pending"] else "",
             f"{h2h['apart']} locked in different runs (left out)" if h2h["apart"] else "",
             f"{h2h['gone']} no longer scheduled" if h2h["gone"] else ""]
    return "".join(f"; {p}" for p in parts if p)


def backup_line(h2h: dict) -> str:
    """'Backup saves (not counted toward the switch rule): margin vs margin2 on 5 graded games: Brier
    0.2300 vs 0.2250 (difference -0.0050 ± 0.0100); 2 more pending', from head_to_head's `backup`
    block ('' when it has none)."""
    b = h2h.get("backup")
    if not b:
        return ""
    fmt = lambda x: "—" if x is None else f"{x:.4f}"
    diff = "—" if b["brier_diff"] is None else f"{b['brier_diff']:+.4f}"
    if b["brier_diff_se"] is not None:
        diff += f" ± {b['brier_diff_se']:.4f}"
    return (f"Backup saves (not counted toward the switch rule): {h2h['model_a']} vs {h2h['model_b']} on "
            f"{b['games']} graded game{'s' if b['games'] != 1 else ''}: Brier {fmt(b['a']['brier'])} vs "
            f"{fmt(b['b']['brier'])} (difference {diff})" + head_to_head_extras(b))


def missing_in_points(listed, points_per_value: float) -> list[tuple[str, float]]:
    """'LeBron James (0.022), Joel Embiid (0.018)' -> [('LeBron James', 1.7), ('Joel Embiid', 1.4)]."""
    if not isinstance(listed, str) or not listed:
        return []
    return [(name.strip(), float(value) * points_per_value) for name, value in re.findall(r"([^,(]+?) \(([0-9.]+)\)", listed)]


def season_odds(conn, cfg: Config, features: pd.DataFrame | None = None, sims: int | None = None):
    """Simulate the rest of the current season and the playoffs. Returns (SimResult, Snapshot).

    Always the margin model, whatever main_model says: margin2 has no margin_sigma to simulate with.
    """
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
    Always the margin model, as season_odds.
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
