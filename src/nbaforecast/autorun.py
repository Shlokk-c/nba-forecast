"""The automatic update: saves each day's forecasts before tip-off with nobody at the Mac.

launchd starts a check every 15 minutes (autorun_entry.py, then tick() here). A check reads the
database and data/auto/runs.jsonl, asks decide() what to do, and almost always waits. It only
touches the network when a run is due. For Eastern day D (NBA game dates are Eastern dates):

    lock run   a game dated D is still open: it tips later and elo or the main model has no
               saved forecast for it. Starts once now >= max(first open tip - 60 min, 8:00 AM ET),
               and does what `nba update` does, in a child process: download, data checks,
               the injury report, then the models, saving every game of D that hasn't tipped.
    backup     a game dated D is open, its lock window isn't, and some required model has no backup
               of it yet: the same download and models a lock run does, from 12:00 PM ET
               (auto.backup_hour_et), or 4 hours before the first open tip when that's earlier,
               never before 8:00 AM ET and never within 30 minutes of the window. It saves to a
               table of its own (forecast.BACKUP_TABLE), and a backup is graded only for a game the
               lock runs don't save (the Mac asleep at tip-off). At most 2 a day, apart from the 4
               tries; a backup never ends the day's lock runs and sends no notice. The check that
               ran one decides again at once, for a lock run only (check).
    refresh    no game is open on D: one download from 10:00 AM ET, only if nothing was
               downloaded since midnight ET and D+1 has no stored games (in the offseason:
               once a week). A refresh never saves forecasts.
    wait       anything else.

At most 4 tries a day (lock runs and refreshes together), at least 10 minutes apart (a backup
counts for the 10 minutes, not for the 4). Only 'stale', 'day_over' and a second 'checks_failed',
'suspect_data' or 'crashed' end the day's lock runs. Before any run, the git guard checks that the
code is committed on main.

Every game still to tip when a lock run started and tipped by its end without a forecast from a
model is a gap for that model, whatever the outcome. A run that lost games and saved nothing
(the Mac slept through it, most often) is 'tipped'. Its end record says how long the Mac slept.

Example, Thu Dec 3, 2026, games at 7:30, 8:00 and 10:00 PM ET: the 12:00 PM ET check runs the
backup save, then every check waits. The window opens at 6:30 PM ET (5:30 PM in Chicago), so the
6:15 check stays awake until then (caffeinate, on battery or not) instead of letting the Mac sleep
through the start, and runs one lock run, which saves all three games. The 6:45 check finds
nothing open.

Everything it writes is in data/auto/ (git-ignored): runs.jsonl (the record), last-check (the
heartbeat), run.lock, attempt.json (the child's result), logs/<ET date>.log and launchd.log.
"""

import fcntl
import json
import os
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from nbaforecast import autorun_entry, forecast
from nbaforecast.config import PROJECT_ROOT, AutoSettings, Config, load_config
from nbaforecast.data import store
from nbaforecast.data.fetch import Fetcher, FetchError
from nbaforecast.data.update import SuspectData, run_update

# --- timing ---------------------------------------------------------------------------------
CHECK_EVERY = timedelta(minutes=15)       # launchd starts a check at :00, :15, :30 and :45
EARLY_CHECK = timedelta(minutes=2)        # a check up to 2 minutes before the lead time counts as on time
TRY_GAP = timedelta(minutes=10)           # at least this long between the starts of two tries
LAST_CHANCE_LEAD = timedelta(minutes=35)  # a report must be 30 minutes old at tip-off, plus ~5 minutes of run
LAST_CALL = timedelta(minutes=10)         # a try that starts closer to tip than this comes too late for that game
KEEP_AWAKE_LEAD = timedelta(minutes=17)   # a check stays up for a window that opens this soon
CHILD_DEADLINE = timedelta(minutes=20)    # the child saves nothing once it has run this long
HARD_STOP = timedelta(minutes=30)         # the check stops the child after this long
KILL_GRACE = 30                           # seconds between asking the child to stop (SIGTERM) and SIGKILL
NAP = 30                                  # sleep_until naps this many seconds at a time
DNS_HOST = "stats.nba.com"
DNS_WAIT = 120                            # seconds to wait for the network (Wi-Fi back after a wake)
DNS_EVERY = 15
# caffeinate's own time limit, in seconds: the longest one pass of a check can last (a 17-minute
# wait for the window, the network wait, a 30-minute run and stopping it), plus 2 minutes. A check
# that runs a backup and then a lock run (check) starts a caffeinate of its own for each pass.
AWAKE_CAP = int((KEEP_AWAKE_LEAD + HARD_STOP).total_seconds()) + DNS_WAIT + KILL_GRACE + 120
NO_CHECK_WARNING = timedelta(minutes=20)  # status turns red after this long without a check
OFFSEASON_DAYS = 7                        # no game stored this close to D: the offseason
LOG_DAYS = 60                             # daily logs older than this are deleted
DB_WAIT = 60                              # seconds the child waits for a busy database
CHECK_DB_WAIT = 10                        # seconds the check's own reads wait
BACKUP_LEAD = timedelta(hours=4)          # the backup starts by this long before the first open tip (or at noon)
BACKUP_LAST = timedelta(minutes=30)       # no backup starts this close to the lock window: the lock run is coming
BACKUP_TRIES = 2                          # backup tries per Eastern day, apart from the 4 tries
# --- processes ------------------------------------------------------------------------------
NICE = 15
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS")
CAFFEINATE = "/usr/bin/caffeinate"
GIT = "/usr/bin/git"
XCODE_SELECT = "/usr/bin/xcode-select"
GUARDED = ("src", "config.yaml", "pyproject.toml", "uv.lock")   # what must be committed before a run
BRANCH = "main"
TERMINATED = 143                          # exit code of a process stopped by SIGTERM (128 + 15)
LOCAL_ZONE = None                         # None: this Mac's own time zone (tests set one)
TIP_FORMAT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
RUN_ID_FORMAT = re.compile(r"(\d{8}T\d{6}Z)-\d+")   # '20261217T235453Z-16331': the check's start, then its pid
# --- outcomes -------------------------------------------------------------------------------
SAVED = "saved"
TIPPED = "tipped"                                             # games tipped during the run, and it saved nothing
BACKUP = "backup"                                             # the backup run's kind (lock and refresh are the others)
RUNNING = "running"                                           # a try still going (read_tries says who sees one)
AUTOMATIC = "the automatic update"                            # the run lock's holder while a check runs a try
BACKUP_ENDS = ("stale", "day_over", "checks_failed", "suspect_data")   # no more backups that day
ENDS_THE_DAY = ("stale", "day_over")                          # the day's lock runs are over
ENDS_ON_SECOND = ("checks_failed", "suspect_data", "crashed")  # over the second time any of these happens
FINE = ("saved", "nothing_open", "refreshed")                  # a try that went as it should
# never count toward 'not saved' (a 'tipped' run sends its own 'missed' notice)
NO_NOTICE = FINE + ("stale", "day_over", "not_open_yet", TIPPED)
RETRY_REFRESH = ("download_failed", "db_locked", "timed_out", "interrupted")   # a refresh cut short this way goes again
REASONS = {
    "saved": "saved",
    "nothing_open": "nothing left to save",
    "refreshed": "downloaded",
    "download_failed": "stats.nba.com didn't answer",
    "db_locked": "the database was busy",
    "timed_out": "the run took too long",
    "interrupted": "the run was cut off (the Mac slept, shut down or logged out)",
    "crashed": "the run crashed",
    "checks_failed": "the data checks failed",
    "suspect_data": "the download looked wrong",
    "required_missing": "a required model didn't save",
    "deferred_no_report": "no current injury report yet",
    "stale": "a recent game has no final score",
    "day_over": "the day ended before it could save",
    "not_open_yet": "its window wasn't open yet",
    "tipped": "games tipped before it could save them",
    "busy": "another nba command was running",
    "code_not_committed": "the code isn't committed on main",
    "network_down": "no network",
    "running": "still going",
}


# --- files ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class AutoPaths:
    """data/auto/ and the files in it (next to the database, so tests use temp folders)."""
    folder: Path

    @property
    def runs(self) -> Path:
        return self.folder / autorun_entry.RUNS_FILE

    @property
    def heartbeat(self) -> Path:
        return self.folder / autorun_entry.HEARTBEAT_FILE

    @property
    def lock(self) -> Path:
        return self.folder / "run.lock"

    @property
    def result(self) -> Path:
        return self.folder / "attempt.json"

    @property
    def logs(self) -> Path:
        return self.folder / "logs"

    @property
    def launchd_log(self) -> Path:
        return self.folder / autorun_entry.LAUNCHD_LOG

    def day_log(self, day: date) -> Path:
        return self.logs / f"{day.isoformat()}.log"


def paths(cfg: Config) -> AutoPaths:
    return AutoPaths(cfg.database.parent / "auto")


def stamp(moment: datetime) -> str:
    return forecast.utc_stamp(moment)


def parse_stamp(text) -> datetime | None:
    """A 'YYYY-MM-DDTHH:MM:SSZ' time (tips, report times, records) as a UTC datetime, or None
    for anything else ('None', 'nan', a missing value)."""
    if not isinstance(text, str) or not TIP_FORMAT.fullmatch(text):
        return None
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def parse_download_time(text) -> datetime | None:
    """fetch_log's time ('2026-12-03T05:13:59+00:00') as a UTC datetime, or None."""
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def write_json(path: Path, data: dict) -> None:
    """Write a JSON file atomically: a reader sees the old file or the new one, never half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=1))
    os.replace(temporary, path)


def log_line(p: AutoPaths, day: date, text: str) -> None:
    """Add one line to the day's log, next to the runs' own output."""
    p.logs.mkdir(parents=True, exist_ok=True)
    with open(p.day_log(day), "a") as log:
        log.write(text + "\n")


def open_db(database: Path, timeout: float = CHECK_DB_WAIT) -> sqlite3.Connection:
    """The check's connection: read-write so SQLite can roll back a write left half-done by a
    killed process (a 'hot journal', which a read-only open can't read), but it never creates
    the file and runs no schema script. store.connect is for runs that write."""
    return sqlite3.connect(database.as_uri() + "?mode=rw", uri=True, timeout=timeout)


# --- the run lock ---------------------------------------------------------------------------

class Busy(Exception):
    """The run lock is held: the automatic update or another nba command is running."""

    def __init__(self, holder: dict):
        self.holder = holder
        super().__init__(describe_holder(holder))


@contextmanager
def run_lock(path: Path, holder: str, *, wait: bool, on_wait=None):
    """One run at a time: the automatic update, `nba update`, `nba today` and `nba auto
    install` all take data/auto/run.lock. With wait=False a held lock raises Busy at once;
    with wait=True, on_wait(holder) is called once and the lock is waited for (Ctrl+C stops
    waiting). The operating system drops the lock when its process ends, however it ends, so
    it can never be left behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if not try_lock(fd):
            current = read_holder(fd)
            if not wait:
                raise Busy(current)
            if on_wait is not None:
                on_wait(current)
            fcntl.flock(fd, fcntl.LOCK_EX)
        write_holder(fd, holder)
        yield
    finally:
        os.close(fd)   # closing the file releases the lock


def try_lock(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def read_holder(fd: int) -> dict:
    """Who holds the lock: {'holder', 'pid', 'since'}, as its holder wrote it (or {})."""
    try:
        text = os.pread(fd, 4096, 0).decode()
        holder = json.loads(text) if text.strip() else {}
    except (OSError, ValueError):
        return {}
    return holder if isinstance(holder, dict) else {}


def write_holder(fd: int, holder: str) -> None:
    data = {"holder": holder, "pid": os.getpid(), "since": stamp(forecast.utc_now())}
    os.ftruncate(fd, 0)
    os.pwrite(fd, json.dumps(data).encode(), 0)


def lock_holder(path: Path) -> dict | None:
    """Who holds the run lock right now, or None when nobody does. Only looks: a shared lock
    taken and dropped at once, on a file opened read-only."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return None
        except BlockingIOError:
            return read_holder(fd) or {"holder": "another nba command"}
    finally:
        os.close(fd)


def describe_holder(holder: dict) -> str:
    """'nba update (pid 4321, since 5:30 PM CST)'."""
    name = holder.get("holder", "another nba command")
    since = parse_stamp(holder.get("since"))
    extras = [f"pid {holder['pid']}"] if holder.get("pid") else []
    extras += [f"since {local(since)}"] if since else []
    return f"{name} ({', '.join(extras)})" if extras else name


# --- the rule -------------------------------------------------------------------------------

def required_models(cfg: Config) -> tuple[str, ...]:
    """The models every game needs a saved forecast from: elo and the main model. The
    challenger never keeps a day open (a later save of it couldn't be compared anyway)."""
    return ("elo",) if cfg.main_model == "elo" else ("elo", cfg.main_model)


@dataclass(frozen=True)
class Game:
    game_id: str
    tip: datetime | None                       # None when the stored tip time can't be read
    status: str                                # 'scheduled' or 'final'
    models: frozenset[str] = frozenset()       # models with a saved forecast for it
    backups: frozenset[str] = frozenset()      # models with a backup save of it (forecast.BACKUP_TABLE)


@dataclass(frozen=True)
class DayState:
    """What a check reads from the database about Eastern day D."""
    day: date
    games: tuple[Game, ...] = ()
    required: tuple[str, ...] = ("elo", "margin")
    newest_download: datetime | None = None    # newest real download (fetch_log, from_cache = 0)
    games_tomorrow: int = 0                    # stored games dated D+1
    games_nearby: int = 0                      # stored games within OFFSEASON_DAYS of D, either side


def read_day(conn, cfg: Config, day: date) -> DayState:
    """D's games, their saved forecasts and their backups, matched by game id: a forecast is saved
    once per game and model, so a game moved to D after it was saved (postponed, same id) counts as
    saved. A database without the backup table yet (no write has opened it since) has no backups."""
    saved, backups = {}, {}
    for game_id, model in conn.execute("SELECT p.game_id, p.model FROM predictions p JOIN games g "
                                       "ON g.game_id = p.game_id WHERE g.game_date = ?", (day.isoformat(),)):
        saved.setdefault(game_id, set()).add(model)
    if forecast.has_backup_table(conn):
        for game_id, model in conn.execute(f"SELECT b.game_id, b.model FROM {forecast.BACKUP_TABLE} b JOIN games g "
                                           "ON g.game_id = b.game_id WHERE g.game_date = ?", (day.isoformat(),)):
            backups.setdefault(game_id, set()).add(model)
    rows = conn.execute("SELECT game_id, tip_utc, status FROM games WHERE game_date = ? ORDER BY tip_utc, game_id",
                        (day.isoformat(),)).fetchall()
    games = tuple(Game(gid, parse_stamp(tip), status, frozenset(saved.get(gid, ())), frozenset(backups.get(gid, ())))
                  for gid, tip, status in rows)
    newest = conn.execute("SELECT MAX(fetched_at_utc) FROM fetch_log WHERE from_cache = 0").fetchone()[0]
    count = "SELECT COUNT(*) FROM games WHERE game_date BETWEEN ? AND ?"
    tomorrow = (day + timedelta(days=1)).isoformat()
    near = [(day + timedelta(days=d)).isoformat() for d in (-OFFSEASON_DAYS, OFFSEASON_DAYS)]
    return DayState(day, games, required_models(cfg), parse_download_time(newest),
                    conn.execute(count, (tomorrow, tomorrow)).fetchone()[0], conn.execute(count, near).fetchone()[0])


def open_games(state: DayState, now: datetime) -> list[Game]:
    """D's games still to save: scheduled, a readable tip later than now, and no forecast yet
    from at least one required model. A game being played (a past tip) isn't open, and neither
    is one at a 12:00 AM ET placeholder time: it counts as tipped."""
    return [g for g in state.games if g.status == "scheduled" and g.tip is not None and g.tip > now
            and not set(state.required) <= g.models]


@dataclass(frozen=True)
class Try:
    """One lock run, refresh or backup on D, from its start record and the end record with its run id."""
    run_id: str
    kind: str                       # 'lock', 'refresh' or 'backup'
    started: datetime
    outcome: str                    # 'interrupted' when it has no end record: it was cut off
                                    # ('running' while its check still holds the run lock: read_tries)
    detail: str = ""
    end: dict = field(default_factory=dict)


def read_tries(records: list[dict], day: date, holder: dict | None = None) -> list[Try]:
    """Day D's tries, oldest first. Skips (busy, no network, code not committed) aren't tries.
    A start record with no end record is a run that was cut off ('interrupted'), except the one
    still going: with `holder` (lock_holder), the newest start record with no end, when the
    automatic update holds the run lock and took it before that record was written, is 'running'.
    Only the status and a dry run of the present pass a holder. launchd starts no check while one
    is running; a check run by hand (nba auto run) still decides without it, and then finds the
    lock busy and records a skip, as before."""
    ends = {r.get("run_id"): r for r in records if r.get("event") == "end"}
    since = parse_stamp(holder.get("since")) if holder and holder.get("holder") == AUTOMATIC else None
    going = None
    if since is not None:
        starts = [r for r in records if r.get("event") == "start" and parse_stamp(r.get("at")) is not None]
        newest = starts[-1] if starts else None
        if newest is not None and newest.get("run_id") not in ends and parse_stamp(newest.get("at")) >= since:
            going = newest.get("run_id")
    tries = []
    for record in records:
        started = parse_stamp(record.get("at"))
        if record.get("event") != "start" or record.get("day") != day.isoformat() or started is None:
            continue
        end = ends.get(record.get("run_id"), {})
        outcome = RUNNING if not end and going is not None and record.get("run_id") == going else "interrupted"
        tries.append(Try(str(record.get("run_id")), record.get("kind", "lock"), started,
                         end.get("outcome", outcome), end.get("detail", ""), end))
    return tries


def running_try(tries: list[Try]) -> Try | None:
    """The try still going (read_tries with the run lock's holder), or None."""
    return next((t for t in tries if t.outcome == RUNNING), None)


def lock_tries(tries: list[Try]) -> list[Try]:
    """D's lock runs and refreshes: the tries the 4 a day count, and the only ones that can end the day."""
    return [t for t in tries if t.kind != BACKUP]


def backup_tries(tries: list[Try]) -> list[Try]:
    """D's backup runs (at most BACKUP_TRIES)."""
    return [t for t in tries if t.kind == BACKUP]


def run_intervals(records: list[dict]) -> list[tuple[datetime, datetime]]:
    """Each automatic lock or backup run's (start, end) times, from its start and end records (a
    run without both, cut off or still going, is left out). forecast.head_to_head counts two
    forecasts saved inside one of them as the same run, however long the Mac slept in it."""
    ends = {r.get("run_id"): parse_stamp(r.get("at")) for r in records if r.get("event") == "end"}
    runs = []
    for record in records:
        start, end = parse_stamp(record.get("at")), ends.get(record.get("run_id"))
        if record.get("event") == "start" and record.get("kind", "lock") in ("lock", BACKUP) and start and end \
                and end >= start:
            runs.append((start, end))
    return runs


def at_hour_et(day: date, hour: int) -> datetime:
    """`hour`:00 Eastern time on `day`, as a UTC time (daylight saving time included)."""
    return datetime(day.year, day.month, day.day, hour, tzinfo=forecast.EASTERN).astimezone(timezone.utc)


def window_opens_at(day: date, first_tip: datetime, settings: AutoSettings) -> datetime:
    """When D's lock runs may start: lead_minutes before the first open tip, never before
    earliest_hour_et. A 7:30 PM ET first tip opens at 6:30 PM ET; an 8:30 AM one at 8:00 AM."""
    return max(first_tip - timedelta(minutes=settings.lead_minutes), at_hour_et(day, settings.earliest_hour_et))


def in_window(now: datetime, day: date, first_tip: datetime, settings: AutoSettings) -> bool:
    """Whether a lock run may start at `now`. A check up to 2 minutes before the lead time
    counts as on time (EARLY_CHECK); the 8:00 AM ET floor is exact. decide(), `nba auto
    attempt` and `nba update` (while the job is on) all use this one rule."""
    lead_opens = first_tip - timedelta(minutes=settings.lead_minutes)
    return now + EARLY_CHECK >= lead_opens and now >= at_hour_et(day, settings.earliest_hour_et)


def backup_opens_at(day: date, first_tip: datetime, settings: AutoSettings) -> datetime:
    """When D's backup save may start: backup_hour_et, or BACKUP_LEAD (4 hours) before the first
    open tip when that's earlier, never before earliest_hour_et. A 7:00 PM ET first tip: 12:00 PM
    ET; a 2:30 PM one: 10:30 AM; Christmas's noon tip: 8:00 AM (its window opens at 11:00 AM)."""
    return max(min(at_hour_et(day, settings.backup_hour_et), first_tip - BACKUP_LEAD),
               at_hour_et(day, settings.earliest_hour_et))


def backup_games(state: DayState, now: datetime) -> list[Game]:
    """D's open games (open_games) that some required model has no backup of yet."""
    return [g for g in open_games(state, now) if not set(state.required) <= g.backups]


def backup_due(now: datetime, state: DayState, tries: list[Try], settings: AutoSettings, first_tip: datetime,
               opens: datetime) -> tuple[bool, str]:
    """Whether a backup save is due at `now`, before D's lock window opens at `opens`, and if not,
    a few words on why for the wait's reason ('' when there's nothing worth saying). It is due
    from backup_opens_at (a check up to 2 minutes early counts; the 8:00 AM ET floor is exact)
    while some open game has no backup from a required model, more than BACKUP_LAST before the
    window, at least 10 minutes after any try started, BACKUP_TRIES times a day at most, and
    never after a backup ended in a way another try can't mend (BACKUP_ENDS)."""
    if not settings.backup:
        return False, ""
    if not backup_games(state, now):
        return False, "backup saved"
    backups = backup_tries(tries)
    stopped = next((t.outcome for t in backups if t.outcome in BACKUP_ENDS), "")
    if stopped:
        return False, f"no backup today ({REASONS[stopped]})"
    if len(backups) >= BACKUP_TRIES:
        return False, f"no backup today (its {BACKUP_TRIES} tries are used)"
    starts = backup_opens_at(state.day, first_tip, settings)
    if opens - now <= BACKUP_LAST or opens - starts <= BACKUP_LAST:   # too close to the window, now or at its start
        return False, ""
    floor = at_hour_et(state.day, settings.earliest_hour_et)
    if now + EARLY_CHECK < starts or now < floor:
        first = quarter_check(max(starts - EARLY_CHECK, floor))
        return False, f"backup from {both(starts)}" if opens - first > BACKUP_LAST else ""
    if tries and now - tries[-1].started < TRY_GAP:
        retry = tries[-1].started + TRY_GAP
        return False, f"backup from {both(retry)}" if opens - quarter_check(retry) > BACKUP_LAST else ""
    return True, ""


@dataclass(frozen=True)
class Decision:
    action: str                          # 'lock', 'backup', 'refresh' or 'wait'
    reason: str                          # one line, for the dry run and the log
    first_tip: datetime | None = None    # the earliest open game's tip
    opens_at: datetime | None = None     # set only while waiting for the window to open
    last_chance: bool = False            # a lock run that saves even without a current injury report
    open_games: int = 0


def decide(now: datetime, state: DayState, tries: list[Try], settings: AutoSettings) -> Decision:
    """What a check does at `now`. Pure: everything it needs is passed in. In order: a day
    whose lock runs have ended waits; so does one that used all its tries; before the window, a
    backup save runs when backup_due says so, and otherwise the check waits; a lock run waits
    for 10 minutes after the last try started; otherwise it runs. Backups (`tries` of kind
    'backup') count only for the 10 minutes. A try still going (only the status and a dry run of
    the present see one: read_tries) means wait: the check running it holds the run lock."""
    games = open_games(state, now)
    going = running_try(tries)
    if going is not None:
        plan = f"{len(games)} open; first tip {et(min(g.tip for g in games))}; " if games else ""
        return Decision("wait", f"{plan}a {going.kind} run has been going since {et(going.started)}",
                        min((g.tip for g in games), default=None), open_games=len(games))
    if not games:
        return decide_refresh(now, state, tries, settings)
    first_tip = min(g.tip for g in games)
    plan = f"{len(games)} open; first tip {et(first_tip)}"
    locks = lock_tries(tries)
    ended = day_ended(locks)
    if ended:
        return Decision("wait", f"{plan}; no more automatic tries today ({REASONS[ended]})", first_tip,
                        open_games=len(games))
    if len(locks) >= settings.tries_per_day:
        return Decision("wait", f"{plan}; all {settings.tries_per_day} tries used today", first_tip,
                        open_games=len(games))
    if not in_window(now, state.day, first_tip, settings):
        opens = window_opens_at(state.day, first_tip, settings)
        due, note = backup_due(now, state, tries, settings, first_tip, opens)
        if due:
            return Decision(BACKUP, f"{plan}; backup save {len(backup_tries(tries)) + 1} of {BACKUP_TRIES}; lock runs "
                                    f"from {both(opens)}", first_tip, open_games=len(games))
        return Decision("wait", f"{plan}; runs from {both(opens)}" + (f"; {note}" if note else ""), first_tip, opens,
                        open_games=len(games))
    if tries and now - tries[-1].started < TRY_GAP:
        return Decision("wait", f"{plan}; the last try started at {et(tries[-1].started)}, the next can start "
                                f"from {et(tries[-1].started + TRY_GAP)}", first_tip, open_games=len(games))
    number = len(locks) + 1
    last = number >= settings.tries_per_day or now + CHECK_EVERY > first_tip - LAST_CHANCE_LEAD
    reason = f"{plan}; lock run {number} of {settings.tries_per_day}" + (" (last chance)" if last else "")
    return Decision("lock", reason, first_tip, last_chance=last, open_games=len(games))


def decide_refresh(now: datetime, state: DayState, tries: list[Try], settings: AutoSettings) -> Decision:
    """With no open game on D: refresh when why_no_refresh finds nothing in the way, within
    the same 4 tries and 10-minute gap. A refresh never saves forecasts and never ends the day."""
    plan = "no games today" if not state.games else "no game left to save today"
    if len(lock_tries(tries)) >= settings.tries_per_day:
        return Decision("wait", f"{plan}; all {settings.tries_per_day} tries used today")
    if tries and now - tries[-1].started < TRY_GAP:
        return Decision("wait", f"{plan}; the last try started at {et(tries[-1].started)}")
    why_not = why_no_refresh(now, state, settings, retrying=refresh_cut_short(tries))
    if why_not:
        return Decision("wait", f"{plan}; {why_not}")
    return Decision("refresh", f"{plan}; one download for the next game days (refresh {len(lock_tries(tries)) + 1} "
                               f"of {settings.tries_per_day})")


def refresh_cut_short(tries: list[Try]) -> bool:
    """Whether D's last try (backups aside) was a refresh cut short: no answer, a busy database, a
    time limit or sleep. Such a refresh goes again, even when it got part of the data first."""
    locks = lock_tries(tries)
    return bool(locks) and locks[-1].kind == "refresh" and locks[-1].outcome in RETRY_REFRESH


def why_no_refresh(now: datetime, state: DayState, settings: AutoSettings, retrying: bool = False) -> str:
    """'' when an off-day refresh is due, otherwise what stops it: before 10:00 AM ET; D+1
    already has stored games (its own lock run downloads, and a refresh tonight would make
    tomorrow's data look fresh overnight); something was downloaded since midnight ET. In the
    offseason (no game stored within 7 days of D) only a download 7 or more days old matters.
    A refresh that goes again (`retrying`) ignores the downloads: they may be its own, from
    before it was cut short (each request is logged as it's made)."""
    starts = at_hour_et(state.day, settings.refresh_hour_et)
    newest = None if retrying else state.newest_download
    if now < starts:
        return f"a download would wait until {both(starts)}"
    if not state.games_nearby:
        if newest is not None and now - newest < timedelta(days=OFFSEASON_DAYS):
            return f"offseason, and the last download ({short_date(newest)}) is under {OFFSEASON_DAYS} days old"
        return ""
    if state.games_tomorrow:
        return f"tomorrow has {state.games_tomorrow} game(s) stored, and its own run downloads"
    if newest is not None and newest >= at_hour_et(state.day, 0):
        return f"already downloaded today ({et(newest)})"
    return ""


def day_ended(tries: list[Try]) -> str:
    """The outcome that ended D's lock runs, or '' while they go on: a 'stale' or 'day_over'
    try, or the second 'checks_failed', 'suspect_data' or 'crashed' (any mix of the three).
    Backups never end them."""
    failures = 0
    for t in lock_tries(tries):
        if t.outcome in ENDS_THE_DAY:
            return t.outcome
        if t.outcome in ENDS_ON_SECOND:
            failures += 1
            if failures == 2:
                return t.outcome
    return ""


def report_is_current(conn, day: date, now: datetime, max_age_minutes: int) -> bool:
    """Whether the database holds an injury report fit to save with, judged by what it holds:
    published within the last `max_age_minutes` (and on D, Eastern), with at least one row for
    a game dated D. A report that parsed to no rows doesn't count."""
    since = max(now - timedelta(minutes=max_age_minutes), at_hour_et(day, 0))
    row = conn.execute("SELECT 1 FROM injury_reports WHERE game_date = ? AND published_utc >= ? LIMIT 1",
                       (day.isoformat(), stamp(since))).fetchone()
    return row is not None


def newest_report(conn, day: date) -> str | None:
    """When the newest stored report with rows for D was published (a UTC stamp), or None."""
    return conn.execute("SELECT MAX(published_utc) FROM injury_reports WHERE game_date = ?",
                        (day.isoformat(),)).fetchone()[0]


# --- the run: the child process (`nba auto attempt`) ----------------------------------------

@dataclass
class Outcome:
    """What one try did; written to attempt.json for the check to read."""
    outcome: str
    detail: str = ""
    saved: dict = field(default_factory=dict)      # forecasts saved by this run, per model
    locked_at: dict = field(default_factory=dict)  # each model's newest lock time among D's forecasts (UTC)
    gaps: dict = field(default_factory=dict)       # per model, D's games with no forecast from it: those still to
                                                   # tip (a save only) and those that tipped during the run
    tipped: dict = field(default_factory=dict)     # of those gaps, games that tipped during the run
    skipped: dict = field(default_factory=dict)    # models that ran without forecasts or weren't locked, and why
    report: str | None = None                      # the newest report with rows for D
    report_current: bool | None = None
    requests: int = 0
    seconds: float = 0.0


@dataclass
class Run:
    """One try as attempt()'s steps see it: what to do, where to print, its clock, and its two
    downloaders. The downloaders live here so that every outcome counts the requests made,
    whatever stopped the run."""
    cfg: Config
    day: date
    kind: str                                  # 'lock', 'refresh' or 'backup'
    last_chance: bool
    say: Callable[[str], None]                 # prints one line
    show_checks: Callable                      # runs the data checks and returns the error count
    clock: Callable[[], float]                 # seconds, for the 20-minute deadline
    started: float
    stats: Fetcher                             # stats.nba.com
    reports: object                            # the injury report (injuries.ReportFetcher)
    began: datetime | None = None              # when the run started: the check's start (from the run id), or
                                               # this process's own start for a run started by hand
    names: list = field(default_factory=list)  # the models that ran (with those skipped), once they have

    def requests(self) -> int:
        """The requests made so far, to stats.nba.com and for the injury report."""
        return self.stats.requests_made + self.reports.downloads


def downloaders(cfg: Config) -> tuple[Fetcher, object]:
    """stats.nba.com's Fetcher, with the automatic update's retries, and the injury report's."""
    from nbaforecast.data import injuries
    return (Fetcher(cfg.raw_cache_dir, cfg.delay_seconds, cfg.timeout_seconds, cfg.auto.download_retries),
            injuries.ReportFetcher(cfg.raw_cache_dir / "injuries", delay=cfg.delay_seconds))


def attempt(cfg: Config, day: date, kind: str, *, last_chance: bool = False, run_id: str | None = None,
            say=print, show_checks=None, clock=time.monotonic) -> Outcome:
    """One try (`nba auto attempt`): the steps of `nba update`, in its order, with the gates
    the automatic update needs. A check starts it with a run id and holds the run lock for it;
    started by hand (no run id), it takes the lock itself, or stops as 'busy'. Its outcome is
    written atomically to attempt.json, with the run id and the day, so the check can tell it
    from a file left by an earlier run. A 'busy' attempt writes nothing: attempt.json belongs
    to the run holding the lock."""
    stats, reports = downloaders(cfg)
    run = Run(cfg, day, kind, last_chance, say, show_checks or quiet_checks, clock, clock(), stats, reports,
              run_began(run_id) or forecast.utc_now())
    if run_id is not None:
        result = attempt_steps(run)
    else:
        try:
            with run_lock(paths(cfg).lock, "nba auto attempt", wait=False):
                result = attempt_steps(run)
        except Busy as busy:
            return Outcome("busy", str(busy))
    result.seconds = round(clock() - run.started, 1)
    write_json(paths(cfg).result, {"run_id": run_id, "day": day.isoformat(), "kind": kind, **asdict(result)})
    return result


def attempt_steps(run: Run) -> Outcome:
    """The gates around the database: still day D in Eastern time, and a busy database
    (another writer for over a minute, from the moment it connects: connecting writes too) is
    'db_locked', retried later. Every outcome carries the requests the run made."""
    if forecast.eastern_today(forecast.utc_now()) != run.day:
        return Outcome("day_over", f"it is no longer {day_text(run.day)} in Eastern time")
    try:
        with closing(store.connect(run.cfg.database, timeout=DB_WAIT)) as conn:
            result = download_and_save(conn, run)
    except sqlite3.OperationalError as error:
        if "locked" not in str(error):
            raise
        result = Outcome("db_locked", str(error))
    result.requests = run.requests()
    if run.kind == "lock":
        result = guarded(run, "count the games that tipped during the run", lambda: count_lost(run, result), result)
    return result


def run_began(run_id) -> datetime | None:
    """When the check started run `run_id` ('20261217T235453Z-16331': 11:54:53 PM UTC), or None
    for a run started by hand (no run id) or an id in another form."""
    match = RUN_ID_FORMAT.fullmatch(run_id) if isinstance(run_id, str) else None
    return datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc) if match else None


def watched_models(cfg: Config) -> list[str]:
    """The models a lock run saves: elo, the main model and the challenger (unless it's margin2
    turned off in config.yaml, the owner's choice)."""
    challenger = forecast.challenger_model(cfg)
    off = challenger == forecast.CHALLENGER and not cfg.margin2.enabled
    return list(dict.fromkeys([*required_models(cfg), *([] if off else [challenger])]))


def count_lost(run: Run, result: Outcome) -> Outcome:
    """A lock run's gaps, whatever its outcome: a game still to tip when the run started that has
    tipped since with no forecast from a model is a gap for that model (for a save, so is a game
    still to tip without one). A run that saved nothing while games tipped is 'tipped', never
    'saved' or a quiet 'not_open_yet' or 'nothing_open'. An extra: attempt_steps guards it."""
    with closing(open_db(run.cfg.database, DB_WAIT)) as conn:
        state = read_day(conn, run.cfg, run.day)
    now = forecast.utc_now()
    names = list(dict.fromkeys(run.names or watched_models(run.cfg)))
    upcoming = missing_by_model(state, now, names)
    to_tip = guarded(run, "list the games still to tip", lambda: ids_still_to_tip(state, run.began), set())
    gaps = guarded(run, "count the games that tipped during the run",
                   lambda: missing_by_model(state, now, names, to_tip), upcoming)
    tipped = {m: n - upcoming[m] for m, n in gaps.items() if n > upcoming[m]}
    if result.outcome == SAVED:
        result.gaps, result.tipped = gaps, tipped
    elif tipped:
        result.gaps, result.tipped = {m: tipped.get(m, 0) for m in names}, tipped
    lost = lost_tips(state, now, to_tip)
    nothing_saved = not any((result.saved or {}).values())
    if not lost or not nothing_saved or result.outcome not in (SAVED, "not_open_yet", "nothing_open"):
        return result
    if result.outcome == SAVED and any(upcoming.get(m, 0) for m in state.required):
        return result   # the models also left an open game unsaved: finish_try calls that required_missing
    games = tip_games(lost)
    them = "it" if len(lost) == 1 else "them"
    result.detail = {SAVED: f"{games} tipped before the models finished; nothing saved",
                     "not_open_yet": f"{games} tipped before this run could save {them}; {result.detail}",
                     "nothing_open": f"{games} tipped before this run could save {them}; nothing left to save",
                     }[result.outcome]
    result.outcome = TIPPED
    return result


def lost_tips(state: DayState, now: datetime, to_tip) -> list[datetime]:
    """The tips of the games in `to_tip` (still to tip when the run started) that have tipped
    by `now` without a forecast from every required model, earliest first."""
    upcoming = {g.game_id for g in still_to_tip(state, now)}
    return sorted(g.tip for g in state.games if g.game_id in set(to_tip) and g.game_id not in upcoming
                  and g.tip is not None and not set(state.required) <= g.models)


def holds_by_model(state: DayState, now: datetime, to_tip, models) -> dict[str, tuple[list, list]]:
    """For each of `models` that lost games in the run: the ids of the games in `to_tip` (still to
    tip when it started) that tipped by `now` with no regular save from it, and of those, the ones
    its own backup has (graded on it: forecast.prediction_log), both in tip order. Ids, not tips:
    games often share a tip, and backed_text counts games."""
    upcoming = {g.game_id for g in still_to_tip(state, now)}
    gone = sorted((g for g in state.games if g.game_id in set(to_tip) and g.game_id not in upcoming
                   and g.tip is not None), key=lambda g: (g.tip, g.game_id))
    holds = {}
    for model in models:
        lost = [g for g in gone if model not in g.models]
        if lost:
            holds[model] = ([g.game_id for g in lost], [g.game_id for g in lost if model in g.backups])
    return holds


def tip_games(tips: list[datetime]) -> str:
    """'the game at 9:00 PM ET (8:00 PM CST)' or '2 games from 7:00 PM ET (6:00 PM CST)' (records and
    notices): both zones, like the next try and the run-by-hand time the notices give in this Mac's."""
    return f"the game at {both(tips[0])}" if len(tips) == 1 else f"{len(tips)} games from {both(tips[0])}"


def download_and_save(conn, run: Run) -> Outcome:
    """Download and data checks; then a lock run or a backup checks the data is fresh, and goes on
    in save_with_report (the injury report, the deadline, the window again and the models) or
    save_backup (the same, saving to the backup table, without holding off for a newer report).
    A refresh stops after the checks."""
    cfg, day = run.cfg, run.day
    if run.kind in ("lock", BACKUP):
        closed = window_closed(conn, cfg, day) if run.kind == "lock" else backup_closed(conn, cfg, day)
        if closed:
            return closed
    try:
        report = run_update(conn, run.stats, cfg.first_season, today=day, guard=True)
    except FetchError as error:
        return Outcome("download_failed", str(error))
    except SuspectData as error:
        return Outcome("suspect_data", str(error))
    run.say(f"Updated {len(report.seasons)} season(s): {sum(s.final_games for s in report.seasons):,} finished "
            f"games, {sum(s.scheduled_games for s in report.seasons):,} scheduled, {report.requests_made} downloads.")
    errors = run.show_checks(conn)
    if errors:
        return Outcome("checks_failed", f"{errors} data check error(s); run nba check")
    if run.kind == "refresh":
        return Outcome("refreshed", f"{report.requests_made} downloads")
    fresh, _ = forecast.data_is_fresh(conn, day)
    if not fresh:
        return Outcome("stale", stale_detail(stale_games(conn, day)))
    return save_backup(conn, run) if run.kind == BACKUP else save_with_report(conn, run)


def save_with_report(conn, run: Run) -> Outcome:
    """Fetch the injury report; hold off once without a current one (unless this is the last
    chance); stop if the run is already 20 minutes old; then lock under the usual rule. A game
    still to tip when the models start is a gap for each model that hadn't saved it when it
    tipped (count_lost counts it after the run). The lock times are an extra: an error in them is
    printed and ignored."""
    cfg, day = run.cfg, run.day
    fetch_report(conn, run)
    now = forecast.utc_now()
    current = report_is_current(conn, day, now, cfg.auto.report_max_age_minutes)
    report = newest_report(conn, day)
    if not current and not run.last_chance:
        return Outcome("deferred_no_report", f"no injury report with today's games from the last "
                       f"{cfg.auto.report_max_age_minutes} minutes (newest: {report_text(report)})",
                       report=report, report_current=False)
    if run.clock() - run.started > CHILD_DEADLINE.total_seconds():
        return Outcome("timed_out", f"{minutes(CHILD_DEADLINE)} minutes passed before the models could run, so "
                       "nothing was saved", report=report, report_current=current)
    closed = window_closed(conn, cfg, day)
    if closed:
        return closed
    run.say("Running the models...")
    models, saved = forecast.run_and_lock(conn, cfg, day=day)
    run.say("Prediction log: " + ", ".join(f"{n} {m}" for m, n in saved.items()) + " new forecast(s) saved.")
    run.names = list(models) + list(models.skipped)
    locked_at = guarded(run, "read the lock times", lambda: newest_locks(conn, day, run.names), {})
    return Outcome(SAVED, ", ".join(f"{m} {n}" for m, n in saved.items()), saved=dict(saved), locked_at=locked_at,
                   skipped=dict(models.skipped), report=report, report_current=current)


def save_backup(conn, run: Run) -> Outcome:
    """The backup save: fetch the injury report, stop if the run is already 20 minutes old, then
    save every open game of D to the backup table (forecast.BACKUP_TABLE) under the usual rule.
    It never holds off for a newer report: the lock runs, later, read the newest. The lock times
    are an extra, as in save_with_report."""
    cfg, day = run.cfg, run.day
    fetch_report(conn, run)
    current = report_is_current(conn, day, forecast.utc_now(), cfg.auto.report_max_age_minutes)
    report = newest_report(conn, day)
    if run.clock() - run.started > CHILD_DEADLINE.total_seconds():
        return Outcome("timed_out", f"{minutes(CHILD_DEADLINE)} minutes passed before the models could run, so "
                       "nothing was saved", report=report, report_current=current)
    closed = backup_closed(conn, cfg, day)
    if closed:
        return closed
    run.say("Running the models for the backup save...")
    models, saved = forecast.run_and_lock(conn, cfg, day=day, table=forecast.BACKUP_TABLE)
    run.say("Backup save: " + ", ".join(f"{n} {m}" for m, n in saved.items()) + " new forecast(s) saved.")
    run.names = list(models) + list(models.skipped)
    locked_at = guarded(run, "read the lock times",
                        lambda: newest_locks(conn, day, run.names, forecast.BACKUP_TABLE), {})
    return Outcome(SAVED, ", ".join(f"{m} {n}" for m, n in saved.items()), saved=dict(saved), locked_at=locked_at,
                   skipped=dict(models.skipped), report=report, report_current=current)


def guarded(run: Run, what: str, step: Callable, fallback):
    """step(), or `fallback` when it raises: the error is printed (to the day's log) and the run
    goes on. For the extras a lock run records, which must never cost it a good save."""
    try:
        return step()
    except Exception as error:
        run.say(f"Couldn't {what} ({type(error).__name__}: {error}); going on without it.")
        return fallback


def window_closed(conn, cfg: Config, day: date) -> Outcome | None:
    """`nba auto attempt` gates itself with decide()'s rule: nothing to save, or before the
    window, stops the run. None when it may go on."""
    now = forecast.utc_now()
    games = open_games(read_day(conn, cfg, day), now)
    if not games:
        return Outcome("nothing_open", "no game left to save today")
    first_tip = min(g.tip for g in games)
    if not in_window(now, day, first_tip, cfg.auto):
        return Outcome("not_open_yet", f"saving starts at {both(window_opens_at(day, first_tip, cfg.auto))}")
    return None


def backup_closed(conn, cfg: Config, day: date) -> Outcome | None:
    """A backup run gates itself with decide()'s rule: backups turned off, nothing left to back
    up, or before backup_opens_at stops the run. None when it may go on. The lock window opening
    meanwhile (the Mac slept) doesn't stop it: the backup is only a later one then."""
    if not cfg.auto.backup:
        return Outcome("nothing_open", "backup saves are off (auto.backup: false)")
    now = forecast.utc_now()
    state = read_day(conn, cfg, day)
    games = open_games(state, now)
    if not backup_games(state, now):
        return Outcome("nothing_open", "every game left today has a backup" if games else "no game left to save today")
    starts = backup_opens_at(day, min(g.tip for g in games), cfg.auto)
    if now + EARLY_CHECK < starts or now < at_hour_et(day, cfg.auto.earliest_hour_et):
        return Outcome("not_open_yet", f"the backup save starts at {both(starts)}")
    return None


def quiet_checks(conn) -> int:
    """The data checks' error count, printing nothing (the command line passes its table)."""
    from nbaforecast.data.validate import run_checks
    return sum(1 for issue in run_checks(conn) if issue.severity == "error")


def fetch_report(conn, run: Run) -> None:
    """Fetch and store the newest injury report, as `nba update` does; a failure is only
    printed (the report is useful, not essential)."""
    from nbaforecast.data import injuries
    from nbaforecast.seasons import current_season, season_label

    try:
        report = injuries.fetch_latest(conn, run.reports, season_label(current_season(run.day)))
        if report is None:
            run.say("No injury report listed right now.")
        else:
            run.say(f"Injury report: {report.published:%b %-d, %-I:%M %p} ET, {len(report.rows)} players listed.")
    except Exception as error:
        run.say(f"Couldn't read the injury report: {error}")


def missing_by_model(state: DayState, now: datetime, names, to_tip=()) -> dict[str, int]:
    """For each model, how many of D's games still to tip have no forecast from it. `to_tip`
    (game ids) adds the games still to tip when the run started: one that tipped before a model
    saved it counts against that model too."""
    counted = set(to_tip) | {g.game_id for g in still_to_tip(state, now)}
    return {name: sum(1 for g in state.games if g.game_id in counted and name not in g.models)
            for name in dict.fromkeys(names)}


def still_to_tip(state: DayState, now: datetime) -> list[Game]:
    """D's games still to tip: scheduled, with a readable tip later than now."""
    return [g for g in state.games if g.status == "scheduled" and g.tip is not None and g.tip > now]


def ids_still_to_tip(state: DayState, since: datetime) -> set[str]:
    """The ids of D's games that were still to tip at `since` (the run's start), by their stored
    tips: so a game that tipped while the Mac slept through the run is still counted."""
    return {g.game_id for g in state.games if g.tip is not None and g.tip > since}


def newest_locks(conn, day: date, names, table: str = forecast.LOG_TABLE) -> dict[str, str]:
    """Each model's newest lock time among D's saved forecasts (a UTC stamp) in `table` (the
    prediction log, or the backup table for a backup run), for the end record: it shows when a
    model saved later than the others."""
    newest = dict(conn.execute(f"SELECT p.model, MAX(p.locked_at_utc) FROM {table} p JOIN games g "
                               "ON g.game_id = p.game_id WHERE g.game_date = ? GROUP BY p.model", (day.isoformat(),)))
    return {name: newest[name] for name in dict.fromkeys(names) if newest.get(name)}


def stale_games(conn, day: date) -> list[tuple[date, str]]:
    """The games that keep D's data from being fresh: dated in the 3 days before D and still
    without a final score (data_is_fresh's rule), oldest first, as (date, 'MIN @ LAC')."""
    rows = conn.execute("""SELECT game_date, home_team_id, away_team_id FROM games WHERE status = 'scheduled'
                           AND game_date >= ? AND game_date < ? ORDER BY game_date, game_id""",
                        ((day - timedelta(days=3)).isoformat(), day.isoformat())).fetchall()
    if not rows:
        return []
    teams = forecast.team_lookup(conn)
    abbr = lambda team: teams.get(team, {}).get("abbr", "?")
    return [(date.fromisoformat(d), f"{abbr(away)} @ {abbr(home)}") for d, home, away in rows]


def stale_detail(games: list[tuple[date, str]]) -> str:
    """Which games block saving, and until when: 'MIN @ LAC (Dec 2) still has no final score.
    If it was postponed, saving stays blocked through Dec 5.' (data_is_fresh looks back 3 days)."""
    if not games:
        return "a recent game has no final score"
    names = [f"{name} ({short_date(day)})" for day, name in games]
    shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
    through = games[-1][0] + timedelta(days=3)
    verb = "has" if len(names) == 1 else "have"
    return f"{shown} still {verb} no final score. If it was postponed, saving stays blocked through {short_date(through)}"


def child_command(day: date, kind: str, last_chance: bool, run_id: str) -> tuple[list[str], dict]:
    """The child's command line and environment. Single-threaded numerical libraries (set
    before numpy loads), output 120 columns wide and unbuffered, so the log reads like
    `nba update` in a terminal. The child inherits nice 15."""
    argv = [sys.executable, "-m", "nbaforecast.cli", "auto", "attempt", "--day", day.isoformat(), "--kind", kind,
            "--run-id", run_id]
    if last_chance:
        argv.append("--last-chance")
    env = dict(os.environ, COLUMNS="120", PYTHONUNBUFFERED="1")
    env.update({name: "1" for name in THREAD_VARIABLES})
    return argv, env


# --- seams: everything that touches the system, replaced by fakes in tests (conftest) -------

def lower_priority() -> None:
    """Run at nice 15 (the plist sets it too); never raises the priority."""
    try:
        if os.getpriority(os.PRIO_PROCESS, 0) < NICE:
            os.setpriority(os.PRIO_PROCESS, 0, NICE)
    except OSError:
        pass


def keep_awake(seconds: int) -> None:
    """Hold off idle sleep while this check runs. caffeinate ends when this process does,
    or after `seconds` (always given, so a stuck check can't keep a Mac on battery awake all
    night). It changes no power settings; closing the lid still sleeps the Mac."""
    try:
        subprocess.Popen([CAFFEINATE, "-i", "-w", str(os.getpid()), "-t", str(int(seconds))],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def network_ready() -> bool:
    """Whether stats.nba.com's name resolves, trying every 15 seconds for up to 2 minutes
    (Wi-Fi takes a moment to come back after a wake). A DNS lookup only: nothing is downloaded."""
    deadline = time.monotonic() + DNS_WAIT
    while True:
        try:
            socket.getaddrinfo(DNS_HOST, 443)
            return True
        except OSError:
            if time.monotonic() + DNS_EVERY > deadline:
                return False
            time.sleep(DNS_EVERY)


def sleep_until(moment: datetime) -> None:
    """Sleep until the wall clock reaches `moment`, in short naps: time.sleep pauses while the
    Mac sleeps, but the wall clock doesn't."""
    while True:
        left = (moment - forecast.utc_now()).total_seconds()
        if left <= 0:
            return
        time.sleep(min(left, NAP))


def start_child(argv: list[str], env: dict, log_path: Path):
    """Start the child, its output appended to the day's log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as log:
        return subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                cwd=PROJECT_ROOT)


def run_tool(argv: list[str], timeout: float = 30) -> subprocess.CompletedProcess:
    """Run a command line tool and capture its output; a tool that can't run counts as failed."""
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return subprocess.CompletedProcess(argv, 127, "", str(error))


def git(root: Path, *args: str) -> subprocess.CompletedProcess:
    """git in the project, without taking .git/index.lock (the owner may be running git)."""
    return run_tool([GIT, "--no-optional-locks", "-C", str(root), *args])


def git_check(root: Path) -> str:
    """The git guard: '' when src, config.yaml, pyproject.toml and uv.lock are committed and
    the project is on main, otherwise why not. So a run never saves forecasts made by code that
    is half-edited or from another branch. git is only called once xcode-select finds the
    developer tools (without them, /usr/bin/git opens an install dialog)."""
    if run_tool([XCODE_SELECT, "-p"]).returncode != 0:
        return "the developer tools (git) aren't installed"
    status = git(root, "status", "--porcelain", "--untracked-files=no", "--", *GUARDED)
    if status.returncode != 0:
        return "git couldn't read the project"
    changed = sorted({line[3:].split("/")[0] for line in status.stdout.splitlines() if line.strip()})
    if changed:
        return "uncommitted changes in " + ", ".join(changed)
    branch = git(root, "symbolic-ref", "--short", "HEAD")
    if branch.returncode != 0:
        return "the project isn't on a branch (a detached HEAD)"
    if branch.stdout.strip() != BRANCH:
        return f"the project is on branch {branch.stdout.strip()}, not {BRANCH}"
    return ""


def git_commit(root: Path) -> str | None:
    """The commit the code is at (`git rev-parse HEAD`), for the start and end records."""
    if run_tool([XCODE_SELECT, "-p"]).returncode != 0:
        return None
    head = git(root, "rev-parse", "HEAD")
    if head.returncode != 0 or not head.stdout.strip():
        return None
    return head.stdout.strip()


# --- the check (what launchd runs) ----------------------------------------------------------

def tick(cfg: Config) -> int:
    """One check. Any error is caught: recorded, printed to launchd.log, one 'job' notice a
    day, exit code 1. A check that went well writes the heartbeat again as it ends: one that
    stayed up for its window and ran a try may have lasted past launchd's next quarter hour,
    and status shouldn't take that for a stopped job. Returns the exit code."""
    p = paths(cfg)
    p.folder.mkdir(parents=True, exist_ok=True)
    lower_priority()
    try:
        check(cfg, p)
        autorun_entry.touch_heartbeat(p.folder, forecast.utc_now())
        delete_old_logs(p, forecast.eastern_today(forecast.utc_now()))
        return 0
    except Exception as error:
        return check_failed(cfg, p, error)


def check(cfg: Config, p: AutoPaths) -> None:
    """Decide; stay awake for a window that opens within 17 minutes; then, if a run is due:
    the git guard, the run lock, the same decision again under the lock, and the run. After a
    backup, all of that again, for a lock run only: a backup that ran long (the Mac slept in it,
    or a download hung) can end inside the window, or after the check that would have stayed up
    for it (launchd starts no check while one is running), and the lock run mustn't wait for the
    next quarter hour."""
    if check_once(cfg, p) == BACKUP:
        autorun_entry.touch_heartbeat(p.folder, forecast.utc_now())   # the second pass may wait 17 minutes
        check_once(cfg, p, only="lock")


def check_once(cfg: Config, p: AutoPaths, only: str | None = None) -> str | None:
    """One pass of check(): the kind of run it started, or None. With `only`, a run of another
    kind that is due is left to the next check."""
    now = forecast.utc_now()
    decision = current_decision(cfg, p, now)
    awake = False
    if window_soon(decision, now):
        keep_awake(AWAKE_CAP)
        awake = True
        sleep_until(decision.opens_at)
        now = forecast.utc_now()
        decision = current_decision(cfg, p, now)
    if decision is None or decision.action == "wait" or (only and decision.action != only):
        return None
    day = forecast.eastern_today(now)
    problem = git_check(PROJECT_ROOT)
    if problem:
        skip(cfg, p, day, "code_not_committed", problem, decision.action)
        return None
    try:
        with run_lock(p.lock, AUTOMATIC, wait=False):
            now = forecast.utc_now()
            decision = current_decision(cfg, p, now)   # a manual run may have saved meanwhile
            if decision is not None and decision.action != "wait" and (not only or decision.action == only):
                run_try(cfg, p, forecast.eastern_today(now), decision, awake)
                return decision.action
    except Busy as busy:
        skip(cfg, p, day, "busy", str(busy), decision.action)
    return None


def current_decision(cfg: Config, p: AutoPaths, now: datetime) -> Decision | None:
    """decide() on what the database and runs.jsonl say now; None when the database can't
    be read (missing, or another process writing for over 10 seconds): the check skips."""
    day = forecast.eastern_today(now)
    try:
        conn = open_db(cfg.database)
        try:
            state = read_day(conn, cfg, day)
        finally:
            conn.close()
    except sqlite3.OperationalError as error:
        print(f"{stamp(now)} check skipped: can't read the database ({error})")
        return None
    return decide(now, state, read_tries(autorun_entry.read_records(p.runs), day), cfg.auto)


def window_soon(decision: Decision | None, now: datetime) -> bool:
    """Whether the check should stay up for the window: it opens within KEEP_AWAKE_LEAD."""
    return (decision is not None and decision.action == "wait" and decision.opens_at is not None
            and decision.opens_at - now <= KEEP_AWAKE_LEAD)


def run_try(cfg: Config, p: AutoPaths, day: date, decision: Decision, awake: bool) -> None:
    """One try: stay awake, wait for the network, start record, the child, its result, the
    end record and any notices. No network after 2 minutes is a skip, not a try."""
    if not awake:
        keep_awake(AWAKE_CAP)
    if not network_ready():
        skip(cfg, p, day, "network_down", f"{DNS_HOST} couldn't be found for {DNS_WAIT // 60} minutes",
             decision.action)
        return
    now, ticks = forecast.utc_now(), time.monotonic()
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{os.getpid()}"
    commit = git_commit(PROJECT_ROOT)
    tries = read_tries(autorun_entry.read_records(p.runs), day)
    number = len(backup_tries(tries) if decision.action == BACKUP else lock_tries(tries)) + 1
    autorun_entry.append_record(p.runs, {"event": "start", "run_id": run_id, "day": day.isoformat(),
                                         "kind": decision.action, "at": stamp(now), "number": number,
                                         "last_chance": decision.last_chance, "commit": commit})
    p.result.unlink(missing_ok=True)   # so a file from an earlier run can never be read as this one's
    log_line(p, day, f"--- {local(now)}: {decision.action}: {decision.reason}")
    argv, env = child_command(day, decision.action, decision.last_chance, run_id)
    child = start_child(argv, env, p.day_log(day))
    try:
        code = watch_child(child)
    finally:
        stop_child(child)   # a check stopped by launchd (SIGTERM) takes its child with it
    result = read_result(p, run_id, day, code)
    slept = slept_minutes(forecast.utc_now() - now, time.monotonic() - ticks)
    finish_try(cfg, p, day, decision, run_id, commit, {**result, "slept": slept} if slept else result)


def slept_minutes(wall: timedelta, monotonic: float) -> int:
    """How long the Mac slept during a run, in whole minutes: its wall-clock time minus its
    time.monotonic() time, which on macOS stops while the Mac sleeps."""
    return max(0, minutes(wall - timedelta(seconds=monotonic)))


def watch_child(child) -> int | None:
    """The child's exit code, or None when it ran past HARD_STOP and was stopped."""
    try:
        return child.wait(timeout=HARD_STOP.total_seconds())
    except subprocess.TimeoutExpired:
        stop_child(child)
        return None


def stop_child(child) -> None:
    """Ask a child that's still running to stop (SIGTERM: its transactions roll back), then
    kill it if it hasn't stopped within KILL_GRACE seconds."""
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=KILL_GRACE)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def read_result(p: AutoPaths, run_id: str, day: date, code: int | None) -> dict:
    """The child's outcome. A non-zero exit is 'crashed' whatever attempt.json says, and so is
    a missing file or one written by another run (another run id or day)."""
    if code is None:
        return {"outcome": "timed_out", "detail": f"stopped after {minutes(HARD_STOP)} minutes"}
    if code != 0:
        last = last_log_line(p.day_log(day))
        return {"outcome": "crashed", "detail": f"exit code {code}" + (f": {last}" if last else "")}
    try:
        result = json.loads(p.result.read_text())
    except (OSError, ValueError):
        return {"outcome": "crashed", "detail": "the run left no result"}
    if not isinstance(result, dict) or result.get("run_id") != run_id or result.get("day") != day.isoformat():
        return {"outcome": "crashed", "detail": "the result file is from another run"}
    return result


def finish_try(cfg, p, day, decision, run_id, commit, result) -> None:
    """Check a 'saved' against the database (a lock run's against the predictions table, a backup's
    against the backup table), write the end record and the day's summary line, and send any
    notices due (they need the games still open after the try; a backup sends none)."""
    now = forecast.utc_now()
    with closing(open_db(cfg.database)) as conn:
        state = read_day(conn, cfg, day)
    games = open_games(state, now)
    unsaved = backup_games(state, now) if decision.action == BACKUP else games
    if result.get("outcome") == SAVED and unsaved:
        result = {**result, "outcome": "required_missing",
                  "detail": required_missing(state, unsaved, backups=decision.action == BACKUP)}
    try:   # an extra: it must never cost the try its end record
        began = started_at(p, run_id)
        to_tip = ids_still_to_tip(state, began) if began and decision.action == "lock" else set()
        names = watched_models(cfg)   # every model a notice may name, the challenger too
        lost, holds = lost_tips(state, now, to_tip), holds_by_model(state, now, to_tip, names)
        if to_tip and "gaps" not in result:   # the child left no count (it crashed or was stopped): count here
            upcoming = missing_by_model(state, now, names)
            tipped = {m: n - upcoming[m] for m, n in missing_by_model(state, now, names, to_tip).items()
                      if n > upcoming[m]}
            if tipped:
                result = {**result, "gaps": {m: tipped.get(m, 0) for m in names}, "tipped": tipped}
    except Exception as error:
        lost, holds = [], {}
        log_line(p, day, f"Couldn't count the games that tipped during the run ({type(error).__name__}: {error}).")
    keys = ("outcome", "detail", "saved", "locked_at", "gaps", "tipped", "skipped", "report", "report_current",
            "requests", "seconds", "slept")
    end = {"event": "end", "run_id": run_id, "day": day.isoformat(), "kind": decision.action, "at": stamp(now),
           "commit": commit, **{k: result[k] for k in keys if k in result}}
    autorun_entry.append_record(p.runs, end)
    log_line(p, day, f"--- {local(now)}: {end['outcome']}" + (f" ({end['detail']})" if end.get("detail") else ""))
    tries = read_tries(autorun_entry.read_records(p.runs), day)
    for kind, text in notices_due(cfg, day, now, end, tries, [g.tip for g in games], lost=lost, holds=holds):
        send_notice(cfg, p, kind, day, text)


def started_at(p: AutoPaths, run_id: str) -> datetime | None:
    """When run `run_id` started: from its id, or else its start record."""
    began = run_began(run_id)
    if began is None:
        starts = [r for r in autorun_entry.read_records(p.runs) if r.get("event") == "start" and r.get("run_id") == run_id]
        began = parse_stamp(starts[-1].get("at")) if starts else None
    return began


def required_missing(state: DayState, games: list[Game], backups: bool = False) -> str:
    """Which required models a 'saved' run left out, read from the database, not from what the
    run said: '2 game(s) still to tip have no forecast from elo or margin' (for a backup run,
    '... no backup from elo or margin')."""
    lacking = sorted({m for g in games for m in state.required if m not in (g.backups if backups else g.models)})
    what = "backup" if backups else "forecast"
    return f"{len(games)} game(s) still to tip have no {what} from {' or '.join(lacking)}"


def last_log_line(path: Path) -> str:
    """The last non-empty line of a log (a crash's error line), or ''."""
    try:
        with open(path, "rb") as log:
            log.seek(0, 2)
            log.seek(max(0, log.tell() - 4000))
            lines = [line.strip() for line in log.read().decode("utf-8", "replace").splitlines() if line.strip()]
    except OSError:
        return ""
    return autorun_entry.tidy(lines[-1]) if lines else ""


def skip(cfg: Config, p: AutoPaths, day: date, reason: str, detail: str, kind: str | None) -> None:
    """A run that was due but didn't start (not a try): busy, no network, or the code isn't
    committed. Recorded, logged, and for the code, one notice a day, but never for a backup: a
    backup sends no notice, and a 'code' notice at noon would use up the day's one, so the lock
    run's own skip that evening would go unsaid."""
    now = forecast.utc_now()
    autorun_entry.append_record(p.runs, {"event": "skip", "day": day.isoformat(), "at": stamp(now),
                                         "reason": reason, "kind": kind, "detail": detail})
    log_line(p, day, f"--- {local(now)}: {kind} run skipped ({REASONS.get(reason, reason)}): {detail}")
    if reason == "code_not_committed" and kind != BACKUP:
        send_notice(cfg, p, "code", day, code_notice(kind, detail))


def check_failed(cfg: Config, p: AutoPaths, error: Exception) -> int:
    """Record a check that failed, print the traceback to launchd.log, send the day's 'job' notice."""
    traceback.print_exc()
    now = forecast.utc_now()
    day = forecast.eastern_today(now)
    text = autorun_entry.tidy(f"{type(error).__name__}: {error}")
    autorun_entry.append_record(p.runs, {"event": "error", "where": "check", "day": day.isoformat(),
                                         "at": stamp(now), "detail": text})
    send_notice(cfg, p, "job", day, f"The automatic update can't run: {text}. Details: {show_path(p.launchd_log)}.")
    return 1


def delete_old_logs(p: AutoPaths, today: date) -> None:
    """Delete the daily logs older than LOG_DAYS days."""
    cutoff = (today - timedelta(days=LOG_DAYS)).isoformat()
    for log in p.logs.glob("*.log"):
        if log.stem < cutoff:
            log.unlink(missing_ok=True)


# --- notices --------------------------------------------------------------------------------

def notices_due(cfg: Config, day: date, now: datetime, end: dict, tries: list[Try],
                open_tips: list[datetime], lost: list[datetime] = (),
                holds: dict | None = None) -> list[tuple[str, str]]:
    """The notices one finished try calls for, as (kind, text). `open_tips` are the tips of D's
    games still open after it, `lost` those of the games that tipped during it without a forecast
    from elo or the main model, and `holds` (holds_by_model) what each model lost and what of it
    its own backup has: a notice that names lost games says which the backup keeps graded
    (backed_text). A backup run sends none. Each kind still goes out at most once per Eastern day
    (send_notice). A normal day sends none:
    - stale: nothing can be saved until a missing final score comes in;
    - missed: games tipped during the run without a forecast from elo or the main model (the Mac
      slept through it, most often), naming every model that missed games: at once, so the owner
      hears the same evening, and only once a day however many runs lose games;
    - not_saved: the day's second lock try that didn't save, or one after which an open game
      can't get another automatic try at least 10 minutes before it tips;
    - warning: saved, but only the challenger missed games, or there was no current injury report;
    - job: a refresh that crashed or failed for good."""
    outcome, detail = end["outcome"], end.get("detail", "")
    if end["kind"] == BACKUP:   # the lock runs still save the day, and their notices say when they don't
        return []
    if end["kind"] == "refresh":
        if outcome in ENDS_ON_SECOND:
            return [("job", f"The automatic update's download failed: {REASONS[outcome]} ({detail}). "
                            f"Details: {show_path(paths(cfg).day_log(day))}.")]
        return []
    if outcome == "stale":
        return [("stale", f"Nothing saved for {short_date(day)}: {detail}.")]
    lost_games = any((end.get("tipped") or {}).get(m) for m in required_models(cfg))
    saved_some = any((end.get("saved") or {}).values())
    holds = holds or {}
    if outcome == SAVED:
        warning = saved_warning(cfg, day, end, tries, now)
        if not warning:
            return []
        tail = backed_text(holds) if any((end.get("gaps") or {}).values()) else ""   # it names lost games
        return [("missed" if lost_games else "warning", warning + tail)]
    not_saved = []
    if outcome not in NO_NOTICE and open_tips:   # with nothing left open: saved after all, or tipped off
        failed = [t for t in tries if t.kind == "lock" and t.outcome not in NO_NOTICE]
        retry = next_try_at(cfg.auto, day, now, tries, open_tips)
        late = too_late(open_tips, retry)
        if len(failed) >= 2 or late:
            not_saved = [("not_saved", not_saved_text(day, failed, open_tips, retry, late))]
    if not lost_games:
        return not_saved
    still_open = open_tips if not not_saved else []   # a not_saved notice already says what to do next
    text = saved_some and partly_saved_text(cfg, day, now, end, tries, still_open)
    if text:   # it names each model's lost games (saved_warning)
        return [("missed", text + backed_text(holds))] + not_saved
    required = {m: h for m, h in holds.items() if m in required_models(cfg)}   # it names elo's and margin's games
    return [("missed", nothing_saved_text(cfg, day, now, end, tries, lost, still_open) + backed_text(required))] \
        + not_saved


def backed_text(holds: dict) -> str:
    """The end of a notice that names games tipped without a regular save: what the backup save
    has of them, from `holds` (holds_by_model, for the models the notice names). Games count by
    id, since several often tip at once. When each game is in the backup of every model that
    lost it, or of none:
        ' The backup saved earlier today has the game that tipped, so it is still graded.'
        ' ... has both games that tipped, so they are still graded.' ('all 3 games')
        ' ... has 1 of the 2 games that tipped, so that one is still graded.'
    and when it has some models' and not others', whose: ' The backup saved earlier today has
    elo's and margin's, so those are still graded, but not margin2's.' ('' when it has none).
    Only games that tipped count, so a model's gap the backup can't mend (a game it skipped that
    hasn't tipped) never makes the count disagree. Dec 20, 2026: elo and margin lost the 3:00 PM
    ET game and margin2 the 3:30 one too, all in the noon backup: 'has both games that tipped'."""
    holds = {m: h for m, h in holds.items() if h[0]}
    if not any(held for _, held in holds.values()):
        return ""
    games = {game for lost, _ in holds.values() for game in lost}
    lost_by = {game: {m for m, (lost, _) in holds.items() if game in lost} for game in games}
    held_by = {game: {m for m, (_, held) in holds.items() if game in held} for game in games}
    if all(held_by[game] in (set(), lost_by[game]) for game in games):   # whole games: count them
        kept = sum(1 for game in games if held_by[game])
        if kept < len(games):
            that = "that one is" if kept == 1 else "those are"
            return (f" The backup saved earlier today has {kept} of the {len(games)} games that tipped, so {that} "
                    "still graded.")
        which = ("the game that tipped, so it is" if kept == 1 else
                 "both games that tipped, so they are" if kept == 2 else f"all {kept} games that tipped, so they are")
        return f" The backup saved earlier today has {which} still graded."
    whole = [m for m, (lost, held) in holds.items() if held and len(held) == len(lost)]
    parts = [joined([f"{m}'s" for m in whole])] if whole else []
    parts += [f"{len(held)} of {m}'s {len(lost)}" for m, (lost, held) in holds.items() if 0 < len(held) < len(lost)]
    without = [f"{m}'s" for m, (_, held) in holds.items() if not held]
    return (f" The backup saved earlier today has {', and '.join(parts)}, so those are still graded"
            + (f", but not {joined(without)}" if without else "") + ".")


def partly_saved_text(cfg: Config, day: date, now: datetime, end: dict, tries: list[Try],
                      open_tips: list[datetime]) -> str:
    """'Dec 3 isn't fully saved (a required model didn't save): elo missed 1 game(s) (finished
    after they tipped).' For a run that saved some forecasts but didn't end as a save. Then, with
    games still open, the next try (not_saved_text's endings)."""
    lead = f"{short_date(day)} isn't fully saved ({REASONS.get(end['outcome'], end['outcome'])}): "
    text = saved_warning(cfg, day, end, tries, now, lead=lead)
    if text and open_tips:
        retry = next_try_at(cfg.auto, day, now, tries, open_tips)
        text += next_step(open_tips, retry, too_late(open_tips, retry))
    return text


def nothing_saved_text(cfg: Config, day: date, now: datetime, end: dict, tries: list[Try], lost: list[datetime],
                       open_tips: list[datetime]) -> str:
    """'Dec 17: nothing saved: the game at 9:00 PM ET (8:00 PM CST) tipped before the models finished
    (the Mac slept 58 of the run's 60 minutes).' Then, with games still open, the next try
    (not_saved_text's endings). The reason is given when the run failed some other way ('the run
    crashed'). 'nothing saved' only when the end record says so: a run that crashed or was stopped
    left no count of what it saved."""
    count = max((end.get("tipped") or {}).values(), default=0)
    games = tip_games(lost) if lost else f"{count} game(s)"
    them = "it" if (len(lost) if lost else count) == 1 else "them"
    when = "before the models finished" if end.get("saved") else f"before the run could save {them}"
    why = [REASONS.get(end["outcome"], end["outcome"])] if end["outcome"] != TIPPED else []
    why += [sleep_text(end, tries, now)] if end.get("slept") else []
    lead = "nothing saved: " if end["outcome"] == TIPPED or "saved" in end else ""
    text = f"{short_date(day)}: {lead}{games} tipped {when}" + (f" ({'; '.join(why)})" if why else "") + "."
    if open_tips:
        retry = next_try_at(cfg.auto, day, now, tries, open_tips)
        text += next_step(open_tips, retry, too_late(open_tips, retry))
    return text


def sleep_text(end: dict, tries: list[Try], now: datetime) -> str:
    """'the Mac slept 58 of the run's 60 minutes' ('' when the end record says it didn't sleep). The
    sleep is rounded down and the run's length to the nearest minute, so a run of 18 min 56 s that
    slept 18 min 38 s reads '18 of the run's 19 minutes', never '18 of the run's 18'."""
    slept = end.get("slept")
    if not slept:
        return ""
    began = next((t.started for t in tries if t.run_id == end.get("run_id")), None)
    if began is None:
        return f"the Mac slept {slept} minutes of the run"
    return f"the Mac slept {slept} of the run's {max(slept, round((now - began) / timedelta(minutes=1)))} minutes"


def next_try(now: datetime, tries: list[Try]) -> datetime:
    """The first quarter-hour check at which another try could start (10 minutes after the last)."""
    return quarter_check(max(now, tries[-1].started + TRY_GAP) if tries else now)


def quarter_check(moment: datetime) -> datetime:
    """The first quarter-hour check (:00, :15, :30 or :45) at or after `moment`."""
    quarter = moment.replace(second=0, microsecond=0)
    while quarter < moment or quarter.minute % 15:
        quarter += timedelta(minutes=1)
    return quarter


def next_try_at(settings: AutoSettings, day: date, now: datetime, tries: list[Try],
                tips: list[datetime]) -> datetime | None:
    """When the next automatic try that can still save a game starts, or None when there is
    none today. It is the first quarter-hour check at least 10 minutes after the last try
    started, inside the window of the first game still open then, and at least 10 minutes
    (LAST_CALL) before some game's tip. `tips` are the open games' tips. On Christmas, a try
    that fails at 11:50 AM ET is followed by one at 1:30 PM ET, for the 2:30 PM game."""
    if day_ended(tries) or len(lock_tries(tries)) >= settings.tries_per_day:
        return None
    moment = next_try(now, tries)
    while any(tip - LAST_CALL >= moment for tip in tips):
        if in_window(moment, day, min(tip for tip in tips if tip > moment), settings):
            return moment
        moment += CHECK_EVERY
    return None


def too_late(tips: list[datetime], retry: datetime | None) -> list[datetime]:
    """The open games the next automatic try comes too late for (all of them when there is none)."""
    return sorted(tip for tip in tips if retry is None or tip - LAST_CALL < retry)


def not_saved_text(day: date, failed: list[Try], open_tips: list[datetime], retry: datetime | None,
                   late: list[datetime]) -> str:
    """'Dec 3 forecasts aren't saved yet: stats.nba.com didn't answer (5:30 PM CST and 5:45 PM
    CST).' Then the next try and what to run by hand, before the first open tip, one of:
        Next try 6:00 PM CST. To be sure, run nba update before 6:30 PM CST.
        Next try 12:30 PM CST, too late for the 11:00 AM CST game: run nba update before 11:00 AM CST.
        No more automatic tries in time today: run nba update before 6:30 PM CST."""
    reasons = list(dict.fromkeys(REASONS.get(t.outcome, t.outcome) for t in failed)) or ["the run failed"]
    times = " and ".join(local(t.started) for t in failed)
    text = f"{short_date(day)} forecasts aren't saved yet: {'; '.join(reasons)}" + (f" ({times})." if times else ".")
    return text + next_step(open_tips, retry, late)


def next_step(open_tips: list[datetime], retry: datetime | None, late: list[datetime]) -> str:
    """The end of a notice about games still open: the next try, and what to run by hand before the first tip."""
    first = local(min(open_tips))
    if retry is None:
        return f" No more automatic tries in time today: run nba update before {first}."
    if late:
        return f" Next try {local(retry)}, too late for {late_games(late)}: run nba update before {first}."
    return f" Next try {local(retry)}. To be sure, run nba update before {first}."


def late_games(late: list[datetime]) -> str:
    """'the 11:00 AM CST game' or '2 games from 11:00 AM CST' (the notice and the status line)."""
    return f"the {local(late[0])} game" if len(late) == 1 else f"{len(late)} games from {local(late[0])}"


def saved_warning(cfg: Config, day: date, end: dict, tries: list[Try] = (), now: datetime | None = None,
                  lead: str = "") -> str:
    """'Dec 3 saved, but margin2 missed 3 game(s) (reason) · without a current injury report
    (newest: Dec 3, 12:00 AM ET).' Every model that missed games is named, models that missed as
    many for the same reason together ('elo and margin missed 1 game(s) (finished after they
    tipped)'). The reason is why a model was skipped, or that it finished after the games tipped;
    then how long the Mac slept, when games tipped during the run. '' for a clean save."""
    challenger = forecast.challenger_model(cfg)
    turned_off = challenger == forecast.CHALLENGER and not cfg.margin2.enabled   # the owner's choice, not a problem
    gaps, tipped, skipped = end.get("gaps") or {}, end.get("tipped") or {}, end.get("skipped") or {}
    groups = {}
    for model in dict.fromkeys([*required_models(cfg), challenger, *gaps]):
        if model == challenger and turned_off:
            continue
        missed = gaps.get(model, 0)
        why = skipped.get(model) or tipped_text(missed, tipped.get(model, 0))
        if missed or why:
            groups.setdefault((missed, why), []).append(model)
    problems = [f"{joined(models)} missed {missed} game(s)" + (f" ({why})" if why else "")
                for (missed, why), models in groups.items()]
    if end.get("report_current") is False:
        problems.append(f"without a current injury report (newest: {report_text(end.get('report'))})")
    if not problems:
        return ""
    slept = sleep_text(end, tries, now) if any(tipped.values()) and now is not None else ""
    return ((lead or f"{short_date(day)} saved, but ") + " · ".join(problems) + "."
            + (f" {slept[0].upper()}{slept[1:]}." if slept else ""))


def joined(models: list[str]) -> str:
    """'elo', 'elo and margin', 'elo, margin and margin2'."""
    return models[0] if len(models) == 1 else ", ".join(models[:-1]) + " and " + models[-1]


def tipped_text(missed: int, tipped: int) -> str:
    """Why a model missed games that tipped during the run ('' when none did):
    'finished after they tipped', or 'finished after 1 of them tipped' when it missed others too."""
    if not missed or not tipped:
        return ""
    return "finished after they tipped" if tipped >= missed else f"finished after {tipped} of them tipped"


def code_notice(kind: str | None, problem: str) -> str:
    if kind == "refresh":
        return f"The automatic download was skipped: {problem}. Commit on main, or run nba update yourself."
    return (f"Today's forecasts won't be saved automatically: {problem}. Commit on main, or run nba update "
            "yourself.")


def send_notice(cfg: Config, p: AutoPaths, kind: str, day: date, text: str) -> bool:
    """Send a notice unless notifications are off or one of this kind already went out
    today (Eastern). Returns whether it went out."""
    if not cfg.auto.notify:
        return False
    if autorun_entry.notice_already_sent(autorun_entry.read_records(p.runs), kind, day.isoformat()):
        return False
    text = autorun_entry.tidy(text)
    autorun_entry.notify(autorun_entry.NOTICE_TITLE, text)
    autorun_entry.append_record(p.runs, {"event": "notice", "kind": kind, "day": day.isoformat(),
                                         "at": stamp(forecast.utc_now()), "text": text})
    return True


# --- is the job alive? (decision 2 and the status both ask) ---------------------------------

def last_heartbeat(p: AutoPaths) -> datetime | None:
    """When a check last wrote data/auto/last-check: the entry module writes it as each check
    starts, and tick() again as a check ends without an error. None when there's none."""
    try:
        return parse_stamp(p.heartbeat.read_text().strip())
    except OSError:
        return None


def checks_stopped(beat: datetime | None, now: datetime) -> bool:
    """No check for NO_CHECK_WARNING (20 minutes): the Mac is asleep, or the job has stopped.
    (A try still running doesn't count: the caller checks the run lock when it can be held.)"""
    return beat is None or now - beat > NO_CHECK_WARNING


def last_check_error(records: list[dict], beat: datetime | None) -> str:
    """The error that stopped the newest check, or '' when it didn't fail. A check writes the
    heartbeat before anything else, and again only when it ends well, so an error record at or
    after the heartbeat is the newest check's."""
    for record in reversed(records):
        if record.get("event") == "error":
            moment = parse_stamp(record.get("at"))
            if beat is None or moment is None or moment < beat:
                return ""
            return record.get("detail") or "unknown error"
    return ""


# --- manual saves while the job is on (the owner's decision 2) ------------------------------

@dataclass(frozen=True)
class ManualSave:
    allowed: bool
    note: str = ""      # why not, and when the job will save ('' when allowed)


def job_is_on() -> bool:
    """Whether the automatic update is on: its plist is installed and points at this project,
    launchd has it loaded, and it isn't switched off in System Settings."""
    from nbaforecast import launchd
    return launchd.job_state(PROJECT_ROOT).on


def manual_save(cfg: Config, conn, command: str, *, save_now: bool = False) -> ManualSave:
    """Whether `nba today` or `nba update` may save forecasts now. While the automatic update
    is off: always, as before. While it's on, `nba today` never saves (it downloads nothing and
    fetches no injury report), and `nba update` saves only inside today's window, as the job
    would, or at once with --save-now. The commands call it holding the run lock."""
    if not job_is_on():
        return ManualSave(True)
    if command == "update" and save_now:
        return ManualSave(True)
    now = forecast.utc_now()
    day = forecast.eastern_today(now)
    state = read_day(conn, cfg, day)
    games = open_games(state, now)
    if not games:
        return ManualSave(command == "update")
    first_tip = min(g.tip for g in games)
    if command == "update" and in_window(now, day, first_tip, cfg.auto):
        return ManualSave(True)
    return ManualSave(False, held_note(cfg, conn, command, state, first_tip, now))


def held_note(cfg: Config, conn, command: str, state: DayState, first_tip: datetime, now: datetime) -> str:
    """What a manual command that didn't save says. Normally, when the job will save. When it
    won't (its lock runs are over for the day) or may not (job_trouble), why, and the command
    that saves now: `nba update` inside the window, `nba update --save-now` before it."""
    which = "tonight's" if first_tip.astimezone(forecast.EASTERN).hour >= 17 else "today's"
    inside = in_window(now, state.day, first_tip, cfg.auto)
    save = "nba update" if inside else "nba update --save-now"
    tries = read_tries(autorun_entry.read_records(paths(cfg).runs), state.day)
    ended = day_ended(tries)
    blockers = stale_games(conn, state.day) if ended == "stale" else []
    if blockers:   # no command can save until the score is in
        scores = "the score is" if len(blockers) == 1 else "the scores are"
        return f"Not saved: {stale_detail(blockers)}. Once {scores} in, {save} saves {which} forecasts."
    if ended or len(lock_tries(tries)) >= cfg.auto.tries_per_day:
        return f"Not saved: the automatic update has stopped for today. {save} saves {which} forecasts."
    trouble = job_trouble(cfg, now)
    if trouble:
        return f"Not saved: the automatic update may not save {which} forecasts ({trouble}). {save} saves them now."
    if inside:
        return inside_note(cfg, state, tries, now, which)
    opens = window_opens_at(state.day, first_tip, cfg.auto)
    note = f"Not saved yet: the automatic update saves {which} forecasts from {local(opens)}."
    return note + (" nba update --save-now saves them now." if command == "update" else "")


def inside_note(cfg: Config, state: DayState, tries: list[Try], now: datetime, which: str) -> str:
    """held_note inside the window (only `nba today` is held there): the job saves at its next
    check, unless that try comes too late for a game (next_try_at, as the status line says)."""
    tips = [g.tip for g in open_games(state, now)]
    retry = next_try_at(cfg.auto, state.day, now, tries, tips)
    if retry is None:
        return f"Not saved: no automatic try can start in time. nba update saves {which} forecasts now."
    late = too_late(tips, retry)
    if late:
        return (f"Not saved yet: the automatic update's next try ({local(retry)}) is too late for {late_games(late)}. "
                f"nba update saves {which} forecasts now.")
    return f"Not saved yet: the automatic update saves {which} forecasts at its next check. nba update saves them now."


def job_trouble(cfg: Config, now: datetime) -> str:
    """What may keep the job, though launchd has it on, from saving today's games itself, or
    '' when nothing does: no check for 20 minutes (the Mac asleep, or the job stopped), a
    newest check that failed, or code the git guard would skip. The manual command asking
    holds the run lock, so no try is going on meanwhile."""
    p = paths(cfg)
    beat = last_heartbeat(p)
    if checks_stopped(beat, now):
        return f"no check since {local(beat)}" if beat else "no check has run yet"
    if last_check_error(autorun_entry.read_records(p.runs), beat):
        return "its last check failed"
    return git_check(PROJECT_ROOT)


# --- the entry point and the dry run --------------------------------------------------------

def stop_on_sigterm(signum, frame) -> None:
    """launchd asks a job to stop with SIGTERM (logout, shutdown, nba auto remove), and the
    check stops its child the same way. As SystemExit, `finally:` blocks run: the check stops
    its child, and open database transactions roll back."""
    sys.exit(TERMINATED)


def run_check(dry_run: bool = False, at: datetime | None = None) -> int:
    """What autorun_entry runs: one check, or with dry_run its decision printed (at `at`, or
    now), with no download, no write and no child."""
    cfg = load_config()
    if dry_run:
        for line in explain(cfg, at or forecast.utc_now(), live=at is None):
            print(line)
        return 0
    signal.signal(signal.SIGTERM, stop_on_sigterm)
    return tick(cfg)


def explain(cfg: Config, now: datetime, live: bool = False) -> list[str]:
    """The dry run: what a check at `now` would decide, and why, in a few lines. `live` for a dry
    run of the present moment (no --at): only then does a try still going read 'running' (the run
    lock says who holds it now, nothing about another moment)."""
    day = forecast.eastern_today(now)
    lines = [f"Dry run at {et(now)} on {day_text(day)} ({local(now)}). Nothing is downloaded, written or started."]
    try:
        conn = open_db(cfg.database)
        try:
            state = read_day(conn, cfg, day)
        finally:
            conn.close()
    except sqlite3.OperationalError as error:
        return lines + [f"Can't read the database ({error}), so a check would skip."]
    p = paths(cfg)
    tries = read_tries(autorun_entry.read_records(p.runs), day, lock_holder(p.lock) if live else None)
    decision = decide(now, state, tries, cfg.auto)
    lines += [f"Today (ET): {day_text(day)} · {games_text(state, now)}",
              f"Tries today: {tries_text(tries, cfg.auto)}",
              f"Backup today: {backup_text(state, tries, cfg.auto, now)}",
              f"Decision: {decision.action}. {decision.reason}."]
    if window_soon(decision, now):
        lines.append("The check would stay awake (caffeinate) until the window opens, then decide again.")
    if decision.action == "lock":
        report = "even without a current injury report (last chance)" if decision.last_chance else \
            f"once an injury report from the last {cfg.auto.report_max_age_minutes} minutes is in (or at its last chance)"
        lines.append(f"A lock run downloads, runs the data checks, fetches the injury report and saves {report}.")
    if decision.action == BACKUP:
        lines.append("A backup save downloads, runs the data checks, fetches the injury report and saves every open "
                     "game to the backup table, which is graded only for a game the lock runs don't save.")
    if decision.action == "refresh":
        lines.append("A refresh downloads and runs the data checks; it never saves forecasts.")
    if decision.action != "wait":
        problem = git_check(PROJECT_ROOT)
        lines.append(f"Git guard: {problem}, so this run would be skipped (code_not_committed)." if problem
                     else f"Git guard: committed on {BRANCH}.")
    return lines


def games_text(state: DayState, now: datetime) -> str:
    """'2 games · first tip 7:00 PM ET (6:00 PM CST) · 0 saved'."""
    if not state.games:
        return "no games stored"
    tips = [g.tip for g in state.games if g.tip is not None]
    saved = sum(1 for g in state.games if set(state.required) <= g.models)
    first = f" · first tip {both(min(tips))}" if tips else ""
    return f"{len(state.games)} game(s){first} · {saved} saved by {' and '.join(state.required)}"


def tries_text(tries: list[Try], settings: AutoSettings) -> str:
    """'1 of 4: lock at 5:30 PM CST saved': the lock runs and refreshes (backup_text has the backups)."""
    locks = lock_tries(tries)
    if not locks:
        return f"none (at most {settings.tries_per_day})"
    return f"{len(locks)} of {settings.tries_per_day}: " + ", ".join(
        f"{t.kind} at {local(t.started)} {t.outcome}" for t in locks)


def backup_text(state: DayState, tries: list[Try], settings: AutoSettings, now: datetime, guard: str = "") -> str:
    """Where D's backup save stands, for the dry run and `nba auto status`, one of:
        off (auto.backup: false)                      no games
        3 of 3 game(s) saved at 11:01 AM CST          not needed (every game saved)
        from 12:00 PM ET (11:00 AM CST)               due now
        none today (its 2 tries are used)             none: the lock runs save from 6:00 PM ET (5:00 PM CST)
        none today (no more automatic tries today)    none saved (none ran before the games tipped)
        running since 11:00 AM CST
    with '; the last try didn't save (stats.nba.com didn't answer, 11:00 AM CST)' after a failed try,
    and the games already saved first when only some are ('1 of 3 game(s) saved at 11:01 AM CST;
    due now'). The time is when the backup was saved (its end record's lock times). 'running'
    needs the tries read with the run lock's holder (read_tries): without it, a backup still going
    reads as cut off. `guard` is what the git guard objects to now ('uncommitted changes in src'):
    'due now (the git guard skips it: ...)', since a skipped backup sends no notice."""
    if not settings.backup:
        return "off (auto.backup: false)"
    if not state.games:
        return "no games"
    backups = backup_tries(tries)
    last = backups[-1] if backups else None
    failed = (f"; the last try didn't save ({REASONS.get(last.outcome, last.outcome)}, {local(last.started)})"
              if last is not None and last.outcome not in FINE else "")
    required = set(state.required)
    held = sum(1 for g in state.games if required <= g.backups)
    saved = held and f"{held} of {len(state.games)} game(s) saved" + backup_time(backups)
    if last is not None and last.outcome == RUNNING:   # its models save as they finish: some may be in already
        return (f"{saved}; " if saved else "") + f"running since {local(last.started)}"
    games = open_games(state, now)
    if not games:
        if saved:
            return saved
        if all(required <= g.models for g in state.games):
            return "not needed (every game saved)"
        return "none saved" + (failed or " (none ran before the games tipped)")
    lead = f"{saved}; " if saved else ""
    if not backup_games(state, now):
        return saved
    locks = lock_tries(tries)
    if day_ended(locks) or len(locks) >= settings.tries_per_day:
        return lead + "none today (no more automatic tries today)"
    first_tip = min(g.tip for g in games)
    opens = window_opens_at(state.day, first_tip, settings)
    due, note = backup_due(now, state, tries, settings, first_tip, opens)
    if due:
        return lead + "due now" + (f" (the git guard skips it: {guard})" if guard else "") + failed
    if note.startswith("backup from"):
        return lead + note[len("backup "):] + failed
    if note:   # no backup today: its tries are used (and why the last failed), or why it stopped
        return lead + note.replace("no backup today", "none today", 1) + (failed if "tries are used" in note else "")
    return lead + f"none: the lock runs save from {both(opens)}" + failed


def backup_time(backups: list[Try]) -> str:
    """' at 11:01 AM CST': when the newest backup was saved, from the backup tries' end records
    (each model's lock time), or else when the newest backup try that saved started ('' for none)."""
    times = [parse_stamp(v) for t in backups for v in (t.end.get("locked_at") or {}).values()]
    times = [t for t in times if t is not None]
    if times:
        return f" at {local(max(times))}"
    saved = [t for t in backups if (t.end.get("saved") or {})]
    return f" at {local(saved[-1].started)}" if saved else ""


# --- formatting -----------------------------------------------------------------------------

def et(moment: datetime) -> str:
    """'7:30 PM ET'."""
    return moment.astimezone(forecast.EASTERN).strftime("%-I:%M %p ET")


def local(moment: datetime) -> str:
    """'6:30 PM CST': this Mac's own time."""
    return moment.astimezone(LOCAL_ZONE).strftime("%-I:%M %p %Z")


def both(moment: datetime) -> str:
    """'7:30 PM ET (6:30 PM CST)', or just the Eastern time on a Mac set to Eastern time."""
    if moment.astimezone(LOCAL_ZONE).utcoffset() == moment.astimezone(forecast.EASTERN).utcoffset():
        return et(moment)
    return f"{et(moment)} ({local(moment)})"


def day_text(day: date) -> str:
    """'Thu Dec 3'."""
    return day.strftime("%a %b %-d")


def short_date(day) -> str:
    """'Dec 3', for a date or a time (a time is shown by its Eastern date)."""
    if isinstance(day, datetime):
        day = day.astimezone(forecast.EASTERN).date()
    return day.strftime("%b %-d")


def report_text(published: str | None) -> str:
    """'Dec 3, 12:00 AM ET', or 'none' when no report with the day's games is stored."""
    moment = parse_stamp(published)
    if moment is None:
        return "none"
    return f"{short_date(moment)}, {et(moment)}"


def minutes(span: timedelta) -> int:
    return int(span.total_seconds() // 60)


def show_path(path: Path) -> str:
    """A path as status and notices show it: relative to the project, or with ~ for home."""
    return autorun_entry.tidy(str(path))
