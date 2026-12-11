"""What the automatic update has done and will do, in words: `nba auto status`, one line in
`nba status`, a line in `nba today` when something needs a look, and the dashboard's 'auto
update' row (summary).

It only reads: the plist file, data/auto (the heartbeat, runs.jsonl, the run lock) and the
database, opened the way the check opens it (autorun.open_db). The dashboard's summary never
calls launchctl. The command line also asks launchctl (launchd.job_state), which is quick.

The dashboard row, by state (the colour in brackets):
    runs 5:30 PM (plain) · due now (plain) · running since 5:30 PM (plain) · saved 5:31 PM · 3/3 (green)
    retrying 5:45 PM (amber) · missed 1 of 3 (amber) · not saved: run nba update (red)
    not saved: code not committed (red) · no check-in since 2:15 PM (red) · off (dim)
"""

from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime

from nbaforecast import autorun, autorun_entry, forecast, launchd
from nbaforecast.config import PROJECT_ROOT, Config

LAST_GAME_DAYS = 7     # `nba auto status` lists this many recent game days


@dataclass
class View:
    """The automatic update at a glance."""
    state: str                       # 'off', 'on' or 'problem' (installed but not running checks)
    level: str                       # 'plain', 'ok', 'warn', 'bad' or 'dim': the dashboard's colour
    text: str                        # a few words: the dashboard row
    line: str                        # one sentence: `nba status`, `nba today`
    day: str | None = None           # today, Eastern
    games: int = 0
    saved: int = 0                   # today's games saved by every required model
    missed: int = 0                  # today's games that tipped after install without them
    last_check: str | None = None    # the heartbeat
    problems: list[str] = field(default_factory=list)


@dataclass
class Today:
    """What the database and runs.jsonl say about Eastern day D."""
    day: date
    state: autorun.DayState
    open: list
    saved: int
    missed: int
    tries: list
    saved_at: datetime | None
    code_skip: str                   # the git guard's reason, when it skipped D's latest due run


def summary(cfg: Config, now: datetime | None = None, job: launchd.JobState | None = None) -> dict:
    """The dashboard's 'auto update' row. Without `job`, only the plist is read (no launchctl)."""
    return asdict(look(cfg, now, job))


def status_line(cfg: Config, now: datetime | None = None, job: launchd.JobState | None = None) -> str:
    """`nba status`'s line: 'Automatic update: on · Dec 3: 3 of 3 games saved at 5:31 PM CST'."""
    view = look(cfg, now, job)
    if view.state == "off":
        return "Automatic update: off · turn on with nba auto install"
    return f"Automatic update: {view.state} · {view.line}"


def today_line(cfg: Config, now: datetime | None = None, job: launchd.JobState | None = None) -> str | None:
    """`nba today`'s line, only when something needs a look (failing tries, missed games, no
    check for 20 minutes, a job that isn't running): otherwise None."""
    view = look(cfg, now, job)
    if view.state == "off" or view.level not in ("warn", "bad"):
        return None
    return f"Automatic update: {view.line}"


def look(cfg: Config, now: datetime | None = None, job: launchd.JobState | None = None) -> View:
    now = now or forecast.utc_now()
    job = job if job is not None else launchd.plist_state(PROJECT_ROOT)
    if not job.installed:
        return View("off", "dim", "off", "off")
    if job.problem():
        return View("problem", "bad", "not running", job.problem(), problems=[job.problem()])
    p = autorun.paths(cfg)
    records = autorun_entry.read_records(p.runs)
    try:
        today = read_today(cfg, records, now)
    except Exception as error:   # status must never fail on a database it can't read
        return View("on", "bad", "can't read the database", f"can't read the database ({error})",
                    problems=[f"can't read the database ({error})"])
    view = judge(cfg, today, now, autorun.lock_holder(p.lock))
    return checked_in(view, p, records, now)


def read_today(cfg: Config, records: list[dict], now: datetime) -> Today:
    day = forecast.eastern_today(now)
    conn = autorun.open_db(cfg.database)
    try:
        state = autorun.read_day(conn, cfg, day)
        required = ",".join("?" for _ in state.required)
        saved_at = conn.execute(f"SELECT MAX(p.locked_at_utc) FROM predictions p JOIN games g ON g.game_id = "
                                f"p.game_id WHERE g.game_date = ? AND p.model IN ({required})",
                                (day.isoformat(), *state.required)).fetchone()[0]
    finally:
        conn.close()
    installed = installed_at(records)   # with no install record, nothing counts as missed
    done = [g for g in state.games if set(state.required) <= g.models]
    missed = [g for g in state.games if g not in done and g.tip is not None and g.tip <= now
              and installed is not None and g.tip > installed]
    tries = autorun.read_tries(records, day)
    return Today(day, state, autorun.open_games(state, now), len(done), len(missed), tries,
                 autorun.parse_stamp(saved_at), code_skip(records, day, tries))


def installed_at(records: list[dict]) -> datetime | None:
    """When the job was last installed (games before that aren't counted as missed)."""
    times = [autorun.parse_stamp(r.get("at")) for r in records if r.get("event") == "installed"]
    times = [t for t in times if t is not None]
    return max(times) if times else None


def code_skip(records: list[dict], day: date, tries: list) -> str:
    """The git guard's reason when it skipped a run due today after the last try, else ''."""
    last_try = tries[-1].started if tries else None
    for record in reversed(records):
        if record.get("event") != "skip" or record.get("day") != day.isoformat():
            continue
        moment = autorun.parse_stamp(record.get("at"))
        if record.get("reason") == "code_not_committed" and (last_try is None or (moment and moment > last_try)):
            return record.get("detail", "the code isn't committed on main")
        return ""
    return ""


def judge(cfg: Config, t: Today, now: datetime, holder: dict | None) -> View:
    """The day's state, in the order that matters most: a run going on, no games, games still
    to save (stopped, blocked by the git guard, retrying, waiting for the window, due), missed
    games, saved."""
    d = autorun.short_date(t.day)
    facts = dict(day=t.day.isoformat(), games=len(t.state.games), saved=t.saved, missed=t.missed)
    since = autorun.parse_stamp((holder or {}).get("since"))
    if holder is not None and since is not None:
        return View("on", "plain", f"running since {clock(since)}",
                    f"{d}: a run has been going since {autorun.local(since)}", **facts)
    if not t.state.games:
        return View("on", "plain", "no games today", f"{d}: no games today", **facts)
    if t.open:
        return still_open(cfg, t, now, d, facts)
    if t.missed:
        return View("on", "warn", f"missed {t.missed} of {len(t.state.games)}",
                    f"{d}: {t.saved} of {len(t.state.games)} games saved; {t.missed} tipped before they could be",
                    **facts)
    if t.saved and t.saved_at is not None:
        return View("on", "ok", f"saved {clock(t.saved_at)} · {t.saved}/{len(t.state.games)}",
                    f"{d}: {t.saved} of {len(t.state.games)} games saved at {autorun.local(t.saved_at)}", **facts)
    return View("on", "plain", "nothing to save today",
                f"{d}: {len(t.state.games)} game(s), all tipped before the job was installed", **facts)


def still_open(cfg: Config, t: Today, now: datetime, d: str, facts: dict) -> View:
    """Today has games still to save."""
    count = len(t.open)
    first_tip = min(g.tip for g in t.open)
    ended = autorun.day_ended(t.tries)
    if ended or len(t.tries) >= cfg.auto.tries_per_day:
        why = autorun.REASONS[ended] if ended else f"all {cfg.auto.tries_per_day} tries used"
        return View("on", "bad", "not saved: run nba update",
                    f"{d}: {count} game(s) not saved, and no more automatic tries today ({why}): run nba update "
                    f"before {autorun.local(first_tip)}", **facts)
    if t.code_skip:
        return View("on", "bad", "not saved: code not committed",
                    f"{d}: not saved, {t.code_skip}: commit on main or run nba update", **facts)
    if t.tries and t.tries[-1].outcome not in autorun.FINE:
        tips = [g.tip for g in t.open]
        retry = autorun.next_try_at(cfg.auto, t.day, now, t.tries, tips)
        why = autorun.REASONS.get(t.tries[-1].outcome, t.tries[-1].outcome)
        if retry is None:
            return View("on", "bad", "not saved: run nba update",
                        f"{d}: the last try didn't save ({why}), and no automatic try can start in time: run nba "
                        f"update before {autorun.local(first_tip)}", **facts)
        line = f"{d}: the last try didn't save ({why}); next try {autorun.local(retry)}"
        late = autorun.too_late(tips, retry)
        if late:
            line += f", too late for {autorun.late_games(late)}: run nba update before {autorun.local(first_tip)}"
        return View("on", "warn", f"retrying {clock(retry)}", line, **facts)
    if not autorun.in_window(now, t.day, first_tip, cfg.auto):
        opens = autorun.window_opens_at(t.day, first_tip, cfg.auto)
        return View("on", "plain", f"runs {clock(opens)}",
                    f"{d}: {count} game(s) to save; runs from {autorun.both(opens)}", **facts)
    return View("on", "plain", "due now", f"{d}: {count} game(s) to save; the next check runs", **facts)


def checked_in(view: View, p: autorun.AutoPaths, records: list[dict], now: datetime) -> View:
    """Turn the view red when checks have stopped (no heartbeat for 20 minutes, with no run
    going on) or the newest check failed (an error record at or after its heartbeat)."""
    beat = autorun.last_heartbeat(p)
    view = replace(view, last_check=autorun.stamp(beat) if beat else None)
    running = view.text.startswith("running")
    if not running and autorun.checks_stopped(beat, now):
        text = f"no check-in since {clock(beat)}" if beat else "no check-in yet"
        line = (f"no check since {autorun.local(beat)}: the Mac may be asleep or the job stopped (nba auto status)"
                if beat else "no check has run yet (nba auto status)")
        return replace(view, level="bad", text=text, line=line, problems=view.problems + [line])
    error = autorun.last_check_error(records, beat)
    if error:
        line = f"the last check failed: {error}"
        return replace(view, level="bad", text="can't run: see nba auto status", line=line,
                       problems=view.problems + [line])
    return view


def clock(moment: datetime) -> str:
    """'5:30 PM', this Mac's time without the zone (the dashboard's row is narrow)."""
    return moment.astimezone(autorun.LOCAL_ZONE).strftime("%-I:%M %p")


# --- `nba auto status` ----------------------------------------------------------------------

def status_lines(cfg: Config, now: datetime | None = None, job: launchd.JobState | None = None) -> list[str]:
    """Everything `nba auto status` prints, plain text, one line each."""
    now = now or forecast.utc_now()
    job = job if job is not None else launchd.job_state(PROJECT_ROOT)
    view = look(cfg, now, job)
    p = autorun.paths(cfg)
    lines = [first_line(view, job, now)]
    try:
        lines += day_lines(cfg, now, autorun_entry.read_records(p.runs))
    except Exception as error:
        lines.append(f"Can't read the database: {error}")
    problems = view.problems or ([view.line] if view.level in ("warn", "bad") else [])
    guard = guard_problem(job)
    if guard and not any(guard in problem for problem in problems):   # not already named by a skipped run
        problems = problems + [f"the git guard would skip the automatic runs: {guard} (commit on main)"]
    lines.append("Problems: " + ("; ".join(problems) if problems else "none"))
    lines.append(f"Log: {autorun.show_path(p.day_log(forecast.eastern_today(now)))} · "
                 + ("Turn off: nba auto remove" if job.installed else "Turn on: nba auto install"))
    return lines


def guard_problem(job: launchd.JobState) -> str:
    """What the git guard would object to right now ('' for nothing, or when the job is off),
    so `nba auto status` names uncommitted code before the window, not only after a run is
    skipped. Only `nba auto status` asks, since it runs git; the dashboard never does."""
    return autorun.git_check(PROJECT_ROOT) if job.on else ""


def first_line(view: View, job: launchd.JobState, now: datetime) -> str:
    if not job.installed:
        return "Automatic update: off. nba auto install turns it on (macOS)."
    beat = autorun.parse_stamp(view.last_check)
    seen = f"last check {int((now - beat).total_seconds() // 60)} min ago ({autorun.local(beat)})" if beat \
        else "no check yet"
    exit_code = f" · launchd's last exit code {job.last_exit}" if job.last_exit not in (None, 0) else ""
    return f"Automatic update: {view.state} · checks every 15 min · {seen}{exit_code}"


def day_lines(cfg: Config, now: datetime, records: list[dict]) -> list[str]:
    """Today's games, saves and tries, the next game day, and the last 7 game days."""
    today = read_today(cfg, records, now)
    lines = [f"Today, {autorun.day_text(today.day)} (ET): {autorun.games_text(today.state, now)}"]
    if today.saved_at is not None:
        lines.append(f"  Saved: {today.saved} of {len(today.state.games)} at {autorun.local(today.saved_at)}"
                     + (f" · {today.missed} missed" if today.missed else ""))
    lines.append(f"  Tries: {tries_line(today.tries, cfg)}")
    conn = autorun.open_db(cfg.database)
    try:
        lines.append(next_day_line(conn, cfg, today.day, now))
        lines.append("Last game days: " + recent_days(conn, cfg, today.day, installed_at(records)))
    finally:
        conn.close()
    return lines


def tries_line(tries: list, cfg: Config) -> str:
    """'1 of 4 · 5:30 PM CST saved (8 requests, 112 s)'."""
    if not tries:
        return f"none yet (at most {cfg.auto.tries_per_day} a day)"
    parts = []
    for t in tries:
        extra = []
        if t.end.get("requests"):
            extra.append(f"{t.end['requests']} requests")
        if t.end.get("seconds"):
            extra.append(f"{t.end['seconds']:.0f} s")
        shown = f"{autorun.local(t.started)} {t.kind} {t.outcome}" + (f" ({', '.join(extra)})" if extra else "")
        parts.append(shown + (f": {t.detail}" if t.detail and t.outcome not in autorun.FINE else ""))
    return f"{len(tries)} of {cfg.auto.tries_per_day} · " + " · ".join(parts)


def next_day_line(conn, cfg: Config, day: date, now: datetime) -> str:
    """'Next: Fri Dec 4 · 2 games · runs from 6:00 PM ET (5:00 PM CST)'."""
    row = conn.execute("SELECT MIN(game_date) FROM games WHERE game_date > ?", (day.isoformat(),)).fetchone()
    if not row or not row[0]:
        return "Next: no game day stored yet"
    next_day = date.fromisoformat(row[0])
    state = autorun.read_day(conn, cfg, next_day)
    games = autorun.open_games(state, now)
    if not games:
        return f"Next: {autorun.day_text(next_day)} · {len(state.games)} game(s)"
    opens = autorun.window_opens_at(next_day, min(g.tip for g in games), cfg.auto)
    return f"Next: {autorun.day_text(next_day)} · {len(state.games)} game(s) · runs from {autorun.both(opens)}"


def recent_days(conn, cfg: Config, day: date, installed: datetime | None) -> str:
    """'Dec 3 3/3 · Dec 2 0/11 (before install)': games saved by every required model, per day."""
    required = autorun.required_models(cfg)
    rows = conn.execute(f"""
        SELECT g.game_date, COUNT(*),
               SUM((SELECT COUNT(DISTINCT p.model) FROM predictions p WHERE p.game_id = g.game_id
                    AND p.model IN ({",".join("?" for _ in required)})) = ?)
        FROM games g WHERE g.game_date < ? GROUP BY g.game_date ORDER BY g.game_date DESC LIMIT ?""",
                        (*required, len(required), day.isoformat(), LAST_GAME_DAYS)).fetchall()
    if not rows:
        return "none"
    first = installed.astimezone(forecast.EASTERN).date() if installed else None
    shown = [f"{autorun.short_date(date.fromisoformat(d))} {saved or 0}/{games}"
             + (" (before install)" if first is None or date.fromisoformat(d) < first else "")
             for d, games, saved in rows]
    return " · ".join(shown)
