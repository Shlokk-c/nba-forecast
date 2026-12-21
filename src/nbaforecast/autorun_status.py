"""What the automatic update has done and will do, in words: `nba auto status`, one line in
`nba status`, a line in `nba today` when something needs a look, and the dashboard's 'auto
update' row (summary).

It only reads: the plist file, data/auto (the heartbeat, runs.jsonl, the run lock) and the
database, opened the way the check opens it (autorun.open_db). The dashboard's summary never
calls launchctl. The command line also asks launchctl (launchd.job_state), which is quick.

The dashboard row, by state (the colour in brackets), its times in Eastern time like the rest of the page:
    runs 6:30 PM ET (plain) · due now (plain) · running since 6:30 PM ET (plain) · saved 6:31 PM ET · 3/3 (green)
    retrying 6:45 PM ET (amber) · missed 1 of 3 (amber) · saved 2:55 PM ET · 6/6 · margin2 4/6 (amber)
    saved 7:41 PM ET · 2/3 · backup 1 (amber) · backup saved 12:01 PM ET · 3/3 (amber)
    not saved: run nba update (red) · not saved: code not committed (red) · no check-in since 3:15 PM ET (red)
    in another folder (plain) · off (dim)

Each model's saves are counted. elo and the main model must save every game; the challenger
(margin2) is shown next to them. On Dec 13, 2026 elo and margin saved 6 of 6 at 1:55 PM CST,
but margin2 saved only 4, at 2:37 PM CST: 2 games had tipped by then. Its 4 came 42 minutes
after margin's, but in the same run (the Mac slept in it), so the head-to-head compares them.
That day reads amber.

The backup save (autorun's 'backup' runs, from 12:00 PM ET) is shown apart. Only the lock runs
and refreshes are tries here: a backup that failed never makes the day read 'retrying' or 'not
saved', and a backup the git guard skipped never turns it red. A game that tipped without a
regular save from elo and the main model, but that the backup holds, isn't missed: it is graded
on the backup (forecast.prediction_log), and the day reads amber: 'saved 7:41 PM ET · 2/3 ·
backup 1' when the regular save got the others, 'backup saved 12:01 PM ET · 3/3' when it got none
(Dec 17, 2026, 0 of 3 saved, had a noon backup run).

The job is one per Mac, whichever copy (checkout) of the project installed it. In a copy it
doesn't run, the status names the copy it runs and says nothing needs doing here. It never
suggests installing or removing the job there: either would act on that one job.
"""

import plistlib
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from nbaforecast import autorun, autorun_entry, forecast, launchd
from nbaforecast.config import PROJECT_ROOT, Config

LAST_GAME_DAYS = 7               # `nba auto status` lists this many recent game days
SLEPT = timedelta(minutes=5)     # a try that ended this much later than its own clock says slept on the way
ASLEEP = "the Mac slept through saving"
AWAKE_TIP = ("Keep the Mac awake with the lid open, ideally plugged in, from when saving starts until it "
             "finishes.")


@dataclass
class View:
    """The automatic update at a glance."""
    state: str                       # 'off', 'on', 'problem' (installed but not running checks) or
                                     # 'elsewhere' (it runs another copy of the project)
    level: str                       # 'plain', 'ok', 'warn', 'bad' or 'dim': the dashboard's colour
    text: str                        # a few words: the dashboard row
    line: str                        # one sentence: `nba status`, `nba today`
    day: str | None = None           # today, Eastern
    games: int = 0
    saved: int = 0                   # today's games saved by every required model
    missed: int = 0                  # today's games that tipped after install without them, even in the backup
    backed: int = 0                  # ...without them, but held by the backup save: graded on it, not missed
    last_check: str | None = None    # the heartbeat
    problems: list[str] = field(default_factory=list)
    folder: str | None = None        # the copy the job runs, when it isn't this one ('~/Projects/NBA Model')


@dataclass(frozen=True)
class Challenger:
    """The challenger on day D (margin2; margin after a switch), next to elo and the main model.
    lacking, tipped and apart count only games that tipped after the job was installed, as
    missed games do: before that, no run of the job saved anything."""
    model: str
    main: str                        # the model the head-to-head compares it with
    saved: int                       # D's games it saved
    saved_at: datetime | None        # its newest save on D
    lacking: int = 0                 # games elo and the main model saved and it didn't
    tipped: int = 0                  # ...of which had tipped by its newest save
    apart: int = 0                   # games it and the main model saved in different runs (more than
                                     # SAME_RUN_MINUTES apart, not in one automatic run), which the
                                     # head-to-head leaves out
    later: bool = True               # it saved those after the main model (the usual way round)
    backed: int = 0                  # of `lacking`, games its own backup holds: graded on it, still
                                     # out of the head-to-head (a backup never pairs with a regular save)
    ungraded: int = 0                # games that tipped graded for elo and the main model on their backups
                                     # (no regular save), of which it has no forecast at all

    @property
    def short(self) -> bool:
        return bool(self.lacking or self.apart or self.ungraded)


@dataclass
class Today:
    """What the database and runs.jsonl say about Eastern day D."""
    day: date
    state: autorun.DayState
    open: list
    saved: int
    missed: int                      # tipped after install with no forecast (regular or backup) from a required model
    tries: list                      # every try, backups too (autorun.lock_tries leaves them out)
    saved_at: datetime | None
    code_skip: str                   # the git guard's reason, when it skipped D's latest due run
    saves: list = field(default_factory=list)   # (model, D's games it saved, its newest save): elo, the main
                                                # model, then the challenger unless it's turned off
    challenger: Challenger | None = None        # None when it's turned off
    backed: int = 0                  # tipped after install without a regular save from every required model,
                                     # but each has a regular or a backup forecast: graded on the backup, not missed
    backup_at: datetime | None = None           # the newest backup save among those games


def summary(cfg: Config, now: datetime | None = None, job: launchd.JobState | None = None) -> dict:
    """The dashboard's 'auto update' row. Without `job`, only the plist is read (no launchctl)."""
    return asdict(look(cfg, now, job))


def status_line(cfg: Config, now: datetime | None = None, job: launchd.JobState | None = None) -> str:
    """`nba status`'s line: 'Automatic update: on · Dec 3: 3 of 3 games saved at 5:31 PM CST'."""
    view = look(cfg, now, job)
    if view.state == "off":
        return "Automatic update: off · turn on with nba auto install"
    if view.state == "elsewhere":
        return f"Automatic update: {view.line}"
    return f"Automatic update: {view.state} · {view.line}"


def today_line(cfg: Config, now: datetime | None = None, job: launchd.JobState | None = None) -> str | None:
    """`nba today`'s line, only when something needs a look (failing tries, missed games, a
    challenger that fell short, no check for 20 minutes, a job that isn't running): otherwise None."""
    view = look(cfg, now, job)
    if view.state == "off" or view.level not in ("warn", "bad"):
        return None
    return f"Automatic update: {view.line}"


def look(cfg: Config, now: datetime | None = None, job: launchd.JobState | None = None) -> View:
    now = now or forecast.utc_now()
    job = job if job is not None else launchd.plist_state(PROJECT_ROOT)
    if not job.installed:
        return View("off", "dim", "off", "off")
    if not job.points_here:
        return elsewhere(job)
    if job.problem():
        return View("problem", "bad", "not running", job.problem(), problems=[job.problem()])
    p = autorun.paths(cfg)
    records = autorun_entry.read_records(p.runs)
    holder = autorun.lock_holder(p.lock)
    try:
        today = read_today(cfg, records, now, holder)
    except Exception as error:   # status must never fail on a database it can't read
        return View("on", "bad", "can't read the database", f"can't read the database ({error})",
                    problems=[f"can't read the database ({error})"])
    view = judge(cfg, today, now, holder)
    return checked_in(view, p, records, now)


# --- a job installed from another copy of the project -----------------------------------------

def elsewhere(job: launchd.JobState) -> View:
    """The installed job runs another copy of the project (a second checkout, say), so this
    copy's database and records aren't the job's and nothing needs doing here. It is still a
    problem when that copy can't run: its folder or its .venv/bin/python is gone, or the plist
    can't be read. No line says to install or remove the job here: there is one job per Mac, so
    either would act on the other copy's job (and a copy off main would have every run skipped)."""
    folder = job_folder()
    if folder is None:
        return trouble("the installed job's plist doesn't name a copy of this project to run: reinstall it "
                       "(nba auto install) from the copy that should run it")
    shown = autorun_entry.tilde(str(folder))
    if not folder.exists():
        return trouble(f"the installed job runs the copy in {shown}, which is gone: reinstall it (nba auto install) "
                       "from the copy that should run it", shown)
    if not Path(launchd.program_arguments(folder)[0]).exists():
        return trouble(f"the installed job runs the copy in {shown}, which has no .venv/bin/python: run uv sync "
                       "there", shown)
    line = f"the job runs the copy in {shown}, not this one; nothing needs doing here"
    if job.loaded is False or job.disabled:   # what launchctl says (only the command line asks it)
        line += " (but launchd isn't running it: nba auto status there says why)"
        return View("elsewhere", "warn", "in another folder", line, problems=[line], folder=shown)
    return View("elsewhere", "plain", "in another folder", line, folder=shown)


def trouble(problem: str, folder: str | None = None) -> View:
    return View("problem", "bad", "not running", problem, problems=[problem], folder=folder)


def job_folder() -> Path | None:
    """The copy of the project the installed job runs, read from its plist's ProgramArguments
    ('<folder>/.venv/bin/python -m nbaforecast.autorun_entry run', as launchd.program_arguments
    writes them), or None when the plist can't be read or runs anything else."""
    try:
        program = plistlib.loads(launchd.plist_path().read_bytes())["ProgramArguments"]
        folder = Path(program[0]).parents[2]
    except Exception:   # status must never fail on a plist it can't read
        return None
    return folder if program == launchd.program_arguments(folder) else None


# --- today ----------------------------------------------------------------------------------

def read_today(cfg: Config, records: list[dict], now: datetime, holder: dict | None = None) -> Today:
    """Today (Eastern) from the database and runs.jsonl. With `holder`, the run lock's holder
    (autorun.lock_holder), a try still going reads 'running', not cut off (autorun.read_tries)."""
    day = forecast.eastern_today(now)
    conn = autorun.open_db(cfg.database)
    try:
        state = autorun.read_day(conn, cfg, day)
        locks = read_locks(conn, day)
        # The check's connection runs no schema script: a database no write has opened since the
        # backup table was added has none, and so no backups.
        backup_locks = read_locks(conn, day, forecast.BACKUP_TABLE) if forecast.has_backup_table(conn) else {}
    finally:
        conn.close()
    installed = installed_at(records)   # with no install record, nothing counts as missed
    required = set(state.required)
    done = [g for g in state.games if required <= g.models]
    tipped = [g for g in state.games if g not in done and g.tip is not None and g.tip <= now
              and installed is not None and g.tip > installed]
    backed = [g for g in tipped if required <= g.models | g.backups]   # graded on the backup (prediction_log)
    missed = [g for g in tipped if g not in backed]
    backup_at = max((backup_locks[m][g.game_id] for g in backed for m in state.required
                     if g.game_id in backup_locks.get(m, {})), default=None)
    tries = autorun.read_tries(records, day, holder)
    saved_at = max((t for model in state.required for t in locks.get(model, {}).values()), default=None)
    challenger = challenger_on(cfg, state, locks, installed, autorun.run_intervals(records), now)
    shown = dict.fromkeys([*state.required, *([challenger.model] if challenger else [])])
    saves = [(m, len(locks.get(m, {})), max(locks.get(m, {}).values(), default=None)) for m in shown]
    return Today(day, state, autorun.open_games(state, now), len(done), len(missed), tries, saved_at,
                 code_skip(records, day, tries), saves, challenger, len(backed), backup_at)


def read_locks(conn, day: date, table: str = forecast.LOG_TABLE) -> dict[str, dict[str, datetime]]:
    """When each model saved each of D's games: model -> game id -> lock time, from the prediction
    log, or from the backup save's table (forecast.BACKUP_TABLE: the caller checks it exists). D's
    games are matched by game id, as autorun.read_day matches them."""
    locks = {}
    for game_id, model, locked in conn.execute(f"SELECT p.game_id, p.model, p.locked_at_utc FROM {table} p "
                                               "JOIN games g ON g.game_id = p.game_id WHERE g.game_date = ?",
                                               (day.isoformat(),)):
        moment = autorun.parse_stamp(locked)
        if moment is not None:
            locks.setdefault(model, {})[game_id] = moment
    return locks


def challenger_name(cfg: Config) -> str | None:
    """The model compared with the main one (margin2; margin after a switch), or None when it's
    margin2 turned off in config.yaml: the owner's choice, never shown as falling short (the
    rule of autorun.saved_warning)."""
    model = forecast.challenger_model(cfg)
    return None if model == forecast.CHALLENGER and not cfg.margin2.enabled else model


def challenger_on(cfg: Config, state: autorun.DayState, locks: dict, installed: datetime | None,
                  runs=(), now: datetime | None = None) -> Challenger | None:
    """The challenger's saves on D next to elo's and the main model's (None when it's turned off).
    The same-run test is the head-to-head's (forecast.same_run), game by game: within 15 minutes,
    or both inside one of `runs`, the automatic runs' (start, end) times. With `now`, the games
    that tipped graded for the others on their backups and that it has no forecast of are counted
    too (`ungraded`), so today agrees with Last game days."""
    model = challenger_name(cfg)
    if model is None:
        return None
    own, main = locks.get(model, {}), locks.get(cfg.main_model, {})
    newest = max(own.values(), default=None)
    counted = [g for g in state.games if set(state.required) <= g.models and g.tip is not None
               and installed is not None and g.tip > installed]
    lacking = [g for g in counted if model not in g.models]
    backed = [g for g in lacking if model in g.backups]
    ungraded = [] if now is None else [g for g in state.games if g.tip is not None and installed is not None
                                       and installed < g.tip <= now and not set(state.required) <= g.models
                                       and set(state.required) <= g.models | g.backups
                                       and model not in g.models | g.backups]
    tipped = [g for g in lacking if newest is not None and g.tip <= newest]
    pairs = [(main[g.game_id], own[g.game_id]) for g in counted if g.game_id in own and g.game_id in main]
    same = forecast.same_run(pd.Series([a for a, _ in pairs], dtype="datetime64[ns, UTC]"),
                             pd.Series([b for _, b in pairs], dtype="datetime64[ns, UTC]"), runs)
    apart = [b - a for (a, b), together in zip(pairs, same) if not together]
    later = max(apart, key=abs) > timedelta(0) if apart else True
    return Challenger(model, cfg.main_model, len(own), newest, len(lacking), len(tipped), len(apart), later,
                      len(backed), len(ungraded))


def installed_at(records: list[dict]) -> datetime | None:
    """When the job was last installed (games before that aren't counted as missed)."""
    times = [autorun.parse_stamp(r.get("at")) for r in records if r.get("event") == "installed"]
    times = [t for t in times if t is not None]
    return max(times) if times else None


def code_skip(records: list[dict], day: date, tries: list) -> str:
    """The git guard's reason when it skipped a lock run or refresh due today after the last try,
    else ''. A skipped backup doesn't count (the lock runs may still save the day), but a backup
    that ran clears an earlier skip: it started only once the git guard passed."""
    last_try = tries[-1].started if tries else None
    for record in reversed(records):
        if record.get("event") != "skip" or record.get("day") != day.isoformat() or record.get("kind") == autorun.BACKUP:
            continue
        moment = autorun.parse_stamp(record.get("at"))
        if record.get("reason") == "code_not_committed" and (last_try is None or (moment and moment > last_try)):
            return record.get("detail", "the code isn't committed on main")
        return ""
    return ""


def judge(cfg: Config, t: Today, now: datetime, holder: dict | None) -> View:
    """The day's state, in the order that matters most: a run going on, no games, games still
    to save (stopped, blocked by the git guard, retrying, waiting for the window, due), missed
    games, games graded on the backup, saved (amber when the challenger fell short: after the
    others, so it never hides them)."""
    d = autorun.short_date(t.day)
    facts = dict(day=t.day.isoformat(), games=len(t.state.games), saved=t.saved, missed=t.missed, backed=t.backed)
    since = autorun.parse_stamp((holder or {}).get("since"))
    if holder is not None and since is not None:
        return View("on", "plain", f"running since {clock(since)}",
                    f"{d}: a run has been going since {autorun.local(since)}", **facts)
    if not t.state.games:
        return View("on", "plain", "no games today", f"{d}: no games today", **facts)
    if t.open:
        return still_open(cfg, t, now, d, facts)
    if t.missed:
        asleep = " (the Mac slept during the run)" if any(slept(x) for x in t.tries if x.kind == "lock") else ""
        others = f"; {t.backed} other{'s are' if t.backed > 1 else ' is'} graded on the backup" if t.backed else ""
        return View("on", "warn", f"missed {t.missed} of {len(t.state.games)}",
                    f"{d}: {t.saved} of {len(t.state.games)} games saved; {t.missed} tipped before they could be"
                    + asleep + others, **facts)
    if t.backed:
        return backed_view(t, d, facts)
    if t.saved and t.saved_at is not None:
        games = len(t.state.games)
        text = f"saved {clock(t.saved_at)} · {t.saved}/{games}"
        line = f"{d}: {t.saved} of {games} games saved at {autorun.local(t.saved_at)}"
        if t.challenger is not None and t.challenger.short:
            return View("on", "warn", f"{text} · {challenger_text(t.challenger, games)}",
                        line + challenger_line(t.challenger, games), **facts)
        return View("on", "ok", text, line, **facts)
    return View("on", "plain", "nothing to save today",
                f"{d}: {len(t.state.games)} game(s), all tipped before the job was installed", **facts)


def backed_view(t: Today, d: str, facts: dict) -> View:
    """No game missed, but some tipped before the regular save and are graded on the backup saved
    earlier that day: amber, since the regular save didn't happen for them (the Mac asleep, most
    often). With a regular save for the rest:
        saved 7:41 PM ET · 2/3 · backup 1
        Dec 3: 2 of 3 games saved at 6:41 PM CST; 1 tipped before the regular save and is graded on the backup
    and with none (Dec 17, 2026, had the noon backup run):
        backup saved 12:01 PM ET · 3/3
        Dec 17: 0 of 3 games saved; 3 tipped before the regular save and are graded on the backup saved at
            11:01 AM CST
    The challenger's shortfall follows, as on a saved day."""
    games = len(t.state.games)
    graded = f"{t.backed} tipped before the regular save and {'are' if t.backed > 1 else 'is'} graded on the backup"
    if t.saved and t.saved_at is not None:
        text = f"saved {clock(t.saved_at)} · {t.saved}/{games} · backup {t.backed}"
        line = f"{d}: {t.saved} of {games} games saved at {autorun.local(t.saved_at)}; {graded}"
    else:
        text = "backup saved" + (f" {clock(t.backup_at)}" if t.backup_at else "") + f" · {t.backed}/{games}"
        line = (f"{d}: {t.saved} of {games} games saved; {graded}"
                + (f" saved at {autorun.local(t.backup_at)}" if t.backup_at else ""))
    if t.challenger is not None and t.challenger.short:
        text += f" · {challenger_text(t.challenger, games)}"
        line += challenger_line(t.challenger, games)
    return View("on", "warn", text, line, **facts)


def challenger_text(ch: Challenger, games: int) -> str:
    """The end of the dashboard row: 'margin2 4/6', or 'margin2 late' when it saved every game
    but too long after the main model for the head-to-head."""
    if ch.lacking or ch.ungraded:
        return f"{ch.model} {ch.saved}/{games}"
    return f"{ch.model if ch.later else ch.main} late"


def challenger_line(ch: Challenger, games: int) -> str:
    """'; margin2 saved 4 of 6 at 2:37 PM CST (2 tipped before it saved), in another run, more than
    15 min after margin, so those 4 are left out of the head-to-head'. (Dec 13, 2026's 4 were saved in
    the same run as margin's, so they count.) When its own backup holds games the main model saved
    and it didn't, the line ends '; its backup has the game margin saved and it didn't, so it is still
    graded' (Dec 20, 2026: elo and margin saved 9 of 10 and margin2 8, and the noon backup had the game
    margin2 lacked). A game graded for the others on their backups that it has no forecast of at all
    ends it with '; it has no forecast of the game graded on the others' backup'."""
    line = (f"; {ch.model} saved {ch.saved} of {games} at {autorun.local(ch.saved_at)}" if ch.saved_at
            else f"; {ch.model} saved none")
    if ch.tipped:
        line += f" ({ch.tipped} tipped before it saved)"
    if ch.apart:
        when = f"in another run, more than {forecast.SAME_RUN_MINUTES} min {'after' if ch.later else 'before'} {ch.main}"
        if ch.apart == ch.saved:
            line += f", {when}, so {'it is' if ch.apart == 1 else f'those {ch.apart} are'} left out of the head-to-head"
        else:
            line += f"; {ch.apart} of them {when}, so left out of the head-to-head"
    which = "the game" if ch.lacking == 1 else f"the {ch.lacking} games"
    if ch.backed and ch.backed == ch.lacking:
        line += f"; its backup has {which} {ch.main} saved and it didn't, so " \
                + ("it is" if ch.backed == 1 else "they are") + " still graded"
    elif ch.backed:
        line += (f"; its backup has {ch.backed} of {which} {ch.main} saved and it didn't, so "
                 + ("that one is" if ch.backed == 1 else "those are") + " still graded")
    if ch.ungraded:
        line += "; it has no forecast of " + ("the game" if ch.ungraded == 1 else f"the {ch.ungraded} games") \
                + " graded on the others' backup"
    return line


def still_open(cfg: Config, t: Today, now: datetime, d: str, facts: dict) -> View:
    """Today has games still to save. Only the lock runs and refreshes count here, as in
    autorun.decide: a backup save has tries of its own and never ends the day, so one that failed
    never makes the day read 'not saved' or 'retrying' (the Backup line of `nba auto status` says
    how it went). It counts only for the 10 minutes before the next try (next_try_at)."""
    count = len(t.open)
    first_tip = min(g.tip for g in t.open)
    locks = autorun.lock_tries(t.tries)
    ended = autorun.day_ended(locks)
    if ended or len(locks) >= cfg.auto.tries_per_day:
        why = autorun.REASONS[ended] if ended else f"all {cfg.auto.tries_per_day} tries used"
        return View("on", "bad", "not saved: run nba update",
                    f"{d}: {count} game(s) not saved, and no more automatic tries today ({why}): run nba update "
                    f"before {autorun.local(first_tip)}", **facts)
    if t.code_skip:
        return View("on", "bad", "not saved: code not committed",
                    f"{d}: not saved, {t.code_skip}: commit on main or run nba update", **facts)
    if locks and locks[-1].outcome not in autorun.FINE:
        tips = [g.tip for g in t.open]
        retry = autorun.next_try_at(cfg.auto, t.day, now, t.tries, tips)
        why = autorun.REASONS.get(locks[-1].outcome, locks[-1].outcome)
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
    """'6:30 PM ET', for the dashboard's row: in Eastern time, like every other time on the page
    (the tip-offs and the locked badges). The row's tooltip and the command line give this Mac's."""
    return autorun.et(moment)


# --- `nba auto status` ----------------------------------------------------------------------

def status_lines(cfg: Config, now: datetime | None = None, job: launchd.JobState | None = None) -> list[str]:
    """Everything `nba auto status` prints, plain text, one line each."""
    now = now or forecast.utc_now()
    job = job if job is not None else launchd.job_state(PROJECT_ROOT)
    view = look(cfg, now, job)
    if view.state == "elsewhere":   # this copy's database and records aren't the job's: nothing to list
        return [f"Automatic update: {view.line}", f"nba auto status in {view.folder} shows the job's runs and saves"]
    if job.installed and not job.points_here:   # nor when the copy it runs can't run, or its plist can't be read
        return [f"Automatic update: {view.state} · {view.line}"]   # the problem, which says what fixes it
    p = autorun.paths(cfg)
    lines = [first_line(view, job, now)]
    guard = guard_problem(job)
    try:
        lines += day_lines(cfg, now, autorun_entry.read_records(p.runs), guard)
    except Exception as error:
        lines.append(f"Can't read the database: {error}")
    problems = view.problems or ([view.line] if view.level in ("warn", "bad") else [])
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


def day_lines(cfg: Config, now: datetime, records: list[dict], guard: str = "") -> list[str]:
    """Today's games, each model's saves, the backup save and the tries, the next game day, and the
    last 7 game days. On a day with games the Backup line (autorun.backup_text) always shows:
    'Backup: from 12:00 PM ET (11:00 AM CST)', 'Backup: 3 of 3 game(s) saved at 11:00 AM
    CST', 'Backup: running since 11:00 AM CST', 'Backup: off (auto.backup: false)'. A try still
    going (the run lock's holder) reads 'running' on the Backup and Tries lines, not cut off. `guard`
    is what the git guard objects to now (guard_problem), named on a backup that is due."""
    today = read_today(cfg, records, now, autorun.lock_holder(autorun.paths(cfg).lock))
    lines = [f"Today, {autorun.day_text(today.day)} (ET): {autorun.games_text(today.state, now)}"]
    if today.saved_at is not None:
        lines.append(f"  Saved: {saves_text(today.saves, len(today.state.games))}"
                     + (f" · {today.missed} missed" if today.missed else "")
                     + (f" · {today.backed} graded on the backup" if today.backed else ""))
    if today.state.games:
        lines.append(f"  Backup: {autorun.backup_text(today.state, today.tries, cfg.auto, now, guard)}")
    lines.append(f"  Tries: {tries_line(today.tries, cfg)}")
    conn = autorun.open_db(cfg.database)
    try:
        lines.append(next_day_line(conn, cfg, today.day, now))
        days, why = game_days(conn, cfg, today.day, installed_at(records), records)
        lines += [days] + ([why] if why else [])
    finally:
        conn.close()
    return lines


def saves_text(saves: list, games: int) -> str:
    """'elo and margin 6 of 6 at 1:55 PM CST · margin2 4 of 6 at 2:37 PM CST': each model's saves
    in the models' order, naming together the models that saved as many games, newest in the same
    minute ('elo, margin and margin2 3 of 3 at 5:31 PM CST' on a normal day)."""
    groups = {}
    for model, count, newest in saves:
        shown = f"{count} of {games}" + (f" at {autorun.local(newest)}" if newest else "")
        groups.setdefault(shown, []).append(model)
    return " · ".join(f"{names(models)} {shown}" for shown, models in groups.items())


def names(models: list[str]) -> str:
    """'elo', 'elo and margin', 'elo, margin and margin2'."""
    return models[0] if len(models) == 1 else ", ".join(models[:-1]) + " and " + models[-1]


def tries_line(tries: list, cfg: Config) -> str:
    """'1 of 4 · 5:30 PM CST lock saved (8 requests, 112 s)': the lock runs and refreshes, the tries
    the 4 a day count (the Backup line has the backup save's)."""
    tries = autorun.lock_tries(tries)
    if not tries:
        return f"none yet (at most {cfg.auto.tries_per_day} a day)"
    parts = []
    for t in tries:
        extra = []
        if t.end.get("requests"):
            extra.append(f"{t.end['requests']} requests")
        if t.end.get("seconds"):
            extra.append(work_text(t))
        shown = f"{autorun.local(t.started)} {t.kind} {t.outcome}" + (f" ({', '.join(extra)})" if extra else "")
        parts.append(shown + (f": {t.detail}" if t.detail and t.outcome not in autorun.FINE else ""))
    return f"{len(tries)} of {cfg.auto.tries_per_day} · " + " · ".join(parts)


def work_text(t: autorun.Try) -> str:
    """'112 s': how long the try ran by its own clock (time.monotonic), which stops while the Mac
    sleeps. When its end came more than SLEPT later than that, the Mac slept during it: on Dec 13,
    2026, '66 s of work over 1 h 8 min: the Mac slept' (started 1:29 PM CST, ended 2:37 PM CST)."""
    seconds = t.end["seconds"]
    ended = autorun.parse_stamp(t.end.get("at"))
    if ended is None or ended - t.started - timedelta(seconds=seconds) <= SLEPT:
        return f"{seconds:.0f} s"
    return f"{seconds:.0f} s of work over {span_text(ended - t.started)}: the Mac slept"


def span_text(span: timedelta) -> str:
    """'68 min', '1 h 56 min' or '2 h', rounded down to the minute."""
    total = autorun.minutes(span)
    if total < 60:
        return f"{total} min"
    return f"{total // 60} h" + (f" {total % 60} min" if total % 60 else "")


def next_day_line(conn, cfg: Config, day: date, now: datetime) -> str:
    """'Next: Fri Dec 4 · 2 game(s) · backup from 12:00 PM ET (11:00 AM CST) · runs from 6:00 PM ET
    (5:00 PM CST)'. The day is read as its own checks will read it, from its midnight ET, so a game
    at the NBA's 12:00 AM ET placeholder time counts as tipped. The backup's start comes from
    autorun.backup_due, so it is left out when the backup is off or can't run that day (within 30
    minutes of the window: a first tip at 9:30 AM ET or earlier)."""
    row = conn.execute("SELECT MIN(game_date) FROM games WHERE game_date > ?", (day.isoformat(),)).fetchone()
    if not row or not row[0]:
        return "Next: no game day stored yet"
    next_day = date.fromisoformat(row[0])
    state = autorun.read_day(conn, cfg, next_day)
    moment = max(now, autorun.at_hour_et(next_day, 0))
    games = autorun.open_games(state, moment)
    if not games:
        return f"Next: {autorun.day_text(next_day)} · {len(state.games)} game(s)"
    first_tip = min(g.tip for g in games)
    opens = autorun.window_opens_at(next_day, first_tip, cfg.auto)
    _, note = autorun.backup_due(moment, state, [], cfg.auto, first_tip, opens)
    backup = f" · {note}" if note.startswith("backup from") else ""
    return (f"Next: {autorun.day_text(next_day)} · {len(state.games)} game(s){backup} · runs from "
            f"{autorun.both(opens)}")


def recent_days(conn, cfg: Config, day: date, installed: datetime | None, records: list[dict] = ()) -> str:
    """'Last game days: Dec 13 6/6 (margin2 4/6) · Dec 12 7/8 · before install: Dec 10 0/13, Dec 8 0/2':
    per game day, the games graded for every required model (game_days), plus the challenger's
    count on a day it has fewer graded (its own backups count for it), or how many it needed the
    backup for when that's more than the others did. The days before the install come last."""
    return game_days(conn, cfg, day, installed, records)[0]


def game_days(conn, cfg: Config, day: date, installed: datetime | None, records: list[dict]) -> tuple[str, str]:
    """recent_days's line, with a day that missed games after the install marked '(Mac asleep)'
    when its lock runs slept ('Dec 17 0/3 (Mac asleep)'), and a second line saying why those days
    missed games and what helps ('' when none did). A past miss is never a Problem: nothing can
    be done about it now.

    A day's count is its games with a forecast from every required model, the regular save's or
    the backup save's: the games graded (forecast.prediction_log). A day the backup filled in says
    how many ('Dec 17 3/3 (3 from the backup)'), and missed games only when neither save has them.
    The challenger is counted the same way, on its own saves and backups: it is named when it has
    fewer games graded than the required models ('margin2 4/6', missed), or when it has as many but
    needed the backup for more of them ('margin2 2 from the backup'). A day the backup filled in after its lock
    runs slept says so, but isn't missed: Dec 20, 2026 reads 'Dec 20 10/10 (1 from the backup,
    margin2 2 from the backup, Mac asleep)'."""
    challenger = challenger_name(cfg)
    days = [date.fromisoformat(d) for (d,) in conn.execute(
        "SELECT DISTINCT game_date FROM games WHERE game_date < ? ORDER BY game_date DESC LIMIT ?",
        (day.isoformat(), LAST_GAME_DAYS))]
    if not days:
        return "Last game days: none", ""
    first = installed.astimezone(forecast.EASTERN).date() if installed else None
    after, before, missed = [], [], {}
    for game_day in days:
        state = autorun.read_day(conn, cfg, game_day)   # by game id; no backups in a database without their table
        required, games = set(state.required), len(state.games)
        saved = sum(1 for g in state.games if required <= g.models)
        graded = sum(1 for g in state.games if required <= g.models | g.backups)
        theirs_saved = sum(1 for g in state.games if challenger in g.models)
        theirs = sum(1 for g in state.games if challenger in g.models | g.backups)   # its own backup counts for it
        short = challenger is not None and theirs < graded
        notes = [f"{graded - saved} from the backup"] if graded > saved else []
        if short:
            notes += [f"{challenger} {theirs}/{games}"]
        elif challenger is not None and theirs == graded and theirs - theirs_saved > graded - saved:   # on as
            # many games as the others, but it needed the backup for more of them
            notes += [f"{challenger} {theirs - theirs_saved} from the backup"]
        backed = graded > saved or (challenger is not None and theirs > theirs_saved)
        counted = first is not None and game_day >= first
        if counted and (graded < games or short or backed):
            why = missed_why(autorun.read_tries(records, game_day))
            notes += ["Mac asleep"] if why == ASLEEP else []
            if graded < games or short:   # a game no save has: missed (a backed one is graded)
                missed.setdefault(why, []).append(autorun.short_date(game_day))
        shown = f"{autorun.short_date(game_day)} {graded}/{games}" + (f" ({', '.join(notes)})" if notes else "")
        (after if counted else before).append(shown)
    if not after:
        return "Last game days (before install): " + " · ".join(before), ""
    line = "Last game days: " + " · ".join(after) + (" · before install: " + ", ".join(before) if before else "")
    if not missed:
        return line, ""
    why = " · ".join(f"{', '.join(days)}: {reason}" for reason, days in missed.items())
    helps = f" {AWAKE_TIP}" if {ASLEEP, NO_RUN, NO_LOCK_RUN} & set(missed) else ""
    return line, f"  Missed games: {why}.{helps}"


NO_RUN = "no run started before the games tipped"
NO_LOCK_RUN = "no lock run started before the games tipped, and the backup didn't save them"


def missed_why(tries: list) -> str:
    """Why a past game day missed games, from its tries: a lock run that slept (the Mac asleep),
    no lock run at all (no run of any kind, or only backups that didn't save the games), or the
    last lock run's reason when it didn't go as it should."""
    locks = [t for t in tries if t.kind == "lock"]
    if any(slept(t) for t in locks):
        return ASLEEP
    if not locks:
        return NO_LOCK_RUN if autorun.backup_tries(tries) else NO_RUN
    failed = [t for t in locks if t.outcome not in autorun.FINE]
    return autorun.REASONS.get(failed[-1].outcome, failed[-1].outcome) if failed else "no run saved them in time"


def slept(t: autorun.Try) -> int:
    """How many whole minutes the Mac slept during a try: its end record's 'slept', or, for a
    record from before that was kept, an estimate (end time minus start time minus 'seconds',
    the try's own clock, which stops while the Mac sleeps). 0 for a try with no end record."""
    if "slept" in t.end:
        return int(t.end.get("slept") or 0)
    ended, seconds = autorun.parse_stamp(t.end.get("at")), t.end.get("seconds")
    if ended is None or not isinstance(seconds, (int, float)):
        return 0
    return max(0, autorun.minutes(ended - t.started - timedelta(seconds=seconds)))
