"""What launchd starts every 15 minutes: the first step of the automatic update's check.

launchd runs  <project>/.venv/bin/python -m nbaforecast.autorun_entry run

This module uses only the standard library, so it still runs when the project's own code or
its packages are broken (a syntax error left in a file, a half-finished `uv sync`). In order:

1. it writes the heartbeat, data/auto/last-check, so `nba auto status` can tell the job is alive;
2. it trims data/auto/launchd.log once that passes 1 MB (launchd appends anything the check
   prints there);
3. it imports the real check (autorun.py) and runs it. If the import fails, or the check
   can't even start (config.yaml doesn't load, say), it records the error in
   data/auto/runs.jsonl and sends one notification a day itself, through osascript.

The record file and the notification helpers live here so that step 3 can use them even when
nothing else imports. autorun.py uses the same ones.
"""

import importlib
import json
import os
import pwd
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUTO_DIR = PROJECT_ROOT / "data" / "auto"   # the same folder autorun.paths gives for data/nba.sqlite
RUNS_FILE = "runs.jsonl"                    # one JSON record per line, append-only
HEARTBEAT_FILE = "last-check"
LAUNCHD_LOG = "launchd.log"
LAUNCHD_LOG_LIMIT = 1_000_000               # trim launchd.log once it passes 1 MB...
LAUNCHD_LOG_KEEP = 100_000                  # ...down to its last 100 KB
EASTERN = ZoneInfo("America/New_York")      # notices go out at most once per kind per Eastern day
OSASCRIPT = "/usr/bin/osascript"
NOTICE_TITLE = "NBA forecast"
NOTICE_TIMEOUT = 15                         # seconds; a notification that hangs is given up on
# The title and the text are passed as arguments (argv), never written into the script, so no
# text (an error message, a team name) can change what the script does.
NOTIFY_SCRIPT = ["-e", "on run argv",
                 "-e", "display notification (item 2 of argv) with title (item 1 of argv)",
                 "-e", "end run"]
USAGE = "usage: python -m nbaforecast.autorun_entry run [--dry-run]"


def utc_stamp(moment: datetime) -> str:
    """'2026-12-03T23:30:00Z', the format the schedule and runs.jsonl use."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def eastern_day(moment: datetime) -> str:
    """The Eastern date of `moment`, as '2026-12-03'."""
    return moment.astimezone(EASTERN).date().isoformat()


def touch_heartbeat(auto_dir: Path, now: datetime) -> None:
    """Write the time of this check into data/auto/last-check (creating data/auto)."""
    auto_dir.mkdir(parents=True, exist_ok=True)
    (auto_dir / HEARTBEAT_FILE).write_text(utc_stamp(now) + "\n")


def trim_log(path: Path, limit: int = LAUNCHD_LOG_LIMIT, keep: int = LAUNCHD_LOG_KEEP) -> bool:
    """Cut a log longer than `limit` bytes down to its last `keep` bytes, in place (launchd
    keeps the file open and appends to it). Returns whether it was trimmed."""
    try:
        if path.stat().st_size <= limit:
            return False
        with open(path, "r+b") as log:
            log.seek(-keep, 2)
            tail = log.read()
            log.seek(0)
            log.write(tail)
            log.truncate()
        return True
    except OSError:
        return False


def append_record(path: Path, record: dict) -> None:
    """Add one record to runs.jsonl."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as runs:
        runs.write(json.dumps(record) + "\n")


def read_records(path: Path) -> list[dict]:
    """Every record in runs.jsonl, oldest first. A line that isn't a JSON object (a write cut
    off by a crash) is skipped, so one bad line never stops the job."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    records = []
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def notice_already_sent(records: list[dict], kind: str, day: str) -> bool:
    """Whether a notice of this kind already went out on this Eastern day."""
    return any(r.get("event") == "notice" and r.get("kind") == kind and r.get("day") == day for r in records)


def notify(title: str, text: str) -> bool:
    """Show a macOS notification. Errors and timeouts are ignored: notifications back up
    `nba auto status`, they are never the only record. Returns whether osascript ran."""
    try:
        subprocess.run([OSASCRIPT, *NOTIFY_SCRIPT, title, text], capture_output=True, timeout=NOTICE_TIMEOUT,
                       check=False)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def account_home() -> Path:
    """This user's home folder as the account says, whatever $HOME is set to."""
    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except (KeyError, OSError):
        return Path.home()


def home_folders() -> list[str]:
    """This user's home folder as $HOME says and as the account says. They differ only when
    HOME points elsewhere, as for a test of `nba auto install --dry-run`. Longest first, in
    case one holds the other."""
    return sorted({str(Path.home()), str(account_home())}, key=len, reverse=True)


def tilde(text: str) -> str:
    """`text` with the home folder written as ~."""
    for home in home_folders():
        text = text.replace(home, "~")
    return text


def tidy(text: str) -> str:
    """`text` with paths inside the project written relative to it and the home folder written
    as ~, so a notice, a record or a status line never shows anyone's home folder."""
    return tilde(text.replace(str(PROJECT_ROOT) + "/", ""))


def last_line(error_text: str) -> str:
    """The last non-empty line of a traceback: 'SyntaxError: invalid syntax (forecast.py, line 12)'."""
    lines = [line.strip() for line in error_text.splitlines() if line.strip()]
    return lines[-1] if lines else "unknown error"


def record_failure(auto_dir: Path, where: str, error: str, now: datetime) -> None:
    """Record that the check couldn't start (`where`: 'import', or 'start' when its code
    loaded but it failed before its own error handling, as on a config.yaml that doesn't
    load), and send the day's one 'job' notice. auto.notify isn't read: the settings may be
    what's broken."""
    runs, day, error = auto_dir / RUNS_FILE, eastern_day(now), tidy(error)
    append_record(runs, {"event": "error", "where": where, "day": day, "at": utc_stamp(now), "detail": error})
    if notice_already_sent(read_records(runs), "job", day):
        return
    text = f"The automatic update can't run: {error}. Details: data/auto/{LAUNCHD_LOG}."
    notify(NOTICE_TITLE, text)
    append_record(runs, {"event": "notice", "kind": "job", "day": day, "at": utc_stamp(now), "text": text})


def failed(where: str, auto_dir: Path, dry_run: bool) -> int:
    """The check couldn't start: the whole traceback goes to launchd.log, and (unless this is
    a dry run, which writes nothing) the record and the notice. Returns the exit code, 1."""
    details = traceback.format_exc()
    print(details, file=sys.stderr)
    if not dry_run:
        record_failure(auto_dir, where, last_line(details), datetime.now(timezone.utc))
    return 1


def main(argv: list[str] | None = None, auto_dir: Path | None = None) -> int:
    """Run one check: `run`, or `run --dry-run` to print the decision and change nothing
    (what `nba auto install` runs as its self-test). Returns the exit code."""
    args = sys.argv[1:] if argv is None else list(argv)
    auto_dir = AUTO_DIR if auto_dir is None else auto_dir
    if not args or args[0] != "run" or any(a != "--dry-run" for a in args[1:]):
        print(USAGE, file=sys.stderr)
        return 2
    dry_run = "--dry-run" in args
    if not dry_run:
        touch_heartbeat(auto_dir, datetime.now(timezone.utc))
        trim_log(auto_dir / LAUNCHD_LOG)
    try:
        autorun = importlib.import_module("nbaforecast.autorun")
    except Exception:
        return failed("import", auto_dir, dry_run)
    try:
        return autorun.run_check(dry_run=dry_run)
    except Exception:   # the check catches its own errors; this is what comes before (loading config.yaml)
        return failed("start", auto_dir, dry_run)


if __name__ == "__main__":
    sys.exit(main())
