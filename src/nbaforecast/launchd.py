"""The launchd job that starts the automatic update's check every 15 minutes (macOS).

`nba auto install` writes one LaunchAgent, ~/Library/LaunchAgents/local.nbaforecast.update.plist,
and loads it; `nba auto remove` unloads it and deletes the file. The plist is built from the
project's own folder at install time, so the code holds no path, only the label. It says:

    ProgramArguments        <project>/.venv/bin/python -m nbaforecast.autorun_entry run
    StartCalendarInterval   minutes 0, 15, 30 and 45 of every hour
    RunAtLoad               one check at login, and one right after install
    Nice                    15 (low priority)
    StandardOutPath         <project>/data/auto/launchd.log (StandardErrorPath too)

Every launchctl call goes through run_command and the plist folder comes from
launch_agents_dir, which the tests replace: the test suite never loads a job.
"""

import os
import platform
import plistlib
import re
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path

from nbaforecast import autorun_entry

LABEL = "local.nbaforecast.update"
CHECK_MINUTES = (0, 15, 30, 45)
NICE = 15
LAUNCHCTL = "/bin/launchctl"
PLUTIL = "/usr/bin/plutil"
ENV = "/usr/bin/env"
SELF_TEST_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"   # the PATH launchd gives a job
SELF_TEST_TIMEOUT = 180                            # seconds
NOT_LOADED = 113                                   # `launchctl print` exits with this for a job that isn't loaded
RETRY_BOOTSTRAP = (5, 37)                          # bootstrap errors worth one retry (I/O error, already in progress)
UNLOAD_WAIT = 10                                   # seconds to wait for bootout to finish
UNLOAD_POLL = 0.5
# Folders macOS privacy-protects: a background job can't read a project inside them.
PROTECTED = ("Desktop", "Documents", "Downloads", "Library/Mobile Documents", "Library/CloudStorage")
LOGIN_ITEMS_HELP = ("Open System Settings > General > Login Items & Extensions, find the item for this project "
                    "under 'Allow in the Background' (it may show as python3.12 or as an item from an "
                    "unidentified developer) and switch it on.")
BOOTOUT = f"launchctl bootout gui/$(id -u)/{LABEL}"   # for the owner to type when an unload doesn't take


def launch_agents_dir() -> Path:
    """~/Library/LaunchAgents, where a user's own launchd jobs live."""
    return Path.home() / "Library" / "LaunchAgents"


def plist_path() -> Path:
    return launch_agents_dir() / f"{LABEL}.plist"


def program_arguments(root: Path) -> list[str]:
    """What launchd runs: the project's own Python and the standard-library-only entry module."""
    return [str(root / ".venv" / "bin" / "python"), "-m", "nbaforecast.autorun_entry", "run"]


def log_path(root: Path) -> Path:
    return root / "data" / "auto" / autorun_entry.LAUNCHD_LOG


def plist_dict(root: Path) -> dict:
    """The job, as the plist file holds it."""
    return {
        "Label": LABEL,
        "ProgramArguments": program_arguments(root),
        "StartCalendarInterval": [{"Minute": minute} for minute in CHECK_MINUTES],
        "RunAtLoad": True,
        "Nice": NICE,
        "StandardOutPath": str(log_path(root)),
        "StandardErrorPath": str(log_path(root)),
    }


def run_command(argv: list[str], timeout: float = 60, cwd: str | None = None) -> subprocess.CompletedProcess:
    """Run launchctl, plutil or the self-test and capture the output. A command that can't
    start counts as failed (exit code 127)."""
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return subprocess.CompletedProcess(argv, 127, "", str(error))


# --- the job's state ------------------------------------------------------------------------

@dataclass(frozen=True)
class JobState:
    installed: bool                  # the plist is in ~/Library/LaunchAgents
    points_here: bool = False        # ...and runs this project's check
    loaded: bool | None = None       # launchd has the job (None: launchctl wasn't asked)
    disabled: bool | None = None     # switched off in System Settings (None: not asked)
    last_exit: int | None = None     # the last check's exit code, as launchd recorded it

    @property
    def on(self) -> bool:
        """The automatic update is on: installed here, loaded and not switched off. What
        launchctl wasn't asked (the dashboard never asks) doesn't count against it."""
        return self.installed and self.points_here and self.loaded is not False and self.disabled is not True

    def problem(self) -> str:
        """'' when the job is on (or simply not installed), else what's wrong, in a sentence."""
        if not self.installed:
            return ""
        if not self.points_here:
            return "the installed job runs another folder's copy of the project: run nba auto install here"
        if self.disabled:   # first: macOS doesn't load a job that's switched off, so it's often unloaded too
            switched_off = "the job is switched off in System Settings > General > Login Items & Extensions"
            return switched_off + (": switch it on, then run nba auto install" if self.loaded is False else "")
        if self.loaded is False:
            return "launchd hasn't loaded the job: run nba auto install"
        return ""


def plist_state(root: Path) -> JobState:
    """What the plist file alone says (no launchctl call): installed, and pointing here?"""
    path = plist_path()
    if not path.exists():
        return JobState(False)
    try:
        data = plistlib.loads(path.read_bytes())
    except (OSError, ValueError, plistlib.InvalidFileException):
        return JobState(True, False)
    return JobState(True, isinstance(data, dict) and data.get("ProgramArguments") == program_arguments(root))


def job_state(root: Path, uid: int | None = None) -> JobState:
    """The whole state: the plist, then `launchctl print` (loaded?) and `print-disabled`
    (switched off in System Settings?). launchctl is never called when there is no plist."""
    state = plist_state(root)
    if not state.installed:
        return state
    uid = os.getuid() if uid is None else uid
    printed = run_command([LAUNCHCTL, "print", f"gui/{uid}/{LABEL}"])
    listed = run_command([LAUNCHCTL, "print-disabled", f"gui/{uid}"])
    loaded = printed.returncode == 0
    return replace(state, loaded=loaded, disabled=is_disabled(listed.stdout),
                   last_exit=last_exit_code(printed.stdout) if loaded else None)


def is_disabled(listing: str) -> bool:
    """Whether `launchctl print-disabled` lists the job as switched off: '"<label>" => disabled'
    (or '=> true' on older macOS)."""
    for line in listing.splitlines():
        if f'"{LABEL}"' in line and "=>" in line:
            return line.split("=>")[-1].strip() in ("disabled", "true")
    return False


def last_exit_code(printed: str) -> int | None:
    """'last exit code = 0' from `launchctl print` (None for '(never exited)')."""
    match = re.search(r"last exit code = (-?\d+)", printed)
    return int(match.group(1)) if match else None


# --- install and remove ---------------------------------------------------------------------

def protected_location(root: Path) -> str | None:
    """The privacy-protected folder the project is in ('~/Documents'), or None."""
    home = autorun_entry.account_home()
    for folder in PROTECTED:
        guarded = home / folder
        if root == guarded or guarded in root.parents:
            return f"~/{folder}"
    return None


def refusals(root: Path, database: Path) -> list[str]:
    """Why an install can't go ahead ([] when it can)."""
    reasons = []
    if platform.system() != "Darwin":
        reasons.append("the automatic update uses launchd, so it needs macOS")
    if not Path(database).exists():
        reasons.append("there's no database yet: run nba update once first")
    if not Path(program_arguments(root)[0]).exists():
        reasons.append("the project has no .venv/bin/python: run uv sync first")
    where = protected_location(root)
    if where:
        reasons.append(f"the project is inside {where}, which macOS keeps background jobs out of: move it "
                       "(for example to ~/Projects) and install from there")
    return reasons


def self_test(root: Path) -> subprocess.CompletedProcess:
    """Run the job's own command line the way launchd will: an empty environment (env -i, then
    launchd's PATH and HOME), from /, plus --dry-run so the test changes nothing."""
    argv = [ENV, "-i", f"PATH={SELF_TEST_PATH}", f"HOME={Path.home()}", *program_arguments(root), "--dry-run"]
    return run_command(argv, timeout=SELF_TEST_TIMEOUT, cwd="/")


def plist_text(root: Path) -> str:
    """The plist as it would be written, with the home folder shown as ~."""
    return autorun_entry.tilde(plistlib.dumps(plist_dict(root)).decode())


def install(root: Path, database: Path, lock, *, dry_run: bool = False, say=print, uid: int | None = None) -> int:
    """`nba auto install`: refusals, the self-test, then (holding the run lock, so no try is
    cut off) write the plist, check it, unload any old copy, and load the new one. `lock()`
    returns the run lock's context manager. Returns the exit code."""
    uid = os.getuid() if uid is None else uid
    reasons = refusals(root, database)
    if dry_run:
        return show_install(root, reasons, say)
    if reasons:
        for reason in reasons:
            say(f"Can't install: {reason}.")
        return 1
    test = self_test(root)
    if test.returncode != 0:
        say("The self-test failed, so nothing was installed. Its output:")
        say(autorun_entry.tidy((test.stdout + test.stderr).strip()[-2000:]))
        return 1
    path = plist_path()
    with lock():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(plistlib.dumps(plist_dict(root)))
        path.chmod(0o644)
        lint = run_command([PLUTIL, "-lint", str(path)])
        if lint.returncode != 0:
            say(f"plutil found a problem in the plist: {autorun_entry.tidy(lint.stdout + lint.stderr).strip()}")
            return 1
        if not unload(uid):
            say(f"The job that was loaded before is still loaded, so the new one wasn't. Run {BOOTOUT}, then nba "
                "auto install again.")
            return 1
        run_command([LAUNCHCTL, "enable", f"gui/{uid}/{LABEL}"])
        loaded = bootstrap(uid, path)
    if loaded.returncode != 0:
        error = autorun_entry.tidy((loaded.stderr or loaded.stdout).strip())
        say(f"launchctl bootstrap failed (error {loaded.returncode}): {error}")
        say(f"macOS may be keeping the job switched off. {LOGIN_ITEMS_HELP} Then run nba auto install again.")
        say(f"Until then the plist stays in {autorun_entry.tilde(str(path))}, so launchd loads it at the next login; "
            "nba auto remove deletes it.")
        return 1
    if not job_state(root, uid).on:
        say(f"macOS isn't letting the job run. {LOGIN_ITEMS_HELP} Then run nba auto status.")
        return 1
    return 0


def show_install(root: Path, reasons: list[str], say) -> int:
    """`nba auto install --dry-run`: the plist and the commands, with nothing written or run."""
    shown = autorun_entry.tilde(str(plist_path()))
    target = f"gui/<uid>/{LABEL}"
    say(f"Dry run: nothing is written or loaded. The plist ({shown}) would be:")
    say(plist_text(root).rstrip())
    say("Then, holding the run lock: plutil -lint, launchctl bootout " + target + " (until it's gone), "
        f"launchctl enable {target}, launchctl bootstrap gui/<uid> {shown}.")
    for reason in reasons:
        say(f"A real install would stop first: {reason}.")
    return 0


def unload(uid: int) -> bool:
    """Boot out any loaded copy of the job (not loaded is fine), then wait until launchd says
    it's gone (`launchctl print` exits 113), for up to UNLOAD_WAIT seconds. Returns whether
    it's gone."""
    run_command([LAUNCHCTL, "bootout", f"gui/{uid}/{LABEL}"])
    deadline = time.monotonic() + UNLOAD_WAIT
    while run_command([LAUNCHCTL, "print", f"gui/{uid}/{LABEL}"]).returncode != NOT_LOADED:
        if time.monotonic() > deadline:
            return False
        time.sleep(UNLOAD_POLL)
    return True


def bootstrap(uid: int, path: Path) -> subprocess.CompletedProcess:
    """Load the job, retrying once on the errors a just-unloaded job can give (5 and 37)."""
    loaded = run_command([LAUNCHCTL, "bootstrap", f"gui/{uid}", str(path)])
    if loaded.returncode in RETRY_BOOTSTRAP:
        time.sleep(1)
        loaded = run_command([LAUNCHCTL, "bootstrap", f"gui/{uid}", str(path)])
    return loaded


def remove(lock, *, say=print, uid: int | None = None) -> int:
    """`nba auto remove`: holding the run lock (so no try is cut off), unload the job and,
    once launchd says it's gone, delete its plist. data/auto is kept. Returns the exit code."""
    uid = os.getuid() if uid is None else uid
    path = plist_path()
    with lock():
        gone = unload(uid)
        if gone:
            path.unlink(missing_ok=True)
    if not gone:
        say(f"launchd still has the job loaded, so it keeps running and its plist was kept. Run {BOOTOUT}, then "
            "nba auto remove again.")
        return 1
    say("The automatic update is off: the job is unloaded and its plist deleted. data/auto (its record and logs) "
        "is kept. nba auto install turns it back on.")
    return 0
