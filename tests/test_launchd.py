"""The launchd job (launchd.py): the plist, `nba auto install` and `nba auto remove`, and the
job's state, all against a fake launchctl and a temp LaunchAgents folder (conftest's guard
refuses the real ones). Also the privacy scan: no file in the repository names a home folder.
"""

import plistlib
import stat
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from nbaforecast import autorun, autorun_entry, launchd
from nbaforecast.config import PROJECT_ROOT

UID = 501
TARGET = f"gui/{UID}/local.nbaforecast.update"
REAL_RUN_COMMAND = launchd.run_command   # kept before conftest's session guard replaces it


def test_the_plist_runs_the_entry_module_every_15_minutes():
    root = Path("/tmp/x/NBA Model")
    assert plistlib.loads(plistlib.dumps(launchd.plist_dict(root))) == {
        "Label": "local.nbaforecast.update",
        "ProgramArguments": ["/tmp/x/NBA Model/.venv/bin/python", "-m", "nbaforecast.autorun_entry", "run"],
        "StartCalendarInterval": [{"Minute": 0}, {"Minute": 15}, {"Minute": 30}, {"Minute": 45}],
        "RunAtLoad": True,
        "Nice": 15,
        "StandardOutPath": "/tmp/x/NBA Model/data/auto/launchd.log",
        "StandardErrorPath": "/tmp/x/NBA Model/data/auto/launchd.log",
    }


class Launchctl:
    """launchctl, plutil and the self-test, faked: each answer is set per test, every command line
    is recorded with its working folder, and so is whether the run lock was held at the time."""

    def __init__(self, lock_path, loaded=False):
        self.lock_path = lock_path
        self.loaded = loaded
        self.linger = 0                   # `print` still finds the job this many times after bootout
        self.disabled = False
        self.bootstrap_errors = []        # exit codes for the first bootstrap calls, then success
        self.self_test = (0, "Dry run at 6:30 PM ET on Thu Dec 3 (5:30 PM CST).")
        self.lint = (0, "OK")
        self.calls, self.locked = [], []

    def __call__(self, argv, timeout=60, cwd=None):
        self.calls.append((argv, cwd))
        self.locked.append(autorun.lock_holder(self.lock_path) is not None)
        if argv[0] == launchd.ENV:
            return self.answer(argv, *self.self_test)
        if argv[0] == launchd.PLUTIL:
            return self.answer(argv, *self.lint)
        return getattr(self, argv[1].replace("-", "_"))(argv)

    @staticmethod
    def answer(argv, code, out="", err=""):
        return subprocess.CompletedProcess(argv, code, out, err)

    def bootout(self, argv):
        was, self.loaded = self.loaded, False
        return self.answer(argv, 0 if was else 3, err="" if was else "Boot-out failed: 3: No such process")

    def print(self, argv):
        if self.linger:
            self.linger -= 1
            return self.answer(argv, 0, "state = not running\n")
        if not self.loaded:
            return self.answer(argv, launchd.NOT_LOADED, err="Could not find service")
        return self.answer(argv, 0, "state = not running\n\tlast exit code = 0\n")

    def enable(self, argv):
        return self.answer(argv, 0)

    def bootstrap(self, argv):
        if self.bootstrap_errors:
            code = self.bootstrap_errors.pop(0)
            return self.answer(argv, code, err=f"Bootstrap failed: {code}: Input/output error")
        self.loaded = True
        return self.answer(argv, 0)

    def print_disabled(self, argv):
        word = "disabled" if self.disabled else "enabled"
        return self.answer(argv, 0, f'disabled services = {{\n\t"com.example.other" => enabled\n'
                                    f'\t"local.nbaforecast.update" => {word}\n}}\n')

    def commands(self):
        return [argv for argv, _ in self.calls]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project folder ready to install (a database and .venv/bin/python), on a Mac, with the
    home folder and LaunchAgents in the temp folder too."""
    root = tmp_path / "Projects" / "NBA Model"
    python = root / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    database = root / "data" / "nba.sqlite"
    database.parent.mkdir(parents=True)
    database.write_text("")
    monkeypatch.setattr(launchd, "platform", SimpleNamespace(system=lambda: "Darwin"))
    monkeypatch.setattr(launchd, "time", SimpleNamespace(sleep=lambda seconds: None, monotonic=time.monotonic))
    monkeypatch.setattr(autorun_entry, "account_home", lambda: tmp_path)
    monkeypatch.setattr(launchd, "launch_agents_dir", lambda: tmp_path / "Library" / "LaunchAgents")
    lock_path = root / "data" / "auto" / "run.lock"
    fake = Launchctl(lock_path)
    monkeypatch.setattr(launchd, "run_command", fake)
    lines = []
    return SimpleNamespace(root=root, database=database, launchctl=fake, lines=lines,
                           lock=lambda: autorun.run_lock(lock_path, "nba auto install", wait=True),
                           install=lambda **kw: launchd.install(root, database, lambda: autorun.run_lock(
                               lock_path, "nba auto install", wait=True), say=lines.append, uid=UID, **kw))


def test_install_tests_writes_checks_and_loads_the_job_holding_the_run_lock(project):
    assert project.install() == 0
    plist = launchd.plist_path()
    assert project.launchctl.calls == [
        (["/usr/bin/env", "-i", "PATH=/usr/bin:/bin:/usr/sbin:/sbin", f"HOME={Path.home()}",
          str(project.root / ".venv" / "bin" / "python"), "-m", "nbaforecast.autorun_entry", "run", "--dry-run"], "/"),
        (["/usr/bin/plutil", "-lint", str(plist)], None),
        (["/bin/launchctl", "bootout", TARGET], None),
        (["/bin/launchctl", "print", TARGET], None),          # 113: gone
        (["/bin/launchctl", "enable", TARGET], None),
        (["/bin/launchctl", "bootstrap", f"gui/{UID}", str(plist)], None),
        (["/bin/launchctl", "print", TARGET], None),          # loaded...
        (["/bin/launchctl", "print-disabled", f"gui/{UID}"], None),   # ...and switched on
    ]
    # the run lock is held from writing the plist through bootstrap, so no try is cut off
    assert project.launchctl.locked == [False, True, True, True, True, True, False, False]
    assert plistlib.loads(plist.read_bytes()) == launchd.plist_dict(project.root)
    assert stat.S_IMODE(plist.stat().st_mode) == 0o644
    assert project.lines == []


def test_install_replaces_a_loaded_job_once_launchd_says_it_is_gone(project):
    project.launchctl.loaded, project.launchctl.linger = True, 2   # bootout takes a moment
    assert project.install() == 0
    names = [argv[1] for argv in project.launchctl.commands()[2:]]
    assert names == ["bootout", "print", "print", "print", "enable", "bootstrap", "print", "print-disabled"]


@pytest.mark.parametrize("error", [5, 37])
def test_bootstrap_is_retried_once_on_errors_5_and_37(error, project):
    project.launchctl.bootstrap_errors = [error]
    assert project.install() == 0
    assert [argv[1] for argv in project.launchctl.commands() if argv[0] == launchd.LAUNCHCTL].count("bootstrap") == 2


def test_a_bootstrap_that_keeps_failing_is_reported(project):
    # Error 5 is also what macOS gives for a job switched off in Login Items, so the help says
    # where to look, and that the plist left behind loads at the next login.
    project.launchctl.bootstrap_errors = [5, 5]
    assert project.install() == 1
    assert project.lines == [
        "launchctl bootstrap failed (error 5): Bootstrap failed: 5: Input/output error",
        f"macOS may be keeping the job switched off. {launchd.LOGIN_ITEMS_HELP} Then run nba auto install again.",
        "Until then the plist stays in ~/Library/LaunchAgents/local.nbaforecast.update.plist, so launchd loads it at "
        "the next login; nba auto remove deletes it.",
    ]
    assert launchd.plist_path().exists()


def test_a_job_that_macos_keeps_switched_off_gets_the_login_items_help(project):
    project.launchctl.disabled = True
    assert project.install() == 1
    assert project.lines == [f"macOS isn't letting the job run. {launchd.LOGIN_ITEMS_HELP} Then run nba auto status."]


class Clock:
    """time.sleep and time.monotonic, faked: a sleep moves the clock on at once."""

    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds

    def monotonic(self):
        return self.now


def test_install_stops_when_the_old_job_will_not_unload(project, monkeypatch):
    project.launchctl.loaded, project.launchctl.linger = True, 100   # launchd keeps the old job for good
    monkeypatch.setattr(launchd, "time", Clock())
    assert project.install() == 1
    assert "bootstrap" not in [argv[1] for argv in project.launchctl.commands() if argv[0] == launchd.LAUNCHCTL]
    assert project.lines == [f"The job that was loaded before is still loaded, so the new one wasn't. Run "
                             f"{launchd.BOOTOUT}, then nba auto install again."]


def test_a_failed_self_test_installs_nothing(project):
    project.launchctl.self_test = (1, "", f"Traceback (most recent call last):\n  File \"{PROJECT_ROOT}/src/x.py\"\n"
                                          "SyntaxError: invalid syntax")
    assert project.install() == 1
    assert not launchd.plist_path().exists() and len(project.launchctl.calls) == 1
    assert project.lines[0] == "The self-test failed, so nothing was installed. Its output:"
    assert 'File "src/x.py"' in project.lines[1] and str(PROJECT_ROOT) not in project.lines[1]


def test_a_plist_that_plutil_rejects_is_not_loaded(project):
    project.launchctl.lint = (1, "local.nbaforecast.update.plist: Encountered unknown tag")
    assert project.install() == 1
    assert "bootstrap" not in [argv[1] for argv in project.launchctl.commands()]
    assert project.lines[0].startswith("plutil found a problem in the plist: ")


def test_the_install_dry_run_writes_and_runs_nothing(project, monkeypatch):
    monkeypatch.setattr(launchd, "run_command", lambda *a, **k: pytest.fail("the dry run ran a command"))
    assert project.install(dry_run=True) == 0
    assert not launchd.plist_path().exists() and not (project.root / "data" / "auto").exists()
    shown = "\n".join(project.lines)
    assert project.lines[0] == ("Dry run: nothing is written or loaded. The plist (~/Library/LaunchAgents/"
                                "local.nbaforecast.update.plist) would be:")
    assert "<string>~/Projects/NBA Model/.venv/bin/python</string>" in shown
    assert "launchctl bootstrap gui/<uid> ~/Library/LaunchAgents/local.nbaforecast.update.plist." in shown


@pytest.mark.parametrize("setup, reason", [
    ("linux", "the automatic update uses launchd, so it needs macOS"),
    ("no database", "there's no database yet: run nba update once first"),
    ("no python", "the project has no .venv/bin/python: run uv sync first"),
])
def test_install_refuses_what_cannot_work(setup, reason, project, monkeypatch):
    if setup == "linux":
        monkeypatch.setattr(launchd, "platform", SimpleNamespace(system=lambda: "Linux"))
    elif setup == "no database":
        project.database.unlink()
    else:
        (project.root / ".venv" / "bin" / "python").unlink()
    assert project.install() == 1
    assert project.lines == [f"Can't install: {reason}."] and project.launchctl.calls == []
    assert not launchd.plist_path().exists()
    project.lines.clear()
    assert project.install(dry_run=True) == 0   # the dry run still shows the plist, then why it would stop
    assert project.lines[-1] == f"A real install would stop first: {reason}."


@pytest.mark.parametrize("folder", ["Desktop", "Documents", "Downloads", "Library/Mobile Documents"])
def test_install_refuses_a_project_inside_a_folder_macos_protects(folder, tmp_path, monkeypatch):
    monkeypatch.setattr(autorun_entry, "account_home", lambda: tmp_path)
    root = tmp_path / folder / "NBA Model"
    assert launchd.protected_location(root) == f"~/{folder}"
    assert launchd.protected_location(tmp_path / "Projects" / "NBA Model") is None
    assert launchd.protected_location(tmp_path / "Documents-old" / "NBA Model") is None


def test_remove_unloads_and_deletes_the_plist_holding_the_run_lock(project):
    plist = launchd.plist_path()
    plist.parent.mkdir(parents=True)
    plist.write_bytes(plistlib.dumps(launchd.plist_dict(project.root)))
    project.launchctl.loaded = True
    assert launchd.remove(project.lock, say=project.lines.append, uid=UID) == 0
    assert project.launchctl.commands() == [["/bin/launchctl", "bootout", TARGET], ["/bin/launchctl", "print", TARGET]]
    assert project.launchctl.locked == [True, True] and not plist.exists()
    assert project.lines[0].startswith("The automatic update is off:")


def test_remove_works_when_nothing_is_loaded_or_installed(project):
    assert launchd.remove(project.lock, say=project.lines.append, uid=UID) == 0
    assert not launchd.plist_path().exists()


def test_remove_keeps_the_plist_while_launchd_still_has_the_job(project, monkeypatch):
    # With the plist gone but the job still loaded, nothing would show the job was still running.
    plist = launchd.plist_path()
    plist.parent.mkdir(parents=True)
    plist.write_bytes(plistlib.dumps(launchd.plist_dict(project.root)))
    project.launchctl.loaded, project.launchctl.linger = True, 100
    monkeypatch.setattr(launchd, "time", Clock())
    assert launchd.remove(project.lock, say=project.lines.append, uid=UID) == 1
    assert plist.exists()
    assert project.lines == [f"launchd still has the job loaded, so it keeps running and its plist was kept. Run "
                             f"{launchd.BOOTOUT}, then nba auto remove again."]


def installed_plist(program):
    path = launchd.plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(plistlib.dumps({**launchd.plist_dict(Path("/tmp/x")), "ProgramArguments": program}))


def test_job_state_reads_launchctl_only_when_the_plist_is_installed(project):
    assert launchd.job_state(project.root, uid=UID) == launchd.JobState(False)
    assert project.launchctl.calls == []
    installed_plist(launchd.program_arguments(project.root))
    project.launchctl.loaded = True
    state = launchd.job_state(project.root, uid=UID)
    assert state == launchd.JobState(True, True, True, False, 0) and state.on and state.problem() == ""
    assert project.launchctl.commands() == [["/bin/launchctl", "print", TARGET],
                                            ["/bin/launchctl", "print-disabled", f"gui/{UID}"]]


def test_a_job_switched_off_or_not_loaded_is_not_on(project):
    installed_plist(launchd.program_arguments(project.root))
    project.launchctl.loaded, project.launchctl.disabled = True, True
    off = launchd.job_state(project.root, uid=UID)
    assert (off.on, off.problem()) == (False, "the job is switched off in System Settings > General > "
                                              "Login Items & Extensions")
    project.launchctl.loaded, project.launchctl.disabled = False, False
    unloaded = launchd.job_state(project.root, uid=UID)
    assert (unloaded.on, unloaded.loaded, unloaded.problem()) == (False, False, "launchd hasn't loaded the job: run "
                                                                                "nba auto install")
    # switched off and so not loaded (what macOS does): switching it on comes first
    both = launchd.JobState(True, True, loaded=False, disabled=True)
    assert both.problem() == ("the job is switched off in System Settings > General > Login Items & Extensions: "
                              "switch it on, then run nba auto install")


def test_a_job_installed_from_another_copy_of_the_project_is_not_on(project):
    installed_plist(["/tmp/other/.venv/bin/python", "-m", "nbaforecast.autorun_entry", "run"])
    project.launchctl.loaded = True
    state = launchd.job_state(project.root, uid=UID)
    assert not state.on and state.problem().startswith("the installed job runs another folder's copy of the project")
    launchd.plist_path().write_text("not a plist")
    assert launchd.plist_state(project.root) == launchd.JobState(True, False)


@pytest.mark.parametrize("listing, disabled", [
    ('"local.nbaforecast.update" => disabled', True),
    ('"local.nbaforecast.update" => true', True),       # older macOS
    ('"local.nbaforecast.update" => enabled', False),
    ('"local.nbaforecast.update" => false', False),
    ('"local.nbaforecast.update.other" => disabled', False),
    ("", False),
])
def test_print_disabled_is_read_for_this_label_only(listing, disabled):
    assert launchd.is_disabled(f"disabled services = {{\n\t{listing}\n}}\n") is disabled


def test_the_last_exit_code_is_read_from_launchctl_print():
    assert launchd.last_exit_code("\tlast exit code = 1\n") == 1
    assert launchd.last_exit_code("\tlast exit code = (never exited)\n") is None


def test_a_command_that_cannot_start_counts_as_failed():
    assert REAL_RUN_COMMAND(["/nonexistent/launchctl", "print", TARGET]).returncode == 127


# --- privacy ----------------------------------------------------------------------------------

HOME_PATTERNS = ("/" + "Users" + "/", "/" + "home" + "/")   # written in pieces so this file doesn't match


def repository_files() -> list[Path]:
    """Every file git tracks or would add (untracked but not ignored)."""
    if not (PROJECT_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    if Path("/usr/bin/xcode-select").exists() and \
            subprocess.run(["/usr/bin/xcode-select", "-p"], capture_output=True).returncode != 0:
        pytest.skip("git isn't installed")   # /usr/bin/git would only open an install dialog
    listed = subprocess.run(["git", "--no-optional-locks", "-C", str(PROJECT_ROOT), "ls-files", "--cached", "--others",
                             "--exclude-standard", "-z"], capture_output=True, text=True)
    if listed.returncode != 0:
        pytest.skip("git can't list the files")
    return [PROJECT_ROOT / name for name in listed.stdout.split("\0") if name]


def test_no_file_in_the_repository_names_a_home_folder():
    found = []
    for path in repository_files():
        try:
            data = path.read_bytes()
        except OSError:
            continue   # listed but deleted since
        if b"\0" in data[:8000]:
            continue   # a binary file (an image)
        text = data.decode("utf-8", "replace")
        for number, line in enumerate(text.splitlines(), 1):
            if any(pattern in line for pattern in HOME_PATTERNS):
                found.append(f"{path.relative_to(PROJECT_ROOT)}:{number}")
    assert found == []
