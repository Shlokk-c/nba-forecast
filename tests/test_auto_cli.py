"""The command line and the automatic update: decision 2 in `nba today` and `nba update` (while
the job is on, manual saves wait for its window), the line in `nba status` and `nba today`, the
run lock they share, and the `nba auto` commands.

A small fake league (elo and margin; margin2 turned off to keep it quick) with its first
unplayed day, Feb 15, 2024, still to save: 5 games at 6:30 PM ET, so the job's window opens at
5:30 PM ET (4:30 PM in Chicago, the zone these tests show). "The job is on" is a fake launchd
state: nothing here installs or loads a job.
"""

import os
import shutil
import signal
import sqlite3
import sys
import threading
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from conftest import synthetic_games
from rich.cells import cell_len
from rich.console import Console
from typer.testing import CliRunner

from nbaforecast import autorun, autorun_entry, cli, forecast, launchd
from nbaforecast.config import PROJECT_ROOT, EloSettings, MarginSettings, Splits, load_config
from nbaforecast.data import injuries, store

MORNING = "T12:00:00+00:00"   # 7 AM ET
WINDOW = "T22:30:00+00:00"    # 5:30 PM ET, an hour before the 6:30 PM games
WHICH = shutil.which          # the real one: the `nba` fixture says a plain `nba` is on PATH


@pytest.fixture(scope="module")
def league(tmp_path_factory):
    path = tmp_path_factory.mktemp("league") / "nba.sqlite"
    conn = store.connect(path)
    games = synthetic_games(seasons=(2020, 2021, 2022, 2023), teams=10, days=120, scheduled_days=2)
    store.upsert(conn, "games", games, ["game_id"])
    teams = pd.DataFrame([{"season": 2023, "team_id": t, "team_abbr": f"T{t % 100}", "team_name": f"Team {t}"}
                          for t in sorted(set(games.home_team_id))])
    store.upsert(conn, "team_seasons", teams, ["season", "team_id"])
    conn.close()
    return path, games.loc[games.status == "scheduled", "game_date"].min()


class Nba:
    """`nba ...` against a copy of the league, at a clock the test sets."""

    def __init__(self, cfg, day, monkeypatch):
        self.cfg, self.day, self.monkeypatch = cfg, day, monkeypatch
        self.now = datetime.fromisoformat(day + MORNING)
        monkeypatch.setattr(forecast, "utc_now", lambda: self.now)

    def at(self, suffix):
        self.now = datetime.fromisoformat(self.day + suffix)

    def __call__(self, *args):
        return CliRunner().invoke(cli.app, list(args))

    def locked(self) -> dict:
        with closing(sqlite3.connect(self.cfg.database)) as conn:
            return dict(conn.execute("SELECT model, COUNT(*) FROM predictions GROUP BY model"))

    def job_on(self):
        """The job is on, it checked in just now, and its code is committed on main."""
        self.monkeypatch.setattr(launchd, "job_state", lambda root, uid=None: launchd.JobState(True, True, True, False))
        self.monkeypatch.setattr(autorun, "git_check", lambda root: "")
        autorun_entry.touch_heartbeat(autorun.paths(self.cfg).folder, self.now)

    def no_downloads(self):
        """`nba update` with nothing to download, every data check passing and no injury report."""
        self.monkeypatch.setattr(cli, "run_update", lambda *a, **k: SimpleNamespace(seasons=[], requests_made=0))
        self.monkeypatch.setattr(cli, "_print_checks", lambda conn: 0)
        self.monkeypatch.setattr(injuries, "fetch_latest", lambda *a, **k: None)


@pytest.fixture
def nba(league, tmp_path, monkeypatch):
    path, day = league
    db = tmp_path / "data" / "nba.sqlite"
    db.parent.mkdir()
    shutil.copy(path, db)
    base = load_config()
    cfg = replace(base, database=db, raw_cache_dir=tmp_path / "data" / "raw", main_model="margin",
                  elo=EloSettings(1500, 20, 80, 0.33, 26.8, 0.5),
                  margin=MarginSettings(groups=("home", "strength", "rest", "elo"), train_seasons=3),
                  margin2=replace(base.margin2, enabled=False), splits=Splits((2020, 2021), (2022, 2023), (2024, 2026)))
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "console", Console(width=400))
    monkeypatch.setattr(autorun, "LOCAL_ZONE", ZoneInfo("America/Chicago"))
    monkeypatch.setattr(shutil, "which", lambda name, mode=None, path=None: f"/usr/local/bin/{name}")
    return Nba(cfg, day, monkeypatch)


# --- decision 2: `nba today` ------------------------------------------------------------------

def test_today_with_the_job_off_saves_as_before(nba):
    out = nba("today")
    assert out.exit_code == 0, out.output
    assert nba.locked() == {"elo": 5, "margin": 5}
    lines = out.output.splitlines()
    i = lines.index("Prediction log: 10 new forecast(s) saved (5 elo, 5 margin).")
    assert lines[i + 1] == "Locked for Feb 15: elo 5/5 · margin 5/5"   # each model's count, under it
    assert "Automatic update" not in out.output   # off, and nothing to look at


def test_today_with_the_job_on_saves_nothing_and_says_when_the_job_will(nba):
    nba.job_on()
    out = nba("today")
    assert out.exit_code == 0, out.output
    assert nba.locked() == {}
    assert "Not saved yet: the automatic update saves tonight's forecasts from 4:30 PM CST." in out.output
    assert "Locked for Feb 15: elo 0/5 · margin 0/5" in out.output.splitlines()
    assert "Win prob" in out.output   # the forecasts are shown as always


def test_today_with_the_job_on_inside_the_window_still_leaves_the_save_to_the_job(nba):
    nba.at(WINDOW)
    nba.job_on()
    out = nba("today")
    assert nba.locked() == {}
    assert ("Not saved yet: the automatic update saves tonight's forecasts at its next check. nba update saves them "
            "now.") in out.output


def test_today_with_the_job_on_and_stale_data_shows_the_jobs_note(nba):
    with closing(sqlite3.connect(nba.cfg.database)) as conn:
        last_night = conn.execute("SELECT MAX(game_date) FROM games WHERE status = 'final'").fetchone()[0]
        conn.execute("UPDATE games SET status = 'scheduled' WHERE game_date = ?", (last_night,))
        conn.commit()
    nba.job_on()
    out = nba("today")
    assert "Not saved yet: the automatic update saves tonight's forecasts from 4:30 PM CST." in out.output
    assert "run `nba update`" not in out.output   # the job downloads and saves; the hint would mislead


def test_today_shows_a_line_when_the_job_needs_a_look(nba):
    nba.at(WINDOW)
    nba.job_on()
    runs = autorun.paths(nba.cfg).runs
    autorun_entry.append_record(runs, {"event": "start", "run_id": "a", "day": nba.day, "kind": "lock",
                                       "at": forecast.utc_stamp(nba.now)})
    autorun_entry.append_record(runs, {"event": "end", "run_id": "a", "outcome": "download_failed"})
    out = nba("today")
    assert ("Automatic update: Feb 15: the last try didn't save (stats.nba.com didn't answer); next try 4:45 PM CST"
            in out.output)


# --- decision 2: `nba update` -----------------------------------------------------------------

def test_update_with_the_job_on_before_the_window_downloads_but_does_not_save(nba, monkeypatch):
    nba.no_downloads()
    nba.job_on()
    monkeypatch.setattr(forecast, "run_and_lock", lambda *a, **k: pytest.fail("saved before the window"))
    out = nba("update")
    assert out.exit_code == 0, out.output
    assert ("Not saved yet: the automatic update saves tonight's forecasts from 4:30 PM CST. nba update --save-now "
            "saves them now.") in out.output
    assert nba.locked() == {}


def test_update_with_the_job_on_but_no_check_since_last_night_says_how_to_save(nba, monkeypatch):
    # launchd says the job is on, but its last check was at 11 PM: the Mac slept, or the job
    # stopped. The note doesn't promise the job will save; it names the command that does.
    nba.no_downloads()
    nba.job_on()
    autorun_entry.touch_heartbeat(autorun.paths(nba.cfg).folder, datetime.fromisoformat(nba.day + "T05:00:00+00:00"))
    monkeypatch.setattr(forecast, "run_and_lock", lambda *a, **k: pytest.fail("saved before the window"))
    out = nba("update")
    assert out.exit_code == 0, out.output
    assert ("Not saved: the automatic update may not save tonight's forecasts (no check since 11:00 PM CST). "
            "nba update --save-now saves them now.") in out.output
    assert ("Automatic update: no check since 11:00 PM CST: the Mac may be asleep or the job stopped (nba auto "
            "status)") in out.output


@pytest.mark.parametrize("when, args", [(MORNING, ["update", "--save-now"]), (WINDOW, ["update"])])
def test_update_with_the_job_on_saves_with_save_now_or_inside_the_window(when, args, nba):
    nba.no_downloads()
    nba.at(when)
    nba.job_on()
    out = nba(*args)
    assert out.exit_code == 0, out.output
    assert nba.locked() == {"elo": 5, "margin": 5}
    lines = out.output.splitlines()
    i = lines.index("Prediction log: 5 elo, 5 margin new forecast(s) saved.")
    assert lines[i + 1] == "Locked for Feb 15: elo 5/5 · margin 5/5"


def test_update_with_the_job_off_saves_as_before(nba):
    nba.no_downloads()
    out = nba("update")
    assert out.exit_code == 0, out.output
    assert nba.locked() == {"elo": 5, "margin": 5} and "--save-now" not in out.output


def test_update_waits_for_a_run_holding_the_lock(nba, monkeypatch):
    nba.no_downloads()
    monkeypatch.setattr(forecast, "run_and_lock", lambda *a, **k: (forecast.Models(), {}))
    monkeypatch.setattr(forecast, "why_nothing_saved", lambda *a, **k: "no games today")
    held = autorun.run_lock(autorun.paths(nba.cfg).lock, "the automatic update", wait=False)
    held.__enter__()
    threading.Timer(0.5, lambda: held.__exit__(None, None, None)).start()
    out = nba("update")
    assert out.exit_code == 0, out.output
    assert "Waiting for the automatic update (pid " in out.output and "to finish... Ctrl+C to stop waiting." in out.output
    assert out.output.index("Waiting for") < out.output.index("Updated 0 season(s)")


# --- the status lines ---------------------------------------------------------------------

def test_status_says_whether_the_automatic_update_is_on(nba):
    off = nba("status")
    assert off.exit_code == 0, off.output
    assert "Automatic update: off · turn on with nba auto install" in off.output
    nba.job_on()
    on = nba("status")
    assert "Automatic update: on · Feb 15: 5 game(s) to save; runs from 5:30 PM ET (4:30 PM CST)" in on.output


def test_status_still_works_when_the_job_state_cannot_be_read(nba, monkeypatch):
    def broken(root, uid=None):
        raise OSError("launchctl is missing")

    monkeypatch.setattr(launchd, "job_state", broken)
    out = nba("status")
    assert out.exit_code == 0 and "Automatic update: unknown (launchctl is missing)" in out.output


def downloads(db, *rows):
    """fetch_log's rows, one per (when, read from the saved copies rather than downloaded)."""
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM fetch_log")
        conn.executemany("INSERT INTO fetch_log VALUES (?, 2023, 'Regular Season', ?, 100, ?)",
                         [(f"kind {k}", when, int(cached)) for k, (when, cached) in enumerate(rows)])


def last_update(nba):
    out = nba("status")
    assert out.exit_code == 0, out.output
    return next(line for line in out.output.splitlines() if line.startswith("Last update: "))


def test_status_says_when_the_data_was_last_downloaded_in_this_macs_time(nba):
    assert last_update(nba) == "Last update: never"
    downloads(nba.cfg.database, ("2024-02-14T19:29:41+00:00", False), ("2024-02-13T10:00:00+00:00", False),
              ("2024-02-15T11:00:00+00:00", True))   # read from the saved copies: not a download
    assert last_update(nba) == "Last update: Feb 14, 1:29 PM CST"
    downloads(nba.cfg.database, ("2023-12-31T23:30:00+00:00", False))   # last year's: it's Feb 15, 2024
    assert last_update(nba) == "Last update: Dec 31, 2023, 5:30 PM CST"
    downloads(nba.cfg.database, ("2024-02-15T11:00:00+00:00", True))
    with closing(sqlite3.connect(nba.cfg.database)) as conn, conn:
        conn.execute("INSERT INTO meta VALUES ('last_update_date', '2024-02-14')")
    assert last_update(nba) == "Last update: 2024-02-14"   # no download on record: the last update's day


def test_status_fits_an_80_column_window(nba, monkeypatch):
    monkeypatch.setattr(cli, "console", Console(width=80))
    lines = nba("status").output.splitlines()
    top, bottom = (next(k for k, line in enumerate(lines) if line.startswith(edge)) for edge in "┏└")
    assert [c.strip() for c in lines[top + 1].strip().strip("┃").split("┃")] == [
        "Season", "Regular", "Play-in", "Playoffs", "Cup", "Neutral", "Left", "Player rows"]
    assert lines[top + 2].startswith("┡")   # each header on one line
    assert all(cell_len(line) <= 80 for line in lines[:bottom + 1]) and "…" not in "\n".join(lines[:bottom + 1])


def test_auto_status_off_and_on(nba):
    off = nba("auto", "status")
    assert off.exit_code == 0, off.output
    lines = off.output.splitlines()
    assert lines[0] == "Automatic update: off. nba auto install turns it on (macOS)."
    assert lines[1] == "Today, Thu Feb 15 (ET): 5 game(s) · first tip 6:30 PM ET (5:30 PM CST) · 0 saved by elo and margin"
    assert "Problems: none" in lines and lines[-1].endswith("Turn on: nba auto install")
    nba.job_on()
    on = nba("auto", "status").output.splitlines()
    assert on[0] == "Automatic update: on · checks every 15 min · last check 0 min ago (6:00 AM CST)"
    assert on[-1].endswith("Turn off: nba auto remove")


# --- the printed `nba ...` commands, when only `uv run nba` works ------------------------------

LINK = f'mkdir -p ~/.local/bin && ln -s "{PROJECT_ROOT / ".venv" / "bin" / "nba"}" ~/.local/bin/nba'
TIP = (f"Tip: nba isn't on your PATH, so the nba commands shown here need uv run in front. To make them work as typed: "
       f"{LINK} (~/.local/bin must be on your PATH)")


@pytest.mark.parametrize("found", [None, "/opt/local/bin/nba"])
def test_status_and_auto_status_say_how_to_put_nba_on_the_path(found, nba, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, mode=None, path=None: found)
    for args in (["status"], ["auto", "status"]):
        out = nba(*args)
        assert out.exit_code == 0, out.output
        if found is None:
            assert out.output.splitlines()[-1] == TIP and out.output.count("ln -s") == 1
        else:
            assert "ln -s" not in out.output and "PATH" not in out.output


@pytest.mark.parametrize("job, tip", [(launchd.JobState(False), True), (launchd.JobState(True, True), True),
                                      (launchd.JobState(True, False), False)])
def test_the_path_tip_is_left_out_in_a_copy_the_installed_job_does_not_run(job, tip, nba, monkeypatch):
    # In a second checkout, linking its nba would point the printed commands away from the job's copy.
    monkeypatch.setattr(shutil, "which", lambda name, mode=None, path=None: None)
    monkeypatch.setattr(launchd, "plist_state", lambda root: job)
    monkeypatch.setattr(launchd, "job_state", lambda root, uid=None: replace(job, loaded=True, disabled=False))
    monkeypatch.setattr(autorun, "git_check", lambda root: "")
    for args in (["status"], ["auto", "status"]):
        out = nba(*args)
        assert out.exit_code == 0, out.output
        assert (TIP in out.output.splitlines()) is tip and (out.output.count("ln -s") == 1) is tip


def test_the_path_tip_leaves_out_the_folder_uv_run_adds(nba, monkeypatch, tmp_path):
    # `uv run` puts the environment's own bin folder, where nba is, first on PATH; a plain shell doesn't have it.
    monkeypatch.setattr(shutil, "which", WHICH)
    own, other = tmp_path / "venv" / "bin", tmp_path / "bin"

    def executable(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)

    executable(own / "nba")
    other.mkdir()
    monkeypatch.setattr(sys, "prefix", str(own.parent))
    monkeypatch.setenv("PATH", os.pathsep.join([str(own), str(other)]))
    assert TIP in nba("status").output
    executable(other / "nba")   # linked as the tip says
    assert "ln -s" not in nba("status").output


# --- the `nba auto` commands --------------------------------------------------------------

def test_auto_run_dry_run_at_a_time_writes_and_starts_nothing(nba, monkeypatch):
    monkeypatch.setattr(autorun, "git_check", lambda root: "")
    out = nba("auto", "run", "--dry-run", "--at", "2024-02-15T22:30:00Z")
    assert out.exit_code == 0, out.output
    assert out.output.splitlines()[0] == ("Dry run at 5:30 PM ET on Thu Feb 15 (4:30 PM CST). Nothing is downloaded, "
                                          "written or started.")
    assert "Decision: lock. 5 open; first tip 6:30 PM ET; lock run 1 of 4." in out.output
    assert not autorun.paths(nba.cfg).folder.exists() and nba.locked() == {}


@pytest.mark.parametrize("args", [["auto", "run", "--at", "2024-02-15T22:30:00Z"],
                                  ["auto", "run", "--dry-run", "--at", "tonight"]])
def test_auto_run_rejects_a_bad_at(args, nba):
    assert nba(*args).exit_code == 2


@pytest.mark.parametrize("at, zoned", [("2024-02-15T22:30:00", False), ("2024-02-15 22:30", False),
                                       ("2024-02-15T22:30:00Z", True), ("2024-02-15T16:30:00-06:00", True),
                                       ("2024-02-15T22:30:00+00:00", True)])
def test_auto_run_dry_run_says_when_at_gave_no_zone(at, zoned, nba, monkeypatch):
    monkeypatch.setattr(autorun, "git_check", lambda root: "")
    out = nba("auto", "run", "--dry-run", "--at", at)
    assert out.exit_code == 0, out.output
    note = "" if zoned else " (no zone given: read as UTC)"
    assert out.output.splitlines()[0] == (f"Dry run at 5:30 PM ET on Thu Feb 15 (4:30 PM CST){note}. "
                                          "Nothing is downloaded, written or started.")
    assert "Decision: lock. 5 open; first tip 6:30 PM ET; lock run 1 of 4." in out.output


def test_the_no_zone_note_ends_a_first_line_with_no_sentence_break(nba, monkeypatch):
    lives = []
    monkeypatch.setattr(autorun, "explain", lambda cfg, moment, live=False: lives.append(live)
                        or [f"Dry run at {moment:%H:%M %Z}", "Decision: wait."])
    out = nba("auto", "run", "--dry-run", "--at", "2024-02-15T22:30")
    assert out.output.splitlines() == ["Dry run at 22:30 UTC (no zone given: read as UTC)", "Decision: wait."]
    # Only a dry run of the present reads the run lock: who holds it now says nothing about another moment.
    assert nba("auto", "run", "--dry-run").exit_code == 0 and lives == [False, True]


def test_auto_run_without_dry_run_is_one_check_as_launchd_runs_it(nba, monkeypatch):
    calls = []
    monkeypatch.setattr(autorun_entry, "main", lambda argv: calls.append(argv) or 0)
    assert nba("auto", "run").exit_code == 0 and calls == [["run"]]


def test_auto_install_dry_run_prints_the_plist(nba, monkeypatch):
    monkeypatch.setattr(autorun, "git_check", lambda root: "")
    out = nba("auto", "install", "--dry-run")
    assert out.exit_code == 0, out.output
    assert "<key>ProgramArguments</key>" in out.output and "nbaforecast.autorun_entry" in out.output
    assert str(Path.home()) not in out.output and not launchd.plist_path().exists()
    assert "A real install would stop first" not in out.output


def test_auto_install_records_it_notifies_and_shows_the_status(nba, monkeypatch):
    seen, sent = [], []
    monkeypatch.setattr(launchd, "install", lambda root, database, lock, dry_run=False, say=print:
                        seen.append((root, database, dry_run)) or 0)
    monkeypatch.setattr(autorun, "git_commit", lambda root: "abc123")
    monkeypatch.setattr(autorun, "git_check", lambda root: "")
    monkeypatch.setattr(autorun_entry, "notify", lambda title, text: sent.append(text) or True)
    out = nba("auto", "install")
    assert out.exit_code == 0, out.output
    assert seen[0][1:] == (nba.cfg.database, False)
    (record,) = autorun_entry.read_records(autorun.paths(nba.cfg).runs)
    assert record == {"event": "installed", "at": "2024-02-15T12:00:00Z", "commit": "abc123"}
    assert len(sent) == 1 and "The automatic update is on" in out.output
    assert "Automatic update: off. nba auto install turns it on (macOS)." in out.output   # job_state is still the fake's


def test_auto_install_failure_stops_there(nba, monkeypatch):
    monkeypatch.setattr(autorun, "git_check", lambda root: "")
    monkeypatch.setattr(launchd, "install", lambda *a, **k: 1)
    out = nba("auto", "install")
    assert out.exit_code == 1 and not autorun.paths(nba.cfg).runs.exists()


# The job's git guard skips every run unless the copy it runs is on main with its code committed,
# so an install from a copy that isn't stops, unless --force is given.
GUARD_FIXES = [
    ("uncommitted changes in src, uv.lock", "Commit those changes (or undo them), then run nba auto install again."),
    ("the project is on branch after-monday, not main",
     "Run nba auto install in the copy of the project that is on main (git worktree list shows each copy and its "
     "branch), or switch this folder to main."),
    ("the project isn't on a branch (a detached HEAD)",
     "Run nba auto install in the copy of the project that is on main (git worktree list shows each copy and its "
     "branch), or switch this folder to main."),
    ("the developer tools (git) aren't installed",
     "Install them (xcode-select --install), then run nba auto install again."),
    ("git couldn't read the project", "Fix that, then run nba auto install again."),
]


@pytest.mark.parametrize("problem, fix", GUARD_FIXES)
def test_auto_install_stops_when_the_git_guard_would_skip_every_run(problem, fix, nba, monkeypatch):
    monkeypatch.setattr(autorun, "git_check", lambda root: problem)
    monkeypatch.setattr(launchd, "install", lambda *a, **k: pytest.fail("launchd.install was called"))
    out = nba("auto", "install")
    assert out.exit_code == 1, out.output
    assert out.output.splitlines() == [
        f"Can't install: {problem}.",
        "The job checks this before every run and skips the run when it fails, so it would save nothing.",
        f"{fix} To install anyway, add --force."]
    assert not autorun.paths(nba.cfg).runs.exists()


def test_auto_install_with_force_installs_anyway_without_asking_git(nba, monkeypatch):
    seen = []
    monkeypatch.setattr(autorun, "git_check", lambda root: pytest.fail("--force doesn't run the git guard"))
    monkeypatch.setattr(launchd, "install", lambda root, database, lock, dry_run=False, say=print:
                        seen.append(dry_run) or 0)
    monkeypatch.setattr(autorun, "git_commit", lambda root: "abc123")
    monkeypatch.setattr(autorun_entry, "notify", lambda title, text: True)
    out = nba("auto", "install", "--force")
    assert out.exit_code == 0, out.output
    assert seen == [False] and "The automatic update is on" in out.output and "Can't install" not in out.output
    assert [r["event"] for r in autorun_entry.read_records(autorun.paths(nba.cfg).runs)] == ["installed"]


def test_auto_install_dry_run_says_a_real_install_would_stop_for_the_git_guard(nba, monkeypatch):
    monkeypatch.setattr(autorun, "git_check", lambda root: "the project is on branch after-monday, not main")
    out = nba("auto", "install", "--dry-run")
    assert out.exit_code == 0, out.output
    assert "<key>ProgramArguments</key>" in out.output and not launchd.plist_path().exists()
    assert out.output.splitlines()[-1] == ("A real install would stop first: the project is on branch after-monday, "
                                           "not main, and the job would skip every run (--force installs anyway).")
    assert "A real install would stop first" not in nba("auto", "install", "--dry-run", "--force").output


def test_auto_remove_records_it(nba, monkeypatch):
    monkeypatch.setattr(launchd, "remove", lambda lock, say=print: say("The automatic update is off.") or 0)
    out = nba("auto", "remove")
    assert out.exit_code == 0 and "The automatic update is off." in out.output
    assert [r["event"] for r in autorun_entry.read_records(autorun.paths(nba.cfg).runs)] == ["removed"]


def test_auto_remove_that_fails_records_nothing(nba, monkeypatch):
    monkeypatch.setattr(launchd, "remove", lambda lock, say=print: 1)   # launchd kept the job loaded
    out = nba("auto", "remove")
    assert out.exit_code == 1 and not autorun.paths(nba.cfg).runs.exists()


@pytest.mark.parametrize("works, code", [(True, 0), (False, 1)])
def test_notify_test(works, code, nba, monkeypatch):
    monkeypatch.setattr(autorun_entry, "notify", lambda title, text: works)
    out = nba("auto", "notify-test")
    assert out.exit_code == code
    assert ("Sent a test notification" if works else "Couldn't run osascript") in out.output


def test_the_hidden_attempt_command_passes_its_options_through(nba, monkeypatch):
    seen = []
    before = signal.getsignal(signal.SIGTERM)

    def attempt(cfg, day, kind, **kwargs):
        seen.append((cfg, day, kind, kwargs, signal.getsignal(signal.SIGTERM)))
        return autorun.Outcome("refreshed", "6 downloads")

    monkeypatch.setattr(autorun, "attempt", attempt)
    out = nba("auto", "attempt", "--day", "2024-02-15", "--kind", "refresh", "--last-chance", "--run-id", "x1")
    assert out.exit_code == 0, out.output
    ((cfg, day, kind, kwargs, handler),) = seen
    assert (cfg, day, kind) == (nba.cfg, date(2024, 2, 15), "refresh")
    assert kwargs["last_chance"] is True and kwargs["run_id"] == "x1" and kwargs["show_checks"] is cli._print_checks
    assert handler is autorun.stop_on_sigterm and signal.getsignal(signal.SIGTERM) == before   # put back afterwards
    assert "Outcome: refreshed (6 downloads)" in out.output
    assert nba("auto", "attempt", "--day", "2024-02-15", "--kind", "other").exit_code == 2
    assert "attempt" not in nba("auto", "--help").output   # hidden: a check starts it
