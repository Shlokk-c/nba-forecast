"""`nba --help` as a newcomer reads it in a normal 80-column Terminal window: the commands in
three groups (Every day, Check the data, Research) with the ones to start with named under
them, and `nba log`'s plain sentences about the head-to-head. Nothing here reads a database."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import typer.rich_utils
from typer.main import get_command
from typer.testing import CliRunner

from nbaforecast import autorun, cli, forecast

PANELS = {"Every day": ["today", "log", "dashboard", "update", "status", "auto"],
          "Check the data": ["check", "games", "injuries", "odds"],
          "Research": ["backtest", "inputs", "tune", "playoffs", "cup"]}


@pytest.fixture
def nba_help(monkeypatch):
    """`nba ... --help` at 80 columns, as `nba` (not the test runner's name)."""
    monkeypatch.setattr(typer.rich_utils, "MAX_WIDTH", 80)

    def run(*args):
        out = CliRunner().invoke(cli.app, [*args, "--help"], prog_name="nba")
        assert out.exit_code == 0, out.output
        return out.output
    return run


def panels(output: str) -> dict[str, list[str]]:
    """Each boxed panel's title and the command names listed in it, in order."""
    found, title = {}, None
    for line in output.splitlines():
        if line.startswith("╭─ "):
            title = line[3:].split(" ─")[0]
            found[title] = []
        elif line.startswith("╰"):
            title = None
        elif title is not None and line[2:3].strip():   # a name starts the row; a wrapped line starts with spaces
            found[title].append(line[2:].split()[0])
    return found


def test_the_help_groups_every_command_and_says_where_to_start(nba_help):
    out = nba_help()
    assert panels(out) == {"Options": ["--install-completion", "--show-completion", "--help"], **PANELS}
    assert list(panels(out))[1:] == list(PANELS)   # in this order, with no "Commands" panel left over
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    assert lines[-1] == "Start here: nba today, nba dashboard, nba log."
    assert lines[0] == "Usage: nba [OPTIONS] COMMAND [ARGS]..."
    assert max(len(line) for line in out.splitlines()) <= 80


def test_every_command_has_a_group_and_a_place_in_the_order():
    group = get_command(cli.app)
    listed = [name for names in PANELS.values() for name in names]
    assert sorted(group.commands) == sorted(listed)   # nothing missing, nothing extra
    assert all(group.commands[name].rich_help_panel for name in listed)
    assert set(cli.HELP_ORDER) == set(listed) - {"auto"}
    assert [info.name or info.callback.__name__ for info in cli.app.registered_commands] == list(cli.HELP_ORDER)


def test_the_hidden_attempt_command_stays_out_of_the_help(nba_help):
    assert "attempt" not in nba_help("auto")
    assert "attempt" in get_command(cli.app).commands["auto"].commands   # still there for the job to start


@pytest.mark.parametrize("command, flag", [("update", "--rebuild"), ("injuries", "--backfill")])
def test_on_off_options_are_single_flags(command, flag, nba_help):
    out = nba_help(command)
    assert flag in out and f"--no-{flag[2:]}" not in out and "[default: no-" not in out


@pytest.mark.parametrize("command, first", [
    ("update", "Download new games and save today's forecasts."),
    ("today", "Today's forecasts, with the reasons for each pick.")])
def test_update_and_today_start_with_one_sentence(command, first, nba_help):
    assert first in nba_help()   # the whole line in the list, with the details only in the command's own help
    own = [line.strip() for line in nba_help(command).splitlines() if line.strip()]
    assert own[1] == first and len(own[2]) <= 80


def test_the_rebuild_flag_still_reaches_the_update(monkeypatch):
    seen = []
    monkeypatch.setattr(autorun, "paths", lambda cfg: SimpleNamespace(lock=None))
    monkeypatch.setattr(autorun, "run_lock", lambda *a, **k: nullcontext())
    monkeypatch.setattr(cli, "load_config", lambda: None)
    monkeypatch.setattr(cli, "_update", lambda cfg, rebuild, save_now: seen.append((rebuild, save_now)) or (0, False))
    for args, expected in ((["update"], (False, False)), (["update", "--rebuild"], (True, False)),
                           (["update", "--rebuild", "--save-now"], (True, True))):
        assert CliRunner().invoke(cli.app, args).exit_code == 0
        assert seen.pop() == expected
    assert CliRunner().invoke(cli.app, ["update", "--no-rebuild"]).exit_code == 2   # no such option now


# --- `nba log`'s head-to-head, said plainly ----------------------------------------------------

def rule(decided=False, applies=True):
    return {"min_games": forecast.SWITCH_MIN_SHARED_GAMES, "decided": decided, "applies": applies}


def test_the_shared_games_sentence_says_what_the_dashboard_says():
    assert cli._shared_so_far(10, rule()) == ("Shared games so far: 10 of the 500 that decide the switch; "
                                              "too early to call.")
    assert cli._shared_so_far(530, rule(decided=True)) == ("Shared games so far: 530. The switch was decided on the "
                                                           "first 500: see the switch rule below.")
    assert len(cli._shared_so_far(499, rule())) <= 80


@pytest.mark.parametrize("pending, apart, gone", [(0, 0, 0), (4, 0, 0), (0, 1, 0), (4, 1, 2), (0, 3, 1)])
def test_games_saved_apart_are_spelled_out_and_nothing_else_changes(pending, apart, gone):
    h2h = {"pending": pending, "apart": apart, "gone": gone}
    plain = forecast.head_to_head_extras(h2h).replace("locked in different runs (left out)",
                                                      "saved more than 15 minutes apart, so not compared")
    assert cli._left_out(h2h) == plain
    assert "different runs" not in cli._left_out(h2h)
    if apart:
        assert f"; {apart} saved more than 15 minutes apart, so not compared" in cli._left_out(h2h)
