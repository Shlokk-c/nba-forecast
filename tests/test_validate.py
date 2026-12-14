import io
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest
from conftest import BOS, LAL, MIN, NYK, df, game_rows, players_for
from rich.console import Console
from typer.testing import CliRunner

from nbaforecast import cli
from nbaforecast.config import load_config
from nbaforecast.data import store
from nbaforecast.data.transform import (
    TEAM_BOX_COLUMNS, build_games, normalize_player_log, normalize_team_log, team_seasons,
)
from nbaforecast.data.transform import ARENAS_CSV
from nbaforecast.data.validate import CHECK_NAMES, Issue, run_checks

TODAY = date(2024, 10, 30)  # during the 2024-25 season, so season-count checks don't apply


def load(conn, team_rows, player_rows):
    log = normalize_team_log(df(team_rows))
    store.upsert(conn, "games", build_games(log, None, set()), ["game_id"])
    store.upsert(conn, "team_box", log[TEAM_BOX_COLUMNS], ["game_id", "team_id"])
    store.upsert(conn, "player_box", normalize_player_log(df(player_rows)), ["game_id", "player_id"])
    store.upsert(conn, "team_seasons", team_seasons(log), ["season", "team_id"])
    store.replace_table(conn, "arenas", pd.read_csv(ARENAS_CSV))


def clean_data():
    teams = game_rows("0022400001", LAL, MIN, 110, 103) + game_rows("0022400002", BOS, NYK, 99, 101)
    players = (players_for("0022400001", LAL, 110) + players_for("0022400001", MIN, 103)
               + players_for("0022400002", BOS, 99) + players_for("0022400002", NYK, 101))
    return teams, players


def checks_failed(conn):
    return {i.check for i in run_checks(conn, TODAY)}


def test_clean_data_passes_every_check(conn):
    load(conn, *clean_data())
    assert run_checks(conn, TODAY) == []


def test_missing_team_row_is_caught(conn):
    teams, players = clean_data()
    load(conn, teams, players)
    conn.execute("DELETE FROM team_box WHERE game_id = '0022400001' AND team_id = ?", (MIN,))
    assert "two_rows_per_game" in checks_failed(conn)


def test_two_home_teams_is_caught(conn):
    teams, players = clean_data()
    teams[1]["MATCHUP"] = "MIN vs. LAL"
    load(conn, teams, players)
    assert "orphan_team_rows" in checks_failed(conn)


def test_score_mismatch_is_caught(conn):
    load(conn, *clean_data())
    conn.execute("UPDATE games SET home_pts = 111 WHERE game_id = '0022400001'")
    assert "scores_match" in checks_failed(conn)


def test_player_points_mismatch_is_caught(conn):
    teams, players = clean_data()
    players[0]["PTS"] += 2
    load(conn, teams, players)
    assert "player_points" in checks_failed(conn)


def test_short_season_is_caught(conn):
    teams = [dict(r, SEASON_ID="22015") for r in game_rows("0021500001", LAL, MIN, 100, 90)]
    players = players_for("0021500001", LAL, 100) + players_for("0021500001", MIN, 90)
    load(conn, teams, players)
    failed = checks_failed(conn)
    assert "season_game_count" in failed and "games_per_team" in failed


def test_unlisted_venue_city_is_flagged(conn):
    load(conn, *clean_data())
    conn.execute("UPDATE games SET arena_city = 'Abu Dhabi' WHERE game_id = '0022400001'")
    assert "unlisted_venue" in checks_failed(conn)


def test_wrong_team_id_in_arena_table_is_caught(conn):
    load(conn, *clean_data())
    conn.execute("DELETE FROM arenas WHERE team_abbr = 'LAL'")
    assert "arena_coverage" in checks_failed(conn)


# --- how `nba check` shows the issues --------------------------------------------------------

def issue(check, detail, severity="warning"):
    return Issue(check, severity, detail)


CURRENT = [issue("scores_match", "game 0022600100: score doesn't match team rows", "error"),
           issue("player_minutes", "game 0022600231 DEN: players 242 min, team 168 min"),
           issue("unlisted_venue", "Abu Dhabi: 2 game(s) from 2026-10-06, not in arenas.csv"),
           issue("a_later_check", "a detail that names no season")]   # can't be folded: listed with this season's
OLDER = [issue("player_minutes", f"game 00206000{n:02d} NOK: players 130 min, team 240 min") for n in range(3)] + [
    issue("player_points", "game 0020600020 NOK: players total 98, team 100"),
    issue("player_minutes", "game 0021000542 DAL: players 234 min, team 240 min"),
    issue("season_game_count", "2011-12: 989 regular-season games, expected 990", "error"),
    issue("games_per_team", "2012: BOS played 80 games, expected 81", "error"),
    issue("player_minutes", "game 0040500101 MIA: players 200 min, team 265 min")]   # 2005-06 playoffs
FOLDED = ["2012-13: 1 games_per_team error", "2011-12: 1 season_game_count error",
          "2010-11: 1 player_minutes warning", "2006-07: 1 player_points warning, 3 player_minutes warnings",
          "2005-06: 1 player_minutes warning"]


def report(monkeypatch, issues, every=False):
    """`nba check`'s report for `issues` in 2026-27, as plain text: the table, and the lines under it."""
    monkeypatch.setattr(cli, "console", Console(width=80, record=True, file=io.StringIO()))
    cli._print_check_report(issues, 2026, every=every)
    text = cli.console.export_text()
    return text[:text.index("┘") + 1], text[text.index("┘") + 2:].splitlines()


def test_check_lists_this_seasons_issues_first_and_folds_each_older_season_into_one_line(monkeypatch):
    table, lines = report(monkeypatch, OLDER[:4] + CURRENT + OLDER[4:])
    assert lines == ["This season (2026-27): 1 error, 3 warnings",
                     "  scores_match: game 0022600100: score doesn't match team rows",
                     "  player_minutes: game 0022600231 DEN: players 242 min, team 168 min",
                     "  unlisted_venue: Abu Dhabi: 2 game(s) from 2026-10-06, not in arenas.csv",
                     "  a_later_check: a detail that names no season",
                     *FOLDED,
                     "Older seasons show one line each: `nba check --all` lists their issues."]
    for row in ("│ scores_match        │    1 error │", "│ player_points       │  1 warning │",
                "│ player_minutes      │ 6 warnings │", "│ stale_scheduled     │       pass │"):
        assert row in table   # every season's issues, counted with the right plural


def test_check_all_lists_every_issue_once_under_its_season(monkeypatch):
    _, lines = report(monkeypatch, OLDER + CURRENT, every=True)
    for i in OLDER + CURRENT:
        assert lines.count(f"  {i.check}: {i.detail}") == 1, i
    assert len(lines) == 1 + len(FOLDED) + len(OLDER + CURRENT)
    assert [line for line in lines if not line.startswith("  ")] == ["This season (2026-27): 1 error, 3 warnings",
                                                                     *FOLDED]
    after = lines.index("2006-07: 1 player_points warning, 3 player_minutes warnings")
    assert lines[after + 1:after + 5] == [f"  {i.check}: {i.detail}" for i in OLDER[:4]]


def test_check_shows_15_of_this_seasons_issues_and_says_when_it_has_none(monkeypatch):
    many = [issue("player_minutes", f"game 00226{n:05d} BOS: players 200 min, team 240 min") for n in range(20)]
    _, lines = report(monkeypatch, many)
    assert lines == ["This season (2026-27): 20 warnings", *(f"  player_minutes: {i.detail}" for i in many[:15]),
                     "  ...and 5 more (run `nba check --all`)"]
    _, lines = report(monkeypatch, many, every=True)
    assert len(lines) == 21
    _, lines = report(monkeypatch, OLDER[4:5])
    assert lines == ["This season (2026-27): no issues", "2010-11: 1 player_minutes warning",
                     "Older seasons show one line each: `nba check --all` lists their issues."]
    table, lines = report(monkeypatch, [])
    assert lines == [] and table.count("pass") == len(CHECK_NAMES)


@pytest.mark.parametrize("detail, season", [
    ("game 0022600231 DEN: players 242 min, team 168 min", 2026),
    ("team rows for game 0029600001 but no game record", 1996),
    ("game 0042500101 is recorded as a tie", 2025),
    ("2011-12: 989 regular-season games, expected 990", 2011),
    ("2012: BOS played 80 games, expected 81", 2012),
    ("Abu Dhabi: 2 game(s) from 2026-10-06, not in arenas.csv", 2026),
    ("Mexico City: 1 game(s) from 2026-06-30, not in arenas.csv", 2025),
    ("no season here", None),
    ("a date that isn't one: 2026-13-45", None)])
def test_an_issues_season_is_read_from_its_text(detail, season):
    assert cli._issue_season(detail, 2026) == season


def test_nba_check_fails_only_on_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_config", lambda: replace(load_config(), database=tmp_path / "nba.sqlite"))
    monkeypatch.setattr(cli, "console", Console(width=80))
    real = cli.current_season
    monkeypatch.setattr(cli, "current_season", lambda day=None: real(day) if day else 2026)   # today: in 2026-27
    for issues, code in ((OLDER + CURRENT, 1), (CURRENT[1:], 0), ([], 0)):
        monkeypatch.setattr(cli, "run_checks", lambda conn, found=issues: list(found))
        for args in (["check"], ["check", "--all"]):
            out = CliRunner().invoke(cli.app, args)
            assert out.exit_code == code and type(out.exception) in (type(None), SystemExit), out.output
            assert ("This season (2026-27):" in out.output) == bool(issues)
            assert out.output.count("Data checks") == 1


# Nineteen issues, as `nba update` and the automatic update's log show them: _print_checks (the
# job's runs pass it to autorun.attempt) prints exactly this, as it did before `nba check` changed.
LOGGED = """\
             Data checks             
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┓
┃ Check               ┃      Result ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━┩
│ two_rows_per_game   │        pass │
│ orphan_team_rows    │        pass │
│ scores_match        │    1 errors │
│ no_ties             │        pass │
│ season_game_count   │        pass │
│ games_per_team      │        pass │
│ missing_player_rows │        pass │
│ player_points       │        pass │
│ player_minutes      │ 18 warnings │
│ cup_game_count      │        pass │
│ arena_coverage      │        pass │
│ unlisted_venue      │        pass │
│ stale_scheduled     │        pass │
└─────────────────────┴─────────────┘
  scores_match: game 0022600100: score doesn't match team rows
""" + "".join(f"  player_minutes: game 00205{n:05d} BOS: players 200 min, team 240 min\n" for n in range(14)) + """\
  ...and 4 more (run `nba check --all`)
"""


def test_the_logs_data_checks_are_unchanged(monkeypatch):
    issues = ([issue("scores_match", "game 0022600100: score doesn't match team rows", "error")]
              + [issue("player_minutes", f"game 00205{n:05d} BOS: players 200 min, team 240 min") for n in range(17)]
              + [issue("player_minutes", "game 0022600231 DEN: players 242 min, team 168 min")])
    monkeypatch.setattr(cli, "run_checks", lambda conn: list(issues))
    monkeypatch.setattr(cli, "console", Console(width=80, record=True, file=io.StringIO()))
    assert cli._print_checks(None) == 1
    assert cli.console.export_text() == LOGGED
