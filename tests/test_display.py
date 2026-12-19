"""How results are shown: projected scores, final scores in the log, the playoff tables' order,
and `nba today` grading a past day on the forecasts saved before tip-off. (The dashboard page's
playoff order and grading are checked in test_dashboard_page.py.)"""

import io
import re
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
from rich.cells import cell_len
from rich.console import Console
from test_dashboard import fake_league, log_state
from test_forecast import SETTINGS, at, league_in
from typer.testing import CliRunner

from nbaforecast import cli, forecast
from nbaforecast.config import load_config
from nbaforecast.data import store
from nbaforecast.models.elo import run_elo


def test_projected_score_never_shows_a_favourite_tied():
    assert forecast.projected_score(113.3, 112.8) == (114, 113), "home a half point ahead: a point ahead, not 113-113"
    assert forecast.projected_score(112.8, 113.3) == (113, 114)
    assert forecast.projected_score(116.35, 109.65) == (116, 110), "no tie: each side rounded as before"
    assert forecast.projected_score(113.0, 113.0) == (113, 113), "only an exact tie shows as one"
    assert forecast.projected_score(None, 110.0) is None and forecast.projected_score(float("nan"), 110.0) is None


def cli_on(db, monkeypatch, *args):
    monkeypatch.setattr(cli, "load_config", lambda: replace(load_config(), database=db))
    monkeypatch.setattr(cli, "console", Console(width=200))
    out = CliRunner().invoke(cli.app, list(args))
    assert out.exit_code == 0, out.output
    return out.output


def test_the_log_prints_whole_scores_while_games_are_pending(tmp_path, monkeypatch):
    db = tmp_path / "nba.sqlite"
    conn = store.connect(db)
    games = league_in(conn)
    forecast.lock_predictions(conn, run_elo(games, SETTINGS).predictions, SETTINGS, now_utc=at("2023-10-28T12:00:00"))
    gid = conn.execute("SELECT game_id FROM predictions ORDER BY game_id").fetchone()[0]
    with conn:   # one game final, the other locked ones still pending
        conn.execute("UPDATE games SET status = 'final', home_pts = 110, away_pts = 100 WHERE game_id = ?", (gid,))
    conn.close()
    output = cli_on(db, monkeypatch, "log", "--model", "elo")
    assert "100–110" in output and "pending" in output and ".0–" not in output


def test_playoff_tables_list_teams_by_projected_record(tmp_path, monkeypatch):
    # Title odds and records disagree: IND has a sliver of a title chance, CHI none, but CHI projects better.
    teams = [(1, "IND", 28.4, 0.04, 0.001), (2, "CHI", 32.6, 0.15, 0.0), (3, "BOS", 54.2, 1.0, 0.12),
             (4, "NYK", 52.1, 0.99, 0.08), (5, "DET", 52.9, 0.99, 0.07)]
    odds = pd.DataFrame([{"team_id": t, "conference": "East", "wins": w, "wins_low": w - 6, "wins_high": w + 6,
                          "make_playoffs": p, "playin": 0.1, "second_round": p / 2, "conf_finals": p / 4,
                          "finals": p / 8, "title": title} for t, _, w, p, title in teams])
    monkeypatch.setattr(forecast, "season_odds", lambda conn, cfg, sims=None: (
        SimpleNamespace(odds=odds, sims=1000, tau=2.0), SimpleNamespace(played=[])))
    monkeypatch.setattr(forecast, "team_lookup", lambda conn: {t: {"abbr": a, "name": a} for t, a, *_ in teams})
    output = cli_on(tmp_path / "nba.sqlite", monkeypatch, "playoffs", "--conference", "East")
    assert re.findall(r"│ ([A-Z]{3}) ", output) == ["BOS", "DET", "NYK", "CHI", "IND"]


# Two forecasts saved before tip-off on Nov 28, 2026 (the real rows): HOU 72% at home, OKC 85% on the road.
SAVED_HOME_PICK, SAVED_ROAD_PICK = (0.7207723009900601, 7.548271210564973), (0.1544759855943952, -13.12476413225189)


def test_today_for_a_past_day_grades_the_forecast_saved_before_tip_off(tmp_path, monkeypatch):
    # A played day whose saved forecasts differ from the newest ones the table shows:
    # one saved pick won where the newest pick lost, one lost where the newest won, the rest weren't saved.
    db = tmp_path / "nba.sqlite"
    cfg, first_unplayed = fake_league(db)
    conn = store.connect(db)
    newest = forecast.run_models(conn, cfg, include_margin2=False)["margin"].predictions
    played = newest[newest["status"] == "final"]
    right = (played["home_prob"] >= 0.5) == (played["home_pts"] > played["away_pts"])
    day = max(d for d, ok in right.groupby(played["game_date"]) if ok.any() and not ok.all())
    assert day > "2023-11-05"   # Eastern standard time: 17:05 UTC is 12:05 PM
    games = played[played["game_date"] == day]
    won, lost = games[~right[games.index]].iloc[0], games[right[games.index]].iloc[0]   # by the saved pick
    abbr = lambda tid: f"T{tid % 100}"
    lines = {}
    for g, picks_winner in ((won, True), (lost, False)):
        home_wins = g.home_pts > g.away_pts
        prob, margin = SAVED_HOME_PICK if home_wins == picks_winner else SAVED_ROAD_PICK
        conn.execute("INSERT INTO predictions VALUES (?, 'margin', ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, '{}')",
                     (g.game_id, f"{day}T17:05:00Z", g.tip_utc, day, int(g.home_team_id), int(g.away_team_id), prob,
                      margin, g.data_through))
        team = abbr(g.home_team_id) if prob >= 0.5 else abbr(g.away_team_id)
        saved = f"{team} {'72%' if prob >= 0.5 else '85%'} · {team} {'−7.5' if prob >= 0.5 else '−13.1'}"
        lines[g.game_id] = (f"  {abbr(g.away_team_id)} @ {abbr(g.home_team_id)}: locked before tip-off, 12:05 PM ET: "
                            f"{saved} · the numbers above are the latest forecast")
    conn.commit()
    conn.close()
    monkeypatch.setattr(forecast, "utc_now", lambda: datetime.fromisoformat(f"{first_unplayed}T12:00:00+00:00"))
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "console", Console(width=250))
    before = log_state(db)
    out = CliRunner().invoke(cli.app, ["today", "--date", day])
    assert out.exit_code == 0, out.output
    assert log_state(db) == before   # the saved rows are unchanged (today's games were already saved)
    output = out.output.splitlines()
    row = lambda g: next(line for line in output if f"│ {abbr(g.away_team_id)} @ {abbr(g.home_team_id)} " in line)
    score = lambda g: f"{int(g.away_pts)}–{int(g.home_pts)}"
    assert row(won).rstrip().endswith(f" {score(won)} hit │") and row(lost).rstrip().endswith(f" {score(lost)} miss │")
    others = games[~games["game_id"].isin([won.game_id, lost.game_id])]
    assert len(others) == 3 and all(row(g).rstrip().endswith(f" {score(g)} (not locked) │") for g in others.itertuples())
    assert lines[won.game_id] in output and lines[lost.game_id] in output
    assert "Finished games are graded on the forecast saved before tip-off." in " ".join(out.output.split())


# --- `nba today` in a normal Terminal window, which opens 80 columns wide ---------------------

def cells(line, bar):
    return [c.strip() for c in line.strip()[1:-1].split(bar)]


def table_in(lines):
    """A printed table's header and rows as lists of cells; a row wrapped onto more lines is joined up."""
    header = next(cells(line, "┃") for line in lines if line.startswith("┃"))
    rows = []
    for line in (line for line in lines if line.startswith("│")):
        row = cells(line, "│")
        if row[0] or not rows:
            rows.append(row)
        else:
            rows[-1] = [f"{a} {b}".strip() for a, b in zip(rows[-1], row)]
    return header, [dict(zip(header, row)) for row in rows]


def test_today_fits_an_80_column_window(tmp_path, monkeypatch):
    db = tmp_path / "nba.sqlite"
    cfg, first_unplayed = fake_league(db)
    with closing(sqlite3.connect(db)) as conn:
        last_night = conn.execute("SELECT MAX(game_date) FROM games WHERE status = 'final'").fetchone()[0]
    monkeypatch.setattr(forecast, "utc_now", lambda: datetime.fromisoformat(f"{first_unplayed}T12:00:00+00:00"))
    monkeypatch.setattr(cli, "load_config", lambda: cfg)

    def today(width, *args):
        monkeypatch.setattr(cli, "console", Console(width=width))
        out = CliRunner().invoke(cli.app, ["today", *args])
        assert out.exit_code == 0, out.output
        return out.output.splitlines()

    reasons = []
    for args in ((), ("--date", last_night)):   # tonight's games, then last night's finished ones
        wide, narrow = today(200, *args), today(80, *args)
        header, games = table_in(wide)   # 200 columns: the table as it has always been, Why in it
        assert header == ["Tip (ET)", "Matchup", "Win prob", "Elo", "Spread", "Proj.", "Why", "Result"]
        assert len(games) == 5 and "Why, in points for each pick:" not in wide
        reasons += [g["Why"] for g in games]
        finished = all(g["Result"] for g in games)
        assert finished == bool(args)

        assert all(cell_len(line) <= 80 for line in narrow) and "…" not in "\n".join(narrow)
        header, shown = table_in(narrow)   # 80 columns: no Why, a Result column only once games are final
        assert header == ["Tip (ET)", "Matchup", "Win prob", "Elo", "Spread"] + (
            ["Result"] if finished else ["Proj."])
        assert shown == [{col: g[col] for col in header} for g in games]   # every cell whole, Spread and Elo too
        below = narrow.index("Why, in points for each pick:")
        assert narrow[below + 1:below + 6] == [
            f"  {g['Matchup']}: {g['Why']}" + (f" (projected {g['Proj.']})" if finished else "") for g in games]
    assert any("−" in why for why in reasons)   # a minus as Spread writes it, −3.7, never -3.7
    assert not any(re.search(r"(^|\s)-\d", why) for why in reasons)


TITLE = "Sunday, Dec 13 · 3 games · margin model · results through 2026-12-12"
COLUMNS = ["Tip (ET)", "Matchup", "Win prob", "Elo", "margin2", "Spread", "Proj.", "Why", "Result"]
GAMES = [("3:00 PM", "BOS @ BKN", "BOS 81%", "80%", "78%", "BOS −11.2", "107–118", "+7.5 strength, +3.1 rest, −1.2 injuries"),
         ("7:30 PM", "TOR @ OKC", "OKC 88%", "84%", "90%", "OKC −13.5", "104–118", "+9.9 strength, +2.3 home, +1.1 form"),
         ("10:00 PM", "HOU @ LAC", "HOU 55%", "48%", "61%", "HOU −1.5", "112–110", "+2.1 strength, −2.3 road, +1.3 rest")]
FINALS = ["110–121 [green]hit[/]", "117–110 [dim](not locked)[/]", "115–112 [red]miss[/]"]   # as _grade marks them


def slate(cup=False, finals=False):
    """`nba today`'s rows for three games with margin2's column, as the command builds them."""
    rows = []
    for (tip, game, *numbers), final in zip(GAMES, FINALS):
        tag = " · Cup" if cup else ""
        rows.append(dict(zip(COLUMNS, [tip, game + tag, *numbers, final if finals else ""]), game=game, tag=tag))
    return rows


def printed(rows, width):
    """What `nba today` prints for `rows` in a window `width` columns wide: the table, then the lines under it."""
    table, under = cli._today_layout(TITLE, COLUMNS, rows, width)
    console = Console(width=width, record=True, file=io.StringIO())
    console.print(table)
    for line in under:
        console.print(line, highlight=False)
    return console.export_text().splitlines()


def test_a_narrow_today_moves_what_doesnt_fit_under_the_table():
    lines = printed(slate(), 80)   # tonight, with margin2's column: only Why moves
    header, rows = table_in(lines)
    assert header == ["Tip (ET)", "Matchup", "Win prob", "Elo", "margin2", "Spread", "Proj."]
    assert [r["Spread"] for r in rows] == ["BOS −11.2", "OKC −13.5", "HOU −1.5"]
    assert lines[-4:] == ["Why, in points for each pick:", "  BOS @ BKN: +7.5 strength, +3.1 rest, −1.2 injuries",
                          "  TOR @ OKC: +9.9 strength, +2.3 home, +1.1 form",
                          "  HOU @ LAC: +2.1 strength, −2.3 road, +1.3 rest"]

    lines = printed(slate(cup=True, finals=True), 80)   # a Cup night, played: the tags and projections move too
    header, rows = table_in(lines)
    assert header == ["Tip (ET)", "Matchup", "Win prob", "Elo", "margin2", "Spread", "Result"]
    assert [r["Matchup"] for r in rows] == ["BOS @ BKN", "TOR @ OKC", "HOU @ LAC"]
    assert [r["Result"] for r in rows] == ["110–121 hit", "117–110 (not locked)", "115–112 miss"]   # wrapped, whole
    assert lines[-3:] == ["  BOS @ BKN · Cup: +7.5 strength, +3.1 rest, −1.2 injuries (projected 107–118)",
                          "  TOR @ OKC · Cup: +9.9 strength, +2.3 home, +1.1 form (projected 104–118)",
                          "  HOU @ LAC · Cup: +2.1 strength, −2.3 road, +1.3 rest (projected 112–110)"]
    for lines in (printed(slate(), 80), printed(slate(cup=True, finals=True), 80)):
        assert all(cell_len(line) <= 80 for line in lines) and "…" not in "\n".join(lines)

    lines = printed(slate(finals=True), 70)   # too narrow to wrap a Result between words: it moves as well
    header, rows = table_in(lines)
    assert header == ["Tip (ET)", "Matchup", "Win prob", "Elo", "margin2", "Spread"] and "…" not in "\n".join(lines)
    under = lines[lines.index("Why, in points for each pick:") + 1:]   # lines this long wrap
    assert " ".join(" ".join(under).split()) == (
        "BOS @ BKN: +7.5 strength, +3.1 rest, −1.2 injuries (projected 107–118) · final 110–121 hit "
        "TOR @ OKC: +9.9 strength, +2.3 home, +1.1 form (projected 104–118) · final 117–110 (not locked) "
        "HOU @ LAC: +2.1 strength, −2.3 road, +1.3 rest (projected 112–110) · final 115–112 miss")


def test_a_very_narrow_today_cuts_cells_rather_than_columns():
    lines = printed(slate(cup=True, finals=True), 60)
    header, rows = table_in(lines)
    assert len(header) == 6 and len(rows) == 3 and all(cell_len(line) <= 60 for line in lines)
    table = [line for line in lines if line[:1] in "┏┃┡│└"]
    assert all(line.rstrip()[-1] in "┓┃┩│┘" for line in table)   # every row ends at the table's right edge


def test_a_wide_today_is_the_table_it_always_was():
    rows = slate(cup=True, finals=True)
    table, under = cli._today_layout(TITLE, COLUMNS, rows, 120)
    assert under == [] and [c.header for c in table.columns] == COLUMNS
    assert [c.no_wrap for c in table.columns] == [col != "Why" for col in COLUMNS]
    assert all(c.min_width is None for c in table.columns) and table.min_width is None


def test_reasons_are_signed_as_the_spread_is():
    assert [cli._signed(p) for p in (7.46, -1.34, 0.0, -12.0)] == ["+7.5", "−1.3", "+0.0", "−12.0"]


def test_the_log_pairs_forecasts_saved_inside_one_automatic_run(tmp_path, monkeypatch):
    # margin2 saved 42 minutes after margin. Alone, that's two runs; inside one automatic run of the
    # job's runs.jsonl (the Mac slept in it), it's one, and the games are compared.
    from nbaforecast import autorun_entry
    db = tmp_path / "nba.sqlite"
    conn = store.connect(db)
    games = league_in(conn)
    forecast.lock_predictions(conn, run_elo(games, SETTINGS).predictions, SETTINGS, now_utc=at("2023-10-28T12:00:00"))
    with conn:
        for model, locked in (("margin", "2023-10-28T12:00:00Z"), ("margin2", "2023-10-28T12:42:24Z")):
            conn.execute("INSERT INTO predictions SELECT game_id, ?, ?, tip_utc, game_date, home_team_id, away_team_id, "
                         "0.6, 2.5, 112, 109, NULL, '{}' FROM games WHERE game_id IN "
                         "(SELECT game_id FROM predictions WHERE model = 'elo')", (model, locked))
    shared = conn.execute("SELECT COUNT(*) FROM predictions WHERE model = 'margin'").fetchone()[0]
    conn.close()
    cfg_main = replace(load_config(), database=db, main_model="margin")
    monkeypatch.setattr(cli, "load_config", lambda: cfg_main)
    monkeypatch.setattr(cli, "console", Console(width=200))
    log = lambda: CliRunner().invoke(cli.app, ["log", "--model", "margin"]).output
    assert f"; {shared} saved in different runs, so not compared" in log()
    runs = tmp_path / "auto" / "runs.jsonl"
    autorun_entry.append_record(runs, {"event": "start", "run_id": "a", "kind": "lock", "at": "2023-10-28T11:59:00Z"})
    autorun_entry.append_record(runs, {"event": "end", "run_id": "a", "kind": "lock", "at": "2023-10-28T12:43:00Z"})
    assert "different runs" not in log()


# --- a game the regular save missed, graded on the automatic update's backup save --------------------

def saved_copy(conn, table, model, locked, prob, game_id):
    """A made-up forecast of `model` for this stored game, saved to `table` at `locked` (UTC)."""
    conn.execute(f"INSERT INTO {table} SELECT game_id, ?, ?, tip_utc, game_date, home_team_id, away_team_id, ?, 2.5, "
                 "112, 109, NULL, '{}' FROM games WHERE game_id = ?", (model, locked, prob, game_id))


def test_the_log_marks_a_game_graded_on_its_backup_and_compares_the_backups_apart(tmp_path, monkeypatch):
    # Oct 28, 2023: margin and margin2 saved a backup of the day's 3 games at noon ET. The regular save came for
    # the first two (margin2's for the first only). The third is graded on margin's backup; the games the regular
    # saves don't pair are compared on their backups, on a line of their own, outside the switch rule.
    db = tmp_path / "nba.sqlite"
    conn = store.connect(db)
    games = league_in(conn)
    forecast.lock_predictions(conn, run_elo(games, SETTINGS).predictions, SETTINGS, now_utc=at("2023-10-28T12:00:00"))
    ids = [r[0] for r in conn.execute("SELECT game_id FROM predictions WHERE model = 'elo' ORDER BY game_id")]
    with conn:
        for gid in ids:
            saved_copy(conn, forecast.BACKUP_TABLE, "margin", "2023-10-28T16:00:00Z", 0.6, gid)
            saved_copy(conn, forecast.BACKUP_TABLE, "margin2", "2023-10-28T16:00:30Z", 0.7, gid)
        for gid in ids[:2]:
            saved_copy(conn, "predictions", "margin", "2023-10-28T22:30:00Z", 0.55, gid)
        saved_copy(conn, "predictions", "margin2", "2023-10-28T22:30:30Z", 0.65, ids[0])
        conn.execute("UPDATE games SET status = 'final', home_pts = 110, away_pts = 100 WHERE game_id = ?", (ids[2],))
    conn.close()
    lines = cli_on(db, monkeypatch, "log", "--model", "margin").splitlines()
    rows = [line for line in lines if line.startswith("│")]
    assert len(rows) == 3 and sum("(backup)" in row for row in rows) == 1
    assert next(row for row in rows if "100–110" in row).rstrip().endswith(" hit (backup) │")
    assert ("(backup): the game has no regular save from before tip-off, so the backup saved earlier that day is "
            "graded.") in lines
    main = next(i for i, line in enumerate(lines) if line.startswith("margin vs margin2 on 0 games"))
    assert lines[main + 1] == ("Backup saves (not counted toward the switch rule): margin vs margin2 on 1 graded "
                               "game: Brier 0.1600 vs 0.0900 (difference -0.0700); 1 more pending")
    assert lines[main + 2].startswith("Switch rule") and "not yet: 0 of 500 shared games" in lines[main + 2]


def test_today_grades_a_game_the_regular_save_missed_on_its_backup(tmp_path, monkeypatch):
    # The last played day: one game has margin's regular save (its backup goes unused), another only the backup,
    # saved at 12:05 PM ET with the other team picked. That one is graded on the backup, and says so.
    db = tmp_path / "nba.sqlite"
    cfg, first_unplayed = fake_league(db)
    conn = store.connect(db)
    newest = forecast.run_models(conn, cfg, include_margin2=False)["margin"].predictions
    played = newest[newest["status"] == "final"]
    day = played["game_date"].max()
    regular, backed = played[played["game_date"] == day].iloc[:2].itertuples()
    abbr = lambda tid: f"T{tid % 100}"
    prob, margin = SAVED_ROAD_PICK if backed.home_prob >= 0.5 else SAVED_HOME_PICK   # the newest pick's other team
    row = "INSERT INTO {} VALUES (?, 'margin', ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, '{{}}')"
    for table, g, p, m in (("predictions", regular, regular.home_prob, regular.home_margin),
                           (forecast.BACKUP_TABLE, regular, 0.5, 0.0), (forecast.BACKUP_TABLE, backed, prob, margin)):
        conn.execute(row.format(table), (g.game_id, f"{day}T17:05:00Z", g.tip_utc, day, int(g.home_team_id),
                                         int(g.away_team_id), p, m, g.data_through))
    conn.commit()
    conn.close()
    monkeypatch.setattr(forecast, "utc_now", lambda: datetime.fromisoformat(f"{first_unplayed}T12:00:00+00:00"))
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "console", Console(width=250))
    out = CliRunner().invoke(cli.app, ["today", "--date", day])
    assert out.exit_code == 0, out.output
    output = out.output.splitlines()
    cells = lambda g: next(line for line in output if f"│ {abbr(g.away_team_id)} @ {abbr(g.home_team_id)} " in line)
    won = (prob >= 0.5) == (backed.home_pts > backed.away_pts)
    assert cells(backed).rstrip().endswith(f" {'hit' if won else 'miss'} (backup) │")
    assert "(backup)" not in cells(regular) and cells(regular).rstrip().endswith(("hit │", "miss │"))
    team = abbr(backed.home_team_id) if prob >= 0.5 else abbr(backed.away_team_id)
    pick = f"{team} {max(prob, 1 - prob):.0%} · {team} −{abs(margin):.1f}"
    assert (f"  {abbr(backed.away_team_id)} @ {abbr(backed.home_team_id)}: backup saved before tip-off, 12:05 PM ET: "
            f"{pick} · the numbers above are the latest forecast") in output
    said = " ".join(out.output.split())
    assert ("Finished games are graded on the forecast saved before tip-off; (backup) marks one the regular save "
            "missed, graded on the backup saved earlier that day.") in said
    assert any(line.startswith("Locked for ") and "margin 1/5 (backup 1)" in line for line in output)
