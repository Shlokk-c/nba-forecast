"""The `nba` command. Start here: nba today, nba dashboard, nba log.

Every day
    nba today             today's forecasts, with the reasons (saved to the prediction log before tip-off)
    nba log               how the saved forecasts have done, and the main model vs the challenger
    nba dashboard         open the dashboard in a browser tab
    nba update            download new games and the injury report, run the checks, save today's forecasts
    nba update --rebuild  reprocess every season from saved responses
    nba status            what's stored, season by season, and when it was last downloaded
    nba auto install      turn on the automatic update (macOS): saves each day's forecasts before tip-off
    nba auto status       what it has done today and will do next
    nba auto remove       turn it off (its record and logs in data/auto are kept)
    nba auto run          one check, as launchd runs it every 15 minutes (--dry-run [--at TIME] to see the decision)
    nba auto notify-test  send a test notification

Check the data
    nba check             run the data checks on their own
    nba games LAL         a team's most recent games (to compare with nba.com)
    nba injuries          fetch the newest injury report (--backfill: every past one since 2019-20)
    nba odds FILE         import Vegas lines from a CSV, as a backtest benchmark

Research
    nba backtest          score the model on past seasons, with the no-peeking checks
    nba inputs            add the margin model's inputs one at a time and show what each adds
    nba tune              search Elo settings on the tuning seasons
    nba playoffs          each team's odds to make the playoffs and win the title (--backtest: score them)
    nba cup               the NBA Cup: group standings, the knockout field and each team's odds

`nba --help` shows the same three groups, in this order (HELP_ORDER). Three models are logged side by side:
elo, margin and margin2. main_model in config.yaml leads; the other of margin and margin2 is
the challenger (margin2 until a switch).

While the automatic update is on, `nba today` never saves forecasts (it says when the job
will), and `nba update` saves them only inside the job's window for the day, the hour
before the first game (or at once with --save-now). While it's off, both save as before.
"""
import re
from collections import Counter
from datetime import date, datetime, timezone

import numpy as np

import typer
from rich.cells import cell_len
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from nbaforecast.config import MODEL_CHOICES, MODEL_NAMES, load_config
from nbaforecast.data import store
from nbaforecast.data.fetch import Fetcher, FetchError
from nbaforecast.data.update import run_update
from nbaforecast.data.validate import CHECK_NAMES, run_checks
from nbaforecast.seasons import current_season, season_label

app = typer.Typer(help="NBA forecasting model: data, predictions and simulations.",
                  epilog="Start here: nba today, nba dashboard, nba log.", no_args_is_help=True)
console = Console()
MODELS = MODEL_NAMES
# `nba --help` lists the commands in three groups, in HELP_ORDER (sorted at the end of this file).
EVERY_DAY, CHECK_DATA, RESEARCH = "Every day", "Check the data", "Research"


def _connect():
    return store.connect(load_config().database)


def _check_model(model: str | None) -> None:
    if model is not None and model not in MODELS:
        console.print(f"[red]--model must be {MODEL_CHOICES}.[/]")
        raise typer.Exit(1)


def _warn_skipped(models) -> None:
    """The yellow warning for a model that ran without forecasts or wasn't locked (margin2
    only, so far), and for a model's forecasts that left games out."""
    for name, reason in getattr(models, "skipped", {}).items():
        console.print(f"[yellow]{name} skipped: {escape(reason)}[/]")
    for name, fc in models.items():
        for note in getattr(fc, "notes", []):
            console.print(f"[yellow]{name}: {escape(note)}[/]")


def _cost(points: float) -> str:
    """What a missing player costs his team, in points: '−1.2' (or '+0.3' if he helps by sitting)."""
    return f"−{points:.1f}" if points >= 0 else f"+{-points:.1f}"


def _signed(points: float) -> str:
    """A reason's points with their sign, the minus written as the Spread column writes it:
    '+7.5' or '−1.3'."""
    return f"{points:+.1f}".replace("-", "−")


def _print_checks(conn) -> int:
    issues = run_checks(conn)
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]
    failed = Counter(i.check for i in issues)
    table = Table(title="Data checks", show_lines=False)
    table.add_column("Check")
    table.add_column("Result", justify="right")
    for name in CHECK_NAMES:
        n = failed.get(name, 0)
        severity = next((i.severity for i in issues if i.check == name), None)
        mark = "[green]pass[/]" if n == 0 else (f"[red]{n} errors[/]" if severity == "error" else f"[yellow]{n} warnings[/]")
        table.add_row(name, mark)
    console.print(table)
    for issue in (errors + warnings)[:15]:
        color = "red" if issue.severity == "error" else "yellow"
        console.print(f"  [{color}]{issue.check}[/]: {issue.detail}")
    if len(errors + warnings) > 15:
        console.print(f"  ...and {len(errors + warnings) - 15} more (run `nba check --all`)")
    return len(errors)


def _waiting(holder: dict) -> None:
    """Shown while `nba update` or `nba today` waits for the run lock."""
    from nbaforecast import autorun
    console.print(f"Waiting for {escape(autorun.describe_holder(holder))} to finish... Ctrl+C to stop waiting.")


def _say(text: str) -> None:
    """Print plain text as it is: no markup, no highlighting, no wrapping."""
    console.print(escape(text), highlight=False, soft_wrap=True)


def _path_hint() -> str | None:
    """`nba status` and `nba auto status`'s tip when a plain `nba` isn't on PATH: the `nba ...`
    commands this project prints (there and in the automatic update's notices) then work only as
    `uv run nba ...`. The running environment's own bin folder is left out of the search, because
    `uv run` puts it on PATH and a plain shell doesn't. None when `nba` is found, and in a copy
    of the project the installed job doesn't run (a second checkout): linking that copy's `nba`
    would point the commands away from the job's database."""
    import os
    import shutil
    import sys

    from nbaforecast import launchd
    from nbaforecast.config import PROJECT_ROOT

    own = os.path.realpath(os.path.join(sys.prefix, "bin"))
    folders = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and os.path.realpath(p) != own]
    if shutil.which("nba", path=os.pathsep.join(folders)) is not None:
        return None
    job = launchd.plist_state(PROJECT_ROOT)
    if job.installed and not job.points_here:   # the job runs another copy: this one's nba isn't the one to link
        return None
    link = PROJECT_ROOT / ".venv" / "bin" / "nba"
    return (f"Tip: nba isn't on your PATH, so the nba commands shown here need uv run in front. "
            f'To make them work as typed: mkdir -p ~/.local/bin && ln -s "{link}" ~/.local/bin/nba '
            f"(~/.local/bin must be on your PATH)")


def _autorun_line(cfg, for_today: bool) -> str | None:
    """The automatic update's line for `nba status` (always) or `nba today` (only when
    something needs a look). It never stops the command it's part of."""
    try:
        from nbaforecast import autorun_status, launchd
        from nbaforecast.config import PROJECT_ROOT
        job = launchd.job_state(PROJECT_ROOT)
        return autorun_status.today_line(cfg, job=job) if for_today else autorun_status.status_line(cfg, job=job)
    except Exception as error:
        return None if for_today else f"Automatic update: unknown ({error})"


@app.command(rich_help_panel=EVERY_DAY)
def update(rebuild: bool = typer.Option(False, "--rebuild", help="Reprocess every season from saved responses."),
           save_now: bool = typer.Option(False, "--save-now", help="While the automatic update is on: save "
                                         "today's forecasts now, before its window opens.")):
    """Download new games and save today's forecasts.

    It also runs the data checks and fetches the newest injury report. If the checks find an error, nothing is saved.

    While the automatic update is on, forecasts are saved only inside its window (or now, with --save-now)."""
    from nbaforecast import autorun

    cfg = load_config()
    with autorun.run_lock(autorun.paths(cfg).lock, "nba update", wait=True, on_wait=_waiting):
        errors, held = _update(cfg, rebuild, save_now)
    if held:   # after the lock is let go: while this command holds it, status shows it as a run going on
        _print_today_line(cfg)   # the job's own line, when something needs a look
    raise typer.Exit(1 if errors else 0)


def _update(cfg, rebuild: bool, save_now: bool) -> tuple[int, bool]:
    """`nba update`'s steps, holding the run lock. Returns the data checks' error count, and
    whether the save was left to the automatic update (decision 2)."""
    from nbaforecast import autorun

    conn = store.connect(cfg.database)
    fetcher = Fetcher(cfg.raw_cache_dir, cfg.delay_seconds, cfg.timeout_seconds, cfg.max_retries)

    def progress(season, i, total):
        console.print(f"[cyan]{i + 1}/{total}[/] {season_label(season)}")

    try:
        report = run_update(conn, fetcher, cfg.first_season, rebuild=rebuild, on_season=progress)
    except FetchError as error:
        console.print(f"[red]{error}[/]")
        raise typer.Exit(1)

    final = sum(s.final_games for s in report.seasons)
    scheduled = sum(s.scheduled_games for s in report.seasons)
    console.print(f"Updated {len(report.seasons)} season(s): {final:,} finished games, "
                  f"{scheduled:,} scheduled, {report.requests_made} downloads.")
    errors = _print_checks(conn)
    try:
        from nbaforecast.data.injuries import ReportFetcher, fetch_latest
        from nbaforecast.seasons import current_season
        report = fetch_latest(conn, ReportFetcher(cfg.raw_cache_dir / "injuries", delay=cfg.delay_seconds),
                              season_label(current_season(date.today())))
        if report is not None:
            console.print(f"Injury report: {report.published:%b %-d, %-I:%M %p} ET, {len(report.rows)} players listed.")
    except Exception as error:  # the injury report is useful, not essential
        console.print(f"[yellow]Couldn't read the injury report: {error}[/]")
    if not errors:
        from nbaforecast import forecast
        gate = autorun.manual_save(cfg, conn, "update", save_now=save_now)
        if not gate.allowed:   # the automatic update is on and its window isn't open yet
            _say(gate.note)
            return errors, True
        # elo and margin are locked before margin2 is built; margin2's failures never cost them anything.
        models, saved = forecast.run_and_lock(conn, cfg, status=console.status)
        if sum(saved.values()):
            console.print("Prediction log: " + ", ".join(f"{n} {m}" for m, n in saved.items()) +
                          " new forecast(s) saved.")
            line = _locked(conn, forecast.eastern_today().isoformat(), _model_names(models))
            if line:   # each model's count for the day, as `nba today` prints it
                _say(line)
        else:   # say why, as `nba today` does: stale data (in yellow), no games today, or all locked already
            fresh, _ = forecast.data_is_fresh(conn, forecast.eastern_today())
            line = f"Not saved to the prediction log: {escape(forecast.why_nothing_saved(conn, models=models))}."
            console.print(line if fresh else f"[yellow]{line}[/]")
        _warn_skipped(models)
    return errors, False


@app.command(rich_help_panel=CHECK_DATA)
def check(all: bool = typer.Option(False, "--all", help="List every issue, older seasons' too.")):
    """Run the data checks: this season's issues first, then one line for each older season."""
    conn = _connect()
    issues = run_checks(conn)
    _print_check_report(issues, current_season(), every=all)
    raise typer.Exit(1 if any(i.severity == "error" for i in issues) else 0)


SHOWN_ISSUES = 15   # `nba check` lists this many of this season's issues (--all: every one)


def _print_check_report(issues: list, current: int, every: bool = False) -> None:
    """`nba check`'s report: the checks' table, this season's issues one per line (the first
    SHOWN_ISSUES), then one line for each older season, newest first, with its counts by check.
    every=True lists each issue once: every season's, under its season's line. An issue whose
    text names no season is listed with this season's, so none is ever folded away.
    (`nba update` and the automatic update's log keep _print_checks.)"""
    console.print(_checks_table(issues))
    if not issues:
        return
    now, older = [], {}
    for issue in issues:
        season = _issue_season(issue.detail, current)
        if season is None or season >= current:
            now.append(issue)
        else:
            older.setdefault(season, []).append(issue)
    console.print(f"This season ({season_label(current)}): {_tally(now)}")
    listed = now if every else now[:SHOWN_ISSUES]
    for issue in listed:
        console.print(_issue_line(issue))
    if len(listed) < len(now):
        console.print(f"  ...and {len(now) - len(listed)} more (run `nba check --all`)")
    for season in sorted(older, reverse=True):
        console.print(f"{season_label(season)}: {_by_check(older[season])}")
        for issue in older[season] if every else []:
            console.print(_issue_line(issue))
    if older and not every:
        console.print("Older seasons show one line each: `nba check --all` lists their issues.")


def _checks_table(issues: list) -> Table:
    """The data checks' table: each check, and 'pass' or how many errors or warnings it found."""
    table = Table(title="Data checks")
    table.add_column("Check")
    table.add_column("Result", justify="right")
    for name in CHECK_NAMES:
        found = [i for i in issues if i.check == name]
        table.add_row(name, _counted(len(found), found[0].severity) if found else "[green]pass[/]")
    return table


def _issue_season(detail: str, current: int) -> int | None:
    """The season a data check's issue is about, read from its text: a game id ('game 0022600231':
    digits 4-5 are the season, 2026-27), a season it starts with ('2005-06: ...', '2012: ...') or
    a date ('... from 2026-10-24'). None when the text names none."""
    game = re.search(r"\bgame (\d{10})\b", detail)
    if game:
        year = 2000 + int(game[1][3:5])
        return year if year <= current + 1 else year - 100
    season = re.match(r"(\d{4})(?:-\d{2})?:", detail)
    if season:
        return int(season[1])
    day = re.search(r"\b\d{4}-\d{2}-\d{2}\b", detail)
    if day:
        try:
            return current_season(date.fromisoformat(day[0]))
        except ValueError:
            return None
    return None


def _counted(n: int, severity: str, check: str = "") -> str:
    """'1 warning' in yellow, '3 errors' in red; with a check's name, '105 player_minutes warnings'."""
    color = "red" if severity == "error" else "yellow"
    return f"[{color}]{n} {check + ' ' if check else ''}{severity}{'' if n == 1 else 's'}[/]"


def _tally(issues: list) -> str:
    """'2 errors, 1 warning', or 'no issues'."""
    parts = [_counted(n, severity) for severity in ("error", "warning")
             if (n := sum(i.severity == severity for i in issues))]
    return ", ".join(parts) or "no issues"


def _by_check(issues: list) -> str:
    """One season's issues counted by check, in the table's order: '105 player_minutes warnings'."""
    order = {name: k for k, name in enumerate(CHECK_NAMES)}
    counts = Counter((i.check, i.severity) for i in issues)
    return ", ".join(_counted(n, severity, check)
                     for (check, severity), n in sorted(counts.items(), key=lambda c: order.get(c[0][0], len(order))))


def _issue_line(issue) -> str:
    """One issue, as `nba update` lists them: '  player_minutes: game 0022600231 DEN: ...'."""
    return f"  [{'red' if issue.severity == 'error' else 'yellow'}]{issue.check}[/]: {escape(issue.detail)}"


@app.command(rich_help_panel=EVERY_DAY)
def status():
    """What's stored, season by season (Left: games not played yet), and when it was last downloaded."""
    conn = _connect()
    rows = conn.execute("""
        SELECT g.season,
               SUM(g.game_type = 'regular' AND g.status = 'final'),
               SUM(g.game_type = 'playin' AND g.status = 'final'),
               SUM(g.game_type = 'playoffs' AND g.status = 'final'),
               SUM(g.cup_stage IS NOT NULL AND g.status = 'final'),
               SUM(g.neutral_site AND g.status = 'final'),
               SUM(g.status = 'scheduled'),
               (SELECT COUNT(*) FROM player_box p JOIN games g2 ON g2.game_id = p.game_id WHERE g2.season = g.season)
        FROM games g GROUP BY g.season ORDER BY g.season""").fetchall()
    table = Table(title="Stored data")   # each header short enough for an 80-column window
    for col in ["Season", "Regular", "Play-in", "Playoffs", "Cup", "Neutral", "Left", "Player rows"]:
        table.add_column(col, justify="right")
    for season, *counts in rows:
        table.add_row(season_label(season), *[f"{c:,}" for c in counts])
    console.print(table)
    console.print(f"Last update: {_last_update(conn)}")
    _say(_autorun_line(load_config(), for_today=False))
    hint = _path_hint()
    if hint:
        _say(hint)


def _last_update(conn) -> str:
    """When the data was last downloaded, in this Mac's time: 'Dec 13, 1:29 PM CST' (with the
    year when it isn't this year's). It's the newest real download in fetch_log: a response read
    from the saved copies doesn't count. Without one, the date of the last `nba update`, or 'never'."""
    from nbaforecast import autorun, forecast

    newest = autorun.parse_download_time(conn.execute(
        "SELECT MAX(fetched_at_utc) FROM fetch_log WHERE from_cache = 0").fetchone()[0])
    if newest is None:
        return store.get_meta(conn, "last_update_date") or "never"
    here = newest.astimezone(autorun.LOCAL_ZONE)
    year = "" if here.year == forecast.utc_now().astimezone(autorun.LOCAL_ZONE).year else f", {here.year}"
    return f"{here:%b %-d}{year}, {autorun.local(newest)}"


@app.command(rich_help_panel=CHECK_DATA)
def games(team: str = typer.Argument(..., help="Team abbreviation, e.g. LAL"),
          last: int = typer.Option(10, help="How many games to show."),
          season: int = typer.Option(None, help="Season start year, e.g. 2024 for 2024-25.")):
    """A team's most recent finished games, to compare against nba.com."""
    conn = _connect()
    team = team.upper()
    match = conn.execute("SELECT team_id, MAX(season) FROM team_seasons WHERE team_abbr = ? GROUP BY team_id",
                         (team,)).fetchone()
    if not match:
        console.print(f"[red]No team with abbreviation {team}.[/] Run `nba update` first if the database is empty.")
        raise typer.Exit(1)
    team_id = match[0]
    from nbaforecast import forecast
    # Each franchise's latest abbreviation: the newest season lists only teams that have played in it.
    names = {tid: t["abbr"] for tid, t in forecast.team_lookup(conn).items()}
    params = [team_id, team_id]
    season_filter = ""
    if season is not None:
        season_filter, params = "AND season = ?", params + [season]
    rows = conn.execute(f"""
        SELECT game_date, game_type, cup_stage, home_team_id, away_team_id, home_pts, away_pts, overtime_periods, neutral_site
        FROM games WHERE status = 'final' AND (home_team_id = ? OR away_team_id = ?) {season_filter}
        ORDER BY game_date DESC LIMIT ?""", params + [last]).fetchall()
    table = Table(title=f"{team}: last {len(rows)} games")
    for col in ["Date", "Type", "Opponent", "Result", "Score"]:
        table.add_column(col)
    for d, gtype, cup, home, away, hp, ap, ot, neutral in rows:
        is_home = home == team_id
        opp = names.get(away if is_home else home, "?")
        mine, theirs = (hp, ap) if is_home else (ap, hp)
        where = "vs" if is_home else "@"
        if neutral:
            where += " (neutral)"
        result = "[green]W[/]" if mine > theirs else "[red]L[/]"
        label = gtype + (f" · cup {cup}" if cup else "")
        table.add_row(d, label, f"{where} {opp}", result, f"{mine}–{theirs}" + (f" ({ot}OT)" if ot else ""))
    console.print(table)


def _parse_seasons(text: str) -> tuple[int, int]:
    """'2019-2023' -> (2019, 2023) and '2021' -> (2021, 2021): seasons by start year, four
    digits each, the first no later than the last. Anything else is a ValueError."""
    match = re.fullmatch(r"(\d{4})(?:-(\d{4}))?", text.strip())
    if not match:
        raise ValueError(f"--seasons {text!r}: give seasons by start year, e.g. 2019-2023 or 2021.")
    first, last = int(match[1]), int(match[2] or match[1])
    if first > last:
        raise ValueError(f"--seasons {text!r}: the first season comes after the last.")
    return first, last


def _pct(x) -> str:
    return "—" if x != x else f"{x:.1%}"


def _num(x, digits=3) -> str:
    return "—" if x != x else f"{x:.{digits}f}"


@app.command(rich_help_panel=RESEARCH)
def backtest(
    model: str = typer.Option("margin", help=f"{MODEL_CHOICES} (margin2: seasons up to 2023 only; takes a few "
                              "minutes)."),
    seasons: str = typer.Option(None, help="e.g. 2019-2023 (default: the validation seasons)."),
    final_test: bool = typer.Option(False, "--final-test", help="Unlock the test seasons. Meant to be run once, at the "
                                    "end. Not for margin2."),
    note: str = typer.Option("", help="A note saved with this run in reports/experiments.csv."),
):
    """Score a model on past seasons, check the no-peeking rule, and log the run."""
    from nbaforecast.eval.backtest import (
        backtest_elo, backtest_margin, backtest_margin2, check_margin2_seasons_allowed, check_seasons_allowed,
        log_experiment, shuffle_the_future, shuffle_the_future_margin,
    )
    from nbaforecast.eval.calibration import save_calibration_chart
    from nbaforecast.eval.metrics import calibration_gap
    from nbaforecast.features.build import (
        add_margin2_from_tables, build_features, build_from_tables, load_arenas, load_injury_reports, load_player_box,
        load_player_names, load_tables, load_team_box,
    )
    from nbaforecast.models.elo import load_games

    _check_model(model)
    cfg = load_config()
    try:   # refused before any work is done
        first, last = _parse_seasons(seasons) if seasons else cfg.splits.validate
        if model == "margin2":
            check_margin2_seasons_allowed(last, cfg.splits, final_test)
        check_seasons_allowed(first, last, cfg.splits, final_test)
    except ValueError as error:   # a refused season (LockedSeasonsError) or one that can't be read
        console.print(f"[red]{escape(str(error))}[/]")
        raise typer.Exit(1)
    if model == "margin2" and not cfg.margin2.enabled:
        console.print("[red]margin2 is turned off in config.yaml (margin2.enabled: false).[/]")
        raise typer.Exit(1)

    conn = _connect()
    if model == "margin2":
        with console.status("Building margin2's inputs and forecasts (about a minute on the full database)..."):
            tables = load_tables(conn)
            try:
                if not tables.has_player_box:
                    raise ValueError("no player box scores in the database yet (run `nba update`)")
                features = add_margin2_from_tables(build_from_tables(tables, cfg.elo), tables, cfg.margin2)
                result = backtest_margin2(features, cfg.margin2, first, last, cfg.elo)
            except ValueError as error:   # e.g. nothing to score in those seasons
                console.print(f"[red]No margin2 backtest: {escape(str(error))}.[/]")
                raise typer.Exit(1)
    elif model == "elo":
        games = load_games(conn)
        result = backtest_elo(games, cfg.elo, first, last)
    else:
        games = load_games(conn)
        team_box, arenas = load_team_box(conn), load_arenas(conn)
        player_box, reports = load_player_box(conn), load_injury_reports(conn)
        features = build_features(games, team_box, arenas, cfg.elo, None, player_box, reports, load_player_names(conn))
        result = backtest_margin(features, cfg.margin, first, last, cfg.elo)

    table = Table(title=f"Backtest {season_label(first)} to {season_label(last)} ({len(result.games):,} games)")
    for col in ["Model", "Accuracy", "Brier", "Log loss", "Spread error"]:
        table.add_column(col, justify="right")
    for r in result.summary.itertuples():
        table.add_row(f"[cyan]{r.model}[/]" if r.model == model else r.model, _pct(r.accuracy), _num(r.brier),
                      _num(r.log_loss), "—" if r.spread_mae != r.spread_mae else f"{r.spread_mae:.1f} pts")
    console.print(table)
    from nbaforecast.data.odds import load_odds
    from nbaforecast.eval.backtest import add_vegas
    add_vegas(result, load_odds(conn))
    if result.vegas is not None:
        vt = Table(title=f"Against Vegas ({int(result.vegas.games.iloc[0]):,} games with an imported line)")
        for col in ["Model", "Accuracy", "Brier", "Log loss", "Spread error"]:
            vt.add_column(col, justify="right")
        for r in result.vegas.itertuples():
            vt.add_row(r.model, _pct(r.accuracy), _num(r.brier), _num(r.log_loss), f"{r.spread_mae:.1f} pts")
        console.print(vt)
    else:
        console.print("[dim]No Vegas lines imported, so no Vegas benchmark (see `nba odds --help`).[/]")

    seasons_table = Table(title="By season")
    cols = ["Season", "Games", "Accuracy", "Brier"] + (["Elo Brier"] if model != "elo" else []) + ["Home acc.", "Home Brier"]
    for col in cols:
        seasons_table.add_column(col, justify="right")
    for r in result.by_season.itertuples():
        cells = [season_label(r.season), f"{r.games:,}", _pct(r.accuracy), _num(r.brier)]
        cells += [_num(r.elo_brier)] if model != "elo" else []
        seasons_table.add_row(*cells, _pct(r.home_accuracy), _num(r.home_brier))
    console.print(seasons_table)

    types = Table(title="By game type")
    for col in ["Type", "Games", "Accuracy", "Brier"]:
        types.add_column(col, justify="right")
    for r in result.by_type.itertuples():
        types.add_row(r.game_type, f"{r.games:,}", _pct(r.accuracy), _num(r.brier))
    console.print(types)

    cal = Table(title="Calibration (favorite's side)")
    for col in ["Called at", "Avg forecast", "Favorite won", "Games"]:
        cal.add_column(col, justify="right")
    for r in result.calibration.itertuples():
        cal.add_row(f"{r.bin:.0%}–{r.bin + 0.05:.0%}", _pct(r.predicted), _pct(r.actual), f"{r.games:,}")
    console.print(cal)
    gap = calibration_gap(result.calibration)
    console.print(f"Calibration gap: {gap:.1%} (average distance from the diagonal)")

    chart = save_calibration_chart(result.calibration, cfg.reports_dir / f"{model}_calibration_{first}-{last}.png",
                                   f"{model.title()} calibration, {season_label(first)} to {season_label(last)}")
    console.print(f"Chart: {chart.relative_to(cfg.reports_dir.parent)}")

    # The no-peeking checks on real data: every forecast's data date is checked when the
    # forecasts are made; here the future is also scrambled (margin2: deleted) at two cutoffs.
    dates = sorted(result.games["game_date"].unique())
    cutoffs = [dates[len(dates) // 3], dates[2 * len(dates) // 3]]
    if model == "margin2":
        passed = _margin2_no_peeking(tables, cfg, cutoffs)
    else:
        with console.status("Scrambling the future to check for peeking..."):
            if model == "elo":
                changed = sum(shuffle_the_future(games, cfg.elo, c, seed=i) for i, c in enumerate(cutoffs))
            else:
                changed = sum(shuffle_the_future_margin(games, team_box, arenas, cfg.elo, cfg.margin, c, seed=i,
                                                        player_box=player_box, injury_reports=reports)
                              for i, c in enumerate(cutoffs))
        passed = changed == 0
    verdict = "pass" if passed else "FAIL"
    store.set_meta(conn, f"no_peeking_{model}", f"{verdict} {datetime.now(timezone.utc):%Y-%m-%d}")
    color = "green" if passed else "red"
    if model == "margin2":
        console.print(f"No-peeking check (every result from {cutoffs[0]} on deleted, then from {cutoffs[1]} on, and "
                      f"margin2 rebuilt): [{color}]{verdict}[/]")
    else:
        console.print(f"No-peeking check (future scrambled after {cutoffs[0]} and {cutoffs[1]}): "
                      f"[{color}]{verdict}[/] ({changed} earlier forecasts changed)")

    for warning in result.warnings:
        console.print(f"[yellow]Warning: {warning}[/]")
    log_experiment(cfg.reports_dir / "experiments.csv", result, note or ("final test" if final_test else ""))
    console.print("Logged to reports/experiments.csv")
    raise typer.Exit(0 if passed else 1)


def _margin2_no_peeking(tables, cfg, cutoffs: list[str]) -> bool:
    """margin2's no-peeking check at each cutoff: delete every result from the cutoff on,
    rebuild every input, and compare (eval.backtest.truncation_check_margin2). A cutoff
    passes when no earlier forecast changed and some later one did (the check has teeth);
    an error there is a fail. Prints each cutoff; True only if both pass."""
    from nbaforecast.eval.backtest import truncation_check_margin2, truncation_passed

    lines, passed = [], True
    with console.status("Checking margin2 for peeking: two rebuilds per cutoff (a few minutes on the full "
                        "database)...") as status:
        for i, cutoff in enumerate(cutoffs):
            status.update(f"No-peeking check {i + 1}/{len(cutoffs)}: every result from {cutoff} on deleted, "
                          f"margin2 rebuilt (a few minutes on the full database)...")
            try:
                c = truncation_check_margin2(tables.games, tables.team_box, tables.player_box, tables.injury_reports,
                                             tables.arenas, tables.team_seasons, cfg.elo, cfg.margin2, cutoff,
                                             tables.player_names)
            except Exception as error:   # e.g. a ValueError: nothing to check there
                passed = False
                lines.append(f"  {cutoff}: [red]FAIL[/] ({escape(type(error).__name__ + ': ' + str(error))})")
                continue
            ok = truncation_passed(c)
            passed &= ok
            lines.append(f"  {cutoff}: {c['checked']:,} checked, {c['changed']:,} changed, changed columns: "
                         f"{escape(', '.join(c['changed_columns'])) or 'none'}, later changed: {c['later_changed']:,} "
                         f"of {c['later_games']:,} " + ("[green]pass[/]" if ok else "[red]FAIL[/]"))
    for line in lines:
        console.print(line)
    return passed


@app.command(rich_help_panel=RESEARCH)
def inputs():
    """Add the margin model's inputs one at a time and show what each contributed."""
    from nbaforecast.eval.backtest import backtest_margin, log_experiment
    from nbaforecast.eval.inputs import KEEP_THRESHOLD, injury_comparison, input_experiment
    from nbaforecast.features.build import build_from_db

    cfg = load_config()
    with console.status("Building inputs...") as status:
        features = build_from_db(_connect(), cfg.elo)
        table, chosen = input_experiment(features, cfg.elo, cfg.splits, on_step=lambda s: status.update(f"Done: {s}"))
    out = cfg.reports_dir / "margin_inputs.csv"
    table.to_csv(out, index=False)

    t = Table(title=f"Inputs added one at a time (kept if tuning Brier drops by {KEEP_THRESHOLD})")
    for col in ["Step", "Tune Brier", "Change", "Tune acc.", "Valid. Brier", "Valid. acc.", "Kept"]:
        t.add_column(col, justify="left" if col == "Step" else "right")
    for r in table.itertuples():
        change = "" if r.tune_change != r.tune_change else f"{r.tune_change:+.4f}"
        kept = {"keep": "[green]keep[/]", "drop": "[red]drop[/]"}.get(r.kept, r.kept)
        t.add_row(r.step, f"{r.tune_brier:.4f}", change, _pct(r.tune_accuracy), f"{r.validate_brier:.4f}",
                  _pct(r.validate_accuracy), kept)
    console.print(t)
    console.print(f"Chosen: groups {', '.join(chosen.groups)}; train on {chosen.train_seasons} seasons; "
                  f"pace-scaled spread {'on' if chosen.pace_sigma else 'off'}.")
    if chosen != cfg.margin:
        console.print("[yellow]This differs from config.yaml; copy it there to use it.[/]")
    result = backtest_margin(features, chosen, *cfg.splits.validate, cfg.elo)
    log_experiment(cfg.reports_dir / "experiments.csv", result, "inputs: chosen model on validation")
    console.print(f"Table: {out.relative_to(cfg.reports_dir.parent)}")

    comparison = injury_comparison(features, chosen, cfg.elo, cfg.splits)
    comparison.to_csv(cfg.reports_dir / "injury_hindsight.csv", index=False)
    ct = Table(title=f"Injuries: the pre-game report vs hindsight ({cfg.splits.validate[0]}-{cfg.splits.validate[1]})")
    for col in ["Variant", "Games", "Brier", "Accuracy", "Spread error"]:
        ct.add_column(col, justify="left" if col == "Variant" else "right")
    for scope, df in comparison.groupby("scope", sort=False):
        ct.add_row(f"[bold]{scope}[/]", "", "", "", "")
        for r in df.itertuples():
            ct.add_row(f"  {r.variant}", f"{r.games:,}", f"{r.brier:.4f}", _pct(r.accuracy), f"{r.spread_mae:.2f}")
    console.print(ct)
    console.print("Hindsight knows who actually sat, which no forecast can. The gap between it and the "
                  "report is how much a hindsight-only backtest would flatter the model.")


@app.command(rich_help_panel=RESEARCH)
def tune():
    """Try many Elo settings on the tuning seasons (2005-2018) and rank them."""
    from nbaforecast.eval.backtest import backtest_elo, best_points_per_elo, log_experiment, tune_elo
    from nbaforecast.config import EloSettings
    from nbaforecast.models.elo import load_games

    cfg = load_config()
    games = load_games(_connect())
    with console.status("Replaying history for each combination...") as status:
        grid = tune_elo(games, cfg.elo, cfg.splits, learning_values=(0.0, 0.5),
                        on_step=lambda i, n: status.update(f"Combination {i + 1}/{n}"))
    out = cfg.reports_dir / "tuning" / "elo_grid.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out, index=False)
    table = Table(title=f"Best settings on {cfg.splits.tune[0]}-{cfg.splits.tune[1]} (of {len(grid)})")
    for col in ["K", "Home court", "Learning", "Regression", "Brier", "Log loss", "Accuracy"]:
        table.add_column(col, justify="right")
    for r in grid.head(10).itertuples():
        table.add_row(f"{r.k:g}", f"{r.home_court:g}", f"{r.home_court_learning:g}", f"{r.season_regression:g}",
                      f"{r.brier:.4f}", f"{r.log_loss:.4f}", _pct(r.accuracy))
    console.print(table)
    best = grid.iloc[0]
    settings = EloSettings(cfg.elo.initial, best.k, best.home_court, best.season_regression,
                           cfg.elo.points_per_elo, best.home_court_learning)
    result = backtest_elo(games, settings, *cfg.splits.tune)
    log_experiment(cfg.reports_dir / "experiments.csv", result, "tune: best of grid")
    console.print(f"Best spread divisor for these settings: {best_points_per_elo(result):.1f}")
    console.print(f"Full grid: {out.relative_to(cfg.reports_dir.parent)}. Copy the settings you pick into config.yaml.")


@app.command(rich_help_panel=EVERY_DAY)
def today(day: str = typer.Option(None, "--date", help="YYYY-MM-DD (default: today, US Eastern)."),
          model: str = typer.Option(None, help=f"{MODEL_CHOICES} (default: main_model in config.yaml).")):
    """Today's forecasts, with the reasons for each pick.

    Games that haven't tipped off are saved to the prediction log (every model's).

    While the automatic update is on, it saves them instead, and this says when."""
    from nbaforecast import autorun, forecast

    _check_model(model)
    cfg = load_config()
    conn = _connect()
    with autorun.run_lock(autorun.paths(cfg).lock, "nba today", wait=True, on_wait=_waiting):
        gate = autorun.manual_save(cfg, conn, "today")
        fresh, stale = forecast.data_is_fresh(conn, forecast.eastern_today())
        # Locked as each model is ready (elo and margin before margin2 is built), when the data is fresh.
        models, saved = forecast.run_and_lock(conn, cfg, lock=fresh and gate.allowed, status=console.status)
    held = None if gate.allowed else gate.note
    fc = models.get(model) if model else forecast.main_forecast(models, cfg)
    if fc is None:
        why = models.skipped.get(model) or (forecast.MARGIN2_OFF if model == forecast.CHALLENGER else
                                            "none for this season")
        console.print(f"[red]No forecasts from model {model!r}: {escape(why)}.[/]")
        _print_saved(conn, saved, stale if not fresh else None, held=held)   # the others are locked all the same
        raise typer.Exit(1)
    preds = fc.predictions
    target = day or forecast.eastern_today().isoformat()
    games_today = forecast.slate(preds, target)
    if games_today.empty and day is None:
        target = forecast.next_slate_date(preds, target)
        games_today = forecast.slate(preds, target) if target else games_today
    if games_today.empty:
        console.print(f"No games on {day or 'the schedule'}.")
        _print_saved(conn, saved, stale if not fresh else None, held=held)
        _warn_skipped(models)
        _print_today_line(cfg)
        raise typer.Exit(0)

    teams = forecast.team_lookup(conn)
    abbr = lambda tid: teams.get(tid, {}).get("abbr", "?")
    elo_prob = models["elo"].predictions.set_index("game_id")["home_prob"]
    # The challenger's chance for the same pick, next to Elo's, when another model is shown:
    # margin2 until a switch, margin after it (challenger_model).
    rival = forecast.challenger_model(cfg)
    other = models.get(rival) if fc.model != rival else None
    other_prob = other.predictions.set_index("game_id")["home_prob"] if other is not None else None
    same_pick = lambda p, home_fav: "—" if p != p else f"{(p if home_fav else 1 - p):.0%}"
    # The forecasts this model saved before tip-off: a finished game is graded on its saved pick, not on
    # the newest one shown in the table (they can differ after newer data or a model change). Read only.
    saved_picks = _saved_picks(conn, target, fc.model)
    changed = []   # games whose saved forecast reads differently from the table
    on_backup = False   # a finished game graded on the backup save
    when = datetime.fromisoformat(target).strftime("%A, %b %-d")
    title = f"{when} · {len(games_today)} games · {fc.model} model · results through {fc.last_result_date}"
    cols = ["Tip (ET)", "Matchup", "Win prob", "Elo"] + ([rival] if other is not None else []) \
        + ["Spread", "Proj.", "Why", "Result"]
    rows = []   # each game's cells by column, and the game itself for the lines under a narrow table
    for g in games_today.itertuples():
        home_fav = g.home_prob >= 0.5
        pick, prob = (abbr(g.home_team_id), g.home_prob) if home_fav else (abbr(g.away_team_id), 1 - g.home_prob)
        cells = [same_pick(elo_prob.get(g.game_id, float("nan")), home_fav)]
        if other is not None:
            cells.append(same_pick(other_prob.get(g.game_id, float("nan")), home_fav))
        tip = "—" if not isinstance(g.tip_utc, str) else _eastern_clock(g.tip_utc)
        sep = " vs " if g.neutral_site else " @ "
        tag = " · Cup" if isinstance(g.cup_stage, str) else ""
        why = ", ".join(f"{_signed(v)} {k}" for k, v in forecast.reasons_for(fc, g)[:3])
        score = forecast.projected_score(g.proj_home, g.proj_away)
        proj = "—" if score is None else f"{score[1]}–{score[0]}"
        home, away = abbr(g.home_team_id), abbr(g.away_team_id)
        pick_saved = saved_picks.get(g.game_id)
        if pick_saved is not None:
            then = _pick_text(pick_saved[0], pick_saved[1], home, away)
            if then != _pick_text(g.home_prob, g.home_margin, home, away):
                what = "backup saved before tip-off" if pick_saved[3] else "locked before tip-off"
                changed.append(f"  {away}{sep}{home}: {what}, {_eastern_clock(pick_saved[2])} ET: "
                               f"{then} · the numbers above are the latest forecast")
        result = ""
        if g.status == "final":
            result = f"{int(g.away_pts)}–{int(g.home_pts)} " + _grade(pick_saved, g.home_pts > g.away_pts)
            on_backup = on_backup or (pick_saved is not None and pick_saved[3])
        rows.append(dict(zip(cols, [tip, f"{away}{sep}{home}{tag}", f"{pick} {prob:.0%}", *cells,
                                    f"{pick} −{abs(g.home_margin):.1f}", proj, why, result]),
                         game=f"{away}{sep}{home}", tag=tag))
    table, under = _today_layout(title, cols, rows, console.width)
    console.print(table)
    for line in under:
        console.print(line, highlight=False)
    columns = "The Elo column is Elo's chance for the same pick" + (
        f", the {rival} column {rival}'s (the challenger, compared with the main model in the live log)"
        if other is not None else "") + "."
    if fc.model == forecast.CHALLENGER:
        lists = ("Expected out: each listed player's expected missing value tonight, in points. It comes before "
                 "margin2's correction for absences already in each team's results, so it need not match the "
                 "injuries reason.")
    else:
        lists = "Missing players show the points they cost."
    graded = (" Finished games are graded on the forecast saved before tip-off"
              + ("; (backup) marks one the regular save missed, graded on the backup saved earlier that day"
                 if on_backup else "") + "."
              if (games_today["status"] == "final").any() else "")
    console.print(f"Home court is worth {fc.home_court_points:.1f} points right now. Projected scores are away–home. "
                  f"{columns} {lists}{graded}")
    for line in changed:
        _say(line)
    # margin2's numbers for a day after the next game day will move once the days before it are played.
    if forecast.CHALLENGER in (fc.model, getattr(other, "model", None)):
        note = forecast.provisional_note(target, models["elo"].predictions)
        if note:
            console.print(f"[yellow]{escape(note)}[/]")
    if "missing_home" in games_today:
        now = forecast.utc_stamp(forecast.utc_now())
        word = "expected out" if fc.model == forecast.CHALLENGER else "out"
        for g in games_today.itertuples():
            for side, tid in (("away", g.away_team_id), ("home", g.home_team_id)):
                players = forecast.missing_players(fc, g, side)
                if players:
                    console.print(f"  [yellow]{abbr(tid)} {word}:[/] " +
                                  ", ".join(f"{escape(n)} {_cost(v)}" for n, v in players))
            upcoming = isinstance(g.tip_utc, str) and g.tip_utc > now
            if not getattr(g, "has_report", 1) and g.status != "final" and upcoming:
                console.print(f"  [dim]{abbr(g.away_team_id)} @ {abbr(g.home_team_id)}: no injury report 30+ min before "
                              f"tip yet (run `nba injuries`)[/]")
    _print_saved(conn, saved, stale if not fresh else None, target, held=held, names=_model_names(models))
    _warn_skipped(models)
    _print_today_line(cfg)


WIDE_TABLE = 120   # from this many columns on, `nba today`'s table keeps the reasons (Why) in it


def _today_layout(title: str, columns: list[str], rows: list[dict], width: int) -> tuple[Table, list[str]]:
    """`nba today`'s table for a window `width` columns wide, and the lines to print under it.

    From WIDE_TABLE columns on, every column is in the table, as always. A narrower window
    (a Terminal window opens 80 wide) gets each game's reasons on a line of its own under the
    table, and a Result column only once a game is final. While the table is still too wide,
    the Cup tags, then the projected scores, move to those lines too; a Result wraps, and
    moves there as well when it can't wrap between words. Spread and Elo keep their full
    width; only in a window too narrow even for that do all the columns give way evenly, so
    none is pushed off the right edge."""
    if width >= WIDE_TABLE:
        return _today_table(title, columns, rows), []
    shown = [c for c in columns if c != "Why" and (c != "Result" or any(r["Result"] for r in rows))]
    cup_below = proj_below = result_below = False

    def table(cells: list[dict], whole: bool = True) -> Table:
        if cup_below:
            cells = [dict(r, Matchup=r["game"]) for r in cells]
        kept = [c for c in shown if not (c == "Proj." and proj_below or c == "Result" and result_below)]
        return _today_table(title, kept, cells, width, whole)

    # The narrowest the table gets with nothing cut: each Result wrapped down to its longest word.
    shortest = [dict(r, Result=escape(max(_plain(r["Result"]).split(), key=cell_len, default=""))) for r in rows]
    if _too_wide(table(rows), width) and any(r["tag"] for r in rows):
        cup_below = True
    if _too_wide(table(rows), width):
        proj_below = True
    if _too_wide(table(shortest), width):
        result_below = True
    whole = not _too_wide(table(shortest), width)
    lines = ["Why, in points for each pick:"]   # in rich's markup, as the cells are
    for r in rows:
        game = r["game"] + (r["tag"] if cup_below else "")
        projected = f" (projected {r['Proj.']})" if proj_below and r["Proj."] != "—" else ""
        final = f" · final {r['Result']}" if result_below and r["Result"] else ""
        lines.append(escape(f"  {game}: {r['Why'] or '—'}{projected}") + final)
    return table(rows, whole), lines


def _plain(markup: str) -> str:
    """A cell's text without its markup: '117–110 [dim](not locked)[/]' is '117–110 (not locked)'."""
    return Text.from_markup(markup).plain


def _too_wide(table: Table, width: int) -> bool:
    """Whether `table` needs more than `width` columns to print with nothing wrapped or cut."""
    return console.measure(table, options=console.options.update_width(10_000)).maximum > width


def _today_table(title: str, columns: list[str], rows: list[dict], width: int | None = None,
                 whole: bool = True) -> Table:
    """The table itself, where only Why may wrap. `width` is given for a window narrower than
    WIDE_TABLE: there Result may wrap too, the table is at least as wide as its title (which
    then fits on one line), and with `whole` Spread and Elo are kept as wide as their widest
    cell, so another column gives way first."""
    narrow = width is not None
    table = Table(title=title, min_width=min(cell_len(title), width) if narrow else None)
    for col in columns:
        keep = narrow and whole and col in ("Spread", "Elo")
        table.add_column(col, justify="left" if col in ("Matchup", "Why") else "right",
                         no_wrap=col not in (("Why", "Result") if narrow else ("Why",)),
                         min_width=max(cell_len(_plain(r[col])) for r in rows) if keep else None)
    for r in rows:
        table.add_row(*(r[col] for col in columns))
    return table


def _print_saved(conn, saved: dict[str, int], stale: str | None, target: str | None = None,
                 held: str | None = None, names=()) -> None:
    """What `nba today` saved to the prediction log (run_and_lock), or why nothing was. `held`
    is given while the automatic update is on: then nothing was saved here, and `held` says when
    the job will save ('' when there is nothing left to save today). With `target` (the day
    shown), a line with each model's count follows (_locked): those in `names`, the models that
    ran or were skipped."""
    if held is not None:
        if held:
            _say(held)
    elif stale is not None:
        console.print(f"[yellow]Not saved to the prediction log: {stale}.[/]")
        return
    else:
        console.print(f"Prediction log: {sum(saved.values())} new forecast(s) saved (" +
                      ", ".join(f"{n} {m}" for m, n in saved.items()) + ").")
    line = _locked(conn, target, names) if target is not None else ""
    if line:
        _say(line)


def _model_names(models) -> list[str]:
    """The models that ran, then those skipped: the ones a 'Locked for ...' line counts."""
    return [*models, *getattr(models, "skipped", {})]


def _locked(conn, target: str, names) -> str:
    """How many of `target`'s games each model has a saved forecast for: 'Locked for Dec 13:
    elo 6/6 · margin 6/6 · margin2 4/6', so a model that saved fewer games shows. Games are
    matched by id, as the automatic update counts them (a game moved to `target` after it was
    saved counts). A model's games with only a backup save (the automatic update's, earlier that
    day) follow its count: 'elo 0/3 (backup 3)'. The year is added when it isn't this one's; ''
    when no game is on that day."""
    from nbaforecast import autorun, forecast

    day = date.fromisoformat(target)
    games = conn.execute("SELECT COUNT(*) FROM games WHERE game_date = ?", (target,)).fetchone()[0]
    if not games or not names:
        return ""
    counts = dict(conn.execute("SELECT p.model, COUNT(DISTINCT p.game_id) FROM predictions p JOIN games g "
                               "ON g.game_id = p.game_id WHERE g.game_date = ? GROUP BY p.model", (target,)))
    backups = dict(conn.execute(
        f"SELECT b.model, COUNT(DISTINCT b.game_id) FROM {forecast.BACKUP_TABLE} b JOIN games g "
        "ON g.game_id = b.game_id WHERE g.game_date = ? AND NOT EXISTS (SELECT 1 FROM predictions p "
        "WHERE p.game_id = b.game_id AND p.model = b.model) GROUP BY b.model", (target,))) \
        if forecast.has_backup_table(conn) else {}
    year = "" if day.year == forecast.eastern_today().year else f", {day.year}"
    shown = " · ".join(f"{name} {counts.get(name, 0)}/{games}"
                       + (f" (backup {backups[name]})" if backups.get(name) else "") for name in dict.fromkeys(names))
    return f"Locked for {autorun.short_date(day)}{year}: {shown}"


def _eastern_clock(stamp: str) -> str:
    """A UTC time from the schedule or the prediction log, in Eastern time: '2026-11-28T23:20:25Z' is '6:20 PM'."""
    from nbaforecast import forecast
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(forecast.EASTERN).strftime("%-I:%M %p")


def _pick_text(home_prob: float, home_margin: float, home: str, away: str) -> str:
    """A forecast as `nba today`'s Win prob and Spread columns show it: 'HOU 72% · HOU −7.5'."""
    pick, prob = (home, home_prob) if home_prob >= 0.5 else (away, 1 - home_prob)
    return f"{pick} {prob:.0%} · {pick} −{abs(home_margin):.1f}"


def _saved_picks(conn, day: str, model: str) -> dict[str, tuple]:
    """`model`'s forecasts saved before tip-off for `day`'s games, by game id: (home_prob,
    home_margin, locked_at_utc, backup). The regular save's when there is one, otherwise the
    automatic update's backup save of that day (backup True), as forecast.prediction_log grades
    them. A database without the backup table has no backups. Read only."""
    from nbaforecast import forecast

    picks = {}
    tables = [forecast.LOG_TABLE] + ([forecast.BACKUP_TABLE] if forecast.has_backup_table(conn) else [])
    for table in tables:
        for game_id, prob, margin, at in conn.execute(f"SELECT game_id, home_prob, home_margin, locked_at_utc "
                                                      f"FROM {table} WHERE game_date = ? AND model = ?", (day, model)):
            picks.setdefault(game_id, (prob, margin, at, table == forecast.BACKUP_TABLE))
    return picks


def _grade(saved: tuple | None, home_won: bool) -> str:
    """A finished game's grade in `nba today`: the forecast saved before tip-off, hit or miss (as
    `nba log` grades it), marked '(backup)' when it's the backup save's (the regular save missed
    the game), or '(not locked)' when none was saved, with nothing to grade."""
    if saved is None:
        return "[dim](not locked)[/]"
    grade = "[green]hit[/]" if (saved[0] >= 0.5) == home_won else "[red]miss[/]"
    return grade + (" [dim](backup)[/]" if len(saved) > 3 and saved[3] else "")


def _print_today_line(cfg) -> None:
    """The yellow line about the automatic update that `nba today` (and an `nba update` that
    left the save to the job) prints when something needs a look."""
    line = _autorun_line(cfg, for_today=True)
    if line:
        console.print(f"[yellow]{escape(line)}[/]")


@app.command(rich_help_panel=EVERY_DAY)
def log(last: int = typer.Option(20, help="How many recent forecasts to list."),
        model: str = typer.Option(None, help=f"{MODEL_CHOICES} (default: main_model in config.yaml).")):
    """How the forecasts saved before tip-off have done (and the main model vs the challenger)."""
    from nbaforecast import forecast

    _check_model(model)
    conn = _connect()
    cfg = load_config()
    model = model or cfg.main_model
    entries = forecast.prediction_log(conn, model)
    if entries.empty:
        console.print(f"No {model} forecasts in the prediction log yet. `nba today` saves forecasts before tip-off.")
        raise typer.Exit(0)
    s = forecast.log_summary(entries)
    teams = forecast.team_lookup(conn)
    abbr = lambda tid: teams.get(tid, {}).get("abbr", "?")
    table = Table(title=f"Prediction log ({model}): {s['hits']}–{s['misses']} on {s['graded']} graded ({s['locked']} saved)")
    for col in ["Date", "Matchup", "Pick", "Prob", "Spread", "Final", "Result"]:
        table.add_column(col, justify="left" if col == "Matchup" else "right", no_wrap=True)
    shown = entries.head(last)
    for e in shown.itertuples():
        home_fav = e.home_prob >= 0.5
        pick = abbr(e.home_team_id) if home_fav else abbr(e.away_team_id)
        final, result = "—", "pending"
        if e.status == "final":
            final = f"{int(e.away_pts)}–{int(e.home_pts)}"   # whole points: a pending game makes the column decimal
            result = "[green]hit[/]" if e.hit else "[red]miss[/]"
        if e.backup:   # no regular save of this game: the automatic update's backup from earlier that day
            result += " [dim](backup)[/]"
        table.add_row(e.game_date, f"{abbr(e.away_team_id)} @ {abbr(e.home_team_id)}", pick,
                      f"{max(e.home_prob, 1 - e.home_prob):.0%}", f"−{abs(e.home_margin):.1f}", final, result)
    console.print(table)
    if shown["backup"].any():
        _say("(backup): the game has no regular save from before tip-off, so the backup saved earlier that day "
             "is graded.")
    if s["graded"]:
        console.print(f"Accuracy {s['accuracy']:.1%} · Brier {s['brier']:.3f} · spread error {s['spread_mae']:.1f} pts")
    # The main model against the challenger, on the games both locked: the switch rule's numbers.
    main, other = cfg.main_model, forecast.challenger_model(cfg)
    has = lambda m: conn.execute("SELECT 1 FROM predictions WHERE model = ? LIMIT 1", (m,)).fetchone() is not None
    if model in (main, other) and main != other and has(main) and has(other):
        from nbaforecast import autorun, autorun_entry
        runs = autorun.run_intervals(autorun_entry.read_records(autorun.paths(cfg).runs))
        h2h = forecast.head_to_head(conn, main, other, runs)
        rule = h2h["rule"]
        if rule["applies"]:   # how far along the switch rule is, as the dashboard says it
            console.print(_shared_so_far(h2h["games"], rule))
        console.print(forecast.head_to_head_line(h2h) + _left_out(h2h))
        backup = forecast.backup_line(h2h)   # the games the regular saves don't pair, on their backups
        if backup:
            console.print(_plainly(backup))
        about = (f" ({other} becomes main_model only by hand, decided on the first {rule['min_games']} shared graded "
                 f"games: a lower Brier on them)") if rule["applies"] else ""
        console.print(f"Switch rule{about}: {rule['verdict']}")


def _shared_so_far(games: int, rule: dict) -> str:
    """`nba log`'s sentence above the head-to-head numbers, the dashboard's own: 'Shared games
    so far: 10 of the 500 that decide the switch; too early to call.'"""
    need = rule["min_games"]
    if rule["decided"]:
        return f"Shared games so far: {games}. The switch was decided on the first {need}: see the switch rule below."
    return f"Shared games so far: {games} of the {need} that decide the switch; too early to call."


def _left_out(h2h: dict) -> str:
    """The shared games not in the head-to-head numbers, spelled out: '; 4 more pending; 1 saved
    in different runs, so not compared; 2 no longer scheduled' ('' when there are none).
    forecast.head_to_head_extras's list, with 'locked in different runs (left out)' said plainly."""
    from nbaforecast import forecast
    return _plainly(forecast.head_to_head_extras(h2h))


def _plainly(text: str) -> str:
    """forecast's 'locked in different runs (left out)' as `nba log` says it: 'saved in different
    runs, so not compared' (the head-to-head line's and the backup line's)."""
    return text.replace("locked in different runs (left out)", "saved in different runs, so not compared")


@app.command(rich_help_panel=RESEARCH)
def playoffs(sims: int = typer.Option(None, help="Simulated seasons (default from config.yaml)."),
             conference: str = typer.Option(None, help="East or West (default: both)."),
             backtest: bool = typer.Option(False, "--backtest", help="Score the simulator on past seasons instead.")):
    """Odds for each team to make the playoffs, reach each round, and win the title."""
    from nbaforecast import forecast

    cfg = load_config()
    conn = _connect()
    if backtest:
        _playoff_backtest(conn, cfg)
        return
    with console.status("Simulating the rest of the season..."):
        result, snap = forecast.season_odds(conn, cfg, sims=sims)
    teams = forecast.team_lookup(conn)
    odds = result.odds
    played = len(snap.played)
    for conf in ("East", "West"):
        if conference and conference.lower() != conf.lower():
            continue
        # By projected record, like standings (wins to one decimal, as the dashboard gets them), then the odds.
        rows = (odds[odds["conference"] == conf].assign(by_wins=lambda d: d["wins"].round(1))
                .sort_values(["by_wins", "make_playoffs", "title"], ascending=False))
        table = Table(title=f"{conf} · {result.sims:,} simulated seasons")
        for col in ["Team", "Proj. W–L", "Range", "Playoffs", "Play-in", "2nd round", "Conf. finals", "Finals", "Title"]:
            table.add_column(col, justify="left" if col == "Team" else "right")
        for r in rows.itertuples():
            pct = lambda x: "<1%" if 0 < x < 0.005 else f"{x:.0%}"
            table.add_row(teams.get(r.team_id, {}).get("abbr", "?"), f"{r.wins:.0f}–{82 - r.wins:.0f}",
                          f"{r.wins_low:.0f}–{r.wins_high:.0f}", pct(r.make_playoffs), pct(r.playin),
                          pct(r.second_round), pct(r.conf_finals), pct(r.finals), f"[cyan]{pct(r.title)}[/]")
        console.print(table)
    console.print(f"From {played} games played. Each simulated season gives every team a random strength shift "
                  f"(spread {result.tau:g} points), because a rating measured now is uncertain. Range: 80% of "
                  f"simulated seasons land between these win totals. The simulations use the margin model.")


def _playoff_backtest(conn, cfg) -> None:
    from nbaforecast.eval.sim_backtest import backtest_simulator, playoff_weighting_test
    from nbaforecast.features.build import build_from_db
    from nbaforecast.models.margin import FIRST_TRAIN_SEASON, run_margin

    first, last = FIRST_TRAIN_SEASON + 1, cfg.splits.validate[1]
    with console.status("Replaying past seasons (about a minute)..."):
        features = build_from_db(conn, cfg.elo)
        run = run_margin(features, cfg.margin, (first, last))
        bt = backtest_simulator(features, run, range(first, last + 1), points_per_elo=cfg.elo.points_per_elo)
        weighting = playoff_weighting_test(features, run, (first, cfg.splits.tune[1]), cfg.splits.validate)
    bt["split"] = np.where(bt["season"] <= cfg.splits.tune[1], "tune", "validate")
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    bt.to_csv(cfg.reports_dir / "simulator_backtest.csv", index=False)
    weighting.to_csv(cfg.reports_dir / "playoff_weighting.csv", index=False)

    summary = bt.groupby(["snapshot", "split", "tau"])[
        ["playoffs_brier", "title_brier", "champion_prob", "wins_error"]].mean().reset_index()
    t = Table(title="Simulator backtest: strength uncertainty (tau) by snapshot")
    for col in ["Snapshot", "Split", "Tau", "Playoff-spot Brier", "Title Brier", "Champion's odds", "Wins miss"]:
        t.add_column(col, justify="left" if col in ("Snapshot", "Split") else "right")
    for r in summary.itertuples():
        mark = " ←" if r.tau == cfg.simulator.tau else ""
        t.add_row(r.snapshot, r.split, f"{r.tau:g}{mark}", f"{r.playoffs_brier:.4f}" if r.snapshot == "Dec 1" else "—",
                  f"{r.title_brier:.4f}", _pct(r.champion_prob), f"{r.wins_error:.1f}" if r.snapshot == "Dec 1" else "—")
    console.print(t)
    w = Table(title="Playoff weighting: top 8 at playoff minutes vs the plain model (playoff games)")
    for col in ["Split", "Model", "Games", "Brier", "Accuracy"]:
        w.add_column(col, justify="left" if col in ("Split", "Model") else "right")
    for r in weighting.itertuples():
        w.add_row(r.split, r.model, f"{r.games:,}", f"{r.brier:.4f}", _pct(r.accuracy))
    console.print(w)
    console.print("Saved: reports/simulator_backtest.csv, reports/playoff_weighting.csv")


@app.command(rich_help_panel=RESEARCH)
def cup(sims: int = typer.Option(None, help="Simulated Cups (default from config.yaml)."),
        backtest: bool = typer.Option(False, "--backtest", help="Score the Cup simulator on past Cups instead.")):
    """NBA Cup: group standings, the knockout field, and each team's odds."""
    from nbaforecast import forecast

    cfg = load_config()
    conn = _connect()
    if backtest:
        _cup_backtest(conn, cfg)
        return
    with console.status("Simulating the Cup..."):
        out = forecast.cup_odds(conn, cfg, sims=sims)
    if out is None:
        console.print("No NBA Cup games stored for this season.")
        raise typer.Exit(0)
    result, table, field = out
    teams = forecast.team_lookup(conn)
    abbr = lambda t: teams.get(t, {}).get("abbr", "?")

    for group, rows in table.groupby("group"):
        t = Table(title=group)
        for col in ["", "Team", "W–L", "Diff", "Pts"]:
            t.add_column(col, justify="left" if col == "Team" else "right")
        for r in rows.itertuples():
            t.add_row(str(r.place), abbr(r.team_id), f"{r.wins}–{r.losses}", f"{r.diff:+.0f}", f"{r.points:.0f}")
        console.print(t)

    odds = result.odds[result.odds["quarters"] > 0].copy()
    if field:
        seed = {t: (c, k + 1) for c, seeds in field.items() for k, t in enumerate(seeds)}
        odds["seed"] = odds["team_id"].map(lambda t: f"{seed[t][0]} {seed[t][1]}" + (" (WC)" if seed[t][1] == 4 else ""))
    else:
        odds["seed"] = ""
    t = Table(title=f"Knockout odds · {result.sims:,} simulated Cups")
    for col in ["Team", "Seed", "Win QF", "Win SF", "Win Cup"]:
        t.add_column(col, justify="left" if col == "Team" else "right")
    for r in odds.sort_values("champion", ascending=False).itertuples():
        t.add_row(abbr(r.team_id), r.seed, f"{r.semis:.0%}", f"{r.final:.0%}", f"[cyan]{r.champion:.0%}[/]")
    console.print(t)
    if field:
        lines = []
        for c, (s1, s2, s3, s4) in field.items():
            lines.append(f"{c}: {abbr(s4)} @ {abbr(s1)}, {abbr(s3)} @ {abbr(s2)}")
        console.print("Quarterfinals (the better seed hosts): " + "; ".join(lines) + ". Final: Dec 11, Hinkle Fieldhouse.")
    console.print("Group standings use the Cup's rules: an overtime game counts as 0 point differential. "
                  "The simulations use the margin model.")


def _cup_backtest(conn, cfg) -> None:
    from nbaforecast.eval.sim_backtest import backtest_cup
    from nbaforecast.features.build import build_from_db
    from nbaforecast.models.margin import run_margin

    with console.status("Replaying the 2023-2025 Cups (a couple of minutes)..."):
        features = build_from_db(conn, cfg.elo)
        run = run_margin(features, cfg.margin, (2023, 2025))
        bt = backtest_cup(features, run, (2023, 2024, 2025), points_per_elo=cfg.elo.points_per_elo)
    bt.to_csv(cfg.reports_dir / "cup_backtest.csv", index=False)
    t = Table(title="Cup backtest, 2023-2025 (3 tournaments: too few to tune on)")
    for col in ["Season", "Snapshot", "Tau", "Quarterfinalist Brier", "Champion Brier", "Champion's odds"]:
        t.add_column(col, justify="left" if col == "Snapshot" else "right")
    for r in bt.itertuples():
        t.add_row(str(r.season), r.snapshot, f"{r.tau:g}", f"{r.quarters_brier:.4f}" if r.snapshot == "group start" else "—",
                  f"{r.champion_brier:.4f}", _pct(r.champion_prob))
    console.print(t)
    console.print("Saved: reports/cup_backtest.csv")


@app.command(rich_help_panel=CHECK_DATA)
def injuries(backfill: bool = typer.Option(False, "--backfill", help="Fetch every past report since 2019-20 (about an "
                                           "hour the first time)."),
             since: str = typer.Option("2019-10-01", help="First date for --backfill."),
             until: str = typer.Option(None, help="Last date for --backfill (default: today).")):
    """Fetch the NBA's official injury report (today's newest, or all past ones)."""
    from nbaforecast.data.injuries import ReportFetcher, backfill as run_backfill, fetch_latest
    from nbaforecast.seasons import current_season

    cfg = load_config()
    conn = _connect()
    fetcher = ReportFetcher(cfg.raw_cache_dir / "injuries", delay=cfg.delay_seconds)
    if backfill:
        def progress(i, n):
            if i % 100 == 0 or i == n:
                console.print(f"[cyan]{i}/{n}[/] reports ({fetcher.downloads} downloaded, the rest already saved)")
        stats = run_backfill(conn, fetcher, date.fromisoformat(since), date.fromisoformat(until) if until else date.today(),
                             on_progress=progress)
        console.print(f"{stats['reports']} reports read, {stats['missing']} not published, {stats['unreadable']} unreadable, "
                      f"{stats['rows']:,} player rows, {fetcher.downloads} downloads.")
    report = fetch_latest(conn, fetcher, season_label(current_season(date.today())))
    if report is None:
        console.print("[yellow]No injury report listed right now.[/]")
    else:
        out = report.rows[report.rows["status"].isin(["Out", "Doubtful"])]
        console.print(f"Latest report: {report.published:%b %-d, %-I:%M %p} ET · {len(report.rows)} players listed, "
                      f"{len(out)} Out or Doubtful.")
    unmatched = conn.execute("SELECT COUNT(*), SUM(player_id IS NULL), SUM(team_id IS NULL) FROM injury_reports").fetchone()
    console.print(f"Stored: {unmatched[0]:,} rows · {unmatched[1] or 0:,} without a matched player · "
                  f"{unmatched[2] or 0:,} without a matched team.")


@app.command(rich_help_panel=CHECK_DATA)
def odds(path: str = typer.Argument(..., help="A CSV with date,home,away,home_spread[,home_moneyline,away_moneyline].")):
    """Import Vegas lines from a file you downloaded, as a backtest benchmark."""
    from pathlib import Path

    from nbaforecast.data.odds import import_lines

    file = Path(path).expanduser()
    if not file.exists():
        console.print(f"[red]No file at {file}.[/]")
        raise typer.Exit(1)
    try:
        stats = import_lines(_connect(), file, source=file.name)
    except ValueError as error:
        console.print(f"[red]{error}[/]")
        raise typer.Exit(1)
    console.print(f"{stats['matched']:,} of {stats['lines']:,} lines matched to stored games.")
    for line in stats["unmatched"][:10]:
        console.print(f"  [yellow]no game found:[/] {line}")
    if len(stats["unmatched"]) > 10:
        console.print(f"  ...and {len(stats['unmatched']) - 10} more")


@app.command(rich_help_panel=EVERY_DAY)
def dashboard(port: int = typer.Option(8000, help="Local port."),
              no_browser: bool = typer.Option(False, "--no-browser", help="Don't open a browser tab.")):
    """Open the dashboard in a browser tab (runs on this Mac only)."""
    import threading
    import webbrowser

    import uvicorn

    url = f"http://127.0.0.1:{port}"
    console.print(f"Dashboard at [cyan]{url}[/] (Ctrl+C to stop)")
    if not no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run("nbaforecast.dashboard.server:app", host="127.0.0.1", port=port, log_level="warning")


auto_app = typer.Typer(help="The automatic update (macOS): saves each day's forecasts before tip-off.",
                       no_args_is_help=True)
app.add_typer(auto_app, name="auto", rich_help_panel=EVERY_DAY)


@auto_app.command("install")
def auto_install(dry_run: bool = typer.Option(False, "--dry-run", help="Print the plist and the steps; "
                                              "write and load nothing."),
                 force: bool = typer.Option(False, "--force", help="Install even though this folder isn't on main "
                                            "with its code committed (the job would skip every run).")):
    """Turn on the automatic update: install and load its launchd job (checks every 15 minutes)."""
    from nbaforecast import autorun, autorun_entry, autorun_status, forecast, launchd
    from nbaforecast.config import PROJECT_ROOT

    cfg = load_config()
    p = autorun.paths(cfg)
    problem = "" if force else autorun.git_check(PROJECT_ROOT)   # the job's own git guard, before every run
    if problem and not dry_run:
        for line in _not_installable(problem):
            _say(line)
        raise typer.Exit(1)
    lock = lambda: autorun.run_lock(p.lock, "nba auto install", wait=True, on_wait=_waiting)
    code = launchd.install(PROJECT_ROOT, cfg.database, lock, dry_run=dry_run, say=_say)
    if dry_run and problem:
        _say(f"A real install would stop first: {problem}, and the job would skip every run (--force installs "
             "anyway).")
    if dry_run or code:
        raise typer.Exit(code)
    autorun_entry.append_record(p.runs, {"event": "installed", "at": autorun.stamp(forecast.utc_now()),
                                         "commit": autorun.git_commit(PROJECT_ROOT)})
    if cfg.auto.notify:
        autorun_entry.notify(autorun_entry.NOTICE_TITLE, "The automatic update is on. A notice like this one "
                             "appears only when something needs a look.")
    _say("The automatic update is on: launchd runs a check every 15 minutes, starting now.")
    _say("macOS may show 'Background Items Added'. The item can appear as python3.12 or as an unidentified "
         "developer in System Settings > General > Login Items & Extensions: leave it switched on.")
    _say("A test notification was sent. If none appeared, open Script Editor once and allow its notifications "
         "(System Settings > Notifications > Script Editor); nba auto notify-test sends another.")
    for line in autorun_status.status_lines(cfg):
        _say(line)


def _not_installable(problem: str) -> list[str]:
    """Why `nba auto install` stops when the job's git guard (autorun.git_check) fails here, and
    what to do. The job runs the guard before every run and skips the run when it fails, so a job
    installed from this folder would save nothing."""
    if problem.startswith("uncommitted"):
        fix = "Commit those changes (or undo them), then run nba auto install again."
    elif "branch" in problem or "detached" in problem:
        fix = ("Run nba auto install in the copy of the project that is on main (git worktree list shows "
               "each copy and its branch), or switch this folder to main.")
    elif "developer tools" in problem:
        fix = "Install them (xcode-select --install), then run nba auto install again."
    else:
        fix = "Fix that, then run nba auto install again."
    return [f"Can't install: {problem}.",
            "The job checks this before every run and skips the run when it fails, so it would save nothing.",
            fix + " To install anyway, add --force."]


@auto_app.command("status")
def auto_status():
    """What the automatic update has done today and will do next."""
    from nbaforecast import autorun_status

    for line in autorun_status.status_lines(load_config()):
        _say(line)
    hint = _path_hint()
    if hint:
        _say(hint)


@auto_app.command("remove")
def auto_remove():
    """Turn off the automatic update: unload its launchd job and delete the plist (data/auto is kept)."""
    from nbaforecast import autorun, autorun_entry, forecast, launchd

    cfg = load_config()
    p = autorun.paths(cfg)
    lock = lambda: autorun.run_lock(p.lock, "nba auto remove", wait=True, on_wait=_waiting)
    code = launchd.remove(lock, say=_say)
    if code == 0:
        autorun_entry.append_record(p.runs, {"event": "removed", "at": autorun.stamp(forecast.utc_now())})
    raise typer.Exit(code)


@auto_app.command("run")
def auto_run(dry_run: bool = typer.Option(False, "--dry-run", help="Print what a check would decide; download, "
                                          "write and start nothing."),
             at: str = typer.Option(None, "--at", help="With --dry-run: decide for this moment, an ISO time such "
                                    "as 2026-12-04T23:00:00Z (one without a zone is read as UTC).")):
    """One check, as launchd runs it every 15 minutes. It follows the same rule, so it's safe to run by hand."""
    from nbaforecast import autorun, autorun_entry, forecast

    if at is not None and not dry_run:
        console.print("[red]--at only works with --dry-run.[/]")
        raise typer.Exit(2)
    if not dry_run:
        raise typer.Exit(autorun_entry.main(["run"]))
    try:
        moment, zoned = _utc_time(at) if at else (forecast.utc_now(), True)
    except ValueError:
        console.print(f"[red]--at must be an ISO time such as 2026-12-04T23:00:00Z, not {escape(at)}.[/]")
        raise typer.Exit(2)
    lines = autorun.explain(load_config(), moment)
    if not zoned:   # say so next to the time it gave, before 'Nothing is downloaded...'
        first, dot, rest = lines[0].partition(". ")
        lines[0] = f"{first} {NO_ZONE}{dot}{rest}" if dot else f"{lines[0]} {NO_ZONE}"
    for line in lines:
        _say(line)


NO_ZONE = "(no zone given: read as UTC)"   # the dry run's note for an --at such as 2026-12-14 17:00


def _utc_time(text: str) -> tuple[datetime, bool]:
    """An ISO time in UTC, and whether the text gave its zone ('Z' or an offset such as -06:00).
    One written without a zone is taken as UTC."""
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc), False
    return moment.astimezone(timezone.utc), True


@auto_app.command("notify-test")
def auto_notify_test():
    """Send one test notification, to check that macOS shows them."""
    from nbaforecast import autorun_entry

    if autorun_entry.notify(autorun_entry.NOTICE_TITLE, "Test: the automatic update's notices look like this."):
        _say("Sent a test notification. If none appeared, open Script Editor once and allow its notifications "
             "(System Settings > Notifications > Script Editor).")
    else:
        console.print("[red]Couldn't run osascript, so no notification was sent.[/]")
        raise typer.Exit(1)


@auto_app.command("attempt", hidden=True)
def auto_attempt(day: str = typer.Option(..., "--day", help="The Eastern day to save, YYYY-MM-DD."),
                 kind: str = typer.Option("lock", "--kind", help="lock (download and save), backup (download and "
                                          "save to the backup table) or refresh (download only)."),
                 last_chance: bool = typer.Option(False, "--last-chance", help="Save even without a current "
                                                  "injury report."),
                 run_id: str = typer.Option(None, "--run-id", help="Set by the check that started this run.")):
    """One try of the automatic update. A check starts it; it gates itself (the day and the
    window), so running it by hand can't save at the wrong time."""
    import signal

    from nbaforecast import autorun

    if kind not in ("lock", autorun.BACKUP, "refresh"):
        console.print("[red]--kind must be lock, backup or refresh.[/]")
        raise typer.Exit(2)
    previous = signal.signal(signal.SIGTERM, autorun.stop_on_sigterm)   # stopped: transactions roll back
    try:
        outcome = autorun.attempt(load_config(), date.fromisoformat(day), kind, last_chance=last_chance,
                                  run_id=run_id, say=_say, show_checks=_print_checks)
    finally:
        signal.signal(signal.SIGTERM, previous)
    _say(f"Outcome: {outcome.outcome}" + (f" ({outcome.detail})" if outcome.detail else ""))


@app.callback()
def main():
    """NBA forecasting model."""


# Within each group, `nba --help` lists the commands in this order (typer keeps the list's order,
# and `auto`, a group of commands, comes after them). A command not named here goes last.
HELP_ORDER = ("today", "log", "dashboard", "update", "status",   # Every day
              "check", "games", "injuries", "odds",              # Check the data
              "backtest", "inputs", "tune", "playoffs", "cup")   # Research


def _help_rank(info) -> int:
    name = info.name or info.callback.__name__
    return HELP_ORDER.index(name) if name in HELP_ORDER else len(HELP_ORDER)


app.registered_commands.sort(key=_help_rank)


if __name__ == "__main__":
    app()
