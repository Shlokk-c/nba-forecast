"""The `nba` command.

    nba update            download anything new and run the data checks
    nba update --rebuild  reprocess every season from saved responses
    nba status            what's stored, season by season
    nba check             run the data checks on their own
    nba games LAL         a team's most recent games (to compare with nba.com)
    nba today             today's forecasts (saved to the prediction log before tip-off)
    nba backtest          score the model on past seasons, with the no-peeking checks
    nba tune              search Elo settings on the tuning seasons
    nba log               how the saved forecasts have done
    nba dashboard         open the dashboard in a browser tab
"""

from collections import Counter
from datetime import date, datetime, timezone

import numpy as np

import typer
from rich.console import Console
from rich.table import Table

from nbaforecast.config import load_config
from nbaforecast.data import store
from nbaforecast.data.fetch import Fetcher, FetchError
from nbaforecast.data.update import run_update
from nbaforecast.data.validate import CHECK_NAMES, run_checks
from nbaforecast.seasons import season_label

app = typer.Typer(help="NBA forecasting model: data, predictions and simulations.", no_args_is_help=True)
console = Console()


def _connect():
    return store.connect(load_config().database)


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


@app.command()
def update(rebuild: bool = typer.Option(False, help="Reprocess every season from saved responses.")):
    """Download new games, store them, and run the data checks."""
    cfg = load_config()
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
        saved = forecast.lock_all(conn, forecast.run_models(conn, cfg))
        if any(saved.values()):
            console.print("Saved to the prediction log: " + ", ".join(f"{n} {m}" for m, n in saved.items()))
    raise typer.Exit(1 if errors else 0)


@app.command()
def check(all: bool = typer.Option(False, "--all", help="List every issue, not just the first 15.")):
    """Run the data checks."""
    conn = _connect()
    if all:
        for issue in run_checks(conn):
            console.print(f"{issue.severity:7} {issue.check}: {issue.detail}")
    errors = _print_checks(conn)
    raise typer.Exit(1 if errors else 0)


@app.command()
def status():
    """What's stored, season by season."""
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
    table = Table(title="Stored data")
    for col in ["Season", "Regular", "Play-in", "Playoffs", "Cup", "Neutral", "Scheduled", "Player rows"]:
        table.add_column(col, justify="right")
    for season, *counts in rows:
        table.add_row(season_label(season), *[f"{c:,}" for c in counts])
    console.print(table)
    console.print(f"Last update: {store.get_meta(conn, 'last_update_date') or 'never'}")


@app.command()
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
    names = dict(conn.execute("SELECT team_id, team_abbr FROM team_seasons WHERE season = (SELECT MAX(season) FROM team_seasons)"))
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
    first, _, last = text.partition("-")
    return int(first), int(last or first)


def _pct(x) -> str:
    return "—" if x != x else f"{x:.1%}"


def _num(x, digits=3) -> str:
    return "—" if x != x else f"{x:.{digits}f}"


@app.command()
def backtest(
    model: str = typer.Option("margin", help="margin or elo."),
    seasons: str = typer.Option(None, help="e.g. 2019-2023 (default: the validation seasons)."),
    final_test: bool = typer.Option(False, "--final-test", help="Unlock the test seasons. Meant to be run once, at the end."),
    note: str = typer.Option("", help="A note saved with this run in reports/experiments.csv."),
):
    """Score a model on past seasons, check the no-peeking rule, and log the run."""
    from nbaforecast.eval.backtest import (
        LockedSeasonsError, backtest_elo, backtest_margin, check_seasons_allowed, log_experiment, shuffle_the_future,
        shuffle_the_future_margin,
    )
    from nbaforecast.eval.calibration import save_calibration_chart
    from nbaforecast.eval.metrics import calibration_gap
    from nbaforecast.features.build import (
        build_features, load_arenas, load_injury_reports, load_player_box, load_player_names, load_team_box,
    )
    from nbaforecast.models.elo import load_games

    if model not in ("elo", "margin"):
        console.print("[red]--model must be margin or elo.[/]")
        raise typer.Exit(1)
    cfg = load_config()
    first, last = _parse_seasons(seasons) if seasons else cfg.splits.validate
    try:
        check_seasons_allowed(first, last, cfg.splits, final_test)
    except LockedSeasonsError as error:
        console.print(f"[red]{error}[/]")
        raise typer.Exit(1)

    conn = _connect()
    games = load_games(conn)
    if model == "elo":
        result = backtest_elo(games, cfg.elo, first, last)
    else:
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
    # forecasts are made; here the future is also scrambled at two cutoffs.
    dates = sorted(result.games["game_date"].unique())
    cutoffs = [dates[len(dates) // 3], dates[2 * len(dates) // 3]]
    with console.status("Scrambling the future to check for peeking..."):
        if model == "elo":
            changed = sum(shuffle_the_future(games, cfg.elo, c, seed=i) for i, c in enumerate(cutoffs))
        else:
            changed = sum(shuffle_the_future_margin(games, team_box, arenas, cfg.elo, cfg.margin, c, seed=i,
                                                    player_box=player_box, injury_reports=reports)
                          for i, c in enumerate(cutoffs))
    verdict = "pass" if changed == 0 else "FAIL"
    store.set_meta(conn, f"no_peeking_{model}", f"{verdict} {datetime.now(timezone.utc):%Y-%m-%d}")
    color = "green" if changed == 0 else "red"
    console.print(f"No-peeking check (future scrambled after {cutoffs[0]} and {cutoffs[1]}): "
                  f"[{color}]{verdict}[/] ({changed} earlier forecasts changed)")

    for warning in result.warnings:
        console.print(f"[yellow]Warning: {warning}[/]")
    log_experiment(cfg.reports_dir / "experiments.csv", result, note or ("final test" if final_test else ""))
    console.print("Logged to reports/experiments.csv")
    raise typer.Exit(1 if changed else 0)


@app.command()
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


@app.command()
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


@app.command()
def today(day: str = typer.Option(None, "--date", help="YYYY-MM-DD (default: today, US Eastern)."),
          model: str = typer.Option(None, help="margin or elo (default: main_model in config.yaml).")):
    """Today's forecasts. Games that haven't tipped off are saved to the prediction log."""
    from nbaforecast import forecast

    cfg = load_config()
    conn = _connect()
    with console.status("Running the models..."):
        models = forecast.run_models(conn, cfg)
    fc = models.get(model) if model else forecast.main_forecast(models, cfg)
    if fc is None:
        console.print(f"[red]No forecasts from model {model!r}.[/]")
        raise typer.Exit(1)
    preds = fc.predictions
    target = day or forecast.eastern_today().isoformat()
    games_today = forecast.slate(preds, target)
    if games_today.empty and day is None:
        target = forecast.next_slate_date(preds, target)
        games_today = forecast.slate(preds, target) if target else games_today
    if games_today.empty:
        console.print(f"No games on {day or 'the schedule'}.")
        raise typer.Exit(0)

    teams = forecast.team_lookup(conn)
    abbr = lambda tid: teams.get(tid, {}).get("abbr", "?")
    elo_prob = models["elo"].predictions.set_index("game_id")["home_prob"]
    when = datetime.fromisoformat(target).strftime("%A, %b %-d")
    table = Table(title=f"{when} · {len(games_today)} games · {fc.model} model · results through {fc.last_result_date}")
    for col in ["Tip (ET)", "Matchup", "Win prob", "Elo", "Spread", "Proj.", "Why", "Result"]:
        table.add_column(col, justify="left" if col in ("Matchup", "Why") else "right", no_wrap=col != "Why")
    for g in games_today.itertuples():
        home_fav = g.home_prob >= 0.5
        pick, prob = (abbr(g.home_team_id), g.home_prob) if home_fav else (abbr(g.away_team_id), 1 - g.home_prob)
        elo_p = elo_prob.get(g.game_id, float("nan"))
        elo_cell = "—" if elo_p != elo_p else f"{(elo_p if home_fav else 1 - elo_p):.0%}"
        tip = "—"
        if isinstance(g.tip_utc, str):
            tip = datetime.fromisoformat(g.tip_utc.replace("Z", "+00:00")).astimezone(forecast.EASTERN).strftime("%-I:%M %p")
        sep = " vs " if g.neutral_site else " @ "
        tag = " · Cup" if isinstance(g.cup_stage, str) else ""
        why = ", ".join(f"{v:+.1f} {k}" for k, v in forecast.reasons_for(fc, g)[:3])
        proj = "—" if g.proj_home != g.proj_home else f"{g.proj_away:.0f}–{g.proj_home:.0f}"
        result = ""
        if g.status == "final":
            hit = (g.home_pts > g.away_pts) == home_fav
            result = f"{g.away_pts}–{g.home_pts} " + ("[green]hit[/]" if hit else "[red]miss[/]")
        table.add_row(tip, f"{abbr(g.away_team_id)}{sep}{abbr(g.home_team_id)}{tag}", f"{pick} {prob:.0%}", elo_cell,
                      f"{pick} −{abs(g.home_margin):.1f}", proj, why, result)
    console.print(table)
    console.print(f"Home court is worth {fc.home_court_points:.1f} points right now. Projected scores are away–home. "
                  f"The Elo column is Elo's chance for the same pick. Missing players show the points they cost.")
    if "missing_home" in games_today:
        now = forecast.utc_stamp(datetime.now(timezone.utc))
        for g in games_today.itertuples():
            for side, tid in (("missing_away", g.away_team_id), ("missing_home", g.home_team_id)):
                players = forecast.missing_in_points(getattr(g, side), fc.injury_points)
                if players:
                    console.print(f"  [yellow]{abbr(tid)} out:[/] " + ", ".join(f"{n} −{v:.1f}" for n, v in players))
            upcoming = isinstance(g.tip_utc, str) and g.tip_utc > now
            if not getattr(g, "has_report", 1) and g.status != "final" and upcoming:
                console.print(f"  [dim]{abbr(g.away_team_id)} @ {abbr(g.home_team_id)}: no injury report 30+ min before "
                              f"tip yet (run `nba injuries`)[/]")

    fresh, why = forecast.data_is_fresh(conn, forecast.eastern_today())
    if not fresh:
        console.print(f"[yellow]Not saved to the prediction log: {why}.[/]")
    else:
        saved = forecast.lock_all(conn, models)
        locked = conn.execute("SELECT COUNT(*) FROM predictions WHERE game_date = ? AND model = ?",
                              (target, fc.model)).fetchone()[0]
        console.print(f"Prediction log: {sum(saved.values())} new forecast(s) saved; "
                      f"{locked} {fc.model} forecasts locked for {target}.")


@app.command()
def log(last: int = typer.Option(20, help="How many recent forecasts to list."),
        model: str = typer.Option(None, help="margin or elo (default: main_model in config.yaml).")):
    """How the forecasts saved before tip-off have done."""
    from nbaforecast import forecast

    conn = _connect()
    model = model or load_config().main_model
    entries = forecast.prediction_log(conn, model)
    if entries.empty:
        console.print("The prediction log is empty. `nba today` saves forecasts before tip-off.")
        raise typer.Exit(0)
    s = forecast.log_summary(entries)
    teams = forecast.team_lookup(conn)
    abbr = lambda tid: teams.get(tid, {}).get("abbr", "?")
    table = Table(title=f"Prediction log ({model}): {s['hits']}–{s['misses']} on {s['graded']} graded ({s['locked']} saved)")
    for col in ["Date", "Matchup", "Pick", "Prob", "Spread", "Final", "Result"]:
        table.add_column(col, justify="left" if col == "Matchup" else "right", no_wrap=True)
    for e in entries.head(last).itertuples():
        home_fav = e.home_prob >= 0.5
        pick = abbr(e.home_team_id) if home_fav else abbr(e.away_team_id)
        final, result = "—", "pending"
        if e.status == "final":
            final = f"{e.away_pts}–{e.home_pts}"
            result = "[green]hit[/]" if e.hit else "[red]miss[/]"
        table.add_row(e.game_date, f"{abbr(e.away_team_id)} @ {abbr(e.home_team_id)}", pick,
                      f"{max(e.home_prob, 1 - e.home_prob):.0%}", f"−{abs(e.home_margin):.1f}", final, result)
    console.print(table)
    if s["graded"]:
        console.print(f"Accuracy {s['accuracy']:.1%} · Brier {s['brier']:.3f} · spread error {s['spread_mae']:.1f} pts")


@app.command()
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
        rows = odds[odds["conference"] == conf].sort_values(["title", "make_playoffs", "wins"], ascending=False)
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
                  f"simulated seasons land between these win totals.")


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


@app.command()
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
    console.print("Group standings use the Cup's rules: an overtime game counts as 0 point differential.")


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


@app.command()
def injuries(backfill: bool = typer.Option(False, help="Fetch every past report since 2019-20 (about an hour the first time)."),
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


@app.command()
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


@app.command()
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


@app.callback()
def main():
    """NBA forecasting model."""


if __name__ == "__main__":
    app()
