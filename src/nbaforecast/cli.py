"""The `nba` command.

    nba update            download anything new and run the data checks
    nba update --rebuild  reprocess every season from saved responses
    nba status            what's stored, season by season
    nba check             run the data checks on their own
    nba games LAL         a team's most recent games (to compare with nba.com)
"""

from collections import Counter
from datetime import date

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


@app.callback()
def main():
    """NBA forecasting model."""


if __name__ == "__main__":
    app()
