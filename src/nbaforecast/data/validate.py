"""Data checks that run after every update.

Each check looks for one specific way the data could be silently wrong. "error" means the
data can't be trusted until it's fixed; "warning" means something worth a look.

Example: if a 2015-16 game were downloaded twice, or one team's row went missing, the
"two rows per game" or "season game count" check would fail and name the game.
"""

from dataclasses import dataclass
from datetime import date

from nbaforecast.seasons import (
    CUP_GAMES_PER_SEASON, FIRST_CUP_SEASON, current_season, expected_games_per_team,
    expected_regular_games,
)


@dataclass
class Issue:
    check: str
    severity: str  # "error" or "warning"
    detail: str


def _rows(conn, sql, params=()):
    return conn.execute(sql, params).fetchall()


def check_two_rows_per_game(conn) -> list[Issue]:
    """Every finished game has exactly one home team row and one away team row."""
    bad = _rows(conn, """
        SELECT g.game_id, COUNT(t.team_id), SUM(t.is_home)
        FROM games g LEFT JOIN team_box t ON t.game_id = g.game_id
        WHERE g.status = 'final' GROUP BY g.game_id
        HAVING COUNT(t.team_id) != 2 OR SUM(t.is_home) != 1""")
    return [Issue("two_rows_per_game", "error", f"game {g}: {n} team rows, {h} marked home") for g, n, h in bad]


def check_orphan_team_rows(conn) -> list[Issue]:
    """Every team row belongs to a stored game (catches games dropped for having two home teams)."""
    bad = _rows(conn, """
        SELECT DISTINCT t.game_id FROM team_box t LEFT JOIN games g ON g.game_id = t.game_id
        WHERE g.game_id IS NULL""")
    return [Issue("orphan_team_rows", "error", f"team rows for game {g} but no game record") for (g,) in bad]


def check_scores_match(conn) -> list[Issue]:
    """The score on the game record equals each team's own points total."""
    bad = _rows(conn, """
        SELECT g.game_id FROM games g
        JOIN team_box h ON h.game_id = g.game_id AND h.team_id = g.home_team_id
        JOIN team_box a ON a.game_id = g.game_id AND a.team_id = g.away_team_id
        WHERE g.status = 'final' AND (h.pts != g.home_pts OR a.pts != g.away_pts)""")
    return [Issue("scores_match", "error", f"game {g}: score doesn't match team rows") for (g,) in bad]


def check_no_ties(conn) -> list[Issue]:
    bad = _rows(conn, "SELECT game_id FROM games WHERE status = 'final' AND home_pts = away_pts")
    return [Issue("no_ties", "error", f"game {g} is recorded as a tie") for (g,) in bad]


def check_season_game_counts(conn, today: date) -> list[Issue]:
    """Finished seasons have the right number of regular-season games (1,230 normally)."""
    issues = []
    for season, n in _rows(conn, """
            SELECT season, COUNT(*) FROM games
            WHERE game_type = 'regular' AND status = 'final' GROUP BY season"""):
        if season < current_season(today) and n != expected_regular_games(season):
            issues.append(Issue("season_game_count", "error",
                                f"{season}-{(season + 1) % 100:02d}: {n} regular-season games, expected {expected_regular_games(season)}"))
    return issues


def check_games_per_team(conn, today: date) -> list[Issue]:
    """In finished seasons every team played the same number of games (82 normally)."""
    issues = []
    for season, team, n in _rows(conn, """
            SELECT g.season, t.team_abbr, COUNT(*) FROM games g
            JOIN team_box t ON t.game_id = g.game_id
            WHERE g.game_type = 'regular' AND g.status = 'final'
            GROUP BY g.season, t.team_id"""):
        expected = expected_games_per_team(season, team)
        if season < current_season(today) and expected is not None and n != expected:
            issues.append(Issue("games_per_team", "error", f"{season}: {team} played {n} games, expected {expected}"))
    return issues


def check_player_points(conn) -> list[Issue]:
    """Each team's player points add up to the team's points."""
    bad = _rows(conn, """
        SELECT t.game_id, t.team_abbr, t.pts, SUM(p.pts) FROM team_box t
        JOIN player_box p ON p.game_id = t.game_id AND p.team_id = t.team_id
        GROUP BY t.game_id, t.team_id HAVING SUM(p.pts) != t.pts""")
    return [Issue("player_points", "warning", f"game {g} {team}: players total {sp}, team {tp}")
            for g, team, tp, sp in bad]


def check_player_minutes(conn) -> list[Issue]:
    """Each team's player minutes add up to the team's minutes (240 plus 25 per overtime).
    Minutes are rounded per player, so a gap of up to 5 is allowed.

    Known source gap: about 125 team-games in 2005-06 and 2006-07 have incomplete player
    minutes in the NBA's own logs (player points still add up). These stay as warnings.
    """
    bad = _rows(conn, """
        SELECT t.game_id, t.team_abbr, t.minutes, SUM(p.minutes) FROM team_box t
        JOIN player_box p ON p.game_id = t.game_id AND p.team_id = t.team_id
        GROUP BY t.game_id, t.team_id HAVING ABS(SUM(p.minutes) - t.minutes) > 5""")
    return [Issue("player_minutes", "warning", f"game {g} {team}: players {sm:.0f} min, team {tm:.0f} min")
            for g, team, tm, sm in bad]


def check_missing_player_rows(conn) -> list[Issue]:
    bad = _rows(conn, """
        SELECT t.game_id, t.team_abbr FROM team_box t
        LEFT JOIN player_box p ON p.game_id = t.game_id AND p.team_id = t.team_id
        WHERE p.player_id IS NULL""")
    return [Issue("missing_player_rows", "error", f"game {g} {team}: no player rows") for g, team in bad]


def check_cup_counts(conn, today: date) -> list[Issue]:
    """Finished NBA Cup seasons have 67 games: 60 group games and 7 knockout games."""
    issues = []
    for season in range(FIRST_CUP_SEASON, current_season(today)):
        (n,) = conn.execute("SELECT COUNT(*) FROM games WHERE season = ? AND cup_stage IS NOT NULL AND status = 'final'",
                            (season,)).fetchone()
        has_any = conn.execute("SELECT 1 FROM games WHERE season = ? LIMIT 1", (season,)).fetchone()
        if has_any and n != CUP_GAMES_PER_SEASON:
            issues.append(Issue("cup_game_count", "error", f"{season}: {n} Cup games, expected {CUP_GAMES_PER_SEASON}"))
    return issues


def check_arena_coverage(conn) -> list[Issue]:
    """Every team in every season has a home-arena location (needed later for travel)."""
    bad = _rows(conn, """
        SELECT ts.season, ts.team_abbr FROM team_seasons ts
        WHERE NOT EXISTS (SELECT 1 FROM arenas a WHERE a.team_id = ts.team_id
                          AND ts.season BETWEEN a.first_season AND a.last_season)""")
    return [Issue("arena_coverage", "error", f"{s}: no arena location for {team}") for s, team in bad]


def check_unlisted_venues(conn) -> list[Issue]:
    """Every city a game was played in is listed in arenas.csv, as a team's home (or second
    home, like the Spurs in Austin) or as a neutral venue. A new city, say a first-ever game
    in Abu Dhabi, shows up here so it gets classified on purpose."""
    bad = _rows(conn, """
        SELECT arena_city, COUNT(*), MIN(game_date) FROM games
        WHERE arena_city IS NOT NULL AND arena_city NOT IN (SELECT city FROM arenas)
        GROUP BY arena_city""")
    return [Issue("unlisted_venue", "warning", f"{city}: {n} game(s) from {d}, not in arenas.csv") for city, n, d in bad]


def check_stale_scheduled(conn, today: date) -> list[Issue]:
    """Games still marked 'scheduled' more than a day after their date (postponed, or not yet updated)."""
    bad = _rows(conn, "SELECT game_id, game_date FROM games WHERE status = 'scheduled' AND game_date < date(?, '-1 day')",
                (today.isoformat(),))
    return [Issue("stale_scheduled", "warning", f"game {g} on {d} still has no final score") for g, d in bad]


def run_checks(conn, today: date | None = None) -> list[Issue]:
    today = today or date.today()
    return [
        *check_two_rows_per_game(conn), *check_orphan_team_rows(conn), *check_scores_match(conn),
        *check_no_ties(conn), *check_season_game_counts(conn, today), *check_games_per_team(conn, today),
        *check_missing_player_rows(conn), *check_player_points(conn), *check_player_minutes(conn),
        *check_cup_counts(conn, today), *check_arena_coverage(conn), *check_unlisted_venues(conn),
        *check_stale_scheduled(conn, today),
    ]


CHECK_NAMES = [
    "two_rows_per_game", "orphan_team_rows", "scores_match", "no_ties", "season_game_count",
    "games_per_team", "missing_player_rows", "player_points", "player_minutes", "cup_game_count",
    "arena_coverage", "unlisted_venue", "stale_scheduled",
]
