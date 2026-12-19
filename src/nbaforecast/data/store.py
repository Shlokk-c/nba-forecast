"""The SQLite database: one file, data/nba.sqlite, that holds everything.

`nba update` is safe to run any number of times. Each season is rebuilt from its source
data and swapped in as a whole (replace_season), so running it twice never creates
duplicates, a game stored as "scheduled" becomes final once it's played, and a game that
disappears from the source (cancelled, or re-numbered) disappears here too.
Small lookup tables use upsert: insert the row, or update it if it already exists.
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    game_id          TEXT PRIMARY KEY,   -- e.g. 0022400062; first 3 digits = game type
    season           INTEGER NOT NULL,   -- 2024 means 2024-25
    game_date        TEXT NOT NULL,      -- YYYY-MM-DD, US Eastern date
    tip_utc          TEXT,               -- scheduled tip-off time in UTC, when known
    game_type        TEXT NOT NULL,      -- regular | playoffs | playin | cup_final
    status           TEXT NOT NULL,      -- final | scheduled
    home_team_id     INTEGER NOT NULL,
    away_team_id     INTEGER NOT NULL,
    home_pts         INTEGER,
    away_pts         INTEGER,
    overtime_periods INTEGER,
    neutral_site     INTEGER NOT NULL DEFAULT 0,
    arena_name       TEXT,
    arena_city       TEXT,
    cup_stage        TEXT,               -- group | knockout | final | cup (stage unknown)
    cup_group        TEXT                -- e.g. "West Group B"
);
CREATE INDEX IF NOT EXISTS games_by_date ON games (game_date);
CREATE INDEX IF NOT EXISTS games_by_season ON games (season, game_type);

CREATE TABLE IF NOT EXISTS team_box (
    game_id TEXT NOT NULL, team_id INTEGER NOT NULL, team_abbr TEXT, is_home INTEGER NOT NULL,
    minutes REAL, fgm INTEGER, fga INTEGER, fg3m INTEGER, fg3a INTEGER, ftm INTEGER,
    fta INTEGER, oreb INTEGER, dreb INTEGER, ast INTEGER, stl INTEGER, blk INTEGER,
    tov INTEGER, pf INTEGER, pts INTEGER, plus_minus REAL,
    PRIMARY KEY (game_id, team_id)
);

CREATE TABLE IF NOT EXISTS player_box (
    game_id TEXT NOT NULL, player_id INTEGER NOT NULL, player_name TEXT, team_id INTEGER NOT NULL,
    minutes REAL, fgm INTEGER, fga INTEGER, fg3m INTEGER, fg3a INTEGER, ftm INTEGER,
    fta INTEGER, oreb INTEGER, dreb INTEGER, ast INTEGER, stl INTEGER, blk INTEGER,
    tov INTEGER, pf INTEGER, pts INTEGER, plus_minus REAL,
    PRIMARY KEY (game_id, player_id)
);
CREATE INDEX IF NOT EXISTS player_box_by_team ON player_box (team_id, game_id);

-- The abbreviation and name each franchise used each season (SEA -> OKC keeps one team_id).
CREATE TABLE IF NOT EXISTS team_seasons (
    season INTEGER NOT NULL, team_id INTEGER NOT NULL, team_abbr TEXT NOT NULL, team_name TEXT NOT NULL,
    PRIMARY KEY (season, team_id)
);

-- Where each team played its home games, for travel distance and time zones.
CREATE TABLE IF NOT EXISTS arenas (
    team_id INTEGER, team_abbr TEXT, first_season INTEGER NOT NULL, last_season INTEGER NOT NULL,
    city TEXT NOT NULL, latitude REAL NOT NULL, longitude REAL NOT NULL, timezone TEXT NOT NULL,
    note TEXT
);

-- What was downloaded when, so `nba status` can say how fresh the data is.
CREATE TABLE IF NOT EXISTS fetch_log (
    kind TEXT NOT NULL, season INTEGER NOT NULL, season_type TEXT NOT NULL,
    fetched_at_utc TEXT NOT NULL, rows INTEGER NOT NULL, from_cache INTEGER NOT NULL,
    PRIMARY KEY (kind, season, season_type)
);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

-- The NBA's official injury report, one row per player listed in one report.
-- published_utc is the report's own publish time; a forecast only uses reports
-- published at least 30 minutes before tip-off.
CREATE TABLE IF NOT EXISTS injury_reports (
    published_utc TEXT NOT NULL,
    game_date     TEXT NOT NULL,
    team_id       INTEGER,
    team_name     TEXT,
    player_id     INTEGER,            -- matched by name to player box scores; NULL if no match
    player_name   TEXT NOT NULL,      -- as printed, e.g. "Bagley III, Marvin"
    status        TEXT NOT NULL,      -- Out | Doubtful | Questionable | Probable | Available
    PRIMARY KEY (published_utc, game_date, team_name, player_name)
);
CREATE INDEX IF NOT EXISTS injury_reports_by_game ON injury_reports (game_date, team_id);

-- Vegas lines, imported from a file you provide (`nba odds FILE.csv`). Benchmark only.
CREATE TABLE IF NOT EXISTS odds (
    game_id        TEXT PRIMARY KEY,
    source         TEXT NOT NULL,     -- the file it came from
    home_spread    REAL NOT NULL,     -- -5.5 = home favored by 5.5
    home_moneyline REAL,
    away_moneyline REAL,
    home_prob      REAL NOT NULL      -- win chance implied by the line
);

-- The prediction log: forecasts saved before tip-off and never edited (insert only).
-- Rebuilding seasons never touches this table. Results come from `games` when read.
CREATE TABLE IF NOT EXISTS predictions (
    game_id       TEXT NOT NULL,
    model         TEXT NOT NULL,      -- e.g. "elo"
    locked_at_utc TEXT NOT NULL,      -- when it was saved; always before tip_utc
    tip_utc       TEXT,
    game_date     TEXT NOT NULL,
    home_team_id  INTEGER NOT NULL,
    away_team_id  INTEGER NOT NULL,
    home_prob     REAL NOT NULL,
    home_margin   REAL NOT NULL,      -- predicted home margin; the spread is its negative
    proj_home     REAL,
    proj_away     REAL,
    data_through  TEXT,               -- the last game date whose results the forecast used
    settings      TEXT NOT NULL,      -- model settings as JSON, so old rows stay explainable
    PRIMARY KEY (game_id, model)
);

-- Backup saves: the same forecasts, saved earlier on the game day by the automatic update's
-- backup run (from 12:00 PM ET), insert only, with the same columns. A backup row is used only
-- for a game and model with no row in `predictions` (forecast.prediction_log): so a game still
-- gets graded when the regular save before tip-off never happened (the Mac asleep). Never
-- copied into `predictions`, and never counted toward the switch rule (forecast.head_to_head).
CREATE TABLE IF NOT EXISTS backup_predictions (
    game_id       TEXT NOT NULL,
    model         TEXT NOT NULL,
    locked_at_utc TEXT NOT NULL,      -- when it was saved; always before tip_utc
    tip_utc       TEXT,
    game_date     TEXT NOT NULL,
    home_team_id  INTEGER NOT NULL,
    away_team_id  INTEGER NOT NULL,
    home_prob     REAL NOT NULL,
    home_margin   REAL NOT NULL,
    proj_home     REAL,
    proj_away     REAL,
    data_through  TEXT,
    settings      TEXT NOT NULL,
    PRIMARY KEY (game_id, model)
);
"""


def connect(path: Path | str, timeout: float = 5.0) -> sqlite3.Connection:
    """Open (or create) the database. `timeout` is how many seconds a statement waits while
    another connection is writing before it fails with 'database is locked': Python's 5 by
    default; the automatic update waits longer, so an open dashboard can't fail its run."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=timeout)
    conn.executescript(SCHEMA)
    set_meta(conn, "schema_version", str(SCHEMA_VERSION))
    return conn


def upsert(conn: sqlite3.Connection, table: str, df: pd.DataFrame, key: list[str]) -> int:
    """Insert rows, or update the existing row when the key already exists."""
    if df.empty:
        return 0
    cols = list(df.columns)
    updates = ", ".join(f"{c} = excluded.{c}" for c in cols if c not in key)
    sql = (
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)}) "
        f"ON CONFLICT ({', '.join(key)}) DO UPDATE SET {updates}"
    )
    rows = [tuple(_plain(v) for v in row) for row in df.itertuples(index=False, name=None)]
    with conn:
        conn.executemany(sql, rows)
    return len(rows)


def _plain(value):
    """Convert pandas/numpy values into types sqlite3 understands (NaN becomes NULL)."""
    if value is None:
        return None
    if isinstance(value, float) and value != value:  # NaN
        return None
    if hasattr(value, "item"):  # numpy number
        value = value.item()
        if isinstance(value, float) and value != value:
            return None
    if isinstance(value, bool):
        return int(value)
    return value


def replace_table(conn: sqlite3.Connection, table: str, df: pd.DataFrame) -> None:
    with conn:
        conn.execute(f"DELETE FROM {table}")
        if not df.empty:
            cols = list(df.columns)
            conn.executemany(
                f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                [tuple(_plain(v) for v in row) for row in df.itertuples(index=False, name=None)],
            )


def replace_season(conn: sqlite3.Connection, season: int, tables: dict[str, pd.DataFrame]) -> None:
    """Swap in a season's freshly built rows in one transaction.

    The season's old rows are deleted first, so anything that disappeared from the source
    (a cancelled game, a postponed game re-numbered) disappears here too. It's all one
    transaction: if anything fails, the old rows stay exactly as they were.
    Game IDs carry the season in digits 4-5 ("0022400062" is 2024-25), which also catches
    rows that never got a game record.
    """
    yy = f"{season % 100:02d}"
    with conn:
        for table in ("player_box", "team_box", "games"):
            conn.execute(f"DELETE FROM {table} WHERE substr(game_id, 4, 2) = ?", (yy,))
        conn.execute("DELETE FROM team_seasons WHERE season = ?", (season,))
        for table, df in tables.items():
            if df.empty:
                continue
            cols = list(df.columns)
            conn.executemany(
                f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                [tuple(_plain(v) for v in row) for row in df.itertuples(index=False, name=None)],
            )


def log_fetch(conn, kind: str, season: int, season_type: str, rows: int, from_cache: bool) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with conn:
        conn.execute(
            "INSERT INTO fetch_log VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (kind, season, season_type) "
            "DO UPDATE SET fetched_at_utc = excluded.fetched_at_utc, rows = excluded.rows, "
            "from_cache = excluded.from_cache",
            (kind, season, season_type, now, rows, int(from_cache)),
        )


def set_meta(conn, key: str, value: str) -> None:
    with conn:
        conn.execute("INSERT INTO meta VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value", (key, value))


def get_meta(conn, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def seasons_stored(conn) -> set[int]:
    return {r[0] for r in conn.execute("SELECT DISTINCT season FROM games WHERE status = 'final'")}
