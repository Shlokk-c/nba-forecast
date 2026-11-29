"""Vegas lines as a benchmark (never as a model input).

There is no free, terms-clean source of historical NBA closing lines (Phase 4 checked:
the Kaggle datasets need a Kaggle account and were mostly scraped from betting sites;
the clean ones are paid). So the backtest's benchmarks are always-home and Elo, and this
module imports a lines file you download yourself, in a simple CSV format:

    date,home,away,home_spread,home_moneyline,away_moneyline
    2023-01-10,PHI,DET,-11.5,-800,550

    date              the game's US date (one day either side is accepted)
    home, away        NBA abbreviations for that season (PHI, NJN, SEA, ...)
    home_spread       the home team's closing spread: -11.5 means favored by 11.5
    home_moneyline    optional, American odds; used for the win chance when present

Win chance from a line:
    moneyline  each side's implied chance, with the bookmaker's margin removed.
               Example: -800 / +550 -> 88.9% and 15.4%, which add to 104.3%;
               dividing by 1.043 gives 85.2% and 14.8%.
    spread     NormalCDF(-spread / 12.5). Example: -5 -> 65.5%.
"""

import math
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SPREAD_SIGMA = 12.5
REQUIRED = ("date", "home", "away", "home_spread")


def implied_from_moneyline(home_ml: float, away_ml: float) -> float:
    def raw(ml: float) -> float:
        return 100 / (ml + 100) if ml > 0 else -ml / (-ml + 100)
    h, a = raw(home_ml), raw(away_ml)
    return h / (h + a)


def prob_from_spread(home_spread: float) -> float:
    return 0.5 * (1 + math.erf((-home_spread / SPREAD_SIGMA) / math.sqrt(2)))


def import_lines(conn, path: Path, source: str) -> dict:
    """Match each line to a stored game and save it in the odds table."""
    lines = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in lines.columns]
    if missing:
        raise ValueError(f"{path.name} is missing column(s): {', '.join(missing)}. Expected: {', '.join(REQUIRED)}")
    abbr = pd.read_sql_query("SELECT season, team_id, team_abbr FROM team_seasons", conn)
    team_id = {(r.season, r.team_abbr): r.team_id for r in abbr.itertuples(index=False)}
    games = pd.read_sql_query("SELECT game_id, game_date, season, home_team_id, away_team_id FROM games", conn)
    by_key = {(r.game_date, r.home_team_id, r.away_team_id): r.game_id for r in games.itertuples(index=False)}

    rows, unmatched = [], []
    for r in lines.itertuples(index=False):
        d = date.fromisoformat(str(r.date)[:10])
        season = d.year if d.month >= 7 else d.year - 1
        home, away = team_id.get((season, str(r.home).upper())), team_id.get((season, str(r.away).upper()))
        game_id = None
        for shift in (0, -1, 1):
            game_id = by_key.get(((d + timedelta(days=shift)).isoformat(), home, away))
            if game_id:
                break
        if not game_id:
            unmatched.append(f"{r.date} {r.away}@{r.home}")
            continue
        hml = getattr(r, "home_moneyline", None)
        aml = getattr(r, "away_moneyline", None)
        hml = None if hml is None or pd.isna(hml) else float(hml)
        aml = None if aml is None or pd.isna(aml) else float(aml)
        prob = implied_from_moneyline(hml, aml) if hml is not None and aml is not None else prob_from_spread(float(r.home_spread))
        rows.append((game_id, source, float(r.home_spread), hml, aml, prob))
    with conn:
        conn.executemany("INSERT OR REPLACE INTO odds VALUES (?,?,?,?,?,?)", rows)
    return {"lines": len(lines), "matched": len(rows), "unmatched": unmatched}


def load_odds(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT game_id, home_spread, home_prob AS vegas_prob FROM odds", conn)
