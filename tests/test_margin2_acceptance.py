"""On the real database: margin2 reproduces the research forecasts, and margin is unchanged.

It rebuilds every input from the database (about a minute per build) and needs the research
reference files, so it runs only when asked:

    NBA_ACCEPTANCE=1 uv run pytest tests/test_margin2_acceptance.py

The first two checks use seasons up to 2023-24 only, cut exactly as the research cut them;
the third builds from the whole database the way `nba` does and compares the same seasons.
Nothing is scored: forecasts are compared with saved forecasts.
"""

import importlib.util
import os
import sqlite3

import pandas as pd
import pytest

from nbaforecast.config import PROJECT_ROOT, load_config
from nbaforecast.features.build import build_features, build_from_db
from nbaforecast.models.margin import run_margin
from nbaforecast.models.margin2 import run_margin2

REFERENCE = PROJECT_ROOT / "research" / "2026-11-model-upgrade" / "reference"
BASELINE = REFERENCE.parent / "experiments" / "baseline.pkl"

pytestmark = pytest.mark.skipif(not REFERENCE.is_dir() or os.environ.get("NBA_ACCEPTANCE") != "1",
                                reason="slow: set NBA_ACCEPTANCE=1 (needs research/2026-11-model-upgrade/reference)")


@pytest.fixture(scope="module")
def features():
    """The feature table, margin2's inputs included, from the research's tables (read-only)."""
    spec = importlib.util.spec_from_file_location("research_reference_raw", REFERENCE / "raw.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    raw, cfg = reference.load_raw(), load_config()
    return build_features(raw["games"], raw["team_box"], raw["arenas"], cfg.elo, None, raw["player_box"],
                          raw["injury_reports"], None, raw["team_seasons"], cfg.margin2)


def largest_differences(ours: pd.DataFrame, saved: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """The largest |ours - saved| per column, on the same games. A forecast missing on either
    side fails here: a NaN would otherwise drop out of the max and pass the bar."""
    ours, saved = ours.set_index("game_id"), saved.set_index("game_id")
    assert sorted(ours.index) == sorted(saved.index)
    ours = ours.loc[saved.index, columns]
    missing = (ours.isna() | saved[columns].isna()).sum()
    assert not missing.any(), f"forecasts missing: {missing.to_dict()}"
    return {c: float((ours[c] - saved[c]).abs().max()) for c in columns}


def test_margin2_reproduces_the_research_forecasts(features):
    cfg = load_config()
    ours = run_margin2(features, cfg.margin2, (2006, 2023)).predictions
    saved = pd.read_pickle(REFERENCE / "margin2_final.pkl")
    assert len(saved) == 23_106
    assert max(largest_differences(ours, saved, ["home_prob", "home_margin"]).values()) <= 1e-9


def test_margin_forecasts_are_unchanged(features):
    cfg = load_config()
    ours = run_margin(features, cfg.margin, (2006, 2023)).predictions
    saved = pd.read_pickle(BASELINE)
    assert largest_differences(ours, saved, ["home_prob", "home_margin", "sigma"]) == {
        "home_prob": 0.0, "home_margin": 0.0, "sigma": 0.0}


def test_margin2_built_by_the_production_loaders_reproduces_the_research_forecasts():
    """build_from_db on the whole database, as `nba` builds it, then 2006-07 to 2023-24 only.

    It reads the real database (data/nba.sqlite) through a read-only connection, so it can't
    change it. The research reference folder is git-ignored: without it this test skips. Re-run
    it after any dependency upgrade, because sklearn's version moves injuries v2.
    """
    cfg = load_config()
    if not cfg.database.exists():
        pytest.skip(f"no database at {cfg.database}")
    conn = sqlite3.connect(f"{cfg.database.as_uri()}?mode=ro", uri=True)
    try:
        features = build_from_db(conn, cfg.elo, None, cfg.margin2)
    finally:
        conn.close()
    ours = run_margin2(features, cfg.margin2, (2006, 2023)).predictions
    saved = pd.read_pickle(REFERENCE / "margin2_final.pkl")
    assert max(largest_differences(ours, saved, ["home_prob", "home_margin"]).values()) <= 1e-9
