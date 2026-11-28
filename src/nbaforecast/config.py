"""Loads config.yaml so every tunable number lives in one readable file."""

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class EloSettings:
    initial: float = 1500
    k: float = 20
    home_court: float = 70
    season_regression: float = 0.25
    points_per_elo: float = 28
    home_court_learning: float = 0.0


@dataclass(frozen=True)
class Splits:
    tune: tuple[int, int] = (2005, 2018)
    validate: tuple[int, int] = (2019, 2023)
    test: tuple[int, int] = (2024, 2026)


@dataclass(frozen=True)
class Config:
    database: Path
    raw_cache_dir: Path
    first_season: int
    delay_seconds: float
    timeout_seconds: float
    max_retries: int
    elo: EloSettings = EloSettings()
    splits: Splits = Splits()
    reports_dir: Path = PROJECT_ROOT / "reports"


def load_config(path: Path | None = None) -> Config:
    path = path or PROJECT_ROOT / "config.yaml"
    raw = yaml.safe_load(path.read_text())
    data, req = raw["data"], raw["requests"]
    return Config(
        database=PROJECT_ROOT / data["database"],
        raw_cache_dir=PROJECT_ROOT / data["raw_cache_dir"],
        first_season=int(data["first_season"]),
        delay_seconds=float(req["delay_seconds"]),
        timeout_seconds=float(req["timeout_seconds"]),
        max_retries=int(req["max_retries"]),
        elo=EloSettings(**{k: float(v) for k, v in raw.get("elo", {}).items()}),
        splits=Splits(**{k: tuple(int(x) for x in v) for k, v in raw.get("splits", {}).items()}),
    )
