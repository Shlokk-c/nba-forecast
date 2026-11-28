"""Loads config.yaml so every tunable number lives in one readable file."""

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    database: Path
    raw_cache_dir: Path
    first_season: int
    delay_seconds: float
    timeout_seconds: float
    max_retries: int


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
    )
