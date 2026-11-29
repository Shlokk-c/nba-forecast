"""Loads config.yaml so every tunable number lives in one readable file."""

from dataclasses import dataclass, field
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
class MarginSettings:
    groups: tuple[str, ...] = ("home", "strength")   # input groups (see models/margin.py)
    train_seasons: int = 6        # fit on this many earlier seasons
    ridge: float = 50.0           # shrinkage, in "pseudo-games" per standardized input
    pace_sigma: bool = False      # scale sigma by expected pace (faster game, wider spread)
    injury_source: str = "report"  # forecasts use "report" (knowable before tip-off) or "hindsight"


@dataclass(frozen=True)
class SimSettings:
    sims: int = 10_000
    tau: float = 2.0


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
    margin: MarginSettings = field(default_factory=MarginSettings)
    main_model: str = "elo"
    simulator: SimSettings = SimSettings()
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
        margin=_margin_settings(raw.get("margin", {})),
        main_model=str(raw.get("main_model", "elo")),
        simulator=SimSettings(int(raw.get("simulator", {}).get("sims", 10_000)),
                              float(raw.get("simulator", {}).get("tau", 2.0))),
        splits=Splits(**{k: tuple(int(x) for x in v) for k, v in raw.get("splits", {}).items()}),
    )


def _margin_settings(raw: dict) -> MarginSettings:
    defaults = MarginSettings()
    return MarginSettings(
        groups=tuple(raw.get("groups", defaults.groups)),
        train_seasons=int(raw.get("train_seasons", defaults.train_seasons)),
        ridge=float(raw.get("ridge", defaults.ridge)),
        pace_sigma=bool(raw.get("pace_sigma", defaults.pace_sigma)),
        injury_source=str(raw.get("injury_source", defaults.injury_source)),
    )
