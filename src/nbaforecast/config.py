"""Loads config.yaml so every tunable number lives in one readable file."""

import typing
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import timedelta
from pathlib import Path

import yaml

# margin2's settings live next to the code that uses them. Those modules must never import
# this one (that would be an import cycle), and they import sklearn and scipy inside the
# functions that need them, so loading the config stays quick.
from nbaforecast.features.availability import REPORT_LEAD
from nbaforecast.features.availability_v2 import InjuryV2Settings
from nbaforecast.features.ensemble_components import EnsembleComponentSettings
from nbaforecast.features.player_ratings import PlayerRatingSettings
from nbaforecast.features.schedule_stakes import ScheduleSettings
from nbaforecast.models.stack import StackSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KIND_WORDS = {bool: "true or false", int: "a whole number", float: "a number", str: "text"}   # for errors
MODEL_NAMES = ("elo", "margin", "margin2")   # the models main_model (and the commands' --model) can name
MODEL_CHOICES = "elo, margin or margin2"
# The margin models' input groups: the keys of FEATURE_GROUPS in models/margin.py, which can't
# be imported here (it imports this module). A test keeps the two lists the same.
GROUP_NAMES = ("home", "strength", "four_factors", "form", "rest", "travel", "elo", "injuries", "player_strength",
               "injuries_v2", "motivation", "stakes", "altitude", "fatigue", "playoff")
# Settings config.yaml may not set, and why. They can still be changed in code, for experiments.
SET_IN_CODE_ONLY = {"margin2.stack.prior_games": "it must stay exactly 100 / 0.21 to reproduce the research "
                                                 "model (models/stack.py), so config.yaml leaves it out"}


def _check_groups(groups, where: str) -> None:
    """A ValueError naming any input group that models/margin.py doesn't have."""
    if isinstance(groups, str):
        raise ValueError(f"{where} must be a list of input groups, not {groups!r}")
    unknown = [g for g in groups if g not in GROUP_NAMES]
    if unknown:
        raise ValueError(f"{where}: unknown input group {', '.join(map(repr, unknown))}. The groups are "
                         f"{', '.join(GROUP_NAMES)}")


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

    def __post_init__(self):
        _check_groups(self.groups, "margin.groups")


@dataclass(frozen=True)
class Margin2Settings:
    """margin2 (models/margin2.py), the challenger until main_model names it: a first-level
    margin model, then the ensemble stack."""
    enabled: bool = True          # build its inputs and run it next to margin
    groups: tuple[str, ...] = ("home", "player_strength", "form", "rest", "elo", "injuries_v2", "motivation",
                               "stakes", "altitude", "fatigue", "playoff")   # first-level input groups
    train_seasons: int = 6        # the first level refits each season on this many earlier seasons
    ridge: float = 50.0           # shrinkage on the first-level weights
    player_ratings: PlayerRatingSettings = PlayerRatingSettings()
    injuries: InjuryV2Settings = InjuryV2Settings()
    schedule: ScheduleSettings = ScheduleSettings()
    components: EnsembleComponentSettings = EnsembleComponentSettings()
    stack: StackSettings = StackSettings()

    def __post_init__(self):
        """Every group must be one of models/margin.py's. Player ratings and injuries v2 read
        the same injury report, under the project's rule (features/availability.py): a report
        counts only if published at least 30 minutes before tip-off. A shorter lead would let a
        forecast use a report from after it."""
        _check_groups(self.groups, "margin2.groups")
        leads = (self.player_ratings.report_lead_minutes, self.injuries.report_lead_minutes)
        if leads[0] != leads[1]:
            raise ValueError(f"margin2.player_ratings.report_lead_minutes ({leads[0]}) and "
                             f"margin2.injuries.report_lead_minutes ({leads[1]}) must match: they read the same report")
        floor = REPORT_LEAD / timedelta(minutes=1)
        if leads[0] < floor:
            raise ValueError(f"margin2's report_lead_minutes must be at least {floor:g}, not {leads[0]}")


@dataclass(frozen=True)
class AutoSettings:
    """The automatic update (autorun.py): when its runs start and how hard they try.

    Each setting has a range, so a typo can't make the job start at 3 AM or try 50 times.
    """
    lead_minutes: int = 60             # start this long before the first open game of the day
    earliest_hour_et: int = 8          # and never before this hour, US Eastern
    tries_per_day: int = 4             # lock runs and refreshes together, per Eastern day
    download_retries: int = 2          # retries per stats.nba.com request (`nba update` keeps max_retries)
    report_max_age_minutes: int = 60   # an injury report older than this isn't current
    refresh_hour_et: int = 10          # an off-day refresh waits until this hour, US Eastern
    notify: bool = True                # macOS notifications when something needs a look
    backup: bool = True                # a backup save each game day, before the window (autorun.backup_opens_at)
    backup_hour_et: int = 12           # the backup save waits until this hour, US Eastern (earlier for an early tip)

    RANGES = {"lead_minutes": (30, 180), "earliest_hour_et": (5, 12), "tries_per_day": (1, 6),
              "download_retries": (0, 4), "report_max_age_minutes": (30, 240), "refresh_hour_et": (6, 16),
              "backup_hour_et": (8, 16)}

    def __post_init__(self):
        for name, (low, high) in self.RANGES.items():
            value = getattr(self, name)
            if not low <= value <= high:
                raise ValueError(f"auto.{name} must be between {low} and {high}, not {value}")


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
    margin2: Margin2Settings = field(default_factory=Margin2Settings)
    main_model: str = "elo"
    simulator: SimSettings = SimSettings()
    splits: Splits = Splits()
    reports_dir: Path = PROJECT_ROOT / "reports"
    auto: AutoSettings = AutoSettings()


def load_config(path: Path | None = None) -> Config:
    path = path or PROJECT_ROOT / "config.yaml"
    raw = yaml.safe_load(path.read_text())
    data, req = raw["data"], raw["requests"]
    margin2 = _overridden(Margin2Settings(), raw.get("margin2"), "margin2")
    return Config(
        database=PROJECT_ROOT / data["database"],
        raw_cache_dir=PROJECT_ROOT / data["raw_cache_dir"],
        first_season=int(data["first_season"]),
        delay_seconds=float(req["delay_seconds"]),
        timeout_seconds=float(req["timeout_seconds"]),
        max_retries=int(req["max_retries"]),
        elo=EloSettings(**{k: float(v) for k, v in raw.get("elo", {}).items()}),
        margin=_margin_settings(raw.get("margin", {})),
        margin2=margin2,
        main_model=_main_model(raw.get("main_model", "elo"), margin2),
        simulator=SimSettings(int(raw.get("simulator", {}).get("sims", 10_000)),
                              float(raw.get("simulator", {}).get("tau", 2.0))),
        splits=Splits(**{k: tuple(int(x) for x in v) for k, v in raw.get("splits", {}).items()}),
        auto=_overridden(AutoSettings(), raw.get("auto"), "auto"),
    )


def _main_model(value, margin2: Margin2Settings) -> str:
    """main_model as given, if it names one of MODEL_NAMES, and margin2 only while margin2 is
    turned on. Anything else is a ValueError: a typo like `margn` would otherwise fall back to
    another model without a word."""
    if value not in MODEL_NAMES:
        raise ValueError(f"main_model must be {MODEL_CHOICES}, not {value!r}")
    if value == "margin2" and not margin2.enabled:
        raise ValueError("main_model is margin2, but margin2 is turned off (margin2.enabled: false): "
                         "turn margin2 on, or set main_model to margin or elo")
    return value


def _margin_settings(raw: dict) -> MarginSettings:
    defaults = MarginSettings()
    groups = raw.get("groups", defaults.groups)
    _check_groups(groups, "margin.groups")   # before tuple() would split a lone name into letters
    return MarginSettings(
        groups=tuple(groups),
        train_seasons=int(raw.get("train_seasons", defaults.train_seasons)),
        ridge=float(raw.get("ridge", defaults.ridge)),
        pace_sigma=bool(raw.get("pace_sigma", defaults.pace_sigma)),
        injury_source=str(raw.get("injury_source", defaults.injury_source)),
    )


def _overridden(defaults, raw: dict | None, where: str):
    """A copy of the frozen settings `defaults` with only the keys given in `raw` replaced.

    Nested settings take a block of their own, e.g. `schedule: {stakes_sims: 4000}` inside
    `margin2`; an empty block changes nothing. An unknown key, a value of the wrong type or a
    setting in SET_IN_CODE_ONLY is an error naming the setting, so a typo can't silently keep
    a default or change a number.
    """
    if raw is None:
        return defaults
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a block of settings")
    unknown = sorted(set(raw) - {f.name for f in fields(defaults)})
    if unknown:
        raise ValueError(f"unknown {where} setting: {', '.join(unknown)}")
    kinds = typing.get_type_hints(type(defaults))
    changes = {}
    for key, value in raw.items():
        name = f"{where}.{key}"
        if name in SET_IN_CODE_ONLY:
            raise ValueError(f"{name} can't be set in config.yaml: {SET_IN_CODE_ONLY[name]}")
        default = getattr(defaults, key)
        if is_dataclass(default):
            changes[key] = _overridden(default, value, name)
        else:
            changes[key] = _typed(kinds[key], value, name)
    return replace(defaults, **changes)


def _typed(kind, value, where: str):
    """A YAML value as the setting's declared type. Lists become tuples, and a table (a list
    of lists) needs rows of one length. A whole number is fine for a float (`ridge: 50` gives
    50.0), but nothing is rounded or guessed: 6.7 for a count, true for a number or "yes" for
    a switch is an error."""
    if typing.get_origin(kind) is tuple:
        items = typing.get_args(kind)   # (float, Ellipsis) for any length, (float, float) for a pair
        any_length = Ellipsis in items
        if not isinstance(value, list) or not (any_length or len(value) == len(items)):
            raise ValueError(f"{where} must be a list" + ("" if any_length else f" of {len(items)}"))
        out = tuple(_typed(k, v, where) for k, v in zip([items[0]] * len(value) if any_length else items, value))
        if len({len(row) for row in out if isinstance(row, tuple)}) > 1:
            raise ValueError(f"{where} must have rows of one length")
        return out
    if kind is float:
        fits = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif kind is int:
        fits = isinstance(value, int) and not isinstance(value, bool)
    else:
        fits = isinstance(value, kind)
    if not fits:
        raise ValueError(f"{where} must be {KIND_WORDS.get(kind, kind.__name__)}, not {value!r}")
    return kind(value)
