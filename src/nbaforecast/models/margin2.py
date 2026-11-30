"""margin2, the challenger: the margin model rebuilt with better inputs, plus a second opinion.

Level 1 is the margin model itself (models/margin.py): the same ridge regression with no
intercept, refit each season on the 6 seasons before it, but on 19 inputs in 11 groups:

    home court; player strength (the expected lineups' player ratings); form; rest; Elo;
    injuries v2 (tonight's expected missing value, and the absences already baked into a
    team's results); motivation and stakes (late-season games that can or can't change the
    standings); altitude; fatigue (recent overtimes, games in the last 8 days); playoffs.

Level 2 is the ensemble stack (models/stack.py). It blends the first-level margin with Elo,
a box-score and a plus-minus player rating, a fast-moving margin rating and home court, and
trusts the first level less early in a season. Its weights for season S are fit on how the
first level really did, forecast by forecast, in seasons S-6 to S-1.

Example: on opening night the first level makes the home team 4.0 points better. The
stack keeps a(e) = 0.81 of that (3.24 points), adds 0.6 for Elo, 0.9 for the box-score
ratings and -0.3 for the fast rating: home by 4.44, a 65.7% chance with sigma 11.

Every forecast splits into parts that add up to its margin:

    home margin = c_home + c_player_strength + ... + c_playoff + s_elo + s_pbox + s_ppm + s_fast + s_home

where each c_ is a first-level group's points times a(e), and each s_ is a stack part.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nbaforecast.config import Margin2Settings, MarginSettings
from nbaforecast.features.build import MARGIN2_COLUMNS
from nbaforecast.models.elo import check_no_peeking
from nbaforecast.models.margin import FIRST_TRAIN_SEASON, GROUP_LABELS, MarginRun, SeasonFit, run_margin
from nbaforecast.models.stack import CONTRIBUTIONS, StackFit, run_stack

# Reasons that join parts: both kinds of stakes read as "stakes", and each stack part joins
# the first-level group it is a second opinion on. Every other group keeps its own label.
JOINED_GROUPS = {"motivation": "stakes"}
STACK_REASONS = {"s_home": "home", "s_pbox": "players", "s_ppm": "players", "s_fast": "form", "s_elo": "elo"}


GAP_COLUMNS = ["game_id", "game_date", "missing"]   # Margin2Run.dropped: a game left out and its empty parts


@dataclass
class Margin2Run:
    predictions: pd.DataFrame
    first_level_fits: list[SeasonFit] = field(default_factory=list)   # also the seasons that trained the stack
    stack_fits: list[StackFit] = field(default_factory=list)
    dropped: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=GAP_COLUMNS))   # drop_gaps only


def run_margin2(features: pd.DataFrame, settings: Margin2Settings,
                seasons: tuple[int, int] | None = None, *, drop_gaps: bool = False) -> Margin2Run:
    """Forecast every game of seasons (first, last), by default 2006 to the latest season.

    `features` comes from features.build.build_features(..., margin2=settings). The
    predictions keep the first level's columns, with first_margin its margin, and take
    home_margin, home_prob and sigma from the stack. c_<group> are scaled by the stack's
    a_e, so the c_ and s_ parts add up to home_margin. injury_points converts the missing
    lists' numbers (value x P(sit)) into points. A table built without margin2's inputs is a
    ValueError that says how to build one.

    A game with no value for one of its parts is a ValueError naming the parts. With
    drop_gaps=True such games are left out instead and listed in the result's `dropped`
    (game_id, game_date, the empty parts): the live forecasts use it, so one gap in a game
    months away doesn't cost tonight's games theirs. Every other game's forecast is the same
    either way (each game's forecast comes from fits on earlier seasons).
    """
    missing = [c for c in MARGIN2_COLUMNS if c not in features]
    if missing:
        shown = ", ".join(missing[:3]) + (", ..." if len(missing) > 3 else "")
        raise ValueError(f"the feature table has no margin2 inputs ({shown}): build it with build_features(..., "
                         "team_seasons=..., margin2=settings) or build_from_db(conn, elo, None, settings), with "
                         "margin2 enabled and player box scores")
    first = seasons[0] if seasons else FIRST_TRAIN_SEASON + 1
    last = seasons[1] if seasons else int(features["season"].max())
    level1 = MarginSettings(groups=settings.groups, train_seasons=settings.train_seasons, ridge=settings.ridge,
                            pace_sigma=False)
    # The stack for season S learns from the first level's forecasts of S-6..S-1, so make those too.
    first_level = run_margin(features, level1, (first - settings.stack.train_seasons, last))
    if first_level.predictions.empty:
        return Margin2Run(pd.DataFrame())
    # The feature table carries the stack's components (gp_*, pbox_*, ppm_*, f_margin) too.
    stack = run_stack(first_level.predictions, features, features, settings.stack, (first, last))
    predictions, dropped = _combined(first_level, stack.predictions, features, settings.groups, (first, last),
                                     drop_gaps)
    check_no_peeking(predictions)
    return Margin2Run(predictions, first_level.fits, stack.fits, dropped)


def _combined(first_level: MarginRun, stacked: pd.DataFrame, features: pd.DataFrame, groups: tuple[str, ...],
              seasons: tuple[int, int], drop_gaps: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The first level's forecasts of `seasons` with the stack's margin, chance and parts, and
    the games left out for a missing part (drop_gaps; otherwise such a game is a ValueError)."""
    level1 = first_level.predictions
    out = level1[level1["season"].between(*seasons)].drop(columns=["home_prob", "sigma", "margin_sigma"])
    out = out.rename(columns={"home_margin": "first_margin"})
    out = out.merge(stacked.drop(columns=["season", "game_date"]), on="game_id", how="left", validate="one_to_one")
    out["proj_home"] = out["league_total"] / 2 + out["home_margin"] / 2
    out["proj_away"] = out["league_total"] / 2 - out["home_margin"] / 2
    for group in groups:
        out[f"c_{group}"] = out["a_e"] * out[f"c_{group}"]
    inj2_weight = {fit.season: fit.weights.get("inj2_m", 0.0) for fit in first_level.fits}
    out["injury_points"] = out["a_e"] * out["season"].map(inj2_weight)   # points per unit of listed cost
    lists = features.set_index("game_id")[["inj2_missing_home", "inj2_missing_away"]]
    out["missing_home"] = out["game_id"].map(lists["inj2_missing_home"])   # injuries v2's lists, not v1's
    out["missing_away"] = out["game_id"].map(lists["inj2_missing_away"])
    parts = [f"c_{group}" for group in groups] + list(CONTRIBUTIONS.values())
    empty = out[[*parts, "home_margin"]].isna()
    gaps = {c: int(n) for c, n in empty.sum().items() if n}
    dropped = pd.DataFrame(columns=GAP_COLUMNS)
    if gaps and not drop_gaps:   # e.g. no f_margin for a game: name the gap instead of failing the sum below
        raise ValueError(f"margin2 has no value for some games (games per column: {gaps}): one of its inputs "
                         "is missing there")
    if gaps:
        bad = empty.any(axis=1)
        dropped = pd.DataFrame({"game_id": out.loc[bad, "game_id"], "game_date": out.loc[bad, "game_date"],
                                "missing": [", ".join(c for c in empty.columns if row[c])
                                            for _, row in empty[bad].iterrows()]}).reset_index(drop=True)
        out = out[~bad].reset_index(drop=True)
    if not np.allclose(out[parts].sum(axis=1), out["home_margin"], rtol=0.0, atol=1e-9):
        raise AssertionError("margin2's parts do not add up to its forecast margin")
    return out, dropped


def reasons(row, groups: tuple[str, ...] = Margin2Settings.groups) -> list[tuple[str, float]]:
    """The biggest parts of the forecast margin, from the favorite's side, in points.

    Example: "+3.9 players, +2.4 home, -1.1 injuries" for a home favorite missing a starter.
    `groups` are the first-level groups of the forecast (settings.groups); only their c_
    parts count, so a row that also carries margin's c_ columns reads the same. Every part
    is counted once, so all the reasons together (before the ones under 0.05 points are
    dropped) add up to the margin.
    """
    totals: dict[str, float] = {}
    for group in groups:
        label = JOINED_GROUPS.get(group, GROUP_LABELS[group])
        totals[label] = totals.get(label, 0.0) + getattr(row, f"c_{group}")
    for column, label in STACK_REASONS.items():
        totals[label] = totals.get(label, 0.0) + getattr(row, column)
    sign = 1 if row.home_margin >= 0 else -1
    parts = [("road" if label == "home" and sign < 0 else label, sign * v) for label, v in totals.items()]
    parts = [(label, v) for label, v in parts if abs(v) >= 0.05]
    return sorted(parts, key=lambda p: -abs(p[1]))
