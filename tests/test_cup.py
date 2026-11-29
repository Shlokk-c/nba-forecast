import pandas as pd
import pytest

from nbaforecast.sim.cup import (
    CupSetup, GroupGame, counted_result, knockout_field, simulate_cup, standings,
)
from nbaforecast.sim.season import Snapshot, conferences

EAST = [t for t in sorted(conferences()) if conferences()[t] == "East"]
WEST = [t for t in sorted(conferences()) if conferences()[t] == "West"]


def g(group, home, away, home_pts, away_pts, ot=0):
    return GroupGame(group, home, away, home_pts > away_pts, *counted_result(home_pts, away_pts, ot))


def test_overtime_games_count_zero_differential():
    diff, hp, ap = counted_result(120, 115, 1)
    assert diff == 0 and hp == ap == 105          # regulation ended level; 10 OT points removed
    assert counted_result(110, 100, 0) == (10.0, 110.0, 100.0)


def test_head_to_head_and_differential_break_ties():
    a, b, c = EAST[:3]
    games = [g("G", a, b, 101, 100), g("G", b, c, 130, 90), g("G", c, a, 100, 99)]
    # a: 1-1 (+1 -1 = 0), b: 1-1 (-1 +40 = +39), c: 1-1. Three-way tie on record, all 1-1 head to head,
    # so differential decides: b, then a (0), then c (-39).
    table = standings(games, {}, {}).set_index("team_id")
    assert [table.loc[t, "place"] for t in (b, a, c)] == [1, 2, 3]
    # A plain two-way tie: a and c are both 2-0 against b... a beat c, so a is first despite c's +40.
    games3 = [g("G", a, b, 101, 100), g("G", c, b, 140, 100), g("G", a, c, 100, 99)]
    t3 = standings(games3, {}, {}).set_index("team_id")
    assert t3.loc[a, "place"] == 1 and t3.loc[c, "place"] == 2


def test_overtime_win_adds_no_differential_in_the_tiebreak():
    a, b, c, d = EAST[:4]
    games = [g("G", a, c, 130, 120, ot=2), g("G", b, d, 101, 100), g("G", c, b, 100, 99), g("G", d, a, 100, 99)]
    table = standings(games, {}, {}).set_index("team_id")
    assert table.loc[a, "diff"] == -1                # the 10-point double-overtime win counts 0


def test_total_points_then_last_seasons_record_then_draw():
    a, b = EAST[:2]
    c, d = EAST[2:4]
    # a and b never meet: equal record and differential; a scored more points.
    games = [g("G", a, c, 120, 110), g("G", b, d, 105, 95)]
    t = standings(games, {}, {}).set_index("team_id")
    assert t.loc[a, "place"] < t.loc[b, "place"]
    same = [g("G", a, c, 110, 100), g("G", b, d, 110, 100)]
    t = standings(same, {a: 0.40, b: 0.60}, {}).set_index("team_id")
    assert t.loc[b, "place"] < t.loc[a, "place"]   # better record last season
    t = standings(same, {}, {a: 0.9, b: 0.1}).set_index("team_id")
    assert t.loc[b, "place"] < t.loc[a, "place"]   # random draw (lower number wins)


def two_groups_per_conf():
    """Three 3-team groups per conference; first-listed team wins each group."""
    games, conf_groups = [], {}
    for conf, members in (("East", EAST), ("West", WEST)):
        for k in range(3):
            x, y, z = members[3 * k: 3 * k + 3]
            name = f"{conf} Group {'ABC'[k]}"
            margin = 10 + k                      # group winners: A by least, C by most
            games += [g(name, x, y, 100 + margin, 100), g(name, x, z, 100 + margin, 100), g(name, y, z, 100 + k, 100)]
    return games


def test_knockout_field_seeds_winners_and_one_wild_card():
    table = standings(two_groups_per_conf(), {}, {})
    field = knockout_field(table)
    assert field["East"][:3] == [EAST[6], EAST[3], EAST[0]]   # winners ordered by differential
    assert field["East"][3] == EAST[7]                       # best runner-up (beat its third by 2)


def setup_from(games_list, season=2026):
    rows = [{"cup_group": x.group, "home_team_id": x.home, "away_team_id": x.away, "status": "final",
             "home_pts": x.home_points + (0 if x.home_won else 0), "away_pts": x.away_points,
             "overtime_periods": 0, "known": True, "neutral_site": 0, "rest_margin": 0.0, "game_date": "2026-11-01"}
            for x in games_list]
    df = pd.DataFrame(rows)
    df["home_pts"] = [x.home_points for x in games_list]
    return CupSetup(season, df, {}, 220.0)


def test_simulated_odds_add_up_and_a_finished_group_stage_fixes_the_field():
    games = two_groups_per_conf()
    setup = setup_from(games)
    snap = Snapshot(2026, "2026-12-01", {t: 0.0 for t in conferences()}, 1.5, 12.5,
                    pd.DataFrame(), pd.DataFrame())
    odds = simulate_cup(setup, snap, margin_sigma=13.5, sims=2000, tau=2.0).odds.set_index("team_id")
    assert odds["quarters"].sum() == pytest.approx(8) and odds["semis"].sum() == pytest.approx(4)
    assert odds["final"].sum() == pytest.approx(2) and odds["champion"].sum() == pytest.approx(1)
    field = knockout_field(standings(games, {}, {}))
    in_field = {t for seeds in field.values() for t in seeds}
    assert set(odds.index[odds["quarters"] == 1]) == in_field
