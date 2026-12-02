import pandas as pd
import pytest

from nbaforecast.sim.cup import (
    CupSetup, GroupGame, counted_result, knockout_field, real_standings, simulate_cup, standings,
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


def test_real_standings_list_every_team_before_and_during_the_group_stage():
    groups = pd.DataFrame({"cup_group": ["East A"] * 3, "home_team_id": [1, 3, 1], "away_team_id": [2, 4, 3],
                           "status": ["scheduled"] * 3, "home_pts": [None] * 3, "away_pts": [None] * 3,
                           "overtime_periods": [None] * 3})
    before = real_standings(CupSetup(2027, groups, {1: 0.6}, 225.0)).set_index("team_id")
    assert sorted(before.index) == [1, 2, 3, 4] and (before[["wins", "losses"]] == 0).all().all()
    assert before.loc[1, "place"] == 1, "all 0-0: last season's record breaks the tie"
    groups.loc[0, ["status", "home_pts", "away_pts", "overtime_periods"]] = ["final", 100, 110, 0]   # 2 beat 1
    during = real_standings(CupSetup(2027, groups, {1: 0.6}, 225.0)).set_index("team_id")
    assert during.loc[2, ["wins", "place"]].tolist() == [1, 1] and during.loc[1, ["losses", "place"]].tolist() == [1, 4]


def test_partway_through_teams_yet_to_play_sit_between_winners_and_losers():
    # 1 beats 3 by 10; 2 beats 4 in overtime, which counts 0 differential; 5 hasn't played.
    games = [g("East A", 1, 3, 100, 90), g("East A", 2, 4, 110, 105, ot=1)]
    members = {t: "East A" for t in (5, 2, 4, 1, 3)}
    table = standings(games, {}, {}, members)
    assert table["team_id"].tolist() == [1, 2, 5, 4, 3], "1-0, then 0-0, then 0-1, even after an overtime loss"


def test_a_full_tie_keeps_the_order_teams_first_played_in():
    # 1 and 2 are tied on everything, and so are 3 and 4: the order falls back on the games, not on members.
    games = [g("East A", 1, 3, 100, 90), g("East A", 2, 4, 100, 90)]
    table = standings(games, {}, {}, {t: "East A" for t in (4, 3, 2, 1)})
    assert table["team_id"].tolist() == [1, 2, 3, 4]
