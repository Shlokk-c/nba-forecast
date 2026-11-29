import numpy as np
import pandas as pd
import pytest

from nbaforecast.sim.season import (
    Snapshot, _seed, conferences, normal_cdf, series_win_prob, simulate, take_snapshot,
)

TEAMS = sorted(conferences())


def snapshot(strengths=None, season=2026, remaining=None, played=None, home_edge=1.5):
    strengths = strengths or {t: 0.0 for t in TEAMS}
    empty = pd.DataFrame(columns=["home_team_id", "away_team_id", "home_won"])
    rem = remaining if remaining is not None else pd.DataFrame(columns=["home_team_id", "away_team_id", "margin_base"])
    return Snapshot(season, f"{season}-12-01", strengths, home_edge, 12.5, played if played is not None else empty, rem)


def records(first_east=None, first_west=None):
    """Played games that fix every seed: in each conference, earlier teams beat later ones more."""
    rows = []
    for conf, first in (("East", first_east), ("West", first_west)):
        members = [t for t in TEAMS if conferences()[t] == conf]
        if first is not None:
            members.remove(first)
            members.insert(0, first)
        for i in range(15):
            for j in range(i + 1, 15):
                rows += [{"home_team_id": members[i], "away_team_id": members[j], "home_won": True}] * (15 - i)
    return pd.DataFrame(rows)


def test_series_example_from_the_plan():
    assert series_win_prob(0.60, 0.48) == pytest.approx(0.606, abs=0.001)
    assert series_win_prob(0.5, 0.5) == pytest.approx(0.5)


def test_simulated_series_match_the_exact_math():
    # Two teams, heavily favored seed 1 in the East plays seed 8: compare with series_win_prob.
    east = [t for t in TEAMS if conferences()[t] == "East"]
    strengths = {t: -20.0 for t in TEAMS}
    strengths[east[0]], strengths[east[1]] = 3.0, 0.0
    played = records()  # east[0] and east[1] are the East's 1 and 2 seeds
    result = simulate(snapshot(strengths, season=2015, played=played), sims=20000, tau=0.0, seed=1)
    # The two good teams are the East's top seeds, so they meet in the conference finals.
    p_home, p_road = (float(normal_cdf(np.array([(3.0 + s) / 12.5]))[0]) for s in (1.5, -1.5))
    odds = result.odds.set_index("team_id")
    assert odds.loc[east[0], "finals"] == pytest.approx(series_win_prob(p_home, p_road), abs=0.03)


def test_odds_add_up():
    rng = np.random.default_rng(0)
    odds = simulate(snapshot({t: rng.normal(0, 4) for t in TEAMS}), sims=4000, tau=2.0).odds
    assert odds["title"].sum() == pytest.approx(1.0)
    assert odds["finals"].sum() == pytest.approx(2.0)
    assert odds["make_playoffs"].sum() == pytest.approx(16.0)
    assert odds.groupby("conference")["make_playoffs"].sum().tolist() == pytest.approx([8.0, 8.0])
    assert odds.groupby("conference")["playin"].sum().tolist() == pytest.approx([4.0, 4.0])


def test_a_dominant_team_almost_always_wins():
    strengths = {t: 0.0 for t in TEAMS}
    strengths[TEAMS[0]] = 30.0
    first = (TEAMS[0], None) if conferences()[TEAMS[0]] == "East" else (None, TEAMS[0])
    odds = simulate(snapshot(strengths, played=records(*first)), sims=2000, tau=1.0).odds.set_index("team_id")
    assert odds.loc[TEAMS[0], "title"] > 0.95


def test_before_2020_the_ninth_seed_never_gets_in():
    # With fixed records and no games left, seeds are certain.
    east = [t for t in TEAMS if conferences()[t] == "East"]
    played = pd.DataFrame([{"home_team_id": east[i], "away_team_id": east[j], "home_won": True}
                           for i in range(15) for j in range(i + 1, 15) for _ in range(15 - i)])
    old = simulate(snapshot(season=2015, played=played), sims=500, tau=0.0).odds.set_index("team_id")
    new = simulate(snapshot(season=2023, played=played), sims=500, tau=0.0).odds.set_index("team_id")
    ninth = east[8]
    assert old.loc[ninth, "make_playoffs"] == 0 and old.loc[ninth, "playin"] == 0
    assert 0 < new.loc[ninth, "make_playoffs"] < 1 and new.loc[ninth, "playin"] == 1


def test_ties_go_to_head_to_head_then_conference_record():
    wins = np.array([50, 50, 50, 40])
    h2h = np.zeros((4, 4), dtype=int)
    h2h[1, 0], h2h[0, 1] = 3, 1          # team 1 beat team 0 three times out of four
    h2h[2, 0] = h2h[0, 2] = h2h[2, 1] = h2h[1, 2] = 2
    conf = np.array([0.6, 0.5, 0.7, 0.4])
    order = _seed(wins, h2h, conf, [0, 1, 2, 3], tiebreak=np.zeros(4))
    # Within the three-way tie: team 1 is 5-3 vs the group, team 2 is 4-4, team 0 is 3-5.
    assert order == [1, 2, 0, 3]


def features_for_snapshot(season=2026):
    """Two teams, a few games; minimal columns take_snapshot reads."""
    rows = []
    for k, (date, status) in enumerate([("2026-11-20", "final"), ("2026-11-28", "final"), ("2026-11-30", "scheduled")]):
        rows.append({"game_id": f"g{k}", "season": season, "game_date": date, "game_type": "regular", "status": status,
                     "home_team_id": TEAMS[0], "away_team_id": TEAMS[1], "home_pts": 110 if status == "final" else None,
                     "away_pts": 100 if status == "final" else None, "neutral_site": 0, "adj_home": 2.0, "adj_away": -1.0,
                     "home_elo": 1550, "away_elo": 1480, "form_home": 0.0, "form_away": 0.0, "home_court": 1.5,
                     "b2b_home": 0, "b2b_away": 0, "rest_diff": 0})
    return pd.DataFrame(rows)


def test_live_snapshot_counts_todays_finished_games_and_fills_to_82():
    weights = {"adj_diff": 0.6, "elo_diff": 0.5, "home_court": 1.0}
    live = take_snapshot(features_for_snapshot(), weights, 12.0, 2026, "2026-11-28", 26.8, live=True)
    assert len(live.played) == 2                          # the Nov 28 game already ended
    assert (live.remaining["home_team_id"] == TEAMS[0]).sum() + (live.remaining["away_team_id"] == TEAMS[0]).sum() == 80
    backtest = take_snapshot(features_for_snapshot(), weights, 12.0, 2026, "2026-11-28", 26.8, live=False)
    assert len(backtest.played) == 1 and len(backtest.remaining) == 2  # replays Nov 28 on; no filler
    assert live.strength[TEAMS[0]] == pytest.approx(0.6 * 2.0 + 0.5 * 50 / 26.8)


def test_backtest_reads_the_champion_and_playoff_teams():
    from nbaforecast.eval.sim_backtest import outcomes
    games = pd.DataFrame([
        {"season": 2022, "status": "final", "game_type": "regular", "game_date": "2023-04-01", "game_id": "a",
         "home_team_id": 1, "away_team_id": 2, "home_pts": 100, "away_pts": 90},
        {"season": 2022, "status": "final", "game_type": "playin", "game_date": "2023-04-12", "game_id": "b",
         "home_team_id": 3, "away_team_id": 4, "home_pts": 100, "away_pts": 90},
        {"season": 2022, "status": "final", "game_type": "playoffs", "game_date": "2023-04-16", "game_id": "c",
         "home_team_id": 1, "away_team_id": 3, "home_pts": 100, "away_pts": 90},
        {"season": 2022, "status": "final", "game_type": "playoffs", "game_date": "2023-06-12", "game_id": "d",
         "home_team_id": 1, "away_team_id": 3, "home_pts": 95, "away_pts": 99},
    ])
    teams, champion, wins, first = outcomes(games, 2022)
    assert teams == {1, 3} and champion == 3 and wins == {1: 1} and first == "2023-04-12"
