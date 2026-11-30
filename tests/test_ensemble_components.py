import random

import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_games

from nbaforecast.features.ensemble_components import EnsembleComponentSettings, ensemble_components

NUMERIC = ["gp_home", "gp_away", "pbox_home", "pbox_away", "ppm_home", "ppm_away", "f_margin"]
STATS = ["pts", "fgm", "ftm", "fga", "fta", "fg3m", "dreb", "oreb", "ast", "stl", "blk", "pf", "tov"]
STAR = dict(pts=30, fgm=12, fga=20, fta=6, ftm=6, oreb=2, dreb=8, stl=1, ast=5, blk=1, pf=2, tov=3)   # Game Score 26
BENCH = dict(pts=10, fgm=5, fga=10)                                                                  # Game Score 5


def line(game_id, team, player, minutes, plus_minus=0.0, **stats):
    """One player_box row; box-score stats not given are 0."""
    return {"game_id": game_id, "player_id": player, "team_id": team, "minutes": minutes,
            "plus_minus": plus_minus, **{c: stats.get(c, 0) for c in STATS}}


def game(game_id, day, home, away, margin=None, season=2023, neutral=0):
    """A games-table row; no margin means not played yet."""
    played = margin is not None
    return {"game_id": game_id, "season": season, "game_date": day, "status": "final" if played else "scheduled",
            "home_team_id": home, "away_team_id": away, "home_pts": 100 + max(margin, 0) if played else None,
            "away_pts": 100 + max(-margin, 0) if played else None, "neutral_site": neutral}


def rotations(games, seed=0):
    """Seven players per team share 240 minutes (one sits about one game in six), with
    random box-score lines; plus-minus follows the final score."""
    rng = random.Random(seed)
    rows = []
    for g in games[games["status"] == "final"].itertuples(index=False):
        for team, margin in ((g.home_team_id, g.home_pts - g.away_pts), (g.away_team_id, g.away_pts - g.home_pts)):
            lineup = [team * 10 + i for i in range(7)]
            if rng.random() < 1 / 6:
                lineup.pop(rng.randrange(7))
            for p in lineup:
                minutes = 240 / len(lineup)
                fgm = rng.randint(1, 10)
                rows.append(line(g.game_id, team, p, minutes, margin * minutes / 48 + rng.gauss(0, 3),
                                 pts=2 * fgm + rng.randint(0, 6), fgm=fgm, fga=fgm + rng.randint(1, 8),
                                 dreb=rng.randint(0, 8), ast=rng.randint(0, 7), tov=rng.randint(0, 4)))
    return pd.DataFrame(rows)


def test_one_row_per_game_built_from_earlier_dates_only():
    games = synthetic_games(days=20, scheduled_days=3)
    comps = ensemble_components(games, rotations(games)).merge(games, on="game_id")
    assert len(comps) == len(games)
    used = comps["comp_through"].dropna()
    assert len(used) == (comps["game_date"] > comps["game_date"].min()).sum()
    assert (used < comps.loc[used.index, "game_date"]).all()
    upcoming = comps[comps["status"] == "scheduled"]
    assert len(upcoming) == 3 * 3 and upcoming[NUMERIC].notna().all().all()
    assert (upcoming["comp_through"] == games.loc[games["status"] == "final", "game_date"].max()).all()


@pytest.mark.parametrize("cutoff", ["2022-11-10", "2023-11-01"])
def test_deleting_results_from_a_cutoff_changes_no_earlier_component(cutoff):
    games = synthetic_games()
    box = rotations(games)
    cut = games["game_date"] >= cutoff
    truncated = games.assign(status=games["status"].where(~cut, "scheduled"),
                             home_pts=games["home_pts"].where(~cut), away_pts=games["away_pts"].where(~cut))
    kept = box[~box["game_id"].isin(set(games.loc[cut, "game_id"]))]
    before = ensemble_components(games, box).merge(games[["game_id", "season", "game_date"]], on="game_id")
    after = ensemble_components(truncated, kept).set_index("game_id").loc[before["game_id"]]
    old, new = before[NUMERIC].to_numpy(float), after[NUMERIC].to_numpy(float)
    up_to_cutoff = (before["game_date"] <= cutoff).to_numpy()
    np.testing.assert_allclose(new[up_to_cutoff], old[up_to_cutoff], rtol=0, atol=1e-9)   # NaN (no players yet) = NaN
    assert list(after["comp_through"][up_to_cutoff].fillna("")) == list(before["comp_through"][up_to_cutoff].fillna(""))
    # Positive control: later games of the same season lose the results they were built on.
    season = before.loc[~up_to_cutoff, "season"].min()
    later = ~up_to_cutoff & (before["season"] == season).to_numpy()
    assert (np.abs(new[later] - old[later]) > 1e-9).any(axis=1).mean() > 0.8


def test_box_score_and_plus_minus_ratings_follow_the_formulas():
    s = EnsembleComponentSettings()
    games = pd.DataFrame([game("g1", "2023-11-01", 1, 2, margin=10), game("g2", "2023-11-02", 1, 2)])
    box = pd.DataFrame([line("g1", 1, 11, 48.0, 10.0, **STAR), line("g1", 2, 21, 48.0, float("nan"), **BENCH)])
    row = ensemble_components(games, box, s).set_index("game_id").loc["g2"]
    prior = s.box_prior_minutes * s.box_prior_fraction * (26.0 + 5.0) / 96.0   # 200 x 0.8 x league rate
    # Alone in his rotation, a player gets all 240 minutes: Pbox = 48 x his Game Score per minute.
    assert row.pbox_home == pytest.approx(48 * (26.0 + prior) / (48 + 200))
    assert row.pbox_away == pytest.approx(48 * (5.0 + prior) / (48 + 200))
    assert row.ppm_home == pytest.approx(240 * (10.0 - 400 * 0.03) / (48 + 400) / 5)
    assert row.ppm_away == pytest.approx(240 * -0.03 / 5)   # no plus-minus on record: the prior alone


def test_each_new_season_halves_every_players_totals():
    s = EnsembleComponentSettings()
    games = pd.DataFrame([game("g1", "2023-04-09", 1, 2, margin=10, season=2022),
                          game("g2", "2023-10-24", 1, 2, season=2023)])   # next season's opener
    box = pd.DataFrame([line("g1", 1, 11, 48.0, 10.0, **STAR), line("g1", 2, 21, 48.0, float("nan"), **BENCH)])
    row = ensemble_components(games, box, s).set_index("game_id").loc["g2"]
    # The league's totals halve too, which leaves the prior rate where it was.
    prior = s.box_prior_minutes * s.box_prior_fraction * (26.0 + 5.0) / 96.0
    # Last season's 48 minutes now count as 24, his Game Score of 26 as 13 and his +10 as +5.
    assert row.pbox_home == pytest.approx(48 * (13.0 + prior) / (24 + 200))
    assert row.ppm_home == pytest.approx(240 * (5.0 - 400 * 0.03) / (24 + 400) / 5)


def test_a_sitting_players_expected_minutes_shrink_35_percent_a_game_until_he_drops_out():
    # Team 1: a starter plays 34 minutes (+20) in the first game, then sits; a regular plays every
    # game for 48 minutes with no plus-minus on record. Ppm shows the starter's expected minutes,
    # since plus-minus rates don't move with the league: his is (20 - 12) / (34 + 400) a minute
    # and the regular's is the prior, -0.03.
    games, rows = [], []
    for d in range(12):
        games.append(game(f"g{d}", f"2023-11-{d + 1:02d}", 1, 2, margin=2 if d < 11 else None))
        rows += [line(f"g{d}", 1, 12, 48.0, float("nan")), line(f"g{d}", 2, 21, 48.0, float("nan"))]
        if d == 0:
            rows.append(line("g0", 1, 11, 34.0, 20.0))
    comps = ensemble_components(pd.DataFrame(games), pd.DataFrame(rows)).set_index("game_id")

    def ppm(starter):
        """Team 1's Ppm when the starter is expected to play `starter` minutes beside the regular's 48."""
        share = 240 / (starter + 48)   # expected minutes are rescaled to add up to 240
        return (starter * share * (20 - 12) / (34 + 400) + 48 * share * -0.03) / 5

    # Game k is forecast after k - 1 straight games out: 34 minutes, then 65% of the figure before.
    expected = {"g1": 34.0, "g2": 22.1, "g3": 14.365, "g10": 34 * 0.65 ** 9}   # 0.70 after 9 games out
    for game_id, starter in expected.items():
        assert comps.loc[game_id, "ppm_home"] == pytest.approx(ppm(starter))
    # 10 games out would leave him 0.46, under half a minute: he has dropped out of the rotation.
    assert comps.loc["g11", "ppm_home"] == pytest.approx(ppm(0.0))


def test_fast_rating_learns_7_percent_of_each_miss_and_keeps_half_between_seasons():
    games = pd.DataFrame([game("a", "2022-11-01", 1, 2, margin=10, season=2022),
                          game("b", "2022-11-02", 1, 2, margin=-4, season=2022),
                          game("c", "2022-11-03", 2, 1, margin=6, season=2022, neutral=1),
                          game("d", "2023-11-01", 1, 2, season=2023)])
    comps = ensemble_components(games, pd.DataFrame(columns=list(line("x", 0, 0, 0.0)))).set_index("game_id")
    rating, home_court = {1: 0.0, 2: 0.0}, 3.0
    for gid, home, away, margin, neutral in (("a", 1, 2, 10, 0), ("b", 1, 2, -4, 0), ("c", 2, 1, 6, 1)):
        forecast = rating[home] - rating[away] + (0.0 if neutral else home_court)
        assert comps.loc[gid, "f_margin"] == pytest.approx(forecast)
        rating[home] += 0.07 * (margin - forecast)
        rating[away] -= 0.07 * (margin - forecast)
        home_court += 0.0 if neutral else 0.002 * (margin - forecast)
    assert comps.loc["d", "f_margin"] == pytest.approx(0.5 * (rating[1] - rating[2]) + home_court)
    assert list(comps["gp_home"]) == [0, 1, 2, 0] and list(comps["gp_away"]) == [0, 1, 2, 0]


def two_rivalries(star_team):
    """Team 10 hosts 20 and team 30 hosts 40 every day, every game home by 2. Five players
    per team play identical lines; star_team[d] is the team the star joins on day d."""
    games, rows = [], []
    for d, star_with in enumerate(star_team):
        for home, away in ((10, 20), (30, 40)):
            gid = f"{home}-{d}"
            games.append(game(gid, f"2023-11-{d + 1:02d}", home, away, margin=2))
            for team in (home, away):
                rows += [line(gid, team, team + i, 48.0, 0.0, pts=10, fgm=4, fga=9) for i in range(1, 6)]
                if team == star_with:
                    rows.append(line(gid, team, 1, 36.0, 12.0, pts=35, fgm=13, fga=20, ast=8))
    games.append(game("10-next", f"2023-11-{len(star_team) + 1:02d}", 10, 20))
    games.append(game("30-next", f"2023-11-{len(star_team) + 1:02d}", 30, 40))
    return ensemble_components(pd.DataFrame(games), pd.DataFrame(rows)).set_index("game_id")


def test_a_traded_player_counts_for_his_new_team_from_his_first_game_there():
    stays = two_rivalries([10, 10, 10, 10])
    traded = two_rivalries([10, 10, 10, 30])   # his first game for team 30 is on day 3
    # Day 3 was forecast before he played for team 30: nothing has moved yet.
    pd.testing.assert_frame_equal(traded.loc[["10-3", "30-3"]], stays.loc[["10-3", "30-3"]])
    # After it, he is team 30's at once, and team 10's no longer.
    for rating in ("pbox_home", "ppm_home"):
        assert traded.loc["30-next", rating] > stays.loc["30-next", rating]
        assert traded.loc["10-next", rating] < stays.loc["10-next", rating]
    # Gone entirely: team 10 is left with its five regulars, rated exactly like team 20's five.
    for home, away in (("pbox_home", "pbox_away"), ("ppm_home", "ppm_away")):
        assert traded.loc["10-next", home] == pytest.approx(traded.loc["10-next", away])
