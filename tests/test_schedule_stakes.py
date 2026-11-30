import random
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from nbaforecast.features.schedule_stakes import SCHEDULE_COLUMNS, ScheduleSettings, schedule_stakes_features

DEN, UTA, BOS, MIA = 1610612743, 1610612762, 1610612738, 1610612748
STAKES = ["mc_rest", "mc_elim", "mc_dstakes"]
EAST, WEST = list(range(100, 110)), list(range(110, 120))
EAST_ABBRS = ["ATL", "BOS", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK"]
WEST_ABBRS = ["DAL", "DEN", "GSW", "HOU", "LAC", "LAL", "MEM", "MIN", "PHX", "POR"]
BEST, WORST = EAST[0], EAST[-1]   # one wins every game, the other loses every game
NO_ARENAS = pd.DataFrame(columns=["team_id", "first_season", "last_season", "city"])
TEAM_SEASONS = pd.DataFrame({"season": 2023, "team_id": [DEN, UTA, BOS, MIA],
                             "team_abbr": ["DEN", "UTA", "BOS", "MIA"]})


def game(game_id, day, home, away, margin=None, season=2023, game_type="regular", city=None, neutral=0, ot=0):
    """A games-table row; no margin means not played yet."""
    played = margin is not None
    return {"game_id": game_id, "season": season, "game_date": day, "game_type": game_type,
            "status": "final" if played else "scheduled", "home_team_id": home, "away_team_id": away,
            "home_pts": 100 + max(margin, 0) if played else None,
            "away_pts": 100 + max(-margin, 0) if played else None,
            "neutral_site": neutral, "arena_city": city, "overtime_periods": ot if played else None}


def league(season=2018, days=60, start=None, seed=0):
    """A regular season of 20 teams, 10 per conference, where every team plays every day.
    BEST wins every game and WORST loses every game; the rest are even. BEST plays WORST on
    each of the last 5 days. Returns (games, team_seasons)."""
    rng = random.Random(seed)
    start = start or date(season, 11, 1)
    rows = []
    for d in range(days):
        final_days = d >= days - 5
        others = [t for t in EAST + WEST if not (final_days and t in (BEST, WORST))]
        rng.shuffle(others)
        pairs = list(zip(others[::2], others[1::2]))
        if final_days:
            pairs.append((BEST, WORST) if d % 2 else (WORST, BEST))
        for k, (home, away) in enumerate(pairs):
            margin = rng.choice([-1, 1]) * rng.randint(1, 15)
            if {home, away} & {BEST, WORST}:
                margin = 10 if home == BEST or away == WORST else -10
            rows.append(game(f"{season}-{d:03d}-{k}", (start + timedelta(days=d)).isoformat(), home, away, margin,
                             season=season))
    team_seasons = pd.DataFrame({"season": season, "team_id": EAST + WEST, "team_abbr": EAST_ABBRS + WEST_ABBRS})
    return pd.DataFrame(rows), team_seasons


def run(games, team_seasons, settings=ScheduleSettings(), arenas=NO_ARENAS, adj_diff=0.0):
    features = games[["game_id"]].assign(adj_diff=adj_diff)
    return schedule_stakes_features(games, arenas, team_seasons, features, settings).merge(games, on="game_id")


def days_left(out):
    last = date.fromisoformat(out["game_date"].max())
    return np.array([(last - date.fromisoformat(d)).days for d in out["game_date"]])


def has_stakes(out):
    return (out[STAKES] != 0).any(axis=1).to_numpy()


def settled_games(out):
    """BEST against WORST, on the season's last 5 days."""
    pair = out["home_team_id"].isin([BEST, WORST]) & out["away_team_id"].isin([BEST, WORST])
    return out[pair & (days_left(out) < 5)]


def test_altitude_overtime_and_games_in_8_days_by_hand():
    arenas = pd.DataFrame({"team_id": [DEN, UTA, BOS, MIA], "first_season": 2000, "last_season": 9999,
                           "city": ["Denver", "Salt Lake City", "Boston", "Miami"]})
    games = pd.DataFrame([
        game("g1", "2023-11-01", DEN, BOS, 5, city="Denver", ot=1),
        game("g2", "2023-11-02", UTA, DEN, -3, city="Salt Lake City", ot=2),
        game("g3", "2023-11-04", MIA, DEN, 7, city="Miami"),
        game("g4", "2023-11-05", UTA, MIA, 2, city="Abu Dhabi", neutral=1),   # a venue the arenas table doesn't know
        game("g5", "2023-11-06", BOS, DEN, -4, city="Boston", ot=1),
        game("g6", "2023-11-08", UTA, BOS, city="Salt Lake City"),   # not played yet
        game("g7", "2023-11-10", DEN, MIA),                          # no arena city: Denver's home city
        game("g8", "2024-01-15", UTA, DEN, 3, city="Abu Dhabi", neutral=1),
        game("g9", "2024-04-10", BOS, MIA, city="Boston"),           # the season's last day, far from November
    ])
    out = run(games, TEAM_SEASONS, arenas=arenas).set_index("game_id")
    expected = {   # alt_home, alt_road, fat_ot4, fat_g8, sched_through
        "g1": (1, 0, 0, 0, None),
        "g2": (1, 1, 1, 1, "2023-11-01"),   # Denver visits Utah the night after an overtime game
        "g3": (0, 1, 3, 2, "2023-11-02"),   # Denver's 1 + 2 overtime periods; 2 games in 8 days to Miami's 0
        "g4": (0, 0, -2, 0, "2023-11-04"),  # Utah's home city stands in for the venue, but the site is neutral
        "g5": (0, 1, 2, 2, "2023-11-04"),   # Boston's overtime 5 days back is outside the 4-day window
        "g6": (1, 0, 1, 0, "2023-11-06"),
        "g7": (1, 0, -1, -1, "2023-11-06"),  # Denver's Nov 1 game is 9 days back: outside the 8-day window
        "g8": (0, 0, 0, 0, None),           # Denver visiting at a neutral site: no road altitude term
    }
    for game_id, (alt_home, alt_road, ot4, g8, through) in expected.items():
        row = out.loc[game_id]
        found = (row["alt_home"], row["alt_road"], row["fat_ot4"], row["fat_g8"])
        assert found == (alt_home, alt_road, ot4, g8), game_id
        assert (row["sched_through"] if isinstance(row["sched_through"], str) else None) == through, game_id
    assert (out.loc[list(expected), STAKES] == 0).all().all()


def test_playoff_terms_only_on_playoff_games():
    games = pd.DataFrame([
        game("regular", "2024-04-10", BOS, MIA, 3),
        game("playin", "2024-04-16", BOS, MIA, 3, game_type="playin"),
        game("playoffs", "2024-04-21", BOS, MIA, 3, game_type="playoffs"),
        game("neutral", "2024-04-23", MIA, BOS, 3, game_type="playoffs", neutral=1),
        game("cup", "2023-12-09", MIA, BOS, 3, game_type="cup_final", neutral=1),
    ])
    adj_diff = games["game_id"].map({"regular": 4.0, "playin": -2.0, "playoffs": 5.5, "neutral": -1.5, "cup": 2.0})
    out = run(games, TEAM_SEASONS, adj_diff=adj_diff.to_numpy()).set_index("game_id")
    assert out["po_home"].to_dict() == {"regular": 0, "playin": 0, "playoffs": 1, "neutral": 0, "cup": 0}
    assert out["po_adj"].to_dict() == {"regular": 0, "playin": 0, "playoffs": 5.5, "neutral": -1.5, "cup": 0}


def test_overtime_counts_from_exactly_4_days_back():
    games = pd.DataFrame([
        game("bos-ot", "2023-11-01", BOS, DEN, 6, ot=2),   # Boston's double overtime, 5 days before tonight
        game("mia-ot", "2023-11-02", MIA, UTA, 6, ot=1),   # Miami's overtime, 4 days before
        game("tonight", "2023-11-06", BOS, MIA),
    ])
    out = run(games, TEAM_SEASONS).set_index("game_id")
    assert out.loc["tonight", "fat_ot4"] == 1.0   # away minus home: Miami's 1 counts, Boston's 2 don't


def test_a_postponed_game_is_not_counted_as_played():
    # Boston's Nov 3 game was postponed: it is still unplayed though a later game has a result.
    # Unplayed games after the latest result are the schedule ahead, and do count.
    games = pd.DataFrame([
        game("played", "2023-11-01", BOS, MIA, 5),
        game("postponed", "2023-11-03", BOS, DEN),
        game("later", "2023-11-05", MIA, UTA, 4),   # the latest result
        game("ahead", "2023-11-07", DEN, MIA),
        game("tonight", "2023-11-08", BOS, MIA),
    ])
    fat_g8 = run(games, TEAM_SEASONS).set_index("game_id")["fat_g8"]
    assert fat_g8["ahead"] == 2 - 0     # Miami played Nov 1 and Nov 5; Denver's postponed game doesn't count
    assert fat_g8["tonight"] == 3 - 1   # Miami adds the game ahead on Nov 7; Boston played only on Nov 1


def test_games_on_the_same_date_never_count_each_other():
    # A data error lists a team twice on one date: neither game may use the other's result.
    games = pd.DataFrame([game("a", "2023-11-01", BOS, MIA, 5, ot=2), game("b", "2023-11-01", MIA, BOS, 4)])
    out = run(games, TEAM_SEASONS)
    assert (out[["fat_ot4", "fat_g8"]] == 0).all().all() and out["sched_through"].isna().all()


def test_no_stakes_before_the_last_30_days():
    out = run(*league(days=60))
    left = days_left(out)
    assert not has_stakes(out)[left > 30].any()
    assert has_stakes(out)[left <= 30].mean() > 0.5
    assert has_stakes(out)[left == 30].any()   # the window opens exactly 30 days before the last day


def test_a_team_whose_place_is_settled_has_nothing_at_stake():
    out = settled_games(run(*league(days=60)))
    # With 5 games left, BEST has first place locked up and WORST can't reach 8th: tonight
    # changes neither final place, so both have exactly 0 at stake.
    assert len(out) == 5 and (out["mc_dstakes"] == 0).all()
    best_away = (out["away_team_id"] == BEST).to_numpy()
    assert (out["mc_rest"] == np.where(best_away, 1.0, -1.0)).all()   # BEST is likely to rest
    assert (out["mc_elim"] == np.where(best_away, -1.0, 1.0)).all()   # WORST is out


def last_night():
    """The module docstring's example, in a 9-team East where the top 8 make the playoffs
    (2018-19 rules). Every record is built against one West team. Before the last night, 2019-04-10:

        leader 9-1, 2 seed 7-2, five teams 13-7, home team 5-4, 9th place 6-5 (season over)

    That night the 2 seed visits the home team. The 2 seed stays second either way (0.800 or
    0.700); the home team is 8th with a win (0.600) and 9th, out, with a loss (0.500, behind 0.545)."""
    leader, second, home, ninth = EAST[0], EAST[1], EAST[7], EAST[8]
    records = {leader: (9, 1), second: (7, 2), home: (5, 4), ninth: (6, 5)} | {t: (13, 7) for t in EAST[2:7]}
    rows = [game(f"{team}-{d}", (date(2019, 3, 1) + timedelta(days=d)).isoformat(), team, WEST[0],
                 5 if d < wins else -5, season=2018)
            for team, (wins, losses) in records.items() for d in range(wins + losses)]
    rows.append(game("last night", "2019-04-10", home, second, season=2018))
    team_seasons = pd.DataFrame({"season": 2018, "team_id": EAST[:9] + WEST[:1],
                                 "team_abbr": EAST_ABBRS[:9] + WEST_ABBRS[:1]})
    return pd.DataFrame(rows), team_seasons


def test_a_home_team_playing_for_its_place_has_more_at_stake_than_a_locked_visitor():
    row = run(*last_night()).set_index("game_id").loc["last night"]
    assert row["mc_dstakes"] == 1.0   # home stakes 1 (tonight decides its place) minus the visitors' 0
    assert row["mc_rest"] == 1.0      # the visitors are in and locked, so likely to rest: away minus home


@pytest.mark.parametrize("cutoff_day", [10, 45])
def test_scrambling_results_after_a_cutoff_changes_nothing_before_it(cutoff_day):
    games, team_seasons = league(days=60)
    cutoff = sorted(games["game_date"].unique())[cutoff_day]
    later = (games["game_date"] >= cutoff).to_numpy()
    rng = np.random.default_rng(7)
    points = games.loc[later, ["home_pts", "away_pts"]].to_numpy()[rng.permutation(later.sum())]
    flip = rng.random(later.sum()) < 0.5
    points[flip] = points[flip][:, ::-1]
    scrambled = games.copy()
    scrambled.loc[later, ["home_pts", "away_pts"]] = points
    scrambled.loc[later, "overtime_periods"] = rng.integers(0, 3, later.sum())
    before, after = run(games, team_seasons), run(scrambled, team_seasons)
    up_to_cutoff = (before["game_date"] <= cutoff).to_numpy()
    pd.testing.assert_frame_equal(after.loc[up_to_cutoff, SCHEDULE_COLUMNS], before.loc[up_to_cutoff, SCHEDULE_COLUMNS])
    # Positive control: later games with stakes lose the standings they were built on.
    exposed = ~up_to_cutoff & has_stakes(before)
    assert (after.loc[exposed, "mc_dstakes"] != before.loc[exposed, "mc_dstakes"]).mean() > 0.5


def test_stakes_are_deterministic_for_a_fixed_seed():
    games, team_seasons = league(days=40)
    first = run(games, team_seasons)
    pd.testing.assert_frame_equal(run(games, team_seasons), first)
    other_seed = run(games, team_seasons, ScheduleSettings(stakes_seed=1))
    assert (other_seed["mc_dstakes"] != first["mc_dstakes"]).any()
    pd.testing.assert_frame_equal(other_seed.drop(columns=STAKES), first.drop(columns=STAKES))


def test_a_later_season_never_changes_an_earlier_one():
    (first, first_teams), (second, second_teams) = league(2017, days=40, seed=1), league(2018, days=40, seed=2)
    alone = run(first, first_teams)
    both = run(pd.concat([first, second]), pd.concat([first_teams, second_teams]))
    pd.testing.assert_frame_equal(both[both["season"] == 2017].reset_index(drop=True), alone)


@pytest.mark.parametrize("season", [2011, 2020])
def test_shortened_seasons_are_played_out_on_their_own_schedule(season):
    # 2011-12 had 66 games and 2020-21 72; here every team plays 40. The window and the
    # games still to play come from the schedule itself.
    out = run(*league(season, days=40))
    left = days_left(out)
    assert not has_stakes(out)[left > 30].any() and has_stakes(out)[left <= 30].any()
    settled = settled_games(out)
    assert (settled["mc_dstakes"] == 0).all()   # first place locked with 5 of 40 games left
    if season == 2011:   # the top 8 make the playoffs: WORST is out
        assert (settled["mc_elim"] != 0).all() and (settled["mc_rest"] != 0).all()
    else:   # from 2020-21 the top 10 reach the play-in: all 10 East teams are in, BEST and WORST locked
        assert (out["mc_elim"] == 0).all() and (settled["mc_rest"] == 0).all()


def test_no_stakes_in_2019_20_before_the_suspension():
    # A stand-in schedule: play stops on 2020-03-12 and resumes 2020-03-20 to end 2020-04-05,
    # so the last days before the suspension are within 30 days of the table's last day. The
    # schedule known on those days ran to 2020-04-15, so they get no stakes.
    games, team_seasons = league(2019, days=56, start=date(2020, 2, 10))
    games = games[(games["game_date"] < "2020-03-12") | (games["game_date"] >= "2020-03-20")]
    out = run(games, team_seasons)
    assert not has_stakes(out)[(out["game_date"] < "2020-03-12").to_numpy()].any()
    assert has_stakes(out)[(out["game_date"] >= "2020-03-20").to_numpy()].mean() > 0.5


def test_a_team_not_in_team_seasons_yet_keeps_its_conference():
    # team_seasons fills in as teams play, so early in a season some teams aren't listed.
    games, team_seasons = league(days=40)
    unlisted = team_seasons["team_id"].isin([BEST, WEST[3]])
    partial = pd.concat([team_seasons.assign(season=2017), team_seasons[~unlisted]])
    pd.testing.assert_frame_equal(run(games, partial), run(games, team_seasons))
