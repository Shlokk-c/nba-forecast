"""Injuries v2 on a tiny league: team 10 hosts team 20 every day."""

import random
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from nbaforecast.features.availability_v2 import (
    InjuryV2Settings, availability_v2_features, candidate_table, sit_chances,
)
from nbaforecast.forecast import missing_in_points

HOME, AWAY = 10, 20
ROSTER = {1: (36, 30), 2: (30, 14), 3: (30, 12), 4: (12, 2), 5: (10, 2)}   # slot: (minutes, points)
STAR, BENCH = 1, 4
SMALL = InjuryV2Settings(min_training_rows=50)    # lets the models fit on this tiny league


def player(team, slot):
    return team * 100 + slot


def game_id(season, day):
    return f"00{season}{day:03d}"


def box(gid, team, player_id, minutes, pts):
    return {"game_id": gid, "player_id": player_id, "team_id": team, "minutes": minutes, "pts": pts,
            "fgm": pts // 2, "ftm": 0, "fga": pts // 2 + 5, "fta": 0, "fg3m": 0, "dreb": 5, "oreb": 1, "ast": 3,
            "stl": 1, "blk": 0, "pf": 2, "tov": 2, "plus_minus": 0.0}


def league(seasons=(2018,), days=24, sit=0.15, seed=1, sits=(), moves=None, scheduled_days=0):
    """(games, player box scores, back-to-back flags) for 24 days per season.

    Each player sits a game at random with chance `sit`; `sits` holds extra (season, day,
    player) absences; `moves` maps player -> (season, day, new team) for a trade.
    """
    rng = random.Random(seed)
    moves = moves or {}
    games, rows = [], []
    for season in seasons:
        for d in range(days):
            day = (date(season, 11, 1) + timedelta(days=d)).isoformat()
            gid = game_id(season, d)
            unplayed = season == seasons[-1] and d >= days - scheduled_days
            games.append({"game_id": gid, "season": season, "game_date": day, "tip_utc": f"{day}T23:30:00Z",
                          "status": "scheduled" if unplayed else "final", "home_team_id": HOME, "away_team_id": AWAY,
                          "home_pts": None if unplayed else 100, "away_pts": None if unplayed else 95,
                          "overtime_periods": None if unplayed else 0})
            if unplayed:
                continue
            for team in (HOME, AWAY):
                for slot, (minutes, pts) in ROSTER.items():
                    p = player(team, slot)
                    move = moves.get(p)
                    plays_for = move[2] if move and (season, d) >= move[:2] else team
                    if rng.random() < sit or (season, d, p) in sits:
                        continue
                    rows.append(box(gid, plays_for, p, minutes, pts))
    games = pd.DataFrame(games)
    return games, pd.DataFrame(rows), pd.DataFrame({"game_id": games["game_id"], "b2b_home": 1, "b2b_away": 1})


def report(season, day, team, player_id, status, minutes_before=60):
    tip = datetime(season, 11, 1, 23, 30) + timedelta(days=day)
    return {"published_utc": (tip - timedelta(minutes=minutes_before)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "game_date": tip.date().isoformat(), "team_id": team, "player_id": player_id, "status": status}


def daily_reports(seasons, extra=()):
    """A report before every game (listing an away bench player as Available), plus `extra` rows."""
    rows = [report(s, d, AWAY, player(AWAY, 5), "Available") for s in seasons for d in range(24)]
    return pd.DataFrame(rows + list(extra))


def questionable_after_a_miss(pbox, seasons):
    """Reports listing as Questionable everyone who missed his team's previous game."""
    played = pbox.groupby("game_id")["player_id"].agg(set)
    everyone = {player(team, slot) for team in (HOME, AWAY) for slot in ROSTER}
    return pd.DataFrame([report(s, d, p // 100, p, "Questionable") for s in seasons for d in range(1, 24)
                         for p in sorted(everyone - played.get(game_id(s, d - 1), set()))])


def without_results_from(games, pbox, cutoff):
    """The inputs as they stood before `cutoff`: later games unplayed, their box scores gone."""
    later = games["game_date"] >= cutoff
    cut = games.copy()
    cut.loc[later, "status"] = "scheduled"
    cut.loc[later, ["home_pts", "away_pts", "overtime_periods"]] = None
    return cut, pbox[~pbox["game_id"].isin(games.loc[later, "game_id"])]


def chances(games, pbox, reports, b2b, settings=SMALL):
    """The candidate table with P(sit), indexed by (game_id, is_home, player_id)."""
    table, _ = candidate_table(games, pbox, reports, b2b, settings)
    table["game_id"] = games["game_id"].to_numpy()[table["game"]]
    table["chance"] = sit_chances(table, settings)
    return table.set_index(["game_id", "is_home", "player_id"])


def test_who_played_tonight_never_reaches_the_forecast():
    games, pbox, b2b = league(seasons=(2016, 2017, 2018))
    gid, star = game_id(2018, 12), player(HOME, STAR)
    sat_instead = pbox[~((pbox["game_id"] == gid) & (pbox["player_id"] == star))]
    assert len(sat_instead) == len(pbox) - 1
    before = availability_v2_features(games, pbox, None, b2b, SMALL).set_index("game_id")
    after = availability_v2_features(games, sat_instead, None, b2b, SMALL).set_index("game_id")
    assert after.loc[gid, "inj2_m"] == before.loc[gid, "inj2_m"]
    assert after.loc[gid, "inj2_m_hind"] < before.loc[gid, "inj2_m_hind"]    # hindsight: the home star sat


@pytest.mark.parametrize("season", [2018, 2020])     # the pattern model's era, then the report model's
def test_deleting_results_from_a_date_on_changes_nothing_before_it(season):
    star = player(HOME, STAR)
    games, pbox, b2b = league(seasons=(season - 2, season - 1, season), sits={(season, 10, star)})
    reports = questionable_after_a_miss(pbox, [s for s in (season - 1, season) if s >= 2019])
    cutoff = date(season, 11, 12).isoformat()        # day 11: the star is back after missing day 10
    assert star in set(pbox.loc[pbox["game_id"] == game_id(season, 11), "player_id"])
    full = availability_v2_features(games, pbox, reports, b2b, SMALL)
    truncated = availability_v2_features(*without_results_from(games, pbox, cutoff), reports, b2b, SMALL)
    upto = (games["game_date"] <= cutoff).to_numpy()
    forecast = ["inj2_m", "inj2_bs", "inj2_br", "inj2_missing_home", "inj2_missing_away", "inj2_through"]
    pd.testing.assert_frame_equal(full.loc[upto, forecast], truncated.loc[upto, forecast], check_exact=True)
    assert truncated.loc[games["game_date"] >= cutoff, "inj2_m_hind"].isna().all()   # unplayed: no hindsight
    later = ~upto
    assert (full.loc[later, "inj2_m"] != truncated.loc[later, "inj2_m"]).mean() > 0.5   # later games used the data


def test_a_seasons_pattern_model_never_sees_that_seasons_labels():
    games, pbox, b2b = league(seasons=(2014, 2015, 2016, 2017), sit=0.2)
    table, _ = candidate_table(games, pbox, None, b2b, SMALL)
    flipped = table.copy()
    in_2016 = (table["season"] == 2016).to_numpy()
    flipped.loc[in_2016, "played"] = 1 - flipped.loc[in_2016, "played"]
    chance, flipped_chance = sit_chances(table, SMALL), sit_chances(flipped, SMALL)
    up_to_2016 = (table["season"] <= 2016).to_numpy()
    assert np.array_equal(chance[up_to_2016], flipped_chance[up_to_2016])
    in_2017 = (table["season"] == 2017).to_numpy()
    assert not np.allclose(chance[in_2017], flipped_chance[in_2017])          # 2017's model learns from 2016


def test_2019_uses_the_production_rule_and_2020_learns_from_it():
    star, questionable, doubtful, leaver = player(HOME, STAR), player(HOME, 2), player(HOME, 3), player(HOME, 5)
    sits = {(2019, 6, star), (2019, 8, doubtful)} | {(2019, d, leaver) for d in range(10, 24)}
    games, pbox, b2b = league(seasons=(2018, 2019, 2020), sit=0, sits=sits)
    reports = daily_reports((2019, 2020), [report(2019, 6, HOME, star, "Out"),
                                           report(2019, 7, HOME, questionable, "Questionable"),
                                           report(2019, 8, HOME, doubtful, "Doubtful")])
    t = chances(games, pbox, reports, b2b)
    assert set(t.loc[t["season"] == 2019, "chance"]) == {0.0, 1.0}

    def chance(day, p):
        return t.loc[(game_id(2019, day), 1, p), "chance"]

    assert chance(6, star) == 1.0 and chance(7, star) == 0.0                 # Out, then back
    assert chance(7, questionable) == 0.0 and chance(8, doubtful) == 1.0
    # Plainly gone: unlisted, never listed, and missed 3 games in a row by day 13.
    assert chance(12, leaver) == 0.0 and chance(13, leaver) == 1.0
    in_2020 = t.loc[t["season"] == 2020, "chance"]
    assert ((in_2020 > 0) & (in_2020 < 1)).all()                             # a learned report model


def test_a_report_season_with_no_report_yet_keeps_the_pattern_model():
    games, pbox, b2b = league(seasons=(2019, 2020))
    table, _ = candidate_table(games, pbox, daily_reports((2019,)), b2b, SMALL)
    assert table.loc[table["season"] == 2019, "has_report"].all()           # enough to fit a report model,
    assert not table.loc[table["season"] == 2020, "has_report"].any()       # but nothing to apply it to
    in_2020 = (table["season"] == 2020).to_numpy()
    before_reports = InjuryV2Settings(min_training_rows=50, first_report_season=2021)
    assert np.array_equal(sit_chances(table, SMALL)[in_2020], sit_chances(table, before_reports)[in_2020])


def test_a_player_who_moved_to_another_team_is_out_for_certain():
    traded = player(HOME, 2)
    games, pbox, b2b = league(sit=0, moves={traded: (2018, 10, AWAY)})
    t = chances(games, pbox, None, b2b)
    assert t.loc[(game_id(2018, 10), 1, traded), "departed"] == 0            # traded, but not yet played for 20
    old_team, new_team = t.loc[(game_id(2018, 11), 1, traded)], t.loc[(game_id(2018, 11), 0, traded)]
    assert old_team["departed"] == 1 and old_team["chance"] == 1.0
    assert new_team["departed"] == 0 and new_team["chance"] < 1.0


def test_a_star_is_worth_more_than_a_bench_player():
    games, pbox, b2b = league(sit=0)
    t = chances(games, pbox, None, b2b)
    gid = game_id(2018, 20)
    assert t.loc[(gid, 1, player(HOME, STAR)), "value"] > t.loc[(gid, 1, player(HOME, BENCH)), "value"]


def test_inputs_are_away_minus_home():
    home_star, away_star = player(HOME, STAR), player(AWAY, STAR)
    games, pbox, b2b = league(seasons=(2019,), sit=0, sits={(2019, 8, home_star), (2019, 9, away_star)})
    reports = daily_reports((2019,), [report(2019, 8, HOME, home_star, "Out"), report(2019, 9, AWAY, away_star, "Out")])
    out = availability_v2_features(games, pbox, reports, b2b).set_index("game_id")
    assert out.loc[game_id(2019, 7), "inj2_m"] == 0.0                        # nobody out
    assert out.loc[game_id(2019, 8), "inj2_m"] < 0 and out.loc[game_id(2019, 8), "inj2_m_hind"] < 0
    assert out.loc[game_id(2019, 9), "inj2_m"] > 0 and out.loc[game_id(2019, 9), "inj2_m_hind"] > 0


@pytest.mark.parametrize("team, sign", [(HOME, -1), (AWAY, 1)])
def test_absences_baked_into_results_are_away_minus_home(team, sign):
    star = player(team, STAR)
    games, pbox, b2b = league(seasons=(2019,), sit=0, sits={(2019, 8, star)})
    out = availability_v2_features(games, pbox, None, b2b).set_index("game_id")
    assert out.loc[game_id(2019, 8), ["inj2_bs", "inj2_br"]].tolist() == [0.0, 0.0]   # nobody has missed a game
    after = out.loc[game_id(2019, 9)]                                                 # he missed 1 of 9 games
    assert np.sign(after["inj2_bs"]) == sign and np.sign(after["inj2_br"]) == sign
    # 1 of the last 9 games weighs more than 1 of 9 games plus the 10-game prior.
    assert after["inj2_br"] / after["inj2_bs"] == pytest.approx(19 / 9)


def test_a_player_listed_in_the_last_10_days_is_a_candidate():
    newcomer = player(HOME, 9)                                   # on the report, never on the floor
    games, pbox, b2b = league(seasons=(2019,), sit=0)
    t = chances(games, pbox, daily_reports((2019,), [report(2019, 2, HOME, newcomer, "Out")]), b2b, InjuryV2Settings())
    candidate_days = [d for d in range(24) if (game_id(2019, d), 1, newcomer) in t.index]
    assert candidate_days == list(range(2, 13))                  # listed on day 2; day 12 is 10 days later


def test_a_player_who_moved_is_left_off_the_missing_list_but_still_counted():
    traded = player(HOME, 2)
    games, pbox, b2b = league(sit=0, moves={traded: (2018, 10, AWAY)})
    out = availability_v2_features(games, pbox, None, b2b, player_names={traded: "Traded Starter"})
    gid = game_id(2018, 11)
    row = out.set_index("game_id").loc[gid]
    t = chances(games, pbox, None, b2b, InjuryV2Settings()).loc[gid]
    moved = t.loc[(1, traded)]
    assert moved["departed"] == 1 and moved["chance"] == 1.0 and moved["value"] > 0.01
    assert "Traded Starter" not in row["inj2_missing_home"]
    cost = (t["value"] * t["chance"]).groupby(level="is_home").sum()
    assert row["inj2_m"] == pytest.approx(cost[0] - cost[1]) and cost[1] >= moved["value"]


@pytest.mark.parametrize("minutes_before, used", [(20, False), (30, True), (45, True)])
def test_a_report_counts_only_if_published_30_minutes_before_tip_off(minutes_before, used):
    star = player(HOME, STAR)
    games, pbox, b2b = league(seasons=(2019,), sit=0)
    reports = pd.DataFrame([report(2019, 8, HOME, star, "Out", minutes_before)])
    row = chances(games, pbox, reports, b2b, InjuryV2Settings()).loc[(game_id(2019, 8), 1, star)]
    assert row["has_report"] == int(used)
    # Without a usable report the first season falls back to its rule: he played the last game.
    assert row["chance"] == (1.0 if used else 0.05)


def test_every_game_gets_a_row_built_from_earlier_dates_only():
    games, pbox, b2b = league(scheduled_days=3)
    out = availability_v2_features(games, pbox, None, b2b)
    assert list(out["game_id"]) == list(games["game_id"])
    through = out["inj2_through"]
    assert pd.isna(through.iloc[0])                                          # nothing played before day 1
    assert (through.dropna() < games.loc[through.notna(), "game_date"]).all()
    unplayed = (games["status"] == "scheduled").to_numpy()
    assert out.loc[unplayed, "inj2_m_hind"].isna().all() and out.loc[~unplayed, "inj2_m_hind"].notna().all()
    assert out.loc[unplayed, "inj2_m"].notna().all()


def test_missing_lists_show_likely_sitters_by_cost():
    star, starter, questionable, fringe = player(HOME, STAR), player(HOME, 2), player(HOME, 3), player(HOME, 5)
    games, pbox, b2b = league(seasons=(2019,), sit=0, sits={(2019, 8, p) for p in (star, starter, fringe)})
    pbox["minutes"] = np.where(pbox["player_id"] == fringe, 0.05, pbox["minutes"])   # 3 seconds a game
    reports = daily_reports((2019,), [report(2019, 8, HOME, star, "Out"), report(2019, 8, HOME, starter, "Doubtful"),
                                      report(2019, 8, HOME, questionable, "Questionable"),
                                      report(2019, 8, HOME, fringe, "Out")])
    names = {star: "Home Star", starter: "Home Starter", fringe: "Home Fringe"}
    out = availability_v2_features(games, pbox, reports, b2b, player_names=names)
    row = out.set_index("game_id").loc[game_id(2019, 8)]
    parsed = missing_in_points(row["inj2_missing_home"], 1.0)
    # Questionable is unlikely to sit, and the fringe player's cost would show as 0.0000.
    assert [name for name, _ in parsed] == ["Home Star", "Home Starter"]
    fringe_row = chances(games, pbox, reports, b2b, InjuryV2Settings()).loc[(game_id(2019, 8), 1, fringe)]
    assert fringe_row["chance"] == 1.0 and 0 < fringe_row["value"] < 0.00005
    assert parsed[0][1] > parsed[1][1] > 0
    assert row["inj2_missing_home"] == f"Home Star ({parsed[0][1]:.4f}), Home Starter ({parsed[1][1]:.4f})"
    assert sum(cost for _, cost in parsed) == pytest.approx(-row["inj2_m"], abs=1e-4)
    assert row["inj2_missing_away"] == ""
