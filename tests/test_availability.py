import pandas as pd
import pytest

from nbaforecast.features.availability import REPLACEMENT_PIE, availability_features, pie_numerator

STAR, BENCH, ROLE = 1, 2, 3


def box(game_id, team, player, minutes, pts):
    return {"game_id": game_id, "player_id": player, "team_id": team, "minutes": minutes, "pts": pts,
            "fgm": pts // 2, "ftm": 0, "fga": pts // 2 + 5, "fta": 0, "dreb": 5, "oreb": 1, "ast": 3,
            "stl": 1, "blk": 0, "pf": 2, "tov": 2}


def league(days=8, star_sits_on=None):
    """Team 10 (a star, a role player, a bench player) plays team 20 every day."""
    games, rows = [], []
    for d in range(days):
        gid = f"g{d}"
        day = f"2023-11-{d + 1:02d}"
        games.append({"game_id": gid, "season": 2023, "game_date": day, "tip_utc": f"{day}T23:30:00Z",
                      "status": "final", "home_team_id": 10, "away_team_id": 20, "home_pts": 100, "away_pts": 95})
        if d != star_sits_on:
            rows.append(box(gid, 10, STAR, 36, 30))
        rows.append(box(gid, 10, ROLE, 30, 12))
        rows.append(box(gid, 10, BENCH, 12, 2))
        rows.append(box(gid, 20, 9, 40, 20))
    return pd.DataFrame(games), pd.DataFrame(rows)


def test_pie_numerator_by_hand():
    row = pd.DataFrame([box("g", 1, 1, 30, 20)])
    # 20 + 10 + 0 - 15 - 0 + 5 + 0.5 + 3 + 1 + 0 - 2 - 2
    assert pie_numerator(row).iloc[0] == pytest.approx(20.5)


def test_hindsight_counts_a_regular_who_sat():
    games, pbox = league(star_sits_on=6)
    feats = availability_features(games, pbox).set_index("game_id")
    assert feats.loc["g6", "inj_home_hind"] > 0          # the star sat
    assert feats.loc["g5", "inj_home_hind"] == 0          # everyone played
    assert feats.loc["g0", "inj_home_hind"] == 0          # nobody is a regular yet


def test_report_counts_only_players_listed_out_before_tip_off():
    games, pbox = league()
    reports = pd.DataFrame([
        {"published_utc": "2023-11-07T22:30:00Z", "game_date": "2023-11-07", "team_id": 10, "player_id": STAR, "status": "Out"},
        {"published_utc": "2023-11-08T23:15:00Z", "game_date": "2023-11-08", "team_id": 10, "player_id": STAR, "status": "Out"},
        {"published_utc": "2023-11-06T22:30:00Z", "game_date": "2023-11-06", "team_id": 10, "player_id": STAR, "status": "Questionable"},
    ])
    feats = availability_features(games, pbox, reports).set_index("game_id")
    assert feats.loc["g6", "inj_home_rep"] > 0     # Nov 7: listed Out an hour before tip
    assert feats.loc["g6", "has_report"] == 1
    assert feats.loc["g7", "has_report"] == 0      # Nov 8: report only 15 minutes before tip, too late
    assert feats.loc["g5", "inj_home_rep"] == 0    # Nov 6: questionable doesn't count as missing


def test_stars_are_worth_more_than_bench_players():
    games, pbox = league(days=10)
    for sitter, label in ((STAR, "star"), (BENCH, "bench")):
        pb = pbox[~((pbox.game_id == "g9") & (pbox.player_id == sitter))]
        value = availability_features(games, pb).set_index("game_id").loc["g9", "inj_home_hind"]
        if label == "star":
            star_value = value
        else:
            assert star_value > value


def test_values_use_only_earlier_games():
    games, pbox = league(days=6, star_sits_on=5)
    early = availability_features(games, pbox).set_index("game_id").loc["g5", "inj_home_hind"]
    pbox.loc[pbox.game_id == "g5", "pts"] = 99      # what happens in the game itself can't matter
    late = availability_features(games, pbox).set_index("game_id").loc["g5", "inj_home_hind"]
    assert early == late
