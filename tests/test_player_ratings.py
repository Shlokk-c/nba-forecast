import random
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_games

from nbaforecast.features.player_ratings import PlayerRatingSettings, player_rating_features

STAR = 1
HOME, AWAY = 10, 20
HOME_LINEUP = {STAR: 40.0, 2: 50.0, 3: 50.0, 4: 50.0, 5: 50.0}
AWAY_LINEUP = {21: 48.0, 22: 48.0, 23: 48.0, 24: 48.0, 25: 48.0}


def box(game_id, team, player, minutes):
    return {"game_id": game_id, "player_id": player, "team_id": team, "minutes": minutes}


def game(game_id, day, home, away, margin=None, season=2023, tip=None):
    """A games-table row tipping off at `tip` (default 23:30 UTC); no margin means not played yet."""
    played = margin is not None
    return {"game_id": game_id, "season": season, "game_date": day, "tip_utc": tip or f"{day}T23:30:00Z",
            "status": "final" if played else "scheduled", "home_team_id": home, "away_team_id": away,
            "home_pts": 100 + max(margin, 0) if played else None,
            "away_pts": 100 + max(-margin, 0) if played else None, "neutral_site": 0}


def team_players(games, seed=0):
    """Six players per team share 240 minutes; one of them sits about one game in six."""
    rng = random.Random(seed)
    rows = []
    for g in games[games["status"] == "final"].itertuples(index=False):
        for team in (g.home_team_id, g.away_team_id):
            lineup = [team * 10 + i for i in range(6)]
            if rng.random() < 1 / 6:
                lineup.pop(rng.randrange(6))
            rows += [box(g.game_id, team, p, 240 / len(lineup)) for p in lineup]
    return pd.DataFrame(rows)


def rivalry(days=10, star_sits=()):
    """Team 10 hosts team 20 every day in November 2023. Team 10 wins by 10 with its star
    and loses by 10 without him (his minutes then go to the other four)."""
    games, rows = [], []
    for d in range(days):
        gid, sits = f"g{d}", d in star_sits
        games.append(game(gid, f"2023-11-{d + 1:02d}", HOME, AWAY, -10 if sits else 10))
        lineup = {p: 60.0 for p in HOME_LINEUP if p != STAR} if sits else HOME_LINEUP
        rows += [box(gid, HOME, p, m) for p, m in lineup.items()]
        rows += [box(gid, AWAY, p, m) for p, m in AWAY_LINEUP.items()]
    return pd.DataFrame(games), pd.DataFrame(rows)


def report(d, status, players, minutes_before_tip=60, team=HOME):
    """Injury-report rows for day d (November d + 1, 2023), all for one team."""
    published = datetime(2023, 11, d + 1, 23, 30) - timedelta(minutes=minutes_before_tip)
    return [{"published_utc": published.strftime("%Y-%m-%dT%H:%M:%SZ"), "game_date": f"2023-11-{d + 1:02d}",
             "team_id": team, "player_id": p, "status": status} for p in players]


def home_rating(games, pbox, report_rows=None, settings=PlayerRatingSettings(), game_id="g9"):
    reports = pd.DataFrame(report_rows) if report_rows else None
    return player_rating_features(games, pbox, reports, settings).set_index("game_id").loc[game_id, "pr_home"]


def test_better_players_get_higher_ratings():
    # 30 players of hidden quality are dealt into six teams and re-dealt every 5 days, so
    # only the players carry quality from one deal to the next.
    rng = random.Random(3)
    quality = {100 + i: rng.gauss(0, 2) for i in range(30)}
    games, rows = [], []
    for d in range(100):
        if d % 5 == 0:
            dealt = rng.sample(sorted(quality), 30)
            teams = {t: dealt[5 * t:5 * t + 5] for t in range(6)}
        day = (date(2023, 10, 20) + timedelta(days=d)).isoformat()
        order = rng.sample(range(6), 6)
        for home, away in zip(order[::2], order[1::2]):
            gid = f"g{len(games)}"
            margin = sum(quality[p] for p in teams[home]) - sum(quality[p] for p in teams[away]) + 3 + rng.gauss(0, 3)
            games.append(game(gid, day, home, away, margin))
            rows += [box(gid, t, p, 48.0) for t in (home, away) for p in teams[t]]
    games = pd.DataFrame(games)
    feats = player_rating_features(games, pd.DataFrame(rows), None).merge(games, on="game_id")
    last_day = feats[feats["game_date"] == feats["game_date"].max()]
    rated = dict(zip(last_day["home_team_id"], last_day["pr_home"]))
    rated |= dict(zip(last_day["away_team_id"], last_day["pr_away"]))
    talent = {t: sum(quality[p] for p in teams[t]) for t in rated}
    # The current deal is only 4 days old, yet its teams are rated by their players' quality.
    assert np.corrcoef([rated[t] for t in talent], list(talent.values()))[0, 1] > 0.9


def test_ratings_use_only_earlier_dates():
    games = synthetic_games(days=20)
    feats = player_rating_features(games, team_players(games), None).merge(games, on="game_id")
    used = feats["pr_through"].dropna()
    assert len(used) == (feats["game_date"] > feats["game_date"].min()).sum()
    assert (used < feats.loc[used.index, "game_date"]).all()


@pytest.mark.parametrize("cutoff", ["2022-11-10", "2023-11-01"])
def test_deleting_results_from_a_cutoff_changes_no_earlier_forecast(cutoff):
    games = synthetic_games()
    pbox = team_players(games)
    cut = games["game_date"] >= cutoff
    truncated = games.assign(status=games["status"].where(~cut, "scheduled"),
                             home_pts=games["home_pts"].where(~cut), away_pts=games["away_pts"].where(~cut))
    kept = pbox[~pbox["game_id"].isin(set(games.loc[cut, "game_id"]))]
    before = player_rating_features(games, pbox, None).merge(games, on="game_id")
    after = player_rating_features(truncated, kept, None).set_index("game_id").loc[before["game_id"]]
    old, new = before["pr_diff"].to_numpy(), after["pr_diff"].to_numpy()
    up_to_cutoff = (before["game_date"] <= cutoff).to_numpy()
    np.testing.assert_allclose(new[up_to_cutoff], old[up_to_cutoff], rtol=0, atol=1e-9)   # NaN (no roster yet) = NaN
    # Positive control: later games of the same season lose the results they were built on.
    season = before.loc[~up_to_cutoff, "season"].min()
    later = ~up_to_cutoff & (before["season"] == season).to_numpy()
    assert (np.abs(new[later] - old[later]) > 1e-9).mean() > 0.8


def test_players_listed_out_or_doubtful_before_tip_off_get_no_minutes():
    games, pbox = rivalry(star_sits={3, 6})
    usual = home_rating(games, pbox)
    everyone = list(HOME_LINEUP)
    for status in ("Out", "Doubtful"):
        # The whole roster listed: nobody is left to play, so the lineup is worth exactly 0.
        assert home_rating(games, pbox, report(9, status, everyone)) == 0.0
    # Only the star listed: his minutes go to worse teammates.
    assert home_rating(games, pbox, report(9, "Out", [STAR])) < usual
    # A report published 15 minutes before tip-off comes too late, and Questionable doesn't count.
    assert home_rating(games, pbox, report(9, "Out", everyone, minutes_before_tip=15)) == usual
    assert home_rating(games, pbox, report(9, "Questionable", everyone)) == usual


@pytest.mark.parametrize("minutes_before_tip, counts", [(30, True), (29 + 59 / 60, False)],
                         ids=["30m00s-counts", "29m59s-too-late"])
def test_a_report_counts_up_to_exactly_30_minutes_before_tip_off(minutes_before_tip, counts):
    games, pbox = rivalry(star_sits={3, 6})
    rating = home_rating(games, pbox, report(9, "Out", list(HOME_LINEUP), minutes_before_tip))
    # The whole roster listed Out: a report that counts leaves nobody to play.
    assert rating == (0.0 if counts else home_rating(games, pbox))


@pytest.mark.parametrize("published, everyone_plays", [
    ([("Out", 120), ("Available", 60)], True),    # listed Out, then cleared an hour before tip-off
    ([("Available", 120), ("Out", 60)], False),   # cleared, then ruled Out an hour before
    ([("Out", 60), ("Available", 10)], False),    # cleared only 10 minutes before: too late to count
], ids=["out-then-cleared", "cleared-then-out", "cleared-too-late"])
def test_the_latest_report_published_in_time_is_the_one_that_counts(published, everyone_plays):
    """The whole home roster is on each report of the last day: (status, minutes before tip-off)."""
    games, pbox = rivalry(star_sits={3, 6})
    rows = [row for status, minutes in published for row in report(9, status, list(HOME_LINEUP), minutes)]
    assert home_rating(games, pbox, rows) == (home_rating(games, pbox) if everyone_plays else 0.0)


def test_a_player_who_sat_while_listed_is_expected_back_once_off_the_report():
    games, pbox = rivalry(star_sits={7, 8})
    listed_while_sitting = report(7, "Out", [STAR]) + report(8, "Out", [STAR])
    off_the_report = listed_while_sitting + report(9, "Available", [STAR])
    no_rule = PlayerRatingSettings(returning_rule=False)
    # Back to his usual share of minutes, instead of the reduced share after two missed games.
    assert home_rating(games, pbox, off_the_report) > home_rating(games, pbox, off_the_report, no_rule)
    # No report tonight: nothing says he is back.
    assert home_rating(games, pbox, listed_while_sitting) == home_rating(games, pbox, listed_while_sitting, no_rule)
    # He sat without ever being listed: the rule doesn't apply.
    never_listed = report(9, "Available", [STAR])
    assert home_rating(games, pbox, never_listed) == home_rating(games, pbox, never_listed, no_rule)


def same_night(late_by=None):
    """The rivalry, plus team 30 hosting 40 every day in games with the lower game_id that tip
    off three hours later. The star plays every game until he sits on day 8. On day 9 a report
    an hour before team 10's tip-off lists nobody Out. With `late_by`, a second report lists the
    star Out under team 30 (a trade going through, say), published `late_by` after team 10's
    deadline (tip-off minus 30 minutes): in time for the 30-40 game, which is forecast first.
    Returns team 10's ratings on day 9: (pr_home, pr_away, pr_diff)."""
    games, rows = [], []
    for d in range(10):
        day, played, sits = f"2023-11-{d + 1:02d}", d < 9, d == 8
        late_tip = (datetime(2023, 11, d + 1, 23, 30) + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        games.append(game(f"b{d}", day, HOME, AWAY, (-10 if sits else 10) if played else None))
        games.append(game(f"a{d}", day, 30, 40, 2 if played else None, tip=late_tip))
        if played:
            lineup = {p: 60.0 for p in HOME_LINEUP if p != STAR} if sits else HOME_LINEUP
            rows += [box(f"b{d}", HOME, p, m) for p, m in lineup.items()]
            rows += [box(f"b{d}", AWAY, p, m) for p, m in AWAY_LINEUP.items()]
            rows += [box(f"a{d}", team, team + i, 48.0) for team in (30, 40) for i in range(1, 6)]
    reports = report(9, "Available", [2])
    if late_by is not None:
        published = datetime(2023, 11, 10, 23, 0) + late_by
        reports.append({"published_utc": published.strftime("%Y-%m-%dT%H:%M:%SZ"), "game_date": "2023-11-10",
                        "team_id": 30, "player_id": STAR, "status": "Out"})
    out = player_rating_features(pd.DataFrame(games), pd.DataFrame(rows), pd.DataFrame(reports))
    return tuple(out.set_index("game_id").loc["b9", ["pr_home", "pr_away", "pr_diff"]])


def test_a_listing_reaches_another_game_that_night_only_if_out_by_its_deadline():
    # The 30-40 game tips later, so it may read a report from after team 10's deadline. Its
    # listing of the star must not reach team 10's game then, not even through the rule that
    # a player listed after sitting, and listed no more, is expected back.
    unlisted = same_night()
    assert same_night(late_by=timedelta(seconds=1)) == unlisted
    on_time = same_night(late_by=timedelta(0))   # published exactly at the deadline: it counts
    assert on_time[0] > unlisted[0]   # the star is expected back


def two_rivalries(star_team, listed_on=None, days=8):
    """Team 10 hosts 20 and team 30 hosts 40 every day. star_team[d] is the team the star
    plays for on day d (None: he sits); his team wins by 10, other games go home by 2.
    Days after star_team are not played yet. On day `listed_on` the star is listed Out
    under both teams. Returns each game's home rating."""
    games, rows = [], []
    for d in range(days):
        day = f"2023-11-{d + 1:02d}"
        for home, away in ((10, 20), (30, 40)):
            gid = f"{home}-{d}"
            if d >= len(star_team):
                games.append(game(gid, day, home, away))
                continue
            star = star_team[d]
            games.append(game(gid, day, home, away, 10 if star == home else -10 if star == away else 2))
            for team in (home, away):
                if star == team:
                    lineup = {STAR: 40.0} | {team + i: 50.0 for i in range(1, 5)}
                else:
                    lineup = {team + i: 48.0 for i in range(1, 6)}
                rows += [box(gid, team, p, m) for p, m in lineup.items()]
    reports = None
    if listed_on is not None:
        reports = pd.DataFrame(report(listed_on, "Out", [STAR], team=10) + report(listed_on, "Out", [STAR], team=30))
    return player_rating_features(pd.DataFrame(games), pd.DataFrame(rows), reports).set_index("game_id")["pr_home"]


def test_a_traded_player_joins_the_new_roster_only_after_playing_for_it():
    star_team = [10, 10, None, 10, 10, 10, 30]   # his first game for team 30 is on day 6
    plain = two_rivalries(star_team)
    # Listing him Out under both teams shows whose roster he is on: only that team's rating moves.
    listed = two_rivalries(star_team, listed_on=6)
    assert listed["10-6"] < plain["10-6"] and listed["30-6"] == plain["30-6"]   # still team 10's
    listed = two_rivalries(star_team, listed_on=7)
    assert listed["10-7"] == plain["10-7"] and listed["30-7"] < plain["30-7"]   # now team 30's
    # So team 30's rating jumps after his first game for them, and team 10's drops.
    assert plain["30-7"] > plain["30-6"] and plain["10-7"] < plain["10-6"]


def test_scheduled_games_get_a_forecast():
    games = synthetic_games(days=20, scheduled_days=3)
    feats = player_rating_features(games, team_players(games), None).merge(games, on="game_id")
    upcoming = feats[feats["status"] == "scheduled"]
    assert len(feats) == len(games) and len(upcoming) == 3 * 3
    assert upcoming["pr_diff"].notna().all()
    assert (upcoming["pr_through"] == games.loc[games["status"] == "final", "game_date"].max()).all()
