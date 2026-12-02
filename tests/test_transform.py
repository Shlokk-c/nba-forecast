from datetime import date

from conftest import BOS, LAL, MIN, NYK, df, game_rows, schedule_row, team_row

from nbaforecast.data.transform import (
    build_games, games_not_over, normalize_team_log, resolve_home_teams, team_seasons,
)


def test_home_and_away_come_from_the_matchup_text():
    log = normalize_team_log(df(game_rows("0022400062", LAL, MIN, 110, 103)))
    games = build_games(log, None, set())
    g = games.iloc[0]
    assert (g.home_team_id, g.away_team_id, g.home_pts, g.away_pts) == (LAL, MIN, 110, 103)
    assert g.game_type == "regular" and g.status == "final" and g.season == 2024


def test_game_type_from_id_prefix_and_preseason_dropped():
    rows = (game_rows("0042400101", BOS, NYK, 100, 90) + game_rows("0052400001", LAL, MIN, 99, 98)
            + game_rows("0062400001", LAL, MIN, 120, 110) + game_rows("0012400001", LAL, MIN, 1, 0))
    games = build_games(normalize_team_log(df(rows)), None, set()).set_index("game_id")
    assert games.loc["0042400101", "game_type"] == "playoffs"
    assert games.loc["0052400001", "game_type"] == "playin"
    assert games.loc["0062400001", "game_type"] == "cup_final"
    assert games.loc["0062400001", "cup_stage"] == "final"
    assert "0012400001" not in games.index  # preseason


def test_overtime_periods_from_minutes():
    log = normalize_team_log(df(game_rows("0022400001", LAL, MIN, 120, 118, minutes=290)))
    assert build_games(log, None, set()).iloc[0].overtime_periods == 2


def test_duplicate_rows_from_two_logs_are_kept_once():
    # A Cup group game appears in both the regular-season log and the Cup log.
    rows = game_rows("0022400100", LAL, MIN, 110, 100) * 2
    log = normalize_team_log(df(rows))
    assert len(log) == 2
    assert len(build_games(log, None, set())) == 1


def test_game_with_two_home_rows_is_left_out_for_the_checks_to_flag():
    rows = [team_row("0022400005", LAL, MIN, True, 100), team_row("0022400005", MIN, LAL, True, 90)]
    assert build_games(normalize_team_log(df(rows)), None, set()).empty


def test_neutral_site_game_listed_as_away_for_both_teams_uses_schedule_home():
    # The 2024 Cup final in Las Vegas appears as "MIL @ OKC" and "OKC @ MIL".
    rows = [team_row("0062400001", MIN, LAL, False, 97), team_row("0062400001", LAL, MIN, False, 81)]
    log = normalize_team_log(df(rows))
    assert build_games(log, None, set()).empty, "ambiguous without the schedule"
    sched = df([schedule_row("0062400001", MIN, LAL, city="Las Vegas")])
    fixed = resolve_home_teams(log, sched)
    g = build_games(fixed, sched, set()).iloc[0]
    assert (g.home_team_id, g.home_pts, g.away_pts) == (MIN, 97, 81)


def test_cancelled_game_with_zero_minutes_is_dropped():
    # Celtics vs. Pacers, April 16, 2013: cancelled, listed as 0-0 with 0 minutes.
    rows = game_rows("0021201214", BOS, NYK, 0, 0, minutes=0)
    assert normalize_team_log(df(rows)).empty


def test_neutral_site_when_played_away_from_the_home_city():
    rows = []
    sched = []
    # Three normal LAL home games in Los Angeles, then one "home" game in Mexico City.
    for i, city in enumerate(["Los Angeles", "Los Angeles", "Los Angeles", "Mexico City"]):
        gid = f"00224000{i + 10}"
        rows += game_rows(gid, LAL, MIN, 100 + i, 90)
        sched.append(schedule_row(gid, LAL, MIN, city=city))
    games = build_games(normalize_team_log(df(rows)), df(sched), set()).set_index("game_id")
    assert games["neutral_site"].tolist() == [0, 0, 0, 1]


def test_second_home_city_is_not_neutral():
    # Spurs home games in Austin: away from San Antonio, but Austin isn't a neutral venue.
    rows, sched = [], []
    for i, city in enumerate(["San Antonio", "San Antonio", "San Antonio", "Austin"]):
        gid = f"00224000{i + 20}"
        rows += game_rows(gid, LAL, MIN, 100 + i, 90)
        sched.append(schedule_row(gid, LAL, MIN, city=city))
    games = build_games(normalize_team_log(df(rows)), df(sched), set())
    assert games["neutral_site"].sum() == 0


def test_city_suffix_is_trimmed():
    rows = game_rows("0022400030", LAL, MIN, 100, 90)
    games = build_games(normalize_team_log(df(rows)), df([schedule_row("0022400030", LAL, MIN, city="Mexico City, Mexico")]), set())
    assert games.iloc[0].arena_city == "Mexico City"


def test_bubble_games_are_neutral_even_without_schedule_data():
    rows = game_rows("0021901200", LAL, MIN, 100, 90, game_date="2020-08-05", season_id="22019")
    assert build_games(normalize_team_log(df(rows)), None, set()).iloc[0].neutral_site == 1


def test_cup_stage_and_group_from_schedule():
    rows = game_rows("0022400200", LAL, MIN, 100, 90) + game_rows("0022400300", BOS, NYK, 100, 95)
    sched = [schedule_row("0022400200", LAL, MIN, subtype="in-season", sublabel="West Group B"),
             schedule_row("0022400300", BOS, NYK, subtype="in-season-knockout", sublabel="East Quarterfinal")]
    games = build_games(normalize_team_log(df(rows)), df(sched), {"0022400200", "0022400300"}).set_index("game_id")
    assert games.loc["0022400200", ["cup_stage", "cup_group"]].tolist() == ["group", "West Group B"]
    assert games.loc["0022400300", "cup_stage"] == "knockout"


def test_scheduled_games_added_and_empty_knockout_slots_skipped():
    log = normalize_team_log(df(game_rows("0022600001", LAL, MIN, 100, 90, season_id="22026")))
    sched = [schedule_row("0022600001", LAL, MIN, status=3),
             schedule_row("0022600002", BOS, NYK, status=1, date="2026-11-29"),
             schedule_row("0022600003", 0, 0, status=1, date="2026-12-04")]  # knockout slot, teams TBD
    games = build_games(log, df(sched), set()).set_index("game_id")
    assert games.loc["0022600002", "status"] == "scheduled"
    assert games.loc["0022600002", "season"] == 2026
    assert "0022600003" not in games.index
    assert len(games) == 2


def test_games_not_over_by_the_schedule_or_by_a_log_row_with_no_result():
    sched = df([schedule_row("0022600314", LAL, MIN, status=2, date="2026-11-30"),   # in progress
                schedule_row(22600318, BOS, NYK, status=1, date="2026-11-30"),      # not started (a number, in case a feed sends one)
                schedule_row("0022600312", MIN, BOS, status=3, date="2026-11-30"),   # over
                schedule_row("0022600319", NYK, LAL, status=3, date="2026-11-30"),   # over, but logged before the buzzer
                schedule_row("0022600200", NYK, LAL, status=1, date="2026-11-20")])  # old: a status that never updated
    log = df(game_rows("0022600312", MIN, BOS, 101, 99, game_date="2026-11-30")
             + [dict(r, WL=None) for r in game_rows("0022600319", NYK, LAL, 98, 97, game_date="2026-11-30")]
             + [dict(r, WL=None, MIN=0) for r in game_rows("0022600320", LAL, BOS, 0, 0, game_date="2026-11-30")])  # cancelled
    not_over = {"0022600314", "0022600318", "0022600319"}
    assert games_not_over(sched, log, date(2026, 11, 30)) == not_over
    assert games_not_over(sched, log, date(2026, 12, 1)) == not_over, "a game can still be on after midnight Eastern"
    assert games_not_over(sched, log, date(2026, 12, 3)) == set(), "older games are left to the logs"
    assert games_not_over(None, None, date(2026, 11, 30)) == set()
    assert games_not_over(sched.drop(columns="gameStatus"), log.drop(columns="WL"), date(2026, 11, 30)) == set()


def test_a_season_with_no_games_logged_yet_has_only_scheduled_games():
    # Before a season's first game the logs come back empty.
    log = normalize_team_log(df([]))
    assert log.empty and log["is_home"].dtype == bool
    sched = df([schedule_row("0022700001", LAL, MIN, status=1, date="2027-10-19"),
                schedule_row("0022700002", BOS, NYK, status=1, date="2027-10-19")])
    games = build_games(log, sched, set())
    assert list(games["status"]) == ["scheduled", "scheduled"] and set(games["season"]) == {2027}


def test_team_seasons_follow_a_franchise_by_id():
    rows = (game_rows("0020700001", LAL, MIN, 1, 0, season_id="22007")
            + game_rows("0020800001", LAL, MIN, 1, 0, season_id="22008"))
    ts = team_seasons(normalize_team_log(df(rows)))
    assert set(ts["season"]) == {2007, 2008}
