from datetime import date

import pandas as pd
import pytest

from nbaforecast.data.injuries import (
    ReportFetcher, match_report, name_key, nickname, parse_pages, report_url,
)


def w(text, x, top):
    return {"text": text, "x0": x, "top": top}


HEADER_2026 = [w("Injury", 289, 46), w("Report:", 356, 46), w("11/28/26", 438, 46), w("06:00", 540, 46), w("PM", 602, 46),
               w("Game", 23, 108), w("Date", 53, 108), w("Game", 120, 108), w("Time", 149, 108), w("Matchup", 200, 108),
               w("Team", 264, 108), w("Player", 425, 108), w("Name", 457, 108), w("Current", 586, 108),
               w("Status", 624, 108), w("Reason", 666, 108)]


def test_report_rows_carry_the_game_and_team_down():
    page = HEADER_2026 + [
        w("Injury/Illness", 667, 129), w("-", 722, 129), w("Right", 727, 129),          # reason wrapped above the row
        w("11/28/2026", 24, 136), w("05:00", 121, 136), w("(ET)", 146, 136), w("ORL@WAS", 201, 136),
        w("Orlando", 265, 136), w("Magic", 300, 136), w("Banchero,", 426, 136), w("Paolo", 469, 136), w("Out", 587, 136),
        w("Sprain", 667, 143),                                                            # reason wrapped below
        w("Black,", 426, 165), w("Anthony", 452, 165), w("Questionable", 587, 165),
        w("Washington", 265, 187), w("Wizards", 320, 187), w("Davis,", 426, 187), w("Anthony", 452, 187), w("Out", 587, 187),
    ]
    page2 = [w("Injury", 289, 46), w("Report:", 356, 46), w("11/28/26", 438, 46),     # page 2: title only, no header
             w("Watkins,", 426, 120), w("Jamir", 469, 120), w("Doubtful", 587, 120), w("Page2of2", 400, 560)]
    report = parse_pages([page, page2])
    assert report.published.strftime("%Y-%m-%d %H:%M") == "2026-11-28 18:00"
    rows = report.rows
    assert list(rows["player_name"]) == ["Banchero, Paolo", "Black, Anthony", "Davis, Anthony", "Watkins, Jamir"]
    assert list(rows["team_name"]) == ["Orlando Magic", "Orlando Magic", "Washington Wizards", "Washington Wizards"]
    assert set(rows["matchup"]) == {"ORL@WAS"} and set(rows["game_date"]) == {"2026-11-28"}
    assert list(rows["status"]) == ["Out", "Questionable", "Out", "Doubtful"]


def test_report_without_a_header_is_rejected():
    with pytest.raises(ValueError):
        parse_pages([[w("Hello", 10, 10)]])


def test_names_match_across_formats_and_accents():
    assert name_key("Bagley III, Marvin") == name_key("Marvin Bagley III") == "marvinbagleyiii"
    assert name_key("Schroder, Dennis") == name_key("Dennis Schröder")
    assert name_key("Udeh, Jr., Ernest") == name_key("Udeh Jr., Ernest") == name_key("Ernest Udeh Jr.")
    assert nickname("Portland Trail Blazers") == "blazers" and nickname("Philadelphia 76ers") == "76ers"


def test_report_rows_get_team_and_player_ids():
    rows = pd.DataFrame([{"game_date": "2023-01-10", "matchup": "DET@PHI", "team_name": "Philadelphia 76ers",
                          "player_name": "Embiid, Joel", "status": "Questionable"},
                         {"game_date": "2023-01-10", "matchup": "DET@PHI", "team_name": "Philadelphia 76ers",
                          "player_name": "Never, Played", "status": "Out"}])
    teams = pd.DataFrame([{"season": 2022, "team_id": 76, "team_name": "Philadelphia 76ers"}])
    players = pd.DataFrame([{"player_id": 21, "player_name": "Joel Embiid", "team_id": 76}])
    out = match_report(rows, teams, players)
    assert list(out["team_id"]) == [76, 76]
    assert out["player_id"].iloc[0] == 21 and pd.isna(out["player_id"].iloc[1])


def test_report_addresses_follow_each_seasons_naming():
    assert report_url(date(2023, 1, 10), 17).endswith("Injury-Report_2023-01-10_05PM.pdf")
    assert report_url(date(2026, 11, 28), 17).endswith("Injury-Report_2026-11-28_05_00PM.pdf")
    assert report_url(date(2026, 11, 28), 11).endswith("Injury-Report_2026-11-28_11_00AM.pdf")


def test_fetcher_saves_reports_remembers_missing_ones_and_waits(tmp_path):
    calls, waits = [], []
    def opener(url):
        calls.append(url)
        return None if "missing" in url else b"%PDF-fake"
    clock = iter([0.0, 0.2, 0.4, 10.0, 20.0])
    f = ReportFetcher(tmp_path, delay=1.5, opener=opener, sleep=waits.append, clock=lambda: next(clock))
    assert f.get("https://x/a.pdf") == b"%PDF-fake"
    assert f.get("https://x/missing.pdf") is None
    assert f.get("https://x/a.pdf") == b"%PDF-fake"       # from the saved copy
    assert f.get("https://x/missing.pdf") is None         # remembered as missing
    assert calls == ["https://x/a.pdf", "https://x/missing.pdf"]
    assert waits and waits[0] == pytest.approx(1.3)


def test_early_2019_reports_with_extra_columns():
    header = [w("Injury", 314, 11), w("Report:", 361, 11), w("10/22/19", 422, 11), w("05:30", 497, 11), w("PM", 547, 11),
              w("Game", 21, 58), w("Date", 42, 58), w("Game", 74, 58), w("Time", 95, 58), w("Matchup", 126, 58),
              w("Team", 179, 58), w("Player", 269, 58), w("Name", 292, 58), w("Category", 382, 58), w("Reason", 495, 58),
              w("Current", 607, 58), w("Status", 635, 58), w("Previous", 720, 58), w("Status", 751, 58)]
    row = [w("10/22/2019", 20, 77), w("08:00", 73, 77), w("(ET)", 93, 77), w("NOP@TOR", 125, 77), w("New", 178, 77),
           w("Orleans", 195, 77), w("Pelicans", 221, 77), w("Cheatham,", 268, 77), w("Zylan", 305, 77), w("G", 381, 77),
           w("League", 388, 77), w("-", 413, 77), w("Two-Way", 417, 77), w("-", 494, 77), w("Out", 606, 77), w("-", 719, 77)]
    rows = parse_pages([header + row]).rows
    assert rows.iloc[0]["player_name"] == "Cheatham, Zylan"
    assert rows.iloc[0]["status"] == "Out" and rows.iloc[0]["team_name"] == "New Orleans Pelicans"


def test_a_team_with_no_game_yet_this_season_is_matched_by_its_latest_name():
    # team_seasons fills in as teams play: on opening night no team has a row for the new season.
    rows = pd.DataFrame([{"game_date": "2026-10-20", "matchup": "BOS@NYK", "team_name": "New York Knicks",
                          "player_name": "Brunson, Jalen", "status": "Out"},
                         {"game_date": "2026-10-20", "matchup": "BOS@NYK", "team_name": "Boston",  # wrapped
                          "player_name": "Tatum, Jayson", "status": "Out"},
                         {"game_date": "2026-10-21", "matchup": "CHA@NOP", "team_name": "Charlotte Hornets",
                          "player_name": "Ball, LaMelo", "status": "Out"},
                         {"game_date": "2026-10-21", "matchup": "CHA@NOP", "team_name": "Hornets",  # nickname only
                          "player_name": "Miller, Brandon", "status": "Out"}])
    teams = pd.DataFrame([{"season": 2024, "team_id": 52, "team_name": "New York Knicks"},
                          {"season": 2025, "team_id": 52, "team_name": "New York Knicks"},
                          {"season": 2025, "team_id": 38, "team_name": "Boston Celtics"},
                          {"season": 2013, "team_id": 66, "team_name": "Charlotte Bobcats"},   # its latest name wins
                          {"season": 2025, "team_id": 66, "team_name": "Charlotte Hornets"},
                          # New Orleans was the Hornets until 2013. It has played this season, so its
                          # old name can't claim Charlotte's rows (the nickname-only one would be a tie).
                          {"season": 2012, "team_id": 40, "team_name": "New Orleans Hornets"},
                          {"season": 2026, "team_id": 40, "team_name": "New Orleans Pelicans"}])
    out = match_report(rows, teams, pd.DataFrame(columns=["player_id", "player_name", "team_id"]))
    assert list(out["team_id"]) == [52, 38, 66, 66]


def test_a_team_name_that_wrapped_still_matches():
    rows = pd.DataFrame([{"game_date": "2019-10-30", "matchup": "MIN@WAS", "team_name": "Minnesota",
                          "player_name": "Bates-Diop, Keita", "status": "Out"}])
    teams = pd.DataFrame([{"season": 2019, "team_id": 50, "team_name": "Minnesota Timberwolves"},
                          {"season": 2019, "team_id": 51, "team_name": "Milwaukee Bucks"}])
    assert match_report(rows, teams, pd.DataFrame(columns=["player_id", "player_name", "team_id"]))["team_id"].iloc[0] == 50
