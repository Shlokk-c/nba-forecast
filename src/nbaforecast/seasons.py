"""Season helpers.

A season is named by the year it starts: 2024 means the 2024-25 season.
"""

from datetime import date

# Regular-season game counts that differ from the normal 1,230 (30 teams x 82 / 2).
SHORTENED_SEASONS = {
    2011: 990,   # 2011-12 lockout: 66 games per team
    2012: 1229,  # 2012-13: Celtics vs. Pacers cancelled after the Boston Marathon bombing
    2019: 1059,  # 2019-20 COVID stoppage: teams played 64 to 75 games
    2020: 1080,  # 2020-21: 72 games per team
}
NORMAL_SEASON_GAMES = 1230

# Seasons where teams did not all play the same number of games.
UNEVEN_TEAM_GAMES = {2019}

# Individual teams that played a different number of games from everyone else that season.
TEAM_GAME_EXCEPTIONS = {
    (2012, "BOS"): 81,
    (2012, "IND"): 81,
}

# The 2020 "bubble" in Orlando: every game from the restart onward had no home crowd.
BUBBLE_START = date(2020, 7, 30)
BUBBLE_END = date(2020, 10, 11)

# Seasons suspended part-way, with the date. 2019-20's schedule until then ran to 2020-04-15;
# the games table holds only the bubble schedule drawn up afterwards.
SUSPENSIONS = {2019: date(2020, 3, 12)}

# Eastern Conference teams by abbreviation, former names included; everyone else is in the West.
EAST_TEAMS = {"ATL", "BKN", "BOS", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NJN", "NYK", "ORL", "PHI",
              "TOR", "WAS"}

FIRST_CUP_SEASON = 2023  # the NBA Cup started in 2023-24
CUP_GAMES_PER_SEASON = 67  # 60 group games + 7 knockout games (final included)
FIRST_PLAYIN_SEASON = 2019  # 2019-20 bubble had the first play-in game


def season_label(season: int) -> str:
    """2024 -> '2024-25' (the format stats.nba.com expects)."""
    return f"{season}-{(season + 1) % 100:02d}"


def current_season(today: date | None = None) -> int:
    """Seasons start in October, so July onward counts as the next season."""
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def expected_regular_games(season: int) -> int:
    return SHORTENED_SEASONS.get(season, NORMAL_SEASON_GAMES)


def expected_games_per_team(season: int, team_abbr: str | None = None) -> int | None:
    """None means teams played different numbers of games that season."""
    if season in UNEVEN_TEAM_GAMES:
        return None
    if (season, team_abbr) in TEAM_GAME_EXCEPTIONS:
        return TEAM_GAME_EXCEPTIONS[(season, team_abbr)]
    return round(expected_regular_games(season) * 2 / 30)


def in_bubble(day: date) -> bool:
    return BUBBLE_START <= day <= BUBBLE_END
