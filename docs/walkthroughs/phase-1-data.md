# Phase 1 walkthrough: the data pipeline

What got built, how each piece works in plain English, and how to check it yourself.

*The numbers in this walkthrough are from when Phase 1 was built (Nov 2026); [RESULTS.md](../RESULTS.md) has the current ones.*

## Try it

```bash
uv run nba status            # games stored per season
uv run nba games LAL         # the Lakers' last 10 games; compare with nba.com
uv run nba games OKC --season 2007 --last 5   # the same franchise when it was Seattle
uv run nba check             # the data checks
uv run nba update            # run any time; only the current season is re-downloaded
uv run pytest                # 37 tests, no network needed
```

## The pieces, in the order data flows through them

### 1. `config.yaml`: every setting in one place
The first season to download (2004-05), the wait between requests (1.5 s), the per-request timeout, and the retry count. Change a number here, not in the code.

### 2. `data/fetch.py`: polite downloading
- **One request returns a whole season** (every team's box score, or every player's), so all of history is about 135 requests, not tens of thousands.
- **It waits at least 1.5 seconds between requests.** On an error it waits 5, then 10, 20 and 40 seconds before giving up with a clear message.
- **Every response is saved to `data/raw/`** and reused next time. Example: the 2015-16 team log is downloaded once; every later run reads the saved file.
- **The season in progress is the exception:** it's re-downloaded each run so new games show up.

### 3. `data/transform.py`: raw tables → clean tables
- **Two rows become one game.** The NBA lists each game twice, once per team. `"LAL vs. MIN"` means LAL was home; `"MIN @ LAL"` means MIN was away. These are joined into one game row.
- **Game type comes from the game ID.** The first three digits say what kind of game it is: `002` regular season, `004` playoffs, `005` play-in, `006` NBA Cup final. Preseason (`001`) and All-Star (`003`) games are dropped.
- **Overtime comes from minutes.** A team plays 240 minutes in regulation (5 players × 48), plus 25 per overtime. So 290 minutes means 2 overtimes.
- **Neutral sites.** A game counts as neutral if any of these is true:
  - the schedule marks it neutral
  - it was in the 2020 Orlando bubble
  - it was played in a different city from the home team's usual city that season, such as a Mexico City game or a Las Vegas Cup final

  The check uses the city, not the arena name, because arenas get renamed mid-season (Staples Center became Crypto.com Arena in December 2021).
- **NBA Cup games** are found from the Cup game list, and the schedule says whether each was a group game (and which group) or a knockout game.
- **Franchises are followed by team ID, which never changes.** The Seattle SuperSonics and the Oklahoma City Thunder share one ID, so no hand-made name-mapping table is needed.

### 4. `data/store.py`: one SQLite file
`data/nba.sqlite` holds these tables:
- `games`: one row per game, including scheduled ones.
- `team_box`: each team's box score.
- `player_box`: each player's box score.
- `team_seasons`: what each franchise was called each season.
- `arenas`: home locations, used later for travel.
- `fetch_log`: what was downloaded when.

Each update rebuilds a season from its source data and swaps it in as a whole, in one transaction. So `nba update` can run any number of times without creating duplicates, a scheduled game becomes final once it's played, and a game that vanishes from the source (cancelled or postponed) vanishes here too. If anything fails mid-update, the old rows stay untouched. A game that's still being played is already in the NBA's game logs, with its score so far. So a recent game counts as finished only when the schedule says it's over and the log gives it a winner; until then it stays scheduled. Only games from the last two days are checked this way, so a status that never updates can't hold a finished game back for longer than that.

### 5. `data/arenas.csv`: where each team played
Latitude, longitude and time zone for every team in every season since 2004. It includes the moves:
- Seattle → Oklahoma City
- New Jersey → Newark → Brooklyn
- the Hornets' two seasons in Oklahoma City after Hurricane Katrina
- the Clippers' move to Inglewood, Detroit's Palace years, and Golden State's Oakland years

It also lists neutral venues (the bubble, Las Vegas, Hinkle Fieldhouse, international cities). Phase 3 uses it for travel distance and time zones crossed.

### 6. `data/validate.py`: the data checks
These run after every update. Errors mean the data can't be trusted; warnings are worth a look.

| Check | Catches |
|---|---|
| two_rows_per_game | A game missing a team, or with two home teams |
| orphan_team_rows | Team rows whose game got dropped |
| scores_match | A game score that disagrees with the team totals |
| no_ties | A finished game recorded as a tie |
| season_game_count | A finished season with too many or too few games |
| games_per_team | A team with the wrong number of games (82 normally) |
| missing_player_rows | A team-game with no player box scores |
| player_points | Player points that don't add up to the team's points |
| player_minutes | Player minutes that don't add up to the team's minutes |
| cup_game_count | A finished NBA Cup without exactly 67 games |
| arena_coverage | A team-season with no home location (also catches a wrong team ID in the CSV) |
| stale_scheduled | A game still "scheduled" days after its date |

### 7. `cli.py`: the `nba` command
`update`, `status`, `check` and `games`. Each is a short function that calls the pieces above.

## How the tests work

They use tiny hand-made seasons and a fake stats.nba.com, so they run in about a second and never touch the network. They prove:
- home and away are read correctly
- game types, overtime and neutral sites are detected
- duplicates are removed
- running an update twice changes nothing
- finished seasons are never re-downloaded
- scheduled games turn final
- the waits and retries behave
- each data check catches the problem it's meant to catch

## What the real data showed

**The first full download:** 23 seasons (2004-05 to 2026-27 so far), **28,663 finished games**, 945 scheduled games, about 600,000 player box scores, in **135 requests** over about 4 minutes. Rebuilding the whole database from saved responses takes about 15 seconds.

**Checked against nba.com:** all 11 games from Nov 27, 2026 match exactly: teams, scores, home/away and Cup groups.

**The data checks caught six real problems on the first run. Each one is now fixed and has a test:**

| What the checks flagged | Cause | Fix |
|---|---|---|
| 13 games had "team rows but no game" | At neutral sites (Mexico City, Paris, Cup semifinals and finals in Las Vegas) the NBA lists **both** teams as away (`MIL @ OKC` and `OKC @ MIL`) | Use the schedule's designated home team when both rows say `@` |
| A 0–0 "tie" in 2012-13 | Celtics vs. Pacers on April 16, 2013 was cancelled after the Boston Marathon bombing and never made up | Games with 0 minutes are dropped; 2012-13 expects 1,229 games, with BOS and IND at 81 |
| The cancelled game stayed in the database after the first fix | Updates only added and changed rows; they never removed any | Each season is now rebuilt and swapped in as a whole, in one transaction |
| Spurs home games in Austin counted as neutral | The rule was "any game outside the home team's usual city" | Neutral now means a listed neutral venue city (international cities, Las Vegas, Hinkle, the bubble) |
| A city named "Tampa" appeared | The Raptors played their 2020-21 home games in Tampa during COVID | Added to the arena table, so travel distances that season will be right |
| City names "New Jersey" and "Newark" didn't match the arena table | That's how the NBA names the Nets' pre-Brooklyn home cities | Arena table now uses the NBA's names |

The last three surfaced through a check added along the way, `unlisted_venue`: it warns about any city that isn't in `arenas.csv`, so new cases get looked at instead of guessed.

**Found later (Nov 30, 2026):** an `nba update` run during the evening's games stored the four games then in progress as final, at their scores so far, such as Celtics 63, Mavericks 49 at halftime. The NBA's game logs list a game from tip-off on. The `player_minutes` check had flagged most of them as a warning, because mid-game the players' minutes didn't add up to the team's. Now a recent game counts as finished only when the schedule says it's over and the log gives it a winner. Checking both also covers a game that ends in the seconds between the two downloads. Tests replay both cases, and rebuilt from the saved downloads with the fix, every finished season comes out identical.

**Also found later:** before a season's first game the NBA's game logs come back empty, and `nba update` crashed on that. The crash would have hit every run from July 1, when the new season becomes the current one, until the season's first tip-off. So a run before opening night's first game couldn't have saved any forecast, and that night's injury report matched only teams that had already played that season (none, before the first game). An empty season is now stored as just its scheduled games, and a team with no game yet that season matches the report under its latest earlier name. A rehearsal of 2026-27's opening night on a copy of the database then ran the whole chain: the update, the data checks, matching the injury report, all three models, saving forecasts, both simulators and the dashboard.

**Known issues in the NBA's own data, kept as warnings (not fixable in this project):**
- **About 125 team-games in 2005-06 and 2006-07 have incomplete player minutes.** For example, a game where Toronto's players add up to 69 minutes instead of 240. Player points still add up, so scoring is fine. When Phase 4 builds the injury adjustment from minutes, those games get skipped or flagged.
- **One 2026 game (Pelicans vs. Nuggets, Nov 14) credits Denver with 168 team minutes.** The Pelicans' row shows 240. This may get corrected at the source; `nba update` will pick it up if so.

**What the counts look like:**
- Every finished season has the right number of games, including the short ones: 990 in 2011-12, 1,059 in 2019-20 and 1,080 in 2020-21.
- Each finished NBA Cup (2023-24 to 2025-26) has exactly 67 games.
- The 2026 Cup group stage (60 games) is complete. The 4 quarterfinal slots aren't in the database yet, because the schedule doesn't name their teams until they're set.

## Tests (37) and checks (13)

The test and check counts above grew during the fixes: 37 tests now (each fix added one), and 13 data checks including `unlisted_venue`.
