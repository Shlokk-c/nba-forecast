# Backlog

Ideas that came up while building, kept here so they didn't change a phase mid-way (PLAN.md section 9: "the project keeps growing"). Each says what it is and why it might help.

## Now covered by margin2
These were ideas for the margin model. margin2, the challenger, has them; margin still doesn't. If margin2 wins the switch they're done, and if it doesn't, each could still be tried in margin.
- **Questionable players.** margin2's injury input gives every player who might be missing a learned chance of sitting. From 2020-21 on, that chance reads the report status (Out, Doubtful, Questionable, Probable or Available) and the status before the previous game. 2019-20, the first report season, has nothing earlier to learn from and uses a simple rule: Out or Doubtful sits, and so does a player who has plainly gone (not listed, out 3 or more games in a row, and not on a report for more than 10 days). Everyone counts in the input, even though the expected-out lists show only players at least 50% likely to sit.
- **Players returning from injury.** margin2 credits a return in two ways. Its expected lineup puts a player back, at his own rating, once he has been listed Out or Doubtful, sat, and is no longer listed Out or Doubtful (moving to Questionable counts), so his team doesn't have to win games first to get credit. And its injury input measures absences already in a team's results, so the team gets credit when he's back. What it doesn't cover: the putting-back needs an injury report, so it works from 2019-20 on only, and a player who misses more than 40 games in a row leaves the expected lineup until his first game back.
- **Altitude.** margin2 has an input for a game in Denver or Salt Lake City, and one for Denver or Utah on the road.
- **Home court in the playoffs.** margin2 has the playoffs' own home edge, and counts the strength gap again in playoff games.
- **Trades.** margin2's player ratings follow the player: a traded star joins his new team's expected lineup after his first game for it, instead of the team waiting weeks for its results to catch up. The other half of a trade is still open (next section).

## margin2: research ideas for later
The first four change margin2's forecasts, so each would need the research's checks again (tuning decides, validation confirms, 2024 on untouched) and a fresh reproduction test.
- **Players who left a team.** A player stays in his old team's expected lineup until he plays for someone else (or misses more than 40 games in a row). One who leaves in the summer still counts for his old team on opening night, and for longer if he's hurt and doesn't play for his new team. Dropping him sooner would stop a team that lost a starter from looking stronger than it is.
- **The cancelled 2013-04-16 game.** Pacers at Celtics, in Boston, was cancelled on the day and never played, so the games table doesn't have it. Before that day it was on the schedule, so the stakes simulation for the last weeks of 2012-13 should have played it out. Putting it back as an unplayed game would make the stakes inputs for those weeks right.
- **One random seed per season for the stakes simulation.** One random stream runs through every season in order, so a change to any old season's schedule (the game above, say) nudges every later season's stakes numbers. A seed per season would keep each season's numbers to itself.
- **More stakes simulations.** 2,000 per date leaves some random noise in the stakes inputs: changing only the seed moves them. More simulations would steady them, at the cost of run time.
- **margin2 in the season simulator.** Playoff and Cup odds use margin, because the simulators need a spread of margins and margin2 only has one for win chances. Giving it one would let the odds use margin2 if it wins the switch.

## margin2: known limits
- **Far-future forecasts are provisional.** Stakes and injuries v2 are built for the next game day, so a forecast weeks ahead moves as the days in between are played. Only today's games are locked, so the log isn't affected; the forecasts carry a "provisional" note instead.
- **Package versions.** margin2's numbers depend on scikit-learn's version, through the sit-chance models. `uv.lock` pins it. An upgrade during the head-to-head would change margin2 partway through its test, so don't; after any upgrade, re-run the acceptance tests (`NBA_ACCEPTANCE=1`).
- **The acceptance tests need the research folder.** They compare against reference files in `research/`, which git ignores, so on a fresh clone they skip and nothing re-checks margin2 against the research.

## Simulators
- **The full NBA tiebreaker list** for seeding (division leaders, record against playoff teams, and so on) instead of head-to-head, conference record and a draw.
- **Strength uncertainty that shrinks over the season.** One spread (2 points) is used from November to April; it could be larger early and smaller late.
- **Injuries in the season simulator.** Long-term absences (a star out for months) could carry into simulated future games.
- **Odds after a season or Cup is over.** From the end of the Finals until the new season's schedule is stored, `nba playoffs`, `nba cup` and the dashboard re-simulate the season that just ended, and the dashboard's next-day arrow points back to that season's first day. Once a Cup or a season is over, showing the real results would be better.

## Data
- **Vegas lines going forward.** The Odds API's free tier (you would sign up for a key) could log closing lines from now on, giving a real Vegas benchmark next season.
- **Regulation scores for Cup overtime games.** Line scores by quarter would make the Cup's total-points tiebreaker exact instead of estimated.
- **Postponed games (needs the owner's OK).** A postponed game left as "scheduled" at its old date blocks every model's locks for 3 days, because the freshness check thinks a recent score is missing. The rest input also counts it as played, so the next game can look like a back-to-back. This was there before margin2. The proposed rule: a game that isn't final, dated before the latest result, was postponed (margin2's fatigue input already reads it about this way). It changes the lock rule every model shares, so it waits for the owner. The automatic update's notice names such a game and the last day it blocks, but doesn't change the rule.
- **A lock window per game (needs the owner's OK).** The automatic update saves the whole day's slate in one run, an hour before the first tip, as a run by hand always has. So a 10:30 PM game is saved with a report from about 6:30 PM, four hours before it starts. Saving each game an hour before its own tip would give late games a fresher injury report, for a few more runs a day. It changes the lock rule every model shares, so it waits for the owner.
- **Injury rows under the wrong team (a step of its own, later).** The report reader sometimes files a player under the wrong team. Two causes: a team name carried down from the rows above, and a fallback that matches a name to a player from any team when the listed team has none by that name. About 43 phantom players reach 2026-27's margin2 expected-out lists and injury inputs. Fixing it means re-reading every report, which changes margin's verified history and the research reference files, so it should be done on its own and re-verified.
- **The season that just ended isn't downloaded again after July 1.** From July 1 `nba update` refreshes only the new season. So a game still "scheduled" at the last update before then stays that way: a Finals game with no update after it, or anything when the Finals run past July 1, as in 2021. `--rebuild` reads the same saved download, so it can't help. Proposed fix: also refresh the previous season, playoffs included, while it still has a scheduled game dated before today, or when the last update was before July 1. Until then, run `nba update` once after the Finals end.

## Automatic update
- **Backups (the owner said not now).** The database holds the only copy of the prediction log, and the job now writes to it every game day. A copy before each lock run, or one a day kept for a week, would protect the log from a damaged file.
- **A switch for the git guard.** Runs are skipped while src, config.yaml, pyproject.toml or uv.lock have uncommitted changes, or the project is off main. So working on main during the day blocks that evening's save. Running the job from a separate checkout of main, or a switch in config.yaml, would let the two get along.
- **Game times posted late.** A game still at the NBA's 12:00 AM ET placeholder on its own day counts as tipped, and that day's one 10 AM refresh is the only automatic download that can pick up its real time. A placeholder time could count as unknown instead, with another refresh in the afternoon.
- **The job's launchd state on the dashboard.** The dashboard's row reads the plist and the heartbeat, never launchctl. A job switched off in Login Items shows as "no check-in since ..." after 20 minutes, not by name. A launchctl check, cached for a minute, would name it.
- **Other systems.** The job uses launchd, so it needs macOS. A systemd timer on Linux, or Task Scheduler on Windows, could run the same entry point (`python -m nbaforecast.autorun_entry run`).

## Speed
- **Cache the feature table between runs.** `nba today` and `nba update` rebuild every input from scratch, about 40 seconds now. Saving the table, keyed on the same fingerprint of the input tables the dashboard already uses, would make a second run on the same data take seconds.

## Dashboard
- **A team page:** rating history, schedule, and odds over time.
- **The Cup panel during the group stage.** It shows "Simulating…" until every group game is final, because it only draws the knockout bracket. It could draw the group tables, or "N of 60 group games played", in the meantime.
- **A history of playoff and Cup odds,** for example a chart of title odds through the season.
