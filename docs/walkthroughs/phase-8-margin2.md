# After the plan: margin2, the challenger

Why there's a second game model, the four ideas inside it, how it was tested, and how it could take over from the margin model.

## Try it

```bash
uv run nba today                      # margin2's chance sits next to Elo's for every pick
uv run nba today --model margin2      # margin2's own picks, reasons and expected-out lists
uv run nba log                        # margin vs margin2 on the games both locked, and the switch rule
uv run nba backtest --model margin2   # validation seasons by default (any season up to 2023-24), no-peeking check, 3-4 minutes
uv run nba dashboard                  # every game card gets a "margin2's view" fold-out
uv run pytest                         # 353 tests, under a minute, no network needed
```

## Why it exists

The plan was finished in Phase 7. After that, the owner asked a team of AI agents to improve the game model, and to stray from the traditional methods if that's what it took.

- **Ten ideas were tried,** each scored by one shared rulebook on the same games.
- **A diagnostic ran alongside.** The margin model's misses turned out to be mostly game-to-game noise, and the biggest lever left was knowing who plays.
- **Skeptics checked every claimed gain:** a leak audit for each, and for all but one an independent re-run asking whether the gain was luck. Player ratings got the leak audit only, because the lead agent had already re-run its numbers. The final combination got both.
- **Five ideas survived, and four made the final cut** when they were combined. The combination, ported into the product, is margin2.

margin2 is a challenger, not a replacement. margin stays the main model unless margin2 earns its place in the live prediction log.

## The results (validation seasons only)

**2019-20 to 2023-24 (6,276 games).** margin2, Elo and always home are from `nba backtest --model margin2` on the real database; the margin model is from `nba backtest` on the same games:

| Model | Picks right | Brier | Spread error |
|---|---|---|---|
| **margin2** | **65.9%** | **0.214** | **10.5 pts** |
| Margin model | 64.7% | 0.219 | 10.7 pts |
| Elo | 64.0% | 0.222 | 10.8 pts |
| Always home | 55.4% | 0.247 | — |

- **Better than margin in all five seasons.** The research put the gain at 0.00511 Brier (95% interval 0.00320 to 0.00685).
- **On the tuning seasons** (2006-07 to 2018-19, 16,830 games): 67.1% → 68.2%, better in 12 of 13 seasons.
- **Calibration gap: 1.1%**, the same as margin's.
- **Never backtested on 2024-25 or later.** The final test was spent before margin2 existed, so its real test is the live log.

Per-season numbers and what was dropped are in [RESULTS.md](../RESULTS.md).

## The four ideas

In the order forward selection added them on the tuning seasons. (Forward selection: rank the ideas by how much each helped on its own, then add them one at a time, keeping each only if it still lowered the tuning Brier by at least 0.0001.) Points quoted below use the weights fit for 2023-24 (on the six seasons before it), from game 30 of a season on.

### 1. Player ratings (`features/player_ratings.py`)
Team strength built from the players up, instead of from team results.
- **Every player gets a rating** in points per 48 minutes, from each game's margin and who was on the floor. Old games fade: one two years old counts half.
- **A team's strength tonight** adds up its expected lineup: rating × expected minutes ÷ 48. A star rated +6 who should play 36 minutes adds 4.5 points to his team's rating.
- **Trades count at once.** A traded star joins his new team's lineup the first time he plays for it, so its rating jumps after one game instead of creeping up over weeks of results.
- **The injury report shapes the lineup.** A player listed Out or Doubtful 30+ minutes before tip-off gets 0 minutes. One who sat after being listed Out or Doubtful is expected back once he's no longer listed Out or Doubtful (moving to Questionable counts).

### 2. The ensemble stack (`models/stack.py`)
A second opinion on top of the first forecast (the margin model rebuilt with the new inputs).
- **It blends that forecast with quicker opinions:** Elo, two player ratings (box-score production per minute and plus-minus per minute of the players a team has used lately), a fast margin rating that remembers about 14 games, and home court.
- **It trusts the first forecast less early in a season,** when season-long ratings rest on a few games. In the 2023-24 weights it kept 81% of the first forecast's margin on opening night and 96% from game 30 on, leaning on the box-score ratings meanwhile.
- **Example:** in the first weeks, a team that rebuilt its bench over the summer is judged more by the players it is actually using than by last season's results.
- **Its weights for a season** are fit on how the first forecast really did, game by game, in the six seasons before.

### 3. Injuries v2 (`features/availability_v2.py`)
The old injury input counted only regulars listed Out or Doubtful. This one looks at everyone who might be missing: every player who has played for the team this season, plus anyone listed for it tonight or in the last 10 days.
- **Value:** his PIE per 48 minutes above a replacement level, times the share of the 48 minutes he usually plays. (PIE is the NBA's Player Impact Estimate: a player's share of the box-score production in a game.) A star at 0.18 PIE per 48 who plays 36 minutes is worth about 0.08; a bench player at 0.09 and 12 minutes, 0.005.
- **A learned chance he sits,** fit on earlier seasons only. From 2020-21 on it reads tonight's report status (Out, Doubtful, Questionable, Probable or Available), his status before the previous game, games missed in a row and recent minutes. Before the report archive starts, it uses playing patterns alone. 2019-20, the first report season, has no earlier one to learn from, so it uses a simple rule: Out or Doubtful sits, and so does a player who has plainly gone (not listed, out 3 or more games in a row, and not on a report for more than 10 days).
- **Tonight's cost** is value × chance. The 0.08 star listed Out costs about 2.5 points here. Part of his absence also shows under "players", because the expected lineup already leaves him out.
- **Absences already in the results.** A star who missed half the season has already dragged his team's record down. Two more inputs measure that, over the season and over the last 10 games, so his absence isn't counted twice and his team gets credit when he comes back.

### 4. Schedule and stakes (`features/schedule_stakes.py`)
From the published schedule and earlier results only:
- **Altitude.** A game in Denver or Salt Lake City is worth about 1.6 points to the home team. Denver or Utah on the road is about 0.6 points weaker than its rating says, since the rating includes a thin-air edge they don't have away from home.
- **Tired legs.** Each overtime period in the previous 4 days costs about 0.9 points. Games in the previous 8 days count too, though barely.
- **The playoffs' own home edge,** about 2.3 points on top of home court.
- **Stakes, in the last 30 days of the regular season.** Before each date, the rest of the season is played out 2,000 times from the standings so far. A team locked into its place, like a 2 seed that can rest its starters in the last week, is worth about 2.8 points to its opponent. If that 2 seed visits a team that makes the play-in only with a win tonight, it's about 6 points for the home team in all.

**Reasons.** Every margin2 forecast splits into parts that add up to its margin, labelled home (or road), players, form, elo, rest, injuries, stakes, altitude, fatigue and playoffs.

**Season priors** (a preseason rating from who returned, left and arrived) was verified too, but dropped. It was tried after player ratings, the stack and injuries v2, and improved the tuning Brier by only 0.000085, under the 0.0001 bar.

## How it was tested

**The rulebook:** the tuning seasons (2006-07 to 2018-19) decide, the validation seasons (2019-20 to 2023-24) confirm, and 2024-25 on is never touched. Each idea's settings were picked on tuning, and its validation number had to agree.

**The leak checks,** all passed:
- **Truncation, with a positive control.** Delete every result from a cutoff on and rebuild. Nothing on or before the cutoff may move, and most later forecasts must move, which proves the check can see a change.
- **Shuffled futures.** Scramble every later result; no earlier forecast may move.
- **Deleted postseason rows.** Drop a season's playoffs; that season's regular-season forecasts may not move.
- **Poisoned hindsight column.** Fill the "who actually sat" column with huge random numbers on every game it can't train on (the season being forecast and every unplayed game); no forecast may move. Poisoning the games it does train on moves every forecast fit on them, so the check can see a change.
- **Report timing.** Add fake injury reports published after the deadline, listing everyone who played as Out; no forecast may move.

**One disclosed use of the future:** the rest of the regular-season schedule, which is published in advance. Future results and the postseason schedule are never used.

## How the port was checked

- **It reproduces the research.** The product's margin2 matches the research's 23,106 walk-forward forecasts (each made only from games before it) within about 1e-13, which is rounding error.
- **Production didn't move.** Elo's and margin's forecasts are bit-identical to before the port.
- **Independent reviewers** (separate agents) re-ran the reproduction, audited for leaks, tried to break the commands, and checked the dashboard in a real browser at desktop and phone width. The last small page changes (the provisional note and keeping both chances on one line) were tested in Node only.
- **On the real database,** `nba backtest --model margin2` passed its own no-peeking check at two cutoffs: 0 of 19,069 and 0 of 21,084 earlier forecasts changed.

## What changed in the commands and dashboard

- **`nba update` and `nba today` lock every model** (while the automatic update is on, its job does the locking, and `nba update` saves only inside the job's window or with `--save-now`; see automatic-update.md), under the same rule: today's untipped games, fresh data only, insert-only. Elo and margin are locked first. If margin2 fails, a yellow "margin2 skipped: <reason>" is printed and the other two are locked all the same. A game with a missing margin2 input is left out and named in a note, instead of costing margin2 the whole day. When `nba update` saves nothing, it now says why: a recent score still missing, no games today, every game already tipped off, or every game left already locked.
- **`nba today`** shows margin2's chance for the same pick in its own column. `--model margin2` shows its picks, reasons and "expected out" lists: each player's expected missing value tonight, in points, before margin2's correction for absences already in his team's results. For a day after the next game day, a yellow note says margin2's numbers are provisional.
- **`nba log`** adds the head-to-head (Brier for each model on the games both locked and graded, and the difference ± its standard error, roughly how far luck alone could move it) and where the switch rule stands.
- **`nba backtest --model margin2`** takes seasons up to 2023-24 only, refuses `--final-test`, and runs the truncation check at two cutoffs.
- **Loading `config.yaml`** refuses an unknown `main_model`, and `main_model: margin2` while margin2 is turned off.
- **The dashboard:**
  - margin2's chance on every game card, and a "margin2's view" fold-out with its spread, reasons, expected-out lists and notes (including the provisional one)
  - a challenger chip and status: computing, ready, off or failed
  - a challenger card in Model health, on 2019-20 to 2023-24
  - the head-to-head and switch-rule lines in the prediction log
    - *Changed in Dec 2026:* the same numbers now come with plain words: a bar toward the 500 shared games, what a Brier score is, each day left out because the two models saved in different runs (with which saved later and by how much), and the games only one model saved.
  - a note that playoff and Cup odds use the margin model, because margin2 has no spread of margins to simulate with
- **After a manual switch,** the labels follow the roles: margin2 leads and margin becomes the challenger.

## The switch rule

Agreed on Nov 29, 2026: margin2 replaces margin as `main_model` once both models have been locked on at least 500 of the same games and those games are graded, provided margin2's Brier on those shared games is lower. Otherwise margin2 stays the challenger, and the comparison is looked at again at the end of the season.

- **Decided once,** on the first 500 shared graded games in date order. Later games are shown for the end-of-season look but don't change the verdict.
- **Recomputed each time.** Nothing is stored, so a verdict already shown can still shift if one of the first 500 games leaves the schedule, or an earlier shared game (a postponed one, say) is graded late. A game dated after the 500th never changes it, whenever it's graded.
- **Same run only:** both forecasts locked within 15 minutes of each other, so neither knew a newer injury report.
  - *Changed in Dec 2026:* also the same run when both lock times fall inside one automatic run's start and end in `data/auto/runs.jsonl`. One run downloads once and reads one injury report, and holds the run lock, so nothing else saves in between, however long the Mac sleeps in it. On the data as of Dec 19, 2026 that added 16 games (Dec 13 and Dec 18): 35 shared games became 51. The run records are this Mac's own (git ignores `data/`), so a copy without them pairs by the 15 minutes only.
- **A game no longer on the schedule doesn't count.**
- **Regular saves only.** *Changed in Dec 2026:* the automatic update also saves a backup earlier on each game day, graded only for a game whose regular save is missing. Backups never count toward the rule: `nba log` and the dashboard compare backup pairs apart, on a line of their own, and never pair a regular save with a backup.
- **The switch is a manual edit** of `main_model` in `config.yaml`. Nothing switches automatically.

## Costs

- **`nba update` and `nba today`:** about 40 seconds and up to 1.9 GB, against about 10 seconds and 0.9 GB before. Elo and margin are locked about 9 seconds in; margin2 when its build finishes.
- **The dashboard:** margin2's numbers fill in about 30–50 seconds after new data. Nothing else on the page waits for them.
- **`nba backtest --model margin2`:** 3–4 minutes (176 seconds and 1.95 GB on the last run).
- **The test suite:** 50–55 seconds at low priority on one thread, plus a minute or two for the three opt-in acceptance tests.

## Limitations

- **Far-future forecasts are provisional.** Stakes and injuries v2 are made for the next game day, so a game weeks away moves as the days in between are played. Only today's games are ever locked.
- **Playoff and Cup odds still use margin.** Putting margin2 in the simulators would need a spread of margins it doesn't have.
- **Postponed games.** A game left as "scheduled" at its old date blocks every model's locks for 3 days, and the rest input counts it as played. This was there before margin2; the fix changes the shared lock rule, so it waits for the owner's OK.
- **Wrong-team injury rows.** On report pages without a header row, the reader can take "Not With Team" in the Reason column for the header, lose the lines above it, and file the rows below under the previous team, game and date; a name matched to a player on any team then gives them a real player id. In 2026-27 that put two Golden State players into 43 entries of other teams' expected-out lists (none in a locked game), and it dropped six Out players from the report the Dec 1 UTA @ GSW forecasts were locked on. Fixing it means re-reading the reports, which would change margin's verified history and the research reference files, so it's a separate step for later.
- **Package versions matter.** margin2's numbers depend on scikit-learn's version. `uv.lock` is the pin: don't upgrade during the head-to-head, and re-run the acceptance tests after any upgrade.
- **The acceptance tests need the research folder,** which git ignores, so a fresh clone skips them.
- **Validation flatters it a little.** Ideas had to hold up on validation to be kept, which is one more reason the live log decides.

Research ideas for later are in [BACKLOG.md](../../BACKLOG.md).
