# nba-forecast

Forecasts NBA regular-season games, playoff series and NBA Cup games, and shows them in a local dashboard. It runs entirely on a Mac using free data: stats.nba.com (via [`nba_api`](https://github.com/swar/nba_api)) and the NBA's official injury reports.

![Dashboard: Nov 28, 2026, after all five games, with win chances, spreads, reasons, injuries, the forecasts saved before tip-off and their grades](docs/images/dashboard-tonight.png)

*Nov 28, 2026, after all five games (screenshot taken Dec 14, with results through Dec 13). The big numbers are the latest forecast. Three games had the margin model's forecast locked at 6:20 PM ET: each badge gives the forecast saved then, and the result is graded on it. The other two had tipped off by then, so they say `(not locked)`. Those forecasts came from the Phase 3 model, before the injury input was added, so Houston's badge says 72% under a card that shows 82%. See [How to read a game card](#how-to-read-a-game-card).*

## Start here

1. **Set up, once:** `uv sync && uv run nba update && uv run nba injuries --backfill`. It takes about an hour, most of it for the injury reports.
2. **Each day,** about an hour before the first game: `uv run nba update`. It downloads the new results and the injury report, then saves the day's forecasts. On a Mac, `uv run nba auto install` does this step for you, as long as the Mac is plugged in with the lid open at the time ([Running it every day](#running-it-every-day-macos)).
3. **See them:** `uv run nba dashboard` opens the dashboard in a browser tab (at `http://127.0.0.1:8000`, on this Mac only; Ctrl-C stops it).

`uv run nba --help` lists the commands in three groups: Every day, Check the data, Research. [Setup](#setup) and [Commands](#commands) have the details.

## How it was built

Built with Claude Code, Anthropic's AI coding tool.

I wrote the brief, set the goal and the testing standard, and approved each step.

Claude Code drafted the plan and wrote the code, the tests and these docs.

## Results

**Final test.** The 2024-25 to 2026-27 seasons were locked away from all model tuning and scored once, after the model was finished: 2,924 games, through Nov 27, 2026. Two Phase 6 Cup checks had already looked at most of these games (one used 2,729 of them), without changing the model. And 892 of them (2025-26 from Dec 23, 2025) were scored without injury reports. See notes 3 and 7 in [RESULTS](docs/RESULTS.md).

| Model | Picks right | Brier (lower is better) | Spread error |
|---|---|---|---|
| **Margin model** | **67.4%** | **0.206** | **11.2 pts** |
| Elo | 66.7% | 0.210 | 11.4 pts |
| Always pick the home team | 54.7% | 0.248 | — |
| Coin flip | — | 0.250 | — |

- **It beats Elo in every test season** and is well calibrated: games called at 70% went the favourite's way about 70% of the time, with an average gap of 1.2%.
- **For scale:** Vegas closing lines usually reach about 68–70%. There's no free source of past lines to compare directly (see [Data and terms](#data-and-terms)).

**Validation seasons, and the challenger.** The validation seasons (2019-20 to 2023-24, 6,276 games) were used to choose between model versions. They had the 2020 bubble, empty arenas and more parity, which is why they score lower than the test seasons. margin2 is a challenger model built after the plan (see [What it does](#what-it-does)).

| Validation seasons only | Picks right | Brier | Spread error |
|---|---|---|---|
| margin2 (the challenger) | 65.9% | 0.214 | 10.5 pts |
| Margin model (the main model) | 64.7% | 0.219 | 10.7 pts |
| Elo | 64.0% | 0.222 | 10.8 pts |
| Always pick the home team | 55.4% | 0.247 | — |

- **margin2 has never been backtested on 2024-25 or later,** so it has no final-test numbers. Its only test on unseen games is the live prediction log, which for margin2 starts in 2026-27. Don't set this table against the one above.
- **It takes over only by earning it live.** The agreed rule: once margin and margin2 have both been locked on at least 500 of the same games, and those games are graded, margin2 replaces margin as the main model if its Brier on them is lower. Otherwise it stays the challenger until an end-of-season look. The switch is a one-line edit of `config.yaml`; nothing switches automatically.

**Playoff and Cup simulators:**
- **Playoffs:** from a December 1 snapshot, the eventual champion had been given **24%** on average (2006–2018) and **17.5%** (2019–2023). An even split among 30 teams would give 3.3%.
- **Cup:** the knockout field and home teams worked out from group results match the NBA's real ones for all four Cups (2023–2026).

All results, including what was tested and dropped, are in [docs/RESULTS.md](docs/RESULTS.md).

## What it does

- **Game forecasts.** Each game gets a win chance, a spread, a projected score and the reasons in points, for example `HOU −11.9: +4.5 injuries, +3.1 strength, +2.3 rest, +1.4 home`.
  - The margin model is a ridge regression on readable inputs:
    - opponent-adjusted strength
    - Elo
    - recent form
    - back-to-backs and rest
    - missing players from the official injury report, valued by PIE above replacement
  - Forecasts are saved before tip-off and never edited, so the live record is honest.
- **A challenger, margin2.** A second game model, whose forecasts are locked next to the margin model's.
  - It rates each team from its players and tonight's expected lineup, so a traded star counts for his new team as soon as he has played one game for it.
  - It gives every player a learned chance of sitting tonight, Questionable ones included.
  - It adds the schedule and the stakes: a road team in Denver, tired legs after an overtime game, a locked-in 2 seed resting starters in the last week.
  - A second stage blends that forecast with Elo and three quicker ratings, and trusts the first forecast a little less in the first 30 games of a season.
  - **Head to head:** `nba log` scores margin and margin2 on the games both locked before tip-off, in the same run. That record decides the switch. The dashboard's prediction log gives the same numbers in plain words: a bar toward the 500 shared games, what a Brier score is, and each day left out because the two models saved in different runs. Two saves are the same run when they're within 15 minutes of each other, or both inside one automatic run's start and end in `data/auto/runs.jsonl` (for example Dec 13, 2026: margin2 saved 42 minutes after margin because the Mac slept, but in the same run, so those 4 games count).
- **Playoff odds.** 10,000 simulated seasons: the rest of the regular season, the play-in, then best-of-seven series in the 2-2-1-1-1 format. The output is each team's chance to make the playoffs, reach each round and win the title. Playoff and Cup odds use the margin model, because margin2 has no spread of margins to simulate with.
- **NBA Cup.** Group standings under the Cup's own tiebreakers (an overtime game counts as 0 point differential), the knockout field, and each team's chance through to the final.
  - During the group stage the dashboard counts the group games played. Once the field is set, its bracket gives each quarterfinal's chances, the likeliest semifinals and the likeliest champion.
  - Once a knockout game is played, it shows the game's real score, and once the final is played it leads with the champion (in 2026, Boston, 94–84 over San Antonio at Hinkle Fieldhouse).
  - The simulator plays every knockout game itself, so from then on the odds table keeps the odds from before the knockouts, with how far each team got next to them.

| The Cup bracket and model health | On a phone |
|---|---|
| ![NBA Cup: Boston the champion, the bracket with every knockout score, and each team's odds from before the knockouts next to how far it got; then model health: calibration and rolling Brier charts, validation scores, the final test and margin2's validation](docs/images/dashboard-cup-health.png) | ![The dashboard at phone width: Nov 28, 2026, down to Chicago's locked and graded card](docs/images/dashboard-phone.png) |

*Both taken Dec 14, 2026, with results through Dec 13. The Cup is over, so its panel leads with the champion and the real scores, and the odds table keeps the odds from before the knockouts. The phone shows the same day as the screenshot above: Chicago's badge gives its saved 69%, under a card that shows 65%.*

## How to read a game card

Each card on the dashboard is one game. `nba today` prints the same forecasts as a table. Above the cards, **How it works** says in five lines what each model is, what a locked forecast is and how the switch is decided (open on a computer; on a phone or tablet, tap it to open).

- **Win chance:** each team's chance to win. The favourite's is in colour, and the bar shows the split. Two short lines under each team's name: `rating 1614 · home` gives its Elo rating, `home` for the home team and `B2B` on the second night of a back-to-back (both can show); `Elo says 61% · margin2 84%` gives Elo's chance and margin2's.
- **Tag:** in the top corner, only when it tells something: `TOSS-UP` when the favourite is under 55%, the Cup stage (`CUP · KNOCKOUT`), `PLAYOFFS` or `PLAY-IN`. Any other game has none.
- **Spread:** how many points the favourite is predicted to win by: `Spread HOU −11.9`.
- **Projected score:** away team first, like the final score, rounded so a favourite is never shown tied: `Proj PHI 107–119 HOU`.
- **Reasons:** after `Why HOU:`, the biggest parts of the spread, in points from that team's side, for example `+4.5 injuries`. Green helps it; red works against it. margin2's fold-out gives margin2's own reasons, from its own favourite's side, which can be the other team.
- **Who's out:** regulars listed Out or Doubtful on the injury report, and the points each one costs his team. margin2's fold-out ("expected out") lists the players it rates at least 50% likely to sit.
- **The locked badge:** `● locked before tip-off, 6:20 PM ET` means a forecast for this game was saved to the prediction log at that time, before the game, and is never edited. When the card's numbers have changed since, the badge adds the saved ones. Houston's card for Nov 28, 2026 shows 82%, but its badge reads `● locked before tip-off, 6:20 PM ET: HOU 72% · HOU −7.5 (the numbers above are the latest forecast)`. That forecast was made by the Phase 3 model, before the injury input was added (RESULTS note 5), so here the gap comes from the newer model. A game graded on the automatic update's backup, because its regular save is missing, reads `● backup saved before tip-off, 12:01 PM ET` instead.
- **Finished games** are graded on the saved forecast: `✓ hit` or `✗ miss`. A game with no saved forecast says `(not locked)` and isn't graded. margin2's fold-out grades margin2's own saved forecast, and `nba today --date` grades a past day the same way.

The scores above the cards and in the prediction log (Brier, spread error, calibration gap) are explained in the [RESULTS glossary](docs/RESULTS.md#what-the-scores-mean). Until 100 locked forecasts are graded, the live record above the cards says so: `13 graded so far: too few to judge`.

## Setup

Requires [uv](https://docs.astral.sh/uv/), which installs the right Python automatically.

```bash
uv sync
uv run nba update              # first run downloads 2004-05 to today: ~135 requests, about 4 minutes
uv run nba injuries --backfill # every injury report since 2019-20, about an hour the first time; margin2's sit chances and the injury backtests are built from them
uv run nba auto install        # optional, macOS: save each day's forecasts automatically (see below)
uv run nba dashboard           # opens http://127.0.0.1:8000 (this Mac only); runs until Ctrl-C
```

## Commands

Put `uv run` in front of each one, for example `uv run nba today`, or make a plain `nba` work with the one-time link under the table. The first four are the ones used most.

| Command | What it does |
|---|---|
| `nba update` | Downloads anything new, runs the data checks, fetches the newest injury report, and locks today's forecasts from every model (while the automatic update is on: only inside its window, or with `--save-now`) |
| `nba today` | Today's games: pick, win chance (and Elo's and margin2's), spread, projected score, reasons, who's out. Like `nba update`, it also saves today's forecasts for games that haven't tipped off, unless the automatic update is on (then it only shows them). `--date` shows another day but still saves today's. `--model margin2` shows margin2's picks, reasons and expected-out lists. In a window under 120 columns (a Terminal window opens 80 wide) the reasons are listed under the table, one line per game |
| `nba dashboard` | The dashboard (titled Courtside) in a browser tab |
| `nba log` | How the forecasts locked before tip-off have done (`--model elo` or `--model margin2`). For margin and margin2 it adds their head-to-head on the games both locked, and where the switch rule stands. A game graded on the automatic update's backup is marked `(backup)`, and backups get a head-to-head line of their own, outside the switch rule |
| `nba playoffs` | Odds to make the playoffs, reach each round and win the title (`--backtest` scores the simulator on past seasons) |
| `nba cup` | NBA Cup group standings, the knockout field and each team's odds (`--backtest` replays the 2023–2025 Cups; 2024 and 2025 are test seasons: see note 3 in RESULTS) |
| `nba auto install`, `nba auto status`, `nba auto remove` | The automatic update (macOS): turn it on, see what it did today and will do next, turn it off. `nba auto run --dry-run` shows what a check would decide now (`--at 2026-12-04T23:00:00Z` for another moment; a time with no zone is read as UTC, and the dry run says so). `nba auto install` stops unless this folder is on `main` with its code committed (the job would skip every run otherwise); `--force` installs anyway |
| `nba status`, `nba check`, `nba games LAL` | What's stored (`Left`: games not played yet) and when it was last downloaded, in this Mac's time; the data checks, this season's issues first and one line for each older season (`--all` lists every issue); and a team's recent games to compare with nba.com |
| `nba injuries` | Fetches the newest official injury report (`--backfill` for every report since 2019-20) |
| `nba odds FILE.csv` | Imports Vegas lines you downloaded yourself, as a backtest benchmark |
| `nba backtest` | Scores the margin model (or `--model elo`, `--model margin2`) against benchmarks, runs the no-peeking check, saves a calibration chart, logs the run. margin2 takes seasons up to 2023-24 only and refuses `--final-test` |
| `nba inputs` | Adds the margin model's inputs one at a time and shows what each contributed, plus the injury report vs hindsight comparison |
| `nba tune` | Searches Elo settings on the tuning seasons |

The automatic update's notices and some messages print a plain `nba ...` command. To make those work as typed, run `mkdir -p ~/.local/bin && ln -s "$PWD/.venv/bin/nba" ~/.local/bin/nba` once from the project folder (`~/.local/bin` must be on your PATH). That runs the project's own environment, with the package versions `uv.lock` pins; `uv tool install` would build a separate one.

**Run times.** `nba update` and `nba today` take about 40 seconds and up to about 1.9 GB of memory, against about 10 seconds and 0.9 GB before margin2. Elo and margin are locked about 9 seconds in; margin2 is locked when its own build finishes, in the same run, and if it fails the other two are locked all the same. On the dashboard, margin2's numbers fill in about 30–50 seconds after new data, and nothing else waits for them. `nba backtest --model margin2` takes 3–4 minutes.

## Running it every day (macOS)

`uv run nba auto install` sets up a launchd job that saves each day's forecasts before tip-off, with nobody at the Mac. The models, the lock rule and the prediction log are the same as for a run by hand; the job only adds the backup save below.

- **When it runs.** launchd starts a check every 15 minutes. A check reads the schedule from the database and almost always just waits. An hour before the first game of the day that still needs saving (never before 8 AM Eastern), it runs what `nba update` does: download, data checks, the injury report, then the models, saving every game of the day that hasn't tipped off.
- **The injury report.** It saves once a report published in the last hour is in. If none is, it tries again 15 minutes later, and at its last chance before tip-off it saves anyway and says so.
- **A backup save.** Earlier on a game day, from 12 PM Eastern (or 4 hours before an earlier first game, never before 8 AM), it also saves every game still to play, to a table of its own. That backup is saved before tip-off too, and it counts only for a game that tipped with no regular save (the Mac asleep at the time, most often): `nba log` marks such a game `(backup)`. Backups never count toward the switch rule. The backup has 2 tries of its own and sends no notice, even when the git guard skips it. On its first day, Dec 20, 2026, the lock run saved after the first tip, and the backup kept the 2 games it lost graded for every model. `auto.backup: false` in `config.yaml` turns it off, and `auto.backup_hour_et` moves its hour ([The backup save](docs/walkthroughs/automatic-update.md#the-backup-save)).
- **Limits.** At most 4 tries a day (the backup's 2 aside), at least 10 minutes apart. The day's tries end early at midnight Eastern, when a recent game has no final score, or when a second run fails its data checks, finds the download wrong or crashes.
- **Days without games.** When today has nothing left to save (no games, every game saved or started, or only games at the NBA's 12:00 AM placeholder time) and tomorrow has no game stored, it downloads once from 10 AM Eastern, unless something was downloaded since midnight, so a game added to the schedule (an NBA Cup knockout game, say) isn't missed. The day before a game day it doesn't: that day's own run downloads. So a game added to an off day just before a game day is stored only by the run of the game day before it; if that run didn't happen (the job was off, say), run `nba update` on the off day. In the offseason it downloads once a week.
- **Only committed code.** A run starts only when `src`, `config.yaml`, `pyproject.toml` and `uv.lock` are committed on `main`, so a half-edited file never makes a saved forecast.
- **Quiet unless something needs a look.** A macOS notification appears, at most once a day for each kind, when the day's forecasts still aren't saved after two tries (or after one, when the next try would come too late for a game), when a missing final score or uncommitted code blocks saving, when a save had no current injury report or margin2 missed games, or when the job can't run. `nba auto status` shows the day in full, each model's saves and the backup included; `nba status`, `nba today` and the dashboard's sidebar show one line. That line is amber on a day like Dec 13, 2026, when margin2 saved only 4 of 6 games, after 2 had tipped, and too late for the head-to-head, and on a day with games graded on the backup. Everything it writes is in `data/auto/`: leave that folder in place while the job is on.
- **Manual commands while it's on.** `nba today` shows the forecasts but doesn't save them: it says when the job will, or, when the job may not (no check lately, a failed check, uncommitted code, its tries over for the day), why and which command saves now. `nba update` saves only inside the job's window, or at once with `--save-now`. `nba auto remove` turns the job off, and both commands save as before.
- **One job per Mac.** It runs the copy of the project it was installed from. In any other copy (a second checkout, say), `nba status` and `nba auto status` name the copy it runs and say nothing needs doing, and the dashboard's row says `in another folder`. `nba auto install` stops there unless that copy is on `main` with its code committed (with `--force` it would move the one job to that copy), and `nba auto remove` there would turn the job off.
- **The Mac has to be awake.** A check that finds the window opening within 17 minutes keeps the Mac from idle sleep until it opens, but it can't keep a closed laptop awake, and no check runs while the Mac sleeps. So keep it plugged in, with the lid open, from when the window opens until the first tip, and awake for a few minutes after the backup's start (12 PM Eastern on most days), which no check stays awake for ([Keep the Mac awake](docs/walkthroughs/automatic-update.md#keep-the-mac-awake)). A Mac asleep through the whole window saves nothing for the games that tipped off meanwhile: they're graded on the backup if it ran (on Dec 17, 2026, a noon backup would have kept all 3 games). The rest are saved from an hour before the next game still to tip, at once if that hour has already begun.

On install, macOS may ask to allow a background item (it can show as python3.12), and notifications come from Script Editor: allow them once, and `nba auto notify-test` sends one. [docs/walkthroughs/automatic-update.md](docs/walkthroughs/automatic-update.md) goes through real days, failures included.

**Without it** (or on another computer), run `nba update` once a day, about an hour before the first game. Each game's forecast is saved once, by the first run before it starts, so that run should have the day's injury report; a run after midnight Eastern can save the day's forecasts before those reports are out. Running it while games are on is safe: a game still being played stays scheduled until it's over. If last night's late game is still on after midnight, a run saves nothing until it ends.

## How the forecasts stay honest

- **No peeking.** A forecast only uses results from earlier dates.
  - Every input is built one date at a time, and each forecast records the last date it used.
  - The tests scramble future results and check that no earlier forecast moves, and a deliberately cheating model in the tests gets caught.
  - A no-peeking check runs on real data with every `nba backtest`: the future is scrambled after two cutoffs (for margin2, every result from each cutoff on is deleted and margin2 rebuilt).
- **Locked test seasons.** 2024-25 to 2026-27 were refused by `nba backtest` until the one-time `--final-test` at the end. margin2 is never backtested on them: its test is the live prediction log.
- **Decisions made on the tuning seasons.** Every input and setting was kept only if it improved the tuning seasons (2005–2018 for Elo; 2006–2018 for the margin model, whose first season only trains it). Validation (2019–2023) was shown alongside and used to choose between model versions.
- **Experiment log.** Every `nba backtest` run is appended to [`reports/experiments.csv`](reports/experiments.csv), and so is the result each `nba tune` and `nba inputs` run chose (their full tables are in `reports/`). The season and Cup simulator backtests save their own tables.
- **Injuries without hindsight.** Forecasts use only the injury report published 30+ minutes before tip-off. Using who actually sat would have overstated the gain by about a third (0.0026 against 0.0020), so about a quarter of the gain it shows isn't real; that was measured.
- **Prediction log.** Forecasts are saved before tip-off, never edited, and graded once the game ends.
  - The automatic update also saves a backup earlier on each game day, before tip-off too and never edited. It is graded only for a game whose regular save is missing, so which one counts depends only on which saves exist, never on a result.
  - Backups never count toward the switch rule: `nba log` and the dashboard compare them apart, on a line of their own.

## How the data stays trustworthy

- **Polite downloading.** At most one new request every 1.5 seconds, slower retries on errors, and every response saved so nothing is downloaded twice.
- **Safe to re-run.** Each season is rebuilt and swapped in as a whole, in one transaction.
- **Data checks after every update:**
  - one home and one away team per game
  - scores match team totals and player points
  - each season has the right number of games (including the short 2011-12, 2019-20 and 2020-21 seasons)
  - each Cup has 67 games
  - every venue is known

## Project layout

```text
src/nbaforecast/
├── data/        # downloading, storage, data checks, injury reports, Vegas import, arenas and conferences
├── features/    # team strength, rest and travel, player availability, all built one date at a time;
│                # margin2's: player_ratings.py, availability_v2.py, schedule_stakes.py, ensemble_components.py
├── models/      # elo.py, margin.py, margin2.py (the challenger), stack.py (its ensemble stack)
├── sim/         # season.py (season, play-in, playoffs), cup.py (NBA Cup)
├── eval/        # backtests, metrics, calibration charts, input experiments, simulator backtests
├── dashboard/   # FastAPI server and one plain HTML/CSS/JS page
├── forecast.py  # today's forecasts, the prediction log, playoff and Cup odds
├── autorun.py         # the automatic update: when to run (decide), one try, one check, its notices
├── autorun_entry.py   # what launchd starts: the heartbeat, then the check (standard library only)
├── autorun_status.py  # `nba auto status`, and its line in `nba status`, `nba today` and the dashboard
├── launchd.py         # `nba auto install` and `remove`: the plist and launchctl
└── cli.py       # the `nba` command
docs/            # RESULTS.md and a plain-English walkthrough of each phase, plus margin2's and the automatic update's
reports/         # experiment log, backtest tables, calibration charts
tests/           # model math, no-peeking checks, tiebreakers, parsers, dashboard, margin2, the automatic update, the docs' commands
```

## Docs

- **[docs/RESULTS.md](docs/RESULTS.md):** every result, and what was tried and dropped.
- **[docs/walkthroughs/](docs/walkthroughs/):** what each phase built and found, in plain English, [how margin2 came about](docs/walkthroughs/phase-8-margin2.md) and [how the automatic update decides](docs/walkthroughs/automatic-update.md). Read RESULTS first, then phases 1 to 8 in order, then the automatic update; each phase's walkthrough keeps the numbers of its time.
- **[PLAN.md](PLAN.md):** the plan this was built from.
- **[BACKLOG.md](BACKLOG.md):** ideas for later.

## Data and terms

- **Stays on your machine.** Raw data and the database (`data/`, gitignored) are not redistributed.
- **Sources:** stats.nba.com and the NBA's public injury reports (official.nba.com), for personal, non-commercial use.
- **Vegas lines:** there's no free, terms-clean source of historical lines, so the benchmarks are always-home and Elo unless you import a lines file yourself with `nba odds`.
- **Basketball-Reference** is not used as a data source; its terms prohibit using its data for prediction models.

## Tests

```bash
uv run pytest
```

859 tests, about 100 seconds (measured at low priority on one thread). They use small hand-made examples, a fake stats.nba.com and a simulated league, so they never touch the network. The automatic update's tests use a fake launchctl, a fake clock and fake child runs: no test installs a job, shows a notification or starts a download. The 44 dashboard page tests run the page's JavaScript in [Node](https://nodejs.org/), and skip if it isn't installed.

Three more tests are opt-in. They rebuild margin2 from the real database, through a read-only connection, and check that it matches the research forecasts and that the margin model's forecasts haven't moved. They take a minute or two, and they compare against the reference files in the git-ignored `research/` folder, so they skip without it:

```bash
NBA_ACCEPTANCE=1 uv run pytest tests/test_margin2_acceptance.py
```

## Dependencies

`uv.lock` pins every package version. margin2's numbers depend on scikit-learn's version (the sit-chance models in its injury input), so don't upgrade packages while the head-to-head is running, and re-run the acceptance tests after any upgrade.
