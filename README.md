# nba-forecast

Predicts NBA regular-season games, playoff series and NBA Cup games. Runs entirely on a Mac using free data from stats.nba.com (via [`nba_api`](https://github.com/swar/nba_api)).

> Status: **Phase 6 of 8 done: NBA Cup simulator.** Dashboard polish and the one-time final test come next. See [PLAN.md](PLAN.md) for the full plan and [docs/walkthroughs/](docs/walkthroughs/) for a plain-English tour of each phase.

## Results so far

Validation seasons (2019-20 to 2023-24, 6,276 games, never used for tuning):

| Model | Picks right | Brier (lower is better) | Spread error |
|---|---|---|---|
| **Margin model** | **64.7%** | **0.219** | **10.7 pts** |
| Elo | 64.0% | 0.222 | 10.8 pts |
| Always pick the home team | 55.4% | 0.247 | — |
| Coin flip | — | 0.250 | — |

The margin model predicts the final score margin from readable parts in points (home court, opponent-adjusted strength, Elo, recent form, back-to-backs, and missing players from the NBA's official injury report) and beats Elo in every validation season. Injuries use only the report published 30+ minutes before tip-off; using who actually sat instead would have overstated the gain by about a quarter. Calibration is within about 1% on average: games called at 70% go the favorite's way about 70% of the time. The 2024-25 to 2026-27 seasons are locked as the final test.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (it installs the right Python automatically).

```bash
uv sync
uv run nba update      # first run downloads 2004-05 to today: ~150 requests, about 15 minutes
```

## Commands

| Command | What it does |
|---|---|
| `uv run nba update` | Downloads anything new, stores it in `data/nba.sqlite`, and runs the data checks |
| `uv run nba update --rebuild` | Reprocesses every season from saved responses (no re-downloading) |
| `uv run nba status` | Games stored per season: regular season, play-in, playoffs, Cup, neutral-site |
| `uv run nba check` | Runs the data checks on their own |
| `uv run nba games LAL --last 10` | A team's recent games, to compare against nba.com |
| `uv run nba today` | Today's games: pick, win chance, spread, projected score and the reasons. Saves forecasts to the prediction log before tip-off |
| `uv run nba backtest` | Scores the margin model (or `--model elo`) on past seasons against benchmarks, runs the no-peeking check, saves a calibration chart, logs the run |
| `uv run nba inputs` | Adds the margin model's inputs one at a time and shows what each contributed, plus the injury report vs hindsight comparison |
| `uv run nba playoffs` | Simulates the rest of the season, the play-in and the playoffs 10,000 times: each team's odds to make the playoffs, reach each round and win the title (`--backtest` scores the simulator on past seasons) |
| `uv run nba cup` | NBA Cup group standings under the Cup's rules (overtime counts as 0 differential), the knockout field, and each team's odds (`--backtest` replays the 2023-2025 Cups) |
| `uv run nba injuries` | Fetches the newest official injury report (`--backfill` for every report since 2019-20) |
| `uv run nba odds FILE.csv` | Imports Vegas lines you downloaded yourself, as a backtest benchmark |
| `uv run nba tune` | Searches Elo settings on the tuning seasons (2005-2018) |
| `uv run nba log` | How the forecasts saved before tip-off have done |
| `uv run nba dashboard` | Opens the dashboard in a browser tab (local only, at http://127.0.0.1:8000) |

## How the data stays trustworthy

- **Polite downloading:** at most one request every 1.5 seconds, slower retries on errors, and every response saved to `data/raw/` so nothing is downloaded twice.
- **Safe to re-run:** `nba update` rebuilds each season and swaps it in as a whole, in one transaction. Running it twice never duplicates anything, a scheduled game becomes final once it's played, and a cancelled or postponed game disappears.
- **Automatic checks after every update:**
  - every game has exactly one home and one away team
  - scores match the team totals
  - player points add up to team points
  - each finished season has the right number of games (1,230 normally; 990 in 2011-12, 1,059 in 2019-20, 1,080 in 2020-21)
  - each finished NBA Cup has 67 games
  - every city a game was played in is a known home or neutral venue
  - every team has a home-arena location

Season simulator, backtested from a December 1 snapshot on past seasons: playoff spots Brier 0.114 (2005-2018) and 0.145 (2019-2023); the eventual champion had been given 24% and 17.5% on average (an even split would be 3.3%).

NBA Cup: worked out from group results with the Cup's tiebreakers, the knockout field and home teams match the NBA's real ones for all four Cups (2023-2026).

## How the forecasts stay honest

- **No peeking:** a forecast for a game only uses games from earlier dates. Every forecast records the last date it used, and the tests scramble future results to prove earlier forecasts don't change. A deliberately cheating model in the tests gets caught.
- **Locked test seasons:** 2024-25 to 2026-27 are refused by `nba backtest` unless `--final-test` is passed, so nothing is tuned against them.
- **Experiment log:** every backtest and tuning run is appended to `reports/experiments.csv`.
- **Prediction log:** forecasts are saved before tip-off and never edited, then graded once the game ends.

## Data and terms

Raw data and the database stay on your machine (`data/` is gitignored) and are not redistributed. Data comes from stats.nba.com and the NBA's public injury reports (official.nba.com), for personal, non-commercial use. There is no free, terms-clean source of historical Vegas lines, so the benchmarks are always-home and Elo unless you import a lines file yourself. Basketball-Reference is not used as a data source; its terms prohibit using its data for prediction models.

## Tests

```bash
uv run pytest
```

The tests use small hand-made examples, a fake stats.nba.com and a small simulated league, so they never touch the network.
