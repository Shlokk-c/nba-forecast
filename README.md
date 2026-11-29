# nba-forecast

Forecasts NBA regular-season games, playoff series and NBA Cup games, and shows them in a local dashboard. It runs entirely on a Mac using free data: stats.nba.com (via [`nba_api`](https://github.com/swar/nba_api)) and the NBA's official injury reports.

![Dashboard: tonight's games with win chances, spreads, reasons and injuries](docs/images/dashboard-tonight.png)

## Results

**Final test.** The 2024-25 to 2026-27 seasons were locked away from all tuning and scored once, after the model was finished: 2,924 games, through Nov 27, 2026.

| Model | Picks right | Brier (lower is better) | Spread error |
|---|---|---|---|
| **Margin model** | **67.4%** | **0.206** | **11.2 pts** |
| Elo | 66.7% | 0.210 | 11.4 pts |
| Always pick the home team | 54.7% | 0.248 | — |
| Coin flip | — | 0.250 | — |

- **It beats Elo in every test season** and is well calibrated: games called at 70% went the favourite's way about 70% of the time, with an average gap of 1.2%.
- **For scale:** Vegas closing lines usually reach about 68–70%. There's no free source of past lines to compare directly (see [Data and terms](#data-and-terms)).
- **Earlier checks:** on the validation seasons (2019-20 to 2023-24) the model scored 64.7% and Brier 0.219, against Elo's 64.0% and 0.222. Those seasons had the 2020 bubble, empty arenas and more parity, which is why they score lower.

**Playoff and Cup simulators:**
- **Playoffs:** from a December 1 snapshot, the eventual champion had been given **24%** on average (2005–2018) and **17.5%** (2019–2023). An even split among 30 teams would give 3.3%.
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
- **Playoff odds.** 10,000 simulated seasons: the rest of the regular season, the play-in, then best-of-seven series in the 2-2-1-1-1 format. The output is each team's chance to make the playoffs, reach each round and win the title.
- **NBA Cup.** Group standings under the Cup's own tiebreakers (an overtime game counts as 0 point differential), the knockout field, and each team's chance through to the final at Hinkle Fieldhouse.

| The Cup bracket and model health | On a phone |
|---|---|
| ![NBA Cup bracket, odds table, calibration and rolling Brier charts](docs/images/dashboard-cup-health.png) | ![The dashboard at phone width](docs/images/dashboard-phone.png) |

## Setup

Requires [uv](https://docs.astral.sh/uv/), which installs the right Python automatically.

```bash
uv sync
uv run nba update              # first run downloads 2004-05 to today: ~150 requests, about 15 minutes
uv run nba injuries --backfill # optional: every injury report since 2019-20, about an hour the first time
uv run nba dashboard           # opens http://127.0.0.1:8000 (this Mac only)
```

## Commands

| Command | What it does |
|---|---|
| `nba update` | Downloads anything new, runs the data checks, fetches the newest injury report, and locks today's forecasts |
| `nba today` | Today's games: pick, win chance (and Elo's), spread, projected score, reasons, who's out |
| `nba playoffs` | Odds to make the playoffs, reach each round and win the title (`--backtest` scores the simulator on past seasons) |
| `nba cup` | NBA Cup group standings, the knockout field and each team's odds (`--backtest` replays the 2023–2025 Cups) |
| `nba dashboard` | The dashboard in a browser tab |
| `nba log` | How the forecasts locked before tip-off have done (`--model elo` for Elo's) |
| `nba backtest` | Scores the margin model (or `--model elo`) against benchmarks, runs the no-peeking check, saves a calibration chart, logs the run |
| `nba inputs` | Adds the margin model's inputs one at a time and shows what each contributed, plus the injury report vs hindsight comparison |
| `nba injuries` | Fetches the newest official injury report (`--backfill` for every report since 2019-20) |
| `nba odds FILE.csv` | Imports Vegas lines you downloaded yourself, as a backtest benchmark |
| `nba tune` | Searches Elo settings on the tuning seasons |
| `nba status`, `nba check`, `nba games LAL` | What's stored, the data checks, and a team's recent games to compare with nba.com |

Run each one with `uv run`, for example `uv run nba today`.

## How the forecasts stay honest

- **No peeking.** A forecast only uses results from earlier dates.
  - Every input is built one date at a time, and each forecast records the last date it used.
  - The tests scramble future results and check that no earlier forecast moves, and a deliberately cheating model in the tests gets caught.
  - The same check runs on real data with every `nba backtest`.
- **Locked test seasons.** 2024-25 to 2026-27 were refused by `nba backtest` until the one-time `--final-test` at the end.
- **Decisions made on the tuning seasons.** Every input and setting was kept only if it improved 2005–2018. Validation (2019–2023) was shown alongside and used to choose between model versions.
- **Experiment log.** Every backtest and tuning run is appended to [`reports/experiments.csv`](reports/experiments.csv).
- **Injuries without hindsight.** Forecasts use only the injury report published 30+ minutes before tip-off. Using who actually sat would have overstated the gain by about a quarter, and that was measured.
- **Prediction log.** Forecasts are saved before tip-off, never edited, and graded once the game ends.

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
├── features/    # team strength, rest and travel, player availability, all built one date at a time
├── models/      # elo.py, margin.py
├── sim/         # season.py (season, play-in, playoffs), cup.py (NBA Cup)
├── eval/        # backtests, metrics, calibration charts, input experiments, simulator backtests
├── dashboard/   # FastAPI server and one plain HTML/CSS/JS page
├── forecast.py  # today's forecasts, the prediction log, playoff and Cup odds
└── cli.py       # the `nba` command
docs/            # RESULTS.md and a plain-English walkthrough of each phase
reports/         # experiment log, backtest tables, calibration charts
tests/           # 120 tests: model math, no-peeking checks, tiebreakers, parsers, dashboard
```

## Docs

- **[docs/RESULTS.md](docs/RESULTS.md):** every result, and what was tried and dropped.
- **[docs/walkthroughs/](docs/walkthroughs/):** what each phase built and found, in plain English.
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

120 tests, about 10 seconds. They use small hand-made examples, a fake stats.nba.com and a simulated league, so they never touch the network.
