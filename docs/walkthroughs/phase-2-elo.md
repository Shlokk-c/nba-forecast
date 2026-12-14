# Phase 2 walkthrough: Elo, the honest backtest, and the first dashboard

What got built, how each piece works in plain English, what the numbers say, and how to check it yourself.

*The numbers in this walkthrough are from when Phase 2 was built (Nov 2026); [RESULTS.md](../RESULTS.md) has the current ones.*

## Try it

```bash
uv run nba today              # today's games: pick, win chance, spread, projected score, reasons
uv run nba backtest           # score the model on the validation seasons (2019-20 to 2023-24)
uv run nba log                # how the forecasts saved before tip-off have done
uv run nba dashboard          # opens the dashboard at http://127.0.0.1:8000
uv run nba tune               # re-run the settings search (about 2 minutes)
uv run pytest                 # 71 tests, no network needed
```

## The results

**Validation seasons, 2019-20 to 2023-24 (6,276 games, never used for tuning):**

| Model | Picks right | Brier (lower is better) | Log loss | Spread error |
|---|---|---|---|---|
| **Elo** | **64.0%** | **0.222** | **0.634** | **10.8 pts** |
| Always pick the home team | 55.4% | 0.247 | 0.688 | — |
| Coin flip | — | 0.250 | 0.693 | — |

- **Calibration gap: 1.0%.** When Elo says 70%, the favorite wins about 70% of the time. See `reports/elo_calibration_2019-2023.png`.
- **Tuning seasons, 2005-06 to 2018-19:** 67.1% and Brier 0.208. The validation seasons are harder: the 2020 bubble, empty arenas in 2020-21, and more parity. That's why validation scores are lower, not a sign the model got worse.
- **No-peeking check on real data:** pass. Scrambling every result after a cutoff changed zero earlier forecasts.
- **Phase 2's "done" test:** beat the home-team benchmark, with a calibration chart and the no-peeking tests in place. Passed.

These sit a little below the plan's "good Elo" estimate of 65–66%. That estimate came from older seasons; on those, this Elo gets 67%.

## The pieces

### 1. `models/elo.py`: the ratings
Every team starts at 1500. After each game the winner takes points from the loser.

- **Example:** Boston (1650) hosts Charlotte (1450). The gap is 200, plus home court. With home court at 70 that's 270, so Boston wins 82.6% of the time, by about 10 points (270 ÷ 26.8).
- **Upsets move more points than expected wins.** If the 1450 team wins that game, it gains far more than Boston would have.
- **Bigger wins count more, with diminishing returns.** Between even teams, a 1-point win counts 0.4×, a 10-point win 1×, a 20-point win 1.6×. A favorite's blowout counts less than an underdog's.
- **Between seasons,** every rating moves a third of the way back to 1500, because rosters change.
- **Neutral sites** (Cup semis and finals, international games, the bubble) get no home court.

**How the no-peeking rule is built in:** games are replayed one date at a time. Every game on a date is predicted first, and only then are that date's results added. Each forecast records `data_through`, the last date whose results it used, and the code refuses to continue if that date is ever on or after the game's own date.

### 2. Home court that learns (the big finding)
Home teams won **about 60%** of games from 2005 to 2018 but **only about 55%** from 2019 to 2023.

A fixed home-court bonus tuned on the older seasons overrated every home team by about 5 percentage points on the newer ones. The model said home teams would win 60% of the time; they won 55.6%.

**The fix:** home court now learns from results, the same way team ratings do. After each game it nudges up if the home team won more often than expected, and down if less. It only ever uses past games.

- **What it learned:** about 90 Elo points in 2009, about 70 by 2018, and about 37 now (1.4 points of spread). It found the decline on its own.
- **Effect on validation:** the calibration gap fell from 2.9% to 1.0% and Brier improved from 0.2236 to 0.2218. The tuning-season scores didn't change.
- **A side effect:** with learning on, the starting value barely matters. In `reports/tuning/elo_grid.csv`, starting anywhere from 50 to 100 scores the same, because home court corrects itself within the first season.
- **How it was chosen:** the tuning seasons can't tell fixed from learning apart (home court barely moved then), so learning rates were compared on the validation seasons. 0.5 and 1.0 scored the same, and 0.5, the gentler one, was kept. Every run is in `reports/experiments.csv`.

### 3. `eval/`: the honest backtest
- **`backtest.py`** replays all of history and scores the forecasts for the seasons being tested, against always-home and a coin flip.
  - Always-home's probability is the home-win rate of the previous three seasons, so even the benchmark doesn't peek.
- **The test seasons are locked.** `nba backtest --seasons 2019-2024` is refused, because 2024-25 to 2026-27 are the final test, run once at the end with `--final-test`. Nothing gets tuned against them by accident.
- **`metrics.py`:** accuracy, Brier, log loss, spread error and calibration, each explained with an example in the code.
  - Example: 80% on a team that wins costs (0.8 − 1)² = 0.04 in Brier; if it loses, 0.64.
- **Experiment log:** every `nba backtest` run appends a row to `reports/experiments.csv`, and so does the result each `nba tune` and `nba inputs` run chose (their full tables are in `reports/`). The file is committed to GitHub, so no logged run can be quietly dropped.
  - The first exploratory settings search ran from a scratch script and wasn't logged. `nba tune` reproduces it, and its full grid is saved to `reports/tuning/elo_grid.csv`.
- **`nba tune`** tries 144 combinations on 2005–2018 only. The top settings are within 0.0003 Brier of each other, so Elo isn't sensitive to exact values.
  - The rule was "lowest Brier wins": K 20, home court starting at 80, regression 0.33, and a spread of Elo gap ÷ 26.8 (fit to actual margins).

### 4. The no-peeking tests (`tests/test_no_peeking.py`)
1. Every forecast uses only earlier dates.
2. **Shuffle the future:** scramble and flip every result after a cutoff, re-run, and confirm no earlier forecast moved. This runs at four cutoffs in the tests, and at two cutoffs on real data every time `nba backtest` runs.
3. Same-day results are never used.
4. **The tests have teeth:** a deliberately cheating model rates teams by their whole-season average (the bug from the obstacle story). The shuffle test catches it.
5. A forecast dated after its data is caught by the date check.

### 5. `nba today` and the prediction log (`forecast.py`)
- `nba today` shows each game's pick, win chance, spread, projected score (away–home) and the reasons, for example `OKC −8.6: +10.0 strength, −1.4 road`.
  - In Phase 2 the reasons are just team strength and home court. Rest, travel and injuries arrive in Phases 3–4.
- **Locking:** forecasts for today's games that haven't tipped off are saved to the `predictions` table. Both `nba today` and `nba update` do this, except while the automatic update is on: then the job saves, `nba today` only shows, and `nba update` saves only inside the job's window or with `--save-now`. Locked forecasts are insert-only and never edited.
  - **Only today's games.** Tomorrow's forecast should include tonight's results, and a locked forecast can't be replaced.
  - **Only with fresh data.** If any game from the last three days still has no final score, nothing is locked and you're told to run `nba update`. Otherwise a forecast could be missing last night's results.
- **First locks:** four games on Nov 28, 2026. ORL @ WAS had already tipped off when the first lock ran, so it was correctly left out.

### 6. The dashboard (`dashboard/`)
- `server.py` is a small FastAPI app on 127.0.0.1 (this Mac only). It serves `/api/status`, `/api/tonight`, `/api/health` and `/api/log`.
- `static/` holds one HTML page, a stylesheet based on the mockup, and plain JavaScript that draws the charts as SVG. No build step, and no fonts or scripts loaded from the internet.
- **What it shows:**
  - **Header stats:** the live record of locked picks, plus validation Brier, spread error and calibration gap.
  - **Tonight:** game cards.
  - **Model health:** the calibration chart, and a rolling 500-game Brier score against always-home.
  - **Prediction log**
  - **Sidebar:** data freshness, games stored, and the last no-peeking result.
- Playoff odds and NBA Cup appear greyed out until Phases 5 and 6.
- Checked at laptop and phone widths: no sideways scrolling; the log table scrolls inside its own panel.

## Problems found and fixed during Phase 2

| What happened | Fix |
|---|---|
| Home court shrank after 2018, so every home team was overrated by ~5 points of probability | Home court learns from results (above) |
| The first version locked tomorrow's games too, before tonight's results were in | Locks only cover today's games; the 10 tomorrow rows it saved minutes earlier were deleted |
| A 70% forecast landed in the 65–70% calibration bin, because 1 − 0.3 is 0.6999… in floating point | Small tolerance in the binning; a test covers it |
| The dashboard's log crashed on games with no score yet, and the same pattern would have shown a pending game as a miss | Proper missing-value checks; a dashboard test now includes pending games |
| A calibration bin with one game (95–100%) looked like a wild miss on the chart | Bins under 20 games are left off the chart (still in the table) |

## What's next (Phase 3)
The margin model predicts the final margin from readable inputs: team strength from efficiency stats, rest and back-to-backs, travel. Each input stays only if it beats Elo on the validation seasons, and the experiment log records every attempt.
