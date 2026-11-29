# Phase 7 walkthrough: the final test, dashboard polish, and the README

## The final test

The 2024-25 to 2026-27 seasons were locked from the start: `nba backtest` refused them without `--final-test`. Before running it:
- **No backtest had touched them:** the experiment log showed zero runs reaching 2024 or later.
- **The model was frozen.** Phase 7 changed only the dashboard and docs.

It was then run once:

| 2,924 games | Picks right | Brier | Spread error |
|---|---|---|---|
| **Margin model** | **67.4%** | **0.206** | **11.2 pts** |
| Elo | 66.7% | 0.210 | 11.4 pts |
| Always home | 54.7% | 0.248 | — |

**What it shows:**
- **The model beats Elo in all three test seasons,** stays calibrated (1.2% gap), and passes the no-peeking check.
- **It lands in the plan's goal range** of about 66–68% and Brier about 0.205.
- **The test seasons scored higher than validation** (64.7%) because validation held the hardest recent seasons: the bubble, empty arenas and more parity.

**The season simulator's final test,** on the two finished test seasons:
- The 2024-25 champion Thunder had 26% on December 1.
- The 2025-26 champion Knicks were a long shot at about 5%.

One disclosure: the Phase 6 Cup backtest had already replayed the 2024 and 2025 Cups, about 130 test-season games, without changing anything. Details are in [docs/RESULTS.md](../RESULTS.md).

## Dashboard polish
- **B2B tags** under a team's name when it played the night before, as in the mockup.
- **Day arrows** (← Today →) to step through the season's slates: past days show results with hit or miss, future days show forecasts.
- **A final-test card** in Model health, next to the validation scores.
- **A faster first load:** the server starts building inputs, models and simulations as soon as it launches, so the page is ready within a few seconds.
- **Phone layout:** the sidebar becomes a compact bar across the top with swipeable section links. Section headers wrap, and jumping to a section no longer hides its title. Checked at 375 pixels wide: no sideways scrolling, and only wide tables scroll inside their own panels.
- **Housekeeping:** switched to FastAPI's current startup hook, which removed two deprecation warnings.

## README and docs
- **README:** rewritten around the final results, with three screenshots captured by headless Chrome from the live dashboard (laptop, Cup and model health, phone).
- **[docs/RESULTS.md](../RESULTS.md):** every result in one place, including everything tested and dropped, and five honest notes on how the numbers were made.
- **[BACKLOG.md](../../BACKLOG.md):** ideas for later:
  - counting Questionable players
  - altitude
  - the full NBA tiebreaker list
  - logging Vegas lines going forward
  - a team page
