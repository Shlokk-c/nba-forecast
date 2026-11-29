# Results

Every number this project produced, in one place, with what was tried and dropped. Scores are explained at the bottom.

## The final test (run once)

The 2024-25 to 2026-27 seasons were locked: `nba backtest` refused them until the model was finished. They were then scored once, at the start of Phase 7, on 2,924 games through Nov 27, 2026.

| Model | Picks right | Brier | Log loss | Spread error |
|---|---|---|---|---|
| **Margin model** | **67.4%** | **0.206** | **0.599** | **11.2 pts** |
| Elo | 66.7% | 0.210 | 0.606 | 11.4 pts |
| Always home | 54.7% | 0.248 | 0.689 | — |
| Coin flip | — | 0.250 | 0.693 | — |

| Season | Games | Margin model Brier | Elo Brier |
|---|---|---|---|
| 2024-25 | 1,321 | 0.207 | 0.212 |
| 2025-26 | 1,322 | 0.206 | 0.207 |
| 2026-27 (so far) | 281 | 0.210 | 0.212 |

- **Calibration gap: 1.2%.** See `reports/margin_calibration_2024-2026.png`.
- **No-peeking check:** pass.
- **Against the plan's estimates:**
  - "good stats model (our goal)": about 66–68% and Brier about 0.205. **Met.**
  - "good Elo": about 65–66% and 0.21. **Elo matched it.**
  - Vegas closing lines: about 68–70%. **Not measured** (no free lines).

**Season simulator, final test.** Only 2024-25 and 2025-26 have finished. Tau was 2, frozen before the test.

| Season | Champion | Its Dec 1 odds | Its odds when the playoffs started | Playoff-spot Brier (Dec 1) |
|---|---|---|---|---|
| 2024-25 | Thunder | 26% | 48% | 0.124 |
| 2025-26 | Knicks | 5% | 5% | 0.101 |

Saved in `reports/simulator_final_test.csv`.

## How the game model got here (validation seasons, 2019-20 to 2023-24, 6,276 games)

| Step | Phase | Picks right | Brier | What changed |
|---|---|---|---|---|
| Always home | 2 | 55.4% | 0.247 | — |
| Elo, fixed home court | 2 | 63.7% | 0.224 | tuned on 2005–2018 |
| Elo, home court that learns | 2 | 64.0% | 0.222 | home teams won ~60% through 2018 but ~55% since |
| Margin model | 3 | 64.1% | 0.221 | strength, form, rest, Elo gap |
| Margin model + injuries | 4 | **64.7%** | **0.219** | official injury report, player value from PIE |

## What was tested, and what was kept

Rule: keep an input or setting only if it lowers the tuning-season Brier (2005–2018) by at least 0.0001.

| Tested | Kept? | Evidence |
|---|---|---|
| Home court that learns from results (Elo) | **yes** | Validation calibration gap 2.9% → 1.0% |
| Opponent-adjusted strength | **yes** (the base) | Strongest single input |
| Four factors | no | +0.0001 tuning Brier: says *why* a team is good, which strength already covers |
| Recent form | **yes** | −0.0003 |
| Rest and back-to-backs | **yes** | −0.0003; a back-to-back costs about 1.2 points in the 2019-20 weights, about 1.8 now |
| Travel | no | +0.0000 once rest is in |
| Elo gap | **yes** | −0.0004 |
| Injuries | **yes** | −0.0016 (the biggest single gain) |
| Pace-scaled spread | no | −0.0000 |
| Training window (3 or 10 seasons instead of 6) | no | no difference |
| Sigma fit to wins rather than margins | **yes** | Tuning Brier 0.2068 → 0.2066, calibration gap 1.7% → 1.0% |
| Playoff weighting (top 8 at playoff minutes) | no | Brier barely moved; validation playoff accuracy 65.6% → 62.2% |
| Wider noise for Cup games | no | Cup margins are *less* scattered (ratio 0.92, 95% range 0.83–1.01) |

The tables are in `reports/margin_inputs.csv`, `reports/playoff_weighting.csv` and `reports/tuning/elo_grid.csv`.

## Injuries: the report vs hindsight (validation seasons)

| Injury source | Brier | Picks right |
|---|---|---|
| None | 0.2209 | 64.1% |
| **The report published 30+ minutes before tip-off** (used) | **0.2189** | **64.7%** |
| Who actually sat (hindsight) | 0.2182 | 65.1% |

A backtest built on hindsight would overstate the injury gain by about a quarter. Saved in `reports/injury_hindsight.csv`.

## Season and playoff simulator (Dec 1 snapshots)

| Tau (strength uncertainty, points) | Playoff-spot Brier, 2005–2018 | Playoff-spot Brier, 2019–2023 | Champion's odds, 2005–2018 | Champion's odds, 2019–2023 |
|---|---|---|---|---|
| 0 | 0.120 | 0.151 | 29.0% | 20.2% |
| **2 (used)** | **0.114** | 0.145 | 24.0% | 17.5% |
| 4 | 0.120 | 0.144 | 17.9% | 13.1% |

- **Wins:** projected records from December 1 miss by about 5 wins per team.
- **Data:** `reports/simulator_backtest.csv`.

## NBA Cup

- **The field:** from real group results and the Cup's tiebreakers, the computed knockout field and home teams match the NBA's for **all four Cups** (2023, 2024, 2025, 2026).
- **Total points:** this tiebreaker is estimated for overtime games, and it never decided any of those fields.
- **Backtest (2023–2025):** three tournaments are too few to judge.
  - Group stage: quarterfinalist Brier 0.186, against 0.196 for equal odds.
  - Champions: the 2023 Lakers had 9%, the 2024 Bucks 7% and the 2025 Knicks 14% when the knockouts started.
- **Data:** `reports/cup_backtest.csv`.

## Things to know about how these numbers were made

1. **Home court that learns was chosen on validation.** The tuning seasons couldn't tell fixed and learning apart, so validation picked between them. Validation is meant for choosing between model versions; the test seasons were never involved.
2. **The simulator's tau was chosen with a metric picked after seeing the results** (playoff-spot Brier, because it's the least noisy). Title odds alone would have favoured tau = 0 on the tuning seasons.
3. **The Cup backtest replayed the 2024 and 2025 Cups,** about 130 games inside the test seasons, before the final test. Nothing changed because of it (tau stayed at 2), but those games weren't completely unseen.
4. **The first exploratory Elo settings search wasn't logged.** `nba tune` reproduces it, and the full grid is in `reports/tuning/elo_grid.csv`.
5. **Locked forecasts from Nov 28, 2026 were made by the Phase 3 model**, before injuries were added. They stay as saved, because locked forecasts are never edited.

## What the scores mean

- **Picks right (accuracy):** how often the favourite won.
- **Brier:** the average of (probability − result)². A coin flip scores 0.25; lower is better.
  - Example: 80% on a team that wins costs 0.04; if it loses, 0.64.
- **Log loss:** like Brier, but punishes confident misses harder. A coin flip scores 0.693.
- **Spread error:** the average points the predicted margin missed by.
- **Calibration gap:** of the games called at about 70%, how far the favourite's actual win rate was from 70%, averaged across all levels.
