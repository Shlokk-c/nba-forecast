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
  - "good stats model (the goal)": about 66–68% and Brier about 0.205. **Met.**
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

Rule: keep an input or setting only if it lowers the tuning-season Brier (2005–2018 for Elo; 2006–2018 for the margin model, whose first season only trains it) by at least 0.0001.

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
| Wider noise for Cup games | no | Cup margins are *less* scattered (ratio 0.92, 95% range 0.83–1.01). Measured on 2023-24 to 2026-27, mostly test-season games: see note 3 |

The tables are in `reports/margin_inputs.csv`, `reports/playoff_weighting.csv` and `reports/tuning/elo_grid.csv`.

## Injuries: the report vs hindsight (validation seasons)

| Injury source | Brier | Picks right |
|---|---|---|
| None | 0.2209 | 64.1% |
| **The report published 30+ minutes before tip-off** (used) | **0.2189** | **64.7%** |
| Who actually sat (hindsight) | 0.2182 | 65.1% |

A backtest built on hindsight would overstate the injury gain by about a third (0.0026 against 0.0020, from the unrounded scores): about a quarter of the gain it shows isn't real. Saved in `reports/injury_hindsight.csv`.

## The challenger: margin2 (validation only)

margin2 was built after the plan was finished, from a research round that used the tuning and validation seasons only (`research/2026-11-model-upgrade/`, kept out of git). The research never built, forecast or scored any season from 2024-25 on, and margin2 has never been backtested on them since, so it has no final-test numbers. Its only test on unseen games is the live prediction log, which for margin2 starts in 2026-27. Read it against margin's validation numbers, never against the final test above. How it works is in [the margin2 walkthrough](walkthroughs/phase-8-margin2.md).

**Validation seasons, 2019-20 to 2023-24 (6,276 games).** margin2, Elo and always home are from `nba backtest --model margin2` on the real database; the margin model is from `nba backtest` on the same games:

| Model | Picks right | Brier | Log loss | Spread error |
|---|---|---|---|---|
| **margin2** | **65.9%** | **0.214** | **0.616** | **10.5 pts** |
| Margin model | 64.7% | 0.219 | 0.627 | 10.7 pts |
| Elo | 64.0% | 0.222 | 0.634 | 10.8 pts |
| Always home | 55.4% | 0.247 | 0.688 | — |

| Season | Games | margin2 Brier | Margin model Brier | Elo Brier |
|---|---|---|---|---|
| 2019-20 | 1,143 | 0.214 | 0.217 | 0.220 |
| 2020-21 | 1,171 | 0.221 | 0.225 | 0.227 |
| 2021-22 | 1,323 | 0.214 | 0.218 | 0.221 |
| 2022-23 | 1,320 | 0.220 | 0.226 | 0.229 |
| 2023-24 | 1,319 | 0.201 | 0.210 | 0.213 |

- **Better than margin in all five seasons,** by the most in 2023-24.
- **The research's exact figures agree:** Brier 0.21887 → 0.21376, a change of −0.00511 (95% confidence interval −0.00685 to −0.00320).
- **Calibration gap: 1.1%,** the same as margin's. See `reports/margin2_calibration_2019-2023.png`.
- **By game type:** 66.0% in the regular season (5,829 games; margin 64.6%). In the playoffs (421 games) margin2 picked fewer winners than margin, 64.4% against 65.6%, with a slightly lower Brier (0.227 against 0.229). That's too few games to read much into. The totals also hold 25 play-in games and one Cup final.
- **Tuning seasons, 2006-07 to 2018-19 (16,830 games, from the research):** Brier 0.20667 → 0.20340 (−0.00327), picks right 67.1% → 68.2%, better in 12 of 13 seasons. These are the seasons the ideas were chosen on, so they count for less than validation.
- **No-peeking check on real data: pass at both cutoffs.** Every result from 2021-05-24 on was deleted and margin2 rebuilt: 19,069 earlier forecasts checked, 0 changed, and 75 of 75 later ones moved (the check can see a change). From 2023-01-10 on: 21,084 checked, 0 changed, 703 of 703 moved.
- **Tried and dropped in the research:**
  - **Season priors** (a preseason rating from who returned, left and arrived) was verified, but dropped. It was tried after player ratings, the stack and injuries v2, and improved the tuning Brier by only 0.000085, under the 0.0001 bar.
  - **Five other ideas** never showed a validation gain that could be told apart from luck:
    - gradient-boosted trees (a flexible machine-learning model)
    - Kalman-style team ratings (ratings that also track how sure they are)
    - new ways to turn a margin into a win chance
    - retuning the strength rating (carry-over between seasons, team-specific home court)
    - discounting teams' 3-point and free-throw luck
- **Tried and dropped offline, Dec 14, 2026** (pre-registered before any scoring; the live models didn't change; rows "offline 2026-12-13" in `reports/experiments.csv`). Each idea was added to margin2 as one new input. To be kept, it had to lower the tuning Brier by at least 0.0001, then beat margin2 on the validation seasons by more than chance:
  - **Young players' share of each team's rotation minutes:** tuning Brier 0.000159 worse; validation 0.000008 worse.
  - **A second, faster player rating** (365-day half-life, next to the 730-day one): tuning Brier 0.000016 worse; validation 0.000026 worse. The two ratings are about 99.6% correlated, so the second adds almost nothing.
  - Two other ideas were not rerun because the November research had already tried them: margin's team strength as a margin2 input, and a wider win-chance spread early in the season.

**How the switch is decided.** The rule agreed on Nov 29, 2026: margin2 replaces margin as `main_model` once both models have been locked on at least 500 of the same games and those games are graded, provided margin2's Brier on those shared games is lower. Otherwise margin2 stays the challenger, and the comparison is looked at again at the end of the season. The code reads it this way:

- **Decided once,** on the first 500 shared graded games in date order. Later games are shown for the end-of-season look but don't change the verdict.
- **Recomputed each time.** Nothing is stored, so a verdict already shown can still shift if one of the first 500 games leaves the schedule, or an earlier shared game is graded late (one whose final score reached the NBA's feed late, say). A game dated after the 500th never changes it, whenever it's graded.
- **Same run only.** A game counts only if both forecasts were locked within 15 minutes of each other, so neither knew a newer injury report than the other.
- **Still on the schedule.** A shared game that is no longer on the schedule (cancelled or renumbered) doesn't count.
- **The verdict** appears in `nba log` and the dashboard's prediction log: "not yet: N of 500 shared games", "rule met on the first 500 shared games (through D) ...; consider setting main_model: margin2", or "rule not met ...; margin2 stays the challenger until the end-of-season review".
- **Nothing switches automatically.** The switch is a manual edit of `main_model` in `config.yaml`.

## Season and playoff simulator (Dec 1 snapshots)

| Tau (strength uncertainty, points) | Playoff-spot Brier, 2006–2018 | Playoff-spot Brier, 2019–2023 | Champion's odds, 2006–2018 | Champion's odds, 2019–2023 |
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
  - Champions: the 2023 Lakers had about 8%, the 2024 Bucks about 7% and the 2025 Knicks about 16% when the knockouts started (10.3% on average, against 12.5% for equal odds).
- **Data:** `reports/cup_backtest.csv`.

## Things to know about how these numbers were made

1. **Home court that learns was chosen on validation.** The tuning seasons couldn't tell fixed and learning apart, so validation picked between them. Validation is meant for choosing between model versions; the test seasons were never involved.
2. **The simulator's tau was chosen with a metric picked after seeing the results** (playoff-spot Brier, because it's the least noisy). Title odds alone would have favoured tau = 0 on the tuning seasons.
3. **Two Phase 6 checks used test-season games before the final test.** The Cup backtest replayed the 2024 and 2025 Cups (about 130 games). The check on whether Cup games swing more compared spread misses in 240 Cup group games and 3,713 other games from 2023-24 to 2026-27. 2,729 of those games are test-season games: 93% of the final test's 2,924, every regular-season test game except the 12 Cup knockout games. The size of the misses it measured is closely related to the final test's spread error. Neither check changed the model (tau stayed at 2 and the Cup noise wasn't widened). The noise check isn't in the code, so it can't be re-run. `nba cup --backtest` replays the 2024 and 2025 Cups each time it runs.
4. **The first exploratory Elo settings search wasn't logged.** `nba tune` reproduces it, and the full grid is in `reports/tuning/elo_grid.csv`.
5. **Locked forecasts from Nov 28, 2026 were made by the Phase 3 model**, before injuries were added. They stay as saved, because locked forecasts are never edited.
6. **margin2's validation seasons weren't a completely clean test.** In the research, tuning chose each idea's settings, but an idea was kept only if its gain also held up on validation ("TUNE decides, VALIDATE confirms"). The ideas that failed there were dropped, so margin2's validation numbers flatter it a little. That's one reason the switch is decided in the live log.
7. **The final test's 2025-26 games from Dec 23, 2025 were scored without injury reports.** The backfill found no reports from Dec 22, 2025 to the end of that season, most likely because the NBA changed its report file names mid-season (see BACKLOG). So for 892 of the 2,924 games (31%) the margin model read nobody as out, as it does whenever there's no report; Elo doesn't use injuries. Dec 22's 7 games used the report from the evening before, which listed players for 4 of them. The test stays as recorded and was not re-scored.

## What the scores mean

- **Picks right (accuracy):** how often the favourite won.
- **Brier:** the average of (probability − result)². A coin flip scores 0.25; lower is better.
  - Example: 80% on a team that wins costs 0.04; if it loses, 0.64.
- **Log loss:** like Brier, but punishes confident misses harder. A coin flip scores 0.693.
- **Spread error:** the average points the predicted margin missed by.
- **Calibration gap:** of the games called at about 70%, how far the favourite's actual win rate was from 70%, averaged across all levels.
