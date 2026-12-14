# Phase 3 walkthrough: the margin model

What got built, which inputs earned a place, what the numbers say, and how to check it yourself.

*The numbers in this walkthrough are from when Phase 3 was built (Nov 2026); [RESULTS.md](../RESULTS.md) has the current ones.*

## Try it

```bash
uv run nba today                    # now led by the margin model, with Elo's number alongside
uv run nba inputs                   # re-run the add-one-input-at-a-time experiment (about 1 minute)
uv run nba backtest                 # margin model on the validation seasons, next to Elo and always-home
uv run nba backtest --model elo     # Elo on its own, as before
uv run nba log --model elo          # either model's live record
uv run pytest                       # 87 tests, no network needed
```

## The results

**Validation seasons, 2019-20 to 2023-24 (6,276 games):**

| Model | Picks right | Brier | Log loss | Spread error |
|---|---|---|---|---|
| **Margin model** | **64.1%** | **0.221** | **0.632** | **10.8 pts** |
| Elo | 64.0% | 0.222 | 0.634 | 10.8 pts |
| Always home | 55.4% | 0.247 | 0.688 | — |

- **The margin model beats or ties Elo in every validation season:** better in 2019-20, 2022-23 and 2023-24, tied in 2020-21 and 2021-22.
- **Calibration gap: 1.2%.** See `reports/margin_calibration_2019-2023.png`.
- **No-peeking check on real data:** pass. Every input was rebuilt from scrambled future results, and zero earlier forecasts changed.

**The honest read:** this is a real but small improvement, about 0.001 Brier. The plan's goal was "clearly beating Elo", and this doesn't yet.

That's not a surprise:
- Elo already captures most of what box scores say about team strength.
- What Elo can't see is *who's playing*, and missing stars are the biggest swing factor in the NBA. That's Phase 4 (injuries).

## How the margin model works

It predicts the final margin as a sum of readable parts:

```
predicted home margin = 1.06 × home court
                      + 0.60 × strength gap
                      + 0.51 × Elo gap
                      + 0.13 × form gap
                      − 1.88 if the home team played yesterday
                      + 1.87 if the away team played yesterday
                      + 0.37 × extra rest days for the home team
```

These are this season's weights, fit on 2020-21 to 2025-26. Every number is in points.

**Example (tonight):** OKC at Milwaukee.
- OKC rates 7.3 points better on opponent-adjusted strength, and Elo adds another 5.1.
- Milwaukee played last night and OKC didn't: 2.6 more.
- Milwaukee's home court takes 1.5 back.
- The prediction is **OKC by 13.1**, an 85% chance; Elo alone said 79%.

**From margin to win chance:** `P(win) = NormalCDF(margin / sigma)`. Sigma is measured on the training seasons. It's about 11 for the 2010s and 12.9 for this season, because scoring is higher now and margins swing more.

**Refit every season on earlier seasons only:** to forecast 2023-24, the weights come from 2017-18 to 2022-23. Every one of a season's forecasts uses weights that never saw that season's results.

## The inputs (`features/`)

Each one is built one date at a time. A game only sees results from earlier dates, and every row records the latest result date it used.

| Input | What it is | Example |
|---|---|---|
| **Strength** (`team_strength.py`) | Opponent-adjusted net rating: each team's points per game above average, corrected for who it played. Refit every day by ridge regression, starting each season from 60% of last season's rating. | Two teams are both +5, but one played the league's hardest schedule; it rates higher |
| **Four factors** | Shooting (eFG%), turnovers, offensive rebounding and free-throw rate, each as own minus allowed | A team shooting 55% eFG and allowing 52% is +3% |
| **Form** | Last-10-game average margin minus the season average | +6 on the season but +12 over the last 10: form +6 |
| **Rest** (`rest_travel.py`) | Back-to-back flags and rest days, from the schedule | Played last night: a back-to-back |
| **Travel** | Miles since the last game's city, and time zones crossed | Miami → Portland: about 2,700 miles, 3 time zones |
| **Elo gap** | The Phase 2 ratings, in points | 1650 vs 1450 = 7.5 points |
| **Pace** | Expected possessions, tested as a way to widen the spread for fast games | — |

**Early-season blending:** every figure starts from last season's value, counted as 10 games' worth of evidence. After 5 games a rating is about one third this season and two thirds last season; by 40 games it's mostly this season.

## Which inputs earned a place (`nba inputs`)

The method: start with home court and strength, then add each group in the plan's order.
- A group stays only if it lowers the **tuning-season** Brier by at least 0.0001.
- The tuning seasons are 2006-07 to 2018-19 (2005-06 only trains the first model). Validation is shown alongside, but never used to decide.
- The full table is in `reports/margin_inputs.csv`. It was re-run in Phase 4 with injuries added, so its last three rows (measured with injuries) differ from this table's.

| Step | Tuning Brier | Change | Validation Brier | Kept? |
|---|---|---|---|---|
| Elo (reference) | 0.2072 | | 0.2218 | |
| Home + strength (start) | 0.2077 | | 0.2227 | start |
| + four factors | 0.2077 | +0.0001 | 0.2229 | **drop** |
| + form | 0.2073 | −0.0003 | 0.2225 | keep |
| + rest | 0.2070 | −0.0003 | 0.2215 | keep |
| + travel | 0.2070 | +0.0000 | 0.2216 | **drop** |
| + Elo gap | 0.2065 | −0.0004 | 0.2209 | keep |
| Pace-scaled spread | 0.2065 | −0.0000 | 0.2208 | **drop** |
| Train on 3 seasons instead of 6 | 0.2065 | +0.0000 | 0.2209 | **drop** |
| Train on 10 seasons instead of 6 | 0.2065 | −0.0000 | 0.2208 | **drop** |

**What it means:**
- **Four factors** say *why* a team is good (shooting, turnovers), but the strength rating already says *how* good. Adding them added noise, not information.
- **Rest matters, and it's growing.** A back-to-back cost about 1.2 points in the weights fit for 2019-20, and about 1.9 points in this season's Phase 3 fit (about 1.8 in a later fit; see RESULTS).
- **Travel adds nothing once rest is in.** Long trips usually come with back-to-backs, so rest already carries that effect.
- **The Elo gap still helps** on top of the strength rating, because the two measure strength differently: Elo reacts game by game, while the rating weighs the whole season.
- **Starting point:** home court plus strength alone is slightly *worse* than Elo. The inputs together are what beat it.

## Sigma: fit to wins, not margins

**Sigma is the spread of possible outcomes.** It's measured two ways:
- **margin_sigma** (about 12.5–14 points): how far final margins land from the prediction.
- **sigma** (about 11–13): the value that best predicts wins and losses.

**Why the win-based one is smaller:** a lot of margin noise is garbage time. A 12-point prediction that ends +25 or +3 is still a win.

**The test:**
- On the tuning seasons, the win-based sigma lowered Brier from 0.2068 to 0.2066 and the calibration gap from 1.7% to 1.0%. That clears the same bar as the inputs, so it's used for win chances.
- On validation it tied.
- margin_sigma is kept for the Cup simulator (Phase 6), which needs realistic margins for its point-differential tiebreakers.

## Wiring

- **`nba today`** is led by the margin model and shows Elo's chance for the same pick, plus the top three reasons. `--model elo` switches models.
- **Both models lock forecasts before tip-off**, so the live prediction log compares them head to head from tonight on. The first margin locks are three Nov 28 games, saved at 6:20 PM ET; BKN @ CHA and ORL @ WAS had already tipped off.
- **`main_model: margin`** in `config.yaml` sets which model leads. Switching back to Elo is one line.
- **The dashboard** leads with the margin model and shows "Elo says X%" on each card. Model health draws margin, Elo and always-home on the rolling Brier chart, and the header compares the two models.
  - The page asks for several sections at once, so they now share one model run instead of each starting its own.

## Problems found along the way

| What happened | Fix |
|---|---|
| The margin model's sigma read 14.0, against the plan's 12.5 | Not a bug: it's this season's high-scoring games. Sigma is measured per training window, so it follows the era. Testing it led to the win-based sigma above |
| A circular import: settings → margin model → Elo → settings | Margin settings live in `config.py`, next to Elo's |
| The dashboard test league was too small to train a margin model (120 games a season) | Bigger test league (600 games a season) |
| The first dashboard load took about 10 seconds | The page's sections share one model run |

## What's next (Phase 4)
Injuries and the Vegas benchmark:
- an injury adjustment from expected minutes and player impact
- Vegas closing lines as a benchmark, if a free source checks out (otherwise a documented fallback)
