# Phase 5 walkthrough: the season and playoff simulator

What got built, how it works, how it did on past seasons, and why there's no playoff-specific weighting.

*The numbers in this walkthrough are from when Phase 5 was built (Nov 2026); [RESULTS.md](../RESULTS.md) has the current ones.*

## Try it

```bash
uv run nba playoffs                    # odds for every team: playoffs, play-in, each round, title
uv run nba playoffs --conference West
uv run nba playoffs --backtest         # score the simulator on 2006-07 to 2023-24 (about a minute)
uv run nba dashboard                   # the new "Playoff and title odds" section
uv run pytest                          # 114 tests, no network needed
```

## Today's odds (Nov 28, 2026, from 281 games played)

| Team | Projected | Playoffs | Title |
|---|---|---|---|
| San Antonio | 62–20 | 100% | **29%** |
| New York | 56–26 | 100% | 15% |
| Boston | 54–28 | 100% | 11% |
| Minnesota | 55–27 | 97% | 9% |
| Detroit | 54–28 | 100% | 8% |
| Houston | 56–26 | 98% | 8% |

`nba playoffs` prints all 30 teams. Each projected record comes with an 80% range: New York, for example, wins 49–62 games in 80% of simulated seasons.

## How it works (`sim/season.py`)

**1. Snapshot.** Each team's strength, in points on a neutral court, comes from the margin model's own weights and the team's ratings as of today (earlier games only):

```
strength = 0.61 × adjusted rating + 0.54 × Elo (in points) + 0.07 × recent form
```

A game's predicted margin = home strength − away strength + home court (1.4 points now) + rest effects from the schedule.

- **Example:** strengths +4.0 and +1.0, home court 1.5, visitor on a back-to-back (+1.7). The margin is 6.2, so with sigma 12.8 the home team wins **69%**.
- **Injuries are left out of future games.** Today's report says nothing about February.

**2. Uncertainty.** A rating measured in November is a guess. San Antonio rated +9 might really be +6 or +12.

So in each simulated season every team gets a random strength shift (normal, spread **tau** = 2 points), the same for all its games. Without it, title odds are overconfident. Tau was picked by backtesting (below).

**3. The rest of the regular season.** Each remaining game is a weighted coin flip. All 10,000 seasons run in about half a second.
- **The schedule isn't final yet.** 22 teams already have 82 games scheduled. The 8 Cup quarterfinalists have 81, because their quarterfinal (which counts in the standings) doesn't have teams yet.
- **Filler games:** a team short of 82 plays the rest against a league-average opponent on a neutral court. That's a small, stated approximation.

**4. Seeding.** Each conference is ordered by record. Ties go to:
1. head-to-head among the tied teams
2. conference record
3. a random draw

This is the plan's stated simplification of the NBA's full tiebreaker list.

**5. Play-in (2020-21 onward).**
- 7 hosts 8; the winner is the 7 seed.
- 9 hosts 10; the loser is out.
- The loser of 7–8 hosts the winner of 9–10 for the 8 seed.
- Before 2020-21, the top 8 just get in.

**6. Playoffs.** Best of seven in the 2-2-1-1-1 format: the better seed hosts games 1, 2, 5 and 7, and in the Finals the better record does.

**A shortcut that's exact:** playing all seven games always picks the same winner as stopping at four wins. So each series is simulated in one step, as wins in 4 home games plus 3 road games.

- **The plan's example checks out:** 60% at home and 48% on the road wins the series **60.6%** of the time.
- **A test checks the simulator against this exact formula.**

## How it did on past seasons (`nba playoffs --backtest`)

For every season from 2006-07 to 2023-24 (2005-06 only trains the model), take a **December 1** snapshot (only games before then), simulate, and compare with what happened. A second snapshot on the day the play-in or playoffs start scores title odds with the regular season known.

**Strength uncertainty (tau)**, chosen on 2006-07 to 2018-19:

| Tau (points) | Playoff-spot Brier, tune | Playoff-spot Brier, validation | Champion's Dec 1 odds, tune | Champion's Dec 1 odds, validation |
|---|---|---|---|---|
| 0 | 0.120 | 0.151 | 29.0% | 20.2% |
| 1 | 0.117 | 0.149 | 27.1% | 19.4% |
| **2 (chosen)** | **0.114** | 0.145 | 24.0% | 17.5% |
| 3 | 0.115 | **0.143** | 20.8% | 15.4% |
| 4 | 0.120 | 0.144 | 17.9% | 13.1% |

- **How tau was chosen:** by the playoff-spot Brier on the tuning seasons. It covers 30 teams a season, so it's far less noisy than title odds, which hinge on one champion a year. That metric was chosen after seeing these results, to be open about it.
- **Title odds alone would favour tau = 0 on the tuning seasons,** because favourites won often from 2006 to 2018. On validation, tau = 2 has the best title Brier (0.0272).
- **Playoff spots:** from December 1, a playoff-spot Brier of 0.114 (tune) and 0.145 (validation). Guessing every team at 53% scores about 0.25.
- **Titles:** the eventual champion had been given 24% on December 1 on average (17.5% on validation). An even split among 30 teams would give 3.3%.
- **Wins:** projected records from December 1 miss by about 5 wins per team.
- **Validation is harder:** the 2020 bubble, the short 2020-21 season, and more parity.

All rows are in `reports/simulator_backtest.csv`.

## Playoff weighting: tested, not kept

The plan's idea: in the playoffs, rotations shorten and stars play more. So rate teams by their **top 8 players at playoff minutes**, keeping it only if it beats the plain model on past playoff games.

**The measure:** how much stronger a team gets when its top 8 share all 240 minutes (capped at 44 each), compared with its regular-season minutes split. Star-heavy teams gain most.
- **Example:** a star worth 0.004 per minute going from 34 to 40 minutes adds 0.024.
- **The adjustment:** playoff margin = plain margin + beta × (home boost − away boost), with beta fit on earlier seasons' playoff games only.

| Playoff games | Plain model | With top-8 weighting |
|---|---|---|
| Tuning seasons (831 games) | Brier 0.2125, 66.9% | Brier 0.2123, 66.1% |
| Validation (421 games) | Brier 0.2285, 65.6% | Brier 0.2282, 62.2% |

**It barely moves Brier and changes winners for the worse:** validation accuracy falls from 65.6% to 62.2% (14 fewer right of 421). Beta is also unstable from era to era (an average of about 74 on the tuning seasons and 124 on validation).

So the plan's v1 stands: no playoff-specific weighting. That's the "small samples" risk from the plan in action: an effect that looks real is mostly noise at about 80 playoff games a season. Results are in `reports/playoff_weighting.csv`.

## Wiring

- **`nba playoffs`** prints both conferences: projected record and range, then playoffs, play-in, second round, conference finals, Finals and title.
- **The dashboard's "Playoff odds" section** is a heat-mapped table per conference, replacing the greyed-out sidebar link.
- **`config.yaml`** gets a `simulator` section: 10,000 seasons, tau 2.
- **Live versus backtest snapshots:**
  - **Live (today):** every finished game counts as played, including one that ended today, and teams short of 82 get filler games.
  - **Backtests:** games on or after the snapshot are replayed as unknown, and seasons keep their real length (66 games in 2011-12, 72 in 2020-21, the cut-short 2019-20).

## Problems found along the way

| What happened | Fix |
|---|---|
| Filling every team to 82 games would have invented games in the short seasons | Filler is live-only |
| At the playoffs-start snapshot, strengths came only from future regular-season games, and there are none | Strengths come from each team's next game of any type; teams with none left use their last pre-game ratings |
| No regular-season games left made an empty list that broke an indexing step | Handled the empty case |
| A finished game from today would have been simulated again | Live snapshots count every finished game as played |
| Two tests were wrong: with no games played, all teams tie at 0–0, so seeds come out random | Test teams get fixed records |
| The two conference tables were too wide side by side and scrolled sideways | Stacked, East above West |

## What's next (Phase 6)
The NBA Cup simulator, covering group standings with margin tiebreakers and the overtime rule, the wild cards, and the knockout bracket through the final at Hinkle Fieldhouse on December 11. The quarterfinals start December 4.
