# Phase 6 walkthrough: the NBA Cup simulator

What got built, how it checks out against the real Cup, and what three past tournaments can and can't tell us.

*The numbers in this walkthrough are from when Phase 6 was built (Nov 2026); [RESULTS.md](../RESULTS.md) has the current ones.*

## Try it

```bash
uv run nba cup                 # group standings (Cup rules), the knockout field, each team's odds
uv run nba dashboard           # the new "NBA Cup knockout bracket" section
uv run pytest                  # 120 tests, no network needed
```

`nba cup --backtest` replays the 2023, 2024 and 2025 Cups (a couple of minutes). It isn't in this list because it overwrites `reports/cup_backtest.csv` and looks at two test seasons again (see note 3 in [RESULTS](../RESULTS.md)).

## This year's Cup (as of Nov 28, 2026)

The group stage is over, so the field comes from the real results:

| Seed | East | West |
|---|---|---|
| 1 | Detroit | Dallas |
| 2 | Atlanta | Portland |
| 3 | Philadelphia | Memphis |
| 4 (wild card) | Boston | San Antonio |

**Quarterfinals (Dec 4–5, the better seed hosts):** Boston at Detroit, Philadelphia at Atlanta, San Antonio at Dallas, Memphis at Portland.

**Final:** December 11 at Hinkle Fieldhouse, Indianapolis.

| Team | Win QF | Win SF | Win the Cup |
|---|---|---|---|
| San Antonio | 72% | 42% | **26%** |
| Portland | 62% | 31% | 17% |
| Detroit | 51% | 32% | 15% |
| Boston | 49% | 28% | 14% |
| Atlanta | 53% | 21% | 8% |
| Philadelphia | 47% | 18% | 7% |
| Memphis | 38% | 16% | 7% |
| Dallas | 28% | 11% | 4% |

- **San Antonio** is a wild card but the strongest team in the field, so it's the favourite even though it plays its quarterfinal on the road.
- **Philadelphia's odds don't include its missing stars,** because no injury report exists yet for December 4. When the game day comes, `nba today` will use that day's report.

## The check that matters: does it get the real field right?

From the real group results and the Cup's tiebreakers, the code works out the eight quarterfinalists and who hosts each game, then compares them with the knockout games the NBA actually played or scheduled:

| Cup | Result | Quarterfinals reproduced |
|---|---|---|
| 2023 | **match** | Bucks vs Knicks, Pacers vs Celtics, Lakers vs Suns, Kings vs Pelicans |
| 2024 | **match** | Bucks vs Magic, Knicks vs Hawks, Thunder vs Mavericks, Rockets vs Warriors |
| 2025 | **match** | Magic vs Heat, Raptors vs Knicks, Thunder vs Suns, Lakers vs Spurs |
| 2026 | **match** | the four games on the schedule today |

All four matched exactly, home teams included. That's the plan's risk-table check ("test cases from real Cup standings") passing on every Cup there has been.

## How it works (`sim/cup.py`)

### Group standings, with the Cup's rules
Ties are broken in this order:
1. head-to-head among the tied teams
2. point differential in group games
3. total points in group games
4. last season's regular-season record
5. a random draw

- **Every group team is listed,** at 0–0 until its first group game, so the table isn't empty before the Cup starts. Until every team has played the same number of games, teams are ranked by wins, then fewer losses (1–0, then 0–0, then 0–1), before the tiebreakers below. At the end of the group stage that changes nothing.
- **The overtime rule:** overtime points don't count, so an overtime game counts as **0** point differential.
  - **Example:** a 130–120 double-overtime win adds nothing to the winner's differential.
- **Estimated total points:** total points also count regulation only, and box scores only have final totals. When regulation ended both teams had the same score, so that score is estimated as the lower final score minus 10 points per overtime period.
  - Total points is the third tiebreaker. It didn't decide any of the four real fields above.
- **Example from this year, West Group C:** Portland and San Antonio both went 3–1. San Antonio has the better point differential (+51 vs +34), but Portland won their game, and head-to-head comes first, so Portland wins the group and San Antonio becomes the wild card.

### The knockout field
- **Seeds 1–3** are the three group winners in each conference, ordered by record, then differential, total points and last season's record.
- **Seed 4** is the best second-place team, ordered the same way, without head-to-head.
- **Quarterfinals:** 1 hosts 4 and 2 hosts 3.

### Simulating
**Group games simulate margins, not just winners,** because point differential decides many wild cards.
- **Each game:** the predicted margin plus noise of about 14 points (the margin model's margin_sigma), rounded to whole points.
- **Overtime:** a margin that rounds to 0 means overtime, so a winner is picked and 0 differential is recorded.
- **Once the group stage is over,** the standings are fixed and only the knockouts are simulated.

**Knockout games only need winners.** They use the same calibrated win chances as everything else.
- **Quarterfinals:** at the better seed.
- **Semifinals:** at the better seed in 2026. In 2023–2025 they were in Las Vegas (neutral), and backtests use each season's own rule.
- **Final:** neutral, except Indiana would get half the usual home edge at Hinkle Fieldhouse.

**Team strength and its uncertainty** come from the same snapshot as the season simulator (Phase 5): earlier games only, with a random strength shift of 2 points per simulated tournament.

### Do teams run up the score in Cup games?
The plan said to widen the noise if Cup margins swing more than normal games.

**Measured on 2023-24 to 2026-27:** how far actual margins landed from the model's prediction. Three of those four seasons are test seasons, so this used 2,729 of the final test's games before the final test was run (see note 3 in [RESULTS](../RESULTS.md)); it changed nothing.

| Games | Count | Spread of misses |
|---|---|---|
| Cup group games | 240 | 13.05 points |
| Other regular-season games | 3,713 | 14.17 points |

**Ratio: 0.92** (95% range 0.83–1.01). Cup games aren't more lopsided; if anything they're slightly *less* scattered. So the noise is not widened.

## The backtest: three tournaments can't settle much

For each past Cup, two snapshots:
- **"group start"**, which simulates everything
- **"knockouts start"**, when the field is known

| Snapshot (2023–2025 average) | Quarterfinalist Brier | Champion's odds | Equal-odds comparison |
|---|---|---|---|
| Group start | 0.186 | 3.3% | 0.196 for quarterfinalists; 3.3% for the champion |
| Knockouts start | — | 10.3% | 12.5% (each of 8 equal) |

**The champions, and the odds they had when the knockouts started:**

| Cup | Champion | Odds |
|---|---|---|
| 2023 | Lakers | 8% |
| 2024 | Bucks | 7% |
| 2025 | Knicks | 16% |

Equal odds would give each of the 8 teams 12.5%. Each figure comes from 4,000 simulated tournaments, so it is good to about half a point.

**The honest read:**
- **Group stage:** a little better than chance at picking quarterfinalists. Four games per team is close to a coin toss.
- **Champions:** two of the three were long shots, so on these three tournaments the model does worse than giving every quarterfinalist an equal 12.5%.
- **Why that's not enough to judge:** single-game knockouts are very random, and three champions is far too few to tell a good model from a bad one. It's the "small Cup samples" risk from the plan.
- **Strength uncertainty:** a larger value (tau = 4) scores slightly better on these three, but tuning on three tournaments would be fitting noise. The Cup keeps tau = 2, which was backtested on 18 seasons.

All rows are in `reports/cup_backtest.csv`.

## Wiring

- **`nba cup`** prints each group's standings (W–L, Cup differential, points), the seeded field with each team's chance to win its quarterfinal, its semifinal and the Cup, and the quarterfinal matchups.
- **The dashboard's "NBA Cup" section** follows the mockup's bracket:
  - the quarterfinals with each team's chance
  - the likeliest finalist pair from each conference
  - a "most likely champion" card
  - a heat-mapped odds table
  - *Changed in Dec 2026:* the semifinal column now shows the likeliest matchup (the likelier winner of each quarterfinal), since the two likeliest finalists from a conference can meet in a quarterfinal. Once a knockout game is played, the section shows its real score, then leads with the champion once the final is played, and the odds table keeps the odds from before the knockouts, with how far each team got.
- **On the days themselves:** Cup knockout games already appear in `nba today` (tagged "Cup") with that day's injury report, and they're locked to the prediction log like any other game.

## Problems found along the way

| What happened | Fix |
|---|---|
| The input table had no Cup group or overtime count for each game | Both added to the game loader and the inputs table |
| Rebuilding the standings in every simulated run was slow (about 3 ms each) | Once the group stage is over, the standings are worked out once |
| The first tiebreak test had leftover scratch lines | Rewritten so each step tests one tiebreaker |

## What's next (Phase 7)
Dashboard polish and the README:
- every section matching the mockup at laptop and phone widths
- screenshots in the README
- the one-time **final test** on the locked 2024-25 to 2026-27 seasons, which has never been run
