# Phase 4 walkthrough: injuries, and the Vegas question

What got built, what the injury report adds, how much hindsight would have flattered it, and what happened with Vegas.

*The numbers in this walkthrough are from when Phase 4 was built (Nov 2026); [RESULTS.md](../RESULTS.md) has the current ones.*

## Try it

```bash
uv run nba injuries                 # fetch today's newest official injury report
uv run nba today                    # forecasts now list who's out and what each absence costs, in points
uv run nba inputs                   # the add-one-input table, plus the report-vs-hindsight comparison
uv run nba backtest                 # validation scores, now with injuries
uv run nba injuries --backfill      # download every past report since 2019-20 (about an hour the first time)
uv run nba odds lines.csv           # import Vegas lines you downloaded yourself (format below)
uv run pytest                       # 106 tests, no network needed
```

## The results

**Validation seasons, 2019-20 to 2023-24 (6,276 games):**

| Model | Picks right | Brier | Log loss | Spread error |
|---|---|---|---|---|
| **Margin model with injuries** | **64.7%** | **0.219** | **0.627** | **10.7 pts** |
| Margin model, Phase 3 (no injuries) | 64.1% | 0.221 | 0.632 | 10.8 pts |
| Elo | 64.0% | 0.222 | 0.634 | 10.8 pts |
| Always home | 55.4% | 0.247 | 0.688 | — |

- **It beats Elo in every validation season now.** In Phase 3 it only tied in two of them.
- **Injuries are the biggest single gain so far:** on the validation seasons, from the real reports, they lowered Brier by 0.0020, slightly more than form, rest and the Elo gap together (0.0018) and about twice the Phase 3 model's whole lead over Elo (0.0010). On the tuning seasons they look bigger next to the Phase 3 inputs (0.0016 against 0.0011), but those seasons can only use who actually sat, which overstates it.
- **Calibration gap: 1.1%.**
- **No-peeking check on real data:** pass. Every input, including player values, was rebuilt from scrambled future box scores.

## How much hindsight flatters the backtest

Historical box scores show who *didn't play*, but before tip-off you only know who's *listed* as out. Coaches rest players late, players are scratched in warm-ups, and some "Questionable" players sit. A backtest built on who actually sat quietly uses that after-the-fact knowledge.

The plan said to measure this on the seasons that have official reports. The archive turned out to reach back to the 2018-19 season, further than expected, so all five validation seasons could be measured:

| On 2019–2023 (6,276 games) | Brier | Picks right | Spread error |
|---|---|---|---|
| No injuries | 0.2209 | 64.1% | 10.78 |
| **Injuries from the pre-game report** (what a forecast can know) | **0.2189** | **64.7%** | **10.69** |
| Injuries by hindsight (who actually sat) | 0.2182 | 65.1% | 10.68 |

- **About a quarter of the apparent gain is fake.** Hindsight says injuries improve Brier by 0.0026 (0.0027 from the rounded table above); the honest report-based number is 0.0020.
- **Accuracy is overstated too:** hindsight says 65.1%, the report says 64.7%.
- **The report version is what the model uses.** Hindsight exists only for this comparison, saved in `reports/injury_hindsight.csv`.
- **Coverage:** 99.9% of validation games (6,267 of 6,276) had a report published at least 30 minutes before tip-off.

## How it works

### 1. The official injury report (`data/injuries.py`)
The NBA publishes a PDF listing each team's Out, Doubtful, Questionable and Probable players. This season that's every 15 minutes. Old reports stay online at predictable addresses.

- **Fetching:** one request every 1.5 seconds, each report saved to `data/raw/injuries/`. Up to three downloads can be in flight, because each old report takes about 6 seconds to arrive, but they still start at least 1.5 seconds apart. The requests identify themselves honestly; nothing gets around any blocking.
- **Which reports:** the 5 PM report for every game day, plus 11 AM on days with a game before 6 PM ET. The validation seasons took 1,199 reports. Every game day had its 5 PM report; 86 days with an early game had no 11 AM report.
- **Reading a PDF:** each word is placed in a column by its position on the page, using the header row. A team or game is printed once and applies to the rows below it.
- **Three formats turned up and are all handled:**
  - 2019-20, which has extra "Category" and "Previous Status" columns
  - 2020-21 to 2025-26
  - this season, which drops the spaces from names ("PorterJr.,Kevin")
- **Matching:**
  - **Teams** match by nickname ("Philadelphia 76ers" → 76ers). A name that wraps onto two lines falls back to the city. A team that hasn't played yet that season (all of them on opening night) matches under its latest earlier name, because a season's team names come from its games.
  - **Players** match by name: "Bagley III, Marvin" and "Marvin Bagley III" both become `marvinbagleyiii`, and accents are ignored, so Schröder matches Schroder.
  - **What stays unmatched:** about 1.5% of player listings, almost all two-way and G League players who have never played an NBA minute, so they have no value to lose.
- **Each report's own publish time is stored.** A forecast uses only the latest report published at least 30 minutes before tip-off.

### 2. Player value (`features/availability.py`)
**PIE (Player Impact Estimate)**, the NBA's all-in-one box-score stat, is a player's share of everything good and bad that happened in his games. An average player is about 0.10.

**Value lost when he sits** = (PIE − 0.07) × usual minutes ÷ 48, where 0.07 is a replacement-level fill-in.

- **Example:** a star at PIE 0.18 playing 36 minutes is worth 0.083. The model's weight is about 78 points per unit, so that star sitting costs his team about **6.5 points**.
- **Built one date at a time:** like everything else, a player's value uses only games from earlier dates. Early in a season, last season's PIE counts as 10 games' worth.

### 3. Who counts as missing
A **regular** (played in 40% of his team's games this season, or 3 of the last 5) who is listed **Out or Doubtful**.

- **Questionable doesn't count.** Many questionable players play, so it was left out as a judgment call. It's one place a future phase could find more.
- **A player out for weeks stays "missing"** while he's still a regular, because the team's season-long strength rating still includes the games he played.

### 4. In the margin model
- **One input:** the away team's lost value minus the home team's.
- **Its weight is learned from hindsight absences,** because that's the only kind before 2019.
- **Forecasts use the report.** The weight is steady from season to season, between 70 and 81 points per unit.

**Tonight's example:** Philadelphia at Houston.
- Philadelphia lists LeBron James (−1.8), Joel Embiid (−1.5) and Jaylen Brown (−1.3) as out.
- That's **+4.5 for Houston**, the biggest reason in the forecast. Houston goes from 61% (Elo) to 82%.

### 5. Wiring
- **`nba update`** fetches the newest report before locking today's forecasts.
- **`nba today`** lists each team's missing regulars with the points they cost. It also says when a game has no report 30+ minutes before tip yet.
- **The dashboard cards** show "⚠ PHI out: LeBron James −1.8, Joel Embiid −1.5, Jaylen Brown −1.3".
- **The three margin forecasts locked earlier tonight came from the Phase 3 model**, without injuries, and stay exactly as saved: locked forecasts are never edited. Each saved row records the settings it was made with.

## Vegas: the documented fallback

The plan's goal was Vegas closing lines as a benchmark "if the free data checks out." It doesn't, cleanly:
- **The Kaggle datasets** need a Kaggle account to download, which only you can create. Most were scraped from betting sites with unclear terms.
- **The clean, licensed sources** (Princeton's database, SportsDataIO, commercial packs) cost money.
- **The Odds API's free tier** needs you to sign up for a key, and only logs lines from now on. It was an open choice in the plan, skipped by default.

**So, as the plan's risk table said:** the benchmarks stay always-home and Elo. There's also a ready importer for the day you have a lines file:

```
date,home,away,home_spread,home_moneyline,away_moneyline
2023-01-10,PHI,DET,-11.5,-800,550
```

`uv run nba odds lines.csv` matches each line to a stored game, accepting a date one day either side.

**After that, `nba backtest` adds an "Against Vegas" table** on the games that have a line. The win chance comes from:
- **the moneyline**, with the bookmaker's margin removed. Example: −800 / +550 → 85.2%.
- **the spread** if there's no moneyline: NormalCDF(−spread ÷ 12.5).

For reference, the plan's estimate for Vegas closing lines is about 68–70% accuracy and Brier about 0.20 (on older seasons). The model is at 64.7% and 0.219 on harder recent seasons, so it's still clearly behind the market, as the plan expected.

## Problems found along the way

| What happened | Fix |
|---|---|
| The archive's file names changed format this season (`05PM` → `05_00PM`), and old "05PM" files are really the 5:30 PM report | Both formats built from the date; each report's publish time is read from its own header |
| Reports read as plain text lost the spaces in names | Words are read with their positions and placed in columns |
| The page title was read as a team name on pages without a header row | Titles and "Page N of M" footers are skipped |
| "Schroder" on the report didn't match "Schröder" in box scores | Accents are ignored when matching names |
| 31% of 2019 listings didn't match a player: early 2019-20 reports have two extra columns | Those columns are recognized; unmatched fell to 5% (two-way and G League players) |
| "Minnesota Timberwolves" wrapped onto two lines | Fall back to matching by city |
| The first backfill would have taken about 4 hours (the server takes ~6 seconds per old report) | Up to three downloads in flight, still started at least 1.5 seconds apart |
| The dashboard took about 35 seconds to load the first time once injuries were added | Tonight's games and model health share one build of the inputs |

## What's next (Phase 5)
The season and playoff simulator. It will play out the rest of the regular season and the play-in, then every playoff round in the 2-2-1-1-1 format, 10,000 times, to give each team's odds of reaching each round and winning the title.
