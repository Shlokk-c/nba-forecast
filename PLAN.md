# NBA Forecasting Model: Final Plan

Predicts NBA regular-season games, playoff series and NBA Cup games. Runs entirely on a Mac using free data. Planned for GitHub at `Shlokk-c/nba-forecast`.

Status: **complete. All phases (0–7) done, then margin2 (Phase 8) and the automatic daily update. Final test on 2024-25 to 2026-27: 67.4% accuracy, Brier 0.206 (Elo 66.7%, 0.210). See docs/RESULTS.md.** This is the plan, with results added as each phase finished. Its estimates (request counts, Elo settings, file layout, example commands) were later replaced by what was built and measured; README and RESULTS have the current facts.

---

## 0. Decisions already made

| Decision | Choice | Why |
|---|---|---|
| Main data source | `nba_api` (reads stats.nba.com) | Free and has everything the project needs. Basketball-Reference's terms ban using its data for prediction models. |
| Storage | One SQLite file, `data/nba.sqlite` | Built into Python, a single file, and you can open it with any SQLite viewer. |
| First model | Elo | Simple, hard to get wrong, and the standard benchmark. |
| Second model | Ridge regression on a predicted point margin | Each input gets one readable number of points (for example, "back-to-back = −1.8"). |
| History | 2004-05 season to today | About 22 seasons; covers today's style of play after the 2004 rule changes. |
| Interface | Command-line tool plus a dark, "mission control" style dashboard that opens in a browser tab | You see the model at a glance; the dashboard grows a page per phase (see section 6). |
| Commits | Your git identity only, with no co-author line | Your repo. The README's "How it was built" credits Claude Code. |
| Raw data on GitHub | Never (`data/` is gitignored) | Respects NBA.com terms and keeps the repo small. |

---

## 1. Data

### Sources

| Source | What it gives | Rules followed |
|---|---|---|
| **`nba_api`** | Results, team and player box scores, schedule, today's scoreboard, PIE (the NBA's own player impact stat) | No published rate limit. At most one request every 1–2 seconds, a back-off on errors, and every raw response saved so nothing is downloaded twice. Personal, non-commercial use only. |
| **NBA official injury report** (PDFs) | Each player's status for each game: Out, Doubtful, Questionable, Probable | Public. *Phase 4:* the archive reaches back to the 2018-19 season; every report since 2019-20 is fetched (one request per 1.5 s) and saved. |
| **Arena table** (a hand-written CSV) | Latitude, longitude and time zone for 30 arenas plus Hinkle Fieldhouse | Plain facts, about 31 rows. |
| **Vegas lines** (benchmark only) | Closing spread and moneyline | *Phase 4:* no free, terms-clean history (Kaggle needs your account and was mostly scraped; clean sources are paid). Fallback: `nba odds FILE.csv` imports a file you download yourself. Optional: The Odds API's free tier for logging lines from now on. |
| **Basketball-Reference** | Manual sanity checks in a browser only | Never scraped and never used as model input. |

**Why downloading history is cheap:** one request returns every team's box score for a season, and one more returns every player's. All 22 seasons take about 45 requests.

### What is stored

- **`games`:** date, home and away teams, scores, and game type (regular season, play-in, playoffs, Cup group, Cup knockout, Cup final), plus whether it was at a neutral site.
- **`team_box`:** per-game shooting, rebounds, turnovers and free throws. Possessions, offensive and defensive rating, pace and the four factors are computed from them. Example: 118 points on 98 possessions is an offensive rating of 120.4.
- **`player_box`:** minutes and PIE for each player in each game.
- **`schedule`:** future games.
- **`injuries`:** player, game and status, with the time the report was published.
- **`arenas`:** location and time zone.
- **`franchises`:** maps old team names to current ones (Seattle → OKC, New Jersey → Brooklyn, New Orleans Hornets → Pelicans, Bobcats → Hornets).
- **`predictions`:** append-only; every prediction is saved before tip-off.
- **`odds`:** Vegas lines, if available.

### Keeping it updated

`nba update` fetches yesterday's results, today's schedule and the latest injury report. Running it twice is safe. Data checks run after every update:
- every game has exactly two team rows
- points add up
- each season has the right number of games: 1,230 in a normal season, 990 in the 66-game 2011-12 and 1,080 in 2020-21. 2019-20 was cut short, so it is checked against its own known count.

---

## 2. The no-peeking rule (built in from day one)

This is the bug from the obstacle story. It is the most common way sports models fool their builders, so it is designed out from the start.

**The rule:** a prediction for a game on date D may only use games that finished before date D.

**How it's enforced:**
1. **Every input records the latest game date it actually used**, not just a date label. A check compares that date with tip-off.
2. **Ratings are refit day by day using only earlier games** (an "expanding window"). They are never computed once from the whole season.
3. **Shuffle-the-future test:** scramble every result after a game and confirm its prediction doesn't change. It runs automatically as part of the test suite.
4. **Splits by date, never random shuffles.** A model is never trained on March and then tested on November.
5. **Too-good warning:** backtest accuracy above about 70% is treated as a bug until proven otherwise.

---

## 3. Models

### Level 1: Elo (the baseline)

Every team starts at 1500. The winner takes points from the loser. Upsets and bigger wins move more points.

- **Win probability:** `1 / (1 + 10^(-(home Elo − away Elo + home court) / 400))`
- **Home court:** about 70 Elo points, tuned in testing. Neutral-site games get 0. *Phase 2 finding:* home teams won ~60% through 2018 but ~55% since, so home court now learns from results (it went from ~90 Elo points in 2009 to ~37 now). See `docs/walkthroughs/phase-2-elo.md`.
- **Margin of victory:** bigger wins count more, with diminishing returns: `(margin + 3)^0.8 / (7.5 + 0.006 × Elo gap)`.
- **Between seasons:** each rating moves 25% of the way back to average.
- **Point spread:** Elo gap ÷ ~28.
- **Example:** Boston 1650 hosts Charlotte 1450. The gap is 200 + 70 = 270, so Boston wins **82.6%** of the time and the spread is **Boston −9.6**.

### Level 2: Margin model

Predict the final score margin from a few readable inputs. Each input is kept only if it improves the backtest.

*Phase 3 result:* kept strength, form, rest and the Elo gap; four factors, travel and pace added nothing (`reports/margin_inputs.csv`). Validation Brier 0.221 vs Elo 0.222. See `docs/walkthroughs/phase-3-margin.md`.

1. **Opponent-adjusted net rating:** team strength corrected for schedule, refit day by day as in section 2. Early-season values are blended with last season's.
2. **Four factors:** shooting (eFG%), turnovers (TOV%), offensive rebounding (ORB%) and free-throw rate.
3. **Pace:** a faster game means bigger swings in margin.
4. **Recent form:** last-10-game net rating compared with the season figure.
5. **Rest:** days off, plus a back-to-back flag for each team.
6. **Travel:** miles flown and time zones crossed. Example: Miami → Portland is about 2,700 miles and 3 time zones.
7. **Injuries:** expected minutes × PIE for each missing player, which estimates how many points of strength the team loses. *Phase 4 result:* validation Brier 0.2209 → 0.2189 using the pre-game report; hindsight would have claimed 0.2182, overstating the gain by about a third (about a quarter of the gain it shows isn't real). See `docs/walkthroughs/phase-4-injuries.md`.
8. **Elo gap.**

**From margin to win probability:** NBA games miss their expected margin by about 12.5 points (one standard deviation), so `P(win) = NormalCDF(predicted margin / 12.5)`.
- **Example:** a home team predicted to win by 5 wins **65.5%** of the time, with a spread of −5.
- This also produces a full spread of possible margins, which the Cup simulator needs.

**No black-box models** (such as gradient boosting) unless the simple model has clearly stopped improving, and only if it beats the simple model on the locked test seasons.

---

## 4. The three game types

### Regular season

Each game gets a win probability, a spread, a predicted score, and the top reasons behind the pick.

### Playoffs

- **Series:** simulated game by game with the 2-2-1-1-1 format. The higher seed hosts games 1, 2, 5 and 7. Each game is a weighted coin flip using that game's probability, and the whole series is played out 20,000 times.
  - **Example:** a team that wins 60% at home and 48% on the road wins the series **60.6%** of the time.
- **Title odds:** simulate the rest of the regular season, then the play-in for seeds 7–10, then every round, 10,000 times.
- **Seeding tiebreakers:** v1 uses head-to-head, then conference record, then a random draw. This is a known simplification.
- **Playoff-specific weighting:** none in v1. Phase 5 tests a version that rates teams by their top 8 players at playoff-style minutes, and keeps it only if it beats the plain model on about 15 seasons of playoff games. Matchup effects are skipped because there are too few games to measure them. *Phase 5 result:* not kept; Brier barely moved and validation accuracy fell from 65.6% to 62.2% (`reports/playoff_weighting.csv`). Team-strength uncertainty in the simulator: 2 points, picked by backtest. See `docs/walkthroughs/phase-5-playoffs.md`.

### NBA Cup (2026 format, checked on nba.com)

**Format:**
- **Groups:** 6 groups of 5, three per conference.
- **Group games:** 4 per team, 2 at home and 2 away. Group play ran Oct 30 – Nov 27.
- **Who advances:** the 6 group winners plus 1 wild card per conference. The wild card is the best second-place team.
- **Group tiebreakers, in order:**
  1. Head-to-head
  2. Group point differential
  3. Group total points
  4. Previous season's record
  5. Random draw
- **Overtime rule:** overtime points don't count, and an overtime game counts as 0 point differential.
- **Wild-card tiebreakers:** the same list without head-to-head.
- **Knockouts:** quarterfinals and semifinals at the higher seed's arena. The final is Dec 11 at Hinkle Fieldhouse, Indianapolis.
- **Standings:** every Cup game counts in the regular-season standings except the final.
- **What changed:** from memory, earlier Cups held the semifinals and final in Las Vegas. Backtests use each season's own rules.

**How the model handles it:**
- **It simulates margins, not just winners.** Point differential is the second tiebreaker, and it often decides the wild card. Each game's margin is drawn as predicted margin + random noise.
- **Overtime falls out naturally.** A simulated margin that rounds to 0 means overtime: a winner is picked and 0 differential is recorded.
- **Running up the score:** Phase 6 tests whether Cup margins vary more than normal games, and widens the noise if they do. *Phase 6 result:* they don't (spread ratio 0.92, 95% range 0.83–1.01, measured on 2023-24 to 2026-27, mostly test-season games; see RESULTS note 3), so no widening. Computed knockout fields match the real ones for 2023–2026. See `docs/walkthroughs/phase-6-cup.md`.
- **Final venue:** the final gets no home court, except that the Pacers would get partial home court at Hinkle.
- **Live updates:** completed group games are kept as real results, and only the remaining games are simulated.

---

## 5. Testing it honestly

**Walk-forward backtest:** replay history one day at a time under the no-peeking rule. The margin model is retrained at the start of each season on earlier seasons only.

**Data splits:**
- **Tune:** 2005–2018.
- **Validate:** 2019–2023.
- **Final test:** 2024–2026, run once at the end and not touched before.

**Special seasons:** 2020 bubble games are marked neutral-site, and 2020-21 is flagged for limited fans.

**Metrics:**
- **Accuracy:** how often the favorite won.
- **Brier score:** the average of (probability − result)². A coin flip scores 0.25; lower is better.
- **Log loss:** punishes confident misses harder. A coin flip scores 0.693.
- **Spread error:** average points missed.
- **Calibration chart:** of the games the model called at about 70%, did about 70% go that way?

**Benchmarks:** always picking the home team, plain Elo, and Vegas closing lines if the free data checks out.

**Realistic targets** (approximate; Phase 2 measures the real ones):

| Model | Accuracy | Brier |
|---|---|---|
| Home team | ~55–58% | — |
| Good Elo | ~65–66% | ~0.21 |
| Good stats model (the goal) | ~66–68% | ~0.205 |
| Vegas closing line | ~68–70% | ~0.20 |

Beating Vegas is very unlikely. Success means clearly beating Elo, getting close to Vegas, and being well calibrated.

**Experiment log:** every backtest run is appended to `reports/experiments.csv` with the date, settings and scores, so nothing can be quietly cherry-picked.

---

## 6. Output

| Command | What it does |
|---|---|
| `nba update` | Fetches the latest data and runs the data checks |
| `nba today` | Tonight's games: probabilities, spreads and the top reasons (for example, "DEN −4.5: +3.1 strength, +2.4 home, −1.0 back-to-back") |
| `nba playoffs` | Odds for each team to reach each round and win the title |
| `nba cup` | Group, knockout and Cup-win odds |
| `nba backtest --model elo --seasons 2015-2023` | Metrics plus a calibration chart, saved to `reports/` (2024 on are the locked test seasons) |
| `nba log` | Rolling accuracy and Brier score of live predictions |

- **Prediction log:** saved before tip-off, never edited. Results are joined in afterward. It is a second honest test alongside the backtest.

### Dashboard

`nba dashboard` starts a small local server and opens the dashboard in a browser tab at `http://localhost:8000`. Nothing goes online.

**Look:** dark "mission control" style. Near-black background with a faint grid, cyan highlights for the model's picks, monospace numbers, and a sidebar to jump between sections. The design target is `mockups/dashboard.html` (open it in any browser; all its numbers are made up).

**Sections, and the phase that adds each:**

| Section | What it shows | Arrives in |
|---|---|---|
| Header stats | Season pick record, Brier score, spread error, calibration gap | Phase 2 |
| Tonight | One card per game: win-probability bar, spread, projected score, top reasons, injury warnings | Phase 2 (reasons and injuries fill in through Phases 3–4) |
| Model health | Calibration chart and rolling Brier score against Elo and always-home | Phase 2 |
| Prediction log | Every locked prediction against the final score, hit or miss | Phase 2 |
| Playoff odds | Heat-mapped table: playoffs, each round, title | Phase 5 |
| NBA Cup | Group standings, knockout bracket with win odds for each game, Cup-win table | Phase 6 |
| Status sidebar | Data last synced, games stored, whether the no-peeking tests pass | Phase 2 |

**How it's built (kept understandable):**
- **Back end:** FastAPI, a small Python web framework. It reads `nba.sqlite` and serves the numbers as JSON (structured data the page can read), for example `/api/tonight` or `/api/playoffs`.
- **Front end:** one plain HTML page with CSS for the look and a small amount of JavaScript to fetch the numbers and draw the charts. No React and no build step: you can open the files and read them top to bottom.
- **Charts:** drawn with a small charting library loaded in the page, or as plain SVG like the mockup.
- **Why not Streamlit** (the original plan): Streamlit is Python-only and quicker, but its look is hard to customize, and you want a specific futuristic style. Streamlit stays the fallback if the custom page becomes a time sink.

---

## 7. Project structure

```text
nba-forecast/
├── README.md              # what it is, setup, example output, results
├── PLAN.md                # this file
├── pyproject.toml         # Python 3.12, managed with uv (versions locked)
├── .gitignore             # data/, .venv/, reports/raw/
├── config.yaml            # every tunable number in one place
├── src/nbaforecast/
│   ├── data/              # fetch.py, store.py, validate.py, injuries.py, arenas.csv
│   ├── features/          # team_strength.py, rest_travel.py, availability.py
│   ├── models/            # elo.py, margin.py, probability.py
│   ├── sim/               # season.py, playoffs.py, cup.py
│   ├── eval/              # backtest.py, metrics.py, calibration.py
│   ├── cli.py
│   └── dashboard/         # server.py (FastAPI), static/index.html, style.css, app.js
├── mockups/               # dashboard.html: the design target, sample data only
├── tests/                 # Elo math, data checks, no-peeking tests, tiebreakers
├── docs/                  # METHODOLOGY.md, RESULTS.md
├── reports/               # backtest charts, experiments.csv
└── data/                  # nba.sqlite + raw response cache (gitignored)
```

**Libraries:** nba_api, pandas, numpy, scipy, scikit-learn, typer, rich, matplotlib, fastapi, uvicorn (runs the local server), pytest.

---

## 8. Roadmap

Every phase ends with something you can run, tests passing, and a plain-English walkthrough. **Nothing moves to the next phase without your OK.**

| # | Phase | Done when | Part-time estimate | Claude working time |
|---|---|---|---|---|
| 0 | Setup | `git init`, uv project, `nba --help` works, repo pushed to GitHub | 1–2 hrs | ~15 min |
| 1 | Data pipeline | `nba update` fills SQLite from 2004-05 to today; data checks pass; a team's last 10 games match nba.com | ~1 week | 1–2 hrs |
| 2 | Elo + backtest harness + first dashboard | `nba backtest --model elo` beats the home-team benchmark with a calibration chart; no-peeking tests in place; `nba today` works; `nba dashboard` opens with Tonight, Model health and the prediction log | ~1–1.5 weeks | 2–2.5 hrs |
| 3 | Margin model | Inputs added one at a time, with a table of what each contributed | 1–2 weeks | 1.5–2.5 hrs |
| 4 | Injuries + Vegas | Injury adjustment working; Vegas benchmark or a documented fallback | 1–2 weeks | 2–3 hrs |
| 5 | Season + playoff simulator | `nba playoffs` with play-in and 2-2-1-1-1; playoff weighting tested | ~1 week | 1–1.5 hrs |
| 6 | Cup simulator | `nba cup` with margins, the overtime rule and tiebreakers; backtested on 2023–2025 | 3–5 days | 1–1.5 hrs |
| 7 | Dashboard polish + README | Dashboard matches the mockup's look on every section, works at laptop and phone widths; README with screenshots and final test-season results | 3–5 days | 1–1.5 hrs |

**Total:** about 6.5–9.5 weeks part-time, or about 9–15 hours of Claude's working time over 2–4 days if you review each phase the same day. Your reviews set the pace.

**Bonus:** a quick Elo-only pick for Cup knockout games (Dec 4–11) is possible right after Phase 2, if there's time.

---

## 9. Risks and how they're handled

| Risk | What it looks like | How it's handled |
|---|---|---|
| **Peeking at future results** | The backtest looks too good | The no-peeking rule (section 2): input date checks, day-by-day refits, the shuffle-the-future test, the too-good warning |
| **stats.nba.com problems** | Timeouts, blocks, changed data format | Raw response cache, slow requests, locked package version; if blocked, resume tomorrow from the cache |
| **Silent data errors** | Duplicate games, broken franchise history, the Cup final counted as a regular-season game | Data checks after every update; franchise table; game-type field |
| **Missing injury history** | Reports only exist from about 2021-22 | Older seasons infer absences from players with 0 minutes; on 2021+ seasons, measure how much that shortcut flatters the results and report it |
| **Overfitting** | Tuning until the results look good | Locked test seasons, experiment log, inputs kept only if they help on validation seasons |
| **Simulator logic bugs** | Wrong home-game order or tiebreaker order | Test cases from real 2023–2025 Cup standings; simulated series results compared with history |
| **Small playoff and Cup samples** | "Effects" that are really noise | A high bar: adjustments must beat the plain model on held-out seasons |
| **No free Vegas history** | No historical benchmark | Fall back to the home-team and Elo benchmarks; log lines from now on if you get an Odds API key |
| **Dashboard polish eats the schedule** | Hours spent on visual tweaks instead of the model | The dashboard only shows what the model already produces; styling is fixed to the mockup; polish waits for Phase 7 |
| **The project keeps growing** | New ideas mid-phase | A fixed "done" test per phase; new ideas go in `BACKLOG.md` until after Phase 7 |

---

## 10. Open choices (defaults chosen; say if you want otherwise)

1. **Repo name:** `nba-forecast`. This folder can stay named "NBA Model" locally.
2. **Odds API key:** skipped unless you want to sign up for one.
3. **Your old NBA model:** if you share it, its peeking bug can be confirmed and its effect on the results measured. That's a real before-and-after for your obstacle story. It's optional and separate from this build.

---

## After the plan

A challenger game model, margin2, was added after Phase 7. It is locked next to the margin model and replaces it only under the agreed switch rule, judged in the live prediction log. See `docs/walkthroughs/phase-8-margin2.md`.

An automatic daily update (macOS launchd) came next. It runs what `nba update` does about an hour before the first tip, under the same lock rule. See `docs/walkthroughs/automatic-update.md`.
