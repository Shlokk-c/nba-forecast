# nba-forecast

Predicts NBA regular-season games, playoff series and NBA Cup games. Runs entirely on a Mac using free data from stats.nba.com (via [`nba_api`](https://github.com/swar/nba_api)).

> Status: **Phase 1 of 8: data pipeline.** Models, simulators and the dashboard come next. See [PLAN.md](PLAN.md) for the full plan.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (it installs the right Python automatically).

```bash
uv sync
uv run nba update      # first run downloads 2004-05 to today: ~150 requests, about 15 minutes
```

## Commands

| Command | What it does |
|---|---|
| `uv run nba update` | Downloads anything new, stores it in `data/nba.sqlite`, and runs the data checks |
| `uv run nba update --rebuild` | Reprocesses every season from saved responses (no re-downloading) |
| `uv run nba status` | Games stored per season: regular season, play-in, playoffs, Cup, neutral-site |
| `uv run nba check` | Runs the data checks on their own |
| `uv run nba games LAL --last 10` | A team's recent games, to compare against nba.com |

## How the data stays trustworthy

- **Polite downloading:** at most one request every 1.5 seconds, slower retries on errors, and every response saved to `data/raw/` so nothing is downloaded twice.
- **Safe to re-run:** `nba update` rebuilds each season and swaps it in as a whole, in one transaction. Running it twice never duplicates anything, a scheduled game becomes final once it's played, and a cancelled or postponed game disappears.
- **Automatic checks after every update:**
  - every game has exactly one home and one away team
  - scores match the team totals
  - player points add up to team points
  - each finished season has the right number of games (1,230 normally; 990 in 2011-12, 1,059 in 2019-20, 1,080 in 2020-21)
  - each finished NBA Cup has 67 games
  - every city a game was played in is a known home or neutral venue
  - every team has a home-arena location

## Data and terms

Raw data and the database stay on your machine (`data/` is gitignored) and are not redistributed. Data comes from stats.nba.com for personal, non-commercial use. Basketball-Reference is not used as a data source; its terms prohibit using its data for prediction models.

## Tests

```bash
uv run pytest
```

The tests use small hand-made examples and a fake stats.nba.com, so they never touch the network.
