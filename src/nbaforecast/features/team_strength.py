"""How good is each team going into a game? Built one date at a time, like Elo.

For every game, these inputs use only games from earlier dates (the no-peeking rule):

    adj_net    opponent-adjusted net rating, in points per game. Beating good teams
               counts more than beating bad ones. Example: two teams are both +5 per
               game, but one played the league's hardest schedule; it rates higher.
    four factors, each as the team's own figure minus what it allows:
               eFG%   shooting, with threes worth 1.5 twos
               TOV%   turnovers per possession (fewer is better)
               ORB%   share of its own misses a team rebounds
               FTr    free throws made per field-goal attempt
    form       average margin over the last 10 games minus the season average
    pace       expected possessions in the game (used for how spread out margins are)

Early in a season a team has played only a few games, so every figure starts from last
season's value, shrunk toward average, and counts as `prior_games` games' worth of
evidence. Example with prior_games = 10: after 5 games, a team's rating is about one
third this season's results and two thirds last season's; after 40 games, mostly this
season's.

The adjusted rating is a ridge regression refit every day:
    margin = home court + rating(home) - rating(away)
solved over this season's games so far, pulled toward last season's ratings.
"""

from collections import deque

import numpy as np
import pandas as pd

BOX_STATS = ["fgm", "fg3m", "fga", "fta", "ftm", "oreb", "dreb", "tov"]
FORM_GAMES = 10
STRENGTH_COLUMNS = [
    "game_id", "adj_home", "adj_away", "efg_diff", "tov_diff", "orb_diff", "ftr_diff",
    "form_diff", "form_home", "form_away", "pace", "strength_through",
]


def possessions(s: np.ndarray, o: np.ndarray) -> float:
    """Standard estimate: FGA - OREB + TOV + 0.44 x FTA, averaged over both teams."""
    own = s[2] - s[5] + s[7] + 0.44 * s[3]
    opp = o[2] - o[5] + o[7] + 0.44 * o[3]
    return 0.5 * (own + opp)


def four_factors(s: np.ndarray, o: np.ndarray) -> np.ndarray:
    """Net four factors (own minus allowed) from summed box scores: [eFG, TOV, ORB, FTr]."""
    fgm, fg3m, fga, fta, ftm, oreb, dreb, tov = s
    ofgm, ofg3m, ofga, ofta, oftm, ooreb, odreb, otov = o
    if fga <= 0 or ofga <= 0:
        return np.zeros(4)
    efg = (fgm + 0.5 * fg3m) / fga - (ofgm + 0.5 * ofg3m) / ofga
    tov_rate = otov / (ofga + 0.44 * ofta + otov) - tov / (fga + 0.44 * fta + tov)  # forcing more is good
    orb = oreb / (oreb + odreb) - ooreb / (ooreb + dreb)
    ftr = ftm / fga - oftm / ofga
    return np.array([efg, tov_rate, orb, ftr])


def strength_features(games: pd.DataFrame, team_box: pd.DataFrame, prior_games: float = 10.0,
                      carry_over: float = 0.6) -> pd.DataFrame:
    """One row per game (finished or scheduled) with the inputs above.

    `games` is the games table; `team_box` has one row per team per finished game.
    carry_over: share of last season's rating a team starts the new season with.
    """
    games = games.sort_values(["game_date", "game_id"])
    teams = sorted(set(games["home_team_id"]) | set(games["away_team_id"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    home_col = n

    box = {(r.game_id, r.team_id): np.array([getattr(r, c) for c in BOX_STATS], dtype=float)
           for r in team_box.itertuples(index=False)}

    rows = []
    season = None
    last_ratings = np.zeros(n + 1)
    last_ratings[home_col] = 3.0
    xtx = xty = prior = penalty = None
    ratings = last_ratings.copy()
    stats: dict[int, np.ndarray] = {}        # team -> summed own box stats (incl. prior)
    allowed: dict[int, np.ndarray] = {}      # team -> summed opponent box stats (incl. prior)
    poss: dict[int, list[float]] = {}        # team -> [possessions, games]
    last_stats, last_allowed, last_poss = {}, {}, {}
    margins: dict[int, list[float]] = {}     # team -> [sum, count] of margins this season
    recent: dict[int, deque] = {}
    last_result_date = None
    league_pace = 0.0
    dirty = False

    def start_season(new_season: int) -> None:
        nonlocal season, xtx, xty, prior, penalty, ratings, last_ratings, last_stats, last_allowed, last_poss, league_pace
        if season is not None:
            last_ratings = _solve(xtx, xty, prior, penalty)
            # Box stats carry over as per-game averages, scaled to prior_games games.
            last_stats = {t: s / max(poss[t][1] + prior_games, 1) for t, s in stats.items()}
            last_allowed = {t: s / max(poss[t][1] + prior_games, 1) for t, s in allowed.items()}
            last_poss = {t: p[0] / max(p[1], 1) for t, p in poss.items() if p[1]}
        season = new_season
        prior = np.append(carry_over * last_ratings[:n], last_ratings[home_col])
        penalty = np.full(n + 1, prior_games)
        xtx = np.diag(np.zeros(n + 1))
        xty = np.zeros(n + 1)
        ratings = prior.copy()
        stats.clear(); allowed.clear(); poss.clear(); margins.clear(); recent.clear()
        league_stats = np.mean(list(last_stats.values()), axis=0) if last_stats else np.zeros(len(BOX_STATS))
        league_pace = np.mean(list(last_poss.values())) if last_poss else 0.0
        for t in teams:
            # Last season's per-game figures, pulled halfway to league average.
            own = 0.5 * last_stats.get(t, league_stats) + 0.5 * league_stats
            opp = 0.5 * last_allowed.get(t, league_stats) + 0.5 * league_stats
            stats[t] = own * prior_games
            allowed[t] = opp * prior_games
            poss[t] = [0.0, 0]
            margins[t] = [0.0, 0]
            recent[t] = deque(maxlen=FORM_GAMES)

    def pace_of(t: int) -> float:
        played = poss[t][1]
        prior_pace = last_poss.get(t, league_pace)
        if not prior_pace and not played:
            return float("nan")
        return (poss[t][0] + prior_pace * prior_games) / (played + prior_games)

    for game_date, day in games.groupby("game_date", sort=True):
        day_season = int(day["season"].max())
        if season is None or day_season > season:
            start_season(day_season)
            dirty = False
        if dirty:
            ratings = _solve(xtx, xty, prior, penalty)
            dirty = False

        day_games = list(day.itertuples(index=False))
        for g in day_games:
            h, a = g.home_team_id, g.away_team_id
            ff = four_factors(stats[h], allowed[h]) - four_factors(stats[a], allowed[a])

            def form(t):
                total, count = margins[t]
                if len(recent[t]) < 5:
                    return 0.0
                return float(np.mean(recent[t]) - total / count)

            fh, fa = form(h), form(a)
            rows.append((g.game_id, ratings[idx[h]], ratings[idx[a]], *ff, fh - fa, fh, fa,
                         0.5 * (pace_of(h) + pace_of(a)), last_result_date))

        finished = [g for g in day_games if g.status == "final"]
        for g in finished:
            h, a = g.home_team_id, g.away_team_id
            margin = float(g.home_pts - g.away_pts)
            x = np.zeros(n + 1)
            x[idx[h]], x[idx[a]] = 1.0, -1.0
            x[home_col] = 0.0 if g.neutral_site else 1.0
            xtx += np.outer(x, x)
            xty += x * margin
            sh, sa = box.get((g.game_id, h)), box.get((g.game_id, a))
            if sh is not None and sa is not None:
                stats[h] += sh; allowed[h] += sa
                stats[a] += sa; allowed[a] += sh
                p = possessions(sh, sa)
                for t in (h, a):
                    poss[t][0] += p
                    poss[t][1] += 1
            for t, m in ((h, margin), (a, -margin)):
                margins[t][0] += m
                margins[t][1] += 1
                recent[t].append(m)
        if finished:
            last_result_date = game_date
            dirty = True

    return pd.DataFrame(rows, columns=STRENGTH_COLUMNS)


def _solve(xtx, xty, prior, penalty) -> np.ndarray:
    """Ridge regression pulled toward `prior`: (X'X + P) b = X'y + P prior."""
    p = np.diag(penalty)
    return np.linalg.solve(xtx + p, xty + p @ prior)
