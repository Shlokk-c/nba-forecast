"""Injuries v2: who is likely to sit tonight, and how much each absence costs.

The first injury input (availability.py) counts only regulars listed Out or Doubtful.
This one looks at everyone who might be missing and gives each player a chance of sitting.

Candidates, for each team in each game: every player who has played for the team this
season (including players since traded away), plus anyone on tonight's injury report or
listed for the team in the last 10 days.

Value: PIE per 48 minutes (his share of the game's box-score production, per minute on the
court), mixed with last season's figure as if that were 250 minutes of play, above a
replacement level of 0.07, times the minutes he usually plays:

    value = max(PIE48 - 0.07, 0) x usual minutes / 48

Example: a star at 0.18 per 48 who plays 36 minutes is worth 0.11 x 0.75 = 0.083; a bench
player at 0.09 and 12 minutes is worth 0.005.

Chance he sits tonight, P(sit):
    before 2019-20   a pattern model: logistic regression on games missed in a row, share
                     of games played, recent minutes, days since he last played and a
                     back-to-back flag, fitted on the previous 5 seasons.
    2019-20          the production rule: listed Out or Doubtful sits, and so does a player
                     who is plainly gone (unlisted, missed 3+ in a row, not listed for more
                     than 10 days).
    2020-21 on       a report model: the pattern inputs plus tonight's and the previous game's
                     report status, fitted on the earlier report seasons.
Reports count only if published at least 30 minutes before tip-off; a game without one
falls back to the pattern model. A player now playing for another team sits for certain.

Three inputs, each away team minus home team (a positive inj2_m favors the home team):
    inj2_m    tonight's expected missing value: the sum of value x P(sit)
    inj2_bs   absences already baked into the team's results: value x share of the season's
              games he missed (with 10 prior games, like the team rating's prior)
    inj2_br   the same over the team's last 10 games (what its form already shows)

Example: the home star (0.083) is listed Out, so inj2_m falls by 0.083 and the home team
looks weaker. If he has also missed half the season, inj2_bs shows the part of his absence
that the team's rating already reflects.

The margin model learns the weight on inj2_m from hindsight, inj2_m_hind (who actually sat,
known only after the game, so for training only), and forecasts with inj2_m. Everything is
built from earlier dates only, and every model for season S is fitted on seasons before S.

Made for the next game day. A game further ahead learns nothing from the games in between,
so each player's days since he last played keep growing and P(sit) drifts up the further
ahead the game is.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from nbaforecast.features.availability import MISSING_STATUSES, pie_numerator

STATUS_CODES = {"none": 0, "Out": 1, "Doubtful": 2, "Questionable": 3, "Probable": 4, "Available": 5}
REPORT_STATUSES = ["Out", "Doubtful", "Questionable", "Probable", "Available"]
MISSED_IN_A_ROW_BINS = [(1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 10**6)]
NEVER = 999          # days since something that hasn't happened this season
DAYS_CAP = 400       # the pattern model caps days since a player last played
EARLY_GAMES = 5      # the pattern model flags a team's first 5 games of the season
CHUNK_ROWS = 50_000

# One row per (game, team, candidate). Everything but `played` is known before tip-off.
CANDIDATE_COLUMNS = {
    "game": "int32",                 # row number in `games`
    "season": "int16",
    "is_home": "int8",
    "player_id": "int64",
    "team_games": "int16",           # the team's finished games so far this season
    "has_report": "int8",            # a report was published in time for this game
    "team_apps": "int16",            # his games for this team this season
    "departed": "int8",              # he has since played for another team
    "report_only": "int8",           # a candidate only through the report (no games for the team)
    "played_last": "int8",           # played the team's previous game
    "missed_in_row": "int16",        # team games missed since his last one for the team
    "apps_recent": "int8",           # his games among the team's last 10
    "days_since_played": "int16",
    "status": "int8",                # tonight's report status (STATUS_CODES)
    "prev_status": "int8",           # status in the report used for the team's previous game
    "days_since_listed": "int16",
    "recent_minutes": "float64",     # average minutes over his last 5 games (NaN if none)
    "mpg": "float64",                # usual minutes
    "value": "float64",
    "played": "float32",             # the label: 1 played, 0 sat, NaN not final (hindsight only)
}
OUTPUT_COLUMNS = ["game_id", "inj2_m", "inj2_m_hind", "inj2_bs", "inj2_br",
                  "inj2_missing_home", "inj2_missing_away", "inj2_through"]


@dataclass(frozen=True)
class InjuryV2Settings:
    replacement_pie48: float = 0.07        # PIE per 48 of a replacement-level fill-in
    shrink_minutes: float = 250.0          # last season's PIE per 48 counts as this many minutes
    prior_pie48_range: tuple[float, float] = (-0.1, 0.4)   # last season's PIE per 48 is clipped to this
    recent_minutes_games: int = 5          # recent minutes = average over his last 5 games
    recent_games: int = 10                 # "recent" team games, for the pattern model and inj2_br
    pattern_seasons: int = 5               # the pattern model is fitted on this many earlier seasons
    first_report_season: int = 2019        # the injury report archive starts in 2019-20
    report_lead_minutes: int = 30          # use the latest report published this long before tip-off
    listed_recent_days: int = 10           # listed in the last 10 days: a candidate, and a report-model input
    gone_missed_games: int = 3             # production rule: unlisted, missed 3+ in a row
    gone_rule_days: int = 10               # ... and not listed for more than 10 days = plainly gone
    bake_prior_games: float = 10.0         # the team rating's prior counts as 10 games
    logistic_c: float = 1.0                # inverse ridge strength of both logistic models
    max_iterations: int = 2000
    min_training_rows: int = 1000          # fewer rows (or only one outcome): fall back to a rule
    warmup_sit_after_playing: float = 0.05  # no pattern model yet: P(sit) if he played the last game
    warmup_sit_after_missing: float = 0.6   # ... and if he missed it
    listed_min_chance: float = 0.5         # the missing lists show players at least this likely to sit


def availability_v2_features(games: pd.DataFrame, player_box: pd.DataFrame, injury_reports: pd.DataFrame | None,
                             b2b: pd.DataFrame, settings: InjuryV2Settings = InjuryV2Settings(),
                             player_names: dict[int, str] | None = None) -> pd.DataFrame:
    """One row per game in `games` (finished or scheduled), columns OUTPUT_COLUMNS.

    `b2b` has game_id, b2b_home, b2b_away (the rest features). `player_names` (player_id ->
    name) is only used in the missing lists, e.g. "LeBron James (0.0612), Austin Reaves (0.0095)":
    players at least 50% likely to sit, by expected cost (value x P(sit)), leaving out players
    who have moved to another team.
    """
    games = games.reset_index(drop=True)
    table, through = candidate_table(games, player_box, injury_reports, b2b, settings)
    chance = sit_chances(table, settings)
    game_ids = games["game_id"].to_numpy()
    sums = _away_minus_home(table, chance, game_ids, settings)
    final = (games["status"] == "final").to_numpy()
    home_lists, away_lists = _missing_lists(table, chance, len(games), settings, player_names or {})
    return pd.DataFrame({
        "game_id": game_ids,
        "inj2_m": sums["m"].to_numpy(),
        "inj2_m_hind": np.where(final, sums["m_hind"].to_numpy(), np.nan),
        "inj2_bs": sums["bs"].to_numpy(),
        "inj2_br": sums["br"].to_numpy(),
        "inj2_missing_home": home_lists,
        "inj2_missing_away": away_lists,
        "inj2_through": through,
    }, columns=OUTPUT_COLUMNS)


def candidate_table(games: pd.DataFrame, player_box: pd.DataFrame, injury_reports: pd.DataFrame | None,
                    b2b: pd.DataFrame, settings: InjuryV2Settings = InjuryV2Settings()) -> tuple[pd.DataFrame, list]:
    """Every candidate's facts going into each game, built one date at a time like Elo.

    Returns (table, through): the table has CANDIDATE_COLUMNS plus b2b, and through[i] is the
    latest result date used for games row i (None before any result).
    """
    games = games.reset_index(drop=True)
    on_court = player_box["minutes"] > 0
    box = player_box.loc[on_court, ["game_id", "team_id", "player_id", "minutes"]]
    pie = pie_numerator(player_box)[on_court]
    game_total = pie.groupby(box["game_id"]).sum().to_dict()
    appeared: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for game_id, team, player, minutes_played, num in zip(box["game_id"], box["team_id"], box["player_id"],
                                                         box["minutes"], pie):
        appeared[game_id][team].append((player, float(minutes_played), float(num)))
    reports = _reports_by_date(injury_reports)
    lead = timedelta(minutes=settings.report_lead_minutes)
    low, high = settings.prior_pie48_range
    shrink, replacement = settings.shrink_minutes, settings.replacement_pie48

    season = None
    # per player, this season (all teams)
    pie_num, pie_den48, minutes, apps = {}, {}, {}, {}
    recent_minutes: dict[int, deque] = defaultdict(lambda: deque(maxlen=settings.recent_minutes_games))
    last_team, last_played = {}, {}
    # per player, the last season he played
    last_pie48, last_mpg = {}, {}
    # per team, this season
    history: dict[int, list[set]] = defaultdict(list)    # who played in each finished game, in order
    team_apps: dict[tuple, int] = defaultdict(int)       # (team, player) -> games for the team
    last_game: dict[tuple, int] = {}                     # (team, player) -> index of his last game for it
    roster: dict[int, set] = defaultdict(set)            # everyone who has played for the team
    prev_report: dict[int, dict] = defaultdict(dict)     # team -> {player: status} for its previous game
    last_listed: dict[int, dict] = defaultdict(dict)     # team -> {player: date last listed}
    last_result = None
    through: list = [None] * len(games)
    rows, chunks = [], []

    def start_season(new: int) -> None:
        nonlocal season
        for p, den in pie_den48.items():
            if den > 0:
                last_pie48[p] = pie_num[p] / den
                last_mpg[p] = minutes[p] / apps[p]
        season = new
        for state in (pie_num, pie_den48, minutes, apps, recent_minutes, last_team, last_played,
                      history, team_apps, last_game, roster, prev_report, last_listed):
            state.clear()

    def value_and_minutes(p: int) -> tuple[float, float]:
        """(value, usual minutes) from his games so far this season and last season's figures."""
        g = apps.get(p, 0)
        mpg = minutes[p] / g if g else last_mpg.get(p, 0.0)
        prior = min(max(last_pie48[p], low), high) if p in last_pie48 else replacement
        season_minutes = minutes.get(p, 0.0)
        den = pie_den48.get(p, 0.0)
        rate = pie_num[p] / den if den > 0 else 0.0
        pie48 = (season_minutes * rate + shrink * prior) / (season_minutes + shrink)
        return max(pie48 - replacement, 0.0) * mpg / 48.0, mpg

    ordered = games.sort_values(["game_date", "game_id"])
    for game_date, day in ordered.groupby("game_date", sort=True):
        day_season = int(day["season"].max())
        if season is None or day_season > season:
            start_season(day_season)
        today = date.fromisoformat(game_date)
        day_reports = reports.get(game_date, [])
        used = []

        for i, g in zip(day.index, day.itertuples(index=False)):
            through[i] = last_result
            report = _report_before(day_reports, g.tip_utc, lead)
            final = g.status == "final"
            for team, is_home in ((g.home_team_id, 1), (g.away_team_id, 0)):
                listed = report.get(team, {}) if report is not None else {}
                hist = history[team]
                n = len(hist)
                recent = hist[-settings.recent_games:]
                candidates = roster[team] | set(listed)
                for p, day_listed in last_listed[team].items():
                    if (today - day_listed).days <= settings.listed_recent_days:
                        candidates.add(p)
                played_now = {p for p, _, _ in appeared[g.game_id].get(team, [])} if final else set()
                for p in candidates:
                    a = team_apps.get((team, p), 0)
                    last = last_game.get((team, p), -1)
                    played_on = last_played.get(p)
                    listed_on = last_listed[team].get(p)
                    mins = recent_minutes.get(p)
                    value, mpg = value_and_minutes(p)
                    rows.append((   # in CANDIDATE_COLUMNS order
                        i, g.season, is_home, p, n, int(report is not None), a,
                        int(a > 0 and last_team[p] != team), int(a == 0), int(n > 0 and p in hist[-1]),
                        n - 1 - last if last >= 0 else n, sum(p in s for s in recent),
                        (today - played_on).days if played_on else NEVER,
                        STATUS_CODES.get(listed.get(p, "none"), 0),
                        STATUS_CODES.get(prev_report[team].get(p, "none"), 0),
                        (today - listed_on).days if listed_on else NEVER,
                        sum(mins) / len(mins) if mins else np.nan, mpg, value,
                        float(p in played_now) if final else np.nan,
                    ))
                used.append((team, listed, report is not None))

        # Only now learn from this date: tonight's reports become the previous ones,
        # then the box scores of finished games.
        for team, listed, has_report in used:
            if has_report:
                prev_report[team] = listed
                for p in listed:
                    last_listed[team][p] = today
        for g in day.itertuples(index=False):
            if g.status != "final":
                continue
            total = float(game_total.get(g.game_id, 0.0))
            overtimes = getattr(g, "overtime_periods", 0)
            length = 48.0 + 5.0 * (0 if pd.isna(overtimes) else overtimes)
            for team in (g.home_team_id, g.away_team_id):
                index = len(history[team])
                ids = set()
                for p, m, num in appeared[g.game_id].get(team, []):
                    pie_num[p] = pie_num.get(p, 0.0) + num
                    pie_den48[p] = pie_den48.get(p, 0.0) + total * m / length
                    minutes[p] = minutes.get(p, 0.0) + m
                    apps[p] = apps.get(p, 0) + 1
                    recent_minutes[p].append(m)
                    team_apps[(team, p)] += 1
                    last_game[(team, p)] = index
                    roster[team].add(p)
                    last_team[p] = team
                    last_played[p] = today
                    ids.add(p)
                history[team].append(ids)
            last_result = game_date
        if len(rows) >= CHUNK_ROWS:
            chunks.append(_compact(rows))
            rows = []
    chunks.append(_compact(rows))
    table = pd.concat(chunks, ignore_index=True)
    table["b2b"] = _b2b_flags(games, b2b, table)
    return table, through


def sit_chances(table: pd.DataFrame, settings: InjuryV2Settings = InjuryV2Settings()) -> np.ndarray:
    """The forecast P(sit) for every row of candidate_table.

    Each season's models are fitted on earlier seasons only, and only on candidates still
    with the team (a departed player's 'sat' teaches nothing).
    """
    season = table["season"].to_numpy()
    departed = table["departed"].to_numpy() == 1
    reported = table["has_report"].to_numpy() == 1
    sat = 1.0 - table["played"].to_numpy(float)
    labelled = ~departed & ~np.isnan(sat)
    chance = np.empty(len(table))
    for year in np.unique(season):
        rows = season == year
        train = labelled & (season < year) & (season >= year - settings.pattern_seasons)
        chance[rows] = _pattern_chance(table[rows], table[train], sat[train], settings)
        if year >= settings.first_report_season:
            rows &= reported
            if not rows.any():      # no report in time for any of this season's games yet
                continue
            train = labelled & reported & (season < year) & (season >= settings.first_report_season)
            chance[rows] = _report_chance(table[rows], table[train], sat[train], settings)
    chance[departed] = 1.0
    return chance


def _pattern_chance(new: pd.DataFrame, train: pd.DataFrame, sat: np.ndarray, settings: InjuryV2Settings) -> np.ndarray:
    if _can_fit(sat, settings):
        return _fit_predict(_pattern_inputs(train, settings), sat, _pattern_inputs(new, settings), settings)
    # The first season has nothing to learn from.
    return np.where(new["played_last"].to_numpy() == 1, settings.warmup_sit_after_playing,
                    settings.warmup_sit_after_missing)


def _report_chance(new: pd.DataFrame, train: pd.DataFrame, sat: np.ndarray, settings: InjuryV2Settings) -> np.ndarray:
    if _can_fit(sat, settings):
        return _fit_predict(_report_inputs(train, settings), sat, _report_inputs(new, settings), settings)
    # The first report season has no earlier one to learn from: the production rule.
    status = new["status"].to_numpy()
    out = np.isin(status, [STATUS_CODES[s] for s in MISSING_STATUSES])
    gone = ((status == 0) & (new["missed_in_row"].to_numpy() >= settings.gone_missed_games)
            & (new["days_since_listed"].to_numpy() > settings.gone_rule_days))
    return (out | gone).astype(float)


def _can_fit(sat: np.ndarray, settings: InjuryV2Settings) -> bool:
    return len(sat) >= settings.min_training_rows and np.unique(sat).size == 2


def _fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_new: np.ndarray, settings: InjuryV2Settings) -> np.ndarray:
    """Logistic regression on standardized inputs; returns P(sit) for x_new."""
    from sklearn.linear_model import LogisticRegression   # here, so importing the settings (config.py) stays quick

    mean, sd = x_train.mean(0), x_train.std(0)
    sd[sd == 0] = 1.0
    model = LogisticRegression(C=settings.logistic_c, max_iter=settings.max_iterations)
    model.fit((x_train - mean) / sd, y_train)
    return model.predict_proba((x_new - mean) / sd)[:, 1]


def _pattern_inputs(t: pd.DataFrame, settings: InjuryV2Settings) -> np.ndarray:
    n = t["team_games"].to_numpy(float)
    missed = t["missed_in_row"].to_numpy(float)
    share = t["team_apps"].to_numpy(float) / np.maximum(n, 1)
    share_recent = t["apps_recent"].to_numpy(float) / np.maximum(np.minimum(n, settings.recent_games), 1)
    recent_minutes = t["recent_minutes"].fillna(t["mpg"]).fillna(0.0).to_numpy(float)
    return np.hstack([
        np.column_stack([(missed >= lo) & (missed <= hi) for lo, hi in MISSED_IN_A_ROW_BINS]).astype(float),
        share[:, None], share_recent[:, None],
        np.log1p(recent_minutes)[:, None],
        (n < EARLY_GAMES).astype(float)[:, None],
        np.log1p(np.minimum(t["days_since_played"].to_numpy(float), DAYS_CAP))[:, None],
        t["b2b"].to_numpy(float)[:, None],
        t["report_only"].to_numpy(float)[:, None],
    ])


def _report_inputs(t: pd.DataFrame, settings: InjuryV2Settings) -> np.ndarray:
    status = t["status"].to_numpy(int)
    listed = {s: (status == STATUS_CODES[s]).astype(float) for s in REPORT_STATUSES}
    prev = t["prev_status"].to_numpy(int)
    listed_before = np.column_stack([prev == STATUS_CODES[s] for s in REPORT_STATUSES]).astype(float)
    played_last = t["played_last"].to_numpy(float)
    missed = t["missed_in_row"].to_numpy(float)
    missed_last = (missed >= 1).astype(float)
    unlisted = (status == 0).astype(float)
    recently_listed = (t["days_since_listed"].to_numpy(float) <= settings.listed_recent_days).astype(float)
    pairs = np.column_stack([
        listed["Questionable"] * played_last, listed["Questionable"] * missed_last,
        listed["Probable"] * played_last, listed["Doubtful"] * played_last,
        unlisted * missed_last, unlisted * missed_last * recently_listed, unlisted * recently_listed,
        unlisted * (missed >= 5), listed["Available"] * missed_last,
    ])
    return np.hstack([_pattern_inputs(t, settings), np.column_stack(list(listed.values())), listed_before, pairs])


def _away_minus_home(t: pd.DataFrame, chance: np.ndarray, game_ids: np.ndarray,
                     settings: InjuryV2Settings) -> pd.DataFrame:
    """Per game (indexed by game_id, 0 without candidates): m, m_hind, bs, br as away minus home."""
    value = t["value"].to_numpy(float)
    n = t["team_games"].to_numpy(float)
    k = np.minimum(n, settings.recent_games)
    missed_season = (n - t["team_apps"].to_numpy(float)) / (n + settings.bake_prior_games)
    missed_recent = np.where(k > 0, (k - t["apps_recent"].to_numpy(float)) / np.maximum(k, 1), 0.0)
    # Pandas adds up a group in a different order when the group keys arrive sorted and no
    # value is NaN. So unplayed games count 0 here (the caller marks them NaN), and the groups
    # are game and side together, as in the research: the sums stay bit-identical.
    sat = np.nan_to_num(1.0 - t["played"].to_numpy(float))
    parts = pd.DataFrame({"game_id": game_ids[t["game"].to_numpy()], "is_home": t["is_home"].to_numpy(),
                          "m": value * chance, "m_hind": value * sat,
                          "bs": value * missed_season, "br": value * missed_recent})
    sums = parts.groupby(["game_id", "is_home"]).sum()
    side = sums.index.get_level_values("is_home")
    away_sum = sums[side == 0].droplevel("is_home").reindex(game_ids, fill_value=0.0)
    home_sum = sums[side == 1].droplevel("is_home").reindex(game_ids, fill_value=0.0)
    return away_sum - home_sum


def _missing_lists(t: pd.DataFrame, chance: np.ndarray, n_games: int, settings: InjuryV2Settings,
                   names: dict[int, str]) -> tuple[np.ndarray, np.ndarray]:
    """(home, away) strings like "Name (0.0234), Other Name (0.0110)": value x P(sit), largest first.

    Players whose cost would show as 0.0000 (at or near replacement level) are left out, and
    so are players who have since played for another team: traded or waived, not injured.
    inj2_m still counts them, as the research model did.
    """
    cost = t["value"].to_numpy(float) * chance
    keep = (chance >= settings.listed_min_chance) & (cost >= 0.00005) & (t["departed"].to_numpy() == 0)
    listed = pd.DataFrame({"game": t["game"].to_numpy()[keep], "is_home": t["is_home"].to_numpy()[keep],
                           "player_id": t["player_id"].to_numpy()[keep], "cost": cost[keep]})
    listed = listed.sort_values(["game", "is_home", "cost", "player_id"], ascending=[True, True, False, True])
    listed["text"] = [f"{names.get(p, p)} ({c:.4f})"
                      for p, c in zip(listed["player_id"].tolist(), listed["cost"].tolist())]
    joined = listed.groupby(["game", "is_home"])["text"].agg(", ".join)
    out = []
    for side in (1, 0):
        texts = np.full(n_games, "", dtype=object)
        part = joined[joined.index.get_level_values("is_home") == side]
        texts[part.index.get_level_values("game")] = part.to_numpy()
        out.append(texts)
    return out[0], out[1]


def _compact(rows: list[tuple]) -> pd.DataFrame:
    data = np.array(rows, dtype=float).reshape(len(rows), len(CANDIDATE_COLUMNS))
    return pd.DataFrame({name: data[:, j].astype(dtype) for j, (name, dtype) in enumerate(CANDIDATE_COLUMNS.items())})


def _b2b_flags(games: pd.DataFrame, b2b: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """Each candidate's team was on a back-to-back (0 if unknown)."""
    flags = b2b.set_index("game_id")
    home = games["game_id"].map(flags["b2b_home"]).fillna(0).to_numpy(int)
    away = games["game_id"].map(flags["b2b_away"]).fillna(0).to_numpy(int)
    game = table["game"].to_numpy()
    return np.where(table["is_home"].to_numpy() == 1, home[game], away[game]).astype("int8")


def _reports_by_date(injury_reports: pd.DataFrame | None) -> dict[str, list]:
    """game_date -> [(published, {team_id: {player_id: status}}), ...] oldest first."""
    if injury_reports is None or injury_reports.empty:
        return {}
    df = injury_reports.dropna(subset=["team_id", "player_id"])
    out: dict[str, list] = {}
    for (game_date, published), grp in df.groupby(["game_date", "published_utc"], sort=True):
        teams: dict[int, dict] = defaultdict(dict)
        for team, player, status in zip(grp["team_id"], grp["player_id"], grp["status"]):
            teams[int(team)][int(player)] = status
        out.setdefault(game_date, []).append((_utc(published), dict(teams)))
    return out


def _report_before(day_reports: list, tip_utc, lead: timedelta) -> dict | None:
    """The teams of the latest report published at least `lead` before tip-off."""
    if not day_reports or not isinstance(tip_utc, str):
        return None
    deadline = _utc(tip_utc) - lead
    best = None
    for published, teams in day_reports:
        if published <= deadline:
            best = teams
    return best


def _utc(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))
