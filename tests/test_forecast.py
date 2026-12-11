from datetime import date, datetime, timezone

import pandas as pd
import pytest
from conftest import synthetic_games

from nbaforecast import forecast
from nbaforecast.config import EloSettings
from nbaforecast.data import store
from nbaforecast.models.elo import run_elo

SETTINGS = EloSettings(1500, 20, 80, 0.33, 26.8, home_court_learning=0.5)


def league_in(conn, scheduled_days=2):
    games = synthetic_games(seasons=(2023,), days=10, scheduled_days=scheduled_days)
    store.upsert(conn, "games", games.drop(columns=[]), ["game_id"])
    return games


def at(stamp):
    return datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)


def test_only_games_not_yet_tipped_are_locked(conn):
    games = league_in(conn)
    # 2023-10-28 is the first unplayed day (tip 23:30 UTC). At 12:00 UTC it hasn't started.
    run = run_elo(games, SETTINGS)
    saved = forecast.lock_predictions(conn, run.predictions, SETTINGS, now_utc=at("2023-10-28T12:00:00"))
    assert saved == 3  # today's 3 games; tomorrow's wait for tonight's results
    late = forecast.lock_predictions(conn, run.predictions, SETTINGS, now_utc=at("2023-10-29T00:00:00"))
    assert late == 0


def test_locked_forecasts_are_never_edited(conn):
    games = league_in(conn)
    now = at("2023-10-28T12:00:00")
    forecast.lock_predictions(conn, run_elo(games, SETTINGS).predictions, SETTINGS, now_utc=now)
    first = pd.read_sql_query("SELECT game_id, home_prob FROM predictions", conn)
    different = EloSettings(1500, 40, 200, 0.33, 26.8)
    assert forecast.lock_predictions(conn, run_elo(games, different).predictions, different, now_utc=now) == 0
    assert pd.read_sql_query("SELECT game_id, home_prob FROM predictions", conn).equals(first)


def test_nothing_is_locked_while_last_nights_scores_are_missing(conn):
    games = league_in(conn)
    conn.execute("UPDATE games SET status = 'scheduled', home_pts = NULL, away_pts = NULL "
                 "WHERE game_date = '2023-10-27'")
    fresh, why = forecast.data_is_fresh(conn, at("2023-10-28T12:00:00").date())
    assert not fresh and "nba update" in why
    assert forecast.lock_predictions(conn, run_elo(games, SETTINGS).predictions, SETTINGS, now_utc=at("2023-10-28T12:00:00")) == 0


def test_prediction_log_grades_finished_games(conn):
    games = league_in(conn)
    forecast.lock_predictions(conn, run_elo(games, SETTINGS).predictions, SETTINGS, now_utc=at("2023-10-28T12:00:00"))
    gid = conn.execute("SELECT game_id, home_prob FROM predictions ORDER BY game_id").fetchone()
    home_wins = gid[1] >= 0.5
    conn.execute("UPDATE games SET status='final', home_pts=?, away_pts=? WHERE game_id=?",
                 (110 if home_wins else 100, 100 if home_wins else 110, gid[0]))
    log = forecast.prediction_log(conn)
    summary = forecast.log_summary(log)
    assert summary["locked"] == 3 and summary["graded"] == 1 and summary["hits"] == 1


def test_reasons_add_up_to_the_spread():
    games = synthetic_games(days=20)
    row = run_elo(games, SETTINGS).predictions.iloc[-1]
    parts = forecast.reasons(row, SETTINGS)
    assert sum(v for _, v in parts) == pytest.approx(abs(row.home_margin))


def test_missing_players_are_shown_in_points():
    out = forecast.missing_in_points("LeBron James (0.022), Joel Embiid (0.018)", 80.0)
    assert out == [("LeBron James", pytest.approx(1.76)), ("Joel Embiid", pytest.approx(1.44))]
    assert forecast.missing_in_points("", 80.0) == [] and forecast.missing_in_points(None, 80.0) == []


# --- margin2 next to margin: the head-to-head, the switch rule, and the helpers -----------------

def logged(conn, model, game_id, prob, margin, home_pts=None, away_pts=None):
    """One locked forecast; the game is stored too (final when it has a score)."""
    final = home_pts is not None
    conn.execute("INSERT OR IGNORE INTO games (game_id, season, game_date, game_type, status, home_team_id, "
                 "away_team_id, home_pts, away_pts) VALUES (?, 2026, '2026-12-01', 'regular', ?, 1, 2, ?, ?)",
                 (game_id, "final" if final else "scheduled", home_pts, away_pts))
    conn.execute("INSERT INTO predictions VALUES (?, ?, '2026-12-01T12:00:00Z', '2026-12-01T23:30:00Z', '2026-12-01', "
                 "1, 2, ?, ?, NULL, NULL, '2026-11-30', '{}')", (game_id, model, prob, margin))


def test_head_to_head_scores_both_models_on_the_games_both_locked(conn):
    logged(conn, "margin", "g1", 0.6, 3.0, 110, 100)    # home won by 10
    logged(conn, "margin2", "g1", 0.8, 6.0)
    logged(conn, "margin", "g2", 0.7, 4.0, 95, 105)     # home lost by 10
    logged(conn, "margin2", "g2", 0.4, -2.0)
    logged(conn, "margin", "g3", 0.5, 0.0)              # both locked, not played yet
    logged(conn, "margin2", "g3", 0.55, 1.0)
    logged(conn, "margin", "g4", 0.9, 9.0, 120, 90)     # only margin locked it: left out
    logged(conn, "margin2", "g5", 0.3, -4.0, 100, 101)  # only margin2 locked it: left out
    h = forecast.head_to_head(conn, "margin", "margin2")
    assert (h["games"], h["pending"], h["only_a"], h["only_b"], h["apart"], h["gone"]) == (2, 1, 1, 1, 0, 0)
    # margin: Brier ((0.6-1)^2 + 0.7^2) / 2 = 0.325; one hit in two; log loss -(ln 0.6 + ln 0.3) / 2;
    # spread error (|3-10| + |4+10|) / 2 = 10.5. margin2: (0.04 + 0.16) / 2 = 0.1, both hits, (4 + 8) / 2 = 6.
    assert h["a"] == pytest.approx({"accuracy": 0.5, "brier": 0.325, "log_loss": 0.857399, "spread_mae": 10.5},
                                   abs=1e-6)
    assert h["b"] == pytest.approx({"accuracy": 1.0, "brier": 0.1, "log_loss": 0.366985, "spread_mae": 6.0}, abs=1e-6)
    # Per game, margin2's Brier minus margin's: -0.12 and -0.33. Mean -0.225; their standard deviation
    # 0.148492 / sqrt(2) = 0.105.
    assert h["brier_diff"] == pytest.approx(-0.225) and h["brier_diff_se"] == pytest.approx(0.105)
    assert h["rule"]["verdict"] == "not yet: 2 of 500 shared games (margin2 ahead by 0.2250 ± 0.1050)"
    assert h["rule"]["challenger_lower"] is True and h["rule"]["met"] is False and h["decision"] is None
    assert forecast.head_to_head_line(h) == ("margin vs margin2 on 2 games both locked and graded: "
                                             "Brier 0.3250 vs 0.1000 (difference -0.2250 ± 0.1050)")
    assert forecast.head_to_head_extras(h) == "; 1 more pending"


def test_head_to_head_with_no_shared_games(conn):
    logged(conn, "margin", "g1", 0.6, 3.0, 110, 100)
    h = forecast.head_to_head(conn, "margin", "margin2")
    assert (h["games"], h["only_a"], h["only_b"], h["brier_diff"], h["brier_diff_se"]) == (0, 1, 0, None, None)
    assert h["a"]["brier"] is None and h["rule"]["challenger_lower"] is None
    assert h["rule"]["verdict"] == "not yet: 0 of 500 shared games"
    assert "Brier — vs — (difference —)" in forecast.head_to_head_line(h)
    assert forecast.head_to_head_extras(h) == ""


def season_of_games(conn, results, first_day="2026-11-01", locked=("12:00:00", "12:00:00")):
    """Both models' forecasts of a run of games, three a day from first_day on, all graded.
    results: (home won, margin's chance for the home team, margin2's) per game. Returns the dates."""
    from datetime import date, timedelta

    days = []
    for i, (won, p_margin, p_margin2) in enumerate(results):
        day = (date.fromisoformat(first_day) + timedelta(days=i // 3)).isoformat()
        days.append(day)
        tip = f"{day}T{23 + i % 3 - 2:02d}:30:00Z"
        home_pts, away_pts = (110, 100) if won else (100, 110)
        conn.execute("INSERT INTO games (game_id, season, game_date, tip_utc, game_type, status, home_team_id, "
                     "away_team_id, home_pts, away_pts) VALUES (?, 2026, ?, ?, 'regular', 'final', 1, 2, ?, ?)",
                     (f"g{i:04d}", day, tip, home_pts, away_pts))
        for model, p, at in (("margin", p_margin, locked[0]), ("margin2", p_margin2, locked[1])):
            conn.execute("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, 1, 2, ?, 0.0, NULL, NULL, ?, '{}')",
                         (f"g{i:04d}", model, f"{day}T{at}Z", tip, day, p, day))
    return days


def two_in_three(games, margin_p, margin2_p):
    """The home team wins two games in three; the model closer to that has the lower Brier."""
    return [(i % 3 != 0, margin_p, margin2_p) for i in range(games)]


@pytest.mark.parametrize("games, margin_p, margin2_p, verdict", [
    (212, 0.62, 0.68, "not yet: 212 of 500 shared games (margin2 ahead by "),
    (499, 0.62, 0.68, "not yet: 499 of 500 shared games (margin2 ahead by "),
    (500, 0.62, 0.68, "rule met on the first 500 shared games (through 2027-04-16): margin2 ahead by "),
    (510, 0.62, 0.68, "rule met on the first 500 shared games (through 2027-04-16): margin2 ahead by "),
    (510, 0.68, 0.62, "rule not met on the first 500 shared games (through 2027-04-16): margin2 behind by "),
    (500, 0.65, 0.65, "rule not met on the first 500 shared games (through 2027-04-16): margin2 level with margin"),
])
def test_the_switch_rule_needs_500_shared_graded_games_and_a_lower_brier(conn, games, margin_p, margin2_p, verdict):
    season_of_games(conn, two_in_three(games, margin_p, margin2_p))
    h = forecast.head_to_head(conn, "margin", "margin2")
    rule = h["rule"]
    assert rule["verdict"].startswith(verdict), rule["verdict"]
    assert rule["games"] == games and rule["min_games"] == 500 and rule["applies"]
    assert rule["met"] == verdict.startswith("rule met") and rule["decided"] == (games >= 500)
    if games >= 500:
        assert h["decision"]["games"] == 500 and h["decision"]["through"] == "2027-04-16"
        ending = ("; consider setting main_model: margin2" if rule["met"] else
                  "; margin2 stays the challenger until the end-of-season review")
        assert rule["verdict"].endswith(ending)
        assert ("; all 510 shared games: " in rule["verdict"]) == (games == 510)
    assert forecast.SWITCH_MIN_SHARED_GAMES == 500


@pytest.mark.parametrize("first_better", [False, True])
def test_the_switch_rule_is_decided_once_on_the_first_500_shared_games(conn, first_better):
    # 500 games one model wins, then 60 more the other wins by far: the running comparison
    # turns over, the verdict on the first 500 stays.
    first = two_in_three(500, 0.62, 0.68) if first_better else two_in_three(500, 0.68, 0.62)
    later = [(True, 0.40, 0.95) if not first_better else (True, 0.95, 0.40)] * 60
    days = season_of_games(conn, first + later)
    h = forecast.head_to_head(conn, "margin", "margin2")
    assert h["games"] == 560 and h["decision"]["games"] == 500 and h["decision"]["through"] == days[499]
    assert (h["decision"]["brier_diff"] < 0) == first_better and (h["brier_diff"] < 0) != first_better
    rule = h["rule"]
    assert rule["decided"] and rule["met"] == first_better and rule["challenger_lower"] == first_better
    if first_better:
        assert rule["verdict"].startswith(f"rule met on the first 500 shared games (through {days[499]}): margin2 "
                                          f"ahead by ")
        assert "; all 560 shared games: margin2 behind by " in rule["verdict"]
        assert rule["verdict"].endswith("; consider setting main_model: margin2")
    else:
        assert rule["verdict"].startswith(f"rule not met on the first 500 shared games (through {days[499]}): "
                                          f"margin2 behind by ")
        assert "; all 560 shared games: margin2 ahead by " in rule["verdict"]
        assert rule["verdict"].endswith("; margin2 stays the challenger until the end-of-season review")


def test_the_decision_takes_the_earliest_500_games_by_date(conn):
    results = two_in_three(510, 0.62, 0.68)
    results[509] = (False, 0.62, 0.99)   # margin2 badly wrong on the game with the last id...
    days = season_of_games(conn, results)
    conn.execute("UPDATE games SET game_date = '2026-10-01' WHERE game_id = 'g0509'")   # ...played first after all
    h = forecast.head_to_head(conn, "margin", "margin2")
    first = [results[509]] + results[:499]   # by date, then tip-off: g0509, g0000 ... g0498
    diff = sum((pb - won) ** 2 - (pa - won) ** 2 for won, pa, pb in first) / 500
    assert h["decision"]["through"] == days[498] and h["decision"]["brier_diff"] == pytest.approx(diff, abs=1e-12)


def test_the_switch_rule_does_not_apply_once_margin2_is_the_main_model(conn):
    season_of_games(conn, two_in_three(510, 0.68, 0.62))   # margin, now the challenger, does better
    h = forecast.head_to_head(conn, "margin2", "margin")
    assert h["games"] == 510 and not h["rule"]["applies"] and not h["rule"]["met"]
    assert h["rule"]["verdict"] == "does not apply: it is for margin2 replacing margin, and main_model is margin2"
    assert "consider setting" not in h["rule"]["verdict"]


@pytest.mark.parametrize("margin2_at, counted", [("12:00:41", True), ("12:15:00", True), ("12:15:01", False),
                                                  ("20:00:00", False), ("11:50:00", True), ("11:44:59", False)])
def test_head_to_head_leaves_out_forecasts_locked_in_different_runs(conn, margin2_at, counted):
    # margin locked at noon; margin2 within 15 minutes is the same run (it's built after elo and margin).
    season_of_games(conn, [(True, 0.6, 0.8)], locked=("12:00:00", margin2_at))
    h = forecast.head_to_head(conn, "margin", "margin2")
    assert (h["games"], h["apart"]) == ((1, 0) if counted else (0, 1))
    assert h["only_a"] == h["only_b"] == 0
    if not counted:
        assert forecast.head_to_head_extras(h) == "; 1 locked in different runs (left out)"


def test_head_to_head_counts_games_no_longer_scheduled_apart_from_pending(conn):
    logged(conn, "margin", "g1", 0.6, 3.0)
    logged(conn, "margin2", "g1", 0.7, 4.0)
    logged(conn, "margin", "g2", 0.6, 3.0)
    logged(conn, "margin2", "g2", 0.7, 4.0)
    conn.execute("DELETE FROM games WHERE game_id = 'g2'")   # cancelled, or renumbered by the league
    h = forecast.head_to_head(conn, "margin", "margin2")
    assert (h["games"], h["pending"], h["gone"]) == (0, 1, 1)
    assert forecast.head_to_head_extras(h) == "; 1 more pending; 1 no longer scheduled"


def fc_of(model, settings=None, injury=0.0):
    return forecast.ModelForecast(model, pd.DataFrame(), settings, "2026-11-29", 2.5, injury)


def test_the_main_forecast_falls_back_to_margin_then_elo():
    from dataclasses import replace

    from nbaforecast.config import load_config

    cfg = replace(load_config(), main_model="margin2")
    models = {"elo": fc_of("elo"), "margin": fc_of("margin"), "margin2": fc_of("margin2")}
    assert forecast.main_forecast(models, cfg).model == "margin2" and forecast.challenger_model(cfg) == "margin"
    assert forecast.main_forecast({"elo": models["elo"], "margin": models["margin"]}, cfg).model == "margin"
    assert forecast.main_forecast({"elo": models["elo"]}, cfg).model == "elo"
    assert forecast.challenger_model(replace(cfg, main_model="margin")) == "margin2"


def test_margin2s_injury_points_are_read_from_each_row():
    from nbaforecast.config import Margin2Settings, MarginSettings

    row = pd.Series({"injury_points": 36.0, "missing_home": "A B (0.0250), C D (0.0010)", "missing_away": ""})
    m2 = fc_of("margin2", Margin2Settings(), injury=float("nan"))   # the scalar is never used for margin2
    assert forecast.injury_points(m2, row) == 36.0
    assert forecast.missing_players(m2, row, "home") == [("A B", pytest.approx(0.9))]   # C D: 0.036 points, left out
    assert forecast.missing_players(m2, row, "away") == []
    margin = fc_of("margin", MarginSettings(), injury=80.0)
    assert forecast.injury_points(margin, row) == 80.0
    assert forecast.missing_players(margin, row, "home") == [("A B", pytest.approx(2.0)), ("C D", pytest.approx(0.08))]
    # A negative weight (sitting helps the team) is shown too, with its sign: -0.9 points, not dropped.
    helps = pd.Series({"injury_points": -36.0, "missing_home": "A B (0.0250), C D (0.0010)"})
    assert forecast.missing_players(m2, helps, "home") == [("A B", pytest.approx(-0.9))]


def test_reasons_for_margin2_use_its_own_groups():
    from dataclasses import replace

    from nbaforecast.config import Margin2Settings
    from nbaforecast.models import margin2

    parts = {"c_home": 2.0, "c_elo": 1.0, "c_player_strength": -0.5, "s_home": 0.2, "s_pbox": 0.3, "s_ppm": 0.1,
             "s_fast": -0.2, "s_elo": 0.4}
    row = pd.Series({**parts, "home_margin": sum(parts.values())})
    settings = replace(Margin2Settings(), groups=("home", "elo", "player_strength"))
    got = forecast.reasons_for(fc_of("margin2", settings), row)
    assert got == margin2.reasons(row, settings.groups)
    # players: -0.5 + 0.3 + 0.1; the stack's parts join the group they second-guess.
    assert dict(got) == pytest.approx({"home": 2.2, "elo": 1.4, "form": -0.2, "players": -0.1})
    assert [label for label, _ in got] == ["home", "elo", "form", "players"]
    assert sum(v for _, v in got) == pytest.approx(row.home_margin)


def test_a_margin2_forecast_that_cannot_be_locked_costs_the_others_nothing(conn):
    games = league_in(conn)
    preds = run_elo(games, SETTINGS).predictions
    models = forecast.Models(elo=forecast.ModelForecast("elo", preds, SETTINGS, None, 2.5),
                             margin2=forecast.ModelForecast("margin2", preds.drop(columns=["proj_home"]), SETTINGS,
                                                            None, 2.5))
    assert forecast.lock_all(conn, models, now_utc=at("2023-10-28T12:00:00")) == {"elo": 3, "margin2": 0}
    assert models.skipped["margin2"].startswith("not locked: AttributeError")
    # Without run_models' record to put it in, the failure is raised, but only once the others are locked.
    plain = {"margin2": models["margin2"], "margin": forecast.ModelForecast("margin", preds, SETTINGS, None, 2.5)}
    with pytest.raises(AttributeError):
        forecast.lock_all(conn, plain, now_utc=at("2023-10-28T12:00:00"))
    assert conn.execute("SELECT COUNT(*) FROM predictions WHERE model = 'margin'").fetchone()[0] == 3
    broken_elo = {"elo": forecast.ModelForecast("elo", preds.drop(columns=["proj_home"]), SETTINGS, None, 2.5)}
    with pytest.raises(AttributeError):   # any other model's failure is an error
        forecast.lock_all(conn, broken_elo, now_utc=at("2023-10-28T12:00:00"))


def test_lock_all_isolates_the_challenger_whichever_model_it_is(conn, monkeypatch):
    # After the switch (main_model: margin2) the challenger is margin: its failure is the one recorded,
    # it is locked last, and the main model's failure is an error.
    games = league_in(conn)
    preds = run_elo(games, SETTINGS).predictions
    good = lambda name: forecast.ModelForecast(name, preds, SETTINGS, None, 2.5)
    broken = lambda name: forecast.ModelForecast(name, preds.drop(columns=["proj_home"]), SETTINGS, None, 2.5)
    order = []
    lock = forecast.lock_predictions
    monkeypatch.setattr(forecast, "lock_predictions", lambda *a, **k: order.append(k["model"]) or lock(*a, **k))
    now = at("2023-10-28T12:00:00")
    models = forecast.Models(elo=good("elo"), margin=broken("margin"), margin2=good("margin2"))
    assert forecast.lock_all(conn, models, now, challenger="margin") == {"elo": 3, "margin2": 3, "margin": 0}
    assert order == ["elo", "margin2", "margin"] and models.skipped["margin"].startswith("not locked: AttributeError")
    main_broken = forecast.Models(elo=good("elo"), margin=good("margin"), margin2=broken("margin2"))
    with pytest.raises(AttributeError):
        forecast.lock_all(conn, main_broken, now, challenger="margin")
    assert "margin2" not in main_broken.skipped
    # `only` locks just the models named, under the same rule.
    conn.execute("DELETE FROM predictions")
    assert forecast.lock_all(conn, models, now, challenger="margin", only=("margin2",)) == {"margin2": 3}


def test_the_clock_every_lock_reads_can_be_set(conn, monkeypatch):
    games = league_in(conn)
    preds = run_elo(games, SETTINGS).predictions
    monkeypatch.setattr(forecast, "utc_now", lambda: at("2023-10-28T12:00:00"))
    assert forecast.eastern_today().isoformat() == "2023-10-28"
    assert forecast.lock_all(conn, {"elo": forecast.ModelForecast("elo", preds, SETTINGS, None, 2.5)}) == {"elo": 3}
    stamps = {r[0] for r in conn.execute("SELECT locked_at_utc FROM predictions")}
    assert stamps == {"2023-10-28T12:00:00Z"}


# --- the automatic update's day: a run meant for one Eastern day saves nothing on the next ---

def test_a_run_meant_for_yesterday_saves_nothing_today(conn):
    # A run for Oct 28 that froze while the Mac slept wakes at 8 AM ET on Oct 29, with Oct 28's
    # results in: without `day` it would save Oct 29's games before their own run.
    games = league_in(conn)
    conn.execute("UPDATE games SET status = 'final', home_pts = 110, away_pts = 100 WHERE game_date = '2023-10-28'")
    preds = run_elo(games, SETTINGS).predictions
    morning = at("2023-10-29T12:00:00")
    assert forecast.lock_predictions(conn, preds, SETTINGS, now_utc=morning, day=date(2023, 10, 28)) == 0
    assert forecast.lock_all(conn, {"elo": forecast.ModelForecast("elo", preds, SETTINGS, None, 2.5)},
                             now_utc=morning, day=date(2023, 10, 28)) == {"elo": 0}
    assert conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0
    assert forecast.lock_predictions(conn, preds, SETTINGS, now_utc=morning, day=date(2023, 10, 29)) == 3
    conn.execute("DELETE FROM predictions")
    assert forecast.lock_predictions(conn, preds, SETTINGS, now_utc=morning) == 3   # day=None: any day, as before


def test_lock_all_on_the_wrong_day_names_only_the_models_asked_for(conn):
    games = league_in(conn)
    preds = run_elo(games, SETTINGS).predictions
    models = {name: forecast.ModelForecast(name, preds, SETTINGS, None, 2.5) for name in ("elo", "margin", "margin2")}
    late = at("2023-10-29T12:00:00")
    assert forecast.lock_all(conn, models, late, day=date(2023, 10, 28)) == {"elo": 0, "margin": 0, "margin2": 0}
    assert forecast.lock_all(conn, models, late, only=("margin2",), day=date(2023, 10, 28)) == {"margin2": 0}


def test_run_and_lock_passes_the_day_to_both_lock_steps(conn, monkeypatch):
    from nbaforecast.config import load_config

    def run_models(conn, cfg, include_margin2=False):
        models = forecast.Models()
        models.features = pd.DataFrame()   # margin2 is built next, from these
        return models

    seen = []
    monkeypatch.setattr(forecast, "run_models", run_models)
    monkeypatch.setattr(forecast, "add_margin2", lambda conn, cfg, models: models.update(margin2=None) or models)
    monkeypatch.setattr(forecast, "lock_all", lambda conn, models, **kw: seen.append((kw.get("only"), kw.get("day"))) or {})
    forecast.run_and_lock(conn, load_config(), day=date(2023, 10, 28))
    assert seen == [(None, date(2023, 10, 28)), (("margin2",), date(2023, 10, 28))]   # elo and margin, then margin2
    seen.clear()
    forecast.run_and_lock(conn, load_config())
    assert seen == [(None, None), (("margin2",), None)]
