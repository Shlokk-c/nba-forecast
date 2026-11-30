"""margin2 end to end on a small fake league: player box scores, injury reports from 2019-20
on, and the last days of 2020-21 not played yet."""

import ast
import importlib.util
import random
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_arenas, synthetic_games, synthetic_team_box, with_home_cities

from nbaforecast.config import GROUP_NAMES, EloSettings, Margin2Settings, MarginSettings, load_config
from nbaforecast.eval.backtest import _moved, backtest_margin2, log_experiment, truncation_check_margin2
from nbaforecast.features.availability_v2 import InjuryV2Settings
from nbaforecast.features.build import MARGIN2_COLUMNS, build_features
from nbaforecast.features.player_ratings import PlayerRatingSettings
from nbaforecast.features.schedule_stakes import ScheduleSettings
from nbaforecast.models.elo import PeekingError
from nbaforecast.models.margin import FEATURE_GROUPS, normal_cdf, run_margin
from nbaforecast.models.margin2 import reasons, run_margin2
from nbaforecast.models.stack import CONTRIBUTIONS, StackSettings

ELO = EloSettings(1500, 20, 80, 0.33, 26.8, 0.5)
SETTINGS = Margin2Settings(schedule=ScheduleSettings(stakes_sims=500))
SEASONS = (2017, 2018, 2019, 2020)   # 2017 only trains; 2018 has no stack history yet
MINUTES = [38, 36, 34, 32, 30, 28, 24, 18]                     # each team's 8 players, best first
SHARES = [0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05]      # their shares of the team's points
CONFERENCES = ["ATL", "BOS", "CHI", "MIA", "DAL", "DEN", "LAL", "PHX"]   # four East, four West
PARTS = list(CONTRIBUTIONS.values())


def league(seed=3):
    """(games, team_box, arenas, player_box, injury_reports, team_seasons) for 8 teams that
    all play every day for 130 days a season. Each player sits now and then (the best one
    more often); from 2019-20 on, most absences are on the report an hour before tip-off."""
    games = synthetic_games(SEASONS, teams=8, days=130, seed=seed, scheduled_days=6)
    arenas = synthetic_arenas(games)
    games = with_home_cities(games, arenas).assign(
        overtime_periods=np.where(games["status"] == "final", 0.0, np.nan))
    rng = random.Random(seed)
    rows, reports = [], []
    for g in games.itertuples(index=False):
        published = (datetime.fromisoformat(g.tip_utc[:-1]) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for team, pts, opp in ((g.home_team_id, g.home_pts, g.away_pts), (g.away_team_id, g.away_pts, g.home_pts)):
            for slot, (minutes, share) in enumerate(zip(MINUTES, SHARES)):
                player = team * 10 + slot
                sits = rng.random() < (0.15 if slot == 0 else 0.08)
                if g.season >= 2019 and ((sits and rng.random() < 0.8) or rng.random() < 0.03):
                    reports.append({"published_utc": published, "game_date": g.game_date, "team_id": team,
                                    "player_id": player, "status": "Out" if sits else "Questionable"})
                if sits or g.status != "final":
                    continue
                points = round(pts * share)
                rows.append({"game_id": g.game_id, "player_id": player, "team_id": team, "minutes": float(minutes),
                             "pts": points, "fgm": points // 2, "ftm": points % 2, "fga": points // 2 + 4,
                             "fta": points % 2 + 1, "fg3m": 0, "dreb": 4, "oreb": 1, "ast": 3, "stl": 1, "blk": 0,
                             "pf": 2, "tov": 2, "plus_minus": (pts - opp) * minutes / 48})
    teams = sorted(arenas["team_id"])
    team_seasons = pd.DataFrame([{"season": s, "team_id": t, "team_abbr": abbr, "team_name": abbr}
                                 for s in SEASONS for t, abbr in zip(teams, CONFERENCES)])
    return games, synthetic_team_box(games), arenas, pd.DataFrame(rows), pd.DataFrame(reports), team_seasons


@pytest.fixture(scope="module")
def data():
    return league()


@pytest.fixture(scope="module")
def features(data):
    games, team_box, arenas, player_box, reports, team_seasons = data
    return build_features(games, team_box, arenas, ELO, None, player_box, reports, None, team_seasons, SETTINGS)


@pytest.fixture(scope="module")
def run(features):
    return run_margin2(features, SETTINGS, (2018, 2020))


def test_every_game_of_the_seasons_gets_a_forecast_scheduled_ones_too(features, run):
    p = run.predictions
    assert sorted(p["game_id"]) == sorted(features.loc[features["season"] >= 2018, "game_id"])
    assert p[["home_prob", "home_margin", "sigma", "a_e"]].notna().all().all()
    scheduled = p[p["status"] == "scheduled"]
    assert len(scheduled) == 24 and scheduled["home_prob"].between(0, 1).all()
    assert [f.season for f in run.first_level_fits] == [2018, 2019, 2020]
    assert [f.season for f in run.stack_fits] == [2019, 2020]


def test_the_parts_add_up_to_the_forecast_margin(run):
    p = run.predictions
    c = p[[col for col in p if col.startswith("c_")]]
    assert c.shape[1] == len(SETTINGS.groups)
    np.testing.assert_allclose(c.sum(axis=1) + p[PARTS].sum(axis=1), p["home_margin"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(c.sum(axis=1), p["a_e"] * p["first_margin"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(p["proj_home"] - p["proj_away"], p["home_margin"], rtol=0, atol=1e-9)


def test_reasons_join_the_parts_into_readable_labels():
    # The road team is favored by 2.93: everything reads from its side.
    parts = {"c_home": 2.0, "s_home": 0.5, "c_player_strength": -4.0, "s_pbox": -0.6, "s_ppm": -0.4,
             "c_form": 0.03, "s_fast": -0.3, "c_elo": -0.5, "s_elo": 0.25, "c_rest": 0.0, "c_injuries_v2": -0.15,
             "c_motivation": 0.1, "c_stakes": 0.1, "c_altitude": 0.04, "c_fatigue": 0.0, "c_playoff": 0.0}
    # margin's own parts can sit on the same row (the two models side by side); they don't count.
    row = pd.Series({**parts, "home_margin": sum(parts.values()), "c_strength": 3.0, "c_injuries": -1.0})
    assert row.home_margin == pytest.approx(-2.93)
    got = dict(reasons(row, SETTINGS.groups))
    assert list(got) == ["players", "road", "form", "elo", "stakes", "injuries"]   # biggest first; altitude dropped
    assert got == pytest.approx({"players": 5.0, "road": -2.5, "form": 0.27, "elo": 0.25, "stakes": -0.2,
                                 "injuries": 0.15})
    assert reasons(row) == reasons(row, SETTINGS.groups)   # margin2's groups are the default


def test_reasons_add_up_to_the_margin_from_the_favorites_side(run):
    labels = 10   # home, players, form, rest, elo, injuries, stakes, altitude, fatigue, playoffs
    for row in run.predictions.itertuples(index=False):
        parts = reasons(row, SETTINGS.groups)
        shown = [label for label, _ in parts]
        assert len(shown) == len(set(shown)) and all(abs(v) >= 0.05 for _, v in parts)
        assert ("road" in shown) <= (row.home_margin < 0) and ("home" in shown) <= (row.home_margin >= 0)
        # Only the labels under 0.05 points are left out.
        assert abs(sum(v for _, v in parts) - abs(row.home_margin)) < 0.05 * (labels - len(parts)) + 1e-9


def test_forecasts_record_only_earlier_data(run):
    used = run.predictions["data_through"]
    assert used.notna().all() and (used < run.predictions["game_date"]).all()


def test_every_margin2_part_is_covered_by_the_no_peeking_check(data, monkeypatch):
    import nbaforecast.features.build as build

    games, team_box, arenas, player_box, reports, team_seasons = data
    day_of = games.set_index("game_id")["game_date"]
    peeking_games = games.loc[games["season"] == 2020, "game_id"].iloc[[10, 20, 30, 40]].tolist()
    builders = {"player_rating_features": "pr_through", "availability_v2_features": "inj2_through",
                "schedule_stakes_features": "sched_through", "ensemble_components": "comp_through"}
    for (name, column), game in zip(builders.items(), peeking_games):
        def peeking(*args, real=getattr(build, name), column=column, game=game):
            out = real(*args)   # then pretend this part used the game's own result
            return out.assign(**{column: out[column].where(out["game_id"] != game, day_of[game])})
        monkeypatch.setattr(build, name, peeking)
    features = build_features(games, team_box, arenas, ELO, None, player_box, reports, None, team_seasons, SETTINGS)
    caught = features.set_index("game_id").loc[peeking_games]
    assert (caught["data_through"] == caught["game_date"]).all()
    with pytest.raises(PeekingError):
        run_margin2(features, SETTINGS, (2020, 2020))


def test_a_season_with_no_stack_history_keeps_the_first_level(run):
    opening = run.predictions[run.predictions["season"] == 2018]
    assert len(opening) > 500
    assert (opening["home_margin"] == opening["first_margin"]).all()
    assert (opening["a_e"] == 1.0).all() and (opening[PARTS] == 0.0).all().all()
    np.testing.assert_array_equal(opening["home_prob"], normal_cdf(opening["first_margin"] / opening["sigma"]))


def test_a_single_season_run_still_gives_the_stack_its_history(features):
    # The way the daily forecast calls it. A one-season stack window makes the window's
    # length matter inside this four-season league too.
    for settings in (SETTINGS, replace(SETTINGS, stack=replace(SETTINGS.stack, train_seasons=1))):
        longer = run_margin2(features, settings, (2018, 2020)).predictions
        single = run_margin2(features, settings, (2020, 2020))
        assert [f.season for f in single.stack_fits] == [2020]
        pd.testing.assert_frame_equal(single.predictions, longer[longer["season"] == 2020].reset_index(drop=True),
                                      check_exact=True)


def test_a_table_without_margin2_inputs_gets_a_clear_error(features):
    plain = features.drop(columns=MARGIN2_COLUMNS)   # what a build without margin2 gives
    with pytest.raises(ValueError, match="no margin2 inputs .* build_features"):
        run_margin2(plain, SETTINGS)
    with pytest.raises(ValueError, match="no margin2 inputs"):
        backtest_margin2(plain, SETTINGS, 2019, 2020, ELO)


def test_a_game_without_a_stack_input_is_named_not_summed(features):
    game = features.loc[features["season"] == 2020, "game_id"].iloc[100]
    blank = features.assign(f_margin=features["f_margin"].where(features["game_id"] != game))
    with pytest.raises(ValueError, match=r"no value for some games .*'s_fast': 1, 'home_margin': 1"):
        run_margin2(blank, SETTINGS, (2020, 2020))


def test_a_game_without_a_stack_input_can_be_left_out_instead(features, run):
    # What the live forecasts do: one gap costs that game its forecast, not every game its season.
    game = features.loc[features["season"] == 2020, "game_id"].iloc[100]
    blank = features.assign(f_margin=features["f_margin"].where(features["game_id"] != game))
    out = run_margin2(blank, SETTINGS, (2020, 2020), drop_gaps=True)
    day = features.loc[features["game_id"] == game, "game_date"].item()
    assert out.dropped.to_dict("records") == [{"game_id": game, "game_date": day, "missing": "s_fast, home_margin"}]
    whole = run_margin2(features, SETTINGS, (2020, 2020)).predictions
    pd.testing.assert_frame_equal(out.predictions, whole[whole["game_id"] != game].reset_index(drop=True),
                                  check_exact=True)
    # With nothing missing, leaving gaps out changes nothing at all.
    assert run_margin2(features, SETTINGS, (2020, 2020), drop_gaps=True).predictions.equals(whole)
    assert run.dropped.empty and list(run.dropped.columns) == ["game_id", "game_date", "missing"]


def test_a_team_with_no_players_on_record_adds_no_player_gap(features):
    unknown = features["pr_home"].isna() | features["pr_away"].isna()
    assert unknown.any()   # opening night of the first season
    assert features["pr_diff"].notna().all() and (features.loc[unknown, "pr_diff"] == 0.0).all()


def test_a_missing_first_level_input_counts_as_zero(features):
    holes = np.random.default_rng(1).random(len(features)) < 0.1   # in training and forecast rows alike
    level1 = MarginSettings(groups=SETTINGS.groups, pace_sigma=False)
    blank = run_margin(features.assign(pr_diff=features["pr_diff"].mask(holes)), level1, (2018, 2020))
    zero = run_margin(features.assign(pr_diff=features["pr_diff"].mask(holes, 0.0)), level1, (2018, 2020))
    pd.testing.assert_frame_equal(blank.predictions, zero.predictions, check_exact=True)
    assert [asdict(f) for f in blank.fits] == [asdict(f) for f in zero.fits]


def test_hindsight_absences_train_the_weights_but_never_reach_a_forecast(features):
    base = run_margin2(features, SETTINGS, (2020, 2020))
    weight = {f.season: f.weights["inj2_m"] for f in base.first_level_fits}
    finals_before = (features["season"] < 2020) & (features["status"] == "final")
    trained = features.assign(inj2_m_hind=features["inj2_m_hind"].where(~finals_before, features["inj2_m_hind"] * 3))
    moved = run_margin2(trained, SETTINGS, (2020, 2020))
    assert {f.season: f.weights["inj2_m"] for f in moved.first_level_fits}[2020] != weight[2020]
    assert not np.allclose(moved.predictions["home_margin"], base.predictions["home_margin"])
    # Rewrite the hindsight column on 2020's own games, the unplayed ones included: nothing moves.
    this_season = (features["season"] == 2020).to_numpy()
    noise = np.random.default_rng(0).normal(0, 0.1, this_season.sum())
    rewritten = features.copy()
    rewritten.loc[this_season, "inj2_m_hind"] = noise
    pd.testing.assert_frame_equal(run_margin2(rewritten, SETTINGS, (2020, 2020)).predictions, base.predictions,
                                  check_exact=True)
    # The forecast column itself does reach the forecasts.
    forecast_input = features.copy()
    forecast_input.loc[this_season, "inj2_m"] = noise
    changed = run_margin2(forecast_input, SETTINGS, (2020, 2020)).predictions
    assert not np.allclose(changed["home_margin"], base.predictions["home_margin"])


def test_injury_points_turn_the_missing_lists_into_points(features, run):
    p = run.predictions.set_index("game_id")
    weight = {f.season: f.weights["inj2_m"] for f in run.first_level_fits}
    np.testing.assert_allclose(p["injury_points"], p["a_e"] * p["season"].map(weight), rtol=0, atol=1e-12)
    lists = features.set_index("game_id").loc[p.index, ["inj2_missing_home", "inj2_missing_away"]]
    assert (p["missing_home"] == lists["inj2_missing_home"]).all()
    assert (p["missing_away"] == lists["inj2_missing_away"]).all()
    assert (p.loc[p["season"] >= 2019, "missing_home"] != "").any()


def test_deleting_results_from_a_date_on_changes_no_earlier_forecast(data):
    games, team_box, arenas, player_box, reports, team_seasons = data
    # 2021-02-05 is inside the stakes window: the last 30 days of the 2020-21 schedule.
    check = truncation_check_margin2(games, team_box, player_box, reports, arenas, team_seasons, ELO, SETTINGS,
                                     "2021-02-05")
    assert check["checked"] > 1400 and check["changed"] == 0 and check["changed_columns"] == []
    assert check["max_diff"] <= 1e-9
    assert check["later_games"] > 50 and check["later_changed"] > 0.8 * check["later_games"]


def test_the_truncation_check_compares_every_column_of_every_earlier_season(data, monkeypatch):
    import nbaforecast.features.build as build

    def leaky(games, *args, real=build.availability_v2_features):
        out = real(games, *args)   # then tell every missing list how many games have been played in all
        return out.assign(inj2_missing_home=out["inj2_missing_home"] + f" [{(games['status'] == 'final').sum()}]")

    monkeypatch.setattr(build, "availability_v2_features", leaky)
    games, team_box, arenas, player_box, reports, team_seasons = data
    # Between two seasons: no 2020-21 forecast is before it, so only the earlier seasons can show the leak.
    check = truncation_check_margin2(games, team_box, player_box, reports, arenas, team_seasons, ELO, SETTINGS,
                                     "2020-07-01")
    assert check["checked"] == games["season"].between(2018, 2019).sum() == check["changed"]
    assert check["changed_columns"] == ["missing_home"] and check["max_diff"] <= 1e-9


def test_a_value_in_one_run_only_counts_as_moved():
    """The truncation check's change test: a value present in one run only is a change (a
    number gone missing, a text gone missing, a game missing from one run); none in either is not."""
    numbers = _moved(pd.Series([1.0, np.nan, np.nan, 2.0, 3.0]), pd.Series([np.nan, 1.0, np.nan, 2.0 + 1e-12, 3.1]),
                     1e-9)
    assert numbers.tolist() == [True, True, False, False, True]
    texts = _moved(pd.Series(["A (0.0100)", None, None, ""]), pd.Series([None, "A (0.0100)", None, ""]), 1e-9)
    assert texts.tolist() == [True, True, False, False]
    full = pd.DataFrame({"home_prob": [0.6, 0.4], "missing_home": ["A (0.0100)", ""]}, index=["g1", "g2"])
    cut = full.loc[["g1"]].reindex(full.index)   # g2 is not in the other run
    assert _moved(full["home_prob"], cut["home_prob"], 1e-9).tolist() == [False, True]
    assert _moved(full["missing_home"], cut["missing_home"], 1e-9).tolist() == [False, True]


@pytest.mark.parametrize("cutoff", ["2017-01-01",    # before the first game
                                    "2017-12-01",    # 2017-18 only trains: no forecast to check
                                    "2021-03-01"])   # after the last game
def test_the_truncation_check_refuses_a_cutoff_with_nothing_to_check(data, cutoff):
    games, team_box, arenas, player_box, reports, team_seasons = data
    with pytest.raises(ValueError, match="nothing to check"):
        truncation_check_margin2(games, team_box, player_box, reports, arenas, team_seasons, ELO, SETTINGS, cutoff)


def test_margin2_adds_columns_and_changes_none_of_the_others(data, features):
    games, team_box, arenas, player_box, reports, team_seasons = data
    plain = build_features(games, team_box, arenas, ELO, None, player_box, reports)
    for column in plain:   # data_through too: every part saw the same results
        pd.testing.assert_series_equal(features[column], plain[column], check_exact=True)
    assert list(features.columns) == list(plain.columns) + MARGIN2_COLUMNS
    assert {"pr_diff", "inj2_m", "inj2_m_hind", "mc_dstakes", "f_margin"} <= set(MARGIN2_COLUMNS)
    assert not {"pr_through", "inj2_through", "sched_through", "comp_through"} & set(features.columns)
    switched_off = build_features(games, team_box, arenas, ELO, None, player_box, reports, None, team_seasons,
                                  replace(SETTINGS, enabled=False))
    pd.testing.assert_frame_equal(switched_off, plain, check_exact=True)
    with pytest.raises(ValueError, match="team_seasons"):
        build_features(games, team_box, arenas, ELO, None, player_box, reports, margin2=SETTINGS)


def test_each_teams_back_to_back_flag_reaches_injuries_v2(data, features, monkeypatch):
    import nbaforecast.features.build as build

    games, _, arenas, player_box, reports, team_seasons = data
    seen = {}

    class Called(Exception):
        """Stops the build as soon as injuries v2 has its inputs."""

    def spy(games, player_box, injury_reports, b2b, *rest):
        seen["b2b"] = b2b
        raise Called

    monkeypatch.setattr(build, "player_rating_features", lambda *args: None)   # not needed here
    monkeypatch.setattr(build, "availability_v2_features", spy)
    # Every team in this league plays every day, so give the home and road teams different flags.
    flags = features.assign(b2b_home=np.arange(len(features)) % 2, b2b_away=np.arange(len(features)) // 2 % 2)
    with pytest.raises(Called):
        build.add_margin2_features(flags, games, player_box, reports, arenas, team_seasons, SETTINGS)
    pd.testing.assert_frame_equal(seen["b2b"], flags[["game_id", "b2b_home", "b2b_away"]])


def test_backtest_scores_margin2_next_to_elo_and_logs_it(features, tmp_path):
    result = backtest_margin2(features, SETTINGS, 2019, 2020, ELO)
    assert result.model == "margin2" and list(result.summary["model"]) == ["margin2", "elo", "always_home", "coin_flip"]
    assert set(result.games["season"]) == {2019, 2020} and (result.games["status"] == "final").all()
    log_experiment(tmp_path / "experiments.csv", result)
    logged = pd.read_csv(tmp_path / "experiments.csv").iloc[0]
    assert logged["model"] == "margin2" and '"stakes_sims": 500' in logged["settings"]


def test_the_config_file_gives_the_research_settings():
    cfg = load_config()
    assert cfg.margin2 == Margin2Settings()
    assert cfg.main_model == "margin"


def write_config(tmp_path, margin2_block):
    path = tmp_path / "config.yaml"
    path.write_text("data: {database: x.sqlite, raw_cache_dir: raw, first_season: 2004}\n"
                    "requests: {delay_seconds: 1, timeout_seconds: 1, max_retries: 1}\n" + margin2_block)
    return load_config(path)


def test_margin2_settings_override_only_the_keys_given(tmp_path):
    assert write_config(tmp_path, "").margin2 == Margin2Settings()
    cfg = write_config(tmp_path, "margin2:\n"
                                 "  ridge: 40\n"
                                 "  groups: [home, elo]\n"
                                 "  player_ratings: {half_life_days: 365, play_prob_prior: [[0.9, 0.5], [0.95, 0.6]]}\n"
                                 "  schedule: {altitude_teams: [1, 2]}\n")
    m2 = cfg.margin2
    assert m2.ridge == 40.0 and isinstance(m2.ridge, float) and m2.groups == ("home", "elo")
    assert m2.player_ratings == replace(PlayerRatingSettings(), half_life_days=365.0,
                                        play_prob_prior=((0.9, 0.5), (0.95, 0.6)))
    assert m2.schedule.altitude_teams == (1, 2) and m2.schedule.stakes_sims == 2000
    assert m2.injuries == InjuryV2Settings() and m2.stack == Margin2Settings().stack


@pytest.mark.parametrize("block, name", [("margin2: {ridg: 5}\n", "ridg"),
                                         ("margin2:\n  schedule: {stakes_simz: 10}\n", "stakes_simz")])
def test_an_unknown_margin2_setting_is_an_error(tmp_path, block, name):
    with pytest.raises(ValueError, match=name):
        write_config(tmp_path, block)


@pytest.mark.parametrize("block, message", [
    ("margin2: {train_seasons: 6.7}\n", "train_seasons must be a whole number"),   # never rounded down
    ("margin2:\n  schedule: {stakes_sims: true}\n", "stakes_sims must be a whole number"),
    ("margin2:\n  schedule: {altitude_teams: [1.9, 2.2]}\n", "altitude_teams must be a whole number"),
    ("margin2:\n  ridge:\n", "ridge must be a number, not None"),
    ("margin2: {ridge: {a: 1}}\n", "ridge must be a number"),
    ("margin2: {ridge: true}\n", "ridge must be a number"),   # not 1.0
    ("margin2: {enabled: 'yes'}\n", "enabled must be true or false"),
    ("margin2: {groups: home}\n", "groups must be a list"),
    ("margin2:\n  injuries: {prior_pie48_range: [-0.1, 0.4, 0.5]}\n", "prior_pie48_range must be a list of 2"),
    ("margin2:\n  player_ratings: {play_prob_prior: [[0.9, 0.5], [0.95]]}\n", "play_prob_prior must have rows"),
    ("margin2:\n  player_ratings: false\n", "player_ratings must be a block"),
    ("margin2: []\n", "margin2 must be a block"),
])
def test_a_margin2_setting_of_the_wrong_kind_is_an_error_naming_it(tmp_path, block, message):
    with pytest.raises(ValueError, match=message):
        write_config(tmp_path, block)


@pytest.mark.parametrize("block, given", [("main_model: margn\n", "'margn'"), ("main_model: Margin2\n", "'Margin2'"),
                                          ("main_model:\n", "None"), ("main_model: [margin]\n", "['margin']")])
def test_main_model_must_name_one_of_the_three_models(tmp_path, block, given):
    with pytest.raises(ValueError) as error:   # never a silent fall back to another model
        write_config(tmp_path, block)
    assert str(error.value) == f"main_model must be elo, margin or margin2, not {given}"


def test_main_model_margin2_needs_margin2_turned_on(tmp_path):
    with pytest.raises(ValueError) as error:
        write_config(tmp_path, "main_model: margin2\nmargin2: {enabled: false}\n")
    assert str(error.value) == ("main_model is margin2, but margin2 is turned off (margin2.enabled: false): "
                                "turn margin2 on, or set main_model to margin or elo")
    assert write_config(tmp_path, "main_model: margin2\n").main_model == "margin2"
    assert write_config(tmp_path, "main_model: margin\nmargin2: {enabled: false}\n").main_model == "margin"
    assert write_config(tmp_path, "main_model: elo\n").main_model == write_config(tmp_path, "").main_model == "elo"


def test_the_config_knows_every_input_group_of_the_margin_model():
    assert GROUP_NAMES == tuple(FEATURE_GROUPS)   # config.py can't import models/margin.py: keep them equal


@pytest.mark.parametrize("block, where", [("margin2: {groups: [home, playof]}\n", "margin2.groups"),
                                          ("margin: {groups: [home, playof]}\n", "margin.groups")])
def test_an_unknown_input_group_is_an_error_listing_the_real_ones(tmp_path, block, where):
    with pytest.raises(ValueError, match=f"^{where}: unknown input group 'playof'") as error:
        write_config(tmp_path, block)
    assert str(error.value).endswith(", ".join(GROUP_NAMES))


def test_settings_made_in_code_check_their_groups_too(tmp_path):
    with pytest.raises(ValueError, match="^margin2.groups: unknown input group 'playof'"):
        Margin2Settings(groups=("home", "playof"))
    with pytest.raises(ValueError, match="^margin.groups: unknown input group 'strenght'"):
        MarginSettings(groups=("home", "strenght"))
    with pytest.raises(ValueError, match="^margin.groups must be a list"):   # not split into h, o, m, e
        write_config(tmp_path, "margin: {groups: home}\n")


def test_the_stacks_pull_toward_the_first_level_stays_out_of_the_config_file(tmp_path):
    with pytest.raises(ValueError, match=r"^margin2\.stack\.prior_games can't be set in config.yaml: .*100 / 0\.21"):
        write_config(tmp_path, f"margin2:\n  stack: {{prior_games: {100 / 0.21!r}}}\n")   # not even to its value
    assert write_config(tmp_path, "margin2:\n  stack: {early_games: 20}\n").margin2.stack.prior_games == 100 / 0.21
    # Settings made in code may still change it, for experiments.
    assert Margin2Settings(stack=StackSettings(prior_games=400.0)).stack.prior_games == 400.0


def test_a_report_counts_only_if_published_30_minutes_before_tip_off(tmp_path):
    with pytest.raises(ValueError, match="at least 30"):
        write_config(tmp_path, "margin2:\n  injuries: {report_lead_minutes: -60}\n"
                               "  player_ratings: {report_lead_minutes: -60}\n")
    with pytest.raises(ValueError, match="must match"):   # player ratings would keep reading 30
        write_config(tmp_path, "margin2:\n  injuries: {report_lead_minutes: 45}\n")
    cautious = write_config(tmp_path, "margin2:\n  injuries: {report_lead_minutes: 45}\n"
                                      "  player_ratings: {report_lead_minutes: 45}\n").margin2
    assert cautious.injuries.report_lead_minutes == cautious.player_ratings.report_lead_minutes == 45
    with pytest.raises(ValueError, match="at least 30"):   # settings made in code follow the rule too
        Margin2Settings(injuries=InjuryV2Settings(report_lead_minutes=20),
                        player_ratings=PlayerRatingSettings(report_lead_minutes=20))


def test_loading_the_config_never_imports_sklearn_or_scipy():
    """config.py imports margin2's settings from the feature modules, so no project module it
    loads may import sklearn or scipy at the top (inside a function is fine): every `nba`
    command loads the config."""
    seen, todo = set(), ["nbaforecast.config"]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for node in ast.parse(Path(importlib.util.find_spec(name).origin).read_text()).body:
            imported = ([a.name for a in node.names] if isinstance(node, ast.Import)
                        else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not {m.split(".")[0] for m in imported} & {"sklearn", "scipy"}, name
            todo += [m for m in imported if m.startswith("nbaforecast")]
    assert {"nbaforecast.features.availability_v2", "nbaforecast.features.player_ratings"} <= seen
