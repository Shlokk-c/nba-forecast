"""The dashboard page (static/app.js) drawn from real endpoint answers, in Node with a small
stand-in for the browser: every section draws, the challenger never blanks the page, and a
page newer than its server (a dashboard started before an update) still shows everything.

Skipped when Node isn't installed. The stand-in has no HTML parser: it records what each
element's innerHTML and textContent were set to, which is what these checks read, and what
the challenger's answer wrote into each card's chance and fold-out (found in the cards' HTML).

Every page below is drawn in one Node run (the `drawn` fixture), each in a fresh window of
its own: SCENARIOS names them and builds each one's answers.
"""

import copy
import json
import re
import shutil
import subprocess

import pytest
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from test_dashboard import cup_answer, fake_league

from nbaforecast import forecast
from nbaforecast.dashboard import server

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node is not installed")
APP = server.STATIC / "app.js"

BROWSER = r"""
const fs = require('fs'), vm = require('vm');
const [appPath, scenariosPath] = process.argv.slice(2);
const app = new vm.Script(fs.readFileSync(appPath, 'utf8'), {filename: 'app.js'});
const scenarios = JSON.parse(fs.readFileSync(scenariosPath, 'utf8'));   // name -> {url -> {status, body}}
let page = null;   // the page being drawn: what goes wrong while it draws is its own
process.on('unhandledRejection', e => page.errors.push('unhandledRejection: ' + (e && e.stack || e)));
process.on('uncaughtException', e => page.errors.push('uncaughtException: ' + (e && e.stack || e)));
const node = props => ({...props, children: [], attributes: {}, innerHTML: '', textContent: '',
                        appendChild(child) { this.children.push(child); return child; },
                        setAttribute(name, value) { this.attributes[name] = String(value); }});

function open(routes) {
  // A fresh window: its own globals, elements and requests.
  const out = {errors: [], logged: [], requested: [], elements: {}, parts: {}};
  const element = id => out.elements[id] ??= node({id, disabled: false, onclick: null});
  // The challenger's chance ('.chp') and fold-out ('details.chal') on each card, found in the HTML
  // the cards were drawn with: one stand-in per game (and side), kept across calls.
  const part = (key, props) => out.parts[key] ??= node(props);
  const cards = () => element('games').innerHTML;
  const select = selector => {
    if (selector === '.chp')
      return [...cards().matchAll(/<span class="chp" data-game="([^"]*)" data-side="([^"]*)">/g)]
        .map(([, game, side]) => part(`chp ${game} ${side}`, {dataset: {game, side}}));
    if (selector === 'details.chal')
      return [...cards().matchAll(/<details class="chal" data-game="([^"]*)">/g)].map(([, game]) => {
        const d = part(`chal ${game}`, {dataset: {game}, removed: false, chs: node({}), chb: node({})});
        d.querySelector = s => ({'.chs': d.chs, '.chb': d.chb})[s];
        d.remove = () => { d.removed = true; };
        return d;
      });
    return [];
  };
  const window = {
    console: {error: (...a) => out.logged.push(a.map(x => x && x.stack || String(x)).join(' '))},
    document: {getElementById: element, querySelectorAll: select, createElementNS: (ns, tag) => node({tag})},
    // A computer's window (How it works starts open). The menu's marking never runs here: no frame is ever
    // drawn, and nothing scrolls (test_the_menu_marks_the_section_at_the_top_of_the_screen checks it).
    innerWidth: 1280, addEventListener: () => {}, requestAnimationFrame: () => 0,
    setInterval: () => 0,
    fetch: async url => {
      out.requested.push(url);
      const r = routes[url] ?? {status: 404, body: {detail: 'Not Found'}};
      return {ok: r.status === 200, status: r.status, json: async () => r.body};
    },
  };
  return {out, window};
}

const shown = e => ({innerHTML: e.innerHTML, textContent: e.textContent, children: e.children.length, open: e.open ?? null});
(async () => {
  const pages = {};
  for (const [name, routes] of Object.entries(scenarios)) {
    const {out, window} = open(routes);
    page = out;
    try { app.runInContext(vm.createContext(window)); } catch (e) { out.errors.push('thrown: ' + (e && e.stack || e)); }
    // Every answer comes at once (no timers in app.js): the page is drawn long before this.
    await new Promise(resolve => setTimeout(resolve, 50));
    pages[name] = {errors: out.errors, logged: out.logged, requested: out.requested,
                   elements: Object.fromEntries(Object.entries(out.elements).map(([id, e]) => [id, shown(e)])),
                   parts: Object.fromEntries(Object.entries(out.parts).map(([key, p]) => [key, {
                     text: p.textContent, removed: p.removed ?? false, chs: p.chs?.textContent ?? null,
                     chb: p.chb?.innerHTML ?? null}]))};
  }
  process.stdout.write(JSON.stringify(pages));
})();
"""

PLAYOFFS = {"sims": 1000, "tau": 2.5, "games_played": 600, "model": "margin", "teams": [
    {"team": t, "name": f"Team {t}", "conference": conf, "wins": 41.0, "wins_low": 35, "wins_high": 47,
     "playin": 0.2, "make_playoffs": 0.6, "second_round": 0.3, "conf_finals": 0.15, "finals": 0.07, "title": 0.03}
    for t, conf in (("T1", "East"), ("T2", "East"), ("T3", "West"), ("T4", "West"))]}
NOTE = forecast.PROVISIONAL.format(day="2024-01-08")   # the day doesn't matter here: the page shows what it's sent


def encoded(payload):
    """What the endpoint sends: FastAPI's encoder, then a strict JSON response (no NaN)."""
    return json.loads(JSONResponse(jsonable_encoder(payload)).body)


@pytest.fixture(scope="module")
def answers(tmp_path_factory):
    """The server's answers on test_dashboard's fake league, by URL, as the page asks for them.
    margin2 can't run there (no player box scores), so its forecasts and health are made up in
    the same shape. Scenarios change copies only."""
    cfg, day = fake_league(tmp_path_factory.mktemp("page") / "nba.sqlite")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(server, "load_config", lambda: cfg)
        server._cache.clear()
        try:
            return server_answers(day)
        finally:
            server._cache.clear()


def server_answers(day):
    tonight = encoded(server.tonight(day))
    main_health = encoded(server.health())
    challenger = {"available": True, "model": "margin2", "reason": None, "date": tonight["date"],
                  "out_label": "expected out", "out_note": "Points are each player's expected missing value.",
                  "provisional": False, "provisional_note": "",
                  "notes": [], "games": [{"game_id": g["game_id"], "home_prob": 0.55, "home_margin": 1.2,
                                          "proj_home": 111, "proj_away": 110,
                                          "reasons": [{"label": "players", "points": 1.2}], "reasons_side": "home",
                                          "out_home": [], "out_away": [], "locked": True,
                                          "locked_pick": {"home_prob": 0.55, "home_margin": 1.2,
                                                          "locked_at_utc": f"{tonight['date']}T12:00:41Z"}}
                                         for g in tonight["games"]]}
    challenger_health = {**copy.deepcopy(main_health), "model": "margin2", "role": "challenger",
                         "label": "margin2 (challenger), validation 2022-23 to 2023-24"}
    challenger_health["summary"]["margin2"] = challenger_health["summary"].pop("margin")
    challenger_health.pop("final_test", None)
    ok = lambda body: {"status": 200, "body": body}
    return {"/api/status": ok(encoded(server.status())), "/api/tonight": ok(tonight), "/api/health": ok(main_health),
            "/api/log": ok(encoded(server.log())), "/api/playoffs": ok(PLAYOFFS), "/api/cup": ok(encoded(server.cup())),
            f"/api/challenger?date={tonight['date']}": ok(challenger),
            "/api/health?model=margin2": ok(challenger_health)}


def challenger_url(routes):
    return next(u for u in routes if u.startswith("/api/challenger"))


# --- the pages drawn: name -> its answers, built from the server's ----------------------------

def challenger_failed(answers):
    routes = copy.deepcopy(answers)
    routes[challenger_url(routes)]["body"] = {"available": False, "model": "margin2", "reason": "RuntimeError: boom",
                                              "date": None, "games": [], "notes": []}
    return routes


def old_server(answers):
    """A dashboard started before this update serves the old answers (no challenger anywhere)
    while the browser loads the new page."""
    old = copy.deepcopy(answers)
    for key in ("challenger", "main_model", "main_state", "odds_model", "autorun"):
        old["/api/status"]["body"].pop(key)
    for key in ("challenger", "out_label", "provisional", "provisional_note"):
        old["/api/tonight"]["body"].pop(key)
    for game in old["/api/tonight"]["body"]["games"]:
        game.pop("locked_pick")
    for key in ("challenger", "head_to_head"):
        old["/api/log"]["body"].pop(key)
    for row in old["/api/log"]["body"]["rows"]:
        row.pop("challenger_prob")
        row.pop("backup")
    for key in ("available", "role", "label"):
        old["/api/health"]["body"].pop(key)
    old.pop(challenger_url(old))
    old["/api/health?model=margin2"] = old["/api/health"]   # the old server ignores ?model
    return old


def after_the_switch(answers):
    """main_model: margin2 makes margin the challenger: its validation is the one shown as the challenger's."""
    routes = copy.deepcopy(answers)
    status = routes["/api/status"]["body"]
    status.update(model="margin2", main_model="margin2", main_state="ready",
                  challenger={**status["challenger"], "model": "margin", "state": "ready"})
    routes["/api/health?model=margin"] = {"status": 200, "body": {
        **copy.deepcopy(answers["/api/health"]["body"]), "role": "challenger",
        "label": "margin (challenger), validation 2022-23 to 2023-24"}}
    return routes


def provisional_after_the_switch(answers):
    """After the switch, margin2's cards for a day after the next game day; margin's view in the fold-outs."""
    routes = after_the_switch(answers)
    routes["/api/tonight"]["body"].update(model="margin2", challenger="margin", out_label="expected out",
                                          provisional=True, provisional_note=NOTE)
    routes[challenger_url(routes)]["body"].update(model="margin", out_label="out", out_note="")
    return routes


def provisional(answers):
    """margin2, the challenger, for a day after the next game day."""
    routes = copy.deepcopy(answers)
    routes[challenger_url(routes)]["body"].update(provisional=True, provisional_note=NOTE)
    return routes


def broken(section):
    def build(answers):
        routes = copy.deepcopy(answers)
        routes[f"/api/{section}"]["body"] = None   # an answer the page can't draw
        return routes
    return build


def log_500(answers):
    routes = copy.deepcopy(answers)
    routes["/api/log"] = {"status": 500, "body": {"detail": "Internal Server Error"}}
    return routes


def playoff_order(answers):
    """Title odds and projected records that disagree: IND has a sliver of a title chance and CHI
    none, but CHI projects better. The table follows the record."""
    routes = copy.deepcopy(answers)
    teams = [("IND", 28.4, 0.04, 0.001), ("CHI", 32.6, 0.15, 0.0), ("BOS", 54.2, 1.0, 0.12),
             ("NYK", 52.1, 0.99, 0.08), ("DET", 52.9, 0.99, 0.07)]
    routes["/api/playoffs"]["body"] = {**PLAYOFFS, "teams": [
        {"team": t, "name": f"Team {t}", "conference": "East", "wins": w, "wins_low": int(w) - 6,
         "wins_high": int(w) + 6, "playin": 0.1, "make_playoffs": p, "second_round": p / 2, "conf_finals": p / 4,
         "finals": p / 8, "title": title} for t, w, p, title in teams]}
    return routes


def automatic_update(**row):
    """The automatic update's row as /api/status sends it (autorun_status.summary)."""
    def build(answers):
        routes = copy.deepcopy(answers)
        routes["/api/status"]["body"]["autorun"] = row
        return routes
    return build


SAVED_AT = "2026-11-28T23:20:25Z"   # when Nov 28, 2026's margin forecasts were saved: 6:20 PM ET


def locked_earlier(answers):
    """A day whose saved forecasts differ from the newest ones, like Nov 28, 2026 in the README's
    screenshot (saved before the injury input was added). The cards show the newest numbers; the
    saved ones (locked_pick) differ for some games:
        0  PHI @ HOU, final 93-131: newest HOU 82%, saved HOU 72% and 7.5 (Houston's real saved row,
           0.7208 and 7.548, rounded as the server sends it)
        1  final, the home team won: the newest pick (home) would be a hit, but the saved pick was the away team
        2  final, nothing saved
        3  not played yet, nothing saved
        4  not played yet, saved with the numbers shown, at 6:30 PM in daylight time
    margin2's own saved forecasts, for its fold-outs: game 0 the same as its newest, game 1 the away
    team, game 2 none."""
    routes = copy.deepcopy(answers)
    games = routes["/api/tonight"]["body"]["games"]
    saved = lambda prob, margin, at=SAVED_AT: {"home_prob": prob, "home_margin": margin, "locked_at_utc": at}
    games[0]["home"].update(abbr="HOU", name="Houston Rockets")
    games[0]["away"].update(abbr="PHI", name="Philadelphia 76ers")
    games[0].update(status="final", home_pts=131, away_pts=93, home_prob=0.82, home_margin=11.9,
                    locked_pick=saved(0.7208, 7.5))
    games[1].update(status="final", home_pts=110, away_pts=104, home_prob=0.6, home_margin=2.0,
                    locked_pick=saved(0.4, -1.5))
    games[2].update(status="final", home_pts=99, away_pts=101, locked_pick=None)
    games[3].update(locked_pick=None)
    games[4].update(locked_pick=saved(games[4]["home_prob"], games[4]["home_margin"], "2026-10-21T22:30:00Z"))
    for g in games:
        g["locked"] = g["locked_pick"] is not None
    views = routes[challenger_url(routes)]["body"]["games"]
    views[0]["locked_pick"] = saved(0.55, 1.2, "2026-11-28T23:20:58Z")
    views[1]["locked_pick"] = saved(0.45, -0.8, "2026-11-28T23:20:58Z")
    views[2]["locked_pick"] = None
    for g in views:
        g["locked"] = g["locked_pick"] is not None
    return routes


def before_locked_pick(answers):
    """The same day from a dashboard started before locked_pick existed: it says only whether each game was locked."""
    routes = locked_earlier(answers)
    for g in routes["/api/tonight"]["body"]["games"] + routes[challenger_url(routes)]["body"]["games"]:
        g.pop("locked_pick")
    return routes


BACKUP_AT = "2026-11-28T17:01:00Z"   # the automatic update's backup save that day: 12:01 PM ET
# As forecast.backup_line words it (test_backup_save's head-to-head numbers).
BACKUP_LINE = ("Backup saves (not counted toward the switch rule): margin vs margin2 on 2 graded games: Brier 0.1600 "
               "vs 0.0900 (difference -0.0700 ± 0.0000); 1 more pending")
BACKUP_NOTE = "the game has no regular save from before tip-off, so the backup saved earlier that day is graded"


def backup_saved(answers):
    """locked_earlier's day, the regular save having missed two games: they're graded on the automatic update's
    backup from 12:01 PM ET (locked_pick's `backup`). Houston (game 0) with other numbers than the newest, game 4
    with the numbers shown; margin2's backup of Houston in its fold-out. The log's first row is graded on its
    backup, and the head-to-head has its backup line."""
    routes = locked_earlier(answers)
    games = routes["/api/tonight"]["body"]["games"]
    for g in (games[0], games[4], routes[challenger_url(routes)]["body"]["games"][0]):
        g["locked_pick"].update(locked_at_utc=BACKUP_AT, backup=True)
    log = routes["/api/log"]["body"]
    log["rows"][0]["backup"] = True
    log["head_to_head"]["backup_line"] = BACKUP_LINE
    return routes


def card_details(answers):
    """Cards with more on them than the fake league has:
        0  both teams on a back-to-back, at the Toyota Center, 7:00 PM
        1  a Cup knockout game at a neutral site, 9:30 PM
        2  a toss-up whose margin rounds to 0.0, its reasons told from the away team's side (from -0.04)
        3  a playoff game
        4  a plain regular-season game
    margin2's view favours the away team in game 0 (its own reasons_side, while margin's card says the
    home team), and in game 1 comes from a server started before reasons_side (a margin below 0)."""
    routes = copy.deepcopy(answers)
    games = routes["/api/tonight"]["body"]["games"]
    plain = {"game_type": "regular", "cup_stage": None, "neutral": False}
    games[0]["away"]["b2b"] = games[0]["home"]["b2b"] = True
    games[1]["away"]["b2b"] = games[1]["home"]["b2b"] = False
    games[0].update(plain, tip_et="7:00 PM", arena="Toyota Center", home_prob=0.82, home_margin=11.9, reasons_side="home")
    games[1].update(plain, tip_et="9:30 PM", arena="T-Mobile Arena", neutral=True, cup_stage="knockout", home_prob=0.7,
                    home_margin=6.0, reasons_side="home")
    games[2].update(plain, home_prob=0.499, home_margin=0.0, reasons_side="away")
    games[3].update(plain, game_type="playoffs", home_prob=0.7, home_margin=6.0, reasons_side="home")
    games[4].update(plain, home_prob=0.65, home_margin=4.0, reasons_side="home")
    views = routes[challenger_url(routes)]["body"]["games"]
    views[0].update(home_prob=0.3, home_margin=-3.4, reasons_side="away")
    views[1].update(home_prob=0.42, home_margin=-2.0)
    views[1].pop("reasons_side")
    return routes


# The days the head-to-head left out, as /api/log sends them (server._apart_days). Dec 13, 2026's is
# real: margin saved at 19:55:30 UTC and margin2 at 20:37:54, 42 minutes 24 seconds later.
DEC_13 = {"date": "2026-12-13", "games": 4, "later": "margin2", "earlier": "margin", "min_seconds": 2544, "max_seconds": 2544}
MANY_DAYS = [DEC_13,
             {"date": "2026-12-12", "games": 1, "later": "margin", "earlier": "margin2", "min_seconds": 920, "max_seconds": 920},
             {"date": "2026-12-10", "games": 3, "later": "margin2", "earlier": "margin", "min_seconds": 2544, "max_seconds": 11100},
             {"date": "2026-12-09", "games": 2, "later": "margin2", "earlier": "margin", "min_seconds": 960, "max_seconds": 960},
             {"date": "2026-12-08", "games": 1, "later": "margin2", "earlier": "margin", "min_seconds": 3600, "max_seconds": 3600},
             {"date": "2026-12-05", "games": 2, "later": "margin2", "earlier": "margin", "min_seconds": 1000, "max_seconds": 1000},
             {"date": "2026-12-01", "games": 3, "later": "margin", "earlier": "margin2", "min_seconds": 4000, "max_seconds": 4000}]
# Dec 8 with saves both ways round: server._apart_days sends such a day as two entries, one for each model that
# saved later, side by side. Here they're the 5th and 6th, so a cut after five entries would split the day.
BOTH_WAYS = [*MANY_DAYS[:4],
             {"date": "2026-12-08", "games": 2, "later": "margin", "earlier": "margin2", "min_seconds": 1200, "max_seconds": 1200},
             *MANY_DAYS[4:]]


def head_to_head(model_a="margin", model_b="margin2", games=10, days=(DEC_13,), decision=None):
    """The head-to-head as /api/log sends it, its numbers Dec 13, 2026's by default: 10 shared graded
    games, Brier 0.2436 for margin and 0.2630 for margin2, Dec 13's 4 games left out, and 5 games
    saved by margin only. The rule and the line are forecast's, as `nba log` prints them."""
    h = {"model_a": model_a, "model_b": model_b, "games": games, "pending": 0, "apart": sum(d["games"] for d in days),
         "gone": 0, "only_a": 5, "only_b": 0, "a": {"accuracy": 0.7, "brier": 0.2436, "log_loss": 0.68, "spread_mae": 11.0},
         "b": {"accuracy": 0.7, "brier": 0.263, "log_loss": 0.72, "spread_mae": 11.2},
         "brier_diff": 0.0194, "brier_diff_se": 0.0143, "decision": decision}
    h["rule"] = forecast.switch_rule(h)
    return h | {"line": forecast.head_to_head_line(h), "apart_days": list(days), "same_run_minutes": forecast.SAME_RUN_MINUTES}


# The prediction log's records, made up near Dec 13, 2026's (margin's is the real one: 10-3 on 13 graded, 19 saved).
DEC_13_RECORDS = {
    "summary": {"locked": 19, "graded": 13, "hits": 10, "misses": 3, "accuracy": 0.7692, "brier": 0.2561, "spread_mae": 11.3},
    "elo_summary": {"locked": 20, "graded": 14, "hits": 8, "misses": 6, "accuracy": 0.5714, "brier": 0.27, "spread_mae": 12.0},
    "challenger": {"model": "margin2", "summary": {"locked": 14, "graded": 10, "hits": 7, "misses": 3, "accuracy": 0.7,
                                                   "brier": 0.263, "spread_mae": 11.0}}}


def with_head_to_head(h2h, drop=(), **log):
    """The answers with this head-to-head in /api/log (without the keys in `drop`), and `log`'s keys set there."""
    def build(answers):
        routes = copy.deepcopy(answers)
        body = routes["/api/log"]["body"]
        body.update(copy.deepcopy(log), head_to_head={k: v for k, v in copy.deepcopy(h2h).items() if k not in drop})
        return routes
    return build


DECIDED = {"games": 500, "through": "2027-02-11", "brier_a": 0.214, "brier_b": 0.21, "brier_diff": -0.004, "brier_diff_se": 0.003}
GRADED_530 = {"summary": {**DEC_13_RECORDS["summary"], "locked": 540, "graded": 530, "hits": 360, "misses": 170}}
HEAD_TO_HEAD_SCENARIOS = {
    "head to head": with_head_to_head(head_to_head(), **DEC_13_RECORDS),
    "head to head, many days": with_head_to_head(head_to_head(days=MANY_DAYS)),
    "head to head, a day both ways": with_head_to_head(head_to_head(days=BOTH_WAYS)),
    # A dashboard started before this update sends no days, only the count.
    "head to head, older server": with_head_to_head(head_to_head(), drop=("apart_days", "same_run_minutes")),
    "head to head, decided": with_head_to_head(head_to_head(games=530, days=(), decision=DECIDED), **GRADED_530),
    "head to head, after the switch": with_head_to_head(head_to_head("margin2", "margin", days=())),
}


# The real 2026 odds from before the knockouts (win QF, win SF, win the Cup). In the East the two
# likeliest finalists, DET and BOS, met in a quarterfinal, so they could never meet in a semifinal.
ODDS_2026 = {"SAS": (0.7454, 0.4494, 0.2745), "POR": (0.6262, 0.3049, 0.1613), "DET": (0.5122, 0.3254, 0.1582),
             "BOS": (0.4878, 0.2785, 0.146), "ATL": (0.5487, 0.2193, 0.0916), "PHI": (0.4513, 0.1768, 0.0731),
             "MEM": (0.3738, 0.1478, 0.0604), "DAL": (0.2546, 0.0979, 0.0349)}


def with_2026_odds(cup):
    """A Cup answer with the real 2026 odds from before the knockouts, in the bracket and the table."""
    for side in [s for b in cup["bracket"].values() for pair in b["quarters"] for s in pair] + cup["contenders"]:
        side["win_qf"], side["win_sf"], side["champion"] = ODDS_2026[side["team"]]
    cup["contenders"].sort(key=lambda c: -c["champion"])
    return cup


@pytest.fixture(scope="module")
def cups(tmp_path_factory):
    """/api/cup at each stage of test_dashboard's small 2026 Cup, which goes as the real one did, by
    stage; once the field is set, with the real odds from before the knockouts (with_2026_odds)."""
    answer = lambda played, today, **kw: cup_answer(tmp_path_factory.mktemp("cup"), played, today, **kw)
    return {"groups": answer(0, "2026-11-24", groups_done=False, sims=200),
            **{stage: with_2026_odds(answer(played, today)) for stage, played, today in (
                ("before", 0, "2026-12-04"), ("under way", 2, "2026-12-04"), ("semifinals next", 4, "2026-12-05"),
                ("final next", 6, "2026-12-08"), ("over", 7, "2026-12-13"))}}


def cup_stage(stage, drop=(), **edits):
    """The answers with /api/cup at `stage` of the 2026 Cup (`cups`), without the keys in `drop`
    and with `edits` made to it."""
    def build(answers, cups):
        routes = copy.deepcopy(answers)
        routes["/api/cup"]["body"] = {k: v for k, v in copy.deepcopy(cups[stage]).items() if k not in drop} | edits
        return routes
    return build


CUP_SCENARIOS = {f"cup {stage}": cup_stage(stage)
                 for stage in ("groups", "before", "under way", "semifinals next", "final next", "over")}
# A dashboard started before the Cup results serves the old answer while the browser loads the new page.
CUP_SCENARIOS["cup old server"] = cup_stage("before", drop=("knockouts", "odds_as_of", "over", "group_games"))
CUP_SCENARIOS["cup old server, groups"] = cup_stage("groups", drop=("knockouts", "odds_as_of", "over", "group_games"))
# Once the new season's schedule is stored, before its first Cup game.
CUP_SCENARIOS["cup groups not started"] = cup_stage("groups", group_games={"played": 0, "total": 60})

AUTO_SAVED = {"state": "on", "level": "ok", "text": "saved 6:31 PM ET · 5/5",
              "line": "Jan 8: 5 of 5 games saved at 5:31 PM CST"}
AUTO_FAILED = {"state": "on", "level": "bad", "text": "not saved: run nba update",
               "line": "Jan 8: 5 game(s) not saved, and no more automatic tries today: run nba update before 6:30 PM CST"}
# Dec 13, 2026: elo and margin saved every game, margin2 only 4 of 6, after 2 had tipped and too late to be compared.
AUTO_SHORT = {"state": "on", "level": "warn", "text": "saved 2:55 PM ET · 6/6 · margin2 4/6",
              "line": "Dec 13: 6 of 6 games saved at 1:55 PM CST; margin2 saved 4 of 6 at 2:37 PM CST (2 tipped before "
                      "it saved), more than 15 min after margin, so those 4 are left out of the head-to-head"}
# Served from a copy of the project the job doesn't run (a second checkout).
AUTO_ELSEWHERE = {"state": "elsewhere", "level": "plain", "text": "in another folder", "folder": "~/Projects/NBA Model",
                  "line": "the job runs the copy in ~/Projects/NBA Model, not this one; nothing needs doing here"}
BROKEN = ["status", "log", "health"]
SCENARIOS = {"as served": copy.deepcopy, "challenger failed": challenger_failed, "old server": old_server,
             "after the switch": after_the_switch, "provisional after the switch": provisional_after_the_switch,
             "provisional": provisional, "log 500": log_500, "playoff order": playoff_order,
             "auto saved": automatic_update(**AUTO_SAVED), "auto failed": automatic_update(**AUTO_FAILED),
             "auto unknown": automatic_update(state="unknown"), "auto challenger short": automatic_update(**AUTO_SHORT),
             "auto elsewhere": automatic_update(**AUTO_ELSEWHERE),
             "locked earlier": locked_earlier, "before locked_pick": before_locked_pick, "card details": card_details,
             "backup saved": backup_saved,
             **HEAD_TO_HEAD_SCENARIOS, **{f"broken {s}": broken(s) for s in BROKEN}}


def draw_all(scenarios, tmp_path, app=APP):
    """Load the page once per scenario (name -> answers by URL), all in one Node run; returns
    what each drew, its errors and its requests, by name."""
    (tmp_path / "browser.js").write_text(BROWSER)
    (tmp_path / "scenarios.json").write_text(json.dumps(scenarios))
    run = subprocess.run([NODE, str(tmp_path / "browser.js"), str(app), str(tmp_path / "scenarios.json")],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    pages = json.loads(run.stdout)
    assert list(pages) == list(scenarios)
    for page in pages.values():
        page["html"] = {k: v["innerHTML"] for k, v in page["elements"].items()}
        page["text"] = {k: v["textContent"] for k, v in page["elements"].items()}
    return pages


@pytest.fixture(scope="module")
def drawn(answers, cups, tmp_path_factory):
    """name -> (the answers, the page drawn from them), for every scenario."""
    routes = {name: build(answers) for name, build in SCENARIOS.items()}
    routes |= {name: build(answers, cups) for name, build in CUP_SCENARIOS.items()}
    pages = draw_all(routes, tmp_path_factory.mktemp("node"))
    return {name: (routes[name], pages[name]) for name in routes}


def every_section_drawn(page, routes):
    games = routes["/api/tonight"]["body"]["games"]
    assert games and page["html"]["games"].count('<div class="game">') == len(games)
    assert page["html"]["kpis"].count('class="kpi"') == 4
    assert page["html"]["logrows"].count("<tr>") == len(routes["/api/log"]["body"]["rows"]) > 0
    assert "validation" in page["html"]["scores"] and page["html"]["po-East"].count("<tr") == 2
    assert page["elements"]["cal"]["children"] > 0 and page["elements"]["brier"]["children"] > 0   # both charts
    assert page["text"]["subtitle"] and not page["text"]["subtitle"].startswith("Loading")
    assert "/api/health?model=margin2" in page["requested"]


def test_the_page_draws_every_section_and_the_challenger(drawn):
    routes, page = drawn["as served"]
    assert page["errors"] == [] and page["logged"] == []
    every_section_drawn(page, routes)
    assert "Some data failed" not in page["text"]["subtitle"]
    assert "margin2 (challenger), validation 2022-23 to 2023-24" in page["html"]["scores-challenger"]
    assert "Switch rule (decided on the first 500 shared graded games" in page["html"]["h2h"]
    assert "not yet: 0 of 500 shared games" in page["html"]["h2h"]


def test_the_challengers_state_follows_its_answer(answers, drawn):
    # /api/status said "computing"; once /api/challenger answers, the sidebar and chip say so.
    assert answers["/api/status"]["body"]["challenger"]["state"] == "computing"
    _, page = drawn["as served"]
    assert "challenger margin2 · ready" in page["html"]["chips"] and "computing" not in page["html"]["chips"]
    assert '<span class="ok" title="ready">ready</span>' in page["html"]["sys"]
    _, page = drawn["challenger failed"]
    assert "challenger margin2 · failed" in page["html"]["chips"] and page["errors"] == []


def test_the_challengers_view_fills_each_card(drawn):
    # Its chance next to Elo's, and its view in the fold-out: pick, spread, reasons, nothing provisional.
    routes, page = drawn["as served"]
    games = routes["/api/tonight"]["body"]["games"]
    assert page["errors"] == [] and games
    for g in games:
        assert page["parts"][f"chp {g['game_id']} home"]["text"] == " · margin2 55%"
        assert page["parts"][f"chp {g['game_id']} away"]["text"] == " · margin2 45%"
        view = page["parts"][f"chal {g['game_id']}"]
        assert view["chs"] == f"{g['home']['abbr']} 55% · −1.2 · locked" and not view["removed"]
        assert "+1.2 players" in view["chb"] and "provisional" not in view["chb"]
    assert page["text"]["slate-note"] == ""
    _, failed = drawn["challenger failed"]
    views = [p for key, p in failed["parts"].items() if key.startswith("chal ")]
    assert views and all(v["chs"] == "unavailable" and "RuntimeError: boom" in v["chb"] for v in views)


def test_a_day_after_the_next_game_day_is_marked_provisional_in_margin2s_view(drawn):
    _, page = drawn["provisional"]
    views = [p for key, p in page["parts"].items() if key.startswith("chal ")]
    assert page["errors"] == [] and views
    note = NOTE.replace("'", "&#39;")   # as app.js escapes it into the fold-out's HTML
    assert all(v["chs"].endswith(" · locked · provisional") and f'<div class="note">{note}</div>' in v["chb"]
               for v in views)
    assert page["text"]["slate-note"] == ""   # the main model, margin, isn't provisional


def test_after_the_switch_margin2s_provisional_day_is_noted_above_its_cards(drawn):
    _, page = drawn["provisional after the switch"]
    assert page["errors"] == [] and page["text"]["slate-note"] == NOTE
    views = [p for key, p in page["parts"].items() if key.startswith("chal ")]
    assert views and not any("provisional" in v["chs"] + v["chb"] for v in views)   # margin's view
    chances = [p["text"] for key, p in page["parts"].items() if key.startswith("chp ")]
    assert chances and all(c.startswith(" · margin ") for c in chances)
    # margin2 is the main model now: nothing calls it the challenger.
    assert "challenger margin · ready" in page["html"]["chips"] and "margin (challenger)" in page["html"]["sys"]
    assert "margin2 (challenger)" not in json.dumps(page) and "challenger margin2" not in json.dumps(page)


def css_rules() -> dict[str, str]:
    """style.css as selector -> every declaration made for it (spaces left out, comments ignored)."""
    css = re.sub(r"/\*.*?\*/", "", (server.STATIC / "style.css").read_text(), flags=re.S)
    rules = {}
    for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        for selector in selectors.split(","):
            rules[selector.strip()] = rules.get(selector.strip(), "") + body.replace(" ", "") + ";"
    return rules


def test_both_chances_stay_on_one_line(drawn):
    # "Elo says 61% · margin2 58%" never wraps inside: Elo's chance and the challenger's are each kept
    # whole (white-space: nowrap), and nothing can break between them.
    _, page = drawn["as served"]
    together = re.findall(r'<span class="elop">Elo says \d+%</span><span class="chp" data-game="[^"]+" '
                          r'data-side="(?:home|away)"> · margin2 …</span>', page["html"]["games"])
    assert len(together) == 2 * page["html"]["games"].count('<div class="game">') > 0
    assert all("white-space:nowrap" in css_rules()[selector] for selector in (".elop", ".chp"))


def test_a_page_newer_than_its_server_still_draws_everything(drawn):
    old, page = drawn["old server"]
    assert page["errors"] == [] and page["logged"] == []
    every_section_drawn(page, old)
    assert "predates margin2: restart nba dashboard" in page["html"]["scores-challenger"]
    assert page["html"]["h2h"] == ""


def test_after_the_switch_the_page_asks_for_the_challengers_own_health(drawn):
    _, page = drawn["after the switch"]
    assert page["errors"] == [] and "/api/health?model=margin" in page["requested"]
    assert "/api/health?model=margin2" not in page["requested"]
    assert "margin (challenger), validation 2022-23 to 2023-24" in page["html"]["scores-challenger"]
    assert "margin2 model" in page["html"]["chips"] and "challenger margin · ready" in page["html"]["chips"]


@pytest.mark.parametrize("broken", BROKEN)
def test_one_section_that_cannot_be_drawn_leaves_the_others(broken, drawn):
    routes, page = drawn[f"broken {broken}"]
    assert page["errors"] == [] and f"Some data failed to load: {broken}: " in page["text"]["subtitle"]
    assert page["html"]["games"].count('<div class="game">') == len(routes["/api/tonight"]["body"]["games"])
    assert "/api/health?model=margin2" in page["requested"]
    if broken != "log":
        assert page["html"]["logrows"].count("<tr>") > 0


def test_a_failed_request_is_named_and_the_rest_drawn(drawn):
    _, page = drawn["log 500"]
    assert page["errors"] == [] and page["text"]["subtitle"] == "Some data failed to load: /api/log 500"
    assert page["html"]["games"].count('<div class="game">') > 0 and "validation" in page["html"]["scores"]


def test_the_playoff_tables_follow_the_projected_record(drawn):
    _, page = drawn["playoff order"]
    assert page["errors"] == []
    assert re.findall(r'<td class="t">([A-Z]+)</td>', page["html"]["po-East"]) == ["BOS", "DET", "NYK", "CHI", "IND"]


def auto_row(cls: str, title: str, *facts: str) -> str:
    """The sidebar's automatic update row as app.js autoRow draws it: the label, then the value as a line of
    facts (it wraps only between two of them, and goes under the label when the two don't fit side by side)."""
    shown = "".join(f"<span>{fact}</span>" for fact in facts)
    return (f'<div class="auto"><span>auto update</span><span class="{cls}" title="{title}">'
            f'<span class="facts"><span>{shown}</span></span></span></div>')


def test_the_sidebar_shows_the_automatic_update(drawn):
    # Off here (no job installed): a dim row and no chip.
    _, page = drawn["as served"]
    assert auto_row("dim", "off", "off") in page["html"]["sys"]
    assert "auto update" not in page["html"]["chips"]
    _, page = drawn["auto saved"]
    assert page["errors"] == []
    assert auto_row("ok", AUTO_SAVED["line"], "saved 6:31 PM ET", "5/5") in page["html"]["sys"]
    assert "auto update" not in page["html"]["chips"]
    _, page = drawn["auto unknown"]
    assert auto_row("", "", "unknown") in page["html"]["sys"]


def test_a_challenger_that_fell_short_turns_the_row_amber_without_a_chip(drawn):
    # Dec 13, 2026: the day's games are saved, so nothing is red, but margin2 missed 2 games and saved the
    # other 4 too late for the head-to-head. The row is amber, says so on hover, and wraps between its facts.
    _, page = drawn["auto challenger short"]
    assert page["errors"] == [] and page["logged"] == []
    assert auto_row("warn", AUTO_SHORT["line"], "saved 2:55 PM ET", "6/6", "margin2 4/6") in page["html"]["sys"]
    assert "auto update" not in page["html"]["chips"]


def test_a_copy_the_job_does_not_run_shows_a_plain_row_naming_the_other(drawn):
    _, page = drawn["auto elsewhere"]
    assert page["errors"] == [] and page["logged"] == []
    assert auto_row("", AUTO_ELSEWHERE["line"], "in another folder") in page["html"]["sys"]
    assert "auto update" not in page["html"]["chips"] and "nba auto" not in page["html"]["sys"]


def test_the_automatic_update_row_never_splits_its_label(drawn):
    # 'auto update' plus 'saved 6:31 PM ET · 5/5' is wider than the sidebar (191 px of 11 px SF Mono). The row
    # wraps instead of squeezing both: the value moves under the label, whole, and breaks only between facts.
    assert "flex-wrap:wrap" in css_rules()[".sys .auto"]


def test_a_day_the_automatic_update_failed_gets_a_red_chip(drawn):
    _, page = drawn["auto failed"]
    assert page["errors"] == [] and page["logged"] == []
    assert '<span class="bad" title="' in page["html"]["sys"] and ">not saved: run nba update</span>" in page["html"]["sys"]
    assert (f'<span class="chip bad" title="{AUTO_FAILED["line"]}">auto update · not saved: run nba update</span>'
            in page["html"]["chips"])
    css = (server.STATIC / "style.css").read_text()
    assert ".chip.bad{" in css and ".sys .dim{" in css


def test_a_server_without_the_automatic_update_shows_no_row(drawn):
    _, page = drawn["old server"]
    assert page["errors"] == [] and "auto update" not in page["html"]["sys"] + page["html"]["chips"]


# --- the forecast saved before tip-off: the badge and the grade ----------------------------------

def cards(page, routes) -> list[str]:
    """Each card's HTML, in the order the games were sent."""
    drawn = page["html"]["games"].split('<div class="game">')[1:]
    assert len(drawn) == len(routes["/api/tonight"]["body"]["games"])
    return drawn


def test_the_badge_says_when_the_forecast_was_saved_and_what_it_said(drawn):
    routes, page = drawn["locked earlier"]
    assert page["errors"] == [] and page["logged"] == []
    houston, *_, same = cards(page, routes)
    # Saved at 23:20:25 UTC (6:20 PM ET) with other numbers than the newest ones above (kept on one line).
    assert ('<span class="lock">● locked before tip-off, 6:20 PM ET: <span class="pick">HOU 72% · HOU −7.5</span> (the '
            'numbers above are the latest forecast)</span>') in houston
    assert '<div class="pct">82%</div>' in houston and "Spread <b>HOU −11.9</b>" in houston   # the newest stay above
    # Saved with the numbers shown: only the time (22:30 UTC in October is 6:30 PM daylight time).
    assert '<span class="lock">● locked before tip-off, 6:30 PM ET</span>' in same
    # As served: saved at noon UTC on Feb 15, 2024 (7:00 AM ET), from the same data as the cards.
    routes, page = drawn["as served"]
    assert all('<span class="lock">● locked before tip-off, 7:00 AM ET</span>' in card for card in cards(page, routes))


def test_finished_games_are_graded_on_the_saved_forecast(drawn):
    routes, page = drawn["locked earlier"]
    houston, flipped, unsaved, upcoming, same = cards(page, routes)
    assert 'Final PHI 93–131 HOU</span><span class="res-w">✓ hit</span>' in houston
    # The newest pick, the home team, won; the saved pick was the away team: a miss.
    away = routes["/api/tonight"]["body"]["games"][1]["away"]["abbr"]
    assert (f'● locked before tip-off, 6:20 PM ET: <span class="pick">{away} 60% · {away} −1.5</span> (the numbers above are '
            'the latest forecast)') in flipped
    assert '<span class="res-l">✗ miss</span>' in flipped and "✓ hit" not in flipped
    # Nothing saved: "(not locked)" and no grade; and nothing at all before the game is played.
    assert '<span class="unlocked">(not locked)</span>' in unsaved
    assert not any(mark in unsaved for mark in ("✓ hit", "✗ miss", "● locked"))
    assert not any(mark in upcoming for mark in ("Final", "(not locked)", "● locked"))
    assert "Final" not in same and "(not locked)" not in same


def test_margin2s_fold_out_shows_and_grades_its_own_saved_forecast(drawn):
    routes, page = drawn["locked earlier"]
    games = routes["/api/tonight"]["body"]["games"]
    first, flipped, unsaved = (page["parts"][f"chal {g['game_id']}"] for g in games[:3])
    assert first["chs"] == "HOU 55% · −1.2 · locked"
    # Its lines name margin2, so they can't be taken for the card's, and the final score isn't repeated.
    assert '<span class="lock">● margin2 locked before tip-off, 6:20 PM ET</span>' in first["chb"]
    assert '<span>margin2: <span class="res-w">✓ hit</span></span>' in first["chb"] and "Final" not in first["chb"]
    # margin2 saved the away team (the main model saved the away team too, but with its own numbers).
    away = games[1]["away"]["abbr"]
    assert (f'● margin2 locked before tip-off, 6:20 PM ET: <span class="pick">{away} 55% · {away} −0.8</span> (the numbers '
            'above are the latest forecast)') in flipped["chb"]
    assert '<span>margin2: <span class="res-l">✗ miss</span></span>' in flipped["chb"] and "✓ hit" not in flipped["chb"]
    assert unsaved["chs"] == f"{games[2]['home']['abbr']} 55% · −1.2"
    assert '<span class="unlocked">margin2 saved no forecast</span>' in unsaved["chb"]
    assert not any(mark in unsaved["chb"] for mark in ("✓ hit", "✗ miss", "locked before", "(not locked)", "Final"))
    _, page = drawn["as served"]
    views = [p for key, p in page["parts"].items() if key.startswith("chal ")]
    assert views and all('<span class="lock">● margin2 locked before tip-off, 7:00 AM ET</span>' in v["chb"] for v in views)


def test_a_server_without_saved_forecasts_still_shows_which_games_were_locked(drawn):
    # Started before locked_pick existed: the badge has no time, and an unlocked final game isn't graded.
    routes, page = drawn["before locked_pick"]
    assert page["errors"] == [] and page["logged"] == []
    houston, _, unsaved, *_ = cards(page, routes)
    assert '<span class="lock">● locked before tip-off</span>' in houston and "✓ hit" in houston
    assert '<span class="unlocked">(not locked)</span>' in unsaved and "✗ miss" not in unsaved
    views = [p for key, p in page["parts"].items() if key.startswith("chal ")]
    assert views and all(not v["removed"] for v in views)


def test_a_forecast_graded_on_its_backup_says_so(drawn):
    # The regular save missed Houston and game 4: their badges name the backup saved at 12:01 PM ET, and Houston
    # is graded on it. A regular save reads as before.
    routes, page = drawn["backup saved"]
    assert page["errors"] == [] and page["logged"] == []
    houston, flipped, _, _, same = cards(page, routes)
    assert ('<span class="lock">● backup saved before tip-off, 12:01 PM ET: <span class="pick">HOU 72% · HOU '
            '−7.5</span> (the numbers above are the latest forecast)</span>') in houston
    assert 'Final PHI 93–131 HOU</span><span class="res-w">✓ hit</span>' in houston
    assert "locked before" not in houston
    assert '<span class="lock">● backup saved before tip-off, 12:01 PM ET</span>' in same
    assert "● locked before tip-off, 6:20 PM ET: " in flipped and "backup" not in flipped
    # margin2's fold-out names margin2's backup.
    view = page["parts"][f"chal {routes['/api/tonight']['body']['games'][0]['game_id']}"]
    assert view["chs"] == "HOU 55% · −1.2 · backup"
    assert '<span class="lock">● margin2 backup saved before tip-off, 12:01 PM ET</span>' in view["chb"]
    assert '<span>margin2: <span class="res-w">✓ hit</span></span>' in view["chb"]


def test_the_log_tags_a_game_graded_on_its_backup_and_shows_the_backup_line(drawn):
    _, page = drawn["backup saved"]
    rows = page["html"]["logrows"].split("<tr>")[1:]
    assert rows[0].endswith(f' <span class="tag" title="{BACKUP_NOTE}">backup</span></td></tr>')
    assert not any("backup" in row for row in rows[1:])
    # The backup saves' own head-to-head, under the main line: never part of the switch rule's numbers.
    assert f"</span></span></div><div>{BACKUP_LINE}</div>{BRIER}" in page["html"]["h2h"]
    # As served (no backups), and from a server started before backups: no tag, no line, no backup badge.
    for name in ("as served", "old server"):
        _, page = drawn[name]
        drawn_html = page["html"]["logrows"] + page["html"]["h2h"] + page["html"]["games"]
        assert page["errors"] == [] and "backup" not in drawn_html, name


# --- the cards' lines and numbers: no stray '·' where a line wraps, every number labelled ---------

B2B = ' · <span class="b2b">B2B</span>'


def test_no_line_on_a_card_can_end_in_a_stray_dot(drawn):
    # The two lines under a team's name are each kept whole: 'rating 1523 · home · B2B', then 'Elo says
    # 61% · margin2 58%'. The tip-off and arena line is a line of facts (like the numbers above the cards
    # and the head-to-head's): it wraps only between two facts, and each fact draws the '·' in front of
    # it, out of sight when the fact starts a line (style.css .facts).
    routes, page = drawn["card details"]
    assert page["errors"] == [] and page["logged"] == []
    games = routes["/api/tonight"]["body"]["games"]
    drawn_cards = cards(page, routes)
    lines = [re.findall(r'<div class="tr tf">(.*?)</div><div class="tr"><span class="elop">', card) for card in drawn_cards]
    assert lines[0] == [f"rating {games[0]['away']['elo']}{B2B}", f"rating {games[0]['home']['elo']} · home{B2B}"]
    assert lines[1] == [f"rating {games[1]['away']['elo']}", f"rating {games[1]['home']['elo']}"]   # neutral: no "home"
    assert all(len(card) == 2 for card in lines)
    assert all(re.fullmatch(rf"rating \d+( · home)?({re.escape(B2B)})?", line) for card in lines for line in card)
    first, cup = drawn_cards[:2]
    assert ('<div class="gtop"><span><span class="facts"><span><span>7:00&nbsp;PM</span><span>Toyota Center</span>'
            '</span></span></span><span></span></div>') in first
    assert ('<div class="gtop"><span><span class="facts"><span><span>9:30&nbsp;PM</span><span>neutral site</span>'
            '</span></span></span><span><span class="tag">CUP · KNOCKOUT</span></span></div>') in cup
    rules = css_rules()
    assert all("white-space:nowrap" in rules[s] for s in (".tf", ".elop", ".chp", ".tag", ".lock .pick", "details.chal .chs"))
    assert "overflow:hidden" in rules[".facts"] and "margin-left:-3ch" in rules[".facts>span"]
    assert "display:inline-block" in rules[".facts>span>span"] and "padding-left:3ch" in rules[".facts>span>span"]
    dot = rules[".facts>span>span::before"]
    assert all(part in dot for part in ('content:"·"', "position:absolute", "left:0", "width:3ch"))


def test_a_card_has_a_tag_only_when_it_tells_something(drawn):
    routes, page = drawn["card details"]
    tags = [re.findall(r'<span class="tag">([^<]*)</span>', card) for card in cards(page, routes)]
    assert tags == [[], ["CUP · KNOCKOUT"], ["TOSS-UP"], ["PLAYOFFS"], []]   # a regular-season game has none
    for name, (_, other) in drawn.items():
        assert ">REG<" not in other["html"].get("games", "") and "Model online" not in json.dumps(other), name


def test_every_number_on_a_card_says_what_it_is(drawn):
    # 'Spread HOU −11.9' and 'Proj PHI 107–119 HOU' (both teams named, away first like the final score),
    # and 'Why HOU:' before the reasons: the favourite of the forecast the reasons belong to.
    routes, page = drawn["as served"]
    games = routes["/api/tonight"]["body"]["games"]
    for g, card in zip(games, cards(page, routes)):
        fav = g["home"] if g["home_prob"] >= 0.5 else g["away"]
        assert f'<span>Spread <b>{fav["abbr"]} −{abs(g["home_margin"]):.1f}</b></span>' in card
        assert f'<span>Proj <b>{g["away"]["abbr"]} {g["proj_away"]}–{g["proj_home"]} {g["home"]["abbr"]}</b></span>' in card
        assert f'<div class="why"><span class="wl">Why {g[g["reasons_side"]]["abbr"]}:</span><span class=' in card
    routes, page = drawn["card details"]
    games = routes["/api/tonight"]["body"]["games"]
    first, _, tossup, *_ = cards(page, routes)
    # Game 2's margin rounds to 0.0, but its reasons are told from the away team's side (reasons_side).
    assert f'Why {games[2]["away"]["abbr"]}:' in tossup and f'Why {games[2]["home"]["abbr"]}:' not in tossup
    # margin2's fold-out names margin2's own favourite: the away team in game 0, where margin's card says the home team.
    view0, view1, view2 = (page["parts"][f"chal {g['game_id']}"]["chb"] for g in games[:3])
    assert f'<span class="wl">Why {games[0]["home"]["abbr"]}:</span>' in first
    assert f'<span class="wl">Why {games[0]["away"]["abbr"]}:</span>' in view0
    assert f'<span>Spread <b>{games[0]["away"]["abbr"]} −3.4</b></span>' in view0
    assert f'<span>Proj <b>{games[0]["away"]["abbr"]} 110–111 {games[0]["home"]["abbr"]}</b></span>' in view0
    # From a server started before reasons_side: told from the side of the margin's sign (below 0: away).
    assert f'<span class="wl">Why {games[1]["away"]["abbr"]}:</span>' in view1
    assert f'<span class="wl">Why {games[2]["home"]["abbr"]}:</span>' in view2


def test_the_numbers_above_the_cards_say_what_they_are(drawn):
    _, page = drawn["as served"]
    kpis = page["html"]["kpis"]
    for label in ("Locked picks (live)", "Brier score (lower is better)", "Avg spread error (points)", "Calibration gap"):
        assert f"<label>{label}</label>" in kpis
    # Nothing graded yet (the fake league's five games are still to play): what's saved, and when grading starts.
    assert '<span>5 saved</span><span>grading starts after tip-off</span>' in kpis and "too few" not in kpis
    assert '<span>predicted vs actual win rate</span><span>validation</span>' in kpis
    # 10–3 on 13 graded (Dec 13, 2026): too few to judge, under 100.
    _, page = drawn["head to head"]
    kpis = page["html"]["kpis"]
    assert '<div class="v">10–3</div>' in kpis
    assert '<span><span class="up">76.9% right</span></span><span>Elo 57.1%</span><span>19 saved</span>' in kpis
    assert '<div class="d">13 graded so far: too few to judge</div>' in kpis
    assert '<span>live 0.256</span>' in kpis and '<span>live 11.3</span>' in kpis
    # The log's note: each model's record on its own line.
    assert page["html"]["lognote"] == (
        '<span class="facts"><span><span>margin: 19 saved</span><span>13 graded</span><span>accuracy 76.9%</span>'
        '<span>Brier 0.256</span></span></span><span class="facts"><span><span>margin2: 14 saved</span>'
        '<span>10 graded</span><span>accuracy 70.0%</span><span>Brier 0.263</span></span></span>')
    _, page = drawn["head to head, decided"]   # 530 graded
    assert '<div class="v">360–170</div>' in page["html"]["kpis"] and "too few to judge" not in page["html"]["kpis"]


# --- the head-to-head in plain words: how many of the 500, what Brier means, the days left out ----

DEC_13_LINE = ("margin vs margin2 on 10 games both locked and graded: Brier 0.2436 vs 0.2630 "
               "(difference +0.0194 ± 0.0143)")   # as `nba log` printed it on Dec 13, 2026
BRIER = ("<div>Brier score: how far each win chance was from the result (1 for a win, 0 for a loss), squared and "
         "averaged; lower is better, and a coin flip scores 0.250.</div>")


def test_the_head_to_head_says_where_the_switch_stands_in_plain_words(drawn):
    _, page = drawn["head to head"]
    assert page["errors"] == [] and page["logged"] == []
    assert page["html"]["h2h"] == (
        '<div class="hh">Head to head: margin vs margin2</div>'
        '<div class="prog" title="10 of 500 shared games graded"><i style="width:2%"></i></div>'
        '<div>Shared games so far: 10 of the 500 that decide the switch; too early to call.</div>'
        f'<div><span class="facts"><span><span>{DEC_13_LINE}</span></span></span></div>{BRIER}'
        '<div>Dec 13: margin2 saved 42 minutes after margin, in another run and more than the 15 minutes allowed, so those 4 games are '
        'left out.</div>'
        '<div>Saved by one model only, so not compared: 5 by margin, 0 by margin2.</div>'
        '<div class="">Switch rule (decided on the first 500 shared graded games: a lower Brier; main_model is changed '
        'by hand): not yet: 10 of 500 shared games (margin2 behind by 0.0194 ± 0.0143)</div>')
    # As served by the fake league: margin2 saved nothing there, so none are shared yet.
    _, page = drawn["as served"]
    h2h = page["html"]["h2h"]
    assert '<i style="width:0%"></i>' in h2h and "Shared games so far: 0 of the 500 that decide the switch" in h2h
    assert "<div>Saved by one model only, so not compared: 5 by margin, 0 by margin2.</div>" in h2h
    assert "left out" not in h2h


def test_each_day_left_out_of_the_head_to_head_says_why(drawn):
    _, page = drawn["head to head, many days"]
    h2h = page["html"]["h2h"]
    rest = "in another run and more than the 15 minutes allowed, so"
    for line in (f"Dec 13: margin2 saved 42 minutes after margin, {rest} those 4 games are left out.",
                 f"Dec 12: margin saved 15 min 20 s after margin2, {rest} that game is left out.",
                 f"Dec 10: margin2 saved 42 minutes to 3 h 5 min after margin, {rest} those 3 games are left out.",
                 f"Dec 9: margin2 saved 16 minutes after margin, {rest} those 2 games are left out.",
                 f"Dec 8: margin2 saved 1 h after margin, {rest} that game is left out."):
        assert f"<div>{line}</div>" in h2h
    assert h2h.count(rest) == 5   # five days one by one, newest first; the two before them added up
    assert h2h.index("Dec 13:") < h2h.index("Dec 12:") < h2h.index("Dec 8:")
    assert ("<div>Before that: 5 more games on 2 days, left out because the two models saved them in different runs, "
            "more than 15 minutes apart.</div>") in h2h
    assert "locked in different runs" not in h2h
    # A dashboard started before this update sends only the count: shown as `nba log` words it.
    _, page = drawn["head to head, older server"]
    h2h = page["html"]["h2h"]
    assert page["errors"] == [] and "Dec 13:" not in h2h
    assert f'<div><span class="facts"><span><span>{DEC_13_LINE}</span><span>4 locked in different runs (left out)</span>' in h2h
    assert "Shared games so far: 10 of the 500" in h2h and "Switch rule (decided on the first 500" in h2h


def test_a_day_left_out_both_ways_round_is_listed_whole(drawn):
    # The newest five days are listed, Dec 8 with both its entries, and 'Before that' adds up only the days
    # before them: Dec 8 isn't counted again there.
    _, page = drawn["head to head, a day both ways"]
    h2h = page["html"]["h2h"]
    rest = "in another run and more than the 15 minutes allowed, so"
    assert page["errors"] == [] and h2h.count(rest) == 6
    assert (f"<div>Dec 8: margin saved 20 minutes after margin2, {rest} those 2 games are left out.</div>"
            f"<div>Dec 8: margin2 saved 1 h after margin, {rest} that game is left out.</div>") in h2h
    assert ("<div>Before that: 5 more games on 2 days, left out because the two models saved them in different runs, "
            "more than 15 minutes apart.</div>") in h2h


def test_once_decided_or_after_the_switch_the_head_to_head_says_so(drawn):
    _, page = drawn["head to head, decided"]
    h2h = page["html"]["h2h"]
    assert '<div class="prog" title="500 of 500 shared games graded"><i style="width:100%"></i></div>' in h2h
    assert "<div>Shared games so far: 530. The switch was decided on the first 500: see the switch rule below.</div>" in h2h
    assert ('<div class="ok">Switch rule (decided on the first 500 shared graded games: a lower Brier; main_model is '
            'changed by hand): rule met on the first 500 shared games (through 2027-02-11)') in h2h
    # After the switch (margin2 the main model) the rule no longer applies: no bar toward it.
    _, page = drawn["head to head, after the switch"]
    h2h = page["html"]["h2h"]
    assert page["errors"] == [] and 'class="prog"' not in h2h and "Shared games so far" not in h2h
    assert h2h.startswith('<div class="hh">Head to head: margin2 vs margin</div>') and BRIER in h2h
    assert h2h.endswith('<div class="">Switch rule: does not apply: it is for margin2 replacing margin, and main_model '
                        'is margin2</div>')


# --- the NBA Cup panel at each stage --------------------------------------------------------------

def bracket(page) -> tuple[str, dict[str, list]]:
    """The Cup bracket as drawn: what comes before its columns (the champion), and each column by its
    header, as its boxes: each box a (class, label, number) row per team, class 'w' for the winner or
    the likelier team, 'tbd' for a team not known yet."""
    head, *columns = page["html"]["cup-bracket"].split('<div class="bcol">')
    row = r'<div(?: class="(w|tbd)")?><span>([^<]*)</span><span>([^<]*)</span></div>'
    rows = row.replace("(w|tbd)", "(?:w|tbd)").replace("([^<]*)", "[^<]*")   # the same rows, nothing captured
    boxes = lambda html: [re.findall(row, box) for box in re.findall(rf'<div class="match"[^>]*>((?:{rows}){{2}})</div>', html)]
    return head, {re.match(r"\s*<h4>(.*?)</h4>", c).group(1): boxes(c) for c in columns}


def results(page) -> list[tuple[str, str]]:
    """Each row of the Cup table: the team and its last cell (the Result once the knockouts began)."""
    rows = page["html"]["cup-odds"].split("<tr>")[1:]
    return [(re.search(r'<td class="t">(\w+)</td>', r).group(1), re.findall(r"<td>(.*?)</td>", r, re.S)[-1]) for r in rows]


def score(winner, w, loser, l):
    return [("w", winner, str(w)), ("", loser, str(l))]


def teams(*labels):
    """A box of a game still to play: '?ATL or PHI' is a team not known yet."""
    return [("tbd", t[1:], "") if t.startswith("?") else ("", t, "") for t in labels]


ODDS_HEAD = "<th>Odds before the knockouts</th><th>Win QF</th><th>Win SF</th><th>Champion</th><th>Result</th>"
QUARTERFINALS = [score("BOS", 117, "DET", 103), score("ATL", 107, "PHI", 98), score("SAS", 129, "DAL", 122),
                 score("MEM", 102, "POR", 88)]


def test_after_the_final_the_cup_panel_leads_with_the_champion(drawn):
    _, page = drawn["cup over"]
    assert page["errors"] == [] and page["logged"] == []
    head, columns = bracket(page)
    assert head.startswith('<div class="champ wide"><div class="s">NBA CUP CHAMPION</div><div class="n">Boston Celtics</div>')
    assert ('<div class="s">beat the San Antonio Spurs 94–84 in the final · Dec 11 · Hinkle Fieldhouse, Indianapolis</div>'
            in head)
    # The real bracket, every game with its score: no chances, and no "most likely" champion.
    assert columns == {"QF · DEC 4–5": QUARTERFINALS,
                       "SF · DEC 8": [score("BOS", 111, "ATL", 97), score("SAS", 109, "MEM", 91)],
                       "FINAL · DEC 11": [score("BOS", 94, "SAS", 84)]}
    html = page["html"]["cup-bracket"]
    assert "%" not in html and "MOST LIKELY" not in html and "LIKELIEST" not in html
    assert '<div class="match" title="Dec 11 · Hinkle Fieldhouse, Indianapolis">' in html
    assert page["text"]["cup-final"] == " · final at Hinkle Fieldhouse, Dec 11"
    # The odds are the ones from before the knockouts, next to how far each team got.
    assert page["html"]["cup-head"] == ODDS_HEAD
    assert results(page) == [("SAS", "Lost final"), ("POR", "Lost QF"), ("DET", "Lost QF"),
                             ("BOS", '<span class="res-w">Champion</span>'), ("ATL", "Lost SF"), ("PHI", "Lost QF"),
                             ("MEM", "Lost SF"), ("DAL", "Lost QF")]
    assert "<td>49%</td>\n    <td>28%</td>" in page["html"]["cup-odds"].split('<td class="t">BOS</td>')[1]
    assert page["text"]["cup-note"].endswith(
        " simulated Cups from when the knockouts began (Dec 4). Result is how far each team got.")


def test_while_the_knockouts_are_under_way_a_played_game_shows_its_score(drawn):
    # Dec 4, after its two quarterfinals: those show their score, the two still to play their chances.
    # Nothing later shows a chance: the simulator plays every knockout game itself, so its semifinal
    # and Cup odds still give PHI and DAL a chance.
    _, page = drawn["cup under way"]
    assert page["errors"] == [] and page["logged"] == []
    head, columns = bracket(page)
    assert head.strip() == ""
    assert columns == {
        "QF · DEC 4–5": [[("w", "DET", "51%"), ("", "BOS", "49%")], score("ATL", 107, "PHI", 98),
                         score("SAS", 129, "DAL", 122), [("w", "POR", "63%"), ("", "MEM", "37%")]],
        "SF": [teams("?DET or BOS", "ATL"), teams("SAS", "?POR or MEM")],
        "FINAL": [teams("?East winner", "?West winner")]}
    assert "MOST LIKELY" not in page["html"]["cup-bracket"] and page["text"]["cup-final"] == ""
    assert page["html"]["cup-head"] == ODDS_HEAD
    assert results(page) == [("SAS", "Won QF"), ("POR", ""), ("DET", ""), ("BOS", ""), ("ATL", "Won QF"),
                             ("PHI", "Lost QF"), ("MEM", ""), ("DAL", "Lost QF")]


def test_a_round_on_the_schedule_shows_its_teams_and_days(drawn):
    # The semifinals on the schedule (away team first), the final not yet: who can still be in it.
    _, page = drawn["cup semifinals next"]
    assert page["errors"] == []
    _, columns = bracket(page)
    assert columns == {"QF · DEC 4–5": QUARTERFINALS, "SF · DEC 8": [teams("BOS", "ATL"), teams("SAS", "MEM")],
                       "FINAL": [teams("?BOS or ATL", "?SAS or MEM")]}
    assert '<div class="match" title="Dec 8 · State Farm Arena, Atlanta">' in page["html"]["cup-bracket"]
    assert [r for _, r in results(page)].count("Won QF") == 4 and [r for _, r in results(page)].count("Lost QF") == 4
    # The final on the schedule: its teams, and its day and arena from the schedule.
    _, page = drawn["cup final next"]
    assert page["errors"] == []
    head, columns = bracket(page)
    assert columns["SF · DEC 8"] == [score("BOS", 111, "ATL", 97), score("SAS", 109, "MEM", 91)]
    assert columns["FINAL · DEC 11"] == [teams("SAS", "BOS")] and "CHAMPION" not in head
    assert page["text"]["cup-final"] == " · final at Hinkle Fieldhouse, Dec 11"
    assert dict(results(page)) == {"SAS": "Won SF", "POR": "Lost QF", "DET": "Lost QF", "BOS": "Won SF",
                                   "ATL": "Lost SF", "PHI": "Lost QF", "MEM": "Lost SF", "DAL": "Lost QF"}


def test_before_the_knockouts_the_semifinals_are_the_likeliest_matchup(drawn):
    # Each semifinal pairs the likelier winner of two quarterfinals. In the East, BOS has the second-best
    # chance to reach the final, but it plays DET, the best, in a quarterfinal: the East semifinal is DET-ATL.
    _, page = drawn["cup before"]
    assert page["errors"] == [] and page["logged"] == []
    head, columns = bracket(page)
    assert head.strip() == "" and list(columns) == ["QF · DEC 4–5", "SF · LIKELIEST MATCHUP", "CHAMPION"]
    assert columns["QF · DEC 4–5"] == [[("w", "DET", "51%"), ("", "BOS", "49%")], [("w", "ATL", "55%"), ("", "PHI", "45%")],
                                       [("w", "SAS", "75%"), ("", "DAL", "25%")], [("w", "POR", "63%"), ("", "MEM", "37%")]]
    assert columns["SF · LIKELIEST MATCHUP"] == [[("w", "DET", "33%"), ("", "ATL", "22%")],
                                                 [("w", "SAS", "45%"), ("", "POR", "30%")]]
    html = page["html"]["cup-bracket"]
    assert '<div class="champ"><div class="s">MOST LIKELY</div>' in html
    assert '<div class="n">San Antonio Spurs</div><div class="s">27% to win the Cup</div>' in html
    # Today's odds, with no Result column, and no final on the schedule yet.
    assert page["html"]["cup-head"] == "<th>Cup win odds</th><th>Win QF</th><th>Win SF</th><th>Champion</th>"
    assert [team for team, _ in results(page)] == ["SAS", "POR", "DET", "BOS", "ATL", "PHI", "MEM", "DAL"]
    assert page["text"]["cup-note"].endswith(" simulated Cups from the results so far.")
    assert page["text"]["cup-final"] == ""


def test_the_cup_panel_during_the_group_stage_and_without_a_cup(drawn):
    _, page = drawn["cup groups"]
    assert page["errors"] == [] and page["logged"] == []
    assert page["html"]["cup-bracket"] == ('<div class="empty wide">Group stage under way: 17 of 18 group games played. '
                                           'The bracket is drawn once every group game is final.</div>')
    assert page["html"]["cup-odds"].count("<tr>") > 0 and "Result" not in page["html"]["cup-head"]
    _, page = drawn["cup groups not started"]
    assert page["errors"] == []
    assert page["html"]["cup-bracket"] == ('<div class="empty wide">No group game played yet (60 to play). '
                                           'The bracket is drawn once every group game is final.</div>')
    _, page = drawn["as served"]   # the fake league has no Cup
    assert page["html"]["cup-bracket"] == '<div class="empty wide">No NBA Cup this season.</div>'


def test_a_server_without_the_cup_results_says_to_restart_it(drawn):
    # It sends no knockout games: the page draws the bracket from the odds, and says how to get the results.
    _, page = drawn["cup old server"]
    assert page["errors"] == [] and page["logged"] == []
    _, columns = bracket(page)
    assert list(columns) == ["QF", "SF · LIKELIEST MATCHUP", "CHAMPION"]
    assert page["html"]["cup-bracket"].endswith(
        '<div class="note wide">this dashboard server predates the Cup results: restart nba dashboard</div>')
    # During the group stage it doesn't say how many group games are played.
    _, page = drawn["cup old server, groups"]
    assert page["errors"] == []
    assert page["html"]["cup-bracket"] == (
        '<div class="empty wide">The bracket is drawn once every group game is final.</div>'
        '<div class="note wide">this dashboard server predates the Cup results: restart nba dashboard</div>')


# --- How it works, the menu, the colours and the keyboard -------------------------------------------

HOW = ("<li><b>Elo</b>, the benchmark: a team rating that rises and falls with results.</li>"
       "<li><b>margin</b>, the main model: predicts each game&#39;s winning margin from team strength, Elo, recent "
       "form, rest and the injury report. Its forecasts are the big numbers on each card.</li>"
       "<li><b>margin2</b>, the challenger: rates each team from its players and tonight&#39;s expected lineup.</li>"
       "<li><b>Locked:</b> each forecast is saved before tip-off and never edited, so the live record is honest.</li>"
       "<li><b>The switch:</b> margin2 replaces margin, by hand, if it has the lower Brier score on the first 500 "
       "shared graded games (locked by both models in the same run); if not, it stays the challenger until the "
       "end-of-season review. A rule agreed on Nov 29, 2026.</li>")


def test_how_it_works_says_what_each_model_is_and_how_the_switch_is_decided(drawn):
    # Five short lines under the numbers above the cards, open on a computer: the three models, each with its
    # role from /api/status, what a locked forecast is, and the switch rule (README's words).
    _, page = drawn["as served"]
    assert page["errors"] == [] and page["html"]["how-lines"] == HOW and page["elements"]["how"]["open"] is True
    # The rule in RESULTS' and README's words: the first 500 shared graded games, both models locked in the same
    # run, a lower Brier, switched by hand; otherwise margin2 stays the challenger (as the verdict says it).
    assert f"on the first {forecast.SWITCH_MIN_SHARED_GAMES} shared graded games" in HOW and "in the same run" in HOW
    # A server started before margin2 names no roles, and a status that can't be drawn none either: the same lines.
    for name in ("old server", "broken status"):
        _, page = drawn[name]
        assert page["html"]["how-lines"] == HOW, name
    # After the switch the roles swap, the big numbers are margin2's, and the rule no longer applies.
    _, page = drawn["after the switch"]
    lines = page["html"]["how-lines"]
    assert page["errors"] == [] and lines.startswith("<li><b>Elo</b>, the benchmark: ")
    assert ("<li><b>margin</b>, the challenger: predicts each game&#39;s winning margin from team strength, Elo, recent "
            "form, rest and the injury report.</li>") in lines
    assert ("<li><b>margin2</b>, the main model: rates each team from its players and tonight&#39;s expected lineup. "
            "Its forecasts are the big numbers on each card.</li>") in lines
    assert lines.endswith("<li><b>The switch:</b> the rule was for margin2 replacing margin; margin2 is the main model "
                          "now, so it no longer applies.</li>")


def style_css() -> str:
    """style.css without its comments."""
    return re.sub(r"/\*.*?\*/", "", (server.STATIC / "style.css").read_text(), flags=re.S)


def media_rules(query: str) -> dict[str, str]:
    """Like css_rules, for the rules inside style.css's `@media {query}` blocks only."""
    rules = {}
    for block in re.findall(r"@media\s*" + re.escape(query) + r"\s*\{((?:[^{}]*\{[^{}]*\})*\s*)\}", style_css()):
        for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", block):
            for selector in selectors.split(","):
                rules[selector.strip()] = rules.get(selector.strip(), "") + body.replace(" ", "") + ";"
    return rules


MENU_LINKS = [("tonight", "Tonight", "Tonight"), ("playoffs", "Playoff odds", "Playoffs"), ("cup", "NBA Cup", "Cup"),
              ("model", "Model health", "Health"), ("log", "Prediction log", "Log")]


def test_the_menu_follows_the_page_and_fits_a_phone():
    # The links in the order of the sections they jump to, so the mark moves down the menu as the page scrolls,
    # each with a short label for a phone.
    html = (server.STATIC / "index.html").read_text()
    links = re.findall(r'<a href="#(\w+)"[^>]*><span class="dot"></span><span class="full">([^<]+)</span>'
                       r'<span class="short">([^<]+)</span></a>', html)
    assert links == MENU_LINKS and [id for id, *_ in links] == re.findall(r'<section id="(\w+)">', html)
    assert '<nav aria-label="Sections">' in html
    # On a phone every link stays in view: the bar wraps rather than scroll links out of sight, and a section
    # jumped to stops below the bar however many rows it has (--bar, measured by app.js).
    phone = media_rules("(max-width:980px)")
    assert "flex-wrap:wrap" in phone["aside"] and "overflow" not in phone["aside"]
    assert "flex-wrap:wrap" in phone["nav"] and "overflow" not in phone["nav"] and "nav::-webkit-scrollbar" not in phone
    assert "scroll-margin-top:calc(var(--bar,56px)+12px)" in phone["section"]
    small = media_rules("(max-width:600px)")
    assert "display:none" in small["nav .full"] and "display:inline" in small["nav .short"]
    assert "display:none" in css_rules()["nav .short"]   # the full labels everywhere else


def contrast(a: str, b: str) -> float:
    """The WCAG contrast ratio of two colours written #rrggbb."""
    def luminance(colour):
        r, g, b = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
                   for c in (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_faint_text_is_readable_and_still_a_step_below_muted():
    # Faint text (notes, table headings, the sidebar, the charts' labels) has to survive a compressed screen
    # recording: at least 4.5:1 (WCAG AA) on the page, the panels and the bracket's boxes, and still a step
    # below muted text.
    colour = dict(re.findall(r"--([\w-]+):\s*(#[0-9a-f]{6})", re.search(r":root\{([^}]*)\}", style_css()).group(1)))
    assert all(contrast(colour["faint"], colour[background]) >= 4.5 for background in ("bg", "panel", "panel2"))
    assert contrast(colour["muted"], colour["faint"]) >= 1.2
    # The charts' faint lines, "perfect" and "always home", follow the colour, like their legend swatches.
    app, html = (server.STATIC / "app.js").read_text(), (server.STATIC / "index.html").read_text()
    assert "#55657d" not in app and "style: 'stroke:var(--faint)'" in app and "line('home', 'var(--faint)'" in app
    assert html.count('<i style="background:var(--faint)"></i>') == 2


def test_keyboard_focus_shows_and_motion_can_be_turned_down():
    rules = css_rules()
    assert all("outline:2pxsolidvar(--cyan)" in rules[f"{tag}:focus-visible"] for tag in ("a", "button", "summary"))
    calm = media_rules("(prefers-reduced-motion:reduce)")
    assert "scroll-behavior:auto" in calm["html"] and "transition:none!important" in calm["*"]
    html = (server.STATIC / "index.html").read_text()
    assert '<button id="day-prev" title="Previous game day" aria-label="Previous game day">←</button>' in html
    assert '<button id="day-next" title="Next game day" aria-label="Next game day">→</button>' in html


MENU = r"""
const fs = require('fs'), vm = require('vm');
const [appPath, casesPath] = process.argv.slice(2);
const app = new vm.Script(fs.readFileSync(appPath, 'utf8'), {filename: 'app.js'});
const results = {};
for (const [name, c] of Object.entries(JSON.parse(fs.readFileSync(casesPath, 'utf8')))) {
  // A window c.width by c.height, over a page c.page_height tall with its sections at c.sections ([id, top,
  // height]), and the menu a column at the left, or a bar across the top c.bar high: all in pixels.
  const errors = [], listeners = {}, frames = [], props = {}, elements = {};
  let y = 0, clock = 1e6;
  const links = c.sections.map(([id]) => {
    const classes = new Set(), attrs = {}, handlers = [];
    return {id, classes, attrs, handlers, getAttribute: name => (name === 'href' ? '#' + id : attrs[name] ?? null),
            setAttribute: (name, value) => { attrs[name] = String(value); }, removeAttribute: name => { delete attrs[name]; },
            addEventListener: (type, f) => handlers.push(f), classList: {toggle: (cls, on) => (on ? classes.add(cls) : classes.delete(cls))}};
  });
  const sections = c.sections.map(([id, top, height]) => ({id, getBoundingClientRect: () => ({top: top - y, bottom: top + height - y})}));
  const aside = {getBoundingClientRect: () => (c.bar ? {width: c.width, height: c.bar} : {width: 220, height: c.height})};
  class FakeDate extends Date { static now() { return clock; } }
  const window = {
    console: {error: (...a) => errors.push(a.join(' '))}, Date: FakeDate,
    document: {
      getElementById: id => elements[id] ??= {id, innerHTML: '', textContent: ''},
      querySelectorAll: s => (s === 'nav a[href^="#"]' ? links : s === 'main section[id]' ? sections : []),
      querySelector: s => (s === 'aside' ? aside : null),
      documentElement: {scrollHeight: c.page_height, style: {setProperty: (name, value) => { props[name] = value; }}},
    },
    // The sections' scroll margin as style.css sets it: 20px beside the column, 12px below the bar.
    getComputedStyle: () => ({scrollMarginTop: c.bar ? parseFloat(props['--bar']) + 12 + 'px' : '20px'}),
    innerWidth: c.width, innerHeight: c.height,
    addEventListener: (type, f) => (listeners[type] ??= []).push(f),
    requestAnimationFrame: f => frames.push(f),
    fetch: () => new Promise(() => {}), setInterval: () => 0,
  };
  Object.defineProperty(window, 'scrollY', {get: () => y});
  const fire = type => (listeners[type] ?? []).forEach(f => f({type}));
  const marked = () => links.filter(a => a.classes.has('on')).map(a => a.id + (a.attrs['aria-current'] === 'true' ? '' : ' (no aria-current)'));
  const shown = [];
  try {
    app.runInContext(vm.createContext(window));
    for (const [what, ...args] of c.steps) {
      // ['scroll', y]: the page scrolls to y; ['wheel', y]: someone scrolls it there by hand; ['click', id, y]:
      // that link clicked in the menu, and the jump to y; ['wait']: the page still for a second
      clock += 16;
      if (what === 'wait') clock += 1000;
      if (what === 'wheel') fire('wheel');
      if (what === 'click') links.find(a => a.id === args[0]).handlers.forEach(f => f({type: 'click'}));
      if (what !== 'wait') { y = args[args.length - 1]; fire('scroll'); }
      while (frames.length) frames.shift()();
      shown.push(marked());
    }
  } catch (e) { errors.push(String(e && e.stack || e)); }
  results[name] = {shown, errors, bar: props['--bar'] ?? null, how: elements.how?.open ?? null};
}
process.stdout.write(JSON.stringify(results));
"""

# Where the sections were on a 1024 x 768 window (the page tests' cards, two full playoff tables): [id, top, height].
DESKTOP = [["tonight", 594, 1133], ["playoffs", 1761, 1323], ["cup", 3119, 520], ["model", 3673, 608], ["log", 4314, 1172]]
# The same page before its answers have come in: every section short.
LOADING = [["tonight", 180, 60], ["playoffs", 274, 90], ["cup", 398, 60], ["model", 492, 80], ["log", 606, 70]]
PHONE = [["tonight", 700, 2600], ["playoffs", 3340, 1400], ["cup", 4774, 900], ["model", 5708, 1100], ["log", 6842, 1500]]
MENU_CASES = {
    # The top of the page marks Tonight, however tall the window and however short tonight's slate: the old
    # marking (a band 40-45% down the window) marked Playoff odds here.
    "top of a tall window": {"width": 1440, "height": 1300, "page_height": 4567, "steps": [["scroll", 0]],
                             "sections": [["tonight", 448, 64], ["playoffs", 546, 1323], ["cup", 1903, 520],
                                          ["model", 2457, 608], ["log", 3099, 1172]]},
    "still loading": {"width": 1440, "height": 900, "page_height": 736, "sections": LOADING, "steps": [["scroll", 0]]},
    # Scrolled by hand: the section reaching furthest up the window, and Tonight again back at the top.
    "scrolled by hand": {"width": 1024, "height": 768, "page_height": 5546, "sections": DESKTOP, "steps": [
        ["wheel", 1741], ["wheel", 3099], ["wheel", 3653], ["wheel", 4294], ["wheel", 0],
        ["wheel", 1627], ["wheel", 1667], ["wheel", 4778]]},
    # A window taller than the last sections: once scrolled to the end, the last one, unless picked in the menu.
    "the end of a tall window": {"width": 1280, "height": 2600, "page_height": 5546, "sections": DESKTOP, "steps": [
        ["wheel", 2946], ["click", "model", 2946], ["wait"], ["scroll", 2900], ["click", "cup", 1000],
        ["scroll", 2000], ["scroll", 2946], ["wheel", 2946]]},
    "a phone": {"width": 375, "height": 812, "bar": 92, "page_height": 8390, "sections": PHONE, "steps": [
        ["wheel", 0], ["click", "cup", 4670], ["wheel", 4670], ["wheel", 4560]]},
}


def test_the_menu_marks_the_section_at_the_top_of_the_screen(tmp_path):
    (tmp_path / "menu.js").write_text(MENU)
    (tmp_path / "cases.json").write_text(json.dumps(MENU_CASES))
    run = subprocess.run([NODE, str(tmp_path / "menu.js"), str(APP), str(tmp_path / "cases.json")],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    pages = json.loads(run.stdout)
    assert all(page["errors"] == [] for page in pages.values()), {n: p["errors"] for n, p in pages.items()}
    marks = {name: [" ".join(step) for step in page["shown"]] for name, page in pages.items()}
    assert marks["top of a tall window"] == ["tonight"] and marks["still loading"] == ["tonight"]
    # Each section jumped to; then the last 100 pixels of Tonight at the top (still Tonight), the last 60 (not:
    # the line is 48 pixels under where a jump stops), and the end of the page.
    assert marks["scrolled by hand"] == ["playoffs", "cup", "model", "log", "tonight", "tonight", "playoffs", "log"]
    # Model health picked: marked at the end of the page, where it stops 705 pixels down, until the page moves
    # again (here after a second's stillness, by the scroll bar). Mid-jump to the Cup, the Cup stays marked.
    assert marks["the end of a tall window"] == ["log", "model", "model", "playoffs", "cup", "cup", "cup", "log"]
    # On a phone the jump stops 12 pixels below the bar (92 pixels high, two rows), and How it works starts closed.
    assert marks["a phone"] == ["tonight", "cup", "cup", "playoffs"]
    assert pages["a phone"]["bar"] == "92px" and pages["a phone"]["how"] is None
    assert pages["scrolled by hand"]["bar"] == "0px" and pages["scrolled by hand"]["how"] is True
