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
from test_dashboard import fake_league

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
    IntersectionObserver: class { observe() {} },
    setInterval: () => 0,
    fetch: async url => {
      out.requested.push(url);
      const r = routes[url] ?? {status: 404, body: {detail: 'Not Found'}};
      return {ok: r.status === 200, status: r.status, json: async () => r.body};
    },
  };
  return {out, window};
}

const shown = e => ({innerHTML: e.innerHTML, textContent: e.textContent, children: e.children.length});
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
                                          "reasons": [{"label": "players", "points": 1.2}],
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


AUTO_SAVED = {"state": "on", "level": "ok", "text": "saved 5:31 PM · 5/5", "line": "Jan 8: 5 of 5 games saved at 5:31 PM CST"}
AUTO_FAILED = {"state": "on", "level": "bad", "text": "not saved: run nba update",
               "line": "Jan 8: 5 game(s) not saved, and no more automatic tries today: run nba update before 6:30 PM CST"}
BROKEN = ["status", "log", "health"]
SCENARIOS = {"as served": copy.deepcopy, "challenger failed": challenger_failed, "old server": old_server,
             "after the switch": after_the_switch, "provisional after the switch": provisional_after_the_switch,
             "provisional": provisional, "log 500": log_500, "playoff order": playoff_order,
             "auto saved": automatic_update(**AUTO_SAVED), "auto failed": automatic_update(**AUTO_FAILED),
             "auto unknown": automatic_update(state="unknown"),
             "locked earlier": locked_earlier, "before locked_pick": before_locked_pick,
             **{f"broken {s}": broken(s) for s in BROKEN}}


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
def drawn(answers, tmp_path_factory):
    """name -> (the answers, the page drawn from them), for every scenario."""
    routes = {name: build(answers) for name, build in SCENARIOS.items()}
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


def test_both_chances_stay_on_one_line(drawn):
    # "Elo says 61% · margin2 58%" never wraps inside: Elo's chance and the challenger's are each kept
    # whole (white-space: nowrap), and nothing can break between them.
    _, page = drawn["as served"]
    together = re.findall(r'<span class="elop">Elo says \d+%</span><span class="chp" data-game="[^"]+" '
                          r'data-side="(?:home|away)"> · margin2 …</span>', page["html"]["games"])
    assert len(together) == 2 * page["html"]["games"].count('<div class="game">') > 0
    css = re.sub(r"/\*.*?\*/", "", (server.STATIC / "style.css").read_text(), flags=re.S)
    rules = {}   # selector -> every declaration made for it
    for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        for selector in selectors.split(","):
            rules[selector.strip()] = rules.get(selector.strip(), "") + body.replace(" ", "") + ";"
    assert all("white-space:nowrap" in rules[selector] for selector in (".elop", ".chp"))


def test_a_page_newer_than_its_server_still_draws_everything(drawn):
    old, page = drawn["old server"]
    assert page["errors"] == [] and page["logged"] == []
    every_section_drawn(page, old)
    assert "restart `nba dashboard`" in page["html"]["scores-challenger"]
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


def test_the_sidebar_shows_the_automatic_update(drawn):
    # Off here (no job installed): a dim row and no chip.
    _, page = drawn["as served"]
    assert '<div><span>auto update</span><span class="dim" title="off">off</span></div>' in page["html"]["sys"]
    assert "auto update" not in page["html"]["chips"]
    _, page = drawn["auto saved"]
    assert page["errors"] == []
    assert (f'<span class="ok" title="{AUTO_SAVED["line"]}">saved 5:31 PM · 5/5</span>') in page["html"]["sys"]
    assert "auto update" not in page["html"]["chips"]
    _, page = drawn["auto unknown"]
    assert '<div><span>auto update</span><span class="" title="">unknown</span></div>' in page["html"]["sys"]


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
    assert ('<span class="lock">● locked before tip-off, 6:20 PM: <span class="pick">HOU 72% · HOU −7.5</span> · the numbers '
            'above are the latest forecast</span>') in houston
    assert '<div class="pct">82%</div>' in houston and "Spread <b>HOU −11.9</b>" in houston   # the newest stay above
    # Saved with the numbers shown: only the time (22:30 UTC in October is 6:30 PM daylight time).
    assert '<span class="lock">● locked before tip-off, 6:30 PM</span>' in same
    # As served: saved at noon UTC on Feb 15, 2024 (7:00 AM ET), from the same data as the cards.
    routes, page = drawn["as served"]
    assert all('<span class="lock">● locked before tip-off, 7:00 AM</span>' in card for card in cards(page, routes))


def test_finished_games_are_graded_on_the_saved_forecast(drawn):
    routes, page = drawn["locked earlier"]
    houston, flipped, unsaved, upcoming, same = cards(page, routes)
    assert 'Final PHI 93–131 HOU</span><span class="res-w">✓ hit</span>' in houston
    # The newest pick, the home team, won; the saved pick was the away team: a miss.
    away = routes["/api/tonight"]["body"]["games"][1]["away"]["abbr"]
    assert (f'● locked before tip-off, 6:20 PM: <span class="pick">{away} 60% · {away} −1.5</span> · the numbers above are '
            'the latest forecast') in flipped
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
    assert '<span class="lock">● margin2 locked before tip-off, 6:20 PM</span>' in first["chb"]
    assert '<span>margin2: <span class="res-w">✓ hit</span></span>' in first["chb"] and "Final" not in first["chb"]
    # margin2 saved the away team (the main model saved the away team too, but with its own numbers).
    away = games[1]["away"]["abbr"]
    assert (f'● margin2 locked before tip-off, 6:20 PM: <span class="pick">{away} 55% · {away} −0.8</span> · the numbers '
            'above are the latest forecast') in flipped["chb"]
    assert '<span>margin2: <span class="res-l">✗ miss</span></span>' in flipped["chb"] and "✓ hit" not in flipped["chb"]
    assert unsaved["chs"] == f"{games[2]['home']['abbr']} 55% · −1.2"
    assert '<span class="unlocked">margin2 saved no forecast</span>' in unsaved["chb"]
    assert not any(mark in unsaved["chb"] for mark in ("✓ hit", "✗ miss", "locked before", "(not locked)", "Final"))
    _, page = drawn["as served"]
    views = [p for key, p in page["parts"].items() if key.startswith("chal ")]
    assert views and all('<span class="lock">● margin2 locked before tip-off, 7:00 AM</span>' in v["chb"] for v in views)


def test_a_server_without_saved_forecasts_still_shows_which_games_were_locked(drawn):
    # Started before locked_pick existed: the badge has no time, and an unlocked final game isn't graded.
    routes, page = drawn["before locked_pick"]
    assert page["errors"] == [] and page["logged"] == []
    houston, _, unsaved, *_ = cards(page, routes)
    assert '<span class="lock">● locked before tip-off</span>' in houston and "✓ hit" in houston
    assert '<span class="unlocked">(not locked)</span>' in unsaved and "✗ miss" not in unsaved
    views = [p for key, p in page["parts"].items() if key.startswith("chal ")]
    assert views and all(not v["removed"] for v in views)
