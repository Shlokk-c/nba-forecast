// Fetches the numbers from the local server (server.py) and draws the page.
// No framework and no build step: each section has one small render function.

const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const pct = (x, d = 0) => x == null ? '—' : (x * 100).toFixed(d) + '%';
const num = (x, d = 3) => x == null ? '—' : Number(x).toFixed(d);
const minus = x => '−' + Math.abs(x).toFixed(1);
const signed = x => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(1);
const fmtDate = (iso, opts) => new Date(iso + 'T12:00:00').toLocaleDateString('en-US', opts);
const getJSON = url => fetch(url).then(r => { if (!r.ok) throw new Error(url + ' ' + r.status); return r.json(); });
// A line of facts, 'validation · Elo 0.222 · live 0.256', each one already HTML (empty ones are left out). It
// wraps between two facts, and no line starts or ends with a '·': each fact draws the '·' in front of it, and the
// first fact of every line has it past the left edge, out of sight (style.css).
const facts = items => `<span class="facts"><span>${items.filter(Boolean).map(x => `<span>${x}</span>`).join('')}</span></span>`;

function peekBadge(verdict) {
  if (verdict == null || verdict === 'not run yet') return '<span class="warn">run backtest</span>';
  const ok = String(verdict).startsWith('pass');
  return `<span class="${ok ? 'ok' : 'bad'}" title="${esc(verdict)}">${ok ? 'pass' : 'FAIL'}</span>`;
}

// A model's state from /api/status: ready, computing, off, or "failed: reason" (shown as "failed").
const stateWord = state => (String(state ?? 'unknown').startsWith('failed') ? 'failed' : String(state ?? 'unknown'));
// What the page assumes when the server sends no challenger block (one started before margin2 existed).
const NO_CHALLENGER = {model: 'margin2', state: 'unknown', no_peeking: 'not run yet',
                       note: 'this dashboard server predates margin2: restart nba dashboard'};
let lastStatus = null;  // the latest /api/status, so the challenger's state can be updated when it answers

function challengerBadge(ch) {
  // ready, computing, off, or "failed: reason" (the reason shows on hover)
  const word = stateWord(ch.state);
  const cls = word === 'ready' ? 'ok' : word === 'failed' ? 'bad' : 'warn';
  return `<span class="${cls}" title="${esc(ch.note ?? ch.state)}">${esc(word)}</span>`;
}

// The automatic update's colour: ok (green), warn (amber), bad (red), dim (off), plain (no colour).
const AUTO_CLASSES = ['ok', 'warn', 'bad', 'dim'];

function autoRow(auto) {
  // No row when the server predates the automatic update (it sends no autorun block). The value is a line of facts,
  // 'saved 2:55 PM ET · 6/6 · margin2 4/6': when it doesn't fit beside the label it goes under it (style.css .sys
  // .auto), and it wraps only between two facts, so the label stays whole and no line starts or ends with a '·'.
  if (!auto) return '';
  const cls = AUTO_CLASSES.includes(auto.level) ? auto.level : '';
  const parts = String(auto.text ?? auto.state ?? '').split(' · ').map(esc);
  return `<div class="auto"><span>auto update</span><span class="${cls}" title="${esc(auto.line ?? '')}">${facts(parts)}</span></div>`;
}

function autoChip(auto) {
  // A red chip only when the automatic update needs a look (not saved, no check-in, can't run).
  if (!auto || auto.level !== 'bad') return '';
  return `<span class="chip bad" title="${esc(auto.line ?? '')}">auto update · ${esc(auto.text ?? auto.state)}</span>`;
}

function renderSidebar(status) {
  lastStatus = status;
  const fresh = status.fresh ? '<span class="ok">● synced</span>' : '<span class="warn">● stale</span>';
  const ch = status.challenger ? {...status.challenger} : {...NO_CHALLENGER};
  const main = status.main_model ?? status.model;
  $('sys').innerHTML = `
    <div><span>data</span>${fresh}</div>
    <div><span>last update</span><span>${esc(status.last_update ?? 'never')}</span></div>
    <div><span>last result</span><span>${esc(status.last_game ?? '—')}</span></div>
    <div><span>games stored</span><span>${(status.games_final ?? 0).toLocaleString()}</span></div>
    <div><span>no-peeking</span>${peekBadge(status.no_peeking)}</div>
    <div><span>${esc(ch.model)} (challenger)</span>${challengerBadge(ch)}</div>
    <div><span>${esc(ch.model)} no-peeking</span>${peekBadge(ch.no_peeking)}</div>${autoRow(status.autorun)}`;
  // When the main model has no forecasts (margin2 failed after the switch), the page shows what it falls back to.
  const mainChip = main !== status.model
    ? `<span class="chip" title="${esc(status.main_state ?? '')}">main_model ${esc(main)} · ${esc(stateWord(status.main_state))}</span>` : '';
  $('chips').innerHTML = `
    <span class="chip">${esc(status.model)} model</span>${mainChip}
    <span class="chip" title="${esc(ch.note ?? ch.state)}">challenger ${esc(ch.model)} · ${esc(stateWord(ch.state))}</span>
    <span class="chip">home court +${esc(status.settings?.home_court_points ?? '—')} pts</span>${autoChip(status.autorun)}`;
  $('brand-model').textContent = `forecast · ${status.model}`;
  document.querySelectorAll('.odds-model').forEach(e => { e.textContent = status.odds_model ?? 'margin'; });
}

// Fewer locked forecasts graded than this, and the live record says it is too few to judge.
const FEW_GRADED = 100;

function renderKpis(health, log) {
  // Every number says what it is: a record of right–wrong picks, the share right, and where each score is from.
  const main = health.summary?.[health.model] ?? {}, elo = health.summary?.elo ?? {}, s = log.summary, es = log.elo_summary;
  const record = s.graded
    ? facts([`<span class="up">${pct(s.accuracy, 1)} right</span>`, `Elo ${es.graded ? pct(es.accuracy, 1) : '—'}`, `${esc(s.locked)} saved`])
    : facts([`${esc(s.locked)} saved`, 'grading starts after tip-off']);
  const few = s.graded && s.graded < FEW_GRADED ? `<div class="d">${esc(s.graded)} graded so far: too few to judge</div>` : '';
  const live = key => s.graded ? `live ${num(s[key], key === 'spread_mae' ? 1 : 3)}` : '';
  $('kpis').innerHTML = `
    <div class="kpi"><label>Locked picks (live)</label><div class="v">${esc(s.hits)}–${esc(s.misses)}</div><div class="d">${record}</div>${few}</div>
    <div class="kpi"><label>Brier score (lower is better)</label><div class="v">${num(main.brier)}</div><div class="d">${facts(['validation', `Elo ${num(elo.brier)}`, live('brier')])}</div></div>
    <div class="kpi"><label>Avg spread error (points)</label><div class="v">${num(main.spread_mae, 1)}</div><div class="d">${facts(['validation', `Elo ${num(elo.spread_mae, 1)}`, live('spread_mae')])}</div></div>
    <div class="kpi"><label>Calibration gap</label><div class="v">${pct(health.calibration_gap, 1)}</div><div class="d">${facts(['predicted vs actual win rate', 'validation'])}</div></div>`;
}

// --- How it works: the three models, what a locked forecast is, and the switch rule, in README's words ---
// Each model's role comes from /api/status, so the lines stay right after a switch (main_model: margin2). Until
// it answers, the page assumes margin leads and margin2 is the challenger.
const ABOUT = {
  elo: 'a team rating that rises and falls with results',
  margin: "predicts each game's winning margin from team strength, Elo, recent form, rest and the injury report",
  margin2: "rates each team from its players and tonight's expected lineup",
};
const SWITCH_GAMES = 500;   // forecast.SWITCH_MIN_SHARED_GAMES, in the rule agreed on Nov 29, 2026

function renderHow(status) {
  const shown = status?.model ?? 'margin', main = status?.main_model ?? shown;   // shown: the cards' model
  const challenger = status?.challenger?.model ?? NO_CHALLENGER.model;
  const role = name => name === main ? ', the main model' : name === challenger ? ', the challenger'
    : name === 'elo' ? ', the benchmark' : '';
  const model = name => `<li><b>${name === 'elo' ? 'Elo' : esc(name)}</b>${role(name)}: ${esc(ABOUT[name])}.`
    + `${name === shown ? ' Its forecasts are the big numbers on each card.' : ''}</li>`;
  // RESULTS' rule: the first 500 shared graded games (both models locked in the same run), a lower Brier, and a
  // switch made by hand; a margin2 that doesn't win stays the challenger until the end-of-season review.
  const rule = main === 'margin'
    ? `margin2 replaces margin, by hand, if it has the lower Brier score on the first ${SWITCH_GAMES} shared graded `
      + 'games (locked by both models in the same run); if not, it stays the challenger until the end-of-season review. '
      + 'A rule agreed on Nov 29, 2026.'
    : `the rule was for margin2 replacing margin; ${main} is the main model now, so it no longer applies.`;
  $('how-lines').innerHTML = ['elo', 'margin', 'margin2'].map(model).join('')
    + '<li><b>Locked:</b> each forecast is saved before tip-off and never edited, so the live record is honest.</li>'
    + `<li><b>The switch:</b> ${esc(rule)}</li>`;
}

function gameTag(g, favProb) {
  // A tag only when it tells something: a Cup game, a toss-up, a playoff or play-in game (a regular-season game has none).
  const tag = text => `<span class="tag">${esc(text)}</span>`;
  if (g.cup_stage) return tag(`CUP · ${g.cup_stage.toUpperCase()}`);
  if (favProb < 0.55) return tag('TOSS-UP');
  const type = {playoffs: 'PLAYOFFS', playin: 'PLAY-IN', cup_final: 'CUP FINAL'}[g.game_type];
  return type ? tag(type) : '';
}

function teamRow(team, prob, isFav, isHome, eloProb, gameId, side, challenger) {
  // Two lines under the team's name, each kept whole (style.css), so neither can end in a stray '·':
  // the team's facts, 'rating 1523 · home · B2B', then the models' chances, 'Elo says 61% · margin2 58%'.
  // The challenger's chance fills in once /api/challenger answers ('…' until then).
  const about = [`rating ${esc(team.elo)}`, isHome ? 'home' : '', team.b2b ? '<span class="b2b">B2B</span>' : '']
    .filter(Boolean).join(' · ');
  const elo = `<span class="elop">Elo says ${eloProb != null ? Math.round(eloProb * 100) + '%' : '—'}</span>`;
  const ch = challenger ? `<span class="chp" data-game="${esc(gameId)}" data-side="${side}"> · ${esc(challenger)} …</span>` : '';
  return `<div class="row${isFav ? ' fav' : ''}">
    <div class="team"><div class="abbr">${esc(team.abbr)}</div>
      <div><div class="tn">${esc(team.name)}</div><div class="tr tf">${about}</div><div class="tr">${elo}${ch}</div></div></div>
    <div class="pct">${Math.round(prob * 100)}%</div></div>`;
}

// When a forecast was saved, in Eastern time like the tip-off times: '2026-11-28T23:20:25Z' is '6:20 PM'.
const easternTime = iso => new Date(iso).toLocaleTimeString('en-US', {timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit'})
  .replace(/\s+/g, ' ');

// A forecast as the cards show it, from the favourite's side: 'HOU 72% · HOU −7.5'.
function pickText(p, home, away) {
  const fav = p.home_prob >= 0.5 ? home : away;
  return `${fav.abbr} ${Math.round(Math.max(p.home_prob, 1 - p.home_prob) * 100)}% · ${fav.abbr} ${minus(p.home_margin)}`;
}

// The forecast this model saved before tip-off (the server's locked_pick), or null if it saved none.
// A server started before locked_pick existed sends only `locked`: the numbers shown count as the saved ones.
// A saved pick with `backup` true is the automatic update's backup save, graded because the regular save
// missed the game (a server started before backups never sends one).
const savedPick = g => g.locked_pick !== undefined ? g.locked_pick
  : g.locked ? {home_prob: g.home_prob, home_margin: g.home_margin, locked_at_utc: null} : null;

function lockFoot(game, shown, saved, model) {
  // The foot of a card, or of the challenger's fold-out (`model` names the challenger there): the forecast
  // saved before tip-off (with its numbers when they differ from the ones drawn above), then, once the game
  // is final, the saved forecast's grade. On the card that line starts with the score, and says "(not locked)"
  // without a saved forecast; the fold-out's names the model instead and doesn't repeat the score.
  // `game` has the teams, status and score. A backup reads "● backup saved before tip-off, 12:01 PM ET".
  const lines = [];
  if (saved) {
    const then = pickText(saved, game.home, game.away);
    const when = saved.locked_at_utc ? `, ${easternTime(saved.locked_at_utc)} ET` : '';
    // The saved pick never breaks across two lines on a phone; the note after it is in brackets, so no '·' can end a line.
    const newer = then !== pickText(shown, game.home, game.away)
      ? `: <span class="pick">${esc(then)}</span> (the numbers above are the latest forecast)` : '';
    const what = saved.backup ? 'backup saved before tip-off' : 'locked before tip-off';
    lines.push(`<span class="lock">● ${model ? esc(model) + ' ' : ''}${what}${esc(when)}${newer}</span>`);
  }
  if (game.status === 'final') {
    const grade = !saved ? `<span class="unlocked">${model ? esc(model) + ' saved no forecast' : '(not locked)'}</span>`
      : (game.home_pts > game.away_pts) === (saved.home_prob >= 0.5) ? '<span class="res-w">✓ hit</span>'
      : '<span class="res-l">✗ miss</span>';
    lines.push(!model ? `<span class="final">Final ${esc(game.away.abbr)} ${game.away_pts}–${game.home_pts} ${esc(game.home.abbr)}</span>${grade}`
      : saved ? `<span>${esc(model)}: ${grade}</span>` : grade);
  }
  return lines.map(line => `<div class="meta" style="border:0;padding-top:8px">${line}</div>`).join('');
}

function numbersLine(fav, p, game) {
  // A forecast's spread and projected score, both teams named, away first like the final score:
  // 'Spread HOU −11.9' and 'Proj PHI 107–119 HOU'. `p` is the forecast (the card's, or the
  // challenger's in its fold-out), `game` has the teams. Each half stays whole (style.css).
  const proj = p.proj_home == null ? '—'
    : `${esc(game.away.abbr)} ${esc(p.proj_away)}–${esc(p.proj_home)} ${esc(game.home.abbr)}`;
  return `<div class="meta nums"><span>Spread <b>${esc(fav.abbr)} ${minus(p.home_margin)}</b></span><span>Proj <b>${proj}</b></span></div>`;
}

function whyLine(p, game) {
  // The reasons, after the team they're told from: 'Why BOS:' then '+7.5 strength', '+1.5 home', in points
  // from that team's side (green helps it, red works against it). That team is the favourite of the forecast
  // the reasons belong to (the server's reasons_side), so margin2's fold-out names margin2's own favourite.
  if (!p.reasons?.length) return '';
  const side = p.reasons_side ?? (p.home_margin >= 0 ? 'home' : 'away');   // a server started before reasons_side
  const chips = p.reasons.map(r => `<span class="${r.points >= 0 ? 'p' : 'n'}">${signed(r.points)} ${esc(r.label)}</span>`).join('');
  return `<div class="why"><span class="wl">Why ${esc(game[side]?.abbr)}:</span>${chips}</div>`;
}

let shownDate = null;

function renderTonight(t) {
  const n = t.games.length;
  const locked = t.games.filter(g => g.locked).length;
  shownDate = t.date;
  shownGames = Object.fromEntries(t.games.map(g => [g.game_id, g]));
  const outWord = t.out_label || 'out';
  const ch = t.challenger;
  $('title').textContent = t.date === t.today ? "Tonight's slate" : (t.date && t.date < t.today ? 'Past slate' : 'Upcoming slate');
  $('day-prev').disabled = !t.prev_date;
  $('day-next').disabled = !t.next_date;
  $('day-prev').onclick = () => t.prev_date && loadTonight(t.prev_date);
  $('day-next').onclick = () => t.next_date && loadTonight(t.next_date);
  $('day-today').onclick = () => loadTonight(null);
  $('subtitle').textContent = t.date
    ? `${fmtDate(t.date, {weekday: 'long', month: 'short', day: 'numeric'})} · ${n} games · results through ${t.data_through ? fmtDate(t.data_through, {month: 'short', day: 'numeric'}) : '—'} · ${locked} locked`
    : 'No games scheduled';
  // margin2 as the main model (after a switch): its forecasts of a day after the next game day are provisional.
  const slateNote = $('slate-note');
  if (slateNote) slateNote.textContent = t.provisional && n ? t.provisional_note : '';
  if (!n) { $('games').innerHTML = '<div class="empty">No games on the schedule. Run nba update to fetch the latest.</div>'; return; }

  $('games').innerHTML = t.games.map(g => {
    const homeFav = g.home_prob >= 0.5;
    const fav = homeFav ? g.home : g.away;
    const favProb = homeFav ? g.home_prob : 1 - g.home_prob;
    const at = g.neutral ? 'neutral site' : (g.arena ?? '');
    // Tip-off and arena, '7:00 PM · TD Garden': on a narrow card the arena moves down without a stray '·'.
    const top = facts([esc(g.tip_et ?? '').replace(/ /g, '&nbsp;'), esc(at)]);
    return `<div class="game">
      <div class="gtop"><span>${top}</span><span>${gameTag(g, favProb)}</span></div>
      ${teamRow(g.away, 1 - g.home_prob, !homeFav, false, g.elo_home_prob == null ? null : 1 - g.elo_home_prob, g.game_id, 'away', ch)}
      ${teamRow(g.home, g.home_prob, homeFav, !g.neutral, g.elo_home_prob, g.game_id, 'home', ch)}
      <div class="bar"><i class="${homeFav ? 'a' : 'h'}" style="width:${(1 - g.home_prob) * 100}%"></i><i class="${homeFav ? 'h' : 'a'}" style="width:${g.home_prob * 100}%"></i></div>
      ${numbersLine(fav, g, g)}
      ${whyLine(g, g)}
      ${injuryLine(g, g.out_away, g.out_home, outWord, true)}
      ${ch ? `<details class="chal" data-game="${esc(g.game_id)}"><summary>${esc(ch)}'s view <span class="chs">…</span></summary><div class="chb"></div></details>` : ''}
      ${lockFoot(g, g, savedPick(g))}
    </div>`;
  }).join('');
}

const cost = p => (p >= 0 ? '−' : '+') + Math.abs(p).toFixed(1);  // what a missing player costs his team

function injuryLine(g, outAway, outHome, word, noteMissingReport) {
  // Each listed missing player with the points this model says he's worth.
  const list = players => players.map(p => `${esc(p.name)} ${cost(p.points)}`).join(', ');
  const parts = [];
  if (outAway.length) parts.push(`${esc(g.away.abbr)} ${esc(word)}: ${list(outAway)}`);
  if (outHome.length) parts.push(`${esc(g.home.abbr)} ${esc(word)}: ${list(outHome)}`);
  if (noteMissingReport && !parts.length && !g.has_report && g.status !== 'final' && !g.tip_passed) parts.push('no injury report yet');
  return parts.map(p => `<div class="inj">⚠ ${p}</div>`).join('');
}

let shownGames = {};  // game_id -> the main model's game, for the challenger's detail

function fillChallenger(c) {
  // The challenger's chance next to Elo's on each card, and its reasons and listed players in the detail.
  const byId = Object.fromEntries((c.games || []).map(g => [g.game_id, g]));
  const notes = (c.notes || []).map(n => `<div class="note">${esc(n)}</div>`).join('');
  document.querySelectorAll('.chp').forEach(span => {
    const g = byId[span.dataset.game];
    if (!c.available) { span.textContent = ''; return; }
    if (!g) { span.textContent = ` · ${c.model} —`; return; }
    const p = span.dataset.side === 'home' ? g.home_prob : 1 - g.home_prob;
    span.textContent = ` · ${c.model} ${Math.round(p * 100)}%`;
  });
  document.querySelectorAll('details.chal').forEach(d => {
    const g = byId[d.dataset.game], main = shownGames[d.dataset.game];
    if (!c.available) {
      if (c.reason && !c.reason.startsWith('turned off')) {
        d.querySelector('.chs').textContent = 'unavailable';
        d.querySelector('.chb').innerHTML = `<div class="note">${esc(c.reason)}</div>`;
      } else d.remove();
      return;
    }
    if (!g || !main) { d.querySelector('.chs').textContent = '—'; d.querySelector('.chb').innerHTML = notes; return; }
    const fav = g.home_prob >= 0.5 ? main.home : main.away;
    const best = Math.round(Math.max(g.home_prob, 1 - g.home_prob) * 100);
    const saved = savedPick(g);   // the challenger's own forecast saved before tip-off
    // Kept on one line (style.css), so a '·' never ends the fold-out's first line.
    d.querySelector('.chs').textContent = `${fav.abbr} ${best}% · ${minus(g.home_margin)}`
      + (saved ? (saved.backup ? ' · backup' : ' · locked') : '') + (c.provisional ? ' · provisional' : '');
    const lists = injuryLine(main, g.out_away, g.out_home, c.out_label || 'out', false);
    // margin2's forecasts of a day after the next game day move as the days before it are played.
    const provisional = c.provisional ? `<div class="note">${esc(c.provisional_note)}</div>` : '';
    const outNote = lists && c.out_note ? `<div class="note">${esc(c.out_note)}</div>` : '';
    // The challenger's own spread, projected score and reasons ("Why ..." names its own favourite).
    d.querySelector('.chb').innerHTML = `${numbersLine(fav, g, main)}
      ${whyLine(g, main)}${lists}${outNote}${provisional}${lockFoot(main, g, saved, c.model)}`;
  });
  // The sidebar and chip read the state from /api/status, which may predate this answer.
  const known = lastStatus?.challenger;
  if (known && c.model === known.model) {
    const state = c.available ? 'ready' : (c.reason ?? '').startsWith('turned off') ? 'off' : `failed: ${c.reason ?? 'unknown'}`;
    renderSidebar({...lastStatus, challenger: {...known, state}});
  }
}

async function loadChallenger(date) {
  // After tonight's cards are drawn: the challenger can take a minute the first time.
  try {
    const c = await getJSON('/api/challenger' + (date ? '?date=' + date : ''));
    if (date === shownDate) fillChallenger(c);
  } catch (err) {
    if (date === shownDate) fillChallenger({available: false, model: lastStatus?.challenger?.model, reason: err.message, games: []});
  }
}

// --- charts (plain SVG, same style as the mockup) ---
const NS = 'http://www.w3.org/2000/svg';
function el(svg, tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  svg.appendChild(e);
  return e;
}
const X0 = 40, X1 = 310, Y0 = 20, Y1 = 200;

function renderCalibration(points) {
  const svg = $('cal'); svg.innerHTML = '';
  const lo = 0.5, hi = 0.95;
  const sx = p => X0 + (p - lo) / (hi - lo) * (X1 - X0);
  const sy = p => Y1 - (Math.min(Math.max(p, lo), hi) - lo) / (hi - lo) * (Y1 - Y0);
  for (let v = 0.5; v <= 0.951; v += 0.15) {
    el(svg, 'line', {x1: X0, x2: X1, y1: sy(v), y2: sy(v), stroke: '#1d2a3d'});
    el(svg, 'text', {x: X0 - 6, y: sy(v) + 3, 'text-anchor': 'end'}, pct(v));
    el(svg, 'text', {x: sx(v), y: 214, 'text-anchor': 'middle'}, pct(v));
  }
  // The "perfect" line, in the faint colour of its legend swatch (set as a style, where every browser reads a var())
  el(svg, 'line', {x1: sx(lo), y1: sy(lo), x2: sx(hi), y2: sy(hi), style: 'stroke:var(--faint)', 'stroke-dasharray': '4 4', 'stroke-width': 1.5});
  el(svg, 'polyline', {points: points.map(p => sx(p.predicted) + ',' + sy(p.actual)).join(' '), fill: 'none', stroke: '#22d3ee', 'stroke-width': 2});
  points.forEach(p => {
    const c = el(svg, 'circle', {cx: sx(p.predicted), cy: sy(p.actual), r: 4, fill: '#070b12', stroke: '#22d3ee', 'stroke-width': 2});
    el(c, 'title', {}, `called ${pct(p.predicted, 1)}, won ${pct(p.actual, 1)} of ${p.games.toLocaleString()} games`);
  });
}

function renderBrier(points, windowSize) {
  const svg = $('brier'); svg.innerHTML = '';
  $('brier-title').textContent = `Rolling Brier score (last ${windowSize} games, lower = better)`;
  const vals = points.flatMap(p => [p.model, p.elo, p.home]).concat([0.25]);
  const lo = Math.floor(Math.min(...vals) * 100) / 100, hi = Math.ceil(Math.max(...vals) * 100) / 100;
  const sx = i => X0 + i / Math.max(points.length - 1, 1) * (X1 - X0);
  const sy = v => Y0 + (hi - v) / (hi - lo) * (Y1 - Y0);
  for (let i = 0; i <= 4; i++) {
    const v = hi - i * (hi - lo) / 4;
    el(svg, 'line', {x1: X0, x2: X1, y1: sy(v), y2: sy(v), stroke: '#1d2a3d'});
    el(svg, 'text', {x: X0 - 6, y: sy(v) + 3, 'text-anchor': 'end'}, v.toFixed(3).slice(1));
  }
  let lastSeason = null;
  points.forEach((p, i) => {
    if (p.season !== lastSeason) { el(svg, 'text', {x: sx(i), y: 214, 'text-anchor': 'start'}, `${String(p.season).slice(2)}-${String(p.season + 1).slice(2)}`); lastSeason = p.season; }
  });
  el(svg, 'line', {x1: X0, x2: X1, y1: sy(0.25), y2: sy(0.25), stroke: '#2a3b55', 'stroke-dasharray': '2 3'});
  const line = (key, color, dash) => el(svg, 'polyline', {points: points.map((p, i) => sx(i) + ',' + sy(p[key])).join(' '), fill: 'none', style: 'stroke:' + color, 'stroke-width': 2, 'stroke-dasharray': dash || ''});
  line('home', 'var(--faint)', '3 4');   // "always home", like its legend swatch
  line('elo', '#a78bfa');
  line('model', '#22d3ee');
}

function renderHealth(h) {
  if (h.available === false) {  // the main model's validation backtest couldn't be run (margin2 after the switch)
    $('health-seasons').textContent = `validation · ${h.model} model`;
    $('cal').innerHTML = ''; $('brier').innerHTML = '';
    $('scores').innerHTML = `<div class="note">${esc(h.model)} (main model) validation: unavailable · ${esc(h.reason ?? '')}</div>`;
    return;
  }
  $('health-seasons').textContent = `validation · ${h.seasons} · ${h.summary[h.model].games.toLocaleString()} games`;
  renderCalibration(h.calibration);
  renderBrier(h.rolling, h.rolling_window);
  const m = h.summary[h.model], e = h.summary.elo, home = h.summary.always_home;
  const ft = h.final_test;  // the main model's one-time final test only
  document.querySelectorAll('.health-model').forEach(x => { x.textContent = `${h.model} model`; });
  $('scores').innerHTML = `
    <div class="best">${esc(h.model)} model · validation<b>${pct(m.accuracy, 1)}</b>Brier ${num(m.brier)} · log loss ${num(m.log_loss)}</div>
    <div>Elo · validation<b>${pct(e.accuracy, 1)}</b>Brier ${num(e.brier)} · always home ${pct(home.accuracy, 1)}</div>
    ${ft ? `<div class="final" title="${esc(ft.note)}">Final test · ${esc(ft.seasons.split(' (')[0])}<b>${pct(ft.margin.accuracy, 1)}</b>Brier ${num(ft.margin.brier)} · Elo ${num(ft.elo.brier)} · ${ft.games.toLocaleString()} games, run once</div>`
          : `<div>Always home<b>${pct(home.accuracy, 1)}</b>Brier ${num(home.brier)} · coin flip 0.250</div>`}`;
}

function renderChallengerHealth(h, name) {
  // The challenger's validation backtest (margin2's is computed apart, about a minute the first time).
  const box = $('scores-challenger');
  if (h.model !== name) {  // a server started before margin2 existed answers with the main model's
    box.innerHTML = `<div class="note">${esc(name)} (challenger) validation: ${esc(NO_CHALLENGER.note)}</div>`;
    return;
  }
  if (!h.available) {
    box.innerHTML = h.reason && h.reason.startsWith('turned off') ? '' : `<div class="note">${esc(name)} (challenger) validation: unavailable · ${esc(h.reason ?? '')}</div>`;
    return;
  }
  const m = h.summary[h.model], e = h.summary.elo;
  box.innerHTML = `<div class="challenger">${esc(h.label ?? name + ' (challenger)')} · ${m.games.toLocaleString()} games<b>${pct(m.accuracy, 1)}</b>Brier ${num(m.brier)} · log loss ${num(m.log_loss)} · spread error ${num(m.spread_mae, 1)} · calibration gap ${pct(h.calibration_gap, 1)} · Elo on the same games ${num(e.brier)}</div>`;
}

async function loadChallengerHealth() {
  const name = lastStatus?.challenger?.model ?? 'margin2';
  try { renderChallengerHealth(await getJSON('/api/health?model=' + encodeURIComponent(name)), name); }
  catch (err) { $('scores-challenger').innerHTML = `<div class="note">${esc(name)} (challenger) validation: could not load · ${esc(err.message)}</div>`; }
}

// --- the head-to-head: margin2 replaces margin only by hand, decided on the first 500 shared graded games ---
// In plain words around the numbers `nba log` prints (the same numbers): how many of the 500 are in, what a
// Brier score is, and each day left out of the comparison, with why.

function waited(seconds, allowed) {
  // How long one model saved after the other, rounded down: '42 minutes', '3 h 5 min', '1 h'. Just past the
  // minutes allowed, it's given to the second ('15 min 20 s'), so it can't read as within them.
  if (seconds < (allowed + 1) * 60) return `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)} minutes`;
  const hours = Math.floor(seconds / 3600), minutes = Math.floor((seconds % 3600) / 60);
  return minutes ? `${hours} h ${minutes} min` : `${hours} h`;
}

function leftOutDay(d, allowed) {
  // 'Dec 12: margin2 saved 3 h 5 min after margin, in another run and more than the 15 minutes allowed, so that game
  // is left out.'
  const low = waited(d.min_seconds, allowed), high = waited(d.max_seconds, allowed);
  const games = d.games === 1 ? 'that game is' : `those ${d.games} games are`;
  return `${fmtDate(d.date, {month: 'short', day: 'numeric'})}: ${d.later} saved ${low === high ? low : `${low} to ${high}`} `
    + `after ${d.earlier}, in another run and more than the ${allowed} minutes allowed, so ${games} left out.`;
}

const SHOWN_DAYS = 5;   // left-out days listed one by one; earlier ones are added up in one line

function headToHead(h) {
  const rule = h.rule, need = rule.min_games, n = h.games;
  const days = h.apart_days, allowed = h.same_run_minutes;   // neither comes from a server started before them
  const lines = [`<div class="hh">Head to head: ${esc(h.model_a)} vs ${esc(h.model_b)}</div>`];
  if (rule.applies !== false) {   // the rule is for margin2 replacing margin: no progress to show after a switch
    const done = Math.min(n, need), width = +(done / need * 100).toFixed(1);   // 10 of 500: 2%
    const said = rule.decided ? `Shared games so far: ${n}. The switch was decided on the first ${need}: see the switch rule below.`
      : `Shared games so far: ${n} of the ${need} that decide the switch; too early to call.`;
    lines.push(`<div class="prog" title="${esc(`${done} of ${need} shared games graded`)}"><i style="width:${width}%"></i></div>`,
               `<div>${esc(said)}</div>`);
  }
  const extras = [h.pending ? `${h.pending} more pending` : '', h.apart && !days ? `${h.apart} locked in different runs (left out)` : '',
                  h.gone ? `${h.gone} no longer scheduled` : ''].map(esc);
  lines.push(`<div>${facts([esc(h.line), ...extras])}</div>`);
  // The games the regular saves don't pair, compared on the automatic update's backup saves: shown apart, never
  // part of the switch rule (a server started before backups sends no backup_line).
  if (h.backup_line) lines.push(`<div>${esc(h.backup_line)}</div>`);
  lines.push('<div>Brier score: how far each win chance was from the result (1 for a win, 0 for a loss), squared and averaged; '
             + 'lower is better, and a coin flip scores 0.250.</div>');
  // Each day both models saved, but in different runs, so maybe from different data: left out.
  // The newest SHOWN_DAYS dates are listed, each whole: a date on which each model saved later for some games
  // comes as two entries (server._apart_days), and both are listed, never one above and one in 'Before that'.
  const all = days ?? [], newest = [...new Set(all.map(d => d.date))].slice(0, SHOWN_DAYS);
  const listed = all.filter(d => newest.includes(d.date)), earlier = all.filter(d => !newest.includes(d.date));
  lines.push(...listed.map(d => `<div>${esc(leftOutDay(d, allowed))}</div>`));
  if (earlier.length) {
    const games = earlier.reduce((sum, d) => sum + d.games, 0), dates = new Set(earlier.map(d => d.date)).size;
    lines.push(`<div>${esc(`Before that: ${games} more ${games === 1 ? 'game' : 'games'} on ${dates} ${dates === 1 ? 'day' : 'days'}, `
      + `left out because the two models saved them in different runs, more than ${allowed} minutes apart.`)}</div>`);
  }
  if (h.only_a || h.only_b)
    lines.push(`<div>Saved by one model only, so not compared${h.backup_line ? ' on the regular saves' : ''}: ${esc(h.only_a)} by ${esc(h.model_a)}, ${esc(h.only_b)} by ${esc(h.model_b)}.</div>`);
  const about = rule.applies === false ? '' : ` (decided on the first ${need} shared graded games: a lower Brier; main_model is changed by hand)`;
  lines.push(`<div class="${rule.met ? 'ok' : ''}">Switch rule${esc(about)}: ${esc(rule.verdict)}</div>`);
  return lines.join('');
}

// The hover text of the log's "backup" tag, in `nba log`'s words.
const BACKUP_NOTE = 'the game has no regular save from before tip-off, so the backup saved earlier that day is graded';

function renderLog(log) {
  const rows = log.rows || [];
  const other = log.challenger?.model ?? 'margin2';
  $('log-ch').textContent = other;
  const h = log.head_to_head;
  $('h2h').innerHTML = h && h.rule ? headToHead(h) : '';
  if (!rows.length) {
    $('logrows').innerHTML = '';
    $('lognote').textContent = 'Empty so far: nba today and nba update save forecasts before tip-off.';
    return;
  }
  $('logrows').innerHTML = rows.map(r => {
    const final = r.status === 'final' ? `${esc(r.away)} ${r.away_pts}–${r.home_pts} ${esc(r.home)}` : '—';
    const res = r.hit == null ? '<span style="color:var(--faint)">pending</span>' : (r.hit ? '<span class="res-w">✓ hit</span>' : '<span class="res-l">✗ miss</span>');
    // No regular save of this game: it's graded on the automatic update's backup from earlier that day.
    const backup = r.backup ? ` <span class="tag" title="${esc(BACKUP_NOTE)}">backup</span>` : '';
    return `<tr><td>${fmtDate(r.date, {month: 'short', day: 'numeric'})}</td><td class="t">${esc(r.away)} @ ${esc(r.home)}</td>
      <td>${esc(r.pick)}</td><td>${pct(r.prob)}</td><td>${pct(r.challenger_prob)}</td><td>${minus(r.spread)}</td><td>${final}</td><td>${res}${backup}</td></tr>`;
  }).join('');
  // Each model's record on its own line: 'margin: 19 saved · 13 graded · accuracy 76.9% · Brier 0.256'.
  const record = (name, x) => facts([`${esc(name)}: ${esc(x.locked)} saved`, `${esc(x.graded)} graded`,
                                     x.graded ? `accuracy ${pct(x.accuracy, 1)}` : '', x.graded ? `Brier ${num(x.brier)}` : '']);
  const cs = log.challenger?.summary;
  $('lognote').innerHTML = record(log.model, log.summary) + (cs ? record(other, cs) : '');
}

function renderPlayoffs(po) {
  const heat = v => {
    const label = v == null ? '—' : v > 0 && v < 0.005 ? '<1%' : Math.round(v * 100) + '%';
    const alpha = v == null ? 0 : (0.04 + v * 0.42).toFixed(2);
    return `<span class="heat" style="background:rgba(34,211,238,${alpha})">${label}</span>`;
  };
  for (const conf of ['East', 'West']) {
    // By projected record, like standings, then the odds (as `nba playoffs` lists them).
    const rows = po.teams.filter(t => t.conference === conf)
      .sort((a, b) => b.wins - a.wins || b.make_playoffs - a.make_playoffs || b.title - a.title);
    $('po-' + conf).innerHTML = rows.map(t => `<tr title="${esc(t.name)}: ${t.wins_low}–${t.wins_high} wins in 80% of seasons">
      <td class="t">${esc(t.team)}</td><td>${Math.round(t.wins)}–${82 - Math.round(t.wins)}</td>
      <td>${heat(t.make_playoffs)}</td><td>${heat(t.second_round)}</td><td>${heat(t.conf_finals)}</td>
      <td>${heat(t.finals)}</td><td>${heat(t.title)}</td></tr>`).join('');
  }
  $('po-note').textContent = `${po.model ?? 'margin'} model · ${po.sims.toLocaleString()} simulated seasons · from ${po.games_played} games played`;
}

// --- the NBA Cup ---
// Before the knockouts: each quarterfinal with each team's chance, the likeliest semifinals and the likeliest
// champion. The simulator plays every knockout game itself, so once one is played the server sends the odds
// from before the knockouts (odds_as_of), and the bracket shows what happened instead: the score of each game
// played, the teams of each game still to play, and no chance a played game has settled. Once the final is
// played, the panel leads with the champion. A server started before this sends no knockout games.
const cupPct = x => Math.round(x * 100) + '%';
const cupDay = iso => fmtDate(iso, {month: 'short', day: 'numeric'});   // 'Dec 4'

function cupDays(games) {
  // The days of a round, for its column: 'DEC 4–5', 'DEC 8', or 'NOV 30–DEC 1' across two months.
  const days = [...new Set(games.map(g => g.date))].sort().map(d => cupDay(d).toUpperCase());
  if (days.length < 2) return days[0] ?? '';
  const first = days[0].split(' '), last = days[days.length - 1].split(' ');
  return first[0] === last[0] ? `${days[0]}–${last[1]}` : `${days[0]}–${days[days.length - 1]}`;
}

// When and where a knockout game is played: 'Dec 11 · Hinkle Fieldhouse, Indianapolis'.
const cupWhere = g => [cupDay(g.date), [g.arena, g.city].filter(Boolean).join(', ')].filter(Boolean).join(' · ');

// One team's row in a bracket box: its name (or who it can still be, faint) and a number.
const cupRow = (cls, label, value) => `<div${cls ? ` class="${cls}"` : ''}><span>${esc(label)}</span><span>${value}</span></div>`;

function oddsBox(a, b, key) {
  // Two teams and each one's chance (`key`), the likelier first, in colour.
  const [w, l] = a[key] >= b[key] ? [a, b] : [b, a];
  return `<div class="match">${cupRow('w', w.team, cupPct(w[key]))}${cupRow('', l.team, cupPct(l[key]))}</div>`;
}

function scoreBox(g) {
  // A game played: the winner first, in colour, then the loser, each with its points.
  const [w, l] = g.home.pts > g.away.pts ? [g.home, g.away] : [g.away, g.home];
  return `<div class="match" title="${esc(cupWhere(g))}">${cupRow('w', w.team, esc(w.pts))}${cupRow('', l.team, esc(l.pts))}</div>`;
}

function teamsBox(a, b, title) {
  // A game still to play: its teams, away first, or who they can still be ({label, known: false}), no chances.
  const row = t => cupRow(t.known ? '' : 'tbd', t.label, '');
  return `<div class="match"${title ? ` title="${esc(title)}"` : ''}>${row(a)}${row(b)}</div>`;
}

function championBanner(fin) {
  const [w, l] = fin.home.pts > fin.away.pts ? [fin.home, fin.away] : [fin.away, fin.home];
  return `<div class="champ wide"><div class="s">NBA CUP CHAMPION</div><div class="n">${esc(w.name)}</div>
    <div class="s">beat the ${esc(l.name)} ${esc(w.pts)}–${esc(l.pts)} in the final · ${esc(cupWhere(fin))}</div></div>`;
}

function cupBracket(cup, games) {
  const played = g => g.winner != null;
  const started = games.some(played);
  const known = label => ({label, known: true}), open = label => ({label, known: false});
  const quarters = c => cup.bracket[c].quarters;
  const qfGames = games.filter(g => g.round === 'QF'), sfGames = games.filter(g => g.round === 'SF');
  const fin = games.find(g => g.round === 'final');
  const pairOf = ([a, b]) => qfGames.find(g => [g.home.team, g.away.team].sort().join() === [a.team, b.team].sort().join());

  // Quarterfinals: the score once played, each team's chance before.
  const qf = ['East', 'West'].flatMap(c => quarters(c).map(pair => {
    const g = pairOf(pair);
    return g && played(g) ? scoreBox(g) : oddsBox(pair[0], pair[1], 'win_qf');
  })).join('');
  // Semifinals: the score once played, the teams once on the schedule. Before the knockouts, the likeliest
  // matchup: the likelier winner of each quarterfinal, with each one's chance to win the semifinal. In between,
  // each quarterfinal's winner, or both its teams while it's still to play.
  const likelier = ([a, b]) => (a.win_qf >= b.win_qf ? a : b);
  const through = pair => { const g = pairOf(pair); return g && played(g) ? known(g.winner) : open(`${pair[0].team} or ${pair[1].team}`); };
  const sf = ['East', 'West'].map(c => {
    const g = sfGames.find(x => x.conference === c), [q1, q2] = quarters(c);
    if (g) return played(g) ? scoreBox(g) : teamsBox(known(g.away.team), known(g.home.team), cupWhere(g));
    return started ? teamsBox(through(q1), through(q2)) : oddsBox(likelier(q1), likelier(q2), 'win_sf');
  }).join('');
  // The final: the score once played, the teams once on the schedule, before the knockouts the likeliest champion.
  const finalist = c => {
    const g = sfGames.find(x => x.conference === c);
    return g && played(g) ? known(g.winner) : open(g ? `${g.away.team} or ${g.home.team}` : `${c} winner`);
  };
  const best = cup.contenders[0];
  const last = fin ? `<h4>FINAL · ${cupDays([fin])}</h4>${played(fin) ? scoreBox(fin)
      : teamsBox(known(fin.away.team), known(fin.home.team), cupWhere(fin))}`
    : started ? `<h4>FINAL</h4>${teamsBox(finalist('East'), finalist('West'))}`
    : `<h4>CHAMPION</h4><div class="champ"><div class="s">MOST LIKELY</div>
        <div class="n">${esc(best.name)}</div><div class="s">${cupPct(best.champion)} to win the Cup</div></div>`;
  const sfHead = sfGames.length ? `SF · ${cupDays(sfGames)}` : started ? 'SF' : 'SF · LIKELIEST MATCHUP';
  return `${fin && played(fin) ? championBanner(fin) : ''}
    <div class="bcol"><h4>${qfGames.length ? `QF · ${cupDays(qfGames)}` : 'QF'}</h4>${qf}</div>
    <div class="bcol"><h4>${sfHead}</h4>${sf}</div>
    <div class="bcol">${last}</div>`;
}

function knockoutResult(team, games) {
  // How far a team got, from its last knockout game played: 'Won QF', 'Lost SF', 'Champion'... ('' before its first).
  const last = games.filter(g => g.winner != null && (g.home.team === team || g.away.team === team)).pop();
  if (!last) return '';
  if (last.round === 'final') return last.winner === team ? '<span class="res-w">Champion</span>' : 'Lost final';
  return `${last.winner === team ? 'Won' : 'Lost'} ${esc(last.round)}`;
}

function renderCup(cup) {
  if (!cup.available) {
    $('cup-bracket').innerHTML = '<div class="empty wide">No NBA Cup this season.</div>';
    $('cup-odds').innerHTML = ''; $('cup-note').textContent = ''; $('cup-final').textContent = '';
    return;
  }
  const games = cup.knockouts ?? [];
  const fin = games.find(g => g.round === 'final');
  $('cup-final').textContent = fin && fin.arena ? ` · final at ${fin.arena}, ${cupDay(fin.date)}` : '';
  // Before the field is set: how far the group stage has got (a server started before the Cup results doesn't say).
  const gg = cup.group_games;
  const counted = !gg ? '' : gg.played ? `Group stage under way: ${esc(gg.played)} of ${esc(gg.total)} group games played. `
    : `No group game played yet (${esc(gg.total)} to play). `;
  const old = cup.knockouts === undefined
    ? '<div class="note wide">this dashboard server predates the Cup results: restart nba dashboard</div>' : '';
  $('cup-bracket').innerHTML = (cup.bracket ? cupBracket(cup, games)
    : `<div class="empty wide">${counted}The bracket is drawn once every group game is final.</div>`) + old;
  // Once a knockout game is played, the odds are from before the knockouts, next to how far each team got.
  const before = cup.odds_as_of;
  $('cup-head').innerHTML = `<th>${before ? 'Odds before the knockouts' : 'Cup win odds'}</th><th>Win QF</th><th>Win SF</th>`
    + `<th>Champion</th>${before ? '<th>Result</th>' : ''}`;
  const heat = v => `<span class="heat" style="background:rgba(34,211,238,${(0.06 + v * 0.6).toFixed(2)})">${cupPct(v)}</span>`;
  $('cup-odds').innerHTML = cup.contenders.map(t => `<tr><td class="t">${esc(t.team)}</td><td>${cupPct(t.win_qf)}</td>
    <td>${cupPct(t.win_sf)}</td><td>${heat(t.champion)}</td>${before ? `<td>${knockoutResult(t.team, games)}</td>` : ''}</tr>`).join('');
  $('cup-note').textContent = `${cup.sims.toLocaleString()} simulated Cups `
    + (before ? `from when the knockouts began (${cupDay(before)}). Result is how far each team got.` : 'from the results so far.');
}

async function loadTonight(date) {
  try {
    const t = await getJSON('/api/tonight' + (date ? '?date=' + date : ''));
    renderTonight(t);
    markSoon();   // another day's cards can be taller or shorter: the sections below them have moved
    loadChallenger(t.date);
  } catch (err) {
    $('subtitle').textContent = 'Could not load that day: ' + err.message;
  }
}

async function load() {
  // Each section draws on its own, so one failing endpoint, or one section that can't be
  // drawn, doesn't blank the others. The challenger is fetched after tonight's cards are
  // drawn and never holds them up.
  const tonightUrl = '/api/tonight' + (shownDate ? '?date=' + shownDate : '');
  const [status, tonight, health, log, po, cup] = await Promise.allSettled(
    ['/api/status', tonightUrl, '/api/health', '/api/log', '/api/playoffs', '/api/cup'].map(getJSON));
  const failed = [status, tonight, health, log, po, cup].filter(r => r.status === 'rejected').map(r => r.reason.message);
  const draw = (section, render) => {
    try { render(); } catch (err) { console.error(err); failed.push(`${section}: ${err.message}`); }
  };
  if (cup.status === 'fulfilled') draw('cup', () => renderCup(cup.value));
  if (po.status === 'fulfilled') draw('playoffs', () => renderPlayoffs(po.value));
  if (status.status === 'fulfilled') draw('status', () => renderSidebar(status.value));
  if (status.status === 'fulfilled') draw('how it works', () => renderHow(status.value));
  if (tonight.status === 'fulfilled') draw('tonight', () => { renderTonight(tonight.value); loadChallenger(tonight.value.date); });
  if (health.status === 'fulfilled') draw('health', () => renderHealth(health.value));
  if (log.status === 'fulfilled') draw('log', () => renderLog(log.value));
  if (health.status === 'fulfilled' && log.status === 'fulfilled') draw('kpis', () => renderKpis(health.value, log.value));
  if (failed.length) $('subtitle').textContent = 'Some data failed to load: ' + failed.join(', ');
  markSoon();   // the sections have their content now, so they're where they'll stay
  loadChallengerHealth();
}

// --- the menu: it marks the section at the top of the screen ---
// On a computer the menu is a column at the left; on a phone it's a bar across the top (style.css), and its
// height goes into --bar, so a section jumped to from the menu stops just below it. The section marked is the
// first one still reaching below a line just under where a jump stops: at the top of the page that's Tonight,
// whatever the height of the window. A section picked in the menu stays marked until the page is scrolled by hand.
const menuLinks = [...document.querySelectorAll('nav a[href^="#"]')];
const STILL_MS = 600;   // a scroll this long after the last one (or after a click in the menu) is a new one
let picked = null, lastMove = 0, barShown = null, markQueued = false;

function sectionAtTop(spans, line, atEnd) {
  // The id to mark, from each section's [id, top, bottom] in page order, in pixels from the top of the window:
  // the first section reaching below `line`, or the last one once the page is scrolled to its end (the last
  // sections may be too short ever to reach the top of a tall window).
  if (!spans.length) return null;
  if (atEnd) return spans[spans.length - 1][0];
  return (spans.find(([, , bottom]) => bottom > line) ?? spans[spans.length - 1])[0];
}

function markSection() {
  const aside = document.querySelector('aside'), root = document.documentElement;
  const box = aside?.getBoundingClientRect();
  const bar = box && box.width > innerWidth / 2 ? Math.round(box.height) : 0;   // 0 for the column at the left
  if (bar !== barShown) { root.style.setProperty('--bar', bar + 'px'); barShown = bar; }
  const sections = [...document.querySelectorAll('main section[id]')];
  if (!sections.length) return;
  const spans = sections.map(s => { const r = s.getBoundingClientRect(); return [s.id, r.top, r.bottom]; });
  const line = (parseFloat(getComputedStyle(sections[0]).scrollMarginTop) || bar) + 48;
  const atEnd = scrollY > 0 && scrollY + innerHeight >= root.scrollHeight - 2;
  const id = picked ?? sectionAtTop(spans, line, atEnd);
  menuLinks.forEach(a => {
    const on = a.getAttribute('href') === '#' + id;
    a.classList.toggle('on', on);
    if (on) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current');
  });
}

function markSoon() {
  // Once a frame at most, however fast the scroll events come.
  if (markQueued) return;
  markQueued = true;
  requestAnimationFrame(() => { markQueued = false; markSection(); });
}

menuLinks.forEach(a => a.addEventListener('click', () => {
  picked = a.getAttribute('href').slice(1);
  lastMove = Date.now();
  markSoon();
}));
// The jump to a section picked in the menu scrolls the page. Scrolling by hand (a wheel or trackpad, a finger,
// the keyboard, or the scroll bar once the page has been still) makes the menu follow the page again.
for (const type of ['wheel', 'touchstart', 'keydown']) addEventListener(type, () => { picked = null; markSoon(); }, {passive: true});
addEventListener('scroll', () => {
  if (Date.now() - lastMove > STILL_MS) picked = null;
  lastMove = Date.now();
  markSoon();
}, {passive: true});
addEventListener('resize', markSoon);
markSoon();   // the bar's height now, before the first answers come in

renderHow(null);
if (innerWidth > 980) $('how').open = true;   // on a phone it starts closed, so the games come first
load();
setInterval(load, 5 * 60 * 1000);  // refresh every 5 minutes
