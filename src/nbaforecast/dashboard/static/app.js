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

function peekBadge(verdict) {
  if (verdict == null || verdict === 'not run yet') return '<span class="warn">run backtest</span>';
  const ok = String(verdict).startsWith('pass');
  return `<span class="${ok ? 'ok' : 'bad'}" title="${esc(verdict)}">${ok ? 'pass' : 'FAIL'}</span>`;
}

// A model's state from /api/status: ready, computing, off, or "failed: reason" (shown as "failed").
const stateWord = state => (String(state ?? 'unknown').startsWith('failed') ? 'failed' : String(state ?? 'unknown'));
// What the page assumes when the server sends no challenger block (one started before margin2 existed).
const NO_CHALLENGER = {model: 'margin2', state: 'unknown', no_peeking: 'not run yet',
                       note: 'this dashboard server predates margin2: restart `nba dashboard`'};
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
  // No row when the server predates the automatic update (it sends no autorun block).
  if (!auto) return '';
  const cls = AUTO_CLASSES.includes(auto.level) ? auto.level : '';
  return `<div><span>auto update</span><span class="${cls}" title="${esc(auto.line ?? '')}">${esc(auto.text ?? auto.state)}</span></div>`;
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
    <span class="chip live">Model online</span>
    <span class="chip">${esc(status.model)} model</span>${mainChip}
    <span class="chip" title="${esc(ch.note ?? ch.state)}">challenger ${esc(ch.model)} · ${esc(stateWord(ch.state))}</span>
    <span class="chip">home court +${esc(status.settings?.home_court_points ?? '—')} pts</span>${autoChip(status.autorun)}`;
  $('brand-model').textContent = `forecast · ${status.model}`;
  document.querySelectorAll('.odds-model').forEach(e => { e.textContent = status.odds_model ?? 'margin'; });
}

function renderKpis(health, log) {
  const main = health.summary?.[health.model] ?? {}, elo = health.summary?.elo ?? {}, s = log.summary, es = log.elo_summary;
  const record = s.graded
    ? `<span class="up">${pct(s.accuracy, 1)}</span> · Elo ${es.graded ? pct(es.accuracy, 1) : '—'} · ${s.locked} saved`
    : `${s.locked} saved · grading starts after tip-off`;
  const live = key => s.graded ? ` · live ${num(s[key], key === 'spread_mae' ? 1 : 3)}` : '';
  $('kpis').innerHTML = `
    <div class="kpi"><label>Locked picks (live)</label><div class="v">${s.hits}–${s.misses}</div><div class="d">${record}</div></div>
    <div class="kpi"><label>Brier score</label><div class="v">${num(main.brier)}</div><div class="d">validation · Elo ${num(elo.brier)}${live('brier')}</div></div>
    <div class="kpi"><label>Avg spread error</label><div class="v">${num(main.spread_mae, 1)}</div><div class="d">points per game · Elo ${num(elo.spread_mae, 1)}${live('spread_mae')}</div></div>
    <div class="kpi"><label>Calibration gap</label><div class="v">${pct(health.calibration_gap, 1)}</div><div class="d">avg |predicted − actual| · validation</div></div>`;
}

function gameTag(g, favProb) {
  if (g.cup_stage) return `<span class="tag">CUP · ${esc(g.cup_stage.toUpperCase())}</span>`;
  if (favProb < 0.55) return '<span class="tag">TOSS-UP</span>';
  return {regular: 'REG', playoffs: 'PLAYOFFS', playin: 'PLAY-IN', cup_final: 'CUP FINAL'}[g.game_type] ?? '';
}

function teamRow(team, prob, isFav, isHome, eloProb, gameId, side, challenger) {
  const b2b = team.b2b ? ' · <span class="b2b">B2B</span>' : '';
  // The challenger's chance fills in once /api/challenger answers ('…' until then). Both chances
  // never wrap inside (style.css), so "· margin2 58%" stays on one line next to Elo's.
  const ch = challenger ? `<span class="chp" data-game="${esc(gameId)}" data-side="${side}"> · ${esc(challenger)} …</span>` : '';
  const elo = eloProb != null ? ` · <span class="elop">Elo says ${Math.round(eloProb * 100)}%</span>` : '';
  const facts = `Elo ${team.elo}${isHome ? ' · home' : ''}${b2b}${elo}${ch}`;
  return `<div class="row${isFav ? ' fav' : ''}">
    <div class="team"><div class="abbr">${esc(team.abbr)}</div>
      <div><div class="tn">${esc(team.name)}</div><div class="tr">${facts}</div></div></div>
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
const savedPick = g => g.locked_pick !== undefined ? g.locked_pick
  : g.locked ? {home_prob: g.home_prob, home_margin: g.home_margin, locked_at_utc: null} : null;

function lockFoot(game, shown, saved, model) {
  // The foot of a card, or of the challenger's fold-out (`model` names the challenger there): the forecast
  // saved before tip-off (with its numbers when they differ from the ones drawn above), then, once the game
  // is final, the saved forecast's grade. On the card that line starts with the score, and says "(not locked)"
  // without a saved forecast; the fold-out's names the model instead and doesn't repeat the score.
  // `game` has the teams, status and score.
  const lines = [];
  if (saved) {
    const then = pickText(saved, game.home, game.away);
    const when = saved.locked_at_utc ? `, ${easternTime(saved.locked_at_utc)}` : '';
    // The saved pick never breaks across two lines on a phone.
    const newer = then !== pickText(shown, game.home, game.away)
      ? `: <span class="pick">${esc(then)}</span> · the numbers above are the latest forecast` : '';
    lines.push(`<span class="lock">● ${model ? esc(model) + ' ' : ''}locked before tip-off${esc(when)}${newer}</span>`);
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
  if (!n) { $('games').innerHTML = '<div class="empty">No games on the schedule. Run `nba update` to fetch the latest.</div>'; return; }

  $('games').innerHTML = t.games.map(g => {
    const homeFav = g.home_prob >= 0.5;
    const fav = homeFav ? g.home : g.away;
    const favProb = homeFav ? g.home_prob : 1 - g.home_prob;
    const at = g.neutral ? 'neutral site' : (g.arena ?? '');
    const reasons = g.reasons.map(r => `<span class="${r.points >= 0 ? 'p' : 'n'}">${signed(r.points)} ${esc(r.label)}</span>`).join('');
    const proj = g.proj_home == null ? '—' : `${g.proj_away}–${g.proj_home}`;
    return `<div class="game">
      <div class="gtop"><span>${esc(g.tip_et ?? '')}${at ? ' · ' + esc(at) : ''}</span><span>${gameTag(g, favProb)}</span></div>
      ${teamRow(g.away, 1 - g.home_prob, !homeFav, false, g.elo_home_prob == null ? null : 1 - g.elo_home_prob, g.game_id, 'away', ch)}
      ${teamRow(g.home, g.home_prob, homeFav, !g.neutral, g.elo_home_prob, g.game_id, 'home', ch)}
      <div class="bar"><i class="${homeFav ? 'a' : 'h'}" style="width:${(1 - g.home_prob) * 100}%"></i><i class="${homeFav ? 'h' : 'a'}" style="width:${g.home_prob * 100}%"></i></div>
      <div class="meta"><span>Spread <b>${esc(fav.abbr)} ${minus(g.home_margin)}</b></span><span>Proj <b>${proj}</b></span></div>
      <div class="why">${reasons}</div>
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
    d.querySelector('.chs').textContent = `${fav.abbr} ${best}% · ${minus(g.home_margin)}`
      + (saved ? ' · locked' : '') + (c.provisional ? ' · provisional' : '');
    const reasons = g.reasons.map(r => `<span class="${r.points >= 0 ? 'p' : 'n'}">${signed(r.points)} ${esc(r.label)}</span>`).join('');
    const proj = g.proj_home == null ? '—' : `${g.proj_away}–${g.proj_home}`;
    const lists = injuryLine(main, g.out_away, g.out_home, c.out_label || 'out', false);
    // margin2's forecasts of a day after the next game day move as the days before it are played.
    const provisional = c.provisional ? `<div class="note">${esc(c.provisional_note)}</div>` : '';
    const outNote = lists && c.out_note ? `<div class="note">${esc(c.out_note)}</div>` : '';
    d.querySelector('.chb').innerHTML = `<div class="meta"><span>Spread <b>${esc(fav.abbr)} ${minus(g.home_margin)}</b></span><span>Proj <b>${proj}</b></span></div>
      <div class="why">${reasons}</div>${lists}${outNote}${provisional}${lockFoot(main, g, saved, c.model)}`;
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
  el(svg, 'line', {x1: sx(lo), y1: sy(lo), x2: sx(hi), y2: sy(hi), stroke: '#55657d', 'stroke-dasharray': '4 4', 'stroke-width': 1.5});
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
  const line = (key, color, dash) => el(svg, 'polyline', {points: points.map((p, i) => sx(i) + ',' + sy(p[key])).join(' '), fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-dasharray': dash || ''});
  line('home', '#55657d', '3 4');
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

function renderLog(log) {
  const rows = log.rows || [];
  const other = log.challenger?.model ?? 'margin2';
  $('log-ch').textContent = other;
  const h = log.head_to_head;
  // The switch rule: margin2 replaces margin only by hand, decided on the first 500 shared graded games.
  if (h && h.rule) {
    const extras = [h.pending ? `${h.pending} more pending` : '', h.apart ? `${h.apart} locked in different runs (left out)` : '',
                    h.gone ? `${h.gone} no longer scheduled` : ''].filter(Boolean).map(x => ' · ' + esc(x)).join('');
    const one = h.only_a || h.only_b ? ` · locked by one only: ${h.only_a} ${esc(h.model_a)}, ${h.only_b} ${esc(h.model_b)}` : '';
    const about = h.rule.applies === false ? ''
      : ` (decided on the first ${h.rule.min_games} shared graded games: a lower Brier; main_model is changed by hand)`;
    $('h2h').innerHTML = `<div>${esc(h.line)}${extras}${one}</div>
      <div class="${h.rule.met ? 'ok' : ''}">Switch rule${esc(about)}: ${esc(h.rule.verdict)}</div>`;
  } else $('h2h').innerHTML = '';
  if (!rows.length) {
    $('logrows').innerHTML = '';
    $('lognote').textContent = 'Empty so far. `nba today` and `nba update` save forecasts before tip-off.';
    return;
  }
  $('logrows').innerHTML = rows.map(r => {
    const final = r.status === 'final' ? `${esc(r.away)} ${r.away_pts}–${r.home_pts} ${esc(r.home)}` : '—';
    const res = r.hit == null ? '<span style="color:var(--faint)">pending</span>' : (r.hit ? '<span class="res-w">✓ hit</span>' : '<span class="res-l">✗ miss</span>');
    return `<tr><td>${fmtDate(r.date, {month: 'short', day: 'numeric'})}</td><td class="t">${esc(r.away)} @ ${esc(r.home)}</td>
      <td>${esc(r.pick)}</td><td>${pct(r.prob)}</td><td>${pct(r.challenger_prob)}</td><td>${minus(r.spread)}</td><td>${final}</td><td>${res}</td></tr>`;
  }).join('');
  const s = log.summary, cs = log.challenger?.summary;
  $('lognote').textContent = `${log.model}: ${s.locked} saved · ${s.graded} graded` + (s.graded ? ` · accuracy ${pct(s.accuracy, 1)} · Brier ${num(s.brier)}` : '')
    + (cs ? ` · ${other}: ${cs.locked} saved · ${cs.graded} graded` + (cs.graded ? ` · accuracy ${pct(cs.accuracy, 1)} · Brier ${num(cs.brier)}` : '') : '');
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

function renderCup(cup) {
  if (!cup.available) { $('cup-bracket').innerHTML = '<div class="empty">No NBA Cup this season.</div>'; return; }
  const p = x => Math.round(x * 100) + '%';
  const heat = v => `<span class="heat" style="background:rgba(34,211,238,${(0.06 + v * 0.6).toFixed(2)})">${p(v)}</span>`;
  const match = (a, b, key) => {
    const [w, l] = a[key] >= b[key] ? [a, b] : [b, a];
    return `<div class="match"><div class="w"><span>${esc(w.team)}</span><span>${p(w[key])}</span></div>
            <div><span>${esc(l.team)}</span><span>${p(l[key])}</span></div></div>`;
  };
  if (cup.bracket) {
    const qf = ['East', 'West'].flatMap(c => cup.bracket[c].quarters.map(([a, b]) => match(a, b, 'win_qf'))).join('');
    // Semifinals: the two likeliest finalists from each conference.
    const sf = ['East', 'West'].map(c => {
      const top = cup.contenders.filter(t => t.conference === c).sort((a, b) => b.win_sf - a.win_sf).slice(0, 2);
      return match(top[0], top[1], 'win_sf');
    }).join('');
    const best = cup.contenders[0];
    $('cup-bracket').innerHTML = `<div class="bcol"><h4>QF · DEC 4–5</h4>${qf}</div>
      <div class="bcol"><h4>SF · LIKELIEST FINALISTS</h4>${sf}</div>
      <div class="bcol"><h4>CHAMPION</h4><div class="champ"><div class="s">MOST LIKELY</div>
        <div class="n">${esc(best.name)}</div><div class="s">${p(best.champion)} to win the Cup</div></div></div>`;
  }
  $('cup-odds').innerHTML = cup.contenders.map(t => `<tr><td class="t">${esc(t.team)}</td><td>${p(t.win_qf)}</td>
    <td>${p(t.win_sf)}</td><td>${heat(t.champion)}</td></tr>`).join('');
}

async function loadTonight(date) {
  try {
    const t = await getJSON('/api/tonight' + (date ? '?date=' + date : ''));
    renderTonight(t);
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
  if (tonight.status === 'fulfilled') draw('tonight', () => { renderTonight(tonight.value); loadChallenger(tonight.value.date); });
  if (health.status === 'fulfilled') draw('health', () => renderHealth(health.value));
  if (log.status === 'fulfilled') draw('log', () => renderLog(log.value));
  if (health.status === 'fulfilled' && log.status === 'fulfilled') draw('kpis', () => renderKpis(health.value, log.value));
  if (failed.length) $('subtitle').textContent = 'Some data failed to load: ' + failed.join(', ');
  loadChallengerHealth();
}

const links = [...document.querySelectorAll('nav a[href]')];
const io = new IntersectionObserver(es => es.forEach(e => {
  if (e.isIntersecting) links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id));
}), {rootMargin: '-40% 0px -55% 0px'});
document.querySelectorAll('section').forEach(s => io.observe(s));

load();
setInterval(load, 5 * 60 * 1000);  // refresh every 5 minutes
