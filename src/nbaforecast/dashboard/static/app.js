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

function renderSidebar(status) {
  const fresh = status.fresh ? '<span class="ok">● synced</span>' : '<span class="warn">● stale</span>';
  const peekOk = status.no_peeking.startsWith('pass');
  const peek = status.no_peeking === 'not run yet'
    ? '<span class="warn">run backtest</span>'
    : `<span class="${peekOk ? 'ok' : 'bad'}">${peekOk ? 'pass' : 'FAIL'}</span>`;
  $('sys').innerHTML = `
    <div><span>data</span>${fresh}</div>
    <div><span>last update</span><span>${esc(status.last_update ?? 'never')}</span></div>
    <div><span>last result</span><span>${esc(status.last_game ?? '—')}</span></div>
    <div><span>games stored</span><span>${status.games_final.toLocaleString()}</span></div>
    <div><span>no-peeking</span>${peek}</div>`;
  $('chips').innerHTML = `
    <span class="chip live">Model online</span>
    <span class="chip">${esc(status.model)} model</span>
    <span class="chip">home court +${status.settings.home_court_points} pts</span>`;
}

function renderKpis(health, log) {
  const main = health.summary[health.model], elo = health.summary.elo, s = log.summary, es = log.elo_summary;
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

function teamRow(team, prob, isFav, isHome, eloProb) {
  const b2b = team.b2b ? ' · <span class="b2b">B2B</span>' : '';
  return `<div class="row${isFav ? ' fav' : ''}">
    <div class="team"><div class="abbr">${esc(team.abbr)}</div>
      <div><div class="tn">${esc(team.name)}</div><div class="tr">Elo ${team.elo}${isHome ? ' · home' : ''}${b2b}${eloProb != null ? ' · Elo says ' + Math.round(eloProb * 100) + '%' : ''}</div></div></div>
    <div class="pct">${Math.round(prob * 100)}%</div></div>`;
}

let shownDate = null;

function renderTonight(t) {
  const n = t.games.length;
  const locked = t.games.filter(g => g.locked).length;
  shownDate = t.date;
  $('title').textContent = t.date === t.today ? "Tonight's slate" : (t.date && t.date < t.today ? 'Past slate' : 'Upcoming slate');
  $('day-prev').disabled = !t.prev_date;
  $('day-next').disabled = !t.next_date;
  $('day-prev').onclick = () => t.prev_date && loadTonight(t.prev_date);
  $('day-next').onclick = () => t.next_date && loadTonight(t.next_date);
  $('day-today').onclick = () => loadTonight(null);
  $('subtitle').textContent = t.date
    ? `${fmtDate(t.date, {weekday: 'long', month: 'short', day: 'numeric'})} · ${n} games · results through ${t.data_through ? fmtDate(t.data_through, {month: 'short', day: 'numeric'}) : '—'} · ${locked} locked`
    : 'No games scheduled';
  if (!n) { $('games').innerHTML = '<div class="empty">No games on the schedule. Run `nba update` to fetch the latest.</div>'; return; }

  $('games').innerHTML = t.games.map(g => {
    const homeFav = g.home_prob >= 0.5;
    const fav = homeFav ? g.home : g.away;
    const favProb = homeFav ? g.home_prob : 1 - g.home_prob;
    const at = g.neutral ? 'neutral site' : (g.arena ?? '');
    const reasons = g.reasons.map(r => `<span class="${r.points >= 0 ? 'p' : 'n'}">${signed(r.points)} ${esc(r.label)}</span>`).join('');
    let foot = g.locked ? '<span class="lock">● locked before tip-off</span>' : '';
    if (g.status === 'final') {
      const hit = (g.home_pts > g.away_pts) === homeFav;
      foot = `<span class="final">Final ${esc(g.away.abbr)} ${g.away_pts}–${g.home_pts} ${esc(g.home.abbr)}</span>
              <span class="${hit ? 'res-w' : 'res-l'}">${hit ? '✓ hit' : '✗ miss'}</span>`;
    }
    const proj = g.proj_home == null ? '—' : `${g.proj_away}–${g.proj_home}`;
    return `<div class="game">
      <div class="gtop"><span>${esc(g.tip_et ?? '')}${at ? ' · ' + esc(at) : ''}</span><span>${gameTag(g, favProb)}</span></div>
      ${teamRow(g.away, 1 - g.home_prob, !homeFav, false, g.elo_home_prob == null ? null : 1 - g.elo_home_prob)}
      ${teamRow(g.home, g.home_prob, homeFav, !g.neutral, g.elo_home_prob)}
      <div class="bar"><i class="${homeFav ? 'a' : 'h'}" style="width:${(1 - g.home_prob) * 100}%"></i><i class="${homeFav ? 'h' : 'a'}" style="width:${g.home_prob * 100}%"></i></div>
      <div class="meta"><span>Spread <b>${esc(fav.abbr)} ${minus(g.home_margin)}</b></span><span>Proj <b>${proj}</b></span></div>
      <div class="why">${reasons}</div>
      ${injuryLine(g)}
      ${foot ? `<div class="meta" style="border:0;padding-top:8px">${foot}</div>` : ''}
    </div>`;
  }).join('');
}

function injuryLine(g) {
  // Each missing regular with the points the model says he's worth.
  const list = players => players.map(p => `${esc(p.name)} −${p.points.toFixed(1)}`).join(', ');
  const parts = [];
  if (g.out_away.length) parts.push(`${esc(g.away.abbr)} out: ${list(g.out_away)}`);
  if (g.out_home.length) parts.push(`${esc(g.home.abbr)} out: ${list(g.out_home)}`);
  if (!parts.length && !g.has_report && g.status !== 'final' && !g.tip_passed) parts.push('no injury report yet');
  return parts.map(p => `<div class="inj">⚠ ${p}</div>`).join('');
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
  $('health-seasons').textContent = `validation · ${h.seasons} · ${h.summary[h.model].games.toLocaleString()} games`;
  renderCalibration(h.calibration);
  renderBrier(h.rolling, h.rolling_window);
  const m = h.summary[h.model], e = h.summary.elo, home = h.summary.always_home;
  const ft = h.final_test;
  $('scores').innerHTML = `
    <div class="best">Margin model · validation<b>${pct(m.accuracy, 1)}</b>Brier ${num(m.brier)} · log loss ${num(m.log_loss)}</div>
    <div>Elo · validation<b>${pct(e.accuracy, 1)}</b>Brier ${num(e.brier)} · always home ${pct(home.accuracy, 1)}</div>
    ${ft ? `<div class="final" title="${esc(ft.note)}">Final test · ${esc(ft.seasons.split(' (')[0])}<b>${pct(ft.margin.accuracy, 1)}</b>Brier ${num(ft.margin.brier)} · Elo ${num(ft.elo.brier)} · ${ft.games.toLocaleString()} games, run once</div>`
          : `<div>Always home<b>${pct(home.accuracy, 1)}</b>Brier ${num(home.brier)} · coin flip 0.250</div>`}`;
}

function renderLog(log) {
  const rows = log.rows;
  if (!rows.length) {
    $('logrows').innerHTML = '';
    $('lognote').textContent = 'Empty so far. `nba today` and `nba update` save forecasts before tip-off.';
    return;
  }
  $('logrows').innerHTML = rows.map(r => {
    const final = r.status === 'final' ? `${esc(r.away)} ${r.away_pts}–${r.home_pts} ${esc(r.home)}` : '—';
    const res = r.hit == null ? '<span style="color:var(--faint)">pending</span>' : (r.hit ? '<span class="res-w">✓ hit</span>' : '<span class="res-l">✗ miss</span>');
    return `<tr><td>${fmtDate(r.date, {month: 'short', day: 'numeric'})}</td><td class="t">${esc(r.away)} @ ${esc(r.home)}</td>
      <td>${esc(r.pick)}</td><td>${pct(r.prob)}</td><td>${minus(r.spread)}</td><td>${final}</td><td>${res}</td></tr>`;
  }).join('');
  const s = log.summary;
  $('lognote').textContent = `${s.locked} saved · ${s.graded} graded` + (s.graded ? ` · accuracy ${pct(s.accuracy, 1)} · Brier ${num(s.brier)}` : '');
}

function renderPlayoffs(po) {
  const heat = v => {
    const label = v == null ? '—' : v > 0 && v < 0.005 ? '<1%' : Math.round(v * 100) + '%';
    const alpha = v == null ? 0 : (0.04 + v * 0.42).toFixed(2);
    return `<span class="heat" style="background:rgba(34,211,238,${alpha})">${label}</span>`;
  };
  for (const conf of ['East', 'West']) {
    const rows = po.teams.filter(t => t.conference === conf)
      .sort((a, b) => b.title - a.title || b.make_playoffs - a.make_playoffs || b.wins - a.wins);
    $('po-' + conf).innerHTML = rows.map(t => `<tr title="${esc(t.name)}: ${t.wins_low}–${t.wins_high} wins in 80% of seasons">
      <td class="t">${esc(t.team)}</td><td>${Math.round(t.wins)}–${82 - Math.round(t.wins)}</td>
      <td>${heat(t.make_playoffs)}</td><td>${heat(t.second_round)}</td><td>${heat(t.conf_finals)}</td>
      <td>${heat(t.finals)}</td><td>${heat(t.title)}</td></tr>`).join('');
  }
  $('po-note').textContent = `${po.sims.toLocaleString()} simulated seasons · from ${po.games_played} games played`;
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
    renderTonight(await getJSON('/api/tonight' + (date ? '?date=' + date : '')));
  } catch (err) {
    $('subtitle').textContent = 'Could not load that day: ' + err.message;
  }
}

async function load() {
  // Each section draws on its own, so one failing endpoint doesn't blank the page.
  const tonightUrl = '/api/tonight' + (shownDate ? '?date=' + shownDate : '');
  const [status, tonight, health, log, po, cup] = await Promise.allSettled(
    ['/api/status', tonightUrl, '/api/health', '/api/log', '/api/playoffs', '/api/cup'].map(getJSON));
  const failed = [status, tonight, health, log, po, cup].filter(r => r.status === 'rejected');
  if (cup.status === 'fulfilled') renderCup(cup.value);
  if (po.status === 'fulfilled') renderPlayoffs(po.value);
  if (status.status === 'fulfilled') renderSidebar(status.value);
  if (tonight.status === 'fulfilled') renderTonight(tonight.value);
  if (health.status === 'fulfilled') renderHealth(health.value);
  if (log.status === 'fulfilled') renderLog(log.value);
  if (health.status === 'fulfilled' && log.status === 'fulfilled') renderKpis(health.value, log.value);
  if (failed.length) $('subtitle').textContent = 'Some data failed to load: ' + failed.map(r => r.reason.message).join(', ');
}

const links = [...document.querySelectorAll('nav a[href]')];
const io = new IntersectionObserver(es => es.forEach(e => {
  if (e.isIntersecting) links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id));
}), {rootMargin: '-40% 0px -55% 0px'});
document.querySelectorAll('section').forEach(s => io.observe(s));

load();
setInterval(load, 5 * 60 * 1000);  // refresh every 5 minutes
