'use strict';
/* Stock Engine Pro V3 - Command Center (READ-ONLY). Vanilla JS, no build step, no CDN. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const state = {
  lang: localStorage.getItem('sep_lang') || 'hybrid',
  tab: 'radar', band: 'ALL', lastUpdate: 0, connected: false, authRequired: false, lastClosedN: null,
  journal: { lane: 'daytrade_operational', grade: 'ALL', q: '', offset: 0, limit: 50 },
};
const COLORS = { green: '#3fd97f', yellow: '#f2c94c', red: '#ff5c6c', blue: '#6c8cff', muted: '#8a8aa0', border: '#252538', amber: '#f2a63c', text: '#e8e8ee' };
const LANE_LABELS = {
  daytrade_operational: 'Daytrade (Sample A)', validation_operational: 'Validation - operational',
  validation_sample_b: 'Validation (Sample B, counterfactual)', swing: 'Swing (sub-account)',
};

/* ---------- formatting & language helpers ---------- */
const num = (x, d = 2) => (x === null || x === undefined || Number.isNaN(Number(x)) ? 'n/a' : Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }));
const money = (x, sign = false) => (x === null || x === undefined ? 'n/a' : `${Number(x) < 0 ? '-' : (sign ? '+' : '')}$${num(Math.abs(Number(x)))}`);
const pnlCls = (x) => (Number(x) > 0 ? 'green' : Number(x) < 0 ? 'red' : 'muted');
function ageStr(s) {
  if (s === null || s === undefined) return 'n/a';
  if (s < 90) return `${Math.round(s)}s`; if (s < 5400) return `${Math.round(s / 60)}m`;
  if (s < 172800) return `${(s / 3600).toFixed(1)}h`; return `${Math.round(s / 86400)}d`;
}
const ageBadge = (s, limit) => `<span class="badge ${s === null || s > limit ? 'stale' : ''}" title="data age">${s === null || s > limit ? '&#9201; ' : ''}${ageStr(s)}</span>`;
const hint = (mm) => (state.lang === 'hybrid' && mm ? `<div class="hint">${esc(mm)}</div>` : '');
const note = (en, mm) => esc(en) + (state.lang === 'hybrid' && mm ? ` <span class="muted">- ${esc(mm)}</span>` : '');
const skeleton = (n = 3) => Array.from({ length: n }, () => '<div class="skeleton"></div>').join('');
const empty = (en, mm) => `<div class="empty">${esc(en)}${hint(mm)}</div>`;
const errBox = (m) => `<div class="err">Failed to load: ${esc(m)}${hint('ဒေတာ မရနိုင်ပါ - connection သို့ server ကို စစ်ပါ')}</div>`;
const badge = (txt, cls) => `<span class="badge ${esc(cls || txt)}">${esc(txt)}</span>`;
const whyChips = (factors) => (factors && factors.length)
  ? `<div class="row" style="margin-top:6px;gap:4px">${factors.map((f) => `<span class="badge ${esc(f.status)}" title="Why? factor">${esc(f.name)} ${esc(f.value)}</span>`).join('')}</div>`
  : '';
const pfTxt = (x) => (x === null || x === undefined ? 'n/a' : num(x));

/* ---------- API ---------- */
async function api(path) {
  const res = await fetch(path, { credentials: 'same-origin', cache: 'no-store' });
  if (res.status === 401) { showLogin(); throw new Error('Passcode required'); }
  let body = null;
  try { body = await res.json(); } catch (e) { /* non-json */ }
  if (!res.ok) throw new Error((body && (body.error || body.detail)) || `HTTP ${res.status}`);
  return body;
}

/* ---------- canvas charts (hand drawn) ---------- */
function setupCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth || 300, h = c.clientHeight || 160;
  c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  g.font = '11px system-ui, sans-serif';
  return { g, w, h };
}
function lineChart(c, ys, base) {
  const { g, w, h } = setupCanvas(c);
  if (!ys.length) { g.fillStyle = COLORS.muted; g.fillText('no data', 10, 20); return; }
  const all = base !== null && base !== undefined ? ys.concat([base]) : ys;
  let lo = Math.min(...all), hi = Math.max(...all); if (hi === lo) { hi += 1; lo -= 1; }
  const pad = 24, X = (i) => pad + (i / Math.max(1, ys.length - 1)) * (w - pad - 8), Y = (v) => h - 16 - ((v - lo) / (hi - lo)) * (h - 30);
  g.strokeStyle = COLORS.border; g.lineWidth = 1; g.beginPath(); g.moveTo(pad, 8); g.lineTo(pad, h - 16); g.lineTo(w - 4, h - 16); g.stroke();
  if (base !== null && base !== undefined) { g.setLineDash([4, 4]); g.strokeStyle = COLORS.muted; g.beginPath(); g.moveTo(pad, Y(base)); g.lineTo(w - 4, Y(base)); g.stroke(); g.setLineDash([]); }
  const up = ys[ys.length - 1] >= (base ?? ys[0]);
  g.strokeStyle = up ? COLORS.green : COLORS.red; g.lineWidth = 2; g.beginPath();
  ys.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v)))); g.stroke();
  g.fillStyle = COLORS.muted; g.fillText(num(hi, 0), 2, 14); g.fillText(num(lo, 0), 2, h - 18);
}
function levelChart(c, levels) {
  const { g, w, h } = setupCanvas(c);
  const vals = levels.filter((l) => l.val).map((l) => l.val);
  if (vals.length < 2) { g.fillStyle = COLORS.muted; g.fillText('not enough levels', 8, 18); return; }
  let lo = Math.min(...vals), hi = Math.max(...vals); const span = (hi - lo) || 1; lo -= span * 0.15; hi += span * 0.15;
  const Y = (v) => h - 8 - ((v - lo) / (hi - lo)) * (h - 16);
  levels.forEach((l) => {
    if (!l.val) return; g.strokeStyle = l.color; g.lineWidth = 2; g.setLineDash(l.dash ? [5, 4] : []);
    g.beginPath(); g.moveTo(70, Y(l.val)); g.lineTo(w - 6, Y(l.val)); g.stroke(); g.setLineDash([]);
    g.fillStyle = l.color; g.fillText(`${l.label} ${num(l.val)}`, 4, Math.min(h - 3, Math.max(11, Y(l.val) + 4)));
  });
}
function barChart(c, items) {
  const { g, w, h } = setupCanvas(c);
  if (!items.length) return;
  const bw = (w - 40) / items.length;
  g.strokeStyle = COLORS.muted; g.setLineDash([4, 4]); const y40 = h - 20 - (40 / 100) * (h - 36);
  g.beginPath(); g.moveTo(30, y40); g.lineTo(w - 4, y40); g.stroke(); g.setLineDash([]); g.fillStyle = COLORS.muted; g.fillText('40%', 2, y40 + 4);
  items.forEach((it, i) => {
    const x = 34 + i * bw, bh = (Math.min(100, it.v) / 100) * (h - 36);
    g.fillStyle = it.trusted ? COLORS.blue : 'rgba(108,140,255,.28)'; g.fillRect(x, h - 20 - bh, bw - 8, bh);
    g.fillStyle = COLORS.text; g.fillText(`${it.v.toFixed(0)}%`, x, h - 24 - bh);
    g.fillStyle = COLORS.muted; g.fillText(it.label, x, h - 6); g.fillText(`n=${it.n}`, x, h - 36 - bh);
  });
}
function afterPaint(fn) { requestAnimationFrame(() => requestAnimationFrame(fn)); }

/* ---------- tab plumbing ---------- */
const loaders = {
  radar: loadRadar,
  charts: (silent) => (window.ChartsTerminal ? window.ChartsTerminal.load(silent) : Promise.resolve()),
  check: loadCheck,
  positions: loadPositions,
  coach: loadCoach,
  journal: loadJournal,
  stats: loadStats,
};
function showTab(tab, silent) {
  state.tab = tab; history.replaceState(null, '', `#${tab}`);
  document.body.classList.toggle('charts-wide', tab === 'charts');
  $$('#nav button').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  $$('.tab').forEach((t) => t.classList.toggle('active', t.id === `tab-${tab}`));
  loaders[tab](silent);
}
window.showTab = showTab;
const setLoading = (el) => { el.innerHTML = skeleton(); };

/* ---------- RADAR ---------- */
async function loadRadar(silent) {
  const el = $('#tab-radar'); if (!silent) setLoading(el);
  try {
    const d = await api('/api/radar'); const r = d.radar;
    const items = r.items.filter((i) => state.band === 'ALL' || i.band === state.band);
    const chips = ['ALL', 'GREEN', 'YELLOW', 'RED', 'SKIP'].map((b) => `<span class="chip ${state.band === b ? 'on' : ''}" data-band="${b}">${b}${b === 'ALL' ? '' : ` ${r.counts[b] || 0}`}</span>`).join('');
    let html = `<h2>Radar ${ageBadge(r.age_s, 86400)}</h2><div class="row" style="margin-bottom:10px">${chips}</div>
      <div class="hint" style="margin-bottom:8px">${note(r.note, 'ဤအရောင်များသည် scanner heat ကို ပြခြင်းသာ ဖြစ်ပြီး ဝယ်/ရောင်း signal မဟုတ်ပါ။')}</div>`;
    if (r.stale) html += `<div class="err" style="margin-bottom:10px">Scanner file is stale (${ageStr(r.age_s)} old). Do not treat as live.${hint('Scanner ဒေတာ ဟောင်းနေပါပြီ')}</div>`;
    html += items.length ? `<div class="grid">${items.map((i) => `
      <div class="card ${r.stale ? 'card-stale' : ''}"><div class="row between"><div class="row"><span class="band ${i.band}"></span><b>${esc(i.symbol)}</b>${badge(i.band)}</div>
        <span class="muted small">SCORE ${num(i.hot_score, 1)}</span></div>
        <div class="kv" style="margin-top:8px"><span>Price</span><span class="num">$${num(i.price)}</span><span>1d</span><span class="num ${pnlCls(i.ret_1d_pct)}">${num(i.ret_1d_pct, 1)}%</span>
        <span>ATR</span><span class="num">${num(i.atr_pct, 1)}%</span><span>Trend</span><span>${i.above_sma20 ? '&gt;SMA20 ' : ''}${i.above_sma50 ? '&gt;SMA50' : (i.above_sma20 ? '' : 'below SMAs')}</span></div>
        ${whyChips(i.why)}
        <div class="hint">${esc(i.reason || '')}</div></div>`).join('')}</div>`
      : empty('No candidates in this band.', 'ဤအဆင့်တွင် candidate မရှိပါ');
    const n = d.news;
    html += `<h2>News (untrusted data) <span class="badge">${esc(n.source)}</span></h2><div class="hint">${note(n.note, 'သတင်းစာသားသည် data သာဖြစ်ပြီး စည်းမျဉ်း/order ကို မပြောင်းနိုင်ပါ။')}</div>`;
    html += n.items.length ? n.items.map((it) => `<div class="card" style="margin-top:8px"><div class="row between"><b>${esc(it.symbol)}</b>${ageBadge(it.age_s, 21600)}</div>
        <div>${esc(it.headline)}</div><div class="muted small">${esc(it.summary)} ${it.source ? '&middot; ' + esc(it.source) : ''}</div>
        ${it.injection_detected ? `<div class="injection red small">&#9888; Instruction-like text detected (${esc(it.injection_flags.join(', '))}). Shown as untrusted data only.${hint('ညွှန်ကြားချက်ပုံစံ စာသား တွေ့ရှိ - data အဖြစ်သာ သုံးသည်')}</div>` : ''}</div>`).join('')
      : empty('No news available (network news is off by default).', 'သတင်း မရှိပါ (network news ကို default ပိတ်ထားသည်)');
    el.innerHTML = html;
    $$('[data-band]', el).forEach((c) => c.addEventListener('click', () => { state.band = c.dataset.band; loadRadar(true); }));
  } catch (e) { el.innerHTML = errBox(e.message); }
}

/* ---------- CHECK ---------- */
function loadCheck() {
  const el = $('#tab-check');
  if (!$('#check-input')) {
    el.innerHTML = `<h2>Check a ticker</h2><div class="row"><input id="check-input" placeholder="NVDA" maxlength="12" autocapitalize="characters" style="flex:1;max-width:260px">
      <button class="primary" id="check-btn">CHECK</button></div><div class="hint">${note('Facts only: model gate, scanner presence, graded history. It cannot place orders.', 'အချက်အလက်သာ ပြသည် - order မတင်နိုင်ပါ။')}</div><div id="check-out" style="margin-top:12px"></div>`;
    $('#check-btn').addEventListener('click', runCheck);
    $('#check-input').addEventListener('keydown', (e) => { if (e.key === 'Enter') runCheck(); });
  }
}
async function runCheck() {
  const out = $('#check-out'); const sym = $('#check-input').value.trim(); if (!sym) return;
  out.innerHTML = skeleton(2);
  try {
    const c = (await api(`/api/check?symbol=${encodeURIComponent(sym)}`)).card;
    const mg = c.model_gate || {}, sc = c.scanner || {}, rs = c.swing_risk_store;
    const hist = Object.entries(c.history || {}).filter(([, h]) => h && h.n !== undefined).map(([lane, h]) => `
      <div class="card"><h3>${esc(LANE_LABELS[lane] || lane)}</h3><div class="kv"><span>Trades</span><span>${h.n}</span><span>P&amp;L</span><span class="num ${pnlCls(h.total_pnl)}">${money(h.total_pnl, true)}</span>
      <span>Win rate</span><span>${h.win_rate_pct === null ? 'n/a' : h.win_rate_pct + '%'}</span><span>BASE RATE</span><span>${badge(h.base_rate_trust === 'ok' ? 'PASS' : 'WARN')} ${esc(h.base_rate_trust)}</span></div>
      ${(h.last || []).map((t) => `<div class="small muted">${esc(t.ts)} ${money(t.pnl, true)} ${esc(t.plan)}/${esc(t.exec)} ${esc(t.exit)}</div>`).join('')}</div>`).join('');
    out.innerHTML = `<div class="grid">
      <div class="card"><h3>${esc(c.symbol)} - Swing model gate</h3>${badge(mg.ok ? 'PASS' : 'WARN')} <b>${esc(mg.status)}</b><div class="muted small">${esc(mg.reason)}</div>
        <div class="hint">${esc(mg.applies_to || '')}${hint('Daytrade သည် rule-based ဖြစ်၍ ဤ model gate မသက်ဆိုင်ပါ')}</div></div>
      <div class="card"><h3>Scanner &amp; Why? breakdown</h3>${sc.present ? `<div class="row"><span class="band ${esc(sc.item.band)}"></span>${badge(sc.item.band)} SCORE ${num(sc.item.hot_score, 1)} $${num(sc.item.price)}</div>${ageBadge(sc.age_s, 86400)}` : '<span class="muted">Not in latest hot list</span>'}${whyChips(c.why)}</div>
      <div class="card"><h3>Swing risk store</h3>${rs ? `<div class="kv"><span>Shares</span><span>${num(rs.shares, 0)}</span><span>Entry</span><span>$${num(rs.entry)}</span><span>STOP</span><span class="red">$${num(rs.stop)}</span></div><div class="hint">not broker-verified</div>` : '<span class="muted">No entry for this ticker</span>'}</div>
      ${hist}</div><div class="hint" style="margin-top:8px">${esc(c.note || '')}</div>`;
  } catch (e) { out.innerHTML = errBox(e.message); }
}

/* ---------- POSITIONS ---------- */
async function loadPositions(silent) {
  const el = $('#tab-positions'); if (!silent) setLoading(el);
  try {
    const d = await api('/api/positions'); const charts = [];
    const lane = (title, grp) => {
      const items = grp.items || [];
      return `<h2>${title} <span class="muted">${esc(grp.account_id)}</span></h2>` + (items.length ? `<div class="grid wide">${items.map((p, idx) => {
        const id = `lv-${title[0]}-${idx}`; charts.push([id, p]);
        return `<div class="card ${p.stale_border ? 'card-stale' : ''}"><div class="row between"><div class="row"><b>${esc(p.symbol)}</b>${badge(p.side || 'LONG', 'PASS')}<span class="muted">${num(p.shares, 0)} sh</span></div>${ageBadge(p.age_s, 30)}</div>
          <div class="kv" style="margin-top:6px"><span>Entry</span><span class="num">$${num(p.entry)}</span><span>Mark</span><span class="num">${p.mark_price ? '$' + num(p.mark_price) : 'n/a'}${p.unrealized_pnl != null ? ` (<span class="${pnlCls(p.unrealized_pnl)}">${money(p.unrealized_pnl, true)}</span>)` : ''}</span>
          <span>STOP</span><span class="num red">$${num(p.stop)}${p.dist_to_stop_pct != null ? ` (-${num(p.dist_to_stop_pct, 1)}%)` : ''}</span>
          <span>TP</span><span class="num blue">${p.tp ? '$' + num(p.tp) : 'n/a'}${p.dist_to_tp_pct != null ? ` (+${num(p.dist_to_tp_pct, 1)}%)` : ''}</span>
          <span>Trail</span><span class="num">${p.trail ? '$' + num(p.trail) : 'n/a'}</span></div>
          <canvas id="${id}" class="short"></canvas><div class="hint">${esc(p.source)}</div></div>`;
      }).join('')}</div>` : empty('Flat - no active lines.', 'လက်ရှိ position မရှိပါ'));
    };
    el.innerHTML = `<div class="hint">${note(d.note, 'ဈေးနှုန်းကို broker မှ တိုက်ရိုက်မဖတ်ပါ - live snapshot / state ဖိုင်များမှသာ။ ၃၀ စက္ကန့်ကျော်လျှင် အနားကွပ်လိမ္မော်ရောင် ပြောင်းသည်။')}</div>
      ${lane('DAYTRADE', d.daytrade)}${lane('SWING', d.swing)}`;
    afterPaint(() => charts.forEach(([id, p]) => { const c = document.getElementById(id); if (c) levelChart(c, [
      { label: 'ENTRY', val: p.entry, color: COLORS.muted }, { label: 'MARK', val: p.mark_price, color: COLORS.green },
      { label: 'STOP', val: p.stop, color: COLORS.red },
      { label: 'TP', val: p.tp, color: COLORS.blue }, { label: 'TRAIL', val: p.trail && p.trail !== p.stop ? p.trail : null, color: COLORS.blue, dash: true }]); }));
  } catch (e) { el.innerHTML = errBox(e.message); }
}

/* ---------- COACH ---------- */
async function loadCoach(silent) {
  const el = $('#tab-coach'); if (!silent) setLoading(el);
  try {
    const d = await api('/api/coach'); const pf = d.preflight || {}, ev = d.event_guard || {}, room = d.daily_loss_room || {}, ex = d.execution_cleanliness || {};
    const lf = d.lunch_filter || {}, cd = d.streak_cooldown || {};
    const used = room.limit ? Math.min(100, Math.max(0, ((room.limit - (room.room ?? room.limit)) / room.limit) * 100)) : 0;
    const cdBadge = cd.blocked ? badge('COOLDOWN', 'FAIL') : (cd.shadow_triggered ? badge('SHADOW', 'WARN') : badge('CLEAR', 'PASS'));
    el.innerHTML = `<h2>Pre-flight ${ageBadge(pf.age_s, 21600)} ${badge(pf.decision || 'n/a', pf.decision === 'GO' ? 'PASS' : 'WARN')}</h2>
      <div class="card"><div class="scroll-x"><table><tr><th>Gate</th><th>Category</th><th>Status</th><th>Message</th></tr>
      ${(pf.gates || []).map((g) => `<tr><td>${esc(g.name)}</td><td>${esc(g.category)}</td><td>${badge(g.status || (g.passed ? 'PASS' : 'FAIL'))}</td><td class="muted" style="white-space:normal">${esc(g.message)}</td></tr>`).join('') || '<tr><td colspan="4" class="muted">No report</td></tr>'}</table></div>
      <div class="hint">${note('Mode: ' + (pf.mode || 'n/a') + (pf.mode === 'daytrade' ? ' (Swing ML gate is N/A for daytrade)' : ''), 'Daytrade mode တွင် Swing ML gate သည် N/A ဖြစ်သည်')}</div></div>
      <div class="grid" style="margin-top:12px">
        <div class="card"><h3>Event Guard</h3><div class="row">${badge(ev.block_entries ? 'FAIL' : 'PASS')} <b>${esc(ev.tag)}</b></div><div class="muted small">size x${num(ev.throttle ?? 1)} ${ev.block_entries ? '- NEW ENTRIES BLOCKED' : ''}</div></div>
        <div class="card"><h3>Midday Lunch Filter</h3><div class="row">${badge(lf.active ? 'ACTIVE' : 'CLEAR', lf.active ? 'WARN' : 'PASS')} <b>${esc(lf.window || '11:30-14:00 ET')}</b></div><div class="muted small">Now ${esc(lf.et_time || 'n/a')} &middot; Score &ge; ${esc(lf.threshold ?? 60)} frozen</div>${hint('နေ့လယ် Lunch Chop ကာလတွင် Score < 60 setup များကို ပိတ်ထားသည်')}</div>
        <div class="card"><h3>Streak Cooldown</h3><div class="row">${cdBadge} <b>${esc(cd.losses_trigger ?? 2)}L &rarr; ${esc(cd.minutes ?? 30)}m</b></div><div class="muted small">${cd.enabled ? 'ENFORCED' : 'SHADOW (flag OFF)'} &middot; ${esc(cd.reason || 'CLEAR')}</div>${hint('ဆက်တိုက်ရှုံးလျှင် ၃၀ မိနစ် အနားယူမည့် guard')}</div>
        <div class="card"><h3>Daily loss room</h3><div class="row between"><span class="num ${pnlCls(room.day_pnl)}">${money(room.day_pnl, true)}</span><span class="muted small">limit ${money(room.limit)}</span></div>
          <div class="bar ${used > 80 ? 'red' : used > 50 ? 'yellow' : 'green'}" style="margin:8px 0"><i style="width:${used}%"></i></div><div class="small">Room left: <b class="num">${money(room.room)}</b></div>${hint('ယနေ့ ဆုံးရှုံးခွင့် ကျန်ငွေ')}</div>
        <div class="card"><h3>Execution cleanliness</h3><div class="num" style="font-size:26px">${ex.e1_pct === null ? 'n/a' : num(ex.e1_pct, 1) + '%'}</div><div class="muted small">E1 trades of n=${ex.n} (${esc(ex.source)})</div></div>
        <div class="card"><h3>Sub-accounts</h3>${['daytrade', 'swing'].map((k) => { const a = (d.accounts || {})[k] || {}; return `<div class="kv" style="margin-bottom:6px"><span>${k.toUpperCase()}</span><span>${esc(a.account_id)}</span><span>SOD equity</span><span class="num">${a.available ? money(a.start_of_day_equity) : 'n/a'}</span><span>Baseline</span><span>${esc(a.baseline_status || 'n/a')}</span><span>Latch</span><span>${esc(a.latch || 'n/a')} ${a.suspended ? badge('SUSPENDED', 'FAIL') : ''}</span></div>`; }).join('')}</div>
      </div>
      <h2>Wave 2 flags (read-only)</h2><div class="card row">${Object.entries(d.wave2_flags || {}).map(([k, v]) => `<span class="pill ${v ? 'ro' : ''}">${esc(k)} <b>${v === null ? 'n/a' : v ? 'ON' : 'OFF'}</b></span>`).join('')}</div>
      <h2>Policy</h2><div class="card">${(d.policy || []).map((p) => `<div class="row between" style="padding:6px 0;border-bottom:1px solid var(--border)"><span>${esc(p.item)}<div class="hint">${esc(p.note)}</div></span>${badge(p.state, 'WARN')}</div>`).join('')}</div>`;
  } catch (e) { el.innerHTML = errBox(e.message); }
}

/* ---------- JOURNAL ---------- */
async function loadJournal(silent) {
  const el = $('#tab-journal'); const j = state.journal; if (!silent) setLoading(el);
  try {
    const qs = `lane=${encodeURIComponent(j.lane)}&grade=${encodeURIComponent(j.grade)}&q=${encodeURIComponent(j.q)}`;
    const d = await api(`/api/journal?${qs}&limit=${j.limit}&offset=${j.offset}`);
    const opts = (obj, cur) => Object.entries(obj).map(([k, v]) => `<option value="${esc(k)}" ${k === cur ? 'selected' : ''}>${esc(v)}</option>`).join('');
    const grades = Object.fromEntries(['ALL', 'A', 'B', 'C', 'D', 'F', 'E1', 'E2', 'E3'].map((g) => [g, g === 'ALL' ? 'All grades' : g]));
    el.innerHTML = `<h2>Journal</h2><div class="row" style="margin-bottom:8px"><select id="j-lane">${opts(LANE_LABELS, j.lane)}</select><select id="j-grade">${opts(grades, j.grade)}</select>
      <input id="j-q" placeholder="symbol / strategy" value="${esc(j.q)}" style="max-width:200px"><a class="btn" href="/api/journal/export.csv?${qs}" download>CSV</a></div>
      <div class="hint">${note('PLAN GRADE (A-F) judges the plan, EXEC GRADE (E1-E3) judges the execution. Sample A and Sample B are never mixed.', 'PLAN GRADE က plan ကို၊ EXEC GRADE က execution ကို အဆင့်သတ်မှတ်သည်။ Sample A/B ကို မရောပါ။')}</div>
      ${d.rows.length ? `<div class="card scroll-x" style="margin-top:8px"><table><tr><th>ICT time</th><th>Symbol</th><th>Strategy</th><th class="num">Plan (Ent/Stop/TP)</th><th class="num">Actual Exit</th><th>Reason</th><th class="num">P&amp;L</th><th class="num">R</th><th class="num">Gap $</th><th>PLAN</th><th>EXEC</th></tr>
      ${d.rows.map((r) => `<tr><td>${esc(r.ict_time.slice(0, 16))}</td><td><b>${esc(r.symbol)}</b></td><td>${esc(r.strategy)}</td>
        <td class="num muted">${r.entry_price ? '$' + num(r.entry_price) : '-'} / ${r.stop_price ? '$' + num(r.stop_price) : '-'} / ${r.target_price ? '$' + num(r.target_price) : '-'}</td>
        <td class="num">${r.exit_price ? '$' + num(r.exit_price) : '-'}</td><td class="muted">${esc(r.exit_reason)}</td><td class="num ${pnlCls(r.pnl)}">${money(r.pnl, true)}</td>
        <td class="num">${r.r_multiple === null ? 'n/a' : num(r.r_multiple)}</td><td class="num">${r.gap_past_stop_usd ? num(r.gap_past_stop_usd) : '-'}</td><td>${badge(r.plan_grade)}</td><td>${badge(r.exec_grade)}</td></tr>`).join('')}</table></div>
      <div class="row between" style="margin-top:10px"><span class="muted small">${d.offset + 1}-${Math.min(d.offset + j.limit, d.total)} of ${d.total}</span>
        <span class="row"><button id="j-prev" ${j.offset === 0 ? 'disabled' : ''}>Prev</button><button id="j-next" ${j.offset + j.limit >= d.total ? 'disabled' : ''}>Next</button></span></div>`
      : empty('No closed trades match.', 'ကိုက်ညီသော trade မရှိပါ')}`;
    const reload = () => { j.offset = 0; loadJournal(true); };
    $('#j-lane').addEventListener('change', (e) => { j.lane = e.target.value; reload(); });
    $('#j-grade').addEventListener('change', (e) => { j.grade = e.target.value; reload(); });
    $('#j-q').addEventListener('keydown', (e) => { if (e.key === 'Enter') { j.q = e.target.value.trim(); reload(); } });
    const p = $('#j-prev'), n = $('#j-next');
    if (p) p.addEventListener('click', () => { j.offset = Math.max(0, j.offset - j.limit); loadJournal(true); });
    if (n) n.addEventListener('click', () => { j.offset += j.limit; loadJournal(true); });
  } catch (e) { el.innerHTML = errBox(e.message); }
}

/* ---------- STATS + ACCOUNT ---------- */
async function loadStats(silent) {
  const el = $('#tab-stats'); if (!silent) setLoading(el);
  try {
    const d = await api('/api/stats'); const dt = d.lanes.daytrade_operational, g = d.gates, ec = d.equity_curve, cal = d.calibration;
    const gateCard = (k) => { const x = g[k]; return `<div class="card"><div class="row between"><span class="muted small">${esc(x.label)}</span>${badge(x.pass ? 'PASS' : 'FAIL')}</div><div class="num" style="font-size:20px;margin-top:4px">${esc(x.value)}</div>${x.progress !== undefined ? `<div class="bar" style="margin-top:6px"><i style="width:${Math.round(x.progress * 100)}%"></i></div>` : ''}</div>`; };
    const sumRow = (k) => { const s = d.lanes[k].summary; return `<tr><td>${esc(LANE_LABELS[k])}</td><td class="num">${s.n}</td><td class="num">${num(s.win_rate_pct, 1)}%</td><td class="num">${pfTxt(s.profit_factor)}</td><td class="num ${pnlCls(s.total_pnl)}">${money(s.total_pnl, true)}</td><td class="num">${money(s.avg_win)}</td><td class="num">${money(s.avg_loss)}</td><td>${badge(s.base_rate_trust === 'ok' ? 'PASS' : 'WARN')} ${s.base_rate_trust === 'ok' ? '' : 'too few to trust'}</td></tr>`; };
    const mx = dt.plan_matrix; const q = (k, t) => `<div class="card"><div class="muted small">${t}</div><div class="num" style="font-size:20px">n=${mx[k].n}</div><div class="num ${pnlCls(mx[k].total_pnl)}">${money(mx[k].total_pnl, true)}</div></div>`;
    const leaks = (lane) => (d.lanes[lane].top_leaks.top3 || []).map((l, i) => `<div class="card" style="margin-bottom:8px"><div class="row between"><b>${i + 1}. ${esc(l.label_en)}</b><span class="num red">${money(l.total_pnl, true)}</span></div>
        <div class="muted small">n=${l.n} &middot; ${num(l.share_of_gross_loss_pct, 1)}% of gross loss &middot; stop-gap overshoot ${money(l.gap_overshoot_usd)}</div>${hint(l.label_mm)}</div>`).join('') || empty('No negative leak bucket.', 'အရှုံး ယိုစိမ့်မှု မတွေ့ပါ');
    const one = dt.top_leaks.the_one_thing; const pm = dt.post_mortems;
    const cur = cal.confidence_threshold_curve || [];
    el.innerHTML = `<h2>Promotion gates (Phase C)</h2><div class="grid">${['gate1_sample', 'gate1b_diversity', 'gate2_pf', 'gate3_dd'].map(gateCard).join('')}</div>
      <div class="hint">${note(g.all_pass ? 'All hard gates pass.' : 'Real-money trading stays BLOCKED until every hard gate passes.', 'Gate အားလုံး မအောင်မချင်း real-money ကို ပိတ်ထားသည်')}</div>
      <h2>Equity curve - Daytrade Sample A (closed trades, base ${money(ec.capital)})</h2><div class="card"><canvas id="eq-chart"></canvas><div class="row between small muted"><span>Final ${money(ec.final_equity)}</span><span>Max DD ${num(ec.max_dd_pct, 2)}% (${money(ec.max_dd_usd)})</span></div></div>
      <h2>Lanes (never mixed)</h2><div class="card scroll-x"><table><tr><th>Lane</th><th class="num">n</th><th class="num">Win%</th><th class="num">PF</th><th class="num">P&amp;L</th><th class="num">Avg win</th><th class="num">Avg loss</th><th>BASE RATE</th></tr>
        ${['daytrade_operational', 'swing', 'validation_sample_b', 'validation_operational'].map(sumRow).join('')}</table></div>
      <h2>PLAN x EXEC (Daytrade Sample A)</h2><div class="grid">${q('good_plan_good_exec', 'good plan + good exec')}${q('good_plan_bad_exec', 'good plan + bad exec')}${q('bad_plan_good_exec', 'bad plan + good exec')}${q('bad_plan_bad_exec', 'bad plan + bad exec')}</div>
      <h2>TOP 3 LEAKS in $ - Daytrade</h2>${leaks('daytrade_operational')}
      ${one ? `<div class="card" style="border-color:var(--blue)"><b>THE ONE THING</b> <span class="badge">suggest-only</span><div>${esc(one.suggestion_en)}</div>${hint(one.suggestion_mm)}</div>` : ''}
      <div class="hint">${note('Buckets overlap - do not add them up.', 'Bucket များ ထပ်နေနိုင်သဖြင့် ပေါင်းမတွက်ပါနှင့်။')}</div>
      <h2>TOP 3 LEAKS in $ - Swing</h2>${leaks('swing')}
      <h2>Post-mortem</h2><div class="card"><div class="row"><span class="badge">&le; -2R trades: ${pm.trade_level_total}</span><span class="badge">days &le; -$${pm.daily_loss_limit}: ${pm.day_level_total}</span></div>
        ${(pm.trade_level_top10 || []).slice(0, 5).map((r) => `<div class="small" style="padding-top:6px">${esc(r.timestamp.slice(0, 10))} <b>${esc(r.symbol)}</b> ${esc(r.strategy)} <span class="red">${money(r.pnl, true)}</span> ${r.r_multiple === null ? '' : num(r.r_multiple) + 'R'} [${esc(r.exit_reason)}] ${badge(r.plan_grade)} ${badge(r.exec_grade)}</div>`).join('')}
        ${(pm.day_level || []).slice(0, 5).map((r) => `<div class="small muted" style="padding-top:6px">DAY ${esc(r.et_date)}: ${money(r.day_pnl, true)} over ${r.n_trades} trades, worst ${esc(r.worst_trade.symbol)}</div>`).join('')}</div>
      <h2>By ET hour (Daytrade Sample A, close time)</h2><div class="card scroll-x"><table><tr><th>Window</th><th class="num">n</th><th class="num">Win%</th><th class="num">P&amp;L</th></tr>
        ${Object.entries(dt.by_et_hour).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${v.n}</td><td class="num">${num(v.win_rate_pct, 1)}%</td><td class="num ${pnlCls(v.total_pnl)}">${money(v.total_pnl, true)}</td></tr>`).join('')}</table></div>
      <h2>Calibration - SCORE ${esc(cal.score_version)} <span class="badge">suggest-only</span> <span class="badge">auto_applied: ${cal.auto_applied}</span></h2>
      <div class="card"><canvas id="cal-chart"></canvas><div class="hint">Win rate by confidence floor (Sample B, counterfactual). Faded bars have n &lt; 30.</div>
        ${Object.entries(cal.feature_separation).map(([k, v]) => `<div class="row between small" style="padding:4px 0"><span>${esc(k)}</span>${badge(v.verdict === 'separates' ? 'PASS' : v.verdict === 'insufficient_data' ? 'WARN' : 'FAIL')} <span class="muted">${esc(v.verdict)}</span></div>`).join('')}
        <div class="small yellow" style="margin-top:8px">${esc(cal.anti_overfitting_warning_en)}</div>${hint(cal.anti_overfitting_warning_mm)}</div>
      <h2>Latency budget</h2><div class="card scroll-x"><table><tr><th>Stage</th><th class="num">n</th><th class="num">median ms</th><th class="num">p95 ms</th><th class="num">target</th><th>Status</th></tr>
        ${Object.entries(d.latency.stages).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${v.n}</td><td class="num">${v.median_ms ?? 'n/a'}</td><td class="num">${v.p95_ms ?? 'n/a'}</td><td class="num">${v.target_ms}</td><td>${badge(v.status === 'OK' ? 'PASS' : v.status === 'NO_DATA' ? 'WARN' : 'FAIL')} ${esc(v.status)}</td></tr>`).join('')}</table></div>
      <h2>Data contracts</h2><div class="card"><div class="row">${badge(d.contracts.fixtures.all_ok ? 'PASS' : 'FAIL')} <span>${d.contracts.fixtures.n_fixtures} fixtures</span>
        ${Object.entries(d.contracts.live || {}).map(([k, v]) => `<span class="pill">${esc(k)} ${v.ok ? 'OK' : 'CHECK'}</span>`).join('')}</div></div>
      <h2>Cross-engine overlap (telemetry only)</h2><div class="card scroll-x">${(d.overlap || []).length ? `<table><tr><th>Symbol</th><th class="num">Daytrade n</th><th class="num">Daytrade P&amp;L</th><th class="num">Swing n</th><th class="num">Swing P&amp;L</th></tr>
        ${d.overlap.map((r) => `<tr><td><b>${esc(r.symbol)}</b></td><td class="num">${r.daytrade_trades}</td><td class="num ${pnlCls(r.daytrade_net_pnl)}">${money(r.daytrade_net_pnl, true)}</td><td class="num">${r.swing_trades}</td><td class="num ${pnlCls(r.swing_net_pnl)}">${money(r.swing_net_pnl, true)}</td></tr>`).join('')}</table>` : '<span class="muted">No overlapping symbols.</span>'}
        <div class="hint">${note('Opposing same-symbol exposure across sub-accounts is permitted and only observed (Option A).', 'Sub-account နှစ်ခုကြား တူညီ symbol ကို telemetry အဖြစ်သာ ကြည့်သည်။')}</div></div>
      <h2>Account</h2><div class="card row"><button id="btn-lang2">Language: ${state.lang === 'hybrid' ? 'EN + MM' : 'EN only'}</button>${state.authRequired ? '<button id="btn-logout">Log out</button>' : ''}
        <span class="muted small">Read-only - no order, cancel, flatten or config control exists in this app.</span></div>`;
    afterPaint(() => {
      lineChart($('#eq-chart'), ec.points.map((p) => p.equity), ec.capital);
      barChart($('#cal-chart'), cur.map((r) => ({ label: `>=${r.threshold.toFixed(2)}`, v: r.win_rate_pct, n: r.n, trusted: r.base_rate_trust === 'ok' })));
    });
    $('#btn-lang2').addEventListener('click', toggleLang);
    const lo = $('#btn-logout'); if (lo) lo.addEventListener('click', async () => { await fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' }); location.reload(); });
  } catch (e) { el.innerHTML = errBox(e.message); }
}

/* ---------- header, live stream, auth ---------- */
function applySnapshot(s) {
  if (!s) return;
  const a = s.accounts || {}, ev = s.event_guard || {}, pf = s.preflight || {}, sl = s.open_slots || {};
  const eq = (k) => (a[k] && a[k].available && a[k].start_of_day_equity ? `$${num(a[k].start_of_day_equity, 0)}${a[k].suspended ? ' SUSPENDED' : ''}` : 'n/a');
  $('#hdr-dt').textContent = eq('daytrade'); $('#hdr-sw').textContent = eq('swing');
  const bud = pf.daily_budget || {};
  const lim = bud.governing_limit || 300;
  const tl = s.today_live || null;
  const dpnl = (tl && tl.total_pnl !== null && tl.total_pnl !== undefined) ? tl.total_pnl : bud.calendar_day_pnl;
  const pnlEl = $('#hdr-pnl');
  if (pnlEl) {
    pnlEl.textContent = dpnl == null ? `n/a / -$${num(lim, 0)}` : `${money(dpnl, true)} / -$${num(lim, 0)}`;
    $('#pill-pnl').className = `pill ${dpnl != null && dpnl <= -lim ? 'bad' : (dpnl != null && dpnl <= -lim * 0.5 ? 'warn' : (dpnl != null && dpnl > 0 ? 'ro' : ''))}`;
  }
  if (tl && typeof tl.closed_n === 'number') {
    if (state.lastClosedN !== null && tl.closed_n !== state.lastClosedN) {
      if (['stats', 'journal', 'positions', 'coach'].includes(state.tab) && !document.hidden) loaders[state.tab](true);
    }
    state.lastClosedN = tl.closed_n;
  }
  const slotEl = $('#hdr-slots');
  if (slotEl) slotEl.textContent = `${sl.daytrade_open ?? 0}/${sl.daytrade_max ?? 7} DT · ${sl.swing_open ?? 0} SW`;
  $('#hdr-ev').textContent = `${ev.tag || 'n/a'}${ev.block_entries ? ' BLOCK' : ''}`;
  $('#pill-ev').className = `pill ${ev.block_entries ? 'bad' : ''}`;
  const msgs = [];
  if (ev.block_entries) msgs.push(`Event blackout active: ${ev.tag} - new entries are blocked`);
  if (pf.decision === 'NO_GO') msgs.push('Pre-flight is NO_GO');
  ['daytrade', 'swing'].forEach((k) => { if (a[k] && a[k].suspended) msgs.push(`${k} account is SUSPENDED`); });
  const strip = $('#amber-strip'); strip.textContent = msgs.join(' | '); strip.classList.toggle('show', msgs.length > 0);
}
function renderLive() {
  $('#dot-live').className = `dot ${state.connected ? 'live' : 'off'}`;
  $('#txt-live').textContent = state.connected ? 'LIVE - SSE' : 'OFFLINE';
  const bar = $('#offline-bar');
  if (state.connected) bar.classList.remove('show');
  else {
    const secs = state.lastUpdate ? Math.round((Date.now() - state.lastUpdate) / 1000) : null;
    bar.textContent = `OFFLINE - last update ${secs === null ? 'never' : secs + 's ago'}${state.lang === 'hybrid' ? ' (ချိတ်ဆက်မှု ပြတ်နေသည် - ဈေးနှုန်းများကို live အဖြစ် မယူပါနှင့်)' : ''}`;
    bar.classList.add('show');
  }
}
let es = null, backoff = 1000;
function connectStream() {
  if (es) es.close();
  es = new EventSource('/api/stream');
  es.addEventListener('snapshot', (ev) => {
    backoff = 1000; state.connected = true; state.lastUpdate = Date.now();
    try { applySnapshot(JSON.parse(ev.data).snapshot); } catch (e) { /* ignore bad frame */ }
    renderLive();
  });
  es.onerror = () => { state.connected = false; es.close(); renderLive(); setTimeout(connectStream, backoff); backoff = Math.min(backoff * 2, 30000); };
}
function showLogin() { $('#login-modal').classList.add('show'); setTimeout(() => $('#login-code').focus(), 50); }
async function doLogin() {
  const msg = $('#login-msg'); msg.textContent = '';
  const res = await fetch('/api/auth/login', { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ passcode: $('#login-code').value }) });
  let b = {}; try { b = await res.json(); } catch (e) { /* ignore */ }
  if (res.ok) { $('#login-modal').classList.remove('show'); $('#login-code').value = ''; connectStream(); showTab(state.tab); return; }
  msg.textContent = res.status === 429 ? `Locked. Try again in ${Math.ceil((b.retry_after_s || 900) / 60)} min.` : `Wrong passcode (${b.attempts_left ?? '?'} tries left).`;
}
function toggleLang() {
  state.lang = state.lang === 'hybrid' ? 'en' : 'hybrid'; localStorage.setItem('sep_lang', state.lang);
  $('#btn-lang').textContent = state.lang === 'hybrid' ? 'EN + MM' : 'EN'; showTab(state.tab, true); renderLive();
}
function showGlobalError(m) { const b = $('#error-banner'); b.textContent = m; b.classList.add('show'); setTimeout(() => b.classList.remove('show'), 8000); }

window.addEventListener('unhandledrejection', (e) => showGlobalError(`Unexpected error: ${e.reason && e.reason.message ? e.reason.message : e.reason}`));
window.addEventListener('resize', () => { if (state.tab === 'stats' || state.tab === 'positions') showTab(state.tab, true); });

document.addEventListener('DOMContentLoaded', async () => {
  $$('#nav button').forEach((b) => b.addEventListener('click', () => showTab(b.dataset.tab)));
  $('#btn-lang').addEventListener('click', toggleLang); $('#btn-lang').textContent = state.lang === 'hybrid' ? 'EN + MM' : 'EN';
  $('#login-btn').addEventListener('click', doLogin); $('#login-code').addEventListener('keydown', (e) => { if (e.key === 'Enter') doLogin(); });
  setInterval(renderLive, 1000);
  setInterval(() => { if (['radar', 'positions', 'coach', 'journal', 'stats'].includes(state.tab) && !document.hidden) loaders[state.tab](true); }, 30000);
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js').catch(() => {});
  let startTab = (location.hash || '#radar').slice(1); if (!loaders[startTab]) startTab = 'radar';
  try {
    const st = await (await fetch('/api/auth/status', { credentials: 'same-origin' })).json();
    state.authRequired = !!st.auth_required;
    if (st.auth_required && !st.authenticated) { state.tab = startTab; showLogin(); return; }
  } catch (e) { showGlobalError('Cannot reach the server.'); }
  connectStream(); showTab(startTab);
});
