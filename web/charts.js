'use strict';
/* Stock Engine Pro V3 - Local Multi-Chart Pro Terminal (READ-ONLY, US Stocks & Bot Watchlists).
 * Powered by local Apache-2.0 Lightweight Charts v4.2.3 (zero CDN, zero subscription, 100% local privacy).
 */
(function () {
  const STORAGE_KEY = 'sep_v3_charts_v1';

  const GRIDS = [
    { id: '1x1', label: '1x1', cols: 1, count: 1, minH: 520 },
    { id: '2x2', label: '2x2', cols: 2, count: 4, minH: 310 },
    { id: '3x2', label: '3x2', cols: 3, count: 6, minH: 270 },
    { id: '3x3', label: '3x3', cols: 3, count: 9, minH: 235 },
    { id: '4x4', label: '4x4', cols: 4, count: 16, minH: 195 },
    { id: '5x4', label: '5x4 (20)', cols: 5, count: 20, minH: 175 },
  ];
  const TFS = ['1m', '5m', '15m', '1h', '1D'];

  const DEFAULT_PREFS = {
    mode: 'daytrade', // 'all' | 'daytrade' | 'swing'
    grid: '2x2',
    tf: '5m',
    preset: 'recent',
    page: 0,
    customSymbols: null,
    sidebarOpen: true,
    wlFilter: 'DT',
    ind: { ema9: true, ema20: true, sma50: false, vwap: true, vol: true, bot: true },
  };

  function loadPrefs() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
      return {
        ...DEFAULT_PREFS,
        ...raw,
        ind: { ...DEFAULT_PREFS.ind, ...(raw.ind || {}) },
      };
    } catch (e) {
      return { ...DEFAULT_PREFS, ind: { ...DEFAULT_PREFS.ind } };
    }
  }
  function savePrefs(p) {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(p)); } catch (e) { /* ignore quota */ }
  }

  const cs = {
    prefs: loadPrefs(),
    wlData: null,
    activeTile: 0,
    maximizedSym: null,
    searchQ: '',
    instances: [],      // [{ chart, ro, symbol }]
    payloadCache: {},   // key `${sym}|${tf}` -> payload
    renderGen: 0,
    initialized: false,
  };

  function escHtml(v) {
    return String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  function fmtNum(x, d = 2) {
    return (x === null || x === undefined || Number.isNaN(Number(x))) ? 'n/a' : Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  }
  function gridSpec(id) {
    return GRIDS.find((g) => g.id === id) || GRIDS[1];
  }

  function destroyCharts() {
    cs.instances.forEach((inst) => {
      try { if (inst.ro) inst.ro.disconnect(); } catch (e) { /* ignore */ }
      try { if (inst.chart) inst.chart.remove(); } catch (e) { /* ignore */ }
    });
    cs.instances = [];
  }

  function getPresetSymbols() {
    const presets = (cs.wlData && cs.wlData.presets) || [];
    const hit = presets.find((p) => p.id === cs.prefs.preset) || presets[0];
    return (hit && Array.isArray(hit.symbols) && hit.symbols.length) ? hit.symbols : ['SPY', 'QQQ', 'ETN', 'XLV'];
  }

  function getVisibleSymbols() {
    if (cs.maximizedSym) return [cs.maximizedSym];
    const spec = gridSpec(cs.prefs.grid);
    const pool = Array.isArray(cs.prefs.customSymbols) && cs.prefs.customSymbols.length
      ? cs.prefs.customSymbols
      : getPresetSymbols();
    const totalPages = Math.max(1, Math.ceil(pool.length / spec.count));
    if (cs.prefs.page >= totalPages) cs.prefs.page = 0;
    const start = cs.prefs.page * spec.count;
    const slice = pool.slice(start, start + spec.count);
    // Fill remaining slots cleanly if pool < grid count on page 0
    if (slice.length < spec.count && cs.prefs.page === 0 && cs.wlData) {
      const fallback = (cs.wlData.daytrade_symbols || []).concat(cs.wlData.swing_symbols || []);
      for (const s of fallback) {
        if (slice.length >= spec.count) break;
        if (!slice.includes(s)) slice.push(s);
      }
    }
    return slice.slice(0, spec.count);
  }

  function renderWatchlistRows() {
    const listEl = document.getElementById('ch-wl-list');
    if (!listEl || !cs.wlData) return;
    const q = cs.searchQ.trim().toUpperCase();
    const flt = cs.prefs.wlFilter;
    const vis = new Set(getVisibleSymbols());

    const items = (cs.wlData.items || []).filter((it) => {
      if (flt === 'DT' && !it.in_daytrade) return false;
      if (flt === 'SW' && !it.in_swing) return false;
      if (flt === 'ROT' && !it.rotation_added) return false;
      if (q && !it.symbol.includes(q) && !String(it.sector || '').toUpperCase().includes(q)) return false;
      return true;
    });

    if (!items.length) {
      listEl.innerHTML = `<div class="muted small" style="padding:12px">No match. Press Enter to open <b>${escHtml(q || '...')}</b>.</div>`;
      return;
    }
    listEl.innerHTML = items.map((it) => {
      const tagCls = it.engine_tag === 'BOTH' ? 'tag-both' : (it.engine_tag === 'DT' ? 'tag-dt' : (it.engine_tag === 'SW' ? 'tag-sw' : 'tag-mac'));
      return `<div class="ch-wl-row ${vis.has(it.symbol) ? 'in-grid' : ''}" data-sym="${escHtml(it.symbol)}" title="Click to load ${escHtml(it.symbol)} into active tile">
        <div class="row" style="gap:6px;min-width:0">
          ${it.is_open ? '<span class="dot live" title="Open bot position"></span>' : ''}
          <b>${escHtml(it.symbol)}</b>
          ${it.rotation_added ? '<span class="ch-rot-dot" title="C15/C16 Rotation Ticker">R</span>' : ''}
        </div>
        <div class="row" style="gap:5px;flex-shrink:0">
          <span class="muted ch-wl-sec">${escHtml(it.sector)}</span>
          <span class="ch-tag ${tagCls}">${escHtml(it.engine_tag)}</span>
        </div>
      </div>`;
    }).join('');

    listEl.querySelectorAll('.ch-wl-row').forEach((row) => {
      row.addEventListener('click', () => {
        assignSymbolToActiveTile(row.dataset.sym);
      });
    });
  }

  function assignSymbolToActiveTile(sym) {
    const clean = String(sym || '').trim().toUpperCase().replace(/^\$/, '');
    if (!clean) return;
    if (cs.maximizedSym) {
      cs.maximizedSym = clean;
      renderGrid();
      renderWatchlistRows();
      return;
    }
    const visible = getVisibleSymbols().slice();
    const idx = Math.min(Math.max(0, cs.activeTile), Math.max(0, visible.length - 1));
    visible[idx] = clean;
    cs.prefs.customSymbols = visible;
    cs.prefs.page = 0;
    savePrefs(cs.prefs);
    renderGrid();
    renderWatchlistRows();
  }

  function mountSingleChart(container, payload, minH) {
    if (!window.LightweightCharts) {
      container.innerHTML = '<div class="err small">Chart engine not loaded. Reload page.</div>';
      return null;
    }
    container.innerHTML = '';
    const w = Math.max(200, container.clientWidth || 320);
    const h = Math.max(150, minH);
    const chart = window.LightweightCharts.createChart(container, {
      width: w,
      height: h,
      layout: {
        background: { type: 'solid', color: '#0e0e18' },
        textColor: '#9898b0',
        fontFamily: 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: '#1b1b2c' },
        horzLines: { color: '#1b1b2c' },
      },
      crosshair: {
        mode: window.LightweightCharts.CrosshairMode.Normal,
        vertLine: { color: '#4c5b8a', labelBackgroundColor: '#252538' },
        horzLine: { color: '#4c5b8a', labelBackgroundColor: '#252538' },
      },
      rightPriceScale: {
        borderColor: '#252538',
        scaleMargins: { top: 0.08, bottom: cs.prefs.ind.vol ? 0.22 : 0.08 },
      },
      timeScale: {
        borderColor: '#252538',
        timeVisible: !!payload.is_intraday,
        secondsVisible: false,
        rightOffset: 10,
      },
      handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
      handleScale: { axisPressedMouseMove: true, mouseWheel: true, pinch: true },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: '#3fd97f',
      downColor: '#ff5c6c',
      borderVisible: false,
      wickUpColor: '#3fd97f',
      wickDownColor: '#ff5c6c',
    });
    candleSeries.setData(payload.candles || []);

    if (cs.prefs.ind.vol && (payload.volume || []).length) {
      const volSeries = chart.addHistogramSeries({
        priceFormat: { type: 'volume' },
        priceScaleId: 'vol',
      });
      chart.priceScale('vol').applyOptions({
        scaleMargins: { top: 0.80, bottom: 0.0 },
      });
      volSeries.setData(payload.volume);
    }

    const ind = payload.indicators || {};
    const addLine = (data, color, width, style, title) => {
      if (!data || !data.length) return;
      const s = chart.addLineSeries({
        color,
        lineWidth: width,
        lineStyle: style || 0,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
        title,
      });
      s.setData(data);
    };

    if (cs.prefs.ind.ema9) addLine(ind.ema9, '#38bdf8', 1, 0, '');
    if (cs.prefs.ind.ema20) addLine(ind.ema20, '#f59e0b', 1, 0, '');
    if (cs.prefs.ind.sma50) addLine(ind.sma50, '#a855f7', 1, 0, '');
    if (cs.prefs.ind.vwap && payload.is_intraday) addLine(ind.vwap, '#ec4899', 1, 2, '');

    // Exclusive Bot Overlay: Live Entry/Stop/TP/Trail lines + Trade Journal Replay Markers
    // Scoped by active engine mode ('daytrade' | 'swing' | 'all') to preserve Option A segregation.
    if (cs.prefs.ind.bot) {
      const m = cs.prefs.mode || 'all';
      const levels = (payload.bot_levels || []).filter((lv) => m === 'all' || lv.engine === m);
      levels.forEach((lv) => {
        const prefix = lv.engine === 'swing' ? 'SW' : 'DT';
        if (lv.entry) {
          candleSeries.createPriceLine({
            price: Number(lv.entry), color: '#6c8cff', lineWidth: 1, lineStyle: 0,
            axisLabelVisible: true, title: `${prefix} ENTRY`,
          });
        }
        const stopVal = lv.trail || lv.stop;
        if (stopVal) {
          candleSeries.createPriceLine({
            price: Number(stopVal), color: '#ff5c6c', lineWidth: 1, lineStyle: 2,
            axisLabelVisible: true, title: `${prefix} ${lv.trail ? 'TRAIL' : 'STOP'}`,
          });
        }
        if (lv.tp) {
          candleSeries.createPriceLine({
            price: Number(lv.tp), color: '#3fd97f', lineWidth: 1, lineStyle: 2,
            axisLabelVisible: true, title: `${prefix} TP`,
          });
        }
      });
      const markers = (payload.bot_markers || []).filter((mk) => m === 'all' || !mk.engine || mk.engine === m);
      if (markers.length) {
        candleSeries.setMarkers(markers);
      }
    }

    chart.timeScale().fitContent();

    let ro = null;
    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(() => {
        const nw = container.clientWidth;
        if (nw > 40) chart.applyOptions({ width: nw, height: h });
      });
      ro.observe(container);
    }
    return { chart, ro, symbol: payload.symbol };
  }

  async function fetchCandles(sym, tf, force) {
    const key = `${sym}|${tf}`;
    if (!force && cs.payloadCache[key] && (Date.now() - cs.payloadCache[key].ts) < 15000) {
      return cs.payloadCache[key].data;
    }
    const res = await fetch(`/api/candles?symbol=${encodeURIComponent(sym)}&tf=${encodeURIComponent(tf)}&limit=240`, {
      credentials: 'same-origin',
      cache: 'no-store',
    });
    const body = await res.json();
    if (!res.ok || !body.ok) throw new Error(body.error || `HTTP ${res.status}`);
    cs.payloadCache[key] = { ts: Date.now(), data: body };
    return body;
  }

  async function renderGrid(forceFetch) {
    const gridEl = document.getElementById('ch-grid');
    if (!gridEl) return;
    destroyCharts();
    const myGen = ++cs.renderGen;
    const spec = cs.maximizedSym ? GRIDS[0] : gridSpec(cs.prefs.grid);
    const symbols = getVisibleSymbols();

    // Paging indicator
    const pool = Array.isArray(cs.prefs.customSymbols) && cs.prefs.customSymbols.length
      ? cs.prefs.customSymbols
      : getPresetSymbols();
    const totalPages = Math.max(1, Math.ceil(pool.length / gridSpec(cs.prefs.grid).count));
    const pageInfo = document.getElementById('ch-page-info');
    if (pageInfo) {
      pageInfo.textContent = cs.maximizedSym ? `FOCUS: ${cs.maximizedSym}` : `${cs.prefs.page + 1} / ${totalPages}`;
    }
    const prevBtn = document.getElementById('ch-prev-page');
    const nextBtn = document.getElementById('ch-next-page');
    if (prevBtn) prevBtn.disabled = !!cs.maximizedSym || cs.prefs.page <= 0;
    if (nextBtn) nextBtn.disabled = !!cs.maximizedSym || cs.prefs.page >= totalPages - 1;

    gridEl.style.gridTemplateColumns = `repeat(${spec.cols}, minmax(0, 1fr))`;
    gridEl.innerHTML = symbols.map((sym, idx) => `
      <div class="ch-tile ${idx === cs.activeTile && !cs.maximizedSym ? 'focused' : ''}" data-idx="${idx}" data-sym="${escHtml(sym)}">
        <div class="ch-tile-hdr">
          <div class="row" style="gap:6px;min-width:0">
            <b class="ch-sym">${escHtml(sym)}</b>
            <span class="num ch-px muted">...</span>
            <span class="num ch-chg small"></span>
            <span class="ch-rsi muted small"></span>
          </div>
          <div class="row" style="gap:5px;flex-shrink:0">
            <span class="ch-bot-pill"></span>
            <span class="ch-sec muted small"></span>
            <button class="ch-mini-btn ch-max-btn" data-sym="${escHtml(sym)}" title="${cs.maximizedSym ? 'Restore Grid' : 'Maximize 1x1'}">${cs.maximizedSym ? '&#x2715;' : '&#x2922;'}</button>
          </div>
        </div>
        <div class="ch-canvas-wrap" style="height:${spec.minH}px"><div class="ch-loading muted small">Loading ${escHtml(sym)} (${escHtml(cs.prefs.tf)})...</div></div>
      </div>`).join('');

    gridEl.querySelectorAll('.ch-tile').forEach((tile) => {
      tile.addEventListener('click', (e) => {
        if (e.target.closest('.ch-max-btn')) return;
        cs.activeTile = Number(tile.dataset.idx);
        gridEl.querySelectorAll('.ch-tile').forEach((t) => t.classList.toggle('focused', Number(t.dataset.idx) === cs.activeTile));
      });
    });
    gridEl.querySelectorAll('.ch-max-btn').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const s = btn.dataset.sym;
        cs.maximizedSym = (cs.maximizedSym === s) ? null : s;
        renderGrid(false);
      });
    });

    // Progressive concurrency pool (max 4 concurrent requests so 20 charts stay snappy)
    const queue = symbols.map((sym, idx) => ({ sym, idx }));
    const workers = Array.from({ length: Math.min(4, queue.length) }, async () => {
      while (queue.length) {
        if (myGen !== cs.renderGen) return;
        const job = queue.shift();
        const tile = gridEl.querySelector(`.ch-tile[data-idx="${job.idx}"]`);
        if (!tile) continue;
        const wrap = tile.querySelector('.ch-canvas-wrap');
        try {
          const data = await fetchCandles(job.sym, cs.prefs.tf, !!forceFetch);
          if (myGen !== cs.renderGen) return;
          const sum = data.summary || {};
          const chg = Number(sum.change_pct || 0);
          tile.querySelector('.ch-px').textContent = `$${fmtNum(sum.last)}`;
          tile.querySelector('.ch-px').classList.remove('muted');
          const chgEl = tile.querySelector('.ch-chg');
          chgEl.textContent = `${chg >= 0 ? '+' : ''}${fmtNum(chg)}%`;
          chgEl.className = `num ch-chg small ${chg >= 0 ? 'green' : 'red'}`;
          if (sum.rsi14 !== null && sum.rsi14 !== undefined) {
            const rsiEl = tile.querySelector('.ch-rsi');
            rsiEl.textContent = `RSI ${fmtNum(sum.rsi14, 0)}`;
            rsiEl.className = `ch-rsi small ${sum.rsi14 >= 70 ? 'red' : (sum.rsi14 <= 30 ? 'green' : 'muted')}`;
          }
          tile.querySelector('.ch-sec').textContent = data.sector || '';
          const botPill = tile.querySelector('.ch-bot-pill');
          const mMode = cs.prefs.mode || 'all';
          const fltLv = (data.bot_levels || []).filter((lv) => mMode === 'all' || lv.engine === mMode);
          const fltMk = (data.bot_markers || []).filter((mk) => mMode === 'all' || !mk.engine || mk.engine === mMode);
          if (fltLv.length > 0) {
            const lv = fltLv[0];
            const upnl = lv.unrealized_pnl != null ? ` ${lv.unrealized_pnl >= 0 ? '+' : '-'}$${fmtNum(Math.abs(lv.unrealized_pnl))}` : '';
            botPill.innerHTML = `<span class="badge PASS">${escHtml(lv.engine === 'swing' ? 'SW' : 'DT')} OPEN${escHtml(upnl)}</span>`;
          } else if (fltMk.length > 0) {
            const engLbl = mMode === 'swing' ? 'SW' : (mMode === 'daytrade' ? 'DT' : 'bot');
            botPill.innerHTML = `<span class="badge" style="color:var(--blue);border-color:rgba(108,140,255,.45)">${fltMk.length} ${engLbl} trade${fltMk.length > 1 ? 's' : ''}</span>`;
          }
          const inst = mountSingleChart(wrap, data, spec.minH);
          if (inst) cs.instances.push(inst);
        } catch (err) {
          if (myGen !== cs.renderGen) return;
          wrap.innerHTML = `<div class="ch-loading red small">Failed ${escHtml(job.sym)}: ${escHtml(err.message)}</div>`;
        }
      }
    });
    await Promise.all(workers);
  }

  function renderShell(el) {
    const presets = (cs.wlData && cs.wlData.presets) || [];
    const cnt = (cs.wlData && cs.wlData.counts) || { total: 0, daytrade: 39, swing: 29 };
    const indDefs = [
      ['ema9', 'EMA 9', '#38bdf8'],
      ['ema20', 'EMA 20', '#f59e0b'],
      ['sma50', 'SMA 50', '#a855f7'],
      ['vwap', 'VWAP', '#ec4899'],
      ['vol', 'VOL', '#8a8aa0'],
      ['bot', 'BOT OVERLAY', '#3fd97f'],
    ];

    el.innerHTML = `
      <div class="ch-toolbar card">
        <div class="row" style="gap:6px">
          <div class="ch-seg ch-mode-seg" id="ch-mode-seg" title="1-click Daytrade (5m/VWAP/DT) vs Swing (1D/SMA50/SW) workspace">
            <button data-mode="daytrade" class="${cs.prefs.mode === 'daytrade' ? 'on mode-dt' : ''}">DAYTRADE</button>
            <button data-mode="swing" class="${cs.prefs.mode === 'swing' ? 'on mode-sw' : ''}">SWING</button>
            <button data-mode="all" class="${cs.prefs.mode === 'all' ? 'on' : ''}">ALL</button>
          </div>
          <span class="ch-sep"></span>
          <button id="ch-toggle-wl" class="ch-tool-btn ${cs.prefs.sidebarOpen ? 'on' : ''}" title="Toggle US Stocks Watchlist">WATCHLIST (${cnt.total})</button>
          <select id="ch-preset" class="ch-select" title="Watchlist Preset">
            ${presets.map((p) => `<option value="${escHtml(p.id)}" ${p.id === cs.prefs.preset && !cs.prefs.customSymbols ? 'selected' : ''}>${escHtml(p.label)}</option>`).join('')}
            ${cs.prefs.customSymbols ? '<option value="__custom__" selected>Custom Grid</option>' : ''}
          </select>
          <span class="ch-sep"></span>
          <div class="ch-seg" id="ch-tf-seg">
            ${TFS.map((t) => `<button data-tf="${t}" class="${cs.prefs.tf === t ? 'on' : ''}">${t}</button>`).join('')}
          </div>
          <span class="ch-sep"></span>
          <div class="ch-seg" id="ch-grid-seg">
            ${GRIDS.map((g) => `<button data-grid="${g.id}" class="${cs.prefs.grid === g.id ? 'on' : ''}">${g.label}</button>`).join('')}
          </div>
          <span class="ch-sep"></span>
          <div class="row" id="ch-ind-row" style="gap:4px">
            ${indDefs.map(([k, lbl, col]) => `<button data-ind="${k}" class="ch-ind-btn ${cs.prefs.ind[k] ? 'on' : ''}" style="--ind-col:${col}"><i class="ch-ind-dot"></i>${lbl}</button>`).join('')}
          </div>
          <span class="spacer"></span>
          <div class="row" style="gap:4px">
            <button id="ch-prev-page" class="ch-tool-btn" title="Previous Page">&lsaquo;</button>
            <span id="ch-page-info" class="small muted num" style="min-width:44px;text-align:center">1/1</span>
            <button id="ch-next-page" class="ch-tool-btn" title="Next Page">&rsaquo;</button>
            <button id="ch-refresh" class="ch-tool-btn" title="Refresh Candles">&#x21bb;</button>
          </div>
        </div>
      </div>

      <div class="ch-workspace ${cs.prefs.sidebarOpen ? '' : 'wl-hidden'}" id="ch-workspace">
        <aside class="ch-sidebar card" id="ch-sidebar">
          <div class="row between" style="margin-bottom:6px">
            <span class="small" style="font-weight:700;letter-spacing:.05em">US STOCKS WATCHLIST</span>
            <span class="small muted">DT ${cnt.daytrade} &middot; SW ${cnt.swing}</span>
          </div>
          <input id="ch-wl-search" class="ch-search" placeholder="Search / type ticker + Enter..." value="${escHtml(cs.searchQ)}">
          <div class="ch-wl-filters">
            ${[['ALL', 'ALL'], ['DT', `DT (${cnt.daytrade})`], ['SW', `SW (${cnt.swing})`], ['ROT', 'ROTATION']].map(([k, lbl]) =>
              `<button data-flt="${k}" class="${cs.prefs.wlFilter === k ? 'on' : ''}">${lbl}</button>`
            ).join('')}
          </div>
          <div class="ch-wl-list" id="ch-wl-list"></div>
          <div class="hint" style="margin-top:6px">Click any ticker to load into the blue-highlighted chart tile. 100% local &amp; read-only.</div>
        </aside>
        <div class="ch-grid" id="ch-grid"></div>
      </div>
    `;

    // Wire 1-click Engine Mode Switch (DAYTRADE / SWING / ALL)
    document.querySelectorAll('#ch-mode-seg button').forEach((b) => {
      b.addEventListener('click', () => {
        const m = b.dataset.mode;
        cs.prefs.mode = m;
        cs.prefs.customSymbols = null;
        cs.prefs.page = 0;
        cs.maximizedSym = null;
        if (m === 'daytrade') {
          cs.prefs.tf = '5m';
          cs.prefs.wlFilter = 'DT';
          cs.prefs.preset = 'recent';
          cs.prefs.ind = { ema9: true, ema20: true, sma50: false, vwap: true, vol: true, bot: true };
        } else if (m === 'swing') {
          cs.prefs.tf = '1D';
          cs.prefs.wlFilter = 'SW';
          cs.prefs.preset = 'recent_swing';
          cs.prefs.ind = { ema9: false, ema20: true, sma50: true, vwap: false, vol: true, bot: true };
        } else {
          cs.prefs.wlFilter = 'ALL';
        }
        savePrefs(cs.prefs);
        renderShell(el);
        renderGrid(false);
      });
    });

    // Wire toolbar events
    document.getElementById('ch-toggle-wl').addEventListener('click', () => {
      cs.prefs.sidebarOpen = !cs.prefs.sidebarOpen;
      savePrefs(cs.prefs);
      document.getElementById('ch-workspace').classList.toggle('wl-hidden', !cs.prefs.sidebarOpen);
      document.getElementById('ch-toggle-wl').classList.toggle('on', cs.prefs.sidebarOpen);
    });

    document.getElementById('ch-preset').addEventListener('change', (e) => {
      const val = e.target.value;
      if (val === '__custom__') return;
      cs.prefs.preset = val;
      cs.prefs.customSymbols = null;
      cs.prefs.page = 0;
      cs.maximizedSym = null;
      savePrefs(cs.prefs);
      renderGrid(false);
      renderWatchlistRows();
    });

    document.querySelectorAll('#ch-tf-seg button').forEach((b) => {
      b.addEventListener('click', () => {
        cs.prefs.tf = b.dataset.tf;
        savePrefs(cs.prefs);
        document.querySelectorAll('#ch-tf-seg button').forEach((x) => x.classList.toggle('on', x === b));
        renderGrid(false);
      });
    });

    document.querySelectorAll('#ch-grid-seg button').forEach((b) => {
      b.addEventListener('click', () => {
        cs.prefs.grid = b.dataset.grid;
        cs.prefs.page = 0;
        cs.maximizedSym = null;
        if (cs.prefs.customSymbols) cs.prefs.customSymbols = null;
        savePrefs(cs.prefs);
        document.querySelectorAll('#ch-grid-seg button').forEach((x) => x.classList.toggle('on', x === b));
        renderGrid(false);
        renderWatchlistRows();
      });
    });

    document.querySelectorAll('#ch-ind-row button').forEach((b) => {
      b.addEventListener('click', () => {
        const k = b.dataset.ind;
        cs.prefs.ind[k] = !cs.prefs.ind[k];
        savePrefs(cs.prefs);
        b.classList.toggle('on', cs.prefs.ind[k]);
        renderGrid(false);
      });
    });

    document.getElementById('ch-prev-page').addEventListener('click', () => {
      if (cs.prefs.page > 0) { cs.prefs.page--; savePrefs(cs.prefs); renderGrid(false); renderWatchlistRows(); }
    });
    document.getElementById('ch-next-page').addEventListener('click', () => {
      cs.prefs.page++; savePrefs(cs.prefs); renderGrid(false); renderWatchlistRows();
    });
    document.getElementById('ch-refresh').addEventListener('click', () => renderGrid(true));

    const searchEl = document.getElementById('ch-wl-search');
    searchEl.addEventListener('input', (e) => {
      cs.searchQ = e.target.value;
      renderWatchlistRows();
    });
    searchEl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        const val = searchEl.value.trim().toUpperCase();
        if (val) assignSymbolToActiveTile(val);
      }
    });

    document.querySelectorAll('.ch-wl-filters button').forEach((b) => {
      b.addEventListener('click', () => {
        cs.prefs.wlFilter = b.dataset.flt;
        savePrefs(cs.prefs);
        document.querySelectorAll('.ch-wl-filters button').forEach((x) => x.classList.toggle('on', x === b));
        renderWatchlistRows();
      });
    });

    renderWatchlistRows();
  }

  async function loadCharts(silent) {
    const el = document.getElementById('tab-charts');
    if (!el) return;
    if (!cs.wlData) {
      if (!silent) el.innerHTML = '<div class="skeleton"></div><div class="skeleton"></div>';
      try {
        const res = await fetch('/api/watchlists', { credentials: 'same-origin', cache: 'no-store' });
        const body = await res.json();
        if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
        cs.wlData = body;
      } catch (err) {
        el.innerHTML = `<div class="err">Failed to load watchlists: ${escHtml(err.message)}</div>`;
        return;
      }
    }
    if (!cs.initialized || !document.getElementById('ch-grid')) {
      renderShell(el);
      cs.initialized = true;
    }
    await renderGrid(!!silent);
  }

  window.ChartsTerminal = {
    load: loadCharts,
    destroy: destroyCharts,
    openSymbol: function (sym) {
      if (sym) {
        cs.maximizedSym = String(sym).toUpperCase();
      }
      if (typeof window.showTab === 'function') window.showTab('charts');
    },
  };
})();
