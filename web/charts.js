'use strict';
/* Stock Engine Pro V3 - Local Multi-Chart Pro Terminal (READ-ONLY, US Stocks & Bot Watchlists).
 * Powered by local Apache-2.0 Lightweight Charts v4.2.3 (zero CDN, zero subscription, 100% local privacy).
 *
 * Hardened architecture:
 *  - Page-level batch fetch via GET /api/candles/batch (fallback to GET /api/candles).
 *  - Zero-flicker in-place setData()/setMarkers() silent auto-refresh (15s intraday / 120s daily).
 *  - Non-overlapping marker rendering + hover/click Closed Trades Popover per tile.
 *  - Crosshair OHLC readout, honest 1D VWAP disable, distinct non-candle TP/Stop/BOTH colors.
 */
(function () {
  const STORAGE_KEY = 'sep_v3_charts_v1';

  const GRIDS = [
    { id: '1x1', label: '1x1', cols: 1, count: 1, minH: 520, minViewportW: 0 },
    { id: '2x2', label: '2x2', cols: 2, count: 4, minH: 315, minViewportW: 0 },
    { id: '3x2', label: '3x2', cols: 3, count: 6, minH: 270, minViewportW: 900 },
    { id: '3x3', label: '3x3', cols: 3, count: 9, minH: 240, minViewportW: 960 },
    { id: '4x4', label: '4x4', cols: 4, count: 16, minH: 220, minViewportW: 1180 },
    { id: '5x4', label: '5x4 (20)', cols: 5, count: 20, minH: 220, minViewportW: 1320 },
  ];
  const TFS = ['1m', '5m', '15m', '1h', '1D'];
  const AUTO_MS_BY_TF = { '1m': 15000, '5m': 15000, '15m': 30000, '1h': 60000, '1D': 120000 };

  const DEFAULT_PREFS = {
    mode: 'daytrade', // 'all' | 'daytrade' | 'swing'
    grid: '2x2',
    tf: '5m',
    preset: 'recent',
    page: 0,
    customSymbols: null,
    sidebarOpen: true,
    wlFilter: 'DT',
    autoRefresh: true,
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
    tileMap: {},         // idx -> { symbol, tf, tile, wrap, chart, candleSeries, volSeries, lineSeries, priceLines, ro, ohlcEl, lastPayload }
    payloadCache: {},    // key `${sym}|${tf}` -> { ts, data }
    inflightRefresh: null,
    refreshAbort: null,
    refreshSeq: 0,
    renderGen: 0,
    autoTimer: null,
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
  function isChartsTabActive() {
    const el = document.getElementById('tab-charts');
    return !!(el && el.classList.contains('active'));
  }

  function stopAutoRefresh() {
    if (cs.autoTimer) {
      clearInterval(cs.autoTimer);
      cs.autoTimer = null;
    }
  }

  function startAutoRefresh() {
    stopAutoRefresh();
    if (!cs.prefs.autoRefresh) return;
    const ms = AUTO_MS_BY_TF[cs.prefs.tf] || 15000;
    cs.autoTimer = setInterval(() => {
      if (document.visibilityState !== 'visible') return;
      if (!isChartsTabActive()) return;
      if (!Object.keys(cs.tileMap).length) return;
      refreshVisibleInPlace(false);
    }, ms);
  }

  function abortInflightRefresh() {
    cs.refreshSeq++;
    if (cs.refreshAbort) {
      try { cs.refreshAbort.abort(); } catch (e) { /* ignore */ }
      cs.refreshAbort = null;
    }
    cs.inflightRefresh = null;
  }

  function destroyTile(idx) {
    const inst = cs.tileMap[idx];
    if (!inst) return;
    try { if (inst.ro) inst.ro.disconnect(); } catch (e) { /* ignore */ }
    try { if (inst.chart) inst.chart.remove(); } catch (e) { /* ignore */ }
    delete cs.tileMap[idx];
  }

  function destroyCharts() {
    stopAutoRefresh();
    abortInflightRefresh();
    Object.keys(cs.tileMap).forEach((k) => destroyTile(k));
    cs.tileMap = {};
  }

  function getPresetSymbols() {
    const presets = (cs.wlData && cs.wlData.presets) || [];
    const hit = presets.find((p) => p.id === cs.prefs.preset) || presets[0];
    return (hit && Array.isArray(hit.symbols) && hit.symbols.length) ? hit.symbols : ['SPY', 'QQQ', 'ETN', 'XLV'];
  }

  function getActivePool() {
    return (Array.isArray(cs.prefs.customSymbols) && cs.prefs.customSymbols.length)
      ? cs.prefs.customSymbols
      : getPresetSymbols();
  }

  function getVisibleSymbols() {
    if (cs.maximizedSym) return [cs.maximizedSym];
    const spec = gridSpec(cs.prefs.grid);
    const pool = getActivePool();
    const totalPages = Math.max(1, Math.ceil(pool.length / spec.count));
    if (cs.prefs.page >= totalPages) cs.prefs.page = 0;
    const start = cs.prefs.page * spec.count;
    const slice = pool.slice(start, start + spec.count);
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
      renderGrid(false);
      renderWatchlistRows();
      return;
    }
    // Preserve full pool across pages so paging never breaks after customizing one tile
    const spec = gridSpec(cs.prefs.grid);
    const pool = getActivePool().slice();
    const start = cs.prefs.page * spec.count;
    const vis = getVisibleSymbols();
    const localIdx = Math.min(Math.max(0, cs.activeTile), Math.max(0, vis.length - 1));
    const globalIdx = start + localIdx;
    while (pool.length <= globalIdx) {
      pool.push(vis[pool.length - start] || clean);
    }
    pool[globalIdx] = clean;
    cs.prefs.customSymbols = pool;
    savePrefs(cs.prefs);
    renderGrid(false);
    renderWatchlistRows();
  }

  // ------------------------------------------------------------------ Engine-Filtered Bot Overlays
  function filterOverlayForMode(data) {
    const m = cs.prefs.mode || 'all';
    const levels = (data.bot_levels || []).filter((lv) => m === 'all' || lv.engine === m);
    const markers = (data.bot_markers || []).filter((mk) => m === 'all' || !mk.engine || mk.engine === m);
    const trades = (data.bot_trades || []).filter((tr) => m === 'all' || !tr.engine || tr.engine === m);
    return { levels, markers, trades };
  }

  function buildCleanChartMarkers(rawMarkers) {
    // Mathematically guarantee at most ONE marker per (time, position) slot:
    // - Same-bar, same-side trades (e.g. 2 NVDA SW losses on 2026-11-10) collapse into ONE
    //   single circle marker labeled `x2` colored by net P&L (zero overlapping arrows).
    // - Distinct single-trade bars keep clean arrows, showing `short_text` ONLY on the single
    //   latest marker when total collapsed markers <= 2 (zero overlapping text walls).
    if (!rawMarkers || !rawMarkers.length) return [];
    const groups = [];
    const bySlot = new Map();
    rawMarkers.forEach((mk) => {
      const slotKey = `${String(mk.time)}|${mk.position || 'aboveBar'}`;
      let grp = bySlot.get(slotKey);
      if (!grp) {
        grp = { time: mk.time, position: mk.position || 'aboveBar', items: [] };
        bySlot.set(slotKey, grp);
        groups.push(grp);
      }
      grp.items.push(mk);
    });

    const totalGroups = groups.length;
    const lastGrpIdx = totalGroups - 1;
    return groups.map((grp, idx) => {
      if (grp.items.length > 1) {
        const netPnl = grp.items.reduce((acc, it) => acc + Number(it.pnl || 0), 0);
        return {
          time: grp.time,
          position: grp.position,
          color: netPnl >= 0 ? '#3fd97f' : '#ff5c6c',
          shape: 'circle',
          text: `x${grp.items.length}`,
        };
      }
      const mk = grp.items[0];
      const showLabel = (idx === lastGrpIdx) && (totalGroups <= 2);
      return {
        time: mk.time,
        position: grp.position,
        color: mk.color,
        shape: mk.shape,
        text: showLabel ? (mk.short_text || mk.text || '') : '',
      };
    });
  }

  function formatOhlcHtml(bar) {
    if (!bar) return '';
    const cls = bar.close >= bar.open ? 'green' : 'red';
    return `<span class="muted">O</span> <b class="${cls}">${fmtNum(bar.open)}</b> `
      + `<span class="muted">H</span> <b class="${cls}">${fmtNum(bar.high)}</b> `
      + `<span class="muted">L</span> <b class="${cls}">${fmtNum(bar.low)}</b> `
      + `<span class="muted">C</span> <b class="${cls}">${fmtNum(bar.close)}</b>`;
  }

  function selectWindowTrades(trades, markers) {
    const hasFlag = (trades || []).some((t) => typeof t.in_window === 'boolean');
    const inWindow = hasFlag ? trades.filter((t) => t.in_window) : (trades || []);
    const outOfWindow = hasFlag ? (trades.length - inWindow.length) : 0;
    const list = inWindow.length ? inWindow : ((markers || []).length ? markers : (trades || []));
    return { list, count: list.length, outOfWindow };
  }

  function buildClosedTradesPopoverHtml(trades, engineLabel, outOfWindowCount) {
    if (!trades || !trades.length) return '';
    const rows = trades.map((t) => {
      const win = Number(t.pnl || 0) >= 0;
      const sign = win ? '+' : '-';
      const dtLbl = t.et_date || String(t.ict_time || '').slice(0, 16);
      const pxStr = (t.entry_price != null && t.exit_price != null)
        ? `${fmtNum(t.entry_price)} &rarr; ${fmtNum(t.exit_price)}`
        : '';
      return `<tr>
        <td class="muted">${escHtml(dtLbl)}</td>
        <td><b>${escHtml(t.engine === 'swing' ? 'SW' : 'DT')}</b> ${escHtml(t.direction || '')}</td>
        <td class="num">${pxStr}</td>
        <td class="num ${win ? 'green' : 'red'}"><b>${sign}$${fmtNum(Math.abs(Number(t.pnl || 0)))}</b></td>
        <td class="muted">P:${escHtml(t.plan_grade || '-')}/E:${escHtml(t.exec_grade || '-')}</td>
      </tr>`;
    }).join('');
    const extraFoot = outOfWindowCount > 0
      ? `<div class="muted" style="margin-top:5px;font-size:10px">+${outOfWindowCount} earlier closed trade${outOfWindowCount > 1 ? 's' : ''} outside visible window</div>`
      : '';
    return `<div class="ch-pop-hdr">
        <span><b>${trades.length} ${escHtml(engineLabel)} closed</b> <span class="muted">(Plan / Exec Grade)</span></span>
        <button class="ch-pop-close" title="Close">&times;</button>
      </div>
      <table class="ch-pop-tbl">
        <thead><tr><th>Date</th><th>Side</th><th>Entry &rarr; Exit</th><th>P&amp;L</th><th>Grade</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>${extraFoot}`;
  }

  function applyOverlaysToInstance(inst, data) {
    // Clear existing price lines
    (inst.priceLines || []).forEach((pl) => {
      try { inst.candleSeries.removePriceLine(pl); } catch (e) { /* ignore */ }
    });
    inst.priceLines = [];

    if (!cs.prefs.ind.bot) {
      inst.candleSeries.setMarkers([]);
      return;
    }

    const { levels, markers } = filterOverlayForMode(data);
    // Distinct non-candle colors so price lines never blend into green/red wicks:
    // ENTRY = Royal Blue (#6c8cff), TP = Cyan (#22d3ee), STOP/TRAIL = Amber-Orange (#fb923c)
    levels.forEach((lv) => {
      const prefix = lv.engine === 'swing' ? 'SW' : 'DT';
      if (lv.entry) {
        inst.priceLines.push(inst.candleSeries.createPriceLine({
          price: Number(lv.entry), color: '#6c8cff', lineWidth: 1, lineStyle: 0,
          axisLabelVisible: true, title: `${prefix} ENTRY`,
        }));
      }
      const stopVal = lv.trail || lv.stop;
      if (stopVal) {
        inst.priceLines.push(inst.candleSeries.createPriceLine({
          price: Number(stopVal), color: '#fb923c', lineWidth: 1, lineStyle: 2,
          axisLabelVisible: true, title: `${prefix} ${lv.trail ? 'TRAIL' : 'STOP'}`,
        }));
      }
      if (lv.tp) {
        inst.priceLines.push(inst.candleSeries.createPriceLine({
          price: Number(lv.tp), color: '#22d3ee', lineWidth: 1, lineStyle: 2,
          axisLabelVisible: true, title: `${prefix} TP`,
        }));
      }
    });

    inst.candleSeries.setMarkers(buildCleanChartMarkers(markers));
  }

  function updateTileHeader(tile, data, idx) {
    const sum = data.summary || {};
    const chg = Number(sum.change_pct || 0);
    const pxEl = tile.querySelector('.ch-px');
    if (pxEl) {
      pxEl.textContent = `$${fmtNum(sum.last)}`;
      pxEl.classList.remove('muted');
    }
    const chgEl = tile.querySelector('.ch-chg');
    if (chgEl) {
      chgEl.textContent = `${chg >= 0 ? '+' : ''}${fmtNum(chg)}%`;
      chgEl.className = `num ch-chg small ${chg >= 0 ? 'green' : 'red'}`;
    }
    const rsiEl = tile.querySelector('.ch-rsi');
    if (rsiEl && sum.rsi14 !== null && sum.rsi14 !== undefined) {
      rsiEl.textContent = `RSI ${fmtNum(sum.rsi14, 0)}`;
      rsiEl.className = `ch-rsi small ${sum.rsi14 >= 70 ? 'red' : (sum.rsi14 <= 30 ? 'green' : 'muted')}`;
    }
    const secEl = tile.querySelector('.ch-sec');
    if (secEl) secEl.textContent = data.sector || '';

    const botPill = tile.querySelector('.ch-bot-pill');
    const popEl = tile.querySelector('.ch-trade-popover');
    if (!botPill) return;

    const { levels, markers, trades } = filterOverlayForMode(data);
    const mMode = cs.prefs.mode || 'all';
    const engLbl = mMode === 'swing' ? 'SW' : (mMode === 'daytrade' ? 'DT' : 'bot');
    const staleHtml = data.stale ? '<span class="badge WARN" title="Showing last cached candles">STALE</span> ' : '';

    if (levels.length > 0) {
      const lv = levels[0];
      const upnl = lv.unrealized_pnl != null ? ` ${lv.unrealized_pnl >= 0 ? '+' : '-'}$${fmtNum(Math.abs(lv.unrealized_pnl))}` : '';
      botPill.innerHTML = `${staleHtml}<span class="badge PASS">${escHtml(lv.engine === 'swing' ? 'SW' : 'DT')} OPEN${escHtml(upnl)}</span>`;
      if (popEl) { popEl.innerHTML = ''; popEl.classList.remove('open'); }
    } else if (markers.length > 0 || trades.length > 0) {
      const { list: listForPop, count: closedCnt, outOfWindow } = selectWindowTrades(trades, markers);
      botPill.innerHTML = `${staleHtml}<button type="button" class="ch-closed-badge" data-idx="${idx}" title="Click to inspect ${closedCnt} closed ${engLbl} trade(s) in window">${closedCnt} ${engLbl} closed</button>`;
      if (popEl) {
        popEl.innerHTML = buildClosedTradesPopoverHtml(listForPop, engLbl, outOfWindow);
        const closeBtn = popEl.querySelector('.ch-pop-close');
        if (closeBtn) {
          closeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            popEl.classList.remove('open');
          });
        }
      }
      const badgeBtn = botPill.querySelector('.ch-closed-badge');
      if (badgeBtn && popEl) {
        badgeBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          const wasOpen = popEl.classList.contains('open');
          document.querySelectorAll('.ch-trade-popover.open').forEach((p) => p.classList.remove('open'));
          if (!wasOpen) popEl.classList.add('open');
        });
      }
    } else {
      botPill.innerHTML = staleHtml;
      if (popEl) { popEl.innerHTML = ''; popEl.classList.remove('open'); }
    }
  }

  function mountSingleChart(idx, tile, container, payload, minH) {
    if (!window.LightweightCharts) {
      container.innerHTML = '<div class="err small">Chart engine not loaded. Reload page.</div>';
      return null;
    }
    container.innerHTML = '<div class="ch-ohlc-bar num"></div>';
    const ohlcEl = container.querySelector('.ch-ohlc-bar');
    const w = Math.max(200, container.clientWidth || 320);
    const h = Math.max(180, container.clientHeight || minH);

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
        scaleMargins: { top: 0.10, bottom: cs.prefs.ind.vol ? 0.22 : 0.08 },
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

    let volSeries = null;
    if (cs.prefs.ind.vol && (payload.volume || []).length) {
      volSeries = chart.addHistogramSeries({
        priceFormat: { type: 'volume' },
        priceScaleId: 'vol',
      });
      chart.priceScale('vol').applyOptions({
        scaleMargins: { top: 0.80, bottom: 0.0 },
      });
      volSeries.setData(payload.volume);
    }

    const ind = payload.indicators || {};
    const lineSeries = {};
    const addLine = (key, data, color, width, style) => {
      if (!data || !data.length) return;
      const s = chart.addLineSeries({
        color,
        lineWidth: width,
        lineStyle: style || 0,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
        title: '',
      });
      s.setData(data);
      lineSeries[key] = s;
    };

    if (cs.prefs.ind.ema9) addLine('ema9', ind.ema9, '#38bdf8', 1, 0);
    if (cs.prefs.ind.ema20) addLine('ema20', ind.ema20, '#f59e0b', 1, 0);
    if (cs.prefs.ind.sma50) addLine('sma50', ind.sma50, '#a855f7', 1, 0);
    if (cs.prefs.ind.vwap && payload.is_intraday) addLine('vwap', ind.vwap, '#ec4899', 1, 2);

    const inst = {
      idx,
      symbol: payload.symbol,
      tf: payload.tf,
      tile,
      wrap: container,
      chart,
      candleSeries,
      volSeries,
      lineSeries,
      priceLines: [],
      ro: null,
      ohlcEl,
      lastPayload: payload,
    };

    applyOverlaysToInstance(inst, payload);

    // Crosshair OHLC Legend
    const candles = payload.candles || [];
    if (ohlcEl && candles.length) {
      ohlcEl.innerHTML = formatOhlcHtml(candles[candles.length - 1]);
    }
    chart.subscribeCrosshairMove((param) => {
      if (!inst.ohlcEl) return;
      const latest = (inst.lastPayload && inst.lastPayload.candles) || [];
      if (!param || !param.time || !param.seriesData) {
        inst.ohlcEl.innerHTML = latest.length ? formatOhlcHtml(latest[latest.length - 1]) : '';
        return;
      }
      const bar = param.seriesData.get(candleSeries);
      if (bar && bar.open !== undefined) {
        inst.ohlcEl.innerHTML = formatOhlcHtml(bar);
      } else if (latest.length) {
        inst.ohlcEl.innerHTML = formatOhlcHtml(latest[latest.length - 1]);
      }
    });

    chart.timeScale().fitContent();

    if (typeof ResizeObserver !== 'undefined') {
      inst.ro = new ResizeObserver(() => {
        const nw = container.clientWidth;
        const nh = Math.max(180, container.clientHeight || minH);
        if (nw > 40) chart.applyOptions({ width: nw, height: nh });
      });
      inst.ro.observe(container);
    }

    return inst;
  }

  function updateInstanceInPlace(inst, data) {
    inst.lastPayload = data;
    inst.candleSeries.setData(data.candles || []);
    if (inst.volSeries && (data.volume || []).length) {
      inst.volSeries.setData(data.volume);
    }
    const ind = data.indicators || {};
    Object.entries(inst.lineSeries || {}).forEach(([k, series]) => {
      if (ind[k] && ind[k].length) {
        series.setData(ind[k]);
      }
    });
    applyOverlaysToInstance(inst, data);
    const candles = data.candles || [];
    if (inst.ohlcEl && candles.length) {
      inst.ohlcEl.innerHTML = formatOhlcHtml(candles[candles.length - 1]);
    }
    updateTileHeader(inst.tile, data, inst.idx);
  }

  // ------------------------------------------------------------------ Batch & Single Fetchers
  async function fetchSingleCandle(sym, tf, signal) {
    const opts = { credentials: 'same-origin', cache: 'no-store' };
    if (signal) opts.signal = signal;
    const res = await fetch(`/api/candles?symbol=${encodeURIComponent(sym)}&tf=${encodeURIComponent(tf)}&limit=240`, opts);
    const body = await res.json();
    if (!res.ok || !body.ok) throw new Error(body.error || `HTTP ${res.status}`);
    cs.payloadCache[`${sym}|${tf}`] = { ts: Date.now(), data: body };
    return body;
  }

  async function fetchBatchCandles(symbols, tf, force, signal) {
    const ttlMs = (AUTO_MS_BY_TF[tf] || 15000) - 2000;
    const result = {};
    const missing = [];
    const now = Date.now();
    symbols.forEach((sym) => {
      const k = `${sym}|${tf}`;
      if (!force && cs.payloadCache[k] && (now - cs.payloadCache[k].ts) < ttlMs) {
        result[sym] = cs.payloadCache[k].data;
      } else {
        missing.push(sym);
      }
    });
    if (!missing.length) return result;

    // Single HTTP batch request for all missing symbols on this page
    try {
      const qs = encodeURIComponent(missing.join(','));
      const opts = { credentials: 'same-origin', cache: 'no-store' };
      if (signal) opts.signal = signal;
      const res = await fetch(`/api/candles/batch?symbols=${qs}&tf=${encodeURIComponent(tf)}&limit=240`, opts);
      const body = await res.json();
      if (res.ok && body && body.ok && body.items) {
        const tsNow = Date.now();
        missing.forEach((sym) => {
          const item = body.items[sym];
          if (item && item.ok) {
            cs.payloadCache[`${sym}|${tf}`] = { ts: tsNow, data: item };
            result[sym] = item;
          } else {
            result[sym] = item || { ok: false, error: 'no_data', symbol: sym };
          }
        });
        return result;
      }
    } catch (e) {
      if (e && e.name === 'AbortError') throw e;
      // Fall back to individual /api/candles calls below
    }

    const q = missing.slice();
    const workers = Array.from({ length: Math.min(4, q.length) }, async () => {
      while (q.length) {
        if (signal && signal.aborted) return;
        const sym = q.shift();
        try {
          result[sym] = await fetchSingleCandle(sym, tf, signal);
        } catch (err) {
          if (err && err.name === 'AbortError') throw err;
          result[sym] = { ok: false, error: err.message || 'fetch_failed', symbol: sym };
        }
      }
    });
    await Promise.all(workers);
    return result;
  }

  function updateSyncTimestamp() {
    const el = document.getElementById('ch-auto-btn');
    if (!el) return;
    const sec = Math.round((AUTO_MS_BY_TF[cs.prefs.tf] || 15000) / 1000);
    const tStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    el.innerHTML = `<i class="ch-ind-dot"></i>AUTO ${sec}s`;
    el.title = cs.prefs.autoRefresh ? `Auto-refreshing candles & overlays every ${sec}s (last sync ${tStr})` : 'Auto-refresh paused (click to resume)';
    el.classList.toggle('on', !!cs.prefs.autoRefresh);
  }

  async function refreshVisibleInPlace(isManual) {
    const entries = Object.values(cs.tileMap);
    if (!entries.length) return false;
    // Drop overlapping automatic timer ticks while a refresh is already in flight
    if (!isManual && cs.inflightRefresh) return false;
    // Manual refresh supersedes any slower in-flight request cleanly
    if (isManual && cs.refreshAbort) {
      try { cs.refreshAbort.abort(); } catch (e) { /* ignore */ }
    }
    const controller = (typeof AbortController !== 'undefined') ? new AbortController() : null;
    const myGen = cs.renderGen;
    const mySeq = ++cs.refreshSeq;
    cs.refreshAbort = controller;

    const tf = cs.prefs.tf;
    const syms = Array.from(new Set(entries.map((e) => e.symbol)));

    const run = (async () => {
      try {
        const batch = await fetchBatchCandles(syms, tf, true, controller ? controller.signal : undefined);
        // Monotonic guard: stale response can NEVER overwrite newer grid render or newer refresh
        if (myGen !== cs.renderGen || mySeq !== cs.refreshSeq) return false;
        entries.forEach((inst) => {
          const data = batch[inst.symbol];
          if (data && data.ok && cs.tileMap[inst.idx] === inst) {
            updateInstanceInPlace(inst, data);
          }
        });
        updateSyncTimestamp();
        return true;
      } catch (err) {
        if (err && err.name === 'AbortError') return false;
        return false;
      } finally {
        if (cs.refreshSeq === mySeq) {
          cs.inflightRefresh = null;
          cs.refreshAbort = null;
        }
      }
    })();

    cs.inflightRefresh = run;
    return run;
  }

  async function renderGrid(forceFetch) {
    const gridEl = document.getElementById('ch-grid');
    if (!gridEl) return;
    destroyCharts();
    const myGen = ++cs.renderGen;
    const spec = cs.maximizedSym ? GRIDS[0] : gridSpec(cs.prefs.grid);
    const symbols = getVisibleSymbols();

    const pool = getActivePool();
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
        <div class="ch-trade-popover"></div>
      </div>`).join('');

    gridEl.querySelectorAll('.ch-tile').forEach((tile) => {
      tile.addEventListener('click', (e) => {
        if (e.target.closest('.ch-max-btn') || e.target.closest('.ch-closed-badge') || e.target.closest('.ch-trade-popover')) return;
        document.querySelectorAll('.ch-trade-popover.open').forEach((p) => p.classList.remove('open'));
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

    const batch = await fetchBatchCandles(symbols, cs.prefs.tf, !!forceFetch);
    if (myGen !== cs.renderGen) return;

    symbols.forEach((sym, idx) => {
      const tile = gridEl.querySelector(`.ch-tile[data-idx="${idx}"]`);
      if (!tile) return;
      const wrap = tile.querySelector('.ch-canvas-wrap');
      const data = batch[sym];
      if (!data || !data.ok) {
        const msg = (data && data.error) ? data.error : 'unavailable';
        wrap.innerHTML = `<div class="ch-loading red small">Failed ${escHtml(sym)}: ${escHtml(msg)}</div>`;
        return;
      }
      updateTileHeader(tile, data, idx);
      const inst = mountSingleChart(idx, tile, wrap, data, spec.minH);
      if (inst) cs.tileMap[idx] = inst;
    });

    updateSyncTimestamp();
    startAutoRefresh();
  }

  function renderShell(el) {
    const presets = (cs.wlData && cs.wlData.presets) || [];
    const cnt = (cs.wlData && cs.wlData.counts) || { total: 0, daytrade: 39, swing: 29 };
    const isDaily = cs.prefs.tf === '1D';
    const vw = window.innerWidth || 1440;
    const indDefs = [
      ['ema9', 'EMA 9', '#38bdf8', false],
      ['ema20', 'EMA 20', '#f59e0b', false],
      ['sma50', 'SMA 50', '#a855f7', false],
      ['vwap', 'VWAP', '#ec4899', isDaily],
      ['vol', 'VOL', '#8a8aa0', false],
      ['bot', 'BOT OVERLAY', '#6c8cff', false],
    ];
    const autoSec = Math.round((AUTO_MS_BY_TF[cs.prefs.tf] || 15000) / 1000);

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
            ${GRIDS.map((g) => {
              const tooNarrow = vw < g.minViewportW;
              return `<button data-grid="${g.id}" class="${cs.prefs.grid === g.id ? 'on' : ''} ${tooNarrow ? 'disabled' : ''}" ${tooNarrow ? `disabled title="Needs wider viewport (>= ${g.minViewportW}px)"` : ''}>${g.label}</button>`;
            }).join('')}
          </div>
          <span class="ch-sep"></span>
          <div class="row" id="ch-ind-row" style="gap:4px">
            ${indDefs.map(([k, lbl, col, isDisabled]) => {
              const onCls = (!isDisabled && cs.prefs.ind[k]) ? 'on' : '';
              const disAttr = isDisabled ? 'disabled title="VWAP is intraday only (1m–1h)"' : '';
              return `<button data-ind="${k}" class="ch-ind-btn ${onCls} ${isDisabled ? 'disabled' : ''}" style="--ind-col:${col}" ${disAttr}><i class="ch-ind-dot"></i>${lbl}</button>`;
            }).join('')}
          </div>
          <span class="spacer"></span>
          <div class="row" style="gap:4px">
            <button id="ch-auto-btn" class="ch-ind-btn ${cs.prefs.autoRefresh ? 'on' : ''}" style="--ind-col:#3fd97f" title="Toggle silent in-place auto-refresh"><i class="ch-ind-dot"></i>AUTO ${autoSec}s</button>
            <button id="ch-prev-page" class="ch-tool-btn" title="Previous Page">&lsaquo;</button>
            <span id="ch-page-info" class="small muted num" style="min-width:44px;text-align:center">1/1</span>
            <button id="ch-next-page" class="ch-tool-btn" title="Next Page">&rsaquo;</button>
            <button id="ch-refresh" class="ch-tool-btn" title="Refresh Candles In-Place">&#x21bb;</button>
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
          <div class="hint" style="margin-top:6px">Click ticker to load into blue-highlighted tile. Click <b>closed</b> badge for trade details. 100% read-only.</div>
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
        // Re-render shell so VWAP button disabled state & AUTO interval label update cleanly
        renderShell(el);
        renderGrid(false);
      });
    });

    document.querySelectorAll('#ch-grid-seg button').forEach((b) => {
      b.addEventListener('click', () => {
        if (b.disabled) return;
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
        if (b.disabled) return;
        const k = b.dataset.ind;
        cs.prefs.ind[k] = !cs.prefs.ind[k];
        savePrefs(cs.prefs);
        b.classList.toggle('on', cs.prefs.ind[k]);
        renderGrid(false);
      });
    });

    document.getElementById('ch-auto-btn').addEventListener('click', () => {
      cs.prefs.autoRefresh = !cs.prefs.autoRefresh;
      savePrefs(cs.prefs);
      updateSyncTimestamp();
      if (cs.prefs.autoRefresh) startAutoRefresh();
      else stopAutoRefresh();
    });

    document.getElementById('ch-prev-page').addEventListener('click', () => {
      if (cs.prefs.page > 0) { cs.prefs.page--; savePrefs(cs.prefs); renderGrid(false); renderWatchlistRows(); }
    });
    document.getElementById('ch-next-page').addEventListener('click', () => {
      cs.prefs.page++; savePrefs(cs.prefs); renderGrid(false); renderWatchlistRows();
    });
    document.getElementById('ch-refresh').addEventListener('click', () => {
      if (Object.keys(cs.tileMap).length) refreshVisibleInPlace(true);
      else renderGrid(true);
    });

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
      await renderGrid(false);
    } else if (silent && Object.keys(cs.tileMap).length) {
      await refreshVisibleInPlace(false);
    } else {
      await renderGrid(false);
    }
  }

  window.ChartsTerminal = {
    load: loadCharts,
    destroy: destroyCharts,
    refreshInPlace: refreshVisibleInPlace,
    openSymbol: function (sym) {
      if (sym) {
        cs.maximizedSym = String(sym).toUpperCase();
      }
      if (typeof window.showTab === 'function') window.showTab('charts');
    },
    _internals: {
      state: cs,
      buildCleanChartMarkers,
      filterOverlayForMode,
      selectWindowTrades,
      buildClosedTradesPopoverHtml,
      refreshVisibleInPlace,
      abortInflightRefresh,
    },
  };
})();
