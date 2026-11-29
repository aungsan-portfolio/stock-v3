"""
tests/test_wave4_charts.py - Unit, math-accuracy, caching, batch-download, contract,
and AST read-only guard tests for the Wave 4 Local Multi-Chart Pro Terminal.
"""
from __future__ import annotations

import ast
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import chart_data
import copilot_state as cs
import web_api

REPO_ROOT = Path(__file__).resolve().parent.parent


def _synthetic_ohlcv(
    bars: int = 80,
    freq: str = "5min",
    start_px: float = 320.0,
    start_ts: str = "2026-11-27 14:30:00",
) -> pd.DataFrame:
    idx = pd.date_range(start_ts, periods=bars, freq=freq, tz="UTC")
    rng = np.random.default_rng(42)
    closes = start_px + np.cumsum(rng.normal(0.05, 0.35, size=bars))
    opens = np.concatenate([[start_px], closes[:-1]])
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0.2, 0.1, size=bars))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0.2, 0.1, size=bars))
    vols = rng.integers(10_000, 150_000, size=bars).astype(float)
    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
        index=idx,
    )


def _multi_ticker_download_df(symbols: list[str], bars: int = 70, freq: str = "5min") -> pd.DataFrame:
    frames = {}
    for i, sym in enumerate(symbols):
        frames[sym] = _synthetic_ohlcv(bars=bars, freq=freq, start_px=100.0 + i * 25.0)
    return pd.concat(frames, axis=1)


class TestChartWatchlistsAndMath:
    def setup_method(self):
        chart_data.clear_candle_cache()

    def test_bot_watchlists_sync_daytrade_and_swing_us_stocks_only(self):
        wl = chart_data.get_bot_watchlists(REPO_ROOT)
        assert wl["read_only"] is True
        assert wl["counts"]["daytrade"] >= 39
        assert wl["counts"]["swing"] >= 29
        syms = {it["symbol"] for it in wl["items"]}
        for expected in ("NVDA", "SPY", "ETN", "XLV", "XLF", "XLU", "CEG", "WMT", "^VIX"):
            assert expected in syms, f"missing {expected}"
        for banned_crypto in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BTC-USD"):
            assert banned_crypto not in syms
        preset_ids = {p["id"] for p in wl["presets"]}
        assert {"recent", "recent_swing", "open", "macro", "non_chip", "daytrade", "swing", "chips"}.issubset(preset_ids)

    def test_stale_swing_risk_store_excluded_from_live_chart_overlays(self):
        rows = [
            {"symbol": "XLV", "source": "data/swing_position_risk.json (risk store; not a live broker quote)"},
            {"symbol": "ETN", "source": "data/live_positions_daytrade_PA3UODIC5JTA.json (orchestrator_live_cycle)"},
        ]
        live = chart_data._live_positions_only(rows)
        assert [r["symbol"] for r in live] == ["ETN"]

    def test_symbol_and_timeframe_validation(self):
        assert chart_data.normalize_chart_symbol("etn") == "ETN"
        assert chart_data.normalize_chart_symbol("$XLV") == "XLV"
        assert chart_data.normalize_chart_symbol("VIX") == "^VIX"
        assert chart_data.normalize_chart_symbol("^VIX") == "^VIX"
        assert chart_data.normalize_chart_symbol("../etc/passwd") is None
        assert chart_data.normalize_chart_symbol("SPY;DROP") is None
        assert chart_data.normalize_timeframe("1d") == "1D"
        assert chart_data.normalize_timeframe("5m") == "5m"
        assert chart_data.normalize_timeframe("99m") == "5m"

    def test_indicator_values_ema_sma_rsi_vwap_exact_math(self):
        df = _synthetic_ohlcv(bars=90, freq="5min", start_px=320.0)
        df_dup = pd.concat([df, df.iloc[[-1]]])
        res = chart_data.get_candles(
            "ETN", tf="5m", limit=60, base=REPO_ROOT,
            fetcher=lambda s, tf: (df_dup, "synthetic"),
        )
        assert res["ok"] is True
        assert res["summary"]["bars"] == 60
        times = [c["time"] for c in res["candles"]]
        assert times == sorted(set(times)), "timestamps must be strictly increasing"

        # Verify actual numeric indicator values against direct ground-truth calculations
        expected_ema9 = df["Close"].ewm(span=9, adjust=False).mean().iloc[-1]
        expected_ema20 = df["Close"].ewm(span=20, adjust=False).mean().iloc[-1]
        expected_sma50 = df["Close"].rolling(50).mean().iloc[-1]
        expected_rsi = chart_data._compute_rsi(df["Close"], 14).iloc[-1]
        expected_vwap = chart_data._compute_intraday_vwap(df).iloc[-1]

        assert res["indicators"]["ema9"][-1]["value"] == pytest.approx(round(float(expected_ema9), 4), abs=1e-4)
        assert res["indicators"]["ema20"][-1]["value"] == pytest.approx(round(float(expected_ema20), 4), abs=1e-4)
        assert res["indicators"]["sma50"][-1]["value"] == pytest.approx(round(float(expected_sma50), 4), abs=1e-4)
        assert res["indicators"]["vwap"][-1]["value"] == pytest.approx(round(float(expected_vwap), 4), abs=1e-4)
        assert res["summary"]["rsi14"] == pytest.approx(round(float(expected_rsi), 1), abs=0.1)

    def test_1m_change_pct_uses_prior_ny_session_close_before_limit_slice(self):
        # Day 1 (Nov 26 EST): closes at 100.00
        day1_idx = pd.date_range("2026-11-26 19:00:00", periods=60, freq="1min", tz="UTC")
        day1 = pd.DataFrame(
            {"Open": 99.5, "High": 100.5, "Low": 99.0, "Close": 100.0, "Volume": 5000.0},
            index=day1_idx,
        )
        # Day 2 (Nov 27 EST): 260 1m bars starting at 104.00 and ending at 105.00.
        # Slicing to limit=240 excludes Day 1 completely from `w`, so prior close MUST come from `work`!
        day2_idx = pd.date_range("2026-11-27 14:30:00", periods=260, freq="1min", tz="UTC")
        closes_d2 = np.linspace(104.0, 105.0, 260)
        day2 = pd.DataFrame(
            {"Open": closes_d2 - 0.05, "High": closes_d2 + 0.1, "Low": closes_d2 - 0.1, "Close": closes_d2, "Volume": 6000.0},
            index=day2_idx,
        )
        full_df = pd.concat([day1, day2])

        res = chart_data.get_candles(
            "XLV", tf="1m", limit=240, base=REPO_ROOT,
            fetcher=lambda s, tf: (full_df, "synthetic_1m"),
        )
        assert res["ok"] is True
        assert res["summary"]["bars"] == 240
        assert res["summary"]["prev_ref"] == 100.0
        assert res["summary"]["last"] == 105.0
        assert res["summary"]["change_pct"] == 5.0  # vs prior NY close 100.0, NOT vs bar-0 104.08!

    def test_intraday_marker_floor_snap_never_lands_on_future_bar_and_drops_out_of_window(self):
        df = _synthetic_ohlcv(bars=30, freq="5min", start_px=180.0, start_ts="2026-11-27 14:30:00")
        bar0_ep = int(pd.Timestamp("2026-11-27 14:30:00", tz="UTC").timestamp())
        bar1_ep = int(pd.Timestamp("2026-11-27 14:35:00", tz="UTC").timestamp())

        fake_trades = {
            "trades": {
                "daytrade_operational": [
                    # Fill at 14:34:50 UTC (10s BEFORE 14:35 bar) MUST floor-snap to 14:30 bar, NOT 14:35!
                    SimpleNamespace(
                        symbol="XLV", engine="daytrade", timestamp="2026-11-27T14:34:50Z",
                        ict_time="2026-11-27 21:34", et_date="2026-11-27", direction="LONG",
                        entry_price=180.0, exit_price=181.0, stop_price=179.0, target_price=182.0,
                        qty=10, pnl=10.0, exit_reason="tp", plan_grade="A", exec_grade="E1", strategy="CANDLESTICK",
                    ),
                    # Out-of-window fill 25m BEFORE first candle MUST be excluded (no edge clamping)
                    SimpleNamespace(
                        symbol="XLV", engine="daytrade", timestamp="2026-11-27T14:05:00Z",
                        ict_time="2026-11-27 21:05", et_date="2026-11-27", direction="LONG",
                        entry_price=179.0, exit_price=179.5, stop_price=178.0, target_price=180.0,
                        qty=10, pnl=5.0, exit_reason="tp", plan_grade="B", exec_grade="E1", strategy="CANDLESTICK",
                    ),
                ],
                "swing": [
                    SimpleNamespace(
                        symbol="XLV", engine="swing", timestamp="2026-11-27T14:35:10Z",
                        ict_time="2026-11-27 21:35", et_date="2026-11-27", direction="LONG",
                        entry_price=180.5, exit_price=181.5, stop_price=178.0, target_price=185.0,
                        qty=5, pnl=5.0, exit_reason="tp", plan_grade="B", exec_grade="E1", strategy="SWING",
                    ),
                ],
            }
        }

        with patch.object(cs, "get_lane_data", return_value=fake_trades), \
             patch.object(cs, "load_daytrade_positions", return_value=[]), \
             patch.object(cs, "load_swing_positions", return_value=[]):
            res = chart_data.get_candles(
                "XLV", tf="5m", limit=30, base=REPO_ROOT,
                fetcher=lambda s, tf: (df, "synthetic_5m"),
            )

        dt_markers = [m for m in res["bot_markers"] if m["engine"] == "daytrade"]
        sw_markers = [m for m in res["bot_markers"] if m["engine"] == "swing"]
        assert len(dt_markers) == 1, "out-of-window marker must be excluded"
        assert dt_markers[0]["time"] == bar0_ep, "14:34:50 fill must floor-snap to 14:30 bar, never future 14:35"
        assert len(sw_markers) == 1
        assert sw_markers[0]["time"] == bar1_ep
        in_win_dt = [tr for tr in res["bot_trades"] if tr["engine"] == "daytrade" and tr["in_window"]]
        out_win_dt = [tr for tr in res["bot_trades"] if tr["engine"] == "daytrade" and not tr["in_window"]]
        assert len(in_win_dt) == 1 and len(out_win_dt) == 1

    def test_get_candles_daily_omits_intraday_vwap_and_uses_date_strings(self):
        df = _synthetic_ohlcv(bars=70, freq="1D", start_px=180.0)
        res = chart_data.get_candles(
            "XLV", tf="1D", limit=50, base=REPO_ROOT,
            fetcher=lambda s, tf: (df, "synthetic_1d"),
        )
        assert res["ok"] is True
        assert res["is_intraday"] is False
        assert res["indicators"]["vwap"] == []
        assert isinstance(res["candles"][0]["time"], str)
        assert len(res["candles"][0]["time"]) == 10


class TestCachingBatchAndReadOnlyGuard:
    @pytest.fixture(autouse=True)
    def _open_mode(self, monkeypatch):
        monkeypatch.delenv("DASHBOARD_PASSCODE_HASH", raising=False)
        monkeypatch.setattr(chart_data, "_RETRY_BACKOFFS", (0.0, 0.0))
        web_api.reset_auth_state()
        chart_data.clear_candle_cache()
        self.client = TestClient(web_api.app)

    def test_overlay_cache_decoupled_from_daily_candle_cache(self):
        df = _synthetic_ohlcv(bars=70, freq="1D", start_px=320.0)
        fetch_calls = {"n": 0}

        def fake_fetch(sym, tf):
            fetch_calls["n"] += 1
            return df, "mock_1d"

        live_pos_state = {"rows": []}
        with patch.object(chart_data, "_fetch_yf_ohlcv", side_effect=fake_fetch), \
             patch.object(cs, "load_daytrade_positions", side_effect=lambda b: live_pos_state["rows"]), \
             patch.object(cs, "load_swing_positions", return_value=[]):
            r1 = chart_data.get_candles("ETN", tf="1D", limit=50, base=REPO_ROOT)
            assert r1["ok"] is True
            assert r1["bot_levels"] == []
            assert fetch_calls["n"] == 1

            # Mutating returned payload must NOT corrupt OHLCV cache
            r1["summary"]["last"] = -999.0

            # Position opens while 1D OHLCV cache (300s TTL) is still warm; overlay expires after 5s
            live_pos_state["rows"] = [{
                "symbol": "ETN",
                "source": "data/live_positions_daytrade_PA3UODIC5JTA.json (live)",
                "entry": 321.0,
                "stop": 318.0,
                "tp": 327.0,
                "unrealized_pnl": 15.0,
            }]
            chart_data.clear_overlay_cache()

            r2 = chart_data.get_candles("ETN", tf="1D", limit=50, base=REPO_ROOT)
            assert fetch_calls["n"] == 1, "1D OHLCV cache must still be reused"
            assert r2["summary"]["last"] != -999.0, "defensive copy must protect cached summary"
            assert len(r2["bot_levels"]) == 1
            assert r2["bot_levels"][0]["entry"] == 321.0

    def test_single_flight_dedupes_concurrent_misses(self):
        df = _synthetic_ohlcv(bars=70, freq="5min", start_px=150.0)
        calls = {"n": 0}

        def slow_fetch(sym, tf):
            calls["n"] += 1
            time.sleep(0.08)
            return df, "slow_mock"

        results = []
        with patch.object(chart_data, "_fetch_yf_ohlcv", side_effect=slow_fetch):
            threads = [
                threading.Thread(target=lambda: results.append(chart_data.get_candles("NVDA", tf="5m", limit=60, base=REPO_ROOT)))
                for _ in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        assert len(results) == 4
        assert all(r["ok"] for r in results)
        assert calls["n"] == 1, f"expected single-flight 1 fetch, got {calls['n']}"

    def test_batch_endpoint_single_yf_download_and_cache_reuse(self):
        syms = ["XLV", "GE", "UBER", "ETN"]
        multi_df = _multi_ticker_download_df(syms, bars=70, freq="5min")
        dl_calls = []

        def fake_download(*args, **kwargs):
            dl_calls.append(kwargs)
            return multi_df

        with patch("yfinance.download", side_effect=fake_download):
            r1 = self.client.get("/api/candles/batch?symbols=XLV,GE,UBER,ETN&tf=5m&limit=60")
            assert r1.status_code == 200
            b1 = r1.json()
            assert b1["ok"] is True
            assert b1["read_only"] is True
            assert b1["batch_fetched"] == 4
            assert b1["cache_hits"] == 0
            assert len(dl_calls) == 1
            assert dl_calls[0]["threads"] is False
            assert set(b1["items"].keys()) == set(syms)
            assert all(b1["items"][s]["ok"] for s in syms)

            # Second identical batch call hits OHLCV cache with zero extra yf.download calls
            r2 = self.client.get("/api/candles/batch?symbols=XLV,GE,UBER,ETN&tf=5m&limit=60")
            assert r2.status_code == 200
            b2 = r2.json()
            assert b2["cache_hits"] == 4
            assert b2["batch_fetched"] == 0
            assert len(dl_calls) == 1

    def test_batch_429_retry_and_stale_cache_fallback(self):
        syms = ["XLV", "ETN"]
        multi_df = _multi_ticker_download_df(syms, bars=70, freq="5min")
        attempts = {"n": 0}

        def flaky_download(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("HTTP 429 Too Many Requests")
            return multi_df

        with patch("yfinance.download", side_effect=flaky_download):
            res = chart_data.get_candles_batch(syms, tf="5m", limit=60, base=REPO_ROOT)
        assert attempts["n"] == 2
        assert all(res["items"][s]["ok"] and not res["items"][s]["stale"] for s in syms)

        # Force cache expiration, then simulate hard Yahoo failure -> stale cache fallback!
        with chart_data._OHLCV_CACHE_LOCK:
            for k in list(chart_data._OHLCV_CACHE.keys()):
                _, entry = chart_data._OHLCV_CACHE[k]
                chart_data._OHLCV_CACHE[k] = (0.0, entry)

        with patch("yfinance.download", side_effect=RuntimeError("HTTP 429 Too Many Requests")):
            res_stale = chart_data.get_candles_batch(syms, tf="5m", limit=60, base=REPO_ROOT)
        assert all(res_stale["items"][s]["ok"] and res_stale["items"][s]["stale"] is True for s in syms)

    def test_process_wide_yf_lock_serializes_cross_timeframe_and_history_calls(self):
        # Concurrent 5m batch + 1D single-symbol calls must NEVER enter yfinance concurrently
        active = {"cur": 0, "max": 0}
        guard = threading.Lock()
        df_5m = _multi_ticker_download_df(["XLV", "ETN"], bars=60, freq="5min")
        df_1d = _synthetic_ohlcv(bars=60, freq="1D", start_px=150.0)

        def fake_download(*args, **kwargs):
            with guard:
                active["cur"] += 1
                active["max"] = max(active["max"], active["cur"])
            time.sleep(0.06)
            with guard:
                active["cur"] -= 1
            return df_5m

        class FakeTicker:
            def __init__(self, sym):
                self.sym = sym
            def history(self, *args, **kwargs):
                with guard:
                    active["cur"] += 1
                    active["max"] = max(active["max"], active["cur"])
                time.sleep(0.06)
                with guard:
                    active["cur"] -= 1
                return df_1d

        out = []
        with patch("yfinance.download", side_effect=fake_download), \
             patch("yfinance.Ticker", side_effect=FakeTicker):
            t1 = threading.Thread(target=lambda: out.append(chart_data.get_candles_batch(["XLV", "ETN"], tf="5m", limit=50, base=REPO_ROOT)))
            t2 = threading.Thread(target=lambda: out.append(chart_data.get_candles("NVDA", tf="1D", limit=50, base=REPO_ROOT)))
            t1.start()
            t2.start()
            t1.join()
            t2.join()

        assert len(out) == 2
        assert active["max"] == 1, f"expected strictly serialized yfinance access, saw {active['max']} concurrent calls"

    def test_static_chart_assets_served(self):
        for path in ("/static/charts.js", "/static/vendor/lightweight-charts.standalone.production.js"):
            r = self.client.get(path)
            assert r.status_code == 200
            assert len(r.content) > 1000

    def test_watchlists_and_single_candles_endpoints(self):
        r_wl = self.client.get("/api/watchlists")
        assert r_wl.status_code == 200
        body_wl = r_wl.json()
        assert body_wl["read_only"] is True
        assert body_wl["counts"]["daytrade"] >= 39

        df = _synthetic_ohlcv(bars=80, freq="5min", start_px=183.5)
        with patch.object(chart_data, "_fetch_yf_ohlcv", return_value=(df, "mock_yf")):
            r_c = self.client.get("/api/candles?symbol=XLV&tf=5m&limit=60")
            assert r_c.status_code == 200
            bc = r_c.json()
            assert bc["ok"] is True
            assert bc["symbol"] == "XLV"
            assert bc["summary"]["bars"] == 60

        r_bad = self.client.get("/api/candles?symbol=BAD$SYM!&tf=5m")
        assert r_bad.status_code == 400
        r_bad_batch = self.client.get("/api/candles/batch?symbols=BAD$SYM!&tf=5m")
        assert r_bad_batch.status_code == 400

    def test_chart_data_has_zero_broker_or_order_mutation_symbols(self):
        forbidden = {"submit_order", "place_order", "flatten_all", "cancel_order", "alpaca_bridge", "ibkr_bridge", "subprocess"}
        tree = ast.parse((REPO_ROOT / "chart_data.py").read_text(encoding="utf-8"), filename="chart_data.py")
        refs = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    refs.update(a.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    refs.update(node.module.split("."))
                for a in node.names:
                    refs.add(a.name)
            elif isinstance(node, ast.Name):
                refs.add(node.id)
            elif isinstance(node, ast.Attribute):
                refs.add(node.attr)
        assert not (refs & forbidden), f"Forbidden symbols in chart_data.py: {sorted(refs & forbidden)}"


class TestChartsFrontendBehaviorViaNode:
    def test_charts_js_same_bar_collapse_count_sync_and_inflight_refresh_race(self):
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            pytest.skip("node not available in PATH")

        charts_js_path = (REPO_ROOT / "web" / "charts.js").as_posix()
        script = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const code = fs.readFileSync(process.env.CHARTS_JS, 'utf8');
const fetchCalls = [];
let fetchImpl = async () => ({ ok: true, json: async () => ({ ok: true, items: {} }) });

const fakeDoc = {
  visibilityState: 'visible',
  getElementById: () => null,
  querySelectorAll: () => [],
};
const sandbox = {
  window: { innerWidth: 1440 },
  document: fakeDoc,
  localStorage: { getItem: () => '{}', setItem: () => {} },
  fetch: (...args) => { fetchCalls.push(args); return fetchImpl(...args); },
  AbortController,
  setInterval: () => 1,
  clearInterval: () => {},
  Date,
  Map,
  Set,
  Math,
  Number,
  String,
  Array,
  Object,
  JSON,
  Promise,
  encodeURIComponent,
  Error,
  console,
};
vm.runInNewContext(code, sandbox, { filename: 'web/charts.js' });
const api = sandbox.window.ChartsTerminal._internals;

(async () => {
  // 1. Same-bar NVDA marker collapse: 6 trades with two losses on 2026-11-10 -> 5 markers, 0 duplicate (time, position)
  const nvdaMarkers = [
    { time: '2026-09-14', engine: 'swing', position: 'aboveBar', color: '#3fd97f', shape: 'arrowDown', pnl: 15.78, short_text: 'SW +$15.78' },
    { time: '2026-10-23', engine: 'swing', position: 'belowBar', color: '#ff5c6c', shape: 'arrowDown', pnl: -228.77, short_text: 'SW -$228.77' },
    { time: '2026-11-06', engine: 'swing', position: 'belowBar', color: '#ff5c6c', shape: 'arrowDown', pnl: -152.76, short_text: 'SW -$152.76' },
    { time: '2026-11-10', engine: 'swing', position: 'belowBar', color: '#ff5c6c', shape: 'arrowDown', pnl: -147.62, short_text: 'SW -$147.62' },
    { time: '2026-11-10', engine: 'swing', position: 'belowBar', color: '#ff5c6c', shape: 'arrowDown', pnl: -133.30, short_text: 'SW -$133.30' },
    { time: '2026-11-12', engine: 'swing', position: 'belowBar', color: '#ff5c6c', shape: 'arrowDown', pnl: -432.98, short_text: 'SW -$432.98' },
  ];
  const cleaned = api.buildCleanChartMarkers(nvdaMarkers);
  assert.strictEqual(cleaned.length, 5, 'two same-bar belowBar markers must collapse into 1');
  const slotKeys = cleaned.map((m) => `${m.time}|${m.position}`);
  assert.strictEqual(new Set(slotKeys).size, cleaned.length, 'zero duplicate (time, position) markers allowed');
  const nov10 = cleaned.find((m) => m.time === '2026-11-10');
  assert.strictEqual(nov10.shape, 'circle');
  assert.strictEqual(nov10.color, '#ff5c6c');
  assert.strictEqual(nov10.text, 'x2');

  // 2. Engine mode filtering isolation (DT mode excludes SW overlays)
  api.state.prefs.mode = 'daytrade';
  const flt = api.filterOverlayForMode({
    bot_levels: [{ engine: 'daytrade', entry: 100 }, { engine: 'swing', entry: 200 }],
    bot_markers: [{ engine: 'daytrade', time: 1 }, { engine: 'swing', time: 2 }],
    bot_trades: [{ engine: 'daytrade', in_window: true }, { engine: 'swing', in_window: true }],
  });
  assert.strictEqual(flt.levels.length, 1);
  assert.strictEqual(flt.markers.length, 1);
  assert.strictEqual(flt.trades.length, 1);

  // 3. Badge vs Popover exact count sync with in_window + out-of-window footer
  const allTrades = [
    ...Array.from({ length: 6 }, (_, i) => ({ engine: 'swing', et_date: `2026-11-0${i + 1}`, direction: 'LONG', entry_price: 100, exit_price: 101, pnl: 10, plan_grade: 'B', exec_grade: 'E1', in_window: true })),
    ...Array.from({ length: 2 }, (_, i) => ({ engine: 'swing', et_date: `2025-01-0${i + 1}`, direction: 'LONG', entry_price: 90, exit_price: 95, pnl: 5, plan_grade: 'A', exec_grade: 'E1', in_window: false })),
  ];
  const winSel = api.selectWindowTrades(allTrades, []);
  assert.strictEqual(winSel.count, 6);
  assert.strictEqual(winSel.outOfWindow, 2);
  const popHtml = api.buildClosedTradesPopoverHtml(winSel.list, 'SW', winSel.outOfWindow);
  const tbodyRows = (popHtml.match(/<tr>/g) || []).length - 1; // subtract thead row
  assert.strictEqual(tbodyRows, 6, 'popover row count must match badge count exactly');
  assert.ok(popHtml.includes('+2 earlier closed trades outside visible window'));

  // 4. In-flight auto-refresh race guard (skip overlapping auto ticks + manual supersedes slow request)
  const appliedCloses = [];
  const fakeTile = { querySelector: () => null };
  api.state.prefs.tf = '5m';
  api.state.prefs.ind.bot = false;
  api.state.tileMap = {
    0: {
      idx: 0, symbol: 'ETN', tf: '5m', tile: fakeTile, ohlcEl: null, lastPayload: null,
      candleSeries: { setData: (c) => appliedCloses.push(c[0].close), setMarkers: () => {}, removePriceLine: () => {} },
      volSeries: null, lineSeries: {}, priceLines: [],
    },
  };

  let resolveSlow;
  let slowSignal = null;
  fetchImpl = (url, opts) => {
    if (fetchCalls.length === 1) {
      slowSignal = opts && opts.signal;
      return new Promise((resolve) => {
        resolveSlow = () => resolve({
          ok: true,
          json: async () => ({
            ok: true,
            items: { ETN: { ok: true, symbol: 'ETN', tf: '5m', candles: [{ time: 1, open: 100, high: 100, low: 100, close: 100 }], summary: { last: 100, change_pct: 0 } } },
          }),
        });
      });
    }
    return Promise.resolve({
      ok: true,
      json: async () => ({
        ok: true,
        items: { ETN: { ok: true, symbol: 'ETN', tf: '5m', candles: [{ time: 2, open: 105, high: 105, low: 105, close: 105 }], summary: { last: 105, change_pct: 5 } } },
      }),
    });
  };

  // Start slow auto-refresh #1
  const pAuto1 = api.refreshVisibleInPlace(false);
  assert.strictEqual(fetchCalls.length, 1);

  // Overlapping auto tick #2 MUST be skipped while #1 is in flight
  const auto2Applied = await api.refreshVisibleInPlace(false);
  assert.strictEqual(auto2Applied, false, 'overlapping automatic refresh must be dropped');
  assert.strictEqual(fetchCalls.length, 1, 'overlapping auto tick must not fire a second network call');

  // Manual refresh #3 supersedes slow #1 (aborts signal + increments refreshSeq)
  const manualApplied = await api.refreshVisibleInPlace(true);
  assert.strictEqual(manualApplied, true);
  assert.strictEqual(slowSignal && slowSignal.aborted, true, 'manual refresh must abort stale in-flight fetch');
  assert.deepStrictEqual(appliedCloses, [105]);

  // Even if slow #1 still resolves afterwards, monotonic refreshSeq MUST prevent backwards overwrite!
  resolveSlow();
  const auto1Applied = await pAuto1;
  assert.strictEqual(auto1Applied, false, 'stale out-of-order response must be discarded');
  assert.deepStrictEqual(appliedCloses, [105], 'stale close=100 must NEVER overwrite fresh close=105');

  console.log('NODE_CHARTS_JS_TESTS_OK');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
        proc = subprocess.run(
            [node, "-e", script],
            env={**__import__("os").environ, "CHARTS_JS": charts_js_path},
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"Node charts.js behavioral test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        assert "NODE_CHARTS_JS_TESTS_OK" in proc.stdout

