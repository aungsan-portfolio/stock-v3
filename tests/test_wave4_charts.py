"""
tests/test_wave4_charts.py - Unit, contract, and read-only guard tests for the
Wave 4 Local Multi-Chart Pro Terminal (chart_data.py, /api/watchlists, /api/candles, web/charts.js).
"""
from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import chart_data
import web_api

REPO_ROOT = Path(__file__).resolve().parent.parent


def _synthetic_ohlcv(bars: int = 80, freq: str = "5min", start_px: float = 320.0) -> pd.DataFrame:
    idx = pd.date_range("2026-11-27 14:30:00", periods=bars, freq=freq, tz="UTC")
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


class TestChartWatchlistsAndCandles:
    def test_bot_watchlists_sync_daytrade_and_swing_us_stocks_only(self):
        wl = chart_data.get_bot_watchlists(REPO_ROOT)
        assert wl["read_only"] is True
        assert wl["counts"]["daytrade"] >= 39
        assert wl["counts"]["swing"] >= 29
        syms = {it["symbol"] for it in wl["items"]}
        # Verify core + rotation US stocks present and zero crypto pairs
        for expected in ("NVDA", "SPY", "ETN", "XLV", "XLF", "XLU", "CEG", "WMT", "^VIX"):
            assert expected in syms, f"missing {expected}"
        for banned_crypto in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BTC-USD"):
            assert banned_crypto not in syms
        preset_ids = {p["id"] for p in wl["presets"]}
        assert {"recent", "recent_swing", "open", "macro", "non_chip", "daytrade", "swing", "chips"}.issubset(preset_ids)

    def test_stale_swing_risk_store_excluded_from_live_chart_overlays(self):
        # Historical swing_position_risk.json fallback records must NEVER show as live SW OPEN overlays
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

    def test_get_candles_indicators_and_strictly_ascending_times(self):
        df = _synthetic_ohlcv(bars=90, freq="5min", start_px=320.0)
        # Inject a duplicate timestamp row to verify deduplication
        df_dup = pd.concat([df, df.iloc[[-1]]])
        res = chart_data.get_candles(
            "ETN", tf="5m", limit=60, base=REPO_ROOT,
            fetcher=lambda s, tf: (df_dup, "synthetic"),
        )
        assert res["ok"] is True
        assert res["symbol"] == "ETN"
        assert res["tf"] == "5m"
        assert res["is_intraday"] is True
        assert res["summary"]["bars"] == 60
        times = [c["time"] for c in res["candles"]]
        assert times == sorted(set(times)), "timestamps must be strictly increasing"
        assert len(res["volume"]) == 60
        assert len(res["indicators"]["ema9"]) == 60
        assert len(res["indicators"]["ema20"]) == 60
        assert len(res["indicators"]["sma50"]) > 0
        assert len(res["indicators"]["vwap"]) == 60
        assert res["summary"]["rsi14"] is not None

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
        assert len(res["candles"][0]["time"]) == 10  # YYYY-MM-DD


class TestChartsWebEndpointsAndReadOnlyGuard:
    @pytest.fixture(autouse=True)
    def _open_mode(self, monkeypatch):
        monkeypatch.delenv("DASHBOARD_PASSCODE_HASH", raising=False)
        web_api.reset_auth_state()
        chart_data.clear_candle_cache()
        self.client = TestClient(web_api.app)

    def test_static_chart_assets_served(self):
        for path in ("/static/charts.js", "/static/vendor/lightweight-charts.standalone.production.js"):
            r = self.client.get(path)
            assert r.status_code == 200
            assert len(r.content) > 1000

    def test_watchlists_and_candles_endpoints(self):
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
