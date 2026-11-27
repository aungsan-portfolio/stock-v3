"""Unit tests for strictly observe-only 3-layer SwingProtectionShadowMonitor."""
from __future__ import annotations

import datetime as dt
import json
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import strategies.swing_protection_shadow as _shadow_mod
from strategies.swing_protection_shadow import (
    SHADOW_ENFORCE,
    SHADOW_TRADABLE,
    SwingProtectionShadowMonitor,
    SwingShadowAsyncDispatcher,
    match_shock_keywords,
    run_swing_protection_shadow_cycle,
    validate_live_quote,
)
from strategies.swing_risk_store import PositionRiskBasis, save_risk_basis

_ORIG_DEFAULT_NEWS_FETCHER = _shadow_mod._default_news_fetcher


@pytest.fixture(autouse=True)
def _isolate_live_news_network(monkeypatch):
    """Unit tests must never hit live Alpaca/Yahoo news endpoints."""
    monkeypatch.setattr(_shadow_mod, "_default_news_fetcher", lambda sym, **kw: [])
    yield


def test_default_news_fetcher_respects_bounded_timeout(monkeypatch):
    """The Alpaca news call is hard-bounded; a stalled call must not block past the timeout."""
    import sys
    import time
    import types

    class _SlowNewsClient:
        def __init__(self, *a, **kw):
            pass

        def get_news(self, req):
            time.sleep(5.0)
            return None

    fake_hist = types.ModuleType("alpaca.data.historical")
    fake_hist.NewsClient = _SlowNewsClient
    fake_req = types.ModuleType("alpaca.data.requests")
    fake_req.NewsRequest = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "alpaca.data.historical", fake_hist)
    monkeypatch.setitem(sys.modules, "alpaca.data.requests", fake_req)
    monkeypatch.setattr(_shadow_mod, "_resolve_alpaca_news_credentials", lambda: ("k", "s"))
    fake_yf = types.SimpleNamespace(Ticker=lambda sym: types.SimpleNamespace(news=[]))
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)

    t0 = time.time()
    out = _ORIG_DEFAULT_NEWS_FETCHER("AAPL", timeout_seconds=0.2)
    elapsed = time.time() - t0
    assert out == []
    assert elapsed < 1.5


def _bars(close_series: list[float], *, end_date: dt.date = dt.date(2026, 11, 13), high_bump: float = 0.5) -> pd.DataFrame:
    n = len(close_series)
    dates = pd.bdate_range(end=pd.Timestamp(end_date), periods=n)
    c = np.asarray(close_series, dtype=float)
    return pd.DataFrame(
        {
            "Open": c * 0.999,
            "High": c + high_bump,
            "Low": c - 0.5,
            "Close": c,
            "Volume": np.full(n, 2_000_000.0),
        },
        index=dates,
    )


def test_sector_and_market_shock_classification_and_flags(tmp_path):
    now_et = dt.datetime(2026, 11, 16, 9, 30, tzinfo=ZoneInfo("America/New_York"))
    spy_norm = _bars([700.0] * 19 + [698.0])        # -0.29% 1d (normal)
    qqq_norm = _bars([675.0] * 19 + [673.0])        # -0.30% 1d
    soxx_drop = _bars([250.0] * 19 + [243.5])       # -2.60% 1d -> SECTOR_STRESS
    nvda_drop = _bars([175.0] * 19 + [171.0])       # -2.29% 1d

    mon = SwingProtectionShadowMonitor(
        telemetry_path=tmp_path / "shadow.jsonl",
        risk_store_path=tmp_path / "risk.json",
        news_fetcher=lambda sym: [],
    )
    assert SHADOW_TRADABLE is False and SHADOW_ENFORCE is False

    snaps = mon.evaluate_positions(
        positions=[{"symbol": "NVDA", "qty": 10, "avg_entry_price": 173.0, "current_price": 171.0}],
        frames={"SPY": spy_norm, "QQQ": qqq_norm, "SOXX": soxx_drop, "NVDA": nvda_drop},
        working_orders=[{"symbol": "NVDA", "side": "sell", "order_type": "STOP", "stop_price": 166.8}],
        now_et=now_et,
    )
    assert len(snaps) == 1
    s = snaps[0]
    assert s.sector_etf == "SOXX"
    assert s.shock_state == "SECTOR_STRESS"
    assert "SECTOR_STRESS" in s.shock_flags
    assert s.data_age_days == 3
    assert s.shock_tightened_stop is not None and 166.8 < s.shock_tightened_stop < 171.0
    assert s.shadow_recommendation == "SHADOW_SHOCK_TIGHTEN"
    assert s.tradable is False and s.enforce is False

    # Now SPY drops -1.60% -> MARKET_SHOCK dominates
    spy_shock = _bars([700.0] * 19 + [688.8])
    snaps2 = mon.evaluate_positions(
        positions=[{"symbol": "NVDA", "qty": 10, "avg_entry_price": 170.0, "current_price": 171.5}],
        frames={"SPY": spy_shock, "QQQ": qqq_norm, "SOXX": soxx_drop, "NVDA": nvda_drop},
        working_orders=[{"symbol": "NVDA", "side": "sell", "order_type": "STOP", "stop_price": 166.8}],
        now_et=now_et,
    )
    assert snaps2[0].shock_state == "MARKET_SHOCK"
    assert "MARKET_SHOCK" in snaps2[0].shock_flags
    assert snaps2[0].shadow_recommendation == "SHADOW_SHOCK_TIGHTEN"


def test_profit_giveback_detects_sub_5pct_giveback_and_shadow_be(tmp_path):
    now_et = dt.datetime(2026, 11, 16, 9, 30, tzinfo=ZoneInfo("America/New_York"))
    # Entry $100, stop $97 (rps=$3), peaked at $104.20 (+4.2% < 5% prod ratchet, +1.40R), now $101.20 (+1.2%, +0.40R)
    closes = [100.0] * 15 + [102.0, 103.5, 103.7, 102.0, 101.2]
    df = _bars(closes, high_bump=0.5)  # row with 103.7 has High = 104.20
    spy = _bars([700.0] * 20)
    mon = SwingProtectionShadowMonitor(
        telemetry_path=tmp_path / "shadow.jsonl",
        risk_store_path=tmp_path / "risk.json",
        news_fetcher=lambda sym: [],
    )
    snaps = mon.evaluate_positions(
        positions=[{"symbol": "BAC", "qty": 100, "avg_entry_price": 100.0, "current_price": 101.2}],
        frames={"SPY": spy, "QQQ": spy, "XLF": spy, "BAC": df},
        working_orders=[
            {"symbol": "BAC", "side": "sell", "order_type": "STOP", "stop_price": 97.0},
            {"symbol": "BAC", "side": "sell", "order_type": "LIMIT", "limit_price": 106.0},
        ],
        now_et=now_et,
    )
    s = snaps[0]
    assert s.prod_ratchet_active is False
    assert s.mfe_pct == 4.2
    assert s.mfe_r == 1.4
    assert s.current_r == 0.4
    assert s.giveback_from_peak_r == 1.0
    assert s.early_be_075r_stop == 100.15
    assert s.early_be_100r_stop == 100.25
    assert s.current_stop == 97.0 and s.current_tp == 106.0
    assert s.shadow_recommendation == "SHADOW_TIGHTEN_TO_BE"


def test_headline_alone_never_triggers_sell_or_tighten_and_writes_jsonl(tmp_path):
    now_et = dt.datetime(2026, 11, 16, 9, 30, tzinfo=ZoneInfo("America/New_York"))
    norm = _bars([357.0] * 19 + [356.5])
    spy = _bars([700.0] * 20)
    log_path = tmp_path / "swing_protection_shadow.jsonl"

    mon = SwingProtectionShadowMonitor(
        telemetry_path=log_path,
        risk_store_path=tmp_path / "risk.json",
        news_fetcher=lambda sym: [
            {
                "source": "mock_wire",
                "timestamp_utc": "2026-11-16T04:00:00+00:00",
                "age_minutes": 15.0,
                "headline": "Trump weighs new chip tariff and CEO response pending",
            }
        ],
    )
    snaps = mon.evaluate_positions(
        positions=[{"symbol": "AAPL", "qty": 23, "avg_entry_price": 357.48, "current_price": 356.48}],
        frames={"SPY": spy, "QQQ": spy, "XLK": spy, "AAPL": norm},
        working_orders=[
            {"symbol": "AAPL", "side": "sell", "order_type": "STOP", "stop_price": 344.55},
            {"symbol": "AAPL", "side": "sell", "order_type": "LIMIT", "limit_price": 383.18},
        ],
        now_et=now_et,
    )
    s = snaps[0]
    assert s.shock_state == "NORMAL"
    assert s.has_shock_keyword is True
    assert s.headline_count == 1
    assert "trump" in s.headlines[0]["matched_keywords"]
    assert s.shadow_recommendation == "HEADLINE_ONLY_NO_ACTION"
    assert s.tradable is False and s.enforce is False

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["shadow_recommendation"] == "HEADLINE_ONLY_NO_ACTION"
    assert rec["tradable"] is False and rec["enforce"] is False


def test_word_boundary_keywords_ignore_bank_and_sectors(tmp_path):
    assert match_shock_keywords("Bank of America Discloses Position") == []
    assert match_shock_keywords("Consumer Staples Leads Sectors As Tech Trails") == []
    assert match_shock_keywords("US announces export ban on AI chips") == ["export", "ban", "chip"]
    assert match_shock_keywords("SEC opens investigation into CFO") == ["sec", "investigation"]

    now_et = dt.datetime(2026, 11, 16, 9, 0, tzinfo=ZoneInfo("America/New_York"))
    spy = _bars([700.0] * 20)
    bac = _bars([50.70] * 20, high_bump=0.1)
    mon = SwingProtectionShadowMonitor(
        telemetry_path=tmp_path / "shadow_wb.jsonl",
        risk_store_path=tmp_path / "risk_wb.json",
        news_fetcher=lambda sym: [
            {"source": "mock", "headline": "Related Ross Names Bank of America Official Bank of CityPlace"},
            {"source": "mock", "headline": "Consumer Staples Leads Sectors As Technology Trails"},
        ],
    )
    snaps = mon.evaluate_positions(
        positions=[{"symbol": "BAC", "qty": 195, "avg_entry_price": 50.71, "current_price": 50.77}],
        frames={"SPY": spy, "QQQ": spy, "XLF": spy, "BAC": bac},
        working_orders=[{"symbol": "BAC", "side": "sell", "order_type": "STOP", "stop_price": 49.19}],
        now_et=now_et,
    )
    assert snaps[0].has_shock_keyword is False
    assert snaps[0].shadow_recommendation == "HOLD_EXISTING_GTC"


def test_post_entry_hwm_excludes_prefill_entry_day_high(tmp_path):
    # Entry filled 2026-11-13 12:00:28 EST at $357.48; morning 10:00 High was $360.83, post-fill 12:10 High was $358.83.
    et = ZoneInfo("America/New_York")
    risk_path = tmp_path / "risk.json"
    save_risk_basis(
        PositionRiskBasis(
            symbol="AAPL",
            entry_price=357.425,
            initial_stop_price=344.55,
            initial_risk_per_share=12.875,
            initial_total_risk=296.125,
            shares=23,
            entry_timestamp_utc="2026-11-13T17:00:28+00:00",
        ),
        path=risk_path,
    )
    aapl_daily = pd.DataFrame(
        {
            "Open": [357.96],
            "High": [360.83],
            "Low": [355.75],
            "Close": [356.27],
            "Volume": [10_000_000.0],
        },
        index=pd.DatetimeIndex([pd.Timestamp("2026-11-13")]),
    )
    aapl_intra = pd.DataFrame(
        {
            "Open": [360.0, 358.1],
            "High": [360.83, 358.83],
            "Low": [359.0, 357.8],
            "Close": [359.5, 358.4],
        },
        index=pd.DatetimeIndex([
            dt.datetime(2026, 11, 13, 10, 0, tzinfo=et),
            dt.datetime(2026, 11, 13, 12, 10, tzinfo=et),
        ]),
    )
    spy = _bars([700.0] * 20)
    mon = SwingProtectionShadowMonitor(
        telemetry_path=tmp_path / "shadow_hwm.jsonl",
        risk_store_path=risk_path,
        news_fetcher=lambda sym: [],
    )
    snaps_intra = mon.evaluate_positions(
        positions=[{"symbol": "AAPL", "qty": 23, "avg_entry_price": 357.48, "current_price": 356.48}],
        frames={"SPY": spy, "QQQ": spy, "XLK": spy, "AAPL": aapl_daily},
        intraday_frames={"AAPL": aapl_intra},
        now_et=dt.datetime(2026, 11, 16, 9, 0, tzinfo=et),
    )
    assert snaps_intra[0].high_water_mark == 358.83
    assert snaps_intra[0].high_water_mark_date == "2026-11-13"
    assert snaps_intra[0].mfe_r == 0.10

    # Without intraday bars on a midday entry, do NOT absorb morning daily High 360.83
    snaps_daily_only = mon.evaluate_positions(
        positions=[{"symbol": "AAPL", "qty": 23, "avg_entry_price": 357.48, "current_price": 356.48}],
        frames={"SPY": spy, "QQQ": spy, "XLK": spy, "AAPL": aapl_daily},
        now_et=dt.datetime(2026, 11, 16, 9, 0, tzinfo=et),
    )
    assert snaps_daily_only[0].high_water_mark == 357.48
    assert snaps_daily_only[0].mfe_r == 0.0


def test_open_market_stale_daily_bar_and_live_quote_shock(tmp_path):
    now_open = dt.datetime(2026, 11, 16, 10, 15, tzinfo=ZoneInfo("America/New_York"))
    spy_fri = _bars([700.0] * 19 + [685.0], end_date=dt.date(2026, 11, 13))  # -2.14% stale Friday bar
    qqq_fri = _bars([675.0] * 20, end_date=dt.date(2026, 11, 13))
    xlk_fri = _bars([230.0] * 19 + [222.0], end_date=dt.date(2026, 11, 13))
    aapl_fri = _bars([357.0] * 20, end_date=dt.date(2026, 11, 13))

    mon = SwingProtectionShadowMonitor(
        telemetry_path=tmp_path / "shadow_live.jsonl",
        risk_store_path=tmp_path / "risk.json",
        news_fetcher=lambda sym: [],
    )
    # 1. Open market WITHOUT live quotes must flag STALE_MARKET_DATA instead of firing Fri shock
    stale_snaps = mon.evaluate_positions(
        positions=[{"symbol": "AAPL", "qty": 23, "avg_entry_price": 357.48, "current_price": 356.48}],
        frames={"SPY": spy_fri, "QQQ": qqq_fri, "XLK": xlk_fri, "AAPL": aapl_fri},
        working_orders=[{"symbol": "AAPL", "side": "sell", "order_type": "STOP", "stop_price": 344.55}],
        now_et=now_open,
        is_market_open=True,
    )
    assert stale_snaps[0].shock_data_fresh is False
    assert stale_snaps[0].shock_state == "STALE_DATA"
    assert "STALE_MARKET_DATA" in stale_snaps[0].shock_flags
    assert stale_snaps[0].shadow_recommendation == "STALE_DATA_NO_ACTION"

    # 2. Open market WITH live quotes computes live return vs last completed Friday close (data_age_days=0)
    live_snaps = mon.evaluate_positions(
        positions=[{"symbol": "AAPL", "qty": 23, "avg_entry_price": 357.48, "current_price": 353.0}],
        frames={"SPY": spy_fri, "QQQ": qqq_fri, "XLK": xlk_fri, "AAPL": aapl_fri},
        working_orders=[{"symbol": "AAPL", "side": "sell", "order_type": "STOP", "stop_price": 344.55}],
        now_et=now_open,
        live_quotes={"SPY": 674.0, "QQQ": 664.0, "XLK": 220.0, "AAPL": 353.0},
        is_market_open=True,
    )
    assert live_snaps[0].shock_data_fresh is True
    assert live_snaps[0].data_age_days == 0
    assert live_snaps[0].bar_date == "2026-11-16"
    assert live_snaps[0].shock_state == "MARKET_SHOCK"
    assert live_snaps[0].shadow_recommendation == "SHADOW_SHOCK_TIGHTEN"


def test_scheduler_cycle_hook_logs_jsonl_without_order_mutation(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    class _FakeTicker:
        def __init__(self, sym: str):
            self.sym = sym

        def history(self, period="60d", interval="1d", auto_adjust=True):
            if interval == "1d":
                return _bars([100.0] * 20, end_date=dt.date(2026, 11, 13))
            return None

    fake_yf = MagicMock()
    fake_yf.Ticker.side_effect = lambda sym: _FakeTicker(sym)
    monkeypatch.setitem(__import__("sys").modules, "yfinance", fake_yf)

    now_open = dt.datetime(2026, 11, 16, 10, 0, tzinfo=ZoneInfo("America/New_York"))
    quote_ts = (now_open - dt.timedelta(seconds=2)).astimezone(dt.timezone.utc).timestamp()
    px_map = {"SPY": 690.0, "QQQ": 675.0, "XLF": 51.0, "BAC": 51.0}

    bridge = MagicMock()
    bridge.is_connected = True
    bridge.positions_plain.return_value = [
        {"symbol": "BAC", "qty": 195, "avg_entry_price": 50.71, "current_price": 51.0}
    ]
    bridge.working_orders_plain.return_value = [
        {"symbol": "BAC", "side": "sell", "order_type": "STOP", "stop_price": 49.19}
    ]
    bridge.get_quote.side_effect = lambda s: {
        "source": "alpaca",
        "feed_identity": "iex",
        "is_realtime": True,
        "timestamp": quote_ts,
        "bid": px_map.get(s, 100.0) - 0.01,
        "ask": px_map.get(s, 100.0) + 0.01,
        "mid": px_map.get(s, 100.0),
        "last": px_map.get(s, 100.0),
    }

    log_file = tmp_path / "scheduler_shadow.jsonl"
    snaps = run_swing_protection_shadow_cycle(
        bridge,
        is_market_open=True,
        telemetry_path=log_file,
        risk_store_path=tmp_path / "missing_risk.json",
        now_et=now_open,
    )
    assert len(snaps) == 1
    assert snaps[0].shock_data_fresh is True
    assert snaps[0].data_age_days == 0
    assert snaps[0].quote_sources == {"SPY": "alpaca", "QQQ": "alpaca", "XLF": "alpaca", "BAC": "alpaca"}
    assert snaps[0].stale_quote_reasons is None
    assert log_file.exists() and len(log_file.read_text(encoding="utf-8").strip().splitlines()) == 1
    bridge.get_price.assert_not_called()
    bridge._client.submit_order.assert_not_called()
    bridge._client.replace_order_by_id.assert_not_called()
    bridge._client.cancel_order_by_id.assert_not_called()


def test_shadow_cycle_never_uses_get_price_or_position_mark_as_live_quote(tmp_path, monkeypatch):
    """When get_quote fails or is absent, get_price() historical fallback must NEVER be treated as live."""
    from unittest.mock import MagicMock

    class _FakeTicker:
        def __init__(self, sym: str):
            self.sym = sym

        def history(self, period="60d", interval="1d", auto_adjust=True):
            if interval == "1d":
                # Even if yfinance returns a bar dated today, open market without live broker quotes is STALE_DATA
                return _bars([100.0] * 19 + [90.0], end_date=dt.date(2026, 11, 16))
            return None

    fake_yf = MagicMock()
    fake_yf.Ticker.side_effect = lambda sym: _FakeTicker(sym)
    monkeypatch.setitem(__import__("sys").modules, "yfinance", fake_yf)

    bridge = MagicMock()
    bridge.is_connected = True
    bridge.positions_plain.return_value = [
        {"symbol": "BAC", "qty": 195, "avg_entry_price": 50.71, "current_price": 51.0}
    ]
    bridge.working_orders_plain.return_value = [
        {"symbol": "BAC", "side": "sell", "order_type": "STOP", "stop_price": 49.19}
    ]
    bridge.get_quote.return_value = None
    bridge.get_price.return_value = 999.0  # Must NEVER be called or trusted

    log_file = tmp_path / "stale_shadow.jsonl"
    snaps = run_swing_protection_shadow_cycle(
        bridge,
        is_market_open=True,
        telemetry_path=log_file,
        risk_store_path=tmp_path / "missing_risk.json",
        now_et=dt.datetime(2026, 11, 16, 10, 0, tzinfo=ZoneInfo("America/New_York")),
    )
    assert len(snaps) == 1
    s = snaps[0]
    bridge.get_price.assert_not_called()
    assert s.shock_data_fresh is False
    assert s.shock_state == "STALE_DATA"
    assert "STALE_MARKET_DATA" in s.shock_flags
    assert s.shadow_recommendation == "STALE_DATA_NO_ACTION"
    assert s.stale_quote_reasons is not None
    assert s.stale_quote_reasons["BAC"] == "MISSING_LIVE_QUOTE"


def test_quote_source_and_timestamp_validation_rejects_stale_fallback_and_premarket(tmp_path):
    et = ZoneInfo("America/New_York")
    now_open = dt.datetime(2026, 11, 16, 9, 31, tzinfo=et)
    fresh_ts = (now_open - dt.timedelta(seconds=5)).astimezone(dt.timezone.utc).timestamp()

    # Valid fresh quote
    ok = validate_live_quote(
        {"source": "alpaca", "is_realtime": True, "timestamp": fresh_ts, "bid": 99.9, "ask": 100.1, "mid": 100.0},
        ref_et=now_open,
        is_market_open=True,
    )
    assert ok["valid"] is True and ok["price"] == 100.0

    # Reject fallback / historical sources
    for bad_src in ("historical_daily_close", "yfinance_fallback", "alpaca_iex_bar_fallback", "alpaca_iex_trade_fallback", ""):
        res = validate_live_quote(
            {"source": bad_src, "is_realtime": True, "timestamp": fresh_ts, "bid": 99.9, "ask": 100.1},
            ref_et=now_open,
            is_market_open=True,
        )
        assert res["valid"] is False
        assert "UNVERIFIED_QUOTE_SOURCE" in res["reason"]

    # Reject is_realtime=False
    res_nrt = validate_live_quote(
        {"source": "alpaca", "is_realtime": False, "timestamp": fresh_ts, "bid": 99.9, "ask": 100.1},
        ref_et=now_open,
        is_market_open=True,
    )
    assert res_nrt["valid"] is False and "NON_REALTIME_QUOTE" in res_nrt["reason"]

    # Reject missing timestamp
    res_mts = validate_live_quote(
        {"source": "alpaca", "is_realtime": True, "timestamp": None, "bid": 99.9, "ask": 100.1},
        ref_et=now_open,
        is_market_open=True,
    )
    assert res_mts["valid"] is False and res_mts["reason"] == "MISSING_OR_INVALID_QUOTE_TIMESTAMP"

    # Reject stale age (> 60s)
    stale_ts = (now_open - dt.timedelta(seconds=120)).astimezone(dt.timezone.utc).timestamp()
    res_old = validate_live_quote(
        {"source": "alpaca", "is_realtime": True, "timestamp": stale_ts, "bid": 99.9, "ask": 100.1},
        ref_et=now_open,
        is_market_open=True,
        max_quote_age_seconds=60.0,
    )
    assert res_old["valid"] is False and "STALE_QUOTE_AGE" in res_old["reason"]

    # Reject pre-market quote even if age < 60s (09:29:45 ET vs 09:30:15 ET)
    just_open = dt.datetime(2026, 11, 16, 9, 30, 15, tzinfo=et)
    premarket_ts = dt.datetime(2026, 11, 16, 9, 29, 45, tzinfo=et).astimezone(dt.timezone.utc).timestamp()
    res_pre = validate_live_quote(
        {"source": "alpaca", "is_realtime": True, "timestamp": premarket_ts, "bid": 99.9, "ask": 100.1},
        ref_et=just_open,
        is_market_open=True,
    )
    assert res_pre["valid"] is False and "PREMARKET_QUOTE_IN_REGULAR_SESSION" in res_pre["reason"]

    # Reject prior trading day quote even if max_age was relaxed
    fri_ts = dt.datetime(2026, 11, 13, 15, 59, tzinfo=et).astimezone(dt.timezone.utc).timestamp()
    res_fri = validate_live_quote(
        {"source": "alpaca", "is_realtime": True, "timestamp": fri_ts, "bid": 99.9, "ask": 100.1},
        ref_et=now_open,
        is_market_open=True,
        max_quote_age_seconds=1_000_000.0,
    )
    assert res_fri["valid"] is False and "STALE_QUOTE_PRIOR_DATE" in res_fri["reason"]

    # Reject future timestamp beyond skew tolerance
    future_ts = (now_open + dt.timedelta(seconds=15)).astimezone(dt.timezone.utc).timestamp()
    res_fut = validate_live_quote(
        {"source": "alpaca", "is_realtime": True, "timestamp": future_ts, "bid": 99.9, "ask": 100.1},
        ref_et=now_open,
        is_market_open=True,
    )
    assert res_fut["valid"] is False and "FUTURE_QUOTE_TIMESTAMP" in res_fut["reason"]

    # Reject one-sided stub quote
    res_stub = validate_live_quote(
        {"source": "alpaca", "is_realtime": True, "timestamp": fresh_ts, "bid": 0.01, "ask": 0.0},
        ref_et=now_open,
        is_market_open=True,
    )
    assert res_stub["valid"] is False and res_stub["reason"] == "INVALID_OR_ONE_SIDED_QUOTE_BOOK"

    # End-to-end inside monitor: stale SPY quote triggers STALE_DATA even with shock headlines
    fri_spy = _bars([700.0] * 19 + [680.0], end_date=dt.date(2026, 11, 13))
    fri_aapl = _bars([357.0] * 20, end_date=dt.date(2026, 11, 13))
    mon = SwingProtectionShadowMonitor(
        telemetry_path=tmp_path / "stale_q.jsonl",
        risk_store_path=tmp_path / "risk.json",
        news_fetcher=lambda sym: [{"source": "mock", "headline": "Trump announces chip tariff"}],
    )
    snaps = mon.evaluate_positions(
        positions=[{"symbol": "AAPL", "qty": 10, "avg_entry_price": 357.0, "current_price": 356.0}],
        frames={"SPY": fri_spy, "QQQ": fri_spy, "XLK": fri_spy, "AAPL": fri_aapl},
        now_et=now_open,
        is_market_open=True,
        live_quotes={
            "SPY": {"source": "alpaca", "is_realtime": True, "timestamp": stale_ts, "bid": 679.9, "ask": 680.1},
            "QQQ": {"source": "alpaca", "is_realtime": True, "timestamp": fresh_ts, "bid": 669.9, "ask": 670.1},
            "XLK": {"source": "alpaca", "is_realtime": True, "timestamp": fresh_ts, "bid": 229.9, "ask": 230.1},
            "AAPL": {"source": "alpaca", "is_realtime": True, "timestamp": fresh_ts, "bid": 355.9, "ask": 356.1},
        },
    )
    assert snaps[0].shock_data_fresh is False
    assert snaps[0].shock_state == "STALE_DATA"
    assert snaps[0].shadow_recommendation == "STALE_DATA_NO_ACTION"
    assert "STALE_QUOTE_AGE" in snaps[0].stale_quote_reasons["SPY"]


def test_hwm_marked_unverified_for_early_open_daily_bar_and_missing_timestamp(tmp_path):
    et = ZoneInfo("America/New_York")
    spy = _bars([700.0] * 20, end_date=dt.date(2026, 11, 13))
    mon = SwingProtectionShadowMonitor(
        telemetry_path=tmp_path / "hwm_verify.jsonl",
        risk_store_path=tmp_path / "risk.json",
        news_fetcher=lambda sym: [],
    )

    # Case 1: Bought at 09:34 ET, NO entry-day intraday bars -> uses entry-day daily High -> UNVERIFIED
    daily_entry = pd.DataFrame(
        {"Open": [100.0], "High": [105.0], "Low": [99.0], "Close": [101.0], "Volume": [1_000_000.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-11-13")]),
    )
    snaps_0934_no_intra = mon.evaluate_positions(
        positions=[{
            "symbol": "BAC", "qty": 10, "avg_entry_price": 100.0, "current_price": 101.0,
            "entry_timestamp_utc": dt.datetime(2026, 11, 13, 9, 34, tzinfo=et).astimezone(dt.timezone.utc).isoformat(),
        }],
        frames={"SPY": spy, "QQQ": spy, "XLF": spy, "BAC": daily_entry},
        now_et=dt.datetime(2026, 11, 16, 9, 0, tzinfo=et),
    )
    assert snaps_0934_no_intra[0].high_water_mark == 105.0
    assert snaps_0934_no_intra[0].hwm_verified is False
    assert snaps_0934_no_intra[0].hwm_status == "UNVERIFIED"
    assert snaps_0934_no_intra[0].hwm_uncertainty_reason == "ENTRY_DAY_DAILY_HIGH_WITHOUT_INTRADAY"

    # Case 2: Bought at 09:34 ET, WITH entry-day intraday bars (09:30 pre-fill 105.0 excluded; 09:35 post-fill 102.5 used) -> VERIFIED
    intra_0934 = pd.DataFrame(
        {"Open": [101.0, 100.5], "High": [105.0, 102.5], "Low": [99.5, 100.0], "Close": [101.5, 101.0]},
        index=pd.DatetimeIndex([
            dt.datetime(2026, 11, 13, 9, 30, tzinfo=et),
            dt.datetime(2026, 11, 13, 9, 35, tzinfo=et),
        ]),
    )
    snaps_0934_with_intra = mon.evaluate_positions(
        positions=[{
            "symbol": "BAC", "qty": 10, "avg_entry_price": 100.0, "current_price": 101.0,
            "entry_timestamp_utc": dt.datetime(2026, 11, 13, 9, 34, tzinfo=et).astimezone(dt.timezone.utc).isoformat(),
        }],
        frames={"SPY": spy, "QQQ": spy, "XLF": spy, "BAC": daily_entry},
        intraday_frames={"BAC": intra_0934},
        now_et=dt.datetime(2026, 11, 16, 9, 0, tzinfo=et),
    )
    assert snaps_0934_with_intra[0].high_water_mark == 102.5
    assert snaps_0934_with_intra[0].hwm_verified is True
    assert snaps_0934_with_intra[0].hwm_status == "VERIFIED"
    assert snaps_0934_with_intra[0].hwm_uncertainty_reason is None

    # Case 3: Bought at 09:34 ET with no intraday bars, but a STRICTLY LATER day exceeds entry day high -> VERIFIED
    daily_later_higher = pd.DataFrame(
        {"Open": [100.0, 102.0], "High": [105.0, 108.0], "Low": [99.0, 101.0], "Close": [101.0, 106.0], "Volume": [1_000_000.0, 1_000_000.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-11-13"), pd.Timestamp("2026-11-14")]),
    )
    snaps_later = mon.evaluate_positions(
        positions=[{
            "symbol": "BAC", "qty": 10, "avg_entry_price": 100.0, "current_price": 106.0,
            "entry_timestamp_utc": dt.datetime(2026, 11, 13, 9, 34, tzinfo=et).astimezone(dt.timezone.utc).isoformat(),
        }],
        frames={"SPY": spy, "QQQ": spy, "XLF": spy, "BAC": daily_later_higher},
        now_et=dt.datetime(2026, 11, 16, 9, 0, tzinfo=et),
    )
    assert snaps_later[0].high_water_mark == 108.0
    assert snaps_later[0].high_water_mark_date == "2026-11-14"
    assert snaps_later[0].hwm_verified is True
    assert snaps_later[0].hwm_status == "VERIFIED"

    # Case 4: Missing entry_timestamp_utc using 20-day daily fallback -> UNVERIFIED
    snaps_no_ts = mon.evaluate_positions(
        positions=[{"symbol": "BAC", "qty": 10, "avg_entry_price": 100.0, "current_price": 101.0}],
        frames={"SPY": spy, "QQQ": spy, "XLF": spy, "BAC": _bars([100.0] * 18 + [104.0, 101.0], high_bump=0.5)},
        now_et=dt.datetime(2026, 11, 16, 9, 0, tzinfo=et),
    )
    assert snaps_no_ts[0].hwm_verified is False
    assert snaps_no_ts[0].hwm_status == "UNVERIFIED"
    assert snaps_no_ts[0].hwm_uncertainty_reason == "MISSING_ENTRY_TIMESTAMP_20D_FALLBACK"


def test_async_dispatcher_and_scheduler_loop_non_blocking_on_slow_shadow(monkeypatch):
    import threading
    import time
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch
    import main as main_mod

    # 1. Direct dispatcher test: slow shadow network call does NOT block dispatch() and prevents overlap
    dispatcher = SwingShadowAsyncDispatcher()
    started_ev = threading.Event()
    release_ev = threading.Event()
    call_count = 0

    def _slow_cycle(bridge, **kwargs):
        nonlocal call_count
        call_count += 1
        started_ev.set()
        release_ev.wait(timeout=5.0)
        return []

    t0 = time.perf_counter()
    t1 = dispatcher.dispatch(MagicMock(), cycle=1, cycle_fn=_slow_cycle)
    dispatch_elapsed = time.perf_counter() - t0
    assert t1 is not None
    assert dispatch_elapsed < 0.25
    assert started_ev.wait(timeout=1.0)
    assert dispatcher.is_running() is True

    # Overlapping cycle skips cleanly instead of blocking or stacking threads
    t2 = dispatcher.dispatch(MagicMock(), cycle=2, cycle_fn=_slow_cycle)
    assert t2 is None
    assert call_count == 1

    release_ev.set()
    assert dispatcher.wait(timeout=2.0) is True
    assert dispatcher.is_running() is False

    # 2. Scheduler loop integration test: hung yfinance/news inside shadow cycle must NOT delay scheduler wait/exit
    shadow_entered = threading.Event()
    shadow_release = threading.Event()
    wait_reached_ts: list[float] = []

    def _hung_shadow_cycle(bridge, **kwargs):
        shadow_entered.set()
        # Simulate slow/hung yfinance+news network call; exits early if stop_event fires
        se = kwargs.get("stop_event")
        if se is not None:
            se.wait(timeout=30.0)
        else:
            shadow_release.wait(timeout=30.0)
        return []

    mock_bridge = MagicMock()
    mock_bridge.connect.return_value = True
    mock_bridge.get_net_liquidation.return_value = 100000.0
    mock_bridge.open_position_count.return_value = 0
    mock_bridge.reconcile_startup_state.return_value = {
        "snapshot": {"open_positions": [], "n_working_orders": 0, "duplicate_refs": [], "orphan_exits": [], "clean": True},
        "protect": {"repaired": [], "failed": []},
    }
    mock_bridge.get_market_clock.return_value = SimpleNamespace(
        is_open=True,
        timestamp=dt.datetime(2026, 11, 16, 10, 0, tzinfo=ZoneInfo("America/New_York")),
        next_close=dt.datetime(2026, 11, 16, 16, 0, tzinfo=ZoneInfo("America/New_York")),
    )
    mock_bridge.resume_trade_stream_for_market_open.return_value = True
    mock_bridge._entry_time_in_force.return_value = "gtc"
    mock_bridge.graceful_shutdown.return_value = SimpleNamespace(clean=True)

    # Intercept shutdown_event.wait so after 1st cycle wait is reached immediately we verify timing & exit
    orig_event_cls = threading.Event
    created_events = []

    def _event_factory():
        ev = orig_event_cls()

        def _fast_wait(timeout=None):
            wait_reached_ts.append(time.perf_counter())
            ev.set()
            return True

        if not created_events:
            # First Event created in _run_swing_scheduler_loop is shutdown_event
            ev.wait = _fast_wait  # type: ignore[method-assign]
        created_events.append(ev)
        return ev

    mock_predictor_cls = MagicMock()
    mock_predictor_cls.return_value.predict_all.return_value = []

    args = SimpleNamespace(dry_run=True)
    with patch("alpaca_bridge.AlpacaBridge", return_value=mock_bridge), \
         patch.object(main_mod, "Predictor", mock_predictor_cls), \
         patch("strategies.swing_protection_shadow.run_swing_protection_shadow_cycle", side_effect=_hung_shadow_cycle), \
         patch("threading.Event", side_effect=_event_factory):
        loop_t0 = time.perf_counter()
        rc = main_mod._run_swing_scheduler_loop(args, interval=1800, broker="alpaca")
        loop_elapsed = time.perf_counter() - loop_t0

    assert rc == 0
    assert wait_reached_ts and (wait_reached_ts[0] - loop_t0) < 1.0
    assert loop_elapsed < 1.5  # Must NOT block on the 30s slow shadow cycle
    assert shadow_entered.is_set()
    shadow_release.set()


def test_alpaca_bridge_positions_plain_includes_pricing_and_skips_mock_attrs():
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from alpaca_bridge import AlpacaBridge

    bridge = AlpacaBridge(mode="swing", dry_run=True)
    bridge._connected = True
    bridge._client = MagicMock()
    real_pos = SimpleNamespace(
        symbol="AAPL",
        qty="23",
        avg_entry_price="357.425",
        current_price="356.48",
        market_value="8199.04",
        unrealized_pl="-21.74",
    )
    mock_pos = MagicMock(symbol="BAC", qty="195")  # child MagicMock attrs must be ignored
    bridge._client.get_all_positions.return_value = [real_pos, mock_pos]

    plain = bridge.positions_plain()
    assert len(plain) == 2
    assert plain[0] == {
        "symbol": "AAPL",
        "qty": 23.0,
        "avg_entry_price": 357.425,
        "current_price": 356.48,
        "market_value": 8199.04,
        "unrealized_pl": -21.74,
    }
    assert plain[1] == {"symbol": "BAC", "qty": 195.0}


def test_c11_enforce_one_way_upward_early_be_and_shock_tightening(tmp_path):
    """C11 Paper-only one-way upward stop tightening for +0.75R/+1.00R Early BE and fresh shock."""
    from unittest.mock import MagicMock

    et = ZoneInfo("America/New_York")
    now_open = dt.datetime(2026, 11, 18, 10, 30, tzinfo=et)
    fresh_ts = (now_open - dt.timedelta(seconds=2)).astimezone(dt.timezone.utc).timestamp()

    def _q(px: float):
        return {
            "source": "alpaca",
            "is_realtime": True,
            "timestamp": fresh_ts,
            "bid": px - 0.01,
            "ask": px + 0.01,
            "mid": px,
            "last": px,
        }

    spy = _bars([700.0] * 20, end_date=dt.date(2026, 11, 17))
    qqq = _bars([600.0] * 20, end_date=dt.date(2026, 11, 17))
    xlk = _bars([250.0] * 20, end_date=dt.date(2026, 11, 17))
    # Entry $100, stop $97 -> R=$3. Day after entry reached High $102.40 (+0.80R) -> now $102.00
    aapl_df = _bars([100.0] * 18 + [101.9, 102.0], end_date=dt.date(2026, 11, 17), high_bump=0.5)

    bridge = MagicMock()
    bridge.mode = "swing"
    bridge.dry_run = False
    bridge.is_paper = True
    bridge.replace_stop.return_value = "new_stop_ord_075"

    mon = SwingProtectionShadowMonitor(
        telemetry_path=tmp_path / "enforce_075.jsonl",
        risk_store_path=tmp_path / "risk_enforce.json",
        news_fetcher=lambda sym: [],
    )

    # 1. +0.80R Early BE (+0.75R tier) tightens stop 97.00 -> 100.15
    snaps_075 = mon.evaluate_positions(
        positions=[{
            "symbol": "AAPL", "qty": 10, "avg_entry_price": 100.0, "current_price": 102.0,
            "entry_timestamp_utc": "2026-11-12T15:00:00+00:00",
        }],
        frames={"SPY": spy, "QQQ": qqq, "XLK": xlk, "AAPL": aapl_df},
        working_orders=[{"symbol": "AAPL", "side": "sell", "order_type": "STOP", "stop_price": 97.0}],
        live_quotes={"SPY": _q(700.0), "QQQ": _q(600.0), "XLK": _q(250.0), "AAPL": _q(102.0)},
        now_et=now_open,
        is_market_open=True,
        bridge=bridge,
        enforce=True,
    )
    assert snaps_075[0].enforce is True and snaps_075[0].tradable is True
    assert snaps_075[0].early_be_075r_stop == 100.15
    assert snaps_075[0].enforced_stop == 100.15
    assert snaps_075[0].enforce_order_id == "new_stop_ord_075"
    bridge.replace_stop.assert_called_once_with(symbol="AAPL", new_stop_price=100.15)

    # 2. One-way ratchet invariant: stop is NEVER lowered when current_stop > candidate stop
    bridge.replace_stop.reset_mock()
    snaps_no_lower = mon.evaluate_positions(
        positions=[{
            "symbol": "AAPL", "qty": 10, "avg_entry_price": 100.0, "current_price": 102.0,
            "entry_timestamp_utc": "2026-11-12T15:00:00+00:00",
        }],
        frames={"SPY": spy, "QQQ": qqq, "XLK": xlk, "AAPL": aapl_df},
        working_orders=[{"symbol": "AAPL", "side": "sell", "order_type": "STOP", "stop_price": 101.20}],
        live_quotes={"SPY": _q(700.0), "QQQ": _q(600.0), "XLK": _q(250.0), "AAPL": _q(102.0)},
        now_et=now_open,
        is_market_open=True,
        bridge=bridge,
        enforce=True,
    )
    assert snaps_no_lower[0].recommended_tightened_stop is None
    assert snaps_no_lower[0].enforced_stop is None
    bridge.replace_stop.assert_not_called()

    # 3. MARKET_SHOCK with fresh live quotes tightens GTC stop 50% upward
    bridge.replace_stop.reset_mock()
    bridge.replace_stop.return_value = "new_stop_ord_shock"
    snaps_shock = mon.evaluate_positions(
        positions=[{
            "symbol": "AAPL", "qty": 10, "avg_entry_price": 100.0, "current_price": 99.5,
            "entry_timestamp_utc": "2026-11-12T15:00:00+00:00",
        }],
        frames={"SPY": spy, "QQQ": qqq, "XLK": xlk, "AAPL": _bars([100.0] * 20, end_date=dt.date(2026, 11, 17), high_bump=0.1)},
        working_orders=[{"symbol": "AAPL", "side": "sell", "order_type": "STOP", "stop_price": 97.0}],
        # SPY drops -1.86% -> MARKET_SHOCK
        live_quotes={"SPY": _q(687.0), "QQQ": _q(600.0), "XLK": _q(250.0), "AAPL": _q(99.5)},
        now_et=now_open,
        is_market_open=True,
        bridge=bridge,
        enforce=True,
    )
    assert snaps_shock[0].shock_state == "MARKET_SHOCK"
    assert snaps_shock[0].shock_data_fresh is True
    assert snaps_shock[0].recommended_tightened_stop == 98.01
    assert snaps_shock[0].enforced_stop == 98.01
    bridge.replace_stop.assert_called_once_with(symbol="AAPL", new_stop_price=98.01)

    # 4. Stale live quote during open session must NOT trigger shock stop replacement
    bridge.replace_stop.reset_mock()
    stale_ts = (now_open - dt.timedelta(seconds=300)).astimezone(dt.timezone.utc).timestamp()
    snaps_stale = mon.evaluate_positions(
        positions=[{
            "symbol": "AAPL", "qty": 10, "avg_entry_price": 100.0, "current_price": 99.5,
            "entry_timestamp_utc": "2026-11-12T15:00:00+00:00",
        }],
        frames={"SPY": spy, "QQQ": qqq, "XLK": xlk, "AAPL": _bars([100.0] * 20, end_date=dt.date(2026, 11, 17), high_bump=0.1)},
        working_orders=[{"symbol": "AAPL", "side": "sell", "order_type": "STOP", "stop_price": 97.0}],
        live_quotes={
            "SPY": {"source": "alpaca", "is_realtime": True, "timestamp": stale_ts, "bid": 686.9, "ask": 687.1},
            "QQQ": _q(600.0), "XLK": _q(250.0), "AAPL": _q(99.5),
        },
        now_et=now_open,
        is_market_open=True,
        bridge=bridge,
        enforce=True,
    )
    assert snaps_stale[0].shock_data_fresh is False
    assert snaps_stale[0].enforced_stop is None
    bridge.replace_stop.assert_not_called()

    # 5. Live-trading safety guard refuses enforcement when LIVE_TRADING=True
    bridge.replace_stop.reset_mock()
    import config as app_cfg
    orig_live = getattr(app_cfg, "LIVE_TRADING", False)
    try:
        app_cfg.LIVE_TRADING = True
        snaps_live_blocked = mon.evaluate_positions(
            positions=[{
                "symbol": "AAPL", "qty": 10, "avg_entry_price": 100.0, "current_price": 102.0,
                "entry_timestamp_utc": "2026-11-12T15:00:00+00:00",
            }],
            frames={"SPY": spy, "QQQ": qqq, "XLK": xlk, "AAPL": aapl_df},
            working_orders=[{"symbol": "AAPL", "side": "sell", "order_type": "STOP", "stop_price": 97.0}],
            live_quotes={"SPY": _q(700.0), "QQQ": _q(600.0), "XLK": _q(250.0), "AAPL": _q(102.0)},
            now_et=now_open,
            is_market_open=True,
            bridge=bridge,
            enforce=True,
        )
        assert snaps_live_blocked[0].enforce is False
        bridge.replace_stop.assert_not_called()
    finally:
        app_cfg.LIVE_TRADING = orig_live


def test_c11_enforce_defaults_to_false_and_cycle_is_observe_only(tmp_path, monkeypatch):
    """P0-1: SWING_PROTECTION_ENFORCE defaults to False and run_swing_protection_shadow_cycle is observe-only."""
    import os
    from unittest.mock import MagicMock
    import config as app_cfg

    if "SWING_PROTECTION_ENFORCE" not in os.environ:
        assert app_cfg.SWING_PROTECTION_ENFORCE is False

    class _FakeTicker:
        def __init__(self, sym: str):
            self.sym = sym

        def history(self, period="60d", interval="1d", auto_adjust=True):
            if interval == "1d":
                return _bars([100.0] * 20, end_date=dt.date(2026, 11, 13))
            return None

    fake_yf = MagicMock()
    fake_yf.Ticker.side_effect = lambda sym: _FakeTicker(sym)
    monkeypatch.setitem(__import__("sys").modules, "yfinance", fake_yf)

    now_open = dt.datetime(2026, 11, 16, 10, 0, tzinfo=ZoneInfo("America/New_York"))
    qts = (now_open - dt.timedelta(seconds=2)).astimezone(dt.timezone.utc).timestamp()
    px_map = {"SPY": 97.0, "QQQ": 96.0, "XLK": 97.0, "AAPL": 99.0}

    bridge = MagicMock()
    bridge.mode = "swing"
    bridge.dry_run = False
    bridge.is_paper = True
    bridge.is_connected = True
    bridge.positions_plain.return_value = [
        {"symbol": "AAPL", "qty": 10, "avg_entry_price": 100.0, "current_price": 99.0}
    ]
    bridge.working_orders_plain.return_value = [
        {"symbol": "AAPL", "side": "sell", "order_type": "STOP", "stop_price": 95.0}
    ]
    bridge.get_quote.side_effect = lambda s: {
        "source": "alpaca",
        "is_realtime": True,
        "timestamp": qts,
        "bid": px_map.get(s, 100.0) - 0.01,
        "ask": px_map.get(s, 100.0) + 0.01,
        "mid": px_map.get(s, 100.0),
    }

    snaps = run_swing_protection_shadow_cycle(
        bridge,
        is_market_open=True,
        telemetry_path=tmp_path / "default_shadow.jsonl",
        risk_store_path=tmp_path / "default_risk.json",
        now_et=now_open,
    )
    assert len(snaps) == 1
    assert snaps[0].shock_state == "MARKET_SHOCK"
    assert snaps[0].enforce is False
    assert snaps[0].enforced_stop is None
    bridge.replace_stop.assert_not_called()


def test_c11_shock_tighten_once_per_shock_latch_prevents_compounding(tmp_path):
    """P0-1: Repeated MARKET_SHOCK cycles tighten at most once per position (persists across instances)."""
    from unittest.mock import MagicMock

    et = ZoneInfo("America/New_York")
    now_open = dt.datetime(2026, 11, 20, 14, 30, tzinfo=et)
    fresh_ts = (now_open - dt.timedelta(seconds=2)).astimezone(dt.timezone.utc).timestamp()

    def _q(px: float):
        return {
            "source": "alpaca",
            "is_realtime": True,
            "timestamp": fresh_ts,
            "bid": px - 0.01,
            "ask": px + 0.01,
            "mid": px,
        }

    risk_path = tmp_path / "risk_latch.json"
    save_risk_basis(
        PositionRiskBasis(
            symbol="QQQ",
            entry_price=614.30,
            initial_stop_price=589.86,
            initial_risk_per_share=24.44,
            initial_total_risk=366.60,
            shares=15,
            entry_timestamp_utc="2026-11-20T14:31:11+00:00",
        ),
        path=risk_path,
    )

    spy = _bars([715.0] * 20, end_date=dt.date(2026, 11, 19))
    qqq = _bars([645.0] * 20, end_date=dt.date(2026, 11, 19), high_bump=2.0)

    bridge = MagicMock()
    bridge.mode = "swing"
    bridge.dry_run = False
    bridge.is_paper = True
    bridge.replace_stop.return_value = "stop_ord_1"

    mon1 = SwingProtectionShadowMonitor(
        telemetry_path=tmp_path / "shadow1.jsonl",
        risk_store_path=risk_path,
        news_fetcher=lambda sym: [],
    )
    pos = [{
        "symbol": "QQQ",
        "qty": 15,
        "avg_entry_price": 614.30,
        "current_price": 614.05,
        "entry_timestamp_utc": "2026-11-20T14:31:11+00:00",
    }]

    # Cycle 1: tightens once (midpoint = 589.86 + 0.5*(614.05 - 589.86) -> 601.95; below floor 614.05*(1-0.015)=604.84)
    s1 = mon1.evaluate_positions(
        positions=pos,
        frames={"SPY": spy, "QQQ": qqq},
        working_orders=[{"symbol": "QQQ", "side": "sell", "order_type": "STOP", "stop_price": 589.86}],
        live_quotes={"SPY": _q(695.0), "QQQ": _q(614.05)},
        now_et=now_open,
        is_market_open=True,
        bridge=bridge,
        enforce=True,
    )
    assert s1[0].shock_state == "MARKET_SHOCK"
    assert s1[0].enforced_stop == 601.95
    bridge.replace_stop.assert_called_once_with(symbol="QQQ", new_stop_price=601.95)

    # Cycle 2 on same monitor with updated stop on broker -> NO second tightening
    bridge.replace_stop.reset_mock()
    s2 = mon1.evaluate_positions(
        positions=pos,
        frames={"SPY": spy, "QQQ": qqq},
        working_orders=[{"symbol": "QQQ", "side": "sell", "order_type": "STOP", "stop_price": 601.95}],
        live_quotes={"SPY": _q(690.0), "QQQ": _q(614.33)},
        now_et=now_open + dt.timedelta(minutes=30),
        is_market_open=True,
        bridge=bridge,
        enforce=True,
    )
    assert s2[0].shock_tightened_stop is None
    assert s2[0].recommended_tightened_stop is None
    assert s2[0].enforced_stop is None
    bridge.replace_stop.assert_not_called()

    # Cycle 3 on a fresh monitor instance -> persisted shock_tightened latch still blocks compounding
    mon2 = SwingProtectionShadowMonitor(
        telemetry_path=tmp_path / "shadow2.jsonl",
        risk_store_path=risk_path,
        news_fetcher=lambda sym: [],
    )
    s3 = mon2.evaluate_positions(
        positions=pos,
        frames={"SPY": spy, "QQQ": qqq},
        working_orders=[{"symbol": "QQQ", "side": "sell", "order_type": "STOP", "stop_price": 601.95}],
        live_quotes={"SPY": _q(688.0), "QQQ": _q(614.50)},
        now_et=now_open + dt.timedelta(minutes=60),
        is_market_open=True,
        bridge=bridge,
        enforce=True,
    )
    assert s3[0].shock_tightened_stop is None
    assert s3[0].enforced_stop is None
    bridge.replace_stop.assert_not_called()


def test_c11_shock_tighten_anchors_to_initial_stop_even_without_latch(tmp_path):
    """P0-1: Shock tightening anchors on initial_stop_price, not an already-raised current_stop."""
    from strategies.swing_protection_shadow import evaluate_profit_giveback

    norm_df = _bars([100.0] * 20, end_date=dt.date(2026, 11, 19), high_bump=0.1)
    basis = PositionRiskBasis(
        symbol="AAPL",
        entry_price=100.0,
        initial_stop_price=95.0,
        initial_risk_per_share=5.0,
        initial_total_risk=50.0,
        shares=10,
        entry_timestamp_utc="2026-11-18T15:00:00+00:00",
        shock_tightened=False,
    )
    # Initial midpoint would be 95 + 0.5*(99.5 - 95) = 97.25; current_stop is already 97.50 -> must return None
    res = evaluate_profit_giveback(
        "AAPL",
        entry_price=100.0,
        current_price=99.5,
        current_stop=97.50,
        current_tp=110.0,
        stock_df=norm_df,
        shock_state="MARKET_SHOCK",
        risk_basis=basis,
    )
    assert res["shock_tightened_stop"] is None


def test_c11_shock_tighten_respects_atr_floor(tmp_path):
    """P0-1: High-ATR series caps shock_tightened_stop at current_price - 1.0 * ATR14."""
    from strategies.swing_protection_shadow import evaluate_profit_giveback

    # Build bars with High = c + 4.5, Low = c - 0.5 -> TR = 5.0 -> ATR14 = 5.0 (5% > 1.5% floor)
    high_vol_df = _bars([100.0] * 20, end_date=dt.date(2026, 11, 19), high_bump=4.5)
    basis = PositionRiskBasis(
        symbol="NVDA",
        entry_price=100.0,
        initial_stop_price=90.0,
        initial_risk_per_share=10.0,
        initial_total_risk=100.0,
        shares=10,
        entry_timestamp_utc="2026-11-18T15:00:00+00:00",
    )
    # Current price 99.0 -> initial midpoint = 94.50, but ATR floor caps at 99.0 - 5.0 = 94.00
    res = evaluate_profit_giveback(
        "NVDA",
        entry_price=100.0,
        current_price=99.0,
        current_stop=90.0,
        current_tp=120.0,
        stock_df=high_vol_df,
        shock_state="MARKET_SHOCK",
        risk_basis=basis,
    )
    assert res["shock_tightened_stop"] == 94.00


def test_c11_async_dispatcher_logs_enforced_vs_observe_only_accurately(tmp_path, caplog):
    """P0-1: Dispatcher background log reflects enforced vs observe-only accurately."""
    import logging
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    disp = SwingShadowAsyncDispatcher()
    bridge = MagicMock()

    with caplog.at_level(logging.INFO, logger="strategies.swing_protection_shadow"):
        caplog.clear()
        disp.dispatch(
            bridge,
            cycle=1,
            telemetry_path=tmp_path / "d1.jsonl",
            cycle_fn=lambda b, **kw: [SimpleNamespace(enforce=True, enforced_stop=98.01)],
        )
        disp.wait(timeout=5.0)
        assert any("logged 1 enforced snapshot(s) (enforced_stops=1)" in r.message for r in caplog.records)

        caplog.clear()
        disp.dispatch(
            bridge,
            cycle=2,
            telemetry_path=tmp_path / "d2.jsonl",
            cycle_fn=lambda b, **kw: [SimpleNamespace(enforce=False, enforced_stop=None)],
        )
        disp.wait(timeout=5.0)
        assert any("logged 1 observe-only snapshot(s) (enforced_stops=0)" in r.message for r in caplog.records)
