"""
tests/test_nov10_p0_p3_runtime_fixes.py — End-to-End Regression Tests for Nov 10 Runtime Fixes (P0–P3).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import config
from observability.provenance import get_build_provenance
from strategies.base import StrategyName, TradeSignal
from strategies.intraday_data import (
    ALPACA_FUTURE_TIMEOUT_SECONDS,
    MarketDataTransportTimeout,
    fetch_batch_intraday_alpaca,
    fetch_intraday_batch,
)
from strategies.orchestrator import is_strategy_admitted_for_texture
from strategies.regime_engine import compute_vwap_breadth, evaluate_market_regime
from strategies.shadow.sideways_candlestick_shadow import SidewaysCandlestickShadowRunner
from strategies.trailing_stop import (
    DynamicTrailingStopManager,
    TrailingStopState,
    get_trailing_manager,
    get_trailing_state_file,
    set_default_trailing_context,
)


@pytest.fixture(autouse=True)
def _preserve_global_runtime_state():
    import strategies.intraday_data as idata_mod
    import strategies.orchestrator as orch_mod
    from strategies.halt_manager import halt_manager

    saved_feed_tel = dict(idata_mod._feed_telemetry)
    saved_last_eval = getattr(orch_mod, "_last_evaluated_5m_bar_str", None)
    saved_last_reg = getattr(orch_mod, "_last_regime_bar_str", None)
    saved_skipped = set(getattr(orch_mod, "_skipped_bar_ids", set()))
    try:
        yield
    finally:
        idata_mod._feed_telemetry.clear()
        idata_mod._feed_telemetry.update(saved_feed_tel)
        idata_mod.reset_sdk_inflight_state()
        orch_mod._last_evaluated_5m_bar_str = saved_last_eval
        orch_mod._last_regime_bar_str = saved_last_reg
        orch_mod._skipped_bar_ids = saved_skipped
        orch_mod._active_5m_bar_evaluation = None
        halt_manager.reset_all()


def _fresh_multi_df(symbols: list[str], interval_sec: int = 60, count: int = 6) -> pd.DataFrame:
    now_u = datetime.now(timezone.utc)
    last_close = now_u - timedelta(seconds=10)
    last_start = last_close - timedelta(seconds=interval_sec)
    first_start = last_start - timedelta(seconds=interval_sec * (count - 1))
    idx = pd.date_range(start=first_start, periods=count, freq=f"{interval_sec}s", tz="UTC")
    frames = []
    for sym in symbols:
        df = pd.DataFrame(
            {
                "symbol": [sym] * count,
                "timestamp": idx,
                "open": np.linspace(100.0, 101.0, count),
                "high": np.linspace(100.5, 101.5, count),
                "low": np.linspace(99.5, 100.5, count),
                "close": np.linspace(100.2, 101.2, count),
                "volume": [5000.0] * count,
            }
        )
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    return combined.set_index(["symbol", "timestamp"])


# ─────────────────────────────────────────────────────────────────────────────
# P0: Runtime IEX Fetch Deadlines & Breadth Batch Recovery
# ─────────────────────────────────────────────────────────────────────────────

def test_p0_effective_timeout_constants_and_no_350s_floor():
    """Verify P0 timeout constants eliminate the 2.0s/3.50s bottleneck while preserving transport invariant."""
    assert config.ALPACA_CHUNK_TIMEOUT_SECONDS == 4.5
    assert config.ALPACA_BREADTH_CHUNK_TIMEOUT_SECONDS == 5.0
    assert config.ALPACA_BREADTH_CHUNK_SIZE == 16
    assert config.DAYTRADE_SYMBOL_FETCH_TIMEOUT_SECONDS == 4.5
    assert config.ALPACA_FUTURE_TIMEOUT_SECONDS == 4.5
    assert config.DAYTRADE_BATCH_FETCH_TIMEOUT_S == 10.0
    assert config.REGIME_BREADTH_BATCH_TIMEOUT_SECONDS == 10.0
    assert config.ALPACA_DATA_CONNECT_TIMEOUT == 2.0
    assert config.ALPACA_DATA_READ_TIMEOUT == 5.0
    assert (config.ALPACA_DATA_CONNECT_TIMEOUT + config.ALPACA_DATA_READ_TIMEOUT) > config.ALPACA_CHUNK_TIMEOUT_SECONDS
    assert ALPACA_FUTURE_TIMEOUT_SECONDS == 4.5


@patch("strategies.intraday_data._get_alpaca_credentials", return_value=("PK_TEST", "SK_TEST"))
@patch("strategies.intraday_data._get_alpaca_client", return_value=MagicMock())
@patch("strategies.intraday_data._read_cache", return_value=None)
@patch("strategies.intraday_data._write_cache")
@patch("time.sleep")
def test_p0_regime_breadth_31_symbols_uses_5s_timeout_and_pass2_retry_recovers_100pct(
    mock_sleep, mock_write, mock_read, mock_client, mock_creds
):
    """
    Verify 31 REGIME_BREADTH symbols split into 2 chunks (16 + 15) with timeout=5.0s (not 3.50s),
    and when Chunk 1 times out transiently in Pass 1 while Chunk 2 succeeds, Pass 2 retries
    Chunk 1 within the 10.0s budget and recovers 31/31 (100% >= 95% coverage).
    """
    symbols = [f"SYM{i:02d}" for i in range(1, 32)]
    chunk1_syms = symbols[:16]
    chunk2_syms = symbols[16:]

    recorded_timeouts = []
    call_idx = {"n": 0}

    def fake_sdk(client, req, timeout=None):
        call_idx["n"] += 1
        recorded_timeouts.append(timeout)
        req_syms = list(req.symbol_or_symbols)
        if call_idx["n"] == 1:
            assert req_syms == chunk1_syms
            raise MarketDataTransportTimeout(f"Simulated transient IEX timeout ({timeout:.2f}s)")
        elif call_idx["n"] == 2:
            assert req_syms == chunk2_syms
            return MagicMock(df=_fresh_multi_df(chunk2_syms, interval_sec=60))
        else:
            assert req_syms == chunk1_syms
            return MagicMock(df=_fresh_multi_df(chunk1_syms, interval_sec=60))

    with patch("strategies.intraday_data._sdk_get_stock_bars_soft_bounded", side_effect=fake_sdk):
        res = fetch_batch_intraday_alpaca(
            symbols,
            interval="1m",
            lookback_days=1,
            purpose="REGIME_BREADTH",
            total_timeout_seconds=10.0,
        )

    assert len(res) == 31, f"Expected 31/31 symbols recovered via Pass-2 retry, got {len(res)}"
    assert call_idx["n"] == 3
    # First chunk timeout must be 5.0s (never 3.50s)
    assert recorded_timeouts[0] == pytest.approx(5.0, abs=0.05)


# ─────────────────────────────────────────────────────────────────────────────
# P1: Excessive SIDEWAYS Candlestick Rejection & Paper-Only Shadow Comparison
# ─────────────────────────────────────────────────────────────────────────────

def test_p1_baseline_preserves_sideways_candlestick_rejection_and_shadow_evaluates_11_candidates(tmp_path, monkeypatch):
    """
    Verify:
    1. BASELINE strictly rejects CANDLESTICK in SIDEWAYS texture (zero parameter drift).
    2. SidewaysCandlestickShadowRunner evaluates all 11 rejected Nov 10 symbols, records all 12
       downstream safety gates, distinguishes CONDITIONAL_HQ_SIDEWAYS_SHADOW from UNFILTERED_SIDEWAYS_SHADOW,
       and simulates forward net R and net P&L with realistic execution costs.
    """
    monkeypatch.setattr(config, "PAPER_EXPERIMENT_LANE_ENABLED", False)
    admitted, is_exp, tag = is_strategy_admitted_for_texture(
        StrategyName.CANDLESTICK, "SIDEWAYS", bridge=None
    )
    assert admitted is False
    assert is_exp is False
    assert tag is None

    nov10_symbols = ["TSLA", "SPY", "BAC", "UBER", "AVGO", "NFLX", "COST", "GS", "MS", "XOM", "ORCL"]
    log_file = tmp_path / "sideways_candlestick_shadow.jsonl"
    runner = SidewaysCandlestickShadowRunner(log_path=log_file)

    monkeypatch.setattr("strategies.orchestrator.is_past_strategy_cutoff", lambda _s: False, raising=False)
    monkeypatch.setattr("strategies.session.is_lunch_chop_window", lambda: False, raising=False)

    entry_bar_ts = "2026-11-10T15:10:00+00:00"
    records = []
    for idx, sym in enumerate(nov10_symbols):
        # First 5 symbols meet HQ criteria (conf >= 0.65, rr >= 1.80, vol_ratio >= 1.20)
        is_hq_input = idx < 5
        conf = 0.72 if is_hq_input else 0.61
        target_px = 104.0 if is_hq_input else 103.0  # risk=2.0 -> rr=2.0 vs rr=1.5
        vol_ratio = 1.45 if is_hq_input else 1.05
        sig = TradeSignal(
            symbol=sym,
            strategy=StrategyName.CANDLESTICK,
            side="BUY",
            confidence=conf,
            entry_price=100.0,
            stop_price=98.0,
            target_price=target_px,
            atr=1.5,
            risk_per_share=2.0,
            reason="Bullish Engulfing",
            bar_timestamp=entry_bar_ts,
            metadata={
                "pattern": "BULLISH_ENGULFING",
                "raw_confidence": conf,
                "volume_ratio": vol_ratio,
                "rsi": 54.0,
            },
        )
        rec = runner.evaluate_rejected_candidate(
            sig,
            market_texture="SIDEWAYS",
            regime_res=MagicMock(mode="RISK_ON", allow_new_longs=True, confidence_boost=0.0, position_scale=1.0),
            bridge=None,
            cached_open_positions=[],
            open_orders=[],
            cycle_id="nov10_2210",
        )
        assert rec is not None
        assert len(rec.downstream_gates) == 12
        assert rec.all_downstream_gates_passed is True
        assert rec.is_high_quality_conditional is is_hq_input
        records.append(rec)

    # Simulate forward 5m bars (strictly after entry_bar_ts):
    # HQ candidates hit target (+2.0R gross); non-HQ candidates hit stop (-1.0R gross)
    fwd_times = pd.date_range(start="2026-11-10T15:10:00+00:00", periods=4, freq="5min", tz="UTC")
    for idx, sym in enumerate(nov10_symbols):
        if idx < 5:
            df_fwd = pd.DataFrame(
                {
                    "open": [100.0, 100.2, 101.5, 103.0],
                    "high": [100.5, 101.8, 104.5, 104.8],
                    "low": [99.5, 99.8, 101.0, 102.5],
                    "close": [100.0, 101.5, 104.1, 104.2],
                    "volume": [10000] * 4,
                },
                index=fwd_times,
            )
        else:
            df_fwd = pd.DataFrame(
                {
                    "open": [100.0, 99.5, 98.5, 98.0],
                    "high": [100.5, 99.8, 98.8, 98.4],
                    "low": [99.5, 98.6, 97.8, 97.5],
                    "close": [100.0, 98.8, 97.9, 97.8],
                    "volume": [10000] * 4,
                },
                index=fwd_times,
            )
        resolved = runner.update_with_bars(sym, df_fwd)
        assert len(resolved) == 1

    comparison = runner.compare_cohorts()
    assert comparison["total_evaluated"] == 11
    assert comparison["downstream_gates_passed"] == 11
    assert comparison["hq_conditional_eligible"] == 5
    assert comparison["UNFILTERED_SIDEWAYS_SHADOW"]["count"] == 11
    assert comparison["CONDITIONAL_HQ_SIDEWAYS_SHADOW"]["count"] == 5
    assert comparison["CONDITIONAL_HQ_SIDEWAYS_SHADOW"]["net_expectancy_r"] > 1.5
    assert comparison["CONDITIONAL_HQ_SIDEWAYS_SHADOW"]["improves_over_baseline"] is True
    assert log_file.exists()
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 22  # 11 CANDIDATE_EVALUATED + 11 OUTCOME_RESOLVED


def test_p1_shadow_runner_blocks_live_account(tmp_path, monkeypatch):
    """Verify SidewaysCandlestickShadowRunner refuses to run if live trading or live endpoint is detected."""
    runner = SidewaysCandlestickShadowRunner(log_path=tmp_path / "shadow.jsonl")
    live_bridge = MagicMock()
    live_bridge.account_id = "LIVE_ACCOUNT_999"
    live_bridge.base_url = "https://api.alpaca.markets"
    assert runner.is_enabled(bridge=live_bridge) is False


# ─────────────────────────────────────────────────────────────────────────────
# P2: Trailing-Stop Persistence & Startup Single-Instance Reconciliation
# ─────────────────────────────────────────────────────────────────────────────

def test_p2_startup_context_avoids_duplicate_manager_and_preserves_valid_state(tmp_path, monkeypatch):
    """
    Verify:
    1. Default trailing state file resolves to partitioned trailing_state_daytrade_PA3UODIC5JTA.json.
    2. Calling set_default_trailing_context(mode='daytrade', account_id='PA3UODIC5JTA') reuses the same
       manager instance without re-instantiating or double-logging.
    3. reconcile_startup_stale_state clears only active stops confirmed flat at the broker while preserving
       any active stop backed by a live broker position, open order, pending exit, or unknown broker truth.
    """
    import strategies.trailing_stop as ts_mod
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.delattr("strategies.trailing_stop._trailing_state_override", raising=False)
    monkeypatch.setitem(ts_mod._default_context, "mode", None)
    monkeypatch.setitem(ts_mod._default_context, "account_id", None)

    set_default_trailing_context(mode="daytrade", account_id="PA3UODIC5JTA")
    resolved_file = get_trailing_state_file()
    assert resolved_file.name == "trailing_state_daytrade_PA3UODIC5JTA.json"

    mgr1 = get_trailing_manager(mode="daytrade", account_id="PA3UODIC5JTA")
    set_default_trailing_context(mode="daytrade", account_id="PA3UODIC5JTA")
    mgr2 = get_trailing_manager(mode="daytrade", account_id="PA3UODIC5JTA")
    assert mgr1 is mgr2

    # Reset context so downstream isolation tests in the same session see clean default context
    ts_mod._default_context["mode"] = None
    ts_mod._default_context["account_id"] = None
    ts_mod.STATE_FILE = str(ts_mod.get_trailing_state_file())
    ts_mod._DEFAULT_INITIAL_STATE_FILE = ts_mod.STATE_FILE

    # Populate 2 active stops: AAPL (held at broker) and PLTR (stale, flat at broker)
    state_file = tmp_path / "test_reconcile_state.json"
    mgr = DynamicTrailingStopManager(state_file=state_file)
    mgr.states["AAPL"] = TrailingStopState(
        symbol="AAPL",
        side="BUY",
        entry_price=220.0,
        peak_price=222.0,
        atr=1.5,
        stop_price=218.0,
        trail_multiple=1.5,
        last_updated=1000.0,
        active=True,
        qty=10.0,
    )
    mgr.states["PLTR"] = TrailingStopState(
        symbol="PLTR",
        side="BUY",
        entry_price=60.0,
        peak_price=61.0,
        atr=1.0,
        stop_price=58.5,
        trail_multiple=1.5,
        last_updated=1000.0,
        active=True,
        qty=15.0,
    )
    mgr._save_state()

    # Case A: Broker truth unknown (None) -> fail-closed, nothing deleted
    res_unknown = mgr.reconcile_startup_stale_state(open_position_symbols=None)
    assert res_unknown["status"] == "SKIPPED_BROKER_TRUTH_UNKNOWN"
    assert "AAPL" in mgr.states and "PLTR" in mgr.states

    # Case B: Broker confirms AAPL is open and PLTR is flat -> PLTR cleared, AAPL preserved
    res_rec = mgr.reconcile_startup_stale_state(
        open_position_symbols=["AAPL"],
        open_order_symbols=[],
    )
    assert res_rec["status"] == "RECONCILED"
    assert res_rec["deactivated"] == ["PLTR"]
    assert res_rec["retained"] == ["AAPL"]
    assert "AAPL" in mgr.states
    assert "PLTR" not in mgr.states


# ─────────────────────────────────────────────────────────────────────────────
# P3: Deployed Build Provenance & Source Hash Audit
# ─────────────────────────────────────────────────────────────────────────────

def test_p3_build_provenance_tracks_all_modified_runtime_modules(monkeypatch):
    """Verify get_build_provenance reports valid 64-char SHA-256 hashes for all P0-P3 modules."""
    import observability.provenance as prov_mod
    monkeypatch.setattr(prov_mod, "_CACHED_PROVENANCE", None)
    prov = get_build_provenance()
    module_map = {rel: hsh for rel, _, hsh in prov.module_hashes}

    required_modules = [
        "alpaca_bridge.py",
        "config.py",
        "strategies/intraday_data.py",
        "strategies/regime_engine.py",
        "strategies/orchestrator.py",
        "strategies/trailing_stop.py",
        "strategies/paper_experiment.py",
        "strategies/shadow/sideways_candlestick_shadow.py",
        "strategies/shadow_stream_manager.py",
        "main.py",
    ]
    for mod in required_modules:
        assert mod in module_map, f"Missing {mod} in provenance module_hashes"
        assert len(module_map[mod]) == 64 and module_map[mod] != "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# P0-B: REST SDK Request Lifecycle (Single-Flight, Generation IDs, Late-Result Rejection)
# ─────────────────────────────────────────────────────────────────────────────

def test_p0_rest_sdk_lifecycle_single_flight_and_late_result_rejection(tmp_path, monkeypatch):
    """
    Verify:
    1. Concurrent requests for the same fetch_key join a single flight (client called once).
    2. A timed-out request with cancelled=False cannot be overlapped by a newer request for the same fetch_key.
    3. When the timed-out (cancelled=False) request finishes late, its result is rejected and cannot
       contaminate cache or newer evaluations.
    """
    import threading
    import time
    from strategies.intraday_data import (
        _canonical_sdk_fetch_key,
        _sdk_get_stock_bars_soft_bounded,
        _write_cache,
        get_current_fetch_generation,
        get_market_data_metrics,
        reset_sdk_inflight_state,
    )

    reset_sdk_inflight_state()
    base_metrics = get_market_data_metrics()

    # Part 1: Normal concurrent single-flight join
    sf_client = MagicMock()
    sf_req = MagicMock(symbol_or_symbols=["AAPL", "MSFT"], timeframe="5Min", feed="iex")
    sf_barrier = threading.Event()
    sf_calls = {"n": 0}

    def sf_get_bars(_req):
        sf_calls["n"] += 1
        sf_barrier.wait(timeout=1.0)
        return {"bars": "ok_gen1"}

    sf_client.get_stock_bars.side_effect = sf_get_bars
    results_sf = []

    def worker_sf():
        results_sf.append(_sdk_get_stock_bars_soft_bounded(sf_client, sf_req, timeout=2.0))

    t1 = threading.Thread(target=worker_sf)
    t2 = threading.Thread(target=worker_sf)
    t1.start()
    time.sleep(0.04)
    t2.start()
    time.sleep(0.04)
    sf_barrier.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert sf_calls["n"] == 1
    assert results_sf == [{"bars": "ok_gen1"}, {"bars": "ok_gen1"}]
    after_sf = get_market_data_metrics()
    assert after_sf["single_flight_joined_total"] >= base_metrics["single_flight_joined_total"] + 1

    # Part 2: Timed-out request (cancelled=False) overlap suppression + late result rejection
    to_client = MagicMock()
    to_req = MagicMock(symbol_or_symbols=["NVDA", "AMD"], timeframe="5Min", feed="iex")
    fetch_key = _canonical_sdk_fetch_key(to_req)
    release_stuck = threading.Event()
    to_calls = {"n": 0}

    def slow_then_fast(_req):
        to_calls["n"] += 1
        if to_calls["n"] == 1:
            release_stuck.wait(timeout=2.0)
            return {"bars": "stale_gen"}
        return {"bars": "fresh_gen"}

    to_client.get_stock_bars.side_effect = slow_then_fast

    with pytest.raises(MarketDataTransportTimeout):
        _sdk_get_stock_bars_soft_bounded(to_client, to_req, timeout=0.05)

    stale_gen = get_current_fetch_generation(fetch_key)
    assert stale_gen > 0

    # While call 1 is still stuck in-flight (cancelled=False), an overlapping call for the same fetch_key
    # must be suppressed without invoking client.get_stock_bars a second time!
    with pytest.raises(MarketDataTransportTimeout, match="Single-flight suppression"):
        _sdk_get_stock_bars_soft_bounded(to_client, to_req, timeout=0.2)

    assert to_calls["n"] == 1
    suppressed_gen = get_current_fetch_generation(fetch_key)
    assert suppressed_gen > stale_gen

    # Now release the stuck call 1 thread and verify its late completion is rejected
    release_stuck.set()
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        m = get_market_data_metrics()
        if m["timed_out_in_flight"] == 0 and m["late_completion_total"] > base_metrics["late_completion_total"]:
            break
        time.sleep(0.02)

    m_final = get_market_data_metrics()
    assert m_final["overlapping_timed_out_suppressed_total"] >= base_metrics["overlapping_timed_out_suppressed_total"] + 1
    assert m_final["late_completion_total"] >= base_metrics["late_completion_total"] + 1
    assert m_final["late_result_rejected_total"] >= base_metrics["late_result_rejected_total"] + 1
    assert m_final["timed_out_in_flight"] == 0

    # Verify _write_cache rejects stale generation writes
    sample_df = pd.DataFrame({"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [100]})
    wrote_stale = _write_cache("test_stale_gen_key", sample_df, generation_id=stale_gen, fetch_key=fetch_key)
    assert wrote_stale is False

    # Subsequent fresh request after stuck thread finished succeeds cleanly
    fresh_res = _sdk_get_stock_bars_soft_bounded(to_client, to_req, timeout=1.0)
    assert fresh_res == {"bars": "fresh_gen"}
    assert to_calls["n"] == 2


# ─────────────────────────────────────────────────────────────────────────────
# P0-C: Absolute UTC 5-Minute Bar-Boundary Scheduler & Non-Overlapping Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def test_p0_5m_bar_boundary_scheduler_zero_drift_and_no_overlapping_evaluations():
    """
    Verify:
    1. compute_next_bar_schedule anchors wakeup deadlines to exact UTC 5m bar boundaries (+1.0s)
       with 0.0s cumulative drift across variable work durations (4s to 28s) over 12 consecutive 5m bars.
    2. 90.0s publication timeout is strictly respected.
    3. Overlapping concurrent calls for the same 5m bar are serialized and never evaluate the same bar twice.
    """
    import threading
    import time
    import strategies.orchestrator as orch
    from strategies.orchestrator import compute_next_bar_schedule

    # Simulate 12 consecutive 5-minute bars (14:00 UTC -> 15:00 UTC) with variable work durations
    work_durations = [4.2, 18.7, 27.9, 12.1, 6.5, 22.4, 9.8, 15.3, 25.0, 7.6, 19.2, 11.4]
    base_boundary = datetime(2026, 11, 10, 14, 0, 0, tzinfo=timezone.utc)
    sim_mono = 1000.0
    evaluated_bars = []
    boundary_arrival_drifts = []

    for i, work_s in enumerate(work_durations):
        boundary_utc = base_boundary + timedelta(minutes=5 * i)
        # Wakeup arrives at boundary + 1.0s
        arrival_utc = boundary_utc + timedelta(seconds=1.0)
        completed_bar_str = (boundary_utc - timedelta(minutes=5)).isoformat()

        # Before evaluation: within publication window (bar_age=1.0s <= 90.0s)
        sched_pre = compute_next_bar_schedule(
            now_utc=arrival_utc,
            now_mono=sim_mono,
            last_evaluated_bar_str=evaluated_bars[-1] if evaluated_bars else None,
            skipped_bar_ids=set(),
            pub_timeout_s=90.0,
        )
        assert sched_pre.within_publication_window is True
        assert sched_pre.bar_already_evaluated is False

        # Perform bar evaluation taking variable work_s seconds
        evaluated_bars.append(completed_bar_str)
        finish_utc = arrival_utc + timedelta(seconds=work_s)
        sim_mono += work_s

        # Step through intra-bar heartbeats until next 5m bar boundary
        cur_utc = finish_utc
        while True:
            sched = compute_next_bar_schedule(
                now_utc=cur_utc,
                now_mono=sim_mono,
                last_evaluated_bar_str=completed_bar_str,
                skipped_bar_ids=set(),
                pub_timeout_s=90.0,
                intra_bar_heartbeat_s=15.0,
                boundary_arrival_offset_s=1.0,
            )
            cur_utc = cur_utc + timedelta(seconds=sched.sleep_seconds)
            sim_mono = sched.next_deadline_mono
            if sched.reason == "ALIGN_TO_NEXT_5M_BAR_BOUNDARY":
                break

        expected_next_eval_utc = boundary_utc + timedelta(minutes=5, seconds=1.0)
        drift_s = abs((cur_utc - expected_next_eval_utc).total_seconds())
        boundary_arrival_drifts.append(drift_s)

    assert len(evaluated_bars) == 12
    assert max(boundary_arrival_drifts) == pytest.approx(0.0, abs=1e-3)

    # Verify publication timeout (>90.0s) transitions out of publication window
    late_utc = datetime(2026, 11, 10, 15, 1, 35, tzinfo=timezone.utc)  # 95s after 15:00 boundary
    sched_late = compute_next_bar_schedule(
        now_utc=late_utc,
        now_mono=sim_mono,
        last_evaluated_bar_str="2026-11-10T14:50:00+00:00",
        skipped_bar_ids=set(),
        pub_timeout_s=90.0,
    )
    assert sched_late.within_publication_window is False
    assert sched_late.bar_age_seconds == pytest.approx(95.0, abs=0.01)

    # Verify overlapping concurrent calls for the same 5m bar evaluate only ONCE
    orch._last_evaluated_5m_bar_str = "2026-11-10T14:00:00+00:00"
    orch._skipped_bar_ids = set()
    orch._active_5m_bar_evaluation = None
    orch._effective_config_dumped = True
    prev_suppressed = orch._overlapping_bar_suppressed_count

    mock_bridge = MagicMock()
    mock_bridge._connected = True
    mock_bridge.is_connected = True
    mock_bridge._daytrade_suspended = False
    mock_bridge.entry_gate = MagicMock(halted=False, reasons=[])
    mock_bridge.ib.positions.return_value = []
    mock_bridge.get_net_liquidation.return_value = 100000.0
    mock_bridge.get_trailing_stop_manager.return_value = None
    del mock_bridge.sync_today_trades_to_journal

    eval_calls = {"n": 0}
    entered_eval = threading.Event()
    eval_gate = threading.Event()

    def slow_eval_parallel(watchlist, bridge=None, **kwargs):
        eval_calls["n"] += 1
        entered_eval.set()
        eval_gate.wait(timeout=5.0)
        return []

    from strategies.regime_engine import MarketRegimeResult
    from strategies.halt_manager import halt_manager
    import strategies.validation_lane  # noqa: F401
    import strategies.execution_health  # noqa: F401
    import strategies.event_guard  # noqa: F401
    import strategies.watchdog  # noqa: F401
    halt_manager.reset_all()
    healthy_regime = MarketRegimeResult(
        mode="RISK_ON",
        score=2,
        allow_new_longs=True,
        allow_new_shorts=False,
        halt_new_entries=False,
        requires_opening_buffer=False,
        position_scale=1.0,
        confidence_boost=0.0,
        market_texture="TRENDING",
    )
    lightweight_tm = MagicMock(
        states={},
        has_unresolved_position_unknown=lambda: False,
        reconcile_startup_stale_state=lambda **kw: {},
    )
    t_boundary = datetime(2026, 11, 10, 14, 10, 5, tzinfo=timezone.utc)
    with patch("strategies.orchestrator.evaluate_symbols_parallel", side_effect=slow_eval_parallel), \
         patch("strategies.orchestrator.today_pnl", return_value=0.0), \
         patch("strategies.regime_engine.evaluate_market_regime", return_value=healthy_regime), \
         patch("strategies.session.is_past_opening_buffer", return_value=True), \
         patch("strategies.validation_lane.get_production_risk_equity", return_value=(100000.0, 0.0)), \
         patch("strategies.order_manager.reap_expired_entry_orders", return_value=[]), \
         patch("strategies.trailing_stop.get_trailing_manager", return_value=lightweight_tm), \
         patch("strategies.execution_health.get_execution_health") as mock_hg, \
         patch("strategies.orchestrator.datetime") as mock_dt:
        mock_hg.return_value = MagicMock(
            allows_new_entries=True,
            status=MagicMock(value="healthy"),
            summary="HEALTHY",
            bar_age_seconds=5.0,
            broker_latency_ms=5.0,
        )
        mock_dt.now.return_value = t_boundary
        mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)

        th1 = threading.Thread(
            target=lambda: orch.evaluate_and_execute(["AAPL"], bridge=mock_bridge, live_paper=False)
        )
        th2 = threading.Thread(
            target=lambda: orch.evaluate_and_execute(["AAPL"], bridge=mock_bridge, live_paper=False)
        )
        th1.start()
        assert entered_eval.wait(timeout=10.0), "Thread 1 did not enter evaluate_symbols_parallel in time"
        th2.start()
        th2.join(timeout=5.0)
        eval_gate.set()
        th1.join(timeout=5.0)

    assert eval_calls["n"] == 1
    assert orch._overlapping_bar_suppressed_count >= prev_suppressed + 1


# ─────────────────────────────────────────────────────────────────────────────
# P1-B: Data WebSocket Single-Owner Reconnect Race & Connection Limit Recovery
# ─────────────────────────────────────────────────────────────────────────────

def test_p1_websocket_single_owner_reconnect_and_connection_limit_recovery(tmp_path):
    """
    Reproduce Alpaca's `ValueError("connection limit exceeded")` scenario and verify:
    1. Only one active data-stream owner generation is permitted at a time.
    2. Stale close callbacks from a superseded generation are ignored and cannot open a second connection.
    3. Disconnect, cleanup, backoff, reconnect, and subscribe are serialized under _conn_lock.
    4. `connection limit exceeded` increments health.connection_limit_exceeded_count and recovers
       cleanly on the next reconnect attempt with 0 unrecovered failures.
    """
    import asyncio
    from strategies.shadow_stream_manager import (
        ShadowStreamManager,
        _HardenedStockDataStream,
    )

    mgr = ShadowStreamManager(
        api_key="PK_WS_RACE_TEST",
        secret_key="SK_WS_RACE_TEST",
        watchlist=["AAPL", "MSFT", "NVDA"],
        comparison_log_path=tmp_path / "ws_race_comp.jsonl",
    )
    mgr._active_owner_generation = 101

    stream = _HardenedStockDataStream(
        "PK_WS_RACE_TEST",
        "SK_WS_RACE_TEST",
        manager=mgr,
        owner_generation_id=101,
        connection_limit_base_delay=0.05,
    )
    stream._base_delay = 0.05
    stream._max_delay = 0.10
    stream._handlers = {"bars": {"AAPL": MagicMock()}, "quotes": {"AAPL": MagicMock()}}

    active_sockets = {"current": 0, "max_seen": 0, "connect_calls": 0}

    async def fake_close():
        if active_sockets["current"] > 0:
            active_sockets["current"] -= 1

    async def fake_start_ws():
        active_sockets["connect_calls"] += 1
        active_sockets["current"] += 1
        active_sockets["max_seen"] = max(active_sockets["max_seen"], active_sockets["current"])
        if active_sockets["connect_calls"] == 1:
            # Simulate Alpaca rejecting the first connection with 'connection limit exceeded'
            raise ValueError("connection limit exceeded")

    async def fake_send_sub():
        return None

    async def fake_consume():
        # Once connected on attempt 2, test stale close callback fencing, then stop cleanly
        allowed_stale = await stream.on_StaleCloseCallback(callback_generation_id=99)
        assert allowed_stale is False
        stream._should_run = False

    stream.close = fake_close
    stream._start_ws = fake_start_ws
    stream._send_subscribe_msg = fake_send_sub
    stream._consume = fake_consume

    asyncio.run(stream._run_forever())

    assert active_sockets["connect_calls"] == 2
    assert active_sockets["max_seen"] == 1, "Single-owner lock must prevent >1 concurrent socket"
    assert mgr.health.connection_limit_exceeded_count == 1
    assert mgr.health.reconnect_count == 1
    assert mgr.health.stale_close_callbacks_ignored_count == 1
    assert mgr.health.is_connected is True


# ─────────────────────────────────────────────────────────────────────────────
# P2-B: Stream-Cache-First vs Repeated REST Fetch Benchmark & Strict Isolation
# ─────────────────────────────────────────────────────────────────────────────

@patch("strategies.intraday_data._get_alpaca_credentials", return_value=("PK_TEST", "SK_TEST"))
@patch("strategies.intraday_data._get_alpaca_client", return_value=MagicMock())
@patch("strategies.intraday_data._read_cache", return_value=None)
@patch("strategies.intraday_data._write_cache")
def test_p2_stream_cache_first_vs_rest_latency_and_coverage_benchmark(
    mock_write, mock_read, mock_client, mock_creds, tmp_path, monkeypatch
):
    """
    Benchmark stream-cache-first resolution (30 streamed symbols in memory + 1 REST fallback symbol)
    against repeated full-session REST fetching.
    """
    import time
    import strategies.shadow_stream_manager as ssm_mod
    from strategies.intraday_data import get_intraday_feed_telemetry
    from strategies.shadow_stream_manager import ShadowStreamManager, StreamBarRecord

    watchlist_31 = [f"SYM{i:02d}" for i in range(1, 31)] + ["ORCL"]
    mgr = ShadowStreamManager(
        api_key="PK_BENCH",
        secret_key="SK_BENCH",
        watchlist=watchlist_31,
        max_stream_symbols=30,
        comparison_log_path=tmp_path / "bench_comp.jsonl",
    )

    now_epoch = time.time()
    # Align to last completed 5m boundary so resampled 5m bars are fresh and closed
    aligned_5m_end = int(now_epoch // 300) * 300
    start_1m = aligned_5m_end - (30 * 60)  # 30 minutes of 1m bars (6 completed 5m bars)

    with mgr._lock:
        mgr.health.is_connected = True
        mgr.health.last_heartbeat = now_epoch
        for sym in mgr.streamed_symbols:
            bars = []
            for m in range(30):
                b_ts = float(start_1m + m * 60)
                bars.append(
                    StreamBarRecord(
                        symbol=sym,
                        timestamp=b_ts,
                        open=100.0 + m * 0.05,
                        high=100.5 + m * 0.05,
                        low=99.5 + m * 0.05,
                        close=100.2 + m * 0.05,
                        volume=2000.0,
                    )
                )
            mgr._bars[sym] = bars

    monkeypatch.setattr(ssm_mod, "shadow_stream_manager", mgr)
    monkeypatch.setattr(config, "STREAM_CACHE_FIRST_ENABLED", True)
    monkeypatch.setattr(config, "ENTRY_BAR_CLOSE_GRACE_SECONDS", 300.0, raising=False)
    monkeypatch.setattr(config, "DAYTRADE_MAX_BAR_STALENESS_SECONDS", 300.0, raising=False)

    rest_calls = {"n": 0, "symbols_queried": []}

    def fake_rest_sdk(client, req, timeout=None):
        rest_calls["n"] += 1
        req_syms = list(req.symbol_or_symbols)
        rest_calls["symbols_queried"].extend(req_syms)
        return MagicMock(df=_fresh_multi_df(req_syms, interval_sec=300, count=6))

    # Pre-warm lazy SDK imports so benchmark measures actual stream-cache vs REST execution
    import alpaca.data.historical  # noqa: F401
    import alpaca.data.requests  # noqa: F401
    import alpaca.data.timeframe  # noqa: F401

    t0 = time.perf_counter()
    with patch("strategies.intraday_data._sdk_get_stock_bars_soft_bounded", side_effect=fake_rest_sdk):
        res = fetch_batch_intraday_alpaca(
            watchlist_31,
            interval="5m",
            lookback_days=1,
            purpose="ENTRY_SIGNAL",
            total_timeout_seconds=10.0,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # All 30 streamed symbols served from memory; only the 31st symbol (ORCL) hits REST!
    assert len(res) == 31
    assert rest_calls["n"] == 1
    assert rest_calls["symbols_queried"] == ["ORCL"]
    assert res["SYM01"].attrs.get("bar_source") == "alpaca_stream_cache"
    # Structural assertions above are the proof of cache-first behaviour; the wall-clock bound is
    # only a generous sanity ceiling so the test is not flaky under full-suite CPU contention.
    assert elapsed_ms < 2500.0
    tel = get_intraday_feed_telemetry()
    assert tel["last_batch_coverage"] == 1.0
    assert tel["last_batch_reasons"]["SYM01"] == "stream_cache_valid"


def test_p2_strict_account_isolation_daytrade_vs_swing_and_shadow_zero_order_invariant(tmp_path, monkeypatch):
    """
    Verify:
    1. Strict account isolation between Daytrade (PA3UODIC5JTA) and Swing (PA3R71I7JFDZ)
       trailing-stop managers (separate files, separate instances, zero cross-account mutation).
    2. Shadow runners (SidewaysCandlestickShadowRunner and ShadowStreamManager) never submit
       or mutate broker orders.
    """
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.delattr("strategies.trailing_stop._trailing_state_override", raising=False)

    dt_mgr = get_trailing_manager(mode="daytrade", account_id="PA3UODIC5JTA")
    sw_mgr = get_trailing_manager(mode="swing", account_id="PA3R71I7JFDZ")

    assert dt_mgr is not sw_mgr
    assert Path(dt_mgr.STATE_FILE).name == "trailing_state_daytrade_PA3UODIC5JTA.json"
    assert Path(sw_mgr.STATE_FILE).name == "trailing_state_swing_PA3R71I7JFDZ.json"

    sw_mgr.states["NVDA"] = TrailingStopState(
        symbol="NVDA",
        side="BUY",
        entry_price=216.82,
        peak_price=220.00,
        atr=4.5,
        stop_price=208.00,
        trail_multiple=2.0,
        last_updated=1000.0,
        active=True,
        qty=45.0,
    )
    sw_mgr._save_state()

    dt_mgr.states["TSLA"] = TrailingStopState(
        symbol="TSLA",
        side="BUY",
        entry_price=250.00,
        peak_price=252.00,
        atr=3.0,
        stop_price=245.50,
        trail_multiple=1.5,
        last_updated=1000.0,
        active=True,
        qty=5.0,
    )
    dt_mgr._save_state()

    # Reconciling Daytrade as completely flat at broker must NOT touch Swing's NVDA stop
    dt_rec = dt_mgr.reconcile_startup_stale_state(open_position_symbols=[], open_order_symbols=[])
    assert dt_rec["deactivated"] == ["TSLA"]
    assert "TSLA" not in dt_mgr.states
    assert "NVDA" in sw_mgr.states and sw_mgr.states["NVDA"].active is True

    # Verify Shadow runner cannot call broker order placement methods
    paper_bridge = MagicMock()
    paper_bridge.account_id = "PA3UODIC5JTA"
    paper_bridge.base_url = "https://paper-api.alpaca.markets"
    shadow_runner = SidewaysCandlestickShadowRunner(log_path=tmp_path / "shadow_no_order.jsonl")
    sig = TradeSignal(
        symbol="TSLA",
        strategy=StrategyName.CANDLESTICK,
        side="BUY",
        confidence=0.75,
        entry_price=250.0,
        stop_price=245.0,
        target_price=260.0,
        atr=2.5,
        risk_per_share=5.0,
        reason="Hammer",
    )
    shadow_runner.evaluate_rejected_candidate(
        sig,
        market_texture="SIDEWAYS",
        regime_res=MagicMock(mode="RISK_ON", allow_new_longs=True, confidence_boost=0.0, position_scale=1.0),
        bridge=paper_bridge,
    )
    paper_bridge.place_bracket_order.assert_not_called()
    paper_bridge.submit_order.assert_not_called()

