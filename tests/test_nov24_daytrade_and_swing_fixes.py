"""
Offline regression tests for Nov 24 Daytrade Execution Lifecycle (A1–A3)
and Swing Console/Data Manager (B1–B2, C13) fixes.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest import mock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

import config
import data_manager
import main as app_main
from alpaca_bridge import AlpacaBridge, CloseOutcome, OrderTruth, PositionCloseResult, PositionTruth
from predictor import Signal
from strategies.base import StrategyName, TradeSignal
from strategies.entry_lifecycle import (
    EntryLifecycleState,
    EntryOrderLifecycle,
    ProtectionEvaluation,
    ProtectionState,
)
from strategies.halt_manager import (
    LATCHING_HALT_DAILY_LOSS_BREACH,
    LATCHING_HALT_PROTECTION_FAILURE,
    halt_manager,
)
from strategies.order_idempotency import idempotency_manager
from strategies.order_manager import reap_expired_entry_orders
from strategies.trailing_stop import DynamicTrailingStopManager, TrailingStopState


def _dt_signal(symbol: str = "BAC", side: str = "BUY") -> TradeSignal:
    return TradeSignal(
        symbol=symbol,
        strategy=StrategyName.CANDLESTICK,
        side=side,
        confidence=0.72,
        entry_price=48.35,
        stop_price=48.22,
        target_price=48.61,
        atr=0.18,
        risk_per_share=0.13,
        reason="unit_test",
    )


@pytest.fixture(autouse=True)
def _clean_singletons():
    halt_manager.reset_all()
    idempotency_manager.clear()
    yield
    halt_manager.reset_all()
    idempotency_manager.clear()


# ==============================================================================
# Daytrade Fix A1: Partial-Fill Bracket PARTIAL_FILL_PROTECTING & Reaper Safety
# ==============================================================================
def test_a1_verified_partial_fill_skips_unfilled_ttl_reaper_and_finalizes_on_complete():
    """
    Replays BAC incident: 80/82 shares fill and are stop-protected before 60s TTL.
    Entry transitions to PARTIAL_FILL_PROTECTING so TTL reaper does NOT halt it;
    final 2 shares at t=148s finalize cleanly and release idempotency.
    """
    trail_mgr = mock.MagicMock()
    life = EntryOrderLifecycle(trailing_manager=trail_mgr)
    sig = _dt_signal("BAC", "BUY")

    ok_res, _ = idempotency_manager.reserve("BAC", side="BUY")
    assert ok_res is True
    idempotency_manager.bind_parent("BAC", "parent-bac-1", side="BUY")

    now = time.time()
    life.register_submission(
        parent_order_id="parent-bac-1",
        signal=sig,
        requested_qty=82.0,
        stop_order_id="stop-bac-1",
        target_order_id="tp-bac-1",
        submitted_entry_price=48.35,
        submitted_stop_price=48.22,
        submitted_target_price=48.61,
        expires_at=now + 60.0,
    )

    bridge = AlpacaBridge(mode="daytrade")
    bridge._connected = True
    bridge._client = mock.MagicMock()

    prot_eval = ProtectionEvaluation(
        state=ProtectionState.PROTECTED_COMPLETE,
        resolved_stop_id="stop-bac-1",
        resolved_target_id="tp-bac-1",
        reason="Active stop covers partial fill",
    )
    with mock.patch.object(life, "evaluate_protection_state", return_value=prot_eval):
        ok_partial = life.on_parent_fill(
            bridge=bridge,
            parent_order_id="parent-bac-1",
            cumulative_filled_qty=80.0,
            average_fill_price=48.35,
            execution_id="exec-bac-80",
        )
    assert ok_partial is True

    pending_entry = life.get_pending_entry("parent-bac-1")
    assert pending_entry is not None
    assert pending_entry.state == EntryLifecycleState.PARTIAL_FILL_PROTECTING

    # At t = +65s (past 60s TTL), reaper must NOT claim, cancel, or halt BAC
    with mock.patch("time.time", return_value=now + 65.0):
        reaped = reap_expired_entry_orders(bridge=bridge, lifecycle=life)
    assert reaped == []
    assert not bridge.entry_gate.halted
    assert halt_manager.entries_allowed()

    # Final 2 shares fill -> complete (82/82) -> finalized & reservation released
    with mock.patch.object(life, "evaluate_protection_state", return_value=prot_eval):
        ok_full = life.on_parent_fill(
            bridge=bridge,
            parent_order_id="parent-bac-1",
            cumulative_filled_qty=82.0,
            average_fill_price=48.35,
            execution_id="exec-bac-82",
        )
    assert ok_full is True
    assert life.get_pending_entry("parent-bac-1") is None
    assert not idempotency_manager.has_reservation("BAC", side="BUY")


def test_a1_partial_parent_terminal_fails_closed_if_stop_cascade_canceled():
    """If a PARTIAL_FILL_PROTECTING parent terminates and stop protection is gone, fail closed."""
    life = EntryOrderLifecycle(trailing_manager=mock.MagicMock())
    sig = _dt_signal("BAC", "BUY")
    entry = life.register_submission(
        parent_order_id="parent-bac-2",
        signal=sig,
        requested_qty=82.0,
        stop_order_id="stop-bac-2",
        target_order_id="tp-bac-2",
    )
    entry.cumulative_filled_qty = 80.0
    entry.average_fill_price = 48.35
    entry.state = EntryLifecycleState.PARTIAL_FILL_PROTECTING

    bridge = AlpacaBridge(mode="daytrade")
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge.close_position = mock.MagicMock(return_value=True)

    with mock.patch.object(life, "_protection_covers_fill", return_value=False):
        life.on_parent_terminal("parent-bac-2", "canceled", bridge=bridge)

    assert bridge.entry_gate.halted is True
    assert LATCHING_HALT_PROTECTION_FAILURE in halt_manager.active_halts()
    bridge.close_position.assert_called_once_with("BAC")


# ==============================================================================
# Daytrade Fix A2: Clean Reconciliation Resolves Reaper Halt & Syncs HaltManager
# ==============================================================================
def test_a2_clean_reconciliation_clears_reaper_halt_and_syncs_halt_manager():
    """
    When forced reconciliation verifies all open positions are protected (clean=True)
    and the referenced reaper parent order is terminal/protected, both
    REAPER_RECONCILIATION_REQUIRED and LATCHED_PROTECTION_FAILURE clear cleanly,
    while DAILY_LOSS_BREACH is never auto-cleared.
    """
    from strategies.entry_lifecycle import entry_lifecycle

    bridge = AlpacaBridge(mode="daytrade")
    bridge.account_id = "PA3UODIC5JTA"
    bridge._account_id = "PA3UODIC5JTA"
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge._is_daily_loss_halted = mock.MagicMock(return_value=False)

    reaper_reason = "REAPER_RECONCILIATION_REQUIRED:BAC:parent-bac-99:PARENT_PARTIALLY_OR_FULLY_FILLED_BEFORE_CANCEL"
    bridge.entry_gate.halt(reaper_reason)
    bridge._daytrade_suspended = True
    halt_manager.add(LATCHING_HALT_PROTECTION_FAILURE)

    bridge.positions_plain = mock.MagicMock(return_value=[{"symbol": "BAC", "qty": 82.0}])
    bridge.working_orders_plain = mock.MagicMock(return_value=[{
        "id": "stop-bac-99",
        "symbol": "BAC",
        "action": "SELL",
        "side": "sell",
        "order_type": "STOP",
        "qty": 82.0,
        "status": "new",
        "tif": "GTC",
        "stop_price": 48.22,
        "order_ref": "stop-ref-bac-99",
    }])
    bridge.get_order_truth = mock.MagicMock(return_value=OrderTruth(
        id="parent-bac-99",
        symbol="BAC",
        side="BUY",
        status="filled",
        qty=82.0,
        filled_qty=82.0,
        filled_avg_price=48.35,
        is_terminal=True,
    ))

    with mock.patch("strategies.intraday_risk.check_soxx_tech_long_gate", return_value=(True, "OK")), \
         mock.patch.dict(entry_lifecycle._pending, {}, clear=True):
        res = bridge.reconcile_startup_state(manage_stream_state=False, allow_policy_side_effects=True)

    assert res["clean"] is True
    assert reaper_reason not in bridge.entry_gate.reasons
    assert bridge.entry_gate.halted is False
    assert LATCHING_HALT_PROTECTION_FAILURE not in halt_manager.active_halts()
    assert halt_manager.entries_allowed() is True
    assert bridge._daytrade_suspended is False

    # Verify daily loss breach is NEVER auto-cleared by reconciliation
    halt_manager.add(LATCHING_HALT_DAILY_LOSS_BREACH)
    bridge.entry_gate.halt("DAILY_LOSS_LIMIT")
    with mock.patch("strategies.intraday_risk.check_soxx_tech_long_gate", return_value=(True, "OK")), \
         mock.patch.dict(entry_lifecycle._pending, {}, clear=True):
        bridge.reconcile_startup_state(manage_stream_state=False, allow_policy_side_effects=True)
    assert LATCHING_HALT_DAILY_LOSS_BREACH in halt_manager.active_halts()
    assert "DAILY_LOSS_LIMIT" in bridge.entry_gate.reasons


# ==============================================================================
# Daytrade Fix A3: In-Flight close_position Partial Exit Race Guard
# ==============================================================================
def test_a3_inflight_close_position_partial_fill_defers_false_unprotected_race(tmp_path):
    """
    Replays AAPL Time Exit: while close_position_verified is actively awaiting market
    close completion, an intermediate partial_fill (8/11) must NOT trip
    PARTIAL_EXIT_RECONCILIATION_REQUIRED or flag AAPL unprotected in reconcile_startup_state.
    """
    mgr = DynamicTrailingStopManager(state_file=tmp_path / "ts_a3.json")
    mgr.states["AAPL"] = TrailingStopState(
        symbol="AAPL",
        side="BUY",
        entry_price=349.0,
        peak_price=350.0,
        atr=1.2,
        trail_multiple=1.5,
        stop_price=347.2,
        target_price=352.0,
        qty=11.0,
        entry_qty=11.0,
        active=True,
        order_id="stop-aapl-1",
        last_stop_order_id="close-aapl-1",
        last_updated=time.time(),
        entry_time=time.time() - 600.0,
    )

    bridge = AlpacaBridge(mode="daytrade")
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge._schedule_forced_reconciliation = mock.MagicMock()
    bridge._mark_close_position_inflight("AAPL", ttl_seconds=30.0)

    mock_order = SimpleNamespace(symbol="AAPL", side="sell")
    with mock.patch.object(bridge, "get_trailing_stop_manager", return_value=mgr), \
         mock.patch.object(
             bridge,
             "get_position_truth",
             return_value=PositionTruth(symbol="AAPL", qty=3.0, side="LONG", avg_entry_price=349.0, exists=True),
         ):
        handled = bridge.on_exit_order_update(
            order_id="close-aapl-1",
            cumulative_filled_qty=8.0,
            average_fill_price=349.46,
            execution_id="exec-aapl-8",
            status="partially_filled",
            event_name="partial_fill",
            order=mock_order,
            role_info={"role": "STOP", "symbol": "AAPL"},
        )

    assert handled is True
    assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" not in bridge.entry_gate.reasons
    bridge._schedule_forced_reconciliation.assert_not_called()

    # Also verify reconcile_startup_state does not place a competing stop while AAPL close is in-flight
    bridge.positions_plain = mock.MagicMock(return_value=[{"symbol": "AAPL", "qty": 3.0}])
    bridge.working_orders_plain = mock.MagicMock(return_value=[])
    bridge.ensure_protective_stops = mock.MagicMock()
    with mock.patch("strategies.intraday_risk.check_soxx_tech_long_gate", return_value=(True, "OK")), \
         mock.patch.object(bridge, "get_trailing_stop_manager", return_value=mgr):
        rec = bridge.reconcile_startup_state(manage_stream_state=False, allow_policy_side_effects=True)

    assert rec["clean"] is True
    bridge.ensure_protective_stops.assert_not_called()
    bridge._clear_close_position_inflight("AAPL")

    # Fail-closed check: if close_position_verified finishes with PARTIAL residual, it MUST halt!
    bridge.get_position = mock.MagicMock(return_value=11.0)
    with mock.patch.object(
        bridge,
        "_close_position_verified_core",
        return_value=PositionCloseResult(
            outcome=CloseOutcome.PARTIAL,
            symbol="AAPL",
            initial_qty=11.0,
            remaining_qty=3.0,
            filled_qty=8.0,
            order_id="close-aapl-1",
            error="partial timeout",
        ),
    ):
        close_res = bridge.close_position_verified("AAPL")

    assert close_res.outcome == CloseOutcome.PARTIAL
    assert bridge._is_close_position_inflight("AAPL") is False
    assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons


# ==============================================================================
# Swing Fix B1: Console Signals Table & Pre-Gate Telemetry
# ==============================================================================
def test_b1_swing_signals_table_and_telemetry_counts(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    sigs = [
        Signal(
            symbol="XOM",
            action="HOLD",
            confidence=0.66,
            rf_score=0.70,
            lstm_score=0.50,
            xgb_score=0.75,
            trans_score=0.52,
            tech_score=0.62,
            price=156.90,
            reason="RF=0.70 ... → BLOCKED[TRANSITIONING]: ADX zone → HOLD",
            regime="TRANSITIONING",
            spy_price=716.03,
            spy_sma50=759.30,
            adx=21.0,
            vix=29.37,
            raw_action="BUY",
            gate_block_reason="REGIME[TRANSITIONING]",
        ),
        Signal(
            symbol="BAC",
            action="HOLD",
            confidence=0.62,
            rf_score=0.68,
            lstm_score=0.50,
            xgb_score=0.76,
            trans_score=0.58,
            tech_score=0.52,
            price=48.24,
            reason="RF=0.68 ... → BLOCKED[below_threshold]: LSTM AUC < 0.400 → HOLD",
            regime="TRANSITIONING",
            raw_action="BUY",
            gate_block_reason="MODEL_GATE[below_threshold]",
        ),
        Signal(
            symbol="AMZN",
            action="SELL",
            confidence=0.39,
            rf_score=0.36,
            lstm_score=0.48,
            xgb_score=0.25,
            trans_score=0.55,
            tech_score=0.45,
            price=252.00,
            reason="RF=0.36 ... → EXIT_ONLY[below_threshold]: close-long only",
            regime="TRANSITIONING",
            raw_action="SELL",
        ),
    ]

    app_main._print_paper_signals_table(sigs)
    out_table = capsys.readouterr().out
    assert "Macro Regime: TRANSITIONING" in out_table
    assert "BLOCKED: REGIME[TRANSITIONING]" in out_table
    assert "BLOCKED: MODEL_GATE[below_threshold]" in out_table
    assert "EXIT_ONLY (close-long only)" in out_table

    fake_bridge = mock.MagicMock()
    fake_bridge.entry_gate.halted = False
    fake_bridge.get_net_liquidation.return_value = 97168.68
    fake_bridge.open_position_count.return_value = 0
    fake_bridge.mutation_counters.to_dict.return_value = {}
    fake_bridge.execute_all.return_value = {"placed": 0, "skipped": 3}
    fake_bridge.reconcile_startup_state.return_value = {
        "snapshot": {
            "clean": True,
            "open_positions": [],
            "n_working_orders": 0,
            "unprotected_longs": [],
            "orphan_exits": [],
            "duplicate_refs": [],
        },
        "protect": {"unprotected": [], "failed": []},
    }

    rc = app_main._place_paper_orders(sigs, broker="alpaca", dry_run=True, bridge=fake_bridge)
    assert rc == 0
    out_tel = capsys.readouterr().out
    assert "Raw AI BUY signals         : 2 (Post-gate actionable: 0)" in out_tel
    assert "Blocked by Risk Gates      : 2 (MODEL_GATE[below_threshold]=1, REGIME[TRANSITIONING]=1)" in out_tel


# ==============================================================================
# Swing Fix B2 & C13: Today-Only Intraday Yahoo OHLC Sanitizer
# ==============================================================================
def test_b2_intraday_ohlc_sanitize_today_only_and_strict_historical_drop(monkeypatch, caplog):
    today_et = datetime.now(ZoneInfo("America/New_York")).date()
    hist_bad_date = today_et - timedelta(days=5)
    hist_good_date = today_et - timedelta(days=1)

    raw_df = pd.DataFrame(
        {
            # Historical inconsistent bar (Open > High) -> MUST BE DROPPED
            "Open": [730.00, 724.33, 724.33],
            "High": [720.00, 727.98, 716.28],
            "Low": [710.00, 713.53, 712.14],
            "Close": [715.00, 722.29, 716.03],
            "Volume": [50_000_000, 88_000_000, 7_600_000],
        },
        index=pd.to_datetime([hist_bad_date, hist_good_date, today_et]),
    )

    class FakeTicker:
        def __init__(self, sym):
            self.sym = sym

        def history(self, period="5y", interval="1d", auto_adjust=True):
            return raw_df.copy()

    monkeypatch.setattr(data_manager, "_PROVIDER", None)
    monkeypatch.setattr(data_manager.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(config, "MIN_HISTORY_DAYS", 2)
    monkeypatch.setattr(config, "ENABLE_INTRADAY_YFINANCE_OHLC_SANITIZE", True)
    monkeypatch.setattr(config, "INTRADAY_YFINANCE_OHLC_MAX_SKEW_PCT", 0.05)

    cleaned = data_manager.fetch_ohlcv("SPY", force_refresh=True)
    # Historical bad row dropped, yesterday + sanitized today retained!
    assert len(cleaned) == 2
    assert cleaned.index[-1].date() == today_et
    assert float(cleaned.iloc[-1]["Close"]) == pytest.approx(716.03)
    assert float(cleaned.iloc[-1]["Open"]) == pytest.approx(716.28)
    assert cleaned.attrs.get("intraday_ohlc_sanitized") == 1

    # Verify C13 startup flag log
    with caplog.at_level(logging.INFO, logger="strategy_flags"):
        caplog.clear()
        config.log_strategy_feature_flags()
    assert any("C13. INTRADAY_YFINANCE_OHLC_SANITIZE: enabled=True" in r.message for r in caplog.records)
