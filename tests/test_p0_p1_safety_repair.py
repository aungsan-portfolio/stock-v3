"""Comprehensive offline unit tests verifying all P0 and P1 execution safety fixes."""
from unittest import mock
import pytest
import threading
import time
from types import SimpleNamespace

from alpaca_bridge import AlpacaBridge, StreamState
import reconciliation as rec
from strategies.entry_lifecycle import EntryOrderLifecycle, EntryLifecycleState, PendingEntry
from strategies.base import TradeSignal, StrategyName


@pytest.fixture
def bridge():
    b = AlpacaBridge(mode="daytrade")
    b._connected = True
    b._client = mock.MagicMock()
    return b


def _sample_signal(symbol="NVDA", side="BUY"):
    return TradeSignal(
        symbol=symbol,
        strategy=StrategyName.MOMENTUM_SCALP,
        side=side,
        confidence=0.85,
        entry_price=100.0,
        stop_price=95.0,
        target_price=110.0,
        atr=1.0,
        risk_per_share=5.0,
        reason="test_signal",
    )


# ==============================================================================
# P0-1: Normal Fill Lifecycle Finalization vs Partial Cancel Halt
# ==============================================================================
def test_normal_fill_does_not_halt_and_finalizes_pending(bridge):
    """A complete fill must finalize pending entry and NOT halt the entry gate."""
    trail_mgr = mock.MagicMock()
    life = EntryOrderLifecycle(trailing_manager=trail_mgr)
    sig = _sample_signal("NVDA", "BUY")
    entry = life.register_submission(
        parent_order_id="p-100",
        signal=sig,
        requested_qty=10.0,
        stop_order_id="stop-100",
        target_order_id="tp-100",
        decision_bar_timestamp="2026-11-06T09:30:00",
        expires_at=time.time() + 60.0,
    )

    # Calling on_parent_terminal with "filled" must return early without halting
    life.on_parent_terminal("p-100", "filled", bridge=bridge)
    assert not bridge.entry_gate.halted

    # Mock evaluate_protection_state to return PROTECTED_COMPLETE
    from strategies.entry_lifecycle import ProtectionEvaluation, ProtectionState
    prot_res = ProtectionEvaluation(
        state=ProtectionState.PROTECTED_COMPLETE,
        resolved_stop_id="stop-100",
        resolved_target_id="tp-100",
        reason="Protected",
    )
    with mock.patch.object(life, "evaluate_protection_state", return_value=prot_res):
        ok = life.on_parent_fill(
            bridge=bridge,
            parent_order_id="p-100",
            cumulative_filled_qty=10.0,
            average_fill_price=100.0,
        )
        assert ok is True

    # Complete fill must finalize the entry out of _pending
    assert life.get_pending_entry("p-100") is None
    assert not bridge.entry_gate.halted


def test_aborted_parent_with_partial_fill_halts_entries(bridge):
    """A canceled/expired parent holding partial fill shares must trip emergency halt."""
    life = EntryOrderLifecycle(trailing_manager=mock.MagicMock())
    sig = _sample_signal("NVDA", "BUY")
    entry = life.register_submission(
        parent_order_id="p-200",
        signal=sig,
        requested_qty=10.0,
        stop_order_id="stop-200",
        target_order_id="tp-200",
        decision_bar_timestamp="2026-11-06T09:30:00",
        expires_at=time.time() + 60.0,
    )
    entry.cumulative_filled_qty = 4.0

    life.on_parent_terminal("p-200", "canceled", bridge=bridge)
    assert bridge.entry_gate.halted
    assert "PARENT_TERMINAL_WITH_FILL_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons


# ==============================================================================
# P0-2: working_orders_plain Fail-Closed on Broker Exception
# ==============================================================================
def test_working_orders_plain_raises_on_broker_error(bridge):
    """Network failure or API exception must raise RuntimeError and mark unhealthy."""
    bridge._get_active_orders = mock.MagicMock(side_effect=Exception("Alpaca 500 internal server error"))
    with pytest.raises(RuntimeError, match="Alpaca API outage while fetching working orders"):
        bridge.working_orders_plain()
    assert not bridge._conn_health.is_healthy


# ==============================================================================
# P1-1: Short Positions Bidirectional Stop Verification
# ==============================================================================
def test_reconciliation_detects_unprotected_short_positions():
    """Short positions without a resting GTC BUY stop must fail clean=False."""
    positions = [{"symbol": "NVDA", "qty": -20.0}]
    snap = rec.build_snapshot(positions, [])
    assert snap["clean"] is False
    assert snap["unprotected_shorts"] == ["NVDA"]
    assert snap["protected_shorts"] == []


def test_reconciliation_verifies_protected_short_positions():
    """Short positions covered by a resting GTC BUY stop must pass clean=True."""
    positions = [{"symbol": "NVDA", "qty": -20.0}]
    working = [{
        "symbol": "NVDA",
        "action": "BUY",
        "order_type": "STOP",
        "qty": 20.0,
        "tif": "GTC",
        "order_ref": "short-stop-1",
    }]
    snap = rec.build_snapshot(positions, working)
    assert snap["clean"] is True
    assert snap["protected_shorts"] == ["NVDA"]
    assert snap["unprotected_shorts"] == []


def test_orphan_buy_stop_without_short_position_detected():
    """A resting BUY stop when held short qty is 0 must be flagged as an orphan exit."""
    positions = []
    working = [{
        "symbol": "NVDA",
        "action": "BUY",
        "order_type": "STOP",
        "qty": 10.0,
        "tif": "GTC",
        "order_ref": "orphan-buy-stop",
    }]
    snap = rec.build_snapshot(positions, working)
    assert snap["clean"] is False
    assert len(snap["orphan_exits"]) == 1
    assert snap["orphan_exits"][0]["order_ref"] == "orphan-buy-stop"


# ==============================================================================
# P1-2: TTL Reaper Unfilled Bracket Leg Handling
# ==============================================================================
def test_ttl_reaper_finalizes_unfilled_parent_with_absent_child_legs():
    """Unfilled expired parent where child legs were never instantiated releases cleanly."""
    from strategies.order_manager import reap_expired_entry_orders
    from strategies.order_idempotency import idempotency_manager

    life = EntryOrderLifecycle(trailing_manager=mock.MagicMock())
    sig = _sample_signal("NVDA", "BUY")
    idempotency_manager.reserve("NVDA", side="BUY")

    entry = life.register_submission(
        parent_order_id="p-300",
        signal=sig,
        requested_qty=5.0,
        stop_order_id="stop-300",
        target_order_id="tp-300",
        decision_bar_timestamp="2026-11-06T09:30:00",
        expires_at=time.time() - 10.0,  # Expired in past
    )
    # Child legs never instantiated by broker
    entry.stop_order_id = None
    entry.target_order_id = None

    class MockParentTruth:
        id = "p-300"
        symbol = "NVDA"
        side = "BUY"
        status = "canceled"
        qty = 5.0
        filled_qty = 0.0
        is_terminal = True

    mock_bridge = SimpleNamespace(
        get_order_truth=lambda oid: MockParentTruth(),
        get_position_truth=lambda sym: SimpleNamespace(symbol=sym, qty=0.0),
        get_order_snapshot=lambda cid: None,
        working_orders_plain=lambda: [],
        cancel_order=lambda oid: None,
    )

    results = reap_expired_entry_orders(bridge=mock_bridge, lifecycle=life)
    assert len(results) == 1
    assert results[0]["status"] == "CANCELED_UNFILLED_VERIFIED"
    assert life.get_pending_entry("p-300") is None
    # Idempotency reservation should be cleanly released
    assert not idempotency_manager.has_reservation("NVDA", side="BUY")
