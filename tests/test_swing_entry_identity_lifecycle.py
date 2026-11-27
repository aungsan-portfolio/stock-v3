"""
tests/test_swing_entry_identity_lifecycle.py — Offline Regression Tests for P1.1 Swing Entry Identity & Routing.

Covers all 10 required offline regression tests plus comprehensive P1.1 Forensic Review fixes:
1. Fill-before-registration.
2. Cumulative fills 17, 20, 21, 22.
3. Duplicate and out-of-order callbacks.
4. Unknown entry and mismatched account identity.
5. Restart/reaper late-fill recovery.
6. Broker ACK timeout / unknown submission outcome.
7. Concurrent Swing and Daytrade order identities.
8. Swing bracket and atomic rotation paths.
9. Existing Daytrade entry/exit regression tests.
10. Existing safety latches remain unchanged.
B1. Persistence failure fail-closed & Corrupt state backup / fail-closed.
B2a. Duplicate client order ID with conflicting parameters rejected.
B2b. Two distinct client IDs cannot bind the same parent ID.
B2c. Wrong parent + matching client ID rejected; INTENT_NOT_FOUND fails closed.
B3. Memory-only clear(); no destructive file unlinking.
B4. Cumulative fills verified against requested qty; terminal mismatch halts for reconciliation.
B5. Broker outcome unknown triggers UNKNOWN_SUBMISSION_RECONCILIATION_REQUIRED.
Extra: Dry-run ordering preserves zero intent; place_bracket_order without CID generates canonical intent.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import pytest

from alpaca_bridge import AlpacaBridge, StreamState
import order_exec
from predictor import Signal
from strategies.base import TradeSignal, StrategyName
from strategies.entry_intent import (
    EntryIntent,
    EntryIntentStore,
    IntentPersistenceError,
    CorruptIntentStoreError,
    IdentityCollisionError,
    get_entry_intent_store,
    reset_entry_intent_stores,
)


@pytest.fixture(autouse=True)
def isolate_test_data_dir(tmp_path, monkeypatch):
    """B3: Strictly isolate DATA_DIR to tmp_path for every test. Never touch real data."""
    import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path, raising=False)
    reset_entry_intent_stores()
    yield
    reset_entry_intent_stores()


def _make_mock_update(
    order_id: str,
    event: str = "new",
    order_status: str = "new",
    filled_qty: float = 0.0,
    price: float = 0.0,
    client_order_id: str = None,
    execution_id: str = None,
    symbol: str = "NVDA",
    side: str = "BUY",
):
    mock_order = mock.MagicMock()
    mock_order.id = order_id
    mock_order.symbol = symbol
    mock_order.status = order_status
    mock_order.filled_qty = str(filled_qty)
    mock_order.filled_avg_price = str(price)
    mock_order.client_order_id = client_order_id
    mock_order.side = side

    u = mock.MagicMock()
    u.event = event
    u.order = mock_order
    u.order_id = order_id
    u.order_status = order_status
    u.position_qty = filled_qty
    u.price = price
    u.execution_id = execution_id
    u.timestamp = datetime.now(timezone.utc)
    return u


# ==============================================================================
# TEST 1: Fill-Before-Registration
# ==============================================================================
def test_1_fill_before_registration():
    """
    Early fill callback arrives via WebSocket before REST submit_order returns.
    Intent is resolved by client_order_id, parent_order_id is bound immediately,
    and fill is processed without UNTRACKED false alarm.
    """
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()

    cid = "swg_early_ack_test_1"
    intent = bridge.establish_entry_intent(
        client_order_id=cid,
        symbol="NVDA",
        side="BUY",
        qty=22.0,
        limit_price=192.75,
        stop_price=185.80,
        target_price=206.65,
        strategy_name="ML_SWING",
    )
    assert intent.parent_order_id is None
    assert intent.status == "PRE_SUBMIT"

    early_update = _make_mock_update(
        order_id="broker-parent-uuid-001",
        event="partial_fill",
        order_status="partially_filled",
        filled_qty=5.0,
        price=192.70,
        client_order_id=cid,
        execution_id="exec-early-01",
        symbol="NVDA",
    )

    bridge._dispatch_trade_update(early_update)

    assert not bridge.entry_gate.halted
    assert "UNTRACKED_ENTRY_FILL_RECONCILIATION_REQUIRED" not in bridge.entry_gate.reasons
    assert not getattr(bridge, "_daytrade_suspended", False)

    bound_intent = bridge.get_entry_intent(parent_order_id="broker-parent-uuid-001")
    assert bound_intent is not None
    assert bound_intent.client_order_id == cid
    assert bound_intent.parent_order_id == "broker-parent-uuid-001"
    assert bound_intent.cumulative_filled_qty == 5.0
    assert bound_intent.average_fill_price == 192.70
    assert bound_intent.status == "PARTIALLY_FILLED"
    assert "exec-early-01" in bound_intent.seen_execution_ids

    # Idempotent re-bind after REST ACK returns
    bridge.bind_entry_intent_parent(
        client_order_id=cid,
        parent_order_id="broker-parent-uuid-001",
        stop_leg_id="stop-uuid-001",
        tp_leg_id="tp-uuid-001",
    )
    final_intent = bridge.get_entry_intent(parent_order_id="broker-parent-uuid-001")
    assert final_intent.stop_order_id == "stop-uuid-001"
    assert final_intent.tp_order_id == "tp-uuid-001"


# ==============================================================================
# TEST 2: Cumulative Fills 17 -> 20 -> 21 -> 22 (Incident Replay)
# ==============================================================================
def test_2_cumulative_fills_17_20_21_22():
    """
    Swing NVDA cumulative fills 17 -> 20 -> 21 -> 22 must be routed into Swing
    lifecycle, deduplicate execution IDs, track progression, and NOT halt gate.
    """
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()

    cid = "swg_3073585ebcadeaf4"
    pid = "f91341a8-f4bc-4dbc-a596-7a874aa317d1"
    stop_id = "29979601-b104-41f5-b4d5-161e46ae3199"
    tp_id = "1bae4072-08a2-4ae3-b940-79e8d8dffadb"

    bridge.establish_entry_intent(
        client_order_id=cid,
        symbol="NVDA",
        side="BUY",
        qty=22.0,
        limit_price=192.75,
        stop_price=185.80,
        target_price=206.65,
        strategy_name="ML_SWING",
    )
    bridge.bind_entry_intent_parent(
        client_order_id=cid,
        parent_order_id=pid,
        stop_leg_id=stop_id,
        tp_leg_id=tp_id,
    )
    bridge.register_bracket_order_roles(
        parent_id=pid,
        stop_leg_id=stop_id,
        tp_leg_id=tp_id,
        client_order_id=cid,
    )

    # Fill update 1: 17.0 shares
    u1 = _make_mock_update(
        order_id=pid, event="partial_fill", order_status="partially_filled",
        filled_qty=17.0, price=192.70, client_order_id=cid,
        execution_id="575484cf-8d3d-4015-a7c1-3601a1279735",
    )
    bridge._dispatch_trade_update(u1)
    assert not bridge.entry_gate.halted
    assert not getattr(bridge, "_daytrade_suspended", False)
    assert bridge.get_entry_intent(parent_order_id=pid).cumulative_filled_qty == 17.0
    assert bridge.get_entry_intent(parent_order_id=pid).status == "PARTIALLY_FILLED"

    # Fill update 2: 20.0 shares
    u2 = _make_mock_update(
        order_id=pid, event="partial_fill", order_status="partially_filled",
        filled_qty=20.0, price=192.70, client_order_id=cid,
        execution_id="6af06ef4-2661-4a4c-8d66-2f6de75da023",
    )
    bridge._dispatch_trade_update(u2)
    assert not bridge.entry_gate.halted
    assert bridge.get_entry_intent(parent_order_id=pid).cumulative_filled_qty == 20.0

    # Fill update 3: 21.0 shares
    u3 = _make_mock_update(
        order_id=pid, event="partial_fill", order_status="partially_filled",
        filled_qty=21.0, price=192.70, client_order_id=cid,
        execution_id="537e2a93-5ba0-425b-a8cf-3cbe9d9a0d24",
    )
    bridge._dispatch_trade_update(u3)
    assert not bridge.entry_gate.halted
    assert bridge.get_entry_intent(parent_order_id=pid).cumulative_filled_qty == 21.0

    # Fill update 4: 22.0 shares (completed)
    u4 = _make_mock_update(
        order_id=pid, event="fill", order_status="filled",
        filled_qty=22.0, price=192.70, client_order_id=cid,
        execution_id="d1d96096-78d1-4a87-8dfd-dfb1a206b12d",
    )
    bridge._dispatch_trade_update(u4)
    assert not bridge.entry_gate.halted
    intent4 = bridge.get_entry_intent(parent_order_id=pid)
    assert intent4.cumulative_filled_qty == 22.0
    assert intent4.status == "FILLED"
    assert len(intent4.seen_execution_ids) == 4


# ==============================================================================
# TEST 3: Duplicate and Out-of-Order Callbacks
# ==============================================================================
def test_3_duplicate_and_out_of_order_callbacks():
    """
    Duplicate execution IDs are discarded.
    Stale cumulative fill quantities (< current cumulative) are ignored.
    """
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()

    cid = "swg_dup_test_01"
    pid = "p-dup-01"
    bridge.establish_entry_intent(client_order_id=cid, symbol="NVDA", side="BUY", qty=22.0, limit_price=192.0)
    bridge.bind_entry_intent_parent(client_order_id=cid, parent_order_id=pid)

    # Initial fill: 10 shares
    u1 = _make_mock_update(order_id=pid, event="partial_fill", filled_qty=10.0, price=192.0, client_order_id=cid, execution_id="exec-10")
    bridge._dispatch_trade_update(u1)
    assert bridge.get_entry_intent(parent_order_id=pid).cumulative_filled_qty == 10.0

    # Duplicate callback with exact same execution_id
    u1_dup = _make_mock_update(order_id=pid, event="partial_fill", filled_qty=10.0, price=192.0, client_order_id=cid, execution_id="exec-10")
    bridge._dispatch_trade_update(u1_dup)
    assert not bridge.entry_gate.halted
    assert bridge.get_entry_intent(parent_order_id=pid).cumulative_filled_qty == 10.0

    # Advance to 15 shares
    u2 = _make_mock_update(order_id=pid, event="partial_fill", filled_qty=15.0, price=192.0, client_order_id=cid, execution_id="exec-15")
    bridge._dispatch_trade_update(u2)
    assert bridge.get_entry_intent(parent_order_id=pid).cumulative_filled_qty == 15.0

    # Out-of-order stale callback arrives reporting 12 shares
    u_stale = _make_mock_update(order_id=pid, event="partial_fill", filled_qty=12.0, price=192.0, client_order_id=cid, execution_id="exec-stale")
    bridge._dispatch_trade_update(u_stale)
    assert not bridge.entry_gate.halted
    assert bridge.get_entry_intent(parent_order_id=pid).cumulative_filled_qty == 15.0


# ==============================================================================
# TEST 4: Unknown Entry and Mismatched Account Identity
# ==============================================================================
def test_4_unknown_entry_and_mismatched_account():
    """
    Truly untracked fills must fail closed and halt entry gate.
    Orders from a different account must NOT be adopted or routed.
    """
    bridge = AlpacaBridge(mode="daytrade")
    bridge.account_id = "PA3UODIC5JTA"
    bridge._connected = True
    bridge._client = mock.MagicMock()

    # Case A: Truly unknown parent order with ENTRY role
    bridge.register_bracket_order_roles(parent_id="mystery-parent-999")
    u_unknown = _make_mock_update(
        order_id="mystery-parent-999", event="fill", order_status="filled",
        filled_qty=10.0, price=100.0, client_order_id=None,
    )
    bridge._dispatch_trade_update(u_unknown)
    assert bridge.entry_gate.halted
    assert "UNTRACKED_ENTRY_FILL_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons
    assert bridge._daytrade_suspended

    # Case B: Cross-account intent mismatch
    bridge.entry_gate.clear_recovery_halts()
    bridge._daytrade_suspended = False

    dt_store = get_entry_intent_store("PA3UODIC5JTA")
    dt_store.establish_intent(
        client_order_id="dt_order_cross_acct",
        trading_mode="daytrade",
        symbol="MSFT",
        side="BUY",
        qty=10.0,
    )
    dt_store.bind_parent_order_id(client_order_id="dt_order_cross_acct", parent_order_id="parent-cross-99")

    # Swing bridge receives trade update with parent-cross-99
    swing_bridge = AlpacaBridge(mode="swing")
    swing_bridge.account_id = "PA3R71I7JFDZ"
    swing_bridge._connected = True
    swing_bridge._client = mock.MagicMock()
    swing_bridge.register_bracket_order_roles(parent_id="parent-cross-99")

    u_cross = _make_mock_update(
        order_id="parent-cross-99", event="fill", order_status="filled",
        filled_qty=10.0, price=200.0, client_order_id="dt_order_cross_acct",
    )
    swing_bridge._dispatch_trade_update(u_cross)

    assert swing_bridge.entry_gate.halted
    assert "UNTRACKED_ENTRY_FILL_RECONCILIATION_REQUIRED" in swing_bridge.entry_gate.reasons


# ==============================================================================
# TEST 5: Restart / Reaper Late-Fill Recovery
# ==============================================================================
def test_5_restart_late_fill_recovery():
    """
    Durable intent persistence survives process restarts.
    A late fill arriving after restart resolves against loaded intent.
    """
    bridge1 = AlpacaBridge(mode="swing")
    bridge1.account_id = "PA3R71I7JFDZ"
    cid = "swg_restart_order_01"
    pid = "p-restart-uuid-111"
    bridge1.establish_entry_intent(client_order_id=cid, symbol="NVDA", side="BUY", qty=22.0, limit_price=192.0)
    bridge1.bind_entry_intent_parent(client_order_id=cid, parent_order_id=pid)
    bridge1.register_bracket_order_roles(parent_id=pid, client_order_id=cid)

    # Simulate restart: destroy bridge1, clear in-memory singletons (files preserved)
    del bridge1
    reset_entry_intent_stores()

    # Session 2: New bridge starts up
    bridge2 = AlpacaBridge(mode="swing")
    bridge2.account_id = "PA3R71I7JFDZ"
    bridge2._connected = True
    bridge2._client = mock.MagicMock()

    restored = bridge2.get_entry_intent(parent_order_id=pid)
    assert restored is not None
    assert restored.client_order_id == cid
    assert restored.parent_order_id == pid

    u_late = _make_mock_update(
        order_id=pid, event="fill", order_status="filled",
        filled_qty=22.0, price=192.50, client_order_id=cid,
        execution_id="exec-late-01",
    )
    bridge2._dispatch_trade_update(u_late)

    assert not bridge2.entry_gate.halted
    intent = bridge2.get_entry_intent(parent_order_id=pid)
    assert intent.status == "FILLED"
    assert intent.cumulative_filled_qty == 22.0


# ==============================================================================
# TEST 6: Broker ACK Timeout / Unknown Submission Outcome
# ==============================================================================
def test_6_broker_ack_timeout_fails_closed():
    """
    Broker submission timeout/exception records UNKNOWN_SUBMISSION on pre-submit
    intent, halts entry gate for broker truth reconciliation, and fails closed
    without auto-retrying.
    """
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge._require_new_entries_allowed = mock.MagicMock()
    bridge._require_trade_stream = mock.MagicMock()

    bridge._client.submit_order.side_effect = TimeoutError("Broker connection timed out")

    cid = "swg_timeout_test_01"
    res = bridge._place_open_bracket(
        symbol="NVDA",
        action="BUY",
        qty=10,
        price=190.0,
        custom_client_order_id=cid,
    )

    assert res.outcome == order_exec.REJECTED
    assert res.filled == 0.0

    intent = bridge.get_entry_intent(client_order_id=cid)
    assert intent is not None
    assert intent.status == "UNKNOWN_SUBMISSION"
    assert bridge._client.submit_order.call_count == 1

    assert bridge.entry_gate.halted
    assert "UNKNOWN_SUBMISSION_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons


# ==============================================================================
# TEST 7: Concurrent Swing and Daytrade Order Identities
# ==============================================================================
def test_7_concurrent_swing_and_daytrade_order_identities():
    """
    Option A: Swing and Daytrade concurrently operate on separate sub-accounts.
    Each maintains its own entry intents without collision or cross-talk.
    """
    swg_store = get_entry_intent_store("PA3R71I7JFDZ")
    dt_store = get_entry_intent_store("PA3UODIC5JTA")

    swg_store.establish_intent(
        client_order_id="swg_bac_001", trading_mode="swing", symbol="BAC", side="BUY", qty=50.0, limit_price=45.0,
    )
    dt_store.establish_intent(
        client_order_id="dt_bac_001", trading_mode="daytrade", symbol="BAC", side="BUY", qty=100.0, limit_price=45.10,
    )

    swg_store.bind_parent_order_id(client_order_id="swg_bac_001", parent_order_id="p-swg-bac")
    dt_store.bind_parent_order_id(client_order_id="dt_bac_001", parent_order_id="p-dt-bac")

    assert swg_store.get_intent(parent_order_id="p-dt-bac") is None
    assert dt_store.get_intent(parent_order_id="p-swg-bac") is None

    assert swg_store.get_intent(parent_order_id="p-swg-bac").trading_mode == "swing"
    assert dt_store.get_intent(parent_order_id="p-dt-bac").trading_mode == "daytrade"


# ==============================================================================
# TEST 8: Swing Bracket and Atomic Rotation Paths (End-to-End Orchestration)
# ==============================================================================
def test_8_swing_bracket_and_atomic_rotation_paths():
    """
    Swing bracket order placement and real AtomicRotationEngine.rotate() ->
    execute_signal_with_client_id() -> execute_signal() -> _place_open_bracket()
    orchestration establish durable pre-submission intent with passed client_order_id,
    bind broker parent and child leg IDs, and route subsequent fill updates.
    """
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge._require_new_entries_allowed = mock.MagicMock()
    bridge._require_trade_stream = mock.MagicMock()

    mock_order = mock.MagicMock(id="rot-parent-123", created_at=datetime.now(timezone.utc))
    bridge._client.submit_order.return_value = mock_order
    mock_nested = mock.MagicMock(legs=[
        mock.MagicMock(id="rot-stop-123", order_type="stop", stop_price="185.0"),
        mock.MagicMock(id="rot-tp-123", order_type="limit", limit_price="205.0"),
    ])
    bridge._client.get_order_by_id.side_effect = [
        mock_nested,
        mock.MagicMock(status="filled", filled_qty=10, filled_avg_price=192.5),
    ]

    custom_cid = "swg_rot_atomic_001"
    res = bridge._place_open_bracket(
        symbol="NVDA",
        action="BUY",
        qty=10,
        price=192.5,
        confidence=0.85,
        strategy_name="ML_SWING",
        custom_stop_price=185.0,
        custom_target_price=205.0,
        custom_client_order_id=custom_cid,
    )

    intent = bridge.get_entry_intent(client_order_id=custom_cid)
    assert intent is not None
    assert intent.parent_order_id == "rot-parent-123"
    assert intent.stop_order_id == "rot-stop-123"
    assert intent.tp_order_id == "rot-tp-123"
    assert intent.client_order_id == custom_cid

    # Part B: Full unmocked AtomicRotationEngine.rotate() -> check_feasibility() ->
    # close_position_verified() -> execute_signal_with_client_id() -> execute_signal() ->
    # calculate_swing_position_size() -> validate_swing_order_safety() -> _place_open_bracket() ->
    # gather_evidence_bundle() -> verify_rotation_completion()
    from position_rotator import IncomingSignal, OpenPosition, RotationDecision
    from strategies.atomic_rotation import (
        AtomicRotationEngine,
        RotationState,
    )

    rot_parent_id = "rot-parent-e2e-456"
    rot_stop_id = "rot-stop-e2e-456"
    rot_tp_id = "rot-tp-e2e-456"
    captured_cids = []
    captured_qtys = []

    def _mock_submit_order(req):
        req_cid = str(getattr(req, "client_order_id", "") or "")
        req_qty = str(int(float(getattr(req, "qty", 24) or 24)))
        captured_cids.append(req_cid)
        captured_qtys.append(req_qty)
        return mock.MagicMock(id=rot_parent_id, client_order_id=req_cid, created_at=datetime.now(timezone.utc))

    bridge._client.submit_order.side_effect = _mock_submit_order

    def _mock_get_order_by_id(oid, *args, **kwargs):
        q_str = captured_qtys[-1] if captured_qtys else "24"
        # Nested leg extraction call has a GetOrderByIdRequest arg
        if args or kwargs:
            return SimpleNamespace(legs=[
                SimpleNamespace(id=rot_stop_id, order_type="stop", stop_price="396.0", limit_price=None),
                SimpleNamespace(id=rot_tp_id, order_type="limit", stop_price=None, limit_price="423.0"),
            ])
        return mock.MagicMock(id=rot_parent_id, status="filled", filled_qty=q_str, filled_avg_price="405.41")

    bridge._client.get_order_by_id.side_effect = _mock_get_order_by_id
    bridge._client.get_account.return_value = SimpleNamespace(
        account_number="PA3R71I7JFDZ",
        equity="100000.00",
        buying_power="100000.00",
        last_equity="100000.00",
        cash="100000.00",
        portfolio_value="100000.00",
    )
    bridge._start_of_day_equity = 100000.0
    bridge._client.get_all_positions.return_value = []

    def _mock_get_orders(*args, **kwargs):
        if not captured_cids:
            return []
        cid_latest = captured_cids[-1]
        q_str = captured_qtys[-1] if captured_qtys else "24"
        return [
            SimpleNamespace(
                id=rot_stop_id,
                client_order_id=f"{cid_latest}_stop",
                symbol="MSFT",
                side="SELL",
                order_type="stop",
                type="stop",
                qty=q_str,
                filled_qty="0",
                status="new",
                stop_price="396.0",
                limit_price=None,
                filled_avg_price=None,
                legs=[],
            )
        ]

    bridge._client.get_orders.side_effect = _mock_get_orders

    def _mock_get_order_by_client_id(cid):
        q_str = captured_qtys[-1] if captured_qtys else "24"
        return SimpleNamespace(
            id=rot_parent_id,
            client_order_id=cid,
            symbol="MSFT",
            side="BUY",
            order_type="limit",
            qty=q_str,
            filled_qty=q_str,
            status="filled",
            limit_price="405.41",
            filled_avg_price="405.41",
            stop_price=None,
        )

    bridge._client.get_order_by_client_id.side_effect = _mock_get_order_by_client_id

    def _mock_get_open_position(sym):
        if str(sym).upper() == "MSFT" and captured_cids:
            q_str = captured_qtys[-1] if captured_qtys else "24"
            return SimpleNamespace(
                symbol="MSFT",
                qty=q_str,
                avg_entry_price="405.41",
                current_price="405.41",
                unrealized_pl="0.0",
                market_value=str(float(q_str) * 405.41),
            )
        return None

    bridge._client.get_open_position.side_effect = _mock_get_open_position
    bridge._client.get_corporate_announcements = mock.MagicMock(return_value=[])
    bridge.get_order_quote = mock.MagicMock(
        return_value=SimpleNamespace(ok=True, price=405.0, source="alpaca", reason="ok")
    )

    sig = Signal(
        symbol="MSFT", action="BUY", confidence=0.88,
        rf_score=0.88, lstm_score=0.88, xgb_score=0.88,
        trans_score=0.88, tech_score=0.88, price=405.0,
        reason="atomic_rotation_e2e_test",
    )
    sig.adx = 28.0
    sig.vix = 16.0
    sig.spy_price = 580.0
    sig.spy_sma50 = 560.0
    sig.sma50_slope = 0.002
    sig.quote_age_seconds = 0.5
    sig.atr_14 = 6.0
    sig.adv_shares_20 = 25_000_000

    decision = RotationDecision(
        should_rotate=True,
        exit_position=OpenPosition(
            symbol="AMZN", side="long", qty=10.0, avg_entry_price=200.0,
            current_price=205.0, unrealized_pnl=50.0, current_conf=0.42, unrealized_r=0.5,
        ),
        enter_signal=IncomingSignal(symbol="MSFT", action="BUY", confidence=0.88, price=405.0),
        reason="Conviction upgrade",
    )

    rot_engine = AtomicRotationEngine()
    with mock.patch("strategies.intraday_risk.check_soxx_tech_long_gate", return_value=(True, "OK")), \
         mock.patch("paper_ledger.record_entry"):
        summary = rot_engine.rotate(decision, bridge, [sig])

    assert summary.rotation_completed is True
    assert summary.replacement_entered is True
    assert summary.broker_truth_confirmed is True
    assert summary.protection_truth_confirmed is True
    assert summary.state == RotationState.COMPLETED

    # Verify durable entry intent was created via unmocked execute_signal_with_client_id -> execute_signal -> _place_open_bracket
    rot_intent = bridge.get_entry_intent(parent_order_id=rot_parent_id)
    assert rot_intent is not None
    assert rot_intent.client_order_id.startswith("rot_MSFT_1_")
    assert rot_intent.symbol == "MSFT"
    assert rot_intent.trading_mode == "swing"
    assert rot_intent.parent_order_id == rot_parent_id
    assert rot_intent.stop_order_id == rot_stop_id
    assert rot_intent.tp_order_id == rot_tp_id

    # Verify WebSocket trade update for the rotated parent order routes cleanly without halting
    u_rot_fill = _make_mock_update(
        order_id=rot_parent_id,
        event="fill",
        order_status="filled",
        filled_qty=rot_intent.qty,
        price=405.0,
        client_order_id=rot_intent.client_order_id,
        execution_id="exec-rot-msft-01",
        symbol="MSFT",
    )
    bridge._dispatch_trade_update(u_rot_fill)
    assert not bridge.entry_gate.halted
    assert bridge.get_entry_intent(parent_order_id=rot_parent_id).status == "FILLED"


# ==============================================================================
# TEST 9: Existing Daytrade Entry / Early Fill Replay (End-to-End Lifecycle)
# ==============================================================================
def test_9_daytrade_early_fill_buffered_and_replayed():
    """
    Daytrade early fill arriving before entry_lifecycle registration is buffered
    in intent and replayed end-to-end upon registration via replay_early_entry_fill(),
    transitioning entry_lifecycle to FINALIZED and invoking trailing stop manager.
    """
    from strategies.entry_lifecycle import entry_lifecycle, EntryLifecycleState
    from strategies.order_manager import (
        _pending_order_contexts,
        _pending_order_contexts_lock,
        _place_bracket_order_once,
        register_pending_order,
        replay_early_entry_fill,
    )

    bridge = AlpacaBridge(mode="daytrade")
    bridge.account_id = "PA3UODIC5JTA"
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge.assert_machine_release_gate = mock.MagicMock()
    mock_tm = mock.MagicMock()
    bridge.get_trailing_stop_manager = mock.MagicMock(return_value=mock_tm)
    bridge.get_position = mock.MagicMock(return_value=10.0)

    cid = "dt_early_replay_test"
    pid = "p-dt-early-123"
    stop_id = "s-dt-early-123"
    tp_id = "tp-dt-early-123"

    def _mock_snap(oid):
        if str(oid) == stop_id:
            return {"id": stop_id, "symbol": "AAPL", "status": "held", "qty": 10.0, "stop_price": 148.0}
        if str(oid) == tp_id:
            return {"id": tp_id, "symbol": "AAPL", "status": "new", "qty": 10.0, "limit_price": 154.0}
        return {"id": pid, "symbol": "AAPL", "status": "filled", "qty": 10.0, "filled_qty": 10.0}

    bridge.get_order_snapshot = mock.MagicMock(side_effect=_mock_snap)
    bridge._client.get_order_by_id.return_value = SimpleNamespace(legs=[
        SimpleNamespace(id=stop_id, order_type="stop", stop_price="148.0", limit_price=None),
        SimpleNamespace(id=tp_id, order_type="limit", stop_price=None, limit_price="154.0"),
    ])

    with entry_lifecycle._lock:
        entry_lifecycle._pending.clear()
    with _pending_order_contexts_lock:
        _pending_order_contexts.clear()

    # Simulate early WebSocket fill arriving mid-flight inside submit_order BEFORE
    # place_bracket_order returns and BEFORE register_pending_order / entry_lifecycle.register_submission!
    def _submit_with_midflight_ws_fill(req):
        u_early = _make_mock_update(
            order_id=pid, event="fill", order_status="filled",
            filled_qty=10.0, price=150.0, client_order_id=str(getattr(req, "client_order_id", cid)),
            execution_id="exec-dt-early-10", symbol="AAPL", side="BUY",
        )
        bridge._dispatch_trade_update(u_early)
        return mock.MagicMock(id=pid)

    bridge._client.submit_order.side_effect = _submit_with_midflight_ws_fill

    # 1. Production _place_bracket_order_once -> bridge.place_bracket_order establishes PRE_SUBMIT intent,
    #    fires mid-flight WebSocket fill (which binds parent_order_id and buffers 10.0 fill), and extracts legs
    order_res = _place_bracket_order_once(
        bridge,
        symbol="AAPL",
        side="BUY",
        qty=10,
        entry_price=150.0,
        stop_price=148.0,
        target_price=154.0,
        client_order_id=cid,
    )
    assert order_res["order_id"] == pid
    assert order_res["stop_order_id"] == stop_id
    assert order_res["tp_order_id"] == tp_id

    assert not bridge.entry_gate.halted
    assert not getattr(bridge, "_daytrade_suspended", False)
    intent = bridge.get_entry_intent(parent_order_id=pid)
    assert intent.cumulative_filled_qty == 10.0
    assert intent.status == "FILLED"
    assert intent.stop_order_id == stop_id
    assert intent.tp_order_id == tp_id
    assert entry_lifecycle.get_pending_entry(pid) is None

    # 2. Production post-submission registration: register_pending_order + entry_lifecycle.register_submission
    dt_sig = TradeSignal(
        symbol="AAPL",
        side="BUY",
        strategy=StrategyName.MOMENTUM_SCALP,
        entry_price=150.0,
        stop_price=148.0,
        target_price=154.0,
        confidence=0.80,
        atr=2.0,
        risk_per_share=2.0,
        reason="early_fill_replay_e2e",
    )
    register_pending_order(
        parent_id=pid,
        signal=dt_sig,
        limit_price=150.0,
        qty=10,
        stop_id=stop_id,
        tp_id=tp_id,
        submitted_entry_price=150.0,
        submitted_stop_price=148.0,
        submitted_target_price=154.0,
    )
    pending_entry = entry_lifecycle.register_submission(
        parent_order_id=pid,
        signal=dt_sig,
        requested_qty=10.0,
        stop_order_id=stop_id,
        target_order_id=tp_id,
        submitted_entry_price=150.0,
        submitted_stop_price=148.0,
        submitted_target_price=154.0,
    )
    assert pending_entry.state == EntryLifecycleState.WORKING

    # 3. Replay buffered early fill into Daytrade lifecycle and order_manager
    with mock.patch.object(entry_lifecycle, "_trailing_manager", mock_tm):
        replayed = replay_early_entry_fill(bridge=bridge, parent_order_id=pid, symbol="AAPL")
    assert replayed is True

    # Full 10/10 fill transitions PendingEntry to FINALIZED and removes it from _pending
    assert pending_entry.state == EntryLifecycleState.FINALIZED
    assert pending_entry.cumulative_filled_qty == 10.0
    assert pending_entry.average_fill_price == 150.0
    assert entry_lifecycle.get_pending_entry(pid) is None
    assert mock_tm.apply_confirmed_fill.call_count >= 1
    with _pending_order_contexts_lock:
        assert pid not in _pending_order_contexts


# ==============================================================================
# TEST 10: Existing Safety Latches Remain Unchanged
# ==============================================================================
def test_10_safety_latches_remain_unchanged():
    """
    TRACKED_ENTRY_REPLACED, UNTRACKED_ENTRY_FILL, and PARTIAL_EXIT halts
    are not relaxed or bypassed.
    """
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()

    cid = "swg_replace_test"
    pid = "p-rep-100"
    bridge.establish_entry_intent(client_order_id=cid, symbol="NVDA", side="BUY", qty=10.0)
    bridge.bind_entry_intent_parent(client_order_id=cid, parent_order_id=pid)

    u_rep = _make_mock_update(order_id=pid, event="replaced", order_status="replaced", client_order_id=cid)
    bridge._dispatch_trade_update(u_rep)
    assert bridge.entry_gate.halted
    assert "TRACKED_ENTRY_REPLACED" in bridge.entry_gate.reasons

    bridge2 = AlpacaBridge(mode="daytrade")
    bridge2.account_id = "PA3UODIC5JTA"
    bridge2.register_bracket_order_roles(parent_id="unknown-entry-777")
    u_untracked = _make_mock_update(order_id="unknown-entry-777", event="fill", order_status="filled", filled_qty=10.0, price=50.0)
    bridge2._dispatch_trade_update(u_untracked)
    assert bridge2.entry_gate.halted
    assert "UNTRACKED_ENTRY_FILL_RECONCILIATION_REQUIRED" in bridge2.entry_gate.reasons


# ==============================================================================
# FORENSIC FINDING B1: Persistence Failure & Corrupt State Fail-Closed
# ==============================================================================
def test_b1_persistence_failure_blocks_broker_submission():
    """
    If durable intent cannot be persisted to disk (I/O failure),
    the bridge MUST fail-closed: halt entry gate, abort immediately,
    and NEVER submit order to broker.
    """
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge._require_new_entries_allowed = mock.MagicMock()
    bridge._require_trade_stream = mock.MagicMock()

    cid = "swg_b1_disk_fail"

    with mock.patch("strategies.entry_intent.EntryIntentStore._save_state", side_effect=IntentPersistenceError("Disk write failed")):
        res = bridge._place_open_bracket(
            symbol="NVDA", action="BUY", qty=10, price=190.0, custom_client_order_id=cid,
        )

        bridge._client.submit_order.assert_not_called()
        assert res.outcome == order_exec.REJECTED
        assert bridge.entry_gate.halted
        assert "INTENT_PERSISTENCE_FAILED" in bridge.entry_gate.reasons


def test_b1_corrupt_persistent_json_fails_closed_and_preserves_backup(tmp_path):
    """
    B1 Residual: If persistent JSON is malformed or invalid schema on startup:
    1. Raise CorruptIntentStoreError.
    2. Fail closed; refuse to overwrite file.
    3. Back up corrupt file to .corrupt.<ts>.json for forensic recovery.
    """
    corrupt_file = tmp_path / "entry_intents_CORRUPT_ACCT.json"
    corrupt_file.write_text("{malformed: true, not_a_list}", encoding="utf-8")

    with pytest.raises(CorruptIntentStoreError, match="is corrupt"):
        EntryIntentStore("CORRUPT_ACCT", storage_path=corrupt_file)

    # Verify backup file was created
    bak_files = list(tmp_path.glob("entry_intents_CORRUPT_ACCT.corrupt.*.json"))
    assert len(bak_files) >= 1
    assert bak_files[0].read_text(encoding="utf-8") == "{malformed: true, not_a_list}"


# ==============================================================================
# FORENSIC FINDING B2a: Duplicate Client ID Reused for Different Intent
# ==============================================================================
def test_b2a_duplicate_cid_with_conflicting_parameters_rejected():
    """
    B2a: Existing client_order_id with different trading_mode, symbol, side,
    or quantity MUST raise IdentityCollisionError (never silently returned).
    Identical parameters allow idempotent reuse.
    """
    store = get_entry_intent_store("PA3R71I7JFDZ")
    cid = "swg_b2a_collision_test"

    # Initial intent: 10 shares NVDA BUY
    store.establish_intent(client_order_id=cid, trading_mode="swing", symbol="NVDA", side="BUY", qty=10.0, limit_price=190.0)

    # Identical reuse -> idempotent return
    same = store.establish_intent(client_order_id=cid, trading_mode="swing", symbol="NVDA", side="BUY", qty=10.0, limit_price=190.0)
    assert same.client_order_id == cid

    # Conflicting symbol -> REJECT
    with pytest.raises(IdentityCollisionError, match="symbol"):
        store.establish_intent(client_order_id=cid, trading_mode="swing", symbol="AAPL", side="BUY", qty=10.0, limit_price=190.0)

    # Conflicting qty -> REJECT
    with pytest.raises(IdentityCollisionError, match="qty"):
        store.establish_intent(client_order_id=cid, trading_mode="swing", symbol="NVDA", side="BUY", qty=20.0, limit_price=190.0)

    # Conflicting mode -> REJECT
    with pytest.raises(IdentityCollisionError, match="trading_mode"):
        store.establish_intent(client_order_id=cid, trading_mode="daytrade", symbol="NVDA", side="BUY", qty=10.0, limit_price=190.0)


# ==============================================================================
# FORENSIC FINDING B2b: Two Different Client IDs Cannot Bind Same Parent
# ==============================================================================
def test_b2b_two_cids_cannot_bind_same_parent():
    """
    B2b: Reject any parent ID already belonging to a different intent.
    One-to-one broker identity mapping strictly enforced.
    """
    store = get_entry_intent_store("PA3R71I7JFDZ")
    store.establish_intent(client_order_id="cid_alpha", trading_mode="swing", symbol="NVDA", side="BUY", qty=10.0)
    store.establish_intent(client_order_id="cid_beta", trading_mode="swing", symbol="MSFT", side="BUY", qty=10.0)

    # cid_alpha binds to parent-collide-1
    store.bind_parent_order_id(client_order_id="cid_alpha", parent_order_id="parent-collide-1")

    # cid_beta attempting to bind to the SAME parent-collide-1 MUST raise IdentityCollisionError!
    with pytest.raises(IdentityCollisionError, match="Parent ID collision"):
        store.bind_parent_order_id(client_order_id="cid_beta", parent_order_id="parent-collide-1")

    # Parent index still points strictly to cid_alpha
    assert store.get_intent(parent_order_id="parent-collide-1").client_order_id == "cid_alpha"


# ==============================================================================
# FORENSIC FINDING B2c: Wrong Parent + Matching Client ID Mismatch Handling
# ==============================================================================
def test_b2c_wrong_parent_and_matching_cid_rejected():
    """
    B2c: get_intent(parent_order_id='P-UNKNOWN', client_order_id='DUP')
    when DUP is already bound to P1 must return None (identity mismatch).
    purported swing fill with INTENT_NOT_FOUND fails closed.
    """
    store = get_entry_intent_store("PA3R71I7JFDZ")
    store.establish_intent(client_order_id="cid_dup", trading_mode="swing", symbol="NVDA", side="BUY", qty=10.0)
    store.bind_parent_order_id(client_order_id="cid_dup", parent_order_id="parent-p1")

    # Query with P-UNKNOWN and cid_dup -> MUST RETURN NONE!
    mismatch = store.get_intent(parent_order_id="parent-p-unknown", client_order_id="cid_dup")
    assert mismatch is None

    # In dispatch: an unknown parent reporting purported Swing fill halts gate
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge.register_bracket_order_roles(parent_id="parent-p-unknown")

    u_wrong = _make_mock_update(
        order_id="parent-p-unknown", event="fill", order_status="filled",
        filled_qty=10.0, price=190.0, client_order_id="cid_dup", symbol="NVDA",
    )
    bridge._dispatch_trade_update(u_wrong)

    # Must fail closed under UNTRACKED_ENTRY_FILL_RECONCILIATION_REQUIRED
    assert bridge.entry_gate.halted
    assert "UNTRACKED_ENTRY_FILL_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons


# ==============================================================================
# FORENSIC FINDING B3: Memory-Only Clear (Never Unlinks Production Files)
# ==============================================================================
def test_b3_clear_is_strictly_memory_only(tmp_path):
    """
    B3 Residual: clear() and reset_entry_intent_stores() clear in-memory state
    only and NEVER delete files from disk.
    """
    store_file = tmp_path / "entry_intents_TEST_B3.json"
    store = EntryIntentStore("TEST_B3", storage_path=store_file)
    store.establish_intent(client_order_id="cid_b3", trading_mode="swing", symbol="NVDA", side="BUY", qty=10.0)

    assert store_file.exists()
    assert len(store._intents_by_client_id) == 1

    # Calling clear() clears in-memory maps but leaves file on disk completely intact!
    store.clear()
    assert len(store._intents_by_client_id) == 0
    assert store_file.exists(), "Safety violation: clear() deleted file on disk!"


# ==============================================================================
# FORENSIC FINDING B4: Quantity Verification & Terminal Mismatch Halting
# ==============================================================================
def test_b4_terminal_quantity_mismatch_halts_for_reconciliation():
    """
    B4 Residual: If broker reports terminal status 'filled' but cumulative_filled_qty < qty:
    1. Intent status remains PARTIALLY_FILLED.
    2. Bridge entry gate halts for TERMINAL_FILL_QTY_MISMATCH_RECONCILIATION_REQUIRED.
    3. Forced reconciliation scheduled.
    """
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()

    cid = "swg_b4_term_mismatch"
    pid = "p-b4-mismatch"
    bridge.establish_entry_intent(client_order_id=cid, symbol="NVDA", side="BUY", qty=22.0)
    bridge.bind_entry_intent_parent(client_order_id=cid, parent_order_id=pid)
    bridge.register_bracket_order_roles(parent_id=pid, client_order_id=cid)

    # Broker sends filled status for only 17 shares
    u = _make_mock_update(
        order_id=pid, event="fill", order_status="filled",
        filled_qty=17.0, price=190.0, client_order_id=cid, execution_id="e-term-17",
    )
    bridge._dispatch_trade_update(u)

    # 1. Status remains PARTIALLY_FILLED
    intent = bridge.get_entry_intent(parent_order_id=pid)
    assert intent.status == "PARTIALLY_FILLED"
    assert intent.cumulative_filled_qty == 17.0

    # 2. Gate halted for terminal mismatch reconciliation
    assert bridge.entry_gate.halted
    assert "TERMINAL_FILL_QTY_MISMATCH_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons
    assert bridge._cache_requires_reconciliation is True


# ==============================================================================
# DRY-RUN AND NO-CID DISCIPLINE TESTS
# ==============================================================================
def test_dry_run_does_not_create_intent():
    """
    Dry-run short-circuit occurs strictly BEFORE establishing durable intent.
    Zero intent persisted on dry-run.
    """
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge._require_new_entries_allowed = mock.MagicMock()
    bridge._require_trade_stream = mock.MagicMock()
    bridge.dry_run = True

    cid = "swg_dry_run_cid"
    res = bridge._place_open_bracket(
        symbol="NVDA", action="BUY", qty=10, price=190.0, custom_client_order_id=cid,
    )
    assert res.outcome == order_exec.REJECTED
    assert res.status == "DryRunBlocked"

    # Intent must NOT exist in store
    assert bridge.get_entry_intent(client_order_id=cid) is None


def test_place_bracket_order_without_cid_generates_canonical_cid_and_intent():
    """
    place_bracket_order when called without client_order_id derives a canonical
    CID and guarantees 100% durable intent registration.
    """
    bridge = AlpacaBridge(mode="daytrade")
    bridge.account_id = "PA3UODIC5JTA"
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge.assert_machine_release_gate = mock.MagicMock()

    mock_order = mock.MagicMock(id="p-dt-auto-cid")
    bridge._client.submit_order.return_value = mock_order

    res = bridge.place_bracket_order(
        symbol="AAPL", side="BUY", qty=10, entry_price=150.0, stop_price=145.0, target_price=160.0,
    )
    assert res["status"].lower() == "submitted"

    # An intent was established and bound with a canonical CID starting with dt_aapl_
    intent = bridge.get_entry_intent(parent_order_id="p-dt-auto-cid")
    assert intent is not None
    assert intent.client_order_id.startswith("dt_aapl_")
    assert intent.parent_order_id == "p-dt-auto-cid"


# ==============================================================================
# P1.2 INDEPENDENT REVIEW FIXES: F1, F2, F3 NEGATIVE-CASE REGRESSIONS
# ==============================================================================
def test_f1_duplicate_cid_with_conflicting_stop_target_limit_strategy_rejected():
    """
    F1 Fix Verification:
    Reusing the same client_order_id with identical (trading_mode, symbol, side, qty)
    but conflicting stop_price, target_price, limit_price, or strategy_name MUST
    raise IdentityCollisionError and never silently return the old intent.
    """
    store = get_entry_intent_store("PA3R71I7JFDZ")
    cid = "swg_f1_nvda_22"

    # Initial intent: NVDA 22 shares, limit $192.75, stop $185.00, target $210.00, strategy ML_SWING
    orig = store.establish_intent(
        client_order_id=cid,
        trading_mode="swing",
        symbol="NVDA",
        side="BUY",
        qty=22.0,
        limit_price=192.75,
        stop_price=185.0,
        target_price=210.0,
        strategy_name="ML_SWING",
    )
    assert orig.stop_price == 185.0
    assert orig.target_price == 210.0

    # Exact idempotent match is allowed
    same = store.establish_intent(
        client_order_id=cid,
        trading_mode="swing",
        symbol="NVDA",
        side="BUY",
        qty=22.0,
        limit_price=192.75,
        stop_price=185.0,
        target_price=210.0,
        strategy_name="ML_SWING",
    )
    assert same is orig

    # Reviewer F1 reproduction: NVDA 22 shares, stop $170, target $240 -> MUST REJECT
    with pytest.raises(IdentityCollisionError, match="stop_price"):
        store.establish_intent(
            client_order_id=cid,
            trading_mode="swing",
            symbol="NVDA",
            side="BUY",
            qty=22.0,
            limit_price=192.75,
            stop_price=170.0,
            target_price=240.0,
            strategy_name="ML_SWING",
        )

    # Conflicting target_price alone -> MUST REJECT
    with pytest.raises(IdentityCollisionError, match="target_price"):
        store.establish_intent(
            client_order_id=cid,
            trading_mode="swing",
            symbol="NVDA",
            side="BUY",
            qty=22.0,
            limit_price=192.75,
            stop_price=185.0,
            target_price=240.0,
            strategy_name="ML_SWING",
        )

    # Conflicting limit_price -> MUST REJECT
    with pytest.raises(IdentityCollisionError, match="limit_price"):
        store.establish_intent(
            client_order_id=cid,
            trading_mode="swing",
            symbol="NVDA",
            side="BUY",
            qty=22.0,
            limit_price=195.00,
            stop_price=185.0,
            target_price=210.0,
            strategy_name="ML_SWING",
        )

    # Conflicting strategy_name -> MUST REJECT
    with pytest.raises(IdentityCollisionError, match="strategy_name"):
        store.establish_intent(
            client_order_id=cid,
            trading_mode="swing",
            symbol="NVDA",
            side="BUY",
            qty=22.0,
            limit_price=192.75,
            stop_price=185.0,
            target_price=210.0,
            strategy_name="MOMENTUM_SWING",
        )

    # P1.2 Finding 4: Blank strategy_name vs non-blank strategy_name -> MUST REJECT
    with pytest.raises(IdentityCollisionError, match="strategy_name"):
        store.establish_intent(
            client_order_id=cid,
            trading_mode="swing",
            symbol="NVDA",
            side="BUY",
            qty=22.0,
            limit_price=192.75,
            stop_price=185.0,
            target_price=210.0,
            strategy_name="",
        )

    # Reverse: Initial blank strategy_name, second call non-blank -> MUST REJECT
    cid_blank_strat = "swg_f1_blank_strat"
    store.establish_intent(
        client_order_id=cid_blank_strat,
        trading_mode="swing",
        symbol="NVDA",
        side="BUY",
        qty=22.0,
        limit_price=192.75,
        stop_price=185.0,
        target_price=210.0,
        strategy_name="",
    )
    with pytest.raises(IdentityCollisionError, match="strategy_name"):
        store.establish_intent(
            client_order_id=cid_blank_strat,
            trading_mode="swing",
            symbol="NVDA",
            side="BUY",
            qty=22.0,
            limit_price=192.75,
            stop_price=185.0,
            target_price=210.0,
            strategy_name="ML_SWING",
        )

    # Verify bridge._place_open_bracket fails closed and does NOT submit to broker on F1 collision
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge._require_new_entries_allowed = mock.MagicMock()
    bridge._require_trade_stream = mock.MagicMock()

    res = bridge._place_open_bracket(
        symbol="NVDA",
        action="BUY",
        qty=22,
        price=192.55,
        custom_stop_price=170.0,
        custom_target_price=240.0,
        custom_client_order_id=cid,
    )
    assert res.outcome == order_exec.REJECTED
    bridge._client.submit_order.assert_not_called()
    assert bridge.entry_gate.halted
    assert "INTENT_PERSISTENCE_FAILED" in bridge.entry_gate.reasons


def test_f2_partial_fill_followed_by_unchanged_qty_terminal_filled_halts():
    """
    F2 Fix Verification:
    22-share order receives a 17-share 'partially_filled' event, followed by a
    terminal 'filled' event that still reports filled_qty=17 (delta == 0) with
    execution_id=None (or duplicate execution_id).
    Must NOT be skipped as DUPLICATE_FILL or DUPLICATE_EXECUTION; must keep
    status PARTIALLY_FILLED and halt entry_gate with
    TERMINAL_FILL_QTY_MISMATCH_RECONCILIATION_REQUIRED.
    """
    # Case A: execution_id=None on terminal event with unchanged qty (17 -> 17)
    bridge = AlpacaBridge(mode="swing")
    bridge.account_id = "PA3R71I7JFDZ"
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge._schedule_forced_reconciliation = mock.MagicMock()

    cid_a = "swg_f2_case_a"
    pid_a = "p-f2-case-a"
    bridge.establish_entry_intent(client_order_id=cid_a, symbol="NVDA", side="BUY", qty=22.0, limit_price=192.0)
    bridge.bind_entry_intent_parent(client_order_id=cid_a, parent_order_id=pid_a)
    bridge.register_bracket_order_roles(parent_id=pid_a, client_order_id=cid_a)

    u_partial = _make_mock_update(
        order_id=pid_a, event="partial_fill", order_status="partially_filled",
        filled_qty=17.0, price=192.0, client_order_id=cid_a, execution_id="exec-f2-17",
    )
    bridge._dispatch_trade_update(u_partial)
    assert not bridge.entry_gate.halted
    assert bridge.get_entry_intent(parent_order_id=pid_a).status == "PARTIALLY_FILLED"

    # Terminal 'filled' arrives with same cumulative qty 17.0 and execution_id=None
    u_term_same_qty = _make_mock_update(
        order_id=pid_a, event="fill", order_status="filled",
        filled_qty=17.0, price=192.0, client_order_id=cid_a, execution_id=None,
    )
    bridge._dispatch_trade_update(u_term_same_qty)

    intent_a = bridge.get_entry_intent(parent_order_id=pid_a)
    assert intent_a.status == "PARTIALLY_FILLED"
    assert intent_a.cumulative_filled_qty == 17.0
    assert bridge.entry_gate.halted
    assert "TERMINAL_FILL_QTY_MISMATCH_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons
    assert bridge._cache_requires_reconciliation is True
    bridge._schedule_forced_reconciliation.assert_called_once()

    # Case B: Terminal 'filled' arrives with duplicate execution_id="exec-f2-17" and unchanged qty 17.0
    bridge_b = AlpacaBridge(mode="swing")
    bridge_b.account_id = "PA3R71I7JFDZ"
    bridge_b._connected = True
    bridge_b._client = mock.MagicMock()
    bridge_b._schedule_forced_reconciliation = mock.MagicMock()

    cid_b = "swg_f2_case_b"
    pid_b = "p-f2-case-b"
    bridge_b.establish_entry_intent(client_order_id=cid_b, symbol="NVDA", side="BUY", qty=22.0, limit_price=192.0)
    bridge_b.bind_entry_intent_parent(client_order_id=cid_b, parent_order_id=pid_b)
    bridge_b.register_bracket_order_roles(parent_id=pid_b, client_order_id=cid_b)

    bridge_b._dispatch_trade_update(_make_mock_update(
        order_id=pid_b, event="partial_fill", order_status="partially_filled",
        filled_qty=17.0, price=192.0, client_order_id=cid_b, execution_id="exec-f2-dup",
    ))
    assert not bridge_b.entry_gate.halted

    bridge_b._dispatch_trade_update(_make_mock_update(
        order_id=pid_b, event="fill", order_status="filled",
        filled_qty=17.0, price=192.0, client_order_id=cid_b, execution_id="exec-f2-dup",
    ))
    assert bridge_b.entry_gate.halted
    assert "TERMINAL_FILL_QTY_MISMATCH_RECONCILIATION_REQUIRED" in bridge_b.entry_gate.reasons
    assert bridge_b.get_entry_intent(parent_order_id=pid_b).status == "PARTIALLY_FILLED"


def test_f3_daytrade_early_fill_overfill_and_terminal_mismatch_halt():
    """
    F3 Fix Verification:
    Daytrade early-fill callback (arriving before entry_lifecycle registration)
    MUST inspect apply_fill() results and fail closed on OVERFILL or terminal
    quantity mismatch, halting entry_gate, suspending daytrade, scheduling
    forced reconciliation, and blocking replay_early_entry_fill().
    """
    from strategies.entry_lifecycle import entry_lifecycle
    from strategies.order_manager import replay_early_entry_fill

    with entry_lifecycle._lock:
        entry_lifecycle._pending.clear()

    # Case A: Early OVERFILL (10-share intent receives 15-share early fill)
    bridge_over = AlpacaBridge(mode="daytrade")
    bridge_over.account_id = "PA3UODIC5JTA"
    bridge_over._connected = True
    bridge_over._client = mock.MagicMock()
    bridge_over._schedule_forced_reconciliation = mock.MagicMock()

    cid_over = "dt_f3_overfill"
    pid_over = "p-dt-f3-over"
    bridge_over.establish_entry_intent(
        client_order_id=cid_over, symbol="AAPL", side="BUY", qty=10.0, limit_price=150.0,
    )

    u_over = _make_mock_update(
        order_id=pid_over, event="fill", order_status="filled",
        filled_qty=15.0, price=150.0, client_order_id=cid_over,
        execution_id="exec-dt-over-15", symbol="AAPL",
    )
    bridge_over._dispatch_trade_update(u_over)

    assert bridge_over.entry_gate.halted
    assert "OVERFILL_RECONCILIATION_REQUIRED" in bridge_over.entry_gate.reasons
    assert bridge_over._daytrade_suspended is True
    assert bridge_over._cache_requires_reconciliation is True
    bridge_over._schedule_forced_reconciliation.assert_called_once()
    assert replay_early_entry_fill(bridge_over, pid_over, symbol="AAPL") is False

    # Case B: Early terminal quantity mismatch (10-share intent receives 6-share terminal 'filled')
    bridge_mm = AlpacaBridge(mode="daytrade")
    bridge_mm.account_id = "PA3UODIC5JTA"
    bridge_mm._connected = True
    bridge_mm._client = mock.MagicMock()
    bridge_mm._schedule_forced_reconciliation = mock.MagicMock()

    cid_mm = "dt_f3_term_mismatch"
    pid_mm = "p-dt-f3-mm"
    bridge_mm.establish_entry_intent(
        client_order_id=cid_mm, symbol="AAPL", side="BUY", qty=10.0, limit_price=150.0,
    )

    u_mm = _make_mock_update(
        order_id=pid_mm, event="fill", order_status="filled",
        filled_qty=6.0, price=150.0, client_order_id=cid_mm,
        execution_id="exec-dt-mm-6", symbol="AAPL",
    )
    bridge_mm._dispatch_trade_update(u_mm)

    assert bridge_mm.entry_gate.halted
    assert "TERMINAL_FILL_QTY_MISMATCH_RECONCILIATION_REQUIRED" in bridge_mm.entry_gate.reasons
    assert bridge_mm._daytrade_suspended is True
    assert bridge_mm._cache_requires_reconciliation is True
    bridge_mm._schedule_forced_reconciliation.assert_called_once()
    assert bridge_mm.get_entry_intent(parent_order_id=pid_mm).status == "PARTIALLY_FILLED"
    assert replay_early_entry_fill(bridge_mm, pid_mm, symbol="AAPL") is False


def test_p1_2_partial_fill_followed_by_canceled_transitions_to_canceled():
    """
    P1.2 Finding 1 Fix Verification:
    A 22-share order receives a 17-share partial fill (PARTIALLY_FILLED),
    followed by a 'canceled' (or 'expired'/'rejected') event with unchanged
    filled_qty=17.0.
    1. Store apply_fill() MUST NOT reject as DUPLICATE_FILL; it must return
       (True, 'CANCELED', 0.0, False) and update intent.status to 'CANCELED'.
    2. Swing bridge and Daytrade bridge _dispatch_trade_update() must transition
       the intent to terminal 'CANCELED' while preserving cumulative_filled_qty=17.0.
    """
    # 1. Direct Store-Level Probe (exact reviewer scenario: 22 req -> 17 partial -> 17 canceled)
    store = get_entry_intent_store("PA3R71I7JFDZ")
    store.establish_intent(
        client_order_id="cid_p12_f1_store",
        trading_mode="swing",
        symbol="NVDA",
        side="BUY",
        qty=22.0,
        limit_price=192.0,
    )
    store.bind_parent_order_id(client_order_id="cid_p12_f1_store", parent_order_id="p-p12-f1-store")

    ok1, st1, d1, mm1 = store.apply_fill(
        parent_order_id="p-p12-f1-store",
        cumulative_filled_qty=17.0,
        average_fill_price=192.0,
        execution_id="exec-p12-17",
        status="partially_filled",
    )
    assert ok1 is True
    assert st1 == "PARTIALLY_FILLED"
    assert d1 == 17.0
    assert mm1 is False

    # Now 'canceled' arrives with unchanged quantity 17.0 (no execution_id or same execution_id)
    ok2, st2, d2, mm2 = store.apply_fill(
        parent_order_id="p-p12-f1-store",
        cumulative_filled_qty=17.0,
        average_fill_price=192.0,
        execution_id=None,
        status="canceled",
    )
    assert ok2 is True
    assert st2 == "CANCELED"
    assert d2 == 0.0
    assert mm2 is False
    intent_s = store.get_intent(parent_order_id="p-p12-f1-store")
    assert intent_s.status == "CANCELED"
    assert intent_s.cumulative_filled_qty == 17.0

    # A subsequent duplicate 'canceled' with unchanged qty 17.0 is now DUPLICATE_FILL
    ok3, st3, d3, mm3 = store.apply_fill(
        parent_order_id="p-p12-f1-store",
        cumulative_filled_qty=17.0,
        average_fill_price=192.0,
        execution_id=None,
        status="canceled",
    )
    assert ok3 is False
    assert st3 == "DUPLICATE_FILL"

    # 2. Swing Bridge End-to-End Dispatch: 17/22 partial_fill -> 17/22 canceled
    bridge_swg = AlpacaBridge(mode="swing")
    bridge_swg.account_id = "PA3R71I7JFDZ"
    bridge_swg._connected = True
    bridge_swg._client = mock.MagicMock()

    cid_swg = "swg_p12_partial_cancel"
    pid_swg = "p-swg-partial-cancel"
    bridge_swg.establish_entry_intent(client_order_id=cid_swg, symbol="NVDA", side="BUY", qty=22.0, limit_price=192.0)
    bridge_swg.bind_entry_intent_parent(client_order_id=cid_swg, parent_order_id=pid_swg)
    bridge_swg.register_bracket_order_roles(parent_id=pid_swg, client_order_id=cid_swg)

    bridge_swg._dispatch_trade_update(_make_mock_update(
        order_id=pid_swg, event="partial_fill", order_status="partially_filled",
        filled_qty=17.0, price=192.0, client_order_id=cid_swg, execution_id="exec-swg-17",
    ))
    assert bridge_swg.get_entry_intent(parent_order_id=pid_swg).status == "PARTIALLY_FILLED"

    bridge_swg._dispatch_trade_update(_make_mock_update(
        order_id=pid_swg, event="canceled", order_status="canceled",
        filled_qty=17.0, price=192.0, client_order_id=cid_swg, execution_id="exec-swg-17",
    ))
    intent_swg = bridge_swg.get_entry_intent(parent_order_id=pid_swg)
    assert intent_swg.status == "CANCELED"
    assert intent_swg.cumulative_filled_qty == 17.0

    # 3. Daytrade Bridge Pre-Registration Dispatch: 6/10 partial_fill -> 6/10 canceled
    bridge_dt = AlpacaBridge(mode="daytrade")
    bridge_dt.account_id = "PA3UODIC5JTA"
    bridge_dt._connected = True
    bridge_dt._client = mock.MagicMock()

    cid_dt = "dt_p12_partial_cancel"
    pid_dt = "p-dt-partial-cancel"
    bridge_dt.establish_entry_intent(client_order_id=cid_dt, symbol="AAPL", side="BUY", qty=10.0, limit_price=150.0)
    bridge_dt.bind_entry_intent_parent(client_order_id=cid_dt, parent_order_id=pid_dt)

    bridge_dt._dispatch_trade_update(_make_mock_update(
        order_id=pid_dt, event="partial_fill", order_status="partially_filled",
        filled_qty=6.0, price=150.0, client_order_id=cid_dt, execution_id="exec-dt-6", symbol="AAPL",
    ))
    assert bridge_dt.get_entry_intent(parent_order_id=pid_dt).status == "PARTIALLY_FILLED"

    bridge_dt._dispatch_trade_update(_make_mock_update(
        order_id=pid_dt, event="canceled", order_status="canceled",
        filled_qty=6.0, price=150.0, client_order_id=cid_dt, execution_id=None, symbol="AAPL",
    ))
    intent_dt = bridge_dt.get_entry_intent(parent_order_id=pid_dt)
    assert intent_dt.status == "CANCELED"
    assert intent_dt.cumulative_filled_qty == 6.0


def test_p1_2_zero_quantity_filled_event_halts_both_swing_and_daytrade():
    """
    P1.2 Finding 2 Fix Verification:
    Contradictory 'filled' (or 'fill' / 'partially_filled') event with
    cumulative_filled_qty <= 0 MUST NOT return early without halting.
    Both Swing and Daytrade modes must trigger
    TERMINAL_FILL_QTY_MISMATCH_RECONCILIATION_REQUIRED and schedule forced
    reconciliation.
    """
    from strategies.order_manager import replay_early_entry_fill

    # 1. Swing mode: 'filled' with filled_qty=0.0 -> halts gate for reconciliation
    bridge_swg = AlpacaBridge(mode="swing")
    bridge_swg.account_id = "PA3R71I7JFDZ"
    bridge_swg._connected = True
    bridge_swg._client = mock.MagicMock()
    bridge_swg._schedule_forced_reconciliation = mock.MagicMock()

    cid_swg = "swg_zero_qty_filled"
    pid_swg = "p-swg-zero-qty-filled"
    bridge_swg.establish_entry_intent(client_order_id=cid_swg, symbol="NVDA", side="BUY", qty=22.0, limit_price=192.0)
    bridge_swg.bind_entry_intent_parent(client_order_id=cid_swg, parent_order_id=pid_swg)
    bridge_swg.register_bracket_order_roles(parent_id=pid_swg, client_order_id=cid_swg)

    bridge_swg._dispatch_trade_update(_make_mock_update(
        order_id=pid_swg, event="fill", order_status="filled",
        filled_qty=0.0, price=0.0, client_order_id=cid_swg, execution_id="exec-zero-swg", symbol="NVDA",
    ))
    assert bridge_swg.entry_gate.halted
    assert "TERMINAL_FILL_QTY_MISMATCH_RECONCILIATION_REQUIRED" in bridge_swg.entry_gate.reasons
    assert bridge_swg._cache_requires_reconciliation is True
    bridge_swg._schedule_forced_reconciliation.assert_called_once()
    assert bridge_swg.get_entry_intent(parent_order_id=pid_swg).status != "FILLED"

    # 2. Daytrade mode (pre-registration): 'filled' with filled_qty=0.0 -> halts gate & suspends daytrade
    bridge_dt = AlpacaBridge(mode="daytrade")
    bridge_dt.account_id = "PA3UODIC5JTA"
    bridge_dt._connected = True
    bridge_dt._client = mock.MagicMock()
    bridge_dt._schedule_forced_reconciliation = mock.MagicMock()

    cid_dt = "dt_zero_qty_filled"
    pid_dt = "p-dt-zero-qty-filled"
    bridge_dt.establish_entry_intent(client_order_id=cid_dt, symbol="AAPL", side="BUY", qty=10.0, limit_price=150.0)
    bridge_dt.bind_entry_intent_parent(client_order_id=cid_dt, parent_order_id=pid_dt)

    bridge_dt._dispatch_trade_update(_make_mock_update(
        order_id=pid_dt, event="fill", order_status="filled",
        filled_qty=0.0, price=0.0, client_order_id=cid_dt, execution_id="exec-zero-dt", symbol="AAPL",
    ))
    assert bridge_dt.entry_gate.halted
    assert "TERMINAL_FILL_QTY_MISMATCH_RECONCILIATION_REQUIRED" in bridge_dt.entry_gate.reasons
    assert bridge_dt._daytrade_suspended is True
    assert bridge_dt._cache_requires_reconciliation is True
    bridge_dt._schedule_forced_reconciliation.assert_called_once()
    assert replay_early_entry_fill(bridge_dt, pid_dt, symbol="AAPL") is False


def test_p1_2_early_parent_binding_requires_complete_matching_identity_fail_closed():
    """
    P1.2 Finding 3 Fix Verification:
    Early parent binding (when intent.parent_order_id is not yet bound) requires
    both symbol and side to be explicitly present on the broker event and to match
    the established intent. Missing or mismatched symbol/side must fail closed:
    refuse binding, halt entry_gate with EARLY_BIND_IDENTITY_MISMATCH_RECONCILIATION_REQUIRED,
    and schedule forced reconciliation.
    """
    # 1. Store-level bind_parent_order_id with require_identity=True rejects missing symbol or side
    store = get_entry_intent_store("PA3R71I7JFDZ")
    store.establish_intent(
        client_order_id="cid_req_id_1", trading_mode="swing", symbol="NVDA", side="BUY", qty=10.0,
    )
    with pytest.raises(IdentityCollisionError, match="Missing broker identity fields"):
        store.bind_parent_order_id(
            client_order_id="cid_req_id_1", parent_order_id="p-req-1", symbol="", side="BUY", require_identity=True,
        )
    with pytest.raises(IdentityCollisionError, match="Missing broker identity fields"):
        store.bind_parent_order_id(
            client_order_id="cid_req_id_1", parent_order_id="p-req-1", symbol="NVDA", side="", require_identity=True,
        )
    with pytest.raises(IdentityCollisionError, match="Symbol mismatch"):
        store.bind_parent_order_id(
            client_order_id="cid_req_id_1", parent_order_id="p-req-1", symbol="MSFT", side="BUY", require_identity=True,
        )
    with pytest.raises(IdentityCollisionError, match="Side mismatch"):
        store.bind_parent_order_id(
            client_order_id="cid_req_id_1", parent_order_id="p-req-1", symbol="NVDA", side="SELL", require_identity=True,
        )
    assert store.get_intent(client_order_id="cid_req_id_1").parent_order_id is None

    # 2. Bridge-level early callback with missing symbol="" -> fails closed and halts
    for case_name, ev_sym, ev_side in [
        ("missing_symbol", "", "BUY"),
        ("missing_side", "NVDA", ""),
        ("mismatched_symbol", "AAPL", "BUY"),
        ("mismatched_side", "NVDA", "SELL"),
    ]:
        bridge = AlpacaBridge(mode="swing")
        bridge.account_id = "PA3R71I7JFDZ"
        bridge._connected = True
        bridge._client = mock.MagicMock()
        bridge._schedule_forced_reconciliation = mock.MagicMock()

        cid = f"swg_early_id_{case_name}"
        pid = f"p-early-id-{case_name}"
        bridge.establish_entry_intent(client_order_id=cid, symbol="NVDA", side="BUY", qty=10.0, limit_price=190.0)

        u_bad = _make_mock_update(
            order_id=pid, event="partial_fill", order_status="partially_filled",
            filled_qty=5.0, price=190.0, client_order_id=cid,
            execution_id=f"exec-{case_name}", symbol=ev_sym, side=ev_side,
        )
        bridge._dispatch_trade_update(u_bad)

        # Must NOT bind parent_order_id and MUST halt gate fail-closed
        assert bridge.get_entry_intent(client_order_id=cid).parent_order_id is None, f"Failed for {case_name}"
        assert bridge.get_entry_intent(parent_order_id=pid) is None, f"Failed for {case_name}"
        assert bridge.entry_gate.halted, f"Gate not halted for {case_name}"
        assert "EARLY_BIND_IDENTITY_MISMATCH_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons
        assert bridge._cache_requires_reconciliation is True
        bridge._schedule_forced_reconciliation.assert_called_once()


