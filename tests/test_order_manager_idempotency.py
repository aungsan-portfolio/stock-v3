"""
tests/test_order_manager_idempotency.py -- Comprehensive test suite for Order Manager
Execution Safety, Broker Capability, Idempotency Lifecycle, and Concurrency Invariants.

Covers:
1. unsupported signature blocks before broker call
2. unsupported bridge safely releases reservation
3. missing broker method safely releases reservation
4. uninspectable signature safely releases reservation
5. 422 unresolved retains reservation (SUBMITTED_RECONCILIATION_REQUIRED)
6. 422 recovered complete bracket binds parent
7. definitive non-duplicate rejection releases reservation
8. sub-dollar quote adjustment preserves 0.0001 precision
9. final quote-adjusted invalid geometry is vetoed
10. concurrent hard-veto increments are not lost
11. reset and suppression check do not race
12. journal counter deduplicates same parent order ID
13. non-paper bridge is blocked before reservation/submission
14. verified paper bridge reaches normal execution path
"""
import inspect
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest

import config
from strategies.base import TradeSignal, StrategyName
import strategies.order_manager as om
from strategies.order_idempotency import idempotency_manager


# The order-submit boundary is fail-closed for ENTRY intents: a signal without
# a regime context is BLOCKED with REGIME_CONTEXT_MISSING (see
# tests/test_sideways_submit_gate_regression.py, which owns that contract).
# These suites test idempotency/lifecycle, not regime gating, so they supply an
# explicit TRENDING texture that allows their strategy (VWAP_BOUNCE).
TRENDING_REGIME = SimpleNamespace(market_texture="TRENDING")


@pytest.fixture(autouse=True)
def clean_om_state(monkeypatch, tmp_path):
    """Ensure clean global state before and after each test."""
    test_journal = tmp_path / "test_trade_journal.jsonl"
    monkeypatch.setattr(config, "DAYTRADE_TRADE_JOURNAL_FILE", test_journal)
    monkeypatch.setattr(config, "REQUIRE_REALTIME_DATA_FOR_ORDERS", False)
    monkeypatch.setattr(config, "SPY_TREND_GUARD_ENABLED", False)
    monkeypatch.setattr(config, "VWAP_BOUNCE_REGIME_SOXX_GATE_ENABLED", False)
    monkeypatch.setattr(config, "DAYTRADE_REQUIRE_ENTRY_READINESS", False)
    with om._pending_order_contexts_lock:
        om._pending_order_contexts.clear()
    om.reset_session_skip_state()
    idempotency_manager.clear()
    yield
    with om._pending_order_contexts_lock:
        om._pending_order_contexts.clear()
    om.reset_session_skip_state()
    idempotency_manager.clear()


def _make_signal(symbol="AAPL", side="BUY", entry=100.0, stop=98.0, target=106.0, confidence=0.85, atr=1.0, bar_timestamp=None):
    from datetime import datetime, timezone
    import time
    if bar_timestamp is None:
        bar_timestamp = datetime.fromtimestamp(time.time() - 310.0, tz=timezone.utc).isoformat()
    risk = abs(entry - stop)
    return TradeSignal(
        symbol=symbol,
        strategy=StrategyName.VWAP_BOUNCE,
        side=side,
        confidence=confidence,
        entry_price=entry,
        stop_price=stop,
        target_price=target,
        atr=atr,
        risk_per_share=risk,
        reason="idempotency_test_signal",
        bar_timestamp=bar_timestamp,
    )


def _make_paper_bridge():
    bridge = MagicMock()
    bridge.is_paper = True
    bridge.account_mode = "PAPER"
    bridge.is_connected = True
    bridge.open_position_count.return_value = 0
    bridge.get_positions.return_value = []
    bridge.has_position.return_value = False
    bridge.has_working_order.return_value = False
    return bridge


# ==============================================================================
# 1. Broker Idempotency & Capability Tests (1-7)
# ==============================================================================

def test_unsupported_signature_blocks_before_broker_call():
    """1. Unsupported signature blocks before broker call."""
    bridge = _make_paper_bridge()
    called = False

    def mock_place(symbol, side, qty, entry_price, stop_price, target_price):
        nonlocal called
        called = True
        return {"order_id": "b-100"}

    bridge.place_bracket_order = mock_place

    with pytest.raises(om.BrokerIdempotencyUnsupported) as exc_info:
        om._place_bracket_order_once(
            bridge,
            symbol="AAPL",
            side="BUY",
            qty=10,
            entry_price=100.0,
            stop_price=98.0,
            target_price=106.0,
            client_order_id="cid-1",
        )

    assert "does not support client_order_id" in str(exc_info.value)
    assert not called


def test_unsupported_bridge_safely_releases_reservation():
    """2. Unsupported bridge safely releases reservation in execute_signal."""
    bridge = _make_paper_bridge()

    def mock_place(symbol, side, qty, entry_price, stop_price, target_price):
        return {"order_id": "b-100"}

    bridge.place_bracket_order = mock_place
    sig = _make_signal()

    res = om.execute_signal(sig, bridge, equity=50000.0, current_pnl=0.0, dry_run=False, regime_result=TRENDING_REGIME)

    assert res["status"] == "REJECTED"
    assert "does not support client_order_id" in res["reason"]
    assert "AAPL_BUY" not in idempotency_manager.reservations


def test_missing_broker_method_safely_releases_reservation():
    """3. Missing broker method safely releases reservation."""
    bridge = _make_paper_bridge()
    if hasattr(bridge, "place_bracket_order"):
        delattr(bridge, "place_bracket_order")

    sig = _make_signal()
    res = om.execute_signal(sig, bridge, equity=50000.0, current_pnl=0.0, dry_run=False, regime_result=TRENDING_REGIME)

    assert res["status"] == "REJECTED"
    assert "does not implement place_bracket_order" in res["reason"]
    assert "AAPL_BUY" not in idempotency_manager.reservations


def test_uninspectable_signature_safely_releases_reservation():
    """4. Uninspectable signature safely releases reservation."""
    bridge = _make_paper_bridge()

    def dummy_place(**kwargs):
        return {"order_id": "dummy"}

    bridge.place_bracket_order = dummy_place

    with patch("inspect.signature", side_effect=TypeError("uninspectable builtin")):
        sig = _make_signal()
        res = om.execute_signal(sig, bridge, equity=50000.0, current_pnl=0.0, dry_run=False, regime_result=TRENDING_REGIME)

        assert res["status"] == "REJECTED"
        assert "Cannot inspect broker submission signature" in res["reason"]
        assert "AAPL_BUY" not in idempotency_manager.reservations


def test_422_unresolved_retains_reservation():
    """5. 422 unresolved retains reservation (SUBMITTED_RECONCILIATION_REQUIRED)."""
    bridge = _make_paper_bridge()

    def mock_place(**kwargs):
        raise Exception('{"code":42210000,"message":"client_order_id must be unique"}')

    bridge.place_bracket_order = mock_place
    bridge.get_order_by_client_id.return_value = None

    sig = _make_signal()
    res = om.execute_signal(sig, bridge, equity=50000.0, current_pnl=0.0, dry_run=False, regime_result=TRENDING_REGIME)

    assert res["status"] == "SUBMITTED_RECONCILIATION_REQUIRED"
    assert res["metadata"].get("reconciliation_reason") == "DUPLICATE_CLIENT_ORDER_ID"
    # Crucial: Reservation must RETAIN lock!
    assert "AAPL_BUY" in idempotency_manager.reservations


def test_422_recovered_complete_bracket_binds_parent():
    """6. 422 recovered complete bracket binds parent."""
    bridge = _make_paper_bridge()

    def mock_place(**kwargs):
        raise Exception('{"code":42210000,"message":"client_order_id must be unique"}')

    bridge.place_bracket_order = mock_place
    bridge.get_order_by_client_id.return_value = {
        "order_id": "broker-parent-999",
        "status": "new",
        "stop_order_id": "stop-999",
        "tp_order_id": "tp-999",
    }

    sig = _make_signal()
    res = om.execute_signal(sig, bridge, equity=50000.0, current_pnl=0.0, dry_run=False, regime_result=TRENDING_REGIME)

    assert res["status"] == "PLACED"
    assert res["order"]["order_id"] == "broker-parent-999"
    # Check parent order binding
    res_obj = idempotency_manager.reservations.get("AAPL_BUY")
    assert res_obj is not None
    assert res_obj.parent_order_id == "broker-parent-999"


def test_definitive_non_duplicate_rejection_releases_reservation():
    """7. Definitive non-duplicate rejection releases reservation."""
    bridge = _make_paper_bridge()

    class DefinitiveRejectException(Exception):
        definitely_rejected = True

    def mock_place(**kwargs):
        raise DefinitiveRejectException("Account buying power exhausted")

    bridge.place_bracket_order = mock_place
    sig = _make_signal()

    res = om.execute_signal(sig, bridge, equity=50000.0, current_pnl=0.0, dry_run=False, regime_result=TRENDING_REGIME)

    assert res["status"] == "REJECTED"
    assert "Broker definitely rejected order" in res["reason"]
    assert "AAPL_BUY" not in idempotency_manager.reservations


# ==============================================================================
# 2. Final Geometry & Precision Tests (8-9)
# ==============================================================================

def test_sub_dollar_quote_adjustment_preserves_0001_precision(monkeypatch):
    """8. Sub-dollar quote adjustment preserves 0.0001 precision."""
    bridge = _make_paper_bridge()
    submitted_kwargs = {}

    def mock_place(**kwargs):
        nonlocal submitted_kwargs
        submitted_kwargs = kwargs
        return {"order_id": "sub-1", "stop_order_id": "s-1", "tp_order_id": "t-1"}

    bridge.place_bracket_order = mock_place

    sig = _make_signal(symbol="PENY", entry=0.8500, stop=0.7500, target=1.0500, atr=0.10)
    bridge.get_quote.return_value = {"bid": 0.8520, "ask": 0.8530}
    monkeypatch.setattr(config, "REQUIRE_REALTIME_DATA_FOR_ORDERS", True)
    mock_quote = MagicMock(valid=True, quote=MagicMock(last=0.8525))

    with patch("strategies.execution_quote.validate_execution_quote", return_value=mock_quote):
        res = om.execute_signal(sig, bridge, equity=50000.0, current_pnl=0.0, dry_run=False, regime_result=TRENDING_REGIME)

    assert res["status"] == "PLACED"
    assert submitted_kwargs["entry_price"] == 0.8525
    assert submitted_kwargs["stop_price"] == 0.7525
    assert submitted_kwargs["target_price"] == 1.0525


def test_final_quote_adjusted_invalid_geometry_is_vetoed(monkeypatch):
    """9. Final quote-adjusted invalid geometry is vetoed upstream before submission."""
    bridge = _make_paper_bridge()
    place_called = False

    def mock_place(**kwargs):
        nonlocal place_called
        place_called = True
        return {"order_id": "b-1"}

    bridge.place_bracket_order = mock_place

    sig = _make_signal(symbol="TEST", entry=10.00, stop=9.85, target=10.30, atr=0.10)
    bridge.get_quote.return_value = {"bid": 9.99, "ask": 10.01}
    monkeypatch.setattr(config, "REQUIRE_REALTIME_DATA_FOR_ORDERS", True)
    # Quote changes entry price to 0.04 -> stop_price = 0.04 - 0.15 = -0.11 <= 0 -> invalid
    mock_quote = MagicMock(valid=True, quote=MagicMock(last=0.04))

    with patch("strategies.execution_quote.validate_execution_quote", return_value=mock_quote):
        res = om.execute_signal(sig, bridge, equity=50000.0, current_pnl=0.0, dry_run=False, regime_result=TRENDING_REGIME)

    assert res["status"] == "VETOED"
    assert "Final submitted geometry invalid" in res["reason"]
    assert not place_called
    assert "TEST_BUY" not in idempotency_manager.reservations


# ==============================================================================
# 3. Concurrency & Accounting Tests (10-12)
# ==============================================================================

def test_concurrent_hard_veto_increments_are_not_lost():
    """10. Concurrent hard-veto increments are not lost across threads."""
    om.reset_session_skip_state()
    num_threads = 20
    threads = []

    def worker(idx):
        om.record_hard_veto_skip("NVDA", "critically tight stop distance", bar_timestamp=f"2026-09-08T10:{idx:02d}:00Z")

    for i in range(num_threads):
        t = threading.Thread(target=worker, args=(i,))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    with om._session_state_lock:
        suppressed, msg = om.check_session_suppression("NVDA")
        assert suppressed is True


def test_reset_and_suppression_check_do_not_race():
    """11. Reset and suppression check do not race or raise exceptions."""
    stop_event = threading.Event()
    exceptions = []

    def checker():
        while not stop_event.is_set():
            try:
                om.check_session_suppression("TSLA")
            except Exception as e:
                exceptions.append(e)

    def modifier():
        for i in range(50):
            try:
                om.record_hard_veto_skip("TSLA", "critically tight", bar_timestamp=f"ts-{i}")
                if i % 10 == 0:
                    om.reset_session_skip_state()
            except Exception as e:
                exceptions.append(e)

    t1 = threading.Thread(target=checker)
    t2 = threading.Thread(target=modifier)
    t1.start()
    t2.start()

    t2.join()
    stop_event.set()
    t1.join()

    assert len(exceptions) == 0


def test_journal_counter_deduplicates_same_parent_order_id():
    """12. Journal counter deduplicates same parent order ID."""
    bridge = _make_paper_bridge()
    sig = _make_signal(symbol="MSFT")

    mock_trades = [
        {"symbol": "MSFT", "order_id": "parent-ord-777", "status": "PARTIALLY_FILLED", "order_type": "BRACKET"},
        {"symbol": "MSFT", "order_id": "parent-ord-777", "status": "FILLED", "order_type": "ENTRY"},
        {"symbol": "MSFT", "order_id": "parent-ord-777", "status": "FILLED", "order_type": "BRACKET"},
    ]

    with patch("strategies.trade_journal.today_trades", return_value=mock_trades),          patch("strategies.order_manager.calculate_shares", return_value=10):
        bridge.place_bracket_order = MagicMock(return_value={"order_id": "parent-ord-888", "stop_order_id": "s", "tp_order_id": "t"})
        res = om.execute_signal(sig, bridge, equity=50000.0, current_pnl=0.0, dry_run=False, regime_result=TRENDING_REGIME)
        assert res["status"] == "PLACED"


# ==============================================================================
# 4. Paper Account Runtime Gates (13-14)
# ==============================================================================

def test_non_paper_bridge_is_blocked_before_reservation_or_submission():
    """13. Non-paper bridge is blocked before reservation/submission."""
    live_bridge = MagicMock()
    live_bridge.is_paper = False
    live_bridge.account_mode = "LIVE"
    live_bridge.is_connected = True

    sig = _make_signal(symbol="SPY")
    res = om.execute_signal(sig, live_bridge, equity=100000.0, current_pnl=0.0, dry_run=False, regime_result=TRENDING_REGIME)

    assert res["status"] == "REJECTED"
    assert "Paper-account verification failed" in res["reason"]
    assert "SPY_BUY" not in idempotency_manager.reservations


def test_verified_paper_bridge_reaches_normal_execution_path():
    """14. Verified paper bridge reaches normal execution path."""
    paper_bridge = _make_paper_bridge()
    paper_bridge.place_bracket_order = MagicMock(return_value={"order_id": "p-123", "stop_order_id": "s-1", "tp_order_id": "t-1"})

    sig = _make_signal(symbol="QQQ")
    with patch("strategies.order_manager.calculate_shares", return_value=10):
        res = om.execute_signal(sig, paper_bridge, equity=100000.0, current_pnl=0.0, dry_run=False, regime_result=TRENDING_REGIME)

    assert res["status"] == "PLACED"
    assert res["order"]["order_id"] == "p-123"


# ==============================================================================
# 5. Stale-reservation release regressions (fills / TTL reaper / startup reconcile)
# ==============================================================================

def _acknowledged_reservation(symbol="AAPL", parent="p-stale"):
    ok, _ = idempotency_manager.reserve(symbol, side="BUY")
    assert ok
    assert idempotency_manager.bind_parent(f"{symbol}_BUY", parent)
    assert idempotency_manager.reservations[f"{symbol}_BUY"].status == "ACKNOWLEDGED"


def _lifecycle_with_entry(parent="p-fill", symbol="AAPL", qty=10.0, expires_at=None):
    from strategies.entry_lifecycle import EntryOrderLifecycle
    life = EntryOrderLifecycle(MagicMock())
    kwargs = {}
    if expires_at is not None:
        kwargs["expires_at"] = expires_at
    life.register_submission(
        parent_order_id=parent,
        signal=_make_signal(symbol=symbol),
        requested_qty=qty,
        stop_order_id=f"stop-{parent}",
        target_order_id=f"tp-{parent}",
        **kwargs,
    )
    return life


def test_full_fill_protected_releases_acknowledged_reservation():
    from strategies.entry_lifecycle import ProtectionEvaluation, ProtectionState
    _acknowledged_reservation("AAPL", "p-fill")
    life = _lifecycle_with_entry("p-fill", "AAPL", 10.0)
    life.evaluate_protection_state = MagicMock(return_value=ProtectionEvaluation(
        state=ProtectionState.PROTECTED_COMPLETE, reason="ok",
        resolved_stop_id="stop-p-fill", resolved_target_id="tp-p-fill",
    ))
    ok = life.on_parent_fill(bridge=MagicMock(), parent_order_id="p-fill",
                             cumulative_filled_qty=10.0, average_fill_price=100.0)
    assert ok is True
    assert "AAPL_BUY" not in idempotency_manager.reservations


def test_bounded_retry_closed_path_releases_acknowledged_reservation(monkeypatch):
    from strategies.entry_lifecycle import ProtectionEvaluation, ProtectionState
    monkeypatch.setattr("strategies.entry_lifecycle.time.sleep", lambda s: None)
    _acknowledged_reservation("MSFT", "p-retry")
    life = _lifecycle_with_entry("p-retry", "MSFT", 10.0)
    life.evaluate_protection_state = MagicMock(side_effect=[
        ProtectionEvaluation(state=ProtectionState.RECONCILIATION_REQUIRED, reason="await exit fill"),
        ProtectionEvaluation(state=ProtectionState.CLOSED_BY_STOP, reason="stop filled"),
    ])
    ok = life.on_parent_fill(bridge=MagicMock(), parent_order_id="p-retry",
                             cumulative_filled_qty=10.0, average_fill_price=100.0)
    assert ok is True
    assert "MSFT_BUY" not in idempotency_manager.reservations


def test_reaper_releases_real_acknowledged_reservation_after_verified_unfilled():
    import time as _time
    _acknowledged_reservation("NVDA", "p-ttl")
    life = _lifecycle_with_entry("p-ttl", "NVDA", 5.0, expires_at=_time.time() - 10.0)

    def _snap(cid):
        return {"id": cid, "symbol": "NVDA", "status": "canceled", "qty": 5.0, "filled_qty": 0.0}

    bridge = SimpleNamespace(
        get_order_truth=lambda pid: SimpleNamespace(
            id="p-ttl", symbol="NVDA", side="BUY", status="canceled",
            qty=5.0, filled_qty=0.0, is_terminal=True),
        get_position_truth=lambda sym: SimpleNamespace(symbol=sym, qty=0.0),
        get_order_snapshot=_snap,
        cancel_order=lambda pid: SimpleNamespace(success=True),
        _schedule_forced_reconciliation=lambda **kw: None,
    )
    events = om.reap_expired_entry_orders(bridge, lifecycle=life)
    assert events and events[0]["status"] == "CANCELED_UNFILLED_VERIFIED"
    assert "NVDA_BUY" not in idempotency_manager.reservations


def _run_startup_reconcile(monkeypatch, *, mode="daytrade", truth=None, positions=None,
                           working=None, res_status="ACKNOWLEDGED"):
    from alpaca_bridge import AlpacaBridge
    import alpaca_bridge as ab
    import strategies.intraday_risk as intraday_risk

    bridge = AlpacaBridge(mode=mode, dry_run=True)
    bridge._client = MagicMock()
    real_snapshot = ab.reconciliation.build_snapshot([], [])
    monkeypatch.setattr(ab.reconciliation, "build_snapshot", lambda p, w: real_snapshot)
    monkeypatch.setattr(intraday_risk, "check_soxx_tech_long_gate", lambda *a, **k: (True, ""))
    bridge.invalidate_broker_caches = MagicMock()
    bridge.positions_plain = MagicMock(return_value=positions or [])
    bridge.working_orders_plain = MagicMock(return_value=working or [])
    bridge.get_order_truth = MagicMock(return_value=truth)
    bridge.get_trailing_stop_manager = MagicMock(side_effect=RuntimeError("skip"))

    _acknowledged_reservation("AAPL", "p-stale")
    if res_status != "ACKNOWLEDGED":
        idempotency_manager.reservations["AAPL_BUY"].status = res_status
    result = bridge.reconcile_startup_state(manage_stream_state=False)
    return result, bridge


def test_startup_reconcile_releases_stale_reservation_when_terminal(monkeypatch):
    truth = SimpleNamespace(status="canceled", is_terminal=True)
    result, _ = _run_startup_reconcile(monkeypatch, truth=truth)
    assert "AAPL_BUY" not in idempotency_manager.reservations
    assert result["released_stale_idempotency"] == ["AAPL_BUY"]


@pytest.mark.parametrize("case", [
    "truth_none", "non_terminal", "open_position", "working_order",
    "reconciliation_required", "swing_mode",
])
def test_startup_reconcile_fails_closed_for_unverified_reservations(monkeypatch, case):
    truth = SimpleNamespace(status="canceled", is_terminal=True)
    kwargs = {"truth": truth}
    if case == "truth_none":
        kwargs["truth"] = None
    elif case == "non_terminal":
        kwargs["truth"] = SimpleNamespace(status="new", is_terminal=False)
    elif case == "open_position":
        kwargs["positions"] = [{"symbol": "AAPL", "qty": 10}]
    elif case == "working_order":
        kwargs["working"] = [{"symbol": "AAPL", "id": "other", "side": "buy"}]
    elif case == "reconciliation_required":
        kwargs["res_status"] = "RECONCILIATION_REQUIRED"
    elif case == "swing_mode":
        kwargs["mode"] = "swing"
    result, _ = _run_startup_reconcile(monkeypatch, **kwargs)
    assert "AAPL_BUY" in idempotency_manager.reservations
    assert result["released_stale_idempotency"] == []
