import time
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone, timedelta
from strategies.trailing_stop import DynamicTrailingStopManager, TrailingStopState
from strategies.intraday_risk import register_symbol_loss, _RECENT_SYMBOL_LOSS_TIMESTAMPS
import alpaca_bridge

def test_stop_leg_fill_dispatches_directly_to_exit(tmp_path):
    state_file = tmp_path / "trailing_state_a1.json"
    mgr = DynamicTrailingStopManager(state_file=state_file)

    symbol = "XOM"
    stop_leg_id = "stop_order_xom_001"

    # Create active state for XOM
    state = TrailingStopState(
        symbol=symbol,
        side="BUY",
        entry_price=182.48,
        peak_price=182.48,
        atr=0.29,
        trail_multiple=1.5,
        stop_price=182.21,
        target_price=183.14,
        qty=21.0,
        entry_qty=21.0,
        active=True,
        order_id=stop_leg_id,
        last_updated=time.time(),
        entry_time=time.time(),
    )
    mgr.states[symbol] = state
    mgr._save_state()

    # Mock bridge instance
    bridge = MagicMock(spec=alpaca_bridge.AlpacaBridge)
    bridge.on_exit_order_update = alpaca_bridge.AlpacaBridge.on_exit_order_update.__get__(bridge, alpaca_bridge.AlpacaBridge)
    bridge.get_trailing_stop_manager = alpaca_bridge.AlpacaBridge.get_trailing_stop_manager.__get__(bridge, alpaca_bridge.AlpacaBridge)

    # Broker truth must confirm flat before an exit can be finalized.
    from alpaca_bridge import PositionTruth
    bridge.get_position_truth.return_value = PositionTruth(
        symbol=symbol, qty=0.0, side="FLAT", avg_entry_price=0.0, exists=False,
    )

    # Mock order and role info
    mock_order = MagicMock()
    mock_order.symbol = symbol
    mock_order.side = "sell"
    role_info = {"role": "STOP", "symbol": symbol, "parent_order_id": "parent_order_xom"}

    with patch("strategies.trailing_stop.get_trailing_manager", return_value=mgr):
        # Simulate stop leg fill event from stream
        handled = bridge.on_exit_order_update(
            order_id=stop_leg_id,
            cumulative_filled_qty=21.0,
            average_fill_price=182.14,
            execution_id="exec_stop_xom_001",
            status="filled",
            event_name="fill",
            order=mock_order,
            role_info=role_info,
        )

        assert handled is True
        # State active should immediately be False (transitioned to pending exit)
        assert mgr.states[symbol].active is False
        assert any(symbol in k for k in mgr.pending_exits.keys())

def test_symbol_loss_cooldown_deduplication():
    symbol = "XOM_TEST"
    now = datetime.now(timezone.utc)

    _RECENT_SYMBOL_LOSS_TIMESTAMPS.pop(symbol, None)

    # First registration should register
    register_symbol_loss(symbol, now)
    assert _RECENT_SYMBOL_LOSS_TIMESTAMPS[symbol] == now

    # Second registration 5 seconds later should be skipped (debounced)
    later_5s = now + timedelta(seconds=5)
    register_symbol_loss(symbol, later_5s)
    # Timestamp should remain original (not overwritten)
    assert _RECENT_SYMBOL_LOSS_TIMESTAMPS[symbol] == now

    # Registration 70s later should update
    later_70s = now + timedelta(seconds=70)
    register_symbol_loss(symbol, later_70s)
    assert _RECENT_SYMBOL_LOSS_TIMESTAMPS[symbol] == later_70s


def test_multi_lot_partial_stop_fill_auto_clears_halt_when_flat(tmp_path):
    """Multi-lot stop fill (partial -> full) must clear PARTIAL_EXIT_RECONCILIATION_REQUIRED and resume entries once flat."""
    state_file = tmp_path / "trailing_state_multilot.json"
    mgr = DynamicTrailingStopManager(state_file=state_file)

    symbol = "MU"
    stop_leg_id = "stop_order_mu_001"
    tp_leg_id = "tp_order_mu_001"

    state = TrailingStopState(
        symbol=symbol,
        side="BUY",
        entry_price=730.30,
        peak_price=731.51,
        atr=2.0,
        trail_multiple=1.5,
        stop_price=726.94,
        target_price=738.72,
        qty=5.0,
        entry_qty=5.0,
        active=True,
        order_id=stop_leg_id,
        tp_order_id=None,  # Even when tp_order_id was not populated on state
        signal_id="dt_Candle_MU_001",
        last_updated=time.time(),
        entry_time=time.time() - 60.0,
    )
    mgr.states[symbol] = state
    mgr._save_state()

    bridge = alpaca_bridge.AlpacaBridge(mode="daytrade")
    bridge._connected = True
    bridge._client = MagicMock()
    bridge._schedule_forced_reconciliation = MagicMock()
    bridge._is_daily_loss_halted = MagicMock(return_value=False)

    from alpaca_bridge import PositionTruth
    mock_order = MagicMock()
    mock_order.symbol = symbol
    mock_order.side = "sell"
    role_info = {
        "role": "STOP_LOSS",
        "symbol": symbol,
        "parent_order_id": "parent_mu_001",
        "stop_order_id": stop_leg_id,
        "tp_order_id": tp_leg_id,
        "client_order_id": "dt_Candle_MU_001",
    }

    # Isolate the process-wide entry_lifecycle singleton: pending entries left by
    # earlier tests would (correctly) block halt clearance via Condition 4b.
    from strategies.entry_lifecycle import entry_lifecycle as _el

    with patch.object(bridge, "get_trailing_stop_manager", return_value=mgr), \
         patch.dict(_el._pending, {}, clear=True):
        # Lot 1: 1 share partial fill, 4 shares remaining on broker
        bridge.get_position_truth = MagicMock(
            return_value=PositionTruth(symbol=symbol, qty=4.0, side="LONG", avg_entry_price=730.30, exists=True)
        )
        handled_1 = bridge.on_exit_order_update(
            order_id=stop_leg_id,
            cumulative_filled_qty=1.0,
            average_fill_price=726.94,
            execution_id="exec_mu_lot1",
            status="partially_filled",
            event_name="partial_fill",
            order=mock_order,
            role_info=role_info,
        )
        assert handled_1 is True
        assert mgr.states[symbol].active is True
        assert mgr.states[symbol].stop_reconciliation_required is True
        assert bridge.entry_gate.halted is True
        assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons
        assert bridge._daytrade_suspended is True

        # Lot 2: Final 5/5 fill, 0 shares remaining on broker (flat)
        bridge.get_position_truth = MagicMock(
            return_value=PositionTruth(symbol=symbol, qty=0.0, side="FLAT", avg_entry_price=0.0, exists=False)
        )
        with patch.object(mgr, "reconcile_pending_exits", return_value={symbol: "RECONCILED_STOP_OUT"}):
            handled_2 = bridge.on_exit_order_update(
                order_id=stop_leg_id,
                cumulative_filled_qty=5.0,
                average_fill_price=726.91,
                execution_id="exec_mu_lot2",
                status="filled",
                event_name="fill",
                order=mock_order,
                role_info=role_info,
            )
        assert handled_2 is True
        assert mgr.states[symbol].active is False
        assert mgr.states[symbol].stop_reconciliation_required is False
        assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" not in bridge.entry_gate.reasons
        assert bridge.entry_gate.halted is False
        assert bridge._daytrade_suspended is False

