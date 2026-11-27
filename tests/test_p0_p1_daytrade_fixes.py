"""
Unit and regression tests for:
- Task 1 (P0): Partial-exit gate recovery (`PARTIAL_EXIT_RECONCILIATION_REQUIRED`)
- Task 2 (P1): Complete `TRADE_CLOSED` journal lifecycle (including reproduction of the
  7 missing November closed trades: AVGO, BAC, ORCL, QQQ, UBER, SPY on 2026-11-02, and NFLX on 2026-11-03)
"""

import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import alpaca_bridge
from alpaca_bridge import PositionTruth, StreamState
from strategies.entry_lifecycle import entry_lifecycle
from strategies.trade_journal import (
    log_trade,
    read_journal,
    reconcile_closed_trades_from_broker_orders,
)
from strategies.trailing_stop import DynamicTrailingStopManager, TrailingStopState


# ---------------------------------------------------------------------------
# Task 1 (P0): Partial-Exit Gate Recovery Tests
# ---------------------------------------------------------------------------

def _make_daytrade_bridge_with_mgr(tmp_path, symbol="MU"):
    state_file = tmp_path / f"trailing_{symbol.lower()}.json"
    mgr = DynamicTrailingStopManager(state_file=state_file)
    bridge = alpaca_bridge.AlpacaBridge(mode="daytrade")
    bridge._connected = True
    bridge._client = MagicMock()
    bridge._schedule_forced_reconciliation = MagicMock()
    bridge._is_daily_loss_halted = MagicMock(return_value=False)
    bridge.working_orders_plain = MagicMock(return_value=[])
    return bridge, mgr


def test_p0_partial_exit_blocks_until_all_six_conditions_satisfied(tmp_path):
    """
    Verify PARTIAL_EXIT_RECONCILIATION_REQUIRED is NOT cleared while any of the 6 safety
    conditions fails, and IS cleared idempotently once all 6 conditions hold.
    """
    symbol = "MU"
    stop_id = "stop_mu_101"
    bridge, mgr = _make_daytrade_bridge_with_mgr(tmp_path, symbol=symbol)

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
        order_id=stop_id,
        signal_id="sig_mu_101",
        last_updated=time.time(),
        entry_time=time.time() - 120.0,
    )
    mgr.states[symbol] = state
    mgr._save_state()

    mock_order = SimpleNamespace(symbol=symbol, side="sell")
    role_info = {
        "role": "STOP_LOSS",
        "symbol": symbol,
        "parent_order_id": "entry_mu_101",
        "stop_order_id": stop_id,
        "client_order_id": "se3-MU-B-cand-20261109-101",
    }

    with patch.object(bridge, "get_trailing_stop_manager", return_value=mgr):
        # 1. Partial fill: 2 of 5 shares filled, 3 shares remaining on broker
        bridge.get_position_truth = MagicMock(
            return_value=PositionTruth(symbol=symbol, qty=3.0, side="LONG", avg_entry_price=730.30, exists=True)
        )
        bridge.on_exit_order_update(
            order_id=stop_id,
            cumulative_filled_qty=2.0,
            average_fill_price=726.94,
            execution_id="exec_1",
            status="partially_filled",
            event_name="partial_fill",
            order=mock_order,
            role_info=role_info,
        )
        assert bridge.entry_gate.halted is True
        assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons
        assert bridge._daytrade_suspended is True

        # Calling _clear_partial_exit_halt_if_resolved while position is still 3 shares must return False
        assert bridge._clear_partial_exit_halt_if_resolved(ts_mgr=mgr) is False
        assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons

        # 2. Final fill arrives, broker is flat, but suppose pending_exits has NOT reconciled yet
        bridge.get_position_truth = MagicMock(
            return_value=PositionTruth(symbol=symbol, qty=0.0, side="FLAT", avg_entry_price=0.0, exists=False)
        )
        with patch.object(mgr, "reconcile_pending_exits", return_value={symbol: "FLAT_PENDING_EXIT_RECONCILIATION"}):
            bridge.on_exit_order_update(
                order_id=stop_id,
                cumulative_filled_qty=5.0,
                average_fill_price=726.91,
                execution_id="exec_2",
                status="filled",
                event_name="fill",
                order=mock_order,
                role_info=role_info,
            )
        # Because pending_exits is still unresolved, gate MUST remain halted!
        assert bridge.entry_gate.halted is True
        assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons
        assert bridge._daytrade_suspended is True

        # 3. Suppose exit is reconciled, but an orphan working order remains for MU
        bridge.working_orders_plain = MagicMock(return_value=[SimpleNamespace(id="orphan_tp", symbol=symbol)])
        assert bridge._clear_partial_exit_halt_if_resolved(
            ts_mgr=mgr, reconciled_results={symbol: "RECONCILED_STOP_OUT"}
        ) is False
        assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons

        # 4. Orphan working order cleared, but stream state is DEGRADED
        bridge.working_orders_plain = MagicMock(return_value=[])
        bridge._stream_state = StreamState.DEGRADED
        assert bridge._clear_partial_exit_halt_if_resolved(
            ts_mgr=mgr, reconciled_results={symbol: "RECONCILED_STOP_OUT"}
        ) is False
        assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons

        # 5. Stream healthy, but entry_lifecycle has a RECONCILING reservation
        bridge._stream_state = StreamState.HEALTHY
        with entry_lifecycle._lock:
            entry_lifecycle._pending.clear()
            entry_lifecycle._pending["stuck_entry_1"] = SimpleNamespace(
                parent_order_id="stuck_entry_1",
                symbol=symbol,
                state="RECONCILING",
            )
        assert bridge._clear_partial_exit_halt_if_resolved(
            ts_mgr=mgr, reconciled_results={symbol: "RECONCILED_STOP_OUT"}
        ) is False
        assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" in bridge.entry_gate.reasons

        # 6. Clear entry_lifecycle -> all 6 conditions now satisfied!
        with entry_lifecycle._lock:
            entry_lifecycle._pending.clear()
        assert bridge._clear_partial_exit_halt_if_resolved(
            ts_mgr=mgr, reconciled_results={symbol: "RECONCILED_STOP_OUT"}
        ) is True
        assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" not in bridge.entry_gate.reasons
        assert bridge.entry_gate.halted is False
        assert bridge._daytrade_suspended is False

        # Idempotent repeat call
        assert bridge._clear_partial_exit_halt_if_resolved(ts_mgr=mgr) is True
        assert bridge.entry_gate.halted is False
        assert bridge._daytrade_suspended is False


def test_p0_preserves_unrelated_halts_when_clearing_partial_exit(tmp_path):
    """
    Verify clearing PARTIAL_EXIT_RECONCILIATION_REQUIRED preserves unrelated halt reasons
    and keeps _daytrade_suspended=True until the unrelated halt is also cleared.
    """
    symbol = "AAPL"
    bridge, mgr = _make_daytrade_bridge_with_mgr(tmp_path, symbol=symbol)
    bridge.get_position_truth = MagicMock(
        return_value=PositionTruth(symbol=symbol, qty=0.0, side="FLAT", avg_entry_price=0.0, exists=False)
    )
    bridge._partial_exit_halted_symbols = {symbol}
    bridge.entry_gate.halt("PARTIAL_EXIT_RECONCILIATION_REQUIRED")
    bridge.entry_gate.halt("BROKER_DESYNC_HALT")
    bridge._daytrade_suspended = True

    res = bridge._clear_partial_exit_halt_if_resolved(ts_mgr=mgr)
    assert res is True
    assert "PARTIAL_EXIT_RECONCILIATION_REQUIRED" not in bridge.entry_gate.reasons
    assert "BROKER_DESYNC_HALT" in bridge.entry_gate.reasons
    assert bridge.entry_gate.halted is True
    assert bridge._daytrade_suspended is True


def test_p0_out_of_order_and_duplicate_partial_fills_and_startup_recovery(tmp_path):
    """
    Verify out-of-order / duplicate fill callbacks and startup reconciliation (`reconcile_startup_state`)
    record pending exit with full `entry_qty` and clear PARTIAL_EXIT_RECONCILIATION_REQUIRED.
    """
    symbol = "NVDA"
    stop_id = "stop_nvda_202"
    bridge, mgr = _make_daytrade_bridge_with_mgr(tmp_path, symbol=symbol)
    journal_path = tmp_path / "journal_nvda.jsonl"

    entry_ts = time.time() - 300.0
    state = TrailingStopState(
        symbol=symbol,
        side="BUY",
        entry_price=140.00,
        peak_price=141.00,
        atr=1.5,
        trail_multiple=1.5,
        stop_price=138.50,
        target_price=143.00,
        qty=2.0,        # reduced by an earlier partial update
        entry_qty=10.0, # original full entry quantity
        active=True,
        order_id=stop_id,
        signal_id="sig_nvda_202",
        strategy="CANDLESTICK",
        last_updated=time.time(),
        entry_time=entry_ts,
    )
    mgr.states[symbol] = state
    mgr._save_state()

    # Simulate partial exit halt prior to restart/reconciliation
    bridge._partial_exit_halted_symbols = {symbol}
    bridge.entry_gate.halt("PARTIAL_EXIT_RECONCILIATION_REQUIRED")
    bridge._daytrade_suspended = True
    bridge.get_position_truth = MagicMock(
        return_value=PositionTruth(symbol=symbol, qty=0.0, side="FLAT", avg_entry_price=0.0, exists=False)
    )
    bridge.get_order_snapshot = MagicMock(
        return_value=SimpleNamespace(
            id=stop_id,
            symbol=symbol,
            side="sell",
            status="filled",
            filled_qty="10",
            filled_avg_price="138.50",
            order_type="stop",
            client_order_id="se3-NVDA-S-stop-202",
            filled_at=entry_ts + 60.0,
        )
    )

    with patch("config.DAYTRADE_TRADE_JOURNAL_FILE", journal_path):
        # Out-of-order callback passing cumulative_filled_qty=2.0 when broker is already flat (10 shares total)
        mgr._record_pending_exit(state, qty_closed=2.0)
        ep_item = next(iter(mgr.pending_exits.values()))
        assert ep_item["qty"] == 10.0  # Must preserve full entry_qty (10.0), not partial 2.0

        rec_res = mgr.reconcile_pending_exits(bridge=bridge)
        assert rec_res.get(symbol) == "RECONCILED_STOP_OUT"
        assert len(mgr.pending_exits) == 0

        cleared = bridge._clear_partial_exit_halt_if_resolved(ts_mgr=mgr, reconciled_results=rec_res)
        assert cleared is True
        assert bridge.entry_gate.halted is False
        assert bridge._daytrade_suspended is False

        j_recs = read_journal(journal_path)
        closed_recs = [r for r in j_recs if r.get("event_type") == "TRADE_CLOSED"]
        assert len(closed_recs) == 1
        assert closed_recs[0]["symbol"] == symbol
        assert closed_recs[0]["qty"] == 10
        assert closed_recs[0]["pnl"] == -15.0


# ---------------------------------------------------------------------------
# Task 2 (P1): Complete Journal Lifecycle & 7 Missing November Closed Trades
# ---------------------------------------------------------------------------

def _build_november_broker_orders():
    """
    Construct the exact 14 November closed production trades from PA3UODIC5JTA
    (7 STOP_OUT trades + 7 previously missing non-stop trades: AVGO, BAC, ORCL, QQQ,
    UBER, SPY on 2026-11-02, and NFLX on 2026-11-03) plus a 1-share val_* trade.
    """
    return [
        # --- 7 Previously Missing Non-Stop Production Trades ---
        # 1. AVGO (2026-11-02): Short 5 @ 329.02 -> TAKE_PROFIT BUY limit 5 @ 326.678 (+$11.71)
        {
            "id": "b8643d44-f258-407f-9f7f-fd085a012ecd",
            "client_order_id": "se3-AVGO-S-cand-20261102-22d7efc5868944ab",
            "symbol": "AVGO",
            "side": "sell",
            "type": "limit",
            "order_class": "bracket",
            "status": "filled",
            "filled_qty": "5",
            "filled_avg_price": "329.02",
            "filled_at": "2026-11-02T14:40:12Z",
            "legs": [
                {
                    "id": "5e65f412-b760-4129-8f00-b462859de80c",
                    "client_order_id": "",
                    "symbol": "AVGO",
                    "side": "buy",
                    "type": "limit",
                    "status": "filled",
                    "filled_qty": "5",
                    "filled_avg_price": "326.678",
                    "filled_at": "2026-11-02T14:52:19Z",
                },
                {
                    "id": "avgo-stop-leg",
                    "client_order_id": "",
                    "symbol": "AVGO",
                    "side": "buy",
                    "type": "stop",
                    "stop_price": "330.50",
                    "status": "canceled",
                    "filled_qty": "0",
                },
            ],
        },
        # 2. BAC (2026-11-02): Short 38 @ 50.06 -> MARKET_EXIT BUY market 38 @ 50.06 ($0.00)
        {
            "id": "5e06f498-6141-4d0e-980a-80b7a1277196",
            "client_order_id": "se3-BAC-S-cand-20261102-0f3d48cb8d348498",
            "symbol": "BAC",
            "side": "sell",
            "type": "limit",
            "order_class": "bracket",
            "status": "filled",
            "filled_qty": "38",
            "filled_avg_price": "50.06",
            "filled_at": "2026-11-02T14:41:05Z",
        },
        {
            "id": "6f74a20c-c172-4523-8f1f-3f26755a6994",
            "client_order_id": "close_bac_time_exit",
            "symbol": "BAC",
            "side": "buy",
            "type": "market",
            "status": "filled",
            "filled_qty": "38",
            "filled_avg_price": "50.06",
            "filled_at": "2026-11-02T15:10:11Z",
        },
        # 3. ORCL (2026-11-02): Short 15 @ 121.61 -> MARKET_EXIT BUY market 15 @ 121.322 (+$4.32)
        {
            "id": "d5cfdba0-2c02-4386-a012-8bfc3c72e212",
            "client_order_id": "se3-ORCL-S-cand-20261102-0622e418c94c061b",
            "symbol": "ORCL",
            "side": "sell",
            "type": "limit",
            "order_class": "bracket",
            "status": "filled",
            "filled_qty": "15",
            "filled_avg_price": "121.61",
            "filled_at": "2026-11-02T15:02:00Z",
        },
        {
            "id": "bc57e2c7-ea0d-4ab2-ba6c-2c10c46523a3",
            "client_order_id": "close_orcl_time_exit",
            "symbol": "ORCL",
            "side": "buy",
            "type": "market",
            "status": "filled",
            "filled_qty": "15",
            "filled_avg_price": "121.322",
            "filled_at": "2026-11-02T15:30:00Z",
        },
        # 4. QQQ (2026-11-02): Short 2 @ 690.215 -> TAKE_PROFIT BUY limit 2 @ 687.40 (+$5.63)
        {
            "id": "cea2794d-1c59-460e-898d-d40faac63e03",
            "client_order_id": "se3-QQQ-S-cand-20261102-1f9ce18236cd7acb",
            "symbol": "QQQ",
            "side": "sell",
            "type": "limit",
            "order_class": "bracket",
            "status": "filled",
            "filled_qty": "2",
            "filled_avg_price": "690.215",
            "filled_at": "2026-11-02T15:15:00Z",
            "legs": [
                {
                    "id": "a0ac5b2a-60ca-4b12-81fa-4b09b8b76c6e",
                    "client_order_id": "",
                    "symbol": "QQQ",
                    "side": "buy",
                    "type": "limit",
                    "status": "filled",
                    "filled_qty": "2",
                    "filled_avg_price": "687.40",
                    "filled_at": "2026-11-02T15:42:00Z",
                }
            ],
        },
        # 5. UBER (2026-11-02): Short 29 @ 67.07 -> TAKE_PROFIT BUY limit 29 @ 66.72 (+$10.15)
        {
            "id": "18594c1f-549f-4fe0-9fd7-33ebc4fd0c9c",
            "client_order_id": "se3-UBER-S-cand-20261102-e2cb5a728146ddc3",
            "symbol": "UBER",
            "side": "sell",
            "type": "limit",
            "order_class": "bracket",
            "status": "filled",
            "filled_qty": "29",
            "filled_avg_price": "67.07",
            "filled_at": "2026-11-02T16:00:00Z",
            "legs": [
                {
                    "id": "4f195d0d-2d66-4fe2-bdfb-5097209bee63",
                    "client_order_id": "",
                    "symbol": "UBER",
                    "side": "buy",
                    "type": "limit",
                    "status": "filled",
                    "filled_qty": "29",
                    "filled_avg_price": "66.72",
                    "filled_at": "2026-11-02T16:18:00Z",
                }
            ],
        },
        # 6. SPY (2026-11-02): Short 1 @ 758.04 -> EOD_FLATTEN BUY market 1 @ 751.72 at 20:58:08Z (+$6.32)
        {
            "id": "5336ec5f-6dce-4dd6-b551-5b0599dae0a9",
            "client_order_id": "se3-SPY-S-cand-20261102-03340b5f35fe96e9",
            "symbol": "SPY",
            "side": "sell",
            "type": "limit",
            "order_class": "bracket",
            "status": "filled",
            "filled_qty": "1",
            "filled_avg_price": "758.04",
            "filled_at": "2026-11-02T19:30:00Z",
        },
        {
            "id": "96247c30-505b-4898-a100-a1ab8ad74696",
            "client_order_id": "",
            "symbol": "SPY",
            "side": "buy",
            "type": "market",
            "status": "filled",
            "filled_qty": "1",
            "filled_avg_price": "751.72",
            "filled_at": "2026-11-02T20:58:08Z",
        },
        # 7. NFLX (2026-11-03): Long 63 @ 63.01 -> MARKET_EXIT SELL market 63 @ 62.95 (-$3.78)
        {
            "id": "a31f84e9-814e-4b2e-b548-ed5becd6ddc4",
            "client_order_id": "se3-NFLX-B-cand-20261103-a42a1a54c2c06511",
            "symbol": "NFLX",
            "side": "buy",
            "type": "limit",
            "order_class": "bracket",
            "status": "filled",
            "filled_qty": "63",
            "filled_avg_price": "63.01",
            "filled_at": "2026-11-03T15:10:00Z",
        },
        {
            "id": "f0ff749f-b7a6-456a-8b33-89bc34480fcb",
            "client_order_id": "",
            "symbol": "NFLX",
            "side": "sell",
            "type": "market",
            "status": "filled",
            "filled_qty": "63",
            "filled_avg_price": "62.95",
            "filled_at": "2026-11-03T15:40:00Z",
        },
        # --- 7 STOP_OUT Production Trades ---
        {
            "id": "entry-pltr",
            "client_order_id": "dt_Candle_PLTR_1",
            "symbol": "PLTR",
            "side": "buy",
            "type": "limit",
            "status": "filled",
            "filled_qty": "10",
            "filled_avg_price": "100.00",
            "filled_at": "2026-11-04T15:00:00Z",
            "legs": [
                {
                    "id": "stop-pltr",
                    "symbol": "PLTR",
                    "side": "sell",
                    "type": "stop",
                    "status": "filled",
                    "filled_qty": "10",
                    "filled_avg_price": "99.00",
                    "filled_at": "2026-11-04T15:12:00Z",
                }
            ],
        },
        {
            "id": "entry-hd",
            "client_order_id": "dt_Candle_HD_1",
            "symbol": "HD",
            "side": "buy",
            "type": "limit",
            "status": "filled",
            "filled_qty": "5",
            "filled_avg_price": "400.00",
            "filled_at": "2026-11-04T16:00:00Z",
            "legs": [
                {
                    "id": "stop-hd",
                    "symbol": "HD",
                    "side": "sell",
                    "type": "stop",
                    "status": "filled",
                    "filled_qty": "5",
                    "filled_avg_price": "398.00",
                    "filled_at": "2026-11-04T16:15:00Z",
                }
            ],
        },
        {
            "id": "entry-qqq-2",
            "client_order_id": "dt_Candle_QQQ_2",
            "symbol": "QQQ",
            "side": "buy",
            "type": "limit",
            "status": "filled",
            "filled_qty": "4",
            "filled_avg_price": "700.00",
            "filled_at": "2026-11-05T15:00:00Z",
            "legs": [
                {
                    "id": "stop-qqq-2",
                    "symbol": "QQQ",
                    "side": "sell",
                    "type": "stop",
                    "status": "filled",
                    "filled_qty": "4",
                    "filled_avg_price": "698.00",
                    "filled_at": "2026-11-05T15:20:00Z",
                }
            ],
        },
        {
            "id": "entry-orcl-2",
            "client_order_id": "dt_Candle_ORCL_2",
            "symbol": "ORCL",
            "side": "buy",
            "type": "limit",
            "status": "filled",
            "filled_qty": "10",
            "filled_avg_price": "125.00",
            "filled_at": "2026-11-06T15:00:00Z",
            "legs": [
                {
                    "id": "stop-orcl-2",
                    "symbol": "ORCL",
                    "side": "sell",
                    "type": "stop",
                    "status": "filled",
                    "filled_qty": "10",
                    "filled_avg_price": "124.00",
                    "filled_at": "2026-11-06T15:20:00Z",
                }
            ],
        },
        {
            "id": "entry-nvda-2",
            "client_order_id": "dt_Candle_NVDA_2",
            "symbol": "NVDA",
            "side": "buy",
            "type": "limit",
            "status": "filled",
            "filled_qty": "8",
            "filled_avg_price": "200.00",
            "filled_at": "2026-11-07T15:00:00Z",
            "legs": [
                {
                    "id": "stop-nvda-2",
                    "symbol": "NVDA",
                    "side": "sell",
                    "type": "stop",
                    "status": "filled",
                    "filled_qty": "8",
                    "filled_avg_price": "198.50",
                    "filled_at": "2026-11-07T15:20:00Z",
                }
            ],
        },
        {
            "id": "entry-bac-2",
            "client_order_id": "dt_Candle_BAC_2",
            "symbol": "BAC",
            "side": "buy",
            "type": "limit",
            "status": "filled",
            "filled_qty": "20",
            "filled_avg_price": "51.00",
            "filled_at": "2026-11-08T15:00:00Z",
            "legs": [
                {
                    "id": "stop-bac-2",
                    "symbol": "BAC",
                    "side": "sell",
                    "type": "stop",
                    "status": "filled",
                    "filled_qty": "20",
                    "filled_avg_price": "50.50",
                    "filled_at": "2026-11-08T15:20:00Z",
                }
            ],
        },
        {
            "id": "entry-mu-nov9",
            "client_order_id": "dt_Candle_MU_20261109",
            "symbol": "MU",
            "side": "buy",
            "type": "limit",
            "status": "filled",
            "filled_qty": "5",
            "filled_avg_price": "730.298",
            "filled_at": "2026-11-09T18:50:34Z",
            "legs": [
                {
                    "id": "stop-mu-nov9",
                    "symbol": "MU",
                    "side": "sell",
                    "type": "stop",
                    "status": "filled",
                    "filled_qty": "5",
                    "filled_avg_price": "726.91",
                    "filled_at": "2026-11-09T19:16:36Z",
                }
            ],
        },
        # --- Validation 1-Share Trade (Must be excluded from production TRADE_CLOSED) ---
        {
            "id": "val-entry-1",
            "client_order_id": "val_AAPL_001",
            "symbol": "AAPL",
            "side": "buy",
            "type": "market",
            "status": "filled",
            "filled_qty": "1",
            "filled_avg_price": "220.00",
            "filled_at": "2026-11-09T15:00:00Z",
            "legs": [
                {
                    "id": "val-exit-1",
                    "client_order_id": "val_AAPL_001_tp",
                    "symbol": "AAPL",
                    "side": "sell",
                    "type": "limit",
                    "status": "filled",
                    "filled_qty": "1",
                    "filled_avg_price": "221.00",
                    "filled_at": "2026-11-09T15:05:00Z",
                }
            ],
        },
    ]


def test_p1_reproduces_and_fixes_all_7_missing_november_closed_trades(tmp_path):
    """
    Offline reproduction test verifying that all 14 closed November production trades
    (7 STOP_OUT + 7 previously missing: AVGO, BAC, ORCL, QQQ, UBER, SPY, NFLX)
    produce exactly 14 TRADE_CLOSED records with accurate realized P&L and exit_reason,
    excluding val_* orders and preventing duplicate FIFO fragments on replay.
    """
    journal_path = tmp_path / "trade_journal.jsonl"
    orders = _build_november_broker_orders()

    # Pre-seed ENTRY records for the 7 missing trades with their signal_ids
    entry_seeds = [
        ("AVGO", "SELL", 5, 329.02, "b8643d44-f258-407f-9f7f-fd085a012ecd", "f642fdf237dd44e78aef1b65030ad4db"),
        ("BAC", "SELL", 38, 50.06, "5e06f498-6141-4d0e-980a-80b7a1277196", "d6d7bcf761ab4c34b26fecf8132d7126"),
        ("ORCL", "SELL", 15, 121.61, "d5cfdba0-2c02-4386-a012-8bfc3c72e212", "2d608f3a31b14991b51c34dc2ec3a29b"),
        ("QQQ", "SELL", 2, 690.215, "cea2794d-1c59-460e-898d-d40faac63e03", "23f29a1a5ad54635a092344ab384ed6f"),
        ("UBER", "SELL", 29, 67.07, "18594c1f-549f-4fe0-9fd7-33ebc4fd0c9c", "d2f75b44868f46ea8c6f9f188c2768fb"),
        ("SPY", "SELL", 1, 758.04, "5336ec5f-6dce-4dd6-b551-5b0599dae0a9", "1eb25f6cc1db43c995ed5d06e39d84d9"),
        ("NFLX", "BUY", 63, 63.01, "a31f84e9-814e-4b2e-b548-ed5becd6ddc4", "7375e84399704869849c95226f91901d"),
    ]
    for sym, side, qty, px, oid, sig in entry_seeds:
        log_trade(
            symbol=sym,
            side=side,
            qty=qty,
            entry_price=px,
            stop_price=px * 1.01 if side == "SELL" else px * 0.99,
            target_price=px * 0.98 if side == "SELL" else px * 1.02,
            event_type="ENTRY",
            order_id=oid,
            signal_id=sig,
            strategy="CANDLESTICK",
            idempotency_key=f"entry_{oid}",
            journal_file=journal_path,
        )

    # First reconciliation pass: all 14 closed production trades must be written
    written_1 = reconcile_closed_trades_from_broker_orders(orders, journal_file=journal_path)
    assert len(written_1) == 14

    all_closed = [r for r in read_journal(journal_path) if r.get("event_type") == "TRADE_CLOSED"]
    assert len(all_closed) == 14

    # Verify the 7 previously missing November trades by entry order_id
    by_entry_oid = {r.get("order_id"): r for r in all_closed}

    avgo = by_entry_oid["b8643d44-f258-407f-9f7f-fd085a012ecd"]
    assert avgo["symbol"] == "AVGO"
    assert avgo["exit_reason"] == "TAKE_PROFIT"
    assert avgo["qty"] == 5
    assert avgo["pnl"] == 11.71
    assert avgo["signal_id"] == "f642fdf237dd44e78aef1b65030ad4db"

    bac = by_entry_oid["5e06f498-6141-4d0e-980a-80b7a1277196"]
    assert bac["symbol"] == "BAC"
    assert bac["exit_reason"] == "MARKET_EXIT"
    assert bac["qty"] == 38
    assert bac["pnl"] == 0.0

    orcl = by_entry_oid["d5cfdba0-2c02-4386-a012-8bfc3c72e212"]
    assert orcl["symbol"] == "ORCL"
    assert orcl["exit_reason"] == "MARKET_EXIT"
    assert orcl["qty"] == 15
    assert orcl["pnl"] == 4.32

    qqq = by_entry_oid["cea2794d-1c59-460e-898d-d40faac63e03"]
    assert qqq["symbol"] == "QQQ"
    assert qqq["exit_reason"] == "TAKE_PROFIT"
    assert qqq["qty"] == 2
    assert qqq["pnl"] == 5.63

    uber = by_entry_oid["18594c1f-549f-4fe0-9fd7-33ebc4fd0c9c"]
    assert uber["symbol"] == "UBER"
    assert uber["exit_reason"] == "TAKE_PROFIT"
    assert uber["qty"] == 29
    assert uber["pnl"] == 10.15

    spy = by_entry_oid["5336ec5f-6dce-4dd6-b551-5b0599dae0a9"]
    assert spy["symbol"] == "SPY"
    assert spy["exit_reason"] == "EOD_FLATTEN"
    assert spy["qty"] == 1
    assert spy["pnl"] == 6.32

    nflx = by_entry_oid["a31f84e9-814e-4b2e-b548-ed5becd6ddc4"]
    assert nflx["symbol"] == "NFLX"
    assert nflx["exit_reason"] == "MARKET_EXIT"
    assert nflx["qty"] == 63
    assert nflx["pnl"] == -3.78

    # Verify validation trade was excluded
    assert "val-entry-1" not in by_entry_oid

    # Second reconciliation pass (replay idempotency): 0 new records written, still 14 total
    written_2 = reconcile_closed_trades_from_broker_orders(orders, journal_file=journal_path)
    assert len(written_2) == 0
    all_closed_after = [r for r in read_journal(journal_path) if r.get("event_type") == "TRADE_CLOSED"]
    assert len(all_closed_after) == 14
