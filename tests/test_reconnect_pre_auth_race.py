"""Offline regression for the REST-before-trade-WebSocket authentication race."""
from unittest import mock

import pytest

from alpaca_bridge import AlpacaBridge, StreamState


@pytest.fixture
def bridge():
    b = AlpacaBridge(mode="daytrade")
    b._connected = True
    b._client = mock.MagicMock()
    b._stream_state = StreamState.RECONNECTING
    b._trade_stream = object()
    b._trade_stream_ready = False
    b._trade_stream_recovery_required = True
    b.entry_gate.halt("TRADE_STREAM_DISCONNECTED")
    return b


def clean_snapshot():
    return {"clean": True, "protect": {"failed": [], "unprotected": []}}


def test_rest_recovery_before_auth_does_not_enter_reconciling(bridge):
    with mock.patch.object(bridge, "reconcile_startup_state", return_value=clean_snapshot()) as reconcile:
        assert bridge._run_post_reconnect_reconciliation() is False
    reconcile.assert_not_called()
    assert bridge.stream_state == StreamState.RECONNECTING
    assert bridge._trade_stream_ready is False
    assert bridge._trade_stream_recovery_required is True
    assert bridge._cache_requires_reconciliation is True
    assert bridge.entry_gate.halted
    assert "BROKER_RECONCILIATION_PENDING" in bridge.entry_gate.reasons
    assert "TRADE_STREAM_DISCONNECTED" in bridge.entry_gate.reasons


def test_positions_restored_before_auth_does_not_steal_recovery(bridge):
    bridge._conn_health.mark_unhealthy("prior REST timeout")
    with mock.patch.object(bridge, "_call_with_retry", return_value=[]), \
         mock.patch.object(bridge, "reconcile_startup_state", return_value=clean_snapshot()) as reconcile:
        assert bridge.ib.positions() == []
    reconcile.assert_not_called()
    assert bridge.stream_state == StreamState.RECONNECTING
    assert not bridge._trade_stream_ready
    assert bridge.entry_gate.halted


def test_ready_flag_without_authenticated_state_cannot_reconcile(bridge):
    bridge._trade_stream_ready = True
    with mock.patch.object(bridge, "reconcile_startup_state", return_value=clean_snapshot()) as reconcile:
        assert bridge._run_post_reconnect_reconciliation() is False
    reconcile.assert_not_called()
    assert bridge.stream_state == StreamState.RECONNECTING
    assert bridge.entry_gate.halted


def test_authenticated_stream_can_reconcile_after_early_rest_deferral(bridge):
    with mock.patch.object(bridge, "reconcile_startup_state", return_value=clean_snapshot()):
        assert bridge._run_post_reconnect_reconciliation() is False
        bridge._trade_stream_ready = True
        bridge._stream_state = StreamState.AUTHENTICATED_UNRECONCILED
        bridge.entry_gate.halt("MANUAL_OPERATOR_HALT")
        assert bridge._run_post_reconnect_reconciliation() is True
    assert bridge.stream_state == StreamState.HEALTHY
    assert bridge._trade_stream_ready
    assert not bridge._trade_stream_recovery_required
    assert bridge.entry_gate.reasons == {"MANUAL_OPERATOR_HALT"}
