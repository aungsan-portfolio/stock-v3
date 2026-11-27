"""
Regression tests for fail-closed Daytrade EOD shutdown verification and banner output.
Ensures 'Broker state verified.' is never printed when EOD verification fails or is incomplete.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import main


def test_format_eod_review_banner_clean_verified():
    snapshot = {
        "exit_code": 0,
        "overall_status": "VERIFIED_FLAT_CLEAN",
        "position_status": "VERIFIED_FLAT",
        "order_status": "NO_WORKING_ORDERS",
        "failures": [],
    }
    banner = main.format_eod_review_banner(exit_code=0, snapshot=snapshot, sync_ok=True)
    assert "[SESSION COMPLETE — TERMINAL HELD OPEN FOR MORNING OPERATOR REVIEW]" in banner
    assert "Broker state verified. All logs and decisions are permanently saved." in banner


def test_format_eod_review_banner_never_claims_verified_on_position_and_order_failure():
    snapshot = {
        "exit_code": 3,
        "overall_status": "POSITION_VERIFICATION_FAILED",
        "position_status": "POSITION_VERIFICATION_FAILED",
        "order_status": "ORDER_VERIFICATION_FAILED",
        "failures": ["POSITION_VERIFICATION_FAILED", "ORDER_VERIFICATION_FAILED"],
    }
    banner = main.format_eod_review_banner(exit_code=3, snapshot=snapshot, sync_ok=True)
    assert "Broker state verified" not in banner
    assert "SESSION COMPLETE WITH VERIFICATION WARNING" in banner
    assert "POSITION_VERIFICATION_FAILED" in banner
    assert "ORDER_VERIFICATION_FAILED" in banner
    assert "exit_code=3" in banner


def test_format_eod_review_banner_never_claims_verified_on_order_failure_only():
    snapshot = {
        "exit_code": 4,
        "overall_status": "ORDER_VERIFICATION_FAILED",
        "position_status": "VERIFIED_FLAT",
        "order_status": "ORDER_VERIFICATION_FAILED",
        "failures": ["ORDER_VERIFICATION_FAILED"],
    }
    banner = main.format_eod_review_banner(exit_code=4, snapshot=snapshot, sync_ok=True)
    assert "Broker state verified" not in banner
    assert "ORDER_VERIFICATION_FAILED" in banner


def test_format_eod_review_banner_never_claims_verified_on_non_flat():
    snapshot = {
        "exit_code": 2,
        "overall_status": "VERIFIED_NON_FLAT",
        "position_status": "VERIFIED_NON_FLAT",
        "order_status": "NO_WORKING_ORDERS",
        "failures": ["VERIFIED_NON_FLAT"],
    }
    banner = main.format_eod_review_banner(exit_code=2, snapshot=snapshot, sync_ok=True)
    assert "Broker state verified" not in banner
    assert "VERIFIED_NON_FLAT" in banner


def test_format_eod_review_banner_fail_closed_when_snapshot_missing_or_sync_failed():
    banner_missing = main.format_eod_review_banner(exit_code=0, snapshot=None, sync_ok=True)
    assert "Broker state verified" not in banner_missing
    assert "UNVERIFIED" in banner_missing

    clean_snap = {
        "exit_code": 0,
        "overall_status": "VERIFIED_FLAT_CLEAN",
        "position_status": "VERIFIED_FLAT",
        "order_status": "NO_WORKING_ORDERS",
        "failures": [],
    }
    banner_sync_fail = main.format_eod_review_banner(exit_code=0, snapshot=clean_snap, sync_ok=False)
    assert "Broker state verified" not in banner_sync_fail
    assert "Final trade journal sync failed" in banner_sync_fail


def _run_eod_lifecycle_with_snapshot(monkeypatch, snapshot, *, raise_on_verify=False, is_connected=True):
    """Run _run_daytrade_bot_lifecycle directly into is_postmarket() EOD shutdown with mocked broker."""
    fake_bridge = MagicMock(unsafe=True)
    fake_bridge.connect.return_value = True
    fake_bridge.account_id = "PA3UODIC5JTA"
    fake_bridge.is_connected = is_connected
    fake_bridge.entry_gate = MagicMock(halted=False)
    fake_bridge.get_open_positions.return_value = []
    fake_bridge.get_open_orders.return_value = []
    fake_bridge.reconcile_startup_state.return_value = {"halt_new_entries": False}
    fake_bridge.get_market_clock.return_value = SimpleNamespace(is_open=False)
    fake_bridge.is_daytrade_paper_execution_authorized.return_value = True
    if raise_on_verify:
        fake_bridge.verify_shutdown_positions.side_effect = TimeoutError("broker timeout")
    else:
        fake_bridge.verify_shutdown_positions.return_value = snapshot

    class _StopAfterStandbyWait:
        def __init__(self):
            self._set = False

        def is_set(self):
            return self._set

        def set(self):
            self._set = True

        def wait(self, timeout=None):
            # In the postmarket standby loop, exit immediately on first wait.
            self._set = True
            return True

    import config
    import preflight
    import strategies.execution_health as exec_health
    import strategies.intraday_data as idata
    import strategies.order_manager as order_mgr
    import strategies.session as session_mod
    import strategies.shadow_stream_manager as shadow_mod
    import strategies.watchdog as watchdog_mod

    monkeypatch.setattr(config, "EXPECTED_PAPER_ACCOUNT_ID", "PA3UODIC5JTA", raising=False)
    monkeypatch.setattr(config, "USE_DYNAMIC_SCANNER", False, raising=False)
    monkeypatch.setattr("alpaca_bridge.AlpacaBridge", lambda *a, **kw: fake_bridge)
    monkeypatch.setattr(idata, "get_feed_provenance", lambda: {"actual_feed": "iex", "feed_capability": "basic", "subscription_tier": "FREE"})
    monkeypatch.setattr(
        preflight,
        "run_preflight_audit",
        lambda **kw: SimpleNamespace(decision=preflight.PreflightDecision.GO, status="GO", hold_reason=""),
    )
    monkeypatch.setattr(preflight, "print_preflight_scorecard", lambda *a, **kw: None)
    monkeypatch.setattr(order_mgr, "reap_expired_entry_orders", lambda **kw: [])
    monkeypatch.setattr(
        exec_health,
        "get_execution_health",
        lambda **kw: SimpleNamespace(allows_new_entries=True, status=SimpleNamespace(value="HEALTHY"), summary="OK", broker_latency_ms=10.0),
    )
    monkeypatch.setattr(session_mod, "is_market_day", lambda *a, **kw: True)
    monkeypatch.setattr(session_mod, "is_market_open", lambda *a, **kw: False)
    monkeypatch.setattr(session_mod, "is_postmarket", lambda *a, **kw: True)
    monkeypatch.setattr(session_mod, "session_status", lambda *a, **kw: "POSTMARKET")
    monkeypatch.setattr(watchdog_mod, "get_eod_watchdog", lambda: MagicMock())
    monkeypatch.setattr(order_mgr, "EntryOrderReaper", lambda **kw: MagicMock())
    monkeypatch.setattr(shadow_mod, "get_shadow_stream_manager", lambda: MagicMock())

    with patch("threading.Event", _StopAfterStandbyWait):
        return main._run_daytrade_bot_lifecycle(SimpleNamespace())


def test_daytrade_eod_lifecycle_does_not_print_verified_when_verification_fails(monkeypatch, capsys):
    failed_snapshot = {
        "overall_status": "POSITION_VERIFICATION_FAILED",
        "position_status": "POSITION_VERIFICATION_FAILED",
        "order_status": "ORDER_VERIFICATION_FAILED",
        "failures": ["POSITION_VERIFICATION_FAILED", "ORDER_VERIFICATION_FAILED"],
        "exit_code": 3,
    }
    rc = _run_eod_lifecycle_with_snapshot(monkeypatch, failed_snapshot)
    out = capsys.readouterr().out
    assert rc == 3
    assert "Broker state verified" not in out
    assert "SESSION COMPLETE WITH VERIFICATION WARNING" in out
    assert "POSITION_VERIFICATION_FAILED" in out


def test_daytrade_eod_lifecycle_fail_closed_when_verify_raises_and_disconnected(monkeypatch, capsys):
    rc = _run_eod_lifecycle_with_snapshot(monkeypatch, None, raise_on_verify=True, is_connected=False)
    out = capsys.readouterr().out
    assert rc == 3
    assert "Broker state verified" not in out
    assert "UNVERIFIED" in out


def test_daytrade_eod_lifecycle_prints_verified_when_clean(monkeypatch, capsys):
    clean_snapshot = {
        "overall_status": "VERIFIED_FLAT_CLEAN",
        "position_status": "VERIFIED_FLAT",
        "order_status": "NO_WORKING_ORDERS",
        "failures": [],
        "exit_code": 0,
    }
    rc = _run_eod_lifecycle_with_snapshot(monkeypatch, clean_snapshot)
    out = capsys.readouterr().out
    assert rc == 0
    assert "Broker state verified. All logs and decisions are permanently saved." in out
