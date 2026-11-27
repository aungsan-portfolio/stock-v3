"""
Swing RISK_MANAGEMENT_ONLY safety gate — isolated regression tests.

Covers the 2026-11-13 incident: a PROVEN FALSE HALT auto-clear plus
reconnect/recovery clears dropped the entry gate to halted=False and let a
new Swing BUY (AAPL x23) through despite a risk-management-only restart.

The persistent RISK_MANAGEMENT_ONLY restriction must survive all of these
while still permitting protective exits and broker reconciliation reads.
"""
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from alpaca_bridge import AlpacaBridge, EntryGateMock


@pytest.fixture
def risk_env():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        acct_id = "PA_TEST_RISK_ONLY_001"
        bridge = AlpacaBridge(mode="swing", dry_run=True)
        bridge._account_id = acct_id
        bridge._risk_state_dir = str(tmp_path)
        gate = bridge.entry_gate
        gate.halt_dir = tmp_path
        yield bridge, gate, tmp_path, acct_id


def risk_only_file(tmp_path, acct_id):
    return tmp_path / f"swing_risk_management_only_{acct_id}.json"


def test_1_false_halt_corrected_still_blocked(risk_env):
    """False daily-loss halt corrected -> new BUY still blocked by risk-only."""
    bridge, gate, tmp_path, acct_id = risk_env
    from strategies.session import now_eastern
    session_date = str(now_eastern().date())

    gate.enable_risk_management_only(acct_id, operator_note="test1")
    gate.halt("DAILY_LOSS_LIMIT")
    halt_file = tmp_path / f"swing_daily_loss_halt_{acct_id}.json"
    halt_file.write_text(json.dumps({
        "account_id": acct_id,
        "session_date_et": session_date,
        "daily_pnl": "-310.00",
        "daily_loss_limit": "300.00",
        "baseline_equity": "100607.73",
        "halted": True,
        "reason": "DAILY_LOSS_LIMIT",
        "created_at_utc": "2026-10-15T08:00:00+00:00",
    }), encoding="utf-8")
    stale_state = {
        "account_id": acct_id, "date": session_date,
        "start_of_day_equity": 100607.73, "status": "PROVISIONAL",
        "suspended": False,
        "provenance": {"source": "broker_last_equity", "status": "PROVISIONAL",
                       "settlement_confirmed": False},
    }
    mock_acct = MagicMock(account_number=acct_id, last_equity="99745.55", equity="99600.62")
    bridge._restore_session_baseline(mock_acct, stale_state, session_date, acct_id)

    assert not halt_file.exists()  # false halt math still corrected
    assert gate.is_risk_management_only()
    assert gate.halted
    blocked, reason = gate.entry_blocked("AAPL", 8000.0, None, price=357.0)
    assert blocked and "RISK_MANAGEMENT_ONLY" in reason
    assert gate.risk_sized_qty("AAPL", None, 357.0, 23) == 0


def test_2_clean_reconciliation_still_blocked(risk_env):
    """Clean broker reconciliation (recovery clear) -> new BUY still blocked."""
    bridge, gate, tmp_path, acct_id = risk_env
    gate.enable_risk_management_only(acct_id, operator_note="test2")
    gate.halt("BROKER_RECONCILIATION_PENDING")
    gate.halt("OFF_MARKET_STANDBY")
    bridge._clear_recovery_halts()
    assert gate.is_risk_management_only()
    assert gate.halted
    assert "BROKER_RECONCILIATION_PENDING" not in gate.reasons
    blocked, reason = gate.entry_blocked("NVDA", 5000.0, None, price=160.0)
    assert blocked and "RISK_MANAGEMENT_ONLY" in reason


def test_3_reconnect_still_blocked(risk_env):
    """WebSocket reconnect recovery -> new BUY still blocked."""
    bridge, gate, tmp_path, acct_id = risk_env
    gate.enable_risk_management_only(acct_id, operator_note="test3")
    gate.halt("TRADE_STREAM_DISCONNECTED")
    gate.halt("STREAM_RECOVERY_REQUIRED")
    bridge._clear_recovery_halts()
    assert gate.is_risk_management_only()
    blocked, _ = gate.entry_blocked("QQQ", 9000.0, None, price=677.0)
    assert blocked


def test_4_repeated_scan_still_blocked(risk_env):
    """Repeated 30-minute scans -> every evaluation stays blocked."""
    bridge, gate, tmp_path, acct_id = risk_env
    gate.enable_risk_management_only(acct_id, operator_note="test4")
    for _ in range(3):
        bridge._restore_risk_management_only_if_needed(acct_id)
        blocked, reason = gate.entry_blocked("AMD", 5000.0, None, price=522.0)
        assert blocked and "RISK_MANAGEMENT_ONLY" in reason
        assert gate.risk_sized_qty("AMD", None, 522.0, 10) == 0


def test_5_protective_exits_and_recon_still_permitted(risk_env):
    """Risk-only blocks entries but reconciliation reads still work."""
    bridge, gate, tmp_path, acct_id = risk_env
    from strategies.session import now_eastern
    session_date = str(now_eastern().date())
    gate.enable_risk_management_only(acct_id, operator_note="test5")
    # No halt file: reconciliation read path stays open (exits/recon unaffected).
    halted, _ = gate.check_daily_loss_halt_state(acct_id, session_date)
    assert halted  # halted due to risk-only in-memory reason, not a halt file
    assert gate.is_risk_management_only()
    # Gate exposes no exit-blocking state: only the entry reason is set.
    assert gate.reasons == {EntryGateMock.RISK_MANAGEMENT_ONLY}


def test_6_restart_persists_restriction(risk_env):
    """Process restart: fresh gate/bridge restore the restriction from disk."""
    bridge, gate, tmp_path, acct_id = risk_env
    gate.enable_risk_management_only(acct_id, operator_note="test6")
    assert risk_only_file(tmp_path, acct_id).exists()

    fresh_bridge = AlpacaBridge(mode="swing", dry_run=True)
    fresh_bridge._account_id = acct_id
    fresh_bridge._risk_state_dir = str(tmp_path)
    fresh_gate = fresh_bridge.entry_gate
    fresh_gate.halt_dir = tmp_path
    assert not fresh_gate.halted  # fresh process starts unhalted
    fresh_bridge._restore_risk_management_only_if_needed(acct_id)
    assert fresh_gate.is_risk_management_only()
    assert fresh_gate.halted
    blocked, reason = fresh_gate.entry_blocked("BAC", 9000.0, None, price=50.0)
    assert blocked and "RISK_MANAGEMENT_ONLY" in reason


def test_7_only_explicit_auth_disables(risk_env):
    """Only disable_risk_management_only(operator_auth=...) can lift it."""
    bridge, gate, tmp_path, acct_id = risk_env
    gate.enable_risk_management_only(acct_id, operator_note="test7")
    assert gate.disable_risk_management_only(acct_id) is False
    assert gate.disable_risk_management_only(acct_id, operator_auth="") is False
    gate.clear(EntryGateMock.RISK_MANAGEMENT_ONLY)  # generic clear refused
    assert gate.is_risk_management_only()
    gate.resume()  # resume-all must preserve risk-only
    assert gate.is_risk_management_only()
    assert gate.disable_risk_management_only(acct_id, operator_auth="operator-go-20261114") is True
    assert not gate.is_risk_management_only()
    assert not risk_only_file(tmp_path, acct_id).exists()
    assert not gate.halted
    # With risk-only lifted, any residual block must NOT cite RISK_MANAGEMENT_ONLY
    # (an unconnected test bridge may still fail closed on the daily-loss check).
    blocked, reason = gate.entry_blocked("AAPL", 8000.0, None, price=357.0)
    assert "RISK_MANAGEMENT_ONLY" not in str(reason)


def test_8_same_day_verified_baseline_restart_restores_risk_only(risk_env):
    """Same-day restart with matching VERIFIED baseline still restores RISK_MANAGEMENT_ONLY."""
    _, gate, tmp_path, acct_id = risk_env
    from strategies.session import now_eastern
    session_date = str(now_eastern().date())

    gate.enable_risk_management_only(acct_id, operator_note="test8")

    fresh_bridge = AlpacaBridge(mode="swing", dry_run=True)
    fresh_bridge._account_id = acct_id
    fresh_bridge._risk_state_dir = str(tmp_path)
    fresh_bridge.entry_gate.halt_dir = tmp_path
    assert not fresh_bridge.entry_gate.halted

    same_day_state = {
        "account_id": acct_id,
        "date": session_date,
        "start_of_day_equity": 98577.55,
        "status": "VERIFIED",
        "suspended": False,
        "provenance": {"source": "broker_last_equity", "status": "VERIFIED", "settlement_confirmed": True},
    }
    mock_acct = MagicMock(account_number=acct_id, last_equity="98577.55", equity="98527.32")
    fresh_bridge._restore_session_baseline(mock_acct, same_day_state, session_date, acct_id)

    assert fresh_bridge.entry_gate.is_risk_management_only() is True
    assert fresh_bridge.entry_gate.halted is True


def test_9_session_rollover_unlinks_old_daily_loss_halt_but_preserves_risk_only(risk_env):
    """Session rollover unlinks yesterday's daily loss halt but preserves RISK_MANAGEMENT_ONLY."""
    bridge, gate, tmp_path, acct_id = risk_env
    gate.enable_risk_management_only(acct_id, operator_note="test9")
    gate.halt("DAILY_LOSS_LIMIT")

    halt_file = tmp_path / f"swing_daily_loss_halt_{acct_id}.json"
    halt_file.write_text(json.dumps({
        "account_id": acct_id,
        "session_date_et": "2026-11-13",
        "daily_pnl": "-350.00",
        "daily_loss_limit": "300.00",
        "baseline_equity": "98535.76",
        "halted": True,
        "reason": "DAILY_LOSS_LIMIT",
    }), encoding="utf-8")

    mock_acct = MagicMock(account_number=acct_id, last_equity="98577.55", equity="98577.55")
    bridge._reconcile_daily_loss_halt_if_needed(acct_id, "2026-11-16", mock_acct, 98577.55)

    assert not halt_file.exists()
    assert "DAILY_LOSS_LIMIT" not in gate.reasons
    assert gate.is_risk_management_only() is True
    assert gate.halted is True


def test_10_rotation_and_reconcile_startup_state_reassert_risk_only_from_disk(risk_env):
    """reconcile_startup_state & rotation re-assert RISK_MANAGEMENT_ONLY even if memory started clear."""
    from types import SimpleNamespace
    _, gate, tmp_path, acct_id = risk_env
    gate.enable_risk_management_only(acct_id, operator_note="test10")

    fresh = AlpacaBridge(mode="swing", dry_run=True)
    fresh._account_id = acct_id
    fresh._risk_state_dir = str(tmp_path)
    fresh.entry_gate.halt_dir = tmp_path
    fresh._connected = True
    fresh._client = MagicMock()
    fresh.positions_plain = MagicMock(return_value=[])
    fresh.working_orders_plain = MagicMock(return_value=[])
    assert fresh.entry_gate.halted is False

    rec = fresh.reconcile_startup_state(manage_stream_state=False, allow_policy_side_effects=False)
    assert rec["clean"] is True
    assert rec["halt_new_entries"] is True
    assert fresh.entry_gate.is_risk_management_only() is True

    # Reset in-memory reasons and confirm rotation still ratchets stops then halts on disk latch
    fresh.entry_gate.reasons.clear()
    fresh.entry_gate._sync_state()
    fresh.rotator = MagicMock()
    fresh.rotator._ratchet_stops.return_value = []
    fresh._client.get_all_positions.return_value = [MagicMock(symbol="BAC", qty="195")]
    fresh._close_position = MagicMock()
    fresh.place_bracket_order = MagicMock()
    sig = [SimpleNamespace(symbol="NVDA", action="BUY", confidence=0.80)]
    fresh._evaluate_and_execute_rotation(sig)
    fresh.rotator._ratchet_stops.assert_called_once()
    assert fresh.entry_gate.is_risk_management_only() is True
    fresh._close_position.assert_not_called()
    fresh.place_bracket_order.assert_not_called()


def test_11_restore_risk_only_honors_enabled_flag_and_fails_closed_on_corrupt_json(risk_env):
    """Explicit enabled=false does not halt; corrupt JSON fails closed."""
    _, gate, tmp_path, acct_id = risk_env
    rfile = risk_only_file(tmp_path, acct_id)

    rfile.write_text(json.dumps({"reason": "RISK_MANAGEMENT_ONLY", "enabled": False}), encoding="utf-8")
    assert gate.restore_risk_management_only(acct_id) is False
    assert gate.is_risk_management_only() is False

    rfile.write_text("{corrupt json", encoding="utf-8")
    assert gate.restore_risk_management_only(acct_id) is True
    assert gate.is_risk_management_only() is True
