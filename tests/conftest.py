"""
tests/conftest.py — Global Test Configuration & Production Audit Isolation.

Guarantees:
1. Production directories (data/, logs/, reports/) and persistent state files
   (order_audit.jsonl, broker_events.jsonl, trade_journal.jsonl, paper_trades.jsonl,
   daily_risk_state.json, order_idempotency_state.json, trailing_state.json,
   trade_gate_decision.jsonl, paper_validation_trades.jsonl, and process locks)
   are strictly isolated during automated pytest runs.
2. An isolated temporary test root is allocated before application test modules
   are executed, re-pointing config.DATA_DIR, config.LOG_DIR, and config.REPORTS_DIR.
3. A strict write-protection guard fails closed with TestIsolationViolationError
   (a BaseException subclass that cannot be swallowed by `except Exception:`)
   if any test or runtime component attempts to write, modify, append, or delete
   files inside real production directories.
4. Concurrent and subprocess isolation: worker-isolated directories support
   xdist, and child processes automatically inherit write protection.
5. All violations are tracked in a session ledger, unconditionally failing
   individual tests in teardown and the entire test run in sessionfinish.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
from typing import Set

import pytest

# Determine the absolute workspace root
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

# Create an isolated temporary test root for this test session / worker
_worker_id = os.environ.get("PYTEST_XDIST_WORKER", "")
_prefix = f"se_test_isolation_{_worker_id}_" if _worker_id else "se_test_isolation_"
_SESSION_TEST_ROOT = Path(tempfile.mkdtemp(prefix=_prefix)).resolve()

os.environ["STOCK_ENGINE_TEST_ROOT"] = str(_SESSION_TEST_ROOT)
os.environ["TEST_RUNNING"] = "1"

# Initialize isolated directories
(_SESSION_TEST_ROOT / "data").mkdir(parents=True, exist_ok=True)
(_SESSION_TEST_ROOT / "data" / "cache").mkdir(parents=True, exist_ok=True)
(_SESSION_TEST_ROOT / "logs").mkdir(parents=True, exist_ok=True)
(_SESSION_TEST_ROOT / "logs" / "incidents").mkdir(parents=True, exist_ok=True)
(_SESSION_TEST_ROOT / "reports").mkdir(parents=True, exist_ok=True)

# Copy static read-only seed data if present in production data
for static_name in ["symbol_universe.csv"]:
    src_file = WORKSPACE_ROOT / "data" / static_name
    if src_file.exists():
        try:
            shutil.copy2(src_file, _SESSION_TEST_ROOT / "data" / static_name)
        except Exception:
            pass

# Import config, initialize the isolated test environment, and install the write guard
import config
from config import TestIsolationViolationError, SESSION_VIOLATIONS

config.init_isolated_test_env(_SESSION_TEST_ROOT)
config.install_production_write_guard()


@pytest.fixture(scope="session")
def test_isolation_root() -> Path:
    """Returns the isolated test root directory for the active test session."""
    return _SESSION_TEST_ROOT


def _cleanup_isolated_runtime_state() -> None:
    """Reset background threads, transient isolated JSON/JSONL files, and in-memory singletons."""
    try:
        from strategies.scanner.premarket_scanner import stop_all_background_scanners
        stop_all_background_scanners()
    except Exception:
        pass
    patterns = (
        "trailing_state*.json*",
        "daily_risk_state*.json*",
        "order_idempotency_state*.json*",
        "swing_risk_management_only*.json*",
        "swing_position_risk*.json*",
        "swing_order_roles*.json*",
        "entry_lifecycle*.json*",
        "entry_intents*.json*",
        "news_fail_counts.json*",
        "risk_state*.json*",
        "latch_state*.json*",
        "trade_journal.jsonl*",
        "paper_trades.jsonl*",
        "trade_gate_decision.jsonl*",
        "order_audit.jsonl*",
        "broker_events.jsonl*",
        "*.lock",
    )
    for sub in ("data", "logs", "reports"):
        base = _SESSION_TEST_ROOT / sub
        if not base.exists():
            continue
        for pat in patterns:
            for p in base.glob(pat):
                try:
                    if p.is_file():
                        p.unlink()
                except Exception:
                    pass


@pytest.fixture(autouse=True)
def enforce_test_isolation_roots(monkeypatch):
    """Autouse fixture ensuring config paths remain pinned to isolated test root."""
    config.init_isolated_test_env(_SESSION_TEST_ROOT)
    os.environ.pop("TRAILING_STOP_DEFAULT_MODE", None)
    os.environ.pop("TRAILING_STOP_DEFAULT_ACCOUNT", None)
    _cleanup_isolated_runtime_state()
    try:
        from strategies.halt_manager import halt_manager
        halt_manager.reset_all()
    except Exception:
        pass
    try:
        from observability import get_latch_state_machine
        get_latch_state_machine().clear_protection_latch("test_isolation_cleanup")
    except Exception:
        pass
    try:
        from strategies.intraday_data import reset_intraday_feed_telemetry
        reset_intraday_feed_telemetry()
    except Exception:
        pass
    try:
        import strategies.trailing_stop as ts_mod
        with ts_mod._managers_lock:
            for m in list(ts_mod._managers_by_key.values()) + list(ts_mod._managers_by_path.values()):
                if hasattr(m, "states"):
                    m.states.clear()
                if hasattr(m, "pending_exits"):
                    m.pending_exits.clear()
            ts_mod._managers_by_key.clear()
            ts_mod._managers_by_path.clear()
        ts_mod.set_default_trailing_context(None, None)
        ts_mod.manager.states.clear()
        if hasattr(ts_mod.manager, "pending_exits"):
            ts_mod.manager.pending_exits.clear()
        ts_mgr = ts_mod.get_trailing_manager()
        ts_mgr.states.clear()
        if hasattr(ts_mgr, "pending_exits"):
            ts_mgr.pending_exits.clear()
        ts_mgr.persistence_healthy = True
        ts_mgr.last_persistence_error = None
        ts_mgr.consecutive_persistence_failures = 0
    except Exception:
        pass
    try:
        from strategies.order_idempotency import idempotency_manager
        with idempotency_manager._lock:
            idempotency_manager.reservations.clear()
            idempotency_manager.is_healthy = True
            idempotency_manager.health_reason = "OK"
    except Exception:
        pass
    try:
        from strategies.entry_lifecycle import entry_lifecycle
        with entry_lifecycle._lock:
            entry_lifecycle._pending.clear()
    except Exception:
        pass
    try:
        from strategies.entry_intent import reset_entry_intent_stores
        reset_entry_intent_stores()
    except Exception:
        pass
    try:
        from strategies.order_manager import reset_session_skip_state
        reset_session_skip_state()
    except Exception:
        pass
    try:
        import strategies.intraday_data as idata_mod
        idata_mod._feed_telemetry["consecutive_timeout_count"] = 0
        idata_mod._feed_telemetry["last_batch_coverage"] = 1.0
        idata_mod._feed_telemetry["last_batch_requested"] = 0
        idata_mod._feed_telemetry["last_batch_received"] = 0
        idata_mod._feed_telemetry["stale_bar_skip_count"] = 0
        idata_mod.reset_sdk_inflight_state()
    except Exception:
        pass
    try:
        import strategies.regime_engine as reg_mod
        reg_mod._last_valid_breadth_cache = None
        reg_mod._last_index_prices.clear()
        reg_mod.clear_soxx_cache()
        reg_mod.reset_factor_hysteresis()
    except Exception:
        pass
    try:
        import strategies.orchestrator as orch_mod
        orch_mod._last_evaluated_5m_bar_str = None
        orch_mod._last_regime_bar_str = None
        orch_mod._skipped_bar_ids.clear()
        orch_mod._active_5m_bar_evaluation = None
        if hasattr(orch_mod, "_regime_state_tracker"):
            orch_mod._regime_state_tracker.reset()
    except Exception:
        pass
    yield
    os.environ.pop("TRAILING_STOP_DEFAULT_MODE", None)
    os.environ.pop("TRAILING_STOP_DEFAULT_ACCOUNT", None)
    _cleanup_isolated_runtime_state()
    try:
        from strategies.halt_manager import halt_manager
        halt_manager.reset_all()
    except Exception:
        pass
    try:
        from observability import get_latch_state_machine
        get_latch_state_machine().clear_protection_latch("test_isolation_cleanup")
    except Exception:
        pass
    try:
        from strategies.intraday_data import reset_intraday_feed_telemetry
        reset_intraday_feed_telemetry()
    except Exception:
        pass
    try:
        import strategies.trailing_stop as ts_mod
        ts_mod.manager.states.clear()
        if hasattr(ts_mod.manager, "pending_exits"):
            ts_mod.manager.pending_exits.clear()
    except Exception:
        pass
    try:
        import strategies.regime_engine as reg_mod
        reg_mod.clear_soxx_cache()
        reg_mod.reset_factor_hysteresis()
    except Exception:
        pass


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """Fail test unconditionally if any unauthorized production write occurred."""
    outcome = yield
    if config.SESSION_VIOLATIONS:
        violations = list(config.SESSION_VIOLATIONS)
        config.SESSION_VIOLATIONS.clear()
        pytest.fail(
            f"TEST ISOLATION VIOLATION: Test '{item.name}' attempted unauthorized "
            f"mutation on protected production path: {violations}"
        )


def pytest_sessionfinish(session, exitstatus):
    """Fail the session if any unhandled production write violations remain recorded."""
    if config.SESSION_VIOLATIONS:
        session.exitstatus = 1
