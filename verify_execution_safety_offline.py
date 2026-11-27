"""Dependency-free executable broker-mock checks on actual uploaded HEAD 4252826 source.

Usage (Windows CMD or PowerShell, from repository root):
    python verify_execution_safety_offline.py

No Alpaca SDK, credentials, bot startup, external network, or order submissions.
Compiles only selected source functions from AST, injecting fake broker/lifecycle.
NOT an end-to-end integration test.
"""
import ast
from datetime import datetime
import logging
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
import unittest

ROOT = Path(__file__).resolve().parent


def extract_function(path, function, parent_class=None, namespace=None):
    src = (ROOT / path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=path)
    scope = tree.body
    if parent_class:
        scope = next(node.body for node in scope if isinstance(node, ast.ClassDef) and node.name == parent_class)
    node = next(node for node in scope if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function)
    out = ast.Module(body=[node], type_ignores=[])
    context = {"Optional": Optional, "List": List, "Dict": Dict, "Any": Any,
               "time": time, "threading": threading, "math": math, "datetime": datetime,
               "logger": logging.getLogger("offline-check")}
    context.update(namespace or {})
    exec(compile(out, str(ROOT / path), "exec"), context)
    return context[function]


class _State:
    WORKING = "working"
    TTL_EXPIRED = "ttl_expired"
    CANCEL_REQUESTED = "cancel_requested"
    RECONCILING = "reconciling"


class _Idempotency:
    def __init__(self):
        self.releases = []

    def release(self, symbol, side, reason):
        self.releases.append((symbol, side, reason))


class _Lifecycle:
    def __init__(self, entry):
        self.entry = entry
        self.halts = []
        self.finalized = []
        self.states = []

    def get_expired_entries(self, **kwargs):
        return [self.entry]

    def compare_and_swap_state(self, **kwargs):
        self.states.append((_State.TTL_EXPIRED, kwargs))
        return True

    def update_state(self, pid, state):
        self.states.append((state, pid))
        return True

    def _halt_entries(self, bridge, reason):
        self.halts.append(reason)

    def get_pending_entry(self, pid):
        return self.entry

    def finalize_entry(self, pid, reason):
        self.finalized.append((pid, reason))


class _Broker:
    def __init__(self, *, pre_fill=0, post_fill=0, post_status="canceled",
                 pos_qty=0, child_status="canceled", child_fill=0,
                 pre_status="new", unknown=False, changed=False):
        self.pre_fill = pre_fill
        self.post_fill = post_fill
        self.post_status = post_status
        self.pos_qty = pos_qty
        self.child_status = child_status
        self.child_fill = child_fill
        self.pre_status = pre_status
        self.unknown = unknown
        self.changed = changed
        self.reads = 0
        self.cancels = []
        self.schedules = []

    def get_order_truth(self, pid):
        self.reads += 1
        if self.unknown:
            return None
        if self.reads == 1:
            status, filled = self.pre_status, self.pre_fill
        else:
            status, filled = self.post_status, self.post_fill
        if self.changed and self.reads == 3:
            filled = 3
        return SimpleNamespace(id="parent-nvda", symbol="NVDA", side="BUY",
                               status=status, qty=13.0, filled_qty=filled,
                               is_terminal=status in {"filled", "canceled", "expired"})

    def cancel_order(self, pid):
        self.cancels.append(pid)
        return SimpleNamespace(success=True)

    def get_position_truth(self, symbol):
        return SimpleNamespace(symbol=symbol, qty=self.pos_qty)

    def get_order_snapshot(self, cid):
        return {"id": cid, "symbol": "NVDA", "status": self.child_status,
                "qty": 13.0, "filled_qty": self.child_fill}

    def _schedule_forced_reconciliation(self, **kwargs):
        self.schedules.append(kwargs)


def _entry():
    return SimpleNamespace(parent_order_id="parent-nvda", symbol="NVDA",
                           signal=SimpleNamespace(side="BUY"), submitted_at=1.0,
                           expires_at=2.0, cumulative_filled_qty=0.0,
                           stop_order_id="stop-nvda", target_order_id="tp-nvda")


class ReaperSafety(unittest.TestCase):
    def setUp(self):
        self.entry = _entry()
        self.life = _Lifecycle(self.entry)
        self.idem = _Idempotency()
        self.contexts = {}
        self.reaper = extract_function(
            "strategies/order_manager.py", "reap_expired_entry_orders",
            namespace={"EntryLifecycleState": _State,
                       "entry_lifecycle": self.life,
                       "idempotency_manager": self.idem,
                       "send_discord_alert": lambda *_args: None,
                       "_pending_order_contexts_lock": threading.RLock(),
                       "_pending_order_contexts": self.contexts},
        )

    def check_hold(self, broker):
        events = self.reaper(broker, lifecycle=self.life)
        self.assertEqual(events[0]["status"], "RECONCILIATION_REQUIRED")
        self.assertEqual(self.idem.releases, [])
        self.assertEqual(self.life.finalized, [])
        self.assertTrue(self.life.halts)
        self.assertTrue(broker.schedules)

    def test_parent_partially_filled_before_cancel(self):
        b = _Broker(pre_fill=5)
        self.check_hold(b)
        self.assertFalse(b.cancels)

    def test_local_fill_before_cancel(self):
        self.entry.cumulative_filled_qty = 5
        b = _Broker()
        self.check_hold(b)
        self.assertFalse(b.cancels)

    def test_late_fill_during_cancel(self):
        b = _Broker(post_fill=5)
        self.check_hold(b)
        self.assertEqual(b.cancels, ["parent-nvda"])

    def test_order_pending_cancel_not_terminal(self):
        self.check_hold(_Broker(post_status="pending_cancel"))

    def test_held_stop_leg_blocks_release(self):
        self.check_hold(_Broker(child_status="held"))

    def test_child_leg_filled_blocks_release(self):
        self.check_hold(_Broker(child_fill=1))

    def test_nonflat_position_blocks_release(self):
        self.check_hold(_Broker(pos_qty=5))

    def test_broker_unavailable_never_cancels(self):
        b = _Broker(unknown=True)
        self.check_hold(b)
        self.assertFalse(b.cancels)

    def test_late_fill_between_reads(self):
        self.check_hold(_Broker(changed=True))

    def test_verified_unfilled_terminal_flat_and_children_terminal(self):
        b = _Broker()
        events = self.reaper(b, lifecycle=self.life)
        self.assertEqual(events[0]["status"], "CANCELED_UNFILLED_VERIFIED")
        self.assertEqual(len(self.idem.releases), 1)
        self.assertEqual(len(self.life.finalized), 1)
        self.assertEqual(b.cancels, ["parent-nvda"])
        self.assertFalse(self.life.halts)


class TerminalAndExitSafety(unittest.TestCase):
    def test_terminal_event_preserves_tracking(self):
        method = extract_function("strategies/entry_lifecycle.py", "on_parent_terminal",
                                  parent_class="EntryOrderLifecycle")
        entry = _entry()
        entry.cumulative_filled_qty = 5
        life = SimpleNamespace(_order_id=lambda x: x, _lock=threading.RLock(),
                               _pending={entry.parent_order_id: entry},
                               _halt_entries=lambda _bridge, msg: None)
        broker = SimpleNamespace(_schedule_forced_reconciliation=lambda **kw: None)
        method(life, "parent-nvda", "canceled", bridge=broker)
        self.assertIs(life._pending.get("parent-nvda"), entry)

    def run_exit(self, *, qty, order_side="sell", order_id="stop-nvda", role="STOP"):
        method = extract_function("alpaca_bridge.py", "on_exit_order_update",
                                  parent_class="AlpacaBridge")
        state = SimpleNamespace(active=True, symbol="NVDA", side="BUY", order_id="stop-nvda",
                                tp_order_id="tp-nvda", last_stop_order_id=None)
        manager = SimpleNamespace(_lock=threading.RLock(), states={"NVDA": state},
                                  record_count=0, recon_count=0)
        def record(_state, **kwargs):
            manager.record_count += 1
            state.active = False
        def reconcile(**kwargs):
            manager.recon_count += 1
        manager._record_pending_exit = record
        manager.reconcile_pending_exits = reconcile
        halt = SimpleNamespace(reasons=[], halt=lambda x: halt.reasons.append(x))
        scheduled = []
        bridge = SimpleNamespace(
            get_trailing_stop_manager=lambda: manager,
            get_position_truth=lambda s: SimpleNamespace(qty=qty),
            entry_gate=halt,
            _cache_requires_reconciliation=False,
            _daytrade_suspended=False,
            _schedule_forced_reconciliation=lambda **kw: scheduled.append(kw),
        )
        out = method(bridge, order_id=order_id, cumulative_filled_qty=5,
                     average_fill_price=100, status="partially_filled", event_name="partial_fill",
                     order=SimpleNamespace(symbol="NVDA", side=order_side),
                     role_info={"role": role})
        return out, state, manager, halt, scheduled

    def test_partial_exit_keeps_trailing_active(self):
        out, state, mgr, halt, schedule = self.run_exit(qty=8)
        self.assertTrue(out)
        self.assertTrue(state.active)
        self.assertEqual(mgr.record_count, 0)
        self.assertTrue(halt.reasons)
        self.assertTrue(schedule)

    def test_complete_exit_marks_pending_after_flat_truth(self):
        out, state, mgr, halt, schedule = self.run_exit(qty=0)
        self.assertTrue(out)
        self.assertFalse(state.active)
        self.assertEqual(mgr.record_count, 1)
        self.assertEqual(mgr.recon_count, 1)

    def test_wrong_side_fill_latches_and_leaves_state(self):
        out, state, mgr, halt, schedule = self.run_exit(qty=0, order_side="buy")
        self.assertFalse(out)
        self.assertTrue(state.active)
        self.assertEqual(mgr.record_count, 0)
        self.assertTrue(halt.reasons)

    def test_unowned_exit_fill_latches(self):
        out, state, mgr, halt, schedule = self.run_exit(qty=0, order_id="foreign-stop")
        self.assertFalse(out)
        self.assertTrue(state.active)
        self.assertEqual(mgr.record_count, 0)
        self.assertTrue(halt.reasons)


if __name__ == "__main__":
    unittest.main(verbosity=2)
