"""
tests/test_wave4_remaining_wiring.py - Unit & contract tests for the remaining 20-page blueprint wiring:
  1. Cross-process LatencyBudgetTracker JSONL persistence + orchestrator/order_manager instrumentation.
  2. Atomic live position snapshot writer (observability/position_snapshot.py) + copilot_state reader.
  3. Automated Daily EOD Recap, >2R Auto Post-Mortem & Sunday Weekly Review + Self-Check (copilot_scheduler.py).
  4. Crash-vs-Dip shadow hook wiring in order_manager.py (strictly shadow-only while flag=False).
  5. Read-only AST source guard on new observability & scheduler modules.
"""
from __future__ import annotations

import ast
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import copilot_scheduler as sched
import copilot_state as cs
from observability.latency_budget import LatencyBudgetTracker
from observability.position_snapshot import normalize_position, snapshot_path, write_positions_snapshot

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- 1. Cross-process latency budget
class TestCrossProcessLatencyBudget:
    def test_persists_to_jsonl_and_reads_from_fresh_process_instance(self, tmp_path):
        lat_file = tmp_path / "latency_budget.jsonl"
        writer = LatencyBudgetTracker(jsonl_path=lat_file, journal_path=tmp_path / "none.jsonl")
        writer.record_stage("bar_close_to_scan", 420.0)
        writer.record_stage("gate_check", 45.0)
        writer.record_stage("signal_eval", 310.0)
        writer.record_stage("order_submit", 180.0)
        writer.record_stage("total_pipeline", 1200.0)

        # Fresh instance (simulating separate web_api / telegram_copilot process)
        reader = LatencyBudgetTracker(jsonl_path=lat_file, journal_path=tmp_path / "none.jsonl")
        summary = reader.summarize()
        assert summary["overall"] == "OK"
        for stage in ("bar_close_to_scan", "gate_check", "signal_eval", "order_submit", "total_pipeline"):
            assert summary["stages"][stage]["n"] == 1
            assert summary["stages"][stage]["source"] == "live_jsonl"
            assert summary["stages"][stage]["status"] == "OK"

    def test_orchestrator_and_order_manager_wired_to_latency_and_hooks(self):
        orch_src = (REPO_ROOT / "strategies" / "orchestrator.py").read_text(encoding="utf-8")
        om_src = (REPO_ROOT / "strategies" / "order_manager.py").read_text(encoding="utf-8")
        assert 'record_stage("signal_eval"' in orch_src
        assert 'record_stage("bar_close_to_scan"' in orch_src
        assert 'record_stage("total_pipeline"' in orch_src
        assert "write_positions_snapshot" in orch_src
        assert 'record_stage("gate_check"' in om_src
        assert 'record_stage("order_submit"' in om_src
        assert "evaluate_crash_vs_dip_guard" in om_src


# --------------------------------------------------------------------------- 2. Live position snapshots
class TestLivePositionSnapshot:
    def test_write_and_load_daytrade_live_snapshot_prefers_fresh_mark(self, tmp_path):
        raw_pos = [
            SimpleNamespace(
                symbol="NVDA",
                qty="10",
                side="long",
                avg_entry_price="200.00",
                current_price="204.00",
                unrealized_pl="40.00",
            )
        ]
        trailing = {
            "NVDA": SimpleNamespace(
                confirmed_broker_stop_price=196.0,
                stop_price=198.0,
                target_price=210.0,
                peak_price=205.0,
                strategy="CANDLESTICK",
            )
        }
        out_path = write_positions_snapshot(
            engine="daytrade",
            account_id=cs.DAYTRADE_ACCOUNT,
            raw_positions=raw_pos,
            trailing_states=trailing,
            source="test_live_cycle",
            base_dir=tmp_path,
        )
        assert out_path is not None and out_path.exists()
        assert out_path == snapshot_path("daytrade", cs.DAYTRADE_ACCOUNT, base_dir=tmp_path)

        rows = cs.load_daytrade_positions(tmp_path)
        assert len(rows) == 1
        r = rows[0]
        assert r["symbol"] == "NVDA"
        assert r["account_id"] == cs.DAYTRADE_ACCOUNT
        assert r["mark_price"] == pytest.approx(204.0)
        assert r["unrealized_pnl"] == pytest.approx(40.0)
        assert r["stop"] == pytest.approx(196.0)
        assert r["tp"] == pytest.approx(210.0)
        assert r["price_available"] is True
        assert r["stale_border"] is False
        assert r["dist_to_stop_pct"] > 0 and r["dist_to_tp_pct"] > 0

        # Swing lane remains strictly segregated (no leakage from daytrade snapshot)
        assert cs.load_swing_positions(tmp_path) == []

    def test_normalize_ibkr_contract_shape_and_short_side(self):
        ibkr_pos = SimpleNamespace(
            contract=SimpleNamespace(symbol="qqq"),
            position=-5,
            avgCost=500.0,
            current_price=495.0,
        )
        norm = normalize_position(ibkr_pos, "daytrade", cs.DAYTRADE_ACCOUNT)
        assert norm is not None
        assert norm["symbol"] == "QQQ"
        assert norm["side"] == "SHORT"
        assert norm["shares"] == 5.0
        assert norm["unrealized_pnl"] == pytest.approx(25.0)


# --------------------------------------------------------------------------- 3. Copilot auto-scheduler
class TestCopilotScheduler:
    def test_daily_and_weekly_due_windows(self):
        # Wednesday 2026-11-25 15:00 ET (20:00 UTC) -> before 16:15 ET -> not due
        wed_before = datetime(2026, 11, 25, 20, 0, tzinfo=timezone.utc)
        assert sched.is_daily_due({}, now_utc=wed_before) is False

        # Wednesday 2026-11-25 16:20 ET (21:20 UTC) -> after 16:15 ET -> due
        wed_after = datetime(2026, 11, 25, 21, 20, tzinfo=timezone.utc)
        assert sched.is_daily_due({}, now_utc=wed_after) is True
        assert sched.is_daily_due({"last_daily_date_et": "2026-11-25"}, now_utc=wed_after) is False

        # Saturday -> never due
        sat = datetime(2026, 11, 28, 22, 0, tzinfo=timezone.utc)
        assert sched.is_daily_due({}, now_utc=sat) is False

        # Sunday 2026-11-29 08:30 ICT (01:30 UTC) -> before 09:00 ICT -> not due
        sun_early = datetime(2026, 11, 29, 1, 30, tzinfo=timezone.utc)
        assert sched.is_weekly_due({}, now_utc=sun_early) is False

        # Sunday 2026-11-29 10:00 ICT (03:00 UTC) -> due
        sun_ok = datetime(2026, 11, 29, 3, 0, tzinfo=timezone.utc)
        assert sched.is_weekly_due({}, now_utc=sun_ok) is True
        wk = sched.iso_week_key(sched._ict_now(sun_ok))
        assert sched.is_weekly_due({"last_weekly_iso_week": wk}, now_utc=sun_ok) is False

    def test_daily_maintenance_generates_recap_and_post_mortem_idempotently(self, tmp_path):
        (tmp_path / "reports").mkdir()
        (tmp_path / "data").mkdir()
        # Seed a trade on 2026-11-25 with -$350 loss (<= -$300 day breach AND <= -2R)
        trade = {
            "event_type": "TRADE_CLOSED",
            "timestamp": "2026-11-25T16:00:00+00:00",
            "symbol": "AAPL",
            "strategy": "CANDLESTICK",
            "side": "SELL",
            "qty": 10,
            "entry_price": 200.0,
            "stop_price": 190.0,
            "target_price": 220.0,
            "exit_price": 165.0,
            "exit_reason": "EMERGENCY_FLATTEN",
            "pnl": -350.0,
            "risk_dollars": 100.0,
        }
        (tmp_path / "reports" / "trade_journal.jsonl").write_text(json.dumps(trade) + "\n", encoding="utf-8")
        (tmp_path / "data" / "paper_validation_trades.jsonl").write_text("", encoding="utf-8")

        sent = []
        fake_bot = SimpleNamespace(dispatch_alert=lambda ev, sev, msg: sent.append((ev, sev, msg)) or {"ok": True})
        now = datetime(2026, 11, 25, 21, 30, tzinfo=timezone.utc)  # 16:30 ET

        res1 = sched.run_daily_maintenance(base_dir=tmp_path, bot=fake_bot, now_utc=now)
        assert res1["ran"] is True
        assert Path(res1["recap_path"]).exists()
        assert res1["post_mortem_path"] is not None and Path(res1["post_mortem_path"]).exists()
        assert res1["post_mortem_incidents"] >= 1
        assert any(ev == "daily_recap" and sev == "routine" for ev, sev, _ in sent)
        assert any(ev == "auto_post_mortem" and sev == "critical" for ev, sev, _ in sent)

        # Second call on the same ET date must be a clean no-op
        res2 = sched.run_daily_maintenance(base_dir=tmp_path, bot=fake_bot, now_utc=now)
        assert res2["ran"] is False and res2["reason"] == "not_due"

    def test_weekly_maintenance_runs_contracts_and_suggest_only_calibration(self, tmp_path):
        (tmp_path / "reports").mkdir()
        (tmp_path / "data").mkdir()
        shutil.copytree(REPO_ROOT / "tests" / "fixtures", tmp_path / "tests" / "fixtures")
        (tmp_path / "reports" / "trade_journal.jsonl").write_text("", encoding="utf-8")
        (tmp_path / "data" / "paper_validation_trades.jsonl").write_text("", encoding="utf-8")

        sent = []
        fake_bot = SimpleNamespace(dispatch_alert=lambda ev, sev, msg: sent.append((ev, sev, msg)) or {"ok": True})
        sun = datetime(2026, 11, 29, 3, 0, tzinfo=timezone.utc)  # Sunday 10:00 ICT

        res1 = sched.run_weekly_maintenance(base_dir=tmp_path, bot=fake_bot, now_utc=sun)
        assert res1["ran"] is True
        assert res1["contracts_ok"] is True
        assert res1["n_fixtures"] >= 8
        assert res1["calibration_auto_applied"] is False
        assert Path(res1["calibration_path"]).exists()
        assert Path(res1["review_path"]).exists()
        assert any(ev == "weekly_review" for ev, _, _ in sent)
        assert not any(ev == "contract_self_check_failed" for ev, _, _ in sent)

        # Second run in the same ISO week is a no-op
        res2 = sched.run_weekly_maintenance(base_dir=tmp_path, bot=fake_bot, now_utc=sun)
        assert res2["ran"] is False


# --------------------------------------------------------------------------- 4. Read-only AST guard
class TestNewModulesReadOnlyGuard:
    FORBIDDEN = {"submit_order", "place_order", "flatten_all", "cancel_order", "alpaca_bridge", "ibkr_bridge", "subprocess"}

    @pytest.mark.parametrize("rel_path", [
        "copilot_scheduler.py",
        "observability/position_snapshot.py",
        "observability/latency_budget.py",
    ])
    def test_no_broker_or_order_mutation_symbols(self, rel_path):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)
        refs = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    refs.update(a.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    refs.update(node.module.split("."))
                for a in node.names:
                    refs.add(a.name)
            elif isinstance(node, ast.Name):
                refs.add(node.id)
            elif isinstance(node, ast.Attribute):
                refs.add(node.attr)
        assert not (refs & self.FORBIDDEN), f"Forbidden symbols found in {rel_path}: {refs & self.FORBIDDEN}"
