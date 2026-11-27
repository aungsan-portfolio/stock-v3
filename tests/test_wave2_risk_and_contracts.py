"""Wave 2 tests: risk fixes (portfolio streak bug, daily-loss-room cap, shadow flags), data contracts, latency budget."""
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

import config
import data_contracts as dc
from observability.latency_budget import LatencyBudgetTracker
from strategies import intraday_risk as ir
from strategies.position_sizer import apply_daily_loss_room_cap

NOW = datetime(2026, 11, 25, 15, 0, tzinfo=timezone.utc)


def _loss(sym, minutes_ago, pnl=-10.0, i=0):
    return {"symbol": sym, "realized_pnl": pnl, "closed_at": NOW - timedelta(minutes=minutes_ago), "entry_order_id": f"o{i}"}


def _check(trades, **over):
    kwargs = dict(equity=100000.0, current_pnl=0.0, trades_today=0, open_positions=0,
                  day_trades_last_5_days=0, risk_dollars=10.0, symbol="XOM", check_flatten=False)
    kwargs.update(over)
    with patch("strategies.intraday_risk.get_today_closed_trades", return_value=trades), \
         patch("strategies.intraday_risk.check_soxx_tech_long_gate", return_value=(True, "ok")):
        return ir.pre_trade_check(**kwargs)


# ------------------------------------------------------------------ portfolio streak bug fix
def test_portfolio_consecutive_loss_guard_runs_even_when_symbol_passed():
    trades = [_loss(f"S{i}", 300 - i, i=i) for i in range(10)]  # 10 losses on 10 different symbols
    with patch.object(config, "ENABLE_PORTFOLIO_CONSECUTIVE_LOSS_GUARD", True), \
         patch.object(config, "MAX_CONSECUTIVE_LOSSES", 10):
        msg = _check(trades)
    assert msg.startswith("Consecutive loss limit reached (10/10)")


def test_portfolio_guard_flag_off_does_not_block():
    trades = [_loss(f"S{i}", 300 - i, i=i) for i in range(10)]
    with patch.object(config, "ENABLE_PORTFOLIO_CONSECUTIVE_LOSS_GUARD", False), \
         patch.object(config, "ENABLE_STREAK_COOLDOWN", False):
        assert _check(trades) == ""


def test_clean_pre_trade_check_still_passes():
    assert _check([]) == ""


# ------------------------------------------------------------------ streak cooldown (shadow by default)
def test_streak_cooldown_enforced_when_flag_on():
    trades = [_loss("AAA", 8, i=1), _loss("BBB", 5, i=2)]
    with patch("strategies.intraday_risk.get_today_closed_trades", return_value=trades), \
         patch.object(config, "ENABLE_STREAK_COOLDOWN", True), \
         patch.object(config, "STREAK_COOLDOWN_LOSSES", 2), patch.object(config, "STREAK_COOLDOWN_MINUTES", 30):
        blocked, reason = ir.evaluate_streak_cooldown(now=NOW)
    assert blocked is True and "cooldown active" in reason and "2 consecutive" in reason


def test_streak_cooldown_is_shadow_only_by_default():
    trades = [_loss("AAA", 8, i=1), _loss("BBB", 5, i=2)]
    with patch("strategies.intraday_risk.get_today_closed_trades", return_value=trades), \
         patch.object(config, "ENABLE_STREAK_COOLDOWN", False):
        blocked, reason = ir.evaluate_streak_cooldown(now=NOW)
    assert blocked is False and reason.startswith("SHADOW_WOULD_COOLDOWN")


def test_streak_cooldown_expired_or_broken_by_win():
    old = [_loss("AAA", 90, i=1), _loss("BBB", 60, i=2)]
    won = [_loss("AAA", 20, i=1), _loss("BBB", 10, pnl=25.0, i=2)]
    with patch.object(config, "ENABLE_STREAK_COOLDOWN", True):
        with patch("strategies.intraday_risk.get_today_closed_trades", return_value=old):
            assert ir.evaluate_streak_cooldown(now=NOW) == (False, "")
        with patch("strategies.intraday_risk.get_today_closed_trades", return_value=won):
            assert ir.evaluate_streak_cooldown(now=NOW) == (False, "")


# ------------------------------------------------------------------ daily loss room cap
@pytest.fixture
def limits():
    with patch.object(config, "MAX_DAILY_LOSS_DAYTRADE", 300.0), patch.object(config, "MAX_DAILY_LOSS_PCT", 3.0), \
         patch.object(config, "ENABLE_DAILY_LOSS_ROOM_CAP", True):
        yield


def test_room_math(limits):
    assert ir.compute_remaining_daily_loss_room(0.0, 100000.0) == 300.0
    assert ir.compute_remaining_daily_loss_room(-260.0, 100000.0) == pytest.approx(40.0)
    assert ir.compute_remaining_daily_loss_room(-400.0, 100000.0) == 0.0
    assert ir.compute_remaining_daily_loss_room(50.0, 100000.0) == 300.0     # winning day: full room
    assert ir.compute_remaining_daily_loss_room(None, 100000.0) is None
    assert ir.compute_remaining_daily_loss_room(-10.0, 5000.0) == pytest.approx(140.0)  # 3% of 5k = 150 governs


def test_cap_reduces_shares_to_remaining_room(limits):
    assert apply_daily_loss_room_cap(50, 2.0, -260.0, 100000.0) == (20, pytest.approx(40.0))


def test_cap_blocks_when_room_below_one_share(limits):
    shares, room = apply_daily_loss_room_cap(50, 2.0, -299.0, 100000.0)
    assert shares == 0 and room == pytest.approx(1.0)


def test_cap_noop_on_winning_day_and_when_disabled_or_unknown(limits):
    assert apply_daily_loss_room_cap(50, 2.0, 50.0, 100000.0) == (50, 300.0)
    assert apply_daily_loss_room_cap(50, 2.0, None, 100000.0) == (50, None)
    assert apply_daily_loss_room_cap(50, 0.0, -100.0, 100000.0) == (50, None)
    assert apply_daily_loss_room_cap(50, float("nan"), -100.0, 100000.0) == (50, None)
    with patch.object(config, "ENABLE_DAILY_LOSS_ROOM_CAP", False):
        assert apply_daily_loss_room_cap(50, 2.0, -299.0, 100000.0) == (50, None)


def test_order_manager_is_wired_to_cap():
    src = Path("strategies/order_manager.py").read_text(encoding="utf-8")
    assert "apply_daily_loss_room_cap" in src and "Daily Loss Room Cap" in src


# ------------------------------------------------------------------ crash-vs-dip
def test_crash_vs_dip_shadow_then_enforced():
    with patch.object(config, "ENABLE_CRASH_VS_DIP_GUARD", False):
        ok, mult, why = ir.evaluate_crash_vs_dip_guard(90.0, 100.0)
        assert ok is True and mult == 1.0 and why.startswith("SHADOW_CRASH_VETO")
    with patch.object(config, "ENABLE_CRASH_VS_DIP_GUARD", True), patch.object(config, "CRASH_VS_DIP_MAX_DROP_PCT", 3.5), \
         patch.object(config, "OVEREXTENSION_SIZE_MULT", 0.75):
        ok, mult, why = ir.evaluate_crash_vs_dip_guard(90.0, 100.0)
        assert ok is False and mult == 0.0 and "crash, not a dip" in why
        ok, mult, why = ir.evaluate_crash_vs_dip_guard(99.5, 100.0, pct_from_low=4.0)
        assert ok is True and mult == 0.75 and "Overextension" in why
        assert ir.evaluate_crash_vs_dip_guard(99.5, 100.0) == (True, 1.0, "OK")


# ------------------------------------------------------------------ data contracts
def test_all_fixtures_satisfy_contracts():
    res = dc.validate_fixtures_dir()
    assert res["n_fixtures"] >= 8 and res["all_ok"], res


@pytest.mark.parametrize("mutate", [
    lambda p: p.pop("bid_price"),
    lambda p: p.update(bid_price=float("nan")),
    lambda p: p.update(bid_price=float("inf")),
    lambda p: p.update(bid_price=None),
    lambda p: p.update(bid_price=True),
    lambda p: p.update(symbol=""),
])
def test_contract_fails_closed(mutate):
    payload = json.loads(Path("tests/fixtures/alpaca_quote.json").read_text(encoding="utf-8"))
    assert dc.validate_payload("alpaca_quote", payload).ok is True
    mutate(payload)
    assert dc.validate_payload("alpaca_quote", payload).ok is False


def test_contract_edge_cases(tmp_path):
    assert dc.validate_payload("nope", {}).ok is False
    assert dc.validate_payload("alpaca_quote", []).ok is False
    assert dc.validate_payload("alpaca_account", {"status": "ACTIVE", "equity": "abc", "last_equity": "1", "cash": "1", "buying_power": "1"}).ok is False
    assert dc.validate_fixtures_dir(tmp_path)["all_ok"] is False
    (tmp_path / "alpaca_quote.json").write_text("{not json", encoding="utf-8")
    assert dc.validate_fixtures_dir(tmp_path)["all_ok"] is False


# ------------------------------------------------------------------ latency budget
def test_latency_budget_ok_degraded_and_no_data(tmp_path):
    t = LatencyBudgetTracker(journal_path=tmp_path / "missing.jsonl")
    for _ in range(5):
        t.record_stage("gate_check", 100.0)
        t.record_stage("order_submit", 2000.0)   # > 1.5 x 1000ms target
    t.record_stage("gate_check", float("nan"))   # ignored
    t.record_stage("gate_check", -5)             # ignored
    s = t.summarize()
    assert s["stages"]["gate_check"]["status"] == "OK" and s["stages"]["gate_check"]["n"] == 5
    assert s["stages"]["order_submit"]["status"] == "DEGRADED"
    assert s["stages"]["signal_eval"]["status"] == "NO_DATA"
    assert s["overall"] == "DEGRADED" and "order_submit" in s["degraded_stages"]


def test_latency_budget_falls_back_to_journal_history(tmp_path):
    j = tmp_path / "journal.jsonl"
    j.write_text("\n".join(json.dumps({"event_type": "FILL", "fill_latency_ms": v}) for v in (800, 1200, 1000)) + "\n", encoding="utf-8")
    s = LatencyBudgetTracker(journal_path=j).summarize()
    fc = s["stages"]["fill_confirm"]
    assert fc["n"] == 3 and fc["source"] == "journal_history" and fc["status"] == "OK"
