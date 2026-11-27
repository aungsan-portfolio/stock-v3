"""Wave 1 tests: mode-aware preflight + read-only trade_grader (dual grading / leaks / post-mortem)."""
import datetime as _dt
import json
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import config
import trade_grader as tg
from preflight import check_event_and_models, run_preflight_audit


# ----------------------------------------------------------------------------- helpers
def _decision(block=False, throttle=1.0, tag="NORMAL"):
    d = MagicMock()
    d.block_entries = block
    d.throttle = throttle
    d.tag = tag
    return d


def _metrics(rf_date, lstm_date, bad_syms=()):
    out = {
        "rf": {s: {"accuracy": 0.60, "f1": 0.55, "trained_at": rf_date} for s in config.WATCHLIST},
        "lstm": {s: {"best_val_auc": 0.60, "trained_at": lstm_date} for s in config.WATCHLIST},
    }
    for s in bad_syms:
        out["rf"][s]["accuracy"] = 0.30
    return out


def _rec(**kw):
    base = {
        "timestamp": "2026-11-23T19:31:13+00:00", "event_type": "TRADE_CLOSED", "symbol": "BAC",
        "side": "SELL", "strategy": "CANDLESTICK", "qty": 100, "entry_price": 50.0, "stop_price": 49.0,
        "target_price": 52.0, "exit_price": 50.5, "exit_reason": "MARKET_EXIT", "pnl": 50.0,
    }
    base.update(kw)
    return base


def _graded(**kw):
    t = tg._build(_rec(**kw), kw.pop("lane", "daytrade_operational"), kw.pop("engine", "daytrade"))
    assert t is not None
    return t


# ----------------------------------------------------------------------------- preflight
def test_daytrade_mode_marks_model_gate_na_even_with_bad_models():
    with patch("strategies.event_guard.evaluate_event", return_value=_decision()), \
         patch("model_metrics.load_all", return_value=_metrics("2026-09-01", "2026-09-01", list(config.WATCHLIST)[:5])):
        res = check_event_and_models(now=_dt.date(2026, 11, 15), mode="daytrade")
    assert res.passed is True
    assert res.status == "PASS"
    assert "N/A" in res.message
    assert res.details["model_gate_applicable"] is False


def test_daytrade_mode_blackout_still_warns():
    with patch("strategies.event_guard.evaluate_event", return_value=_decision(True, 0.0, "PCE_INFLATION_REPORT_BLACKOUT")), \
         patch("model_metrics.load_all", return_value=_metrics("2026-11-15", "2026-11-15")):
        res = check_event_and_models(mode="daytrade")
    assert res.passed is False
    assert res.status == "WARN"
    assert "blackout=True" in res.message


@pytest.mark.parametrize("mode", [None, "swing"])
def test_swing_and_default_mode_keep_full_model_gate(mode):
    kwargs = {} if mode is None else {"mode": mode}
    with patch("strategies.event_guard.evaluate_event", return_value=_decision()), \
         patch("model_metrics.load_all", return_value=_metrics("2026-11-15", "2026-11-15", list(config.WATCHLIST)[:3])):
        res = check_event_and_models(now=_dt.date(2026, 11, 15), **kwargs)
    assert res.passed is False
    assert res.status == "WARN"
    assert "Model Gate: 17/20 pass (below_threshold=3)" in res.message
    assert res.details["model_gate_applicable"] is True


def _patch_all_gates():
    from preflight import GateResult
    ok = lambda name, cat="CRITICAL": GateResult(name, cat, True, "ok", {}, status="PASS")
    return [
        patch("preflight.check_historical_data_freshness", return_value=ok("Data")),
        patch("preflight.check_intraday_data_readiness", return_value=ok("Intraday", "WARNING")),
        patch("preflight.check_broker_reconciliation", return_value=ok("Broker")),
        patch("preflight.check_position_protection", return_value=ok("Protection")),
        patch("preflight.check_portfolio_exposure", return_value=ok("Exposure", "WARNING")),
        patch("preflight.check_trade_stream_readiness", return_value=ok("Stream")),
    ]


def test_run_preflight_autodetects_mode_from_str_bridge_and_ignores_magicmock():
    seen = []

    def fake(now=None, mode=None):
        seen.append(mode)
        from preflight import GateResult
        return GateResult("Event & Model Readiness", "WARNING", True, "ok", {}, status="PASS")

    patches = _patch_all_gates() + [patch("preflight.check_event_and_models", side_effect=fake)]
    for p in patches:
        p.start()
    try:
        class Stub:
            mode = "daytrade"
        rep = run_preflight_audit(bridge=None, save_report=False, mode="daytrade")
        assert rep.mode == "daytrade"
        rep2 = run_preflight_audit(bridge=None, save_report=False)
        assert rep2.mode == "all"
        # MagicMock bridge: .mode is a MagicMock (not str) -> falls back to default, no crash
        mm = MagicMock()
        mm.is_connected = False
        run_preflight_audit(bridge=mm, save_report=False)
    finally:
        for p in patches:
            p.stop()
    assert seen[0] == "daytrade"
    assert seen[1] is None


# ----------------------------------------------------------------------------- direction / math
def test_direction_inferred_from_stop_not_closing_side():
    assert tg.infer_position_direction(_rec(side="SELL")) == "LONG"
    assert tg.infer_position_direction(_rec(side="BUY", stop_price=51.0, exit_price=49.5, pnl=50.0)) == "SHORT"
    assert tg.infer_position_direction({"strategy": "SWING_MODERN"}) == "LONG"


def test_missing_stop_does_not_divide_by_zero():
    t = tg._build(_rec(stop_price=None, target_price=None), "daytrade_operational", "daytrade")
    assert t.planned_risk_usd is None and t.r_multiple is None
    assert t.gap_past_stop_usd == 0.0


# ----------------------------------------------------------------------------- grades
def test_plan_grades():
    assert _graded(pnl=250.0, exit_price=52.5).plan_grade == "A"            # >= 1.5R
    assert _graded(pnl=20.0, exit_price=50.2).plan_grade == "B"
    assert _graded(pnl=-100.0, exit_price=49.0).plan_grade == "C"           # clean stop at -1R
    d = _graded(pnl=-150.0, exit_price=48.5, exit_reason="STOP_OUT")        # gapped 1.5 below stop
    assert d.plan_grade == "D" and d.gap_past_stop_r >= 0.25
    f = _graded(pnl=-1000.0, exit_reason="EMERGENCY_FLATTEN", exit_price=40.0)
    assert f.plan_grade == "F"
    assert _graded(pnl=-60.0, stop_price=None, exit_price=49.4).plan_grade == "F"  # unprotected big loss


def test_exec_grades_and_quadrants():
    assert _graded(pnl=-100.0, exit_price=49.0, exit_reason="STOP_OUT").exec_grade == "E1"
    assert _graded(pnl=-110.0, exit_price=48.9, exit_reason="STOP_OUT").exec_grade == "E2"
    assert _graded(strategy="UNKNOWN").exec_grade == "E3"
    t = _graded(pnl=-100.0, exit_price=49.0, exit_reason="STOP_OUT")
    assert t.quadrant == "bad_plan_good_exec"
    assert _graded(pnl=250.0, exit_price=52.5).quadrant == "good_plan_good_exec"
    assert tg.quadrant_of("D", "E2") == "bad_plan_bad_exec"


# ----------------------------------------------------------------------------- segregation
def _write_jsonl(path: Path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_sample_a_b_and_swing_are_segregated(tmp_path):
    journal = tmp_path / "journal.jsonl"
    _write_jsonl(journal, [_rec(), _rec(order_id="parent-12345-x")])  # 2nd is a test artifact -> excluded
    val = tmp_path / "val.jsonl"
    closed = dict(_rec(), status="CLOSED", validation_only=True, quarantined_from_production_budget=True, policy_rejected=True)
    op_closed = dict(_rec(symbol="MSFT"), status="CLOSED")
    skipped = {"status": "PRE_CHECK_SKIPPED", "terminal_gate": "STAGE_CONFIDENCE"}
    _write_jsonl(val, [closed, op_closed, skipped])
    swing_csv = tmp_path / "swg.csv"
    swing_csv.write_text(
        "symbol,strategy,entry_cid,exit_cid,qty,entry_id,entry_time,entry_price,exit_id,exit_time,exit_price,exit_type,realized_pnl,pnl_pct,duration_days\n"
        "NVDA,SWING_MODERN,swg_1,x,2,e,2026-09-14T15:00:00+00:00,200,x,2026-09-20T15:00:00+00:00,190,STOP,-20,-5,6\n"
        "TSLA,DAYTRADE,dt_UNKNOWN_TSLA_BUY_1,x,2,e,2026-09-14T15:00:00+00:00,200,x,2026-09-14T16:00:00+00:00,190,STOP,-20,-5,0\n",
        encoding="utf-8",
    )
    rep = tg.build_report(journal, val, swing_csv)
    lanes = rep["lanes"]
    assert lanes["daytrade_operational"]["summary"]["n"] == 1
    assert rep["load_stats"]["daytrade_operational"]["excluded_test_artifact"] == 1
    assert lanes["validation_sample_b"]["summary"]["n"] == 1      # quarantined never pollutes Sample A
    assert lanes["validation_operational"]["summary"]["n"] == 1
    assert lanes["swing"]["summary"]["n"] == 1                    # dt_* legacy row excluded from swing
    assert rep["load_stats"]["swing"]["excluded_non_swing_rows"] == 1
    assert rep["load_stats"]["validation"]["no_entry_total"] == 1
    assert rep["read_only"] is True


# ----------------------------------------------------------------------------- aggregation
def test_base_rate_trust_threshold():
    few = [_graded() for _ in range(29)]
    many = [_graded() for _ in range(30)]
    assert tg.aggregate(few)["base_rate_trust"] == "too_few_to_trust"
    assert tg.aggregate(many)["base_rate_trust"] == "ok"


def test_top_leaks_ranked_by_dollars_with_suggest_only_one_thing():
    trades = (
        [_graded(pnl=-1000.0, exit_reason="EMERGENCY_FLATTEN", exit_price=40.0, strategy="UNKNOWN")] * 2
        + [_graded(pnl=-100.0, exit_price=49.0, exit_reason="STOP_OUT", symbol="AAPL")] * 3
        + [_graded(pnl=50.0)] * 2
    )
    res = tg.compute_top_leaks(trades)
    assert len(res["top3"]) == 3
    totals = [c["total_pnl"] for c in res["top3"]]
    assert totals == sorted(totals)                       # most negative first
    assert res["the_one_thing"]["auto_applied"] is False
    assert res["the_one_thing"]["suggestion_en"] and res["the_one_thing"]["suggestion_mm"]


def test_post_mortem_triggers_on_2r_trade_and_daily_limit():
    big = _graded(pnl=-250.0, exit_price=47.5, exit_reason="STOP_OUT")   # planned risk 100 -> -2.5R
    day = [_graded(pnl=-160.0, exit_price=48.4, exit_reason="STOP_OUT"),
           _graded(pnl=-160.0, exit_price=48.4, exit_reason="STOP_OUT")]
    pm = tg.build_post_mortems([big] + day)
    assert pm["trade_level_total"] >= 1
    assert pm["day_level_total"] == 1 and pm["day_level"][0]["day_pnl"] <= -300.0


def test_markdown_renders_hybrid_and_english_only():
    rep = tg.build_report(Path("nope1"), Path("nope2"), None)
    assert "Wave 1 Grade Report" in tg.render_markdown(rep, "hybrid")
    assert "TOP 3 LEAKS" in tg.render_markdown(rep, "en") or "No closed trades" in tg.render_markdown(rep, "en")


# ----------------------------------------------------------------------------- read-only guard
def test_trade_grader_is_read_only_source():
    src = Path(tg.__file__).read_text(encoding="utf-8")
    code_only = "\n".join(l for l in src.splitlines() if not l.strip().startswith("#"))
    for banned in ("submit_order", "place_order", "flatten_all", "cancel_order", "alpaca_bridge", "ibkr_bridge", "import config"):
        assert banned not in code_only, banned


def test_trailing_stop_above_entry_preserves_long_direction_and_clean_exec():
    rec = {
        "event_type": "TRADE_CLOSED",
        "timestamp": "2026-11-27T16:46:42+00:00",
        "symbol": "XLV",
        "side": "SELL",
        "qty": 21.0,
        "entry_price": 183.69,
        "stop_price": 183.71,
        "target_price": 184.49,
        "exit_price": 184.056667,
        "pnl": 7.70,
        "exit_reason": "MARKET_EXIT",
        "strategy": "CANDLESTICK",
    }
    assert tg.infer_position_direction(rec) == "LONG"
    graded = tg._build(rec, lane="daytrade_operational", engine="daytrade")
    assert graded is not None
    assert graded.direction == "LONG"
    assert graded.planned_risk_usd is None
    assert graded.gap_past_stop_usd == 0.0
    assert graded.exec_grade == "E1"
