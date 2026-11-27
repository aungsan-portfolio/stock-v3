"""
Unit and regression tests for:
- Task 3 (P2): Paper-Only Experiment Mode (`BASELINE`, `EXP_CONF_059`, `EXP_LUNCH_55`)
- Task 4 (P3): Offline Exit Replay Comparison (`BASELINE_EXIT`, `EARLY_TIME_STOP_10M_025R`, `STALLED_FOLLOW_THROUGH_10M`)
"""

import pytest
from unittest.mock import patch

import config
from strategies.exit_replay_evaluator import (
    evaluate_cohort_exit_replay,
    replay_trade_exit_comparison,
)
from strategies.order_manager import get_confidence_gate
from strategies.orchestrator import decide_lunch_trade
from strategies.paper_experiment import (
    evaluate_experiment_cohort_metrics,
    is_validation_1sh_record,
    resolve_daytrade_experiment_config,
)


# ---------------------------------------------------------------------------
# Task 3 (P2): Paper-Only Experiment Mode Tests
# ---------------------------------------------------------------------------

def test_p2_baseline_preserves_all_phase_a_settings():
    """Verify BASELINE leaves all Phase A parameters and safety limits untouched."""
    cfg = resolve_daytrade_experiment_config(
        variant="BASELINE",
        paper_trading=True,
        base_url="https://paper-api.alpaca.markets",
        account_id="PA3UODIC5JTA",
    )
    assert cfg["variant"] == "BASELINE"
    assert cfg["is_experiment"] is False
    assert cfg["confidence_floor"] == pytest.approx(0.60)
    assert cfg["lunch_score_min"] == pytest.approx(60.0)
    assert cfg["min_rr"] == pytest.approx(1.50)
    assert config.MAX_ALLOWED_CHASE == pytest.approx(0.15)
    assert config.MAX_DAILY_LOSS_DAYTRADE == pytest.approx(300.0)


def test_p2_single_variable_variants_isolated():
    """Verify EXP_CONF_059 and EXP_LUNCH_55 each modify only their single target variable."""
    conf_cfg = resolve_daytrade_experiment_config(
        variant="EXP_CONF_059",
        paper_trading=True,
        base_url="https://paper-api.alpaca.markets",
        account_id="PA3UODIC5JTA",
    )
    assert conf_cfg["variant"] == "EXP_CONF_059"
    assert conf_cfg["is_experiment"] is True
    assert conf_cfg["confidence_floor"] == pytest.approx(0.59)
    assert conf_cfg["lunch_score_min"] == pytest.approx(60.0)

    lunch_cfg = resolve_daytrade_experiment_config(
        variant="EXP_LUNCH_55",
        paper_trading=True,
        base_url="https://paper-api.alpaca.markets",
        account_id="PA3UODIC5JTA",
    )
    assert lunch_cfg["variant"] == "EXP_LUNCH_55"
    assert lunch_cfg["is_experiment"] is True
    assert lunch_cfg["confidence_floor"] == pytest.approx(0.60)
    assert lunch_cfg["lunch_score_min"] == pytest.approx(55.0)

    # Combined or unknown variants must be rejected
    with pytest.raises(ValueError, match="INVALID_EXPERIMENT_VARIANT"):
        resolve_daytrade_experiment_config(
            variant="EXP_CONF_059+EXP_LUNCH_55",
            paper_trading=True,
            base_url="https://paper-api.alpaca.markets",
            account_id="PA3UODIC5JTA",
        )


def test_p2_impossible_to_activate_on_live_account():
    """Verify non-BASELINE experiment variants raise RuntimeError on any live account/endpoint."""
    for variant in ("EXP_CONF_059", "EXP_LUNCH_55"):
        # 1. paper_trading=False
        with pytest.raises(RuntimeError, match="LIVE_ACCOUNT_EXPERIMENT_FORBIDDEN"):
            resolve_daytrade_experiment_config(
                variant=variant,
                paper_trading=False,
                base_url="https://paper-api.alpaca.markets",
                account_id="PA3UODIC5JTA",
            )
        # 2. Live endpoint URL
        with pytest.raises(RuntimeError, match="LIVE_ACCOUNT_EXPERIMENT_FORBIDDEN"):
            resolve_daytrade_experiment_config(
                variant=variant,
                paper_trading=True,
                base_url="https://api.alpaca.markets",
                account_id="PA3UODIC5JTA",
            )
        # 3. Live account ID prefix (non-PA*)
        with pytest.raises(RuntimeError, match="LIVE_ACCOUNT_EXPERIMENT_FORBIDDEN"):
            resolve_daytrade_experiment_config(
                variant=variant,
                paper_trading=True,
                base_url="https://paper-api.alpaca.markets",
                account_id="LIVE99887766",
            )


def test_p2_wiring_in_order_manager_and_orchestrator(monkeypatch):
    """Verify get_confidence_gate() and decide_lunch_trade() honor the active paper variant."""
    monkeypatch.setattr(config, "PAPER_TRADING", True, raising=False)
    monkeypatch.setattr(config, "ALPACA_PAPER_BASE_URL", "https://paper-api.alpaca.markets", raising=False)

    monkeypatch.setattr(config, "DAYTRADE_EXPERIMENT_VARIANT", "BASELINE")
    assert get_confidence_gate("NEUTRAL", "BUY") == pytest.approx(0.60)
    assert get_confidence_gate("RISK_ON", "BUY") == pytest.approx(0.60)

    monkeypatch.setattr(config, "DAYTRADE_EXPERIMENT_VARIANT", "EXP_CONF_059")
    assert get_confidence_gate("NEUTRAL", "BUY") == pytest.approx(0.59)
    assert get_confidence_gate("RISK_ON", "BUY") == pytest.approx(0.59)
    # Directional RISK_ON short gate (0.78) remains unchanged
    assert get_confidence_gate("RISK_ON", "SELL") == pytest.approx(0.78)

    # Test lunch score threshold in BASELINE (60.0) vs EXP_LUNCH_55 (55.0)
    monkeypatch.setattr(config, "DAYTRADE_EXPERIMENT_VARIANT", "BASELINE")
    res_base = decide_lunch_trade(opportunity_score=57.0, net_ev_r=0.45, sample_count=100, hard_safety_passed=True, regime_mult=1.0)
    assert res_base["decision"] == "REJECT"
    assert "57.0 < 60.0" in res_base["reason"]

    monkeypatch.setattr(config, "DAYTRADE_EXPERIMENT_VARIANT", "EXP_LUNCH_55")
    res_exp = decide_lunch_trade(opportunity_score=57.0, net_ev_r=0.45, sample_count=100, hard_safety_passed=True, regime_mult=1.0)
    assert res_exp["decision"] != "REJECT"
    assert res_exp["risk_mult"] == pytest.approx(0.35)


def test_p2_experiment_cohort_metrics_separates_validation_from_production():
    """Verify evaluate_experiment_cohort_metrics separates val_* 1-share orders from PRODUCTION_PAPER."""
    closed_trades = [
        {"symbol": "AVGO", "pnl": 11.71, "client_order_id": "se3-AVGO-S-cand-1", "qty": 5},
        {"symbol": "MU", "pnl": -16.94, "client_order_id": "dt_Candle_MU_1", "qty": 5},
        {"symbol": "UBER", "pnl": 10.15, "client_order_id": "se3-UBER-S-cand-1", "qty": 29},
        {"symbol": "AAPL", "pnl": -50.00, "client_order_id": "val_AAPL_001", "qty": 1, "is_validation": True},
    ]
    assert is_validation_1sh_record(closed_trades[3]) is True
    assert is_validation_1sh_record(closed_trades[0]) is False

    metrics = evaluate_experiment_cohort_metrics(
        closed_trades,
        variant="EXP_CONF_059",
        candidate_signals=42,
        safety_approved_orders=12,
        filled_entries=3,
        starting_equity=10000.0,
    )
    assert metrics["variant"] == "EXP_CONF_059"
    assert metrics["candidate_signals"] == 42
    assert metrics["safety_approved_orders"] == 12
    assert metrics["filled_entries"] == 3

    prod = metrics["PRODUCTION_PAPER"]
    assert prod["trade_count"] == 3
    assert prod["wins"] == 2
    assert prod["losses"] == 1
    assert prod["realized_pnl"] == pytest.approx(4.92)
    assert prod["profit_factor"] == pytest.approx((11.71 + 10.15) / 16.94, rel=1e-3)
    assert prod["net_expectancy_dollars"] == pytest.approx(4.92 / 3.0, rel=1e-3)

    val = metrics["VALIDATION_1SH"]
    assert val["trade_count"] == 1
    assert val["realized_pnl"] == pytest.approx(-50.0)


# ---------------------------------------------------------------------------
# Task 4 (P3): Offline Exit Replay Comparison Tests
# ---------------------------------------------------------------------------

def test_p3_nov9_mu_trade_offline_replay_comparison():
    """
    Replay the Nov 9/10 MU trade:
      - BUY 5 shares @ $730.298 at 2026-11-09T18:50:34Z
      - Stop @ $726.94 (1R = $3.358/sh)
      - Peak $731.51 (+0.3609R) at 18:54:57Z (+4.4m)
      - Reverted to $729.40 (-0.2674R) at 19:00:34Z (+10.0m)
      - Stopped out at $726.91 (-$16.94) at 19:16:36Z (+26.0m)
    """
    mu_trade = {
        "symbol": "MU",
        "side": "BUY",
        "qty": 5,
        "entry_price": 730.298,
        "stop_price": 726.94,
        "exit_price": 726.91,
        "realized_pnl": -16.94,
        "entry_time": "2026-11-09T18:50:34Z",
        "exit_time": "2026-11-09T19:16:36Z",
        "exit_reason": "STOP_OUT",
    }
    mu_ticks = [
        {"timestamp": "2026-11-09T18:50:34Z", "price": 730.30, "bid": 730.25, "ask": 730.35},
        {"timestamp": "2026-11-09T18:54:57Z", "price": 731.51, "high": 731.51, "low": 730.80, "bid": 731.46, "ask": 731.56},
        {"timestamp": "2026-11-09T19:00:34Z", "price": 729.40, "high": 729.50, "low": 729.35, "bid": 729.35, "ask": 729.45},
        {"timestamp": "2026-11-09T19:16:36Z", "price": 726.91, "high": 727.00, "low": 726.90, "bid": 726.88, "ask": 726.95},
    ]

    comp = replay_trade_exit_comparison(mu_trade, mu_ticks)
    assert comp["symbol"] == "MU"
    assert comp["mfe_10m_r"] == pytest.approx(0.3609, abs=1e-3)
    assert comp["BASELINE_EXIT"]["realized_pnl"] == pytest.approx(-16.94)

    # EARLY_TIME_STOP_10M_025R does NOT trigger on MU because +0.3609R >= +0.25R
    assert comp["EARLY_TIME_STOP_10M_025R"]["triggered_early"] is False
    assert comp["EARLY_TIME_STOP_10M_025R"]["realized_pnl"] == pytest.approx(-16.94)

    # STALLED_FOLLOW_THROUGH_10M DOES trigger on MU at +10m (MFE 0.3609R < 0.50R and current_r -0.2674R < 0.10R)
    assert comp["STALLED_FOLLOW_THROUGH_10M"]["triggered_early"] is True
    assert comp["STALLED_FOLLOW_THROUGH_10M"]["realized_pnl"] > comp["BASELINE_EXIT"]["realized_pnl"]
    assert comp["STALLED_FOLLOW_THROUGH_10M"]["pnl_delta_vs_baseline"] > 10.0


def test_p3_early_time_stop_025r_and_anti_lookahead_guard():
    """Verify EARLY_TIME_STOP_10M_025R triggers when 10m MFE < 0.25R and rejects out-of-order ticks."""
    trade = {
        "symbol": "ORCL",
        "side": "BUY",
        "qty": 10,
        "entry_price": 100.00,
        "stop_price": 99.00,
        "exit_price": 99.00,
        "realized_pnl": -10.00,
        "entry_time": "2026-11-09T15:00:00Z",
        "exit_time": "2026-11-09T15:20:00Z",
        "exit_reason": "STOP_OUT",
    }
    ticks = [
        {"timestamp": "2026-11-09T15:00:00Z", "price": 100.00},
        {"timestamp": "2026-11-09T15:05:00Z", "price": 100.15, "high": 100.18, "low": 99.90},  # +0.18R < +0.25R
        {"timestamp": "2026-11-09T15:10:00Z", "price": 99.70, "high": 99.75, "low": 99.65},
        {"timestamp": "2026-11-09T15:20:00Z", "price": 99.00, "high": 99.10, "low": 99.00},
    ]
    res = replay_trade_exit_comparison(trade, ticks, spread_bps=2.0, slippage_bps=1.5)
    assert res["mfe_10m_r"] == pytest.approx(0.18, abs=1e-4)
    assert res["EARLY_TIME_STOP_10M_025R"]["triggered_early"] is True
    assert res["EARLY_TIME_STOP_10M_025R"]["realized_pnl"] > -10.00

    # Out-of-order tick timestamps must raise LOOKAHEAD_BIAS_VIOLATION
    bad_ticks = [
        {"timestamp": "2026-11-09T15:05:00Z", "price": 100.15},
        {"timestamp": "2026-11-09T15:02:00Z", "price": 100.05},
    ]
    with pytest.raises(ValueError, match="LOOKAHEAD_BIAS_VIOLATION"):
        replay_trade_exit_comparison(trade, bad_ticks)

    # Cohort evaluation with N < 30 must keep recommend_live_activation=False
    cohort = evaluate_cohort_exit_replay([{"trade": trade, "ticks": ticks}], min_sample_for_activation=30)
    assert cohort["sample_size"] == 1
    assert cohort["recommend_live_activation"] is False
