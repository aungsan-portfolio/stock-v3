"""
tests/test_ml_upgrade_tools.py — Offline Unit Tests for Shadow Evaluator & Pooled ML Experiment Tools.

Strictly offline: uses synthetic in-memory DataFrames/JSONL only (zero network, zero real data/writes).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

import config
from tools.evaluate_option_c_shadow import (
    backfill_outcomes,
    deduplicate_by_bar,
    evaluate_gate_for_symbol,
    evaluate_shadow_dataset,
    load_shadow_records,
)
from tools.pooled_ml_upgrade_experiment import (
    MACRO_VIX_COLS,
    XS_RANK_COLS,
    build_master_panel,
    compute_atr_triple_barrier,
    iter_purged_date_folds,
    run_pooled_cv_arm,
)


def _make_synthetic_ohlcv(n_days: int = 200, seed: int = 42, drift: float = 0.0005) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    log_rets = drift + rng.normal(0.0, 0.015, size=n_days)
    close = 100.0 * np.exp(np.cumsum(log_rets))
    open_ = close * (1.0 + rng.normal(0.0, 0.003, size=n_days))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.004, 0.003, size=n_days)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.004, 0.003, size=n_days)))
    vol = rng.integers(500_000, 3_000_000, size=n_days).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )


# ---------------------------------------------------------------------------
# Tests for tools/evaluate_option_c_shadow.py
# ---------------------------------------------------------------------------


def test_load_and_backfill_outcomes_matured_pending_missing(tmp_path: Path):
    dates = [f"2026-10-{d:02d}" for d in range(1, 10)]  # 9 bars: idx 0..8
    closes = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 99.0, 98.0, 97.0])
    close_map = {"AAPL": (dates, closes)}

    records = [
        # idx=0, horizon=5 -> future_idx=5 (105.0 / 100.0 - 1 = +5.0% > 0.3% => label=1)
        {
            "symbol": "AAPL",
            "bar_date": "2026-10-01",
            "bar_close": 100.0,
            "timestamp": "2026-10-01T15:00:00Z",
            "incumbent": {"ensemble_conf": 0.60},
            "shadow_v20260927": {"ensemble_conf": 0.62},
            "realized_outcome": {"evaluated": False, "horizon_bars": 5},
        },
        # idx=5, horizon=5 -> future_idx=10 >= 9 => pending_horizon
        {
            "symbol": "AAPL",
            "bar_date": "2026-10-06",
            "bar_close": 105.0,
            "timestamp": "2026-10-06T15:00:00Z",
            "incumbent": {"ensemble_conf": 0.50},
            "shadow_v20260927": {"ensemble_conf": 0.51},
            "realized_outcome": {"evaluated": False, "horizon_bars": 5},
        },
        # Unknown symbol => missing_market_bar
        {
            "symbol": "TEST",
            "bar_date": "2026-10-01",
            "bar_close": 100.0,
            "timestamp": "2026-10-01T15:00:00Z",
            "incumbent": {"ensemble_conf": 0.50},
            "shadow_v20260927": {"ensemble_conf": 0.50},
            "realized_outcome": {"evaluated": False, "horizon_bars": 5},
        },
    ]

    log_path = tmp_path / "shadow.jsonl"
    with open(log_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
        fh.write("{bad json line\n")

    loaded = load_shadow_records(log_path)
    assert len(loaded) == 3

    evaluated, stats = backfill_outcomes(
        loaded,
        close_map,
        min_profit_margin=0.003,
        eval_timestamp="2026-11-15T00:00:00+00:00",
    )
    # Input must remain untouched (deep copy guarantee)
    assert loaded[0]["realized_outcome"]["evaluated"] is False

    assert stats == {"total_raw": 3, "matured": 1, "pending_horizon": 1, "missing_market_bar": 1}
    ro0 = evaluated[0]["realized_outcome"]
    assert ro0["evaluated"] is True
    assert ro0["future_bar_date"] == "2026-10-06"
    assert ro0["future_close"] == 105.0
    assert ro0["realized_return"] == pytest.approx(0.05, abs=1e-6)
    assert ro0["binary_label"] == 1
    assert evaluated[1]["realized_outcome"]["evaluated"] is False


def test_deduplicate_by_bar_first_vs_last():
    snaps = [
        {"symbol": "AAPL", "bar_date": "2026-10-01", "timestamp": "2026-10-01T14:00:00Z", "seq": 2},
        {"symbol": "AAPL", "bar_date": "2026-10-01", "timestamp": "2026-10-01T13:30:00Z", "seq": 1},
        {"symbol": "AAPL", "bar_date": "2026-10-01", "timestamp": "2026-10-01T19:55:00Z", "seq": 3},
        {"symbol": "MSFT", "bar_date": "2026-10-01", "timestamp": "2026-10-01T15:00:00Z", "seq": 9},
    ]
    last_rows = deduplicate_by_bar(snaps, keep="last")
    first_rows = deduplicate_by_bar(snaps, keep="first")

    by_sym_last = {r["symbol"]: r["seq"] for r in last_rows}
    by_sym_first = {r["symbol"]: r["seq"] for r in first_rows}
    assert by_sym_last == {"AAPL": 3, "MSFT": 9}
    assert by_sym_first == {"AAPL": 1, "MSFT": 9}


def test_evaluate_gate_for_symbol_all_branches():
    # Insufficient N
    res_low_n = evaluate_gate_for_symbol({"brier": 0.25}, {"n": 14, "lift": 1.2, "auc": 0.65, "brier": 0.20})
    assert res_low_n["passed"] is False
    assert res_low_n["verdict"] == "HOLD_INSUFFICIENT_N"

    # Passing all Option C criteria
    res_pass = evaluate_gate_for_symbol({"brier": 0.25}, {"n": 20, "lift": 1.15, "auc": 0.60, "brier": 0.22})
    assert res_pass["passed"] is True
    assert res_pass["verdict"] == "PROMOTE_ELIGIBLE"

    # Failing Lift, AUC, Brier simultaneously
    res_fail = evaluate_gate_for_symbol({"brier": 0.22}, {"n": 20, "lift": 0.90, "auc": 0.50, "brier": 0.25})
    assert res_fail["passed"] is False
    assert res_fail["verdict"] == "RETAIN_INCUMBENT"
    assert len(res_fail["reasons"]) == 3


def test_evaluate_shadow_dataset_excludes_test_and_aggregates():
    rows: List[dict] = []
    # 16 matured AAPL observations with strong shadow discrimination
    for i in range(16):
        y = 1 if i % 2 == 0 else 0
        shd_p = 0.65 if y == 1 else 0.35
        inc_p = 0.52 if y == 1 else 0.48
        rows.append({
            "symbol": "AAPL",
            "bar_date": f"2026-10-{i + 1:02d}",
            "timestamp": f"2026-10-{i + 1:02d}T19:50:00Z",
            "incumbent": {"ensemble_conf": inc_p, "rf_prob": inc_p, "lstm_prob": inc_p},
            "shadow_v20260927": {"ensemble_conf": shd_p, "rf_prob": shd_p, "lstm_prob": shd_p},
            "realized_outcome": {
                "evaluated": True,
                "binary_label": y,
                "realized_return": 0.02 if y == 1 else -0.01,
            },
        })
    # Non-watchlist / TEST noise rows should be excluded
    rows.append({
        "symbol": "TEST",
        "bar_date": "2026-10-01",
        "timestamp": "2026-10-01T19:50:00Z",
        "incumbent": {"ensemble_conf": 0.5},
        "shadow_v20260927": {"ensemble_conf": 0.5},
        "realized_outcome": {"evaluated": True, "binary_label": 1, "realized_return": 0.01},
    })

    summary = evaluate_shadow_dataset(rows, symbols=["AAPL"])
    assert summary["counts"]["excluded_non_watchlist"] == 1
    assert summary["counts"]["matured_symbol_dates"] == 16
    assert summary["eligible_symbols"] == ["AAPL"]
    assert summary["pooled"]["ensemble_last"]["shadow"]["auc"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Tests for tools/pooled_ml_upgrade_experiment.py
# ---------------------------------------------------------------------------


def test_compute_atr_triple_barrier_outcomes():
    # Entry t=0: close=100, atr_pct=0.01 => tp_r=0.02 (upper=102), sl_r=0.01 (lower=99)
    # Use 6 bars (t=0..5) for horizon=5, plus verify last `horizon` bars are NaN
    # Case 1 (t=0): k=2 hits High=103 >= 102 without hitting lower=99 => TP win (label=1, ret=+0.02)
    df1 = pd.DataFrame({
        "High":  [100.5, 101.0, 103.0, 101.0, 101.0, 101.0],
        "Low":   [99.5,  99.5,  99.5,  99.5,  99.5,  99.5],
        "Close": [100.0, 100.5, 102.0, 101.0, 101.0, 100.0],
        "atr_pct": [0.01] * 6,
    })
    y1, r1 = compute_atr_triple_barrier(df1, horizon=5, tp_mult=2.0, sl_mult=1.0)
    assert y1.iloc[0] == 1.0
    assert r1.iloc[0] == pytest.approx(0.02)
    assert y1.iloc[1:].isna().all()  # last `horizon` bars strictly NaN

    # Case 2 (t=0): k=1 hits BOTH upper=102 and lower=99 on same bar => pessimistic SL loss (0, -0.01)
    df2 = pd.DataFrame({
        "High":  [100.5, 105.0, 101.0, 101.0, 101.0, 101.0],
        "Low":   [99.5,  98.0,  99.5,  99.5,  99.5,  99.5],
        "Close": [100.0, 101.0, 101.0, 101.0, 101.0, 101.0],
        "atr_pct": [0.01] * 6,
    })
    y2, r2 = compute_atr_triple_barrier(df2, horizon=5, tp_mult=2.0, sl_mult=1.0)
    assert y2.iloc[0] == 0.0
    assert r2.iloc[0] == pytest.approx(-0.01)

    # Case 3 (t=0): Neither TP nor SL touched; expires at k=5 with close=101.2 => (+1.2%, label=1)
    df3 = pd.DataFrame({
        "High":  [100.5, 101.5, 101.5, 101.5, 101.5, 101.5],
        "Low":   [99.5,  99.2,  99.2,  99.2,  99.2,  99.2],
        "Close": [100.0, 100.2, 100.4, 100.6, 100.8, 101.2],
        "atr_pct": [0.01] * 6,
    })
    y3, r3 = compute_atr_triple_barrier(df3, horizon=5, tp_mult=2.0, sl_mult=1.0)
    assert y3.iloc[0] == 1.0
    assert r3.iloc[0] == pytest.approx(0.012)


def test_iter_purged_date_folds_enforces_purge_gap():
    dates = np.repeat(pd.bdate_range("2025-01-01", periods=120).to_numpy(), 3)
    uniq = np.unique(dates)
    date_to_idx = {d: i for i, d in enumerate(uniq)}

    folds = list(iter_purged_date_folds(dates, n_splits=4, purge=5))
    assert len(folds) == 4
    for train_mask, test_mask, _fold in folds:
        tr_dates = set(dates[train_mask])
        te_dates = set(dates[test_mask])
        assert tr_dates.isdisjoint(te_dates)
        max_tr_idx = max(date_to_idx[d] for d in tr_dates)
        min_te_idx = min(date_to_idx[d] for d in te_dates)
        assert min_te_idx - max_tr_idx >= 5


def test_build_master_panel_and_cv_smoke():
    saved = (
        config.USE_REGIME_FEATURES,
        config.USE_MARKET_RELATIVE_FEATURES,
        config.USE_CANDLESTICK_FEATURES,
        config.USE_MICRO_FEATURES,
    )
    spy_df = _make_synthetic_ohlcv(380, seed=10)
    vix_df = _make_synthetic_ohlcv(380, seed=11, drift=0.0)
    raw_bundle: Dict[str, pd.DataFrame] = {
        "SYM_A": _make_synthetic_ohlcv(380, seed=1),
        "SYM_B": _make_synthetic_ohlcv(380, seed=2),
        "SYM_C": _make_synthetic_ohlcv(380, seed=3),
    }

    panel = build_master_panel(raw_bundle, spy_df=spy_df, vix_df=vix_df, horizon=5, min_symbol_rows=80)

    # Global config flags must be cleanly restored
    assert (
        config.USE_REGIME_FEATURES,
        config.USE_MARKET_RELATIVE_FEATURES,
        config.USE_CANDLESTICK_FEATURES,
        config.USE_MICRO_FEATURES,
    ) == saved

    for col in XS_RANK_COLS + MACRO_VIX_COLS + ["y_binary", "fwd_ret", "y_atr_tb", "ret_atr_tb"]:
        assert col in panel.columns
        assert not panel[col].isna().any()

    for col in XS_RANK_COLS:
        assert (panel[col] > 0.0).all() and (panel[col] <= 1.0).all()

    feat_cols = ["rsi", "macd", "atr_pct", "ret_5d"] + XS_RANK_COLS + MACRO_VIX_COLS
    res = run_pooled_cv_arm(
        panel,
        feature_cols=feat_cols,
        target_col="y_binary",
        ret_col="fwd_ret",
        model_builders=[
            (
                "HGB",
                lambda: HistGradientBoostingClassifier(
                    max_iter=15, min_samples_leaf=5, max_leaf_nodes=7, random_state=42
                ),
            )
        ],
        calibrate_platt=True,
        n_splits=2,
        purge=5,
        horizon=5,
    )
    assert res["n_oos"] > 50
    assert res["pooled_auc"] is not None
    assert 0.0 <= res["pooled_auc"] <= 1.0
    assert res["top3_per_day_5bps"]["trades"] > 0
