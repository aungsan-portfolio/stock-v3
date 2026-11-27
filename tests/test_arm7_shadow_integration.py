"""
tests/test_arm7_shadow_integration.py — Offline Integration Tests for Arm 7 Shadow Pipeline.

Verifies:
- Liquid universe screening & strict non-mutation of global feature flags
- End-to-end Arm 7 training, OOF Platt calibration, atomic save/load, and batch XS inference
- Predictor Option C Shadow integration (zero incumbent signal drift when ARM7_PROMOTED_ENABLED=False)
- Promoted mode safety gates (macro regime veto & staleness block)
- ShadowInferenceLogger & evaluate_option_c_shadow compatibility with `shadow_arm7` records
"""
from __future__ import annotations

import datetime as dt
import json
import types
from pathlib import Path
from typing import Dict
from unittest import mock

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

import config
import shadow_logger
from arm7_pooled_engine import (
    ARM7_FEATURE_COLS,
    StockArm7Engine,
    build_arm7_training_panel,
    save_arm7_bundle,
    screen_liquid_bundle,
    train_arm7_bundle,
)
from predictor import Predictor
from tools.evaluate_option_c_shadow import evaluate_shadow_dataset, render_markdown_report


def _make_ohlcv(n_days: int = 380, seed: int = 7, base: float = 100.0, vol: float = 1_500_000.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=dt.date(2026, 11, 13), periods=n_days)
    log_r = rng.normal(0.0004, 0.014, size=n_days)
    close = base * np.exp(np.cumsum(log_r))
    open_ = close * (1.0 + rng.normal(0.0, 0.002, size=n_days))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.004, 0.002, size=n_days)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.004, 0.002, size=n_days)))
    volume = rng.uniform(vol * 0.7, vol * 1.3, size=n_days)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def _fast_hgb():
    return HistGradientBoostingClassifier(
        max_iter=15, min_samples_leaf=5, max_leaf_nodes=7, random_state=42
    )


def _fast_xgb():
    import xgboost as xgb
    return xgb.XGBClassifier(
        n_estimators=15, max_depth=3, learning_rate=0.1, min_child_weight=5, eval_metric="logloss", random_state=42
    )


def _train_temp_arm7_bundle(tmp_path: Path, trained_at: str | None = None):
    spy_df = _make_ohlcv(380, seed=100, base=500.0)
    vix_df = _make_ohlcv(380, seed=101, base=18.0)
    raw = {
        "SPY": spy_df,
        "AAPL": _make_ohlcv(380, seed=102, base=220.0),
        "MSFT": _make_ohlcv(380, seed=103, base=410.0),
        "NVDA": _make_ohlcv(380, seed=104, base=135.0),
    }
    panel = build_arm7_training_panel(raw, spy_df=spy_df, vix_df=vix_df, horizon=5, min_symbol_rows=80)
    bundle, metrics = train_arm7_bundle(
        panel, n_splits=2, purge=5, horizon=5, hgb_factory=_fast_hgb, xgb_factory_fn=_fast_xgb
    )
    if trained_at is not None:
        bundle["trained_at"] = trained_at
    bpath = tmp_path / "arm7_pooled_bundle.joblib"
    mpath = tmp_path / "arm7_metrics.json"
    save_arm7_bundle(bundle, metrics, bundle_path=bpath, metrics_path=mpath)
    return bpath, mpath, raw, spy_df, vix_df


def test_screen_liquid_bundle_prioritizes_core_and_filters_junk():
    raw = {
        "SPY": _make_ohlcv(360, seed=1, base=500.0, vol=5_000_000),
        "AAPL": _make_ohlcv(360, seed=2, base=200.0, vol=4_000_000),
        "BIGPEER": _make_ohlcv(360, seed=3, base=150.0, vol=3_000_000),
        "SMALLPEER": _make_ohlcv(360, seed=4, base=20.0, vol=500_000),
        "PENNY": _make_ohlcv(360, seed=5, base=2.0, vol=5_000_000),     # rejected < $5
        "AAPD": _make_ohlcv(360, seed=6, base=20.0, vol=5_000_000),     # excluded inverse ETF
        "SHORTHIST": _make_ohlcv(100, seed=7, base=50.0, vol=5_000_000), # too short
    }
    screened = screen_liquid_bundle(raw, core_symbols=["SPY", "AAPL"], target_size=3)
    assert set(screened.keys()) == {"SPY", "AAPL", "BIGPEER"}


def test_train_save_load_and_predict_batch_and_staleness(tmp_path: Path):
    saved_flags = (
        config.USE_REGIME_FEATURES,
        config.USE_MARKET_RELATIVE_FEATURES,
        config.USE_CANDLESTICK_FEATURES,
        config.USE_MICRO_FEATURES,
    )
    bpath, mpath, raw, spy_df, vix_df = _train_temp_arm7_bundle(tmp_path)

    # Global flags must never be mutated
    assert (
        config.USE_REGIME_FEATURES,
        config.USE_MARKET_RELATIVE_FEATURES,
        config.USE_CANDLESTICK_FEATURES,
        config.USE_MICRO_FEATURES,
    ) == saved_flags

    assert bpath.exists() and mpath.exists()
    persisted = json.loads(mpath.read_text(encoding="utf-8"))
    assert persisted["n_symbols"] == 4
    assert len(ARM7_FEATURE_COLS) == 44

    engine = StockArm7Engine(bundle_path=bpath)
    assert engine.load() is True
    assert engine.evaluate_gate(max_age_days=45)[0] is True
    for cal_key in ("hgb_platt", "xgb_platt"):
        cal = engine.bundle[cal_key]
        if cal is not None:
            assert 0.50 <= cal.slope <= 1.50

    preds = engine.predict_batch(raw, spy_df=spy_df, vix_df=vix_df)
    assert set(preds.keys()) == {"SPY", "AAPL", "MSFT", "NVDA"}
    for p in preds.values():
        assert 0.0 <= p["ensemble_conf"] <= 1.0
        assert p["xs_peers"] == 4
        assert p["vix_used"] is True
        assert p["action"] in {"BUY", "HOLD", "SELL"}

    # Single-symbol fallback should have neutral xs_peers=1 & fallback VIX cleanly
    single = engine.predict_batch({"AAPL": raw["AAPL"]}, spy_df=spy_df, vix_df=None)
    assert single["AAPL"]["xs_peers"] == 1
    assert single["AAPL"]["vix_used"] is False

    # Stale bundle must fail closed
    engine.bundle["trained_at"] = "2020-01-01"
    ok, _msg, status = engine.evaluate_gate(max_age_days=45)
    assert ok is False and status == "arm7_stale"


def test_predictor_arm7_shadow_preserves_incumbent_and_logs_option_c(tmp_path: Path, monkeypatch):
    bpath, mpath, raw, spy_df, vix_df = _train_temp_arm7_bundle(tmp_path)
    shadow_logger._LOGGER_INSTANCE = None

    settings = config.Settings(
        ARM7_SHADOW_ENABLED=True,
        ARM7_PROMOTED_ENABLED=False,
        ARM7_BUNDLE_FILE=bpath,
        ARM7_METRICS_FILE=mpath,
        WATCHLIST=["SPY", "AAPL", "MSFT"],
    )

    def _fake_fetch(sym, **kwargs):
        if sym in raw:
            return raw[sym].copy()
        if sym in ("^VIX", "VIX"):
            return vix_df.copy()
        return pd.DataFrame()

    monkeypatch.setattr(config, "MODEL_GATE_ENABLED", False)
    with mock.patch("predictor.fetch_ohlcv", side_effect=_fake_fetch), \
         mock.patch("predictor.get_macro_benchmark_indicators", return_value={
             "adx": 25.0, "vix": 18.0, "spy_price": 500.0, "spy_sma50": 490.0,
             "sma50_slope": 0.5, "regime": "TRENDING", "allows_new_entries": True,
             "timestamp": "2026-11-15T12:00:00-05:00", "quote_age_seconds": 0.0,
         }):
        pred = Predictor(settings=settings)
        # Force high incumbent RF and missing LSTM/XGB so incumbent deterministically acts on RF+Tech
        mock.patch.object(pred.rf, "predict", return_value=0.90).start()
        mock.patch.object(pred.lstm, "predict", return_value=0.90).start()
        mock.patch.object(pred.xgb, "predict", return_value=0.90).start()
        mock.patch.object(pred.trans, "predict", return_value=0.50).start()

        try:
            signals = pred.predict_all(symbols=["SPY", "AAPL", "MSFT"])
        finally:
            mock.patch.stopall()
            shadow_logger._LOGGER_INSTANCE = None

    assert len(signals) == 3
    # Incumbent must NOT carry [ARM7-PROMOTED] tag in shadow mode
    for s in signals:
        assert "[ARM7-PROMOTED]" not in s.reason
        assert s.action == "BUY"

    # Shadow log written safely under isolated config.DATA_DIR
    shadow_file = Path(config.DATA_DIR) / "shadow_predictions.jsonl"
    assert shadow_file.exists()
    rows = [json.loads(line) for line in shadow_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 3
    last_3 = rows[-3:]
    assert all("shadow_arm7" in r for r in last_3)
    assert all(0.0 <= r["shadow_arm7"]["ensemble_conf"] <= 1.0 for r in last_3)

    # Verify Option C evaluator handles shadow_arm7 cleanly once matured
    for i, r in enumerate(last_3):
        r["realized_outcome"] = {"evaluated": True, "binary_label": i % 2, "realized_return": 0.02 if i % 2 else -0.01}
    eval_summary = evaluate_shadow_dataset(last_3, symbols=["SPY", "AAPL", "MSFT"], shadow_key="shadow_arm7")
    assert eval_summary["counts"]["matured_symbol_dates"] == 3
    assert eval_summary["pooled"]["ensemble_last"]["shadow"]["n"] == 3


def test_predictor_arm7_promoted_mode_and_staleness_and_macro_veto(tmp_path: Path):
    bpath, mpath, raw, _spy_df, vix_df = _train_temp_arm7_bundle(tmp_path, trained_at="2020-01-01")
    shadow_logger._LOGGER_INSTANCE = None

    settings = config.Settings(
        ARM7_SHADOW_ENABLED=False,
        ARM7_PROMOTED_ENABLED=True,
        ARM7_BUNDLE_FILE=bpath,
        ARM7_METRICS_FILE=mpath,
        ARM7_BUY_THRESHOLD=0.55,
        WATCHLIST=["SPY", "AAPL"],
    )

    def _fake_fetch(sym, **kwargs):
        if sym in raw:
            return raw[sym].copy()
        if sym in ("^VIX", "VIX"):
            return vix_df.copy()
        return pd.DataFrame()

    strong_buy_batch = {
        "SPY": {
            "vintage": "arm7_test", "hgb_prob": 0.72, "xgb_prob": 0.74,
            "ensemble_conf": 0.73, "action": "BUY", "xs_peers": 2, "vix_used": True, "bar_date": "2026-11-13",
        },
        "AAPL": {
            "vintage": "arm7_test", "hgb_prob": 0.70, "xgb_prob": 0.72,
            "ensemble_conf": 0.71, "action": "BUY", "xs_peers": 2, "vix_used": True, "bar_date": "2026-11-13",
        },
    }

    with mock.patch("predictor.fetch_ohlcv", side_effect=_fake_fetch), \
         mock.patch("predictor.get_macro_benchmark_indicators", return_value={
             "adx": 25.0, "vix": 18.0, "spy_price": 500.0, "spy_sma50": 490.0,
             "sma50_slope": 0.5, "regime": "TRENDING", "allows_new_entries": True,
             "timestamp": "2026-11-15T12:00:00-05:00", "quote_age_seconds": 0.0,
         }):
        pred = Predictor(settings=settings)
        with mock.patch.object(pred.arm7, "predict_batch", return_value=strong_buy_batch):
            # Stale bundle + MODEL_GATE_ENABLED=True -> must block BUY to HOLD
            sigs_stale = pred.predict_all(symbols=["SPY", "AAPL"])
            assert all("[ARM7-PROMOTED]" in s.reason and "BLOCKED[arm7_stale]" in s.reason and s.action == "HOLD" for s in sigs_stale)

            # Fresh bundle + favorable regime -> BUY passes through cleanly
            pred.arm7.bundle["trained_at"] = dt.date.today().isoformat()
            sigs_ok = pred.predict_all(symbols=["SPY", "AAPL"])
            assert all(s.action == "BUY" and "[ARM7-PROMOTED]" in s.reason for s in sigs_ok)

            # Fresh bundle + macro regime blocking new entries -> must fail closed to HOLD
            with mock.patch("predictor.get_macro_benchmark_indicators", return_value={
                "adx": 15.0, "vix": 35.0, "spy_price": 450.0, "spy_sma50": 480.0,
                "sma50_slope": -0.5, "regime": "BEAR", "allows_new_entries": False,
                "regime_reason": "VIX > 30 veto", "timestamp": "2026-11-15T12:00:00-05:00", "quote_age_seconds": 0.0,
            }):
                sigs_macro = pred.predict_all(symbols=["SPY", "AAPL"])
                assert all("BLOCKED[BEAR]" in s.reason and s.action == "HOLD" for s in sigs_macro)


def test_evaluate_option_c_shadow_arm7_zero_overlap_preserves_context():
    rows = [
        {
            "symbol": "SPY",
            "bar_date": "2026-11-02",
            "timestamp": "2026-11-02T15:00:00Z",
            "incumbent": {"ensemble_conf": 0.58, "rf_prob": 0.60, "lstm_prob": 0.56},
            "shadow_v20260927": {"ensemble_conf": 0.52, "rf_prob": 0.52, "lstm_prob": 0.52},
            "realized_outcome": {"evaluated": True, "binary_label": 1, "realized_return": 0.015},
        },
        {
            "symbol": "AAPL",
            "bar_date": "2026-11-02",
            "timestamp": "2026-11-02T15:00:00Z",
            "incumbent": {"ensemble_conf": 0.45, "rf_prob": 0.44, "lstm_prob": 0.46},
            "shadow_v20260927": {"ensemble_conf": 0.48, "rf_prob": 0.48, "lstm_prob": 0.48},
            "realized_outcome": {"evaluated": True, "binary_label": 0, "realized_return": -0.010},
        },
    ]
    summary = evaluate_shadow_dataset(rows, symbols=["SPY", "AAPL"], shadow_key="shadow_arm7")
    assert summary["counts"]["matured_all_symbol_dates"] == 2
    assert summary["counts"]["shadow_key_unique_pairs"] == 0
    assert summary["counts"]["matured_symbol_dates"] == 0
    assert summary["incumbent_full_baseline"]["n"] == 2
    md = render_markdown_report(summary, {"pending_horizon": 0, "missing_market_bar": 0})
    assert "Total matured pairs across log (all models" in md
    assert "No `shadow_arm7` live/paper inference pairs have been logged yet" in md
    assert "Incumbent Full-Log Reference" in md
