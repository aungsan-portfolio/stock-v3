"""
arm7_pooled_engine.py — Arm 7 Pooled Calibrated Gradient-Boosting Engine (Shadow Candidate).

Architecture validated in the Nov 2026 Offline Ablation (`POOLED_ML_UPGRADE_EXPERIMENT_20261115.md`):
- Features (44 total):
  * 14 core close-normalized trend/oscillator/volatility indicators
  *  6 regime features (volatility ratio, momentum, ts_rank, dist_high)
  *  4 SPY market-relative strength features
  *  9 microstructure features (close_loc, volume_imbalance, gap_pct, efficiency, etc.)
  *  7 within-date cross-sectional percentile ranks (`xs_rank_*`)
  *  4 causal CBOE VIX & Volatility Risk Premium (`vix_level`, `vix_ret_5d`, `vix_sma20_ratio`, `vix_vrp`)
  (Candlestick binary flags intentionally excluded to eliminate tree split sparsity.)
- Target: Volatility-normalized path-aware Triple Barrier (`2.0 * ATR%` TP vs `1.0 * ATR%` SL, `horizon=5` bars).
- Models: Pooled HistGradientBoostingClassifier + Pooled Regularized XGBClassifier.
- Calibration: Out-of-fold walk-forward Platt scaling (zero lookahead / zero in-sample calibration bias).

Safety invariants:
- Read-only with respect to legacy incumbent models (`models/rf_models.joblib`, `lstm_checkpoint.pt`).
- Uses isolated `SimpleNamespace` feature settings; never mutates global `config.USE_*` flags.
- Atomic model saves (`temp -> os.replace`) and fail-safe runtime prediction helpers.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

import config
import eval_metrics
from ai_engine import _subsample_train_indices
from data_manager import (
    _MARKET_REL_FEATURE_COLS,
    _MICRO_FEATURE_COLS,
    _REGIME_FEATURE_COLS,
    build_features,
    make_labels,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "arm7_v1"

BASE_14_COLS: List[str] = [
    "sma_cross", "dist_ema", "rsi", "macd", "macd_sig", "macd_hist",
    "bb_pct", "atr_pct", "vol_ratio", "ret_1d", "ret_5d", "ret_20d",
    "dist_sma20", "dist_sma50",
]

XS_RANK_SOURCE_COLS: List[str] = [
    "ret_5d", "ret_20d", "rel_ret_short", "vol_ratio",
    "rsi", "dist_high", "realized_vol",
]
XS_RANK_COLS: List[str] = [f"xs_rank_{c}" for c in XS_RANK_SOURCE_COLS]
MACRO_VIX_COLS: List[str] = ["vix_level", "vix_ret_5d", "vix_sma20_ratio", "vix_vrp"]

ARM7_FEATURE_COLS: List[str] = (
    BASE_14_COLS
    + list(_REGIME_FEATURE_COLS)
    + list(_MARKET_REL_FEATURE_COLS)
    + list(_MICRO_FEATURE_COLS)
    + XS_RANK_COLS
    + MACRO_VIX_COLS
)

# Leveraged / inverse ETPs to exclude when auto-selecting liquid training peers
_EXCLUDED_INVERSE_ETPS = {
    "AAPD", "SQQQ", "SPXU", "SDS", "QID", "SOXS", "TZA", "SDOW", "DRIP", "SBIT",
    "LABD", "UVXY", "VIXY", "TSLS", "NVDQ", "MSTZ", "BITI",
}

# Supplementary liquid large-caps if additional clean candidates beyond model_metrics.json are needed
_SUPPLEMENTAL_LIQUID_PEERS = [
    "MSFT", "AAPL", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "NFLX", "AMD",
    "COST", "JPM", "BAC", "XOM", "UNH", "V", "SPY", "QQQ", "VTI", "XLV",
    "CAT", "LLY", "CVX", "XLP", "XLE", "XLK", "XLF", "XLU", "SOXX", "PLTR",
    "MA", "HD", "PG", "JNJ", "WMT", "MRK", "ABBV", "PEP", "KO", "ORCL",
    "CRM", "ADBE", "CSCO", "ACN", "MCD", "TMO", "ABT", "DHR", "NKE", "TXN",
    "QCOM", "INTC", "MU", "AMAT", "LRCX", "KLAC", "PANW", "CRWD", "NOW", "UBER",
    "GS", "MS", "WFC", "C", "BLK", "SCHW", "AXP", "BKNG", "LOW", "TGT",
    "BA", "GE", "HON", "UNP", "UPS", "RTX", "LMT", "DE", "COP", "SLB",
    "EOG", "PM", "MO", "DIS", "CMCSA", "T", "VZ", "NEE", "SO", "DUK",
    "PFE", "BMY", "GILD", "AMGN", "ISRG", "SYK", "MDT", "CI", "ELV", "SBUX",
    "ADP", "INTU", "PYPL", "SQ", "SHOP", "ZM", "SNOW", "ARM", "SMCI", "ANET",
]


def _normalize_date_index(idx: pd.Index) -> pd.DatetimeIndex:
    ts = pd.to_datetime(idx)
    if getattr(ts, "tz", None) is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def build_arm7_feature_cfg(base_cfg: Any = None) -> types.SimpleNamespace:
    """Create isolated config namespace for Arm 7 feature extraction without mutating global config."""
    src = base_cfg or config
    attrs = {k: getattr(src, k) for k in dir(src) if k.isupper()}
    ns = types.SimpleNamespace(**attrs)
    ns.USE_REGIME_FEATURES = True
    ns.USE_MARKET_RELATIVE_FEATURES = True
    ns.USE_CANDLESTICK_FEATURES = False
    ns.USE_MICRO_FEATURES = True
    return ns


def compute_atr_triple_barrier(
    df: pd.DataFrame,
    horizon: int = 5,
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
) -> Tuple[pd.Series, pd.Series]:
    """Volatility-normalized path-aware triple barrier using ATR% at entry bar `t`.

    TP = entry * (1 + tp_mult * atr_pct[t]), SL = entry * (1 - sl_mult * atr_pct[t]).
    Same-bar TP & SL touch resolves pessimistically in favor of SL (label=0).
    Returns `(binary_label, realized_barrier_return)` aligned to `df.index`.
    """
    close = df["Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    atr_pct = df["atr_pct"].to_numpy(dtype=float)
    n = len(close)

    labels = np.full(n, np.nan, dtype=float)
    rets = np.full(n, np.nan, dtype=float)

    for t in range(n - horizon):
        entry = close[t]
        vol = atr_pct[t]
        if entry <= 0 or not np.isfinite(vol) or vol <= 0:
            continue
        tp_r = float(np.clip(tp_mult * vol, 0.004, 0.25))
        sl_r = float(np.clip(sl_mult * vol, 0.002, 0.15))
        upper = entry * (1.0 + tp_r)
        lower = entry * (1.0 - sl_r)

        hit = None
        exit_ret = close[t + horizon] / entry - 1.0
        for k in range(t + 1, t + horizon + 1):
            hit_stop = low[k] <= lower
            hit_tp = high[k] >= upper
            if hit_tp and not hit_stop:
                hit = 1.0
                exit_ret = tp_r
                break
            if hit_stop:
                hit = 0.0
                exit_ret = -sl_r
                break

        if hit is None:
            hit = 1.0 if exit_ret > 0.0 else 0.0
        labels[t] = hit
        rets[t] = exit_ret

    return (
        pd.Series(labels, index=df.index, dtype="float64"),
        pd.Series(rets, index=df.index, dtype="float64"),
    )


def prepare_macro_vix_frame(
    vix_df: Optional[pd.DataFrame], spy_df: pd.DataFrame
) -> pd.DataFrame:
    """Create strictly causal date-indexed macro VIX & Volatility Risk Premium features."""
    spy_dates = _normalize_date_index(spy_df.index)
    spy_close = pd.Series(spy_df["Close"].to_numpy(dtype=float), index=spy_dates)
    spy_close = spy_close[~spy_close.index.duplicated(keep="last")].sort_index()
    spy_rvol = spy_close.pct_change(1).rolling(20).std() * np.sqrt(252.0) * 100.0

    macro = pd.DataFrame(index=spy_close.index)
    if vix_df is not None and not vix_df.empty and "Close" in vix_df.columns:
        v_dates = _normalize_date_index(vix_df.index)
        v_close = pd.Series(vix_df["Close"].to_numpy(dtype=float), index=v_dates)
        v_close = v_close[~v_close.index.duplicated(keep="last")].sort_index()
        v_close = v_close.reindex(macro.index).ffill()
        v_sma20 = v_close.rolling(20).mean().replace(0.0, np.nan)
        macro["vix_level"] = v_close
        macro["vix_ret_5d"] = v_close.pct_change(5)
        macro["vix_sma20_ratio"] = v_close / v_sma20 - 1.0
        macro["vix_vrp"] = v_close - spy_rvol
    else:
        macro["vix_level"] = spy_rvol
        macro["vix_ret_5d"] = spy_rvol.pct_change(5)
        macro["vix_sma20_ratio"] = 0.0
        macro["vix_vrp"] = 0.0

    return macro


def build_arm7_training_panel(
    raw_bundle: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    vix_df: Optional[pd.DataFrame],
    horizon: int = 5,
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
    min_symbol_rows: int = 120,
    cfg: Any = None,
) -> pd.DataFrame:
    """Build full historical training/evaluation panel with 44 features and both labels."""
    feat_cfg = build_arm7_feature_cfg(cfg)
    base_33 = BASE_14_COLS + list(_REGIME_FEATURE_COLS) + list(_MARKET_REL_FEATURE_COLS) + list(_MICRO_FEATURE_COLS)
    macro_df = prepare_macro_vix_frame(vix_df, spy_df)

    parts: List[pd.DataFrame] = []
    for sym, df in sorted(raw_bundle.items()):
        try:
            feat = build_features(df, market_df=spy_df, cfg=feat_cfg)
            if len(feat) < min_symbol_rows:
                continue
            y_bin = make_labels(feat, horizon=horizon, mode="binary")
            fwd_ret = feat["Close"].shift(-horizon) / feat["Close"] - 1.0
            y_atr, ret_atr = compute_atr_triple_barrier(
                feat, horizon=horizon, tp_mult=tp_mult, sl_mult=sl_mult
            )

            sub = feat[base_33].copy()
            sub["date"] = _normalize_date_index(feat.index)
            sub["symbol"] = sym
            sub["y_binary"] = y_bin
            sub["fwd_ret"] = fwd_ret
            sub["y_atr_tb"] = y_atr
            sub["ret_atr_tb"] = ret_atr

            sub = sub.join(macro_df, on="date")
            req_cols = base_33 + MACRO_VIX_COLS + ["y_binary", "fwd_ret", "y_atr_tb", "ret_atr_tb"]
            sub = sub.dropna(subset=req_cols)
            if len(sub) < min_symbol_rows:
                continue
            parts.append(sub.reset_index(drop=True))
        except Exception as exc:
            logger.debug("Arm7 panel build skipped %s: %s", sym, exc)

    if not parts:
        raise RuntimeError("No valid symbol frames built for Arm 7 panel")

    panel = pd.concat(parts, ignore_index=True)
    for src_col in XS_RANK_SOURCE_COLS:
        panel[f"xs_rank_{src_col}"] = panel.groupby("date")[src_col].rank(pct=True)

    panel.sort_values(["date", "symbol"], inplace=True, kind="stable")
    panel.reset_index(drop=True, inplace=True)
    return panel


def iter_purged_date_folds(dates: np.ndarray, n_splits: int = 5, purge: int = 5):
    """Yield `(train_mask, test_mask, fold_id)` split strictly on unique dates with purge gap."""
    uniq = np.unique(dates)
    n = len(uniq)
    test_size = n // (n_splits + 1)
    if test_size < 5:
        raise ValueError(f"Insufficient unique dates ({n}) for {n_splits} folds")

    for k in range(1, n_splits + 1):
        lo = k * test_size
        hi = (k + 1) * test_size
        test_lo = uniq[lo]
        test_hi = uniq[hi] if (k < n_splits and hi < n) else None

        test_mask = (dates >= test_lo) if test_hi is None else ((dates >= test_lo) & (dates < test_hi))
        purge_idx = max(0, lo - purge)
        purge_date = uniq[purge_idx]
        train_mask = dates < purge_date
        if train_mask.any() and test_mask.any():
            yield train_mask, test_mask, k


def hist_gbm_factory() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=400,
        max_leaf_nodes=31,
        min_samples_leaf=150,
        l2_regularization=2.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
    )


def xgb_factory():
    import xgboost as xgb
    return xgb.XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=50,
        reg_lambda=5.0,
        eval_metric="logloss",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )


class DampedPlattScaler:
    """Monotonic log-odds calibrator with floored slope and exact OOF prior alignment."""

    def __init__(self, slope: float, intercept: float):
        self.slope = float(slope)
        self.intercept = float(intercept)

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        z = self.slope * np.asarray(logits, dtype=float).ravel() + self.intercept
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        return np.column_stack([1.0 - p, p])


def fit_platt_calibrator(
    raw_probs: np.ndarray,
    y: np.ndarray,
    min_slope: float = 0.50,
    max_slope: float = 1.50,
) -> Optional[DampedPlattScaler]:
    """Fit 1D Platt scaler with floored temperature slope (prevents flat collapse) and matched prior."""
    if len(np.unique(y)) < 2 or len(y) < 30:
        return None
    clipped = np.clip(raw_probs, 1e-4, 1.0 - 1e-4)
    logits = np.log(clipped / (1.0 - clipped))
    lr = LogisticRegression(C=1.0, solver="lbfgs")
    lr.fit(logits.reshape(-1, 1), y)

    slope = float(np.clip(lr.coef_[0][0], min_slope, max_slope))
    target_mean = float(np.mean(y))
    lo, hi = -8.0, 8.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        z = slope * logits + mid
        est_mean = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))))
        if est_mean < target_mean:
            lo = mid
        else:
            hi = mid
    return DampedPlattScaler(slope=slope, intercept=0.5 * (lo + hi))


def apply_platt(calibrator: Optional[Any], raw_probs: np.ndarray) -> np.ndarray:
    if calibrator is None:
        return np.asarray(raw_probs, dtype=float)
    clipped = np.clip(raw_probs, 1e-4, 1.0 - 1e-4)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def gather_candidate_symbols(max_candidates: int = 240) -> List[str]:
    """Collect prioritized candidate symbols starting with Watchlist, Shadow, and Sector Benchmarks."""
    core: List[str] = []
    seen = set()
    htb = set(getattr(config, "HTB_SHORT_BLACKLIST", set()))

    def _add(sym: str) -> None:
        s = str(sym).strip().upper()
        if not s or s in seen or s in _EXCLUDED_INVERSE_ETPS or s in htb or "." in s or "/" in s:
            return
        seen.add(s)
        core.append(s)

    for s in getattr(config, "WATCHLIST", []):
        _add(s)
    for s in getattr(config, "SHADOW_MONITOR", []):
        _add(s)
    for s in getattr(config, "SECTOR_BENCHMARKS", ()):
        _add(s)
    for s in getattr(config, "FULL_MARKET_CORE_SYMBOLS", []):
        _add(s)
    for s in _SUPPLEMENTAL_LIQUID_PEERS:
        _add(s)

    try:
        data = json.loads(Path(config.MODEL_METRICS_FILE).read_text(encoding="utf-8"))
        for s in sorted(data.get("rf", {}).keys()):
            _add(s)
            if len(core) >= max_candidates:
                break
    except Exception:
        pass

    return core[:max_candidates]


def screen_liquid_bundle(
    raw_bundle: Dict[str, pd.DataFrame],
    core_symbols: List[str],
    target_size: int = 108,
    min_rows: int = 350,
    min_price: float = 5.0,
    min_avg_volume: float = 350_000.0,
) -> Dict[str, pd.DataFrame]:
    """Select up to `target_size` valid liquid symbols, preserving all valid `core_symbols`."""
    selected: Dict[str, pd.DataFrame] = {}
    core_set = {s.upper() for s in core_symbols}

    for sym in core_symbols:
        df = raw_bundle.get(sym)
        if df is not None and len(df) >= 280:
            selected[sym] = df

    if len(selected) >= target_size:
        return dict(list(selected.items())[:target_size])

    scored_peers: List[Tuple[float, str, pd.DataFrame]] = []
    for sym, df in raw_bundle.items():
        if sym in selected or sym in core_set or sym in _EXCLUDED_INVERSE_ETPS:
            continue
        if df is None or len(df) < min_rows or "Close" not in df.columns or "Volume" not in df.columns:
            continue
        tail = df.tail(20)
        latest_px = float(tail["Close"].iloc[-1])
        avg_vol = float(tail["Volume"].mean())
        med_dollar_vol = float((tail["Close"] * tail["Volume"]).median())
        if not np.isfinite(latest_px) or not np.isfinite(avg_vol) or not np.isfinite(med_dollar_vol):
            continue
        if latest_px < min_price or avg_vol < min_avg_volume:
            continue
        scored_peers.append((med_dollar_vol, sym, df))

    scored_peers.sort(key=lambda item: item[0], reverse=True)
    for _, sym, df in scored_peers:
        if len(selected) >= target_size:
            break
        selected[sym] = df

    return selected


def _tradeability_metrics(rets: np.ndarray, mask: np.ndarray, cost_bps: float = 5.0) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"trades": 0, "hit": None, "mean_net": None, "med_net": None, "pf": None}
    net = rets[mask] - (cost_bps / 10000.0)
    wins = float(net[net > 0].sum())
    losses = float(abs(net[net < 0].sum()))
    pf = (wins / losses) if losses > 0 else None
    return {
        "trades": n,
        "hit": round(float((net > 0).mean()), 4),
        "mean_net": round(float(np.mean(net)), 5),
        "med_net": round(float(np.median(net)), 5),
        "pf": round(pf, 3) if pf is not None else None,
    }


def train_arm7_bundle(
    panel: pd.DataFrame,
    n_splits: int = 5,
    purge: int = 5,
    horizon: int = 5,
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
    hgb_factory: Callable = hist_gbm_factory,
    xgb_factory_fn: Callable = xgb_factory,
) -> Tuple[dict, dict]:
    """Train Arm 7 (HGB + XGB + leak-free walk-forward OOF Platt calibrators) & compute OOS metrics."""
    X_all = panel[ARM7_FEATURE_COLS].to_numpy(dtype=np.float32)
    y_all = panel["y_atr_tb"].to_numpy(dtype=int)
    ret_all = panel["ret_atr_tb"].to_numpy(dtype=float)
    dates_all = panel["date"].to_numpy()
    syms_all = panel["symbol"].to_numpy()

    oof_y: List[np.ndarray] = []
    oof_hgb_raw: List[np.ndarray] = []
    oof_xgb_raw: List[np.ndarray] = []
    oof_hgb_cal: List[np.ndarray] = []
    oof_xgb_cal: List[np.ndarray] = []
    oof_ret: List[np.ndarray] = []
    oof_dates: List[np.ndarray] = []
    oof_syms: List[np.ndarray] = []

    # Step A: Purged walk-forward CV for honest OOS metrics + unbiased OOF logits for calibration
    for train_mask, test_mask, _fold in iter_purged_date_folds(dates_all, n_splits=n_splits, purge=purge):
        tr_idx = np.where(train_mask)[0]
        te_idx = np.where(test_mask)[0]
        uniq_tr = np.unique(dates_all[tr_idx])

        # Nested causal calibration inside fold to measure exact OOS calibrated ensemble behavior
        if len(uniq_tr) >= 60:
            split_i = int(len(uniq_tr) * 0.80)
            cal_start = uniq_tr[split_i]
            fit_end = uniq_tr[max(0, split_i - purge)]
            sub_fit_mask = train_mask & (dates_all < fit_end)
            sub_cal_mask = train_mask & (dates_all >= cal_start)
            sub_order = np.argsort(dates_all[sub_fit_mask], kind="stable")
            sub_fit_idx = np.where(sub_fit_mask)[0][sub_order][
                _subsample_train_indices(int(sub_fit_mask.sum()), horizon)
            ]
            sub_cal_idx = np.where(sub_cal_mask)[0]

            if len(np.unique(y_all[sub_fit_idx])) >= 2 and len(sub_cal_idx) >= 30:
                m_hgb_c = hgb_factory().fit(X_all[sub_fit_idx], y_all[sub_fit_idx])
                m_xgb_c = xgb_factory_fn().fit(X_all[sub_fit_idx], y_all[sub_fit_idx])
                cal_hgb = fit_platt_calibrator(eval_metrics.proba_pos(m_hgb_c, X_all[sub_cal_idx]), y_all[sub_cal_idx])
                cal_xgb = fit_platt_calibrator(eval_metrics.proba_pos(m_xgb_c, X_all[sub_cal_idx]), y_all[sub_cal_idx])
            else:
                cal_hgb, cal_xgb = None, None
        else:
            cal_hgb, cal_xgb = None, None

        order = np.argsort(dates_all[tr_idx], kind="stable")
        fit_idx = tr_idx[order][_subsample_train_indices(len(order), horizon)]
        if len(np.unique(y_all[fit_idx])) < 2:
            continue

        m_hgb = hgb_factory().fit(X_all[fit_idx], y_all[fit_idx])
        m_xgb = xgb_factory_fn().fit(X_all[fit_idx], y_all[fit_idx])

        p_hgb = eval_metrics.proba_pos(m_hgb, X_all[te_idx])
        p_xgb = eval_metrics.proba_pos(m_xgb, X_all[te_idx])
        if p_hgb is None or p_xgb is None:
            continue

        oof_y.append(y_all[te_idx])
        oof_hgb_raw.append(p_hgb)
        oof_xgb_raw.append(p_xgb)
        oof_hgb_cal.append(apply_platt(cal_hgb, p_hgb))
        oof_xgb_cal.append(apply_platt(cal_xgb, p_xgb))
        oof_ret.append(ret_all[te_idx])
        oof_dates.append(dates_all[te_idx])
        oof_syms.append(syms_all[te_idx])

    if not oof_y:
        raise RuntimeError("Purged CV produced zero valid OOF folds")

    yt = np.concatenate(oof_y)
    ph_raw = np.concatenate(oof_hgb_raw)
    px_raw = np.concatenate(oof_xgb_raw)
    yp = 0.5 * (np.concatenate(oof_hgb_cal) + np.concatenate(oof_xgb_cal))
    rets = np.concatenate(oof_ret)
    d_arr = np.concatenate(oof_dates)
    s_arr = np.concatenate(oof_syms)

    base_rate = float(np.mean(yt))
    auc = eval_metrics.safe_auc(yt, yp)
    pr_auc = eval_metrics.safe_pr_auc(yt, yp)
    brier = eval_metrics.safe_brier(yt, yp)

    thresholds = {}
    for thr in (0.50, 0.55, 0.60):
        prec, n_at = eval_metrics.precision_at_threshold(yt, yp, thr)
        lift = (prec / base_rate) if (prec is not None and base_rate > 0) else None
        thresholds[f"{thr:.2f}"] = {
            "precision": eval_metrics.round4(prec),
            "n_signals": int(n_at),
            "lift": round(lift, 4) if lift is not None else None,
            "trade_5bps": _tradeability_metrics(rets, yp >= thr, cost_bps=5.0),
        }

    df_tmp = pd.DataFrame({"date": d_arr, "prob": yp, "ret": rets})
    top3_idx = df_tmp.groupby("date")["prob"].nlargest(3).index.get_level_values(1).to_numpy()
    top3_mask = np.zeros(len(yp), dtype=bool)
    top3_mask[top3_idx] = True
    top3_trade = _tradeability_metrics(rets, top3_mask, cost_bps=5.0)

    sym_aucs = []
    for sym in np.unique(s_arr):
        a = eval_metrics.safe_auc(yt[s_arr == sym], yp[s_arr == sym])
        if a is not None:
            sym_aucs.append(a)

    # Step B: Fit global Platt calibrators strictly on leak-free Walk-Forward OOF logits
    final_hgb_platt = fit_platt_calibrator(ph_raw, yt)
    final_xgb_platt = fit_platt_calibrator(px_raw, yt)

    # Step C: Fit final base estimators on the full strided panel up to latest date
    full_order = np.argsort(dates_all, kind="stable")
    full_keep = full_order[_subsample_train_indices(len(full_order), horizon)]
    final_hgb = hgb_factory().fit(X_all[full_keep], y_all[full_keep])
    final_xgb = xgb_factory_fn().fit(X_all[full_keep], y_all[full_keep])

    top_feats: List[Tuple[str, float]] = []
    if hasattr(final_xgb, "feature_importances_"):
        pairs = sorted(zip(ARM7_FEATURE_COLS, final_xgb.feature_importances_.tolist()), key=lambda x: x[1], reverse=True)
        top_feats = [(f, round(v, 4)) for f, v in pairs[:15]]

    trained_date = dt.date.today().isoformat()
    vintage = f"arm7_{trained_date.replace('-', '')}"
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "vintage": vintage,
        "trained_at": trained_date,
        "feature_cols": list(ARM7_FEATURE_COLS),
        "horizon_bars": int(horizon),
        "tp_atr_mult": float(tp_mult),
        "sl_atr_mult": float(sl_mult),
        "universe_symbols": sorted(panel["symbol"].unique().tolist()),
        "hgb_model": final_hgb,
        "xgb_model": final_xgb,
        "hgb_platt": final_hgb_platt,
        "xgb_platt": final_xgb_platt,
    }
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "vintage": vintage,
        "trained_at": trained_date,
        "n_symbols": int(panel["symbol"].nunique()),
        "n_panel_rows": int(len(panel)),
        "n_train_strided_rows": int(len(full_keep)),
        "date_min": str(panel["date"].min())[:10],
        "date_max": str(panel["date"].max())[:10],
        "n_oos": int(len(yt)),
        "base_rate": round(base_rate, 4),
        "pooled_auc": eval_metrics.round4(auc),
        "pr_auc": eval_metrics.round4(pr_auc),
        "brier": eval_metrics.round4(brier),
        "per_symbol_median_auc": round(float(np.median(sym_aucs)), 4) if sym_aucs else None,
        "pct_symbols_auc_gt_055": round(float(np.mean(np.array(sym_aucs) > 0.55)), 4) if sym_aucs else None,
        "thresholds": thresholds,
        "top3_per_day_5bps": top3_trade,
        "top_features": top_feats,
    }
    return bundle, metrics


def save_arm7_bundle(
    bundle: dict,
    metrics: dict,
    bundle_path: Optional[Path] = None,
    metrics_path: Optional[Path] = None,
) -> Path:
    """Persist Arm 7 bundle and metrics atomically using temp-file + os.replace."""
    bpath = Path(bundle_path or config.ARM7_BUNDLE_FILE)
    mpath = Path(metrics_path or config.ARM7_METRICS_FILE)
    bpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.parent.mkdir(parents=True, exist_ok=True)

    tmp_b = bpath.with_suffix(".joblib.tmp")
    joblib.dump(bundle, tmp_b, compress=3)
    os.replace(tmp_b, bpath)

    sha = hashlib.sha256(bpath.read_bytes()).hexdigest()
    metrics_out = dict(metrics)
    metrics_out["bundle_sha256"] = sha
    metrics_out["bundle_file"] = bpath.name

    tmp_m = mpath.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    os.replace(tmp_m, mpath)
    return bpath


class StockArm7Engine:
    """Runtime inference wrapper for the Arm 7 Pooled Calibrated HGB+XGB Candidate."""

    def __init__(self, settings=None, bundle_path: Optional[Path] = None):
        self.cfg = settings or config.get_settings()
        self.bundle_path = Path(
            bundle_path if bundle_path is not None else getattr(self.cfg, "ARM7_BUNDLE_FILE", config.ARM7_BUNDLE_FILE)
        )
        self.bundle: Optional[dict] = None
        self.loaded: bool = False

    def load(self) -> bool:
        if not self.bundle_path.exists():
            logger.debug("[ARM7] Bundle not found at %s; Arm 7 inactive.", self.bundle_path)
            self.loaded = False
            return False
        try:
            payload = joblib.load(self.bundle_path)
            if not isinstance(payload, dict) or payload.get("feature_cols") != ARM7_FEATURE_COLS:
                logger.warning("[ARM7] Feature schema mismatch in %s; refusing to load.", self.bundle_path)
                self.loaded = False
                return False
            if payload.get("hgb_model") is None or payload.get("xgb_model") is None:
                logger.warning("[ARM7] Missing HGB or XGB model in %s", self.bundle_path)
                self.loaded = False
                return False
            self.bundle = payload
            self.loaded = True
            logger.info(
                "[ARM7] Loaded pooled shadow bundle %s (%d trained symbols, 44 features)",
                payload.get("vintage", "unknown"),
                len(payload.get("universe_symbols", [])),
            )
            return True
        except Exception as exc:
            logger.warning("[ARM7] Failed loading bundle %s: %s", self.bundle_path, exc)
            self.loaded = False
            return False

    def evaluate_gate(
        self, max_age_days: Optional[int] = None, now: Optional[dt.date] = None
    ) -> Tuple[bool, str, str]:
        """Fail-closed staleness and health check for promoted Arm 7 usage."""
        if not self.loaded or not isinstance(self.bundle, dict):
            return False, "Arm 7 bundle not loaded", "arm7_missing"
        trained_at = self.bundle.get("trained_at")
        if not trained_at:
            return False, "Arm 7 missing trained_at metadata", "arm7_missing"
        try:
            trained_dt = dt.date.fromisoformat(str(trained_at)[:10])
        except ValueError:
            return False, f"Invalid Arm 7 trained_at: {trained_at}", "arm7_invalid"
        limit = int(config.MODEL_MAX_AGE_DAYS if max_age_days is None else max_age_days)
        if now is not None:
            eval_date = now.date() if isinstance(now, dt.datetime) else now
        else:
            import model_metrics
            eval_date = model_metrics._session_today()
        age = (eval_date - trained_dt).days
        if age > limit:
            return False, f"Arm 7 bundle age {age}d > limit {limit}d", "arm7_stale"
        return True, "ok", "ok"

    def predict_batch(
        self,
        symbol_dfs: Dict[str, pd.DataFrame],
        spy_df: Optional[pd.DataFrame] = None,
        vix_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, dict]:
        """Score a batch of symbols simultaneously so cross-sectional ranks are exact per bar date."""
        if not self.loaded or self.bundle is None or not symbol_dfs:
            return {}

        if spy_df is None or spy_df.empty:
            spy_df = symbol_dfs.get("SPY")
        if spy_df is None or spy_df.empty:
            logger.debug("[ARM7] SPY benchmark missing; skipping Arm 7 batch inference.")
            return {}

        feat_cfg = build_arm7_feature_cfg(self.cfg)
        base_33 = BASE_14_COLS + list(_REGIME_FEATURE_COLS) + list(_MARKET_REL_FEATURE_COLS) + list(_MICRO_FEATURE_COLS)
        macro_df = prepare_macro_vix_frame(vix_df, spy_df)
        vix_available = vix_df is not None and not vix_df.empty

        latest_rows: List[dict] = []
        for sym, df in symbol_dfs.items():
            if df is None or df.empty:
                continue
            try:
                feat = build_features(df, market_df=spy_df, cfg=feat_cfg)
                if feat.empty or any(c not in feat.columns for c in base_33):
                    continue
                last_idx = feat.index[-1]
                bar_dt = _normalize_date_index(pd.DatetimeIndex([last_idx]))[0]
                row = feat.iloc[-1][base_33].to_dict()
                row["symbol"] = sym
                row["date"] = bar_dt
                row["bar_date_str"] = bar_dt.strftime("%Y-%m-%d")

                # Match causal macro row on or prior to bar_dt
                m_slice = macro_df.loc[:bar_dt]
                if m_slice.empty:
                    continue
                m_row = m_slice.iloc[-1]
                for mc in MACRO_VIX_COLS:
                    row[mc] = float(m_row[mc])

                if any(not np.isfinite(float(row[c])) for c in base_33 + MACRO_VIX_COLS):
                    continue
                latest_rows.append(row)
            except Exception as exc:
                logger.debug("[ARM7] Feature extraction failed for %s: %s", sym, exc)

        if not latest_rows:
            return {}

        batch_df = pd.DataFrame(latest_rows)
        date_counts = batch_df.groupby("date")["symbol"].transform("count")

        for src_col in XS_RANK_SOURCE_COLS:
            ranks = batch_df.groupby("date")[src_col].rank(pct=True)
            # Neutral 0.50 fallback if only 1 symbol exists on a date (avoids single-row 1.0 bias)
            batch_df[f"xs_rank_{src_col}"] = np.where(date_counts >= 2, ranks, 0.5)

        X = batch_df[ARM7_FEATURE_COLS].to_numpy(dtype=np.float32)
        hgb_raw = eval_metrics.proba_pos(self.bundle["hgb_model"], X)
        xgb_raw = eval_metrics.proba_pos(self.bundle["xgb_model"], X)
        if hgb_raw is None or xgb_raw is None:
            return {}

        hgb_cal = apply_platt(self.bundle.get("hgb_platt"), hgb_raw)
        xgb_cal = apply_platt(self.bundle.get("xgb_platt"), xgb_raw)
        ens = np.clip(0.5 * (hgb_cal + xgb_cal), 0.0, 1.0)

        buy_thr = float(getattr(self.cfg, "ARM7_BUY_THRESHOLD", config.ARM7_BUY_THRESHOLD))
        sell_thr = float(getattr(self.cfg, "ARM7_SELL_THRESHOLD", config.ARM7_SELL_THRESHOLD))
        vintage = str(self.bundle.get("vintage", "arm7_v1"))

        results: Dict[str, dict] = {}
        for i, row in batch_df.iterrows():
            conf = float(ens[i])
            if conf >= buy_thr:
                act = "BUY"
            elif conf <= sell_thr:
                act = "SELL"
            else:
                act = "HOLD"

            results[str(row["symbol"])] = {
                "vintage": vintage,
                "hgb_raw": round(float(hgb_raw[i]), 4),
                "xgb_raw": round(float(xgb_raw[i]), 4),
                "hgb_prob": round(float(hgb_cal[i]), 4),
                "xgb_prob": round(float(xgb_cal[i]), 4),
                "ensemble_conf": round(conf, 4),
                "action": act,
                "xs_peers": int(date_counts.iloc[i]),
                "vix_used": bool(vix_available),
                "bar_date": str(row["bar_date_str"]),
            }
        return results
