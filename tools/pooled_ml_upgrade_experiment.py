"""
tools/pooled_ml_upgrade_experiment.py — Offline Leakage-Safe Pooled ML Upgrade & Ablation Experiment.

Evaluates systematic ML upgrades on identical purged walk-forward out-of-sample folds
(global date axis, 5-bar purge gap = ML_HORIZON, causal probability calibration):

  Arm 0 : Per-Symbol RF baseline (current 40 features incl. candlesticks)
  Arm 1 : Pooled HistGBM (current 40 features w/ candlesticks)
  Arm 2 : Pooled HistGBM (pruned 24 features: candlesticks OFF)
  Arm 3 : Pooled HistGBM (+ Microstructure 9 features = 33 features)
  Arm 4 : Pooled HistGBM (+ Cross-Sectional Ranks + Macro VIX/VRP = 44 features)
  Arm 5 : Pooled XGBoost (regularized on Arm 4 features)
  Arm 6 : Calibrated Pooled Ensemble (50% HistGBM + 50% XGBoost + causal Platt scaling)
  Arm 7 : Execution-Aligned Target (ATR-Normalized Triple Barrier 2.0 ATR TP / 1.0 ATR SL)

Safety invariants:
- Strictly offline / read-only on production models (`models/`) and trading state (`data/`).
- Zero broker connection, zero order mutation, zero Phase C daytrade interaction.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
import eval_metrics
from ai_engine import _subsample_train_indices, build_rf
from arm7_pooled_engine import (
    ARM7_FEATURE_COLS,
    BASE_14_COLS,
    MACRO_VIX_COLS,
    XS_RANK_COLS,
    XS_RANK_SOURCE_COLS,
    apply_platt as _apply_platt,
    build_arm7_training_panel,
    compute_atr_triple_barrier,
    fit_platt_calibrator as _fit_platt_calibrator,
    hist_gbm_factory as _hist_gbm_factory,
    iter_purged_date_folds,
    prepare_macro_vix_frame as _prepare_macro_vix_frame,
    xgb_factory as _xgb_factory,
)
from data_manager import (
    _CANDLESTICK_FEATURE_COLS,
    _MARKET_REL_FEATURE_COLS,
    _MICRO_FEATURE_COLS,
    _REGIME_FEATURE_COLS,
    build_features,
    fetch_market_benchmark,
    fetch_ohlcv,
    get_feature_columns,
    make_labels,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("pooled_ml_upgrade")

DEFAULT_REPORT_MD = config.REPORTS_DIR / "POOLED_ML_UPGRADE_EXPERIMENT_20261115.md"
DEFAULT_REPORT_JSON = config.REPORTS_DIR / "POOLED_ML_UPGRADE_EXPERIMENT_20261115.json"
DEFAULT_OHLCV_CACHE = PROJECT_ROOT / "scratch" / "ml_upgrade_ohlcv_cache.pkl"


def resolve_universe(mode: str, max_symbols: int = 80) -> List[str]:
    """Return Watchlist-20 or an expanded liquid symbol universe from model_metrics.json."""
    watchlist = list(config.WATCHLIST)
    if mode == "watchlist":
        return watchlist
    try:
        data = json.loads(Path(config.MODEL_METRICS_FILE).read_text(encoding="utf-8"))
        all_syms = sorted(data.get("rf", {}).keys())
    except Exception:
        return watchlist

    ordered = list(watchlist)
    seen = set(ordered)
    for sym in all_syms:
        if sym not in seen:
            ordered.append(sym)
            seen.add(sym)
        if len(ordered) >= max_symbols:
            break
    return ordered[:max_symbols]


def load_or_fetch_ohlcv_bundle(
    symbols: List[str], period: str = "5y", cache_path: Optional[Path] = None, refresh: bool = False
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, Optional[pd.DataFrame]]:
    """Fetch 5y daily OHLCV for all symbols, SPY benchmark, and ^VIX (with optional scratch cache)."""
    if cache_path and cache_path.exists() and not refresh:
        try:
            with open(cache_path, "rb") as fh:
                payload = pickle.load(fh)
            if set(symbols).issubset(payload.get("raw", {}).keys()):
                logger.info("Loaded OHLCV bundle from cache (%d symbols)", len(payload["raw"]))
                return payload["raw"], payload["spy"], payload.get("vix")
        except Exception as exc:
            logger.warning("Failed reading OHLCV cache: %s", exc)

    raw: Dict[str, pd.DataFrame] = {}
    spy_df = fetch_market_benchmark(period=period)
    vix_df = None
    for vix_sym in ("^VIX", "VIX"):
        try:
            vix_df = fetch_ohlcv(vix_sym, period=period, interval="1d")
            if vix_df is not None and not vix_df.empty:
                break
        except Exception:
            continue

    for idx, sym in enumerate(symbols, start=1):
        try:
            df = fetch_ohlcv(sym, period=period, interval="1d")
            if df is not None and len(df) >= 200:
                raw[sym] = df
        except Exception as exc:
            logger.debug("Skipping %s fetch: %s", sym, exc)
        if idx % 20 == 0:
            logger.info("Fetched %d/%d symbols (%d valid)", idx, len(symbols), len(raw))

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump({"raw": raw, "spy": spy_df, "vix": vix_df}, fh)
        logger.info("Saved OHLCV bundle cache -> %s (%d symbols)", cache_path, len(raw))

    return raw, spy_df, vix_df


def build_master_panel(
    raw_bundle: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    vix_df: Optional[pd.DataFrame],
    horizon: int = 5,
    min_symbol_rows: int = 120,
) -> pd.DataFrame:
    """Build a unified panel DataFrame containing all feature groups and both targets."""
    saved_flags = (
        config.USE_REGIME_FEATURES,
        config.USE_MARKET_RELATIVE_FEATURES,
        config.USE_CANDLESTICK_FEATURES,
        config.USE_MICRO_FEATURES,
    )
    try:
        config.USE_REGIME_FEATURES = True
        config.USE_MARKET_RELATIVE_FEATURES = True
        config.USE_CANDLESTICK_FEATURES = True
        config.USE_MICRO_FEATURES = True
        all_feat_cols = get_feature_columns()

        macro_df = _prepare_macro_vix_frame(vix_df, spy_df)
        parts: List[pd.DataFrame] = []

        for sym, df in sorted(raw_bundle.items()):
            try:
                feat = build_features(df, market_df=spy_df, cfg=config)
                if len(feat) < min_symbol_rows:
                    continue
                y_bin = make_labels(feat, horizon=horizon, mode="binary")
                fwd_ret = feat["Close"].shift(-horizon) / feat["Close"] - 1.0
                y_atr, ret_atr = compute_atr_triple_barrier(feat, horizon=horizon, tp_mult=2.0, sl_mult=1.0)

                sub = feat[all_feat_cols].copy()
                sub["date"] = pd.to_datetime(feat.index).normalize()
                sub["symbol"] = sym
                sub["y_binary"] = y_bin
                sub["fwd_ret"] = fwd_ret
                sub["y_atr_tb"] = y_atr
                sub["ret_atr_tb"] = ret_atr

                # Join causal macro features by normalized trading date
                sub = sub.join(macro_df, on="date")
                req_cols = all_feat_cols + MACRO_VIX_COLS + ["y_binary", "fwd_ret", "y_atr_tb", "ret_atr_tb"]
                sub = sub.dropna(subset=req_cols)
                if len(sub) < min_symbol_rows:
                    continue
                parts.append(sub.reset_index(drop=True))
            except Exception as exc:
                logger.debug("Panel build skipped %s: %s", sym, exc)
    finally:
        (
            config.USE_REGIME_FEATURES,
            config.USE_MARKET_RELATIVE_FEATURES,
            config.USE_CANDLESTICK_FEATURES,
            config.USE_MICRO_FEATURES,
        ) = saved_flags

    if not parts:
        raise RuntimeError("No valid symbol frames built for master panel")

    panel = pd.concat(parts, ignore_index=True)

    # Cross-sectional percentile ranks computed STRICTLY within each trading date (zero future leak)
    for src_col in XS_RANK_SOURCE_COLS:
        panel[f"xs_rank_{src_col}"] = panel.groupby("date")[src_col].rank(pct=True)

    panel.sort_values(["date", "symbol"], inplace=True, kind="stable")
    panel.reset_index(drop=True, inplace=True)
    return panel


def run_pooled_cv_arm(
    panel: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    ret_col: str,
    model_builders: List[Tuple[str, Callable]],
    calibrate_platt: bool = False,
    n_splits: int = 5,
    purge: int = 5,
    horizon: int = 5,
) -> dict:
    """Evaluate a pooled model (or equal-weight ensemble) on purged walk-forward CV."""
    X_all = panel[feature_cols].to_numpy(dtype=np.float32)
    y_all = panel[target_col].to_numpy(dtype=int)
    ret_all = panel[ret_col].to_numpy(dtype=float)
    dates_all = panel["date"].to_numpy()
    syms_all = panel["symbol"].to_numpy()

    oof_y: List[np.ndarray] = []
    oof_p: List[np.ndarray] = []
    oof_r: List[np.ndarray] = []
    oof_d: List[np.ndarray] = []
    oof_s: List[np.ndarray] = []
    last_models: List[Tuple[str, object]] = []

    for train_mask, test_mask, _fold in iter_purged_date_folds(dates_all, n_splits=n_splits, purge=purge):
        tr_idx_all = np.where(train_mask)[0]
        te_idx = np.where(test_mask)[0]

        tr_dates = dates_all[tr_idx_all]
        uniq_tr_dates = np.unique(tr_dates)

        # Causal Platt calibration: fit models on first 80% of train dates (purged), calibrate on last 20%
        calibrators: List[Optional[LogisticRegression]] = []
        if calibrate_platt and len(uniq_tr_dates) >= 60:
            cal_split_idx = int(len(uniq_tr_dates) * 0.80)
            cal_start_date = uniq_tr_dates[cal_split_idx]
            fit_end_date = uniq_tr_dates[max(0, cal_split_idx - purge)]
            fit_mask_sub = train_mask & (dates_all < fit_end_date)
            cal_mask_sub = train_mask & (dates_all >= cal_start_date)

            fit_order = np.argsort(dates_all[fit_mask_sub], kind="stable")
            fit_idx = np.where(fit_mask_sub)[0][fit_order][_subsample_train_indices(int(fit_mask_sub.sum()), horizon)]
            cal_idx = np.where(cal_mask_sub)[0]

            for _, builder in model_builders:
                if len(np.unique(y_all[fit_idx])) < 2 or len(cal_idx) < 30:
                    calibrators.append(None)
                    continue
                m_sub = builder()
                m_sub.fit(X_all[fit_idx], y_all[fit_idx])
                p_cal = eval_metrics.proba_pos(m_sub, X_all[cal_idx])
                calibrators.append(_fit_platt_calibrator(p_cal, y_all[cal_idx]) if p_cal is not None else None)
        else:
            calibrators = [None for _ in model_builders]

        # Full purged-train fit (strided by horizon in chronological order)
        order = np.argsort(tr_dates, kind="stable")
        keep = order[_subsample_train_indices(len(order), horizon)]
        fit_full_idx = tr_idx_all[keep]
        if len(np.unique(y_all[fit_full_idx])) < 2:
            continue

        fold_probs: List[np.ndarray] = []
        fold_models: List[Tuple[str, object]] = []
        for (mname, builder), cal in zip(model_builders, calibrators):
            clf = builder()
            clf.fit(X_all[fit_full_idx], y_all[fit_full_idx])
            pp = eval_metrics.proba_pos(clf, X_all[te_idx])
            if pp is None:
                continue
            if calibrate_platt:
                pp = _apply_platt(cal, pp)
            fold_probs.append(pp)
            fold_models.append((mname, clf))

        if not fold_probs:
            continue
        blend_p = np.mean(fold_probs, axis=0)
        oof_y.append(y_all[te_idx])
        oof_p.append(blend_p)
        oof_r.append(ret_all[te_idx])
        oof_d.append(dates_all[te_idx])
        oof_s.append(syms_all[te_idx])
        last_models = fold_models

    return _summarize_oof(
        np.concatenate(oof_y),
        np.concatenate(oof_p),
        np.concatenate(oof_r),
        np.concatenate(oof_d),
        np.concatenate(oof_s),
        feature_cols,
        last_models,
    )


def run_per_symbol_rf_baseline(
    panel: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    ret_col: str,
    n_splits: int = 5,
    purge: int = 5,
    horizon: int = 5,
) -> dict:
    """Replicate per-symbol RF on the EXACT same purged date folds for apples-to-apples comparison."""
    X_all = panel[feature_cols].to_numpy(dtype=np.float32)
    y_all = panel[target_col].to_numpy(dtype=int)
    ret_all = panel[ret_col].to_numpy(dtype=float)
    dates_all = panel["date"].to_numpy()
    syms_all = panel["symbol"].to_numpy()

    oof_y, oof_p, oof_r, oof_d, oof_s = [], [], [], [], []
    uniq_syms = np.unique(syms_all)

    for train_mask, test_mask, _fold in iter_purged_date_folds(dates_all, n_splits=n_splits, purge=purge):
        for sym in uniq_syms:
            sym_tr = np.where(train_mask & (syms_all == sym))[0]
            sym_te = np.where(test_mask & (syms_all == sym))[0]
            if len(sym_tr) < 50 or len(sym_te) == 0:
                continue
            order = np.argsort(dates_all[sym_tr], kind="stable")
            keep = sym_tr[order[_subsample_train_indices(len(order), horizon)]]
            if len(np.unique(y_all[keep])) < 2:
                continue
            clf = build_rf()
            clf.fit(X_all[keep], y_all[keep])
            pp = eval_metrics.proba_pos(clf, X_all[sym_te])
            if pp is None:
                continue
            oof_y.append(y_all[sym_te])
            oof_p.append(pp)
            oof_r.append(ret_all[sym_te])
            oof_d.append(dates_all[sym_te])
            oof_s.append(syms_all[sym_te])

    return _summarize_oof(
        np.concatenate(oof_y),
        np.concatenate(oof_p),
        np.concatenate(oof_r),
        np.concatenate(oof_d),
        np.concatenate(oof_s),
        feature_cols,
        [],
    )


def _tradeability_slice(rets: np.ndarray, mask: np.ndarray, cost_bps: float = 5.0) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"trades": 0, "hit": None, "mean_net": None, "med_net": None, "pf": None}
    net = rets[mask] - (cost_bps / 10000.0)
    wins = net[net > 0].sum()
    losses = abs(net[net < 0].sum())
    pf = float(wins / losses) if losses > 0 else None
    return {
        "trades": n,
        "hit": round(float((net > 0).mean()), 4),
        "mean_net": round(float(np.mean(net)), 5),
        "med_net": round(float(np.median(net)), 5),
        "pf": round(pf, 3) if pf is not None else None,
    }


def _summarize_oof(
    yt: np.ndarray,
    yp: np.ndarray,
    rets: np.ndarray,
    dates: np.ndarray,
    syms: np.ndarray,
    feature_cols: List[str],
    last_models: List[Tuple[str, object]],
) -> dict:
    base_rate = float(np.mean(yt))
    auc = eval_metrics.safe_auc(yt, yp)
    pr_auc = eval_metrics.safe_pr_auc(yt, yp)
    brier = eval_metrics.safe_brier(yt, yp)

    thresholds = {}
    for thr in (0.50, 0.55, 0.60, 0.65):
        prec, n_at = eval_metrics.precision_at_threshold(yt, yp, thr)
        lift = (prec / base_rate) if (prec is not None and base_rate > 0) else None
        tr_5bps = _tradeability_slice(rets, yp >= thr, cost_bps=5.0)
        thresholds[f"{thr:.2f}"] = {
            "precision": eval_metrics.round4(prec),
            "n_signals": int(n_at),
            "lift": round(lift, 4) if lift is not None else None,
            "trade_5bps": tr_5bps,
        }

    # Top-3 per day cross-sectional ranking tradeability
    df_tmp = pd.DataFrame({"date": dates, "prob": yp, "ret": rets})
    top3_idx = df_tmp.groupby("date")["prob"].nlargest(3).index.get_level_values(1).to_numpy()
    top3_mask = np.zeros(len(yp), dtype=bool)
    top3_mask[top3_idx] = True
    top3_trade = _tradeability_slice(rets, top3_mask, cost_bps=5.0)
    all_trade = _tradeability_slice(rets, np.ones(len(yp), dtype=bool), cost_bps=5.0)

    per_sym_aucs = []
    for s in np.unique(syms):
        a = eval_metrics.safe_auc(yt[syms == s], yp[syms == s])
        if a is not None:
            per_sym_aucs.append(a)

    top_features: List[Tuple[str, float]] = []
    for mname, clf in last_models:
        if hasattr(clf, "feature_importances_"):
            imp = clf.feature_importances_
            pairs = sorted(zip(feature_cols, imp.tolist()), key=lambda x: x[1], reverse=True)[:15]
            top_features = [(f, round(v, 4)) for f, v in pairs]
            break

    return {
        "n_oos": int(len(yt)),
        "n_features": len(feature_cols),
        "base_rate": round(base_rate, 4),
        "pooled_auc": eval_metrics.round4(auc),
        "pr_auc": eval_metrics.round4(pr_auc),
        "brier": eval_metrics.round4(brier),
        "per_symbol_median_auc": round(float(np.median(per_sym_aucs)), 4) if per_sym_aucs else None,
        "pct_symbols_auc_gt_055": round(float(np.mean(np.array(per_sym_aucs) > 0.55)), 4) if per_sym_aucs else None,
        "all_5bps": all_trade,
        "top3_per_day_5bps": top3_trade,
        "thresholds": thresholds,
        "top_features": top_features,
    }


def _fmt(v: Optional[float], d: int = 4) -> str:
    return "N/A" if v is None else f"{v:.{d}f}"


def render_markdown(results: List[dict], meta: dict) -> str:
    lines = [
        "# Offline Pooled ML Architecture & Feature Upgrade Experiment",
        "",
        f"**Generated (UTC):** {meta['generated_at_utc']}  ",
        f"**Universe:** {meta['n_symbols']} symbols (`{meta['universe_mode']}`) | **Panel Rows:** {meta['n_rows']:,} | **Date Range:** `{meta['date_min']}` → `{meta['date_max']}`  ",
        f"**CV Protocol:** 5-fold Purged Walk-Forward on Global Date Axis (`purge = {meta['purge']} bars`, `horizon = {meta['horizon']} bars`, causal Platt calibration)",
        "",
        "## 1. Ablation Results Comparison (Out-of-Sample Purged CV)",
        "",
        "| Arm | Feats | Base Rate | Pooled AUC | PR-AUC | Brier | Med Sym AUC | Sym>0.55 | Prec@0.55 (n, Lift) | Prec@0.60 (n, Lift) | PF@0.55 (5bps) | Top-3/Day PF (5bps) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|",
    ]

    for r in results:
        t55 = r["thresholds"]["0.55"]
        t60 = r["thresholds"]["0.60"]
        p55_str = f"{_fmt(t55['precision'])} ({t55['n_signals']}, {_fmt(t55['lift'], 2)})"
        p60_str = f"{_fmt(t60['precision'])} ({t60['n_signals']}, {_fmt(t60['lift'], 2)})"
        pf55 = _fmt(t55["trade_5bps"]["pf"], 3)
        pf_top3 = _fmt(r["top3_per_day_5bps"]["pf"], 3)
        sym55 = f"{r['pct_symbols_auc_gt_055']*100:.1f}%" if r["pct_symbols_auc_gt_055"] is not None else "N/A"
        lines.append(
            f"| {r['name']} | {r['n_features']} | {_fmt(r['base_rate'])} | **{_fmt(r['pooled_auc'])}** | "
            f"{_fmt(r['pr_auc'])} | {_fmt(r['brier'])} | {_fmt(r['per_symbol_median_auc'])} | {sym55} | "
            f"{p55_str} | {p60_str} | {pf55} | {pf_top3} |"
        )

    lines.extend(["", "## 2. Top-15 Feature Importances (XGBoost Upgraded Feature Set)", ""])
    for r in results:
        if r.get("top_features"):
            lines.append(f"### {r['name']}")
            lines.append("| Rank | Feature | Gain Importance |")
            lines.append("|---:|---|---:|")
            for idx, (fname, imp) in enumerate(r["top_features"], start=1):
                lines.append(f"| {idx} | `{fname}` | {imp:.4f} |")
            lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline pooled ML upgrade ablation experiment")
    parser.add_argument("--universe", choices=("watchlist", "expanded"), default="expanded")
    parser.add_argument("--max-symbols", type=int, default=60)
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    args = parser.parse_args()

    symbols = resolve_universe(args.universe, max_symbols=args.max_symbols)
    raw_bundle, spy_df, vix_df = load_or_fetch_ohlcv_bundle(
        symbols, period="5y", cache_path=DEFAULT_OHLCV_CACHE, refresh=args.refresh_cache
    )
    panel = build_master_panel(raw_bundle, spy_df, vix_df, horizon=int(config.ML_HORIZON))

    cols_40 = BASE_14_COLS + _REGIME_FEATURE_COLS + _MARKET_REL_FEATURE_COLS + _CANDLESTICK_FEATURE_COLS
    cols_24 = BASE_14_COLS + _REGIME_FEATURE_COLS + _MARKET_REL_FEATURE_COLS
    cols_33 = cols_24 + _MICRO_FEATURE_COLS
    cols_44 = cols_33 + XS_RANK_COLS + MACRO_VIX_COLS

    logger.info(
        "Master panel ready: %d rows, %d symbols, dates %s -> %s",
        len(panel), panel["symbol"].nunique(),
        str(panel["date"].min())[:10], str(panel["date"].max())[:10],
    )

    arms_results: List[dict] = []

    logger.info("Running Arm 0: Per-Symbol RF Baseline (40 features)...")
    r0 = run_per_symbol_rf_baseline(panel, cols_40, "y_binary", "fwd_ret")
    r0["name"] = "Arm 0: Per-Symbol RF (Current 40)"
    arms_results.append(r0)

    specs = [
        ("Arm 1: Pooled HistGBM (Current 40 w/ Candles)", cols_40, "y_binary", "fwd_ret", [("hgb", _hist_gbm_factory)], False),
        ("Arm 2: Pooled HistGBM (Pruned 24, No Candles)", cols_24, "y_binary", "fwd_ret", [("hgb", _hist_gbm_factory)], False),
        ("Arm 3: Pooled HistGBM (+ Micro 9 = 33)", cols_33, "y_binary", "fwd_ret", [("hgb", _hist_gbm_factory)], False),
        ("Arm 4: Pooled HistGBM (+ XS Ranks + VIX = 44)", cols_44, "y_binary", "fwd_ret", [("hgb", _hist_gbm_factory)], False),
        ("Arm 5: Pooled XGBoost (44 Upgraded Feats)", cols_44, "y_binary", "fwd_ret", [("xgb", _xgb_factory)], False),
        ("Arm 6: Calibrated Ensemble (HGB+XGB, Platt)", cols_44, "y_binary", "fwd_ret", [("hgb", _hist_gbm_factory), ("xgb", _xgb_factory)], True),
        ("Arm 7: ATR Triple-Barrier (2x/1x ATR, Calib Ens)", cols_44, "y_atr_tb", "ret_atr_tb", [("hgb", _hist_gbm_factory), ("xgb", _xgb_factory)], True),
    ]

    for name, fcols, tcol, rcol, builders, calib in specs:
        logger.info("Running %s...", name)
        res = run_pooled_cv_arm(
            panel, fcols, tcol, rcol, builders, calibrate_platt=calib,
            n_splits=5, purge=int(config.ML_HORIZON), horizon=int(config.ML_HORIZON),
        )
        res["name"] = name
        arms_results.append(res)
        logger.info(
            "  -> AUC=%s Brier=%s Prec@0.55=%s (n=%s)",
            res["pooled_auc"], res["brier"],
            res["thresholds"]["0.55"]["precision"], res["thresholds"]["0.55"]["n_signals"],
        )

    meta = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "universe_mode": args.universe,
        "n_symbols": int(panel["symbol"].nunique()),
        "n_rows": int(len(panel)),
        "date_min": str(panel["date"].min())[:10],
        "date_max": str(panel["date"].max())[:10],
        "purge": int(config.ML_HORIZON),
        "horizon": int(config.ML_HORIZON),
    }

    md_text = render_markdown(arms_results, meta)
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(md_text, encoding="utf-8")
    args.report_json.write_text(json.dumps({"meta": meta, "arms": arms_results}, indent=2), encoding="utf-8")
    logger.info("Upgrade experiment report written -> %s", args.report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
