"""
tools/train_arm7_shadow.py — Train & Persist Arm 7 Pooled Candidate on 108-Symbol Universe.

Trains the upgraded Arm 7 architecture as an Option C Shadow Candidate:
- 44 upgraded features (14 base + 6 regime + 4 SPY-rel + 9 micro + 7 XS ranks + 4 VIX/VRP)
- Volatility-normalized path-aware Triple Barrier target (2.0 ATR TP / 1.0 ATR SL, 5-bar horizon)
- Pooled HistGradientBoostingClassifier + Regularized XGBClassifier
- Unbiased Out-of-Fold (5-fold Purged Walk-Forward CV, purge=5 bars) Platt calibration
- Final estimators trained across the complete strided 108-symbol panel up to the latest date

Safety invariants:
- Saves exclusively to `models/shadow_arm7/` (`ARM7_BUNDLE_FILE`, `ARM7_METRICS_FILE`).
- Strictly read-only on legacy incumbent models (`models/rf_models.joblib`, `lstm_checkpoint.pt`, `model_metrics.json`).
- Zero broker connections, zero trading state mutations.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from arm7_pooled_engine import (
    ARM7_FEATURE_COLS,
    build_arm7_training_panel,
    gather_candidate_symbols,
    save_arm7_bundle,
    screen_liquid_bundle,
    train_arm7_bundle,
)
from data_manager import fetch_market_benchmark, fetch_ohlcv

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_arm7_shadow")

SEED_CACHE = PROJECT_ROOT / "scratch" / "ml_upgrade_ohlcv_cache.pkl"
ARM7_CACHE = PROJECT_ROOT / "scratch" / "arm7_108_ohlcv_cache.pkl"
DEFAULT_REPORT_MD = config.REPORTS_DIR / "ARM7_TRAINING_REPORT_20261115.md"


def load_or_fetch_108_bundle(
    target_size: int = 108,
    max_candidates: int = 200,
    period: str = "5y",
    refresh: bool = False,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, Optional[pd.DataFrame], List[str]]:
    """Fetch/reuse cached OHLCV frames and screen down to `target_size` liquid symbols."""
    candidates = gather_candidate_symbols(max_candidates=max_candidates)
    core_count = (
        len(getattr(config, "WATCHLIST", []))
        + len(getattr(config, "SHADOW_MONITOR", []))
        + len(getattr(config, "SECTOR_BENCHMARKS", ()))
    )
    core_symbols = candidates[:core_count]

    raw: Dict[str, pd.DataFrame] = {}
    spy_df: Optional[pd.DataFrame] = None
    vix_df: Optional[pd.DataFrame] = None

    if not refresh:
        for cache_file in (ARM7_CACHE, SEED_CACHE):
            if cache_file.exists():
                try:
                    with open(cache_file, "rb") as fh:
                        payload = pickle.load(fh)
                    cached_raw = payload.get("raw", {})
                    for k, v in cached_raw.items():
                        if k not in raw and v is not None and not v.empty:
                            raw[k] = v
                    if spy_df is None and payload.get("spy") is not None:
                        spy_df = payload["spy"]
                    if vix_df is None and payload.get("vix") is not None:
                        vix_df = payload["vix"]
                    logger.info("Loaded %d cached symbols from %s", len(cached_raw), cache_file.name)
                except Exception as exc:
                    logger.warning("Could not read cache %s: %s", cache_file, exc)

    if spy_df is None or spy_df.empty or refresh:
        spy_df = fetch_market_benchmark(period=period)

    if vix_df is None or vix_df.empty or refresh:
        for vix_sym in ("^VIX", "VIX"):
            try:
                candidate_vix = fetch_ohlcv(vix_sym, period=period, interval="1d")
                if candidate_vix is not None and not candidate_vix.empty:
                    vix_df = candidate_vix
                    break
            except Exception:
                continue

    # Fetch missing candidates until we have enough quality peers to hit target_size cleanly
    screened = screen_liquid_bundle(raw, core_symbols=core_symbols, target_size=target_size)
    if len(screened) < target_size or not set(config.WATCHLIST).issubset(screened.keys()):
        missing = [s for s in candidates if s not in raw]
        logger.info(
            "Current clean screened count=%d/%d; fetching up to %d additional candidates...",
            len(screened), target_size, len(missing),
        )
        for idx, sym in enumerate(missing, start=1):
            try:
                df = fetch_ohlcv(sym, period=period, interval="1d")
                if df is not None and len(df) >= 280:
                    raw[sym] = df
            except Exception as exc:
                logger.debug("Fetch skipped %s: %s", sym, exc)
            if idx % 20 == 0 or idx == len(missing):
                screened = screen_liquid_bundle(raw, core_symbols=core_symbols, target_size=target_size)
                logger.info(
                    "Fetch progress %d/%d -> raw=%d, screened=%d/%d",
                    idx, len(missing), len(raw), len(screened), target_size,
                )
                if len(screened) >= target_size and set(config.WATCHLIST).issubset(screened.keys()):
                    break

    screened = screen_liquid_bundle(raw, core_symbols=core_symbols, target_size=target_size)

    ARM7_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(ARM7_CACHE, "wb") as fh:
        pickle.dump({"raw": raw, "spy": spy_df, "vix": vix_df}, fh)
    logger.info("Updated OHLCV cache -> %s (%d total raw, %d screened)", ARM7_CACHE, len(raw), len(screened))

    return screened, spy_df, vix_df, sorted(screened.keys())


def render_training_report(metrics: dict, symbols: List[str], bundle_path: Path) -> str:
    t50 = metrics["thresholds"]["0.50"]
    t55 = metrics["thresholds"]["0.55"]
    t60 = metrics["thresholds"]["0.60"]
    top3 = metrics["top3_per_day_5bps"]

    def _f(v, d=4):
        return "N/A" if v is None else f"{v:.{d}f}"

    lines = [
        "# Arm 7 Pooled Candidate Training & OOS Validation Report",
        "",
        f"- **Generated (UTC):** {dt.datetime.now(dt.timezone.utc).isoformat()}",
        f"- **Vintage / Schema:** `{metrics['vintage']}` (`{metrics['schema_version']}`)",
        f"- **Bundle Artifact:** `{bundle_path}`",
        f"- **Bundle SHA-256:** `{metrics.get('bundle_sha256', 'pending')}`",
        f"- **Universe Trained:** **{metrics['n_symbols']} symbols** (20/20 Watchlist included: `{set(config.WATCHLIST).issubset(set(symbols))}`)",
        f"- **Date Range:** `{metrics['date_min']}` → `{metrics['date_max']}`",
        f"- **Panel Rows / Final Strided Train Rows:** `{metrics['n_panel_rows']:,}` / `{metrics['n_train_strided_rows']:,}`",
        f"- **Target:** ATR Triple-Barrier (`2.0x ATR TP / 1.0x ATR SL`, `5` bars)",
        "",
        "## 1. Out-of-Sample 5-Fold Purged Walk-Forward Metrics (`purge=5` bars)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| OOS Samples (`n_oos`) | {metrics['n_oos']:,} |",
        f"| OOS Base Rate (TP Hit Rate) | {_f(metrics['base_rate'])} |",
        f"| Pooled ROC-AUC | **{_f(metrics['pooled_auc'])}** |",
        f"| Pooled PR-AUC | {_f(metrics['pr_auc'])} |",
        f"| Calibrated Brier Score | **{_f(metrics['brier'])}** |",
        f"| Median Per-Symbol AUC | **{_f(metrics['per_symbol_median_auc'])}** |",
        f"| % Symbols with AUC > 0.55 | **{metrics['pct_symbols_auc_gt_055']*100:.1f}%** |",
        f"| Top-3 / Day Portfolio (5 bps net) | Trades={top3['trades']}, Hit={_f(top3['hit'])}, Mean={_f(top3['mean_net'], 5)}, PF=**{_f(top3['pf'], 3)}** |",
        "",
        "## 2. Calibrated Probability Threshold Sweep (OOS, 5 bps round-trip cost)",
        "",
        "| Threshold | Precision | Signals (`n`) | Lift | Hit Rate (5 bps) | Mean Net Ret | PF (5 bps) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, td in (("0.50", t50), ("0.55", t55), ("0.60", t60)):
        tr = td["trade_5bps"]
        lines.append(
            f"| `>= {label}` | {_f(td['precision'])} | {td['n_signals']:,} | {_f(td['lift'], 2)} | "
            f"{_f(tr['hit'])} | {_f(tr['mean_net'], 5)} | {_f(tr['pf'], 3)} |"
        )

    lines.extend(["", "## 3. Top-15 Feature Importances (Final XGBoost Estimator)", "", "| Rank | Feature | Gain Importance |", "|---:|---|---:|"])
    for idx, (fname, imp) in enumerate(metrics.get("top_features", []), start=1):
        lines.append(f"| {idx} | `{fname}` | {imp:.4f} |")

    lines.extend(["", f"## 4. Trained Universe ({len(symbols)} Symbols)", "", "`" + ", ".join(symbols) + "`"])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Arm 7 Pooled Candidate Shadow Bundle on 108-symbol universe")
    parser.add_argument("--universe-size", type=int, default=int(config.ARM7_UNIVERSE_SIZE))
    parser.add_argument("--max-candidates", type=int, default=200)
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--bundle-out", type=Path, default=config.ARM7_BUNDLE_FILE)
    parser.add_argument("--metrics-out", type=Path, default=config.ARM7_METRICS_FILE)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    args = parser.parse_args()

    screened, spy_df, vix_df, symbols = load_or_fetch_108_bundle(
        target_size=args.universe_size,
        max_candidates=args.max_candidates,
        refresh=args.refresh_cache,
    )
    logger.info("Building Arm 7 training panel across %d symbols (%d features)...", len(screened), len(ARM7_FEATURE_COLS))
    panel = build_arm7_training_panel(
        screened,
        spy_df=spy_df,
        vix_df=vix_df,
        horizon=int(config.ML_HORIZON),
        tp_mult=float(config.ARM7_TP_ATR_MULT),
        sl_mult=float(config.ARM7_SL_ATR_MULT),
    )
    logger.info(
        "Panel ready: %d rows, %d symbols, dates %s -> %s",
        len(panel), panel["symbol"].nunique(), str(panel["date"].min())[:10], str(panel["date"].max())[:10],
    )

    bundle, metrics = train_arm7_bundle(
        panel,
        n_splits=5,
        purge=int(config.ML_HORIZON),
        horizon=int(config.ML_HORIZON),
        tp_mult=float(config.ARM7_TP_ATR_MULT),
        sl_mult=float(config.ARM7_SL_ATR_MULT),
    )
    saved_path = save_arm7_bundle(
        bundle, metrics, bundle_path=args.bundle_out, metrics_path=args.metrics_out
    )

    # Read back final persisted metrics (contains sha256)
    import json
    persisted_metrics = json.loads(args.metrics_out.read_text(encoding="utf-8"))
    report_md = render_training_report(persisted_metrics, symbols, saved_path)
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(report_md, encoding="utf-8")

    logger.info(
        "[ARM7 TRAIN COMPLETE] Bundle=%s | OOS AUC=%.4f | Brier=%.4f | MedSymAUC=%.4f | Sym>0.55=%.1f%% | Top3_PF=%.3f",
        saved_path,
        persisted_metrics["pooled_auc"],
        persisted_metrics["brier"],
        persisted_metrics["per_symbol_median_auc"],
        persisted_metrics["pct_symbols_auc_gt_055"] * 100.0,
        persisted_metrics["top3_per_day_5bps"]["pf"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
