"""
tools/evaluate_option_c_shadow.py — Option C Shadow Backfill & Forward Gate Auditor.

Reads `data/shadow_predictions.jsonl` (non-destructively), fetches historical daily
bars via `data_manager.fetch_ohlcv`, backfills matured 5-bar forward outcomes,
deduplicates intraday polling snapshots into one canonical bar-close observation per
`(symbol, bar_date)`, and grades both Incumbent (2026-08-29) and Shadow (2026-09-27)
models against the Option C Promotion Spec (`reports/OPTION_C_SHADOW_PROMOTION_SPEC_20260927.md`).

Safety invariants:
- Read-only on `data/shadow_predictions.jsonl` (writes backfilled copy to
  `data/shadow_predictions_evaluated.jsonl` unless `--in-place` is explicitly set).
- Zero broker connection, zero order placement, zero production model mutation.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
import eval_metrics
from data_manager import fetch_ohlcv

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_option_c_shadow")

DEFAULT_INPUT = config.DATA_DIR / "shadow_predictions.jsonl"
DEFAULT_OUTPUT_JSONL = config.DATA_DIR / "shadow_predictions_evaluated.jsonl"
DEFAULT_REPORT_MD = config.REPORTS_DIR / "OPTION_C_SHADOW_EVALUATION_20261115.md"
DEFAULT_REPORT_JSON = config.REPORTS_DIR / "OPTION_C_SHADOW_EVALUATION_20261115.json"
DEFAULT_ARM7_REPORT_MD = config.REPORTS_DIR / "OPTION_C_ARM7_SHADOW_EVALUATION_20261115.md"
DEFAULT_ARM7_REPORT_JSON = config.REPORTS_DIR / "OPTION_C_ARM7_SHADOW_EVALUATION_20261115.json"

MIN_MATURED_BARS = 15
MIN_AUC_GATE = 0.5500
MIN_LIFT_GATE = 1.00


def load_shadow_records(path: Path) -> List[dict]:
    """Load JSONL records safely, skipping malformed lines."""
    if not path.exists():
        raise FileNotFoundError(f"Shadow predictions log not found: {path}")
    records: List[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError:
                logger.warning("Skipping malformed JSON line %d in %s", line_no, path)
    return records


def build_symbol_close_series(
    symbols: List[str], period: str = "1y"
) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Fetch daily Close series keyed by symbol -> (sorted YYYY-MM-DD dates, closes)."""
    series_map: Dict[str, Tuple[List[str], np.ndarray]] = {}
    for sym in sorted(set(symbols)):
        try:
            df = fetch_ohlcv(sym, period=period, interval="1d")
            if df is None or df.empty:
                logger.warning("Empty OHLCV for %s", sym)
                continue
            idx = pd.to_datetime(df.index)
            dates = [d.strftime("%Y-%m-%d") for d in idx]
            closes = df["Close"].to_numpy(dtype=float)
            series_map[sym] = (dates, closes)
        except Exception as exc:
            logger.warning("Failed fetching OHLCV for %s: %s", sym, exc)
    return series_map


def backfill_outcomes(
    records: List[dict],
    close_series_map: Dict[str, Tuple[List[str], np.ndarray]],
    min_profit_margin: Optional[float] = None,
    eval_timestamp: Optional[str] = None,
) -> Tuple[List[dict], dict]:
    """Return deep-copied records with matured forward outcomes populated."""
    margin = float(config.MIN_PROFIT_MARGIN if min_profit_margin is None else min_profit_margin)
    now_iso = eval_timestamp or dt.datetime.now(dt.timezone.utc).isoformat()

    # Build fast date -> index lookup per symbol
    date_index_map: Dict[str, Dict[str, int]] = {
        sym: {d: i for i, d in enumerate(dates)}
        for sym, (dates, _) in close_series_map.items()
    }

    stats = {
        "total_raw": len(records),
        "matured": 0,
        "pending_horizon": 0,
        "missing_market_bar": 0,
    }

    out: List[dict] = []
    for rec in records:
        r = copy.deepcopy(rec)
        sym = str(r.get("symbol", "")).upper()
        bar_date = str(r.get("bar_date", ""))[:10]
        bar_close = r.get("bar_close")
        realized = r.setdefault("realized_outcome", {})
        horizon = int(realized.get("horizon_bars") or config.ML_HORIZON)

        if sym not in close_series_map or bar_date not in date_index_map[sym]:
            stats["missing_market_bar"] += 1
            out.append(r)
            continue

        dates, closes = close_series_map[sym]
        idx = date_index_map[sym][bar_date]
        future_idx = idx + horizon
        if future_idx >= len(dates):
            stats["pending_horizon"] += 1
            out.append(r)
            continue

        try:
            entry_px = float(bar_close) if bar_close is not None else float(closes[idx])
            fut_px = float(closes[future_idx])
        except (TypeError, ValueError):
            stats["missing_market_bar"] += 1
            out.append(r)
            continue

        if entry_px <= 0 or not np.isfinite(entry_px) or not np.isfinite(fut_px):
            stats["missing_market_bar"] += 1
            out.append(r)
            continue

        ret = fut_px / entry_px - 1.0
        label = 1 if ret > margin else 0
        r["realized_outcome"] = {
            "evaluated": True,
            "eval_timestamp": now_iso,
            "horizon_bars": horizon,
            "future_bar_date": dates[future_idx],
            "future_close": round(fut_px, 4),
            "realized_return": round(ret, 6),
            "binary_label": label,
        }
        stats["matured"] += 1
        out.append(r)

    return out, stats


def deduplicate_by_bar(records: List[dict], keep: str = "last") -> List[dict]:
    """Deduplicate polling snapshots to one record per `(symbol, bar_date)`.

    Records are sorted by `timestamp` ascending before keeping `first` or `last`.
    """
    ordered = sorted(records, key=lambda r: (str(r.get("symbol", "")), str(r.get("bar_date", "")), str(r.get("timestamp", ""))))
    by_pair: Dict[Tuple[str, str], dict] = {}
    for rec in ordered:
        key = (str(rec.get("symbol", "")).upper(), str(rec.get("bar_date", ""))[:10])
        if keep == "first" and key in by_pair:
            continue
        by_pair[key] = rec
    return list(by_pair.values())


def _score_model_slice(
    rows: List[dict], model_key: str, field: str = "ensemble_conf"
) -> dict:
    """Compute AUC, PR-AUC, Brier, Precision@Buy, Lift, and mean return for a slice."""
    y_true: List[int] = []
    y_score: List[float] = []
    rets: List[float] = []

    for r in rows:
        ro = r.get("realized_outcome", {})
        if not ro.get("evaluated"):
            continue
        score = (r.get(model_key) or {}).get(field)
        label = ro.get("binary_label")
        ret = ro.get("realized_return")
        if score is None or label is None:
            continue
        try:
            s_val = float(score)
            l_val = int(label)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(s_val):
            continue
        y_true.append(l_val)
        y_score.append(s_val)
        if ret is not None:
            rets.append(float(ret))

    n = len(y_true)
    if n == 0:
        return {
            "n": 0,
            "base_rate": None,
            "auc": None,
            "pr_auc": None,
            "brier": None,
            "precision_at_buy": None,
            "n_at_buy": 0,
            "lift": None,
            "avg_return_all": None,
            "avg_return_at_buy": None,
        }

    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    base_rate = float(np.mean(yt))
    m = eval_metrics.pooled_classification_metrics(yt, ys, threshold=config.BUY_THRESHOLD)
    prec = m["precision_at_buy"]
    lift = (prec / base_rate) if (prec is not None and base_rate > 0) else None

    arr_ret = np.asarray(rets, dtype=float) if len(rets) == n else None
    buy_mask = ys >= float(config.BUY_THRESHOLD)
    avg_ret_all = float(np.mean(arr_ret)) if arr_ret is not None else None
    avg_ret_buy = (
        float(np.mean(arr_ret[buy_mask]))
        if (arr_ret is not None and buy_mask.any())
        else None
    )

    return {
        "n": n,
        "base_rate": round(base_rate, 4),
        "auc": eval_metrics.round4(m["auc"]),
        "pr_auc": eval_metrics.round4(m["pr_auc"]),
        "brier": eval_metrics.round4(m["brier"]),
        "precision_at_buy": eval_metrics.round4(prec),
        "n_at_buy": int(m["n_at_buy"]),
        "lift": round(lift, 4) if lift is not None else None,
        "avg_return_all": round(avg_ret_all, 5) if avg_ret_all is not None else None,
        "avg_return_at_buy": round(avg_ret_buy, 5) if avg_ret_buy is not None else None,
    }


def evaluate_gate_for_symbol(inc_m: dict, shd_m: dict) -> dict:
    """Apply Option C per-symbol promotion gate rules."""
    n = shd_m["n"]
    if n < MIN_MATURED_BARS:
        return {"passed": False, "verdict": "HOLD_INSUFFICIENT_N", "reasons": [f"N={n} < {MIN_MATURED_BARS}"]}

    reasons: List[str] = []
    lift = shd_m["lift"]
    auc = shd_m["auc"]
    brier_shd = shd_m["brier"]
    brier_inc = inc_m["brier"]

    if lift is None:
        reasons.append("No BUY signals >= 0.55 (Lift undefined)")
    elif lift < MIN_LIFT_GATE:
        reasons.append(f"Lift {lift:.4f} < {MIN_LIFT_GATE:.2f}")

    if auc is None:
        reasons.append("ROC-AUC undefined (single class)")
    elif auc < MIN_AUC_GATE:
        reasons.append(f"ROC-AUC {auc:.4f} < {MIN_AUC_GATE:.4f}")

    if brier_shd is None or brier_inc is None:
        reasons.append("Brier score missing")
    elif brier_shd > brier_inc:
        reasons.append(f"Brier {brier_shd:.4f} > Incumbent {brier_inc:.4f}")

    passed = len(reasons) == 0
    return {
        "passed": passed,
        "verdict": "PROMOTE_ELIGIBLE" if passed else "RETAIN_INCUMBENT",
        "reasons": reasons if reasons else ["All Option C gates passed"],
    }


def evaluate_shadow_dataset(
    evaluated_records: List[dict],
    symbols: Optional[List[str]] = None,
    shadow_key: str = "shadow_v20260927",
) -> dict:
    """Run full Option C evaluation across canonical bar-close snapshots and sensitivity slices."""
    target_syms = set(symbols or config.WATCHLIST)
    excluded = [r for r in evaluated_records if str(r.get("symbol", "")).upper() not in target_syms]
    scoped = [r for r in evaluated_records if str(r.get("symbol", "")).upper() in target_syms]

    dedup_last = deduplicate_by_bar(scoped, keep="last")
    dedup_first = deduplicate_by_bar(scoped, keep="first")

    matured_all_last = [r for r in dedup_last if r.get("realized_outcome", {}).get("evaluated")]
    matured_all_first = [r for r in dedup_first if r.get("realized_outcome", {}).get("evaluated")]

    shadow_key_raw = sum(1 for r in scoped if r.get(shadow_key))
    shadow_key_unique_pairs = sum(1 for r in dedup_last if r.get(shadow_key))

    if shadow_key == "shadow_arm7":
        matured_last = [r for r in matured_all_last if r.get("shadow_arm7")]
        matured_first = [r for r in matured_all_first if r.get("shadow_arm7")]
    else:
        matured_last = matured_all_last
        matured_first = matured_all_first

    incumbent_full_baseline = None
    if shadow_key == "shadow_arm7" and matured_all_last:
        incumbent_full_baseline = _score_model_slice(matured_all_last, "incumbent", "ensemble_conf")

    comp_left_field = "hgb_prob" if shadow_key == "shadow_arm7" else "rf_prob"
    comp_right_field = "xgb_prob" if shadow_key == "shadow_arm7" else "lstm_prob"

    pooled = {
        "ensemble_last": {
            "incumbent": _score_model_slice(matured_last, "incumbent", "ensemble_conf"),
            "shadow": _score_model_slice(matured_last, shadow_key, "ensemble_conf"),
        },
        "ensemble_first_sensitivity": {
            "incumbent": _score_model_slice(matured_first, "incumbent", "ensemble_conf"),
            "shadow": _score_model_slice(matured_first, shadow_key, "ensemble_conf"),
        },
        "rf_component_last": {
            "incumbent": _score_model_slice(matured_last, "incumbent", "rf_prob"),
            "shadow": _score_model_slice(matured_last, shadow_key, comp_left_field),
        },
        "lstm_component_last": {
            "incumbent": _score_model_slice(matured_last, "incumbent", "lstm_prob"),
            "shadow": _score_model_slice(matured_last, shadow_key, comp_right_field),
        },
    }

    per_symbol: List[dict] = []
    for sym in (symbols or config.WATCHLIST):
        sym_rows = [r for r in matured_last if str(r.get("symbol", "")).upper() == sym]
        inc_m = _score_model_slice(sym_rows, "incumbent", "ensemble_conf")
        shd_m = _score_model_slice(sym_rows, shadow_key, "ensemble_conf")
        inc_rf = _score_model_slice(sym_rows, "incumbent", "rf_prob")
        shd_rf = _score_model_slice(sym_rows, shadow_key, comp_left_field)
        inc_lstm = _score_model_slice(sym_rows, "incumbent", "lstm_prob")
        shd_lstm = _score_model_slice(sym_rows, shadow_key, comp_right_field)
        gate = evaluate_gate_for_symbol(inc_m, shd_m)
        per_symbol.append({
            "symbol": sym,
            "incumbent": inc_m,
            "shadow": shd_m,
            "rf_auc_inc": inc_rf["auc"],
            "rf_auc_shd": shd_rf["auc"],
            "lstm_auc_inc": inc_lstm["auc"],
            "lstm_auc_shd": shd_lstm["auc"],
            "gate": gate,
        })

    # Optional Arm 7 overlay summary when viewing default shadow_v20260927 and Arm 7 rows exist
    arm7_summary = None
    if shadow_key != "shadow_arm7":
        arm7_rows = [r for r in matured_last if r.get("shadow_arm7")]
        if arm7_rows:
            arm7_eligible = []
            for sym in (symbols or config.WATCHLIST):
                s_rows = [r for r in arm7_rows if str(r.get("symbol", "")).upper() == sym]
                g = evaluate_gate_for_symbol(
                    _score_model_slice(s_rows, "incumbent", "ensemble_conf"),
                    _score_model_slice(s_rows, "shadow_arm7", "ensemble_conf"),
                )
                if g["passed"]:
                    arm7_eligible.append(sym)
            arm7_summary = {
                "n_matured": len(arm7_rows),
                "incumbent_overlap": _score_model_slice(arm7_rows, "incumbent", "ensemble_conf"),
                "shadow_arm7": _score_model_slice(arm7_rows, "shadow_arm7", "ensemble_conf"),
                "arm7_hgb": _score_model_slice(arm7_rows, "shadow_arm7", "hgb_prob"),
                "arm7_xgb": _score_model_slice(arm7_rows, "shadow_arm7", "xgb_prob"),
                "eligible_symbols": arm7_eligible,
            }

    dates_matured = sorted({str(r.get("bar_date", ""))[:10] for r in matured_last})
    all_dates_matured = sorted({str(r.get("bar_date", ""))[:10] for r in matured_all_last})
    return {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "shadow_key": shadow_key,
        "horizon_bars": int(config.ML_HORIZON),
        "min_profit_margin": float(config.MIN_PROFIT_MARGIN),
        "buy_threshold": float(config.BUY_THRESHOLD),
        "counts": {
            "raw_total": len(evaluated_records),
            "excluded_non_watchlist": len(excluded),
            "scoped_raw": len(scoped),
            "unique_symbol_dates": len(dedup_last),
            "matured_all_symbol_dates": len(matured_all_last),
            "matured_symbol_dates": len(matured_last),
            "shadow_key_raw": shadow_key_raw,
            "shadow_key_unique_pairs": shadow_key_unique_pairs,
            "matured_date_min": dates_matured[0] if dates_matured else None,
            "matured_date_max": dates_matured[-1] if dates_matured else None,
            "all_matured_date_min": all_dates_matured[0] if all_dates_matured else None,
            "all_matured_date_max": all_dates_matured[-1] if all_dates_matured else None,
        },
        "pooled": pooled,
        "per_symbol": per_symbol,
        "eligible_symbols": [x["symbol"] for x in per_symbol if x["gate"]["passed"]],
        "arm7_overlay": arm7_summary,
        "incumbent_full_baseline": incumbent_full_baseline,
    }


def _fmt(val: Optional[float], digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def render_markdown_report(summary: dict, backfill_stats: dict) -> str:
    """Format human-readable Option C evaluation report."""
    c = summary["counts"]
    p = summary["pooled"]
    inc_e = p["ensemble_last"]["incumbent"]
    shd_e = p["ensemble_last"]["shadow"]
    inc_rf = p["rf_component_last"]["incumbent"]
    shd_rf = p["rf_component_last"]["shadow"]
    inc_l = p["lstm_component_last"]["incumbent"]
    shd_l = p["lstm_component_last"]["shadow"]

    shadow_key = summary.get("shadow_key", "shadow_v20260927")
    lines = [
        f"# Option C Shadow Evaluation Report (Incumbent Aug-29 vs {shadow_key})",
        "",
        f"**Generated (UTC):** {summary['generated_at_utc']}  ",
        f"**Window (Paired Matured Bar Dates):** `{c['matured_date_min']}` → `{c['matured_date_max']}`  ",
        f"**Horizon / Margin / Buy Threshold:** `{summary['horizon_bars']}` bars / `+{summary['min_profit_margin']*100:.2f}%` / `{summary['buy_threshold']:.2f}`",
        "",
        "## 1. Data & Backfill Integrity Summary",
        f"- Raw records in `data/shadow_predictions.jsonl`: **{c['raw_total']}** (excluded non-watchlist/TEST: {c['excluded_non_watchlist']})",
        f"- Unique `(symbol, bar_date)` canonical bar-close pairs: **{c['unique_symbol_dates']}**",
        f"- Total matured pairs across log (all models, `{c.get('all_matured_date_min')}` → `{c.get('all_matured_date_max')}`): **{c.get('matured_all_symbol_dates', c['matured_symbol_dates'])}** (raw pending horizon: {backfill_stats['pending_horizon']}, missing bar: {backfill_stats['missing_market_bar']})",
        f"- Records carrying `{shadow_key}`: **{c.get('shadow_key_raw', 0)}** raw / **{c.get('shadow_key_unique_pairs', 0)}** unique pairs / **{c['matured_symbol_dates']}** matured pairs (evaluated below)",
    ]
    if shadow_key == "shadow_arm7" and c["matured_symbol_dates"] == 0:
        inc_base = summary.get("incumbent_full_baseline") or {}
        if c.get("shadow_key_unique_pairs", 0) == 0:
            lines.append(
                f"- **Status:** No `{shadow_key}` live/paper inference pairs have been logged yet "
                f"(log currently ends at historical pre-Arm-7 sessions). Run `Predictor.predict_all()` "
                f"in live/paper cycles to accumulate `shadow_arm7` rows; first 5-bar outcomes mature after 5 trading days "
                f"(`N >= {MIN_MATURED_BARS}` per symbol required for Gate eligibility)."
            )
        else:
            lines.append(
                f"- **Status:** `{c.get('shadow_key_unique_pairs', 0)}` `{shadow_key}` pairs are logged, "
                f"all still within the {summary['horizon_bars']}-bar forward horizon (awaiting maturity)."
            )
        if inc_base.get("n"):
            lines.append(
                f"- **Incumbent Full-Log Reference (`N={inc_base['n']}` matured pairs):** "
                f"AUC={_fmt(inc_base['auc'])}, Brier={_fmt(inc_base['brier'])}, "
                f"Prec@Buy={_fmt(inc_base['precision_at_buy'])} (`n={inc_base['n_at_buy']}`), "
                f"Lift={_fmt(inc_base['lift'], 2)}, Avg5dRet@Buy={_fmt(inc_base['avg_return_at_buy'], 5)}"
            )
    lines.extend([
        "",
        "## 2. Pooled Performance Comparison (Canonical Last-Snapshot-of-Day)",
        "",
        "| Slice | Model | N | Base Rate | ROC-AUC | PR-AUC | Brier | Prec@Buy (>=0.55) | Buy Signals | Lift | Avg 5d Ret (All) | Avg 5d Ret (Buy) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    is_arm7 = summary.get("shadow_key") == "shadow_arm7"
    shd_lbl = "Shadow (Arm 7 Pooled)" if is_arm7 else "Shadow (2026-09-27)"
    comp1_lbl = "Shadow HGB" if is_arm7 else "Shadow RF"
    comp2_lbl = "Shadow XGB" if is_arm7 else "Shadow LSTM"
    comp_hdr1 = "RF/HGB AUC" if is_arm7 else "RF AUC (Inc→Shd)"
    comp_hdr2 = "LSTM/XGB AUC" if is_arm7 else "LSTM AUC (Inc→Shd)"

    rows_tbl = [
        ("Ensemble", "Incumbent (2026-08-29)", inc_e),
        ("Ensemble", shd_lbl, shd_e),
        ("Ensemble (1st snap)", "Incumbent (sensitivity)", p["ensemble_first_sensitivity"]["incumbent"]),
        ("Ensemble (1st snap)", f"{shd_lbl} (sensitivity)", p["ensemble_first_sensitivity"]["shadow"]),
        ("Component 1", "Incumbent RF", inc_rf),
        ("Component 1", comp1_lbl, shd_rf),
        ("Component 2", "Incumbent LSTM", inc_l),
        ("Component 2", comp2_lbl, shd_l),
    ]
    for slc, lbl, m in rows_tbl:
        lines.append(
            f"| {slc} | {lbl} | {m['n']} | {_fmt(m['base_rate'])} | {_fmt(m['auc'])} | "
            f"{_fmt(m['pr_auc'])} | {_fmt(m['brier'])} | {_fmt(m['precision_at_buy'])} | "
            f"{m['n_at_buy']} | {_fmt(m['lift'], 2)} | {_fmt(m['avg_return_all'], 5)} | {_fmt(m['avg_return_at_buy'], 5)} |"
        )

    lines.extend([
        "",
        "## 3. Per-Symbol Option C Gate Audit (`N >= 15`, `Lift >= 1.00`, `AUC >= 0.5500`, `Brier_shd <= Brier_inc`)",
        "",
        f"**Eligible Symbols ({len(summary['eligible_symbols'])}/20):** `{', '.join(summary['eligible_symbols']) if summary['eligible_symbols'] else 'NONE'}`",
        "",
        f"| Symbol | N | Base Rate | Inc AUC | Shd AUC | Inc Brier | Shd Brier | Shd Prec@Buy (n) | Shd Lift | {comp_hdr1} | {comp_hdr2} | Gate Verdict | Reason |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|---|",
    ])

    for item in summary["per_symbol"]:
        im = item["incumbent"]
        sm = item["shadow"]
        g = item["gate"]
        prec_str = f"{_fmt(sm['precision_at_buy'])} ({sm['n_at_buy']})"
        lines.append(
            f"| {item['symbol']} | {sm['n']} | {_fmt(sm['base_rate'])} | {_fmt(im['auc'])} | {_fmt(sm['auc'])} | "
            f"{_fmt(im['brier'])} | {_fmt(sm['brier'])} | {prec_str} | {_fmt(sm['lift'], 2)} | "
            f"{_fmt(item['rf_auc_inc'])}→{_fmt(item['rf_auc_shd'])} | "
            f"{_fmt(item['lstm_auc_inc'])}→{_fmt(item['lstm_auc_shd'])} | "
            f"**{g['verdict']}** | {'; '.join(g['reasons'])} |"
        )

    if summary.get("arm7_overlay"):
        ov = summary["arm7_overlay"]
        lines.extend([
            "",
            f"## 4. Arm 7 Pooled Shadow Overlay (`N={ov['n_matured']}` overlapping matured observations)",
            "",
            "| Model | N | Base Rate | ROC-AUC | PR-AUC | Brier | Prec@Buy | Buy Signals | Lift | Avg 5d Ret (Buy) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for lbl, m in (
            ("Incumbent Overlap", ov["incumbent_overlap"]),
            ("Arm 7 Ensemble", ov["shadow_arm7"]),
            ("Arm 7 HGB", ov["arm7_hgb"]),
            ("Arm 7 XGB", ov["arm7_xgb"]),
        ):
            lines.append(
                f"| {lbl} | {m['n']} | {_fmt(m['base_rate'])} | {_fmt(m['auc'])} | "
                f"{_fmt(m['pr_auc'])} | {_fmt(m['brier'])} | {_fmt(m['precision_at_buy'])} | "
                f"{m['n_at_buy']} | {_fmt(m['lift'], 2)} | {_fmt(m['avg_return_at_buy'], 5)} |"
            )
        lines.append("")
        lines.append(f"**Arm 7 Eligible Symbols:** `{', '.join(ov['eligible_symbols']) if ov['eligible_symbols'] else 'NONE'}`")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill and evaluate Option C shadow predictions")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--report-md", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--shadow-key", choices=("shadow_v20260927", "shadow_arm7"), default="shadow_v20260927")
    parser.add_argument("--in-place", action="store_true", help="Also atomically overwrite input JSONL with backfilled outcomes")
    args = parser.parse_args()

    if args.report_md is None:
        args.report_md = DEFAULT_ARM7_REPORT_MD if args.shadow_key == "shadow_arm7" else DEFAULT_REPORT_MD
    if args.report_json is None:
        args.report_json = DEFAULT_ARM7_REPORT_JSON if args.shadow_key == "shadow_arm7" else DEFAULT_REPORT_JSON

    records = load_shadow_records(args.input)
    watchlist = list(config.WATCHLIST)
    close_map = build_symbol_close_series(watchlist, period="1y")

    evaluated_records, b_stats = backfill_outcomes(records, close_map)
    summary = evaluate_shadow_dataset(evaluated_records, symbols=watchlist, shadow_key=args.shadow_key)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = args.output_jsonl.with_suffix(".jsonl.tmp")
    with open(tmp_jsonl, "w", encoding="utf-8") as fh:
        for r in evaluated_records:
            fh.write(json.dumps(r) + "\n")
    tmp_jsonl.replace(args.output_jsonl)

    if args.in_place:
        tmp_in = args.input.with_suffix(".jsonl.tmp")
        with open(tmp_in, "w", encoding="utf-8") as fh:
            for r in evaluated_records:
                fh.write(json.dumps(r) + "\n")
        tmp_in.replace(args.input)

    md_text = render_markdown_report(summary, b_stats)
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(md_text, encoding="utf-8")
    args.report_json.write_text(json.dumps({"backfill": b_stats, "summary": summary}, indent=2), encoding="utf-8")

    logger.info("Evaluation report written -> %s", args.report_md)
    if summary["shadow_key"] == "shadow_arm7" and summary["counts"]["matured_symbol_dates"] == 0:
        inc_base = summary.get("incumbent_full_baseline") or {}
        logger.info(
            "Pending Arm 7 Option C accumulation: 0 matured 'shadow_arm7' pairs yet (%d logged unique pairs; "
            "%d total matured Incumbent pairs in log up to %s, Incumbent baseline AUC=%s Lift=%s).",
            summary["counts"]["shadow_key_unique_pairs"],
            summary["counts"]["matured_all_symbol_dates"],
            summary["counts"]["all_matured_date_max"],
            inc_base.get("auc"),
            inc_base.get("lift"),
        )
    else:
        logger.info(
            "Pooled Incumbent AUC=%s Lift=%s | Shadow AUC=%s Lift=%s | Eligible=%s",
            summary["pooled"]["ensemble_last"]["incumbent"]["auc"],
            summary["pooled"]["ensemble_last"]["incumbent"]["lift"],
            summary["pooled"]["ensemble_last"]["shadow"]["auc"],
            summary["pooled"]["ensemble_last"]["shadow"]["lift"],
            summary["eligible_symbols"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
