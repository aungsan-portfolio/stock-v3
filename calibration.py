#!/usr/bin/env python3
"""
calibration.py - Wave 4: 14-day, SUGGEST-ONLY score calibration (READ-ONLY).

Looks at whether each feature actually separates winners from losers, and how the confidence
floor would have behaved. It NEVER changes a threshold, weight or config value
(auto_applied is always False) - accepted changes must go through a feature flag + review.

Sample discipline (AGENTS.md section 7):
  * Sample A (operational): reports/trade_journal.jsonl  -> used for the ET-hour feature
  * Sample B (counterfactual / quarantined validation ledger) -> used for confidence / regime /
    texture, because only that ledger carries those fields. A and B are never mixed.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import trade_grader as tg

BASE_DIR = Path(__file__).parent
THRESHOLDS = [0.55, 0.58, 0.60, 0.62, 0.65, 0.70]
HIGH_CONF = 0.65


def _stats(pnls: List[float]) -> Dict[str, Any]:
    n = len(pnls)
    wins = [p for p in pnls if p > 0]
    gp = sum(wins)
    gl = -sum(p for p in pnls if p < 0)
    return {
        "n": n,
        "win_rate_pct": round(len(wins) / n * 100.0, 1) if n else 0.0,
        "expectancy": round(sum(pnls) / n, 4) if n else 0.0,
        "profit_factor": round(gp / gl, 3) if gl > 0 else None,
        "total_pnl": round(sum(pnls), 2),
        "base_rate_trust": "ok" if n >= tg.MIN_TRUSTED_N else "too_few_to_trust",
    }


def _separation(groups: Dict[str, List[float]], high: str, low: str) -> Dict[str, Any]:
    stats = {k: _stats(v) for k, v in groups.items()}
    h, l = stats.get(high), stats.get(low)
    verdict = "insufficient_data"
    if h and l and h["n"] >= tg.MIN_TRUSTED_N and l["n"] >= tg.MIN_TRUSTED_N:
        diff = h["expectancy"] - l["expectancy"]
        verdict = "separates" if diff > 0 else "does_not_separate"
    return {"groups": stats, "high_group": high, "low_group": low, "verdict": verdict}


def _load_validation_closed(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for rec in tg._iter_jsonl(path):
        if rec.get("status") != "CLOSED":
            continue
        pnl = tg._f(rec.get("pnl", rec.get("realized_pnl")))
        if pnl is None:
            continue
        rows.append({"pnl": pnl, "confidence": tg._f(rec.get("confidence")),
                     "regime": str(rec.get("regime") or "UNKNOWN"),
                     "texture": str(rec.get("market_texture") or "UNKNOWN"),
                     "quarantined": bool(rec.get("quarantined_from_production_budget") or rec.get("policy_rejected") or rec.get("validation_only"))})
    return rows


def run_calibration(daytrade_journal: Optional[Path] = None, validation_ledger: Optional[Path] = None,
                    swing_csv: Optional[Path] = None, score_version: str = "v1") -> Dict[str, Any]:
    journal = Path(daytrade_journal or tg.DEFAULT_JOURNAL)
    validation = Path(validation_ledger or tg.DEFAULT_VALIDATION)
    a_trades, _ = tg.load_daytrade_operational(journal)
    b_rows = [r for r in _load_validation_closed(validation) if r["quarantined"]]

    by_hour: Dict[str, List[float]] = defaultdict(list)
    for t in a_trades:
        by_hour[t.et_bucket].append(t.pnl)
    conf_groups = {"high": [r["pnl"] for r in b_rows if r["confidence"] is not None and r["confidence"] >= HIGH_CONF],
                   "low": [r["pnl"] for r in b_rows if r["confidence"] is not None and r["confidence"] < HIGH_CONF]}
    texture: Dict[str, List[float]] = defaultdict(list)
    regime: Dict[str, List[float]] = defaultdict(list)
    for r in b_rows:
        texture[r["texture"]].append(r["pnl"])
        regime[r["regime"]].append(r["pnl"])

    curve = []
    for th in THRESHOLDS:
        pnls = [r["pnl"] for r in b_rows if r["confidence"] is not None and r["confidence"] >= th]
        curve.append({"threshold": th, **_stats(pnls)})

    n_b = len(b_rows)
    return {
        "score_version": score_version,
        "auto_applied": False,
        "cadence_days": 14,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "samples": {"sample_a_daytrade_operational": len(a_trades), "sample_b_validation_quarantined": n_b},
        "feature_separation": {
            "et_hour (Sample A)": _separation(by_hour, "09:30-10:30 Open", "11:30-14:00 Midday Lunch"),
            "confidence >= 0.65 vs < 0.65 (Sample B)": _separation(conf_groups, "high", "low"),
            "market_texture (Sample B)": _separation(texture, "TRENDING", "SIDEWAYS"),
            "regime (Sample B)": _separation(regime, "RISK_ON", "RISK_OFF"),
        },
        "confidence_threshold_curve": curve,
        "anti_overfitting_warning_en": (
            f"n={n_b} counterfactual trades is not much. These suggestions can be noise - never apply a threshold "
            "from a curve fitted on the same sample; re-check on fresh, forward data first."
        ),
        "anti_overfitting_warning_mm": (
            f"counterfactual trade n={n_b} သည် နည်းပါသေးသည်။ ဤအကြံပြုချက်များသည် noise ဖြစ်နိုင်သည် — "
            "သုံးထားသော sample ကိုပဲ ပြန်ဖိတ်ပြီး threshold မပြောင်းပါနှင့်၊ forward data အသစ်ဖြင့် အရင်စစ်ပါ။"
        ),
        "note": "Suggest-only. Changes require a feature flag, N>=30 evidence on forward data, and explicit approval.",
    }


def main() -> int:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    res = run_calibration()
    print(f"CALIBRATION {res['score_version']} (suggest-only, auto_applied={res['auto_applied']}, every {res['cadence_days']}d)")
    print(f"samples: {res['samples']}")
    for name, sep in res["feature_separation"].items():
        print(f"  {name:<44} -> {sep['verdict']}")
    print("  confidence floor curve (Sample B):")
    for row in res["confidence_threshold_curve"]:
        print(f"    >= {row['threshold']:.2f}: n={row['n']:<4} win {row['win_rate_pct']:>5.1f}% PF {row['profit_factor']} P&L {row['total_pnl']} [{row['base_rate_trust']}]")
    print("  " + res["anti_overfitting_warning_en"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
