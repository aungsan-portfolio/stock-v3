#!/usr/bin/env python3
"""
trade_grader.py - Wave 1 READ-ONLY diagnostics: Dual Grading, Top Leaks, Post-Mortems.

What it does (pure analytics, NO broker / order / config side effects):
  * Plan Grade   A | B | C | D | F | NO_ENTRY   (was the PLAN good?)
  * Exec Grade   E1 | E2 | E3 | N/A             (was the EXECUTION clean?)
  * 2x2 matrix   good/bad plan x good/bad execution
  * Cohorts      by strategy / exit reason / ET hour / symbol / plan grade / exec grade
  * Top 3 Leaks in $ + "THE ONE THING" (suggest-only, never auto-applied)
  * Post-mortems for trades <= -2R and calendar days <= -daily loss limit
  * Base-rate honesty: any cohort with n < 30 is flagged "too_few_to_trust"

Sample segregation (AGENTS.md Option A / Sample A-B independence):
  * daytrade_operational  : reports/trade_journal.jsonl (Sample A, operational evidence)
  * validation_operational: data/paper_validation_trades.jsonl CLOSED, not quarantined / policy-rejected
  * validation_sample_b   : data/paper_validation_trades.jsonl CLOSED, quarantined / policy-rejected / validation-only
  * swing                 : reports/swg_closed_*.csv (Swing sub-account lane, never mixed with daytrade)

This module only READS ledger files and WRITES two report files
(reports/wave1_grade_report.json / .md). It never imports a broker module.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:  # share the exact exclusion sets used by the promotion-gate evaluator
    from evaluate_paper_results import QUARANTINED_COMMITS, TEST_ARTIFACT_ORDER_IDS
except Exception:  # pragma: no cover - defensive fallback
    TEST_ARTIFACT_ORDER_IDS = {"p_555", "broker-parent-999", "parent-ord-888", "parent-12345"}
    QUARANTINED_COMMITS = {"75d0234", "2d07950"}

BASE_DIR = Path(__file__).parent
DEFAULT_JOURNAL = BASE_DIR / "reports" / "trade_journal.jsonl"
DEFAULT_VALIDATION = BASE_DIR / "data" / "paper_validation_trades.jsonl"
DEFAULT_OUT_JSON = BASE_DIR / "reports" / "wave1_grade_report.json"
DEFAULT_OUT_MD = BASE_DIR / "reports" / "wave1_grade_report.md"

MIN_TRUSTED_N = 30
DAILY_LOSS_LIMIT_USD = 300.0
UNATTRIBUTED_STRATEGIES = ("UNKNOWN", "RECONCILED")
ICT = timezone(timedelta(hours=7))

try:
    import pytz

    _ET = pytz.timezone("America/New_York")
except Exception:  # pragma: no cover
    _ET = None


# --------------------------------------------------------------------------- helpers
def _f(value: Any) -> Optional[float]:
    """Safe float: None for None / '' / NaN / inf / unparsable."""
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _pos(value: Any) -> float:
    """Positive float or 0.0 (missing / non-positive prices collapse to 0.0)."""
    out = _f(value)
    return out if (out is not None and out > 0) else 0.0


def parse_ts(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        text = str(value).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def to_et(dt: datetime) -> datetime:
    if _ET is not None:
        return dt.astimezone(_ET)
    return dt.astimezone(timezone(timedelta(hours=-5)))  # pragma: no cover


def et_hour_bucket(dt_et: datetime) -> str:
    minute = dt_et.hour * 60 + dt_et.minute
    if 570 <= minute < 630:
        return "09:30-10:30 Open"
    if 630 <= minute < 690:
        return "10:30-11:30 Late Morning"
    if 690 <= minute < 840:
        return "11:30-14:00 Midday Lunch"
    if 840 <= minute < 900:
        return "14:00-15:00 Afternoon"
    if 900 <= minute < 960:
        return "15:00-16:00 Power Hour"
    return "After/Pre-Market"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, 6)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- model
@dataclass
class GradedTrade:
    lane: str                      # daytrade_operational | validation_operational | validation_sample_b | swing
    symbol: str
    strategy: str
    timestamp: str
    pnl: float
    entry_price: float
    stop_price: float
    target_price: float
    exit_price: float
    qty: float
    exit_reason: str
    direction: str
    planned_risk_usd: Optional[float]
    r_multiple: Optional[float]
    gap_past_stop_usd: float
    gap_past_stop_pct: float
    gap_past_stop_r: float
    target_progress_pct: Optional[float]
    pnl_pct: Optional[float]
    slippage_bps: Optional[float]
    et_date: str
    et_bucket: str
    ict_time: str
    policy_rejected: bool
    hard_safety_pass: Optional[bool]
    engine: str                    # daytrade | swing
    plan_grade: str = "NO_ENTRY"
    exec_grade: str = "N/A"
    quadrant: str = "n/a"


# --------------------------------------------------------------------------- math
def infer_position_direction(rec: Dict[str, Any], default_side: str = "LONG") -> str:
    """LONG/SHORT of the *position*, not of the closing leg.

    TRADE_CLOSED rows frequently store the closing order side (SELL on a LONG trade)
    and a trailed stop_price that has already ratcheted above entry on winning LONGS.
    Therefore realized price-vs-PnL direction is checked FIRST, then target-vs-entry
    geometry, and stop-vs-entry only as a fallback.
    """
    entry = _pos(rec.get("entry_price"))
    stop = _pos(rec.get("stop_price"))
    target = _pos(rec.get("target_price"))
    exit_p = _pos(rec.get("exit_price"))
    pnl = _f(rec.get("pnl", rec.get("realized_pnl"))) or 0.0
    if entry > 0 and exit_p > 0 and abs(exit_p - entry) > 1e-9 and abs(pnl) > 1e-9:
        return "LONG" if (exit_p - entry) * pnl > 0 else "SHORT"
    if entry > 0 and target > 0 and abs(target - entry) > 1e-9:
        return "LONG" if target > entry else "SHORT"
    if entry > 0 and stop > 0 and abs(entry - stop) > 1e-9:
        return "LONG" if stop < entry else "SHORT"
    if str(rec.get("strategy") or "").upper() == "SWING_MODERN":
        return "LONG"
    side = str(rec.get("side") or "").upper()
    if side == "BUY":
        return "LONG"
    if side == "SELL":
        return "SHORT"
    return default_side


def compute_trade_math(rec: Dict[str, Any], direction: str) -> Dict[str, Any]:
    entry = _pos(rec.get("entry_price"))
    stop = _pos(rec.get("stop_price"))
    init_stop = _pos(rec.get("initial_stop_price"))
    target = _pos(rec.get("target_price"))
    exit_p = _pos(rec.get("exit_price"))
    qty = abs(_f(rec.get("qty")) or 0.0)
    pnl = _f(rec.get("pnl", rec.get("realized_pnl"))) or 0.0

    risk_stop = init_stop if init_stop > 0 else stop
    trailed_past_entry = (
        entry > 0 and risk_stop > 0
        and ((direction == "LONG" and risk_stop >= entry) or (direction == "SHORT" and risk_stop <= entry))
    )
    planned_risk: Optional[float] = None
    if entry > 0 and risk_stop > 0 and qty > 0 and abs(entry - risk_stop) > 1e-9 and not trailed_past_entry:
        planned_risk = abs(entry - risk_stop) * qty
    r_mult = (pnl / planned_risk) if (planned_risk is not None and planned_risk > 0) else None

    gap_usd = gap_pct = gap_r = 0.0
    if stop > 0 and exit_p > 0:
        diff = 0.0
        if direction == "LONG" and exit_p < stop:
            diff = stop - exit_p
        elif direction == "SHORT" and exit_p > stop:
            diff = exit_p - stop
        if diff > 0:
            gap_usd = diff * qty
            gap_pct = diff / stop * 100.0
            gap_r = (gap_usd / planned_risk) if (planned_risk and planned_risk > 0) else 0.0

    target_progress: Optional[float] = None
    if target > 0 and entry > 0 and exit_p > 0 and abs(target - entry) > 1e-9:
        if direction == "LONG":
            target_progress = (exit_p - entry) / (target - entry)
        else:
            target_progress = (entry - exit_p) / (entry - target)

    pnl_pct = _f(rec.get("pnl_pct"))
    if pnl_pct is None and entry > 0 and qty > 0:
        pnl_pct = pnl / (entry * qty) * 100.0

    return {
        "planned_risk_usd": planned_risk,
        "r_multiple": r_mult,
        "gap_past_stop_usd": gap_usd,
        "gap_past_stop_pct": gap_pct,
        "gap_past_stop_r": gap_r,
        "target_progress_pct": target_progress,
        "pnl_pct": pnl_pct,
    }


# --------------------------------------------------------------------------- grading
def plan_grade(t: GradedTrade) -> str:
    if t.exit_reason == "EMERGENCY_FLATTEN" and t.pnl < 0:
        return "F"
    if t.hard_safety_pass is False:
        return "F"
    if t.stop_price <= 0 and t.pnl <= -50.0 and t.engine == "daytrade":
        return "F"
    if t.pnl < 0 and (
        t.gap_past_stop_r >= 0.25
        or t.gap_past_stop_pct >= 0.50
        or (t.r_multiple is not None and t.r_multiple <= -1.25)
    ):
        return "D"
    if t.pnl > 0:
        if (
            (t.r_multiple is not None and t.r_multiple >= 1.50)
            or (t.target_progress_pct is not None and t.target_progress_pct >= 0.90)
            or t.exit_reason in ("TAKE_PROFIT", "LIMIT")
            or (t.planned_risk_usd is None and t.pnl_pct is not None and t.pnl_pct >= 2.0)
        ):
            return "A"
        return "B"
    return "C"


def exec_grade(t: GradedTrade) -> str:
    if (
        t.exit_reason == "EMERGENCY_FLATTEN"
        or t.strategy in UNATTRIBUTED_STRATEGIES
        or t.gap_past_stop_r >= 0.50
        or (t.slippage_bps is not None and abs(t.slippage_bps) >= 25.0)
        or t.policy_rejected
    ):
        return "E3"
    if (
        t.gap_past_stop_r >= 0.10
        or (t.slippage_bps is not None and abs(t.slippage_bps) >= 5.0)
        or (t.exit_reason == "EOD_FLATTEN" and t.pnl < 0)
        or (
            t.pnl > 0
            and t.exit_reason == "MARKET_EXIT"
            and t.r_multiple is not None
            and t.r_multiple < 0.50
            and t.target_price > 0
        )
    ):
        return "E2"
    return "E1"


def quadrant_of(plan: str, execg: str) -> str:
    if plan in ("A", "B"):
        return "good_plan_good_exec" if execg == "E1" else "good_plan_bad_exec"
    if plan == "C":
        return "bad_plan_good_exec" if execg == "E1" else "bad_plan_bad_exec"
    if plan in ("D", "F"):
        return "bad_plan_bad_exec"
    return "n/a"


def grade_trade(t: GradedTrade) -> GradedTrade:
    t.plan_grade = plan_grade(t)
    t.exec_grade = exec_grade(t)
    t.quadrant = quadrant_of(t.plan_grade, t.exec_grade)
    return t


# --------------------------------------------------------------------------- builders
def _build(rec: Dict[str, Any], lane: str, engine: str, *, strategy: Optional[str] = None,
           exit_reason: Optional[str] = None, slippage_bps: Optional[float] = None,
           ts_value: Any = None) -> Optional[GradedTrade]:
    ts = parse_ts(ts_value or rec.get("timestamp") or rec.get("exit_time"))
    pnl = _f(rec.get("pnl", rec.get("realized_pnl")))
    if pnl is None:
        return None
    direction = infer_position_direction(rec)
    m = compute_trade_math(rec, direction)
    dt_et = to_et(ts) if ts else None
    bucket = et_hour_bucket(dt_et) if (dt_et and engine == "daytrade") else ("n/a (swing)" if engine == "swing" else "unknown")
    t = GradedTrade(
        lane=lane,
        symbol=str(rec.get("symbol") or "?").upper(),
        strategy=str(strategy if strategy is not None else (rec.get("strategy") or "UNKNOWN")).upper(),
        timestamp=ts.isoformat() if ts else "",
        pnl=pnl,
        entry_price=_pos(rec.get("entry_price")),
        stop_price=_pos(rec.get("stop_price")),
        target_price=_pos(rec.get("target_price")),
        exit_price=_pos(rec.get("exit_price")),
        qty=abs(_f(rec.get("qty")) or 0.0),
        exit_reason=str(exit_reason if exit_reason is not None else (rec.get("exit_reason") or "UNKNOWN")).upper(),
        direction=direction,
        slippage_bps=slippage_bps,
        et_date=dt_et.strftime("%Y-%m-%d") if dt_et else "unknown",
        et_bucket=bucket,
        ict_time=ts.astimezone(ICT).strftime("%Y-%m-%d %H:%M:%S") if ts else "",
        policy_rejected=bool(rec.get("policy_rejected") is True),
        hard_safety_pass=(rec.get("hard_safety_pass") if isinstance(rec.get("hard_safety_pass"), bool) else None),
        engine=engine,
        **m,
    )
    return grade_trade(t)


# --------------------------------------------------------------------------- loaders
def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def _is_excluded(rec: Dict[str, Any]) -> Tuple[bool, str]:
    ids = {str(rec.get("order_id") or ""), str(rec.get("client_order_id") or ""), str(rec.get("parent_order_id") or "")}
    if any(tid in ident for tid in TEST_ARTIFACT_ORDER_IDS for ident in ids if ident):
        return True, "test_artifact"
    commit = str(rec.get("git_commit") or rec.get("commit") or "")
    if (
        any(qc in commit for qc in QUARANTINED_COMMITS)
        or rec.get("quarantined_from_production_budget") is True
        or rec.get("quarantined") is True
    ):
        return True, "quarantined"
    return False, ""


def load_daytrade_operational(path: Path) -> Tuple[List[GradedTrade], Dict[str, Any]]:
    closed: List[Dict[str, Any]] = []
    fills: Dict[str, Dict[str, Any]] = {}
    stats = {"excluded_test_artifact": 0, "excluded_quarantined": 0, "parse_skipped": 0}
    for rec in _iter_jsonl(path):
        excluded, why = _is_excluded(rec)
        if excluded:
            stats["excluded_test_artifact" if why == "test_artifact" else "excluded_quarantined"] += 1
            continue
        etype = rec.get("event_type") or rec.get("type")
        if etype in ("TRADE", "TRADE_CLOSED") and rec.get("exit_price") is not None:
            closed.append(rec)
        elif etype == "FILL":
            for key in ("order_id", "broker_order_id"):
                if rec.get(key):
                    fills[str(rec[key])] = rec
    closed.sort(key=lambda r: str(r.get("timestamp", "")))
    trades: List[GradedTrade] = []
    for rec in closed:
        slip: Optional[float] = None
        for key in ("exit_order_id", "order_id"):
            fill = fills.get(str(rec.get(key) or ""))
            if fill:
                fp, ep = _pos(fill.get("fill_price")), _pos(fill.get("expected_price"))
                if fp > 0 and ep > 0:
                    slip = abs(fp - ep) / ep * 10000.0
                    break
        t = _build(rec, "daytrade_operational", "daytrade", slippage_bps=slip)
        if t is None:
            stats["parse_skipped"] += 1
        else:
            trades.append(t)
    stats["graded"] = len(trades)
    return trades, stats


def load_validation(path: Path) -> Tuple[List[GradedTrade], List[GradedTrade], Dict[str, Any]]:
    op: List[GradedTrade] = []
    sample_b: List[GradedTrade] = []
    no_entry = Counter()
    gates = Counter()
    status_counts = Counter()
    for rec in _iter_jsonl(path):
        status = str(rec.get("status") or "")
        status_counts[status] += 1
        if status == "CLOSED":
            is_b = (
                rec.get("quarantined_from_production_budget") is True
                or rec.get("policy_rejected") is True
                or rec.get("validation_only") is True
            )
            slip = _f(rec.get("slippage_bps"))
            lane = "validation_sample_b" if is_b else "validation_operational"
            t = _build(rec, lane, "daytrade", slippage_bps=slip)
            if t is not None:
                (sample_b if is_b else op).append(t)
        elif status in ("PRE_CHECK_SKIPPED", "EXPIRED", "CANCELLED"):
            no_entry[status] += 1
            gates[str(rec.get("terminal_gate") or "unknown")] += 1
    for lst in (op, sample_b):
        lst.sort(key=lambda t: t.timestamp)
    summary = {
        "status_counts": dict(status_counts),
        "no_entry_total": sum(no_entry.values()),
        "no_entry_by_status": dict(no_entry),
        "no_entry_top_terminal_gates": gates.most_common(8),
        "order_error": status_counts.get("ORDER_ERROR", 0),
        "filled_open": status_counts.get("FILLED", 0),
    }
    return op, sample_b, summary


_SWING_EXIT_MAP = {"STOP": "STOP_OUT", "LIMIT": "TAKE_PROFIT", "MARKET": "MARKET_EXIT"}


def find_latest_swing_csv() -> Optional[Path]:
    files = sorted(glob.glob(str(BASE_DIR / "reports" / "swg_closed_*.csv")))
    return Path(files[-1]) if files else None


def load_swing(path: Optional[Path]) -> Tuple[List[GradedTrade], Dict[str, Any]]:
    stats: Dict[str, Any] = {"source": str(path) if path else None, "rows": 0, "excluded_non_swing_rows": 0}
    if path is None or not Path(path).exists():
        return [], stats
    trades: List[GradedTrade] = []
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            stats["rows"] += 1
            strat = str(row.get("strategy") or "").upper()
            cid = str(row.get("entry_cid") or "")
            if cid.startswith("dt_") or not (strat == "SWING_MODERN" or cid.startswith("swg_")):
                stats["excluded_non_swing_rows"] += 1
                continue
            exit_type = str(row.get("exit_type") or "").upper()
            rec = dict(row)
            rec["pnl"] = row.get("realized_pnl")
            t = _build(
                rec, "swing", "swing", strategy=strat or "SWING_MODERN",
                exit_reason=_SWING_EXIT_MAP.get(exit_type, exit_type or "UNKNOWN"),
                ts_value=row.get("exit_time"),
            )
            if t is not None:
                trades.append(t)
    trades.sort(key=lambda t: t.timestamp)
    stats["graded"] = len(trades)
    return trades, stats


# --------------------------------------------------------------------------- aggregation
def aggregate(trades: List[GradedTrade]) -> Dict[str, Any]:
    n = len(trades)
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl < 0]
    gp = sum(t.pnl for t in wins)
    gl = sum(abs(t.pnl) for t in losses)
    rs = [t.r_multiple for t in trades if t.r_multiple is not None]
    return {
        "n": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": (len(wins) / n * 100.0) if n else 0.0,
        "gross_profit": gp,
        "gross_loss": gl,
        "total_pnl": sum(t.pnl for t in trades),
        "profit_factor": (gp / gl) if gl > 0 else None,
        "avg_win": (gp / len(wins)) if wins else 0.0,
        "avg_loss": (gl / len(losses)) if losses else 0.0,
        "avg_r": (sum(rs) / len(rs)) if rs else None,
        "grade_d_count": sum(1 for t in trades if t.plan_grade == "D"),
        "gap_overshoot_usd": sum(t.gap_past_stop_usd for t in trades),
        "base_rate_trust": "ok" if n >= MIN_TRUSTED_N else "too_few_to_trust",
    }


def cohort(trades: List[GradedTrade], key_fn) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[GradedTrade]] = defaultdict(list)
    for t in trades:
        buckets[str(key_fn(t))].append(t)
    rows = {k: aggregate(v) for k, v in buckets.items()}
    return dict(sorted(rows.items(), key=lambda kv: kv[1]["total_pnl"]))


_LEAK_TEXT = {
    "grade_d_stop_gaps": (
        "Stops gapped through (Grade D)",
        "Stop ကို ကျော်ပြီး ဈေးခုန်ကျသွားသော အရှုံးများ (Grade D)",
        "Review which setups/hours produce stop gaps and consider a smaller size or wider-spread filter for them (suggest-only; needs a feature flag + N>=30 evidence).",
        "ဘယ် setup/အချိန်တွေမှာ stop gap ဖြစ်လဲ ပြန်ကြည့်ပြီး size လျှော့ခြင်း/filter ထည့်ခြင်းကို စဉ်းစားပါ (အကြံပြုချက်သာ — feature flag နှင့် N>=30 အထောက်အထား လိုသည်)။",
    ),
    "grade_f_safety_failures": (
        "Safety / unprotected failures (Grade F)",
        "လုံခြုံရေးကျိုးပေါက်မှု/Stop မရှိသော အရှုံးများ (Grade F)",
        "Audit every Grade F trade first: emergency flattens and trades without a stop must have a root cause (suggest-only).",
        "Grade F trade တိုင်းကို အရင်စစ်ပါ — emergency flatten နှင့် stop မရှိသော trade များ၏ အကြောင်းရင်းကို ရှာပါ (အကြံပြုချက်သာ)။",
    ),
    "unattributed_or_reconciled": (
        "Unattributed / reconciled trades (strategy UNKNOWN or RECONCILED)",
        "Strategy မသိရ/Reconcile လုပ်ထားသော trade များ (UNKNOWN / RECONCILED)",
        "Fix strategy attribution on fills so losses can be traced to a setup before tuning anything (telemetry fix, no strategy change).",
        "ဘာမှ မပြင်ခင် fill တွေမှာ strategy attribution ကို အရင်ပြင်ပါ (telemetry ပြင်ဆင်မှုသာ — strategy မပြောင်းပါ)။",
    ),
    "strategy": (
        "Worst named strategy",
        "အရှုံးအများဆုံး strategy",
        "Shadow-study this strategy before any change; do not modify live parameters (Phase C freeze).",
        "ဒီ strategy ကို Shadow နဲ့ အရင်လေ့လာပါ — Live parameter မပြောင်းပါနဲ့ (Phase C freeze)။",
    ),
    "et_hour": (
        "Worst ET hour bucket",
        "အရှုံးအများဆုံး ET အချိန်ဘောင်",
        "Study this time window in shadow (e.g. a time filter behind a feature flag, default off).",
        "ဒီအချိန်ဘောင်ကို Shadow နဲ့ လေ့လာပါ (feature flag, default off နဲ့ time filter စမ်းနိုင်သည်)။",
    ),
    "symbol": (
        "Worst symbol (n>=3)",
        "အရှုံးအများဆုံး symbol (n>=3)",
        "Check whether this symbol's spread/volatility fits the setups (shadow review only).",
        "ဒီ symbol ရဲ့ spread/volatility က setup နဲ့ ကိုက်မကိုက် စစ်ပါ (Shadow review သာ)။",
    ),
}


def compute_top_leaks(trades: List[GradedTrade]) -> Dict[str, Any]:
    agg = aggregate(trades)
    gross_loss = agg["gross_loss"]
    candidates: List[Dict[str, Any]] = []

    def add(key: str, subset: List[GradedTrade], label_suffix: str = "") -> None:
        if not subset:
            return
        total = sum(t.pnl for t in subset)
        if total >= 0:
            return
        en, mm, _, _ = _LEAK_TEXT[key]
        candidates.append({
            "key": key,
            "label_en": en + label_suffix,
            "label_mm": mm + label_suffix,
            "n": len(subset),
            "total_pnl": total,
            "gap_overshoot_usd": sum(t.gap_past_stop_usd for t in subset),
            "share_of_gross_loss_pct": (abs(total) / gross_loss * 100.0) if gross_loss > 0 else 0.0,
        })

    add("grade_d_stop_gaps", [t for t in trades if t.plan_grade == "D"])
    add("grade_f_safety_failures", [t for t in trades if t.plan_grade == "F"])
    add("unattributed_or_reconciled", [t for t in trades if t.strategy in UNATTRIBUTED_STRATEGIES])

    def worst(group: Dict[str, Dict[str, Any]], key: str, member, min_n: int = 1, skip=()) -> None:
        pick = [(k, v) for k, v in group.items() if v["n"] >= min_n and k not in skip and v["total_pnl"] < 0]
        if not pick:
            return
        name, _ = min(pick, key=lambda kv: kv[1]["total_pnl"])
        add(key, [t for t in trades if member(t) == name], f": {name}")

    worst(cohort(trades, lambda t: t.strategy), "strategy", lambda t: t.strategy, skip=UNATTRIBUTED_STRATEGIES)
    worst(cohort(trades, lambda t: t.et_bucket), "et_hour", lambda t: t.et_bucket)
    worst(cohort(trades, lambda t: t.symbol), "symbol", lambda t: t.symbol, min_n=3)

    candidates.sort(key=lambda c: c["total_pnl"])
    top3 = candidates[:3]
    one_thing = None
    if top3:
        key = top3[0]["key"]
        _, _, sugg_en, sugg_mm = _LEAK_TEXT[key]
        one_thing = {
            "leak_key": key,
            "total_pnl": top3[0]["total_pnl"],
            "suggestion_en": sugg_en,
            "suggestion_mm": sugg_mm,
            "auto_applied": False,
        }
    return {
        "top3": top3,
        "all_candidates": candidates,
        "the_one_thing": one_thing,
        "note": "Leak buckets can overlap (one trade may sit in several buckets); do not add them up.",
    }


def build_post_mortems(trades: List[GradedTrade], daily_loss_limit: float = DAILY_LOSS_LIMIT_USD) -> Dict[str, Any]:
    def tags(t: GradedTrade) -> List[str]:
        out = []
        if t.plan_grade in ("D", "F"):
            out.append(f"Grade {t.plan_grade}")
        if t.exec_grade == "E3":
            out.append("E3")
        if t.strategy in UNATTRIBUTED_STRATEGIES:
            out.append(t.strategy)
        if t.gap_past_stop_usd > 0:
            out.append("stop_gap")
        return out

    bad = [
        t for t in trades
        if (t.r_multiple is not None and t.r_multiple <= -2.0)
        or (t.planned_risk_usd is None and t.pnl <= -100.0)
    ]
    bad.sort(key=lambda t: t.pnl)
    trade_level = [
        {
            "symbol": t.symbol, "strategy": t.strategy, "timestamp": t.timestamp, "pnl": t.pnl,
            "r_multiple": t.r_multiple, "exit_reason": t.exit_reason,
            "plan_grade": t.plan_grade, "exec_grade": t.exec_grade, "root_cause_tags": tags(t),
        }
        for t in bad[:10]
    ]
    per_day: Dict[str, List[GradedTrade]] = defaultdict(list)
    for t in trades:
        per_day[t.et_date].append(t)
    day_level = []
    for day, ts in sorted(per_day.items()):
        total = sum(t.pnl for t in ts)
        if total <= -abs(daily_loss_limit):
            worst_t = min(ts, key=lambda t: t.pnl)
            counter = Counter(tag for t in ts for tag in tags(t))
            day_level.append({
                "et_date": day, "n_trades": len(ts), "day_pnl": total,
                "worst_trade": {"symbol": worst_t.symbol, "pnl": worst_t.pnl, "strategy": worst_t.strategy},
                "root_cause_tags": dict(counter.most_common(5)),
            })
    return {
        "trade_level_total": len(bad),
        "trade_level_top10": trade_level,
        "day_level_total": len(day_level),
        "day_level": day_level,
        "daily_loss_limit": daily_loss_limit,
    }


MATRIX_KEYS = ("good_plan_good_exec", "good_plan_bad_exec", "bad_plan_good_exec", "bad_plan_bad_exec")


def analyze_lane(trades: List[GradedTrade]) -> Dict[str, Any]:
    matrix = {k: aggregate([t for t in trades if t.quadrant == k]) for k in MATRIX_KEYS}
    return {
        "summary": aggregate(trades),
        "plan_matrix": matrix,
        "by_plan_grade": cohort(trades, lambda t: t.plan_grade),
        "by_exec_grade": cohort(trades, lambda t: t.exec_grade),
        "by_strategy": cohort(trades, lambda t: t.strategy),
        "by_exit_reason": cohort(trades, lambda t: t.exit_reason),
        "by_et_hour": cohort(trades, lambda t: t.et_bucket),
        "by_symbol": cohort(trades, lambda t: t.symbol),
        "top_leaks": compute_top_leaks(trades),
        "post_mortems": build_post_mortems(trades),
    }


def cross_engine_overlap(daytrade: List[GradedTrade], swing: List[GradedTrade]) -> List[Dict[str, Any]]:
    """Read-only telemetry only: same underlying traded in both sub-accounts (Option A)."""
    dt_by, sw_by = defaultdict(list), defaultdict(list)
    for t in daytrade:
        dt_by[t.symbol].append(t)
    for t in swing:
        sw_by[t.symbol].append(t)
    rows = []
    for sym in sorted(set(dt_by) & set(sw_by)):
        rows.append({
            "symbol": sym,
            "daytrade_account": "PA3UODIC5JTA", "daytrade_trades": len(dt_by[sym]),
            "daytrade_net_pnl": sum(t.pnl for t in dt_by[sym]),
            "swing_account": "PA3R71I7JFDZ", "swing_trades": len(sw_by[sym]),
            "swing_net_pnl": sum(t.pnl for t in sw_by[sym]),
        })
    return rows


def build_report(journal: Path, validation: Path, swing_csv: Optional[Path]) -> Dict[str, Any]:
    dt_trades, dt_stats = load_daytrade_operational(journal)
    val_op, val_b, val_summary = load_validation(validation)
    sw_trades, sw_stats = load_swing(swing_csv)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "inputs": {"daytrade_journal": str(journal), "validation_ledger": str(validation), "swing_csv": str(swing_csv) if swing_csv else None},
        "load_stats": {"daytrade_operational": dt_stats, "validation": val_summary, "swing": sw_stats},
        "lanes": {
            "daytrade_operational": analyze_lane(dt_trades),
            "validation_operational": analyze_lane(val_op),
            "validation_sample_b": analyze_lane(val_b),
            "swing": analyze_lane(sw_trades),
        },
        "cross_engine_overlap": cross_engine_overlap(dt_trades, sw_trades),
        "disclaimer_mm": "ဤ report သည် ဖတ်ရှုစစ်ဆေးမှုသာဖြစ်ပြီး Strategy/Config/Order မည်သည့်အရာကိုမျှ မပြောင်းလဲပါ။ Sample A (operational) နှင့် Sample B (counterfactual) ကို မရောပါ။",
    }


# --------------------------------------------------------------------------- markdown
def _money(x: Optional[float]) -> str:
    return "n/a" if x is None else f"${x:,.2f}"


def _pf(x: Optional[float]) -> str:
    return "n/a (no losses)" if x is None else f"{x:.2f}"


def _cohort_table(rows: Dict[str, Dict[str, Any]], limit: int = 12) -> List[str]:
    out = ["| Cohort | n | Win% | Total P&L | PF | Avg Win | Avg Loss | Grade D | Trust |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name, r in list(rows.items())[:limit]:
        out.append(
            f"| {name} | {r['n']} | {r['win_rate_pct']:.1f}% | {_money(r['total_pnl'])} | {_pf(r['profit_factor'])} "
            f"| {_money(r['avg_win'])} | {_money(r['avg_loss'])} | {r['grade_d_count']} | {r['base_rate_trust']} |"
        )
    return out


LANE_TITLES = {
    "daytrade_operational": ("DAYTRADE OPERATIONAL (Sample A)", "Daytrade operational ledger (Sample A)"),
    "validation_operational": ("VALIDATION - OPERATIONAL CLOSED", "Validation ledger — operational closed"),
    "validation_sample_b": ("VALIDATION - SAMPLE B (quarantined / policy-rejected)", "Counterfactual/quarantine sample (Sample B) — Sample A နှင့် မရောပါ"),
    "swing": ("SWING (sub-account PA3R71I7JFDZ)", "Swing sub-account lane — Daytrade နှင့် သီးခြား"),
}


def render_markdown(report: Dict[str, Any], lang: str = "hybrid") -> str:
    mm = lang in ("hybrid", "mm")
    L: List[str] = ["# Wave 1 Grade Report (read-only)", "", f"Generated (UTC): {report['generated_at_utc']}", ""]
    if mm:
        L += [f"> {report['disclaimer_mm']}", ""]
    for lane, data in report["lanes"].items():
        s = data["summary"]
        title_en, title_mm = LANE_TITLES[lane]
        L += [f"## {title_en}", ""]
        if mm:
            L += [f"_{title_mm}_", ""]
        if s["n"] == 0:
            L += ["No closed trades in this lane.", ""]
            continue
        L += [
            f"**BASE RATE**: n={s['n']} ({s['base_rate_trust']}) | Win rate {s['win_rate_pct']:.1f}% | "
            f"PF {_pf(s['profit_factor'])} | Total {_money(s['total_pnl'])} | Avg win {_money(s['avg_win'])} | Avg loss {_money(s['avg_loss'])}",
            "",
        ]
        if s["base_rate_trust"] != "ok" and mm:
            L += [f"> n={s['n']} < {MIN_TRUSTED_N} — နမူနာ နည်းလွန်းသဖြင့် မယုံကြည်သင့်ပါ (too few to trust)။", ""]
        L += ["### PLAN GRADE x EXEC GRADE", "", "| Quadrant | n | Total P&L | Avg Loss |", "|---|---:|---:|---:|"]
        for k, v in data["plan_matrix"].items():
            L.append(f"| {k} | {v['n']} | {_money(v['total_pnl'])} | {_money(v['avg_loss'])} |")
        L += ["", "**By PLAN GRADE**", ""] + _cohort_table(data["by_plan_grade"])
        L += ["", "**By EXEC GRADE**", ""] + _cohort_table(data["by_exec_grade"])
        L += ["", "### TOP 3 LEAKS (in $)", ""]
        leaks = data["top_leaks"]
        if not leaks["top3"]:
            L.append("No negative-P&L leak bucket found.")
        for i, lk in enumerate(leaks["top3"], 1):
            label = lk["label_en"] + (f" / {lk['label_mm']}" if mm else "")
            L.append(
                f"{i}. {label} — n={lk['n']}, **{_money(lk['total_pnl'])}** "
                f"({lk['share_of_gross_loss_pct']:.1f}% of gross loss, stop-gap overshoot {_money(lk['gap_overshoot_usd'])})"
            )
        L.append(f"\n_{leaks['note']}_")
        one = leaks["the_one_thing"]
        if one:
            L += ["", f"**THE ONE THING (suggest-only, not applied)**: {one['suggestion_en']}"]
            if mm:
                L.append(f"\n{one['suggestion_mm']}")
        pm = data["post_mortems"]
        L += ["", f"### POST-MORTEM (<= -2R trades: {pm['trade_level_total']} | days <= -${pm['daily_loss_limit']:.0f}: {pm['day_level_total']})", ""]
        for r in pm["trade_level_top10"][:5]:
            rm = "n/a" if r["r_multiple"] is None else f"{r['r_multiple']:.2f}R"
            L.append(f"- {r['timestamp'][:10]} {r['symbol']} ({r['strategy']}) {_money(r['pnl'])} {rm} [{r['exit_reason']}] grades {r['plan_grade']}/{r['exec_grade']} tags={r['root_cause_tags']}")
        for d in pm["day_level"][:5]:
            L.append(f"- DAY {d['et_date']}: {_money(d['day_pnl'])} over {d['n_trades']} trades, worst {d['worst_trade']['symbol']} {_money(d['worst_trade']['pnl'])} tags={d['root_cause_tags']}")
        L += ["", "### Cohorts", "", "**By strategy**", ""] + _cohort_table(data["by_strategy"])
        L += ["", "**By exit reason**", ""] + _cohort_table(data["by_exit_reason"])
        if lane != "swing":
            L += ["", "**By ET hour (close time)**", ""] + _cohort_table(data["by_et_hour"])
        L += ["", "**By symbol (worst 12)**", ""] + _cohort_table(data["by_symbol"]) + [""]
    v = report["load_stats"]["validation"]
    L += ["## VALIDATION NO-ENTRY / SKIPPED SUMMARY", "", f"- Skipped/no-entry records: {v['no_entry_total']} {v['no_entry_by_status']}",
          f"- ORDER_ERROR: {v['order_error']} | FILLED (open): {v['filled_open']}",
          f"- Top terminal gates: {v['no_entry_top_terminal_gates']}", ""]
    L += ["## CROSS-ENGINE TELEMETRY (read-only, Option A)", ""]
    if not report["cross_engine_overlap"]:
        L.append("No symbol traded in both sub-accounts within the loaded samples.")
    else:
        L += ["| Symbol | Daytrade n | Daytrade P&L | Swing n | Swing P&L |", "|---|---:|---:|---:|---:|"]
        for r in report["cross_engine_overlap"]:
            L.append(f"| {r['symbol']} | {r['daytrade_trades']} | {_money(r['daytrade_net_pnl'])} | {r['swing_trades']} | {_money(r['swing_net_pnl'])} |")
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- CLI
def _terminal_summary(report: Dict[str, Any]) -> str:
    lines = ["=" * 70, "  WAVE 1 GRADE REPORT (read-only)", "=" * 70]
    for lane, data in report["lanes"].items():
        s = data["summary"]
        lines.append(
            f"  {lane:<24} n={s['n']:<4} win={s['win_rate_pct']:.1f}% PF={_pf(s['profit_factor'])} "
            f"P&L={_money(s['total_pnl'])} avgW={_money(s['avg_win'])} avgL={_money(s['avg_loss'])} [{s['base_rate_trust']}]"
        )
        for i, lk in enumerate(data["top_leaks"]["top3"], 1):
            lines.append(f"      leak {i}: {lk['label_en']} n={lk['n']} {_money(lk['total_pnl'])}")
    lines.append("=" * 70)
    return "\n".join(lines)


def run_cli_from_args(args: Any) -> int:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    journal = Path(getattr(args, "daytrade_journal", None) or DEFAULT_JOURNAL)
    validation = Path(getattr(args, "validation_ledger", None) or DEFAULT_VALIDATION)
    swing_arg = getattr(args, "swing_csv", None)
    swing_csv = Path(swing_arg) if swing_arg else find_latest_swing_csv()
    out_json = Path(getattr(args, "out_json", None) or DEFAULT_OUT_JSON)
    out_md = Path(getattr(args, "out_md", None) or DEFAULT_OUT_MD)
    lang = getattr(args, "lang", None) or "hybrid"

    report = build_report(journal, validation, swing_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(render_markdown(report, lang=lang), encoding="utf-8")
    print(_terminal_summary(report))
    print(f"  JSON: {out_json}\n  MD  : {out_md}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Wave 1 read-only dual grading / leaks / post-mortem report")
    p.add_argument("--daytrade-journal", default=None)
    p.add_argument("--validation-ledger", default=None)
    p.add_argument("--swing-csv", default=None)
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    p.add_argument("--lang", choices=["hybrid", "en", "mm"], default="hybrid")
    return run_cli_from_args(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
