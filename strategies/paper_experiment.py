"""
Paper-Only Daytrade Experiment Mode & Cohort Evaluation Helper (Task P2).

Strictly enforces:
1. Default is BASELINE (confidence_floor=0.60, lunch_score_min=60.0).
2. Single-variable variants only:
   - BASELINE: confidence_floor=0.60, lunch_score_min=60.0
   - EXP_CONF_059: confidence_floor=0.59, lunch_score_min=60.0
   - EXP_LUNCH_55: confidence_floor=0.60, lunch_score_min=55.0
   Variants can NEVER be combined.
3. Hard fail-closed guard: Non-baseline variants are strictly forbidden on live-money
   accounts or endpoints and raise RuntimeError("LIVE_ACCOUNT_EXPERIMENT_FORBIDDEN: ...").
4. Core safety invariants (MIN_RR=1.50, MAX_ALLOWED_CHASE=0.15, MAX_DAILY_LOSS=$300,
   spread/stale-data/stop-protection/broker-reconciliation gates) remain strictly unchanged.
5. Cohort evaluation cleanly separates PRODUCTION_PAPER trades from VALIDATION_1SH (val_*)
   probe trades.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional

import config

ALLOWED_VARIANTS = ("BASELINE", "EXP_CONF_059", "EXP_LUNCH_55")


def is_validation_1sh_record(record: Dict[str, Any]) -> bool:
    """Return True if a trade/order record belongs to the 1-share validation lane (val_*)."""
    if not isinstance(record, dict):
        return False
    if record.get("validation_only") is True:
        return True
    lane = str(record.get("lane") or record.get("cohort") or "").strip().upper()
    if lane in ("VALIDATION_1SH", "VALIDATION", "PAPER_VALIDATION"):
        return True
    for key in (
        "client_order_id",
        "entry_client_order_id",
        "order_id",
        "entry_order_id",
        "signal_id",
        "idempotency_key",
    ):
        val = str(record.get(key) or "").strip()
        if val.startswith("val_") or ":val_" in val:
            return True
    return False


def assert_paper_only_experiment_allowed(
    variant: str,
    *,
    paper_trading: Optional[bool] = None,
    base_url: Optional[str] = None,
    account_id: Optional[str] = None,
    bridge: Optional[Any] = None,
) -> None:
    """
    Fail-closed guard ensuring non-BASELINE experiment variants can never activate
    on a live-money account or non-paper endpoint.
    """
    norm_variant = str(variant or "BASELINE").strip().upper()
    if norm_variant == "BASELINE":
        return

    is_paper = getattr(config, "PAPER_TRADING", True) if paper_trading is None else bool(paper_trading)
    if not is_paper:
        raise RuntimeError(
            f"LIVE_ACCOUNT_EXPERIMENT_FORBIDDEN: Variant '{norm_variant}' requires PAPER_TRADING=True "
            f"(got PAPER_TRADING={is_paper})."
        )

    resolved_url = (
        str(getattr(config, "ALPACA_PAPER_BASE_URL", "https://paper-api.alpaca.markets"))
        if base_url is None
        else str(base_url)
    ).strip().lower()
    if "paper-api.alpaca.markets" not in resolved_url:
        raise RuntimeError(
            f"LIVE_ACCOUNT_EXPERIMENT_FORBIDDEN: Variant '{norm_variant}' requires paper endpoint "
            f"'paper-api.alpaca.markets' (got '{resolved_url}')."
        )

    live_acct = str(getattr(config, "LIVE_ACCOUNT_ID", "") or "").strip().upper()
    resolved_acct = (
        str(getattr(config, "EXPECTED_PAPER_ACCOUNT_ID", "") or "")
        if account_id is None
        else str(account_id or "")
    ).strip().upper()

    if resolved_acct:
        if live_acct and resolved_acct == live_acct:
            raise RuntimeError(
                f"LIVE_ACCOUNT_EXPERIMENT_FORBIDDEN: Variant '{norm_variant}' cannot run on LIVE_ACCOUNT_ID '{resolved_acct}'."
            )
        if not resolved_acct.startswith("PA"):
            raise RuntimeError(
                f"LIVE_ACCOUNT_EXPERIMENT_FORBIDDEN: Variant '{norm_variant}' requires a paper account ID starting with 'PA' "
                f"(got '{resolved_acct}')."
            )

    if bridge is not None:
        bridge_is_paper = getattr(bridge, "is_paper", True)
        if bridge_is_paper is False:
            raise RuntimeError(
                f"LIVE_ACCOUNT_EXPERIMENT_FORBIDDEN: Bridge instance has is_paper=False for variant '{norm_variant}'."
            )
        bridge_mode = str(getattr(bridge, "account_mode", "PAPER") or "PAPER").strip().upper()
        if bridge_mode == "LIVE":
            raise RuntimeError(
                f"LIVE_ACCOUNT_EXPERIMENT_FORBIDDEN: Bridge instance is in LIVE mode for variant '{norm_variant}'."
            )
        bridge_acct = str(getattr(bridge, "account_id", "") or "").strip().upper()
        if bridge_acct and (bridge_acct.startswith("LA") or (live_acct and bridge_acct == live_acct)):
            raise RuntimeError(
                f"LIVE_ACCOUNT_EXPERIMENT_FORBIDDEN: Bridge is connected to live account '{bridge_acct}'."
            )


def resolve_daytrade_experiment_config(
    variant: Optional[str] = None,
    *,
    paper_trading: Optional[bool] = None,
    base_url: Optional[str] = None,
    account_id: Optional[str] = None,
    bridge: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Resolve active daytrade experiment configuration.

    Only one single-variable variant may be selected at a time:
    - BASELINE: confidence_floor=0.60, lunch_score_min=60.0
    - EXP_CONF_059: confidence_floor=0.59, lunch_score_min=60.0
    - EXP_LUNCH_55: confidence_floor=0.60, lunch_score_min=55.0
    """
    raw_variant = getattr(config, "DAYTRADE_EXPERIMENT_VARIANT", "BASELINE") if variant is None else variant
    norm_variant = str(raw_variant or "BASELINE").strip().upper()

    if any(sep in norm_variant for sep in (",", "+", "|", ";", " ")):
        raise ValueError(
            f"INVALID_EXPERIMENT_VARIANT: Combined variants are forbidden ('{norm_variant}'). "
            f"Choose exactly one of {ALLOWED_VARIANTS}."
        )

    if norm_variant not in ALLOWED_VARIANTS:
        raise ValueError(
            f"INVALID_EXPERIMENT_VARIANT: Unknown variant '{norm_variant}'. "
            f"Allowed variants: {ALLOWED_VARIANTS}."
        )

    assert_paper_only_experiment_allowed(
        norm_variant,
        paper_trading=paper_trading,
        base_url=base_url,
        account_id=account_id,
        bridge=bridge,
    )

    confidence_floor = float(getattr(config, "BASELINE_SIGNAL_CONFIDENCE_FLOOR", 0.60))
    lunch_score_min = float(getattr(config, "BASELINE_LUNCH_OPPORTUNITY_SCORE_MIN", 60.0))

    if norm_variant == "EXP_CONF_059":
        confidence_floor = 0.59
    elif norm_variant == "EXP_LUNCH_55":
        lunch_score_min = 55.0

    return {
        "variant": norm_variant,
        "is_experiment": norm_variant != "BASELINE",
        "paper_only": True,
        "confidence_floor": confidence_floor,
        "lunch_score_min": lunch_score_min,
        # Locked Phase A invariants — never relaxed by experiment variants
        "min_rr": 1.50,
        "max_allowed_chase": 0.15,
        "max_daily_loss_dollars": 300.0,
        "execution_safety_enabled": True,
    }


def evaluate_experiment_cohort_metrics(
    records: Iterable[Dict[str, Any]],
    *,
    variant: Optional[str] = None,
    candidate_signals_count: int = 0,
    safety_approved_orders_count: int = 0,
    filled_entries_count: int = 0,
    candidate_signals: Optional[int] = None,
    safety_approved_orders: Optional[int] = None,
    filled_entries: Optional[int] = None,
    starting_equity: float = 100000.0,
) -> Dict[str, Any]:
    """
    Evaluate an experiment cohort from journal/roundtrip records, strictly separating
    PRODUCTION_PAPER trades from VALIDATION_1SH (val_*) probe trades.

    Promotion criteria to retain an experimental setting:
    - closed_trades >= 30
    - net_expectancy > 0.0
    - profit_factor >= 1.25
    - max_drawdown_pct <= 5.0%
    """
    resolved_cfg = resolve_daytrade_experiment_config(variant=variant)
    all_records = list(records or [])

    validation_1sh_records: List[Dict[str, Any]] = []
    production_entry_ids: set[str] = set()
    closed_production_trades: List[Dict[str, Any]] = []
    seen_closed_keys: set[str] = set()

    for rec in all_records:
        if not isinstance(rec, dict):
            continue
        if is_validation_1sh_record(rec):
            validation_1sh_records.append(rec)
            continue

        rtype = str(rec.get("type") or "").strip().upper()
        status = str(rec.get("status") or "").strip().upper()

        if rtype in ("TRADE", "FILL") and status in ("PLACED", "FILLED", "SUBMITTED"):
            oid = str(rec.get("order_id") or rec.get("entry_order_id") or rec.get("signal_id") or "").strip()
            if oid:
                production_entry_ids.add(oid)

        is_closed = (rtype == "TRADE_CLOSED" and status == "CLOSED") or (
            "pnl" in rec and rtype in ("", "TRADE_CLOSED", "ROUNDTRIP") and rec.get("pnl") is not None
            and rtype not in ("TRADE", "FILL", "DECISION")
        )
        if is_closed:
            dedup_key = str(
                rec.get("idempotency_key")
                or rec.get("order_id")
                or rec.get("entry_order_id")
                or rec.get("exit_order_id")
                or rec.get("signal_id")
                or f"{rec.get('symbol')}:{rec.get('timestamp')}:{rec.get('pnl')}"
            )
            if dedup_key in seen_closed_keys:
                continue
            seen_closed_keys.add(dedup_key)
            closed_production_trades.append(rec)
            oid = str(rec.get("order_id") or rec.get("entry_order_id") or rec.get("signal_id") or "").strip()
            if oid:
                production_entry_ids.add(oid)

    pnls: List[float] = []
    for tr in closed_production_trades:
        try:
            p = float(tr.get("pnl", tr.get("realized_pnl", 0.0)))
            if math.isfinite(p):
                pnls.append(p)
        except (TypeError, ValueError):
            continue

    n_closed = len(pnls)
    wins = sum(1 for p in pnls if p > 1e-9)
    losses = sum(1 for p in pnls if p < -1e-9)
    flats = n_closed - wins - losses

    gross_profit = sum(p for p in pnls if p > 1e-9)
    gross_loss = abs(sum(p for p in pnls if p < -1e-9))
    realized_pnl = round(sum(pnls), 2)

    if gross_loss > 1e-9:
        profit_factor = round(gross_profit / gross_loss, 4)
    elif gross_profit > 1e-9:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    win_rate_pct = round((wins / n_closed) * 100.0, 2) if n_closed > 0 else 0.0
    net_expectancy = round(sum(pnls) / n_closed, 4) if n_closed > 0 else 0.0

    # Cumulative equity & drawdown calculation
    base_eq = float(starting_equity) if starting_equity and starting_equity > 0 else 100000.0
    equity = base_eq
    peak_equity = base_eq
    max_dd_dollars = 0.0
    max_dd_pct = 0.0

    for p in pnls:
        equity += p
        if equity > peak_equity:
            peak_equity = equity
        dd_dollars = peak_equity - equity
        dd_pct = (dd_dollars / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        if dd_dollars > max_dd_dollars:
            max_dd_dollars = dd_dollars
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    eff_filled_in = filled_entries if filled_entries is not None else filled_entries_count
    eff_approved_in = safety_approved_orders if safety_approved_orders is not None else safety_approved_orders_count
    eff_cand_in = candidate_signals if candidate_signals is not None else candidate_signals_count

    filled_entries_val = max(int(eff_filled_in or 0), len(production_entry_ids), n_closed)
    safety_approved = max(int(eff_approved_in or 0), filled_entries_val)
    candidates = max(int(eff_cand_in or 0), safety_approved)

    passes_gate = bool(
        n_closed >= 30
        and net_expectancy > 0.0
        and profit_factor >= 1.25
        and max_dd_pct <= 5.0
    )

    val_pnls = []
    for vr in validation_1sh_records:
        try:
            vp = float(vr.get("pnl", vr.get("realized_pnl", 0.0)))
            if math.isfinite(vp):
                val_pnls.append(vp)
        except (TypeError, ValueError):
            pass

    prod_summary = {
        "trade_count": n_closed,
        "wins": wins,
        "losses": losses,
        "flats": flats,
        "win_rate_pct": win_rate_pct,
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "realized_pnl": realized_pnl,
        "profit_factor": profit_factor,
        "max_drawdown_dollars": round(max_dd_dollars, 2),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "net_expectancy": net_expectancy,
        "net_expectancy_dollars": net_expectancy,
    }
    val_summary = {
        "trade_count": len(validation_1sh_records),
        "realized_pnl": round(sum(val_pnls), 2),
    }

    return {
        "variant": resolved_cfg["variant"],
        "cohort": "PRODUCTION_PAPER",
        "candidate_signals": candidates,
        "safety_approved_orders": safety_approved,
        "filled_entries": filled_entries_val,
        "closed_trades": n_closed,
        "validation_1sh_excluded": len(validation_1sh_records),
        "wins": wins,
        "losses": losses,
        "flats": flats,
        "win_rate_pct": win_rate_pct,
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "realized_pnl": realized_pnl,
        "profit_factor": profit_factor,
        "max_drawdown_dollars": round(max_dd_dollars, 2),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "net_expectancy": net_expectancy,
        "passes_promotion_gate": passes_gate,
        "PRODUCTION_PAPER": prod_summary,
        "VALIDATION_1SH": val_summary,
    }
