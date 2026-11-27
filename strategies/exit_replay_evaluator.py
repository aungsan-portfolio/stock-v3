"""
Task 4 (P3): Offline Exit Replay Comparison Module.

Compares current baseline exit behavior (`BASELINE_EXIT`) against candidate early
time-stop rules (`EARLY_TIME_STOP_10M_025R` and `STALLED_FOLLOW_THROUGH_10M`)
using historical tick/bar sequences with realistic bid/ask spread and slippage
assumptions and strict anti-lookahead-bias enforcement.

IMPORTANT GOVERNANCE INVARIANT:
This module is strictly for offline replay evaluation and unit testing.
No candidate early time-stop rule is activated in live/paper order execution
without positive comparative evidence across an adequate sample.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence


def _parse_ts_epoch(val: Any) -> float:
    """Convert an ISO-8601 string, datetime, or numeric epoch to float UTC seconds."""
    if val is None:
        raise ValueError("Missing timestamp in replay event")
    if isinstance(val, (int, float)):
        f_val = float(val)
        if not math.isfinite(f_val):
            raise ValueError(f"Non-finite numeric timestamp: {val}")
        return f_val
    if isinstance(val, datetime):
        dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    s = str(val).strip()
    if not s:
        raise ValueError("Empty timestamp string")
    try:
        return float(s)
    except ValueError:
        pass
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _extract_event_price_and_spread(
    ev: Dict[str, Any],
    side: str,
    default_spread_bps: float,
    slippage_bps: float,
) -> Dict[str, float]:
    """
    Extract trade/mid price and realistic exit fill price (accounting for bid/ask spread
    and market-order slippage) at a single tick/bar observation without lookahead.
    """
    raw_px = ev.get("price")
    if raw_px is None:
        raw_px = ev.get("close")
    if raw_px is None:
        bid = ev.get("bid")
        ask = ev.get("ask")
        if bid is not None and ask is not None:
            raw_px = 0.5 * (float(bid) + float(ask))
    if raw_px is None:
        raise ValueError(f"Tick/bar event missing price/close: {ev}")

    last_px = float(raw_px)
    high_px = float(ev.get("high", last_px))
    low_px = float(ev.get("low", last_px))

    bid_px = ev.get("bid")
    ask_px = ev.get("ask")
    slip_frac = max(0.0, float(slippage_bps)) / 10000.0
    half_spread_frac = max(0.0, float(default_spread_bps)) / 20000.0

    side_u = str(side).upper().strip()
    if side_u in ("BUY", "LONG"):
        # Exiting a LONG position sells at the bid minus slippage
        if bid_px is not None and float(bid_px) > 0:
            base_exit_px = float(bid_px)
        else:
            base_exit_px = last_px * (1.0 - half_spread_frac)
        realistic_exit_px = base_exit_px * (1.0 - slip_frac)
    else:
        # Exiting a SHORT position buys at the ask plus slippage
        if ask_px is not None and float(ask_px) > 0:
            base_exit_px = float(ask_px)
        else:
            base_exit_px = last_px * (1.0 + half_spread_frac)
        realistic_exit_px = base_exit_px * (1.0 + slip_frac)

    return {
        "last": last_px,
        "high": high_px,
        "low": low_px,
        "realistic_exit_px": round(realistic_exit_px, 6),
    }


def replay_trade_exit_comparison(
    trade: Dict[str, Any],
    ticks_or_bars: Sequence[Dict[str, Any]],
    *,
    max_wait_minutes: float = 10.0,
    min_mfe_r: float = 0.25,
    stalled_mfe_cap_r: float = 0.50,
    stalled_current_r: float = 0.10,
    spread_bps: float = 2.0,
    slippage_bps: float = 1.5,
) -> Dict[str, Any]:
    """
    Replay a single closed trade against chronological tick/bar observations and compare:
      1. `BASELINE_EXIT`: actual broker exit outcome.
      2. `EARLY_TIME_STOP_10M_025R`: exit at `entry_time + max_wait_minutes` if MFE up to
         that moment is `< min_mfe_r` (default `+0.25R`).
      3. `STALLED_FOLLOW_THROUGH_10M`: exit at `entry_time + max_wait_minutes` if MFE up to
         that moment is `< stalled_mfe_cap_r` (`+0.50R`) AND current excursion at the
         checkpoint has stalled/reverted below `stalled_current_r` (`+0.10R`).

    Raises `ValueError("LOOKAHEAD_BIAS_VIOLATION: ...")` if `ticks_or_bars` is not sorted
    in non-decreasing chronological order.
    """
    symbol = str(trade.get("symbol") or "UNKNOWN").upper().strip()
    side = "BUY" if str(trade.get("side") or "BUY").upper().strip() in ("BUY", "LONG") else "SELL"
    qty = float(trade.get("qty") or 0.0)
    if qty <= 0:
        raise ValueError(f"Invalid trade qty for {symbol}: {qty}")

    entry_price = float(trade.get("entry_price") or 0.0)
    stop_price = float(trade.get("stop_price") or 0.0)
    exit_price = float(trade.get("exit_price") or 0.0)
    if entry_price <= 0 or stop_price <= 0 or exit_price <= 0:
        raise ValueError(f"Invalid trade prices for {symbol}: entry={entry_price}, stop={stop_price}, exit={exit_price}")

    risk_per_share = abs(entry_price - stop_price)
    if risk_per_share <= 1e-9:
        raise ValueError(f"Zero initial risk per share for {symbol}: entry={entry_price}, stop={stop_price}")

    entry_epoch = _parse_ts_epoch(trade.get("entry_time"))
    exit_epoch = _parse_ts_epoch(trade.get("exit_time"))
    if exit_epoch < entry_epoch:
        raise ValueError(f"Trade exit_time ({exit_epoch}) precedes entry_time ({entry_epoch}) for {symbol}")

    checkpoint_epoch = entry_epoch + float(max_wait_minutes) * 60.0

    # Enforce strict chronological ordering across input stream (no look-ahead)
    prev_ts: Optional[float] = None
    in_window_events: List[Dict[str, Any]] = []
    for raw_ev in ticks_or_bars:
        ts_val = raw_ev.get("timestamp") if "timestamp" in raw_ev else raw_ev.get("t")
        ev_epoch = _parse_ts_epoch(ts_val)
        if prev_ts is not None and ev_epoch < prev_ts - 1e-6:
            raise ValueError(
                f"LOOKAHEAD_BIAS_VIOLATION: Out-of-order tick/bar timestamp {ev_epoch} < previous {prev_ts} for {symbol}"
            )
        prev_ts = ev_epoch
        if entry_epoch <= ev_epoch <= exit_epoch:
            in_window_events.append({"epoch": ev_epoch, "raw": raw_ev})

    # Baseline realized P&L
    if "realized_pnl" in trade and trade["realized_pnl"] is not None:
        baseline_pnl = float(trade["realized_pnl"])
    else:
        baseline_pnl = (exit_price - entry_price) * qty if side == "BUY" else (entry_price - exit_price) * qty
    baseline_r = baseline_pnl / (risk_per_share * qty)

    # Sequential forward walk up to checkpoint_epoch (strictly causal: only events <= t are visible at t)
    mfe_until_checkpoint_r = 0.0
    mae_until_checkpoint_r = 0.0
    full_trade_mfe_r = 0.0
    full_trade_mae_r = 0.0
    checkpoint_event: Optional[Dict[str, Any]] = None

    for item in in_window_events:
        ev_epoch = item["epoch"]
        px_info = _extract_event_price_and_spread(
            item["raw"], side=side, default_spread_bps=spread_bps, slippage_bps=slippage_bps
        )
        if side == "BUY":
            favorable_excursion = max(0.0, px_info["high"] - entry_price)
            adverse_excursion = max(0.0, entry_price - px_info["low"])
        else:
            favorable_excursion = max(0.0, entry_price - px_info["low"])
            adverse_excursion = max(0.0, px_info["high"] - entry_price)

        fav_r = favorable_excursion / risk_per_share
        adv_r = adverse_excursion / risk_per_share
        if fav_r > full_trade_mfe_r:
            full_trade_mfe_r = fav_r
        if adv_r > full_trade_mae_r:
            full_trade_mae_r = adv_r

        if ev_epoch <= checkpoint_epoch:
            if fav_r > mfe_until_checkpoint_r:
                mfe_until_checkpoint_r = fav_r
            if adv_r > mae_until_checkpoint_r:
                mae_until_checkpoint_r = adv_r
            checkpoint_event = {
                "epoch": ev_epoch,
                "last": px_info["last"],
                "realistic_exit_px": px_info["realistic_exit_px"],
            }
        elif checkpoint_event is None:
            # First observation at or after checkpoint
            checkpoint_event = {
                "epoch": ev_epoch,
                "last": px_info["last"],
                "realistic_exit_px": px_info["realistic_exit_px"],
            }

    trade_held_past_checkpoint = exit_epoch > checkpoint_epoch and checkpoint_event is not None

    # Candidate 1: EARLY_TIME_STOP_10M_025R (triggers if MFE in first 10m < +0.25R)
    early_025_triggered = False
    early_025_exit_px = exit_price
    early_025_pnl = baseline_pnl
    if trade_held_past_checkpoint and mfe_until_checkpoint_r < float(min_mfe_r):
        early_025_triggered = True
        early_025_exit_px = float(checkpoint_event["realistic_exit_px"])
        early_025_pnl = (
            (early_025_exit_px - entry_price) * qty
            if side == "BUY"
            else (entry_price - early_025_exit_px) * qty
        )
    early_025_r = early_025_pnl / (risk_per_share * qty)

    # Candidate 2: STALLED_FOLLOW_THROUGH_10M (triggers if MFE in first 10m < +0.50R AND current excursion at 10m < +0.10R)
    stalled_triggered = False
    stalled_exit_px = exit_price
    stalled_pnl = baseline_pnl
    checkpoint_current_r = baseline_r
    if trade_held_past_checkpoint and checkpoint_event is not None:
        chk_last = float(checkpoint_event["last"])
        chk_signed = (chk_last - entry_price) if side == "BUY" else (entry_price - chk_last)
        checkpoint_current_r = chk_signed / risk_per_share
        if mfe_until_checkpoint_r < float(stalled_mfe_cap_r) and checkpoint_current_r < float(stalled_current_r):
            stalled_triggered = True
            stalled_exit_px = float(checkpoint_event["realistic_exit_px"])
            stalled_pnl = (
                (stalled_exit_px - entry_price) * qty
                if side == "BUY"
                else (entry_price - stalled_exit_px) * qty
            )
    stalled_r = stalled_pnl / (risk_per_share * qty)

    return {
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "entry_price": entry_price,
        "stop_price": stop_price,
        "risk_per_share": round(risk_per_share, 6),
        "mfe_10m_r": round(mfe_until_checkpoint_r, 4),
        "mae_10m_r": round(mae_until_checkpoint_r, 4),
        "checkpoint_current_r": round(checkpoint_current_r, 4),
        "full_trade_mfe_r": round(full_trade_mfe_r, 4),
        "full_trade_mae_r": round(full_trade_mae_r, 4),
        "BASELINE_EXIT": {
            "triggered_early": False,
            "exit_price": round(exit_price, 4),
            "realized_pnl": round(baseline_pnl, 2),
            "realized_r": round(baseline_r, 4),
            "exit_reason": str(trade.get("exit_reason") or "BASELINE"),
        },
        "EARLY_TIME_STOP_10M_025R": {
            "triggered_early": early_025_triggered,
            "exit_price": round(early_025_exit_px, 4),
            "realized_pnl": round(early_025_pnl, 2),
            "realized_r": round(early_025_r, 4),
            "pnl_delta_vs_baseline": round(early_025_pnl - baseline_pnl, 2),
        },
        "STALLED_FOLLOW_THROUGH_10M": {
            "triggered_early": stalled_triggered,
            "exit_price": round(stalled_exit_px, 4),
            "realized_pnl": round(stalled_pnl, 2),
            "realized_r": round(stalled_r, 4),
            "pnl_delta_vs_baseline": round(stalled_pnl - baseline_pnl, 2),
        },
    }


def _summarize_rule_results(rule_outcomes: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rule_outcomes)
    if n == 0:
        return {
            "trade_count": 0,
            "early_exit_triggers": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "realized_pnl": 0.0,
            "profit_factor": 0.0,
            "net_expectancy_dollars": 0.0,
            "net_expectancy_r": 0.0,
        }
    pnls = [float(o["realized_pnl"]) for o in rule_outcomes]
    rs = [float(o["realized_r"]) for o in rule_outcomes]
    triggers = sum(1 for o in rule_outcomes if o.get("triggered_early"))
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    pf = round(gross_profit / gross_loss, 4) if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)
    total_pnl = sum(pnls)
    return {
        "trade_count": n,
        "early_exit_triggers": triggers,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round((len(wins) / n) * 100.0, 2),
        "realized_pnl": round(total_pnl, 2),
        "profit_factor": pf,
        "net_expectancy_dollars": round(total_pnl / n, 4),
        "net_expectancy_r": round(sum(rs) / n, 4),
    }


def evaluate_cohort_exit_replay(
    trades_with_ticks: Iterable[Dict[str, Any]],
    *,
    min_sample_for_activation: int = 30,
    **replay_kwargs: Any,
) -> Dict[str, Any]:
    """
    Evaluate a cohort of `{ "trade": {...}, "ticks": [...] }` items across
    `BASELINE_EXIT`, `EARLY_TIME_STOP_10M_025R`, and `STALLED_FOLLOW_THROUGH_10M`.

    Enforces the governance rule that `recommend_live_activation` is False unless
    the sample size is at least `min_sample_for_activation` AND a candidate rule
    achieves positive net expectancy and outperforms baseline on both net expectancy
    and profit factor.
    """
    per_trade_results: List[Dict[str, Any]] = []
    for item in trades_with_ticks:
        trade = item["trade"]
        ticks = item.get("ticks") or item.get("bars") or []
        res = replay_trade_exit_comparison(trade, ticks, **replay_kwargs)
        per_trade_results.append(res)

    baseline_summary = _summarize_rule_results([r["BASELINE_EXIT"] for r in per_trade_results])
    early_025_summary = _summarize_rule_results([r["EARLY_TIME_STOP_10M_025R"] for r in per_trade_results])
    stalled_summary = _summarize_rule_results([r["STALLED_FOLLOW_THROUGH_10M"] for r in per_trade_results])

    sample_n = len(per_trade_results)
    recommend_live_activation = False
    recommended_rule = "BASELINE_EXIT"
    if sample_n >= min_sample_for_activation:
        best_rule = "BASELINE_EXIT"
        best_exp = baseline_summary["net_expectancy_dollars"]
        best_pf = baseline_summary["profit_factor"]
        for cand_name, cand_sum in (
            ("EARLY_TIME_STOP_10M_025R", early_025_summary),
            ("STALLED_FOLLOW_THROUGH_10M", stalled_summary),
        ):
            if (
                cand_sum["net_expectancy_dollars"] > best_exp
                and cand_sum["net_expectancy_dollars"] > 0.0
                and cand_sum["profit_factor"] >= max(1.25, best_pf)
            ):
                best_rule = cand_name
                best_exp = cand_sum["net_expectancy_dollars"]
                best_pf = cand_sum["profit_factor"]
        if best_rule != "BASELINE_EXIT":
            recommend_live_activation = True
            recommended_rule = best_rule

    return {
        "sample_size": sample_n,
        "min_sample_for_activation": min_sample_for_activation,
        "recommend_live_activation": recommend_live_activation,
        "recommended_rule": recommended_rule,
        "summaries": {
            "BASELINE_EXIT": baseline_summary,
            "EARLY_TIME_STOP_10M_025R": early_025_summary,
            "STALLED_FOLLOW_THROUGH_10M": stalled_summary,
        },
        "trades": per_trade_results,
    }
