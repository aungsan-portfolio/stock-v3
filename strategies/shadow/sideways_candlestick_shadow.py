"""
strategies/shadow/sideways_candlestick_shadow.py — Isolated Paper-Only Shadow Comparison
for SIDEWAYS Market Texture CANDLESTICK Candidates (P1).

Preserves BASELINE behavior (zero live/paper orders placed for CANDLESTICK in SIDEWAYS),
while evaluating in shadow:
1. Full downstream safety-gate decisions (global enablement, cutoff time, lunch chop,
   active/pending symbol conflict, cooldown, RSI filter, executable geometry,
   confidence floor, correlation, SPY/SOXX guard, quote spread/chase guard, sizing).
2. Conditional High-Quality (HQ) admission criteria (confidence >= 0.65, R:R >= 1.80,
   volume confirmation >= 1.2x).
3. Forward bar-by-bar net outcome simulation with realistic execution costs
   (half-spread + entry/exit slippage + regulatory fees) and strict anti-lookahead.
"""
from __future__ import annotations

import json
import logging
import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import config
from strategies.paper_experiment import assert_paper_only_experiment_allowed

logger = logging.getLogger(__name__)


@dataclass
class SidewaysCandlestickShadowRecord:
    candidate_id: str
    cycle_id: str
    symbol: str
    side: str
    strategy: str
    pattern: str
    market_texture: str
    regime_mode: str
    bar_timestamp: str
    evaluated_at_utc: str
    entry_price: float
    stop_price: float
    target_price: float
    reward_risk: float
    raw_confidence: float
    final_confidence: float
    volume_ratio: float
    rsi: Optional[float]
    is_high_quality_conditional: bool
    conditional_hq_reasons: List[str] = field(default_factory=list)
    downstream_gates: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    all_downstream_gates_passed: bool = False
    first_blocking_downstream_gate: Optional[str] = None
    simulated_shares: int = 0
    risk_per_share: float = 0.0
    spread_bps: float = 2.0
    slippage_bps_round_trip: float = 10.0
    fee_bps_round_trip: float = 0.5
    total_cost_bps: float = 12.5
    total_cost_dollars: float = 0.0
    cost_r_drag: float = 0.0
    resolution_status: str = "OPEN"
    bars_elapsed: int = 0
    mfe_r: float = 0.0
    mae_r: float = 0.0
    gross_r: float = 0.0
    net_r: float = 0.0
    gross_pnl_dollars: float = 0.0
    net_pnl_dollars: float = 0.0
    exit_price: Optional[float] = None
    exit_timestamp: Optional[str] = None


class SidewaysCandlestickShadowRunner:
    """Isolated paper-only shadow evaluator for SIDEWAYS CANDLESTICK setups."""

    def __init__(self, log_path: Optional[Path] = None):
        self._log_path_override = log_path
        self._open_records: Dict[str, SidewaysCandlestickShadowRecord] = {}
        self._completed_records: List[SidewaysCandlestickShadowRecord] = []
        self._all_evaluated: List[SidewaysCandlestickShadowRecord] = []
        self._cycle_counts: Dict[str, int] = {
            "evaluated": 0,
            "downstream_passed": 0,
            "hq_conditional_passed": 0,
        }

    @property
    def log_path(self) -> Path:
        if self._log_path_override is not None:
            return Path(self._log_path_override)
        base = Path(getattr(config, "SHADOW_BASE_DIR", Path(config.DATA_DIR) / "shadow"))
        return base / "sideways_candlestick_shadow.jsonl"

    def is_enabled(self, bridge: Any = None) -> bool:
        if not bool(getattr(config, "SIDEWAYS_CANDLESTICK_SHADOW_ENABLED", True)):
            return False
        try:
            b_url = getattr(bridge, "base_url", None) if bridge is not None else None
            b_acct = getattr(bridge, "account_id", None) if bridge is not None else None
            assert_paper_only_experiment_allowed(
                "SIDEWAYS_CANDLESTICK_SHADOW",
                base_url=b_url,
                account_id=b_acct,
                bridge=bridge,
            )
            return True
        except Exception as exc:
            logger.warning("[SIDEWAYS CANDLESTICK SHADOW] Blocked by paper-only safety guard: %s", exc)
            return False

    def evaluate_rejected_candidate(
        self,
        signal: Any,
        *,
        market_texture: str,
        regime_res: Any = None,
        bridge: Any = None,
        cached_open_positions: Optional[List[Any]] = None,
        open_orders: Optional[List[Any]] = None,
        cycle_id: str = "",
    ) -> Optional[SidewaysCandlestickShadowRecord]:
        """
        Evaluate a SIDEWAYS-rejected CANDLESTICK signal through all downstream safety gates
        and conditional HQ criteria without submitting any broker orders.
        """
        if not self.is_enabled(bridge=bridge):
            return None

        strat_name = getattr(getattr(signal, "strategy", None), "value", str(getattr(signal, "strategy", "")))
        if "CANDLESTICK" not in str(strat_name).upper():
            return None
        if str(market_texture).upper().strip() != "SIDEWAYS":
            return None

        sym = str(getattr(signal, "symbol", "")).upper().strip()
        side = "BUY" if str(getattr(signal, "side", "BUY")).upper().strip() in ("BUY", "LONG") else "SELL"
        entry_px = float(getattr(signal, "entry_price", 0.0) or 0.0)
        stop_px = float(getattr(signal, "stop_price", 0.0) or 0.0)
        target_px = float(getattr(signal, "target_price", 0.0) or 0.0)
        raw_rr = getattr(signal, "reward_risk_ratio", getattr(signal, "reward_risk", None))
        if raw_rr is None and abs(entry_px - stop_px) > 1e-6:
            raw_rr = abs(target_px - entry_px) / abs(entry_px - stop_px)
        rr = float(raw_rr or 0.0)
        final_conf = float(getattr(signal, "confidence", 0.0) or 0.0)
        meta = dict(getattr(signal, "metadata", {}) or {})
        raw_conf = float(meta.get("raw_confidence", final_conf) or final_conf)
        vol_ratio = float(meta.get("volume_ratio", 1.0) or 1.0)
        rsi_val = meta.get("rsi")
        rsi_float = float(rsi_val) if rsi_val is not None and math.isfinite(float(rsi_val)) else None
        pattern = str(meta.get("pattern", getattr(signal, "reason", "CANDLESTICK")))
        bar_ts = str(getattr(signal, "bar_timestamp", "") or "")
        regime_mode = str(getattr(regime_res, "mode", "RISK_ON") if regime_res is not None else "RISK_ON")

        # Evaluate full downstream safety gates (matching orchestrator stages)
        gates: Dict[str, Dict[str, Any]] = {}

        # 1. Global strategy enablement
        strat_enabled = bool(getattr(config, "STRATEGY_CANDLESTICK_ENABLED", True))
        gates["global_strategy_enabled"] = {
            "passed": strat_enabled,
            "reason": "OK" if strat_enabled else "STRATEGY_DISABLED_IN_CONFIG",
        }

        # 2. Entry cutoff time
        past_cutoff = False
        try:
            from strategies.orchestrator import is_past_strategy_cutoff
            past_cutoff = bool(is_past_strategy_cutoff(signal.strategy))
        except Exception:
            past_cutoff = False
        gates["entry_cutoff_time"] = {
            "passed": not past_cutoff,
            "reason": "OK" if not past_cutoff else "PAST_STRATEGY_ENTRY_CUTOFF",
        }

        # 3. Midday lunch chop filter (11:30 - 14:00 ET, score >= 60)
        lunch_ok = True
        lunch_reason = "OK"
        try:
            from strategies.session import is_lunch_chop_window
            if getattr(config, "LUNCH_CHOP_FILTER_ENABLED", True) and is_lunch_chop_window():
                opp_score = final_conf * 100.0
                min_lunch = float(getattr(config, "BASELINE_LUNCH_OPPORTUNITY_SCORE_MIN", 60.0))
                if opp_score < min_lunch:
                    lunch_ok = False
                    lunch_reason = f"LUNCH_CHOP_SCORE_BELOW_{min_lunch:.0f} ({opp_score:.1f})"
        except Exception:
            pass
        gates["lunch_chop_filter"] = {"passed": lunch_ok, "reason": lunch_reason}

        # 4. Active position or pending order conflict
        active_syms = set()
        pending_syms = set()
        for p in (cached_open_positions or []):
            qty = getattr(p, "position", getattr(p, "qty", 0.0)) or 0.0
            if float(qty) != 0.0:
                psym = getattr(p, "symbol", None) or getattr(getattr(p, "contract", None), "symbol", None)
                if psym:
                    active_syms.add(str(psym).upper().strip())
        for o in (open_orders or []):
            osym = getattr(o, "symbol", None) or getattr(getattr(o, "contract", None), "symbol", None)
            if osym:
                pending_syms.add(str(osym).upper().strip())
        no_conflict = (sym not in active_syms) and (sym not in pending_syms)
        gates["active_or_pending_symbol"] = {
            "passed": no_conflict,
            "reason": "OK" if no_conflict else ("ACTIVE_POSITION" if sym in active_syms else "PENDING_ORDER"),
        }

        # 5. Re-entry cooldown
        in_cooldown = False
        cd_reason = "OK"
        try:
            from strategies.orchestrator import is_in_cooldown
            in_cooldown, cd_msg = is_in_cooldown(sym)
            if in_cooldown:
                cd_reason = cd_msg or "SYMBOL_IN_REENTRY_COOLDOWN"
        except Exception:
            pass
        gates["reentry_cooldown"] = {"passed": not in_cooldown, "reason": cd_reason}

        # 6. RSI overbought filter (for BUY entries)
        max_rsi = float(getattr(config, "RSI_MAX_BUY_ENTRY", 75.0))
        rsi_ok = True
        if side == "BUY" and rsi_float is not None and rsi_float > max_rsi:
            rsi_ok = False
        gates["rsi_overbought_filter"] = {
            "passed": rsi_ok,
            "reason": "OK" if rsi_ok else f"RSI_{rsi_float:.1f}_ABOVE_{max_rsi:.1f}",
        }

        # 7. Executable geometry & R:R floor
        min_rr_floor = float(getattr(config, "DAYTRADE_MIN_RR", getattr(config, "MIN_RR_RATIO", 1.50)))
        if side == "BUY":
            geom_ok = (entry_px > stop_px > 0.0) and (target_px > entry_px) and (rr >= min_rr_floor - 1e-6)
            risk_per_share = max(0.0, entry_px - stop_px)
        else:
            geom_ok = (stop_px > entry_px > 0.0) and (0.0 < target_px < entry_px) and (rr >= min_rr_floor - 1e-6)
            risk_per_share = max(0.0, stop_px - entry_px)
        gates["executable_geometry"] = {
            "passed": geom_ok and risk_per_share >= 0.01,
            "reason": "OK" if (geom_ok and risk_per_share >= 0.01) else f"INVALID_GEOMETRY_OR_RR ({rr:.2f})",
        }

        # 8. Confidence floor (including regime caution boost)
        base_conf_floor = float(getattr(config, "BASELINE_SIGNAL_CONFIDENCE_FLOOR", 0.60))
        caution_boost = float(getattr(regime_res, "confidence_boost", 0.0) or 0.0) if regime_res is not None else 0.0
        eff_conf_floor = base_conf_floor + caution_boost
        conf_ok = final_conf >= (eff_conf_floor - 1e-6)
        gates["confidence_floor"] = {
            "passed": conf_ok,
            "reason": "OK" if conf_ok else f"CONF_{final_conf:.3f}_BELOW_{eff_conf_floor:.3f}",
        }

        # 9. Portfolio correlation gate
        corr_ok = True
        corr_reason = "OK"
        try:
            from strategies.orchestrator import apply_portfolio_correlation
            corr_res = apply_portfolio_correlation([signal], cached_open_positions or [], bridge=bridge)
            if not corr_res:
                corr_ok = False
                corr_reason = "PORTFOLIO_CORRELATION_REJECT"
        except Exception:
            pass
        gates["portfolio_correlation"] = {"passed": corr_ok, "reason": corr_reason}

        # 10. SPY / SOXX directional macro guard
        macro_ok = True
        macro_reason = "OK"
        if regime_res is not None and side == "BUY" and not bool(getattr(regime_res, "allow_new_longs", True)):
            macro_ok = False
            macro_reason = "REGIME_BLOCKS_NEW_LONGS"
        gates["spy_soxx_directional_guard"] = {"passed": macro_ok, "reason": macro_reason}

        # 11. Quote spread & chase guard (plus realistic spread measurement)
        spread_bps = 2.0
        quote_ok = True
        quote_reason = "OK"
        if bridge is not None and hasattr(bridge, "get_quote"):
            try:
                q = bridge.get_quote(sym)
                bid = float(getattr(q, "bid", 0.0) if not isinstance(q, dict) else (q.get("bid") or 0.0))
                ask = float(getattr(q, "ask", 0.0) if not isinstance(q, dict) else (q.get("ask") or 0.0))
                if bid > 0 and ask >= bid:
                    mid = (bid + ask) / 2.0
                    spread_pct = ((ask - bid) / mid) * 100.0
                    spread_bps = spread_pct * 100.0
                    max_spread_pct = float(getattr(config, "MAX_ACCEPTABLE_SPREAD_PCT", 0.75))
                    if spread_pct > max_spread_pct:
                        quote_ok = False
                        quote_reason = f"SPREAD_{spread_pct:.2f}%_EXCEEDS_{max_spread_pct:.2f}%"
            except Exception:
                pass
        gates["quote_spread_and_chase_guard"] = {"passed": quote_ok, "reason": quote_reason}

        # 12. Position sizing
        max_risk_dollars = float(getattr(config, "MAX_RISK_PER_TRADE_DOLLARS", 50.0))
        pos_scale = float(getattr(regime_res, "position_scale", 1.0) or 1.0) if regime_res is not None else 1.0
        scaled_risk_dollars = max_risk_dollars * max(0.25, pos_scale)
        sim_shares = int(scaled_risk_dollars // risk_per_share) if risk_per_share >= 0.01 else 0
        max_pos_dollars = float(getattr(config, "MAX_POSITION_SIZE_DOLLARS", 15000.0))
        if entry_px > 0 and sim_shares * entry_px > max_pos_dollars:
            sim_shares = int(max_pos_dollars // entry_px)
        sizing_ok = sim_shares >= 1
        gates["position_sizing"] = {
            "passed": sizing_ok,
            "reason": f"OK (shares={sim_shares})" if sizing_ok else "ZERO_SHARES",
        }

        first_blocker = None
        for g_name, g_info in gates.items():
            if not g_info.get("passed", False):
                first_blocker = f"{g_name}:{g_info.get('reason')}"
                break
        all_passed = first_blocker is None

        # Conditional High-Quality (HQ) SIDEWAYS criteria
        hq_min_conf = float(getattr(config, "SIDEWAYS_CANDLESTICK_SHADOW_MIN_CONFIDENCE", 0.65))
        hq_min_rr = float(getattr(config, "SIDEWAYS_CANDLESTICK_SHADOW_MIN_RR", 1.80))
        hq_reasons: List[str] = []
        if final_conf < hq_min_conf:
            hq_reasons.append(f"conf={final_conf:.3f}<{hq_min_conf:.2f}")
        if rr < hq_min_rr:
            hq_reasons.append(f"rr={rr:.2f}<{hq_min_rr:.2f}")
        if vol_ratio < 1.20:
            hq_reasons.append(f"vol_ratio={vol_ratio:.2f}<1.20")
        if not gates["executable_geometry"]["passed"]:
            hq_reasons.append("invalid_geometry")
        is_hq = len(hq_reasons) == 0

        # Realistic execution cost model:
        # Spread half-cost on entry + exit (= 1x spread_bps round-trip) + slippage per side + regulatory fees
        slippage_per_side_bps = float(getattr(config, "SIDEWAYS_CANDLESTICK_SHADOW_SLIPPAGE_BPS", 5.0))
        slippage_rt_bps = 2.0 * slippage_per_side_bps
        fee_rt_bps = float(getattr(config, "SIDEWAYS_CANDLESTICK_SHADOW_FEE_BPS", 0.5))
        total_cost_bps = spread_bps + slippage_rt_bps + fee_rt_bps
        eff_shares = max(1, sim_shares)
        notional = eff_shares * entry_px
        total_cost_dollars = notional * (total_cost_bps / 10000.0)
        total_risk_dollars = eff_shares * risk_per_share if risk_per_share > 0 else max_risk_dollars
        cost_r_drag = (total_cost_dollars / total_risk_dollars) if total_risk_dollars > 0 else 0.05

        rec = SidewaysCandlestickShadowRecord(
            candidate_id=getattr(signal, "signal_id", "") or f"sw_cs_{sym}_{uuid.uuid4().hex[:8]}",
            cycle_id=cycle_id or f"cyc_{int(time.time())}",
            symbol=sym,
            side=side,
            strategy=str(strat_name),
            pattern=pattern,
            market_texture=str(market_texture),
            regime_mode=regime_mode,
            bar_timestamp=bar_ts,
            evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
            entry_price=round(entry_px, 4),
            stop_price=round(stop_px, 4),
            target_price=round(target_px, 4),
            reward_risk=round(rr, 4),
            raw_confidence=round(raw_conf, 4),
            final_confidence=round(final_conf, 4),
            volume_ratio=round(vol_ratio, 4),
            rsi=round(rsi_float, 2) if rsi_float is not None else None,
            is_high_quality_conditional=is_hq,
            conditional_hq_reasons=hq_reasons if hq_reasons else ["HQ_ELIGIBLE"],
            downstream_gates=gates,
            all_downstream_gates_passed=all_passed,
            first_blocking_downstream_gate=first_blocker,
            simulated_shares=eff_shares if all_passed else 0,
            risk_per_share=round(risk_per_share, 4),
            spread_bps=round(spread_bps, 2),
            slippage_bps_round_trip=round(slippage_rt_bps, 2),
            fee_bps_round_trip=round(fee_rt_bps, 2),
            total_cost_bps=round(total_cost_bps, 2),
            total_cost_dollars=round(total_cost_dollars, 4),
            cost_r_drag=round(cost_r_drag, 4),
        )

        self._all_evaluated.append(rec)
        self._cycle_counts["evaluated"] += 1
        if all_passed:
            self._cycle_counts["downstream_passed"] += 1
            self._open_records[f"{sym}:{rec.candidate_id}"] = rec
        else:
            rec.resolution_status = "BLOCKED_BY_DOWNSTREAM_GATE"
            self._completed_records.append(rec)
        if all_passed and is_hq:
            self._cycle_counts["hq_conditional_passed"] += 1

        self._persist_record(rec, event_type="CANDIDATE_EVALUATED")
        logger.info(
            "[SIDEWAYS CANDLESTICK SHADOW] %s (%s) conf=%.2f rr=%.2f downstream_pass=%s "
            "hq_conditional=%s blocker=%s cost_drag=%.3fR ($%.2f)",
            sym,
            pattern,
            final_conf,
            rr,
            all_passed,
            is_hq,
            first_blocker or "NONE",
            cost_r_drag,
            total_cost_dollars,
        )
        return rec

    def update_with_bars(self, symbol: str, df: pd.DataFrame, max_hold_bars: int = 5) -> List[SidewaysCandlestickShadowRecord]:
        """
        Advance any open shadow setups for `symbol` using strictly subsequent completed bars
        (`bar_ts > entry_bar_ts`). Zero look-ahead bias; conservative stop-first intrabar ordering.
        """
        if df is None or df.empty:
            return []
        sym = str(symbol).upper().strip()
        matching_keys = [k for k, r in self._open_records.items() if r.symbol == sym and r.resolution_status == "OPEN"]
        if not matching_keys:
            return []

        resolved: List[SidewaysCandlestickShadowRecord] = []
        for key in matching_keys:
            rec = self._open_records[key]
            updated = self.simulate_dataframe_forward(rec, df, max_hold_bars=max_hold_bars)
            if updated.resolution_status != "OPEN":
                self._open_records.pop(key, None)
                self._completed_records.append(updated)
                self._persist_record(updated, event_type="OUTCOME_RESOLVED")
                resolved.append(updated)
        return resolved

    def simulate_dataframe_forward(
        self,
        rec: SidewaysCandlestickShadowRecord,
        df: pd.DataFrame,
        max_hold_bars: int = 5,
    ) -> SidewaysCandlestickShadowRecord:
        """Simulate forward bar outcome strictly after `rec.bar_timestamp`."""
        if df is None or df.empty or rec.risk_per_share <= 0:
            return rec

        try:
            entry_ts = pd.Timestamp(rec.bar_timestamp) if rec.bar_timestamp else None
            if entry_ts is not None and entry_ts.tzinfo is None:
                entry_ts = entry_ts.tz_localize("UTC")
            elif entry_ts is not None:
                entry_ts = entry_ts.tz_convert("UTC")
        except Exception:
            entry_ts = None

        bars_checked = 0
        mfe_r = rec.mfe_r
        mae_r = rec.mae_r
        shares = max(1, rec.simulated_shares or 1)
        risk_dollars = shares * rec.risk_per_share

        for idx_ts, row in df.iterrows():
            try:
                bar_ts = pd.Timestamp(idx_ts)
                if bar_ts.tzinfo is None:
                    bar_ts = bar_ts.tz_localize("UTC")
                else:
                    bar_ts = bar_ts.tz_convert("UTC")
                if entry_ts is not None and bar_ts <= entry_ts:
                    continue
            except Exception:
                continue

            bars_checked += 1
            high_px = float(row.get("high", row.get("close", rec.entry_price)))
            low_px = float(row.get("low", row.get("close", rec.entry_price)))
            close_px = float(row.get("close", rec.entry_price))

            if rec.side == "BUY":
                bar_mfe_r = (high_px - rec.entry_price) / rec.risk_per_share
                bar_mae_r = (rec.entry_price - low_px) / rec.risk_per_share
                mfe_r = max(mfe_r, bar_mfe_r)
                mae_r = max(mae_r, bar_mae_r)
                # Conservative intrabar rule: check stop before target if both touched in same candle
                if low_px <= rec.stop_price:
                    rec.resolution_status = "STOP_HIT"
                    rec.exit_price = round(rec.stop_price, 4)
                    rec.gross_r = -1.0
                elif high_px >= rec.target_price:
                    rec.resolution_status = "TARGET_HIT"
                    rec.exit_price = round(rec.target_price, 4)
                    rec.gross_r = round((rec.target_price - rec.entry_price) / rec.risk_per_share, 4)
                elif bars_checked >= max_hold_bars:
                    rec.resolution_status = "TIME_EXIT"
                    rec.exit_price = round(close_px, 4)
                    rec.gross_r = round((close_px - rec.entry_price) / rec.risk_per_share, 4)
            else:
                bar_mfe_r = (rec.entry_price - low_px) / rec.risk_per_share
                bar_mae_r = (high_px - rec.entry_price) / rec.risk_per_share
                mfe_r = max(mfe_r, bar_mfe_r)
                mae_r = max(mae_r, bar_mae_r)
                if high_px >= rec.stop_price:
                    rec.resolution_status = "STOP_HIT"
                    rec.exit_price = round(rec.stop_price, 4)
                    rec.gross_r = -1.0
                elif low_px <= rec.target_price:
                    rec.resolution_status = "TARGET_HIT"
                    rec.exit_price = round(rec.target_price, 4)
                    rec.gross_r = round((rec.entry_price - rec.target_price) / rec.risk_per_share, 4)
                elif bars_checked >= max_hold_bars:
                    rec.resolution_status = "TIME_EXIT"
                    rec.exit_price = round(close_px, 4)
                    rec.gross_r = round((rec.entry_price - close_px) / rec.risk_per_share, 4)

            rec.bars_elapsed = bars_checked
            rec.mfe_r = round(mfe_r, 4)
            rec.mae_r = round(mae_r, 4)

            if rec.resolution_status != "OPEN":
                rec.exit_timestamp = bar_ts.isoformat()
                rec.net_r = round(rec.gross_r - rec.cost_r_drag, 4)
                rec.gross_pnl_dollars = round(rec.gross_r * risk_dollars, 2)
                rec.net_pnl_dollars = round(rec.gross_pnl_dollars - rec.total_cost_dollars, 2)
                break

        return rec

    def compare_cohorts(self) -> Dict[str, Any]:
        """
        Compare BASELINE (0 admitted) vs UNFILTERED_SIDEWAYS_SHADOW vs CONDITIONAL_HQ_SIDEWAYS_SHADOW
        across resolved shadow trades.
        """
        resolved_trades = [
            r for r in self._completed_records
            if r.all_downstream_gates_passed and r.resolution_status in ("TARGET_HIT", "STOP_HIT", "TIME_EXIT", "EOD_FLAT")
        ]
        hq_trades = [r for r in resolved_trades if r.is_high_quality_conditional]

        def _summarize(cohort: List[SidewaysCandlestickShadowRecord]) -> Dict[str, Any]:
            n = len(cohort)
            if n == 0:
                return {
                    "count": 0,
                    "win_rate_pct": 0.0,
                    "profit_factor": 0.0,
                    "avg_gross_r": 0.0,
                    "avg_cost_r_drag": 0.0,
                    "net_expectancy_r": 0.0,
                    "total_net_pnl_dollars": 0.0,
                    "improves_over_baseline": False,
                }
            wins = [r for r in cohort if r.net_r > 0]
            losses = [r for r in cohort if r.net_r <= 0]
            gross_profit = sum(r.net_pnl_dollars for r in wins if r.net_pnl_dollars > 0)
            gross_loss = abs(sum(r.net_pnl_dollars for r in losses if r.net_pnl_dollars < 0))
            pf = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
            avg_gross_r = sum(r.gross_r for r in cohort) / n
            avg_cost_r = sum(r.cost_r_drag for r in cohort) / n
            net_exp_r = sum(r.net_r for r in cohort) / n
            total_net_pnl = sum(r.net_pnl_dollars for r in cohort)
            return {
                "count": n,
                "win_rate_pct": round((len(wins) / n) * 100.0, 2),
                "profit_factor": pf,
                "avg_gross_r": round(avg_gross_r, 4),
                "avg_cost_r_drag": round(avg_cost_r, 4),
                "net_expectancy_r": round(net_exp_r, 4),
                "total_net_pnl_dollars": round(total_net_pnl, 2),
                "improves_over_baseline": bool(net_exp_r > 0.0 and pf >= 1.25),
            }

        return {
            "total_evaluated": len(self._all_evaluated),
            "downstream_gates_passed": sum(1 for r in self._all_evaluated if r.all_downstream_gates_passed),
            "hq_conditional_eligible": sum(
                1 for r in self._all_evaluated if r.all_downstream_gates_passed and r.is_high_quality_conditional
            ),
            "open_shadow_positions": len(self._open_records),
            "BASELINE": {
                "count": 0,
                "net_expectancy_r": 0.0,
                "total_net_pnl_dollars": 0.0,
                "policy": "REJECT_ALL_CANDLESTICK_IN_SIDEWAYS",
            },
            "UNFILTERED_SIDEWAYS_SHADOW": _summarize(resolved_trades),
            "CONDITIONAL_HQ_SIDEWAYS_SHADOW": _summarize(hq_trades),
        }

    def log_cycle_summary(self) -> None:
        if self._cycle_counts["evaluated"] == 0 and not self._open_records:
            return
        comp = self.compare_cohorts()
        hq = comp["CONDITIONAL_HQ_SIDEWAYS_SHADOW"]
        unfiltered = comp["UNFILTERED_SIDEWAYS_SHADOW"]
        logger.info(
            "[SIDEWAYS CANDLESTICK SHADOW SUMMARY] cycle_eval=%d downstream_pass=%d hq_pass=%d "
            "open=%d | UNFILTERED(n=%d, net_E[R]=%+.3fR, PF=%.2f) | HQ_CONDITIONAL(n=%d, net_E[R]=%+.3fR, PF=%.2f, improves=%s)",
            self._cycle_counts["evaluated"],
            self._cycle_counts["downstream_passed"],
            self._cycle_counts["hq_conditional_passed"],
            len(self._open_records),
            unfiltered["count"],
            unfiltered["net_expectancy_r"],
            unfiltered["profit_factor"],
            hq["count"],
            hq["net_expectancy_r"],
            hq["profit_factor"],
            hq["improves_over_baseline"],
        )
        self._cycle_counts = {"evaluated": 0, "downstream_passed": 0, "hq_conditional_passed": 0}

    def _persist_record(self, rec: SidewaysCandlestickShadowRecord, event_type: str) -> None:
        try:
            target = self.log_path
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = asdict(rec)
            payload["event_type"] = event_type
            with target.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, sort_keys=True) + "\n")
        except Exception as exc:
            logger.debug("[SIDEWAYS CANDLESTICK SHADOW] Failed to persist shadow record: %s", exc)


_SHADOW_RUNNER: Optional[SidewaysCandlestickShadowRunner] = None


def get_sideways_candlestick_shadow_runner() -> SidewaysCandlestickShadowRunner:
    global _SHADOW_RUNNER
    if _SHADOW_RUNNER is None:
        _SHADOW_RUNNER = SidewaysCandlestickShadowRunner()
    return _SHADOW_RUNNER
