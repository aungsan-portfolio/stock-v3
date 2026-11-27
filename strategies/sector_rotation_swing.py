"""
strategies/sector_rotation_swing.py — Feature-Flagged Sector-Balanced Rotation & Quota
for the Swing Engine (PA3R71I7JFDZ).

Purpose
-------
When AI / Semiconductor stocks sell off (SOXX weak relative to SPY) while the broad market is
NOT in systemic panic (VIX < SWING_ROTATION_MAX_VIX, default 28.0, and regime != DATA_INVALID),
automatically keep strong Non-Chip Rotation sectors eligible for Swing BUY signals:
  * Healthcare (XLV, LLY, UNH, ABBV)
  * Retail / Consumer Staples (WMT, COST)
  * AI Power & Grid / Industrials (XLU, CEG, VST, ETN)
  * Financials (XLF, JPM, BAC, V)
  * Energy (XLE, XOM, CVX)
  * Broad Value (IWM, SPY, VTI)

Safety Invariants (Fail-Closed)
-------------------------------
1. Guarded by config flags (`ENABLE_SWING_SECTOR_ROTATION`, `SWING_SECTOR_ROTATION_REGIME_EXEMPT`).
2. NEVER bypasses `model_metrics.evaluate_gate()` — every Swing symbol MUST pass its honest
   out-of-sample RF/LSTM performance & freshness gate.
3. NEVER exempts Tech/Chip symbols (`NVDA`, `AMD`, `AVGO`, `AAPL`, `MSFT`, `QQQ`, `META`,
   `GOOGL`, `AMZN`, `TSLA`, `NFLX`) during chip selloffs or restricted macro regimes.
4. Fails CLOSED on `DATA_INVALID`, missing/non-finite VIX, VIX >= SWING_ROTATION_MAX_VIX (28.0),
   or systemic crash (`TRENDING_BEAR` with SPY < SMA50 and VIX >= 25).
5. Never alters or suppresses `SELL` exit signals — protective exits remain authoritative.
6. Enforces per-sector BUY signal quota (`SWING_MAX_BUY_SIGNALS_PER_SECTOR`, default 2) so
   Tech/Chips cannot crowd out non-chip sectors in the Swing execution queue.
7. Strictly isolated to Swing — zero Daytrade account interference (Option A).
"""
from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import config

logger = logging.getLogger(__name__)

SWING_TECH_CHIP_SYMBOLS = frozenset({
    "NVDA", "AMD", "AVGO", "MU", "SMCI", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "NFLX", "QQQ", "PLTR",
})

SWING_NON_CHIP_SECTOR_MAP: Dict[str, str] = {
    # Healthcare
    "XLV": "HEALTHCARE", "LLY": "HEALTHCARE", "UNH": "HEALTHCARE", "ABBV": "HEALTHCARE",
    # Retail / Consumer Staples
    "WMT": "RETAIL", "COST": "RETAIL",
    # AI Power & Grid / Industrials
    "XLU": "POWER_GRID", "CEG": "POWER_GRID", "VST": "POWER_GRID", "ETN": "POWER_GRID", "GE": "POWER_GRID",
    # Financials
    "XLF": "FINANCIALS", "JPM": "FINANCIALS", "BAC": "FINANCIALS", "V": "FINANCIALS",
    # Energy
    "XLE": "ENERGY", "XOM": "ENERGY", "CVX": "ENERGY",
    # Broad Value
    "IWM": "VALUE_INDEX", "SPY": "VALUE_INDEX", "VTI": "VALUE_INDEX",
}

SECTOR_TO_BENCHMARK_ETF: Dict[str, str] = {
    "HEALTHCARE": "XLV",
    "RETAIL": "XLP",
    "POWER_GRID": "XLU",
    "FINANCIALS": "XLF",
    "ENERGY": "XLE",
    "VALUE_INDEX": "SPY",
}

DEFAULT_SWING_ADDITIONS: Tuple[str, ...] = (
    "CEG", "VST", "ETN", "XLU", "XLF", "XLE", "IWM", "WMT", "LLY",
)


def is_enabled() -> bool:
    return bool(getattr(config, "ENABLE_SWING_SECTOR_ROTATION", False))


def get_swing_sector(symbol: str) -> str:
    sym = str(symbol or "").upper().strip()
    if sym in SWING_TECH_CHIP_SYMBOLS:
        return "TECH_CHIP"
    if sym in SWING_NON_CHIP_SECTOR_MAP:
        return SWING_NON_CHIP_SECTOR_MAP[sym]
    cfg_map = getattr(config, "SECTOR_MAPPINGS", None)
    if isinstance(cfg_map, dict) and sym in cfg_map:
        entry = cfg_map[sym]
        raw = str(entry.get("sector") if isinstance(entry, dict) else entry).upper().strip()
        if "TECH" in raw or "COMMUNICATION" in raw or "DISCRETIONARY" in raw:
            return "TECH_CHIP"
        if "HEALTH" in raw:
            return "HEALTHCARE"
        if "STAPLE" in raw or "RETAIL" in raw:
            return "RETAIL"
        if "UTIL" in raw or "INDUSTR" in raw:
            return "POWER_GRID"
        if "FINANC" in raw:
            return "FINANCIALS"
        if "ENERG" in raw:
            return "ENERGY"
        return raw
    return "OTHER"


def is_swing_non_chip_symbol(symbol: str) -> bool:
    sym = str(symbol or "").upper().strip()
    if not sym or sym in SWING_TECH_CHIP_SYMBOLS:
        return False
    non_tradable = {str(s).upper().strip() for s in getattr(config, "NON_TRADABLE_BENCHMARKS", ())}
    if sym in non_tradable:
        return False
    return get_swing_sector(sym) in SECTOR_TO_BENCHMARK_ETF


def get_effective_swing_watchlist(base_watchlist: Sequence[str]) -> List[str]:
    """Return base watchlist unchanged when flag OFF; merge non-chip rotation tickers when ON."""
    out: List[str] = []
    seen = set()
    for s in base_watchlist or ():
        u = str(s).upper().strip()
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    if not is_enabled():
        return out
    additions = getattr(config, "SWING_ROTATION_ADDITIONS", DEFAULT_SWING_ADDITIONS)
    for s in additions or ():
        u = str(s).upper().strip()
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _telemetry_map(sector_telemetry: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(sector_telemetry, dict):
        for k, v in sector_telemetry.items():
            out[str(k).upper().strip()] = v
    elif isinstance(sector_telemetry, (list, tuple)):
        for item in sector_telemetry:
            sym = getattr(item, "symbol", None) or (item.get("symbol") if isinstance(item, dict) else None)
            if sym:
                out[str(sym).upper().strip()] = item
    return out


def _tget(obj: Any, attr: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(attr)
    return getattr(obj, attr, None)


def evaluate_swing_chip_rotation(
    macro_info: Optional[Dict[str, Any]],
    sector_telemetry: Any = None,
) -> Tuple[bool, str]:
    """
    Detect whether Swing is in a Chip-Selloff / Sector Rotation environment where defensive
    non-chip sectors may stay eligible despite Tech/Chip volatility.
    Strictly fails closed on DATA_INVALID, systemic crash (VIX >= max_vix), or missing SOXX weakness.
    """
    if not is_enabled() or not bool(getattr(config, "SWING_SECTOR_ROTATION_REGIME_EXEMPT", False)):
        return False, "feature_disabled"
    if not isinstance(macro_info, dict):
        return False, "no_macro_info"

    regime = str(macro_info.get("regime") or "DATA_INVALID").upper()
    if regime == "DATA_INVALID":
        return False, "data_invalid_fail_closed"

    vix = macro_info.get("vix")
    try:
        vix_f = float(vix)
    except (TypeError, ValueError):
        return False, "vix_unavailable_fail_closed"
    if not math.isfinite(vix_f) or vix_f <= 0:
        return False, "vix_non_finite_fail_closed"

    max_vix = float(getattr(config, "SWING_ROTATION_MAX_VIX", 28.0))
    if vix_f >= max_vix:
        return False, f"systemic_vix_panic (VIX={vix_f:.1f} >= {max_vix:.1f})"

    # Do not override sustained TRENDING_BEAR panic (SPY < SMA50 & slope < 0 & VIX >= bear_vix_thr)
    bear_vix_thr = float(getattr(config, "SWING_CRASH_VETO_BEAR_VIX_THRESHOLD", 25.0))
    if regime == "TRENDING_BEAR" and vix_f >= bear_vix_thr:
        return False, f"bear_crash_veto (regime={regime}, VIX={vix_f:.1f} >= {bear_vix_thr:.1f})"

    tmap = _telemetry_map(sector_telemetry)
    soxx = tmap.get("SOXX")
    if soxx is None or not _tget(soxx, "valid"):
        return False, "soxx_telemetry_unavailable"

    rs_5d = _tget(soxx, "rs_5d")
    ret_1d = _tget(soxx, "ret_1d_etf")
    rs_trigger = float(getattr(config, "SWING_ROTATION_SOXX_RS_TRIGGER", -0.01))

    soxx_weak = (
        (isinstance(rs_5d, (int, float)) and math.isfinite(rs_5d) and rs_5d <= rs_trigger)
        or (isinstance(ret_1d, (int, float)) and math.isfinite(ret_1d) and ret_1d <= -0.015)
    )
    if soxx_weak:
        rs_s = f"{rs_5d*100:+.2f}%" if isinstance(rs_5d, (int, float)) else "n/a"
        r1_s = f"{ret_1d*100:+.2f}%" if isinstance(ret_1d, (int, float)) else "n/a"
        return True, f"swing_chip_rotation (SOXX 5dRS={rs_s}, 1d={r1_s}, VIX={vix_f:.1f})"

    return False, "no_soxx_weakness"


def is_swing_rotation_exempt(
    symbol: str,
    df: Any,
    macro_info: Optional[Dict[str, Any]],
    sector_telemetry: Any = None,
) -> Tuple[bool, str]:
    """
    Returns (exempt, reason) for a Swing BUY signal when macro regime restricts broad entries
    (e.g., SIDEWAYS_HIGH_VOL / TRANSITIONING at VIX ~26 during a chip selloff).
    Requires:
      1) Chip rotation regime verified (`evaluate_swing_chip_rotation`).
      2) Symbol is a tradable non-chip sector leader.
      3) Positive confirmation: either symbol's sector benchmark ETF has 5d RS >= 0 vs SPY,
         OR symbol's latest Close is strictly above its 20-day SMA.
    """
    if not is_swing_non_chip_symbol(symbol):
        return False, "not_non_chip_symbol"

    rot_ok, rot_reason = evaluate_swing_chip_rotation(macro_info, sector_telemetry)
    if not rot_ok:
        return False, rot_reason

    sec = get_swing_sector(symbol)
    bm_etf = SECTOR_TO_BENCHMARK_ETF.get(sec)
    tmap = _telemetry_map(sector_telemetry)
    sec_telem = tmap.get(bm_etf) if bm_etf else None
    sec_rs_5d = _tget(sec_telem, "rs_5d") if (sec_telem and _tget(sec_telem, "valid")) else None

    if isinstance(sec_rs_5d, (int, float)) and math.isfinite(sec_rs_5d) and sec_rs_5d >= 0.0:
        return True, f"ROTATION_EXEMPT[{sec} {bm_etf} 5dRS={sec_rs_5d*100:+.2f}%, {rot_reason}]"

    # Secondary check: individual non-chip stock trading above its own 20-day SMA
    try:
        if df is not None and len(df) >= 20 and "Close" in df.columns:
            close = float(df["Close"].iloc[-1])
            sma20 = float(df["Close"].rolling(20).mean().iloc[-1])
            if math.isfinite(close) and math.isfinite(sma20) and close > sma20:
                return True, f"ROTATION_EXEMPT[{sec} Close>{sma20:.2f} SMA20, {rot_reason}]"
    except Exception:
        pass

    return False, "sector_and_symbol_not_showing_relative_strength"


def rank_and_balance_swing_signals(
    signals: Sequence[Any],
    chip_rotation_active: bool = False,
    max_buy_per_sector: Optional[int] = None,
) -> List[Any]:
    """
    Balance Swing BUY signals across sectors (`SWING_MAX_BUY_SIGNALS_PER_SECTOR`, default 2)
    and prioritize non-chip sectors ahead of Tech/Chips when chip rotation is active.
    Never modifies SELL or HOLD signals.
    """
    if not is_enabled() or not signals:
        return list(signals)

    cap = int(max_buy_per_sector if max_buy_per_sector is not None else getattr(config, "SWING_MAX_BUY_SIGNALS_PER_SECTOR", 2))
    if cap <= 0:
        return list(signals)

    def _sort_key(sig: Any):
        act = str(getattr(sig, "action", "HOLD")).upper()
        conf = float(getattr(sig, "confidence", 0.0) or 0.0)
        sym = str(getattr(sig, "symbol", "")).upper()
        if chip_rotation_active:
            rot_pri = 0 if (act == "BUY" and is_swing_non_chip_symbol(sym)) else 1
            return (rot_pri, -conf)
        return (0, -conf)

    ordered = sorted(signals, key=_sort_key)
    buy_counts: Dict[str, int] = {}
    out: List[Any] = []
    for sig in ordered:
        act = str(getattr(sig, "action", "HOLD")).upper()
        if act != "BUY":
            out.append(sig)
            continue
        sym = str(getattr(sig, "symbol", "")).upper()
        sec = get_swing_sector(sym)
        if chip_rotation_active and sec == "TECH_CHIP":
            # During active chip selloff rotation, suppress Tech/Chip BUYs to HOLD
            reason = f"{getattr(sig, 'reason', '')} → BLOCKED[CHIP_ROTATION_VETO]: Tech/Chip BUY suppressed during SOXX selloff → HOLD"
            try:
                sig = replace(sig, action="HOLD", gate_block_reason="CHIP_ROTATION_VETO", reason=reason)
            except Exception:
                setattr(sig, "action", "HOLD")
                setattr(sig, "gate_block_reason", "CHIP_ROTATION_VETO")
                setattr(sig, "reason", reason)
            out.append(sig)
            continue
        cnt = buy_counts.get(sec, 0)
        if cnt >= cap:
            reason = f"{getattr(sig, 'reason', '')} → BLOCKED[SWING_SECTOR_QUOTA]: {sec} BUY quota ({cnt}/{cap}) reached → HOLD"
            try:
                sig = replace(sig, action="HOLD", gate_block_reason=f"SECTOR_QUOTA[{sec}]", reason=reason)
            except Exception:
                setattr(sig, "action", "HOLD")
                setattr(sig, "gate_block_reason", f"SECTOR_QUOTA[{sec}]")
                setattr(sig, "reason", reason)
            out.append(sig)
            continue
        buy_counts[sec] = cnt + 1
        out.append(sig)

    return out


def is_bridge_swing_rotation_exempt(
    symbol: str,
    signal: Any,
    reg_decision: Any,
) -> Tuple[bool, str]:
    """
    Fail-closed execution-layer verification for AlpacaBridge Swing BUY regime checks.
    Honors a predictor-verified C16 ROTATION_EXEMPT signal ONLY when every hard invariant holds:
      1) C16 feature flags ENABLE_SWING_SECTOR_ROTATION and SWING_SECTOR_ROTATION_REGIME_EXEMPT are True.
      2) Symbol is a tradable non-chip sector leader (never Tech/Chips).
      3) Signal carries predictor's verified 'ROTATION_EXEMPT[' tag in signal.reason.
      4) Regime is NOT DATA_INVALID.
      5) VIX is finite, > 0, and strictly < SWING_ROTATION_MAX_VIX (default 28.0).
      6) If regime == TRENDING_BEAR, VIX is strictly < SWING_CRASH_VETO_BEAR_VIX_THRESHOLD (default 25.0).
    """
    if not is_enabled() or not bool(getattr(config, "SWING_SECTOR_ROTATION_REGIME_EXEMPT", False)):
        return False, "feature_disabled"
    if not is_swing_non_chip_symbol(symbol):
        return False, "not_non_chip_symbol"

    sig_reason = str(getattr(signal, "reason", "") or "")
    if "ROTATION_EXEMPT[" not in sig_reason:
        return False, "missing_predictor_rotation_tag"

    raw_reg = getattr(reg_decision, "regime", None)
    reg_name = str(getattr(raw_reg, "value", raw_reg) or "DATA_INVALID").upper()
    if reg_name == "DATA_INVALID":
        return False, "data_invalid_fail_closed"

    vix_raw = getattr(reg_decision, "vix", None)
    if vix_raw is None:
        vix_raw = getattr(signal, "vix", None)
    try:
        vix_f = float(vix_raw)
    except (TypeError, ValueError):
        return False, "vix_unavailable_fail_closed"
    if not math.isfinite(vix_f) or vix_f <= 0:
        return False, "vix_non_finite_fail_closed"

    max_vix = float(getattr(config, "SWING_ROTATION_MAX_VIX", 28.0))
    if vix_f >= max_vix:
        return False, f"systemic_vix_panic (VIX={vix_f:.2f} >= {max_vix:.1f})"

    bear_vix_thr = float(getattr(config, "SWING_CRASH_VETO_BEAR_VIX_THRESHOLD", 25.0))
    if reg_name == "TRENDING_BEAR" and vix_f >= bear_vix_thr:
        return False, f"bear_crash_veto (regime={reg_name}, VIX={vix_f:.2f} >= {bear_vix_thr:.1f})"

    sec = get_swing_sector(symbol)
    return True, f"C16_BRIDGE_ROTATION_EXEMPT[{sec}, regime={reg_name}, VIX={vix_f:.2f}]"
