"""
strategies/sector_rotation_daytrade.py — Feature-Flagged Sector-Balanced Scanner, Quota & Auto-Rotation
for the Daytrade Engine (PA3UODIC5JTA).

Purpose
-------
When AI / Semiconductor stocks sell off (e.g., SOXX <= -0.75% or QQQ <= -1.0%) while the broad
market is NOT in a systemic crash (SPY > -2.0%), money typically rotates into Healthcare, Retail,
Power/Grid, Financials, Energy, and Small-Cap Value (XLV, XLF, XLE, XLU, IWM, CEG, VST, ETN, WMT,
JPM, UNH, LLY, XOM, COST).

Safety Invariants (Fail-Closed)
-------------------------------
1. Guarded by config feature flags (`ENABLE_SECTOR_ROTATION_DAYTRADE`, `SECTOR_ROTATION_RISK_OFF_EXEMPT`).
2. NEVER exempts TECH_CHIP symbols during a chip selloff (Tech/Chip longs stay strictly blocked).
3. Fails CLOSED when benchmark data (SOXX/SPY) is missing, non-finite, or `DATA_DEGRADED`, or when
   SPY itself is in systemic crash territory (<= -2.0%).
4. Never overrides hard safety gates (daily loss breaker, halt_manager, event blackout, broker
   disconnect, unresolved position_unknown).
5. Enforces per-sector quotas in both the scanner (`SCAN_MAX_CANDIDATES_PER_SECTOR`) and open
   positions (`MAX_POSITIONS_PER_SECTOR`) so no single sector (including chips) can crowd out
   the rest of the watchlist.
6. Pure Daytrade module — strictly segregated from the Swing sub-account (Option A).
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import config

logger = logging.getLogger(__name__)

# Sector taxonomy for Daytrade watchlist + non-chip rotation universe
DAYTRADE_SECTOR_MAP: Dict[str, str] = {
    # Technology & Semiconductors / High-Beta Tech
    "NVDA": "TECH_CHIP", "AMD": "TECH_CHIP", "MU": "TECH_CHIP", "AVGO": "TECH_CHIP",
    "SMCI": "TECH_CHIP", "SMCX": "TECH_CHIP", "AAPL": "TECH_CHIP", "MSFT": "TECH_CHIP",
    "AMZN": "TECH_CHIP", "GOOGL": "TECH_CHIP", "META": "TECH_CHIP", "TSLA": "TECH_CHIP",
    "NFLX": "TECH_CHIP", "PLTR": "TECH_CHIP", "CRM": "TECH_CHIP", "ORCL": "TECH_CHIP",
    "UBER": "TECH_CHIP", "QQQ": "TECH_CHIP", "SOXX": "TECH_CHIP", "XLK": "TECH_CHIP",
    # Healthcare (Defensive + Rotation Leader)
    "XLV": "HEALTHCARE", "LLY": "HEALTHCARE", "UNH": "HEALTHCARE", "ABBV": "HEALTHCARE",
    "JNJ": "HEALTHCARE",
    # Retail & Consumer Staples
    "WMT": "RETAIL", "COST": "RETAIL", "HD": "RETAIL", "XLP": "RETAIL",
    "XRT": "RETAIL", "PG": "RETAIL",
    # AI Power, Grid & Industrials
    "XLU": "POWER_GRID", "CEG": "POWER_GRID", "VST": "POWER_GRID", "ETN": "POWER_GRID",
    "GE": "POWER_GRID", "NEE": "POWER_GRID",
    # Financials
    "XLF": "FINANCIALS", "JPM": "FINANCIALS", "BAC": "FINANCIALS", "GS": "FINANCIALS",
    "MS": "FINANCIALS", "V": "FINANCIALS",
    # Energy
    "XLE": "ENERGY", "XOM": "ENERGY", "CVX": "ENERGY",
    # Broad Value / Small-Cap Rotation
    "IWM": "VALUE_INDEX", "SPY": "VALUE_INDEX", "CAT": "VALUE_INDEX",
}

NON_CHIP_ROTATION_SECTORS = frozenset({
    "HEALTHCARE",
    "RETAIL",
    "POWER_GRID",
    "FINANCIALS",
    "ENERGY",
    "VALUE_INDEX",
})

# Liquid lower-volatility sector/value ETFs eligible for ETF-tier scanner thresholds
SECTOR_ROTATION_ETF_SYMBOLS = frozenset({
    "XLV", "XLF", "XLE", "XLU", "XLP", "XRT", "IWM", "SPY",
})

DEFAULT_ROTATION_ADDITIONS: Tuple[str, ...] = (
    "XLV", "XLF", "XLE", "XLU", "IWM", "CEG", "VST", "ETN",
)


def is_enabled() -> bool:
    return bool(getattr(config, "ENABLE_SECTOR_ROTATION_DAYTRADE", False))


def get_symbol_sector(symbol: str) -> str:
    sym = str(symbol or "").upper().strip()
    if sym in DAYTRADE_SECTOR_MAP:
        return DAYTRADE_SECTOR_MAP[sym]
    # Fallback to config.SECTOR_MAPPINGS if present
    cfg_map = getattr(config, "SECTOR_MAPPINGS", None)
    if isinstance(cfg_map, dict) and sym in cfg_map:
        raw = str(cfg_map[sym]).upper().strip()
        if "TECH" in raw or "SEMI" in raw:
            return "TECH_CHIP"
        if "HEALTH" in raw:
            return "HEALTHCARE"
        if "FINANC" in raw:
            return "FINANCIALS"
        if "ENERG" in raw:
            return "ENERGY"
        if "UTIL" in raw or "POWER" in raw:
            return "POWER_GRID"
        if "CONSUME" in raw or "RETAIL" in raw:
            return "RETAIL"
        return raw
    return "OTHER"


def is_sector_rotation_etf(symbol: str) -> bool:
    return str(symbol or "").upper().strip() in SECTOR_ROTATION_ETF_SYMBOLS


def is_non_chip_rotation_symbol(symbol: str) -> bool:
    """True iff symbol belongs to a non-chip defensive/rotation sector and is not an inverse ETF."""
    sym = str(symbol or "").upper().strip()
    if not sym:
        return False
    inverse_etfs = set(getattr(config, "INVERSE_ETF_SYMBOLS", set()))
    if sym in inverse_etfs:
        return False
    sector = get_symbol_sector(sym)
    return sector in NON_CHIP_ROTATION_SECTORS


def get_effective_daytrade_watchlist(base_watchlist: Sequence[str]) -> List[str]:
    """Return base watchlist unchanged when feature flag is OFF; merge non-chip rotation pool when ON."""
    out: List[str] = []
    seen = set()
    for s in base_watchlist or ():
        u = str(s).upper().strip()
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    if not is_enabled():
        return out
    additions = getattr(config, "DAYTRADE_ROTATION_ADDITIONS", DEFAULT_ROTATION_ADDITIONS)
    for s in additions or ():
        u = str(s).upper().strip()
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _extract_pct(data: Any, key: str) -> Optional[float]:
    if not isinstance(data, dict) or key not in data:
        return None
    entry = data.get(key)
    if isinstance(entry, dict):
        status = entry.get("status")
        if status is not None and str(status).upper() != "VALID":
            return None
        val = entry.get("pct")
    else:
        val = entry
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def is_chip_rotation_regime(regime_res: Any) -> Tuple[bool, str]:
    """
    Fail-closed detector for an AI/Chip-driven sector rotation session:
      * Feature flags ENABLE_SECTOR_ROTATION_DAYTRADE & SECTOR_ROTATION_RISK_OFF_EXEMPT must be True.
      * Regime must NOT be DATA_DEGRADED.
      * Verified benchmark divergence must show Chip/Tech weakness (SOXX <= trigger OR QQQ <= -1.0%)
        while broad market SPY is NOT in systemic crash territory (SPY > crash floor, default -2.0%).
    """
    if not is_enabled() or not bool(getattr(config, "SECTOR_ROTATION_RISK_OFF_EXEMPT", False)):
        return False, "feature_disabled"
    if regime_res is None:
        return False, "no_regime_result"
    mode = str(getattr(regime_res, "mode", "") or "").upper()
    if mode == "DATA_DEGRADED":
        return False, "data_degraded_fail_closed"

    data = getattr(regime_res, "data", None)
    soxx_pct = _extract_pct(data, "SOXX")
    qqq_pct = _extract_pct(data, "QQQ")
    spy_pct = _extract_pct(data, "SPY")

    if spy_pct is None:
        return False, "spy_benchmark_unavailable"

    soxx_trigger = float(getattr(config, "SECTOR_ROTATION_SOXX_TRIGGER_PCT", -0.75))
    spy_crash_floor = float(getattr(config, "SECTOR_ROTATION_SPY_CRASH_FLOOR_PCT", -2.0))

    if spy_pct <= spy_crash_floor:
        return False, f"systemic_market_crash (SPY {spy_pct:+.2f}% <= {spy_crash_floor:+.2f}%)"

    chip_weak = (soxx_pct is not None and soxx_pct <= soxx_trigger)
    tech_weak = (qqq_pct is not None and qqq_pct <= -1.0)
    if chip_weak or tech_weak:
        soxx_s = f"{soxx_pct:+.2f}%" if soxx_pct is not None else "n/a"
        qqq_s = f"{qqq_pct:+.2f}%" if qqq_pct is not None else "n/a"
        return True, f"chip_rotation_active (SOXX={soxx_s}, QQQ={qqq_s}, SPY={spy_pct:+.2f}%)"

    return False, "no_chip_selloff_divergence"


def is_rotation_exempt_signal(regime_res: Any, signal: Any) -> bool:
    """
    True iff a LONG signal in a non-chip rotation sector (Healthcare/Retail/Power/Financials/
    Energy/Value) qualifies to remain tradable during a chip-driven RISK_OFF session.
    """
    if signal is None:
        return False
    side = str(getattr(signal, "side", "BUY") or "BUY").upper().strip()
    if side not in ("BUY", "LONG"):
        return False
    sym = str(getattr(signal, "symbol", "") or "").upper().strip()
    if not is_non_chip_rotation_symbol(sym):
        return False
    active, _ = is_chip_rotation_regime(regime_res)
    return active


def select_sector_balanced_candidates(
    candidates: Sequence[Any],
    max_candidates: Optional[int] = None,
    max_per_sector: Optional[int] = None,
    chip_rotation_active: bool = False,
) -> List[Any]:
    """
    Select top-scoring candidates while enforcing per-sector quotas so Tech/Chips cannot crowd
    out Healthcare, Retail, Power/Grid, Financials, Energy, and Value ETFs.
    Expects `candidates` already sorted descending by score.
    """
    limit = int(max_candidates or getattr(config, "SCAN_MAX_CANDIDATES", 5))
    if not is_enabled():
        return list(candidates)[:limit]

    balanced_limit = max(limit, int(getattr(config, "SCAN_SECTOR_BALANCED_MAX_CANDIDATES", 8)))
    per_sec = int(max_per_sector or getattr(config, "SCAN_MAX_CANDIDATES_PER_SECTOR", 2))
    max_tech = 0 if chip_rotation_active else min(per_sec, int(getattr(config, "SCAN_MAX_TECH_CHIP_CANDIDATES", 2)))

    selected: List[Any] = []
    sector_counts: Dict[str, int] = {}
    inverse_etfs = set(getattr(config, "INVERSE_ETF_SYMBOLS", set()))

    for cand in candidates:
        if len(selected) >= balanced_limit:
            break
        sym = str(getattr(cand, "symbol", cand) or "").upper().strip()
        if sym in inverse_etfs:
            sec = "INVERSE_ETF"
            cap = per_sec
        else:
            sec = get_symbol_sector(sym)
            cap = max_tech if sec == "TECH_CHIP" else per_sec
        if sector_counts.get(sec, 0) >= cap:
            continue
        selected.append(cand)
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    return selected


def check_sector_position_quota(open_symbols: Iterable[str], new_symbol: str) -> Optional[str]:
    """
    Enforce per-sector open-position quota (`MAX_POSITIONS_PER_SECTOR`, default 2) across all
    known sectors so no single sector dominates the portfolio.
    """
    if not is_enabled() or not new_symbol:
        return None
    sym = str(new_symbol).upper().strip()
    sec = get_symbol_sector(sym)
    if sec == "OTHER":
        return None
    max_per_sec = int(getattr(config, "MAX_POSITIONS_PER_SECTOR", 2))
    if max_per_sec <= 0:
        return None
    open_list = [str(s).upper().strip() for s in (open_symbols or ()) if s]
    count = sum(1 for s in open_list if get_symbol_sector(s) == sec)
    if count >= max_per_sec:
        return (
            f"Sector position quota reached for {sec} ({count}/{max_per_sec}): "
            f"Blocked {sym} to preserve cross-sector balance"
        )
    return None
