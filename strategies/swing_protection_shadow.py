"""
strategies/swing_protection_shadow.py — 3-Layer Swing Protection Monitor.

Strict Safety & Isolation Invariants:
  1. SHADOW_TRADABLE = False, SHADOW_ENFORCE = False (SWING_PROTECTION_ENFORCE
     defaults to False; observe-only unless explicitly opted-in for Paper Swing).
  2. In default observe-only mode, never submits, modifies, replaces, or cancels any broker orders.
  3. Combines 3 diagnostic telemetry layers per open Swing position:
       - Layer 1: Market (SPY/QQQ) & Sector ETF shock monitor with intraday live-quote
                  and open-market data-freshness guards
       - Layer 2: Profit giveback & strict post-entry HWM/MFE vs current GTC stop / ratchet audit
       - Layer 3: Scheduled macro/earnings calendar + word-boundary news headline context
  4. News headlines alone NEVER trigger a sell or tighten recommendation
     ("HEADLINE_ONLY_NO_ACTION" when unconfirmed by price/sector move).
  5. Stale prior-session daily bars during open market hours NEVER trigger
     "SHADOW_SHOCK_TIGHTEN" (flagged as STALE_MARKET_DATA / shock_data_fresh=False).
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import pandas as pd

import config
from strategies.event_guard import evaluate_event
from strategies.session import now_eastern
from strategies.swing_risk_store import (
    PositionRiskBasis,
    load_risk_store,
    reconstruct_risk_basis_from_broker,
    save_risk_basis,
)

logger = logging.getLogger(__name__)

SHADOW_TRADABLE: bool = False
SHADOW_ENFORCE: bool = False

DEFAULT_SHADOW_LOG = Path(getattr(config, "REPORTS_DIR", "reports")) / "swing_protection_shadow.jsonl"

SECTOR_ETF_MAP: Dict[str, str] = {
    "AAPL": "XLK",
    "MSFT": "XLK",
    "GOOGL": "XLK",
    "META": "XLK",
    "NFLX": "XLK",
    "NVDA": "SOXX",
    "AMD": "SOXX",
    "AVGO": "SOXX",
    "BAC": "XLF",
    "JPM": "XLF",
    "V": "XLF",
    "UNH": "XLV",
    "XLV": "XLV",
    "XOM": "XLE",
    "COST": "SPY",
    "AMZN": "SPY",
    "TSLA": "SPY",
    "QQQ": "QQQ",
    "SPY": "SPY",
    "VTI": "SPY",
}

SHOCK_KEYWORDS: tuple[str, ...] = (
    "tariff",
    "export",
    "ban",
    "chip",
    "trump",
    "fed",
    "fomc",
    "sec",
    "antitrust",
    "doj",
    "earnings",
    "guidance",
    "downgrade",
    "layoff",
    "investigation",
    "ceo",
    "recall",
    "lawsuit",
)

_KEYWORD_REGEX_STRINGS: Dict[str, str] = {
    "tariff": r"\btariffs?\b",
    "export": r"\bexports?\b",
    "ban": r"\b(?:ban|bans|banned|banning)\b",
    "chip": r"\bchips?\b",
    "trump": r"\btrump(?:'s)?\b",
    "fed": r"\bfed(?:'s)?\b",
    "fomc": r"\bfomc\b",
    "sec": r"\bsec\b",
    "antitrust": r"\bantitrust\b",
    "doj": r"\bdoj\b",
    "earnings": r"\bearnings\b",
    "guidance": r"\bguidance\b",
    "downgrade": r"\b(?:downgrade|downgrades|downgraded)\b",
    "layoff": r"\blayoffs?\b",
    "investigation": r"\binvestigations?\b",
    "ceo": r"\bceos?\b",
    "recall": r"\b(?:recall|recalls|recalled)\b",
    "lawsuit": r"\blawsuits?\b",
}

_SHOCK_KEYWORD_PATTERNS: Dict[str, re.Pattern[str]] = {
    kw: re.compile(_KEYWORD_REGEX_STRINGS.get(kw, rf"\b{re.escape(kw)}\b"), re.IGNORECASE)
    for kw in SHOCK_KEYWORDS
}


def match_shock_keywords(headline: str) -> List[str]:
    """Match shock keywords using word boundaries (prevents e.g. 'Bank'->'ban', 'Sectors'->'sec')."""
    text = str(headline or "")
    if not text:
        return []
    return [kw for kw in SHOCK_KEYWORDS if _SHOCK_KEYWORD_PATTERNS[kw].search(text)]


@dataclass(frozen=True)
class SwingProtectionSnapshot:
    """Immutable observe-only 3-layer telemetry record for an open Swing position."""

    timestamp_utc: str
    symbol: str
    shares: float
    entry_price: float
    current_price: float
    sector_etf: str
    bar_date: str
    data_age_days: Optional[int]
    spy_ret_1d_pct: Optional[float]
    spy_ret_5d_pct: Optional[float]
    qqq_ret_1d_pct: Optional[float]
    qqq_ret_5d_pct: Optional[float]
    sector_ret_1d_pct: Optional[float]
    sector_ret_5d_pct: Optional[float]
    stock_ret_1d_pct: Optional[float]
    stock_ret_5d_pct: Optional[float]
    shock_state: str
    shock_flags: List[str]
    current_stop: Optional[float]
    current_tp: Optional[float]
    high_water_mark: float
    mfe_pct: float
    mfe_r: float
    current_pnl_pct: float
    current_r: float
    giveback_from_peak_pct: float
    giveback_from_peak_r: float
    prod_ratchet_active: bool
    early_be_075r_stop: Optional[float]
    early_be_100r_stop: Optional[float]
    mfe_atr_trail_stop: Optional[float]
    shock_tightened_stop: Optional[float]
    event_tag: Optional[str]
    event_affects_symbol: bool
    days_to_earnings: Optional[int]
    headline_count: int
    has_shock_keyword: bool
    headlines: List[Dict[str, Any]]
    shadow_recommendation: str
    tradable: bool = False
    enforce: bool = False
    provenance: str = "OBSERVE_ONLY_SHADOW"
    high_water_mark_date: Optional[str] = None
    shock_data_fresh: bool = True
    market_session_open: bool = False
    hwm_verified: bool = True
    hwm_status: str = "VERIFIED"
    hwm_uncertainty_reason: Optional[str] = None
    quote_sources: Optional[Dict[str, str]] = None
    quote_timestamps_utc: Optional[Dict[str, Optional[str]]] = None
    quote_ages_seconds: Optional[Dict[str, Optional[float]]] = None
    stale_quote_reasons: Optional[Dict[str, str]] = None
    recommended_tightened_stop: Optional[float] = None
    enforced_stop: Optional[float] = None
    enforce_reason: Optional[str] = None
    enforce_order_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _normalize_df(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "Close" not in df.columns:
        return None
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        try:
            idx = idx.tz_convert("America/New_York").tz_localize(None)
        except Exception:
            idx = idx.tz_localize(None)
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def _normalize_intraday_df(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "High" not in df.columns:
        return None
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is None:
        idx = idx.tz_localize("America/New_York")
    out.index = idx.tz_convert("UTC")
    return out[~out.index.duplicated(keep="last")].sort_index()


def _parse_ts_utc(raw: Optional[str]) -> Optional[pd.Timestamp]:
    if not raw:
        return None
    try:
        ts = pd.Timestamp(str(raw).strip())
        if pd.isna(ts):
            return None
        if ts.tzinfo is None:
            return ts.tz_localize("America/New_York").tz_convert("UTC")
        return ts.tz_convert("UTC")
    except Exception:
        return None


ALLOWED_LIVE_QUOTE_SOURCES: frozenset[str] = frozenset({
    "alpaca",
    "broker",
    "alpaca_quote",
    "alpaca_iex",
    "alpaca_sip",
    "alpaca_stream",
    "iex",
    "sip",
})

_NON_LIVE_SOURCE_TOKENS: tuple[str, ...] = (
    "hist",
    "fallback",
    "yfinance",
    "daily",
    "bar",
    "close",
    "cache",
    "position",
)

_ET_ZONE = ZoneInfo("America/New_York")


def _parse_bool_strict(val: Any) -> Optional[bool]:
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in {"true", "1", "yes"}:
            return True
        if norm in {"false", "0", "no"}:
            return False
    return None


def _parse_quote_timestamp_utc(raw_ts: Any) -> Optional[datetime]:
    if raw_ts is None or isinstance(raw_ts, bool):
        return None
    try:
        if isinstance(raw_ts, (int, float)):
            num_ts = float(raw_ts)
            if not math.isfinite(num_ts) or num_ts <= 0.0:
                return None
            if num_ts > 1e14:
                num_ts /= 1e9
            elif num_ts > 1e11:
                num_ts /= 1e3
            return datetime.fromtimestamp(num_ts, tz=timezone.utc)
        if hasattr(raw_ts, "to_pydatetime"):
            dt_val = raw_ts.to_pydatetime()
        elif isinstance(raw_ts, datetime):
            dt_val = raw_ts
        elif isinstance(raw_ts, str):
            s = raw_ts.strip()
            if not s:
                return None
            try:
                return _parse_quote_timestamp_utc(float(s))
            except ValueError:
                pass
            dt_val = datetime.fromisoformat(s.replace("Z", "+00:00"))
        else:
            return None
        if getattr(dt_val, "tzinfo", None) is None:
            return dt_val.replace(tzinfo=timezone.utc)
        return dt_val.astimezone(timezone.utc)
    except Exception:
        return None


def _finite_pos_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if not isinstance(val, (int, float, str)):
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) and num > 0.0 else None
    except (TypeError, ValueError):
        return None


def validate_live_quote(
    raw_quote: Any,
    *,
    ref_et: Optional[datetime] = None,
    is_market_open: bool = True,
    max_quote_age_seconds: Optional[float] = None,
    future_tolerance_seconds: Optional[float] = None,
    max_spread_pct: Optional[float] = None,
    allow_numeric_override: bool = False,
) -> Dict[str, Any]:
    """Validate quote source, realtime flag, timestamp age/session, and book spread."""
    if raw_quote is None:
        return {
            "valid": False,
            "price": None,
            "source": "missing",
            "timestamp_utc": None,
            "age_seconds": None,
            "reason": "MISSING_LIVE_QUOTE",
        }

    if isinstance(raw_quote, (int, float)) and not isinstance(raw_quote, bool):
        px = _finite_pos_float(raw_quote)
        if allow_numeric_override and px is not None:
            return {
                "valid": True,
                "price": px,
                "source": "explicit_override",
                "timestamp_utc": None,
                "age_seconds": 0.0,
                "reason": "EXPLICIT_NUMERIC_OVERRIDE",
            }
        return {
            "valid": False,
            "price": None,
            "source": "unverified_scalar",
            "timestamp_utc": None,
            "age_seconds": None,
            "reason": "UNVERIFIED_SCALAR_QUOTE" if px is not None else "INVALID_QUOTE_PRICE",
        }

    is_dict = isinstance(raw_quote, dict)
    if not is_dict and hasattr(raw_quote, "_mock_name"):
        return {
            "valid": False,
            "price": None,
            "source": "mock_unconfigured",
            "timestamp_utc": None,
            "age_seconds": None,
            "reason": "UNVERIFIED_MOCK_QUOTE",
        }

    def _get(field: str, default: Any = None) -> Any:
        return raw_quote.get(field, default) if is_dict else getattr(raw_quote, field, default)

    raw_src = _get("source", "")
    if not is_dict and hasattr(raw_src, "_mock_name"):
        raw_src = ""
    src_norm = str(raw_src or "").strip().lower()
    if (
        not src_norm
        or any(tok in src_norm for tok in _NON_LIVE_SOURCE_TOKENS)
        or src_norm not in ALLOWED_LIVE_QUOTE_SOURCES
    ):
        return {
            "valid": False,
            "price": None,
            "source": src_norm or "missing",
            "timestamp_utc": None,
            "age_seconds": None,
            "reason": f"UNVERIFIED_QUOTE_SOURCE:{src_norm or 'missing'}",
        }

    is_rt = _parse_bool_strict(_get("is_realtime", None))
    if is_rt is not True:
        return {
            "valid": False,
            "price": None,
            "source": src_norm,
            "timestamp_utc": None,
            "age_seconds": None,
            "reason": f"NON_REALTIME_QUOTE:{src_norm}",
        }

    ts_utc = _parse_quote_timestamp_utc(_get("timestamp", None))
    if ts_utc is None:
        return {
            "valid": False,
            "price": None,
            "source": src_norm,
            "timestamp_utc": None,
            "age_seconds": None,
            "reason": "MISSING_OR_INVALID_QUOTE_TIMESTAMP",
        }

    ref_dt = ref_et or now_eastern()
    if getattr(ref_dt, "tzinfo", None) is None:
        ref_dt = ref_dt.replace(tzinfo=_ET_ZONE)
    ref_utc = ref_dt.astimezone(timezone.utc)
    ref_ny = ref_utc.astimezone(_ET_ZONE)
    ts_ny = ts_utc.astimezone(_ET_ZONE)

    max_age = float(
        max_quote_age_seconds
        if max_quote_age_seconds is not None
        else getattr(config, "SWING_SHADOW_MAX_QUOTE_AGE_SECONDS", 60.0)
    )
    fut_tol = float(
        future_tolerance_seconds
        if future_tolerance_seconds is not None
        else getattr(config, "QUOTE_FUTURE_TOLERANCE_SECONDS", 2.0)
    )
    spread_cap = float(
        max_spread_pct
        if max_spread_pct is not None
        else getattr(
            config,
            "SWING_SHADOW_MAX_QUOTE_SPREAD_PCT",
            getattr(config, "MAX_QUOTE_SPREAD_PCT", 0.02),
        )
    )

    age_sec = (ref_utc - ts_utc).total_seconds()
    ts_iso = ts_utc.isoformat()
    if not math.isfinite(age_sec):
        return {
            "valid": False,
            "price": None,
            "source": src_norm,
            "timestamp_utc": ts_iso,
            "age_seconds": None,
            "reason": "INVALID_QUOTE_AGE",
        }
    if age_sec < -fut_tol:
        return {
            "valid": False,
            "price": None,
            "source": src_norm,
            "timestamp_utc": ts_iso,
            "age_seconds": round(age_sec, 3),
            "reason": f"FUTURE_QUOTE_TIMESTAMP:{age_sec:.1f}s",
        }
    if age_sec > max_age:
        return {
            "valid": False,
            "price": None,
            "source": src_norm,
            "timestamp_utc": ts_iso,
            "age_seconds": round(age_sec, 3),
            "reason": f"STALE_QUOTE_AGE:{age_sec:.1f}s>{max_age:.1f}s",
        }

    if is_market_open:
        if ts_ny.date() != ref_ny.date():
            return {
                "valid": False,
                "price": None,
                "source": src_norm,
                "timestamp_utc": ts_iso,
                "age_seconds": round(age_sec, 3),
                "reason": f"STALE_QUOTE_PRIOR_DATE:{ts_ny.date()}",
            }
        if (ref_ny.hour, ref_ny.minute) >= (9, 30) and (ts_ny.hour, ts_ny.minute) < (9, 30):
            return {
                "valid": False,
                "price": None,
                "source": src_norm,
                "timestamp_utc": ts_iso,
                "age_seconds": round(age_sec, 3),
                "reason": f"PREMARKET_QUOTE_IN_REGULAR_SESSION:{ts_ny.strftime('%H:%M:%S')}",
            }

    raw_bid = _get("bid", None)
    raw_ask = _get("ask", None)
    has_book = raw_bid is not None or raw_ask is not None
    if has_book:
        bid_val = _finite_pos_float(raw_bid)
        ask_val = _finite_pos_float(raw_ask)
        if bid_val is None or ask_val is None or bid_val > ask_val:
            return {
                "valid": False,
                "price": None,
                "source": src_norm,
                "timestamp_utc": ts_iso,
                "age_seconds": round(age_sec, 3),
                "reason": "INVALID_OR_ONE_SIDED_QUOTE_BOOK",
            }
        calc_mid = (bid_val + ask_val) / 2.0
        spread = (ask_val - bid_val) / calc_mid
        if not math.isfinite(spread) or spread > spread_cap:
            return {
                "valid": False,
                "price": None,
                "source": src_norm,
                "timestamp_utc": ts_iso,
                "age_seconds": round(age_sec, 3),
                "reason": f"QUOTE_SPREAD_TOO_WIDE:{spread:.4f}",
            }
        mid_val = _finite_pos_float(_get("mid", None))
        price = mid_val if (mid_val is not None and bid_val <= mid_val <= ask_val) else calc_mid
    else:
        price = (
            _finite_pos_float(_get("price", None))
            or _finite_pos_float(_get("mid", None))
            or _finite_pos_float(_get("last", None))
        )
        if price is None:
            return {
                "valid": False,
                "price": None,
                "source": src_norm,
                "timestamp_utc": ts_iso,
                "age_seconds": round(age_sec, 3),
                "reason": "INVALID_QUOTE_PRICE",
            }

    return {
        "valid": True,
        "price": float(price),
        "source": src_norm,
        "timestamp_utc": ts_iso,
        "age_seconds": round(age_sec, 3),
        "reason": "OK",
    }


def _ret_nd(df: Optional[pd.DataFrame], n: int) -> Optional[float]:
    if df is None or len(df) <= n:
        return None
    cur = float(df["Close"].iloc[-1])
    prev = float(df["Close"].iloc[-(n + 1)])
    if not (math.isfinite(cur) and math.isfinite(prev) and prev > 0.0):
        return None
    return round(((cur / prev) - 1.0) * 100.0, 3)


def _series_returns_with_live(
    df: Optional[pd.DataFrame],
    live_px: Optional[float],
    ref_day: Any,
    *,
    is_market_open: bool,
) -> tuple[Optional[float], Optional[float], str, bool]:
    today_ts = pd.Timestamp(ref_day)
    if live_px is not None and math.isfinite(float(live_px)) and float(live_px) > 0.0 and df is not None:
        completed = df.loc[df.index < today_ts]
        if not completed.empty:
            prev1 = float(completed["Close"].iloc[-1])
            ret1 = round(((float(live_px) / prev1) - 1.0) * 100.0, 3) if prev1 > 0.0 else None
            ret5: Optional[float] = None
            if len(completed) >= 5:
                prev5 = float(completed["Close"].iloc[-5])
                if math.isfinite(prev5) and prev5 > 0.0:
                    ret5 = round(((float(live_px) / prev5) - 1.0) * 100.0, 3)
            return ret1, ret5, str(ref_day), True

    if df is None or df.empty:
        return None, None, "UNKNOWN", False
    last_dt = str(df.index[-1].date())
    ret1 = _ret_nd(df, 1)
    ret5 = _ret_nd(df, 5)
    # During open market hours, a verified live quote is strictly required;
    # daily bars (even if dated today from a delayed feed) must NOT substitute for a live quote.
    is_fresh = False if is_market_open else True
    return ret1, ret5, last_dt, is_fresh


def _atr14_from_df(df: Optional[pd.DataFrame], fallback_price: float) -> float:
    if df is None or len(df) < 2 or not {"High", "Low", "Close"}.issubset(df.columns):
        return max(0.01, fallback_price * 0.025)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_c = close.shift(1)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(min(14, len(tr))).mean().iloc[-1]
    if pd.isna(atr) or not math.isfinite(float(atr)) or float(atr) <= 0.0:
        return max(0.01, fallback_price * 0.025)
    return float(atr)


def evaluate_market_sector_shock(
    symbol: str,
    frames: Dict[str, Optional[pd.DataFrame]],
    *,
    as_of_date: Optional[datetime] = None,
    live_quotes: Optional[Dict[str, Any]] = None,
    is_market_open: bool = False,
    max_quote_age_seconds: Optional[float] = None,
    future_tolerance_seconds: Optional[float] = None,
    max_quote_spread_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Layer 1: Evaluate SPY, QQQ, sector ETF, and held stock 1d/5d stress with freshness guard."""
    sym = symbol.upper().strip()
    sector_etf = SECTOR_ETF_MAP.get(sym, "SPY")
    stock_df = _normalize_df(frames.get(sym))
    spy_df = _normalize_df(frames.get("SPY"))
    qqq_df = _normalize_df(frames.get("QQQ"))
    sec_df = _normalize_df(frames.get(sector_etf))

    ref_et = as_of_date or now_eastern()
    ref_day = ref_et.date()
    raw_quotes: Dict[str, Any] = {
        str(k).upper().strip(): v for k, v in (live_quotes or {}).items()
    }

    verified_prices: Dict[str, Optional[float]] = {}
    quote_sources: Dict[str, str] = {}
    quote_timestamps_utc: Dict[str, Optional[str]] = {}
    quote_ages_seconds: Dict[str, Optional[float]] = {}
    stale_quote_reasons: Dict[str, str] = {}

    for q_sym in dict.fromkeys(["SPY", "QQQ", sector_etf, sym]):
        if not is_market_open and q_sym not in raw_quotes:
            continue
        q_val = raw_quotes.get(q_sym)
        if q_val is None:
            verified_prices[q_sym] = None
            quote_sources[q_sym] = "missing"
            quote_timestamps_utc[q_sym] = None
            quote_ages_seconds[q_sym] = None
            stale_quote_reasons[q_sym] = "MISSING_LIVE_QUOTE"
            continue
        checked = validate_live_quote(
            q_val,
            ref_et=ref_et,
            is_market_open=is_market_open,
            max_quote_age_seconds=max_quote_age_seconds,
            future_tolerance_seconds=future_tolerance_seconds,
            max_spread_pct=max_quote_spread_pct,
            allow_numeric_override=True,
        )
        quote_sources[q_sym] = checked["source"]
        quote_timestamps_utc[q_sym] = checked["timestamp_utc"]
        quote_ages_seconds[q_sym] = checked["age_seconds"]
        if checked["valid"]:
            verified_prices[q_sym] = checked["price"]
        else:
            verified_prices[q_sym] = None
            stale_quote_reasons[q_sym] = checked["reason"]

    spy_1d, spy_5d, spy_dt, spy_fresh = _series_returns_with_live(spy_df, verified_prices.get("SPY"), ref_day, is_market_open=is_market_open)
    qqq_1d, qqq_5d, qqq_dt, qqq_fresh = _series_returns_with_live(qqq_df, verified_prices.get("QQQ"), ref_day, is_market_open=is_market_open)
    sec_1d, sec_5d, sec_dt, sec_fresh = _series_returns_with_live(sec_df, verified_prices.get(sector_etf), ref_day, is_market_open=is_market_open)
    stk_1d, stk_5d, stk_dt, stk_fresh = _series_returns_with_live(stock_df, verified_prices.get(sym), ref_day, is_market_open=is_market_open)

    bar_date = stk_dt if stk_dt != "UNKNOWN" else (spy_dt if spy_dt != "UNKNOWN" else "UNKNOWN")
    data_age_days: Optional[int] = None
    if bar_date != "UNKNOWN":
        try:
            data_age_days = max(0, (ref_day - datetime.strptime(bar_date, "%Y-%m-%d").date()).days)
        except Exception:
            data_age_days = None

    if is_market_open:
        shock_data_fresh = bool(spy_fresh and qqq_fresh and sec_fresh and stk_fresh)
    else:
        shock_data_fresh = True

    flags: List[str] = []
    if not shock_data_fresh:
        flags.append("STALE_MARKET_DATA")
        for q_sym, reason in sorted(stale_quote_reasons.items()):
            flags.append(f"{q_sym}:{reason}")
        shock_state = "STALE_DATA"
    else:
        if (spy_1d is not None and spy_1d <= -1.25) or (qqq_1d is not None and qqq_1d <= -1.50):
            flags.append("MARKET_SHOCK")
        if sec_1d is not None and (
            sec_1d <= -1.50
            or (sector_etf == "SOXX" and sec_1d <= -2.00)
            or (spy_1d is not None and (sec_1d - spy_1d) <= -1.00)
        ):
            flags.append("SECTOR_STRESS")
        if stk_1d is not None and (
            stk_1d <= -2.50 and (spy_1d is None or (stk_1d - spy_1d) <= -1.50)
        ):
            flags.append("STOCK_IDIOSYNCRATIC_DROP")

        if "MARKET_SHOCK" in flags:
            shock_state = "MARKET_SHOCK"
        elif "SECTOR_STRESS" in flags:
            shock_state = "SECTOR_STRESS"
        elif "STOCK_IDIOSYNCRATIC_DROP" in flags:
            shock_state = "STOCK_IDIOSYNCRATIC_DROP"
        else:
            shock_state = "NORMAL"

    return {
        "sector_etf": sector_etf,
        "bar_date": bar_date,
        "data_age_days": data_age_days,
        "spy_ret_1d_pct": spy_1d,
        "spy_ret_5d_pct": spy_5d,
        "qqq_ret_1d_pct": qqq_1d,
        "qqq_ret_5d_pct": qqq_5d,
        "sector_ret_1d_pct": sec_1d,
        "sector_ret_5d_pct": sec_5d,
        "stock_ret_1d_pct": stk_1d,
        "stock_ret_5d_pct": stk_5d,
        "shock_state": shock_state,
        "shock_flags": flags,
        "shock_data_fresh": shock_data_fresh,
        "market_session_open": bool(is_market_open),
        "verified_live_prices": verified_prices,
        "quote_sources": quote_sources,
        "quote_timestamps_utc": quote_timestamps_utc,
        "quote_ages_seconds": quote_ages_seconds,
        "stale_quote_reasons": stale_quote_reasons,
    }


def evaluate_profit_giveback(
    symbol: str,
    entry_price: float,
    current_price: float,
    current_stop: Optional[float],
    current_tp: Optional[float],
    stock_df: Optional[pd.DataFrame],
    *,
    shock_state: str = "NORMAL",
    risk_basis: Optional[PositionRiskBasis] = None,
    intraday_df: Optional[pd.DataFrame] = None,
    entry_timestamp_utc: Optional[str] = None,
    ref_et: Optional[datetime] = None,
    shock_already_latched: bool = False,
) -> Dict[str, Any]:
    """Layer 2: Compute strict post-entry HWM/MFE, unrealized giveback, and shadow stops."""
    norm_df = _normalize_df(stock_df)
    intra_df = _normalize_intraday_df(intraday_df)
    hwm = max(entry_price, current_price)
    cur_dt_str = str((ref_et or now_eastern()).date())
    hwm_date: Optional[str] = cur_dt_str if current_price >= entry_price else None
    hwm_verified = True
    hwm_uncertainty_reason: Optional[str] = None

    ts_raw = (risk_basis.entry_timestamp_utc if risk_basis is not None else None) or entry_timestamp_utc
    entry_ts_utc = _parse_ts_utc(ts_raw)
    is_reconstructed_basis = bool(
        risk_basis is not None
        and getattr(risk_basis, "basis_source", "") == "BROKER_CURRENT_STOP"
        and not entry_timestamp_utc
    )

    if entry_ts_utc is not None:
        entry_ts_et = entry_ts_utc.tz_convert("America/New_York")
        entry_day_et = pd.Timestamp(entry_ts_et.date())
        if hwm_date is None:
            hwm_date = str(entry_day_et.date())

        # 1. Post-fill intraday bars (strictly >= exact fill timestamp)
        has_entry_day_intra = False
        if intra_df is not None and not intra_df.empty:
            post_intra = intra_df.loc[intra_df.index >= entry_ts_utc]
            if not post_intra.empty and "High" in post_intra.columns:
                valid_intra = post_intra["High"].dropna()
                if not valid_intra.empty:
                    has_entry_day_intra = any(
                        t.tz_convert("America/New_York").date() == entry_ts_et.date()
                        for t in valid_intra.index
                    )
                    max_idx = valid_intra.idxmax()
                    max_val = float(valid_intra.loc[max_idx])
                    if max_val > hwm:
                        hwm = max_val
                        hwm_date = str(max_idx.tz_convert("America/New_York").date())

        # 2. Strictly post-entry-day daily bars (> entry_day_et)
        if norm_df is not None and not norm_df.empty and "High" in norm_df.columns:
            later_daily = norm_df.loc[norm_df.index > entry_day_et]
            valid_later = later_daily["High"].dropna()
            if not valid_later.empty:
                max_idx = valid_later.idxmax()
                max_val = float(valid_later.loc[max_idx])
                if max_val >= hwm:
                    hwm = max_val
                    hwm_date = str(max_idx.date())

            # 3. Entry-day daily bar fallback ONLY when entered <= 09:35 ET without entry-day intraday bars.
            #    Because full entry-day High can include pre-fill movement (e.g. 09:34 fill), mark HWM UNVERIFIED.
            entered_at_open = (entry_ts_et.hour, entry_ts_et.minute) <= (9, 35)
            if entered_at_open and not has_entry_day_intra:
                entry_day_bars = norm_df.loc[norm_df.index == entry_day_et]
                valid_entry_day = entry_day_bars["High"].dropna() if not entry_day_bars.empty else pd.Series(dtype=float)
                if not valid_entry_day.empty:
                    entry_day_high = float(valid_entry_day.max())
                    if entry_day_high > hwm:
                        hwm = entry_day_high
                        hwm_date = str(entry_day_et.date())
                        hwm_verified = False
                        hwm_uncertainty_reason = "ENTRY_DAY_DAILY_HIGH_WITHOUT_INTRADAY"

        if is_reconstructed_basis:
            hwm_verified = False
            hwm_uncertainty_reason = hwm_uncertainty_reason or "RECONSTRUCTED_ENTRY_TIMESTAMP"
    else:
        hwm_verified = False
        hwm_uncertainty_reason = "MISSING_ENTRY_TIMESTAMP"
        if norm_df is not None and not norm_df.empty and "High" in norm_df.columns:
            sub = norm_df.tail(20)
            valid_sub = sub["High"].dropna()
            if not valid_sub.empty:
                hwm_uncertainty_reason = "MISSING_ENTRY_TIMESTAMP_20D_FALLBACK"
                max_idx = valid_sub.idxmax()
                max_val = float(valid_sub.loc[max_idx])
                if max_val >= hwm:
                    hwm = max_val
                    hwm_date = str(max_idx.date())

    hwm_status = "VERIFIED" if hwm_verified else "UNVERIFIED"

    if risk_basis is not None and risk_basis.initial_r_available and risk_basis.initial_risk_per_share > 0.0:
        rps = float(risk_basis.initial_risk_per_share)
    elif current_stop is not None and 0.0 < current_stop < entry_price:
        rps = max(0.01, entry_price - current_stop)
    else:
        rps = max(0.01, entry_price * 0.03)

    mfe_pct = ((hwm / entry_price) - 1.0) * 100.0 if entry_price > 0 else 0.0
    cur_pct = ((current_price / entry_price) - 1.0) * 100.0 if entry_price > 0 else 0.0
    mfe_r = (hwm - entry_price) / rps
    cur_r = (current_price - entry_price) / rps
    giveback_pct = max(0.0, mfe_pct - cur_pct)
    giveback_r = max(0.0, mfe_r - cur_r)

    early_be_075r: Optional[float] = None
    if mfe_r >= 0.75:
        cand = round(entry_price * 1.0015, 2)
        if cand < current_price:
            early_be_075r = cand

    early_be_100r: Optional[float] = None
    if mfe_r >= 1.50:
        cand = round(entry_price + 0.50 * rps, 2)
        if cand < current_price:
            early_be_100r = cand
    elif mfe_r >= 1.00:
        cand = round(entry_price * 1.0025, 2)
        if cand < current_price:
            early_be_100r = cand

    mfe_atr_trail: Optional[float] = None
    if mfe_r >= 1.00:
        atr14 = _atr14_from_df(norm_df, current_price)
        cand = round(hwm - 1.5 * atr14, 2)
        if cand < current_price and (current_stop is None or cand > current_stop):
            mfe_atr_trail = cand

    basis_matches = (
        risk_basis is not None
        and (
            float(getattr(risk_basis, "entry_price", 0.0) or 0.0) <= 0.0
            or abs(float(risk_basis.entry_price) - float(entry_price)) / max(float(entry_price), 0.01) <= 0.02
        )
    )
    is_latched = bool(shock_already_latched) or bool(
        basis_matches and getattr(risk_basis, "shock_tightened", False)
    )

    shock_tighten: Optional[float] = None
    if shock_state in ("MARKET_SHOCK", "SECTOR_STRESS", "STOCK_IDIOSYNCRATIC_DROP") and not is_latched:
        atr14 = _atr14_from_df(norm_df, current_price)
        min_atr_mult = float(getattr(config, "SWING_SHOCK_STOP_MIN_ATR_MULT", 1.0))
        min_pct_floor = float(getattr(config, "SWING_SHOCK_STOP_MIN_PCT_FLOOR", 0.015))
        min_buffer = max(min_atr_mult * atr14, min_pct_floor * current_price)
        max_allowed_stop = round(current_price - min_buffer, 2)

        anchor_stop: Optional[float] = None
        if basis_matches and float(getattr(risk_basis, "initial_stop_price", 0.0) or 0.0) > 0.0:
            anchor_stop = float(risk_basis.initial_stop_price)
        elif current_stop is not None and float(current_stop) > 0.0:
            anchor_stop = float(current_stop)

        if cur_r >= 0.30:
            cand = round(min(entry_price * 1.0010, max_allowed_stop), 2)
            if cand > 0.0 and cand < current_price and (current_stop is None or cand > current_stop):
                shock_tighten = cand
        elif anchor_stop is not None and anchor_stop < current_price:
            raw_cand = anchor_stop + 0.50 * (current_price - anchor_stop)
            cand = round(min(raw_cand, max_allowed_stop), 2)
            if cand > 0.0 and (current_stop is None or cand > current_stop) and cand < current_price:
                shock_tighten = cand

    return {
        "current_stop": current_stop,
        "current_tp": current_tp,
        "high_water_mark": round(hwm, 4),
        "high_water_mark_date": hwm_date,
        "hwm_verified": hwm_verified,
        "hwm_status": hwm_status,
        "hwm_uncertainty_reason": hwm_uncertainty_reason,
        "mfe_pct": round(mfe_pct, 2),
        "mfe_r": round(mfe_r, 2),
        "current_pnl_pct": round(cur_pct, 2),
        "current_r": round(cur_r, 2),
        "giveback_from_peak_pct": round(giveback_pct, 2),
        "giveback_from_peak_r": round(giveback_r, 2),
        "prod_ratchet_active": bool(mfe_pct >= 5.0),
        "early_be_075r_stop": early_be_075r,
        "early_be_100r_stop": early_be_100r,
        "mfe_atr_trail_stop": mfe_atr_trail,
        "shock_tightened_stop": shock_tighten,
    }


def _resolve_alpaca_news_credentials() -> tuple[str, str]:
    """Read Swing/default Alpaca API keys from environment or local .env without logging secrets."""
    import os

    env_map = dict(os.environ)
    env_path = Path(getattr(config, "BASE_DIR", ".")) / ".env"
    if not env_path.exists():
        env_path = Path(".env")
    if env_path.exists():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    env_map.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        except Exception:
            pass
    key = env_map.get("SWING_APCA_API_KEY_ID", "") or env_map.get("APCA_API_KEY_ID", "")
    secret = env_map.get("SWING_APCA_API_SECRET_KEY", "") or env_map.get("APCA_API_SECRET_KEY", "")
    return key, secret


def _default_news_fetcher(
    symbol: str,
    *,
    limit: int = 5,
    timeout_seconds: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Best-effort read-only headline fetch via Alpaca NewsClient then yfinance fallback.

    The Alpaca call is hard-bounded by ``timeout_seconds`` (default: config read timeout, max 5s)
    so a stalled TLS handshake can never block the scheduler cycle.
    """
    sym = symbol.upper().strip()
    items: List[Dict[str, Any]] = []
    now_utc = datetime.now(timezone.utc)

    try:
        _cfg_read = float(getattr(config, "ALPACA_DATA_READ_TIMEOUT", 5.0))
    except Exception:
        _cfg_read = 5.0
    read_t = float(timeout_seconds) if timeout_seconds is not None else min(5.0, max(1.0, _cfg_read))
    try:
        _cfg_conn = float(getattr(config, "ALPACA_DATA_CONNECT_TIMEOUT", 3.5))
    except Exception:
        _cfg_conn = 3.5
    connect_t = min(read_t, max(0.5, _cfg_conn))

    # 1. Try Alpaca NewsClient if credentials are configured
    try:
        from alpaca.data.historical import NewsClient
        from alpaca.data.requests import NewsRequest

        api_key, secret_key = _resolve_alpaca_news_credentials()
        if api_key and secret_key:
            client = NewsClient(api_key=api_key, secret_key=secret_key)
            if hasattr(client, "_retry"):
                try:
                    client._retry = 1
                except Exception:
                    pass
            sess = getattr(client, "_session", None)
            if sess is not None and hasattr(sess, "request"):
                _orig_request = sess.request

                def _bounded_request(*a: Any, _orig=_orig_request, **kw: Any) -> Any:
                    kw.setdefault("timeout", (connect_t, read_t))
                    return _orig(*a, **kw)

                try:
                    sess.request = _bounded_request
                except Exception:
                    pass

            box: Dict[str, Any] = {}

            def _call() -> None:
                try:
                    box["news"] = client.get_news(NewsRequest(symbols=sym, limit=limit, sort="desc"))
                except Exception as call_exc:  # noqa: BLE001
                    box["err"] = call_exc

            worker = threading.Thread(target=_call, name=f"shadow-news-{sym}", daemon=True)
            worker.start()
            worker.join(timeout=read_t)
            if worker.is_alive():
                logger.debug("[SHADOW NEWS] Alpaca news timed out after %.1fs for %s", read_t, sym)
            elif "err" in box:
                raise box["err"]
            elif "news" in box:
                news_set = box["news"]
                raw_list = getattr(news_set, "data", {}).get("news", []) if hasattr(news_set, "data") else getattr(news_set, "news", [])
                for n in list(raw_list)[:limit]:
                    headline = str(getattr(n, "headline", "") or "")
                    ts_raw = getattr(n, "created_at", None) or getattr(n, "updated_at", None)
                    age_min: Optional[float] = None
                    ts_iso = ""
                    if ts_raw is not None:
                        ts_dt = ts_raw if ts_raw.tzinfo else ts_raw.replace(tzinfo=timezone.utc)
                        ts_iso = ts_dt.astimezone(timezone.utc).isoformat()
                        age_min = round(max(0.0, (now_utc - ts_dt.astimezone(timezone.utc)).total_seconds() / 60.0), 1)
                    matched = match_shock_keywords(headline)
                    items.append({
                        "source": f"alpaca:{getattr(n, 'source', 'news')}",
                        "timestamp_utc": ts_iso,
                        "age_minutes": age_min,
                        "headline": headline,
                        "matched_keywords": matched,
                    })
                if items:
                    return items
    except Exception as exc:
        logger.debug("[SHADOW NEWS] Alpaca news unavailable for %s: %s", sym, exc)

    # 2. Fallback to yfinance Ticker.news
    try:
        import yfinance as yf

        raw_yf = getattr(yf.Ticker(sym), "news", None) or []
        for entry in list(raw_yf)[:limit]:
            content = entry.get("content", {}) if isinstance(entry.get("content"), dict) else {}
            headline = str(content.get("title") or entry.get("title") or "")
            if not headline:
                continue
            prov = content.get("provider", {}) if isinstance(content.get("provider"), dict) else {}
            source = str(prov.get("displayName") or entry.get("publisher") or "yfinance")
            pub_str = content.get("pubDate")
            pub_ts = entry.get("providerPublishTime")
            ts_iso = ""
            age_min = None
            if pub_str:
                try:
                    dt_parsed = datetime.fromisoformat(str(pub_str).replace("Z", "+00:00")).astimezone(timezone.utc)
                    ts_iso = dt_parsed.isoformat()
                    age_min = round(max(0.0, (now_utc - dt_parsed).total_seconds() / 60.0), 1)
                except Exception:
                    ts_iso = str(pub_str)
            elif pub_ts:
                dt_parsed = datetime.fromtimestamp(float(pub_ts), tz=timezone.utc)
                ts_iso = dt_parsed.isoformat()
                age_min = round(max(0.0, (now_utc - dt_parsed).total_seconds() / 60.0), 1)
            matched = match_shock_keywords(headline)
            items.append({
                "source": f"yfinance:{source}",
                "timestamp_utc": ts_iso,
                "age_minutes": age_min,
                "headline": headline,
                "matched_keywords": matched,
            })
    except Exception as exc:
        logger.debug("[SHADOW NEWS] yfinance news unavailable for %s: %s", sym, exc)

    return items


def evaluate_event_and_news_context(
    symbol: str,
    *,
    now_et: Optional[datetime] = None,
    news_fetcher: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Layer 3: Summarize scheduled macro/earnings events and word-boundary news headlines."""
    sym = symbol.upper().strip()
    ref_et = now_et or now_eastern()
    evt = evaluate_event(ref_et)
    affected = getattr(evt, "affected_symbols", None) or set()
    evt_affects = bool(evt.tag) and (len(affected) == 0 or sym in {str(s).upper() for s in affected})

    days_to_earnings: Optional[int] = None
    cal = getattr(config, "EARNINGS_CALENDAR", {}) or {}
    if sym in cal:
        try:
            e_dt = datetime.strptime(str(cal[sym]), "%Y-%m-%d").date()
            days_to_earnings = (e_dt - ref_et.date()).days
        except Exception:
            days_to_earnings = None

    fetcher = news_fetcher or _default_news_fetcher
    try:
        raw_headlines = list(fetcher(sym) or [])
    except Exception:
        raw_headlines = []

    normalized_headlines: List[Dict[str, Any]] = []
    has_shock_kw = False
    for h in raw_headlines:
        title = str(h.get("headline", "") or "")
        if "matched_keywords" in h and h["matched_keywords"] is not None:
            kws = list(h["matched_keywords"])
        else:
            kws = match_shock_keywords(title)
        if kws:
            has_shock_kw = True
        normalized_headlines.append({
            "source": str(h.get("source", "unknown")),
            "timestamp_utc": str(h.get("timestamp_utc", "")),
            "age_minutes": h.get("age_minutes"),
            "headline": title,
            "matched_keywords": kws,
        })

    return {
        "event_tag": evt.tag,
        "event_affects_symbol": evt_affects,
        "days_to_earnings": days_to_earnings,
        "headline_count": len(normalized_headlines),
        "has_shock_keyword": has_shock_kw,
        "headlines": normalized_headlines,
    }


def _classify_shadow_recommendation(
    shock: Dict[str, Any],
    giveback: Dict[str, Any],
    event_news: Dict[str, Any],
) -> str:
    """Never emit a tighten/exit recommendation from news headlines alone or stale open-session bars."""
    if shock["shock_state"] == "STALE_DATA" or not shock.get("shock_data_fresh", True):
        return "STALE_DATA_NO_ACTION"
    if shock["shock_state"] in ("MARKET_SHOCK", "SECTOR_STRESS", "STOCK_IDIOSYNCRATIC_DROP") and shock.get("shock_data_fresh", True):
        return "SHADOW_SHOCK_TIGHTEN"
    if (
        (giveback["early_be_100r_stop"] is not None or giveback["early_be_075r_stop"] is not None)
        and (
            giveback["giveback_from_peak_r"] >= 0.30
            or (
                giveback["current_stop"] is not None
                and giveback["early_be_100r_stop"] is not None
                and giveback["early_be_100r_stop"] > giveback["current_stop"]
            )
        )
    ):
        return "SHADOW_TIGHTEN_TO_BE"
    if event_news["has_shock_keyword"] or event_news["event_affects_symbol"]:
        return "HEADLINE_ONLY_NO_ACTION"
    return "HOLD_EXISTING_GTC"


def compute_recommended_tightened_stop(
    *,
    current_price: float,
    current_stop: Optional[float],
    mfe_r: float,
    early_be_075r_stop: Optional[float],
    early_be_100r_stop: Optional[float],
    mfe_atr_trail_stop: Optional[float],
    shock_tightened_stop: Optional[float],
    shock_state: str,
    shock_data_fresh: bool,
) -> tuple[Optional[float], Optional[str]]:
    """
    Compute the highest valid one-way upward stop tightening candidate for a long position.

    Safety invariants:
    - Requires an existing valid resting stop (`current_stop > 0`).
    - Strictly upward only: `new_stop >= round(current_stop + 0.01, 2)` (never lowers a stop).
    - Strictly below current market price: `new_stop < current_price - 0.01`.
    - Shock-based tightening requires `shock_data_fresh is True` (stale data never tightens on shock).
    """
    if current_stop is None or not math.isfinite(float(current_stop)) or float(current_stop) <= 0.0:
        return None, None
    if not math.isfinite(float(current_price)) or float(current_price) <= 0.0:
        return None, None

    cur_stop = float(current_stop)
    cur_px = float(current_price)
    candidates: List[tuple[float, str]] = []

    if mfe_r >= 1.00:
        if early_be_100r_stop is not None:
            candidates.append((float(early_be_100r_stop), "EARLY_BE_100R"))
        if mfe_atr_trail_stop is not None:
            candidates.append((float(mfe_atr_trail_stop), "MFE_ATR_TRAIL"))
    elif mfe_r >= 0.75:
        if early_be_075r_stop is not None:
            candidates.append((float(early_be_075r_stop), "EARLY_BE_075R"))

    if (
        shock_data_fresh is True
        and shock_state in ("MARKET_SHOCK", "SECTOR_STRESS", "STOCK_IDIOSYNCRATIC_DROP")
        and shock_tightened_stop is not None
    ):
        candidates.append((float(shock_tightened_stop), f"SHOCK_TIGHTEN_{shock_state}"))

    min_allowed = round(cur_stop + 0.01, 2)
    best_stop: Optional[float] = None
    best_reason: Optional[str] = None
    for raw_cand, reason in candidates:
        if not math.isfinite(raw_cand):
            continue
        cand = round(raw_cand, 2)
        if cand < min_allowed or cand <= cur_stop:
            continue
        if cand >= cur_px - 0.01:
            continue
        if best_stop is None or cand > best_stop:
            best_stop = cand
            best_reason = reason

    return best_stop, best_reason


def _is_paper_swing_bridge_eligible_for_enforce(bridge: Any) -> bool:
    """Strict Paper-only + Swing-only guard before mutating any GTC stop order."""
    if bridge is None:
        return False
    if bool(getattr(config, "LIVE_TRADING", False)):
        return False
    if getattr(bridge, "dry_run", False) is True:
        return False
    if getattr(bridge, "is_paper", True) is False:
        return False
    mode_val = getattr(bridge, "mode", "swing")
    if isinstance(mode_val, str) and mode_val.strip().lower() != "swing":
        return False
    return callable(getattr(bridge, "replace_stop", None))


class SwingProtectionShadowMonitor:
    """3-layer protection monitor for open Swing holdings (observe-only by default; Paper-only one-way tighten when enforce=True)."""

    tradable: bool = False
    enforce: bool = False

    def __init__(
        self,
        telemetry_path: Optional[Path] = None,
        risk_store_path: Optional[Path] = None,
        news_fetcher: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
    ) -> None:
        self.telemetry_path = Path(telemetry_path or DEFAULT_SHADOW_LOG)
        self.risk_store_path = risk_store_path
        self.news_fetcher = news_fetcher
        self._shock_tightened_keys: set[tuple[str, str]] = set()

    def evaluate_positions(
        self,
        positions: Sequence[Dict[str, Any]],
        frames: Dict[str, Optional[pd.DataFrame]],
        working_orders: Optional[Sequence[Dict[str, Any]]] = None,
        *,
        now_et: Optional[datetime] = None,
        write_log: bool = True,
        intraday_frames: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
        live_quotes: Optional[Dict[str, Any]] = None,
        is_market_open: bool = False,
        max_quote_age_seconds: Optional[float] = None,
        future_tolerance_seconds: Optional[float] = None,
        max_quote_spread_pct: Optional[float] = None,
        bridge: Any = None,
        enforce: bool = False,
    ) -> List[SwingProtectionSnapshot]:
        """Evaluate all open Swing positions across 3 protection layers; optionally tighten GTC stop upward in Paper."""
        risk_store = load_risk_store(self.risk_store_path)
        orders_by_sym: Dict[str, List[Dict[str, Any]]] = {}
        for o in (working_orders or []):
            sym = str(o.get("symbol", "")).upper().strip()
            if sym and str(o.get("side", o.get("action", ""))).upper() == "SELL":
                orders_by_sym.setdefault(sym, []).append(o)

        ref_et = now_et or now_eastern()
        now_iso = datetime.now(timezone.utc).isoformat()
        snapshots: List[SwingProtectionSnapshot] = []
        intra_map = intraday_frames or {}
        can_enforce = bool(enforce) and _is_paper_swing_bridge_eligible_for_enforce(bridge)

        for p in positions:
            sym = str(p.get("symbol", "")).upper().strip()
            if not sym:
                continue
            shares = float(p.get("qty", 0.0) or 0.0)
            basis = risk_store.get(sym)
            entry_px = float(p.get("avg_entry_price", 0.0) or 0.0)
            if entry_px <= 0.0 and basis is not None and basis.entry_price > 0.0:
                entry_px = float(basis.entry_price)
            cur_px = float(p.get("current_price", 0.0) or 0.0)
            if shares <= 0.0 or entry_px <= 0.0:
                continue

            pos_key = (
                sym,
                str(
                    p.get("entry_timestamp_utc")
                    or (basis.entry_timestamp_utc if basis else None)
                    or round(entry_px, 4)
                ),
            )

            cur_stop: Optional[float] = None
            cur_tp: Optional[float] = None
            for wo in orders_by_sym.get(sym, []):
                otype = str(wo.get("order_type", "")).upper()
                if "STOP" in otype and wo.get("stop_price") is not None:
                    val = float(wo["stop_price"])
                    cur_stop = max(cur_stop, val) if cur_stop is not None else val
                elif "LMT" in otype or "LIMIT" in otype:
                    if wo.get("limit_price") is not None:
                        val = float(wo["limit_price"])
                        cur_tp = min(cur_tp, val) if cur_tp is not None else val

            # Do NOT inject p["current_price"] into live_quotes: only verified live quotes
            # supplied in live_quotes count as fresh market data during open market hours.
            shock = evaluate_market_sector_shock(
                sym,
                frames,
                as_of_date=ref_et,
                live_quotes=live_quotes,
                is_market_open=is_market_open,
                max_quote_age_seconds=max_quote_age_seconds,
                future_tolerance_seconds=future_tolerance_seconds,
                max_quote_spread_pct=max_quote_spread_pct,
            )
            verified_sym_px = shock.get("verified_live_prices", {}).get(sym)
            if is_market_open and verified_sym_px is not None and verified_sym_px > 0.0:
                cur_px = float(verified_sym_px)
            elif cur_px <= 0.0:
                sym_df = _normalize_df(frames.get(sym))
                if sym_df is not None and not sym_df.empty:
                    last_close = _finite_pos_float(sym_df["Close"].iloc[-1])
                    if last_close is not None:
                        cur_px = last_close
            if cur_px <= 0.0:
                continue

            giveback = evaluate_profit_giveback(
                sym,
                entry_px,
                cur_px,
                cur_stop,
                cur_tp,
                frames.get(sym),
                shock_state=shock["shock_state"],
                risk_basis=basis,
                intraday_df=intra_map.get(sym),
                entry_timestamp_utc=p.get("entry_timestamp_utc"),
                ref_et=ref_et,
                shock_already_latched=(pos_key in self._shock_tightened_keys),
            )
            evt_news = evaluate_event_and_news_context(
                sym,
                now_et=ref_et,
                news_fetcher=self.news_fetcher,
            )
            rec = _classify_shadow_recommendation(shock, giveback, evt_news)
            recommended_stop, rec_reason = compute_recommended_tightened_stop(
                current_price=cur_px,
                current_stop=giveback["current_stop"],
                mfe_r=giveback["mfe_r"],
                early_be_075r_stop=giveback["early_be_075r_stop"],
                early_be_100r_stop=giveback["early_be_100r_stop"],
                mfe_atr_trail_stop=giveback["mfe_atr_trail_stop"],
                shock_tightened_stop=giveback["shock_tightened_stop"],
                shock_state=shock["shock_state"],
                shock_data_fresh=bool(shock["shock_data_fresh"]),
            )

            enforced_stop: Optional[float] = None
            enforce_reason: Optional[str] = rec_reason if can_enforce and recommended_stop is not None else None
            enforce_order_id: Optional[str] = None
            has_live_sym_px = (verified_sym_px is not None and float(verified_sym_px) > 0.0) if is_market_open else True
            if can_enforce and recommended_stop is not None and has_live_sym_px:
                try:
                    replaced_id = bridge.replace_stop(symbol=sym, new_stop_price=recommended_stop)
                    if replaced_id:
                        enforced_stop = recommended_stop
                        enforce_order_id = str(replaced_id)
                        logger.info(
                            "[C11 ENFORCE] %s: tightened GTC stop %.2f -> %.2f (reason=%s, MFE=%+.2fR, shock=%s, order_id=%s)",
                            sym,
                            float(giveback["current_stop"]),
                            enforced_stop,
                            rec_reason,
                            giveback["mfe_r"],
                            shock["shock_state"],
                            enforce_order_id,
                        )
                        if rec_reason and rec_reason.startswith("SHOCK_TIGHTEN_"):
                            self._shock_tightened_keys.add(pos_key)
                            try:
                                basis_matches = (
                                    basis is not None
                                    and (
                                        float(getattr(basis, "entry_price", 0.0) or 0.0) <= 0.0
                                        or abs(float(basis.entry_price) - float(entry_px)) / max(float(entry_px), 0.01) <= 0.02
                                    )
                                )
                                if basis_matches and basis is not None:
                                    updated_basis = PositionRiskBasis(
                                        symbol=basis.symbol,
                                        entry_price=basis.entry_price,
                                        initial_stop_price=basis.initial_stop_price,
                                        initial_risk_per_share=basis.initial_risk_per_share,
                                        initial_total_risk=basis.initial_total_risk,
                                        shares=basis.shares,
                                        entry_timestamp_utc=basis.entry_timestamp_utc,
                                        basis_source=basis.basis_source,
                                        initial_r_available=basis.initial_r_available,
                                        safety_eligible=basis.safety_eligible,
                                        r_multiple_eligible=basis.r_multiple_eligible,
                                        shock_tightened=True,
                                        shock_tightened_at_utc=now_iso,
                                        shock_tightened_stop=enforced_stop,
                                        shock_tightened_state=shock["shock_state"],
                                    )
                                else:
                                    updated_basis = reconstruct_risk_basis_from_broker(
                                        symbol=sym,
                                        avg_entry_price=entry_px,
                                        current_stop_price=float(giveback["current_stop"]),
                                        shares=int(round(shares)),
                                        entry_timestamp_utc=p.get("entry_timestamp_utc"),
                                    )
                                    updated_basis.shock_tightened = True
                                    updated_basis.shock_tightened_at_utc = now_iso
                                    updated_basis.shock_tightened_stop = enforced_stop
                                    updated_basis.shock_tightened_state = shock["shock_state"]
                                save_risk_basis(updated_basis, path=self.risk_store_path)
                            except Exception as latch_exc:
                                logger.warning("[C11 ENFORCE] %s: failed persisting shock latch: %s", sym, latch_exc)
                    else:
                        enforce_reason = f"{rec_reason}_NO_REPLACE_RESULT"
                        logger.warning(
                            "[C11 ENFORCE] %s: replace_stop(%.2f) returned None (reason=%s)",
                            sym, recommended_stop, rec_reason,
                        )
                except Exception as exc:
                    enforce_reason = f"{rec_reason}_ERROR"
                    logger.warning("[C11 ENFORCE] %s: replace_stop failed: %s", sym, exc)

            snap = SwingProtectionSnapshot(
                timestamp_utc=now_iso,
                symbol=sym,
                shares=shares,
                entry_price=round(entry_px, 6),
                current_price=round(cur_px, 4),
                sector_etf=shock["sector_etf"],
                bar_date=shock["bar_date"],
                data_age_days=shock["data_age_days"],
                spy_ret_1d_pct=shock["spy_ret_1d_pct"],
                spy_ret_5d_pct=shock["spy_ret_5d_pct"],
                qqq_ret_1d_pct=shock["qqq_ret_1d_pct"],
                qqq_ret_5d_pct=shock["qqq_ret_5d_pct"],
                sector_ret_1d_pct=shock["sector_ret_1d_pct"],
                sector_ret_5d_pct=shock["sector_ret_5d_pct"],
                stock_ret_1d_pct=shock["stock_ret_1d_pct"],
                stock_ret_5d_pct=shock["stock_ret_5d_pct"],
                shock_state=shock["shock_state"],
                shock_flags=shock["shock_flags"],
                current_stop=giveback["current_stop"],
                current_tp=giveback["current_tp"],
                high_water_mark=giveback["high_water_mark"],
                mfe_pct=giveback["mfe_pct"],
                mfe_r=giveback["mfe_r"],
                current_pnl_pct=giveback["current_pnl_pct"],
                current_r=giveback["current_r"],
                giveback_from_peak_pct=giveback["giveback_from_peak_pct"],
                giveback_from_peak_r=giveback["giveback_from_peak_r"],
                prod_ratchet_active=giveback["prod_ratchet_active"],
                early_be_075r_stop=giveback["early_be_075r_stop"],
                early_be_100r_stop=giveback["early_be_100r_stop"],
                mfe_atr_trail_stop=giveback["mfe_atr_trail_stop"],
                shock_tightened_stop=giveback["shock_tightened_stop"],
                event_tag=evt_news["event_tag"],
                event_affects_symbol=evt_news["event_affects_symbol"],
                days_to_earnings=evt_news["days_to_earnings"],
                headline_count=evt_news["headline_count"],
                has_shock_keyword=evt_news["has_shock_keyword"],
                headlines=evt_news["headlines"],
                shadow_recommendation=rec,
                tradable=bool(can_enforce),
                enforce=bool(can_enforce),
                provenance="PAPER_ENFORCED_ONE_WAY_TIGHTEN" if can_enforce else "OBSERVE_ONLY_SHADOW",
                high_water_mark_date=giveback["high_water_mark_date"],
                shock_data_fresh=shock["shock_data_fresh"],
                market_session_open=shock["market_session_open"],
                hwm_verified=giveback["hwm_verified"],
                hwm_status=giveback["hwm_status"],
                hwm_uncertainty_reason=giveback["hwm_uncertainty_reason"],
                quote_sources=shock.get("quote_sources") or None,
                quote_timestamps_utc=shock.get("quote_timestamps_utc") or None,
                quote_ages_seconds=shock.get("quote_ages_seconds") or None,
                stale_quote_reasons=shock.get("stale_quote_reasons") or None,
                recommended_tightened_stop=recommended_stop,
                enforced_stop=enforced_stop,
                enforce_reason=enforce_reason,
                enforce_order_id=enforce_order_id,
            )
            snapshots.append(snap)

        if write_log and snapshots:
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.telemetry_path, "a", encoding="utf-8") as f:
                for snap in snapshots:
                    f.write(json.dumps(snap.to_dict(), default=str) + "\n")

        return snapshots


def run_swing_protection_shadow_cycle(
    bridge: Any,
    *,
    is_market_open: bool = True,
    telemetry_path: Optional[Path] = None,
    risk_store_path: Optional[Path] = None,
    now_et: Optional[datetime] = None,
    write_log: bool = True,
    stop_event: Optional[threading.Event] = None,
    max_quote_age_seconds: Optional[float] = None,
    enforce: Optional[bool] = None,
) -> List[SwingProtectionSnapshot]:
    """Swing scheduler 3-layer protection hook (observe-only unless SWING_PROTECTION_ENFORCE on Paper Swing)."""
    if not bool(getattr(config, "ENABLE_SWING_PROTECTION_SHADOW", True)):
        return []
    if stop_event is not None and stop_event.is_set():
        return []
    if getattr(bridge, "is_connected", True) is False:
        return []
    if enforce is None:
        from unittest.mock import Mock
        resolved_enforce = (
            bool(getattr(config, "SWING_PROTECTION_ENFORCE", False))
            and bridge is not None
            and not isinstance(bridge, Mock)
            and _is_paper_swing_bridge_eligible_for_enforce(bridge)
        )
    else:
        resolved_enforce = bool(enforce) and _is_paper_swing_bridge_eligible_for_enforce(bridge)
    try:
        positions = list(bridge.positions_plain() or []) if hasattr(bridge, "positions_plain") else []
        if not positions:
            return []
        if stop_event is not None and stop_event.is_set():
            return []
        working_orders = list(bridge.working_orders_plain() or []) if hasattr(bridge, "working_orders_plain") else []

        needed_daily = {"SPY", "QQQ"}
        held_syms: List[str] = []
        for p in positions:
            sym = str(p.get("symbol", "")).upper().strip()
            if sym:
                held_syms.append(sym)
                needed_daily.add(sym)
                needed_daily.add(SECTOR_ETF_MAP.get(sym, "SPY"))

        frames: Dict[str, Optional[pd.DataFrame]] = {}
        intraday_frames: Dict[str, Optional[pd.DataFrame]] = {}
        live_quotes: Dict[str, Any] = {}

        try:
            import yfinance as yf
        except Exception:
            yf = None  # type: ignore[assignment]

        get_quote_fn = getattr(bridge, "get_quote", None)
        has_get_quote = callable(get_quote_fn)

        for sym in sorted(needed_daily):
            if stop_event is not None and stop_event.is_set():
                return []
            if yf is not None:
                try:
                    frames[sym] = yf.Ticker(sym).history(period="60d", interval="1d", auto_adjust=True)
                except Exception:
                    frames[sym] = None
            if is_market_open:
                # Never call bridge.get_price() here: it can fall back to historical daily closes.
                # Always inspect bridge.get_quote() with source/is_realtime/timestamp validation.
                if has_get_quote:
                    try:
                        live_quotes[sym] = get_quote_fn(sym)
                    except Exception:
                        live_quotes[sym] = None
                else:
                    live_quotes[sym] = None

        if yf is not None:
            for sym in sorted(set(held_syms)):
                if stop_event is not None and stop_event.is_set():
                    return []
                try:
                    intraday_frames[sym] = yf.Ticker(sym).history(period="10d", interval="5m", auto_adjust=True)
                except Exception:
                    intraday_frames[sym] = None

        if stop_event is not None and stop_event.is_set():
            return []

        mon = SwingProtectionShadowMonitor(
            telemetry_path=telemetry_path,
            risk_store_path=risk_store_path,
        )
        snaps = mon.evaluate_positions(
            positions,
            frames,
            working_orders,
            now_et=now_et,
            write_log=write_log,
            intraday_frames=intraday_frames,
            live_quotes=live_quotes,
            is_market_open=is_market_open,
            max_quote_age_seconds=max_quote_age_seconds,
            bridge=bridge if resolved_enforce else None,
            enforce=resolved_enforce,
        )
        for s in snaps:
            logger.info(
                "[SHADOW PROTECTION] %s | shock=%s fresh=%s | MFE=%+.2fR (%s, hwm=%s) | cur=%+.2fR | rec=%s | tradable=%s | enforced_stop=%s",
                s.symbol,
                s.shock_state,
                s.shock_data_fresh,
                s.mfe_r,
                s.high_water_mark_date or "n/a",
                s.hwm_status,
                s.current_r,
                s.shadow_recommendation,
                s.tradable,
                s.enforced_stop,
            )
        return snaps
    except Exception as exc:
        logger.warning("[SHADOW PROTECTION] Cycle telemetry failed (fail-open): %s", exc)
        return []


class SwingShadowAsyncDispatcher:
    """Non-blocking single-flight background dispatcher for swing protection shadow cycles."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_thread: Optional[threading.Thread] = None

    def is_running(self) -> bool:
        with self._lock:
            return self._active_thread is not None and self._active_thread.is_alive()

    def wait(self, timeout: Optional[float] = None) -> bool:
        with self._lock:
            t = self._active_thread
        if t is None:
            return True
        t.join(timeout=timeout)
        return not t.is_alive()

    def dispatch(
        self,
        bridge: Any,
        *,
        cycle: int = 0,
        is_market_open: bool = True,
        stop_event: Optional[threading.Event] = None,
        telemetry_path: Optional[Path] = None,
        risk_store_path: Optional[Path] = None,
        cycle_fn: Optional[Callable[..., List[SwingProtectionSnapshot]]] = None,
    ) -> Optional[threading.Thread]:
        if not bool(getattr(config, "ENABLE_SWING_PROTECTION_SHADOW", True)):
            return None
        if stop_event is not None and stop_event.is_set():
            return None
        with self._lock:
            if self._active_thread is not None and self._active_thread.is_alive():
                logger.warning(
                    "[SHADOW PROTECTION] Previous background shadow cycle still running; "
                    "skipping cycle #%d to keep scheduler non-blocking.",
                    cycle,
                )
                return None

            runner_fn = cycle_fn or run_swing_protection_shadow_cycle
            out_log = Path(telemetry_path or DEFAULT_SHADOW_LOG)

            def _worker() -> None:
                try:
                    if stop_event is not None and stop_event.is_set():
                        return
                    kwargs: Dict[str, Any] = {"is_market_open": is_market_open}
                    if telemetry_path is not None:
                        kwargs["telemetry_path"] = telemetry_path
                    if risk_store_path is not None:
                        kwargs["risk_store_path"] = risk_store_path
                    try:
                        import inspect
                        params = inspect.signature(runner_fn).parameters
                        accepts_var_kw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                        )
                        if stop_event is not None and (accepts_var_kw or "stop_event" in params):
                            kwargs["stop_event"] = stop_event
                    except Exception:
                        pass
                    snaps = runner_fn(bridge, **kwargs)
                    if snaps:
                        enforced_cnt = sum(1 for s in snaps if getattr(s, "enforced_stop", None) is not None)
                        mode_tag = "enforced" if any(getattr(s, "enforce", False) for s in snaps) else "observe-only"
                        logger.info(
                            "[SHADOW PROTECTION] Background cycle #%d logged %d %s snapshot(s) (enforced_stops=%d) -> %s",
                            cycle,
                            len(snaps),
                            mode_tag,
                            enforced_cnt,
                            out_log,
                        )
                except Exception as exc:
                    logger.warning("[SHADOW PROTECTION] Non-blocking background telemetry error: %s", exc)

            t = threading.Thread(
                target=_worker,
                name=f"swing-protection-shadow-{cycle}",
                daemon=True,
            )
            self._active_thread = t
            t.start()
            return t
