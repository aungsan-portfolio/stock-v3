"""
chart_data.py - 100% READ-ONLY market candle, indicator, watchlist, and Bot-Overlay
data provider for the Wave 4 Command Center CHARTS Multi-Chart Terminal.

Strictly read-only:
  * Never imports broker execution modules (alpaca_bridge / ibkr_bridge / order_manager).
  * Never places, modifies, cancels, or flattens orders.
  * Pulls US Stocks/ETFs watchlists directly from config.py + C15/C16 rotation modules.
  * Overlays live Daytrade/Swing positions (Entry/Stop/TP/Trail) and closed trade markers
    strictly from local read-only state/journal files via copilot_state.py.

Key invariants (post-review hardening):
  * Separate OHLCV cache (15s-300s TTL) and Bot-Overlay cache (5s TTL) so position/trade
    changes appear within seconds even on 1D charts.
  * Single-flight coalescing on OHLCV misses + serialized batch `yf.download(..., threads=False)`
    with 429 retry/backoff and stale-cache fallback.
  * Intraday % change computed against prior America/New_York session close BEFORE slicing
    to `limit` (fixes 1m 240-bar window change% distortion).
  * Intraday markers floor-snapped strictly to the last bar with `candle_epoch <= fill_epoch`
    within the visible chart window (never snapped forward onto a future candle).
"""
from __future__ import annotations

import bisect
import copy
import logging
import math
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import copilot_state as cs

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
_NY_TZ = ZoneInfo("America/New_York")

_SYMBOL_RE = re.compile(r"^(\^VIX|[A-Z][A-Z0-9.\-]{0,9})$")

# Supported timeframes -> (yfinance_period, yfinance_interval, cache_ttl_s, is_intraday, bar_seconds)
TIMEFRAME_SPECS: Dict[str, Tuple[str, str, float, bool, int]] = {
    "1m": ("5d", "1m", 15.0, True, 60),
    "5m": ("15d", "5m", 15.0, True, 300),
    "15m": ("30d", "15m", 30.0, True, 900),
    "1h": ("90d", "60m", 60.0, True, 3600),
    "1D": ("2y", "1d", 300.0, False, 86400),
}

_SECTOR_LABELS: Dict[str, str] = {
    "TECH_CHIP": "Tech / Chips",
    "HEALTHCARE": "Healthcare",
    "POWER_GRID": "Power & Grid",
    "FINANCIALS": "Financials",
    "ENERGY": "Energy",
    "RETAIL": "Retail",
    "INDUSTRIAL": "Industrials",
    "VALUE_INDEX": "Broad / Index",
    "MACRO": "Macro / Index",
    "OTHER": "Other",
}

# Separate OHLCV and Bot-Overlay caches
_OHLCV_CACHE_LOCK = threading.Lock()
_OHLCV_CACHE: Dict[Tuple[str, str, int], Tuple[float, Dict[str, Any]]] = {}
_CACHE_MAX_ENTRIES = 240

_OVERLAY_CACHE_LOCK = threading.Lock()
_OVERLAY_CACHE: Dict[Tuple[str, str, Any, Any, bool], Tuple[float, Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]]] = {}
_OVERLAY_TTL_S = 5.0
_OVERLAY_CACHE_MAX = 240

# Single-flight dedupe + serialized yfinance fetch lock (yfinance is not thread-safe)
_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_EVENTS: Dict[Tuple[str, str, int], threading.Event] = {}
_YF_FETCH_LOCK = threading.Lock()

_RETRY_BACKOFFS: Tuple[float, ...] = (0.4, 0.8)
_MAX_BATCH_SYMBOLS = 20


def normalize_chart_symbol(raw: Any) -> Optional[str]:
    sym = str(raw or "").strip().upper().lstrip("$")
    if sym == "VIX":
        sym = "^VIX"
    return sym if _SYMBOL_RE.match(sym) else None


def normalize_timeframe(raw: Any) -> str:
    tf = str(raw or "5m").strip()
    if tf.lower() == "1d":
        return "1D"
    return tf if tf in TIMEFRAME_SPECS else "5m"


def clear_candle_cache() -> None:
    with _OHLCV_CACHE_LOCK:
        _OHLCV_CACHE.clear()
    with _OVERLAY_CACHE_LOCK:
        _OVERLAY_CACHE.clear()


def clear_overlay_cache() -> None:
    with _OVERLAY_CACHE_LOCK:
        _OVERLAY_CACHE.clear()


def _sector_for(symbol: str) -> Tuple[str, str]:
    sym = symbol.upper()
    if sym in ("SPY", "QQQ", "SOXX", "IWM", "VTI", "^VIX"):
        return "MACRO", _SECTOR_LABELS["MACRO"]
    try:
        from strategies.sector_rotation_daytrade import get_symbol_sector
        code = get_symbol_sector(sym)
        if code and code != "OTHER":
            return code, _SECTOR_LABELS.get(code, code.title())
    except Exception:
        pass
    try:
        from strategies.sector_rotation_swing import get_swing_sector
        code = get_swing_sector(sym)
        if code and code != "OTHER":
            return code, _SECTOR_LABELS.get(code, code.title())
    except Exception:
        pass
    return "OTHER", "Other"


def _live_positions_only(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Only treat fresh live-snapshot positions as active OPEN chart overlays (ignore historical risk-store fallback)."""
    return [
        p for p in (rows or [])
        if p.get("symbol") and "live_positions_" in str(p.get("source") or "")
    ]


def get_bot_watchlists(base: Path = BASE_DIR) -> Dict[str, Any]:
    """Return US Stocks Daytrade + Swing effective watchlists, sector tags, and presets."""
    import config

    base_dt = list(getattr(config, "DAYTRADE_WATCHLIST", []) or [])
    base_sw = list(getattr(config, "WATCHLIST", []) or [])

    try:
        from strategies.sector_rotation_daytrade import get_effective_daytrade_watchlist
        dt_list = list(get_effective_daytrade_watchlist(base_dt))
    except Exception:
        dt_list = list(base_dt)

    try:
        from strategies.sector_rotation_swing import get_effective_swing_watchlist
        sw_list = list(get_effective_swing_watchlist(base_sw))
    except Exception:
        sw_list = list(base_sw)

    dt_additions = {str(s).upper() for s in (getattr(config, "DAYTRADE_ROTATION_ADDITIONS", []) or [])}
    sw_additions = {str(s).upper() for s in (getattr(config, "SWING_ROTATION_ADDITIONS", []) or [])}
    all_rot_additions = dt_additions | sw_additions

    dt_set = {s.upper() for s in dt_list}
    sw_set = {s.upper() for s in sw_list}

    ordered: List[str] = []
    seen = set()
    for s in dt_list + sw_list + ["SOXX", "^VIX"]:
        u = str(s).upper().strip()
        if u and u not in seen:
            seen.add(u)
            ordered.append(u)

    dt_pos = _live_positions_only(cs.load_daytrade_positions(base))
    sw_pos = _live_positions_only(cs.load_swing_positions(base))
    open_dt = [str(p["symbol"]).upper() for p in dt_pos]
    open_sw = [str(p["symbol"]).upper() for p in sw_pos]
    open_all = list(dict.fromkeys(open_dt + open_sw))

    recent_traded: List[str] = []
    recent_swing: List[str] = []
    try:
        lanes = cs.get_lane_data(base)
        dt_trades = sorted(lanes["trades"]["daytrade_operational"], key=lambda t: t.timestamp, reverse=True)
        for t in dt_trades[:40]:
            sym = str(t.symbol).upper()
            if sym and sym != "?" and sym not in recent_traded:
                recent_traded.append(sym)
            if len(recent_traded) >= 12:
                break
        sw_trades = sorted(lanes["trades"]["swing"], key=lambda t: t.timestamp, reverse=True)
        for t in sw_trades[:40]:
            sym = str(t.symbol).upper()
            if sym and sym != "?" and sym not in recent_swing:
                recent_swing.append(sym)
            if len(recent_swing) >= 12:
                break
    except Exception:
        pass

    items: List[Dict[str, Any]] = []
    for sym in ordered:
        sec_code, sec_label = _sector_for(sym)
        in_dt = sym in dt_set
        in_sw = sym in sw_set
        tag = "BOTH" if (in_dt and in_sw) else ("DT" if in_dt else ("SW" if in_sw else "MACRO"))
        items.append({
            "symbol": sym,
            "engine_tag": tag,
            "in_daytrade": in_dt,
            "in_swing": in_sw,
            "sector_code": sec_code,
            "sector": sec_label,
            "rotation_added": sym in all_rot_additions,
            "is_open": sym in open_all,
        })

    non_chip = [
        s for s in ("XLV", "XLF", "XLU", "XLE", "CEG", "VST", "ETN", "JPM", "WMT", "UNH", "IWM", "XOM", "GE", "COST", "LLY", "CVX")
        if s in seen
    ]
    chips = [
        s for s in ("NVDA", "AMD", "AVGO", "MU", "AAPL", "MSFT", "META", "TSLA", "PLTR", "AMZN", "GOOGL", "QQQ")
        if s in seen
    ]

    presets = [
        {
            "id": "recent",
            "label": "Recent Daytrade Trades",
            "label_mm": "မကြာသေးမီ Daytrade Trade များ",
            "symbols": (recent_traded[:9] if recent_traded else ["ETN", "XLV", "GE", "AAPL", "UBER", "WMT"]),
        },
        {
            "id": "recent_swing",
            "label": "Recent Swing Trades",
            "label_mm": "မကြာသေးမီ Swing Trade များ",
            "symbols": (recent_swing[:9] if recent_swing else ["CEG", "JPM", "XLF", "XLV", "UNH", "IWM", "ETN", "WMT"]),
        },
        {
            "id": "open",
            "label": f"Open Positions ({len(open_all)})",
            "label_mm": f"ဖွင့်ထားဆဲ Position များ ({len(open_all)})",
            "symbols": (open_all if open_all else (recent_traded[:4] or ["SPY", "QQQ", "ETN", "XLV"])),
        },
        {
            "id": "macro",
            "label": "Macro & Rotation",
            "label_mm": "ဈေးကွက်အဓိက & Rotation",
            "symbols": ["SPY", "QQQ", "SOXX", "^VIX", "XLV", "XLF", "XLU", "XLE", "IWM"],
        },
        {
            "id": "non_chip",
            "label": "Non-Chip Leaders",
            "label_mm": "Non-Chip ကဏ္ဍခေါင်းဆောင်များ",
            "symbols": non_chip,
        },
        {
            "id": "daytrade",
            "label": f"Daytrade Watchlist ({len(dt_list)})",
            "label_mm": f"Daytrade စာရင်း ({len(dt_list)})",
            "symbols": dt_list,
        },
        {
            "id": "swing",
            "label": f"Swing Watchlist ({len(sw_list)})",
            "label_mm": f"Swing စာရင်း ({len(sw_list)})",
            "symbols": sw_list,
        },
        {
            "id": "chips",
            "label": "Tech & Chips",
            "label_mm": "Tech & AI Chips",
            "symbols": chips,
        },
    ]

    return {
        "asOf": cs.utc_now_iso(),
        "read_only": True,
        "counts": {
            "total": len(items),
            "daytrade": len(dt_list),
            "swing": len(sw_list),
            "open_daytrade": len(open_dt),
            "open_swing": len(open_sw),
        },
        "daytrade_symbols": dt_list,
        "swing_symbols": sw_list,
        "open_symbols": open_all,
        "presets": presets,
        "items": items,
    }


# --------------------------------------------------------------------------- OHLCV Fetchers (Serialized + Batch + 429 Backoff)
def _to_yf_symbol(symbol: str) -> str:
    return symbol.replace(".", "-") if not symbol.startswith("^") else symbol


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    return ("429" in msg) or ("too many requests" in msg) or ("rate limit" in msg)


def _fetch_yf_ohlcv(symbol: str, tf: str) -> Tuple[Optional[pd.DataFrame], str]:
    """Fetch OHLCV for a single symbol via yfinance (serialized + 429 retry/backoff)."""
    import yfinance as yf

    period, interval, _, _, _ = TIMEFRAME_SPECS[tf]
    yf_sym = _to_yf_symbol(symbol)
    attempts = len(_RETRY_BACKOFFS) + 1
    for attempt in range(attempts):
        try:
            with _YF_FETCH_LOCK:
                df = yf.Ticker(yf_sym).history(period=period, interval=interval, auto_adjust=False)
            if df is not None and not df.empty:
                return df, f"yfinance ({interval})"
            return None, "unavailable"
        except Exception as exc:
            if _is_rate_limit_error(exc) and attempt < len(_RETRY_BACKOFFS):
                time.sleep(_RETRY_BACKOFFS[attempt])
                continue
            logger.debug("yfinance fetch failed for %s %s: %s", symbol, tf, exc)
            return None, "rate_limited" if _is_rate_limit_error(exc) else "unavailable"
    return None, "unavailable"


def _extract_ticker_frame(raw_df: pd.DataFrame, yf_sym: str, multi_request: bool) -> Optional[pd.DataFrame]:
    """Extract a clean single-ticker OHLCV DataFrame from yf.download output."""
    if raw_df is None or raw_df.empty:
        return None
    if isinstance(raw_df.columns, pd.MultiIndex):
        lvl0 = raw_df.columns.get_level_values(0)
        lvl1 = raw_df.columns.get_level_values(1)
        if yf_sym in lvl0:
            sub = raw_df[yf_sym].copy()
        elif yf_sym in lvl1:
            sub = raw_df.xs(yf_sym, axis=1, level=1).copy()
        elif not multi_request:
            sub = raw_df.copy()
            sub.columns = [c[0] for c in sub.columns]
        else:
            return None
    else:
        if multi_request:
            return None
        sub = raw_df.copy()

    if sub is None or sub.empty:
        return None
    if "Close" in sub.columns and sub["Close"].dropna().empty:
        return None
    return sub


def _fetch_yf_batch(symbols: List[str], tf: str) -> Dict[str, Tuple[Optional[pd.DataFrame], str]]:
    """Fetch up to 20 symbols in a single serialized yf.download(threads=False) call with 429 retry."""
    if not symbols:
        return {}
    if len(symbols) == 1:
        sym = symbols[0]
        return {sym: _fetch_yf_ohlcv(sym, tf)}

    import yfinance as yf

    period, interval, _, _, _ = TIMEFRAME_SPECS[tf]
    sym_to_yf = {s: _to_yf_symbol(s) for s in symbols}
    yf_syms = [sym_to_yf[s] for s in symbols]

    raw_df: Optional[pd.DataFrame] = None
    rate_limited = False
    for attempt in range(len(_RETRY_BACKOFFS) + 1):
        try:
            with _YF_FETCH_LOCK:
                raw_df = yf.download(
                    tickers=yf_syms,
                    period=period,
                    interval=interval,
                    group_by="ticker",
                    threads=False,
                    auto_adjust=False,
                    progress=False,
                )
            rate_limited = False
            break
        except Exception as exc:
            if _is_rate_limit_error(exc):
                rate_limited = True
                if attempt < len(_RETRY_BACKOFFS):
                    time.sleep(_RETRY_BACKOFFS[attempt])
                    continue
            logger.debug("yfinance batch download failed for %s (%s): %s", yf_syms, tf, exc)
            break

    out: Dict[str, Tuple[Optional[pd.DataFrame], str]] = {}
    missing: List[str] = []
    for sym in symbols:
        sub = _extract_ticker_frame(raw_df, sym_to_yf[sym], multi_request=True) if raw_df is not None else None
        if sub is not None and not sub.empty:
            out[sym] = (sub, f"yfinance batch ({interval})")
        else:
            missing.append(sym)

    # Single-symbol fallback ONLY when not rate-limited and only a small minority is missing
    if missing and not rate_limited and len(missing) <= max(2, len(symbols) // 2):
        for sym in missing:
            out[sym] = _fetch_yf_ohlcv(sym, tf)
    else:
        reason = "rate_limited" if rate_limited else "unavailable"
        for sym in missing:
            out[sym] = (None, reason)
    return out


# --------------------------------------------------------------------------- Indicators
def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss > 0, 100.0).where(avg_gain.notna())


def _compute_intraday_vwap(df: pd.DataFrame) -> pd.Series:
    """Session-reset VWAP grouped by America/New_York trading date."""
    try:
        idx = pd.to_datetime(df.index, utc=True).tz_convert(_NY_TZ)
        dates = idx.date
    except Exception:
        dates = pd.Series(range(len(df)), index=df.index) // max(1, len(df))
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].fillna(0.0).clip(lower=0.0)
    pv = tp * vol
    cum_pv = pv.groupby(dates).cumsum()
    cum_v = vol.groupby(dates).cumsum()
    return (cum_pv / cum_v.replace(0.0, np.nan)).where(cum_v > 0)


def _fmt_time(ts: pd.Timestamp, is_intraday: bool) -> Any:
    if is_intraday:
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return int(ts.timestamp())
    return ts.strftime("%Y-%m-%d")


def _clean_series(times: List[Any], values: pd.Series) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for t, v in zip(times, values.tolist()):
        if v is not None and isinstance(v, (int, float)) and math.isfinite(v):
            out.append({"time": t, "value": round(float(v), 4)})
    return out


# --------------------------------------------------------------------------- Bot Overlays (Independent 5s Cache + Strict Floor-Snap)
def _collect_bot_overlay(
    symbol: str,
    candle_times: List[Any],
    candle_epochs: List[int],
    is_intraday: bool,
    base: Path,
    bar_seconds: int = 300,
    use_cache: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Read live bot levels (Entry/Stop/TP/Trail) and historical closed trade replay markers."""
    first_t = candle_times[0] if candle_times else None
    last_t = candle_times[-1] if candle_times else None
    ov_key = (str(base), symbol, first_t, last_t, is_intraday)
    now = time.time()
    if use_cache:
        with _OVERLAY_CACHE_LOCK:
            hit = _OVERLAY_CACHE.get(ov_key)
            if hit and (now - hit[0]) < _OVERLAY_TTL_S:
                return copy.deepcopy(hit[1])

    levels: List[Dict[str, Any]] = []
    for loader, engine in ((cs.load_daytrade_positions, "daytrade"), (cs.load_swing_positions, "swing")):
        try:
            for p in _live_positions_only(loader(base)):
                if str(p.get("symbol") or "").upper() != symbol:
                    continue
                levels.append({
                    "engine": engine,
                    "account_id": p.get("account_id"),
                    "side": p.get("side") or "LONG",
                    "shares": p.get("shares"),
                    "entry": p.get("entry"),
                    "stop": p.get("stop"),
                    "tp": p.get("tp"),
                    "trail": p.get("trail"),
                    "unrealized_pnl": p.get("unrealized_pnl"),
                    "strategy": p.get("strategy"),
                    "stale": bool(p.get("stale_border")),
                })
        except Exception:
            pass

    markers: List[Dict[str, Any]] = []
    recent_trades: List[Dict[str, Any]] = []
    if not candle_times:
        res_empty = (levels, markers, recent_trades)
        if use_cache:
            with _OVERLAY_CACHE_LOCK:
                _OVERLAY_CACHE[ov_key] = (now, copy.deepcopy(res_empty))
        return res_empty

    min_ep = candle_epochs[0]
    max_ep = candle_epochs[-1]
    daily_time_set = set(candle_times) if not is_intraday else set()

    def _snap_time(iso_ts: str, et_date_hint: Optional[str] = None) -> Optional[Any]:
        try:
            dt = datetime.fromisoformat(str(iso_ts).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            ep = int(dt.timestamp())
        except Exception:
            if not is_intraday and et_date_hint and et_date_hint in daily_time_set:
                return et_date_hint
            return None

        if is_intraday:
            # Strict visible window + floor snap: last bar with candle_epoch <= fill_epoch
            if ep < min_ep or ep > max_ep + max(60, int(bar_seconds)):
                return None
            idx = bisect.bisect_right(candle_epochs, ep) - 1
            if idx < 0:
                return None
            return candle_times[idx]

        # Daily charts: align by America/New_York trading date (never UTC date)
        if et_date_hint and len(str(et_date_hint)) >= 10:
            day_str = str(et_date_hint)[:10]
            if day_str in daily_time_set:
                return day_str
        day_ny = dt.astimezone(_NY_TZ).strftime("%Y-%m-%d")
        return day_ny if day_ny in daily_time_set else None

    try:
        lanes = cs.get_lane_data(base)
        for lane_key in ("daytrade_operational", "swing"):
            for t in lanes["trades"].get(lane_key, []):
                if str(t.symbol).upper() != symbol:
                    continue
                pnl_val = round(float(t.pnl), 2)
                snapped = _snap_time(t.timestamp, et_date_hint=getattr(t, "et_date", None))
                recent_trades.append({
                    "engine": t.engine,
                    "ict_time": t.ict_time,
                    "et_date": t.et_date,
                    "direction": t.direction,
                    "entry_price": t.entry_price,
                    "exit_price": t.exit_price,
                    "stop_price": t.stop_price,
                    "target_price": t.target_price,
                    "qty": t.qty,
                    "pnl": pnl_val,
                    "exit_reason": t.exit_reason,
                    "plan_grade": t.plan_grade,
                    "exec_grade": t.exec_grade,
                    "strategy": t.strategy,
                    "in_window": snapped is not None,
                    "snapped_time": snapped,
                })
                if snapped is not None:
                    win = pnl_val >= 0
                    sign_pnl = f"+${pnl_val:.2f}" if win else f"-${abs(pnl_val):.2f}"
                    tag_prefix = "SW" if t.engine == "swing" else "DT"
                    markers.append({
                        "time": snapped,
                        "engine": t.engine,
                        "position": "aboveBar" if win else "belowBar",
                        "color": "#3fd97f" if win else "#ff5c6c",
                        "shape": "arrowDown" if t.direction == "LONG" else "arrowUp",
                        "text": f"{tag_prefix} {sign_pnl} P:{t.plan_grade}/E:{t.exec_grade}",
                        "short_text": f"{tag_prefix} {sign_pnl}",
                        "pnl": pnl_val,
                        "plan_grade": t.plan_grade,
                        "exec_grade": t.exec_grade,
                    })
    except Exception:
        pass

    if is_intraday:
        markers.sort(key=lambda m: int(m["time"]))
    else:
        markers.sort(key=lambda m: str(m["time"]))
    recent_trades.sort(key=lambda r: r.get("ict_time") or "", reverse=True)
    result = (levels, markers[-40:], recent_trades[:40])

    if use_cache:
        with _OVERLAY_CACHE_LOCK:
            if len(_OVERLAY_CACHE) >= _OVERLAY_CACHE_MAX:
                oldest = min(_OVERLAY_CACHE, key=lambda k: _OVERLAY_CACHE[k][0])
                _OVERLAY_CACHE.pop(oldest, None)
            _OVERLAY_CACHE[ov_key] = (now, copy.deepcopy(result))
    return result


# --------------------------------------------------------------------------- OHLCV Core Builder
def _build_ohlcv_entry(
    sym: str,
    tf: str,
    limit: int,
    df: Optional[pd.DataFrame],
    source: str,
) -> Optional[Dict[str, Any]]:
    """Build pure market OHLCV + indicator entry (strictly decoupled from bot overlays)."""
    _, _, _, is_intraday, bar_seconds = TIMEFRAME_SPECS[tf]
    sec_code, sec_label = _sector_for(sym)

    if df is None or df.empty:
        return None

    work = df.copy()
    if isinstance(work.columns, pd.MultiIndex):
        work.columns = [c[0] for c in work.columns]
    required = ["Open", "High", "Low", "Close"]
    if any(c not in work.columns for c in required):
        return None
    if "Volume" not in work.columns:
        work["Volume"] = 0.0

    work = work[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
    work = work[(work["Open"] > 0) & (work["High"] > 0) & (work["Low"] > 0) & (work["Close"] > 0)]
    work = work[~work.index.duplicated(keep="last")].sort_index()
    if work.empty:
        return None

    # Compute indicators on FULL fetched history BEFORE slicing to `limit`
    ema9_s = work["Close"].ewm(span=9, adjust=False).mean()
    ema20_s = work["Close"].ewm(span=20, adjust=False).mean()
    sma50_s = work["Close"].rolling(50).mean()
    rsi14_s = _compute_rsi(work["Close"], 14)
    vwap_s = _compute_intraday_vwap(work) if is_intraday else pd.Series(np.nan, index=work.index)

    # Compute prior NY session close on FULL `work` BEFORE slicing (fixes 1m 240-bar change%)
    prior_ny_close: Optional[float] = None
    if is_intraday:
        try:
            et_full = pd.to_datetime(work.index, utc=True).tz_convert(_NY_TZ)
            last_ny_day = et_full[-1].date()
            prior_rows = work[et_full.date < last_ny_day]
            if not prior_rows.empty:
                prior_ny_close = float(prior_rows["Close"].iloc[-1])
        except Exception:
            prior_ny_close = None

    # Slice tail to requested bar count
    tail_idx = work.index[-limit:]
    w = work.loc[tail_idx]
    ema9_s = ema9_s.loc[tail_idx]
    ema20_s = ema20_s.loc[tail_idx]
    sma50_s = sma50_s.loc[tail_idx]
    rsi14_s = rsi14_s.loc[tail_idx]
    vwap_s = vwap_s.loc[tail_idx]

    candles: List[Dict[str, Any]] = []
    volumes: List[Dict[str, Any]] = []
    times: List[Any] = []
    epochs: List[int] = []
    kept_positions: List[int] = []
    last_time_key: Any = None

    for pos_i, (ts, row) in enumerate(w.iterrows()):
        t_val = _fmt_time(pd.Timestamp(ts), is_intraday)
        if t_val == last_time_key:
            continue
        last_time_key = t_val
        ts_utc = pd.Timestamp(ts).tz_localize("UTC") if pd.Timestamp(ts).tzinfo is None else pd.Timestamp(ts).tz_convert("UTC")
        ep = int(ts_utc.timestamp())
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        v = float(row["Volume"]) if math.isfinite(float(row["Volume"])) else 0.0
        if not (math.isfinite(o) and math.isfinite(h) and math.isfinite(l) and math.isfinite(c)):
            continue
        times.append(t_val)
        epochs.append(ep)
        kept_positions.append(pos_i)
        candles.append({
            "time": t_val,
            "open": round(o, 4),
            "high": round(h, 4),
            "low": round(l, 4),
            "close": round(c, 4),
        })
        volumes.append({
            "time": t_val,
            "value": round(v, 2),
            "color": "rgba(63,217,127,0.38)" if c >= o else "rgba(255,92,108,0.38)",
        })

    if not candles:
        return None

    ema9 = _clean_series(times, ema9_s.iloc[kept_positions])
    ema20 = _clean_series(times, ema20_s.iloc[kept_positions])
    sma50 = _clean_series(times, sma50_s.iloc[kept_positions])
    vwap = _clean_series(times, vwap_s.iloc[kept_positions]) if is_intraday else []
    rsi_vals = [float(x) for x in rsi14_s.iloc[kept_positions].tolist() if x is not None and math.isfinite(float(x))]

    last_close = candles[-1]["close"]
    if not is_intraday and len(candles) >= 2:
        prev_ref = candles[-2]["close"]
    elif prior_ny_close is not None and prior_ny_close > 0:
        prev_ref = prior_ny_close
    else:
        prev_ref = candles[0]["open"]
    change_pct = ((last_close - prev_ref) / prev_ref * 100.0) if prev_ref > 0 else 0.0

    return {
        "symbol": sym,
        "tf": tf,
        "is_intraday": is_intraday,
        "bar_seconds": bar_seconds,
        "sector_code": sec_code,
        "sector": sec_label,
        "source": source,
        "candles_as_of": cs.utc_now_iso(),
        "times": times,
        "epochs": epochs,
        "summary": {
            "last": round(last_close, 2),
            "prev_ref": round(prev_ref, 2),
            "change_pct": round(change_pct, 2),
            "high": round(max(c["high"] for c in candles), 2),
            "low": round(min(c["low"] for c in candles), 2),
            "bars": len(candles),
            "rsi14": round(rsi_vals[-1], 1) if rsi_vals else None,
            "last_bar_utc": datetime.fromtimestamp(epochs[-1], tz=timezone.utc).isoformat(),
        },
        "candles": candles,
        "volume": volumes,
        "indicators": {
            "ema9": ema9,
            "ema20": ema20,
            "sma50": sma50,
            "vwap": vwap,
        },
    }


def _store_ohlcv_cache(cache_key: Tuple[str, str, int], entry: Dict[str, Any], now: float) -> None:
    with _OHLCV_CACHE_LOCK:
        if len(_OHLCV_CACHE) >= _CACHE_MAX_ENTRIES:
            oldest_k = min(_OHLCV_CACHE, key=lambda k: _OHLCV_CACHE[k][0])
            _OHLCV_CACHE.pop(oldest_k, None)
        _OHLCV_CACHE[cache_key] = (now, entry)


def _assemble_payload(
    entry: Dict[str, Any],
    base: Path,
    stale: bool = False,
    use_overlay_cache: bool = True,
) -> Dict[str, Any]:
    """Attach fresh 5s-TTL bot overlays onto a defensive copy of the cached OHLCV entry."""
    bot_levels, bot_markers, bot_trades = _collect_bot_overlay(
        entry["symbol"],
        entry["times"],
        entry["epochs"],
        entry["is_intraday"],
        Path(base),
        bar_seconds=entry.get("bar_seconds", 300),
        use_cache=use_overlay_cache,
    )
    return {
        "ok": True,
        "read_only": True,
        "stale": bool(stale),
        "asOf": cs.utc_now_iso(),
        "candles_as_of": entry["candles_as_of"],
        "symbol": entry["symbol"],
        "tf": entry["tf"],
        "is_intraday": entry["is_intraday"],
        "sector_code": entry["sector_code"],
        "sector": entry["sector"],
        "source": f"{entry['source']} (stale cache)" if stale else entry["source"],
        "summary": copy.deepcopy(entry["summary"]),
        "candles": copy.deepcopy(entry["candles"]),
        "volume": copy.deepcopy(entry["volume"]),
        "indicators": copy.deepcopy(entry["indicators"]),
        "bot_levels": bot_levels,
        "bot_markers": bot_markers,
        "bot_trades": bot_trades,
    }


def _error_payload(sym: str, tf: str, error: str, source: str = "unavailable") -> Dict[str, Any]:
    _, sec_label = _sector_for(sym)
    return {
        "ok": False,
        "error": error,
        "symbol": sym,
        "tf": tf,
        "sector": sec_label,
        "source": source,
        "read_only": True,
        "asOf": cs.utc_now_iso(),
    }


# --------------------------------------------------------------------------- Public Single & Batch API
def get_candles(
    symbol: str,
    tf: str = "5m",
    limit: int = 240,
    base: Path = BASE_DIR,
    fetcher: Optional[Callable[[str, str], Tuple[Optional[pd.DataFrame], str]]] = None,
) -> Dict[str, Any]:
    """Fetch OHLCV candles, indicators, and fresh (5s-TTL) bot overlays for one US stock/ETF."""
    sym = normalize_chart_symbol(symbol)
    if sym is None:
        return {"ok": False, "error": "invalid_symbol", "read_only": True, "asOf": cs.utc_now_iso()}

    tf = normalize_timeframe(tf)
    limit = max(30, min(600, int(limit or 240)))
    _, _, ttl_s, _, _ = TIMEFRAME_SPECS[tf]

    if fetcher is not None:
        df, source = fetcher(sym, tf)
        entry = _build_ohlcv_entry(sym, tf, limit, df, source)
        if entry is None:
            return _error_payload(sym, tf, f"no_candle_data_for_{sym}", source=source)
        return _assemble_payload(entry, Path(base), stale=False, use_overlay_cache=False)

    cache_key = (sym, tf, limit)
    now = time.time()
    stale_entry: Optional[Dict[str, Any]] = None

    # 1. Fast path: fresh OHLCV cache hit (overlay assembled OUTSIDE OHLCV lock)
    fresh_hit: Optional[Dict[str, Any]] = None
    with _OHLCV_CACHE_LOCK:
        cached = _OHLCV_CACHE.get(cache_key)
        if cached:
            if (now - cached[0]) < ttl_s:
                fresh_hit = cached[1]
            else:
                stale_entry = cached[1]
    if fresh_hit is not None:
        return _assemble_payload(fresh_hit, Path(base), stale=False)

    # 2. Single-flight deduplication on cache miss
    is_leader = False
    with _INFLIGHT_LOCK:
        evt = _INFLIGHT_EVENTS.get(cache_key)
        if evt is None:
            evt = threading.Event()
            _INFLIGHT_EVENTS[cache_key] = evt
            is_leader = True

    if not is_leader:
        evt.wait(timeout=15.0)
        wait_entry: Optional[Dict[str, Any]] = None
        wait_stale = False
        with _OHLCV_CACHE_LOCK:
            cached = _OHLCV_CACHE.get(cache_key)
            if cached:
                wait_stale = (time.time() - cached[0]) >= ttl_s
                wait_entry = cached[1]
        if wait_entry is not None:
            return _assemble_payload(wait_entry, Path(base), stale=wait_stale)
        if stale_entry is not None:
            return _assemble_payload(stale_entry, Path(base), stale=True)
        return _error_payload(sym, tf, f"no_candle_data_for_{sym}")

    try:
        df, source = _fetch_yf_ohlcv(sym, tf)
        entry = _build_ohlcv_entry(sym, tf, limit, df, source)
        if entry is not None:
            _store_ohlcv_cache(cache_key, entry, time.time())
            return _assemble_payload(entry, Path(base), stale=False)
        if stale_entry is not None:
            return _assemble_payload(stale_entry, Path(base), stale=True)
        return _error_payload(sym, tf, f"no_candle_data_for_{sym}", source=source)
    finally:
        with _INFLIGHT_LOCK:
            done_evt = _INFLIGHT_EVENTS.pop(cache_key, None)
            if done_evt is not None:
                done_evt.set()


def get_candles_batch(
    symbols: Iterable[str],
    tf: str = "5m",
    limit: int = 240,
    base: Path = BASE_DIR,
    batch_fetcher: Optional[Callable[[List[str], str], Dict[str, Tuple[Optional[pd.DataFrame], str]]]] = None,
) -> Dict[str, Any]:
    """Fetch up to 20 symbols in one serialized yf.download batch, reusing fresh OHLCV cache."""
    tf = normalize_timeframe(tf)
    limit = max(30, min(600, int(limit or 240)))
    _, _, ttl_s, _, _ = TIMEFRAME_SPECS[tf]

    norm_syms: List[str] = []
    invalid: List[str] = []
    seen = set()
    for raw in symbols or []:
        s = normalize_chart_symbol(raw)
        if s is None:
            if str(raw or "").strip():
                invalid.append(str(raw).strip())
            continue
        if s not in seen:
            seen.add(s)
            norm_syms.append(s)
        if len(norm_syms) >= _MAX_BATCH_SYMBOLS:
            break

    items: Dict[str, Dict[str, Any]] = {}
    hit_entries: Dict[str, Dict[str, Any]] = {}
    misses: List[str] = []
    stale_map: Dict[str, Dict[str, Any]] = {}
    now = time.time()

    if batch_fetcher is None:
        with _OHLCV_CACHE_LOCK:
            for sym in norm_syms:
                cached = _OHLCV_CACHE.get((sym, tf, limit))
                if cached and (now - cached[0]) < ttl_s:
                    hit_entries[sym] = cached[1]
                else:
                    if cached:
                        stale_map[sym] = cached[1]
                    misses.append(sym)
        for sym, entry in hit_entries.items():
            items[sym] = _assemble_payload(entry, Path(base), stale=False)
    else:
        misses = list(norm_syms)

    cache_hits = len(items)
    if misses:
        fetched = batch_fetcher(misses, tf) if batch_fetcher is not None else _fetch_yf_batch(misses, tf)
        store_ts = time.time()
        for sym in misses:
            df, source = fetched.get(sym, (None, "unavailable"))
            entry = _build_ohlcv_entry(sym, tf, limit, df, source)
            if entry is not None:
                if batch_fetcher is None:
                    _store_ohlcv_cache((sym, tf, limit), entry, store_ts)
                items[sym] = _assemble_payload(entry, Path(base), stale=False, use_overlay_cache=(batch_fetcher is None))
            elif sym in stale_map:
                items[sym] = _assemble_payload(stale_map[sym], Path(base), stale=True)
            else:
                items[sym] = _error_payload(sym, tf, f"no_candle_data_for_{sym}", source=source)

    return {
        "ok": True,
        "read_only": True,
        "asOf": cs.utc_now_iso(),
        "tf": tf,
        "limit": limit,
        "requested": len(norm_syms),
        "cache_hits": cache_hits,
        "batch_fetched": len(misses),
        "invalid_symbols": invalid,
        "items": items,
    }
