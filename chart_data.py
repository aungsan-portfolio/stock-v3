"""
chart_data.py - 100% READ-ONLY market candle, indicator, watchlist, and Bot-Overlay
data provider for the Wave 4 Command Center CHARTS Multi-Chart Terminal.

Strictly read-only:
  * Never imports broker execution modules (alpaca_bridge / ibkr_bridge / order_manager).
  * Never places, modifies, cancels, or flattens orders.
  * Pulls US Stocks/ETFs watchlists directly from config.py + C15/C16 rotation modules.
  * Overlays live Daytrade/Swing positions (Entry/Stop/TP/Trail) and closed trade markers
    strictly from local read-only state/journal files via copilot_state.py.
"""
from __future__ import annotations

import logging
import math
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import copilot_state as cs

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent

_SYMBOL_RE = re.compile(r"^(\^VIX|[A-Z][A-Z0-9.\-]{0,9})$")

# Supported timeframes -> (yfinance_period, yfinance_interval, cache_ttl_s, is_intraday)
TIMEFRAME_SPECS: Dict[str, Tuple[str, str, float, bool]] = {
    "1m": ("5d", "1m", 15.0, True),
    "5m": ("15d", "5m", 15.0, True),
    "15m": ("30d", "15m", 30.0, True),
    "1h": ("90d", "60m", 60.0, True),
    "1D": ("2y", "1d", 300.0, False),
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

_CANDLE_CACHE_LOCK = threading.Lock()
_CANDLE_CACHE: Dict[Tuple[str, str, int], Tuple[float, Dict[str, Any]]] = {}
_CACHE_MAX_ENTRIES = 160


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
    with _CANDLE_CACHE_LOCK:
        _CANDLE_CACHE.clear()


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

    # Preserve order: Daytrade first, then any Swing-only symbols, then Macro benchmarks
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


# --------------------------------------------------------------------------- OHLCV & Indicators
def _fetch_yf_ohlcv(symbol: str, tf: str) -> Tuple[Optional[pd.DataFrame], str]:
    """Fetch OHLCV from yfinance (read-only, supports US stocks/ETFs and ^VIX)."""
    import yfinance as yf

    period, interval, _, _ = TIMEFRAME_SPECS[tf]
    yf_sym = symbol.replace(".", "-") if not symbol.startswith("^") else symbol
    try:
        df = yf.Ticker(yf_sym).history(period=period, interval=interval, auto_adjust=False)
        if df is not None and not df.empty:
            return df, f"yfinance ({interval})"
    except Exception as exc:
        logger.debug("yfinance fetch failed for %s %s: %s", symbol, tf, exc)
    return None, "unavailable"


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
    """Session-reset VWAP grouped by US/Eastern trading date."""
    try:
        idx = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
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


def _collect_bot_overlay(
    symbol: str,
    candle_times: List[Any],
    candle_epochs: List[int],
    is_intraday: bool,
    base: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Read live bot levels (Entry/Stop/TP/Trail) and historical closed trade replay markers."""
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
        return levels, markers, recent_trades

    min_ep = candle_epochs[0]
    max_ep = candle_epochs[-1]

    def _snap_time(iso_ts: str) -> Optional[Any]:
        try:
            dt = datetime.fromisoformat(str(iso_ts).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            ep = int(dt.timestamp())
        except Exception:
            return None
        if is_intraday:
            if ep < min_ep - 3600 or ep > max_ep + 3600:
                return None
            # Find nearest candle timestamp <= ep (or closest)
            best_idx = 0
            best_diff = abs(candle_epochs[0] - ep)
            for idx, ce in enumerate(candle_epochs):
                diff = abs(ce - ep)
                if diff < best_diff:
                    best_diff = diff
                    best_idx = idx
            return candle_times[best_idx]
        day_str = dt.strftime("%Y-%m-%d")
        return day_str if day_str in candle_times else None

    try:
        lanes = cs.get_lane_data(base)
        for lane_key in ("daytrade_operational", "swing"):
            for t in lanes["trades"].get(lane_key, []):
                if str(t.symbol).upper() != symbol:
                    continue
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
                    "pnl": round(float(t.pnl), 2),
                    "exit_reason": t.exit_reason,
                    "plan_grade": t.plan_grade,
                    "exec_grade": t.exec_grade,
                    "strategy": t.strategy,
                })
                snapped = _snap_time(t.timestamp)
                if snapped is not None:
                    win = float(t.pnl) >= 0
                    sign_pnl = f"+${t.pnl:.2f}" if win else f"-${abs(t.pnl):.2f}"
                    tag_prefix = "SW" if t.engine == "swing" else "DT"
                    markers.append({
                        "time": snapped,
                        "engine": t.engine,
                        "position": "aboveBar" if win else "belowBar",
                        "color": "#3fd97f" if win else "#ff5c6c",
                        "shape": "arrowDown" if t.direction == "LONG" else "arrowUp",
                        "text": f"{tag_prefix} {sign_pnl} {t.plan_grade}/{t.exec_grade}",
                    })
    except Exception:
        pass

    # Lightweight Charts requires markers sorted by ascending time
    if is_intraday:
        markers.sort(key=lambda m: int(m["time"]))
    else:
        markers.sort(key=lambda m: str(m["time"]))
    recent_trades.sort(key=lambda r: r.get("ict_time") or "", reverse=True)
    return levels, markers[-40:], recent_trades[:15]


def get_candles(
    symbol: str,
    tf: str = "5m",
    limit: int = 240,
    base: Path = BASE_DIR,
    fetcher=None,
) -> Dict[str, Any]:
    """Fetch OHLCV candles, indicators, and bot overlays for one US stock/ETF."""
    sym = normalize_chart_symbol(symbol)
    if sym is None:
        return {"ok": False, "error": "invalid_symbol", "read_only": True, "asOf": cs.utc_now_iso()}

    tf = normalize_timeframe(tf)
    limit = max(30, min(600, int(limit or 240)))
    _, _, ttl_s, is_intraday = TIMEFRAME_SPECS[tf]

    cache_key = (sym, tf, limit)
    now = time.time()
    if fetcher is None:
        with _CANDLE_CACHE_LOCK:
            cached = _CANDLE_CACHE.get(cache_key)
            if cached and (now - cached[0]) < ttl_s:
                return cached[1]

    df, source = (fetcher(sym, tf) if fetcher is not None else _fetch_yf_ohlcv(sym, tf))
    sec_code, sec_label = _sector_for(sym)

    if df is None or df.empty:
        return {
            "ok": False,
            "error": f"no_candle_data_for_{sym}",
            "symbol": sym,
            "tf": tf,
            "sector": sec_label,
            "source": source,
            "read_only": True,
            "asOf": cs.utc_now_iso(),
        }

    # Normalize & clean OHLCV columns
    work = df.copy()
    if isinstance(work.columns, pd.MultiIndex):
        work.columns = [c[0] for c in work.columns]
    required = ["Open", "High", "Low", "Close"]
    if any(c not in work.columns for c in required):
        return {"ok": False, "error": "malformed_ohlcv", "symbol": sym, "tf": tf, "read_only": True, "asOf": cs.utc_now_iso()}
    if "Volume" not in work.columns:
        work["Volume"] = 0.0

    work = work[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
    work = work[(work["Open"] > 0) & (work["High"] > 0) & (work["Low"] > 0) & (work["Close"] > 0)]
    work = work[~work.index.duplicated(keep="last")].sort_index()

    if work.empty:
        return {"ok": False, "error": "empty_after_clean", "symbol": sym, "tf": tf, "read_only": True, "asOf": cs.utc_now_iso()}

    # Compute indicators on full fetched history BEFORE slicing to `limit` so EMA50/SMA50 are warmed up
    ema9_s = work["Close"].ewm(span=9, adjust=False).mean()
    ema20_s = work["Close"].ewm(span=20, adjust=False).mean()
    sma50_s = work["Close"].rolling(50).mean()
    rsi14_s = _compute_rsi(work["Close"], 14)
    vwap_s = _compute_intraday_vwap(work) if is_intraday else pd.Series(np.nan, index=work.index)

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
    last_time_key: Any = None

    for ts, row in w.iterrows():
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
        return {"ok": False, "error": "no_valid_candles", "symbol": sym, "tf": tf, "read_only": True, "asOf": cs.utc_now_iso()}

    # Align indicator arrays to deduplicated candle count
    n_c = len(times)
    ema9 = _clean_series(times, ema9_s.iloc[-n_c:])
    ema20 = _clean_series(times, ema20_s.iloc[-n_c:])
    sma50 = _clean_series(times, sma50_s.iloc[-n_c:])
    vwap = _clean_series(times, vwap_s.iloc[-n_c:]) if is_intraday else []
    rsi_vals = [float(x) for x in rsi14_s.iloc[-n_c:].tolist() if x is not None and math.isfinite(float(x))]

    last_close = candles[-1]["close"]
    # Compare against prior session close when possible, else first visible bar open
    first_ref = candles[0]["open"]
    if not is_intraday and len(candles) >= 2:
        prev_ref = candles[-2]["close"]
    else:
        prev_ref = first_ref
        try:
            et_idx = pd.to_datetime(w.index, utc=True).tz_convert("America/New_York")
            last_day = et_idx[-1].date()
            prior = w[et_idx.date < last_day]
            if not prior.empty:
                prev_ref = float(prior["Close"].iloc[-1])
        except Exception:
            pass
    change_pct = ((last_close - prev_ref) / prev_ref * 100.0) if prev_ref > 0 else 0.0

    bot_levels, bot_markers, bot_trades = _collect_bot_overlay(sym, times, epochs, is_intraday, Path(base))

    payload: Dict[str, Any] = {
        "ok": True,
        "read_only": True,
        "asOf": cs.utc_now_iso(),
        "symbol": sym,
        "tf": tf,
        "is_intraday": is_intraday,
        "sector_code": sec_code,
        "sector": sec_label,
        "source": source,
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
        "bot_levels": bot_levels,
        "bot_markers": bot_markers,
        "bot_trades": bot_trades,
    }

    if fetcher is None:
        with _CANDLE_CACHE_LOCK:
            if len(_CANDLE_CACHE) >= _CACHE_MAX_ENTRIES:
                # Evict oldest entry
                oldest_k = min(_CANDLE_CACHE, key=lambda k: _CANDLE_CACHE[k][0])
                _CANDLE_CACHE.pop(oldest_k, None)
            _CANDLE_CACHE[cache_key] = (now, payload)

    return payload
