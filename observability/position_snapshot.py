"""
observability/position_snapshot.py - atomic, account-segregated live position snapshot writer.

Written passively by the running bot loop (never places/modifies orders, never raises into
callers) and read by copilot_state.py / web_api.py / telegram_copilot.py so the POSITIONS tab
can display fresh live mark prices, unrealized P&L, and < 30s staleness badges without the
read-only Command Center ever connecting directly to the broker.

Segregation (AGENTS.md Option A):
  * Daytrade -> data/live_positions_daytrade_PA3UODIC5JTA.json
  * Swing    -> data/live_positions_swing_PA3R71I7JFDZ.json
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent


def _num(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _get(obj: Any, *names: str) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj and obj[name] is not None:
            return obj[name]
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


def snapshot_path(engine: str, account_id: str, base_dir: Path = BASE_DIR) -> Path:
    eng = str(engine or "daytrade").strip().lower()
    acct = str(account_id or "UNKNOWN").strip().upper()
    return Path(base_dir) / "data" / f"live_positions_{eng}_{acct}.json"


def normalize_position(
    raw: Any,
    engine: str,
    account_id: str,
    trailing_state: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    # Handle IBKR Position(contract=Contract(symbol=...), position=..., avgCost=...) or Alpaca/dict
    contract = _get(raw, "contract")
    sym = _get(raw, "symbol") or (_get(contract, "symbol") if contract is not None else None)
    if not sym:
        return None
    sym = str(sym).upper().strip()

    qty_raw = _num(_get(raw, "qty", "quantity", "shares", "position"))
    if qty_raw is None or qty_raw == 0:
        return None
    side_raw = str(_get(raw, "side") or ("LONG" if qty_raw > 0 else "SHORT")).upper()
    long_side = side_raw in ("LONG", "BUY") and qty_raw > 0
    shares = abs(qty_raw)

    entry = _num(_get(raw, "avg_entry_price", "entry_price", "entry", "avgCost"))
    mark = _num(_get(raw, "current_price", "mark_price", "last_price"))
    mkt_val = _num(_get(raw, "market_value"))
    if mark is None and mkt_val is not None and shares > 0:
        mark = abs(mkt_val) / shares

    unreal = _num(_get(raw, "unrealized_pl", "unrealized_pnl", "unrealizedPNL"))
    if unreal is None and mark is not None and entry is not None:
        unreal = (mark - entry) * shares if long_side else (entry - mark) * shares

    stop = _num(_get(raw, "stop_price", "stop"))
    tp = _num(_get(raw, "target_price", "tp"))
    trail = _num(_get(raw, "trail_price", "trail"))
    peak = _num(_get(raw, "peak_price", "peak"))
    strategy = _get(raw, "strategy")

    if trailing_state is not None:
        ts_stop = _num(_get(trailing_state, "confirmed_broker_stop_price", "stop_price"))
        ts_trail = _num(_get(trailing_state, "stop_price"))
        ts_tp = _num(_get(trailing_state, "target_price"))
        ts_peak = _num(_get(trailing_state, "peak_price"))
        ts_entry = _num(_get(trailing_state, "entry_price"))
        ts_strat = _get(trailing_state, "strategy")
        stop = stop if stop is not None else ts_stop
        trail = trail if trail is not None else ts_trail
        tp = tp if tp is not None else ts_tp
        peak = peak if peak is not None else ts_peak
        entry = entry if entry is not None else ts_entry
        strategy = strategy or ts_strat

    ref_price = mark if mark is not None else entry
    dist_stop = None
    if ref_price and ref_price > 0 and stop and stop > 0:
        dist_stop = ((ref_price - stop) if long_side else (stop - ref_price)) / ref_price * 100.0
    dist_tp = None
    if ref_price and ref_price > 0 and tp and tp > 0:
        dist_tp = ((tp - ref_price) if long_side else (ref_price - tp)) / ref_price * 100.0

    return {
        "engine": str(engine).lower(),
        "account_id": str(account_id).upper(),
        "symbol": sym,
        "side": "LONG" if long_side else "SHORT",
        "shares": round(shares, 4),
        "entry": round(entry, 4) if entry is not None else None,
        "mark_price": round(mark, 4) if mark is not None else None,
        "stop": round(stop, 4) if stop is not None else None,
        "tp": round(tp, 4) if tp is not None else None,
        "trail": round(trail, 4) if trail is not None else None,
        "peak": round(peak, 4) if peak is not None else None,
        "unrealized_pnl": round(unreal, 2) if unreal is not None else None,
        "dist_to_stop_pct": round(dist_stop, 2) if dist_stop is not None else None,
        "dist_to_tp_pct": round(dist_tp, 2) if dist_tp is not None else None,
        "strategy": str(strategy) if strategy else None,
    }


def write_positions_snapshot(
    engine: str,
    account_id: str,
    raw_positions: Iterable[Any],
    trailing_states: Optional[Dict[str, Any]] = None,
    source: str = "bot_live_cycle",
    base_dir: Path = BASE_DIR,
) -> Optional[Path]:
    """Atomically write live position snapshot JSON. Never raises into callers."""
    try:
        ts_map: Dict[str, Any] = {}
        if isinstance(trailing_states, dict):
            for k, v in trailing_states.items():
                ts_map[str(k).upper().strip()] = v

        items: List[Dict[str, Any]] = []
        for raw in raw_positions or []:
            contract = _get(raw, "contract")
            sym = _get(raw, "symbol") or (_get(contract, "symbol") if contract is not None else None)
            ts_obj = ts_map.get(str(sym).upper().strip()) if sym else None
            norm = normalize_position(raw, engine=engine, account_id=account_id, trailing_state=ts_obj)
            if norm is not None:
                items.append(norm)

        payload = {
            "asOf": datetime.now(timezone.utc).isoformat(),
            "engine": str(engine).lower(),
            "account_id": str(account_id).upper(),
            "source": str(source),
            "count": len(items),
            "positions": items,
        }
        dest = snapshot_path(engine, account_id, base_dir=base_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, dest)
        return dest
    except Exception:
        return None
