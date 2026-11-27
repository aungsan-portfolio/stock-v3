"""
copilot_state.py - shared READ-ONLY state collector for the Telegram copilot (Wave 3)
and the Command Center web app (Wave 4).

Everything here only READS files on disk (reports/, data/, tests/fixtures) or calls pure
helpers. It never imports a broker module, never places/cancels/flattens anything and never
writes config. Cross-engine data stays segregated per sub-account (AGENTS.md Option A).
"""
from __future__ import annotations

import csv
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).parent
DAYTRADE_ACCOUNT = "PA3UODIC5JTA"
SWING_ACCOUNT = "PA3R71I7JFDZ"
STALE_AFTER_S = 30            # position-price staleness threshold (spec)
PREFLIGHT_STALE_AFTER_S = 6 * 3600
RADAR_STALE_AFTER_S = 24 * 3600
DEFAULT_CAPITAL = 10000.0     # same drawdown base as evaluate_paper_results.py
DAILY_LOSS_LIMIT = 300.0

_cache_lock = threading.Lock()
_cache: Dict[str, Any] = {"key": None, "ts": 0.0, "value": None}
_CACHE_TTL_S = 60.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_age_s(path: Path) -> Optional[float]:
    try:
        return max(0.0, time.time() - Path(path).stat().st_mtime)
    except OSError:
        return None


def read_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _num(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out and out not in (float("inf"), float("-inf")) else default


# ----------------------------------------------------------------------------- raw loaders
def load_preflight(base: Path = BASE_DIR) -> Dict[str, Any]:
    p = Path(base) / "reports" / "preflight_report.json"
    data = read_json(p)
    age = file_age_s(p)
    if not isinstance(data, dict):
        return {"available": False, "age_s": None, "stale": True}
    gates = data.get("gates") or []
    daily = next((g for g in gates if g.get("name") == "Daily Loss Budget"), None)
    details = (daily or {}).get("details") or {}
    return {
        "available": True,
        "decision": data.get("decision"),
        "stage": data.get("stage"),
        "mode": data.get("mode") or "all",
        "timestamp": data.get("timestamp"),
        "age_s": age,
        "stale": age is None or age > PREFLIGHT_STALE_AFTER_S,
        "critical_pass": data.get("critical_pass"),
        "critical_fail": data.get("critical_fail"),
        "critical_not_verified": data.get("critical_not_verified"),
        "warnings": data.get("warnings") or [],
        "hold_reason": data.get("hold_reason"),
        "gates": [
            {"name": g.get("name"), "category": g.get("category"), "status": g.get("status"),
             "passed": g.get("passed"), "message": g.get("message")}
            for g in gates
        ],
        "daily_budget": {
            "net_liquidation": _num(details.get("net_liquidation")),
            "calendar_day_pnl": _num(details.get("calendar_day_pnl")),
            "governing_limit": _num(details.get("governing_limit")),
        } if daily else None,
    }


def load_risk_states(base: Path = BASE_DIR) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for lane, acct in (("daytrade", DAYTRADE_ACCOUNT), ("swing", SWING_ACCOUNT)):
        p = Path(base) / "data" / f"daytrade_risk_state_{acct}.json"
        d = read_json(p)
        age = file_age_s(p)
        if isinstance(d, dict) and d:
            latch = d.get("latch_state") or {}
            out[lane] = {
                "account_id": acct, "available": True,
                "date": d.get("session_date_et") or d.get("date"),
                "start_of_day_equity": _num(d.get("start_of_day_equity")),
                "baseline_status": d.get("status"),
                "suspended": bool(d.get("suspended")),
                "latch": latch.get("state"),
                "age_s": age,
            }
        else:
            out[lane] = {"account_id": acct, "available": False, "age_s": age}
    return out


def _load_live_positions_snapshot(base: Path, engine: str, account_id: str) -> Optional[List[Dict[str, Any]]]:
    p = Path(base) / "data" / f"live_positions_{engine}_{account_id}.json"
    d = read_json(p)
    if not isinstance(d, dict) or not isinstance(d.get("positions"), list):
        return None
    age = file_age_s(p)
    src = f"data/{p.name} ({d.get('source') or 'live snapshot'})"
    rows: List[Dict[str, Any]] = []
    for item in d["positions"]:
        if not isinstance(item, dict) or not item.get("symbol"):
            continue
        mark = _num(item.get("mark_price"))
        rows.append({
            "engine": engine,
            "account_id": account_id,
            "symbol": str(item.get("symbol")).upper(),
            "side": str(item.get("side") or "LONG").upper(),
            "shares": _num(item.get("shares")),
            "entry": _num(item.get("entry")),
            "mark_price": mark,
            "stop": _num(item.get("stop")),
            "tp": _num(item.get("tp")),
            "trail": _num(item.get("trail")),
            "peak": _num(item.get("peak")),
            "unrealized_pnl": _num(item.get("unrealized_pnl")),
            "dist_to_stop_pct": _num(item.get("dist_to_stop_pct")),
            "dist_to_tp_pct": _num(item.get("dist_to_tp_pct")),
            "strategy": item.get("strategy"),
            "source": src,
            "age_s": age,
            "stale_border": age is None or age > STALE_AFTER_S,
            "price_available": mark is not None,
        })
    return rows


def load_swing_positions(base: Path = BASE_DIR) -> List[Dict[str, Any]]:
    live_rows = _load_live_positions_snapshot(base, "swing", SWING_ACCOUNT)
    if live_rows is not None:
        return live_rows
    p = Path(base) / "data" / "swing_position_risk.json"
    d = read_json(p)
    age = file_age_s(p)
    rows: List[Dict[str, Any]] = []
    if isinstance(d, dict):
        for sym, v in d.items():
            if not isinstance(v, dict):
                continue
            entry, stop = _num(v.get("entry_price")), _num(v.get("initial_stop_price"))
            rows.append({
                "engine": "swing", "account_id": SWING_ACCOUNT, "symbol": str(v.get("symbol") or sym).upper(),
                "shares": _num(v.get("shares")), "entry": entry, "mark_price": None, "stop": stop, "tp": None, "trail": None,
                "unrealized_pnl": None, "initial_total_risk": _num(v.get("initial_total_risk")),
                "entry_ts": v.get("entry_timestamp_utc"),
                "dist_to_stop_pct": ((entry - stop) / entry * 100.0) if entry and stop else None,
                "dist_to_tp_pct": None,
                "source": "data/swing_position_risk.json (risk store; not a live broker quote)",
                "age_s": age, "stale_border": age is None or age > STALE_AFTER_S, "price_available": False,
            })
    return rows


def load_daytrade_positions(base: Path = BASE_DIR) -> List[Dict[str, Any]]:
    """Daytrade lines: live bot snapshot when present, else trailing-stop state file (read-only)."""
    live_rows = _load_live_positions_snapshot(base, "daytrade", DAYTRADE_ACCOUNT)
    if live_rows is not None:
        return live_rows
    p = Path(base) / "data" / f"trailing_state_daytrade_{DAYTRADE_ACCOUNT}.json"
    d = read_json(p)
    age = file_age_s(p)
    rows: List[Dict[str, Any]] = []
    if isinstance(d, dict):
        for sym, v in d.items():
            if not isinstance(v, dict) or v.get("active") is False:
                continue
            entry = _num(v.get("entry_price"))
            stop = _num(v.get("confirmed_broker_stop_price")) or _num(v.get("stop_price"))
            long_side = str(v.get("side", "BUY")).upper() in ("BUY", "LONG")
            dist = None
            if entry and stop:
                dist = ((entry - stop) if long_side else (stop - entry)) / entry * 100.0
            rows.append({
                "engine": "daytrade", "account_id": DAYTRADE_ACCOUNT, "symbol": str(v.get("symbol") or sym).upper(),
                "side": "LONG" if long_side else "SHORT", "shares": _num(v.get("qty")), "entry": entry, "mark_price": None, "stop": stop,
                "tp": _num(v.get("target_price")), "trail": _num(v.get("stop_price")), "peak": _num(v.get("peak_price")),
                "unrealized_pnl": None, "dist_to_stop_pct": dist, "dist_to_tp_pct": None, "strategy": v.get("strategy"),
                "source": "data/trailing_state_daytrade_*.json (state file; not a live broker quote)",
                "age_s": age, "stale_border": age is None or age > STALE_AFTER_S, "price_available": False,
            })
    return rows


def _band_for(row: Dict[str, str]) -> str:
    """Scanner heat band for DISPLAY ONLY - this is not a buy/sell signal."""
    price = _num(row.get("price"), 0.0) or 0.0
    vol = _num(row.get("avg_volume_20d"), 0.0) or 0.0
    score = _num(row.get("hot_score"), 0.0) or 0.0
    a20, a50 = str(row.get("above_sma20")).lower() == "true", str(row.get("above_sma50")).lower() == "true"
    if price <= 0 or vol < 500_000 or (not a20 and not a50):
        return "SKIP"
    if score >= 15 and a20 and a50:
        return "GREEN"
    if score >= 8:
        return "YELLOW"
    return "RED"


def _why_factors(price: Optional[float], ret_1d_pct: float, atr_pct: float, vol_ratio: Optional[float],
                 avg_vol: Optional[float], a20: bool, a50: bool) -> List[Dict[str, str]]:
    """Display-only Why? breakdown from hot_candidates.csv columns (not a buy/sell score)."""
    vr = vol_ratio if vol_ratio is not None else 0.0
    av = avg_vol if avg_vol is not None else 0.0
    rvol_st = "PASS" if vr >= 1.2 else ("WARN" if vr >= 0.8 else "FAIL")
    trend_st = "PASS" if (a20 and a50) else ("WARN" if (a20 or a50) else "FAIL")
    trend_val = ">20 & >50" if (a20 and a50) else (">SMA20" if a20 else (">SMA50" if a50 else "<SMAs"))
    mom_st = "PASS" if ret_1d_pct > 0 else ("WARN" if ret_1d_pct > -1.0 else "FAIL")
    liq_st = "PASS" if av >= 1_000_000 else ("WARN" if av >= 500_000 else "FAIL")
    liq_val = f"{av / 1_000_000:.1f}M" if av >= 1_000_000 else (f"{av / 1_000:.0f}K" if av > 0 else "n/a")
    atr_st = "PASS" if 1.2 <= atr_pct <= 8.0 else "WARN"
    return [
        {"name": "RVOL", "value": f"{vr:.2f}x" if vol_ratio is not None else "n/a", "status": rvol_st},
        {"name": "Trend", "value": trend_val, "status": trend_st},
        {"name": "Mom 1d", "value": f"{ret_1d_pct:+.1f}%", "status": mom_st},
        {"name": "Liq", "value": liq_val, "status": liq_st},
        {"name": "ATR", "value": f"{atr_pct:.1f}%", "status": atr_st},
    ]


def load_radar(base: Path = BASE_DIR, limit: int = 30) -> Dict[str, Any]:
    p = Path(base) / "reports" / "hot_candidates.csv"
    age = file_age_s(p)
    items: List[Dict[str, Any]] = []
    try:
        with open(p, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                price = _num(row.get("price"))
                ret_1d_pct = (_num(row.get("ret_1d")) or 0.0) * 100.0
                atr_pct = (_num(row.get("atr_pct")) or 0.0) * 100.0
                vol_ratio = _num(row.get("vol_ratio"))
                avg_vol = _num(row.get("avg_volume_20d"))
                a20 = str(row.get("above_sma20")).lower() == "true"
                a50 = str(row.get("above_sma50")).lower() == "true"
                items.append({
                    "symbol": row.get("symbol"), "band": _band_for(row),
                    "price": price, "hot_score": _num(row.get("hot_score")),
                    "ret_1d_pct": ret_1d_pct, "atr_pct": atr_pct,
                    "vol_ratio": vol_ratio, "avg_volume_20d": avg_vol,
                    "above_sma20": a20, "above_sma50": a50,
                    "why": _why_factors(price, ret_1d_pct, atr_pct, vol_ratio, avg_vol, a20, a50),
                    "reason": row.get("reason"),
                })
    except OSError:
        pass
    items = sorted(items, key=lambda r: (r["hot_score"] is None, -(r["hot_score"] or 0.0)))[:limit]
    counts = {b: sum(1 for i in items if i["band"] == b) for b in ("GREEN", "YELLOW", "RED", "SKIP")}
    return {
        "available": bool(items), "items": items, "counts": counts, "age_s": age,
        "stale": age is None or age > RADAR_STALE_AFTER_S,
        "source": "reports/hot_candidates.csv (hot_scanner)",
        "note": "Display bands only (scanner heat). Not a buy/sell signal - the engine's own gates decide entries.",
    }


def load_event_guard() -> Dict[str, Any]:
    try:
        from strategies.event_guard import evaluate_event
        d = evaluate_event()
        return {"tag": d.tag or "NORMAL", "throttle": float(d.throttle), "block_entries": bool(d.block_entries)}
    except Exception as exc:  # never break the dashboard
        return {"tag": "UNKNOWN", "throttle": None, "block_entries": None, "error": str(exc)[:120]}


# ----------------------------------------------------------------------------- graded lanes
def _signature(base: Path) -> Tuple:
    paths = [Path(base) / "reports" / "trade_journal.jsonl", Path(base) / "data" / "paper_validation_trades.jsonl"]
    paths += sorted((Path(base) / "reports").glob("swg_closed_*.csv"))[-1:]
    sig = []
    for p in paths:
        try:
            st = p.stat()
            sig.append((str(p), st.st_mtime_ns, st.st_size))
        except OSError:
            sig.append((str(p), 0, 0))
    return tuple(sig)


def get_lane_data(base: Path = BASE_DIR, force: bool = False) -> Dict[str, Any]:
    """Graded trades + analysis per lane (cached by file signature, 60s TTL)."""
    key = (str(base), _signature(base))
    with _cache_lock:
        if not force and _cache["key"] == key and time.time() - _cache["ts"] < _CACHE_TTL_S:
            return _cache["value"]
    import trade_grader as tg  # local import: keeps module import cheap

    base = Path(base)
    dt_trades, dt_stats = tg.load_daytrade_operational(base / "reports" / "trade_journal.jsonl")
    val_op, val_b, val_summary = tg.load_validation(base / "data" / "paper_validation_trades.jsonl")
    swing_files = sorted((base / "reports").glob("swg_closed_*.csv"))
    sw_trades, sw_stats = tg.load_swing(swing_files[-1] if swing_files else None)
    lanes_trades = {
        "daytrade_operational": dt_trades, "validation_operational": val_op,
        "validation_sample_b": val_b, "swing": sw_trades,
    }
    value = {
        "trades": lanes_trades,
        "analysis": {k: tg.analyze_lane(v) for k, v in lanes_trades.items()},
        "overlap": tg.cross_engine_overlap(dt_trades, sw_trades),
        "load_stats": {"daytrade_operational": dt_stats, "validation": val_summary, "swing": sw_stats},
        "generated_at_utc": utc_now_iso(),
    }
    with _cache_lock:
        _cache.update(key=key, ts=time.time(), value=value)
    return value


def equity_curve(trades: List[Any], capital: float = DEFAULT_CAPITAL) -> Dict[str, Any]:
    """Closed-trade equity curve + max drawdown (same basis as evaluate_paper_results.py)."""
    eq, peak, max_dd_usd, max_dd_pct = capital, capital, 0.0, 0.0
    pts = []
    for t in sorted(trades, key=lambda t: t.timestamp):
        eq += t.pnl
        peak = max(peak, eq)
        dd = peak - eq
        if capital > 0 and dd / capital * 100.0 > max_dd_pct:
            max_dd_pct, max_dd_usd = dd / capital * 100.0, dd
        pts.append({"t": t.timestamp, "equity": round(eq, 2), "pnl": round(t.pnl, 2)})
    return {"points": pts, "final_equity": eq, "max_dd_pct": max_dd_pct, "max_dd_usd": max_dd_usd, "capital": capital}


def promotion_gates(trades: List[Any]) -> Dict[str, Any]:
    """Phase C hard gates (AGENTS.md section 3) evaluated on Sample A closed trades."""
    from collections import Counter

    n = len(trades)
    gp = sum(t.pnl for t in trades if t.pnl > 0)
    gl = sum(-t.pnl for t in trades if t.pnl < 0)
    pf = (gp / gl) if gl > 0 else None
    days = Counter(t.et_date for t in trades if t.et_date != "unknown")
    max_day = max(days.values()) if days else 0
    span_days = 0
    stamps = sorted(t.timestamp[:10] for t in trades if t.timestamp)
    if stamps:
        try:
            span_days = (datetime.fromisoformat(stamps[-1]) - datetime.fromisoformat(stamps[0])).days + 1
        except ValueError:
            span_days = len(days)
    dd = equity_curve(trades)["max_dd_pct"]
    gates = {
        "gate1_sample": {"label": "N >= 30 and >= 14 days", "value": f"N={n}, {span_days}d", "pass": n >= 30 and span_days >= 14, "progress": min(1.0, n / 30.0)},
        "gate1b_diversity": {"label": ">= 10 days and max day <= 30%", "value": f"{len(days)} days, max day {max_day}/{n}", "pass": len(days) >= 10 and (n > 0 and max_day / n <= 0.30)},
        "gate2_pf": {"label": "Profit Factor >= 1.25", "value": "n/a" if pf is None else f"{pf:.2f}", "pass": pf is not None and pf >= 1.25},
        "gate3_dd": {"label": "Max Drawdown <= 5.0%", "value": f"{dd:.2f}%", "pass": dd <= 5.0},
    }
    gates["all_pass"] = all(g["pass"] for k, g in gates.items() if k != "all_pass")
    return gates


# ----------------------------------------------------------------------------- ticker check (read-only)
_SYMBOL_OK = __import__("re").compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def normalize_symbol(raw: Any) -> Optional[str]:
    sym = str(raw or "").strip().upper().lstrip("$")
    return sym if _SYMBOL_OK.match(sym) else None


def check_symbol(base: Path, symbol: str) -> Dict[str, Any]:
    """Read-only audit card for one ticker. Facts only - never a buy/sell instruction."""
    sym = normalize_symbol(symbol)
    if sym is None:
        return {"ok": False, "error": "invalid_symbol", "read_only": True, "asOf": utc_now_iso()}
    base = Path(base)
    card: Dict[str, Any] = {"ok": True, "symbol": sym, "read_only": True, "asOf": utc_now_iso()}
    try:
        import model_metrics
        gate = model_metrics.evaluate_gate(sym)
        card["model_gate"] = {"ok": gate.ok, "status": gate.status, "reason": gate.reason,
                              "applies_to": "swing RF/LSTM only (daytrade is rule-based)"}
    except Exception as exc:
        card["model_gate"] = {"ok": None, "status": "unavailable", "reason": str(exc)[:100]}
    radar = load_radar(base, limit=200)
    hit = next((i for i in radar["items"] if i["symbol"] == sym), None)
    ev = load_event_guard()
    card["scanner"] = {"present": hit is not None, "item": hit, "age_s": radar["age_s"], "stale": radar["stale"]}
    card["regime"] = ev
    card["why"] = (list(hit.get("why") or []) if hit else []) + [
        {"name": "Regime", "value": str(ev.get("tag") or "NORMAL"), "status": "FAIL" if ev.get("block_entries") else "PASS"}
    ]
    held = [p for p in load_swing_positions(base) if p["symbol"] == sym]
    card["swing_risk_store"] = held[0] if held else None
    try:
        lanes = get_lane_data(base)
        per_lane = {}
        for lane in ("daytrade_operational", "swing"):
            ts = [t for t in lanes["trades"][lane] if t.symbol == sym]
            wins = [t for t in ts if t.pnl > 0]
            per_lane[lane] = {
                "n": len(ts), "total_pnl": round(sum(t.pnl for t in ts), 2),
                "win_rate_pct": round(len(wins) / len(ts) * 100.0, 1) if ts else None,
                "base_rate_trust": "ok" if len(ts) >= 30 else "too_few_to_trust",
                "last": [{"ts": t.timestamp[:16], "pnl": round(t.pnl, 2), "plan": t.plan_grade, "exec": t.exec_grade,
                          "exit": t.exit_reason} for t in ts[-5:]],
            }
        card["history"] = per_lane
    except Exception as exc:
        card["history"] = {"error": str(exc)[:100]}
    card["note"] = "Facts only. Decisions stay with the engine's own gates; this card cannot place orders."
    return card


def _compute_today_live(base: Path, dt_pos: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Lightweight live today P&L (realized from cached journal + open uP&L) for SSE/header."""
    today = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")
    try:
        import trade_grader as tg
        today = tg.to_et(datetime.now(timezone.utc)).strftime("%Y-%m-%d")
    except Exception:
        pass
    realized = 0.0
    closed_n = 0
    try:
        lanes = get_lane_data(base)
        dt_today = [t for t in lanes["trades"]["daytrade_operational"] if t.et_date == today]
        closed_n = len(dt_today)
        realized = sum(t.pnl for t in dt_today)
    except Exception:
        pass
    unreal = sum(float(p["unrealized_pnl"]) for p in (dt_pos or []) if p.get("unrealized_pnl") is not None)
    return {
        "et_date": today,
        "closed_n": closed_n,
        "realized_pnl": round(realized, 2),
        "unrealized_pnl": round(unreal, 2),
        "total_pnl": round(realized + unreal, 2),
    }


# ----------------------------------------------------------------------------- snapshot
def collect_snapshot(base: Path = BASE_DIR, include_grading: bool = True) -> Dict[str, Any]:
    """One read-only snapshot for the Telegram dashboard and the web overview."""
    base = Path(base)
    dt_pos = load_daytrade_positions(base)
    sw_pos = load_swing_positions(base)
    try:
        import config
        max_dt_slots = int(getattr(config, "MAX_OPEN_POSITIONS", 7))
    except Exception:
        max_dt_slots = 7
    today_live = _compute_today_live(base, dt_pos)
    snap: Dict[str, Any] = {
        "asOf": utc_now_iso(), "read_only": True,
        "preflight": load_preflight(base),
        "accounts": load_risk_states(base),
        "event_guard": load_event_guard(),
        "daytrade_positions": dt_pos,
        "swing_positions": sw_pos,
        "open_slots": {"daytrade_open": len(dt_pos), "daytrade_max": max_dt_slots, "swing_open": len(sw_pos)},
        "today_live": today_live,
        "radar": load_radar(base, limit=10),
    }
    try:
        from observability.latency_budget import tracker
        snap["latency"] = tracker.summarize()
    except Exception as exc:
        snap["latency"] = {"overall": "UNKNOWN", "error": str(exc)[:100]}
    try:
        import data_contracts
        snap["contracts"] = {"fixtures": data_contracts.validate_fixtures_dir(base / "tests" / "fixtures"),
                             "live": data_contracts.validate_live_artifacts(base)}
    except Exception as exc:
        snap["contracts"] = {"error": str(exc)[:100]}
    if include_grading:
        try:
            lanes = get_lane_data(base)
            a = lanes["analysis"]
            today = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")
            try:
                import trade_grader as tg
                today = tg.to_et(datetime.now(timezone.utc)).strftime("%Y-%m-%d")
            except Exception:
                pass
            dt_today = [t for t in lanes["trades"]["daytrade_operational"] if t.et_date == today]
            snap["grading"] = {
                "daytrade": a["daytrade_operational"]["summary"],
                "swing": a["swing"]["summary"],
                "daytrade_top_leaks": a["daytrade_operational"]["top_leaks"]["top3"],
                "swing_top_leaks": a["swing"]["top_leaks"]["top3"],
                "the_one_thing": a["daytrade_operational"]["top_leaks"]["the_one_thing"],
                "overlap_count": len(lanes["overlap"]),
                "overlap": lanes["overlap"],
                "today": {"et_date": today, "daytrade_closed_n": len(dt_today),
                          "daytrade_closed_pnl": round(sum(t.pnl for t in dt_today), 2)},
                "gates": promotion_gates(lanes["trades"]["daytrade_operational"]),
            }
        except Exception as exc:
            snap["grading"] = {"error": str(exc)[:160]}
    return snap
