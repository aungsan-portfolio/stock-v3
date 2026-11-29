#!/usr/bin/env python3
"""
web_api.py - Wave 4: READ-ONLY Command Center backend (FastAPI + SSE) for Stock Engine Pro V3.

SAFETY CONTRACT
  * Read-only: every data endpoint is GET and only reads files / pure helpers (copilot_state,
    trade_grader, calibration, news_hygiene). There is NO endpoint that places, modifies,
    cancels or flattens an order, runs a subprocess, or edits config.
  * Private-network app: bind to a LAN/Tailscale interface. If DASHBOARD_PASSCODE_HASH is set
    every /api/* route (except auth + health-ping) needs a session cookie; otherwise it runs
    open (read-only) and says so at startup.
  * Segregation: Daytrade (PA3UODIC5JTA) and Swing (PA3R71I7JFDZ) stay in separate cards/lanes.
The legacy dashboard.py is untouched.
"""
from __future__ import annotations

import asyncio
import csv
import hashlib
import hmac
import io
import json
import os
import secrets
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

import calibration
import chart_data
import copilot_state as cs
import news_hygiene
from trade_grader import _json_safe

BASE_DIR = Path(__file__).parent
WEB_DIR = BASE_DIR / "web"
SESSION_COOKIE = "se3_session"
SESSION_TTL_S = 30 * 86400
MAX_FAILS = 5
LOCKOUT_S = 15 * 60
OPEN_API_PATHS = {"/api/auth/login", "/api/auth/logout", "/api/auth/status", "/api/health-ping"}
LANES = ("daytrade_operational", "validation_operational", "validation_sample_b", "swing")
PBKDF2_ITERATIONS = 200_000

_fail_state: Dict[str, Dict[str, float]] = {}
_calib_cache: Dict[str, Any] = {"ts": 0.0, "value": None}


# ----------------------------------------------------------------------------- passcode helpers
def hash_passcode(code: str, salt_hex: Optional[str] = None) -> str:
    code = str(code)
    if len(code) < 6:
        raise ValueError("passcode must be at least 6 characters")
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", code.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${salt.hex()}${dk.hex()}"


def verify_passcode(code: str, stored: str) -> bool:
    try:
        scheme, salt_hex, dk_hex = str(stored).split("$")
        if scheme != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", str(code).encode("utf-8"), bytes.fromhex(salt_hex), PBKDF2_ITERATIONS)
        return hmac.compare_digest(dk.hex(), dk_hex)
    except (ValueError, TypeError):
        return False


def _stored_hash() -> str:
    return os.environ.get("DASHBOARD_PASSCODE_HASH", "").strip()


def _sign(payload: str, stored: str) -> str:
    key = hashlib.sha256(("se3-session|" + stored).encode("utf-8")).digest()
    return hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()


def _make_token(stored: str, now: Optional[float] = None) -> str:
    exp = str(int((now or time.time()) + SESSION_TTL_S))
    return f"{exp}.{_sign(exp, stored)}"


def _token_valid(token: Optional[str], stored: str) -> bool:
    if not token or "." not in token or not stored:
        return False
    exp, sig = token.split(".", 1)
    return exp.isdigit() and int(exp) > time.time() and hmac.compare_digest(sig, _sign(exp, stored))


def _authenticated(request: Request) -> bool:
    stored = _stored_hash()
    return (not stored) or _token_valid(request.cookies.get(SESSION_COOKIE), stored)


def reset_auth_state() -> None:
    _fail_state.clear()


# ----------------------------------------------------------------------------- app
app = FastAPI(title="Stock Engine Pro V3 - Command Center (read-only)", docs_url=None, redoc_url=None, openapi_url=None)


def _wrap(data: Dict[str, Any], status: int = 200) -> JSONResponse:
    body = {"asOf": cs.utc_now_iso(), "read_only": True, "auth_required": bool(_stored_hash()), **data}
    return JSONResponse(_json_safe(body), status_code=status, headers={"Cache-Control": "no-store"})


@app.middleware("http")
async def _auth_guard(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path not in OPEN_API_PATHS and not _authenticated(request):
        return _wrap({"error": "auth_required"}, 401)
    return await call_next(request)


# ---- auth
@app.get("/api/auth/status")
async def auth_status(request: Request):
    return _wrap({"authenticated": _authenticated(request)})


@app.post("/api/auth/login")
async def auth_login(request: Request):
    stored = _stored_hash()
    if not stored:
        return _wrap({"authenticated": True, "note": "no passcode configured (open private-network mode)"})
    ip = request.client.host if request.client else "unknown"
    st = _fail_state.setdefault(ip, {"fails": 0.0, "locked_until": 0.0})
    now = time.time()
    if st["locked_until"] > now:
        return _wrap({"error": "locked", "retry_after_s": int(st["locked_until"] - now)}, 429)
    try:
        code = str((await request.json()).get("passcode", ""))
    except Exception:
        code = ""
    if len(code) >= 6 and verify_passcode(code, stored):
        st.update(fails=0.0, locked_until=0.0)
        resp = _wrap({"authenticated": True})
        resp.set_cookie(SESSION_COOKIE, _make_token(stored), max_age=SESSION_TTL_S, httponly=True, samesite="strict")
        return resp
    st["fails"] += 1
    if st["fails"] >= MAX_FAILS:
        st.update(fails=0.0, locked_until=now + LOCKOUT_S)
        return _wrap({"error": "locked", "retry_after_s": LOCKOUT_S}, 429)
    return _wrap({"error": "invalid_passcode", "attempts_left": int(MAX_FAILS - st["fails"])}, 401)


@app.post("/api/auth/logout")
async def auth_logout():
    resp = _wrap({"authenticated": False})
    resp.delete_cookie(SESSION_COOKIE)
    return resp


@app.get("/api/health-ping")
async def health_ping():
    return _wrap({"ok": True})


# ---- static / PWA
def _static(name: str, media: Optional[str] = None, headers: Optional[Dict[str, str]] = None):
    path = (WEB_DIR / name).resolve()
    if WEB_DIR.resolve() not in path.parents or not path.is_file():
        return Response("Not found", status_code=404)
    return FileResponse(path, media_type=media, headers={"Cache-Control": "no-cache", **(headers or {})})


@app.get("/")
async def index():
    return _static("index.html", "text/html; charset=utf-8")


@app.get("/manifest.json")
async def manifest():
    return _static("manifest.json", "application/manifest+json")


@app.get("/sw.js")
async def service_worker():
    return _static("sw.js", "application/javascript", {"Service-Worker-Allowed": "/"})


@app.get("/static/{filename:path}")
async def static_files(filename: str):
    return _static(filename)


# ---- data (all GET, all read-only)
def _lane_trades_to_rows(trades) -> list:
    return [asdict(t) for t in trades]


@app.get("/api/overview")
async def overview():
    snap = await asyncio.to_thread(cs.collect_snapshot, BASE_DIR)
    return _wrap({"snapshot": snap, "accounts_segregated": {"daytrade": cs.DAYTRADE_ACCOUNT, "swing": cs.SWING_ACCOUNT}})


@app.get("/api/radar")
async def radar():
    r = await asyncio.to_thread(cs.load_radar, BASE_DIR, 30)
    allow = os.environ.get("WEB_NEWS_NETWORK", "false").strip().lower() in ("true", "1", "yes")
    syms = [i["symbol"] for i in r["items"][:5] if i.get("symbol")]
    news = await asyncio.to_thread(news_hygiene.get_news_feed, syms, allow)
    return _wrap({"radar": r, "news": news})


@app.get("/api/check")
async def check(symbol: str = Query(..., min_length=1, max_length=12)):
    card = await asyncio.to_thread(cs.check_symbol, BASE_DIR, symbol)
    return _wrap({"card": card}, 200 if card.get("ok") else 400)


@app.get("/api/watchlists")
async def watchlists():
    data = await asyncio.to_thread(chart_data.get_bot_watchlists, BASE_DIR)
    return _wrap(data)


@app.get("/api/candles")
async def candles(
    symbol: str = Query(..., min_length=1, max_length=12),
    tf: str = Query("5m", min_length=2, max_length=4),
    limit: int = Query(240, ge=30, le=600),
):
    data = await asyncio.to_thread(chart_data.get_candles, symbol, tf, limit, BASE_DIR)
    return _wrap(data, 200 if data.get("ok") else 400)


@app.get("/api/candles/batch")
async def candles_batch(
    symbols: str = Query(..., min_length=1, max_length=260),
    tf: str = Query("5m", min_length=2, max_length=4),
    limit: int = Query(240, ge=30, le=600),
):
    sym_list = [s.strip() for s in symbols.split(",") if s.strip()]
    data = await asyncio.to_thread(chart_data.get_candles_batch, sym_list, tf, limit, BASE_DIR)
    return _wrap(data, 200 if data.get("requested", 0) > 0 else 400)


@app.get("/api/positions")
async def positions():
    def build():
        return {"daytrade": {"account_id": cs.DAYTRADE_ACCOUNT, "items": cs.load_daytrade_positions(BASE_DIR)},
                "swing": {"account_id": cs.SWING_ACCOUNT, "items": cs.load_swing_positions(BASE_DIR)},
                "stale_after_s": cs.STALE_AFTER_S,
                "note": "Lines come from state/risk-store files, not live broker quotes. This app never connects to the broker."}
    return _wrap(await asyncio.to_thread(build))


@app.get("/api/coach")
async def coach():
    def build():
        import config
        lanes = cs.get_lane_data(BASE_DIR)
        dt = lanes["analysis"]["daytrade_operational"]
        grades = dt["by_exec_grade"]
        n = dt["summary"]["n"] or 0
        e1 = (grades.get("E1", {}).get("n", 0) / n * 100.0) if n else None
        pf = cs.load_preflight(BASE_DIR)
        budget = pf.get("daily_budget") or {}
        room = None
        if budget.get("calendar_day_pnl") is not None:
            lim = budget.get("governing_limit") or cs.DAILY_LOSS_LIMIT
            room = max(0.0, lim + min(0.0, budget["calendar_day_pnl"]))
        flags = {k: getattr(config, k, None) for k in (
            "ENABLE_PORTFOLIO_CONSECUTIVE_LOSS_GUARD", "ENABLE_DAILY_LOSS_ROOM_CAP", "ENABLE_STREAK_COOLDOWN",
            "ENABLE_CRASH_VS_DIP_GUARD", "ENABLE_SECTOR_ROTATION_DAYTRADE", "SECTOR_ROTATION_RISK_OFF_EXEMPT",
            "ENABLE_SWING_SECTOR_ROTATION", "SWING_SECTOR_ROTATION_REGIME_EXEMPT",
            "MACRO_EVENT_BLACKOUT", "TELEGRAM_BOT_ENABLED")}
        try:
            from zoneinfo import ZoneInfo
            et_now = datetime.now(ZoneInfo("America/New_York"))
        except Exception:
            from datetime import timedelta
            et_now = datetime.now(timezone(timedelta(hours=-5)))
        in_lunch = et_now.weekday() < 5 and ((11, 30) <= (et_now.hour, et_now.minute) < (14, 0))
        lunch_filter = {
            "active": in_lunch,
            "window": "11:30-14:00 ET",
            "et_time": et_now.strftime("%H:%M ET"),
            "threshold": 60,
            "policy": "Midday Lunch Chop Filter (Score >= 60 frozen)",
        }
        try:
            from strategies.intraday_risk import evaluate_streak_cooldown
            cd_blocked, cd_reason = evaluate_streak_cooldown()
            streak_cooldown = {
                "enabled": bool(getattr(config, "ENABLE_STREAK_COOLDOWN", False)),
                "blocked": bool(cd_blocked),
                "shadow_triggered": bool(str(cd_reason).startswith("SHADOW_WOULD_COOLDOWN")),
                "reason": cd_reason or "CLEAR",
                "losses_trigger": int(getattr(config, "STREAK_COOLDOWN_LOSSES", 2)),
                "minutes": int(getattr(config, "STREAK_COOLDOWN_MINUTES", 30)),
            }
        except Exception as exc:
            streak_cooldown = {"enabled": False, "blocked": False, "shadow_triggered": False, "reason": str(exc)[:100]}
        return {
            "preflight": pf, "event_guard": cs.load_event_guard(), "accounts": cs.load_risk_states(BASE_DIR),
            "daily_loss_room": {"room": room, "limit": budget.get("governing_limit") or cs.DAILY_LOSS_LIMIT, "day_pnl": budget.get("calendar_day_pnl")},
            "lunch_filter": lunch_filter,
            "streak_cooldown": streak_cooldown,
            "execution_cleanliness": {"e1_pct": e1, "n": n, "source": "Wave 1 dual grading (Sample A)"},
            "wave2_flags": flags,
            "policy": [
                {"item": "Phase C runtime code freeze", "state": "ACTIVE", "note": "no parameter drift; strategy changes only behind feature flags"},
                {"item": "Real-money trading", "state": "BLOCKED", "note": "until N>=30 audit and PF/DD gates pass"},
                {"item": "Live-session code freeze", "state": "ICT 20:30-03:00", "note": "no code edits while the session runs"},
            ],
        }
    return _wrap(await asyncio.to_thread(build))


def _filter_rows(lane: str, grade: str, q: str):
    lanes = cs.get_lane_data(BASE_DIR)
    rows = _lane_trades_to_rows(lanes["trades"].get(lane, []))
    g = grade.upper()
    if g != "ALL":
        rows = [r for r in rows if r["plan_grade"] == g or r["exec_grade"] == g]
    if q:
        ql = q.lower()
        rows = [r for r in rows if ql in r["symbol"].lower() or ql in r["strategy"].lower() or ql in r["exit_reason"].lower()]
    rows.sort(key=lambda r: r["timestamp"], reverse=True)
    return rows


@app.get("/api/journal")
async def journal(lane: str = "daytrade_operational", grade: str = "ALL", q: str = "",
                  limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    if lane not in LANES:
        return _wrap({"error": "unknown_lane", "lanes": list(LANES)}, 400)
    rows = await asyncio.to_thread(_filter_rows, lane, grade, q[:40])
    return _wrap({"lane": lane, "total": len(rows), "limit": limit, "offset": offset, "rows": rows[offset: offset + limit]})


@app.get("/api/journal/export.csv")
async def journal_csv(lane: str = "daytrade_operational", grade: str = "ALL", q: str = ""):
    if lane not in LANES:
        return Response("unknown lane", status_code=400)
    rows = await asyncio.to_thread(_filter_rows, lane, grade, q[:40])
    buf = io.StringIO()
    cols = ["timestamp", "ict_time", "symbol", "strategy", "direction", "qty", "entry_price", "stop_price", "target_price",
            "exit_price", "exit_reason", "pnl", "r_multiple", "gap_past_stop_usd", "plan_grade", "exec_grade", "quadrant"]
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return Response(buf.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="journal_{lane}.csv"', "Cache-Control": "no-store"})


def _calibration_cached() -> Dict[str, Any]:
    if _calib_cache["value"] is None or time.time() - _calib_cache["ts"] > 300:
        _calib_cache.update(ts=time.time(), value=calibration.run_calibration())
    return _calib_cache["value"]


@app.get("/api/stats")
async def stats():
    def build():
        from observability.latency_budget import tracker
        import data_contracts
        lanes = cs.get_lane_data(BASE_DIR)
        a = lanes["analysis"]
        dt_trades = lanes["trades"]["daytrade_operational"]
        return {
            "gates": cs.promotion_gates(dt_trades),
            "equity_curve": cs.equity_curve(dt_trades),
            "lanes": {k: {"summary": v["summary"], "plan_matrix": v["plan_matrix"], "top_leaks": v["top_leaks"],
                          "post_mortems": v["post_mortems"], "by_plan_grade": v["by_plan_grade"],
                          "by_exec_grade": v["by_exec_grade"], "by_strategy": v["by_strategy"],
                          "by_et_hour": v["by_et_hour"]} for k, v in a.items()},
            "swing_equity_curve": cs.equity_curve(lanes["trades"]["swing"], 100000.0),
            "calibration": _calibration_cached(),
            "latency": tracker.summarize(),
            "contracts": {"fixtures": data_contracts.validate_fixtures_dir(BASE_DIR / "tests" / "fixtures"),
                          "live": data_contracts.validate_live_artifacts(BASE_DIR)},
            "overlap": lanes["overlap"],
            "load_stats": lanes["load_stats"],
        }
    return _wrap(await asyncio.to_thread(build))


@app.get("/api/stream")
async def stream(request: Request, once: int = 0):
    async def gen():
        while True:
            snap = await asyncio.to_thread(cs.collect_snapshot, BASE_DIR, False)
            body = json.dumps(_json_safe({"asOf": cs.utc_now_iso(), "read_only": True, "snapshot": snap}))
            yield f"event: snapshot\ndata: {body}\n\n"
            if once:
                return
            for _ in range(10):                      # ~5s cadence, responsive to disconnects
                if await request.is_disconnected():
                    return
                await asyncio.sleep(0.5)
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# ----------------------------------------------------------------------------- server
def run_server(host: str = "0.0.0.0", port: Optional[int] = None) -> None:
    import uvicorn

    port = int(port or os.environ.get("WEB_COMMAND_CENTER_PORT", "5050"))
    print(f"Command Center (READ-ONLY): http://{'localhost' if host in ('0.0.0.0', '::') else host}:{port}")
    if not _stored_hash():
        print("NOTE: DASHBOARD_PASSCODE_HASH is not set - anyone on this network can READ the dashboard. "
              "Set it (see .env.example) or bind to --host 127.0.0.1.")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    run_server()
