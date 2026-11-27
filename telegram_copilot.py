#!/usr/bin/env python3
"""
telegram_copilot.py - Wave 3: READ-ONLY Telegram copilot (pinned live dashboard + priority alerts).

SAFETY CONTRACT
  * Read-only: it only READS state via copilot_state.py and SENDS Telegram messages.
    It never places, modifies, cancels or flattens an order and never writes config.
  * Authorization: only the single configured TELEGRAM_CHAT_ID is ever answered; every other
    chat is silently ignored (logged with masked identifiers).
  * Secrets: bot token / chat id come from the environment (or TELEGRAM_* lines of .env);
    they are never logged - every outbound error string passes through mask_secrets().
  * Disabled by default (TELEGRAM_BOT_ENABLED=false) -> dry-run: nothing leaves the machine.
  * It does NOT touch alerts.py (that module stays an inert, log-only layer).
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import copilot_state as cs

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).parent
ICT = timezone(timedelta(hours=7))

CRITICAL_EVENTS = {
    "STOP_HIT", "DAILY_LOSS_KILLSWITCH", "DISCONNECT", "RECONNECT_FAILURE",
    "EMERGENCY_FLATTEN", "UNPROTECTED_LONG", "DESYNC",
}
MAX_ROUTINE_PUSHES_PER_HOUR = 12
PIN_REFRESH_S = 30

# ----------------------------------------------------------------------------- secrets
_SECRET_PATTERNS = [
    (re.compile(r"\b\d{6,12}:[A-Za-z0-9_\-]{20,}\b"), "[TELEGRAM_TOKEN]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{8,}"), "Bearer [REDACTED]"),
    (re.compile(r"\b(?:PK|AK)[A-Z0-9]{14,}\b"), "[ALPACA_KEY]"),
    (re.compile(r"(?i)(api[_-]?key|secret|token|passcode)(\s*[=:]\s*)([^\s,;]{6,})"), r"\1\2[REDACTED]"),
]


def mask_secrets(text: Any, extra: Optional[List[str]] = None) -> str:
    out = str(text)
    for value in extra or []:
        if value and len(value) >= 6:
            out = out.replace(value, "[REDACTED]")
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def _dotenv_value(key: str, base: Path = BASE_DIR) -> str:
    """Read ONE key from .env without exporting or logging anything else."""
    try:
        for line in (Path(base) / ".env").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(key + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


@dataclass
class TelegramConfig:
    token: str = ""
    chat_id: str = ""
    enabled: bool = False

    @classmethod
    def from_env(cls, base: Path = BASE_DIR) -> "TelegramConfig":
        def get(key: str) -> str:
            return os.environ.get(key) or _dotenv_value(key, base)

        return cls(
            token=get("TELEGRAM_BOT_TOKEN").strip(),
            chat_id=get("TELEGRAM_CHAT_ID").strip(),
            enabled=get("TELEGRAM_BOT_ENABLED").strip().lower() in ("true", "1", "yes"),
        )

    @property
    def live(self) -> bool:
        return bool(self.enabled and self.token and self.chat_id)


def is_authorized_chat(chat_id: Any, allowed_chat_id: Any) -> bool:
    if chat_id is None or allowed_chat_id in (None, ""):
        return False
    return str(chat_id).strip() == str(allowed_chat_id).strip()


# ----------------------------------------------------------------------------- formatting
def _money(x: Optional[float], sign: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+,.2f}" if sign else f"{x:,.2f}"


def _age(seconds: Optional[float]) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


def _pf(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def format_pinned_dashboard(snapshot: Dict[str, Any], lang: str = "hybrid") -> str:
    mm = lang in ("hybrid", "mm")
    now_ict = datetime.now(ICT).strftime("%H:%M:%S")
    pf = snapshot.get("preflight", {})
    ev = snapshot.get("event_guard", {})
    acc = snapshot.get("accounts", {})
    gr = snapshot.get("grading", {}) if isinstance(snapshot.get("grading"), dict) else {}
    radar = snapshot.get("radar", {})
    lat = snapshot.get("latency", {})
    con = snapshot.get("contracts", {})
    lines = [
        f"COPILOT - READ-ONLY - {now_ict} ICT",
        f"EVENT   {ev.get('tag', 'n/a')} (size x{(ev.get('throttle') if ev.get('throttle') is not None else 1.0):.2f})"
        + ("  ENTRIES BLOCKED" if ev.get("block_entries") else ""),
        f"PREFLT  {pf.get('decision', 'n/a')} [{str(pf.get('mode', 'all')).upper()}] {_age(pf.get('age_s'))} ago"
        + ("  STALE" if pf.get("stale") else ""),
    ]
    budget = pf.get("daily_budget") or {}
    if budget.get("calendar_day_pnl") is not None:
        lim = budget.get("governing_limit") or cs.DAILY_LOSS_LIMIT
        room = max(0.0, lim + min(0.0, budget["calendar_day_pnl"]))
        lines.append(f"DAY P&L ${_money(budget['calendar_day_pnl'], True)} | room ${room:,.0f} of ${lim:,.0f} (preflight)")
    for lane, title in (("daytrade", "DAYTRADE"), ("swing", "SWING")):
        a = acc.get(lane, {})
        lines.append(f"-- {title} ({a.get('account_id', '?')}) --")
        if a.get("available"):
            lines.append(f"SOD eq ${_money(a.get('start_of_day_equity'))} | {a.get('baseline_status')} | latch {a.get('latch')}"
                         + (" | SUSPENDED" if a.get("suspended") else ""))
        else:
            lines.append("risk state: not available")
        if lane == "daytrade" and gr.get("today"):
            t = gr["today"]
            lines.append(f"today closed n={t['daytrade_closed_n']} ${_money(t['daytrade_closed_pnl'], True)}")
        if lane == "swing":
            pos = snapshot.get("swing_positions", [])
            for p in pos[:4]:
                d = p.get("dist_to_stop_pct")
                lines.append(f"  {p['symbol']:<5} {p.get('shares') or 0:.0f}sh stop {('-%.1f%%' % d) if d else 'n/a'} (risk store)")
            if len(pos) > 4:
                lines.append(f"  +{len(pos) - 4} more")
    if gr and not gr.get("error"):
        g = gr.get("gates", {})
        d = gr.get("daytrade", {})
        lines.append(
            f"GATES   N={d.get('n')} PF {_pf(d.get('profit_factor'))} {'OK' if g.get('gate2_pf', {}).get('pass') else 'X'} "
            f"| DD {g.get('gate3_dd', {}).get('value', 'n/a')} {'OK' if g.get('gate3_dd', {}).get('pass') else 'X'}"
        )
        lines.append(f"X-ENG   {gr.get('overlap_count', 0)} symbols in both sub-accounts (telemetry only)")
    c = radar.get("counts", {})
    lines.append(f"RADAR   {c.get('GREEN', 0)} G / {c.get('YELLOW', 0)} Y / {c.get('RED', 0)} R / {c.get('SKIP', 0)} S ({_age(radar.get('age_s'))})")
    fx = (con.get("fixtures") or {}).get("all_ok")
    lines.append(f"HEALTH  latency {lat.get('overall', 'n/a')} | contracts {'OK' if fx else 'CHECK'}")
    if mm:
        lines.append("Read-only dashboard - order တစ်ခုမှ မထိ၊ မပြောင်းပါ။")
    return "\n".join(lines)


def _analysis(src: Dict[str, Any]) -> Dict[str, Any]:
    """Accept build_report() output ({'lanes':...}) or cs.get_lane_data()['analysis']."""
    return src.get("lanes") or src.get("analysis") or src


def format_daily_recap(src: Dict[str, Any], lang: str = "hybrid") -> str:
    mm = lang in ("hybrid", "mm")
    a = _analysis(src)
    dt = (a.get("daytrade_operational") or {})
    s = dt.get("summary") or {}
    lines = ["DAILY RECAP (read-only)"]
    lines.append(f"DAYTRADE  n={s.get('n', 0)} win {s.get('win_rate_pct', 0):.1f}% PF {_pf(s.get('profit_factor'))} "
                 f"P&L ${_money(s.get('total_pnl'), True)} avgW ${_money(s.get('avg_win'))} avgL ${_money(s.get('avg_loss'))}")
    lines.append(f"BASE RATE {s.get('base_rate_trust', 'n/a')}")
    sw = (a.get("swing") or {}).get("summary") or {}
    lines.append(f"SWING     n={sw.get('n', 0)} win {sw.get('win_rate_pct', 0):.1f}% P&L ${_money(sw.get('total_pnl'), True)} [{sw.get('base_rate_trust', 'n/a')}]")
    leaks = (dt.get("top_leaks") or {}).get("top3") or []
    for i, lk in enumerate(leaks, 1):
        lines.append(f"LEAK {i}    {lk['label_en']} n={lk['n']} ${_money(lk['total_pnl'], True)}")
    one = (dt.get("top_leaks") or {}).get("the_one_thing")
    if one:
        lines.append("THE ONE THING (suggest-only): " + one["suggestion_en"])
        if mm:
            lines.append(one["suggestion_mm"])
    return "\n".join(lines)


def format_weekly_review(src: Dict[str, Any], lang: str = "hybrid") -> str:
    a = _analysis(src)
    dt = a.get("daytrade_operational") or {}
    mm = lang in ("hybrid", "mm")
    lines = ["WEEKLY REVIEW (read-only)", format_daily_recap(src, lang)]
    matrix = dt.get("plan_matrix") or {}
    lines.append("PLAN x EXEC")
    for k, v in matrix.items():
        lines.append(f"  {k:<22} n={v['n']:<4} ${_money(v['total_pnl'], True)}")
    pm = dt.get("post_mortems") or {}
    lines.append(f"POST-MORTEM  <=-2R trades: {pm.get('trade_level_total', 0)} | days <= -$300: {pm.get('day_level_total', 0)}")
    if mm:
        lines.append("အပတ်စဉ် review သည် အကြံပြုချက်သာ ဖြစ်ပြီး ဘာ setting မှ အလိုအလျောက် မပြောင်းပါ။")
    return "\n".join(lines)


def format_check(card: Dict[str, Any]) -> str:
    if not card.get("ok"):
        return "Invalid ticker. Example: /check NVDA"
    lines = [f"CHECK {card['symbol']} (facts only)"]
    mg = card.get("model_gate", {})
    lines.append(f"Swing model gate: {mg.get('status')} - {mg.get('reason')}")
    sc = card.get("scanner", {})
    if sc.get("present"):
        it = sc["item"]
        lines.append(f"Scanner: {it['band']} score {it['hot_score']} price {it['price']} ({_age(sc.get('age_s'))} old)")
    else:
        lines.append("Scanner: not in latest hot list")
    rs = card.get("swing_risk_store")
    if rs:
        lines.append(f"Swing risk store: {rs.get('shares')}sh entry {rs.get('entry')} stop {rs.get('stop')} (not broker-verified)")
    for lane, h in (card.get("history") or {}).items():
        if isinstance(h, dict) and "n" in h:
            lines.append(f"{lane}: n={h['n']} P&L ${_money(h['total_pnl'], True)} [{h['base_rate_trust']}]")
    lines.append(card.get("note", ""))
    return "\n".join(lines)


def format_plan(snapshot: Dict[str, Any]) -> str:
    lines = ["PLAN / OPEN LINES (read-only)"]
    pos = snapshot.get("swing_positions", [])
    if not pos:
        lines.append("No swing risk-store entries.")
    for p in pos:
        d = p.get("dist_to_stop_pct")
        lines.append(f"SWING {p['symbol']} {p.get('shares') or 0:.0f}sh entry {p.get('entry')} stop {p.get('stop')} "
                     f"({('-%.1f%%' % d) if d else 'n/a'}) risk ${_money(p.get('initial_total_risk'))}")
    lines.append("DAYTRADE (trailing-state file, not a live quote):")
    dpos = cs.load_daytrade_positions(cs.BASE_DIR)
    if not dpos:
        lines.append("  flat - no active daytrade lines in the state file.")
    for p in dpos:
        d = p.get("dist_to_stop_pct")
        lines.append(f"  {p['symbol']} {p['side']} {p.get('shares') or 0:.0f}sh entry {p.get('entry')} stop {p.get('stop')} tp {p.get('tp')} "
                     f"({('-%.1f%%' % d) if d else 'n/a'}) [{_age(p.get('age_s'))} old]")
    return "\n".join(lines)


def format_radar(snapshot: Dict[str, Any], n: int = 5) -> str:
    r = snapshot.get("radar", {})
    lines = [f"RADAR top {n} ({_age(r.get('age_s'))} old; scanner heat, NOT a buy signal)"]
    for it in (r.get("items") or [])[:n]:
        lines.append(f"{it['band']:<6} {it['symbol']:<6} score {it['hot_score']} 1d {it['ret_1d_pct']:+.1f}%")
    if not r.get("items"):
        lines.append("No candidates available.")
    return "\n".join(lines)


def format_health(snapshot: Dict[str, Any]) -> str:
    pf = snapshot.get("preflight", {})
    lines = [f"HEALTH (read-only) | preflight {pf.get('decision', 'n/a')} {_age(pf.get('age_s'))} ago"]
    for g in (pf.get("gates") or []):
        lines.append(f"  {g.get('status', '?'):<12} {g.get('name')}")
    ev = snapshot.get("event_guard", {})
    lines.append(f"Event Guard: {ev.get('tag')} block={ev.get('block_entries')}")
    lat = snapshot.get("latency", {})
    lines.append(f"Latency budget: {lat.get('overall')} degraded={lat.get('degraded_stages')}")
    fx = (snapshot.get("contracts") or {}).get("fixtures") or {}
    lines.append(f"Data contracts: {'OK' if fx.get('all_ok') else 'CHECK'} ({fx.get('n_fixtures')} fixtures)")
    return "\n".join(lines)


HELP_TEXT = (
    "Commands (all read-only):\n/plan  /radar  /report  /check <TICKER>  /health  /help\n"
    "Read-only copilot: never places, modifies, or cancels orders."
)


# ----------------------------------------------------------------------------- alert derivation
def derive_alerts(prev_flags: Dict[str, Any], snapshot: Dict[str, Any]) -> tuple[List[Dict[str, str]], Dict[str, Any]]:
    """State-transition alerts from on-disk state (no engine hooks, alerts.py untouched)."""
    flags: Dict[str, Any] = {}
    alerts: List[Dict[str, str]] = []
    pf = snapshot.get("preflight", {})
    flags["preflight_no_go"] = pf.get("decision") == "NO_GO"
    if flags["preflight_no_go"] and not prev_flags.get("preflight_no_go"):
        alerts.append({"event": "DESYNC", "severity": "critical", "message": f"Pre-flight NO_GO: {pf.get('hold_reason')}"})
    budget = pf.get("daily_budget") or {}
    hit = (budget.get("calendar_day_pnl") is not None and budget.get("governing_limit")
           and budget["calendar_day_pnl"] <= -abs(budget["governing_limit"]))
    flags["daily_loss_hit"] = bool(hit)
    for lane, a in (snapshot.get("accounts") or {}).items():
        flags[f"suspended_{lane}"] = bool(a.get("suspended"))
        flags[f"latch_{lane}"] = a.get("latch")
        if flags[f"suspended_{lane}"] and not prev_flags.get(f"suspended_{lane}"):
            hit = True
        if a.get("latch") not in (None, "ARMED") and prev_flags.get(f"latch_{lane}") in (None, "ARMED"):
            alerts.append({"event": "DESYNC", "severity": "critical", "message": f"{lane} latch state: {a.get('latch')}"})
    if hit and not prev_flags.get("daily_loss_hit_sent"):
        alerts.append({"event": "DAILY_LOSS_KILLSWITCH", "severity": "critical", "message": "Daily loss breaker reached / account suspended"})
        flags["daily_loss_hit_sent"] = True
    else:
        flags["daily_loss_hit_sent"] = bool(prev_flags.get("daily_loss_hit_sent")) and bool(hit)
    ev = snapshot.get("event_guard", {})
    flags["event_block"] = bool(ev.get("block_entries"))
    if flags["event_block"] and not prev_flags.get("event_block"):
        alerts.append({"event": "EVENT_BLACKOUT", "severity": "warning", "message": f"Event blackout started: {ev.get('tag')}"})
    return alerts, flags


# ----------------------------------------------------------------------------- copilot
class TelegramCopilot:
    def __init__(self, config: TelegramConfig, state_path: Optional[Path] = None,
                 http_call: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
                 base_dir: Path = BASE_DIR, clock: Callable[[], float] = time.time, lang: str = "hybrid"):
        self.config = config
        self.base_dir = Path(base_dir)
        self.state_path = Path(state_path) if state_path else self.base_dir / "data" / "telegram_state.json"
        self._http = http_call or self._default_http
        self._clock = clock
        self.lang = lang
        self.state = self._load_state()

    # -- persistence
    def _load_state(self) -> Dict[str, Any]:
        d = cs.read_json(self.state_path)
        state = d if isinstance(d, dict) else {}
        state.setdefault("pinned_message_id", None)
        state.setdefault("routine_sent_ts", [])
        state.setdefault("pending_routine_bundle", 0)
        state.setdefault("flags", {})
        state.setdefault("update_offset", 0)
        return state

    def _save_state(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.warning("telegram state not saved: %s", mask_secrets(exc, [self.config.token]))

    # -- transport
    def _default_http(self, method: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.config.live:
            return {"ok": True, "dry_run": True, "result": {"message_id": 0}}
        try:
            import httpx

            resp = httpx.post(f"https://api.telegram.org/bot{self.config.token}/{method}", json=payload, timeout=10.0)
            return resp.json()
        except Exception as exc:
            return {"ok": False, "description": mask_secrets(exc, [self.config.token, self.config.chat_id])}

    def _call(self, method: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            res = self._http(method, payload)
        except Exception as exc:
            res = {"ok": False, "description": mask_secrets(exc, [self.config.token])}
        return res if isinstance(res, dict) else {"ok": False, "description": "bad_response"}

    def _send(self, text: str, silent: bool) -> Dict[str, Any]:
        return self._call("sendMessage", {
            "chat_id": self.config.chat_id, "text": f"<pre>{html.escape(mask_secrets(text, [self.config.token]))}</pre>",
            "parse_mode": "HTML", "disable_notification": silent,
        })

    # -- pinned dashboard
    def update_pinned_dashboard(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        text = format_pinned_dashboard(snapshot, self.lang)
        mid = self.state.get("pinned_message_id")
        if mid:
            res = self._call("editMessageText", {
                "chat_id": self.config.chat_id, "message_id": mid,
                "text": f"<pre>{html.escape(mask_secrets(text, [self.config.token]))}</pre>", "parse_mode": "HTML",
            })
            if res.get("ok"):
                return {"action": "edited", "message_id": mid}
            if "not modified" in str(res.get("description", "")).lower():
                return {"action": "unchanged", "message_id": mid}
        sent = self._send(text, silent=True)
        if not sent.get("ok"):
            return {"action": "error", "error": mask_secrets(sent.get("description", "send_failed"), [self.config.token])}
        new_id = (sent.get("result") or {}).get("message_id")
        self._call("pinChatMessage", {"chat_id": self.config.chat_id, "message_id": new_id, "disable_notification": True})
        self.state["pinned_message_id"] = new_id
        self._save_state()
        return {"action": "sent_and_pinned", "message_id": new_id}

    # -- alerts
    def dispatch_alert(self, event: str, severity: str = "warning", message: str = "",
                       context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ev = str(event).upper()
        critical = ev in CRITICAL_EVENTS or str(severity).lower() == "critical"
        text = f"{'CRITICAL ' if critical else ''}{ev}: {message}"
        if context:
            text += "\n" + ", ".join(f"{k}={v}" for k, v in list(context.items())[:6])
        if critical:
            res = self._send(text, silent=False)          # loud, never throttled, never bundled
            return {"sent": bool(res.get("ok")), "critical": True, "bundled": False}
        now = self._clock()
        recent = [t for t in self.state["routine_sent_ts"] if now - t < 3600]
        if len(recent) >= MAX_ROUTINE_PUSHES_PER_HOUR:
            self.state["pending_routine_bundle"] += 1
            self.state["routine_sent_ts"] = recent
            self._save_state()
            return {"sent": False, "critical": False, "bundled": True, "pending_bundle": self.state["pending_routine_bundle"]}
        res = self._send(text, silent=True)
        if res.get("ok"):
            recent.append(now)
        self.state["routine_sent_ts"] = recent
        self._save_state()
        return {"sent": bool(res.get("ok")), "critical": False, "bundled": False}

    def flush_routine_bundle(self) -> Dict[str, Any]:
        n = int(self.state.get("pending_routine_bundle", 0))
        if n <= 0:
            return {"sent": False, "count": 0}
        res = self._send(f"+{n} more updates on Radar (bundled; hourly push cap {MAX_ROUTINE_PUSHES_PER_HOUR})", silent=True)
        if res.get("ok"):
            self.state["pending_routine_bundle"] = 0
            self._save_state()
        return {"sent": bool(res.get("ok")), "count": n}

    # -- commands (strictly read-only)
    def handle_update(self, update: Dict[str, Any]) -> Optional[str]:
        msg = (update or {}).get("message") or (update or {}).get("edited_message") or {}
        chat_id = (msg.get("chat") or {}).get("id")
        if not is_authorized_chat(chat_id, self.config.chat_id):
            logger.warning("telegram: ignored message from unauthorized chat %s", mask_secrets(chat_id))
            return None
        text = str(msg.get("text") or "").strip()
        if not text.startswith("/"):
            return "Read-only copilot. Send /help for commands."
        parts = text.split()
        cmd = parts[0].split("@")[0].lower()
        if cmd == "/help" or cmd == "/start":
            return HELP_TEXT
        if cmd == "/check":
            sym = parts[1] if len(parts) > 1 else ""
            return format_check(cs.check_symbol(self.base_dir, sym))
        snap = cs.collect_snapshot(self.base_dir, include_grading=cmd in ("/report", "/health"))
        if cmd == "/plan":
            return format_plan(snap)
        if cmd == "/radar":
            return format_radar(snap)
        if cmd == "/health":
            return format_health(snap)
        if cmd == "/report":
            return format_daily_recap({"analysis": cs.get_lane_data(self.base_dir)["analysis"]}, self.lang)
        return "Unknown command. " + HELP_TEXT

    def process_updates(self) -> int:
        res = self._call("getUpdates", {"offset": self.state.get("update_offset", 0), "timeout": 20})
        handled = 0
        for upd in (res.get("result") or []):
            self.state["update_offset"] = int(upd.get("update_id", 0)) + 1
            reply = self.handle_update(upd)
            if reply:
                chat = ((upd.get("message") or {}).get("chat") or {}).get("id")
                self._call("sendMessage", {"chat_id": chat, "text": f"<pre>{html.escape(mask_secrets(reply, [self.config.token]))}</pre>",
                                           "parse_mode": "HTML", "disable_notification": True})
                handled += 1
        self._save_state()
        return handled

    def tick(self, run_maintenance: bool = False) -> Dict[str, Any]:
        """One cycle: refresh pinned dashboard + push state-derived critical alerts (+ optional due maintenance)."""
        snap = cs.collect_snapshot(self.base_dir)
        alerts, flags = derive_alerts(self.state.get("flags", {}), snap)
        self.state["flags"] = flags
        sent = [self.dispatch_alert(a["event"], a["severity"], a["message"]) for a in alerts]
        out = self.update_pinned_dashboard(snap)
        out["alerts"] = sent
        if run_maintenance:
            try:
                import copilot_scheduler
                out["maintenance"] = copilot_scheduler.run_due_jobs(base_dir=self.base_dir, bot=self, lang=self.lang)
            except Exception as exc:
                out["maintenance"] = {"error": str(exc)[:120]}
        self._save_state()
        return out


# ----------------------------------------------------------------------------- CLI
def main(argv: Optional[List[str]] = None) -> int:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    p = argparse.ArgumentParser(description="Read-only Telegram copilot (pinned dashboard + alerts)")
    p.add_argument("--once", action="store_true", help="print dashboard + recap (dry-run unless enabled+configured)")
    p.add_argument("--poll", action="store_true", help="refresh the pinned dashboard every 30s and answer read-only commands")
    p.add_argument("--lang", choices=["hybrid", "en", "mm"], default="hybrid")
    args = p.parse_args(argv)
    cfg = TelegramConfig.from_env()
    bot = TelegramCopilot(cfg, lang=args.lang)
    if args.poll:
        if not cfg.live:
            print("Telegram not live (set TELEGRAM_BOT_ENABLED=true, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID). Dry-run once instead.")
        else:
            print("Telegram copilot polling (read-only + scheduled daily/weekly recaps). Ctrl+C to stop.")
            try:
                while True:
                    bot.tick(run_maintenance=True)
                    bot.process_updates()
                    time.sleep(PIN_REFRESH_S)
            except KeyboardInterrupt:
                return 0
    snap = cs.collect_snapshot(BASE_DIR)
    print(format_pinned_dashboard(snap, args.lang))
    print()
    print(format_daily_recap({"analysis": cs.get_lane_data(BASE_DIR)["analysis"]}, args.lang))
    if cfg.live and args.once:
        print("\n->", bot.tick())
    else:
        print("\n[dry-run] Telegram disabled or not configured; nothing was sent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
