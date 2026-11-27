#!/usr/bin/env python3
"""
copilot_scheduler.py - Automated Daily EOD Recap, >2R Auto Post-Mortem & Sunday Weekly Review
+ API Contract Self-Check + 14-Day Suggest-Only Calibration (100% READ-ONLY).

SAFETY CONTRACT
  * Never places, modifies, cancels, or flattens orders.
  * Never imports a broker module or changes config/strategy thresholds.
  * Writes ONLY read-only reports under `reports/` and its own schedule watermark in
    `data/copilot_scheduler_state.json`.
  * Can run automatically inside `telegram_copilot.py --poll` or standalone via
    `python main.py copilot-maintenance`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from zoneinfo import ZoneInfo
    ET_TZ = ZoneInfo("America/New_York")
    ICT_TZ = ZoneInfo("Asia/Bangkok")
except Exception:  # pragma: no cover - fallback when tzdata unavailable
    ET_TZ = timezone(timedelta(hours=-5))
    ICT_TZ = timezone(timedelta(hours=7))

BASE_DIR = Path(__file__).parent
STATE_FILE_REL = Path("data") / "copilot_scheduler_state.json"

DAILY_TRIGGER_ET_HOUR = 16
DAILY_TRIGGER_ET_MINUTE = 15
WEEKLY_TRIGGER_ICT_WEEKDAY = 6   # Sunday (Mon=0..Sun=6)
WEEKLY_TRIGGER_ICT_HOUR = 9


def _state_path(base_dir: Path) -> Path:
    return Path(base_dir) / STATE_FILE_REL


def load_scheduler_state(base_dir: Path = BASE_DIR) -> Dict[str, Any]:
    p = _state_path(base_dir)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_scheduler_state(state: Dict[str, Any], base_dir: Path = BASE_DIR) -> None:
    p = _state_path(base_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _et_now(now_utc: Optional[datetime] = None) -> datetime:
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(ET_TZ)


def _ict_now(now_utc: Optional[datetime] = None) -> datetime:
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(ICT_TZ)


def iso_week_key(dt: datetime) -> str:
    iso = dt.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def is_daily_due(state: Dict[str, Any], now_utc: Optional[datetime] = None) -> bool:
    """True on Mon-Fri at or after 16:15 ET when today's EOD recap has not run yet."""
    et = _et_now(now_utc)
    if et.weekday() >= 5:
        return False
    if (et.hour, et.minute) < (DAILY_TRIGGER_ET_HOUR, DAILY_TRIGGER_ET_MINUTE):
        return False
    return state.get("last_daily_date_et") != et.date().isoformat()


def is_weekly_due(state: Dict[str, Any], now_utc: Optional[datetime] = None) -> bool:
    """True on Sunday at or after 09:00 ICT when this ISO week's review has not run yet."""
    ict = _ict_now(now_utc)
    if ict.weekday() != WEEKLY_TRIGGER_ICT_WEEKDAY:
        return False
    if ict.hour < WEEKLY_TRIGGER_ICT_HOUR:
        return False
    return state.get("last_weekly_iso_week") != iso_week_key(ict)


def format_post_mortem_md(et_date: str, day_trades: List[Dict[str, Any]], day_breaches: List[Dict[str, Any]]) -> str:
    lines = [
        f"# Auto Post-Mortem ({et_date} ET)",
        "",
        "> Read-only forensic summary triggered by `<= -2R` trade loss or daily loss limit breach.",
        "> Suggest-only: zero parameters or orders were modified.",
        "",
    ]
    if day_breaches:
        lines.append("## Daily Loss Limit Breaches")
        for b in day_breaches:
            worst = b.get("worst_trade") or {}
            lines.append(
                f"- **{b.get('et_date')}**: Day P&L `${b.get('day_pnl', 0):+.2f}` over `{b.get('n_trades', 0)}` trades "
                f"(worst: `{worst.get('symbol', '?')}` `${worst.get('pnl', 0):+.2f}`)"
            )
        lines.append("")
    if day_trades:
        lines.append("## Trade-Level Incidents (`<= -2R`)")
        for t in day_trades:
            lines.append(
                f"- `{t.get('timestamp', '')[:19]}` **{t.get('symbol', '?')}** ({t.get('strategy', '?')}): "
                f"`${t.get('pnl', 0):+.2f}` (`{t.get('r_multiple')}R`) | Exit: `{t.get('exit_reason', '?')}` "
                f"| Plan `{t.get('plan_grade', '?')}` / Exec `{t.get('exec_grade', '?')}`"
            )
        lines.append("")
    lines.append("## Checklist (Review Before Next Session)")
    lines.append("1. Verify whether loss came from **Plan Grade** (setup/regime) or **Exec Grade** (gap/slippage/unprotected).")
    lines.append("2. Confirm strategy attribution is populated (no `UNKNOWN` / `RECONCILED` gap).")
    lines.append("3. Do NOT alter frozen parameters on a single day's outcome; log evidence toward `N >= 30`.")
    lines.append("")
    return "\n".join(lines)


def run_daily_maintenance(
    base_dir: Path = BASE_DIR,
    bot: Optional[Any] = None,
    lang: str = "hybrid",
    now_utc: Optional[datetime] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Run Daily EOD Dual Grading + EN/MM Recap + >2R/Day-Stop Auto Post-Mortem (read-only)."""
    import telegram_copilot as tc
    import trade_grader as tg

    base = Path(base_dir)
    et = _et_now(now_utc)
    et_date = et.date().isoformat()
    state = load_scheduler_state(base)
    if not force and not is_daily_due(state, now_utc=now_utc):
        return {"ran": False, "reason": "not_due", "et_date": et_date}

    swing_files = sorted((base / "reports").glob("swg_closed_*.csv"))
    report = tg.build_report(
        journal=base / "reports" / "trade_journal.jsonl",
        validation=base / "data" / "paper_validation_trades.jsonl",
        swing_csv=swing_files[-1] if swing_files else None,
    )
    reports_dir = base / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_json = reports_dir / "wave1_grade_report.json"
    out_md = reports_dir / "wave1_grade_report.md"
    out_json.write_text(json.dumps(tg._json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(tg.render_markdown(report, lang=lang), encoding="utf-8")

    recap_text = tc.format_daily_recap(report, lang=lang)
    recap_path = reports_dir / f"daily_recap_{et_date.replace('-', '')}.md"
    recap_path.write_text(recap_text + "\n", encoding="utf-8")

    pm = (report.get("lanes") or report.get("analysis") or {}).get("daytrade_operational", {}).get("post_mortems") or {}
    pm_trades = [t for t in (pm.get("trade_level_top10") or []) if str(t.get("timestamp", "")).startswith(et_date)]
    pm_days = [d for d in (pm.get("day_level") or []) if d.get("et_date") == et_date]
    pm_path = None
    if pm_trades or pm_days:
        pm_path = reports_dir / f"post_mortem_{et_date.replace('-', '')}.md"
        pm_path.write_text(format_post_mortem_md(et_date, pm_trades, pm_days), encoding="utf-8")

    dispatched: List[Dict[str, Any]] = []
    if bot is not None and hasattr(bot, "dispatch_alert"):
        dispatched.append(bot.dispatch_alert("daily_recap", "routine", recap_text))
        if pm_path is not None:
            summary_msg = (
                f"AUTO POST-MORTEM ({et_date} ET): {len(pm_trades)} trade(s) <= -2R, "
                f"{len(pm_days)} day-stop breach(es). Saved: {pm_path.name}"
            )
            dispatched.append(bot.dispatch_alert("auto_post_mortem", "critical", summary_msg))

    state["last_daily_date_et"] = et_date
    state["last_daily_run_utc"] = (now_utc or datetime.now(timezone.utc)).isoformat()
    state["last_daily_post_mortem"] = str(pm_path) if pm_path else None
    save_scheduler_state(state, base)
    return {
        "ran": True,
        "et_date": et_date,
        "recap_path": str(recap_path),
        "post_mortem_path": str(pm_path) if pm_path else None,
        "post_mortem_incidents": len(pm_trades) + len(pm_days),
        "dispatched": dispatched,
    }


def run_weekly_maintenance(
    base_dir: Path = BASE_DIR,
    bot: Optional[Any] = None,
    lang: str = "hybrid",
    now_utc: Optional[datetime] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Run Sunday API Contract Self-Check + 14-Day Suggest-Only Calibration + Weekly Review."""
    import calibration
    import data_contracts as dc
    import telegram_copilot as tc
    import trade_grader as tg

    base = Path(base_dir)
    ict = _ict_now(now_utc)
    wk = iso_week_key(ict)
    state = load_scheduler_state(base)
    if not force and not is_weekly_due(state, now_utc=now_utc):
        return {"ran": False, "reason": "not_due", "iso_week": wk}

    fixtures_res = dc.validate_fixtures_dir(base / "tests" / "fixtures")
    live_res = dc.validate_live_artifacts(base)
    contracts_ok = bool(fixtures_res.get("all_ok")) and all(v.get("ok") for v in live_res.values())

    swing_files = sorted((base / "reports").glob("swg_closed_*.csv"))
    calib = calibration.run_calibration(
        daytrade_journal=base / "reports" / "trade_journal.jsonl",
        validation_ledger=base / "data" / "paper_validation_trades.jsonl",
        swing_csv=swing_files[-1] if swing_files else None,
    )
    reports_dir = base / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    calib_path = reports_dir / "calibration_latest.json"
    calib_path.write_text(json.dumps(tg._json_safe(calib), indent=2, ensure_ascii=False), encoding="utf-8")

    report = tg.build_report(
        journal=base / "reports" / "trade_journal.jsonl",
        validation=base / "data" / "paper_validation_trades.jsonl",
        swing_csv=swing_files[-1] if swing_files else None,
    )
    review_text = tc.format_weekly_review(report, lang=lang)
    review_path = reports_dir / f"weekly_review_{wk.replace('-', '')}.md"
    review_path.write_text(review_text + "\n", encoding="utf-8")

    dispatched: List[Dict[str, Any]] = []
    if bot is not None and hasattr(bot, "dispatch_alert"):
        dispatched.append(bot.dispatch_alert("weekly_review", "routine", review_text))
        if not contracts_ok:
            dispatched.append(
                bot.dispatch_alert(
                    "contract_self_check_failed",
                    "critical",
                    f"SUNDAY SELF-CHECK FAIL ({wk}): API schema fixtures/live artifacts failed validation.",
                )
            )

    state["last_weekly_iso_week"] = wk
    state["last_weekly_run_utc"] = (now_utc or datetime.now(timezone.utc)).isoformat()
    state["last_weekly_contracts_ok"] = contracts_ok
    save_scheduler_state(state, base)
    return {
        "ran": True,
        "iso_week": wk,
        "contracts_ok": contracts_ok,
        "n_fixtures": fixtures_res.get("n_fixtures", 0),
        "calibration_path": str(calib_path),
        "calibration_auto_applied": calib.get("auto_applied", False),
        "review_path": str(review_path),
        "dispatched": dispatched,
    }


def run_due_jobs(
    base_dir: Path = BASE_DIR,
    bot: Optional[Any] = None,
    lang: str = "hybrid",
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Check and execute any due daily/weekly read-only maintenance jobs. Never raises."""
    out: Dict[str, Any] = {"daily": {"ran": False}, "weekly": {"ran": False}}
    try:
        out["daily"] = run_daily_maintenance(base_dir=base_dir, bot=bot, lang=lang, now_utc=now_utc, force=False)
    except Exception as exc:
        out["daily"] = {"ran": False, "error": str(exc)[:160]}
    try:
        out["weekly"] = run_weekly_maintenance(base_dir=base_dir, bot=bot, lang=lang, now_utc=now_utc, force=False)
    except Exception as exc:
        out["weekly"] = {"ran": False, "error": str(exc)[:160]}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    p = argparse.ArgumentParser(description="Read-only Copilot Daily Recap, >2R Post-Mortem & Sunday Self-Check")
    p.add_argument("--daily", action="store_true", help="Run daily EOD recap + post-mortem check")
    p.add_argument("--weekly", action="store_true", help="Run Sunday weekly review + contracts + calibration")
    p.add_argument("--force", action="store_true", help="Run even if outside scheduled window / already ran")
    p.add_argument("--lang", choices=["hybrid", "en", "mm"], default="hybrid")
    args = p.parse_args(argv)

    if not args.daily and not args.weekly:
        res = run_due_jobs(base_dir=BASE_DIR, lang=args.lang)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    out: Dict[str, Any] = {}
    if args.daily:
        out["daily"] = run_daily_maintenance(base_dir=BASE_DIR, lang=args.lang, force=args.force)
    if args.weekly:
        out["weekly"] = run_weekly_maintenance(base_dir=BASE_DIR, lang=args.lang, force=args.force)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
