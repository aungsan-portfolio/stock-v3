"""risk_state.py — Simple per-day safety state for paper trading.

This module is intentionally small and file-backed so the bot can enforce a
basic max-daily-trades cap across repeated runs of `python main.py paper`.
It does not connect to IBKR and does not place orders.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
from pathlib import Path

import config

logger = logging.getLogger(__name__)

def _get_state_path() -> Path:
    """Dynamically resolve daily risk state file against config.LOG_DIR or patched _STATE_PATH."""
    override = globals().get("_STATE_PATH_OVERRIDE")
    if override is not None:
        return Path(override)
    cur_attr = globals().get("_STATE_PATH")
    init_attr = globals().get("_INITIAL_STATE_PATH")
    if cur_attr is not None and init_attr is not None and Path(cur_attr) != Path(init_attr):
        return Path(cur_attr)
    return Path(config.LOG_DIR) / "daily_risk_state.json"

_STATE_PATH = _get_state_path()
_INITIAL_STATE_PATH = _STATE_PATH


def _today() -> str:
    return _dt.date.today().isoformat()


def _load() -> dict:
    try:
        path = _get_state_path()
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("Could not read daily risk state; starting fresh", exc_info=True)
        return {}


def _save(state: dict) -> None:
    path = _get_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def trades_today(day: str | None = None) -> int:
    day = day or _today()
    return int(_load().get(day, {}).get("trades", 0))


def can_open_more(day: str | None = None) -> bool:
    return trades_today(day) < int(config.MAX_DAILY_TRADES)


def record_trade(day: str | None = None) -> int:
    day = day or _today()
    state = _load()
    state.setdefault(day, {})
    state[day]["trades"] = int(state[day].get("trades", 0)) + 1
    _save(state)
    return int(state[day]["trades"])


def loss_breached(start_equity: float, current_equity: float) -> bool:
    """Return True when the configured daily loss limit has been exceeded."""
    limit = getattr(config, "MAX_DAILY_LOSS_SWING", getattr(config, "MAX_DAILY_LOSS_USD", 150.0))
    return (float(start_equity) - float(current_equity)) >= float(limit)


# ── Phase 3 (H1): start-of-day equity snapshot for the daily-loss kill-switch ──
def snapshot_start_of_day_equity(equity: float, day: str | None = None) -> float:
    """Persist the start-of-day NetLiquidation ONCE per date (restart-safe).

    Idempotent: if a positive snapshot already exists for the day it is kept, so
    a mid-day restart does not reset the baseline. A non-positive/invalid equity
    is ignored (no snapshot written). Returns the stored value (0.0 if none).
    """
    day = day or _today()
    state = _load()
    rec = state.setdefault(day, {})
    existing = float(rec.get("start_equity", 0.0) or 0.0)
    if existing <= 0:
        try:
            val = float(equity)
        except (TypeError, ValueError):
            val = 0.0
        if val > 0:
            rec["start_equity"] = val
            _save(state)
    return float(state.get(day, {}).get("start_equity", 0.0) or 0.0)


def start_of_day_equity(day: str | None = None) -> float:
    """Return the persisted start-of-day equity for the day (0.0 if none)."""
    day = day or _today()
    return float(_load().get(day, {}).get("start_equity", 0.0) or 0.0)


def daily_loss_blocked(current_equity: float, day: str | None = None) -> bool:
    """True when today's loss vs the persisted start-of-day equity breaches the
    cap (H1). Returns False when no valid snapshot exists yet -- the caller is
    responsible for snapshotting at connect time; absent a baseline we cannot
    claim a breach (fail-open for the *block* decision, never for protection).
    """
    start = start_of_day_equity(day)
    if start <= 0:
        return False
    return loss_breached(start, current_equity)
