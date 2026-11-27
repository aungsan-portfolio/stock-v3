"""
model_metrics.py - Per-symbol model metrics persistence + the signal-safety gate.

Phase 1 of the live-trading readiness plan (reports/LIVE_TRADING_IMPLEMENTATION_PLAN_MM.md):
"truthful validation and signal safety".

What it does:
  * Training (ai_engine / lstm_engine) writes per-symbol metrics + a train date to
    models/model_metrics.json (merged, so RF and LSTM entries coexist).
  * predictor.predict_all reads them through `evaluate_gate(symbol)` BEFORE issuing
    any BUY/SELL. A symbol whose metrics are MISSING, STALE, or BELOW the accuracy
    floor is forced to HOLD with a human-readable reason.

Design:
  * Fail-closed: no trusted metric => no trade (returns ok=False).
  * Pure stdlib + config only (no IBKR, no network, no heavy ML imports) so the
    gate is fast and offline-testable.
  * Thresholds live in config (MODEL_MIN_RF_ACCURACY, MODEL_MIN_RF_F1,
    MODEL_MAX_AGE_DAYS) and the gate can be master-disabled with MODEL_GATE_ENABLED.

The capability flags below are read by the `live-readiness` scorecard. They are
True because this gate is implemented AND covered by test_model_gate.py - per the
plan, a SUPPORTS_* flag is only ever True when its logic genuinely exists.
"""
from __future__ import annotations

from datetime import date as _REAL_DATE, datetime as _REAL_DATETIME
import datetime as _dt
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import config

logger = logging.getLogger(__name__)

# -- Live-readiness capability flags (Phase 1) --------------------------------
SUPPORTS_MODEL_PERFORMANCE_GATE = True   # accuracy/F1 floor enforced in predict path
SUPPORTS_MODEL_STALENESS_GATE = True     # max-age enforced in predict path


@dataclass(frozen=True)
class GateResult:
    """Outcome of the signal-safety gate for one symbol."""
    ok: bool
    reason: str
    status: str   # "ok" | "missing" | "stale" | "below_threshold" | "disabled"


def _path() -> Path:
    """Resolve the metrics file from config at call time (so tests can patch it)."""
    return Path(config.MODEL_METRICS_FILE)


def load_all() -> dict:
    """Load the whole metrics document: {"rf": {SYM: {...}}, "lstm": {SYM: {...}}}.

    Returns an empty dict on any error / missing file (fail-closed: the gate then
    treats every symbol as 'missing').
    """
    try:
        path = _path()
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        logger.warning("Could not read model metrics; treating as missing", exc_info=True)
        return {}


def _save_all(data: dict) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _session_today() -> _dt.date:
    """Return the current US/Eastern market date for timezone-consistent freshness checks."""
    if not isinstance(_dt.date, type) or _dt.date is not _REAL_DATE:
        return _dt.date.today()
    try:
        from strategies.session import now_eastern
        et_now = now_eastern()
        if et_now is not None:
            return et_now.date() if isinstance(et_now, _REAL_DATETIME) else et_now
    except Exception:
        pass
    return _dt.date.today()


def _today_iso() -> str:
    return _session_today().isoformat()


def save_rf_metrics(results: dict, trained_at: str | None = None) -> None:
    """Persist RF training metrics, merging with any existing LSTM entries.

    `results` is StockRFEngine.train()'s return value: {symbol: {test_acc, test_f1,
    oob_score, n_samples, ...}}. Never raises (persistence must not break training).
    """
    try:
        trained_at = trained_at or _today_iso()
        data = load_all()
        rf = data.setdefault("rf", {})
        for sym, m in (results or {}).items():
            m = m or {}
            rf[str(sym).upper()] = {
                "accuracy": _to_float(m.get("test_acc")),
                "f1": _to_float(m.get("test_f1")),
                "oob": _to_float(m.get("oob_score")),
                # Edge-detection metrics (None when undefined; additive — older
                # readers ignore them, the gate only consults them when its floor
                # is enabled). See eval_metrics.py / ai_engine.StockRFEngine.train.
                "auc": _opt_float(m.get("auc")),
                "pr_auc": _opt_float(m.get("pr_auc")),
                "brier": _opt_float(m.get("brier")),
                "precision_at_buy": _opt_float(m.get("precision_at_buy")),
                "holdout_auc": _opt_float(m.get("holdout_auc")),
                "n_samples": int(m.get("n_samples", 0) or 0),
                "trained_at": trained_at,
            }
        _save_all(data)
        logger.info("Persisted RF metrics for %d symbol(s) -> %s", len(results or {}), _path())
    except Exception:
        logger.warning("Could not persist RF model metrics", exc_info=True)


def save_lstm_metrics(results: dict, trained_at: str | None = None) -> None:
    """Persist LSTM training metrics, merging with any existing RF entries.

    `results` is StockLSTMEngine.train()'s return value: {symbol: {best_val_loss,
    n_train_seq, ...}}. Never raises.
    """
    try:
        trained_at = trained_at or _today_iso()
        data = load_all()
        lstm = data.setdefault("lstm", {})
        for sym, m in (results or {}).items():
            m = m or {}
            lstm[str(sym).upper()] = {
                "best_val_loss": _to_float(m.get("best_val_loss")),
                "best_val_auc": _opt_float(m.get("best_val_auc")),
                "n_train_seq": int(m.get("n_train_seq", 0) or 0),
                "trained_at": trained_at,
            }
        _save_all(data)
        logger.info("Persisted LSTM metrics for %d symbol(s) -> %s", len(results or {}), _path())
    except Exception:
        logger.warning("Could not persist LSTM model metrics", exc_info=True)


def metrics_for(symbol: str) -> dict:
    """Return {"rf": {...}|None, "lstm": {...}|None} for a symbol (read-only)."""
    sym = str(symbol).upper()
    data = load_all()
    return {
        "rf": (data.get("rf", {}) or {}).get(sym),
        "lstm": (data.get("lstm", {}) or {}).get(sym),
    }


def evaluate_gate(
    symbol: str,
    now: "Union[_dt.date, _dt.datetime, None]" = None,
    required_models: "list[str] | tuple[str, ...] | set[str] | None" = None,
) -> GateResult:
    """Decide whether `symbol` is safe to trade based on persisted model metrics.

    Every persisted model (`rf`, `lstm`) is checked individually for train-date
    freshness so a fresh retrain of one model cannot mask a stale peer. When
    `required_models` is provided, every named model must also have persisted
    metrics present.

    Order of checks (fail-closed):
      1. gate disabled             -> ok (explicitly opted out via config)
      2. no metrics / missing req  -> HOLD (status "missing")
      3. missing train date        -> HOLD (status "missing")
      4. any present model stale   -> HOLD (status "stale")
      5. RF accuracy < floor       -> HOLD (status "below_threshold")
      6. RF F1 / AUC < floor (opt) -> HOLD (status "below_threshold")
      7. LSTM AUC < floor (opt)    -> HOLD (status "below_threshold")
      8. otherwise                 -> ok
    """
    if not bool(getattr(config, "MODEL_GATE_ENABLED", True)):
        return GateResult(True, "model gate disabled (MODEL_GATE_ENABLED=False)", "disabled")

    sym = str(symbol).upper()
    m = metrics_for(sym)
    rf, lstm = m["rf"], m["lstm"]

    if not rf and not lstm:
        return GateResult(False, f"no persisted model metrics for {sym} (run `train`)", "missing")

    if required_models is not None:
        missing_req = []
        seen_req = set()
        for name in required_models:
            key = str(name).strip().lower()
            if key in ("rf", "lstm") and key not in seen_req:
                seen_req.add(key)
                if m.get(key) is None:
                    missing_req.append(key.upper())
        if missing_req:
            return GateResult(
                False,
                f"{sym} missing required model metrics: {', '.join(missing_req)} (run `train`)",
                "missing",
            )

    # -- staleness checked independently for every present model --
    present = [(label, entry) for label, entry in (("RF", rf), ("LSTM", lstm)) if entry is not None]
    if isinstance(now, _REAL_DATETIME):
        now = now.date()
    now = now or _session_today()
    max_age = int(getattr(config, "MODEL_MAX_AGE_DAYS", 30))
    missing_dates = []
    stale_reasons = []
    for label, entry in present:
        d = _parse_date(entry.get("trained_at"))
        if d is None:
            missing_dates.append(label)
            continue
        age_days = (now - d).days
        if age_days > max_age:
            stale_reasons.append(f"{label} trained {age_days}d ago > max {max_age}d")

    if missing_dates:
        if len(missing_dates) == len(present):
            return GateResult(False, f"{sym} model metrics have no train date", "missing")
        return GateResult(
            False,
            f"{sym} {'/'.join(missing_dates)} model metrics have no train date",
            "missing",
        )
    if stale_reasons:
        return GateResult(
            False,
            f"{sym} model stale: {'; '.join(stale_reasons)}",
            "stale",
        )

    # -- performance floor (RF accuracy / optional F1) --
    if rf is not None:
        floor = float(getattr(config, "MODEL_MIN_RF_ACCURACY", 0.50))
        acc = rf.get("accuracy")
        if acc is None or (isinstance(acc, float) and math.isnan(acc)):
            return GateResult(False, f"{sym} RF accuracy missing", "missing")
        if float(acc) < floor:
            return GateResult(
                False, f"{sym} RF accuracy {float(acc):.3f} < floor {floor:.3f}", "below_threshold"
            )
        f1_floor = float(getattr(config, "MODEL_MIN_RF_F1", 0.0))
        if f1_floor > 0:
            f1 = rf.get("f1")
            if f1 is None or (isinstance(f1, float) and math.isnan(f1)) or float(f1) < f1_floor:
                return GateResult(
                    False, f"{sym} RF F1 {f1} < floor {f1_floor:.3f}", "below_threshold"
                )

        # Optional ROC-AUC floor (default 0.0 = disabled). AUC matches how the bot
        # acts (it trades the confident tail), so this is the right knob to demand
        # real ranking skill once models clear it. Fail-closed: missing => block.
        auc_floor = float(getattr(config, "MODEL_MIN_RF_AUC", 0.0))
        if auc_floor > 0:
            auc = rf.get("auc")
            if auc is None or (isinstance(auc, float) and math.isnan(auc)) or float(auc) < auc_floor:
                return GateResult(
                    False, f"{sym} RF AUC {auc} < floor {auc_floor:.3f}", "below_threshold"
                )

    # -- LSTM AUC floor (optional, default 0.0 = disabled) --
    if lstm is not None:
        lstm_auc_floor = float(getattr(config, "MODEL_MIN_LSTM_AUC", 0.0))
        if lstm_auc_floor > 0:
            lstm_auc = lstm.get("best_val_auc")
            if lstm_auc is not None and not (isinstance(lstm_auc, float) and math.isnan(lstm_auc)):
                if float(lstm_auc) < lstm_auc_floor:
                    return GateResult(
                        False,
                        f"{sym} LSTM AUC {lstm_auc} < floor {lstm_auc_floor:.3f}",
                        "below_threshold",
                    )

    return GateResult(True, "ok", "ok")


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _opt_float(value):
    """Like _to_float but preserves None as None (so 'metric not computed' stays
    distinct from a real value and from NaN in the persisted JSON)."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_date(value) -> "_dt.date | None":
    if not value:
        return None
    try:
        return _dt.date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        return None
