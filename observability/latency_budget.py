"""
observability/latency_budget.py - per-stage latency budget tracker (Wave 2+, telemetry only).

Pipeline stages: bar close -> scan -> gate checks -> signal -> order submit -> fill confirm.
Pure bookkeeping; never touches the broker, never raises into callers.
Supports cross-process telemetry via an optional bounded JSONL file (`data/latency_budget.jsonl`)
so read-only monitors (`web_api.py`, `telegram_copilot.py`) observe live stages written by the bot.
When no live samples exist for `fill_confirm`, `summarize()` falls back to historical
`fill_latency_ms` values stored in reports/trade_journal.jsonl (read-only).
"""
from __future__ import annotations

import json
import statistics
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_JSONL_PATH = BASE_DIR / "data" / "latency_budget.jsonl"

STAGE_TARGETS_MS: Dict[str, float] = {
    "bar_close_to_scan": 1500.0,
    "gate_check": 500.0,
    "signal_eval": 1000.0,
    "order_submit": 1000.0,
    "fill_confirm": 3000.0,
    "total_pipeline": 5000.0,
}
DEGRADED_FACTOR = 1.5
_MAX_SAMPLES = 500
_MAX_JSONL_LINES = 2000


def _percentile(values, pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    k = (len(ordered) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


class LatencyBudgetTracker:
    def __init__(self, jsonl_path: Optional[Path] = None, journal_path: Optional[Path] = None):
        self._lock = threading.Lock()
        self._samples: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=_MAX_SAMPLES))
        self._jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._journal_path = Path(journal_path) if journal_path else BASE_DIR / "reports" / "trade_journal.jsonl"
        self._writes_since_trim = 0

    def record_stage(self, stage: str, duration_ms: float) -> None:
        try:
            value = float(duration_ms)
            if value != value or value < 0 or value in (float("inf"),):
                return
            stage_name = str(stage)
            with self._lock:
                self._samples[stage_name].append(value)
                if self._jsonl_path is not None:
                    self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self._jsonl_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"stage": stage_name, "ms": round(value, 2), "ts": round(time.time(), 3)}) + "\n")
                    self._writes_since_trim += 1
                    if self._writes_since_trim >= 250:
                        self._writes_since_trim = 0
                        self._trim_jsonl_locked()
        except Exception:
            pass

    def _trim_jsonl_locked(self) -> None:
        if self._jsonl_path is None or not self._jsonl_path.exists():
            return
        try:
            lines = self._jsonl_path.read_text(encoding="utf-8").splitlines()
            if len(lines) > _MAX_JSONL_LINES:
                keep = lines[-_MAX_SAMPLES * 2 :]
                tmp = self._jsonl_path.with_suffix(".jsonl.tmp")
                tmp.write_text("\n".join(keep) + "\n", encoding="utf-8")
                tmp.replace(self._jsonl_path)
        except Exception:
            pass

    def _load_jsonl_samples(self) -> Dict[str, List[float]]:
        out: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=_MAX_SAMPLES))
        if self._jsonl_path is None or not self._jsonl_path.exists():
            return {}
        try:
            with open(self._jsonl_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    stage = rec.get("stage")
                    v = rec.get("ms")
                    if stage and isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v >= 0:
                        out[str(stage)].append(float(v))
        except Exception:
            return {}
        return {k: list(v) for k, v in out.items()}

    def _historical_fill_latencies(self, limit: int = 300) -> list:
        out: list = []
        try:
            if self._journal_path.exists():
                with open(self._journal_path, encoding="utf-8") as fh:
                    for line in fh:
                        if '"fill_latency_ms"' not in line:
                            continue
                        try:
                            v = json.loads(line).get("fill_latency_ms")
                        except json.JSONDecodeError:
                            continue
                        if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v >= 0:
                            out.append(float(v))
        except Exception:
            return []
        return out[-limit:]

    def summarize(self) -> Dict[str, Any]:
        with self._lock:
            snapshot = {k: list(v) for k, v in self._samples.items()}
        disk_samples = self._load_jsonl_samples() if self._jsonl_path is not None else {}
        stages: Dict[str, Any] = {}
        for stage, target in STAGE_TARGETS_MS.items():
            values = snapshot.get(stage, [])
            source = "live"
            if not values and stage in disk_samples:
                values = disk_samples[stage]
                source = "live_jsonl"
            if not values and stage == "fill_confirm":
                values = self._historical_fill_latencies()
                source = "journal_history" if values else "live"
            if not values:
                stages[stage] = {"n": 0, "median_ms": None, "p95_ms": None, "target_ms": target, "status": "NO_DATA", "source": source}
                continue
            median = statistics.median(values)
            stages[stage] = {
                "n": len(values),
                "median_ms": round(median, 1),
                "p95_ms": round(_percentile(values, 0.95), 1),
                "target_ms": target,
                "status": "DEGRADED" if median > DEGRADED_FACTOR * target else "OK",
                "source": source,
            }
        worst = [s for s, v in stages.items() if v["status"] == "DEGRADED"]
        return {"stages": stages, "degraded_stages": worst, "overall": "DEGRADED" if worst else "OK"}


tracker = LatencyBudgetTracker(jsonl_path=DEFAULT_JSONL_PATH)
