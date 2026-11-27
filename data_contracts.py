#!/usr/bin/env python3
"""
data_contracts.py - Wave 2 schema contracts for external / persisted payloads.

Purpose: if Alpaca, yfinance or one of our own ledgers silently renames/drops a field,
or starts returning None / NaN / inf, we want a loud, testable failure instead of a
silent 0.0. Raw sample payloads live in tests/fixtures/*.json (sanitized); each
fixture file is named after the contract it must satisfy.

Pure stdlib, offline, read-only. Never touches the broker.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).parent
DEFAULT_FIXTURES_DIR = BASE_DIR / "tests" / "fixtures"

# kinds: str | num (int/float, finite, not bool) | num_str (str parsable to finite float)
#        bool | list | dict
CONTRACTS: Dict[str, Dict[str, str]] = {
    "alpaca_quote": {
        "symbol": "str", "bid_price": "num", "ask_price": "num",
        "bid_size": "num", "ask_size": "num", "timestamp": "str",
    },
    "alpaca_bar_5m": {
        "symbol": "str", "timestamp": "str", "open": "num", "high": "num",
        "low": "num", "close": "num", "volume": "num",
    },
    "alpaca_account": {
        "status": "str", "equity": "num_str", "last_equity": "num_str",
        "cash": "num_str", "buying_power": "num_str",
    },
    "yfinance_history_row": {
        "Open": "num", "High": "num", "Low": "num", "Close": "num", "Volume": "num",
    },
    "preflight_report": {
        "run_id": "str", "stage": "str", "timestamp": "str", "decision": "str",
        "entry_allowed": "bool", "status": "str", "gates": "list",
        "critical_pass": "num", "critical_fail": "num",
    },
    "trade_closed_record": {
        "timestamp": "str", "event_type": "str", "symbol": "str", "side": "str",
        "strategy": "str", "qty": "num", "entry_price": "num", "exit_price": "num",
        "pnl": "num", "exit_reason": "str",
    },
    "swing_closed_row": {
        "symbol": "str", "strategy": "str", "entry_cid": "str", "qty": "num_str",
        "entry_time": "str", "entry_price": "num_str", "exit_time": "str",
        "exit_price": "num_str", "exit_type": "str", "realized_pnl": "num_str",
    },
    "news_item": {
        "symbol": "str", "headline": "str", "source": "str", "published_at": "str",
    },
}


@dataclass
class ContractResult:
    contract_name: str
    ok: bool
    missing_fields: List[str] = field(default_factory=list)
    invalid_types: List[str] = field(default_factory=list)
    source: str = ""


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_kind(value: Any, kind: str) -> bool:
    if kind == "str":
        return isinstance(value, str) and value.strip() != ""
    if kind == "num":
        return _finite_number(value)
    if kind == "num_str":
        if _finite_number(value):
            return True
        if isinstance(value, str):
            try:
                return math.isfinite(float(value))
            except ValueError:
                return False
        return False
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "list":
        return isinstance(value, list)
    if kind == "dict":
        return isinstance(value, dict)
    return False


def validate_payload(contract_name: str, payload: Any, source: str = "") -> ContractResult:
    """Fail-closed validation: unknown contract, non-dict payload, missing/None/NaN/inf -> not ok."""
    spec = CONTRACTS.get(contract_name)
    if spec is None:
        return ContractResult(contract_name, False, [], [f"unknown_contract:{contract_name}"], source)
    if not isinstance(payload, dict):
        return ContractResult(contract_name, False, list(spec), ["payload_not_dict"], source)
    missing, invalid = [], []
    for name, kind in spec.items():
        if name not in payload:
            missing.append(name)
        elif not _check_kind(payload[name], kind):
            invalid.append(f"{name}:{kind}")
    return ContractResult(contract_name, not missing and not invalid, missing, invalid, source)


def validate_fixtures_dir(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> Dict[str, Any]:
    """Validate every fixture file against the contract named by its stem.

    Returns {"all_ok": bool, "results": {filename: {...ContractResult...}}, "n_fixtures": int}.
    A fixture whose stem is not a known contract is reported as a failure only if it is
    named like a contract; free-form fixtures (e.g. injection_news_headline.json) are
    validated against the `news_item` contract.
    """
    fixtures_dir = Path(fixtures_dir)
    results: Dict[str, Any] = {}
    if not fixtures_dir.is_dir():
        return {"all_ok": False, "results": {}, "n_fixtures": 0, "error": f"missing_dir:{fixtures_dir}"}
    for path in sorted(fixtures_dir.glob("*.json")):
        stem = path.stem
        contract = stem if stem in CONTRACTS else ("news_item" if "news" in stem else None)
        if contract is None:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            results[path.name] = asdict(ContractResult(contract, False, [], [f"unreadable:{exc}"], path.name))
            continue
        results[path.name] = asdict(validate_payload(contract, payload, source=path.name))
    return {
        "all_ok": bool(results) and all(r["ok"] for r in results.values()),
        "results": results,
        "n_fixtures": len(results),
    }


def validate_live_artifacts(base_dir: Path = BASE_DIR) -> Dict[str, Any]:
    """Informational: validate the real preflight report on disk (never raises)."""
    out: Dict[str, Any] = {}
    p = Path(base_dir) / "reports" / "preflight_report.json"
    if p.exists():
        try:
            out["preflight_report.json"] = asdict(
                validate_payload("preflight_report", json.loads(p.read_text(encoding="utf-8")), source=str(p))
            )
        except Exception as exc:
            out["preflight_report.json"] = asdict(ContractResult("preflight_report", False, [], [f"unreadable:{exc}"], str(p)))
    return out


def main() -> int:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    res = validate_fixtures_dir()
    for name, r in res["results"].items():
        flag = "PASS" if r["ok"] else "FAIL"
        extra = "" if r["ok"] else f" missing={r['missing_fields']} invalid={r['invalid_types']}"
        print(f"  [{flag}] {name:<34} -> {r['contract_name']}{extra}")
    for name, r in validate_live_artifacts().items():
        print(f"  [{'PASS' if r['ok'] else 'WARN'}] (live) {name}")
    print(f"  fixtures={res['n_fixtures']} all_ok={res['all_ok']}")
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
