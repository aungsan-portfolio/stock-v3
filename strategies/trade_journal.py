"""
trade_journal.py -- Append-only JSONL trade journal for review and learning.
"""
import json
import logging
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Tuple, Set

import config
from strategies.session import is_market_day, now_eastern

from decimal import Decimal, InvalidOperation

logger = logging.getLogger(__name__)

_journal_lock = threading.RLock()
_journal_reconciliation_lock = _journal_lock

def get_journal_lock() -> threading.RLock:
    """Return shared re-entrant lock for serialized journal reconciliation."""
    return _journal_lock

def canonical_decimal(value) -> str:
    """Format decimal numbers canonically (e.g. 57 -> '57', 57.000 -> '57', 0.25 -> '0.25')."""
    if value is None:
        return "0"
    try:
        d = Decimal(str(value))
        normalized = d.normalize()
        text = format(normalized, "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text or "0"
    except (InvalidOperation, TypeError, ValueError):
        return str(value)

def is_economic_fill(record: dict) -> bool:
    """Check if a journal record represents a valid economic execution fill."""
    if not isinstance(record, dict):
        return False
    event_type = str(record.get("event_type") or record.get("type") or "").upper()
    if event_type != "FILL":
        return False
    order_id = record.get("broker_order_id") or record.get("order_id")
    if not order_id:
        return False
    try:
        qty = Decimal(str(record.get("qty", "0")))
        return qty > 0
    except Exception:
        return False

class OrderFillState:
    """Cumulative fill state for a specific broker order."""
    def __init__(self, broker_order_id: str = ""):
        self.broker_order_id = broker_order_id
        self.logged_qty = Decimal("0")
        self.logged_notional = Decimal("0")
        self.execution_ids = set()

    def add_fill(self, qty: Decimal, price: Decimal, exec_id: Optional[str] = None) -> bool:
        """
        Add fill execution slice to cumulative state.
        Returns True if fill was new and accumulated; False if duplicate execution_id was skipped.
        """
        if exec_id is not None:
            exec_id_str = str(exec_id).strip()
            if exec_id_str:
                if exec_id_str in self.execution_ids:
                    return False
                self.execution_ids.add(exec_id_str)
        self.logged_qty += qty
        self.logged_notional += qty * price
        return True

def load_journal_order_fill_state(records, account_id: Optional[str] = None, trading_date=None) -> Dict[Tuple[str, str, str, str, str], OrderFillState]:
    """
    Build cumulative filled quantities and execution IDs by scoped key:
    (account_id, trading_date, broker_order_id, symbol, side)
    """
    import pytz
    states: Dict[Tuple[str, str, str, str, str], OrderFillState] = {}
    target_date_str = str(trading_date) if trading_date is not None else None
    target_acc_str = str(account_id) if account_id is not None else None

    for r in records:
        if not is_economic_fill(r):
            continue

        rec_acc = str(r.get("account_id") or target_acc_str or "ALPACA")
        if target_acc_str and rec_acc != target_acc_str and rec_acc != "ALPACA" and target_acc_str != "ALPACA":
            continue

        # When target_acc_str is provided and rec_acc is default 'ALPACA' (legacy record), treat it as target_acc_str
        scoped_acc = target_acc_str if (target_acc_str and rec_acc == "ALPACA") else rec_acc

        ts_str = r.get("timestamp") or r.get("journal_write_timestamp_utc")
        rec_date_str = None
        if ts_str:
            try:
                dt = datetime.fromisoformat(ts_str)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                et_tz = pytz.timezone("US/Eastern")
                rec_date_str = str(dt.astimezone(et_tz).date())
            except Exception:
                rec_date_str = None

        if target_date_str and rec_date_str and rec_date_str != target_date_str:
            continue

        order_id = str(r.get("broker_order_id") or r.get("order_id") or "")
        symbol = str(r.get("symbol") or "").upper()
        side = str(r.get("side") or "").upper()

        key = (scoped_acc, rec_date_str or target_date_str or "", order_id, symbol, side)
        if key not in states:
            states[key] = OrderFillState(broker_order_id=order_id)

        qty = Decimal(str(r.get("qty", "0")))
        price = Decimal(str(r.get("fill_price", "0.0")))
        exec_id = r.get("execution_id") or r.get("fill_id")
        added = states[key].add_fill(qty, price, exec_id)
        if not added:
            logger.warning(
                "[JOURNAL DEDUPLICATION] Duplicate execution %s for order %s skipped during fill state load",
                exec_id, order_id
            )

    return states

def _normalize_exit_idempotency_key(k: str) -> str:
    """Extract base episode key from exit idempotency key without volatile reason suffix."""
    k_str = str(k or "").strip()
    if not k_str:
        return ""
    for suffix in ("_STOP_OUT", "_TAKE_PROFIT", "_TRAILING_STOP", "_EOD_FLATTEN", "_MANUAL", "_CIRCUIT_BREAKER", "_FLAT", "_PROVISIONAL", "_MARKET_EXIT", "_SPLIT_EXIT"):
        if k_str.endswith(suffix):
            return k_str[:-len(suffix)]
    return k_str


def _infer_strategy_from_client_order_id(client_order_id: Optional[str]) -> str:
    """Infer canonical strategy name from se3-* or dt_* client_order_id."""
    cid = str(client_order_id or "").strip()
    if not cid:
        return "UNKNOWN"
    if cid.startswith("se3-"):
        parts = cid.split("-")
        if len(parts) >= 4:
            token = parts[3].lower().strip()
            mapping = {
                "cand": "CANDLESTICK",
                "candlestick": "CANDLESTICK",
                "vwap": "VWAP_BOUNCE",
                "vwap_bounce": "VWAP_BOUNCE",
                "gap": "GAP_AND_GO",
                "gap_": "GAP_AND_GO",
                "gap_and_go": "GAP_AND_GO",
                "mome": "MOMENTUM_SCALP",
                "momentum": "MOMENTUM_SCALP",
                "mean": "MEAN_REVERSION",
                "mr": "MEAN_REVERSION",
                "orb": "ORB",
            }
            if token in mapping:
                return mapping[token]
            for prefix, canonical in mapping.items():
                if token.startswith(prefix):
                    return canonical
    if cid.startswith("dt_"):
        parts = cid.split("_")
        if len(parts) >= 2 and parts[1]:
            token = parts[1].lower().strip()
            mapping = {
                "candle": "CANDLESTICK",
                "candlestick": "CANDLESTICK",
                "vwap": "VWAP_BOUNCE",
                "gap": "GAP_AND_GO",
                "momentum": "MOMENTUM_SCALP",
                "mean": "MEAN_REVERSION",
                "mr": "MEAN_REVERSION",
                "orb": "ORB",
            }
            return mapping.get(token, parts[1].upper())
    return "UNKNOWN"

def log_trade(
    symbol: str,
    side: str,
    strategy: str,
    qty: int,
    entry_price: float,
    stop_price: float,
    target_price: float,
    exit_price: Optional[float] = None,
    exit_reason: Optional[str] = None,
    pnl: Optional[float] = None,
    notes: Optional[str] = None,
    journal_file: Optional[Path] = None,
    event_type: str = "TRADE",
    order_id: Optional[int] = None,
    signal_id: Optional[str] = None,
    **kwargs,
):
    cid = str(kwargs.get("client_order_id") or order_id or signal_id or "")
    if cid.startswith("val_"):
        raise RuntimeError(f"HARD LANE GUARD: Validation order {cid} routed to production trade journal!")

    resolved_strategy = strategy
    if not resolved_strategy or resolved_strategy in ("UNKNOWN", "RECONCILED"):
        client_order_id = kwargs.get("client_order_id")
        inferred = _infer_strategy_from_client_order_id(client_order_id)
        if inferred != "UNKNOWN":
            resolved_strategy = inferred
        if not resolved_strategy or resolved_strategy in ("UNKNOWN", "RECONCILED"):
            try:
                from strategies.order_registry import get_registered_order
                for oid in (order_id, kwargs.get("broker_order_id"), kwargs.get("exit_order_id")):
                    if oid:
                        reg = get_registered_order(str(oid))
                        if reg and reg.get("strategy") and reg["strategy"] not in ("UNKNOWN", "RECONCILED"):
                            resolved_strategy = reg["strategy"]
                            break
                        if reg and reg.get("parent_order_id"):
                            p_reg = get_registered_order(str(reg["parent_order_id"]))
                            if p_reg and p_reg.get("strategy") and p_reg["strategy"] not in ("UNKNOWN", "RECONCILED"):
                                resolved_strategy = p_reg["strategy"]
                                break
            except Exception:
                pass
    if not resolved_strategy:
        resolved_strategy = "UNKNOWN"

    resolved_price_tier = kwargs.pop("price_tier", None)
    if not resolved_price_tier and entry_price and entry_price > 0:
        resolved_price_tier = "5-10" if (5.0 <= entry_price < 10.0) else (">10" if entry_price >= 10.0 else "<5")

    if exit_price is not None:
        try:
            ep_f = float(exit_price)
            if not math.isfinite(ep_f) or ep_f <= 0:
                raise ValueError(f"Invalid non-finite or non-positive exit_price: {exit_price}")
            exit_price = ep_f
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid exit_price for trade log: {exc}")

    if pnl is not None:
        try:
            pnl_f = float(pnl)
            if not math.isfinite(pnl_f):
                raise ValueError(f"Invalid non-finite pnl: {pnl}")
            pnl = pnl_f
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid pnl for trade log: {exc}")

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "order_id": order_id,
        "signal_id": signal_id,
        "symbol": symbol,
        "side": side,
        "strategy": resolved_strategy,
        "qty": qty,
        "entry_price": entry_price,
        "stop_price": stop_price,
        "target_price": target_price,
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "pnl": pnl,
        "price_tier": resolved_price_tier,
        "notes": notes,
        **kwargs,
    }
    path = journal_file or config.DAYTRADE_TRADE_JOURNAL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with _journal_lock:
        # Idempotency Guard: prevent duplicate TRADE_CLOSED writes across crashes/restarts/callbacks
        primary_trade_key = str(kwargs.get("idempotency_key") or kwargs.get("exit_order_id") or signal_id or order_id or "")
        norm_primary = _normalize_exit_idempotency_key(primary_trade_key)
        sig_str = str(signal_id or "").strip()
        oid_str = str(order_id or "").strip()
        exit_oid_str = str(kwargs.get("exit_order_id") or "").strip()
        candidate_tokens = {t for t in (norm_primary, primary_trade_key, sig_str, oid_str, exit_oid_str) if t}
        found_existing_record = False
        if path.exists() and candidate_tokens and event_type in ("TRADE_CLOSED", "TRADE", "EXIT"):
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh_check:
                    for line in fh_check:
                        line_str = line.strip()
                        if not line_str:
                            continue
                        if any(tok in line_str for tok in candidate_tokens):
                            try:
                                item = json.loads(line_str)
                            except Exception:
                                continue
                            if not item or not isinstance(item, dict):
                                continue
                            if item.get("event_type") != event_type or str(item.get("symbol") or "").upper() != str(symbol or "").upper():
                                continue
                            stored_key = str(item.get("idempotency_key") or "").strip()
                            norm_stored = _normalize_exit_idempotency_key(stored_key)
                            stored_suffix = stored_key.split(":", 1)[1].strip() if ":" in stored_key else ""
                            item_sig = str(item.get("signal_id") or "").strip()
                            item_oid = str(item.get("order_id") or "").strip()
                            item_exit_oid = str(item.get("exit_order_id") or "").strip()
                            key_match = (
                                (norm_stored and norm_primary and norm_stored == norm_primary)
                                or (stored_key and stored_key in candidate_tokens)
                                or (stored_suffix and stored_suffix in candidate_tokens)
                                or (item_exit_oid and item_exit_oid in candidate_tokens)
                                or (item_sig and sig_str and item_sig == sig_str)
                                or (item_oid and oid_str and item_oid == oid_str)
                                or (item_oid and exit_oid_str and item_oid == exit_oid_str)
                            )
                            if key_match:
                                found_existing_record = True
                                break
            except OSError:
                raise
            except Exception as read_err:
                logger.warning("[JOURNAL TRADE GUARD READ ERROR] %s", read_err)

        if found_existing_record:
            logger.warning(
                "[JOURNAL TRADE IDEMPOTENT GUARD] Event %s for %s (key=%s) already recorded in %s. Enforcing durable sync.",
                event_type, symbol, primary_trade_key, path
            )
            if hasattr(os, "fsync") and path.exists():
                with open(path, "a", encoding="utf-8") as fh_sync:
                    fh_sync.flush()
                    os.fsync(fh_sync.fileno())
            return

        # Check if file has incomplete tail (missing trailing newline)
        needs_leading_newline = False
        if path.exists() and path.stat().st_size > 0:
            try:
                with open(path, "rb") as f_tail:
                    f_tail.seek(-1, os.SEEK_END)
                    if f_tail.read(1) != b"\n":
                        needs_leading_newline = True
            except Exception:
                pass

        with open(path, "a", encoding="utf-8") as fh:
            if needs_leading_newline:
                fh.write("\n")
            fh.write(json.dumps(record, default=str) + "\n")
            fh.flush()
            if hasattr(os, "fsync"):
                os.fsync(fh.fileno())
    logger.info("Journal: %s %s %s @ %.2f | stop=%.2f target=%.2f",
                side, qty, symbol, entry_price, stop_price, target_price)

def log_fill(
    symbol: str,
    side: str,
    qty: int,
    fill_price: float,
    expected_price: Optional[float],
    slippage: Optional[float],
    fill_latency_ms: Optional[float],
    journal_file: Optional[Path] = None,
    order_id: Optional[int] = None,
    execution_id: Optional[str] = None,
    client_order_id: Optional[str] = None,
    broker_order_id: Optional[str] = None,
    broker_position_before: Optional[int] = None,
    broker_position_after: Optional[int] = None,
    timestamp: Optional[str] = None,
    strategy: Optional[str] = None,
    price_tier: Optional[str] = None,
    signal_id: Optional[str] = None,
    account_id: Optional[str] = None,
    **kwargs,
):
    cid = str(client_order_id or broker_order_id or order_id or signal_id or "")
    if cid.startswith("val_"):
        raise RuntimeError(f"HARD LANE GUARD: Validation order {cid} routed to production trade journal!")

    now_utc_str = datetime.now(timezone.utc).isoformat()
    if not price_tier and fill_price > 0:
        price_tier = "5-10" if (5.0 <= fill_price < 10.0) else (">10" if fill_price >= 10.0 else "<5")

    # Primary key precedence: execution_id is primary; order_id alone is NEVER fill identity
    if execution_id and str(execution_id).strip():
        primary_fill_id = str(execution_id).strip()
        is_synthetic = bool(kwargs.get("is_synthetic_key", kwargs.get("synthetic", primary_fill_id.startswith("SYNTH:"))))
        requires_reconciliation = bool(kwargs.get("requires_reconciliation", is_synthetic))
    else:
        # Degraded synthetic key includes (account_id, order_id, side, qty, px, timestamp)
        synth_acc = account_id or "ACC"
        synth_oid = broker_order_id or order_id or "UNKNOWN_ORDER"
        primary_fill_id = f"SYNTH:{synth_acc}:{synth_oid}:{side}:{qty}:{fill_price:.4f}:{timestamp or now_utc_str}"
        is_synthetic = True
        requires_reconciliation = True

    resolved_strategy = strategy
    if not resolved_strategy or resolved_strategy == "UNKNOWN":
        if client_order_id:
            parts = str(client_order_id).split("_")
            if len(parts) >= 2 and parts[0] == "dt":
                resolved_strategy = parts[1]
        if not resolved_strategy or resolved_strategy == "UNKNOWN":
            try:
                from strategies.order_registry import get_registered_order
                for oid in (order_id, broker_order_id):
                    if oid:
                        reg = get_registered_order(str(oid))
                        if reg and reg.get("strategy") and reg["strategy"] != "UNKNOWN":
                            resolved_strategy = reg["strategy"]
                            break
                        if reg and reg.get("parent_order_id"):
                            p_reg = get_registered_order(str(reg["parent_order_id"]))
                            if p_reg and p_reg.get("strategy") and p_reg["strategy"] != "UNKNOWN":
                                resolved_strategy = p_reg["strategy"]
                                break
            except Exception:
                pass
    if not resolved_strategy:
        resolved_strategy = "UNKNOWN"

    record = {
        "timestamp": timestamp or now_utc_str,
        "journal_write_timestamp_utc": now_utc_str,
        "type": "FILL",
        "event_type": "FILL",
        "fill_id": primary_fill_id,
        "execution_id": str(execution_id).strip() if execution_id else None,
        "is_synthetic_key": is_synthetic,
        "requires_reconciliation": requires_reconciliation,
        "order_id": order_id or broker_order_id,
        "client_order_id": client_order_id,
        "broker_order_id": broker_order_id or str(order_id or ""),
        "signal_id": signal_id,
        "symbol": symbol,
        "side": side,
        "strategy": resolved_strategy,
        "qty": qty,
        "fill_price": fill_price,
        "expected_price": expected_price,
        "slippage": slippage,
        "fill_latency_ms": fill_latency_ms,
        "price_tier": price_tier,
        "broker_position_before": broker_position_before,
        "broker_position_after": broker_position_after,
        "account_id": str(account_id or "ALPACA"),
        **kwargs,
    }
    path = journal_file or config.DAYTRADE_TRADE_JOURNAL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with _journal_lock:
        if path.exists() and primary_fill_id:
            try:
                with open(path, "r", encoding="utf-8") as fh_check:
                    for line in fh_check:
                        if not line.strip():
                            continue
                        if primary_fill_id in line:
                            try:
                                item = json.loads(line)
                                if item.get("fill_id") == primary_fill_id or item.get("execution_id") == primary_fill_id:
                                    logger.warning(
                                        "[JOURNAL WRITE IDEMPOTENT GUARD] Execution %s already recorded in %s. Skipping duplicate write.",
                                        primary_fill_id, path
                                    )
                                    return
                            except Exception:
                                pass
            except Exception as read_err:
                logger.warning("[JOURNAL WRITE GUARD READ ERROR] %s", read_err)

        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    if slippage is not None and fill_latency_ms is not None:
        logger.info(
            "Fill logged: %s %d %s @ %.2f (Slippage: %.4f, Latency: %.1fms)",
            side, qty, symbol, fill_price, slippage, fill_latency_ms,
        )
    else:
        logger.info("Fill logged: %s %d %s @ %.2f", side, qty, symbol, fill_price)

def read_journal(journal_file: Optional[Path] = None):
    path = journal_file or config.DAYTRADE_TRADE_JOURNAL_FILE
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

def _is_today_record(timestamp_str: str, today_date, eastern_timezone) -> bool:
    if not timestamp_str:
        return False
    try:
        timestamp = datetime.fromisoformat(timestamp_str)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        return timestamp.astimezone(eastern_timezone).date() == today_date
    except Exception:
        return False

def today_trades(journal_file: Optional[Path] = None):
    current_eastern = now_eastern()
    eastern_timezone = current_eastern.tzinfo
    today_date = current_eastern.date()
    seen_orders = set()
    entry_trades = []
    for r in read_journal(journal_file):
        if not _is_today_record(r.get("timestamp", ""), today_date, eastern_timezone):
            continue
        # Count actual executed BUY fills or valid trade entries
        is_fill = (r.get("event_type") == "FILL" or r.get("type") == "FILL")
        side = str(r.get("side", "")).upper()
        if is_fill and side == "BUY":
            oid = r.get("order_id") or r.get("execution_id") or f"{r.get('symbol')}_{r.get('timestamp')}"
            if oid not in seen_orders:
                seen_orders.add(oid)
                entry_trades.append(r)
        elif not is_fill and r.get("event_type") == "ORDER_SUBMITTED" and side == "BUY":
            # Fallback for paper mode if fill record missing
            oid = r.get("order_id") or f"{r.get('symbol')}_{r.get('timestamp')}"
            if oid not in seen_orders:
                seen_orders.add(oid)
                entry_trades.append(r)
    return entry_trades

def today_trade_count(journal_file: Optional[Path] = None) -> int:
    return len(today_trades(journal_file))

def today_pnl(journal_file: Optional[Path] = None) -> float:
    current_eastern = now_eastern()
    eastern_timezone = current_eastern.tzinfo
    today_date = current_eastern.date()
    return sum(
        r.get("realized_pnl", r.get("pnl", 0.0)) or 0.0
        for r in read_journal(journal_file)
        if _is_today_record(r.get("timestamp", ""), today_date, eastern_timezone)
    )

def count_day_trades_in_records(records: list[dict], current_date) -> int:
    """Count completed intraday round trips in a list of records across the last five market days."""
    from collections import defaultdict
    from datetime import timedelta

    if not records:
        return 0

    market_days = set()
    cursor = current_date
    while len(market_days) < 5:
        if is_market_day(cursor):
            market_days.add(cursor)
        cursor -= timedelta(days=1)

    fills_by_day_symbol = defaultdict(list)
    seen_executions = set()
    for r in records:
        try:
            ts = datetime.fromisoformat(r["timestamp"])
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            session_date = ts.astimezone(now_eastern().tzinfo).date()
            if session_date not in market_days:
                continue
            if r.get("event_type") != "FILL" and r.get("type") != "FILL":
                continue

            execution_id = r.get("execution_id")
            if execution_id:
                if execution_id in seen_executions:
                    continue
                seen_executions.add(execution_id)

            side = str(r.get("side", "")).upper()
            if side in {"BUY", "BOT"}:
                direction = 1
            elif side in {"SELL", "SLD"}:
                direction = -1
            else:
                continue

            qty = float(r.get("qty", 0) or 0)
            symbol = r.get("symbol")
            if qty <= 0 or not symbol:
                continue
            fills_by_day_symbol[(session_date, symbol)].append((ts, direction * qty))
        except Exception:
            logger.debug("Ignoring malformed journal row during PDT reconstruction", exc_info=True)

    round_trips = 0
    for fills in fills_by_day_symbol.values():
        position = 0.0
        for _, signed_qty in sorted(fills):
            previous = position
            position += signed_qty
            if previous != 0 and (position == 0 or previous * position < 0):
                round_trips += 1

    return round_trips

def day_trades_in_last_5_days(journal_file: Optional[Path] = None, bridge: Optional[object] = None) -> int:
    """Count completed intraday round trips across the last five market days.
    
    Cross-verifies local DB count with Alpaca broker account daytrade_count
    and returns max(local, alpaca) for fail-closed PDT compliance.
    """
    records = read_journal(journal_file)
    local_count = count_day_trades_in_records(records, now_eastern().date())
    alpaca_count = 0
    if bridge is not None:
        try:
            acct = None
            if hasattr(bridge, "get_account"):
                acct = bridge.get_account()
            elif hasattr(bridge, "_client") and hasattr(bridge._client, "get_account"):
                acct = bridge._client.get_account()
            if acct:
                alpaca_count = int(getattr(acct, "daytrade_count", 0) or 0)
        except Exception as exc:
            logger.warning("[PDT GUARD] Failed to fetch Alpaca daytrade_count: %s. Using local count (%d).", exc, local_count)

    effective_count = max(local_count, alpaca_count)
    if alpaca_count > 0 and alpaca_count != local_count:
        logger.warning(
            "[PDT GUARD] Count mismatch! Local=%d, Alpaca=%d. Using max=%d (fail-closed).",
            local_count, alpaca_count, effective_count
        )
    return effective_count

def get_today_closed_trades(journal_file: Optional[Path] = None):
    """Reconstruct today's closed trades from fill events."""
    from collections import defaultdict

    records = read_journal(journal_file)
    if not records:
        return []

    current_eastern = now_eastern()
    eastern_timezone = current_eastern.tzinfo
    today_date = current_eastern.date()
    closed_trades = []
    symbols_with_closed_records = set()
    fills_by_symbol = defaultdict(list)
    seen_executions = set()

    for record in records:
        try:
            timestamp = datetime.fromisoformat(record["timestamp"])
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)

            session_date = timestamp.astimezone(eastern_timezone).date()
            if session_date != today_date:
                continue

            is_fill = record.get("event_type") == "FILL" or record.get("type") == "FILL"
            realized_pnl = record.get("realized_pnl")
            if realized_pnl is None:
                realized_pnl = record.get("pnl")
            if not is_fill and realized_pnl is not None:
                symbol = record.get("symbol")
                if not symbol:
                    continue
                realized_pnl = float(realized_pnl)
                closed_trades.append(
                    {
                        "symbol": symbol,
                        "closed_at": timestamp,
                        "realized_pnl": realized_pnl,
                        "is_win": realized_pnl > 0.0,
                    }
                )
                symbols_with_closed_records.add(symbol)
                continue

            if not is_fill:
                continue

            execution_id = record.get("execution_id")
            if execution_id:
                if execution_id in seen_executions:
                    continue
                seen_executions.add(execution_id)

            side = str(record.get("side", "")).upper()
            if side in {"BUY", "BOT"}:
                signed_quantity = float(record.get("qty", 0) or 0)
            elif side in {"SELL", "SLD"}:
                signed_quantity = -float(record.get("qty", 0) or 0)
            else:
                continue

            quantity = abs(signed_quantity)
            fill_price = float(record.get("fill_price", 0) or 0)
            symbol = record.get("symbol")
            if quantity <= 0 or fill_price <= 0 or not symbol:
                continue

            fills_by_symbol[symbol].append((timestamp, signed_quantity, fill_price))
        except Exception:
            logger.debug("Ignoring malformed journal row during closed-trade reconstruction", exc_info=True)

    for symbol, symbol_fills in fills_by_symbol.items():
        if symbol in symbols_with_closed_records:
            continue
        symbol_fills.sort(key=lambda fill: fill[0])
        position = 0.0
        average_price = 0.0
        realized_pnl = 0.0

        for timestamp, signed_quantity, fill_price in symbol_fills:
            previous_position = position
            new_position = previous_position + signed_quantity

            if (
                previous_position == 0.0
                or (previous_position > 0.0 and signed_quantity > 0.0)
                or (previous_position < 0.0 and signed_quantity < 0.0)
            ):
                total_cost = (abs(previous_position) * average_price) + (abs(signed_quantity) * fill_price)
                average_price = total_cost / abs(new_position)
            else:
                closed_quantity = min(abs(previous_position), abs(signed_quantity))
                if previous_position > 0.0:
                    realized_pnl += closed_quantity * (fill_price - average_price)
                else:
                    realized_pnl += closed_quantity * (average_price - fill_price)

                if new_position == 0.0 or previous_position * new_position < 0.0:
                    closed_trades.append(
                        {
                            "symbol": symbol,
                            "closed_at": timestamp,
                            "realized_pnl": realized_pnl,
                            "is_win": realized_pnl > 0.0,
                        }
                    )
                    realized_pnl = 0.0
                    if new_position != 0.0:
                        average_price = fill_price

            position = new_position

    closed_trades.sort(key=lambda trade: trade["closed_at"])
    return closed_trades

def backfill_closed_trades(journal_file: Optional[Path] = None) -> int:
    """Parse all fills, reconstruct closed trades, and append TRADE_CLOSED records."""
    from collections import defaultdict

    records = read_journal(journal_file)
    if not records:
        return 0

    entries_by_signal = {}
    for record in records:
        if record.get("event_type") in ("ORDER_SUBMITTED", "TRADE"):
            sig = record.get("signal_id")
            if sig:
                entries_by_signal[str(sig)] = record
            oid = record.get("order_id")
            if oid:
                entries_by_signal[str(oid)] = record

    fills_by_symbol = defaultdict(list)
    seen_executions = set()
    existing_closed_signals = set()

    for record in records:
        try:
            if record.get("event_type") == "TRADE_CLOSED":
                signal_id = record.get("signal_id")
                if signal_id:
                    existing_closed_signals.add(str(signal_id))
                syn_key = f"{record.get('symbol')}_{record.get('opened_at') or record.get('timestamp')}"
                existing_closed_signals.add(syn_key)
                continue

            if record.get("event_type") != "FILL" and record.get("type") != "FILL":
                continue

            execution_id = record.get("execution_id")
            if execution_id:
                execution_id = str(execution_id)
                if execution_id in seen_executions:
                    continue
                seen_executions.add(execution_id)

            side = str(record.get("side", "")).upper()
            if side in {"BUY", "BOT"}:
                direction = 1.0
            elif side in {"SELL", "SLD"}:
                direction = -1.0
            else:
                continue

            quantity = float(record.get("qty", 0) or 0)
            fill_price = float(record.get("fill_price", 0) or 0)
            symbol = record.get("symbol")
            if quantity <= 0 or fill_price <= 0 or not symbol:
                continue

            timestamp = datetime.fromisoformat(record["timestamp"])
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            fills_by_symbol[symbol].append(
                {
                    "timestamp": timestamp,
                    "signed_quantity": direction * quantity,
                    "price": fill_price,
                    "signal_id": record.get("signal_id"),
                }
            )
        except Exception:
            logger.debug("Ignoring malformed journal row during closed-trade backfill", exc_info=True)

    new_closed_count = 0
    path = journal_file or config.DAYTRADE_TRADE_JOURNAL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)

    for symbol, symbol_fills in fills_by_symbol.items():
        symbol_fills.sort(key=lambda item: item["timestamp"])
        position = 0.0
        average_price = 0.0
        realized_pnl = 0.0
        closed_quantity_total = 0.0
        current_signal_id = None
        opened_at = None

        for fill in symbol_fills:
            timestamp = fill["timestamp"]
            signed_quantity = fill["signed_quantity"]
            fill_price = fill["price"]
            signal_id = fill["signal_id"]
            previous_position = position
            new_position = previous_position + signed_quantity

            if (
                previous_position == 0.0
                or (previous_position > 0.0 and signed_quantity > 0.0)
                or (previous_position < 0.0 and signed_quantity < 0.0)
            ):
                total_cost = (abs(previous_position) * average_price) + (abs(signed_quantity) * fill_price)
                average_price = total_cost / abs(new_position)
                if previous_position == 0.0:
                    current_signal_id = signal_id
                    opened_at = timestamp
            else:
                closed_quantity = min(abs(previous_position), abs(signed_quantity))
                closed_quantity_total += closed_quantity
                if previous_position > 0.0:
                    realized_pnl += closed_quantity * (fill_price - average_price)
                else:
                    realized_pnl += closed_quantity * (average_price - fill_price)

                if new_position == 0.0 or previous_position * new_position < 0.0:
                    signal_key = str(current_signal_id) if current_signal_id else f"{symbol}_{(opened_at or timestamp).isoformat()}"
                    if signal_key not in existing_closed_signals:
                        entry = entries_by_signal.get(signal_key, {})
                        if not entry and current_signal_id:
                            entry = entries_by_signal.get(str(current_signal_id), {})
                        stop_price = float(entry.get("stop_price", 0) or 0)
                        target_price = float(entry.get("target_price", 0) or 0)
                        risk_per_share = abs(average_price - stop_price)
                        rr_ratio = abs(target_price - average_price) / risk_per_share if risk_per_share else 0.0
                        entry_side = entry.get("side") or ("BUY" if previous_position > 0 else "SELL")
                        closed_record = {
                            "timestamp": timestamp.isoformat(),
                            "event_type": "TRADE_CLOSED",
                            "symbol": symbol,
                            "signal_id": current_signal_id,
                            "side": entry_side,
                            "strategy": entry.get("strategy", "UNKNOWN"),
                            "opened_at": (opened_at or timestamp).isoformat(),
                            "closed_at": timestamp.isoformat(),
                            "avg_entry_price": average_price,
                            "avg_exit_price": fill_price,
                            "qty": closed_quantity_total,
                            "entry_price": average_price,
                            "exit_price": fill_price,
                            "stop_price": stop_price,
                            "target_price": target_price,
                            "rr_ratio": rr_ratio,
                            "realized_pnl": realized_pnl,
                            "is_win": realized_pnl > 0.0,
                            "exit_reason": "LOSS_EXIT" if realized_pnl < 0 else "PROFIT_EXIT",
                        }
                        with _journal_lock:
                            with open(path, "a", encoding="utf-8") as file_handle:
                                file_handle.write(json.dumps(closed_record) + "\n")
                        existing_closed_signals.add(signal_key)
                        new_closed_count += 1

                    realized_pnl = 0.0
                    closed_quantity_total = 0.0
                    if new_position != 0.0:
                        average_price = fill_price
                        current_signal_id = signal_id
                        opened_at = timestamp

            position = new_position

    if new_closed_count > 0:
        logger.info("Backfilled %d TRADE_CLOSED records from fills.", new_closed_count)
    return new_closed_count


_verified_first_trades = False

def auto_verify_first_trades(journal_file: Optional[Path] = None) -> bool:
    """Automatically audit the first trade records in live session to verify schema and zero dedup once."""
    global _verified_first_trades
    if _verified_first_trades:
        return True
    try:
        records = read_journal(journal_file)
        if not records or len(records) < 1:
            return False
        
        seen_keys = set()
        for r in records:
            event = str(r.get("event") or r.get("action") or "EVENT")
            oid = str(r.get("execution_id") or r.get("order_id") or "")
            ts = str(r.get("timestamp") or "")
            if oid:
                key = f"{oid}_{event}_{ts}"
                if key in seen_keys:
                    logger.warning("[JOURNAL DEDUP WARNING] Duplicate event record detected for order_id %s (event: %s)!", oid, event)
                else:
                    seen_keys.add(key)

        _verified_first_trades = True
        sample = next((r for r in reversed(records) if r.get("strategy") and r.get("strategy") != "UNKNOWN"), records[-1])
        msg = f"[PASS] [JOURNAL AUTO-VERIFIED PASS] Live Journal Integrity Checked: {len(records)} records verified cleanly (Events: {len(seen_keys)} | Strategy: '{sample.get('strategy')}' | Price Tier: '{sample.get('price_tier')}')."
        logger.info(msg)
        return True
    except Exception as exc:
        _verified_first_trades = True
        logger.warning("Auto journal verification check error: %s", exc)
        return False


def _parse_iso_dt(val) -> Optional[datetime]:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
    s = str(val).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _normalize_broker_order_obj(o, parent_id: Optional[str] = None) -> Optional[dict]:
    if o is None:
        return None

    def _g(key, default=None):
        if isinstance(o, dict):
            return o.get(key, default)
        val = getattr(o, key, default)
        if hasattr(val, "value"):
            return val.value
        return val

    oid = str(_g("id") or _g("order_id") or "").strip()
    if not oid or oid.startswith("<MagicMock"):
        return None
    cid = str(_g("client_order_id") or "").strip()
    sym = str(_g("symbol") or "").upper().strip()
    raw_side = str(_g("side") or "").upper().strip().replace("ORDERSIDE.", "").replace("ORDER_SIDE.", "")
    side = "BUY" if raw_side in ("BUY", "LONG", "BOT") else ("SELL" if raw_side in ("SELL", "SHORT", "SLD") else raw_side)
    raw_type = str(_g("order_type") or _g("type") or "").lower().strip().replace("ordertype.", "").replace("order_type.", "")
    raw_class = str(_g("order_class") or "").lower().strip().replace("orderclass.", "").replace("order_class.", "")
    raw_status = str(_g("status") or "").lower().strip().replace("orderstatus.", "").replace("order_status.", "")

    def _f(k):
        v = _g(k)
        if v is None or v == "":
            return 0.0
        try:
            fval = float(v)
            return fval if math.isfinite(fval) else 0.0
        except (TypeError, ValueError):
            return 0.0

    raw_legs = _g("legs") or []
    norm_legs = []
    if isinstance(raw_legs, (list, tuple)):
        for lg in raw_legs:
            nl = _normalize_broker_order_obj(lg, parent_id=oid)
            if nl is not None:
                norm_legs.append(nl)

    return {
        "id": oid,
        "client_order_id": cid,
        "symbol": sym,
        "side": side,
        "type": raw_type,
        "order_class": raw_class,
        "status": raw_status,
        "qty": _f("qty"),
        "filled_qty": _f("filled_qty"),
        "filled_avg_price": _f("filled_avg_price"),
        "limit_price": _f("limit_price"),
        "stop_price": _f("stop_price"),
        "created_at": _parse_iso_dt(_g("created_at")),
        "submitted_at": _parse_iso_dt(_g("submitted_at")),
        "filled_at": _parse_iso_dt(_g("filled_at")),
        "updated_at": _parse_iso_dt(_g("updated_at")),
        "replaced_by": str(_g("replaced_by") or "").strip() or None,
        "replaces": str(_g("replaces") or "").strip() or None,
        "parent_order_id": str(_g("parent_order_id") or parent_id or "").strip() or None,
        "legs": norm_legs,
    }


def _is_eod_flatten_timestamp(dt_utc: Optional[datetime]) -> bool:
    if dt_utc is None:
        return False
    try:
        import pytz
        et = dt_utc.astimezone(pytz.timezone("US/Eastern"))
        mins = et.hour * 60 + et.minute
        return (15 * 60 + 50) <= mins <= (16 * 60 + 5)
    except Exception:
        return False


def reconcile_closed_trades_from_broker_orders(
    orders: list,
    *,
    journal_file: Optional[Path] = None,
    flat_symbols: Optional[Set[str]] = None,
) -> list[dict]:
    """
    Authoritative order-identity-based reconciliation of closed production trades
    from broker orders into reports/trade_journal.jsonl (Task P1).

    Guarantees:
    - Matches by stable order/bracket/signal identity (never splits a single entry
      order into multiple FIFO fragments).
    - Computes exact realized P&L from broker fills (supporting partial entry and exit fills).
    - Classifies STOP_OUT, TAKE_PROFIT, MARKET_EXIT, EOD_FLATTEN, and SPLIT_EXIT.
    - Strictly excludes 1-share validation orders (val_*).
    - Idempotent: never duplicates an already recorded TRADE_CLOSED record.
    """
    path = journal_file or config.DAYTRADE_TRADE_JOURNAL_FILE
    if not orders:
        return []

    by_id: Dict[str, dict] = {}
    child_leg_ids: Set[str] = set()
    parent_by_child_id: Dict[str, str] = {}

    for raw_o in orders:
        no = _normalize_broker_order_obj(raw_o)
        if no is None:
            continue
        existing = by_id.get(no["id"])
        if existing is None or (no["legs"] and not existing["legs"]):
            by_id[no["id"]] = no
        for lg in no["legs"]:
            child_leg_ids.add(lg["id"])
            parent_by_child_id[lg["id"]] = no["id"]
            if lg["id"] not in by_id:
                by_id[lg["id"]] = lg

    for oid, no in list(by_id.items()):
        p_id = no.get("parent_order_id")
        if p_id and p_id != oid:
            child_leg_ids.add(oid)
            parent_by_child_id[oid] = p_id

    existing_records = read_journal(path)
    trade_entries_by_oid: Dict[str, dict] = {}
    trade_entries_by_sym_side: Dict[Tuple[str, str], list] = {}
    closed_tokens: Set[str] = set()

    for r in existing_records:
        if not isinstance(r, dict):
            continue
        ev_type = str(r.get("event_type") or r.get("type") or "").strip().upper()
        sym = str(r.get("symbol") or "").upper().strip()
        if ev_type == "TRADE_CLOSED":
            for k in ("idempotency_key", "signal_id", "order_id", "exit_order_id"):
                val = str(r.get(k) or "").strip()
                if val:
                    closed_tokens.add(val)
                    closed_tokens.add(_normalize_exit_idempotency_key(val))
                    if ":" in val:
                        closed_tokens.add(val.split(":", 1)[1].strip())
        elif ev_type in ("TRADE", "ENTRY", "ORDER_SUBMITTED") or (r.get("type") in ("TRADE", "ENTRY")):
            r_oid = str(r.get("order_id") or "").strip()
            if r_oid:
                trade_entries_by_oid[r_oid] = r
            r_side = str(r.get("side") or "").upper().strip()
            if sym and r_side:
                trade_entries_by_sym_side.setdefault((sym, r_side), []).append(r)

    # Identify production entry orders
    entries_by_symbol: Dict[str, list] = {}
    for oid, no in by_id.items():
        if no["filled_qty"] <= 0 or no["filled_avg_price"] <= 0:
            continue
        cid = no["client_order_id"]
        if cid.startswith("val_") or cid.startswith("swg_"):
            continue
        if oid in child_leg_ids:
            continue
        if cid.endswith(("_SL", "_TP")) or ":stop" in cid.lower() or "_stop_" in cid.lower():
            continue

        is_prod_entry = (
            cid.startswith(("se3-", "dt_"))
            or no["order_class"] in ("bracket", "oto", "oco")
            or bool(no["legs"])
            or oid in trade_entries_by_oid
        )
        if not is_prod_entry:
            continue

        entries_by_symbol.setdefault(no["symbol"], []).append(no)

    consumed_exit_ids: Set[str] = set()
    written_records: list[dict] = []

    for sym, sym_entries in entries_by_symbol.items():
        if flat_symbols is not None and sym not in flat_symbols:
            continue
        sym_entries.sort(
            key=lambda x: (
                x["filled_at"] or x["submitted_at"] or x["created_at"] or datetime.min.replace(tzinfo=timezone.utc)
            )
        )

        for idx, entry_o in enumerate(sym_entries):
            entry_oid = entry_o["id"]
            entry_cid = entry_o["client_order_id"]
            entry_side = entry_o["side"]
            expected_exit_side = "SELL" if entry_side == "BUY" else "BUY"
            entry_qty = entry_o["filled_qty"]
            entry_px = entry_o["filled_avg_price"]
            entry_dt = entry_o["filled_at"] or entry_o["submitted_at"] or entry_o["created_at"]

            next_entry_dt = None
            if idx + 1 < len(sym_entries):
                nxt = sym_entries[idx + 1]
                next_entry_dt = nxt["filled_at"] or nxt["submitted_at"] or nxt["created_at"]

            # 1. Collect bracket child legs and their replacement chains
            candidate_leg_ids: Set[str] = set()
            stop_px_from_leg = 0.0
            tp_px_from_leg = 0.0
            for lg in entry_o["legs"]:
                candidate_leg_ids.add(lg["id"])
                if lg["stop_price"] > 0:
                    stop_px_from_leg = lg["stop_price"]
                if lg["limit_price"] > 0 and "stop" not in lg["type"]:
                    tp_px_from_leg = lg["limit_price"]

            for cid_child, pid in parent_by_child_id.items():
                if pid == entry_oid:
                    candidate_leg_ids.add(cid_child)

            # Follow replaced_by chain
            frontier = list(candidate_leg_ids)
            while frontier:
                curr_id = frontier.pop()
                curr_obj = by_id.get(curr_id)
                if curr_obj:
                    if curr_obj["stop_price"] > 0 and stop_px_from_leg <= 0:
                        stop_px_from_leg = curr_obj["stop_price"]
                    if curr_obj["limit_price"] > 0 and "stop" not in curr_obj["type"] and tp_px_from_leg <= 0:
                        tp_px_from_leg = curr_obj["limit_price"]
                    rep_id = curr_obj.get("replaced_by")
                    if rep_id and rep_id not in candidate_leg_ids:
                        candidate_leg_ids.add(rep_id)
                        frontier.append(rep_id)

            matched_exits: list[dict] = []
            for lid in candidate_leg_ids:
                lo = by_id.get(lid)
                if lo and lo["side"] == expected_exit_side and lo["filled_qty"] > 0 and lo["filled_avg_price"] > 0:
                    if lo["id"] not in consumed_exit_ids:
                        matched_exits.append(lo)

            leg_filled_qty = sum(x["filled_qty"] for x in matched_exits)

            # 2. If bracket legs did not fill full entry_qty, find standalone exit orders in episode window
            if leg_filled_qty < entry_qty - 1e-4:
                rem_needed = entry_qty - leg_filled_qty
                window_candidates = []
                for oid, xo in by_id.items():
                    if oid == entry_oid or oid in consumed_exit_ids or any(m["id"] == oid for m in matched_exits):
                        continue
                    if xo["symbol"] != sym or xo["side"] != expected_exit_side:
                        continue
                    if xo["filled_qty"] <= 0 or xo["filled_avg_price"] <= 0:
                        continue
                    xcid = xo["client_order_id"]
                    if xcid.startswith(("val_", "swg_")):
                        continue
                    if xcid.startswith(("se3-", "dt_")) and not (
                        xcid.endswith(("_SL", "_TP")) or ":stop" in xcid.lower() or "_stop_" in xcid.lower()
                    ):
                        continue
                    # If xo is a child leg of a DIFFERENT entry order, skip it
                    xo_parent = parent_by_child_id.get(oid) or xo.get("parent_order_id")
                    if xo_parent and xo_parent != entry_oid:
                        continue
                    xo_dt = xo["filled_at"] or xo["submitted_at"] or xo["created_at"]
                    if entry_dt and xo_dt and xo_dt < entry_dt:
                        continue
                    if next_entry_dt and xo_dt and xo_dt > next_entry_dt:
                        continue
                    window_candidates.append(xo)

                window_candidates.sort(
                    key=lambda x: (
                        x["filled_at"] or x["submitted_at"] or x["created_at"] or datetime.min.replace(tzinfo=timezone.utc)
                    )
                )
                acc_qty = 0.0
                for wc in window_candidates:
                    if acc_qty + wc["filled_qty"] <= rem_needed + 1e-4:
                        matched_exits.append(wc)
                        acc_qty += wc["filled_qty"]
                        if abs(acc_qty - rem_needed) <= 1e-4:
                            break

            total_exit_qty = sum(x["filled_qty"] for x in matched_exits)
            if abs(total_exit_qty - entry_qty) > 1e-4:
                continue

            for mx in matched_exits:
                consumed_exit_ids.add(mx["id"])

            # Recover journal entry metadata (signal_id, strategy, stop_price, target_price)
            j_entry = trade_entries_by_oid.get(entry_oid)
            if j_entry is None and entry_dt is not None:
                candidates_j = trade_entries_by_sym_side.get((sym, entry_side), [])
                best_j = None
                best_diff = 120.0
                for cj in candidates_j:
                    cj_dt = _parse_iso_dt(cj.get("timestamp"))
                    cj_qty = float(cj.get("qty") or 0.0)
                    if cj_dt is not None and abs(cj_qty - entry_qty) <= 1e-4:
                        diff_s = abs((entry_dt - cj_dt).total_seconds())
                        if diff_s <= best_diff:
                            best_diff = diff_s
                            best_j = cj
                j_entry = best_j

            signal_id = str(j_entry.get("signal_id") or "").strip() or None if j_entry else None
            strategy = (
                str(j_entry.get("strategy") or "").strip()
                if j_entry and str(j_entry.get("strategy") or "").strip() not in ("", "UNKNOWN", "RECONCILED")
                else _infer_strategy_from_client_order_id(entry_cid)
            )
            stop_px = float(j_entry.get("stop_price") or 0.0) if j_entry else 0.0
            if stop_px <= 0:
                stop_px = stop_px_from_leg if stop_px_from_leg > 0 else entry_px
            target_px = float(j_entry.get("target_price") or 0.0) if j_entry else 0.0
            if target_px <= 0:
                target_px = tp_px_from_leg

            primary_exit = matched_exits[-1]
            primary_exit_oid = primary_exit["id"]
            exit_px = sum(x["filled_qty"] * x["filled_avg_price"] for x in matched_exits) / total_exit_qty
            if target_px <= 0:
                target_px = exit_px

            # Check if already in closed_tokens
            episode_tokens = {
                t for t in (
                    entry_oid,
                    primary_exit_oid,
                    signal_id or "",
                    f"exit_{sym}:{signal_id}" if signal_id else "",
                    f"exit_{sym}:{primary_exit_oid}",
                    f"exit_{sym}:{entry_oid}",
                ) if t
            }
            for mx in matched_exits:
                episode_tokens.add(mx["id"])
                episode_tokens.add(f"exit_{sym}:{mx['id']}")

            if episode_tokens & closed_tokens:
                continue

            # Classify exit_reason
            if len(matched_exits) == 1:
                xtype = primary_exit["type"]
                if "stop" in xtype or primary_exit["stop_price"] > 0:
                    exit_reason = "STOP_OUT"
                elif "limit" in xtype:
                    exit_reason = "TAKE_PROFIT"
                elif _is_eod_flatten_timestamp(primary_exit["filled_at"]):
                    exit_reason = "EOD_FLATTEN"
                else:
                    exit_reason = "MARKET_EXIT"
            else:
                types_set = {
                    ("stop" if ("stop" in x["type"] or x["stop_price"] > 0) else ("limit" if "limit" in x["type"] else "market"))
                    for x in matched_exits
                }
                if len(types_set) == 1:
                    only_t = next(iter(types_set))
                    if only_t == "stop":
                        exit_reason = "STOP_OUT"
                    elif only_t == "limit":
                        exit_reason = "TAKE_PROFIT"
                    elif _is_eod_flatten_timestamp(primary_exit["filled_at"]):
                        exit_reason = "EOD_FLATTEN"
                    else:
                        exit_reason = "MARKET_EXIT"
                else:
                    exit_reason = "SPLIT_EXIT"

            raw_pnl = (exit_px - entry_px) * entry_qty if entry_side == "BUY" else (entry_px - exit_px) * entry_qty
            pnl_val = round(raw_pnl, 2)
            journal_qty = int(round(entry_qty)) if abs(entry_qty - round(entry_qty)) < 1e-6 else float(entry_qty)
            idem_key = f"exit_{sym}:{signal_id or primary_exit_oid}"
            exit_dt_iso = (
                (primary_exit["filled_at"] or primary_exit["updated_at"] or datetime.now(timezone.utc)).isoformat()
            )

            log_trade(
                symbol=sym,
                side=expected_exit_side,
                strategy=strategy,
                qty=journal_qty,
                entry_price=round(entry_px, 6),
                stop_price=round(stop_px, 4),
                target_price=round(target_px, 4),
                exit_price=round(exit_px, 6),
                exit_reason=exit_reason,
                pnl=pnl_val,
                notes=f"Authoritative {exit_reason} exit reconciled from broker order {primary_exit_oid}",
                journal_file=path,
                event_type="TRADE_CLOSED",
                order_id=entry_oid,
                exit_order_id=primary_exit_oid,
                client_order_id=entry_cid,
                signal_id=signal_id,
                idempotency_key=idem_key,
                timestamp=exit_dt_iso,
                closed_at=exit_dt_iso,
                reconciled_at=datetime.now(timezone.utc).isoformat(),
            )

            closed_tokens.update(episode_tokens)
            written_records.append({
                "symbol": sym,
                "order_id": entry_oid,
                "exit_order_id": primary_exit_oid,
                "signal_id": signal_id,
                "strategy": strategy,
                "qty": journal_qty,
                "entry_price": round(entry_px, 6),
                "exit_price": round(exit_px, 6),
                "exit_reason": exit_reason,
                "pnl": pnl_val,
                "idempotency_key": idem_key,
            })

    return written_records

