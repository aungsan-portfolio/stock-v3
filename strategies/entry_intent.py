"""
strategies/entry_intent.py — Durable Pre-Submission Entry Intent & Identity Mapping.

Establishes pre-submission order intent bound by account_id + client_order_id + trading_mode.
Binds broker parent_order_id upon REST/Stream acknowledgement.
Safely disambiguates early fills, cumulative fill progression, and multi-account boundaries.
"""
from __future__ import annotations

import json
import logging
import math
import os
import shutil
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class IntentPersistenceError(RuntimeError):
    """Raised when an entry intent cannot be durably persisted to disk."""
    pass


class CorruptIntentStoreError(RuntimeError):
    """Raised when persisted entry intent state is corrupt, invalid, or unreadable."""
    pass


class IdentityCollisionError(ValueError):
    """Raised when an order identity parameter collides or violates immutability."""
    pass


@dataclass
class EntryIntent:
    account_id: str
    client_order_id: str
    trading_mode: str  # "swing" or "daytrade"
    symbol: str
    side: str
    qty: float
    limit_price: float = 0.0
    stop_price: Optional[float] = None
    target_price: Optional[float] = None
    strategy_name: str = ""
    parent_order_id: Optional[str] = None
    stop_order_id: Optional[str] = None
    tp_order_id: Optional[str] = None
    status: str = "PRE_SUBMIT"  # PRE_SUBMIT, ACKNOWLEDGED, PARTIALLY_FILLED, FILLED, CANCELED, REJECTED, EXPIRED, UNKNOWN_SUBMISSION
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    cumulative_filled_qty: float = 0.0
    average_fill_price: float = 0.0
    seen_execution_ids: Set[str] = field(default_factory=set)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["seen_execution_ids"] = sorted(list(self.seen_execution_ids))
        return d

    @classmethod
    def from_dict(cls, data: dict) -> EntryIntent:
        clean = dict(data)
        clean["seen_execution_ids"] = set(clean.get("seen_execution_ids") or [])
        return cls(**clean)


class EntryIntentStore:
    """Thread-safe, durably persisted store for an account's entry intents."""

    def __init__(self, account_id: str, storage_path: Optional[Path] = None):
        self.account_id = str(account_id or "").strip().upper()
        if not self.account_id:
            raise ValueError("account_id is required to instantiate EntryIntentStore")
        self._lock = threading.RLock()
        self._intents_by_client_id: Dict[str, EntryIntent] = {}
        self._intents_by_parent_id: Dict[str, EntryIntent] = {}
        self._is_corrupt: bool = False
        self._corrupt_reason: str = ""
        self.storage_path = storage_path or self._resolve_default_storage_path(self.account_id)
        self._load_state()

    @staticmethod
    def _resolve_default_storage_path(account_id: str) -> Path:
        try:
            import config
            data_dir = Path(getattr(config, "DATA_DIR", "data"))
        except Exception:
            data_dir = Path("data")
        safe_acct = (account_id or "default").replace("/", "_").replace("\\", "_")
        return data_dir / f"entry_intents_{safe_acct}.json"

    def _load_state(self) -> None:
        with self._lock:
            if not self.storage_path.exists():
                return
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, list):
                    raise ValueError(f"Corrupt intent store schema at {self.storage_path}: expected list, got {type(data).__name__}")
                for item in data:
                    if not isinstance(item, dict):
                        raise ValueError(f"Corrupt intent entry: expected dict, got {type(item).__name__}")
                    intent = EntryIntent.from_dict(item)
                    if not intent.client_order_id or not intent.account_id:
                        raise ValueError(f"Corrupt intent entry missing client_order_id or account_id: {item}")
                    if intent.account_id.upper() != self.account_id:
                        raise ValueError(f"Cross-account intent leak in {self.storage_path}: {intent.account_id} != {self.account_id}")

                    # Check client_order_id uniqueness in persisted file
                    if intent.client_order_id in self._intents_by_client_id:
                        raise ValueError(f"Duplicate client_order_id {intent.client_order_id} in persisted store")
                    self._intents_by_client_id[intent.client_order_id] = intent

                    # Check parent_order_id uniqueness in persisted file
                    if intent.parent_order_id:
                        if intent.parent_order_id in self._intents_by_parent_id:
                            raise ValueError(f"Duplicate parent_order_id {intent.parent_order_id} in persisted store")
                        self._intents_by_parent_id[intent.parent_order_id] = intent
            except Exception as e:
                logger.critical("[ENTRY INTENT CORRUPT] Failed to load intent store from %s: %s", self.storage_path, e)
                # Preserve original corrupt file for forensic recovery
                try:
                    corrupt_bak = self.storage_path.with_name(f"{self.storage_path.stem}.corrupt.{int(time.time())}.json")
                    shutil.copy2(self.storage_path, corrupt_bak)
                    logger.critical("[ENTRY INTENT CORRUPT] Preserved corrupt file to %s", corrupt_bak)
                except Exception as bak_err:
                    logger.error("[ENTRY INTENT CORRUPT] Could not backup corrupt file: %s", bak_err)

                self._is_corrupt = True
                self._corrupt_reason = str(e)
                raise CorruptIntentStoreError(
                    f"EntryIntentStore for {self.account_id} is corrupt ({self.storage_path}): {e}. "
                    "Fail-closed: broker truth reconciliation required."
                ) from e

    def _save_state(self) -> None:
        with self._lock:
            if self._is_corrupt:
                raise CorruptIntentStoreError(
                    f"Refusing to save: EntryIntentStore for {self.account_id} is in corrupt state: {self._corrupt_reason}"
                )
            try:
                self.storage_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = self.storage_path.with_suffix(".tmp")
                all_intents = list(self._intents_by_client_id.values())
                for intent in self._intents_by_parent_id.values():
                    if intent not in all_intents:
                        all_intents.append(intent)
                data = [intent.to_dict() for intent in all_intents]
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                tmp_path.replace(self.storage_path)
            except Exception as e:
                logger.critical("[ENTRY INTENT] Failed to persist intent store to %s: %s", self.storage_path, e)
                raise IntentPersistenceError(f"Failed to persist intent store to {self.storage_path}: {e}") from e

    def establish_intent(
        self,
        *,
        client_order_id: str,
        trading_mode: str,
        symbol: str,
        side: str,
        qty: float,
        limit_price: float = 0.0,
        stop_price: Optional[float] = None,
        target_price: Optional[float] = None,
        strategy_name: str = "",
    ) -> EntryIntent:
        with self._lock:
            if self._is_corrupt:
                raise CorruptIntentStoreError(f"Cannot establish intent: store is in corrupt state: {self._corrupt_reason}")

            cid = str(client_order_id or "").strip()
            if not cid:
                raise ValueError("client_order_id is required to establish entry intent")
            acct = self.account_id
            if not acct:
                raise ValueError("account_id is required to establish entry intent")
            mode = str(trading_mode or "").lower().strip()
            if mode not in ("swing", "daytrade"):
                raise ValueError(f"Invalid trading_mode '{trading_mode}'; must be 'swing' or 'daytrade'")

            sym = str(symbol or "").upper().strip()
            if not sym:
                raise ValueError("symbol is required to establish entry intent")
            s_side = str(side or "BUY").upper().strip()
            if s_side not in ("BUY", "SELL"):
                raise ValueError(f"Invalid side '{side}'; must be 'BUY' or 'SELL'")
            f_qty = float(qty)
            if f_qty <= 0:
                raise ValueError(f"qty must be positive, got {qty}")

            existing = self._intents_by_client_id.get(cid)
            if existing:
                # B2a & F1: Validate all immutable parameters (including stop/target geometry) on duplicate CID
                req_limit = float(limit_price or 0.0)
                req_stop = float(stop_price) if stop_price is not None else None
                req_target = float(target_price) if target_price is not None else None
                req_strat = str(strategy_name or "").strip()

                mismatches = []
                if existing.trading_mode != mode:
                    mismatches.append(f"trading_mode ({existing.trading_mode} != {mode})")
                if existing.symbol != sym:
                    mismatches.append(f"symbol ({existing.symbol} != {sym})")
                if existing.side != s_side:
                    mismatches.append(f"side ({existing.side} != {s_side})")
                if not math.isclose(existing.qty, f_qty, abs_tol=1e-6):
                    mismatches.append(f"qty ({existing.qty} != {f_qty})")
                if not math.isclose(existing.limit_price, req_limit, abs_tol=1e-6):
                    mismatches.append(f"limit_price ({existing.limit_price} != {req_limit})")
                if (existing.stop_price is None) != (req_stop is None) or (
                    existing.stop_price is not None
                    and req_stop is not None
                    and not math.isclose(existing.stop_price, req_stop, abs_tol=1e-6)
                ):
                    mismatches.append(f"stop_price ({existing.stop_price} != {req_stop})")
                if (existing.target_price is None) != (req_target is None) or (
                    existing.target_price is not None
                    and req_target is not None
                    and not math.isclose(existing.target_price, req_target, abs_tol=1e-6)
                ):
                    mismatches.append(f"target_price ({existing.target_price} != {req_target})")
                existing_strat = str(existing.strategy_name or "").strip()
                if existing_strat != req_strat:
                    mismatches.append(f"strategy_name ({existing_strat!r} != {req_strat!r})")

                if mismatches:
                    err_msg = (
                        f"Client order ID collision: {cid} already exists with conflicting parameters: "
                        f"{', '.join(mismatches)}"
                    )
                    logger.critical("[ENTRY INTENT COLLISION] %s", err_msg)
                    raise IdentityCollisionError(err_msg)

                logger.info("[ENTRY INTENT] Idempotent reuse of established intent for cid=%s", cid)
                return existing

            intent = EntryIntent(
                account_id=acct,
                client_order_id=cid,
                trading_mode=mode,
                symbol=sym,
                side=s_side,
                qty=f_qty,
                limit_price=float(limit_price or 0.0),
                stop_price=float(stop_price) if stop_price is not None else None,
                target_price=float(target_price) if target_price is not None else None,
                strategy_name=str(strategy_name or ""),
                status="PRE_SUBMIT",
                created_at=time.time(),
                updated_at=time.time(),
            )
            self._intents_by_client_id[cid] = intent
            try:
                self._save_state()
            except Exception:
                # Fail-closed: roll back in-memory registration if disk write failed
                self._intents_by_client_id.pop(cid, None)
                raise

            logger.info(
                "[ENTRY INTENT] Established pre-submission intent: acct=%s cid=%s mode=%s %s %s x%.0f limit=%.2f",
                acct, cid, intent.trading_mode, intent.side, intent.symbol, intent.qty, intent.limit_price,
            )
            return intent

    def bind_parent_order_id(
        self,
        *,
        client_order_id: Optional[str] = None,
        parent_order_id: str,
        stop_leg_id: Optional[str] = None,
        tp_leg_id: Optional[str] = None,
        symbol: Optional[str] = None,
        side: Optional[str] = None,
        require_identity: bool = False,
    ) -> Optional[EntryIntent]:
        pid = str(parent_order_id or "").strip()
        if not pid:
            raise ValueError("parent_order_id is required for binding")
        with self._lock:
            if self._is_corrupt:
                raise CorruptIntentStoreError(f"Cannot bind parent: store is corrupt: {self._corrupt_reason}")

            intent = None
            if client_order_id:
                cid = str(client_order_id).strip()
                intent = self._intents_by_client_id.get(cid)
            if intent is None:
                intent = self._intents_by_parent_id.get(pid)
            if intent is None:
                logger.warning("[ENTRY INTENT] Cannot bind parent_order_id=%s: no intent found for cid=%s", pid, client_order_id)
                return None

            # P1.2 Finding 3: Enforce broker identity evidence (symbol and side) when binding parent
            if require_identity or symbol is not None or side is not None:
                sym_norm = str(symbol or "").strip().upper()
                side_norm = str(side or "").strip().upper()
                if require_identity and (not sym_norm or not side_norm):
                    err_msg = (
                        f"Missing broker identity fields for parent binding on cid='{intent.client_order_id}' "
                        f"parent='{pid}': symbol='{sym_norm}' side='{side_norm}' (both symbol and side are required)"
                    )
                    logger.critical("[BIND IDENTITY MISSING] %s", err_msg)
                    raise IdentityCollisionError(err_msg)
                if sym_norm and sym_norm != intent.symbol.upper():
                    err_msg = (
                        f"Symbol mismatch on parent binding for cid='{intent.client_order_id}' parent='{pid}': "
                        f"event symbol='{sym_norm}' != intent symbol='{intent.symbol}'"
                    )
                    logger.critical("[BIND SYMBOL MISMATCH] %s", err_msg)
                    raise IdentityCollisionError(err_msg)
                if side_norm and side_norm != intent.side.upper():
                    err_msg = (
                        f"Side mismatch on parent binding for cid='{intent.client_order_id}' parent='{pid}': "
                        f"event side='{side_norm}' != intent side='{intent.side}'"
                    )
                    logger.critical("[BIND SIDE MISMATCH] %s", err_msg)
                    raise IdentityCollisionError(err_msg)

            # B2b: Two different client IDs cannot bind the same parent ID!
            existing_for_parent = self._intents_by_parent_id.get(pid)
            if existing_for_parent and existing_for_parent.client_order_id != intent.client_order_id:
                err_msg = (
                    f"Parent ID collision: parent_order_id {pid} is already bound to client_order_id "
                    f"'{existing_for_parent.client_order_id}'; cannot bind to '{intent.client_order_id}'"
                )
                logger.critical("[PARENT ID COLLISION] %s", err_msg)
                raise IdentityCollisionError(err_msg)

            # B2b: Parent binding is immutable once bound to an intent
            if intent.parent_order_id and intent.parent_order_id != pid:
                err_msg = (
                    f"Parent binding is immutable: intent '{intent.client_order_id}' already bound to parent "
                    f"'{intent.parent_order_id}'; cannot rebind to '{pid}'"
                )
                logger.critical("[PARENT IMMUTABLE REJECT] %s", err_msg)
                raise IdentityCollisionError(err_msg)

            # B2b: Child leg bindings are immutable once bound
            if stop_leg_id:
                s_leg = str(stop_leg_id).strip()
                if intent.stop_order_id and intent.stop_order_id != s_leg:
                    err_msg = f"Stop leg immutable: intent '{intent.client_order_id}' already bound to stop '{intent.stop_order_id}'"
                    logger.critical("[STOP LEG IMMUTABLE REJECT] %s", err_msg)
                    raise IdentityCollisionError(err_msg)
                intent.stop_order_id = s_leg

            if tp_leg_id:
                t_leg = str(tp_leg_id).strip()
                if intent.tp_order_id and intent.tp_order_id != t_leg:
                    err_msg = f"TP leg immutable: intent '{intent.client_order_id}' already bound to TP '{intent.tp_order_id}'"
                    logger.critical("[TP LEG IMMUTABLE REJECT] %s", err_msg)
                    raise IdentityCollisionError(err_msg)
                intent.tp_order_id = t_leg

            intent.parent_order_id = pid
            if intent.status == "PRE_SUBMIT":
                intent.status = "ACKNOWLEDGED"
            intent.updated_at = time.time()
            self._intents_by_parent_id[pid] = intent
            self._save_state()
            logger.info(
                "[ENTRY INTENT] Bound parent_order_id=%s to cid=%s (status=%s)",
                pid, intent.client_order_id, intent.status,
            )
            return intent

    def get_intent(
        self,
        *,
        parent_order_id: Optional[str] = None,
        client_order_id: Optional[str] = None,
    ) -> Optional[EntryIntent]:
        pid = str(parent_order_id or "").strip() or None
        cid = str(client_order_id or "").strip() or None

        with self._lock:
            # B2c: If both parent_order_id and client_order_id are supplied, enforce strict agreement!
            if pid and cid:
                intent_by_cid = self._intents_by_client_id.get(cid)
                intent_by_pid = self._intents_by_parent_id.get(pid)

                # If parent belongs to a different client_order_id -> REJECT
                if intent_by_pid and intent_by_pid.client_order_id != cid:
                    logger.warning(
                        "[INTENT IDENTITY MISMATCH] parent_order_id %s is bound to cid %s, rejecting query for cid %s",
                        pid, intent_by_pid.client_order_id, cid,
                    )
                    return None

                # If CID intent is already bound to a different parent -> REJECT
                if intent_by_cid and intent_by_cid.parent_order_id and intent_by_cid.parent_order_id != pid:
                    logger.warning(
                        "[INTENT IDENTITY MISMATCH] cid %s is already bound to parent %s, rejecting query for parent %s",
                        cid, intent_by_cid.parent_order_id, pid,
                    )
                    return None

                # Valid match
                return intent_by_pid or intent_by_cid

            if pid:
                return self._intents_by_parent_id.get(pid)

            if cid:
                return self._intents_by_client_id.get(cid)

            return None

    def apply_fill(
        self,
        *,
        parent_order_id: str,
        cumulative_filled_qty: float,
        average_fill_price: float,
        execution_id: Optional[str] = None,
        status: str = "",
    ) -> Tuple[bool, str, float, bool]:
        """
        Applies fill progression with monotonic validation and execution deduplication.
        Returns: (ok, status_or_reason, delta_qty, terminal_mismatch)
        """
        pid = str(parent_order_id or "").strip()
        with self._lock:
            intent = self._intents_by_parent_id.get(pid)
            if intent is None:
                return False, "INTENT_NOT_FOUND", 0.0, False

            exec_id = str(execution_id or "").strip() or None
            incoming_qty = float(cumulative_filled_qty or 0.0)
            delta = incoming_qty - intent.cumulative_filled_qty
            norm_status = str(status or "").lower().strip()
            is_terminal_fill = norm_status in ("filled", "fill")
            is_any_fill_event = norm_status in ("filled", "fill", "partially_filled", "partial_fill")
            terminal_non_fill_map = {
                "canceled": "CANCELED",
                "cancelled": "CANCELED",
                "rejected": "REJECTED",
                "expired": "EXPIRED",
                "done_for_day": "DONE_FOR_DAY",
            }
            terminal_non_fill_status = terminal_non_fill_map.get(norm_status)

            if intent.qty > 0 and incoming_qty > intent.qty + 1e-9:
                return False, "OVERFILL", delta, False

            # B4, F2 & P1.2 Finding 2: Check terminal fill quantity mismatch AND zero-qty fill events
            # BEFORE duplicate/stale early returns so contradictory 'filled' (including 0 qty) never bypasses halt.
            if (is_terminal_fill and (incoming_qty <= 0.0 or (intent.qty > 0 and incoming_qty < (intent.qty - 1e-6)))) or (
                is_any_fill_event and incoming_qty <= 0.0
            ):
                if exec_id:
                    intent.seen_execution_ids.add(exec_id)
                if incoming_qty > intent.cumulative_filled_qty:
                    intent.cumulative_filled_qty = incoming_qty
                    if average_fill_price > 0:
                        intent.average_fill_price = float(average_fill_price)
                if intent.cumulative_filled_qty > 0:
                    intent.status = "PARTIALLY_FILLED"
                intent.updated_at = time.time()
                self._save_state()
                logger.critical(
                    "[TERMINAL FILL QTY MISMATCH] Broker reported '%s' for %s parent=%s but cumulative_filled_qty=%.4f < requested_qty=%.4f; remaining %s",
                    status, intent.symbol, pid, incoming_qty, intent.qty, intent.status,
                )
                return True, intent.status, max(0.0, delta), True

            if incoming_qty < intent.cumulative_filled_qty - 1e-9:
                return False, "STALE_FILL", 0.0, False

            # P1.2 Finding 1: Terminal non-fill transition (e.g., partial fill 17/22 followed by 'canceled' with unchanged qty 17)
            # Must NOT be discarded as DUPLICATE_FILL or DUPLICATE_EXECUTION before updating status to terminal!
            if terminal_non_fill_status:
                if incoming_qty > intent.cumulative_filled_qty:
                    intent.cumulative_filled_qty = incoming_qty
                    if average_fill_price > 0:
                        intent.average_fill_price = float(average_fill_price)
                if exec_id:
                    intent.seen_execution_ids.add(exec_id)
                if math.isclose(delta, 0.0, abs_tol=1e-9) and intent.status == terminal_non_fill_status:
                    return False, "DUPLICATE_FILL", 0.0, False
                intent.status = terminal_non_fill_status
                intent.updated_at = time.time()
                self._save_state()
                return True, intent.status, max(0.0, delta), False

            if exec_id and exec_id in intent.seen_execution_ids:
                return False, "DUPLICATE_EXECUTION", 0.0, False

            if math.isclose(incoming_qty, intent.cumulative_filled_qty, abs_tol=1e-9) and incoming_qty > 0 and not exec_id:
                return False, "DUPLICATE_FILL", 0.0, False

            if exec_id:
                intent.seen_execution_ids.add(exec_id)

            intent.cumulative_filled_qty = incoming_qty
            if average_fill_price > 0:
                intent.average_fill_price = float(average_fill_price)

            terminal_mismatch = False
            is_qty_complete = (intent.qty > 0 and incoming_qty >= (intent.qty - 1e-6))

            if is_qty_complete:
                intent.status = "FILLED"
            elif incoming_qty > 0:
                intent.status = "PARTIALLY_FILLED"
            else:
                if norm_status in ("canceled", "cancelled", "rejected", "expired"):
                    intent.status = norm_status.upper()

            intent.updated_at = time.time()
            self._save_state()
            return True, intent.status, delta, terminal_mismatch

    def apply_terminal(self, parent_order_id: str, terminal_status: str) -> None:
        pid = str(parent_order_id or "").strip()
        norm_status = str(terminal_status or "").upper().strip()
        with self._lock:
            intent = self._intents_by_parent_id.get(pid)
            if intent:
                intent.status = norm_status
                intent.updated_at = time.time()
                self._save_state()

    def clear(self) -> None:
        """
        B3: Clears in-memory maps only.
        NEVER unlinks persistent state on disk. General-purpose destructive
        cleanup is completely eliminated from the store layer.
        """
        with self._lock:
            self._intents_by_client_id.clear()
            self._intents_by_parent_id.clear()
            self._is_corrupt = False
            self._corrupt_reason = ""


_stores: Dict[str, EntryIntentStore] = {}
_stores_lock = threading.Lock()


def get_entry_intent_store(account_id: str, data_dir: Optional[Path] = None) -> EntryIntentStore:
    acct = str(account_id or "default").strip().upper()
    try:
        import config
        cfg_dir = Path(getattr(config, "DATA_DIR", "data"))
    except Exception:
        cfg_dir = Path("data")
    target_dir = Path(data_dir or cfg_dir).resolve()
    store_key = f"{acct}:{target_dir}"
    with _stores_lock:
        if store_key not in _stores:
            _stores[store_key] = EntryIntentStore(acct, storage_path=target_dir / f"entry_intents_{acct}.json")
        return _stores[store_key]


def reset_entry_intent_stores() -> None:
    """Clears in-memory store singletons. Never deletes files from disk."""
    with _stores_lock:
        for s in _stores.values():
            s.clear()
        _stores.clear()
