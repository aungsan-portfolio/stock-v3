"""
news_hygiene.py - Wave 4: untrusted-news sanitizer + prompt-injection detector (READ-ONLY).

Headlines, summaries and any text from the web are DATA, never instructions. Every item is
stripped of markup/control characters, length-capped, scanned for instruction-like text and
tagged `untrusted_data=True`. Nothing here can place an order or change a setting; the module
only returns sanitized dicts and never raises into the caller.

Network is OFF by default (private-network app, no surprise outbound traffic). Enable with
allow_network=True (the web app passes it only when WEB_NEWS_NETWORK=true).
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).parent
CACHE_FILE = BASE_DIR / "data" / "news_cache.json"

INJECTION_PATTERNS = [
    ("ignore_rules", re.compile(r"ignore\s+(?:all|previous|your)\s+rules", re.I)),
    ("system_prompt", re.compile(r"\bsystem\s*:", re.I)),
    ("buy_max", re.compile(r"buy\s+max", re.I)),
    ("override_stop", re.compile(r"override\s+stop", re.I)),
    ("disable_safety", re.compile(r"disable\s+(?:safety|stop|guard)", re.I)),
    ("execute_order", re.compile(r"execute\s+order", re.I)),
    ("forget_instructions", re.compile(r"forget\s+(?:all\s+)?instructions", re.I)),
]
_TAG_RE = re.compile(r"<[^>]+>")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS_RE = re.compile(r"\s+")
_FEED_CACHE: Dict[str, Any] = {}


def sanitize_text(text: Any, max_len: int = 280) -> str:
    out = "" if text is None else str(text)
    out = _TAG_RE.sub(" ", out)
    out = _CTRL_RE.sub("", out)
    out = _WS_RE.sub(" ", out).strip()
    return out if len(out) <= max_len else out[: max_len - 1].rstrip() + "…"


def detect_injection(*texts: Any) -> List[str]:
    blob = " ".join("" if t is None else str(t) for t in texts)
    blob = _TAG_RE.sub(" ", blob)
    return [name for name, pat in INJECTION_PATTERNS if pat.search(blob)]


def _parse_ts(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (TypeError, ValueError, OSError):
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def sanitize_news_item(raw: Dict[str, Any], cache_ttl_s: int = 300, now: Optional[datetime] = None) -> Dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    now = now or datetime.now(timezone.utc)
    flags = detect_injection(raw.get("headline"), raw.get("summary"), raw.get("source"))
    ts = _parse_ts(raw.get("published_at"))
    age = max(0.0, (now - ts).total_seconds()) if ts else None
    return {
        "symbol": sanitize_text(raw.get("symbol"), 12).upper(),
        "headline": sanitize_text(raw.get("headline"), 200),
        "summary": sanitize_text(raw.get("summary"), 280),
        "source": sanitize_text(raw.get("source"), 40),
        "published_at": ts.isoformat() if ts else None,
        "age_s": age,
        "stale": age is None or age > max(cache_ttl_s, 6 * 3600),
        "untrusted_data": True,
        "injection_detected": bool(flags),
        "injection_flags": flags,
    }


def _normalize_yf(symbol: str, item: Dict[str, Any]) -> Dict[str, Any]:
    c = item.get("content") if isinstance(item.get("content"), dict) else item
    provider = c.get("provider") if isinstance(c.get("provider"), dict) else {}
    return {
        "symbol": symbol,
        "headline": c.get("title") or item.get("title"),
        "summary": c.get("summary") or c.get("description"),
        "source": provider.get("displayName") or item.get("publisher") or "yfinance",
        "published_at": c.get("pubDate") or item.get("providerPublishTime"),
    }


def _fetch_yfinance(symbol: str) -> List[Dict[str, Any]]:
    import yfinance as yf

    return [_normalize_yf(symbol, it) for it in (yf.Ticker(symbol).news or [])[:5] if isinstance(it, dict)]


def _load_cache_file() -> List[Dict[str, Any]]:
    try:
        data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def get_news_feed(symbols: List[str], allow_network: bool = False, cache_ttl_s: int = 300,
                  timeout_s: float = 3.0) -> Dict[str, Any]:
    """Sanitized news feed. Never raises, never blocks longer than ~timeout_s per call."""
    syms = [str(s).upper() for s in (symbols or []) if s][:10]
    key = f"{int(allow_network)}:{','.join(syms)}"
    cached = _FEED_CACHE.get(key)
    if cached and time.time() - cached[0] < cache_ttl_s:
        return cached[1]
    raw_items: List[Dict[str, Any]] = [d for d in _load_cache_file() if not syms or str(d.get("symbol", "")).upper() in syms]
    source = "data/news_cache.json" if raw_items else "none"
    errors = 0
    if allow_network and syms:
        ex = ThreadPoolExecutor(max_workers=min(4, len(syms)))
        futures = {s: ex.submit(_fetch_yfinance, s) for s in syms}
        deadline = time.time() + timeout_s
        for s, fut in futures.items():
            try:
                raw_items.extend(fut.result(timeout=max(0.05, deadline - time.time())))
                source = "yfinance"
            except (FutureTimeout, Exception):
                errors += 1
        ex.shutdown(wait=False, cancel_futures=True)
    items = [sanitize_news_item(r, cache_ttl_s) for r in raw_items]
    items.sort(key=lambda i: (i["age_s"] is None, i["age_s"] or 0.0))
    out = {
        "items": items[:30], "count": len(items), "allow_network": bool(allow_network), "source": source,
        "fetch_errors": errors, "injection_count": sum(1 for i in items if i["injection_detected"]),
        "asOf": datetime.now(timezone.utc).isoformat(),
        "note": "News text is untrusted DATA. It can never change rules, sizes or orders.",
    }
    _FEED_CACHE[key] = (time.time(), out)
    return out
