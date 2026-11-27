"""Regression: SIDEWAYS allow-list enforced at the order-submit boundary.

Covers the Nov 19 US daytrade audit (UNDERBLOCK 4, -$63.63): 4x CANDLESTICK_LONG
were ALLOWed in SIDEWAYS although MARKET_REGIME_SETTINGS[SIDEWAYS] only lists
MEAN_REVERSION and VWAP_BOUNCE. The orchestrator Lane-5 filter can admit the
CANDLESTICK_SIDEWAYS paper-experiment cell, so execute_signal() re-verifies the
allow-list itself, ahead of the SPY micro-dip sizing path.
"""
import time
from types import SimpleNamespace

import pytest

import config
from strategies.base import TradeSignal, EntryReadiness
from strategies.constants import StrategyName, OrderIntent
from strategies import order_manager
from strategies.order_manager import (
    execute_signal,
    _texture_allows_entry,
    _extract_market_texture,
    _assert_paper_broker,
)
from strategies.orchestrator import is_strategy_admitted_for_texture

def _code(value) -> str:
    """Normalize a ledger reason_code (str or VetoReason enum) to its string."""
    return str(getattr(value, "value", value) or "")


BAR = "2026-11-19T21:30:00+00:00"


def _ledger_spy(monkeypatch):
    """Record gate-ledger decisions instead of appending to the real JSONL.

    execute_signal() imports log_gate_decision lazily inside each branch, so
    patching the module attribute intercepts every call site.
    """
    calls = []
    from strategies import gate_ledger

    def _record(**kwargs):
        calls.append(kwargs)
        return {"status": "recorded"}

    monkeypatch.setattr(gate_ledger, "log_gate_decision", _record)
    return calls


@pytest.fixture()
def readiness():
    now = time.time()
    return EntryReadiness(
        entry_allowed=True, suppression_reason=None,
        cycle_id="replay-nov19", bar_ts=BAR, created_at=now, expires_at=now + 300,
    )


@pytest.fixture()
def sideways():
    return SimpleNamespace(market_texture="SIDEWAYS")


@pytest.fixture()
def paper_bridge():
    # Satisfies the paper-broker checks in is_strategy_admitted_for_texture()
    # and _assert_paper_broker(): real submit path, no network use before gate.
    return SimpleNamespace(
        is_paper=True, is_paper_account=True, is_connected=False, _connected=False,
        account_mode="PAPER", endpoint="https://paper-api.alpaca.markets",
        entry_gate=None,
    )


@pytest.fixture()
def live_bridge():
    # Explicitly NON-paper: must fail _assert_paper_broker.
    return SimpleNamespace(
        is_paper=False, paper=False, is_connected=True, _connected=True,
        account_mode="LIVE", base_url="https://api.alpaca.markets",
        entry_gate=None,
    )


def _sig(sym, conf, entry, stop, rr=1.9, strategy=StrategyName.CANDLESTICK,
         intent=OrderIntent.ENTRY):
    risk = round(entry - stop, 4)
    return TradeSignal(
        symbol=sym, strategy=strategy, side="BUY", confidence=conf,
        entry_price=entry, stop_price=stop,
        target_price=round(entry + risk * rr, 4),
        atr=0.05, risk_per_share=risk, reason="nov19-replay",
        bar_timestamp=BAR, intent=intent,
    )


NOV19 = [
    ("GOOGL", 0.69, 291.9789, 291.63),
    ("BAC", 0.62, 49.28, 49.09),
    ("CRM", 0.78, 192.90, 191.33),
    ("SPY", 0.62, 737.02, 734.55),
]


def test_helper_allow_list():
    assert _texture_allows_entry(StrategyName.CANDLESTICK, "SIDEWAYS") is False
    assert _texture_allows_entry("CANDLESTICK", "SIDEWAYS") is False
    assert _texture_allows_entry(StrategyName.MEAN_REVERSION, "SIDEWAYS") is True
    assert _texture_allows_entry(StrategyName.VWAP_BOUNCE, "SIDEWAYS") is True
    assert _texture_allows_entry(StrategyName.CANDLESTICK, "TRENDING") is True


def test_helper_missing_config_fails_closed():
    assert _texture_allows_entry(StrategyName.MEAN_REVERSION, "SIDEWAYS") is True
    assert _texture_allows_entry(StrategyName.CANDLESTICK, "VOLATILE") is True
    assert _texture_allows_entry("ANYTHING", "NO_SUCH_TEXTURE") is False


def test_nov19_four_blocked_zero_submits(monkeypatch, readiness, sideways):
    from unittest.mock import patch
    with patch.object(order_manager, "_place_bracket_order_once",
                      side_effect=AssertionError("submit must never be reached")) as m:
        for sym, conf, entry, stop in NOV19:
            res = execute_signal(
                _sig(sym, conf, entry, stop), bridge=None, equity=100000.0,
                current_pnl=0.0, dry_run=True,
                regime_result=sideways, entry_readiness=readiness,
            )
            assert res["status"] == "REJECTED", (sym, res)
            assert "TEXTURE_NOT_ALLOWED" in res["reason"], (sym, res)
        assert m.call_count == 0


def test_experiment_flag_cannot_override_submit_boundary(monkeypatch, readiness,
                                                         sideways, paper_bridge):
    """Paper broker + PAPER_EXPERIMENT_LANE_ENABLED=True + SIDEWAYS + CANDLESTICK.

    Upstream Lane-5 admits the paper-experiment cell (documents the Nov 19 leak
    path), but the order-submit boundary still BLOCKs with zero broker submits.
    """
    from unittest.mock import patch
    monkeypatch.setattr(config, "PAPER_EXPERIMENT_LANE_ENABLED", True)

    probe = _sig("SPY", 0.62, 737.02, 734.55)
    admitted, is_experiment, cell = is_strategy_admitted_for_texture(
        strategy=probe.strategy, market_texture="SIDEWAYS",
        bridge=paper_bridge, signal=probe,
    )
    assert admitted is True and is_experiment is True
    assert cell == "CANDLESTICK_SIDEWAYS"

    with patch.object(order_manager, "_place_bracket_order_once",
                      side_effect=AssertionError("submit must never be reached")) as m:
        for sym, conf, entry, stop in NOV19:
            res = execute_signal(
                _sig(sym, conf, entry, stop), bridge=paper_bridge, equity=100000.0,
                current_pnl=0.0, dry_run=False,
                regime_result=sideways, entry_readiness=readiness,
            )
            assert res["status"] == "REJECTED", (sym, res)
            assert "TEXTURE_NOT_ALLOWED" in res["reason"], (sym, res)
        assert m.call_count == 0


def test_allowed_strategies_reach_submit_stage(monkeypatch, readiness, sideways):
    """MR/VB in SIDEWAYS pass the texture gate and reach the DRY_RUN submit point."""
    from unittest.mock import patch
    monkeypatch.setattr(config, "SPY_TREND_GUARD_ENABLED", False)
    with patch.object(order_manager, "_place_bracket_order_once",
                      side_effect=AssertionError("dry_run must not submit")):
        for strat in (StrategyName.MEAN_REVERSION, StrategyName.VWAP_BOUNCE):
            res = execute_signal(
                _sig("AAPL", 0.80, 100.00, 99.50, strategy=strat),
                bridge=None, equity=100000.0, current_pnl=0.0, dry_run=True,
                regime_result=sideways, entry_readiness=readiness,
            )
            assert res["status"] == "DRY_RUN", (strat, res)


def test_exit_intent_reaches_protection_path(readiness, sideways):
    """Protective exits are not subject to the entry allow-list gate."""
    res = execute_signal(
        _sig("GOOGL", 0.69, 291.9789, 291.63, intent=OrderIntent.STOP_PROTECTION),
        bridge=None, equity=100000.0, current_pnl=0.0, dry_run=True,
        regime_result=sideways, entry_readiness=readiness,
    )
    assert "TEXTURE" not in res["reason"], res
    assert res["status"] == "DRY_RUN", res


def test_missing_allow_list_fails_closed(monkeypatch, readiness):
    """SIDEWAYS config unreadable -> entries BLOCK (fail-closed), never leak."""
    cfg = {k: dict(v) for k, v in config.MARKET_REGIME_SETTINGS.items()}
    cfg.pop("SIDEWAYS", None)
    monkeypatch.setattr(config, "MARKET_REGIME_SETTINGS", cfg)
    tex = SimpleNamespace(market_texture="SIDEWAYS")
    for strat in (StrategyName.CANDLESTICK, StrategyName.MEAN_REVERSION):
        res = execute_signal(
            _sig("AAPL", 0.80, 100.00, 99.50, strategy=strat),
            bridge=None, equity=100000.0, current_pnl=0.0, dry_run=True,
            regime_result=tex, entry_readiness=readiness,
        )
        assert res["status"] == "REJECTED", (strat, res)
        assert "TEXTURE_ALLOW_LIST_MISSING" in res["reason"], (strat, res)


def test_gate_precedes_microdip_in_source():
    import inspect
    src = inspect.getsource(order_manager.execute_signal)
    assert src.index("TEXTURE_NOT_ALLOWED: strategy") < src.index("SPY_MICRO_DIP_ALLOW_WITH_PENALTY")
    assert src.index("TEXTURE_ALLOW_LIST_MISSING") < src.index("SPY_MICRO_DIP_ALLOW_WITH_PENALTY")
    assert src.index("without usable market_texture") < src.index("SPY_MICRO_DIP_ALLOW_WITH_PENALTY")
    # Gate path must use the strict raw_texture (no TRENDING fallback).
    assert "_texture_allows_entry(signal.strategy, raw_texture)" in src
    assert "_texture_allows_entry(signal.strategy, market_texture)" not in src


def test_auto_entry_none_regime_blocked_zero_submits(monkeypatch, readiness, paper_bridge):
    """Automatic/unknown caller + regime_result=None -> BLOCK, submit 0."""
    from unittest.mock import patch
    monkeypatch.setattr(config, "DAYTRADE_REQUIRE_ENTRY_READINESS", False)
    with patch.object(order_manager, "_place_bracket_order_once",
                      side_effect=AssertionError("submit must never be reached")) as m:
        res = execute_signal(
            _sig("GOOGL", 0.69, 291.9789, 291.63), bridge=paper_bridge,
            equity=100000.0, current_pnl=0.0, dry_run=False,
            regime_result=None, entry_readiness=None,
        )
        assert res["status"] == "REJECTED", res
        assert "REGIME_CONTEXT_MISSING" in res["reason"], res
        assert m.call_count == 0


def test_explicit_manual_none_reaches_next_risk_gate(monkeypatch, paper_bridge):
    """main.py manual handler opt-in (manual_entry=True) + regime None.

    The production call site always passes a real bridge (main.py:2726), so the
    bypass is verified WITH a paper broker: texture gate skipped and logged as
    MANUAL_ENTRY_REGIME_UNKNOWN, remaining risk gates still apply, and with
    readiness disabled the MANUAL signal reaches the DRY_RUN submit point.
    """
    from unittest.mock import patch
    monkeypatch.setattr(config, "DAYTRADE_REQUIRE_ENTRY_READINESS", False)
    monkeypatch.setattr(config, "SPY_TREND_GUARD_ENABLED", False)
    calls = _ledger_spy(monkeypatch)
    with patch.object(order_manager, "_place_bracket_order_once",
                      side_effect=AssertionError("dry_run must not submit")):
        res = execute_signal(
            _sig("AAPL", 1.00, 100.00, 98.00, strategy="MANUAL"),
            bridge=paper_bridge, equity=100000.0, current_pnl=0.0, dry_run=True,
            regime_result=None, entry_readiness=None, manual_entry=True,
        )
        assert "REGIME_CONTEXT_MISSING" not in res["reason"], res
        assert "TEXTURE" not in res["reason"], res
        assert res["status"] == "DRY_RUN", res
    passes = [c for c in calls if c.get("decision") == "PASS"]
    assert len(passes) == 1, calls
    assert _code(passes[0].get("reason_code")) == "MANUAL_ENTRY_REGIME_UNKNOWN", passes[0]


def test_manual_without_bridge_blocked_zero_submits(monkeypatch):
    """manual_entry=True + regime None + bridge=None -> BLOCK, no PASS logged.

    _assert_paper_broker(None) returns "" because a missing bridge is
    unverifiable, not verified. The manual exception must therefore deny a
    missing bridge BEFORE consulting the helper, and must not record the
    MANUAL_ENTRY_REGIME_UNKNOWN PASS that a verified paper broker earns.
    dry_run=False proves the guard fires on the real submit path, where the
    outer paper gate (order_manager.py:1793) also passes on a None bridge.
    """
    from unittest.mock import patch
    assert _assert_paper_broker(None) == ""  # documents the helper's blind spot
    monkeypatch.setattr(config, "DAYTRADE_REQUIRE_ENTRY_READINESS", False)
    calls = _ledger_spy(monkeypatch)
    with patch.object(order_manager, "_place_bracket_order_once",
                      side_effect=AssertionError("submit must never be reached")) as m:
        res = execute_signal(
            _sig("AAPL", 1.00, 100.00, 98.00, strategy="MANUAL"),
            bridge=None, equity=100000.0, current_pnl=0.0, dry_run=False,
            regime_result=None, entry_readiness=None, manual_entry=True,
        )
        assert res["status"] == "REJECTED", res
        assert "REGIME_CONTEXT_MISSING" in res["reason"], res
        assert "bridge missing" in res["reason"], res
        assert m.call_count == 0
    assert not any(c.get("decision") == "PASS" for c in calls), calls
    assert not any(_code(c.get("reason_code")) == "MANUAL_ENTRY_REGIME_UNKNOWN" for c in calls), calls
    rejects = [c for c in calls if c.get("decision") == "REJECT"]
    assert len(rejects) == 1, calls
    assert _code(rejects[0].get("reason_code")) == "REGIME_CONTEXT_MISSING", rejects[0]


def test_manual_branch_guards_none_bridge_before_helper():
    """Source guard: the None-bridge denial precedes _assert_paper_broker()."""
    import inspect
    src = inspect.getsource(order_manager.execute_signal)
    manual = src.index("if manual_entry is True:")
    none_guard = src.index("if bridge is None:", manual)
    helper = src.index("_assert_paper_broker(bridge)", manual)
    assert manual < none_guard < helper


def test_helper_missing_texture_fails_closed():
    """No TRENDING fallback: missing/empty texture never allows entry."""
    assert _texture_allows_entry(StrategyName.CANDLESTICK, None) is False
    assert _texture_allows_entry(StrategyName.CANDLESTICK, "") is False
    assert _texture_allows_entry(StrategyName.CANDLESTICK, "   ") is False
    assert _texture_allows_entry(StrategyName.MEAN_REVERSION, None) is False
    assert _extract_market_texture(SimpleNamespace()) is None
    assert _extract_market_texture(SimpleNamespace(market_texture=None)) is None
    assert _extract_market_texture(SimpleNamespace(market_texture="")) is None
    assert _extract_market_texture(SimpleNamespace(market_texture="   ")) is None
    assert _extract_market_texture(SimpleNamespace(market_texture="SIDEWAYS")) == "SIDEWAYS"


def test_auto_entry_missing_texture_attr_blocked_zero_submits(monkeypatch):
    """Automatic entry + regime without usable texture -> REGIME_CONTEXT_MISSING, submit 0."""
    from unittest.mock import patch
    monkeypatch.setattr(config, "DAYTRADE_REQUIRE_ENTRY_READINESS", False)
    regimes = [
        SimpleNamespace(),  # attribute missing
        SimpleNamespace(market_texture=None),
        SimpleNamespace(market_texture=""),
    ]
    with patch.object(order_manager, "_place_bracket_order_once",
                      side_effect=AssertionError("submit must never be reached")) as m:
        for i, reg in enumerate(regimes):
            res = execute_signal(
                _sig("GOOGL", 0.69, 291.9789, 291.63), bridge=None,
                equity=100000.0, current_pnl=0.0, dry_run=True,
                regime_result=reg, entry_readiness=None,
            )
            assert res["status"] == "REJECTED", (i, res)
            assert "REGIME_CONTEXT_MISSING" in res["reason"], (i, res)
        assert m.call_count == 0


def test_manual_live_bridge_blocked_zero_submits(monkeypatch, live_bridge):
    """manual_entry=True + NON-paper bridge + regime None -> BLOCK, submit 0."""
    from unittest.mock import patch
    assert _assert_paper_broker(live_bridge) != ""
    monkeypatch.setattr(config, "DAYTRADE_REQUIRE_ENTRY_READINESS", False)
    with patch.object(order_manager, "_place_bracket_order_once",
                      side_effect=AssertionError("submit must never be reached")) as m:
        res = execute_signal(
            _sig("AAPL", 1.00, 100.00, 98.00, strategy="MANUAL"),
            bridge=live_bridge, equity=100000.0, current_pnl=0.0, dry_run=True,
            regime_result=None, entry_readiness=None, manual_entry=True,
        )
        assert res["status"] == "REJECTED", res
        assert "REGIME_CONTEXT_MISSING" in res["reason"], res
        assert m.call_count == 0


def test_protective_exit_none_regime_reaches_exit_path(monkeypatch):
    """Protective stop with regime None bypasses entry gates to exit handler.

    Contrast: the same missing context as an ENTRY is REJECTED at the entry
    readiness gate, while STOP_PROTECTION bypasses BOTH the readiness gate
    and the texture gate and reaches the DRY_RUN submit point. Zero broker
    submits in both legs (dry_run). That the bypass is not a dead end -- the
    intent reaches the shared submit call rather than a side path -- is pinned
    structurally by test_exit_intent_is_not_diverted_between_gate_and_submit.
    """
    from unittest.mock import patch
    # Keep the default readiness requirement ON to prove the exit path
    # genuinely bypasses the entry readiness gate.
    monkeypatch.setattr(config, "DAYTRADE_REQUIRE_ENTRY_READINESS", True)
    with patch.object(order_manager, "_place_bracket_order_once",
                      side_effect=AssertionError("dry_run must not submit")) as m:
        entry_res = execute_signal(
            _sig("GOOGL", 0.69, 291.9789, 291.63, intent=OrderIntent.ENTRY),
            bridge=None, equity=100000.0, current_pnl=0.0, dry_run=True,
            regime_result=None, entry_readiness=None,
        )
        assert entry_res["status"] == "REJECTED", entry_res
        assert "ENTRY_READINESS_CONTEXT_MISSING" in entry_res["reason"], entry_res
        exit_res = execute_signal(
            _sig("GOOGL", 0.69, 291.9789, 291.63, intent=OrderIntent.STOP_PROTECTION),
            bridge=None, equity=100000.0, current_pnl=0.0, dry_run=True,
            regime_result=None, entry_readiness=None,
        )
        assert "ENTRY_READINESS" not in exit_res["reason"], exit_res
        assert "REGIME_CONTEXT_MISSING" not in exit_res["reason"], exit_res
        assert "TEXTURE" not in exit_res["reason"], exit_res
        assert exit_res["status"] == "DRY_RUN", exit_res
        assert m.call_count == 0


def test_protective_exit_sideways_bypasses_allow_list(monkeypatch, readiness, sideways):
    """SIDEWAYS + CANDLESTICK STOP_PROTECTION is NOT allow-list blocked."""
    from unittest.mock import patch
    with patch.object(order_manager, "_place_bracket_order_once",
                      side_effect=AssertionError("dry_run must not submit")) as m:
        res = execute_signal(
            _sig("GOOGL", 0.69, 291.9789, 291.63, intent=OrderIntent.STOP_PROTECTION),
            bridge=None, equity=100000.0, current_pnl=0.0, dry_run=True,
            regime_result=sideways, entry_readiness=readiness,
        )
        assert "TEXTURE_NOT_ALLOWED" not in res["reason"], res
        assert "TEXTURE_ALLOW_LIST_MISSING" not in res["reason"], res
        assert res["status"] == "DRY_RUN", res
        assert m.call_count == 0


def test_exit_intent_is_not_diverted_between_gate_and_submit():
    """STOP_PROTECTION is not routed to a side path after the texture gate.

    The behavioral exit tests stop at the DRY_RUN short-circuit, which proves
    the entry gates are bypassed but not that a real exit would be submitted.
    Pin the structure instead: inside the entry-only gate branch the next early
    return is the dry_run short-circuit, it sits immediately before the shared
    submit call, and no further EXIT_INTENTS routing happens in between. So an
    exit intent that clears these gates proceeds to _place_bracket_order_once
    exactly like an entry would.
    """
    import inspect
    src = inspect.getsource(order_manager.execute_signal)
    branch = src.index("if signal_intent not in EXIT_INTENTS:")
    dry = src.index('result["status"] = "DRY_RUN"')
    submit = src.index("order = _place_bracket_order_once(")
    assert branch < dry < submit
    assert "EXIT_INTENTS" not in src[branch + len("if signal_intent not in EXIT_INTENTS:"):submit]


def test_manual_entry_still_checked_when_texture_known(monkeypatch, readiness, sideways):
    """SIDEWAYS known: manual flag does NOT override the allow-list."""
    res = execute_signal(
        _sig("GOOGL", 0.69, 291.9789, 291.63), bridge=None,
        equity=100000.0, current_pnl=0.0, dry_run=True,
        regime_result=sideways, entry_readiness=readiness, manual_entry=True,
    )
    assert res["status"] == "REJECTED", res
    assert "TEXTURE_NOT_ALLOWED" in res["reason"], res
