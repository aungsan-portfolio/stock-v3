"""
tests/test_sector_rotation_swing.py - Unit & contract tests for Feature-Flagged Swing Sector
Rotation, Sector-Balanced BUY Quotas, Safe Benchmark Eligibility, and Incremental Model Integrity.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

import config
from strategies import sector_rotation_swing as srs

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class _Sig:
    symbol: str
    action: str
    confidence: float
    reason: str = "model"
    gate_block_reason: str | None = None


def _telem(sym: str, rs_5d: float, ret_1d: float = 0.0, valid: bool = True):
    return SimpleNamespace(symbol=sym, rs_5d=rs_5d, ret_1d_etf=ret_1d, valid=valid)


def _df_above_sma20():
    closes = [100.0] * 19 + [105.0]
    return pd.DataFrame({"Close": closes})


def _df_below_sma20():
    closes = [100.0] * 19 + [95.0]
    return pd.DataFrame({"Close": closes})


class TestSwingWatchlistAndBenchmarks:
    def test_base_watchlist_preserved_and_rotation_additions_merged_by_flag(self):
        assert len(config.WATCHLIST) == 20
        with patch.object(config, "ENABLE_SWING_SECTOR_ROTATION", True):
            eff = srs.get_effective_swing_watchlist(config.WATCHLIST)
            for sym in ("CEG", "VST", "ETN", "XLU", "XLF", "XLE", "IWM", "WMT", "LLY"):
                assert sym in eff
                assert sym in config.SECTOR_MAPPINGS
            assert len(eff) == 29
        with patch.object(config, "ENABLE_SWING_SECTOR_ROTATION", False):
            eff_off = srs.get_effective_swing_watchlist(config.WATCHLIST)
            assert len(eff_off) == 20
            assert "CEG" not in eff_off

    def test_observation_only_benchmarks_stay_protected_while_rotation_etfs_tradable(self):
        # XLP, XLK, SOXX remain non-tradable observation benchmarks
        assert "XLP" in config.NON_TRADABLE_BENCHMARKS
        assert "SOXX" in config.NON_TRADABLE_BENCHMARKS
        assert "XLK" in config.NON_TRADABLE_BENCHMARKS
        # SPY, XLV, XLU, XLF, XLE are eligible when rotation is enabled
        for sym in ("SPY", "XLV", "XLU", "XLF", "XLE"):
            assert sym not in config.NON_TRADABLE_BENCHMARKS


class TestSwingChipRotationFailClosed:
    def test_activates_on_soxx_selloff_below_vix_panic_cap(self):
        macro = {"regime": "SIDEWAYS_HIGH_VOL", "vix": 26.3, "allows_new_entries": False}
        telem = [_telem("SOXX", rs_5d=-0.045, ret_1d=-0.032), _telem("XLV", rs_5d=0.025)]
        with patch.object(config, "ENABLE_SWING_SECTOR_ROTATION", True), \
             patch.object(config, "SWING_SECTOR_ROTATION_REGIME_EXEMPT", True):
            ok, reason = srs.evaluate_swing_chip_rotation(macro, telem)
            assert ok is True and "swing_chip_rotation" in reason

            # Healthcare (XLV rs_5d > 0) and Power (CEG close > SMA20) qualify
            ex_xlv, msg_xlv = srs.is_swing_rotation_exempt("XLV", _df_below_sma20(), macro, telem)
            assert ex_xlv is True and "ROTATION_EXEMPT" in msg_xlv

            ex_ceg, _ = srs.is_swing_rotation_exempt("CEG", _df_above_sma20(), macro, telem)
            assert ex_ceg is True

            # Tech/Chip (NVDA, AMD) NEVER exempt
            assert srs.is_swing_rotation_exempt("NVDA", _df_above_sma20(), macro, telem)[0] is False
            assert srs.is_swing_rotation_exempt("AMD", _df_above_sma20(), macro, telem)[0] is False

    def test_fails_closed_on_vix_panic_bear_crash_or_data_invalid(self):
        telem = [_telem("SOXX", rs_5d=-0.05, ret_1d=-0.04), _telem("XLV", rs_5d=0.02)]
        with patch.object(config, "ENABLE_SWING_SECTOR_ROTATION", True), \
             patch.object(config, "SWING_SECTOR_ROTATION_REGIME_EXEMPT", True):
            # VIX >= 28 panic -> fail closed
            assert srs.evaluate_swing_chip_rotation({"regime": "SIDEWAYS_HIGH_VOL", "vix": 31.0}, telem)[0] is False
            # Sustained TRENDING_BEAR with VIX >= 25 -> fail closed
            assert srs.evaluate_swing_chip_rotation({"regime": "TRENDING_BEAR", "vix": 26.0}, telem)[0] is False
            # DATA_INVALID -> fail closed
            assert srs.evaluate_swing_chip_rotation({"regime": "DATA_INVALID", "vix": 20.0}, telem)[0] is False
            # Missing SOXX telemetry -> fail closed
            assert srs.evaluate_swing_chip_rotation({"regime": "SIDEWAYS_HIGH_VOL", "vix": 25.0}, [])[0] is False
            # Flag OFF -> fail closed
        with patch.object(config, "ENABLE_SWING_SECTOR_ROTATION", False):
            assert srs.evaluate_swing_chip_rotation({"regime": "SIDEWAYS_HIGH_VOL", "vix": 26.0}, telem)[0] is False


class TestSwingSignalQuotaAndRanking:
    def test_caps_buy_signals_per_sector_and_suppresses_chips_during_rotation(self):
        sigs = [
            _Sig("NVDA", "BUY", 0.90),
            _Sig("AMD", "BUY", 0.88),
            _Sig("AVGO", "BUY", 0.86),
            _Sig("XLV", "BUY", 0.78),
            _Sig("LLY", "BUY", 0.76),
            _Sig("UNH", "BUY", 0.74),
            _Sig("CEG", "BUY", 0.72),
            _Sig("NVDA", "SELL", 0.95),  # protective exit must NEVER be touched
        ]
        with patch.object(config, "ENABLE_SWING_SECTOR_ROTATION", True), \
             patch.object(config, "SWING_MAX_BUY_SIGNALS_PER_SECTOR", 2):
            # Normal regime: Tech/Chips capped at 2 (AVGO -> HOLD), Healthcare capped at 2 (UNH -> HOLD), CEG BUY preserved
            normal = srs.rank_and_balance_swing_signals(sigs, chip_rotation_active=False)
            buys = [s.symbol for s in normal if s.action == "BUY"]
            assert buys == ["NVDA", "AMD", "XLV", "LLY", "CEG"]
            sells = [s.symbol for s in normal if s.action == "SELL"]
            assert sells == ["NVDA"]

            # Chip rotation active: ALL Tech/Chip BUYs suppressed -> HOLD; non-chip BUYs prioritized first
            rotated = srs.rank_and_balance_swing_signals(sigs, chip_rotation_active=True)
            rot_buys = [s.symbol for s in rotated if s.action == "BUY"]
            assert rot_buys == ["XLV", "LLY", "CEG"]
            assert rotated[0].symbol == "XLV" and rotated[0].action == "BUY"
            assert any(s.symbol == "NVDA" and s.action == "SELL" for s in rotated)

    def test_predictor_and_lstm_merge_wiring_present(self):
        pred_src = (REPO_ROOT / "predictor.py").read_text(encoding="utf-8")
        lstm_src = (REPO_ROOT / "lstm_engine.py").read_text(encoding="utf-8")
        bridge_src = (REPO_ROOT / "alpaca_bridge.py").read_text(encoding="utf-8")
        assert "get_effective_swing_watchlist" in pred_src
        assert "is_swing_rotation_exempt" in pred_src
        assert "rank_and_balance_swing_signals" in pred_src
        assert "LSTM checkpoint merged" in lstm_src
        assert "is_bridge_swing_rotation_exempt" in bridge_src


class TestBridgeSwingRotationExemption:
    def _dec(self, regime_name: str, vix: float):
        return SimpleNamespace(regime=SimpleNamespace(value=regime_name), vix=vix, allows_new_entries=False)

    def _sig(self, symbol: str, reason: str, vix: float = 24.3):
        return SimpleNamespace(symbol=symbol, action="BUY", reason=reason, vix=vix)

    def test_allows_verified_non_chip_rotation_signal_in_bridge(self):
        tag = "RF=0.72 -> ROTATION_EXEMPT[FINANCIALS XLF 5dRS=+2.01%, swing_chip_rotation (VIX=24.3)]"
        with patch.object(config, "ENABLE_SWING_SECTOR_ROTATION", True), \
             patch.object(config, "SWING_SECTOR_ROTATION_REGIME_EXEMPT", True), \
             patch.object(config, "SWING_ROTATION_MAX_VIX", 28.0), \
             patch.object(config, "SWING_CRASH_VETO_BEAR_VIX_THRESHOLD", 25.0):
            # TRENDING_BEAR + VIX < 25 -> exempt for non-chip XLF / XLV / CEG
            ok_xlf, msg_xlf = srs.is_bridge_swing_rotation_exempt("XLF", self._sig("XLF", tag, 24.3), self._dec("TRENDING_BEAR", 24.3))
            ok_xlv, _ = srs.is_bridge_swing_rotation_exempt("XLV", self._sig("XLV", tag, 24.3), self._dec("TRENDING_BEAR", 24.3))
            ok_ceg, _ = srs.is_bridge_swing_rotation_exempt("CEG", self._sig("CEG", tag, 24.3), self._dec("TRENDING_BEAR", 24.3))
            assert ok_xlf is True and "C16_BRIDGE_ROTATION_EXEMPT" in msg_xlf
            assert ok_xlv is True and ok_ceg is True

            # TRANSITIONING + VIX 26.5 (< 28) -> exempt for non-chip
            ok_tr, _ = srs.is_bridge_swing_rotation_exempt("XLV", self._sig("XLV", tag, 26.5), self._dec("TRANSITIONING", 26.5))
            assert ok_tr is True

            # Tech/Chip symbol NEVER exempt even if tag injected
            ok_nvda, r_nvda = srs.is_bridge_swing_rotation_exempt("NVDA", self._sig("NVDA", tag, 24.3), self._dec("TRENDING_BEAR", 24.3))
            assert ok_nvda is False and r_nvda == "not_non_chip_symbol"

            # Missing predictor ROTATION_EXEMPT tag -> fail closed
            ok_notag, r_notag = srs.is_bridge_swing_rotation_exempt("XLF", self._sig("XLF", "RF=0.72", 24.3), self._dec("TRENDING_BEAR", 24.3))
            assert ok_notag is False and r_notag == "missing_predictor_rotation_tag"

            # TRENDING_BEAR + VIX >= 25.0 -> fail closed (C12 bear crash veto)
            ok_bear, r_bear = srs.is_bridge_swing_rotation_exempt("XLF", self._sig("XLF", tag, 25.5), self._dec("TRENDING_BEAR", 25.5))
            assert ok_bear is False and "bear_crash_veto" in r_bear

            # Systemic VIX >= 28.0 -> fail closed
            ok_panic, r_panic = srs.is_bridge_swing_rotation_exempt("XLF", self._sig("XLF", tag, 28.5), self._dec("TRANSITIONING", 28.5))
            assert ok_panic is False and "systemic_vix_panic" in r_panic

            # DATA_INVALID -> fail closed
            ok_inv, r_inv = srs.is_bridge_swing_rotation_exempt("XLF", self._sig("XLF", tag, 20.0), self._dec("DATA_INVALID", 20.0))
            assert ok_inv is False and r_inv == "data_invalid_fail_closed"

        # Flag OFF -> fail closed
        with patch.object(config, "ENABLE_SWING_SECTOR_ROTATION", False):
            assert srs.is_bridge_swing_rotation_exempt("XLF", self._sig("XLF", tag, 24.3), self._dec("TRENDING_BEAR", 24.3))[0] is False
