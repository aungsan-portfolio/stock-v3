"""
tests/test_sector_rotation_daytrade.py - Unit & integration tests for the Feature-Flagged
Daytrade Sector-Balanced Scanner, Per-Sector Quota & Auto-Rotation System.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import config
from strategies import intraday_risk as ir
from strategies import sector_rotation_daytrade as srd
from strategies.scanner import premarket_scanner as pms

REPO_ROOT = Path(__file__).resolve().parent.parent


def _regime(mode="RISK_OFF", soxx=-3.5, qqq=-1.6, spy=-0.4, status="VALID"):
    data = {}
    if soxx is not None:
        data["SOXX"] = {"pct": soxx, "status": status}
    if qqq is not None:
        data["QQQ"] = {"pct": qqq, "status": status}
    if spy is not None:
        data["SPY"] = {"pct": spy, "status": status}
    return SimpleNamespace(
        mode=mode,
        score=-4 if mode == "RISK_OFF" else 0,
        allow_new_longs=(mode != "RISK_OFF"),
        halt_new_entries=(mode == "RISK_OFF"),
        allow_inverse_etf_longs=(mode == "RISK_OFF"),
        data=data,
    )


def _cand(symbol: str, score: float):
    return SimpleNamespace(symbol=symbol, score=score)


class TestWatchlistAndTaxonomy:
    def test_base_watchlist_count_unchanged_and_effective_merges_rotation_pool(self):
        assert len(config.DAYTRADE_WATCHLIST) == config.EXPECTED_DAYTRADE_WATCHLIST_COUNT == 31
        with patch.object(config, "ENABLE_SECTOR_ROTATION_DAYTRADE", True):
            eff = srd.get_effective_daytrade_watchlist(config.DAYTRADE_WATCHLIST)
            for sym in ("XLV", "XLF", "XLE", "XLU", "IWM", "CEG", "VST", "ETN"):
                assert sym in eff
            assert len(eff) == 39
        with patch.object(config, "ENABLE_SECTOR_ROTATION_DAYTRADE", False):
            eff_off = srd.get_effective_daytrade_watchlist(config.DAYTRADE_WATCHLIST)
            assert len(eff_off) == 31
            assert "XLV" not in eff_off

    def test_sector_classification_separates_chips_from_rotation_sectors(self):
        for chip in ("NVDA", "AMD", "MU", "AVGO", "AAPL", "MSFT", "QQQ"):
            assert srd.get_symbol_sector(chip) == "TECH_CHIP"
            assert srd.is_non_chip_rotation_symbol(chip) is False
        for sym, expected in [
            ("XLV", "HEALTHCARE"), ("LLY", "HEALTHCARE"), ("UNH", "HEALTHCARE"),
            ("WMT", "RETAIL"), ("COST", "RETAIL"),
            ("XLU", "POWER_GRID"), ("CEG", "POWER_GRID"), ("VST", "POWER_GRID"), ("ETN", "POWER_GRID"),
            ("XLF", "FINANCIALS"), ("JPM", "FINANCIALS"),
            ("XLE", "ENERGY"), ("XOM", "ENERGY"),
            ("IWM", "VALUE_INDEX"),
        ]:
            assert srd.get_symbol_sector(sym) == expected
            assert srd.is_non_chip_rotation_symbol(sym) is True


class TestChipRotationRegimeFailClosed:
    def test_activates_on_chip_selloff_when_broad_market_not_crashing(self):
        with patch.object(config, "ENABLE_SECTOR_ROTATION_DAYTRADE", True), \
             patch.object(config, "SECTOR_ROTATION_RISK_OFF_EXEMPT", True):
            ok, reason = srd.is_chip_rotation_regime(_regime(mode="RISK_OFF", soxx=-4.2, qqq=-1.8, spy=-0.3))
            assert ok is True and "chip_rotation_active" in reason

    def test_fails_closed_on_systemic_crash_or_missing_data_or_degraded(self):
        with patch.object(config, "ENABLE_SECTOR_ROTATION_DAYTRADE", True), \
             patch.object(config, "SECTOR_ROTATION_RISK_OFF_EXEMPT", True):
            # Broad SPY crash <= -2.0% -> fail closed
            ok_crash, r_crash = srd.is_chip_rotation_regime(_regime(mode="RISK_OFF", soxx=-6.0, qqq=-3.5, spy=-2.6))
            assert ok_crash is False and "systemic_market_crash" in r_crash

            # DATA_DEGRADED -> fail closed
            ok_deg, _ = srd.is_chip_rotation_regime(_regime(mode="DATA_DEGRADED", soxx=-4.0, qqq=-2.0, spy=-0.3))
            assert ok_deg is False

            # Missing SPY data (e.g., bare legacy RISK_OFF mock) -> fail closed
            ok_empty, _ = srd.is_chip_rotation_regime(_regime(mode="RISK_OFF", soxx=None, qqq=None, spy=None))
            assert ok_empty is False

            # Invalid benchmark status -> fail closed
            ok_stale, _ = srd.is_chip_rotation_regime(_regime(mode="RISK_OFF", soxx=-4.0, spy=-0.3, status="STALE"))
            assert ok_stale is False

    def test_disabled_flag_never_exempts(self):
        with patch.object(config, "ENABLE_SECTOR_ROTATION_DAYTRADE", False):
            ok, _ = srd.is_chip_rotation_regime(_regime(mode="RISK_OFF", soxx=-5.0, qqq=-2.0, spy=-0.2))
            assert ok is False

    def test_rotation_exemption_allows_defensives_and_blocks_chips(self):
        reg = _regime(mode="RISK_OFF", soxx=-4.0, qqq=-1.7, spy=-0.2)
        with patch.object(config, "ENABLE_SECTOR_ROTATION_DAYTRADE", True), \
             patch.object(config, "SECTOR_ROTATION_RISK_OFF_EXEMPT", True):
            for sym in ("XLV", "XLF", "XLE", "XLU", "IWM", "CEG", "ETN", "WMT", "JPM", "UNH"):
                assert srd.is_rotation_exempt_signal(reg, SimpleNamespace(symbol=sym, side="BUY")) is True
            for chip in ("NVDA", "AMD", "MU", "AVGO", "AAPL", "QQQ"):
                assert srd.is_rotation_exempt_signal(reg, SimpleNamespace(symbol=chip, side="BUY")) is False
            # Short and inverse ETFs are NOT rotation-long exempt
            assert srd.is_rotation_exempt_signal(reg, SimpleNamespace(symbol="XLV", side="SELL")) is False
            assert srd.is_rotation_exempt_signal(reg, SimpleNamespace(symbol="SOXS", side="BUY")) is False


class TestSectorBalancedScannerAndQuotas:
    def test_scanner_caps_chips_and_reserves_slots_for_other_sectors(self):
        # 5 highest-scoring symbols are all Tech/Chips; non-chips follow right behind
        cands = [
            _cand("NVDA", 9.9), _cand("AMD", 9.5), _cand("MU", 9.1), _cand("AVGO", 8.8), _cand("TSLA", 8.5),
            _cand("XLV", 7.0), _cand("WMT", 6.8), _cand("CEG", 6.5), _cand("JPM", 6.2), _cand("XLE", 5.9), _cand("IWM", 5.5),
        ]
        with patch.object(config, "ENABLE_SECTOR_ROTATION_DAYTRADE", True), \
             patch.object(config, "SCAN_SECTOR_BALANCED_MAX_CANDIDATES", 8), \
             patch.object(config, "SCAN_MAX_CANDIDATES_PER_SECTOR", 2), \
             patch.object(config, "SCAN_MAX_TECH_CHIP_CANDIDATES", 2):
            picked = [c.symbol for c in srd.select_sector_balanced_candidates(cands, max_candidates=5, chip_rotation_active=False)]
            assert len(picked) == 8
            chips_picked = [s for s in picked if srd.get_symbol_sector(s) == "TECH_CHIP"]
            assert chips_picked == ["NVDA", "AMD"]  # Strictly capped at 2
            for non_chip in ("XLV", "WMT", "CEG", "JPM", "XLE", "IWM"):
                assert non_chip in picked

            # During active chip selloff: 0 chips admitted, all non-chips promoted!
            picked_rot = [c.symbol for c in srd.select_sector_balanced_candidates(cands, max_candidates=5, chip_rotation_active=True)]
            assert all(srd.get_symbol_sector(s) != "TECH_CHIP" for s in picked_rot)
            assert picked_rot == ["XLV", "WMT", "CEG", "JPM", "XLE", "IWM"]

        # Flag OFF preserves exact legacy top-5 slice
        with patch.object(config, "ENABLE_SECTOR_ROTATION_DAYTRADE", False):
            picked_legacy = [c.symbol for c in srd.select_sector_balanced_candidates(cands, max_candidates=5)]
            assert picked_legacy == ["NVDA", "AMD", "MU", "AVGO", "TSLA"]

    def test_premarket_filter_uses_etf_tier_thresholds_for_sector_etfs(self):
        with patch.object(config, "ENABLE_SECTOR_ROTATION_DAYTRADE", True), \
             patch.object(config, "SCAN_MIN_GAP_PCT", 1.0), \
             patch.object(config, "SCAN_MIN_RELATIVE_VOLUME", 0.8), \
             patch.object(config, "SCAN_SECTOR_ETF_MIN_GAP_PCT", 0.35), \
             patch.object(config, "SCAN_SECTOR_ETF_MIN_RVOL", 0.50), \
             patch("strategies.scanner.premarket_scanner._average_daily_volume", return_value=5_000_000):
            # XLV with +0.50% gap and 0.60x RVOL PASSES ETF tier
            assert pms._passes_premarket_filters("XLV", 0.50, 178.0, 50_000, 0.60) is True
            # NVDA with the exact same +0.50% gap is STILL rejected by 1.0% stock floor
            assert pms._passes_premarket_filters("NVDA", 0.50, 180.0, 50_000, 0.60) is False

    def test_per_sector_open_position_quota_enforced_in_pre_trade_check(self):
        with patch.object(config, "ENABLE_SECTOR_ROTATION_DAYTRADE", True), \
             patch.object(config, "MAX_POSITIONS_PER_SECTOR", 2), \
             patch("strategies.intraday_risk.get_today_closed_trades", return_value=[]), \
             patch("strategies.intraday_risk.check_soxx_tech_long_gate", return_value=(True, "ok")):
            # Holding 2 Healthcare (XLV, UNH) blocks a 3rd Healthcare (LLY)
            blocked = ir.pre_trade_check(
                equity=100000.0, current_pnl=0.0, trades_today=0, open_positions=2,
                day_trades_last_5_days=0, risk_dollars=10.0, symbol="LLY",
                open_symbols=["XLV", "UNH"], check_flatten=False,
            )
            assert "Sector position quota reached for HEALTHCARE (2/2)" in blocked

            # Different sector (JPM Financials or CEG Power) is allowed!
            ok_jpm = ir.pre_trade_check(
                equity=100000.0, current_pnl=0.0, trades_today=0, open_positions=2,
                day_trades_last_5_days=0, risk_dollars=10.0, symbol="JPM",
                open_symbols=["XLV", "UNH"], check_flatten=False,
            )
            assert ok_jpm == ""

    def test_orchestrator_order_manager_and_main_wiring_present(self):
        orch = (REPO_ROOT / "strategies" / "orchestrator.py").read_text(encoding="utf-8")
        om = (REPO_ROOT / "strategies" / "order_manager.py").read_text(encoding="utf-8")
        main_src = (REPO_ROOT / "main.py").read_text(encoding="utf-8")
        assert "is_rotation_exempt_signal" in orch
        assert "SECTOR_ROTATION_RISK_OFF_SIZE_MULT" in orch
        assert "is_rotation_exempt_signal" in om
        assert "get_effective_daytrade_watchlist" in main_src
        config.log_strategy_feature_flags()
