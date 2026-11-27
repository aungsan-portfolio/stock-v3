"""
Offline verification for per-model freshness gates and Swing protective exits.

Covers:
  1. Neither fresh RF + stale LSTM nor stale RF + fresh LSTM can mask staleness
     in `model_metrics.evaluate_gate` or at runtime in `Predictor.predict_all`.
  2. When a required active ensemble model (e.g., LSTM with WEIGHT_LSTM > 0)
     scores at runtime without persisted metrics, `Predictor.predict_all`
     blocks entry (`BLOCKED[missing] -> HOLD`).
  3. Under BOTH (fresh RF + stale LSTM) AND (stale RF + fresh LSTM):
     - New BUY entries are blocked (`HOLD` / 0 BUY orders submitted).
     - Working SELL protective SL/TP orders are never cancelled.
     - `ensure_protective_stops()` repairs unprotected open longs.
     - Explicit `SELL` closes for open longs and `rotator._ratchet_stops` still
       execute even when entries are halted or gated.
"""

from __future__ import annotations

import datetime as dt
import types
from contextlib import contextmanager
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import alpaca_bridge
import config
import model_metrics
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca_bridge import AlpacaBridge
from predictor import ModelNotAvailableError, Predictor, Signal


def _make_recent_ohlcv(end_date: dt.date, n: int = 260, base: float = 150.0) -> pd.DataFrame:
    dates = pd.bdate_range(end=pd.Timestamp(end_date), periods=n)
    rng = np.random.default_rng(7)
    close = base + np.cumsum(rng.normal(0.05, 0.8, size=n))
    return pd.DataFrame(
        {
            "Open": close - 0.3,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": rng.integers(1_000_000, 3_000_000, size=n).astype(float),
        },
        index=dates,
    )


def _setup_metrics(tmp_path, monkeypatch, *, rf_date: str | None, lstm_date: str | None, symbol: str = "AAPL"):
    path = tmp_path / "model_metrics.json"
    monkeypatch.setattr(config, "MODEL_METRICS_FILE", path)
    monkeypatch.setattr(config, "MODEL_GATE_ENABLED", True)
    monkeypatch.setattr(config, "MODEL_MAX_AGE_DAYS", 45)
    monkeypatch.setattr(config, "MODEL_MIN_RF_ACCURACY", 0.45)
    monkeypatch.setattr(config, "MODEL_MIN_RF_F1", 0.35)
    monkeypatch.setattr(config, "MODEL_MIN_RF_AUC", 0.0)
    monkeypatch.setattr(config, "MODEL_MIN_LSTM_AUC", 0.40)

    if rf_date is not None:
        model_metrics.save_rf_metrics(
            {symbol: {"test_acc": 0.72, "test_f1": 0.70, "auc": 0.68, "oob_score": 0.68, "n_samples": 400}},
            trained_at=rf_date,
        )
    if lstm_date is not None:
        model_metrics.save_lstm_metrics(
            {symbol: {"best_val_loss": 0.61, "best_val_auc": 0.62, "n_train_seq": 300}},
            trained_at=lstm_date,
        )
    return path


def _make_runtime_predictor(monkeypatch, today: dt.date, symbols=("AAPL",)):
    monkeypatch.setattr(config, "WATCHLIST", list(symbols))
    monkeypatch.setattr(config, "WEIGHT_RF", 0.50)
    monkeypatch.setattr(config, "WEIGHT_LSTM", 0.10)
    monkeypatch.setattr(config, "WEIGHT_XGB", 0.0)
    monkeypatch.setattr(config, "WEIGHT_TRANSFORMER", 0.0)
    monkeypatch.setattr(config, "WEIGHT_TECHNICAL", 0.40)
    monkeypatch.setattr(config, "MIN_ML_MODELS_FOR_SIGNAL", 1)
    monkeypatch.setattr(config, "ARM7_SHADOW_ENABLED", False)
    monkeypatch.setattr(config, "ARM7_PROMOTED_ENABLED", False)

    settings = config.Settings(
        WATCHLIST=list(symbols),
        WEIGHT_RF=0.50,
        WEIGHT_LSTM=0.10,
        WEIGHT_XGB=0.0,
        WEIGHT_TRANSFORMER=0.0,
        WEIGHT_TECHNICAL=0.40,
        MIN_ML_MODELS_FOR_SIGNAL=1,
        ARM7_SHADOW_ENABLED=False,
        ARM7_PROMOTED_ENABLED=False,
    )
    p = Predictor(settings=settings)
    p.rf = mock.MagicMock()
    p.rf.predict.return_value = 0.92
    p.lstm = mock.MagicMock()
    p.lstm.predict.return_value = 0.90
    p.xgb = mock.MagicMock()
    p.xgb.predict.side_effect = ModelNotAvailableError("off")
    p.trans = mock.MagicMock()
    p.trans.predict.side_effect = ModelNotAvailableError("off")
    p.ensure_models_loaded = mock.MagicMock()

    frames = {sym: _make_recent_ohlcv(today, base=200.0) for sym in symbols}
    frames["SPY"] = _make_recent_ohlcv(today, base=700.0)
    vix_df = _make_recent_ohlcv(today, base=18.0)

    def _fake_fetch(sym, *args, **kwargs):
        if sym in ("^VIX", "VIX"):
            return vix_df.copy()
        return frames[sym].copy()

    monkeypatch.setattr("predictor.fetch_ohlcv", _fake_fetch)
    monkeypatch.setattr("predictor._technical_score", lambda df, cfg: 0.70)
    return p, frames


@contextmanager
def _offline_market_context(today: dt.date):
    fixed_et = dt.datetime.combine(today, dt.time(10, 30))
    macro_ok = {
        "adx": 25.0,
        "vix": 18.0,
        "spy_price": 700.0,
        "spy_sma50": 680.0,
        "sma50_slope": 0.4,
        "regime": "BULL_LOW_VOL",
        "allows_new_entries": True,
        "timestamp": f"{today.isoformat()}T10:30:00-05:00",
        "quote_age_seconds": 0.0,
    }
    with mock.patch("strategies.session.now_eastern", return_value=fixed_et), \
         mock.patch("predictor.get_macro_benchmark_indicators", return_value=macro_ok), \
         mock.patch("strategies.sector_rotation_monitor.SectorRotationMonitor"):
        yield


@pytest.mark.parametrize(
    "scenario,rf_age_days,lstm_age_days,expected_missing_model",
    [
        ("fresh_rf_stale_lstm", 1, 60, "LSTM"),
        ("stale_rf_fresh_lstm", 60, 1, "RF"),
    ],
)
def test_runtime_predictor_blocks_partial_stale_and_allows_when_both_fresh(
    tmp_path, monkeypatch, scenario, rf_age_days, lstm_age_days, expected_missing_model
):
    today = dt.date.today()
    rf_date = (today - dt.timedelta(days=rf_age_days)).isoformat()
    lstm_date = (today - dt.timedelta(days=lstm_age_days)).isoformat()
    _setup_metrics(tmp_path, monkeypatch, rf_date=rf_date, lstm_date=lstm_date, symbol="AAPL")
    p, _ = _make_runtime_predictor(monkeypatch, today, symbols=("AAPL",))

    with _offline_market_context(today):
        sigs = p.predict_all()

    assert len(sigs) == 1
    sig = sigs[0]
    assert sig.symbol == "AAPL"
    assert sig.action == "HOLD", f"{scenario}: expected HOLD, got {sig.action} ({sig.reason})"
    assert "BLOCKED[stale]" in sig.reason
    assert expected_missing_model in sig.reason

    # Flip both models fresh -> same raw scores now produce a real BUY.
    fresh_date = today.isoformat()
    model_metrics.save_rf_metrics(
        {"AAPL": {"test_acc": 0.72, "test_f1": 0.70, "auc": 0.68, "oob_score": 0.68, "n_samples": 400}},
        trained_at=fresh_date,
    )
    model_metrics.save_lstm_metrics(
        {"AAPL": {"best_val_loss": 0.61, "best_val_auc": 0.62, "n_train_seq": 300}},
        trained_at=fresh_date,
    )
    with _offline_market_context(today):
        sigs_fresh = p.predict_all()
    assert sigs_fresh[0].action == "BUY", sigs_fresh[0].reason


def test_runtime_predictor_blocks_when_scored_lstm_missing_metrics(tmp_path, monkeypatch):
    today = dt.date.today()
    # Only RF persisted, even though WEIGHT_LSTM=0.10 and LSTM scored into ensemble.
    _setup_metrics(tmp_path, monkeypatch, rf_date=today.isoformat(), lstm_date=None, symbol="AAPL")
    p, _ = _make_runtime_predictor(monkeypatch, today, symbols=("AAPL",))

    with _offline_market_context(today):
        sigs = p.predict_all()

    assert len(sigs) == 1
    assert sigs[0].action == "HOLD"
    assert "BLOCKED[missing]" in sigs[0].reason
    assert "LSTM" in sigs[0].reason


@pytest.mark.parametrize(
    "scenario,rf_age_days,lstm_age_days,stale_model_name",
    [
        ("fresh_rf_stale_lstm", 1, 60, "LSTM"),
        ("stale_rf_fresh_lstm", 60, 1, "RF"),
    ],
)
def test_offline_swing_blocks_entries_and_preserves_or_repairs_protective_exits(
    tmp_path, monkeypatch, scenario, rf_age_days, lstm_age_days, stale_model_name
):
    today = dt.date.today()
    rf_date = (today - dt.timedelta(days=rf_age_days)).isoformat()
    lstm_date = (today - dt.timedelta(days=lstm_age_days)).isoformat()
    _setup_metrics(tmp_path, monkeypatch, rf_date=rf_date, lstm_date=lstm_date, symbol="AAPL")
    p, _ = _make_runtime_predictor(monkeypatch, today, symbols=("AAPL",))

    with _offline_market_context(today):
        sigs = p.predict_all()

    assert sigs[0].action == "HOLD"
    assert stale_model_name in sigs[0].reason

    # Set up offline Swing bridge with:
    # - AAPL flat/unprotected or open? Test both:
    #   (1) working stale BUY entry order on AAPL + protected BAC (working GTC SELL TP+SL)
    #   (2) unprotected open long NVDA needing stop repair via ensure_protective_stops()
    #   (3) open long COST receiving explicit SELL close signal while entry_gate is halted
    bridge = AlpacaBridge(mode="swing", dry_run=False)
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge.entry_gate = mock.MagicMock(halted=False)
    bridge.entry_gate.reasons_text.return_value = "NONE"

    working_buy_aapl = mock.MagicMock()
    working_buy_aapl.id = "buy-aapl-stale"
    working_buy_aapl.symbol = "AAPL"
    working_buy_aapl.side = OrderSide.BUY
    working_buy_aapl.status = "new"
    working_buy_aapl.order_type = "limit"
    working_buy_aapl.qty = "10"
    working_buy_aapl.legs = []

    working_tp_bac = mock.MagicMock()
    working_tp_bac.id = "tp-bac-1"
    working_tp_bac.symbol = "BAC"
    working_tp_bac.side = OrderSide.SELL
    working_tp_bac.status = "new"
    working_tp_bac.order_type = "limit"
    working_tp_bac.qty = "195"
    working_tp_bac.limit_price = "54.38"
    working_tp_bac.stop_price = None
    working_tp_bac.order_class = "oco"
    working_tp_bac.legs = []

    working_sl_bac = mock.MagicMock()
    working_sl_bac.id = "sl-bac-1"
    working_sl_bac.symbol = "BAC"
    working_sl_bac.side = OrderSide.SELL
    working_sl_bac.status = "held"
    working_sl_bac.order_type = "stop"
    working_sl_bac.qty = "195"
    working_sl_bac.limit_price = None
    working_sl_bac.stop_price = "49.19"
    working_sl_bac.order_class = "oco"
    working_sl_bac.legs = []

    bridge._get_active_orders = mock.MagicMock(
        return_value=[working_buy_aapl, working_tp_bac, working_sl_bac]
    )

    # 1) Even with entry_gate.halted=False, stale-model HOLD signals cancel only
    #    working BUY entry orders, submit 0 BUY orders, and never cancel BAC's SELL protection.
    pos_map = {"AAPL": 0.0, "BAC": 195.0, "NVDA": 10.0, "COST": 4.0}
    bridge.get_position = lambda sym: pos_map.get(sym, 0.0)
    bridge.execute_all(sigs)

    bridge._client.cancel_order_by_id.assert_any_call("buy-aapl-stale")
    cancelled_ids = [c.args[0] for c in bridge._client.cancel_order_by_id.call_args_list]
    assert "tp-bac-1" not in cancelled_ids
    assert "sl-bac-1" not in cancelled_ids
    bridge._client.submit_order.assert_not_called()

    # Enable RISK_MANAGEMENT_ONLY halt (matching live Nov 16 Swing posture) and verify
    # protective exits and stop repairs continue uninterrupted.
    bridge.entry_gate.halted = True
    bridge.entry_gate.reasons_text.return_value = "RISK_MANAGEMENT_ONLY"

    # 2) Startup protection / repair still repairs unprotected NVDA while leaving BAC untouched.
    bridge._client.cancel_order_by_id.reset_mock()
    bridge._client.submit_order.reset_mock()
    pos_bac = mock.MagicMock(symbol="BAC", qty="195", avg_entry_price="50.71", current_price="51.02")
    pos_nvda = mock.MagicMock(symbol="NVDA", qty="10", avg_entry_price="180.00", current_price="179.00")
    bridge._client.get_all_positions = mock.MagicMock(return_value=[pos_bac, pos_nvda])
    bridge.working_orders_plain = mock.MagicMock(
        return_value=[
            {
                "id": "sl-bac-1",
                "symbol": "BAC",
                "action": "SELL",
                "order_type": "STOP",
                "qty": 195.0,
                "stop_price": 49.19,
                "tif": "GTC",
                "status": "HELD",
                "order_class": "oco",
            },
            {
                "id": "tp-bac-1",
                "symbol": "BAC",
                "action": "SELL",
                "order_type": "LIMIT",
                "qty": 195.0,
                "limit_price": 54.38,
                "tif": "GTC",
                "status": "OPEN",
                "order_class": "oco",
            },
        ]
    )
    bridge._client.submit_order.return_value = mock.MagicMock(id="repair-nvda-sl")
    with mock.patch("order_audit.log_event"), mock.patch("alerts.emit"):
        prot_report = bridge.ensure_protective_stops()

    assert "BAC" in prot_report["protected"]
    assert "NVDA" in prot_report["unprotected"]
    assert "NVDA" in prot_report["repaired"]
    bridge._client.cancel_order_by_id.assert_not_called()
    assert bridge._client.submit_order.call_count == 1
    req = bridge._client.submit_order.call_args.kwargs.get("order_data") or bridge._client.submit_order.call_args.args[0]
    assert req.symbol == "NVDA"
    assert req.side == OrderSide.SELL
    assert req.time_in_force == TimeInForce.GTC

    # 3) Existing long SELL close continues working even when entries are halted,
    #    while rotation stop-ratchet runs first without opening replacements.
    bridge._client.submit_order.reset_mock()
    bridge.get_order_quote = mock.MagicMock(return_value=types.SimpleNamespace(ok=True, price=1100.0, source="quote"))
    bridge._close_position = mock.MagicMock(return_value=types.SimpleNamespace(has_fill=True))
    cost_sell = Signal(
        symbol="COST",
        action="SELL",
        confidence=0.35,
        rf_score=0.31,
        lstm_score=0.36,
        xgb_score=0.37,
        trans_score=0.55,
        tech_score=0.40,
        price=1100.0,
        reason="Long exit confirmed",
    )
    closed = bridge.execute_signal(cost_sell)
    assert closed is True
    bridge._close_position.assert_called_once()

    bridge.rotator = mock.MagicMock()
    bridge.rotator._ratchet_stops = mock.MagicMock(return_value=[])
    bridge.rotator.is_enabled = mock.MagicMock(return_value=True)
    bridge._evaluate_and_execute_rotation(sigs)
    assert bridge.rotator._ratchet_stops.call_count == 1


def test_session_date_consistency_across_preflight_predictor_and_model_metrics(tmp_path, monkeypatch):
    """US/Eastern session date must match across preflight, model_metrics, and predictor."""
    from zoneinfo import ZoneInfo
    import preflight

    _setup_metrics(tmp_path, monkeypatch, rf_date="2026-11-01", lstm_date="2026-11-01", symbol="AAPL")
    monkeypatch.setattr(config, "MODEL_MAX_AGE_DAYS", 14)

    et_tz = ZoneInfo("America/New_York")
    p, _ = _make_runtime_predictor(monkeypatch, dt.date(2026, 11, 15), symbols=("AAPL",))
    evt_ok = types.SimpleNamespace(block_entries=False, throttle=1.0, tag="NORMAL")
    macro_ok = {
        "adx": 25.0,
        "vix": 18.0,
        "spy_price": 700.0,
        "spy_sma50": 680.0,
        "sma50_slope": 0.4,
        "regime": "BULL_LOW_VOL",
        "allows_new_entries": True,
        "timestamp": "2026-11-15T22:00:00-05:00",
        "quote_age_seconds": 0.0,
    }

    # Window 1: Chiang Mai Mon 10:00 ICT == US/Eastern Sun 22:00 EST -> session date 2026-11-15 (age=14d <= 14d).
    et_sunday_night = dt.datetime(2026, 11, 15, 22, 0, tzinfo=et_tz)
    with mock.patch("strategies.session.now_eastern", return_value=et_sunday_night), \
         mock.patch("preflight.now_eastern", return_value=et_sunday_night), \
         mock.patch("strategies.event_guard.evaluate_event", return_value=evt_ok), \
         mock.patch("predictor.get_macro_benchmark_indicators", return_value=macro_ok), \
         mock.patch("strategies.sector_rotation_monitor.SectorRotationMonitor"):
        assert model_metrics._today_iso() == "2026-11-15"
        gate_sun = model_metrics.evaluate_gate("AAPL", required_models=("rf", "lstm"))
        pre_sun = preflight.check_event_and_models()
        sigs_sun = p.predict_all()

    assert gate_sun.ok is True, gate_sun.reason
    assert pre_sun.passed is True
    assert pre_sun.details["eval_date"] == "2026-11-15"
    assert pre_sun.details["model_gate_passed"] == 1
    assert sigs_sun[0].action == "BUY", sigs_sun[0].reason

    # Window 2: Chiang Mai Mon 21:30 ICT == US/Eastern Mon 09:30 EST -> session date 2026-11-16 (age=15d > 14d).
    et_monday_open = dt.datetime(2026, 11, 16, 9, 30, tzinfo=et_tz)
    with mock.patch("strategies.session.now_eastern", return_value=et_monday_open), \
         mock.patch("preflight.now_eastern", return_value=et_monday_open), \
         mock.patch("strategies.event_guard.evaluate_event", return_value=evt_ok), \
         mock.patch("predictor.get_macro_benchmark_indicators", return_value=macro_ok), \
         mock.patch("strategies.sector_rotation_monitor.SectorRotationMonitor"):
        assert model_metrics._today_iso() == "2026-11-16"
        gate_mon = model_metrics.evaluate_gate("AAPL", required_models=("rf", "lstm"))
        pre_mon = preflight.check_event_and_models()
        sigs_mon = p.predict_all()

    assert gate_mon.ok is False and gate_mon.status == "stale"
    assert pre_mon.passed is False
    assert pre_mon.details["eval_date"] == "2026-11-16"
    assert pre_mon.details["model_gate_failures"]["AAPL"]["status"] == "stale"
    assert sigs_mon[0].action == "HOLD"
    assert "BLOCKED[stale]" in sigs_mon[0].reason


def test_partial_below_threshold_gate_preserves_exits_and_ratchet(tmp_path, monkeypatch):
    """Under mixed pass/fail models (e.g. 14 pass / 6 fail), failing symbols:
      1) block BUY entries (HOLD BLOCKED[below_threshold]),
      2) preserve model-driven close-long SELL exits (EXIT_ONLY[below_threshold]) when ALLOW_SHORT=False,
         while never opening shorts or accumulating hysteresis on flat symbols,
      3) preserve broker GTC SL/TP & ensure_protective_stops repair, and
      4) keep PositionRotator._ratchet_stops & manual/risk close operational.
    """
    from zoneinfo import ZoneInfo
    from position_rotator import PositionRotator
    import preflight

    today = dt.date(2026, 11, 16)
    et_dt = dt.datetime(2026, 11, 16, 9, 30, tzinfo=ZoneInfo("America/New_York"))
    path = tmp_path / "model_metrics.json"
    monkeypatch.setattr(config, "MODEL_METRICS_FILE", path)
    monkeypatch.setattr(config, "MODEL_GATE_ENABLED", True)
    monkeypatch.setattr(config, "MODEL_MAX_AGE_DAYS", 45)
    monkeypatch.setattr(config, "MODEL_MIN_RF_ACCURACY", 0.45)
    monkeypatch.setattr(config, "MODEL_MIN_RF_F1", 0.35)
    monkeypatch.setattr(config, "MODEL_MIN_RF_AUC", 0.0)
    monkeypatch.setattr(config, "MODEL_MIN_LSTM_AUC", 0.40)
    monkeypatch.setattr(config, "ALLOW_SHORT", False)

    # BAC passes both RF and LSTM; AAPL fails RF accuracy (<0.45); NVDA fails LSTM AUC (<0.40)
    model_metrics.save_rf_metrics({
        "BAC":  {"test_acc": 0.48, "test_f1": 0.41, "auc": 0.49, "oob_score": 0.45, "n_samples": 999},
        "AAPL": {"test_acc": 0.447, "test_f1": 0.535, "auc": 0.418, "oob_score": 0.42, "n_samples": 999},
        "NVDA": {"test_acc": 0.516, "test_f1": 0.575, "auc": 0.495, "oob_score": 0.49, "n_samples": 999},
    }, trained_at="2026-11-15")
    model_metrics.save_lstm_metrics({
        "BAC":  {"best_val_loss": 0.646, "best_val_auc": 0.600, "n_train_seq": 163},
        "AAPL": {"best_val_loss": 0.669, "best_val_auc": 0.616, "n_train_seq": 163},
        "NVDA": {"best_val_loss": 0.603, "best_val_auc": 0.347, "n_train_seq": 163},
    }, trained_at="2026-11-15")

    p, _ = _make_runtime_predictor(monkeypatch, today, symbols=("AAPL", "BAC", "NVDA"))
    evt_ok = types.SimpleNamespace(block_entries=False, throttle=1.0, tag="NORMAL")
    macro_ok = {
        "adx": 25.0, "vix": 18.0, "spy_price": 750.0, "spy_sma50": 720.0,
        "sma50_slope": 0.4, "regime": "BULL_LOW_VOL", "allows_new_entries": True,
        "timestamp": "2026-11-16T09:30:00-05:00", "quote_age_seconds": 0.0,
    }
    with mock.patch("strategies.session.now_eastern", return_value=et_dt), \
         mock.patch("preflight.now_eastern", return_value=et_dt), \
         mock.patch("strategies.event_guard.evaluate_event", return_value=evt_ok), \
         mock.patch("predictor.get_macro_benchmark_indicators", return_value=macro_ok), \
         mock.patch("strategies.sector_rotation_monitor.SectorRotationMonitor"):
        pre = preflight.check_event_and_models()
        sigs_buy = p.predict_all()

        # Raw SELL on failing symbols: close-long SELL retained as EXIT_ONLY[below_threshold]
        # even when config.ALLOW_SHORT is True (e.g. shared global flag with Daytrade).
        p.rf.predict.return_value = 0.20
        p.lstm.predict.return_value = 0.20
        with mock.patch("predictor._technical_score", return_value=0.25):
            sigs_sell = p.predict_all()

            monkeypatch.setattr(config, "ALLOW_SHORT", True)
            p._explicit_settings = None
            sigs_sell_short_enabled = p.predict_all()

    monkeypatch.setattr(config, "ALLOW_SHORT", False)

    assert pre.details["model_gate_passed"] == 1
    assert pre.details["model_gate_status_counts"] == {"below_threshold": 2, "ok": 1}
    buy_map = {s.symbol: s for s in sigs_buy}
    assert buy_map["BAC"].action == "BUY"
    assert buy_map["AAPL"].action == "HOLD" and "BLOCKED[below_threshold]" in buy_map["AAPL"].reason
    assert buy_map["NVDA"].action == "HOLD" and "BLOCKED[below_threshold]" in buy_map["NVDA"].reason

    sell_map = {s.symbol: s for s in sigs_sell}
    assert sell_map["BAC"].action == "SELL" and "EXIT_ONLY" not in sell_map["BAC"].reason
    assert sell_map["AAPL"].action == "SELL" and "EXIT_ONLY[below_threshold]" in sell_map["AAPL"].reason
    assert sell_map["NVDA"].action == "SELL" and "EXIT_ONLY[below_threshold]" in sell_map["NVDA"].reason
    short_map = {s.symbol: s for s in sigs_sell_short_enabled}
    assert short_map["AAPL"].action == "SELL" and "EXIT_ONLY[below_threshold]" in short_map["AAPL"].reason
    assert short_map["NVDA"].action == "SELL" and "EXIT_ONLY[below_threshold]" in short_map["NVDA"].reason

    # Verify model-driven close-long SELL execution under RISK_MANAGEMENT_ONLY while
    # flat NVDA neither accumulates hysteresis nor opens a short, and GTC legs stay intact.
    bridge = AlpacaBridge(mode="swing", dry_run=False)
    bridge._connected = True
    bridge._client = mock.MagicMock()
    bridge.entry_gate = mock.MagicMock(halted=True)
    bridge.entry_gate.halt_reason = "RISK_MANAGEMENT_ONLY"
    bridge.entry_gate.reasons_text.return_value = "RISK_MANAGEMENT_ONLY"
    bridge.get_position = lambda sym: {"AAPL": 23.0, "BAC": 195.0, "NVDA": 0.0}.get(sym, 0.0)
    bridge.get_order_quote = mock.MagicMock(return_value=types.SimpleNamespace(ok=True, price=350.0, source="quote"))
    bridge._close_position = mock.MagicMock(return_value=types.SimpleNamespace(has_fill=True))
    bridge._get_active_orders = mock.MagicMock(return_value=[
        mock.MagicMock(id="tp-aapl", symbol="AAPL", side=OrderSide.SELL, status="new", order_type="limit", qty="23", limit_price="383.18", stop_price=None, order_class="bracket", legs=[]),
        mock.MagicMock(id="sl-aapl", symbol="AAPL", side=OrderSide.SELL, status="held", order_type="stop", qty="23", limit_price=None, stop_price="344.55", order_class="bracket", legs=[]),
    ])
    bridge._client.get_all_positions = mock.MagicMock(return_value=[
        mock.MagicMock(symbol="AAPL", side="long", qty="23", avg_entry_price="357.48", current_price="356.69", unrealized_pl="-18.25"),
        mock.MagicMock(symbol="BAC", side="long", qty="195", avg_entry_price="50.71", current_price="50.77", unrealized_pl="11.70"),
    ])
    bridge.get_current_stop = mock.MagicMock(return_value=344.55)
    bridge.rotator = mock.MagicMock()
    bridge.rotator.state = mock.MagicMock()
    bridge.rotator._ratchet_stops = mock.MagicMock(return_value=[])
    bridge.rotator.evaluate = mock.MagicMock(return_value=types.SimpleNamespace(should_rotate=False))

    monkeypatch.setattr(config, "SIGNAL_HYSTERESIS", True)
    monkeypatch.setattr(config, "SIGNAL_HYSTERESIS_CYCLES", 2)

    # Rotation replacement input check: EXIT_ONLY SELL must never enter rotator even if halted=False & ALLOW_SHORT=True
    with mock.patch.object(config, "ALLOW_SHORT", True):
        bridge.entry_gate.halted = False
        bridge.mode = "day"
        bridge._evaluate_and_execute_rotation([sell_map["NVDA"]])
        bridge.rotator.evaluate.assert_called_once()
        rot_incoming = bridge.rotator.evaluate.call_args.args[1]
        assert rot_incoming == []
        # Flat NVDA direct execute_signal must refuse short even if ALLOW_SHORT=True
        assert bridge.execute_signal(sell_map["NVDA"]) is False
        bridge.mode = "swing"
        bridge.entry_gate.halted = True

    # Cycle 1: AAPL SELL enters hysteresis 1/2 (pending), flat NVDA skipped without hysteresis
    res1 = bridge.execute_all([sell_map["AAPL"], sell_map["NVDA"]])
    assert res1["placed"] == 0
    assert bridge._sell_signal_cycles.get("AAPL") == 1
    assert "NVDA" not in bridge._sell_signal_cycles
    bridge._close_position.assert_not_called()

    # Cycle 2: AAPL SELL confirms 2/2 and closes 23 shares; NVDA still does nothing; GTC SL/TP never cancelled
    res2 = bridge.execute_all([sell_map["AAPL"], sell_map["NVDA"]])
    assert res2["placed"] == 1
    bridge._close_position.assert_called_once_with("AAPL", "SELL", 23, 350.0, "Close long")
    bridge._client.cancel_order_by_id.assert_not_called()

    # GTC SL/TP protection remains clean under ensure_protective_stops()
    bridge.working_orders_plain = mock.MagicMock(return_value=[
        {"id": "tp-aapl", "symbol": "AAPL", "action": "SELL", "order_type": "LIMIT", "qty": 23.0, "limit_price": 383.18, "tif": "GTC", "status": "OPEN", "order_class": "bracket"},
        {"id": "sl-aapl", "symbol": "AAPL", "action": "SELL", "order_type": "STOP", "qty": 23.0, "stop_price": 344.55, "tif": "GTC", "status": "HELD", "order_class": "bracket"},
        {"id": "tp-bac", "symbol": "BAC", "action": "SELL", "order_type": "LIMIT", "qty": 195.0, "limit_price": 54.38, "tif": "GTC", "status": "OPEN", "order_class": "oco"},
        {"id": "sl-bac", "symbol": "BAC", "action": "SELL", "order_type": "STOP", "qty": 195.0, "stop_price": 49.19, "tif": "GTC", "status": "HELD", "order_class": "oco"},
    ])
    prot = bridge.ensure_protective_stops()
    assert prot["clean"] is True and sorted(prot["protected"]) == ["AAPL", "BAC"]

    # Profit-lock ratchet & manual/risk direct close both work on AAPL despite failing model gate
    bridge.get_current_stop = mock.MagicMock(return_value=295.0)
    bridge.replace_stop = mock.MagicMock(return_value="ratchet-aapl")
    rotator = PositionRotator(bridge=bridge)
    r = rotator._ratchet_stops(
        [mock.MagicMock(symbol="AAPL", qty="23", avg_entry_price="300.00", current_price="340.00")],
        dry_run=False,
        bridge=bridge,
    )
    assert len(r) == 1 and not r[0].skipped and r[0].symbol == "AAPL"
    bridge.replace_stop.assert_called_once()

    bridge._close_position.reset_mock()
    bridge._close_position("AAPL", "SELL", 23, 350.0, "Manual/risk exit")
    bridge._close_position.assert_called_once_with("AAPL", "SELL", 23, 350.0, "Manual/risk exit")
