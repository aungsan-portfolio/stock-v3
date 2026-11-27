"""Regression tests verifying StockLSTMEngine purges ML_HORIZON rows before validation split."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import config
import lstm_engine


def _isolated_cfg(tmpdir: Path, horizon: int = 5, window: int = 10, test_ratio: float = 0.2):
    cfg = config.Settings()
    cfg.MODELS_DIR = tmpdir / "models"
    cfg.LSTM_CKPT_FILE = cfg.MODELS_DIR / "lstm_checkpoint.pt"
    cfg.METRICS_FILE = tmpdir / "model_metrics.json"
    cfg.ML_HORIZON = horizon
    cfg.LSTM_WINDOW = window
    cfg.ML_TEST_RATIO = test_ratio
    cfg.LSTM_EPOCHS = 1
    cfg.LSTM_BATCH = 8
    cfg.LSTM_HIDDEN = 8
    cfg.LSTM_LAYERS = 1
    cfg.LSTM_PATIENCE = 1
    cfg.LSTM_META_ENSEMBLE = False
    return cfg


class TestLSTMValidationPurge(unittest.TestCase):
    def test_purged_split_drops_horizon_overlap_and_isolates_scaler(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _isolated_cfg(Path(td), horizon=5, window=10, test_ratio=0.2)
            engine = lstm_engine.StockLSTMEngine(settings=cfg)

            n_rows, n_feat = 120, len(engine.feature_cols)
            split = int(n_rows * (1 - cfg.ML_TEST_RATIO))  # 96
            purge_gap = cfg.ML_HORIZON  # 5
            train_end = split - purge_gap  # 91

            rng = np.random.default_rng(42)
            X_clean = rng.normal(loc=0.0, scale=1.0, size=(n_rows, n_feat)).astype(np.float32)
            y_clean = np.asarray([(i % 2) for i in range(n_rows)], dtype=np.float32)

            X_tr_a, y_tr_a, X_val_a, y_val_a, mean_a, std_a = engine._split_and_scale(X_clean, y_clean)

            # Mutate features and labels inside the purge buffer [train_end:split] AND validation [split:]
            X_mut = X_clean.copy()
            y_mut = y_clean.copy()
            X_mut[train_end:] = 10000.0
            y_mut[train_end:] = 1.0 - y_mut[train_end:]

            X_tr_b, y_tr_b, X_val_b, y_val_b, mean_b, std_b = engine._split_and_scale(X_mut, y_mut)

            expected_tr_seqs = train_end - (cfg.LSTM_WINDOW - 1)  # 91 - 9 = 82
            expected_val_seqs = n_rows - split  # 24
            self.assertEqual(len(X_tr_a), expected_tr_seqs)
            self.assertEqual(len(X_val_a), expected_val_seqs)

            # Scaler mean/std and training sequences must be bit-for-bit identical despite future mutations
            np.testing.assert_allclose(mean_a, mean_b, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(std_a, std_b, rtol=0.0, atol=0.0)
            np.testing.assert_array_equal(X_tr_a, X_tr_b)
            np.testing.assert_array_equal(y_tr_a, y_tr_b)

            # Validation must still reflect the mutated region, confirming split point stayed at `split`
            self.assertTrue(np.max(np.abs(X_val_b)) > 100.0)
            self.assertFalse(np.array_equal(y_val_a, y_val_b))

    def test_zero_horizon_preserves_full_train_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _isolated_cfg(Path(td), horizon=0, window=10, test_ratio=0.2)
            engine = lstm_engine.StockLSTMEngine(settings=cfg)

            n_rows, n_feat = 100, len(engine.feature_cols)
            split = int(n_rows * (1 - cfg.ML_TEST_RATIO))  # 80
            rng = np.random.default_rng(7)
            X_raw = rng.normal(size=(n_rows, n_feat)).astype(np.float32)
            y_raw = np.asarray([i % 2 for i in range(n_rows)], dtype=np.float32)

            X_tr, y_tr, X_val, y_val, mean, std = engine._split_and_scale(X_raw, y_raw)
            self.assertEqual(len(X_tr), split - (cfg.LSTM_WINDOW - 1))
            self.assertEqual(len(X_val), n_rows - split)
            exp_mean = X_raw[:split].mean(axis=0)
            np.testing.assert_allclose(mean, exp_mean, rtol=1e-6, atol=1e-6)

    def test_raises_value_error_when_post_purge_train_too_small(self):
        with tempfile.TemporaryDirectory() as td:
            # min_train = window + 10 = 20. Set n_rows=28, test_ratio=0.2 -> split=22 (>=20 pre-purge),
            # but with ML_HORIZON=5 -> train_end=17 (<20 post-purge) must raise cleanly.
            cfg = _isolated_cfg(Path(td), horizon=5, window=10, test_ratio=0.2)
            engine = lstm_engine.StockLSTMEngine(settings=cfg)

            n_rows, n_feat = 28, len(engine.feature_cols)
            X_raw = np.ones((n_rows, n_feat), dtype=np.float32)
            y_raw = np.asarray([i % 2 for i in range(n_rows)], dtype=np.float32)

            with self.assertRaises(ValueError):
                engine._split_and_scale(X_raw, y_raw)

    @unittest.skipIf(lstm_engine.torch is None, "torch not installed")
    def test_train_applies_purge_on_both_subsampled_and_fallback_paths(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            cfg = _isolated_cfg(tmpdir, horizon=5, window=8, test_ratio=0.2)
            engine = lstm_engine.StockLSTMEngine(settings=cfg)

            n_rows = 110
            split = int(n_rows * (1 - cfg.ML_TEST_RATIO))  # 88
            train_end = split - cfg.ML_HORIZON  # 83
            max_unsubsampled_tr = train_end - (cfg.LSTM_WINDOW - 1)  # 76

            dates = pd.date_range("2025-01-01", periods=n_rows, freq="B")
            df = pd.DataFrame({"Close": np.linspace(100.0, 120.0, n_rows)}, index=dates)
            feat_data = np.ones((n_rows, len(engine.feature_cols)), dtype=np.float32)
            # Distinctive marker strictly in purge buffer [train_end:split] to ensure exclusion even in fallback
            feat_data[train_end:] = 5000.0
            feat = pd.DataFrame(feat_data, index=dates, columns=engine.feature_cols)

            # Construct labels so every ML_HORIZON-th sequence is 0 -> triggers single-class fallback!
            labels_arr = np.ones(n_rows, dtype=np.float32)
            labels_arr[:: cfg.ML_HORIZON] = 0.0
            # Wait: check _subsample indices modulo ML_HORIZON starting from window-1=7:
            # flip index 1 so fallback gets both classes while strided sample gets single class
            labels_arr[:] = 1.0
            for idx in range(n_rows):
                if (idx - (cfg.LSTM_WINDOW - 1)) % cfg.ML_HORIZON != 0:
                    labels_arr[idx] = 0.0
            labels = pd.Series(labels_arr, index=dates, dtype=float)

            captured = {}
            orig_train_one = engine._train_one

            def _spy_train_one(sym, X_tr, y_tr, X_val, y_val):
                captured["n_tr"] = len(X_tr)
                captured["n_val"] = len(X_val)
                captured["max_abs_tr"] = float(np.max(np.abs(X_tr)))
                return orig_train_one(sym, X_tr, y_tr, X_val, y_val)

            with mock.patch.object(lstm_engine, "fetch_ohlcv", return_value=df), \
                 mock.patch.object(lstm_engine, "build_features", return_value=feat), \
                 mock.patch.object(lstm_engine, "make_labels", return_value=labels), \
                 mock.patch.object(engine, "_train_one", side_effect=_spy_train_one), \
                 mock.patch.object(lstm_engine.model_metrics, "save_lstm_metrics") as mock_save:
                results = engine.train(["SYNTH"], verbose=False)

            self.assertIn("SYNTH", results)
            self.assertEqual(captured["n_tr"], max_unsubsampled_tr)
            self.assertEqual(captured["n_val"], n_rows - split)
            self.assertEqual(captured["max_abs_tr"], 0.0)  # all pre-purge rows equal 1.0 -> zero mean diff
            mock_save.assert_called_once()
            self.assertTrue(cfg.LSTM_CKPT_FILE.exists())


if __name__ == "__main__":
    unittest.main()
