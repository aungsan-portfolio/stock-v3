"""Regression tests for RF validation horizon purging in ai_engine.py."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import ai_engine
import config


class _SpyEstimator:
    """Minimal classifier spy that records row indices passed to fit()."""

    def __init__(self, real_clf, recorded_fits: list[np.ndarray]) -> None:
        self._real = real_clf
        self._recorded = recorded_fits

    def fit(self, X, y):
        # Test harnesses place original row index in column 0.
        self._recorded.append(np.asarray(X[:, 0], dtype=int).copy())
        self._real.fit(X, y)
        return self

    def __getattr__(self, name: str):
        return getattr(self._real, name)


class TestRFValidationPurge(unittest.TestCase):
    def test_purge_train_indices_drops_horizon_overlap(self):
        tr_idx = np.arange(100)
        purged = ai_engine._purge_train_indices(tr_idx, test_start=100, horizon=5)
        self.assertEqual(int(purged.max()), 94)
        self.assertEqual(len(purged), 95)

        # Zero horizon preserves all indices strictly before test_start
        purged_zero = ai_engine._purge_train_indices(tr_idx, test_start=100, horizon=0)
        self.assertEqual(int(purged_zero.max()), 99)
        self.assertEqual(len(purged_zero), 100)

        # When horizon covers the entire training prefix, result is empty
        empty = ai_engine._purge_train_indices(np.arange(5), test_start=5, horizon=5)
        self.assertEqual(len(empty), 0)

    def test_select_train_indices_purges_before_subsampling(self):
        # Stride 5 on 0..99 would normally keep 95, whose t+5 == 100 overlaps test_start=100.
        selected = ai_engine._select_train_indices(np.arange(100), test_start=100, horizon=5)
        self.assertTrue(np.all(selected + 5 < 100))
        self.assertEqual(int(selected.max()), 90)

        empty = ai_engine._select_train_indices(np.arange(5), test_start=5, horizon=5)
        self.assertEqual(len(empty), 0)

    def test_cv_pooled_auc_purges_every_fold(self):
        n, horizon, n_splits = 240, 5, 5
        rng = np.random.RandomState(42)
        X = rng.normal(size=(n, 4))
        X[:, 0] = np.arange(n, dtype=float)  # encode exact row index in col 0
        y = (np.arange(n) % 2).astype(int)

        recorded_fits: list[np.ndarray] = []
        orig_build_rf = ai_engine.build_rf

        def spy_build_rf(*args, **kwargs):
            return _SpyEstimator(orig_build_rf(*args, **kwargs), recorded_fits)

        cfg = config.Settings()
        cfg.ML_N_ESTIMATORS = 10
        cfg.ML_MAX_DEPTH = 3

        with mock.patch.object(ai_engine, "build_rf", side_effect=spy_build_rf):
            auc = ai_engine.cv_pooled_auc(X, y, horizon=horizon, n_splits=n_splits, cfg=cfg)

        self.assertIsNotNone(auc)
        expected_splits = list(TimeSeriesSplit(n_splits=n_splits).split(X))
        self.assertEqual(len(recorded_fits), len(expected_splits))

        for fold_idx, ((_, te_idx), fitted_rows) in enumerate(zip(expected_splits, recorded_fits)):
            te_start = int(te_idx[0])
            self.assertGreater(len(fitted_rows), 0)
            self.assertLess(
                int(fitted_rows.max()),
                te_start - horizon,
                f"Fold {fold_idx} leaked row >= te_start - horizon ({te_start - horizon})",
            )

    def test_cv_pooled_auc_explicit_zero_horizon_and_short_series(self):
        rng = np.random.RandomState(7)
        X = rng.normal(size=(60, 3))
        X[:, 0] = np.arange(60, dtype=float)
        y = (np.arange(60) % 2).astype(int)

        recorded_fits: list[np.ndarray] = []
        orig_build_rf = ai_engine.build_rf

        def spy_build_rf(*args, **kwargs):
            return _SpyEstimator(orig_build_rf(*args, **kwargs), recorded_fits)

        cfg = config.Settings()
        cfg.ML_HORIZON = 5
        cfg.ML_N_ESTIMATORS = 10

        with mock.patch.object(ai_engine, "build_rf", side_effect=spy_build_rf):
            # Explicit horizon=0 must not fall back to cfg.ML_HORIZON
            ai_engine.cv_pooled_auc(X, y, horizon=0, n_splits=5, cfg=cfg)

        expected_splits = list(TimeSeriesSplit(n_splits=5).split(X))
        for (_, te_idx), fitted_rows in zip(expected_splits, recorded_fits):
            self.assertEqual(int(fitted_rows.max()), int(te_idx[0]) - 1)

        # When horizon purges all training rows in every fold, return None cleanly.
        self.assertIsNone(ai_engine.cv_pooled_auc(X[:20], y[:20], horizon=25, n_splits=5, cfg=cfg))

    def test_stock_rf_engine_train_purges_cv_and_holdout_without_touching_final_fit(self):
        n = 200
        horizon = 5
        n_splits = 5
        ratio = 0.15
        cut = int(n * (1.0 - ratio))  # 170

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            cfg = config.Settings()
            cfg.MODELS_DIR = tmpdir
            cfg.ML_MODELS_FILE = tmpdir / "rf_models.joblib"
            cfg.MODEL_METRICS_FILE = tmpdir / "model_metrics.json"
            cfg.ML_HORIZON = horizon
            cfg.MODEL_HOLDOUT_RATIO = ratio
            cfg.ML_N_ESTIMATORS = 10
            cfg.ML_MAX_DEPTH = 3

            engine = ai_engine.StockRFEngine(settings=cfg)
            feat_cols = engine.feature_cols

            rng = np.random.RandomState(123)
            feat_data = rng.normal(size=(n, len(feat_cols)))
            feat_data[:, 0] = np.arange(n, dtype=float)
            idx = pd.date_range("2025-01-01", periods=n, freq="B")
            feat_df = pd.DataFrame(feat_data, index=idx, columns=feat_cols)
            labels = pd.Series((np.arange(n) % 2).astype(float), index=idx)

            recorded_fits: list[np.ndarray] = []
            orig_build_rf = ai_engine.build_rf

            def spy_build_rf(*args, **kwargs):
                return _SpyEstimator(orig_build_rf(*args, **kwargs), recorded_fits)

            with (
                mock.patch.object(ai_engine, "fetch_ohlcv", return_value=pd.DataFrame(index=idx)),
                mock.patch.object(ai_engine, "build_features", return_value=feat_df),
                mock.patch.object(ai_engine, "make_labels", return_value=labels),
                mock.patch.object(ai_engine, "build_rf", side_effect=spy_build_rf),
                mock.patch.object(ai_engine.model_metrics, "save_rf_metrics"),
            ):
                results = engine.train(symbols=["SYNTH"], verbose=False)

            self.assertIn("SYNTH", results)
            # 5 CV fits + 1 holdout fit + 1 final fit = 7 total fits
            self.assertEqual(len(recorded_fits), 7)

            expected_splits = list(TimeSeriesSplit(n_splits=n_splits).split(feat_data))
            for fold_idx, (_, te_idx) in enumerate(expected_splits):
                te_start = int(te_idx[0])
                self.assertLess(
                    int(recorded_fits[fold_idx].max()),
                    te_start - horizon,
                    f"StockRFEngine CV fold {fold_idx} leaked row >= {te_start - horizon}",
                )

            holdout_fit_rows = recorded_fits[5]
            self.assertLess(int(holdout_fit_rows.max()), cut - horizon)
            self.assertEqual(results["SYNTH"]["n_holdout"], n - cut)

            final_fit_rows = recorded_fits[6]
            self.assertEqual(len(final_fit_rows), len(ai_engine._subsample_train_indices(n, horizon)))
            self.assertGreaterEqual(int(final_fit_rows.max()), cut)


if __name__ == "__main__":
    unittest.main()
