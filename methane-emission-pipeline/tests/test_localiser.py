"""
tests/test_localiser.py
------------------------
Unit tests for feature extraction and the ML localiser pipeline.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.modelling.localiser import (
    extract_scene_features,
    generate_training_data,
    build_model,
    train_localiser,
    predict_source,
)


def make_dummy_scene(n_beams=72, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "azimuth_deg": np.linspace(0, 360, n_beams, endpoint=False),
        "elevation_deg": np.full(n_beams, 5.0),
        "range_m": np.full(n_beams, 200.0),
        "pic_ppm_m": np.abs(rng.normal(1.0, 2.0, n_beams)),
    })


class TestFeatureExtraction:

    def test_feature_shape(self):
        df = make_dummy_scene()
        features = extract_scene_features(df)
        assert features.ndim == 1
        assert len(features) > 0

    def test_feature_consistent_length(self):
        """Feature vector length must be the same for any scene size."""
        f1 = extract_scene_features(make_dummy_scene(36))
        f2 = extract_scene_features(make_dummy_scene(72))
        assert len(f1) == len(f2)

    def test_feature_no_nan(self):
        df = make_dummy_scene()
        features = extract_scene_features(df)
        assert not np.any(np.isnan(features)), "Feature vector contains NaN"

    def test_feature_no_inf(self):
        df = make_dummy_scene()
        features = extract_scene_features(df)
        assert not np.any(np.isinf(features)), "Feature vector contains Inf"

    def test_feature_all_zero_pic(self):
        """Should not crash on a zero-PIC scene (background only)."""
        df = make_dummy_scene()
        df["pic_ppm_m"] = 0.0
        features = extract_scene_features(df)
        assert len(features) > 0
        assert not np.any(np.isnan(features))

    def test_feature_deterministic(self):
        """Same input should always produce same feature vector."""
        df = make_dummy_scene(seed=42)
        f1 = extract_scene_features(df)
        f2 = extract_scene_features(df)
        np.testing.assert_array_equal(f1, f2)


class TestTrainingDataGeneration:

    def test_generate_small_dataset(self):
        X, y = generate_training_data(n_samples=50, n_beams=36, seed=0)
        assert X.shape[0] == 50
        assert y.shape == (50, 3)  # x, y, flux

    def test_targets_in_expected_range(self):
        X, y = generate_training_data(n_samples=100, seed=1,
                                      x_range=(-10, 150),
                                      y_range=(-80, 80),
                                      flux_range=(0.5, 20.0))
        assert np.all(y[:, 0] >= -10) and np.all(y[:, 0] <= 150)
        assert np.all(y[:, 1] >= -80) and np.all(y[:, 1] <= 80)
        assert np.all(y[:, 2] >= 0.5) and np.all(y[:, 2] <= 20.0)


class TestModelPipeline:

    def test_build_model_returns_pipeline(self):
        model = build_model()
        assert isinstance(model, Pipeline)

    def test_model_fit_predict(self):
        """Model should fit and predict without error on small data."""
        X, y = generate_training_data(n_samples=100, n_beams=36, seed=7)
        model = build_model()
        model.fit(X, y)
        preds = model.predict(X[:5])
        assert preds.shape == (5, 3)
        assert not np.any(np.isnan(preds))

    def test_predict_source_returns_dict(self):
        """predict_source should return a dict with expected keys."""
        X, y = generate_training_data(n_samples=100, n_beams=36, seed=3)
        model = build_model()
        model.fit(X, y)

        df = make_dummy_scene()
        result = predict_source(df, model)

        assert isinstance(result, dict)
        assert "x_m" in result
        assert "y_m" in result
        assert "flux_gs" in result

    def test_train_localiser_small(self):
        """Full train_localiser should complete on small dataset."""
        model, metrics = train_localiser(n_samples=200, seed=0)
        assert isinstance(model, Pipeline)
        assert "x_m" in metrics
        assert "y_m" in metrics
        assert "flux_gs" in metrics
        assert "position_error_m" in metrics
        # With only 200 samples R² may be low — we just check the pipeline runs
        assert isinstance(metrics["x_m"]["r2"], float)
