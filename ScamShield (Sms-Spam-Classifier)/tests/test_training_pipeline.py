"""
Unit tests for pipeline construction, fitting, and serialization.
"""

import tempfile
import os
import pytest
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from scamshield.models import (
    build_svm_pipeline,
    build_nb_pipeline,
    build_pipeline
)
from scamshield.config import ModelConfig


@pytest.fixture
def sample_dataset():
    messages = [
        "Congratulations! You won a $1,000 cash prize. Call 800-555-0199 now.",
        "URGENT: Verify your bank credentials at http://phish.net",
        "Free coupons and bonus gifts available now!",
        "Hey, can you send me the lecture notes from yesterday?",
        "Lunch today at 12:30 in the cafeteria?",
        "Please review the attached pull request when free."
    ]
    labels = ["spam", "spam", "spam", "ham", "ham", "ham"]
    return messages, labels


class TestPipelineConstruction:
    """Test suite for pipeline structure and factory."""

    def test_svm_pipeline_steps(self):
        pipe = build_svm_pipeline()
        assert isinstance(pipe, Pipeline)
        assert "normalizer" in pipe.named_steps
        assert "tfidf" in pipe.named_steps
        assert "classifier" in pipe.named_steps

    def test_nb_pipeline_steps(self):
        pipe = build_nb_pipeline()
        assert isinstance(pipe, Pipeline)
        assert "normalizer" in pipe.named_steps
        assert "tfidf" in pipe.named_steps
        assert "classifier" in pipe.named_steps

    def test_factory_method(self):
        svm_pipe = build_pipeline("svm")
        nb_pipe = build_pipeline("naive_bayes")
        assert svm_pipe is not None
        assert nb_pipe is not None

        with pytest.raises(ValueError):
            build_pipeline("random_forest_unsupported")

    def test_pipeline_fit_predict_proba(self, sample_dataset):
        X, y = sample_dataset
        pipe = build_nb_pipeline()
        pipe.fit(X, y)

        preds = pipe.predict(X)
        assert len(preds) == len(X)
        assert set(preds).issubset({"ham", "spam"})

        probs = pipe.predict_proba(X)
        assert probs.shape == (len(X), 2)
        # Probabilities sum to 1.0 within floating point tolerance
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X)), atol=1e-5)

    def test_pipeline_serialization(self, sample_dataset):
        X, y = sample_dataset
        pipe = build_nb_pipeline()
        pipe.fit(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            joblib.dump(pipe, model_path)
            assert os.path.exists(model_path)

            loaded_pipe = joblib.load(model_path)
            original_preds = pipe.predict(X)
            loaded_preds = loaded_pipe.predict(X)
            assert list(original_preds) == list(loaded_preds)
