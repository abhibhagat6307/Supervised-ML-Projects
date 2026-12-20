"""
Unit tests for model evaluation and decision threshold metrics.
"""

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from scamshield.metrics import (
    compute_metrics_at_threshold,
    compute_threshold_curves,
    evaluate_model
)


class TestThresholdMetrics:
    """Test suite for threshold calculation."""

    def test_compute_metrics_at_threshold(self):
        y_true = np.array([1, 1, 0, 0, 1])
        y_probs = np.array([0.9, 0.7, 0.2, 0.4, 0.3])
        res = compute_metrics_at_threshold(y_true, y_probs, threshold=0.50)

        assert res["threshold"] == 0.50
        assert "accuracy" in res
        assert "precision" in res
        assert "recall" in res
        assert "f1" in res
        assert "false_positive_rate" in res
        assert "false_negative_rate" in res
        assert "confusion_matrix" in res

        # At threshold 0.5, predicted spam = [1, 1, 0, 0, 0]
        # True = [1, 1, 0, 0, 1]
        # tp=2, fn=1, tn=2, fp=0
        cm = res["confusion_matrix"]
        assert cm["tp"] == 2
        assert cm["fp"] == 0
        assert cm["tn"] == 2
        assert cm["fn"] == 1

    def test_compute_threshold_curves(self):
        y_true = np.array([1, 0, 1, 0])
        y_probs = np.array([0.8, 0.1, 0.6, 0.3])
        thresholds = [0.2, 0.5, 0.7]
        curves = compute_threshold_curves(y_true, y_probs, thresholds)

        assert len(curves) == 3
        assert [c["threshold"] for c in curves] == [0.2, 0.5, 0.7]


class TestEvaluateModel:
    """Test suite for evaluate_model function."""

    def test_evaluate_model_pipeline(self):
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("classifier", MultinomialNB())
        ])
        X = [
            "free prize win cash",
            "claim free money now",
            "meeting tomorrow morning",
            "are we having lunch today"
        ]
        y = ["spam", "spam", "ham", "ham"]
        pipe.fit(X, y)

        eval_res = evaluate_model(pipe, X, y, thresholds=[0.3, 0.5, 0.7])
        assert "accuracy" in eval_res
        assert "precision" in eval_res
        assert "recall" in eval_res
        assert "f1" in eval_res
        assert "macro_f1" in eval_res
        assert "roc_auc" in eval_res
        assert "pr_auc" in eval_res
        assert "threshold_analysis" in eval_res
        assert len(eval_res["threshold_analysis"]) == 3
