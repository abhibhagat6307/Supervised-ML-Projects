"""
End-to-end integration tests for Spam SMS & Email Classifier.

Verifies complete workflow:
  Data Ingestion -> Pipeline Assembly -> Training -> Threshold Evaluation ->
  Model Serialization -> Artifact Loading -> Single & Batch Inference.
"""

import os
import tempfile
import pytest
import pandas as pd
import joblib

from scamshield.data import clean_dataset
from scamshield.models import build_svm_pipeline, build_nb_pipeline
from scamshield.metrics import evaluate_model
from scamshield.predict import predict_message, predict_batch
from scamshield.config import ModelConfig


class TestEndToEndWorkflow:
    """Integration test suite for the end-to-end ML lifecycle."""

    def test_full_pipeline_lifecycle(self):
        # 1. Synthetic dataset creation
        raw_df = pd.DataFrame({
            "label": [
                "spam", "spam", "spam", "spam", "spam",
                "ham", "ham", "ham", "ham", "ham"
            ],
            "message": [
                "Win $1000 cash now! Call 08000930705",
                "URGENT: Your account credentials must be verified at http://phish.net",
                "Free bonus spins and mobile voucher available",
                "Congratulations! Claim your £500 gift voucher immediately",
                "Hot singles in your area, reply YES to chat",
                "Hey, can you review the pull request before our afternoon sync?",
                "Are we meeting for lunch at 12:30?",
                "Meeting has been rescheduled to tomorrow morning at 10 AM",
                "Can you please pick up milk on the way home?",
                "Attached is the weekly project progress report"
            ]
        })
        cleaned_df = clean_dataset(raw_df)
        assert len(cleaned_df) == 10

        # 2. Pipeline building & configuration
        cfg = ModelConfig(
            ngram_range=(1, 2),
            max_features=500,
            calibration_cv=2,  # small CV for fast test run
            evaluation_thresholds=[0.3, 0.5, 0.7]
        )
        pipeline = build_svm_pipeline(cfg)

        # 3. Model training
        pipeline.fit(cleaned_df["message"], cleaned_df["label"])

        # 4. Model evaluation
        eval_metrics = evaluate_model(
            pipeline,
            cleaned_df["message"],
            cleaned_df["label"],
            thresholds=[0.3, 0.5, 0.7]
        )
        assert eval_metrics["accuracy"] >= 0.75
        assert "threshold_analysis" in eval_metrics

        # 5. Serialization and Loading
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "integrated_svm.pkl")
            joblib.dump(pipeline, model_path)
            assert os.path.exists(model_path)

            loaded_model = joblib.load(model_path)

            # 6. Single Message Prediction
            test_msg = "URGENT: Claim your $1000 prize now at http://win.com"
            res = predict_message(loaded_model, test_msg, threshold=0.50)
            assert res["is_valid"] is True
            assert res["predicted_label"] == "spam"
            assert res["confidence"] > 0.50
            assert "explanation" in res

            # 7. Batch CSV Prediction
            batch_df = pd.DataFrame({
                "text_content": [
                    "Can you send the slides?",
                    "WIN FREE IPAD TODAY CLICK HERE"
                ]
            })
            classified_df = predict_batch(
                loaded_model,
                batch_df,
                text_column="text_content",
                threshold=0.50
            )
            assert len(classified_df) == 2
            assert "predicted_label" in classified_df.columns
            assert "spam_probability" in classified_df.columns
            assert "risk_level" in classified_df.columns
