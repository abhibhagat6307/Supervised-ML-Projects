"""
Unit tests for single-message, email threat analysis, and batch predictions.
"""

import os
import pytest
import pandas as pd
import joblib

from scamshield.predict import (
    predict_message,
    analyze_email,
    predict_batch,
    determine_risk_level
)


@pytest.fixture(scope="module")
def trained_model():
    """Load the trained Linear SVM model if available, else Naive Bayes."""
    candidates = ["models/svm_model.pkl", "models/nb_model.pkl"]
    for path in candidates:
        if os.path.exists(path):
            return joblib.load(path)
    pytest.skip("No trained model found in models/ directory.")


class TestSinglePredictions:
    """Test suite for predict_message."""

    def test_known_spam_prediction(self, trained_model):
        spam_text = "URGENT! You have won a £1,000 cash prize or free holiday. Call 08000930705 now!"
        result = predict_message(trained_model, spam_text, threshold=0.50)

        assert result["is_valid"] is True
        assert result["predicted_label"] == "spam"
        assert result["spam_probability"] > 0.50
        assert result["confidence"] > 0.50
        assert "threat" in result["risk_level"].lower() or "suspicious" in result["risk_level"].lower()
        assert len(result["explanation"]) > 20

    def test_known_ham_prediction(self, trained_model):
        ham_text = "Hi Sarah, can you please review the Figma designs before our standup tomorrow?"
        result = predict_message(trained_model, ham_text, threshold=0.50)

        assert result["is_valid"] is True
        assert result["predicted_label"] == "ham"
        assert result["ham_probability"] > 0.50
        assert result["confidence"] > 0.50
        assert result["risk_level"] in ["Clean / Low Risk", "Suspicious / Moderate"]

    def test_threshold_sensitivity(self, trained_model):
        text = "Free coupons available for a limited time."
        low_thresh_res = predict_message(trained_model, text, threshold=0.10)
        high_thresh_res = predict_message(trained_model, text, threshold=0.99)

        if low_thresh_res["predicted_label"] == "ham":
            assert high_thresh_res["predicted_label"] == "ham"

    def test_empty_input_handling(self, trained_model):
        result = predict_message(trained_model, "   ")
        assert result["is_valid"] is False
        assert result["predicted_label"] is None
        assert "empty" in result["error"].lower()

    def test_none_input_handling(self, trained_model):
        result = predict_message(trained_model, None)
        assert result["is_valid"] is False
        assert result["predicted_label"] is None


class TestEmailPredictions:
    """Test suite for dedicated email threat analysis."""

    def test_phishing_email_detection(self, trained_model):
        subject = "ACTION REQUIRED: Microsoft 365 Password Expiration Notice"
        sender = "security-update@micros0ft-portal.com"
        body = "Your account password expires today. Verify your identity at https://auth-verify.xyz/login immediately."

        res = analyze_email(trained_model, subject=subject, body=body, sender=sender)
        assert res["is_valid"] is True
        assert res["message_type"] == "email"
        assert res["predicted_label"] == "spam"
        assert res["spam_probability"] > 0.50
        assert "email_heuristics" in res
        eh = res["email_heuristics"]
        assert len(eh["urgency_cues_found"]) > 0
        assert eh["suspicious_sender_flag"] is True

    def test_legitimate_email_detection(self, trained_model):
        subject = "Sprint 42 Planning & Roadmap Review"
        sender = "alex.smith@company.com"
        body = "Hi team, attached is the revised agenda for our sprint planning session on Thursday at 2 PM."

        res = analyze_email(trained_model, subject=subject, body=body, sender=sender)
        assert res["is_valid"] is True
        assert res["predicted_label"] == "ham"
        assert res["ham_probability"] > 0.50
        assert res["email_heuristics"]["suspicious_sender_flag"] is False

    def test_free_webmail_spoofing_detection(self, trained_model):
        subject = "Urgent: PayPal Security Alert"
        sender = "paypal.security.alert@gmail.com"
        body = "We noticed suspicious access. Call 800-555-0199."

        res = analyze_email(trained_model, subject=subject, body=body, sender=sender)
        assert res["email_heuristics"]["suspicious_sender_flag"] is True
        assert any("free webmail" in sig.lower() for sig in res["email_heuristics"]["risk_signals"])


class TestBatchPredictions:
    """Test suite for predict_batch."""

    def test_batch_dataframe_prediction(self, trained_model):
        df = pd.DataFrame({
            "message": [
                "Win $1000 cash now by calling 800-1234",
                "Are you free for lunch today at 1 pm?",
                "Claim your free gift card immediately at http://promo.example.com"
            ]
        })

        res_df = predict_batch(trained_model, df, text_column="message", threshold=0.50)
        assert "predicted_label" in res_df.columns
        assert "confidence" in res_df.columns
        assert "spam_probability" in res_df.columns
        assert "ham_probability" in res_df.columns
        assert "risk_level" in res_df.columns
        assert len(res_df) == 3

    def test_batch_missing_column_raises(self, trained_model):
        df = pd.DataFrame({"random_col": ["a", "b"]})
        with pytest.raises(KeyError):
            predict_batch(trained_model, df, text_column="non_existent")

    def test_batch_handles_nans_gracefully(self, trained_model):
        df = pd.DataFrame({"message": ["Hello there", None, "Congratulations on your prize"]})
        res_df = predict_batch(trained_model, df, text_column="message")
        assert len(res_df) == 3
        assert not res_df["predicted_label"].isna().any()


def test_determine_risk_level():
    assert determine_risk_level(0.95) == "Critical Threat"
    assert determine_risk_level(0.60) == "Elevated Threat"
    assert determine_risk_level(0.35) == "Suspicious / Moderate"
    assert determine_risk_level(0.10) == "Clean / Low Risk"
