"""
Unit tests for edge cases, adversarial inputs, and extreme boundary conditions.
"""

import os
import pytest
import joblib
import pandas as pd

from scamshield.predict import predict_message, predict_batch
from scamshield.cleaning import clean_text


@pytest.fixture(scope="module")
def model():
    candidates = ["models/svm_model.pkl", "models/nb_model.pkl"]
    for path in candidates:
        if os.path.exists(path):
            return joblib.load(path)
    pytest.skip("No trained model found.")


class TestEdgeCases:
    """Test suite for adversarial, extreme, and unusual inputs."""

    def test_pure_punctuation(self, model):
        text = "???!!!$$$***###@@@^^^"
        res = predict_message(model, text)
        assert res["is_valid"] is True
        assert res["predicted_label"] in ["ham", "spam"]
        assert 0.0 <= res["confidence"] <= 1.0

    def test_pure_numbers(self, model):
        text = "1234567890 9876543210 0000000000"
        res = predict_message(model, text)
        assert res["is_valid"] is True
        assert res["predicted_label"] in ["ham", "spam"]

    def test_pure_url(self, model):
        text = "https://phishing-banking-update.xyz/verify-login?account=98124"
        res = predict_message(model, text)
        assert res["is_valid"] is True
        # Presence of URL and suspicious tokens should yield prediction
        assert res["predicted_label"] in ["ham", "spam"]

    def test_unicode_and_emojis(self, model):
        text = "🚨 Congratulations! 🎉 Win 💰 cash prize today! 🎁"
        res = predict_message(model, text)
        assert res["is_valid"] is True
        assert res["predicted_label"] in ["ham", "spam"]

    def test_repeated_words(self, model):
        text = "free " * 200
        res = predict_message(model, text)
        assert res["is_valid"] is True
        # Repeated spam indicator should classify as spam
        assert res["predicted_label"] == "spam"

    def test_unseen_vocabulary(self, model):
        text = "Zylophonic quantum chronometer synchronized across polymorphic sub-matrices."
        res = predict_message(model, text)
        assert res["is_valid"] is True
        assert res["predicted_label"] in ["ham", "spam"]

    def test_exceeding_character_limit(self, model):
        massive_text = "word " * 3000  # 15,000 characters
        res = predict_message(model, massive_text)
        assert res["is_valid"] is False
        assert "exceeds" in res["error"]

    def test_empty_dataframe_batch(self, model):
        df = pd.DataFrame(columns=["message"])
        res_df = predict_batch(model, df)
        assert res_df.empty
