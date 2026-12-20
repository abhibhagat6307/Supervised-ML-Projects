"""
Unit tests for text preprocessing, normalization, and input validation.
"""

import pytest
import pandas as pd
from scamshield.cleaning import clean_text, validate_message_input, TextNormalizer


class TestCleanText:
    """Test suite for clean_text function."""

    def test_empty_and_whitespace(self):
        assert clean_text("") == ""
        assert clean_text("   \n\t   ") == ""

    def test_none_input(self):
        assert clean_text(None) == ""

    def test_non_string_input(self):
        assert clean_text(12345) == "12345"
        assert clean_text(3.14) == "3.14"

    def test_html_entity_decoding(self):
        raw = "Win &amp; get &lt;free&gt; prizes &#39;now&#39; &quot;deal&quot;"
        cleaned = clean_text(raw)
        assert "&amp;" not in cleaned
        assert "&" in cleaned
        assert "<free>" in cleaned
        assert "'now'" in cleaned

    def test_url_normalization(self):
        assert "httpurl" in clean_text("Check out https://secure-bank.example.com/login now!")
        assert "httpurl" in clean_text("Visit www.freeprize.org for details.")
        assert "httpurl" in clean_text("Go to http://bit.ly/spam123")

    def test_email_normalization(self):
        assert "emailaddr" in clean_text("Send queries to support@company.co.uk immediately")
        assert "emailaddr" in clean_text("Contact fraud-team.alert@bank.com")

    def test_phone_normalization(self):
        assert "phonenum" in clean_text("Call 800-555-0199 for your reward")
        assert "phonenum" in clean_text("Ring +1 (555) 234-5678 today")

    def test_currency_normalization(self):
        assert "currencysym" in clean_text("Claim your $1000 or £500 or €750 prize now")

    def test_lowercase_and_whitespace(self):
        raw = "   URGENT   NOTICE:   Account   Suspended!   "
        assert clean_text(raw) == "urgent notice: account suspended!"


class TestValidateMessageInput:
    """Test suite for validate_message_input."""

    def test_valid_input(self):
        is_valid, msg = validate_message_input("Meeting is at 2 PM today.")
        assert is_valid is True
        assert msg == "Valid"

    def test_none_input(self):
        is_valid, msg = validate_message_input(None)
        assert is_valid is False
        assert "None" in msg

    def test_non_string_input(self):
        is_valid, msg = validate_message_input(12345)
        assert is_valid is False
        assert "string" in msg

    def test_empty_string(self):
        is_valid, msg = validate_message_input("   ")
        assert is_valid is False
        assert "empty" in msg

    def test_max_chars_exceeded(self):
        is_valid, msg = validate_message_input("a" * 10001, max_chars=10000)
        assert is_valid is False
        assert "exceeds" in msg


class TestTextNormalizerTransformer:
    """Test suite for TextNormalizer scikit-learn transformer."""

    def test_transformer_fit_transform_list(self):
        normalizer = TextNormalizer()
        normalizer.fit([])
        inputs = [
            "WIN $500 NOW at https://win.com!",
            "Hey buddy, how are you doing?"
        ]
        transformed = normalizer.transform(inputs)
        assert isinstance(transformed, list)
        assert len(transformed) == 2
        assert "currencysym" in transformed[0]
        assert "httpurl" in transformed[0]
        assert "hey buddy" in transformed[1]

    def test_transformer_series_input(self):
        normalizer = TextNormalizer()
        s = pd.Series(["Hello world", "CALL 800-555-0199"])
        res = normalizer.transform(s)
        assert len(res) == 2
        assert "hello world" in res[0]
        assert "phonenum" in res[1]
