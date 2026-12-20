"""
Text preprocessing and normalization module for Spam SMS & Email Classifier.

Provides deterministic, leakage-free text cleaning functions and an
sklearn-compatible TextNormalizer transformer for integration in scikit-learn Pipelines.
"""

import re
import html
from typing import Any, Tuple, Union, List
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Pre-compiled regex patterns for performance
URL_PATTERN = re.compile(
    r"(https?:\/\/(?:www\.|(?!www))[a-zA-Z0-9][a-zA-Z0-9-]+[a-zA-Z0-9]\.[^\s]{2,}|"
    r"www\.[a-zA-Z0-9][a-zA-Z0-9-]+[a-zA-Z0-9]\.[^\s]{2,}|"
    r"https?:\/\/[^\s]+|ftp:\/\/[^\s]+)"
)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
CURRENCY_PATTERN = re.compile(r"[\$£€¥₹]")
MULTIPLE_SPACES = re.compile(r"\s+")
NON_ASCII_SPECIALS = re.compile(r"[^\x00-\x7F]+")


def clean_text(text: Any) -> str:
    """
    Deterministically clean and normalize raw message text.

    Steps:
    1. Handle null/missing/non-string inputs safely.
    2. Decode HTML entities (e.g., &amp; -> &).
    3. Normalize URLs to ' httpurl ' token.
    4. Normalize Email addresses to ' emailaddr ' token.
    5. Normalize Currency symbols to ' currencysym ' token.
    6. Normalize Phone numbers to ' phonenum ' token.
    7. Convert to lowercase.
    8. Collapse excessive whitespace.

    Parameters
    ----------
    text : Any
        Input message text or object.

    Returns
    -------
    str
        Cleaned, normalized string.
    """
    if text is None:
        return ""

    if not isinstance(text, str):
        text = str(text)

    # Strip surrounding whitespace
    text = text.strip()
    if not text:
        return ""

    # Decode HTML entities
    text = html.unescape(text)

    # Replace URLs, emails, phone numbers, and currency indicators with tokens
    text = URL_PATTERN.sub(" httpurl ", text)
    text = EMAIL_PATTERN.sub(" emailaddr ", text)
    text = CURRENCY_PATTERN.sub(" currencysym ", text)
    text = PHONE_PATTERN.sub(" phonenum ", text)

    # Lowercase
    text = text.lower()

    # Collapse multiple whitespaces
    text = MULTIPLE_SPACES.sub(" ", text).strip()

    return text


def validate_message_input(text: Any, max_chars: int = 10000) -> Tuple[bool, str]:
    """
    Validate incoming text before inference.

    Parameters
    ----------
    text : Any
        Raw input message.
    max_chars : int, default=10000
        Maximum allowed character length.

    Returns
    -------
    tuple[bool, str]
        (is_valid, validation_message)
    """
    if text is None:
        return False, "Message is None. Please provide a valid text string."

    if not isinstance(text, str):
        return False, f"Expected string input, received {type(text).__name__}."

    stripped = text.strip()
    if len(stripped) == 0:
        return False, "Message is empty. Please enter non-whitespace text."

    if len(stripped) > max_chars:
        return (
            False,
            f"Message length ({len(stripped)} chars) exceeds maximum allowed ({max_chars} chars)."
        )

    return True, "Valid"


class TextNormalizer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that applies clean_text to a sequence of messages.
    Can be seamlessly embedded as the first step in a Pipeline.
    """

    def __init__(self):
        pass

    def fit(self, X: Any, y: Any = None) -> "TextNormalizer":
        """No-op fit to satisfy transformer interface."""
        return self

    def transform(self, X: Union[pd.Series, List[str], Any]) -> List[str]:
        """
        Transform a collection of texts.

        Parameters
        ----------
        X : iterable of texts

        Returns
        -------
        list of str
        """
        if isinstance(X, pd.Series):
            return [clean_text(val) for val in X]
        elif isinstance(X, (list, tuple)):
            return [clean_text(val) for val in X]
        else:
            return [clean_text(val) for val in list(X)]
