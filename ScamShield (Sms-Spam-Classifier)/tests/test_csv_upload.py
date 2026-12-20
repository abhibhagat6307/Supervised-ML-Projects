"""
Unit tests for CSV/TSV data loading, schema validation, and upload edge cases.
"""

import os
import tempfile
import pytest
import pandas as pd
from scamshield.data import load_dataset, clean_dataset
from scamshield.predict import predict_batch


@pytest.fixture
def mock_csv_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("v1,v2\n")
        f.write("ham,Hello how are you doing today?\n")
        f.write("spam,URGENT: Call 08000930705 now to claim prize\n")
        f.write("ham,Meeting scheduled for 3 PM\n")
        filename = f.name
    yield filename
    if os.path.exists(filename):
        os.remove(filename)


@pytest.fixture
def mock_tsv_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".tsv", delete=False) as f:
        f.write("ham\tHello how are you doing today?\n")
        f.write("spam\tURGENT: Call 08000930705 now to claim prize\n")
        filename = f.name
    yield filename
    if os.path.exists(filename):
        os.remove(filename)


class TestDataLoader:
    """Test suite for load_dataset and clean_dataset."""

    def test_load_csv(self, mock_csv_file):
        df = load_dataset(mock_csv_file)
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["label", "message"]
        assert len(df) == 3

    def test_load_tsv(self, mock_tsv_file):
        df = load_dataset(mock_tsv_file)
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["label", "message"]
        assert len(df) == 2

    def test_clean_dataset_removes_duplicates(self):
        raw_df = pd.DataFrame({
            "label": ["ham", "ham", "spam", "invalid_label"],
            "message": ["Meeting at 2", "Meeting at 2", "Free Prize", "Ignored"]
        })
        cleaned = clean_dataset(raw_df)
        assert len(cleaned) == 2  # One duplicate removed, one invalid label filtered
        assert set(cleaned["label"]) == {"ham", "spam"}

    def test_clean_dataset_removes_empty_messages(self):
        raw_df = pd.DataFrame({
            "label": ["ham", "spam"],
            "message": ["", "   "]
        })
        cleaned = clean_dataset(raw_df)
        assert len(cleaned) == 0

    def test_latin1_encoding_fallback(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".csv", delete=False) as f:
            # Write a string containing latin-1 specific byte (e.g., pound sign £ in latin-1 is 0xA3)
            f.write(b"v1,v2\nham,Meeting today\nspam,Win \xa31000 prize\n")
            filename = f.name

        try:
            df = load_dataset(filename)
            assert len(df) == 2
            assert "label" in df.columns and "message" in df.columns
        finally:
            if os.path.exists(filename):
                os.remove(filename)
