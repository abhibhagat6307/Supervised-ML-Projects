"""
Central configuration for Spam SMS & Email Classifier ML training and evaluation pipelines.
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ModelConfig:
    """Configuration parameters for dataset loading, preprocessing, training, and threshold evaluation."""

    # Paths
    project_root: str = field(
        default_factory=lambda: os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    dataset_path: str = "data/spam.csv"
    fallback_dataset_paths: List[str] = field(
        default_factory=lambda: ["data/spam.tsv", "data/SMSSpamCollection.txt", "data/SMSSpamCollection"]
    )
    model_dir: str = "models"
    reports_dir: str = "reports"

    # Artifact file names
    svm_model_filename: str = "svm_model.pkl"
    nb_model_filename: str = "nb_model.pkl"
    metrics_filename: str = "metrics.json"
    metadata_filename: str = "model_metadata.json"

    # Reproducibility
    random_state: int = 42

    # Data Splitting
    test_size: float = 0.20
    val_size: float = 0.15  # 15% of the train set reserved for threshold tuning / calibration check
    stratify: bool = True

    # TF-IDF Feature Extraction
    ngram_range: Tuple[int, int] = (1, 2)
    max_features: int = 10000
    min_df: int = 2
    stop_words: str = "english"
    sublinear_tf: bool = True

    # Classifier Hyperparameters
    svm_c: float = 1.0
    svm_class_weight: str = "balanced"
    calibration_cv: int = 5
    calibration_method: str = "sigmoid"  # Platt scaling
    nb_alpha: float = 1.0

    # Decision Threshold Optimization
    evaluation_thresholds: List[float] = field(
        default_factory=lambda: [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    )
    default_threshold: float = 0.50

    # Versioning
    model_version: str = "2.1.0"
    model_framework: str = "scikit-learn"


DEFAULT_CONFIG = ModelConfig()
