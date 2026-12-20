"""
Standalone evaluation script for Spam SMS & Email Classifier.

Usage:
    python -m training.evaluate --model models/svm_model.pkl --data data/spam.csv
"""

import os
import argparse
import json
import joblib
import pandas as pd

from scamshield.data import load_dataset
from scamshield.metrics import evaluate_model
from scamshield.config import DEFAULT_CONFIG


def run_evaluation(model_path: str, data_path: str, output_path: str = None):
    """
    Evaluate a serialized model pipeline on a dataset.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found at '{model_path}'.")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at '{data_path}'.")

    print(f"Loading model from: {model_path}")
    model = joblib.load(model_path)

    print(f"Loading evaluation dataset from: {data_path}")
    df = load_dataset(data_path)
    print(f"Evaluating across {len(df)} records...")

    metrics = evaluate_model(
        model,
        df["message"],
        df["label"],
        thresholds=DEFAULT_CONFIG.evaluation_thresholds
    )

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Accuracy : {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall   : {metrics['recall']:.2%}")
    print(f"F1-Score : {metrics['f1']:.2%}")
    print(f"ROC-AUC  : {metrics.get('roc_auc', 'N/A')}")
    print(f"PR-AUC   : {metrics.get('pr_auc', 'N/A')}")
    print(f"Confusion Matrix [TN, FP / FN, TP]: {metrics['confusion_matrix']}")
    print("=" * 50)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)
        print(f"Saved evaluation metrics to: {output_path}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate serialized model on a dataset.")
    parser.add_argument(
        "--model",
        type=str,
        default="models/svm_model.pkl",
        help="Path to saved model .pkl"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/spam.csv",
        help="Path to evaluation dataset (CSV or TSV)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to save JSON metrics report"
    )
    args = parser.parse_args()

    run_evaluation(args.model, args.data, args.output)


if __name__ == "__main__":
    main()
