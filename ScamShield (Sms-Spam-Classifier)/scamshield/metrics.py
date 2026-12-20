"""
Model evaluation module for Spam SMS & Email Classifier.

Provides comprehensive metric computations including accuracy, precision, recall,
F1 (spam & macro), ROC-AUC, PR-AUC, confusion matrices, FPR/FNR, and decision threshold analysis.
"""

from typing import Dict, List, Optional, Union, Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


def compute_metrics_at_threshold(
    y_true_binary: np.ndarray,
    y_prob_spam: np.ndarray,
    threshold: float
) -> Dict[str, Any]:
    """
    Compute classification metrics given a specific decision threshold.

    Parameters
    ----------
    y_true_binary : np.ndarray
        Binary true labels (1 for spam, 0 for ham).
    y_prob_spam : np.ndarray
        Predicted probabilities for the spam class.
    threshold : float
        Decision cutoff (messages with prob >= threshold are classified as spam).

    Returns
    -------
    dict
        Threshold evaluation dictionary.
    """
    y_pred_binary = (y_prob_spam >= threshold).astype(int)

    cm = confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    precision = float(precision_score(y_true_binary, y_pred_binary, zero_division=0))
    recall = float(recall_score(y_true_binary, y_pred_binary, zero_division=0))
    f1 = float(f1_score(y_true_binary, y_pred_binary, zero_division=0))
    acc = float(accuracy_score(y_true_binary, y_pred_binary))

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "matrix": cm.tolist()
        }
    }


def compute_threshold_curves(
    y_true_binary: np.ndarray,
    y_prob_spam: np.ndarray,
    thresholds: List[float]
) -> List[Dict[str, Any]]:
    """
    Compute metrics across an array of candidate decision thresholds.

    Parameters
    ----------
    y_true_binary : np.ndarray
        Binary true labels (0 = ham, 1 = spam).
    y_prob_spam : np.ndarray
        Predicted spam probabilities.
    thresholds : list of float

    Returns
    -------
    list of dict
    """
    results = []
    for th in thresholds:
        results.append(compute_metrics_at_threshold(y_true_binary, y_prob_spam, th))
    return results


def evaluate_model(
    model: Any,
    X: Union[pd.Series, List[str]],
    y: Union[pd.Series, List[str]],
    thresholds: Optional[List[float]] = None
) -> Dict[str, Any]:
    """
    Perform complete evaluation of a trained classification pipeline.

    Parameters
    ----------
    model : Pipeline
        Trained scikit-learn Pipeline.
    X : iterable of text
        Evaluation inputs.
    y : iterable of str
        True labels ('ham' or 'spam').
    thresholds : list of float, optional
        Thresholds to evaluate (e.g., [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).

    Returns
    -------
    dict
        Comprehensive evaluation report.
    """
    y_series = pd.Series(y).astype(str).str.lower().str.strip()
    y_true_binary = (y_series == "spam").astype(int).values

    classes = list(model.classes_)
    spam_idx = classes.index("spam") if "spam" in classes else 1

    # Raw predictions at default cutoff
    predictions = model.predict(X)
    predictions_series = pd.Series(predictions).astype(str).str.lower().str.strip()
    pred_binary = (predictions_series == "spam").astype(int).values

    # Check for probability support
    has_proba = hasattr(model, "predict_proba")
    if has_proba:
        probs = model.predict_proba(X)
        y_prob_spam = probs[:, spam_idx]
    else:
        # Fallback to decision_function if predict_proba not present
        if hasattr(model, "decision_function"):
            import scipy.special
            dec = model.decision_function(X)
            y_prob_spam = scipy.special.expit(dec)
        else:
            y_prob_spam = pred_binary.astype(float)

    # Core Metrics
    acc = float(accuracy_score(y_true_binary, pred_binary))
    prec = float(precision_score(y_true_binary, pred_binary, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true_binary, pred_binary, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true_binary, pred_binary, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true_binary, pred_binary, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_binary, pred_binary, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true_binary, pred_binary, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Probabilistic ranking metrics
    roc_auc = None
    pr_auc = None
    try:
        # Check if both classes are present in y_true
        if len(np.unique(y_true_binary)) > 1:
            roc_auc = round(float(roc_auc_score(y_true_binary, y_prob_spam)), 4)
            pr_auc = round(float(average_precision_score(y_true_binary, y_prob_spam)), 4)
    except Exception:
        pass

    metrics: Dict[str, Any] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_breakdown": {
            "true_ham": int(tn),
            "false_spam": int(fp),
            "missed_spam": int(fn),
            "true_spam": int(tp)
        }
    }

    if thresholds is not None and len(thresholds) > 0:
        metrics["threshold_analysis"] = compute_threshold_curves(
            y_true_binary, y_prob_spam, thresholds
        )

    return metrics
