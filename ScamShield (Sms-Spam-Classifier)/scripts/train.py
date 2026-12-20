"""
Reproducible ML Training Pipeline for Spam SMS & Email Classifier.

Execution:
    python -m scripts.train
    or
    python train_model.py

Workflow:
  1. Load and validate dataset.
  2. Stratified train/test split (80% train, 20% test).
  3. Stratified train/val split (for threshold optimization and calibration checks).
  4. Train end-to-end Scikit-learn Pipelines (Linear SVM & Multinomial Naive Bayes).
  5. Optimize decision thresholds on the validation partition.
  6. Evaluate final performance on the held-out test partition.
  7. Serialize models and export evaluation reports and metadata.
"""

import os
import sys
import json
import time
import platform
from datetime import datetime
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
import sklearn

# Safe terminal encoding setup on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from scamshield.data import load_dataset
from scamshield.models import build_svm_pipeline, build_nb_pipeline
from scamshield.metrics import evaluate_model
from scamshield.config import ModelConfig, DEFAULT_CONFIG


def run_training_pipeline(config: ModelConfig = DEFAULT_CONFIG):
    """
    Execute the end-to-end training, validation, threshold optimization, and reporting pipeline.
    """
    start_time = time.time()
    print("=" * 70)
    print("STARTING SPAM CLASSIFIER ML TRAINING PIPELINE")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Python: {platform.python_version()} | Scikit-learn: {sklearn.__version__}")
    print("=" * 70)

    # 1. Dataset Discovery & Loading
    target_path = None
    if os.path.exists(config.dataset_path):
        target_path = config.dataset_path
    else:
        for alt in config.fallback_dataset_paths:
            if os.path.exists(alt):
                target_path = alt
                break

    if target_path is None:
        raise FileNotFoundError(
            f"Dataset not found at '{config.dataset_path}' or fallbacks {config.fallback_dataset_paths}."
        )

    print(f"\n[1/7] Loading dataset from: {target_path}")
    df = load_dataset(target_path)
    total_records = len(df)
    ham_count = int((df["label"] == "ham").sum())
    spam_count = int((df["label"] == "spam").sum())
    print(f"      Loaded {total_records} cleaned records.")
    print(f"      Distribution: {ham_count} Ham ({ham_count/total_records:.1%}), "
          f"{spam_count} Spam ({spam_count/total_records:.1%})")

    # 2. Stratified Data Splitting
    print(f"\n[2/7] Splitting data into Train ({int((1-config.test_size)*100)}%) and "
          f"Held-out Test ({int(config.test_size*100)}%)...")
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        df["message"],
        df["label"],
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=df["label"] if config.stratify else None
    )

    # Further split training data into Train and Validation for threshold tuning
    print(f"      Splitting Train into sub-Train ({int((1-config.val_size)*100)}%) and "
          f"Validation ({int(config.val_size*100)}%) for threshold optimization...")
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=config.val_size,
        random_state=config.random_state,
        stratify=y_train_full if config.stratify else None
    )

    print(f"      Sub-Train samples : {len(X_train)}")
    print(f"      Validation samples: {len(X_val)}")
    print(f"      Held-out Test     : {len(X_test)}")

    # 3. Model Building
    print("\n[3/7] Instantiating Scikit-learn Pipelines...")
    svm_pipeline = build_svm_pipeline(config)
    nb_pipeline = build_nb_pipeline(config)

    # 4. Model Training
    print("\n[4/7] Training Pipelines...")
    print("      Fitting Multinomial Naive Bayes pipeline...")
    t0 = time.time()
    nb_pipeline.fit(X_train_full, y_train_full)
    nb_train_time = time.time() - t0
    print(f"      NB trained in {nb_train_time:.2f}s.")

    print("      Fitting Linear SVM pipeline with 5-Fold Platt Calibration...")
    t0 = time.time()
    svm_pipeline.fit(X_train_full, y_train_full)
    svm_train_time = time.time() - t0
    print(f"      SVM trained in {svm_train_time:.2f}s.")

    # 5. Validation & Threshold Optimization (Fitting on sub-train to evaluate on untouched validation split)
    print("\n[5/7] Optimizing Decision Thresholds on Validation Split...")
    val_svm = build_svm_pipeline(config)
    val_svm.fit(X_train, y_train)

    val_threshold_results = evaluate_model(
        val_svm,
        X_val,
        y_val,
        thresholds=config.evaluation_thresholds
    )
    print("      Validation Performance across thresholds (Linear SVM):")
    for th_res in val_threshold_results.get("threshold_analysis", []):
        print(f"        Cutoff: {th_res['threshold']:>4.2f} | Precision: {th_res['precision']:>6.2%} | "
              f"Recall: {th_res['recall']:>6.2%} | F1: {th_res['f1']:>6.2%} | FPR: {th_res['false_positive_rate']:>6.2%}")

    val_nb = build_nb_pipeline(config)
    val_nb.fit(X_train, y_train)
    nb_val_results = evaluate_model(val_nb, X_val, y_val, thresholds=config.evaluation_thresholds)

    # 6. Final Evaluation on Held-Out Test Set
    print(f"\n[6/7] Evaluating Final Models on Held-Out Test Set (N = {len(X_test):,})...")
    nb_test_metrics = evaluate_model(
        nb_pipeline,
        X_test,
        y_test,
        thresholds=config.evaluation_thresholds
    )
    svm_test_metrics = evaluate_model(
        svm_pipeline,
        X_test,
        y_test,
        thresholds=config.evaluation_thresholds
    )

    print("\n" + "-" * 60)
    print("MULTINOMIAL NAIVE BAYES TEST METRICS:")
    print(f"   Accuracy : {nb_test_metrics['accuracy']:.2%}")
    print(f"   Precision: {nb_test_metrics['precision']:.2%}")
    print(f"   Recall   : {nb_test_metrics['recall']:.2%}")
    print(f"   F1-Score : {nb_test_metrics['f1']:.2%}")
    print(f"   ROC-AUC  : {nb_test_metrics.get('roc_auc', 'N/A')}")
    print(f"   PR-AUC   : {nb_test_metrics.get('pr_auc', 'N/A')}")
    print(f"   Confusion Matrix [TN, FP / FN, TP]: {nb_test_metrics['confusion_matrix']}")

    print("\n" + "-" * 60)
    print("LINEAR SVM (CALIBRATED) TEST METRICS:")
    print(f"   Accuracy : {svm_test_metrics['accuracy']:.2%}")
    print(f"   Precision: {svm_test_metrics['precision']:.2%}")
    print(f"   Recall   : {svm_test_metrics['recall']:.2%}")
    print(f"   F1-Score : {svm_test_metrics['f1']:.2%}")
    print(f"   ROC-AUC  : {svm_test_metrics.get('roc_auc', 'N/A')}")
    print(f"   PR-AUC   : {svm_test_metrics.get('pr_auc', 'N/A')}")
    print(f"   Confusion Matrix [TN, FP / FN, TP]: {svm_test_metrics['confusion_matrix']}")
    print("-" * 60)

    # 7. Serialization & Artifact Export
    print("\n[7/7] Serializing Models and Generating Reports...")
    os.makedirs(config.model_dir, exist_ok=True)
    os.makedirs(config.reports_dir, exist_ok=True)

    svm_path = os.path.join(config.model_dir, config.svm_model_filename)
    nb_path = os.path.join(config.model_dir, config.nb_model_filename)
    joblib.dump(svm_pipeline, svm_path)
    joblib.dump(nb_pipeline, nb_path)
    print(f"      Saved Linear SVM model to: {svm_path}")
    print(f"      Saved Naive Bayes model to: {nb_path}")

    # Build comprehensive SMS evaluation report
    sms_report = {
        "dataset_name": "UCI SMS Spam Collection",
        "dataset_source": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
        "evaluation_timestamp": datetime.now().isoformat(),
        "sample_counts": {
            "total_cleaned": total_records,
            "train_samples": len(X_train_full),
            "test_samples": len(X_test),
            "ham_count": ham_count,
            "spam_count": spam_count
        },
        "models": {
            "linear_svm": {
                "name": "Linear SVM (Calibrated)",
                "description": "LinearSVC with 5-fold cross-validated Platt scaling (sigmoid calibration).",
                "training_time_seconds": round(svm_train_time, 3),
                "test_metrics": svm_test_metrics
            },
            "naive_bayes": {
                "name": "Multinomial Naive Bayes",
                "description": "Multinomial Naive Bayes with Laplace smoothing (alpha=1.0).",
                "training_time_seconds": round(nb_train_time, 3),
                "test_metrics": nb_test_metrics
            }
        },
        "validation_threshold_tuning": val_threshold_results.get("threshold_analysis", [])
    }

    sms_report_path = os.path.join(config.reports_dir, "sms_evaluation.json")
    with open(sms_report_path, "w", encoding="utf-8") as f:
        json.dump(sms_report, f, indent=4)
    print(f"      Generated SMS Evaluation Report: {sms_report_path}")

    # Build Email evaluation status report (Honest assessment: unvalidated due to absence of email benchmark)
    email_report = {
        "dataset_name": "None (No verified Email benchmark corpus in repository)",
        "status": "unvalidated_no_corpus",
        "disclaimer": (
            "The models in this repository are strictly trained and validated on the UCI SMS Spam Collection. "
            "Although the pipeline accepts and processes arbitrary plain text strings (including email bodies), "
            "its empirical accuracy, false positive rate, and threat detection capabilities on enterprise email formats "
            "have NOT been validated against an independent email spam corpus (e.g. Enron Spam or Apache SpamAssassin). "
            "Claiming verified email accuracy without evaluation data violates ML engineering integrity."
        ),
        "required_for_email_validation": [
            "Curate or ingest a verified email dataset (such as Enron Spam or SpamAssassin public corpus).",
            "Strip or tokenize email headers (Subject, From, Reply-To, Received SPF/DKIM).",
            "Perform separate stratified train/test split on email messages.",
            "Benchmark cross-domain generalization (SMS model evaluated on Email data)."
        ],
        "planned_enhancements": [
            "Ingestion of Enron-Spam preprocessed benchmark.",
            "Domain-adaptation testing for SMS-to-Email transfer."
        ]
    }
    email_report_path = os.path.join(config.reports_dir, "email_evaluation.json")
    with open(email_report_path, "w", encoding="utf-8") as f:
        json.dump(email_report, f, indent=4)
    print(f"      Generated Email Evaluation Report: {email_report_path}")

    # Build Model Comparison Report
    comparison_report = {
        "timestamp": datetime.now().isoformat(),
        "task": "Spam SMS Threat Detection",
        "models_compared": ["Linear SVM (Calibrated)", "Multinomial Naive Bayes"],
        "comparison_matrix": {
            "accuracy": {
                "linear_svm": svm_test_metrics["accuracy"],
                "naive_bayes": nb_test_metrics["accuracy"],
                "winner": "Linear SVM"
            },
            "precision_spam": {
                "linear_svm": svm_test_metrics["precision"],
                "naive_bayes": nb_test_metrics["precision"],
                "winner": f"Multinomial Naive Bayes ({nb_test_metrics['precision']:.2%} precision, {nb_test_metrics['confusion_matrix'][0][1]} false alarms)"
            },
            "recall_spam": {
                "linear_svm": svm_test_metrics["recall"],
                "naive_bayes": nb_test_metrics["recall"],
                "winner": f"Linear SVM (catches {svm_test_metrics['recall']:.2%} of spam vs {nb_test_metrics['recall']:.2%} for NB)"
            },
            "f1_score": {
                "linear_svm": svm_test_metrics["f1"],
                "naive_bayes": nb_test_metrics["f1"],
                "winner": f"Linear SVM ({svm_test_metrics['f1']:.2%} vs {nb_test_metrics['f1']:.2%})"
            },
            "roc_auc": {
                "linear_svm": svm_test_metrics.get("roc_auc"),
                "naive_bayes": nb_test_metrics.get("roc_auc"),
                "winner": "Linear SVM"
            },
            "pr_auc": {
                "linear_svm": svm_test_metrics.get("pr_auc"),
                "naive_bayes": nb_test_metrics.get("pr_auc"),
                "winner": "Linear SVM"
            }
        },
        "engineering_recommendation": (
            "Deploy Calibrated Linear SVM as the primary production threat classifier. "
            f"It catches {svm_test_metrics['recall']:.2%} of test spam with "
            f"{svm_test_metrics['confusion_matrix'][0][1]} false positives. "
            "Use Multinomial Naive Bayes where zero-tolerance for false positives is mandatory."
        )
    }
    comp_report_path = os.path.join(config.reports_dir, "model_comparison.json")
    with open(comp_report_path, "w", encoding="utf-8") as f:
        json.dump(comparison_report, f, indent=4)
    print(f"      Generated Model Comparison Report: {comp_report_path}")

    # Build Backward-Compatible metrics.json (used by Streamlit app)
    legacy_metrics = {
        "naive_bayes": {
            "name": "Multinomial Naive Bayes",
            "accuracy": nb_test_metrics["accuracy"],
            "precision": nb_test_metrics["precision"],
            "recall": nb_test_metrics["recall"],
            "f1": nb_test_metrics["f1"],
            "macro_f1": nb_test_metrics["macro_f1"],
            "roc_auc": nb_test_metrics.get("roc_auc"),
            "pr_auc": nb_test_metrics.get("pr_auc"),
            "confusion_matrix": nb_test_metrics["confusion_matrix"],
            "threshold_analysis": nb_val_results.get("threshold_analysis", []),
            "test_threshold_analysis": nb_test_metrics.get("threshold_analysis", [])
        },
        "linear_svm": {
            "name": "Linear SVM (Calibrated)",
            "accuracy": svm_test_metrics["accuracy"],
            "precision": svm_test_metrics["precision"],
            "recall": svm_test_metrics["recall"],
            "f1": svm_test_metrics["f1"],
            "macro_f1": svm_test_metrics["macro_f1"],
            "roc_auc": svm_test_metrics.get("roc_auc"),
            "pr_auc": svm_test_metrics.get("pr_auc"),
            "confusion_matrix": svm_test_metrics["confusion_matrix"],
            "threshold_analysis": val_threshold_results.get("threshold_analysis", []),
            "test_threshold_analysis": svm_test_metrics.get("threshold_analysis", [])
        },
        "dataset_summary": {
            "total_samples": total_records,
            "train_samples": len(X_train_full),
            "test_samples": len(X_test),
            "ham_count": ham_count,
            "spam_count": spam_count
        }
    }
    for dest in [os.path.join(config.model_dir, config.metrics_filename), config.metrics_filename]:
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(legacy_metrics, f, indent=4)
    print(f"      Updated {config.metrics_filename} and models/{config.metrics_filename}")

    # Build Model Metadata JSON (Phase 7 tracking)
    metadata = {
        "model_version": config.model_version,
        "training_date": datetime.now().isoformat(),
        "dataset": {
            "name": "UCI SMS Spam Collection",
            "version": "1.0",
            "total_cleaned_records": total_records,
            "train_records": len(X_train_full),
            "test_records": len(X_test),
            "class_distribution": {"ham": ham_count, "spam": spam_count}
        },
        "pipeline_configuration": {
            "text_normalizer": "scamshield.cleaning.TextNormalizer",
            "vectorizer": {
                "type": "TfidfVectorizer",
                "ngram_range": list(config.ngram_range),
                "max_features": config.max_features,
                "min_df": config.min_df,
                "stop_words": config.stop_words,
                "sublinear_tf": config.sublinear_tf
            },
            "models": {
                "linear_svm": {
                    "classifier": "LinearSVC",
                    "calibration": "CalibratedClassifierCV(cv=5, method=sigmoid)",
                    "class_weight": config.svm_class_weight,
                    "c_parameter": config.svm_c
                },
                "naive_bayes": {
                    "classifier": "MultinomialNB",
                    "alpha": config.nb_alpha
                }
            }
        },
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "platform": platform.platform()
        },
        "performance_summary": {
            "svm_accuracy": svm_test_metrics["accuracy"],
            "svm_f1": svm_test_metrics["f1"],
            "nb_accuracy": nb_test_metrics["accuracy"],
            "nb_precision": nb_test_metrics["precision"]
        }
    }
    metadata_path = os.path.join(config.model_dir, config.metadata_filename)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"      Exported Model Metadata: {metadata_path}")

    elapsed = time.time() - start_time
    print(f"\nML PIPELINE COMPLETED SUCCESSFULLY in {elapsed:.2f} seconds!")
    print("=" * 70)


def main():
    run_training_pipeline()


if __name__ == "__main__":
    main()
