"""
Scikit-learn Pipeline construction module for Spam SMS & Email Classifier.

Constructs end-to-end pipelines encapsulating:
  Raw Text -> TextNormalizer -> TfidfVectorizer -> Classifier (Linear SVM or Multinomial NB).
"""

from typing import Optional
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from scamshield.cleaning import TextNormalizer
from scamshield.config import ModelConfig, DEFAULT_CONFIG


def build_svm_pipeline(config: Optional[ModelConfig] = None) -> Pipeline:
    """
    Build an end-to-end Pipeline with Calibrated Linear SVM.

    Architecture:
      Raw Text -> TextNormalizer -> TfidfVectorizer -> CalibratedClassifierCV(LinearSVC)

    Parameters
    ----------
    config : ModelConfig, optional
        Configuration object containing hyperparameters.

    Returns
    -------
    Pipeline
        Ready-to-fit sklearn Pipeline.
    """
    cfg = config or DEFAULT_CONFIG

    base_svm = LinearSVC(
        C=cfg.svm_c,
        class_weight=cfg.svm_class_weight,
        random_state=cfg.random_state,
        dual="auto"  # recommended for modern scikit-learn when n_samples > n_features
    )

    # 5-fold cross-validation Platt scaling (sigmoid calibration)
    calibrated_classifier = CalibratedClassifierCV(
        estimator=base_svm,
        cv=cfg.calibration_cv,
        method=cfg.calibration_method
    )

    vectorizer = TfidfVectorizer(
        ngram_range=cfg.ngram_range,
        max_features=cfg.max_features,
        min_df=cfg.min_df,
        stop_words=cfg.stop_words,
        sublinear_tf=cfg.sublinear_tf
    )

    return Pipeline([
        ("normalizer", TextNormalizer()),
        ("tfidf", vectorizer),
        ("classifier", calibrated_classifier)
    ])


def build_nb_pipeline(config: Optional[ModelConfig] = None) -> Pipeline:
    """
    Build an end-to-end Pipeline with Multinomial Naive Bayes.

    Architecture:
      Raw Text -> TextNormalizer -> TfidfVectorizer -> MultinomialNB

    Parameters
    ----------
    config : ModelConfig, optional
        Configuration object containing hyperparameters.

    Returns
    -------
    Pipeline
        Ready-to-fit sklearn Pipeline.
    """
    cfg = config or DEFAULT_CONFIG

    vectorizer = TfidfVectorizer(
        ngram_range=cfg.ngram_range,
        max_features=cfg.max_features,
        min_df=cfg.min_df,
        stop_words=cfg.stop_words,
        sublinear_tf=cfg.sublinear_tf
    )

    classifier = MultinomialNB(
        alpha=cfg.nb_alpha
    )

    return Pipeline([
        ("normalizer", TextNormalizer()),
        ("tfidf", vectorizer),
        ("classifier", classifier)
    ])


def build_pipeline(model_type: str = "svm", config: Optional[ModelConfig] = None) -> Pipeline:
    """
    Factory function to build a pipeline by model type identifier.

    Parameters
    ----------
    model_type : str, default="svm"
        "svm" or "naive_bayes" / "nb"
    config : ModelConfig, optional

    Returns
    -------
    Pipeline
    """
    normalized_type = model_type.lower().strip()
    if normalized_type in ("svm", "linear_svm", "linearsvc"):
        return build_svm_pipeline(config)
    elif normalized_type in ("nb", "naive_bayes", "multinomial_nb"):
        return build_nb_pipeline(config)
    else:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. Choose between 'svm' and 'naive_bayes'."
        )
