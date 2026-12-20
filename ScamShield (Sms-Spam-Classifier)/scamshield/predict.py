"""
Inference and prediction module for Spam SMS & Email Classifier.

Supports robust single-message classification, dedicated email threat analysis
(with subject, sender, and body parsing), and scalable batch CSV/TSV inference
with calibrated probability scoring, decision threshold control, and risk categorization.
"""

import re
from typing import Dict, Any, Union, Optional, List
import pandas as pd
import numpy as np

from scamshield.cleaning import validate_message_input


# Common email urgency indicators
URGENCY_KEYWORDS = [
    "urgent", "action required", "account suspended", "suspended", "expire",
    "expiration", "immediate", "immediately", "verify your", "verification required",
    "final notice", "unauthorized access", "compromised", "security alert",
    "wire transfer", "payment overdue", "past due", "invoice overdue"
]

# Lookalike / typosquatting domain keywords
SUSPICIOUS_DOMAIN_PATTERNS = [
    r"paypa[l1]", r"micr[o0]s[o0]ft", r"app[l1]e", r"g[o0]{2}g[l1]e",
    r"amaz[o0]n", r"b[a4]nk", r"sec[u0]re", r"auth", r"verify"
]


def determine_risk_level(spam_probability: float) -> str:
    """Categorize spam probability into risk levels."""
    if spam_probability >= 0.85:
        return "Critical Threat"
    elif spam_probability >= 0.50:
        return "Elevated Threat"
    elif spam_probability >= 0.25:
        return "Suspicious / Moderate"
    else:
        return "Clean / Low Risk"


def generate_explanation(
    predicted_label: str,
    confidence: float,
    spam_prob: float,
    threshold: float,
    message_type: str = "message"
) -> str:
    """Generate an objective, calibrated explanation of the classification result."""
    if predicted_label == "spam":
        return (
            f"The {message_type} was flagged as SPAM because its calibrated threat score ({spam_prob:.1%}) "
            f"meets or exceeds the configured decision threshold ({threshold:.1%}). "
            f"The linguistic feature vectors align with commercial solicitation, credential urgency, "
            f"or phishing lures identified in the training corpus."
        )
    else:
        return (
            f"The {message_type} was classified as LEGITIMATE (HAM) because its calibrated threat score ({spam_prob:.1%}) "
            f"remains below the decision threshold ({threshold:.1%}). "
            f"Its vocabulary density aligns with routine personal, organizational, or transactional communication."
        )


def predict_message(
    model: Any,
    text: str,
    threshold: float = 0.50,
    message_type: str = "message"
) -> Dict[str, Any]:
    """
    Classify a single message with decision threshold control.

    Parameters
    ----------
    model : Pipeline
        Trained scikit-learn Pipeline.
    text : str
        Input message.
    threshold : float, default=0.50
        Decision cutoff for spam classification.
    message_type : str, default='message'
        'message', 'sms', or 'email'.

    Returns
    -------
    dict
        Structured prediction output.
    """
    is_valid, validation_msg = validate_message_input(text)
    if not is_valid:
        return {
            "is_valid": False,
            "error": validation_msg,
            "message_type": message_type,
            "predicted_label": None,
            "confidence": 0.0,
            "spam_probability": 0.0,
            "ham_probability": 0.0,
            "risk_level": "Unknown",
            "explanation": validation_msg,
            "threshold_used": threshold
        }

    classes = list(model.classes_)
    spam_idx = classes.index("spam") if "spam" in classes else 1
    ham_idx = classes.index("ham") if "ham" in classes else 0

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text])[0]
        spam_prob = float(probs[spam_idx])
        ham_prob = float(probs[ham_idx])
    elif hasattr(model, "decision_function"):
        import scipy.special
        dec = model.decision_function([text])[0]
        spam_prob = float(scipy.special.expit(dec))
        ham_prob = 1.0 - spam_prob
    else:
        raw_pred = model.predict([text])[0]
        spam_prob = 1.0 if raw_pred == "spam" else 0.0
        ham_prob = 1.0 - spam_prob

    # Apply decision threshold
    predicted_label = "spam" if spam_prob >= threshold else "ham"
    confidence = spam_prob if predicted_label == "spam" else ham_prob
    risk_level = determine_risk_level(spam_prob)
    explanation = generate_explanation(predicted_label, confidence, spam_prob, threshold, message_type)

    return {
        "is_valid": True,
        "error": None,
        "message_type": message_type,
        "message_text": text,
        "predicted_label": predicted_label,
        "confidence": round(confidence, 4),
        "spam_probability": round(spam_prob, 4),
        "ham_probability": round(ham_prob, 4),
        "threshold_used": round(threshold, 4),
        "risk_level": risk_level,
        "explanation": explanation
    }


def analyze_email(
    model: Any,
    subject: str = "",
    body: str = "",
    sender: Optional[str] = None,
    threshold: float = 0.50
) -> Dict[str, Any]:
    """
    Perform dedicated email threat classification by combining Subject, Sender, and Body,
    evaluating both statistical NLP models and email-specific threat heuristics.

    Parameters
    ----------
    model : Pipeline
        Trained classification pipeline.
    subject : str
        Email subject line.
    body : str
        Email body text.
    sender : str, optional
        Email sender address (From header).
    threshold : float, default=0.50
        Spam decision threshold.

    Returns
    -------
    dict
        Combined classification and email threat heuristic report.
    """
    email_components = []
    if subject and subject.strip():
        email_components.append(f"Subject: {subject.strip()}")
    if sender and sender.strip():
        email_components.append(f"From: {sender.strip()}")
    if body and body.strip():
        email_components.append(f"\n{body.strip()}")

    composite_email_text = "\n".join(email_components)

    # Base classification
    pred_res = predict_message(
        model,
        composite_email_text,
        threshold=threshold,
        message_type="email"
    )

    # Email-specific heuristic analysis
    heuristics: Dict[str, Any] = {
        "urgency_cues_found": [],
        "suspicious_sender_flag": False,
        "sender_notes": None,
        "url_count": len(re.findall(r"https?://|www\.", composite_email_text, re.IGNORECASE)),
        "risk_signals": []
    }

    # 1. Subject urgency check
    subj_lower = (subject or "").lower()
    for kw in URGENCY_KEYWORDS:
        if kw in subj_lower:
            heuristics["urgency_cues_found"].append(kw)

    if heuristics["urgency_cues_found"]:
        heuristics["risk_signals"].append(
            f"High-urgency keywords detected in Subject: {', '.join(heuristics['urgency_cues_found'])}"
        )

    # 2. Sender domain check
    if sender:
        sender_lower = sender.lower().strip()
        # Look for institutional impersonation inside public free email services
        free_domains = ["@gmail.com", "@yahoo.com", "@hotmail.com", "@outlook.com", "@aol.com"]
        institutional_keywords = ["bank", "support", "security", "paypal", "apple", "microsoft", "chase", "wells"]
        
        is_free_mail = any(sender_lower.endswith(fd) for fd in free_domains)
        has_institution_name = any(kw in sender_lower for kw in institutional_keywords)

        if is_free_mail and has_institution_name:
            heuristics["suspicious_sender_flag"] = True
            heuristics["sender_notes"] = "Institutional/service name detected on a public free webmail domain."
            heuristics["risk_signals"].append(
                f"Suspicious sender: Official corporate persona using free webmail ({sender})"
            )

        # Lookalike-domain check (looks at the domain only; official domains are exempt)
        domain = sender_lower.split("@")[-1].strip("> ")
        official = ["paypal.com", "microsoft.com", "apple.com", "google.com", "amazon.com"]
        is_official = any(domain == d or domain.endswith("." + d) for d in official)
        for pat in SUSPICIOUS_DOMAIN_PATTERNS:
            if not is_official and re.search(pat, domain):
                heuristics["suspicious_sender_flag"] = True
                heuristics["risk_signals"].append(f"Potential lookalike domain in sender ({sender})")
                break

    # 3. URL count check
    if heuristics["url_count"] >= 3:
        heuristics["risk_signals"].append(f"High density of embedded hyperlinks ({heuristics['url_count']} URLs detected)")

    pred_res["subject"] = subject
    pred_res["sender"] = sender
    pred_res["email_heuristics"] = heuristics

    return pred_res


def predict_batch(
    model: Any,
    data: Union[pd.DataFrame, str],
    text_column: str = "message",
    threshold: float = 0.50
) -> pd.DataFrame:
    """
    Run batch classification on a DataFrame or CSV filepath.

    Parameters
    ----------
    model : Pipeline
        Trained model pipeline.
    data : pd.DataFrame or str
        DataFrame or path to CSV file.
    text_column : str, default='message'
        Column name containing message text.
    threshold : float, default=0.50
        Spam decision threshold.

    Returns
    -------
    pd.DataFrame
        DataFrame augmented with classification columns:
        ['predicted_label', 'confidence', 'spam_probability', 'ham_probability', 'risk_level']
    """
    if isinstance(data, str):
        try:
            df = pd.read_csv(data)
        except Exception:
            df = pd.read_csv(data, encoding="latin-1")
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise ValueError("Data must be a pandas DataFrame or a valid file path string.")

    if df.empty:
        return df

    # Search for text column case-insensitively if not found
    target_col = None
    if text_column in df.columns:
        target_col = text_column
    else:
        for col in df.columns:
            if col.lower() in [text_column.lower(), "message", "text", "v2", "content", "body"]:
                target_col = col
                break

    if target_col is None:
        raise KeyError(
            f"Could not locate message column '{text_column}'. Available columns: {list(df.columns)}"
        )

    # Clean missing values in message column
    clean_series = df[target_col].fillna("").astype(str)

    classes = list(model.classes_)
    spam_idx = classes.index("spam") if "spam" in classes else 1
    ham_idx = classes.index("ham") if "ham" in classes else 0

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(clean_series)
        spam_probs = probs[:, spam_idx]
        ham_probs = probs[:, ham_idx]
    elif hasattr(model, "decision_function"):
        import scipy.special
        decs = model.decision_function(clean_series)
        spam_probs = scipy.special.expit(decs)
        ham_probs = 1.0 - spam_probs
    else:
        raw_preds = model.predict(clean_series)
        spam_probs = np.array([1.0 if p == "spam" else 0.0 for p in raw_preds])
        ham_probs = 1.0 - spam_probs

    predicted_labels = ["spam" if p >= threshold else "ham" for p in spam_probs]
    confidences = [
        round(float(sp if lbl == "spam" else hp), 4)
        for lbl, sp, hp in zip(predicted_labels, spam_probs, ham_probs)
    ]

    df["predicted_label"] = predicted_labels
    df["confidence"] = confidences
    df["spam_probability"] = [round(float(p), 4) for p in spam_probs]
    df["ham_probability"] = [round(float(p), 4) for p in ham_probs]
    df["risk_level"] = [determine_risk_level(p) for p in spam_probs]

    return df
