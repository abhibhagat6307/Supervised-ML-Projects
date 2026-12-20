"""One call that combines the model result, explanation, link warnings and advice."""
from scamshield.advice import build_advice
from scamshield.explain import top_spam_words
from scamshield.links import check_links
from scamshield.predict import analyze_email, predict_message

SENSITIVITY = {"Cautious": 0.30, "Balanced": 0.50, "Relaxed": 0.70}


def _extend(model, result):
    if not result["is_valid"]:
        result.update(top_words=[], link_issues=[], advice=[])
        return result
    text = result["message_text"]
    result["top_words"] = top_spam_words(model, text) if result["spam_probability"] >= 0.25 else []
    result["link_issues"] = check_links(text)
    result["advice"] = build_advice(text, result["predicted_label"], result["link_issues"])
    return result


def scan_message(model, text, threshold=0.50):
    return _extend(model, predict_message(model, text, threshold=threshold))


def scan_email(model, subject="", body="", sender=None, threshold=0.50):
    return _extend(model, analyze_email(model, subject=subject, body=body, sender=sender, threshold=threshold))
