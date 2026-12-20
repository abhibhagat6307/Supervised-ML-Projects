"""Word-level explanation: which words pushed the spam score up?"""


def top_spam_words(model, text, n=5, max_words=300):
    """Remove each word in turn and see how much the spam probability drops."""
    words = text.split()[:max_words]
    if not words:
        return []
    spam_idx = list(model.classes_).index("spam")
    variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    probs = model.predict_proba(variants)[:, spam_idx]
    impact = {}
    for word, p in zip(words, probs[1:]):
        key = word.strip(".,!?:;()\"'").lower()
        if key:
            impact[key] = max(impact.get(key, 0.0), float(probs[0] - p))
    top = sorted(impact.items(), key=lambda x: x[1], reverse=True)[:n]
    return [(w, round(s, 3)) for w, s in top if s > 0]
