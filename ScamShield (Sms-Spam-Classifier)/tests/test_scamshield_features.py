from scamshield.advice import build_advice
from scamshield.analyze import scan_message
from scamshield.explain import top_spam_words
from scamshield.links import check_links
from scamshield.models import build_nb_pipeline
from scamshield.config import ModelConfig


def small_model():
    X = ["free prize cash", "win free cash prize", "free gift prize now", "claim free cash",
         "see you at lunch", "lunch meeting today", "meeting at noon today", "see you at noon"]
    y = ["spam"] * 4 + ["ham"] * 4
    return build_nb_pipeline(ModelConfig(min_df=1)).fit(X, y)


def test_links_flags_shortener_and_ip():
    issues = check_links("Verify: http://bit.ly/x or http://192.168.1.5/login")
    text = " ".join(i["issue"] for i in issues)
    assert "shortened" in text and "number address" in text and len(issues) == 4


def test_links_official_domain_not_flagged_as_lookalike():
    assert not [i for i in check_links("https://www.paypal.com/help") if "official" in i["issue"]]
    assert [i for i in check_links("https://paypa1-secure.com/login") if "official" in i["issue"]]


def test_links_none():
    assert check_links("see you at lunch") == []


def test_top_words_finds_spam_word_not_ham_word():
    words = [w for w, _ in top_spam_words(small_model(), "free prize lunch")]
    assert "free" in words or "prize" in words
    assert "lunch" not in words


def test_advice_for_otp_spam():
    tips = build_advice("Your OTP is 4455, bank account blocked", "spam", [])
    assert any("OTP" in t for t in tips)


def test_scan_message_has_all_parts():
    r = scan_message(small_model(), "free cash prize http://bit.ly/x")
    for key in ("top_words", "link_issues", "advice", "predicted_label"):
        assert key in r
    assert r["link_issues"]
    assert scan_message(small_model(), "   ")["advice"] == []
