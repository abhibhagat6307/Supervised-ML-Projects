"""Link checker: inspects link TEXT only. It never opens a link."""
import ipaddress
import re
from urllib.parse import urlparse

SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "is.gd", "cutt.ly", "goo.gl", "ow.ly", "rb.gy"}
RISKY_ENDINGS = (".xyz", ".top", ".click", ".buzz", ".icu", ".live")
BRANDS = {"paypal": "paypal.com", "microsoft": "microsoft.com", "apple": "apple.com",
          "google": "google.com", "amazon": "amazon.com", "netflix": "netflix.com"}

_PATTERN = re.compile(
    r"(?:https?://|www\.)\S+|\b(?:%s)/\S*" % "|".join(re.escape(s) for s in SHORTENERS),
    re.IGNORECASE,
)
_DIGIT_TRICKS = str.maketrans("01345", "oleas")  # paypa1 -> paypal


def check_links(text):
    """Return a list of {"link", "issue"} warnings found in the text."""
    found, seen = [], set()
    for raw in _PATTERN.findall(text or ""):
        link = raw.rstrip(".,!?;:)\"'")
        full = link if "://" in link else "//" + link
        try:
            parts = urlparse(full)
            host = (parts.hostname or "").lower().removeprefix("www.")
        except ValueError:
            issues = ["badly formed link"]
            host, parts = "", None
        else:
            issues = []
            if host in SHORTENERS:
                issues.append("shortened link hides the real destination")
            if parts.scheme.lower() == "http":
                issues.append("not encrypted (http, not https)")
            if parts.username:
                issues.append("contains '@', which can disguise the real website")
            try:
                ipaddress.ip_address(host)
                issues.append("uses a number address instead of a website name")
            except ValueError:
                pass
            if host.endswith(RISKY_ENDINGS):
                issues.append("uses an ending often seen in scam sites")
            norm = host.translate(_DIGIT_TRICKS)
            for brand, official in BRANDS.items():
                if brand in norm and not (host == official or host.endswith("." + official)):
                    issues.append(f"mentions '{brand}' but is not the official {official}")
                    break
        for issue in issues:
            if (link, issue) not in seen:
                seen.add((link, issue))
                found.append({"link": link, "issue": issue})
    return found
