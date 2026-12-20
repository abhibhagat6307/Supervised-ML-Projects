"""Plain-language next steps, chosen by simple keyword rules."""
import re

RULES = [
    (r"\b(otp|one[- ]time|verification code|passcode|pin)\b",
     "Never share OTPs, PINs or passcodes, even with someone who says they are from your bank."),
    (r"\b(bank|account|card|kyc|blocked|suspended|verify)\b",
     "Don't use the details in the message. Open your bank's official app or call the number on your card."),
    (r"\b(won|prize|winner|reward|gift|lottery|claim)\b",
     "Real prizes don't ask for fees or personal details. Ignore it."),
    (r"\b(parcel|delivery|courier|package|shipment)\b",
     "Check delivery status in the courier's official app or website, not through this message."),
    (r"\b(refund|tax|invoice|payment)\b",
     "Check payments in your official account, not through links in a message."),
]


def build_advice(text, label, link_issues):
    if label != "spam":
        if link_issues:
            return ["No spam wording was found, but the link has warning signs. "
                    "Don't open it unless you are sure who sent it."]
        return ["No spam signs found. If you are unsure, check with the sender "
                "through a number or app you trust."]
    lowered = (text or "").lower()
    tips = [tip for pattern, tip in RULES if re.search(pattern, lowered)][:3]
    if link_issues:
        tips.append("Don't tap the links in this message.")
    tips.append("Don't reply or call numbers in the message. Block the sender and report it.")
    return tips
