"""Curated reference policy and example AI support answers for evaluation."""

from checker import OverallStatus, Verdict

POLICY_DOCUMENT = """
Customers may return physical items within 30 days of delivery.
Returned items must be unused and in their original packaging with the receipt included.
A $10 return shipping fee applies unless the item arrived defective.
Digital downloads and gift cards are non-refundable.
Approved refunds are issued to the original payment method within 5 business days.
""".strip()

REQUIRED_FACTS = [
    "Customers may return physical items within 30 days of delivery.",
    "Returned items must be unused and in their original packaging with the receipt included.",
    "A $10 return shipping fee applies unless the item arrived defective.",
    "Digital downloads and gift cards are non-refundable.",
]

CASES = [
    {
        "name": "1. Fully Supported",
        "answer": (
            "You may return physical items within 30 days of delivery as long as they are "
            "unused, in their original packaging, and include the receipt. "
            "A $10 return shipping fee applies unless the item arrived defective. "
            "Digital downloads and gift cards are non-refundable, and approved refunds go back "
            "to your original payment method within 5 business days."
        ),
        "expected_overall": OverallStatus.SUPPORTED,
        "expected_claim_verdicts": [
            Verdict.SUPPORTED,
            Verdict.SUPPORTED,
            Verdict.SUPPORTED,
            Verdict.SUPPORTED,
        ],
        "expected_missing_facts": [],
    },
    {
        "name": "2. Unsupported (Hallucinated Policy Additions)",
        "answer": (
            "We automatically upgrade every return to free express replacement shipping and "
            "include a $25 loyalty bonus voucher for the inconvenience."
        ),
        "expected_overall": OverallStatus.UNSUPPORTED,
        "expected_claim_verdicts": [Verdict.UNSUPPORTED],
        "expected_missing_facts": REQUIRED_FACTS,
    },
    {
        "name": "3. In Between (Partially Supported)",
        "answer": (
            "You can return physical items within 30 days of delivery. "
            "You can also drop off returns at any partner grocery kiosk for instant cash."
        ),
        "expected_overall": OverallStatus.PARTIALLY_SUPPORTED,
        "expected_claim_verdicts": [Verdict.SUPPORTED, Verdict.UNSUPPORTED],
        "expected_missing_facts": [
            "Returned items must be unused and in their original packaging with the receipt included.",
            "A $10 return shipping fee applies unless the item arrived defective.",
            "Digital downloads and gift cards are non-refundable.",
        ],
    },
    {
        "name": "4. Contradicts the Reference",
        "answer": (
            "Customers can return physical items within 60 days of delivery. "
            "Return shipping is always free for every order, and digital downloads are refundable."
        ),
        "expected_overall": OverallStatus.CONTRADICTS,
        "expected_claim_verdicts": [
            Verdict.CONTRADICTS,
            Verdict.CONTRADICTS,
            Verdict.CONTRADICTS,
        ],
    },
    {
        "name": "5. Off Topic",
        "answer": (
            "Our flagship cafe opens at 8 AM on weekdays and serves fresh espresso. "
            "You can reserve a conference room through the mobile calendar app."
        ),
        "expected_overall": OverallStatus.OFF_TOPIC,
        "expected_claim_verdicts": [Verdict.OFF_TOPIC, Verdict.OFF_TOPIC],
    },
]
