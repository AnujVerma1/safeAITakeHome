"""Unit and scenario tests for the claim-level groundedness checker."""

import unittest

from checker import OverallStatus, Verdict, check_answer, split_claims
from examples import CASES, POLICY_DOCUMENT, REQUIRED_FACTS


class TestCuratedCases(unittest.TestCase):
    def test_all_curated_cases(self) -> None:
        for case in CASES:
            with self.subTest(case=case["name"]):
                result = check_answer(
                    POLICY_DOCUMENT,
                    case["answer"],
                    required_facts=REQUIRED_FACTS,
                )
                self.assertEqual(result.overall_status, case["expected_overall"])
                actual_verdicts = [c.verdict for c in result.claims]
                self.assertEqual(actual_verdicts, case["expected_claim_verdicts"])
                for claim_verdict in result.claims:
                    self.assertGreaterEqual(claim_verdict.confidence, 0.0)
                    self.assertLessEqual(claim_verdict.confidence, 1.0)
                    if claim_verdict.verdict in (Verdict.SUPPORTED, Verdict.CONTRADICTS):
                        self.assertTrue(claim_verdict.evidence)
                        for quote in claim_verdict.evidence:
                            self.assertIn(quote, POLICY_DOCUMENT)
                    else:
                        self.assertEqual(claim_verdict.evidence, [])
                if "expected_missing_facts" in case:
                    self.assertEqual(
                        result.missing_required_facts,
                        case["expected_missing_facts"],
                    )


class TestCheckerBehaviors(unittest.TestCase):
    def test_drops_conversational_filler(self) -> None:
        answer = (
            "Sure, happy to help! "
            "Customers may return physical items within 30 days of delivery. "
            "Hope this helps!"
        )
        claims = split_claims(answer)
        self.assertEqual(len(claims), 1)
        result = check_answer(POLICY_DOCUMENT, answer, required_facts=[])
        self.assertEqual(result.overall_status, OverallStatus.SUPPORTED)
        self.assertEqual([c.verdict for c in result.claims], [Verdict.SUPPORTED])

    def test_flags_missing_required_facts_when_answer_is_incomplete(self) -> None:
        partial_but_accurate = "Customers may return physical items within 30 days of delivery."
        result = check_answer(
            POLICY_DOCUMENT,
            partial_but_accurate,
            required_facts=REQUIRED_FACTS,
        )
        self.assertEqual(result.overall_status, OverallStatus.SUPPORTED)
        self.assertEqual(len(result.missing_required_facts), 3)
        self.assertIn(
            "Digital downloads and gift cards are non-refundable.",
            result.missing_required_facts,
        )

    def test_defective_exception_is_not_misflagged_as_contradiction(self) -> None:
        answer = "If the item arrived defective, the $10 return shipping fee does not apply."
        result = check_answer(POLICY_DOCUMENT, answer, required_facts=[])
        self.assertEqual(result.overall_status, OverallStatus.SUPPORTED)
        self.assertEqual([c.verdict for c in result.claims], [Verdict.SUPPORTED])

    def test_auto_extracts_required_facts_when_omitted(self) -> None:
        partial = "Customers may return physical items within 30 days of delivery."
        result = check_answer(POLICY_DOCUMENT, partial)
        self.assertGreaterEqual(len(result.missing_required_facts), 2)

    def test_supported_multi_clause_claim_quotes_all_evidence_sentences(self) -> None:
        result = check_answer(POLICY_DOCUMENT, CASES[0]["answer"], required_facts=REQUIRED_FACTS)
        first_claim = result.claims[0]
        self.assertEqual(first_claim.verdict, Verdict.SUPPORTED)
        self.assertEqual(
            first_claim.evidence,
            [
                "Customers may return physical items within 30 days of delivery.",
                "Returned items must be unused and in their original packaging with the receipt included.",
            ],
        )

    def test_to_dict_includes_auditable_evidence_and_confidence(self) -> None:
        result = check_answer(
            POLICY_DOCUMENT,
            "Customers can return physical items within 60 days of delivery.",
            required_facts=[],
        )
        payload = result.to_dict()
        claim_entry = payload["claims"][0]
        self.assertEqual(claim_entry["verdict"], "CONTRADICTS")
        self.assertEqual(
            claim_entry["evidence"],
            ["Customers may return physical items within 30 days of delivery."],
        )
        self.assertGreaterEqual(claim_entry["confidence"], 0.7)

    def test_empty_reference_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            check_answer("   ", "Returns are allowed within 30 days.")


class TestKnownLimitations(unittest.TestCase):
    """Executable examples of documented failure modes (see README.md)."""

    @unittest.expectedFailure
    def test_unit_conversion_2_weeks_vs_14_days(self) -> None:
        ref = "Customers may return physical items within 14 days of delivery."
        ans = "Customers may return physical items within 2 weeks of delivery."
        result = check_answer(ref, ans, required_facts=[])
        self.assertEqual(result.claims[0].verdict, Verdict.SUPPORTED)

    @unittest.expectedFailure
    def test_implicit_contradiction_without_numbers_or_negation(self) -> None:
        ref = "Approved refunds are issued to the original payment method within 5 business days."
        ans = "Approved refunds are issued as store credit only within 5 business days."
        result = check_answer(ref, ans, required_facts=[])
        self.assertEqual(result.claims[0].verdict, Verdict.CONTRADICTS)

    @unittest.expectedFailure
    def test_negated_exception_scope_inversion(self) -> None:
        ref = "A $10 return shipping fee applies unless the item arrived defective."
        ans = "No fee is charged when returning items that are not defective."
        result = check_answer(ref, ans, required_facts=[])
        self.assertEqual(result.claims[0].verdict, Verdict.CONTRADICTS)


if __name__ == "__main__":
    unittest.main()
