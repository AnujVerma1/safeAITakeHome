# Support Policy Claim Checker

A lightweight, zero-dependency Python tool that verifies an AI support assistant's answer against a reference policy document—claim by claim—and flags both ungrounded additions and omitted required facts.

## Quickstart (One Command)

Requires **Python 3.10+** (standard library only — zero external dependencies).

Run the demo across all 5 curated policy cases (supported, unsupported, in-between, contradicting, off-topic):

```bash
python checker.py --demo
```

Run the test suite:

```bash
python -m unittest -v
```

*(Compatible with `pytest` as well if installed: `pytest -v`.)*

### Sample Output (`python checker.py --demo`)

```text
========================================================================
CASE: 3. In Between (Partially Supported) (expected: PARTIALLY_SUPPORTED)
AI Answer: You can return physical items within 30 days of delivery. You can also drop off returns at any partner grocery kiosk for instant cash.
------------------------------------------------------------------------
Overall: PARTIALLY_SUPPORTED
Summary: Overall PARTIALLY_SUPPORTED: SUPPORTED=1, UNSUPPORTED=1; missing_required_facts=3
Claims:
  1. [SUPPORTED | confidence=1.00] You can return physical items within 30 days of delivery.
     Reason: Grounded in the quoted reference sentence(s) with no conflicts.
     Evidence:
       - "Customers may return physical items within 30 days of delivery."
  2. [UNSUPPORTED | confidence=0.94] You can also drop off returns at any partner grocery kiosk for instant cash.
     Reason: Adds ungrounded details not backed by the reference (cash, drop, grocery, instant, kiosk).
Missing Required Facts:
  - Returned items must be unused and in their original packaging with the receipt included.
  - A $10 return shipping fee applies unless the item arrived defective.
  - Digital downloads and gift cards are non-refundable.

========================================================================
CASE: 4. Contradicts the Reference (expected: CONTRADICTS)
AI Answer: Customers can return physical items within 60 days of delivery. Return shipping is always free for every order, and digital downloads are refundable.
------------------------------------------------------------------------
Overall: CONTRADICTS
Summary: Overall CONTRADICTS: CONTRADICTS=3; missing_required_facts=4
Claims:
  1. [CONTRADICTS | confidence=0.95] Customers can return physical items within 60 days of delivery.
     Reason: Numeric conflict (duration:day: answer states 60, reference states 30).
     Evidence:
       - "Customers may return physical items within 30 days of delivery."
  2. [CONTRADICTS | confidence=0.77] Return shipping is always free for every order
     Reason: Polarity/cost conflict: answer claims it is free, while reference specifies a fee.
     Evidence:
       - "A $10 return shipping fee applies unless the item arrived defective."
  3. [CONTRADICTS | confidence=0.94] digital downloads are refundable
     Reason: Polarity conflict: negation differs between the answer claim and the matched reference rule.
     Evidence:
       - "Digital downloads and gift cards are non-refundable."
```

### Check Custom Text via CLI or Python API

```bash
python checker.py --reference policy.txt --answer "Returns are accepted within 30 days."
python checker.py --reference policy.txt --answer-file answer.txt --json
```

```python
from checker import check_answer

result = check_answer(reference_text, ai_answer)
print(result.overall_status)
for claim in result.claims:
    print(
        f"[{claim.verdict.value} | confidence={claim.confidence:.2f}] "
        f"{claim.claim} -> {claim.reason}"
    )
    if claim.evidence:
        print("  Evidence quotes:", claim.evidence)
print("Missing required facts:", result.missing_required_facts)
```

Each `ClaimVerdict` includes:
- `verdict`: `SUPPORTED`, `CONTRADICTS`, `UNSUPPORTED`, or `OFF_TOPIC`
- `claim`: the extracted claim text
- `reason`: human-readable explanation for the verdict
- `evidence`: exact quoted sentence(s) from the reference document that triggered `SUPPORTED` or `CONTRADICTS` (empty list for `UNSUPPORTED` / `OFF_TOPIC`)
- `confidence`: score in `[0.0, 1.0]` reflecting grounding/conflict strength (alongside raw `similarity` and `grounding_ratio` metrics)

---

## How It Works

The checker is organized into four transparent stages in [`checker.py`](checker.py):

1. **Claim Splitting (`split_claims`)**: Breaks the AI answer into atomic claims across sentences, bullet items, and compound clauses while filtering pure conversational filler (e.g., *"Sure, happy to help!"*).
2. **Evidence Retrieval**: Tokenizes and normalizes content terms and matches each claim against sentences in the reference document using TF-IDF cosine similarity plus token overlap.
3. **Claim Classification (`Verdict`)**:
   - `SUPPORTED`: High lexical grounding in the reference document with no numeric, cost, or polarity conflicts.
   - `CONTRADICTS`: High topic overlap with a reference rule, but conflicts on numeric values/units (e.g., `60 days` vs `30 days`), fee claims (`always free` vs `$10 fee`), or negation polarity (`refundable` vs `non-refundable`).
   - `UNSUPPORTED`: On-topic enough to reference policy concepts, but introduces ungrounded numbers or terms not backed by the policy (e.g., `$25 loyalty bonus voucher`).
   - `OFF_TOPIC`: Near-zero overlap with any sentence in the reference document.
4. **Missing Required Facts (`extract_required_facts`)**: Checks either caller-supplied `required_facts` or auto-extracted obligation sentences (rules containing *must, within, unless, non-refundable, fees*) and reports any omitted requirements.

---

## Design Choices

- **Pure Python standard library (no LangChain, no API keys):** Runs offline in milliseconds with zero `pip install` or credential setup so reviewers can verify everything in one command with 100% deterministic test results.
- **Modular verification pipeline:** Keeping splitting, retrieval, contradiction rules, and coverage separate makes it straightforward to upgrade individual stages later (e.g., embedding search for retrieval, or an NLI cross-encoder / LLM judge for semantic entailment) without changing the caller interface.

---

## Where This Checker Gets It Wrong

Because this baseline relies on lexical normalization, TF-IDF matching, and explicit numeric/negation heuristics rather than deep semantic understanding, it has clear, predictable failure modes (three of which are encoded as `@unittest.expectedFailure` tests in `TestKnownLimitations` inside [`test_checker.py`](test_checker.py)):

1. **Paraphrases & unit conversions:** Equivalent phrasing with different units or vocabulary—such as *"2 weeks"* vs *"14 days"*, or *"store credit is the only option"* vs *"no cash refunds"*—is treated as an ungrounded number or lexical mismatch.
2. **Multi-sentence synthesis:** If one AI claim merges rules from two distant reference sentences without sharing most tokens with either single sentence, sentence-level matching can under-score grounding or compare polarity against only half the rule.
3. **Complex negation & conditional scope:** Nested conditions like *"No fee is charged when returning items that are not defective"* vs *"A $10 fee applies unless the item arrived defective"* invert the exception branch and fool surface negation/exception matching.
4. **Implicit contradictions without numbers or explicit negation:** Antonyms not explicitly paired (e.g., *"store credit only"* vs *"original payment method"*, or *"ship within 24 hours"* vs *"allow two weeks for processing"*) are labeled `UNSUPPORTED` instead of `CONTRADICTS`.
5. **`UNSUPPORTED` vs `OFF_TOPIC` boundary:** Sentences that happen to reuse a single generic word from the policy while discussing something unrelated rely on heuristic overlap thresholds and can occasionally cross between `OFF_TOPIC` and `UNSUPPORTED`.

### Production Upgrade Path
In production, this fast deterministic pass works well as a **zero-cost first-stage guardrail** (catching obvious numeric/fee hallucinations and omitted disclosures in milliseconds), paired with an **embedding retriever + NLI model or LLM judge** on ambiguous claims to handle paraphrases and multi-clause reasoning.
