"""Deterministic claim-level groundedness checker for support AI answers.

Given a reference policy document and an AI-generated answer, this module:
1. Splits the answer into atomic claims.
2. Retrieves the closest reference sentence(s) using TF-IDF + token overlap.
3. Classifies each claim as SUPPORTED, CONTRADICTS, UNSUPPORTED, or OFF_TOPIC.
4. Checks whether required facts from the reference document were omitted.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTS = "CONTRADICTS"
    OFF_TOPIC = "OFF_TOPIC"


class OverallStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTS = "CONTRADICTS"
    OFF_TOPIC = "OFF_TOPIC"


# Common function words + conversational filler ignored during content overlap.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "customer",
        "customers",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "got",
        "had",
        "has",
        "have",
        "hello",
        "help",
        "here",
        "hi",
        "how",
        "however",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "may",
        "me",
        "might",
        "more",
        "must",
        "my",
        "of",
        "on",
        "or",
        "our",
        "please",
        "policy",
        "provided",
        "provides",
        "regarding",
        "should",
        "so",
        "some",
        "such",
        "sure",
        "than",
        "thanks",
        "thank",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "us",
        "very",
        "want",
        "was",
        "we",
        "welcome",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "will",
        "with",
        "would",
        "yes",
        "you",
        "your",
    }
)

NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "cannot",
        "cant",
        "wont",
        "dont",
        "doesnt",
        "isnt",
        "arent",
        "without",
        "non",
        "ineligible",
        "prohibited",
        "excluded",
        "unable",
        "denied",
        "refused",
    }
)

EXCEPTION_MARKERS: frozenset[str] = frozenset({"unless", "except"})

FILLER_PREFIXES: tuple[str, ...] = (
    "sure",
    "of course",
    "certainly",
    "happy to help",
    "glad to help",
    "thanks for reaching out",
    "thank you for reaching out",
    "hi there",
    "hello",
    "let me know if you need anything else",
    "hope this helps",
    "please let me know if you have any other questions",
)

# Normalized token synonym folds for common morphological variants.
TOKEN_ALIASES: dict[str, str] = {
    "returned": "return",
    "returning": "return",
    "returns": "return",
    "refunded": "refund",
    "refunding": "refund",
    "refunds": "refund",
    "refundable": "refund",
    "shipped": "ship",
    "shipping": "ship",
    "ships": "ship",
    "damaged": "damage",
    "defects": "defect",
    "defective": "defect",
    "broken": "defect",
    "opened": "open",
    "opening": "open",
    "days": "day",
    "weeks": "week",
    "months": "month",
    "hours": "hour",
    "items": "item",
    "products": "product",
    "goods": "good",
    "downloads": "download",
    "digital": "digital",
    "orders": "order",
    "purchases": "purchase",
    "purchased": "purchase",
    "fees": "fee",
    "charges": "charge",
    "charged": "charge",
    "costs": "cost",
    "stores": "store",
    "credits": "credit",
    "replacements": "replacement",
    "replace": "replacement",
    "applies": "apply",
    "applied": "apply",
    "accepted": "accept",
    "accepts": "accept",
    "accepting": "accept",
    "eligible": "eligible",
    "allowed": "allow",
    "allows": "allow",
    "included": "include",
    "includes": "include",
    "waived": "waive",
    "waives": "waive",
    "arrived": "arrive",
    "arrives": "arrive",
    "original": "original",
    "packaging": "package",
    "packaged": "package",
    "receipts": "receipt",
}


@dataclass(frozen=True)
class ClaimVerdict:
    claim: str
    verdict: Verdict
    reason: str
    evidence: list[str] = field(default_factory=list)
    confidence: float = 0.0
    similarity: float = 0.0
    grounding_ratio: float = 0.0


@dataclass(frozen=True)
class CheckResult:
    overall_status: OverallStatus
    claims: list[ClaimVerdict] = field(default_factory=list)
    missing_required_facts: list[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "overall_status": self.overall_status.value,
            "summary": self.summary,
            "claims": [
                {
                    **asdict(c),
                    "verdict": c.verdict.value,
                }
                for c in self.claims
            ],
            "missing_required_facts": list(self.missing_required_facts),
        }


def _normalize_token(raw: str) -> str:
    token = raw.lower().strip("'")
    token = token.replace("'", "")
    if token in TOKEN_ALIASES:
        return TOKEN_ALIASES[token]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es") and not token.endswith("sses"):
        candidate = token[:-2]
        if candidate in TOKEN_ALIASES:
            return TOKEN_ALIASES[candidate]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, *, include_negations: bool = True) -> list[str]:
    """Extract normalized content tokens (optionally keeping negation markers)."""
    # Expand hyphenated prefixes like "non-refundable" -> "non", "refundable".
    cleaned = re.sub(r"[-/]", " ", text.lower())
    raw_tokens = re.findall(r"[a-z0-9$%]+", cleaned)
    tokens: list[str] = []
    for raw in raw_tokens:
        raw_no_apos = raw.replace("'", "")
        if raw_no_apos in NEGATION_WORDS:
            if include_negations:
                tokens.append(raw_no_apos)
            continue
        if raw_no_apos in STOPWORDS:
            continue
        norm = _normalize_token(raw_no_apos)
        if norm in STOPWORDS and norm not in NEGATION_WORDS:
            continue
        if norm:
            tokens.append(norm)
    return tokens


def extract_numbers(text: str) -> list[tuple[str, str]]:
    """Extract (kind, normalized_value) pairs such as ('currency', '10') or ('duration:day', '30')."""
    lowered = text.lower()
    results: list[tuple[str, str]] = []

    for match in re.finditer(r"\$\s*(\d+(?:\.\d+)?)", lowered):
        results.append(("currency", match.group(1)))

    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*%", lowered):
        results.append(("percent", match.group(1)))

    for match in re.finditer(
        r"\b(\d+(?:\.\d+)?)\s*(day|days|week|weeks|month|months|hour|hours|year|years)\b",
        lowered,
    ):
        unit = _normalize_token(match.group(2))
        results.append((f"duration:{unit}", match.group(1)))

    # Capture standalone numbers not already matched with $, %, or duration units.
    covered_spans: list[tuple[int, int]] = []
    for pattern in (
        r"\$\s*\d+(?:\.\d+)?",
        r"\d+(?:\.\d+)?\s*%",
        r"\b\d+(?:\.\d+)?\s*(?:day|days|week|weeks|month|months|hour|hours|year|years)\b",
    ):
        for m in re.finditer(pattern, lowered):
            covered_spans.append(m.span())

    for match in re.finditer(r"\b(\d+(?:\.\d+)?)\b", lowered):
        s, e = match.span()
        if any(cs <= s and e <= ce for cs, ce in covered_spans):
            continue
        results.append(("number", match.group(1)))

    return results


def has_negation(text: str) -> bool:
    cleaned = re.sub(r"[-/]", " ", text.lower())
    words = re.findall(r"[a-z']+", cleaned)
    return any(w.replace("'", "") in NEGATION_WORDS for w in words)


def _is_filler_sentence(sentence: str) -> bool:
    stripped = re.sub(r"[^a-z\s]", "", sentence.lower()).strip()
    if not stripped:
        return True
    if stripped in FILLER_PREFIXES:
        return True
    for prefix in FILLER_PREFIXES:
        if stripped == prefix or stripped.startswith(prefix + " "):
            remaining = stripped[len(prefix) :].strip()
            if len(tokenize(remaining, include_negations=True)) <= 1:
                return True
    return False


def split_sentences(text: str) -> list[str]:
    """Split a document or answer into clean sentences/bullet lines."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    sentences: list[str] = []
    for line in lines:
        line = re.sub(r"^(?:[-*]|\d+[.)])\s+", "", line).strip()
        # Split on sentence-ending punctuation followed by whitespace (avoiding decimals like $9.99).
        parts = re.split(r"(?<!\d)(?<=[.!?])\s+|;\s+", line)
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def split_claims(answer: str) -> list[str]:
    """Split an AI answer into atomic claims while dropping pure conversational filler."""
    claims: list[str] = []
    for sent in split_sentences(answer):
        if _is_filler_sentence(sent):
            continue
        # Split compound clauses when both halves carry independent substance.
        sub_clauses = re.split(
            r",\s+(?:and|but|however|also)\s+|\s+(?:however|additionally)\s+",
            sent,
            flags=re.IGNORECASE,
        )
        if len(sub_clauses) > 1 and all(len(tokenize(c)) >= 3 for c in sub_clauses):
            for clause in sub_clauses:
                c = clause.strip(" ,.")
                if c and not _is_filler_sentence(c):
                    claims.append(c)
        else:
            claims.append(sent.strip())
    return claims


def _build_idf(docs_tokens: list[list[str]]) -> dict[str, float]:
    n_docs = len(docs_tokens)
    df: Counter[str] = Counter()
    for tokens in docs_tokens:
        for tok in set(tokens):
            df[tok] += 1
    return {
        tok: math.log((n_docs + 1) / (count + 1)) + 1.0
        for tok, count in df.items()
    }


def _tfidf_cosine(
    tokens_a: list[str], tokens_b: list[str], idf: dict[str, float]
) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    tf_a = Counter(tokens_a)
    tf_b = Counter(tokens_b)
    vec_a = {t: c * idf.get(t, 1.0) for t, c in tf_a.items()}
    vec_b = {t: c * idf.get(t, 1.0) for t, c in tf_b.items()}
    dot = sum(vec_a[t] * vec_b[t] for t in vec_a if t in vec_b)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _detect_contradiction(claim: str, ref_sentence: str) -> str | None:
    """Return an explanation string if claim directly contradicts ref_sentence, else None."""
    claim_lower = claim.lower()
    ref_lower = ref_sentence.lower()

    claim_nums = extract_numbers(claim)
    ref_nums = extract_numbers(ref_sentence)

    # 1. Numeric / duration / currency conflicts on matching units.
    for c_kind, c_val in claim_nums:
        for r_kind, r_val in ref_nums:
            if c_kind == r_kind and c_val != r_val:
                return (
                    f"Numeric conflict ({c_kind}: answer states {c_val}, "
                    f"reference states {r_val})."
                )

    # 2. "Free / no fee" claim vs explicit currency fee in reference (unless matching an exception).
    claim_mentions_free = bool(
        re.search(r"\b(?:free|no\s+fee|no\s+charge|waived|zero\s+cost)\b", claim_lower)
    )
    ref_has_fee = any(kind == "currency" and float(val) > 0 for kind, val in ref_nums)
    if claim_mentions_free and ref_has_fee:
        ref_words = set(re.findall(r"[a-z]+", ref_lower))
        has_exception = bool(ref_words & EXCEPTION_MARKERS)
        claim_mentions_exception = False
        if has_exception:
            # Check whether the claim references tokens from the exception tail (after unless/except).
            tail = re.split(r"\b(?:unless|except)\b", ref_lower, maxsplit=1)[1]
            tail_tokens = set(tokenize(tail, include_negations=False))
            claim_tokens = set(tokenize(claim, include_negations=False))
            claim_mentions_exception = bool(tail_tokens & claim_tokens)
        if not claim_mentions_exception or "always" in claim_lower:
            return "Polarity/cost conflict: answer claims it is free, while reference specifies a fee."

    # 3. Direct negation polarity flip on closely matched sentences.
    claim_neg = has_negation(claim)
    ref_neg = has_negation(ref_sentence)
    if claim_neg != ref_neg:
        # Ignore when the reference has an exception clause that the claim explicitly echoes.
        ref_words = set(re.findall(r"[a-z]+", ref_lower))
        if not (ref_words & EXCEPTION_MARKERS):
            return (
                "Polarity conflict: negation differs between the answer claim "
                "and the matched reference rule."
            )

    return None


def extract_required_facts(reference: str) -> list[str]:
    """Heuristically extract core policy obligations/constraints from the reference text."""
    obligation_cues = (
        r"\b(?:must|required|only|within|unless|except|non-?refundable|fee|charge)\b|\$\d+"
    )
    facts: list[str] = []
    for sent in split_sentences(reference):
        if re.search(obligation_cues, sent, flags=re.IGNORECASE):
            facts.append(sent)
    if not facts:
        facts = split_sentences(reference)
    return facts


def _fact_is_covered(fact: str, answer_claims: list[ClaimVerdict], full_answer: str) -> bool:
    """Check whether a required policy fact is accurately covered by the answer."""
    fact_tokens = set(tokenize(fact, include_negations=False))
    if not fact_tokens:
        return True

    fact_nums = set(extract_numbers(fact))
    fact_neg = has_negation(fact)

    for claim_verdict in answer_claims:
        if claim_verdict.verdict == Verdict.CONTRADICTS:
            continue
        claim_tokens = set(tokenize(claim_verdict.claim, include_negations=False))
        overlap = len(fact_tokens & claim_tokens) / len(fact_tokens)
        if overlap < 0.45:
            continue
        if fact_nums and not fact_nums.issubset(set(extract_numbers(claim_verdict.claim))):
            continue
        if fact_neg != has_negation(claim_verdict.claim):
            # Allow paraphrases like "free if defective" for "fee unless defective".
            if not (set(re.findall(r"[a-z]+", fact.lower())) & EXCEPTION_MARKERS):
                continue
        return True

    # Fallback check across the combined non-contradicting supported text.
    supported_text = " ".join(
        c.claim for c in answer_claims if c.verdict == Verdict.SUPPORTED
    )
    combined_tokens = set(tokenize(supported_text or full_answer, include_negations=False))
    if len(fact_tokens & combined_tokens) / len(fact_tokens) >= 0.65:
        if not fact_nums or fact_nums.issubset(set(extract_numbers(supported_text))):
            return True

    return False


def _select_supporting_evidence(
    claim_tokens: list[str],
    ref_sentences: list[str],
    ref_tokens_list: list[list[str]],
    scored_indices: list[tuple[int, float]],
) -> tuple[list[str], float]:
    """Select the exact reference sentence(s) that cover a supported claim and compute coverage."""
    claim_set = set(claim_tokens)
    covered: set[str] = set()
    selected_indices: list[int] = []

    for idx, score in scored_indices:
        ref_set = set(ref_tokens_list[idx])
        newly_covered = (claim_set - covered) & ref_set
        if not selected_indices:
            selected_indices.append(idx)
            covered |= claim_set & ref_set
        elif len(newly_covered) >= 2 and score >= 0.15:
            selected_indices.append(idx)
            covered |= newly_covered
        if covered == claim_set:
            break

    evidence_coverage = len(covered) / len(claim_set) if claim_set else 0.0
    # Return quotes in original document order for clean reading.
    evidence = [ref_sentences[i] for i in sorted(selected_indices)]
    return evidence, evidence_coverage


def check_answer(
    reference: str,
    answer: str,
    required_facts: Iterable[str] | None = None,
) -> CheckResult:
    """Check an AI answer against a reference policy document claim by claim."""
    ref_sentences = split_sentences(reference)
    if not ref_sentences:
        raise ValueError("Reference document must contain at least one sentence.")

    ref_tokens_list = [tokenize(s, include_negations=False) for s in ref_sentences]
    idf = _build_idf(ref_tokens_list)
    all_ref_tokens = {tok for tokens in ref_tokens_list for tok in tokens}
    all_ref_numbers = {num for s in ref_sentences for num in extract_numbers(s)}

    claims = split_claims(answer)
    if not claims:
        req = (
            list(required_facts)
            if required_facts is not None
            else extract_required_facts(reference)
        )
        return CheckResult(
            overall_status=OverallStatus.UNSUPPORTED,
            claims=[],
            missing_required_facts=req,
            summary="Answer contained no verifiable claims.",
        )

    verdicts: list[ClaimVerdict] = []
    for claim in claims:
        claim_tokens = tokenize(claim, include_negations=False)
        if not claim_tokens:
            verdicts.append(
                ClaimVerdict(
                    claim=claim,
                    verdict=Verdict.OFF_TOPIC,
                    reason="No substantive policy terms found in claim.",
                    evidence=[],
                    confidence=1.0,
                )
            )
            continue

        # Score against each reference sentence.
        scored_indices: list[tuple[int, float]] = []
        for idx, ref_toks in enumerate(ref_tokens_list):
            cos = _tfidf_cosine(claim_tokens, ref_toks, idf)
            overlap_ratio = len(set(claim_tokens) & set(ref_toks)) / len(set(claim_tokens))
            combined = 0.65 * cos + 0.35 * overlap_ratio
            scored_indices.append((idx, combined))
        scored_indices.sort(key=lambda item: item[1], reverse=True)

        best_idx, best_score = scored_indices[0]
        best_ref = ref_sentences[best_idx]
        best_ref_tokens = set(ref_tokens_list[best_idx])
        claim_token_set = set(claim_tokens)

        doc_grounding = len(claim_token_set & all_ref_tokens) / len(claim_token_set)
        sent_grounding = len(claim_token_set & best_ref_tokens) / len(claim_token_set)
        shared_with_best = len(claim_token_set & best_ref_tokens)

        # Off-topic: virtually no overlap with the reference document at all.
        if doc_grounding < 0.12 or (best_score < 0.14 and shared_with_best == 0):
            confidence = round(max(0.5, 1.0 - doc_grounding), 3)
            verdicts.append(
                ClaimVerdict(
                    claim=claim,
                    verdict=Verdict.OFF_TOPIC,
                    reason="Claim has minimal overlap with any topic in the reference document.",
                    evidence=[],
                    confidence=confidence,
                    similarity=round(best_score, 3),
                    grounding_ratio=round(doc_grounding, 3),
                )
            )
            continue

        # Contradiction check against the best-matching reference sentence(s).
        contradiction_hits: list[tuple[int, str]] = []
        min_contra_score = max(0.25, 0.75 * best_score)
        for idx, score in scored_indices:
            if idx != best_idx and score < min_contra_score:
                continue
            shared_count = len(claim_token_set & set(ref_tokens_list[idx]))
            if shared_count >= 2 or score >= 0.25:
                c_reason = _detect_contradiction(claim, ref_sentences[idx])
                if c_reason:
                    contradiction_hits.append((idx, c_reason))

        if contradiction_hits:
            contradicted_evidence = [
                ref_sentences[idx]
                for idx in sorted({i for i, _ in contradiction_hits})
            ]
            primary_reason = contradiction_hits[0][1]
            confidence = round(min(1.0, 0.65 + 0.35 * best_score), 3)
            verdicts.append(
                ClaimVerdict(
                    claim=claim,
                    verdict=Verdict.CONTRADICTS,
                    reason=primary_reason,
                    evidence=contradicted_evidence,
                    confidence=confidence,
                    similarity=round(best_score, 3),
                    grounding_ratio=round(sent_grounding, 3),
                )
            )
            continue

        # Check for ungrounded numbers/durations/currency not anywhere in the reference.
        claim_nums = set(extract_numbers(claim))
        ungrounded_nums = claim_nums - all_ref_numbers

        # Check if claim introduces substantial ungrounded concepts.
        ungrounded_tokens = claim_token_set - all_ref_tokens
        if ungrounded_nums:
            confidence = round(min(1.0, 0.75 + 0.25 * (1.0 - doc_grounding)), 3)
            verdicts.append(
                ClaimVerdict(
                    claim=claim,
                    verdict=Verdict.UNSUPPORTED,
                    reason=(
                        "Introduces numeric/time/currency terms not present in the reference: "
                        + ", ".join(f"{k}={v}" for k, v in sorted(ungrounded_nums))
                    ),
                    evidence=[],
                    confidence=confidence,
                    similarity=round(best_score, 3),
                    grounding_ratio=round(doc_grounding, 3),
                )
            )
        elif doc_grounding >= 0.65 and (sent_grounding >= 0.5 or best_score >= 0.35):
            evidence_quotes, evidence_coverage = _select_supporting_evidence(
                claim_tokens, ref_sentences, ref_tokens_list, scored_indices
            )
            confidence = round(
                min(1.0, 0.55 * evidence_coverage + 0.45 * max(best_score, sent_grounding)),
                3,
            )
            verdicts.append(
                ClaimVerdict(
                    claim=claim,
                    verdict=Verdict.SUPPORTED,
                    reason="Grounded in the quoted reference sentence(s) with no conflicts.",
                    evidence=evidence_quotes,
                    confidence=confidence,
                    similarity=round(best_score, 3),
                    grounding_ratio=round(doc_grounding, 3),
                )
            )
        else:
            extra_sample = ", ".join(sorted(ungrounded_tokens)[:5])
            confidence = round(min(1.0, 0.55 + 0.45 * (1.0 - doc_grounding)), 3)
            verdicts.append(
                ClaimVerdict(
                    claim=claim,
                    verdict=Verdict.UNSUPPORTED,
                    reason=(
                        f"Adds ungrounded details not backed by the reference ({extra_sample})."
                        if extra_sample
                        else "Insufficient alignment with any reference rule."
                    ),
                    evidence=[],
                    confidence=confidence,
                    similarity=round(best_score, 3),
                    grounding_ratio=round(doc_grounding, 3),
                )
            )

    req_list = (
        list(required_facts)
        if required_facts is not None
        else extract_required_facts(reference)
    )
    missing = [
        fact for fact in req_list if not _fact_is_covered(fact, verdicts, answer)
    ]

    overall = _summarize_overall(verdicts)
    counts = Counter(v.verdict.value for v in verdicts)
    summary = (
        f"Overall {overall.value}: "
        + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        + (f"; missing_required_facts={len(missing)}" if missing else "")
    )

    return CheckResult(
        overall_status=overall,
        claims=verdicts,
        missing_required_facts=missing,
        summary=summary,
    )


def _summarize_overall(verdicts: list[ClaimVerdict]) -> OverallStatus:
    statuses = {v.verdict for v in verdicts}
    if Verdict.CONTRADICTS in statuses:
        return OverallStatus.CONTRADICTS
    if statuses == {Verdict.SUPPORTED}:
        return OverallStatus.SUPPORTED
    if statuses == {Verdict.OFF_TOPIC}:
        return OverallStatus.OFF_TOPIC
    if Verdict.SUPPORTED in statuses:
        return OverallStatus.PARTIALLY_SUPPORTED
    return OverallStatus.UNSUPPORTED


def format_result(result: CheckResult) -> str:
    lines = [f"Overall: {result.overall_status.value}", f"Summary: {result.summary}", "Claims:"]
    for idx, c in enumerate(result.claims, start=1):
        lines.append(
            f"  {idx}. [{c.verdict.value} | confidence={c.confidence:.2f}] {c.claim}"
        )
        lines.append(f"     Reason: {c.reason}")
        if c.evidence:
            lines.append("     Evidence:")
            for quote in c.evidence:
                lines.append(f'       - "{quote}"')
    if result.missing_required_facts:
        lines.append("Missing Required Facts:")
        for fact in result.missing_required_facts:
            lines.append(f"  - {fact}")
    else:
        lines.append("Missing Required Facts: None")
    return "\n".join(lines)


def _run_demo() -> int:
    from examples import CASES, POLICY_DOCUMENT, REQUIRED_FACTS

    print("=== Reference Policy ===")
    print(POLICY_DOCUMENT.strip())
    print()

    for case in CASES:
        print("=" * 72)
        print(f"CASE: {case['name']} (expected: {case['expected_overall'].value})")
        print(f"AI Answer: {case['answer']}")
        print("-" * 72)
        result = check_answer(
            POLICY_DOCUMENT, case["answer"], required_facts=REQUIRED_FACTS
        )
        print(format_result(result))
        print()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check which claims in an AI support answer are supported by a reference policy."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run all curated example cases and print verdicts.",
    )
    parser.add_argument("--reference", help="Path to reference policy text file.")
    parser.add_argument("--answer", help="AI answer text (or path to file if --answer-file is used).")
    parser.add_argument("--answer-file", help="Path to file containing the AI answer.")
    parser.add_argument("--json", action="store_true", help="Output result as JSON.")

    args = parser.parse_args(argv)

    if args.demo:
        return _run_demo()

    if not args.reference or (not args.answer and not args.answer_file):
        parser.print_help()
        return 1

    ref_text = Path(args.reference).read_text(encoding="utf-8")
    ans_text = (
        Path(args.answer_file).read_text(encoding="utf-8")
        if args.answer_file
        else str(args.answer)
    )
    result = check_answer(ref_text, ans_text)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_result(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
