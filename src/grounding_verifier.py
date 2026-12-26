"""
Abstention Gate & Claim-to-Citation Grounding Verifier

Core Anti-Hallucination Safeguards:
1. Abstention Gate: Blocks generation (returns `INSUFFICIENT_EVIDENCE`) when retrieval
   confidence (dense cosine score + query term coverage) falls below threshold.
2. Claim-to-Citation Auditor: Parses inline `[C1]`, `[C2]` citation markers in every
   claim sentence, verifies each cited ID exists, checks numeric/date fidelity against
   the cited chunk(s), and computes:
   - `grounding_score` (0–100)
   - `verified_claims`
   - `unsupported_claims`
   - `verdict` (`PASS` | `WARN` | `BLOCKED`)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

from .hybrid_retriever import RetrievalHit, tokenize


@dataclass
class ClaimCheck:
    sentence: str
    cited_ids: List[str]
    verified: bool
    reason: str


@dataclass
class GroundingAudit:
    abstained: bool
    grounding_score: float
    verdict: str  # PASS | WARN | BLOCKED
    verified_claims: List[ClaimCheck] = field(default_factory=list)
    unsupported_claims: List[ClaimCheck] = field(default_factory=list)
    note: str = ""


def should_abstain(
    hits: List[RetrievalHit],
    *,
    min_dense_score: float = 0.24,
    min_term_coverage: float = 0.34,
) -> tuple[bool, str]:
    """Return `(True, reason)` if retrieved evidence is too weak to answer safely."""
    if not hits:
        return True, "No matching passages retrieved from the knowledge base."

    top = hits[0]
    best_cov = max(h.term_coverage for h in hits)
    best_dense = max(h.dense_score for h in hits)

    if best_dense < min_dense_score and best_cov < min_term_coverage:
        return (
            True,
            f"INSUFFICIENT_EVIDENCE: max cosine={best_dense:.3f} (<{min_dense_score}), "
            f"max term coverage={best_cov:.2f} (<{min_term_coverage}).",
        )
    if best_cov < 0.25:
        return (
            True,
            f"INSUFFICIENT_EVIDENCE: query term coverage {best_cov:.2f} is below safe floor (0.25).",
        )
    if top.dense_score < min_dense_score * 0.72 and best_cov < 0.5:
        return (
            True,
            f"INSUFFICIENT_EVIDENCE: top semantic score {top.dense_score:.3f} too low for coverage {best_cov:.2f}.",
        )
    return False, f"Evidence sufficient (top cosine={top.dense_score:.3f}, best coverage={best_cov:.2f})."


def _extract_numeric_tokens(text: str) -> List[str]:
    return re.findall(r"(?<![A-Za-z0-9])(\d+(?:[.,]\d+)?)", text or "")


def _split_claim_sentences(answer: str) -> List[str]:
    cleaned = answer.strip()
    if not cleaned:
        return []
    # Split on sentence boundaries while keeping trailing [C#] markers attached (never consuming tags).
    raw_parts = re.split(r"(?<=[.!?])\s+(?!\[C\d+\])|\n+", cleaned)
    sentences: List[str] = []
    for part in raw_parts:
        sub_parts = re.split(r"(?<=\])\s+(?!\[C\d+\])", part.strip())
        for s in sub_parts:
            s_clean = s.strip()
            if len(s_clean) >= 8:
                sentences.append(s_clean)
    return sentences


def verify_answer_citations(answer: str, hits: List[RetrievalHit]) -> GroundingAudit:
    """Audit every factual sentence in `answer` against the cited `[Cn]` retrieval hits."""
    if "INSUFFICIENT_EVIDENCE" in answer:
        return GroundingAudit(
            abstained=True,
            grounding_score=100.0,
            verdict="PASS",
            note="Safely abstained due to insufficient source evidence.",
        )

    cite_map: Dict[str, str] = {
        f"C{i}": f"{h.chunk.section_title}\n{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    }

    sentences = _split_claim_sentences(answer)
    if not sentences:
        return GroundingAudit(
            abstained=False,
            grounding_score=0.0,
            verdict="BLOCKED",
            note="Empty answer returned.",
        )

    verified: List[ClaimCheck] = []
    unsupported: List[ClaimCheck] = []

    for sent in sentences:
        cited = re.findall(r"\[(C\d+)\]", sent)
        if not cited:
            unsupported.append(ClaimCheck(sent, [], False, "Missing inline citation tag [C#]."))
            continue

        invalid = [c for c in cited if c not in cite_map]
        if invalid:
            unsupported.append(ClaimCheck(sent, cited, False, f"Unknown citation ID(s): {invalid}."))
            continue

        combined_src = " ".join(cite_map[c] for c in cited).lower()
        src_nums = set(n.replace(",", "") for n in _extract_numeric_tokens(combined_src))

        # Verify every number inside the sentence (excluding the [C#] markers themselves) exists in cited text.
        sent_no_cites = re.sub(r"\[C\d+\]", "", sent)
        claim_nums = [n.replace(",", "") for n in _extract_numeric_tokens(sent_no_cites)]
        missing_nums = [n for n in claim_nums if n not in src_nums]
        if missing_nums:
            unsupported.append(
                ClaimCheck(sent, cited, False, f"Numeric value(s) not present in cited source: {missing_nums}.")
            )
            continue

        claim_toks = set(tokenize(sent_no_cites))
        src_toks = set(tokenize(combined_src))
        overlap_ratio = len(claim_toks & src_toks) / max(len(claim_toks), 1)
        if overlap_ratio < 0.35:
            unsupported.append(
                ClaimCheck(sent, cited, False, f"Low lexical grounding against cited chunk ({overlap_ratio:.2f}).")
            )
            continue

        verified.append(ClaimCheck(sent, cited, True, f"Verified (overlap={overlap_ratio:.2f}, numbers exact)."))

    total = len(verified) + len(unsupported)
    score = round((len(verified) / max(total, 1)) * 100.0, 1)
    if unsupported and score < 60.0:
        verdict = "BLOCKED"
    elif unsupported:
        verdict = "WARN"
    else:
        verdict = "PASS"

    return GroundingAudit(
        abstained=False,
        grounding_score=score,
        verdict=verdict,
        verified_claims=verified,
        unsupported_claims=unsupported,
        note=f"{len(verified)}/{total} claims grounded with valid citations.",
    )
