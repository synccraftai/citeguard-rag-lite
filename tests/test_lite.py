"""5-question public verification suite for citeguard-rag-lite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.grounding_verifier import should_abstain, verify_answer_citations
from src.hybrid_retriever import HybridRetriever
from src.ingestor import ingest_directory


def _retriever() -> HybridRetriever:
    r = HybridRetriever()
    r.index(ingest_directory(ROOT / "sample_docs"))
    return r


def test_01_refund_window_recall() -> None:
    hits = _retriever().search("What is the refund eligibility window?", top_k=3)
    assert hits and hits[0].chunk.filename == "Refund_and_SLA_Policy.md"


def test_02_rate_limit_exact_code() -> None:
    hits = _retriever().search("What HTTP status code is returned over 2 MB?", top_k=3)
    assert hits and "413" in hits[0].chunk.text


def test_03_abstention_on_unrelated_query() -> None:
    hits = _retriever().search("How many calories are in a pepperoni pizza?", top_k=3)
    abstain, _ = should_abstain(hits)
    assert abstain is True


def test_04_verifier_passes_grounded_claim() -> None:
    hits = _retriever().search("refund eligibility window 14 calendar days", top_k=2)
    audit = verify_answer_citations("Standard purchases qualify for a full refund within 14 calendar days [C1].", hits)
    assert audit.verdict == "PASS"


def test_05_verifier_catches_fabricated_number() -> None:
    hits = _retriever().search("refund eligibility window", top_k=2)
    audit = verify_answer_citations("Standard purchases qualify for a full refund within 90 calendar days [C1].", hits)
    assert audit.verdict in ("WARN", "BLOCKED") and len(audit.unsupported_claims) == 1
