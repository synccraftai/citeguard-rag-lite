"""
Zero-Dependency Hybrid Retriever: SQLite FTS5 (BM25) + TF-IDF Cosine + RRF Fusion

Exposes transparent per-hit diagnostics:
- bm25_score, dense_score (TF-IDF cosine), rrf_score, matched_terms, term_coverage
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Set

from .ingestor import DocumentChunk

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "has", "have", "how", "i", "if", "in", "is", "it", "its", "may", "my", "of", "on", "or",
    "our", "should", "that", "the", "their", "there", "these", "this", "to", "us", "was",
    "we", "what", "when", "where", "which", "who", "will", "with", "would", "you", "your",
    "many", "much", "about", "after", "before", "under", "over", "into", "within", "during",
}


def tokenize(text: str) -> List[str]:
    """Extract lowercase alphanumeric tokens plus technical IDs (e.g., SLA-99, v2, 24h)."""
    return [
        t
        for t in re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", (text or "").lower())
        if len(t) >= 2 and t not in STOPWORDS
    ]


def _fts_safe_query(tokens: List[str]) -> str:
    clean = []
    for t in tokens:
        escaped = t.replace('"', "")
        if escaped:
            clean.append(f'"{escaped}"')
    return " OR ".join(clean[:16])


@dataclass
class RetrievalHit:
    chunk: DocumentChunk
    bm25_score: float
    dense_score: float
    rrf_score: float
    matched_terms: List[str] = field(default_factory=list)
    term_coverage: float = 0.0


class HybridRetriever:
    def __init__(self, rrf_k: int = 60, bm25_weight: float = 0.55, dense_weight: float = 0.45) -> None:
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self._chunks: List[DocumentChunk] = []
        self._chunk_by_id: Dict[str, DocumentChunk] = {}
        self._tf_vecs: Dict[str, Dict[str, float]] = {}
        self._norms: Dict[str, float] = {}
        self._idf: Dict[str, float] = {}
        self._token_sets: Dict[str, Set[str]] = {}
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute(
            "CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED, section_title, text)"
        )

    def index(self, chunks: List[DocumentChunk]) -> None:
        self._chunks = list(chunks)
        self._chunk_by_id.clear()
        self._tf_vecs.clear()
        self._norms.clear()
        self._idf.clear()
        self._token_sets.clear()
        self._conn.execute("DELETE FROM chunks_fts")

        if not chunks:
            return

        doc_freq: Counter[str] = Counter()
        per_doc_counts: Dict[str, Counter[str]] = {}

        rows = []
        for ch in chunks:
            self._chunk_by_id[ch.chunk_id] = ch
            combined = f"{ch.section_title} {ch.filename} {ch.text}"
            toks = tokenize(combined)
            counts = Counter(toks)
            per_doc_counts[ch.chunk_id] = counts
            self._token_sets[ch.chunk_id] = set(counts.keys())
            for term in counts.keys():
                doc_freq[term] += 1
            rows.append((ch.chunk_id, ch.section_title, ch.text))

        self._conn.executemany(
            "INSERT INTO chunks_fts(chunk_id, section_title, text) VALUES (?, ?, ?)",
            rows,
        )

        n_docs = len(chunks)
        for term, df in doc_freq.items():
            self._idf[term] = math.log((1.0 + n_docs) / (1.0 + df)) + 1.0

        for cid, counts in per_doc_counts.items():
            total = float(sum(counts.values()) or 1.0)
            vec: Dict[str, float] = {}
            norm_sq = 0.0
            for term, cnt in counts.items():
                w = (1.0 + math.log(cnt)) * self._idf[term]
                vec[term] = w
                norm_sq += w * w
            self._tf_vecs[cid] = vec
            self._norms[cid] = math.sqrt(norm_sq) or 1.0

    def _query_bm25(self, query_tokens: List[str], limit: int) -> List[tuple[str, float]]:
        fts_q = _fts_safe_query(query_tokens)
        if not fts_q:
            return []
        try:
            rows = self._conn.execute(
                "SELECT chunk_id, bm25(chunks_fts) AS score FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
                (fts_q, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        # SQLite FTS5 bm25() returns negative scores where more-negative is better; invert to positive.
        return [(r[0], max(0.0, -float(r[1]))) for r in rows]

    def _query_dense_tfidf(self, query_tokens: List[str], limit: int) -> List[tuple[str, float]]:
        if not query_tokens:
            return []
        q_counts = Counter(query_tokens)
        q_vec: Dict[str, float] = {}
        q_norm_sq = 0.0
        for term, cnt in q_counts.items():
            idf = self._idf.get(term, 0.0)
            if idf <= 0.0:
                continue
            w = (1.0 + math.log(cnt)) * idf
            q_vec[term] = w
            q_norm_sq += w * w
        if not q_vec:
            return []
        q_norm = math.sqrt(q_norm_sq) or 1.0

        scored: List[tuple[str, float]] = []
        for cid, d_vec in self._tf_vecs.items():
            dot = sum(qw * d_vec.get(term, 0.0) for term, qw in q_vec.items())
            if dot > 0.0:
                scored.append((cid, dot / (q_norm * self._norms[cid])))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def search(self, query: str, top_k: int = 4) -> List[RetrievalHit]:
        if not self._chunks:
            return []
        q_tokens = tokenize(query)
        q_set = set(q_tokens)
        if not q_set:
            return []

        pool_k = max(top_k * 3, 12)
        bm25_hits = self._query_bm25(q_tokens, pool_k)
        dense_hits = self._query_dense_tfidf(q_tokens, pool_k)

        bm25_map = {cid: score for cid, score in bm25_hits}
        dense_map = {cid: score for cid, score in dense_hits}
        bm25_rank = {cid: rank for rank, (cid, _) in enumerate(bm25_hits, start=1)}
        dense_rank = {cid: rank for rank, (cid, _) in enumerate(dense_hits, start=1)}

        all_ids = set(bm25_map.keys()) | set(dense_map.keys())
        results: List[RetrievalHit] = []
        for cid in all_ids:
            rrf = 0.0
            if cid in bm25_rank:
                rrf += self.bm25_weight / (self.rrf_k + bm25_rank[cid])
            if cid in dense_rank:
                rrf += self.dense_weight / (self.rrf_k + dense_rank[cid])
            matched = sorted(q_set & self._token_sets.get(cid, set()))
            coverage = len(matched) / max(len(q_set), 1)
            results.append(
                RetrievalHit(
                    chunk=self._chunk_by_id[cid],
                    bm25_score=round(bm25_map.get(cid, 0.0), 4),
                    dense_score=round(dense_map.get(cid, 0.0), 4),
                    rrf_score=round(rrf, 6),
                    matched_terms=matched,
                    term_coverage=round(coverage, 3),
                )
            )

        results.sort(key=lambda h: (h.rrf_score, h.term_coverage, h.dense_score), reverse=True)
        return results[:top_k]
