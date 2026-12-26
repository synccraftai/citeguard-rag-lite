# CiteGuard RAG Lite

![License: MIT](https://img.shields.io/badge/License-MIT-2dd4bf.svg)
![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-38bdf8.svg)
![Zero LangChain](https://img.shields.io/badge/Dependencies-Zero%20LangChain-a78bfa.svg)

A tiny, zero-vector-DB Python hybrid retriever (**SQLite FTS5 BM25 + TF-IDF Cosine + RRF**) paired with an **Abstention Gate** and **Claim-to-Citation Verifier** that catches fabricated numbers and missing `[C#]` markers before answers reach users.

## Architecture

```mermaid
flowchart LR
  Q["User Query"] --> BM25["SQLite FTS5 (BM25)"]
  Q --> TFIDF["TF-IDF Cosine"]
  BM25 --> RRF["RRF Rank Fusion"]
  TFIDF --> RRF
  RRF --> GATE{"Abstention Gate"}
  GATE -- "Low confidence" --> REFUSE["INSUFFICIENT_EVIDENCE"]
  GATE -- "Grounded" --> VERIFY["Claim-to-Citation Audit"]
  VERIFY --> OUT["PASS / WARN / BLOCKED"]
```

## 30-Second Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```

## Open-Source Lite vs. Full Pro Kit

| Feature | `citeguard-rag-lite` (MIT) | CiteGuard Pro Kit ($59 one-time) |
| --- | :---: | :---: |
| SQLite FTS5 BM25 + TF-IDF + RRF | Included | Included |
| Abstention Gate & `[C#]` Verifier | Included | Included |
| Native OpenAI / Anthropic / Compatible Adapters | — | Included |
| Dual-Column Streamlit Evidence Inspector UI | — | Included |
| 20-Question Anti-Hallucination Eval Harness | 5-Q test suite | Full 20-Q JSON/MD suite |
| Offline Demo Extractive Mode | — | Included |

Explore the full self-serve kit and free browser utilities (**LLM Cost Lab** & **ReconLab**) at **[https://synccraftai.xyz/store/](https://synccraftai.xyz/store/)**.

Contact: `hello@synccraftai.xyz`
