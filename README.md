# 🔬 arXiv Research Paper Recommender

> **Semantic search and recommendation engine for research papers**  
> Built with Sentence Transformers · FAISS · BM25 · FastAPI · Streamlit

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red.svg)](https://streamlit.io)
[![FAISS](https://img.shields.io/badge/FAISS-1.8-orange.svg)](https://github.com/facebookresearch/faiss)

---

## 📌 What This Project Does

A production-quality ML system that lets you **search thousands of arXiv research papers using natural language** — not just keyword matching, but true semantic understanding.

Type "attention mechanism in transformers" and it finds papers about "self-attention", "multi-head attention", and "scaled dot-product attention" — even if those exact words never appear in your query.

### Key Features
- **Semantic search** — SBERT embeddings + FAISS cosine similarity
- **Hybrid retrieval** — combines dense vectors (SBERT) + sparse keywords (BM25)
- **Paper-to-paper recommendations** — "find papers similar to this one"
- **Category filtering** — narrow to cs.LG, stat.ML, cs.CV, etc.
- **Score transparency** — see semantic score, keyword score, and combined score per result
- **REST API** — FastAPI backend with Swagger docs
- **Dashboard UI** — Streamlit frontend with Plotly charts

---

## 🧠 ML Architecture

```text
User Query
    │
    ▼
┌─────────────────────────┐
│  Sentence Transformer   │  all-MiniLM-L6-v2
│  (SBERT encoding)       │  Query → 384-dim vector
└────────────┬────────────┘
             │
    ┌────────┴────────┐
    │                 │
    ▼                 ▼
┌──────────┐    ┌──────────┐
│  FAISS   │    │   BM25   │
│  Dense   │    │  Sparse  │
│  Search  │    │  Search  │
│ O(N·d)   │    │ O(N·|q|) │
└────┬─────┘    └────┬─────┘
     │               │
     └──────┬────────┘
            │  Score fusion
            │  α·dense + β·BM25
            ▼
    ┌───────────────┐
    │  Top-K ranked │
    │    results    │
    └───────────────┘
```

## 📁 Project Structure

```text
arxiv-recommender/
│
├── backend/                         # FastAPI application
│   ├── __init__.py
│   ├── main.py                      # App entry point, startup/shutdown lifecycle
│   ├── config.py                    # ALL constants and file paths
│   │
│   ├── api/                         # HTTP layer
│   │   ├── __init__.py
│   │   ├── routes.py                # REST endpoints
│   │   └── dependencies.py          # FastAPI dependency injection
│   │
│   ├── core/                        # ML engine — pure logic, no HTTP
│   │   ├── __init__.py
│   │   ├── embedder.py              # SBERT: text → 384-d vectors
│   │   ├── indexer.py               # FAISS build / save / load / search
│   │   └── retriever.py             # Hybrid FAISS + BM25 retrieval
│   │
│   ├── models/                      # Data models
│   │   ├── __init__.py
│   │   └── paper.py                 # SQLAlchemy ORM + Pydantic schemas
│   │
│   └── utils/                       # Utilities
│       ├── __init__.py
│       └── arxiv_client.py           # arXiv API client
│
├── frontend/
│   └── app.py                       # Streamlit dashboard
│
├── scripts/
│   ├── ingest.py                    # Step 1: fetch papers → SQLite + JSON
│   └── build_index.py               # Step 2: embeddings → FAISS index
│
├── data/                            # Generated — gitignored
│   ├── .gitkeep
│   ├── papers.json                  # Raw paper data
│   └── papers.db                    # SQLite database
│
├── models/                          # Generated — gitignored
│   ├── .gitkeep
│   ├── papers.faiss                 # FAISS vector index
│   ├── embeddings.npy               # Numpy embedding matrix
│   └── metadata.pkl                 # Paper metadata
│
├── notebooks/                       # Jupyter notebooks
│
├── .github/
│   └── workflows/
│       └── ci.yml                   # GitHub Actions CI
│
├── .vscode/
│   ├── settings.json                # VS Code settings
│   ├── launch.json                  # Debug configurations
│   └── extensions.json              # Recommended extensions
│
├── .env.example                     # Environment variable template
├── .gitignore                       # Git ignore rules
├── Dockerfile                       # Container configuration
└── requirements.txt                 # Python dependencies
```

## 🎓 ML Concepts Covered 

| Concept | Where Used | Depth |
|---------|-----------|-------|
| **Transformer architecture** | `embedder.py` — BERT backbone | Used + explained |
| **Contrastive learning** | SBERT training objective | Explained in docstring |
| **Dense retrieval** | `indexer.py` — FAISS IndexFlatIP | Implemented + explained |
| **Approximate Nearest Neighbour** | `indexer.py` — FAISS IndexIVFFlat | Implemented with fallback |
| **TF-IDF / BM25** | `retriever.py` — BM25Okapi | Implemented with full formula |
| **Hybrid retrieval** | `retriever.py` — score fusion | Production-quality implementation |
| **Vector embeddings** | All of `core/` | 384-dim L2-normalised space |
| **Cosine similarity** | `embedder.py` static method | Both naive and FAISS versions |
| **Information retrieval** | All endpoints | Recall/precision tradeoffs discussed |
| **Recommendation systems** | `/recommend` endpoint | Content-based via embeddings |
| **REST API design** | `routes.py` | RESTful principles, versioning |
| **Clean architecture** | Full project | Layered: data / ML / API / UI |

---

## Bullet Points


> **Research Paper Recommender System** | Python, FastAPI, Streamlit, FAISS, Sentence Transformers
>
> - Built a semantic search engine over 1,000+ arXiv papers using SBERT (all-MiniLM-L6-v2) embeddings and FAISS vector indexing, achieving sub-100ms query latency
> - Implemented two-stage hybrid retrieval combining dense cosine similarity (FAISS IndexFlatIP) and sparse BM25 re-ranking, mirroring production architectures at Google and Elasticsearch
> - Designed RESTful FastAPI backend with 5 endpoints, Pydantic validation, auto-generated OpenAPI docs, and dependency injection for shared ML resources
> - Applied L2 normalisation to convert dot-product FAISS search to cosine similarity, reducing retrieval to inner-product operations for SIMD compatibility
> - Deployed paper-to-paper recommendation using stored embedding reconstruction (O(d)) instead of re-encoding (O(L²d)), eliminating redundant transformer forward passes

---

