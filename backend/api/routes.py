"""
backend/api/routes.py
=====================
All REST API endpoints for the recommender system.

ENDPOINT DESIGN (REST PRINCIPLES)
-----------------------------------
• Nouns in paths (/papers, /search, /recommend)
• HTTP verbs for actions (POST=search query, GET=retrieve data)
• Pydantic models → automatic validation, 422 errors, Swagger docs
• Proper HTTP status codes (200, 404, 503)

ENDPOINTS
---------
POST /search              – Hybrid semantic + BM25 search
GET  /recommend/{id}      – Paper-to-paper recommendations
GET  /paper/{id}          – Single paper metadata
GET  /papers              – Paginated paper list
GET  /categories          – All known arXiv categories
GET  /health              – Liveness check + system stats

RESUME VALUE
------------
"Built a RESTful FastAPI backend with 5 endpoints, Pydantic validation,
auto-generated OpenAPI docs, and dependency injection. Demonstrated
clean separation between API layer (routes.py), business logic (retriever.py),
and data models (paper.py)."
"""

from fastapi import APIRouter, HTTPException, Query, Depends
from typing import Optional

from backend.models.paper import (
    SearchRequest, SearchResponse, SearchResult,
    RecommendResponse, Paper,
)
from backend.api.dependencies import get_retriever

router = APIRouter()


# ── Health ────────────────────────────────────────────────────────────────

@router.get("/health")
def health_check(retriever=Depends(get_retriever)):
    """System liveness + stats. Used by Streamlit to verify API is up."""
    return {
        "status"         : "ok",
        "papers_indexed" : len(retriever.index.metadata),
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_dim"  : retriever.embedder.dim,
        "index_type"     : type(retriever.index.index).__name__,
    }


# ── Search ────────────────────────────────────────────────────────────────

@router.post("/search", response_model=SearchResponse)
def search_papers(req: SearchRequest, retriever=Depends(get_retriever)):
    """
    Hybrid semantic + keyword search.

    Body parameters
    ---------------
    query           : Natural language search string (≥ 3 chars)
    top_k           : Number of results (1–50, default 10)
    dense_weight    : SBERT cosine similarity contribution (0–1)
    bm25_weight     : BM25 keyword overlap contribution (0–1)
    category_filter : arXiv category prefix e.g. "cs.LG", "stat.ML"

    Both weights are applied after min-max normalisation, so they do
    not need to sum to 1.
    """
    raw = retriever.search(
        query           = req.query,
        top_k           = req.top_k,
        dense_weight    = req.dense_weight,
        bm25_weight     = req.bm25_weight,
        category_filter = req.category_filter,
    )

    results = [
        SearchResult(
            paper       = Paper(**r["paper"]),
            rank        = r["rank"],
            score       = r["score"],
            dense_score = r["dense_score"],
            bm25_score  = r["bm25_score"],
        )
        for r in raw
    ]
    return SearchResponse(query=req.query, total=len(results), results=results)


# ── Recommend ─────────────────────────────────────────────────────────────

@router.get("/recommend/{arxiv_id:path}", response_model=RecommendResponse)
def recommend_similar(
    arxiv_id        : str,
    top_k           : int           = Query(default=10, ge=1, le=50),
    category_filter : Optional[str] = Query(default=None),
    retriever                        = Depends(get_retriever),
):
    """
    Pure embedding-based paper-to-paper recommendation.

    Uses the pre-indexed embedding directly — no re-encoding needed.
    The {arxiv_id:path} pattern handles IDs like "2307.09288" or "cs/0301001".
    """
    source_raw, results_raw = retriever.recommend_similar(
        arxiv_id        = arxiv_id,
        top_k           = top_k,
        category_filter = category_filter,
    )

    if source_raw is None:
        raise HTTPException(
            status_code = 404,
            detail      = f"Paper '{arxiv_id}' not found in index.",
        )

    results = [
        SearchResult(
            paper       = Paper(**r["paper"]),
            rank        = r["rank"],
            score       = r["score"],
            dense_score = r["dense_score"],
            bm25_score  = r["bm25_score"],
        )
        for r in results_raw
    ]
    return RecommendResponse(
        source_paper = Paper(**source_raw),
        total        = len(results),
        results      = results,
    )


# ── Single paper ──────────────────────────────────────────────────────────

@router.get("/paper/{arxiv_id:path}", response_model=Paper)
def get_paper(arxiv_id: str, retriever=Depends(get_retriever)):
    """Fetch full metadata for one paper by arXiv ID."""
    match = next(
        (p for p in retriever.index.metadata.values()
         if p["arxiv_id"] == arxiv_id),
        None,
    )
    if match is None:
        raise HTTPException(status_code=404, detail=f"Paper '{arxiv_id}' not found.")
    return Paper(**match)


# ── Paper list ────────────────────────────────────────────────────────────

@router.get("/papers", response_model=list[Paper])
def list_papers(
    skip            : int           = Query(default=0, ge=0),
    limit           : int           = Query(default=20, ge=1, le=200),
    category_filter : Optional[str] = Query(default=None),
    retriever                        = Depends(get_retriever),
):
    """Return all indexed papers with optional category filter and pagination."""
    papers = list(retriever.index.metadata.values())

    if category_filter:
        papers = [
            p for p in papers
            if any(category_filter.lower() in c.lower()
                   for c in p.get("categories", []))
        ]

    return [Paper(**p) for p in papers[skip: skip + limit]]


# ── Categories ────────────────────────────────────────────────────────────

@router.get("/categories")
def list_categories(retriever=Depends(get_retriever)):
    """Return all unique arXiv categories present in the index."""
    cats: set[str] = set()
    for p in retriever.index.metadata.values():
        cats.update(p.get("categories", []))
    return sorted(cats)
