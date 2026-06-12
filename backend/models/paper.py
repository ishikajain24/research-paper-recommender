"""
backend/models/paper.py
=======================
Data model definitions.

WHY TWO MODEL TYPES?
--------------------
1. SQLAlchemy (PaperDB):
   Maps to a SQLite table. SQL is excellent for:
   - Filtering by category, date, author
   - Pagination (LIMIT/OFFSET)
   - Counting records
   The embedding vector is NOT stored here — numpy files are faster for
   bulk binary reads needed by FAISS.

2. Pydantic (Paper, SearchResult, etc.):
   Used by FastAPI for:
   - Request body validation (auto 422 errors for bad input)
   - Response serialisation (auto JSON)
   - OpenAPI / Swagger docs generation (free documentation!)

ML CONCEPTS
-----------
Clean architecture separates concerns. ML engineers often conflate storage
and API models, causing bugs when serialising numpy float32 → JSON float.
Pydantic handles that conversion automatically.

RESUME VALUE
------------
"Designed a dual-model architecture separating storage (SQLAlchemy ORM)
from API contracts (Pydantic schemas), enabling independent evolution of
the database schema and REST API without breaking either layer."
"""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field
from sqlalchemy import Column, Integer, String, Text, JSON, create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from backend.config import DB_PATH


# ── SQLAlchemy ORM ────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


class PaperDB(Base):
    """Persistent relational storage for paper metadata."""
    __tablename__ = "papers"

    id          = Column(Integer, primary_key=True, index=True)
    arxiv_id    = Column(String(64),  unique=True, index=True, nullable=False)
    title       = Column(String(512), nullable=False)
    abstract    = Column(Text,        nullable=False)
    authors     = Column(JSON)          # stored as JSON array
    categories  = Column(JSON)          # stored as JSON array
    published   = Column(String(10))    # "YYYY-MM-DD"
    url         = Column(String(256))
    embed_index = Column(Integer)       # row index in FAISS / numpy array


def get_engine():
    return create_engine(f"sqlite:///{DB_PATH}", echo=False)


def get_session():
    engine = get_engine()
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    return Session()


# ── Pydantic API schemas ──────────────────────────────────────────────────

class Paper(BaseModel):
    """Full paper metadata returned by the API."""
    arxiv_id   : str
    title      : str
    abstract   : str
    authors    : list[str]
    categories : list[str]
    published  : str
    url        : str

    model_config = {"from_attributes": True}


class SearchResult(BaseModel):
    """A paper enriched with retrieval scores."""
    paper       : Paper
    rank        : int
    score       : float = Field(description="Combined hybrid score 0–1")
    dense_score : float = Field(description="Cosine similarity from SBERT embeddings")
    bm25_score  : float = Field(description="BM25 keyword overlap score")


class SearchRequest(BaseModel):
    """Validated search request body."""
    query           : str   = Field(..., min_length=3,
                                    example="attention mechanism transformers")
    top_k           : int   = Field(default=10, ge=1, le=50)
    dense_weight    : float = Field(default=0.7, ge=0.0, le=1.0)
    bm25_weight     : float = Field(default=0.3, ge=0.0, le=1.0)
    category_filter : Optional[str] = Field(default=None, example="cs.LG")


class SearchResponse(BaseModel):
    query   : str
    total   : int
    results : list[SearchResult]


class RecommendResponse(BaseModel):
    source_paper : Paper
    total        : int
    results      : list[SearchResult]
