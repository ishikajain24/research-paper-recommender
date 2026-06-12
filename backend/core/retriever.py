"""
backend/core/retriever.py
=========================
Hybrid retrieval: FAISS dense search + BM25 keyword re-ranking.

══════════════════════════════════════════════════════════════════
ML DEEP DIVE: TWO-STAGE HYBRID RETRIEVAL
══════════════════════════════════════════════════════════════════

STAGE 1 — DENSE RETRIEVAL (FAISS / Semantic)
---------------------------------------------
The query is encoded into a 384-d vector using the same SBERT model
used to index the corpus. FAISS returns the top K candidates by
cosine similarity.

Strength: captures paraphrase, synonyms, semantic equivalence.
Weakness: can miss papers using very different but related vocabulary.

Example: query "neural ODE" retrieves papers about "continuous dynamics
models" — which BM25 alone would miss because the words don't overlap.

STAGE 2 — SPARSE RE-RANKING (BM25 / Keyword)
----------------------------------------------
BM25 is the probabilistic TF-IDF model, the backbone of Elasticsearch:

    BM25(q, d) = Σᵢ IDF(qᵢ) · [f(qᵢ,d)·(k₁+1)] / [f(qᵢ,d) + k₁·(1-b+b·|d|/avgdl)]

Where:
  IDF(qᵢ)  = log[(N - df(qᵢ) + 0.5) / (df(qᵢ) + 0.5) + 1]
            = inverse document frequency (rare words weighted higher)
  f(qᵢ,d)  = term frequency of query token i in document d
  k₁ = 1.5  = term saturation (diminishing returns for high tf)
  b  = 0.75 = length normalisation (shorter docs score higher for same tf)
  avgdl     = average document length in corpus

Strength: exact keyword precision, resistant to out-of-vocabulary terms.
Weakness: "NN" and "neural network" score 0 similarity — no semantics.

SCORE COMBINATION
-----------------
Both scores are min-max normalised to [0, 1] independently, then blended:

    final_score = α · norm(dense_score) + β · norm(bm25_score)

Where α = dense_weight (default 0.7), β = bm25_weight (default 0.3).

WHY NOT RECIPROCAL RANK FUSION (RRF)?
RRF = 1/( k + rank_dense ) + 1/( k + rank_bm25 )
RRF is rank-based (ignores score magnitude). Our combination is
score-based, which is slightly better when scores have consistent scale
across queries. For interview discussions, mention both options.

RETRIEVE-THEN-RERANK EFFICIENCY
--------------------------------
Running BM25 over the full corpus for every query: O(N · |q|)
Running BM25 only over FAISS candidates (5k): O(5k · |q|) — 100x cheaper.
Recall loss: negligible if dense retrieval has good coverage.

This two-stage approach is used by: RAG systems, ColBERT, DPR,
Elasticsearch's ANN hybrid mode.

TIME COMPLEXITY
---------------
Stage 1 (FAISS flat): O(N · d)
Stage 1 (FAISS IVF):  O(nprobe · N/nlist · d)
Stage 2 (BM25):       O(K · |q|)  where K = 5 × top_k
Combination sort:     O(K log K)

ALTERNATIVES
------------
• Pure dense (no BM25): simpler, slightly worse for exact term queries
• Cross-encoder reranker: very accurate, O(K · L²) — too slow for K > 50
• ColBERT: token-level late interaction — best quality, complex to deploy

RESUME TALKING POINT
--------------------
"Implemented a two-stage retrieve-then-rerank pipeline using FAISS for
dense semantic retrieval and BM25Okapi for sparse keyword re-ranking.
Combined both signals via normalised score fusion, mirroring the hybrid
architecture used in production RAG and search systems."
"""

import logging
import numpy as np
from rank_bm25 import BM25Okapi
from typing import Optional

from backend.core.embedder  import PaperEmbedder
from backend.core.indexer   import FAISSIndex
from backend.config         import DENSE_WEIGHT, BM25_WEIGHT, DEFAULT_TOP_K

logger = logging.getLogger(__name__)


def _tokenise(text: str) -> list[str]:
    """Whitespace + lowercase tokeniser for BM25. No NLTK dependency."""
    return text.lower().split()


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    """Scale array to [0, 1]. Handles constant arrays (returns zeros)."""
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


class HybridRetriever:
    """
    Two-stage hybrid retrieval engine.

    Lifecycle:
      1. Instantiate with pre-loaded embedder + FAISS index
      2. BM25 index is built in-memory at init time
      3. search() → two-stage retrieval
      4. recommend_similar() → embedding-based paper-to-paper
    """

    def __init__(self, embedder: PaperEmbedder, index: FAISSIndex):
        self.embedder  = embedder
        self.index     = index
        self.paper_ids = list(index.metadata.keys())

        # Build BM25 over the full corpus
        logger.info(f"Building BM25 index over {len(self.paper_ids)} papers …")
        corpus = [
            _tokenise(p["title"] + " " + p["abstract"])
            for p in index.metadata.values()
        ]
        self.bm25 = BM25Okapi(corpus)
        logger.info("BM25 ready.")

    # ──────────────────────────────────────────────────────────────────────
    # Hybrid Search
    # ──────────────────────────────────────────────────────────────────────

    def search(
        self,
        query          : str,
        top_k          : int           = DEFAULT_TOP_K,
        dense_weight   : float         = DENSE_WEIGHT,
        bm25_weight    : float         = BM25_WEIGHT,
        category_filter: Optional[str] = None,
    ) -> list[dict]:
        """
        Two-stage hybrid retrieval.

        Algorithm
        ---------
        1. Encode query → 384-d unit vector
        2. FAISS: retrieve top (5×k) candidates + dense scores
        3. BM25:  score those candidates for keyword overlap
        4. Normalise both score arrays to [0, 1]
        5. Combine: final = α·dense + β·bm25
        6. Sort descending; filter by category; return top-k

        Returns list of dicts with keys:
          paper, rank, score, dense_score, bm25_score
        """
        candidate_k = min(top_k * 5, self.index.index.ntotal)

        # ── Stage 1: Dense ────────────────────────────────────────────────
        q_vec   = self.embedder.encode_single(query).reshape(1, -1)
        d_scores, indices = self.index.search(q_vec, candidate_k)
        # d_scores: (candidate_k,) cosine sims in [-1, 1], higher = more similar

        # ── Stage 2: BM25 ─────────────────────────────────────────────────
        q_tokens     = _tokenise(query)
        all_bm25     = self.bm25.get_scores(q_tokens)   # shape (N,)
        cand_bm25    = all_bm25[indices]                  # slice to candidates

        # ── Stage 3: Normalise + combine ──────────────────────────────────
        nd = _minmax_norm(d_scores)
        nb = _minmax_norm(cand_bm25)
        combined = dense_weight * nd + bm25_weight * nb

        # ── Stage 4: Sort, filter, pack ───────────────────────────────────
        order   = np.argsort(-combined)
        results = []
        rank    = 1

        for pos in order:
            idx   = int(indices[pos])
            paper = self.index.metadata[idx]

            if category_filter:
                if not any(
                    category_filter.lower() in c.lower()
                    for c in paper.get("categories", [])
                ):
                    continue

            results.append({
                "paper"      : paper,
                "rank"       : rank,
                "score"      : round(float(combined[pos]), 4),
                "dense_score": round(float(nd[pos]), 4),
                "bm25_score" : round(float(nb[pos]), 4),
            })
            rank += 1
            if len(results) >= top_k:
                break

        return results

    # ──────────────────────────────────────────────────────────────────────
    # Paper-to-paper recommendation
    # ──────────────────────────────────────────────────────────────────────

    def recommend_similar(
        self,
        arxiv_id       : str,
        top_k          : int           = DEFAULT_TOP_K,
        category_filter: Optional[str] = None,
    ) -> tuple[dict | None, list[dict]]:
        """
        Pure embedding-based paper-to-paper recommendation.

        WHY USE STORED EMBEDDING?
        Re-encoding the abstract is expensive: O(L²·d) transformer pass.
        The stored embedding is identical to what re-encoding would produce.
        We retrieve it from the FAISS index in O(d) — essentially free.

        This is the "collaborative filtering via embeddings" pattern:
        instead of user-item interaction matrices, we use content embeddings
        as the item representation.

        Returns
        -------
        (source_paper_dict, list_of_result_dicts)
        """
        # Find row index
        row_idx = next(
            (i for i, p in self.index.metadata.items()
             if p["arxiv_id"] == arxiv_id),
            None,
        )
        if row_idx is None:
            return None, []

        source = self.index.metadata[row_idx]
        vec    = self.index.get_embedding(row_idx).reshape(1, -1)
        k      = min(top_k + 1, self.index.index.ntotal)
        scores, indices = self.index.search(vec, k)

        results = []
        rank    = 1
        for score, idx in zip(scores, indices):
            if int(idx) == row_idx:
                continue   # exclude source paper

            paper = self.index.metadata[int(idx)]
            if category_filter:
                if not any(
                    category_filter.lower() in c.lower()
                    for c in paper.get("categories", [])
                ):
                    continue

            results.append({
                "paper"      : paper,
                "rank"       : rank,
                "score"      : round(float(score), 4),
                "dense_score": round(float(score), 4),
                "bm25_score" : 0.0,
            })
            rank += 1
            if len(results) >= top_k:
                break

        return source, results
