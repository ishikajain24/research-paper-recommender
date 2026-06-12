"""
backend/core/embedder.py
========================
Wraps SentenceTransformer to produce L2-normalised dense vectors.

══════════════════════════════════════════════════════════════════
ML DEEP DIVE: HOW SENTENCE TRANSFORMERS WORK
══════════════════════════════════════════════════════════════════

ARCHITECTURE (all-MiniLM-L6-v2)
--------------------------------
Input text → WordPiece tokeniser → token IDs + position IDs
         → 6 Transformer encoder layers, each containing:
             a) Multi-Head Self-Attention  (captures word relationships)
             b) Add & LayerNorm           (stabilises training)
             c) Feed-Forward Network      (2 linear layers + GELU activation)
             d) Add & LayerNorm
         → Mean Pooling over all token vectors → one 384-d sentence vector
         → L2 Normalisation → unit-norm vector

TRAINING OBJECTIVE (SBERT / Contrastive Learning)
--------------------------------------------------
The model was fine-tuned with Multiple Negatives Ranking Loss:

    L = -log( exp(sim(anchor, pos) / τ) / Σᵢ exp(sim(anchor, negᵢ) / τ) )

Where:
  - (anchor, pos) are semantically similar sentence pairs
  - negᵢ are other sentences in the same batch (used as negatives for free)
  - τ is a temperature parameter (usually 0.05)
  - sim() is cosine similarity

Effect: similar sentences are pulled together, dissimilar ones pushed apart.
This creates a metric space where distance ≈ semantic difference.

WHY L2 NORMALISATION?
---------------------
After encoding: v̂ = v / ‖v‖₂  (divide by vector magnitude)
Result: all vectors have length exactly 1 (unit vectors)

Now: cosine_similarity(a, b) = a·b / (|a|·|b|) = a·b  (dot product!)
Because |a| = |b| = 1 after normalisation.

This is critical for FAISS IndexFlatIP which computes dot products.
Normalising makes it equivalent to cosine similarity — no conversion needed.

TIME COMPLEXITY
---------------
Single forward pass: O(L² · d) where L = token length, d = hidden dim
Batch of N papers:   O(N · L² · d)
  - L ≈ 128 tokens (typical abstract)
  - d = 384 (hidden dim)
  - L² = 16384 operations per layer

For 500 papers on CPU: ~30–120 seconds
For 500 papers on GPU: ~5–15 seconds

ALTERNATIVES
------------
| Model                          | Dim | Quality | Speed |
|-------------------------------|-----|---------|-------|
| all-MiniLM-L6-v2  (OURS)      | 384 | Good    | Fast  |
| all-mpnet-base-v2             | 768 | Better  | 2x slower |
| multi-qa-MiniLM-L6-cos-v1    | 384 | Best QA | Fast  |
| paraphrase-multilingual-*     | 768 | Multi-lang | Slow |

RESUME TALKING POINT
--------------------
"Used SBERT's contrastive learning framework to embed variable-length paper
abstracts into a fixed 384-dimensional semantic space, where cosine distance
directly encodes semantic similarity. Applied L2 normalisation to convert
inner product search to cosine search for FAISS compatibility."
"""

import logging
import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import EMBEDDING_MODEL, EMBEDDING_DIM, EMBEDDING_BATCH

logger = logging.getLogger(__name__)


class PaperEmbedder:
    """
    Encodes paper text into dense semantic vectors.

    Thread-safe: SentenceTransformer uses no mutable state post-load.
    The same instance is shared across all FastAPI requests.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dim   = EMBEDDING_DIM
        logger.info(f"Model loaded. Output dimension: {self.dim}")

    # ──────────────────────────────────────────────────────────────────────
    # Single query encoding (used at search time)
    # ──────────────────────────────────────────────────────────────────────

    def encode_single(self, text: str) -> np.ndarray:
        """
        Encode one query string for retrieval.

        Returns
        -------
        float32 numpy array of shape (384,), L2-normalised.

        WHY L2-NORM AT QUERY TIME TOO?
        The query vector must live in the same geometric space as the indexed
        paper vectors. If papers are unit-norm but the query is not, the dot
        product ranking breaks — a short query gets unfairly penalised.
        """
        vec = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec.astype(np.float32)

    # ──────────────────────────────────────────────────────────────────────
    # Batch encoding (used at index-build time)
    # ──────────────────────────────────────────────────────────────────────

    def encode_batch(
        self,
        texts      : list[str],
        batch_size : int  = EMBEDDING_BATCH,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Encode many texts in GPU/CPU-friendly mini-batches.

        WHY BATCHING?
        A single forward pass processes batch_size sentences simultaneously
        via matrix multiplication, which SIMD/GPU parallelism accelerates
        far more than batch_size sequential calls would allow.

        Returns
        -------
        float32 numpy array of shape (N, 384), each row L2-normalised.
        """
        logger.info(f"Encoding {len(texts)} texts (batch_size={batch_size}) …")
        embeddings = self.model.encode(
            texts,
            batch_size        = batch_size,
            show_progress_bar = show_progress,
            normalize_embeddings = True,
            convert_to_numpy  = True,
        )
        return embeddings.astype(np.float32)

    # ──────────────────────────────────────────────────────────────────────
    # Baseline cosine similarity (no FAISS — pure numpy)
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def cosine_similarity_scores(
        query_vec   : np.ndarray,
        corpus_vecs : np.ndarray,
    ) -> np.ndarray:
        """
        Baseline O(N·d) cosine similarity scan — no external dependencies.

        Because both arrays are L2-normalised:
            cosine(a, b) = a·b  (just dot product!)

        This is the "simple implementation" your application mentions.
        FAISS is the "advanced implementation" — same math, optimised C++.

        Parameters
        ----------
        query_vec   : shape (d,) — L2-normalised query
        corpus_vecs : shape (N, d) — L2-normalised corpus

        Returns
        -------
        scores : shape (N,) — cosine similarities in range [-1, 1]

        TIME COMPLEXITY: O(N · d)  where N = corpus size, d = 384
        SPACE COMPLEXITY: O(N · d) to hold the corpus matrix
        """
        # np.dot handles (N,d) @ (d,) → (N,) efficiently via BLAS
        return np.dot(corpus_vecs, query_vec)
