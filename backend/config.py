"""
backend/config.py
=================
Central configuration for the entire system.

WHY THIS FILE EXISTS
--------------------
All file paths, model names, hyperparameters, and tuneable constants live
here. Change one value → the whole system adapts. This is the
"single source of truth" (SSOT) principle.

ML CONCEPTS INSIDE
------------------
- Embedding model choice: all-MiniLM-L6-v2 is a distilled 6-layer BERT
  fine-tuned with contrastive (SBERT) loss on 1B sentence pairs.
  It produces 384-dimensional L2-normalised vectors where cosine similarity
  between vectors directly reflects semantic similarity.

- FAISS index type: "flat" = exact brute force O(N·d); "ivf" = approximate
  Inverted File Index, O(nprobe · N/nlist · d), ~10-100x faster for large N.

- Score weights: BM25 handles exact keyword overlap (tf-idf family);
  dense handles paraphrase / semantic equivalence. Blending both = hybrid
  retrieval, the state-of-the-art approach used by Bing, Elastic, ColBERT.

ALTERNATIVES
------------
- For larger models: all-mpnet-base-v2 (768d, better but 2x slower)
- For multi-language: paraphrase-multilingual-mpnet-base-v2
- For QA tasks: multi-qa-MiniLM-L6-cos-v1
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent   # project root
DATA_DIR    = BASE_DIR / "data"
MODELS_DIR  = BASE_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

PAPERS_JSON    = DATA_DIR / "papers.json"
FAISS_INDEX    = MODELS_DIR / "papers.faiss"
EMBEDDINGS_NPY = MODELS_DIR / "embeddings.npy"
METADATA_PKL   = MODELS_DIR / "metadata.pkl"
DB_PATH        = DATA_DIR / "papers.db"

# ── Embedding model ───────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM   = 384       # Fixed output dim for this model
EMBEDDING_BATCH = 64        # Papers per GPU/CPU forward pass

# ── FAISS ─────────────────────────────────────────────────────────────────
FAISS_INDEX_TYPE = os.getenv("FAISS_INDEX_TYPE", "flat")
FAISS_NLIST      = 100      # IVF clusters (used only when type="ivf")

# ── Retrieval ─────────────────────────────────────────────────────────────
DEFAULT_TOP_K  = 10
MAX_TOP_K      = 50
DENSE_WEIGHT   = 0.7        # Semantic similarity contribution
BM25_WEIGHT    = 0.3        # Keyword overlap contribution

# ── arXiv API ─────────────────────────────────────────────────────────────
ARXIV_API_BASE   = "http://export.arxiv.org/api/query"
ARXIV_RATE_LIMIT = 3        # seconds between batches (arXiv ToS)
ARXIV_BATCH_SIZE = 100      # max results per API call
ARXIV_NS = {
    "atom":       "http://www.w3.org/2005/Atom",
    "arxiv":      "http://arxiv.org/schemas/atom",
    "openSearch": "http://a9.com/-/spec/opensearch/1.1/",
}

# ── FastAPI ───────────────────────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))
API_CORS = ["http://localhost:8501", "http://localhost:3000", "*"]
