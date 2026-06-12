"""
scripts/build_index.py
======================
PIPELINE STEP 2 — Encode papers into embeddings and build the FAISS index.

Usage
-----
python scripts/build_index.py
python scripts/build_index.py --index_type ivf    # for > 100k papers
python scripts/build_index.py --batch_size 32     # if RAM is limited

WHAT IT DOES
------------
1. Load data/papers.json
2. Extract "title + abstract" text for each paper
3. Encode all texts in batches → (N, 384) float32 numpy array
4. Build FAISS index from embeddings
5. Save models/papers.faiss + models/embeddings.npy + models/metadata.pkl

TIME ESTIMATES (all-MiniLM-L6-v2, CPU)
----------------------------------------
  200 papers  →  ~1–2 minutes
  500 papers  →  ~3–6 minutes
  2000 papers →  ~12–25 minutes
  GPU (CUDA)  →  ~10x faster

AFTER THIS SCRIPT
-----------------
Start the API:
    uvicorn backend.main:app --reload --port 8000

Start the frontend:
    streamlit run frontend/app.py
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.utils.arxiv_client import load_papers
from backend.core.embedder      import PaperEmbedder
from backend.core.indexer       import FAISSIndex
from backend.config             import PAPERS_JSON

logging.basicConfig(
    level  = logging.INFO,
    format = "%(levelname)-8s %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Build FAISS index from paper embeddings."
    )
    parser.add_argument(
        "--papers",      default=str(PAPERS_JSON),
        help="Path to papers.json"
    )
    parser.add_argument(
        "--index_type",  default="flat", choices=["flat", "ivf"],
        help="FAISS index type: flat=exact (default), ivf=approximate"
    )
    parser.add_argument(
        "--batch_size",  type=int, default=64,
        help="Embedding batch size (reduce if OOM)"
    )
    args = parser.parse_args()

    # ── Load papers ───────────────────────────────────────────────────────
    papers = load_papers(Path(args.papers))
    texts  = [p["text"] for p in papers]
    logger.info(f"Loaded {len(papers)} papers.")

    if len(papers) == 0:
        print("ERROR: No papers found. Run ingest.py first.")
        sys.exit(1)

    # ── Encode ────────────────────────────────────────────────────────────
    embedder = PaperEmbedder()

    print(f"\nEncoding {len(papers)} papers with batch_size={args.batch_size} …")
    print("(This is the slowest step. CPU: ~0.5–2s per paper)\n")

    t0         = time.time()
    embeddings = embedder.encode_batch(texts, batch_size=args.batch_size)
    elapsed    = time.time() - t0

    assert embeddings.shape == (len(papers), 384), \
        f"Unexpected shape: {embeddings.shape}"

    ms_per_paper = elapsed / len(papers) * 1000
    logger.info(
        f"Encoded {len(papers)} papers in {elapsed:.1f}s "
        f"({ms_per_paper:.0f} ms/paper)"
    )

    # ── Build FAISS index ─────────────────────────────────────────────────
    index = FAISSIndex()
    index.build(embeddings, papers, index_type=args.index_type)

    # ── Save ──────────────────────────────────────────────────────────────
    index.save()

    print("\n" + "=" * 50)
    print("✓ Index built successfully")
    print(f"  Papers indexed  : {len(papers)}")
    print(f"  Embedding shape : {embeddings.shape}")
    print(f"  Index type      : {args.index_type.upper()}")
    print(f"  Build time      : {elapsed:.1f}s")
    print(f"\n  Next steps:")
    print(f"    1. uvicorn backend.main:app --reload --port 8000")
    print(f"    2. streamlit run frontend/app.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
