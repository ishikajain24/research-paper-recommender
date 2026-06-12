"""
scripts/ingest.py
=================
PIPELINE STEP 1 — Fetch papers from arXiv and persist locally.

Usage
-----
# Basic: fetch 500 ML papers
python scripts/ingest.py --query "machine learning" --max_results 500

# Multiple topics (run twice, second with --append):
python scripts/ingest.py --query "natural language processing" --max_results 300
python scripts/ingest.py --query "computer vision deep learning" --max_results 300 --append

# See all options:
python scripts/ingest.py --help

WHAT IT DOES
------------
1. Calls the arXiv API (rate-limited, with retry)
2. Saves to data/papers.json (used by the embedding pipeline)
3. Saves to data/papers.db  (SQLite, used for filtered queries)

WHY BOTH FORMATS?
-----------------
JSON:   Sequential read by build_index.py — simple, fast, no SQL overhead
SQLite: Random access + filtering by category/date in the API layer
Both are always in sync after this script runs.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.utils.arxiv_client import fetch_papers, save_papers, load_papers
from backend.models.paper import PaperDB, get_session
from backend.config import PAPERS_JSON

logging.basicConfig(
    level  = logging.INFO,
    format = "%(levelname)-8s %(message)s",
)
logger = logging.getLogger(__name__)


def upsert_to_db(papers: list[dict]) -> int:
    """Insert new papers into SQLite. Skip duplicates. Returns count inserted."""
    session   = get_session()
    new_count = 0

    for p in papers:
        exists = session.query(PaperDB).filter_by(arxiv_id=p["arxiv_id"]).first()
        if exists:
            continue

        db_paper = PaperDB(
            arxiv_id   = p["arxiv_id"],
            title      = p["title"],
            abstract   = p["abstract"],
            authors    = p["authors"],
            categories = p["categories"],
            published  = p["published"],
            url        = p["url"],
        )
        session.add(db_paper)
        new_count += 1

    session.commit()
    session.close()
    return new_count


def main():
    parser = argparse.ArgumentParser(
        description="Fetch arXiv papers and store for the recommender pipeline."
    )
    parser.add_argument(
        "--query",       default="machine learning",
        help="arXiv search query (default: 'machine learning')"
    )
    parser.add_argument(
        "--max_results", type=int, default=500,
        help="Total papers to fetch (default: 500)"
    )
    parser.add_argument(
        "--append",      action="store_true",
        help="Append to existing papers.json instead of replacing it"
    )
    args = parser.parse_args()

    # ── Fetch ─────────────────────────────────────────────────────────────
    new_papers = fetch_papers(query=args.query, max_results=args.max_results)

    # ── Merge (optional) ──────────────────────────────────────────────────
    if args.append and PAPERS_JSON.exists():
        existing     = load_papers(PAPERS_JSON)
        existing_ids = {p["arxiv_id"] for p in existing}
        added        = [p for p in new_papers if p["arxiv_id"] not in existing_ids]
        all_papers   = existing + added
        logger.info(f"Appended {len(added)} new papers (total: {len(all_papers)})")
    else:
        all_papers = new_papers

    # ── Save JSON ─────────────────────────────────────────────────────────
    save_papers(all_papers, PAPERS_JSON)

    # ── Save SQLite ───────────────────────────────────────────────────────
    inserted = upsert_to_db(all_papers)
    logger.info(f"Inserted {inserted} new papers into SQLite.")

    print("\n" + "=" * 50)
    print(f"✓ Ingestion complete")
    print(f"  Total papers : {len(all_papers)}")
    print(f"  JSON path    : {PAPERS_JSON}")
    print(f"\n  Next step → python scripts/build_index.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
