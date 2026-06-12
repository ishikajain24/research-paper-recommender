"""
backend/utils/arxiv_client.py
==============================
Fetches and parses papers from the arXiv Atom API.

WHY THIS FILE?
--------------
arXiv exposes a free REST API that returns XML (Atom feed). This module:
  1. Constructs the paginated GET request
  2. Parses XML → clean Python dicts
  3. Handles rate limiting (arXiv ToS: ≥3s between requests)
  4. Retries on transient network failures
  5. Deduplicates by arxiv_id

KEY arXiv API FACTS
-------------------
- Base URL: http://export.arxiv.org/api/query
- Max results per call: 100
- Required delay: 3 seconds between calls
- No API key needed (public)
- Pagination: use start= parameter

RESUME VALUE
------------
"Implemented a rate-limited, paginated arXiv API client with
exponential-backoff retry logic and XML Atom feed parsing,
ingesting 500+ papers across multiple query categories."
"""

import logging
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
from tqdm import tqdm

from backend.config import (
    ARXIV_API_BASE,
    ARXIV_RATE_LIMIT,
    ARXIV_BATCH_SIZE,
    ARXIV_NS as NS,
    PAPERS_JSON,
)

logger = logging.getLogger(__name__)


def _parse_entry(entry: ET.Element) -> dict | None:
    """Extract all fields from one <entry> XML element."""
    try:
        arxiv_id  = entry.find("atom:id", NS).text.strip().split("/abs/")[-1]
        title     = entry.find("atom:title",   NS).text.strip().replace("\n", " ")
        abstract  = entry.find("atom:summary", NS).text.strip().replace("\n", " ")
        published = entry.find("atom:published", NS).text.strip()[:10]

        authors = [
            a.find("atom:name", NS).text.strip()
            for a in entry.findall("atom:author", NS)
            if a.find("atom:name", NS) is not None
        ]

        # Primary category first, then all others
        categories = [
            c.attrib.get("term", "")
            for c in entry.findall("arxiv:primary_category", NS)
        ]
        if not categories:
            categories = [
                c.attrib.get("term", "")
                for c in entry.findall("atom:category", NS)
            ]

        return {
            "arxiv_id"  : arxiv_id,
            "title"     : title,
            "abstract"  : abstract,
            "authors"   : authors,
            "categories": categories,
            "published" : published,
            "url"       : f"https://arxiv.org/abs/{arxiv_id}",
            # text fed to the embedding model
            "text"      : f"{title}. {abstract}",
        }
    except Exception as exc:
        logger.warning(f"Skipping malformed entry: {exc}")
        return None


def fetch_papers(
    query      : str,
    max_results: int = 500,
    batch_size : int = ARXIV_BATCH_SIZE,
) -> list[dict]:
    """
    Download papers from the arXiv API.

    Parameters
    ----------
    query       : arXiv search string (e.g. "deep learning transformers")
    max_results : total papers to fetch
    batch_size  : papers per API call (max 100)

    Returns
    -------
    Deduplicated list of paper dicts, sorted by relevance.
    """
    all_papers : list[dict] = []
    seen_ids   : set[str]   = set()

    for start in tqdm(range(0, max_results, batch_size), desc=f"Fetching '{query}'"):
        params = {
            "search_query": f"all:{query}",
            "start"       : start,
            "max_results" : batch_size,
            "sortBy"      : "relevance",
            "sortOrder"   : "descending",
        }

        # Retry up to 3 times with exponential backoff
        for attempt in range(3):
            try:
                resp = requests.get(ARXIV_API_BASE, params=params, timeout=30)
                resp.raise_for_status()
                break
            except requests.RequestException as exc:
                wait = 5 * (2 ** attempt)
                logger.warning(f"Attempt {attempt+1} failed ({exc}). Retrying in {wait}s …")
                time.sleep(wait)
        else:
            logger.error(f"All retries failed for start={start}. Skipping.")
            continue

        root    = ET.fromstring(resp.text)
        entries = root.findall("atom:entry", NS)

        if not entries:
            logger.info("API returned no more results.")
            break

        for entry in entries:
            paper = _parse_entry(entry)
            if paper and paper["arxiv_id"] not in seen_ids:
                seen_ids.add(paper["arxiv_id"])
                all_papers.append(paper)

        if start + batch_size < max_results:
            time.sleep(ARXIV_RATE_LIMIT)

    logger.info(f"Total fetched: {len(all_papers)} unique papers.")
    return all_papers


def save_papers(papers: list[dict], path: Path = PAPERS_JSON) -> None:
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(papers, indent=2))
    logger.info(f"Saved {len(papers)} papers → {path}")


def load_papers(path: Path = PAPERS_JSON) -> list[dict]:
    import json
    if not path.exists():
        raise FileNotFoundError(f"Papers file not found: {path}")
    papers = json.loads(path.read_text())
    logger.info(f"Loaded {len(papers)} papers.")
    return papers
