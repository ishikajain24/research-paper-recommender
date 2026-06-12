"""
backend/api/dependencies.py
============================
FastAPI dependency injection for shared ML resources.

WHY DEPENDENCY INJECTION?
--------------------------
The SBERT model is ~80 MB. The FAISS index can be ~10–500 MB.
Loading them per-request would take seconds and exhaust RAM.

FastAPI's Depends() system:
  1. Creates the resource ONCE at startup
  2. Injects it into every route handler automatically
  3. Handles cleanup at shutdown

This is the Singleton pattern adapted for async web frameworks.

ALTERNATIVE: Python module-level globals
  We use module globals + a setter function instead of a proper DI container
  to keep the code simple. A production system might use dependency-injector
  or the app.state pattern for more testability.
"""

from backend.core.retriever import HybridRetriever

# Module-level singleton — set once at startup in main.py
_retriever: HybridRetriever | None = None


def set_retriever(r: HybridRetriever) -> None:
    global _retriever
    _retriever = r


def get_retriever() -> HybridRetriever:
    if _retriever is None:
        raise RuntimeError(
            "Retriever not initialised. "
            "Run: python scripts/ingest.py && python scripts/build_index.py"
        )
    return _retriever
