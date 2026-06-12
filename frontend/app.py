"""
frontend/app.py
===============
Streamlit dashboard for the arXiv Research Paper Recommender.

Run with:
    streamlit run frontend/app.py

FEATURES
--------
• Natural language semantic search
• Category filtering with sidebar
• Adjustable dense/BM25 score weights
• Score bars (combined, semantic, keyword) per paper
• Expandable abstracts
• "Find Similar" button for paper-to-paper recommendations
• Plotly score breakdown chart
• System stats panel

ARCHITECTURE NOTE
-----------------
The frontend is a completely separate process from the FastAPI backend.
It communicates via HTTP REST calls to http://localhost:8000/api/v1.
This separation means:
  - Frontend can be rewritten in React without touching the backend
  - Backend can be scaled independently
  - Clean contract via the OpenAPI schema
"""

import os
import time
import requests
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from typing import Optional

# ── Page config (must be first Streamlit call) ────────────────────────────
st.set_page_config(
    page_title = "arXiv Semantic Search",
    page_icon  = "🔬",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

API_BASE = os.getenv("API_URL", "http://localhost:8000/api/v1")

# ── CSS ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0d1117; }
.main .block-container { padding: 1.5rem 2rem; max-width: 1280px; }
#MainMenu, footer, header { visibility: hidden; }

/* Header */
.page-header {
    background: linear-gradient(135deg,#161b22 0%,#0d1117 100%);
    border-bottom: 1px solid #21262d;
    padding: 1.5rem 2rem 1.25rem;
    margin: -1.5rem -2rem 1.5rem -2rem;
}
.page-title { font-size:1.7rem; font-weight:700; color:#e6edf3; margin:0; letter-spacing:-0.02em; }
.page-subtitle { font-size:0.85rem; color:#8b949e; margin-top:4px; }
.tech-badge {
    display:inline-block; background:#1f6feb18; border:1px solid #1f6feb44;
    border-radius:20px; color:#58a6ff; font-size:0.7rem; font-weight:600;
    padding:2px 10px; margin-right:6px; text-transform:uppercase; letter-spacing:0.06em;
}

/* Metric cards */
.metric-row { display:flex; gap:12px; margin-bottom:1.5rem; }
.metric-card {
    flex:1; background:#161b22; border:1px solid #21262d; border-radius:8px;
    padding:1rem; text-align:center;
}
.metric-val { font-family:'JetBrains Mono',monospace; font-size:1.6rem; font-weight:700; color:#58a6ff; }
.metric-lbl { font-size:0.72rem; color:#8b949e; margin-top:4px; text-transform:uppercase; letter-spacing:0.06em; }

/* Paper card */
.paper-card {
    background:#161b22; border:1px solid #21262d; border-radius:10px;
    padding:1.25rem 1.5rem; margin-bottom:0.75rem; transition:border-color 0.2s;
}
.paper-card:hover { border-color:#388bfd44; }
.paper-rank {
    font-family:'JetBrains Mono',monospace; font-size:0.7rem; font-weight:600;
    background:#21262d; color:#8b949e; border-radius:5px;
    display:inline-block; padding:2px 8px; margin-bottom:6px;
}
.paper-title {
    color:#e6edf3; font-size:0.98rem; font-weight:600; line-height:1.4;
    text-decoration:none; display:block; margin-bottom:4px;
}
.paper-title:hover { color:#58a6ff; }
.paper-meta { font-size:0.77rem; color:#8b949e; margin-bottom:5px; }
.cat-chip {
    display:inline-block; background:#1f6feb15; border:1px solid #1f6feb33;
    border-radius:4px; color:#79c0ff; font-family:'JetBrains Mono',monospace;
    font-size:0.68rem; padding:1px 7px; margin-right:4px;
}

/* Score bars */
.score-row { display:flex; align-items:center; gap:10px; margin-top:6px; }
.score-lbl { font-size:0.72rem; color:#8b949e; min-width:76px; }
.score-bg { background:#21262d; border-radius:4px; flex:1; height:5px; overflow:hidden; }
.score-fill { height:100%; border-radius:4px; transition:width 0.4s ease; }
.score-val { font-family:'JetBrains Mono',monospace; font-size:0.72rem;
             font-weight:600; color:#58a6ff; min-width:36px; text-align:right; }

/* Section header */
.section-hdr {
    display:flex; align-items:center; gap:10px; margin-bottom:1rem;
    padding-bottom:8px; border-bottom:1px solid #21262d;
}
.section-title { font-size:0.95rem; font-weight:600; color:#e6edf3; }
.section-badge {
    font-family:'JetBrains Mono',monospace; font-size:0.7rem;
    background:#21262d; color:#8b949e; border-radius:10px; padding:1px 8px;
}

/* Buttons */
.stButton>button {
    background:#21262d; border:1px solid #30363d; border-radius:6px;
    color:#c9d1d9; font-size:0.82rem; font-weight:500; transition:all 0.15s;
}
.stButton>button:hover { background:#30363d; border-color:#58a6ff55; color:#58a6ff; }

/* Search input */
.stTextInput>div>div>input {
    background:#161b22; border:1px solid #30363d; border-radius:8px;
    color:#e6edf3; font-size:1rem; padding:12px 16px;
}
.stTextInput>div>div>input:focus { border-color:#388bfd; box-shadow:0 0 0 3px #388bfd18; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background:#0d1117; border-right:1px solid #21262d;
}

/* Abstract text */
.abstract-body { color:#8b949e; font-size:0.84rem; line-height:1.65; }

/* Empty state */
.empty-state {
    text-align:center; padding:4rem 2rem; color:#8b949e;
}
.empty-icon { font-size:3rem; margin-bottom:1rem; }
</style>
""", unsafe_allow_html=True)


# ── API helpers ───────────────────────────────────────────────────────────

@st.cache_data(ttl=120)
def get_health() -> dict:
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


@st.cache_data(ttl=300)
def get_categories() -> list[str]:
    try:
        r = requests.get(f"{API_BASE}/categories", timeout=5)
        return r.json() if r.status_code == 200 else []
    except Exception:
        return []


def do_search(query, top_k, dense_w, bm25_w, category) -> Optional[dict]:
    payload = {
        "query"          : query,
        "top_k"          : top_k,
        "dense_weight"   : dense_w,
        "bm25_weight"    : bm25_w,
        "category_filter": category or None,
    }
    try:
        r = requests.post(f"{API_BASE}/search", json=payload, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as e:
        st.error(f"Search error {e.response.status_code}: {e.response.text}")
    except Exception as e:
        st.error(f"Connection error — is the API running? ({e})")
    return None


def do_recommend(arxiv_id, top_k) -> Optional[dict]:
    try:
        r = requests.get(
            f"{API_BASE}/recommend/{arxiv_id}",
            params={"top_k": top_k},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Recommendation error: {e}")
    return None


# ── UI building blocks ────────────────────────────────────────────────────

def score_bar_html(label: str, value: float, color: str) -> str:
    pct = round(value * 100)
    return (
        f'<div class="score-row">'
        f'<span class="score-lbl">{label}</span>'
        f'<div class="score-bg">'
        f'<div class="score-fill" style="width:{pct}%;background:{color}"></div>'
        f'</div>'
        f'<span class="score-val">{pct}%</span>'
        f'</div>'
    )


def render_paper_card(result: dict, idx: int, allow_similar: bool = True) -> None:
    paper  = result["paper"]
    score  = result.get("score", 0)
    dense  = result.get("dense_score", 0)
    bm25   = result.get("bm25_score",  0)
    rank   = result.get("rank", idx + 1)

    # Authors
    auths = paper["authors"][:3]
    auth_str = ", ".join(auths) + (f" +{len(paper['authors'])-3} more" if len(paper['authors']) > 3 else "")

    # Category chips
    cats_html = "".join(
        f'<span class="cat-chip">{c}</span>'
        for c in paper["categories"][:4]
    )

    bars = (
        score_bar_html("Combined",  score, "linear-gradient(90deg,#1f6feb,#58a6ff)") +
        score_bar_html("Semantic",  dense, "#3fb950") +
        score_bar_html("Keyword",   bm25,  "#d29922")
    )

    st.markdown(f"""
    <div class="paper-card">
        <span class="paper-rank">#{rank}</span>
        <a class="paper-title" href="{paper['url']}" target="_blank">{paper['title']}</a>
        <div class="paper-meta">{auth_str} · {paper['published']}</div>
        <div>{cats_html}</div>
        {bars}
    </div>
    """, unsafe_allow_html=True)

    # Streamlit native controls (can't be inside HTML)
    col_a, col_b = st.columns([4, 1])
    with col_a:
        with st.expander("Read abstract"):
            st.markdown(
                f'<p class="abstract-body">{paper["abstract"]}</p>',
                unsafe_allow_html=True,
            )
    with col_b:
        if allow_similar and st.button("Find similar", key=f"sim_{paper['arxiv_id']}_{idx}"):
            st.session_state["rec_id"]    = paper["arxiv_id"]
            st.session_state["rec_title"] = paper["title"]
            st.rerun()


def render_score_chart(results: list[dict]) -> None:
    if not results:
        return

    rows = []
    for r in results[:12]:
        t = r["paper"]["title"]
        rows.append({
            "Paper"   : (t[:48] + "…") if len(t) > 48 else t,
            "Combined": round(r.get("score", 0) * 100, 1),
            "Semantic": round(r.get("dense_score", 0) * 100, 1),
            "Keyword" : round(r.get("bm25_score",  0) * 100, 1),
        })
    df = pd.DataFrame(rows)

    fig = go.Figure()
    for col, clr in [("Combined","#58a6ff"), ("Semantic","#3fb950"), ("Keyword","#d29922")]:
        fig.add_trace(go.Bar(
            name=col, x=df[col], y=df["Paper"],
            orientation="h", marker_color=clr, opacity=0.85,
        ))

    fig.update_layout(
        barmode     = "group",
        height      = max(320, len(rows) * 40),
        margin      = dict(l=10, r=10, t=10, b=10),
        paper_bgcolor = "#0d1117",
        plot_bgcolor  = "#161b22",
        font          = dict(family="Inter", color="#8b949e", size=11),
        legend        = dict(bgcolor="#161b22", bordercolor="#21262d", borderwidth=1),
        xaxis = dict(
            title="Score (%)", range=[0, 105],
            gridcolor="#21262d",
            title_font=dict(color="#8b949e"), tickfont=dict(color="#8b949e"),
        ),
        yaxis = dict(tickfont=dict(color="#c9d1d9", size=10), autorange="reversed"),
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Sidebar ───────────────────────────────────────────────────────────────

def render_sidebar():
    st.sidebar.markdown("## ⚙️ Settings")

    top_k = st.sidebar.slider("Results to show", 3, 30, 10)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Retrieval weights**")
    st.sidebar.caption("Balance semantic vs keyword matching.")
    dense_w = st.sidebar.slider("🧠 Semantic (SBERT)", 0.0, 1.0, 0.7, 0.1)
    bm25_w  = st.sidebar.slider("🔑 Keyword (BM25)",   0.0, 1.0, 0.3, 0.1)

    st.sidebar.markdown("---")
    cats = get_categories()
    cat_options = ["All categories"] + sorted(cats)
    selected = st.sidebar.selectbox("Filter by category", cat_options)
    category = "" if selected == "All categories" else selected

    st.sidebar.markdown("---")
    health = get_health()
    if health:
        st.sidebar.success(f"✓ API online · {health.get('papers_indexed','?')} papers")
        st.sidebar.caption(
            f"Model: `{health.get('embedding_model','—')}`  \n"
            f"Index: `{health.get('index_type','—')}`  \n"
            f"Dim: `{health.get('embedding_dim','—')}`"
        )
    else:
        st.sidebar.error("✗ API offline")
        st.sidebar.caption("Start with:  \n`uvicorn backend.main:app --reload`")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Try these queries**")
    examples = [
        "transformer self-attention",
        "diffusion model image synthesis",
        "graph neural network molecular",
        "federated learning privacy",
        "reinforcement learning reward shaping",
    ]
    for ex in examples:
        if st.sidebar.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state["query"]   = ex
            st.session_state["results"] = None
            st.rerun()

    return top_k, dense_w, bm25_w, category


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    # Session state defaults
    defaults = {
        "query"    : "",
        "results"  : None,
        "rec_id"   : None,
        "rec_title": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Sidebar
    top_k, dense_w, bm25_w, category = render_sidebar()

    # ── Page header ───────────────────────────────────────────────────────
    st.markdown("""
    <div class="page-header">
        <div style="display:flex;align-items:center;gap:14px">
            <span style="font-size:2.2rem">🔬</span>
            <div>
                <h1 class="page-title">arXiv Semantic Search</h1>
                <p class="page-subtitle">
                    <span class="tech-badge">FAISS</span>
                    <span class="tech-badge">SBERT</span>
                    <span class="tech-badge">BM25</span>
                    <span class="tech-badge">FastAPI</span>
                    Hybrid NLP paper recommender
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Stats row ─────────────────────────────────────────────────────────
    health = get_health()
    c1, c2, c3, c4 = st.columns(4)
    stats = [
        (c1, health.get("papers_indexed", "—"), "Papers Indexed"),
        (c2, health.get("embedding_dim",   384), "Vector Dim"),
        (c3, "FAISS",                            "Index Type"),
        (c4, "Hybrid",                           "Retrieval Mode"),
    ]
    for col, val, lbl in stats:
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{val}</div>
            <div class="metric-lbl">{lbl}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Search box ────────────────────────────────────────────────────────
    query_val = st.text_input(
        label            = "Search",
        value            = st.session_state["query"],
        placeholder      = "Search in natural language — e.g. 'attention mechanism in transformers'",
        label_visibility = "collapsed",
    )

    col_s, col_c, _ = st.columns([1, 1, 8])
    with col_s:
        search_btn = st.button("🔍 Search", type="primary", use_container_width=True)
    with col_c:
        if st.button("✕ Clear", use_container_width=True):
            st.session_state.update({"query":"", "results":None, "rec_id":None})
            st.rerun()

    if search_btn and query_val.strip():
        st.session_state["query"]  = query_val
        st.session_state["rec_id"] = None
        with st.spinner("Searching …"):
            st.session_state["results"] = do_search(
                query_val, top_k, dense_w, bm25_w, category
            )

    # ── Results ───────────────────────────────────────────────────────────
    if st.session_state["results"]:
        data    = st.session_state["results"]
        results = data.get("results", [])

        if results:
            tab_papers, tab_chart = st.tabs(["📄  Papers", "📊  Score Chart"])

            with tab_papers:
                st.markdown(f"""
                <div class="section-hdr">
                    <span class="section-title">Results for "{data['query']}"</span>
                    <span class="section-badge">{len(results)} papers</span>
                </div>
                """, unsafe_allow_html=True)
                for i, r in enumerate(results):
                    render_paper_card(r, i)

            with tab_chart:
                st.markdown("**Score breakdown** — semantic vs keyword contribution per paper")
                render_score_chart(results)

        else:
            st.warning("No results. Try a different query or remove the category filter.")

    # ── Paper-to-paper recommendations ────────────────────────────────────
    if st.session_state.get("rec_id"):
        st.markdown("---")
        st.markdown(f"""
        <div class="section-hdr">
            <span class="section-title">Papers similar to</span>
        </div>
        <p style="color:#58a6ff;font-size:0.9rem;margin:-0.5rem 0 1rem">
            "{st.session_state['rec_title']}"
        </p>
        """, unsafe_allow_html=True)

        with st.spinner("Finding similar papers …"):
            rec = do_recommend(st.session_state["rec_id"], top_k)

        if rec:
            for i, r in enumerate(rec.get("results", [])):
                render_paper_card(r, i, allow_similar=False)

        if st.button("← Back to search results"):
            st.session_state["rec_id"] = None
            st.rerun()

    # ── Empty state ───────────────────────────────────────────────────────
    if not st.session_state["results"] and not st.session_state.get("rec_id"):
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🔬</div>
            <p style="font-size:1.15rem;font-weight:600;color:#c9d1d9;margin-bottom:8px">
                Search any research topic in natural language
            </p>
            <p style="max-width:520px;margin:0 auto;font-size:0.85rem">
                Papers are ranked by a hybrid of <strong style="color:#3fb950">semantic embedding similarity</strong>
                (SBERT → FAISS) and <strong style="color:#d29922">keyword matching</strong> (BM25).
                Adjust weights in the sidebar to tune the balance.
            </p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
