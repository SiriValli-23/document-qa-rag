"""
app.py

Streamlit UI for the Document Q&A RAG system.

Pages
-----
  Ask a Question   Upload a PDF, index it, and ask questions.
  Evaluation       Run hit-rate evaluation and compare chunking strategies.

The UI delegates all RAG logic to the `core` module via RAGPipeline.
No retrieval, embedding, or chunking code lives here.
"""

import logging
import os
import tempfile
from pathlib import Path

import streamlit as st

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Must be the very first Streamlit call.
st.set_page_config(
    page_title="Document Q&A — RAG System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — polished look
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Main title */
    .rag-title {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0;
    }
    .rag-subtitle {
        font-size: 1.05rem;
        color: #555;
        margin-top: 0.2rem;
        margin-bottom: 1.5rem;
    }
    /* Answer card */
    .answer-card {
        background: #f0f7ff;
        border-left: 5px solid #1f77b4;
        border-radius: 8px;
        padding: 1.2rem 1.5rem;
        margin: 0.8rem 0;
        font-size: 1.05rem;
        line-height: 1.7;
    }
    /* Chunk card */
    .chunk-card {
        background: #fafafa;
        border: 1px solid #e0e0e0;
        border-radius: 6px;
        padding: 0.9rem 1.1rem;
        margin: 0.5rem 0;
        font-size: 0.93rem;
    }
    .chunk-meta {
        font-size: 0.8rem;
        color: #888;
        margin-bottom: 0.4rem;
    }
    /* Source badge */
    .source-badge {
        display: inline-block;
        background: #e8f4ea;
        color: #2e7d32;
        border-radius: 4px;
        padding: 2px 10px;
        font-size: 0.85rem;
        margin: 2px 4px;
    }
    /* Section divider */
    .section-divider {
        border: none;
        border-top: 1px solid #e8e8e8;
        margin: 1.5rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Core import helper
# ---------------------------------------------------------------------------

def _load_core():
    try:
        from core import RAGPipeline  # noqa: PLC0415
        return RAGPipeline
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def _init_state() -> None:
    defaults = {
        "pipeline": None,
        "pipeline_key": None,
        "indexed_file": None,
        "indexed_tmp_path": None,   # persisted so strategy comparison can re-index
        "chat_history": [],
        "eval_results": None,
        "strategy_results": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _get_pipeline(chunk_size: int, chunk_overlap: int, strategy: str, api_key: str = ""):
    RAGPipeline = _load_core()
    if RAGPipeline is None:
        return None

    cache_key = (chunk_size, chunk_overlap, strategy, api_key)
    if (
        st.session_state.pipeline is None
        or st.session_state.pipeline_key != cache_key
    ):
        from core.rag_pipeline import build_llm  # noqa: PLC0415
        llm = build_llm(api_key=api_key or None)
        st.session_state.pipeline = RAGPipeline(
            persist_directory="./.chroma_ui",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_strategy=strategy,
            llm=llm,
        )
        st.session_state.pipeline_key = cache_key
        st.session_state.indexed_file = None
        st.session_state.indexed_tmp_path = None
    return st.session_state.pipeline


# ---------------------------------------------------------------------------
# Sidebar — instructions + settings
# ---------------------------------------------------------------------------

def _sidebar() -> dict:
    with st.sidebar:
        st.markdown("## 📄 Document Q&A")
        st.markdown("*RAG-powered PDF question answering*")
        st.markdown("---")

        st.markdown("### 📋 How to use")
        st.markdown(
            """
1. **Upload** a PDF on the *Ask a Question* page.
2. Wait for the indexing success message.
3. **Type** your question and click **Get Answer**.
4. View the answer and the source chunks used.

Switch to the **Evaluation** page to measure retrieval quality and compare chunking strategies.
            """
        )
        st.markdown("---")

        st.markdown("### ⚙️ Settings")

        st.markdown("#### 🤖 LLM")
        # Load from .env if present, allow override in sidebar
        import os
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        env_key = os.getenv("GROQ_API_KEY", "")
        api_key = st.text_input(
            "Groq API Key",
            value=env_key,
            type="password",
            placeholder="gsk_...",
            help="Free key at https://console.groq.com — no credit card needed.",
        )
        if api_key:
            st.success("✅ API key set")
        else:
            st.warning("⚠️ No API key — answers will be stubs")

        st.markdown("#### 📄 Chunking")
        strategy = st.selectbox(
            "Chunking strategy",
            options=["overlapping", "fixed"],
            index=0,
            help="How document text is split into chunks.",
        )
        chunk_size = st.slider(
            "Chunk size (chars)", min_value=100, max_value=2000, value=500, step=50
        )
        overlap_disabled = strategy == "fixed"
        chunk_overlap = st.slider(
            "Chunk overlap (chars)",
            min_value=0,
            max_value=chunk_size // 2,
            value=0 if overlap_disabled else 50,
            step=10,
            disabled=overlap_disabled,
            help="Applies to overlapping strategy only.",
        )

        st.markdown("#### 🔍 Retrieval")
        top_k = st.slider(
            "Chunks to retrieve (top-k)", min_value=1, max_value=20, value=5
        )

        st.markdown("---")
        st.caption("Embeddings: `all-MiniLM-L6-v2` · DB: ChromaDB · LLM: Groq")

    return {
        "strategy": strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap if not overlap_disabled else 0,
        "top_k": top_k,
        "api_key": api_key,
    }


# ---------------------------------------------------------------------------
# Page: Ask a Question
# ---------------------------------------------------------------------------

def _page_ask(settings: dict) -> None:
    # Title & description
    st.markdown('<p class="rag-title">📄 Document Q&A System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="rag-subtitle">'
        "Upload a PDF and ask questions — answers are grounded entirely in your document, "
        "with source citations so you can verify every response."
        "</p>",
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    RAGPipeline = _load_core()
    if RAGPipeline is None:
        st.error(
            "⚠️ The `core` package could not be imported. "
            "Run `pip install -r requirements.txt` and restart the app."
        )
        return

    pipeline = _get_pipeline(
        settings["chunk_size"], settings["chunk_overlap"], settings["strategy"],
        settings["api_key"],
    )
    pipeline.top_k = settings["top_k"]

    # ── Step 1: Upload ──────────────────────────────────────────────
    st.markdown("### 1️⃣ Upload your PDF")
    uploaded = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        label_visibility="collapsed",
        help="Only PDF files are supported.",
    )

    if uploaded is not None:
        already_indexed = st.session_state.indexed_file == uploaded.name
        if not already_indexed:
            with st.spinner(f"⏳ Indexing **{uploaded.name}** — please wait …"):
                # Write to a persistent temp file (needed later for strategy comparison).
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                tmp.write(uploaded.read())
                tmp.close()
                tmp_path = tmp.name

                try:
                    n_chunks = pipeline.index_file(tmp_path)
                    st.session_state.indexed_file = uploaded.name
                    st.session_state.indexed_tmp_path = tmp_path
                    st.session_state.chat_history = []
                    st.success(
                        f"✅ **{uploaded.name}** indexed successfully — "
                        f"**{n_chunks} chunks** stored in the vector database."
                    )
                except Exception as exc:
                    os.unlink(tmp_path)
                    st.error(f"❌ Failed to index file: {exc}")
                    logger.exception("Indexing error")
                    return
        else:
            st.info(f"ℹ️ **{uploaded.name}** is already indexed and ready.")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Step 2: Question ────────────────────────────────────────────
    st.markdown("### 2️⃣ Ask a Question")
    with st.form("question_form", clear_on_submit=True):
        question = st.text_input(
            "Your question",
            placeholder="e.g. What are the main findings of this document?",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button(
            "🔍 Get Answer", use_container_width=True, type="primary"
        )

    if submitted:
        if not question.strip():
            st.warning("⚠️ Please enter a question before clicking Get Answer.")
        elif st.session_state.indexed_file is None:
            st.warning("⚠️ Please upload a PDF first.")
        else:
            with st.spinner("🔎 Retrieving relevant chunks and generating answer …"):
                try:
                    result = pipeline.ask(question)
                    st.session_state.chat_history.insert(
                        0, {"question": question, "result": result}
                    )
                except Exception as exc:
                    st.error(f"❌ Error: {exc}")
                    logger.exception("Ask error")

    # ── Step 3: Answer display ──────────────────────────────────────
    if st.session_state.chat_history:
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.markdown("### 3️⃣ Answers")

        for entry in st.session_state.chat_history:
            q = entry["question"]
            r = entry["result"]

            st.markdown(f"**❓ {q}**")

            # Answer card
            st.markdown(
                f'<div class="answer-card">{r.answer}</div>',
                unsafe_allow_html=True,
            )

            # Source chunks
            with st.expander(f"🔍 View Source Chunks ({len(r.retrieved_chunks)})", expanded=False):
                for i, chunk in enumerate(r.retrieved_chunks, 1):
                    source_label = Path(chunk.source).name if chunk.source else "unknown"
                    st.markdown(
                        f'<div class="chunk-card">'
                        f'<div class="chunk-meta">Chunk {i} &nbsp;·&nbsp; '
                        f'<b>{source_label}</b> &nbsp;·&nbsp; '
                        f'index {chunk.chunk_index} &nbsp;·&nbsp; '
                        f'distance {chunk.distance:.4f}</div>'
                        f'{chunk.text}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            # Sources
            if r.sources:
                with st.expander("📂 Sources", expanded=False):
                    for src in r.sources:
                        st.markdown(
                            f'<span class="source-badge">📄 {Path(src).name}</span>',
                            unsafe_allow_html=True,
                        )

            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page: Evaluation
# ---------------------------------------------------------------------------

def _page_evaluation(settings: dict) -> None:
    st.markdown('<p class="rag-title">📊 Evaluation Dashboard</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="rag-subtitle">'
        "Measure retrieval quality and compare chunking strategies against a labelled dataset."
        "</p>",
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    try:
        from evaluation import EvaluationDataset, EvaluationMetrics  # noqa: PLC0415
    except ImportError:
        st.error("❌ The `evaluation` package could not be imported.")
        return

    RAGPipeline = _load_core()

    # ── Dataset overview ────────────────────────────────────────────
    st.markdown("### 📁 Evaluation Dataset")
    try:
        dataset = EvaluationDataset()
        summary = dataset.summary()

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Samples", summary["total_samples"])
        col2.metric("Categories", len(summary["categories"]))
        col3.metric("Source Documents", len(summary["source_documents"]))

        with st.expander("Sample breakdown by category"):
            for cat, count in summary["samples_per_category"].items():
                st.markdown(f"- **{cat.capitalize()}**: {count} samples")

        with st.expander("Browse all evaluation samples"):
            for sample in dataset:
                st.markdown(f"**[{sample.id}]** {sample.question}")
                st.caption(
                    f"Category: `{sample.category}` · Source: `{sample.source_document}`"
                )
                st.markdown(
                    f'<div class="chunk-card">{sample.expected_answer[:250]}…</div>',
                    unsafe_allow_html=True,
                )
                st.markdown("")

    except Exception as exc:
        st.error(f"❌ Could not load evaluation dataset: {exc}")
        return

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Hit rate evaluation ─────────────────────────────────────────
    st.markdown("### 🎯 Retrieval Hit Rate")
    st.markdown(
        "A **hit** means at least one expected source passage (≥ 80 % token overlap) "
        "was found among the retrieved chunks. Hit rate = hits ÷ total samples."
    )

    if RAGPipeline is None:
        st.warning("⚠️ Core package required. Install dependencies and restart.")
    else:
        if st.button("▶ Run Hit-Rate Evaluation", use_container_width=True, type="primary"):
            pipeline = _get_pipeline(
                settings["chunk_size"], settings["chunk_overlap"], settings["strategy"],
                settings["api_key"],
            )
            pipeline.top_k = settings["top_k"]

            if pipeline.indexed_chunk_count == 0:
                st.warning(
                    "⚠️ No documents indexed. Upload a PDF on the **Ask a Question** page first."
                )
            else:
                metrics = EvaluationMetrics(dataset)

                def _ask_fn(question: str) -> dict:
                    result = pipeline.ask(question)
                    return {
                        "answer": result.answer,
                        "retrieved_chunks": [
                            {"text": c.text} for c in result.retrieved_chunks
                        ],
                    }

                with st.spinner("⏳ Evaluating all samples …"):
                    try:
                        eval_results = metrics.retrieval_hit_rate(_ask_fn)
                        st.session_state.eval_results = eval_results
                    except Exception as exc:
                        st.error(f"❌ Evaluation failed: {exc}")
                        logger.exception("Evaluation error")

        if st.session_state.eval_results:
            er = st.session_state.eval_results
            c1, c2, c3 = st.columns(3)
            c1.metric("Hit Rate", f"{er['hit_rate'] * 100:.1f}%")
            c2.metric("Hits / Total", f"{er['total_hits']} / {er['total_samples']}")
            c3.metric("Mean Answer F1", f"{er['mean_answer_f1']:.4f}")

            with st.expander("Per-sample results"):
                for sr in er["sample_results"]:
                    icon = "✅" if sr.hit else "❌"
                    st.markdown(
                        f"{icon} **{sr.sample_id}** — {sr.question[:80]}  \n"
                        f"Answer F1: `{sr.answer_f1}` &nbsp;·&nbsp; "
                        f"Latency: `{sr.latency_seconds}s`"
                    )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Strategy comparison ─────────────────────────────────────────
    st.markdown("### ⚖️ Chunking Strategy Comparison")
    st.markdown(
        "Compares five chunking configurations on hit rate, answer F1, and latency. "
        "Requires a PDF to be indexed on the Ask page first."
    )

    strategies_cfg = [
        {"name": "fixed-256",        "chunk_size": 256,  "chunk_overlap": 0},
        {"name": "fixed-512",        "chunk_size": 512,  "chunk_overlap": 0},
        {"name": "overlap-256-32",   "chunk_size": 256,  "chunk_overlap": 32},
        {"name": "overlap-512-64",   "chunk_size": 512,  "chunk_overlap": 64},
        {"name": "overlap-1024-128", "chunk_size": 1024, "chunk_overlap": 128},
    ]

    with st.expander("Strategies being compared"):
        for cfg in strategies_cfg:
            st.markdown(
                f"- **{cfg['name']}** — chunk size `{cfg['chunk_size']}`, "
                f"overlap `{cfg['chunk_overlap']}`"
            )

    if RAGPipeline is not None and st.button(
        "▶ Run Strategy Comparison", use_container_width=True
    ):
        if not st.session_state.indexed_tmp_path or not Path(
            st.session_state.indexed_tmp_path
        ).exists():
            st.warning(
                "⚠️ No indexed PDF found. Upload a PDF on the Ask page first."
            )
        else:
            metrics = EvaluationMetrics(dataset)
            indexed_path = st.session_state.indexed_tmp_path

            def _factory(strategy_name: str, chunk_size: int, chunk_overlap: int):
                chunk_strategy = "fixed" if chunk_overlap == 0 else "overlapping"
                from core.rag_pipeline import build_llm  # noqa: PLC0415
                p = RAGPipeline(
                    persist_directory=f"./.chroma_eval_{strategy_name}",
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    chunk_strategy=chunk_strategy,
                    top_k=settings["top_k"],
                    llm=build_llm(api_key=settings["api_key"] or None),
                )
                p.index_file(indexed_path)
                return p

            with st.spinner("⏳ Running strategy comparison — this may take a minute …"):
                try:
                    strategy_results = metrics.compare_chunking_strategies(
                        _factory, strategies_cfg
                    )
                    st.session_state.strategy_results = strategy_results
                except Exception as exc:
                    st.error(f"❌ Comparison failed: {exc}")
                    logger.exception("Strategy comparison error")

    if st.session_state.strategy_results:
        st.markdown("Results sorted by hit rate (best first):")
        rows = [r.as_dict() for r in st.session_state.strategy_results]
        st.dataframe(rows, use_container_width=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    _init_state()
    settings = _sidebar()

    page = st.sidebar.radio(
        "Navigate",
        options=["Ask a Question", "Evaluation"],
        index=0,
    )

    if page == "Ask a Question":
        _page_ask(settings)
    else:
        _page_evaluation(settings)


if __name__ == "__main__":
    main()
