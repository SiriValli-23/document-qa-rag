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
from typing import Optional

import streamlit as st

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config (must be the very first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Lazy import of core — graceful degradation if not yet installed
# ---------------------------------------------------------------------------

def _load_core():
    """Import and return RAGPipeline, or None if the package is missing."""
    try:
        from core import RAGPipeline  # noqa: PLC0415
        return RAGPipeline
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------

def _init_state() -> None:
    defaults = {
        "pipeline": None,
        "indexed_file": None,
        "chat_history": [],        # list of {"question": str, "result": RAGResult}
        "eval_results": None,
        "strategy_results": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _get_pipeline(chunk_size: int, chunk_overlap: int, strategy: str):
    """Return a cached RAGPipeline, rebuilding it when settings change."""
    RAGPipeline = _load_core()
    if RAGPipeline is None:
        return None

    cache_key = (chunk_size, chunk_overlap, strategy)
    if (
        st.session_state.pipeline is None
        or st.session_state.get("_pipeline_key") != cache_key
    ):
        st.session_state.pipeline = RAGPipeline(
            persist_directory="./.chroma_ui",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_strategy=strategy,
        )
        st.session_state["_pipeline_key"] = cache_key
        st.session_state.indexed_file = None  # new pipeline = nothing indexed yet

    return st.session_state.pipeline


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def _sidebar() -> dict:
    """Render sidebar controls and return the active settings."""
    with st.sidebar:
        st.title("⚙️ Settings")

        st.subheader("Chunking")
        strategy = st.selectbox(
            "Strategy",
            options=["overlapping", "fixed"],
            index=0,
            help="How the document text is split into chunks.",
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
            help="Only applies to the overlapping strategy.",
        )

        st.subheader("Retrieval")
        top_k = st.slider(
            "Chunks to retrieve (top-k)", min_value=1, max_value=20, value=5
        )

        st.markdown("---")
        st.caption("Core RAG engine: `feature/core-rag`")

    return {
        "strategy": strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap if not overlap_disabled else 0,
        "top_k": top_k,
    }


# ---------------------------------------------------------------------------
# Page: Ask a Question
# ---------------------------------------------------------------------------

def _page_ask(settings: dict) -> None:
    st.header("📄 Ask a Question")

    RAGPipeline = _load_core()
    if RAGPipeline is None:
        st.error(
            "The `core` package is not installed. "
            "Install dependencies from `requirements.txt` and try again."
        )
        return

    pipeline = _get_pipeline(
        settings["chunk_size"], settings["chunk_overlap"], settings["strategy"]
    )
    pipeline.top_k = settings["top_k"]

    # --- PDF upload ---
    st.subheader("1. Upload a PDF")
    uploaded = st.file_uploader(
        "Choose a PDF file", type=["pdf"], label_visibility="collapsed"
    )

    if uploaded is not None:
        already_indexed = st.session_state.indexed_file == uploaded.name
        if not already_indexed:
            with st.spinner(f"Indexing **{uploaded.name}** …"):
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=".pdf"
                ) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = tmp.name
                try:
                    n_chunks = pipeline.index_file(tmp_path)
                    st.session_state.indexed_file = uploaded.name
                    st.session_state.chat_history = []
                    st.success(
                        f"✅ Indexed **{uploaded.name}** into **{n_chunks}** chunks."
                    )
                except Exception as exc:
                    st.error(f"Failed to index file: {exc}")
                    logger.exception("Indexing error")
                    return
                finally:
                    os.unlink(tmp_path)
        else:
            st.info(f"**{uploaded.name}** is already indexed.")

    # --- Question input ---
    st.subheader("2. Ask a Question")
    with st.form("question_form", clear_on_submit=True):
        question = st.text_input(
            "Your question",
            placeholder="e.g. What are the main findings of this report?",
        )
        submitted = st.form_submit_button("Ask ➜", use_container_width=True)

    if submitted:
        if not question.strip():
            st.warning("Please enter a question.")
        elif st.session_state.indexed_file is None:
            st.warning("Please upload and index a PDF first.")
        else:
            with st.spinner("Retrieving and generating answer …"):
                try:
                    result = pipeline.ask(question)
                    st.session_state.chat_history.insert(
                        0, {"question": question, "result": result}
                    )
                except Exception as exc:
                    st.error(f"Error: {exc}")
                    logger.exception("Ask error")

    # --- Answer display ---
    if st.session_state.chat_history:
        st.subheader("3. Answer")
        for entry in st.session_state.chat_history:
            q = entry["question"]
            r = entry["result"]

            with st.container():
                st.markdown(f"**Q: {q}**")

                with st.expander("📝 Answer", expanded=True):
                    st.write(r.answer)

                with st.expander(
                    f"🔍 Retrieved Chunks ({len(r.retrieved_chunks)})", expanded=False
                ):
                    for i, chunk in enumerate(r.retrieved_chunks, 1):
                        source_label = Path(chunk.source).name if chunk.source else "unknown"
                        st.markdown(
                            f"**Chunk {i}** &nbsp;·&nbsp; "
                            f"`{source_label}` &nbsp;·&nbsp; "
                            f"chunk index {chunk.chunk_index} &nbsp;·&nbsp; "
                            f"distance `{chunk.distance:.4f}`"
                        )
                        st.text(chunk.text)
                        if i < len(r.retrieved_chunks):
                            st.markdown("---")

                if r.sources:
                    with st.expander("📂 Sources", expanded=False):
                        for src in r.sources:
                            st.markdown(f"- `{Path(src).name}`")

                st.markdown("---")


# ---------------------------------------------------------------------------
# Page: Evaluation
# ---------------------------------------------------------------------------

def _page_evaluation(settings: dict) -> None:
    st.header("📊 Evaluation")

    try:
        from evaluation import EvaluationDataset, EvaluationMetrics  # noqa: PLC0415
    except ImportError:
        st.error("The `evaluation` package could not be imported.")
        return

    RAGPipeline = _load_core()

    # --- Dataset overview ---
    st.subheader("Dataset Overview")
    try:
        dataset = EvaluationDataset()
        summary = dataset.summary()

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Samples", summary["total_samples"])
        col2.metric("Categories", len(summary["categories"]))
        col3.metric("Source Documents", len(summary["source_documents"]))

        with st.expander("Sample breakdown by category"):
            for cat, count in summary["samples_per_category"].items():
                st.markdown(f"- **{cat}**: {count}")

        with st.expander("Browse evaluation samples"):
            for sample in dataset:
                st.markdown(f"**[{sample.id}]** {sample.question}")
                st.caption(f"Category: {sample.category} · Source: {sample.source_document}")
                st.text(f"Expected answer: {sample.expected_answer[:200]}…")
                st.markdown("---")

    except Exception as exc:
        st.error(f"Could not load evaluation dataset: {exc}")
        return

    # --- Hit rate evaluation ---
    st.subheader("Retrieval Hit Rate")

    if RAGPipeline is None:
        st.warning(
            "The `core` package is not available. "
            "Hit-rate evaluation requires an indexed pipeline."
        )
    else:
        with st.expander("ℹ️ What is hit rate?"):
            st.markdown(
                "A retrieval **hit** occurs when at least one expected source "
                "passage from a sample is found (≥ 80 % token overlap) among "
                "the chunks the pipeline retrieves. "
                "**Hit rate** is the fraction of samples that are hits."
            )

        if st.button("▶ Run hit-rate evaluation", use_container_width=True):
            pipeline = _get_pipeline(
                settings["chunk_size"], settings["chunk_overlap"], settings["strategy"]
            )
            pipeline.top_k = settings["top_k"]

            if pipeline.indexed_chunk_count == 0:
                st.warning(
                    "No documents are indexed. "
                    "Go to **Ask a Question** and upload a PDF first."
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

                with st.spinner("Evaluating …"):
                    try:
                        eval_results = metrics.retrieval_hit_rate(_ask_fn)
                        st.session_state.eval_results = eval_results
                    except Exception as exc:
                        st.error(f"Evaluation failed: {exc}")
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
                        f"F1: `{sr.answer_f1}` · Latency: `{sr.latency_seconds}s`"
                    )

    # --- Chunking strategy comparison ---
    st.subheader("Chunking Strategy Comparison")

    if RAGPipeline is None:
        st.info("Core package required for strategy comparison.")
        return

    strategies_cfg = [
        {"name": "fixed-256",       "chunk_size": 256, "chunk_overlap": 0},
        {"name": "fixed-512",       "chunk_size": 512, "chunk_overlap": 0},
        {"name": "overlap-256-32",  "chunk_size": 256, "chunk_overlap": 32},
        {"name": "overlap-512-64",  "chunk_size": 512, "chunk_overlap": 64},
        {"name": "overlap-1024-128","chunk_size": 1024, "chunk_overlap": 128},
    ]

    with st.expander("Strategies to compare"):
        for cfg in strategies_cfg:
            st.markdown(
                f"- **{cfg['name']}** — size `{cfg['chunk_size']}`, "
                f"overlap `{cfg['chunk_overlap']}`"
            )

    if st.button("▶ Run strategy comparison", use_container_width=True):
        pipeline_ref = _get_pipeline(
            settings["chunk_size"], settings["chunk_overlap"], settings["strategy"]
        )
        if pipeline_ref.indexed_chunk_count == 0:
            st.warning("Index at least one PDF before running strategy comparison.")
        else:
            metrics = EvaluationMetrics(dataset)

            def _factory(strategy_name: str, chunk_size: int, chunk_overlap: int):
                chunk_strategy = "fixed" if chunk_overlap == 0 else "overlapping"
                p = RAGPipeline(
                    persist_directory=f"./.chroma_eval_{strategy_name}",
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    chunk_strategy=chunk_strategy,
                    top_k=settings["top_k"],
                )
                # Re-index the same file under the new chunking config.
                if st.session_state.indexed_file:
                    indexed_path = st.session_state.get("_last_indexed_path")
                    if indexed_path and Path(indexed_path).exists():
                        p.index_file(indexed_path)
                return p

            with st.spinner("Comparing strategies (this may take a moment) …"):
                try:
                    strategy_results = metrics.compare_chunking_strategies(
                        _factory, strategies_cfg
                    )
                    st.session_state.strategy_results = strategy_results
                except Exception as exc:
                    st.error(f"Comparison failed: {exc}")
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
        "Page",
        options=["Ask a Question", "Evaluation"],
        index=0,
    )

    if page == "Ask a Question":
        _page_ask(settings)
    else:
        _page_evaluation(settings)


if __name__ == "__main__":
    main()
