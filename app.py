import logging
import os
import tempfile
from pathlib import Path

import streamlit as st

logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.app-title { font-size: 2.2rem; font-weight: 700; color: #1f77b4; margin-bottom: 0; }
.app-sub   { font-size: 1rem; color: #666; margin-top: 0.2rem; margin-bottom: 1.2rem; }
.answer-box {
    background: #f0f7ff;
    border-left: 5px solid #1f77b4;
    border-radius: 8px;
    padding: 1.1rem 1.4rem;
    font-size: 1.03rem;
    line-height: 1.75;
    margin: 0.6rem 0 1rem 0;
}
.chunk-box {
    background: #fafafa;
    border: 1px solid #e0e0e0;
    border-radius: 6px;
    padding: 0.8rem 1rem;
    margin: 0.4rem 0;
    font-size: 0.91rem;
}
.chunk-meta { font-size: 0.78rem; color: #999; margin-bottom: 0.35rem; }
.source-tag {
    display: inline-block;
    background: #e8f5e9;
    color: #2e7d32;
    border-radius: 4px;
    padding: 2px 10px;
    font-size: 0.83rem;
    margin: 2px 3px;
}
</style>
""", unsafe_allow_html=True)


def load_pipeline_class():
    """Import RAGPipeline from core, returning None if unavailable."""
    try:
        from core import RAGPipeline
        return RAGPipeline
    except ImportError:
        return None


def load_env_api_key() -> str:
    """Load GROQ_API_KEY from a .env file or environment variable."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    return os.getenv("GROQ_API_KEY", "")


def init_session_state() -> None:
    """Set default values for all session state keys used by the app."""
    defaults = {
        "pipeline": None,
        "pipeline_key": None,
        "indexed_file": None,
        "indexed_tmp_path": None,
        "chat_history": [],
        "eval_results": None,
        "strategy_results": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_or_create_pipeline(chunk_size: int, chunk_overlap: int,
                            strategy: str, api_key: str, model: str = "openai/gpt-oss-120b"):
    """Return a cached RAGPipeline, rebuilding only when settings change.

    Args:
        chunk_size:    Characters per chunk.
        chunk_overlap: Overlap characters.
        strategy:      'fixed' or 'overlapping'.
        api_key:       Groq API key string.
        model:         Groq model name to use for generation.

    Returns:
        A configured RAGPipeline, or None if core is unavailable.
    """
    RAGPipeline = load_pipeline_class()
    if RAGPipeline is None:
        return None
    cache_key = (chunk_size, chunk_overlap, strategy, api_key, model)
    if st.session_state.pipeline is None or st.session_state.pipeline_key != cache_key:
        from core.rag_pipeline import GroqLLM, PlaceholderLLM
        if api_key:
            try:
                llm = GroqLLM(api_key=api_key, model=model)
            except Exception:
                llm = PlaceholderLLM()
        else:
            llm = PlaceholderLLM()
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


def render_sidebar() -> dict:
    """Render sidebar with instructions, API key input, and settings.

    Returns:
        Dict of active settings: strategy, chunk_size, chunk_overlap,
        top_k, api_key.
    """
    with st.sidebar:
        st.markdown("## 📄 Document Q&A")
        st.caption("RAG-powered PDF question answering")
        st.divider()

        st.markdown("**How to use**")
        st.markdown(
            "1. Enter your Groq API key below.\n"
            "2. Upload a PDF on the **Ask** tab.\n"
            "3. Type a question and click **Get Answer**.\n"
            "4. Switch to **Evaluation** to measure retrieval quality."
        )
        st.divider()

        st.markdown("**🤖 LLM**")
        api_key = st.text_input(
            "Groq API Key",
            value=load_env_api_key(),
            type="password",
            placeholder="gsk_...",
            help="Free key at https://console.groq.com — no credit card needed.",
        )
        if api_key:
            st.success("✅ API key set")
        else:
            st.warning("⚠️ No key — answers will be stubs")

        model = st.selectbox(
            "Model",
            options=[
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "qwen/qwen3.8-27b",
                "allam-2-7b",
            ],
            index=0,
            help="Models available on your Groq account.",
        )

        st.markdown("**📄 Chunking**")
        strategy = st.selectbox("Strategy", ["overlapping", "fixed"])
        chunk_size = st.slider("Chunk size (chars)", 100, 2000, 500, 50)
        chunk_overlap = st.slider(
            "Overlap (chars)", 0, chunk_size // 2,
            0 if strategy == "fixed" else 50, 10,
            disabled=(strategy == "fixed"),
        )

        st.markdown("**🔍 Retrieval**")
        top_k = st.slider("Top-k chunks", 1, 20, 5)

        st.divider()
        st.caption("Embeddings: `all-MiniLM-L6-v2`\nDB: ChromaDB · LLM: Groq")

    return {
        "strategy": strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": 0 if strategy == "fixed" else chunk_overlap,
        "top_k": top_k,
        "api_key": api_key,
        "model": model,
    }


def render_chunk_card(chunk, index: int) -> None:
    """Render a single retrieved chunk as a styled card.

    Args:
        chunk: A RetrievedChunk object.
        index: 1-based display index.
    """
    source_label = Path(chunk.source).name if chunk.source else "unknown"
    st.markdown(
        f'<div class="chunk-box">'
        f'<div class="chunk-meta">Chunk {index} &nbsp;·&nbsp; '
        f'<b>{source_label}</b> &nbsp;·&nbsp; '
        f'index {chunk.chunk_index} &nbsp;·&nbsp; '
        f'distance {chunk.distance:.4f}</div>'
        f'{chunk.text}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_answer_entry(question: str, result) -> None:
    """Render a question, its answer card, chunk expander, and sources.

    Args:
        question: The user's question string.
        result:   RAGResult from the pipeline.
    """
    st.markdown(f"**❓ {question}**")
    st.markdown(f'<div class="answer-box">{result.answer}</div>', unsafe_allow_html=True)

    with st.expander(f"🔍 Source Chunks ({len(result.retrieved_chunks)})"):
        for i, chunk in enumerate(result.retrieved_chunks, 1):
            render_chunk_card(chunk, i)

    if result.sources:
        with st.expander("📂 Sources"):
            for src in result.sources:
                st.markdown(
                    f'<span class="source-tag">📄 {Path(src).name}</span>',
                    unsafe_allow_html=True,
                )
    st.divider()


def index_uploaded_pdf(pipeline, uploaded_file) -> bool:
    """Save the uploaded file to disk, index it, and update session state.

    Args:
        pipeline:      Active RAGPipeline instance.
        uploaded_file: Streamlit UploadedFile object.

    Returns:
        True if indexing succeeded, False otherwise.
    """
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp.write(uploaded_file.read())
    tmp.close()

    try:
        n_chunks = pipeline.index_file(tmp.name)
        st.session_state.indexed_file = uploaded_file.name
        st.session_state.indexed_tmp_path = tmp.name
        st.session_state.chat_history = []
        st.success(
            f"✅ **{uploaded_file.name}** indexed — **{n_chunks} chunks** in vector DB."
        )
        return True
    except Exception as exc:
        os.unlink(tmp.name)
        st.error(f"❌ Indexing failed: {exc}")
        return False


def page_ask(settings: dict) -> None:
    """Render the Ask a Question page.

    Args:
        settings: Dict from render_sidebar() with chunking and API settings.
    """
    st.markdown('<p class="app-title">📄 Document Q&A</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-sub">Upload a PDF, ask questions, get grounded answers with source citations.</p>',
        unsafe_allow_html=True,
    )

    if load_pipeline_class() is None:
        st.error("⚠️ Core package unavailable. Run `pip install -r requirements.txt`.")
        return

    pipeline = get_or_create_pipeline(
        settings["chunk_size"], settings["chunk_overlap"],
        settings["strategy"], settings["api_key"], settings["model"],
    )
    pipeline.top_k = settings["top_k"]

    st.markdown("### 1️⃣ Upload PDF")
    uploaded = st.file_uploader("Upload a PDF file", type=["pdf"], label_visibility="collapsed")

    if uploaded is not None:
        if st.session_state.indexed_file != uploaded.name:
            with st.spinner(f"Indexing {uploaded.name} …"):
                index_uploaded_pdf(pipeline, uploaded)
        else:
            st.info(f"ℹ️ **{uploaded.name}** is already indexed.")

    st.divider()
    st.markdown("### 2️⃣ Ask a Question")

    with st.form("ask_form", clear_on_submit=True):
        question = st.text_input(
            "Question", placeholder="e.g. What are the main findings?",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("🔍 Get Answer", use_container_width=True, type="primary")

    if submitted:
        if not question.strip():
            st.warning("⚠️ Please enter a question.")
        elif st.session_state.indexed_file is None:
            st.warning("⚠️ Please upload a PDF first.")
        else:
            with st.spinner("Retrieving and generating answer …"):
                try:
                    result = pipeline.ask(question)
                    st.session_state.chat_history.insert(0, {"question": question, "result": result})
                except Exception as exc:
                    st.error(f"❌ {exc}")

    if st.session_state.chat_history:
        st.divider()
        st.markdown("### 3️⃣ Answers")
        for entry in st.session_state.chat_history:
            render_answer_entry(entry["question"], entry["result"])


def page_evaluation(settings: dict) -> None:
    """Render the Evaluation Dashboard page.

    Args:
        settings: Dict from render_sidebar() with chunking and API settings.
    """
    st.markdown('<p class="app-title">📊 Evaluation Dashboard</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-sub">Measure retrieval quality and compare chunking strategies.</p>',
        unsafe_allow_html=True,
    )

    try:
        from evaluation import EvaluationDataset, EvaluationMetrics
    except ImportError:
        st.error("❌ Evaluation package unavailable.")
        return

    RAGPipeline = load_pipeline_class()

    st.markdown("### 📁 Dataset")
    try:
        dataset = EvaluationDataset()
        summary = dataset.summary()
        c1, c2, c3 = st.columns(3)
        c1.metric("Samples", summary["total_samples"])
        c2.metric("Categories", len(summary["categories"]))
        c3.metric("Source Docs", len(summary["source_documents"]))

        with st.expander("By category"):
            for cat, count in summary["samples_per_category"].items():
                st.markdown(f"- **{cat.capitalize()}**: {count}")

        with st.expander("Browse samples"):
            for s in dataset:
                st.markdown(f"**[{s.id}]** {s.question}")
                st.caption(f"`{s.category}` · `{s.source_document}`")
                st.markdown(f'<div class="chunk-box">{s.expected_answer[:220]}…</div>',
                            unsafe_allow_html=True)
                st.markdown("")
    except Exception as exc:
        st.error(f"❌ Could not load dataset: {exc}")
        return

    st.divider()
    st.markdown("### 🎯 Retrieval Hit Rate")
    st.caption("A hit = at least one expected passage found (≥80% token overlap) in retrieved chunks.")

    if RAGPipeline is None:
        st.warning("⚠️ Core package required.")
    elif st.button("▶ Run Evaluation", type="primary", use_container_width=True):
        pipeline = get_or_create_pipeline(
            settings["chunk_size"], settings["chunk_overlap"],
            settings["strategy"], settings["api_key"], settings["model"],
        )
        pipeline.top_k = settings["top_k"]

        if pipeline.indexed_chunk_count == 0:
            st.warning("⚠️ Upload a PDF on the Ask page first.")
        else:
            def ask_fn(q: str) -> dict:
                r = pipeline.ask(q)
                return {"answer": r.answer, "retrieved_chunks": [{"text": c.text} for c in r.retrieved_chunks]}

            with st.spinner("Evaluating …"):
                try:
                    st.session_state.eval_results = EvaluationMetrics(dataset).retrieval_hit_rate(ask_fn)
                except Exception as exc:
                    st.error(f"❌ {exc}")

    if st.session_state.eval_results:
        er = st.session_state.eval_results
        c1, c2, c3 = st.columns(3)
        c1.metric("Hit Rate", f"{er['hit_rate'] * 100:.1f}%")
        c2.metric("Hits / Total", f"{er['total_hits']} / {er['total_samples']}")
        c3.metric("Mean F1", f"{er['mean_answer_f1']:.4f}")
        with st.expander("Per-sample results"):
            for sr in er["sample_results"]:
                icon = "✅" if sr.hit else "❌"
                st.markdown(f"{icon} **{sr.sample_id}** — {sr.question[:80]}  \nF1: `{sr.answer_f1}` · `{sr.latency_seconds}s`")

    st.divider()
    st.markdown("### ⚖️ Chunking Strategy Comparison")
    st.caption("Tests 5 chunking configs on hit rate, F1, and latency. Requires an indexed PDF.")

    strategies = [
        {"name": "fixed-256",        "chunk_size": 256,  "chunk_overlap": 0},
        {"name": "fixed-512",        "chunk_size": 512,  "chunk_overlap": 0},
        {"name": "overlap-256-32",   "chunk_size": 256,  "chunk_overlap": 32},
        {"name": "overlap-512-64",   "chunk_size": 512,  "chunk_overlap": 64},
        {"name": "overlap-1024-128", "chunk_size": 1024, "chunk_overlap": 128},
    ]

    with st.expander("Strategies"):
        for cfg in strategies:
            st.markdown(f"- **{cfg['name']}** — size `{cfg['chunk_size']}`, overlap `{cfg['chunk_overlap']}`")

    if RAGPipeline is not None and st.button("▶ Run Strategy Comparison", use_container_width=True):
        indexed_path = st.session_state.indexed_tmp_path
        if not indexed_path or not Path(indexed_path).exists():
            st.warning("⚠️ Upload a PDF on the Ask page first.")
        else:
            def factory(name: str, size: int, overlap: int):
                from core.rag_pipeline import GroqLLM, PlaceholderLLM
                if settings["api_key"]:
                    try:
                        llm = GroqLLM(api_key=settings["api_key"], model=settings["model"])
                    except Exception:
                        llm = PlaceholderLLM()
                else:
                    llm = PlaceholderLLM()
                p = RAGPipeline(
                    persist_directory=f"./.chroma_eval_{name}",
                    chunk_size=size,
                    chunk_overlap=overlap,
                    chunk_strategy="fixed" if overlap == 0 else "overlapping",
                    top_k=settings["top_k"],
                    llm=llm,
                )
                p.index_file(indexed_path)
                return p

            with st.spinner("Comparing strategies …"):
                try:
                    st.session_state.strategy_results = (
                        EvaluationMetrics(dataset).compare_chunking_strategies(factory, strategies)
                    )
                except Exception as exc:
                    st.error(f"❌ {exc}")

    if st.session_state.strategy_results:
        st.dataframe([r.as_dict() for r in st.session_state.strategy_results], use_container_width=True)


init_session_state()
settings = render_sidebar()

tab_ask, tab_eval = st.tabs(["📄 Ask a Question", "📊 Evaluation"])

with tab_ask:
    page_ask(settings)

with tab_eval:
    page_evaluation(settings)
