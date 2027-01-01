# Document Q&A — RAG System

A modular Retrieval-Augmented Generation (RAG) system with a Streamlit UI
and an evaluation framework. Built across two feature branches that merge
into a complete application.

| Branch | Owner | Scope |
|--------|-------|-------|
| `feature/core-rag` | Person A | PDF loading, chunking, embeddings, retrieval, pipeline |
| `feature/ui-evaluation` | Person B | Streamlit UI, evaluation dataset, metrics |

---

## Project structure

```
document-qa-rag/
├── app.py                         # Streamlit UI (Person B)
├── core/
│   ├── __init__.py
│   ├── pdf_loader.py              # PDF → Document
│   ├── chunking.py                # Document → Chunks (fixed / overlapping)
│   ├── vector_store.py            # Embed + store + retrieve (ChromaDB)
│   └── rag_pipeline.py            # End-to-end orchestration + LLM hook
├── evaluation/
│   ├── __init__.py
│   ├── dataset.py                 # Load & validate evaluation_set.json
│   └── metrics.py                 # Hit rate + strategy comparison
├── data/
│   ├── pdfs/                      # Drop your PDF files here
│   └── evaluation_set.json        # 8 labelled Q&A samples
├── requirements.txt
└── README.md
```

---

## Quick start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the UI

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

### 3. Use the UI

**Ask a Question page**
1. Upload a PDF using the file uploader.
2. Wait for indexing to finish (chunk count is shown on success).
3. Type a question and press **Ask ➜**.
4. The answer, retrieved chunks (with source + distance), and source files
   are displayed in collapsible panels.

**Evaluation page**
- See a breakdown of the bundled evaluation dataset (8 samples across 4
  categories).
- Run **hit-rate evaluation** against your indexed document.
- Run **strategy comparison** to see how five chunking configurations
  compare on hit rate, answer F1, and latency.

---

## Core RAG engine (Person A)

### Module responsibilities

| Module | Responsibility |
|--------|---------------|
| `pdf_loader.py` | Loads one file or a directory of PDFs. Returns `Document` objects with per-page text and a concatenated `full_text`. |
| `chunking.py` | Splits text into `Chunk` objects. Supports **fixed** (non-overlapping) and **overlapping** (sliding window) strategies; both snap to sentence/paragraph boundaries. |
| `vector_store.py` | Encodes chunks with `sentence-transformers` (`all-MiniLM-L6-v2`), upserts them into a ChromaDB collection (cosine similarity), and retrieves the top-k most similar chunks for a query. |
| `rag_pipeline.py` | Ties it all together. Exposes `index_file`, `index_directory`, and `ask`. The LLM layer is a clean `LLMBackend` ABC — swap `PlaceholderLLM` for any real model. |

### Programmatic use

```python
from core import RAGPipeline

pipeline = RAGPipeline(persist_directory="./chroma_db")
pipeline.index_file("data/pdfs/my_document.pdf")

result = pipeline.ask("What are the main findings of the report?")
print(result.answer)
print(result.sources)
```

### Replacing the LLM

`PlaceholderLLM` returns a stub so the pipeline works without API keys.
Swap it by subclassing `LLMBackend`:

```python
import openai
from core.rag_pipeline import LLMBackend, RAGPipeline

class OpenAIBackend(LLMBackend):
    def generate(self, prompt: str) -> str:
        response = openai.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content

pipeline = RAGPipeline(llm=OpenAIBackend())
```

---

## Evaluation (Person B)

### Dataset (`data/evaluation_set.json`)

Eight labelled samples covering definitions, concepts, and comparisons
in the RAG/NLP domain. Each sample has:

| Field | Description |
|-------|-------------|
| `id` | Unique identifier |
| `question` | The evaluation question |
| `expected_answer` | Reference (gold) answer |
| `source_passages` | Passages that must appear in retrieved chunks |
| `source_document` | Originating PDF filename |
| `category` | Semantic tag (`definition`, `concept`, `comparison`) |

### Metrics (`evaluation/metrics.py`)

**`token_f1(expected, generated)`**  
Token-level F1 between reference and generated answers — no external
model required.

**`passage_hit(source_passages, retrieved_texts)`**  
Returns `True` when any expected passage has ≥ 80 % token overlap with
any retrieved chunk.

**`EvaluationMetrics.retrieval_hit_rate(ask_fn)`**  
Runs `ask_fn` on every sample and reports hit rate, mean F1, and
per-sample breakdowns.

**`EvaluationMetrics.compare_chunking_strategies(pipeline_factory, strategies)`**  
Rebuilds the pipeline under each configuration and compares hit rate,
mean F1, and latency side by side.

### Programmatic use

```python
from evaluation import EvaluationDataset, EvaluationMetrics
from core import RAGPipeline

pipeline = RAGPipeline()
pipeline.index_file("data/pdfs/my_document.pdf")

def ask_fn(question):
    r = pipeline.ask(question)
    return {
        "answer": r.answer,
        "retrieved_chunks": [{"text": c.text} for c in r.retrieved_chunks],
    }

metrics = EvaluationMetrics()
results = metrics.retrieval_hit_rate(ask_fn)
print(f"Hit rate: {results['hit_rate'] * 100:.1f}%")
```

---

## Configuration reference

| Parameter | Default | Description |
|-----------|---------|-------------|
| `persist_directory` | `./chroma_db` | ChromaDB storage path |
| `collection_name` | `document_chunks` | ChromaDB collection name |
| `embedding_model` | `all-MiniLM-L6-v2` | sentence-transformers model |
| `chunk_size` | `500` | Characters per chunk |
| `chunk_overlap` | `50` | Overlap characters (overlapping strategy) |
| `chunk_strategy` | `overlapping` | `fixed` or `overlapping` |
| `top_k` | `5` | Chunks retrieved per query |
