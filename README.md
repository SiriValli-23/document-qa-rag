# Document Q&A — Core RAG Engine

A modular Retrieval-Augmented Generation (RAG) backend that indexes PDF
documents and answers natural-language questions against them.

---

## Architecture

```
document-qa-rag/
├── core/
│   ├── __init__.py        # Package exports
│   ├── pdf_loader.py      # PDF → Document (text extraction)
│   ├── chunking.py        # Document text → Chunks
│   ├── vector_store.py    # Chunks → ChromaDB (embed + store + query)
│   └── rag_pipeline.py    # Orchestration + LLM placeholder
├── data/
│   └── pdfs/              # Drop your PDF files here
├── requirements.txt
└── README.md
```

### Module responsibilities

| Module | Responsibility |
|--------|---------------|
| `pdf_loader.py` | Loads one file or an entire directory of PDFs. Returns `Document` objects with per-page and full text. |
| `chunking.py` | Splits document text into `Chunk` objects. Supports **fixed** (non-overlapping) and **overlapping** (sliding window) strategies. |
| `vector_store.py` | Encodes chunks with `sentence-transformers` (`all-MiniLM-L6-v2`), upserts them into a ChromaDB collection, and retrieves the top-k most similar chunks for a query. |
| `rag_pipeline.py` | Ties the pipeline together. Exposes `index_file`, `index_directory`, and `ask`. The LLM layer is a clean `LLMBackend` ABC — swap `PlaceholderLLM` for any real model. |

---

## Quick start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Index documents

```python
from core import RAGPipeline

pipeline = RAGPipeline(persist_directory="./chroma_db")

# Index a single file
pipeline.index_file("data/pdfs/my_document.pdf")

# Or index all PDFs in a folder
pipeline.index_directory("data/pdfs/")

print(f"Indexed {pipeline.indexed_chunk_count} chunks.")
```

### 3. Ask a question

```python
result = pipeline.ask("What are the main findings of the report?")

print("Answer:", result.answer)
print("Sources:", result.sources)

for chunk in result.retrieved_chunks:
    print(f"  [{chunk.source}] chunk {chunk.chunk_index} (dist={chunk.distance})")
```

---

## Replacing the LLM

`PlaceholderLLM` returns a stub message so the pipeline runs without any
API keys. Replace it by implementing `LLMBackend`:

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

Any backend that subclasses `LLMBackend` and implements `generate(prompt: str) -> str`
will work: Anthropic Claude, local Ollama, Google Gemini, etc.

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

---

## Chunking strategies

**Fixed** (`ChunkStrategy.FIXED`)  
Non-overlapping windows. Faster to build; each piece of text appears
exactly once in the index.

**Overlapping** (`ChunkStrategy.OVERLAPPING`)  
Sliding windows that share `chunk_overlap` characters with the previous
chunk. Improves recall for sentences that fall near chunk boundaries.

Both strategies snap split points to sentence/paragraph boundaries within
a small tolerance to avoid cutting words mid-stream.
