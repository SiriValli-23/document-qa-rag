"""
rag_pipeline.py

Orchestrates the full RAG flow:
  1. Load PDFs              (PDFLoader)
  2. Chunk the text         (TextChunker)
  3. Index chunks           (VectorStore)
  4. Retrieve on a query    (VectorStore.query)
  5. Generate an answer     (LLMBackend — swappable)

Default backend: GroqLLM (free API, llama-3.3-70b-versatile).
Fallback: PlaceholderLLM when no API key is available.
"""

import logging
import os
import textwrap
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .pdf_loader import PDFLoader
from .chunking import TextChunker, ChunkStrategy
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM abstraction
# ---------------------------------------------------------------------------


class LLMBackend(ABC):
    """Minimal interface every LLM backend must satisfy."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Return a text answer for the given prompt string."""


class PlaceholderLLM(LLMBackend):
    """Stub backend — used only when no API key is configured.

    Returns a clear message telling the user to add a Groq API key.
    """

    def generate(self, prompt: str) -> str:  # noqa: ARG002
        return (
            "⚠️ No LLM is configured. To get real answers:\n\n"
            "1. Get a free API key at https://console.groq.com\n"
            "2. Enter it in the sidebar under **LLM Settings**, or\n"
            "3. Create a `.env` file in the project root with:\n"
            "   `GROQ_API_KEY=your_key_here`\n\n"
            "The retrieval pipeline is working correctly — "
            "only the answer generation step needs the key."
        )


class GroqLLM(LLMBackend):
    """LLM backend using the Groq API (free tier, no credit card required).

    Supported models (fast & free):
        llama-3.3-70b-versatile  — best quality (default)
        llama-3.1-8b-instant     — fastest
        mixtral-8x7b-32768       — long context

    Get a free API key at: https://console.groq.com
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ):
        """
        Args:
            api_key:     Groq API key. Falls back to GROQ_API_KEY env var.
            model:       Groq model name.
            temperature: Sampling temperature (lower = more factual).
            max_tokens:  Maximum tokens in the generated answer.
        """
        try:
            from groq import Groq  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "groq package not installed. Run: pip install groq"
            ) from exc

        resolved_key = api_key or os.getenv("GROQ_API_KEY", "")
        if not resolved_key:
            raise ValueError(
                "Groq API key not found. Pass api_key= or set GROQ_API_KEY "
                "in your environment or .env file."
            )

        self._client = Groq(api_key=resolved_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        logger.info("GroqLLM initialised (model=%s).", model)

    def generate(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content


def build_llm(api_key: Optional[str] = None) -> LLMBackend:
    """Return a GroqLLM if a key is available, otherwise PlaceholderLLM.

    Checks (in order):
        1. The api_key argument passed directly.
        2. The GROQ_API_KEY environment variable.
        3. A .env file in the current working directory.
    """
    # Try loading from .env if python-dotenv is available.
    try:
        from dotenv import load_dotenv  # noqa: PLC0415
        load_dotenv()
    except ImportError:
        pass

    resolved = api_key or os.getenv("GROQ_API_KEY", "")
    if resolved:
        try:
            return GroqLLM(api_key=resolved)
        except Exception as exc:
            logger.warning("Could not initialise GroqLLM: %s. Using placeholder.", exc)
    return PlaceholderLLM()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_index: int
    distance: float


@dataclass
class RAGResult:
    question: str
    answer: str
    sources: List[str]                          # Deduplicated source paths.
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    prompt: str = ""                            # Full prompt sent to the LLM.


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class RAGPipeline:
    """End-to-end RAG pipeline: index documents, answer questions."""

    _PROMPT_TEMPLATE = textwrap.dedent("""\
        You are a helpful assistant. Answer the question using ONLY the
        information provided in the context below. If the context does not
        contain enough information to answer confidently, say so.

        ---
        CONTEXT:
        {context}
        ---

        QUESTION:
        {question}

        ANSWER:
    """)

    def __init__(
        self,
        persist_directory: str | Path = "./chroma_db",
        collection_name: str = "document_chunks",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        chunk_strategy: ChunkStrategy | str = ChunkStrategy.OVERLAPPING,
        top_k: int = 5,
        llm: Optional[LLMBackend] = None,
    ):
        """
        Args:
            persist_directory: Where ChromaDB files are stored.
            collection_name:   ChromaDB collection name.
            embedding_model:   sentence-transformers model name.
            chunk_size:        Characters per chunk.
            chunk_overlap:     Overlap between consecutive chunks.
            chunk_strategy:    'fixed' or 'overlapping'.
            top_k:             Number of chunks to retrieve per query.
            llm:               LLMBackend instance. Defaults to PlaceholderLLM.
        """
        self.top_k = top_k
        self.llm = llm or build_llm()

        self._loader = PDFLoader()
        self._chunker = TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strategy=ChunkStrategy(chunk_strategy),
        )
        self._store = VectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_model=embedding_model,
        )

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_file(self, pdf_path: str | Path) -> int:
        """Load, chunk, and index a single PDF file.

        Args:
            pdf_path: Path to the PDF.

        Returns:
            Number of chunks added to the store.
        """
        doc = self._loader.load_file(pdf_path)
        chunks = self._chunker.chunk_text(doc.full_text, source=doc.source)
        self._store.add_chunks(chunks)
        logger.info("Indexed '%s': %d chunks.", doc.filename, len(chunks))
        return len(chunks)

    def index_directory(self, directory: str | Path) -> int:
        """Load, chunk, and index all PDFs in a directory.

        Args:
            directory: Folder containing PDF files.

        Returns:
            Total number of chunks added.
        """
        docs = self._loader.load_directory(directory)
        if not docs:
            logger.warning("No documents found in '%s'.", directory)
            return 0

        chunks = self._chunker.chunk_documents(docs)
        self._store.add_chunks(chunks)
        total = len(chunks)
        logger.info(
            "Indexed %d documents → %d total chunks from '%s'.",
            len(docs),
            total,
            directory,
        )
        return total

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def ask(
        self,
        question: str,
        source_filter: Optional[str] = None,
    ) -> RAGResult:
        """Answer a question by retrieving relevant chunks and calling the LLM.

        Args:
            question:      The user's question.
            source_filter: Optional path/name to restrict retrieval to one
                           document.

        Returns:
            RAGResult with the answer, sources, retrieved chunks, and prompt.
        """
        if not question.strip():
            raise ValueError("question must not be empty.")

        if self._store.count == 0:
            raise RuntimeError(
                "The vector store is empty. Index at least one document first."
            )

        # 1. Retrieve relevant chunks.
        raw_results = self._store.query(
            query_text=question,
            top_k=self.top_k,
            source_filter=source_filter,
        )

        retrieved = [
            RetrievedChunk(
                text=r["text"],
                source=r["source"],
                chunk_index=r["chunk_index"],
                distance=r["distance"],
            )
            for r in raw_results
        ]

        # 2. Build context block for the prompt.
        context_parts = []
        for i, chunk in enumerate(retrieved, 1):
            source_label = Path(chunk.source).name if chunk.source else "unknown"
            context_parts.append(
                f"[{i}] (source: {source_label}, chunk: {chunk.chunk_index})\n"
                f"{chunk.text}"
            )
        context = "\n\n".join(context_parts)

        # 3. Assemble the prompt.
        prompt = self._PROMPT_TEMPLATE.format(context=context, question=question)

        # 4. Generate the answer.
        answer = self.llm.generate(prompt)

        # 5. Collect unique sources.
        sources = list(dict.fromkeys(c.source for c in retrieved))

        return RAGResult(
            question=question,
            answer=answer,
            sources=sources,
            retrieved_chunks=retrieved,
            prompt=prompt,
        )

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def indexed_chunk_count(self) -> int:
        """Total chunks currently stored in the vector store."""
        return self._store.count

    def reset_index(self) -> None:
        """Delete all stored chunks (irreversible)."""
        self._store.delete_collection()
        logger.warning("Vector store index cleared.")
