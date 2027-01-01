import os
import textwrap
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .pdf_loader import PDFLoader, load_pdf, load_pdf_directory
from .chunking import TextChunker, ChunkStrategy, chunk_text, chunk_documents
from .vector_store import VectorStore


class LLMBackend(ABC):
    """Interface that every LLM backend must implement."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Return a text answer for the given prompt."""


class PlaceholderLLM(LLMBackend):
    """Returned by build_llm when no API key is available.

    Produces a message guiding the user to configure a Groq key.
    """

    def generate(self, prompt: str) -> str:
        """Return a setup instruction instead of a real answer."""
        return (
            "⚠️ No LLM is configured. To get real answers:\n\n"
            "1. Get a free API key at https://console.groq.com\n"
            "2. Enter it in the sidebar under **LLM Settings**, or\n"
            "3. Create a `.env` file with: GROQ_API_KEY=your_key_here"
        )


class GroqLLM(LLMBackend):
    """LLM backend powered by the Groq API (free tier, no GPU required).

    Args:
        api_key:     Groq API key. Falls back to GROQ_API_KEY env var.
        model:       Groq model to use.
        temperature: Sampling temperature — lower is more factual.
        max_tokens:  Maximum tokens in the generated response.
    """

    def __init__(self, api_key: Optional[str] = None,
                 model: str = "llama-3.3-70b-versatile",
                 temperature: float = 0.2,
                 max_tokens: int = 1024):
        """Initialise the Groq client with an API key."""
        from groq import Groq
        resolved_key = api_key or os.getenv("GROQ_API_KEY", "")
        if not resolved_key:
            raise ValueError(
                "Groq API key not found. Pass api_key= or set GROQ_API_KEY."
            )
        self._client = Groq(api_key=resolved_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str) -> str:
        """Call the Groq API and return the generated text."""
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content


def build_llm(api_key: Optional[str] = None) -> LLMBackend:
    """Return GroqLLM if a key is available, otherwise PlaceholderLLM.

    Args:
        api_key: Optional Groq API key. Also checks GROQ_API_KEY env var
                 and a .env file in the working directory.

    Returns:
        A configured LLMBackend ready to generate answers.
    """
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    resolved = api_key or os.getenv("GROQ_API_KEY", "")
    if resolved:
        try:
            return GroqLLM(api_key=resolved)
        except Exception:
            pass
    return PlaceholderLLM()


PROMPT_TEMPLATE = textwrap.dedent("""\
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


@dataclass
class RetrievedChunk:
    """A chunk returned by the vector store for a query."""

    text: str
    source: str
    chunk_index: int
    distance: float


@dataclass
class RAGResult:
    """The complete output of a single RAG query."""

    question: str
    answer: str
    sources: List[str]
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    prompt: str = ""


def build_context(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered context block for the prompt.

    Args:
        chunks: Ordered list of retrieved chunks.

    Returns:
        A formatted string with each chunk labelled by source and index.
    """
    parts = []
    for i, chunk in enumerate(chunks, 1):
        label = Path(chunk.source).name if chunk.source else "unknown"
        parts.append(f"[{i}] (source: {label}, chunk: {chunk.chunk_index})\n{chunk.text}")
    return "\n\n".join(parts)


def results_to_chunks(raw: List[dict]) -> List[RetrievedChunk]:
    """Convert raw vector store query results to RetrievedChunk objects.

    Args:
        raw: List of dicts from VectorStore.query().

    Returns:
        List of RetrievedChunk dataclass instances.
    """
    return [
        RetrievedChunk(
            text=r["text"],
            source=r["source"],
            chunk_index=r["chunk_index"],
            distance=r["distance"],
        )
        for r in raw
    ]


def deduplicate_sources(chunks: List[RetrievedChunk]) -> List[str]:
    """Return unique source paths preserving the order they first appear.

    Args:
        chunks: Retrieved chunks with source paths.

    Returns:
        Ordered list of unique source path strings.
    """
    return list(dict.fromkeys(c.source for c in chunks))


class RAGPipeline:
    """End-to-end RAG pipeline: index PDFs then answer questions from them."""

    def __init__(self, persist_directory: str | Path = "./chroma_db",
                 collection_name: str = "document_chunks",
                 embedding_model: str = "all-MiniLM-L6-v2",
                 chunk_size: int = 500,
                 chunk_overlap: int = 50,
                 chunk_strategy: ChunkStrategy | str = ChunkStrategy.OVERLAPPING,
                 top_k: int = 5,
                 llm: Optional[LLMBackend] = None):
        """
        Args:
            persist_directory: Where ChromaDB stores its files.
            collection_name:   ChromaDB collection name.
            embedding_model:   sentence-transformers model name.
            chunk_size:        Characters per chunk.
            chunk_overlap:     Overlap characters (overlapping strategy only).
            chunk_strategy:    'fixed' or 'overlapping'.
            top_k:             Chunks to retrieve per query.
            llm:               LLM backend — defaults to build_llm().
        """
        self.top_k = top_k
        self.llm = llm or build_llm()
        self._loader = PDFLoader()
        self._chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                                    strategy=ChunkStrategy(chunk_strategy))
        self._store = VectorStore(persist_directory=persist_directory,
                                  collection_name=collection_name,
                                  embedding_model=embedding_model)

    def index_file(self, pdf_path: str | Path) -> int:
        """Load, chunk, and index a single PDF file.

        Args:
            pdf_path: Path to the PDF.

        Returns:
            Number of chunks stored.
        """
        doc = load_pdf(pdf_path)
        chunks = self._chunker.chunk_text(doc.full_text, source=doc.source)
        self._store.add_chunks(chunks)
        return len(chunks)

    def index_directory(self, directory: str | Path) -> int:
        """Load, chunk, and index all PDFs in a directory.

        Args:
            directory: Folder containing PDF files.

        Returns:
            Total chunks stored across all documents.
        """
        docs = load_pdf_directory(directory)
        if not docs:
            return 0
        chunks = self._chunker.chunk_documents(docs)
        self._store.add_chunks(chunks)
        return len(chunks)

    def ask(self, question: str, source_filter: Optional[str] = None) -> RAGResult:
        """Answer a question by retrieving relevant chunks and calling the LLM.

        Args:
            question:      The user's question.
            source_filter: Optional source path to restrict retrieval to one document.

        Returns:
            RAGResult with answer, sources, retrieved chunks, and the prompt used.

        Raises:
            ValueError: If question is empty.
            RuntimeError: If no documents have been indexed yet.
        """
        if not question.strip():
            raise ValueError("question must not be empty.")
        if self._store.count == 0:
            raise RuntimeError("Vector store is empty. Index at least one document first.")

        raw = self._store.query(query_text=question, top_k=self.top_k, source_filter=source_filter)
        chunks = results_to_chunks(raw)
        context = build_context(chunks)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        answer = self.llm.generate(prompt)
        return RAGResult(
            question=question,
            answer=answer,
            sources=deduplicate_sources(chunks),
            retrieved_chunks=chunks,
            prompt=prompt,
        )

    def reset_index(self) -> None:
        """Delete all stored chunks from the vector store."""
        self._store.delete_collection()

    @property
    def indexed_chunk_count(self) -> int:
        """Total chunks currently stored in the vector store."""
        return self._store.count


def run_tests() -> None:
    """Run self-contained tests for rag_pipeline utilities and report pass/fail."""
    results = []

    llm = PlaceholderLLM()
    answer = llm.generate("anything")
    results.append(("PlaceholderLLM returns non-empty string", isinstance(answer, str) and len(answer) > 0))

    class EchoLLM(LLMBackend):
        def generate(self, prompt: str) -> str:
            return "echo: " + prompt[:20]

    results.append(("custom LLM backend works", EchoLLM().generate("hello") == "echo: hello"))

    from .chunking import Chunk
    chunks = [
        RetrievedChunk(text="a", source="/docs/x.pdf", chunk_index=0, distance=0.1),
        RetrievedChunk(text="b", source="/docs/x.pdf", chunk_index=1, distance=0.2),
        RetrievedChunk(text="c", source="/docs/y.pdf", chunk_index=0, distance=0.3),
    ]
    sources = deduplicate_sources(chunks)
    results.append(("deduplicate_sources keeps order", sources == ["/docs/x.pdf", "/docs/y.pdf"]))

    context = build_context(chunks)
    results.append(("build_context contains chunk labels", "[1]" in context and "[2]" in context))

    for name, passed in results:
        print(f"{'PASS' if passed else 'FAIL'}: {name}")
