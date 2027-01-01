import uuid
from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from .chunking import Chunk

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def stable_chunk_id(chunk: Chunk) -> str:
    """Generate a deterministic UUID for a chunk based on its position in the source.

    Args:
        chunk: A Chunk with source, start_char, and end_char set.

    Returns:
        A UUID5 string that is stable across re-indexing runs.
    """
    key = f"{chunk.source}::{chunk.start_char}::{chunk.end_char}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def chunk_to_metadata(chunk: Chunk) -> dict:
    """Extract storable metadata fields from a Chunk.

    Args:
        chunk: Source Chunk object.

    Returns:
        Dict of metadata fields suitable for ChromaDB storage.
    """
    return {
        "source": chunk.source,
        "chunk_index": chunk.chunk_index,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
        **chunk.metadata,
    }


def format_query_results(results: dict) -> List[dict]:
    """Convert raw ChromaDB query results into a clean list of dicts.

    Args:
        results: Raw response from collection.query().

    Returns:
        List of dicts with text, source, chunk_index, distance, metadata.
    """
    return [
        {
            "text": text,
            "source": meta.get("source", ""),
            "chunk_index": meta.get("chunk_index", -1),
            "distance": round(dist, 6),
            "metadata": meta,
        }
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]


def build_chroma_collection(persist_directory: str, collection_name: str):
    """Create or open a ChromaDB persistent collection with cosine similarity.

    Args:
        persist_directory: Path where ChromaDB stores its files.
        collection_name:   Name of the collection to open or create.

    Returns:
        A ChromaDB Collection object.
    """
    client = chromadb.PersistentClient(
        path=persist_directory,
        settings=Settings(anonymized_telemetry=False),
    )
    return client, client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


class VectorStore:
    """Embed chunks with sentence-transformers and persist them in ChromaDB."""

    def __init__(self, persist_directory: str | Path = "./chroma_db",
                 collection_name: str = "document_chunks",
                 embedding_model: str = DEFAULT_EMBEDDING_MODEL):
        """
        Args:
            persist_directory: Folder where ChromaDB stores its files.
            collection_name:   ChromaDB collection name.
            embedding_model:   sentence-transformers model name.
        """
        self.persist_directory = Path(persist_directory).resolve()
        self.collection_name = collection_name
        self.encoder = SentenceTransformer(embedding_model)
        self._client, self._collection = build_chroma_collection(
            str(self.persist_directory), collection_name
        )

    def add_chunks(self, chunks: List[Chunk]) -> None:
        """Embed and upsert chunks into the collection.

        Args:
            chunks: List of Chunk objects to embed and store.
        """
        if not chunks:
            return
        texts = [c.text for c in chunks]
        embeddings = self.encoder.encode(texts, show_progress_bar=False).tolist()
        self._collection.upsert(
            ids=[stable_chunk_id(c) for c in chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[chunk_to_metadata(c) for c in chunks],
        )

    def query(self, query_text: str, top_k: int = 5,
              source_filter: Optional[str] = None) -> List[dict]:
        """Retrieve the top-k most similar chunks for a query.

        Args:
            query_text:    The user's question or search string.
            top_k:         Maximum number of results to return.
            source_filter: If given, restrict results to this source path.

        Returns:
            List of dicts with text, source, chunk_index, distance, metadata.

        Raises:
            ValueError: If query_text is empty.
        """
        if not query_text.strip():
            raise ValueError("query_text must not be empty.")
        query_embedding = self.encoder.encode([query_text], show_progress_bar=False).tolist()
        where = {"source": source_filter} if source_filter else None
        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self._collection.count() or 1),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return format_query_results(results)

    def delete_collection(self) -> None:
        """Drop and recreate the collection, clearing all stored chunks."""
        self._client.delete_collection(self.collection_name)
        self._client, self._collection = build_chroma_collection(
            str(self.persist_directory), self.collection_name
        )

    @property
    def count(self) -> int:
        """Number of chunks currently stored."""
        return self._collection.count()


def run_tests() -> None:
    """Run self-contained tests for vector_store utilities and report pass/fail."""
    from .chunking import Chunk

    results = []

    c = Chunk(text="hello world", chunk_index=0, source="/docs/a.pdf", start_char=0, end_char=11)
    id1 = stable_chunk_id(c)
    id2 = stable_chunk_id(c)
    results.append(("stable_chunk_id is deterministic", id1 == id2))

    c2 = Chunk(text="different", chunk_index=1, source="/docs/b.pdf", start_char=5, end_char=14)
    results.append(("different chunks get different ids", stable_chunk_id(c) != stable_chunk_id(c2)))

    meta = chunk_to_metadata(c)
    results.append(("chunk_to_metadata has source", meta["source"] == "/docs/a.pdf"))
    results.append(("chunk_to_metadata has chunk_index", meta["chunk_index"] == 0))

    for name, passed in results:
        print(f"{'PASS' if passed else 'FAIL'}: {name}")
