"""
vector_store.py

Embeds text chunks with sentence-transformers and stores them in ChromaDB.
Provides similarity search to retrieve the most relevant chunks for a query.
"""

import logging
import uuid
from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from .chunking import Chunk

logger = logging.getLogger(__name__)

# Default embedding model: small, fast, and well-suited for semantic search.
DEFAULT_MODEL = "all-MiniLM-L6-v2"


class VectorStore:
    """Persist chunk embeddings in ChromaDB and query them by similarity."""

    def __init__(
        self,
        persist_directory: str | Path = "./chroma_db",
        collection_name: str = "document_chunks",
        embedding_model: str = DEFAULT_MODEL,
    ):
        """
        Args:
            persist_directory: Folder where ChromaDB stores its files.
            collection_name:   Name of the ChromaDB collection to use.
            embedding_model:   HuggingFace model name for sentence-transformers.
        """
        self.persist_directory = Path(persist_directory).resolve()
        self.collection_name = collection_name

        logger.info("Loading embedding model '%s' ...", embedding_model)
        self.encoder = SentenceTransformer(embedding_model)
        logger.info("Embedding model loaded.")

        self._client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB collection '%s' ready (path=%s, %d existing docs).",
            self.collection_name,
            self.persist_directory,
            self._collection.count(),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: List[Chunk]) -> None:
        """Embed and store a list of Chunk objects.

        Duplicate chunks (same text) are silently skipped via stable IDs.

        Args:
            chunks: Chunks produced by TextChunker.
        """
        if not chunks:
            logger.warning("add_chunks called with an empty list.")
            return

        texts = [c.text for c in chunks]
        logger.info("Embedding %d chunks ...", len(texts))
        embeddings = self.encoder.encode(texts, show_progress_bar=False).tolist()

        ids = [self._stable_id(c) for c in chunks]
        metadatas = [
            {
                "source": c.source,
                "chunk_index": c.chunk_index,
                "start_char": c.start_char,
                "end_char": c.end_char,
                **c.metadata,
            }
            for c in chunks
        ]

        # upsert avoids errors when the same chunk is indexed again.
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        logger.info(
            "Stored %d chunks in collection '%s'.",
            len(chunks),
            self.collection_name,
        )

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        source_filter: Optional[str] = None,
    ) -> List[dict]:
        """Retrieve the top-k most similar chunks for a query.

        Args:
            query_text:    The user's question or search string.
            top_k:         Number of results to return.
            source_filter: If given, restrict results to chunks from this
                           source (exact match on the 'source' metadata field).

        Returns:
            List of dicts, each containing:
                - text       (str)  The chunk text.
                - source     (str)  Originating document path.
                - chunk_index (int) Position in the source document.
                - distance   (float) Cosine distance (lower = more similar).
                - metadata   (dict) All stored metadata fields.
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

        formatted: List[dict] = []
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            formatted.append(
                {
                    "text": text,
                    "source": meta.get("source", ""),
                    "chunk_index": meta.get("chunk_index", -1),
                    "distance": round(dist, 6),
                    "metadata": meta,
                }
            )

        logger.info(
            "Query returned %d results (top_k=%d).",
            len(formatted),
            top_k,
        )
        return formatted

    def delete_collection(self) -> None:
        """Drop the entire collection (irreversible)."""
        self._client.delete_collection(self.collection_name)
        logger.warning("Deleted collection '%s'.", self.collection_name)
        # Re-create an empty one so the object stays usable.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        """Number of chunks currently stored."""
        return self._collection.count()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _stable_id(chunk: Chunk) -> str:
        """Generate a deterministic ID so re-indexing the same chunk is safe."""
        key = f"{chunk.source}::{chunk.start_char}::{chunk.end_char}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, key))
