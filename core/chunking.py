"""
chunking.py

Splits extracted text into chunks suitable for embedding.

Supported strategies
--------------------
fixed       Split into non-overlapping windows of exactly `chunk_size`
            characters.

overlapping Split into windows of `chunk_size` characters that advance
            by `chunk_step` characters, so consecutive chunks share
            `chunk_size - chunk_step` characters of context.

Both strategies try to split at sentence or paragraph boundaries within
a small tolerance window so chunks do not cut words mid-stream.
"""

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List

logger = logging.getLogger(__name__)


class ChunkStrategy(str, Enum):
    FIXED = "fixed"
    OVERLAPPING = "overlapping"


@dataclass
class Chunk:
    """A single piece of text ready to be embedded."""

    text: str
    chunk_index: int          # Position in the ordered sequence of chunks.
    source: str = ""          # Originating document path/name.
    start_char: int = 0       # Character offset in the original full text.
    end_char: int = 0
    metadata: dict = field(default_factory=dict)


class TextChunker:
    """Split document text into chunks using configurable strategies."""

    # Characters we consider clean split points (descending preference).
    _SPLIT_PATTERN = re.compile(r"(\n\n|\.\s|\?\s|!\s|\n)")

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        strategy: ChunkStrategy | str = ChunkStrategy.OVERLAPPING,
        min_chunk_size: int = 50,
    ):
        """
        Args:
            chunk_size:    Target number of characters per chunk.
            chunk_overlap: Characters of overlap between consecutive chunks
                           (used only by the overlapping strategy).
            strategy:      'fixed' or 'overlapping'.
            min_chunk_size: Chunks shorter than this are discarded.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = ChunkStrategy(strategy)
        self.min_chunk_size = min_chunk_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_text(self, text: str, source: str = "") -> List[Chunk]:
        """Split *text* into chunks using the configured strategy.

        Args:
            text:   The full document text to split.
            source: Identifier (filename / path) for metadata.

        Returns:
            Ordered list of Chunk objects.
        """
        if not text or not text.strip():
            logger.warning("chunk_text received empty text for source '%s'.", source)
            return []

        if self.strategy == ChunkStrategy.FIXED:
            spans = self._fixed_spans(text)
        else:
            spans = self._overlapping_spans(text)

        chunks: List[Chunk] = []
        for idx, (start, end) in enumerate(spans):
            piece = text[start:end].strip()
            if len(piece) < self.min_chunk_size:
                logger.debug("Discarding short chunk (%d chars) at index %d.", len(piece), idx)
                continue
            chunks.append(
                Chunk(
                    text=piece,
                    chunk_index=idx,
                    source=source,
                    start_char=start,
                    end_char=end,
                )
            )

        logger.info(
            "Chunked '%s' into %d chunks (strategy=%s, size=%d, overlap=%d).",
            source or "<unnamed>",
            len(chunks),
            self.strategy.value,
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks

    def chunk_documents(self, documents) -> List[Chunk]:
        """Convenience wrapper: chunk a list of Document objects.

        Args:
            documents: Iterable of objects with `.full_text` and `.source`
                       attributes (e.g. pdf_loader.Document).

        Returns:
            Flat list of all chunks from all documents, with re-indexed
            chunk_index values per document.
        """
        all_chunks: List[Chunk] = []
        for doc in documents:
            chunks = self.chunk_text(doc.full_text, source=doc.source)
            all_chunks.extend(chunks)
        return all_chunks

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fixed_spans(self, text: str) -> List[tuple[int, int]]:
        """Non-overlapping windows; each starts where the previous ended."""
        spans: List[tuple[int, int]] = []
        start = 0
        length = len(text)
        while start < length:
            end = min(start + self.chunk_size, length)
            end = self._snap_to_boundary(text, end, start)
            spans.append((start, end))
            start = end
        return spans

    def _overlapping_spans(self, text: str) -> List[tuple[int, int]]:
        """Sliding windows that advance by (chunk_size - chunk_overlap)."""
        step = self.chunk_size - self.chunk_overlap
        spans: List[tuple[int, int]] = []
        start = 0
        length = len(text)
        while start < length:
            end = min(start + self.chunk_size, length)
            end = self._snap_to_boundary(text, end, start)
            spans.append((start, end))
            if end >= length:
                break
            start = end - self.chunk_overlap
        return spans

    def _snap_to_boundary(self, text: str, end: int, start: int) -> int:
        """Nudge *end* backward to the nearest sentence/paragraph boundary.

        Searches a tolerance window of up to 10 % of chunk_size so chunks
        do not drift far from the target size.
        """
        if end >= len(text):
            return end

        tolerance = max(1, self.chunk_size // 10)
        window_start = max(start + 1, end - tolerance)
        window = text[window_start:end]

        # Walk backward through the window looking for a clean break.
        for match in reversed(list(self._SPLIT_PATTERN.finditer(window))):
            return window_start + match.end()

        return end  # No boundary found; keep the hard cut.
