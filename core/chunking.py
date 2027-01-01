import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Tuple


class ChunkStrategy(str, Enum):
    FIXED = "fixed"
    OVERLAPPING = "overlapping"


@dataclass
class Chunk:
    """A single piece of text ready to be embedded."""

    text: str
    chunk_index: int
    source: str = ""
    start_char: int = 0
    end_char: int = 0
    metadata: dict = field(default_factory=dict)


BOUNDARY_PATTERN = re.compile(r"(\n\n|\.\s|\?\s|!\s|\n)")


def validate_chunk_config(chunk_size: int, chunk_overlap: int) -> None:
    """Raise ValueError if chunking parameters are invalid."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")


def snap_to_boundary(text: str, end: int, start: int, tolerance: int) -> int:
    """Nudge end backward to the nearest sentence or paragraph boundary.

    Args:
        text:      Full document text.
        end:       Proposed end character index.
        start:     Start of the current chunk (prevents going before it).
        tolerance: Maximum characters to search backward.

    Returns:
        Adjusted end index at a clean boundary, or original end if none found.
    """
    if end >= len(text):
        return end
    window_start = max(start + 1, end - tolerance)
    window = text[window_start:end]
    for match in reversed(list(BOUNDARY_PATTERN.finditer(window))):
        return window_start + match.end()
    return end


def fixed_spans(text: str, chunk_size: int) -> List[Tuple[int, int]]:
    """Return non-overlapping (start, end) spans of approximately chunk_size chars.

    Args:
        text:       Text to split.
        chunk_size: Target number of characters per span.

    Returns:
        Ordered list of (start, end) index pairs.
    """
    tolerance = max(1, chunk_size // 10)
    spans: List[Tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = snap_to_boundary(text, min(start + chunk_size, len(text)), start, tolerance)
        spans.append((start, end))
        start = end
    return spans


def overlapping_spans(text: str, chunk_size: int, chunk_overlap: int) -> List[Tuple[int, int]]:
    """Return sliding-window (start, end) spans with overlap between consecutive chunks.

    Args:
        text:          Text to split.
        chunk_size:    Target number of characters per span.
        chunk_overlap: Characters shared between consecutive spans.

    Returns:
        Ordered list of (start, end) index pairs.
    """
    tolerance = max(1, chunk_size // 10)
    step = chunk_size - chunk_overlap
    spans: List[Tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = snap_to_boundary(text, min(start + chunk_size, len(text)), start, tolerance)
        spans.append((start, end))
        if end >= len(text):
            break
        start = end - chunk_overlap
    return spans


def spans_to_chunks(text: str, spans: List[Tuple[int, int]], source: str, min_size: int) -> List[Chunk]:
    """Convert (start, end) spans into Chunk objects, discarding short chunks.

    Args:
        text:     Full document text.
        spans:    List of (start, end) character index pairs.
        source:   Document path or identifier.
        min_size: Minimum characters a chunk must have to be kept.

    Returns:
        Ordered list of Chunk objects.
    """
    chunks: List[Chunk] = []
    for idx, (start, end) in enumerate(spans):
        piece = text[start:end].strip()
        if len(piece) >= min_size:
            chunks.append(Chunk(text=piece, chunk_index=idx, source=source, start_char=start, end_char=end))
    return chunks


def chunk_text(
    text: str,
    source: str = "",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    strategy: ChunkStrategy | str = ChunkStrategy.OVERLAPPING,
    min_chunk_size: int = 50,
) -> List[Chunk]:
    """Split text into chunks using the specified strategy.

    Args:
        text:           Full document text.
        source:         Document identifier for metadata.
        chunk_size:     Target characters per chunk.
        chunk_overlap:  Overlap characters (overlapping strategy only).
        strategy:       'fixed' or 'overlapping'.
        min_chunk_size: Discard chunks shorter than this.

    Returns:
        Ordered list of Chunk objects.
    """
    if not text or not text.strip():
        return []
    validate_chunk_config(chunk_size, chunk_overlap)
    strat = ChunkStrategy(strategy)
    if strat == ChunkStrategy.FIXED:
        spans = fixed_spans(text, chunk_size)
    else:
        spans = overlapping_spans(text, chunk_size, chunk_overlap)
    return spans_to_chunks(text, spans, source, min_chunk_size)


def chunk_documents(documents, chunk_size: int = 500, chunk_overlap: int = 50,
                    strategy: ChunkStrategy | str = ChunkStrategy.OVERLAPPING) -> List[Chunk]:
    """Chunk a list of Document objects into a flat list of Chunks.

    Args:
        documents:     Iterable with .full_text and .source attributes.
        chunk_size:    Target characters per chunk.
        chunk_overlap: Overlap characters (overlapping strategy only).
        strategy:      'fixed' or 'overlapping'.

    Returns:
        Flat list of all Chunks from all documents.
    """
    all_chunks: List[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunk_text(doc.full_text, source=doc.source,
                                     chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                                     strategy=strategy))
    return all_chunks


def run_tests() -> None:
    """Run self-contained tests for chunking and report pass/fail."""
    text = " ".join(f"Sentence number {i} ends here." for i in range(80))

    results = []

    fixed = chunk_text(text, strategy=ChunkStrategy.FIXED, chunk_size=200, chunk_overlap=0)
    results.append(("fixed chunking produces chunks", len(fixed) > 0))
    results.append(("fixed chunks within size limit", all(len(c.text) <= 210 for c in fixed)))

    overlap = chunk_text(text, strategy=ChunkStrategy.OVERLAPPING, chunk_size=200, chunk_overlap=40)
    results.append(("overlapping produces more chunks than fixed", len(overlap) >= len(fixed)))

    empty = chunk_text("", strategy=ChunkStrategy.FIXED)
    results.append(("empty text returns []", empty == []))

    try:
        validate_chunk_config(100, 100)
        results.append(("overlap >= size raises ValueError", False))
    except ValueError:
        results.append(("overlap >= size raises ValueError", True))

    for name, passed in results:
        print(f"{'PASS' if passed else 'FAIL'}: {name}")


class TextChunker:
    """Thin wrapper around chunk_text for pipeline compatibility."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50,
                 strategy: ChunkStrategy | str = ChunkStrategy.OVERLAPPING,
                 min_chunk_size: int = 50):
        """Configure chunking parameters."""
        validate_chunk_config(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = ChunkStrategy(strategy)
        self.min_chunk_size = min_chunk_size

    def chunk_text(self, text: str, source: str = "") -> List[Chunk]:
        """Split text into chunks using the configured strategy."""
        return chunk_text(text, source=source, chunk_size=self.chunk_size,
                          chunk_overlap=self.chunk_overlap, strategy=self.strategy,
                          min_chunk_size=self.min_chunk_size)

    def chunk_documents(self, documents) -> List[Chunk]:
        """Chunk a list of Document objects."""
        return chunk_documents(documents, chunk_size=self.chunk_size,
                               chunk_overlap=self.chunk_overlap, strategy=self.strategy)
