"""
pdf_loader.py

Handles loading PDF files and extracting their text content.
Supports loading a single file or an entire directory of PDFs.
"""

import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

import pdfplumber

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents the extracted content of a single PDF."""

    source: str                   # Absolute path to the original file.
    filename: str                 # Bare filename (e.g. "report.pdf").
    pages: List[str] = field(default_factory=list)   # Per-page text.
    full_text: str = ""           # Concatenated text of all pages.
    page_count: int = 0


class PDFLoader:
    """Load one or more PDF files and extract their text."""

    def __init__(self, strip_whitespace: bool = True):
        """
        Args:
            strip_whitespace: Collapse consecutive blank lines and strip
                              leading/trailing whitespace from each page.
        """
        self.strip_whitespace = strip_whitespace

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_file(self, path: str | Path) -> Document:
        """Extract text from a single PDF file.

        Args:
            path: Path to the PDF file.

        Returns:
            A Document containing per-page text and the concatenated
            full text.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a PDF.
        """
        path = Path(path).resolve()
        self._validate_path(path)

        logger.info("Loading PDF: %s", path)
        pages: List[str] = []

        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if self.strip_whitespace:
                    text = self._clean(text)
                pages.append(text)
                logger.debug("  Page %d: %d characters", i + 1, len(text))

        full_text = "\n\n".join(p for p in pages if p)
        doc = Document(
            source=str(path),
            filename=path.name,
            pages=pages,
            full_text=full_text,
            page_count=len(pages),
        )
        logger.info(
            "Loaded '%s': %d pages, %d total characters",
            doc.filename,
            doc.page_count,
            len(doc.full_text),
        )
        return doc

    def load_directory(self, directory: str | Path) -> List[Document]:
        """Load every PDF found directly inside *directory*.

        Args:
            directory: Path to a folder containing PDF files.

        Returns:
            List of Documents, one per PDF. Files that fail to parse are
            skipped with a warning rather than raising.
        """
        directory = Path(directory).resolve()
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        pdf_paths = sorted(directory.glob("*.pdf"))
        if not pdf_paths:
            logger.warning("No PDF files found in %s", directory)
            return []

        documents: List[Document] = []
        for pdf_path in pdf_paths:
            try:
                documents.append(self.load_file(pdf_path))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping '%s': %s", pdf_path.name, exc)

        logger.info(
            "Loaded %d of %d PDFs from '%s'",
            len(documents),
            len(pdf_paths),
            directory,
        )
        return documents

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_path(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {path.name}")

    @staticmethod
    def _clean(text: str) -> str:
        """Strip leading/trailing whitespace and collapse blank lines."""
        lines = text.splitlines()
        cleaned: List[str] = []
        prev_blank = False
        for line in lines:
            stripped = line.strip()
            if stripped:
                cleaned.append(stripped)
                prev_blank = False
            elif not prev_blank:
                cleaned.append("")
                prev_blank = True
        return "\n".join(cleaned).strip()
