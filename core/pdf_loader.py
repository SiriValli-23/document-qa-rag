from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pdfplumber


@dataclass
class Document:
    """Text content extracted from a single PDF file."""

    source: str
    filename: str
    pages: List[str] = field(default_factory=list)
    full_text: str = ""
    page_count: int = 0


def validate_pdf_path(path: Path) -> None:
    """Raise if path does not exist or is not a PDF file."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")


def clean_page_text(text: str) -> str:
    """Strip leading/trailing whitespace and collapse consecutive blank lines."""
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


def extract_pages(path: Path) -> List[str]:
    """Open a PDF and return per-page text, cleaning each page."""
    with pdfplumber.open(path) as pdf:
        return [clean_page_text(page.extract_text() or "") for page in pdf.pages]


def pages_to_document(path: Path, pages: List[str]) -> Document:
    """Combine extracted pages into a Document dataclass."""
    full_text = "\n\n".join(p for p in pages if p)
    return Document(
        source=str(path),
        filename=path.name,
        pages=pages,
        full_text=full_text,
        page_count=len(pages),
    )


def load_pdf(path: str | Path) -> Document:
    """Load a single PDF file and return its extracted text as a Document.

    Args:
        path: Path to the PDF file.

    Returns:
        Document with per-page text, full text, and metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path does not point to a PDF.
    """
    resolved = Path(path).resolve()
    validate_pdf_path(resolved)
    pages = extract_pages(resolved)
    return pages_to_document(resolved, pages)


def load_pdf_directory(directory: str | Path) -> List[Document]:
    """Load all PDF files found directly inside a directory.

    Args:
        directory: Folder containing PDF files.

    Returns:
        List of Documents. Files that fail to parse are skipped silently.

    Raises:
        NotADirectoryError: If the path is not a directory.
    """
    resolved = Path(directory).resolve()
    if not resolved.is_dir():
        raise NotADirectoryError(f"Not a directory: {resolved}")
    docs: List[Document] = []
    for pdf_path in sorted(resolved.glob("*.pdf")):
        try:
            docs.append(load_pdf(pdf_path))
        except Exception:
            pass
    return docs


def run_tests() -> None:
    """Run self-contained tests for pdf_loader and report pass/fail."""
    import tempfile, os

    results = []

    path = Path("/nonexistent/file.pdf")
    try:
        load_pdf(path)
        results.append(("missing file raises FileNotFoundError", False))
    except FileNotFoundError:
        results.append(("missing file raises FileNotFoundError", True))

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
        f.write(b"not a pdf")
        tmp = f.name
    try:
        load_pdf(tmp)
        results.append(("non-pdf extension raises ValueError", False))
    except ValueError:
        results.append(("non-pdf extension raises ValueError", True))
    finally:
        os.unlink(tmp)

    with tempfile.TemporaryDirectory() as tmpdir:
        docs = load_pdf_directory(tmpdir)
        results.append(("empty directory returns []", docs == []))

    try:
        load_pdf_directory("/nonexistent/dir")
        results.append(("bad directory raises NotADirectoryError", False))
    except NotADirectoryError:
        results.append(("bad directory raises NotADirectoryError", True))

    cleaned = clean_page_text("  hello  \n\n\n  world  ")
    results.append(("clean_page_text collapses blanks", cleaned == "hello\n\nworld"))

    for name, passed in results:
        print(f"{'PASS' if passed else 'FAIL'}: {name}")


class PDFLoader:
    """Thin wrapper around load_pdf / load_pdf_directory for pipeline compatibility."""

    def load_file(self, path: str | Path) -> Document:
        """Load a single PDF. See load_pdf for full docs."""
        return load_pdf(path)

    def load_directory(self, directory: str | Path) -> List[Document]:
        """Load all PDFs in a directory. See load_pdf_directory for full docs."""
        return load_pdf_directory(directory)
