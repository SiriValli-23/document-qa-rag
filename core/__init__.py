"""
Core RAG Engine package.

Modules:
    pdf_loader   - Load and extract text from PDF files.
    chunking     - Split extracted text into manageable chunks.
    vector_store - Embed chunks and store/retrieve them via ChromaDB.
    rag_pipeline - Orchestrate retrieval and answer generation.
"""

from .pdf_loader import PDFLoader
from .chunking import TextChunker
from .vector_store import VectorStore
from .rag_pipeline import RAGPipeline

__all__ = ["PDFLoader", "TextChunker", "VectorStore", "RAGPipeline"]
