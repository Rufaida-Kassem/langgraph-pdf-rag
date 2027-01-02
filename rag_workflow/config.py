"""Settings for the PDF RAG workflow.

Every value that affects models, chunking or retrieval lives here, shared by
the CLI and the Streamlit app.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Configuration shared by the PDF indexer, the graph and both interfaces."""

    pdf_path: str = "sample.pdf"                 # the PDF to ask about
    llm_model: str = "gemini-3.5-flash-lite"     # grades relevance and writes answers
    embedding_model: str = "gemini-embedding-001"  # turns text into vectors
    chunk_size: int = 500                        # characters per chunk
    chunk_overlap: int = 100                     # characters shared by neighbours
    top_k: int = 4                               # chunks retrieved per question
    web_max_results: int = 5                     # web pages read per search
    chroma_dir: str = "chroma_db"                # where the vector store is saved
    # OCR for scanned pages. Languages are Tesseract codes joined with "+", e.g. "eng+ara".
    ocr_languages: str = "eng"
    ocr_dpi: int = 300                           # render resolution for scanned pages
    ocr_min_chars: int = 20                      # pages with fewer non-whitespace chars are OCRed
    ocr_max_pages: int = 100                     # OCRed pages per PDF; 0 means no limit
    ocr_cache_dir: str = "ocr_cache"             # cached OCR text, keyed by PDF and OCR settings
    # Accounts and per-user vector stores. Every upload is stored inside data_dir.
    data_dir: str = "data"
    signup_code: str = ""                        # if set, needed to create an account
    max_pages: int = 300                         # per-PDF limit, to protect the server

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size.")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if self.web_max_results < 1:
            raise ValueError("web_max_results must be at least 1.")
        if not [part.strip() for part in self.ocr_languages.split("+") if part.strip()]:
            raise ValueError("ocr_languages must contain at least one Tesseract language code.")
        if self.ocr_dpi < 72:
            raise ValueError("ocr_dpi must be at least 72.")
        if self.ocr_min_chars < 1:
            raise ValueError("ocr_min_chars must be at least 1.")
        if self.ocr_max_pages < 0:
            raise ValueError("ocr_max_pages must be at least 0 (0 means no limit).")
        if self.max_pages < 1:
            raise ValueError("max_pages must be at least 1.")
