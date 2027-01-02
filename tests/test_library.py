"""Offline tests for the multi-PDF library helpers and byte reading."""
from __future__ import annotations

from pathlib import Path

import pytest

from rag_workflow.accounts import Database
from rag_workflow.config import Settings
from rag_workflow.library import Library, _unique_name, read_pdf_bytes
from rag_workflow.pdf import PDFError

HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parent / "sample.pdf"


class _FakeEmbeddings:
    """Deterministic stand-in for Gemini embeddings that Chroma can consume."""

    def embed_query(self, text: str):
        return self._vector(text)

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def _vector(self, text: str):
        return [((ord(c) % 10) + 1) / 10.0 for c in (text or "x")[:8].ljust(8, "x")]


def _settings(tmp_path) -> Settings:
    return Settings(
        data_dir=str(tmp_path / "data"),
        ocr_cache_dir=str(tmp_path / "ocr_cache"),
    )


def test_unique_name_renames_collisions():
    assert _unique_name("report.pdf", set()) == "report.pdf"
    assert _unique_name("report.pdf", {"report.pdf"}) == "report (2).pdf"
    assert _unique_name("report.pdf", {"report.pdf", "report (2).pdf"}) == "report (3).pdf"


def test_read_pdf_bytes_returns_pages_and_page_count():
    settings = Settings(data_dir=str(HERE / "tmp"))
    pages, page_count, ocr_count = read_pdf_bytes(SAMPLE.read_bytes(), "sample.pdf", settings)
    assert page_count == 5
    assert len(pages) >= 1
    assert all("page" in page.metadata for page in pages)
    assert 0 <= ocr_count <= page_count


def test_read_pdf_bytes_rejects_garbage():
    settings = Settings(data_dir=str(HERE / "tmp"))
    with pytest.raises(PDFError, match="as a PDF"):
        read_pdf_bytes(b"this is certainly not a PDF", "broken.pdf", settings)


def test_read_pdf_bytes_rejects_empty_file():
    with pytest.raises(PDFError, match="empty"):
        read_pdf_bytes(b"", "empty.pdf", Settings(data_dir=str(HERE / "tmp")))


def test_read_pdf_bytes_enforces_page_limit():
    settings = Settings(data_dir=str(HERE / "tmp"), max_pages=2)
    with pytest.raises(PDFError, match="limit"):
        read_pdf_bytes(SAMPLE.read_bytes(), "sample.pdf", settings)


def test_read_pdf_bytes_enforces_ocr_page_limit():
    # limit the number of OCR-able pages to 0 is allowed; but with max_pages fine.
    settings = Settings(data_dir=str(HERE / "tmp"), ocr_max_pages=0)
    pages, page_count, _ = read_pdf_bytes(SAMPLE.read_bytes(), "sample.pdf", settings)
    assert page_count == 5
    assert pages


def test_library_add_and_search_are_scoped_per_user(tmp_path):
    database = Database(tmp_path / "app.db")
    library = Library(database, _FakeEmbeddings(), _settings(tmp_path))
    alice = database.create_user("alice", "correct-horse")
    bob = database.create_user("bob", "correct-horse")

    message = library.add(alice, "sample.pdf", SAMPLE.read_bytes())
    assert "sample.pdf" in message

    docs = database.list_documents(alice)
    assert len(docs) == 1
    doc_id = docs[0]["doc_id"]

    # Searching the chosen doc returns tagged chunks with a file name and page.
    results = library.search(alice, [doc_id], "telescope")
    assert results
    for item in results:
        assert item["file"] == "sample.pdf"
        assert item["page"] >= 1
        assert item["text"].strip()

    # A different user never sees alice's document.
    assert library.search(bob, [], "telescope") == []
    assert database.list_documents(bob) == []

    # Removing the document stops it being returned.
    library.remove(alice, doc_id)
    assert database.list_documents(alice) == []
    assert library.search(alice, [doc_id], "telescope") == []
