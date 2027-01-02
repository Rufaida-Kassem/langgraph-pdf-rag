"""Offline tests for PDF loading, chunking and the Chroma index."""

from __future__ import annotations

import hashlib
import re
from io import BytesIO
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from pypdf import PdfReader, PdfWriter

from rag_workflow import pdf as pdf_module
from rag_workflow.config import Settings
from rag_workflow.pdf import (
    PDFError,
    _choose_page_text,
    build_vector_store,
    load_pages,
    search_chunks,
)

SAMPLE_PDF = Path(__file__).resolve().parents[1] / "sample.pdf"


class WordEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings: shared words give similar vectors."""

    def __init__(self, size: int = 512):
        self.size = size
        self.document_batches = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.01] * self.size
        for word in re.findall(r"\w+", text.lower()):
            index = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size
            vector[index] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches += 1
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def blank_pdf(pages: int = 1) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def mixed_pdf() -> bytes:
    """A text page copied from sample.pdf followed by a page with no text layer."""
    writer = PdfWriter()
    writer.add_page(PdfReader(SAMPLE_PDF).pages[0])
    writer.add_blank_page(width=300, height=300)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_sample_pdf_keeps_original_page_numbers():
    pages = load_pages(SAMPLE_PDF)

    assert len(pages) == 5
    assert [page.metadata["page"] for page in pages] == [1, 2, 3, 4, 5]
    assert "18 hexagonal segments" in pages[2].page_content
    assert "Kapton" in pages[3].page_content
    assert "cryocooler" in pages[4].page_content


def test_missing_pdf_has_a_clear_error(tmp_path):
    with pytest.raises(PDFError, match="PDF not found"):
        load_pages(tmp_path / "missing.pdf")


def test_non_pdf_file_has_a_clear_error(tmp_path):
    path = tmp_path / "not-a.pdf"
    path.write_text("hello", encoding="utf-8")
    with pytest.raises(PDFError, match="as a PDF"):
        load_pages(path)


def test_pdf_without_text_has_a_clear_error(tmp_path, monkeypatch):
    path = tmp_path / "blank.pdf"
    path.write_bytes(blank_pdf())
    monkeypatch.setattr(pdf_module, "_check_ocr_ready", lambda settings, path: "tesseract")
    monkeypatch.setattr(pdf_module, "_ocr_page", lambda data, index, settings: "")
    settings = Settings(ocr_cache_dir=str(tmp_path / "ocr"))
    with pytest.raises(PDFError, match="no extractable text"):
        load_pages(path, settings=settings)


def test_scanned_pages_are_ocred_and_mixed_pdf_keeps_page_numbers(tmp_path, monkeypatch):
    path = tmp_path / "mixed.pdf"
    path.write_bytes(mixed_pdf())
    calls: list[int] = []

    monkeypatch.setattr(pdf_module, "_check_ocr_ready", lambda settings, path: "tesseract")

    def fake_ocr(data, page_index, settings):
        calls.append(page_index)
        return "Scanned page text about the orbit."

    monkeypatch.setattr(pdf_module, "_ocr_page", fake_ocr)
    settings = Settings(ocr_cache_dir=str(tmp_path / "ocr"))

    pages = load_pages(path, settings=settings)

    assert [page.metadata["page"] for page in pages] == [1, 2]
    assert pages[0].metadata.get("ocr") is None
    assert "James Webb" in pages[0].page_content
    assert pages[1].metadata["ocr"] is True
    assert pages[1].page_content == "Scanned page text about the orbit."
    assert calls == [1]  # the text page was not sent to OCR


def test_ocr_text_replaces_embedded_text_only_when_longer():
    assert _choose_page_text("", "OCR text") == ("OCR text", True)
    assert _choose_page_text("2", "A much longer OCR result") == (
        "A much longer OCR result",
        True,
    )
    assert _choose_page_text("A full embedded page", "tiny") == (
        "A full embedded page",
        False,
    )
    assert _choose_page_text("Same", "Same") == ("Same", False)


def test_ocr_results_are_cached_by_pdf_and_ocr_settings(tmp_path, monkeypatch):
    path = tmp_path / "mixed.pdf"
    path.write_bytes(mixed_pdf())
    cache_dir = tmp_path / "ocr"
    settings = Settings(ocr_cache_dir=str(cache_dir))
    calls: list[tuple[int, int]] = []

    monkeypatch.setattr(pdf_module, "_check_ocr_ready", lambda settings, path: "tesseract")
    monkeypatch.setattr(
        pdf_module,
        "_ocr_page",
        lambda data, index, settings: calls.append((index, settings.ocr_dpi))
        or "Cached scanned text",
    )

    first = load_pages(path, settings=settings)
    assert calls == [(1, 300)]
    assert len(list(cache_dir.glob("*.json"))) == 1

    def should_not_run(*args, **kwargs):
        raise AssertionError("OCR should not run when its result is cached")

    monkeypatch.setattr(pdf_module, "_check_ocr_ready", should_not_run)
    monkeypatch.setattr(pdf_module, "_ocr_page", should_not_run)

    second = load_pages(path, settings=settings)
    assert [page.page_content for page in second] == [
        page.page_content for page in first
    ]

    # Changing an OCR setting uses a different cache key and runs OCR again.
    calls.clear()
    monkeypatch.setattr(pdf_module, "_check_ocr_ready", lambda settings, path: "tesseract")
    monkeypatch.setattr(
        pdf_module,
        "_ocr_page",
        lambda data, index, settings: calls.append((index, settings.ocr_dpi))
        or "Second pass text",
    )
    changed = Settings(ocr_cache_dir=str(cache_dir), ocr_dpi=200)
    third = load_pages(path, settings=changed)
    assert calls == [(1, 200)]
    assert third[1].page_content == "Second pass text"
    assert len(list(cache_dir.glob("*.json"))) == 2


def test_ocr_page_limit_fails_before_ocr(tmp_path, monkeypatch):
    path = tmp_path / "scan.pdf"
    path.write_bytes(blank_pdf(3))

    def should_not_run(*args, **kwargs):
        raise AssertionError("OCR must not start past the page limit")

    monkeypatch.setattr(pdf_module, "_check_ocr_ready", should_not_run)
    monkeypatch.setattr(pdf_module, "_ocr_page", should_not_run)
    settings = Settings(ocr_cache_dir=str(tmp_path / "ocr"), ocr_max_pages=2)

    with pytest.raises(
        PDFError,
        match=r"3 pages that need OCR, which is more than the OCR page limit of 2",
    ):
        load_pages(path, settings=settings)


def test_missing_tesseract_has_a_clear_error(tmp_path, monkeypatch):
    path = tmp_path / "scan.pdf"
    path.write_bytes(blank_pdf())
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.setattr(pdf_module, "_find_tesseract", lambda: None)
    settings = Settings(ocr_cache_dir=str(tmp_path / "ocr"))

    with pytest.raises(PDFError, match="Tesseract was not found") as caught:
        load_pages(path, settings=settings)
    assert "Install Tesseract OCR" in str(caught.value)


def test_missing_ocr_language_has_a_clear_error(tmp_path, monkeypatch):
    path = tmp_path / "scan.pdf"
    path.write_bytes(blank_pdf())
    monkeypatch.setattr(pdf_module, "_find_tesseract", lambda: "tesseract")
    monkeypatch.setattr(
        pdf_module.pytesseract, "get_languages", lambda config="": ["eng", "osd"]
    )
    settings = Settings(ocr_cache_dir=str(tmp_path / "ocr"), ocr_languages="eng+ara")

    with pytest.raises(PDFError, match="ara.*not installed") as caught:
        load_pages(path, settings=settings)
    assert "eng, osd" in str(caught.value)


def test_ocr_failure_names_the_page_and_has_a_clear_error(tmp_path, monkeypatch):
    path = tmp_path / "scan.pdf"
    path.write_bytes(blank_pdf(2))
    calls: list[int] = []
    monkeypatch.setattr(pdf_module, "_check_ocr_ready", lambda settings, path: "tesseract")

    def fake_ocr(data, page_index, settings):
        calls.append(page_index)
        if page_index == 1:
            raise pdf_module.pytesseract.TesseractError(1, "Image too large")
        return "First page text"

    monkeypatch.setattr(pdf_module, "_ocr_page", fake_ocr)
    settings = Settings(ocr_cache_dir=str(tmp_path / "ocr"))

    with pytest.raises(PDFError, match="OCR failed on page 2.*Image too large"):
        load_pages(path, settings=settings)
    assert calls == [0, 1]


def test_real_tesseract_reads_a_scanned_image_pdf(tmp_path):
    if pdf_module._find_tesseract() is None:
        pytest.skip("Tesseract is not installed")

    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1400, 360), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=48)
    except TypeError:  # older Pillow versions do not take a size
        font = ImageFont.load_default()
    draw.text((60, 130), "Scanned page: launch year 2021", fill="black", font=font)
    path = tmp_path / "scan.pdf"
    image.save(path, "PDF", resolution=150)

    settings = Settings(ocr_cache_dir=str(tmp_path / "ocr"), ocr_dpi=200)
    pages = load_pages(path, settings=settings)

    assert len(pages) == 1
    assert pages[0].metadata == {"page": 1, "ocr": True}
    assert "2021" in pages[0].page_content
    assert "Scanned" in pages[0].page_content


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError, match="chunk_overlap"):
        Settings(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError, match="top_k"):
        Settings(top_k=0)
    with pytest.raises(ValueError, match="ocr_languages"):
        Settings(ocr_languages=" + ")
    with pytest.raises(ValueError, match="ocr_dpi"):
        Settings(ocr_dpi=71)
    with pytest.raises(ValueError, match="ocr_min_chars"):
        Settings(ocr_min_chars=0)
    with pytest.raises(ValueError, match="ocr_max_pages"):
        Settings(ocr_max_pages=-1)


def test_index_is_built_once_and_reused(tmp_path):
    settings = Settings(
        pdf_path=str(SAMPLE_PDF),
        embedding_model="fake-word-embeddings",
        chunk_size=220,
        chunk_overlap=40,
        chroma_dir=str(tmp_path / "chroma"),
    )
    embeddings = WordEmbeddings()

    store = build_vector_store(SAMPLE_PDF, embeddings, settings=settings)
    assert embeddings.document_batches == 1
    count = len(store.get(include=[])["ids"])
    assert count > 5  # several chunks were produced
    del store

    # A second run with the same PDF and settings must reuse the saved vectors.
    reused = build_vector_store(SAMPLE_PDF, embeddings, settings=settings)
    assert embeddings.document_batches == 1
    assert len(reused.get(include=[])["ids"]) == count

    chunks = search_chunks(reused, "MIRI cryocooler below 7 kelvin", top_k=2)
    assert len(chunks) == 2
    assert set(chunks[0]) == {"text", "page"}
    assert chunks[0]["page"] == 5
    assert all(1 <= chunk["page"] <= 5 for chunk in chunks)
    assert any("cryocooler" in chunk["text"] for chunk in chunks)


def test_index_uses_ocr_settings_and_text(tmp_path, monkeypatch):
    path = tmp_path / "mixed.pdf"
    path.write_bytes(mixed_pdf())
    monkeypatch.setattr(pdf_module, "_check_ocr_ready", lambda settings, path: "tesseract")
    ocr_text = {"value": "alpha orbit telemetry"}
    monkeypatch.setattr(
        pdf_module, "_ocr_page", lambda data, index, settings: ocr_text["value"]
    )
    common = dict(
        embedding_model="fake-word-embeddings",
        chunk_size=200,
        chunk_overlap=40,
        chroma_dir=str(tmp_path / "chroma"),
        ocr_cache_dir=str(tmp_path / "ocr"),
    )
    embeddings = WordEmbeddings()

    first = build_vector_store(
        path, embeddings, settings=Settings(ocr_languages="eng", **common)
    )
    hits = search_chunks(first, "alpha orbit telemetry", top_k=3)
    assert any(hit["page"] == 2 and "alpha" in hit["text"] for hit in hits)
    del first

    ocr_text["value"] = "beta sunshield layers"
    second = build_vector_store(
        path, embeddings, settings=Settings(ocr_languages="ara", **common)
    )
    hits = search_chunks(second, "beta sunshield layers", top_k=3)
    assert any(hit["page"] == 2 and "beta" in hit["text"] for hit in hits)
