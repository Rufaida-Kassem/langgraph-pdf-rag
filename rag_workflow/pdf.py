"""Load a PDF page by page, with OCR for scanned pages, build a Chroma index and search it."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from io import BytesIO
from pathlib import Path

import pypdfium2 as pdfium
import pytesseract
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag_workflow.config import Settings

# Bump when the OCR pipeline changes in a way that alters its text output.
OCR_CACHE_SCHEMA = "tesseract-v1"
MAX_OCR_IMAGE_SIDE = 6000  # pixels; oversized pages are scaled down before OCR
TESSERACT_ENV_VAR = "TESSERACT_CMD"


class PDFError(Exception):
    """A PDF problem with a message that can be shown directly to the user."""


def _ocr_languages(settings: Settings) -> str:
    """Normalised Tesseract language list, e.g. 'eng+ara'."""
    return "+".join(
        part.strip() for part in settings.ocr_languages.split("+") if part.strip()
    )


def _find_tesseract() -> str | None:
    """Locate the Tesseract executable via TESSERACT_CMD, PATH or common installs."""
    override = os.environ.get(TESSERACT_ENV_VAR)
    candidates: list[str | Path] = [override] if override else []
    on_path = shutil.which("tesseract")
    if on_path:
        candidates.append(on_path)
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        candidates.extend(
            [
                Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
                / "Tesseract-OCR"
                / "tesseract.exe",
                Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
                / "Tesseract-OCR"
                / "tesseract.exe",
            ]
        )
        if local:
            candidates.extend(
                [
                    Path(local) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
                    Path(local) / "Tesseract-OCR" / "tesseract.exe",
                ]
            )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def _check_ocr_ready(settings: Settings, pdf_path: str | Path) -> str:
    """Check that Tesseract and the configured language data are available."""
    command = _find_tesseract()
    if command is None:
        raise PDFError(
            f"'{pdf_path}' has scanned pages that need OCR, but Tesseract was not found. "
            "Install Tesseract OCR and make sure the 'tesseract' command works in your "
            f"terminal, or set {TESSERACT_ENV_VAR} to tesseract.exe, then try again."
        )
    pytesseract.pytesseract.tesseract_cmd = command
    try:
        available = set(pytesseract.get_languages(config=""))
    except pytesseract.TesseractNotFoundError as error:
        raise PDFError(
            f"Could not start Tesseract OCR at '{command}': {error}"
        ) from error
    except Exception as error:
        raise PDFError(f"Could not list the Tesseract OCR languages: {error}") from error

    requested = [part for part in _ocr_languages(settings).split("+") if part]
    missing = [language for language in requested if language not in available]
    if missing:
        installed = ", ".join(sorted(available)) or "none"
        raise PDFError(
            f"OCR language(s) {', '.join(missing)} are not installed for Tesseract. "
            f"Installed languages: {installed}. Install the matching Tesseract language "
            "data (tessdata) and try again."
        )
    return command


def _ocr_page(data: bytes, page_index: int, settings: Settings) -> str:
    """Render one 0-based PDF page to an image and read its text with Tesseract."""
    document = pdfium.PdfDocument(data)
    try:
        page = document[page_index]
        width, height = page.get_size()
        scale = min(
            settings.ocr_dpi / 72.0,
            MAX_OCR_IMAGE_SIDE / max(width, height, 1),
        )
        bitmap = page.render(scale=scale)
        try:
            image = bitmap.to_pil()
            text = pytesseract.image_to_string(image, lang=_ocr_languages(settings))
        finally:
            bitmap.close()
    finally:
        document.close()
    return text.strip()


def _ocr_page_safely(
    data: bytes, page_index: int, settings: Settings, pdf_path: str | Path
) -> str:
    """Run OCR for one page and turn engine or rendering failures into PDFError."""
    try:
        return _ocr_page(data, page_index, settings)
    except PDFError:
        raise
    except pytesseract.TesseractNotFoundError as error:
        raise PDFError(
            f"Tesseract OCR was not found while reading page {page_index + 1} of "
            f"'{pdf_path}'. Install Tesseract and try again."
        ) from error
    except pytesseract.TesseractError as error:
        raise PDFError(
            f"OCR failed on page {page_index + 1} of '{pdf_path}': {error}"
        ) from error
    except Exception as error:
        raise PDFError(
            f"Could not OCR page {page_index + 1} of '{pdf_path}': {error}"
        ) from error


def _ocr_cache_path(
    cache_dir: str | Path, pdf_digest: str, settings: Settings
) -> Path:
    """Cache file keyed by PDF content hash and OCR settings."""
    key = "|".join(
        [
            OCR_CACHE_SCHEMA,
            pdf_digest,
            _ocr_languages(settings),
            str(settings.ocr_dpi),
            str(settings.ocr_min_chars),
        ]
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    return Path(cache_dir) / f"{digest}.json"


def _load_ocr_cache(path: Path) -> dict[int, str]:
    """Read cached OCR text; an unreadable or stale cache is treated as empty."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != OCR_CACHE_SCHEMA:
            return {}
        pages = payload["pages"]
        return {
            int(index): text
            for index, text in pages.items()
            if isinstance(text, str)
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}


def _save_ocr_cache(path: Path, pages: dict[int, str]) -> None:
    """Write cached OCR text atomically; a cache write failure never breaks indexing."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": OCR_CACHE_SCHEMA,
            "pages": {str(index): pages[index] for index in sorted(pages)},
        }
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        pass


def _choose_page_text(embedded: str, ocr_text: str) -> tuple[str, bool]:
    """Keep OCR text only when it yields more text than the embedded layer."""
    if len(ocr_text.strip()) > len(embedded.strip()):
        return ocr_text, True
    return embedded, False


def load_pages(
    pdf_path: str | Path, *, settings: Settings | None = None
) -> list[Document]:
    """Return one Document per page that has text, keeping 1-based page numbers.

    Pages with fewer than ``settings.ocr_min_chars`` non-whitespace characters are
    rendered and read with Tesseract OCR. OCR text is cached by PDF content and OCR
    settings. Raises PDFError for a missing, unreadable or non-PDF file, missing
    OCR tooling or language data, OCR failures, too many OCR pages, or a PDF with
    no extractable text even after OCR.
    """
    settings = settings or Settings()
    path = Path(pdf_path)
    if not path.is_file():
        raise PDFError(f"PDF not found: '{pdf_path}'. Check the PDF path.")

    try:
        data = path.read_bytes()
    except OSError as error:
        raise PDFError(f"Could not read '{pdf_path}': {error}") from error

    try:
        reader = PdfReader(BytesIO(data))
        extracted = [page.extract_text() or "" for page in reader.pages]
    except Exception as error:  # damaged, encrypted or not a PDF
        raise PDFError(f"Could not read '{pdf_path}' as a PDF: {error}") from error

    ocr_needed = [
        index
        for index, text in enumerate(extracted)
        if len("".join(text.split())) < settings.ocr_min_chars
    ]
    if ocr_needed and settings.ocr_max_pages and len(ocr_needed) > settings.ocr_max_pages:
        raise PDFError(
            f"'{pdf_path}' has {len(ocr_needed)} pages that need OCR, which is more than "
            f"the OCR page limit of {settings.ocr_max_pages}. Raise the limit "
            "(ocr_max_pages), or set it to 0 for no limit, then try again."
        )

    texts = list(extracted)
    ocr_used: set[int] = set()
    if ocr_needed:
        cache_file = _ocr_cache_path(
            settings.ocr_cache_dir, hashlib.sha256(data).hexdigest(), settings
        )
        ocr_texts = _load_ocr_cache(cache_file)
        pending = [index for index in ocr_needed if index not in ocr_texts]
        if pending:
            _check_ocr_ready(settings, pdf_path)
            for index in pending:
                ocr_texts[index] = _ocr_page_safely(data, index, settings, pdf_path)
                _save_ocr_cache(cache_file, ocr_texts)
        for index in ocr_needed:
            chosen, used_ocr = _choose_page_text(
                extracted[index], ocr_texts.get(index, "")
            )
            texts[index] = chosen
            if used_ocr:
                ocr_used.add(index)

    pages = [
        Document(
            page_content=text,
            metadata={"page": index + 1, **({"ocr": True} if index in ocr_used else {})},
        )
        for index, text in enumerate(texts)
        if text.strip()
    ]
    if not pages:
        raise PDFError(
            f"'{pdf_path}' has no extractable text, even after OCR. "
            "It may be a blank or unreadable PDF."
        )
    return pages


def build_vector_store(
    pdf_path: str | Path,
    embeddings,
    *,
    settings: Settings | None = None,
    pages: list[Document] | None = None,
) -> Chroma:
    """Split the PDF into overlapping chunks, embed them and save them in Chroma.

    A collection name is derived from the PDF contents, embedding model, chunk
    settings and OCR settings. Running again therefore reuses the saved index.
    """
    settings = settings or Settings()
    if pages is None:
        pages = load_pages(pdf_path, settings=settings)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(pages)  # page metadata is copied to every chunk

    # Same PDF and same settings give the same name, so the index can be reused.
    settings_key = (
        f"{settings.embedding_model}|{settings.chunk_size}|{settings.chunk_overlap}|"
        f"{_ocr_languages(settings)}|{settings.ocr_dpi}|{settings.ocr_min_chars}"
    ).encode()
    fingerprint = hashlib.sha256(Path(pdf_path).read_bytes() + settings_key).hexdigest()[:32]

    store = Chroma(
        collection_name=f"pdf-{fingerprint}",
        embedding_function=embeddings,
        persist_directory=settings.chroma_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )

    # Embed only when the collection does not already hold every chunk. Fixed ids
    # let an interrupted run finish without creating duplicates.
    if len(store.get(include=[])["ids"]) != len(chunks):
        store.add_documents(chunks, ids=[f"chunk-{i}" for i in range(len(chunks))])
        print(f"Indexed {len(chunks)} chunks from '{pdf_path}'.")
    else:
        print(f"Reusing the saved index for '{pdf_path}' ({len(chunks)} chunks).")
    return store


def search_chunks(vector_store: Chroma, query: str, top_k: int) -> list[dict]:
    """Return the closest chunks with their text and 1-based page numbers."""
    documents = vector_store.similarity_search(query, k=top_k)
    return [
        {"text": document.page_content, "page": int(document.metadata["page"])}
        for document in documents
    ]
