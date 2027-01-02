"""A multi-PDF library: every user gets their own Chroma collection.

Each uploaded PDF is split into chunks tagged with a ``doc_id`` and a display
``file`` name. Retrieval filters to the PDFs the user has ticked. Text extraction
and OCR reuse ``rag_workflow.pdf.load_pages``, so scanned pages get the same
caching and page-limit behaviour as the single-PDF path.
"""

from __future__ import annotations

import hashlib
import tempfile
from io import BytesIO
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag_workflow.accounts import Database
from rag_workflow.config import Settings
from rag_workflow.pdf import PDFError, load_pages


def read_pdf_bytes(
    data: bytes, filename: str, settings: Settings
) -> tuple[list[Document], int, int]:
    """Return text pages, total page count and OCR page count for uploaded bytes.

    Total page count comes from the PDF outline; text pages are produced by
    ``load_pages`` (which applies OCR to near-empty pages). Raises ``PDFError``
    for a broken PDF, an over-long file, or a file with no readable text.
    """
    if not data:
        raise PDFError(f"'{filename}' is empty.")
    try:
        reader = PdfReader(BytesIO(data))
        page_count = len(reader.pages)
    except Exception as error:  # damaged, encrypted or not a PDF
        raise PDFError(f"Could not read '{filename}' as a PDF: {error}") from error
    if page_count > settings.max_pages:
        raise PDFError(
            f"'{filename}' has {page_count} pages. The limit is {settings.max_pages}."
        )

    # load_pages reads from a path and needs the file to exist; run it on a
    # throwaway copy so the OCR cache (keyed by content) still applies.
    with tempfile.TemporaryDirectory(prefix="cvllm-") as temporary:
        path = Path(temporary) / filename
        path.write_bytes(data)
        pages = load_pages(path, settings=settings)
    ocr_pages = sum(1 for page in pages if page.metadata.get("ocr"))
    return pages, page_count, ocr_pages


def _unique_name(filename: str, taken: set[str]) -> str:
    """Make a display name that does not collide with another of this user's PDFs."""
    path, name, number = Path(filename), filename, 2
    while name in taken:
        name, number = f"{path.stem} ({number}){path.suffix}", number + 1
    return name


class Library:
    """Every user's PDFs. Each user has a separate Chroma collection."""

    def __init__(self, database: Database, embeddings, settings: Settings):
        self.database = database
        self.embeddings = embeddings
        self.settings = settings
        self.directory = Path(settings.data_dir)

    def _store(self, user_id: int) -> Chroma:
        return Chroma(
            collection_name=f"user-{user_id}",
            embedding_function=self.embeddings,
            persist_directory=str(self.directory / "chroma"),
            collection_metadata={"hnsw:space": "cosine"},
        )

    def add(self, user_id: int, filename: str, data: bytes) -> str:
        """Index one PDF and return a message for the user."""
        doc_id = hashlib.sha256(data).hexdigest()[:32]
        existing = self.database.list_documents(user_id)
        if any(d["doc_id"] == doc_id for d in existing):
            return f"'{filename}' was already added."

        # Two different PDFs with one name would make the citations ambiguous.
        taken = {d["filename"] for d in existing}
        name = _unique_name(filename, taken)

        pages, page_count, ocr_count = read_pdf_bytes(data, filename, self.settings)
        for page in pages:
            page.metadata.update(doc_id=doc_id, file=name)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        chunks = splitter.split_documents(pages)

        # The PDF is listed only after all chunks are saved. If this step fails
        # halfway, adding the file again completes it, because the ids stay the same.
        self._store(user_id).add_documents(
            chunks, ids=[f"{doc_id}-{i}" for i in range(len(chunks))]
        )
        self.database.add_document(
            user_id, doc_id, name, page_count, ocr_count
        )
        note = f", {ocr_count} read with OCR" if ocr_count else ""
        unit = "page" if page_count == 1 else "pages"
        return f"Added '{name}' ({page_count} {unit}{note})."

    def remove(self, user_id: int, doc_id: str) -> None:
        self.database.remove_document(user_id, doc_id)
        self._store(user_id).delete(where={"doc_id": doc_id})

    def search(self, user_id: int, doc_ids: list[str], question: str) -> list[dict]:
        """Return the closest chunks from the chosen PDFs of this user only."""
        if not doc_ids:
            return []
        found = self._store(user_id).similarity_search(
            question, k=self.settings.top_k, filter={"doc_id": {"$in": doc_ids}}
        )
        return [
            {"text": document.page_content, "file": document.metadata["file"], "page": document.metadata["page"]}
            for document in found
        ]
