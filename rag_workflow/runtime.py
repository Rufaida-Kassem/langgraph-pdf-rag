"""Shared runtime assembly for the CLI and Streamlit interfaces."""

from __future__ import annotations

import getpass
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from rag_workflow.config import Settings
from rag_workflow.graph import build_graph
from rag_workflow.pdf import build_vector_store, load_pages, search_chunks


@dataclass(frozen=True)
class IndexInfo:
    """What the sidebar shows about the active PDF index."""

    pdf_path: str
    pages: int
    chunks: int
    ocr_pages: int = 0


@dataclass
class Runtime:
    """Everything an interface needs once the PDF has been indexed."""

    graph: object
    embeddings: object
    vector_store: object
    info: IndexInfo


def require_key(name: str) -> None:
    """Read an API key from the environment, or ask with a hidden prompt.

    Interactive prompts are only used in a real terminal. A web server or a
    non-interactive process gets a clear error instead of hanging on stdin.
    """
    if os.environ.get(name):
        return
    if not sys.stdin.isatty():
        raise RuntimeError(f"{name} is required. Set it in the environment or in .env.")
    os.environ[name] = getpass.getpass(f"{name}: ").strip()
    if not os.environ[name]:
        raise RuntimeError(f"{name} is required. See README.md.")


def build_runtime(settings: Settings, *, pdf_path: str | Path | None = None) -> Runtime:
    """Create the embeddings, vector store, live clients and compiled graph."""
    require_key("GOOGLE_API_KEY")
    require_key("TAVILY_API_KEY")

    # Imported here so offline tests and graph inspection do not need providers.
    from rag_workflow.providers import create_embeddings, create_llm, create_web_search

    path = Path(pdf_path or settings.pdf_path)
    embeddings = create_embeddings(settings.embedding_model)
    pages = load_pages(path, settings=settings)
    vector_store = build_vector_store(path, embeddings, settings=settings, pages=pages)

    def search_pdf(query: str, user_id=None, doc_ids=None) -> list[dict]:
        """Return the top-k PDF chunks, with text and page number.

        ``user_id``/``doc_ids`` are accepted for compatibility with the multi-PDF
        graph but ignored here: the CLI works on a single fixed PDF.
        """
        return search_chunks(vector_store, query, settings.top_k)

    graph = build_graph(
        search_pdf,
        create_llm(settings.llm_model),
        create_web_search(settings.web_max_results),
    )
    info = IndexInfo(
        pdf_path=str(path),
        pages=len(pages),
        chunks=len(vector_store.get(include=[])["ids"]),
        ocr_pages=sum(1 for page in pages if page.metadata.get("ocr")),
    )
    return Runtime(graph=graph, embeddings=embeddings, vector_store=vector_store, info=info)


def build_services(settings: Settings):
    """Assemble the shared objects for the multi-user web app.

    Returns ``(database, library, graph)``. The graph searches the signed-in
    user's ``doc_ids`` via ``library.search``, so every account is isolated.
    """
    require_key("GOOGLE_API_KEY")
    require_key("TAVILY_API_KEY")

    from rag_workflow.providers import create_embeddings, create_llm, create_web_search
    from rag_workflow.accounts import Database
    from rag_workflow.library import Library

    data_dir = Path(settings.data_dir)
    embeddings = create_embeddings(settings.embedding_model)
    database = Database(data_dir / "app.db")
    library = Library(database, embeddings, settings)

    # The graph calls search(question, user_id, doc_ids); the library takes
    # (user_id, doc_ids, question), so adapt the argument order here.
    def search_pdfs(question: str, user_id=None, doc_ids=None) -> list[dict]:
        return library.search(user_id, doc_ids, question)

    graph = build_graph(
        search_pdfs,
        create_llm(settings.llm_model),
        create_web_search(settings.web_max_results),
    )
    return database, library, graph
