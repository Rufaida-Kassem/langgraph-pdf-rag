"""Offline tests for the multi-PDF graph mode (per-user, per-selection retrieval)."""
from __future__ import annotations

from langchain_core.messages import HumanMessage

from rag_workflow.graph import build_graph
from tests.fakes import FakeLLM, FakeSearch

MULTI_CHUNKS = [
    {"text": "The secret code is ZEBRA.", "page": 2, "file": "report.pdf"},
    {"text": "The ZEBRA launch site is listed here.", "page": 4, "file": "notes.pdf"},
]


def _graph(chunks=MULTI_CHUNKS):
    calls = []

    def search_pdfs(query, user_id=None, doc_ids=None):
        calls.append((query, user_id, list(doc_ids or [])))
        return list(chunks)

    graph = build_graph(search_pdfs, FakeLLM(), FakeSearch())
    return graph, calls


def test_multi_pdf_answer_cites_file_and_page():
    graph, calls = _graph()
    thread = "multi-1"
    config = {"configurable": {"thread_id": thread}}
    result = graph.invoke(
        {
            "user_id": 7,
            "doc_ids": ["doc-a", "doc-b"],
            "question": "What is the code ZEBRA?",
            "messages": [HumanMessage(content="What is the code ZEBRA?")],
        },
        config,
    )

    # The graph forwarded the user and the selected docs to retrieval.
    query, user_id, doc_ids = calls[0]
    assert query == "What is the code ZEBRA?"
    assert user_id == 7
    assert doc_ids == ["doc-a", "doc-b"]

    assert result["origin"] == "pdf"
    assert result["sources"] == ["report.pdf, page 2", "notes.pdf, page 4"]


def test_multi_pdf_grade_route_uses_search_query():
    graph, calls = _graph()
    thread = "multi-2"
    config = {"configurable": {"thread_id": thread}}
    # A first question creates history, so a follow-up is rewritten before retrieval.
    graph.invoke(
        {
            "user_id": 7,
            "doc_ids": ["doc-a"],
            "question": "What is the code ZEBRA?",
            "messages": [HumanMessage(content="What is the code ZEBRA?")],
        },
        config,
    )
    result = graph.invoke(
        {
            "user_id": 7,
            "doc_ids": ["doc-a"],
            "question": "Where is that?",
            "messages": [HumanMessage(content="Where is that?")],
        },
        config,
    )
    # The rewrite replaces "that" with ZEBRA before retrieval.
    assert calls[-1][0] == "Where is ZEBRA?"
    assert result["origin"] == "pdf"
