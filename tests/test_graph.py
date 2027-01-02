"""Offline tests for the LangGraph workflow. No API keys or network are needed."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START
from langgraph.types import Command

from rag_workflow.graph import (
    NOT_IN_PDF,
    build_graph,
    route_after_grade,
    route_after_user,
    valid_numbers,
)
from tests.fakes import (
    FakeLLM,
    FakeSearch,
    make_graph,
    run,
)


# --- graph shape ---


def test_graph_matches_the_workflow_diagram():
    graph, _ = make_graph()
    diagram = graph.get_graph()

    assert set(diagram.nodes) == {
        START,
        END,
        "rewrite",
        "retrieve",
        "grade",
        "answer_from_pdf",
        "ask_user",
        "not_in_pdf",
        "web_search",
        "answer_from_web",
    }
    edges = {(edge.source, edge.target) for edge in diagram.edges}
    assert {
        (START, "rewrite"),
        ("rewrite", "retrieve"),
        ("retrieve", "grade"),
        ("grade", "answer_from_pdf"),
        ("grade", "ask_user"),
        ("ask_user", "web_search"),
        ("ask_user", "not_in_pdf"),
        ("web_search", "answer_from_web"),
        ("answer_from_pdf", END),
        ("answer_from_web", END),
        ("not_in_pdf", END),
    } <= edges
    assert graph.checkpointer is not None


def test_routers_return_exact_node_names():
    assert route_after_grade({"is_relevant": True}) == "answer_from_pdf"
    assert route_after_grade({"is_relevant": False}) == "ask_user"
    assert route_after_user({"search_approved": True}) == "web_search"
    assert route_after_user({"search_approved": False}) == "not_in_pdf"


def test_invalid_excerpt_numbers_are_removed():
    assert valid_numbers([1, 99, 1, 0, 2], [{"text": "a"}, {"text": "b"}]) == [1, 2]


# --- PDF path ---


def test_relevant_question_answers_from_pdf_without_asking():
    graph, _ = make_graph()
    result, paused = run(graph, "What is the code ZEBRA?", "pdf-answer")

    assert not paused
    assert "__interrupt__" not in result
    assert result["origin"] == "pdf"
    assert result["sources"] == [2]
    assert result["answer"] == "Answer about ZEBRA."
    assert result["is_relevant"] is True
    assert result["supporting"] == [1]
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == result["answer"]


def test_missing_citation_falls_back_to_the_grader_evidence():
    graph, _ = make_graph(llm=FakeLLM(omit_citations=True))
    result, paused = run(graph, "What is the code ZEBRA?", "fallback-citation")

    assert not paused and result["origin"] == "pdf"
    assert result["sources"] == [2]  # supporting excerpt [1] is on page 2


def test_grader_yes_without_evidence_counts_as_not_relevant():
    graph, _ = make_graph(llm=FakeLLM(yes_without_evidence=True))
    result, paused = run(graph, "What is the code ZEBRA?", "no-evidence", resume=False)

    assert paused
    assert result["is_relevant"] is False
    assert result["origin"] == "none"


def test_empty_retrieval_asks_before_searching():
    llm, search = FakeLLM(), FakeSearch()
    graph, _ = make_graph(llm=llm, search=search, chunks=[])
    result, paused = run(graph, "What is the code ZEBRA?", "empty-retrieval", resume=False)

    assert paused and result["is_relevant"] is False
    assert result["grade_reason"] == "No PDF text was found."
    assert search.queries == [] and llm.grade_calls == 0
    assert result["origin"] == "none"


def test_answer_step_can_refuse_even_after_grader_said_yes():
    graph, _ = make_graph(llm=FakeLLM(pdf_found=False))
    result, paused = run(graph, "What is the code ZEBRA?", "pdf-refusal")

    assert not paused  # answer_from_pdf goes straight to END
    assert result["origin"] == "none"
    assert result["sources"] == []
    assert result["answer"] == NOT_IN_PDF


# --- human-in-the-loop web path ---


def test_irrelevant_question_pauses_and_refusal_skips_web_search():
    llm, search = FakeLLM(), FakeSearch()
    graph, _ = make_graph(llm=llm, search=search)

    paused_result, paused = run(graph, "What is the WEBFACT?", "refuse-web")
    assert paused
    request = paused_result["__interrupt__"][0].value
    assert request["question"] == "What is the WEBFACT?"
    assert request["message"] == "The PDF does not contain the answer. Search the web?"
    assert request["reason"] == "not stated in the excerpts"
    assert search.queries == []  # nothing is searched before consent

    final = graph.invoke(
        Command(resume=False), {"configurable": {"thread_id": "refuse-web"}}
    )
    assert final["origin"] == "none"
    assert final["sources"] == []
    assert "does not contain the answer" in final["answer"].lower()
    assert search.queries == []  # still no search after refusal
    assert llm.grade_calls == 1  # resuming did not redo retrieval or grading


def test_approval_searches_web_and_answers_with_urls():
    search = FakeSearch()
    graph, _ = make_graph(search=search)

    result, paused = run(graph, "What is the WEBFACT?", "approve-web", resume=True)

    assert paused  # it paused first, then resumed
    assert search.queries == ["What is the WEBFACT?"]
    assert result["origin"] == "web"
    assert result["sources"] == ["https://example.org/webfact"]
    assert result["answer"] == "Answer about WEBFACT."
    assert result["search_approved"] is True


def test_string_resume_values_are_normalised():
    graph, _ = make_graph()
    result, _ = run(graph, "What is the WEBFACT?", "string-yes", resume="yes")
    assert result["origin"] == "web"


@pytest.mark.parametrize(
    "search",
    [
        FakeSearch(response={"results": []}),
        FakeSearch(response={"error": "rate limit"}),
        FakeSearch(error=RuntimeError("network down")),
    ],
)
def test_failed_or_empty_web_search_returns_origin_none(search):
    graph, _ = make_graph(search=search)
    result, paused = run(graph, "What is the WEBFACT?", f"web-fail-{id(search)}", resume=True)

    assert paused
    assert result["origin"] == "none"
    assert result["sources"] == []
    assert result["answer"].startswith(NOT_IN_PDF)


def test_web_answer_must_cite_an_existing_result():
    graph, _ = make_graph(llm=FakeLLM(web_cite_numbers=[99]))
    result, _ = run(graph, "What is the WEBFACT?", "web-bad-citation", resume=True)

    assert result["origin"] == "none"
    assert result["sources"] == []


def test_web_answer_drops_invalid_citation_numbers():
    graph, _ = make_graph(llm=FakeLLM(web_cite_numbers=[99, 1]))
    result, _ = run(graph, "What is the WEBFACT?", "web-mixed-citation", resume=True)

    assert result["origin"] == "web"
    assert result["sources"] == ["https://example.org/webfact"]


# --- rewrite and multi-turn memory ---


def test_follow_up_is_rewritten_before_retrieval_and_search():
    llm, search = FakeLLM(), FakeSearch()
    graph, retrieval_queries = make_graph(llm=llm, search=search)

    first, _ = run(graph, "What is the code ZEBRA?", "follow-up")
    assert first["origin"] == "pdf"
    assert llm.rewrite_calls == 0  # first question: no rewrite LLM call
    assert retrieval_queries == ["What is the code ZEBRA?"]

    # A follow-up on the same thread is resolved to a standalone query.
    second, paused = run(graph, "Where is that?", "follow-up", resume=True)
    assert not paused  # "Where is ZEBRA?" is found in the PDF
    assert second["origin"] == "pdf"
    assert second["question"] == "Where is that?"  # original question is preserved
    assert second["search_query"] == "Where is ZEBRA?"
    assert retrieval_queries[-1] == "Where is ZEBRA?"
    assert llm.rewrite_calls == 1


def test_follow_up_uses_rewritten_query_for_web_search():
    llm, search = FakeLLM(), FakeSearch()
    graph, _ = make_graph(llm=llm, search=search)

    run(graph, "What is the code ZEBRA?", "follow-up-web")
    result, paused = run(graph, "Tell me about WEBFACT and that", "follow-up-web", resume=True)

    assert paused and result["origin"] == "web"
    assert result["search_query"] == "Tell me about WEBFACT and ZEBRA"
    assert search.queries == ["Tell me about WEBFACT and ZEBRA"]


def test_rewrite_failure_falls_back_to_the_original_question():
    llm = FakeLLM(rewrite_error=True)
    graph, retrieval_queries = make_graph(llm=llm)

    run(graph, "What is the code ZEBRA?", "rewrite-failure")
    result, paused = run(graph, "What is the code ZEBRA?", "rewrite-failure")

    assert not paused
    assert result["search_query"] == "What is the code ZEBRA?"
    assert retrieval_queries[-1] == "What is the code ZEBRA?"


def test_new_topic_on_the_same_thread_is_not_rewritten_to_the_old_topic():
    llm, search = FakeLLM(), FakeSearch()
    graph, _ = make_graph(llm=llm, search=search)

    run(graph, "What is the code ZEBRA?", "new-topic")
    result, paused = run(graph, "What is the WEBFACT?", "new-topic", resume=True)

    assert paused and result["origin"] == "web"
    assert result["search_query"] == "What is the WEBFACT?"
    assert search.queries == ["What is the WEBFACT?"]
