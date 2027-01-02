"""Deterministic fakes for the LLM, web search and retrieval used in offline tests."""

from __future__ import annotations

import re
from types import SimpleNamespace

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from rag_workflow.graph import StandaloneQuestion, build_graph

ZEBRA_CHUNKS = [{"text": "The secret code is ZEBRA.", "page": 2}]
EMPTY_APPROVAL = object()  # sentinel: leave the graph paused


def parse_excerpts(prompt: str) -> dict[int, str]:
    """Read the numbered excerpts back out of a prompt."""
    excerpts = prompt.split("\n\nExcerpts:\n", 1)[1]
    parts = re.split(r"(?:^|\n\n)\[(\d+)\] ", excerpts.strip())
    return {int(number): text for number, text in zip(parts[1::2], parts[2::2])}


def parse_question(prompt: str) -> str:
    return prompt.split("Question: ", 1)[1].split("\n\nExcerpts:\n", 1)[0]


class FakeLLM:
    """Deterministic stand-in for Gemini with the same structured-output interface."""

    def __init__(
        self,
        *,
        yes_without_evidence: bool = False,
        omit_citations: bool = False,
        pdf_found: bool | None = None,
        web_found: bool | None = None,
        web_cite_numbers: list[int] | None = None,
        rewrite_error: bool = False,
    ):
        self.yes_without_evidence = yes_without_evidence
        self.omit_citations = omit_citations
        self.pdf_found = pdf_found
        self.web_found = web_found
        self.web_cite_numbers = web_cite_numbers
        self.rewrite_error = rewrite_error
        self.rewrite_calls = 0
        self.grade_calls = 0
        self.answer_calls = 0

    def with_structured_output(self, schema):
        def invoke(prompt: str):
            if schema is StandaloneQuestion:
                return self._rewrite(prompt)
            if schema.__name__ == "Grade":
                return self._grade(prompt)
            if schema.__name__ == "CitedAnswer":
                return self._answer(prompt)
            raise AssertionError(f"Unexpected schema: {schema}")

        return SimpleNamespace(invoke=invoke)

    def _rewrite(self, prompt: str):
        self.rewrite_calls += 1
        if self.rewrite_error:
            raise RuntimeError("rewriter unavailable")
        history, question = prompt.split("Conversation:\n", 1)[1].split(
            "\n\nLast question: ", 1
        )
        tokens = re.findall(r"\b[A-Z]{4,}\b", history)
        rewritten = question.replace("that", tokens[-1]) if tokens else question
        return StandaloneQuestion(question=rewritten)

    def _grade(self, prompt: str):
        self.grade_calls += 1
        question = parse_question(prompt)
        tokens = re.findall(r"\b[A-Z]{4,}\b", question)
        token = tokens[0] if tokens else ""
        hits = [number for number, text in parse_excerpts(prompt).items() if token and token in text]
        if self.yes_without_evidence:
            return SimpleNamespace(reason="test", supporting_excerpts=[], can_answer=True)
        return SimpleNamespace(
            reason="test evidence" if hits else "not stated in the excerpts",
            supporting_excerpts=hits,
            can_answer=bool(hits),
        )

    def _answer(self, prompt: str):
        self.answer_calls += 1
        question = parse_question(prompt)
        excerpts = parse_excerpts(prompt)
        tokens = re.findall(r"\b[A-Z]{4,}\b", question)
        token = tokens[0] if tokens else ""
        hits = [number for number, text in excerpts.items() if token and token in text]

        is_web = any("(http" in line for line in prompt.splitlines())
        override = self.web_found if is_web else self.pdf_found
        found = bool(hits) if override is None else override
        cited = (hits + ([99] if hits else [])) if not self.omit_citations else []
        if is_web and self.web_cite_numbers is not None:
            cited = self.web_cite_numbers
        return SimpleNamespace(
            found=found,
            answer=f"Answer about {token}." if found else "",
            cited_excerpts=cited if found else [],
        )


class FakeSearch:
    """Fake Tavily tool that records every query."""

    def __init__(self, response=None, error: Exception | None = None):
        self.response = (
            response
            if response is not None
            else {
                "results": [
                    {"content": "The WEBFACT is 42.", "url": "https://example.org/webfact"}
                ]
            }
        )
        self.error = error
        self.queries: list[str] = []

    def invoke(self, args: dict):
        self.queries.append(args["query"])
        if self.error is not None:
            raise self.error
        return self.response


def make_graph(
    *,
    llm: FakeLLM | None = None,
    search: FakeSearch | None = None,
    chunks: list[dict] | None = None,
):
    retrieval_queries: list[str] = []

    def search_pdfs(query: str, user_id=None, doc_ids=None) -> list[dict]:
        retrieval_queries.append(query)
        return list(ZEBRA_CHUNKS if chunks is None else chunks)

    graph = build_graph(search_pdfs, llm or FakeLLM(), search or FakeSearch())
    return graph, retrieval_queries


def run(graph, question: str, thread: str, *, resume=EMPTY_APPROVAL):
    """Run one turn, optionally resuming an interrupt with the given decision."""
    config = {"configurable": {"thread_id": thread}}
    result = graph.invoke(
        {"question": question, "messages": [HumanMessage(content=question)]}, config
    )
    paused = "__interrupt__" in result
    if paused and resume is not EMPTY_APPROVAL:
        result = graph.invoke(Command(resume=resume), config)
    return result, paused
