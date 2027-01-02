"""Command-line entry point for the LangGraph PDF RAG workflow.

Examples:
    python cli.py                                  # interactive chat
    python cli.py "When was the telescope launched?"
    python cli.py "Which country won the 2022 FIFA World Cup?" --approve
    python cli.py "Which country won the 2022 FIFA World Cup?" --refuse
    python cli.py --checks                         # live T1-T5 acceptance checks
    python cli.py --audiobook book.txt --voice ref.wav --voice-text "نص مرجعي"
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from rag_workflow import PDFError, Settings, build_vector_store
from rag_workflow.runtime import build_runtime


def run_audiobook(args) -> int:
    """Generate MP3 audiobook hours from an Arabic text source.

    Requires a GPU, a Hugging Face token (``HF_TOKEN``) and ffmpeg; otherwise a
    clear error is printed. ``--voice-text`` must be given for SILMA cloning.
    """
    import subprocess

    from rag_workflow.audiobook import (
        AudiobookBackendError,
        generate_audiobook,
        load_text_source,
    )

    source = Path(args.audiobook)
    if not source.is_file():
        print(f"Error: text source not found: {source}", file=sys.stderr)
        return 1
    if not shutil_which("ffmpeg") and not _env("FFMPEG"):
        print("Error: ffmpeg is required to build an audiobook and was not found.", file=sys.stderr)
        return 1

    text = load_text_source(source)
    try:
        mp3s, chunk_count = generate_audiobook(
            text,
            args.out,
            ref_file=args.voice or "voice.wav",
            voice_text=args.voice_text,
        )
    except (AudiobookBackendError, ValueError, FileNotFoundError, subprocess.CalledProcessError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Synthesised {chunk_count} spoken chunks.")
    for mp3 in mp3s:
        print(f"Saved {mp3}")
    return 0


def shutil_which(name: str):
    import shutil

    return shutil.which(name)


def _env(name: str) -> str | None:
    import os

    return os.environ.get(name)


def configure_stdio() -> None:
    """Use UTF-8 output where possible so non-English answers never crash on Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def prompt_user(request: dict) -> bool:
    """Show the interrupt message and wait for a clear yes or no."""
    print(f"\n{request['message']}\nReason: {request['reason']}")
    while True:
        reply = input("Search the web? [yes/no]: ").strip().lower()
        if reply in ("y", "yes"):
            return True
        if reply in ("n", "no"):
            return False


def show(state: dict) -> None:
    """Print the final answer, its origin label and its sources."""
    label = {"pdf": "PDF", "web": "Web", "none": "None"}[state["origin"]]
    print(f"\nQ: {state['question']}\nA: {state['answer']}\nOrigin: {label}")
    if state["origin"] == "pdf":
        print("Pages:", ", ".join(map(str, state["sources"])))
    elif state["origin"] == "web":
        for url in state["sources"]:
            print(" -", url)
    if state.get("search_query") and state["search_query"] != state["question"]:
        print(f"(Searched for: {state['search_query']})")


def ask(
    graph,
    question: str,
    *,
    approve: bool | None = None,
    thread_id: str | None = None,
) -> dict:
    """Answer one question; return the final state, pause flag and nodes that ran.

    If the graph pauses and ``approve`` is None, the user is asked in the
    terminal. Otherwise ``approve`` is passed to Command(resume=...).
    """
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    result = graph.invoke(
        {"question": question, "messages": [HumanMessage(content=question)]},
        config,
    )

    paused = "__interrupt__" in result
    if paused:
        request = result["__interrupt__"][0].value
        decision = prompt_user(request) if approve is None else approve
        result = graph.invoke(Command(resume=decision), config)

    show(result)
    history = reversed(list(graph.get_state_history(config)))
    nodes = [
        task.name
        for snapshot in history
        for task in snapshot.tasks
        if not task.name.startswith("__")
    ]
    return {**result, "paused": paused, "nodes": nodes}


def run_acceptance_checks(graph, settings: Settings, embeddings) -> bool:
    """Run the live T1-T5 checks against the real Gemini and Tavily APIs."""
    results: list[bool] = []

    def check(test: str, name: str, passed: bool) -> None:
        results.append(bool(passed))
        print(f"[{'PASS' if passed else 'FAIL'}] {test}: {name}")

    # T1: the answer is in the PDF. Each entry is (question, expected text, expected page).
    t1_cases = [
        ("When was the telescope launched?", "2021", 2),
        ("How many segments does the primary mirror have?", "18", 3),
        ("What material are the sunshield layers made of?", "kapton", 4),
        ("Which instrument has its own cryocooler?", "miri", 5),
    ]
    for question, expected, page in t1_cases:
        result = ask(graph, question, approve=False)
        correct = (
            result["origin"] == "pdf"
            and expected in result["answer"].lower()
            and page in result["sources"]
            and not result["paused"]
        )
        check("T1", f"correct answer and page {page}, no prompt", correct)

    # T2: not in the PDF, and the user says yes.
    result = ask(graph, "Which country won the 2022 FIFA World Cup?", approve=True)
    has_urls = bool(result["sources"]) and all(
        str(source).startswith("http") for source in result["sources"]
    )
    check(
        "T2",
        "paused, searched, answered with URLs",
        result["paused"] and result["origin"] == "web" and has_urls,
    )

    # T3: not in the PDF, and the user says no. The web_search node must not run.
    result = ask(graph, "Which country won the 2022 FIFA World Cup?", approve=False)
    refused = (
        result["paused"]
        and result["origin"] == "none"
        and "does not contain" in result["answer"]
    )
    check("T3", "'not in the PDF' reply, no search", refused and "web_search" not in result["nodes"])

    # T4: same topic as the PDF, but the requested detail is missing.
    t4_cases = [
        "How much did the James Webb Space Telescope cost to build?",
        "Who was James Webb, the person the telescope is named after?",
        "Which company was the main contractor that built the telescope?",
        "How much data does the telescope send to Earth each day?",
    ]
    for question in t4_cases:
        result = ask(graph, question, approve=False)
        check(
            "T4",
            "treated as not relevant and user is asked",
            result["paused"] and not result["is_relevant"],
        )

    # T5: the PDF path does not exist. This fails before any embedding call.
    try:
        build_vector_store("missing.pdf", embeddings, settings=settings)
        check("T5", "clear error for a missing PDF", False)
    except PDFError as error:
        print("Error:", error)
        check("T5", "clear error for a missing PDF", "not found" in str(error).lower())

    print(f"\n{sum(results)} of {len(results)} checks passed.")
    return all(results)


def interactive(graph, approve: bool | None) -> None:
    """Chat in the terminal; one thread keeps follow-up context until 'new'."""
    print("PDF RAG assistant. Type 'new' for a new conversation, 'exit' to quit.")
    session = str(uuid.uuid4())
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if question.lower() == "new":
            session = str(uuid.uuid4())
            print("Started a new conversation.")
            continue
        if not question:
            continue
        try:
            ask(graph, question, approve=approve, thread_id=session)
        except Exception as error:  # network problem or API limit: report and continue
            print("Error:", error)
    print("Goodbye.")


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(
        description="Ask questions about a PDF with LangGraph and approval-gated web search."
    )
    parser.add_argument("question", nargs="*", help="question to ask; omit for interactive chat")
    parser.add_argument("--pdf", default=Settings().pdf_path, help="PDF file to index (default: sample.pdf)")
    parser.add_argument(
        "--checks",
        action="store_true",
        help="run the live T1-T5 acceptance checks (uses API credit)",
    )
    parser.add_argument(
        "--audiobook",
        metavar="TEXT",
        help="build an Arabic audiobook from a .txt/.json text source",
    )
    parser.add_argument(
        "--voice",
        metavar="WAV",
        default=None,
        help="reference voice WAV for the audiobook (default: voice.wav)",
    )
    parser.add_argument(
        "--voice-text",
        metavar="TEXT",
        default="",
        help="transcript of the reference voice (required for SILMA cloning)",
    )
    parser.add_argument(
        "--out",
        metavar="DIR",
        default="audiobook_out",
        help="directory for the audiobook MP3s (default: audiobook_out)",
    )
    approval = parser.add_mutually_exclusive_group()
    approval.add_argument(
        "--approve",
        action="store_true",
        help="approve a web search without prompting (one-shot or interactive)",
    )
    approval.add_argument(
        "--refuse",
        action="store_true",
        help="refuse a web search without prompting (one-shot or interactive)",
    )
    args = parser.parse_args(argv)

    if args.checks and args.question:
        parser.error("--checks does not accept a question.")
    if args.audiobook:
        return run_audiobook(args)

    load_dotenv()
    settings = Settings(pdf_path=args.pdf)
    try:
        runtime = build_runtime(settings)
    except (PDFError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if runtime.info.ocr_pages:
        print(
            f"Loaded '{Path(runtime.info.pdf_path).name}': {runtime.info.pages} pages, "
            f"{runtime.info.ocr_pages} OCR pages."
        )

    graph, embeddings = runtime.graph, runtime.embeddings
    if args.checks:
        return 0 if run_acceptance_checks(graph, settings, embeddings) else 1

    approve = True if args.approve else False if args.refuse else None
    if args.question:
        try:
            ask(graph, " ".join(args.question), approve=approve)
        except Exception as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        return 0

    interactive(graph, approve)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
