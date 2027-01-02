"""Streamlit interface for the LangGraph PDF RAG workflow.

The app has user accounts (see ``rag_workflow.accounts``) and a per-user
multi-PDF library (see ``rag_workflow.library``). A signed-in user uploads their
own PDFs, ticks which to search, and asks questions across them. When the
selected PDFs cannot answer, the graph pauses and asks for permission before it
searches the web.
"""

from __future__ import annotations

import html
import logging
import os
import uuid
from pathlib import Path
from typing import Callable

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from rag_workflow.accounts import AccountError, signup_code_ok
from rag_workflow.audiobook import (
    AudiobookBackendError,
    generate_audiobook,
)
from rag_workflow.config import Settings
from rag_workflow.pdf import PDFError

APP_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PDF = APP_DIR / "sample.pdf"
WORKFLOW_IMAGE = APP_DIR / "workflow.png"
REQUIRED_KEYS = ("GOOGLE_API_KEY", "TAVILY_API_KEY")
BUNDLED_VOICE = APP_DIR / "voice.wav"

ORIGIN_META = {
    "pdf": ("PDF", "blue", ":material/description:"),
    "web": ("Web", "violet", ":material/public:"),
    "none": ("None", "gray", ":material/block:"),
}

CUSTOM_CSS = """
<style>
  :root {
    --rag-accent: #6d28d9;
    --rag-ink: #1f1b2d;
    --rag-muted: #6b6880;
    --rag-border: #e7e3f4;
  }
  .stApp {
    background:
      radial-gradient(1100px 520px at 88% -10%, #ede9fe 0%, transparent 55%),
      radial-gradient(900px 500px at -10% 30%, #e0f2fe 0%, transparent 45%),
      #fbfaff;
  }
  .block-container {
    max-width: 920px;
    padding-top: 2.1rem;
    padding-bottom: 7rem;
  }
  [data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.82);
    border-right: 1px solid var(--rag-border);
  }
  [data-testid="stHeader"] { background: transparent; }
  .rag-hero {
    padding: 1.55rem 1.8rem 1.45rem;
    margin-bottom: 1.2rem;
    border-radius: 24px;
    background: linear-gradient(135deg, #2e1065 0%, #5b21b6 55%, #7c3aed 100%);
    color: #ffffff;
    box-shadow: 0 18px 40px -24px rgba(76, 29, 149, 0.65);
  }
  .rag-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    color: #ddd6fe;
    margin-bottom: 0.55rem;
  }
  .rag-hero h1 {
    font-size: clamp(1.8rem, 4vw, 2.5rem);
    line-height: 1.08;
    margin: 0 0 0.65rem;
    padding: 0;
    color: #ffffff;
    font-weight: 750;
    letter-spacing: -0.02em;
  }
  .rag-hero h1 span { color: #c4b5fd; }
  .rag-hero p {
    max-width: 660px;
    margin: 0;
    color: #ede9fe;
    font-size: 0.98rem;
    line-height: 1.55;
  }
  .rag-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 1rem;
  }
  .rag-pills span {
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.28rem 0.62rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.13);
    border: 1px solid rgba(255, 255, 255, 0.18);
    color: #f5f3ff;
  }
  .rag-side-brand {
    font-weight: 750;
    font-size: 1.08rem;
    letter-spacing: -0.01em;
    color: var(--rag-ink);
  }
  .rag-settings { display: grid; gap: 0.45rem; }
  .rag-settings > div {
    display: flex;
    justify-content: space-between;
    gap: 0.75rem;
    align-items: baseline;
    font-size: 0.84rem;
    padding-bottom: 0.42rem;
    border-bottom: 1px dashed var(--rag-border);
  }
  .rag-settings > div:last-child { border-bottom: 0; padding-bottom: 0; }
  .rag-settings span { color: var(--rag-muted); }
  .rag-settings b {
    color: var(--rag-ink);
    font-weight: 600;
    text-align: right;
    overflow-wrap: anywhere;
  }
  .rag-side-foot {
    color: var(--rag-muted);
    font-size: 0.76rem;
    line-height: 1.45;
  }
  [data-testid="stChatMessage"] {
    border-radius: 18px;
    padding: 0.35rem 0.65rem;
  }
</style>
"""


def app_settings() -> Settings:
    """Settings with paths anchored to this project, not the launch directory.

    Persistent data (accounts, Chroma, OCR cache) live under ``DATA_DIR`` when set
    (a mounted volume in Docker), falling back to ``<project>/data`` otherwise.
    """
    data_dir = Path(os.environ.get("DATA_DIR") or (APP_DIR / "data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        pdf_path=str(SAMPLE_PDF),
        data_dir=str(data_dir),
        chroma_dir=str(data_dir / "chroma_db"),
        ocr_cache_dir=str(data_dir / "ocr_cache"),
        signup_code=os.environ.get("SIGNUP_CODE", ""),
    )


def shorten_url(url: str, limit: int = 72) -> str:
    """Make a readable button label while keeping the full URL as the target."""
    label = url.split("://", 1)[-1]
    if label.startswith("www."):
        label = label[4:]
    if len(label) > limit:
        label = label[: limit - 3].rstrip() + "..."
    return label


def safe_answer_markdown(answer: str) -> str:
    """Disable remote image embeds in answers coming from PDFs or the web."""
    return answer.replace("![", "[")


def render_hero() -> None:
    st.markdown(
        """
        <div class="rag-hero">
          <div class="rag-eyebrow">LANGGRAPH &middot; PDF RAG</div>
          <h1>Ask your PDFs.<br><span>Cite every answer.</span></h1>
          <p>Grounded answers with file names and page numbers. When your PDFs cannot answer,
          you decide whether the assistant may search the web before any request is sent.</p>
          <div class="rag-pills">
            <span>Follow-up rewriting</span>
            <span>Evidence-checked grading</span>
            <span>Verified citations</span>
            <span>Human-approved web search</span>
            <span>Automatic OCR for scans</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_audiobook_hero() -> None:
    st.markdown(
        """
        <div class="rag-hero">
          <div class="rag-eyebrow">SILMA &middot; ARABIC TTS</div>
          <h1>Turn Arabic text<br><span>into an audiobook.</span></h1>
          <p>Diacritize with Tashkeel-v4, split into natural spoken segments, clone a voice
          with SILMA, and export resumable MP3 hours. Needs a GPU + Hugging Face token
          (HF_TOKEN) for generation.</p>
          <div class="rag-pills">
            <span>Automatic harakat</span>
            <span>Arabic-aware chunking</span>
            <span>Voice cloning</span>
            <span>Resumable hours</span>
            <span>Loudness-normalised MP3</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_setup_screen(missing: list[str]) -> None:
    render_hero()
    st.error("Missing API key" + ("s" if len(missing) > 1 else "") + ": " + ", ".join(missing))
    with st.container(border=True):
        st.markdown("#### Finish setup")
        st.markdown(
            "Add both keys to a `.env` file next to `streamlit_app.py` (copy `.env.example`), "
            "or set them as environment variables. Then reload this page."
        )
        st.code("GOOGLE_API_KEY=your-google-key\nTAVILY_API_KEY=your-tavily-key", language="bash")
        st.markdown(
            "Get keys from [Google AI Studio](https://aistudio.google.com/apikey) and "
            "[Tavily](https://app.tavily.com). Keys are read on the server and never shown in the browser."
        )


def load_services(settings: Settings):
    """Create the shared database, library and graph. Real service builder."""
    from rag_workflow.runtime import build_services

    return build_services(settings)


@st.cache_resource(show_spinner=False)
def cached_services(settings: Settings):
    """Build the real services once per settings combination per server process."""
    return load_services(settings)


# --- accounts ---


def show_login(database, settings: Settings) -> None:
    st.title("PDF RAG Assistant")
    st.write("Sign in to ask questions about your PDFs.")
    sign_in, register = st.tabs(["Sign in", "Create account"])

    with sign_in, st.form("sign_in"):
        username = st.text_input("Username", key="signin_user")
        password = st.text_input("Password", type="password", key="signin_pass")
        if st.form_submit_button("Sign in", type="primary", key="submit_signin"):
            try:
                start_session(database.log_in(username, password), username)
            except AccountError as error:
                st.error(str(error))

    with register, st.form("register"):
        username = st.text_input("Username", key="new_username")
        password = st.text_input("Password", type="password", key="new_password")
        code = st.text_input("Sign-up code", type="password", key="signup_code_input") if settings.signup_code else ""
        if st.form_submit_button("Create account", type="primary", key="submit_register"):
            try:
                if not signup_code_ok(code, settings.signup_code):
                    raise AccountError("The sign-up code is wrong.")
                start_session(database.create_user(username, password), username)
            except AccountError as error:
                st.error(str(error))


def start_session(user_id: int, username: str) -> None:
    # Session state lives on the server, so the browser cannot change the user id.
    st.session_state.update(
        user_id=user_id,
        username=username.strip(),
        messages=[],
        pending=None,
        thread_id=str(uuid.uuid4()),
        flash_error=None,
    )
    st.rerun()


def sign_out(graph) -> None:
    thread_id = st.session_state.get("thread_id")
    if graph is not None and thread_id:
        try:
            graph.checkpointer.delete_thread(thread_id)
        except Exception:
            pass  # cleanup is best-effort
    st.session_state.clear()


def init_session_state() -> None:
    """Create per-browser-session chat state on first load (after login)."""
    defaults = {
        "messages": [],
        "pending": None,
        "thread_id": str(uuid.uuid4()),
        "flash_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_chat(graph=None) -> None:
    """Start a fresh LangGraph thread and clear visible chat state."""
    old_thread = st.session_state.get("thread_id")
    if graph is not None and old_thread:
        try:
            graph.checkpointer.delete_thread(old_thread)
        except Exception:
            pass
    st.session_state.messages = []
    st.session_state.pending = None
    st.session_state.flash_error = None
    st.session_state.thread_id = str(uuid.uuid4())


# --- sidebar: the user's library ---


def render_library_sidebar(database, library, graph) -> list[str]:
    """Show the user's PDFs and return the ids of those to search."""
    user_id = st.session_state.user_id
    selected: list[str] = []

    with st.sidebar:
        st.markdown('<div class="rag-side-brand">PDF RAG workspace</div>', unsafe_allow_html=True)
        st.caption(f"Signed in as {st.session_state.username}")
        st.button("Sign out", key="sign_out", on_click=sign_out, args=(graph,))
        if st.button(
            "New chat",
            key="new_chat",
            icon=":material/add_comment:",
            type="primary",
            width="stretch",
        ):
            reset_chat(graph)
            st.rerun()

        st.markdown("#### Your PDFs")
        with st.form("upload", clear_on_submit=True, border=False):
            files = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
            if st.form_submit_button("Add", key="add_pdfs") and files:
                for file in files:
                    with st.spinner(f"Reading {file.name}. Scanned pages take longer."):
                        try:
                            st.success(library.add(user_id, file.name, file.getvalue()))
                        except PDFError as error:
                            st.error(str(error))
                        except Exception:
                            logging.exception("Indexing failed")
                            st.error(f"Could not index '{file.name}'. Try again in a moment.")

        documents = database.list_documents(user_id)
        if not documents and SAMPLE_PDF.is_file():
            if st.button(
                "Add sample.pdf",
                key="add_sample",
                icon=":material/description:",
                width="stretch",
                help="Try the app with the bundled five-page sample document.",
            ):
                try:
                    st.success(library.add(user_id, "sample.pdf", SAMPLE_PDF.read_bytes()))
                    st.rerun()
                except Exception:
                    logging.exception("Could not add sample.pdf")
                    st.error("Could not add sample.pdf right now.")

        for document in documents:
            choose, delete = st.columns([5, 1], vertical_alignment="center")
            if choose.checkbox(
                document["filename"], value=True, key=f"use-{document['doc_id']}"
            ):
                selected.append(document["doc_id"])
            if delete.button(
                "",
                icon=":material/delete:",
                key=f"delete-{document['doc_id']}",
                help=f"Remove {document['filename']}",
            ):
                library.remove(user_id, document["doc_id"])
                st.rerun()

        if documents:
            st.caption("Ticked PDFs are searched.")
        return selected


# --- chat ---


def assistant_message(result: dict) -> dict:
    """Copy the fields the UI needs from a finished graph state."""
    return {
        "role": "assistant",
        "answer": result.get("answer", ""),
        "origin": result.get("origin", "none"),
        "sources": list(result.get("sources", [])),
        "search_query": result.get("search_query", ""),
        "question": result.get("question", ""),
    }


def run_graph(graph, graph_input) -> None:
    """Invoke or resume the graph, then rerun to render the new state."""
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    resuming = isinstance(graph_input, Command)
    if not resuming:
        st.session_state.pending = None
    st.session_state.flash_error = None

    try:
        with st.spinner("Working on it..."):
            result = graph.invoke(graph_input, config)
    except Exception:
        logging.exception("Graph invocation failed")
        if resuming:
            st.session_state.flash_error = "The request did not finish. Please try again."
        else:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "answer": "Something went wrong while answering. Please try again.",
                    "origin": "none",
                    "sources": [],
                    "search_query": "",
                    "question": "",
                }
            )
        st.rerun()

    if "__interrupt__" in result:
        st.session_state.pending = result["__interrupt__"][0].value
    else:
        st.session_state.pending = None
        st.session_state.messages.append(assistant_message(result))
    st.rerun()


def submit_question(graph, question: str, doc_ids: list[str]) -> None:
    """Add the user's message and start a new graph turn across the selected PDFs."""
    question = question.strip()
    if not question:
        return
    st.session_state.messages.append({"role": "user", "text": question})
    run_graph(
        graph,
        {
            "user_id": st.session_state.user_id,
            "doc_ids": doc_ids,
            "question": question,
            "messages": [HumanMessage(content=question)],
        },
    )


def render_user_message(message: dict) -> None:
    with st.chat_message("user"):
        st.text(message["text"])


def render_answer_meta(message: dict, message_index: int) -> None:
    origin = message.get("origin", "none")
    label, color, icon = ORIGIN_META.get(origin, ORIGIN_META["none"])
    sources = message.get("sources", [])

    with st.container(horizontal=True, vertical_alignment="center", gap="small", wrap=True):
        st.badge(label, icon=icon, color=color)
        if origin == "web":
            for source_index, url in enumerate(sources):
                if isinstance(url, str) and url.startswith(("http://", "https://")):
                    st.link_button(
                        shorten_url(url),
                        url,
                        key=f"source_{message_index}_{source_index}",
                        icon=":material/open_in_new:",
                        type="tertiary",
                        width="stretch",
                        help=url,
                    )
        elif origin == "pdf":
            for source in sources:
                if isinstance(source, int):
                    st.badge(f"Page {source}", icon=":material/bookmark:", color="blue")
                else:
                    st.text(source)


def render_assistant_message(message: dict, message_index: int) -> None:
    with st.chat_message("assistant", avatar="📄"):
        st.markdown(safe_answer_markdown(message["answer"]))
        search_query = message.get("search_query", "")
        question = message.get("question", "")
        if search_query and question and search_query != question:
            st.caption(f"Resolved search query: {search_query}")
        render_answer_meta(message, message_index)


def render_pending(pending: dict, graph) -> None:
    query = pending.get("search_query") or pending.get("question", "")
    with st.chat_message("assistant", avatar="📄"):
        st.markdown("**The PDFs do not contain the answer.** Would you like me to search the web?")
        question = pending.get("question", "")
        if question and question != query:
            st.caption(f"Your question: {question}")
        if pending.get("reason"):
            st.caption(f"Grader's reason: {pending['reason']}")
        st.markdown("**Query to send to Tavily**")
        st.code(query, language=None, wrap_lines=True)
        st.caption(
            "No web request is made until you approve. Approving sends this query to Tavily; "
            "its results are then used to answer with source links."
        )
        with st.container(horizontal=True, gap="small"):
            if st.button(
                "Search the web",
                key="search_web",
                icon=":material/travel_explore:",
                type="primary",
            ):
                run_graph(graph, Command(resume=True))
            if st.button("Don't search", key="dont_search", icon=":material/block:"):
                run_graph(graph, Command(resume=False))


def render_empty_state(has_docs: bool) -> None:
    with st.container(border=True):
        st.markdown("#### Start with a question")
        if has_docs:
            st.caption(
                "The assistant searches the selected PDFs first. If the answer is missing, "
                "it pauses and asks before using the web."
            )
        else:
            st.caption("Add PDFs in the sidebar (or add sample.pdf), then ask a question.")


def render_workflow_expander() -> None:
    with st.expander("How this workflow works", icon=":material/account_tree:"):
        image_column, text_column = st.columns([1, 1.15], vertical_alignment="center")
        with image_column:
            if WORKFLOW_IMAGE.is_file():
                st.image(str(WORKFLOW_IMAGE), caption="The LangGraph workflow", width="stretch")
        with text_column:
            st.markdown(
                """
                - **Rewrite** turns follow-ups into standalone questions.
                - **Retrieve** fetches the top chunks with their file and page numbers.
                - **Grade** uses structured output and requires supporting excerpts.
                - **Answer from PDF** cites only real retrieved pages.
                - **Ask user** pauses with `interrupt()`; nothing is searched yet.
                - **Web search** runs only after approval, then cites real result URLs.
                """
            )
            st.caption("Answers are always labelled PDF, Web, or None.")


def render_main(graph, doc_ids: list[str]) -> None:
    render_hero()
    if st.session_state.get("flash_error"):
        st.error(st.session_state.flash_error)
        st.session_state.flash_error = None

    messages = st.session_state.messages
    pending = st.session_state.pending
    has_docs = bool(doc_ids)

    if not has_docs:
        st.warning("Add a PDF to your library and tick it to start asking questions.")

    if not messages and not pending:
        render_empty_state(has_docs)
    else:
        for index, message in enumerate(messages):
            if message["role"] == "user":
                render_user_message(message)
            else:
                render_assistant_message(message, index)
        if pending:
            render_pending(pending, graph)

    render_workflow_expander()

    question = st.chat_input(
        "Ask a question about your selected PDFs...",
        key="chat_input",
        max_chars=400,
        disabled=bool(pending) or not has_docs,
    )
    if question and question.strip():
        submit_question(graph, question.strip(), doc_ids)


def render_audiobook_page(settings, database, *, user_id: int) -> None:
    """Audiobook generator: paste Arabic text, generate resumable MP3 hours.

    Generation needs a GPU and ``HF_TOKEN``; without them a graceful
    ``AudiobookBackendError`` message is shown instead of a crash.
    """
    output_dir = Path(settings.data_dir) / "audiobooks" / str(user_id)
    render_audiobook_hero()
    st.caption(
        "Requires a GPU, a Hugging Face token (``HF_TOKEN``) and ffmpeg. "
        "The voice is cloned from ClArTTS; credit it and label the audio as AI-generated."
    )

    with st.form("audiobook_input"):
        text = st.text_area(
            "Arabic text to narrate",
            height=180,
            key="audiobook_text",
            placeholder="الصق نصاً عربياً هنا...",
        )
        word_count = len(text.split()) if text.strip() else 0
        st.caption(f"{word_count} words")
        voice_text = st.text_input(
            "Reference transcript (what the voice WAV says)",
            key="audiobook_voice_text",
        )
        generate = st.form_submit_button(
            "Generate audiobook", type="primary", key="submit_audiobook"
        )

    if generate:
        if not text.strip():
            st.error("Paste some Arabic text first.")
        elif not voice_text.strip():
            st.error("Provide the reference transcript (voice text).")
        else:
            ref_file = BUNDLED_VOICE if BUNDLED_VOICE.is_file() else "voice.wav"
            try:
                with st.spinner("Diacritizing and synthesising... (this can take a long time)"):
                    mp3s, chunk_count = generate_audiobook(
                        text,
                        output_dir,
                        ref_file=str(ref_file),
                        voice_text=voice_text.strip(),
                    )
                st.success(f"Synthesised {chunk_count} spoken chunks.")
                for mp3 in mp3s:
                    st.audio(str(mp3))
            except AudiobookBackendError as error:
                st.error(f"Could not generate: {error}")
            except Exception:
                logging.exception("Audiobook generation failed")
                st.error("Audiobook generation failed. Check the GPU, HF token and ffmpeg.")

    if output_dir.is_dir():
        hours = sorted(output_dir.glob("audiobook_hour_*.mp3"))
        if hours:
            st.markdown("#### Existing hours")
            for hour in hours:
                st.audio(str(hour))


def run_app(
    *,
    services_loader: Callable[[Settings], tuple] | None = None,
    load_env: bool = True,
) -> None:
    """Render the whole Streamlit app.

    ``services_loader(settings)`` must return ``(database, library, graph)`` and
    ``load_env`` controls whether ``.env`` is read; both are injectable so AppTest
    can exercise the interface offline with fake model services.
    """
    if load_env:
        load_dotenv(APP_DIR / ".env")

    st.set_page_config(
        page_title="PDF RAG Assistant",
        page_icon="📄",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    missing = [key for key in REQUIRED_KEYS if not os.environ.get(key)]
    if missing:
        render_setup_screen(missing)
        st.stop()

    settings = app_settings()
    loader = services_loader or cached_services
    try:
        database, library, graph = loader(settings)
    except Exception:
        logging.exception("Could not prepare services")
        render_hero()
        st.error(
            "Could not prepare the PDF assistant. Check the API keys, network connection and try again."
        )
        if st.button("Try again", key="retry_startup", icon=":material/refresh:"):
            st.rerun()
        st.stop()

    if "user_id" not in st.session_state:
        show_login(database, settings)
        st.stop()

    init_session_state()
    workspace = st.sidebar.radio(
        "Workspace",
        ["PDF RAG chat", "Audiobook"],
        key="workspace",
        label_visibility="collapsed",
    )
    if workspace == "Audiobook":
        render_audiobook_page(settings, database, user_id=st.session_state.user_id)
        st.stop()
    doc_ids = render_library_sidebar(database, library, graph)
    render_main(graph, doc_ids)
