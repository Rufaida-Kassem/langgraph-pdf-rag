"""Offline Streamlit tests for the accounts + multi-PDF interface using AppTest."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from rag_workflow.accounts import Database
from rag_workflow.web_app import safe_answer_markdown, shorten_url
from tests.fakes import FakeLLM, FakeSearch, build_graph

APP_TIMEOUT = 20

MULTI_CHUNKS = [
    {"text": "The secret code is ZEBRA.", "page": 2, "file": "sample.pdf"},
    {"text": "The ZEBRA launch site is described here.", "page": 3, "file": "notes.pdf"},
]


class FakeLibrary:
    """Stand-in for rag_workflow.library.Library that records calls offline."""

    def __init__(self, database: Database):
        self.database = database
        self.added: list[tuple[int, str, bytes]] = []
        self.removed: list[tuple[int, str]] = []
        self._counter = 0

    def add(self, user_id: int, filename: str, data: bytes) -> str:
        self._counter += 1
        doc_id = f"doc-{self._counter}"
        self.added.append((user_id, filename, data))
        self.database.add_document(user_id, doc_id, filename, 5, 0)
        return f"Added '{filename}' (5 pages)."

    def remove(self, user_id: int, doc_id: str) -> None:
        self.removed.append((user_id, doc_id))
        self.database.remove_document(user_id, doc_id)


def run_app_wrapper(services_loader):
    from rag_workflow.web_app import run_app

    run_app(services_loader=services_loader, load_env=False)


def missing_keys_app():
    from rag_workflow.web_app import run_app

    run_app(load_env=False)


@pytest.fixture
def services(tmp_path, monkeypatch):
    """Dummy keys plus fake database, library and graph for offline UI tests."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    database = Database(tmp_path / "app.db")
    library = FakeLibrary(database)
    llm = FakeLLM()
    search = FakeSearch()
    retrieval: list[tuple] = []

    def search_pdfs(query, user_id=None, doc_ids=None):
        retrieval.append((query, user_id, list(doc_ids or [])))
        return list(MULTI_CHUNKS)

    graph = build_graph(search_pdfs, llm, search)

    def loader(settings):
        return database, library, graph

    return SimpleNamespace(
        loader=loader,
        database=database,
        library=library,
        llm=llm,
        search=search,
        graph=graph,
        retrieval=retrieval,
    )


def start(services) -> AppTest:
    return AppTest.from_function(
        run_app_wrapper,
        kwargs={"services_loader": services.loader},
        default_timeout=APP_TIMEOUT,
    ).run()


def find_button(at: AppTest, key: str):
    matches = [button for button in at.button if button.key == key]
    assert len(matches) == 1, f"expected one button with key {key!r}"
    return matches[0]


def button_keys(at: AppTest) -> set[str]:
    return {button.key for button in at.button if button.key}


def text_input(at: AppTest, key: str):
    matches = [item for item in at.text_input if item.key == key]
    assert len(matches) == 1, f"expected one text_input with key {key!r}"
    return matches[0]


def register(at: AppTest, username: str = "alice", password: str = "correct-horse") -> AppTest:
    text_input(at, "new_username").set_value(username)
    text_input(at, "new_password").set_value(password)
    find_button(at, "submit_register").click().run()
    return at


def login(at: AppTest, username: str = "alice", password: str = "correct-horse") -> AppTest:
    text_input(at, "signin_user").set_value(username)
    text_input(at, "signin_pass").set_value(password)
    find_button(at, "submit_signin").click().run()
    return at


def add_sample(at: AppTest) -> AppTest:
    find_button(at, "add_sample").click().run()
    return at


# --- setup screen ---


def test_missing_keys_show_the_setup_screen(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    at = AppTest.from_function(missing_keys_app, default_timeout=APP_TIMEOUT).run()

    assert not at.exception
    assert at.error[0].value == "Missing API keys: GOOGLE_API_KEY, TAVILY_API_KEY"
    assert len(at.chat_input) == 0
    assert any("Finish setup" in item.value for item in at.markdown)
    assert "GOOGLE_API_KEY=your-google-key" in at.code[0].value


# --- accounts ---


def test_login_screen_shows_before_authentication(services):
    at = start(services)
    assert not at.exception
    assert "user_id" not in at.session_state
    assert len(at.chat_input) == 0
    assert any("Sign in" in item.value for item in at.markdown) or button_keys(at)


def test_register_then_chat_input_requires_a_pdf(services):
    at = register(start(services))
    assert not at.exception
    assert at.session_state.user_id == 1
    assert at.session_state.username == "alice"
    # No PDF yet, so the chat input is disabled.
    assert at.chat_input[0].disabled
    assert "add_sample" in button_keys(at)


def test_signout_clears_the_session(services):
    at = register(start(services))
    find_button(at, "sign_out").click().run()
    assert not at.exception
    assert "user_id" not in at.session_state
    assert "add_sample" not in button_keys(at)


def test_login_rejects_a_wrong_password(services):
    services.database.create_user("alice", "correct-horse")
    at = start(services)
    login(at, "alice", "wrong-password")
    assert not at.exception
    assert "user_id" not in at.session_state  # still not signed in
    assert any("Wrong username or password" in item.value for item in at.error)


def test_signup_code_is_required_when_set(services, monkeypatch):
    monkeypatch.setenv("SIGNUP_CODE", "secret-code")
    at = start(services)
    text_input(at, "new_username").set_value("alice")
    text_input(at, "new_password").set_value("correct-horse")
    # Wrong code.
    text_input(at, "signup_code_input").set_value("nope")
    find_button(at, "submit_register").click().run()
    assert "user_id" not in at.session_state
    assert any("sign-up code is wrong" in item.value.lower() for item in at.error)

    # Correct code.
    text_input(at, "signup_code_input").set_value("secret-code")
    find_button(at, "submit_register").click().run()
    assert not at.exception
    assert at.session_state.user_id == 1  # alice created with the right code


# --- library / chat ---


def test_add_pdf_then_ask_returns_pdf_answer_with_file_sources(services):
    at = register(start(services))
    add_sample(at)
    assert not at.exception
    assert (1, "sample.pdf", services.library.added[0][2]) == services.library.added[0]
    assert [d["filename"] for d in services.database.list_documents(1)] == ["sample.pdf"]

    at.chat_input[0].set_value("What is the code ZEBRA?").run()
    assert not at.exception

    messages = at.session_state.messages
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[-1]["origin"] == "pdf"
    assert messages[-1]["sources"] == ["sample.pdf, page 2", "notes.pdf, page 3"]

    # Retrieval received the user and the selected doc id.
    query, user_id, doc_ids = services.retrieval[-1]
    assert user_id == 1
    assert doc_ids == ["doc-1"]

    # The cited file + page sources are rendered as text under the answer.
    assert any("sample.pdf, page 2" in item.value for item in at.chat_message[1].text)


def test_empty_library_disables_chat_input_and_guides(services):
    at = register(start(services))
    assert not at.exception
    assert len(at.chat_input) == 1
    assert at.chat_input[0].disabled
    assert any("Add PDFs" in item.value for item in at.caption)


def test_irrelevant_question_pauses_until_the_user_refuses(services):
    at = register(start(services))
    add_sample(at)

    at.chat_input[0].set_value("What is the WEBFACT?").run()
    assert not at.exception
    assert at.session_state.pending is not None
    assert services.search.queries == []  # nothing searched before approval
    assert at.chat_input[0].disabled
    assert {"search_web", "dont_search"} <= button_keys(at)

    find_button(at, "dont_search").click().run()
    assert not at.exception
    assert at.session_state.pending is None
    assert services.search.queries == []
    assert at.session_state.messages[-1]["origin"] == "none"
    assert not at.chat_input[0].disabled


def test_approving_search_shows_web_answer_and_clickable_source(services):
    at = register(start(services))
    add_sample(at)

    at.chat_input[0].set_value("What is the WEBFACT?").run()
    find_button(at, "search_web").click().run()

    assert not at.exception
    assert services.search.queries == ["What is the WEBFACT?"]
    last = at.session_state.messages[-1]
    assert last["origin"] == "web"
    assert last["sources"] == ["https://example.org/webfact"]
    assert len(at.link_button) == 1
    assert at.link_button[0].proto.url == "https://example.org/webfact"


def test_delete_document_removes_it_and_disables_search(services):
    at = register(start(services))
    add_sample(at)
    doc_id = services.library.added[0] and "doc-1"
    find_button(at, f"delete-{doc_id}").click().run()
    assert not at.exception
    assert services.database.list_documents(1) == []
    assert at.chat_input[0].disabled


def test_new_chat_clears_the_conversation_and_deletes_the_thread(services):
    at = register(start(services))
    add_sample(at)
    at.chat_input[0].set_value("What is the code ZEBRA?").run()
    old_thread = at.session_state.thread_id
    assert at.session_state.messages[-1]["origin"] == "pdf"

    find_button(at, "new_chat").click().run()
    assert not at.exception
    assert at.session_state.messages == []
    assert at.session_state.thread_id != old_thread
    # The old thread's state is gone (deleted checkpoints).
    assert not services.graph.get_state({"configurable": {"thread_id": old_thread}}).values


def test_audiobook_workspace_renders_and_requires_text(services):
    at = register(start(services))
    # Switch the sidebar workspace to Audiobook.
    at.radio[0].set_value("Audiobook").run()
    assert not at.exception
    assert any("Turn Arabic text" in item.value for item in at.markdown or [])
    assert "submit_audiobook" in button_keys(at)

    # Submitting empty text shows a friendly validation message.
    find_button(at, "submit_audiobook").click().run()
    assert not at.exception
    assert any("Paste some Arabic text" in item.value for item in at.error)


# --- display helpers ---


def test_display_helpers_shorten_urls_and_disable_remote_images():
    long_url = "https://www.example.org/" + "a" * 100
    label = shorten_url(long_url, limit=30)
    assert label.startswith("example.org/")
    assert label.endswith("...")
    assert len(label) <= 30

    assert safe_answer_markdown("![tracker](https://example.org/pixel.png)") == (
        "[tracker](https://example.org/pixel.png)"
    )
    assert safe_answer_markdown("Normal **markdown** stays.") == "Normal **markdown** stays."
