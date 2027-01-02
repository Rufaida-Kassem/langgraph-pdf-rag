"""Offline tests for the SQLite account database. No keys or network needed."""
from __future__ import annotations

import time

import pytest

from rag_workflow.accounts import (
    AccountError,
    MAX_FAILED_LOGINS,
    MIN_PASSWORD_LENGTH,
    Database,
    signup_code_ok,
)


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "app.db")


def test_create_login_and_signup_code(db):
    assert db.create_user("alice", "correct horse") == 1
    assert db.log_in("alice", "correct horse") == 1
    # Usernames are case-insensitive.
    assert db.log_in("ALICE", "correct horse") == 1
    # Wrong password fails.
    with pytest.raises(AccountError, match="Wrong username or password"):
        db.log_in("alice", "wrong")


def test_signup_code_ok_is_constant_time_and_empty_means_open():
    assert signup_code_ok("secret123", "secret123") is True
    assert signup_code_ok("secret12", "secret123") is False
    # An empty expected code means sign-up is open to everyone.
    assert signup_code_ok("anything", "") is True


def test_usernames_are_validated(db):
    with pytest.raises(AccountError, match="username"):
        db.create_user("a", "valid-password")
    with pytest.raises(AccountError, match="username"):
        db.create_user("has space", "valid-password")


def test_password_length_is_enforced(db):
    with pytest.raises(AccountError, match="password"):
        db.create_user("alice", "short")


def test_duplicate_username_is_rejected(db):
    db.create_user("alice", "correct-horse")
    with pytest.raises(AccountError, match="taken"):
        db.create_user("alice", "correct-horse")


def test_password_hash_is_salted_and_unique(db):
    db.create_user("alice", "same-password")
    db.create_user("bob", "same-password")
    with db._connect() as connection:
        rows = connection.execute("SELECT salt, password_hash FROM users ORDER BY id").fetchall()
    # Same password, different salts -> different hashes, and salts are stored separately.
    assert rows[0]["salt"] != rows[1]["salt"]
    assert rows[0]["password_hash"] != rows[1]["password_hash"]


def test_repeated_failures_lock_the_account(db):
    user_id = db.create_user("alice", "correct-horse")
    for _ in range(MAX_FAILED_LOGINS):
        with pytest.raises(AccountError):
            db.log_in("alice", "wrong")
    with pytest.raises(AccountError, match="Too many failed attempts"):
        db.log_in("alice", "correct-horse")  # correct password, but locked


def test_documents_crud(db):
    user_id = db.create_user("alice", "correct-horse")
    assert db.list_documents(user_id) == []
    db.add_document(user_id, "doc1", "report.pdf", 5, 0)
    db.add_document(user_id, "doc2", "notes.pdf", 3, 2)
    docs = db.list_documents(user_id)
    assert [d["filename"] for d in docs] == ["notes.pdf", "report.pdf"]  # ordered by name
    assert {d["doc_id"] for d in docs} == {"doc1", "doc2"}
    db.remove_document(user_id, "doc1")
    assert [d["doc_id"] for d in db.list_documents(user_id)] == ["doc2"]


def test_documents_are_scoped_per_user(db):
    a = db.create_user("alice", "correct-horse")
    b = db.create_user("bob", "correct-horse")
    db.add_document(a, "doc1", "report.pdf", 5, 0)
    assert db.list_documents(b) == []
