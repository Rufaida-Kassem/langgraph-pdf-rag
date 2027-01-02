"""User accounts and each user's list of PDFs, stored in SQLite.

A single database file (``<data_dir>/app.db``) holds the users and the
``user_id -> doc_id`` mapping that defines each account's PDF library. The
actual text and vectors live in a per-user Chroma collection (see
``rag_workflow.library.Library``).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

MIN_PASSWORD_LENGTH = 8
MAX_FAILED_LOGINS = 5
LOCK_SECONDS = 300

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    salt BLOB NOT NULL,
    password_hash BLOB NOT NULL,
    failed_logins INTEGER NOT NULL DEFAULT 0,
    locked_until REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS documents (
    user_id INTEGER NOT NULL REFERENCES users(id),
    doc_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    pages INTEGER NOT NULL,
    ocr_pages INTEGER NOT NULL,
    PRIMARY KEY (user_id, doc_id)
);
"""


class AccountError(Exception):
    """An account problem, with a message that can be shown to the user."""


def hash_password(password: str, salt: bytes) -> bytes:
    """Slow, salted hash, so a stolen database does not reveal passwords."""
    return hashlib.scrypt(
        password.encode(), salt=salt, n=2**14, r=8, p=5, maxmem=128 * 1024 * 1024
    )


def signup_code_ok(provided: str, expected: str) -> bool:
    """Constant-time comparison; an empty expected code opens sign-up to everyone."""
    if not expected:
        return True
    return hmac.compare_digest(provided.encode(), expected.encode())


class Database:
    """Accounts and document registry, backed by one SQLite file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        """One short connection per operation: commits on success, rolls back on error."""
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    # --- accounts ---

    def create_user(self, username: str, password: str) -> int:
        username = username.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{3,30}", username):
            raise AccountError(
                "Use 3 to 30 letters, digits, dots, dashes or underscores for the username."
            )
        if len(password) < MIN_PASSWORD_LENGTH:
            raise AccountError(f"The password needs at least {MIN_PASSWORD_LENGTH} characters.")
        salt = os.urandom(16)
        try:
            with self._connect() as db:
                return db.execute(
                    "INSERT INTO users (username, salt, password_hash) VALUES (?, ?, ?)",
                    (username, salt, hash_password(password, salt)),
                ).lastrowid
        except sqlite3.IntegrityError:
            raise AccountError("That username is taken.") from None

    def log_in(self, username: str, password: str) -> int:
        """Return the user id, or raise AccountError. Repeated failures lock briefly."""
        with self._connect() as db:
            user = db.execute(
                "SELECT * FROM users WHERE username = ?", (username.strip(),)
            ).fetchone()
            if user and user["locked_until"] > time.time():
                raise AccountError("Too many failed attempts. Try again in a few minutes.")

            # Hash even for unknown users, so timing does not reveal who has an account.
            attempt = hash_password(password, user["salt"] if user else b"0" * 16)
            valid = bool(user) and hmac.compare_digest(attempt, user["password_hash"])
            if valid:
                db.execute("UPDATE users SET failed_logins = 0 WHERE id = ?", (user["id"],))
            elif user:
                db.execute(
                    "UPDATE users SET failed_logins = failed_logins + 1 WHERE id = ?",
                    (user["id"],),
                )
                db.execute(
                    "UPDATE users SET failed_logins = 0, locked_until = ? "
                    "WHERE id = ? AND failed_logins >= ?",
                    (time.time() + LOCK_SECONDS, user["id"], MAX_FAILED_LOGINS),
                )
        if not valid:  # raised after the block above, so the failure count is saved
            raise AccountError("Wrong username or password.")
        return user["id"]

    # --- documents ---

    def list_documents(self, user_id: int) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM documents WHERE user_id = ? ORDER BY filename", (user_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def add_document(
        self, user_id: int, doc_id: str, filename: str, pages: int, ocr_pages: int
    ) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?, ?)",
                (user_id, doc_id, filename, pages, ocr_pages),
            )

    def remove_document(self, user_id: int, doc_id: str) -> None:
        with self._connect() as db:
            db.execute(
                "DELETE FROM documents WHERE user_id = ? AND doc_id = ?", (user_id, doc_id)
            )
