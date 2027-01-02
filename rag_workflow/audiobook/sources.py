"""Text ingestion for the audiobook pipeline.

Handles the two common inputs the notebook produced: plain UTF-8 text or the
Shamela JSON list of paragraphs. Also exposes the shamela scraper for the full
book-download path (network-gated but install-free beyond stdlib + bs4).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def load_text_source(path: str | Path) -> str:
    """Return a single flat string from a file.

    If the file is JSON and contains a list, its items (paragraphs) are joined
    with spaces; otherwise the file is read as plain text.
    """
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except (ValueError, json.JSONDecodeError):
        return raw
    if isinstance(data, list):
        return " ".join(_stringify(item) for item in data if _stringify(item))
    if isinstance(data, dict) and isinstance(data.get("paragraphs"), list):
        paragraphs = [p.get("text", "") for p in data["paragraphs"]]
        return " ".join(text for text in paragraphs if text)
    return raw


def _stringify(item) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict) and "text" in item:
        return str(item["text"])
    if isinstance(item, dict) and "Arabic" in item:
        return str(item["Arabic"])
    return str(item)


def shamela_paragraphs(
    book_id: int,
    first_page: int,
    last_page: int,
    *,
    session=None,
    sleep: float = 1.0,
    quiet: bool = False,
) -> list[str]:
    """Download a free Shamela book's paragraphs as a flat list of strings.

    This needs network access (and for reliability, the ``bs4`` package). It is
    intentionally separate from the offline pipeline so the rest of the module
    never touches the network.
    """
    import time

    import requests
    from bs4 import BeautifulSoup

    if session is None:
        session = requests.Session()
        session.headers["User-Agent"] = "Mozilla/5.0"

    paragraphs: list[str] = []
    for page in range(first_page, last_page + 1):
        for attempt in range(4):
            try:
                response = session.get(
                    f"https://shamela.ws/book/{book_id}/{page}", timeout=60
                )
                response.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
        body = BeautifulSoup(response.content, "html.parser").select_one("div.nass")
        if body is None:
            raise RuntimeError(f"No text found on page {page}")
        for extra in body.select("a.btn_tag, .hamesh"):  # copy buttons, footnotes
            extra.decompose()
        paragraphs += [p.get_text(" ", strip=True) for p in body.find_all("p")]
        if not quiet and page % 50 == 0:
            print("page", page)
        time.sleep(sleep)  # be gentle with a free site
    return paragraphs
