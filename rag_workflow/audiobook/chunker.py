"""Arabic-aware text chunking for a TTS pipeline.

Ports the notebook's ``RecursiveCharacterTextSplitter`` configuration: it tries
sentence ends first, then clause breaks, then a word starting with ``و``, then
any space, so each spoken segment is a natural unit short enough for the model.
No overlap: overlapping text would be read twice.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_MAX_CHARS = 160

# Try sentence ends first, then clauses (؛ :), then a comma, then a word
# starting with و, then any space, then fall through (character split).
_SEPARATORS = [
    r"(?<=[.؟!])\s+",
    r"(?<=[؛:])\s+",
    r"(?<=،)\s+",
    r"\s+(?=و)",
    r"\s+",
    "",
]


def chunk_arabic(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split Arabic text into natural, TTS-sized spoken segments.

    Returns a list of non-empty segments; pieces with no alphabetic character
    are dropped. ``max_chars`` is the soft upper bound per segment.
    """
    splitter = RecursiveCharacterTextSplitter(
        separators=_SEPARATORS,
        is_separator_regex=True,
        keep_separator=True,
        chunk_size=max_chars,
        chunk_overlap=0,  # TTS must not read words twice
    )
    return [
        piece.strip()
        for piece in splitter.split_text(text)
        if any(ch.isalpha() for ch in piece)
    ]
