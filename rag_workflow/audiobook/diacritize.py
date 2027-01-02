"""Tashkeel-v4 diacritization for Arabic.

Ports the notebook's ``vocalize`` batching logic (word-by-word batching of 300
characters, keeping bracketed verses that already carry harakat) and the GPU
diacritizer. The pure batching/``vocalize`` logic is testable with a fake
``diacritize`` callback; only the actual model load is GPU/HF-gated.
"""

from __future__ import annotations

import re
from typing import Callable

# Arabic diacritical marks (fatha, damma, kasra, sukun, shadda, tanwin...).
MARKS = "[\u064B-\u0652]"
MODEL_NAME = "ahmedsamirtarjama/Tashkeel-v4"
_MAX_BATCH = 300  # diacritized characters per model call


class AudiobookBackendError(RuntimeError):
    """Raised when a heavy generative backend (GPU model, SILMA) is required."""


def _load_tashkeel(model_name: str = MODEL_NAME, token: str | None = None, device="cuda"):
    """Load the Tashkeel-v4 model onto a GPU. Heavy and network/gated."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:  # pragma: no cover - only hit off-GPU
        raise AudiobookBackendError(
            "Diacritization needs `transformers` and `torch`; they are not installed."
        ) from error
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, token=token)
    model = (
        AutoModel.from_pretrained(model_name, trust_remote_code=True, token=token)
        .to(device)
        .eval()
    )
    return model, tokenizer, torch


def _strip_marks(part: str) -> str:
    return re.sub(MARKS, "", part)


def _keep_verse(part: str) -> bool:
    """A bracketed verse already carrying harakat is kept as-is."""
    return part[0] in "\uFD3F{" and re.search(MARKS, part)


def vocalize(paragraph: str, diacritize: Callable[[str], str]) -> str:
    """Add harakat to a paragraph, diacritizing words in batches.

    ``diacritize(text) -> str`` is the injected model call so tests can fake it.
    Bracketed verses (﴿...﴾ or {...}) that already have marks are passed through.
    """
    out: list[str] = []
    for part in re.split(r"(\uFD3F[^\uFD3E]*\uFD3E|\{[^}]*\})", paragraph):
        if not part.strip():
            continue
        if part[0] in "\uFD3F{" and _keep_verse(part):
            out.append(part)
            continue
        piece = ""
        for word in _strip_marks(part).split() + [None]:
            if piece and (word is None or len(piece) + len(word) > _MAX_BATCH):
                out.append(diacritize(piece))
                piece = ""
            if word:
                piece = f"{piece} {word}".strip()
    return " ".join(out)


class Diacritizer:
    """Lazy GPU diacritizer wrapping Tashkeel-v4 with the notebook's interface."""

    def __init__(self, model_name: str = MODEL_NAME, token: str | None = None, device="cuda"):
        self.model_name = model_name
        self.token = token
        self.device = device
        self._model = None
        self._tokenizer = None
        self._torch = None

    def _ensure(self):
        if self._model is None:
            self._model, self._tokenizer, self._torch = _load_tashkeel(
                self.model_name, self.token, self.device
            )
        return self._model, self._tokenizer, self._torch

    def diacritize(self, text: str) -> str:
        """Diacritize one already-batched piece of text."""
        model, tokenizer, torch = self._ensure()
        return model.diacritize(
            text, tokenizer=tokenizer, device=torch.device(self.device)
        )
