"""SILMA zero-shot TTS wrapper and speech-speed normalization.

The generative part (``SilmaWorker``) is GPU/HF-gated and substitute-able; the
``even_speed`` normalization is a pure function and fully testable offline.
"""

from __future__ import annotations

import re
import warnings

from rag_workflow.audiobook.diacritize import AudiobookBackendError

SPEED = 1.0  # lower is slower
MARKS = "[\u064B-\u0652]"


def even_speed(text: str, speed: float = SPEED) -> float:
    """Cancel SILMA's per-diacritics upshift so pacing stays even.

    SILMA speeds some text up by 1.3x depending on diacritics; the notebook
    reverses that by dividing when a piece has almost no marks or very many.
    """
    marks = len(re.findall(MARKS, text))
    boosted = marks < 3 or (len(text) > 0 and marks / len(text) > 0.2)
    return speed / 1.3 if boosted else speed


class SilmaWorker:
    """One SILMA TTS worker (one GPU). The notebook runs several in parallel.

    Construction is cheap and lazy: the model only loads on the first
    ``infer`` call, so building a worker never fails offline. Pass a fake
    ``backend`` in tests to avoid importing SILMA.
    """

    def __init__(
        self,
        ref_file: str,
        ref_text: str,
        *,
        seed: int = 42,
        backend=None,
    ):
        self.ref_file = ref_file
        self.ref_text = ref_text
        self.seed = seed
        self._backend = backend
        self._loaded = False

    def _load(self):
        if self._backend is not None:
            return self._backend
        try:
            from silma_tts.api import SilmaTTS
            from silma_tts.infer import utils_infer

            # Our chunks are already short, so stop SILMA from re-splitting.
            utils_infer.chunk_text = lambda text, max_chars=120: [text.strip()]
        except ImportError as error:  # pragma: no cover - needs a GPU host
            raise AudiobookBackendError(
                "TTS needs `silma_tts` and a GPU; it is not installed here."
            ) from error
        self._backend = SilmaTTS()
        self._loaded = True
        return self._backend

    def infer(self, text: str, output_path: str) -> None:
        """Synthesize ``text`` into ``output_path`` (WAV)."""
        backend = self._load()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            backend.infer(
                ref_file=self.ref_file,
                ref_text=self.ref_text,
                gen_text=text,
                file_wave=output_path,
                seed=self.seed,
                speed=even_speed(text),
            )
