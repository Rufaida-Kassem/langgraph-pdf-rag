"""High-level, single-call audiobook generation for CLI and Streamlit.

This composes the notebook stages (diacritize -> chunk -> synthesize -> export)
for callers that have a real backend. Every heavy/generative or file-reading
step is injectable so the orchestrator itself is offline-testable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rag_workflow.audiobook.chunker import DEFAULT_MAX_CHARS, chunk_arabic
from rag_workflow.audiobook.diacritize import Diacritizer, vocalize
from rag_workflow.audiobook.pipeline import (
    Progress,
    export_audiobook_hours,
    load_progress,
    save_progress,
)
from rag_workflow.audiobook.tts import SilmaWorker

RESUME_FILENAME = "progress.json"


def hf_token() -> str | None:
    """The Hugging Face access token from the environment (never logged)."""
    return os.environ.get("HF_TOKEN") or None


@dataclass
class Backend:
    """Real GPU backend for the audiobook: diacritizer + SILMA voice."""

    diacritizer: Diacritizer
    worker: SilmaWorker


def _make_real_backend(ref_file: str, voice_text: str) -> Backend:
    """Build the real Tashkeel + SILMA backend (GPU + HF token required)."""
    return Backend(
        diacritizer=Diacritizer(token=hf_token()),
        worker=SilmaWorker(ref_file=ref_file, ref_text=voice_text),
    )


def _paragraphs(text: str):
    """Split a flat string into paragraph-sized pieces for diacritization."""
    return [text] if not text.split("\n") else [
        part.strip() for part in text.split("\n") if part.strip()
    ]


def generate_audiobook(
    text: str,
    output_dir: str | Path,
    *,
    ref_file: str,
    voice_text: str,
    backend=None,
    produce=None,
    duration_of: Callable[[int], float] | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    hour_seconds: float = 3600.0,
    ffmpeg: str | None = None,
    executor=None,
) -> tuple[list[Path], int]:
    """Turn Arabic ``text`` into resumable MP3 hours.

    Accepts a pre-built ``backend`` and injectable ``produce`` (segment
    synthesizer) for tests; otherwise builds the real GPU backend, which raises
    ``AudiobookBackendError`` without a GPU/HF setup. ``duration_of(index)``
    returns a segment's length in seconds; where omitted it is read from the
    real audio via soundfile. Returns ``(mp3_paths, chunk_count)``.
    """

    from rag_workflow.audiobook.ffmpeg import find_ffmpeg

    backend = backend or _make_real_backend(ref_file, voice_text)

    # Diacritize, then Arabic-aware chunk.
    vocalized = " ".join(
        vocalize(paragraph, backend.diacritizer.diacritize)
        for paragraph in _paragraphs(text)
    )
    chunks = chunk_arabic(vocalized, max_chars=max_chars)
    if not chunks:
        raise ValueError("No speakable Arabic text found to synthesize.")

    output_dir = Path(output_dir)
    segment_dir = output_dir / "segments"
    progress: Progress = load_progress(output_dir / RESUME_FILENAME)

    if produce is None:
        produce = lambda w, seg, start, deadline: _default_produce(w, seg, start, chunks)

    completed, finished = produce(backend.worker, segment_dir, progress.next, None)
    if not duration_of:
        duration_of = _make_duration_of(segment_dir)

    produced = export_audiobook_hours(
        completed,
        progress=progress,
        segment_dir=segment_dir,
        output_dir=output_dir,
        duration_of=duration_of,
        ffmpeg=ffmpeg or find_ffmpeg(),
        executor=executor,
        hour_seconds=hour_seconds,
    )
    if not finished:
        save_progress(output_dir / RESUME_FILENAME, progress)
    return produced, len(chunks)


def _default_produce(worker, segment_dir, start, chunks):
    """Real segment synthesis via the notebook signature (used when not injected)."""
    from rag_workflow.audiobook.pipeline import produce_segments

    return produce_segments(chunks, worker=worker, segment_dir=segment_dir, start=start)


def _make_duration_of(segment_dir: Path) -> Callable[[int], float]:
    """Measure a real segment WAV's duration with soundfile (network-free)."""
    import soundfile as sf

    def duration_of(index: int) -> float:
        data, samplerate = sf.read(str(segment_dir / f"part_{index:05d}.wav"))
        return len(data) / samplerate

    return duration_of
