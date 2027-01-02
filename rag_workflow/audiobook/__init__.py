"""Arabic audiobook generator ported from the SILMA TTS notebook.

This ports the notebook pipeline — Tashkeel-v4 diacritization, Arabic-aware
chunking, SILMA zero-shot TTS and resumable ffmpeg export — into a library that
runs offline where possible. The heavy generative parts (the GPU diacritizer and
SILMA) need a GPU and a Hugging Face token (``HF_TOKEN`` in the environment) and
are substitute-able, so the whole pipeline is testable with fakes.

Stages (all offline-testable):
    sources.load_text_source() -> vocalize() -> chunk_arabic() -> even_speed()
    -> produce_segments() [resumable] -> export_audiobook_hours() [ffmpeg]
"""

from rag_workflow.audiobook.chunker import DEFAULT_MAX_CHARS, chunk_arabic
from rag_workflow.audiobook.diacritize import (
    AudiobookBackendError,
    Diacritizer,
    MODEL_NAME,
    vocalize,
)
from rag_workflow.audiobook.ffmpeg import (
    FFmpegError,
    export_hour,
    find_ffmpeg,
    normalize_loudness,
)
from rag_workflow.audiobook.generate import Backend, generate_audiobook, hf_token
from rag_workflow.audiobook.pipeline import (
    RESUME_NAME,
    Progress,
    export_audiobook_hours,
    load_progress,
    produce_segments,
    save_progress,
    segment_path,
)
from rag_workflow.audiobook.sources import load_text_source, shamela_paragraphs
from rag_workflow.audiobook.tts import SilmaWorker, even_speed

__all__ = [
    "AudiobookBackendError",
    "Backend",
    "DEFAULT_MAX_CHARS",
    "Diacritizer",
    "FFmpegError",
    "MODEL_NAME",
    "Progress",
    "RESUME_NAME",
    "SilmaWorker",
    "chunk_arabic",
    "even_speed",
    "export_audiobook_hours",
    "export_hour",
    "find_ffmpeg",
    "generate_audiobook",
    "hf_token",
    "load_progress",
    "load_text_source",
    "normalize_loudness",
    "produce_segments",
    "save_progress",
    "segment_path",
    "shamela_paragraphs",
    "vocalize",
]
