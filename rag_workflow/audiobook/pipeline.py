"""Resumable audiobook generation pipeline: produce segments, then export hours.

This is the orchestration layer ported from the notebook. It is fully
offline-testable: ``worker``, ``duration_of`` and the ffmpeg executor are all
injectable, so tests exercise resume/progress/hour-batching logic without a GPU,
SILMA or even real audio.

Flow:
    produce_segments() -> part_WAVs   (worker by worker, resumable)
    export_audiobook_hours()         (group by 60 minutes, rewrite progress)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from rag_workflow.audiobook.ffmpeg import HOUR, export_hour
from rag_workflow.audiobook.tts import SilmaWorker

RESUME_NAME = "progress.json"
RESUME_FILENAME = RESUME_NAME  # alias used by generate.py


@dataclass
class Progress:
    """Where a resumed run left off: next chunk index and next hour number."""

    next: int = 0
    hour: int = 1

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Progress":
        return cls(next=int(data.get("next", 0)), hour=int(data.get("hour", 1)))


def segment_path(segment_dir: Path, index: int) -> Path:
    return segment_dir / f"part_{index:05d}.wav"


def load_progress(path: str | Path) -> Progress:
    """Read a resume file, defaulting to a fresh start when absent or empty."""
    path = Path(path)
    if not path.is_file():
        return Progress()
    try:
        with open(path, encoding="utf-8") as handle:
            return Progress.from_dict(json.load(handle))
    except (ValueError, json.JSONDecodeError):
        return Progress()


def save_progress(path: str | Path, progress: Progress) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(asdict(progress), handle)


def produce_segments(
    chunks: list[str],
    *,
    worker: SilmaWorker,
    segment_dir: str | Path,
    start: int = 0,
    deadline: float | None = None,
) -> tuple[list[int], bool]:
    """Synthesize a WAV per chunk, resuming any already-done segments.

    ``worker.infer(text, path)`` writes each WAV. Returns
    ``(completed_indices, finished_all)``. Segments whose file already exists
    are reused (resume); a ``deadline`` (epoch seconds) stops the run early and
    leaves the rest for a later resume.
    """
    segment_dir = Path(segment_dir)
    segment_dir.mkdir(parents=True, exist_ok=True)
    completed: list[int] = []
    finished = True
    for index in range(start, len(chunks)):
        if deadline is not None and time.time() > deadline:
            finished = False
            break
        destination = segment_path(segment_dir, index)
        if destination.is_file():  # resume: already produced
            completed.append(index)
            continue
        worker.infer(chunks[index], str(destination))
        completed.append(index)
    else:
        finished = True
    return completed, finished


def export_audiobook_hours(
    completed_indices: list[int],
    *,
    progress: Progress,
    segment_dir: str | Path,
    output_dir: str | Path,
    duration_of: Callable[[int], float],
    ffmpeg: str | None = None,
    executor: Callable[[list[str], None], Any] | None = None,
    hour_seconds: float = HOUR,
) -> list[Path]:
    """Group done segments into ~hour-long MP3s and advance the resume state.

    ``duration_of(index) -> seconds`` is injected so tests need no audio files.
    Iterates the given (sorted) ``completed_indices``, accumulates until the
    hour budget, exports via ``export_hour``, and updates ``progress`` in place.
    Returns the list of MP3 paths produced this run.
    """
    segment_dir = Path(segment_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    produced: list[Path] = []
    pending: list[int] = []
    seconds = 0.0

    for index in completed_indices:
        pending.append(index)
        seconds += duration_of(index)
        if seconds >= hour_seconds:
            produced.append(
                _export_one(pending, progress, segment_dir, output_dir, ffmpeg, executor)
            )
            pending, seconds = [], 0.0

    if pending:  # the last, shorter part
        produced.append(
            _export_one(pending, progress, segment_dir, output_dir, ffmpeg, executor)
        )
    return produced


def _export_one(
    pending: list[int],
    progress: Progress,
    segment_dir: Path,
    output_dir: Path,
    ffmpeg: str | None,
    executor,
) -> Path:
    output = output_dir / f"audiobook_hour_{progress.hour:02d}.mp3"
    export_hour(
        pending,
        segment_dir,
        output,
        ffmpeg=ffmpeg,
        executor=executor,
    )
    progress.next = pending[-1] + 1
    progress.hour += 1
    for index in pending:  # discard consumed segments
        segment_path(segment_dir, index).unlink(missing_ok=True)
    return output
