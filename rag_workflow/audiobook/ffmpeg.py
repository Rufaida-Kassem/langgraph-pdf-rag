"""ffmpeg helpers: loudness normalization and per-hour MP3 export.

``find_ffmpeg``/``export_hour``/``normalize_loudness`` are thin wrappers so the
pipeline can be tested offline by injecting a fake ``run``-style executor.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable

HOUR = 3600
DEFAULT_FILTER = "volume=3.2,alimiter=limit=0.95:level=disabled"


class FFmpegError(RuntimeError):
    """Raised when ffmpeg is missing or fails."""


def find_ffmpeg() -> str | None:
    """Locate the ffmpeg executable, or None if unavailable."""
    candidate = shutil.which("ffmpeg") or os.environ.get("FFMPEG")
    return candidate or None


def _require_ffmpeg(ffmpeg: str | None) -> str:
    command = ffmpeg or find_ffmpeg()
    if not command:
        raise FFmpegError(
            "ffmpeg was not found. Install it and add it to PATH (or set FFMPEG)."
        )
    return command


def run_command(
    argv: list[str],
    *,
    executor: Callable[[list[str]], subprocess.CompletedProcess] | None = None,
) -> None:
    """Run ``argv`` via the injected executor (default: subprocess.run)."""
    exec_ = executor or (lambda args: subprocess.run(args, check=True))
    try:
        return_code = exec_(argv)
        if isinstance(return_code, subprocess.CompletedProcess) and return_code.returncode != 0:
            raise FFmpegError(f"ffmpeg exited with code {return_code.returncode}")
    except FileNotFoundError as error:
        raise FFmpegError("ffmpeg was not found on PATH.") from error


def normalize_loudness(
    input_path: str | Path,
    output_path: str | Path,
    *,
    ffmpeg: str | None = None,
    executor: Callable[[list[str]], subprocess.CompletedProcess] | None = None,
    target: str = "I=-16:TP=-1.5:LRA=11",
    sample_rate: int = 24000,
) -> None:
    """Loudness-normalize an audio file to a consistent listening level."""
    command = _require_ffmpeg(ffmpeg)
    run_command(
        [
            command,
            "-y",
            "-v",
            "warning",
            "-i",
            str(input_path),
            "-af",
            f"loudnorm={target}",
            "-ar",
            str(sample_rate),
            str(output_path),
        ],
        executor=executor,
    )


def export_hour(
    chunk_indices: list[int],
    segment_dir: str | Path,
    output_mp3: str | Path,
    *,
    ffmpeg: str | None = None,
    executor: Callable[[list[str]], subprocess.CompletedProcess] | None = None,
    bitrate: str = "96k",
    af: str = DEFAULT_FILTER,
) -> None:
    """Concatenate the given segment WAVs into one MP3 (an audiobook hour)."""
    segment_dir = Path(segment_dir)
    command = _require_ffmpeg(ffmpeg)
    list_file = segment_dir / "list.txt"
    with open(list_file, "w", encoding="utf-8") as handle:
        for index in chunk_indices:
            handle.write(f"file '{segment_dir / f'part_{index:05d}.wav'}'\n")
    Path(output_mp3).parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            command,
            "-y",
            "-v",
            "warning",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-af",
            af,
            "-b:a",
            bitrate,
            str(output_mp3),
        ],
        executor=executor,
    )
