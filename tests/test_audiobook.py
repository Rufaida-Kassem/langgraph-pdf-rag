"""Offline tests for the Arabic audiobook pipeline (chunk, vocalize, tts, resume)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_workflow.audiobook import (
    Progress,
    chunk_arabic,
    even_speed,
    export_audiobook_hours,
    export_hour,
    load_progress,
    load_text_source,
    normalize_loudness,
    produce_segments,
    save_progress,
    segment_path,
    vocalize,
)
from rag_workflow.audiobook.ffmpeg import FFmpegError


# --- Arabic-aware chunking ---


def test_chunk_arabic_splits_and_preserves_text():
    text = "الجملة الأولى هنا. والجملة الثانية أيضاً."
    chunks = chunk_arabic(text, max_chars=80)
    assert chunks
    # Whitespace collapsed but words all present and in order.
    flat = " ".join("\n".join(chunks).split())
    assert "الجملة الأولى" in flat and "الجملة الثانية" in flat
    for chunk in chunks:
        assert any(ch.isalpha() for ch in chunk)


def test_chunk_arabic_respects_max_chars():
    text = "هذه الجملة طويلة جداً جداً جداً وتحتاج إلى التقسيم إلى أجزاء أصغر مما سبق."
    for chunk in chunk_arabic(text, max_chars=20):
        assert len(chunk) <= 20 or not any(c.isspace() for c in chunk)


def test_chunk_arabic_empty_or_nonalpha():
    assert chunk_arabic("") == []
    assert chunk_arabic("... ،؛?!") == []


# --- even_speed normalization ---


def test_even_speed_reduces_when_few_marks():
    assert even_speed("hello world") == 1.0 / 1.3
    assert even_speed("لا يوجد حركات هنا") == 1.0 / 1.3


def test_even_speed_keeps_base_for_moderate_marks():
    # marks >= 3 but ratio <= 0.2 -> base speed (not boosted).
    text = "\u0627" * 100 + "\u064e\u064b\u0651"
    assert even_speed(text) == 1.0


def test_even_speed_reduces_when_many_marks():
    text = "".join("ط\u064E" for _ in range(20))  # heavy diacritics
    assert even_speed(text) == 1.0 / 1.3


# --- vocalize (batched diacritization) ---


def test_vocalize_calls_diacritizer_in_batches():
    calls: list[str] = []

    def fake_diacritize(piece: str):
        calls.append(piece)
        return piece

    text = "كلمة أولى ثم كلمة ثانية وأخيرة"
    vocalize(text, fake_diacritize)
    assert calls
    assert " ".join(calls) == rejoin(text)


def rejoin(text: str) -> str:
    return " ".join(text.split())


def test_vocalize_keeps_prevoiced_verses_intact():
    def fake_diacritize(piece: str):
        return "[DIAC:" + piece + "]"

    # Explicit marks (U+0650 kasra) inside ornate parentheses (U+FD3F/U+FD3E).
    verse = "\uFD3F\u0628\u0650\u0633\u0652\u0645\u0650\uFD3E"
    out = vocalize(f"\u0642\u0628\u0644 {verse} \u0628\u0639\u062f", fake_diacritize)
    # The verse passes through verbatim (already voweled), never wrapped/touched.
    assert verse in out
    assert "[DIAC:" + verse not in out


# --- resume / progress ---


def test_progress_round_trip(tmp_path):
    path = tmp_path / "progress.json"
    save_progress(path, Progress(next=12, hour=3))
    assert load_progress(path) == Progress(next=12, hour=3)


def test_load_progress_missing_or_empty(tmp_path):
    assert load_progress(tmp_path / "nope.json") == Progress()
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert load_progress(broken) == Progress()


class RecordingWorker:
    """Fake worker writing a tiny file per call (resume-safe)."""

    def __init__(self):
        self.calls: list[str] = []
        self.infer = self._infer

    def _infer(self, text: str, output_path: str):
        self.calls.append(text)
        Path(output_path).write_bytes(b"PCM")


def test_produce_segments_writes_all_and_resumes(tmp_path):
    worker = RecordingWorker()
    chunks = ["أ", "ب", "ج", "د"]
    completed, finished = produce_segments(
        chunks, worker=worker, segment_dir=tmp_path / "seg"
    )
    assert finished is True
    assert completed == [0, 1, 2, 3]
    assert len(worker.calls) == len(chunks)
    assert (tmp_path / "seg" / "part_00000.wav").is_file()

    # Resume: existing segments are reused, no re-calls.
    worker2 = RecordingWorker()
    completed2, finished2 = produce_segments(
        chunks, worker=worker2, segment_dir=tmp_path / "seg", start=0
    )
    assert worker2.calls == []
    assert completed2 == [0, 1, 2, 3]
    assert finished2 is True


def test_produce_segments_stops_at_deadline(tmp_path):
    import time

    worker = RecordingWorker()
    completed, finished = produce_segments(
        ["أ", "ب", "ج"],
        worker=worker,
        segment_dir=tmp_path / "seg",
        deadline=time.time() - 1,  # already expired
    )
    assert completed == []
    assert finished is False


# --- ffmpeg helpers (executor-injected) ---


class FakeExecutor:
    """Records argv; pretends success."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]):
        self.calls.append(argv)
        return __import__("subprocess").CompletedProcess(argv, 0)


def test_export_hour_concats_segments(tmp_path):
    executor = FakeExecutor()
    seg = tmp_path / "seg"
    seg.mkdir()
    (seg / "part_00000.wav").write_bytes(b"a")
    (seg / "part_00001.wav").write_bytes(b"b")
    out = tmp_path / "hour01.mp3"
    export_hour([0, 1], seg, out, ffmpeg="ffmpeg", executor=executor)
    assert executor.calls
    argv = executor.calls[0]
    assert "-f" in argv and "concat" in argv
    # The concat list references both segment files.
    list_text = (seg / "list.txt").read_text(encoding="utf-8")
    assert "part_00000.wav" in list_text and "part_00001.wav" in list_text
    assert out.parent == tmp_path


def test_normalize_loudness_uses_loudnorm(tmp_path):
    executor = FakeExecutor()
    src = tmp_path / "in.wav"
    dst = tmp_path / "out.wav"
    src.write_bytes(b"pcm")
    normalize_loudness(src, dst, ffmpeg="ffmpeg", executor=executor)
    argv = executor.calls[0]
    assert any("loudnorm" in token for token in argv)


def test_ffmpeg_missing_propagates_as_error(tmp_path):
    class FailingExecutor:
        def __call__(self, argv):
            raise FileNotFoundError("ffmpeg")

    with pytest.raises(FFmpegError):
        export_hour([0], tmp_path, tmp_path / "out.mp3", executor=FailingExecutor())


# --- export_audiobook_hours ---


def test_export_hours_groups_by_duration(tmp_path):
    executor = FakeExecutor()
    seg = tmp_path / "seg"
    seg.mkdir()
    for i in range(4):
        (segment_path(seg, i)).write_bytes(b"pcm")

    progress = Progress(next=0, hour=1)
    produced = export_audiobook_hours(
        [0, 1, 2, 3],
        progress=progress,
        segment_dir=seg,
        output_dir=tmp_path / "out",
        duration_of=lambda index: 900.0,  # 4 * 900 = 3600 -> one hour
        ffmpeg="ffmpeg",
        executor=executor,
    )
    assert [p.name for p in produced] == ["audiobook_hour_01.mp3"]
    assert progress.next == 4
    assert progress.hour == 2
    # Consumed segments were deleted.
    assert not (seg / "part_00000.wav").exists()


def test_export_hours_splits_into_multiple_hours(tmp_path):
    executor = FakeExecutor()
    seg = tmp_path / "seg"
    seg.mkdir()
    for i in range(4):
        (segment_path(seg, i)).write_bytes(b"pcm")

    progress = Progress(next=0, hour=1)
    produced = export_audiobook_hours(
        [0, 1, 2, 3],
        progress=progress,
        segment_dir=seg,
        output_dir=tmp_path / "out",
        duration_of=lambda index: 1800.0,  # 2 per hour -> 2 hours
        ffmpeg="ffmpeg",
        executor=executor,
    )
    assert [p.name for p in produced] == [
        "audiobook_hour_01.mp3",
        "audiobook_hour_02.mp3",
    ]


# --- load_text_source ---


def test_load_plain_text(tmp_path):
    f = tmp_path / "book.txt"
    f.write_text("سطر أول\nسطر ثاني", encoding="utf-8")
    assert load_text_source(f) == "سطر أول\nسطر ثاني"


# --- generate_audiobook orchestration (all fakes) ---


def _fake_backend():
    from rag_workflow.audiobook import Backend

    class FakeDiacritizer:
        def diacritize(self, text: str) -> str:
            return text  # already-voweled passthrough

    class FakeWorker:
        def infer(self, text: str, output_path: str):
            Path(output_path).write_bytes(b"PCM")

    return Backend(diacritizer=FakeDiacritizer(), worker=FakeWorker())


def test_generate_audiobook_runs_end_to_end_with_fakes(tmp_path):
    from rag_workflow.audiobook.generate import generate_audiobook

    class FakeExecutor:
        calls = 0

        def __call__(self, argv):
            self.calls += 1
            return __import__("subprocess").CompletedProcess(argv, 0)

    executor = FakeExecutor()
    mp3s, chunk_count = generate_audiobook(
        "السلام عليكم هذه جملة أولى. وهذه جملة ثانية وما بعدها.",
        tmp_path / "out",
        ref_file="ref.wav",
        voice_text="نص مرجعي",
        backend=_fake_backend(),
        executor=executor,
        ffmpeg="ffmpeg",
        duration_of=lambda index: 2000.0,  # 2 chunks -> over one hour
        hour_seconds=3600.0,
    )
    assert chunk_count >= 1
    assert mp3s and executor.calls >= 1


def test_load_json_paragraph_list(tmp_path):
    f = tmp_path / "book.json"
    f.write_text(json.dumps(["ف1", "ف2", "ف3"], ensure_ascii=False), encoding="utf-8")
    assert load_text_source(f) == "ف1 ف2 ف3"
