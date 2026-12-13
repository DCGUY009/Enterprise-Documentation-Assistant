"""Automatic transcription for recordings uploaded without a transcript.

Two modes, chosen by model capability (OpenAI speech-to-text, Nov 2026):

* ``whisper-1`` returns segment timestamps (``verbose_json``). Audio is cut
  into 10-minute mono MP3 chunks (~2.4 MB each, far below the 25 MB request
  limit) and segment times are offset by each chunk's start. Most precise,
  but OpenAI has deprecated the model (shutdown 2027-02-26).
* Text-only models (``gpt-transcribe`` and others) return no timestamps, so
  audio is split at silences into 6-30 s chunks, transcribed in parallel,
  and each chunk becomes one timed segment. Coarser, but it keeps working
  after whisper-1 is retired.

The result is written as WebVTT and then flows through the normal parser.
"""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from . import usage
from .domain import TranscriptSegment
from .executables import find_ffmpeg

VERBOSE_TIMESTAMP_MODELS = frozenset({"whisper-1"})
FIXED_CHUNK_SECONDS = 600
SILENCE_MIN_CHUNK = 6.0
SILENCE_TARGET_CHUNK = 14.0
SILENCE_MAX_CHUNK = 30.0
_SILENCE_RE = re.compile(r"silence_(start|end):\s*([0-9.]+)")


class TranscriptionError(RuntimeError):
    """Raised when audio could not be extracted or transcribed."""


def transcribe_recording(
    video_path: str | Path,
    output_vtt: str | Path,
    *,
    client: Any,
    model: str,
    provider: str = "openai",
    progress: Callable[[str], None] | None = None,
) -> list[TranscriptSegment]:
    ffmpeg = find_ffmpeg(shutil.which("ffmpeg"))
    if not ffmpeg:
        raise TranscriptionError("ffmpeg is required to extract the recording's audio.")
    with tempfile.TemporaryDirectory(prefix="edh-audio-") as tmp:
        workdir = Path(tmp)
        audio = workdir / "audio.mp3"
        _run(
            [
                ffmpeg, "-y", "-v", "error", "-i", str(video_path), "-vn",
                "-ac", "1", "-ar", "16000", "-b:a", "32k", str(audio),
            ],
            "extract the audio track",
        )
        duration = _audio_duration(ffmpeg, audio)
        if progress:
            progress(f"Transcribing {duration / 60:.0f} min of audio with {model}…")
        if model in VERBOSE_TIMESTAMP_MODELS:
            segments = _transcribe_timestamped(ffmpeg, audio, workdir, client, model)
        else:
            segments = _transcribe_by_silence(ffmpeg, audio, workdir, client, model, duration)
    usage.record_audio("transcription", provider, model, duration)
    segments = [item for item in segments if item.text.strip()]
    if not segments:
        raise TranscriptionError("No speech was recognized in the recording.")
    write_vtt(segments, output_vtt)
    return segments


def write_vtt(segments: list[TranscriptSegment], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = ["WEBVTT", ""]
    for segment in segments:
        lines.append(f"{_vtt_time(segment.start)} --> {_vtt_time(segment.end)}")
        lines.append(" ".join(segment.text.split()))
        lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def _transcribe_timestamped(
    ffmpeg: str, audio: Path, workdir: Path, client: Any, model: str
) -> list[TranscriptSegment]:
    listing = workdir / "chunks.csv"
    _run(
        [
            ffmpeg, "-y", "-v", "error", "-i", str(audio), "-f", "segment",
            "-segment_time", str(FIXED_CHUNK_SECONDS), "-segment_list", str(listing),
            "-segment_list_type", "csv", "-c", "copy", str(workdir / "chunk%03d.mp3"),
        ],
        "split the audio",
    )
    chunks = []
    with listing.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) >= 2:
                chunks.append((workdir / row[0], float(row[1])))

    def run(chunk: tuple[Path, float]) -> list[TranscriptSegment]:
        path, offset = chunk
        with path.open("rb") as handle:
            response = client.audio.transcriptions.create(
                model=model,
                file=handle,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )
        return [
            TranscriptSegment(
                start=round(offset + float(_field(item, "start")), 3),
                end=round(offset + float(_field(item, "end")), 3),
                text=str(_field(item, "text") or "").strip(),
            )
            for item in (_field(response, "segments") or [])
        ]

    with ThreadPoolExecutor(max_workers=3) as pool:
        return [segment for part in pool.map(run, chunks) for segment in part]


def _transcribe_by_silence(
    ffmpeg: str, audio: Path, workdir: Path, client: Any, model: str, duration: float
) -> list[TranscriptSegment]:
    detected = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(audio), "-af",
         "silencedetect=noise=-35dB:d=0.35", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900,
    )
    windows = plan_silence_chunks(_silence_midpoints(detected.stderr or ""), duration)

    def run(item: tuple[int, tuple[float, float]]) -> TranscriptSegment:
        index, (start, end) = item
        path = workdir / f"part{index:05d}.mp3"
        _run(
            [ffmpeg, "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
             "-i", str(audio), "-c", "copy", str(path)],
            "cut an audio chunk",
        )
        with path.open("rb") as handle:
            response = client.audio.transcriptions.create(
                model=model, file=handle, response_format="json"
            )
        text = str(_field(response, "text") or "").strip()
        return TranscriptSegment(start=round(start, 3), end=round(end, 3), text=text)

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(run, enumerate(windows)))


def plan_silence_chunks(
    cut_points: list[float], duration: float
) -> list[tuple[float, float]]:
    """Group audio into 6-30 s windows that end at pauses where possible."""

    windows: list[tuple[float, float]] = []
    start = 0.0
    candidates = sorted(point for point in cut_points if 0 < point < duration)
    index = 0
    while start < duration - 0.5:
        hard_end = min(duration, start + SILENCE_MAX_CHUNK)
        cut = None
        while index < len(candidates) and candidates[index] <= hard_end:
            point = candidates[index]
            index += 1
            length = point - start
            if length < SILENCE_MIN_CHUNK:
                continue
            cut = point
            if length >= SILENCE_TARGET_CHUNK:
                break
        end = cut if cut is not None else hard_end
        windows.append((start, end))
        start = end
    return windows


def _silence_midpoints(stderr: str) -> list[float]:
    points: list[float] = []
    pending: float | None = None
    for kind, value in _SILENCE_RE.findall(stderr):
        if kind == "start":
            pending = float(value)
        elif pending is not None:
            points.append((pending + float(value)) / 2)
            pending = None
    return points


def _audio_duration(ffmpeg: str, audio: Path) -> float:
    banner = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(audio)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    ).stderr or ""
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", banner)
    if not match:
        raise TranscriptionError("The recording has no readable audio track.")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _run(command: list[str], action: str) -> None:
    completed = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800
    )
    if completed.returncode != 0:
        raise TranscriptionError(
            f"ffmpeg could not {action}: {(completed.stderr or '').strip()[-600:]}"
        )


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _vtt_time(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
