from __future__ import annotations

import math
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

from .executables import find_ffmpeg

if TYPE_CHECKING:
    from .frame_crop import CropRegion


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_TIMESTAMP_RE = re.compile(rf"\bpts_time\s*[:=]\s*({_NUMBER})")
_SCENE_SCORE_RE = re.compile(rf"\blavfi\.scene_score\s*[:=]\s*({_NUMBER})")
_DURATION_RE = re.compile(
    r"\bDuration:\s*(\d+):(\d+):([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class VisualChange:
    """A visually distinct moment found by FFmpeg's scene-change detector."""

    timestamp: float
    score: float
    capture_timestamp: float | None = None
    source: str = "scene_change"

    def as_dict(self) -> dict[str, float | str]:
        return {
            "timestamp": self.timestamp,
            "score": self.score,
            "capture_timestamp": (
                self.capture_timestamp
                if self.capture_timestamp is not None
                else self.timestamp
            ),
            "source": self.source,
        }


@dataclass(frozen=True)
class VisualCoverageDiagnostics:
    """Useful, bounded diagnostics for logs and analysis progress messages."""

    ffmpeg_path: str
    duration_seconds: float | None
    sample_interval_seconds: float
    scene_threshold: float
    minimum_spacing_seconds: float
    raw_change_count: int
    spaced_change_count: int
    returned_change_count: int
    elapsed_seconds: float
    stderr_tail: str

    def as_dict(self) -> dict[str, object]:
        return {
            "ffmpeg_path": self.ffmpeg_path,
            "duration_seconds": self.duration_seconds,
            "sample_interval_seconds": self.sample_interval_seconds,
            "scene_threshold": self.scene_threshold,
            "minimum_spacing_seconds": self.minimum_spacing_seconds,
            "raw_change_count": self.raw_change_count,
            "spaced_change_count": self.spaced_change_count,
            "returned_change_count": self.returned_change_count,
            "elapsed_seconds": self.elapsed_seconds,
            "stderr_tail": self.stderr_tail,
        }


@dataclass(frozen=True)
class VisualCoverageResult:
    changes: tuple[VisualChange, ...]
    diagnostics: VisualCoverageDiagnostics


@dataclass(frozen=True)
class ScreenshotMoment:
    """A merge-friendly screenshot timestamp and its provenance."""

    timestamp: float
    source: str
    score: float | None = None


class VisualCoverageError(RuntimeError):
    """Raised when FFmpeg could not complete reliable visual-change detection."""


def detect_visual_changes(
    video_path: str | Path,
    *,
    sample_interval_seconds: float = 2.0,
    scene_threshold: float = 0.035,
    minimum_spacing_seconds: float = 8.0,
    max_points: int = 80,
    detection_width: int = 320,
    capture_settle_seconds: float = 1.0,
    timeout_seconds: float = 900.0,
    crop: "CropRegion | None" = None,
) -> VisualCoverageResult:
    """Detect distinct screens without writing intermediate frame files.

    The video is sampled and downscaled inside FFmpeg, scene scores are printed to
    stderr by the metadata filter, and the encoded output is sent to FFmpeg's null
    muxer. Nearby changes are reduced with deterministic non-maximum suppression;
    if the remaining set is still large, it is capped evenly across the timeline.

    ``scene_threshold`` is intentionally lower than film-cut defaults because
    desktop recordings often change only part of the screen. Callers can merge the
    returned changes with transcript-derived proposals using
    :func:`merge_screenshot_moments`.
    """

    video = Path(video_path)
    if not video.exists():
        raise FileNotFoundError(f"Video file does not exist: {video}")
    if not video.is_file():
        raise ValueError(f"Video path is not a file: {video}")

    _validate_detection_options(
        sample_interval_seconds=sample_interval_seconds,
        scene_threshold=scene_threshold,
        minimum_spacing_seconds=minimum_spacing_seconds,
        max_points=max_points,
        detection_width=detection_width,
        capture_settle_seconds=capture_settle_seconds,
        timeout_seconds=timeout_seconds,
    )

    ffmpeg = find_ffmpeg(shutil.which("ffmpeg"))
    if not ffmpeg:
        raise VisualCoverageError(
            "ffmpeg is not installed or is not available on PATH; visual coverage "
            "detection could not run."
        )

    # Quotes here are part of the FFmpeg filter graph, not shell quoting. The
    # process is invoked without a shell, which is portable to Windows Server.
    # Cropping to the shared screen first means participant-tile activity and
    # name labels can no longer register as screen changes.
    filter_graph = (
        (f"{crop.ffmpeg_filter()}," if crop is not None else "")
        + f"fps=1/{sample_interval_seconds:.6f},"
        f"scale={detection_width}:-2:flags=fast_bilinear,"
        f"select='gt(scene,{scene_threshold:.6f})',"
        "metadata=mode=print"
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "info",
        "-i",
        str(video),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        filter_graph,
        "-f",
        "null",
        "-",
    ]

    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.monotonic() - started
        stderr = _coerce_process_text(exc.stderr)
        raise VisualCoverageError(
            "ffmpeg visual-change detection timed out after "
            f"{elapsed:.1f} seconds. FFmpeg diagnostics: {_stderr_tail(stderr)}"
        ) from exc
    except OSError as exc:
        raise VisualCoverageError(
            f"ffmpeg visual-change detection could not start: {exc}"
        ) from exc

    elapsed = time.monotonic() - started
    stderr = completed.stderr or ""
    tail = _stderr_tail(stderr)
    if completed.returncode != 0:
        raise VisualCoverageError(
            f"ffmpeg visual-change detection failed with exit code "
            f"{completed.returncode}. FFmpeg diagnostics: {tail}"
        )

    raw_changes = parse_scene_metadata(stderr)
    if "lavfi.scene_score" in stderr and not raw_changes:
        raise VisualCoverageError(
            "ffmpeg emitted scene scores, but their timestamps could not be parsed. "
            f"FFmpeg diagnostics: {tail}"
        )

    spaced = select_spaced_changes(raw_changes, minimum_spacing_seconds)
    capped = cap_changes_across_timeline(spaced, max_points)
    selected = assign_stable_capture_timestamps(
        capped,
        duration_seconds=parse_ffmpeg_duration(stderr),
        settle_seconds=capture_settle_seconds,
    )
    diagnostics = VisualCoverageDiagnostics(
        ffmpeg_path=str(ffmpeg),
        duration_seconds=parse_ffmpeg_duration(stderr),
        sample_interval_seconds=float(sample_interval_seconds),
        scene_threshold=float(scene_threshold),
        minimum_spacing_seconds=float(minimum_spacing_seconds),
        raw_change_count=len(raw_changes),
        spaced_change_count=len(spaced),
        returned_change_count=len(selected),
        elapsed_seconds=round(elapsed, 3),
        stderr_tail=tail,
    )
    return VisualCoverageResult(changes=selected, diagnostics=diagnostics)


def parse_scene_metadata(stderr: str) -> tuple[VisualChange, ...]:
    """Parse FFmpeg ``metadata=mode=print`` output.

    FFmpeg 7-9 prints a frame/``pts_time`` line followed by a
    ``lavfi.scene_score`` line. Pairing is deliberately line-oriented so unrelated
    progress timestamps cannot be mistaken for scene timestamps.
    """

    pending_timestamp: float | None = None
    changes: list[VisualChange] = []
    for line in stderr.splitlines():
        timestamp_match = _TIMESTAMP_RE.search(line)
        if timestamp_match and ("Parsed_metadata" in line or "frame:" in line):
            timestamp = _safe_finite_float(timestamp_match.group(1))
            pending_timestamp = timestamp if timestamp is not None and timestamp >= 0 else None

        score_match = _SCENE_SCORE_RE.search(line)
        if score_match and pending_timestamp is not None:
            score = _safe_finite_float(score_match.group(1))
            if score is not None and score >= 0:
                changes.append(
                    VisualChange(
                        timestamp=round(pending_timestamp, 3),
                        score=round(min(score, 1.0), 6),
                    )
                )
            pending_timestamp = None

    # Defensively deduplicate timestamps if FFmpeg repeats a metadata line. The
    # strongest score wins and output order is always chronological.
    by_timestamp: dict[float, VisualChange] = {}
    for change in changes:
        previous = by_timestamp.get(change.timestamp)
        if previous is None or change.score > previous.score:
            by_timestamp[change.timestamp] = change
    return tuple(by_timestamp[timestamp] for timestamp in sorted(by_timestamp))


def parse_ffmpeg_duration(stderr: str) -> float | None:
    match = _DURATION_RE.search(stderr)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    return round(duration, 3) if math.isfinite(duration) else None


def select_spaced_changes(
    changes: Sequence[VisualChange], minimum_spacing_seconds: float
) -> tuple[VisualChange, ...]:
    """Keep the strongest change in each overlapping time neighbourhood."""

    if minimum_spacing_seconds < 0:
        raise ValueError("minimum_spacing_seconds must be zero or greater")

    # Score-first non-maximum suppression retains a strong UI transition rather
    # than whichever nearby event FFmpeg happened to print first.
    ranked = sorted(changes, key=lambda item: (-item.score, item.timestamp))
    kept: list[VisualChange] = []
    for candidate in ranked:
        if not math.isfinite(candidate.timestamp) or candidate.timestamp < 0:
            continue
        if all(
            abs(candidate.timestamp - existing.timestamp) >= minimum_spacing_seconds
            for existing in kept
        ):
            kept.append(candidate)
    return tuple(sorted(kept, key=lambda item: item.timestamp))


def cap_changes_across_timeline(
    changes: Sequence[VisualChange], max_points: int
) -> tuple[VisualChange, ...]:
    """Apply a deterministic cap while retaining chronological coverage."""

    if max_points < 1:
        raise ValueError("max_points must be at least 1")
    ordered = tuple(sorted(changes, key=lambda item: item.timestamp))
    if len(ordered) <= max_points:
        return ordered
    if max_points == 1:
        return (max(ordered, key=lambda item: (item.score, -item.timestamp)),)

    # Even ordinal sampling preserves the beginning, middle and end of long
    # sessions. Spacing has already retained the locally strongest transitions.
    indexes = {
        round(index * (len(ordered) - 1) / (max_points - 1))
        for index in range(max_points)
    }
    return tuple(ordered[index] for index in sorted(indexes))


def assign_stable_capture_timestamps(
    changes: Sequence[VisualChange],
    *,
    duration_seconds: float | None = None,
    settle_seconds: float = 1.0,
    guard_before_next_seconds: float = 0.25,
) -> tuple[VisualChange, ...]:
    """Choose a stable frame after each cut and before the next distinct cut.

    ``timestamp`` remains the observed transition for audit/debugging, while
    ``capture_timestamp`` is the point callers should pass to ``extract_frame``.
    """

    if not math.isfinite(settle_seconds) or settle_seconds < 0:
        raise ValueError("settle_seconds must be zero or greater")
    if not math.isfinite(guard_before_next_seconds) or guard_before_next_seconds < 0:
        raise ValueError("guard_before_next_seconds must be zero or greater")

    ordered = tuple(sorted(changes, key=lambda item: item.timestamp))
    stabilized: list[VisualChange] = []
    for index, change in enumerate(ordered):
        capture = change.timestamp + settle_seconds
        if index + 1 < len(ordered):
            next_transition = ordered[index + 1].timestamp
            latest_before_next = next_transition - guard_before_next_seconds
            if latest_before_next >= change.timestamp:
                capture = min(capture, latest_before_next)
        if duration_seconds is not None and math.isfinite(duration_seconds):
            capture = min(capture, max(change.timestamp, duration_seconds - 0.05))
        capture = max(change.timestamp, capture)
        stabilized.append(
            VisualChange(
                timestamp=change.timestamp,
                score=change.score,
                capture_timestamp=round(capture, 3),
                source=change.source,
            )
        )
    return tuple(stabilized)


def merge_screenshot_moments(
    transcript_timestamps: Iterable[float],
    visual_changes: Iterable[VisualChange],
    *,
    minimum_spacing_seconds: float = 8.0,
    max_points: int = 80,
) -> tuple[ScreenshotMoment, ...]:
    """Merge transcript proposals with visual changes, preserving provenance.

    Transcript moments have priority because they carry semantic intent. Visual
    changes then fill distinct gaps in strongest-score order. The returned result
    is chronological and deterministically capped.
    """

    if minimum_spacing_seconds < 0:
        raise ValueError("minimum_spacing_seconds must be zero or greater")
    if max_points < 1:
        raise ValueError("max_points must be at least 1")

    transcript = sorted(
        {
            round(float(timestamp), 3)
            for timestamp in transcript_timestamps
            if _is_nonnegative_finite_number(timestamp)
        }
    )
    moments: list[ScreenshotMoment] = []
    for timestamp in transcript:
        # Semantically grounded proposals are never removed just because actions
        # happened close together: a failed command and its fix may be seconds
        # apart and both matter to the process record. Spacing only governs the
        # lower-priority scene-fill moments below.
        moments.append(ScreenshotMoment(timestamp=timestamp, source="transcript"))

    visual = sorted(
        visual_changes,
        key=lambda item: (-item.score, item.timestamp),
    )
    for change in visual:
        if len(moments) >= max_points:
            break
        capture_timestamp = (
            change.capture_timestamp
            if change.capture_timestamp is not None
            else change.timestamp
        )
        if _is_spaced(capture_timestamp, moments, minimum_spacing_seconds):
            moments.append(
                ScreenshotMoment(
                    timestamp=round(capture_timestamp, 3),
                    source=change.source,
                    score=change.score,
                )
            )

    if len(moments) > max_points:
        # This can only happen when transcript proposals alone exceed the cap.
        ordered = sorted(moments, key=lambda item: item.timestamp)
        if max_points == 1:
            moments = [ordered[0]]
        else:
            indexes = {
                round(index * (len(ordered) - 1) / (max_points - 1))
                for index in range(max_points)
            }
            moments = [ordered[index] for index in sorted(indexes)]

    return tuple(sorted(moments, key=lambda item: item.timestamp))


def _validate_detection_options(
    *,
    sample_interval_seconds: float,
    scene_threshold: float,
    minimum_spacing_seconds: float,
    max_points: int,
    detection_width: int,
    capture_settle_seconds: float,
    timeout_seconds: float,
) -> None:
    if not math.isfinite(sample_interval_seconds) or sample_interval_seconds <= 0:
        raise ValueError("sample_interval_seconds must be greater than zero")
    if not math.isfinite(scene_threshold) or not 0 <= scene_threshold <= 1:
        raise ValueError("scene_threshold must be between 0 and 1")
    if not math.isfinite(minimum_spacing_seconds) or minimum_spacing_seconds < 0:
        raise ValueError("minimum_spacing_seconds must be zero or greater")
    if max_points < 1:
        raise ValueError("max_points must be at least 1")
    if detection_width < 16:
        raise ValueError("detection_width must be at least 16 pixels")
    if not math.isfinite(capture_settle_seconds) or capture_settle_seconds < 0:
        raise ValueError("capture_settle_seconds must be zero or greater")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be greater than zero")


def _is_spaced(
    timestamp: float,
    moments: Sequence[ScreenshotMoment],
    minimum_spacing_seconds: float,
) -> bool:
    return all(
        abs(timestamp - existing.timestamp) >= minimum_spacing_seconds
        for existing in moments
    )


def _is_nonnegative_finite_number(value: object) -> bool:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number >= 0


def _safe_finite_float(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _coerce_process_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _stderr_tail(stderr: str, limit: int = 2400) -> str:
    compact = stderr.strip()
    if not compact:
        return "(no stderr output)"
    return compact[-limit:]
