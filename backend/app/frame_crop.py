"""Find the shared-screen region of a meeting recording.

Teams/Zoom recordings place the shared screen inside a larger frame: a strip
of participant tiles on one side, a presenter name label, and dark stage
margins. Screenshots of the whole frame are cluttered and leak attendee
names into exported documents.

The meeting stage background is dark and static, so the layout gutters are
the columns/rows that stay dark in nearly every sampled frame. The shared
screen is the widest run of non-gutter columns, then the tallest run of
non-gutter rows inside it. Frames are sampled with fast input seeking and
decoded to tiny grayscale buffers in FFmpeg, so detection takes ~1-2 s and
needs no image library.

When no confident region exists (plain screen recordings, gallery-only
meetings), detection returns ``None`` and frames stay uncropped.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .executables import find_ffmpeg

_ANALYSIS_WIDTH = 320
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_SIZE_RE = re.compile(r"Video:.*?(\d{2,5})x(\d{2,5})")


@dataclass(frozen=True)
class CropRegion:
    """A crop rectangle in source-video pixels."""

    x: int
    y: int
    width: int
    height: int
    frame_width: int
    frame_height: int

    @property
    def area_fraction(self) -> float:
        return (self.width * self.height) / max(1, self.frame_width * self.frame_height)

    def ffmpeg_filter(self) -> str:
        return f"crop={self.width}:{self.height}:{self.x}:{self.y}"

    def as_dict(self) -> dict[str, int]:
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
        }

    @classmethod
    def from_dict(cls, value: object) -> "CropRegion | None":
        if not isinstance(value, dict):
            return None
        try:
            region = cls(
                x=int(value["x"]),
                y=int(value["y"]),
                width=int(value["width"]),
                height=int(value["height"]),
                frame_width=int(value["frame_width"]),
                frame_height=int(value["frame_height"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
        valid = (
            region.width >= 16
            and region.height >= 16
            and region.x >= 0
            and region.y >= 0
            and region.x + region.width <= region.frame_width
            and region.y + region.height <= region.frame_height
        )
        return region if valid else None


def probe_video(video_path: str | Path) -> tuple[float | None, int | None, int | None]:
    """Return (duration seconds, width, height) from FFmpeg's stream banner."""

    ffmpeg = find_ffmpeg(shutil.which("ffmpeg"))
    if not ffmpeg:
        return None, None, None
    completed = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    banner = completed.stderr or ""
    duration = None
    match = _DURATION_RE.search(banner)
    if match:
        hours, minutes, seconds = match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    size = _SIZE_RE.search(banner)
    width, height = (int(size.group(1)), int(size.group(2))) if size else (None, None)
    return duration, width, height


def detect_content_region(
    video_path: str | Path,
    *,
    samples: int = 24,
    dark_level: int = 40,
    dark_share: float = 0.8,
) -> CropRegion | None:
    """Detect the shared-screen rectangle, or ``None`` if there is no clear one."""

    ffmpeg = find_ffmpeg(shutil.which("ffmpeg"))
    if not ffmpeg:
        return None
    duration, frame_width, frame_height = probe_video(video_path)
    if not duration or not frame_width or not frame_height:
        return None
    width = _ANALYSIS_WIDTH
    height = max(16, round(width * frame_height / frame_width / 2) * 2)
    times = [duration * (0.05 + 0.9 * index / max(1, samples - 1)) for index in range(samples)]

    def grab(timestamp: float) -> bytes | None:
        completed = subprocess.run(
            [
                ffmpeg, "-v", "error", "-ss", f"{timestamp:.2f}", "-i", str(video_path),
                "-frames:v", "1", "-vf", f"scale={width}:{height},format=gray",
                "-f", "rawvideo", "-",
            ],
            capture_output=True,
            timeout=60,
        )
        return completed.stdout if len(completed.stdout) == width * height else None

    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = [frame for frame in pool.map(grab, times) if frame]
    if len(frames) < max(6, samples // 2):
        return None
    return region_from_frames(
        frames,
        width,
        height,
        frame_width=frame_width,
        frame_height=frame_height,
        dark_level=dark_level,
        dark_share=dark_share,
    )


def region_from_frames(
    frames: list[bytes],
    width: int,
    height: int,
    *,
    frame_width: int,
    frame_height: int,
    dark_level: int = 40,
    dark_share: float = 0.8,
) -> CropRegion | None:
    """Pure layout analysis over grayscale frames (row-major bytes)."""

    needed = dark_share * len(frames)
    column_dark = [0] * width
    for frame in frames:
        for x in range(width):
            if max(frame[y * width + x] for y in range(0, height, 2)) < dark_level:
                column_dark[x] += 1
    x0, x1 = _widest_run([count < needed for count in column_dark])
    if x1 - x0 < width * 0.4:
        return None

    row_dark = [0] * height
    for frame in frames:
        for y in range(height):
            row = frame[y * width : (y + 1) * width]
            if max(row[x] for x in range(x0, x1, 2)) < dark_level:
                row_dark[y] += 1
    y0, y1 = _widest_run([count < needed for count in row_dark])
    if y1 - y0 < height * 0.4:
        return None

    scale_x = frame_width / width
    scale_y = frame_height / height
    left = max(0, int(x0 * scale_x))
    top = max(0, int(y0 * scale_y))
    right = min(frame_width, int(round(x1 * scale_x)))
    bottom = min(frame_height, int(round(y1 * scale_y)))
    # Even dimensions keep every FFmpeg pixel format and JPEG encoder happy.
    region = CropRegion(
        x=left - left % 2,
        y=top - top % 2,
        width=(right - (left - left % 2)) // 2 * 2,
        height=(bottom - (top - top % 2)) // 2 * 2,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    # Only crop when it removes something meaningful but keeps most content.
    if region.area_fraction > 0.96 or region.area_fraction < 0.35:
        return None
    return region


def _widest_run(flags: list[bool]) -> tuple[int, int]:
    best = (0, 0)
    start: int | None = None
    for index, value in enumerate([*flags, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    return best
