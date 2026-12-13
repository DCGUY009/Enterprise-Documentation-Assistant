from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from .executables import find_ffmpeg

if TYPE_CHECKING:
    from .frame_crop import CropRegion


def extract_frame(
    video_path: str | Path,
    timestamp: float,
    output_path: str | Path,
    *,
    max_width: int | None = None,
    crop: "CropRegion | None" = None,
) -> Path:
    ffmpeg = find_ffmpeg(shutil.which("ffmpeg"))
    if not ffmpeg:
        raise RuntimeError("ffmpeg is not installed or is not available on PATH.")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-ss",
        f"{timestamp:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
    ]
    filters: list[str] = []
    if crop is not None:
        # Keep only the shared screen (no participant strip or name labels).
        filters.append(crop.ffmpeg_filter())
    if max_width is not None:
        filters.append(f"scale='min({max(1, int(max_width))},iw)':-2")
    if filters:
        command.extend(["-vf", ",".join(filters)])
    command.extend(
        [
            "-q:v",
            "3",
            str(output),
        ]
    )
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {completed.stderr[-1200:]}")
    if not output.exists():
        raise RuntimeError("ffmpeg did not create a screenshot output file.")
    return output
