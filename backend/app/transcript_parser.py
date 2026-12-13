from __future__ import annotations

import json
import re
from pathlib import Path

from .domain import TranscriptSegment


TIMESTAMP_RE = re.compile(
    r"(?P<start>\d{1,2}:\d{2}(?::\d{2})?(?:[,.]\d{1,3})?)\s*"
    r"(?:-->|-|to)\s*"
    r"(?P<end>\d{1,2}:\d{2}(?::\d{2})?(?:[,.]\d{1,3})?)"
)
TXT_LINE_RE = re.compile(
    r"^\s*\[?(?P<start>\d{1,2}:\d{2}(?::\d{2})?(?:[,.]\d{1,3})?)\]?\s*"
    r"(?:(?:-->|-|to)\s*\[?(?P<end>\d{1,2}:\d{2}(?::\d{2})?(?:[,.]\d{1,3})?)\]?)?\s*"
    r"(?P<text>.+?)\s*$"
)


def parse_timestamp(value: str | int | float) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    value = value.strip().replace(",", ".")
    parts = value.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    return float(value)


def parse_transcript(path: str | Path) -> list[TranscriptSegment]:
    path = Path(path)
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8-sig")
    if suffix == ".json":
        return _parse_json(text)
    if suffix == ".vtt":
        return _parse_caption_blocks(text)
    if suffix == ".srt":
        return _parse_caption_blocks(text)
    return _parse_timestamped_txt(text)


def _parse_json(text: str) -> list[TranscriptSegment]:
    payload = json.loads(text)
    if isinstance(payload, dict):
        payload = payload.get("segments") or payload.get("transcript") or payload.get("items")
    if not isinstance(payload, list):
        raise ValueError("Transcript JSON must contain a list of timestamped segments.")

    segments: list[TranscriptSegment] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        start_value = _first_present(item, "start", "start_time", "from")
        end_value = _first_present(item, "end", "end_time", "to")
        segment_text = str(item.get("text") or item.get("content") or "").strip()
        if start_value is None or not segment_text:
            continue
        start = parse_timestamp(start_value)
        end = parse_timestamp(end_value) if end_value is not None else start + 2
        segments.append(
            TranscriptSegment(
                start=start,
                end=max(end, start),
                text=segment_text,
                speaker=item.get("speaker"),
            )
        )
    return _require_segments(segments)


def _first_present(item: dict, *keys: str):
    for key in keys:
        if key in item and item[key] is not None:
            return item[key]
    return None


def _parse_caption_blocks(text: str) -> list[TranscriptSegment]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", normalized)
    segments: list[TranscriptSegment] = []
    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        timing_line_index = next(
            (index for index, line in enumerate(lines) if "-->" in line), None
        )
        if timing_line_index is None:
            continue
        match = TIMESTAMP_RE.search(lines[timing_line_index])
        if not match:
            continue
        content_lines = lines[timing_line_index + 1 :]
        raw_segment_text = " ".join(
            line for line in content_lines if not line.upper().startswith("NOTE")
        ).strip()
        if not raw_segment_text:
            continue
        speaker, segment_text = _extract_vtt_speaker(raw_segment_text)
        segments.append(
            TranscriptSegment(
                start=parse_timestamp(match.group("start")),
                end=parse_timestamp(match.group("end")),
                text=_strip_caption_markup(segment_text),
                speaker=speaker,
            )
        )
    return _require_segments(segments)


def _parse_timestamped_txt(text: str) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    for line in text.splitlines():
        match = TXT_LINE_RE.match(line)
        if not match:
            continue
        start = parse_timestamp(match.group("start"))
        end = (
            parse_timestamp(match.group("end"))
            if match.group("end")
            else start + 3
        )
        segment_text = match.group("text").strip()
        segments.append(
            TranscriptSegment(start=start, end=max(end, start), text=segment_text)
        )
    return _require_segments(segments)


def _strip_caption_markup(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_vtt_speaker(text: str) -> tuple[str | None, str]:
    """Preserve WebVTT voice labels before generic caption markup is removed."""

    match = re.match(r"^\s*<v(?:\.[^\s>]+)?\s+([^>]+)>(.*)$", text, re.IGNORECASE)
    if not match:
        return None, text
    speaker = re.sub(r"\s+", " ", match.group(1)).strip()
    return (speaker or None), match.group(2)


def _require_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    if not segments:
        raise ValueError(
            "Transcript must include timestamps. Use VTT, SRT, timestamped TXT, or timestamped JSON."
        )
    return sorted(segments, key=lambda segment: segment.start)
