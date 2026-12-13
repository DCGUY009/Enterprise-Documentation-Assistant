"""Recall-first screenshot coverage for the planning stage.

The planner sees only the transcript, so on its own it under-selects. On two
real 43- and 51-minute screen-share recordings it proposed 10 and 7 screenshots
while FFmpeg found 25-29 and 39-69 distinct screens, and roughly 45% of the
segments where a speaker pointed at the screen ("you can see down here...")
were more than 90 seconds from any screenshot.

This module adds deterministic, zero-API-cost passes that run after planning:

1. **Timing** — move each capture off a screen transition, and follow a
   narrated action ("click Generate", "next slide") to the screen it produced.
2. **Backfill** — propose additional moments where the speaker points at the
   screen, where the screen changed right after a narrated action, where a
   distinct new screen appeared, and where a planned section has no screenshot.
   Proposals are deduplicated by *screen state* (no detected change between two
   moments means they would capture the same image), not merely by time.

Every suggestion stays subject to human review; each carries its provenance and
the concrete signals that produced it so the reviewer can judge it quickly.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field, replace
from typing import Sequence

from .domain import (
    DocumentPlan,
    PlannedSection,
    ScreenshotMarker,
    TranscriptEvidence,
    TranscriptSegment,
)
from .visual_coverage import VisualChange, select_spaced_changes

# Speech that points at something on screen. Deliberately specific: these are
# phrases a presenter uses when the frame itself carries the information.
POINTING_RE = re.compile(
    r"\b("
    r"(?:as )?you can (?:now )?see|you could see|can you see|you(?:'ll| will) see|"
    r"we can see|you see (?:here|that|this|there)|"
    r"let me show|i(?:'ll| will| am going to|'m going to) show|show(?:s|ing)? you|"
    r"(?:take|have) a look (?:at )?(?:this|these|here)|look at (?:this|these|here)|"
    r"on (?:the|my|your) screen|this screen|"
    r"(?:this|the next|next|previous|the previous|that) slide|"
    r"this (?:diagram|chart|graph|table|dashboard|page|view|window|console|screen|"
    r"report|form|dialog|menu|tab|output|log|architecture|picture|screenshot)|"
    r"(?:over|right|down|up|in) here|here(?:'s| is) (?:the|a|an|what|how|where)|"
    r"(?:is |are )?(?:shown|highlighted|displayed) here|"
    r"on the (?:left|right|top|bottom)(?: side| hand side)?|at the (?:top|bottom)"
    r")\b",
    re.IGNORECASE,
)

# Narrated UI actions. Common words ("run", "save", "create") also appear in
# ordinary conversation, so an action is only trusted when the screen actually
# changed within a few seconds of it.
ACTION_RE = re.compile(
    r"\b("
    r"click(?:ed|ing|s)?|tap(?:ped)?|select(?:ed|ing)?|choose|chose|"
    r"open(?:ed|ing|s)?|navigat(?:e|ed|ing)|go(?:ing)? (?:to|into|back)|"
    r"switch(?:ed|ing)? (?:to|over)|log(?:ged)? ?in|sign(?:ed)? ?in|"
    r"type|typed|typing|enter(?:ed|ing)?|paste[d]?|submit(?:ted)?|"
    r"run(?:ning)?|ran|execut(?:e|ed|ing)|press(?:ed)?|hit enter|"
    r"generat(?:e|ed|ing)|launch(?:ed|ing)?|upload(?:ed|ing)?|download(?:ed|ing)?|"
    r"sav(?:e|ed|ing)|creat(?:e|ed|ing)|configur(?:e|ed|ing)|enabl(?:e|ed|ing)|"
    r"disabl(?:e|ed|ing)|add(?:ed|ing)? (?:a|the|an|new)|deploy(?:ed|ing)?|"
    r"refresh(?:ed|ing)?|scroll(?:ed|ing)?|drag(?:ged)?|expand(?:ed)?"
    r")\b",
    re.IGNORECASE,
)

# Phrases that announce the *next* screen; a capture should follow them.
FORWARD_RE = re.compile(
    r"\b(next slide|move (?:on )?to|let me (?:open|go|switch|click|run|show)|"
    r"i(?:'ll| will| am going to|'m going to) (?:open|go|switch|click|run|show)|"
    r"switch(?:ing)? (?:to|over)|go(?:ing)? (?:to|into)|"
    r"click(?:ed|ing)?|press(?:ed)?|hit enter|submit(?:ted)?|generate)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CoverageConfig:
    # Screen changes at or above this score are treated as a new screen worth
    # considering; FFmpeg's raw detection threshold (lower) still defines the
    # screen-state boundaries used for deduplication and transition avoidance.
    significant_score: float = 0.06
    settle_seconds: float = 1.0
    guard_seconds: float = 0.25
    # How long after a narrated action its result may take to appear.
    action_result_seconds: float = 6.0
    # Absolute floor between any two backfilled captures.
    min_gap_seconds: float = 4.0
    # Without a screen timeline, fall back to time spacing for deduplication.
    fallback_spacing_seconds: float = 30.0
    # A screen nobody mentioned is only proposed if it stayed up this long;
    # shorter-lived screens are navigation (flipping slides, opening menus).
    min_dwell_seconds: float = 10.0
    max_total_markers: int = 60


@dataclass(frozen=True)
class MarkerEvidence:
    """Why a marker was proposed, in reviewer-facing terms."""

    origin: str  # planner | speaker_cue | action_result | screen_change
    confidence: float
    signals: tuple[str, ...] = ()
    timing_note: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "origin": self.origin,
            "signals": list(self.signals),
            "timing_note": self.timing_note,
        }


@dataclass(frozen=True)
class CoverageResult:
    plan: DocumentPlan
    evidence: dict[str, MarkerEvidence]
    stats: dict[str, int]


@dataclass
class _Candidate:
    timestamp: float
    origin: str
    priority: float
    segment_index: int
    signals: list[str]
    confidence: float
    change: VisualChange | None = None
    section_bonus_title: str | None = field(default=None)


class ScreenTimeline:
    """Screen-state boundaries derived from FFmpeg scene-change detection."""

    def __init__(
        self,
        changes: Sequence[VisualChange],
        *,
        duration: float | None = None,
        config: CoverageConfig = CoverageConfig(),
    ) -> None:
        self.config = config
        self.duration = duration
        self.changes = tuple(sorted(changes, key=lambda item: item.timestamp))
        self.boundaries = [item.timestamp for item in self.changes]
        strong = [item for item in self.changes if item.score >= config.significant_score]
        self._strong_times = [item.timestamp for item in strong]
        self.significant = select_spaced_changes(strong, config.min_gap_seconds)

    @property
    def available(self) -> bool:
        return bool(self.changes)

    def state_id(self, timestamp: float) -> int:
        return bisect.bisect_right(self.boundaries, timestamp)

    def settled_after(self, change_timestamp: float) -> float:
        """A stable capture time after a transition and before the next one."""

        capture = change_timestamp + self.config.settle_seconds
        index = bisect.bisect_right(self.boundaries, change_timestamp)
        if index < len(self.boundaries):
            latest = self.boundaries[index] - self.config.guard_seconds
            if latest >= change_timestamp:
                capture = min(capture, latest)
        if self.duration is not None:
            capture = min(capture, max(change_timestamp, self.duration - 0.05))
        return round(max(change_timestamp, capture), 3)

    def previous_boundary(self, timestamp: float) -> float | None:
        index = bisect.bisect_right(self.boundaries, timestamp)
        return self.boundaries[index - 1] if index else None

    def next_boundary(self, timestamp: float) -> float | None:
        index = bisect.bisect_right(self.boundaries, timestamp)
        return self.boundaries[index] if index < len(self.boundaries) else None

    def dwell(self, change: VisualChange) -> float:
        """Seconds the screen introduced by ``change`` stays before the next one."""

        index = bisect.bisect_right(self._strong_times, change.timestamp)
        if index < len(self._strong_times):
            return self._strong_times[index] - change.timestamp
        if self.duration is not None:
            return max(0.0, self.duration - change.timestamp)
        return float("inf")

    def significant_between(
        self, start: float, end: float, *, min_dwell: float = 0.0
    ) -> VisualChange | None:
        """The first new screen in ``[start, end]`` that stays up ``min_dwell``."""

        for change in self.significant:
            if start <= change.timestamp <= end and self.dwell(change) >= min_dwell:
                return change
        return None


def refine_capture_time(
    timestamp: float,
    *,
    window_end: float,
    anchor_text: str,
    timeline: ScreenTimeline,
) -> tuple[float, str | None]:
    """Keep a capture on a settled screen; follow a narrated action forward."""

    if not timeline.available:
        return timestamp, None
    config = timeline.config
    upcoming = timeline.next_boundary(timestamp)
    if (
        upcoming is not None
        and FORWARD_RE.search(anchor_text or "")
        and upcoming - timestamp <= config.action_result_seconds
        and upcoming <= window_end + 2.0
    ):
        adjusted = timeline.settled_after(upcoming)
        return adjusted, (
            f"Timed to the screen that appeared at {format_time(upcoming)}, "
            "right after the narrated action."
        )
    previous = timeline.previous_boundary(timestamp)
    if previous is not None and timestamp - previous < config.settle_seconds:
        adjusted = timeline.settled_after(previous)
        if adjusted != round(timestamp, 3):
            return adjusted, (
                f"Moved past the screen transition at {format_time(previous)} "
                "so the frame shows the settled screen."
            )
    return timestamp, None


def apply_coverage(
    plan: DocumentPlan,
    segments: Sequence[TranscriptSegment],
    changes: Sequence[VisualChange],
    *,
    duration: float | None = None,
    id_prefix: str = "",
    config: CoverageConfig = CoverageConfig(),
) -> CoverageResult:
    """Refine planner markers and backfill missed screenshot moments."""

    timeline = ScreenTimeline(changes, duration=duration, config=config)
    evidence: dict[str, MarkerEvidence] = {}
    stats = {
        "planner": 0,
        "retimed": 0,
        "speaker_cue": 0,
        "action_result": 0,
        "screen_change": 0,
        "screen_changes_detected": len(timeline.significant),
    }

    # 1) Planner markers: keep every one (they carry semantic intent), retime
    #    onto settled screens, and annotate the corroborating signals.
    refined: list[ScreenshotMarker] = []
    for marker in plan.screenshot_markers:
        anchor_text = " ".join(item.text for item in marker.nearby_transcript)
        timestamp, note = refine_capture_time(
            marker.timestamp,
            window_end=marker.window_end,
            anchor_text=anchor_text,
            timeline=timeline,
        )
        if note:
            stats["retimed"] += 1
        signals: list[str] = []
        confidence = 0.75
        pointing = POINTING_RE.search(anchor_text)
        if pointing:
            signals.append(f"Speaker pointed at the screen: “{_quote(anchor_text, pointing)}”")
            confidence += 0.05
        corroborating = timeline.significant_between(
            marker.window_start - 1.0, max(marker.window_end, timestamp) + 1.0
        )
        if corroborating is not None:
            signals.append(f"Screen changed at {format_time(corroborating.timestamp)}")
            confidence += 0.05
        refined.append(
            replace(
                marker,
                timestamp=round(timestamp, 3),
                window_start=round(min(marker.window_start, timestamp), 3),
                window_end=round(max(marker.window_end, timestamp), 3),
            )
        )
        evidence[marker.marker_id] = MarkerEvidence(
            origin="planner",
            confidence=round(min(confidence, 0.9), 2),
            signals=tuple(signals),
            timing_note=note,
        )
        stats["planner"] += 1

    if not segments:
        return CoverageResult(replace(plan, screenshot_markers=tuple(refined)), evidence, stats)

    # 2) Backfill candidates from transcript cues and the screen timeline.
    candidates = _backfill_candidates(segments, timeline)
    taken_states: set[int] = set()
    taken_times: list[float] = []
    for marker in refined:
        taken_times.append(marker.timestamp)
        if timeline.available:
            taken_states.add(timeline.state_id(marker.timestamp))

    covered_sections = {marker.section_id for marker in refined}
    section_lookup = _SectionLookup(plan.sections)
    budget = max(0, config.max_total_markers - len(refined))
    added: list[ScreenshotMarker] = []

    def is_duplicate(timestamp: float) -> bool:
        if any(abs(timestamp - other) < config.min_gap_seconds for other in taken_times):
            return True
        if timeline.available:
            return timeline.state_id(timestamp) in taken_states
        return any(
            abs(timestamp - other) < config.fallback_spacing_seconds
            for other in taken_times
        )

    remaining = list(candidates)
    while remaining and len(added) < budget:
        # Greedy by priority; a candidate that would give an uncovered section
        # its first screenshot is promoted ahead of plain screen changes.
        best_index = -1
        best_score = float("-inf")
        best_section: str | None = None
        for index, candidate in enumerate(remaining):
            section_id = section_lookup.section_for(candidate.segment_index)
            score = candidate.priority
            if section_id is not None and section_id not in covered_sections:
                score += 1.0
            # Earlier moments win ties so output is deterministic.
            score -= candidate.timestamp * 1e-9
            if score > best_score:
                best_score, best_index, best_section = score, index, section_id
        candidate = remaining.pop(best_index)
        if is_duplicate(candidate.timestamp):
            continue
        section_id = best_section or (plan.sections[0].section_id if plan.sections else "")
        signals = list(candidate.signals)
        if section_id and section_id not in covered_sections:
            title = section_lookup.title(section_id)
            if title:
                signals.append(f"First screenshot for the section “{title}”")
        marker_id = f"{id_prefix}auto-{len(added) + 1:03d}"
        added.append(
            _backfill_marker(marker_id, section_id, candidate, segments)
        )
        evidence[marker_id] = MarkerEvidence(
            origin=candidate.origin,
            confidence=candidate.confidence,
            signals=tuple(signals),
        )
        stats[candidate.origin] += 1
        taken_times.append(candidate.timestamp)
        if timeline.available:
            taken_states.add(timeline.state_id(candidate.timestamp))
        covered_sections.add(section_id)

    markers = tuple(sorted([*refined, *added], key=lambda item: item.timestamp))
    return CoverageResult(replace(plan, screenshot_markers=markers), evidence, stats)


def planner_screen_changes(
    changes: Sequence[VisualChange], *, limit: int = 200
) -> list[dict[str, object]]:
    """Compact screen-change timeline for the planning prompt (no image data)."""

    spaced = select_spaced_changes(list(changes), 4.0)
    if len(spaced) > limit:
        spaced = tuple(
            sorted(sorted(spaced, key=lambda item: -item.score)[:limit], key=lambda item: item.timestamp)
        )
    result: list[dict[str, object]] = []
    for change in spaced:
        capture = change.capture_timestamp if change.capture_timestamp is not None else change.timestamp
        strength = "major" if change.score >= 0.2 else "moderate" if change.score >= 0.08 else "minor"
        result.append({"settled_at": round(capture, 1), "change": strength})
    return result


def format_time(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _backfill_candidates(
    segments: Sequence[TranscriptSegment], timeline: ScreenTimeline
) -> list[_Candidate]:
    config = timeline.config
    candidates: list[_Candidate] = []
    used_changes: set[float] = set()
    for index, segment in enumerate(segments):
        text = segment.text or ""
        pointing = POINTING_RE.search(text)
        action = ACTION_RE.search(text)
        if not pointing and not action:
            continue
        lookahead = config.action_result_seconds if action else 2.0
        change = timeline.significant_between(
            segment.start - 1.0,
            segment.end + lookahead,
            min_dwell=config.min_gap_seconds,
        )
        if pointing:
            if change is not None:
                timestamp = timeline.settled_after(change.timestamp)
            else:
                timestamp, _ = refine_capture_time(
                    _speech_capture_time(segment),
                    window_end=segment.end,
                    anchor_text="",
                    timeline=timeline,
                )
            signals = [f"Speaker pointed at the screen: “{_quote(text, pointing)}”"]
            if change is not None:
                signals.append(f"Screen changed at {format_time(change.timestamp)}")
                used_changes.add(change.timestamp)
            candidates.append(
                _Candidate(
                    timestamp=round(timestamp, 3),
                    origin="speaker_cue",
                    priority=3.5 if change is not None else 3.0,
                    segment_index=index,
                    signals=signals,
                    confidence=0.7 if change is not None else 0.6,
                    change=change,
                )
            )
        elif change is not None and action is not None:
            used_changes.add(change.timestamp)
            candidates.append(
                _Candidate(
                    timestamp=timeline.settled_after(change.timestamp),
                    origin="action_result",
                    priority=2.5,
                    segment_index=index,
                    signals=[
                        f"Narrated action: “{_quote(text, action)}”",
                        f"Screen changed at {format_time(change.timestamp)}, right after it",
                    ],
                    confidence=0.6,
                    change=change,
                )
            )

    for change in timeline.significant:
        if change.timestamp in used_changes:
            continue
        dwell = timeline.dwell(change)
        if dwell < config.min_dwell_seconds:
            continue
        timestamp = timeline.settled_after(change.timestamp)
        segment_index = _segment_index_at(timestamp, segments)
        quote = _clean(segments[segment_index].text, 120) if segment_index is not None else ""
        shown_for = "until the end" if dwell == float("inf") else f"for {format_duration(dwell)}"
        signals = [f"A new screen appeared at {format_time(change.timestamp)} and stayed {shown_for}"]
        if quote:
            signals.append(f"Being discussed: “{quote}”")
        # Long-lived screens are what the audience actually studied.
        dwell_weight = min(dwell, 120.0) / 120.0
        candidates.append(
            _Candidate(
                timestamp=timestamp,
                origin="screen_change",
                priority=1.0 + 0.5 * min(change.score, 1.0) + dwell_weight,
                segment_index=segment_index if segment_index is not None else 0,
                signals=signals,
                confidence=round(0.45 + 0.1 * min(1.0, change.score * 3) + 0.1 * dwell_weight, 2),
                change=change,
            )
        )
    return candidates


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes} min {secs:02d} s" if minutes else f"{secs} s"


def _backfill_marker(
    marker_id: str,
    section_id: str,
    candidate: _Candidate,
    segments: Sequence[TranscriptSegment],
) -> ScreenshotMarker:
    index = candidate.segment_index
    nearby_indices = [i for i in (index - 1, index, index + 1) if 0 <= i < len(segments)]
    nearby = tuple(
        TranscriptEvidence(
            segment_index=i,
            start=round(segments[i].start, 3),
            end=round(segments[i].end, 3),
            text=segments[i].text,
            speaker=segments[i].speaker,
        )
        for i in nearby_indices
    )
    anchor = segments[index]
    quote = _clean(anchor.text, 160)
    rationale = {
        "speaker_cue": "The speaker refers to something on screen here.",
        "action_result": "The screen changed right after a narrated action; this shows its result.",
        "screen_change": "A distinct new screen appeared that the plan did not cover yet.",
    }[candidate.origin]
    # The concrete evidence (quote, change time, dwell) travels separately as
    # reviewer-facing signals, so the rationale stays a single clear sentence.
    return ScreenshotMarker(
        marker_id=marker_id,
        section_id=section_id,
        timestamp=round(candidate.timestamp, 3),
        window_start=round(max(0.0, min(anchor.start - 2.0, candidate.timestamp)), 3),
        window_end=round(max(anchor.end + 2.0, candidate.timestamp), 3),
        rationale=rationale[:320],
        nearby_transcript=nearby,
        content_brief=(
            f"Illustrate what was on screen while the speaker said: “{quote}”. "
            "Edit this brief to say what the frame shows and why it matters."
        )[:1000],
    )


class _SectionLookup:
    """Map a transcript segment to the planned section that covers it best."""

    def __init__(self, sections: Sequence[PlannedSection]) -> None:
        self.sections = tuple(sections)
        self._indices = [set(section.source_segment_indices) for section in self.sections]
        self._sorted = [sorted(section.source_segment_indices) for section in self.sections]

    def section_for(self, segment_index: int) -> str | None:
        if not self.sections:
            return None
        best: tuple[float, int] | None = None
        for position, indices in enumerate(self._sorted):
            if not indices:
                continue
            contains = segment_index in self._indices[position]
            # Local density: sections are topical and can span scattered
            # segments, so prefer the one that owns the neighbourhood.
            lo = bisect.bisect_left(indices, segment_index - 8)
            hi = bisect.bisect_right(indices, segment_index + 8)
            density = hi - lo
            nearest = min(abs(item - segment_index) for item in indices[max(0, lo - 1): hi + 1] or indices)
            score = (2.0 if contains else 0.0) + density / 17.0 - min(nearest, 50) / 50.0
            if best is None or score > best[0]:
                best = (score, position)
        return self.sections[best[1]].section_id if best else None

    def title(self, section_id: str) -> str | None:
        for section in self.sections:
            if section.section_id == section_id:
                return section.title
        return None


def _segment_index_at(timestamp: float, segments: Sequence[TranscriptSegment]) -> int | None:
    if not segments:
        return None
    best_index = 0
    best_distance = float("inf")
    for index, segment in enumerate(segments):
        if segment.start <= timestamp <= segment.end:
            return index
        distance = min(abs(timestamp - segment.start), abs(timestamp - segment.end))
        if distance < best_distance:
            best_index, best_distance = index, distance
    return best_index


def _speech_capture_time(segment: TranscriptSegment) -> float:
    duration = max(0.0, segment.end - segment.start)
    if duration <= 0.4:
        return segment.start
    return min(segment.end - 0.15, segment.start + max(0.25, duration * 0.75))


def _quote(text: str, match: re.Match[str] | None, limit: int = 120) -> str:
    cleaned = _clean(text, 10_000)
    if len(cleaned) <= limit or match is None:
        return _clean(cleaned, limit)
    # Centre the excerpt on the cue so the reviewer sees why it matched.
    start = max(0, min(match.start() - limit // 3, len(cleaned) - limit))
    excerpt = cleaned[start : start + limit].strip()
    return ("…" if start else "") + excerpt + ("…" if start + limit < len(cleaned) else "")


def _clean(value: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", value or "").strip()
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "…"
