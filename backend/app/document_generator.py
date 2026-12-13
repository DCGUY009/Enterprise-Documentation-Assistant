from __future__ import annotations

import io
import json
import os
import re
import signal
import shutil
import subprocess
import tempfile
import hashlib
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from datetime import datetime, timezone

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.image.exceptions import UnrecognizedImageError
from docx.image.image import Image as DocxImage
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from .templates import BUILT_IN_TEMPLATES, describe_session
from .transcript_parser import parse_transcript


_JFIF_APP0_SEGMENT = (
    b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
)
_APPROVED_MARKER_STATUSES = frozenset({"approved", "approved_with_changes"})


def build_draft(project: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    authored = _load_authored_draft(project.get("draft_json"))
    if authored:
        approved = [
            item for item in candidates if item.get("status") in _APPROVED_MARKER_STATUSES
        ]
        draft = _attach_authored_screenshots(authored, approved)
        draft["details"] = _document_details(project, draft)
        return draft

    approved = [item for item in candidates if item.get("status") != "removed"]

    template = BUILT_IN_TEMPLATES.get(project["template"], BUILT_IN_TEMPLATES["step_by_step"])
    stem = Path(project["video_filename"]).stem.replace("_", " ").replace("-", " ").strip()
    title_subject = stem.title() if stem else "Recorded Process"
    title = project.get("title") or f"{template['title_prefix']}: {title_subject}"
    summary = project.get("summary") or template["summary"]
    analysis_trace: dict[str, Any] = {}
    if project.get("analysis_trace_json"):
        try:
            analysis_trace = json.loads(project["analysis_trace_json"])
        except (TypeError, json.JSONDecodeError):
            analysis_trace = {}
    session_events = _load_session_events(project.get("session_events_json"))
    supplemental_screenshots: list[dict[str, Any]] = []
    if session_events:
        events, supplemental_screenshots = _events_with_screenshots(
            session_events, approved
        )
        # Keep `steps` as a compatibility alias for older API clients. New clients
        # should use `session_events`, which carries the complete session semantics.
        steps = events
    else:
        events = []
        procedure_steps = _load_procedure_steps(project.get("procedure_steps_json"))
        if procedure_steps:
            steps = _steps_from_procedure(procedure_steps, approved)
        else:
            # Existing projects predate both independent outlines. Keep their
            # candidate-driven drafts readable until they are analyzed again.
            steps = _steps_from_candidates(approved)
    complete_transcript = _load_complete_transcript(project.get("transcript_path"))
    return {
        "title": title,
        "summary": summary,
        "overview": analysis_trace.get("process_overview"),
        "workflow_phases": analysis_trace.get("workflow_phases", []),
        "template": project["template"],
        "documentation_mode": (
            "faithful_session_record" if session_events else "legacy_procedure"
        ),
        "session_events": events,
        "steps": steps,
        "supplemental_screenshots": supplemental_screenshots,
        "complete_transcript": complete_transcript,
        "transcript_segment_count": len(complete_transcript),
    }


def _load_authored_draft(value: Any) -> dict[str, Any] | None:
    if not value:
        return None
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("sections"), list):
        return None
    # A JSON round-trip gives the renderer its own copy so attaching current image
    # paths never mutates the persisted editor document in memory.
    copied = json.loads(json.dumps(parsed))
    copied.setdefault("documentation_mode", "authored_document")
    copied.setdefault("schema_version", 2)
    return copied


def _attach_authored_screenshots(
    draft: dict[str, Any], candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    by_id = {str(item.get("id")): item for item in candidates if item.get("id")}
    by_section: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        section_id = candidate.get("section_id")
        if isinstance(section_id, str) and section_id:
            by_section.setdefault(section_id, []).append(candidate)

    for section in draft.get("sections", []):
        if not isinstance(section, dict):
            continue
        has_marker_contract = isinstance(section.get("marker_ids"), list)
        marker_ids = (
            [
                str(marker_id)
                for marker_id in section.get("marker_ids", [])
                if str(marker_id) in by_id
            ]
            if has_marker_contract
            else []
        )
        linked = [by_id[marker_id] for marker_id in marker_ids]
        # Only legacy authored drafts that predate marker_ids receive the
        # section-level fallback. An explicit empty list means the human removed
        # the image placement from this section.
        if not has_marker_contract:
            section_id = section.get("section_id") or section.get("id")
            linked = by_section.get(str(section_id), [])
        captions = section.get("figure_captions")
        captions = captions if isinstance(captions, dict) else {}
        screenshots = [
            {
                **_candidate_screenshot(candidate),
                "caption": figure_caption(candidate, captions.get(str(candidate.get("id")))),
                "show_timestamp": True,
            }
            for candidate in linked
            if candidate.get("screenshot_path")
        ]
        section["screenshots"] = screenshots
        section["screenshot_paths"] = [
            screenshot["screenshot_path"] for screenshot in screenshots
        ]
        section["screenshot_path"] = (
            screenshots[0]["screenshot_path"] if screenshots else None
        )
        section["screenshot_urls"] = []
        section["screenshot_url"] = None
    draft["session_events"] = []
    draft["steps"] = []
    draft["complete_transcript"] = []
    draft["transcript_segment_count"] = 0
    return draft


_SPOKEN_BRIEF_RE = re.compile(
    r"^Illustrate what was on screen while the speaker said:\s*[“\"](.+?)[”\"]", re.S
)
_BRIEF_VERB_RE = re.compile(
    r"^(?:capture|show|illustrate|display|depict)\s+(?:the\s+)?(?:settled\s+)?", re.I
)
_BRIEF_TAIL_RE = re.compile(
    r",?\s+(?:including|which|that|so that|so the|to help|to show|this helps|if available)\b.*$",
    re.I,
)


def caption_from_brief(brief: str | None) -> str | None:
    """Turn a capture brief ("Show the settled X; this helps...") into a caption."""

    text = " ".join(str(brief or "").split())
    if not text:
        return None
    spoken = _SPOKEN_BRIEF_RE.match(text)
    if spoken:
        quote = spoken.group(1).strip()
        if len(quote) > 80:
            quote = quote[:80].rsplit(" ", 1)[0] + "…"
        return f"On screen while discussing: “{quote}”"
    text = _BRIEF_VERB_RE.sub("", text)
    text = re.split(r";|\.\s|\s[—–]\s", text, maxsplit=1)[0]
    text = _BRIEF_TAIL_RE.sub("", text).strip(" .,:")
    if not text:
        return None
    if len(text) > 110:
        text = text[:110].rsplit(" ", 1)[0] + "…"
    return text[0].upper() + text[1:]


def figure_caption(candidate: dict[str, Any], authored: str | None = None) -> str:
    """Reader-facing caption: the writer's caption, else the best available description."""

    if authored and str(authored).strip():
        return str(authored).strip()
    if candidate.get("source") == "manual" and _clean_text(candidate.get("heading")):
        return _clean_text(candidate.get("heading")) or "Screenshot"
    trace = candidate.get("decision_trace_json")
    try:
        trace = json.loads(trace) if isinstance(trace, str) else (trace or {})
    except (TypeError, json.JSONDecodeError):
        trace = {}
    shows = ((trace or {}).get("triage") or {}).get("shows") if isinstance(trace, dict) else None
    if shows and str(shows).strip():
        return str(shows).strip()
    return (
        caption_from_brief(candidate.get("body"))
        or _clean_text(candidate.get("heading"))
        or "Session screenshot"
    )


def _document_details(project: dict[str, Any], draft: dict[str, Any]) -> list[tuple[str, str]]:
    """Job facts shown under the title, mirroring the in-app document header."""

    template = BUILT_IN_TEMPLATES.get(str(project.get("template")), {}).get("label") or project.get("template")
    session_label, _ = describe_session(project.get("session_type"), project.get("session_label"))
    figures = sum(len(section.get("screenshots") or []) for section in draft.get("sections") or [])
    sections = len(draft.get("sections") or [])
    details: list[tuple[str, str]] = [
        ("Job", str(project.get("name") or "")),
        ("Session type", session_label or ""),
        ("Template", str(template or "")),
        ("Source recording", str(project.get("video_filename") or "")),
        ("Contents", f"{sections} section{'s' if sections != 1 else ''} · {figures} figure{'s' if figures != 1 else ''}"),
        ("Exported", datetime.now(timezone.utc).strftime("%d %b %Y")),
    ]
    return [item for item in details if item[1].strip()][:6]


def _load_session_events(value: Any) -> list[dict[str, Any]]:
    """Normalize persisted session events without dropping sparse but valid events."""

    if not value:
        return []
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(parsed, list):
        return []

    events: list[dict[str, Any]] = []
    for source_index, item in enumerate(parsed):
        if not isinstance(item, dict):
            continue
        start = _safe_timestamp(
            item.get("start_timestamp", item.get("timestamp", 0))
        )
        end = max(start, _safe_timestamp(item.get("end_timestamp", start)))
        transcript_evidence = _clean_transcript_evidence(
            item.get("transcript_evidence")
        )
        excerpt = (
            _clean_text(item.get("transcript_excerpt"))
            or _transcript_evidence_excerpt(transcript_evidence)
        )
        narrative = (
            _clean_text(item.get("what_happened"))
            or _clean_text(item.get("narrative"))
            or _clean_text(item.get("body"))
            or excerpt
            or "This activity was present in the session, but no narrative was generated."
        )
        title = (
            _clean_text(item.get("heading"))
            or _clean_text(item.get("title"))
            or f"Session activity at {format_timestamp(start)}"
        )
        events.append(
            {
                "source_index": source_index,
                "start_timestamp": start,
                "end_timestamp": end,
                "event_type": _clean_text(item.get("event_type")) or "activity",
                "start_segment_index": _safe_index(item.get("start_segment_index")),
                "end_segment_index": _safe_index(item.get("end_segment_index")),
                "heading": title,
                "what_happened": narrative,
                "title": title,
                "narrative": narrative,
                "technical_details": _clean_string_list(
                    item.get("technical_details")
                ),
                "commands": _clean_string_list(item.get("commands")),
                "configuration_changes": _clean_string_list(
                    item.get("configuration_changes")
                ),
                "errors": _clean_string_list(item.get("errors")),
                "issue": _clean_text(item.get("issue")),
                "attempts": _clean_attempts(item.get("attempts")),
                "outcome": _clean_text(item.get("outcome")),
                "lessons_learned": _clean_string_list(
                    item.get("lessons_learned")
                ),
                "future_guidance": _clean_string_list(
                    item.get("future_guidance")
                ),
                "unresolved_items": _clean_string_list(
                    item.get("unresolved_items")
                ),
                "transcript_excerpt": excerpt,
                "transcript_evidence": transcript_evidence,
            }
        )
    return sorted(
        events,
        key=lambda event: (event["start_timestamp"], event["end_timestamp"], event["source_index"]),
    )


def _events_with_screenshots(
    session_events: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    linked: dict[int, list[dict[str, Any]]] = {
        event["source_index"]: [] for event in session_events
    }
    supplemental: list[dict[str, Any]] = []

    for candidate in candidates:
        if not candidate.get("screenshot_path"):
            continue
        event_index = candidate.get("event_index")
        # During migration, previously analyzed candidates may only carry the old
        # step link. It is a safe compatibility fallback when a session event exists.
        if event_index is None:
            event_index = candidate.get("step_index")
        screenshot = _candidate_screenshot(candidate)
        if (
            isinstance(event_index, int)
            and not isinstance(event_index, bool)
            and event_index in linked
        ):
            linked[event_index].append(screenshot)
        else:
            supplemental.append(screenshot)

    rendered: list[dict[str, Any]] = []
    for number, event in enumerate(session_events, start=1):
        screenshots = sorted(
            linked[event["source_index"]], key=lambda item: item["timestamp"]
        )
        rendered.append(
            {
                **event,
                "number": number,
                # Compatibility aliases used by the existing draft UI.
                "heading": event["title"],
                "body": event["narrative"],
                "timestamp": event["start_timestamp"],
                "screenshots": screenshots,
                "screenshot_paths": [
                    screenshot["screenshot_path"] for screenshot in screenshots
                ],
                "screenshot_path": (
                    screenshots[0]["screenshot_path"] if screenshots else None
                ),
                "screenshot_url": None,
                "screenshot_urls": [],
            }
        )
    return rendered, sorted(supplemental, key=lambda item: item["timestamp"])


def _load_complete_transcript(path_value: Any) -> list[dict[str, Any]]:
    if not path_value:
        return []
    segments = parse_transcript(Path(str(path_value)))
    return [
        {
            "start_timestamp": segment.start,
            "end_timestamp": segment.end,
            "speaker": _clean_text(segment.speaker),
            "text": segment.text,
        }
        for segment in segments
    ]


def _clean_string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        cleaned = _clean_text(value)
        return [cleaned] if cleaned else []
    if not isinstance(value, list):
        return []
    return [
        cleaned
        for item in value
        if isinstance(item, (str, int, float))
        if (cleaned := _clean_text(item))
    ]


def _clean_attempts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        value = [value] if value else []
    attempts: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, dict):
            action = _clean_text(item.get("action"))
            if not action:
                continue
            attempts.append(
                {
                    "action": action,
                    "status": _clean_text(item.get("status")) or "documented",
                    "result": _clean_text(item.get("result")),
                    "evidence": _clean_transcript_evidence(item.get("evidence")),
                }
            )
        else:
            action = _clean_text(item)
            if action:
                attempts.append(
                    {
                        "action": action,
                        "status": "documented",
                        "result": None,
                        "evidence": [],
                    }
                )
    return attempts


def _clean_transcript_evidence(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    evidence: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        text = _clean_text(item.get("text"))
        if not text:
            continue
        start = _safe_timestamp(item.get("start", item.get("start_timestamp", 0)))
        end = max(
            start,
            _safe_timestamp(item.get("end", item.get("end_timestamp", start))),
        )
        evidence.append(
            {
                "segment_index": _safe_index(item.get("segment_index")),
                "start": start,
                "end": end,
                "text": text,
                "speaker": _clean_text(item.get("speaker")),
            }
        )
    return evidence


def _transcript_evidence_excerpt(evidence: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for item in evidence:
        speaker = f"{item['speaker']}: " if item.get("speaker") else ""
        lines.append(
            f"[{format_timestamp(item['start'])}-{format_timestamp(item['end'])}] "
            f"{speaker}{item['text']}"
        )
    return "\n".join(lines)


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _safe_timestamp(value: Any) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0


def _safe_index(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _candidate_screenshot(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": candidate.get("id"),
        "timestamp": _safe_timestamp(candidate.get("timestamp")),
        "heading": _clean_text(candidate.get("heading")) or "Session screenshot",
        "caption": (
            _clean_text(candidate.get("body"))
            or _clean_text(candidate.get("reason"))
            or "User-selected session state."
        ),
        "screenshot_path": candidate.get("screenshot_path"),
        "screenshot_url": None,
    }


def _load_procedure_steps(value: Any) -> list[dict[str, Any]]:
    if not value:
        return []
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(parsed, list):
        return []

    steps: list[dict[str, Any]] = []
    for source_index, item in enumerate(parsed):
        if not isinstance(item, dict):
            continue
        heading = str(item.get("heading") or "").strip()
        body = str(item.get("body") or "").strip()
        if not heading or not body:
            continue
        try:
            timestamp = max(0.0, float(item.get("timestamp", 0)))
        except (TypeError, ValueError):
            timestamp = 0.0
        # Keep the persisted source index so a malformed legacy step cannot shift
        # every later candidate link onto the wrong instruction.
        steps.append(
            {
                "source_index": source_index,
                "heading": heading,
                "body": body,
                "timestamp": timestamp,
            }
        )
    return steps


def _steps_from_procedure(
    procedure_steps: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    linked: dict[int, list[dict[str, Any]]] = {}
    unlinked: list[dict[str, Any]] = []
    valid_source_indices = {step["source_index"] for step in procedure_steps}

    for candidate in candidates:
        step_index = candidate.get("step_index")
        valid_index = (
            isinstance(step_index, int)
            and not isinstance(step_index, bool)
            and step_index in valid_source_indices
        )
        if valid_index:
            linked.setdefault(step_index, []).append(candidate)
        else:
            # A model may deliberately return a null link, or a linked source step
            # may have been rejected as malformed. Never discard an accepted
            # screenshot-backed instruction merely because it is unlinked.
            unlinked.append(candidate)

    steps: list[dict[str, Any]] = []
    for procedure_step in procedure_steps:
        linked_candidates = sorted(
            linked.get(procedure_step["source_index"], []),
            key=_candidate_attachment_rank,
            reverse=True,
        )
        candidate = linked_candidates[0] if linked_candidates else None
        screenshots = sorted(
            [
                _candidate_screenshot(item)
                for item in linked_candidates
                if item.get("screenshot_path")
            ],
            key=lambda item: item["timestamp"],
        )
        steps.append(
            {
                "number": len(steps) + 1,
                "heading": procedure_step["heading"],
                "body": procedure_step["body"],
                "timestamp": (
                    candidate["timestamp"] if candidate else procedure_step["timestamp"]
                ),
                "screenshots": screenshots,
                "screenshot_paths": [
                    screenshot["screenshot_path"] for screenshot in screenshots
                ],
                "screenshot_path": (
                    screenshots[0]["screenshot_path"] if screenshots else None
                ),
                "screenshot_url": None,
                "screenshot_urls": [],
            }
        )

    for candidate in sorted(unlinked, key=lambda item: float(item.get("timestamp") or 0)):
        _insert_unlinked_step(steps, candidate)
    for number, step in enumerate(steps, start=1):
        step["number"] = number
    return steps


def _insert_unlinked_step(
    steps: list[dict[str, Any]], candidate: dict[str, Any]
) -> None:
    """Place a standalone edit near its capture time without reordering the outline."""

    timestamp = float(candidate.get("timestamp") or 0)
    insertion_index = len(steps)
    for index, step in enumerate(steps):
        if float(step.get("timestamp") or 0) > timestamp:
            insertion_index = index
            break
    steps.insert(insertion_index, _candidate_step(candidate, 0))


def _candidate_attachment_rank(candidate: dict[str, Any]) -> tuple[int, int, float]:
    return (
        1 if candidate.get("screenshot_path") else 0,
        1 if candidate.get("status") in _APPROVED_MARKER_STATUSES else 0,
        float(candidate.get("confidence") or 0),
    )


def _steps_from_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_candidate_step(candidate, index) for index, candidate in enumerate(candidates, 1)]


def _candidate_step(candidate: dict[str, Any], number: int) -> dict[str, Any]:
    screenshots = (
        [_candidate_screenshot(candidate)] if candidate.get("screenshot_path") else []
    )
    return {
        "number": number,
        "heading": candidate["heading"],
        "body": candidate["body"],
        "timestamp": candidate["timestamp"],
        "screenshot_path": candidate.get("screenshot_path"),
        "screenshot_url": None,
        "screenshot_paths": [
            screenshot["screenshot_path"] for screenshot in screenshots
        ],
        "screenshot_urls": [],
        "screenshots": screenshots,
    }


_FIGURE_MAX_WIDTH_IN = 6.0
_FIGURE_MAX_HEIGHT_IN = 4.8
_NAVY = RGBColor(0x1F, 0x2A, 0x44)
_MUTED = RGBColor(0x5B, 0x67, 0x7D)
_CODE_FILL = "F2F4F7"
_HEADER_FILL = "EEF1F6"
_DETAIL_FILL = "F7F8FA"
_BODY_FONT = "Calibri"
_CODE_FONT = "Consolas"


def generate_docx(draft: dict[str, Any], output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    document = Document()
    _setup_document(document, draft.get("title") or "Documentation")
    writer = _DocxWriter(document)

    document.add_paragraph(draft["title"], style="Title")
    if draft.get("summary"):
        document.add_paragraph(str(draft["summary"]), style="Subtitle")
    if isinstance(draft.get("details"), list) and draft["details"]:
        _add_details_grid(document, draft["details"])

    if draft.get("overview"):
        document.add_heading("Process overview", level=1)
        document.add_paragraph(draft["overview"])
    if draft.get("workflow_phases"):
        document.add_heading("Workflow at a glance", level=1)
        for phase in draft["workflow_phases"]:
            document.add_paragraph(str(phase), style="List Bullet")

    authored_sections = draft.get("sections") or []
    if authored_sections:
        for section_index, section in enumerate(authored_sections, start=1):
            if not isinstance(section, dict):
                continue
            heading = (
                _clean_text(section.get("heading"))
                or _clean_text(section.get("title"))
                or "Documentation section"
            )
            # Numbered like the in-app document; the bookmark stays keyed on the
            # plain heading so model-written [label](#heading) links resolve.
            heading_paragraph = document.add_heading(f"{section_index}. {heading}", level=1)
            _add_bookmark(
                heading_paragraph,
                _docx_bookmark_name(_heading_anchor(heading)),
                section_index,
            )
            section_shots = section.get("screenshots")
            shots_by_id = (
                {
                    str(shot.get("candidate_id")): shot
                    for shot in section_shots
                    if isinstance(shot, dict) and shot.get("candidate_id")
                }
                if isinstance(section_shots, list)
                else {}
            )
            placed = _add_authored_content(
                document,
                _clean_text(section.get("content"))
                or _clean_text(section.get("body")),
                screenshots_by_id=shots_by_id,
                writer=writer,
            )
            if isinstance(section_shots, list):
                # Screenshots the prose did not anchor inline follow the section text.
                for shot in section_shots:
                    if str(shot.get("candidate_id")) not in placed:
                        writer.add_figure(shot)
            else:
                _add_screenshots(document, section)
    else:
        session_events = draft.get("session_events") or []
        if session_events:
            document.add_heading("Chronological session record", level=1)
            document.add_paragraph(
                "This section records what happened during the session in time order, "
                "including actions, problems, attempted fixes, results, and guidance for "
                "the next run."
            )
            for event in session_events:
                _add_session_event(document, event)
        else:
            for step in draft.get("steps", []):
                document.add_heading(f"{step['number']}. {step['heading']}", level=1)
                document.add_paragraph(step["body"])
                _add_screenshots(document, step)

    if not authored_sections:
        supplemental = draft.get("supplemental_screenshots") or []
        if supplemental:
            document.add_heading("Additional session screenshots", level=1)
            document.add_paragraph(
                "These accepted screenshots were captured during the session but were "
                "not linked to a specific analyzed event."
            )
            for screenshot in supplemental:
                heading = screenshot.get("heading") or "Session screenshot"
                document.add_heading(
                    f"{format_timestamp(_safe_timestamp(screenshot.get('timestamp')))} - {heading}",
                    level=2,
                )
                if screenshot.get("caption"):
                    document.add_paragraph(str(screenshot["caption"]))
                _add_picture(document, screenshot)

    # A full timestamped transcript remains internal source evidence for authored
    # documents. Legacy projects retain their explicit appendix for compatibility.
    complete_transcript = (
        [] if authored_sections else (draft.get("complete_transcript") or [])
    )
    if complete_transcript:
        document.add_heading("Complete timestamped transcript", level=1)
        document.add_paragraph(
            "The complete transcript is retained below for verbatim future reference. "
            "Speaker names are shown when they were present in the uploaded transcript."
        )
        for segment in complete_transcript:
            start = format_timestamp(
                _safe_timestamp(segment.get("start_timestamp"))
            )
            end = format_timestamp(_safe_timestamp(segment.get("end_timestamp")))
            speaker = _clean_text(segment.get("speaker"))
            prefix = f"[{start}-{end}]"
            if speaker:
                prefix += f" {speaker}:"
            paragraph = document.add_paragraph()
            paragraph.add_run(prefix).bold = True
            paragraph.add_run(f" {segment.get('text', '')}")

    document.save(output)
    return output


# ---------------------------------------------------------------- styles and layout

def _set_style_font(style, name: str) -> None:
    """Use an explicit font even where the default template points at theme fonts."""

    style.font.name = name
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for attribute in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(attribute), None)
    for attribute in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attribute), name)


def _remove_paragraph_borders(style) -> None:
    ppr = style.element.pPr
    if ppr is None:
        return
    for border in ppr.findall(qn("w:pBdr")):
        ppr.remove(border)


_PPR_AFTER_SHD = (
    "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap", "w:overflowPunct",
    "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd",
    "w:snapToGrid", "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents",
    "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment",
    "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr",
    "w:pPrChange",
)
_RPR_AFTER_SHD = (
    "w:fitText", "w:vertAlign", "w:rtl", "w:cs", "w:em", "w:lang", "w:eastAsianLayout",
    "w:specVanish", "w:oMath",
)
_TCPR_AFTER_SHD = (
    "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark",
)


def _shading(fill: str):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    return shd


def _shade_run(run, fill: str) -> None:
    run._r.get_or_add_rPr().insert_element_before(_shading(fill), *_RPR_AFTER_SHD)


def _shade_cell(cell, fill: str) -> None:
    cell._tc.get_or_add_tcPr().insert_element_before(_shading(fill), *_TCPR_AFTER_SHD)


def _setup_document(document: Document, title: str) -> None:
    styles = document.styles

    normal = styles["Normal"]
    _set_style_font(normal, _BODY_FONT)
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    heading_sizes = {"Title": 24, "Heading 1": 15, "Heading 2": 12.5, "Heading 3": 11}
    for name, size in heading_sizes.items():
        style = styles[name]
        _set_style_font(style, _BODY_FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = _NAVY
    _remove_paragraph_borders(styles["Title"])
    styles["Title"].paragraph_format.space_after = Pt(4)
    styles["Heading 1"].paragraph_format.space_before = Pt(20)
    styles["Heading 1"].paragraph_format.space_after = Pt(6)
    styles["Heading 2"].paragraph_format.space_before = Pt(12)
    styles["Heading 2"].paragraph_format.space_after = Pt(4)
    styles["Heading 3"].paragraph_format.space_before = Pt(10)
    styles["Heading 3"].paragraph_format.space_after = Pt(3)
    for name in ("Heading 1", "Heading 2", "Heading 3"):
        styles[name].paragraph_format.keep_with_next = True

    subtitle = styles["Subtitle"]
    _set_style_font(subtitle, _BODY_FONT)
    subtitle.font.size = Pt(11.5)
    subtitle.font.italic = False
    subtitle.font.color.rgb = _MUTED
    subtitle.paragraph_format.space_after = Pt(12)

    caption = styles["Caption"]
    _set_style_font(caption, _BODY_FONT)
    caption.font.size = Pt(9)
    caption.font.bold = False
    caption.font.italic = False
    caption.font.color.rgb = _MUTED
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(12)
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    code = styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
    code.base_style = normal
    _set_style_font(code, _CODE_FONT)
    code.font.size = Pt(9)
    code.paragraph_format.space_before = Pt(2)
    code.paragraph_format.space_after = Pt(8)
    code.paragraph_format.line_spacing = 1.0
    code.paragraph_format.keep_together = True
    code.element.get_or_add_pPr().insert_element_before(_shading(_CODE_FILL), *_PPR_AFTER_SHD)

    for name in ("List Bullet", "List Bullet 2", "List Bullet 3", "List Number",
                 "List Number 2", "List Number 3", "List Continue", "List Continue 2"):
        styles[name].paragraph_format.space_after = Pt(3)

    section = document.sections[0]
    for side in ("left_margin", "right_margin"):
        setattr(section, side, Inches(1))
    section.top_margin = Inches(0.9)
    section.bottom_margin = Inches(0.9)
    footer = section.footer.paragraphs[0]
    footer.style = styles["Caption"]
    footer.alignment = WD_ALIGN_PARAGRAPH.LEFT
    footer.paragraph_format.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
    footer.add_run(title[:90])
    footer.add_run("\tPage ")
    _add_page_field(footer)


def _add_page_field(paragraph) -> None:
    for kind, text in (("begin", None), ("instr", " PAGE "), ("separate", None), ("text", "1"), ("end", None)):
        run = paragraph.add_run()
        if kind == "instr":
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        elif kind == "text":
            element = OxmlElement("w:t")
            element.text = text
        else:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        run._r.append(element)


def _add_details_grid(document: Document, details: list[Any]) -> None:
    """Job facts under the title, laid out like the in-app document header."""

    items = [
        (str(item[0]), str(item[1]))
        for item in details
        if isinstance(item, (list, tuple)) and len(item) == 2 and str(item[1]).strip()
    ]
    if not items:
        return
    columns = 3
    rows = (len(items) + columns - 1) // columns
    table = document.add_table(rows=rows, cols=columns)
    table.style = "Table Grid"
    for index in range(rows * columns):
        cell = table.cell(index // columns, index % columns)
        _shade_cell(cell, _DETAIL_FILL)
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_after = Pt(2)
        if index >= len(items):
            continue
        label, value = items[index]
        label_run = paragraph.add_run(label.upper())
        label_run.font.size = Pt(7.5)
        label_run.font.color.rgb = _MUTED
        label_run.bold = True
        paragraph.add_run().add_break()
        value_run = paragraph.add_run(value)
        value_run.font.size = Pt(9.5)
    document.add_paragraph()


# ---------------------------------------------------------------- inline Markdown

_MARKER_TOKEN_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9:._-]{2,})\]")
_MARKER_COMMENT_RE = re.compile(
    r"<!--\s*([A-Za-z0-9][A-Za-z0-9:._-]{2,})\s*-->"
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->")
_INLINE_MD_RE = re.compile(
    r"(\[[^\]\n]+\]\((?:#[^)\s]+|https?://[^)\s]+)\)|"
    r"\*\*[^*\n]+\*\*|__[^_\n]+__|`[^`\n]+`|\*[^*\s][^*\n]*\*)"
)
_MARKDOWN_LINK_RE = re.compile(
    r"^\[([^\]\n]+)\]\((#[^)\s]+|https?://[^)\s]+)\)$"
)
_TABLE_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")


def _add_markdown_runs(paragraph, text: str) -> None:
    """Append runs for the inline Markdown the authoring model emits."""

    for part in _INLINE_MD_RE.split(text):
        if not part:
            continue
        link = _MARKDOWN_LINK_RE.fullmatch(part)
        if link:
            _add_hyperlink(paragraph, link.group(1), link.group(2))
        elif (
            (part.startswith("**") and part.endswith("**"))
            or (part.startswith("__") and part.endswith("__"))
        ) and len(part) > 4:
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            run.font.name = _CODE_FONT
            run.font.size = Pt(9.5)
            _shade_run(run, _CODE_FILL)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            paragraph.add_run(part[1:-1]).italic = True
        else:
            paragraph.add_run(part)


def _heading_anchor(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    cleaned = "".join(
        character.lower()
        for character in normalized
        if not unicodedata.combining(character)
        and (character.isalnum() or character.isspace() or character == "-")
    )
    return re.sub(r"[\s-]+", "-", cleaned).strip("-")


def _docx_bookmark_name(anchor: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", anchor).strip("_") or "section"
    digest = hashlib.sha1(anchor.encode("utf-8")).hexdigest()[:8]
    return f"edh_{safe[:24]}_{digest}"


def _add_bookmark(paragraph, name: str, bookmark_id: int) -> None:
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bookmark_id))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bookmark_id))
    paragraph._p.insert(0, start)
    paragraph._p.append(end)


def _add_hyperlink(paragraph, label: str, target: str) -> None:
    hyperlink = OxmlElement("w:hyperlink")
    if target.startswith("#"):
        hyperlink.set(qn("w:anchor"), _docx_bookmark_name(target[1:]))
    else:
        relationship_id = paragraph.part.relate_to(
            target, RT.HYPERLINK, is_external=True
        )
        hyperlink.set(qn("r:id"), relationship_id)

    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "4F46E5")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    properties.append(color)
    properties.append(underline)
    run.append(properties)
    text = OxmlElement("w:t")
    text.text = label
    run.append(text)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def _markdown_paragraph(document: Document, text: str, *, style: str | None = None):
    paragraph = document.add_paragraph(style=style) if style else document.add_paragraph()
    _add_markdown_runs(paragraph, text)
    return paragraph


def _split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _add_markdown_table(document: Document, buffered_rows: list[str]) -> None:
    """Render buffered `| a | b |` lines as a real DOCX table."""

    parsed = [_split_table_row(line) for line in buffered_rows if line.strip()]
    parsed = [row for row in parsed if any(cell for cell in row)]
    if not parsed:
        return
    header: list[str] | None = None
    body = parsed
    if len(parsed) >= 2 and all(
        _TABLE_SEPARATOR_CELL_RE.fullmatch(cell) for cell in parsed[1] if cell
    ) and any(cell for cell in parsed[1]):
        header = parsed[0]
        body = parsed[2:]
    columns = max(len(row) for row in ([header] if header else []) + body)
    table = document.add_table(rows=0, cols=max(1, columns))
    table.style = "Table Grid"
    if header:
        row = table.add_row()
        # Repeat the header row when the table breaks across pages.
        row_properties = row._tr.get_or_add_trPr()
        repeat = OxmlElement("w:tblHeader")
        repeat.set(qn("w:val"), "true")
        row_properties.append(repeat)
        for index in range(columns):
            text = header[index] if index < len(header) else ""
            cell = row.cells[index]
            _shade_cell(cell, _HEADER_FILL)
            paragraph = cell.paragraphs[0]
            _add_markdown_runs(paragraph, text)
            for run in paragraph.runs:
                run.bold = True
    for row_values in body:
        cells = table.add_row().cells
        for index in range(columns):
            _add_markdown_runs(
                cells[index].paragraphs[0], row_values[index] if index < len(row_values) else ""
            )
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(2)
                for run in paragraph.runs:
                    run.font.size = Pt(9.5)
    # Breathing room after the grid; python-docx tables have no trailing spacing.
    document.add_paragraph()


# ---------------------------------------------------------------- block Markdown

_LIST_ITEM_RE = re.compile(r"^(\s*)([-*+]|\d{1,3}[.)])\s+(.*)$")
_HEADING_LINE_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_QUOTE_LINE_RE = re.compile(r"^\s{0,3}>\s?(.*)$")
_RULE_LINE_RE = re.compile(r"^\s{0,3}([-*_])(?:\s*\1){2,}\s*$")
_LIST_STYLES = {
    (False, 0): "List Bullet", (False, 1): "List Bullet 2", (False, 2): "List Bullet 3",
    (True, 0): "List Number", (True, 1): "List Number 2", (True, 2): "List Number 3",
}
_CONTINUE_STYLES = {0: "List Continue", 1: "List Continue 2", 2: "List Continue 2"}


def _list_level(indent: int) -> int:
    return 0 if indent < 2 else 1 if indent < 6 else 2


class _DocxWriter:
    """Document-wide state: figure numbers and per-list numbering instances."""

    def __init__(self, document: Document) -> None:
        self.document = document
        self.figure_number = 0
        self._abstract_ids: dict[str, int] = {}
        # level -> (numId, next number) of the most recent ordered list, so an
        # explicit "4." after an interruption continues instead of restarting.
        self.last_ordered: dict[int, tuple[int, int]] = {}

    def new_numbering(self, style_name: str, start: int) -> int:
        numbering = self.document.part.numbering_part.element
        if style_name not in self._abstract_ids:
            style_numpr = self.document.styles[style_name].element.pPr.numPr
            num = numbering.num_having_numId(style_numpr.numId.val)
            self._abstract_ids[style_name] = num.abstractNumId.val
        num = numbering.add_num(self._abstract_ids[style_name])
        num.add_lvlOverride(ilvl=0).add_startOverride(max(1, start))
        return num.numId

    @staticmethod
    def apply_numbering(paragraph, num_id: int) -> None:
        numpr = paragraph._p.get_or_add_pPr().get_or_add_numPr()
        numpr.get_or_add_ilvl().val = 0
        numpr.get_or_add_numId().val = num_id

    def add_figure(self, screenshot: dict[str, Any]) -> bool:
        path_value = screenshot.get("screenshot_path")
        if not path_value:
            return False
        path = Path(str(path_value))
        if not path.exists():
            return False
        width = _FIGURE_MAX_WIDTH_IN
        try:
            image = DocxImage.from_file(_docx_image_descriptor(path))
            if image.px_width and image.px_height:
                aspect = image.px_height / image.px_width
                if width * aspect > _FIGURE_MAX_HEIGHT_IN:
                    width = _FIGURE_MAX_HEIGHT_IN / aspect
        except Exception:  # noqa: BLE001 — sizing is cosmetic; add_picture validates
            pass
        picture = self.document.add_paragraph()
        picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
        picture.paragraph_format.keep_with_next = True
        picture.paragraph_format.space_before = Pt(6)
        picture.paragraph_format.space_after = Pt(0)
        try:
            picture.add_run().add_picture(_docx_image_descriptor(path), width=Inches(width))
        except UnrecognizedImageError as exc:
            raise RuntimeError(
                f"Screenshot format is not supported for DOCX export: {path}"
            ) from exc
        self.figure_number += 1
        caption = self.document.add_paragraph(style="Caption")
        caption.add_run(f"Figure {self.figure_number}. ").bold = True
        caption.add_run(_clean_text(screenshot.get("caption")) or "Session screenshot")
        if screenshot.get("show_timestamp", True) and screenshot.get("timestamp") is not None:
            caption.add_run(
                f"  ·  {format_timestamp(_safe_timestamp(screenshot.get('timestamp')))} in the recording"
            )
        return True


def _add_authored_content(
    document: Document,
    content: str | None,
    *,
    screenshots_by_id: dict[str, dict[str, Any]] | None = None,
    writer: _DocxWriter | None = None,
) -> set[str]:
    """Render the Markdown subset produced by the editor/authoring model.

    The authoring model anchors approved screenshots inline by writing the
    marker ID as ``<!-- id -->`` (or ``[id]``) on its own line. Known anchors are
    replaced by their figure; the function returns the set of candidate IDs
    placed this way so callers can append only the remainder.

    Lists keep their own numbering (each list restarts at its first number),
    nest by indentation, and survive interruptions by indented paragraphs,
    code blocks and figures.
    """

    placed: set[str] = set()
    if not content:
        return placed
    if re.search(
        r"</?(?:p|div|ul|ol|li|strong|b|em|i|u|code|pre|blockquote|h[1-6]|br)\b",
        content,
        flags=re.IGNORECASE,
    ):
        _add_rich_html(document, content)
        return placed

    writer = writer or _DocxWriter(document)
    shots = screenshots_by_id or {}
    lists: list[dict[str, Any]] = []  # open lists by level: {ordered, num_id, next}
    paragraph_lines: list[str] = []
    table_buffer: list[str] = []
    code: dict[str, Any] | None = None  # {"indent": int, "lines": [], "level": int|None}

    def flush_paragraph() -> None:
        if paragraph_lines:
            _markdown_paragraph(document, " ".join(paragraph_lines))
            paragraph_lines.clear()

    def flush_table() -> None:
        if table_buffer:
            _add_markdown_table(document, table_buffer)
            table_buffer.clear()

    def close_lists() -> None:
        lists.clear()

    def emit_code(block: dict[str, Any]) -> None:
        text = "\n".join(block["lines"]).rstrip("\n")
        paragraph = document.add_paragraph(style="Code Block")
        if block["level"] is not None:
            paragraph.paragraph_format.left_indent = Inches(0.25 * (block["level"] + 1))
        lines = text.split("\n") if text else [""]
        for index, line in enumerate(lines):
            if index:
                paragraph.add_run().add_break()
            paragraph.add_run(line)

    def place_figures(tokens: list[str]) -> None:
        for token in tokens:
            shot = shots.get(token)
            if shot is not None and token not in placed and writer.add_figure(shot):
                placed.add(token)

    for raw_line in content.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.rstrip()
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" \t"))

        if code is not None:
            if stripped.startswith("```"):
                emit_code(code)
                code = None
            else:
                remove = min(code["indent"], len(line) - len(line.lstrip(" ")))
                code["lines"].append(line[remove:])
            continue
        if stripped.startswith("```"):
            flush_paragraph()
            flush_table()
            inside_list = bool(lists) and indent >= 2
            if not inside_list:
                close_lists()
            code = {
                "indent": indent,
                "lines": [],
                "level": min(len(lists) - 1, _list_level(indent)) if inside_list else None,
            }
            continue

        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            flush_paragraph()
            close_lists()
            table_buffer.append(stripped)
            continue
        flush_table()

        if not stripped:
            flush_paragraph()
            continue

        # Marker anchors may use brackets or invisible HTML comments. Neither
        # representation belongs in the reader-facing document.
        tokens = _MARKER_TOKEN_RE.findall(stripped) + _MARKER_COMMENT_RE.findall(stripped)
        without_anchors = _HTML_COMMENT_RE.sub("", _MARKER_TOKEN_RE.sub("", stripped)).strip()
        if tokens and not without_anchors:
            flush_paragraph()
            place_figures(tokens)
            continue
        if tokens:
            # Inline references inside prose: drop known tokens, keep the text.
            stripped = re.sub(
                _MARKER_TOKEN_RE,
                lambda match: "" if match.group(1) in shots else match.group(0),
                stripped,
            )
            stripped = re.sub(
                _MARKER_COMMENT_RE,
                lambda match: "" if match.group(1) in shots else match.group(0),
                stripped,
            ).strip()
        stripped = _HTML_COMMENT_RE.sub("", stripped).strip()
        if not stripped or _RULE_LINE_RE.match(stripped):
            flush_paragraph()
            continue

        heading = _HEADING_LINE_RE.match(stripped)
        if heading:
            flush_paragraph()
            close_lists()
            level = 2 if len(heading.group(1)) <= 3 else 3
            document.add_heading(heading.group(2).strip(), level=level)
            continue

        item = _LIST_ITEM_RE.match(line)
        if item:
            flush_paragraph()
            level = _list_level(len(item.group(1).expandtabs(4)))
            level = min(level, len(lists))  # can't skip a nesting level
            marker, text = item.group(2), item.group(3).strip()
            ordered = marker[0].isdigit()
            del lists[level + 1:]
            entry = lists[level] if level < len(lists) else None
            if entry is not None and entry["ordered"] != ordered:
                del lists[level:]
                entry = None
            style = _LIST_STYLES[(ordered, level)]
            paragraph = _markdown_paragraph(document, text, style=style)
            if ordered:
                number = int(re.sub(r"\D", "", marker) or 1)
                if entry is None:
                    previous = writer.last_ordered.get(level)
                    if previous is not None and number > 1 and previous[1] == number:
                        num_id = previous[0]
                    else:
                        num_id = writer.new_numbering(style, number)
                    entry = {"ordered": True, "num_id": num_id, "next": number}
                    lists.append(entry)
                writer.apply_numbering(paragraph, entry["num_id"])
                entry["next"] = number + 1
                writer.last_ordered[level] = (entry["num_id"], number + 1)
            elif entry is None:
                lists.append({"ordered": False, "num_id": None, "next": 0})
            continue

        quote = _QUOTE_LINE_RE.match(stripped)
        if quote:
            flush_paragraph()
            close_lists()
            _markdown_paragraph(document, quote.group(1).strip(), style="Quote")
            continue

        if lists and indent >= 2:
            # Text that belongs to the list item above it.
            flush_paragraph()
            level = max(0, min(len(lists) - 1, _list_level(indent) - 1))
            _markdown_paragraph(document, stripped, style=_CONTINUE_STYLES[level])
            continue

        close_lists()
        paragraph_lines.append(stripped)

    if code is not None:
        emit_code(code)
    flush_paragraph()
    flush_table()
    return placed


class _RichHTMLParser(HTMLParser):
    """Convert the editor's deliberately small HTML allow-list into DOCX blocks."""

    _SKIPPED_TAGS = {"script", "style", "iframe", "object", "embed"}
    _BLOCK_TAGS = {"p", "div", "h1", "h2", "h3", "blockquote", "pre", "li"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[dict[str, Any]] = []
        self.current: dict[str, Any] | None = None
        self.lists: list[str] = []
        self.bold = 0
        self.italic = 0
        self.underline = 0
        self.code = 0
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._SKIPPED_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        values = {key.lower(): value for key, value in attrs}
        alignment = values.get("data-align")
        if alignment not in {"left", "center", "right"}:
            alignment = None

        if tag in {"p", "div"}:
            self._start_block("paragraph", alignment=alignment)
        elif tag in {"h1", "h2", "h3"}:
            self._start_block("heading", level=min(3, int(tag[1])), alignment=alignment)
        elif tag == "blockquote":
            self._start_block("quote", alignment=alignment)
        elif tag == "pre":
            self._start_block("code", alignment=alignment)
        elif tag in {"ul", "ol"}:
            self._finish_block()
            self.lists.append(tag)
        elif tag == "li":
            self._start_block(
                "list_number" if self.lists and self.lists[-1] == "ol" else "list_bullet",
                alignment=alignment,
            )
        elif tag == "br":
            self._append("\n")
        elif tag in {"strong", "b"}:
            self.bold += 1
        elif tag in {"em", "i"}:
            self.italic += 1
        elif tag == "u":
            self.underline += 1
        elif tag == "code":
            self.code += 1

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIPPED_TAGS:
            if self.skip_depth:
                self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if tag in {"strong", "b"}:
            self.bold = max(0, self.bold - 1)
        elif tag in {"em", "i"}:
            self.italic = max(0, self.italic - 1)
        elif tag == "u":
            self.underline = max(0, self.underline - 1)
        elif tag == "code":
            self.code = max(0, self.code - 1)
        elif tag in self._BLOCK_TAGS:
            self._finish_block()
        elif tag in {"ul", "ol"}:
            self._finish_block()
            if self.lists:
                self.lists.pop()

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self._append(data)

    def close(self) -> None:
        super().close()
        self._finish_block()

    def _start_block(
        self,
        kind: str,
        *,
        level: int | None = None,
        alignment: str | None = None,
    ) -> None:
        self._finish_block()
        self.current = {
            "kind": kind,
            "level": level,
            "alignment": alignment,
            "runs": [],
        }

    def _append(self, text: str) -> None:
        if not text:
            return
        if self.current is None:
            if not text.strip():
                return
            self._start_block("paragraph")
        style = (bool(self.bold), bool(self.italic), bool(self.underline), bool(self.code))
        runs = self.current["runs"]
        if runs and runs[-1][1:] == style:
            runs[-1] = (runs[-1][0] + text, *style)
        else:
            runs.append((text, *style))

    def _finish_block(self) -> None:
        if self.current is None:
            return
        runs = self.current["runs"]
        if runs or self.current["kind"] == "paragraph":
            self.blocks.append(self.current)
        self.current = None


def _add_rich_html(document: Document, content: str) -> None:
    parser = _RichHTMLParser()
    parser.feed(content)
    parser.close()
    alignments = {
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
    }
    for block in parser.blocks:
        kind = block["kind"]
        if kind == "heading":
            paragraph = document.add_heading("", level=block.get("level") or 2)
        elif kind == "list_bullet":
            paragraph = document.add_paragraph(style="List Bullet")
        elif kind == "list_number":
            paragraph = document.add_paragraph(style="List Number")
        elif kind == "quote":
            paragraph = document.add_paragraph(style="Quote")
        else:
            paragraph = document.add_paragraph()
        if block.get("alignment") in alignments:
            paragraph.alignment = alignments[block["alignment"]]

        for text, bold, italic, underline, code in block["runs"]:
            pieces = text.split("\n")
            for index, piece in enumerate(pieces):
                if index:
                    paragraph.add_run().add_break()
                if not piece:
                    continue
                run = paragraph.add_run(piece)
                run.bold = bold
                run.italic = italic
                run.underline = underline
                if code or kind == "code":
                    run.font.name = "Consolas"


def _add_session_event(document: Document, event: dict[str, Any]) -> None:
    number = event.get("number") or ""
    title = event.get("title") or event.get("heading") or "Session activity"
    start = format_timestamp(_safe_timestamp(event.get("start_timestamp")))
    end = format_timestamp(_safe_timestamp(event.get("end_timestamp")))
    number_prefix = f"{number}. " if number else ""
    document.add_heading(f"{number_prefix}{start}-{end} | {title}", level=2)

    event_type = _clean_text(event.get("event_type"))
    if event_type:
        paragraph = document.add_paragraph()
        paragraph.add_run("Event type: ").bold = True
        paragraph.add_run(event_type.replace("_", " ").title())
    narrative = _clean_text(event.get("narrative")) or _clean_text(event.get("body"))
    if narrative:
        document.add_paragraph(narrative)

    _add_bulleted_section(document, "Technical details", event.get("technical_details"))
    _add_bulleted_section(document, "Commands executed", event.get("commands"))
    _add_bulleted_section(
        document, "Configuration changes", event.get("configuration_changes")
    )
    _add_bulleted_section(document, "Errors observed", event.get("errors"))
    _add_named_text(document, "Issue encountered", event.get("issue"))
    _add_attempts(document, event.get("attempts"))
    _add_named_text(document, "Outcome", event.get("outcome"))
    _add_bulleted_section(document, "Lessons learned", event.get("lessons_learned"))
    _add_bulleted_section(document, "For the next run", event.get("future_guidance"))
    _add_bulleted_section(document, "Unresolved items", event.get("unresolved_items"))

    evidence = event.get("transcript_evidence")
    if isinstance(evidence, list) and evidence:
        document.add_heading("Transcript evidence", level=3)
        for item in evidence:
            if not isinstance(item, dict):
                continue
            start = format_timestamp(_safe_timestamp(item.get("start")))
            end = format_timestamp(_safe_timestamp(item.get("end")))
            speaker = _clean_text(item.get("speaker"))
            prefix = f"[{start}-{end}]"
            if speaker:
                prefix += f" {speaker}:"
            paragraph = document.add_paragraph()
            paragraph.add_run(prefix).bold = True
            paragraph.add_run(f" {item.get('text', '')}")
    else:
        excerpt = _clean_text(event.get("transcript_excerpt"))
        if excerpt:
            document.add_heading("Transcript evidence", level=3)
            document.add_paragraph(excerpt)
    _add_screenshots(document, event)


def _add_named_text(document: Document, heading: str, value: Any) -> None:
    cleaned = _clean_text(value)
    if not cleaned:
        return
    document.add_heading(heading, level=3)
    document.add_paragraph(cleaned)


def _add_bulleted_section(
    document: Document,
    heading: str,
    values: Any,
    *,
    numbered: bool = False,
) -> None:
    items = _clean_string_list(values)
    if not items:
        return
    document.add_heading(heading, level=3)
    style = "List Number" if numbered else "List Bullet"
    for item in items:
        document.add_paragraph(item, style=style)


def _add_attempts(document: Document, value: Any) -> None:
    attempts = _clean_attempts(value)
    if not attempts:
        return
    document.add_heading("Attempts made", level=3)
    for index, attempt in enumerate(attempts, start=1):
        paragraph = document.add_paragraph(style="List Number")
        paragraph.add_run(attempt["action"]).bold = True
        paragraph.add_run(f" - {attempt['status'].replace('_', ' ')}")
        if attempt.get("result"):
            document.add_paragraph(str(attempt["result"]))
        for evidence in attempt.get("evidence", []):
            start = format_timestamp(_safe_timestamp(evidence.get("start")))
            speaker = _clean_text(evidence.get("speaker"))
            prefix = f"[{start}] " + (f"{speaker}: " if speaker else "")
            document.add_paragraph(
                f"{prefix}{evidence.get('text', '')}", style="List Bullet 2"
            )


def _add_screenshots(document: Document, item: dict[str, Any]) -> None:
    screenshots = item.get("screenshots")
    if not isinstance(screenshots, list):
        screenshots = []
    if not screenshots:
        paths = item.get("screenshot_paths")
        if not isinstance(paths, list):
            paths = [item.get("screenshot_path")] if item.get("screenshot_path") else []
        screenshots = [
            {
                "screenshot_path": path,
                "timestamp": item.get("timestamp", item.get("start_timestamp", 0)),
                "heading": item.get("heading", item.get("title")),
            }
            for path in paths
            if path
        ]
    for screenshot in screenshots:
        _add_picture(document, screenshot)


def _add_picture(document: Document, screenshot: dict[str, Any]) -> None:
    path_value = screenshot.get("screenshot_path")
    if not path_value:
        return
    path = Path(str(path_value))
    if not path.exists():
        return
    try:
        document.add_picture(_docx_image_descriptor(path), width=Inches(6.2))
    except UnrecognizedImageError as exc:
        raise RuntimeError(
            f"Screenshot format is not supported for DOCX export: {path}"
        ) from exc
    caption = _clean_text(screenshot.get("caption"))
    if screenshot.get("show_timestamp", True):
        timestamp = format_timestamp(_safe_timestamp(screenshot.get("timestamp")))
        text = f"Screenshot captured at {timestamp}."
        if caption:
            text += f" {caption}"
        document.add_paragraph(text)
    elif caption:
        document.add_paragraph(caption)


def convert_docx_to_pdf(docx_path: str | Path, output_dir: str | Path) -> Path:
    docx_path = Path(docx_path).resolve()
    if not docx_path.is_file():
        raise RuntimeError(f"DOCX file does not exist: {docx_path}")

    soffice = _find_libreoffice()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # LibreOffice otherwise connects to any already-running desktop instance. That
    # can make a headless conversion return successfully without producing a file,
    # particularly on Windows. A unique profile forces an isolated process.
    profile_dir = Path(tempfile.mkdtemp(prefix=".libreoffice-profile-", dir=output_dir))
    conversion_dir = Path(
        tempfile.mkdtemp(prefix=".libreoffice-output-", dir=output_dir)
    )
    pid_file = profile_dir / "soffice.pid"
    pdf_path = output_dir / f"{docx_path.stem}.pdf"

    try:
        command = [
            soffice,
            f"-env:UserInstallation={profile_dir.resolve().as_uri()}",
            "--headless",
            "--nologo",
            "--nodefault",
            "--nofirststartwizard",
            "--nolockcheck",
            f"--pidfile={pid_file}",
            "--convert-to",
            "pdf:writer_pdf_Export",
            "--outdir",
            str(conversion_dir),
            str(docx_path),
        ]
        try:
            completed = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
            )
        except subprocess.TimeoutExpired as exc:
            _terminate_libreoffice(pid_file)
            raise RuntimeError(
                "PDF conversion timed out after 180 seconds."
            ) from exc
        except OSError as exc:
            raise RuntimeError(f"Could not start LibreOffice: {exc}") from exc

        diagnostic = _conversion_diagnostic(completed)
        if completed.returncode != 0:
            raise RuntimeError(
                f"PDF conversion failed with exit code {completed.returncode}.{diagnostic}"
            )

        generated_pdf = conversion_dir / f"{docx_path.stem}.pdf"
        if not generated_pdf.is_file():
            generated_files = list(conversion_dir.glob("*.pdf"))
            if len(generated_files) == 1:
                generated_pdf = generated_files[0]
            else:
                raise RuntimeError(
                    "LibreOffice exited successfully but did not create a PDF."
                    f"{diagnostic}"
                )
        if generated_pdf.stat().st_size == 0:
            raise RuntimeError("LibreOffice created an empty PDF file.")

        generated_pdf.replace(pdf_path)
        return pdf_path
    finally:
        shutil.rmtree(conversion_dir, ignore_errors=True)
        shutil.rmtree(profile_dir, ignore_errors=True)


def _find_libreoffice() -> str:
    """Locate the console-capable LibreOffice executable across platforms."""
    executable_names = ("soffice.com", "soffice", "libreoffice", "soffice.exe")

    for variable in ("LIBREOFFICE_PATH", "SOFFICE_PATH"):
        configured = os.environ.get(variable)
        if not configured:
            continue
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        if candidate.is_dir():
            for name in executable_names:
                nested = candidate / name
                if nested.is_file():
                    return str(nested.resolve())

    for name in executable_names:
        executable = shutil.which(name)
        if executable:
            return executable

    known_locations: list[Path] = []
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        program_files = os.environ.get(variable)
        if program_files:
            known_locations.extend(
                Path(program_files) / "LibreOffice" / "program" / name
                for name in executable_names
            )
    known_locations.append(
        Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")
    )

    for candidate in known_locations:
        if candidate.is_file():
            return str(candidate.resolve())

    raise RuntimeError(
        "LibreOffice is not installed or could not be found. Add its program "
        "directory to PATH or set LIBREOFFICE_PATH to the soffice executable."
    )


def _conversion_diagnostic(completed: subprocess.CompletedProcess[str]) -> str:
    output = "\n".join(
        value.strip()
        for value in (completed.stdout, completed.stderr)
        if value and value.strip()
    )
    if not output:
        return ""
    return f" LibreOffice output: {output[-1200:]}"


def _terminate_libreoffice(pid_file: Path) -> None:
    """Best-effort cleanup of the isolated LibreOffice process after a timeout."""
    try:
        pid = int(pid_file.read_text(encoding="ascii").strip())
        os.kill(pid, signal.SIGTERM)
    except (OSError, ValueError):
        pass


def _docx_image_descriptor(path: Path) -> str | io.BytesIO:
    """Return an image python-docx can identify.

    FFmpeg can emit standards-compliant JPEGs without a JFIF or Exif application
    marker. python-docx only identifies JPEGs by those markers, so add a JFIF marker
    in-memory when it is absent. The screenshot on disk is left unchanged.
    """
    with path.open("rb") as handle:
        header = handle.read(10)
        if not header.startswith(b"\xff\xd8"):
            return str(path)
        if header[6:10] in {b"JFIF", b"Exif"}:
            return str(path)
        handle.seek(2)
        return io.BytesIO(b"\xff\xd8" + _JFIF_APP0_SEGMENT + handle.read())


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
