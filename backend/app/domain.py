from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass(frozen=True)
class TranscriptEvidence:
    """An exact, backend-grounded transcript quotation for a session event."""

    segment_index: int
    start: float
    end: float
    text: str
    speaker: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "segment_index": self.segment_index,
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "speaker": self.speaker,
        }


@dataclass(frozen=True)
class DocumentIntent:
    """The human's goal for the document, supplied before any LLM work."""

    purpose: str
    audience: str | None = None
    document_type: str = "step_by_step"
    additional_instructions: str | None = None
    # Required spellings for names the transcript may mangle (see glossary.py).
    glossary: tuple[str, ...] = ()
    # What kind of recording this is (e.g. "Knowledge transfer (KT)" or the
    # user's own description) and what such documentation must capture.
    session_type: str | None = None
    session_focus: str | None = None
    # concise | standard | detailed (see templates.DETAIL_LEVELS).
    detail_level: str = "standard"

    def as_dict(self) -> dict[str, object]:
        return {
            "purpose": self.purpose,
            "audience": self.audience,
            "document_type": self.document_type,
            "additional_instructions": self.additional_instructions,
            "glossary": list(self.glossary),
            "session_type": self.session_type,
            "session_focus": self.session_focus,
            "detail_level": self.detail_level,
        }


@dataclass(frozen=True)
class PlannedSection:
    """A stable, transcript-grounded section in the human-reviewable plan."""

    section_id: str
    title: str
    objective: str
    key_points: tuple[str, ...]
    source_segment_indices: tuple[int, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "section_id": self.section_id,
            "title": self.title,
            "objective": self.objective,
            "key_points": list(self.key_points),
            "source_segment_indices": list(self.source_segment_indices),
        }


@dataclass(frozen=True)
class ScreenshotMarker:
    """A transcript-only screenshot proposal awaiting human approval."""

    marker_id: str
    section_id: str
    timestamp: float
    window_start: float
    window_end: float
    rationale: str
    nearby_transcript: tuple[TranscriptEvidence, ...]
    content_brief: str

    def as_dict(self) -> dict[str, object]:
        return {
            "marker_id": self.marker_id,
            "section_id": self.section_id,
            "timestamp": self.timestamp,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "rationale": self.rationale,
            "nearby_transcript": [
                item.as_dict() for item in self.nearby_transcript
            ],
            "content_brief": self.content_brief,
        }


@dataclass(frozen=True)
class DocumentPlan:
    """First-pass output: an outline and screenshot markers, never final prose."""

    title: str
    summary: str
    intent: DocumentIntent
    sections: tuple[PlannedSection, ...]
    screenshot_markers: tuple[ScreenshotMarker, ...]
    safe_reasoning_summary: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "title": self.title,
            "summary": self.summary,
            "intent": self.intent.as_dict(),
            "sections": [item.as_dict() for item in self.sections],
            "screenshot_markers": [
                item.as_dict() for item in self.screenshot_markers
            ],
            "safe_reasoning_summary": self.safe_reasoning_summary,
        }


@dataclass(frozen=True)
class MarkerReview:
    """A human decision and optional edit for one proposed screenshot marker."""

    marker_id: str
    approved: bool
    feedback: str | None = None
    content_brief: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "marker_id": self.marker_id,
            "approved": self.approved,
            "feedback": self.feedback,
            "content_brief": self.content_brief,
        }


@dataclass(frozen=True)
class DocumentReviewContext:
    """Structured human feedback passed from plan review into authoring."""

    marker_reviews: tuple[MarkerReview, ...] = ()
    user_feedback: str | None = None

    @property
    def approved_marker_ids(self) -> tuple[str, ...]:
        return tuple(item.marker_id for item in self.marker_reviews if item.approved)

    def as_dict(self) -> dict[str, object]:
        return {
            "marker_reviews": [item.as_dict() for item in self.marker_reviews],
            "user_feedback": self.user_feedback,
        }


@dataclass(frozen=True)
class AuthoredSection:
    """Polished prose for one stable planned section."""

    section_id: str
    heading: str
    prose: str
    marker_ids: tuple[str, ...] = ()
    # (marker_id, reader-facing caption) for the figures in this section.
    figure_captions: tuple[tuple[str, str], ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "section_id": self.section_id,
            "heading": self.heading,
            "prose": self.prose,
            "marker_ids": list(self.marker_ids),
            "figure_captions": dict(self.figure_captions),
        }


@dataclass(frozen=True)
class AuthoredDocument:
    """Second-pass document body; source transcript stays internal by default."""

    title: str
    summary: str
    sections: tuple[AuthoredSection, ...]
    safe_reasoning_summary: str | None = None
    include_transcript_appendix: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "title": self.title,
            "summary": self.summary,
            "sections": [item.as_dict() for item in self.sections],
            "safe_reasoning_summary": self.safe_reasoning_summary,
            "include_transcript_appendix": self.include_transcript_appendix,
        }


@dataclass(frozen=True)
class SessionAttempt:
    """One attempted action, including failed or only partially successful attempts."""

    action: str
    status: str
    result: str | None
    evidence: tuple[TranscriptEvidence, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "status": self.status,
            "result": self.result,
            "evidence": [item.as_dict() for item in self.evidence],
        }


@dataclass(frozen=True)
class SessionEvent:
    """A faithful chronological record of one meaningful interval in the session."""

    heading: str
    event_type: str
    what_happened: str
    start_segment_index: int
    end_segment_index: int
    start_timestamp: float
    end_timestamp: float
    transcript_evidence: tuple[TranscriptEvidence, ...]
    technical_details: tuple[str, ...] = ()
    commands: tuple[str, ...] = ()
    configuration_changes: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    issue: str | None = None
    attempts: tuple[SessionAttempt, ...] = ()
    outcome: str | None = None
    lessons_learned: tuple[str, ...] = ()
    future_guidance: tuple[str, ...] = ()
    unresolved_items: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "heading": self.heading,
            "event_type": self.event_type,
            "what_happened": self.what_happened,
            "start_segment_index": self.start_segment_index,
            "end_segment_index": self.end_segment_index,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "technical_details": list(self.technical_details),
            "commands": list(self.commands),
            "configuration_changes": list(self.configuration_changes),
            "errors": list(self.errors),
            "issue": self.issue,
            "attempts": [item.as_dict() for item in self.attempts],
            "outcome": self.outcome,
            "lessons_learned": list(self.lessons_learned),
            "future_guidance": list(self.future_guidance),
            "unresolved_items": list(self.unresolved_items),
            "transcript_evidence": [
                item.as_dict() for item in self.transcript_evidence
            ],
        }


@dataclass(frozen=True)
class CandidateDecisionTrace:
    """User-safe explanation of a screenshot decision.

    This is deliberately a short evidence summary, not model chain-of-thought.
    """

    rationale: str
    evidence: tuple[str, ...]
    visual_goal: str
    confidence_label: str

    def as_dict(self) -> dict[str, object]:
        return {
            "rationale": self.rationale,
            "evidence": list(self.evidence),
            "visual_goal": self.visual_goal,
            "confidence_label": self.confidence_label,
        }


@dataclass(frozen=True)
class ProcedureStep:
    """A complete documented action, independent of screenshot availability."""

    heading: str
    body: str
    transcript_excerpt: str
    timestamp: float

    def as_dict(self) -> dict[str, object]:
        return {
            "heading": self.heading,
            "body": self.body,
            "transcript_excerpt": self.transcript_excerpt,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class CandidateProposal:
    timestamp: float
    confidence: float
    reason: str
    heading: str
    body: str
    transcript_excerpt: str
    decision_trace: CandidateDecisionTrace | None = None
    anchor_segment_index: int | None = None
    window_start: float | None = None
    window_end: float | None = None
    step_index: int | None = None
    event_index: int | None = None
    visual_kind: str | None = None


@dataclass(frozen=True)
class LLMAnalysisResult:
    document_title: str
    document_summary: str
    process_overview: str
    workflow_phases: tuple[str, ...]
    candidates: tuple[CandidateProposal, ...]
    safe_reasoning_summary: str | None = None
    steps: tuple[ProcedureStep, ...] = ()
    events: tuple[SessionEvent, ...] = ()


@dataclass(frozen=True)
class FrameOption:
    label: str
    timestamp: float
    path: str


@dataclass(frozen=True)
class VisualSelection:
    candidate_index: int
    selected_label: str | None
    confidence: float
    rationale: str
    visible_evidence: str
