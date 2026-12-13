from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ProjectStatus(str, Enum):
    uploaded = "uploaded"
    queued = "queued"
    planning = "planning"
    analyzing = "analyzing"
    extracting = "extracting"
    plan_review = "plan_review"
    needs_review = "needs_review"
    drafting = "drafting"
    draft_review = "draft_review"
    draft_ready = "draft_ready"
    exporting = "exporting"
    complete = "complete"
    failed = "failed"


class CandidateStatus(str, Enum):
    suggested = "suggested"
    approved = "approved"
    approved_with_changes = "approved_with_changes"
    removed = "removed"


class CandidatePatchItem(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: str | None = None
    section_id: str | None = Field(default=None, max_length=120)
    timestamp: float = Field(ge=0)
    heading: str = Field(min_length=1, max_length=120)
    body: str = Field(min_length=1, max_length=3000)
    feedback: str = Field(default="", max_length=3000)
    status: CandidateStatus


class CandidatePatchRequest(BaseModel):
    candidates: list[CandidatePatchItem]


class CandidateDecisionTraceResponse(BaseModel):
    rationale: str
    evidence: list[str]
    visual_goal: str
    visual_evidence: str | None = None
    confidence_label: Literal["high", "medium", "low"]
    # Provenance of a planning-stage suggestion: planner | speaker_cue |
    # action_result | screen_change. Absent on older jobs.
    origin: str | None = None
    signals: list[str] = Field(default_factory=list)
    timing_note: str | None = None
    # Optional AI screenshot check: {verdict, noise_kind, shows}.
    triage: dict | None = None


class AnalysisTraceStageResponse(BaseModel):
    id: str
    label: str
    status: Literal["pending", "in_progress", "complete", "failed"]
    summary: str
    completed: int = Field(ge=0)
    total: int = Field(ge=0)


class AnalysisTraceResponse(BaseModel):
    notice: str
    process_overview: str | None
    workflow_phases: list[str]
    model_summary: str | None
    stages: list[AnalysisTraceStageResponse]


class CandidateResponse(BaseModel):
    id: str
    section_id: str | None = None
    event_index: int | None = None
    step_index: int | None = None
    timestamp: float
    confidence: float
    reason: str
    heading: str
    body: str
    feedback: str = ""
    transcript_excerpt: str
    decision_trace: CandidateDecisionTraceResponse | None = None
    screenshot_url: str | None
    status: CandidateStatus
    source: Literal["ai", "manual"]


class TranscriptEvidenceResponse(BaseModel):
    segment_index: int = Field(ge=0)
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str
    speaker: str | None = None


class SessionAttemptResponse(BaseModel):
    action: str
    status: str
    result: str | None = None
    evidence: list[TranscriptEvidenceResponse] = Field(default_factory=list)


class SessionEventResponse(BaseModel):
    heading: str
    event_type: str
    what_happened: str
    start_segment_index: int = Field(ge=0)
    end_segment_index: int = Field(ge=0)
    start_timestamp: float = Field(ge=0)
    end_timestamp: float = Field(ge=0)
    technical_details: list[str] = Field(default_factory=list)
    commands: list[str] = Field(default_factory=list)
    configuration_changes: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    issue: str | None = None
    attempts: list[SessionAttemptResponse] = Field(default_factory=list)
    outcome: str | None = None
    lessons_learned: list[str] = Field(default_factory=list)
    future_guidance: list[str] = Field(default_factory=list)
    unresolved_items: list[str] = Field(default_factory=list)
    transcript_evidence: list[TranscriptEvidenceResponse] = Field(default_factory=list)


class DraftSectionInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    section_id: str = Field(min_length=1, max_length=120)
    heading: str = Field(min_length=1, max_length=240)
    content: str = Field(default="", max_length=50000)
    marker_ids: list[str] = Field(default_factory=list)
    # Reader-facing figure captions by marker ID; omitted = keep the stored ones.
    figure_captions: dict[str, str] | None = None


class DraftUpdateRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=300)
    summary: str = Field(default="", max_length=5000)
    sections: list[DraftSectionInput] = Field(min_length=1, max_length=100)


class DraftRevisionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    instruction: str = Field(min_length=1, max_length=8000)


class ProjectUpdateRequest(BaseModel):
    """Job-level settings; only the fields sent are changed."""

    model_config = ConfigDict(str_strip_whitespace=True)

    glossary: str | None = Field(default=None, max_length=8000)
    budget_usd: float | None = Field(default=None, ge=0, le=10000)
    vision_triage: bool | None = None
    crop_enabled: bool | None = None
    detail_level: Literal["concise", "standard", "detailed"] | None = None
    session_type: str | None = Field(default=None, max_length=40)
    session_label: str | None = Field(default=None, max_length=200)


class ResuggestRequest(BaseModel):
    """Replace AI screenshot suggestions with a fresh set that follows an instruction."""

    model_config = ConfigDict(str_strip_whitespace=True)

    instruction: str = Field(min_length=3, max_length=2000)
    # Keep suggestions the reviewer already accepted (manual ones are always kept).
    keep_accepted: bool = True
    # Limit the redo to these plan sections; None or empty means every section.
    section_ids: list[str] | None = Field(default=None, max_length=60)


class ProjectResponse(BaseModel):
    id: str
    created_at: str | None = None
    updated_at: str | None = None
    status: ProjectStatus | str
    template: str
    name: str
    purpose: str
    audience: str | None = None
    additional_instructions: str | None = None
    video_filename: str
    transcript_filename: str
    video_url: str | None
    transcript_url: str | None = None
    title: str | None
    summary: str | None
    analysis_trace: AnalysisTraceResponse | None = None
    document_plan: dict | None = None
    revision_history: list[dict] = Field(default_factory=list)
    session_events: list[SessionEventResponse] = Field(default_factory=list)
    draft: dict | None
    docx_ready: bool
    pdf_ready: bool
    error: str | None
    candidates: list[CandidateResponse]
    # AI usage and estimated cost: first draft vs. later changes (see usage.py).
    cost: dict | None = None
    glossary: str | None = None
    budget_usd: float | None = None
    options: dict = Field(default_factory=dict)
    # Kind of session (built-in key or "other" + session_label) and depth.
    session_type: str | None = None
    session_label: str | None = None
    detail_level: str = "standard"
    # Shared-screen crop: {available, enabled, region} (None = never detected).
    crop: dict | None = None
    # Settled screens for prev/next navigation (None = recording never scanned).
    screen_changes: list[dict] | None = None
