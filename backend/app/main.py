from __future__ import annotations

import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from uuid import uuid4

import asyncio
import json as json_module

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import inspect
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace as dc_replace

from . import estimates, live, transcription, usage
from .config import get_settings
from .db import (
    append_usage,
    create_project,
    dump_json,
    get_project,
    init_db,
    list_candidates,
    list_projects as list_project_records,
    load_json,
    path_to_url,
    replace_ai_candidates,
    swap_ai_candidates,
    update_project,
    upsert_candidates,
)
from .document_generator import build_draft, convert_docx_to_pdf, generate_docx
from .frame_crop import CropRegion, detect_content_region, probe_video
from .glossary import apply_corrections, parse_glossary, prompt_lines
from .domain import (
    AuthoredDocument,
    AuthoredSection,
    CandidateDecisionTrace,
    CandidateProposal,
    DocumentIntent,
    DocumentPlan,
    DocumentReviewContext,
    FrameOption,
    MarkerReview,
    PlannedSection,
    SessionEvent,
    ScreenshotMarker,
    TranscriptSegment,
    TranscriptEvidence,
    VisualSelection,
)
from .llm import get_llm_provider
from .models import (
    CandidatePatchRequest,
    ProjectUpdateRequest,
    DraftRevisionRequest,
    DraftSectionInput,
    DraftUpdateRequest,
    ProjectResponse,
    ResuggestRequest,
)
from .screenshot_coverage import (
    CoverageConfig,
    MarkerEvidence,
    ScreenTimeline,
    apply_coverage,
    planner_screen_changes,
)
from .screenshots import extract_frame
from .templates import (
    BUILT_IN_TEMPLATES,
    DETAIL_LEVELS,
    OTHER_SESSION_TYPE,
    SESSION_TYPES,
    describe_session,
    normalize_detail_level,
    normalize_session_type,
    normalize_template,
)
from .transcript_parser import parse_transcript
from .visual_coverage import (
    VisualChange,
    VisualCoverageError,
    detect_visual_changes,
    merge_screenshot_moments,
)


settings = get_settings()
init_db()

_BUSY_STATUSES = frozenset(
    {"queued", "planning", "analyzing", "extracting", "drafting", "exporting", "suggesting"}
)
_APPROVED_MARKER_STATUSES = frozenset({"approved", "approved_with_changes"})

app = FastAPI(title="Enterprise Documentation Helper API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/assets", StaticFiles(directory=settings.projects_dir), name="assets")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/system")
def system_status() -> dict:
    """Read-only runtime diagnostics for the Settings page.

    Deliberately excludes every secret: only provider names, model names,
    tool availability, feature flags, and storage counters are reported.
    """

    from .document_generator import _find_libreoffice
    from .executables import find_ffmpeg

    llm: dict[str, object] = {"provider": settings.llm_provider}
    if settings.llm_provider == "openai":
        llm["planning_model"] = settings.openai_planning_model
        llm["authoring_model"] = settings.openai_authoring_model
        llm["configured"] = bool(settings.openai_api_key)
    elif settings.llm_provider == "azure_openai":
        llm["deployment"] = settings.azure_openai_deployment or None
        llm["configured"] = bool(
            settings.azure_openai_api_key and settings.azure_openai_endpoint
        )
    else:
        llm["configured"] = True  # the mock provider needs no credentials

    try:
        libreoffice_available = bool(_find_libreoffice())
    except RuntimeError:
        libreoffice_available = False

    records = list_project_records()
    data_bytes = 0
    if settings.data_dir.exists():
        data_bytes = sum(
            path.stat().st_size
            for path in settings.data_dir.rglob("*")
            if path.is_file()
        )

    return {
        "version": app.version,
        "llm": llm,
        "tools": {
            "ffmpeg": bool(find_ffmpeg(shutil.which("ffmpeg"))),
            "libreoffice": libreoffice_available,
        },
        "features": {
            "visual_scene_detection": settings.visual_scene_detection_enabled,
            "visual_review": settings.visual_review_enabled,
            "screenshot_coverage": settings.screenshot_coverage_enabled,
            "auto_crop": settings.auto_crop_enabled,
            "vision_triage": settings.llm_provider == "openai" and bool(settings.openai_api_key),
        },
        "transcription": {
            "available": settings.llm_provider == "openai" and bool(settings.openai_api_key),
            "model": settings.openai_transcription_model,
            "timestamps": (
                "segment"
                if settings.openai_transcription_model in transcription.VERBOSE_TIMESTAMP_MODELS
                else "chunk"
            ),
            "per_minute_usd": (usage.rate_for(settings.openai_transcription_model) or {}).get(
                "per_minute"
            ),
        },
        "pricing": usage.pricing_overview(
            {
                "planning": (
                    settings.openai_planning_model
                    if settings.llm_provider == "openai"
                    else settings.azure_openai_deployment
                    if settings.llm_provider == "azure_openai"
                    else ""
                ),
                "authoring": (
                    settings.openai_authoring_model
                    if settings.llm_provider == "openai"
                    else settings.azure_openai_deployment
                    if settings.llm_provider == "azure_openai"
                    else ""
                ),
            }
        ),
        "storage": {
            "jobs": len(records),
            "completed": sum(1 for item in records if item.get("status") == "complete"),
            "data_bytes": data_bytes,
        },
    }


@app.get("/templates")
def templates() -> dict[str, dict[str, str]]:
    return BUILT_IN_TEMPLATES


@app.get("/session-types")
def session_types() -> dict:
    """Kinds of session and levels of detail the models are told about."""

    return {
        "session_types": SESSION_TYPES,
        "other": OTHER_SESSION_TYPE,
        "detail_levels": {
            key: {"label": value["label"], "summary": value["summary"]}
            for key, value in DETAIL_LEVELS.items()
        },
    }


@app.get("/projects", response_model=list[ProjectResponse])
def projects() -> list[ProjectResponse]:
    """List documentation jobs for the workspace dashboard."""

    return [_project_response(project) for project in list_project_records()]


@app.post("/projects", response_model=ProjectResponse)
async def upload_project(
    video: UploadFile = File(...),
    transcript: UploadFile | None = File(None),
    template: str = Form("purpose_led"),
    name: str = Form(""),
    purpose: str = Form("Create clear documentation from this recording."),
    audience: str = Form(""),
    additional_instructions: str = Form(""),
    glossary: str = Form(""),
    budget_usd: float | None = Form(None),
    vision_triage: bool = Form(False),
    session_type: str = Form(""),
    session_label: str = Form(""),
    detail_level: str = Form("standard"),
) -> ProjectResponse:
    session_key, session_text = _validated_session(session_type, session_label)
    if transcript is None and not _transcription_available():
        raise HTTPException(
            status_code=422,
            detail=(
                "Attach a timestamped transcript. Automatic transcription needs "
                "LLM_PROVIDER=openai with an API key."
            ),
        )
    project_id = uuid4().hex
    project_dir = settings.projects_dir / project_id
    upload_dir = project_dir / "uploads"
    video_dir = upload_dir / "video"
    transcript_dir = upload_dir / "transcript"
    video_dir.mkdir(parents=True, exist_ok=True)
    transcript_dir.mkdir(parents=True, exist_ok=True)

    video_name = safe_filename(video.filename or "recording.mp4")
    video_path = video_dir / video_name
    _persist_upload(video, video_path)
    if transcript is not None:
        transcript_name = safe_filename(transcript.filename or "transcript.vtt")
        transcript_path: Path | str = transcript_dir / transcript_name
        _persist_upload(transcript, Path(transcript_path))
    else:
        # Filled in by automatic transcription when planning starts.
        transcript_name, transcript_path = "", ""

    project = create_project(
        {
            "id": project_id,
            "template": normalize_template(template),
            "name": name.strip() or Path(video_name).stem.replace("_", " ").strip(),
            "purpose": purpose.strip()
            or "Create clear documentation from this recording.",
            "audience": audience.strip() or None,
            "additional_instructions": additional_instructions.strip() or None,
            "video_filename": video_name,
            "transcript_filename": transcript_name,
            "video_path": str(video_path),
            "transcript_path": str(transcript_path),
        }
    )
    project = update_project(
        project_id,
        glossary=glossary.strip()[:8000] or None,
        budget_usd=budget_usd if budget_usd and budget_usd > 0 else None,
        options_json=dump_json({"vision_triage": bool(vision_triage)}),
        session_type=session_key,
        session_label=session_text,
        detail_level=normalize_detail_level(detail_level),
    )
    return _project_response(project)


@app.post("/projects/{project_id}/analyze", response_model=ProjectResponse)
def analyze_project(project_id: str, background_tasks: BackgroundTasks) -> ProjectResponse:
    project = _require_project(project_id)
    if project["status"] in _BUSY_STATUSES:
        return _project_response(project)
    _enforce_budget(project, "plan_usd", "plan the document")
    update_project(
        project_id,
        status="queued",
        error=None,
        analysis_trace_json=dump_json(_new_analysis_trace()),
    )
    background_tasks.add_task(_plan_project_job, project_id)
    return _project_response(get_project(project_id))


@app.get("/projects/{project_id}", response_model=ProjectResponse)
def read_project(project_id: str) -> ProjectResponse:
    return _project_response(_require_project(project_id))


@app.patch("/projects/{project_id}/candidates", response_model=ProjectResponse)
def patch_candidates(project_id: str, payload: CandidatePatchRequest) -> ProjectResponse:
    project = _require_project(project_id)
    _reject_busy_mutation(project, "edit screenshots")
    screenshot_dir = settings.projects_dir / project_id / "screenshots"
    current_by_id = {candidate["id"]: candidate for candidate in list_candidates(project_id)}
    procedure_steps = load_json(project.get("procedure_steps_json"), [])
    if not isinstance(procedure_steps, list):
        procedure_steps = []
    session_events = load_json(project.get("session_events_json"), [])
    if not isinstance(session_events, list):
        session_events = []
    plan_value = load_json(project.get("document_plan_json"), {})
    planned_section_ids = {
        str(section.get("section_id"))
        for section in (
            plan_value.get("sections", []) if isinstance(plan_value, dict) else []
        )
        if isinstance(section, dict) and section.get("section_id")
    }
    procedure_steps_changed = False
    candidate_records: list[dict] = []
    staged_paths: list[Path] = []
    replaced_paths: list[Path] = []
    try:
        for item in payload.candidates:
            candidate_id = item.id or uuid4().hex
            current = current_by_id.get(candidate_id)
            section_id = (
                item.section_id
                or (current.get("section_id") if current else None)
                or _plan_section_id_for_timestamp(item.timestamp, plan_value)
            )
            if planned_section_ids and section_id not in planned_section_ids:
                raise HTTPException(
                    status_code=422,
                    detail="Every screenshot marker must belong to a current plan section.",
                )
            screenshot_path = current["screenshot_path"] if current else None
            timestamp_changed = current is None or abs(current["timestamp"] - item.timestamp) > 0.01

            if current and (
                current["heading"] != item.heading or current["body"] != item.body
            ):
                step_index = current.get("step_index")
                if (
                    isinstance(step_index, int)
                    and not isinstance(step_index, bool)
                    and 0 <= step_index < len(procedure_steps)
                    and isinstance(procedure_steps[step_index], dict)
                ):
                    procedure_steps[step_index]["heading"] = item.heading
                    procedure_steps[step_index]["body"] = item.body
                    procedure_steps_changed = True

            if item.status == "removed" and timestamp_changed:
                # Do not retain a frame captured at a different timestamp. If the
                # item is approved later, the correct frame will be extracted then.
                screenshot_path = None
            elif item.status != "removed" and (not screenshot_path or timestamp_changed):
                staged_path = (
                    screenshot_dir
                    / f"review-{uuid4().hex}.staged.jpg"
                )
                staged_paths.append(staged_path)
                extracted_path = Path(
                    _extract_frame(
                        _active_crop(project), project["video_path"], item.timestamp, staged_path
                    )
                )
                if extracted_path != staged_path:
                    staged_paths.append(extracted_path)
                screenshot_path = str(extracted_path)

            if current and current.get("screenshot_path") != screenshot_path:
                current_path = current.get("screenshot_path")
                if current_path:
                    replaced_paths.append(Path(current_path))

            event_index = current.get("event_index") if current else None
            step_index = current.get("step_index") if current else None
            if session_events and (current is None or timestamp_changed):
                event_index = _persisted_event_index_for_timestamp(
                    item.timestamp, session_events
                )
                # Procedure steps are derived one-to-one from session events for
                # faithful-record projects, so keep the compatibility link aligned.
                step_index = event_index

            candidate_records.append(
                {
                    "id": candidate_id,
                    "project_id": project_id,
                    "section_id": section_id,
                    "event_index": event_index,
                    "step_index": step_index,
                    "timestamp": item.timestamp,
                    "confidence": current["confidence"] if current else 1.0,
                    "reason": current["reason"] if current else "User-added screenshot.",
                    "decision_trace_json": (
                        current.get("decision_trace_json")
                        if current
                        else dump_json(
                            {
                                "rationale": "This screenshot was added manually during review.",
                                "evidence": [],
                                "visual_goal": "Capture the user-selected video state.",
                                "confidence_label": "high",
                            }
                        )
                    ),
                    "heading": item.heading,
                    "body": item.body,
                    "user_feedback": item.feedback,
                    "transcript_excerpt": current["transcript_excerpt"] if current else "",
                    "screenshot_path": screenshot_path,
                    "status": item.status.value,
                    "source": current["source"] if current else "manual",
                }
            )

        project_updates = {
            "status": (
                "plan_review" if project.get("document_plan_json") else "needs_review"
            ),
            "error": None,
            "docx_path": None,
            "pdf_path": None,
        }
        # New staged jobs retain the current document when the user returns to
        # screenshot review. The authoring pass can then update only affected
        # sections instead of destroying human edits. Legacy jobs keep their old
        # invalidation behavior.
        if not project.get("document_plan_json"):
            project_updates["draft_json"] = None
        if procedure_steps_changed:
            project_updates["procedure_steps_json"] = dump_json(procedure_steps)
        upsert_candidates(
            project_id,
            candidate_records,
            project_updates=project_updates,
        )
    except HTTPException:
        _cleanup_frame_paths(screenshot_dir, staged_paths, [])
        raise
    except Exception as exc:
        _cleanup_frame_paths(screenshot_dir, staged_paths, [])
        message = _error_message(exc)
        raise HTTPException(status_code=500, detail=message) from exc

    patched_ids = {record["id"] for record in candidate_records}
    retained_paths = [
        Path(path)
        for path in (
            [
                record.get("screenshot_path")
                for record in candidate_records
            ]
            + [
                candidate.get("screenshot_path")
                for candidate_id, candidate in current_by_id.items()
                if candidate_id not in patched_ids
            ]
        )
        if path
    ]
    _cleanup_frame_paths(screenshot_dir, replaced_paths, retained_paths)
    return _project_response(get_project(project_id))


@app.post("/projects/{project_id}/draft", response_model=ProjectResponse)
def create_draft(
    project_id: str, background_tasks: BackgroundTasks = None  # type: ignore[assignment]
) -> ProjectResponse:
    project = _require_project(project_id)
    _reject_busy_mutation(project, "build a draft")
    if project.get("purpose") and not project.get("document_plan_json"):
        raise HTTPException(
            status_code=409,
            detail="Create and review the document plan before drafting.",
        )
    if project.get("document_plan_json"):
        candidates = list_candidates(project_id)
        _require_resolved_markers(candidates)
        _enforce_budget(project, "authoring", "write the draft")
        update_project(
            project_id,
            status="drafting",
            error=None,
            docx_path=None,
            pdf_path=None,
        )
        live.begin(project_id)
        if background_tasks is None:
            _author_project_job(project_id)
        else:
            background_tasks.add_task(_author_project_job, project_id)
        return _project_response(get_project(project_id))

    # Compatibility path for projects created before staged document plans.
    candidates = list_candidates(project_id)
    draft = build_draft(project, candidates)
    update_project(
        project_id,
        status="draft_ready",
        title=draft["title"],
        summary=draft["summary"],
        draft_json=dump_json(draft),
        docx_path=None,
        pdf_path=None,
        error=None,
    )
    return _project_response(get_project(project_id))


@app.patch("/projects/{project_id}/draft", response_model=ProjectResponse)
def save_draft(project_id: str, payload: DraftUpdateRequest) -> ProjectResponse:
    """Persist the human-edited working document without another model call."""

    project = _require_project(project_id)
    _reject_busy_mutation(project, "edit the draft")
    if not project.get("document_plan_json"):
        raise HTTPException(status_code=409, detail="This project has no editable plan.")
    current = load_json(project.get("draft_json"), {})
    if project.get("status") not in {"draft_review", "complete"} or not isinstance(
        current.get("sections") if isinstance(current, dict) else None, list
    ):
        raise HTTPException(
            status_code=409,
            detail="Generate the document from the reviewed plan before editing it.",
        )
    candidates = list_candidates(project_id)
    _require_resolved_markers(candidates)
    _validate_draft_sections(
        payload.sections,
        load_json(project.get("document_plan_json"), {}),
        candidates,
    )
    stored_captions = {
        str(item.get("section_id")): item.get("figure_captions") or {}
        for item in current.get("sections") or []
        if isinstance(item, dict)
    }
    sections = []
    for section in payload.sections:
        value = section.model_dump()
        captions = (
            section.figure_captions
            if section.figure_captions is not None
            else stored_captions.get(section.section_id, {})
        )
        value["figure_captions"] = {
            str(key): str(text).strip()[:160]
            for key, text in (captions or {}).items()
            if str(key) in set(section.marker_ids) and str(text).strip()
        }
        sections.append(value)
    draft = {
        "schema_version": 2,
        "documentation_mode": "authored_document",
        "title": payload.title,
        "summary": payload.summary,
        "sections": sections,
        "safe_reasoning_summary": (
            current.get("safe_reasoning_summary")
            if isinstance(current, dict)
            else None
        ),
        "include_transcript_appendix": False,
    }
    history = load_json(project.get("revision_history_json"), [])
    if not isinstance(history, list):
        history = []
    history.append(
        _revision_entry(
            "human_edit",
            "Saved edits in the document workspace.",
            draft,
        )
    )
    update_project(
        project_id,
        status="draft_review",
        title=draft["title"],
        summary=draft["summary"],
        draft_json=dump_json(draft),
        revision_history_json=dump_json(history),
        docx_path=None,
        pdf_path=None,
        error=None,
    )
    return _project_response(get_project(project_id))


@app.post("/projects/{project_id}/draft/revise", response_model=ProjectResponse)
def revise_draft(
    project_id: str,
    payload: DraftRevisionRequest,
    background_tasks: BackgroundTasks,
) -> ProjectResponse:
    project = _require_project(project_id)
    _reject_busy_mutation(project, "revise the draft")
    if not project.get("draft_json") or not project.get("document_plan_json"):
        raise HTTPException(status_code=409, detail="Generate a draft before requesting changes.")
    if project.get("status") not in {"draft_review", "complete"}:
        raise HTTPException(
            status_code=409,
            detail="Rebuild the document from the latest reviewed markers before revising it.",
        )
    _require_resolved_markers(list_candidates(project_id))
    _enforce_budget(project, "revision", "apply this change")
    update_project(
        project_id,
        status="drafting",
        error=None,
        docx_path=None,
        pdf_path=None,
    )
    live.begin(project_id)
    background_tasks.add_task(_revise_project_job, project_id, payload.instruction)
    return _project_response(get_project(project_id))


@app.get("/projects/{project_id}/live")
async def live_events(project_id: str) -> StreamingResponse:
    """Server-sent events relaying the model's writing progress in real time."""

    channel = live.channel(project_id)

    async def generator():
        if channel is None:
            yield 'data: {"type": "idle"}\n\n'
            return
        seen_version = 0
        # ~30 minutes at a 150 ms cadence — far beyond any single model call.
        for _ in range(12000):
            if channel.version != seen_version:
                seen_version = channel.version
                if channel.terminal is not None:
                    yield f"data: {json_module.dumps(channel.terminal)}\n\n"
                    return
                if channel.latest is not None:
                    yield f"data: {json_module.dumps(channel.latest)}\n\n"
            await asyncio.sleep(0.15)
        yield 'data: {"type": "timeout"}\n\n'

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/projects/{project_id}/export", response_model=ProjectResponse)
def export_project(project_id: str) -> ProjectResponse:
    project = _require_project(project_id)
    _reject_busy_mutation(project, "export documentation")
    if project.get("purpose") and not project.get("document_plan_json"):
        raise HTTPException(
            status_code=409,
            detail="Create and review the document plan before exporting.",
        )
    if project.get("document_plan_json"):
        if project.get("status") not in {"draft_review", "complete"}:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Generate the document from the latest reviewed markers before exporting."
                ),
            )
        _require_resolved_markers(list_candidates(project_id))
        current_draft = load_json(project.get("draft_json"), None)
        if not isinstance(current_draft, dict) or not isinstance(
            current_draft.get("sections"), list
        ):
            raise HTTPException(
                status_code=409,
                detail="Generate and review the authored document before exporting.",
            )
    export_dir = settings.projects_dir / project_id / "exports"
    export_id = uuid4().hex
    docx_path = export_dir / f"documentation-{export_id}.docx"
    pdf_path: Path | None = None
    previous_status = project["status"]
    previous_docx = project.get("docx_path")
    previous_pdf = project.get("pdf_path")
    try:
        update_project(
            project_id,
            status="exporting",
            error=None,
            docx_path=None,
            pdf_path=None,
        )
        # Rebuild from authoritative events/transcript/candidates on every export.
        # This upgrades legacy cached drafts and guarantees that candidate edits and
        # newly persisted full-session fields cannot be omitted from the files.
        candidates = list_candidates(project_id)
        draft = build_draft(project, candidates)
        generate_docx(draft, docx_path)
        pdf_path = convert_docx_to_pdf(docx_path, export_dir)
        update_project(
            project_id,
            status="complete",
            title=draft["title"],
            summary=draft["summary"],
            draft_json=dump_json(draft),
            docx_path=str(docx_path),
            pdf_path=str(pdf_path),
            error=None,
        )
    except Exception as exc:
        message = _error_message(exc)
        _cleanup_export_paths(export_dir, [docx_path, pdf_path])
        update_project(
            project_id,
            status=previous_status,
            docx_path=previous_docx,
            pdf_path=previous_pdf,
            error=message,
        )
        raise HTTPException(status_code=500, detail=message) from exc

    _cleanup_export_paths(
        export_dir,
        [
            Path(previous_docx) if previous_docx else None,
            Path(previous_pdf) if previous_pdf else None,
            *[
                path
                for path in (export_dir.iterdir() if export_dir.exists() else ())
                if path.is_file()
                and path.name.startswith("documentation")
                and path.suffix.lower() in {".docx", ".pdf"}
            ],
        ],
        retained=[docx_path, pdf_path],
    )
    return _project_response(get_project(project_id))


@app.get("/projects/{project_id}/exports/{file_type}")
def download_export(project_id: str, file_type: str) -> FileResponse:
    project = _require_project(project_id)
    if file_type == "docx":
        path = project["docx_path"]
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    elif file_type == "pdf":
        path = project["pdf_path"]
        media_type = "application/pdf"
    else:
        raise HTTPException(status_code=404, detail="Unknown export type.")

    if not path or not Path(path).exists():
        raise HTTPException(status_code=404, detail="Export file is not ready.")
    return FileResponse(path, media_type=media_type, filename=f"documentation.{file_type}")


@app.patch("/projects/{project_id}", response_model=ProjectResponse)
def update_project_settings(project_id: str, payload: ProjectUpdateRequest) -> ProjectResponse:
    """Edit job-level settings: glossary, AI budget, screenshot check, cropping."""

    project = _require_project(project_id)
    fields = payload.model_fields_set
    updates: dict = {}
    if "glossary" in fields:
        updates["glossary"] = (payload.glossary or "").strip()[:8000] or None
    if "budget_usd" in fields:
        updates["budget_usd"] = (
            payload.budget_usd if payload.budget_usd and payload.budget_usd > 0 else None
        )
    if "vision_triage" in fields:
        options = _options(project)
        options["vision_triage"] = bool(payload.vision_triage)
        updates["options_json"] = dump_json(options)
    if "detail_level" in fields and payload.detail_level:
        updates["detail_level"] = normalize_detail_level(payload.detail_level)
    if "session_type" in fields or "session_label" in fields:
        key, text = _validated_session(
            payload.session_type if "session_type" in fields else project.get("session_type"),
            payload.session_label if "session_label" in fields else project.get("session_label"),
        )
        updates["session_type"] = key
        updates["session_label"] = text
    if updates:
        update_project(project_id, **updates)
    if "crop_enabled" in fields:
        _reject_busy_mutation(project, "change screenshot cropping")
        state = load_json(project.get("crop_json"), None)
        state = state if isinstance(state, dict) else {}
        if payload.crop_enabled and CropRegion.from_dict(state.get("region")) is None:
            raise HTTPException(
                status_code=409,
                detail="No shared-screen region was found for this recording, so there is nothing to crop to.",
            )
        if bool(state.get("enabled")) != bool(payload.crop_enabled):
            state["enabled"] = bool(payload.crop_enabled)
            update_project(project_id, crop_json=dump_json(state))
            _reextract_frames(project_id)
    return _project_response(get_project(project_id))


@app.post("/projects/{project_id}/screen-scan", response_model=ProjectResponse)
def scan_project_screens(project_id: str) -> ProjectResponse:
    """Find the shared screen and screen changes for a job planned before they existed."""

    project = _require_project(project_id)
    _reject_busy_mutation(project, "scan the recording")
    previous = _active_crop(project)
    crop_state = _detect_crop_state(project)
    crop = _crop_from_state(crop_state)
    try:
        result = detect_visual_changes(
            project["video_path"],
            sample_interval_seconds=_setting("visual_scene_sample_interval", 2.0),
            scene_threshold=_setting("visual_scene_threshold", 0.035),
            minimum_spacing_seconds=0.0,
            max_points=5000,
            **({"crop": crop} if crop is not None else {}),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Could not scan the recording: {_error_message(exc)}"
        ) from exc
    update_project(
        project_id,
        crop_json=dump_json(crop_state) if crop_state else None,
        screen_timeline_json=_timeline_json(result.changes, result.diagnostics.duration_seconds),
    )
    if (crop.as_dict() if crop else None) != (previous.as_dict() if previous else None):
        _reextract_frames(project_id)
    return _project_response(get_project(project_id))


@app.post("/projects/{project_id}/triage", response_model=ProjectResponse)
def triage_project_screenshots(project_id: str) -> ProjectResponse:
    """Run the optional AI screenshot check on this job's suggested frames."""

    project = _require_project(project_id)
    _reject_busy_mutation(project, "check screenshots")
    provider = get_llm_provider()
    if not getattr(provider, "supports_frame_triage", False):
        raise HTTPException(
            status_code=409,
            detail="The screenshot check needs LLM_PROVIDER=openai (a model with image input).",
        )
    _enforce_budget(project, "vision_triage", "check the screenshots", force_triage=True)
    targets = [
        item
        for item in list_candidates(project_id)
        if item.get("source") == "ai"
        and item.get("screenshot_path")
        and item.get("status") != "removed"
    ]
    if targets:
        phase = (
            "changes"
            if usage.first_draft_exists(load_json(project.get("revision_history_json"), []))
            else "first_draft"
        )
        try:
            updated = _triage_records(
                project_id, provider, targets, None, phase=phase, edit_briefs=True, raise_errors=True
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"The screenshot check failed: {_error_message(exc)}"
            ) from exc
        upsert_candidates(project_id, updated)
    return _project_response(get_project(project_id))


@app.post("/projects/{project_id}/resuggest", response_model=ProjectResponse)
def resuggest_screenshots(
    project_id: str,
    payload: ResuggestRequest,
    background_tasks: BackgroundTasks = None,  # type: ignore[assignment]
) -> ProjectResponse:
    """Replace AI screenshot suggestions with a fresh set that follows an instruction.

    The outline stays as reviewed. Manual screenshots are always kept, and
    accepted suggestions too unless ``keep_accepted`` is false.
    """

    project = _require_project(project_id)
    _reject_busy_mutation(project, "redo the screenshot suggestions")
    plan_value = load_json(project.get("document_plan_json"), None)
    sections = plan_value.get("sections") if isinstance(plan_value, dict) else None
    if not sections:
        raise HTTPException(
            status_code=409,
            detail="This job has no document plan yet, so there is nothing to redo.",
        )
    known = {str(item.get("section_id")) for item in sections if isinstance(item, dict)}
    section_ids = list(dict.fromkeys(item for item in payload.section_ids or [] if item))
    unknown = [item for item in section_ids if item not in known]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown plan section: {', '.join(unknown[:3])}.",
        )
    _enforce_budget(project, "resuggest", "redo the screenshot suggestions")
    request = {
        "id": uuid4().hex[:10],
        "instruction": payload.instruction,
        "keep_accepted": payload.keep_accepted,
        "section_ids": section_ids,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "previous_status": project.get("status"),
    }
    options = _options(project)
    options["resuggest"] = request
    update_project(project_id, status="suggesting", options_json=dump_json(options))
    if background_tasks is None:
        _resuggest_job(project_id, request)
    else:
        background_tasks.add_task(_resuggest_job, project_id, request)
    return _project_response(get_project(project_id))


@app.get("/projects/{project_id}/estimate")
def project_estimate(project_id: str) -> dict:
    """Estimated cost of each AI step for this job, plus budget status."""

    return _estimate_for_project(_require_project(project_id))


@app.post("/estimate")
async def estimate_new_job(
    transcript: UploadFile | None = File(None),
    duration_seconds: float = Form(0.0),
    vision_triage: bool = Form(False),
    detail_level: str = Form("standard"),
) -> dict:
    """Estimate a job before uploading the recording (transcript is small)."""

    segments = None
    if transcript is not None:
        suffix = Path(transcript.filename or "transcript.vtt").suffix or ".vtt"
        scratch = settings.data_dir / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=scratch, suffix=suffix, delete=False) as handle:
            shutil.copyfileobj(transcript.file, handle)
            temporary = Path(handle.name)
        try:
            segments = parse_transcript(temporary)
        except Exception as exc:
            raise HTTPException(
                status_code=422, detail=f"Could not read the transcript: {_error_message(exc)}"
            ) from exc
        finally:
            temporary.unlink(missing_ok=True)
    return estimates.estimate_job(
        provider=_setting("llm_provider", "mock"),
        models=_model_roles(),
        segments=segments,
        duration_seconds=duration_seconds or None,
        needs_transcription=transcript is None,
        vision_triage=vision_triage,
        history=_usage_history(),
        detail_level=normalize_detail_level(detail_level),
    )


def _plan_project_job(project_id: str) -> None:
    """Build a transcript-only plan and one review frame per proposed marker.

    This is the default collaborative workflow. It intentionally does not run
    scene detection, extract alternative frames, or send images to an LLM. The
    human reviews the proposed moments against the video before any prose is
    authored.
    """

    trace = _new_plan_trace()
    screenshot_dir = settings.projects_dir / project_id / "screenshots"
    staged_paths: list[Path] = []
    previous_ai_paths: list[Path] = []
    try:
        project = update_project(
            project_id,
            status="planning",
            error=None,
            analysis_trace_json=dump_json(trace),
        )
        usage_phase = (
            "changes"
            if usage.first_draft_exists(
                load_json(project.get("revision_history_json"), [])
            )
            else "first_draft"
        )
        project, segments = _prepare_transcript(project_id, project, trace, usage_phase)
        _set_trace_stage(
            trace,
            "screens",
            "in_progress",
            "Finding the shared screen and where it changes (local FFmpeg, no AI cost).",
        )
        update_project(project_id, analysis_trace_json=dump_json(trace))
        crop_state = _detect_crop_state(project)
        crop = _crop_from_state(crop_state)
        screen_changes, video_duration = _scan_screen_changes(
            project["video_path"], trace, crop
        )
        if crop is not None:
            stage = next(item for item in trace["stages"] if item["id"] == "screens")
            stage["summary"] += (
                f" Screenshots are cropped to the shared screen ({crop.width}x{crop.height})."
            )
        _set_trace_stage(
            trace,
            "model",
            "in_progress",
            "Creating a purpose-led outline and screenshot suggestions from the transcript"
            + (" and the screen-change timeline." if screen_changes else "."),
        )
        update_project(project_id, analysis_trace_json=dump_json(trace))

        intent = _intent_for_project(project)
        provider = get_llm_provider()
        with usage.capture() as usage_calls:
            try:
                planned = _call_plan_document(
                    provider, segments, intent, project.get("template"), screen_changes
                )
            except Exception:
                _persist_usage(project_id, "planning", usage_calls, phase=usage_phase, succeeded=False)
                raise
        _persist_usage(project_id, "planning", usage_calls, phase=usage_phase, succeeded=True)
        plan = _scope_plan_marker_ids(planned, project_id)
        trace["process_overview"] = plan.summary
        trace["workflow_phases"] = [section.title for section in plan.sections]
        trace["model_summary"] = plan.safe_reasoning_summary
        _set_trace_stage(
            trace,
            "model",
            "complete",
            f"Proposed {len(plan.sections)} document sections for human review.",
            completed=1,
            total=1,
        )
        marker_evidence: dict[str, MarkerEvidence] = {}
        if _setting("screenshot_coverage_enabled", True):
            coverage = apply_coverage(
                plan,
                segments,
                screen_changes,
                duration=video_duration,
                id_prefix=f"{project_id}:",
                config=_coverage_config(project),
            )
            plan = coverage.plan
            marker_evidence = coverage.evidence
            selection_summary = _coverage_summary(coverage.stats)
        else:
            selection_summary = (
                f"Suggested {len(plan.screenshot_markers)} transcript-grounded video moments."
            )
        _set_trace_stage(
            trace,
            "selection",
            "complete",
            selection_summary,
            completed=len(plan.screenshot_markers),
            total=len(plan.screenshot_markers),
        )
        _set_trace_stage(
            trace,
            "frames",
            "in_progress",
            "Capturing one review image for each suggested moment.",
            completed=0,
            total=len(plan.screenshot_markers),
        )
        update_project(
            project_id,
            status="extracting",
            analysis_trace_json=dump_json(trace),
        )

        existing_candidates = list_candidates(project_id)
        previous_ai_paths = [
            Path(item["screenshot_path"])
            for item in existing_candidates
            if item.get("source") == "ai" and item.get("screenshot_path")
        ]
        plan_payload = plan.as_dict()
        manual_section_links = {
            item["id"]: _plan_section_id_for_timestamp(
                float(item.get("timestamp") or 0), plan_payload
            )
            for item in existing_candidates
            if item.get("source") == "manual"
        }
        section_titles = {section.section_id: section.title for section in plan.sections}
        records: list[dict] = []
        frame_errors: list[str] = []
        for index, marker in enumerate(plan.screenshot_markers, start=1):
            screenshot_path: str | None = None
            staged_path = screenshot_dir / f"plan-{uuid4().hex}.jpg"
            try:
                screenshot_path = str(
                    _extract_frame(crop, project["video_path"], marker.timestamp, staged_path)
                )
                staged_paths.append(Path(screenshot_path))
            except Exception as exc:
                frame_errors.append(
                    f"{marker.marker_id}: {_error_message(exc)}"
                )

            marker_info = marker_evidence.get(marker.marker_id) or MarkerEvidence(
                origin="planner", confidence=0.75
            )
            records.append(
                _suggestion_record(
                    project_id, marker, marker_info, section_titles, screenshot_path
                )
            )
            _set_trace_stage(
                trace,
                "frames",
                "in_progress",
                f"Captured {index - len(frame_errors)} of {len(plan.screenshot_markers)} review images.",
                completed=index,
                total=len(plan.screenshot_markers),
            )

        _set_trace_stage(
            trace,
            "frames",
            "complete",
            (
                f"Captured {len(plan.screenshot_markers) - len(frame_errors)} review images."
                + (
                    f" {len(frame_errors)} can be retried or moved during review."
                    if frame_errors
                    else ""
                )
            ),
            completed=len(plan.screenshot_markers),
            total=len(plan.screenshot_markers),
        )
        if _options(project).get("vision_triage"):
            records = _triage_records(
                project_id, provider, records, trace, phase=usage_phase, edit_briefs=True
            )
        else:
            _set_trace_stage(
                trace,
                "vision",
                "complete",
                "No image-analysis call was made; the human validates every proposed frame.",
                completed=0,
                total=0,
            )

        replace_ai_candidates(
            project_id,
            records,
            manual_section_links=manual_section_links,
            project_updates={
                "status": "plan_review",
                "title": plan.title,
                "summary": plan.summary,
                "document_plan_json": dump_json(plan_payload),
                "draft_json": None,
                "session_events_json": None,
                "procedure_steps_json": None,
                "analysis_trace_json": dump_json(trace),
                "error": None,
                "docx_path": None,
                "pdf_path": None,
                "crop_json": dump_json(crop_state) if crop_state else None,
                "screen_timeline_json": _timeline_json(screen_changes, video_duration),
            },
        )
        _cleanup_frame_paths(screenshot_dir, previous_ai_paths, staged_paths)
    except Exception as exc:
        _cleanup_frame_paths(screenshot_dir, staged_paths, [])
        _fail_active_trace_stage(trace)
        update_project(
            project_id,
            status="failed",
            error=_error_message(exc),
            analysis_trace_json=dump_json(trace),
        )


def _resuggest_job(project_id: str, request: dict) -> None:
    """Ask the model for a new set of screenshots and swap them in atomically."""

    screenshot_dir = settings.projects_dir / project_id / "screenshots"
    staged_paths: list[Path] = []
    project = get_project(project_id)
    restore_status = request.get("previous_status") or "plan_review"
    if restore_status in _BUSY_STATUSES:
        restore_status = "plan_review"
    instruction = str(request.get("instruction") or "")
    usage_phase = (
        "changes"
        if usage.first_draft_exists(load_json(project.get("revision_history_json"), []))
        else "first_draft"
    )
    try:
        segments = _load_segments(project)
        plan_value = load_json(project.get("document_plan_json"), {})
        plan = _with_current_glossary(_document_plan_from_dict(plan_value), project)
        candidates = list_candidates(project_id)
        scope_ids = set(request.get("section_ids") or ())
        keep_accepted = bool(request.get("keep_accepted", True))

        def is_replaced(item: dict) -> bool:
            if item.get("source") != "ai":
                return False
            if scope_ids and item.get("section_id") not in scope_ids:
                return False
            return not (keep_accepted and item.get("status") in _APPROVED_MARKER_STATUSES)

        replaced = [item for item in candidates if is_replaced(item)]
        replaced_ids = {item["id"] for item in replaced}
        default_section = plan.sections[0].section_id
        kept_markers = [
            ScreenshotMarker(
                marker_id=item["id"],
                section_id=str(item.get("section_id") or default_section),
                timestamp=float(item.get("timestamp") or 0),
                window_start=float(item.get("timestamp") or 0),
                window_end=float(item.get("timestamp") or 0),
                rationale=str(item.get("reason") or ""),
                nearby_transcript=(),
                content_brief=str(item.get("body") or ""),
            )
            for item in candidates
            if item["id"] not in replaced_ids and item.get("status") != "removed"
        ]
        stored = _stored_timeline(project)
        changes, duration = stored if stored is not None else ((), None)
        provider = get_llm_provider()
        with usage.capture() as calls:
            try:
                proposed = provider.suggest_markers(
                    segments,
                    plan,
                    instruction,
                    screen_changes=planner_screen_changes(changes) if changes else None,
                    kept=tuple(kept_markers),
                    section_ids=tuple(scope_ids) or None,
                )
            except Exception:
                _persist_usage(
                    project_id, "resuggest", calls,
                    phase=usage_phase, succeeded=False, instruction=instruction,
                )
                raise
        _persist_usage(
            project_id, "resuggest", calls,
            phase=usage_phase, succeeded=True, instruction=instruction,
        )
        if scope_ids:
            # Whatever the provider returned, a section-limited redo only adds
            # screenshots to the sections the reviewer chose.
            proposed = tuple(
                _marker_within_scope(marker, plan, scope_ids, segments) for marker in proposed
            )

        # Globally unique IDs, then the same settled-screen timing as planning
        # (no backfill: the instruction decides what is included).
        taken = {item["id"] for item in candidates} - replaced_ids
        scoped: list[ScreenshotMarker] = []
        for index, marker in enumerate(proposed, start=1):
            local = re.sub(r"[^A-Za-z0-9_.-]+", "-", marker.marker_id).strip("-") or f"m{index}"
            marker_id = f"{project_id}:redo-{request['id'][:6]}-{local}"
            while marker_id in taken:
                marker_id = f"{marker_id}-{index}"
            taken.add(marker_id)
            scoped.append(dc_replace(marker, marker_id=marker_id))
        coverage = apply_coverage(
            dc_replace(plan, screenshot_markers=tuple(scoped)),
            segments,
            changes,
            duration=duration,
            id_prefix=f"{project_id}:",
            config=CoverageConfig(max_total_markers=0),
        )
        timeline = ScreenTimeline(changes, duration=duration)
        kept_states = {timeline.state_id(item.timestamp) for item in kept_markers} if timeline.available else set()
        kept_times = [item.timestamp for item in kept_markers]
        new_markers = [
            marker
            for marker in coverage.plan.screenshot_markers
            if not any(abs(marker.timestamp - other) < 4.0 for other in kept_times)
            and not (timeline.available and timeline.state_id(marker.timestamp) in kept_states)
        ]

        crop = _active_crop(project)
        section_titles = {section.section_id: section.title for section in plan.sections}
        records: list[dict] = []
        for marker in new_markers:
            screenshot_path: str | None = None
            staged_path = screenshot_dir / f"redo-{uuid4().hex}.jpg"
            try:
                screenshot_path = str(
                    _extract_frame(crop, project["video_path"], marker.timestamp, staged_path)
                )
                staged_paths.append(Path(screenshot_path))
            except Exception:  # noqa: BLE001 — the reviewer can move or retry it
                screenshot_path = None
            info = coverage.evidence.get(marker.marker_id) or MarkerEvidence(
                origin="redo", confidence=0.75
            )
            records.append(
                _suggestion_record(
                    project_id,
                    marker,
                    dc_replace(info, origin="redo"),
                    section_titles,
                    screenshot_path,
                )
            )
        if _options(project).get("vision_triage"):
            records = _triage_records(
                project_id, provider, records, None, phase=usage_phase, edit_briefs=True
            )

        stored_markers = [
            item
            for item in (plan_value.get("screenshot_markers") or [])
            if isinstance(item, dict) and item.get("marker_id") not in replaced_ids
        ]
        plan_value["screenshot_markers"] = sorted(
            [*stored_markers, *(marker.as_dict() for marker in new_markers)],
            key=lambda item: float(item.get("timestamp") or 0),
        )
        finished = datetime.now(timezone.utc).isoformat()
        options = _options(get_project(project_id))
        summary = {
            **request,
            "status": "done",
            "finished_at": finished,
            "replaced": len(replaced),
            "added": len(records),
        }
        summary.pop("previous_status", None)
        options["resuggest"] = summary
        history = [item for item in options.get("resuggest_history") or [] if isinstance(item, dict)]
        options["resuggest_history"] = [*history, summary][-10:]
        swap_ai_candidates(
            project_id,
            sorted(replaced_ids),
            records,
            project_updates={
                "status": "plan_review",
                "document_plan_json": dump_json(plan_value),
                "options_json": dump_json(options),
                "docx_path": None,
                "pdf_path": None,
            },
        )
        _cleanup_frame_paths(
            screenshot_dir,
            [Path(item["screenshot_path"]) for item in replaced if item.get("screenshot_path")],
            staged_paths,
        )
    except Exception as exc:  # noqa: BLE001 — report on the job, keep the old suggestions
        _cleanup_frame_paths(screenshot_dir, staged_paths, [])
        options = _options(get_project(project_id))
        failed = {
            **request,
            "status": "failed",
            "error": _error_message(exc),
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        failed.pop("previous_status", None)
        options["resuggest"] = failed
        update_project(project_id, status=restore_status, options_json=dump_json(options))


def _marker_within_scope(
    marker: ScreenshotMarker,
    plan: DocumentPlan,
    scope_ids: set[str],
    segments: Sequence[TranscriptSegment],
) -> ScreenshotMarker:
    if marker.section_id in scope_ids:
        return marker
    if marker.nearby_transcript:
        anchor = marker.nearby_transcript[0].segment_index
    else:
        anchor = min(
            range(len(segments)),
            key=lambda index: abs(segments[index].start - marker.timestamp),
            default=0,
        )
    scoped = [
        section
        for section in plan.sections
        if section.section_id in scope_ids and section.source_segment_indices
    ]
    if not scoped:
        return dc_replace(marker, section_id=sorted(scope_ids)[0])
    nearest = min(
        scoped,
        key=lambda section: min(abs(index - anchor) for index in section.source_segment_indices),
    )
    return dc_replace(marker, section_id=nearest.section_id)


def _setting(name: str, default):
    """Read an optional setting; tests and older deployments may omit new ones."""

    return getattr(settings, name, default)


# ---------- transcript: automatic transcription and glossary ----------

def _transcription_available() -> bool:
    return _setting("llm_provider", "mock") == "openai" and bool(_setting("openai_api_key", ""))


def _transcription_client():
    from openai import OpenAI

    return OpenAI(
        api_key=_setting("openai_api_key", ""),
        timeout=_setting("openai_request_timeout_seconds", 1800.0),
        max_retries=2,
    )


def _prepare_transcript(
    project_id: str, project: dict, trace: dict, phase: str
) -> tuple[dict, list[TranscriptSegment]]:
    """Transcribe the audio when no transcript was uploaded, then load segments."""

    transcribed = False
    if not project.get("transcript_path"):
        if not _transcription_available():
            raise ValueError(
                "This job has no transcript and automatic transcription is not configured "
                "(it needs LLM_PROVIDER=openai with an API key)."
            )
        model = _setting("openai_transcription_model", "whisper-1")
        _set_trace_stage(
            trace, "transcript", "in_progress", f"Transcribing the recording's audio with {model}…"
        )
        update_project(project_id, analysis_trace_json=dump_json(trace))

        def progress(message: str) -> None:
            _set_trace_stage(trace, "transcript", "in_progress", message)
            update_project(project_id, analysis_trace_json=dump_json(trace))

        target = settings.projects_dir / project_id / "uploads" / "transcript" / "transcript.vtt"
        with usage.capture() as calls:
            try:
                transcription.transcribe_recording(
                    project["video_path"],
                    target,
                    client=_transcription_client(),
                    model=model,
                    progress=progress,
                )
            except Exception:
                _persist_usage(project_id, "transcription", calls, phase=phase, succeeded=False)
                raise
        _persist_usage(project_id, "transcription", calls, phase=phase, succeeded=True)
        project = update_project(
            project_id, transcript_path=str(target), transcript_filename="transcript.vtt"
        )
        transcribed = True
    segments = _load_segments(project)
    summary = (
        f"Transcribed the audio into {len(segments)} timed segments."
        if transcribed
        else f"Read {len(segments)} transcript segments as source material."
    )
    terms = parse_glossary(project.get("glossary"))
    if terms:
        summary += f" Applied a {len(terms)}-term glossary."
    _set_trace_stage(
        trace, "transcript", "complete", summary, completed=len(segments), total=len(segments)
    )
    return project, segments


def _load_segments(project: dict) -> list[TranscriptSegment]:
    """Parse the transcript and apply the job glossary's spelling corrections."""

    return apply_corrections(
        parse_transcript(project["transcript_path"]), parse_glossary(project.get("glossary"))
    )


def _glossary_lines(project: dict) -> tuple[str, ...]:
    return prompt_lines(parse_glossary(project.get("glossary")))


def _with_current_glossary(plan: DocumentPlan, project: dict) -> DocumentPlan:
    """Authoring and revisions use the job settings as they are now, not as planned.

    That covers the glossary, the level of detail and the session type, all of
    which a reviewer can change after planning.
    """

    label, focus = describe_session(project.get("session_type"), project.get("session_label"))
    intent = dc_replace(
        plan.intent,
        glossary=_glossary_lines(project),
        detail_level=normalize_detail_level(
            project.get("detail_level") or plan.intent.detail_level
        ),
        session_type=label or plan.intent.session_type,
        session_focus=focus if label else plan.intent.session_focus,
    )
    return dc_replace(plan, intent=intent)


def _intent_for_project(project: dict) -> DocumentIntent:
    label, focus = describe_session(project.get("session_type"), project.get("session_label"))
    return DocumentIntent(
        purpose=project.get("purpose") or "Create clear documentation from this recording.",
        audience=project.get("audience"),
        document_type=project.get("template") or "step_by_step",
        additional_instructions=project.get("additional_instructions"),
        glossary=_glossary_lines(project),
        session_type=label,
        session_focus=focus,
        detail_level=normalize_detail_level(project.get("detail_level")),
    )


def _validated_session(session_type: str | None, session_label: str | None) -> tuple[str | None, str | None]:
    """(stored key, stored custom label); "other" requires the user's description."""

    raw = (session_type or "").strip()
    key = normalize_session_type(raw)
    text = (session_label or "").strip()[:200] or None
    if raw and key is None:
        raise HTTPException(status_code=422, detail=f"Unknown session type '{raw[:40]}'.")
    if key == OTHER_SESSION_TYPE and not text:
        raise HTTPException(
            status_code=422,
            detail="Describe the session in a few words when the session type is Other.",
        )
    return key, (text if key == OTHER_SESSION_TYPE else None)


def _coverage_config(project: dict) -> CoverageConfig:
    """Screenshot backfill follows the job's level of detail."""

    cap = _setting("plan_max_screenshots", 60)
    level = normalize_detail_level(project.get("detail_level"))
    if level == "concise":
        # Only screens that stayed up a while, and far fewer of them.
        return CoverageConfig(max_total_markers=min(cap, 25), min_dwell_seconds=20.0)
    if level == "detailed":
        return CoverageConfig(max_total_markers=cap, min_dwell_seconds=6.0)
    return CoverageConfig(max_total_markers=cap)


def _suggestion_record(
    project_id: str,
    marker: ScreenshotMarker,
    info: MarkerEvidence,
    section_titles: dict[str, str],
    screenshot_path: str | None,
) -> dict:
    """Candidate row for one AI-suggested screenshot."""

    return {
        "id": marker.marker_id,
        "project_id": project_id,
        "section_id": marker.section_id,
        "event_index": None,
        "step_index": None,
        "timestamp": marker.timestamp,
        "confidence": info.confidence,
        "reason": marker.rationale,
        "decision_trace_json": dump_json(
            {
                "rationale": marker.rationale,
                "evidence": [evidence.text for evidence in marker.nearby_transcript],
                "visual_goal": marker.content_brief,
                "confidence_label": _confidence_label(info.confidence),
                **info.as_dict(),
            }
        ),
        "heading": (
            section_titles.get(marker.section_id) or "Suggested documentation visual"
        )[:120],
        "body": marker.content_brief[:3000],
        "user_feedback": "",
        "transcript_excerpt": " ".join(
            evidence.text for evidence in marker.nearby_transcript
        ).strip(),
        "screenshot_path": screenshot_path,
        "status": "suggested",
        "source": "ai",
    }


def _options(project: dict) -> dict:
    value = load_json(project.get("options_json"), {})
    return value if isinstance(value, dict) else {}


# ---------- shared-screen crop and screen timeline ----------

def _detect_crop_state(project: dict) -> dict | None:
    previous = load_json(project.get("crop_json"), None)
    previous = previous if isinstance(previous, dict) else None
    if not _setting("auto_crop_enabled", True):
        return previous
    try:
        region = detect_content_region(project["video_path"])
    except Exception:  # noqa: BLE001 — cropping is an enhancement, never a failure
        region = None
    enabled = bool(previous.get("enabled", True)) if previous else True
    return {"region": region.as_dict() if region else None, "enabled": enabled}


def _crop_from_state(state: dict | None) -> CropRegion | None:
    if not isinstance(state, dict) or not state.get("enabled"):
        return None
    return CropRegion.from_dict(state.get("region"))


def _active_crop(project: dict) -> CropRegion | None:
    return _crop_from_state(load_json(project.get("crop_json"), None))


def _extract_frame(crop: CropRegion | None, video_path: str, timestamp: float, output: Path):
    if crop is None:
        return extract_frame(video_path, timestamp, output)
    return extract_frame(video_path, timestamp, output, crop=crop)


def _crop_response(project: dict) -> dict | None:
    state = load_json(project.get("crop_json"), None)
    if not isinstance(state, dict):
        return None
    region = CropRegion.from_dict(state.get("region"))
    return {
        "available": region is not None,
        "enabled": bool(state.get("enabled")) and region is not None,
        "region": region.as_dict() if region else None,
    }


def _timeline_json(changes, duration: float | None) -> str | None:
    if not changes and duration is None:
        return None  # the scan did not run; the UI offers to run it
    return json_module.dumps(
        {
            "duration": duration,
            "changes": [
                [item.timestamp, item.score, item.capture_timestamp] for item in changes
            ],
        },
        separators=(",", ":"),
    )


def _stored_timeline(project: dict) -> tuple[tuple[VisualChange, ...], float | None] | None:
    """Screen changes saved by the last scan (None = never scanned)."""

    value = load_json(project.get("screen_timeline_json"), None)
    if not isinstance(value, dict):
        return None
    changes = []
    for item in value.get("changes") or []:
        try:
            changes.append(
                VisualChange(float(item[0]), float(item[1]), float(item[2]) if item[2] is not None else None)
            )
        except (TypeError, ValueError, IndexError):
            continue
    duration = value.get("duration")
    return tuple(changes), (float(duration) if duration is not None else None)


def _screen_navigation(project: dict) -> list[dict] | None:
    """Settled screens a reviewer can jump between (None = never scanned)."""

    stored = _stored_timeline(project)
    if stored is None:
        return None
    changes, duration = stored
    timeline = ScreenTimeline(changes, duration=duration)
    return [
        {"at": change.timestamp, "t": timeline.settled_after(change.timestamp), "score": round(change.score, 3)}
        for change in timeline.significant
        if timeline.dwell(change) >= 2.0
    ]


def _reextract_frames(project_id: str) -> None:
    """Re-capture every kept screenshot with the job's current crop setting."""

    project = get_project(project_id)
    crop = _active_crop(project)
    screenshot_dir = settings.projects_dir / project_id / "screenshots"
    targets = [
        item
        for item in list_candidates(project_id)
        if item.get("screenshot_path") and item.get("status") != "removed"
    ]
    if not targets:
        return
    created: list[Path] = []

    def capture(item: dict) -> Path:
        output = screenshot_dir / f"review-{uuid4().hex}.jpg"
        path = Path(_extract_frame(crop, project["video_path"], float(item["timestamp"]), output))
        created.append(path)
        return path

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = list(pool.map(capture, targets))
    except Exception as exc:
        _cleanup_frame_paths(screenshot_dir, created, [])
        raise HTTPException(
            status_code=500, detail=f"Could not re-capture screenshots: {_error_message(exc)}"
        ) from exc
    upsert_candidates(
        project_id,
        [{**item, "screenshot_path": str(path)} for item, path in zip(targets, paths)],
        project_updates={"docx_path": None, "pdf_path": None},
    )
    _cleanup_frame_paths(
        screenshot_dir, [Path(item["screenshot_path"]) for item in targets], paths
    )


# ---------- optional AI screenshot check ----------

_NOISE_LABELS = {
    "meeting_video": "meeting video or a participant gallery",
    "blank_or_loading": "a blank or loading screen",
    "desktop_only": "an empty desktop",
    "transition_or_blurred": "a blurred transition",
    "other": "something other than documentation content",
}


def _triage_records(
    project_id: str,
    provider,
    records: list[dict],
    trace: dict | None,
    *,
    phase: str,
    edit_briefs: bool,
    raise_errors: bool = False,
) -> list[dict]:
    targets = [
        item for item in records if item.get("screenshot_path") and item.get("status") != "removed"
    ]

    def note(status: str, summary: str, done: int = 0, total: int = 0) -> None:
        if trace is not None:
            _set_trace_stage(trace, "vision", status, summary, completed=done, total=total)
            update_project(project_id, analysis_trace_json=dump_json(trace))

    if not targets:
        note("complete", "No screenshots to check.")
        return records
    if not getattr(provider, "supports_frame_triage", False):
        note("complete", "Screenshot check skipped: the AI provider has no image input.")
        return records
    note("in_progress", f"Checking {len(targets)} screenshots with AI (low-detail images)…", 0, len(targets))
    with usage.capture() as calls:
        try:
            results = provider.triage_frames(
                [(item["screenshot_path"], item.get("transcript_excerpt") or "") for item in targets]
            )
        except Exception as exc:
            _persist_usage(project_id, "vision_triage", calls, phase=phase, succeeded=False)
            if raise_errors:
                raise
            note(
                "complete",
                f"Screenshot check failed ({_error_message(exc)[:160]}); suggestions are unchanged.",
            )
            return records
    _persist_usage(project_id, "vision_triage", calls, phase=phase, succeeded=True)
    by_id = {item["id"]: result for item, result in zip(targets, results)}
    updated = [
        _apply_triage(
            item,
            by_id[item["id"]],
            edit_brief=edit_briefs and item.get("status") == "suggested",
        )
        if item["id"] in by_id
        else item
        for item in records
    ]
    noise = sum(1 for result in results if result.get("verdict") == "noise")
    note(
        "complete",
        f"Checked {len(targets)} screenshots with AI: {noise} look like meeting video or empty "
        "screens and are flagged for removal.",
        len(targets),
        len(targets),
    )
    return updated


def _apply_triage(record: dict, result: dict, *, edit_brief: bool) -> dict:
    trace = load_json(record.get("decision_trace_json"), {}) or {}
    signals = [item for item in trace.get("signals") or [] if not str(item).startswith("AI check:")]
    base = float(trace.get("pre_triage_confidence", record.get("confidence") or 0.5))
    shows = str(result.get("shows") or "").strip()
    confidence = base
    if result.get("verdict") == "noise":
        label = _NOISE_LABELS.get(str(result.get("noise_kind")), _NOISE_LABELS["other"])
        signals.append(f"AI check: looks like {label}" + (f" ({shows})" if shows else ""))
        confidence = round(base * 0.5, 2)
    elif result.get("verdict") == "content":
        if shows:
            signals.append(f"AI check: {shows}")
        confidence = round(min(0.95, base + 0.05), 2)
    trace.update(
        signals=signals,
        triage=result,
        pre_triage_confidence=base,
        confidence_label=_confidence_label(confidence),
    )
    body = record.get("body") or ""
    if edit_brief and result.get("verdict") == "content" and shows and not body.startswith("Frame shows:"):
        body = f"Frame shows: {shows}. {body}"[:3000]
    return {**record, "confidence": confidence, "body": body, "decision_trace_json": dump_json(trace)}


# ---------- estimates and budget ----------

def _model_roles() -> dict[str, str]:
    provider = _setting("llm_provider", "mock")
    if provider == "openai":
        return {
            "planning": _setting("openai_planning_model", ""),
            "authoring": _setting("openai_authoring_model", ""),
            "vision": _setting("openai_vision_model", "") or _setting("openai_planning_model", ""),
            "transcription": _setting("openai_transcription_model", "whisper-1"),
        }
    if provider == "azure_openai":
        deployment = _setting("azure_openai_deployment", "")
        return {"planning": deployment, "authoring": deployment, "vision": "", "transcription": ""}
    return {"planning": "mock", "authoring": "mock", "vision": "mock", "transcription": "mock"}


def _usage_history() -> list[dict]:
    history: list[dict] = []
    for record in list_project_records():
        entries = load_json(record.get("usage_json"), [])
        if isinstance(entries, list):
            history.extend(item for item in entries if isinstance(item, dict))
    return history


def _estimate_for_project(project: dict, *, force_triage: bool = False) -> dict:
    needs_transcription = not project.get("transcript_path")
    segments = None
    if not needs_transcription:
        try:
            segments = _load_segments(project)
        except Exception:  # noqa: BLE001
            segments = None
    timeline = load_json(project.get("screen_timeline_json"), None)
    duration = timeline.get("duration") if isinstance(timeline, dict) else None
    if duration is None and needs_transcription:
        duration = probe_video(project["video_path"])[0]
    ai_candidates = [
        item
        for item in list_candidates(project["id"])
        if item.get("source") == "ai" and item.get("status") != "removed"
    ]
    result = estimates.estimate_job(
        provider=_setting("llm_provider", "mock"),
        models=_model_roles(),
        segments=segments,
        duration_seconds=duration,
        needs_transcription=needs_transcription,
        vision_triage=force_triage or bool(_options(project).get("vision_triage")),
        expected_screenshots=len(ai_candidates) or None,
        plan_json=project.get("document_plan_json"),
        draft_json=project.get("draft_json"),
        history=_usage_history(),
        detail_level=normalize_detail_level(project.get("detail_level")),
    )
    spent = usage.summarize(load_json(project.get("usage_json"), []))["total"]["cost_usd"]
    budget = project.get("budget_usd")
    result.update(
        budget_usd=budget,
        spent_usd=spent,
        remaining_usd=round(budget - spent, 6) if budget else None,
    )
    return result


def _enforce_budget(project: dict, step: str, action: str, *, force_triage: bool = False) -> None:
    """Refuse an AI step that would push the job past its budget."""

    if not project.get("budget_usd"):
        return
    estimate = _estimate_for_project(project, force_triage=force_triage)
    cost = (
        estimate.get(step)
        if step.endswith("_usd")
        else estimate["steps"].get(step, {}).get("cost_usd")
    )
    message = estimates.budget_message(
        budget_usd=project["budget_usd"],
        spent_usd=estimate["spent_usd"],
        next_cost_usd=cost,
        action=action,
    )
    if message:
        raise HTTPException(status_code=409, detail=message)


def _scan_screen_changes(
    video_path: str, trace: dict, crop: CropRegion | None = None
) -> tuple[tuple[VisualChange, ...], float | None]:
    """Find screen transitions so planning and coverage can use the video itself.

    Failure is never fatal: planning proceeds from the transcript alone and the
    trace says why.
    """

    if not (
        _setting("visual_scene_detection_enabled", True)
        and _setting("screenshot_coverage_enabled", True)
    ):
        _set_trace_stage(
            trace, "screens", "complete",
            "Screen-change scan is disabled; suggestions use the transcript only.",
            completed=0, total=0,
        )
        return (), None
    try:
        result = detect_visual_changes(
            video_path,
            sample_interval_seconds=_setting("visual_scene_sample_interval", 2.0),
            scene_threshold=_setting("visual_scene_threshold", 0.035),
            # Keep every transition: coverage needs exact screen-state
            # boundaries and applies its own spacing and dwell rules.
            minimum_spacing_seconds=0.0,
            max_points=5000,
            **({"crop": crop} if crop is not None else {}),
        )
    except Exception as exc:  # noqa: BLE001 — degrade to transcript-only planning
        _set_trace_stage(
            trace, "screens", "complete",
            f"Screen-change scan unavailable ({_error_message(exc)[:160]}); "
            "suggestions use the transcript only.",
            completed=0, total=0,
        )
        return (), None
    diagnostics = result.diagnostics
    _set_trace_stage(
        trace, "screens", "complete",
        f"Found {diagnostics.returned_change_count} screen changes in "
        f"{diagnostics.elapsed_seconds:.0f} s.",
        completed=1, total=1,
    )
    return result.changes, diagnostics.duration_seconds


def _call_plan_document(provider, segments, intent, template, screen_changes):
    """Pass the screen timeline to providers that accept it (fakes may not)."""

    try:
        parameters = inspect.signature(provider.plan_document).parameters
    except (TypeError, ValueError):
        parameters = {}
    accepts = "screen_changes" in parameters or any(
        item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()
    )
    if accepts and screen_changes:
        return provider.plan_document(
            segments,
            intent,
            template,
            screen_changes=planner_screen_changes(screen_changes),
        )
    return provider.plan_document(segments, intent, template)


def _coverage_summary(stats: dict[str, int]) -> str:
    total = (
        stats.get("planner", 0)
        + stats.get("speaker_cue", 0)
        + stats.get("action_result", 0)
        + stats.get("screen_change", 0)
    )
    parts = [f"{stats.get('planner', 0)} from the document plan"]
    if stats.get("speaker_cue"):
        parts.append(f"{stats['speaker_cue']} where the speaker points at the screen")
    if stats.get("action_result"):
        parts.append(f"{stats['action_result']} showing the result of a narrated action")
    if stats.get("screen_change"):
        parts.append(f"{stats['screen_change']} new screens the plan missed")
    summary = f"Suggested {total} video moments: " + ", ".join(parts) + "."
    if stats.get("retimed"):
        summary += f" Re-timed {stats['retimed']} onto settled screens."
    return summary


def _persist_usage(
    project_id: str,
    stage: str,
    calls: Sequence[dict],
    *,
    phase: str,
    succeeded: bool,
    revision_id: str | None = None,
    instruction: str | None = None,
) -> None:
    """Store this job step's AI usage; never let accounting fail the job."""

    entries = list(calls)
    if not entries and _setting("llm_provider", "mock") == "mock":
        entries = [usage.free_entry(stage)]
    if not entries:
        return
    try:
        append_usage(
            project_id,
            usage.tag_entries(
                entries,
                phase=phase,
                succeeded=succeeded,
                revision_id=revision_id,
                instruction=instruction,
            ),
        )
    except Exception:  # noqa: BLE001
        pass


def _author_project_job(project_id: str) -> None:
    """Generate polished prose only after the human resolves every marker."""

    usage_calls: list[dict] = []
    usage_phase = "first_draft"
    try:
        project = get_project(project_id)
        if usage.first_draft_exists(load_json(project.get("revision_history_json"), [])):
            usage_phase = "changes"
        segments = _load_segments(project)
        candidates = list_candidates(project_id)
        plan = _with_current_glossary(
            _document_plan_from_dict(load_json(project.get("document_plan_json"), {})),
            project,
        )
        plan = _plan_with_reviewed_markers(plan, candidates, segments)
        reviews = tuple(
            MarkerReview(
                marker_id=item["id"],
                approved=item.get("status") in _APPROVED_MARKER_STATUSES,
                feedback=item.get("user_feedback") or None,
                content_brief=item.get("body") or None,
            )
            for item in candidates
        )
        existing = _authored_document_from_dict(
            load_json(project.get("draft_json"), None)
        )
        with usage.capture() as usage_calls:
            document = get_llm_provider().author_document(
                segments,
                plan,
                review_context=DocumentReviewContext(marker_reviews=reviews),
                existing_document=existing,
                progress=lambda event: live.publish(project_id, event),
            )
        draft = _authored_document_to_draft(document)
        history = load_json(project.get("revision_history_json"), [])
        if not isinstance(history, list):
            history = []
        entry = _revision_entry(
            "ai_draft",
            "Generated documentation from the human-reviewed plan and markers.",
            draft,
        )
        history.append(entry)
        _persist_usage(
            project_id,
            "authoring",
            usage_calls,
            phase=usage_phase,
            succeeded=True,
            revision_id=entry["id"],
        )
        usage_calls = []
        update_project(
            project_id,
            status="draft_review",
            title=draft["title"],
            summary=draft["summary"],
            draft_json=dump_json(draft),
            revision_history_json=dump_json(history),
            docx_path=None,
            pdf_path=None,
            error=None,
        )
        live.finish(project_id, {"type": "done"})
    except Exception as exc:
        _persist_usage(project_id, "authoring", usage_calls, phase=usage_phase, succeeded=False)
        update_project(
            project_id,
            status="plan_review",
            error=_error_message(exc),
        )
        live.finish(project_id, {"type": "failed", "error": _error_message(exc)})


def _revise_project_job(project_id: str, instruction: str) -> None:
    """Apply a scoped AI revision while preserving unaffected section IDs."""

    usage_calls: list[dict] = []
    try:
        project = get_project(project_id)
        draft_value = load_json(project.get("draft_json"), None)
        current = _authored_document_from_dict(draft_value)
        if current is None:
            raise ValueError("The editable draft could not be loaded.")
        plan = _with_current_glossary(
            _document_plan_from_dict(load_json(project.get("document_plan_json"), {})),
            project,
        )
        segments = _load_segments(project)
        with usage.capture() as usage_calls:
            revised = get_llm_provider().revise_document(
                current,
                instruction,
                segments=segments,
                plan=plan,
                progress=lambda event: live.publish(project_id, event),
            )
        draft = _authored_document_to_draft(revised)
        history = load_json(project.get("revision_history_json"), [])
        if not isinstance(history, list):
            history = []
        entry = _revision_entry(
            "ai_revision",
            "Applied a requested change while preserving unrelated sections.",
            draft,
            instruction=instruction,
        )
        history.append(entry)
        _persist_usage(
            project_id,
            "revision",
            usage_calls,
            phase="changes",
            succeeded=True,
            revision_id=entry["id"],
            instruction=instruction,
        )
        usage_calls = []
        update_project(
            project_id,
            status="draft_review",
            title=draft["title"],
            summary=draft["summary"],
            draft_json=dump_json(draft),
            revision_history_json=dump_json(history),
            error=None,
        )
        live.finish(project_id, {"type": "done"})
    except Exception as exc:
        _persist_usage(
            project_id,
            "revision",
            usage_calls,
            phase="changes",
            succeeded=False,
            instruction=instruction,
        )
        update_project(
            project_id,
            status="draft_review",
            error=_error_message(exc),
        )
        live.finish(project_id, {"type": "failed", "error": _error_message(exc)})


def _document_plan_from_dict(value: object) -> DocumentPlan:
    if not isinstance(value, dict):
        raise ValueError("The document plan is missing or invalid.")
    intent_value = value.get("intent") if isinstance(value.get("intent"), dict) else {}
    intent = DocumentIntent(
        purpose=str(intent_value.get("purpose") or "Create clear documentation."),
        audience=(str(intent_value.get("audience")) if intent_value.get("audience") else None),
        document_type=str(intent_value.get("document_type") or "step_by_step"),
        additional_instructions=(
            str(intent_value.get("additional_instructions"))
            if intent_value.get("additional_instructions")
            else None
        ),
        glossary=tuple(
            str(item) for item in intent_value.get("glossary") or [] if str(item).strip()
        ),
        session_type=(
            str(intent_value.get("session_type")) if intent_value.get("session_type") else None
        ),
        session_focus=(
            str(intent_value.get("session_focus")) if intent_value.get("session_focus") else None
        ),
        detail_level=normalize_detail_level(intent_value.get("detail_level")),
    )
    sections: list[PlannedSection] = []
    for index, item in enumerate(value.get("sections") or []):
        if not isinstance(item, dict):
            continue
        sections.append(
            PlannedSection(
                section_id=str(item.get("section_id") or f"section-{index + 1}"),
                title=str(item.get("title") or item.get("heading") or "Section"),
                objective=str(item.get("objective") or "Document this part clearly."),
                key_points=tuple(str(point) for point in item.get("key_points") or []),
                source_segment_indices=tuple(
                    int(segment_index)
                    for segment_index in item.get("source_segment_indices") or []
                    if isinstance(segment_index, int) and not isinstance(segment_index, bool)
                ),
            )
        )
    markers: list[ScreenshotMarker] = []
    for index, item in enumerate(value.get("screenshot_markers") or value.get("markers") or []):
        if not isinstance(item, dict):
            continue
        timestamp = max(0.0, float(item.get("timestamp") or 0))
        evidence_items: list[TranscriptEvidence] = []
        for evidence in item.get("nearby_transcript") or []:
            if not isinstance(evidence, dict):
                continue
            evidence_items.append(
                TranscriptEvidence(
                    segment_index=max(0, int(evidence.get("segment_index") or 0)),
                    start=max(0.0, float(evidence.get("start") or 0)),
                    end=max(0.0, float(evidence.get("end") or 0)),
                    text=str(evidence.get("text") or ""),
                    speaker=(str(evidence.get("speaker")) if evidence.get("speaker") else None),
                )
            )
        markers.append(
            ScreenshotMarker(
                marker_id=str(item.get("marker_id") or f"marker-{index + 1}"),
                section_id=str(
                    item.get("section_id")
                    or (sections[0].section_id if sections else "section-1")
                ),
                timestamp=timestamp,
                window_start=max(0.0, float(item.get("window_start") or timestamp)),
                window_end=max(timestamp, float(item.get("window_end") or timestamp)),
                rationale=str(item.get("rationale") or "Useful visual reference."),
                nearby_transcript=tuple(evidence_items),
                content_brief=str(item.get("content_brief") or "Explain the visible state."),
            )
        )
    if not sections:
        raise ValueError("The document plan has no sections.")
    return DocumentPlan(
        title=str(value.get("title") or "Documentation"),
        summary=str(value.get("summary") or ""),
        intent=intent,
        sections=tuple(sections),
        screenshot_markers=tuple(markers),
        safe_reasoning_summary=(
            str(value.get("safe_reasoning_summary"))
            if value.get("safe_reasoning_summary")
            else None
        ),
    )


def _scope_plan_marker_ids(plan: DocumentPlan, project_id: str) -> DocumentPlan:
    """Make model-friendly marker IDs globally safe for the shared candidates table."""

    prefix = f"{project_id}:"
    seen: set[str] = set()
    markers: list[ScreenshotMarker] = []
    for index, marker in enumerate(plan.screenshot_markers, start=1):
        local_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", marker.marker_id).strip("-")
        if not local_id:
            local_id = f"marker-{index}"
        scoped = local_id if local_id.startswith(prefix) else f"{prefix}{local_id}"
        if scoped in seen:
            scoped = f"{scoped}-{index}"
        seen.add(scoped)
        markers.append(
            ScreenshotMarker(
                marker_id=scoped,
                section_id=marker.section_id,
                timestamp=marker.timestamp,
                window_start=marker.window_start,
                window_end=marker.window_end,
                rationale=marker.rationale,
                nearby_transcript=marker.nearby_transcript,
                content_brief=marker.content_brief,
            )
        )
    return DocumentPlan(
        title=plan.title,
        summary=plan.summary,
        intent=plan.intent,
        sections=plan.sections,
        screenshot_markers=tuple(markers),
        safe_reasoning_summary=plan.safe_reasoning_summary,
    )


def _plan_with_reviewed_markers(
    plan: DocumentPlan,
    candidates: Sequence[dict],
    segments: Sequence[TranscriptSegment],
) -> DocumentPlan:
    original = {marker.marker_id: marker for marker in plan.screenshot_markers}
    markers: list[ScreenshotMarker] = []
    default_section_id = plan.sections[0].section_id
    for candidate in candidates:
        marker = original.get(candidate["id"])
        timestamp = max(0.0, float(candidate.get("timestamp") or 0))
        section_id = candidate.get("section_id") or (
            marker.section_id if marker else default_section_id
        )
        nearby = (
            marker.nearby_transcript
            if marker and abs(marker.timestamp - timestamp) <= 0.01
            else _nearby_transcript_evidence(timestamp, segments)
        )
        markers.append(
            ScreenshotMarker(
                marker_id=candidate["id"],
                section_id=str(section_id),
                timestamp=timestamp,
                window_start=max(0.0, timestamp - 5),
                window_end=timestamp + 5,
                rationale=str(candidate.get("reason") or "User-selected visual reference."),
                nearby_transcript=nearby,
                content_brief=str(candidate.get("body") or "Explain this visual."),
            )
        )
    return DocumentPlan(
        title=plan.title,
        summary=plan.summary,
        intent=plan.intent,
        sections=plan.sections,
        screenshot_markers=tuple(markers),
        safe_reasoning_summary=plan.safe_reasoning_summary,
    )


def _nearby_transcript_evidence(
    timestamp: float, segments: Sequence[TranscriptSegment]
) -> tuple[TranscriptEvidence, ...]:
    ranked = sorted(
        enumerate(segments),
        key=lambda item: min(
            abs(timestamp - item[1].start), abs(timestamp - item[1].end)
        ),
    )[:3]
    return tuple(
        TranscriptEvidence(
            segment_index=index,
            start=segment.start,
            end=segment.end,
            text=segment.text,
            speaker=segment.speaker,
        )
        for index, segment in sorted(ranked, key=lambda item: item[0])
    )


def _authored_document_from_dict(value: object) -> AuthoredDocument | None:
    if not isinstance(value, dict) or not isinstance(value.get("sections"), list):
        return None
    sections: list[AuthoredSection] = []
    for index, item in enumerate(value["sections"]):
        if not isinstance(item, dict):
            continue
        sections.append(
            AuthoredSection(
                section_id=str(item.get("section_id") or f"section-{index + 1}"),
                heading=str(item.get("heading") or item.get("title") or "Section"),
                prose=str(item.get("content") or item.get("prose") or item.get("body") or ""),
                marker_ids=tuple(str(marker_id) for marker_id in item.get("marker_ids") or []),
                figure_captions=tuple(
                    (str(key), str(value))
                    for key, value in (item.get("figure_captions") or {}).items()
                    if str(value).strip()
                )
                if isinstance(item.get("figure_captions"), dict)
                else (),
            )
        )
    if not sections:
        return None
    return AuthoredDocument(
        title=str(value.get("title") or "Documentation"),
        summary=str(value.get("summary") or ""),
        sections=tuple(sections),
        safe_reasoning_summary=(
            str(value.get("safe_reasoning_summary"))
            if value.get("safe_reasoning_summary")
            else None
        ),
        include_transcript_appendix=False,
    )


def _authored_document_to_draft(document: AuthoredDocument) -> dict:
    return {
        "schema_version": 2,
        "documentation_mode": "authored_document",
        "title": document.title,
        "summary": document.summary,
        "sections": [
            {
                "section_id": section.section_id,
                "heading": section.heading,
                "content": section.prose,
                "marker_ids": list(section.marker_ids),
                "figure_captions": dict(section.figure_captions),
            }
            for section in document.sections
        ],
        "safe_reasoning_summary": document.safe_reasoning_summary,
        "include_transcript_appendix": False,
    }


def _revision_entry(
    kind: str,
    summary: str,
    draft: dict,
    *,
    instruction: str | None = None,
) -> dict:
    return {
        "id": uuid4().hex,
        "kind": kind,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "instruction": instruction,
        "document": draft,
    }


def _analyze_project_job(project_id: str) -> None:
    """Legacy full-analysis path, with its model usage recorded like the others."""

    try:
        history = load_json(get_project(project_id).get("revision_history_json"), [])
    except KeyError:
        history = []
    phase = "changes" if usage.first_draft_exists(history) else "first_draft"
    with usage.capture() as calls:
        _analyze_project_job_body(project_id)
    try:
        succeeded = get_project(project_id).get("status") != "failed"
    except KeyError:
        succeeded = False
    _persist_usage(project_id, "analysis", calls, phase=phase, succeeded=succeeded)


def _analyze_project_job_body(project_id: str) -> None:
    trace = _new_analysis_trace()
    screenshot_dir = settings.projects_dir / project_id / "screenshots"
    attempt_frame_paths: list[Path] = []
    previous_ai_frame_paths: list[Path] = []
    try:
        project = update_project(
            project_id,
            status="analyzing",
            error=None,
            analysis_trace_json=dump_json(trace),
        )
        segments = _load_segments(project)
        duration = max(segment.end for segment in segments)
        _set_trace_stage(
            trace,
            "transcript",
            "complete",
            f"Parsed {len(segments)} timestamped segments across {duration:.1f} seconds.",
            completed=len(segments),
            total=len(segments),
        )

        provider = get_llm_provider()
        provider_label = _analysis_provider_label()
        _set_trace_stage(
            trace,
            "model",
            "in_progress",
            (
                f"Analyzing the complete transcript with {provider_label}."
            ),
        )
        update_project(project_id, analysis_trace_json=dump_json(trace))

        analysis = provider.analyze(segments, project["template"])
        proposals = list(analysis.candidates)
        transcript_proposal_count = len(proposals)
        trace["process_overview"] = analysis.process_overview
        trace["workflow_phases"] = list(analysis.workflow_phases)
        trace["model_summary"] = analysis.safe_reasoning_summary
        _set_trace_stage(
            trace,
            "model",
            "complete",
            (
                f"Completed transcript-wide analysis with {provider_label}; grounded "
                f"{len(analysis.events)} chronological session events across every "
                "transcript segment."
            ),
            completed=1,
            total=1,
        )
        _set_trace_stage(
            trace,
            "selection",
            "in_progress",
            "Combining transcript-grounded screenshot moments with distinct video scene changes.",
            completed=transcript_proposal_count,
            total=max(transcript_proposal_count, 1),
        )
        update_project(project_id, analysis_trace_json=dump_json(trace))

        scene_fill_count = 0
        coverage_note = "Scene-change coverage was disabled."
        if settings.visual_scene_detection_enabled:
            try:
                coverage = detect_visual_changes(
                    project["video_path"],
                    sample_interval_seconds=settings.visual_scene_sample_interval,
                    scene_threshold=settings.visual_scene_threshold,
                    minimum_spacing_seconds=settings.visual_scene_min_spacing,
                    max_points=settings.visual_max_candidates,
                )
            except (VisualCoverageError, OSError) as exc:
                coverage_note = (
                    "Scene-change detection was unavailable; transcript-grounded moments "
                    f"were retained. {_error_message(exc)}"
                )
            else:
                proposals, scene_fill_count = _add_scene_coverage_proposals(
                    proposals,
                    coverage.changes,
                    analysis.events,
                    segments,
                    coverage.diagnostics.duration_seconds or duration,
                    max_candidates=settings.visual_max_candidates,
                    minimum_spacing=settings.visual_scene_min_spacing,
                )
                coverage_note = (
                    f"Detected {coverage.diagnostics.raw_change_count} visual changes and "
                    f"added {scene_fill_count} distinct scene-backed moments."
                )
        proposals = sorted(proposals, key=lambda item: item.timestamp)
        _set_trace_stage(
            trace,
            "selection",
            "complete",
            (
                f"Prepared {len(proposals)} screenshot moments "
                f"({transcript_proposal_count} transcript-authored, {scene_fill_count} "
                f"scene-backed). {coverage_note}"
            ),
            completed=len(proposals),
            total=len(proposals),
        )
        update_project(project_id, analysis_trace_json=dump_json(trace))

        update_project(project_id, status="extracting", error=None)
        existing_candidates = list_candidates(project_id)
        previous_ai_frame_paths = [
            Path(candidate["screenshot_path"])
            for candidate in existing_candidates
            if candidate.get("source") == "ai" and candidate.get("screenshot_path")
        ]
        manual_event_links = {
            candidate["id"]: (
                _nearest_session_event_index(
                    float(candidate.get("timestamp") or 0), analysis.events
                )
                if analysis.events
                else None
            )
            for candidate in existing_candidates
            if candidate.get("source") == "manual"
        }
        frame_options: list[list[FrameOption]] = []
        candidate_ids = [uuid4().hex for _ in proposals]
        frame_total = len(proposals) * 3
        attempted_frames = 0
        successful_frames = 0
        frame_errors: list[str] = []
        _set_trace_stage(
            trace,
            "frames",
            "in_progress",
            f"Extracting three nearby frame options for each of {len(proposals)} proposals.",
            completed=0,
            total=frame_total,
        )
        update_project(project_id, analysis_trace_json=dump_json(trace))

        for proposal_index, (candidate_id, proposal) in enumerate(
            zip(candidate_ids, proposals)
        ):
            options: list[FrameOption] = []
            for option_index, timestamp in enumerate(
                _candidate_frame_timestamps(proposal), start=1
            ):
                attempted_frames += 1
                label = f"option_{option_index}"
                try:
                    output = extract_frame(
                        project["video_path"],
                        timestamp,
                        screenshot_dir / f"{candidate_id}-{label}.jpg",
                        max_width=settings.visual_frame_max_width,
                    )
                except Exception as exc:
                    frame_errors.append(_error_message(exc))
                    output = None
                if output is not None:
                    attempt_frame_paths.append(Path(output))
                    successful_frames += 1
                    options.append(
                        FrameOption(
                            label=label,
                            timestamp=timestamp,
                            path=str(output),
                        )
                    )
                _set_trace_stage(
                    trace,
                    "frames",
                    "in_progress",
                    (
                        f"Extracted {successful_frames} usable frames from "
                        f"{attempted_frames} attempts."
                    ),
                    completed=attempted_frames,
                    total=frame_total,
                )
                update_project(project_id, analysis_trace_json=dump_json(trace))
            frame_options.append(options)

        if proposals and successful_frames == 0:
            detail = frame_errors[0] if frame_errors else "No output files were created."
            raise RuntimeError(
                f"Frame extraction failed for all {frame_total} attempts. {detail}"
            )

        _set_trace_stage(
            trace,
            "frames",
            "complete",
            f"Extracted {successful_frames} usable nearby frames for comparison.",
            completed=attempted_frames,
            total=frame_total,
        )
        semantic_visual_review = (
            settings.visual_review_enabled and settings.llm_provider == "openai"
        )
        if semantic_visual_review:
            vision_in_progress = (
                "Comparing proposed documentation states with the extracted video frames."
            )
        elif settings.visual_review_enabled:
            vision_in_progress = (
                "Semantic image review is unavailable for this provider; selecting the "
                "frame nearest each transcript-grounded timestamp."
            )
        else:
            vision_in_progress = (
                "Semantic image review is disabled; selecting the frame nearest each "
                "transcript-grounded timestamp."
            )
        _set_trace_stage(
            trace,
            "vision",
            "in_progress",
            vision_in_progress,
            completed=0,
            total=len(proposals),
        )
        update_project(project_id, analysis_trace_json=dump_json(trace))

        if settings.visual_review_enabled:
            visual_selections = provider.review_frames(proposals, frame_options)
        else:
            visual_selections = _nearest_frame_selections(proposals, frame_options)

        selection_by_index = {
            selection.candidate_index: selection for selection in visual_selections
        }
        records: list[dict] = []
        accepted_count = 0
        for index, (candidate_id, proposal, options) in enumerate(
            zip(candidate_ids, proposals, frame_options)
        ):
            visual = selection_by_index.get(index)
            if visual is None:
                visual = VisualSelection(
                    candidate_index=index,
                    selected_label=None,
                    confidence=0,
                    rationale="The visual review returned no decision for this proposal.",
                    visible_evidence="No verified visual evidence was returned.",
                )
            selected_frame = (
                next(
                    (item for item in options if item.label == visual.selected_label),
                    None,
                )
                if visual.selected_label
                else None
            )
            accepted = selected_frame is not None
            if accepted:
                accepted_count += 1
            audit_frame = selected_frame or (
                min(options, key=lambda item: abs(item.timestamp - proposal.timestamp))
                if options
                else None
            )
            trace_payload = _merge_visual_trace(proposal, visual)
            combined_confidence = min(
                1.0, max(0.0, (proposal.confidence + visual.confidence) / 2)
            )
            records.append(
                {
                    "id": candidate_id,
                    "project_id": project_id,
                    "event_index": proposal.event_index,
                    "step_index": proposal.step_index,
                    "timestamp": audit_frame.timestamp if audit_frame else proposal.timestamp,
                    "confidence": combined_confidence,
                    "reason": trace_payload["rationale"],
                    "decision_trace_json": dump_json(trace_payload),
                    "heading": proposal.heading,
                    "body": proposal.body,
                    "transcript_excerpt": proposal.transcript_excerpt,
                    "screenshot_path": audit_frame.path if audit_frame else None,
                    "status": "suggested" if accepted else "removed",
                    "source": "ai",
                }
            )

        visual_summary = getattr(provider, "last_visual_reasoning_summary", None)
        if visual_summary:
            existing_summary = trace.get("model_summary")
            trace["model_summary"] = " ".join(
                part for part in [existing_summary, visual_summary] if part
            )[:3200]
        if semantic_visual_review:
            vision_summary = (
                f"Verified {accepted_count} of {len(proposals)} proposals against actual "
                "video frames; unmatched proposals were retained as excluded audit decisions."
            )
            selection_summary = (
                f"Kept {accepted_count} visually verified screenshots from {len(proposals)} "
                f"reviewed moments ({transcript_proposal_count} transcript-authored, "
                f"{scene_fill_count} scene-backed)."
            )
        else:
            vision_summary = (
                f"Selected transcript-timed frames for {accepted_count} of {len(proposals)} "
                "proposals without semantic image verification."
            )
            selection_summary = (
                f"Kept {accepted_count} transcript-timed screenshots from {len(proposals)} "
                f"reviewed moments ({transcript_proposal_count} transcript-authored, "
                f"{scene_fill_count} scene-backed); semantic visual verification was not "
                "performed."
            )
        _set_trace_stage(
            trace,
            "vision",
            "complete",
            vision_summary,
            completed=len(proposals),
            total=len(proposals),
        )
        _set_trace_stage(
            trace,
            "selection",
            "complete",
            selection_summary,
            completed=accepted_count,
            total=len(proposals),
        )
        # Candidate rows and their document metadata become visible together. A
        # failed visual run therefore leaves the prior successful result intact.
        replace_ai_candidates(
            project_id,
            records,
            manual_event_links=manual_event_links,
            project_updates={
                "status": "needs_review",
                "title": analysis.document_title,
                "summary": analysis.document_summary,
                "analysis_trace_json": dump_json(trace),
                "session_events_json": dump_json(
                    [event.as_dict() for event in analysis.events]
                ),
                "procedure_steps_json": dump_json(
                    [step.as_dict() for step in analysis.steps]
                ),
                "error": None,
            },
        )
        retained_paths = [
            Path(record["screenshot_path"])
            for record in records
            if record.get("screenshot_path")
        ]
        _cleanup_frame_paths(
            screenshot_dir,
            [*previous_ai_frame_paths, *attempt_frame_paths],
            retained_paths,
        )
    except Exception as exc:
        _cleanup_frame_paths(screenshot_dir, attempt_frame_paths, [])
        _fail_active_trace_stage(trace)
        message = _error_message(exc)
        update_project(
            project_id,
            status="failed",
            error=message,
            analysis_trace_json=dump_json(trace),
        )


def _analysis_provider_label() -> str:
    if settings.llm_provider == "openai":
        model = settings.openai_model or "configured model"
        normalized = model.lower()
        supports_reasoning = normalized.startswith("gpt-5") or bool(
            re.match(r"^o[134](?:-|$)", normalized)
        )
        if supports_reasoning:
            return (
                f"OpenAI / {model} ({settings.openai_reasoning_effort} reasoning effort)"
            )
        return f"OpenAI / {model} (structured analysis)"
    if settings.llm_provider == "azure_openai":
        deployment = settings.azure_openai_deployment or "configured deployment"
        return f"Azure OpenAI / {deployment} (structured analysis)"
    return "deterministic transcript heuristics (mock provider; no LLM call)"


def _new_plan_trace() -> dict:
    """Compact operational progress for the collaborative planning stage."""

    return {
        "notice": (
            "Operational progress and concise rationale only. Screenshot choices "
            "remain subject to human review."
        ),
        "process_overview": None,
        "workflow_phases": [],
        "model_summary": None,
        "stages": [
            {
                "id": "transcript",
                "label": "Source preparation",
                "status": "in_progress",
                "summary": "Reading the transcript supplied with the recording.",
                "completed": 0,
                "total": 1,
            },
            {
                "id": "screens",
                "label": "Screen-change scan",
                "status": "pending",
                "summary": "Waiting to find where the recorded screen changes.",
                "completed": 0,
                "total": 1,
            },
            {
                "id": "model",
                "label": "Document planning",
                "status": "pending",
                "summary": "Waiting to propose a purpose-led outline.",
                "completed": 0,
                "total": 1,
            },
            {
                "id": "selection",
                "label": "Marker suggestions",
                "status": "pending",
                "summary": "Waiting to suggest useful video moments from transcript cues.",
                "completed": 0,
                "total": 0,
            },
            {
                "id": "frames",
                "label": "Review images",
                "status": "pending",
                "summary": "Waiting to capture one image per proposed marker.",
                "completed": 0,
                "total": 0,
            },
            {
                "id": "vision",
                "label": "Human validation",
                "status": "pending",
                "summary": "The user will validate images against the video.",
                "completed": 0,
                "total": 0,
            },
        ],
    }


def _new_analysis_trace() -> dict:
    return {
        "notice": (
            "These are concise, user-safe decision summaries and source evidence. "
            "They do not expose private model chain-of-thought."
        ),
        "process_overview": None,
        "workflow_phases": [],
        "model_summary": None,
        "stages": [
            {
                "id": "transcript",
                "label": "Transcript parsed",
                "status": "in_progress",
                "summary": "Reading and validating every timestamped transcript segment.",
                "completed": 0,
                "total": 1,
            },
            {
                "id": "model",
                "label": "Session analysis",
                "status": "pending",
                "summary": "Waiting to build the complete chronological session record.",
                "completed": 0,
                "total": 1,
            },
            {
                "id": "selection",
                "label": "Screenshot coverage",
                "status": "pending",
                "summary": "Waiting to identify distinct documentation states.",
                "completed": 0,
                "total": 0,
            },
            {
                "id": "frames",
                "label": "Frame extraction",
                "status": "pending",
                "summary": "Waiting to extract nearby frame options.",
                "completed": 0,
                "total": 0,
            },
            {
                "id": "vision",
                "label": "Frame review",
                "status": "pending",
                "summary": "Waiting to review extracted frames for each proposal.",
                "completed": 0,
                "total": 0,
            },
        ],
    }


def _set_trace_stage(
    trace: dict,
    stage_id: str,
    status: str,
    summary: str,
    completed: int | None = None,
    total: int | None = None,
) -> None:
    stage = next(item for item in trace["stages"] if item["id"] == stage_id)
    stage["status"] = status
    stage["summary"] = summary
    if completed is not None:
        stage["completed"] = completed
    if total is not None:
        stage["total"] = total


def _fail_active_trace_stage(trace: dict) -> None:
    for stage in reversed(trace.get("stages", [])):
        if stage.get("status") == "in_progress":
            stage["status"] = "failed"
            stage["summary"] = "This stage failed. See the project error for details."
            return


def _candidate_frame_timestamps(proposal: CandidateProposal) -> list[float]:
    start = proposal.window_start
    end = proposal.window_end
    if start is None:
        start = max(0.0, proposal.timestamp - 1.25)
    if end is None:
        end = proposal.timestamp + 1.25
    if end - start < 0.5:
        end = start + 0.5
    span = end - start
    target = min(max(proposal.timestamp, start), end)
    values = [start + span * 0.15, target, start + span * 0.88]
    if abs(values[1] - values[0]) < 0.05 or abs(values[2] - values[1]) < 0.05:
        values[1] = start + span * 0.55
    return [round(value, 3) for value in sorted(values)]


def _add_scene_coverage_proposals(
    proposals: list[CandidateProposal],
    changes: Sequence[VisualChange],
    events: Sequence[SessionEvent],
    segments: Sequence[TranscriptSegment],
    duration: float,
    *,
    max_candidates: int,
    minimum_spacing: float,
) -> tuple[list[CandidateProposal], int]:
    """Add visually distinct states without removing semantic proposals.

    Transcript-authored screenshot moments remain authoritative even when they
    occur close together (for example, a failed command followed by its fix).
    Scene changes only fill unused capacity and are grounded to the containing or
    nearest chronological event and transcript segment.
    """

    retained = list(proposals)
    capacity = max(0, max_candidates - len(retained))
    if capacity == 0 or not changes or not events or not segments:
        return retained, 0

    moments = merge_screenshot_moments(
        (proposal.timestamp for proposal in retained),
        changes,
        minimum_spacing_seconds=minimum_spacing,
        max_points=max_candidates,
    )
    scene_moments = [moment for moment in moments if moment.source != "transcript"]
    additions: list[CandidateProposal] = []
    for moment in scene_moments[:capacity]:
        timestamp = min(max(0.0, moment.timestamp), max(0.0, duration))
        event_index = _nearest_session_event_index(timestamp, events)
        segment_index = _nearest_transcript_segment_index(timestamp, segments)
        event = events[event_index]
        segment = segments[segment_index]
        evidence = segment.text.strip()
        score = moment.score if moment.score is not None else 0.0
        confidence = min(0.82, max(0.58, 0.58 + score))
        rationale = (
            "A distinct screen state was detected between transcript-authored moments. "
            "It is retained to provide visual coverage of the chronological session."
        )
        visual_goal = (
            f"Select the clearest stable frame that visibly represents this point in "
            f"the session event '{event.heading}'; reject it if the state is merely "
            "transitional, unreadable, or unrelated."
        )
        window_start = max(0.0, timestamp - 1.25)
        window_end = min(max(0.0, duration), timestamp + 1.25)
        if window_end - window_start < 0.5:
            window_start = max(0.0, window_end - 0.5)
        additions.append(
            CandidateProposal(
                timestamp=round(timestamp, 3),
                confidence=round(confidence, 3),
                reason=rationale,
                heading=(event.heading.strip()[:120] or "Session visual state"),
                body=(
                    event.what_happened.strip()[:1600]
                    or evidence.strip()[:1600]
                    or "A visually distinct state occurred during this session event."
                ),
                transcript_excerpt=evidence,
                decision_trace=CandidateDecisionTrace(
                    rationale=rationale,
                    evidence=(evidence,),
                    visual_goal=visual_goal,
                    confidence_label=_confidence_label(confidence),
                ),
                anchor_segment_index=segment_index,
                window_start=round(window_start, 3),
                window_end=round(window_end, 3),
                step_index=event_index,
                event_index=event_index,
                visual_kind="application_state",
            )
        )

    return sorted([*retained, *additions], key=lambda item: item.timestamp), len(additions)


def _nearest_session_event_index(
    timestamp: float, events: Sequence[SessionEvent]
) -> int:
    def distance(event: SessionEvent) -> tuple[float, float]:
        if event.start_timestamp <= timestamp <= event.end_timestamp:
            return (0.0, abs(timestamp - event.start_timestamp))
        return (
            min(
                abs(timestamp - event.start_timestamp),
                abs(timestamp - event.end_timestamp),
            ),
            abs(timestamp - event.start_timestamp),
        )

    return min(range(len(events)), key=lambda index: (*distance(events[index]), index))


def _nearest_transcript_segment_index(
    timestamp: float, segments: Sequence[TranscriptSegment]
) -> int:
    def distance(segment: TranscriptSegment) -> tuple[float, float]:
        if segment.start <= timestamp <= segment.end:
            return (0.0, abs(timestamp - segment.start))
        return (
            min(abs(timestamp - segment.start), abs(timestamp - segment.end)),
            abs(timestamp - segment.start),
        )

    return min(range(len(segments)), key=lambda index: (*distance(segments[index]), index))


def _persisted_event_index_for_timestamp(
    timestamp: float, events: Sequence[object]
) -> int | None:
    """Link a manual or moved screenshot to its nearest persisted session event."""

    candidates: list[tuple[float, float, int]] = []
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        try:
            start = max(0.0, float(event.get("start_timestamp", 0)))
            end = max(start, float(event.get("end_timestamp", start)))
        except (TypeError, ValueError):
            continue
        if start <= timestamp <= end:
            distance = 0.0
        else:
            distance = min(abs(timestamp - start), abs(timestamp - end))
        candidates.append((distance, abs(timestamp - start), index))
    return min(candidates)[2] if candidates else None


def _plan_section_id_for_timestamp(timestamp: float, plan: object) -> str | None:
    """Choose the nearest planned section for a user-added video marker."""

    if not isinstance(plan, dict):
        return None
    markers = plan.get("markers") or plan.get("screenshot_markers") or []
    nearest: list[tuple[float, str]] = []
    if isinstance(markers, list):
        for marker in markers:
            if not isinstance(marker, dict):
                continue
            section_id = marker.get("section_id")
            try:
                marker_timestamp = float(marker.get("timestamp"))
            except (TypeError, ValueError):
                continue
            if isinstance(section_id, str) and section_id.strip():
                nearest.append((abs(timestamp - marker_timestamp), section_id.strip()))
    if nearest:
        return min(nearest, key=lambda item: item[0])[1]

    sections = plan.get("sections") or []
    if isinstance(sections, list):
        for section in sections:
            if isinstance(section, dict):
                section_id = section.get("section_id") or section.get("id")
                if isinstance(section_id, str) and section_id.strip():
                    return section_id.strip()
    return None


def _nearest_frame_selections(
    proposals: list[CandidateProposal], frame_options: list[list[FrameOption]]
) -> list[VisualSelection]:
    selections: list[VisualSelection] = []
    for index, (proposal, options) in enumerate(zip(proposals, frame_options)):
        if not options:
            selections.append(
                VisualSelection(
                    candidate_index=index,
                    selected_label=None,
                    confidence=0,
                    rationale="No usable frame was extracted in this candidate window.",
                    visible_evidence="No frame was available.",
                )
            )
            continue
        selected = min(options, key=lambda item: abs(item.timestamp - proposal.timestamp))
        selections.append(
            VisualSelection(
                candidate_index=index,
                selected_label=selected.label,
                confidence=0.5,
                rationale="Visual semantic review was disabled; the nearest grounded frame was used.",
                visible_evidence="The selected frame was not semantically verified.",
            )
        )
    return selections


def _merge_visual_trace(
    proposal: CandidateProposal, visual: VisualSelection
) -> dict[str, object]:
    base = proposal.decision_trace or CandidateDecisionTrace(
        rationale=proposal.reason,
        evidence=(proposal.transcript_excerpt,),
        visual_goal=proposal.reason,
        confidence_label=_confidence_label(proposal.confidence),
    )
    rationale = f"{base.rationale} Visual check: {visual.rationale}".strip()
    evidence = list(base.evidence)
    combined_confidence = (proposal.confidence + visual.confidence) / 2
    return {
        "rationale": rationale[:1200],
        "evidence": evidence[:5],
        "visual_goal": base.visual_goal,
        "visual_evidence": visual.visible_evidence or None,
        "confidence_label": _confidence_label(combined_confidence),
    }


def _confidence_label(value: float) -> str:
    if value >= 0.8:
        return "high"
    if value >= 0.55:
        return "medium"
    return "low"


def _error_message(exc: Exception) -> str:
    message = str(exc).strip()
    return message or f"{type(exc).__name__} occurred without an error message."


def _cleanup_frame_paths(
    screenshot_dir: Path,
    candidates: list[Path],
    retained: list[Path],
) -> None:
    """Remove generated AI frame alternatives without touching manual screenshots."""

    root = screenshot_dir.resolve()
    retained_paths = {path.resolve() for path in retained}
    for path in {item.resolve() for item in candidates}:
        try:
            path.relative_to(root)
        except ValueError:
            continue
        if path in retained_paths:
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError:
            # Cleanup must not turn a successful analysis into a failed run.
            pass


def _cleanup_export_paths(
    export_dir: Path,
    candidates: Sequence[Path | None],
    *,
    retained: Sequence[Path | None] = (),
) -> None:
    """Remove only known generated export files inside this project's export dir."""

    root = export_dir.resolve()
    retained_paths = {path.resolve() for path in retained if path is not None}
    for candidate in candidates:
        if candidate is None:
            continue
        path = candidate.resolve()
        try:
            path.relative_to(root)
        except ValueError:
            continue
        if path in retained_paths:
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError:
            # Cleanup must not invalidate an otherwise successful replacement.
            pass


def _project_response(project: dict) -> ProjectResponse:
    project_id = project["id"]
    candidates = []
    candidate_records = list_candidates(project_id)
    for candidate in candidate_records:
        decision_trace = load_json(candidate.get("decision_trace_json"), None)
        if decision_trace is None:
            decision_trace = {
                "rationale": candidate["reason"],
                "evidence": (
                    [candidate["transcript_excerpt"]]
                    if candidate["transcript_excerpt"]
                    else []
                ),
                "visual_goal": "Capture the documented state at this timestamp.",
                "confidence_label": _confidence_label(candidate["confidence"]),
            }
        candidate_payload = dict(candidate)
        candidate_payload.pop("decision_trace_json", None)
        candidates.append(
            {
                **candidate_payload,
                "feedback": candidate.get("user_feedback") or "",
                "decision_trace": decision_trace,
                "screenshot_url": path_to_url(candidate["screenshot_path"], project_id),
            }
        )

    draft = load_json(project["draft_json"], None)
    if isinstance(draft, dict) and isinstance(draft.get("sections"), list):
        draft = build_draft(project, candidate_records)
    if draft:
        for collection_name in ("sections", "session_events", "steps"):
            for item in draft.get(collection_name, []):
                _attach_draft_screenshot_urls(item, project_id)
        for screenshot in draft.get("supplemental_screenshots", []):
            screenshot["screenshot_url"] = path_to_url(
                screenshot.get("screenshot_path"), project_id
            )

    return ProjectResponse(
        id=project_id,
        created_at=project.get("created_at"),
        updated_at=project.get("updated_at"),
        status=project["status"],
        template=project["template"],
        name=(project.get("name") or Path(project["video_filename"]).stem),
        purpose=(
            project.get("purpose")
            or "Create clear documentation from this recording."
        ),
        audience=project.get("audience"),
        additional_instructions=project.get("additional_instructions"),
        video_filename=project["video_filename"],
        transcript_filename=project["transcript_filename"],
        video_url=path_to_url(project["video_path"], project_id),
        transcript_url=path_to_url(project["transcript_path"], project_id),
        title=project["title"],
        summary=project["summary"],
        analysis_trace=load_json(project.get("analysis_trace_json"), None),
        document_plan=load_json(project.get("document_plan_json"), None),
        revision_history=load_json(project.get("revision_history_json"), []),
        session_events=load_json(project.get("session_events_json"), []),
        draft=draft,
        docx_ready=bool(project["docx_path"]),
        pdf_ready=bool(project["pdf_path"]),
        error=project["error"],
        candidates=candidates,
        cost=usage.summarize(load_json(project.get("usage_json"), [])),
        glossary=project.get("glossary"),
        budget_usd=project.get("budget_usd"),
        options=_options(project),
        session_type=project.get("session_type"),
        session_label=project.get("session_label"),
        detail_level=normalize_detail_level(project.get("detail_level")),
        crop=_crop_response(project),
        screen_changes=_screen_navigation(project),
    )


def _attach_draft_screenshot_urls(item: dict, project_id: str) -> None:
    """Expose every accepted image while retaining the legacy singular URL."""

    paths = item.get("screenshot_paths")
    if not isinstance(paths, list):
        paths = [item.get("screenshot_path")] if item.get("screenshot_path") else []
    item["screenshot_urls"] = [
        url for path in paths if (url := path_to_url(path, project_id))
    ]
    item["screenshot_url"] = (
        item["screenshot_urls"][0] if item["screenshot_urls"] else None
    )
    for screenshot in item.get("screenshots", []):
        if isinstance(screenshot, dict):
            screenshot["screenshot_url"] = path_to_url(
                screenshot.get("screenshot_path"), project_id
            )


def _require_project(project_id: str) -> dict:
    try:
        return get_project(project_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found.") from exc


def _reject_busy_mutation(project: dict, action: str) -> None:
    if project.get("status") in _BUSY_STATUSES:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Cannot {action} while the project is {project['status']}. "
                "Wait for the active operation to finish and try again."
            ),
        )


def _require_resolved_markers(candidates: Sequence[dict]) -> None:
    unresolved = [item for item in candidates if item.get("status") == "suggested"]
    if unresolved:
        raise HTTPException(
            status_code=409,
            detail=(
                "Resolve every proposed screenshot before continuing: approve it, "
                "remove it, or replace it."
            ),
        )
    unavailable = [
        item
        for item in candidates
        if item.get("status") in _APPROVED_MARKER_STATUSES
        and (
            not item.get("screenshot_path")
            or not Path(str(item.get("screenshot_path"))).is_file()
        )
    ]
    if unavailable:
        raise HTTPException(
            status_code=409,
            detail=(
                "One or more approved screenshots are unavailable. Move the marker "
                "to recapture it, or remove it before continuing."
            ),
        )


def _validate_draft_sections(
    sections: Sequence[DraftSectionInput],
    plan: object,
    candidates: Sequence[dict],
) -> None:
    """Keep editor saves aligned with the approved plan and marker ownership."""

    if not isinstance(plan, dict) or not isinstance(plan.get("sections"), list):
        raise HTTPException(status_code=409, detail="The reviewed plan is invalid.")
    planned_ids = [
        str(item.get("section_id"))
        for item in plan["sections"]
        if isinstance(item, dict) and item.get("section_id")
    ]
    submitted_ids = [section.section_id for section in sections]
    if len(submitted_ids) != len(set(submitted_ids)):
        raise HTTPException(status_code=422, detail="Draft section IDs must be unique.")
    # Every reviewed plan section must survive, but AI revisions may append
    # extra sections (glossary, action items, ...) beyond the plan.
    submitted_set = set(submitted_ids)
    if any(planned_id not in submitted_set for planned_id in planned_ids):
        raise HTTPException(
            status_code=422,
            detail="The editable draft must retain every reviewed plan section.",
        )

    approved = {
        item["id"]: item.get("section_id")
        for item in candidates
        if item.get("status") in _APPROVED_MARKER_STATUSES
    }
    seen_markers: set[str] = set()
    for section in sections:
        for marker_id in section.marker_ids:
            if marker_id in seen_markers:
                raise HTTPException(
                    status_code=422,
                    detail="A screenshot marker can appear in only one document section.",
                )
            if marker_id not in approved:
                raise HTTPException(
                    status_code=422,
                    detail="Draft screenshots must reference approved markers only.",
                )
            expected_section = approved[marker_id]
            if expected_section and expected_section != section.section_id:
                raise HTTPException(
                    status_code=422,
                    detail="A screenshot marker cannot be moved to an unrelated plan section.",
                )
            seen_markers.add(marker_id)


def _persist_upload(upload: UploadFile, target: Path) -> None:
    with target.open("wb") as handle:
        shutil.copyfileobj(upload.file, handle)


def safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "upload.bin"
