from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import get_settings


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    except Exception:
        conn.rollback()
        raise
    else:
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                template TEXT NOT NULL,
                name TEXT,
                purpose TEXT,
                audience TEXT,
                additional_instructions TEXT,
                video_filename TEXT NOT NULL,
                transcript_filename TEXT NOT NULL,
                video_path TEXT NOT NULL,
                transcript_path TEXT NOT NULL,
                title TEXT,
                summary TEXT,
                document_plan_json TEXT,
                revision_history_json TEXT,
                analysis_trace_json TEXT,
                session_events_json TEXT,
                procedure_steps_json TEXT,
                draft_json TEXT,
                docx_path TEXT,
                pdf_path TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candidates (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                section_id TEXT,
                event_index INTEGER,
                step_index INTEGER,
                timestamp REAL NOT NULL,
                confidence REAL NOT NULL,
                reason TEXT NOT NULL,
                decision_trace_json TEXT,
                heading TEXT NOT NULL,
                body TEXT NOT NULL,
                user_feedback TEXT NOT NULL DEFAULT '',
                transcript_excerpt TEXT NOT NULL,
                screenshot_path TEXT,
                status TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(project_id) REFERENCES projects(id)
            )
            """
        )
        _ensure_column(conn, "projects", "analysis_trace_json", "TEXT")
        _ensure_column(conn, "projects", "name", "TEXT")
        _ensure_column(conn, "projects", "purpose", "TEXT")
        _ensure_column(conn, "projects", "audience", "TEXT")
        _ensure_column(conn, "projects", "additional_instructions", "TEXT")
        _ensure_column(conn, "projects", "document_plan_json", "TEXT")
        _ensure_column(conn, "projects", "revision_history_json", "TEXT")
        _ensure_column(conn, "projects", "session_events_json", "TEXT")
        _ensure_column(conn, "projects", "procedure_steps_json", "TEXT")
        _ensure_column(conn, "projects", "usage_json", "TEXT")
        _ensure_column(conn, "projects", "glossary", "TEXT")
        _ensure_column(conn, "projects", "budget_usd", "REAL")
        _ensure_column(conn, "projects", "crop_json", "TEXT")
        _ensure_column(conn, "projects", "screen_timeline_json", "TEXT")
        _ensure_column(conn, "projects", "options_json", "TEXT")
        _ensure_column(conn, "projects", "session_type", "TEXT")
        _ensure_column(conn, "projects", "session_label", "TEXT")
        _ensure_column(conn, "projects", "detail_level", "TEXT")
        _ensure_column(conn, "candidates", "decision_trace_json", "TEXT")
        _ensure_column(conn, "candidates", "section_id", "TEXT")
        _ensure_column(conn, "candidates", "user_feedback", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "candidates", "event_index", "INTEGER")
        _ensure_column(conn, "candidates", "step_index", "INTEGER")
        conn.commit()


def _ensure_column(
    conn: sqlite3.Connection, table: str, column: str, definition: str
) -> None:
    columns = {
        row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def create_project(record: dict[str, Any]) -> dict[str, Any]:
    now = utc_now()
    payload = {
        "status": "uploaded",
        "name": None,
        "purpose": None,
        "audience": None,
        "additional_instructions": None,
        "title": None,
        "summary": None,
        "document_plan_json": None,
        "revision_history_json": None,
        "analysis_trace_json": None,
        "session_events_json": None,
        "procedure_steps_json": None,
        "draft_json": None,
        "docx_path": None,
        "pdf_path": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
        **record,
    }
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO projects (
                id, status, template, name, purpose, audience, additional_instructions,
                video_filename, transcript_filename,
                video_path, transcript_path, title, summary, draft_json,
                document_plan_json, revision_history_json, analysis_trace_json,
                session_events_json, procedure_steps_json,
                docx_path, pdf_path, error,
                created_at, updated_at
            )
            VALUES (
                :id, :status, :template, :name, :purpose, :audience, :additional_instructions,
                :video_filename, :transcript_filename,
                :video_path, :transcript_path, :title, :summary, :draft_json,
                :document_plan_json, :revision_history_json, :analysis_trace_json,
                :session_events_json, :procedure_steps_json,
                :docx_path, :pdf_path, :error, :created_at, :updated_at
            )
            """,
            payload,
        )
        conn.commit()
    return get_project(payload["id"])


def get_project(project_id: str) -> dict[str, Any]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    if row is None:
        raise KeyError(project_id)
    return dict(row)


def list_projects() -> list[dict[str, Any]]:
    """Return jobs newest-first for the dashboard."""

    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM projects ORDER BY updated_at DESC, created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def update_project(project_id: str, **fields: Any) -> dict[str, Any]:
    fields["updated_at"] = utc_now()
    assignments = ", ".join(f"{key} = :{key}" for key in fields)
    payload = {"id": project_id, **fields}
    with _connect() as conn:
        conn.execute(f"UPDATE projects SET {assignments} WHERE id = :id", payload)
        conn.commit()
    return get_project(project_id)


def append_usage(project_id: str, entries: list[dict[str, Any]]) -> None:
    """Append AI usage entries to a job's ledger in one write transaction."""

    if not entries:
        return
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT usage_json FROM projects WHERE id = ?", (project_id,)
        ).fetchone()
        if row is None:
            return
        current = load_json(row["usage_json"], [])
        if not isinstance(current, list):
            current = []
        conn.execute(
            "UPDATE projects SET usage_json = ? WHERE id = ?",
            (dump_json([*current, *entries]), project_id),
        )


def list_candidates(project_id: str) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM candidates
            WHERE project_id = ?
            ORDER BY timestamp ASC, created_at ASC
            """,
            (project_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_candidate(candidate_id: str) -> dict[str, Any] | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM candidates WHERE id = ?", (candidate_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def upsert_candidate(record: dict[str, Any]) -> dict[str, Any]:
    now = utc_now()
    current = get_candidate(record["id"])
    payload = {
        "created_at": now if current is None else current["created_at"],
        "updated_at": now,
        "decision_trace_json": (
            None if current is None else current.get("decision_trace_json")
        ),
        "section_id": None if current is None else current.get("section_id"),
        "user_feedback": "" if current is None else current.get("user_feedback", ""),
        "event_index": None if current is None else current.get("event_index"),
        "step_index": None if current is None else current.get("step_index"),
        **record,
    }
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO candidates (
                id, project_id, section_id, event_index, step_index, timestamp, confidence, reason,
                decision_trace_json, heading, body, user_feedback, transcript_excerpt, screenshot_path,
                status, source, created_at, updated_at
            )
            VALUES (
                :id, :project_id, :section_id, :event_index, :step_index, :timestamp, :confidence, :reason,
                :decision_trace_json, :heading, :body, :user_feedback, :transcript_excerpt, :screenshot_path,
                :status, :source, :created_at, :updated_at
            )
            ON CONFLICT(id) DO UPDATE SET
                section_id = excluded.section_id,
                event_index = excluded.event_index,
                step_index = excluded.step_index,
                timestamp = excluded.timestamp,
                confidence = excluded.confidence,
                reason = excluded.reason,
                decision_trace_json = excluded.decision_trace_json,
                heading = excluded.heading,
                body = excluded.body,
                user_feedback = excluded.user_feedback,
                transcript_excerpt = excluded.transcript_excerpt,
                screenshot_path = excluded.screenshot_path,
                status = excluded.status,
                source = excluded.source,
                updated_at = excluded.updated_at
            """,
            payload,
        )
        conn.commit()
    return get_candidate(record["id"]) or payload


def upsert_candidates(
    project_id: str,
    records: list[dict[str, Any]],
    *,
    project_updates: dict[str, Any] | None = None,
) -> None:
    """Atomically upsert a reviewed candidate batch and its project state."""

    now = utc_now()
    payloads = [
        {
            "created_at": now,
            "updated_at": now,
            "decision_trace_json": None,
            "section_id": None,
            "user_feedback": "",
            "event_index": None,
            "step_index": None,
            **record,
            "project_id": project_id,
        }
        for record in records
    ]
    candidate_ids = [payload["id"] for payload in payloads]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("A candidate patch cannot contain duplicate candidate IDs.")

    with _connect() as conn:
        if candidate_ids:
            placeholders = ", ".join("?" for _ in candidate_ids)
            existing = conn.execute(
                f"SELECT id, project_id FROM candidates WHERE id IN ({placeholders})",
                candidate_ids,
            ).fetchall()
            foreign_ids = [
                row["id"] for row in existing if row["project_id"] != project_id
            ]
            if foreign_ids:
                raise ValueError(
                    "A candidate ID in this patch belongs to another project."
                )

            conn.executemany(
                """
                INSERT INTO candidates (
                    id, project_id, section_id, event_index, step_index, timestamp, confidence, reason,
                    decision_trace_json, heading, body, user_feedback, transcript_excerpt,
                    screenshot_path, status, source, created_at, updated_at
                )
                VALUES (
                    :id, :project_id, :section_id, :event_index, :step_index, :timestamp, :confidence, :reason,
                    :decision_trace_json, :heading, :body, :user_feedback, :transcript_excerpt,
                    :screenshot_path, :status, :source, :created_at, :updated_at
                )
                ON CONFLICT(id) DO UPDATE SET
                    section_id = excluded.section_id,
                    event_index = excluded.event_index,
                    step_index = excluded.step_index,
                    timestamp = excluded.timestamp,
                    confidence = excluded.confidence,
                    reason = excluded.reason,
                    decision_trace_json = excluded.decision_trace_json,
                    heading = excluded.heading,
                    body = excluded.body,
                    user_feedback = excluded.user_feedback,
                    transcript_excerpt = excluded.transcript_excerpt,
                    screenshot_path = excluded.screenshot_path,
                    status = excluded.status,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                payloads,
            )

        if project_updates:
            final_fields = {**project_updates, "updated_at": now}
            assignments = ", ".join(
                f"{key} = :{key}" for key in final_fields
            )
            result = conn.execute(
                f"UPDATE projects SET {assignments} WHERE id = :project_id",
                {"project_id": project_id, **final_fields},
            )
            if result.rowcount != 1:
                raise KeyError(project_id)


def replace_ai_candidates(
    project_id: str,
    records: list[dict[str, Any]],
    *,
    project_updates: dict[str, Any] | None = None,
    manual_event_links: dict[str, int | None] | None = None,
    manual_section_links: dict[str, str | None] | None = None,
) -> list[dict[str, Any]]:
    """Atomically replace AI suggestions and optionally finalize the project.

    Manual screenshots survive re-analysis, but prior event/section links may no
    longer describe the new analysis. The optional link maps remap those rows in
    the same transaction as the new plan and AI suggestions.
    """

    now = utc_now()
    payloads = [
        {
            "created_at": now,
            "updated_at": now,
            "decision_trace_json": None,
            "section_id": None,
            "user_feedback": "",
            "event_index": None,
            "step_index": None,
            **record,
            "project_id": project_id,
            "source": "ai",
        }
        for record in records
    ]
    with _connect() as conn:
        conn.execute(
            "DELETE FROM candidates WHERE project_id = ? AND source = 'ai'",
            (project_id,),
        )
        if payloads:
            conn.executemany(
                """
                INSERT INTO candidates (
                    id, project_id, section_id, event_index, step_index, timestamp, confidence, reason, decision_trace_json,
                    heading, body, user_feedback, transcript_excerpt, screenshot_path, status, source,
                    created_at, updated_at
                )
                VALUES (
                    :id, :project_id, :section_id, :event_index, :step_index, :timestamp, :confidence, :reason, :decision_trace_json,
                    :heading, :body, :user_feedback, :transcript_excerpt, :screenshot_path, :status, :source,
                    :created_at, :updated_at
                )
                """,
                payloads,
            )
        if manual_event_links:
            conn.executemany(
                """
                UPDATE candidates
                SET event_index = :event_index,
                    step_index = :event_index,
                    updated_at = :updated_at
                WHERE id = :id AND project_id = :project_id AND source = 'manual'
                """,
                [
                    {
                        "id": candidate_id,
                        "project_id": project_id,
                        "event_index": event_index,
                        "updated_at": now,
                    }
                    for candidate_id, event_index in manual_event_links.items()
                ],
            )
        if manual_section_links:
            conn.executemany(
                """
                UPDATE candidates
                SET section_id = :section_id,
                    updated_at = :updated_at
                WHERE id = :id AND project_id = :project_id AND source = 'manual'
                """,
                [
                    {
                        "id": candidate_id,
                        "project_id": project_id,
                        "section_id": section_id,
                        "updated_at": now,
                    }
                    for candidate_id, section_id in manual_section_links.items()
                ],
            )
        if project_updates:
            final_fields = {**project_updates, "updated_at": now}
            assignments = ", ".join(
                f"{key} = :{key}" for key in final_fields
            )
            conn.execute(
                f"UPDATE projects SET {assignments} WHERE id = :project_id",
                {"project_id": project_id, **final_fields},
            )
        conn.commit()
    return [item for item in list_candidates(project_id) if item["source"] == "ai"]


def swap_ai_candidates(
    project_id: str,
    remove_ids: list[str],
    records: list[dict[str, Any]],
    *,
    project_updates: dict[str, Any] | None = None,
) -> None:
    """Atomically delete some AI suggestions, insert new ones, update the project.

    Used when a reviewer redoes part of the suggestions: kept and manual
    screenshots are untouched, only the listed AI rows are replaced.
    """

    now = utc_now()
    payloads = [
        {
            "created_at": now,
            "updated_at": now,
            "decision_trace_json": None,
            "section_id": None,
            "user_feedback": "",
            "event_index": None,
            "step_index": None,
            **record,
            "project_id": project_id,
            "source": "ai",
        }
        for record in records
    ]
    with _connect() as conn:
        if remove_ids:
            conn.executemany(
                "DELETE FROM candidates WHERE id = ? AND project_id = ? AND source = 'ai'",
                [(candidate_id, project_id) for candidate_id in remove_ids],
            )
        if payloads:
            conn.executemany(
                """
                INSERT INTO candidates (
                    id, project_id, section_id, event_index, step_index, timestamp, confidence, reason, decision_trace_json,
                    heading, body, user_feedback, transcript_excerpt, screenshot_path, status, source,
                    created_at, updated_at
                )
                VALUES (
                    :id, :project_id, :section_id, :event_index, :step_index, :timestamp, :confidence, :reason, :decision_trace_json,
                    :heading, :body, :user_feedback, :transcript_excerpt, :screenshot_path, :status, :source,
                    :created_at, :updated_at
                )
                """,
                payloads,
            )
        if project_updates:
            final_fields = {**project_updates, "updated_at": now}
            assignments = ", ".join(f"{key} = :{key}" for key in final_fields)
            conn.execute(
                f"UPDATE projects SET {assignments} WHERE id = :project_id",
                {"project_id": project_id, **final_fields},
            )
        conn.commit()


def dump_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, indent=2)


def load_json(value: str | None, default: Any) -> Any:
    if not value:
        return default
    return json.loads(value)


def path_to_url(path_value: str | None, project_id: str) -> str | None:
    if not path_value:
        return None
    path = Path(path_value)
    try:
        relative = path.relative_to(get_settings().projects_dir / project_id)
    except ValueError:
        return None
    return f"/assets/{project_id}/{relative.as_posix()}"
