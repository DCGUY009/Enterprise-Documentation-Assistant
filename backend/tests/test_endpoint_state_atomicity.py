from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

from fastapi import HTTPException

from app.main import create_draft, export_project, patch_candidates
from app.models import CandidatePatchRequest


_BUSY_STATUSES = ("queued", "analyzing", "extracting", "exporting")


def _patch_payload(*candidate_ids: str) -> CandidatePatchRequest:
    return CandidatePatchRequest.model_validate(
        {
            "candidates": [
                {
                    "id": candidate_id,
                    "timestamp": float(index * 10),
                    "heading": f"Edited {candidate_id}",
                    "body": f"Edited documentation for {candidate_id}.",
                    "status": "approved",
                }
                for index, candidate_id in enumerate(candidate_ids, start=1)
            ]
        }
    )


def _candidate(candidate_id: str, timestamp: float, screenshot_path: str) -> dict:
    return {
        "id": candidate_id,
        "project_id": "project-1",
        "event_index": 0,
        "step_index": 0,
        "timestamp": timestamp,
        "confidence": 0.8,
        "reason": "Grounded screenshot evidence.",
        "decision_trace_json": None,
        "heading": f"Original {candidate_id}",
        "body": f"Original documentation for {candidate_id}.",
        "transcript_excerpt": "Grounded transcript evidence.",
        "screenshot_path": screenshot_path,
        "status": "suggested",
        "source": "ai",
    }


class BusyEndpointContractTests(unittest.TestCase):
    def test_candidate_patch_returns_409_for_every_busy_state(self):
        payload = _patch_payload("candidate-1")
        for status in _BUSY_STATUSES:
            with self.subTest(status=status), patch(
                "app.main._require_project",
                return_value={"id": "project-1", "status": status},
            ), patch("app.main.list_candidates") as list_candidates:
                with self.assertRaises(HTTPException) as raised:
                    patch_candidates("project-1", payload)

                self.assertEqual(raised.exception.status_code, 409)
                self.assertIn(status, raised.exception.detail)
                list_candidates.assert_not_called()

    def test_draft_returns_409_for_every_busy_state(self):
        for status in _BUSY_STATUSES:
            with self.subTest(status=status), patch(
                "app.main._require_project",
                return_value={"id": "project-1", "status": status},
            ), patch("app.main.build_draft") as build_draft:
                with self.assertRaises(HTTPException) as raised:
                    create_draft("project-1")

                self.assertEqual(raised.exception.status_code, 409)
                self.assertIn(status, raised.exception.detail)
                build_draft.assert_not_called()

    def test_export_returns_409_for_every_busy_state(self):
        for status in _BUSY_STATUSES:
            with self.subTest(status=status), patch(
                "app.main._require_project",
                return_value={"id": "project-1", "status": status},
            ), patch("app.main.generate_docx") as generate_docx:
                with self.assertRaises(HTTPException) as raised:
                    export_project("project-1")

                self.assertEqual(raised.exception.status_code, 409)
                self.assertIn(status, raised.exception.detail)
                generate_docx.assert_not_called()


class CandidateStagingFailureContractTests(unittest.TestCase):
    def test_failed_frame_staging_preserves_project_and_prior_export_pointers(self):
        project = {
            "id": "project-1",
            "status": "complete",
            "video_path": "recording.mp4",
            "draft_json": json.dumps({"title": "Published draft"}),
            "docx_path": "exports/published.docx",
            "pdf_path": "exports/published.pdf",
            "error": None,
            "procedure_steps_json": json.dumps(
                [
                    {"heading": "Original candidate-1", "body": "Original one."},
                    {"heading": "Original candidate-2", "body": "Original two."},
                ]
            ),
            "session_events_json": None,
        }
        before = copy.deepcopy(project)
        current = [
            _candidate("candidate-1", 1, "screenshots/candidate-1.jpg"),
            {**_candidate("candidate-2", 2, "screenshots/candidate-2.jpg"), "step_index": 1},
        ]
        extraction_count = 0

        def stage_frame(_video, _timestamp, output_path):
            nonlocal extraction_count
            extraction_count += 1
            if extraction_count == 2:
                raise RuntimeError("second staged frame failed")
            return output_path

        with patch(
            "app.main.settings",
            SimpleNamespace(projects_dir=Path("endpoint-test-projects")),
        ), patch("app.main._require_project", return_value=project), patch(
            "app.main.list_candidates", return_value=current
        ), patch(
            "app.main.extract_frame", side_effect=stage_frame
        ), patch(
            "app.main.upsert_candidates"
        ) as upsert_candidates, patch(
            "app.main.update_project"
        ) as update_project, patch(
            "app.main._cleanup_frame_paths"
        ) as cleanup:
            with self.assertRaises(HTTPException) as raised:
                patch_candidates(
                    "project-1", _patch_payload("candidate-1", "candidate-2")
                )

        self.assertEqual(raised.exception.status_code, 500)
        self.assertIn("second staged frame failed", raised.exception.detail)
        self.assertEqual(project, before)
        upsert_candidates.assert_not_called()
        update_project.assert_not_called()
        cleanup.assert_called_once()
        cleanup_args = cleanup.call_args.args
        self.assertEqual(cleanup_args[0], Path("endpoint-test-projects/project-1/screenshots"))
        self.assertEqual(len(cleanup_args[1]), 2)
        self.assertEqual(cleanup_args[2], [])


class ExportAtomicityContractTests(unittest.TestCase):
    def test_finalize_failure_restores_previous_status_and_only_cleans_staged_exports(self):
        old_docx = "exports/published.docx"
        old_pdf = "exports/published.pdf"
        old_draft = json.dumps({"title": "Previously published draft"})
        project = {
            "id": "project-1",
            "status": "complete",
            "title": "Previously published",
            "summary": "Previous summary.",
            "draft_json": old_draft,
            "docx_path": old_docx,
            "pdf_path": old_pdf,
            "error": None,
        }
        update_count = 0

        def update_project(_project_id, **fields):
            nonlocal update_count
            update_count += 1
            if update_count == 2:
                raise RuntimeError("database finalize failed")
            project.update(fields)
            return dict(project)

        def convert(docx_path: Path, _export_dir: Path) -> Path:
            return docx_path.with_suffix(".pdf")

        with patch(
            "app.main.settings",
            SimpleNamespace(projects_dir=Path("endpoint-test-projects")),
        ), patch("app.main.uuid4", return_value=SimpleNamespace(hex="failed-export")), patch(
            "app.main._require_project", return_value=project
        ), patch(
            "app.main.update_project", side_effect=update_project
        ) as update, patch(
            "app.main.list_candidates", return_value=[]
        ), patch(
            "app.main.build_draft",
            return_value={"title": "Fresh draft", "summary": "Fresh summary"},
        ), patch("app.main.generate_docx"), patch(
            "app.main.convert_docx_to_pdf", side_effect=convert
        ), patch(
            "app.main._cleanup_export_paths"
        ) as cleanup:
            with self.assertRaises(HTTPException) as raised:
                export_project("project-1")

        self.assertEqual(raised.exception.status_code, 500)
        self.assertEqual(project["status"], "complete")
        self.assertEqual(project["draft_json"], old_draft)
        self.assertEqual(project["docx_path"], old_docx)
        self.assertEqual(project["pdf_path"], old_pdf)
        self.assertEqual(update.call_count, 3)
        export_dir = Path("endpoint-test-projects/project-1/exports")
        staged_docx = export_dir / "documentation-failed-export.docx"
        staged_pdf = export_dir / "documentation-failed-export.pdf"
        cleanup.assert_called_once_with(export_dir, [staged_docx, staged_pdf])
        cleaned_paths = cleanup.call_args.args[1]
        self.assertNotIn(Path(old_docx), cleaned_paths)
        self.assertNotIn(Path(old_pdf), cleaned_paths)

    def test_successive_exports_rebuild_fresh_drafts_and_publish_unique_pointers(self):
        state = {
            "id": "project-1",
            "status": "complete",
            "title": "Old title",
            "summary": "Old summary",
            "draft_json": json.dumps({"title": "Stale cached draft"}),
            "docx_path": "exports/old.docx",
            "pdf_path": "exports/old.pdf",
            "error": None,
        }
        fresh_drafts = [
            {"title": "Fresh draft one", "summary": "Fresh summary one"},
            {"title": "Fresh draft two", "summary": "Fresh summary two"},
        ]
        build_inputs: list[tuple[dict, list[dict]]] = []
        generated_docx_paths: list[Path] = []

        def update_project(_project_id, **fields):
            state.update(fields)
            return dict(state)

        def build_draft(project, candidates):
            build_inputs.append((copy.deepcopy(project), copy.deepcopy(candidates)))
            return fresh_drafts[len(build_inputs) - 1]

        def generate_docx(_draft, output_path):
            generated_docx_paths.append(Path(output_path))

        with patch(
            "app.main.settings",
            SimpleNamespace(projects_dir=Path("endpoint-test-projects")),
        ), patch(
            "app.main.uuid4",
            side_effect=[SimpleNamespace(hex="export-one"), SimpleNamespace(hex="export-two")],
        ), patch(
            "app.main._require_project", side_effect=lambda _id: dict(state)
        ), patch(
            "app.main.update_project", side_effect=update_project
        ), patch(
            "app.main.get_project", side_effect=lambda _id: dict(state)
        ), patch(
            "app.main.list_candidates", return_value=[{"id": "current-candidate"}]
        ), patch(
            "app.main.build_draft", side_effect=build_draft
        ), patch(
            "app.main.generate_docx", side_effect=generate_docx
        ), patch(
            "app.main.convert_docx_to_pdf",
            side_effect=lambda docx, _directory: Path(docx).with_suffix(".pdf"),
        ), patch(
            "app.main._cleanup_export_paths"
        ) as cleanup, patch(
            "app.main._project_response", side_effect=lambda project: project
        ):
            first_response = export_project("project-1")
            second_response = export_project("project-1")

        expected_docx = [
            Path("endpoint-test-projects/project-1/exports/documentation-export-one.docx"),
            Path("endpoint-test-projects/project-1/exports/documentation-export-two.docx"),
        ]
        self.assertEqual(generated_docx_paths, expected_docx)
        self.assertNotEqual(generated_docx_paths[0], generated_docx_paths[1])
        self.assertEqual(len(build_inputs), 2)
        self.assertEqual(build_inputs[0][1], [{"id": "current-candidate"}])
        self.assertEqual(build_inputs[1][1], [{"id": "current-candidate"}])
        self.assertEqual(json.loads(first_response["draft_json"]), fresh_drafts[0])
        self.assertEqual(json.loads(second_response["draft_json"]), fresh_drafts[1])
        self.assertEqual(state["docx_path"], str(expected_docx[1]))
        self.assertEqual(state["pdf_path"], str(expected_docx[1].with_suffix(".pdf")))
        self.assertEqual(state["status"], "complete")
        self.assertEqual(cleanup.call_count, 2)
        self.assertEqual(
            cleanup.call_args_list[1],
            call(
                Path("endpoint-test-projects/project-1/exports"),
                [expected_docx[0], expected_docx[0].with_suffix(".pdf")],
                retained=[expected_docx[1], expected_docx[1].with_suffix(".pdf")],
            ),
        )


if __name__ == "__main__":
    unittest.main()
