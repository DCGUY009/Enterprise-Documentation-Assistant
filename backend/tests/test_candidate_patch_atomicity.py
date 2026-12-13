from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from app import db
from app.main import patch_candidates
from app.models import CandidatePatchRequest


def _candidate(
    candidate_id: str,
    screenshot_path: Path,
    *,
    timestamp: float,
    step_index: int,
) -> dict:
    return {
        "id": candidate_id,
        "project_id": "project-1",
        "step_index": step_index,
        "timestamp": timestamp,
        "confidence": 0.8,
        "reason": "Grounded decision.",
        "decision_trace_json": None,
        "heading": f"Step {step_index + 1}",
        "body": f"Perform step {step_index + 1}.",
        "transcript_excerpt": "Grounded transcript evidence.",
        "screenshot_path": str(screenshot_path),
        "status": "suggested",
        "source": "ai",
    }


class CandidatePatchEndpointAtomicityTests(unittest.TestCase):
    def test_later_extraction_failure_persists_no_candidate_or_step_edits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            screenshot_dir = root / "project-1" / "screenshots"
            screenshot_dir.mkdir(parents=True)
            old_paths = [
                screenshot_dir / "candidate-1.jpg",
                screenshot_dir / "candidate-2.jpg",
            ]
            for path in old_paths:
                path.write_bytes(b"old-frame")

            current = [
                _candidate("candidate-1", old_paths[0], timestamp=1, step_index=0),
                _candidate("candidate-2", old_paths[1], timestamp=2, step_index=1),
            ]
            project = {
                "id": "project-1",
                "status": "complete",
                "video_path": "video.mp4",
                "draft_json": '{"title":"existing draft"}',
                "docx_path": "existing.docx",
                "pdf_path": "existing.pdf",
                "procedure_steps_json": json.dumps(
                    [
                        {"heading": "Step 1", "body": "Perform step 1."},
                        {"heading": "Step 2", "body": "Perform step 2."},
                    ]
                ),
            }
            project_before = dict(project)
            payload = CandidatePatchRequest.model_validate(
                {
                    "candidates": [
                        {
                            "id": "candidate-1",
                            "timestamp": 10,
                            "heading": "Edited step 1",
                            "body": "Edited body 1.",
                            "status": "approved",
                        },
                        {
                            "id": "candidate-2",
                            "timestamp": 20,
                            "heading": "Edited step 2",
                            "body": "Edited body 2.",
                            "status": "approved",
                        },
                    ]
                }
            )
            extraction_count = 0

            def extract_frame(_video, _timestamp, output_path):
                nonlocal extraction_count
                extraction_count += 1
                output = Path(output_path)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(b"staged-frame")
                if extraction_count == 2:
                    raise RuntimeError("second extraction failed")
                return output

            with patch("app.main.settings", SimpleNamespace(projects_dir=root)), patch(
                "app.main._require_project", return_value=project
            ), patch("app.main.list_candidates", return_value=current), patch(
                "app.main.extract_frame", side_effect=extract_frame
            ), patch("app.main.upsert_candidates") as upsert_candidates, patch(
                "app.main.update_project", return_value=project
            ) as update_project:
                with self.assertRaises(HTTPException):
                    patch_candidates("project-1", payload)

            upsert_candidates.assert_not_called()
            update_project.assert_not_called()
            self.assertEqual(project, project_before)
            self.assertEqual(list(screenshot_dir.glob("*.staged.jpg")), [])
            self.assertTrue(all(path.read_bytes() == b"old-frame" for path in old_paths))

    def test_success_commits_one_batch_then_removes_replaced_frame(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            screenshot_dir = root / "project-1" / "screenshots"
            screenshot_dir.mkdir(parents=True)
            old_path = screenshot_dir / "candidate-1.jpg"
            old_path.write_bytes(b"old-frame")
            current = [_candidate("candidate-1", old_path, timestamp=1, step_index=0)]
            project = {
                "id": "project-1",
                "video_path": "video.mp4",
                "procedure_steps_json": json.dumps(
                    [{"heading": "Step 1", "body": "Perform step 1."}]
                ),
            }
            payload = CandidatePatchRequest.model_validate(
                {
                    "candidates": [
                        {
                            "id": "candidate-1",
                            "timestamp": 10,
                            "heading": "Edited step",
                            "body": "Edited body.",
                            "status": "approved",
                        }
                    ]
                }
            )

            def extract_frame(_video, _timestamp, output_path):
                output = Path(output_path)
                self.assertNotEqual(output, old_path)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(b"new-frame")
                return output

            with patch("app.main.settings", SimpleNamespace(projects_dir=root)), patch(
                "app.main._require_project", return_value=project
            ), patch("app.main.list_candidates", return_value=current), patch(
                "app.main.extract_frame", side_effect=extract_frame
            ), patch("app.main.upsert_candidates") as upsert_candidates, patch(
                "app.main.update_project", return_value=project
            ), patch("app.main.get_project", return_value=project), patch(
                "app.main._project_response", return_value="response"
            ):
                response = patch_candidates("project-1", payload)

            self.assertEqual(response, "response")
            upsert_candidates.assert_called_once()
            records = upsert_candidates.call_args.args[1]
            project_updates = upsert_candidates.call_args.kwargs["project_updates"]
            staged_path = Path(records[0]["screenshot_path"])
            self.assertIn(".staged.jpg", staged_path.name)
            self.assertTrue(staged_path.exists())
            self.assertFalse(old_path.exists())
            self.assertEqual(project_updates["status"], "needs_review")
            self.assertEqual(project_updates["error"], None)
            steps = json.loads(project_updates["procedure_steps_json"])
            self.assertEqual(steps[0]["heading"], "Edited step")


class CandidatePatchDatabaseAtomicityTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        self.connection_patch = patch("app.db._connect", return_value=self.connection)
        self.connection_patch.start()
        db.init_db()
        db.create_project(
            {
                "id": "project-1",
                "template": "step_by_step",
                "video_filename": "video.mp4",
                "transcript_filename": "transcript.vtt",
                "video_path": "video.mp4",
                "transcript_path": "transcript.vtt",
            }
        )
        self.original = _candidate(
            "candidate-1", Path("old-frame.jpg"), timestamp=1, step_index=0
        )
        db.upsert_candidate(self.original)

    def tearDown(self):
        self.connection_patch.stop()
        self.connection.close()

    def test_project_update_failure_rolls_back_candidate_upserts(self):
        edited = {
            **self.original,
            "timestamp": 10,
            "heading": "Edited heading",
            "screenshot_path": "staged-frame.jpg",
        }

        with self.assertRaises(sqlite3.OperationalError):
            db.upsert_candidates(
                "project-1",
                [edited],
                project_updates={"column_that_does_not_exist": "fail"},
            )

        persisted = db.get_candidate("candidate-1")
        self.assertEqual(persisted["timestamp"], 1)
        self.assertEqual(persisted["heading"], "Step 1")
        self.assertEqual(persisted["screenshot_path"], "old-frame.jpg")
        project = db.get_project("project-1")
        self.assertEqual(project["status"], "uploaded")
        self.assertIsNone(project["procedure_steps_json"])


if __name__ == "__main__":
    unittest.main()
