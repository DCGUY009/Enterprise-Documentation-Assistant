from __future__ import annotations

import json
import sqlite3
import unittest
from unittest.mock import patch

from app import db


class ReanalysisDatabaseContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        self.connection_patch = patch("app.db._connect", return_value=self.connection)
        self.connection_patch.start()
        db.init_db()
        db.create_project(
            {
                "id": "project-1",
                "template": "step_by_step",
                "video_filename": "session.mp4",
                "transcript_filename": "session.vtt",
                "video_path": "session.mp4",
                "transcript_path": "session.vtt",
            }
        )

    def tearDown(self) -> None:
        self.connection_patch.stop()
        self.connection.close()

    @staticmethod
    def _candidate(
        candidate_id: str,
        source: str,
        *,
        event_index: int,
        timestamp: float,
    ) -> dict:
        return {
            "id": candidate_id,
            "project_id": "project-1",
            "event_index": event_index,
            "step_index": event_index,
            "timestamp": timestamp,
            "confidence": 1.0 if source == "manual" else 0.8,
            "reason": "Grounded screenshot evidence.",
            "decision_trace_json": None,
            "heading": f"Screenshot {candidate_id}",
            "body": "Document the recorded state.",
            "transcript_excerpt": "The recorded state is visible.",
            "screenshot_path": f"{candidate_id}.jpg",
            "status": "approved" if source == "manual" else "suggested",
            "source": source,
        }

    def test_reanalysis_replaces_ai_and_atomically_remaps_preserved_manual_link(self):
        manual = self._candidate(
            "manual-1", "manual", event_index=7, timestamp=12
        )
        old_ai = self._candidate("old-ai", "ai", event_index=1, timestamp=5)
        db.upsert_candidate(manual)
        db.upsert_candidate(old_ai)

        events = [
            {
                "heading": "Prepare the environment",
                "start_segment_index": 0,
                "end_segment_index": 2,
            },
            {
                "heading": "Resolve the installation issue",
                "start_segment_index": 3,
                "end_segment_index": 8,
            },
            {
                "heading": "Verify the final result",
                "start_segment_index": 9,
                "end_segment_index": 12,
            },
        ]
        events_json = json.dumps(events)
        new_ai = self._candidate("new-ai", "ai", event_index=1, timestamp=20)

        db.replace_ai_candidates(
            "project-1",
            [new_ai],
            project_updates={
                "status": "needs_review",
                "session_events_json": events_json,
            },
            manual_event_links={"manual-1": 2},
        )

        rows = {item["id"]: item for item in db.list_candidates("project-1")}
        self.assertEqual(set(rows), {"manual-1", "new-ai"})
        self.assertEqual(rows["manual-1"]["source"], "manual")
        self.assertEqual(rows["manual-1"]["screenshot_path"], "manual-1.jpg")
        self.assertEqual(rows["manual-1"]["event_index"], 2)
        self.assertEqual(rows["manual-1"]["step_index"], 2)
        self.assertEqual(rows["new-ai"]["event_index"], 1)
        project = db.get_project("project-1")
        self.assertEqual(project["status"], "needs_review")
        self.assertEqual(project["session_events_json"], events_json)

    def test_project_update_failure_rolls_back_ai_replace_and_manual_remap(self):
        manual = self._candidate(
            "manual-1", "manual", event_index=7, timestamp=12
        )
        old_ai = self._candidate("old-ai", "ai", event_index=1, timestamp=5)
        db.upsert_candidate(manual)
        db.upsert_candidate(old_ai)
        old_events_json = json.dumps([{"heading": "Previously successful analysis"}])
        db.update_project(
            "project-1",
            status="needs_review",
            session_events_json=old_events_json,
        )

        new_ai = self._candidate("new-ai", "ai", event_index=0, timestamp=20)
        with self.assertRaises(sqlite3.OperationalError):
            db.replace_ai_candidates(
                "project-1",
                [new_ai],
                project_updates={
                    "status": "needs_review",
                    "session_events_json": json.dumps(
                        [{"heading": "New analysis that must not partially persist"}]
                    ),
                    "column_that_does_not_exist": "force rollback",
                },
                manual_event_links={"manual-1": 0},
            )

        rows = {item["id"]: item for item in db.list_candidates("project-1")}
        self.assertEqual(set(rows), {"manual-1", "old-ai"})
        self.assertEqual(rows["manual-1"]["event_index"], 7)
        self.assertEqual(rows["manual-1"]["step_index"], 7)
        self.assertEqual(rows["old-ai"]["event_index"], 1)
        project = db.get_project("project-1")
        self.assertEqual(project["session_events_json"], old_events_json)


if __name__ == "__main__":
    unittest.main()
