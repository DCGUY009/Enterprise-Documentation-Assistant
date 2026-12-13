import json
import sqlite3
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app import db
from app.document_generator import build_draft
from app.domain import CandidateDecisionTrace, CandidateProposal, FrameOption, TranscriptSegment
from app.llm.providers import (
    CandidateProposalModel,
    DocumentationAnalysisModel,
    OpenAIChatProvider,
    ProcedureStepModel,
    VisualReviewItemModel,
    VisualReviewModel,
    WorkflowPhaseModel,
    _build_analysis_result,
    _compact_segments,
    _dedupe_candidates,
    _extract_reasoning_summary,
    _reasoning_config,
    _validate_visual_reviews,
)
from app.main import patch_candidates
from app.models import CandidatePatchRequest


class LLMAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            TranscriptSegment(0, 3, "Open the policy administration page."),
            TranscriptSegment(4, 8, "Select the Finance policy and click Edit."),
            TranscriptSegment(9, 13, "The enabled confirmation appears in the status column."),
        ]

    def test_complete_transcript_is_never_tail_truncated(self):
        segments = [
            TranscriptSegment(index * 2, index * 2 + 1, "x" * 2000)
            for index in range(100)
        ]
        compact = _compact_segments(segments)
        self.assertEqual(len(compact), 100)
        self.assertEqual(compact[-1]["index"], 99)

    def test_analysis_grounds_evidence_and_clamps_timestamp_to_window(self):
        parsed = DocumentationAnalysisModel(
            document_title="Enable the Finance Policy",
            document_summary="Enable the required policy and verify its final status.",
            process_overview="Open policy administration, edit Finance, and verify the result.",
            workflow_phases=[
                WorkflowPhaseModel(
                    title="Configure the policy",
                    summary="Open and update the policy.",
                    start_segment_index=0,
                    end_segment_index=2,
                )
            ],
            candidates=[
                CandidateProposalModel(
                    anchor_segment_index=1,
                    evidence_segment_indices=[1, 2, 999],
                    timestamp=999,
                    confidence=0.88,
                    rationale="The selected policy and completed state are useful proof.",
                    visual_goal="Show Finance enabled in the status column.",
                    heading="Enable the Finance policy",
                    body="Select Finance, enable it, and confirm that Enabled appears in the status column.",
                )
            ],
        )

        result = _build_analysis_result(parsed, self.segments, "step_by_step", "Safe summary")
        candidate = result.candidates[0]

        self.assertLess(candidate.timestamp, 999)
        self.assertGreaterEqual(candidate.timestamp, candidate.window_start)
        self.assertLessEqual(candidate.timestamp, candidate.window_end)
        self.assertEqual(candidate.anchor_segment_index, 1)
        self.assertIn(self.segments[1].text, candidate.transcript_excerpt)
        self.assertNotIn("999", candidate.transcript_excerpt)
        self.assertEqual(candidate.decision_trace.confidence_label, "high")
        self.assertEqual(
            candidate.decision_trace.evidence,
            (self.segments[1].text, self.segments[2].text),
        )

    def test_analysis_keeps_complete_steps_independent_of_screenshot_candidates(self):
        parsed = DocumentationAnalysisModel(
            document_title="Enable the Finance Policy",
            document_summary="Enable the policy and verify its status.",
            process_overview="Open administration, update Finance, and verify the result.",
            workflow_phases=[
                WorkflowPhaseModel(
                    title="Configure",
                    summary="Update the policy.",
                    start_segment_index=0,
                    end_segment_index=2,
                )
            ],
            steps=[
                ProcedureStepModel(
                    heading="Open policy administration",
                    body="Open the policy administration page.",
                    evidence_segment_indices=[0],
                ),
                ProcedureStepModel(
                    heading="Edit the Finance policy",
                    body="Select the Finance policy and open it for editing.",
                    evidence_segment_indices=[1],
                ),
                ProcedureStepModel(
                    heading="Verify the enabled status",
                    body="Confirm that Enabled appears in the status column.",
                    evidence_segment_indices=[2],
                ),
            ],
            candidates=[
                CandidateProposalModel(
                    step_index=2,
                    anchor_segment_index=2,
                    evidence_segment_indices=[2],
                    timestamp=12,
                    confidence=0.9,
                    rationale="The final status provides useful visual proof.",
                    visual_goal="Show Enabled in the status column.",
                    heading="Verify the enabled status",
                    body="Confirm that Enabled appears in the status column.",
                )
            ],
        )

        result = _build_analysis_result(parsed, self.segments, "step_by_step", None)

        self.assertEqual(len(result.steps), 3)
        self.assertEqual(result.steps[0].heading, "Open policy administration")
        self.assertEqual(result.steps[2].transcript_excerpt, self.segments[2].text)
        self.assertEqual(result.candidates[0].step_index, 2)

    def test_semantic_deduplication_keeps_higher_confidence_candidate(self):
        trace = CandidateDecisionTrace(
            rationale="Distinct state.",
            evidence=("Click Save.",),
            visual_goal="Show the saved state.",
            confidence_label="medium",
        )
        lower = CandidateProposal(10, 0.6, "a", "Save settings", "Save.", "Click Save.", trace)
        higher = CandidateProposal(30, 0.9, "b", "Save the settings", "Save.", "Click Save.", trace)

        result = _dedupe_candidates([lower, higher])

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].confidence, 0.9)

    def test_reasoning_summary_excludes_raw_and_encrypted_reasoning(self):
        response = SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="reasoning",
                    summary=[SimpleNamespace(text="Compared workflow phases with source evidence.")],
                    content="private raw reasoning",
                    encrypted_content="encrypted-private-value",
                )
            ]
        )

        summary = _extract_reasoning_summary(response)

        self.assertEqual(summary, "Compared workflow phases with source evidence.")
        self.assertNotIn("private", summary)

    def test_visual_review_rejects_unknown_label_and_low_confidence(self):
        proposal = CandidateProposal(5, 0.8, "reason", "Save", "Click Save.", "Click Save.")
        options = [[FrameOption("option_1", 5, "one.jpg")]]
        parsed = VisualReviewModel(
            reviews=[
                VisualReviewItemModel(
                    candidate_index=0,
                    selected_label="not_an_option",
                    confidence=0.95,
                    rationale="The requested state is not shown.",
                    visible_evidence="An unrelated architecture slide is visible.",
                )
            ]
        )

        selection = _validate_visual_reviews(parsed, [proposal], options)[0]

        self.assertIsNone(selection.selected_label)

    def test_reasoning_configuration_only_applies_to_reasoning_models(self):
        self.assertEqual(
            _reasoning_config("gpt-5.6-sol", "high"),
            {"effort": "high", "summary": "auto"},
        )
        self.assertIsNone(_reasoning_config("gpt-4.1-mini", "high"))

    def test_openai_analysis_uses_responses_reasoning_and_structured_output(self):
        parsed = DocumentationAnalysisModel(
            document_title="Configure Finance Access",
            document_summary="Configure access and verify the final status.",
            process_overview="Open settings, update Finance, and confirm access.",
            workflow_phases=[
                WorkflowPhaseModel(
                    title="Configure",
                    summary="Update Finance access.",
                    start_segment_index=0,
                    end_segment_index=2,
                )
            ],
            candidates=[],
        )
        response = SimpleNamespace(
            output_parsed=parsed,
            output=[
                SimpleNamespace(
                    type="reasoning",
                    summary=[SimpleNamespace(text="Mapped the workflow before selecting frames.")],
                )
            ],
        )

        class FakeResponses:
            def __init__(self):
                self.kwargs = None

            def parse(self, **kwargs):
                self.kwargs = kwargs
                return response

        fake_responses = FakeResponses()
        fake_client = SimpleNamespace(responses=fake_responses)
        provider = OpenAIChatProvider.__new__(OpenAIChatProvider)
        provider.provider_name = "openai"
        provider.settings = SimpleNamespace(
            openai_model="gpt-5.6-sol",
            openai_reasoning_effort="high",
        )
        provider.last_visual_reasoning_summary = None
        provider._openai_client = lambda: fake_client

        result = provider.analyze(self.segments, "step_by_step")

        self.assertEqual(
            fake_responses.kwargs["reasoning"],
            {"effort": "high", "summary": "auto"},
        )
        self.assertIs(fake_responses.kwargs["text_format"], DocumentationAnalysisModel)
        self.assertIn('"truncated": false', fake_responses.kwargs["input"])
        self.assertEqual(
            result.safe_reasoning_summary,
            "Mapped the workflow before selecting frames.",
        )

    def test_build_draft_uses_analysis_metadata(self):
        project = {
            "template": "step_by_step",
            "video_filename": "opaque-file-name.mp4",
            "title": "Configure Finance Access",
            "summary": "Grant access and verify the resulting status.",
            "analysis_trace_json": json.dumps(
                {
                    "process_overview": "Open access settings, update Finance, and verify.",
                    "workflow_phases": ["Configure: Update access", "Verify: Confirm status"],
                }
            ),
        }

        draft = build_draft(project, [])

        self.assertEqual(draft["title"], project["title"])
        self.assertEqual(draft["summary"], project["summary"])
        self.assertEqual(draft["overview"], "Open access settings, update Finance, and verify.")
        self.assertEqual(len(draft["workflow_phases"]), 2)

    def test_build_draft_keeps_all_steps_and_only_attaches_linked_screenshots(self):
        project = {
            "template": "step_by_step",
            "video_filename": "workflow.mp4",
            "title": "Configure Finance Access",
            "summary": "Configure and verify access.",
            "procedure_steps_json": json.dumps(
                [
                    {"heading": "Open settings", "body": "Open access settings.", "timestamp": 1},
                    {"heading": "Grant access", "body": "Grant Finance access.", "timestamp": 5},
                    {"heading": "Verify access", "body": "Verify the enabled status.", "timestamp": 9},
                ]
            ),
        }
        candidates = [
            {
                "id": "removed",
                "step_index": 0,
                "timestamp": 2,
                "confidence": 0.9,
                "heading": "Open settings",
                "body": "Open settings.",
                "screenshot_path": "removed.jpg",
                "status": "removed",
                "source": "ai",
            },
            {
                "id": "linked",
                "step_index": 1,
                "timestamp": 6,
                "confidence": 0.8,
                "heading": "Grant access",
                "body": "Grant access.",
                "screenshot_path": "linked.jpg",
                "status": "suggested",
                "source": "ai",
            },
            {
                "id": "manual",
                "step_index": None,
                "timestamp": 12,
                "confidence": 1,
                "heading": "Record the approval",
                "body": "Record the approval reference.",
                "screenshot_path": "manual.jpg",
                "status": "approved",
                "source": "manual",
            },
        ]

        draft = build_draft(project, candidates)

        self.assertEqual([step["heading"] for step in draft["steps"][:3]], [
            "Open settings", "Grant access", "Verify access"
        ])
        self.assertIsNone(draft["steps"][0]["screenshot_path"])
        self.assertEqual(draft["steps"][1]["screenshot_path"], "linked.jpg")
        self.assertIsNone(draft["steps"][2]["screenshot_path"])
        self.assertEqual(draft["steps"][3]["heading"], "Record the approval")
        self.assertEqual(draft["steps"][3]["screenshot_path"], "manual.jpg")

    def test_draft_preserves_source_links_and_unlinked_ai_instructions(self):
        project = {
            "template": "step_by_step",
            "video_filename": "workflow.mp4",
            "procedure_steps_json": json.dumps(
                [
                    {"heading": "Open settings", "body": "Open settings.", "timestamp": 1},
                    {"heading": " ", "body": "Malformed legacy step.", "timestamp": 3},
                    {"heading": "Verify access", "body": "Verify access.", "timestamp": 9},
                ]
            ),
        }
        candidates = [
            {
                "id": "unlinked-ai",
                "step_index": None,
                "timestamp": 5,
                "confidence": 0.8,
                "heading": "Capture an additional state",
                "body": "Record the additional verified state.",
                "screenshot_path": "unlinked.jpg",
                "status": "suggested",
                "source": "ai",
            },
            {
                "id": "linked-after-malformed",
                "step_index": 2,
                "timestamp": 9,
                "confidence": 0.9,
                "heading": "Verify access",
                "body": "Verify access.",
                "screenshot_path": "verify.jpg",
                "status": "suggested",
                "source": "ai",
            },
        ]

        draft = build_draft(project, candidates)

        self.assertEqual(
            [step["heading"] for step in draft["steps"]],
            ["Open settings", "Capture an additional state", "Verify access"],
        )
        self.assertEqual(draft["steps"][1]["screenshot_path"], "unlinked.jpg")
        self.assertEqual(draft["steps"][2]["screenshot_path"], "verify.jpg")


class CandidateReplacementTests(unittest.TestCase):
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

    def tearDown(self):
        self.connection_patch.stop()
        self.connection.close()

    def test_replace_ai_candidates_preserves_manual_and_removes_stale_ai(self):
        db.upsert_candidate(self._candidate("manual-1", "manual"))
        db.upsert_candidate(self._candidate("old-ai", "ai"))

        db.replace_ai_candidates(
            "project-1", [self._candidate("new-ai", "ai", project_id="ignored")]
        )

        candidates = db.list_candidates("project-1")
        ids = {item["id"] for item in candidates}
        self.assertEqual(ids, {"manual-1", "new-ai"})
        self.assertEqual(
            next(item for item in candidates if item["id"] == "manual-1")["source"],
            "manual",
        )

    def test_step_outline_and_candidate_link_fields_are_persisted(self):
        columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(projects)").fetchall()
        }
        candidate_columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(candidates)").fetchall()
        }
        self.assertIn("procedure_steps_json", columns)
        self.assertIn("session_events_json", columns)
        self.assertIn("step_index", candidate_columns)
        self.assertIn("event_index", candidate_columns)

        record = self._candidate("linked-ai", "ai")
        record["step_index"] = 3
        record["event_index"] = 2
        steps_json = json.dumps([{"heading": "Open settings", "body": "Open settings."}])
        events_json = json.dumps([{"heading": "Open settings", "what_happened": "Opened it."}])
        db.replace_ai_candidates(
            "project-1",
            [record],
            project_updates={
                "procedure_steps_json": steps_json,
                "session_events_json": events_json,
            },
        )

        self.assertEqual(db.get_candidate("linked-ai")["step_index"], 3)
        self.assertEqual(db.get_candidate("linked-ai")["event_index"], 2)
        self.assertEqual(db.get_project("project-1")["procedure_steps_json"], steps_json)
        self.assertEqual(db.get_project("project-1")["session_events_json"], events_json)

    def test_init_db_migrates_existing_tables_for_step_links(self):
        legacy = sqlite3.connect(":memory:")
        legacy.row_factory = sqlite3.Row
        legacy.execute("CREATE TABLE projects (id TEXT PRIMARY KEY, analysis_trace_json TEXT)")
        legacy.execute("CREATE TABLE candidates (id TEXT PRIMARY KEY, decision_trace_json TEXT)")
        try:
            with patch("app.db._connect", return_value=legacy):
                db.init_db()
            project_columns = {
                row["name"]
                for row in legacy.execute("PRAGMA table_info(projects)").fetchall()
            }
            candidate_columns = {
                row["name"]
                for row in legacy.execute("PRAGMA table_info(candidates)").fetchall()
            }
            self.assertIn("procedure_steps_json", project_columns)
            self.assertIn("session_events_json", project_columns)
            self.assertIn("step_index", candidate_columns)
            self.assertIn("event_index", candidate_columns)
        finally:
            legacy.close()

    @staticmethod
    def _candidate(candidate_id: str, source: str, project_id: str = "project-1") -> dict:
        return {
            "id": candidate_id,
            "project_id": project_id,
            "timestamp": 5.0,
            "confidence": 0.8,
            "reason": "Grounded decision.",
            "decision_trace_json": None,
            "heading": "Open settings",
            "body": "Open settings.",
            "transcript_excerpt": "Open settings.",
            "screenshot_path": "frame.jpg",
            "status": "suggested",
            "source": source,
        }


class CandidatePatchCompatibilityTests(unittest.TestCase):
    def test_whitespace_only_candidate_text_is_rejected(self):
        with self.assertRaises(ValueError):
            CandidatePatchRequest.model_validate(
                {
                    "candidates": [
                        {
                            "timestamp": 2,
                            "heading": "   ",
                            "body": "Valid body.",
                            "status": "approved",
                        }
                    ]
                }
            )

    def test_text_edits_update_the_linked_authoritative_step(self):
        project = {
            "id": "project-1",
            "procedure_steps_json": json.dumps(
                [
                    {
                        "heading": "Open settings",
                        "body": "Open settings.",
                        "timestamp": 1,
                    }
                ]
            ),
        }
        current = {
            "id": "candidate-1",
            "step_index": 0,
            "timestamp": 2.0,
            "confidence": 0.8,
            "reason": "Grounded decision.",
            "decision_trace_json": None,
            "heading": "Open settings",
            "body": "Open settings.",
            "transcript_excerpt": "Open settings.",
            "screenshot_path": "frame.jpg",
            "status": "suggested",
            "source": "ai",
        }
        payload = CandidatePatchRequest.model_validate(
            {
                "candidates": [
                    {
                        "id": "candidate-1",
                        "timestamp": 2,
                        "heading": "Open access settings",
                        "body": "Open access settings from the administration menu.",
                        "status": "approved",
                    }
                ]
            }
        )

        with patch("app.main._require_project", return_value=project), patch(
            "app.main.list_candidates", return_value=[current]
        ), patch("app.main.upsert_candidates") as upsert_candidates, patch(
            "app.main.update_project", return_value=project
        ), patch(
            "app.main.get_project", return_value=project
        ), patch(
            "app.main._project_response", return_value="response"
        ):
            result = patch_candidates("project-1", payload)

        self.assertEqual(result, "response")
        project_updates = upsert_candidates.call_args.kwargs["project_updates"]
        persisted_steps = json.loads(project_updates["procedure_steps_json"])
        self.assertEqual(persisted_steps[0]["heading"], "Open access settings")
        self.assertEqual(
            persisted_steps[0]["body"],
            "Open access settings from the administration menu.",
        )


if __name__ == "__main__":
    unittest.main()
