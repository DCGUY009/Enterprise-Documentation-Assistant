from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from app.domain import (
    CandidateDecisionTrace,
    CandidateProposal,
    FrameOption,
    LLMAnalysisResult,
    TranscriptSegment,
    VisualSelection,
)
from app.llm.providers import (
    CandidateProposalModel,
    DocumentationAnalysisModel,
    VisualReviewItemModel,
    VisualReviewModel,
    WorkflowPhaseModel,
    _build_analysis_result,
    _dedupe_candidates,
    _validate_visual_reviews,
)
from app.main import (
    _analyze_project_job,
    _candidate_frame_timestamps,
    _merge_visual_trace,
    _new_analysis_trace,
    _set_trace_stage,
    settings,
)


def _proposal(
    timestamp: float,
    confidence: float,
    heading: str,
    excerpt: str,
    *,
    window_start: float | None = None,
    window_end: float | None = None,
) -> CandidateProposal:
    trace = CandidateDecisionTrace(
        rationale="The cited state provides useful visual proof.",
        evidence=(excerpt,),
        visual_goal=f"Show the completed state for {heading.lower()}.",
        confidence_label="high" if confidence >= 0.8 else "medium",
    )
    return CandidateProposal(
        timestamp=timestamp,
        confidence=confidence,
        reason=trace.rationale,
        heading=heading,
        body=f"Complete this action: {heading}.",
        transcript_excerpt=excerpt,
        decision_trace=trace,
        window_start=window_start,
        window_end=window_end,
    )


class TranscriptGroundingRegressionTests(unittest.TestCase):
    def test_out_of_window_timestamp_uses_anchor_and_rebuilds_source_evidence(self):
        segments = [
            TranscriptSegment(1, 3, "Open policy administration."),
            TranscriptSegment(10, 14, "Choose the Finance policy and click Save."),
            TranscriptSegment(15, 18, "A green Enabled badge confirms the update."),
        ]
        parsed = DocumentationAnalysisModel(
            document_title="Enable the Finance policy",
            document_summary="Enable the policy and verify the final state.",
            process_overview="Open the policy, save it, and verify the enabled state.",
            workflow_phases=[
                WorkflowPhaseModel(
                    title="Enable the policy",
                    summary="Update Finance and verify the status.",
                    start_segment_index=0,
                    end_segment_index=2,
                )
            ],
            candidates=[
                CandidateProposalModel(
                    anchor_segment_index=1,
                    evidence_segment_indices=[2, 2, 999],
                    timestamp=999,
                    confidence=0.91,
                    rationale="The saved state is the strongest proof of completion.",
                    visual_goal="Show Finance with a green Enabled badge.",
                    heading="Enable the Finance policy",
                    body="Choose Finance, save the change, and verify the Enabled badge.",
                )
            ],
        )

        result = _build_analysis_result(
            parsed, segments, "step_by_step", "Mapped the action to its result."
        )

        self.assertEqual(len(result.candidates), 1)
        candidate = result.candidates[0]
        # The model's invalid 999-second value must not merely clamp to a window edge;
        # it falls back to the settled-state point in the four-second anchor segment.
        self.assertEqual(candidate.timestamp, 13.0)
        self.assertEqual(candidate.window_start, 9.25)
        self.assertEqual(candidate.window_end, 19.25)
        self.assertEqual(candidate.anchor_segment_index, 1)
        self.assertEqual(
            candidate.transcript_excerpt,
            "Choose the Finance policy and click Save. "
            "A green Enabled badge confirms the update.",
        )
        self.assertEqual(
            candidate.decision_trace.evidence,
            (
                "Choose the Finance policy and click Save.",
                "A green Enabled badge confirms the update.",
            ),
        )
        self.assertEqual(result.safe_reasoning_summary, "Mapped the action to its result.")

    def test_deduplication_handles_nearby_and_semantically_repeated_states(self):
        nearby_lower = _proposal(
            10.0, 0.6, "Open access settings", "Open access settings."
        )
        nearby_higher = _proposal(
            11.5, 0.92, "Review the status panel", "The Enabled badge appears."
        )
        semantic_repeat = _proposal(
            40.0, 0.7, "Review status panel", "A status panel is visible."
        )
        distinct = _proposal(
            52.0, 0.8, "Export the audit report", "Click Export report."
        )

        result = _dedupe_candidates(
            [semantic_repeat, distinct, nearby_lower, nearby_higher]
        )

        self.assertEqual(result, [nearby_higher, distinct])
        self.assertEqual([item.timestamp for item in result], [11.5, 52.0])


class VisualSelectionRegressionTests(unittest.TestCase):
    def test_only_supplied_labels_at_or_above_threshold_are_accepted(self):
        proposals = [
            _proposal(float(index), 0.8, f"Action {index}", f"Evidence {index}")
            for index in range(5)
        ]
        frame_options = [
            [FrameOption(f"frame_{index}", float(index), f"{index}.jpg")]
            for index in range(5)
        ]
        parsed = VisualReviewModel(
            reviews=[
                VisualReviewItemModel(
                    candidate_index=0,
                    selected_label=" frame_0 ",
                    confidence=0.45,
                    rationale="The requested state is legible.",
                    visible_evidence="The completion badge is visible.",
                ),
                # A second answer for the same index cannot override the first decision.
                VisualReviewItemModel(
                    candidate_index=0,
                    selected_label="unknown",
                    confidence=1,
                    rationale="Duplicate answer.",
                    visible_evidence="Duplicate answer.",
                ),
                VisualReviewItemModel(
                    candidate_index=1,
                    selected_label="reject",
                    confidence=0.99,
                    rationale="No frame shows the requested state.",
                    visible_evidence="Only a loading screen is visible.",
                ),
                VisualReviewItemModel(
                    candidate_index=2,
                    selected_label="frame_2",
                    confidence=0.449,
                    rationale="The state is too ambiguous.",
                    visible_evidence="The label is blurred.",
                ),
                VisualReviewItemModel(
                    candidate_index=3,
                    selected_label="invented_label",
                    confidence=0.99,
                    rationale="The label was not supplied.",
                    visible_evidence="An unrelated screen is visible.",
                ),
            ]
        )

        selections = _validate_visual_reviews(parsed, proposals, frame_options)

        self.assertEqual([item.candidate_index for item in selections], list(range(5)))
        self.assertEqual(selections[0].selected_label, "frame_0")
        self.assertIsNone(selections[1].selected_label)  # explicit reject
        self.assertIsNone(selections[2].selected_label)  # below confidence floor
        self.assertIsNone(selections[3].selected_label)  # unknown label
        self.assertIsNone(selections[4].selected_label)  # missing review
        self.assertEqual(selections[4].confidence, 0)

    def test_frame_times_are_three_unique_sorted_points_inside_the_window(self):
        proposal = _proposal(
            10.075,
            0.8,
            "Save the policy",
            "Click Save.",
            window_start=10.0,
            window_end=10.1,
        )

        timestamps = _candidate_frame_timestamps(proposal)

        # Short or malformed model windows are expanded to the minimum comparison span.
        self.assertEqual(len(timestamps), 3)
        self.assertEqual(timestamps, sorted(timestamps))
        self.assertEqual(len(set(timestamps)), 3)
        self.assertTrue(all(10.0 <= value <= 10.5 for value in timestamps))

    def test_visual_evidence_keeps_provenance_separate_from_transcript(self):
        proposal = _proposal(
            8.0, 0.9, "Save the policy", "Click Save and wait for confirmation."
        )
        visual = VisualSelection(
            candidate_index=0,
            selected_label="frame_2",
            confidence=0.8,
            rationale="The settled success state is visible.",
            visible_evidence="A green Saved banner is legible.",
        )

        merged = _merge_visual_trace(proposal, visual)

        self.assertEqual(
            merged["evidence"],
            ["Click Save and wait for confirmation."],
        )
        self.assertEqual(
            merged["visual_evidence"], "A green Saved banner is legible."
        )
        self.assertIn("Visual check: The settled success state is visible.", merged["rationale"])
        self.assertEqual(merged["confidence_label"], "high")


class MockedPipelineRegressionTests(unittest.TestCase):
    def test_pipeline_marks_visual_reject_removed_and_completes_safe_trace(self):
        first = _proposal(
            4.0,
            0.9,
            "Save the policy",
            "Click Save.",
            window_start=2.0,
            window_end=5.0,
        )
        second = _proposal(
            12.0,
            0.8,
            "Verify the audit row",
            "The audit row appears.",
            window_start=10.0,
            window_end=14.0,
        )
        analysis = LLMAnalysisResult(
            document_title="Configure the Finance policy",
            document_summary="Save the Finance policy and verify the audit entry.",
            process_overview="Update the policy, then verify its recorded audit state.",
            workflow_phases=("Configure: Save the policy", "Verify: Review the audit row"),
            candidates=(first, second),
            safe_reasoning_summary="Mapped the save action to its downstream verification.",
        )

        class FakeProvider:
            last_visual_reasoning_summary = "Compared each proposed state with nearby frames."

            def analyze(self, segments, template):
                self.segments = segments
                self.template = template
                return analysis

            def review_frames(self, proposals, frame_options):
                self.reviewed_options = frame_options
                return [
                    VisualSelection(
                        candidate_index=0,
                        selected_label="option_2",
                        confidence=0.9,
                        rationale="The saved state is visible.",
                        visible_evidence="A Saved banner is legible.",
                    ),
                    VisualSelection(
                        candidate_index=1,
                        selected_label=None,
                        confidence=0.95,
                        rationale="None of the frames show the audit row.",
                        visible_evidence="The frames remain on the policy page.",
                    ),
                ]

        provider = FakeProvider()
        project = {
            "id": "project-regression",
            "status": "queued",
            "template": "step_by_step",
            "video_path": "recording.mp4",
            "transcript_path": "transcript.vtt",
        }
        trace_snapshots: list[dict] = []
        persisted_records: list[dict] = []

        def update_project(_project_id, **fields):
            project.update(fields)
            if fields.get("analysis_trace_json"):
                trace_snapshots.append(json.loads(fields["analysis_trace_json"]))
            return dict(project)

        def extract_frame(_video_path, _timestamp, output_path, **_kwargs):
            return Path(output_path)

        def replace_candidates(_project_id, records, **kwargs):
            persisted_records.extend(records)
            final_fields = kwargs.get("project_updates") or {}
            project.update(final_fields)
            if final_fields.get("analysis_trace_json"):
                trace_snapshots.append(
                    json.loads(final_fields["analysis_trace_json"])
                )
            return records

        segments = [
            TranscriptSegment(0, 5, "Click Save."),
            TranscriptSegment(10, 14, "The audit row appears."),
        ]

        with patch("app.main.update_project", side_effect=update_project), patch(
            "app.main.parse_transcript", return_value=segments
        ), patch("app.main.get_llm_provider", return_value=provider), patch(
            "app.main.extract_frame", side_effect=extract_frame
        ), patch(
            "app.main.replace_ai_candidates", side_effect=replace_candidates
        ), patch.object(
            settings, "visual_review_enabled", True
        ):
            _analyze_project_job(project["id"])

        self.assertEqual(project["status"], "needs_review")
        self.assertIsNone(project["error"])
        self.assertEqual(len(provider.reviewed_options), 2)
        self.assertTrue(all(len(options) == 3 for options in provider.reviewed_options))
        self.assertEqual(len(persisted_records), 2)
        accepted = next(item for item in persisted_records if item["status"] == "suggested")
        rejected = next(item for item in persisted_records if item["status"] == "removed")
        self.assertEqual(accepted["timestamp"], 4.0)
        self.assertIn(
            '"visual_evidence": "A Saved banner is legible."',
            accepted["decision_trace_json"],
        )
        self.assertIn(
            "None of the frames show the audit row.",
            rejected["decision_trace_json"],
        )
        final_trace = trace_snapshots[-1]
        stages = {stage["id"]: stage for stage in final_trace["stages"]}
        self.assertTrue(
            all(
                stages[stage_id]["status"] == "complete"
                for stage_id in ("transcript", "model", "selection", "frames", "vision")
            )
        )
        self.assertEqual(stages["selection"]["completed"], 1)
        self.assertEqual(stages["selection"]["total"], 2)
        self.assertIn("Mapped the save action", final_trace["model_summary"])
        self.assertIn("Compared each proposed state", final_trace["model_summary"])
        self.assertIn("do not expose private model chain-of-thought", final_trace["notice"])

    def test_trace_stage_updates_are_structured_and_user_safe(self):
        trace = _new_analysis_trace()

        _set_trace_stage(
            trace,
            "model",
            "complete",
            "Mapped three workflow phases to source evidence.",
            completed=1,
            total=1,
        )

        model_stage = next(stage for stage in trace["stages"] if stage["id"] == "model")
        self.assertEqual(model_stage["status"], "complete")
        self.assertEqual(model_stage["completed"], model_stage["total"])
        self.assertNotIn("raw reasoning", json.dumps(trace).lower())
        self.assertIn("user-safe decision summaries", trace["notice"])


if __name__ == "__main__":
    unittest.main()
