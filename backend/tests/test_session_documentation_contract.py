from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError

from app.domain import (
    CandidateProposal,
    FrameOption,
    LLMAnalysisResult,
    ProcedureStep,
    SessionEvent,
    TranscriptSegment,
    TranscriptEvidence,
)
from app.llm.providers import (
    CandidateProposalModel,
    DocumentationAnalysisModel,
    OpenAIChatProvider,
    SessionAttemptModel,
    SessionEventModel,
    VisualReviewItemModel,
    VisualReviewModel,
    WorkflowPhaseModel,
    _analysis_input,
    _analysis_instructions,
    _build_analysis_result,
    _dedupe_candidates,
)
from app.main import _add_scene_coverage_proposals, _analyze_project_job, settings
from app.visual_coverage import VisualChange


def _phase(end_index: int) -> WorkflowPhaseModel:
    return WorkflowPhaseModel(
        title="Recorded installation",
        summary="Install the tool, investigate the failure, and record the outcome.",
        start_segment_index=0,
        end_segment_index=end_index,
    )


def _candidate(
    timestamp: float,
    confidence: float,
    *,
    event_index: int | None,
    visual_kind: str | None = "error",
) -> CandidateProposal:
    return CandidateProposal(
        timestamp=timestamp,
        confidence=confidence,
        reason="Preserve this observed state.",
        heading="Review the installer status",
        body="Review the installer status shown during the session.",
        transcript_excerpt="The installer status is shown.",
        event_index=event_index,
        visual_kind=visual_kind,
    )


class SessionDocumentationContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.segments = [
            TranscriptSegment(0, 2, "We are installing Contoso Tool on the server."),
            TranscriptSegment(2, 4, "Run winget install Contoso.Tool from PowerShell."),
            TranscriptSegment(4, 6, "It failed with Error 1603."),
            TranscriptSegment(6, 8, "First I retried the same command and it failed again."),
            TranscriptSegment(8, 10, r"Then set TEMP=C:\InstallTemp."),
            TranscriptSegment(10, 12, "The install completed successfully."),
            TranscriptSegment(12, 14, "Next time clear the old cache before installing."),
            TranscriptSegment(14, 16, "The proxy question remains unresolved."),
        ]

    def test_events_are_chronological_complete_and_keep_failures_and_guidance(self):
        # Intentionally return model events out of order. Candidate event_index values
        # refer to this original model order and must be remapped after sorting.
        parsed = DocumentationAnalysisModel(
            document_title="Contoso Tool installation session",
            document_summary="The session records the installation and its failure recovery.",
            process_overview="Install, investigate Error 1603, change TEMP, and verify.",
            workflow_phases=[_phase(7)],
            events=[
                SessionEventModel(
                    event_type="result",
                    heading="Change the temporary directory and verify installation",
                    what_happened="The temporary directory was changed and installation succeeded.",
                    start_segment_index=4,
                    end_segment_index=7,
                    evidence_segment_indices=[4, 5, 6, 7],
                    technical_details=[r"TEMP=C:\InstallTemp"],
                    configuration_changes=[r"TEMP=C:\InstallTemp"],
                    outcome="The install completed successfully.",
                    lessons_learned=["The old cache contributed to the failed installation."],
                    future_guidance=["Clear the old cache before installing next time."],
                    unresolved_items=["The proxy question remains unresolved."],
                ),
                SessionEventModel(
                    event_type="action",
                    heading="Start the Contoso Tool installation",
                    what_happened="The installation was started from PowerShell.",
                    start_segment_index=0,
                    end_segment_index=1,
                    evidence_segment_indices=[0, 1],
                    technical_details=["Contoso.Tool"],
                    commands=["winget install Contoso.Tool"],
                ),
                SessionEventModel(
                    event_type="issue",
                    heading="Encounter and retry Error 1603",
                    what_happened="The first installation and the immediate retry failed.",
                    start_segment_index=2,
                    end_segment_index=3,
                    evidence_segment_indices=[2, 3],
                    errors=["Error 1603"],
                    issue="The installation failed with Error 1603.",
                    attempts=[
                        SessionAttemptModel(
                            action="Retry the same installation command.",
                            status="failed",
                            result="The retry failed again.",
                            evidence_segment_indices=[3],
                        )
                    ],
                    outcome="The issue was not resolved by retrying.",
                ),
            ],
            candidates=[
                CandidateProposalModel(
                    event_index=2,
                    anchor_segment_index=2,
                    evidence_segment_indices=[2, 3],
                    timestamp=5,
                    confidence=0.92,
                    rationale="The terminal error records the failed state.",
                    visual_goal="Show Error 1603 in the terminal.",
                    visual_kind="error",
                    heading="Record Error 1603",
                    body="Record the installer error before applying another change.",
                ),
                CandidateProposalModel(
                    event_index=0,
                    anchor_segment_index=5,
                    evidence_segment_indices=[4, 5],
                    timestamp=11,
                    confidence=0.91,
                    rationale="The success output records the resolved state.",
                    visual_goal="Show the successful installation result.",
                    visual_kind="result",
                    heading="Record the installation result",
                    body="Record the successful result after changing TEMP.",
                ),
            ],
        )

        result = _build_analysis_result(parsed, self.segments, "step_by_step", None)

        self.assertEqual(
            [(event.start_segment_index, event.end_segment_index) for event in result.events],
            [(0, 1), (2, 3), (4, 7)],
        )
        covered = [
            evidence.segment_index
            for event in result.events
            for evidence in event.transcript_evidence
        ]
        self.assertEqual(covered, list(range(len(self.segments))))
        self.assertEqual(
            [item.text for item in result.events[0].transcript_evidence],
            [self.segments[0].text, self.segments[1].text],
        )

        issue = result.events[1]
        self.assertEqual(issue.errors, ("Error 1603",))
        self.assertEqual(issue.attempts[0].status, "failed")
        self.assertEqual(issue.attempts[0].evidence[0].text, self.segments[3].text)
        self.assertEqual(issue.outcome, "The issue was not resolved by retrying.")

        resolution = result.events[2]
        self.assertEqual(resolution.technical_details, (r"TEMP=C:\InstallTemp",))
        self.assertEqual(resolution.outcome, "The install completed successfully.")
        self.assertEqual(
            resolution.future_guidance,
            ("Clear the old cache before installing next time.",),
        )
        self.assertEqual(
            resolution.unresolved_items,
            ("The proxy question remains unresolved.",),
        )
        self.assertIn("Attempt (failed)", result.steps[1].body)
        self.assertIn("For future sessions", result.steps[2].body)

        # Original model event 2 became chronological event 1; original event 0
        # became chronological event 2. The linked document step follows the event.
        self.assertEqual(
            [(item.event_index, item.step_index) for item in result.candidates],
            [(1, 1), (2, 2)],
        )

    def test_uncovered_ranges_become_lossless_fallback_discussion_events(self):
        parsed = DocumentationAnalysisModel(
            document_title="Partial model response",
            document_summary="Only one middle interval was modeled.",
            process_overview="A partial response exercises deterministic coverage.",
            workflow_phases=[_phase(7)],
            events=[
                SessionEventModel(
                    event_type="issue",
                    heading="Observe Error 1603",
                    what_happened="The installation failed and was retried.",
                    start_segment_index=2,
                    end_segment_index=3,
                    evidence_segment_indices=[2, 3],
                    errors=["Error 1603"],
                    issue="The installation failed.",
                )
            ],
            candidates=[],
        )

        result = _build_analysis_result(parsed, self.segments, "step_by_step", None)

        self.assertEqual(
            [(event.start_segment_index, event.end_segment_index) for event in result.events],
            [(0, 1), (2, 3), (4, 7)],
        )
        self.assertEqual(result.events[0].event_type, "discussion")
        self.assertEqual(result.events[2].event_type, "discussion")
        self.assertIn(self.segments[0].text, result.events[0].what_happened)
        self.assertIn(self.segments[-1].text, result.events[2].what_happened)
        covered = {
            evidence.segment_index
            for event in result.events
            for evidence in event.transcript_evidence
        }
        self.assertEqual(covered, set(range(len(self.segments))))

    def test_overlapping_model_ranges_are_partitioned_exactly_once(self):
        segments = [
            TranscriptSegment(index * 2, index * 2 + 1, f"Segment {index}.")
            for index in range(6)
        ]
        parsed = DocumentationAnalysisModel(
            document_title="Overlapping model ranges",
            document_summary="The backend must emit one chronological partition.",
            process_overview="Two model events overlap at segments two and three.",
            workflow_phases=[_phase(5)],
            events=[
                SessionEventModel(
                    event_type="action",
                    heading="Handle the first interval",
                    what_happened="The first activity covered segments zero through three.",
                    start_segment_index=0,
                    end_segment_index=3,
                    evidence_segment_indices=[0, 1, 2, 3],
                ),
                SessionEventModel(
                    event_type="result",
                    heading="Handle the later interval",
                    what_happened="The next activity began before the first range ended.",
                    start_segment_index=2,
                    end_segment_index=5,
                    evidence_segment_indices=[2, 3, 4, 5],
                ),
            ],
            candidates=[],
        )

        result = _build_analysis_result(parsed, segments, "step_by_step", None)

        self.assertEqual(
            [(event.start_segment_index, event.end_segment_index) for event in result.events],
            [(0, 3), (4, 5)],
        )
        evidence_indices = [
            evidence.segment_index
            for event in result.events
            for evidence in event.transcript_evidence
        ]
        self.assertEqual(evidence_indices, list(range(6)))
        self.assertEqual(len(evidence_indices), len(set(evidence_indices)))

    def test_invented_technical_strings_are_not_retained(self):
        parsed = DocumentationAnalysisModel(
            document_title="Grounded installation",
            document_summary="Technical strings remain grounded.",
            process_overview="Run the recorded command.",
            workflow_phases=[_phase(7)],
            events=[
                SessionEventModel(
                    event_type="action",
                    heading="Run the installation command",
                    what_happened="The installation command was run.",
                    start_segment_index=0,
                    end_segment_index=7,
                    evidence_segment_indices=list(range(8)),
                    commands=[
                        "winget install Contoso.Tool",
                        "winget install Contoso.Tool --invented-flag",
                    ],
                    technical_details=["Contoso.Tool", "ImaginaryVersion=99"],
                )
            ],
            candidates=[],
        )

        event = _build_analysis_result(
            parsed, self.segments, "step_by_step", None
        ).events[0]

        self.assertEqual(event.commands, ("winget install Contoso.Tool",))
        self.assertEqual(event.technical_details, ("Contoso.Tool",))

    def test_prompt_makes_faithful_coverage_and_visual_breadth_explicit(self):
        instructions = _analysis_instructions().lower()
        payload = json.loads(_analysis_input(self.segments, "step_by_step"))
        requirements = " ".join(payload["documentation_requirements"]).lower()

        self.assertIn("not a condensed", instructions)
        self.assertIn("entire transcript", instructions)
        self.assertIn("0-60 screenshot candidates", requirements)
        self.assertIn("slides, diagrams, terminal commands", requirements)
        self.assertIn("no gap or overlap", requirements)
        self.assertIn("incomplete", payload["success_criterion"].lower())
        self.assertFalse(payload["transcript_coverage"]["truncated"])
        self.assertEqual(len(payload["segments"]), len(self.segments))


class ScreenshotCandidateContractTests(unittest.TestCase):
    def test_deduplication_preserves_issue_resolution_and_distant_repeats(self):
        issue = _candidate(10, 0.8, event_index=0, visual_kind="error")
        resolution = _candidate(11, 0.9, event_index=1, visual_kind="result")
        same_event_lower = _candidate(20, 0.6, event_index=2, visual_kind="result")
        same_event_higher = _candidate(20.5, 0.95, event_index=2, visual_kind="result")
        legacy_early = _candidate(40, 0.7, event_index=None)
        legacy_distant = _candidate(75, 0.75, event_index=None)

        result = _dedupe_candidates(
            [
                legacy_distant,
                same_event_lower,
                issue,
                same_event_higher,
                resolution,
                legacy_early,
            ]
        )

        self.assertEqual(
            [item.timestamp for item in result],
            [10, 11, 20.5, 40, 75],
        )

    def test_distant_same_event_states_are_not_collapsed_by_similar_text(self):
        before = _candidate(10, 0.8, event_index=4, visual_kind="result")
        later = _candidate(30, 0.9, event_index=4, visual_kind="result")

        result = _dedupe_candidates([before, later])

        self.assertEqual([item.timestamp for item in result], [10, 30])

    def test_structured_contract_allows_sixty_but_rejects_sixty_one_candidates(self):
        candidate = {
            "event_index": 0,
            "anchor_segment_index": 0,
            "evidence_segment_indices": [0],
            "timestamp": 1,
            "confidence": 0.8,
            "rationale": "The state is useful visual evidence.",
            "visual_goal": "Show the recorded state.",
            "visual_kind": "application_state",
            "heading": "Record the state",
            "body": "Record the state shown during this event.",
        }
        base = {
            "document_title": "Session",
            "document_summary": "A complete session record.",
            "process_overview": "The complete recorded activity.",
            "workflow_phases": [_phase(0).model_dump()],
        }

        accepted = DocumentationAnalysisModel(
            **base, candidates=[candidate for _ in range(60)]
        )
        self.assertEqual(len(accepted.candidates), 60)
        with self.assertRaises(ValidationError):
            DocumentationAnalysisModel(
                **base, candidates=[candidate for _ in range(61)]
            )


class VisualReviewBatchingContractTests(unittest.TestCase):
    def test_openai_review_batches_and_remaps_local_indices_to_global_indices(self):
        proposals = [
            _candidate(
                float(index),
                0.8,
                event_index=index,
                visual_kind="application_state",
            )
            for index in range(5)
        ]
        frame_options = [
            [FrameOption(f"frame_{index}", float(index), f"frame-{index}.jpg")]
            for index in range(5)
        ]

        class FakeResponses:
            def __init__(self) -> None:
                self.calls: list[dict] = []
                self.offset = 0

            def parse(self, **kwargs):
                self.calls.append(kwargs)
                batch_number = len(self.calls)
                batch_size = [2, 2, 1][batch_number - 1]
                reviews = [
                    VisualReviewItemModel(
                        candidate_index=local_index,
                        selected_label=f"frame_{self.offset + local_index}",
                        confidence=0.9,
                        rationale="The requested state is visible.",
                        visible_evidence="The labeled state is legible.",
                    )
                    for local_index in range(batch_size)
                ]
                self.offset += batch_size
                return SimpleNamespace(
                    output_parsed=VisualReviewModel(reviews=reviews),
                    output=[
                        SimpleNamespace(
                            type="reasoning",
                            summary=[
                                SimpleNamespace(text=f"Reviewed visual batch {batch_number}.")
                            ],
                        )
                    ],
                )

        fake_responses = FakeResponses()
        provider = OpenAIChatProvider.__new__(OpenAIChatProvider)
        provider.provider_name = "openai"
        provider.settings = SimpleNamespace(
            openai_model="gpt-5.6-sol",
            openai_reasoning_effort="high",
            visual_review_batch_size=2,
        )
        provider.last_visual_reasoning_summary = None
        provider._openai_client = lambda: SimpleNamespace(responses=fake_responses)

        with patch("pathlib.Path.read_bytes", return_value=b"jpeg"):
            selections = provider.review_frames(proposals, frame_options)

        self.assertEqual(len(fake_responses.calls), 3)
        self.assertEqual(
            [selection.candidate_index for selection in selections],
            list(range(5)),
        )
        self.assertEqual(
            [selection.selected_label for selection in selections],
            [f"frame_{index}" for index in range(5)],
        )
        self.assertEqual(
            provider.last_visual_reasoning_summary,
            "Reviewed visual batch 1. Reviewed visual batch 2. Reviewed visual batch 3.",
        )


class SceneCoverageProposalContractTests(unittest.TestCase):
    @staticmethod
    def _event(
        heading: str,
        start_segment_index: int,
        end_segment_index: int,
        start_timestamp: float,
        end_timestamp: float,
    ) -> SessionEvent:
        return SessionEvent(
            heading=heading,
            event_type="discussion",
            what_happened=f"Recorded activity for {heading}.",
            start_segment_index=start_segment_index,
            end_segment_index=end_segment_index,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            transcript_evidence=(),
        )

    def test_semantic_proposals_are_never_removed_even_when_over_capacity(self):
        semantic = [
            _candidate(float(timestamp), 0.9, event_index=0)
            for timestamp in (10, 11, 12)
        ]

        result, added = _add_scene_coverage_proposals(
            semantic,
            [VisualChange(40, 0.9)],
            [self._event("Install the tool", 0, 0, 0, 60)],
            [TranscriptSegment(0, 60, "Install the tool and verify it.")],
            60,
            max_candidates=2,
            minimum_spacing=8,
        )

        self.assertEqual(result, semantic)
        self.assertEqual(added, 0)

    def test_scene_additions_fill_only_unused_candidate_capacity(self):
        semantic = [
            _candidate(float(timestamp), 0.9, event_index=0)
            for timestamp in (5, 15)
        ]
        changes = [
            VisualChange(30, 0.2),
            VisualChange(50, 0.3),
            VisualChange(70, 0.4),
        ]

        result, added = _add_scene_coverage_proposals(
            semantic,
            changes,
            [self._event("Configure the tool", 0, 0, 0, 90)],
            [TranscriptSegment(0, 90, "Configure the tool and review its states.")],
            90,
            max_candidates=4,
            minimum_spacing=8,
        )

        self.assertEqual(len(result), 4)
        self.assertEqual(added, 2)
        self.assertTrue(all(proposal in result for proposal in semantic))

    def test_scene_proposal_maps_to_nearest_event_and_transcript_segment(self):
        events = [
            self._event("Prepare the environment", 0, 0, 0, 8),
            self._event("Resolve the installer error", 1, 1, 20, 28),
        ]
        segments = [
            TranscriptSegment(0, 5, "Open the installation directory."),
            TranscriptSegment(20, 25, "The corrected command completes successfully."),
        ]

        result, added = _add_scene_coverage_proposals(
            [],
            [VisualChange(21, 0.2, capture_timestamp=22)],
            events,
            segments,
            30,
            max_candidates=10,
            minimum_spacing=8,
        )

        self.assertEqual(added, 1)
        proposal = result[0]
        self.assertEqual(proposal.timestamp, 22)
        self.assertEqual(proposal.event_index, 1)
        self.assertEqual(proposal.step_index, 1)
        self.assertEqual(proposal.anchor_segment_index, 1)
        self.assertEqual(proposal.heading, "Resolve the installer error")
        self.assertEqual(proposal.transcript_excerpt, segments[1].text)
        self.assertEqual(proposal.visual_kind, "application_state")
        self.assertIn("distinct screen state", proposal.reason.lower())
        self.assertIn(
            "Resolve the installer error",
            proposal.decision_trace.visual_goal,
        )

    def test_multiple_spaced_scene_moments_survive_within_the_same_event(self):
        event = self._event("Review the long configuration", 0, 0, 0, 100)
        segment = TranscriptSegment(0, 100, "Review each visible configuration state.")

        result, added = _add_scene_coverage_proposals(
            [],
            [
                VisualChange(10, 0.2, capture_timestamp=11),
                VisualChange(30, 0.3, capture_timestamp=31),
            ],
            [event],
            [segment],
            100,
            max_candidates=5,
            minimum_spacing=8,
        )

        self.assertEqual(added, 2)
        self.assertEqual([proposal.timestamp for proposal in result], [11, 31])
        self.assertEqual([proposal.event_index for proposal in result], [0, 0])


class AnalysisPersistenceContractTests(unittest.TestCase):
    def test_analysis_atomically_persists_events_and_candidate_event_links(self):
        segments = [
            TranscriptSegment(
                0,
                5,
                "Run winget install Contoso.Tool and confirm that it succeeds.",
                "Sam",
            )
        ]
        event = SessionEvent(
            heading="Install Contoso Tool",
            event_type="result",
            what_happened="The command was run and the installation succeeded.",
            start_segment_index=0,
            end_segment_index=0,
            start_timestamp=0,
            end_timestamp=5,
            transcript_evidence=(
                TranscriptEvidence(
                    segment_index=0,
                    start=0,
                    end=5,
                    text=segments[0].text,
                    speaker="Sam",
                ),
            ),
            commands=("winget install Contoso.Tool",),
            outcome="The installation succeeded.",
            future_guidance=("Use the same command for the next installation.",),
        )
        step = ProcedureStep(
            heading=event.heading,
            body=event.what_happened,
            transcript_excerpt=segments[0].text,
            timestamp=0,
        )
        proposal = CandidateProposal(
            timestamp=4,
            confidence=0.9,
            reason="The successful terminal result is useful evidence.",
            heading=event.heading,
            body=event.what_happened,
            transcript_excerpt=segments[0].text,
            anchor_segment_index=0,
            window_start=0,
            window_end=5,
            event_index=0,
            step_index=0,
            visual_kind="result",
        )
        analysis = LLMAnalysisResult(
            document_title="Contoso Tool installation session",
            document_summary="A faithful record of the successful installation.",
            process_overview="Run the command and confirm its result.",
            workflow_phases=("Install: Run and verify the command",),
            candidates=(proposal,),
            steps=(step,),
            events=(event,),
        )

        class FakeProvider:
            last_visual_reasoning_summary = None

            def analyze(self, _segments, _template):
                return analysis

        project = {
            "id": "session-persistence",
            "status": "queued",
            "template": "step_by_step",
            "video_path": "session.mp4",
            "transcript_path": "session.vtt",
        }
        persisted_records: list[dict] = []
        persisted_updates: dict = {}

        def update_project(_project_id, **fields):
            project.update(fields)
            return dict(project)

        def replace_candidates(_project_id, records, **kwargs):
            persisted_records.extend(records)
            persisted_updates.update(kwargs["project_updates"])
            project.update(kwargs["project_updates"])
            return records

        with patch("app.main.update_project", side_effect=update_project), patch(
            "app.main.parse_transcript", return_value=segments
        ), patch("app.main.get_llm_provider", return_value=FakeProvider()), patch(
            "app.main.list_candidates", return_value=[]
        ), patch(
            "app.main.extract_frame", side_effect=lambda _v, _t, output, **_k: output
        ), patch(
            "app.main.replace_ai_candidates", side_effect=replace_candidates
        ), patch(
            "app.main._cleanup_frame_paths"
        ), patch.object(
            settings, "visual_scene_detection_enabled", False
        ), patch.object(
            settings, "visual_review_enabled", False
        ), patch.object(
            settings, "llm_provider", "mock"
        ):
            _analyze_project_job(project["id"])

        self.assertEqual(project["status"], "needs_review")
        self.assertEqual(len(persisted_records), 1)
        self.assertEqual(persisted_records[0]["event_index"], 0)
        self.assertEqual(persisted_records[0]["step_index"], 0)
        persisted_events = json.loads(persisted_updates["session_events_json"])
        self.assertEqual(len(persisted_events), 1)
        self.assertEqual(persisted_events[0]["commands"], ["winget install Contoso.Tool"])
        self.assertEqual(persisted_events[0]["outcome"], "The installation succeeded.")
        self.assertEqual(
            persisted_events[0]["transcript_evidence"][0]["text"],
            segments[0].text,
        )


if __name__ == "__main__":
    unittest.main()
