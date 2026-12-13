import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.config import Settings
from app.domain import (
    AuthoredDocument,
    AuthoredSection,
    DocumentIntent,
    DocumentPlan,
    DocumentReviewContext,
    MarkerReview,
    PlannedSection,
    ScreenshotMarker,
    TranscriptEvidence,
    TranscriptSegment,
)
from app.llm.providers import (
    AuthoredDocumentModel,
    AuthoredSectionModel,
    DocumentPlanModel,
    OpenAIChatProvider,
    PlannedSectionModel,
    ScreenshotMarkerModel,
    _authoring_instructions,
    _planning_instructions,
)


class StagedConfigTests(unittest.TestCase):
    def test_cost_conscious_defaults_and_legacy_model_override(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings()

        self.assertEqual(settings.openai_model, "gpt-5.6-terra")
        self.assertEqual(settings.openai_planning_model, "gpt-5.6-luna")
        self.assertEqual(settings.openai_authoring_model, "gpt-5.6-terra")
        self.assertEqual(settings.openai_reasoning_effort, "low")
        self.assertFalse(settings.visual_review_enabled)

        with patch.dict(os.environ, {"OPENAI_MODEL": "deployment-model"}, clear=True):
            settings = Settings()

        self.assertEqual(settings.openai_planning_model, "deployment-model")
        self.assertEqual(settings.openai_authoring_model, "deployment-model")


class StagedProviderTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            TranscriptSegment(0, 5, "Open PowerShell and run winget install FFmpeg."),
            TranscriptSegment(8, 12, "The first command failed with package not found."),
            TranscriptSegment(15, 20, "Use the exact package ID and verify ffmpeg -version."),
        ]
        self.intent = DocumentIntent(
            purpose="Create a repeatable installation guide that retains the failed attempt.",
            audience="Windows administrators",
            document_type="troubleshooting",
            additional_instructions="Call out the exact verification command.",
        )

    @staticmethod
    def _provider(fake_responses):
        provider = OpenAIChatProvider.__new__(OpenAIChatProvider)
        provider.provider_name = "openai"
        provider.settings = SimpleNamespace(
            openai_model="legacy-model",
            openai_planning_model="gpt-5.6-luna",
            openai_authoring_model="gpt-5.6-terra",
            openai_reasoning_effort="high",
        )
        provider.last_visual_reasoning_summary = None
        provider._openai_client = lambda: SimpleNamespace(responses=fake_responses)
        return provider

    def test_planning_is_transcript_only_low_reasoning_and_returns_grounded_markers(self):
        parsed = DocumentPlanModel(
            title="Install FFmpeg on Windows",
            summary="A reviewable plan for installation and verification.",
            sections=[
                PlannedSectionModel(
                    section_id="install",
                    title="Install and troubleshoot",
                    objective="Explain the attempted installation and correction.",
                    key_points=["Keep the failed package lookup."],
                    source_segment_indices=[0, 1, 2],
                )
            ],
            screenshot_markers=[
                ScreenshotMarkerModel(
                    marker_id="failed-command",
                    section_id="install",
                    anchor_segment_index=1,
                    nearby_segment_indices=[0, 1],
                    timestamp=10,
                    window_start=7,
                    window_end=14,
                    rationale="Show the failure before explaining the correction.",
                    content_brief="Support the troubleshooting explanation.",
                )
            ],
        )

        class FakeResponses:
            def __init__(self):
                self.kwargs = None

            def parse(inner_self, **kwargs):
                inner_self.kwargs = kwargs
                return SimpleNamespace(
                    output_parsed=parsed,
                    output=[
                        SimpleNamespace(
                            type="reasoning",
                            summary=[SimpleNamespace(text="Mapped evidence into sections.")],
                        )
                    ],
                )

        responses = FakeResponses()
        plan = self._provider(responses).plan_document(
            self.segments, self.intent
        )

        self.assertEqual(responses.kwargs["model"], "gpt-5.6-luna")
        self.assertEqual(
            responses.kwargs["reasoning"], {"effort": "low", "summary": "auto"}
        )
        self.assertIs(responses.kwargs["text_format"], DocumentPlanModel)
        self.assertNotIn("input_image", responses.kwargs["input"])
        request = json.loads(responses.kwargs["input"])
        self.assertFalse(request["limits"]["vision_available"])
        self.assertEqual(request["document_intent"]["purpose"], self.intent.purpose)
        self.assertEqual(len(request["segments"]), 3)
        self.assertEqual(plan.sections[0].section_id, "install")
        self.assertEqual(plan.screenshot_markers[0].section_id, "install")
        self.assertEqual(
            [item.text for item in plan.screenshot_markers[0].nearby_transcript],
            [self.segments[0].text, self.segments[1].text],
        )
        self.assertEqual(plan.safe_reasoning_summary, "Mapped evidence into sections.")

    def test_authoring_uses_reviewed_markers_and_preserves_unaffected_human_edits(self):
        plan = self._plan()
        existing = AuthoredDocument(
            title="Human title",
            summary="Human summary",
            sections=(
                AuthoredSection("install", "Install", "Old install prose.", ()),
                AuthoredSection(
                    "verify", "My custom verification heading", "Human-edited prose.", ()
                ),
            ),
        )
        review = DocumentReviewContext(
            marker_reviews=(
                MarkerReview(
                    "failure",
                    True,
                    feedback="Keep the error text legible.",
                    content_brief="Place after the failed attempt paragraph.",
                ),
                MarkerReview("verification", False),
            ),
        )
        parsed = AuthoredDocumentModel(
            title="Install FFmpeg",
            summary="Install, troubleshoot, and verify FFmpeg.",
            sections=[
                AuthoredSectionModel(
                    section_id="install",
                    heading="Install and troubleshoot",
                    prose=(
                        "Run `winget install FFmpeg`.\n\n"
                        "- Record the package lookup failure."
                    ),
                    marker_ids=["failure", "verification"],
                ),
                AuthoredSectionModel(
                    section_id="verify",
                    heading="Model rewrote this heading",
                    prose="Model rewrote the unaffected human prose.",
                    marker_ids=[],
                ),
            ],
        )

        class FakeResponses:
            def __init__(self):
                self.kwargs = None

            def parse(inner_self, **kwargs):
                inner_self.kwargs = kwargs
                return SimpleNamespace(output_parsed=parsed, output=[])

        responses = FakeResponses()
        result = self._provider(responses).author_document(
            self.segments,
            plan,
            review_context=review.as_dict(),
            existing_document=existing,
        )

        self.assertEqual(responses.kwargs["model"], "gpt-5.6-terra")
        self.assertEqual(
            responses.kwargs["reasoning"], {"effort": "low", "summary": "auto"}
        )
        payload = json.loads(responses.kwargs["input"])
        self.assertEqual(payload["requirements"]["allowed_marker_ids"], ["failure"])
        self.assertEqual(payload["requirements"]["preserve_exact_section_ids"], ["verify"])
        self.assertFalse(payload["requirements"]["append_full_transcript"])
        self.assertEqual(
            payload["approved_screenshot_markers"][0]["content_brief"],
            "Place after the failed attempt paragraph.",
        )
        self.assertEqual([item["index"] for item in payload["source_evidence"]], [0, 1, 2])
        self.assertEqual(result.sections[0].marker_ids, ("failure",))
        self.assertIn("\n\n- Record", result.sections[0].prose)
        self.assertEqual(result.sections[1].heading, "My custom verification heading")
        self.assertEqual(result.sections[1].prose, "Human-edited prose.")
        self.assertFalse(result.include_transcript_appendix)
        self.assertNotIn("transcript", result.as_dict())

    def test_revision_preserves_omitted_sections_and_existing_marker_placements(self):
        current = AuthoredDocument(
            title="Install FFmpeg",
            summary="Current summary",
            sections=(
                AuthoredSection("install", "Install", "Original.", ("failure",)),
                AuthoredSection("verify", "Verify", "Keep this human edit.", ()),
            ),
        )
        parsed = AuthoredDocumentModel(
            title="Install FFmpeg safely",
            summary="Revised summary",
            sections=[
                AuthoredSectionModel(
                    section_id="install",
                    heading="Install safely",
                    prose="Revised installation prose.",
                    marker_ids=[],
                )
            ],
        )

        class FakeResponses:
            def parse(self, **kwargs):
                return SimpleNamespace(output_parsed=parsed, output=[])

        result = self._provider(FakeResponses()).revise_document(
            current, "Clarify only the installation section."
        )

        self.assertEqual(result.sections[0].marker_ids, ("failure",))
        self.assertEqual(result.sections[1].prose, "Keep this human edit.")
        self.assertFalse(result.include_transcript_appendix)

    def test_prompts_distinguish_planning_from_section_authoring(self):
        planning = _planning_instructions().lower()
        authoring = _authoring_instructions().lower()

        # Planning reads the transcript plus screen-change *timing* only; it
        # never sees pixels, so it must not claim anything is visible.
        self.assertIn("screen-change timeline", planning)
        self.assertIn("do not write final prose", planning)
        self.assertIn("no image has been seen", planning)
        self.assertIn("do not claim that anything specific is visible", planning)
        self.assertIn("favor recall", planning)
        self.assertIn("do not produce a timestamp", authoring)
        self.assertIn("never append the full transcript", authoring)
        self.assertIn("only approved marker ids", authoring)

    def _plan(self):
        evidence = tuple(
            TranscriptEvidence(index, item.start, item.end, item.text, item.speaker)
            for index, item in enumerate(self.segments)
        )
        return DocumentPlan(
            title="Install FFmpeg",
            summary="Plan the installation and verification.",
            intent=self.intent,
            sections=(
                PlannedSection(
                    "install",
                    "Install",
                    "Explain the installation and failed attempt.",
                    ("Run the installation command.", "Retain the failure."),
                    (0, 1),
                ),
                PlannedSection(
                    "verify",
                    "Verify",
                    "Explain verification.",
                    ("Run ffmpeg -version.",),
                    (2,),
                ),
            ),
            screenshot_markers=(
                ScreenshotMarker(
                    "failure",
                    "install",
                    10,
                    8,
                    12,
                    "Show the failure.",
                    evidence[:2],
                    "Support the failed attempt.",
                ),
                ScreenshotMarker(
                    "verification",
                    "verify",
                    18,
                    15,
                    20,
                    "Show verification.",
                    evidence[2:],
                    "Support the successful verification.",
                ),
            ),
        )


if __name__ == "__main__":
    unittest.main()
