import unittest

from app.domain import (
    DocumentIntent,
    DocumentPlan,
    PlannedSection,
    ScreenshotMarker,
    TranscriptEvidence,
    TranscriptSegment,
)
from app.screenshot_coverage import (
    CoverageConfig,
    ScreenTimeline,
    apply_coverage,
    planner_screen_changes,
    refine_capture_time,
)
from app.visual_coverage import VisualChange


def _plan(sections, markers=()):
    return DocumentPlan(
        title="Demo",
        summary="",
        intent=DocumentIntent(purpose="Document the demo."),
        sections=tuple(sections),
        screenshot_markers=tuple(markers),
    )


def _section(section_id, indices, title=None):
    return PlannedSection(
        section_id, title or section_id.title(), "Explain it.", ("Point.",), tuple(indices)
    )


def _marker(marker_id, section_id, timestamp, segment_index, segment):
    return ScreenshotMarker(
        marker_id=marker_id,
        section_id=section_id,
        timestamp=timestamp,
        window_start=max(0.0, segment.start - 2),
        window_end=segment.end + 2,
        rationale="Planner choice.",
        nearby_transcript=(
            TranscriptEvidence(segment_index, segment.start, segment.end, segment.text),
        ),
        content_brief="Show it.",
    )


class RefineCaptureTimeTests(unittest.TestCase):
    def setUp(self):
        self.timeline = ScreenTimeline(
            [VisualChange(10.0, 0.4), VisualChange(30.0, 0.3)], duration=60.0
        )

    def test_moves_capture_off_a_transition(self):
        timestamp, note = refine_capture_time(
            10.2, window_end=14.0, anchor_text="This is the architecture.", timeline=self.timeline
        )
        self.assertEqual(timestamp, 11.0)
        self.assertIn("settled screen", note)

    def test_follows_a_narrated_action_to_the_screen_it_produced(self):
        timestamp, note = refine_capture_time(
            27.0, window_end=29.0, anchor_text="Now I click Generate response.", timeline=self.timeline
        )
        self.assertEqual(timestamp, 31.0)
        self.assertIn("after the narrated action", note)

    def test_leaves_a_stable_capture_alone(self):
        timestamp, note = refine_capture_time(
            20.0, window_end=24.0, anchor_text="As you can see here.", timeline=self.timeline
        )
        self.assertEqual((timestamp, note), (20.0, None))

    def test_without_a_timeline_nothing_changes(self):
        timestamp, note = refine_capture_time(
            10.2, window_end=14.0, anchor_text="click", timeline=ScreenTimeline([])
        )
        self.assertEqual((timestamp, note), (10.2, None))


class ApplyCoverageTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            TranscriptSegment(0, 8, "Welcome everyone, thanks for joining today."),  # 0
            TranscriptSegment(8, 20, "So on this slide you can see the three layers."),  # 1
            TranscriptSegment(20, 40, "We have been working on this for a long time."),  # 2
            TranscriptSegment(40, 44, "Now I click Generate."),  # 3
            TranscriptSegment(44, 70, "That is the outcome we wanted for customers."),  # 4
            TranscriptSegment(70, 90, "We would like a pilot with your team next month."),  # 5
            TranscriptSegment(90, 120, "Pricing is still being finalised by the team."),  # 6
        ]
        self.sections = [
            _section("intro", [0, 1, 2]),
            _section("demo", [3, 4]),
            _section("next", [5, 6], title="Next steps"),
        ]
        # 8.5: slide appears while it is discussed; 41: result after the click;
        # 95: a long-lived new screen nobody mentions; 100-104: a burst of
        # navigation (short dwell) that should not be proposed on its own.
        self.changes = [
            VisualChange(8.5, 0.5),
            VisualChange(41.0, 0.3),
            VisualChange(95.0, 0.25),
            VisualChange(100.0, 0.2),
            VisualChange(102.0, 0.2),
            VisualChange(104.0, 0.2),
        ]

    def _apply(self, markers=(), changes=None, **config):
        return apply_coverage(
            _plan(self.sections, markers),
            self.segments,
            self.changes if changes is None else changes,
            duration=130.0,
            id_prefix="job:",
            config=CoverageConfig(**config),
        )

    def test_backfills_speaker_cues_action_results_and_new_screens(self):
        result = self._apply()
        origins = {
            result.evidence[marker.marker_id].origin: marker
            for marker in result.plan.screenshot_markers
        }

        cue = origins["speaker_cue"]
        self.assertEqual(cue.timestamp, 9.5)  # settled after the 8.5 s slide change
        self.assertEqual(cue.section_id, "intro")
        action = origins["action_result"]
        self.assertEqual(action.timestamp, 42.0)
        self.assertEqual(action.section_id, "demo")
        screen = origins["screen_change"]
        self.assertGreaterEqual(screen.timestamp, 104.0)  # the last, settled screen
        self.assertEqual(result.stats["screen_change"], 1)  # the burst collapses
        self.assertTrue(all(m.marker_id.startswith("job:auto-") for m in result.plan.screenshot_markers))
        evidence = result.evidence[cue.marker_id]
        self.assertTrue(any("pointed at the screen" in item for item in evidence.signals))

    def test_ordinary_action_words_without_a_screen_change_are_ignored(self):
        result = self._apply(changes=[])
        origins = [result.evidence[m.marker_id].origin for m in result.plan.screenshot_markers]
        # "click Generate" has no screen change to confirm it.
        self.assertNotIn("action_result", origins)
        self.assertEqual(origins, ["speaker_cue"])

    def test_planner_markers_are_kept_annotated_and_deduplicate_by_screen_state(self):
        planner = _marker("job:plan-1", "intro", 12.0, 1, self.segments[1])
        result = self._apply(markers=[planner])

        kept = next(m for m in result.plan.screenshot_markers if m.marker_id == "job:plan-1")
        self.assertEqual(kept.timestamp, 12.0)
        info = result.evidence["job:plan-1"]
        self.assertEqual(info.origin, "planner")
        self.assertGreater(info.confidence, 0.75)  # corroborated by cue + change
        # The speaker cue lands on the same screen state as the planner marker.
        self.assertEqual(result.stats["speaker_cue"], 0)

    def test_distinct_screens_are_not_merged_just_because_they_are_close(self):
        segments = [
            TranscriptSegment(0, 6, "You can see the login page here."),
            TranscriptSegment(6, 12, "And now you can see the dashboard here."),
        ]
        changes = [VisualChange(1.0, 0.4), VisualChange(7.0, 0.4)]
        result = apply_coverage(
            _plan([_section("s", [0, 1])]), segments, changes, duration=60.0
        )
        self.assertEqual(len(result.plan.screenshot_markers), 2)

    def test_uncovered_sections_are_promoted_and_the_cap_is_respected(self):
        result = self._apply(max_total_markers=2)
        self.assertEqual(len(result.plan.screenshot_markers), 2)
        sections = {m.section_id for m in result.plan.screenshot_markers}
        # With room for only two, both go to different sections rather than
        # spending the budget inside one.
        self.assertEqual(len(sections), 2)

    def test_planner_screen_changes_is_compact_and_text_only(self):
        changes = [VisualChange(8.5, 0.5, 9.5), VisualChange(41.0, 0.05, 42.0)]
        self.assertEqual(
            planner_screen_changes(changes),
            [
                {"settled_at": 9.5, "change": "major"},
                {"settled_at": 42.0, "change": "minor"},
            ],
        )


class MockPlannerRegressionTests(unittest.TestCase):
    def test_filler_only_segments_do_not_crash_the_mock_planner(self):
        from app.llm.providers import MockLLMProvider

        segments = [
            TranscriptSegment(0, 2, "OK."),
            TranscriptSegment(2, 6, "Now click Save to store the policy."),
        ]
        plan = MockLLMProvider().plan_document(segments, DocumentIntent(purpose="Doc it."))
        self.assertTrue(plan.sections)


if __name__ == "__main__":
    unittest.main()
