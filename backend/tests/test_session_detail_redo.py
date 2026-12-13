"""Session types, level of detail, and redoing screenshot suggestions."""

from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import db, estimates, main, usage
from app.domain import (
    AuthoredDocument,
    AuthoredSection,
    DocumentIntent,
    DocumentPlan,
    PlannedSection,
    ScreenshotMarker,
    TranscriptEvidence,
    TranscriptSegment,
)
from app.llm import providers
from app.templates import describe_session, normalize_detail_level
from app.visual_coverage import VisualChange, VisualCoverageDiagnostics, VisualCoverageResult

_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAgAAAQABAAD//gAPTGF2YzYzLjEuMTAwAP/bAEMACAQEBAQE"
    "BQUFBQUFBgYGBgYGBgYGBgYGBgcHBwgICAcHBwYGBwcICAgICQkJCAgICAkJCgoK"
    "DAwLCw4ODhERFP/EAEwAAQEAAAAAAAAAAAAAAAAAAAAHAQEBAAAAAAAAAAAAAAAAA"
    "AAFBxABAAAAAAAAAAAAAAAAAAAAABEBAAAAAAAAAAAAAAAAAAAAAP/AABEIABAAEAM"
    "BIgACEQADEQD/2gAMAwEAAhEDEQA/AI4Av4p//9k="
)

SEGMENTS = [
    {"start": 0, "end": 4, "text": "This slide shows the architecture."},
    {"start": 4, "end": 8, "text": "Here is the login page."},
    {"start": 8, "end": 12, "text": "Now the deployment settings."},
    {"start": 12, "end": 16, "text": "And the final result screen."},
]


def _marker(marker_id, section_id, t, brief="Show it."):
    return ScreenshotMarker(marker_id, section_id, t, t - 1, t + 1, "Why.", (), brief)


class _RedoProvider:
    supports_frame_triage = False

    def __init__(self):
        self.intent = None
        self.calls: list[dict] = []
        self.redo_markers: tuple[ScreenshotMarker, ...] = ()
        self.error: Exception | None = None

    def plan_document(self, segments, intent, template=None, *, screen_changes=None):
        self.intent = intent
        evidence = tuple(TranscriptEvidence(i, s.start, s.end, s.text) for i, s in enumerate(segments))
        return DocumentPlan(
            title="Guide", summary="Plan.", intent=intent,
            sections=(
                PlannedSection("a", "Architecture", "Explain it.", ("Point.",), (0, 1)),
                PlannedSection("b", "Deployment", "Deploy it.", ("Point.",), (2, 3)),
            ),
            screenshot_markers=tuple(
                ScreenshotMarker(mid, sec, t, t - 1, t + 1, "Why.", evidence[i : i + 1], f"Show {mid}.")
                for i, (mid, sec, t) in enumerate(
                    [("a1", "a", 2.0), ("a2", "a", 6.0), ("b1", "b", 10.0), ("b2", "b", 14.0)]
                )
            ),
        )

    def suggest_markers(self, segments, plan, instruction, *, screen_changes=None, kept=(), section_ids=None):
        self.calls.append({
            "instruction": instruction,
            "kept": sorted(m.timestamp for m in kept),
            "section_ids": section_ids,
            "intent": plan.intent,
            "screen_changes": screen_changes,
        })
        usage.record_response("resuggest", "openai", "gpt-5.6-luna", SimpleNamespace(
            usage=SimpleNamespace(input_tokens=5000, output_tokens=900,
                                  input_tokens_details=None, output_tokens_details=None)))
        if self.error:
            raise self.error
        return self.redo_markers

    def author_document(self, segments, plan, approved_marker_ids=(), user_feedback="", *,
                        review_context=None, existing_document=None, progress=None):
        self.intent = plan.intent
        return AuthoredDocument("Guide", "Done.", (AuthoredSection("a", "Architecture", "Prose.", ()),))


class RedoApiTests(unittest.TestCase):
    def setUp(self):
        root_parent = Path(__file__).resolve().parents[1] / ".test-tmp-redo"
        root_parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=root_parent)
        root = Path(self.tmp.name)
        self.settings = SimpleNamespace(
            data_dir=root, projects_dir=root / "projects", db_path=root / "app.sqlite3",
            llm_provider="openai", openai_api_key="", auto_crop_enabled=False,
            openai_planning_model="gpt-5.6-luna", openai_authoring_model="gpt-5.6-terra",
        )
        self.settings.projects_dir.mkdir(parents=True)
        self.patches = [
            patch("app.db.get_settings", return_value=self.settings),
            patch("app.main.settings", self.settings),
        ]
        for item in self.patches:
            item.start()
        db.init_db()
        self.client = TestClient(main.app)
        self.provider = _RedoProvider()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.tmp.cleanup()

    # ---------- helpers

    def _frame(self, _video, timestamp, output_path, **kwargs):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(_JPEG)
        return Path(output_path)

    def _scan(self, *_args, **kwargs):
        diagnostics = VisualCoverageDiagnostics("ffmpeg", 16.0, 2.0, 0.035, 0.0, 4, 4, 4, 0.1, "")
        changes = tuple(VisualChange(t, 0.4, t + 1.0) for t in (1.0, 5.0, 9.0, 13.0))
        return VisualCoverageResult(changes, diagnostics)

    def _upload(self, expect=200, **data):
        response = self.client.post(
            "/projects",
            data={"purpose": "Hand over the service.", **data},
            files={"video": ("s.mp4", b"video", "video/mp4"),
                   "transcript": ("t.json", json.dumps({"segments": SEGMENTS}).encode(), "application/json")},
        )
        self.assertEqual(response.status_code, expect, response.text)
        return response.json()

    def _planned(self, **data):
        project = self._upload(**data)
        with patch("app.main.get_llm_provider", return_value=self.provider), \
                patch("app.main.extract_frame", side_effect=self._frame), \
                patch("app.main.detect_visual_changes", side_effect=self._scan):
            main._plan_project_job(project["id"])
        planned = self.client.get(f"/projects/{project['id']}").json()
        self.assertEqual(planned["status"], "plan_review", planned["error"])
        return planned

    def _decide(self, project, decisions: dict[str, str], extra=()):
        items = []
        for c in project["candidates"]:
            local = c["id"].split(":", 1)[-1]
            items.append({
                "id": c["id"], "section_id": c["section_id"], "timestamp": c["timestamp"],
                "heading": c["heading"], "body": c["body"], "feedback": "",
                "status": decisions.get(local, c["status"]),
            })
        items.extend(extra)
        with patch("app.main.extract_frame", side_effect=self._frame):
            response = self.client.patch(f"/projects/{project['id']}/candidates", json={"candidates": items})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _redo(self, project_id, expect=200, **body):
        with patch("app.main.get_llm_provider", return_value=self.provider), \
                patch("app.main.extract_frame", side_effect=self._frame):
            response = self.client.post(f"/projects/{project_id}/resuggest", json=body)
        self.assertEqual(response.status_code, expect, response.text)
        return self.client.get(f"/projects/{project_id}").json()

    @staticmethod
    def _by_local(project):
        return {c["id"].split(":", 1)[-1]: c for c in project["candidates"]}

    # ---------- tests

    def test_redo_replaces_pending_suggestions_and_keeps_accepted_and_manual_ones(self):
        planned = self._planned(session_type="kt", detail_level="concise")
        self.assertEqual(planned["session_type"], "kt")
        self.assertEqual(planned["detail_level"], "concise")
        self.assertEqual(self.provider.intent.session_type, "Knowledge transfer (KT)")
        self.assertIn("new owner", self.provider.intent.session_focus)
        self.assertEqual(self.provider.intent.detail_level, "concise")

        manual = {"id": None, "section_id": "b", "timestamp": 15.0, "heading": "Mine",
                  "body": "My frame.", "feedback": "", "status": "approved"}
        reviewed = self._decide(planned, {"a1": "approved"}, extra=[manual])
        self.provider.redo_markers = (
            _marker("n1", "b", 11.0, "Deployment settings form."),
            _marker("dup", "a", 2.4),  # same screen as the kept a1: dropped
            _marker("n2", "a", 7.0, "Login page."),
        )
        redone = self._redo(planned["id"], instruction="Only the result screens", keep_accepted=True)

        self.assertEqual(redone["status"], "plan_review")
        by_local = self._by_local(redone)
        self.assertEqual(by_local["a1"]["status"], "approved")
        self.assertTrue(any(c["heading"] == "Mine" for c in redone["candidates"]))
        for gone in ("a2", "b1", "b2"):
            self.assertNotIn(gone, by_local)
        new = [c for c in redone["candidates"] if ":redo-" in c["id"]]
        self.assertEqual(len(new), 2)
        self.assertTrue(all(c["status"] == "suggested" for c in new))
        self.assertTrue(all(c["decision_trace"]["origin"] == "redo" for c in new))
        self.assertTrue(all(c["screenshot_url"] for c in new))
        self.assertEqual({c["section_id"] for c in new}, {"a", "b"})

        call = self.provider.calls[-1]
        self.assertEqual(call["instruction"], "Only the result screens")
        self.assertEqual(call["kept"], [2.0, 15.0])
        self.assertIsNone(call["section_ids"])
        self.assertTrue(call["screen_changes"])
        self.assertEqual(call["intent"].detail_level, "concise")

        state = redone["options"]["resuggest"]
        self.assertEqual((state["status"], state["replaced"], state["added"]), ("done", 3, 2))
        self.assertEqual(len(redone["options"]["resuggest_history"]), 1)
        plan_ids = {m["marker_id"].split(":", 1)[-1] for m in redone["document_plan"]["screenshot_markers"]}
        self.assertIn("a1", plan_ids)
        self.assertNotIn("a2", plan_ids)
        self.assertEqual(len([m for m in plan_ids if m.startswith("redo-")]), 2)

        redo_cost = [e for e in redone["cost"]["entries"] if e["stage"] == "resuggest"]
        self.assertEqual(len(redo_cost), 1)
        self.assertEqual(redo_cost[0]["label"], "Screenshot redo")
        self.assertEqual(redo_cost[0]["instruction"], "Only the result screens")
        self.assertEqual(redo_cost[0]["phase"], "first_draft")
        del reviewed

    def test_redo_limited_to_one_section_can_replace_accepted_suggestions(self):
        planned = self._planned()
        self._decide(planned, {"b1": "approved", "a1": "approved"})
        self.provider.redo_markers = (_marker("x", "a", 11.5, "Deploy form."),)
        redone = self._redo(
            planned["id"], instruction="Show the deployment form", keep_accepted=False, section_ids=["b"]
        )
        by_local = self._by_local(redone)
        self.assertEqual(by_local["a1"]["status"], "approved")
        self.assertIn("a2", by_local)
        self.assertNotIn("b1", by_local)
        self.assertNotIn("b2", by_local)
        new = [c for c in redone["candidates"] if ":redo-" in c["id"]]
        # Attached to the requested section even though the model said "a".
        self.assertEqual([c["section_id"] for c in new], ["b"])
        self.assertEqual(self.provider.calls[-1]["section_ids"], ("b",))
        self.assertEqual(self.provider.calls[-1]["kept"], [2.0, 6.0])

    def test_a_failed_redo_keeps_the_previous_suggestions(self):
        planned = self._planned()
        before = sorted(c["id"] for c in planned["candidates"])
        self.provider.error = RuntimeError("model unavailable")
        redone = self._redo(planned["id"], instruction="Fewer screenshots")
        self.assertEqual(redone["status"], "plan_review")
        self.assertEqual(sorted(c["id"] for c in redone["candidates"]), before)
        state = redone["options"]["resuggest"]
        self.assertEqual(state["status"], "failed")
        self.assertIn("model unavailable", state["error"])
        failed_cost = [e for e in redone["cost"]["entries"] if e["stage"] == "resuggest"]
        self.assertEqual([e["succeeded"] for e in failed_cost], [False])

    def test_redo_validates_its_request(self):
        project = self._upload()
        response = self.client.post(f"/projects/{project['id']}/resuggest", json={"instruction": "Fewer"})
        self.assertEqual(response.status_code, 409)  # no plan yet
        planned = self._planned()
        response = self.client.post(
            f"/projects/{planned['id']}/resuggest", json={"instruction": "Fewer", "section_ids": ["zzz"]}
        )
        self.assertEqual(response.status_code, 422)
        response = self.client.post(f"/projects/{planned['id']}/resuggest", json={"instruction": ""})
        self.assertEqual(response.status_code, 422)
        db.update_project(planned["id"], status="suggesting")
        response = self.client.post(f"/projects/{planned['id']}/resuggest", json={"instruction": "Fewer"})
        self.assertEqual(response.status_code, 409)

    def test_session_type_and_detail_level_are_stored_validated_and_editable(self):
        self._upload(expect=422, session_type="other")
        self._upload(expect=422, session_type="podcast")
        custom = self._upload(session_type="other", session_label="Vendor security assessment")
        self.assertEqual((custom["session_type"], custom["session_label"]), ("other", "Vendor security assessment"))
        self.assertEqual(custom["detail_level"], "standard")

        response = self.client.patch(f"/projects/{custom['id']}", json={"detail_level": "detailed"})
        self.assertEqual(response.json()["detail_level"], "detailed")
        response = self.client.patch(f"/projects/{custom['id']}", json={"session_type": "meeting"})
        body = response.json()
        self.assertEqual((body["session_type"], body["session_label"]), ("meeting", None))
        response = self.client.patch(f"/projects/{custom['id']}", json={"detail_level": "verbose"})
        self.assertEqual(response.status_code, 422)

        catalog = self.client.get("/session-types").json()
        self.assertIn("kt", catalog["session_types"])
        self.assertEqual(catalog["other"], "other")
        self.assertEqual(set(catalog["detail_levels"]), {"concise", "standard", "detailed"})

    def test_authoring_uses_the_current_detail_level_and_session(self):
        planned = self._planned(session_type="other", session_label="Vendor walkthrough", detail_level="concise")
        self.assertEqual(self.provider.intent.session_type, "Vendor walkthrough")
        self.assertIsNone(self.provider.intent.session_focus)
        self._decide(planned, {"a1": "approved", "a2": "removed", "b1": "removed", "b2": "removed"})
        self.client.patch(f"/projects/{planned['id']}", json={"detail_level": "detailed"})
        with patch("app.main.get_llm_provider", return_value=self.provider):
            main._author_project_job(planned["id"])
        self.assertEqual(self.provider.intent.detail_level, "detailed")
        self.assertEqual(self.provider.intent.session_type, "Vendor walkthrough")


class PromptAndEstimateTests(unittest.TestCase):
    def _plan(self, level="concise"):
        label, focus = describe_session("kt", None)
        intent = DocumentIntent(purpose="Hand over.", session_type=label, session_focus=focus, detail_level=level)
        sections = (
            PlannedSection("a", "Architecture", "Explain.", ("p",), (0, 1)),
            PlannedSection("b", "Deployment", "Deploy.", ("p",), (2, 3)),
        )
        return DocumentPlan("Guide", "Plan.", intent, sections, ())

    def test_prompts_carry_session_focus_and_detail_guidance(self):
        segments = [TranscriptSegment(s["start"], s["end"], s["text"]) for s in SEGMENTS]
        plan = self._plan()
        planning = json.loads(providers._planning_input(segments, plan.intent, "purpose_led"))
        self.assertEqual(planning["document_intent"]["session_type"], "Knowledge transfer (KT)")
        self.assertEqual(planning["detail_guidance"]["level"], "concise")
        self.assertIn("fewer, tighter sections", planning["detail_guidance"]["guidance"])
        self.assertIn("session_focus", providers._planning_instructions())

        authoring = json.loads(providers._authoring_input(segments, plan, (), {}, None))
        self.assertIn("bullet points", authoring["detail_guidance"]["guidance"])

        kept = (_marker("k", "a", 2.0),)
        redo = json.loads(providers._suggestion_input(segments, plan, "Only diagrams", [], kept, plan.sections[1:]))
        self.assertEqual(redo["reviewer_instruction"], "Only diagrams")
        self.assertEqual(redo["sections_in_scope"], ["b"])
        self.assertEqual([s["in_scope"] for s in redo["outline"]["sections"]], [False, True])
        self.assertEqual(redo["kept_screenshots"][0]["time"], 2.0)

    def test_model_redo_markers_are_grounded_and_kept_in_scope(self):
        segments = [TranscriptSegment(s["start"], s["end"], s["text"]) for s in SEGMENTS]
        plan = self._plan()
        parsed = [
            providers.ScreenshotMarkerModel(
                marker_id="m 1", section_id="a", anchor_segment_index=3, nearby_segment_indices=[3],
                timestamp=99.0, window_start=11.0, window_end=17.0, rationale="Result.", content_brief="Final result.",
            ),
            providers.ScreenshotMarkerModel(
                marker_id="m2", section_id="b", anchor_segment_index=40, nearby_segment_indices=[40],
                timestamp=1.0, window_start=0.0, window_end=2.0, rationale="Bad.", content_brief="Ungrounded.",
            ),
        ]
        markers = providers._build_suggested_markers(parsed, segments, plan, plan.sections[1:])
        self.assertEqual(len(markers), 1)  # the ungrounded one is dropped
        marker = markers[0]
        self.assertEqual(marker.section_id, "b")  # moved into the requested section
        self.assertTrue(12.0 <= marker.timestamp <= 16.0 + 2.0)  # clamped into the grounded window
        self.assertEqual(marker.marker_id, "m-1")

    def test_detail_level_shapes_screenshot_backfill(self):
        concise = main._coverage_config({"detail_level": "concise"})
        detailed = main._coverage_config({"detail_level": "detailed"})
        standard = main._coverage_config({})
        self.assertLess(concise.max_total_markers, standard.max_total_markers)
        self.assertGreater(concise.min_dwell_seconds, standard.min_dwell_seconds)
        self.assertLess(detailed.min_dwell_seconds, standard.min_dwell_seconds)
        self.assertEqual(normalize_detail_level("DETAILED"), "detailed")
        self.assertEqual(normalize_detail_level("nonsense"), "standard")

    def test_estimates_scale_writing_with_detail_and_price_a_redo(self):
        segments = [TranscriptSegment(i * 10.0, i * 10.0 + 9, "word " * 40) for i in range(300)]
        kwargs = dict(provider="openai", models={"planning": "gpt-5.6-luna", "authoring": "gpt-5.6-terra"},
                      segments=segments, duration_seconds=3000, needs_transcription=False, vision_triage=False)
        costs = {
            level: estimates.estimate_job(detail_level=level, **kwargs)
            for level in ("concise", "standard", "detailed")
        }
        self.assertLess(costs["concise"]["steps"]["authoring"]["output_tokens"],
                        costs["standard"]["steps"]["authoring"]["output_tokens"])
        self.assertLess(costs["standard"]["first_draft_usd"], costs["detailed"]["first_draft_usd"])
        self.assertGreater(costs["standard"]["resuggest_usd"], 0)
        self.assertEqual(costs["concise"]["detail_level"], "concise")

    def test_heuristic_redo_honours_counts_keywords_and_scope(self):
        segments = [
            TranscriptSegment(0, 4, "Open the settings page."),
            TranscriptSegment(10, 14, "Click save on the deployment form."),
            TranscriptSegment(20, 24, "Select the deployment region."),
            TranscriptSegment(30, 34, "Open the result tab."),
        ]
        plan = self._plan()
        base = providers.MockLLMProvider()
        everything = base.suggest_markers(segments, plan, "Every screen please")
        self.assertEqual(len(everything), 4)
        deployment = base.suggest_markers(segments, plan, "Only the deployment screens")
        self.assertEqual([m.timestamp for m in deployment], [everything[1].timestamp, everything[2].timestamp])
        two = base.suggest_markers(segments, plan, "just 2 screenshots")
        self.assertEqual(len(two), 2)
        scoped = base.suggest_markers(segments, plan, "Every screen", section_ids=["b"])
        self.assertTrue(scoped and all(m.section_id == "b" for m in scoped))
        kept = base.suggest_markers(segments, plan, "Every screen", kept=(_marker("k", "a", everything[0].timestamp),))
        self.assertEqual(len(kept), 3)
        with self.assertRaises(ValueError):
            base.suggest_markers(segments, plan, "  ")


if __name__ == "__main__":
    unittest.main()
