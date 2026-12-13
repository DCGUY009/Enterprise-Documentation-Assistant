from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import db, main, usage
from app.domain import (
    AuthoredDocument,
    AuthoredSection,
    DocumentPlan,
    PlannedSection,
    ScreenshotMarker,
    TranscriptEvidence,
)
from app.visual_coverage import (
    VisualChange,
    VisualCoverageDiagnostics,
    VisualCoverageResult,
)

_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAgAAAQABAAD//gAPTGF2YzYzLjEuMTAwAP/bAEMACAQEBAQE"
    "BQUFBQUFBgYGBgYGBgYGBgYGBgcHBwgICAcHBwYGBwcICAgICQkJCAgICAkJCgoK"
    "DAwLCw4ODhERFP/EAEwAAQEAAAAAAAAAAAAAAAAAAAAHAQEBAAAAAAAAAAAAAAAAA"
    "AAFBxABAAAAAAAAAAAAAAAAAAAAABEBAAAAAAAAAAAAAAAAAAAAAP/AABEIABAAEAM"
    "BIgACEQADEQD/2gAMAwEAAhEDEQA/AI4Av4p//9k="
)


def _response(input_tokens, cached, output_tokens, model="gpt-5.6-terra-2026-07-09"):
    """A Responses-API-shaped result carrying only what accounting reads."""

    return SimpleNamespace(
        model=model,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_tokens_details=SimpleNamespace(cached_tokens=cached),
            output_tokens_details=SimpleNamespace(reasoning_tokens=500),
        ),
    )


class PricingTests(unittest.TestCase):
    def test_reads_responses_and_chat_completions_usage(self):
        self.assertEqual(
            usage.extract_usage(_response(1000, 200, 300)),
            {
                "input_tokens": 1000,
                "cached_input_tokens": 200,
                "output_tokens": 300,
                "reasoning_tokens": 500,
            },
        )
        chat = SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=900,
                completion_tokens=100,
                prompt_tokens_details=SimpleNamespace(cached_tokens=50),
                completion_tokens_details=None,
            )
        )
        self.assertEqual(
            usage.extract_usage(chat),
            {
                "input_tokens": 900,
                "cached_input_tokens": 50,
                "output_tokens": 100,
                "reasoning_tokens": 0,
            },
        )

    def test_cost_uses_cached_and_long_context_rates(self):
        luna = usage.rate_for("gpt-5.6-luna", 100_000)
        # 80k uncached * $0.20 + 20k cached * $0.02 + 10k output * $1.20, per 1M.
        self.assertAlmostEqual(usage.cost_usd(luna, 100_000, 20_000, 10_000), 0.0284)
        long = usage.rate_for("gpt-5.6-terra", 300_000)
        self.assertEqual(long["tier"], "long_context")
        self.assertAlmostEqual(usage.cost_usd(long, 300_000, 0, 1_000), 1.218)

    def test_snapshots_resolve_and_unknown_models_stay_unpriced(self):
        self.assertIsNotNone(usage.rate_for("gpt-5.6-terra-2026-07-09"))
        self.assertIsNone(usage.rate_for("my-azure-deployment"))
        entry = usage.make_entry(
            stage="planning", provider="azure_openai", model="my-azure-deployment",
            input_tokens=10, output_tokens=10,
        )
        self.assertIsNone(entry["cost_usd"])
        summary = usage.summarize([{**entry, "phase": "first_draft"}])
        self.assertEqual(summary["first_draft"]["unpriced_calls"], 1)
        self.assertEqual(summary["unpriced_models"], ["my-azure-deployment"])

    def test_pricing_overrides_are_validated(self):
        parsed, error = usage.parse_pricing_overrides(
            '{"my-azure-deployment": {"input": 2.5, "output": 10}}'
        )
        self.assertIsNone(error)
        self.assertEqual(parsed["my-azure-deployment"]["output"], 10.0)
        for raw in ("not json", "[]", '{"m": {"input": 1}}', '{"m": {"input": -1, "output": 1}}'):
            parsed, error = usage.parse_pricing_overrides(raw)
            self.assertEqual(parsed, {})
            self.assertIsNotNone(error)

    def test_recording_outside_a_capture_is_a_no_op_and_never_raises(self):
        usage.record_response("planning", "openai", "gpt-5.6-luna", _response(1, 0, 1))
        with usage.capture() as calls:
            usage.record_response("planning", "openai", "gpt-5.6-luna", object())
        self.assertEqual(calls[0]["input_tokens"], 0)


class _MeteredProvider:
    """A provider that reports usage exactly like the OpenAI adapter does."""

    def __init__(self) -> None:
        self.screen_changes = None
        self.fail_revision = False

    def plan_document(self, segments, intent, template=None, *, screen_changes=None):
        self.screen_changes = screen_changes
        usage.record_response(
            "planning", "openai", "gpt-5.6-luna", _response(10_000, 0, 2_000, "gpt-5.6-luna")
        )
        evidence = tuple(
            TranscriptEvidence(index, item.start, item.end, item.text, item.speaker)
            for index, item in enumerate(segments)
        )
        return DocumentPlan(
            title="Guide",
            summary="Plan.",
            intent=intent,
            sections=(
                PlannedSection("install", "Install", "Install it.", ("Run it.",), (0,)),
                PlannedSection("verify", "Verify", "Verify it.", ("Check it.",), (1,)),
            ),
            screenshot_markers=(
                ScreenshotMarker(
                    "install-frame", "install", 2.0, 0.0, 5.0,
                    "Installation state.", evidence[:1], "Show the install.",
                ),
            ),
        )

    def author_document(self, segments, plan, approved_marker_ids=(), user_feedback="", *,
                        review_context=None, existing_document=None, progress=None):
        usage.record_response("authoring", "openai", "gpt-5.6-terra", _response(30_000, 5_000, 8_000))
        approved = {r.marker_id for r in review_context.marker_reviews if r.approved}
        return AuthoredDocument(
            title="Guide",
            summary="Done.",
            sections=tuple(
                AuthoredSection(
                    section.section_id,
                    section.title,
                    "Prose.",
                    tuple(
                        m.marker_id for m in plan.screenshot_markers
                        if m.section_id == section.section_id and m.marker_id in approved
                    ),
                )
                for section in plan.sections
            ),
        )

    def revise_document(self, document, instruction, segments=None, plan=None, *, progress=None):
        usage.record_response("revision", "openai", "gpt-5.6-terra", _response(40_000, 0, 4_000))
        if self.fail_revision:
            raise ValueError("The model refused the change.")
        return document


class CostLedgerJobTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_root = Path(__file__).resolve().parents[1] / ".test-tmp-usage"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary_directory = tempfile.TemporaryDirectory(dir=temporary_root)
        root = Path(self.temporary_directory.name)
        self.settings = SimpleNamespace(
            data_dir=root,
            projects_dir=root / "projects",
            db_path=root / "app.sqlite3",
            llm_provider="openai",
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
        self.provider = _MeteredProvider()

    def tearDown(self) -> None:
        for item in reversed(self.patches):
            item.stop()
        self.temporary_directory.cleanup()

    @staticmethod
    def _frame(_video, _timestamp, output_path):
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(_JPEG)
        return output

    def _upload(self) -> dict:
        transcript = {
            "segments": [
                {"start": 0, "end": 4, "text": "Install the package.", "speaker": "Op"},
                {"start": 5, "end": 9, "text": "Verify the package.", "speaker": "Op"},
            ]
        }
        response = self.client.post(
            "/projects",
            data={"purpose": "Install and verify."},
            files={
                "video": ("session.mp4", b"video", "video/mp4"),
                "transcript": ("t.json", json.dumps(transcript).encode(), "application/json"),
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _scan(self, *_args, **_kwargs):
        diagnostics = VisualCoverageDiagnostics(
            ffmpeg_path="ffmpeg", duration_seconds=12.0, sample_interval_seconds=2.0,
            scene_threshold=0.035, minimum_spacing_seconds=0.0, raw_change_count=1,
            spaced_change_count=1, returned_change_count=1, elapsed_seconds=0.1,
            stderr_tail="",
        )
        return VisualCoverageResult(
            changes=(VisualChange(1.0, 0.4, 2.0),), diagnostics=diagnostics
        )

    def test_first_draft_and_changes_are_costed_separately(self):
        project = self._upload()
        with patch("app.main.get_llm_provider", return_value=self.provider), patch(
            "app.main.extract_frame", side_effect=self._frame
        ), patch("app.main.detect_visual_changes", side_effect=self._scan):
            main._plan_project_job(project["id"])
            planned = self.client.get(f"/projects/{project['id']}").json()
            self.assertEqual(planned["status"], "plan_review", planned["error"])

            # The planner received the text-only screen timeline.
            self.assertEqual(
                self.provider.screen_changes, [{"settled_at": 2.0, "change": "major"}]
            )
            screens = next(
                s for s in planned["analysis_trace"]["stages"] if s["id"] == "screens"
            )
            self.assertEqual(screens["status"], "complete")
            first = planned["candidates"][0]
            self.assertEqual(first["decision_trace"]["origin"], "planner")

            reviewed = self.client.patch(
                f"/projects/{project['id']}/candidates",
                json={
                    "candidates": [
                        {
                            "id": item["id"],
                            "section_id": item["section_id"],
                            "timestamp": item["timestamp"],
                            "heading": item["heading"],
                            "body": item["body"],
                            "feedback": "",
                            "status": "approved",
                        }
                        for item in planned["candidates"]
                    ]
                },
            )
            self.assertEqual(reviewed.status_code, 200, reviewed.text)
            drafted = main.create_draft(project["id"])
            self.assertEqual(drafted.status, "draft_review", drafted.error)

            main._revise_project_job(project["id"], "Shorten the intro.")
            self.provider.fail_revision = True
            main._revise_project_job(project["id"], "Add a glossary.")

        final = self.client.get(f"/projects/{project['id']}").json()
        cost = final["cost"]
        self.assertTrue(cost["tracked"])

        # Plan (luna 10k in / 2k out) + draft (terra 25k + 5k cached in / 8k out).
        self.assertEqual(cost["first_draft"]["calls"], 2)
        self.assertAlmostEqual(cost["first_draft"]["cost_usd"], 0.0044 + 0.147, places=6)
        # Two revision calls (terra 40k in / 4k out); the failed one still cost money.
        self.assertEqual(cost["changes"]["calls"], 2)
        self.assertEqual(cost["changes"]["revisions"], 1)
        self.assertAlmostEqual(cost["changes"]["cost_usd"], 2 * 0.128, places=6)
        self.assertAlmostEqual(
            cost["total"]["cost_usd"],
            cost["first_draft"]["cost_usd"] + cost["changes"]["cost_usd"],
            places=6,
        )

        history = {entry["id"]: entry for entry in final["revision_history"]}
        entries = cost["entries"]
        authoring = next(e for e in entries if e["stage"] == "authoring")
        self.assertEqual(history[authoring["revision_id"]]["kind"], "ai_draft")
        revisions = [e for e in entries if e["stage"] == "revision"]
        self.assertEqual(history[revisions[0]["revision_id"]]["instruction"], "Shorten the intro.")
        self.assertFalse(revisions[1]["succeeded"])
        self.assertIsNone(revisions[1]["revision_id"])
        self.assertEqual(revisions[1]["instruction"], "Add a glossary.")

    def test_replanning_after_a_draft_counts_as_a_change(self):
        project = self._upload()
        db.update_project(
            project["id"],
            revision_history_json=db.dump_json([{"id": "x", "kind": "ai_draft"}]),
        )
        with patch("app.main.get_llm_provider", return_value=self.provider), patch(
            "app.main.extract_frame", side_effect=self._frame
        ), patch("app.main.detect_visual_changes", side_effect=self._scan):
            main._plan_project_job(project["id"])
        cost = self.client.get(f"/projects/{project['id']}").json()["cost"]
        self.assertEqual(cost["first_draft"]["calls"], 0)
        self.assertEqual(cost["changes"]["calls"], 1)

    def test_a_failed_screen_scan_falls_back_to_transcript_only_planning(self):
        project = self._upload()
        with patch("app.main.get_llm_provider", return_value=self.provider), patch(
            "app.main.extract_frame", side_effect=self._frame
        ), patch("app.main.detect_visual_changes", side_effect=RuntimeError("no ffmpeg")):
            main._plan_project_job(project["id"])
        planned = self.client.get(f"/projects/{project['id']}").json()
        self.assertEqual(planned["status"], "plan_review", planned["error"])
        self.assertIsNone(self.provider.screen_changes)
        screens = next(s for s in planned["analysis_trace"]["stages"] if s["id"] == "screens")
        self.assertIn("unavailable", screens["summary"])

    def test_jobs_without_a_ledger_report_untracked(self):
        project = self._upload()
        cost = self.client.get(f"/projects/{project['id']}").json()["cost"]
        self.assertFalse(cost["tracked"])
        self.assertEqual(cost["total"]["cost_usd"], 0)


if __name__ == "__main__":
    unittest.main()
