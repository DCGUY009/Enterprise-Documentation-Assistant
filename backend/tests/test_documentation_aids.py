from __future__ import annotations

import base64
import json
import shutil
import subprocess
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
    DocumentPlan,
    PlannedSection,
    ScreenshotMarker,
    TranscriptEvidence,
    TranscriptSegment,
)
from app.executables import find_ffmpeg
from app.frame_crop import CropRegion, region_from_frames
from app.glossary import apply_corrections, parse_glossary, prompt_lines
from app.transcription import plan_silence_chunks, transcribe_recording
from app.visual_coverage import VisualChange, VisualCoverageDiagnostics, VisualCoverageResult

_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAgAAAQABAAD//gAPTGF2YzYzLjEuMTAwAP/bAEMACAQEBAQE"
    "BQUFBQUFBgYGBgYGBgYGBgYGBgcHBwgICAcHBwYGBwcICAgICQkJCAgICAkJCgoK"
    "DAwLCw4ODhERFP/EAEwAAQEAAAAAAAAAAAAAAAAAAAAHAQEBAAAAAAAAAAAAAAAAA"
    "AAFBxABAAAAAAAAAAAAAAAAAAAAABEBAAAAAAAAAAAAAAAAAAAAAP/AABEIABAAEAM"
    "BIgACEQADEQD/2gAMAwEAAhEDEQA/AI4Av4p//9k="
)


def _meeting_frame(width=64, height=36, *, slide=200, avatar=180):
    """Shared screen x<44, y 4..30; dark gutter; avatar strip at x 50..58."""

    pixels = bytearray(width * height)
    for y in range(height):
        for x in range(width):
            if x < 44 and 4 <= y < 30:
                pixels[y * width + x] = slide
            elif 50 <= x < 58 and y % 8 in (2, 3, 4):
                pixels[y * width + x] = avatar
            else:
                pixels[y * width + x] = 12
    return bytes(pixels)


class CropDetectionTests(unittest.TestCase):
    def test_finds_the_shared_screen_and_drops_the_participant_strip(self):
        frames = [_meeting_frame(slide=150 + i) for i in range(12)]
        region = region_from_frames(frames, 64, 36, frame_width=1920, frame_height=1080)
        self.assertIsNotNone(region)
        self.assertEqual(region.x, 0)
        self.assertEqual(region.width, 1320)  # 44/64 of 1920
        self.assertEqual(region.y, 120)  # 4/36 of 1080
        self.assertEqual(region.height, 780)
        self.assertEqual(region.ffmpeg_filter(), "crop=1320:780:0:120")

    def test_full_frame_screen_recordings_are_not_cropped(self):
        frames = [bytes([200]) * (64 * 36)] * 12
        self.assertIsNone(region_from_frames(frames, 64, 36, frame_width=1920, frame_height=1080))

    def test_stored_regions_are_validated(self):
        self.assertIsNone(CropRegion.from_dict({"x": 0, "y": 0, "width": 4000, "height": 10,
                                                "frame_width": 1920, "frame_height": 1080}))
        self.assertIsNone(CropRegion.from_dict("nope"))


class GlossaryTests(unittest.TestCase):
    def test_parses_terms_and_corrections(self):
        entries = parse_glossary(
            "# product names\nCipherTrust Manager\nN8 N, N 8 N -> n8n\nCRDP => CipherTrust RESTful Data Protection\n\nn8n"
        )
        self.assertEqual([e.term for e in entries], [
            "CipherTrust Manager", "n8n", "CipherTrust RESTful Data Protection",
        ])
        self.assertEqual(entries[1].heard_as, ("N8 N", "N 8 N"))
        self.assertEqual(
            prompt_lines(entries)[1], "n8n (may be transcribed as: N8 N, N 8 N)"
        )

    def test_corrections_are_whole_word_and_case_insensitive(self):
        segments = [
            TranscriptSegment(0, 2, "We built it in N8  N with crdp."),
            TranscriptSegment(2, 4, "The CRDPX module is unrelated."),
        ]
        fixed = apply_corrections(segments, parse_glossary("N8 N -> n8n\ncrdp -> CRDP"))
        self.assertEqual(fixed[0].text, "We built it in n8n with CRDP.")
        self.assertIs(fixed[1], segments[1])


class TranscriptionTests(unittest.TestCase):
    def test_silence_chunks_stay_between_six_and_thirty_seconds(self):
        windows = plan_silence_chunks([3.0, 9.0, 16.0, 70.0, 75.0], 90.0)
        self.assertEqual(windows[0], (0.0, 16.0))  # skips the 3 s pause, cuts after target
        for start, end in windows:
            self.assertLessEqual(end - start, 30.0 + 1e-9)
        self.assertEqual(windows[-1][1], 90.0)

    @unittest.skipUnless(find_ffmpeg(shutil.which("ffmpeg")), "ffmpeg is required")
    def test_timestamped_transcription_writes_vtt_and_records_minutes(self):
        ffmpeg = find_ffmpeg(shutil.which("ffmpeg"))
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                 "-f", "lavfi", "-i", "color=black:s=64x36:d=3", "-shortest", str(video)],
                check=True,
            )
            seen = []

            class Transcriptions:
                def create(self, **kwargs):
                    seen.append(kwargs)
                    return SimpleNamespace(segments=[
                        SimpleNamespace(start=0.0, end=1.2, text=" Open the dashboard. "),
                        SimpleNamespace(start=1.2, end=2.9, text="Click Save."),
                    ])

            client = SimpleNamespace(audio=SimpleNamespace(transcriptions=Transcriptions()))
            out = Path(tmp) / "transcript.vtt"
            with usage.capture() as calls:
                segments = transcribe_recording(video, out, client=client, model="whisper-1")
            self.assertEqual(seen[0]["response_format"], "verbose_json")
            self.assertEqual(seen[0]["timestamp_granularities"], ["segment"])
            self.assertEqual([s.text for s in segments], ["Open the dashboard.", "Click Save."])
            self.assertIn("00:00:01.200 --> 00:00:02.900", out.read_text(encoding="utf-8"))
            self.assertEqual(calls[0]["stage"], "transcription")
            self.assertAlmostEqual(calls[0]["cost_usd"], 0.006 * calls[0]["audio_seconds"] / 60, places=5)


class EstimateTests(unittest.TestCase):
    def setUp(self):
        self.segments = [TranscriptSegment(i * 4, i * 4 + 4, "word " * 12) for i in range(300)]

    def test_estimates_each_step_and_prices_first_draft(self):
        estimate = estimates.estimate_job(
            provider="openai",
            models={"planning": "gpt-5.6-luna", "authoring": "gpt-5.6-terra",
                    "vision": "gpt-5.6-luna", "transcription": "whisper-1"},
            segments=self.segments, duration_seconds=1200, needs_transcription=False,
            vision_triage=True,
        )
        steps = estimate["steps"]
        self.assertGreater(steps["planning"]["input_tokens"], 5000)
        self.assertEqual(steps["authoring"]["output_tokens"], 9000)
        self.assertAlmostEqual(
            estimate["first_draft_usd"],
            steps["planning"]["cost_usd"] + steps["vision_triage"]["cost_usd"] + steps["authoring"]["cost_usd"],
            places=6,
        )
        self.assertIn("default", estimate["basis"])

    def test_output_sizes_calibrate_from_recorded_calls(self):
        history = [{"stage": "revision", "output_tokens": 1000, "succeeded": True},
                   {"stage": "revision", "output_tokens": 3000, "succeeded": True},
                   {"stage": "revision", "output_tokens": 99999, "succeeded": False}]
        estimate = estimates.estimate_job(
            provider="openai", models={"planning": "gpt-5.6-luna", "authoring": "gpt-5.6-terra"},
            segments=self.segments, duration_seconds=None, needs_transcription=False,
            vision_triage=False, history=history,
        )
        self.assertEqual(estimate["steps"]["revision"]["output_tokens"], 2000)
        self.assertIn("calibrated from 2", estimate["basis"])

    def test_transcription_is_priced_per_minute(self):
        estimate = estimates.estimate_job(
            provider="openai", models={"planning": "gpt-5.6-luna", "authoring": "gpt-5.6-terra",
                                       "transcription": "whisper-1"},
            segments=None, duration_seconds=3000, needs_transcription=True, vision_triage=False,
        )
        self.assertAlmostEqual(estimate["steps"]["transcription"]["cost_usd"], 0.3)
        self.assertGreater(estimate["steps"]["planning"]["input_tokens"], 20000)

    def test_budget_message(self):
        self.assertIsNone(estimates.budget_message(budget_usd=None, spent_usd=5, next_cost_usd=1, action="x"))
        self.assertIsNone(estimates.budget_message(budget_usd=1.0, spent_usd=0.5, next_cost_usd=0.4, action="x"))
        self.assertIn("$1.00 AI budget", estimates.budget_message(
            budget_usd=1.0, spent_usd=0.8, next_cost_usd=0.4, action="apply this change"))


class _AidsProvider:
    supports_frame_triage = True

    def __init__(self):
        self.plan_segments = None
        self.intent = None
        self.revisions = 0

    def plan_document(self, segments, intent, template=None, *, screen_changes=None):
        self.plan_segments, self.intent = list(segments), intent
        evidence = tuple(TranscriptEvidence(i, s.start, s.end, s.text) for i, s in enumerate(segments))
        return DocumentPlan(
            title="Guide", summary="Plan.", intent=intent,
            sections=(PlannedSection("demo", "Demo", "Show it.", ("Point.",), (0, 1)),),
            screenshot_markers=(
                ScreenshotMarker("slide", "demo", 2.0, 0.0, 4.0, "Slide.", evidence[:1], "Show the slide."),
                ScreenshotMarker("grid", "demo", 6.0, 4.0, 8.0, "Grid.", evidence[1:], "Show the result."),
            ),
        )

    def triage_frames(self, frames):
        usage.record_response("vision_triage", "openai", "gpt-5.6-luna", SimpleNamespace(
            usage=SimpleNamespace(input_tokens=400, output_tokens=80,
                                  input_tokens_details=None, output_tokens_details=None)))
        return [
            {"verdict": "content", "noise_kind": "none", "shows": "Slide: n8n architecture"},
            {"verdict": "noise", "noise_kind": "meeting_video", "shows": "Participant gallery"},
        ][: len(frames)]

    def author_document(self, segments, plan, approved_marker_ids=(), user_feedback="", *,
                        review_context=None, existing_document=None, progress=None):
        return AuthoredDocument("Guide", "Done.", (AuthoredSection("demo", "Demo", "Prose.", ()),))

    def revise_document(self, document, instruction, segments=None, plan=None, *, progress=None):
        self.revisions += 1
        return document


class DocumentationAidsApiTests(unittest.TestCase):
    def setUp(self):
        root_parent = Path(__file__).resolve().parents[1] / ".test-tmp-aids"
        root_parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=root_parent)
        root = Path(self.tmp.name)
        self.settings = SimpleNamespace(
            data_dir=root, projects_dir=root / "projects", db_path=root / "app.sqlite3",
            llm_provider="openai", openai_api_key="", auto_crop_enabled=True,
            openai_planning_model="gpt-5.6-luna", openai_authoring_model="gpt-5.6-terra",
            openai_vision_model="gpt-5.6-luna", openai_transcription_model="whisper-1",
        )
        self.settings.projects_dir.mkdir(parents=True)
        self.patches = [patch("app.db.get_settings", return_value=self.settings),
                        patch("app.main.settings", self.settings)]
        for item in self.patches:
            item.start()
        db.init_db()
        self.client = TestClient(main.app)
        self.provider = _AidsProvider()
        self.crop = CropRegion(0, 120, 1320, 780, 1920, 1080)
        self.frames: list[dict] = []

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.tmp.cleanup()

    def _frame(self, _video, timestamp, output_path, **kwargs):
        self.frames.append({"t": timestamp, **kwargs})
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(_JPEG)
        return Path(output_path)

    def _scan(self, *_args, **kwargs):
        self.scan_kwargs = kwargs
        diagnostics = VisualCoverageDiagnostics("ffmpeg", 12.0, 2.0, 0.035, 0.0, 2, 2, 2, 0.1, "")
        return VisualCoverageResult((VisualChange(1.0, 0.4, 2.0), VisualChange(5.0, 0.3, 6.0)), diagnostics)

    def _upload(self, **data):
        transcript = {"segments": [
            {"start": 0, "end": 4, "text": "This slide shows the N8 N architecture."},
            {"start": 4, "end": 8, "text": "And here is the result."},
        ]}
        response = self.client.post(
            "/projects",
            data={"purpose": "Document the demo.", **data},
            files={"video": ("s.mp4", b"video", "video/mp4"),
                   "transcript": ("t.json", json.dumps(transcript).encode(), "application/json")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _plan(self, project_id):
        with patch("app.main.get_llm_provider", return_value=self.provider), \
                patch("app.main.extract_frame", side_effect=self._frame), \
                patch("app.main.detect_visual_changes", side_effect=self._scan), \
                patch("app.main.detect_content_region", return_value=self.crop):
            main._plan_project_job(project_id)
        return self.client.get(f"/projects/{project_id}").json()

    def test_planning_crops_corrects_glossary_checks_screenshots_and_exposes_screens(self):
        project = self._upload(glossary="N8 N -> n8n", vision_triage="true", budget_usd="5")
        self.assertEqual(project["budget_usd"], 5.0)
        planned = self._plan(project["id"])
        self.assertEqual(planned["status"], "plan_review", planned["error"])

        # Glossary: transcript corrected before the model, spelling passed as a rule.
        self.assertIn("n8n architecture", self.provider.plan_segments[0].text)
        self.assertEqual(self.provider.intent.glossary, ("n8n (may be transcribed as: N8 N)",))
        # Crop: scene detection and every frame use the shared-screen region.
        self.assertEqual(self.scan_kwargs["crop"], self.crop)
        self.assertTrue(all(frame.get("crop") == self.crop for frame in self.frames))
        self.assertEqual(planned["crop"], {"available": True, "enabled": True, "region": self.crop.as_dict()})
        # Screen navigation for prev/next buttons.
        self.assertEqual([item["t"] for item in planned["screen_changes"]], [2.0, 6.0])
        # Screenshot check: noise flagged with halved confidence, content brief enriched.
        by_id = {c["id"].split(":")[-1]: c for c in planned["candidates"]}
        self.assertEqual(by_id["grid"]["decision_trace"]["triage"]["verdict"], "noise")
        self.assertLess(by_id["grid"]["confidence"], by_id["slide"]["confidence"])
        self.assertTrue(by_id["slide"]["body"].startswith("Frame shows: Slide: n8n architecture."))
        stages = {s["id"]: s for s in planned["analysis_trace"]["stages"]}
        self.assertIn("1 look like meeting video", stages["vision"]["summary"])
        self.assertTrue(any(e["stage"] == "vision_triage" for e in planned["cost"]["entries"]))

    def test_crop_toggle_recaptures_frames_without_the_crop(self):
        project = self._upload()
        self._plan(project["id"])
        self.frames.clear()
        with patch("app.main.extract_frame", side_effect=self._frame):
            response = self.client.patch(f"/projects/{project['id']}", json={"crop_enabled": False})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertFalse(response.json()["crop"]["enabled"])
        self.assertEqual(len(self.frames), 2)
        self.assertTrue(all("crop" not in frame for frame in self.frames))

    def test_settings_patch_and_budget_enforcement(self):
        project = self._upload()
        updated = self.client.patch(
            f"/projects/{project['id']}", json={"glossary": "CipherTrust", "budget_usd": 0.0001}
        ).json()
        self.assertEqual(updated["glossary"], "CipherTrust")
        refused = self.client.post(f"/projects/{project['id']}/analyze")
        self.assertEqual(refused.status_code, 409)
        self.assertIn("AI budget", refused.json()["detail"])
        cleared = self.client.patch(f"/projects/{project['id']}", json={"budget_usd": 0}).json()
        self.assertIsNone(cleared["budget_usd"])

    def test_estimates_before_and_after_upload(self):
        transcript = b"WEBVTT\n\n00:00:00.000 --> 00:00:04.000\nOpen the console.\n"
        before = self.client.post(
            "/estimate", files={"transcript": ("t.vtt", transcript, "text/vtt")},
            data={"duration_seconds": "600"},
        )
        self.assertEqual(before.status_code, 200, before.text)
        self.assertIn("planning", before.json()["steps"])
        self.assertNotIn("transcription", before.json()["steps"])
        project = self._upload(budget_usd="2")
        after = self.client.get(f"/projects/{project['id']}/estimate").json()
        self.assertEqual(after["budget_usd"], 2.0)
        self.assertEqual(after["spent_usd"], 0)

    def test_upload_without_transcript_needs_transcription_configured(self):
        response = self.client.post(
            "/projects", data={"purpose": "x"}, files={"video": ("s.mp4", b"v", "video/mp4")}
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn("transcript", response.json()["detail"])

    def test_upload_without_transcript_is_transcribed_when_planning(self):
        self.settings.openai_api_key = "test-key"
        response = self.client.post(
            "/projects", data={"purpose": "Document."}, files={"video": ("s.mp4", b"v", "video/mp4")}
        )
        self.assertEqual(response.status_code, 200, response.text)
        project = response.json()

        def fake_transcribe(video, target, *, client, model, progress=None, provider="openai"):
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            Path(target).write_text(
                "WEBVTT\n\n00:00:00.000 --> 00:00:04.000\nThis slide shows the plan.\n\n"
                "00:00:04.000 --> 00:00:08.000\nAnd here is the result.\n",
                encoding="utf-8",
            )
            usage.record_audio("transcription", "openai", model, 600)
            return []

        with patch("app.main.transcription.transcribe_recording", side_effect=fake_transcribe), \
                patch("app.main._transcription_client", return_value=object()):
            planned = self._plan(project["id"])
        self.assertEqual(planned["status"], "plan_review", planned["error"])
        self.assertEqual(planned["transcript_filename"], "transcript.vtt")
        transcription = next(e for e in planned["cost"]["entries"] if e["stage"] == "transcription")
        self.assertAlmostEqual(transcription["cost_usd"], 0.06)
        self.assertEqual(transcription["phase"], "first_draft")


if __name__ == "__main__":
    unittest.main()
