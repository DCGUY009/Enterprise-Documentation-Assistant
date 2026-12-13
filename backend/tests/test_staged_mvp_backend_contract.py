from __future__ import annotations

import base64
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import db, main
from app.document_generator import build_draft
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
from app.llm.providers import _authoring_input
from app.models import DraftUpdateRequest


_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAgAAAQABAAD//gAPTGF2YzYzLjEuMTAwAP/bAEMACAQEBAQE"
    "BQUFBQUFBgYGBgYGBgYGBgYGBgcHBwgICAcHBwYGBwcICAgICQkJCAgICAkJCgoK"
    "DAwLCw4ODhERFP/EAEwAAQEAAAAAAAAAAAAAAAAAAAAHAQEBAAAAAAAAAAAAAAAAA"
    "AAFBxABAAAAAAAAAAAAAAAAAAAAABEBAAAAAAAAAAAAAAAAAAAAAP/AABEIABAAEAM"
    "BIgACEQADEQD/2gAMAwEAAhEDEQA/AI4Av4p//9k="
)


class _StagedProvider:
    def __init__(self) -> None:
        self.plan_calls: list[tuple[list, DocumentIntent, str | None]] = []
        self.author_calls: list[tuple[list, DocumentPlan, object, object]] = []
        self.revision_calls: list[tuple[AuthoredDocument, str]] = []
        self.visual_review_calls = 0

    def plan_document(self, segments, intent, template=None):
        self.plan_calls.append((list(segments), intent, template))
        evidence = tuple(
            TranscriptEvidence(index, item.start, item.end, item.text, item.speaker)
            for index, item in enumerate(segments)
        )
        return DocumentPlan(
            title="Install and verify the tool",
            summary="A reviewed installation and verification plan.",
            intent=intent,
            sections=(
                PlannedSection(
                    "install",
                    "Install",
                    "Document the installation attempt.",
                    ("Run the installation command.",),
                    (0,),
                ),
                PlannedSection(
                    "verify",
                    "Verify",
                    "Document the verification result.",
                    ("Run the verification command.",),
                    (1,),
                ),
            ),
            screenshot_markers=(
                ScreenshotMarker(
                    "install-frame",
                    "install",
                    2.0,
                    0.0,
                    5.0,
                    "The installation state may help the reader.",
                    evidence[:1],
                    "Show the installation state after the command.",
                ),
                ScreenshotMarker(
                    "verify-frame",
                    "verify",
                    7.0,
                    5.0,
                    10.0,
                    "The verification result may help the reader.",
                    evidence[1:],
                    "Show the final verification result.",
                ),
            ),
            safe_reasoning_summary="Mapped transcript evidence into two sections.",
        )

    def review_frames(self, *_args, **_kwargs):
        self.visual_review_calls += 1
        raise AssertionError("The staged planning job must not call vision review.")

    def author_document(
        self,
        segments,
        plan,
        approved_marker_ids=(),
        user_feedback="",
        *,
        review_context=None,
        existing_document=None,
        progress=None,
    ):
        self.author_calls.append(
            (list(segments), plan, review_context, existing_document)
        )
        approved = {
            review.marker_id
            for review in review_context.marker_reviews
            if review.approved
        }
        return AuthoredDocument(
            title="Install and verify the tool",
            summary="A concise, reusable guide.",
            sections=tuple(
                AuthoredSection(
                    section.section_id,
                    section.title,
                    (
                        "Run the installation command and record its result."
                        if section.section_id == "install"
                        else "Run the verification command and confirm success."
                    ),
                    tuple(
                        marker.marker_id
                        for marker in plan.screenshot_markers
                        if marker.section_id == section.section_id
                        and marker.marker_id in approved
                    ),
                )
                for section in plan.sections
            ),
            safe_reasoning_summary="Authored the reviewed outline.",
            include_transcript_appendix=False,
        )

    def revise_document(self, document, instruction, segments=None, plan=None, *, progress=None):
        self.revision_calls.append((document, instruction))
        sections = list(document.sections)
        sections[0] = AuthoredSection(
            sections[0].section_id,
            sections[0].heading,
            f"{sections[0].prose}\n\nHuman-requested clarification.",
            sections[0].marker_ids,
        )
        return AuthoredDocument(
            title=document.title,
            summary=document.summary,
            sections=tuple(sections),
            include_transcript_appendix=False,
        )


class StagedMvpBackendContractTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_root = Path(__file__).resolve().parents[1] / ".test-tmp-staged-contract"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary_directory = tempfile.TemporaryDirectory(dir=temporary_root)
        root = Path(self.temporary_directory.name)
        self.settings = SimpleNamespace(
            data_dir=root,
            projects_dir=root / "projects",
            db_path=root / "app.sqlite3",
        )
        self.settings.projects_dir.mkdir(parents=True)
        self.db_settings_patch = patch("app.db.get_settings", return_value=self.settings)
        self.main_settings_patch = patch("app.main.settings", self.settings)
        self.db_settings_patch.start()
        self.main_settings_patch.start()
        db.init_db()
        self.client = TestClient(main.app)
        self.provider = _StagedProvider()

    def tearDown(self) -> None:
        self.main_settings_patch.stop()
        self.db_settings_patch.stop()
        self.temporary_directory.cleanup()

    def _upload(self) -> dict:
        transcript = {
            "segments": [
                {
                    "start": 0,
                    "end": 4,
                    "text": "RAW_TRANSCRIPT_SENTINEL install the package.",
                    "speaker": "Operator",
                },
                {
                    "start": 5,
                    "end": 9,
                    "text": "RAW_TRANSCRIPT_SENTINEL verify the package.",
                    "speaker": "Operator",
                },
            ]
        }
        response = self.client.post(
            "/projects",
            data={
                "template": "troubleshooting",
                "name": "Windows tool rollout",
                "purpose": "Create a repeatable guide that retains failed attempts.",
                "audience": "Windows administrators",
                "additional_instructions": "Keep exact commands in the prose.",
            },
            files={
                "video": ("session.mp4", b"not-a-real-video", "video/mp4"),
                "transcript": (
                    "session.json",
                    json.dumps(transcript).encode("utf-8"),
                    "application/json",
                ),
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    @staticmethod
    def _extract_frame(_video, _timestamp, output_path):
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(_JPEG)
        return output

    def _plan(self, project_id: str):
        with patch("app.main.get_llm_provider", return_value=self.provider), patch(
            "app.main.extract_frame", side_effect=self._extract_frame
        ) as extract:
            main._plan_project_job(project_id)
        return extract

    def _review(self, project: dict) -> dict:
        candidates = project["candidates"]
        response = self.client.patch(
            f"/projects/{project['id']}/candidates",
            json={
                "candidates": [
                    {
                        "id": candidates[0]["id"],
                        "section_id": candidates[0]["section_id"],
                        "timestamp": candidates[0]["timestamp"],
                        "heading": candidates[0]["heading"],
                        "body": "Place this image after the installation result.",
                        "feedback": "Crop attention to the command result.",
                        "status": "approved_with_changes",
                    },
                    {
                        "id": candidates[1]["id"],
                        "section_id": candidates[1]["section_id"],
                        "timestamp": candidates[1]["timestamp"],
                        "heading": candidates[1]["heading"],
                        "body": candidates[1]["body"],
                        "feedback": "The final prose is sufficient without this image.",
                        "status": "removed",
                    },
                ]
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_full_staged_flow_preserves_metadata_feedback_edits_and_clean_export(self):
        uploaded = self._upload()
        self.assertEqual(uploaded["status"], "uploaded")
        self.assertEqual(uploaded["name"], "Windows tool rollout")
        self.assertEqual(uploaded["audience"], "Windows administrators")
        self.assertTrue(uploaded["created_at"])
        self.assertTrue(uploaded["updated_at"])

        jobs = self.client.get("/projects")
        self.assertEqual(jobs.status_code, 200)
        self.assertEqual([item["id"] for item in jobs.json()], [uploaded["id"]])
        self.assertEqual(jobs.json()[0]["purpose"], uploaded["purpose"])
        self.assertEqual(jobs.json()[0]["created_at"], uploaded["created_at"])

        extract = self._plan(uploaded["id"])
        planned = self.client.get(f"/projects/{uploaded['id']}").json()
        self.assertEqual(planned["status"], "plan_review")
        self.assertEqual(len(planned["document_plan"]["screenshot_markers"]), 2)
        self.assertEqual(len(planned["candidates"]), 2)
        self.assertEqual(extract.call_count, 2)
        self.assertEqual(self.provider.visual_review_calls, 0)
        self.assertEqual(len(self.provider.plan_calls), 1)
        plan_segments, plan_intent, _template = self.provider.plan_calls[0]
        self.assertEqual(len(plan_segments), 2)
        self.assertEqual(plan_intent.purpose, uploaded["purpose"])
        self.assertTrue(all(item["screenshot_url"] for item in planned["candidates"]))

        with self.assertRaises(HTTPException) as unresolved:
            main.create_draft(uploaded["id"])
        self.assertEqual(unresolved.exception.status_code, 409)

        reviewed = self._review(planned)
        self.assertEqual(reviewed["candidates"][0]["feedback"], "Crop attention to the command result.")
        self.assertEqual(reviewed["candidates"][0]["status"], "approved_with_changes")
        self.assertEqual(reviewed["candidates"][1]["status"], "removed")

        with patch("app.main.get_llm_provider", return_value=self.provider):
            authored = main.create_draft(uploaded["id"])
        self.assertEqual(authored.status, "draft_review")
        self.assertEqual(len(self.provider.author_calls), 1)
        review_context = self.provider.author_calls[0][2]
        self.assertEqual(
            [(item.approved, item.feedback) for item in review_context.marker_reviews],
            [
                (True, "Crop attention to the command result."),
                (False, "The final prose is sufficient without this image."),
            ],
        )
        authored_payload = authored.model_dump(mode="json")
        self.assertEqual(len(authored_payload["draft"]["sections"][0]["screenshots"]), 1)
        self.assertEqual(authored_payload["draft"]["complete_transcript"], [])
        self.assertEqual(authored_payload["draft"]["transcript_segment_count"], 0)

        draft = authored_payload["draft"]
        draft["sections"][0]["content"] += "\n\nSaved human edit."
        save = self.client.patch(
            f"/projects/{uploaded['id']}/draft",
            json={
                "title": draft["title"],
                "summary": draft["summary"],
                "sections": [
                    {
                        "section_id": section["section_id"],
                        "heading": section["heading"],
                        "content": section["content"],
                        "marker_ids": section["marker_ids"],
                    }
                    for section in draft["sections"]
                ],
            },
        )
        self.assertEqual(save.status_code, 200, save.text)
        self.assertIn("Saved human edit.", save.json()["draft"]["sections"][0]["content"])

        with patch("app.main.get_llm_provider", return_value=self.provider):
            revise = self.client.post(
                f"/projects/{uploaded['id']}/draft/revise",
                json={"instruction": "Clarify only the installation section."},
            )
        self.assertEqual(revise.status_code, 200, revise.text)
        revised = self.client.get(f"/projects/{uploaded['id']}").json()
        self.assertEqual(revised["status"], "draft_review")
        self.assertIn(
            "Human-requested clarification.",
            revised["draft"]["sections"][0]["content"],
        )
        self.assertGreaterEqual(len(revised["revision_history"]), 3)

        def convert(docx_path, _output_dir):
            pdf_path = Path(docx_path).with_suffix(".pdf")
            pdf_path.write_bytes(b"%PDF-1.7\n")
            return pdf_path

        with patch("app.main.convert_docx_to_pdf", side_effect=convert):
            exported = self.client.post(f"/projects/{uploaded['id']}/export")
        self.assertEqual(exported.status_code, 200, exported.text)
        self.assertEqual(exported.json()["status"], "complete")
        self.assertTrue(exported.json()["docx_ready"])
        self.assertTrue(exported.json()["pdf_ready"])

        persisted = db.get_project(uploaded["id"])
        with zipfile.ZipFile(persisted["docx_path"]) as archive:
            xml = archive.read("word/document.xml").decode("utf-8")
            self.assertNotIn("RAW_TRANSCRIPT_SENTINEL", xml)
            self.assertNotIn("Complete timestamped transcript", xml)
            self.assertNotIn("Screenshot captured at", xml)
            self.assertIn("Human-requested clarification", xml)
            self.assertTrue(any(name.startswith("word/media/") for name in archive.namelist()))

        self.assertEqual(
            self.client.get(f"/projects/{uploaded['id']}/exports/docx").status_code,
            200,
        )
        self.assertEqual(
            self.client.get(f"/projects/{uploaded['id']}/exports/pdf").status_code,
            200,
        )

    def test_export_rejects_a_fresh_upload_without_an_authored_draft(self):
        uploaded = self._upload()
        with self.assertRaises(HTTPException) as draft_error:
            main.create_draft(uploaded["id"])
        self.assertEqual(draft_error.exception.status_code, 409)
        with patch("app.main.generate_docx") as generate, patch(
            "app.main.convert_docx_to_pdf"
        ):
            with self.assertRaises(HTTPException) as raised:
                main.export_project(uploaded["id"])
        self.assertEqual(raised.exception.status_code, 409)
        generate.assert_not_called()

    def test_same_source_filename_cannot_overwrite_the_video_upload(self):
        response = self.client.post(
            "/projects",
            data={"name": "Same source names"},
            files={
                "video": ("source.bin", b"video-bytes", "application/octet-stream"),
                "transcript": (
                    "source.bin",
                    b"00:00 - 00:02 transcript-bytes",
                    "text/plain",
                ),
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        project = db.get_project(response.json()["id"])
        video_path = Path(project["video_path"])
        transcript_path = Path(project["transcript_path"])
        self.assertNotEqual(video_path, transcript_path)
        self.assertEqual(video_path.read_bytes(), b"video-bytes")
        self.assertEqual(
            transcript_path.read_bytes(), b"00:00 - 00:02 transcript-bytes"
        )

    def test_authoring_input_keeps_segments_omitted_by_the_outline(self):
        segments = [
            TranscriptSegment(0, 2, "Planned segment."),
            TranscriptSegment(3, 5, "Segment the outline accidentally omitted."),
        ]
        plan = DocumentPlan(
            title="Coverage contract",
            summary="Every source segment remains available to authoring.",
            intent=DocumentIntent("Document the complete session."),
            sections=(
                PlannedSection(
                    "only-section",
                    "Only section",
                    "Cover the session.",
                    ("Document the planned segment.",),
                    (0,),
                ),
            ),
            screenshot_markers=(),
        )

        payload = json.loads(
            _authoring_input(
                segments,
                plan,
                (),
                {
                    "approved_marker_ids": [],
                    "marker_reviews": [],
                    "user_feedback": "",
                },
                None,
            )
        )

        self.assertEqual(
            [item["index"] for item in payload["source_evidence"]], [0, 1]
        )
        self.assertEqual(
            payload["source_evidence"][1]["text"],
            "Segment the outline accidentally omitted.",
        )

    def test_candidate_patch_rejects_a_section_outside_the_current_plan(self):
        uploaded = self._upload()
        self._plan(uploaded["id"])
        planned = self.client.get(f"/projects/{uploaded['id']}").json()
        candidate = planned["candidates"][0]

        response = self.client.patch(
            f"/projects/{uploaded['id']}/candidates",
            json={
                "candidates": [
                    {
                        "id": candidate["id"],
                        "section_id": "not-a-current-plan-section",
                        "timestamp": candidate["timestamp"],
                        "heading": candidate["heading"],
                        "body": candidate["body"],
                        "feedback": "Do not silently lose this marker.",
                        "status": "approved",
                    }
                ]
            },
        )

        self.assertEqual(response.status_code, 422, response.text)
        persisted = db.get_candidate(candidate["id"])
        self.assertEqual(persisted["section_id"], candidate["section_id"])
        self.assertEqual(persisted["status"], "suggested")

    def test_approved_missing_frame_blocks_authoring(self):
        uploaded = self._upload()
        self._plan(uploaded["id"])
        planned = self.client.get(f"/projects/{uploaded['id']}").json()
        first_record = db.get_candidate(planned["candidates"][0]["id"])
        Path(first_record["screenshot_path"]).unlink()
        reviewed = self._review(planned)
        self.assertEqual(
            reviewed["candidates"][0]["status"], "approved_with_changes"
        )

        with patch("app.main.get_llm_provider", return_value=self.provider):
            with self.assertRaises(HTTPException) as raised:
                main.create_draft(uploaded["id"])

        self.assertEqual(raised.exception.status_code, 409)
        self.assertIn("unavailable", str(raised.exception.detail).lower())
        self.assertEqual(self.provider.author_calls, [])

    def test_revision_is_rejected_after_returning_to_plan_review(self):
        uploaded = self._upload()
        self._plan(uploaded["id"])
        planned = self.client.get(f"/projects/{uploaded['id']}").json()
        self._review(planned)
        with patch("app.main.get_llm_provider", return_value=self.provider):
            authored = main.create_draft(uploaded["id"])
        self.assertEqual(authored.status, "draft_review")

        back_in_review = self._review(authored.model_dump(mode="json"))
        self.assertEqual(back_in_review["status"], "plan_review")
        with patch("app.main.get_llm_provider", return_value=self.provider):
            response = self.client.post(
                f"/projects/{uploaded['id']}/draft/revise",
                json={"instruction": "This must wait for marker re-authoring."},
            )

        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.provider.revision_calls, [])

    def test_save_draft_cannot_bypass_unresolved_marker_review(self):
        uploaded = self._upload()
        self._plan(uploaded["id"])
        payload = DraftUpdateRequest.model_validate(
            {
                "title": "Bypassed review",
                "summary": "This must not become the working draft.",
                "sections": [
                    {
                        "section_id": "install",
                        "heading": "Install",
                        "content": "Unreviewed prose.",
                        "marker_ids": [],
                    }
                ],
            }
        )
        with self.assertRaises(HTTPException) as raised:
            main.save_draft(uploaded["id"], payload)
        self.assertEqual(raised.exception.status_code, 409)

    def test_save_draft_requires_the_exact_stable_plan_sections(self):
        uploaded = self._upload()
        self._plan(uploaded["id"])
        planned = self.client.get(f"/projects/{uploaded['id']}").json()
        self._review(planned)
        with patch("app.main.get_llm_provider", return_value=self.provider):
            authored = main.create_draft(uploaded["id"])
        self.assertEqual(authored.status, "draft_review")
        payload = DraftUpdateRequest.model_validate(
            {
                "title": "Incomplete document",
                "summary": "The verification section was silently dropped.",
                "sections": [
                    {
                        "section_id": "install",
                        "heading": "Install",
                        "content": "Only half of the reviewed plan.",
                        "marker_ids": [planned["candidates"][0]["id"]],
                    }
                ],
            }
        )
        with self.assertRaises(HTTPException) as raised:
            main.save_draft(uploaded["id"], payload)
        self.assertEqual(raised.exception.status_code, 422)

    def test_empty_marker_ids_really_detaches_an_approved_screenshot(self):
        project = {
            "template": "step_by_step",
            "video_filename": "session.mp4",
            "draft_json": json.dumps(
                {
                    "schema_version": 2,
                    "documentation_mode": "authored_document",
                    "title": "Editable document",
                    "summary": "A document with an intentionally detached image.",
                    "sections": [
                        {
                            "section_id": "install",
                            "heading": "Install",
                            "content": "No screenshot belongs in this section.",
                            "marker_ids": [],
                        }
                    ],
                }
            ),
        }
        candidate = {
            "id": "approved-marker",
            "section_id": "install",
            "timestamp": 2.0,
            "heading": "Old screenshot",
            "body": "This image was deliberately detached.",
            "screenshot_path": "frame.jpg",
            "status": "approved",
            "source": "ai",
        }

        draft = build_draft(project, [candidate])

        self.assertEqual(draft["sections"][0]["marker_ids"], [])
        self.assertEqual(draft["sections"][0]["screenshots"], [])
        self.assertEqual(draft["sections"][0]["screenshot_paths"], [])

    def test_reanalysis_remaps_preserved_manual_marker_to_new_plan_section(self):
        uploaded = self._upload()
        self._plan(uploaded["id"])
        planned = self.client.get(f"/projects/{uploaded['id']}").json()
        payload = [
            {
                "id": item["id"],
                "section_id": item["section_id"],
                "timestamp": item["timestamp"],
                "heading": item["heading"],
                "body": item["body"],
                "feedback": "",
                "status": item["status"],
            }
            for item in planned["candidates"]
        ]
        payload.append(
            {
                "id": None,
                "section_id": "install",
                "timestamp": 3.0,
                "heading": "Reviewer-selected state",
                "body": "Keep this image after replanning.",
                "feedback": "Manual evidence must survive.",
                "status": "approved",
            }
        )
        with patch("app.main.extract_frame", side_effect=self._extract_frame):
            added = self.client.patch(
                f"/projects/{uploaded['id']}/candidates",
                json={"candidates": payload},
            )
        self.assertEqual(added.status_code, 200, added.text)
        manual_id = next(
            item["id"] for item in added.json()["candidates"] if item["source"] == "manual"
        )

        evidence = TranscriptEvidence(0, 0, 4, "Install the package.", "Operator")
        replanned = DocumentPlan(
            title="Reorganized guide",
            summary="A new section structure.",
            intent=DocumentIntent(uploaded["purpose"], uploaded["audience"], "purpose_led"),
            sections=(
                PlannedSection(
                    "reorganized",
                    "Reorganized section",
                    "Explain the reviewed workflow.",
                    ("Keep the manual evidence.",),
                    (0, 1),
                ),
            ),
            screenshot_markers=(
                ScreenshotMarker(
                    "new-frame",
                    "reorganized",
                    3.0,
                    0.0,
                    6.0,
                    "Ground the reorganized section.",
                    (evidence,),
                    "Show the reviewed state.",
                ),
            ),
        )
        with patch.object(self.provider, "plan_document", return_value=replanned), patch(
            "app.main.get_llm_provider", return_value=self.provider
        ), patch("app.main.extract_frame", side_effect=self._extract_frame):
            main._plan_project_job(uploaded["id"])

        manual = db.get_candidate(manual_id)
        self.assertIsNotNone(manual)
        self.assertEqual(manual["section_id"], "reorganized")


if __name__ == "__main__":
    unittest.main()
