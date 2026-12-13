import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document

from app.document_generator import build_draft, generate_docx
from app.main import _attach_draft_screenshot_urls
from app.models import SessionEventResponse
from app.transcript_parser import parse_transcript


_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "/x8AAusB9Y9Z4WQAAAAASUVORK5CYII="
)


def _evidence(index: int, start: float, text: str, speaker: str) -> dict:
    return {
        "segment_index": index,
        "start": start,
        "end": start + 2,
        "text": text,
        "speaker": speaker,
    }


class FaithfulSessionDocumentationTests(unittest.TestCase):
    def test_api_mapping_exposes_every_screenshot_url(self):
        item = {
            "screenshot_paths": ["one.jpg", "two.jpg"],
            "screenshots": [
                {"screenshot_path": "one.jpg"},
                {"screenshot_path": "two.jpg"},
            ],
        }
        with patch(
            "app.main.path_to_url",
            side_effect=lambda path, project_id: f"/{project_id}/{path}" if path else None,
        ):
            _attach_draft_screenshot_urls(item, "project-1")

        self.assertEqual(
            item["screenshot_urls"],
            ["/project-1/one.jpg", "/project-1/two.jpg"],
        )
        self.assertEqual(item["screenshot_url"], "/project-1/one.jpg")
        self.assertEqual(
            [screenshot["screenshot_url"] for screenshot in item["screenshots"]],
            ["/project-1/one.jpg", "/project-1/two.jpg"],
        )

    def test_draft_keeps_every_event_multiple_images_and_complete_transcript(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            directory = Path(temporary_dir)
            transcript_path = directory / "transcript.json"
            transcript_path.write_text(
                json.dumps(
                    {
                        "segments": [
                            {
                                "start": 1,
                                "end": 3,
                                "speaker": "Sam",
                                "text": "I am opening the installer.",
                            },
                            {
                                "start": 8,
                                "end": 11,
                                "speaker": "Sam",
                                "text": "That failed because the path is wrong.",
                            },
                            {
                                "start": 15,
                                "end": 18,
                                "speaker": "Lee",
                                "text": "Use the absolute path next time.",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            screenshots = []
            for index in range(3):
                path = directory / f"frame-{index}.png"
                path.write_bytes(_PNG)
                screenshots.append(path)

            # Deliberately persisted out of chronological order. Candidate links
            # refer to source indexes, not to the sorted display positions.
            events = [
                {
                    "heading": "Finish the installation",
                    "event_type": "outcome",
                    "what_happened": "The installation completed after correcting the path.",
                    "start_segment_index": 2,
                    "end_segment_index": 2,
                    "start_timestamp": 15,
                    "end_timestamp": 18,
                    "transcript_evidence": [_evidence(2, 15, "Use the absolute path next time.", "Lee")],
                    "outcome": "Installation completed.",
                    "lessons_learned": ["Validate paths before starting."],
                    "future_guidance": ["Use the known absolute path."],
                },
                {
                    "heading": "Diagnose the failed path",
                    "event_type": "issue_resolution",
                    "what_happened": "The first installation attempt failed because its path was wrong.",
                    "start_segment_index": 0,
                    "end_segment_index": 1,
                    "start_timestamp": 1,
                    "end_timestamp": 11,
                    "technical_details": ["Installer returned a path error."],
                    "commands": ["installer.exe --source C:\\missing"],
                    "configuration_changes": ["Source path changed to an absolute path."],
                    "errors": ["Source directory was not found."],
                    "issue": "The configured source path did not exist.",
                    "attempts": [
                        {
                            "action": "Run with the original relative path.",
                            "status": "failed",
                            "result": "The installer could not locate its source.",
                            "evidence": [_evidence(1, 8, "That failed because the path is wrong.", "Sam")],
                        },
                        {
                            "action": "Replace it with an absolute path.",
                            "status": "successful",
                            "result": "The installer continued.",
                            "evidence": [],
                        },
                    ],
                    "outcome": "The path problem was corrected.",
                    "lessons_learned": ["Relative paths depend on the working directory."],
                    "future_guidance": ["Confirm the working directory first."],
                    "unresolved_items": [],
                    "transcript_evidence": [
                        _evidence(0, 1, "I am opening the installer.", "Sam"),
                        _evidence(1, 8, "That failed because the path is wrong.", "Sam"),
                    ],
                },
            ]
            self.assertEqual(
                SessionEventResponse.model_validate(events[1]).attempts[0].status,
                "failed",
            )
            project = {
                "template": "step_by_step",
                "video_filename": "install-session.mp4",
                "transcript_path": str(transcript_path),
                "title": "Installation session record",
                "summary": "A complete record of the installation session.",
                "analysis_trace_json": None,
                "session_events_json": json.dumps(events),
                "procedure_steps_json": None,
            }
            candidates = [
                {
                    "id": "issue-before",
                    "event_index": 1,
                    "timestamp": 7,
                    "heading": "Path error",
                    "body": "The original path fails.",
                    "screenshot_path": str(screenshots[0]),
                    "status": "approved",
                },
                {
                    "id": "issue-after",
                    "event_index": 1,
                    "timestamp": 10,
                    "heading": "Corrected path",
                    "body": "The corrected path is accepted.",
                    "screenshot_path": str(screenshots[1]),
                    "status": "suggested",
                },
                {
                    "id": "manual-extra",
                    "event_index": None,
                    "step_index": None,
                    "timestamp": 12,
                    "heading": "Environment state",
                    "body": "An operator-selected reference image.",
                    "screenshot_path": str(screenshots[2]),
                    "status": "approved",
                },
                {
                    "id": "removed",
                    "event_index": 0,
                    "timestamp": 16,
                    "heading": "Removed image",
                    "body": "Do not include this image.",
                    "screenshot_path": str(screenshots[2]),
                    "status": "removed",
                },
            ]

            draft = build_draft(project, candidates)

            self.assertEqual(draft["documentation_mode"], "faithful_session_record")
            self.assertEqual(len(draft["session_events"]), 2)
            self.assertEqual(draft["session_events"][0]["heading"], "Diagnose the failed path")
            self.assertEqual(len(draft["session_events"][0]["screenshots"]), 2)
            self.assertEqual(len(draft["session_events"][1]["screenshots"]), 0)
            self.assertEqual(len(draft["supplemental_screenshots"]), 1)
            self.assertEqual(len(draft["complete_transcript"]), 3)
            self.assertEqual(draft["complete_transcript"][2]["speaker"], "Lee")
            self.assertEqual(
                [item["text"] for item in draft["complete_transcript"]],
                [
                    "I am opening the installer.",
                    "That failed because the path is wrong.",
                    "Use the absolute path next time.",
                ],
            )

            output = directory / "session.docx"
            generate_docx(draft, output)
            document = Document(output)
            text = "\n".join(paragraph.text for paragraph in document.paragraphs)
            self.assertIn("Chronological session record", text)
            self.assertIn("The configured source path did not exist.", text)
            self.assertIn("Run with the original relative path.", text)
            self.assertIn("Confirm the working directory first.", text)
            self.assertIn("Complete timestamped transcript", text)
            self.assertIn("[00:15-00:18] Lee: Use the absolute path next time.", text)
            self.assertEqual(len(document.inline_shapes), 3)

    def test_complete_transcript_preserves_webvtt_voice_label(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            transcript = Path(temporary_dir) / "session.vtt"
            transcript.write_text(
                "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n"
                "<v Santhosh>I opened the settings page.</v>\n",
                encoding="utf-8",
            )

            segments = parse_transcript(transcript)

            self.assertEqual(segments[0].speaker, "Santhosh")
            self.assertEqual(segments[0].text, "I opened the settings page.")


if __name__ == "__main__":
    unittest.main()
