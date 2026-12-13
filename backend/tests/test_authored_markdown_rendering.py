from __future__ import annotations

import base64
import tempfile
import unittest
from pathlib import Path

from docx import Document as read_docx

from app.document_generator import generate_docx


_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAgAAAQABAAD//gAPTGF2YzYzLjEuMTAwAP/bAEMACAQEBAQE"
    "BQUFBQUFBgYGBgYGBgYGBgYGBgcHBwgICAcHBwYGBwcICAgICQkJCAgICAkJCgoK"
    "DAwLCw4ODhERFP/EAEwAAQEAAAAAAAAAAAAAAAAAAAAHAQEBAAAAAAAAAAAAAAAAA"
    "AAFBxABAAAAAAAAAAAAAAAAAAAAABEBAAAAAAAAAAAAAAAAAAAAAP/AABEIABAAEAM"
    "BIgACEQADEQD/2gAMAwEAAhEDEQA/AI4Av4p//9k="
)


class AuthoredMarkdownRenderingTest(unittest.TestCase):
    """The DOCX exporter must render the Markdown the authoring model emits:
    tables, inline bold/code, and bracketed marker anchors placed as figures."""

    def _generate(self, content: str, screenshots: list[dict]) -> object:
        tmp = Path(tempfile.mkdtemp(prefix="edh-md-test-"))
        for shot in screenshots:
            path = tmp / f"{shot['candidate_id'].replace(':', '_')}.jpg"
            path.write_bytes(_JPEG)
            shot["screenshot_path"] = str(path)
        draft = {
            "title": "Doc",
            "summary": "Summary.",
            "sections": [
                {
                    "section_id": "s1",
                    "heading": "Section",
                    "content": content,
                    "marker_ids": [shot["candidate_id"] for shot in screenshots],
                    "screenshots": screenshots,
                }
            ],
        }
        output = tmp / "out.docx"
        generate_docx(draft, output)
        return read_docx(str(output))

    def test_markdown_table_becomes_a_real_table(self) -> None:
        document = self._generate(
            "Intro paragraph.\n\n"
            "| Action | Owner | Status |\n"
            "|---|---|---|\n"
            "| Arrange a **15-20 minute** demo. | Provider | Agreed. |\n"
            "| Share the questionnaire. | Girish | Pending. |",
            screenshots=[],
        )
        self.assertEqual(len(document.tables), 1)
        table = document.tables[0]
        self.assertEqual(table.cell(0, 0).text, "Action")
        self.assertIn("15-20 minute", table.cell(1, 0).text)
        self.assertEqual(table.cell(2, 1).text, "Girish")
        flattened = "\n".join(p.text for p in document.paragraphs)
        self.assertNotIn("|---|", flattened)
        self.assertNotIn("| Action", flattened)

    def test_inline_bold_is_rendered_not_literal(self) -> None:
        document = self._generate(
            "The session focused on **Access Gateway** and `reverse proxy` mode.",
            screenshots=[],
        )
        text = "\n".join(p.text for p in document.paragraphs)
        self.assertNotIn("**", text)
        self.assertIn("Access Gateway", text)
        bold_runs = [
            run.text
            for paragraph in document.paragraphs
            for run in paragraph.runs
            if run.bold
        ]
        self.assertIn("Access Gateway", bold_runs)

    def test_marker_anchor_places_figure_inline_once(self) -> None:
        document = self._generate(
            "Before the figure.\n\n[proj:mark-01]\n\nAfter the figure.",
            screenshots=[
                {
                    "candidate_id": "proj:mark-01",
                    "timestamp": 12.0,
                    "heading": "The slide",
                    "caption": "The slide",
                    "show_timestamp": False,
                }
            ],
        )
        text = "\n".join(p.text for p in document.paragraphs)
        self.assertNotIn("[proj:mark-01]", text)
        self.assertEqual(len(document.inline_shapes), 1)


if __name__ == "__main__":
    unittest.main()
