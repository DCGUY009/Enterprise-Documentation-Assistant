"""DOCX export fidelity: lists, figures, captions, details, and caption plumbing."""

from __future__ import annotations

import base64
import tempfile
import unittest
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn

from app import document_generator as dg
from app.domain import AuthoredDocument, AuthoredSection, DocumentIntent, DocumentPlan, PlannedSection, ScreenshotMarker
from app.llm import providers

_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAgAAAQABAAD//gAPTGF2YzYzLjEuMTAwAP/bAEMACAQEBAQE"
    "BQUFBQUFBgYGBgYGBgYGBgYGBgcHBwgICAcHBwYGBwcICAgICQkJCAgICAkJCgoK"
    "DAwLCw4ODhERFP/EAEwAAQEAAAAAAAAAAAAAAAAAAAAHAQEBAAAAAAAAAAAAAAAAA"
    "AAFBxABAAAAAAAAAAAAAAAAAAAAABEBAAAAAAAAAAAAAAAAAAAAAP/AABEIABAAEAM"
    "BIgACEQADEQD/2gAMAwEAAhEDEQA/AI4Av4p//9k="
)


def _num_id(paragraph):
    numpr = paragraph._p.pPr.numPr if paragraph._p.pPr is not None else None
    return numpr.numId.val if numpr is not None else None


class ExportRenderingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.image = self.root / "shot.jpg"
        self.image.write_bytes(_JPEG)

    def tearDown(self):
        self.tmp.cleanup()

    def _render(self, sections, **draft):
        path = dg.generate_docx({"title": "Guide", "summary": "About it.", "sections": sections, **draft}, self.root / "out.docx")
        return Document(path)

    def test_each_numbered_list_restarts_and_interruptions_continue_it(self):
        content = "\n".join([
            "1. Sign in.",
            "2. Clone the repository:",
            "   ```bash",
            "   git clone <url>",
            "   ```",
            "   Get the URL from the owner.",
            "3. Open the project.",
            "",
            "A paragraph between the lists.",
            "",
            "1. Run the test.",
            "2. Save the settings.",
            "   - nested detail",
            "3. Enable sign-in.",
        ])
        document = self._render([{"section_id": "s", "heading": "Setup", "content": content}])
        numbered = [p for p in document.paragraphs if p.style.name == "List Number"]
        self.assertEqual([p.text for p in numbered][:3], ["Sign in.", "Clone the repository:", "Open the project."])
        first, second = {_num_id(p) for p in numbered[:3]}, {_num_id(p) for p in numbered[3:]}
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertNotEqual(first, second)  # the second list starts again at 1
        code = [p for p in document.paragraphs if p.style.name == "Code Block"]
        self.assertEqual([p.text for p in code], ["git clone <url>"])
        self.assertIsNotNone(code[0].paragraph_format.left_indent)  # indented under its step
        self.assertTrue(any(p.style.name == "List Continue" and "URL from the owner" in p.text for p in document.paragraphs))
        self.assertTrue(any(p.style.name == "List Bullet 2" and p.text == "nested detail" for p in document.paragraphs))
        # every new list instance restarts at its own first number
        numbering = document.part.numbering_part.element
        for num_id in first | second:
            num = numbering.num_having_numId(num_id)
            start = num.find(qn("w:lvlOverride")).find(qn("w:startOverride"))
            self.assertEqual(start.get(qn("w:val")), "1")

    def test_figures_are_numbered_captioned_and_kept_with_their_caption(self):
        shot = {"candidate_id": "p:m1", "screenshot_path": str(self.image), "caption": "Cloning the repository",
                "timestamp": 200.0, "show_timestamp": True}
        other = {"candidate_id": "p:m2", "screenshot_path": str(self.image), "caption": "Login page",
                 "timestamp": 731.0, "show_timestamp": True}
        document = self._render([
            {"section_id": "a", "heading": "Setup", "content": "Clone it.\n\n<!-- p:m1 -->\n\nThen open it.", "screenshots": [shot]},
            {"section_id": "b", "heading": "Login", "content": "Sign in.", "screenshots": [other]},
        ], details=[("Job", "KT"), ("Template", "SOP")])
        captions = [p for p in document.paragraphs if p.style.name == "Caption" and p.text.startswith("Figure")]
        self.assertEqual([p.text for p in captions], [
            "Figure 1. Cloning the repository  ·  03:20 in the recording",
            "Figure 2. Login page  ·  12:11 in the recording",
        ])
        texts = [p.text for p in document.paragraphs]
        self.assertLess(texts.index("Clone it."), texts.index(captions[0].text))
        self.assertLess(texts.index(captions[0].text), texts.index("Then open it."))  # placed inline
        picture_paragraphs = [p for p in document.paragraphs if p._p.xpath(".//pic:pic")]
        self.assertTrue(all(p.paragraph_format.keep_with_next for p in picture_paragraphs))
        self.assertIn("1. Setup", texts)
        self.assertIn("2. Login", texts)
        self.assertEqual(len(document.tables), 1)
        self.assertIn("KT", document.tables[0].cell(0, 0).text)

    def test_captions_come_from_the_writer_then_the_brief(self):
        self.assertEqual(dg.caption_from_brief(
            "Show the settled repository context for TrustCentral, including the repository state if available; this helps."
        ), "Repository context for TrustCentral")
        self.assertEqual(dg.caption_from_brief("Capture the callback-configuration context if available."), "Callback-configuration context")
        self.assertTrue(dg.caption_from_brief(
            "Illustrate what was on screen while the speaker said: “So if you click on code”. Edit this brief."
        ).startswith("On screen while discussing"))
        candidate = {"id": "c", "source": "ai", "heading": "Setup", "body": "Show the settled login page if available."}
        self.assertEqual(dg.figure_caption(candidate), "Login page")
        self.assertEqual(dg.figure_caption(candidate, "Signing in with SSO"), "Signing in with SSO")
        self.assertEqual(dg.figure_caption({**candidate, "decision_trace_json": '{"triage": {"shows": "TrustCentral login"}}'}), "TrustCentral login")
        self.assertEqual(dg.figure_caption({"source": "manual", "heading": "My frame", "body": "x"}), "My frame")

    def test_authored_figure_captions_are_cleaned_merged_and_kept(self):
        intent = DocumentIntent(purpose="Doc.")
        plan = DocumentPlan(
            "T", "S", intent,
            (PlannedSection("a", "A", "Obj.", ("p",), (0,)),),
            (ScreenshotMarker("m1", "a", 1.0, 0.0, 2.0, "Why.", (), "Brief."),),
        )
        parsed = providers.AuthoredDocumentModel(title="T", summary="S", sections=[
            providers.AuthoredSectionModel(
                section_id="a", heading="A", prose="Text\n\n<!-- m1 -->", marker_ids=["m1"],
                figure_captions=[
                    providers.FigureCaptionModel(marker_id="m1", caption="Cloning the repository."),
                    providers.FigureCaptionModel(marker_id="ghost", caption="Not placed"),
                ],
            ),
        ])
        document = providers._build_authored_document(parsed, plan, ("m1",), None, existing_document=None)
        self.assertEqual(document.sections[0].figure_captions, (("m1", "Cloning the repository"),))
        revised = providers._build_revised_document(
            providers.AuthoredDocumentModel(title="T", summary="S", sections=[
                providers.AuthoredSectionModel(section_id="a", heading="A", prose="New text", marker_ids=["m1"]),
            ]),
            document, None,
        )
        self.assertEqual(revised.sections[0].figure_captions, (("m1", "Cloning the repository"),))
        self.assertEqual(
            AuthoredSection("a", "A", "x", ("m1",), (("m1", "Cap"),)).as_dict()["figure_captions"], {"m1": "Cap"}
        )
        self.assertIsInstance(document, AuthoredDocument)


if __name__ == "__main__":
    unittest.main()
