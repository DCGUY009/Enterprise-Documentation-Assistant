from __future__ import annotations

import unittest

from fastapi import HTTPException

from app.domain import AuthoredDocument, AuthoredSection
from app.llm.providers import (
    AuthoredDocumentModel,
    AuthoredSectionModel,
    _build_revised_document,
    _live_snapshot,
)
from app.main import _validate_draft_sections
from app.models import DraftSectionInput


def _existing_document() -> AuthoredDocument:
    return AuthoredDocument(
        title="Doc",
        summary="Summary",
        sections=(
            AuthoredSection("s1", "Intro", "Original intro.", ("m1",)),
            AuthoredSection("s2", "Body", "Original body.", ()),
        ),
    )


class RevisionAdditionsTest(unittest.TestCase):
    """Additive copilot requests ("add a glossary") must actually add sections.

    The merge previously iterated only over existing sections, so any new
    section returned by the model was silently dropped — every additive
    revision reported success while changing nothing.
    """

    def test_new_sections_are_appended_not_dropped(self) -> None:
        parsed = AuthoredDocumentModel(
            title="Doc",
            summary="Summary",
            sections=[
                AuthoredSectionModel(
                    section_id="sx_glossary",
                    heading="Glossary",
                    prose="- **RAG** — retrieval-augmented generation.",
                    marker_ids=[],
                ),
            ],
        )
        revised = _build_revised_document(parsed, _existing_document(), None)
        ids = [section.section_id for section in revised.sections]
        self.assertEqual(ids, ["s1", "s2", "sx_glossary"])
        self.assertEqual(revised.sections[0].prose, "Original intro.")
        self.assertEqual(revised.sections[2].heading, "Glossary")
        self.assertEqual(revised.sections[2].marker_ids, ())

    def test_edits_to_existing_sections_still_merge_in_place(self) -> None:
        parsed = AuthoredDocumentModel(
            title="Doc",
            summary="Summary",
            sections=[
                AuthoredSectionModel(
                    section_id="s2",
                    heading="Body",
                    prose="Rewritten body.",
                    marker_ids=[],
                ),
            ],
        )
        revised = _build_revised_document(parsed, _existing_document(), None)
        self.assertEqual(
            [section.section_id for section in revised.sections], ["s1", "s2"]
        )
        self.assertEqual(revised.sections[1].prose, "Rewritten body.")
        self.assertEqual(revised.sections[0].prose, "Original intro.")

    def test_insert_after_places_new_sections_where_a_reader_needs_them(self) -> None:
        parsed = AuthoredDocumentModel(
            title="Doc",
            summary="Summary",
            sections=[
                AuthoredSectionModel(
                    section_id="prereqs",
                    heading="Prerequisites",
                    prose="You need X.",
                    marker_ids=[],
                    insert_after="start",
                ),
                AuthoredSectionModel(
                    section_id="risks",
                    heading="Risks",
                    prose="Mind the extra hop.",
                    marker_ids=[],
                    insert_after="s1",
                ),
                AuthoredSectionModel(
                    section_id="glossary",
                    heading="Glossary",
                    prose="Terms.",
                    marker_ids=[],
                    insert_after=None,
                ),
            ],
        )
        revised = _build_revised_document(parsed, _existing_document(), None)
        self.assertEqual(
            [section.section_id for section in revised.sections],
            ["prereqs", "s1", "risks", "s2", "glossary"],
        )

    def test_added_section_id_collisions_are_uniquified(self) -> None:
        parsed = AuthoredDocumentModel(
            title="Doc",
            summary="Summary",
            sections=[
                AuthoredSectionModel(
                    section_id="s1 extra!!",  # sanitizes to "s1-extra"
                    heading="Extra",
                    prose="New content.",
                    marker_ids=[],
                ),
            ],
        )
        revised = _build_revised_document(parsed, _existing_document(), None)
        self.assertEqual(
            [section.section_id for section in revised.sections],
            ["s1", "s2", "s1-extra"],
        )


class LiveSnapshotTest(unittest.TestCase):
    """The SSE preview parses the model's partial JSON tolerantly."""

    def test_extracts_sections_from_partial_json(self) -> None:
        buffer = (
            '{"title": "My Doc", "summary": "S", "sections": ['
            '{"section_id": "s1", "heading": "Intro", "prose": "First paragraph.",'
            ' "marker_ids": [], "insert_after": null},'
            '{"section_id": "sx_new", "heading": "Risks", "insert_after": "s1",'
            ' "prose": "Streaming text that is cut mid-sent'
        )
        snapshot = _live_snapshot(buffer)
        self.assertEqual(snapshot["type"], "writing")
        self.assertEqual(snapshot["title"], "My Doc")
        self.assertEqual(len(snapshot["sections"]), 2)
        self.assertEqual(snapshot["sections"][0]["heading"], "Intro")
        self.assertEqual(snapshot["sections"][0]["text"], "First paragraph.")
        self.assertEqual(snapshot["sections"][1]["insert_after"], "s1")
        self.assertEqual(
            snapshot["sections"][1]["text"], "Streaming text that is cut mid-sent"
        )

    def test_unescapes_json_strings(self) -> None:
        buffer = '{"sections": [{"section_id": "s1", "heading": "A \\"B\\"", "prose": "line\\nnext"'
        snapshot = _live_snapshot(buffer)
        self.assertEqual(snapshot["sections"][0]["heading"], 'A "B"')
        self.assertEqual(snapshot["sections"][0]["text"], "line\nnext")

    def test_empty_buffer_yields_nothing(self) -> None:
        self.assertIsNone(_live_snapshot('{"unrelated": 1}'))


class DraftValidationWithExtrasTest(unittest.TestCase):
    _PLAN = {"sections": [{"section_id": "s1"}, {"section_id": "s2"}]}

    @staticmethod
    def _section(section_id: str, marker_ids: list[str] | None = None) -> DraftSectionInput:
        return DraftSectionInput(
            section_id=section_id,
            heading="H",
            content="Text.",
            marker_ids=marker_ids or [],
        )

    def test_extra_sections_beyond_the_plan_are_allowed(self) -> None:
        _validate_draft_sections(
            [self._section("s1"), self._section("s2"), self._section("sx_glossary")],
            self._PLAN,
            candidates=[],
        )

    def test_dropping_a_plan_section_is_still_rejected(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            _validate_draft_sections(
                [self._section("s1"), self._section("sx_glossary")],
                self._PLAN,
                candidates=[],
            )
        self.assertEqual(ctx.exception.status_code, 422)


if __name__ == "__main__":
    unittest.main()
