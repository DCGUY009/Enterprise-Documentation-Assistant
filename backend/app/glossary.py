"""Job glossary: exact spellings for names the transcript gets wrong.

Speech-to-text mangles product names, acronyms and people ("N8 N" for n8n,
"Cypher Trust" for CipherTrust). A glossary line is either a canonical term
or a correction:

    CipherTrust Manager
    N8 N, N 8 N -> n8n
    CRDP => CipherTrust RESTful Data Protection (CRDP)

Corrections ("heard as -> correct") are applied deterministically to the
transcript before any model sees it. Every term is also passed to the models
as required spelling, so near-misses the user did not list get fixed too.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Sequence

from .domain import TranscriptSegment

_ARROW_RE = re.compile(r"\s*(?:->|=>|→)\s*")
MAX_ENTRIES = 200
MAX_LINE = 200


@dataclass(frozen=True)
class GlossaryEntry:
    term: str
    heard_as: tuple[str, ...] = ()

    def prompt_line(self) -> str:
        if self.heard_as:
            return f"{self.term} (may be transcribed as: {', '.join(self.heard_as)})"
        return self.term


def parse_glossary(text: str | None) -> list[GlossaryEntry]:
    entries: list[GlossaryEntry] = []
    seen: set[str] = set()
    for raw in (text or "").splitlines():
        line = raw.strip()[:MAX_LINE]
        if not line or line.startswith("#"):
            continue
        parts = _ARROW_RE.split(line, maxsplit=1)
        if len(parts) == 2:
            heard = tuple(
                variant.strip()
                for variant in parts[0].split(",")
                if variant.strip() and variant.strip() != parts[1].strip()
            )
            term = parts[1].strip()
        else:
            heard, term = (), line
        if not term or term.casefold() in seen:
            continue
        seen.add(term.casefold())
        entries.append(GlossaryEntry(term=term, heard_as=heard))
        if len(entries) >= MAX_ENTRIES:
            break
    return entries


def prompt_lines(entries: Sequence[GlossaryEntry]) -> tuple[str, ...]:
    return tuple(entry.prompt_line() for entry in entries)


def apply_corrections(
    segments: Sequence[TranscriptSegment], entries: Sequence[GlossaryEntry]
) -> list[TranscriptSegment]:
    """Replace listed mis-hearings with the canonical term (whole words only)."""

    patterns = [
        (re.compile(_variant_pattern(variant), re.IGNORECASE), entry.term)
        for entry in entries
        for variant in sorted(entry.heard_as, key=len, reverse=True)
    ]
    if not patterns:
        return list(segments)
    corrected: list[TranscriptSegment] = []
    for segment in segments:
        text = segment.text
        for pattern, term in patterns:
            text = pattern.sub(lambda _match, term=term: term, text)
        corrected.append(segment if text == segment.text else replace(segment, text=text))
    return corrected


def _variant_pattern(variant: str) -> str:
    # Flexible whitespace ("N8 N" also matches "N8  N"); boundaries that work
    # for terms starting or ending in punctuation.
    body = r"\s+".join(re.escape(word) for word in variant.split())
    return rf"(?<![\w]){body}(?![\w])"
