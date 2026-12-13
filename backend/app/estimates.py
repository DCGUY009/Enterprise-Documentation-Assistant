"""Cost estimates before AI work runs, and per-job budget checks.

Input size is measured from the actual transcript (the same compact JSON the
models receive, ~4 characters per token). Output size cannot be known in
advance, so it starts from defaults sized on real 45-50 minute jobs and is
replaced by the median of this workspace's own recorded calls once any exist.
"""

from __future__ import annotations

import json
import statistics
from typing import Any, Iterable, Mapping, Sequence

from . import usage
from .domain import TranscriptSegment

DEFAULT_OUTPUT_TOKENS = {"planning": 12_000, "authoring": 9_000, "revision": 2_500, "resuggest": 6_000}
PROMPT_OVERHEAD_TOKENS = {"planning": 1_800, "authoring": 2_500, "revision": 1_500, "resuggest": 1_600}
# How much longer or shorter the written document runs at each level of detail.
# Calibrated medians come from mixed jobs, so they are scaled too.
DETAIL_OUTPUT_FACTOR = {"concise": 0.6, "standard": 1.0, "detailed": 1.5}
TRANSCRIPT_TOKENS_PER_MINUTE = 450  # measured on real meeting transcripts incl. JSON
SCREEN_CHANGES_PER_MINUTE = 1.5
TOKENS_PER_SCREEN_CHANGE = 12
TRIAGE_INPUT_PER_IMAGE = 220  # low-detail image plus its context line
TRIAGE_OUTPUT_PER_IMAGE = 60
CHARS_PER_TOKEN = 4


def calibrated_output_tokens(entries: Iterable[Mapping[str, Any]]) -> tuple[dict[str, int], int]:
    """Median output tokens per stage from successful recorded calls."""

    samples: dict[str, list[int]] = {}
    for entry in entries:
        stage = str(entry.get("stage"))
        tokens = int(entry.get("output_tokens") or 0)
        if stage in DEFAULT_OUTPUT_TOKENS and tokens > 0 and entry.get("succeeded", True):
            samples.setdefault(stage, []).append(tokens)
    calibrated = dict(DEFAULT_OUTPUT_TOKENS)
    for stage, values in samples.items():
        calibrated[stage] = int(statistics.median(values))
    return calibrated, sum(len(values) for values in samples.values())


def transcript_tokens(segments: Sequence[TranscriptSegment] | None, duration_seconds: float | None) -> int:
    if segments:
        compact = [
            {"index": i, "start": round(s.start, 3), "end": round(s.end, 3),
             "speaker": s.speaker, "text": s.text.strip()}
            for i, s in enumerate(segments)
        ]
        return len(json.dumps(compact, ensure_ascii=False)) // CHARS_PER_TOKEN
    minutes = (duration_seconds or 0) / 60
    return int(minutes * TRANSCRIPT_TOKENS_PER_MINUTE)


def estimate_job(
    *,
    provider: str,
    models: Mapping[str, str],
    segments: Sequence[TranscriptSegment] | None,
    duration_seconds: float | None,
    needs_transcription: bool,
    vision_triage: bool,
    expected_screenshots: int | None = None,
    plan_json: str | None = None,
    draft_json: str | None = None,
    history: Iterable[Mapping[str, Any]] = (),
    detail_level: str = "standard",
) -> dict[str, Any]:
    """Estimate each AI step for one job, priced like the real ledger."""

    outputs, calibration_calls = calibrated_output_tokens(history)
    factor = DETAIL_OUTPUT_FACTOR.get(detail_level, 1.0)
    written = {stage: int(outputs[stage] * factor) for stage in ("authoring", "revision")}
    source_tokens = transcript_tokens(segments, duration_seconds)
    minutes = (duration_seconds or 0) / 60
    if not minutes and segments:
        minutes = max(item.end for item in segments) / 60
    screenshots = expected_screenshots or int(min(60, max(10, minutes * 1.0)))
    # Models receive compact JSON; stored JSON is pretty-printed. Authoring sends
    # the plan's sections plus only the *approved* markers (~120 tokens each),
    # so marker overhead is capped at a typical approved count.
    plan_sections = _compact_json_length(plan_json, key="sections")
    plan_tokens = (
        plan_sections // CHARS_PER_TOKEN + 120 * min(screenshots, 30)
        if plan_sections
        else 4_000
    )
    draft_tokens = _compact_json_length(draft_json) // CHARS_PER_TOKEN or written["authoring"]

    def priced(stage: str, model: str, input_tokens: int, output_tokens: int) -> dict[str, Any]:
        entry = usage.make_entry(
            stage=stage, provider=provider, model=model,
            input_tokens=input_tokens, output_tokens=output_tokens,
        )
        return {
            "model": model if provider != "mock" else "mock provider",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": entry["cost_usd"],
        }

    steps: dict[str, dict[str, Any]] = {}
    if needs_transcription:
        model = models.get("transcription", "")
        entry = usage.make_entry(
            stage="transcription", provider=provider, model=model,
            audio_seconds=minutes * 60,
        )
        steps["transcription"] = {
            "model": model, "audio_minutes": round(minutes, 1), "cost_usd": entry["cost_usd"],
        }
    steps["planning"] = priced(
        "planning",
        models.get("planning", ""),
        source_tokens
        + PROMPT_OVERHEAD_TOKENS["planning"]
        + int(minutes * SCREEN_CHANGES_PER_MINUTE * TOKENS_PER_SCREEN_CHANGE),
        outputs["planning"],
    )
    if vision_triage:
        steps["vision_triage"] = priced(
            "vision_triage",
            models.get("vision", ""),
            screenshots * TRIAGE_INPUT_PER_IMAGE,
            screenshots * TRIAGE_OUTPUT_PER_IMAGE,
        )
    steps["authoring"] = priced(
        "authoring",
        models.get("authoring", ""),
        source_tokens + plan_tokens + PROMPT_OVERHEAD_TOKENS["authoring"],
        written["authoring"],
    )
    steps["revision"] = priced(
        "revision",
        models.get("authoring", ""),
        source_tokens + plan_tokens + draft_tokens + PROMPT_OVERHEAD_TOKENS["revision"],
        written["revision"],
    )
    # Redoing screenshot suggestions re-reads the transcript and screen timeline
    # with the outline, and writes markers only.
    steps["resuggest"] = priced(
        "resuggest",
        models.get("planning", ""),
        source_tokens
        + plan_tokens
        + PROMPT_OVERHEAD_TOKENS["resuggest"]
        + int(minutes * SCREEN_CHANGES_PER_MINUTE * TOKENS_PER_SCREEN_CHANGE),
        outputs["resuggest"],
    )

    def total(names: Sequence[str]) -> float | None:
        values = [steps[name]["cost_usd"] for name in names if name in steps]
        if any(value is None for value in values):
            return None
        return round(sum(values), 6)

    first_draft_steps = [n for n in ("transcription", "planning", "vision_triage", "authoring") if n in steps]
    return {
        "currency": "USD",
        "pricing_as_of": usage.PRICING_AS_OF,
        "steps": steps,
        "first_draft_usd": total(first_draft_steps),
        "plan_usd": total([n for n in ("transcription", "planning", "vision_triage") if n in steps]),
        "per_revision_usd": steps["revision"]["cost_usd"],
        "resuggest_usd": steps["resuggest"]["cost_usd"],
        "detail_level": detail_level,
        "basis": (
            f"calibrated from {calibration_calls} recorded call{'s' if calibration_calls != 1 else ''}"
            if calibration_calls
            else "default output sizes (no recorded calls yet)"
        ),
    }


def _compact_json_length(raw: str | None, *, key: str | None = None) -> int:
    if not raw:
        return 0
    try:
        value = json.loads(raw)
        if key is not None:
            value = value.get(key) if isinstance(value, dict) else None
            if value is None:
                return 0
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
    except (TypeError, ValueError):
        return len(raw)


def budget_message(
    *, budget_usd: float | None, spent_usd: float, next_cost_usd: float | None, action: str
) -> str | None:
    """Explain why ``action`` would exceed the job budget, or ``None`` if it fits."""

    if budget_usd is None or budget_usd <= 0:
        return None
    projected = spent_usd + (next_cost_usd or 0.0)
    if projected <= budget_usd + 1e-9:
        return None
    return (
        f"This would exceed the job's ${budget_usd:.2f} AI budget: ${spent_usd:.3f} spent so far "
        f"plus about ${next_cost_usd or 0:.3f} to {action}. Raise the budget in the Cost tab to continue."
    )
