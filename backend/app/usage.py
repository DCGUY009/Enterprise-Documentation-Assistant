"""Per-call AI usage accounting and cost estimates.

Every model call made for a job records the token usage the API itself reports
(never an estimate from text length), priced with the rate that applied when
the call was made. Entries are tagged with a phase so the UI can show what the
first draft cost and what each later change cost:

* ``first_draft`` — planning and authoring until the first AI draft exists.
* ``changes``     — every call after that: copilot revisions, re-planning, and
  regenerating the draft after revisiting screenshots.

Recording is opt-in per job via :func:`capture`, a context manager backed by a
``ContextVar``. Providers call :func:`record_response` unconditionally; outside
a capture it is a no-op, and it never raises, so accounting can never break a
documentation job.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Iterator, Mapping, Sequence
from uuid import uuid4

PRICING_AS_OF = "2026-11-05"
PRICING_SOURCE = "https://developers.openai.com/api/docs/pricing (Standard tier)"

# USD per 1M tokens. OpenAI bills the whole request at the long-context rate
# once its input exceeds the threshold. Reasoning tokens are already included
# in ``output_tokens`` and billed as output.
DEFAULT_MODEL_PRICES: dict[str, dict[str, float]] = {
    "gpt-5.6-luna": {
        "input": 0.20,
        "cached_input": 0.02,
        "output": 1.20,
        "long_context_threshold": 272_000,
        "long_input": 0.40,
        "long_cached_input": 0.04,
        "long_output": 1.80,
    },
    "gpt-5.6-terra": {
        "input": 2.00,
        "cached_input": 0.20,
        "output": 12.00,
        "long_context_threshold": 272_000,
        "long_input": 4.00,
        "long_cached_input": 0.40,
        "long_output": 18.00,
    },
    # Speech-to-text is billed per audio minute (OpenAI's published estimates).
    "whisper-1": {"per_minute": 0.006},
    "gpt-transcribe": {"per_minute": 0.0045},
    "gpt-4o-transcribe": {"per_minute": 0.006},
    "gpt-4o-mini-transcribe": {"per_minute": 0.003},
}

STAGE_LABELS = {
    "planning": "Document plan",
    "authoring": "Draft writing",
    "revision": "Copilot revision",
    "analysis": "Session analysis",
    "visual_review": "Frame review",
    "vision_triage": "Screenshot check",
    "transcription": "Transcription",
    "resuggest": "Screenshot redo",
}

_ledger: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "edh_usage_ledger", default=None
)


@contextmanager
def capture() -> Iterator[list[dict[str, Any]]]:
    """Collect every call recorded in this context into the yielded list."""

    calls: list[dict[str, Any]] = []
    token = _ledger.set(calls)
    try:
        yield calls
    finally:
        _ledger.reset(token)


def record_response(stage: str, provider: str, model: str, response: Any) -> None:
    """Record the usage block of an OpenAI/Azure response, if one is active."""

    calls = _ledger.get()
    if calls is None:
        return
    try:
        tokens = extract_usage(response)
        reported_model = str(getattr(response, "model", "") or "")
        calls.append(
            make_entry(
                stage=stage,
                provider=provider,
                model=model or reported_model,
                reported_model=reported_model or None,
                **tokens,
            )
        )
    except Exception:  # noqa: BLE001 — accounting must never fail a job
        pass


def record_audio(stage: str, provider: str, model: str, seconds: float) -> None:
    """Record a per-minute-billed audio call (transcription)."""

    calls = _ledger.get()
    if calls is None:
        return
    try:
        calls.append(
            make_entry(stage=stage, provider=provider, model=model, audio_seconds=seconds)
        )
    except Exception:  # noqa: BLE001
        pass


def make_entry(
    *,
    stage: str,
    provider: str,
    model: str,
    input_tokens: int = 0,
    cached_input_tokens: int = 0,
    output_tokens: int = 0,
    reasoning_tokens: int = 0,
    reported_model: str | None = None,
    audio_seconds: float = 0.0,
) -> dict[str, Any]:
    rate = rate_for(model, input_tokens) or (
        rate_for(reported_model, input_tokens) if reported_model else None
    )
    if provider == "mock":
        rate = {"input": 0.0, "cached_input": 0.0, "output": 0.0}
    if rate is not None and "per_minute" in rate:
        cost = round(float(rate["per_minute"]) * max(0.0, audio_seconds) / 60, 6)
    else:
        cost = cost_usd(rate, input_tokens, cached_input_tokens, output_tokens)
    return {
        "id": uuid4().hex,
        "at": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "provider": provider,
        "model": model,
        "input_tokens": int(input_tokens),
        "cached_input_tokens": int(cached_input_tokens),
        "output_tokens": int(output_tokens),
        "reasoning_tokens": int(reasoning_tokens),
        "audio_seconds": round(float(audio_seconds), 1),
        "cost_usd": cost,
        "rate": rate,
    }


def free_entry(stage: str) -> dict[str, Any]:
    """A zero-cost record for the deterministic mock provider."""

    return make_entry(stage=stage, provider="mock", model="deterministic heuristics")


def extract_usage(response: Any) -> dict[str, int]:
    """Read token counts from a Responses or Chat Completions result."""

    usage = getattr(response, "usage", None)
    if usage is None:
        return {
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
        }
    # Responses API names first, Chat Completions names as the fallback.
    input_tokens = _int(getattr(usage, "input_tokens", None))
    if input_tokens is None:
        input_tokens = _int(getattr(usage, "prompt_tokens", None)) or 0
    output_tokens = _int(getattr(usage, "output_tokens", None))
    if output_tokens is None:
        output_tokens = _int(getattr(usage, "completion_tokens", None)) or 0
    input_details = getattr(usage, "input_tokens_details", None) or getattr(
        usage, "prompt_tokens_details", None
    )
    output_details = getattr(usage, "output_tokens_details", None) or getattr(
        usage, "completion_tokens_details", None
    )
    cached = _int(getattr(input_details, "cached_tokens", None)) or 0
    reasoning = _int(getattr(output_details, "reasoning_tokens", None)) or 0
    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": min(cached, input_tokens),
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning,
    }


def model_prices() -> dict[str, dict[str, float]]:
    """Defaults merged with the ``MODEL_PRICING_JSON`` deployment overrides."""

    from .config import get_settings

    prices = {name: dict(rate) for name, rate in DEFAULT_MODEL_PRICES.items()}
    for name, rate in get_settings().model_pricing_overrides.items():
        prices[name.strip().lower()] = dict(rate)
    return prices


def rate_for(model: str | None, input_tokens: int = 0) -> dict[str, float] | None:
    """Return the per-1M-token rate for a model, or ``None`` if it is unpriced.

    Dated snapshots (``gpt-5.6-luna-2026-07-09``) resolve to their family by the
    longest matching prefix.
    """

    if not model:
        return None
    normalized = model.strip().lower()
    prices = model_prices()
    match = prices.get(normalized)
    if match is None:
        prefixes = [name for name in prices if normalized.startswith(f"{name}-")]
        if prefixes:
            match = prices[max(prefixes, key=len)]
    if match is None:
        return None
    if "per_minute" in match:
        return {"per_minute": float(match["per_minute"])}
    threshold = match.get("long_context_threshold")
    if threshold and input_tokens > threshold and "long_input" in match:
        return {
            "input": float(match["long_input"]),
            "cached_input": float(match.get("long_cached_input", match["long_input"])),
            "output": float(match.get("long_output", match["output"])),
            "tier": "long_context",
        }
    return {
        "input": float(match["input"]),
        "cached_input": float(match.get("cached_input", match["input"])),
        "output": float(match["output"]),
    }


def cost_usd(
    rate: Mapping[str, Any] | None,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
) -> float | None:
    if rate is None or "input" not in rate:
        return None
    cached = max(0, min(int(cached_input_tokens), int(input_tokens)))
    uncached = max(0, int(input_tokens) - cached)
    total = (
        uncached * float(rate["input"])
        + cached * float(rate["cached_input"])
        + max(0, int(output_tokens)) * float(rate["output"])
    ) / 1_000_000
    return round(total, 6)


def first_draft_exists(revision_history: object) -> bool:
    """True once an AI draft has been generated for the job (even if later reset)."""

    return isinstance(revision_history, list) and any(
        isinstance(item, dict) and item.get("kind") == "ai_draft"
        for item in revision_history
    )


def tag_entries(
    calls: Sequence[dict[str, Any]],
    *,
    phase: str,
    succeeded: bool,
    revision_id: str | None = None,
    instruction: str | None = None,
) -> list[dict[str, Any]]:
    tagged: list[dict[str, Any]] = []
    for call in calls:
        entry = dict(call)
        entry["phase"] = phase
        entry["succeeded"] = succeeded
        entry["revision_id"] = revision_id
        entry["instruction"] = (
            " ".join(instruction.split())[:200] if instruction else None
        )
        tagged.append(entry)
    return tagged


def summarize(entries: object) -> dict[str, Any]:
    """Shape a job's usage ledger for the API: first draft, changes, total."""

    items = [item for item in entries if isinstance(item, dict)] if isinstance(
        entries, list
    ) else []

    def bucket(selected: list[dict[str, Any]]) -> dict[str, Any]:
        priced = [item for item in selected if item.get("cost_usd") is not None]
        return {
            "cost_usd": round(sum(float(item["cost_usd"]) for item in priced), 6),
            "calls": len(selected),
            "unpriced_calls": len(selected) - len(priced),
            "input_tokens": sum(int(item.get("input_tokens") or 0) for item in selected),
            "cached_input_tokens": sum(
                int(item.get("cached_input_tokens") or 0) for item in selected
            ),
            "output_tokens": sum(int(item.get("output_tokens") or 0) for item in selected),
            "reasoning_tokens": sum(
                int(item.get("reasoning_tokens") or 0) for item in selected
            ),
        }

    first = [item for item in items if item.get("phase") == "first_draft"]
    changes = [item for item in items if item.get("phase") != "first_draft"]
    change_summary = bucket(changes)
    change_summary["revisions"] = sum(
        1
        for item in changes
        if item.get("stage") == "revision" and item.get("succeeded", True)
    )
    return {
        "tracked": bool(items),
        "currency": "USD",
        "pricing_as_of": PRICING_AS_OF,
        "first_draft": bucket(first),
        "changes": change_summary,
        "total": bucket(items),
        "unpriced_models": sorted(
            {str(item.get("model")) for item in items if item.get("cost_usd") is None}
        ),
        "entries": [
            {**item, "label": STAGE_LABELS.get(str(item.get("stage")), item.get("stage"))}
            for item in items
        ],
    }


def pricing_overview(models: Mapping[str, str]) -> dict[str, Any]:
    """Secret-free pricing facts for the /system diagnostics endpoint."""

    from .config import get_settings

    settings = get_settings()
    return {
        "as_of": PRICING_AS_OF,
        "source": PRICING_SOURCE,
        "override_error": settings.model_pricing_error,
        "rates": model_prices(),
        "configured": {
            role: {"model": name, "priced": rate_for(name) is not None}
            for role, name in models.items()
            if name
        },
    }


def parse_pricing_overrides(raw: str) -> tuple[dict[str, dict[str, float]], str | None]:
    """Parse ``MODEL_PRICING_JSON``: {"model": {"input": .., "output": .., ...}}."""

    if not raw.strip():
        return {}, None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"MODEL_PRICING_JSON is not valid JSON: {exc.msg}."
    if not isinstance(payload, dict):
        return {}, "MODEL_PRICING_JSON must be an object keyed by model name."
    result: dict[str, dict[str, float]] = {}
    for name, rate in payload.items():
        if not isinstance(rate, dict):
            return {}, f"MODEL_PRICING_JSON entry for {name!r} must be an object."
        try:
            parsed = {key: float(value) for key, value in rate.items()}
        except (TypeError, ValueError):
            return {}, f"MODEL_PRICING_JSON entry for {name!r} has a non-numeric rate."
        if "per_minute" not in parsed and ("input" not in parsed or "output" not in parsed):
            return {}, (
                f"MODEL_PRICING_JSON entry for {name!r} needs input and output "
                "(or per_minute for audio models)."
            )
        if any(value < 0 for value in parsed.values()):
            return {}, f"MODEL_PRICING_JSON entry for {name!r} has a negative rate."
        result[str(name)] = parsed
    return result, None


def _int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return max(0, int(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
