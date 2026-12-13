from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


class Settings:
    def __init__(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        self.data_dir = Path(os.getenv("APP_DATA_DIR", package_root / "data")).resolve()
        self.projects_dir = self.data_dir / "projects"
        self.db_path = self.data_dir / "app.sqlite3"
        self.cors_origins = [
            origin.strip()
            for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
            if origin.strip()
        ]
        self.llm_provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        legacy_model = os.getenv("OPENAI_MODEL", "").strip()
        # The staged workflow uses the inexpensive high-volume model for planning
        # and the balanced model for prose. OPENAI_MODEL remains a deployment-wide
        # compatibility override, so existing installations need no new settings.
        self.openai_model = legacy_model or "gpt-5.6-terra"
        self.openai_planning_model = (
            os.getenv("OPENAI_PLANNING_MODEL", "").strip()
            or legacy_model
            or "gpt-5.6-luna"
        )
        self.openai_authoring_model = (
            os.getenv("OPENAI_AUTHORING_MODEL", "").strip()
            or legacy_model
            or "gpt-5.6-terra"
        )
        reasoning_effort = os.getenv("OPENAI_REASONING_EFFORT", "low").strip().lower()
        self.openai_reasoning_effort = (
            reasoning_effort
            if reasoning_effort in {"none", "low", "medium", "high", "xhigh", "max"}
            else "low"
        )
        try:
            max_transcript_bytes = int(
                os.getenv("OPENAI_MAX_TRANSCRIPT_BYTES", "750000")
            )
        except ValueError:
            max_transcript_bytes = 750000
        self.openai_max_transcript_bytes = max(50000, max_transcript_bytes)
        self.openai_request_timeout_seconds = _float_setting(
            "OPENAI_REQUEST_TIMEOUT_SECONDS", 1800.0, minimum=60.0, maximum=3600.0
        )
        self.visual_review_enabled = os.getenv("VISUAL_REVIEW_ENABLED", "false").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        try:
            visual_frame_width = int(os.getenv("VISUAL_FRAME_MAX_WIDTH", "1280"))
        except ValueError:
            visual_frame_width = 1280
        self.visual_frame_max_width = min(1920, max(640, visual_frame_width))
        self.visual_scene_detection_enabled = os.getenv(
            "VISUAL_SCENE_DETECTION_ENABLED", "true"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.visual_scene_threshold = _float_setting(
            "VISUAL_SCENE_THRESHOLD", 0.035, minimum=0.001, maximum=0.5
        )
        self.visual_scene_sample_interval = _float_setting(
            "VISUAL_SCENE_SAMPLE_INTERVAL", 2.0, minimum=0.25, maximum=10.0
        )
        self.visual_scene_min_spacing = _float_setting(
            "VISUAL_SCENE_MIN_SPACING", 8.0, minimum=1.0, maximum=120.0
        )
        self.visual_max_candidates = _int_setting(
            "VISUAL_MAX_CANDIDATES", 60, minimum=5, maximum=80
        )
        self.visual_review_batch_size = _int_setting(
            "VISUAL_REVIEW_BATCH_SIZE", 8, minimum=1, maximum=12
        )
        # Planning-stage screenshot coverage: scan the recording for screen
        # changes (FFmpeg only, no API cost), share that timeline with the
        # planner, then backfill moments the transcript-only plan missed.
        self.screenshot_coverage_enabled = os.getenv(
            "SCREENSHOT_COVERAGE_ENABLED", "true"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.plan_max_screenshots = _int_setting(
            "PLAN_MAX_SCREENSHOTS", 60, minimum=5, maximum=150
        )
        planning_effort = (
            os.getenv("OPENAI_PLANNING_REASONING_EFFORT", "low").strip().lower()
        )
        self.openai_planning_reasoning_effort = (
            planning_effort
            if planning_effort in {"none", "low", "medium", "high", "xhigh", "max"}
            else "low"
        )
        # Crop screenshots to the shared screen of meeting recordings.
        self.auto_crop_enabled = os.getenv("AUTO_CROP_ENABLED", "true").strip().lower() in {
            "1", "true", "yes", "on",
        }
        # whisper-1 returns segment timestamps (best for screenshot timing) but is
        # deprecated by OpenAI; text-only models such as gpt-transcribe are
        # handled by silence-based chunking instead.
        self.openai_transcription_model = (
            os.getenv("OPENAI_TRANSCRIPTION_MODEL", "").strip() or "whisper-1"
        )
        # Image model for the optional screenshot check (low-detail images).
        self.openai_vision_model = (
            os.getenv("OPENAI_VISION_MODEL", "").strip() or self.openai_planning_model
        )
        # Optional per-model price overrides (USD per 1M tokens), e.g. for an
        # Azure deployment name: {"my-deployment": {"input": 2, "output": 12}}.
        from .usage import parse_pricing_overrides

        (
            self.model_pricing_overrides,
            self.model_pricing_error,
        ) = parse_pricing_overrides(os.getenv("MODEL_PRICING_JSON", ""))
        self.azure_openai_api_key = os.getenv("AZURE_OPENAI_API_KEY", "")
        self.azure_openai_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")
        self.azure_openai_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
        self.azure_openai_api_version = os.getenv(
            "AZURE_OPENAI_API_VERSION", "2024-10-21"
        )


def _float_setting(name: str, default: float, *, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return min(maximum, max(minimum, value))


def _int_setting(name: str, default: int, *, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return min(maximum, max(minimum, value))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.projects_dir.mkdir(parents=True, exist_ok=True)
    return settings
