"""Factory for constructing configured VisionAnalyzer providers via dependency injection."""

from __future__ import annotations

from typing import Any

from drone_security.config import AppSettings, VLMConfig, load_settings
from drone_security.exceptions import ConfigurationError
from drone_security.schemas.ingestion import SyntheticVideoArtifact
from drone_security.vision.base import VisionAnalyzer
from drone_security.vision.gemini_vision_provider import GeminiVisionProvider
from drone_security.vision.sim_vision_provider import SimulationVisionProvider


def create_vision_analyzer(
    settings: AppSettings | None = None,
    *,
    vlm_config: VLMConfig | None = None,
    provider_override: str | None = None,
    fallback_api_key: str | None = None,
    gemini_client: Any | None = None,
    artifact: SyntheticVideoArtifact | None = None,
    scenario_id: str | None = None,
) -> VisionAnalyzer:
    """Instantiate the configured VisionAnalyzer ('simulation' or 'gemini')."""
    resolved_settings = settings or load_settings()
    cfg = vlm_config or resolved_settings.vlm
    provider = (provider_override or cfg.provider).lower()
    shared_key = (
        fallback_api_key if fallback_api_key is not None else resolved_settings.gemini_api_key
    )

    if provider == "simulation":
        if artifact is not None:
            return SimulationVisionProvider.from_artifact(
                artifact,
                certainty_threshold=cfg.certainty_threshold,
                enable_cache=cfg.enable_frame_cache,
            )
        return SimulationVisionProvider(
            certainty_threshold=cfg.certainty_threshold,
            enable_cache=cfg.enable_frame_cache,
            cache_max_size=cfg.frame_cache_size,
            scenario_id=scenario_id,
        )

    if provider == "gemini":
        if gemini_client is None:
            # Validate API key resolution upfront unless a test client is injected
            cfg.model_copy(update={"provider": "gemini"}).resolve_api_key(shared_key)
        return GeminiVisionProvider(
            cfg,
            fallback_api_key=shared_key,
            client=gemini_client,
        )

    raise ConfigurationError(
        f"Unsupported VLM provider '{provider}'. Expected 'simulation' or 'gemini'.",
        details={"provider": provider},
    )
