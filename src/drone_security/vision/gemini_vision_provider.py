"""Gemini VLM vision provider using the official Google Gen AI SDK and structured JSON."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from drone_security.config import VLMConfig
from drone_security.exceptions import ConfigurationError, VisionProviderError
from drone_security.logging_utils import get_logger
from drone_security.schemas.ingestion import FramePacket
from drone_security.schemas.vision import (
    BoundingBox,
    FrameAnalysis,
    ObjectCategory,
    RawDetection,
    VisibilityCondition,
)
from drone_security.vision.base import VisionAnalyzer, classify_certainty
from drone_security.vision.prompts import VLM_SYSTEM_INSTRUCTION, build_frame_prompt

logger = get_logger(__name__)

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class _GeminiBBox(BaseModel):
    """Normalized bounding box schema passed to Gemini structured outputs."""

    ymin: float = Field(..., ge=0.0, le=1.0)
    xmin: float = Field(..., ge=0.0, le=1.0)
    ymax: float = Field(..., ge=0.0, le=1.0)
    xmax: float = Field(..., ge=0.0, le=1.0)


class _GeminiDetection(BaseModel):
    """Frame-local VLM detection payload without persistent identity fields."""

    model_config = ConfigDict(extra="ignore")

    category: ObjectCategory
    sub_label: str = Field(..., min_length=1)
    dominant_color: str | None = None
    appearance_descriptors: list[str] = Field(default_factory=list)
    activity: str = Field(..., min_length=1)
    bbox: _GeminiBBox
    visual_score: float = Field(..., ge=0.0, le=1.0)
    visibility: VisibilityCondition = VisibilityCondition.CLEAR
    is_uncertain: bool = False
    uncertainty_reason: str | None = None


class _GeminiFramePayload(BaseModel):
    """Top-level structured JSON response contract expected from Gemini."""

    model_config = ConfigDict(extra="ignore")

    scene_summary: str = Field(..., min_length=1)
    detections: list[_GeminiDetection] = Field(default_factory=list)


def _encode_frame_jpeg(frame_packet: FramePacket, image_bgr: np.ndarray | None) -> bytes:
    """Resolve JPEG bytes from an in-memory BGR array or the extracted frame snapshot."""
    if image_bgr is not None and isinstance(image_bgr, np.ndarray) and image_bgr.size > 0:
        ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise VisionProviderError(
                "Failed to JPEG-encode in-memory frame for Gemini inference.",
                details={"frame_id": frame_packet.frame.frame_id},
            )
        return buf.tobytes()

    img_path = frame_packet.frame.image_path
    if img_path is not None and img_path.exists() and img_path.is_file():
        return img_path.read_bytes()

    raise VisionProviderError(
        f"No image buffer or readable image_path available for frame '{frame_packet.frame.frame_id}'.",
        details={"frame_id": frame_packet.frame.frame_id, "image_path": str(img_path)},
    )


def _is_retryable_exception(exc: Exception) -> bool:
    """Determine whether an API/network exception is transient and eligible for retry."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in _RETRYABLE_STATUS_CODES:
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        return isinstance(code, int) and code in _RETRYABLE_STATUS_CODES
    return False


class GeminiVisionProvider(VisionAnalyzer):
    """Gemini-backed VisionAnalyzer enforcing structured JSON outputs and certainty gating."""

    def __init__(
        self,
        config: VLMConfig,
        *,
        fallback_api_key: str | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            certainty_threshold=config.certainty_threshold,
            enable_cache=config.enable_frame_cache,
            cache_max_size=config.frame_cache_size,
        )
        self._config = config
        self._sleep_fn = sleep_fn

        if client is not None:
            self._client = client
        else:
            api_key = (config.api_key or fallback_api_key or "").strip()
            if not api_key:
                raise ConfigurationError(
                    "GeminiVisionProvider requires GEMINI_VLM_API_KEY or GEMINI_API_KEY.",
                    details={"model_name": config.model_name},
                )
            timeout_ms = max(1000, int(config.timeout_sec * 1000))
            self._client = genai.Client(
                api_key=api_key,
                http_options=genai_types.HttpOptions(timeout=timeout_ms),
            )

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._config.model_name

    def _call_with_retry(self, img_bytes: bytes, prompt: str, frame_id: str) -> str:
        """Invoke Gemini generate_content with exponential backoff for transient errors."""
        gen_config = genai_types.GenerateContentConfig(
            system_instruction=VLM_SYSTEM_INSTRUCTION,
            temperature=self._config.temperature,
            max_output_tokens=self._config.max_output_tokens,
            response_mime_type="application/json",
            response_schema=_GeminiFramePayload,
        )
        contents: list[Any] = [
            genai_types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
            prompt,
        ]

        last_exc: Exception | None = None
        max_attempts = self._config.max_retries + 1

        for attempt in range(max_attempts):
            try:
                response = self._client.models.generate_content(
                    model=self._config.model_name,
                    contents=contents,
                    config=gen_config,
                )
                text = getattr(response, "text", None)
                if not text or not str(text).strip():
                    raise VisionProviderError(
                        "Gemini returned an empty response payload.",
                        details={"frame_id": frame_id, "model_name": self._config.model_name},
                    )
                return str(text)
            except VisionProviderError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self._config.max_retries and _is_retryable_exception(exc):
                    delay = min(
                        self._config.retry_max_delay_sec,
                        self._config.retry_base_delay_sec * (2**attempt),
                    )
                    logger.warning(
                        "Transient Gemini vision error; retrying with backoff",
                        extra={
                            "frame_id": frame_id,
                            "attempt": attempt + 1,
                            "max_attempts": max_attempts,
                            "delay_sec": delay,
                            "error": str(exc),
                        },
                    )
                    if delay > 0:
                        self._sleep_fn(delay)
                    continue
                break

        raise VisionProviderError(
            f"Gemini vision inference failed for frame '{frame_id}': {last_exc}",
            details={
                "frame_id": frame_id,
                "model_name": self._config.model_name,
                "error_type": type(last_exc).__name__ if last_exc else "Unknown",
            },
        ) from last_exc

    def _analyze_uncached(
        self,
        frame_packet: FramePacket,
        *,
        image_bgr: np.ndarray | None = None,
    ) -> FrameAnalysis:
        frame = frame_packet.frame
        img_bytes = _encode_frame_jpeg(frame_packet, image_bgr)
        prompt = build_frame_prompt(frame_packet)

        started = time.perf_counter()
        raw_json = self._call_with_retry(img_bytes, prompt, frame.frame_id)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

        try:
            parsed = _GeminiFramePayload.model_validate_json(raw_json)
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            raise VisionProviderError(
                f"Malformed or schema-invalid Gemini JSON response for '{frame.frame_id}': {exc}",
                details={"frame_id": frame.frame_id, "raw_preview": raw_json[:300]},
            ) from exc

        detections: list[RawDetection] = []
        for item in parsed.detections:
            try:
                bbox = BoundingBox(
                    ymin=item.bbox.ymin,
                    xmin=item.bbox.xmin,
                    ymax=item.bbox.ymax,
                    xmax=item.bbox.xmax,
                )
            except ValidationError as exc:
                raise VisionProviderError(
                    f"Gemini returned invalid bounding box for '{frame.frame_id}': {exc}",
                    details={"frame_id": frame.frame_id, "bbox": item.bbox.model_dump()},
                ) from exc

            certainty, reason = classify_certainty(
                item.visual_score,
                item.visibility,
                frame.quality,
                certainty_threshold=self._certainty_threshold,
                model_flagged_uncertain=item.is_uncertain,
                model_uncertainty_reason=item.uncertainty_reason,
            )
            detections.append(
                RawDetection(
                    category=item.category,
                    sub_label=item.sub_label,
                    dominant_color=item.dominant_color,
                    appearance_descriptors=item.appearance_descriptors,
                    activity=item.activity,
                    bbox=bbox,
                    confidence=item.visual_score,
                    visibility=item.visibility,
                    certainty_status=certainty,
                    uncertainty_reason=reason,
                    confidence_is_calibrated=False,
                    supporting_frame_ids=[frame.frame_id],
                )
            )

        return FrameAnalysis(
            frame_id=frame.frame_id,
            property_id=frame.property_id,
            drone_id=frame.drone_id,
            session_id=frame.session_id,
            frame_index=frame.frame_index,
            timestamp=frame.timestamp,
            provider_name=self.provider_name,
            model_name=self.model_name,
            scene_summary=parsed.scene_summary,
            camera_zone=frame_packet.telemetry.camera_zone if frame_packet.telemetry else None,
            detections=detections,
            frame_quality=frame.quality,
            supporting_frame_ids=[frame.frame_id],
            analysis_latency_ms=latency_ms,
        )
