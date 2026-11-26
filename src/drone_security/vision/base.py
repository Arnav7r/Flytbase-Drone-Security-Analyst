"""VLM-independent VisionAnalyzer abstraction, certainty gating, and frame caching."""

from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path

import numpy as np

from drone_security.schemas.ingestion import FramePacket
from drone_security.schemas.vision import (
    CertaintyStatus,
    FrameAnalysis,
    FrameQuality,
    VisibilityCondition,
)


def compute_frame_digest(
    *,
    image_bgr: np.ndarray | None = None,
    image_path: Path | None = None,
) -> str | None:
    """Compute a deterministic SHA-256 digest for image deduplication across identical frames."""
    if image_bgr is not None and isinstance(image_bgr, np.ndarray) and image_bgr.size > 0:
        hasher = hashlib.sha256()
        hasher.update(str(image_bgr.shape).encode("utf-8"))
        hasher.update(image_bgr.dtype.str.encode("utf-8"))
        hasher.update(image_bgr.tobytes())
        return hasher.hexdigest()
    if image_path is not None and image_path.exists() and image_path.is_file():
        return hashlib.sha256(image_path.read_bytes()).hexdigest()
    return None


def classify_certainty(
    confidence: float,
    visibility: VisibilityCondition,
    frame_quality: FrameQuality | None,
    *,
    certainty_threshold: float = 0.65,
    model_flagged_uncertain: bool = False,
    model_uncertainty_reason: str | None = None,
) -> tuple[CertaintyStatus, str | None]:
    """Deterministically separate confirmed detections from uncertain visual descriptions."""
    reasons: list[str] = []
    if model_flagged_uncertain:
        reasons.append(model_uncertainty_reason or "model_flagged_uncertain")
    if visibility != VisibilityCondition.CLEAR:
        reasons.append(f"visibility:{visibility.value}")
    if frame_quality is not None:
        if frame_quality.is_blurry:
            reasons.append(f"blurry_frame(var={frame_quality.blur_laplacian_var:.1f})")
        if frame_quality.is_low_light:
            reasons.append(f"low_light(mean={frame_quality.brightness_mean:.1f})")
    if confidence < certainty_threshold:
        reasons.append(
            f"uncalibrated_score_below_threshold({confidence:.2f}<{certainty_threshold:.2f})"
        )

    if reasons:
        return CertaintyStatus.UNCERTAIN, "; ".join(reasons)
    return CertaintyStatus.CONFIRMED, None


class VisionAnalyzer(ABC):
    """Abstract VLM-independent perception interface with bounded frame-content caching."""

    def __init__(
        self,
        *,
        certainty_threshold: float = 0.65,
        enable_cache: bool = True,
        cache_max_size: int = 256,
    ) -> None:
        self._certainty_threshold = certainty_threshold
        self._enable_cache = enable_cache
        self._cache_max_size = max(1, cache_max_size)
        self._cache: OrderedDict[tuple[str, str, str], FrameAnalysis] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short identifier for this vision provider (e.g., 'gemini', 'simulation')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model identifier (e.g., 'gemini-3.8-flash')."""

    @property
    def certainty_threshold(self) -> float:
        """Threshold below which raw model scores are downgraded to uncertain."""
        return self._certainty_threshold

    @property
    def cache_hits(self) -> int:
        """Number of identical frames served from cache."""
        return self._cache_hits

    @property
    def cache_misses(self) -> int:
        """Number of uncached frames analyzed."""
        return self._cache_misses

    def clear_cache(self) -> None:
        """Clear cached frame analysis entries and reset counters."""
        self._cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    def analyze_frame(
        self,
        frame_packet: FramePacket,
        *,
        image_bgr: np.ndarray | None = None,
    ) -> FrameAnalysis:
        """Analyze a single FramePacket, reusing cached results for identical frame contents."""
        frame = frame_packet.frame
        digest = (
            compute_frame_digest(image_bgr=image_bgr, image_path=frame.image_path)
            if self._enable_cache
            else None
        )
        cache_key = (digest, self.provider_name, self.model_name) if digest else None

        if cache_key is not None and cache_key in self._cache:
            self._cache_hits += 1
            self._cache.move_to_end(cache_key)
            cached = self._cache[cache_key]
            rebound_detections = [
                det.model_copy(update={"supporting_frame_ids": [frame.frame_id]})
                for det in cached.detections
            ]
            return cached.model_copy(
                update={
                    "frame_id": frame.frame_id,
                    "property_id": frame.property_id,
                    "drone_id": frame.drone_id,
                    "session_id": frame.session_id,
                    "frame_index": frame.frame_index,
                    "timestamp": frame.timestamp,
                    "camera_zone": frame_packet.telemetry.camera_zone
                    if frame_packet.telemetry
                    else None,
                    "frame_quality": frame.quality,
                    "detections": rebound_detections,
                    "supporting_frame_ids": [frame.frame_id],
                    "cache_hit": True,
                    "analysis_latency_ms": 0.0,
                }
            )

        self._cache_misses += 1
        started = time.perf_counter()
        analysis = self._analyze_uncached(frame_packet, image_bgr=image_bgr)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

        # Enforce invariant metadata & evidence preservation across all providers
        enforced_detections = [
            det.model_copy(
                update={
                    "confidence_is_calibrated": False,
                    "supporting_frame_ids": det.supporting_frame_ids or [frame.frame_id],
                }
            )
            for det in analysis.detections
        ]
        finalized = analysis.model_copy(
            update={
                "frame_id": frame.frame_id,
                "property_id": frame.property_id,
                "drone_id": frame.drone_id,
                "session_id": frame.session_id,
                "frame_index": frame.frame_index,
                "timestamp": frame.timestamp,
                "provider_name": self.provider_name,
                "model_name": self.model_name,
                "camera_zone": (
                    frame_packet.telemetry.camera_zone
                    if frame_packet.telemetry
                    else analysis.camera_zone
                ),
                "frame_quality": frame.quality,
                "detections": enforced_detections,
                "supporting_frame_ids": analysis.supporting_frame_ids or [frame.frame_id],
                "cache_hit": False,
                "analysis_latency_ms": analysis.analysis_latency_ms
                if analysis.analysis_latency_ms is not None
                else elapsed_ms,
            }
        )

        if cache_key is not None:
            self._cache[cache_key] = finalized
            if len(self._cache) > self._cache_max_size:
                self._cache.popitem(last=False)

        return finalized

    def analyze_batch(
        self,
        packets: list[FramePacket],
        *,
        images_by_frame_id: dict[str, np.ndarray] | None = None,
    ) -> list[FrameAnalysis]:
        """Analyze a sequence of FramePackets sequentially."""
        images = images_by_frame_id or {}
        return [
            self.analyze_frame(pkt, image_bgr=images.get(pkt.frame.frame_id))
            for pkt in packets
        ]

    @abstractmethod
    def _analyze_uncached(
        self,
        frame_packet: FramePacket,
        *,
        image_bgr: np.ndarray | None = None,
    ) -> FrameAnalysis:
        """Provider-specific inference returning a validated FrameAnalysis."""
