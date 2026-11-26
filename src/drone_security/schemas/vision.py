"""Vision analysis schemas enforcing structured outputs and epistemic certainty."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ObjectCategory(StrEnum):
    """Canonical coarse object categories detected in security imagery."""

    PERSON = "person"
    VEHICLE = "vehicle"
    PACKAGE = "package"
    ANIMAL = "animal"
    DRONE = "drone"
    UNKNOWN = "unknown"


class CertaintyStatus(StrEnum):
    """Distinguishes confirmed detections from uncertain visual descriptions."""

    CONFIRMED = "confirmed"
    UNCERTAIN = "uncertain"


class VisibilityCondition(StrEnum):
    """Visual clarity condition reported for a single detection."""

    CLEAR = "clear"
    PARTIAL = "partial"
    OCCLUDED = "occluded"
    LOW_LIGHT = "low_light"


class BoundingBox(BaseModel):
    """Normalized image bounding box [ymin, xmin, ymax, xmax] in [0.0, 1.0]."""

    ymin: float = Field(..., ge=0.0, le=1.0)
    xmin: float = Field(..., ge=0.0, le=1.0)
    ymax: float = Field(..., ge=0.0, le=1.0)
    xmax: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_order(self) -> BoundingBox:
        if self.ymin >= self.ymax or self.xmin >= self.xmax:
            raise ValueError("BoundingBox requires ymin < ymax and xmin < xmax.")
        return self

    @property
    def centroid(self) -> tuple[float, float]:
        """Normalized (cx, cy) box center."""
        return ((self.xmin + self.xmax) / 2.0, (self.ymin + self.ymax) / 2.0)

    @property
    def area(self) -> float:
        """Normalized area in [0.0, 1.0]."""
        return (self.ymax - self.ymin) * (self.xmax - self.xmin)

    @property
    def aspect_ratio(self) -> float:
        """Width-to-height ratio."""
        height = self.ymax - self.ymin
        width = self.xmax - self.xmin
        return width / height


class RawDetection(BaseModel):
    """Frame-local VLM/detector observation. Intentionally omits persistent track/entity IDs."""

    model_config = ConfigDict(str_strip_whitespace=True)

    category: ObjectCategory
    sub_label: str = Field(..., min_length=1, description="Fine-grained visual descriptor, e.g. 'sedan'.")
    dominant_color: str | None = Field(default=None, description="Normalized dominant color if visible.")
    appearance_descriptors: list[str] = Field(default_factory=list)
    activity: str = Field(..., min_length=1)
    bbox: BoundingBox
    confidence: float = Field(..., ge=0.0, le=1.0)
    visibility: VisibilityCondition = VisibilityCondition.CLEAR
    certainty_status: CertaintyStatus = CertaintyStatus.CONFIRMED
    uncertainty_reason: str | None = None
    confidence_is_calibrated: bool = Field(
        default=False,
        description="Explicitly records that model confidence is not a calibrated probability.",
    )
    supporting_frame_ids: list[str] = Field(
        default_factory=list,
        description="Evidence frame IDs supporting this visual observation.",
    )


class FrameQuality(BaseModel):
    """Deterministic image quality metrics computed prior to vision inference."""

    blur_laplacian_var: float = Field(..., ge=0.0)
    brightness_mean: float = Field(..., ge=0.0, le=255.0)
    is_blurry: bool = False
    is_low_light: bool = False


class FrameAnalysis(BaseModel):
    """Structured per-frame perception record scoped to a specific property and drone."""

    model_config = ConfigDict(str_strip_whitespace=True)

    frame_id: str = Field(..., min_length=1)
    property_id: str = Field(..., min_length=1)
    drone_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    frame_index: int = Field(..., ge=0)
    timestamp: datetime
    provider_name: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    scene_summary: str = Field(..., min_length=1)
    camera_zone: str | None = None
    detections: list[RawDetection] = Field(default_factory=list)
    frame_quality: FrameQuality | None = None
    supporting_frame_ids: list[str] = Field(default_factory=list)
    cache_hit: bool = False
    analysis_latency_ms: float | None = Field(default=None, ge=0.0)

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
