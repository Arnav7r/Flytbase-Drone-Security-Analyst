"""Cross-frame tracking and multi-signal vehicle/object re-identification schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from drone_security.schemas.telemetry import DroneTelemetry, LocalPoint
from drone_security.schemas.vision import (
    BoundingBox,
    CertaintyStatus,
    FrameAnalysis,
    ObjectCategory,
)


class TrackLifecycleState(StrEnum):
    """Lifecycle status of a short-term per-drone object track."""

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"


class ReIDStatus(StrEnum):
    """Confidence tier for recurring-object association; avoids unverified identity claims."""

    CONFIRMED_MATCH = "confirmed_match"
    TENTATIVE_MATCH = "tentative_match"
    UNCONFIRMED_NEW = "unconfirmed_new"


class ReIDSignalBreakdown(BaseModel):
    """Explicit similarity scores across the 8 required Re-ID evidence dimensions."""

    category_score: float = Field(..., ge=0.0, le=1.0)
    dominant_color_score: float = Field(..., ge=0.0, le=1.0)
    appearance_score: float = Field(..., ge=0.0, le=1.0)
    bbox_geometry_score: float = Field(..., ge=0.0, le=1.0)
    centroid_proximity_score: float = Field(..., ge=0.0, le=1.0)
    temporal_plausibility_score: float = Field(..., ge=0.0, le=1.0)
    telemetry_location_score: float = Field(..., ge=0.0, le=1.0)


class TrackedObject(BaseModel):
    """Frame detection enriched with deterministic track_id, entity_id, and Re-ID evidence."""

    model_config = ConfigDict(str_strip_whitespace=True)

    track_id: str = Field(..., min_length=1)
    entity_id: str = Field(..., min_length=1)
    property_id: str = Field(..., min_length=1)
    drone_id: str = Field(..., min_length=1)
    frame_id: str = Field(..., min_length=1)
    timestamp: datetime
    category: ObjectCategory
    sub_label: str = Field(..., min_length=1)
    dominant_color: str | None = None
    appearance_descriptors: list[str] = Field(default_factory=list)
    bbox: BoundingBox
    centroid: tuple[float, float]
    telemetry_location: LocalPoint
    camera_zone: str | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    certainty_status: CertaintyStatus
    reid_status: ReIDStatus = ReIDStatus.UNCONFIRMED_NEW
    reid_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reid_signals: ReIDSignalBreakdown | None = None
    track_state: TrackLifecycleState = TrackLifecycleState.TENTATIVE
    dwell_frames: int = Field(default=1, ge=1)
    dwell_sec: float = Field(default=0.0, ge=0.0)
    supporting_frame_ids: list[str] = Field(default_factory=list)

    @field_validator("centroid")
    @classmethod
    def validate_normalized_centroid(cls, value: tuple[float, float]) -> tuple[float, float]:
        cx, cy = value
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            raise ValueError("TrackedObject centroid coordinates must be normalized in [0.0, 1.0].")
        return value

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class EntityProfile(BaseModel):
    """Persistent recurring-object profile across frames and drones on a property."""

    model_config = ConfigDict(str_strip_whitespace=True)

    entity_id: str = Field(..., min_length=1)
    property_id: str = Field(..., min_length=1)
    category: ObjectCategory
    descriptive_label: str = Field(..., min_length=1)
    dominant_color: str | None = None
    appearance_descriptors: list[str] = Field(default_factory=list)
    first_seen_ts: datetime
    last_seen_ts: datetime
    seen_by_drones: list[str] = Field(default_factory=list)
    sighting_count: int = Field(default=1, ge=1)
    last_camera_zone: str | None = None
    last_location_local: LocalPoint | None = None
    identity_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reid_status: ReIDStatus = ReIDStatus.UNCONFIRMED_NEW
    supporting_frame_ids: list[str] = Field(default_factory=list)

    @field_validator("first_seen_ts", "last_seen_ts")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_chronology(self) -> EntityProfile:
        if self.first_seen_ts > self.last_seen_ts:
            raise ValueError("EntityProfile requires first_seen_ts <= last_seen_ts.")
        return self


class ContextualizedFrame(BaseModel):
    """Frame analysis enriched with cross-frame tracking, Re-ID, and temporal context."""

    model_config = ConfigDict(str_strip_whitespace=True)

    frame_id: str = Field(..., min_length=1)
    property_id: str = Field(..., min_length=1)
    drone_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    frame_index: int = Field(..., ge=0)
    timestamp: datetime
    camera_zone: str | None = None
    telemetry: DroneTelemetry | None = None
    frame_analysis: FrameAnalysis
    tracked_objects: list[TrackedObject] = Field(default_factory=list)
    lost_track_ids: list[str] = Field(default_factory=list)
    active_entities: list[EntityProfile] = Field(default_factory=list)
    sliding_window_summary: str = ""

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
