"""Video ingestion, frame quality, synchronization, and synthetic artifact schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from drone_security.schemas.telemetry import DroneTelemetry
from drone_security.schemas.vision import (
    BoundingBox,
    FrameQuality,
    ObjectCategory,
    VisibilityCondition,
)


class VideoFormat(StrEnum):
    """Supported surveillance video container formats."""

    MP4 = "mp4"
    AVI = "avi"


class SyncStatus(StrEnum):
    """Synchronization outcome between an extracted video frame and telemetry."""

    MATCHED = "matched"
    UNMATCHED = "unmatched"


class SamplingConfig(BaseModel):
    """Configurable frame extraction, quality thresholds, and motion sampling options."""

    interval_sec: float | None = Field(default=1.0, gt=0.0)
    sample_every_n_frames: int | None = Field(default=None, ge=1)
    motion_threshold: float | None = Field(default=None, ge=0.0, le=255.0)
    max_frames: int | None = Field(default=None, ge=1)
    blur_threshold: float = Field(default=55.0, ge=0.0)
    low_light_threshold: float = Field(default=55.0, ge=0.0, le=255.0)
    save_frames: bool = True
    skip_corrupt_frames: bool = True

    @model_validator(mode="after")
    def validate_sampling_strategy(self) -> SamplingConfig:
        if (
            self.interval_sec is None
            and self.sample_every_n_frames is None
            and self.motion_threshold is None
        ):
            raise ValueError(
                "At least one of interval_sec, sample_every_n_frames, or motion_threshold must be set."
            )
        return self


class VideoMetadata(BaseModel):
    """Container and stream metadata extracted from a surveillance video."""

    video_path: Path
    video_format: VideoFormat
    fps: float = Field(..., gt=0.0)
    total_frames: int = Field(..., ge=1)
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)
    duration_sec: float = Field(..., ge=0.0)


class ExtractedFrame(BaseModel):
    """Sampled surveillance frame tagged with property, drone, session, and quality metrics."""

    model_config = ConfigDict(str_strip_whitespace=True)

    frame_id: str = Field(..., min_length=1)
    property_id: str = Field(..., min_length=1)
    drone_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    frame_index: int = Field(..., ge=0)
    timestamp: datetime
    elapsed_sec: float = Field(..., ge=0.0)
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)
    image_path: Path | None = None
    quality: FrameQuality
    motion_score: float = Field(default=0.0, ge=0.0)
    sampled_reason: str = Field(default="interval", min_length=1)

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class FramePacket(BaseModel):
    """Time-aligned pair of an extracted video frame and its matching drone telemetry."""

    frame: ExtractedFrame
    telemetry: DroneTelemetry | None = None
    sync_status: SyncStatus
    time_offset_ms: float | None = None

    @model_validator(mode="after")
    def validate_identity_alignment(self) -> FramePacket:
        if self.telemetry is not None:
            if self.telemetry.property_id != self.frame.property_id:
                raise ValueError(
                    f"Property mismatch: frame={self.frame.property_id}, "
                    f"telemetry={self.telemetry.property_id}."
                )
            if self.telemetry.drone_id != self.frame.drone_id:
                raise ValueError(
                    f"Drone mismatch: frame={self.frame.drone_id}, "
                    f"telemetry={self.telemetry.drone_id}."
                )
        if self.sync_status == SyncStatus.MATCHED and self.telemetry is None:
            raise ValueError("SyncStatus.MATCHED requires a non-null telemetry record.")
        return self


class VideoIngestionResult(BaseModel):
    """Complete extraction summary for a single video stream."""

    metadata: VideoMetadata
    frames: list[ExtractedFrame] = Field(default_factory=list)
    skipped_corrupt_frames: int = Field(default=0, ge=0)


class SyntheticActorManifestEntry(BaseModel):
    """Ground-truth actor presence rendered into a specific synthetic frame."""

    model_config = ConfigDict(str_strip_whitespace=True)

    frame_index: int = Field(..., ge=0)
    property_id: str | None = None
    drone_id: str | None = None
    elapsed_sec: float = Field(..., ge=0.0)
    timestamp: datetime
    actor_id: str = Field(..., min_length=1)
    category: ObjectCategory
    sub_label: str = Field(..., min_length=1)
    dominant_color: str = Field(..., min_length=1)
    appearance_descriptors: list[str] = Field(default_factory=list)
    zone_id: str = Field(..., min_length=1)
    bbox: BoundingBox
    activity: str = Field(..., min_length=1)
    visibility: VisibilityCondition = VisibilityCondition.CLEAR
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class SyntheticVideoArtifact(BaseModel):
    """Output manifest from synthetic surveillance video generation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    property_id: str = Field(..., min_length=1)
    drone_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    video_path: Path
    video_format: VideoFormat
    fps: float = Field(..., gt=0.0)
    total_frames: int = Field(..., ge=1)
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)
    start_time: datetime
    expected_actors: list[SyntheticActorManifestEntry] = Field(default_factory=list)

    @field_validator("start_time")
    @classmethod
    def ensure_utc_start_time(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
