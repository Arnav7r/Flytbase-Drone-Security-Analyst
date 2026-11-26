"""Evidence-based security alert rules and alert output schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from drone_security.schemas.telemetry import GeoPoint, LocalPoint
from drone_security.schemas.vision import CertaintyStatus, ObjectCategory


class AlertSeverity(StrEnum):
    """Operational severity levels for generated security alerts."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AlertEventType(StrEnum):
    """Supported deterministic security alert event categories."""

    ZONE_INTRUSION = "zone_intrusion"
    LOITERING = "loitering"
    RECURRING_VISITOR = "recurring_visitor"
    UNATTENDED_OBJECT = "unattended_object"
    TELEMETRY_ANOMALY = "telemetry_anomaly"
    UNCERTAIN_ANOMALY = "uncertain_anomaly"


class AlertRule(BaseModel):
    """Configurable security alert rule loaded from YAML."""

    model_config = ConfigDict(str_strip_whitespace=True)

    rule_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    event_type: AlertEventType
    severity: AlertSeverity
    enabled: bool = True
    cooldown_sec: float = Field(default=60.0, ge=0.0)
    require_confirmed_certainty: bool = True
    require_restricted_zone: bool = False
    zones: list[str] = Field(default_factory=list)
    categories: list[ObjectCategory] = Field(default_factory=list)
    active_hours: tuple[int, int] | None = None
    min_dwell_sec: float | None = Field(default=None, ge=0.0)
    min_recurrences: int | None = Field(default=None, ge=1)
    min_battery_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    description: str = ""

    @field_validator("active_hours")
    @classmethod
    def validate_active_hours(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        if value is not None:
            start_hr, end_hr = value
            if not (0 <= start_hr <= 23 and 0 <= end_hr <= 23):
                raise ValueError("active_hours entries must be between 0 and 23.")
        return value


class SecurityAlert(BaseModel):
    """Evidence-backed security alert tied to exact frames, property, drone, and rule."""

    model_config = ConfigDict(str_strip_whitespace=True)

    alert_id: str = Field(..., min_length=1)
    event_type: AlertEventType
    severity: AlertSeverity
    timestamp: datetime
    property_id: str = Field(..., min_length=1)
    drone_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    location_zone: str = Field(..., min_length=1)
    location_local: LocalPoint
    location_geo: GeoPoint | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    certainty_status: CertaintyStatus
    supporting_frame_ids: list[str] = Field(..., min_length=1)
    rule_id: str = Field(..., min_length=1)
    rule_name: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    entity_id: str | None = None
    track_id: str | None = None

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @field_validator("supporting_frame_ids")
    @classmethod
    def ensure_non_empty_frame_ids(cls, value: list[str]) -> list[str]:
        cleaned = [frame_id.strip() for frame_id in value if frame_id and frame_id.strip()]
        if not cleaned:
            raise ValueError("SecurityAlert requires at least one non-empty supporting_frame_id.")
        return cleaned
