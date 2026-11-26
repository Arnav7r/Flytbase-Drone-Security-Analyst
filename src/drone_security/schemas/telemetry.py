"""Multi-property and multi-drone telemetry domain schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DroneState(StrEnum):
    """Operational state of a docked autonomous security drone."""

    DOCKED_CHARGING = "DOCKED_CHARGING"
    LAUNCHING = "LAUNCHING"
    PATROL = "PATROL"
    LOITERING_INVESTIGATION = "LOITERING_INVESTIGATION"
    RETURNING_TO_DOCK = "RETURNING_TO_DOCK"
    OFFLINE_FAULT = "OFFLINE_FAULT"


class DockStatus(StrEnum):
    """Physical dock status for the drone."""

    DOCKED = "DOCKED"
    UNDOCKED = "UNDOCKED"
    CHARGING = "CHARGING"
    ERROR = "ERROR"


class GeoPoint(BaseModel):
    """WGS-84 geographic coordinate."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class LocalPoint(BaseModel):
    """Property-local planar coordinates in meters relative to property dock origin."""

    x_m: float
    y_m: float


class ZoneBounds(BaseModel):
    """Axis-aligned local bounding box defining a property zone in meters."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float

    @model_validator(mode="after")
    def validate_bounds(self) -> ZoneBounds:
        if self.min_x >= self.max_x or self.min_y >= self.max_y:
            raise ValueError("ZoneBounds require min_x < max_x and min_y < max_y.")
        return self

    def contains(self, point: LocalPoint) -> bool:
        """Return True if the local point falls inside this zone."""
        return self.min_x <= point.x_m <= self.max_x and self.min_y <= point.y_m <= self.max_y


class ZoneDefinition(BaseModel):
    """Security zone within a monitored property."""

    model_config = ConfigDict(str_strip_whitespace=True)

    zone_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    restricted: bool = False
    restricted_hours: tuple[int, int] | None = None
    bounds: ZoneBounds

    @field_validator("restricted_hours")
    @classmethod
    def validate_hours(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        if value is not None:
            start_hr, end_hr = value
            if not (0 <= start_hr <= 23 and 0 <= end_hr <= 23):
                raise ValueError("restricted_hours entries must be between 0 and 23.")
        return value

    def is_restricted_at(self, timestamp: datetime) -> bool:
        """Evaluate whether this zone is restricted at the given UTC timestamp."""
        if not self.restricted:
            return False
        if self.restricted_hours is None:
            return True
        start_hr, end_hr = self.restricted_hours
        utc_ts = timestamp.replace(tzinfo=UTC) if timestamp.tzinfo is None else timestamp.astimezone(UTC)
        hour = utc_ts.hour
        if start_hr <= end_hr:
            return start_hr <= hour <= end_hr
        return hour >= start_hr or hour <= end_hr


class PropertyDefinition(BaseModel):
    """Monitored property metadata, dock origin, and security zones."""

    model_config = ConfigDict(str_strip_whitespace=True)

    property_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    dock_origin: GeoPoint
    zones: list[ZoneDefinition] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_zones(self) -> PropertyDefinition:
        seen: set[str] = set()
        for zone in self.zones:
            if zone.zone_id in seen:
                raise ValueError(
                    f"Duplicate zone_id '{zone.zone_id}' in property '{self.property_id}'."
                )
            seen.add(zone.zone_id)
        return self


class DroneTelemetry(BaseModel):
    """Validated multi-drone telemetry sample synchronized with property coordinates."""

    model_config = ConfigDict(str_strip_whitespace=True)

    telemetry_id: str = Field(..., min_length=1)
    property_id: str = Field(..., min_length=1)
    drone_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    timestamp: datetime
    elapsed_sec: float = Field(..., ge=0.0)
    drone_state: DroneState
    dock_status: DockStatus
    battery_pct: float = Field(..., ge=0.0, le=100.0)
    altitude_m: float = Field(..., ge=0.0, le=500.0)
    speed_mps: float = Field(..., ge=0.0, le=50.0)
    heading_deg: float = Field(..., ge=0.0, lt=360.0)
    gimbal_pitch_deg: float = Field(..., ge=-90.0, le=30.0)
    location_geo: GeoPoint
    location_local: LocalPoint
    camera_zone: str | None = None
    in_restricted_zone: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_physical_invariants(self) -> DroneTelemetry:
        if self.dock_status in (DockStatus.DOCKED, DockStatus.CHARGING) and self.altitude_m > 1.0:
            raise ValueError(
                f"Drone cannot be {self.dock_status.value} at altitude {self.altitude_m}m."
            )
        if self.drone_state == DroneState.DOCKED_CHARGING and self.speed_mps > 0.5:
            raise ValueError("DOCKED_CHARGING telemetry cannot have speed_mps > 0.5.")
        if self.drone_state == DroneState.DOCKED_CHARGING and self.dock_status == DockStatus.UNDOCKED:
            raise ValueError("DOCKED_CHARGING telemetry cannot have dock_status UNDOCKED.")
        airborne_states = {
            DroneState.LAUNCHING,
            DroneState.PATROL,
            DroneState.LOITERING_INVESTIGATION,
            DroneState.RETURNING_TO_DOCK,
        }
        if self.drone_state in airborne_states and self.dock_status in (
            DockStatus.DOCKED,
            DockStatus.CHARGING,
        ):
            raise ValueError(
                f"Airborne state {self.drone_state.value} is incompatible with dock_status {self.dock_status.value}."
            )
        return self
