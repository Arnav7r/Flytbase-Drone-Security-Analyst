"""Deterministic multi-drone patrol telemetry generator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from drone_security.exceptions import SimulationScenarioError
from drone_security.ingestion.telemetry_processor import TelemetryProcessor
from drone_security.schemas.telemetry import (
    DockStatus,
    DroneState,
    DroneTelemetry,
    GeoPoint,
    LocalPoint,
    PropertyDefinition,
)

_METERS_PER_DEG_LAT = 111_320.0


@dataclass(frozen=True)
class Waypoint:
    """Patrol waypoint in property-local coordinates with target flight state."""

    x_m: float
    y_m: float
    altitude_m: float
    drone_state: DroneState
    dock_status: DockStatus
    gimbal_pitch_deg: float = -35.0
    transit_sec: float = 10.0
    dwell_sec: float = 0.0


def local_to_geo(origin: GeoPoint, point: LocalPoint) -> GeoPoint:
    """Convert property-local (x_m, y_m) offsets into approximate WGS-84 coordinates."""
    lat_offset = point.y_m / _METERS_PER_DEG_LAT
    cos_lat = max(math.cos(math.radians(origin.lat)), 1e-6)
    lon_offset = point.x_m / (_METERS_PER_DEG_LAT * cos_lat)
    return GeoPoint(
        lat=round(origin.lat + lat_offset, 7),
        lon=round(origin.lon + lon_offset, 7),
    )


def compute_heading_deg(dx: float, dy: float, fallback_deg: float = 0.0) -> float:
    """Compute compass heading in [0.0, 360.0) where 0=North (+Y) and 90=East (+X)."""
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return fallback_deg % 360.0
    angle = math.degrees(math.atan2(dx, dy)) % 360.0
    return round(angle, 2) % 360.0


class TelemetryGenerator:
    """Generates deterministic, physically consistent telemetry streams for docked drones."""

    def __init__(self, processor: TelemetryProcessor) -> None:
        self._processor = processor

    def generate_stream(
        self,
        *,
        property_id: str,
        drone_id: str,
        session_id: str,
        start_time: datetime,
        waypoints: list[Waypoint],
        sample_interval_sec: float = 2.0,
        start_battery_pct: float = 98.0,
        drain_pct_per_min: float = 2.4,
        charge_pct_per_min: float = 1.5,
    ) -> list[DroneTelemetry]:
        """Interpolate waypoints into a validated, zone-mapped DroneTelemetry sequence."""
        if not waypoints:
            raise SimulationScenarioError(
                "Waypoints list cannot be empty when generating telemetry.",
                details={"property_id": property_id, "drone_id": drone_id},
            )
        if sample_interval_sec <= 0:
            raise SimulationScenarioError(
                "sample_interval_sec must be strictly positive.",
                details={"sample_interval_sec": sample_interval_sec},
            )

        prop: PropertyDefinition = self._processor.get_property(property_id)
        records: list[DroneTelemetry] = []
        elapsed = 0.0
        battery = start_battery_pct
        heading = 0.0
        seq = 0

        def emit_sample(
            wp: Waypoint,
            x_m: float,
            y_m: float,
            alt_m: float,
            speed_mps: float,
            current_heading: float,
        ) -> None:
            nonlocal seq
            seq += 1
            local_pt = LocalPoint(x_m=round(x_m, 3), y_m=round(y_m, 3))
            geo_pt = local_to_geo(prop.dock_origin, local_pt)
            ts = start_time + timedelta(seconds=elapsed)
            raw = DroneTelemetry(
                telemetry_id=f"{session_id}-{drone_id}-T{seq:04d}",
                property_id=property_id,
                drone_id=drone_id,
                session_id=session_id,
                timestamp=ts,
                elapsed_sec=round(elapsed, 3),
                drone_state=wp.drone_state,
                dock_status=wp.dock_status,
                battery_pct=round(max(0.0, min(100.0, battery)), 2),
                altitude_m=round(max(0.0, alt_m), 2),
                speed_mps=round(max(0.0, speed_mps), 2),
                heading_deg=current_heading,
                gimbal_pitch_deg=wp.gimbal_pitch_deg,
                location_geo=geo_pt,
                location_local=local_pt,
            )
            records.append(self._processor.validate_and_enrich(raw))

        def update_battery(state: DroneState, dt_sec: float) -> None:
            nonlocal battery
            if state == DroneState.DOCKED_CHARGING:
                battery = min(100.0, battery + (charge_pct_per_min * dt_sec / 60.0))
            else:
                battery = max(0.0, battery - (drain_pct_per_min * dt_sec / 60.0))

        prev = waypoints[0]
        emit_sample(prev, prev.x_m, prev.y_m, prev.altitude_m, 0.0, heading)

        if prev.dwell_sec > 0:
            dwell_steps = max(1, int(round(prev.dwell_sec / sample_interval_sec)))
            dt = prev.dwell_sec / dwell_steps
            for _ in range(dwell_steps):
                elapsed += dt
                update_battery(prev.drone_state, dt)
                emit_sample(prev, prev.x_m, prev.y_m, prev.altitude_m, 0.0, heading)

        for target in waypoints[1:]:
            steps = max(1, int(round(target.transit_sec / sample_interval_sec)))
            dt = target.transit_sec / steps
            dx = target.x_m - prev.x_m
            dy = target.y_m - prev.y_m
            dz = target.altitude_m - prev.altitude_m
            dist_3d = math.sqrt(dx * dx + dy * dy + dz * dz)
            speed = dist_3d / target.transit_sec if target.transit_sec > 0 else 0.0
            heading = compute_heading_deg(dx, dy, fallback_deg=heading)

            for step_idx in range(1, steps + 1):
                frac = step_idx / steps
                elapsed += dt
                interp_alt = prev.altitude_m + dz * frac
                is_final_touchdown = (
                    step_idx == steps
                    and target.dock_status in (DockStatus.DOCKED, DockStatus.CHARGING)
                    and interp_alt <= 0.5
                )
                step_wp = target
                if (
                    target.dock_status in (DockStatus.DOCKED, DockStatus.CHARGING)
                    and not is_final_touchdown
                ):
                    step_wp = Waypoint(
                        x_m=target.x_m,
                        y_m=target.y_m,
                        altitude_m=interp_alt,
                        drone_state=DroneState.RETURNING_TO_DOCK,
                        dock_status=DockStatus.UNDOCKED,
                        gimbal_pitch_deg=target.gimbal_pitch_deg,
                    )
                update_battery(step_wp.drone_state, dt)
                emit_sample(
                    step_wp,
                    prev.x_m + dx * frac,
                    prev.y_m + dy * frac,
                    interp_alt,
                    speed if step_idx < steps or target.dwell_sec == 0 else 0.0,
                    heading,
                )

            if target.dwell_sec > 0:
                dwell_steps = max(1, int(round(target.dwell_sec / sample_interval_sec)))
                dwell_dt = target.dwell_sec / dwell_steps
                for _ in range(dwell_steps):
                    elapsed += dwell_dt
                    update_battery(target.drone_state, dwell_dt)
                    emit_sample(
                        target,
                        target.x_m,
                        target.y_m,
                        target.altitude_m,
                        0.0,
                        heading,
                    )
            prev = target

        return records
