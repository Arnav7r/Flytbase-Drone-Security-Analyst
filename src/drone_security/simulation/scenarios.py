"""Deterministic simulation scenario definitions for single and multi-drone patrols."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field

from drone_security.exceptions import SimulationScenarioError
from drone_security.ingestion.telemetry_processor import TelemetryProcessor
from drone_security.schemas.telemetry import DockStatus, DroneState, DroneTelemetry
from drone_security.schemas.vision import ObjectCategory, VisibilityCondition
from drone_security.simulation.telemetry_gen import TelemetryGenerator, Waypoint


class SimulatedActorSpec(BaseModel):
    """Ground-truth actor activity timeline used across simulation and evaluation phases."""

    actor_id: str
    category: ObjectCategory
    sub_label: str
    dominant_color: str
    appearance_descriptors: list[str] = Field(default_factory=list)
    zone_id: str
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    activity: str
    visibility: VisibilityCondition = VisibilityCondition.CLEAR
    confidence: float = Field(default=0.92, ge=0.0, le=1.0)


class DroneMissionSpec(BaseModel):
    """Mission definition for a single simulated drone in a scenario."""

    drone_id: str
    start_battery_pct: float = Field(default=98.0, ge=0.0, le=100.0)
    waypoints: list[Waypoint]


class SimulationScenario(BaseModel):
    """Complete deterministic scenario manifest supporting 1 or N drones."""

    scenario_id: str
    name: str
    description: str
    property_id: str
    start_time: datetime
    sample_interval_sec: float = 2.0
    drones: list[DroneMissionSpec]
    actors: list[SimulatedActorSpec] = Field(default_factory=list)
    expected_alert_types: list[str] = Field(default_factory=list)


def _standard_dock_to_patrol_waypoints(
    patrol_points: list[tuple[float, float, float, DroneState, float, float]],
) -> list[Waypoint]:
    """Build a docked -> launch -> patrol -> return -> docked sequence."""
    waypoints = [
        Waypoint(
            x_m=0.0,
            y_m=0.0,
            altitude_m=0.0,
            drone_state=DroneState.DOCKED_CHARGING,
            dock_status=DockStatus.DOCKED,
            gimbal_pitch_deg=0.0,
            transit_sec=0.0,
            dwell_sec=2.0,
        ),
        Waypoint(
            x_m=0.0,
            y_m=0.0,
            altitude_m=18.0,
            drone_state=DroneState.LAUNCHING,
            dock_status=DockStatus.UNDOCKED,
            gimbal_pitch_deg=-30.0,
            transit_sec=4.0,
        ),
    ]
    for x_m, y_m, alt_m, state, transit_sec, dwell_sec in patrol_points:
        waypoints.append(
            Waypoint(
                x_m=x_m,
                y_m=y_m,
                altitude_m=alt_m,
                drone_state=state,
                dock_status=DockStatus.UNDOCKED,
                gimbal_pitch_deg=-40.0,
                transit_sec=transit_sec,
                dwell_sec=dwell_sec,
            )
        )
    waypoints.extend(
        [
            Waypoint(
                x_m=0.0,
                y_m=0.0,
                altitude_m=15.0,
                drone_state=DroneState.RETURNING_TO_DOCK,
                dock_status=DockStatus.UNDOCKED,
                gimbal_pitch_deg=-25.0,
                transit_sec=6.0,
            ),
            Waypoint(
                x_m=0.0,
                y_m=0.0,
                altitude_m=0.0,
                drone_state=DroneState.DOCKED_CHARGING,
                dock_status=DockStatus.DOCKED,
                gimbal_pitch_deg=0.0,
                transit_sec=4.0,
                dwell_sec=2.0,
            ),
        ]
    )
    return waypoints


def build_scenario_registry() -> dict[str, SimulationScenario]:
    """Construct the deterministic Phase 1 scenario catalog."""
    return {
        "normal_delivery": SimulationScenario(
            scenario_id="normal_delivery",
            name="Daytime Authorized Delivery",
            description="Single drone patrols daytime delivery van and courier at MAIN_GATE and LOADING_BAY.",
            property_id="PROP-ALPHA",
            start_time=datetime(2026, 11, 26, 10, 0, 0, tzinfo=UTC),
            sample_interval_sec=2.0,
            drones=[
                DroneMissionSpec(
                    drone_id="DRONE-01",
                    start_battery_pct=99.0,
                    waypoints=_standard_dock_to_patrol_waypoints(
                        [
                            (25.0, 0.0, 20.0, DroneState.PATROL, 6.0, 4.0),
                            (-15.0, 30.0, 22.0, DroneState.PATROL, 8.0, 4.0),
                        ]
                    ),
                )
            ],
            actors=[
                SimulatedActorSpec(
                    actor_id="ACT-VAN-01",
                    category=ObjectCategory.VEHICLE,
                    sub_label="delivery_van",
                    dominant_color="white",
                    appearance_descriptors=["box_van", "commercial_side_panel"],
                    zone_id="MAIN_GATE",
                    start_sec=6.0,
                    end_sec=18.0,
                    activity="entering_gate_and_parking",
                ),
                SimulatedActorSpec(
                    actor_id="ACT-COURIER-01",
                    category=ObjectCategory.PERSON,
                    sub_label="courier",
                    dominant_color="yellow",
                    appearance_descriptors=["high_vis_vest", "carrying_parcel"],
                    zone_id="LOADING_BAY",
                    start_sec=18.0,
                    end_sec=28.0,
                    activity="delivering_package",
                ),
            ],
            expected_alert_types=[],
        ),
        "night_perimeter_intrusion": SimulationScenario(
            scenario_id="night_perimeter_intrusion",
            name="After-Hours Perimeter Intrusion",
            description="Single drone detects confirmed intruder inside PERIMETER_FENCE at 23:15 UTC.",
            property_id="PROP-ALPHA",
            start_time=datetime(2026, 11, 26, 23, 15, 0, tzinfo=UTC),
            sample_interval_sec=2.0,
            drones=[
                DroneMissionSpec(
                    drone_id="DRONE-01",
                    start_battery_pct=95.0,
                    waypoints=_standard_dock_to_patrol_waypoints(
                        [
                            (30.0, 25.0, 20.0, DroneState.PATROL, 6.0, 2.0),
                            (65.0, 15.0, 18.0, DroneState.LOITERING_INVESTIGATION, 8.0, 10.0),
                        ]
                    ),
                )
            ],
            actors=[
                SimulatedActorSpec(
                    actor_id="ACT-INTRUDER-01",
                    category=ObjectCategory.PERSON,
                    sub_label="person",
                    dominant_color="black",
                    appearance_descriptors=["dark_hoodie", "backpack"],
                    zone_id="PERIMETER_FENCE",
                    start_sec=14.0,
                    end_sec=32.0,
                    activity="loitering_near_fence",
                    confidence=0.91,
                )
            ],
            expected_alert_types=["zone_intrusion", "loitering"],
        ),
        "recurring_vehicle_recon": SimulationScenario(
            scenario_id="recurring_vehicle_recon",
            name="Recurring Dark-Blue Sedan",
            description="Dark-blue sedan appears repeatedly near MAIN_GATE, DRIVEWAY, and PERIMETER_FENCE with departure gaps.",
            property_id="PROP-ALPHA",
            start_time=datetime(2026, 11, 26, 22, 30, 0, tzinfo=UTC),
            sample_interval_sec=2.0,
            drones=[
                DroneMissionSpec(
                    drone_id="DRONE-01",
                    start_battery_pct=97.0,
                    waypoints=_standard_dock_to_patrol_waypoints(
                        [
                            (25.0, 0.0, 20.0, DroneState.PATROL, 6.0, 4.0),
                            (35.0, 28.0, 20.0, DroneState.PATROL, 10.0, 4.0),
                            (60.0, 10.0, 20.0, DroneState.LOITERING_INVESTIGATION, 10.0, 6.0),
                        ]
                    ),
                )
            ],
            actors=[
                SimulatedActorSpec(
                    actor_id="ACT-SEDAN-01",
                    category=ObjectCategory.VEHICLE,
                    sub_label="sedan",
                    dominant_color="dark_blue",
                    appearance_descriptors=["4_door_sedan", "silver_wheels"],
                    zone_id="MAIN_GATE",
                    start_sec=6.0,
                    end_sec=12.0,
                    activity="slow_pass_by_gate",
                    confidence=0.90,
                ),
                SimulatedActorSpec(
                    actor_id="ACT-SEDAN-01",
                    category=ObjectCategory.VEHICLE,
                    sub_label="sedan",
                    dominant_color="dark_blue",
                    appearance_descriptors=["4_door_sedan", "silver_wheels"],
                    zone_id="DRIVEWAY",
                    start_sec=22.0,
                    end_sec=26.0,
                    activity="reversing_along_driveway",
                    confidence=0.88,
                ),
                SimulatedActorSpec(
                    actor_id="ACT-SEDAN-01",
                    category=ObjectCategory.VEHICLE,
                    sub_label="sedan",
                    dominant_color="dark_blue",
                    appearance_descriptors=["4_door_sedan", "silver_wheels"],
                    zone_id="PERIMETER_FENCE",
                    start_sec=36.0,
                    end_sec=42.0,
                    activity="stationary_near_fence",
                    confidence=0.89,
                ),
            ],
            expected_alert_types=["zone_intrusion", "recurring_visitor"],
        ),
        "low_light_uncertain_sighting": SimulationScenario(
            scenario_id="low_light_uncertain_sighting",
            name="Low-Light Uncertain Anomaly",
            description="Degraded low-light frame at LOADING_BAY produces an uncertain visual description.",
            property_id="PROP-ALPHA",
            start_time=datetime(2026, 11, 26, 2, 10, 0, tzinfo=UTC),
            sample_interval_sec=2.0,
            drones=[
                DroneMissionSpec(
                    drone_id="DRONE-01",
                    start_battery_pct=90.0,
                    waypoints=_standard_dock_to_patrol_waypoints(
                        [
                            (-20.0, 35.0, 22.0, DroneState.LOITERING_INVESTIGATION, 6.0, 6.0),
                        ]
                    ),
                )
            ],
            actors=[
                SimulatedActorSpec(
                    actor_id="ACT-UNCERTAIN-01",
                    category=ObjectCategory.UNKNOWN,
                    sub_label="dark_silhouette",
                    dominant_color="gray",
                    appearance_descriptors=["motion_blur", "partial_shadow"],
                    zone_id="LOADING_BAY",
                    start_sec=10.0,
                    end_sec=18.0,
                    activity="ambiguous_movement_near_bay",
                    visibility=VisibilityCondition.LOW_LIGHT,
                    confidence=0.42,
                )
            ],
            expected_alert_types=["uncertain_anomaly"],
        ),
        "multi_drone_property_patrol": SimulationScenario(
            scenario_id="multi_drone_property_patrol",
            name="Two-Drone Coordinated Property Patrol",
            description="DRONE-01 and DRONE-02 patrol PROP-ALPHA simultaneously across distinct zones.",
            property_id="PROP-ALPHA",
            start_time=datetime(2026, 11, 26, 22, 45, 0, tzinfo=UTC),
            sample_interval_sec=2.0,
            drones=[
                DroneMissionSpec(
                    drone_id="DRONE-01",
                    start_battery_pct=96.0,
                    waypoints=_standard_dock_to_patrol_waypoints(
                        [
                            (25.0, 0.0, 20.0, DroneState.PATROL, 6.0, 4.0),
                            (30.0, 30.0, 20.0, DroneState.PATROL, 6.0, 4.0),
                        ]
                    ),
                ),
                DroneMissionSpec(
                    drone_id="DRONE-02",
                    start_battery_pct=94.0,
                    waypoints=_standard_dock_to_patrol_waypoints(
                        [
                            (0.0, 25.0, 24.0, DroneState.PATROL, 4.0, 0.0),
                            (65.0, 25.0, 24.0, DroneState.PATROL, 4.0, 2.0),
                            (-20.0, 35.0, 22.0, DroneState.PATROL, 6.0, 4.0),
                        ]
                    ),
                ),
            ],
            actors=[
                SimulatedActorSpec(
                    actor_id="ACT-VEHICLE-MULTI-01",
                    category=ObjectCategory.VEHICLE,
                    sub_label="pickup_truck",
                    dominant_color="red",
                    appearance_descriptors=["open_bed_pickup", "roof_rack"],
                    zone_id="MAIN_GATE",
                    start_sec=6.0,
                    end_sec=14.0,
                    activity="passing_main_gate",
                    confidence=0.91,
                ),
                SimulatedActorSpec(
                    actor_id="ACT-VEHICLE-MULTI-01",
                    category=ObjectCategory.VEHICLE,
                    sub_label="pickup_truck",
                    dominant_color="red",
                    appearance_descriptors=["open_bed_pickup", "roof_rack"],
                    zone_id="LOADING_BAY",
                    start_sec=18.0,
                    end_sec=26.0,
                    activity="parked_near_loading_bay",
                    confidence=0.90,
                ),
            ],
            expected_alert_types=["zone_intrusion", "recurring_visitor"],
        ),
        "multiple_vehicles": SimulationScenario(
            scenario_id="multiple_vehicles",
            name="Multiple Vehicles at Gate and Driveway",
            description="Single drone observes a blue sedan and white delivery van concurrently.",
            property_id="PROP-ALPHA",
            start_time=datetime(2026, 11, 26, 14, 20, 0, tzinfo=UTC),
            sample_interval_sec=2.0,
            drones=[
                DroneMissionSpec(
                    drone_id="DRONE-01",
                    start_battery_pct=98.0,
                    waypoints=_standard_dock_to_patrol_waypoints(
                        [
                            (25.0, 0.0, 20.0, DroneState.PATROL, 6.0, 6.0),
                            (35.0, 25.0, 20.0, DroneState.PATROL, 6.0, 4.0),
                        ]
                    ),
                )
            ],
            actors=[
                SimulatedActorSpec(
                    actor_id="ACT-SEDAN-BLUE-01",
                    category=ObjectCategory.VEHICLE,
                    sub_label="sedan",
                    dominant_color="blue",
                    appearance_descriptors=["4_door_sedan", "roof_antenna"],
                    zone_id="MAIN_GATE",
                    start_sec=6.0,
                    end_sec=22.0,
                    activity="waiting_at_gate",
                    confidence=0.91,
                ),
                SimulatedActorSpec(
                    actor_id="ACT-VAN-WHITE-02",
                    category=ObjectCategory.VEHICLE,
                    sub_label="cargo_van",
                    dominant_color="white",
                    appearance_descriptors=["commercial_van", "side_sliding_door"],
                    zone_id="DRIVEWAY",
                    start_sec=8.0,
                    end_sec=24.0,
                    activity="driving_along_driveway",
                    confidence=0.90,
                ),
            ],
            expected_alert_types=[],
        ),
        "partially_occluded_activity": SimulationScenario(
            scenario_id="partially_occluded_activity",
            name="Partially Occluded Object Near Loading Bay",
            description="Person partially occluded behind loading bay structure triggers uncertain classification.",
            property_id="PROP-ALPHA",
            start_time=datetime(2026, 11, 26, 16, 15, 0, tzinfo=UTC),
            sample_interval_sec=2.0,
            drones=[
                DroneMissionSpec(
                    drone_id="DRONE-01",
                    start_battery_pct=93.0,
                    waypoints=_standard_dock_to_patrol_waypoints(
                        [
                            (-20.0, 35.0, 20.0, DroneState.PATROL, 6.0, 6.0),
                        ]
                    ),
                )
            ],
            actors=[
                SimulatedActorSpec(
                    actor_id="ACT-OCCLUDED-01",
                    category=ObjectCategory.PERSON,
                    sub_label="person",
                    dominant_color="gray",
                    appearance_descriptors=["partially_obscured_by_pillar", "jacket"],
                    zone_id="LOADING_BAY",
                    start_sec=8.0,
                    end_sec=18.0,
                    activity="moving_behind_equipment",
                    visibility=VisibilityCondition.PARTIAL,
                    confidence=0.68,
                )
            ],
            expected_alert_types=["uncertain_anomaly"],
        ),
        "empty_patrol": SimulationScenario(
            scenario_id="empty_patrol",
            name="Empty Routine Perimeter Sweep",
            description="Single drone patrols an empty property with zero detected objects.",
            property_id="PROP-ALPHA",
            start_time=datetime(2026, 11, 26, 11, 0, 0, tzinfo=UTC),
            sample_interval_sec=2.0,
            drones=[
                DroneMissionSpec(
                    drone_id="DRONE-01",
                    start_battery_pct=99.0,
                    waypoints=_standard_dock_to_patrol_waypoints(
                        [
                            (25.0, 0.0, 20.0, DroneState.PATROL, 6.0, 2.0),
                        ]
                    ),
                )
            ],
            actors=[],
            expected_alert_types=[],
        ),
    }


def list_scenarios() -> list[SimulationScenario]:
    """Return all registered deterministic simulation scenarios."""
    return list(build_scenario_registry().values())


def get_scenario(scenario_id: str) -> SimulationScenario:
    """Lookup a deterministic scenario by ID or raise SimulationScenarioError."""
    registry = build_scenario_registry()
    scenario = registry.get(scenario_id)
    if scenario is None:
        raise SimulationScenarioError(
            f"Unknown simulation scenario '{scenario_id}'.",
            details={"scenario_id": scenario_id, "available": sorted(registry.keys())},
        )
    return scenario


def build_scenario_telemetry(
    scenario_id: str,
    processor: TelemetryProcessor,
    *,
    session_id: str | None = None,
) -> dict[str, list[DroneTelemetry]]:
    """Generate validated, zone-mapped telemetry streams per drone for a scenario."""
    scenario = get_scenario(scenario_id)
    generator = TelemetryGenerator(processor)
    resolved_session = session_id or f"SIM-{scenario.scenario_id.upper()}"
    streams: dict[str, list[DroneTelemetry]] = {}

    for mission in scenario.drones:
        streams[mission.drone_id] = generator.generate_stream(
            property_id=scenario.property_id,
            drone_id=mission.drone_id,
            session_id=resolved_session,
            start_time=scenario.start_time,
            waypoints=mission.waypoints,
            sample_interval_sec=scenario.sample_interval_sec,
            start_battery_pct=mission.start_battery_pct,
        )
    return streams
