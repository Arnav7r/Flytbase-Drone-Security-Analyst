"""Automated unit tests for Phase 1: config, schemas, telemetry, scenarios, logging."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from drone_security.config import AgentLLMConfig, AppSettings, VLMConfig, load_settings
from drone_security.exceptions import (
    ConfigurationError,
    DroneSecurityError,
    SimulationScenarioError,
    TelemetryValidationError,
    ZoneMappingError,
)
from drone_security.ingestion.telemetry_processor import TelemetryProcessor
from drone_security.logging_utils import StructuredJsonFormatter, get_logger
from drone_security.schemas.agent import AgentQueryRequest
from drone_security.schemas.alerts import AlertEventType, AlertRule, AlertSeverity, SecurityAlert
from drone_security.schemas.telemetry import (
    DockStatus,
    DroneState,
    GeoPoint,
    LocalPoint,
    PropertyDefinition,
    ZoneBounds,
    ZoneDefinition,
)
from drone_security.schemas.tracking import (
    EntityProfile,
    ReIDSignalBreakdown,
    ReIDStatus,
    TrackedObject,
)
from drone_security.schemas.vision import (
    BoundingBox,
    CertaintyStatus,
    ObjectCategory,
    RawDetection,
)
from drone_security.simulation.scenarios import (
    build_scenario_telemetry,
    get_scenario,
    list_scenarios,
)
from drone_security.simulation.telemetry_gen import TelemetryGenerator


def test_independent_vlm_and_agent_llm_config_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulation mode must work with zero API keys and independent VLM/LLM settings."""
    for env_key in (
        "GEMINI_API_KEY",
        "GEMINI_VLM_API_KEY",
        "LANGCHAIN_GEMINI_API_KEY",
        "VLM_PROVIDER",
        "AGENT_LLM_PROVIDER",
        "GEMINI_VLM_MODEL",
        "LANGCHAIN_LLM_MODEL",
    ):
        monkeypatch.delenv(env_key, raising=False)

    monkeypatch.setenv("VLM_PROVIDER", "simulation")
    monkeypatch.setenv("AGENT_LLM_PROVIDER", "simulation")
    monkeypatch.setenv("GEMINI_VLM_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("LANGCHAIN_LLM_MODEL", "gemini-3.5-flash-lite")

    settings = AppSettings(
        _env_file=None,
        vlm=VLMConfig(_env_file=None),
        agent_llm=AgentLLMConfig(_env_file=None),
    )

    assert settings.vlm.provider == "simulation"
    assert settings.agent_llm.provider == "simulation"
    assert settings.vlm.model_name == "gemini-3.8-flash"
    assert settings.agent_llm.model_name == "gemini-3.5-flash-lite"
    assert settings.vlm.resolve_api_key(settings.gemini_api_key) is None
    assert settings.agent_llm.resolve_api_key(settings.gemini_api_key) is None


def test_gemini_mode_api_key_resolution_and_missing_key_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini mode requires a key, prefers specific keys, and falls back to GEMINI_API_KEY."""
    for env_key in ("GEMINI_API_KEY", "GEMINI_VLM_API_KEY", "LANGCHAIN_GEMINI_API_KEY"):
        monkeypatch.delenv(env_key, raising=False)

    monkeypatch.setenv("VLM_PROVIDER", "gemini")
    monkeypatch.setenv("AGENT_LLM_PROVIDER", "gemini")

    vlm_cfg = VLMConfig(_env_file=None)
    agent_cfg = AgentLLMConfig(_env_file=None)

    with pytest.raises(ConfigurationError):
        vlm_cfg.resolve_api_key(None)

    with pytest.raises(ConfigurationError):
        agent_cfg.resolve_api_key(None)

    assert vlm_cfg.resolve_api_key("shared-key") == "shared-key"

    monkeypatch.setenv("GEMINI_VLM_API_KEY", "vlm-only-key")
    monkeypatch.setenv("LANGCHAIN_GEMINI_API_KEY", "agent-only-key")
    vlm_specific = VLMConfig(_env_file=None)
    agent_specific = AgentLLMConfig(_env_file=None)
    assert vlm_specific.resolve_api_key("shared-key") == "vlm-only-key"
    assert agent_specific.resolve_api_key("shared-key") == "agent-only-key"


def test_load_settings_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """load_settings() creates runtime directories cleanly."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "data" / "test.db"))
    monkeypatch.setenv("FRAMES_DIR", str(tmp_path / "data" / "frames"))
    settings = load_settings()
    settings.ensure_runtime_dirs()
    assert settings.data_dir.exists()
    assert settings.frames_dir.exists()


def test_raw_detection_omits_persistent_identity_fields() -> None:
    """VLM schema must not permit inventing persistent track_id or entity_id."""
    assert "track_id" not in RawDetection.model_fields
    assert "entity_id" not in RawDetection.model_fields

    bbox = BoundingBox(ymin=0.1, xmin=0.2, ymax=0.5, xmax=0.6)
    assert bbox.centroid == pytest.approx((0.4, 0.3))
    assert bbox.area == pytest.approx(0.16)

    with pytest.raises(ValidationError):
        BoundingBox(ymin=0.6, xmin=0.2, ymax=0.5, xmax=0.6)


def test_security_alert_requires_evidence_frames_and_multi_drone_fields() -> None:
    """Evidence-based alerts must enforce non-empty supporting_frame_ids and rule/location metadata."""
    alert = SecurityAlert(
        alert_id="ALT-0001",
        event_type=AlertEventType.ZONE_INTRUSION,
        severity=AlertSeverity.HIGH,
        timestamp=datetime(2026, 11, 26, 23, 15, 10, tzinfo=UTC),
        property_id="PROP-ALPHA",
        drone_id="DRONE-01",
        session_id="SIM-001",
        location_zone="PERIMETER_FENCE",
        location_local=LocalPoint(x_m=62.0, y_m=12.0),
        location_geo=GeoPoint(lat=18.5205, lon=73.8573),
        confidence=0.91,
        certainty_status=CertaintyStatus.CONFIRMED,
        supporting_frame_ids=["FRM-0007", "FRM-0008"],
        rule_id="RULE-INTRUSION-01",
        rule_name="After-Hours Perimeter Intrusion",
        summary="Confirmed person inside PERIMETER_FENCE.",
    )
    assert alert.supporting_frame_ids == ["FRM-0007", "FRM-0008"]
    assert alert.property_id == "PROP-ALPHA"
    assert alert.drone_id == "DRONE-01"

    with pytest.raises(ValidationError):
        SecurityAlert(
            alert_id="ALT-INVALID",
            event_type=AlertEventType.ZONE_INTRUSION,
            severity=AlertSeverity.HIGH,
            timestamp=datetime.now(tz=UTC),
            property_id="PROP-ALPHA",
            drone_id="DRONE-01",
            session_id="SIM-001",
            location_zone="PERIMETER_FENCE",
            location_local=LocalPoint(x_m=62.0, y_m=12.0),
            confidence=0.9,
            certainty_status=CertaintyStatus.CONFIRMED,
            supporting_frame_ids=[],
            rule_id="RULE-INTRUSION-01",
            rule_name="After-Hours Perimeter Intrusion",
            summary="Missing evidence frames.",
        )


def test_tracking_and_reid_schemas_support_tentative_vs_confirmed() -> None:
    """Re-ID schema captures all 8 signal dimensions without claiming exact identity prematurely."""
    signals = ReIDSignalBreakdown(
        category_score=1.0,
        dominant_color_score=0.9,
        appearance_score=0.85,
        bbox_geometry_score=0.8,
        centroid_proximity_score=0.5,
        temporal_plausibility_score=0.95,
        telemetry_location_score=0.88,
    )
    tracked = TrackedObject(
        track_id="TRK-0002",
        entity_id="ENT-0001",
        property_id="PROP-ALPHA",
        drone_id="DRONE-02",
        frame_id="FRM-0012",
        timestamp=datetime.now(tz=UTC),
        category=ObjectCategory.VEHICLE,
        sub_label="sedan",
        dominant_color="dark_blue",
        appearance_descriptors=["4_door_sedan"],
        bbox=BoundingBox(ymin=0.2, xmin=0.3, ymax=0.5, xmax=0.6),
        centroid=(0.45, 0.35),
        telemetry_location=LocalPoint(x_m=30.0, y_m=22.0),
        camera_zone="DRIVEWAY",
        confidence=0.89,
        certainty_status=CertaintyStatus.CONFIRMED,
        reid_status=ReIDStatus.TENTATIVE_MATCH,
        reid_confidence=0.76,
        reid_signals=signals,
    )
    profile = EntityProfile(
        entity_id="ENT-0001",
        property_id="PROP-ALPHA",
        category=ObjectCategory.VEHICLE,
        descriptive_label="dark_blue sedan candidate",
        dominant_color="dark_blue",
        first_seen_ts=tracked.timestamp,
        last_seen_ts=tracked.timestamp,
        seen_by_drones=["DRONE-01", "DRONE-02"],
        sighting_count=2,
        identity_confidence=0.76,
        reid_status=ReIDStatus.TENTATIVE_MATCH,
    )
    assert tracked.reid_status == ReIDStatus.TENTATIVE_MATCH
    assert len(profile.seen_by_drones) == 2


def test_telemetry_processor_zone_mapping_and_validation(
    telemetry_processor: TelemetryProcessor,
) -> None:
    """TelemetryProcessor validates physical invariants and maps property zones + restricted hours."""
    daytime_gate = telemetry_processor.validate_and_enrich(
        {
            "telemetry_id": "T-001",
            "property_id": "PROP-ALPHA",
            "drone_id": "DRONE-01",
            "session_id": "S-001",
            "timestamp": datetime(2026, 11, 26, 12, 0, 0, tzinfo=UTC),
            "elapsed_sec": 10.0,
            "drone_state": DroneState.PATROL,
            "dock_status": DockStatus.UNDOCKED,
            "battery_pct": 92.0,
            "altitude_m": 20.0,
            "speed_mps": 4.0,
            "heading_deg": 90.0,
            "gimbal_pitch_deg": -35.0,
            "location_geo": {"lat": 18.5204, "lon": 73.8569},
            "location_local": {"x_m": 25.0, "y_m": 0.0},
        }
    )
    assert daytime_gate.camera_zone == "MAIN_GATE"
    assert daytime_gate.in_restricted_zone is False

    night_gate = telemetry_processor.validate_and_enrich(
        daytime_gate.model_copy(
            update={"timestamp": datetime(2026, 11, 26, 23, 30, 0, tzinfo=UTC)}
        )
    )
    assert night_gate.camera_zone == "MAIN_GATE"
    assert night_gate.in_restricted_zone is True

    beta_yard = telemetry_processor.validate_and_enrich(
        {
            "telemetry_id": "T-002",
            "property_id": "PROP-BETA",
            "drone_id": "DRONE-BETA-01",
            "session_id": "S-002",
            "timestamp": datetime(2026, 11, 26, 14, 0, 0, tzinfo=UTC),
            "elapsed_sec": 5.0,
            "drone_state": DroneState.PATROL,
            "dock_status": DockStatus.UNDOCKED,
            "battery_pct": 88.0,
            "altitude_m": 25.0,
            "speed_mps": 3.0,
            "heading_deg": 45.0,
            "gimbal_pitch_deg": -40.0,
            "location_geo": {"lat": 18.5601, "lon": 73.9102},
            "location_local": {"x_m": 25.0, "y_m": 10.0},
        }
    )
    assert beta_yard.camera_zone == "TRANSFORMER_YARD"
    assert beta_yard.in_restricted_zone is True

    with pytest.raises(TelemetryValidationError):
        telemetry_processor.validate_and_enrich(
            {
                "telemetry_id": "T-BAD",
                "property_id": "PROP-ALPHA",
                "drone_id": "DRONE-01",
                "session_id": "S-001",
                "timestamp": datetime.now(tz=UTC),
                "elapsed_sec": 0.0,
                "drone_state": DroneState.DOCKED_CHARGING,
                "dock_status": DockStatus.DOCKED,
                "battery_pct": 95.0,
                "altitude_m": 15.0,  # Physically invalid while docked
                "speed_mps": 0.0,
                "heading_deg": 0.0,
                "gimbal_pitch_deg": 0.0,
                "location_geo": {"lat": 18.5204, "lon": 73.8567},
                "location_local": {"x_m": 0.0, "y_m": 0.0},
            }
        )

    with pytest.raises(ZoneMappingError):
        telemetry_processor.validate_and_enrich(
            daytime_gate.model_copy(update={"property_id": "PROP-UNKNOWN"})
        )


def test_missing_property_zones_config_raises_configuration_error(tmp_path: Path) -> None:
    """Loading a non-existent YAML path raises ConfigurationError."""
    with pytest.raises(ConfigurationError):
        TelemetryProcessor.from_yaml(tmp_path / "does_not_exist.yaml")


def test_deterministic_telemetry_generator_and_scenarios(
    telemetry_processor: TelemetryProcessor,
) -> None:
    """Scenario catalog generates reproducible single-drone and multi-drone telemetry streams."""
    scenarios = list_scenarios()
    assert len(scenarios) >= 5

    run_a = build_scenario_telemetry("night_perimeter_intrusion", telemetry_processor)
    run_b = build_scenario_telemetry("night_perimeter_intrusion", telemetry_processor)
    assert list(run_a.keys()) == ["DRONE-01"]
    assert [r.model_dump() for r in run_a["DRONE-01"]] == [
        r.model_dump() for r in run_b["DRONE-01"]
    ]
    zones_visited = {r.camera_zone for r in run_a["DRONE-01"]}
    assert {"DOCK_PAD", "PERIMETER_FENCE"}.issubset(zones_visited)
    assert any(r.in_restricted_zone for r in run_a["DRONE-01"])

    multi = build_scenario_telemetry("multi_drone_property_patrol", telemetry_processor)
    assert set(multi.keys()) == {"DRONE-01", "DRONE-02"}
    assert all(r.property_id == "PROP-ALPHA" for r in multi["DRONE-01"] + multi["DRONE-02"])
    assert all(r.drone_id == "DRONE-01" for r in multi["DRONE-01"])
    assert all(r.drone_id == "DRONE-02" for r in multi["DRONE-02"])

    with pytest.raises(SimulationScenarioError):
        get_scenario("nonexistent_scenario")

    gen = TelemetryGenerator(telemetry_processor)
    with pytest.raises(SimulationScenarioError):
        gen.generate_stream(
            property_id="PROP-ALPHA",
            drone_id="DRONE-01",
            session_id="S-EMPTY",
            start_time=datetime.now(tz=UTC),
            waypoints=[],
        )


def test_structured_logging_and_exception_serialization(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Structured JSON formatter and domain exceptions serialize context cleanly."""
    err = DroneSecurityError("Sample failure", error_code="TEST_ERR", details={"drone_id": "D1"})
    assert err.to_dict() == {
        "error_code": "TEST_ERR",
        "message": "Sample failure",
        "details": {"drone_id": "D1"},
    }

    formatter = StructuredJsonFormatter()
    logger = get_logger("drone_security.test", property_id="PROP-ALPHA", drone_id="DRONE-01")
    with caplog.at_level(logging.INFO):
        logger.info("Telemetry heartbeat", extra={"frame_index": 3})

    assert len(caplog.records) == 1
    formatted = json.loads(formatter.format(caplog.records[0]))
    assert formatted["level"] == "INFO"
    assert formatted["message"] == "Telemetry heartbeat"
    assert formatted["context"]["property_id"] == "PROP-ALPHA"
    assert formatted["context"]["drone_id"] == "DRONE-01"
    assert formatted["context"]["frame_index"] == 3


def test_schema_validation_edge_cases_and_invariants() -> None:
    """Verify closed schema validation gaps: whitespace IDs, state/dock pairs, time bounds."""
    # Whitespace-only identifiers rejected
    with pytest.raises(ValidationError):
        ZoneDefinition(
            zone_id="   ",
            name="Blank Zone",
            bounds=ZoneBounds(min_x=0.0, max_x=5.0, min_y=0.0, max_y=5.0),
        )

    # Naive datetime in ZoneDefinition.is_restricted_at treated as UTC consistently
    night_zone = ZoneDefinition(
        zone_id="GATE",
        name="Gate",
        restricted=True,
        restricted_hours=(22, 5),
        bounds=ZoneBounds(min_x=0.0, max_x=10.0, min_y=0.0, max_y=10.0),
    )
    assert night_zone.is_restricted_at(datetime(2026, 11, 26, 23, 0, 0)) is True
    assert night_zone.is_restricted_at(datetime(2026, 11, 26, 12, 0, 0)) is False

    # Duplicate zone_id inside PropertyDefinition rejected
    with pytest.raises(ValidationError):
        PropertyDefinition(
            property_id="PROP-DUP",
            name="Dup Test",
            dock_origin=GeoPoint(lat=18.5, lon=73.8),
            zones=[night_zone, night_zone],
        )

    # Contradictory airborne/docked physical pairs rejected
    base_telemetry = {
        "telemetry_id": "T-1",
        "property_id": "PROP-ALPHA",
        "drone_id": "DRONE-01",
        "session_id": "S-1",
        "timestamp": datetime.now(tz=UTC),
        "elapsed_sec": 1.0,
        "battery_pct": 90.0,
        "altitude_m": 0.0,
        "speed_mps": 0.0,
        "heading_deg": 0.0,
        "gimbal_pitch_deg": 0.0,
        "location_geo": {"lat": 18.5, "lon": 73.8},
        "location_local": {"x_m": 0.0, "y_m": 0.0},
    }
    proc = TelemetryProcessor(
        {
            "PROP-ALPHA": PropertyDefinition(
                property_id="PROP-ALPHA",
                name="Alpha",
                dock_origin=GeoPoint(lat=18.5, lon=73.8),
            )
        }
    )
    with pytest.raises(TelemetryValidationError):
        proc.validate_and_enrich(
            {
                **base_telemetry,
                "drone_state": DroneState.DOCKED_CHARGING,
                "dock_status": DockStatus.UNDOCKED,
            }
        )
    with pytest.raises(TelemetryValidationError):
        proc.validate_and_enrich(
            {
                **base_telemetry,
                "drone_state": DroneState.PATROL,
                "dock_status": DockStatus.DOCKED,
            }
        )

    # TrackedObject normalized centroid bounds and EntityProfile chronology
    with pytest.raises(ValidationError):
        TrackedObject(
            track_id="TRK-1",
            entity_id="ENT-1",
            property_id="PROP-ALPHA",
            drone_id="DRONE-01",
            frame_id="FRM-1",
            timestamp=datetime.now(tz=UTC),
            category=ObjectCategory.VEHICLE,
            sub_label="sedan",
            bbox=BoundingBox(ymin=0.1, xmin=0.1, ymax=0.4, xmax=0.4),
            centroid=(1.5, 0.25),
            telemetry_location=LocalPoint(x_m=10.0, y_m=10.0),
            confidence=0.8,
            certainty_status=CertaintyStatus.CONFIRMED,
        )

    t_now = datetime(2026, 11, 26, 12, 0, 0, tzinfo=UTC)
    with pytest.raises(ValidationError):
        EntityProfile(
            entity_id="ENT-1",
            property_id="PROP-ALPHA",
            category=ObjectCategory.VEHICLE,
            descriptive_label="sedan",
            first_seen_ts=t_now,
            last_seen_ts=datetime(2026, 11, 26, 11, 59, 0, tzinfo=UTC),
        )

    # AlertRule active_hours range and AgentQueryRequest start_time <= end_time
    with pytest.raises(ValidationError):
        AlertRule(
            rule_id="R-1",
            name="Bad Hours",
            event_type=AlertEventType.ZONE_INTRUSION,
            severity=AlertSeverity.HIGH,
            active_hours=(0, 25),
        )

    with pytest.raises(ValidationError):
        AgentQueryRequest(
            query="Any intrusions?",
            start_time=t_now,
            end_time=datetime(2026, 11, 26, 11, 0, 0, tzinfo=UTC),
        )


def test_duplicate_property_id_in_yaml_raises_configuration_error(tmp_path: Path) -> None:
    """Duplicate property_id definitions in YAML must raise ConfigurationError."""
    bad_yaml = tmp_path / "dup_props.yaml"
    bad_yaml.write_text(
        """
properties:
  - property_id: PROP-A
    name: One
    dock_origin: {lat: 18.5, lon: 73.8}
    zones: []
  - property_id: PROP-A
    name: Two
    dock_origin: {lat: 18.6, lon: 73.9}
    zones: []
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        TelemetryProcessor.from_yaml(bad_yaml)

