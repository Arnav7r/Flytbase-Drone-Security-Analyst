"""Automated unit tests for Phase 5: YAML alert rules loader and evidence-based AlertEngine."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from drone_security.alerts import AlertEngine, RulesLoader
from drone_security.exceptions import ConfigurationError
from drone_security.schemas.alerts import AlertEventType, AlertSeverity
from drone_security.schemas.telemetry import (
    DockStatus,
    DroneState,
    DroneTelemetry,
    GeoPoint,
    LocalPoint,
)
from drone_security.schemas.tracking import (
    ContextualizedFrame,
    ReIDStatus,
    TrackedObject,
    TrackLifecycleState,
)
from drone_security.schemas.vision import (
    BoundingBox,
    CertaintyStatus,
    FrameAnalysis,
    ObjectCategory,
)


def _ctx(
    *,
    frame_idx: int,
    elapsed_sec: float,
    objects: list[TrackedObject],
    property_id: str = "PROP-ALPHA",
    drone_id: str = "DRONE-01",
    camera_zone: str = "PERIMETER_FENCE",
    in_restricted: bool = True,
    battery_pct: float = 92.0,
    drone_state: DroneState = DroneState.PATROL,
    dock_status: DockStatus = DockStatus.UNDOCKED,
) -> ContextualizedFrame:
    ts = datetime(2026, 11, 26, 23, 15, 0, tzinfo=UTC) + timedelta(seconds=elapsed_sec)
    frame_id = f"S-ALT-{property_id}-{drone_id}-F{frame_idx:05d}"
    telem = DroneTelemetry(
        telemetry_id=f"T-{frame_idx}",
        property_id=property_id,
        drone_id=drone_id,
        session_id="S-ALT",
        timestamp=ts,
        elapsed_sec=elapsed_sec,
        drone_state=drone_state,
        dock_status=dock_status,
        battery_pct=battery_pct,
        altitude_m=20.0,
        speed_mps=2.0,
        heading_deg=90.0,
        gimbal_pitch_deg=-35.0,
        location_geo=GeoPoint(lat=18.5205, lon=73.8573),
        location_local=LocalPoint(x_m=60.0, y_m=10.0),
        camera_zone=camera_zone,
        in_restricted_zone=in_restricted,
    )
    analysis = FrameAnalysis(
        frame_id=frame_id,
        property_id=property_id,
        drone_id=drone_id,
        session_id="S-ALT",
        frame_index=frame_idx,
        timestamp=ts,
        provider_name="simulation",
        model_name="deterministic-sim-v1",
        scene_summary="Alert engine test frame.",
        camera_zone=camera_zone,
        supporting_frame_ids=[frame_id],
    )
    return ContextualizedFrame(
        frame_id=frame_id,
        property_id=property_id,
        drone_id=drone_id,
        session_id="S-ALT",
        frame_index=frame_idx,
        timestamp=ts,
        camera_zone=camera_zone,
        telemetry=telem,
        frame_analysis=analysis,
        tracked_objects=objects,
    )


def _obj(
    *,
    track_id: str = "TRK-1",
    entity_id: str = "ENT-1",
    category: ObjectCategory = ObjectCategory.PERSON,
    sub_label: str = "person",
    certainty: CertaintyStatus = CertaintyStatus.CONFIRMED,
    reid_status: ReIDStatus = ReIDStatus.UNCONFIRMED_NEW,
    reid_confidence: float = 0.85,
    dwell_frames: int = 1,
    dwell_sec: float = 0.0,
    frame_id: str = "S-ALT-PROP-ALPHA-DRONE-01-F00001",
    zone: str = "PERIMETER_FENCE",
) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        entity_id=entity_id,
        property_id="PROP-ALPHA",
        drone_id="DRONE-01",
        frame_id=frame_id,
        timestamp=datetime(2026, 11, 26, 23, 15, 0, tzinfo=UTC),
        category=category,
        sub_label=sub_label,
        dominant_color="black",
        bbox=BoundingBox(ymin=0.2, xmin=0.3, ymax=0.5, xmax=0.5),
        centroid=(0.4, 0.35),
        telemetry_location=LocalPoint(x_m=60.0, y_m=10.0),
        camera_zone=zone,
        confidence=0.9,
        certainty_status=certainty,
        reid_status=reid_status,
        reid_confidence=reid_confidence,
        track_state=TrackLifecycleState.CONFIRMED,
        dwell_frames=dwell_frames,
        dwell_sec=dwell_sec,
        supporting_frame_ids=[frame_id],
    )


def test_rules_loader_validation(project_root: Path, tmp_path: Path) -> None:
    """RulesLoader validates YAML rules and rejects missing or duplicate configurations."""
    rules = RulesLoader.from_yaml(project_root / "configs" / "alert_rules.yaml")
    assert len(rules) >= 6

    with pytest.raises(ConfigurationError):
        RulesLoader.from_yaml(tmp_path / "missing_rules.yaml")

    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text(
        """
rules:
  - rule_id: R-1
    name: One
    event_type: zone_intrusion
    severity: high
  - rule_id: R-1
    name: Two
    event_type: loitering
    severity: medium
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        RulesLoader.from_yaml(dup_yaml)


def test_alert_engine_rules_evidence_and_cooldown(project_root: Path) -> None:
    """AlertEngine fires evidence-backed alerts across rules, respects certainty, and deduplicates via cooldown."""
    engine = AlertEngine.from_yaml(project_root / "configs" / "alert_rules.yaml")

    # 1. Confirmed intrusion at t=0 -> fires ZONE_INTRUSION with mandatory fields
    c1 = _ctx(frame_idx=1, elapsed_sec=0.0, objects=[_obj(dwell_sec=0.0)])
    alerts_1 = engine.evaluate(c1)
    assert [a.event_type for a in alerts_1] == [AlertEventType.ZONE_INTRUSION]
    intrusion = alerts_1[0]
    assert intrusion.severity == AlertSeverity.HIGH
    assert intrusion.rule_id == "RULE-INTRUSION-01"
    assert intrusion.property_id == "PROP-ALPHA"
    assert intrusion.drone_id == "DRONE-01"
    assert intrusion.location_zone == "PERIMETER_FENCE"
    assert intrusion.certainty_status == CertaintyStatus.CONFIRMED
    assert len(intrusion.supporting_frame_ids) >= 1

    # 2. Immediate follow-up within cooldown (t=10s < 30s) suppresses duplicate ZONE_INTRUSION,
    #    while dwell_sec=10.0 >= 8.0 fires LOITERING
    c2 = _ctx(
        frame_idx=2,
        elapsed_sec=10.0,
        objects=[_obj(dwell_frames=5, dwell_sec=10.0, frame_id="S-ALT-PROP-ALPHA-DRONE-01-F00002")],
    )
    alerts_2 = engine.evaluate(c2)
    assert [a.event_type for a in alerts_2] == [AlertEventType.LOITERING]

    # 3. Recurring visitor on new tracklet (TRK-2) for same ENT-1 -> fires RECURRING_VISITOR
    c3 = _ctx(
        frame_idx=3,
        elapsed_sec=45.0,
        camera_zone="MAIN_GATE",
        in_restricted=False,
        objects=[
            _obj(
                track_id="TRK-2",
                entity_id="ENT-1",
                reid_status=ReIDStatus.CONFIRMED_MATCH,
                reid_confidence=0.88,
                zone="MAIN_GATE",
                frame_id="S-ALT-PROP-ALPHA-DRONE-01-F00003",
            )
        ],
    )
    alerts_3 = engine.evaluate(c3)
    assert any(a.event_type == AlertEventType.RECURRING_VISITOR for a in alerts_3)

    # 4. Unattended package + Telemetry anomaly + Uncertain anomaly
    c4 = _ctx(
        frame_idx=4,
        elapsed_sec=50.0,
        camera_zone="LOADING_BAY",
        in_restricted=True,
        battery_pct=15.0,
        objects=[
            _obj(
                track_id="TRK-PKG",
                entity_id="ENT-PKG",
                category=ObjectCategory.PACKAGE,
                sub_label="cardboard_box",
                dwell_sec=8.0,
                zone="LOADING_BAY",
                frame_id="S-ALT-PROP-ALPHA-DRONE-01-F00004",
            ),
            _obj(
                track_id="TRK-UNC",
                entity_id="ENT-UNC",
                certainty=CertaintyStatus.UNCERTAIN,
                zone="LOADING_BAY",
                frame_id="S-ALT-PROP-ALPHA-DRONE-01-F00004",
            ),
        ],
    )
    alerts_4 = engine.evaluate(c4)
    types_4 = {a.event_type for a in alerts_4}
    assert AlertEventType.UNATTENDED_OBJECT in types_4
    assert AlertEventType.TELEMETRY_ANOMALY in types_4
    assert AlertEventType.UNCERTAIN_ANOMALY in types_4
    # Uncertain person in restricted zone must NOT fire confirmed ZONE_INTRUSION
    assert AlertEventType.ZONE_INTRUSION not in types_4
