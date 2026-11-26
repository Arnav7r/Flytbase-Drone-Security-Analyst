"""Automated unit tests for Phase 5: SQLite WAL persistence, evidence joins, and FTS5."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from drone_security.schemas.alerts import AlertEventType, AlertSeverity, SecurityAlert
from drone_security.schemas.telemetry import (
    DockStatus,
    DroneState,
    DroneTelemetry,
    GeoPoint,
    LocalPoint,
)
from drone_security.schemas.tracking import (
    ContextualizedFrame,
    EntityProfile,
    ReIDStatus,
    TrackedObject,
    TrackLifecycleState,
)
from drone_security.schemas.vision import (
    BoundingBox,
    CertaintyStatus,
    FrameAnalysis,
    FrameQuality,
    ObjectCategory,
    RawDetection,
)
from drone_security.storage import SecurityRepository, SQLiteDatabase


def _make_bundle(
    *,
    frame_idx: int,
    property_id: str,
    drone_id: str,
    session_id: str,
    zone: str,
    scene_summary: str,
    sub_label: str,
    color: str,
    certainty: CertaintyStatus = CertaintyStatus.CONFIRMED,
    with_alert: bool = False,
) -> tuple[ContextualizedFrame, list[SecurityAlert], str | None]:
    ts = datetime(2026, 11, 26, 22, 30, 0, tzinfo=UTC) + timedelta(seconds=frame_idx * 2)
    frame_id = f"{session_id}-{drone_id}-F{frame_idx:05d}"
    entity_id = f"ENT-{property_id}-0001"
    track_id = f"TRK-{drone_id}-0001"

    telem = DroneTelemetry(
        telemetry_id=f"{session_id}-{drone_id}-T{frame_idx:04d}",
        property_id=property_id,
        drone_id=drone_id,
        session_id=session_id,
        timestamp=ts,
        elapsed_sec=float(frame_idx * 2),
        drone_state=DroneState.PATROL,
        dock_status=DockStatus.UNDOCKED,
        battery_pct=95.0 - frame_idx * 0.2,
        altitude_m=20.0,
        speed_mps=4.0,
        heading_deg=90.0,
        gimbal_pitch_deg=-35.0,
        location_geo=GeoPoint(lat=18.5204, lon=73.8569),
        location_local=LocalPoint(x_m=25.0, y_m=10.0),
        camera_zone=zone,
        in_restricted_zone=True,
    )
    raw_det = RawDetection(
        category=ObjectCategory.VEHICLE,
        sub_label=sub_label,
        dominant_color=color,
        appearance_descriptors=["4_door_sedan"],
        activity="circling_gate",
        bbox=BoundingBox(ymin=0.3, xmin=0.3, ymax=0.5, xmax=0.6),
        confidence=0.89 if certainty == CertaintyStatus.CONFIRMED else 0.41,
        certainty_status=certainty,
        supporting_frame_ids=[frame_id],
    )
    analysis = FrameAnalysis(
        frame_id=frame_id,
        property_id=property_id,
        drone_id=drone_id,
        session_id=session_id,
        frame_index=frame_idx,
        timestamp=ts,
        provider_name="simulation",
        model_name="deterministic-sim-v1",
        scene_summary=scene_summary,
        camera_zone=zone,
        detections=[raw_det],
        frame_quality=FrameQuality(blur_laplacian_var=850.0, brightness_mean=120.0),
        supporting_frame_ids=[frame_id],
    )
    tracked = TrackedObject(
        track_id=track_id,
        entity_id=entity_id,
        property_id=property_id,
        drone_id=drone_id,
        frame_id=frame_id,
        timestamp=ts,
        category=ObjectCategory.VEHICLE,
        sub_label=sub_label,
        dominant_color=color,
        appearance_descriptors=["4_door_sedan"],
        bbox=raw_det.bbox,
        centroid=raw_det.bbox.centroid,
        telemetry_location=telem.location_local,
        camera_zone=zone,
        confidence=raw_det.confidence,
        certainty_status=certainty,
        reid_status=ReIDStatus.CONFIRMED_MATCH,
        reid_confidence=0.87,
        track_state=TrackLifecycleState.CONFIRMED,
        dwell_frames=frame_idx + 1,
        dwell_sec=float(frame_idx * 2),
        supporting_frame_ids=[frame_id],
    )
    entity = EntityProfile(
        entity_id=entity_id,
        property_id=property_id,
        category=ObjectCategory.VEHICLE,
        descriptive_label=f"{color} {sub_label} candidate",
        dominant_color=color,
        appearance_descriptors=["4_door_sedan"],
        first_seen_ts=ts,
        last_seen_ts=ts,
        seen_by_drones=[drone_id],
        sighting_count=frame_idx + 1,
        last_camera_zone=zone,
        last_location_local=telem.location_local,
        identity_confidence=0.87,
        reid_status=ReIDStatus.CONFIRMED_MATCH,
        supporting_frame_ids=[frame_id],
    )
    ctx = ContextualizedFrame(
        frame_id=frame_id,
        property_id=property_id,
        drone_id=drone_id,
        session_id=session_id,
        frame_index=frame_idx,
        timestamp=ts,
        camera_zone=zone,
        telemetry=telem,
        frame_analysis=analysis,
        tracked_objects=[tracked],
        active_entities=[entity],
        sliding_window_summary=f"Active: {track_id}",
    )
    alerts: list[SecurityAlert] = []
    if with_alert:
        alerts.append(
            SecurityAlert(
                alert_id=f"ALT-{session_id}-{frame_idx:03d}",
                event_type=AlertEventType.ZONE_INTRUSION,
                severity=AlertSeverity.HIGH,
                timestamp=ts,
                property_id=property_id,
                drone_id=drone_id,
                session_id=session_id,
                location_zone=zone,
                location_local=telem.location_local,
                location_geo=telem.location_geo,
                confidence=0.89,
                certainty_status=certainty,
                supporting_frame_ids=[frame_id],
                rule_id="RULE-INTRUSION-01",
                rule_name="Restricted Zone Intrusion",
                summary=f"Confirmed {color} {sub_label} inside {zone}.",
                entity_id=entity_id,
                track_id=track_id,
            )
        )
    return ctx, alerts, None


def test_sqlite_fts5_persistence_search_and_multi_drone_queries(tmp_path: Path) -> None:
    """Repository persists multi-drone observations, evidence links, and supports FTS5 queries."""
    db = SQLiteDatabase(tmp_path / "security_test.db")
    repo = SecurityRepository(db)

    t0 = datetime(2026, 11, 26, 22, 30, 0, tzinfo=UTC)
    repo.upsert_session(
        session_id="S-ALPHA",
        property_id="PROP-ALPHA",
        drone_ids=["DRONE-01", "DRONE-02"],
        scenario_id="multi_drone_property_patrol",
        provider_name="simulation",
        model_name="deterministic-sim-v1",
        started_at=t0,
    )
    repo.upsert_session(
        session_id="S-BETA",
        property_id="PROP-BETA",
        drone_ids=["DRONE-01"],
        scenario_id="substation",
        provider_name="simulation",
        model_name="deterministic-sim-v1",
        started_at=t0,
    )

    b1 = _make_bundle(
        frame_idx=0,
        property_id="PROP-ALPHA",
        drone_id="DRONE-01",
        session_id="S-ALPHA",
        zone="MAIN_GATE",
        scene_summary="Dark blue sedan circling near main entry gate.",
        sub_label="sedan",
        color="dark_blue",
        certainty=CertaintyStatus.CONFIRMED,
        with_alert=True,
    )
    b2 = _make_bundle(
        frame_idx=1,
        property_id="PROP-ALPHA",
        drone_id="DRONE-02",
        session_id="S-ALPHA",
        zone="PERIMETER_FENCE",
        scene_summary="Uncertain blurred dark silhouette near east fence.",
        sub_label="sedan",
        color="gray",
        certainty=CertaintyStatus.UNCERTAIN,
        with_alert=False,
    )
    b3 = _make_bundle(
        frame_idx=0,
        property_id="PROP-BETA",
        drone_id="DRONE-01",
        session_id="S-BETA",
        zone="TRANSFORMER_YARD",
        scene_summary="White pickup near transformer yard.",
        sub_label="pickup_truck",
        color="white",
        certainty=CertaintyStatus.CONFIRMED,
        with_alert=False,
    )

    repo.save_frame_bundle(b1[0], b1[1])
    repo.save_frame_bundles_batch([b2, b3])

    # FTS5 search with property & certainty filters
    blue_hits = repo.search_fts("sedan gate", property_id="PROP-ALPHA", certainty_filter="confirmed")
    assert len(blue_hits) == 1
    assert blue_hits[0]["frame_id"] == b1[0].frame_id
    assert blue_hits[0]["drone_id"] == "DRONE-01"

    uncertain_hits = repo.search_fts("silhouette", property_id="PROP-ALPHA", certainty_filter="uncertain")
    assert len(uncertain_hits) == 1
    assert uncertain_hits[0]["drone_id"] == "DRONE-02"

    # Frame details join detections & alert evidence
    details = repo.get_frame_details(b1[0].frame_id)
    assert details is not None
    assert len(details["detections"]) == 1
    assert len(details["alerts"]) == 1
    assert details["alerts"][0]["rule_id"] == "RULE-INTRUSION-01"

    # Alerts query & evidence frame IDs
    alerts = repo.query_alerts(property_id="PROP-ALPHA", severity="high")
    assert len(alerts) == 1
    assert alerts[0]["supporting_frame_ids"] == [b1[0].frame_id]

    # Entities query
    entities_alpha = repo.get_entities(property_id="PROP-ALPHA", dominant_color="gray")
    assert len(entities_alpha) == 1

    # Telemetry summary grouped by (property_id, drone_id)
    summary = repo.get_telemetry_summary()
    assert len(summary) == 3
    sessions = repo.list_sessions(property_id="PROP-ALPHA")
    assert len(sessions) == 1
    assert sessions[0]["drone_ids"] == ["DRONE-01", "DRONE-02"]

    db.close()
