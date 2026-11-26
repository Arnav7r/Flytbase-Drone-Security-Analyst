"""Automated unit tests for Phase 4: cross-frame tracking, lifecycle, context window, and Re-ID."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from drone_security.context import (
    ContextManager,
    ReIDConfig,
    TrackerConfig,
)
from drone_security.schemas.ingestion import ExtractedFrame, FramePacket, SyncStatus
from drone_security.schemas.telemetry import (
    DockStatus,
    DroneState,
    DroneTelemetry,
    GeoPoint,
    LocalPoint,
)
from drone_security.schemas.tracking import ReIDStatus, TrackLifecycleState
from drone_security.schemas.vision import (
    BoundingBox,
    CertaintyStatus,
    FrameAnalysis,
    FrameQuality,
    ObjectCategory,
    RawDetection,
    VisibilityCondition,
)


def _packet_and_analysis(
    *,
    frame_idx: int,
    elapsed_sec: float,
    detections: list[RawDetection],
    property_id: str = "PROP-ALPHA",
    drone_id: str = "DRONE-01",
    session_id: str = "S-CTX",
    camera_zone: str = "MAIN_GATE",
    loc_xy: tuple[float, float] = (25.0, 0.0),
) -> tuple[FramePacket, FrameAnalysis]:
    ts = datetime(2026, 11, 26, 22, 30, 0, tzinfo=UTC) + timedelta(seconds=elapsed_sec)
    frame_id = f"{session_id}-{property_id}-{drone_id}-F{frame_idx:05d}"
    frame = ExtractedFrame(
        frame_id=frame_id,
        property_id=property_id,
        drone_id=drone_id,
        session_id=session_id,
        frame_index=frame_idx,
        timestamp=ts,
        elapsed_sec=elapsed_sec,
        width=640,
        height=360,
        quality=FrameQuality(blur_laplacian_var=900.0, brightness_mean=130.0),
    )
    telem = DroneTelemetry(
        telemetry_id=f"{session_id}-{drone_id}-T{frame_idx:04d}",
        property_id=property_id,
        drone_id=drone_id,
        session_id=session_id,
        timestamp=ts,
        elapsed_sec=elapsed_sec,
        drone_state=DroneState.PATROL,
        dock_status=DockStatus.UNDOCKED,
        battery_pct=95.0,
        altitude_m=20.0,
        speed_mps=4.0,
        heading_deg=90.0,
        gimbal_pitch_deg=-35.0,
        location_geo=GeoPoint(lat=18.5204, lon=73.8569),
        location_local=LocalPoint(x_m=loc_xy[0], y_m=loc_xy[1]),
        camera_zone=camera_zone,
    )
    pkt = FramePacket(frame=frame, telemetry=telem, sync_status=SyncStatus.MATCHED, time_offset_ms=0.0)
    analysis = FrameAnalysis(
        frame_id=frame_id,
        property_id=property_id,
        drone_id=drone_id,
        session_id=session_id,
        frame_index=frame_idx,
        timestamp=ts,
        provider_name="simulation",
        model_name="deterministic-sim-v1",
        scene_summary="Synthetic context test frame.",
        camera_zone=camera_zone,
        detections=[
            d.model_copy(update={"supporting_frame_ids": [frame_id]}) for d in detections
        ],
        supporting_frame_ids=[frame_id],
    )
    return pkt, analysis


def _det(
    *,
    category: ObjectCategory = ObjectCategory.VEHICLE,
    sub_label: str = "sedan",
    color: str | None = "dark_blue",
    descriptors: list[str] | None = None,
    bbox: tuple[float, float, float, float] = (0.30, 0.25, 0.50, 0.45),
    confidence: float = 0.91,
    certainty: CertaintyStatus = CertaintyStatus.CONFIRMED,
    visibility: VisibilityCondition = VisibilityCondition.CLEAR,
) -> RawDetection:
    return RawDetection(
        category=category,
        sub_label=sub_label,
        dominant_color=color,
        appearance_descriptors=descriptors if descriptors is not None else ["4_door_sedan", "silver_wheels"],
        activity="moving",
        bbox=BoundingBox(ymin=bbox[0], xmin=bbox[1], ymax=bbox[2], xmax=bbox[3]),
        confidence=confidence,
        certainty_status=certainty,
        visibility=visibility,
    )


def test_continuous_tracking_lifecycle_tentative_confirmed_lost() -> None:
    """Tracks transition TENTATIVE -> CONFIRMED -> LOST and accumulate dwell & supporting frames."""
    ctx = ContextManager(
        window_size=3,
        tracker_config=TrackerConfig(min_hits_to_confirm=2, max_lost_frames=1, max_lost_sec=5.0),
    )

    # Frame 0: initial sighting -> TENTATIVE
    p0, a0 = _packet_and_analysis(
        frame_idx=0, elapsed_sec=0.0, detections=[_det(bbox=(0.30, 0.20, 0.50, 0.40))]
    )
    c0 = ctx.process_frame(p0, a0)
    assert len(c0.tracked_objects) == 1
    assert c0.tracked_objects[0].track_state == TrackLifecycleState.TENTATIVE
    tid = c0.tracked_objects[0].track_id

    # Frame 1: shifted slightly -> same track_id, promoted to CONFIRMED
    p1, a1 = _packet_and_analysis(
        frame_idx=1, elapsed_sec=2.0, detections=[_det(bbox=(0.31, 0.24, 0.51, 0.44))]
    )
    c1 = ctx.process_frame(p1, a1)
    assert c1.tracked_objects[0].track_id == tid
    assert c1.tracked_objects[0].track_state == TrackLifecycleState.CONFIRMED
    assert c1.tracked_objects[0].dwell_frames == 2
    assert c1.tracked_objects[0].dwell_sec == 2.0
    assert c1.tracked_objects[0].supporting_frame_ids == [a0.frame_id, a1.frame_id]

    # Frame 2: brief 1-frame occlusion (missed_frames=1 <= max_lost_frames=1) -> still kept
    p2, a2 = _packet_and_analysis(frame_idx=2, elapsed_sec=4.0, detections=[])
    c2 = ctx.process_frame(p2, a2)
    assert c2.lost_track_ids == []

    # Frame 3: still absent -> missed_frames=2 > max_lost_frames=1 -> transitions to LOST
    p3, a3 = _packet_and_analysis(frame_idx=3, elapsed_sec=6.0, detections=[])
    c3 = ctx.process_frame(p3, a3)
    assert c3.lost_track_ids == [tid]

    # Sliding window retains at most window_size=3 frames
    window = ctx.get_window("PROP-ALPHA", "DRONE-01")
    assert len(window) == 3
    assert [w.frame_index for w in window] == [1, 2, 3]


def test_temporary_occlusion_retains_track_and_long_gap_reidentifies_vehicle() -> None:
    """Brief occlusion preserves track_id; extended gap creates new track_id re-linked to entity_id."""
    ctx = ContextManager(
        tracker_config=TrackerConfig(min_hits_to_confirm=2, max_lost_frames=1, max_lost_sec=4.0),
    )

    img_blue = np.full((180, 320, 3), 80, dtype=np.uint8)
    img_blue[50:95, 60:145] = (120, 45, 20)  # dark_blue BGR

    p0, a0 = _packet_and_analysis(
        frame_idx=0,
        elapsed_sec=0.0,
        camera_zone="MAIN_GATE",
        loc_xy=(25.0, 0.0),
        detections=[_det(bbox=(0.28, 0.19, 0.53, 0.45))],
    )
    c0 = ctx.process_frame(p0, a0, image_bgr=img_blue)
    first_track_id = c0.tracked_objects[0].track_id
    first_entity_id = c0.tracked_objects[0].entity_id

    # 1 missed frame (brief occlusion) -> resumes same track_id
    p1, a1 = _packet_and_analysis(frame_idx=1, elapsed_sec=2.0, detections=[])
    ctx.process_frame(p1, a1, image_bgr=img_blue)

    p2, a2 = _packet_and_analysis(
        frame_idx=2,
        elapsed_sec=4.0,
        camera_zone="MAIN_GATE",
        loc_xy=(27.0, 2.0),
        detections=[_det(bbox=(0.29, 0.21, 0.54, 0.47))],
    )
    c2 = ctx.process_frame(p2, a2, image_bgr=img_blue)
    assert c2.tracked_objects[0].track_id == first_track_id
    assert c2.tracked_objects[0].entity_id == first_entity_id

    # Extended absence (> max_lost_frames) -> retires track, then re-appears at DRIVEWAY
    for idx, sec in ((3, 6.0), (4, 8.0)):
        pe, ae = _packet_and_analysis(frame_idx=idx, elapsed_sec=sec, detections=[])
        ctx.process_frame(pe, ae, image_bgr=img_blue)

    img_blue_moved = np.full((180, 320, 3), 80, dtype=np.uint8)
    img_blue_moved[55:100, 120:205] = (120, 45, 20)
    p5, a5 = _packet_and_analysis(
        frame_idx=5,
        elapsed_sec=20.0,
        camera_zone="DRIVEWAY",
        loc_xy=(35.0, 22.0),
        detections=[_det(bbox=(0.30, 0.37, 0.55, 0.64))],
    )
    c5 = ctx.process_frame(p5, a5, image_bgr=img_blue_moved)
    reid_obj = c5.tracked_objects[0]
    assert reid_obj.track_id != first_track_id
    assert reid_obj.entity_id == first_entity_id
    assert reid_obj.reid_status == ReIDStatus.CONFIRMED_MATCH
    assert reid_obj.reid_confidence >= 0.78
    assert reid_obj.reid_signals is not None
    assert reid_obj.reid_signals.dominant_color_score == 1.0


def test_cross_drone_reid_and_cross_property_isolation() -> None:
    """Re-ID links sightings across drones on same property but isolates across properties."""
    ctx = ContextManager()
    red_pickup = _det(
        sub_label="pickup_truck",
        color="red",
        descriptors=["open_bed_pickup", "roof_rack"],
        bbox=(0.30, 0.25, 0.52, 0.50),
    )

    # DRONE-01 sees red pickup on PROP-ALPHA at MAIN_GATE
    p_a1, a_a1 = _packet_and_analysis(
        frame_idx=0,
        elapsed_sec=0.0,
        property_id="PROP-ALPHA",
        drone_id="DRONE-01",
        camera_zone="MAIN_GATE",
        loc_xy=(25.0, 0.0),
        detections=[red_pickup],
    )
    c_a1 = ctx.process_frame(p_a1, a_a1)
    alpha_entity_id = c_a1.tracked_objects[0].entity_id

    # DRONE-02 sees same red pickup on PROP-ALPHA 15s later at LOADING_BAY
    p_a2, a_a2 = _packet_and_analysis(
        frame_idx=0,
        elapsed_sec=15.0,
        property_id="PROP-ALPHA",
        drone_id="DRONE-02",
        camera_zone="LOADING_BAY",
        loc_xy=(-10.0, 30.0),
        detections=[red_pickup],
    )
    c_a2 = ctx.process_frame(p_a2, a_a2)
    assert c_a2.tracked_objects[0].entity_id == alpha_entity_id
    assert c_a2.tracked_objects[0].reid_status == ReIDStatus.CONFIRMED_MATCH

    alpha_profile = ctx.reid.get_entities("PROP-ALPHA")[0]
    assert alpha_profile.seen_by_drones == ["DRONE-01", "DRONE-02"]
    assert len(alpha_profile.supporting_frame_ids) == 2

    # Identical red pickup at PROP-BETA must NEVER link to PROP-ALPHA's entity_id
    p_b1, a_b1 = _packet_and_analysis(
        frame_idx=0,
        elapsed_sec=20.0,
        property_id="PROP-BETA",
        drone_id="DRONE-01",
        camera_zone="TRANSFORMER_YARD",
        loc_xy=(25.0, 10.0),
        detections=[red_pickup],
    )
    c_b1 = ctx.process_frame(p_b1, a_b1)
    assert c_b1.tracked_objects[0].entity_id != alpha_entity_id
    assert c_b1.tracked_objects[0].reid_status == ReIDStatus.UNCONFIRMED_NEW


def test_ambiguous_similar_vehicles_and_uncertain_sightings_never_overclaim_identity() -> None:
    """Two similar white sedans or uncertain detections must downgrade to TENTATIVE_MATCH, not CONFIRMED_MATCH."""
    ctx = ContextManager(
        tracker_config=TrackerConfig(max_lost_frames=0, max_lost_sec=1.0),
        reid_config=ReIDConfig(ambiguity_margin=0.08),
    )

    white_sedan_left = _det(
        sub_label="sedan",
        color="white",
        descriptors=["4_door_sedan"],
        bbox=(0.30, 0.10, 0.45, 0.25),
    )
    white_sedan_right = _det(
        sub_label="sedan",
        color="white",
        descriptors=["4_door_sedan"],
        bbox=(0.30, 0.65, 0.45, 0.80),
    )

    # Frame 0: Two visually identical white sedans appear concurrently -> two distinct entities
    p0, a0 = _packet_and_analysis(
        frame_idx=0,
        elapsed_sec=0.0,
        detections=[white_sedan_left, white_sedan_right],
    )
    c0 = ctx.process_frame(p0, a0)
    assert len(c0.tracked_objects) == 2
    ent_ids = {t.entity_id for t in c0.tracked_objects}
    assert len(ent_ids) == 2

    # Retire active tracks cleanly
    p1, a1 = _packet_and_analysis(frame_idx=1, elapsed_sec=5.0, detections=[])
    ctx.process_frame(p1, a1)

    # Frame 2: One white sedan returns in the middle -> ambiguous tie -> TENTATIVE_MATCH
    white_sedan_mid = _det(
        sub_label="sedan",
        color="white",
        descriptors=["4_door_sedan"],
        bbox=(0.30, 0.37, 0.45, 0.52),
    )
    p2, a2 = _packet_and_analysis(frame_idx=2, elapsed_sec=10.0, detections=[white_sedan_mid])
    c2 = ctx.process_frame(p2, a2)
    assert c2.tracked_objects[0].reid_status == ReIDStatus.TENTATIVE_MATCH

    # Frame 3: Uncertain low-light detection of red pickup after clearing -> never CONFIRMED_MATCH
    p_clear, a_clear = _packet_and_analysis(frame_idx=3, elapsed_sec=14.0, detections=[])
    ctx.process_frame(p_clear, a_clear)

    uncertain_sedan = _det(
        sub_label="sedan",
        color="white",
        descriptors=[],
        bbox=(0.30, 0.37, 0.45, 0.52),
        confidence=0.45,
        certainty=CertaintyStatus.UNCERTAIN,
        visibility=VisibilityCondition.LOW_LIGHT,
    )
    p4, a4 = _packet_and_analysis(frame_idx=4, elapsed_sec=18.0, detections=[uncertain_sedan])
    c4 = ctx.process_frame(p4, a4)
    assert c4.tracked_objects[0].reid_status != ReIDStatus.CONFIRMED_MATCH
    assert c4.tracked_objects[0].track_state == TrackLifecycleState.TENTATIVE
