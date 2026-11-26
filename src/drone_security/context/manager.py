"""Sliding-window cross-frame context orchestrator across multiple properties and drones."""

from __future__ import annotations

from collections import defaultdict, deque

import cv2
import numpy as np

from drone_security.context.reid import ReIDConfig, VehicleAndObjectReIdentifier
from drone_security.context.tracker import ObjectTracker, TrackerConfig, TrackStateRecord
from drone_security.ingestion.video_processor import compute_hsv_histogram
from drone_security.schemas.ingestion import FramePacket
from drone_security.schemas.telemetry import LocalPoint
from drone_security.schemas.tracking import ContextualizedFrame, TrackedObject
from drone_security.schemas.vision import FrameAnalysis


class ContextManager:
    """Maintains sliding-window cross-frame memory, tracking, and property-scoped Re-ID."""

    def __init__(
        self,
        *,
        window_size: int = 20,
        window_sec: float = 300.0,
        tracker_config: TrackerConfig | None = None,
        reid_config: ReIDConfig | None = None,
    ) -> None:
        self._window_size = max(1, window_size)
        self._window_sec = max(1.0, window_sec)
        self._tracker = ObjectTracker(tracker_config)
        self._reid = VehicleAndObjectReIdentifier(reid_config)
        self._windows: dict[tuple[str, str], deque[ContextualizedFrame]] = defaultdict(deque)

    @property
    def tracker(self) -> ObjectTracker:
        return self._tracker

    @property
    def reid(self) -> VehicleAndObjectReIdentifier:
        return self._reid

    def get_window(self, property_id: str, drone_id: str) -> list[ContextualizedFrame]:
        """Return current sliding-window frames for a specific (property_id, drone_id)."""
        return list(self._windows.get((property_id, drone_id), ()))

    def _to_tracked_object(
        self,
        record: TrackStateRecord,
        frame_id: str,
    ) -> TrackedObject:
        return TrackedObject(
            track_id=record.track_id,
            entity_id=record.entity_id or "UNASSIGNED",
            property_id=record.property_id,
            drone_id=record.drone_id,
            frame_id=frame_id,
            timestamp=record.last_seen_ts,
            category=record.category,
            sub_label=record.sub_label,
            dominant_color=record.dominant_color,
            appearance_descriptors=list(record.appearance_descriptors),
            bbox=record.bbox,
            centroid=record.centroid,
            telemetry_location=record.telemetry_location or LocalPoint(x_m=0.0, y_m=0.0),
            camera_zone=record.camera_zone,
            confidence=record.confidence,
            certainty_status=record.certainty_status,
            reid_status=record.reid_status,
            reid_confidence=record.reid_confidence,
            reid_signals=record.reid_signals,
            track_state=record.lifecycle_state,
            dwell_frames=record.hit_count,
            dwell_sec=record.dwell_sec,
            supporting_frame_ids=list(record.supporting_frame_ids),
        )

    def _build_window_summary(
        self,
        window: deque[ContextualizedFrame],
        current_tracks: list[TrackedObject],
        lost_ids: list[str],
    ) -> str:
        zone = current_tracks[0].camera_zone if current_tracks else "PROPERTY"
        parts = [f"Window={len(window)} frame(s)"]
        if current_tracks:
            labels = ", ".join(
                f"{t.track_id}/{t.entity_id}({t.sub_label}, {t.track_state.value}, dwell={t.dwell_sec:.1f}s)"
                for t in current_tracks
            )
            parts.append(f"Active in {zone}: {labels}")
        else:
            parts.append("No active tracks")
        if lost_ids:
            parts.append(f"Lost tracks: {', '.join(lost_ids)}")
        return " | ".join(parts)

    def process_frame(
        self,
        frame_packet: FramePacket,
        analysis: FrameAnalysis,
        *,
        image_bgr: np.ndarray | None = None,
    ) -> ContextualizedFrame:
        """Update short-term tracks, resolve recurring entities, and advance sliding memory."""
        img = image_bgr
        if (
            img is None
            and frame_packet.frame.image_path is not None
            and frame_packet.frame.image_path.exists()
        ):
            img = cv2.imread(str(frame_packet.frame.image_path))

        hists: list[object | None] = []
        for det in analysis.detections:
            if img is not None and img.size > 0:
                hists.append(compute_hsv_histogram(img, det.bbox))
            else:
                hists.append(None)

        track_records, lost_ids = self._tracker.update(
            analysis,
            telemetry=frame_packet.telemetry,
            hsv_histograms=hists,
        )
        touched_entities = self._reid.resolve_tracks(track_records)
        tracked_objects = [
            self._to_tracked_object(rec, analysis.frame_id) for rec in track_records
        ]

        key = (analysis.property_id, analysis.drone_id)
        window = self._windows[key]
        while window and (
            len(window) >= self._window_size
            or (analysis.timestamp - window[0].timestamp).total_seconds() > self._window_sec
        ):
            window.popleft()

        zone = (
            frame_packet.telemetry.camera_zone
            if frame_packet.telemetry
            else analysis.camera_zone
        )
        ctx_frame = ContextualizedFrame(
            frame_id=analysis.frame_id,
            property_id=analysis.property_id,
            drone_id=analysis.drone_id,
            session_id=analysis.session_id,
            frame_index=analysis.frame_index,
            timestamp=analysis.timestamp,
            camera_zone=zone,
            telemetry=frame_packet.telemetry,
            frame_analysis=analysis,
            tracked_objects=tracked_objects,
            lost_track_ids=lost_ids,
            active_entities=touched_entities,
            sliding_window_summary="",
        )
        window.append(ctx_frame)
        ctx_frame = ctx_frame.model_copy(
            update={
                "sliding_window_summary": self._build_window_summary(
                    window, tracked_objects, lost_ids
                )
            }
        )
        window[-1] = ctx_frame
        return ctx_frame
