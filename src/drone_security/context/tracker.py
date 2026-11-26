"""Cross-frame short-term object tracker partitioned per (property_id, drone_id)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from drone_security.schemas.telemetry import DroneTelemetry, LocalPoint
from drone_security.schemas.tracking import (
    ReIDSignalBreakdown,
    ReIDStatus,
    TrackLifecycleState,
)
from drone_security.schemas.vision import (
    BoundingBox,
    CertaintyStatus,
    FrameAnalysis,
    ObjectCategory,
    RawDetection,
)


@dataclass(frozen=True)
class TrackerConfig:
    """Configurable weights and lifecycle thresholds for short-term tracking."""

    iou_weight: float = 0.45
    centroid_weight: float = 0.35
    attribute_weight: float = 0.20
    min_match_score: float = 0.40
    max_centroid_distance: float = 0.35
    min_hits_to_confirm: int = 2
    max_lost_frames: int = 2
    max_lost_sec: float = 8.0


@dataclass
class TrackStateRecord:
    """Mutable internal tracklet state maintained across frames for one drone."""

    track_id: str
    property_id: str
    drone_id: str
    category: ObjectCategory
    sub_label: str
    dominant_color: str | None
    appearance_descriptors: list[str]
    bbox: BoundingBox
    centroid: tuple[float, float]
    telemetry_location: LocalPoint
    camera_zone: str | None
    confidence: float
    certainty_status: CertaintyStatus
    first_seen_ts: datetime
    last_seen_ts: datetime
    hit_count: int = 1
    missed_frames: int = 0
    lifecycle_state: TrackLifecycleState = TrackLifecycleState.TENTATIVE
    supporting_frame_ids: list[str] = field(default_factory=list)
    entity_id: str | None = None
    reid_status: ReIDStatus = ReIDStatus.UNCONFIRMED_NEW
    reid_confidence: float = 0.0
    reid_signals: ReIDSignalBreakdown | None = None
    hsv_hist: object | None = None

    @property
    def dwell_sec(self) -> float:
        return round(max(0.0, (self.last_seen_ts - self.first_seen_ts).total_seconds()), 3)


def compute_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Compute Intersection-over-Union for two normalized bounding boxes."""
    inter_ymin = max(a.ymin, b.ymin)
    inter_xmin = max(a.xmin, b.xmin)
    inter_ymax = min(a.ymax, b.ymax)
    inter_xmax = min(a.xmax, b.xmax)
    if inter_ymax <= inter_ymin or inter_xmax <= inter_xmin:
        return 0.0
    inter_area = (inter_ymax - inter_ymin) * (inter_xmax - inter_xmin)
    union_area = a.area + b.area - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def _centroid_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _attribute_similarity(track: TrackStateRecord, det: RawDetection) -> float:
    score = 0.0
    if track.sub_label.lower() == det.sub_label.lower():
        score += 0.4
    if track.dominant_color and det.dominant_color:
        if track.dominant_color.lower() == det.dominant_color.lower():
            score += 0.35
    elif not track.dominant_color and not det.dominant_color:
        score += 0.15
    t_desc = {d.lower() for d in track.appearance_descriptors}
    d_desc = {d.lower() for d in det.appearance_descriptors}
    if t_desc and d_desc:
        union = t_desc | d_desc
        score += 0.25 * (len(t_desc & d_desc) / len(union))
    elif not t_desc and not d_desc:
        score += 0.10
    return min(1.0, score)


def _categories_compatible(a: ObjectCategory, b: ObjectCategory) -> bool:
    if a == b:
        return True
    return ObjectCategory.UNKNOWN in (a, b)


class ObjectTracker:
    """Maintains short-term tracklets isolated per (property_id, drone_id)."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self._config = config or TrackerConfig()
        self._active_tracks: dict[tuple[str, str], dict[str, TrackStateRecord]] = defaultdict(dict)
        self._seq_by_partition: dict[tuple[str, str], int] = defaultdict(int)

    def _next_track_id(self, property_id: str, drone_id: str) -> str:
        key = (property_id, drone_id)
        self._seq_by_partition[key] += 1
        return f"TRK-{drone_id}-{self._seq_by_partition[key]:04d}"

    def get_active_tracks(self, property_id: str, drone_id: str) -> list[TrackStateRecord]:
        """Return currently active (tentative/confirmed) tracklets for a drone."""
        return list(self._active_tracks.get((property_id, drone_id), {}).values())

    def update(
        self,
        analysis: FrameAnalysis,
        *,
        telemetry: DroneTelemetry | None = None,
        hsv_histograms: list[object | None] | None = None,
    ) -> tuple[list[TrackStateRecord], list[str]]:
        """Associate current frame detections with existing tracks and manage lifecycles."""
        key = (analysis.property_id, analysis.drone_id)
        tracks = self._active_tracks[key]
        detections = analysis.detections
        hists = hsv_histograms if hsv_histograms is not None else [None] * len(detections)

        loc = telemetry.location_local if telemetry else LocalPoint(x_m=0.0, y_m=0.0)
        zone = telemetry.camera_zone if telemetry else analysis.camera_zone

        # Build candidate match pairs sorted by composite score descending
        candidate_pairs: list[tuple[float, str, int]] = []
        for track_id, track in tracks.items():
            for det_idx, det in enumerate(detections):
                if not _categories_compatible(track.category, det.category):
                    continue
                dist = _centroid_distance(track.centroid, det.bbox.centroid)
                allowed_dist = self._config.max_centroid_distance * (1.0 + 0.3 * track.missed_frames)
                if dist > allowed_dist:
                    continue
                iou = compute_iou(track.bbox, det.bbox)
                centroid_sim = max(0.0, 1.0 - (dist / max(allowed_dist, 1e-6)))
                attr_sim = _attribute_similarity(track, det)
                score = (
                    self._config.iou_weight * iou
                    + self._config.centroid_weight * centroid_sim
                    + self._config.attribute_weight * attr_sim
                )
                if score >= self._config.min_match_score:
                    candidate_pairs.append((score, track_id, det_idx))

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[str] = set()
        matched_dets: set[int] = set()
        current_frame_tracks: list[TrackStateRecord] = []

        for _, track_id, det_idx in candidate_pairs:
            if track_id in matched_tracks or det_idx in matched_dets:
                continue
            matched_tracks.add(track_id)
            matched_dets.add(det_idx)
            track = tracks[track_id]
            det = detections[det_idx]

            track.category = (
                det.category if det.category != ObjectCategory.UNKNOWN else track.category
            )
            track.sub_label = det.sub_label
            if det.dominant_color:
                track.dominant_color = det.dominant_color
            if det.appearance_descriptors:
                merged = list(dict.fromkeys(track.appearance_descriptors + det.appearance_descriptors))
                track.appearance_descriptors = merged
            track.bbox = det.bbox
            track.centroid = det.bbox.centroid
            track.telemetry_location = loc
            track.camera_zone = zone
            track.confidence = det.confidence
            track.certainty_status = det.certainty_status
            track.last_seen_ts = analysis.timestamp
            track.hit_count += 1
            track.missed_frames = 0
            if analysis.frame_id not in track.supporting_frame_ids:
                track.supporting_frame_ids.append(analysis.frame_id)
            if hists[det_idx] is not None:
                track.hsv_hist = hists[det_idx]

            if (
                track.hit_count >= self._config.min_hits_to_confirm
                and det.certainty_status == CertaintyStatus.CONFIRMED
            ):
                track.lifecycle_state = TrackLifecycleState.CONFIRMED
            current_frame_tracks.append(track)

        # Spawn new tracks for unmatched detections
        for det_idx, det in enumerate(detections):
            if det_idx in matched_dets:
                continue
            new_id = self._next_track_id(analysis.property_id, analysis.drone_id)
            initial_state = (
                TrackLifecycleState.CONFIRMED
                if (
                    self._config.min_hits_to_confirm <= 1
                    and det.certainty_status == CertaintyStatus.CONFIRMED
                )
                else TrackLifecycleState.TENTATIVE
            )
            record = TrackStateRecord(
                track_id=new_id,
                property_id=analysis.property_id,
                drone_id=analysis.drone_id,
                category=det.category,
                sub_label=det.sub_label,
                dominant_color=det.dominant_color,
                appearance_descriptors=list(det.appearance_descriptors),
                bbox=det.bbox,
                centroid=det.bbox.centroid,
                telemetry_location=loc,
                camera_zone=zone,
                confidence=det.confidence,
                certainty_status=det.certainty_status,
                first_seen_ts=analysis.timestamp,
                last_seen_ts=analysis.timestamp,
                hit_count=1,
                missed_frames=0,
                lifecycle_state=initial_state,
                supporting_frame_ids=[analysis.frame_id],
                hsv_hist=hists[det_idx],
            )
            tracks[new_id] = record
            matched_tracks.add(new_id)
            current_frame_tracks.append(record)

        # Age unmatched tracks and retire lost tracks
        lost_ids: list[str] = []
        for track_id in list(tracks.keys()):
            if track_id in matched_tracks:
                continue
            track = tracks[track_id]
            track.missed_frames += 1
            gap_sec = (analysis.timestamp - track.last_seen_ts).total_seconds()
            if (
                track.missed_frames > self._config.max_lost_frames
                or gap_sec > self._config.max_lost_sec
            ):
                track.lifecycle_state = TrackLifecycleState.LOST
                lost_ids.append(track_id)
                del tracks[track_id]

        return current_frame_tracks, lost_ids
