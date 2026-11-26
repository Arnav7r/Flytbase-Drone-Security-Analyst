"""Multi-signal vehicle and object Re-ID strictly isolated per property_id."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from drone_security.context.tracker import TrackStateRecord
from drone_security.schemas.telemetry import LocalPoint
from drone_security.schemas.tracking import (
    EntityProfile,
    ReIDSignalBreakdown,
    ReIDStatus,
)
from drone_security.schemas.vision import BoundingBox, CertaintyStatus, ObjectCategory

_COMPATIBLE_COLOR_GROUPS: tuple[set[str], ...] = (
    {"blue", "dark_blue"},
    {"black", "gray"},
    {"red", "orange"},
)


@dataclass(frozen=True)
class ReIDConfig:
    """Configurable similarity weights and strict evidence gating thresholds."""

    confirmed_match_threshold: float = 0.78
    tentative_match_threshold: float = 0.56
    ambiguity_margin: float = 0.06
    max_reid_gap_sec: float = 3600.0
    max_plausible_speed_mps: float = 35.0

    # Composite weights across the 7 explicit signal dimensions (summing to 1.0)
    weight_category: float = 0.16
    weight_dominant_color: float = 0.22
    weight_appearance: float = 0.22
    weight_bbox_geometry: float = 0.10
    weight_centroid_proximity: float = 0.08
    weight_temporal_plausibility: float = 0.10
    weight_telemetry_location: float = 0.12


@dataclass
class _EntityMemory:
    """Internal mutable entity state scoped strictly within a single property_id."""

    profile: EntityProfile
    last_bbox: BoundingBox
    last_centroid: tuple[float, float]
    last_drone_id: str
    last_sub_label: str
    hsv_hist: np.ndarray | None = None
    active_track_ids: set[str] = field(default_factory=set)


def _color_similarity(c1: str | None, c2: str | None) -> float:
    if not c1 or not c2:
        return 0.45
    n1, n2 = c1.strip().lower(), c2.strip().lower()
    if n1 == n2:
        return 1.0
    for group in _COMPATIBLE_COLOR_GROUPS:
        if n1 in group and n2 in group:
            return 0.75
    return 0.05


def _appearance_similarity(
    d1: list[str],
    d2: list[str],
    h1: np.ndarray | None,
    h2: np.ndarray | None,
) -> float:
    s1 = {x.lower() for x in d1}
    s2 = {x.lower() for x in d2}
    if s1 and s2:
        text_sim = len(s1 & s2) / len(s1 | s2)
    elif not s1 and not s2:
        text_sim = 0.4
    else:
        text_sim = 0.2

    if h1 is not None and h2 is not None and h1.shape == h2.shape:
        cos_sim = float(np.clip(np.dot(h1, h2), 0.0, 1.0))
        return 0.55 * text_sim + 0.45 * cos_sim
    return text_sim


def _bbox_geometry_similarity(b1: BoundingBox, b2: BoundingBox) -> float:
    ar_ratio = min(b1.aspect_ratio, b2.aspect_ratio) / max(b1.aspect_ratio, b2.aspect_ratio)
    area_ratio = min(b1.area, b2.area) / max(b1.area, b2.area)
    return 0.6 * ar_ratio + 0.4 * area_ratio


def _temporal_and_spatial_scores(
    *,
    prev_ts: datetime,
    curr_ts: datetime,
    prev_loc: LocalPoint | None,
    curr_loc: LocalPoint,
    prev_zone: str | None,
    curr_zone: str | None,
    prev_drone_id: str,
    curr_drone_id: str,
    cfg: ReIDConfig,
) -> tuple[float, float]:
    dt_sec = (curr_ts - prev_ts).total_seconds()
    if dt_sec < 0.0 or dt_sec > cfg.max_reid_gap_sec:
        return 0.0, 0.0

    # Temporal plausibility: penalize near-simultaneous cross-drone sightings far apart
    if prev_loc is not None:
        dist_m = math.hypot(curr_loc.x_m - prev_loc.x_m, curr_loc.y_m - prev_loc.y_m)
    else:
        dist_m = 0.0

    if prev_drone_id != curr_drone_id and dt_sec < 1.5 and dist_m > 25.0:
        temporal_score = 0.15
    else:
        temporal_score = max(0.35, 1.0 - (dt_sec / cfg.max_reid_gap_sec) * 0.5)

    # Telemetry location plausibility given travel speed
    max_reachable_m = max(15.0, cfg.max_plausible_speed_mps * max(dt_sec, 1.0))
    if dist_m > max_reachable_m:
        location_score = max(0.05, max_reachable_m / (dist_m + 1e-6))
    elif prev_zone and curr_zone and prev_zone == curr_zone:
        location_score = 1.0
    else:
        location_score = max(0.45, 1.0 - min(dist_m, 150.0) / 250.0)

    return round(temporal_score, 4), round(location_score, 4)


class VehicleAndObjectReIdentifier:
    """Links recurring objects/vehicles into EntityProfiles per property_id without over-claiming."""

    def __init__(self, config: ReIDConfig | None = None) -> None:
        self._config = config or ReIDConfig()
        self._entities_by_property: dict[str, dict[str, _EntityMemory]] = defaultdict(dict)
        self._seq_by_property: dict[str, int] = defaultdict(int)

    def _next_entity_id(self, property_id: str) -> str:
        self._seq_by_property[property_id] += 1
        return f"ENT-{property_id}-{self._seq_by_property[property_id]:04d}"

    def get_entities(self, property_id: str) -> list[EntityProfile]:
        """Return all EntityProfiles tracked on a specific property_id."""
        return [mem.profile for mem in self._entities_by_property.get(property_id, {}).values()]

    def _descriptive_label(self, track: TrackStateRecord) -> str:
        color_part = f"{track.dominant_color} " if track.dominant_color else ""
        return f"{color_part}{track.sub_label} candidate"

    def _has_sufficient_visual_evidence(self, track: TrackStateRecord) -> bool:
        if track.certainty_status != CertaintyStatus.CONFIRMED:
            return False
        has_color = bool(track.dominant_color and track.dominant_color.lower() != "unknown")
        has_desc = bool(track.appearance_descriptors) or track.hsv_hist is not None
        return has_color and has_desc

    def _score_candidate(
        self,
        track: TrackStateRecord,
        mem: _EntityMemory,
    ) -> tuple[float, ReIDSignalBreakdown]:
        profile = mem.profile
        if track.category != profile.category:
            return 0.0, ReIDSignalBreakdown(
                category_score=0.0,
                dominant_color_score=0.0,
                appearance_score=0.0,
                bbox_geometry_score=0.0,
                centroid_proximity_score=0.0,
                temporal_plausibility_score=0.0,
                telemetry_location_score=0.0,
            )

        category_score = 1.0 if track.sub_label.lower() == mem.last_sub_label.lower() else 0.7
        color_score = _color_similarity(track.dominant_color, profile.dominant_color)
        appearance_score = _appearance_similarity(
            track.appearance_descriptors,
            profile.appearance_descriptors,
            track.hsv_hist if isinstance(track.hsv_hist, np.ndarray) else None,
            mem.hsv_hist,
        )
        bbox_score = _bbox_geometry_similarity(track.bbox, mem.last_bbox)

        c_dist = math.hypot(
            track.centroid[0] - mem.last_centroid[0],
            track.centroid[1] - mem.last_centroid[1],
        )
        if track.drone_id == mem.last_drone_id:
            centroid_score = max(0.0, 1.0 - c_dist)
        else:
            # Across different drones, pixel centroids are less informative than appearance & telemetry
            centroid_score = max(0.35, 0.75 - 0.5 * c_dist)

        temporal_score, location_score = _temporal_and_spatial_scores(
            prev_ts=profile.last_seen_ts,
            curr_ts=track.last_seen_ts,
            prev_loc=profile.last_location_local,
            curr_loc=track.telemetry_location,
            prev_zone=profile.last_camera_zone,
            curr_zone=track.camera_zone,
            prev_drone_id=mem.last_drone_id,
            curr_drone_id=track.drone_id,
            cfg=self._config,
        )

        breakdown = ReIDSignalBreakdown(
            category_score=round(category_score, 4),
            dominant_color_score=round(color_score, 4),
            appearance_score=round(appearance_score, 4),
            bbox_geometry_score=round(bbox_score, 4),
            centroid_proximity_score=round(centroid_score, 4),
            temporal_plausibility_score=round(temporal_score, 4),
            telemetry_location_score=round(location_score, 4),
        )
        cfg = self._config
        composite = (
            cfg.weight_category * category_score
            + cfg.weight_dominant_color * color_score
            + cfg.weight_appearance * appearance_score
            + cfg.weight_bbox_geometry * bbox_score
            + cfg.weight_centroid_proximity * centroid_score
            + cfg.weight_temporal_plausibility * temporal_score
            + cfg.weight_telemetry_location * location_score
        )
        return round(min(1.0, max(0.0, composite)), 4), breakdown

    def _update_entity_memory(
        self,
        mem: _EntityMemory,
        track: TrackStateRecord,
        status: ReIDStatus,
        confidence: float,
    ) -> None:
        p = mem.profile
        merged_desc = list(dict.fromkeys(p.appearance_descriptors + track.appearance_descriptors))
        merged_drones = list(dict.fromkeys([*p.seen_by_drones, track.drone_id]))
        merged_frames = list(dict.fromkeys([*p.supporting_frame_ids, *track.supporting_frame_ids]))
        mem.profile = p.model_copy(
            update={
                "dominant_color": p.dominant_color or track.dominant_color,
                "appearance_descriptors": merged_desc,
                "last_seen_ts": max(p.last_seen_ts, track.last_seen_ts),
                "seen_by_drones": merged_drones,
                "sighting_count": p.sighting_count + 1,
                "last_camera_zone": track.camera_zone,
                "last_location_local": track.telemetry_location,
                "identity_confidence": confidence,
                "reid_status": status,
                "supporting_frame_ids": merged_frames,
            }
        )
        mem.last_bbox = track.bbox
        mem.last_centroid = track.centroid
        mem.last_drone_id = track.drone_id
        mem.last_sub_label = track.sub_label
        if isinstance(track.hsv_hist, np.ndarray):
            if mem.hsv_hist is None:
                mem.hsv_hist = track.hsv_hist
            else:
                blended = 0.7 * mem.hsv_hist + 0.3 * track.hsv_hist
                norm = float(np.linalg.norm(blended))
                mem.hsv_hist = blended / norm if norm > 0 else blended
        mem.active_track_ids.add(track.track_id)

    def resolve_tracks(self, tracks: list[TrackStateRecord]) -> list[EntityProfile]:
        """Assign or re-identify EntityProfiles for all current tracks on their property."""
        touched_entities: dict[str, EntityProfile] = {}

        for track in tracks:
            prop_entities = self._entities_by_property[track.property_id]

            # Case 1: Tracklet already bound to an EntityProfile from previous consecutive frames
            if track.entity_id and track.entity_id in prop_entities:
                mem = prop_entities[track.entity_id]
                self._update_entity_memory(
                    mem, track, track.reid_status, max(track.reid_confidence, track.confidence)
                )
                touched_entities[mem.profile.entity_id] = mem.profile
                continue

            # Case 2: New tracklet — evaluate multi-signal Re-ID strictly within same property_id
            scored: list[tuple[float, ReIDSignalBreakdown, str]] = []
            for entity_id, mem in prop_entities.items():
                # Never match against an entity that is concurrently active in the same frame on another track
                if any(
                    other.track_id != track.track_id and other.entity_id == entity_id
                    for other in tracks
                ):
                    continue
                score, breakdown = self._score_candidate(track, mem)
                if score > 0.0:
                    scored.append((score, breakdown, entity_id))

            scored.sort(key=lambda item: item[0], reverse=True)
            sufficient_evidence = self._has_sufficient_visual_evidence(track)

            if scored:
                best_score, best_breakdown, best_entity_id = scored[0]
                second_score = scored[1][0] if len(scored) > 1 else 0.0
                is_ambiguous = (best_score - second_score) < self._config.ambiguity_margin

                # Guardrail: Never claim exact identity if ambiguous or visual evidence is insufficient
                if (
                    best_score >= self._config.confirmed_match_threshold
                    and sufficient_evidence
                    and not is_ambiguous
                    and track.category != ObjectCategory.UNKNOWN
                ):
                    mem = prop_entities[best_entity_id]
                    track.entity_id = best_entity_id
                    track.reid_status = ReIDStatus.CONFIRMED_MATCH
                    track.reid_confidence = best_score
                    track.reid_signals = best_breakdown
                    self._update_entity_memory(mem, track, ReIDStatus.CONFIRMED_MATCH, best_score)
                    touched_entities[best_entity_id] = mem.profile
                    continue

                if best_score >= self._config.tentative_match_threshold:
                    mem = prop_entities[best_entity_id]
                    track.entity_id = best_entity_id
                    track.reid_status = ReIDStatus.TENTATIVE_MATCH
                    track.reid_confidence = best_score
                    track.reid_signals = best_breakdown
                    self._update_entity_memory(mem, track, ReIDStatus.TENTATIVE_MATCH, best_score)
                    touched_entities[best_entity_id] = mem.profile
                    continue

            # Case 3: Create new EntityProfile scoped to this property_id
            new_entity_id = self._next_entity_id(track.property_id)
            track.entity_id = new_entity_id
            track.reid_status = ReIDStatus.UNCONFIRMED_NEW
            track.reid_confidence = round(track.confidence if sufficient_evidence else min(0.5, track.confidence), 4)
            track.reid_signals = None

            profile = EntityProfile(
                entity_id=new_entity_id,
                property_id=track.property_id,
                category=track.category,
                descriptive_label=self._descriptive_label(track),
                dominant_color=track.dominant_color,
                appearance_descriptors=list(track.appearance_descriptors),
                first_seen_ts=track.first_seen_ts,
                last_seen_ts=track.last_seen_ts,
                seen_by_drones=[track.drone_id],
                sighting_count=1,
                last_camera_zone=track.camera_zone,
                last_location_local=track.telemetry_location,
                identity_confidence=track.reid_confidence,
                reid_status=ReIDStatus.UNCONFIRMED_NEW,
                supporting_frame_ids=list(track.supporting_frame_ids),
            )
            prop_entities[new_entity_id] = _EntityMemory(
                profile=profile,
                last_bbox=track.bbox,
                last_centroid=track.centroid,
                last_drone_id=track.drone_id,
                last_sub_label=track.sub_label,
                hsv_hist=track.hsv_hist if isinstance(track.hsv_hist, np.ndarray) else None,
                active_track_ids={track.track_id},
            )
            touched_entities[new_entity_id] = profile

        return list(touched_entities.values())
