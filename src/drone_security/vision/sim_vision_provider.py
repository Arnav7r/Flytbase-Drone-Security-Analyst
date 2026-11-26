"""Deterministic offline SimulationVisionProvider requiring zero API credentials."""

from __future__ import annotations

import math
from collections import defaultdict

import cv2
import numpy as np

from drone_security.ingestion.video_processor import estimate_dominant_color
from drone_security.schemas.ingestion import (
    FramePacket,
    SyntheticActorManifestEntry,
    SyntheticVideoArtifact,
)
from drone_security.schemas.vision import (
    BoundingBox,
    CertaintyStatus,
    FrameAnalysis,
    ObjectCategory,
    RawDetection,
    VisibilityCondition,
)
from drone_security.simulation.scenarios import (
    SimulatedActorSpec,
    SimulationScenario,
    build_scenario_registry,
)
from drone_security.vision.base import VisionAnalyzer, classify_certainty

_ZONE_CANVAS_ANCHORS: dict[str, tuple[int, int, int, int]] = {
    "DOCK_PAD": (60, 210, 180, 300),
    "MAIN_GATE": (140, 160, 320, 290),
    "DRIVEWAY": (240, 140, 440, 270),
    "LOADING_BAY": (100, 110, 300, 230),
    "PERIMETER_FENCE": (410, 130, 580, 290),
    "TRANSFORMER_YARD": (220, 140, 460, 280),
}


def _compute_actor_bbox(
    actor: SimulatedActorSpec,
    elapsed_sec: float,
    width: int,
    height: int,
) -> BoundingBox:
    """Compute deterministic normalized bounding box matching SyntheticVideoGenerator."""
    span = max(0.001, actor.end_sec - actor.start_sec)
    progress = max(0.0, min(1.0, (elapsed_sec - actor.start_sec) / span))
    x_min_z, y_min_z, x_max_z, y_max_z = _ZONE_CANVAS_ANCHORS.get(
        actor.zone_id, (140, 120, 460, 280)
    )
    cx = int(round(x_min_z + (x_max_z - x_min_z) * (0.2 + 0.6 * progress)))
    cy = int(round((y_min_z + y_max_z) / 2.0 + 12.0 * math.sin(progress * math.pi)))

    if actor.category == ObjectCategory.VEHICLE:
        box_w, box_h = 96, 48
    elif actor.category == ObjectCategory.PERSON:
        box_w, box_h = 28, 56
    else:
        box_w, box_h = 38, 38

    x1 = max(8, min(width - box_w - 8, cx - box_w // 2))
    y1 = max(40, min(height - box_h - 8, cy - box_h // 2))
    x2, y2 = x1 + box_w, y1 + box_h
    return BoundingBox(
        ymin=round(y1 / height, 4),
        xmin=round(x1 / width, 4),
        ymax=round(y2 / height, 4),
        xmax=round(x2 / width, 4),
    )


def _resolve_scenario_for_session(
    session_id: str,
    explicit_scenario_id: str | None,
) -> SimulationScenario | None:
    registry = build_scenario_registry()
    if explicit_scenario_id and explicit_scenario_id in registry:
        return registry[explicit_scenario_id]
    normalized = session_id.upper()
    for scenario_id, scenario in registry.items():
        if normalized == f"SIM-{scenario_id.upper()}" or scenario_id.upper() in normalized:
            return scenario
    return None


class SimulationVisionProvider(VisionAnalyzer):
    """Deterministic zero-key vision analyzer backed by scenario manifests or image cues."""

    def __init__(
        self,
        *,
        model_name: str = "deterministic-sim-v1",
        certainty_threshold: float = 0.65,
        enable_cache: bool = True,
        cache_max_size: int = 256,
        scenario_id: str | None = None,
        manifest_entries: list[SyntheticActorManifestEntry] | None = None,
    ) -> None:
        super().__init__(
            certainty_threshold=certainty_threshold,
            enable_cache=enable_cache,
            cache_max_size=cache_max_size,
        )
        self._model_name = model_name
        self._scenario_id = scenario_id
        self._has_manifest = bool(manifest_entries)
        self._manifest_by_drone_frame: dict[tuple[str | None, str | None, int], list[SyntheticActorManifestEntry]] = defaultdict(list)
        if manifest_entries:
            for entry in manifest_entries:
                self._manifest_by_drone_frame[(entry.property_id, entry.drone_id, entry.frame_index)].append(entry)

    @classmethod
    def from_artifact(
        cls,
        artifact: SyntheticVideoArtifact,
        *,
        certainty_threshold: float = 0.65,
        enable_cache: bool = True,
    ) -> SimulationVisionProvider:
        """Create a SimulationVisionProvider bound to a generated SyntheticVideoArtifact."""
        return cls(
            certainty_threshold=certainty_threshold,
            enable_cache=enable_cache,
            manifest_entries=artifact.expected_actors,
        )

    @property
    def provider_name(self) -> str:
        return "simulation"

    @property
    def model_name(self) -> str:
        return self._model_name

    def _build_detection(
        self,
        *,
        frame_packet: FramePacket,
        category: ObjectCategory,
        sub_label: str,
        dominant_color: str | None,
        appearance_descriptors: list[str],
        activity: str,
        bbox: BoundingBox,
        confidence: float,
        visibility: VisibilityCondition,
    ) -> RawDetection:
        frame = frame_packet.frame
        certainty, reason = classify_certainty(
            confidence,
            visibility,
            frame.quality,
            certainty_threshold=self._certainty_threshold,
        )
        return RawDetection(
            category=category,
            sub_label=sub_label,
            dominant_color=dominant_color,
            appearance_descriptors=appearance_descriptors,
            activity=activity,
            bbox=bbox,
            confidence=confidence,
            visibility=visibility,
            certainty_status=certainty,
            uncertainty_reason=reason,
            confidence_is_calibrated=False,
            supporting_frame_ids=[frame.frame_id],
        )

    def _detect_from_image(
        self,
        frame_packet: FramePacket,
        image_bgr: np.ndarray,
    ) -> list[RawDetection]:
        """Fallback deterministic contour/color detection for standalone test images."""
        h, w = image_bgr.shape[:2]
        if h <= 36 or w <= 36:
            return []
        # Exclude top HUD strip (y < 32) and look for high-contrast foreground patches
        roi = image_bgr[32:, :]
        median_bgr = np.median(roi.reshape(-1, 3), axis=0).astype(np.float32)
        diff = np.max(np.abs(roi.astype(np.float32) - median_bgr), axis=2)
        mask = (diff > 35.0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: list[RawDetection] = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw * ch < 450:
                continue
            y_abs = y + 32
            bbox = BoundingBox(
                ymin=round(max(0.0, y_abs / h), 4),
                xmin=round(max(0.0, x / w), 4),
                ymax=round(min(1.0, (y_abs + ch) / h), 4),
                xmax=round(min(1.0, (x + cw) / w), 4),
            )
            color = estimate_dominant_color(image_bgr, bbox)
            category = ObjectCategory.VEHICLE if cw > ch * 1.3 else ObjectCategory.PERSON
            sub_label = "vehicle" if category == ObjectCategory.VEHICLE else "person"
            detections.append(
                self._build_detection(
                    frame_packet=frame_packet,
                    category=category,
                    sub_label=sub_label,
                    dominant_color=color,
                    appearance_descriptors=[f"sim_region_{cw}x{ch}"],
                    activity="observed_in_scene",
                    bbox=bbox,
                    confidence=0.82,
                    visibility=VisibilityCondition.CLEAR,
                )
            )
        return detections

    def _analyze_uncached(
        self,
        frame_packet: FramePacket,
        *,
        image_bgr: np.ndarray | None = None,
    ) -> FrameAnalysis:
        frame = frame_packet.frame
        zone = frame_packet.telemetry.camera_zone if frame_packet.telemetry else "UNKNOWN_ZONE"
        detections: list[RawDetection] = []

        if self._has_manifest:
            entries = self._manifest_by_drone_frame.get(
                (frame.property_id, frame.drone_id, frame.frame_index), []
            )
            if not entries:
                entries = self._manifest_by_drone_frame.get((None, None, frame.frame_index), [])
            for entry in entries:
                detections.append(
                    self._build_detection(
                        frame_packet=frame_packet,
                        category=entry.category,
                        sub_label=entry.sub_label,
                        dominant_color=entry.dominant_color,
                        appearance_descriptors=entry.appearance_descriptors,
                        activity=entry.activity,
                        bbox=entry.bbox,
                        confidence=entry.confidence,
                        visibility=entry.visibility,
                    )
                )
        else:
            scenario = _resolve_scenario_for_session(frame.session_id, self._scenario_id)
            if scenario is not None:
                multi_drone = len(scenario.drones) > 1
                for actor in scenario.actors:
                    if actor.start_sec <= frame.elapsed_sec <= actor.end_sec:
                        if multi_drone and zone != actor.zone_id:
                            continue
                        bbox = _compute_actor_bbox(
                            actor, frame.elapsed_sec, frame.width, frame.height
                        )
                        detections.append(
                            self._build_detection(
                                frame_packet=frame_packet,
                                category=actor.category,
                                sub_label=actor.sub_label,
                                dominant_color=actor.dominant_color,
                                appearance_descriptors=actor.appearance_descriptors,
                                activity=actor.activity,
                                bbox=bbox,
                                confidence=actor.confidence,
                                visibility=actor.visibility,
                            )
                        )
            else:
                img = image_bgr
                if img is None and frame.image_path is not None and frame.image_path.exists():
                    img = cv2.imread(str(frame.image_path))
                if img is not None:
                    detections = self._detect_from_image(frame_packet, img)

        if not detections:
            scene_summary = f"No objects detected in {zone} at {frame.timestamp.isoformat()}."
        else:
            confirmed_n = sum(
                1 for d in detections if d.certainty_status == CertaintyStatus.CONFIRMED
            )
            uncertain_n = len(detections) - confirmed_n
            labels = ", ".join(
                f"{d.dominant_color + ' ' if d.dominant_color else ''}{d.sub_label}"
                for d in detections
            )
            scene_summary = (
                f"Observed {len(detections)} object(s) in {zone}: {labels} "
                f"(confirmed={confirmed_n}, uncertain={uncertain_n})."
            )

        return FrameAnalysis(
            frame_id=frame.frame_id,
            property_id=frame.property_id,
            drone_id=frame.drone_id,
            session_id=frame.session_id,
            frame_index=frame.frame_index,
            timestamp=frame.timestamp,
            provider_name=self.provider_name,
            model_name=self.model_name,
            scene_summary=scene_summary,
            camera_zone=zone,
            detections=detections,
            frame_quality=frame.quality,
            supporting_frame_ids=[frame.frame_id],
        )
