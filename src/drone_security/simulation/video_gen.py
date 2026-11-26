"""Reproducible synthetic surveillance video generator using OpenCV and NumPy."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np

from drone_security.exceptions import SimulationScenarioError
from drone_security.logging_utils import get_logger
from drone_security.schemas.ingestion import (
    SyntheticActorManifestEntry,
    SyntheticVideoArtifact,
    VideoFormat,
)
from drone_security.schemas.telemetry import DroneTelemetry
from drone_security.schemas.vision import BoundingBox, ObjectCategory, VisibilityCondition
from drone_security.simulation.scenarios import (
    SimulatedActorSpec,
    SimulationScenario,
    get_scenario,
)

logger = get_logger(__name__)

# BGR color palette tuned for clear visual rendering and deterministic HSV matching
_COLOR_BGR: dict[str, tuple[int, int, int]] = {
    "white": (235, 235, 235),
    "black": (22, 22, 24),
    "gray": (130, 130, 130),
    "red": (35, 35, 215),
    "orange": (30, 130, 230),
    "yellow": (35, 215, 225),
    "green": (45, 175, 55),
    "blue": (225, 130, 35),
    "dark_blue": (120, 45, 20),
    "purple": (175, 45, 145),
}

# Canonical pixel anchors per zone in a 640x360 surveillance canvas
_ZONE_ANCHORS: dict[str, tuple[int, int, int, int]] = {
    "DOCK_PAD": (60, 210, 180, 300),
    "MAIN_GATE": (140, 160, 320, 290),
    "DRIVEWAY": (240, 140, 440, 270),
    "LOADING_BAY": (100, 110, 300, 230),
    "PERIMETER_FENCE": (410, 130, 580, 290),
    "TRANSFORMER_YARD": (220, 140, 460, 280),
}

_FOURCC_BY_FORMAT: dict[VideoFormat, str] = {
    VideoFormat.MP4: "mp4v",
    VideoFormat.AVI: "MJPG",
}


def _nearest_telemetry(
    elapsed_sec: float, telemetry_stream: list[DroneTelemetry]
) -> DroneTelemetry | None:
    if not telemetry_stream:
        return None
    return min(telemetry_stream, key=lambda rec: abs(rec.elapsed_sec - elapsed_sec))


def _draw_background(
    canvas: np.ndarray,
    *,
    is_night: bool,
    zone_name: str,
) -> None:
    """Draw deterministic property terrain, perimeter fence, gate, and road markings."""
    h, w = canvas.shape[:2]
    if is_night:
        canvas[:] = (66, 70, 76)
        road_color = (88, 92, 98)
        fence_color = (120, 128, 138)
        bay_color = (96, 102, 110)
    else:
        canvas[:] = (92, 128, 96)
        road_color = (115, 115, 120)
        fence_color = (180, 185, 190)
        bay_color = (155, 155, 160)

    # Driveway / main road strip
    cv2.rectangle(canvas, (70, 175), (w - 90, 265), road_color, thickness=-1)
    # Dashed lane center markings for visual texture & Laplacian sharpness
    for dash_x in range(90, w - 110, 45):
        cv2.line(canvas, (dash_x, 220), (dash_x + 24, 220), (195, 195, 155), thickness=2)

    # Loading bay apron
    cv2.rectangle(canvas, (85, 95), (275, 170), bay_color, thickness=-1)
    cv2.rectangle(canvas, (85, 95), (275, 170), (185, 185, 195), thickness=2)

    # Perimeter fence posts on the right edge
    fence_x = w - 65
    cv2.line(canvas, (fence_x, 55), (fence_x, h - 30), fence_color, thickness=3)
    for post_y in range(60, h - 25, 35):
        cv2.circle(canvas, (fence_x, post_y), 4, fence_color, thickness=-1)

    # Active camera zone ground marker
    anchor = _ZONE_ANCHORS.get(zone_name, (160, 120, 480, 300))
    cv2.rectangle(canvas, (anchor[0], anchor[1]), (anchor[2], anchor[3]), (90, 150, 130), 1)


def _draw_actor(
    canvas: np.ndarray,
    actor: SimulatedActorSpec,
    progress: float,
) -> BoundingBox:
    """Render an actor deterministically and return its normalized BoundingBox."""
    h, w = canvas.shape[:2]
    x_min_z, y_min_z, x_max_z, y_max_z = _ZONE_ANCHORS.get(actor.zone_id, (140, 120, 460, 280))
    cx = int(round(x_min_z + (x_max_z - x_min_z) * (0.2 + 0.6 * progress)))
    cy = int(round((y_min_z + y_max_z) / 2.0 + 12.0 * np.sin(progress * np.pi)))
    bgr = _COLOR_BGR.get(actor.dominant_color, (160, 160, 160))

    if actor.category == ObjectCategory.VEHICLE:
        box_w, box_h = 96, 48
        x1 = max(8, min(w - box_w - 8, cx - box_w // 2))
        y1 = max(40, min(h - box_h - 8, cy - box_h // 2))
        x2, y2 = x1 + box_w, y1 + box_h
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, thickness=-1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (210, 210, 215), thickness=2)
        # Windshield + wheels
        cv2.rectangle(canvas, (x1 + 18, y1 + 8), (x2 - 22, y2 - 14), (45, 55, 65), thickness=-1)
        cv2.circle(canvas, (x1 + 20, y2), 7, (20, 20, 20), thickness=-1)
        cv2.circle(canvas, (x2 - 20, y2), 7, (20, 20, 20), thickness=-1)
    elif actor.category == ObjectCategory.PERSON:
        box_w, box_h = 28, 56
        x1 = max(8, min(w - box_w - 8, cx - box_w // 2))
        y1 = max(40, min(h - box_h - 8, cy - box_h // 2))
        x2, y2 = x1 + box_w, y1 + box_h
        # Head + torso
        cv2.circle(canvas, ((x1 + x2) // 2, y1 + 9), 8, (185, 165, 145), thickness=-1)
        cv2.rectangle(canvas, (x1 + 3, y1 + 18), (x2 - 3, y2 - 12), bgr, thickness=-1)
        cv2.line(canvas, (x1 + 9, y2 - 12), (x1 + 7, y2), (50, 50, 55), thickness=3)
        cv2.line(canvas, (x2 - 9, y2 - 12), (x2 - 7, y2), (50, 50, 55), thickness=3)
    else:
        box_w, box_h = 38, 38
        x1 = max(8, min(w - box_w - 8, cx - box_w // 2))
        y1 = max(40, min(h - box_h - 8, cy - box_h // 2))
        x2, y2 = x1 + box_w, y1 + box_h
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, thickness=-1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (90, 90, 95), thickness=1)

    return BoundingBox(
        ymin=round(y1 / h, 4),
        xmin=round(x1 / w, 4),
        ymax=round(y2 / h, 4),
        xmax=round(x2 / w, 4),
    )


def _draw_hud(
    canvas: np.ndarray,
    *,
    property_id: str,
    drone_id: str,
    telemetry: DroneTelemetry | None,
    ts_iso: str,
) -> None:
    """Render compact top status strip without overlapping monitored ground zones."""
    w = canvas.shape[1]
    cv2.rectangle(canvas, (0, 0), (w, 28), (18, 22, 26), thickness=-1)
    zone = telemetry.camera_zone if telemetry else "UNKNOWN"
    alt = f"{telemetry.altitude_m:.1f}m" if telemetry else "0.0m"
    bat = f"{telemetry.battery_pct:.1f}%" if telemetry else "N/A"
    hud_text = f"{property_id} | {drone_id} | {zone} | ALT:{alt} | BAT:{bat} | {ts_iso}"
    cv2.putText(
        canvas,
        hud_text,
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (225, 235, 240),
        1,
        cv2.LINE_AA,
    )


class SyntheticVideoGenerator:
    """Generates reproducible MP4 and AVI surveillance streams from simulation scenarios."""

    def generate_for_drone(
        self,
        scenario_id: str,
        *,
        drone_id: str,
        telemetry_stream: list[DroneTelemetry],
        output_path: Path | str,
        video_format: VideoFormat = VideoFormat.MP4,
        fps: float = 5.0,
        width: int = 640,
        height: int = 360,
        blur_low_light_frames: bool = True,
    ) -> SyntheticVideoArtifact:
        """Render a deterministic surveillance video and ground-truth actor manifest."""
        if fps <= 0.0:
            raise SimulationScenarioError(
                "fps must be positive for synthetic video generation.",
                details={"fps": fps},
            )
        scenario: SimulationScenario = get_scenario(scenario_id)
        if not any(d.drone_id == drone_id for d in scenario.drones):
            raise SimulationScenarioError(
                f"Drone '{drone_id}' is not defined in scenario '{scenario_id}'.",
                details={"scenario_id": scenario_id, "drone_id": drone_id},
            )
        if not telemetry_stream:
            raise SimulationScenarioError(
                "telemetry_stream cannot be empty when rendering synthetic video.",
                details={"scenario_id": scenario_id, "drone_id": drone_id},
            )

        out_path = Path(output_path)
        expected_suffix = f".{video_format.value}"
        if out_path.suffix.lower() != expected_suffix:
            out_path = out_path.with_suffix(expected_suffix)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        duration_sec = max(rec.elapsed_sec for rec in telemetry_stream) + 2.0
        total_frames = max(1, int(round(duration_sec * fps)))
        session_id = telemetry_stream[0].session_id

        fourcc = cv2.VideoWriter_fourcc(*_FOURCC_BY_FORMAT[video_format])
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise SimulationScenarioError(
                f"OpenCV VideoWriter failed to open '{out_path}' ({video_format.value}).",
                details={"output_path": str(out_path), "video_format": video_format.value},
            )

        is_night = scenario.start_time.hour >= 20 or scenario.start_time.hour <= 5
        manifest: list[SyntheticActorManifestEntry] = []

        try:
            for frame_idx in range(total_frames):
                elapsed_sec = frame_idx / fps
                frame_ts = scenario.start_time + timedelta(seconds=elapsed_sec)
                telem = _nearest_telemetry(elapsed_sec, telemetry_stream)
                zone_name = telem.camera_zone if telem and telem.camera_zone else "DOCK_PAD"

                canvas = np.zeros((height, width, 3), dtype=np.uint8)
                _draw_background(canvas, is_night=is_night, zone_name=zone_name)

                degrade_blur = False
                multi_drone = len(scenario.drones) > 1
                for actor in scenario.actors:
                    if actor.start_sec <= elapsed_sec <= actor.end_sec:
                        if multi_drone and telem is not None and zone_name != actor.zone_id:
                            continue
                        span = max(0.001, actor.end_sec - actor.start_sec)
                        progress = max(0.0, min(1.0, (elapsed_sec - actor.start_sec) / span))
                        bbox = _draw_actor(canvas, actor, progress)
                        if actor.visibility in (
                            VisibilityCondition.LOW_LIGHT,
                            VisibilityCondition.OCCLUDED,
                        ):
                            degrade_blur = True
                        manifest.append(
                            SyntheticActorManifestEntry(
                                frame_index=frame_idx,
                                property_id=scenario.property_id,
                                drone_id=drone_id,
                                elapsed_sec=round(elapsed_sec, 4),
                                timestamp=frame_ts,
                                actor_id=actor.actor_id,
                                category=actor.category,
                                sub_label=actor.sub_label,
                                dominant_color=actor.dominant_color,
                                appearance_descriptors=actor.appearance_descriptors,
                                zone_id=actor.zone_id,
                                bbox=bbox,
                                activity=actor.activity,
                                visibility=actor.visibility,
                                confidence=actor.confidence,
                            )
                        )

                _draw_hud(
                    canvas,
                    property_id=scenario.property_id,
                    drone_id=drone_id,
                    telemetry=telem,
                    ts_iso=frame_ts.strftime("%H:%M:%SZ"),
                )
                if degrade_blur and blur_low_light_frames:
                    # Simulate degraded night/motion-blurred frame
                    canvas = cv2.GaussianBlur(canvas, (11, 11), 3.0)
                    canvas = np.clip(canvas.astype(np.float32) * 0.42, 0, 255).astype(np.uint8)

                writer.write(canvas)
        finally:
            writer.release()

        logger.info(
            "Generated synthetic surveillance video",
            extra={
                "scenario_id": scenario_id,
                "property_id": scenario.property_id,
                "drone_id": drone_id,
                "video_path": str(out_path),
                "total_frames": total_frames,
                "manifest_entries": len(manifest),
            },
        )
        return SyntheticVideoArtifact(
            property_id=scenario.property_id,
            drone_id=drone_id,
            session_id=session_id,
            video_path=out_path,
            video_format=video_format,
            fps=fps,
            total_frames=total_frames,
            width=width,
            height=height,
            start_time=scenario.start_time,
            expected_actors=manifest,
        )
