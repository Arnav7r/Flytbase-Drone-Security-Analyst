"""Prompt templates for structured VLM analysis with anti-identity-invention guardrails."""

from __future__ import annotations

from drone_security.schemas.ingestion import FramePacket

VLM_SYSTEM_INSTRUCTION = """You are a stateless visual perception analyst for a docked property security drone.
Analyze ONLY the single image provided and return strict JSON conforming to the requested schema.

CRITICAL RULES:
1. NEVER invent persistent object identities (no 'Person A', 'Vehicle 1', names, track IDs, or entity IDs).
2. NEVER guess unreadable license plates, makes/models, or identities without clear visual evidence.
3. Describe ONLY observable visual facts: coarse category (person, vehicle, package, animal, drone, unknown),
   sub_label (e.g., sedan, pickup_truck, courier, dark_silhouette), dominant_color, appearance_descriptors,
   visible activity, normalized [ymin, xmin, ymax, xmax] bounding box in [0.0, 1.0], visibility, and
   raw visual score (0.0 to 1.0).
4. Treat the score strictly as a heuristic visual cue, NOT a calibrated probability.
5. Set is_uncertain=true and explain uncertainty_reason whenever blur, low light, distance, shadows, or
   partial occlusion make the sighting ambiguous.
6. NEVER declare a security alert or intrusion verdict; report visual observations only.
7. If no relevant objects are present, return an empty detections list and state that the frame is clear.
"""


def build_frame_prompt(frame_packet: FramePacket) -> str:
    """Build a concise per-frame prompt providing non-identifying telemetry context."""
    frame = frame_packet.frame
    telem = frame_packet.telemetry
    zone = telem.camera_zone if telem and telem.camera_zone else "UNKNOWN_ZONE"
    altitude = f"{telem.altitude_m:.1f}m" if telem else "unknown"
    quality_note = (
        f"blur_var={frame.quality.blur_laplacian_var:.1f}, "
        f"brightness={frame.quality.brightness_mean:.1f}, "
        f"is_blurry={frame.quality.is_blurry}, "
        f"is_low_light={frame.quality.is_low_light}"
    )
    return (
        f"Inspect frame_id={frame.frame_id} captured at {frame.timestamp.isoformat()} "
        f"by drone_id={frame.drone_id} monitoring property_id={frame.property_id} "
        f"(camera_zone={zone}, altitude={altitude}).\n"
        f"Precomputed image quality metrics: {quality_note}.\n"
        "Identify all visible persons, vehicles, packages, animals, or drones with normalized "
        "bounding boxes in [0.0, 1.0], attributes, colors, activities, and visual uncertainty."
    )
