"""Reproducible scalability benchmark for simulated 1, 5, and 10 drone workloads."""

from __future__ import annotations

import json
import os
import tempfile
import time
import tracemalloc
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from drone_security.alerts import AlertEngine
from drone_security.context import ContextManager
from drone_security.ingestion.synchronizer import TelemetrySynchronizer
from drone_security.ingestion.telemetry_processor import TelemetryProcessor
from drone_security.schemas.ingestion import ExtractedFrame, FramePacket
from drone_security.schemas.telemetry import DockStatus, DroneState
from drone_security.schemas.vision import (
    BoundingBox,
    CertaintyStatus,
    FrameAnalysis,
    FrameQuality,
    ObjectCategory,
    RawDetection,
)
from drone_security.simulation.telemetry_gen import TelemetryGenerator, Waypoint
from drone_security.storage import SecurityRepository, SQLiteDatabase
from drone_security.vision import SimulationVisionProvider


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


def run_simulated_fleet_workload(
    drone_count: int,
    *,
    frames_per_drone: int = 25,
    batch_db_writes: bool = True,
    db_path: Path,
) -> dict[str, Any]:
    """Benchmark simulated N-drone workload measuring throughput, latency, memory, and DB insert rate."""
    project_root = Path(__file__).resolve().parents[1]
    telem_proc = TelemetryProcessor.from_yaml(project_root / "configs" / "property_zones.yaml")
    tgen = TelemetryGenerator(telem_proc)
    sync = TelemetrySynchronizer()
    ctx_mgr = ContextManager()
    alert_engine = AlertEngine.from_yaml(project_root / "configs" / "alert_rules.yaml")
    sim_vision = SimulationVisionProvider(enable_cache=False)

    start_ts = datetime(2026, 11, 26, 22, 45, 0, tzinfo=UTC)
    session_id = f"BENCH-{drone_count}D-{'BATCH' if batch_db_writes else 'SINGLE'}"
    property_id = "PROP-ALPHA"

    # Build deterministic telemetry and frames for N drones
    all_packets: list[FramePacket] = []
    drone_ids: list[str] = []
    for d_idx in range(1, drone_count + 1):
        did = f"DRONE-{d_idx:02d}"
        drone_ids.append(did)
        waypoints = [
            Waypoint(0.0, 0.0, 0.0, DroneState.DOCKED_CHARGING, DockStatus.DOCKED, 0.0, 0.0, 2.0),
            Waypoint(25.0, (d_idx * 5.0) % 35.0, 20.0, DroneState.PATROL, DockStatus.UNDOCKED, -35.0, 20.0, 10.0),
            Waypoint(55.0, 15.0, 22.0, DroneState.LOITERING_INVESTIGATION, DockStatus.UNDOCKED, -40.0, 16.0, 4.0),
        ]
        stream = tgen.generate_stream(
            property_id=property_id,
            drone_id=did,
            session_id=session_id,
            start_time=start_ts,
            waypoints=waypoints,
            sample_interval_sec=2.0,
        )[:frames_per_drone]

        frames: list[ExtractedFrame] = []
        for idx, rec in enumerate(stream):
            frames.append(
                ExtractedFrame(
                    frame_id=f"{session_id}-{did}-F{idx:05d}",
                    property_id=property_id,
                    drone_id=did,
                    session_id=session_id,
                    frame_index=idx,
                    timestamp=rec.timestamp,
                    elapsed_sec=rec.elapsed_sec,
                    width=640,
                    height=360,
                    quality=FrameQuality(blur_laplacian_var=880.0, brightness_mean=125.0),
                )
            )
        all_packets.extend(sync.synchronize(frames, stream, max_tolerance_sec=2.0))

    ordered_packets = sorted(all_packets, key=lambda p: (p.frame.timestamp, p.frame.drone_id))
    proc_handle = psutil.Process(os.getpid())
    rss_before_mb = proc_handle.memory_info().rss / (1024 * 1024)
    tracemalloc.start()

    db = SQLiteDatabase(db_path)
    repo = SecurityRepository(db)
    repo.upsert_session(
        session_id=session_id,
        property_id=property_id,
        drone_ids=drone_ids,
        scenario_id=f"scalability_{drone_count}_drones",
        provider_name=sim_vision.provider_name,
        model_name=sim_vision.model_name,
        started_at=start_ts,
        ended_at=start_ts + timedelta(seconds=frames_per_drone * 2),
    )

    per_frame_latencies_ms: list[float] = []
    bundles = []
    alerts_total = 0
    detections_total = 0
    db_insert_ms = 0.0
    t_pipeline_start = time.perf_counter()

    try:
        for idx, pkt in enumerate(ordered_packets):
            t_frame_start = time.perf_counter()
            # Synthesize deterministic detection on every 3rd frame to exercise tracking, Re-ID, alerts, and FTS5
            if idx % 3 == 0:
                det = RawDetection(
                    category=ObjectCategory.VEHICLE,
                    sub_label="sedan",
                    dominant_color="dark_blue",
                    appearance_descriptors=["4_door_sedan", "silver_wheels"],
                    activity="patrol_observation",
                    bbox=BoundingBox(ymin=0.3, xmin=0.25, ymax=0.5, xmax=0.5),
                    confidence=0.90,
                    certainty_status=CertaintyStatus.CONFIRMED,
                    supporting_frame_ids=[pkt.frame.frame_id],
                )
                analysis = FrameAnalysis(
                    frame_id=pkt.frame.frame_id,
                    property_id=pkt.frame.property_id,
                    drone_id=pkt.frame.drone_id,
                    session_id=pkt.frame.session_id,
                    frame_index=pkt.frame.frame_index,
                    timestamp=pkt.frame.timestamp,
                    provider_name="simulation",
                    model_name="benchmark-sim-v1",
                    scene_summary=f"Simulated dark_blue sedan in {pkt.telemetry.camera_zone if pkt.telemetry else 'ZONE'}.",
                    camera_zone=pkt.telemetry.camera_zone if pkt.telemetry else None,
                    detections=[det],
                    frame_quality=pkt.frame.quality,
                    supporting_frame_ids=[pkt.frame.frame_id],
                )
            else:
                analysis = FrameAnalysis(
                    frame_id=pkt.frame.frame_id,
                    property_id=pkt.frame.property_id,
                    drone_id=pkt.frame.drone_id,
                    session_id=pkt.frame.session_id,
                    frame_index=pkt.frame.frame_index,
                    timestamp=pkt.frame.timestamp,
                    provider_name="simulation",
                    model_name="benchmark-sim-v1",
                    scene_summary="Clear patrol sweep.",
                    camera_zone=pkt.telemetry.camera_zone if pkt.telemetry else None,
                    detections=[],
                    frame_quality=pkt.frame.quality,
                    supporting_frame_ids=[pkt.frame.frame_id],
                )

            ctx_frame = ctx_mgr.process_frame(pkt, analysis)
            frame_alerts = alert_engine.evaluate(ctx_frame)
            detections_total += len(ctx_frame.tracked_objects)
            alerts_total += len(frame_alerts)

            if batch_db_writes:
                bundles.append((ctx_frame, frame_alerts, None))
            else:
                db_t0 = time.perf_counter()
                repo.save_frame_bundle(ctx_frame, frame_alerts)
                db_insert_ms += (time.perf_counter() - db_t0) * 1000.0

            per_frame_latencies_ms.append((time.perf_counter() - t_frame_start) * 1000.0)

        if batch_db_writes and bundles:
            db_t0 = time.perf_counter()
            repo.save_frame_bundles_batch(bundles)
            db_insert_ms += (time.perf_counter() - db_t0) * 1000.0

        total_elapsed_s = max(1e-6, time.perf_counter() - t_pipeline_start)
        _, peak_py_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss_after_mb = proc_handle.memory_info().rss / (1024 * 1024)

        sorted_lat = sorted(per_frame_latencies_ms)
        total_frames = len(ordered_packets)
        db_sec = max(1e-6, db_insert_ms / 1000.0)

        return {
            "simulated_drones": drone_count,
            "write_mode": "batched" if batch_db_writes else "per_frame",
            "total_frames": total_frames,
            "detections_total": detections_total,
            "alerts_generated": alerts_total,
            "total_duration_ms": round(total_elapsed_s * 1000.0, 2),
            "throughput_frames_per_sec": round(total_frames / total_elapsed_s, 2),
            "per_frame_latency_mean_ms": round(float(np.mean(sorted_lat)), 3),
            "per_frame_latency_p50_ms": _percentile(sorted_lat, 50.0),
            "per_frame_latency_p95_ms": _percentile(sorted_lat, 95.0),
            "db_insert_ms": round(db_insert_ms, 2),
            "db_inserts_per_sec": round(total_frames / db_sec, 2),
            "python_heap_peak_mb": round(peak_py_bytes / (1024 * 1024), 3),
            "process_rss_delta_mb": round(max(0.0, rss_after_mb - rss_before_mb), 3),
        }
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        db.close()


def main() -> None:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        for drones in (1, 5, 10):
            results.append(
                run_simulated_fleet_workload(
                    drones,
                    frames_per_drone=25,
                    batch_db_writes=False,
                    db_path=tmp / f"bench_{drones}_single.db",
                )
            )
            results.append(
                run_simulated_fleet_workload(
                    drones,
                    frames_per_drone=25,
                    batch_db_writes=True,
                    db_path=tmp / f"bench_{drones}_batch.db",
                )
            )

    report = {
        "benchmark_type": "SIMULATED_WORKLOAD_ONLY",
        "disclaimer": (
            "Measured using deterministic in-process simulation and local SQLite WAL storage. "
            "Does NOT represent physical drone radio/video decode bottlenecks or remote Gemini VLM API latency."
        ),
        "results": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
