"""Automated unit tests for Phase 2: synthetic video, OpenCV ingestion, quality, and sync."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from drone_security.exceptions import (
    SimulationScenarioError,
    SynchronizationError,
    VideoIngestionError,
)
from drone_security.ingestion.synchronizer import TelemetrySynchronizer
from drone_security.ingestion.telemetry_processor import TelemetryProcessor
from drone_security.ingestion.video_processor import (
    VideoProcessor,
    assess_frame_quality,
    compute_hsv_histogram,
    estimate_dominant_color,
    extract_bbox_crop,
)
from drone_security.schemas.ingestion import (
    ExtractedFrame,
    FramePacket,
    SamplingConfig,
    SyncStatus,
    VideoFormat,
)
from drone_security.schemas.vision import BoundingBox, FrameQuality
from drone_security.simulation.scenarios import build_scenario_telemetry, get_scenario
from drone_security.simulation.video_gen import SyntheticVideoGenerator


def test_reproducible_synthetic_video_mp4_and_avi(
    tmp_path: Path, telemetry_processor: TelemetryProcessor
) -> None:
    """SyntheticVideoGenerator produces reproducible MP4 and AVI videos with actor manifests."""
    scenario = get_scenario("normal_delivery")
    streams = build_scenario_telemetry("normal_delivery", telemetry_processor)
    gen = SyntheticVideoGenerator()

    mp4_a = gen.generate_for_drone(
        "normal_delivery",
        drone_id="DRONE-01",
        telemetry_stream=streams["DRONE-01"],
        output_path=tmp_path / "run_a.mp4",
        video_format=VideoFormat.MP4,
        fps=4.0,
    )
    mp4_b = gen.generate_for_drone(
        "normal_delivery",
        drone_id="DRONE-01",
        telemetry_stream=streams["DRONE-01"],
        output_path=tmp_path / "run_b.mp4",
        video_format=VideoFormat.MP4,
        fps=4.0,
    )
    avi_artifact = gen.generate_for_drone(
        "normal_delivery",
        drone_id="DRONE-01",
        telemetry_stream=streams["DRONE-01"],
        output_path=tmp_path / "run_avi.avi",
        video_format=VideoFormat.AVI,
        fps=4.0,
    )

    assert mp4_a.video_path.exists()
    assert mp4_a.total_frames == mp4_b.total_frames
    assert mp4_a.expected_actors == mp4_b.expected_actors
    assert len(mp4_a.expected_actors) > 0
    assert mp4_a.property_id == scenario.property_id
    assert mp4_a.drone_id == "DRONE-01"

    assert avi_artifact.video_path.exists()
    assert avi_artifact.video_format == VideoFormat.AVI

    processor = VideoProcessor()
    meta_mp4 = processor.probe_video(mp4_a.video_path)
    meta_avi = processor.probe_video(avi_artifact.video_path)
    assert meta_mp4.video_format == VideoFormat.MP4
    assert meta_avi.video_format == VideoFormat.AVI
    assert meta_mp4.total_frames == mp4_a.total_frames
    assert meta_avi.total_frames == avi_artifact.total_frames


def test_synthetic_video_generator_error_cases(
    tmp_path: Path, telemetry_processor: TelemetryProcessor
) -> None:
    """Invalid generation arguments raise SimulationScenarioError."""
    streams = build_scenario_telemetry("normal_delivery", telemetry_processor)
    gen = SyntheticVideoGenerator()

    with pytest.raises(SimulationScenarioError):
        gen.generate_for_drone(
            "normal_delivery",
            drone_id="DRONE-01",
            telemetry_stream=streams["DRONE-01"],
            output_path=tmp_path / "bad_fps.mp4",
            fps=0.0,
        )

    with pytest.raises(SimulationScenarioError):
        gen.generate_for_drone(
            "normal_delivery",
            drone_id="DRONE-99",
            telemetry_stream=streams["DRONE-01"],
            output_path=tmp_path / "bad_drone.mp4",
        )

    with pytest.raises(SimulationScenarioError):
        gen.generate_for_drone(
            "normal_delivery",
            drone_id="DRONE-01",
            telemetry_stream=[],
            output_path=tmp_path / "empty_telem.mp4",
        )


def test_configurable_frame_sampling_timestamps_and_snapshots(
    tmp_path: Path, telemetry_processor: TelemetryProcessor
) -> None:
    """VideoProcessor extracts frames with accurate indices, timestamps, IDs, and snapshots."""
    scenario = get_scenario("night_perimeter_intrusion")
    streams = build_scenario_telemetry("night_perimeter_intrusion", telemetry_processor)
    gen = SyntheticVideoGenerator()
    artifact = gen.generate_for_drone(
        "night_perimeter_intrusion",
        drone_id="DRONE-01",
        telemetry_stream=streams["DRONE-01"],
        output_path=tmp_path / "intrusion.mp4",
        video_format=VideoFormat.MP4,
        fps=5.0,
    )

    processor = VideoProcessor()
    frames_out = tmp_path / "frames"

    # Interval sampling (every 2.0 sec at 5 fps -> stride 10 frames)
    interval_res = processor.extract_frames(
        artifact.video_path,
        property_id=artifact.property_id,
        drone_id=artifact.drone_id,
        session_id=artifact.session_id,
        start_time=scenario.start_time,
        sampling_config=SamplingConfig(interval_sec=2.0, save_frames=True),
        output_dir=frames_out,
    )
    assert [f.frame_index for f in interval_res.frames][:3] == [0, 10, 20]
    assert interval_res.frames[1].elapsed_sec == pytest.approx(2.0)
    assert interval_res.frames[1].timestamp == scenario.start_time + timedelta(seconds=2.0)
    assert interval_res.frames[0].image_path is not None
    assert interval_res.frames[0].image_path.exists()
    assert artifact.property_id in str(interval_res.frames[0].image_path)
    assert artifact.drone_id in str(interval_res.frames[0].image_path)

    # Stride + motion + max_frames cap (no disk save)
    stride_res = processor.extract_frames(
        artifact.video_path,
        property_id=artifact.property_id,
        drone_id=artifact.drone_id,
        session_id=artifact.session_id,
        start_time=scenario.start_time,
        sampling_config=SamplingConfig(
            interval_sec=None,
            sample_every_n_frames=25,
            motion_threshold=0.5,
            max_frames=6,
            save_frames=False,
        ),
    )
    assert len(stride_res.frames) == 6
    assert all(f.image_path is None for f in stride_res.frames)


def test_frame_quality_blur_low_light_and_color_crop_helpers(
    tmp_path: Path, telemetry_processor: TelemetryProcessor
) -> None:
    """Quality checks detect blur/low-light, and crop helpers recover rendered dominant colors."""
    sharp = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.rectangle(sharp, (20, 20), (300, 160), (220, 220, 220), 3)
    cv2.line(sharp, (20, 90), (300, 90), (35, 35, 215), 4)
    cv2.putText(sharp, "FLYTBASE", (70, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    blurred = cv2.GaussianBlur(sharp, (21, 21), 6.0)
    dark = np.full((180, 320, 3), 18, dtype=np.uint8)

    q_sharp = assess_frame_quality(sharp, blur_threshold=50.0, low_light_threshold=55.0)
    q_blur = assess_frame_quality(blurred, blur_threshold=50.0, low_light_threshold=55.0)
    q_dark = assess_frame_quality(dark, blur_threshold=50.0, low_light_threshold=55.0)

    assert q_sharp.blur_laplacian_var > q_blur.blur_laplacian_var
    assert q_sharp.is_blurry is False
    assert q_blur.is_blurry is True
    assert q_dark.is_low_light is True

    # Verify dominant color & HSV histogram on synthetic vehicle crops
    canvas = np.zeros((200, 200, 3), dtype=np.uint8)
    canvas[40:140, 40:140] = (35, 35, 215)  # Red in BGR
    bbox = BoundingBox(ymin=0.2, xmin=0.2, ymax=0.7, xmax=0.7)
    crop = extract_bbox_crop(canvas, bbox)
    assert crop.shape[:2] == (100, 100)
    assert estimate_dominant_color(canvas, bbox) == "red"
    hist = compute_hsv_histogram(canvas, bbox)
    assert hist.shape == (128,)
    assert np.linalg.norm(hist) == pytest.approx(1.0, abs=1e-4)

    # Low-light synthetic scenario naturally triggers low_light & blur quality flags
    scenario = get_scenario("low_light_uncertain_sighting")
    streams = build_scenario_telemetry("low_light_uncertain_sighting", telemetry_processor)
    artifact = SyntheticVideoGenerator().generate_for_drone(
        "low_light_uncertain_sighting",
        drone_id="DRONE-01",
        telemetry_stream=streams["DRONE-01"],
        output_path=tmp_path / "low_light.avi",
        video_format=VideoFormat.AVI,
        fps=4.0,
    )
    res = VideoProcessor().extract_frames(
        artifact.video_path,
        property_id=artifact.property_id,
        drone_id=artifact.drone_id,
        session_id=artifact.session_id,
        start_time=scenario.start_time,
        sampling_config=SamplingConfig(interval_sec=1.0, save_frames=False),
    )
    assert any(f.quality.is_low_light for f in res.frames)
    assert any(f.quality.is_blurry for f in res.frames)


def test_corrupted_and_invalid_video_handling(tmp_path: Path) -> None:
    """Corrupted containers, unsupported extensions, empty files, and bad frames fail cleanly."""
    processor = VideoProcessor()

    with pytest.raises(VideoIngestionError):
        processor.probe_video(tmp_path / "missing.mp4")

    bad_ext = tmp_path / "notes.mkv"
    bad_ext.write_bytes(b"12345")
    with pytest.raises(VideoIngestionError):
        processor.probe_video(bad_ext)

    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    with pytest.raises(VideoIngestionError):
        processor.probe_video(empty_mp4)

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"not a valid mp4 container payload at all" * 20)
    with pytest.raises(VideoIngestionError):
        processor.probe_video(corrupt_mp4)

    with pytest.raises(VideoIngestionError):
        assess_frame_quality(np.array([], dtype=np.uint8))

    # Simulate a mid-stream unreadable frame on a valid video
    valid_mp4 = tmp_path / "valid.mp4"
    writer = cv2.VideoWriter(str(valid_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (160, 120))
    for i in range(5):
        frame = np.full((120, 160, 3), 80 + i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    probe_cap = cv2.VideoCapture(str(valid_mp4))
    real_cap = cv2.VideoCapture(str(valid_mp4))
    calls = {"n": 0}

    class PartialCorruptCapture:
        def isOpened(self) -> bool:
            return real_cap.isOpened()

        def get(self, prop_id: int) -> float:
            return real_cap.get(prop_id)

        def read(self) -> tuple[bool, np.ndarray | None]:
            calls["n"] += 1
            ret, frm = real_cap.read()
            if calls["n"] == 2:
                return False, None
            return ret, frm

        def release(self) -> None:
            real_cap.release()

    with patch("drone_security.ingestion.video_processor.cv2.VideoCapture") as mock_cap:
        mock_cap.side_effect = [probe_cap, PartialCorruptCapture()]
        skipped_res = processor.extract_frames(
            valid_mp4,
            property_id="PROP-ALPHA",
            drone_id="DRONE-01",
            session_id="S-CORRUPT",
            start_time=datetime.now(tz=UTC),
            sampling_config=SamplingConfig(
                interval_sec=None,
                sample_every_n_frames=1,
                save_frames=False,
                skip_corrupt_frames=True,
            ),
        )
        assert skipped_res.skipped_corrupt_frames == 1
        assert len(skipped_res.frames) == 4

    # When skip_corrupt_frames=False, a mid-stream unreadable frame raises VideoIngestionError
    probe_cap_strict = cv2.VideoCapture(str(valid_mp4))
    real_cap_strict = cv2.VideoCapture(str(valid_mp4))
    calls_strict = {"n": 0}

    class StrictCorruptCapture:
        def isOpened(self) -> bool:
            return real_cap_strict.isOpened()

        def get(self, prop_id: int) -> float:
            return real_cap_strict.get(prop_id)

        def read(self) -> tuple[bool, np.ndarray | None]:
            calls_strict["n"] += 1
            ret, frm = real_cap_strict.read()
            if calls_strict["n"] == 2:
                return False, None
            return ret, frm

        def release(self) -> None:
            real_cap_strict.release()

    with patch("drone_security.ingestion.video_processor.cv2.VideoCapture") as mock_cap_strict:
        mock_cap_strict.side_effect = [probe_cap_strict, StrictCorruptCapture()]
        with pytest.raises(VideoIngestionError):
            processor.extract_frames(
                valid_mp4,
                property_id="PROP-ALPHA",
                drone_id="DRONE-01",
                session_id="S-CORRUPT-STRICT",
                start_time=datetime.now(tz=UTC),
                sampling_config=SamplingConfig(
                    interval_sec=None,
                    sample_every_n_frames=1,
                    save_frames=False,
                    skip_corrupt_frames=False,
                ),
            )


def test_multi_drone_telemetry_synchronizer(
    tmp_path: Path, telemetry_processor: TelemetryProcessor
) -> None:
    """TelemetrySynchronizer aligns frames per (property_id, drone_id) within tolerance."""
    scenario = get_scenario("multi_drone_property_patrol")
    streams = build_scenario_telemetry("multi_drone_property_patrol", telemetry_processor)
    gen = SyntheticVideoGenerator()
    processor = VideoProcessor()
    sync = TelemetrySynchronizer()

    all_frames: list[ExtractedFrame] = []
    for did in ("DRONE-01", "DRONE-02"):
        artifact = gen.generate_for_drone(
            "multi_drone_property_patrol",
            drone_id=did,
            telemetry_stream=streams[did],
            output_path=tmp_path / f"{did}.mp4",
            fps=4.0,
        )
        res = processor.extract_frames(
            artifact.video_path,
            property_id=artifact.property_id,
            drone_id=did,
            session_id=artifact.session_id,
            start_time=scenario.start_time,
            sampling_config=SamplingConfig(interval_sec=2.0, save_frames=False),
        )
        all_frames.extend(res.frames)

    combined_telemetry = streams["DRONE-01"] + streams["DRONE-02"]
    packets = sync.synchronize(all_frames, combined_telemetry, max_tolerance_sec=1.5)
    assert len(packets) == len(all_frames)
    assert all(p.sync_status == SyncStatus.MATCHED for p in packets)
    assert all(
        p.telemetry is not None and p.telemetry.drone_id == p.frame.drone_id for p in packets
    )

    # Drone isolation: DRONE-02 frame cannot match DRONE-01-only telemetry
    drone2_frames = [f for f in all_frames if f.drone_id == "DRONE-02"]
    with pytest.raises(SynchronizationError):
        sync.synchronize(drone2_frames, streams["DRONE-01"], max_tolerance_sec=2.0)

    unmatched_packets = sync.synchronize(
        drone2_frames[:1],
        streams["DRONE-01"],
        max_tolerance_sec=2.0,
        allow_unmatched=True,
    )
    assert unmatched_packets[0].sync_status == SyncStatus.UNMATCHED
    assert unmatched_packets[0].telemetry is None

    # Tolerance violation raises SynchronizationError in strict mode
    with pytest.raises(SynchronizationError):
        sync.synchronize(
            [all_frames[1]],  # +2.0s frame
            [streams["DRONE-01"][0]],  # t=0.0s telemetry only
            max_tolerance_sec=0.5,
        )

    # FramePacket rejects mismatched drone_id
    with pytest.raises(ValidationError):
        FramePacket(
            frame=drone2_frames[0],
            telemetry=streams["DRONE-01"][0],
            sync_status=SyncStatus.MATCHED,
            time_offset_ms=0.0,
        )
    # Minimal FrameQuality sanity for SamplingConfig validation
    with pytest.raises(ValidationError):
        SamplingConfig(interval_sec=None, sample_every_n_frames=None, motion_threshold=None)
    assert FrameQuality(blur_laplacian_var=100.0, brightness_mean=120.0).is_blurry is False
