"""Automated unit tests for Phase 3: VisionAnalyzer, GeminiVisionProvider, SimulationVisionProvider."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from drone_security.config import AgentLLMConfig, AppSettings, VLMConfig
from drone_security.exceptions import ConfigurationError, VisionProviderError
from drone_security.ingestion.synchronizer import TelemetrySynchronizer
from drone_security.ingestion.telemetry_processor import TelemetryProcessor
from drone_security.ingestion.video_processor import VideoProcessor
from drone_security.schemas.ingestion import (
    ExtractedFrame,
    FramePacket,
    SamplingConfig,
    SyncStatus,
)
from drone_security.schemas.telemetry import (
    DockStatus,
    DroneState,
    DroneTelemetry,
    GeoPoint,
    LocalPoint,
)
from drone_security.schemas.vision import (
    CertaintyStatus,
    FrameAnalysis,
    FrameQuality,
    ObjectCategory,
)
from drone_security.simulation.scenarios import build_scenario_telemetry, get_scenario
from drone_security.simulation.video_gen import SyntheticVideoGenerator
from drone_security.vision import (
    GeminiVisionProvider,
    SimulationVisionProvider,
    VisionAnalyzer,
    create_vision_analyzer,
)


def _make_packet(
    *,
    frame_id: str = "S1-DRONE-01-F00010",
    property_id: str = "PROP-ALPHA",
    drone_id: str = "DRONE-01",
    session_id: str = "S1",
    frame_index: int = 10,
    elapsed_sec: float = 10.0,
    camera_zone: str = "MAIN_GATE",
    is_blurry: bool = False,
    is_low_light: bool = False,
    image_path: Path | None = None,
) -> FramePacket:
    ts = datetime(2026, 11, 26, 14, 0, 0, tzinfo=UTC) + timedelta(seconds=elapsed_sec)
    frame = ExtractedFrame(
        frame_id=frame_id,
        property_id=property_id,
        drone_id=drone_id,
        session_id=session_id,
        frame_index=frame_index,
        timestamp=ts,
        elapsed_sec=elapsed_sec,
        width=640,
        height=360,
        image_path=image_path,
        quality=FrameQuality(
            blur_laplacian_var=12.0 if is_blurry else 950.0,
            brightness_mean=28.0 if is_low_light else 135.0,
            is_blurry=is_blurry,
            is_low_light=is_low_light,
        ),
    )
    telem = DroneTelemetry(
        telemetry_id=f"{session_id}-{drone_id}-T0001",
        property_id=property_id,
        drone_id=drone_id,
        session_id=session_id,
        timestamp=ts,
        elapsed_sec=elapsed_sec,
        drone_state=DroneState.PATROL,
        dock_status=DockStatus.UNDOCKED,
        battery_pct=94.0,
        altitude_m=20.0,
        speed_mps=3.5,
        heading_deg=90.0,
        gimbal_pitch_deg=-35.0,
        location_geo=GeoPoint(lat=18.5204, lon=73.8569),
        location_local=LocalPoint(x_m=25.0, y_m=0.0),
        camera_zone=camera_zone,
    )
    return FramePacket(frame=frame, telemetry=telem, sync_status=SyncStatus.MATCHED, time_offset_ms=0.0)


def test_provider_abstraction_and_factory_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Factory returns VisionAnalyzer implementations independently from downstream code."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_VLM_API_KEY", raising=False)

    sim_analyzer = create_vision_analyzer(
        AppSettings(_env_file=None, vlm=VLMConfig(_env_file=None), agent_llm=AgentLLMConfig(_env_file=None)),
        provider_override="simulation",
    )
    assert isinstance(sim_analyzer, VisionAnalyzer)
    assert isinstance(sim_analyzer, SimulationVisionProvider)
    assert sim_analyzer.provider_name == "simulation"

    mock_client = MagicMock()
    gem_cfg = VLMConfig(_env_file=None, provider="gemini", model_name="gemini-3.8-flash")
    gem_analyzer = create_vision_analyzer(
        AppSettings(_env_file=None, vlm=gem_cfg, agent_llm=AgentLLMConfig(_env_file=None)),
        gemini_client=mock_client,
    )
    assert isinstance(gem_analyzer, VisionAnalyzer)
    assert isinstance(gem_analyzer, GeminiVisionProvider)
    assert gem_analyzer.provider_name == "gemini"
    assert gem_analyzer.model_name == "gemini-3.8-flash"

    with pytest.raises(ConfigurationError):
        create_vision_analyzer(
            AppSettings(_env_file=None, vlm=VLMConfig(_env_file=None), agent_llm=AgentLLMConfig(_env_file=None)),
            provider_override="unknown_vlm",
        )


def test_gemini_missing_api_key_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instantiating GeminiVisionProvider without API credentials fails explicitly."""
    for key in ("GEMINI_API_KEY", "GEMINI_VLM_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    cfg = VLMConfig(_env_file=None, provider="gemini", model_name="gemini-3.8-flash")
    with pytest.raises(ConfigurationError):
        GeminiVisionProvider(cfg)

    with pytest.raises(ConfigurationError):
        create_vision_analyzer(
            AppSettings(_env_file=None, vlm=cfg, agent_llm=AgentLLMConfig(_env_file=None))
        )


def test_simulation_provider_covers_all_required_deterministic_scenarios(
    tmp_path: Path, telemetry_processor: TelemetryProcessor
) -> None:
    """Deterministic SimulationVisionProvider covers person, blue vehicle, multi-vehicle, low-light, occluded, and empty frames."""
    vgen = SyntheticVideoGenerator()
    vproc = VideoProcessor()
    sync = TelemetrySynchronizer()

    def run_scenario(scenario_id: str) -> list[FrameAnalysis]:
        scen = get_scenario(scenario_id)
        streams = build_scenario_telemetry(scenario_id, telemetry_processor)
        art = vgen.generate_for_drone(
            scenario_id,
            drone_id="DRONE-01",
            telemetry_stream=streams["DRONE-01"],
            output_path=tmp_path / f"{scenario_id}.mp4",
            fps=4.0,
        )
        res = vproc.extract_frames(
            art.video_path,
            property_id=art.property_id,
            drone_id=art.drone_id,
            session_id=art.session_id,
            start_time=scen.start_time,
            sampling_config=SamplingConfig(interval_sec=2.0, save_frames=False),
        )
        pkts = sync.synchronize(res.frames, streams["DRONE-01"], max_tolerance_sec=2.0)
        provider = SimulationVisionProvider.from_artifact(art)
        return provider.analyze_batch(pkts)

    # 1. Person detection
    person_analyses = run_scenario("night_perimeter_intrusion")
    person_dets = [d for a in person_analyses for d in a.detections if d.category == ObjectCategory.PERSON]
    assert len(person_dets) > 0
    assert all(d.confidence_is_calibrated is False for d in person_dets)

    # 2. Blue vehicle detection
    blue_analyses = run_scenario("recurring_vehicle_recon")
    blue_dets = [
        d
        for a in blue_analyses
        for d in a.detections
        if d.category == ObjectCategory.VEHICLE and d.dominant_color == "dark_blue"
    ]
    assert len(blue_dets) > 0

    # 3. Multiple vehicle detection concurrently in same frame
    multi_analyses = run_scenario("multiple_vehicles")
    assert any(
        len([d for d in a.detections if d.category == ObjectCategory.VEHICLE]) >= 2
        for a in multi_analyses
    )

    # 4. Low-light uncertain detection
    low_light_analyses = run_scenario("low_light_uncertain_sighting")
    low_dets = [d for a in low_light_analyses for d in a.detections]
    assert len(low_dets) > 0
    assert all(d.certainty_status == CertaintyStatus.UNCERTAIN for d in low_dets)

    # 5. Partially occluded objects
    occluded_analyses = run_scenario("partially_occluded_activity")
    occ_dets = [d for a in occluded_analyses for d in a.detections]
    assert len(occ_dets) > 0
    assert all(d.certainty_status == CertaintyStatus.UNCERTAIN for d in occ_dets)
    assert any("visibility:partial" in (d.uncertainty_reason or "") for d in occ_dets)

    # 6. Empty frames
    empty_analyses = run_scenario("empty_patrol")
    assert len(empty_analyses) > 0
    assert all(len(a.detections) == 0 for a in empty_analyses)

    # Determinism check across two independent runs
    sim_a = SimulationVisionProvider(scenario_id="multiple_vehicles", enable_cache=False)
    sim_b = SimulationVisionProvider(scenario_id="multiple_vehicles", enable_cache=False)
    pkt = _make_packet(session_id="SIM-MULTIPLE_VEHICLES", elapsed_sec=12.0)
    assert sim_a.analyze_frame(pkt).model_dump(exclude={"analysis_latency_ms"}) == sim_b.analyze_frame(
        pkt
    ).model_dump(exclude={"analysis_latency_ms"})


def test_simulation_provider_standalone_image_fallback() -> None:
    """Standalone OpenCV fallback detects colored vehicle region and returns empty on uniform frames."""
    sim = SimulationVisionProvider(enable_cache=False)
    empty_img = np.full((360, 640, 3), 120, dtype=np.uint8)
    empty_pkt = _make_packet(session_id="STANDALONE-TEST")
    empty_res = sim.analyze_frame(empty_pkt, image_bgr=empty_img)
    assert empty_res.detections == []
    assert empty_res.supporting_frame_ids == [empty_pkt.frame.frame_id]

    blue_vehicle_img = np.full((360, 640, 3), 120, dtype=np.uint8)
    blue_vehicle_img[150:210, 220:360] = (225, 130, 35)  # Blue rectangle in BGR
    blue_res = sim.analyze_frame(empty_pkt, image_bgr=blue_vehicle_img)
    assert len(blue_res.detections) == 1
    assert blue_res.detections[0].category == ObjectCategory.VEHICLE
    assert blue_res.detections[0].dominant_color == "blue"


def test_gemini_structured_parsing_metadata_and_identity_guardrails() -> None:
    """GeminiVisionProvider parses structured JSON, preserves evidence, and blocks persistent IDs/over-claiming."""
    payload = {
        "scene_summary": "A blue sedan is parked near the main gate.",
        "detections": [
            {
                "category": "vehicle",
                "sub_label": "sedan",
                "dominant_color": "blue",
                "appearance_descriptors": ["4_door_sedan", "headlights_off"],
                "activity": "parked_near_gate",
                "bbox": {"ymin": 0.25, "xmin": 0.30, "ymax": 0.55, "xmax": 0.60},
                "visual_score": 0.94,
                "visibility": "clear",
                "is_uncertain": False,
                "track_id": "INVENTED-BY-VLM",  # Must be ignored/excluded
                "entity_id": "ENT-FAKE",
            }
        ],
    }
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text=json.dumps(payload))

    cfg = VLMConfig(
        _env_file=None,
        provider="gemini",
        model_name="gemini-3.8-flash",
        certainty_threshold=0.70,
        enable_frame_cache=False,
    )
    provider = GeminiVisionProvider(cfg, client=mock_client)
    img = np.full((120, 160, 3), 120, dtype=np.uint8)

    # Clear frame -> confirmed
    clear_pkt = _make_packet(
        frame_id="S-GEM-DRONE-02-F00010",
        property_id="PROP-BETA",
        drone_id="DRONE-02",
        session_id="S-GEM",
        camera_zone="TRANSFORMER_YARD",
    )
    res = provider.analyze_frame(clear_pkt, image_bgr=img)
    assert res.property_id == "PROP-BETA"
    assert res.drone_id == "DRONE-02"
    assert res.session_id == "S-GEM"
    assert res.timestamp == clear_pkt.frame.timestamp
    assert res.camera_zone == "TRANSFORMER_YARD"
    assert res.supporting_frame_ids == ["S-GEM-DRONE-02-F00010"]
    assert len(res.detections) == 1
    det = res.detections[0]
    assert det.certainty_status == CertaintyStatus.CONFIRMED
    assert det.confidence_is_calibrated is False
    assert det.supporting_frame_ids == ["S-GEM-DRONE-02-F00010"]
    assert not hasattr(det, "track_id")
    assert not hasattr(det, "entity_id")

    # Verify structured output config was sent to SDK
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.8-flash"
    assert call_kwargs["config"].response_mime_type == "application/json"

    # Blurry/low-light frame downgrades high VLM score to UNCERTAIN
    blur_pkt = _make_packet(frame_id="S-GEM-DRONE-02-F00011", is_blurry=True, is_low_light=True)
    blur_res = provider.analyze_frame(blur_pkt, image_bgr=img)
    assert blur_res.detections[0].certainty_status == CertaintyStatus.UNCERTAIN
    assert "blurry_frame" in (blur_res.detections[0].uncertainty_reason or "")


def test_gemini_invalid_responses_timeouts_and_retry_backoff() -> None:
    """GeminiVisionProvider retries transient 429/TimeoutError with backoff and rejects malformed JSON."""
    img = np.full((120, 160, 3), 100, dtype=np.uint8)
    pkt = _make_packet()
    sleep_calls: list[float] = []

    cfg = VLMConfig(
        _env_file=None,
        provider="gemini",
        max_retries=2,
        retry_base_delay_sec=0.5,
        retry_max_delay_sec=2.0,
        enable_frame_cache=False,
    )

    # 1. Rate limit (429) then TimeoutError then success
    class RateLimitError(Exception):
        code = 429

    valid_json = json.dumps({"scene_summary": "Clear yard.", "detections": []})
    retry_client = MagicMock()
    retry_client.models.generate_content.side_effect = [
        RateLimitError("Resource exhausted"),
        TimeoutError("Request timed out"),
        SimpleNamespace(text=valid_json),
    ]
    provider = GeminiVisionProvider(cfg, client=retry_client, sleep_fn=sleep_calls.append)
    res = provider.analyze_frame(pkt, image_bgr=img)
    assert res.scene_summary == "Clear yard."
    assert retry_client.models.generate_content.call_count == 3
    assert sleep_calls == [0.5, 1.0]

    # 2. Exhausted timeouts raise VisionProviderError
    timeout_client = MagicMock()
    timeout_client.models.generate_content.side_effect = TimeoutError("Timed out")
    timeout_provider = GeminiVisionProvider(cfg, client=timeout_client, sleep_fn=lambda _: None)
    with pytest.raises(VisionProviderError):
        timeout_provider.analyze_frame(pkt, image_bgr=img)
    assert timeout_client.models.generate_content.call_count == 3

    # 3. Non-retryable 401 fails fast without retries
    class AuthError(Exception):
        code = 401

    auth_client = MagicMock()
    auth_client.models.generate_content.side_effect = AuthError("Invalid API key")
    auth_provider = GeminiVisionProvider(cfg, client=auth_client, sleep_fn=lambda _: None)
    with pytest.raises(VisionProviderError):
        auth_provider.analyze_frame(pkt, image_bgr=img)
    assert auth_client.models.generate_content.call_count == 1

    # 4. Malformed JSON, empty response, invalid bbox, and missing image bytes raise VisionProviderError
    for bad_text in ("{not valid json", "", json.dumps({"scene_summary": "Bad", "detections": [{"category": "person", "sub_label": "p", "activity": "walk", "bbox": {"ymin": 0.8, "xmin": 0.1, "ymax": 0.2, "xmax": 0.5}, "visual_score": 0.9}]})):
        bad_client = MagicMock()
        bad_client.models.generate_content.return_value = SimpleNamespace(text=bad_text)
        bad_provider = GeminiVisionProvider(cfg, client=bad_client)
        with pytest.raises(VisionProviderError):
            bad_provider.analyze_frame(pkt, image_bgr=img)

    no_img_pkt = _make_packet(image_path=None)
    with pytest.raises(VisionProviderError):
        bad_provider.analyze_frame(no_img_pkt, image_bgr=None)


def test_identical_frame_cache_avoids_repeated_vlm_calls() -> None:
    """Identical frame contents reuse cached detections while updating current frame metadata."""
    payload = {"scene_summary": "Empty pad.", "detections": []}
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text=json.dumps(payload))

    cfg = VLMConfig(_env_file=None, provider="gemini", enable_frame_cache=True, frame_cache_size=4)
    provider = GeminiVisionProvider(cfg, client=mock_client)

    identical_img = np.full((120, 160, 3), 90, dtype=np.uint8)
    pkt1 = _make_packet(frame_id="S1-DRONE-01-F00000", frame_index=0, elapsed_sec=0.0)
    pkt2 = _make_packet(frame_id="S1-DRONE-01-F00010", frame_index=10, elapsed_sec=2.0)

    r1 = provider.analyze_frame(pkt1, image_bgr=identical_img)
    r2 = provider.analyze_frame(pkt2, image_bgr=identical_img.copy())

    assert mock_client.models.generate_content.call_count == 1
    assert provider.cache_misses == 1
    assert provider.cache_hits == 1
    assert r1.cache_hit is False
    assert r2.cache_hit is True
    assert r2.frame_id == "S1-DRONE-01-F00010"
    assert r2.timestamp == pkt2.frame.timestamp
    assert r2.supporting_frame_ids == ["S1-DRONE-01-F00010"]

    provider.clear_cache()
    assert provider.cache_hits == 0
