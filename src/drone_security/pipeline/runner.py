"""End-to-end multi-drone security monitoring pipeline orchestration."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from drone_security.alerts.engine import AlertEngine
from drone_security.config import AppSettings, load_settings
from drone_security.context.manager import ContextManager
from drone_security.ingestion.synchronizer import TelemetrySynchronizer
from drone_security.ingestion.telemetry_processor import TelemetryProcessor
from drone_security.ingestion.video_processor import VideoProcessor
from drone_security.logging_utils import get_logger
from drone_security.schemas.alerts import SecurityAlert
from drone_security.schemas.ingestion import (
    FramePacket,
    SamplingConfig,
    SyntheticVideoArtifact,
    VideoFormat,
)
from drone_security.schemas.telemetry import DroneTelemetry
from drone_security.schemas.tracking import ContextualizedFrame
from drone_security.simulation.scenarios import build_scenario_telemetry, get_scenario
from drone_security.simulation.video_gen import SyntheticVideoGenerator
from drone_security.storage.database import SQLiteDatabase
from drone_security.storage.repository import SecurityRepository
from drone_security.vision.base import VisionAnalyzer
from drone_security.vision.factory import create_vision_analyzer
from drone_security.vision.sim_vision_provider import SimulationVisionProvider

logger = get_logger(__name__)


class PipelineRunResult(BaseModel):
    """Summary of an executed single-drone or multi-drone monitoring session."""

    session_id: str
    property_id: str
    drone_ids: list[str]
    scenario_id: str | None = None
    provider_name: str
    model_name: str
    frames_processed: int = 0
    detections_total: int = 0
    entities_count: int = 0
    alerts_count: int = 0
    duration_ms: float = 0.0
    db_insert_ms: float = 0.0
    alerts: list[SecurityAlert] = Field(default_factory=list)


class DroneSecurityPipeline:
    """Orchestrates ingestion, vision, context/Re-ID, alerting, and SQLite/FTS5 indexing."""

    def __init__(
        self,
        *,
        telemetry_processor: TelemetryProcessor,
        video_processor: VideoProcessor,
        synchronizer: TelemetrySynchronizer,
        vision_analyzer: VisionAnalyzer,
        context_manager: ContextManager,
        alert_engine: AlertEngine,
        repository: SecurityRepository,
    ) -> None:
        self._telemetry_processor = telemetry_processor
        self._video_processor = video_processor
        self._synchronizer = synchronizer
        self._vision_analyzer = vision_analyzer
        self._context_manager = context_manager
        self._alert_engine = alert_engine
        self._repository = repository

    @classmethod
    def from_settings(
        cls,
        settings: AppSettings | None = None,
        *,
        db: SQLiteDatabase | None = None,
        vision_analyzer: VisionAnalyzer | None = None,
    ) -> tuple[DroneSecurityPipeline, SQLiteDatabase]:
        """Build a wired pipeline using application settings and YAML configurations."""
        cfg = settings or load_settings()
        cfg.ensure_runtime_dirs()
        database = db or SQLiteDatabase(cfg.sqlite_db_path)
        repo = SecurityRepository(database)
        analyzer = vision_analyzer or create_vision_analyzer(cfg)
        pipeline = cls(
            telemetry_processor=TelemetryProcessor.from_yaml(cfg.property_zones_config),
            video_processor=VideoProcessor(),
            synchronizer=TelemetrySynchronizer(),
            vision_analyzer=analyzer,
            context_manager=ContextManager(),
            alert_engine=AlertEngine.from_yaml(cfg.alert_rules_config),
            repository=repo,
        )
        return pipeline, database

    def process_packets(
        self,
        *,
        session_id: str,
        property_id: str,
        packets: list[FramePacket],
        scenario_id: str | None = None,
        batch_db_writes: bool = False,
        vision_override: VisionAnalyzer | None = None,
    ) -> PipelineRunResult:
        """Process synchronized FramePackets across 1 or N drones chronologically."""
        started_perf = time.perf_counter()
        analyzer = vision_override or self._vision_analyzer
        ordered_packets = sorted(packets, key=lambda pkt: (pkt.frame.timestamp, pkt.frame.drone_id))
        drone_ids = sorted({pkt.frame.drone_id for pkt in ordered_packets})
        started_at = (
            ordered_packets[0].frame.timestamp if ordered_packets else datetime.now(tz=UTC)
        )
        ended_at = ordered_packets[-1].frame.timestamp if ordered_packets else started_at

        self._repository.upsert_session(
            session_id=session_id,
            property_id=property_id,
            drone_ids=drone_ids,
            scenario_id=scenario_id,
            provider_name=analyzer.provider_name,
            model_name=analyzer.model_name,
            started_at=started_at,
            ended_at=ended_at,
        )

        all_alerts: list[SecurityAlert] = []
        detections_total = 0
        bundles: list[tuple[ContextualizedFrame, list[SecurityAlert], str | None]] = []
        db_elapsed_ms = 0.0

        for pkt in ordered_packets:
            analysis = analyzer.analyze_frame(pkt)
            ctx_frame = self._context_manager.process_frame(pkt, analysis)
            frame_alerts = self._alert_engine.evaluate(ctx_frame)
            img_path_str = str(pkt.frame.image_path) if pkt.frame.image_path else None

            detections_total += len(ctx_frame.tracked_objects)
            all_alerts.extend(frame_alerts)

            if batch_db_writes:
                bundles.append((ctx_frame, frame_alerts, img_path_str))
            else:
                db_t0 = time.perf_counter()
                self._repository.save_frame_bundle(
                    ctx_frame, frame_alerts, image_path=img_path_str
                )
                db_elapsed_ms += (time.perf_counter() - db_t0) * 1000.0

        if batch_db_writes and bundles:
            db_t0 = time.perf_counter()
            self._repository.save_frame_bundles_batch(bundles)
            db_elapsed_ms += (time.perf_counter() - db_t0) * 1000.0

        total_ms = round((time.perf_counter() - started_perf) * 1000.0, 3)
        entities_count = len(self._context_manager.reid.get_entities(property_id))

        logger.info(
            "Pipeline session completed",
            extra={
                "session_id": session_id,
                "property_id": property_id,
                "drone_ids": drone_ids,
                "frames_processed": len(ordered_packets),
                "alerts_count": len(all_alerts),
                "duration_ms": total_ms,
            },
        )
        return PipelineRunResult(
            session_id=session_id,
            property_id=property_id,
            drone_ids=drone_ids,
            scenario_id=scenario_id,
            provider_name=analyzer.provider_name,
            model_name=analyzer.model_name,
            frames_processed=len(ordered_packets),
            detections_total=detections_total,
            entities_count=entities_count,
            alerts_count=len(all_alerts),
            duration_ms=total_ms,
            db_insert_ms=round(db_elapsed_ms, 3),
            alerts=all_alerts,
        )

    def run_video_stream(
        self,
        *,
        video_path: Path | str,
        telemetry_records: list[DroneTelemetry],
        property_id: str,
        drone_id: str,
        session_id: str,
        start_time: datetime,
        sampling_config: SamplingConfig | None = None,
        frames_output_dir: Path | str | None = None,
        max_tolerance_sec: float = 2.0,
        batch_db_writes: bool = False,
    ) -> PipelineRunResult:
        """Ingest an external MP4/AVI video and telemetry sequence end-to-end."""
        validated_telemetry = self._telemetry_processor.process_batch(list(telemetry_records))
        ingestion_res = self._video_processor.extract_frames(
            video_path,
            property_id=property_id,
            drone_id=drone_id,
            session_id=session_id,
            start_time=start_time,
            sampling_config=sampling_config,
            output_dir=frames_output_dir,
        )
        packets = self._synchronizer.synchronize(
            ingestion_res.frames,
            validated_telemetry,
            max_tolerance_sec=max_tolerance_sec,
        )
        return self.process_packets(
            session_id=session_id,
            property_id=property_id,
            packets=packets,
            batch_db_writes=batch_db_writes,
        )

    def run_scenario(
        self,
        scenario_id: str,
        *,
        output_dir: Path | str,
        session_id: str | None = None,
        fps: float = 4.0,
        sampling_config: SamplingConfig | None = None,
        video_format: VideoFormat = VideoFormat.MP4,
        batch_db_writes: bool = False,
        use_artifact_manifest_in_sim: bool = True,
    ) -> PipelineRunResult:
        """Generate synthetic video & telemetry for a scenario and execute the full pipeline."""
        scenario = get_scenario(scenario_id)
        resolved_session = session_id or f"SIM-{scenario.scenario_id.upper()}"
        out_root = Path(output_dir)
        videos_dir = out_root / "videos"
        frames_dir = out_root / "frames"

        streams = build_scenario_telemetry(
            scenario_id, self._telemetry_processor, session_id=resolved_session
        )
        video_gen = SyntheticVideoGenerator()
        sample_cfg = sampling_config or SamplingConfig(
            interval_sec=scenario.sample_interval_sec,
            save_frames=True,
        )

        all_packets: list[FramePacket] = []
        merged_manifest = []
        for mission in scenario.drones:
            drone_id = mission.drone_id
            artifact: SyntheticVideoArtifact = video_gen.generate_for_drone(
                scenario_id,
                drone_id=drone_id,
                telemetry_stream=streams[drone_id],
                output_path=videos_dir / f"{resolved_session}_{drone_id}.{video_format.value}",
                video_format=video_format,
                fps=fps,
            )
            merged_manifest.extend(artifact.expected_actors)
            ingestion_res = self._video_processor.extract_frames(
                artifact.video_path,
                property_id=scenario.property_id,
                drone_id=drone_id,
                session_id=resolved_session,
                start_time=scenario.start_time,
                sampling_config=sample_cfg,
                output_dir=frames_dir,
            )
            packets = self._synchronizer.synchronize(
                ingestion_res.frames,
                streams[drone_id],
                max_tolerance_sec=max(2.0, scenario.sample_interval_sec),
            )
            all_packets.extend(packets)

        vision_override: VisionAnalyzer | None = None
        if (
            use_artifact_manifest_in_sim
            and self._vision_analyzer.provider_name == "simulation"
        ):
            vision_override = SimulationVisionProvider(
                certainty_threshold=self._vision_analyzer.certainty_threshold,
                scenario_id=scenario_id,
                manifest_entries=merged_manifest,
            )

        return self.process_packets(
            session_id=resolved_session,
            property_id=scenario.property_id,
            packets=all_packets,
            scenario_id=scenario_id,
            batch_db_writes=batch_db_writes,
            vision_override=vision_override,
        )
