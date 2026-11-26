"""End-to-end integration tests across all 5 core scenarios in deterministic simulation mode."""

from __future__ import annotations

from pathlib import Path

from drone_security.config import AgentLLMConfig, AppSettings, VLMConfig
from drone_security.pipeline import DroneSecurityPipeline
from drone_security.schemas.alerts import AlertEventType
from drone_security.schemas.vision import CertaintyStatus
from drone_security.storage import SecurityRepository


def _build_test_pipeline(
    project_root: Path, tmp_path: Path
) -> tuple[DroneSecurityPipeline, object]:
    settings = AppSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_db_path=tmp_path / "data" / "e2e.db",
        frames_dir=tmp_path / "data" / "frames",
        property_zones_config=project_root / "configs" / "property_zones.yaml",
        alert_rules_config=project_root / "configs" / "alert_rules.yaml",
        vlm=VLMConfig(_env_file=None, provider="simulation"),
        agent_llm=AgentLLMConfig(_env_file=None, provider="simulation"),
    )
    return DroneSecurityPipeline.from_settings(settings)


def test_e2e_single_drone_scenarios(project_root: Path, tmp_path: Path) -> None:
    """Normal delivery, night intrusion, recurring vehicle, and low-light scenarios match expectations."""
    pipeline, db = _build_test_pipeline(project_root, tmp_path)
    repo = SecurityRepository(db)
    try:
        # 1. Normal daytime delivery -> 0 alerts
        res_delivery = pipeline.run_scenario(
            "normal_delivery", output_dir=tmp_path / "sim_out", fps=4.0
        )
        assert res_delivery.frames_processed > 0
        assert res_delivery.detections_total > 0
        assert res_delivery.alerts_count == 0

        # 2. Night perimeter intrusion -> zone_intrusion + loitering
        res_intrusion = pipeline.run_scenario(
            "night_perimeter_intrusion", output_dir=tmp_path / "sim_out", fps=4.0
        )
        intrusion_types = {a.event_type for a in res_intrusion.alerts}
        assert AlertEventType.ZONE_INTRUSION in intrusion_types
        assert AlertEventType.LOITERING in intrusion_types
        assert all(len(a.supporting_frame_ids) >= 1 for a in res_intrusion.alerts)

        # 3. Recurring vehicle -> zone_intrusion + recurring_visitor
        res_recon = pipeline.run_scenario(
            "recurring_vehicle_recon", output_dir=tmp_path / "sim_out", fps=4.0
        )
        recon_types = {a.event_type for a in res_recon.alerts}
        assert AlertEventType.ZONE_INTRUSION in recon_types
        assert AlertEventType.RECURRING_VISITOR in recon_types

        # 4. Low-light uncertain sighting -> uncertain_anomaly only (no confirmed intrusion)
        res_low = pipeline.run_scenario(
            "low_light_uncertain_sighting", output_dir=tmp_path / "sim_out", fps=4.0
        )
        low_types = {a.event_type for a in res_low.alerts}
        assert AlertEventType.UNCERTAIN_ANOMALY in low_types
        assert AlertEventType.ZONE_INTRUSION not in low_types
        assert all(a.certainty_status == CertaintyStatus.UNCERTAIN for a in res_low.alerts)

        # Verify FTS5 retrieval across persisted sessions
        fts_hits = repo.search_fts("sedan", property_id="PROP-ALPHA", certainty_filter="confirmed")
        assert len(fts_hits) > 0
    finally:
        db.close()


def test_e2e_multi_drone_property_patrol(project_root: Path, tmp_path: Path) -> None:
    """Two drones on PROP-ALPHA correlate a recurring red pickup across drones into one entity."""
    pipeline, db = _build_test_pipeline(project_root, tmp_path)
    repo = SecurityRepository(db)
    try:
        res = pipeline.run_scenario(
            "multi_drone_property_patrol",
            output_dir=tmp_path / "multi_out",
            fps=4.0,
            batch_db_writes=True,
        )
        assert res.drone_ids == ["DRONE-01", "DRONE-02"]
        assert res.frames_processed >= 20
        alert_types = {a.event_type for a in res.alerts}
        assert AlertEventType.ZONE_INTRUSION in alert_types
        assert AlertEventType.RECURRING_VISITOR in alert_types

        entities = repo.get_entities(property_id="PROP-ALPHA", dominant_color="red")
        assert len(entities) == 1
        assert set(entities[0].seen_by_drones) == {"DRONE-01", "DRONE-02"}

        summary = repo.get_telemetry_summary(session_id=res.session_id)
        assert {row["drone_id"] for row in summary} == {"DRONE-01", "DRONE-02"}
    finally:
        db.close()
