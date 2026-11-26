"""Reproducible accuracy and sampling-interval evaluation across synthetic ground-truth scenarios."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from drone_security.config import AgentLLMConfig, AppSettings, VLMConfig
from drone_security.pipeline import DroneSecurityPipeline
from drone_security.schemas.ingestion import SamplingConfig
from drone_security.schemas.vision import CertaintyStatus
from drone_security.simulation.scenarios import list_scenarios
from drone_security.storage import SecurityRepository


def evaluate_scenarios(*, interval_override_sec: float | None = None) -> dict[str, Any]:
    """Run all registered deterministic scenarios and measure detection, certainty, and alert accuracy."""
    project_root = Path(__file__).resolve().parents[1]
    scenario_results: list[dict[str, Any]] = []
    expected_alert_tp = 0
    expected_alert_fp = 0
    expected_alert_fn = 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for scen in list_scenarios():
            settings = AppSettings(
                _env_file=None,
                data_dir=tmp_path / scen.scenario_id,
                sqlite_db_path=tmp_path / f"{scen.scenario_id}.db",
                frames_dir=tmp_path / scen.scenario_id / "frames",
                property_zones_config=project_root / "configs" / "property_zones.yaml",
                alert_rules_config=project_root / "configs" / "alert_rules.yaml",
                vlm=VLMConfig(_env_file=None, provider="simulation"),
                agent_llm=AgentLLMConfig(_env_file=None, provider="simulation"),
            )
            pipeline, db = DroneSecurityPipeline.from_settings(settings)
            repo = SecurityRepository(db)
            try:
                sampling = SamplingConfig(
                    interval_sec=interval_override_sec or scen.sample_interval_sec,
                    save_frames=False,
                )
                res = pipeline.run_scenario(
                    scen.scenario_id,
                    output_dir=tmp_path / f"vid_{scen.scenario_id}",
                    fps=4.0,
                    sampling_config=sampling,
                )
                actual_types = {a.event_type.value for a in res.alerts}
                expected_types = set(scen.expected_alert_types)
                tp = len(actual_types & expected_types)
                fp = len(actual_types - expected_types)
                fn = len(expected_types - actual_types)
                expected_alert_tp += tp
                expected_alert_fp += fp
                expected_alert_fn += fn

                frames = repo.query_frames(session_id=res.session_id, limit=500)
                det_rows = []
                for f in frames:
                    details = repo.get_frame_details(f["frame_id"])
                    if details:
                        det_rows.extend(details["detections"])
                confirmed_dets = sum(1 for d in det_rows if d["certainty_status"] == CertaintyStatus.CONFIRMED.value)
                uncertain_dets = sum(1 for d in det_rows if d["certainty_status"] == CertaintyStatus.UNCERTAIN.value)

                scenario_results.append(
                    {
                        "scenario_id": scen.scenario_id,
                        "drones": len(res.drone_ids),
                        "frames_processed": res.frames_processed,
                        "detections": res.detections_total,
                        "confirmed_detections": confirmed_dets,
                        "uncertain_detections": uncertain_dets,
                        "entities": res.entities_count,
                        "expected_alerts": sorted(expected_types),
                        "actual_alerts": sorted(actual_types),
                        "duration_ms": res.duration_ms,
                    }
                )
            finally:
                db.close()

    precision = (
        expected_alert_tp / (expected_alert_tp + expected_alert_fp)
        if (expected_alert_tp + expected_alert_fp) > 0
        else 1.0
    )
    recall = (
        expected_alert_tp / (expected_alert_tp + expected_alert_fn)
        if (expected_alert_tp + expected_alert_fn) > 0
        else 1.0
    )
    return {
        "mode": "deterministic_simulation",
        "interval_sec": interval_override_sec or "scenario_default",
        "alert_precision": round(precision, 4),
        "alert_recall": round(recall, 4),
        "tp": expected_alert_tp,
        "fp": expected_alert_fp,
        "fn": expected_alert_fn,
        "scenarios": scenario_results,
    }


def main() -> None:
    default_eval = evaluate_scenarios(interval_override_sec=None)
    ablation_4s = evaluate_scenarios(interval_override_sec=4.0)
    output = {
        "disclaimer": (
            "Metrics measured in offline deterministic SimulationVisionProvider mode on synthetic "
            "OpenCV scenarios; live Gemini VLM accuracy and latency depend on real imagery and network conditions."
        ),
        "default_sampling": default_eval,
        "ablation_4s_sampling": ablation_4s,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
