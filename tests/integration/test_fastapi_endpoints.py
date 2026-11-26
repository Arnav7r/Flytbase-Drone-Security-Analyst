"""Integration tests for FastAPI multi-drone endpoints and Streamlit dashboard import."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

from drone_security.api import create_app
from drone_security.config import AgentLLMConfig, AppSettings, VLMConfig


def test_fastapi_endpoints_end_to_end(project_root: Path, tmp_path: Path) -> None:
    """All FastAPI routes operate cleanly in offline simulation mode."""
    settings = AppSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_db_path=tmp_path / "data" / "api_test.db",
        frames_dir=tmp_path / "data" / "frames",
        property_zones_config=project_root / "configs" / "property_zones.yaml",
        alert_rules_config=project_root / "configs" / "alert_rules.yaml",
        vlm=VLMConfig(_env_file=None, provider="simulation"),
        agent_llm=AgentLLMConfig(_env_file=None, provider="simulation"),
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # 1. Health & scenarios
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["vlm_provider"] == "simulation"
        assert health.json()["agent_llm_provider"] == "simulation"

        scenarios = client.get("/scenarios")
        assert scenarios.status_code == 200
        assert any(s["scenario_id"] == "recurring_vehicle_recon" for s in scenarios.json())

        # 2. Simulate ingest
        sim = client.post(
            "/ingest/simulate",
            json={"scenario_id": "recurring_vehicle_recon", "fps": 4.0},
        )
        assert sim.status_code == 200
        sim_data = sim.json()
        assert sim_data["frames_processed"] > 0
        assert sim_data["alerts_count"] >= 2

        # Unknown scenario -> 404
        missing_sim = client.post("/ingest/simulate", json={"scenario_id": "bad_id"})
        assert missing_sim.status_code == 404

        # 3. Sessions, frames, frame details, raw & annotated image
        sessions = client.get("/sessions", params={"property_id": "PROP-ALPHA"})
        assert sessions.status_code == 200
        assert len(sessions.json()) == 1

        frames = client.get("/frames", params={"property_id": "PROP-ALPHA", "drone_id": "DRONE-01"})
        assert frames.status_code == 200
        frame_list = frames.json()
        assert len(frame_list) > 0
        fid = frame_list[5]["frame_id"]

        detail = client.get(f"/frames/{fid}")
        assert detail.status_code == 200
        assert detail.json()["frame_id"] == fid

        img_raw = client.get(f"/frames/{fid}/image")
        assert img_raw.status_code == 200
        assert img_raw.headers["content-type"] == "image/jpeg"

        img_ann = client.get(f"/frames/{fid}/image", params={"annotated": "true"})
        assert img_ann.status_code == 200
        assert len(img_ann.content) > 500

        assert client.get("/frames/NONEXISTENT-FRAME").status_code == 404
        assert client.get("/frames/NONEXISTENT-FRAME/image").status_code == 404

        # 4. Alerts, entities, FTS5 search, telemetry summary, and LangChain analyst
        alerts = client.get("/alerts", params={"property_id": "PROP-ALPHA"})
        assert alerts.status_code == 200
        assert len(alerts.json()) >= 2
        assert all(len(a["supporting_frame_ids"]) >= 1 for a in alerts.json())

        entities = client.get("/entities", params={"property_id": "PROP-ALPHA"})
        assert entities.status_code == 200
        assert len(entities.json()) >= 1

        search = client.get("/search", params={"q": "sedan", "property_id": "PROP-ALPHA"})
        assert search.status_code == 200
        assert len(search.json()) > 0

        summary = client.get("/telemetry/summary", params={"property_id": "PROP-ALPHA"})
        assert summary.status_code == 200
        assert summary.json()[0]["drone_id"] == "DRONE-01"

        agent_res = client.post(
            "/agent/ask",
            json={
                "query": "Were any recurring vehicles or zone intrusions detected?",
                "property_id": "PROP-ALPHA",
            },
        )
        assert agent_res.status_code == 200
        assert len(agent_res.json()["citations"]) > 0


def test_dashboard_module_loads_cleanly(project_root: Path) -> None:
    """Verify dashboard/app.py imports cleanly without runtime errors."""
    spec = importlib.util.spec_from_file_location("dashboard_app", project_root / "dashboard" / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "render_dashboard")
