"""FastAPI REST endpoints for multi-drone ingestion, inspection, FTS5 search, and agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from drone_security.exceptions import SimulationScenarioError
from drone_security.schemas.agent import AgentQueryRequest, AgentResponse
from drone_security.schemas.ingestion import SamplingConfig, VideoFormat
from drone_security.simulation.scenarios import get_scenario, list_scenarios

router = APIRouter()


class SimulateIngestRequest(BaseModel):
    """Request body for running a deterministic single- or multi-drone simulation."""

    scenario_id: str = Field(default="recurring_vehicle_recon", min_length=1)
    session_id: str | None = None
    fps: float = Field(default=4.0, gt=0.0, le=30.0)
    interval_sec: float | None = Field(default=None, gt=0.0)
    video_format: VideoFormat = VideoFormat.MP4


@router.get("/")
def root_info() -> dict[str, str]:
    """Return basic API metadata and documentation paths."""
    return {
        "service": "FlytBase Drone Security Analyst API",
        "status": "ok",
        "health_url": "/health",
        "docs_url": "/docs",
    }


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    """Return service status and independent VLM / LangChain LLM configurations."""
    settings = request.app.state.settings
    return {
        "status": "ok",
        "vlm_provider": settings.vlm.provider,
        "vlm_model": settings.vlm.model_name,
        "agent_llm_provider": settings.agent_llm.provider,
        "agent_llm_model": settings.agent_llm.model_name,
        "sqlite_db_path": str(settings.sqlite_db_path),
    }


@router.get("/scenarios")
def get_scenarios() -> list[dict[str, Any]]:
    """List available deterministic simulation scenarios."""
    return [
        {
            "scenario_id": s.scenario_id,
            "name": s.name,
            "description": s.description,
            "property_id": s.property_id,
            "drones": [d.drone_id for d in s.drones],
            "expected_alert_types": s.expected_alert_types,
        }
        for s in list_scenarios()
    ]


@router.post("/ingest/simulate")
def simulate_ingest(payload: SimulateIngestRequest, request: Request) -> dict[str, Any]:
    """Run an end-to-end simulated patrol scenario and persist all observations & alerts."""
    try:
        scenario = get_scenario(payload.scenario_id)
    except SimulationScenarioError as exc:
        raise HTTPException(status_code=404, detail=exc.message) from exc

    settings = request.app.state.settings
    pipeline = request.app.state.pipeline
    sampling_cfg = SamplingConfig(
        interval_sec=payload.interval_sec or scenario.sample_interval_sec,
        save_frames=True,
    )
    result = pipeline.run_scenario(
        payload.scenario_id,
        output_dir=settings.data_dir / "simulations",
        session_id=payload.session_id,
        fps=payload.fps,
        sampling_config=sampling_cfg,
        video_format=payload.video_format,
    )
    return result.model_dump(mode="json")


@router.get("/sessions")
def list_sessions(
    request: Request,
    property_id: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    """List indexed monitoring sessions."""
    return request.app.state.repository.list_sessions(property_id=property_id)


@router.get("/frames")
def list_frames(
    request: Request,
    property_id: str | None = Query(default=None),
    drone_id: str | None = Query(default=None),
    session_id: str | None = Query(default=None),
    camera_zone: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    """Query indexed video frames filtered by property, drone, session, or zone."""
    return request.app.state.repository.query_frames(
        property_id=property_id,
        drone_id=drone_id,
        session_id=session_id,
        camera_zone=camera_zone,
        limit=limit,
    )


@router.get("/frames/{frame_id}")
def get_frame(frame_id: str, request: Request) -> dict[str, Any]:
    """Retrieve complete frame metadata, detections, and evidence-linked alerts."""
    details = request.app.state.repository.get_frame_details(frame_id)
    if details is None:
        raise HTTPException(status_code=404, detail=f"Frame '{frame_id}' not found.")
    return details


@router.get("/frames/{frame_id}/image")
def get_frame_image(
    frame_id: str,
    request: Request,
    annotated: bool = Query(default=False),
) -> Response:
    """Serve stored frame snapshot (with optional color-coded detection & track overlays)."""
    details = request.app.state.repository.get_frame_details(frame_id)
    if details is None:
        raise HTTPException(status_code=404, detail=f"Frame '{frame_id}' not found.")
    raw_path = details.get("image_path")
    if not raw_path:
        raise HTTPException(status_code=404, detail=f"No image snapshot stored for '{frame_id}'.")

    img_path = Path(raw_path).resolve()
    if not img_path.exists() or not img_path.is_file():
        raise HTTPException(status_code=404, detail=f"Snapshot file missing for '{frame_id}'.")

    if not annotated:
        return FileResponse(img_path, media_type="image/jpeg")

    img = cv2.imread(str(img_path))
    if img is None:
        raise HTTPException(status_code=500, detail=f"Failed to decode snapshot '{frame_id}'.")

    h, w = img.shape[:2]
    for det in details.get("detections", []):
        bbox = json.loads(det["bbox_json"])
        x1 = max(0, min(w - 1, int(round(bbox["xmin"] * w))))
        y1 = max(0, min(h - 1, int(round(bbox["ymin"] * h))))
        x2 = max(x1 + 1, min(w, int(round(bbox["xmax"] * w))))
        y2 = max(y1 + 1, min(h, int(round(bbox["ymax"] * h))))
        is_confirmed = det["certainty_status"] == "confirmed"
        color = (50, 205, 50) if is_confirmed else (0, 165, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{det['track_id']} | {det['sub_label']} [{det['certainty_status']}]"
        cv2.putText(
            img,
            label,
            (x1, max(38, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1,
            cv2.LINE_AA,
        )

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode annotated frame.")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@router.get("/alerts")
def list_alerts(
    request: Request,
    property_id: str | None = Query(default=None),
    drone_id: str | None = Query(default=None),
    session_id: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    event_type: str | None = Query(default=None),
    certainty_status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    """Query evidence-based security alerts."""
    return request.app.state.repository.query_alerts(
        property_id=property_id,
        drone_id=drone_id,
        session_id=session_id,
        severity=severity,
        event_type=event_type,
        certainty_status=certainty_status,
        limit=limit,
    )


@router.get("/entities")
def list_entities(
    request: Request,
    property_id: str | None = Query(default=None),
    entity_id: str | None = Query(default=None),
    category: str | None = Query(default=None),
    dominant_color: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    """List recurring vehicle and object EntityProfiles."""
    profiles = request.app.state.repository.get_entities(
        property_id=property_id,
        entity_id=entity_id,
        category=category,
        dominant_color=dominant_color,
        limit=limit,
    )
    return [p.model_dump(mode="json") for p in profiles]


@router.get("/search")
def search_observations(
    request: Request,
    q: str = Query(..., min_length=1),
    property_id: str | None = Query(default=None),
    drone_id: str | None = Query(default=None),
    certainty_filter: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
) -> list[dict[str, Any]]:
    """Run SQLite FTS5 full-text search across historical observations and alerts."""
    return request.app.state.repository.search_fts(
        q,
        property_id=property_id,
        drone_id=drone_id,
        certainty_filter=certainty_filter,
        limit=limit,
    )


@router.get("/telemetry/summary")
def telemetry_summary(
    request: Request,
    property_id: str | None = Query(default=None),
    drone_id: str | None = Query(default=None),
    session_id: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    """Return aggregated drone telemetry statistics."""
    return request.app.state.repository.get_telemetry_summary(
        property_id=property_id,
        drone_id=drone_id,
        session_id=session_id,
    )


@router.post("/agent/ask", response_model=AgentResponse)
def ask_analyst_agent(payload: AgentQueryRequest, request: Request) -> AgentResponse:
    """Ask the LangChain historical security analyst agent a natural-language question."""
    return request.app.state.agent.ask(payload)
