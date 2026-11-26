"""Read-only LangChain retrieval tools backed by SQLite and FTS5."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from langchain_core.tools import BaseTool, tool

from drone_security.storage.repository import SecurityRepository


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    return datetime.fromisoformat(ts)


def build_analyst_tools(repository: SecurityRepository) -> list[BaseTool]:
    """Create read-only LangChain tools scoped to a SecurityRepository instance."""

    @tool
    def search_observations_fts(
        query: str,
        property_id: str | None = None,
        drone_id: str | None = None,
        certainty_filter: str | None = None,
        limit: int = 10,
    ) -> str:
        """Search historical frame scenes, detections, and alerts using SQLite FTS5.
        certainty_filter may be 'confirmed' or 'uncertain'."""
        hits = repository.search_fts(
            query,
            property_id=property_id,
            drone_id=drone_id,
            certainty_filter=certainty_filter,
            limit=limit,
        )
        return json.dumps(hits, default=str)

    @tool
    def query_alerts_with_evidence(
        property_id: str | None = None,
        drone_id: str | None = None,
        severity: str | None = None,
        event_type: str | None = None,
        certainty_status: str | None = None,
        start_iso: str | None = None,
        end_iso: str | None = None,
        limit: int = 15,
    ) -> str:
        """Query generated security alerts with supporting frame IDs, rules, and severity."""
        rows = repository.query_alerts(
            property_id=property_id,
            drone_id=drone_id,
            severity=severity,
            event_type=event_type,
            certainty_status=certainty_status,
            start_time=_parse_iso(start_iso),
            end_time=_parse_iso(end_iso),
            limit=limit,
        )
        # Drop serialized JSON duplicate field to keep LLM context compact
        cleaned: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item.pop("supporting_frame_ids_json", None)
            cleaned.append(item)
        return json.dumps(cleaned, default=str)

    @tool
    def get_entity_history(
        property_id: str | None = None,
        entity_id: str | None = None,
        category: str | None = None,
        dominant_color: str | None = None,
    ) -> str:
        """Retrieve recurring vehicle/object entity profiles, drones seen by, and sighting counts."""
        profiles = repository.get_entities(
            property_id=property_id,
            entity_id=entity_id,
            category=category,
            dominant_color=dominant_color,
        )
        return json.dumps([p.model_dump(mode="json") for p in profiles], default=str)

    @tool
    def get_frame_details(frame_id: str) -> str:
        """Inspect complete telemetry, detections, and evidence-linked alerts for one frame_id."""
        details = repository.get_frame_details(frame_id)
        if details is None:
            return json.dumps({"error": f"Frame '{frame_id}' not found."})
        details.pop("telemetry_json", None)
        return json.dumps(details, default=str)

    @tool
    def get_fleet_telemetry_summary(
        property_id: str | None = None,
        drone_id: str | None = None,
    ) -> str:
        """Summarize frame counts, battery bounds, altitude, and restricted-zone time per drone."""
        summary = repository.get_telemetry_summary(property_id=property_id, drone_id=drone_id)
        return json.dumps(summary, default=str)

    return [
        search_observations_fts,
        query_alerts_with_evidence,
        get_entity_history,
        get_frame_details,
        get_fleet_telemetry_summary,
    ]
