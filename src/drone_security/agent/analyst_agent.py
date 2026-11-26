"""Independent LangChain historical security analyst agent with deterministic offline fallback."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from drone_security.agent.tools import build_analyst_tools
from drone_security.config import AgentLLMConfig, AppSettings, load_settings
from drone_security.exceptions import ConfigurationError
from drone_security.logging_utils import get_logger
from drone_security.schemas.agent import AgentQueryRequest, AgentResponse, EvidenceCitation
from drone_security.schemas.vision import CertaintyStatus
from drone_security.storage.repository import SecurityRepository

logger = get_logger(__name__)

ANALYST_SYSTEM_INSTRUCTION = """You are a grounded Drone Security Analyst AI investigating historical surveillance logs.
Use ONLY the provided read-only database tools to inspect frames, detections, recurring entities, alerts, and telemetry.

CRITICAL GROUNDING RULES:
1. NEVER invent timestamps, frame_ids, entity_ids, license plates, or security incidents not returned by tools.
2. ALWAYS cite exact frame_id, drone_id, and ISO-8601 timestamp for claims.
3. ALWAYS distinguish 'confirmed' detections from 'uncertain' visual descriptions, and 'confirmed_match' vs 'tentative_match' Re-ID.
4. If the tools return no matching evidence, explicitly state that no matching observations were found.
"""

_STOPWORDS = {
    "and",
    "not",
    "for",
    "what",
    "when",
    "where",
    "which",
    "were",
    "did",
    "does",
    "any",
    "show",
    "find",
    "tell",
    "about",
    "the",
    "near",
    "with",
    "from",
    "have",
    "has",
    "was",
    "are",
    "there",
    "happened",
    "during",
    "between",
    "after",
    "before",
}


def _extract_keywords(query: str) -> str:
    words = re.findall(r"[A-Za-z0-9_]+", query.lower())
    filtered = [w for w in words if len(w) >= 3 and w not in _STOPWORDS]
    return " OR ".join(filtered[:6]) if filtered else ""


class SecurityAnalystAgent:
    """Answers historical investigative questions using independent AgentLLMConfig and SQLite/FTS5 tools."""

    def __init__(
        self,
        repository: SecurityRepository,
        config: AgentLLMConfig | None = None,
        *,
        fallback_api_key: str | None = None,
        chat_model: Any | None = None,
        max_iterations: int = 5,
    ) -> None:
        self._repo = repository
        self._config = config or AgentLLMConfig(_env_file=None)
        self._fallback_api_key = fallback_api_key
        self._tools = build_analyst_tools(repository)
        self._tool_map = {t.name: t for t in self._tools}
        self._max_iterations = max(1, max_iterations)
        self._chat_model = chat_model

        if self._config.provider == "gemini" and self._chat_model is None:
            api_key = self._config.resolve_api_key(fallback_api_key)
            self._chat_model = ChatGoogleGenerativeAI(
                model=self._config.model_name,
                google_api_key=api_key,
                temperature=self._config.temperature,
                max_output_tokens=self._config.max_output_tokens,
                timeout=self._config.timeout_sec,
            )

    @classmethod
    def from_settings(
        cls,
        repository: SecurityRepository,
        settings: AppSettings | None = None,
        *,
        chat_model: Any | None = None,
    ) -> SecurityAnalystAgent:
        cfg = settings or load_settings()
        return cls(
            repository,
            cfg.agent_llm,
            fallback_api_key=cfg.gemini_api_key,
            chat_model=chat_model,
        )

    def _citations_from_records(
        self,
        *,
        alerts: list[dict[str, Any]] | None = None,
        fts_hits: list[dict[str, Any]] | None = None,
        frame_details: dict[str, Any] | None = None,
    ) -> list[EvidenceCitation]:
        citations: list[EvidenceCitation] = []
        seen_frames: set[str] = set()

        for alert in alerts or []:
            for fid in alert.get("supporting_frame_ids", []):
                if fid in seen_frames:
                    continue
                seen_frames.add(fid)
                citations.append(
                    EvidenceCitation(
                        frame_id=fid,
                        property_id=alert["property_id"],
                        drone_id=alert["drone_id"],
                        timestamp=datetime.fromisoformat(alert["timestamp"]),
                        certainty_status=CertaintyStatus(alert["certainty_status"]),
                        excerpt=alert["summary"],
                    )
                )

        for hit in fts_hits or []:
            fid = hit["frame_id"]
            if fid in seen_frames:
                continue
            seen_frames.add(fid)
            details = self._repo.get_frame_details(fid)
            certainty = CertaintyStatus.CONFIRMED
            if details and details.get("detections"):
                statuses = {d["certainty_status"] for d in details["detections"]}
                if CertaintyStatus.CONFIRMED.value not in statuses:
                    certainty = CertaintyStatus.UNCERTAIN
            citations.append(
                EvidenceCitation(
                    frame_id=fid,
                    property_id=hit["property_id"],
                    drone_id=hit["drone_id"],
                    timestamp=datetime.fromisoformat(hit["timestamp"]),
                    certainty_status=certainty,
                    excerpt=hit["scene_summary"],
                )
            )

        if frame_details and frame_details.get("frame_id") not in seen_frames:
            fid = frame_details["frame_id"]
            certainty = CertaintyStatus.CONFIRMED
            if frame_details.get("detections"):
                statuses = {d["certainty_status"] for d in frame_details["detections"]}
                if CertaintyStatus.CONFIRMED.value not in statuses:
                    certainty = CertaintyStatus.UNCERTAIN
            citations.append(
                EvidenceCitation(
                    frame_id=fid,
                    property_id=frame_details["property_id"],
                    drone_id=frame_details["drone_id"],
                    timestamp=datetime.fromisoformat(frame_details["timestamp"]),
                    certainty_status=certainty,
                    excerpt=frame_details["scene_summary"],
                )
            )

        return citations[:10]

    def _run_simulation_analyst(self, request: AgentQueryRequest) -> AgentResponse:
        """Deterministic offline query planner invoking the LangChain read-only tools."""
        q_lower = request.query.lower()
        tools_used: list[str] = []
        sections: list[str] = []
        alerts_data: list[dict[str, Any]] = []
        fts_data: list[dict[str, Any]] = []
        frame_detail: dict[str, Any] | None = None

        # 1. Explicit frame lookup if frame_id mentioned
        frame_match = re.search(r"\b[A-Z0-9_-]+-F\d{5}\b", request.query)
        if frame_match:
            fid = frame_match.group(0)
            raw = self._tool_map["get_frame_details"].invoke({"frame_id": fid})
            tools_used.append("get_frame_details")
            parsed = json.loads(raw)
            if "error" not in parsed:
                frame_detail = parsed
                sections.append(
                    f"Frame {fid} ({parsed['property_id']}/{parsed['drone_id']} at {parsed['timestamp']}, "
                    f"zone={parsed['camera_zone']}): {parsed['scene_summary']}"
                )

        # 2. Alerts lookup
        if any(
            kw in q_lower
            for kw in ("alert", "intru", "loiter", "anomaly", "security", "incident", "event")
        ):
            certainty_arg = "uncertain" if "uncertain" in q_lower else None
            raw = self._tool_map["query_alerts_with_evidence"].invoke(
                {
                    "property_id": request.property_id,
                    "drone_id": request.drone_id,
                    "certainty_status": certainty_arg,
                    "start_iso": request.start_time.isoformat() if request.start_time else None,
                    "end_iso": request.end_time.isoformat() if request.end_time else None,
                    "limit": 10,
                }
            )
            tools_used.append("query_alerts_with_evidence")
            alerts_data = json.loads(raw)
            if alerts_data:
                lines = [
                    f"- [{a['severity'].upper()} | {a['certainty_status']}] {a['event_type']} "
                    f"via {a['rule_id']} at {a['timestamp']} ({a['drone_id']} @ {a['location_zone']}): "
                    f"{a['summary']} (frames: {', '.join(a['supporting_frame_ids'])})"
                    for a in alerts_data[:5]
                ]
                sections.append("Security Alerts:\n" + "\n".join(lines))

        # 3. Recurring entities / vehicles
        if any(
            kw in q_lower
            for kw in ("vehicle", "sedan", "car", "van", "truck", "entity", "recurr", "repeat", "visitor", "person")
        ):
            raw = self._tool_map["get_entity_history"].invoke({"property_id": request.property_id})
            tools_used.append("get_entity_history")
            entities = json.loads(raw)
            if entities:
                lines = [
                    f"- {e['entity_id']}: {e['descriptive_label']} "
                    f"(status={e['reid_status']}, sightings={e['sighting_count']}, "
                    f"drones={','.join(e['seen_by_drones'])}, last_zone={e['last_camera_zone']})"
                    for e in entities[:5]
                ]
                sections.append("Tracked Entities:\n" + "\n".join(lines))

        # 4. Telemetry summary
        if any(kw in q_lower for kw in ("telemetry", "battery", "altitude", "drone", "fleet", "patrol")):
            raw = self._tool_map["get_fleet_telemetry_summary"].invoke(
                {"property_id": request.property_id, "drone_id": request.drone_id}
            )
            tools_used.append("get_fleet_telemetry_summary")
            telem_rows = json.loads(raw)
            if telem_rows:
                lines = [
                    f"- {r['property_id']}/{r['drone_id']}: {r['frame_count']} frames, "
                    f"battery {r['min_battery_pct']:.1f}%–{r['max_battery_pct']:.1f}%, "
                    f"max_alt={r['max_altitude_m']:.1f}m, restricted_frames={r['restricted_zone_frames']}"
                    for r in telem_rows
                ]
                sections.append("Fleet Telemetry Summary:\n" + "\n".join(lines))

        # 5. FTS5 search (explicit uncertain filter if asked, or keyword search)
        fts_query = _extract_keywords(request.query)
        certainty_filter = "uncertain" if "uncertain" in q_lower else (
            "confirmed" if "confirmed" in q_lower else None
        )
        if fts_query:
            raw = self._tool_map["search_observations_fts"].invoke(
                {
                    "query": fts_query,
                    "property_id": request.property_id,
                    "drone_id": request.drone_id,
                    "certainty_filter": certainty_filter,
                    "limit": 8,
                }
            )
            tools_used.append("search_observations_fts")
            fts_data = json.loads(raw)
            if fts_data:
                lines = [
                    f"- {h['frame_id']} ({h['timestamp']}, {h['drone_id']} @ {h['camera_zone']}): {h['scene_summary']}"
                    for h in fts_data[:5]
                ]
                sections.append("Indexed Frame Observations:\n" + "\n".join(lines))

        # Fallback: if no alerts/entities/fts matched yet, inspect recent alerts
        if not sections:
            raw = self._tool_map["query_alerts_with_evidence"].invoke(
                {"property_id": request.property_id, "drone_id": request.drone_id, "limit": 5}
            )
            if "query_alerts_with_evidence" not in tools_used:
                tools_used.append("query_alerts_with_evidence")
            alerts_data = json.loads(raw)
            if alerts_data:
                lines = [
                    f"- [{a['severity'].upper()} | {a['certainty_status']}] {a['summary']} "
                    f"(frames: {', '.join(a['supporting_frame_ids'])})"
                    for a in alerts_data
                ]
                sections.append("Recent Alerts:\n" + "\n".join(lines))

        answer = (
            "\n\n".join(sections)
            if sections
            else "No matching observations or alerts were found in the indexed security database."
        )
        citations = self._citations_from_records(
            alerts=alerts_data, fts_hits=fts_data, frame_details=frame_detail
        )
        return AgentResponse(
            answer=answer,
            citations=citations,
            tools_used=tools_used,
            provider_mode="simulation",
            model_name="deterministic-analyst-v1",
        )

    def _run_gemini_analyst(self, request: AgentQueryRequest) -> AgentResponse:
        """Execute bounded LangChain tool-calling loop with independent Gemini LLM config."""
        if self._chat_model is None:
            raise ConfigurationError("Gemini chat_model was not initialized.")

        model_with_tools = self._chat_model.bind_tools(self._tools)
        scope_notes = []
        if request.property_id:
            scope_notes.append(f"property_id={request.property_id}")
        if request.drone_id:
            scope_notes.append(f"drone_id={request.drone_id}")
        if request.start_time:
            scope_notes.append(f"start_time={request.start_time.astimezone(UTC).isoformat()}")
        if request.end_time:
            scope_notes.append(f"end_time={request.end_time.astimezone(UTC).isoformat()}")

        user_msg = request.query
        if scope_notes:
            user_msg += f"\n[Scope filters: {', '.join(scope_notes)}]"

        messages: list[Any] = [
            SystemMessage(content=ANALYST_SYSTEM_INSTRUCTION),
            HumanMessage(content=user_msg),
        ]
        tools_used: list[str] = []
        collected_alerts: list[dict[str, Any]] = []
        collected_fts: list[dict[str, Any]] = []
        collected_frame: dict[str, Any] | None = None

        final_text = ""
        for _ in range(self._max_iterations):
            ai_msg = model_with_tools.invoke(messages)
            messages.append(ai_msg)
            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                final_text = str(getattr(ai_msg, "content", "") or "").strip()
                break

            for tc in tool_calls:
                t_name = tc["name"]
                t_args = tc.get("args", {})
                t_id = tc.get("id", t_name)
                tools_used.append(t_name)
                tool_fn = self._tool_map.get(t_name)
                if tool_fn is None:
                    result_str = json.dumps({"error": f"Unknown tool '{t_name}'"})
                else:
                    result_str = str(tool_fn.invoke(t_args))
                    try:
                        parsed = json.loads(result_str)
                        if t_name == "query_alerts_with_evidence" and isinstance(parsed, list):
                            collected_alerts.extend(parsed)
                        elif t_name == "search_observations_fts" and isinstance(parsed, list):
                            collected_fts.extend(parsed)
                        elif t_name == "get_frame_details" and isinstance(parsed, dict) and "frame_id" in parsed:
                            collected_frame = parsed
                    except ValueError:
                        pass
                messages.append(ToolMessage(content=result_str, tool_call_id=t_id))

        if not final_text:
            final_text = (
                "Investigation reached maximum tool iterations without a final summary; "
                "see retrieved evidence citations."
            )

        citations = self._citations_from_records(
            alerts=collected_alerts, fts_hits=collected_fts, frame_details=collected_frame
        )
        return AgentResponse(
            answer=final_text,
            citations=citations,
            tools_used=list(dict.fromkeys(tools_used)),
            provider_mode="gemini",
            model_name=self._config.model_name,
        )

    def ask(self, request: AgentQueryRequest) -> AgentResponse:
        """Answer a historical security question in configured simulation or Gemini mode."""
        if self._config.provider == "simulation" and self._chat_model is None:
            return self._run_simulation_analyst(request)
        return self._run_gemini_analyst(request)
