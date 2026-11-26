"""Integration tests for the LangChain historical SecurityAnalystAgent."""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage

from drone_security.agent import SecurityAnalystAgent
from drone_security.config import AgentLLMConfig, AppSettings, VLMConfig
from drone_security.pipeline import DroneSecurityPipeline
from drone_security.schemas.agent import AgentQueryRequest
from drone_security.schemas.vision import CertaintyStatus
from drone_security.storage import SecurityRepository


def test_analyst_agent_offline_simulation_queries_and_citations(
    project_root: Path, tmp_path: Path
) -> None:
    """Simulation analyst answers intrusion, vehicle, uncertain, telemetry, and empty queries accurately."""
    settings = AppSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_db_path=tmp_path / "data" / "agent_test.db",
        frames_dir=tmp_path / "data" / "frames",
        property_zones_config=project_root / "configs" / "property_zones.yaml",
        alert_rules_config=project_root / "configs" / "alert_rules.yaml",
        vlm=VLMConfig(_env_file=None, provider="simulation"),
        agent_llm=AgentLLMConfig(_env_file=None, provider="simulation"),
    )
    pipeline, db = DroneSecurityPipeline.from_settings(settings)
    repo = SecurityRepository(db)
    try:
        pipeline.run_scenario("recurring_vehicle_recon", output_dir=tmp_path / "out", fps=4.0)
        pipeline.run_scenario("low_light_uncertain_sighting", output_dir=tmp_path / "out", fps=4.0)

        agent = SecurityAnalystAgent.from_settings(repo, settings)

        # 1. Recurring vehicle + alerts query
        res_veh = agent.ask(
            AgentQueryRequest(
                query="Were any recurring sedan vehicles or intrusion alerts observed?",
                property_id="PROP-ALPHA",
            )
        )
        assert res_veh.provider_mode == "simulation"
        assert "query_alerts_with_evidence" in res_veh.tools_used
        assert "get_entity_history" in res_veh.tools_used
        assert len(res_veh.citations) > 0
        assert "dark_blue" in res_veh.answer.lower() or "sedan" in res_veh.answer.lower()

        # 2. Uncertain sightings query
        res_unc = agent.ask(
            AgentQueryRequest(
                query="Show uncertain silhouette anomalies observed near the loading bay.",
                property_id="PROP-ALPHA",
            )
        )
        assert any(c.certainty_status == CertaintyStatus.UNCERTAIN for c in res_unc.citations)

        # 3. Fleet telemetry summary query
        res_tel = agent.ask(
            AgentQueryRequest(
                query="Summarize drone battery and telemetry activity.",
                property_id="PROP-ALPHA",
            )
        )
        assert "get_fleet_telemetry_summary" in res_tel.tools_used
        assert "DRONE-01" in res_tel.answer

        # 4. Out-of-scope / nonexistent subject never fabricates facts
        res_none = agent.ask(
            AgentQueryRequest(
                query="Search for purple_helicopter sightings.",
                property_id="PROP-BETA",
            )
        )
        assert "no matching observations" in res_none.answer.lower()
        assert res_none.citations == []
    finally:
        db.close()


def test_analyst_agent_gemini_tool_calling_loop_with_mock_model(
    project_root: Path, tmp_path: Path
) -> None:
    """Gemini LangChain mode binds tools, executes tool calls, and returns grounded citations."""
    settings = AppSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_db_path=tmp_path / "data" / "agent_gem.db",
        frames_dir=tmp_path / "data" / "frames",
        property_zones_config=project_root / "configs" / "property_zones.yaml",
        alert_rules_config=project_root / "configs" / "alert_rules.yaml",
        vlm=VLMConfig(_env_file=None, provider="simulation"),
        agent_llm=AgentLLMConfig(
            _env_file=None, provider="gemini", model_name="gemini-3.8-flash"
        ),
    )
    pipeline, db = DroneSecurityPipeline.from_settings(settings)
    repo = SecurityRepository(db)
    try:
        pipeline.run_scenario("night_perimeter_intrusion", output_dir=tmp_path / "out", fps=4.0)

        class FakeBoundModel:
            def __init__(self) -> None:
                self.calls = 0

            def invoke(self, messages: list[object]) -> AIMessage:
                self.calls += 1
                if self.calls == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "query_alerts_with_evidence",
                                "args": {"property_id": "PROP-ALPHA"},
                                "id": "call-1",
                                "type": "tool_call",
                            }
                        ],
                    )
                return AIMessage(
                    content="Confirmed person intrusion occurred in PERIMETER_FENCE per tool evidence."
                )

        class FakeChatModel:
            def __init__(self) -> None:
                self.bound_tools: list[object] = []

            def bind_tools(self, tools: list[object]) -> FakeBoundModel:
                self.bound_tools = list(tools)
                return FakeBoundModel()

        fake_llm = FakeChatModel()
        agent = SecurityAnalystAgent.from_settings(repo, settings, chat_model=fake_llm)
        response = agent.ask(
            AgentQueryRequest(
                query="What confirmed intrusions happened at PROP-ALPHA?",
                property_id="PROP-ALPHA",
            )
        )
        assert len(fake_llm.bound_tools) == 5
        assert response.provider_mode == "gemini"
        assert response.model_name == "gemini-3.8-flash"
        assert response.tools_used == ["query_alerts_with_evidence"]
        assert len(response.citations) > 0
        assert "PERIMETER_FENCE" in response.answer
    finally:
        db.close()
