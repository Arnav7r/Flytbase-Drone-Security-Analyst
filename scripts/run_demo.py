"""CLI demo script running a deterministic patrol scenario and querying the analyst agent."""

from __future__ import annotations

import argparse

from drone_security.agent.analyst_agent import SecurityAnalystAgent
from drone_security.config import load_settings
from drone_security.logging_utils import configure_logging
from drone_security.pipeline.runner import DroneSecurityPipeline
from drone_security.schemas.agent import AgentQueryRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a FlytBase Drone Security Analyst demo.")
    parser.add_argument(
        "--scenario",
        default="recurring_vehicle_recon",
        help="Deterministic scenario ID (default: recurring_vehicle_recon)",
    )
    parser.add_argument(
        "--question",
        default="Were any recurring vehicles or zone intrusions observed?",
        help="Historical question for the LangChain analyst agent",
    )
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(settings.log_level, "text")
    pipeline, db = DroneSecurityPipeline.from_settings(settings)
    try:
        result = pipeline.run_scenario(args.scenario, output_dir=settings.data_dir / "demo")
        print(
            f"Session {result.session_id} | property={result.property_id} | "
            f"drones={result.drone_ids} | frames={result.frames_processed} | "
            f"detections={result.detections_total} | entities={result.entities_count} | "
            f"alerts={result.alerts_count} | duration={result.duration_ms:.1f}ms"
        )
        for alert in result.alerts:
            print(
                f"  ALERT [{alert.severity.value.upper()} | {alert.certainty_status.value}] "
                f"{alert.event_type.value} ({alert.rule_id}) frames={alert.supporting_frame_ids}: "
                f"{alert.summary}"
            )

        from drone_security.storage.repository import SecurityRepository

        agent = SecurityAnalystAgent.from_settings(SecurityRepository(db), settings)
        response = agent.ask(
            AgentQueryRequest(query=args.question, property_id=result.property_id)
        )
        print("\n=== Analyst Agent Response ===")
        print(response.answer)
        print(f"\nTools used: {response.tools_used} | Citations: {len(response.citations)}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
