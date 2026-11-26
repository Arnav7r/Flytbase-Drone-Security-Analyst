"""Streamlit operator & security analyst dashboard for the Drone Security Analyst Agent."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st


def resolve_api_base_url(default: str = "") -> str:
    """Resolve the FastAPI backend URL from Streamlit secrets or environment variables."""
    secret_keys = ("DRONE_SECURITY_API_URL", "API_BASE_URL", "BACKEND_URL")
    try:
        for key in secret_keys:
            val = st.secrets.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().rstrip("/")
        backend_section = st.secrets.get("backend")
        if isinstance(backend_section, dict):
            nested_url = backend_section.get("url")
            if isinstance(nested_url, str) and nested_url.strip():
                return nested_url.strip().rstrip("/")
    except Exception:
        pass

    for key in secret_keys:
        env_val = os.environ.get(key)
        if env_val and env_val.strip():
            return env_val.strip().rstrip("/")

    return default.strip().rstrip("/")


def _api_get(base_url: str, path: str, params: dict[str, Any] | None = None) -> Any:
    resp = httpx.get(f"{base_url}{path}", params=params, timeout=45.0)
    resp.raise_for_status()
    return resp.json()


def _api_post(base_url: str, path: str, payload: dict[str, Any]) -> Any:
    resp = httpx.post(f"{base_url}{path}", json=payload, timeout=120.0)
    resp.raise_for_status()
    return resp.json()


def render_dashboard() -> None:
    """Render the multi-drone security console UI."""
    st.set_page_config(
        page_title="FlytBase Drone Security Analyst",
        page_icon="🛡️",
        layout="wide",
    )
    st.title("FlytBase Drone Security Analyst Console")

    configured_url = resolve_api_base_url()
    with st.sidebar:
        st.header("System Controls")
        base_url = st.text_input(
            "FastAPI Backend URL",
            value=configured_url,
            placeholder="https://your-service.onrender.com",
        ).strip().rstrip("/")

        if not base_url:
            st.warning("No FastAPI backend URL configured.")
            st.info(
                "Set `DRONE_SECURITY_API_URL` in Streamlit Secrets (`App Settings -> Secrets`) "
                "or environment variables, or paste your deployed Render URL above."
            )
            return

        try:
            health = _api_get(base_url, "/health")
            st.success(
                f"API Online | VLM: `{health['vlm_provider']}` (`{health['vlm_model']}`) | "
                f"Agent: `{health['agent_llm_provider']}` (`{health['agent_llm_model']}`)"
            )
        except Exception as exc:
            st.error(f"Backend unreachable at {base_url}: {exc}")
            st.info(
                "Verify `DRONE_SECURITY_API_URL` points to your running Render FastAPI service "
                "and check `/health`."
            )
            return

        scenarios = _api_get(base_url, "/scenarios")
        scenario_ids = [s["scenario_id"] for s in scenarios]
        selected_scenario = st.selectbox("Simulation Scenario", scenario_ids, index=0)
        sim_fps = st.slider("Synthetic Video FPS", min_value=2.0, max_value=10.0, value=4.0, step=1.0)
        if st.button("Run Simulated Patrol", type="primary", use_container_width=True):
            with st.spinner(f"Running scenario '{selected_scenario}'..."):
                res = _api_post(
                    base_url,
                    "/ingest/simulate",
                    {"scenario_id": selected_scenario, "fps": sim_fps},
                )
            st.success(
                f"Processed {res['frames_processed']} frames across {res['drone_ids']} "
                f"({res['alerts_count']} alert(s), {res['duration_ms']:.1f} ms)"
            )

        st.divider()
        prop_filter = st.text_input("Filter property_id (optional)", value="")
        drone_filter = st.text_input("Filter drone_id (optional)", value="")

    prop_arg = prop_filter.strip() or None
    drone_arg = drone_filter.strip() or None

    tab_frames, tab_alerts, tab_entities, tab_analyst = st.tabs(
        [
            "Frames & Telemetry",
            "Security Alerts",
            "Recurring Entities (Re-ID)",
            "FTS5 Search & Analyst Agent",
        ]
    )

    with tab_frames:
        frames = _api_get(
            base_url,
            "/frames",
            {"property_id": prop_arg, "drone_id": drone_arg, "limit": 200},
        )
        if not frames:
            st.info("No indexed frames yet. Run a simulation scenario from the sidebar.")
        else:
            frame_ids = [f["frame_id"] for f in frames]
            selected_fid = st.select_slider("Timeline Frame", options=frame_ids, value=frame_ids[0])
            details = _api_get(base_url, f"/frames/{selected_fid}")

            col_img, col_meta = st.columns([3, 2])
            with col_img:
                show_annotated = st.checkbox("Show Bounding Box Overlays", value=True)
                img_url = f"{base_url}/frames/{selected_fid}/image?annotated={'true' if show_annotated else 'false'}"
                try:
                    img_resp = httpx.get(img_url, timeout=30.0)
                    img_resp.raise_for_status()
                    st.image(img_resp.content, caption=f"{selected_fid} ({details['camera_zone']})", use_container_width=True)
                except Exception as exc:
                    st.warning(f"Image preview unavailable: {exc}")

            with col_meta:
                st.subheader("Telemetry & Quality HUD")
                st.json(
                    {
                        "property_id": details["property_id"],
                        "drone_id": details["drone_id"],
                        "timestamp": details["timestamp"],
                        "camera_zone": details["camera_zone"],
                        "in_restricted_zone": bool(details["in_restricted_zone"]),
                        "drone_state": details["drone_state"],
                        "battery_pct": details["battery_pct"],
                        "altitude_m": details["altitude_m"],
                        "blur_laplacian_var": details["blur_laplacian_var"],
                        "brightness_mean": details["brightness_mean"],
                        "is_blurry": bool(details["is_blurry"]),
                        "is_low_light": bool(details["is_low_light"]),
                    }
                )
                st.caption(details["scene_summary"])

            st.subheader("Tracked Detections in Frame")
            if details["detections"]:
                st.dataframe(details["detections"], use_container_width=True)
            else:
                st.write("No objects detected in this frame.")

    with tab_alerts:
        alerts = _api_get(
            base_url,
            "/alerts",
            {"property_id": prop_arg, "drone_id": drone_arg, "limit": 100},
        )
        if not alerts:
            st.info("No security alerts recorded for the current filter.")
        else:
            for alert in alerts:
                with st.expander(
                    f"[{alert['severity'].upper()} | {alert['certainty_status']}] "
                    f"{alert['event_type']} — {alert['location_zone']} ({alert['timestamp']})"
                ):
                    st.write(f"**Summary:** {alert['summary']}")
                    st.write(
                        f"**Rule:** `{alert['rule_id']}` ({alert['rule_name']}) | "
                        f"**Property/Drone:** `{alert['property_id']}` / `{alert['drone_id']}` | "
                        f"**Confidence:** `{alert['confidence']}`"
                    )
                    st.write(f"**Supporting Frame IDs:** `{alert['supporting_frame_ids']}`")

    with tab_entities:
        entities = _api_get(
            base_url,
            "/entities",
            {"property_id": prop_arg, "limit": 100},
        )
        if not entities:
            st.info("No recurring entities indexed yet.")
        else:
            st.dataframe(entities, use_container_width=True)

    with tab_analyst:
        col_search, col_chat = st.columns(2)
        with col_search:
            st.subheader("SQLite FTS5 Historical Search")
            fts_q = st.text_input("Search keywords (e.g., sedan, perimeter, uncertain)", value="sedan")
            cert_opt = st.selectbox("Certainty filter", ["all", "confirmed", "uncertain"])
            if st.button("Search Index"):
                hits = _api_get(
                    base_url,
                    "/search",
                    {
                        "q": fts_q,
                        "property_id": prop_arg,
                        "drone_id": drone_arg,
                        "certainty_filter": None if cert_opt == "all" else cert_opt,
                    },
                )
                st.write(f"Found {len(hits)} matching frame(s):")
                st.dataframe(hits, use_container_width=True)

        with col_chat:
            st.subheader("LangChain Security Analyst Agent")
            question = st.text_area(
                "Ask about historical observations, alerts, or recurring vehicles",
                value="Were any recurring vehicles or zone intrusions observed?",
            )
            if st.button("Ask Analyst"):
                with st.spinner("Investigating indexed evidence..."):
                    ans = _api_post(
                        base_url,
                        "/agent/ask",
                        {
                            "query": question,
                            "property_id": prop_arg,
                            "drone_id": drone_arg,
                        },
                    )
                st.markdown(ans["answer"])
                st.caption(
                    f"Provider: `{ans['provider_mode']}` | Model: `{ans['model_name']}` | "
                    f"Tools: `{ans['tools_used']}`"
                )
                if ans["citations"]:
                    with st.expander(f"Evidence Citations ({len(ans['citations'])})"):
                        st.json(ans["citations"])


if __name__ == "__main__":
    render_dashboard()
