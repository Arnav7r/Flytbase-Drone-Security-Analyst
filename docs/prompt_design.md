# Prompt Design & Guardrails

## 1. Vision Language Model Prompt (`src/drone_security/vision/prompts.py`)

`VLM_SYSTEM_INSTRUCTION` scopes Gemini purely as a stateless per-frame visual observer:
- **No Persistent Identity Invention:** Explicitly prohibits labels like `"Person A"`, `"Track 1"`, names, or guessing unreadable license plates; `RawDetection` and `_GeminiFramePayload` omit `track_id` and `entity_id` at the schema level.
- **No Alert Verdicts:** Prohibits declaring security intrusions or incidents; alert decisions belong exclusively to `AlertEngine`.
- **Structured JSON Enforcement:** `GeminiVisionProvider` passes `response_mime_type="application/json"` and `response_schema=_GeminiFramePayload` via `google-genai`, then validates every field through Pydantic and `classify_certainty()`.
- **Uncalibrated Score Handling:** Model scores (`visual_score`) are explicitly tagged `confidence_is_calibrated=False` and overridden to `CertaintyStatus.UNCERTAIN` whenever frame blur, low light, occlusion, or sub-threshold scores occur.

## 2. LangChain Analyst Agent Prompt (`src/drone_security/agent/analyst_agent.py`)

`ANALYST_SYSTEM_INSTRUCTION` constrains `SecurityAnalystAgent` to strictly read-only evidence synthesis:
- **Tool-Grounded Claims Only:** All dates, `frame_id`s, `drone_id`s, zones, and entities must come from `search_observations_fts`, `query_alerts_with_evidence`, `get_entity_history`, `get_frame_details`, or `get_fleet_telemetry_summary`.
- **Certainty & Re-ID Transparency:** Requires distinguishing `confirmed` vs. `uncertain` observations and `confirmed_match` vs. `tentative_match` vehicle matches.
- **No-Evidence Handling:** Explicitly instructs returning a negative finding when database tools yield empty results rather than guessing.
