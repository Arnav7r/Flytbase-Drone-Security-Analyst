# System Architecture: Drone Security Analyst Agent

## 1. Architectural Overview

The **Drone Security Analyst Agent** is built as a strictly layered, modular security pipeline for docked autonomous drones monitoring fixed properties. Every stage communicates via typed Pydantic domain schemas (`src/drone_security/schemas/`), ensuring clean separation between ingestion, perception, tracking/Re-ID, alerting, persistence, and conversational investigation.

## 2. Core Design Decisions

### 2.1 VLM-Independent Perception (`VisionAnalyzer`)
- Downstream components (`pipeline`, `context`, `storage`, `api`) never import `google-genai`.
- `VisionAnalyzer` (`src/drone_security/vision/base.py`) defines a common interface implemented by:
  - `GeminiVisionProvider` (`gemini_vision_provider.py`): Calls `gemini-3.8-flash` (configurable via `GEMINI_VLM_MODEL`) using structured JSON outputs (`response_schema`), exponential backoff retries, and timeouts.
  - `SimulationVisionProvider` (`sim_vision_provider.py`): Provides zero-API-key deterministic perception backed by synthetic scenario manifests or OpenCV BGR color/contour inspection.
- SHA-256 content hashing (`compute_frame_digest`) avoids redundant VLM calls on identical frame buffers while re-binding current `frame_id`, `timestamp`, and `supporting_frame_ids`.

### 2.2 Identity Separation & Multi-Signal Vehicle Re-ID
- `RawDetection` intentionally omits `track_id` and `entity_id` fields so no VLM can invent persistent identities.
- Short-term tracking (`ObjectTracker` in `src/drone_security/context/tracker.py`) is partitioned per `(property_id, drone_id)` using IoU, normalized centroid distance, and attribute similarity with explicit `TENTATIVE -> CONFIRMED -> LOST` lifecycle states.
- Recurring vehicle/object Re-ID (`VehicleAndObjectReIdentifier` in `src/drone_security/context/reid.py`) is partitioned strictly per `property_id` (preventing cross-property contamination) and combines 8 explicit signals:
  1. Object category (`category` / `sub_label`)
  2. Dominant colour (`dominant_color` + HSV color compatibility)
  3. Appearance descriptors (text descriptors + OpenCV HSV histogram cosine similarity)
  4. Bounding box geometry (aspect ratio & area)
  5. Centroid proximity (attenuated across distinct drones)
  6. Temporal plausibility (travel time & simultaneous-sighting sanity)
  7. Telemetry location (`property_id`, `drone_id`, `camera_zone`, local `(x_m, y_m)`)
  8. Composite similarity confidence (`reid_confidence` + `ReIDSignalBreakdown`)
- **Anti-Overclaiming Guardrail:** When visual certainty is `uncertain`, visual attributes are sparse, or two similar entities tie within `ambiguity_margin`, the system assigns `ReIDStatus.TENTATIVE_MATCH` rather than `CONFIRMED_MATCH` and never fabricates license plates or exact vehicle identity.

### 2.3 Epistemic Certainty & Evidence-Based Alerting
- `classify_certainty()` (`src/drone_security/vision/base.py`) gates every detection into `confirmed` vs. `uncertain` using VLM confidence, visibility flags, and Phase 2 OpenCV quality metrics (`is_blurry`, `is_low_light`).
- `AlertEngine` (`src/drone_security/alerts/engine.py`) evaluates declarative YAML rules (`configs/alert_rules.yaml`) deterministically with cooldown deduplication.
- `SecurityAlert` requires `event_type`, `severity`, `timestamp`, `property_id`, `drone_id`, `location_zone`, `confidence`, `certainty_status`, non-empty `supporting_frame_ids`, and `rule_id`.

### 2.4 Multi-Drone SQLite + FTS5 Indexing
- `SQLiteDatabase` (`src/drone_security/storage/database.py`) uses WAL mode, foreign keys, relational evidence joins (`alert_evidence_frames`), and an FTS5 virtual table (`frames_fts` with `porter unicode61` tokenization) indexing scene summaries, object attributes, and alerts.

### 2.5 Independent VLM & LangChain LLM Configuration
- `VLMConfig` (`VLM_PROVIDER`, `GEMINI_VLM_MODEL`, `GEMINI_VLM_API_KEY`) and `AgentLLMConfig` (`AGENT_LLM_PROVIDER`, `LANGCHAIN_LLM_MODEL`, `LANGCHAIN_GEMINI_API_KEY`) are configured independently in `src/drone_security/config.py`.
- `SecurityAnalystAgent` (`src/drone_security/agent/analyst_agent.py`) exposes 5 read-only LangChain `@tool` functions over SQLite/FTS5 and cites exact `frame_id`, `timestamp`, and `certainty_status`.
