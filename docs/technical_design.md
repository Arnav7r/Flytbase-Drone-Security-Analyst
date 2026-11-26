# Technical Design Decisions

Every major component in the **Drone Security Analyst Agent** was selected to balance multimodal visual understanding, deterministic safety guardrails, multi-drone isolation, and complete offline testability. Below are the engineering rationales tied directly to the implemented modules.

---

## 1. Why Gemini VLM Was Selected (`gemini-3.8-flash` via `google-genai`)

- **Multimodal Scene & Attribute Reasoning:** Classical object detectors output only class IDs and boxes. Security analysts also need semantic vehicle descriptions (`sub_label`, `dominant_color`, `appearance_descriptors`), observable activity verbs (e.g., `"parked_near_gate"`, `"carrying_box"`), and scene-level summaries.
- **Native Structured Outputs:** In `src/drone_security/vision/gemini_vision_provider.py`, `GeminiVisionProvider._call_with_retry()` passes `response_mime_type="application/json"` and `response_schema=_GeminiFramePayload` to `google-genai`. Constraining generation to JSON schema eliminates brittle regex scraping and guarantees Pydantic validation (`_GeminiFramePayload.model_validate_json`).
- **Low-Latency Default Model:** `gemini-3.8-flash` (`GEMINI_VLM_MODEL`) balances multimodal accuracy with rapid turn-around and cost efficiency under configurable retry backoff (`408/429/5xx`, `GEMINI_VLM_MAX_RETRIES=3`) and explicit HTTP timeouts (`GEMINI_VLM_TIMEOUT_SEC=30.0`).
- **Stateless Boundary & Provider Independence:** The VLM is isolated behind `VisionAnalyzer` (`src/drone_security/vision/base.py`) so `SimulationVisionProvider` (`src/drone_security/vision/sim_vision_provider.py`) can swap in seamlessly with zero code changes downstream and zero API credentials required for CI or local evaluation.

---

## 2. Why OpenCV (`opencv-python-headless`) Was Selected

- **Deterministic Codec Decode & Sampling:** `VideoProcessor` (`src/drone_security/ingestion/video_processor.py`) uses `cv2.VideoCapture` to support `.mp4` (`mp4v`) and `.avi` (`MJPG`/`XVID`) inputs with configurable frame-stride, time-interval, and pixel-diff motion triggering (`cv2.absdiff`).
- **Pre-VLM Frame Quality Gating:** Before incurring VLM latency or relying on visual labels, `assess_frame_quality()` uses `cv2.Laplacian(gray, cv2.CV_64F).var()` (default threshold `< 55.0`) and `gray.mean()` brightness (`< 55.0`) to tag blurry or low-light frames deterministically.
- **Quantitative Color & Appearance Features for Re-ID:** `estimate_dominant_color()` and `compute_hsv_histogram()` (`16x8` L2-normalized Hue-Saturation histograms inside cropped bounding boxes) provide lightweight geometric/chromatic descriptors independent of VLM text phrasing.
- **Server-Side On-Demand Bounding-Box Rendering:** `GET /frames/{frame_id}/image?annotated=true` (`src/drone_security/api/routes.py`) overlays color-coded bounding boxes (`green` for `confirmed`, `orange` for `uncertain`) via `cv2.rectangle` and `cv2.putText` without storing duplicate annotated copies on disk.
- **Reproducible Synthetic Testing:** `SyntheticVideoGenerator` (`src/drone_security/simulation/video_gen.py`) renders deterministic surveillance clips with actors, zones, low-light noise, and telemetry HUDs for offline regression tests.

---

## 3. Why LangChain Was Selected (`langchain` + `langchain-google-genai`)

- **Tool-Grounded Investigative Workflow:** Security operators ask ad-hoc historical questions spanning full-text keywords, alert evidence, recurring vehicles, specific frame IDs, and fleet battery/altitude summaries. `build_analyst_tools()` (`src/drone_security/agent/tools.py`) wraps five read-only SQLite/FTS5 methods (`search_observations_fts`, `query_alerts_with_evidence`, `get_entity_history`, `get_frame_details`, `get_fleet_telemetry_summary`) using `@tool`.
- **Clean Provider Separation:** `AgentLLMConfig` (`src/drone_security/config.py`) lets the conversational analyst run on its own Gemini API key/model/temperature (`LANGCHAIN_LLM_MODEL`, `AGENT_LLM_PROVIDER`) independently of the frame VLM (`VLM_PROVIDER`).
- **Bounded Tool Loop & Deterministic Offline Parity:** `SecurityAnalystAgent._run_gemini_analyst()` (`src/drone_security/agent/analyst_agent.py`) binds tools with `bind_tools()` and enforces `max_iterations=5`, while `_run_simulation_analyst()` invokes the **same five LangChain tools** deterministically offline so tool schemas, query scopes, and `EvidenceCitation` formatting stay exercised in tests without an API key.

---

## 4. Why SQLite (WAL Mode) + FTS5 Was Selected

- **Zero-Deployment Single-File Persistence:** Suitable for local property stations, edge gateways, and automated test isolation (`tmp_path` SQLite files) with zero external DB server dependencies.
- **Concurrent Read/Write Performance (`WAL` Mode):** `SQLiteDatabase` (`src/drone_security/storage/database.py`) enables `PRAGMA journal_mode = WAL`, `PRAGMA foreign_keys = ON`, `PRAGMA synchronous = NORMAL`, and `PRAGMA busy_timeout = 5000`, allowing concurrent FastAPI dashboard reads while background ingestion writes frames.
- **Relational Integrity + Full-Text Search (`FTS5`):**
  - Relational tables (`sessions`, `frames`, `entities`, `detections`, `alerts`, `alert_evidence_frames`) enforce foreign-key cascades and composite multi-drone indexes (`idx_frames_prop_drone_ts`, `idx_alerts_prop_drone_ts`).
  - `frames_fts` (`USING fts5(..., tokenize='porter unicode61')`) indexes `camera_zone`, `scene_summary`, `detection_text`, and `alert_text` while keeping metadata (`frame_id`, `property_id`, `drone_id`, `session_id`, `timestamp`) `UNINDEXED` for fast hybrid SQL + BM25 search.
- **Single-Transaction Batching:** `SecurityRepository.save_frame_bundles_batch()` commits all frame, entity, detection, alert, and FTS5 rows atomically, lifting simulated 10-drone DB insert throughput from `959.27` to `2,072.16` frames/s in `scripts/benchmark_scalability.py`.

---

## 5. Why IoU and Centroid-Based Tracking Was Used (`ObjectTracker`)

- **VLM Frame Sampling Cadence (~0.5–1.0 Hz vs. 30 FPS):** Because VLM frames are typically sampled at 1–2s intervals (`sample_interval_sec = 2.0`), heavy Kalman velocity extrapolation or dense optical flow degrades across slow frame rates.
- **Composite Local Association:** `ObjectTracker.update()` (`src/drone_security/context/tracker.py`) combines three interpretable terms controlled by `TrackerConfig`:
  $$\text{score} = 0.45 \cdot \text{IoU} + 0.35 \cdot \text{centroid\_sim} + 0.20 \cdot \text{attr\_sim}$$
  with greedy highest-score bipartite matching above `min_match_score = 0.40`.
- **Adaptive Occlusion Tolerance & Clear Lifecycles:** Missed tracks allow `allowed_dist = max_centroid_distance * (1.0 + 0.3 * missed_frames)` across up to `max_lost_frames = 2` or `max_lost_sec = 8.0s`, separating `TENTATIVE` (single hit or uncertain sighting) from `CONFIRMED` (`hit_count >= 2` and `certainty == confirmed`) before expiring to `LOST`.
- **Per-Drone Partitioning:** Partitioning active track tables strictly by `(property_id, drone_id)` guarantees one drone's bounding-box stream can never merge into another drone's tracklet.

---

## 6. Why Multi-Signal Vehicle Re-ID Was Implemented (`VehicleAndObjectReIdentifier`)

- **Visual Ambiguity Across Views & Time Gaps:** Standard frame trackers break whenever an object leaves the field of view (`> 8.0s`) or transfers between `DRONE-01` at `MAIN_GATE` and `DRONE-02` at `LOADING_BAY`. Single cues (like color alone or pixel centroid alone) fail across camera angles or when two similar vehicles visit the same site.
- **7 Weighted Signals + Ambiguity/Evidence Gating (8 Logical Checks):** `VehicleAndObjectReIdentifier` (`src/drone_security/context/reid.py`) scopes entities strictly per `property_id` and scores candidates via:
  1. **Category / Sub-Label (`0.16`)**
  2. **Dominant Color Compatibility (`0.22`)** (`_COMPATIBLE_COLOR_GROUPS`, e.g., `blue`/`dark_blue` at `0.75`)
  3. **Appearance Descriptors & 16x8 HSV Histogram Cosine Similarity (`0.22`)** (`0.55 * text_sim + 0.45 * cos_sim`)
  4. **Bounding-Box Geometry (`0.10`)** (aspect ratio & area consistency)
  5. **Attenuated Centroid Proximity (`0.08`)** (informative within one drone; attenuated across different drones)
  6. **Temporal Plausibility (`0.10`)** (penalizes near-simultaneous distant sightings `< 1.5s` and `> 25m` apart across drones)
  7. **Telemetry Location & Travel-Speed Plausibility (`0.12`)** (`max_plausible_speed_mps = 35.0`)
  8. **Composite Confidence & Anti-Overclaiming Gate:** Requires `composite >= 0.78`, `certainty_status == CONFIRMED`, non-sparse descriptors/color, no concurrent track collision, and a margin `(best - second) >= 0.06` (`ambiguity_margin`) before issuing `ReIDStatus.CONFIRMED_MATCH`; otherwise falls back to `TENTATIVE_MATCH` (`>= 0.56`) or creates an `UNCONFIRMED_NEW` `EntityProfile` with descriptive candidate labels instead of fabricated license plates.

---

## 7. Why Deterministic Rules (`AlertEngine`) Complement VLM Reasoning

- **Auditability & Zero-Hallucination Alerting:** Security teams need predictable alert triggers (`configs/alert_rules.yaml`), deterministic `cooldown_sec` deduplication, configurable active hours (`restricted_hours`), and explicit minimum dwell thresholds (`min_dwell_sec: 8.0` for `loitering`, `6.0` for `unattended_object`). Relying on raw VLM text to trigger alerts makes thresholds unrepeatable and harder to audit.
- **Explicit Separation of Epistemic Certainty:** `classify_certainty()` (`src/drone_security/vision/base.py`) treats raw VLM scores as uncalibrated (`confidence_is_calibrated = False`) and downgrades any observation affected by blur (`is_blurry`), low light (`is_low_light`), occlusion/fog (`visibility != clear`), model uncertainty (`model_flagged_uncertain`), or low score (`< 0.65`) to `CertaintyStatus.UNCERTAIN`.
- **Safe Alert Routing:** Rules like `RULE-INTRUSION-01` and `RULE-LOITER-01` set `require_confirmed_certainty: true`, preventing dark/blurry silhouettes from raising high-severity false intrusions, while `RULE-UNCERTAIN-01` routes those sightings to low-severity `uncertain_anomaly` operator reviews. Meanwhile, `RULE-TELEMETRY-01` catches undocked low-battery (`< 20%`) or `OFFLINE_FAULT` hardware events directly from telemetry even when no visual object is present.
