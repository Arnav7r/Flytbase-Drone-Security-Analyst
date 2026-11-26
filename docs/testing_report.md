# Automated Testing & Verification Report

All automated tests run cleanly in offline deterministic mode (`VLM_PROVIDER=simulation`, `AGENT_LLM_PROVIDER=simulation`) with **zero external API keys required**.

---

## 1. Latest Executed Verification Summary

Verified in `.venv` (`Python 3.14.6`, Windows) on the completed repository:

| Check | Command | Exact Result |
|---|---|---|
| **Full Test Suite + Coverage** | `.\.venv\Scripts\python.exe -m pytest --cov=drone_security --cov-report=term-missing` | **39 passed, 0 failed, 0 skipped** (`29.85s`) |
| **Total Code Coverage** | `pytest-cov` (`drone_security`) | **93%** (`2918` statements, `194` missed) |
| **Static Linting** | `.\.venv\Scripts\python.exe -m ruff check src tests scripts dashboard` | `All checks passed!` |
| **Dependency Integrity** | `.\.venv\Scripts\python.exe -m pip check` | `No broken requirements found.` |

*(Test output emitted 17 `DeprecationWarning` lines inside third-party `langsmith` `asyncio.iscoroutinefunction` on Python 3.14; all 39 assertions passed.)*

---

## 2. Module Coverage Breakdown (`pytest --cov=drone_security`)

| Package / Module | Statements | Missed | Coverage | Notes on Uncovered Lines |
|---|---:|---:|---:|---|
| `src/drone_security/config.py` | 64 | 0 | 100% | — |
| `src/drone_security/exceptions.py` | 34 | 1 | 97% | Single fallback edge branch |
| `src/drone_security/logging_utils.py` | 39 | 2 | 95% | Optional stream/handler edge lines |
| `src/drone_security/schemas/` (`7` files) | 485 | 15 | 97% | Rare defensive validator branches |
| `src/drone_security/simulation/` (`scenarios.py`, `telemetry_gen.py`, `video_gen.py`) | 280 | 4 | 99% | Minor error guard lines |
| `src/drone_security/ingestion/` (`synchronizer.py`, `telemetry_processor.py`, `video_processor.py`) | 272 | 24 | 91% | Uncommon BGR/grayscale shape & disk-write error branches |
| `src/drone_security/vision/` (`base.py`, `factory.py`, `gemini_vision_provider.py`, `prompts.py`, `sim_vision_provider.py`) | 358 | 16 | 96% | Disk-image fallback & live `genai.Client` constructor lines (`133-134`) |
| `src/drone_security/context/` (`manager.py`, `tracker.py`, `reid.py`) | 408 | 17 | 96% | Sparse/missing color fallback (`63`, `69`, `84`, `120`) |
| `src/drone_security/alerts/` (`engine.py`, `rules_loader.py`) | 166 | 16 | 90% | Disabled-rule & wrap-around `active_hours` branches (`24-28`) |
| `src/drone_security/storage/` (`database.py`, `repository.py`) | 265 | 47 | 82% | Optional query filter permutations (`start_time`/`end_time`/`session_id`) & `set_frame_image_path` |
| `src/drone_security/agent/` (`analyst_agent.py`, `tools.py`) | 225 | 36 | 84% | Live `ChatGoogleGenerativeAI` init (`93-94`) & edge filter combinations |
| `src/drone_security/pipeline/runner.py` | 117 | 4 | 97% | External `run_video_stream` helper (`207-222`, covered via direct ingestion + `process_packets` tests) |
| `src/drone_security/api/` (`main.py`, `routes.py`) | 134 | 5 | 96% | Corrupted JPEG re-encode & missing-file `404`/`500` guards |
| **Total (`42` modules incl. `__init__.py`)** | **2918** | **194** | **93%** | No artificial coverage inflation applied |

---

## 3. Test Inventory & Functional Coverage Map

### A. Unit Test Modules (`tests/unit/` — 32 tests across 6 files)

1. **`tests/unit/test_config_and_telemetry.py` (`12` tests):**
   - Verifies independent `VLMConfig` / `AgentLLMConfig` defaults without API keys, `ConfigurationError` on missing Gemini keys when `gemini` mode is enabled, and YAML zone error handling (`missing` or `duplicate property_id`).
   - Validates `RawDetection` omits persistent identity fields, `SecurityAlert` enforces non-empty `supporting_frame_ids` and `property_id`/`drone_id`, `TelemetryProcessor` local/geo mapping & restricted hours, `TelemetryGenerator` continuity, and JSON logging/exception serialization.
2. **`tests/unit/test_video_ingestion.py` (`6` tests):**
   - **Dynamic Video Formats & Reproducibility:** Verifies `SyntheticVideoGenerator` outputs deterministic MP4 & AVI streams and raises `SimulationScenarioError`/`VideoIngestionError` on invalid configs.
   - **Configurable Sampling:** Tests interval sampling (`interval_sec`), frame stride (`sample_every_n_frames`), and motion thresholds preserving frame indices, timestamps, `property_id`, `drone_id`, `session_id`, and saved JPEG snapshots.
   - **Low-Light & Blurred Frame Handling:** Tests `assess_frame_quality()` Laplacian variance & brightness detection on crisp, Gaussian-blurred, dark, and `low_light_uncertain_sighting` AVI footage, plus `extract_bbox_crop`, `estimate_dominant_color`, and normalized `(16, 8)` HSV histograms.
   - **Corrupted Video & Missing Stream Handling:** Verifies `VideoIngestionError` on missing files, unsupported extensions (`.mkv`), `0`-byte files, garbage MP4 payloads, and empty frame arrays, plus mid-stream unreadable frame handling for both `skip_corrupt_frames=True` (`skipped_corrupt_frames=1`) and `skip_corrupt_frames=False`.
   - **Multi-Drone Synchronization:** Tests `TelemetrySynchronizer` binary-search matching, `(property_id, drone_id)` isolation, and `SynchronizationError` / `SyncStatus.UNMATCHED` behavior beyond `max_tolerance_sec`.
3. **`tests/unit/test_vision_providers.py` (`7` tests):**
   - Tests `create_vision_analyzer()` factory selection, missing Gemini key enforcement, deterministic outputs across all **8 dynamic scenarios**, and standalone HSV/contour analysis fallback (`test_simulation_provider_standalone_image_fallback`).
   - Exercises mocked `GeminiVisionProvider` structured JSON parsing, `confidence_is_calibrated=False` enforcement, `classify_certainty()` downgrades, retry/exponential backoff on `429`/`503`/timeouts, malformed JSON rejection, and SHA-256 identical-frame cache hits (`cache_hits` / zero duplicate backend calls).
4. **`tests/unit/test_tracker_and_vehicle_reid.py` (`4` tests):**
   - **Lifecycle:** `TENTATIVE -> CONFIRMED -> LOST` transitions in `ObjectTracker`.
   - **Temporary Occlusion & Long Gap Re-ID:** Track retention across short missed frames and `CONFIRMED_MATCH` after `> 8.0s` departure/re-entry.
   - **Cross-Drone Re-ID & Cross-Property Isolation:** Consolidates `DRONE-01` -> `DRONE-02` sightings on `PROP-ALPHA` while keeping an identical vehicle on `PROP-BETA` completely isolated.
   - **Anti-Overclaiming Guardrail:** Ensures visually similar vehicles within `ambiguity_margin` and `UNCERTAIN` sightings return `TENTATIVE_MATCH` or `UNCONFIRMED_NEW` rather than false `CONFIRMED_MATCH`.
5. **`tests/unit/test_alert_engine.py` (`2` tests):**
   - **Rules Loader & Emergency / Security Alert Scenarios:** Tests `RulesLoader` YAML validation, `zone_intrusion`, `loitering`, `recurring_visitor`, `unattended_object` (package dwelling `>= 6.0s`), `telemetry_anomaly` (undocked battery `< 20%` and `OFFLINE_FAULT`), `uncertain_anomaly`, cooldown deduplication, and `supporting_frame_ids` linkage.
6. **`tests/unit/test_storage_fts5.py` (`1` test):**
   - Verifies SQLite WAL persistence, relational `alert_evidence_frames` joins, property/drone/zone/certainty filtering, and `frames_fts` (`porter unicode61`) keyword queries across multiple properties and drones.

### B. Integration & Regression Suites (`tests/integration/` — 7 tests across 4 files)

1. **`tests/integration/test_pipeline_e2e.py` (`2` tests):**
   - End-to-end ingestion, vision, tracking, Re-ID, alerting, and SQLite FTS5 indexing across single-drone (`normal_delivery`, `night_perimeter_intrusion`, `recurring_vehicle_recon`, `low_light_uncertain_sighting`) and 2-drone (`multi_drone_property_patrol`) workflows.
2. **`tests/integration/test_multi_drone_scalability.py` (`1` test):**
   - Executes `run_simulated_fleet_workload()` for `1`, `5`, and `10` simultaneous simulated drones (`12` sampled frames/drone, `batched` SQLite writes), verifying telemetry completeness, FTS5 hit retrieval, and non-empty `supporting_frame_ids` across all alerts.
3. **`tests/integration/test_langchain_agent.py` (`2` tests):**
   - Tests `SecurityAnalystAgent` in both deterministic simulation mode (FTS5 queries, alert queries, vehicle/entity lookups, negative findings, frame citations) and Gemini tool-calling loop with a mocked `ChatGoogleGenerativeAI` bound model executing `tool_calls`.
4. **`tests/integration/test_fastapi_endpoints.py` (`2` tests):**
   - Uses FastAPI `TestClient` across `/health`, `/scenarios`, `POST /ingest/simulate` (and `404` for unknown scenario), `/sessions`, `/frames`, `/frames/{id}`, `/frames/{id}/image`, `/frames/{id}/image?annotated=true`, `/alerts`, `/entities`, `/search`, `/telemetry/summary`, and `POST /agent/ask`, plus clean import verification of `dashboard/app.py`.

---

## 4. Regression Testing Scope & Live API Caveat

- **Regression Guarantee:** Re-running the full 39-test suite after every phase edit (including after the Task 2 `SimulationVisionProvider` multi-drone fix and documentation updates) confirms backward compatibility across all 8 phases.
- **Mocked vs. Live Gemini Endpoints:** Because no `GEMINI_API_KEY` is configured in this repository environment, `GeminiVisionProvider` and LangChain Gemini tool-calling loops were verified using mocked SDK/LLM clients rather than live remote HTTP requests.
