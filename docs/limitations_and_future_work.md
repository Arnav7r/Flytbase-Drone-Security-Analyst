# System Limitations & Future Work

This document outlines the current architectural and operational boundaries observed in the codebase, along with concrete next engineering steps for production deployment.

---

## 1. Current Engineering Limitations

1. **Unverified Live Remote Gemini API Path in Current Test Environment:**
   - `GeminiVisionProvider` (`src/drone_security/vision/gemini_vision_provider.py`) and Gemini tool-calling in `SecurityAnalystAgent` (`src/drone_security/agent/analyst_agent.py`) strictly adhere to `google-genai` and `langchain-google-genai` schemas and pass mocked integration tests, but live network calls against `gemini-3.8-flash` have not been executed in this repository environment because no API credentials were configured.
2. **Synthetic Simulation Scenarios vs. Physical Aerial Data:**
   - Offline benchmarks (`scripts/evaluate_pipeline.py`, `scripts/benchmark_scalability.py`) evaluate deterministic 2D OpenCV rendered footage and `SimulationVisionProvider`. Real aerial drone footage introduces motion blur from gimbal vibration, compression artifacts, perspective foreshortening, glare, and live API latency variance that simulated metrics do not measure.
3. **Axis-Aligned Property Zones & Tangent-Plane Geo Approximation:**
   - `ZoneBounds` (`src/drone_security/schemas/telemetry.py`) models each property zone in `configs/property_zones.yaml` as an axis-aligned rectangle (`min_x`, `max_x`, `min_y`, `max_y`), and `TelemetryProcessor.local_to_geo` uses a flat-earth local tangent-plane approximation around `dock_origin`. Irregular polygonal perimeters require future polygon geometry checks.
4. **Sequential Frame Decoding & Synchronous Pipeline Execution:**
   - `VideoProcessor.extract_frames()` (`src/drone_security/ingestion/video_processor.py`) iterates sequentially from frame `0` to `total_frames` for frame-index accuracy across `.mp4` and `.avi` codecs rather than hardware-accelerated random seeking.
   - `POST /ingest/simulate` (`src/drone_security/api/routes.py`) executes synchronously inside FastAPI's request lifecycle (`DroneSecurityPipeline.run_scenario`), which is fast for short simulated clips (~`14–32 ms` in simulation) but would block request threads under multi-minute live Gemini VLM runs.
5. **Single-Process Memory State & Heuristic Visual Embeddings:**
   - `VisionAnalyzer`'s SHA-256 LRU frame cache (`cache_max_size=256`), `ObjectTracker._active_tracks`, and `VehicleAndObjectReIdentifier._entities_by_property` are held in-process; restarting the API process reloads historical records from SQLite (`SecurityRepository`) rather than warm active track states.
   - Standalone image analysis (`SimulationVisionProvider._analyze_standalone_image`) and OpenCV Re-ID rely on `16x8` HSV histograms and discretized color buckets (`estimate_dominant_color`), which are sensitive to severe tungsten/sodium night lighting shifts compared to learned vision embeddings.
6. **Single-Writer SQLite Concurrency Envelope:**
   - `SQLiteDatabase` uses WAL mode (`busy_timeout=5000`), which handles concurrent dashboard reads + batched writes comfortably up to 10+ simulated drones, but high-frequency distributed multi-site deployments would eventually outgrow a single-node SQLite file.

---

## 2. Prioritized Future Work

| Priority | Improvement | Target Modules | Engineering Benefit |
|---|---|---|---|
| **P0** | **Live Gemini Smoke Evaluation (`@pytest.mark.live_api`)** | `tests/integration/`, `vision/gemini_vision_provider.py` | Validate real prompt calibration, false-positive rate, and p95 API latency on held-out aerial security clips once credentials are available. |
| **P1** | **Async Ingestion Queue & Streaming Progress** | `pipeline/runner.py`, `api/routes.py`, `dashboard/app.py` | Offload long video/VLM runs to background workers (`asyncio` queue / task worker) and stream live alerts to Streamlit via SSE/WebSockets. |
| **P1** | **Polygon Geofences & Timezone-Aware Zone Hours** | `schemas/telemetry.py`, `ingestion/telemetry_processor.py`, `alerts/engine.py` | Replace `ZoneBounds` rectangles with Shapely/ray-cast polygons and configure IANA property timezones (`zoneinfo`) instead of UTC hour checks (`_rule_active_at`). |
| **P2** | **Appearance-Invariant Embeddings for Vehicle Re-ID** | `context/reid.py`, `ingestion/video_processor.py` | Augment OpenCV `16x8` HSV histograms with lightweight frozen vision embeddings (e.g., SigLIP/MobileCLIP crop vectors) to handle extreme day-to-night lighting shifts across docked cameras. |
| **P2** | **PostgreSQL + pgvector Optional Storage Backend** | `storage/database.py`, `storage/repository.py` | Introduce a repository protocol supporting PostgreSQL/pgvector for multi-node horizontal API scaling while preserving SQLite WAL for edge single-site installs. |
| **P3** | **RTSP / Live Telemetry Adapter** | `ingestion/video_processor.py`, `ingestion/telemetry_processor.py` | Connect live FlytBase/MAVLink telemetry streams and RTSP camera feeds directly into `TelemetrySynchronizer`. |
