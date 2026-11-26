# Drone Security Analyst Agent (FlytBase AI Engineer Assignment)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini%20API-gemini--3.8--flash-4285F4?logo=googlegemini&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Tool%20Agent-1C3C3C)
![SQLite](https://img.shields.io/badge/SQLite-WAL%20%2B%20FTS5-003B57?logo=sqlite&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-39%20Passing%20(93%25%20Cov)-0A9EDC?logo=pytest&logoColor=white)

An AI-powered security monitoring and investigative platform for docked autonomous drones guarding fixed properties. The pipeline ingests multi-drone telemetry and MP4/AVI video, extracts frames with OpenCV quality gating, abstracts visual observation behind a VLM-independent `VisionAnalyzer`, tracks objects per `(property_id, drone_id)`, re-identifies recurring vehicles across cameras/patrols without identity over-claiming, evaluates deterministic YAML security rules with mandatory frame-level evidence, indexes observations in SQLite WAL + FTS5, and exposes a grounded LangChain Security Analyst Agent via FastAPI and Streamlit.

---

## 1. Key Capabilities

- **Multi-Property & Multi-Drone Isolation:** Every telemetry sample, frame, track, entity profile, alert, and citation carries explicit `property_id`, `drone_id`, and `session_id` fields (`configs/property_zones.yaml`).
- **Telemetry & OpenCV Video Ingestion:** `TelemetryGenerator` & `TelemetryProcessor` resolve zones and active hours; `VideoProcessor` supports `.mp4`/`.avi` streams, stride/interval/motion sampling, Laplacian blur & brightness gating (`assess_frame_quality`), HSV histograms, and corrupted-frame tolerance; `TelemetrySynchronizer` aligns frames cleanly within `max_tolerance_sec`.
- **VLM-Independent Perception (`VisionAnalyzer`):**
  - `GeminiVisionProvider`: Calls `gemini-3.8-flash` via `google-genai` structured outputs (`_GeminiFramePayload`), exponential-backoff retries, and `classify_certainty()`.
  - `SimulationVisionProvider`: Zero-API-key deterministic perception over 8 scenarios and standalone images.
  - SHA-256 LRU frame caching prevents redundant inference on identical frames.
- **Per-Drone Tracking & 8-Signal Property-Scoped Vehicle Re-ID:** `ObjectTracker` (`TENTATIVE -> CONFIRMED -> LOST`) pairs with `VehicleAndObjectReIdentifier` combining category, color compatibility, descriptors + HSV cosine similarity, bbox geometry, attenuated centroids, temporal plausibility, telemetry location, and ambiguity/evidence gating (`ambiguity_margin=0.06`).
- **Deterministic Evidence-Based Alerting:** `AlertEngine` evaluates `configs/alert_rules.yaml` (`zone_intrusion`, `loitering`, `recurring_visitor`, `unattended_object`, `telemetry_anomaly`, `uncertain_anomaly`), enforcing non-empty `supporting_frame_ids` and routing low-light/blurred sightings safely to operator review.
- **SQLite WAL + FTS5 & Grounded LangChain Agent:** Full-text `frames_fts` search (`porter unicode61`) and 5 read-only `@tool` wrappers power `SecurityAnalystAgent` in Gemini tool-calling or deterministic fallback mode.
- **FastAPI Backend & Streamlit Security Console:** REST API (`src/drone_security/api/`) serving on-demand OpenCV bounding-box overlays and multi-tab interactive analysis UI (`dashboard/app.py`).

---

## 2. System Architecture & Technology Stack

```mermaid
flowchart LR
    VID["Video (.mp4/.avi)"] --> VP["VideoProcessor (OpenCV Quality & Crops)"]
    TEL["Telemetry Stream"] --> TP["TelemetryProcessor (Zone & Restriction Mapping)"]
    VP --> SYNC["TelemetrySynchronizer (Per Property + Drone)"]
    TP --> SYNC
    SYNC --> VLM["VisionAnalyzer (GeminiVisionProvider / SimulationVisionProvider)"]
    VLM --> CTX["ContextManager (Per-Drone Tracker + 8-Signal Re-ID)"]
    CTX --> ALT["AlertEngine (YAML Rules + Evidence Frame IDs)"]
    ALT --> DB[("SQLite WAL + FTS5 Index")]
    DB --> AGT["LangChain SecurityAnalystAgent (5 Read-Only Tools)"]
    DB --> API["FastAPI Backend (:8000)"]
    AGT --> API
    API --> UI["Streamlit Security Console (:8501)"]
```

| Layer | Technology |
|---|---|
| **Language & Schemas** | Python `>= 3.11` (verified on `3.14.6`), Pydantic v2, `pydantic-settings`, PyYAML |
| **Video & Computer Vision** | OpenCV (`opencv-python-headless`), NumPy, Pillow |
| **VLM & Agent Orchestration** | Google Gen AI SDK (`google-genai`), LangChain (`langchain`, `langchain-core`, `langchain-google-genai`) |
| **Database & Search** | SQLite (`WAL` mode + `foreign_keys=ON`) + SQLite FTS5 (`porter unicode61`) |
| **Backend & UI** | FastAPI, Uvicorn, Streamlit, HTTPX |
| **Testing & Tooling** | Pytest, pytest-cov, Ruff, psutil |

---

## 3. Project Documentation Index

All detailed engineering documentation—grounded strictly in the implemented modules and executed benchmarks—is available in `docs/`:

- **[System Architecture & Flowcharts](docs/architecture.md):** End-to-end architecture plus Mermaid flowcharts for video ingestion, vision analysis, tracking/Re-ID, alert generation, LangChain tool flow, and sequence handoffs.
- **[Technical Design Decisions](docs/technical_design.md):** Rationales for Gemini VLM, OpenCV, LangChain, SQLite + FTS5, IoU/centroid tracking, 8-signal Re-ID, and deterministic rule safety complementation.
- **[Automated Testing Report](docs/testing_report.md):** Complete unit, integration, multi-drone, corrupted-video, blur/low-light, security alert, API test inventory, and `93%` coverage breakdown.
- **[Evaluation & Scalability Benchmark Report](docs/evaluation_report.md):** Alert precision/recall (`1.0000` at `2.0s` / `0.8750` at `4.0s` ablation), Task 2 false-positive root-cause resolution, low-light uncertainty routing, and simulated 1/5/10 drone benchmarks.
- **[Setup & Demonstration Guide](docs/setup_and_demonstration.md):** Exact Windows setup, environment variables, Gemini API configuration, FastAPI/Streamlit/CLI commands, and dashboard walkthrough.
- **[AI Tools & Model Usage](docs/ai_tools_usage.md):** Transparent distinction between development-time AI assistance (Antigravity, Gemini models, ChatGPT) and runtime application models.
- **[Limitations & Future Work](docs/limitations_and_future_work.md):** Technical boundaries and prioritized production roadmap.
- Additional references: [Prompt Design](docs/prompt_design.md), [VLM Learning Guide](docs/learning_guide.md), and [Final Acceptance Report](docs/FINAL_PROJECT_COMPLETION_REPORT.md).

---

## 4. Dashboard Preview

![FlytBase Drone Security Analyst Dashboard](docs/screenshots/dashboard_analyst_view.png)

*Live verified Streamlit console showing FastAPI status (`API Online`), scenario execution (`recurring_vehicle_recon`), property/drone filters, annotated OpenCV frame inspection, alerts, Re-ID entities, and grounded LangChain Analyst responses with frame citations.*

---

## 5. Quick Start (Windows)

### Install & Verify Offline (Zero API Keys Required)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m pytest --cov=drone_security --cov-report=term-missing
```

### Launch Application

**One-click Windows launcher** (starts FastAPI on `:8000`, Streamlit on `:8501`, and opens your browser):

```powershell
.\start_project.bat
```

To stop both processes cleanly:

```powershell
.\stop_project.bat
```

**Or launch manually in two PowerShell terminals:**

```powershell
# Terminal 1: FastAPI Backend (OpenAPI docs at http://127.0.0.1:8000/docs)
.\.venv\Scripts\uvicorn.exe drone_security.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Security Console (UI at http://127.0.0.1:8501)
.\.venv\Scripts\streamlit.exe run dashboard/app.py --server.port 8501 --server.address 127.0.0.1
```

**CLI End-to-End Demo & Quality Checks:**

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py --scenario recurring_vehicle_recon --question "Were any recurring vehicles or zone intrusions observed?"
.\.venv\Scripts\python.exe scripts/evaluate_pipeline.py
.\.venv\Scripts\python.exe scripts/benchmark_scalability.py
.\.venv\Scripts\python.exe -m ruff check src tests scripts dashboard
.\.venv\Scripts\python.exe -m pip check
```

See [docs/setup_and_demonstration.md](docs/setup_and_demonstration.md) for optional live Gemini API configuration (`VLM_PROVIDER=gemini`, `AGENT_LLM_PROVIDER=gemini`).

---

## 6. Verification Snapshot & Known Scope Boundaries

- **Automated Tests:** `39 passed, 0 failed, 0 skipped` (`93%` coverage across `2918` statements), `ruff check` clean, `pip check` clean.
- **Scope Boundaries:** Live Gemini API calls were not executed in the current verification environment due to absent credentials (`GeminiVisionProvider` and Gemini LangChain loops were verified via schema checks and mocks). Benchmarks (`1/5/10` drones) reflect local simulated workloads rather than physical drone links or remote VLM latency. See [docs/limitations_and_future_work.md](docs/limitations_and_future_work.md).
