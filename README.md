# Drone Security Analyst Agent (FlytBase AI Engineer Assignment)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini%20API-gemini--3.8--flash-4285F4?logo=googlegemini&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Tool%20Agent-1C3C3C)
![SQLite](https://img.shields.io/badge/SQLite-WAL%20%2B%20FTS5-003B57?logo=sqlite&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-39%20Passing%20(93%25%20Cov)-0A9EDC?logo=pytest&logoColor=white)

An AI-powered security monitoring system for docked autonomous drones guarding fixed properties. The system processes drone telemetry and surveillance video, extracts structured visual observations through a VLM-independent `VisionAnalyzer` abstraction, maintains cross-frame context and multi-signal vehicle re-identification, evaluates configurable security rules with frame-level evidence, indexes every observation in SQLite + FTS5, and provides a grounded LangChain Security Analyst Agent via FastAPI and Streamlit.

---

## 1. Features

- **Multi-Property & Multi-Drone Data Model:** Every telemetry sample, frame, detection, entity profile, alert, and citation carries `property_id` and `drone_id`.
- **Simulated Telemetry & Property-Zone Mapping:** Generates physically consistent docked/patrol/loitering/returning telemetry (`TelemetryGenerator`) and resolves restricted zones and active hours (`TelemetryProcessor`).
- **OpenCV Video Ingestion & Quality Assessment:** Decodes `.mp4` and `.avi` footage (`VideoProcessor`), extracts frames by interval/stride/motion, computes Laplacian blur and brightness metrics, extracts bounding-box crops and HSV features, and handles corrupted/missing streams gracefully.
- **Timestamp Telemetry Synchronization:** Binary-search alignment (`TelemetrySynchronizer`) partitioned strictly by `(property_id, drone_id)`.
- **VLM-Independent Perception (`VisionAnalyzer`):**
  - `GeminiVisionProvider`: Uses `google-genai` structured JSON outputs (`gemini-3.8-flash` default) with exponential-backoff retries, timeouts, and SHA-256 identical-frame caching.
  - `SimulationVisionProvider`: Zero-API-key deterministic perception over synthetic scenarios and standalone images.
- **Cross-Frame Tracking & 8-Signal Vehicle Re-ID:** Per-drone `ObjectTracker` (`TENTATIVE -> CONFIRMED -> LOST`) paired with property-isolated `VehicleAndObjectReIdentifier` combining category, dominant colour, appearance descriptors + HSV histograms, bounding box geometry, centroid proximity, temporal plausibility, telemetry location, and composite similarity confidence (without claiming exact vehicle identity when visually ambiguous).
- **Certainty Separation & Evidence-Based Alerts:** `classify_certainty()` separates `confirmed` detections from `uncertain` visual descriptions; `AlertEngine` evaluates YAML rules (`configs/alert_rules.yaml`) and mandates non-empty `supporting_frame_ids`, `rule_id`, `location_zone`, `confidence`, and `certainty_status`.
- **SQLite WAL + FTS5 Historical Indexing & LangChain Agent:** Full-text search (`frames_fts`) and 5 read-only LangChain retrieval tools powering `SecurityAnalystAgent` (with independent Gemini LLM config and offline deterministic fallback).
- **Interactive FastAPI + Streamlit Console:** REST API (`src/drone_security/api/`) and multi-tab dashboard (`dashboard/app.py`).

---

## 2. Architecture & Technology Stack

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
| **Language & Validation** | Python `>= 3.11` (verified on `3.14.6`), Pydantic v2, `pydantic-settings`, PyYAML |
| **Video & Computer Vision** | OpenCV (`opencv-python-headless`), NumPy, Pillow |
| **VLM & Agent Orchestration** | Google Gen AI SDK (`google-genai`), LangChain (`langchain`, `langchain-core`, `langchain-google-genai`) |
| **Database & Search** | SQLite (WAL mode) + SQLite FTS5 (`porter unicode61`) |
| **Backend & UI** | FastAPI, Uvicorn, Streamlit, HTTPX |
| **Testing & Quality** | Pytest, pytest-cov, Ruff, psutil |

Further details: [docs/architecture.md](docs/architecture.md), [docs/prompt_design.md](docs/prompt_design.md), [docs/learning_guide.md](docs/learning_guide.md), [docs/evaluation_report.md](docs/evaluation_report.md), [docs/FINAL_PROJECT_COMPLETION_REPORT.md](docs/FINAL_PROJECT_COMPLETION_REPORT.md).

---

## 3. Screenshots

### Streamlit Operator Console & Grounded LangChain Analyst

![FlytBase Drone Security Analyst Dashboard](docs/screenshots/dashboard_analyst_view.png)

*Live verified Streamlit console showing FastAPI connectivity, scenario runner (`recurring_vehicle_recon`), property/drone filters, grounded LangChain Analyst output, tool invocations, and expandable frame-level evidence citations.*

---

## 4. Prerequisites

- **OS:** Windows 10/11 (PowerShell)
- **Python:** `3.11+` (tested on Python `3.14.6`)
- **API Key (Optional):** Only required if switching from `simulation` mode to live `gemini` mode. Offline simulation and the entire automated test suite require **zero API keys**.

---

## 5. Windows Installation Instructions

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install runtime, dashboard, test dependencies, and editable package (-e .)
python -m pip install -r requirements.txt
```

---

## 6. Environment Configuration

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Key environment variables in `.env.example`:
- **Storage & Defaults:** `DATA_DIR=./data`, `SQLITE_DB_PATH=./data/drone_security.db`, `FRAMES_DIR=./data/frames`, `DEFAULT_PROPERTY_ID=PROP-ALPHA`, `DEFAULT_DRONE_ID=DRONE-01`
- **Independent Vision VLM Config:** `VLM_PROVIDER=simulation` (`simulation` | `gemini`), `GEMINI_VLM_MODEL=gemini-3.8-flash`, `GEMINI_VLM_TEMPERATURE=0.1`, `GEMINI_VLM_MAX_RETRIES=3`, `VLM_CERTAINTY_THRESHOLD=0.65`
- **Independent LangChain Analyst Config:** `AGENT_LLM_PROVIDER=simulation` (`simulation` | `gemini`), `LANGCHAIN_LLM_MODEL=gemini-3.8-flash`, `LANGCHAIN_LLM_TEMPERATURE=0.2`

---

## 7. Gemini API Configuration (Optional Live Mode)

Vision perception and the LangChain analyst LLM can be enabled independently:

```env
# Vision VLM using Gemini
VLM_PROVIDER=gemini
GEMINI_VLM_MODEL=gemini-3.8-flash
GEMINI_VLM_API_KEY=your_gemini_vlm_key_here

# LangChain Analyst LLM using Gemini
AGENT_LLM_PROVIDER=gemini
LANGCHAIN_LLM_MODEL=gemini-3.8-flash
LANGCHAIN_GEMINI_API_KEY=your_langchain_gemini_key_here

# Or set a single shared fallback key if provider-specific keys are empty:
GEMINI_API_KEY=your_shared_gemini_key_here
```

Never commit `.env` or API keys to version control (`.env` is excluded in `.gitignore`).

---

## 8. Database Setup

No manual database migrations are needed. On startup (via FastAPI lifespan, `DroneSecurityPipeline.from_settings()`, or `SQLiteDatabase(db_path)`), the application automatically:
1. Creates parent directories (`DATA_DIR`, `FRAMES_DIR`).
2. Opens SQLite in `WAL` mode with `foreign_keys = ON`.
3. Creates relational tables (`sessions`, `frames`, `entities`, `detections`, `alerts`, `alert_evidence_frames`) and the `frames_fts` (`FTS5`) virtual index.

---

## 9. Application Startup Commands (Windows)

### One-Click Startup & Shutdown Scripts (Recommended)

Launch both the FastAPI backend (`8000`) and Streamlit dashboard (`8501`), verify dependencies, prevent duplicate launches, and open your browser automatically:

```powershell
.\start_project.bat
```

- Pass `--no-browser` (`.\start_project.bat --no-browser`) to start services without opening a browser tab.
- Stop both background processes cleanly:

```powershell
.\stop_project.bat
```

### Manual Launch — FastAPI Backend (Terminal 1)

```powershell
.\.venv\Scripts\uvicorn.exe drone_security.api.main:app --host 127.0.0.1 --port 8000
```

OpenAPI interactive docs: `http://127.0.0.1:8000/docs`

### Manual Launch — Streamlit Dashboard (Terminal 2)

```powershell
.\.venv\Scripts\streamlit.exe run dashboard/app.py --server.port 8501 --server.address 127.0.0.1
```

Dashboard URL: `http://127.0.0.1:8501`

---

## 10. Demonstration Instructions

### Option A: Interactive Dashboard Walkthrough
1. Start FastAPI and Streamlit using the commands above and open `http://127.0.0.1:8501`.
2. Verify the green **API Online** badge in the sidebar.
3. Select `recurring_vehicle_recon` (or `multi_drone_property_patrol`) and click **Run Simulated Patrol**.
4. Scrub the **Timeline Frame** slider on the **Frames & Telemetry** tab to inspect bounding-box overlays, telemetry HUD, and quality metrics, and test the sidebar `property_id` / `drone_id` filters.
5. Inspect evidence frame IDs and triggering rules in **Security Alerts**, recurring entities in **Recurring Entities (Re-ID)**, and run keyword queries or natural-language questions in **FTS5 Search & Analyst Agent**.

### Option B: CLI End-to-End Demo

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py --scenario recurring_vehicle_recon --question "Were any recurring vehicles or zone intrusions observed?"
```

### Option C: Automated Tests, Linting & Benchmarks

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=drone_security --cov-report=term-missing
.\.venv\Scripts\python.exe -m ruff check src tests scripts dashboard
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/evaluate_pipeline.py
.\.venv\Scripts\python.exe scripts/benchmark_scalability.py
```

---

## 11. Known Limitations

- **Live Gemini API Credentials Not Present in Current Verification Environment:** `GeminiVisionProvider` and LangChain Gemini tool-calling are verified against official `google-genai` / `langchain-google-genai` schemas and mocked clients; live remote Gemini API inference was not executed here because no API key is configured.
- **Synthetic 2D Imagery & Simulated Benchmarks:** Synthetic scenarios use deterministic 2D OpenCV rendering, and the 1/5/10-drone scalability benchmark measures local in-process simulation + SQLite WAL throughput rather than physical drone hardware or remote VLM network latency.
- **Axis-Aligned Property Zones & Flat-Earth Projection:** `ZoneBounds` uses axis-aligned local rectangles and tangent-plane geo projection suitable for property-scale patrols.
- **Sequential Video Decode:** `VideoProcessor` reads frames sequentially for exact frame-index determinism across MP4/AVI codecs.
