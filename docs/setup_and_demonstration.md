# Windows Setup, Configuration & Demonstration Guide

This guide provides the exact verified commands to install, configure, test, and demonstrate the **Drone Security Analyst Agent** on Windows (`PowerShell` or `cmd.exe`).

---

## 1. Prerequisites

- **Operating System:** Windows 10 / 11
- **Python:** `>= 3.11` (verified on Python `3.14.6`)
- **API Keys:** Optional. Default offline `simulation` mode executes the entire pipeline, FastAPI backend, Streamlit console, CLI demo, and all 39 automated tests with **zero API keys**.

---

## 2. Virtual Environment & Dependency Installation

From the repository root in **Windows PowerShell**:

```powershell
# 1. Create a local virtual environment
python -m venv .venv

# 2. Activate the virtual environment (or invoke .\.venv\Scripts\python.exe directly)
.\.venv\Scripts\Activate.ps1

# 3. Install runtime, dashboard, test, and editable package (-e .) dependencies
python -m pip install -r requirements.txt

# 4. Verify dependency compatibility
.\.venv\Scripts\python.exe -m pip check
```

Primary packages declared in `pyproject.toml` and `requirements.txt`:
- **Core & Validation:** `pydantic>=2.7.0`, `pydantic-settings>=2.2.0`, `python-dotenv>=1.0.0`, `pyyaml>=6.0.1`
- **Computer Vision:** `opencv-python-headless>=4.10.0`, `numpy>=1.26.0`, `pillow>=10.3.0`
- **AI / VLM / LangChain:** `google-genai>=1.0.0`, `langchain>=0.3.0`, `langchain-core>=0.3.0`, `langchain-google-genai>=2.1.0`
- **API & UI:** `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `streamlit>=1.38.0`, `python-multipart>=0.0.9`
- **Dev & Test:** `pytest>=8.0.0`, `pytest-cov>=5.0.0`, `httpx>=0.27.0`, `psutil>=6.0.0`, `ruff>=0.4.0`

---

## 3. Environment Variables Configuration

Copy `.env.example` to `.env` (already excluded by `.gitignore`):

```powershell
Copy-Item .env.example .env
```

### Offline Simulation Mode (Default)

No edits are required to run offline:

```env
APP_ENV=development
LOG_LEVEL=INFO
LOG_FORMAT=json
DATA_DIR=./data
SQLITE_DB_PATH=./data/drone_security.db
FRAMES_DIR=./data/frames

DEFAULT_PROPERTY_ID=PROP-ALPHA
DEFAULT_DRONE_ID=DRONE-01
PROPERTY_ZONES_CONFIG=./configs/property_zones.yaml
ALERT_RULES_CONFIG=./configs/alert_rules.yaml

VLM_PROVIDER=simulation
AGENT_LLM_PROVIDER=simulation
```

### Optional Live Gemini Configuration

Vision perception (`VLMConfig`) and the LangChain historical analyst (`AgentLLMConfig`) are configured independently in `src/drone_security/config.py`:

```env
# 1. Live Vision VLM (frame observation)
VLM_PROVIDER=gemini
GEMINI_VLM_MODEL=gemini-3.8-flash
GEMINI_VLM_API_KEY=your_gemini_vlm_key_here
GEMINI_VLM_TEMPERATURE=0.1
GEMINI_VLM_MAX_OUTPUT_TOKENS=2048
GEMINI_VLM_TIMEOUT_SEC=30.0
GEMINI_VLM_MAX_RETRIES=3
VLM_CERTAINTY_THRESHOLD=0.65
VLM_ENABLE_FRAME_CACHE=true
VLM_FRAME_CACHE_SIZE=256

# 2. Live LangChain Analyst LLM (historical QA tool loop)
AGENT_LLM_PROVIDER=gemini
LANGCHAIN_LLM_MODEL=gemini-3.8-flash
LANGCHAIN_GEMINI_API_KEY=your_langchain_gemini_key_here
LANGCHAIN_LLM_TEMPERATURE=0.2
LANGCHAIN_LLM_TIMEOUT_SEC=30.0

# Optional shared fallback if provider-specific keys above are blank:
GEMINI_API_KEY=your_shared_gemini_key_here
```

SQLite tables (`sessions`, `frames`, `entities`, `detections`, `alerts`, `alert_evidence_frames`) and `frames_fts` (`FTS5`) are created automatically on first run—no manual DB setup script is needed.

---

## 4. Starting the Application (FastAPI + Streamlit)

### Option A: One-Click Windows Launcher (Recommended)

`start_project.bat` activates `.venv`, checks required imports, avoids duplicate listeners on ports `8000` and `8501`, polls health endpoints, and opens the dashboard in your default browser:

```powershell
.\start_project.bat
```

Pass `--no-browser` to launch services headless (`.\start_project.bat --no-browser`). Stop both processes cleanly with:

```powershell
.\stop_project.bat
```

### Option B: Manual Two-Terminal Launch

**Terminal 1 — FastAPI Backend (`127.0.0.1:8000`):**

```powershell
.\.venv\Scripts\uvicorn.exe drone_security.api.main:app --host 127.0.0.1 --port 8000
```

- Health Endpoint: `http://127.0.0.1:8000/health`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

**Terminal 2 — Streamlit Security Console (`127.0.0.1:8501`):**

```powershell
.\.venv\Scripts\streamlit.exe run dashboard/app.py --server.port 8501 --server.address 127.0.0.1
```

- Dashboard URL: `http://127.0.0.1:8501`

---

## 5. Interactive Dashboard Walkthrough

1. Open `http://127.0.0.1:8501` and confirm the green sidebar status badge (`API Online | VLM: simulation (gemini-3.8-flash) | Agent: simulation (gemini-3.8-flash)`).
2. Under **Simulate Patrol Mission**, choose a scenario (`recurring_vehicle_recon`, `multi_drone_property_patrol`, `night_perimeter_intrusion`, `low_light_uncertain_sighting`, etc.) and click **Run Simulated Patrol**.
3. Open **Frames & Telemetry**, scrub the **Timeline Frame** slider to view OpenCV-annotated frames (`/frames/{frame_id}/image?annotated=true`), telemetry HUD metrics, and tracked object tables; test sidebar `property_id` and `drone_id` filters.
4. Open **Security Alerts** to inspect fired `RULE-*` alerts and mandatory `supporting_frame_ids`.
5. Open **Recurring Entities (Re-ID)** to verify cross-frame/cross-drone `EntityProfile` consolidation (`seen_by_drones`, `reid_status`).
6. Open **FTS5 Search & Analyst Agent** to test keyword search (`"sedan"`, `"loitering"`) and grounded natural-language questions (inspecting `tools_used` and expandable `EvidenceCitation` records).

---

## 6. CLI Demonstration Commands

Run a single scenario + analyst query from CLI (`scripts/run_demo.py`):

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py --scenario recurring_vehicle_recon --question "Were any recurring vehicles or zone intrusions observed?"
```

Run a multi-drone cross-camera handover demo:

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py --scenario multi_drone_property_patrol --question "Did multiple drones observe the same red pickup truck?"
```

---

## 7. Automated Tests, Linting & Benchmarks

```powershell
# Full unit + integration test suite with module coverage
.\.venv\Scripts\python.exe -m pytest --cov=drone_security --cov-report=term-missing

# Static code quality checks
.\.venv\Scripts\python.exe -m ruff check src tests scripts dashboard

# Dependency conflict check
.\.venv\Scripts\python.exe -m pip check

# Scenario precision/recall evaluation + 4.0s sampling ablation
.\.venv\Scripts\python.exe scripts/evaluate_pipeline.py

# Simulated 1, 5, and 10 drone throughput & SQLite WAL batch benchmark
.\.venv\Scripts\python.exe scripts/benchmark_scalability.py
```
