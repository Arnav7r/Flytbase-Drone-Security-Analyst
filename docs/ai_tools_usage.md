# AI Tools & Model Usage Disclosure

This document transparently explains both **development-time AI assistance** used while engineering the repository and **runtime AI models** integrated into the Drone Security Analyst application.

---

## 1. Development-Time AI Assistance vs. Runtime Application Models

| Dimension | Development-Time AI Tools | Runtime Application AI Models |
|---|---|---|
| **Purpose** | Code generation, refactoring, debugging, test authoring, and documentation drafting during engineering | Per-frame visual perception (`GeminiVisionProvider`) and historical QA (`SecurityAnalystAgent`) |
| **Execution** | Used offline/IDE-side by the engineer | Executed only inside `src/drone_security/vision/` and `src/drone_security/agent/` when configured |
| **Required for Repo Execution?** | **No** — repository runs independently via Python `.venv` | **Optional** — `simulation` mode works with zero API keys; `gemini` mode activates when keys are supplied in `.env` |

---

## 2. How Development-Time AI Tools Assisted

### Antigravity (Agentic Coding & Engineering Environment)
Antigravity served as the primary interactive engineering environment across Phases 1–8 and final repository preparation:
- Implemented modular Python packages under `src/drone_security/`, YAML rule/zone schemas, Streamlit UI (`dashboard/app.py`), FastAPI endpoints (`src/drone_security/api/`), and Windows launch/shutdown scripts (`start_project.bat`, `stop_project.bat`).
- Authored and executed the 39 unit/integration tests, Ruff lint checks, `pip check`, coverage audits, scalability benchmarks (`scripts/benchmark_scalability.py`), and scenario accuracy evaluations (`scripts/evaluate_pipeline.py`).
- Diagnosed and fixed the Phase 8 multi-drone false-positive `loitering` bug by identifying unkeyed actor manifests in `SimulationVisionProvider` and partitioning manifests by `(property_id, drone_id, frame_index)`.
- Verified the live FastAPI + Streamlit console in a headless browser session and prepared clean Git staging, `.gitignore` exclusions, and documentation consistency checks.

### Gemini Models in the Development Workflow
- **In-App Integration (`gemini-3.8-flash`):** Gemini serves as the target multimodal VLM (`VLMConfig`, `GEMINI_VLM_MODEL=gemini-3.8-flash`) via the official `google-genai` SDK (`src/drone_security/vision/gemini_vision_provider.py`) and the target LangChain tool-calling LLM (`AgentLLMConfig`, `LANGCHAIN_LLM_MODEL=gemini-3.8-flash`) via `langchain-google-genai` (`src/drone_security/agent/analyst_agent.py`).
- **Verification Scope:** Structured schema constraints (`_GeminiFramePayload`), exponential backoff retries, timeout handling, and LangChain tool-calling loops were designed against official SDK contracts and verified via unit/integration mocks (`test_gemini_*` tests); live remote API calls were **not** claimed as executed because no Gemini API credentials were provided in the local test environment.

### ChatGPT (Planning, Technical Explanations & Architecture Review)
ChatGPT assisted during early ideation and engineering review:
- Brainstorming initial system decomposition (separating stateless VLM observation from stateful tracking/Re-ID and deterministic alert rules).
- Reviewing architecture tradeoffs (such as FTS5 indexing, anti-identity-overclaiming guardrails in Re-ID, and epistemic certainty flags) and refining technical explanations.

*(Note: Tools such as Claude Code and Windsurf were **not** used in this project and are not claimed here.)*

---

## 3. Human Engineering Oversight & Verification

All code, configuration thresholds, tests, and documentation went through automated execution and direct inspection:
- Every claim in test, coverage, and evaluation reports corresponds directly to local outputs of `pytest --cov`, `ruff check`, `pip check`, `scripts/evaluate_pipeline.py`, and `scripts/benchmark_scalability.py`.
- Prompt guardrails (`VLM_SYSTEM_INSTRUCTION`, `ANALYST_SYSTEM_INSTRUCTION`) and deterministic Pydantic validation enforce strict boundaries around AI outputs at runtime so uncalibrated VLM scores or incomplete visual cues cannot silently fabricate tracked identities or confirmed security alerts.
