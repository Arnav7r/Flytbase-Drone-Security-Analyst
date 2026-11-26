# System Architecture: Drone Security Analyst Agent

## 1. Architectural Overview

The **Drone Security Analyst Agent** is built as a strictly layered, modular pipeline for docked autonomous drones monitoring fixed properties. Every stage communicates using typed **Pydantic v2** domain models (`src/drone_security/schemas/`) and isolates multi-property / multi-drone streams via explicit `property_id`, `drone_id`, and `session_id` keys.

### Core Architectural Principles

1. **VLM-Independent Perception (`src/drone_security/vision/`):** Downstream packages (`pipeline`, `context`, `alerts`, `storage`, `api`, `agent`) depend solely on the abstract `VisionAnalyzer` interface in `src/drone_security/vision/base.py`—never on `google-genai`.
2. **Epistemic Separation:** `RawDetection` (`schemas/vision.py`) omits `track_id`, `entity_id`, and alert verdicts at the schema level. Visual models observe single frames; deterministic state machines handle tracking, Re-ID, certainty classification, and alerting.
3. **Strict Multi-Tenant & Multi-Drone Partitioning:**
   - Frame-to-telemetry synchronization and short-term tracking are partitioned by `(property_id, drone_id)`.
   - Vehicle/object Re-ID is partitioned strictly by `property_id`, enabling cross-drone handover on the same site without cross-property leakage.
4. **Evidence-Linked Outputs:** Every `SecurityAlert` requires non-empty `supporting_frame_ids`, `rule_id`, `location_zone`, `confidence`, and `certainty_status`, enforced by Pydantic validators and SQLite foreign-key join tables (`alert_evidence_frames`).
5. **Independent Model Configuration:** Vision perception (`VLMConfig`) and conversational investigation (`AgentLLMConfig`) can be switched independently between `simulation` and `gemini` modes via environment variables.

---

## 2. Overall System Architecture

```mermaid
flowchart TB
    subgraph Config ["Configuration & Rules (YAML + Env)"]
        PZ["configs/property_zones.yaml"]
        AR["configs/alert_rules.yaml"]
        ENV[".env / AppSettings (VLMConfig + AgentLLMConfig)"]
    end

    subgraph Ingestion ["Stage 1 & 2: Ingestion & Synchronization"]
        TEL["Telemetry Stream / TelemetryGenerator"] --> TP["TelemetryProcessor (Zone & Geo Mapping)"]
        VID["Video (.mp4 / .avi) / SyntheticVideoGenerator"] --> VP["VideoProcessor (OpenCV Sampling & Quality)"]
        TP --> SYNC["TelemetrySynchronizer (Per Property + Drone)"]
        VP --> SYNC
    end

    subgraph Perception ["Stage 3: VLM-Independent Vision Layer"]
        SYNC --> VA["VisionAnalyzer.analyze_frame() + SHA-256 LRU Cache"]
        VA -->|"VLM_PROVIDER=gemini"| GEM["GeminiVisionProvider (google-genai)"]
        VA -->|"VLM_PROVIDER=simulation"| SIM["SimulationVisionProvider (Deterministic)"]
        GEM --> CERT["classify_certainty() (confirmed vs uncertain)"]
        SIM --> CERT
    end

    subgraph ContextAlerts ["Stage 4 & 5: Context, Tracking, Re-ID & Alerting"]
        CERT --> CTX["ContextManager"]
        CTX --> TRK["ObjectTracker (Per-Drone IoU + Centroid)"]
        TRK --> REID["VehicleAndObjectReIdentifier (Property-Scoped 8-Signal Re-ID)"]
        REID --> ALT["AlertEngine (Deterministic YAML Rules + Cooldowns)"]
    end

    subgraph StorageAgent ["Stage 6: Storage & Grounded LangChain Analyst"]
        ALT --> DB[("SQLite WAL + FTS5 (frames_fts + alert_evidence_frames)")]
        DB --> TOOLS["5 Read-Only LangChain @tool Functions"]
        TOOLS --> AGT["SecurityAnalystAgent (Gemini Tool Loop / Deterministic Fallback)"]
    end

    subgraph Serving ["Stage 7: API & Operator Console"]
        DB --> API["FastAPI Backend (:8000)"]
        AGT --> API
        API --> UI["Streamlit Security Console (:8501)"]
    end

    PZ --> TP
    AR --> ALT
    ENV --> VA
    ENV --> AGT
```

---

## 3. Video Ingestion Flowchart

`VideoProcessor` (`src/drone_security/ingestion/video_processor.py`) decodes `.mp4` and `.avi` streams deterministically, computes frame quality (`assess_frame_quality`), and aligns each extracted frame with drone telemetry in `TelemetrySynchronizer` (`src/drone_security/ingestion/synchronizer.py`).

```mermaid
flowchart TD
    START(["Input: video_path, property_id, drone_id, session_id, start_time, SamplingConfig"]) --> PROBE["probe_video(): verify exists, non-empty, .mp4/.avi, valid fps/frames/size"]
    PROBE -->|"Invalid / missing / 0 frames"| ERR1(["Raise VideoIngestionError"])
    PROBE -->|"Valid VideoMetadata"| STRIDE["Compute stride_frames = sample_every_n_frames or round(interval_sec * fps)"]
    STRIDE --> LOOP{"Next frame_idx < total_frames?"}
    LOOP -->|"No"| CHECKVALID{"valid_frames_seen > 0?"}
    CHECKVALID -->|"No"| ERR2(["Raise VideoIngestionError"])
    CHECKVALID -->|"Yes"| SYNC["TelemetrySynchronizer.synchronize() (bisect_left per property_id, drone_id)"]

    LOOP -->|"Yes"| READ["cv2.VideoCapture.read()"]
    READ -->|"Unreadable frame"| CORRUPT{"skip_corrupt_frames?"}
    CORRUPT -->|"False"| ERR3(["Raise VideoIngestionError"])
    CORRUPT -->|"True"| LOGSKIP["Increment skipped_corrupt_frames & log warning"] --> LOOP

    READ -->|"Valid BGR frame"| MOTION["Convert to gray; motion_score = mean(absdiff(gray, prev_gray))"]
    MOTION --> SAMPLE{"stride_hit OR motion_score >= motion_threshold?"}
    SAMPLE -->|"No"| LOOP
    SAMPLE -->|"Yes"| QUAL["assess_frame_quality(): Laplacian variance & mean brightness"]
    QUAL --> SAVE{"save_frames=True?"}
    SAVE -->|"Yes"| JPG["Write JPEG (quality 92) to data/frames/property/drone/session/frame_id.jpg"]
    SAVE -->|"No"| APPEND
    JPG --> APPEND["Append ExtractedFrame (frame_id, timestamp, quality, motion_score)"]
    APPEND --> MAXCHK{"max_frames reached?"}
    MAXCHK -->|"No"| LOOP
    MAXCHK -->|"Yes"| SYNC

    SYNC --> TOL{"abs(telemetry_ts - frame_ts) <= max_tolerance_sec?"}
    TOL -->|"Yes"| MATCHED(["FramePacket (sync_status=MATCHED, time_offset_ms)"])
    TOL -->|"No & allow_unmatched=False"| ERR4(["Raise SynchronizationError"])
    TOL -->|"No & allow_unmatched=True"| UNMATCHED(["FramePacket (sync_status=UNMATCHED)"])
```

---

## 4. Vision Analysis Flowchart

`VisionAnalyzer` (`src/drone_security/vision/base.py`) wraps provider inference with identical-frame SHA-256 caching, strict Pydantic validation, uncalibrated confidence marking, and deterministic `classify_certainty()` gating.

```mermaid
flowchart TD
    PKT(["Input: FramePacket + optional image_bgr"]) --> CACHEEN{"enable_frame_cache=True?"}
    CACHEEN -->|"Yes"| DIGEST["compute_frame_digest(): SHA-256(shape, dtype, bytes) or file bytes"]
    CACHEEN -->|"No"| MISS
    DIGEST --> HIT{"Key (digest, provider_name, model_name) in OrderedDict LRU cache?"}

    HIT -->|"Yes (Cache Hit)"| REBIND["Re-bind current frame_id, property_id, drone_id, session_id, timestamp, frame_quality"]
    REBIND --> OUTHIT(["Return FrameAnalysis (cache_hit=True, analysis_latency_ms=0.0)"])

    HIT -->|"No (Cache Miss)"| MISS{"Configured VLM_PROVIDER?"}
    MISS -->|"gemini"| GEMINI["_encode_frame_jpeg() + build_frame_prompt() -> client.models.generate_content(response_schema=_GeminiFramePayload)"]
    GEMINI -->|"408/429/5xx or TimeoutError"| RETRY{"attempt < max_retries?"}
    RETRY -->|"Yes"| BACKOFF["Exponential backoff: min(max_delay, base * 2^attempt)"] --> GEMINI
    RETRY -->|"No"| FAILVLM(["Raise VisionProviderError"])
    GEMINI -->|"JSON text"| VALIDATE["Pydantic validate _GeminiFramePayload + BoundingBox (ymin < ymax, xmin < xmax)"]

    MISS -->|"simulation"| SIMPROV["Match (property_id, drone_id, frame_index) manifest OR standalone HSV/contour analysis"]

    VALIDATE --> CERT["classify_certainty(visual_score, visibility, frame_quality, certainty_threshold=0.65)"]
    SIMPROV --> CERT
    CERT --> GATE{"Any flag: model_flagged_uncertain, visibility != clear, is_blurry, is_low_light, or score < 0.65?"}
    GATE -->|"Yes"| UNC["RawDetection: certainty_status=UNCERTAIN, uncertainty_reason=..., confidence_is_calibrated=False"]
    GATE -->|"No"| CONF["RawDetection: certainty_status=CONFIRMED, confidence_is_calibrated=False"]

    UNC --> STORE_CACHE["Bind supporting_frame_ids=[frame_id] & store in bounded LRU cache (default 256)"]
    CONF --> STORE_CACHE
    STORE_CACHE --> OUTMISS(["Return FrameAnalysis (cache_hit=False)"])
```

---

## 5. Context Management & Multi-Signal Re-ID Flowchart

`ContextManager` (`src/drone_security/context/manager.py`) joins frame-level perception with openCV HSV histograms, per-drone short-term tracking (`ObjectTracker`), property-isolated vehicle/object Re-ID (`VehicleAndObjectReIdentifier`), and a bounded sliding window (`window_size=20`, `window_sec=300.0`).

```mermaid
flowchart TD
    FA(["Input: FramePacket + FrameAnalysis"]) --> HIST["Extract crop & compute 2D 16x8 HSV histogram per detection"]
    HIST --> TRK["ObjectTracker.update() partitioned by (property_id, drone_id)"]

    subgraph TrackerStep ["Short-Term Per-Drone Tracking"]
        TRK --> PAIR["Score candidate pairs: 0.45*IoU + 0.35*centroid_sim + 0.20*attr_sim (if score >= 0.40)"]
        PAIR --> LIFE{"hit_count >= 2 AND certainty == confirmed?"}
        LIFE -->|"Yes"| TCONF["lifecycle_state = CONFIRMED"]
        LIFE -->|"No"| TTENT["lifecycle_state = TENTATIVE"]
        PAIR --> MISS["Unmatched tracks increment missed_frames; expire to LOST if missed > 2 or gap > 8.0s"]
    end

    TCONF --> REID["VehicleAndObjectReIdentifier.resolve_tracks() partitioned by property_id"]
    TTENT --> REID

    subgraph ReIDStep ["Property-Scoped Multi-Signal Re-ID"]
        REID --> BOUND{"Track already bound to EntityProfile?"}
        BOUND -->|"Yes"| UPD["_update_entity_memory(): merge frames, drones, descriptors, 0.7/0.3 HSV hist EMA"]
        BOUND -->|"No"| CANDS["Score vs existing property entities (excluding concurrently active tracks)"]
        CANDS --> SCORE["Weighted 7-signal sum: category(0.16) + color(0.22) + appearance/HSV(0.22) + bbox(0.10) + centroid(0.08) + temporal(0.10) + location(0.12)"]
        SCORE --> GUARD{"best >= 0.78 AND sufficient_evidence AND (best - second) >= 0.06?"}
        GUARD -->|"Yes"| CONFMATCH["ReIDStatus.CONFIRMED_MATCH -> link & update EntityProfile"]
        GUARD -->|"No & best >= 0.56"| TENTMATCH["ReIDStatus.TENTATIVE_MATCH -> cautious link"]
        GUARD -->|"No match"| NEWENT["Create ENT-{property_id}-XXXX (ReIDStatus.UNCONFIRMED_NEW)"]
    end

    UPD --> WIN["Append ContextualizedFrame to (property_id, drone_id) sliding window deque & generate summary"]
    CONFMATCH --> WIN
    TENTMATCH --> WIN
    NEWENT --> WIN
```

---

## 6. Security Alert Generation Flowchart

`AlertEngine` (`src/drone_security/alerts/engine.py`) evaluates rules loaded from `configs/alert_rules.yaml` (`RulesLoader`) deterministically against each `ContextualizedFrame`.

```mermaid
flowchart TD
    CTX(["Input: ContextualizedFrame"]) --> REC["Record distinct track_ids in _entity_track_history[(property_id, entity_id)]"]
    REC --> RLOOP{"Next AlertRule in rules?"}
    RLOOP -->|"No more rules"| RET(["Return list[SecurityAlert]"])
    RLOOP -->|"Yes"| ACTIVE{"_rule_active_at(rule, timestamp)?"}
    ACTIVE -->|"Disabled / outside active_hours"| RLOOP

    ACTIVE -->|"Enabled"| TELEMCHK{"event_type == telemetry_anomaly?"}
    TELEMCHK -->|"Yes"| TELEMLOGIC{"undocked battery < 20% OR state == OFFLINE_FAULT?"}
    TELEMLOGIC -->|"Yes & not in cooldown"| FIRETELEM["Emit SecurityAlert (certainty=CONFIRMED, frames=[frame_id]) & mark cooldown"] --> RLOOP
    TELEMLOGIC -->|"No"| RLOOP

    TELEMCHK -->|"No"| OBJLOOP{"For each obj in tracked_objects"}
    OBJLOOP -->|"Done"| RLOOP
    OBJLOOP --> EVID["evidence_frames = unique(obj.supporting_frame_ids + [ctx_frame.frame_id])"]
    EVID --> RTYPE{"Rule event_type?"}

    RTYPE -->|"zone_intrusion"| ZCHK{"zone in rule.zones & category match & confirmed & in_restricted_zone?"}
    RTYPE -->|"loitering"| LCHK{"confirmed & (in_restricted if required) & obj.dwell_sec >= 8.0s?"}
    RTYPE -->|"recurring_visitor"| RCHK{"confirmed & len(distinct_tracks) >= 2 & reid_status != unconfirmed_new?"}
    RTYPE -->|"unattended_object"| UOCHK{"confirmed & category==package & obj.dwell_sec >= 6.0s?"}
    RTYPE -->|"uncertain_anomaly"| UCCHK{"obj.certainty_status == uncertain?"}

    ZCHK & LCHK & RCHK & UOCHK & UCCHK -->|"Match & not in cooldown (rule_id, prop, subject, event)"| EMIT["Build SecurityAlert (with non-empty supporting_frame_ids & rule_id) & _mark_fired()"] --> OBJLOOP
    ZCHK & LCHK & RCHK & UOCHK & UCCHK -->|"No match or in cooldown"| OBJLOOP
```

---

## 7. LangChain Agent Workflow

`SecurityAnalystAgent` (`src/drone_security/agent/analyst_agent.py`) answers historical operator questions strictly using 5 read-only LangChain `@tool` wrappers (`src/drone_security/agent/tools.py`) backed by `SecurityRepository`.

```mermaid
flowchart TD
    Q(["Input: AgentQueryRequest (query, optional property_id, drone_id, start_time, end_time)"]) --> MODE{"AGENT_LLM_PROVIDER?"}

    MODE -->|"simulation"| SIMPLAN["_run_simulation_analyst(): deterministic keyword/frame_id routing"]
    SIMPLAN --> CALLSIM["Invoke subset of 5 read-only @tool wrappers"]

    MODE -->|"gemini"| GEMBIND["ChatGoogleGenerativeAI.bind_tools(5 read-only tools)"]
    GEMBIND --> LOOP{"iteration < max_iterations (5)?"}
    LOOP -->|"Yes"| INVOKE["model_with_tools.invoke(ANALYST_SYSTEM_INSTRUCTION + messages)"]
    INVOKE --> TC{"ai_msg.tool_calls present?"}
    TC -->|"No (final answer text)"| CITE
    TC -->|"Yes"| EXEC["Execute tool(s) & append ToolMessage JSON to conversation"] --> LOOP
    LOOP -->|"Exhausted"| FALLBACKTEXT["Set bounded max-iterations notice"] --> CITE

    subgraph ReadOnlyTools ["5 Read-Only SQLite + FTS5 LangChain Tools"]
        T1["search_observations_fts (frames_fts BM25/porter)"]
        T2["query_alerts_with_evidence"]
        T3["get_entity_history"]
        T4["get_frame_details"]
        T5["get_fleet_telemetry_summary"]
    end

    CALLSIM -.-> ReadOnlyTools
    EXEC -.-> ReadOnlyTools
    CALLSIM --> CITE["_citations_from_records(): deduplicate up to 10 EvidenceCitation objects"]
    CITE --> RESP(["Return AgentResponse (answer, citations, tools_used, provider_mode, model_name)"])
```

---

## 8. Complete End-to-End Data Flow

```mermaid
sequenceDiagram
    autonumber
    participant Client as Streamlit / CLI / REST Client
    participant API as FastAPI / DroneSecurityPipeline
    participant Ingest as VideoProcessor + TelemetrySynchronizer
    participant Vision as VisionAnalyzer (Gemini / Simulation)
    participant Context as ContextManager (Tracker + Re-ID)
    participant Alerts as AlertEngine
    participant DB as SQLite WAL + FTS5
    participant Agent as SecurityAnalystAgent

    Client->>API: POST /ingest/simulate (or run_video_stream)
    API->>Ingest: Extract sampled frames & map property zones
    Ingest-->>API: Chronological list[FramePacket]
    loop For each FramePacket (per property_id, drone_id)
        API->>Vision: analyze_frame(pkt) [SHA-256 LRU cache]
        Vision-->>API: FrameAnalysis (RawDetections + CertaintyStatus)
        API->>Context: process_frame(pkt, analysis)
        Context-->>API: ContextualizedFrame (TrackedObjects + EntityProfiles)
        API->>Alerts: evaluate(ctx_frame)
        Alerts-->>API: list[SecurityAlert] (evidence-linked)
        API->>DB: save_frame_bundle / save_frame_bundles_batch
    end
    Client->>API: GET /frames, /alerts, /entities, /search
    API->>DB: Filtered multi-drone / FTS5 queries
    DB-->>Client: JSON + optional OpenCV-annotated JPEG
    Client->>API: POST /agent/ask (natural-language question)
    API->>Agent: ask(AgentQueryRequest)
    Agent->>DB: Read-only LangChain tool calls
    DB-->>Agent: Grounded JSON records
    Agent-->>Client: AgentResponse + verified EvidenceCitations
```
