# Evaluation & Scalability Benchmark Report

> **Important Scope Disclaimer:** All measurements below were executed locally in **Offline Deterministic Simulation Mode** (`SimulationVisionProvider` + `AGENT_LLM_PROVIDER=simulation` + synthetic OpenCV scenes + local SQLite WAL storage). These simulated benchmarks evaluate pipeline throughput, tracking/Re-ID logic, rule determinism, certainty gating, and SQLite + FTS5 insertion speed. They do **not** represent live remote Gemini VLM accuracy on real-world CCTV/drone imagery, network latency, remote rate limits, or physical drone hardware constraints.

---

## 1. Scenario Accuracy, Certainty Gating & Sampling-Interval Ablation

Executed via `.\.venv\Scripts\python.exe scripts/evaluate_pipeline.py` across all **8 registered deterministic scenarios** (`fps = 4.0`, evaluating expected alert types per scenario against emitted `SecurityAlert` types):

### 1.1 Default Sampling (`interval_sec = 2.0s`, scenario default)

- **Alert Precision:** `1.0000` (`TP = 8`, `FP = 0`, `FN = 0`)
- **Alert Recall:** `1.0000`

| Scenario | Drones | Frames Processed | Detections (Confirmed / Uncertain) | Entities | Expected Alerts | Actual Alerts | Pipeline Duration (ms) |
|---|---:|---:|---|---:|---|---|---:|
| `normal_delivery` | 1 | 21 | 13 (`13` / `0`) | 2 | `[]` | `[]` | `14.404` |
| `night_perimeter_intrusion` | 1 | 23 | 10 (`10` / `0`) | 1 | `loitering`, `zone_intrusion` | `loitering`, `zone_intrusion` | `18.379` |
| `recurring_vehicle_recon` | 1 | 30 | 11 (`11` / `0`) | 1 | `recurring_visitor`, `zone_intrusion` | `recurring_visitor`, `zone_intrusion` | `32.325` |
| `low_light_uncertain_sighting` | 1 | 16 | 5 (`0` / `5`) | 1 | `uncertain_anomaly` | `uncertain_anomaly` | `13.478` |
| `multi_drone_property_patrol` | 2 | 40 | 7 (`7` / `0`) | 1 | `recurring_visitor`, `zone_intrusion` | `recurring_visitor`, `zone_intrusion` | `30.734` |
| `multiple_vehicles` | 1 | 21 | 18 (`18` / `0`) | 2 | `[]` | `[]` | `21.871` |
| `partially_occluded_activity` | 1 | 16 | 6 (`0` / `6`) | 1 | `uncertain_anomaly` | `uncertain_anomaly` | `11.538` |
| `empty_patrol` | 1 | 14 | 0 (`0` / `0`) | 0 | `[]` | `[]` | `14.445` |

### 1.2 Low-Light & Occlusion Uncertainty Handling

- In `low_light_uncertain_sighting`, low image brightness (`brightness_mean < 55.0`), Gaussian blur noise (`blur_laplacian_var < 55.0`), and partial visibility trigger `classify_certainty()` (`src/drone_security/vision/base.py`) to assign `CertaintyStatus.UNCERTAIN` to **`5 / 5`** detections (`0` confirmed).
- In `partially_occluded_activity`, `VisibilityCondition.PARTIAL_OCCLUSION` routes **`6 / 6`** detections to `CertaintyStatus.UNCERTAIN`.
- Because `RULE-INTRUSION-01` and `RULE-LOITER-01` set `require_confirmed_certainty: true`, **0 false confirmed intrusions or loitering alerts** are raised; both scenarios emit `RULE-UNCERTAIN-01` (`uncertain_anomaly`, `severity=low`) for human operator verification.

### 1.3 Coarser Sampling Ablation (`interval_sec = 4.0s`)

- **Alert Precision:** `0.8750` (`TP = 7`, `FP = 1`, `FN = 1`)
- **Alert Recall:** `0.8750`
- **Tradeoff Observed:** Halving sampled frame density cuts `recurring_vehicle_recon` frames from `30` (`32.325 ms`) to `15` (`18.351 ms`), **but** misses the brief departure gap between visits (`FP = 1` spurious `loitering` alert because `ObjectTracker` bridges across the missed gap within `max_lost_sec=8.0s`, and `FN = 1` missed `recurring_visitor`). Maintaining `2.0s` sampling preserves both gap detection and alert accuracy.

---

## 2. False-Positive Investigation & Root-Cause Fix (`multi_drone_property_patrol`)

Prior to acceptance hardening, `evaluate_pipeline.py` initially reported **8 true positives and 1 false positive (`88.89%` precision)** due to an unexpected `loitering` alert (`RULE-LOITER-01`) in `multi_drone_property_patrol`:

1. **Symptom:** `DRONE-01` raised `zone_intrusion`, `recurring_visitor`, **and** `loitering` (`TRK-DRONE-01-0001` dwell `10.0s >= 8.0s`) even though the red pickup only crossed `MAIN_GATE` (`DRONE-01`) briefly before appearing later at `LOADING_BAY` (`DRONE-02`).
2. **Root Cause:** `DroneSecurityPipeline.run_scenario()` (`src/drone_security/pipeline/runner.py`) merged `expected_actors` manifests from both `DRONE-01` and `DRONE-02`, while `SimulationVisionProvider` originally indexed manifest entries solely by `frame_index` rather than `(property_id, drone_id, frame_index)`. As a result, `DRONE-01` erroneously received `DRONE-02`'s late-mission `frame_index = 80..104` detections after a 2-frame gap (`F00056 -> F00080`), extending `DRONE-01`'s tracklet past `8.0s`.
3. **Correction Implemented:** Added `property_id` and `drone_id` fields to `SyntheticActorManifestEntry` (`schemas/ingestion.py`), populated them in `SyntheticVideoGenerator` (`simulation/video_gen.py`), and partitioned `SimulationVisionProvider` lookup keys by `(property_id, drone_id, frame_index)` (`vision/sim_vision_provider.py`).
4. **Outcome:** No security rule thresholds were relaxed. Re-running `evaluate_pipeline.py` and `pytest` confirmed `DRONE-01` (`3` frames at `MAIN_GATE`) and `DRONE-02` (`4` frames at `LOADING_BAY`) consolidate into `1` `EntityProfile` with `0` false positives (`1.0000` precision, `1.0000` recall).

---

## 3. Simulated 1, 5, and 10 Drone Scalability Benchmark

Executed via `.\.venv\Scripts\python.exe scripts/benchmark_scalability.py` (`25` sampled frames per drone, synthetic detections every 3rd frame exercising `ObjectTracker`, `VehicleAndObjectReIdentifier`, `AlertEngine`, `SQLiteDatabase`, and `frames_fts`):

| Simulated Drones | Write Mode | Total Frames | Detections | Alerts | Total Duration (ms) | Throughput (frames/s) | Mean Latency (ms) | p50 Latency (ms) | p95 Latency (ms) | DB Insert (ms) | DB Insert Rate (frames/s) | Python Heap Peak (MB) | Process RSS Delta (MB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `per_frame` | 25 | 9 | 3 | 25.86 | 966.62 | 1.029 | 0.712 | 2.685 | 16.55 | 1510.17 | 0.140 | 1.383 |
| 1 | `batched` | 25 | 9 | 3 | 16.76 | 1491.95 | 0.268 | 0.158 | 0.584 | 9.92 | 2518.92 | 0.163 | 0.188 |
| 5 | `per_frame` | 125 | 42 | 5 | 139.84 | 893.87 | 1.111 | 0.772 | 1.982 | 94.35 | 1324.90 | 0.569 | 0.820 |
| 5 | `batched` | 125 | 42 | 5 | 78.81 | 1585.99 | 0.288 | 0.162 | 0.655 | 41.74 | 2995.02 | 0.701 | 0.379 |
| 10 | `per_frame` | 250 | 84 | 5 | 390.74 | 639.81 | 1.551 | 1.215 | 2.953 | 260.61 | 959.27 | 1.122 | 1.648 |
| 10 | `batched` | 250 | 84 | 5 | 221.69 | 1127.70 | 0.392 | 0.292 | 0.892 | 120.65 | 2072.16 | 1.385 | 2.086 |

---

## 4. Key Performance Insights & Real-World Boundaries

1. **SQLite WAL Commit Overhead Dominates Simulated Runs:** In `per_frame` mode across 10 drones, synchronous SQLite commits account for `260.61 ms` of `390.74 ms` (~`66.7%`). Using `save_frame_bundles_batch()` increases DB insert rate from `959.27` to `2,072.16` frames/s and lowers p95 frame processing latency from `2.953 ms` to `0.892 ms`.
2. **Low In-Process Memory Growth:** Peak traced Python heap rises linearly from `0.163 MB` (1 drone) to `1.385 MB` (10 drones) in batched mode because sliding windows (`ContextManager`, `window_size=20`) and LRU frame caches (`cache_max_size=256`) are bounded.
3. **Simulation vs. Real-World Deployment Gap:** In production with live drone video streams and `VLM_PROVIDER=gemini`, **external network RTT + VLM token generation latency (~`300–2,000 ms` per uncached frame)** and Gemini RPM/TPM quotas—not Python tracking or SQLite WAL indexing—become the primary throughput bottleneck. Sequential OpenCV video decoding (`VideoProcessor.extract_frames`) and single-process FastAPI execution (`api/routes.py`) would also require async worker pools for concurrent live streams.
