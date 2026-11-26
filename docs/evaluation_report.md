# Evaluation & Scalability Benchmark Report

> **Important Scope Disclaimer:** All measurements below were executed locally in **Offline Deterministic Simulation Mode** (`SimulationVisionProvider` + `AGENT_LLM_PROVIDER=simulation` + synthetic OpenCV scenes + local SQLite WAL storage). These simulated benchmarks evaluate pipeline throughput, tracking/Re-ID logic, rule accuracy, and database insertion performance; they do **not** represent live Gemini API network latency, remote rate limits, or physical drone hardware/radio constraints.

---

## 1. Scenario Accuracy & Sampling-Interval Ablation

Executed via `python scripts/evaluate_pipeline.py` across all 8 registered deterministic scenarios (after fixing multi-drone manifest keying in `SimulationVisionProvider` so each drone only sees detections rendered in its own stream):

### 1.1 Default Sampling (`interval_sec = 2.0s`, `fps = 4.0`)

- **Alert Precision:** `1.0000` (`TP=8`, `FP=0`, `FN=0`)
- **Alert Recall:** `1.0000`

| Scenario | Drones | Frames | Detections (Confirmed / Uncertain) | Entities | Expected Alerts | Actual Alerts | Pipeline Duration (ms) |
|---|---:|---:|---|---:|---|---|---:|
| `normal_delivery` | 1 | 21 | 13 (`13` / `0`) | 2 | `[]` | `[]` | `13.785` |
| `night_perimeter_intrusion` | 1 | 23 | 10 (`10` / `0`) | 1 | `loitering`, `zone_intrusion` | `loitering`, `zone_intrusion` | `15.174` |
| `recurring_vehicle_recon` | 1 | 30 | 11 (`11` / `0`) | 1 | `recurring_visitor`, `zone_intrusion` | `recurring_visitor`, `zone_intrusion` | `18.748` |
| `low_light_uncertain_sighting` | 1 | 16 | 5 (`0` / `5`) | 1 | `uncertain_anomaly` | `uncertain_anomaly` | `10.883` |
| `multi_drone_property_patrol` | 2 | 40 | 7 (`7` / `0`) | 1 | `recurring_visitor`, `zone_intrusion` | `recurring_visitor`, `zone_intrusion` | `20.965` |
| `multiple_vehicles` | 1 | 21 | 18 (`18` / `0`) | 2 | `[]` | `[]` | `15.748` |
| `partially_occluded_activity` | 1 | 16 | 6 (`0` / `6`) | 1 | `uncertain_anomaly` | `uncertain_anomaly` | `10.769` |
| `empty_patrol` | 1 | 14 | 0 (`0` / `0`) | 0 | `[]` | `[]` | `9.514` |

*Analysis:*
- **Epistemic Calibration:** 100% of degraded low-light (`5/5`) and partially occluded (`6/6`) detections were routed to `uncertain` (`uncertain_anomaly`), generating zero false `zone_intrusion` alerts.
- **Cross-Drone Re-ID:** In `multi_drone_property_patrol`, `DRONE-01` (`MAIN_GATE`, `3` frames) and `DRONE-02` (`LOADING_BAY`, `4` frames) consolidated the recurring red pickup into `1` unified `EntityProfile` with `0` false-positive loitering alerts.

### 1.2 Coarser Sampling Ablation (`interval_sec = 4.0s`)

- **Alert Precision:** `0.8750` (`TP=7`, `FP=1`, `FN=1`)
- **Alert Recall:** `0.8750`
- *Tradeoff Observed:* Halving frame count cuts pipeline processing time roughly in half (`18.7 ms -> 9.6 ms` on `recurring_vehicle_recon`), **but** misses the departure gap in `recurring_vehicle_recon`, causing `recurring_visitor` recall to drop (`FN=1`) because the tracker bridges the sighting as one continuous `loitering` tracklet (`FP=1`). `2.0s` sampling preserves both temporal resolution and Re-ID gap detection.

---

## 2. Simulated 1, 5, and 10 Drone Scalability Benchmark

Executed via `python scripts/benchmark_scalability.py` (`25` sampled frames per drone, comparing `per_frame` SQLite commits vs. single-transaction `batched` commits):

| Simulated Drones | Write Mode | Total Frames | Detections | Alerts | Total Duration (ms) | Throughput (frames/s) | Mean Latency (ms) | p50 Latency (ms) | p95 Latency (ms) | DB Insert (ms) | DB Insert Rate (frames/s) | Python Heap Peak (MB) | Process RSS Delta (MB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `per_frame` | 25 | 9 | 3 | 42.67 | 585.92 | 1.697 | 1.177 | 3.459 | 26.69 | 936.80 | 0.140 | 1.438 |
| 1 | `batched` | 25 | 9 | 3 | 35.38 | 706.59 | 0.564 | 0.470 | 1.388 | 21.02 | 1189.28 | 0.163 | 0.254 |
| 5 | `per_frame` | 125 | 42 | 5 | 331.97 | 376.54 | 2.638 | 2.027 | 6.327 | 218.17 | 572.94 | 0.568 | 0.891 |
| 5 | `batched` | 125 | 42 | 5 | 90.03 | 1388.46 | 0.346 | 0.207 | 0.750 | 45.58 | 2742.38 | 0.701 | 0.332 |
| 10 | `per_frame` | 250 | 84 | 5 | 303.98 | 822.42 | 1.207 | 0.832 | 2.180 | 205.19 | 1218.40 | 1.120 | 1.465 |
| 10 | `batched` | 250 | 84 | 5 | 170.77 | 1463.99 | 0.306 | 0.180 | 0.711 | 92.14 | 2713.16 | 1.385 | 2.055 |

### Key Scalability Observations vs. Real-World Deployment

1. **SQLite + FTS5 Batching Gain:** Under `per_frame` commits, SQLite WAL + FTS5 commits represent ~63–68% of total time (`205.19 ms / 303.98 ms` at 10 drones). Switching to `save_frame_bundles_batch()` increases DB insert rate at 10 drones from `1,218.40` to `2,713.16` frames/sec and reduces p95 per-frame latency from `2.180 ms` to `0.711 ms`.
2. **Linear Memory Footprint:** Peak traced Python heap scales linearly (`0.163 MB` -> `0.701 MB` -> `1.385 MB` for 1, 5, and 10 drones in batched mode).
3. **Real-World / Live API Bottlenecks (Not Captured by Simulation):** In live deployment with `GeminiVisionProvider`, throughput is governed by remote VLM inference latency (hundreds of milliseconds to ~2s per frame), upload bandwidth, and Gemini API quota limits rather than local Python tracking or SQLite writes.
