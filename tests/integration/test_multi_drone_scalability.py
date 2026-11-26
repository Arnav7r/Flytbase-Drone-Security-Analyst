"""Automated integration tests verifying simulated 1, 5, and 10 drone scalability workloads."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from drone_security.storage import SecurityRepository, SQLiteDatabase


def _load_benchmark_fn(project_root: Path):
    spec = importlib.util.spec_from_file_location(
        "benchmark_scalability", project_root / "scripts" / "benchmark_scalability.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run_simulated_fleet_workload


def test_simulated_1_5_and_10_drone_workloads(project_root: Path, tmp_path: Path) -> None:
    """Verify correctness, DB integrity, and FTS5 indexing across 1, 5, and 10 simulated drones."""
    run_workload = _load_benchmark_fn(project_root)

    for drone_count in (1, 5, 10):
        db_file = tmp_path / f"scale_{drone_count}.db"
        metrics = run_workload(
            drone_count,
            frames_per_drone=12,
            batch_db_writes=True,
            db_path=db_file,
        )
        assert metrics["simulated_drones"] == drone_count
        assert metrics["total_frames"] == drone_count * 12
        assert metrics["throughput_frames_per_sec"] > 0.0
        assert metrics["db_inserts_per_sec"] > 0.0

        db = SQLiteDatabase(db_file)
        repo = SecurityRepository(db)
        try:
            summary = repo.get_telemetry_summary()
            assert len(summary) == drone_count
            fts_hits = repo.search_fts("sedan", property_id="PROP-ALPHA", limit=50)
            assert len(fts_hits) > 0
            alerts = repo.query_alerts(property_id="PROP-ALPHA")
            assert all(len(a["supporting_frame_ids"]) >= 1 for a in alerts)
        finally:
            db.close()
