"""Integration smoke: run.py --synthetic completes <60s and meets G3 (revised)."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_smoke_synthetic_run():
    artifacts = ROOT / "artifacts"
    if (artifacts / "metrics.json").exists():
        (artifacts / "metrics.json").unlink()
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(ROOT / "run.py"), "--synthetic"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"run.py exit={proc.returncode}\nSTDERR:\n{proc.stderr}"
    assert elapsed < 60, f"smoke {elapsed:.1f}s exceeds G2 60s"
    metrics_path = artifacts / "metrics.json"
    assert metrics_path.exists()
    with open(metrics_path) as f:
        m = json.load(f)
    assert "rmse_zones_m" in m
    assert m["rmse_zones_m"]["near"]["rmse_m"] < 0.5
    assert m["bev_near_zone_coverage"] > 0.001


def test_smoke_real_dry_run(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "run.py"),
         "--real", "--dry-run",
         "--mastcamz", str(tmp_path / "no_m"),
         "--hirise", str(tmp_path / "no_h")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"dry-run exit={proc.returncode}\nSTDERR:\n{proc.stderr}"
    assert "Missing input dirs" in (proc.stdout + proc.stderr)
