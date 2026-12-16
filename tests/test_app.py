"""Unit tests for Phase 3 physiology (HRV, respiration) and FastAPI endpoints."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from pulselab.app.physiology import compute_hrv_metrics, estimate_respiration_rate
from pulselab.app.server import create_app


def test_compute_hrv_metrics_regular_pulse() -> None:
    fps = 30.0
    t = np.arange(int(15 * fps)) / fps
    bvp = np.sin(2.0 * np.pi * 1.2 * t)  # steady 72 BPM
    hrv = compute_hrv_metrics(bvp, fps=fps)
    assert hrv["rmssd_ms"] is not None
    assert hrv["sdnn_ms"] is not None
    assert hrv["rmssd_ms"] < 25.0
    assert hrv["sdnn_ms"] < 25.0


def test_estimate_respiration_rate() -> None:
    fps = 30.0
    t = np.arange(int(20 * fps)) / fps
    # 15 breaths/min = 0.25 Hz
    resp = np.sin(2.0 * np.pi * 0.25 * t)
    rpm = estimate_respiration_rate(resp, fps=fps)
    assert rpm is not None
    assert abs(rpm - 15.0) < 1.5


def test_fastapi_health_and_calibration(tmp_path) -> None:
    app = create_app(frontend_dist=tmp_path / "nonexistent")
    client = TestClient(app)

    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["local_only"] is True

    post = client.post(
        "/api/calibration",
        json={"reference_bpm": 72.0, "camera_bpm": 74.5, "note": "resting"},
    )
    assert post.status_code == 200
    entry = post.json()
    assert entry["error_bpm"] == 2.5

    items = client.get("/api/calibration").json()
    assert len(items) == 1

    client.delete("/api/calibration")
    assert client.get("/api/calibration").json() == []
