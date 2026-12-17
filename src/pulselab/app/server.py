"""FastAPI + WebSocket local server for PulseLab live monitoring."""

from __future__ import annotations

import base64
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.websockets import WebSocketState

from pulselab.app.session import LiveSessionProcessor


class ModeIn(BaseModel):
    """Estimator mode switch request."""

    mode: Literal["classical", "neural"]


class FrameIn(BaseModel):
    """Single base64-encoded frame for HTTP fallback."""

    image: str
    ts: float | None = None


class CalibrationEntryIn(BaseModel):
    """Reference pulse oximeter reading submitted by user."""

    reference_bpm: float = Field(..., ge=25.0, le=240.0)
    camera_bpm: float | None = Field(default=None, ge=25.0, le=240.0)
    note: str = ""


def create_app(
    model_path: str | Path = "models/face_landmarker.task",
    frontend_dist: str | Path = "frontend/dist",
) -> FastAPI:
    """Create the local-only FastAPI application."""
    app = FastAPI(title="PulseLab Local API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    calibration_log: list[dict[str, Any]] = []
    processor_state: dict[str, LiveSessionProcessor | None] = {"proc": None}

    def get_processor() -> LiveSessionProcessor:
        if processor_state["proc"] is None:
            processor_state["proc"] = LiveSessionProcessor(model_path=model_path)
        return processor_state["proc"]

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "local_only": True,
            "notice": "Wellness estimate only, not a medical device.",
        }

    @app.get("/api/mesh-topology")
    def mesh_topology() -> dict[str, list[list[int]]]:
        tess = mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
        return {"edges": [[int(c.start), int(c.end)] for c in tess]}

    @app.get("/api/calibration")
    def get_calibration() -> list[dict[str, Any]]:
        return calibration_log

    @app.post("/api/calibration")
    def add_calibration(entry: CalibrationEntryIn) -> dict[str, Any]:
        err = (
            round(entry.camera_bpm - entry.reference_bpm, 2)
            if entry.camera_bpm is not None
            else None
        )
        record = {
            "id": len(calibration_log) + 1,
            "timestamp": datetime.now(UTC).isoformat(),
            "reference_bpm": entry.reference_bpm,
            "camera_bpm": entry.camera_bpm,
            "error_bpm": err,
            "note": entry.note,
        }
        calibration_log.append(record)
        return record

    @app.delete("/api/calibration")
    def clear_calibration() -> dict[str, str]:
        calibration_log.clear()
        return {"status": "cleared"}

    @app.post("/api/record/start")
    def start_record() -> dict[str, bool]:
        get_processor().start_recording()
        return {"recording": True}

    @app.post("/api/record/stop")
    def stop_record() -> dict[str, Any]:
        saved_path = get_processor().stop_recording()
        return {"recording": False, "saved_path": str(saved_path) if saved_path else None}

    @app.post("/api/mode")
    def set_mode(payload: ModeIn) -> dict[str, Any]:
        return get_processor().set_mode(payload.mode)

    @app.post("/api/frame")
    def process_frame_http(payload: FrameIn) -> dict[str, Any]:
        """HTTP fallback for browsers (e.g. iOS Safari) that block wss:// on self-signed certs."""
        data_url = payload.image
        ts_sec = float(payload.ts if payload.ts is not None else time.monotonic())
        b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"error": "invalid_frame"}
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return get_processor().process_frame(rgb, ts_sec=ts_sec)

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        proc = get_processor()
        proc.reset()
        try:
            while True:
                msg = await websocket.receive_json()
                data_url = msg.get("image", "")
                ts_sec = float(msg.get("ts", time.monotonic()))
                if "," in data_url:
                    _, b64 = data_url.split(",", 1)
                else:
                    b64 = data_url
                raw = base64.b64decode(b64)
                arr = np.frombuffer(raw, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                telemetry = proc.process_frame(rgb, ts_sec=ts_sec)
                if websocket.client_state != WebSocketState.CONNECTED:
                    break
                await websocket.send_json(telemetry)
        except (WebSocketDisconnect, RuntimeError):
            pass

    dist_dir = Path(frontend_dist)
    if dist_dir.exists():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app()
