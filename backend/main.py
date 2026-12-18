"""
hand.ai // AIR-CANVAS — FastAPI Backend & Real-Time Telemetry Stream.

Serves the 3-column Air-Canvas frontend from `frontend/` and streams
scale-invariant kinematic classification + One-Euro smoothed cursor telemetry
over `/ws/telemetry` at 30+ FPS.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.vision import (
    CoreGesture,
    DrawingRecognizer,
    KinematicGestureClassifier,
    LANDMARK_NAMES,
    OneEuroPoint2D,
    TouchpadZoneMapper,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

app = FastAPI(
    title="hand.ai // AIR-CANVAS",
    description="Real-time 21-landmark kinematic hand gesture air-canvas & telemetry backend",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: float = 0.0


class FrameRequest(BaseModel):
    landmarks: List[LandmarkPoint] = Field(..., min_length=21, max_length=21)
    handedness: str = "RIGHT"
    aspect_ratio: float = 4.0 / 3.0


class StrokePoint(BaseModel):
    x: float
    y: float


class RecognizeDrawingRequest(BaseModel):
    strokes: List[List[StrokePoint]]
    mode: str = "auto"
    aspect_ratio: float = 1.0


_drawing_recognizer = DrawingRecognizer()


# ---------------------------------------------------------------------------
# Per-Connection Telemetry Pipeline
# ---------------------------------------------------------------------------
class TelemetrySession:
    """Encapsulates per-client One-Euro smoother, touchpad mapper, and debounced classifier."""

    def __init__(self) -> None:
        self.classifier = KinematicGestureClassifier(
            debounce_frames=4,
            pinch_threshold=0.25,
            pinch_release=0.32,
            palm_hold_seconds=1.0,
        )
        self.smoother = OneEuroPoint2D(min_cutoff=1.2, beta=6.0, d_cutoff=1.0)
        self.touchpad = TouchpadZoneMapper(margin_inset=0.15)
        self._last_frame_ts: Optional[float] = None
        self._ema_fps: float = 30.0

    def reset(self) -> None:
        self.classifier.reset()
        self.smoother.reset()
        self._last_frame_ts = None

    def apply_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        if "min_cutoff" in cfg or "beta" in cfg or "d_cutoff" in cfg:
            self.smoother.configure(
                min_cutoff=cfg.get("min_cutoff"),
                beta=cfg.get("beta"),
                d_cutoff=cfg.get("d_cutoff"),
            )
        if "margin_inset" in cfg:
            self.touchpad.set_margin(float(cfg["margin_inset"]))
        if "debounce_frames" in cfg:
            self.classifier.set_debounce_frames(int(cfg["debounce_frames"]))
        if isinstance(cfg.get("bindings"), dict):
            self.classifier.update_bindings(cfg["bindings"])

        return {
            "type": "config_ack",
            "min_cutoff": self.smoother._fx.min_cutoff,
            "beta": self.smoother._fx.beta,
            "d_cutoff": self.smoother._fx.d_cutoff,
            "margin_inset": self.touchpad.margin_inset,
            "debounce_frames": self.classifier.debounce_frames,
            "bindings": self.classifier.get_bindings(),
        }

    def process_frame(
        self,
        landmarks: Optional[List[Dict[str, float]]],
        handedness: str = "RIGHT",
        aspect_ratio: float = 4.0 / 3.0,
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        now = float(timestamp) if timestamp is not None else time.perf_counter()

        if self._last_frame_ts is not None:
            dt = max(1e-4, now - self._last_frame_ts)
            inst_fps = min(120.0, 1.0 / dt)
            self._ema_fps = 0.25 * inst_fps + 0.75 * self._ema_fps
        self._last_frame_ts = now

        result = self.classifier.classify(landmarks, timestamp=now, aspect_ratio=aspect_ratio)

        if landmarks and len(landmarks) >= 21:
            lm8 = landmarks[8]
            mapped_x, mapped_y = self.touchpad.map_point(lm8["x"], lm8["y"])
            smooth_x, smooth_y = self.smoother.filter(mapped_x, mapped_y, now)
            raw_cursor = {"x": round(mapped_x, 5), "y": round(mapped_y, 5)}
            smoothed_cursor = {"x": round(smooth_x, 5), "y": round(smooth_y, 5)}
            norm_landmarks = [
                {
                    "id": f"LM_{i:02d}",
                    "name": LANDMARK_NAMES[i],
                    "x": round(float(lm["x"]), 5),
                    "y": round(float(lm["y"]), 5),
                    "z": round(float(lm.get("z", 0.0)), 5),
                }
                for i, lm in enumerate(landmarks[:21])
            ]
        else:
            self.smoother.reset()
            raw_cursor = {"x": 0.5, "y": 0.5}
            smoothed_cursor = {"x": 0.5, "y": 0.5}
            norm_landmarks = []

        latency_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "type": "telemetry",
            "fps": round(self._ema_fps, 1),
            "latency_ms": round(latency_ms, 2),
            "active_gesture": result.active_gesture.value,
            "candidate_gesture": result.candidate_gesture.value,
            "confidence": round(result.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in result.probabilities.items()},
            "state": result.state.value,
            "handedness": handedness.upper() if result.hand_present else "NONE",
            "smoothed_cursor": smoothed_cursor,
            "raw_cursor": raw_cursor,
            "landmarks": norm_landmarks,
            "finger_extension": [round(e, 4) for e in result.finger_extension],
            "palm_scale": round(result.palm_scale, 5),
            "pinch_ratio": round(result.pinch_ratio, 4),
            "debounce_progress": round(result.debounce_progress, 3),
            "palm_hold_progress": round(result.palm_hold_progress, 3),
            "canvas_locked": result.canvas_locked,
            "hand_present": result.hand_present,
            "events": result.events,
            "touchpad_margin": round(self.touchpad.margin_inset, 3),
        }


# ---------------------------------------------------------------------------
# Simulated Hand Landmark Generator (for Server-Side Fallback Verification)
# ---------------------------------------------------------------------------
def build_simulated_landmarks(
    gesture: str,
    cx: float = 0.5,
    cy: float = 0.5,
    scale: float = 0.20,
    aspect: float = 4.0 / 3.0,
) -> List[Dict[str, float]]:
    """Generates a valid 21-point 3D hand pose with LM_08 anchored near (cx, cy)."""
    # Offset palm base so LM_08 lands near (cx, cy) during INDEX_POINT
    base_x = cx * aspect + 0.34 * scale
    base_y = cy + 1.85 * scale
    mcp = {5: (-0.32, -0.95), 9: (0.0, -1.0), 13: (0.28, -0.95), 17: (0.52, -0.82)}
    pts: Dict[int, tuple[float, float]] = {0: (0.0, 0.0), **mcp}

    def extended(m: int, direction: tuple[float, float], length: float = 0.95) -> None:
        bx, by = mcp[m]
        dx, dy = direction
        n = math.hypot(dx, dy)
        dx, dy = dx / n, dy / n
        for k, frac in zip((1, 2, 3), (0.42, 0.72, 1.0)):
            pts[m + k] = (bx + dx * length * frac, by + dy * length * frac)

    def curled(m: int) -> None:
        bx, by = mcp[m]
        pts[m + 1] = (bx, by - 0.35)
        pts[m + 2] = (bx + 0.02, by - 0.15)
        pts[m + 3] = (bx + 0.03, by + 0.12)

    pts[1] = (-0.35, -0.25)
    pts[2] = (-0.42, -0.50)
    pts[3] = (-0.22, -0.68)
    pts[4] = (-0.02, -0.72)

    g = gesture.upper()
    if g == CoreGesture.INDEX_POINT.value:
        extended(5, (-0.05, -1.0))
        curled(9)
        curled(13)
        curled(17)
    elif g == CoreGesture.VICTORY.value:
        extended(5, (-0.25, -1.0))
        extended(9, (0.18, -1.0))
        curled(13)
        curled(17)
    elif g == CoreGesture.PINCH.value:
        extended(9, (0.0, -1.0))
        extended(13, (0.2, -1.0))
        extended(17, (0.4, -1.0), 0.75)
        tip = (-0.42, -1.45)
        pts[6] = (-0.36, -1.30)
        pts[7] = (-0.40, -1.40)
        pts[8] = (tip[0] + 0.02, tip[1] - 0.02)
        pts[2] = (-0.50, -0.60)
        pts[3] = (-0.48, -1.05)
        pts[4] = (tip[0] - 0.02, tip[1] + 0.02)
    elif g == CoreGesture.OPEN_PALM.value:
        extended(5, (-0.25, -1.0))
        extended(9, (0.0, -1.0))
        extended(13, (0.2, -1.0))
        extended(17, (0.4, -1.0), 0.75)
        pts[2] = (-0.48, -0.42)
        pts[3] = (-0.70, -0.58)
        pts[4] = (-0.92, -0.72)
    elif g == CoreGesture.THUMBS_UP.value:
        curled(5)
        curled(9)
        curled(13)
        curled(17)
        pts[2] = (-0.40, -0.55)
        pts[3] = (-0.42, -0.95)
        pts[4] = (-0.43, -1.35)
    else:  # FIST
        curled(5)
        curled(9)
        curled(13)
        curled(17)

    out: List[Dict[str, float]] = []
    for i in range(21):
        px, py = pts[i]
        out.append(
            {
                "x": (base_x + px * scale) / aspect,
                "y": base_y + py * scale,
                "z": round(-0.02 * (i % 4), 4),
            }
        )
    return out


# ---------------------------------------------------------------------------
# REST Endpoints
# ---------------------------------------------------------------------------
_rest_session = TelemetrySession()


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "online",
        "project": "hand.ai // AIR-CANVAS",
        "version": "1.0.0",
        "gestures": [g.value for g in CoreGesture if g != CoreGesture.NONE],
        "debounce_frames": 4,
        "touchpad_margin": 0.15,
    }


@app.post("/api/classify")
async def classify_single_frame(req: FrameRequest) -> JSONResponse:
    lms = [{"x": p.x, "y": p.y, "z": p.z} for p in req.landmarks]
    packet = _rest_session.process_frame(
        lms,
        handedness=req.handedness,
        aspect_ratio=req.aspect_ratio,
    )
    return JSONResponse(content=packet)


@app.post("/api/recognize-drawing")
async def recognize_drawing(req: RecognizeDrawingRequest) -> JSONResponse:
    """Recognizes 3D shapes (cube, cuboid, cylinder, cone, pyramid, sphere), 2D shapes (circle, heart, ...), letters (A-Z), digits (0-9), and Roman numerals."""
    raw_strokes = [[{"x": p.x, "y": p.y} for p in st] for st in req.strokes if len(st) >= 2]
    result = _drawing_recognizer.recognize(
        raw_strokes,
        mode=req.mode or "auto",
        aspect_ratio=req.aspect_ratio or 1.0,
    )
    return JSONResponse(content=result)


# ---------------------------------------------------------------------------
# Real-Time WebSocket Telemetry Endpoint (/ws/telemetry)
# ---------------------------------------------------------------------------
@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket) -> None:
    await websocket.accept()
    session = TelemetrySession()

    # Send initial ready handshake with active configuration
    await websocket.send_json(
        {
            "type": "ready",
            "project": "hand.ai // AIR-CANVAS",
            "config": session.apply_config({}),
        }
    )

    try:
        while True:
            raw_text = await websocket.receive_text()
            payload = json.loads(raw_text)
            msg_type = payload.get("type", "frame")

            if msg_type == "config":
                ack = session.apply_config(payload)
                await websocket.send_json(ack)
                continue

            if msg_type == "reset":
                session.reset()
                await websocket.send_json({"type": "reset_ack"})
                continue

            if msg_type == "ping":
                await websocket.send_json({"type": "pong", "ts": payload.get("ts")})
                continue

            if msg_type == "simulate":
                gesture = str(payload.get("gesture", "INDEX_POINT"))
                cx = float(payload.get("x", 0.5))
                cy = float(payload.get("y", 0.5))
                ar = float(payload.get("aspect_ratio", 4.0 / 3.0))
                sim_lms = build_simulated_landmarks(gesture, cx=cx, cy=cy, aspect=ar)
                packet = session.process_frame(sim_lms, handedness="RIGHT", aspect_ratio=ar)
                await websocket.send_json(packet)
                continue

            # Standard landmark frame from MediaPipe Hands or browser virtual hand
            landmarks = payload.get("landmarks")
            handedness = str(payload.get("handedness", "RIGHT"))
            aspect_ratio = float(payload.get("aspect_ratio", 4.0 / 3.0))
            packet = session.process_frame(
                landmarks,
                handedness=handedness,
                aspect_ratio=aspect_ratio,
            )
            await websocket.send_json(packet)
    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Frontend Static Serving
# ---------------------------------------------------------------------------
@app.get("/")
async def serve_frontend_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
