"""
VisionAI Backend Server (v2.6)
FastAPI + WebSocket server integrating:
- Cyberpunk Hand Gesture HUD & real-time biomechanical telemetry
- Air-Canvas 3D Cube & Geometric Shape Recognition Engine
- Persistent Shapes Vault API + Live WebSocket Dashboard Sync (/dashboard)
"""

import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Set
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from gesture_engine import GestureEngine
from shape_engine import ShapeEngine, SHAPE_LABELS, IS_3D_SHAPE

app = FastAPI(
    title="VisionAI Neural Kinematics & Spatial Shape Studio",
    description="Hand Gesture HUD, 3D Air-Sketch Shape Recognition & Creations Dashboard Backend",
    version="2.6.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = GestureEngine()
shape_engine = ShapeEngine()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VAULT_FILE = os.path.join(BASE_DIR, "shapes_vault.json")
dashboard_ws_clients: Set[WebSocket] = set()


def _load_vault() -> List[Dict[str, Any]]:
    if not os.path.exists(VAULT_FILE):
        return []
    try:
        with open(VAULT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_vault(items: List[Dict[str, Any]]) -> None:
    try:
        with open(VAULT_FILE, "w", encoding="utf-8") as f:
            json.dump(items[:120], f)
    except Exception:
        pass


async def _broadcast_vault_event(payload: Dict[str, Any]) -> None:
    stale: List[WebSocket] = []
    for ws in list(dashboard_ws_clients):
        try:
            await ws.send_json(payload)
        except Exception:
            stale.append(ws)
    for ws in stale:
        dashboard_ws_clients.discard(ws)


# --- Pydantic Data Models ---
class Landmark(BaseModel):
    x: float
    y: float
    z: Optional[float] = 0.0


class LandmarkRequest(BaseModel):
    landmarks: List[Landmark]
    handedness: Optional[str] = "Right"
    aspect_ratio: Optional[float] = 1.3333


class TerminalCommandRequest(BaseModel):
    command: str


class TerminalCommandResponse(BaseModel):
    status: str
    command: str
    output: List[str]
    active_selection: Optional[str] = None


class StrokePoint(BaseModel):
    x: float
    y: float


class RecognizeShapeRequest(BaseModel):
    strokes: List[List[StrokePoint]]
    auto_3d: Optional[bool] = False


class SaveShapeRequest(BaseModel):
    id: Optional[str] = None
    shape: Optional[str] = None
    label: Optional[str] = None
    is_3d: Optional[bool] = None
    confidence: Optional[float] = None
    color: Optional[str] = "#00f0ff"
    bbox: Optional[List[float]] = None
    strokes: List[List[StrokePoint]]
    auto_3d: Optional[bool] = False
    created_at: Optional[str] = None
    source: Optional[str] = "finger-air-canvas"


# --- REST API Endpoints ---
@app.get("/api/health")
async def health_check():
    """Health check endpoint for deployment monitoring."""
    return {
        "status": "online",
        "system": "VisionAI Spatial Air-Canvas & Gesture Engine",
        "version": "2.6.0",
        "gesture_mode": "ON",
        "supported_gestures": [
            "pinch", "thumbs-up", "palm", "fist", "swipe-left", "swipe-right", "peace", "neutral"
        ],
        "supported_shapes": list(SHAPE_LABELS.keys()),
    }


@app.post("/api/recognize")
async def recognize_landmarks(req: LandmarkRequest):
    """Classifies 21 hand landmarks and computes real-time kinematics."""
    landmarks_data = [{"x": lm.x, "y": lm.y, "z": lm.z or 0.0} for lm in req.landmarks]
    telemetry = engine.classify_landmarks(
        landmarks_data,
        handedness=req.handedness or "Right",
        aspect_ratio=req.aspect_ratio,
    )
    return JSONResponse(content=telemetry)


@app.post("/api/shapes/recognize")
async def recognize_drawn_shape(req: RecognizeShapeRequest):
    """Classifies freehand finger strokes into 2D/3D geometry (Cube, Pyramid, Sphere, Square, etc.)."""
    strokes_raw = [[{"x": p.x, "y": p.y} for p in st] for st in req.strokes]
    result = shape_engine.recognize_strokes(strokes_raw, auto_3d=bool(req.auto_3d))
    return JSONResponse(content=result)


@app.get("/api/shapes")
async def list_saved_shapes():
    """Returns all drawn shapes stored in the Creations Vault."""
    items = _load_vault()
    return JSONResponse(content={"shapes": items, "count": len(items)})


@app.post("/api/shapes")
async def save_drawn_shape(req: SaveShapeRequest):
    """Recognizes (if needed) and persists a newly drawn shape, pushing live to /dashboard."""
    strokes_raw = [[{"x": round(p.x, 4), "y": round(p.y, 4)} for p in st] for st in req.strokes if len(st) >= 2]
    recognized = shape_engine.recognize_strokes(strokes_raw, auto_3d=bool(req.auto_3d))

    shape_key = req.shape or recognized["shape"]
    record: Dict[str, Any] = {
        "id": req.id or f"shp_{uuid.uuid4().hex[:10]}",
        "shape": shape_key,
        "label": req.label or SHAPE_LABELS.get(shape_key, shape_key.upper()),
        "is_3d": req.is_3d if req.is_3d is not None else (shape_key in IS_3D_SHAPE),
        "confidence": req.confidence if req.confidence is not None else recognized["confidence"],
        "color": req.color or "#00f0ff",
        "bbox": req.bbox or recognized["bbox"],
        "stroke_count": len(strokes_raw),
        "segment_count": recognized["segment_count"],
        "strokes": strokes_raw,
        "source": req.source or "finger-air-canvas",
        "created_at": req.created_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    items = _load_vault()
    # Deduplicate by id if re-synced
    items = [it for it in items if it.get("id") != record["id"]]
    items.insert(0, record)
    _save_vault(items)

    await _broadcast_vault_event({"event": "shape_created", "shape": record})
    return JSONResponse(content=record)


@app.delete("/api/shapes/{shape_id}")
async def delete_saved_shape(shape_id: str):
    items = _load_vault()
    filtered = [it for it in items if it.get("id") != shape_id]
    if len(filtered) == len(items):
        raise HTTPException(status_code=404, detail="Shape not found")
    _save_vault(filtered)
    await _broadcast_vault_event({"event": "shape_deleted", "id": shape_id})
    return JSONResponse(content={"deleted": shape_id, "count": len(filtered)})


@app.delete("/api/shapes")
async def clear_all_shapes():
    _save_vault([])
    await _broadcast_vault_event({"event": "vault_cleared"})
    return JSONResponse(content={"cleared": True, "count": 0})


@app.post("/api/terminal/command", response_model=TerminalCommandResponse)
async def process_terminal_command(req: TerminalCommandRequest):
    """Processes terminal instructions triggered by gestures or user input."""
    raw_cmd = req.command.strip().upper()

    if "LOGIN" in raw_cmd or "GESTURE 1" in raw_cmd:
        return TerminalCommandResponse(
            status="SUCCESS",
            command="GESTURE 1 (LOGIN)",
            output=[
                "> Authenticating biometric token...",
                "> User profile identified: OPERATOR_ALPHA",
                "> SESSION INITIALIZED (SECURE CHANNEL)",
            ],
            active_selection="GESTURE 1 (LOGIN)",
        )
    elif "SIGNUP" in raw_cmd or "GESTURE 2" in raw_cmd:
        return TerminalCommandResponse(
            status="SUCCESS",
            command="GESTURE 2 (SIGNUP)",
            output=[
                "> Allocating new neural profile...",
                "> Hand telemetry calibrated (21 landmark vector)",
                "> OPERATOR REGISTERED SUCCESSFULLY",
            ],
            active_selection="GESTURE 2 (SIGNUP)",
        )
    elif "CONFIRMED" in raw_cmd or "THUMBS" in raw_cmd or "EXEC" in raw_cmd:
        return TerminalCommandResponse(
            status="SUCCESS",
            command="COMMAND CONFIRMED [EXEC]",
            output=[
                "> Command payload executed.",
                "> Neural engine state: SYNCHRONIZED",
            ],
            active_selection="COMMAND CONFIRMED [EXEC]",
        )
    elif "ABORT" in raw_cmd or "FIST" in raw_cmd or "CLOSE" in raw_cmd:
        return TerminalCommandResponse(
            status="ALERT",
            command="SESSION_TERMINATED",
            output=[
                "> EMERGENCY ABORT SIGNAL RECEIVED.",
                "> Resetting gesture cache...",
                "> Awaiting restart sequence...",
            ],
            active_selection="SESSION_TERMINATED",
        )
    elif "MENU" in raw_cmd or "PALM" in raw_cmd:
        return TerminalCommandResponse(
            status="INFO",
            command="OPEN MAIN_MENU.SH",
            output=[
                "> [1] TELEMETRY DIAGNOSTICS",
                "> [2] AIR-CANVAS 3D SHAPE STUDIO",
                "> [3] SHAPES VAULT (/dashboard)",
            ],
            active_selection="OPEN MAIN_MENU.SH",
        )
    else:
        return TerminalCommandResponse(
            status="OK",
            command=req.command,
            output=[f"> {req.command} - Executed without errors."],
            active_selection=req.command,
        )


# --- WebSockets ---
@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    await websocket.accept()
    ws_engine = GestureEngine()
    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)

            if "landmarks" in payload:
                landmarks = payload["landmarks"]
                handedness = payload.get("handedness", "Right")
                aspect_ratio = payload.get("aspect_ratio")
                result = ws_engine.classify_landmarks(
                    landmarks,
                    handedness=handedness,
                    aspect_ratio=aspect_ratio,
                )
                await websocket.send_json(result)
            elif "reset" in payload:
                ws_engine.reset_state()
                await websocket.send_json({"reset": True})
            elif "ping" in payload:
                await websocket.send_json({"pong": True, "time": payload["ping"]})
    except WebSocketDisconnect:
        pass
    except Exception:
        await websocket.close()


@app.websocket("/ws/shapes")
async def websocket_shapes_feed(websocket: WebSocket):
    """Real-time push channel for the Creations Dashboard."""
    await websocket.accept()
    dashboard_ws_clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        dashboard_ws_clients.discard(websocket)
    except Exception:
        dashboard_ws_clients.discard(websocket)


# --- Page Routes & Static Files ---
@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.get("/dashboard")
async def serve_dashboard():
    return FileResponse(os.path.join(BASE_DIR, "dashboard.html"))


app.mount("/", StaticFiles(directory=BASE_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    print(f"Starting VisionAI Spatial Studio & Dashboard on http://localhost:{port} ...")
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=True)
