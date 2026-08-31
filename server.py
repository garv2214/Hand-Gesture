"""
VisionAI Backend Server
FastAPI + WebSocket server integrating the Cyberpunk Hand Gesture HUD
with real-time gesture telemetry, terminal state machine, and API endpoints.
"""

import os
import json
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from gesture_engine import GestureEngine

app = FastAPI(
    title="VisionAI Hand Gesture Recognition HUD",
    description="Cyberpunk HUD Telemetry & Gesture Recognition Backend",
    version="1.0.0"
)

# Enable CORS for broad compatibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = GestureEngine()

# --- Pydantic Data Models ---
class Landmark(BaseModel):
    x: float
    y: float
    z: Optional[float] = 0.0

class LandmarkRequest(BaseModel):
    landmarks: List[Landmark]
    handedness: Optional[str] = "Right"

class TerminalCommandRequest(BaseModel):
    command: str

class TerminalCommandResponse(BaseModel):
    status: str
    command: str
    output: List[str]
    active_selection: Optional[str] = None


# --- REST API Endpoints ---
@app.get("/api/health")
async def health_check():
    """Health check endpoint for deployment monitoring."""
    return {
        "status": "online",
        "system": "VisionAI Cyberpunk HUD Engine",
        "version": "1.0.0",
        "gesture_mode": "ON",
        "supported_gestures": [
            "pinch", "thumbs-up", "palm", "fist", "swipe-left", "swipe-right", "peace"
        ]
    }


@app.post("/api/recognize")
async def recognize_landmarks(req: LandmarkRequest):
    """Classifies 21 hand landmarks and computes real-time kinematics."""
    landmarks_data = [lm.dict() for lm in req.landmarks]
    telemetry = engine.classify_landmarks(landmarks_data, handedness=req.handedness)
    return JSONResponse(content=telemetry)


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
                "> SESSION INITIALIZED (SECURE CHANNEL)"
            ],
            active_selection="GESTURE 1 (LOGIN)"
        )
    elif "SIGNUP" in raw_cmd or "GESTURE 2" in raw_cmd:
        return TerminalCommandResponse(
            status="SUCCESS",
            command="GESTURE 2 (SIGNUP)",
            output=[
                "> Allocating new neural profile...",
                "> Hand telemetry calibrated (21 landmark vector)",
                "> OPERATOR REGISTERED SUCCESSFULLY"
            ],
            active_selection="GESTURE 2 (SIGNUP)"
        )
    elif "CONFIRMED" in raw_cmd or "THUMBS" in raw_cmd or "EXEC" in raw_cmd:
        return TerminalCommandResponse(
            status="SUCCESS",
            command="COMMAND CONFIRMED [EXEC]",
            output=[
                "> Command payload executed.",
                "> Neural engine state: SYNCHRONIZED"
            ],
            active_selection="COMMAND CONFIRMED [EXEC]"
        )
    elif "ABORT" in raw_cmd or "FIST" in raw_cmd or "CLOSE" in raw_cmd:
        return TerminalCommandResponse(
            status="ALERT",
            command="SESSION_TERMINATED",
            output=[
                "> EMERGENCY ABORT SIGNAL RECEIVED.",
                "> Resetting gesture cache...",
                "> Awaiting restart sequence..."
            ],
            active_selection="SESSION_TERMINATED"
        )
    elif "MENU" in raw_cmd or "PALM" in raw_cmd:
        return TerminalCommandResponse(
            status="INFO",
            command="OPEN MAIN_MENU.SH",
            output=[
                "> [1] TELEMETRY DIAGNOSTICS",
                "> [2] NEURAL RECALIBRATION",
                "> [3] RECEPTOR GAIN CONTROL"
            ],
            active_selection="OPEN MAIN_MENU.SH"
        )
    else:
        return TerminalCommandResponse(
            status="OK",
            command=req.command,
            output=[f"> {req.command} - Executed without errors."],
            active_selection=req.command
        )


# --- WebSocket for Real-time Streaming Telemetry ---
@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)

            if "landmarks" in payload:
                landmarks = payload["landmarks"]
                handedness = payload.get("handedness", "Right")
                result = engine.classify_landmarks(landmarks, handedness=handedness)
                await websocket.send_json(result)
            elif "ping" in payload:
                await websocket.send_json({"pong": True, "time": payload["ping"]})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        await websocket.close()


# --- Static Files & Root Route ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))

# Mount static directory for CSS, JS, Assets
app.mount("/", StaticFiles(directory=BASE_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    print(f"Starting VisionAI Backend on port {port}...")
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=True)
