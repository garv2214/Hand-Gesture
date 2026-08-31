# VisionAI | Cyberpunk Hand Gesture HUD

A real-time hand gesture recognition system with a futuristic Cyberpunk HUD frontend and a high-performance Python FastAPI backend.

![HUD Preview](https://raw.githubusercontent.com/garv2214/Hand-Gesture/main/preview.png)

## 🚀 Key Features

- **Futuristic Cyberpunk HUD**: Dark carbon aesthetic, glowing telemetry panels, neon skeletal overlays, and animated confidence meters.
- **Real-Time Hand Tracking**: Powered by MediaPipe Hands in the browser with 60 FPS hardware acceleration.
- **Kinematic Vector Engine**: Evaluates joint angles, proximal/distal flex values, palm radius, and hand velocity.
- **FastAPI + WebSocket Backend**: Real-time bi-directional telemetry streaming, REST command dispatcher, and health diagnostics.
- **Interactive Sci-Fi Terminal**: Executes commands triggered directly by hand gestures (e.g. Pinch to select, Thumbs Up to confirm, Fist to abort).
- **Deployment Ready**: Includes `Dockerfile`, `Procfile`, and CORS-enabled ASGI configuration for 1-click deployment on Render, Railway, Hugging Face Spaces, Fly.io, or Google Cloud Run.

---

## 🖐️ Supported Gestures & Mappings

| Gesture | Action | Description |
| :--- | :--- | :--- |
| 🤏 **Pinch** | `SELECT` | Chooses active highlighted item / Option 2 (Signup) |
| 👍 **Thumbs Up** | `CONFIRM` | Submits and executes current terminal command payload |
| ✋ **Open Palm** | `OPEN MENU` | Summons the diagnostics and application menu |
| ✊ **Clenched Fist**| `CLOSE APP` | Triggers emergency abort and resets session state |
| ⬅️ **Swipe Left** | `PREV` | Navigates to previous selection / Option 1 (Login) |
| ➡️ **Swipe Right**| `NEXT` | Navigates to next selection |

---

## 🛠️ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application Backend
```bash
python server.py
```
Open your browser at `http://localhost:8080` to experience the live HUD!

---

## 🚢 Deployment Options

- **Docker**:
  ```bash
  docker build -t hand-gesture-hud .
  docker run -p 8080:8080 hand-gesture-hud
  ```
- **Cloud Platforms (Render / Railway / Hugging Face Spaces)**:
  Uses the included `Procfile` and `requirements.txt` out of the box.

---

**Author**: Garv Sharma
