import cv2
import importlib
import mediapipe as mp
import numpy as np
import streamlit as st
from typing import Any
from gesture_engine import GestureEngine

av = importlib.import_module("av")

try:
  _streamlit_webrtc = importlib.import_module("streamlit_webrtc")
except ModuleNotFoundError as exc:
  raise ModuleNotFoundError(
    "Missing dependency: install it with 'pip install streamlit-webrtc'."
  ) from exc

WebRtcMode = _streamlit_webrtc.WebRtcMode
webrtc_streamer = _streamlit_webrtc.webrtc_streamer

# --- Page Configuration ---
st.set_page_config(
    page_title="VisionAI | Hand Gesture Engine",
    page_icon="🖐️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for Aesthetic Dark Mode & Cards ---
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: #ffffff; }
    .stMetric { background-color: #161b22; padding: 15px; border-radius: 10px; border: 1px solid #30363d; }
    .gesture-card {
        background: linear-gradient(135deg, #1f6feb 0%, #8957e5 100%);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        color: white;
        font-size: 24px;
        font-weight: bold;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)


# --- Hand Gesture Recognizer Class (Optimized) ---
class HandGestureRecognizer:

  def __init__(self):
    self.mp_hands = mp.solutions.hands
    self.hands = self.mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.65,
    )
    self.mp_draw = mp.solutions.drawing_utils
    self.engine = GestureEngine()

  def recognize_gesture(self, hand_landmarks, aspect_ratio: float = 4.0 / 3.0) -> str:
    landmarks = [
        {"x": lm.x, "y": lm.y, "z": lm.z} for lm in hand_landmarks.landmark
    ]
    res = self.engine.classify_landmarks(landmarks, aspect_ratio=aspect_ratio)
    names = {
        "pinch": "Pinch (Select)",
        "thumbs-up": "Thumbs Up",
        "palm": "Open Hand",
        "fist": "Fist",
        "swipe-left": "Point / Swipe Left",
        "swipe-right": "Point / Swipe Right",
        "peace": "Peace Sign",
        "neutral": "Neutral / Tracked",
    }
    return names.get(res["gesture"], res["gesture_label"])


# --- Sidebar Design ---
st.sidebar.title("🎛️ Control Panel")
st.sidebar.markdown("Configure your computer vision pipeline parameters.")
confidence = st.sidebar.slider("Detection Confidence", 0.1, 1.0, 0.7, 0.05)
model_mode = st.sidebar.selectbox(
    "Model Performance Mode", ["Fast (Complexity 0)", "Accurate"]
)
st.sidebar.markdown("---")
st.sidebar.info(
    "Developed with Python, OpenCV, & MediaPipe. Optimized for Apple Silicon"
    " M1."
)

# --- Main Dashboard Header ---
st.title("🖐️ Real-Time Hand Gesture Intelligence")
st.markdown(
    "A production-grade computer vision pipeline tracking hand kinematics"
    " instantly in your browser."
)

# Initialize Session State for tracking current gesture
if "current_gesture" not in st.session_state:
  st.session_state.current_gesture = "Waiting for hand..."

# --- Layout Grid ---
col_video, col_metrics = st.columns([2, 1])

recognizer = HandGestureRecognizer()


# Video Processor Class for Streamlit-WebRTC
class GestureProcessor:

  def recv(self, frame: Any) -> Any:
    img = frame.to_ndarray(format="bgr24")

    # Flip image horizontally for natural mirror feel
    img = cv2.flip(img, 1)
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = recognizer.hands.process(rgb_img)

    detected_text = "No Hand Detected"
    if results.multi_hand_landmarks:
      for hand_landmarks in results.multi_hand_landmarks:
        recognizer.mp_draw.draw_landmarks(
            img, hand_landmarks, recognizer.mp_hands.HAND_CONNECTIONS
        )
        detected_text = recognizer.recognize_gesture(hand_landmarks)

    st.session_state.current_gesture = detected_text

    # Draw visual text on the video feed stream
    cv2.putText(
        img,
        f"State: {detected_text}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 120),
        2,
        cv2.LINE_AA,
    )
    return av.VideoFrame.from_ndarray(img, format="bgr24")


with col_video:
  st.markdown("### 📷 Live Camera Feed")
  webrtc_streamer(
      key="gesture-recognition",
      mode=WebRtcMode.SENDRECV,
      rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
      video_processor_factory=GestureProcessor,
      media_stream_constraints={"video": True, "audio": False},
      async_processing=True,
  )

with col_metrics:
  st.markdown("### 📊 Real-Time Analytics")

  # Dynamic Gesture Card Display
  st.markdown(
      f"""
        <div class="gesture-card">
            <span style="font-size: 14px; opacity: 0.8;">DETECTED GESTURE</span><br>
            {st.session_state.current_gesture}
        </div>
    """,
      unsafe_allow_html=True,
  )

  st.metric(label="Hardware Accelerator", value="Apple M1 Neural Engine")
  st.metric(label="Inference Framework", value="MediaPipe Hands v0.10+")
  st.metric(label="Pipeline Resolution", value="Native HD Feed")

  if st.button("🔄 Reset Recognizer State"):
    st.session_state.current_gesture = "Waiting for hand..."
    st.rerun()