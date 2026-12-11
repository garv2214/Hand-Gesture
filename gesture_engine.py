"""
VisionAI Gesture Engine v2.5
Biomechanical 21-landmark hand gesture classifier featuring:
- Scale- and position-invariant palm normalization
- 3D interior joint flexion angles (MCP, PIP, DIP, CMC/IP)
- Adaptive velocity-aware landmark smoothing (One-Euro / dynamic EMA)
- Continuous per-digit extension scoring & probabilistic gesture confidence
- Dynamic horizontal swipe burst detection + rotation-invariant pointing
- Temporal hysteresis & sliding-window majority stabilization
"""

import math
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple
import numpy as np


GESTURE_LABELS: Dict[str, str] = {
    "pinch": "PINCH TO SELECT",
    "thumbs-up": "THUMBS UP TO CONFIRM",
    "palm": "PALM TO OPEN MENU",
    "fist": "FIST TO CLOSE APP",
    "swipe-left": "SWIPE LEFT FOR PREV",
    "swipe-right": "SWIPE RIGHT FOR NEXT",
    "peace": "GESTURE 2 (SIGNUP)",
    "neutral": "HAND TRACKED (IDLE)",
    "none": "NO HAND DETECTED",
}

HAND_STATES: Dict[str, str] = {
    "pinch": "PINCH/LOCKED",
    "thumbs-up": "THUMB/EXTENDED",
    "palm": "OPEN/EXTENDED",
    "fist": "CLOSED/FIST",
    "swipe-left": "VECTOR/LEFT",
    "swipe-right": "VECTOR/RIGHT",
    "peace": "DUAL/VECTOR",
    "neutral": "TRACKED/NEUTRAL",
    "none": "SEARCHING...",
}


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, val))


def _ramp(val: float, edge0: float, edge1: float) -> float:
    """Smooth linear ramp from 0 at edge0 to 1 at edge1."""
    if abs(edge1 - edge0) < 1e-6:
        return 1.0 if val >= edge1 else 0.0
    return _clamp((val - edge0) / (edge1 - edge0), 0.0, 1.0)


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle ABC in degrees (180 = straight bone chain, <90 = sharply flexed)."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_theta = _clamp(float(np.dot(v1, v2)) / (n1 * n2), -1.0, 1.0)
    return math.degrees(math.acos(cos_theta))


class GestureEngine:
    """
    Biomechanical Hand Gesture Kinematics & Classifier Engine.
    Compatible with both server-side OpenCV frames and browser-streamed landmarks.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.65,
        min_tracking_confidence: float = 0.65,
        aspect_ratio: float = 4.0 / 3.0,
    ):
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.aspect_ratio = aspect_ratio

        # Temporal smoothing & swipe history
        self.smoothed_pts: Optional[np.ndarray] = None
        self.prev_palm_center: Optional[np.ndarray] = None
        self.prev_time: float = time.time()
        self.palm_trace: Deque[Tuple[float, float, float]] = deque(maxlen=8)
        self.vote_window: Deque[str] = deque(maxlen=5)
        self.locked_gesture: str = "neutral"
        self.swipe_lock_until: float = 0.0
        self.active_swipe_gesture: str = "neutral"

        # Lazy MediaPipe instances for OpenCV mode
        self._mp_hands = None
        self._hands = None
        self._mp_draw = None

    def reset_state(self) -> None:
        self.smoothed_pts = None
        self.prev_palm_center = None
        self.palm_trace.clear()
        self.vote_window.clear()
        self.locked_gesture = "neutral"
        self.swipe_lock_until = 0.0

    def _init_mediapipe(self) -> None:
        """Lazy load MediaPipe for OpenCV server-side frame processing."""
        if self._hands is None:
            import mediapipe as mp
            self._mp_hands = mp.solutions.hands
            self._hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=1,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._mp_draw = mp.solutions.drawing_utils

    def _smooth_landmarks(self, raw_pts: np.ndarray, dt: float) -> np.ndarray:
        """Velocity-adaptive EMA (One-Euro inspired) to remove jitter without swipe lag."""
        if self.smoothed_pts is None or dt > 0.5:
            self.smoothed_pts = raw_pts.copy()
            return self.smoothed_pts

        motion = float(np.mean(np.linalg.norm(raw_pts[:, :2] - self.smoothed_pts[:, :2], axis=1)))
        speed = motion / max(dt, 1e-3)
        # Stationary hand -> alpha ~0.38 (strong de-jitter); fast motion -> alpha ~0.88 (low lag)
        alpha = _clamp(0.35 + speed * 0.45, 0.35, 0.90)
        self.smoothed_pts = alpha * raw_pts + (1.0 - alpha) * self.smoothed_pts
        return self.smoothed_pts

    def _compute_digit_kinematics(
        self, pts: np.ndarray, palm_center: np.ndarray, palm_scale: float
    ) -> Tuple[List[float], List[float]]:
        """
        Computes rotation- and scale-invariant extension scores [0..1] and mean joint angles
        for [Thumb, Index, Middle, Ring, Pinky].
        """
        wrist = pts[0]

        # --- Thumb (CMC=1, MCP=2, IP=3, TIP=4) ---
        thm_mcp_ang = _joint_angle_deg(pts[1], pts[2], pts[3])
        thm_ip_ang = _joint_angle_deg(pts[2], pts[3], pts[4])
        thm_straight = _ramp((thm_mcp_ang + thm_ip_ang) * 0.5, 128.0, 165.0)
        # Thumb abduction from index MCP (5) and pinky MCP (17)
        thm_idx_mcp_dist = float(np.linalg.norm(pts[4, :2] - pts[5, :2])) / palm_scale
        thm_pnk_mcp_dist = float(np.linalg.norm(pts[4, :2] - pts[17, :2])) / palm_scale
        thm_abduction = _ramp(thm_idx_mcp_dist, 0.38, 0.85) * 0.55 + _ramp(thm_pnk_mcp_dist, 0.75, 1.35) * 0.45
        thumb_ext = _clamp(0.45 * thm_straight + 0.55 * thm_abduction)

        extensions: List[float] = [thumb_ext]
        joint_angles: List[float] = [(thm_mcp_ang + thm_ip_ang) * 0.5]

        # --- Four Fingers: Index, Middle, Ring, Pinky ---
        chains = [
            (5, 6, 7, 8),
            (9, 10, 11, 12),
            (13, 14, 15, 16),
            (17, 18, 19, 20),
        ]
        for mcp_i, pip_i, dip_i, tip_i in chains:
            # Use 2.5D coordinates (isotropic X, Y, attenuated Z to resist noisy MediaPipe Z depth)
            p_mcp = np.array([pts[mcp_i, 0], pts[mcp_i, 1], pts[mcp_i, 2] * 0.35])
            p_pip = np.array([pts[pip_i, 0], pts[pip_i, 1], pts[pip_i, 2] * 0.35])
            p_dip = np.array([pts[dip_i, 0], pts[dip_i, 1], pts[dip_i, 2] * 0.35])
            p_tip = np.array([pts[tip_i, 0], pts[tip_i, 1], pts[tip_i, 2] * 0.35])

            pip_ang = _joint_angle_deg(p_mcp, p_pip, p_dip)
            dip_ang = _joint_angle_deg(p_pip, p_dip, p_tip)
            mean_ang = 0.65 * pip_ang + 0.35 * dip_ang

            # Radial extension from wrist & palm center (2D isotropic)
            tip_wrist = float(np.linalg.norm(pts[tip_i, :2] - wrist[:2]))
            pip_wrist = max(1e-4, float(np.linalg.norm(pts[pip_i, :2] - wrist[:2])))
            mcp_wrist = max(1e-4, float(np.linalg.norm(pts[mcp_i, :2] - wrist[:2])))
            tip_palm = float(np.linalg.norm(pts[tip_i, :2] - palm_center[:2])) / palm_scale

            radial_score = _ramp(tip_wrist / mcp_wrist, 1.05, 1.68)
            outward_score = _ramp(tip_wrist / pip_wrist, 0.96, 1.28)
            palm_clear_score = _ramp(tip_palm, 0.52, 1.08)
            angle_score = _ramp(mean_ang, 110.0, 162.0)

            ext = _clamp(
                0.42 * angle_score
                + 0.28 * radial_score
                + 0.15 * outward_score
                + 0.15 * palm_clear_score
            )
            extensions.append(ext)
            joint_angles.append(round(mean_ang, 1))

        return extensions, joint_angles

    def _detect_dynamic_swipe(self, now: float, palm_x: float, palm_y: float, palm_scale: float) -> Optional[str]:
        """Detects intentional horizontal hand sweep bursts with refractory cooldown."""
        self.palm_trace.append((now, palm_x, palm_y))
        if now < self.swipe_lock_until:
            return self.active_swipe_gesture if now < (self.swipe_lock_until - 0.25) else None

        if len(self.palm_trace) < 4:
            return None

        # Compare current palm position against ~140-240ms ago
        t_now, x_now, y_now = self.palm_trace[-1]
        for t_old, x_old, y_old in self.palm_trace:
            dt = t_now - t_old
            if 0.09 <= dt <= 0.28:
                dx = (x_now - x_old) / max(palm_scale, 0.08)
                dy = (y_now - y_old) / max(palm_scale, 0.08)
                speed_norm = abs(dx) / dt
                if abs(dx) > 0.85 and abs(dx) > 2.0 * abs(dy) and speed_norm > 4.2:
                    gesture = "swipe-right" if dx > 0 else "swipe-left"
                    self.active_swipe_gesture = gesture
                    self.swipe_lock_until = now + 0.65
                    self.palm_trace.clear()
                    return gesture
        return None

    def classify_landmarks(
        self,
        landmarks: List[Dict[str, float]],
        handedness: str = "Right",
        aspect_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Classifies gestures from 21 normalized landmarks [{x, y, z}, ...].
        Returns rich biomechanical telemetry and stabilized gesture recognition.
        """
        if not landmarks or len(landmarks) < 21:
            self.reset_state()
            return {
                "gesture": "none",
                "gesture_label": GESTURE_LABELS["none"],
                "confidence": 0.0,
                "velocity_mms": 0.0,
                "hand_state": HAND_STATES["none"],
                "finger_angles": [],
                "finger_extensions": [0, 0, 0, 0, 0],
                "active_hand": handedness.upper(),
                "metrics": {
                    "angle": 0.0,
                    "proximal": "0.0s",
                    "distal": "0.0s",
                    "pinch_aperture": 0.0,
                },
            }

        now = time.time()
        dt = max(now - self.prev_time, 0.001)
        self.prev_time = now

        ar = aspect_ratio if aspect_ratio and aspect_ratio > 0 else self.aspect_ratio
        raw_norm = np.array(
            [[lm["x"], lm["y"], lm.get("z", 0.0)] for lm in landmarks[:21]],
            dtype=np.float32,
        )
        smoothed_norm = self._smooth_landmarks(raw_norm, dt)

        # Convert into isotropic metric space so horizontal & vertical distances have 1:1 scale
        pts = smoothed_norm.copy()
        pts[:, 0] *= ar
        pts[:, 2] *= ar

        # Scale- and screen-position-invariant palm geometry
        palm_indices = [0, 5, 9, 13, 17]
        palm_center = np.mean(pts[palm_indices], axis=0)
        palm_len = float(np.linalg.norm(pts[9, :2] - pts[0, :2]))
        palm_wid = float(np.linalg.norm(pts[5, :2] - pts[17, :2]))
        palm_scale = max(0.05, 0.6 * palm_len + 0.4 * palm_wid)

        # Palm velocity (scale-normalized to approximate physical mm/s assuming ~85mm palm)
        velocity_mms = 0.0
        if self.prev_palm_center is not None and dt < 0.5:
            disp_norm = float(np.linalg.norm(palm_center[:2] - self.prev_palm_center[:2])) / palm_scale
            velocity_mms = min(999.0, disp_norm * 85.0 / dt)
        self.prev_palm_center = palm_center

        # Per-digit kinematics
        ext, joint_angles = self._compute_digit_kinematics(pts, palm_center, palm_scale)
        thm_ext, idx_ext, mid_ext, rng_ext, pnk_ext = ext
        curl = [1.0 - e for e in ext]
        _, idx_curl, mid_curl, rng_curl, pnk_curl = curl

        # Key normalized distances
        pinch_norm = float(np.linalg.norm(pts[4, :2] - pts[8, :2])) / palm_scale
        idx_tip_palm = float(np.linalg.norm(pts[8, :2] - palm_center[:2])) / palm_scale
        thm_tip_palm = float(np.linalg.norm(pts[4, :2] - palm_center[:2])) / palm_scale
        v_spread = float(np.linalg.norm(pts[8, :2] - pts[12, :2])) / palm_scale

        # Orientation angle (Wrist -> Index MCP/Tip vector)
        ref_vec = pts[8, :2] - pts[0, :2]
        angle_deg = (math.degrees(math.atan2(float(ref_vec[1]), float(ref_vec[0]))) + 90.0) % 360.0

        # --- Probabilistic Biomechanical Prototype Scoring ---
        scores: Dict[str, float] = {}

        # 1. FIST: All four fingers tightly curled into palm AND thumb not sticking high up
        four_finger_curl = 0.28 * idx_curl + 0.26 * mid_curl + 0.24 * rng_curl + 0.22 * pnk_curl
        thumb_up_vec = (pts[2, 1] - pts[4, 1]) / palm_scale  # positive when thumb points UP
        thumb_tucked = 1.0 - _ramp(thumb_up_vec, 0.48, 0.82) * _ramp(thm_ext, 0.55, 0.85)
        # Ensure it's not an open-aperture OK-pinch with middle/ring/pinky extended
        other_three_curled = (mid_curl + rng_curl + pnk_curl) / 3.0
        scores["fist"] = four_finger_curl * (0.35 + 0.65 * other_three_curled) * thumb_tucked

        # 2. PINCH: Thumb tip & index tip meet closely, distinct from a clenched fist
        # Hysteresis on pinch aperture so once locked, slightly wider aperture maintains lock
        pinch_tight_hi = 0.48 if self.locked_gesture == "pinch" else 0.39
        pinch_prox = 1.0 - _ramp(pinch_norm, 0.16, pinch_tight_hi)
        # Distinguish pinch from fist: either middle/ring/pinky are extended (OK sign)
        # OR index+thumb tips meet away from the palm core (precision pinch)
        other_three_ext = (mid_ext + rng_ext + pnk_ext) / 3.0
        tips_away_from_core = _ramp(0.5 * (idx_tip_palm + thm_tip_palm), 0.52, 0.82)
        not_clenched_fist = max(other_three_ext, tips_away_from_core * (1.0 - 0.5 * idx_curl))
        scores["pinch"] = pinch_prox * _clamp(0.25 + 0.95 * not_clenched_fist)

        # 3. THUMBS UP: Four fingers curled, thumb extended & pointing upward
        four_curled_gate = _ramp(four_finger_curl, 0.52, 0.82)
        thumb_upward = _ramp(thumb_up_vec, 0.38, 0.76)
        thumb_clear_of_palm = _ramp(thm_tip_palm, 0.62, 1.05)
        scores["thumbs-up"] = four_curled_gate * thumb_upward * (0.4 * thm_ext + 0.6 * thumb_clear_of_palm)

        # 4. OPEN PALM: All four fingers strongly extended, unpinched, steady
        four_ext_mean = 0.25 * (idx_ext + mid_ext + rng_ext + pnk_ext)
        min_four_ext = min(idx_ext, mid_ext, rng_ext, pnk_ext)
        unpinched = _ramp(pinch_norm, 0.42, 0.72)
        scores["palm"] = (
            _ramp(four_ext_mean, 0.65, 0.88)
            * _ramp(min_four_ext, 0.48, 0.75)
            * unpinched
            * (0.72 + 0.28 * thm_ext)
        )

        # 5. PEACE / TWO FINGERS: Index + Middle extended & spread, Ring + Pinky curled
        two_up = _ramp(min(idx_ext, mid_ext), 0.60, 0.85)
        two_down = _ramp(min(rng_curl, pnk_curl), 0.52, 0.82)
        spread_bonus = 0.75 + 0.25 * _ramp(v_spread, 0.22, 0.48)
        scores["peace"] = two_up * two_down * _ramp(pinch_norm, 0.36, 0.58) * spread_bonus

        # 6. DIRECTIONAL POINT / SWIPE (Rotation-invariant single-index pointing + dynamic sweep)
        only_index = (
            _ramp(idx_ext, 0.62, 0.86)
            * _ramp((mid_curl + rng_curl + pnk_curl) / 3.0, 0.55, 0.82)
            * _ramp(pinch_norm, 0.38, 0.60)
        )
        idx_dx = (pts[8, 0] - pts[5, 0]) / palm_scale
        wrist_dx = (pts[8, 0] - pts[0, 0]) / palm_scale
        horiz_dir = 0.65 * idx_dx + 0.35 * wrist_dx

        scores["swipe-left"] = only_index * _ramp(-horiz_dir, 0.18, 0.55)
        scores["swipe-right"] = only_index * _ramp(horiz_dir, 0.18, 0.55)

        # Dynamic horizontal motion burst check
        dynamic_swipe = self._detect_dynamic_swipe(now, float(palm_center[0]), float(palm_center[1]), palm_scale)
        if dynamic_swipe in ("swipe-left", "swipe-right"):
            scores[dynamic_swipe] = max(scores[dynamic_swipe], 0.94)

        # Hysteresis stability bonus for currently locked gesture
        if self.locked_gesture in scores:
            scores[self.locked_gesture] = min(1.0, scores[self.locked_gesture] + 0.07)

        best_gesture, best_score = max(scores.items(), key=lambda kv: kv[1])
        candidate = best_gesture if best_score >= 0.56 else "neutral"

        # Sliding-window majority vote to suppress 1-2 frame transition spikes
        if dynamic_swipe in ("swipe-left", "swipe-right"):
            self.vote_window.clear()
            self.locked_gesture = dynamic_swipe
            confidence = best_score
        else:
            self.vote_window.append(candidate)
            counts: Dict[str, int] = {}
            for g in self.vote_window:
                counts[g] = counts.get(g, 0) + 1
            majority_gesture, majority_count = max(counts.items(), key=lambda kv: kv[1])
            if majority_count >= 3:
                self.locked_gesture = majority_gesture
            confidence = scores.get(self.locked_gesture, best_score) if self.locked_gesture in scores else 0.75

        final_gesture = self.locked_gesture
        ext_pcts = [int(round(e * 100)) for e in ext]

        return {
            "gesture": final_gesture,
            "gesture_label": GESTURE_LABELS.get(final_gesture, final_gesture.upper()),
            "confidence": round(float(_clamp(confidence, 0.0, 0.995)), 3),
            "velocity_mms": round(velocity_mms, 1),
            "hand_state": HAND_STATES.get(final_gesture, "TRACKED"),
            "finger_angles": joint_angles,
            "finger_extensions": ext_pcts,
            "active_hand": handedness.upper(),
            "metrics": {
                "angle": round(angle_deg, 1),
                "proximal": f"{round(0.75 + pinch_norm * 0.85, 2)}s",
                "distal": f"{round(0.65 + palm_scale * 1.6, 2)}s",
                "pinch_aperture": round(pinch_norm, 3),
            },
        }

    def process_cv_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Processes OpenCV BGR image and returns annotated frame + telemetry dict."""
        self._init_mediapipe()
        import cv2

        h, w = frame.shape[:2]
        ar = float(w) / float(max(h, 1))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            handedness = "Right"
            if results.multi_handedness:
                handedness = results.multi_handedness[0].classification[0].label
            self._mp_draw.draw_landmarks(
                frame, hand_landmarks, self._mp_hands.HAND_CONNECTIONS
            )
            landmarks_list = [
                {"x": lm.x, "y": lm.y, "z": lm.z} for lm in hand_landmarks.landmark
            ]
            telemetry = self.classify_landmarks(
                landmarks_list, handedness=handedness, aspect_ratio=ar
            )
        else:
            telemetry = self.classify_landmarks([])

        return frame, telemetry
