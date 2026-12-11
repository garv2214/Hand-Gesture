"""
Scale-Invariant 21-Landmark Kinematic Gesture Classifier with N-Frame Hysteresis.

Pipeline per frame:
1. Ingest 21 3D landmarks (LM_00 wrist .. LM_20 pinky tip) in normalized camera space.
2. Convert to isotropic space (x, z scaled by the camera aspect ratio).
3. Normalize every distance by palm scale = distance(LM_00, LM_09), making the
   classifier invariant to the user's distance from the webcam.
4. Score 6 core gestures from joint angles + normalized radial distances.
5. Debounce: a new gesture must win N consecutive frames (default 4) before the
   active gesture / kinematic state transitions.
6. Emit discrete events (gesture enter, OPEN_PALM held >= 1.0s).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

LANDMARK_NAMES: List[str] = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
]

FINGER_CHAINS: List[tuple[int, int, int, int]] = [
    (5, 6, 7, 8),      # Index
    (9, 10, 11, 12),   # Middle
    (13, 14, 15, 16),  # Ring
    (17, 18, 19, 20),  # Pinky
]


class CoreGesture(str, Enum):
    INDEX_POINT = "INDEX_POINT"
    VICTORY = "VICTORY"
    PINCH = "PINCH"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    THUMBS_UP = "THUMBS_UP"
    NONE = "NONE"


class KinematicState(str, Enum):
    DRAW = "DRAW"
    HOVER = "HOVER"
    ERASE = "ERASE"
    IDLE = "IDLE"


GESTURE_TO_STATE: Dict[CoreGesture, KinematicState] = {
    CoreGesture.INDEX_POINT: KinematicState.DRAW,     # LM_08 stylus active
    CoreGesture.VICTORY: KinematicState.HOVER,        # Pen lifted
    CoreGesture.PINCH: KinematicState.ERASE,          # Precision eraser
    CoreGesture.OPEN_PALM: KinematicState.HOVER,      # Radial tool / clear trigger (hold 1.0s)
    CoreGesture.FIST: KinematicState.IDLE,            # Pause / lock canvas
    CoreGesture.THUMBS_UP: KinematicState.IDLE,       # Confirm / save snapshot
    CoreGesture.NONE: KinematicState.HOVER,           # Hand visible, no command
}

SCORED_GESTURES: List[CoreGesture] = [
    CoreGesture.INDEX_POINT,
    CoreGesture.VICTORY,
    CoreGesture.PINCH,
    CoreGesture.OPEN_PALM,
    CoreGesture.FIST,
    CoreGesture.THUMBS_UP,
]


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _ramp(v: float, e0: float, e1: float) -> float:
    """Linear ramp: 0 at e0, 1 at e1 (works for e0 > e1 as a descending ramp)."""
    if abs(e1 - e0) < 1e-9:
        return 1.0 if v >= e1 else 0.0
    return _clamp((v - e0) / (e1 - e0))


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle ABC in degrees (180 = straight chain)."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 180.0
    cos_t = _clamp(float(np.dot(v1, v2)) / (n1 * n2), -1.0, 1.0)
    return math.degrees(math.acos(cos_t))


@dataclass
class HandFeatures:
    """Scale-normalized biomechanical features for a single frame."""

    palm_scale: float
    finger_extension: List[float]   # [thumb, index, middle, ring, pinky] in [0, 1]
    pinch_ratio: float              # dist(LM_04, LM_08) / palm_scale
    pinch_core_distance: float      # dist(midpoint(LM_04, LM_08), palm_center) / palm_scale
    thumb_up_ratio: float           # (LM_02.y - LM_04.y) / palm_scale  (positive = thumb points up)
    thumb_above_fingers: float      # (min PIP y - LM_04.y) / palm_scale
    thumb_straightness: float       # [0, 1]


@dataclass
class ClassificationResult:
    active_gesture: CoreGesture
    candidate_gesture: CoreGesture
    state: KinematicState
    confidence: float
    probabilities: Dict[str, float]
    finger_extension: List[float]
    palm_scale: float
    pinch_ratio: float
    debounce_progress: float
    palm_hold_progress: float
    canvas_locked: bool
    hand_present: bool
    events: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "active_gesture": self.active_gesture.value,
            "candidate_gesture": self.candidate_gesture.value,
            "state": self.state.value,
            "confidence": round(self.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "finger_extension": [round(e, 4) for e in self.finger_extension],
            "palm_scale": round(self.palm_scale, 5),
            "pinch_ratio": round(self.pinch_ratio, 4),
            "debounce_progress": round(self.debounce_progress, 3),
            "palm_hold_progress": round(self.palm_hold_progress, 3),
            "canvas_locked": self.canvas_locked,
            "hand_present": self.hand_present,
            "events": list(self.events),
        }


class KinematicGestureClassifier:
    """
    Scale-invariant 6-gesture classifier with N-frame state hysteresis.

    Args:
        debounce_frames: consecutive frames a new gesture must win before transitioning.
        pinch_threshold: LM_04-LM_08 distance (in palm-scale units) that engages PINCH.
        pinch_release: looser release threshold while PINCH is active (hysteresis band).
        palm_hold_seconds: OPEN_PALM duration that fires the clear / radial trigger.
        min_score: minimum prototype score for a gesture to be a candidate.
    """

    def __init__(
        self,
        debounce_frames: int = 4,
        pinch_threshold: float = 0.25,
        pinch_release: float = 0.32,
        palm_hold_seconds: float = 1.0,
        min_score: float = 0.5,
    ) -> None:
        self.debounce_frames: int = max(1, int(debounce_frames))
        self.pinch_threshold: float = float(pinch_threshold)
        self.pinch_release: float = float(pinch_release)
        self.palm_hold_seconds: float = float(palm_hold_seconds)
        self.min_score: float = float(min_score)

        self._active: CoreGesture = CoreGesture.NONE
        self._pending: CoreGesture = CoreGesture.NONE
        self._pending_count: int = 0
        self._palm_hold_start: Optional[float] = None
        self._palm_hold_fired: bool = False
        self._bindings: Dict[CoreGesture, KinematicState] = dict(GESTURE_TO_STATE)

    # ------------------------------------------------------------------ state
    @property
    def active_gesture(self) -> CoreGesture:
        return self._active

    def reset(self) -> None:
        self._active = CoreGesture.NONE
        self._pending = CoreGesture.NONE
        self._pending_count = 0
        self._palm_hold_start = None
        self._palm_hold_fired = False

    def set_debounce_frames(self, frames: int) -> None:
        self.debounce_frames = max(1, min(30, int(frames)))

    def update_bindings(self, mapping: Mapping[str, str]) -> Dict[str, str]:
        """Updates gesture-to-kinematic-state bindings safely at runtime."""
        for gesture_key, state_key in mapping.items():
            try:
                g = CoreGesture(gesture_key)
                s = KinematicState(state_key)
            except ValueError:
                continue
            if g != CoreGesture.NONE:
                self._bindings[g] = s
        return {g.value: s.value for g, s in self._bindings.items() if g != CoreGesture.NONE}

    def get_bindings(self) -> Dict[str, str]:
        return {g.value: s.value for g, s in self._bindings.items() if g != CoreGesture.NONE}

    # --------------------------------------------------------------- features
    @staticmethod
    def to_isotropic(landmarks: Sequence[Mapping[str, float]], aspect_ratio: float) -> np.ndarray:
        """Converts 21 normalized landmarks into an isotropic (21, 3) array."""
        if len(landmarks) < 21:
            raise ValueError(f"Expected 21 landmarks, received {len(landmarks)}")
        ar = aspect_ratio if aspect_ratio and aspect_ratio > 0 else 4.0 / 3.0
        pts = np.array(
            [[float(lm["x"]) * ar, float(lm["y"]), float(lm.get("z", 0.0)) * ar] for lm in landmarks[:21]],
            dtype=np.float64,
        )
        return pts

    def extract_features(self, pts: np.ndarray) -> HandFeatures:
        # Palm scale = distance(LM_00, LM_09) per spec (2D: MediaPipe z is the least reliable axis)
        palm_scale = max(1e-4, float(np.linalg.norm(pts[9, :2] - pts[0, :2])))
        # 2.5D joint vectors: attenuate noisy depth so angles stay stable
        p = pts.copy()
        p[:, 2] *= 0.5
        wrist = p[0]

        # Thumb: straightness of CMC-MCP-IP-TIP + abduction away from middle MCP
        thumb_mcp_ang = _angle_deg(p[1], p[2], p[3])
        thumb_ip_ang = _angle_deg(p[2], p[3], p[4])
        thumb_straight = _ramp(0.5 * (thumb_mcp_ang + thumb_ip_ang), 135.0, 165.0)
        thumb_abduct = _ramp(float(np.linalg.norm(p[4, :2] - p[9, :2])) / palm_scale, 0.55, 0.85)
        thumb_ext = _clamp(0.35 * thumb_straight + 0.65 * thumb_abduct)

        extensions: List[float] = [thumb_ext]
        for mcp, pip, dip, tip in FINGER_CHAINS:
            pip_ang = _angle_deg(p[mcp], p[pip], p[dip])
            dip_ang = _angle_deg(p[pip], p[dip], p[tip])
            straight = _ramp(0.6 * pip_ang + 0.4 * dip_ang, 120.0, 165.0)
            tip_w = float(np.linalg.norm(p[tip, :2] - wrist[:2]))
            pip_w = max(1e-6, float(np.linalg.norm(p[pip, :2] - wrist[:2])))
            reach = _ramp(tip_w / pip_w, 1.0, 1.35)
            extensions.append(_clamp(0.55 * straight + 0.45 * reach))

        palm_center = np.mean(pts[[0, 5, 9, 13, 17], :2], axis=0)
        pinch_ratio = float(np.linalg.norm(pts[4, :2] - pts[8, :2])) / palm_scale
        mid_tips = 0.5 * (pts[4, :2] + pts[8, :2])
        pinch_core = float(np.linalg.norm(mid_tips - palm_center)) / palm_scale

        thumb_up_ratio = float(pts[2, 1] - pts[4, 1]) / palm_scale
        mean_pip_y = float(np.mean([pts[6, 1], pts[10, 1], pts[14, 1], pts[18, 1]]))
        thumb_above = (mean_pip_y - float(pts[4, 1])) / palm_scale

        return HandFeatures(
            palm_scale=palm_scale,
            finger_extension=extensions,
            pinch_ratio=pinch_ratio,
            pinch_core_distance=pinch_core,
            thumb_up_ratio=thumb_up_ratio,
            thumb_above_fingers=thumb_above,
            thumb_straightness=thumb_straight,
        )

    # ---------------------------------------------------------------- scoring
    def score_gestures(self, f: HandFeatures) -> Dict[CoreGesture, float]:
        thumb, idx, mid, rng, pnk = f.finger_extension
        c_idx, c_mid, c_rng, c_pnk = 1.0 - idx, 1.0 - mid, 1.0 - rng, 1.0 - pnk

        # PINCH: LM_04-LM_08 < 0.25 palm scale (looser release while held) and tips away from palm core
        threshold = self.pinch_release if self._active == CoreGesture.PINCH else self.pinch_threshold
        if f.pinch_ratio < threshold and f.pinch_core_distance > 0.55:
            pinch = 0.8 + 0.2 * (1.0 - f.pinch_ratio / threshold)
        else:
            pinch = 0.0
        not_pinch = 1.0 - (1.0 if pinch > 0.0 else 0.0)

        curl4_mean = 0.25 * (c_idx + c_mid + c_rng + c_pnk)
        curl4 = curl4_mean * _ramp(min(c_idx, c_mid, c_rng, c_pnk), 0.4, 0.7)
        thumb_up_factor = (
            _ramp(f.thumb_up_ratio, 0.45, 0.8)
            * _ramp(f.thumb_above_fingers, -0.10, 0.12)
            * _ramp(f.thumb_straightness, 0.4, 0.8)
        )

        scores: Dict[CoreGesture, float] = {
            CoreGesture.PINCH: pinch,
            CoreGesture.INDEX_POINT: (
                _ramp(idx, 0.55, 0.8) * _ramp((c_mid + c_rng + c_pnk) / 3.0, 0.55, 0.8) * not_pinch
            ),
            CoreGesture.VICTORY: (
                _ramp(min(idx, mid), 0.55, 0.8) * _ramp(min(c_rng, c_pnk), 0.5, 0.75) * not_pinch
            ),
            CoreGesture.OPEN_PALM: (
                _ramp(min(idx, mid, rng, pnk), 0.55, 0.8) * _ramp(thumb, 0.45, 0.75) * not_pinch
            ),
            CoreGesture.THUMBS_UP: curl4 * thumb_up_factor,
            CoreGesture.FIST: curl4 * (1.0 - thumb_up_factor) * not_pinch,
        }
        return scores

    # ----------------------------------------------------------------- update
    def classify(
        self,
        landmarks: Optional[Sequence[Mapping[str, float]]],
        timestamp: float,
        aspect_ratio: float = 4.0 / 3.0,
    ) -> ClassificationResult:
        """Classifies one frame and advances the debounced state machine."""
        if not landmarks or len(landmarks) < 21:
            had_hand = self._active != CoreGesture.NONE or self._pending_count > 0
            self.reset()
            return ClassificationResult(
                active_gesture=CoreGesture.NONE,
                candidate_gesture=CoreGesture.NONE,
                state=KinematicState.IDLE,
                confidence=0.0,
                probabilities={g.value: 0.0 for g in SCORED_GESTURES},
                finger_extension=[0.0] * 5,
                palm_scale=0.0,
                pinch_ratio=0.0,
                debounce_progress=0.0,
                palm_hold_progress=0.0,
                canvas_locked=False,
                hand_present=False,
                events=["HAND_LOST"] if had_hand else [],
            )

        pts = self.to_isotropic(landmarks, aspect_ratio)
        feats = self.extract_features(pts)
        scores = self.score_gestures(feats)

        best_gesture = max(scores, key=lambda g: scores[g])
        best_score = scores[best_gesture]
        candidate = best_gesture if best_score >= self.min_score else CoreGesture.NONE

        events: List[str] = []

        # ---- N-frame hysteresis / debounce
        if candidate == self._active:
            self._pending = candidate
            self._pending_count = 0
        elif candidate == self._pending:
            self._pending_count += 1
        else:
            self._pending = candidate
            self._pending_count = 1

        if candidate != self._active and self._pending_count >= self.debounce_frames:
            previous = self._active
            self._active = candidate
            self._pending_count = 0
            events.append(f"GESTURE_ENTER:{candidate.value}")
            if previous != CoreGesture.NONE:
                events.append(f"GESTURE_EXIT:{previous.value}")

        debounce_progress = (
            1.0 if candidate == self._active else _clamp(self._pending_count / self.debounce_frames)
        )

        # ---- OPEN_PALM 1.0s hold trigger
        palm_hold_progress = 0.0
        if self._active == CoreGesture.OPEN_PALM:
            if self._palm_hold_start is None:
                self._palm_hold_start = timestamp
                self._palm_hold_fired = False
            palm_hold_progress = _clamp((timestamp - self._palm_hold_start) / max(self.palm_hold_seconds, 1e-3))
            if palm_hold_progress >= 1.0 and not self._palm_hold_fired:
                self._palm_hold_fired = True
                events.append("OPEN_PALM_HOLD_COMPLETE")
        else:
            self._palm_hold_start = None
            self._palm_hold_fired = False

        # ---- Normalized probability distribution (NONE absorbs residual mass)
        total = sum(scores.values())
        none_mass = max(0.0, 1.0 - best_score)
        denom = max(1e-9, total + none_mass)
        probabilities: Dict[str, float] = {g.value: scores[g] / denom for g in SCORED_GESTURES}
        probabilities[CoreGesture.NONE.value] = none_mass / denom

        active_score = scores.get(self._active, 0.0) if self._active != CoreGesture.NONE else none_mass
        confidence = _clamp(active_score)

        return ClassificationResult(
            active_gesture=self._active,
            candidate_gesture=candidate,
            state=self._bindings.get(self._active, GESTURE_TO_STATE[self._active]),
            confidence=confidence,
            probabilities=probabilities,
            finger_extension=feats.finger_extension,
            palm_scale=feats.palm_scale,
            pinch_ratio=feats.pinch_ratio,
            debounce_progress=debounce_progress,
            palm_hold_progress=palm_hold_progress,
            canvas_locked=self._active == CoreGesture.FIST,
            hand_present=True,
            events=events,
        )
