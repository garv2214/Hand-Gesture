"""
Self-contained verification suite for backend/vision.
Run:  python -m backend.tests.test_vision   (from the project root)
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from backend.vision import (
    CoreGesture,
    KinematicGestureClassifier,
    KinematicState,
    OneEuroPoint2D,
    TouchpadZoneMapper,
)

Point = Tuple[float, float]


def make_pose(
    kind: str,
    cx: float = 0.5,
    cy: float = 0.55,
    scale: float = 1.0,
    tilt_deg: float = 0.0,
    aspect: float = 4.0 / 3.0,
) -> List[Dict[str, float]]:
    """Builds a synthetic 21-landmark hand in isotropic units, then converts to normalized camera coords."""
    s = 0.22 * scale  # palm length (wrist -> middle MCP) in isotropic units
    wrist: Point = (0.0, 0.0)
    mcp = {5: (-0.32, -0.95), 9: (0.0, -1.0), 13: (0.28, -0.95), 17: (0.52, -0.82)}
    pts: Dict[int, Point] = {0: wrist, **mcp}

    def extended(m: int, direction: Point, length: float = 0.95) -> None:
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

    # Thumb defaults: tucked across palm
    pts[1] = (-0.35, -0.25)
    pts[2] = (-0.42, -0.50)
    pts[3] = (-0.22, -0.68)
    pts[4] = (-0.02, -0.72)

    def thumb_out() -> None:
        pts[2] = (-0.48, -0.42)
        pts[3] = (-0.70, -0.58)
        pts[4] = (-0.92, -0.72)

    up = (0.0, -1.0)
    if kind == "index_point":
        extended(5, (-0.1, -1.0)); curled(9); curled(13); curled(17)
    elif kind == "victory":
        extended(5, (-0.3, -1.0)); extended(9, (0.15, -1.0)); curled(13); curled(17)
    elif kind == "open_palm":
        extended(5, (-0.25, -1.0)); extended(9, up); extended(13, (0.2, -1.0)); extended(17, (0.4, -1.0), 0.75)
        thumb_out()
    elif kind == "fist":
        curled(5); curled(9); curled(13); curled(17)
    elif kind == "thumbs_up":
        curled(5); curled(9); curled(13); curled(17)
        pts[2] = (-0.40, -0.55)
        pts[3] = (-0.42, -0.95)
        pts[4] = (-0.43, -1.35)
    elif kind == "pinch":
        extended(9, up); extended(13, (0.2, -1.0)); extended(17, (0.4, -1.0), 0.75)
        tip = (-0.55, -1.30)
        pts[6] = (-0.40, -1.35); pts[7] = (-0.52, -1.42); pts[8] = (tip[0] + 0.02, tip[1] - 0.02)
        pts[2] = (-0.55, -0.55); pts[3] = (-0.62, -0.95); pts[4] = (tip[0] - 0.02, tip[1] + 0.03)
    else:
        raise ValueError(kind)

    rad = math.radians(tilt_deg)
    c, sn = math.cos(rad), math.sin(rad)
    out: List[Dict[str, float]] = []
    for i in range(21):
        x, y = pts[i]
        rx, ry = x * c - y * sn, x * sn + y * c
        iso_x, iso_y = cx * aspect + rx * s, cy + 0.12 + ry * s
        out.append({"x": iso_x / aspect, "y": iso_y, "z": 0.0})
    return out


def run_frames(clf: KinematicGestureClassifier, pose: List[Dict[str, float]], n: int, t0: float = 0.0, dt: float = 1 / 30):
    res = None
    for i in range(n):
        res = clf.classify(pose, t0 + i * dt)
    return res


def test_gestures_scale_and_tilt() -> None:
    expected = {
        "index_point": (CoreGesture.INDEX_POINT, KinematicState.DRAW),
        "victory": (CoreGesture.VICTORY, KinematicState.HOVER),
        "pinch": (CoreGesture.PINCH, KinematicState.ERASE),
        "open_palm": (CoreGesture.OPEN_PALM, KinematicState.HOVER),
        "fist": (CoreGesture.FIST, KinematicState.IDLE),
        "thumbs_up": (CoreGesture.THUMBS_UP, KinematicState.IDLE),
    }
    variants = [
        {"scale": 1.0},
        {"scale": 0.45, "cx": 0.78, "cy": 0.62},   # far from camera, off-center
        {"scale": 1.6, "cx": 0.42, "cy": 0.45},    # very close to camera
        {"scale": 1.0, "tilt_deg": 18.0},          # rolled hand
    ]
    for kind, (g, st) in expected.items():
        for v in variants:
            if kind == "thumbs_up" and v.get("tilt_deg"):
                continue  # thumbs-up is defined relative to screen "up"
            clf = KinematicGestureClassifier()
            res = run_frames(clf, make_pose(kind, **v), 6)
            assert res is not None
            assert res.active_gesture == g, f"{kind} {v}: got {res.active_gesture} (cand={res.candidate_gesture}, p={res.probabilities})"
            assert res.state == st, f"{kind} {v}: state {res.state}"
    print("PASS  6 core gestures classified across scale 0.45x-1.6x, off-center and tilted hands")


def test_debounce_requires_four_frames() -> None:
    clf = KinematicGestureClassifier(debounce_frames=4)
    run_frames(clf, make_pose("index_point"), 6)
    assert clf.active_gesture == CoreGesture.INDEX_POINT
    victory = make_pose("victory")
    for i in range(3):
        r = clf.classify(victory, 1.0 + i / 30)
        assert r.active_gesture == CoreGesture.INDEX_POINT, f"switched early at frame {i + 1}"
    r = clf.classify(victory, 1.0 + 3 / 30)
    assert r.active_gesture == CoreGesture.VICTORY, "did not switch on 4th frame"

    # A single stray frame must not break the active state
    clf2 = KinematicGestureClassifier(debounce_frames=4)
    run_frames(clf2, make_pose("index_point"), 6)
    clf2.classify(make_pose("fist"), 2.0)
    r2 = clf2.classify(make_pose("index_point"), 2.04)
    assert r2.active_gesture == CoreGesture.INDEX_POINT
    print("PASS  N=4 consecutive-frame hysteresis (3 frames hold, 4th switches, stray frame ignored)")


def test_open_palm_hold_trigger() -> None:
    clf = KinematicGestureClassifier()
    palm = make_pose("open_palm")
    fired_at = None
    for i in range(60):
        r = clf.classify(palm, i / 30)
        if "OPEN_PALM_HOLD_COMPLETE" in r.events:
            fired_at = i / 30
    assert fired_at is not None, "palm hold never fired"
    assert 1.05 <= fired_at <= 1.25, f"palm hold fired at {fired_at:.2f}s"
    print(f"PASS  OPEN_PALM hold trigger fired once after {fired_at:.2f}s (1.0s hold after debounce)")


def test_one_euro_filter() -> None:
    import random

    rnd = random.Random(3)
    f = OneEuroPoint2D()
    # Stationary + 0.004 noise: output jitter must be strongly suppressed
    outs = [f.filter(0.5 + rnd.gauss(0, 0.004), 0.5 + rnd.gauss(0, 0.004), i / 30) for i in range(90)]
    xs = [o[0] for o in outs[30:]]
    mean = sum(xs) / len(xs)
    std = math.sqrt(sum((x - mean) ** 2 for x in xs) / len(xs))
    assert std < 0.0016, f"stationary jitter too high: {std:.5f}"

    # Fast linear stroke at 2.0 units/s: lag must stay small
    f2 = OneEuroPoint2D()
    lag = 0.0
    for i in range(30):
        t = i / 30
        true_x = 0.1 + 2.0 * t * 0.4
        sx, _ = f2.filter(true_x, 0.5, t)
        lag = true_x - sx
    assert lag < 0.03, f"fast-stroke lag too high: {lag:.4f}"
    print(f"PASS  One-Euro filter: stationary jitter std={std:.5f} (raw 0.004), fast-stroke lag={lag:.4f}")


def test_touchpad_mapper() -> None:
    m = TouchpadZoneMapper(margin_inset=0.15)
    assert m.map_point(0.15, 0.15) == (0.0, 0.0)
    assert m.map_point(0.85, 0.85) == (1.0, 1.0)
    x, y = m.map_point(0.5, 0.5)
    assert abs(x - 0.5) < 1e-9 and abs(y - 0.5) < 1e-9
    assert m.map_point(0.02, 0.99) == (0.0, 1.0)
    print("PASS  Active touchpad zone: 15% inset box maps to full 0..1 canvas")


def test_no_hand() -> None:
    clf = KinematicGestureClassifier()
    run_frames(clf, make_pose("index_point"), 6)
    r = clf.classify(None, 1.0)
    assert r.state == KinematicState.IDLE and not r.hand_present and "HAND_LOST" in r.events
    print("PASS  Hand loss resets state machine to IDLE")


if __name__ == "__main__":
    test_gestures_scale_and_tilt()
    test_debounce_requires_four_frames()
    test_open_palm_hold_trigger()
    test_one_euro_filter()
    test_touchpad_mapper()
    test_no_hand()
    print("ALL VISION TESTS PASSED")
