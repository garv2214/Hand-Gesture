"""
hand.ai // Universal Air-Canvas Drawing Recognition Engine.

Recognizes freehand air-drawn strokes across five domains:
  1. 3D Solids:  Cube, Cuboid, Cylinder, Cone, Pyramid, Sphere
  2. 2D Shapes:  Circle, Oval, Heart, Square, Rectangle, Triangle, Diamond,
                 5-Point Star, Pentagon, Hexagon, Arrow, Line
  3. Letters:    A-Z (single & multi-stroke handwritten variants)
  4. Digits:     0-9 (single & multi-stroke handwritten variants)
  5. Roman:      Single symbols (I, V, X, L, C, D, M) & multi-character Roman
                 numerals (II, III, IV, VI, VII, VIII, IX, XII, XIV, XX, XL, ...)
                 with automatic decimal conversion.

Hybrid Architecture:
  - Spatial cluster segmentation for multi-glyph Roman numerals / numbers / words
  - Aspect-preserving dual-scale soft rasterization (24x24 fine + coarse)
  - 3x3x4 spatial oriented gradient (HOG) stroke direction descriptor
  - Dedicated geometric & topological analyzers for 3D solids (cube vs cuboid,
    cylinder, cone, pyramid, sphere), heart cleft/apex geometry, and closed polygons.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

GRID_SIZE = 24
ROMAN_REGEX = re.compile(
    r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$"
)
ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
ROMAN_CHARS = set(ROMAN_VALUES.keys())

IS_3D_SHAPES = {"cube", "cuboid", "cylinder", "cone", "pyramid", "sphere"}

SHAPE_LABELS: Dict[str, str] = {
    "cube": "3D CUBE",
    "cuboid": "3D CUBOID",
    "cylinder": "3D CYLINDER",
    "cone": "3D CONE",
    "pyramid": "3D PYRAMID",
    "sphere": "3D SPHERE",
    "circle": "CIRCLE",
    "oval": "OVAL",
    "heart": "HEART",
    "square": "SQUARE",
    "rectangle": "RECTANGLE",
    "triangle": "TRIANGLE",
    "diamond": "DIAMOND",
    "star": "5-POINT STAR",
    "pentagon": "PENTAGON",
    "hexagon": "HEXAGON",
    "arrow": "ARROW",
    "line": "LINE",
    "freehand": "FREEHAND SKETCH",
}


def roman_to_int(seq: str) -> Optional[int]:
    """Converts a strictly valid Roman numeral string (I..MMMCMXCIX) to int."""
    s = seq.strip().upper()
    if not s or not ROMAN_REGEX.match(s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        v = ROMAN_VALUES[ch]
        if v < prev:
            total -= v
        else:
            total += v
            prev = v
    return total if total > 0 else None


# ---------------------------------------------------------------------------
# Polyline Helpers & Geometry Utilities
# ---------------------------------------------------------------------------
def _arc_pts(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    deg0: float,
    deg1: float,
    steps: int = 24,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(steps + 1):
        a = math.radians(deg0 + (deg1 - deg0) * (i / steps))
        pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    return pts


def _poly_pts(vertices: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    return [(float(x), float(y)) for x, y in vertices]


def _heart_pts(scale_x: float = 1.0) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    steps = 48
    for i in range(steps + 1):
        t = 2.0 * math.pi * (i / steps)
        x = 16.0 * (math.sin(t) ** 3) * scale_x
        y = -(
            13.0 * math.cos(t)
            - 5.0 * math.cos(2.0 * t)
            - 2.0 * math.cos(3.0 * t)
            - math.cos(4.0 * t)
        )
        pts.append((0.5 + x / 38.0, 0.46 + y / 38.0))
    return pts


def _pt_seg_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-10:
        return float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / denom))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj))


def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    if len(points) <= 2:
        return points
    a, b = points[0], points[-1]
    max_d = -1.0
    idx = 0
    for i in range(1, len(points) - 1):
        d = _pt_seg_dist(points[i], a, b)
        if d > max_d:
            max_d = d
            idx = i
    if max_d > eps:
        left = _rdp(points[: idx + 1], eps)
        right = _rdp(points[idx:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([a, b])


def _segments_intersect(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> bool:
    def ccw(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
        return float((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]))

    if (
        np.linalg.norm(p1 - p3) < 1e-4
        or np.linalg.norm(p1 - p4) < 1e-4
        or np.linalg.norm(p2 - p3) < 1e-4
        or np.linalg.norm(p2 - p4) < 1e-4
    ):
        return False

    d1 = ccw(p1, p2, p3)
    d2 = ccw(p1, p2, p4)
    d3 = ccw(p3, p4, p1)
    d4 = ccw(p3, p4, p2)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def _interior_angles(poly: np.ndarray, closed: bool) -> List[float]:
    n = len(poly)
    if n < 3:
        return []
    pts = (
        poly[:-1]
        if (closed and np.linalg.norm(poly[0] - poly[-1]) < 1e-5)
        else poly
    )
    m = len(pts)
    if m < 3:
        return []
    angles: List[float] = []
    rng = range(m) if closed else range(1, m - 1)
    for i in rng:
        v1 = pts[(i - 1) % m] - pts[i]
        v2 = pts[(i + 1) % m] - pts[i]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 > 1e-6 and n2 > 1e-6:
            c = max(-1.0, min(1.0, float(np.dot(v1, v2)) / (n1 * n2)))
            angles.append(math.degrees(math.acos(c)))
    return angles


# ---------------------------------------------------------------------------
# Feature Extraction (Dual-Scale Soft Raster + 3x3x4 Oriented HOG)
# ---------------------------------------------------------------------------
_GRID_YX = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE].astype(np.float32)  # (2, G, G)
_GRID_Y = _GRID_YX[0]
_GRID_X = _GRID_YX[1]


@dataclass
class StrokeFeatures:
    fine: np.ndarray  # normalized 576-d
    coarse: np.ndarray  # normalized 576-d
    hog: np.ndarray  # normalized 36-d
    aspect: float
    stroke_count: int
    closed_loops: int


def _extract_features(strokes: List[np.ndarray]) -> StrokeFeatures:
    all_pts = np.vstack(strokes)
    min_xy = np.min(all_pts, axis=0)
    max_xy = np.max(all_pts, axis=0)
    w = max(1e-4, float(max_xy[0] - min_xy[0]))
    h = max(1e-4, float(max_xy[1] - min_xy[1]))
    span = max(w, h)
    aspect = w / h

    # Soft-aspect OCR normalization: keeps 1D vertical strokes (I, 1, |) thin and
    # wide shapes (cuboid, rectangle) wide, while expanding narrow handwritten glyphs (0.20..0.75)
    # so skinny letters/Roman numerals (X, V, A, H, E) fill the 24x24 grid cleanly.
    pad = 2.5
    inner = GRID_SIZE - 2.0 * pad
    cx = float(min_xy[0] + max_xy[0]) * 0.5
    cy = float(min_xy[1] + max_xy[1]) * 0.5
    scale_x = inner / span
    scale_y = inner / span
    if 0.20 <= aspect < 0.52:
        target_w = inner * (0.58 + 0.14 * (aspect - 0.20) / 0.32)
        scale_x = target_w / w
        scale_y = inner / h
    half_g = (GRID_SIZE - 1) * 0.5

    # Distance field to nearest stroke segment on 24x24 grid
    min_d2 = np.full((GRID_SIZE, GRID_SIZE), 1e9, dtype=np.float32)
    hog = np.zeros((3, 3, 4), dtype=np.float32)
    closed_loops = 0

    for st in strokes:
        g_pts = np.empty_like(st, dtype=np.float32)
        g_pts[:, 0] = (st[:, 0] - cx) * scale_x + half_g
        g_pts[:, 1] = (st[:, 1] - cy) * scale_y + half_g

        # Closure check per stroke
        st_len = float(np.sum(np.linalg.norm(np.diff(st, axis=0), axis=1)))
        if st_len > 0.35 * span:
            gap = float(np.linalg.norm(st[0] - st[-1]))
            if gap < 0.24 * span:
                closed_loops += 1

        for i in range(len(g_pts) - 1):
            ax, ay = float(g_pts[i, 0]), float(g_pts[i, 1])
            bx, by = float(g_pts[i + 1, 0]), float(g_pts[i + 1, 1])
            abx, aby = bx - ax, by - ay
            seg_len2 = abx * abx + aby * aby
            if seg_len2 < 1e-6:
                d2 = (_GRID_X - ax) ** 2 + (_GRID_Y - ay) ** 2
                np.minimum(min_d2, d2, out=min_d2)
                continue

            t = ((_GRID_X - ax) * abx + (_GRID_Y - ay) * aby) / seg_len2
            np.clip(t, 0.0, 1.0, out=t)
            px = ax + t * abx
            py = ay + t * aby
            d2 = (_GRID_X - px) ** 2 + (_GRID_Y - py) ** 2
            np.minimum(min_d2, d2, out=min_d2)

            # Accumulate 3x3x4 oriented segment energy (HOG)
            seg_len = math.sqrt(seg_len2)
            mx = (ax + bx) * 0.5
            my = (ay + by) * 0.5
            gx = min(2, max(0, int((mx - pad) / (inner / 3.0))))
            gy = min(2, max(0, int((my - pad) / (inner / 3.0))))
            ang = math.degrees(math.atan2(aby, abx)) % 180.0
            # Soft bin assignment across 4 bins: 0, 45, 90, 135
            bin_f = ang / 45.0
            b0 = int(math.floor(bin_f)) % 4
            b1 = (b0 + 1) % 4
            frac = bin_f - math.floor(bin_f)
            hog[gy, gx, b0] += seg_len * (1.0 - frac)
            hog[gy, gx, b1] += seg_len * frac

    fine_grid = np.exp(-min_d2 / (2.0 * 0.92 * 0.92)).ravel()
    coarse_grid = np.exp(-min_d2 / (2.0 * 1.95 * 1.95)).ravel()
    hog_vec = hog.ravel()

    fine_norm = float(np.linalg.norm(fine_grid))
    coarse_norm = float(np.linalg.norm(coarse_grid))
    hog_norm = float(np.linalg.norm(hog_vec))

    if fine_norm > 1e-6:
        fine_grid = fine_grid / fine_norm
    if coarse_norm > 1e-6:
        coarse_grid = coarse_grid / coarse_norm
    if hog_norm > 1e-6:
        hog_vec = hog_vec / hog_norm

    return StrokeFeatures(
        fine=fine_grid,
        coarse=coarse_grid,
        hog=hog_vec,
        aspect=aspect,
        stroke_count=len(strokes),
        closed_loops=closed_loops,
    )


# ---------------------------------------------------------------------------
# Comprehensive Multi-Variant Template Library
#   Letters (A-Z), Digits (0-9), Roman Symbols (I, V, X, L, C, D, M),
#   and 2D/3D Shapes (Cube, Cuboid, Cylinder, Cone, Pyramid, Sphere, Heart, ...)
# ---------------------------------------------------------------------------
@dataclass
class TemplateEntry:
    key: str
    category: str  # "shape3d" | "shape2d" | "letter" | "digit" | "roman"
    value: str
    label: str
    features: StrokeFeatures


def _build_template_specs() -> List[Tuple[str, str, str, str, List[List[Tuple[float, float]]]]]:
    """Returns (key, category, value, label, strokes) for all canonical variants."""
    specs: List[Tuple[str, str, str, str, List[List[Tuple[float, float]]]]] = []

    def add(key: str, cat: str, val: str, label: str, strokes: List[List[Tuple[float, float]]]) -> None:
        specs.append((key, cat, val, label, strokes))

    # ==================== DIGITS 0-9 ====================
    # 0 (tall oval)
    add("digit_0", "digit", "0", "DIGIT 0", [_arc_pts(0.5, 0.5, 0.28, 0.42, -90, 270, 32)])
    add("digit_0", "digit", "0", "DIGIT 0", [_arc_pts(0.5, 0.5, 0.24, 0.43, -90, 270, 32)])
    # 1 (vertical, flag, flag+base)
    add("digit_1", "digit", "1", "DIGIT 1", [_poly_pts([(0.5, 0.1), (0.5, 0.9)])])
    add("digit_1", "digit", "1", "DIGIT 1", [_poly_pts([(0.34, 0.24), (0.5, 0.1), (0.5, 0.9)])])
    add("digit_1", "digit", "1", "DIGIT 1", [_poly_pts([(0.32, 0.24), (0.5, 0.1), (0.5, 0.9)]), _poly_pts([(0.28, 0.9), (0.72, 0.9)])])
    # 2
    add("digit_2", "digit", "2", "DIGIT 2", [_arc_pts(0.5, 0.3, 0.24, 0.2, 195, 395, 18) + [(0.26, 0.88), (0.76, 0.88)]])
    add("digit_2", "digit", "2", "DIGIT 2", [_arc_pts(0.5, 0.28, 0.22, 0.18, 185, 385, 16) + [(0.3, 0.85), (0.75, 0.85)]])
    # 3
    add("digit_3", "digit", "3", "DIGIT 3", [_arc_pts(0.48, 0.3, 0.23, 0.2, 215, 450, 16) + _arc_pts(0.48, 0.7, 0.25, 0.2, -90, 145, 16)])
    add("digit_3", "digit", "3", "DIGIT 3", [_poly_pts([(0.26, 0.14), (0.72, 0.14), (0.48, 0.46)]) + _arc_pts(0.48, 0.69, 0.24, 0.21, -85, 145, 16)])
    # 4 (open & closed)
    add("digit_4", "digit", "4", "DIGIT 4", [_poly_pts([(0.64, 0.1), (0.24, 0.62), (0.78, 0.62)]), _poly_pts([(0.64, 0.1), (0.64, 0.9)])])
    add("digit_4", "digit", "4", "DIGIT 4", [_poly_pts([(0.3, 0.12), (0.26, 0.56), (0.76, 0.56)]), _poly_pts([(0.64, 0.12), (0.64, 0.9)])])
    # 5
    add("digit_5", "digit", "5", "DIGIT 5", [_poly_pts([(0.72, 0.12), (0.3, 0.12), (0.28, 0.45)]) + _arc_pts(0.49, 0.67, 0.25, 0.23, -110, 155, 18)])
    add("digit_5", "digit", "5", "DIGIT 5", [_poly_pts([(0.3, 0.12), (0.28, 0.46)]) + _arc_pts(0.49, 0.68, 0.24, 0.22, -110, 155, 18), _poly_pts([(0.3, 0.12), (0.74, 0.12)])])
    # 6
    add("digit_6", "digit", "6", "DIGIT 6", [_arc_pts(0.54, 0.42, 0.28, 0.34, -55, -185, 14) + _arc_pts(0.5, 0.68, 0.24, 0.22, 180, 540, 20)])
    # 7 (plain & crossed)
    add("digit_7", "digit", "7", "DIGIT 7", [_poly_pts([(0.24, 0.14), (0.76, 0.14), (0.4, 0.9)])])
    add("digit_7", "digit", "7", "DIGIT 7", [_poly_pts([(0.24, 0.14), (0.76, 0.14), (0.4, 0.9)]), _poly_pts([(0.36, 0.52), (0.68, 0.52)])])
    # 8
    add("digit_8", "digit", "8", "DIGIT 8", [_arc_pts(0.5, 0.31, 0.21, 0.19, 90, 450, 20), _arc_pts(0.5, 0.69, 0.24, 0.21, -90, 270, 20)])
    # 9 (straight stem & curved tail)
    add("digit_9", "digit", "9", "DIGIT 9", [_arc_pts(0.48, 0.32, 0.23, 0.2, 0, 360, 20), _poly_pts([(0.71, 0.32), (0.64, 0.9)])])
    add("digit_9", "digit", "9", "DIGIT 9", [_arc_pts(0.48, 0.32, 0.23, 0.2, 0, 360, 20), _poly_pts([(0.71, 0.32), (0.66, 0.76)]) + _arc_pts(0.48, 0.74, 0.18, 0.16, 0, 150, 10)])

    # ==================== LETTERS A-Z ====================
    add("letter_A", "letter", "A", "LETTER A", [_poly_pts([(0.2, 0.9), (0.5, 0.1), (0.8, 0.9)]), _poly_pts([(0.31, 0.62), (0.69, 0.62)])])
    add("letter_B", "letter", "B", "LETTER B", [_poly_pts([(0.26, 0.1), (0.26, 0.9)]), _poly_pts([(0.26, 0.1), (0.54, 0.1)]) + _arc_pts(0.54, 0.29, 0.2, 0.19, -90, 90, 14) + [(0.26, 0.48)], _poly_pts([(0.26, 0.48), (0.56, 0.48)]) + _arc_pts(0.56, 0.69, 0.22, 0.21, -90, 90, 14) + [(0.26, 0.9)]])
    add("letter_C", "letter", "C", "LETTER C", [_arc_pts(0.54, 0.5, 0.32, 0.4, -45, -315, 26)])
    add("letter_D", "letter", "D", "LETTER D", [_poly_pts([(0.26, 0.1), (0.26, 0.9)]), _poly_pts([(0.26, 0.1), (0.48, 0.1)]) + _arc_pts(0.48, 0.5, 0.28, 0.4, -90, 90, 20) + [(0.26, 0.9)]])
    add("letter_E", "letter", "E", "LETTER E", [_poly_pts([(0.74, 0.12), (0.26, 0.12), (0.26, 0.88), (0.74, 0.88)]), _poly_pts([(0.26, 0.5), (0.66, 0.5)])])
    add("letter_F", "letter", "F", "LETTER F", [_poly_pts([(0.74, 0.12), (0.26, 0.12), (0.26, 0.88)]), _poly_pts([(0.26, 0.5), (0.64, 0.5)])])
    add("letter_G", "letter", "G", "LETTER G", [_arc_pts(0.52, 0.5, 0.32, 0.4, -42, -355, 26) + [(0.82, 0.52), (0.54, 0.52)]])
    add("letter_G", "letter", "G", "LETTER G", [_arc_pts(0.52, 0.5, 0.32, 0.4, -45, -345, 24) + [(0.82, 0.54), (0.56, 0.54)], _poly_pts([(0.82, 0.54), (0.82, 0.86)])])
    add("letter_H", "letter", "H", "LETTER H", [_poly_pts([(0.24, 0.1), (0.24, 0.9)]), _poly_pts([(0.76, 0.1), (0.76, 0.9)]), _poly_pts([(0.24, 0.5), (0.76, 0.5)])])
    add("letter_I", "letter", "I", "LETTER I", [_poly_pts([(0.5, 0.12), (0.5, 0.88)]), _poly_pts([(0.28, 0.12), (0.72, 0.12)]), _poly_pts([(0.28, 0.88), (0.72, 0.88)])])
    add("letter_I", "letter", "I", "LETTER I", [_poly_pts([(0.5, 0.1), (0.5, 0.9)])])
    add("letter_J", "letter", "J", "LETTER J", [_poly_pts([(0.66, 0.12), (0.66, 0.68)]) + _arc_pts(0.46, 0.68, 0.2, 0.2, 0, 175, 14)])
    add("letter_J", "letter", "J", "LETTER J", [_poly_pts([(0.34, 0.12), (0.76, 0.12)]), _poly_pts([(0.62, 0.12), (0.62, 0.68)]) + _arc_pts(0.44, 0.68, 0.18, 0.2, 0, 175, 14)])
    add("letter_K", "letter", "K", "LETTER K", [_poly_pts([(0.26, 0.1), (0.26, 0.9)]), _poly_pts([(0.76, 0.12), (0.26, 0.52), (0.78, 0.9)])])
    add("letter_L", "letter", "L", "LETTER L", [_poly_pts([(0.26, 0.1), (0.26, 0.88), (0.76, 0.88)])])
    add("letter_M", "letter", "M", "LETTER M", [_poly_pts([(0.16, 0.9), (0.22, 0.12), (0.5, 0.58), (0.78, 0.12), (0.84, 0.9)])])
    add("letter_N", "letter", "N", "LETTER N", [_poly_pts([(0.24, 0.9), (0.24, 0.12), (0.76, 0.88), (0.76, 0.12)])])
    add("letter_O", "letter", "O", "LETTER O", [_arc_pts(0.5, 0.5, 0.34, 0.4, -90, 270, 32)])
    add("letter_P", "letter", "P", "LETTER P", [_poly_pts([(0.28, 0.1), (0.28, 0.9)]), _poly_pts([(0.28, 0.1), (0.54, 0.1)]) + _arc_pts(0.54, 0.32, 0.22, 0.22, -90, 90, 16) + [(0.28, 0.54)]])
    add("letter_Q", "letter", "Q", "LETTER Q", [_arc_pts(0.48, 0.48, 0.32, 0.36, -90, 270, 28), _poly_pts([(0.56, 0.64), (0.84, 0.92)])])
    add("letter_R", "letter", "R", "LETTER R", [_poly_pts([(0.26, 0.1), (0.26, 0.9)]), _poly_pts([(0.26, 0.1), (0.54, 0.1)]) + _arc_pts(0.54, 0.31, 0.22, 0.21, -90, 90, 16) + [(0.26, 0.52)], _poly_pts([(0.48, 0.52), (0.78, 0.9)])])
    add("letter_S", "letter", "S", "LETTER S", [_arc_pts(0.5, 0.3, 0.24, 0.19, -25, -265, 16) + _arc_pts(0.5, 0.7, 0.25, 0.2, -85, 160, 16)])
    add("letter_T", "letter", "T", "LETTER T", [_poly_pts([(0.18, 0.14), (0.82, 0.14)]), _poly_pts([(0.5, 0.14), (0.5, 0.9)])])
    add("letter_U", "letter", "U", "LETTER U", [_poly_pts([(0.24, 0.12), (0.24, 0.64)]) + _arc_pts(0.5, 0.64, 0.26, 0.24, 180, 0, 16) + [(0.76, 0.12)]])
    add("letter_V", "letter", "V", "LETTER V", [_poly_pts([(0.2, 0.12), (0.5, 0.9), (0.8, 0.12)])])
    add("letter_W", "letter", "W", "LETTER W", [_poly_pts([(0.12, 0.14), (0.3, 0.88), (0.5, 0.42), (0.7, 0.88), (0.88, 0.14)])])
    add("letter_X", "letter", "X", "LETTER X", [_poly_pts([(0.22, 0.12), (0.78, 0.88)]), _poly_pts([(0.78, 0.12), (0.22, 0.88)])])
    add("letter_Y", "letter", "Y", "LETTER Y", [_poly_pts([(0.2, 0.12), (0.5, 0.52), (0.8, 0.12)]), _poly_pts([(0.5, 0.52), (0.5, 0.9)])])
    add("letter_Z", "letter", "Z", "LETTER Z", [_poly_pts([(0.22, 0.14), (0.78, 0.14), (0.22, 0.86), (0.78, 0.86)])])

    # ==================== ROMAN SINGLE SYMBOLS (I, V, X, L, C, D, M) ====================
    add("roman_I", "roman", "I", "ROMAN I (1)", [_poly_pts([(0.5, 0.12), (0.5, 0.88)]), _poly_pts([(0.28, 0.12), (0.72, 0.12)]), _poly_pts([(0.28, 0.88), (0.72, 0.88)])])
    add("roman_I", "roman", "I", "ROMAN I (1)", [_poly_pts([(0.5, 0.1), (0.5, 0.9)])])
    add("roman_V", "roman", "V", "ROMAN V (5)", [_poly_pts([(0.2, 0.12), (0.5, 0.9), (0.8, 0.12)])])
    add("roman_X", "roman", "X", "ROMAN X (10)", [_poly_pts([(0.22, 0.12), (0.78, 0.88)]), _poly_pts([(0.78, 0.12), (0.22, 0.88)])])
    add("roman_L", "roman", "L", "ROMAN L (50)", [_poly_pts([(0.26, 0.1), (0.26, 0.88), (0.76, 0.88)])])
    add("roman_C", "roman", "C", "ROMAN C (100)", [_arc_pts(0.54, 0.5, 0.32, 0.4, -45, -315, 26)])
    add("roman_D", "roman", "D", "ROMAN D (500)", [_poly_pts([(0.26, 0.1), (0.26, 0.9)]), _poly_pts([(0.26, 0.1), (0.48, 0.1)]) + _arc_pts(0.48, 0.5, 0.28, 0.4, -90, 90, 20) + [(0.26, 0.9)]])
    add("roman_M", "roman", "M", "ROMAN M (1000)", [_poly_pts([(0.16, 0.9), (0.22, 0.12), (0.5, 0.58), (0.78, 0.12), (0.84, 0.9)])])

    # ==================== 2D SHAPES ====================
    add("circle", "shape2d", "circle", "CIRCLE", [_arc_pts(0.5, 0.5, 0.38, 0.38, 0, 360, 36)])
    add("oval", "shape2d", "oval", "OVAL", [_arc_pts(0.5, 0.5, 0.44, 0.24, 0, 360, 36)])
    add("heart", "shape2d", "heart", "HEART", [_heart_pts(1.0)])
    add("heart", "shape2d", "heart", "HEART", [_heart_pts(1.18)])
    add("square", "shape2d", "square", "SQUARE", [_poly_pts([(0.18, 0.18), (0.82, 0.18), (0.82, 0.82), (0.18, 0.82), (0.18, 0.18)])])
    add("rectangle", "shape2d", "rectangle", "RECTANGLE", [_poly_pts([(0.1, 0.26), (0.9, 0.26), (0.9, 0.74), (0.1, 0.74), (0.1, 0.26)])])
    add("triangle", "shape2d", "triangle", "TRIANGLE", [_poly_pts([(0.5, 0.14), (0.86, 0.84), (0.14, 0.84), (0.5, 0.14)])])
    add("diamond", "shape2d", "diamond", "DIAMOND", [_poly_pts([(0.5, 0.12), (0.86, 0.5), (0.5, 0.88), (0.14, 0.5), (0.5, 0.12)])])
    # 5-Point Star
    star_v = []
    for k in range(6):
        ang = math.radians(-90 + k * 144)
        star_v.append((0.5 + 0.38 * math.cos(ang), 0.52 + 0.38 * math.sin(ang)))
    add("star", "shape2d", "star", "5-POINT STAR", [_poly_pts(star_v)])
    # Pentagon & Hexagon
    pent_v = [(0.5 + 0.38 * math.cos(math.radians(-90 + k * 72)), 0.52 + 0.38 * math.sin(math.radians(-90 + k * 72))) for k in range(6)]
    add("pentagon", "shape2d", "pentagon", "PENTAGON", [_poly_pts(pent_v)])
    hex_v = [(0.5 + 0.38 * math.cos(math.radians(k * 60)), 0.5 + 0.38 * math.sin(math.radians(k * 60))) for k in range(7)]
    add("hexagon", "shape2d", "hexagon", "HEXAGON", [_poly_pts(hex_v)])
    # Arrow
    add("arrow", "shape2d", "arrow", "ARROW", [_poly_pts([(0.14, 0.5), (0.86, 0.5)]), _poly_pts([(0.64, 0.28), (0.86, 0.5), (0.64, 0.72)])])

    # ==================== 3D SOLIDS ====================
    # 3D Cube (front+back squares + connectors, AND isometric hexagon+Y)
    add(
        "cube", "shape3d", "cube", "3D CUBE",
        [
            _poly_pts([(0.18, 0.34), (0.64, 0.34), (0.64, 0.82), (0.18, 0.82), (0.18, 0.34)]),
            _poly_pts([(0.36, 0.16), (0.82, 0.16), (0.82, 0.64), (0.36, 0.64), (0.36, 0.16)]),
            _poly_pts([(0.18, 0.34), (0.36, 0.16)]),
            _poly_pts([(0.64, 0.34), (0.82, 0.16)]),
            _poly_pts([(0.64, 0.82), (0.82, 0.64)]),
            _poly_pts([(0.18, 0.82), (0.36, 0.64)]),
        ],
    )
    add(
        "cube", "shape3d", "cube", "3D CUBE",
        [
            _poly_pts([(0.18, 0.34), (0.66, 0.34), (0.66, 0.82), (0.18, 0.82), (0.18, 0.34)]),
            _poly_pts([(0.18, 0.34), (0.36, 0.16), (0.84, 0.16), (0.84, 0.64), (0.66, 0.82)]),
            _poly_pts([(0.66, 0.34), (0.84, 0.16)]),
        ],
    )
    add(
        "cube", "shape3d", "cube", "3D CUBE",
        [
            _poly_pts([(0.5, 0.12), (0.84, 0.31), (0.84, 0.69), (0.5, 0.88), (0.16, 0.69), (0.16, 0.31), (0.5, 0.12)]),
            _poly_pts([(0.16, 0.31), (0.5, 0.5), (0.84, 0.31)]),
            _poly_pts([(0.5, 0.5), (0.5, 0.88)]),
        ],
    )

    # 3D Cuboid (wide horizontal rectangular prism & tall vertical rectangular prism)
    add(
        "cuboid", "shape3d", "cuboid", "3D CUBOID",
        [
            _poly_pts([(0.08, 0.42), (0.72, 0.42), (0.72, 0.82), (0.08, 0.82), (0.08, 0.42)]),
            _poly_pts([(0.24, 0.24), (0.88, 0.24), (0.88, 0.64), (0.24, 0.64), (0.24, 0.24)]),
            _poly_pts([(0.08, 0.42), (0.24, 0.24)]),
            _poly_pts([(0.72, 0.42), (0.88, 0.24)]),
            _poly_pts([(0.72, 0.82), (0.88, 0.64)]),
            _poly_pts([(0.08, 0.82), (0.24, 0.64)]),
        ],
    )
    add(
        "cuboid", "shape3d", "cuboid", "3D CUBOID",
        [
            _poly_pts([(0.08, 0.42), (0.72, 0.42), (0.72, 0.82), (0.08, 0.82), (0.08, 0.42)]),
            _poly_pts([(0.08, 0.42), (0.24, 0.24), (0.88, 0.24), (0.88, 0.64), (0.72, 0.82)]),
            _poly_pts([(0.72, 0.42), (0.88, 0.24)]),
        ],
    )
    add(
        "cuboid", "shape3d", "cuboid", "3D CUBOID",
        [
            _poly_pts([(0.26, 0.24), (0.58, 0.24), (0.58, 0.9), (0.26, 0.9), (0.26, 0.24)]),
            _poly_pts([(0.26, 0.24), (0.4, 0.1), (0.72, 0.1), (0.72, 0.76), (0.58, 0.9)]),
            _poly_pts([(0.58, 0.24), (0.72, 0.1)]),
        ],
    )

    # 3D Cylinder (top oval + vertical sides + bottom curved arc / full bottom oval)
    add(
        "cylinder", "shape3d", "cylinder", "3D CYLINDER",
        [
            _arc_pts(0.5, 0.24, 0.28, 0.11, 0, 360, 28),
            _poly_pts([(0.22, 0.24), (0.22, 0.76)]),
            _poly_pts([(0.78, 0.24), (0.78, 0.76)]),
            _arc_pts(0.5, 0.76, 0.28, 0.11, 0, 180, 18),
        ],
    )
    add(
        "cylinder", "shape3d", "cylinder", "3D CYLINDER",
        [
            _arc_pts(0.5, 0.24, 0.28, 0.11, 0, 360, 28),
            _poly_pts([(0.22, 0.24), (0.22, 0.76)]) + _arc_pts(0.5, 0.76, 0.28, 0.11, 180, 0, 18) + [(0.78, 0.24)],
        ],
    )
    add(
        "cylinder", "shape3d", "cylinder", "3D CYLINDER",
        [
            _arc_pts(0.5, 0.24, 0.28, 0.11, 0, 360, 28),
            _poly_pts([(0.22, 0.24), (0.22, 0.76)]),
            _poly_pts([(0.78, 0.24), (0.78, 0.76)]),
            _arc_pts(0.5, 0.76, 0.28, 0.11, 0, 360, 28),
        ],
    )

    # 3D Cone (apex + curved elliptical base)
    add(
        "cone", "shape3d", "cone", "3D CONE",
        [
            _poly_pts([(0.2, 0.74), (0.5, 0.14), (0.8, 0.74)]),
            _arc_pts(0.5, 0.74, 0.3, 0.11, 0, 360, 28),
        ],
    )
    add(
        "cone", "shape3d", "cone", "3D CONE",
        [
            _poly_pts([(0.2, 0.74), (0.5, 0.14), (0.8, 0.74)]),
            _arc_pts(0.5, 0.74, 0.3, 0.11, 0, 180, 18),
        ],
    )

    # 3D Pyramid
    add(
        "pyramid", "shape3d", "pyramid", "3D PYRAMID",
        [
            _poly_pts([(0.16, 0.76), (0.5, 0.14), (0.72, 0.84), (0.16, 0.76)]),
            _poly_pts([(0.5, 0.14), (0.86, 0.66), (0.72, 0.84)]),
        ],
    )

    # 3D Sphere
    add(
        "sphere", "shape3d", "sphere", "3D SPHERE",
        [
            _arc_pts(0.5, 0.5, 0.36, 0.36, 0, 360, 32),
            _arc_pts(0.5, 0.5, 0.36, 0.13, 0, 180, 18),
        ],
    )

    return specs


# ---------------------------------------------------------------------------
# Universal Drawing Recognizer
# ---------------------------------------------------------------------------
class DrawingRecognizer:
    """Hybrid geometric + dual-scale raster + oriented HOG drawing recognizer."""

    def __init__(self) -> None:
        self.templates: List[TemplateEntry] = []
        for key, cat, val, label, raw_strokes in _build_template_specs():
            arrs = [np.array(st, dtype=np.float64) for st in raw_strokes if len(st) >= 2]
            if not arrs:
                continue
            feats = _extract_features(arrs)
            self.templates.append(
                TemplateEntry(
                    key=key,
                    category=cat,
                    value=val,
                    label=label,
                    features=feats,
                )
            )

    def _clean_strokes(
        self, strokes: List[List[Dict[str, float]]], aspect_ratio: float = 1.0
    ) -> List[np.ndarray]:
        clean: List[np.ndarray] = []
        ar = max(0.25, min(4.0, float(aspect_ratio or 1.0)))
        for st in strokes:
            if not st or len(st) < 2:
                continue
            arr = np.array(
                [[float(p["x"]) * ar, float(p["y"])] for p in st], dtype=np.float64
            )
            diffs = np.linalg.norm(np.diff(arr, axis=0), axis=1)
            keep = np.concatenate([[True], diffs > 1e-4])
            arr = arr[keep]
            if len(arr) >= 2:
                clean.append(arr)
        return clean

    def _cluster_glyphs(self, strokes: List[np.ndarray]) -> List[List[np.ndarray]]:
        """Groups touching/overlapping strokes into individual glyphs ordered left-to-right."""
        n = len(strokes)
        if n <= 1:
            return [strokes] if n == 1 else []

        boxes = []
        for st in strokes:
            mn = np.min(st, axis=0)
            mx = np.max(st, axis=0)
            boxes.append((float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1])))

        all_pts = np.vstack(strokes)
        total_h = max(1e-4, float(np.max(all_pts[:, 1]) - np.min(all_pts[:, 1])))
        prox_thresh = 0.105 * total_h

        parent = list(range(n))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(n):
            x0a, y0a, x1a, y1a = boxes[i]
            wa = max(1e-4, x1a - x0a)
            for j in range(i + 1, n):
                x0b, y0b, x1b, y1b = boxes[j]
                wb = max(1e-4, x1b - x0b)

                # 1. Horizontal overlap + reasonable vertical proximity (handles zero-width vertical stems like T, I, H)
                x_ov = min(x1a, x1b) - max(x0a, x0b)
                y_gap = max(0.0, max(y0a - y1b, y0b - y1a))
                min_w = min(wa, wb)
                contains_stem = (x_ov >= -0.015 * total_h) and (min_w < 0.04 * total_h)
                if (contains_stem or x_ov >= 0.22 * min_w) and y_gap <= 0.35 * total_h:
                    union(i, j)
                    continue

                # 2. Direct point-to-point proximity
                x_gap = max(0.0, max(x0a - x1b, x0b - x1a))
                if x_gap > prox_thresh or y_gap > prox_thresh:
                    continue
                # Subsample up to 24 pts per stroke for fast min distance
                sa = strokes[i][:: max(1, len(strokes[i]) // 24)]
                sb = strokes[j][:: max(1, len(strokes[j]) // 24)]
                dmat = np.linalg.norm(sa[:, None, :] - sb[None, :, :], axis=2)
                if float(np.min(dmat)) <= prox_thresh:
                    union(i, j)

        groups: Dict[int, List[np.ndarray]] = {}
        for idx in range(n):
            r = find(idx)
            groups.setdefault(r, []).append(strokes[idx])

        ordered = sorted(
            groups.values(),
            key=lambda g: float(np.min(np.vstack(g)[:, 0])),
        )
        return ordered

    def _template_scores(
        self, feats: StrokeFeatures, allowed_cats: Optional[set] = None
    ) -> List[Dict[str, Any]]:
        best_by_key: Dict[str, Dict[str, Any]] = {}
        for tpl in self.templates:
            if allowed_cats and tpl.category not in allowed_cats:
                continue
            fine_sim = float(np.dot(feats.fine, tpl.features.fine))
            coarse_sim = float(np.dot(feats.coarse, tpl.features.coarse))
            hog_sim = float(np.dot(feats.hog, tpl.features.hog))

            # Aspect ratio compatibility (gentle penalty for big mismatches)
            log_ar = abs(math.log((feats.aspect + 0.08) / (tpl.features.aspect + 0.08)))
            ar_score = math.exp(-0.42 * log_ar * log_ar)

            score = 0.46 * fine_sim + 0.26 * coarse_sim + 0.20 * hog_sim + 0.08 * ar_score
            # Slight reward if loop topology matches (e.g. 0/8/O/B vs C/3/S)
            if tpl.features.closed_loops > 0 and feats.closed_loops > 0:
                score += 0.025
            elif tpl.features.closed_loops == 0 and feats.closed_loops == 0:
                score += 0.015

            prev = best_by_key.get(tpl.key)
            if prev is None or score > prev["score"]:
                best_by_key[tpl.key] = {
                    "key": tpl.key,
                    "category": tpl.category,
                    "value": tpl.value,
                    "label": tpl.label,
                    "score": score,
                }

        ranked = sorted(best_by_key.values(), key=lambda x: x["score"], reverse=True)
        return ranked

    def _geometric_analysis(
        self, strokes: List[np.ndarray]
    ) -> Dict[str, float]:
        """Computes high-precision structural confidence boosts for 2D/3D shapes."""
        boosts: Dict[str, float] = {}
        all_pts = np.vstack(strokes)
        min_xy = np.min(all_pts, axis=0)
        max_xy = np.max(all_pts, axis=0)
        w = max(1e-4, float(max_xy[0] - min_xy[0]))
        h = max(1e-4, float(max_xy[1] - min_xy[1]))
        diag = math.hypot(w, h)
        aspect = w / h
        num_strokes = len(strokes)

        total_len = sum(
            float(np.sum(np.linalg.norm(np.diff(st, axis=0), axis=1))) for st in strokes
        )
        perim_ratio = total_len / max(1e-4, 2.0 * (w + h))

        eps = 0.055 * diag
        rdp_strokes = [_rdp(st, eps) for st in strokes]
        segments: List[Tuple[np.ndarray, np.ndarray, float, float]] = []
        for rst in rdp_strokes:
            for i in range(len(rst) - 1):
                a, b = rst[i], rst[i + 1]
                slen = float(np.linalg.norm(b - a))
                if slen > 0.04 * diag:
                    ang = abs(math.degrees(math.atan2(float(b[1] - a[1]), float(b[0] - a[0])))) % 180.0
                    segments.append((a, b, slen, ang))

        num_segs = len(segments)
        seg_total = max(1e-5, sum(s[2] for s in segments))
        hv_len = sum(
            s[2] for s in segments if s[3] <= 18.0 or s[3] >= 162.0 or abs(s[3] - 90.0) <= 18.0
        )
        vert_len = sum(s[2] for s in segments if abs(s[3] - 90.0) <= 18.0)
        diag_len = seg_total - hv_len
        hv_ratio = hv_len / seg_total
        diag_ratio = diag_len / seg_total

        crossings = 0
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                if _segments_intersect(segments[i][0], segments[i][1], segments[j][0], segments[j][1]):
                    crossings += 1

        all_angles: List[float] = []
        for rst in rdp_strokes:
            closed_s = (float(np.linalg.norm(rst[0] - rst[-1])) / diag) < 0.28
            poly = rst[:-1] if (closed_s and len(rst) > 3 and float(np.linalg.norm(rst[0] - rst[-1])) < 0.14 * diag) else rst
            all_angles.extend(_interior_angles(poly, closed_s))
        acute_spikes = sum(1 for a in all_angles if a < 72.0)

        # Normalized coordinates in [0, 1] x [0, 1]
        norm_pts = np.column_stack([(all_pts[:, 0] - min_xy[0]) / w, (all_pts[:, 1] - min_xy[1]) / h])

        # --- 1. HEART DETECTOR (Twin upper lobes + central top cleft + pointed bottom apex) ---
        if num_strokes <= 2 and 0.62 <= aspect <= 1.65:
            bot_pts = norm_pts[norm_pts[:, 1] > 0.85]
            mid_pts = norm_pts[(norm_pts[:, 1] > 0.28) & (norm_pts[:, 1] < 0.62)]
            left_top = norm_pts[(norm_pts[:, 0] < 0.42) & (norm_pts[:, 1] < 0.35)]
            right_top = norm_pts[(norm_pts[:, 0] > 0.58) & (norm_pts[:, 1] < 0.35)]
            center_top = norm_pts[(norm_pts[:, 0] > 0.40) & (norm_pts[:, 0] < 0.60) & (norm_pts[:, 1] < 0.50)]

            if len(bot_pts) >= 1 and len(mid_pts) >= 2 and len(left_top) >= 1 and len(right_top) >= 1 and len(center_top) >= 1:
                bot_cx = float(np.mean(bot_pts[:, 0]))
                bot_span = float(np.max(bot_pts[:, 0]) - np.min(bot_pts[:, 0]))
                mid_span = float(np.max(mid_pts[:, 0]) - np.min(mid_pts[:, 0]))
                l_peak = float(np.min(left_top[:, 1]))
                r_peak = float(np.min(right_top[:, 1]))
                c_valley = float(np.min(center_top[:, 1]))
                cleft_depth = c_valley - max(l_peak, r_peak)
                if 0.34 <= bot_cx <= 0.66 and bot_span < 0.34 * mid_span and cleft_depth >= 0.055:
                    boosts["heart"] = 0.96

        # --- 2. 3D CYLINDER DETECTOR (Top horizontal oval + left/right vertical walls + curved bottom) ---
        has_top_oval = False
        has_bottom_curve = False
        has_u_body_bottom = False
        has_bottom_bridge = False
        left_wall_pts = 0
        right_wall_pts = 0

        for idx_s, st in enumerate(strokes):
            sn = np.column_stack([(st[:, 0] - min_xy[0]) / w, (st[:, 1] - min_xy[1]) / h])
            s_min = np.min(sn, axis=0)
            s_max = np.max(sn, axis=0)
            sw = float(s_max[0] - s_min[0])
            sh = float(s_max[1] - s_min[1])
            s_cy = float(np.mean(sn[:, 1]))
            s_gap = float(np.linalg.norm(st[0] - st[-1])) / max(1e-4, math.hypot(sw * w, sh * h))
            r_segs = max(1, len(rdp_strokes[idx_s]) - 1)
            # Check top horizontal ellipse (closed & smooth, >= 4 rdp chords)
            if s_cy < 0.38 and sw > 0.50 and sh < 0.44 and s_gap < 0.35 and r_segs >= 4:
                has_top_oval = True
            # Check bottom curved arc or bottom ellipse (in lower 30% with real smooth curvature)
            if s_cy > 0.70 and sw > 0.48 and sh < 0.42:
                end_y = 0.5 * (float(sn[0, 1]) + float(sn[-1, 1]))
                sag = abs(float(np.max(sn[:, 1])) - end_y)
                st_angles = _interior_angles(rdp_strokes[idx_s], s_gap < 0.32)
                min_ang = min(st_angles) if st_angles else 180.0
                if (r_segs >= 4 and min_ang > 105.0) or (sag >= 0.055 and min_ang > 110.0):
                    has_bottom_curve = True
            # U-body stroke (only used together with has_top_oval for 2-stroke cylinder!)
            if s_max[1] > 0.88 and s_min[1] < 0.45 and sw > 0.58:
                bot_slice = sn[sn[:, 1] > 0.82]
                if len(bot_slice) >= 3 and (float(np.max(bot_slice[:, 0]) - np.min(bot_slice[:, 0])) > 0.42):
                    has_u_body_bottom = True

        # Check whether the bottom band (y > 0.72) actually has ink near horizontal center (distinguishes Cone/Pyramid from Letter A!)
        bot_center_pts = norm_pts[(norm_pts[:, 1] > 0.72) & (norm_pts[:, 0] > 0.34) & (norm_pts[:, 0] < 0.66)]
        if len(bot_center_pts) >= 2:
            has_bottom_bridge = True

        mid_band = norm_pts[(norm_pts[:, 1] > 0.35) & (norm_pts[:, 1] < 0.72)]
        if len(mid_band) >= 4:
            left_wall_pts = int(np.sum(mid_band[:, 0] < 0.28))
            right_wall_pts = int(np.sum(mid_band[:, 0] > 0.72))

        if has_top_oval and (has_bottom_curve or has_u_body_bottom) and left_wall_pts >= 2 and right_wall_pts >= 2 and vert_len / seg_total >= 0.16:
            boosts["cylinder"] = 0.96

        # --- 3. 3D CUBE vs 3D CUBOID DETECTOR ---
        # Measure primary rectangular face aspect (if a closed/near-closed 4-sided box stroke exists)
        face_aspects: List[float] = []
        for idx_s, st in enumerate(strokes):
            s_min = np.min(st, axis=0)
            s_max = np.max(st, axis=0)
            sw = float(s_max[0] - s_min[0])
            sh = float(s_max[1] - s_min[1])
            s_diag = math.hypot(sw, sh)
            if s_diag > 0.45 * diag and sh > 1e-4:
                s_gap = float(np.linalg.norm(st[0] - st[-1])) / s_diag
                r_segs = len(rdp_strokes[idx_s]) - 1
                if s_gap < 0.25 and 4 <= r_segs <= 5:
                    face_aspects.append(sw / sh)

        # Require genuine 3D depth diagonals (or >=2 box faces / isometric triad) so curved letters like 'B' never trigger cuboid
        has_3d_depth = (diag_ratio >= 0.08) or (len(face_aspects) >= 2) or (crossings >= 2)
        is_wireframe_box = (
            acute_spikes <= 3
            and not has_top_oval
            and has_3d_depth
            and (
                (num_strokes >= 2 and num_segs >= 6 and perim_ratio >= 1.25 and hv_ratio >= 0.42)
                or (num_strokes == 1 and num_segs >= 7 and perim_ratio >= 1.32 and hv_ratio >= 0.44 and (diag_ratio >= 0.08 or crossings >= 1))
                or (num_strokes >= 2 and num_segs >= 8 and 0.18 <= hv_ratio <= 0.55 and diag_ratio >= 0.45 and perim_ratio >= 1.22)  # Isometric hex + Y
            )
        )
        if is_wireframe_box:
            # Distinguish Cube (balanced) vs Cuboid (elongated wide or tall)
            is_elongated = False
            if face_aspects:
                fa = face_aspects[0]
                if fa < 0.74 or fa > 1.34:
                    is_elongated = True
            if aspect < 0.72 or aspect > 1.38:
                is_elongated = True

            if is_elongated:
                boosts["cuboid"] = 0.96
            else:
                boosts["cube"] = 0.95

        # --- 4. 3D CONE & PYRAMID DETECTOR ---
        upper_pts = norm_pts[norm_pts[:, 1] < 0.30]
        lower_pts = norm_pts[norm_pts[:, 1] > 0.70]
        upper_span = float(np.max(upper_pts[:, 0]) - np.min(upper_pts[:, 0])) if len(upper_pts) >= 2 else 0.0
        lower_span = float(np.max(lower_pts[:, 0]) - np.min(lower_pts[:, 0])) if len(lower_pts) >= 2 else 1.0

        if upper_span < 0.45 * lower_span and lower_span > 0.55 and has_bottom_bridge and not has_top_oval:
            if has_bottom_curve and num_strokes >= 2:
                boosts["cone"] = 0.94
            elif 4 <= num_segs <= 8 and diag_ratio >= 0.42 and (num_strokes >= 2 or num_segs >= 5):
                boosts["pyramid"] = 0.93

        # --- 5. CIRCLE / OVAL / 3D SPHERE DETECTOR ---
        first_st = strokes[0]
        s0_min = np.min(first_st, axis=0)
        s0_max = np.max(first_st, axis=0)
        s0_hw = max(1e-4, float(s0_max[0] - s0_min[0]) * 0.5)
        s0_hh = max(1e-4, float(s0_max[1] - s0_min[1]) * 0.5)
        s0_c = (s0_min + s0_max) * 0.5
        radii = np.hypot((first_st[:, 0] - s0_c[0]) / s0_hw, (first_st[:, 1] - s0_c[1]) / s0_hh)
        radial_cv = float(np.std(radii)) / max(1e-5, float(np.mean(radii)))
        s0_gap = float(np.linalg.norm(first_st[0] - first_st[-1])) / diag
        s0_segs = max(1, len(rdp_strokes[0]) - 1)

        if num_strokes >= 2 and s0_gap < 0.30 and radial_cv < 0.12 and s0_segs >= 6 and 0.72 <= aspect <= 1.38:
            # Verify second stroke lies mostly inside the outer circle (equator/meridian)
            st1 = strokes[1]
            in_r = np.hypot((st1[:, 0] - s0_c[0]) / s0_hw, (st1[:, 1] - s0_c[1]) / s0_hh)
            if float(np.mean(in_r)) <= 1.12 and not has_top_oval:
                boosts["sphere"] = 0.94

        if num_strokes == 1 and s0_gap < 0.32 and radial_cv < 0.125 and s0_segs >= 6 and acute_spikes == 0 and "heart" not in boosts:
            if 0.78 <= aspect <= 1.28:
                boosts["circle"] = 0.95
            else:
                boosts["oval"] = 0.91

        # --- 6. SINGLE-STROKE 2D POLYGONS (Star, Triangle, Square, Rectangle, Diamond, Line) ---
        is_closed_single = num_strokes == 1 and (s0_gap < 0.32 or perim_ratio > 0.92)
        if num_strokes == 1 and (min(w, h) / diag < 0.14 or (num_segs == 1 and s0_gap > 0.75)):
            boosts["line"] = 0.90

        if acute_spikes >= 4 and num_segs >= 5 and 0.55 <= aspect <= 1.8:
            boosts["star"] = 0.95

        if is_closed_single and num_segs == 3 and perim_ratio < 1.25:
            boosts["triangle"] = 0.94

        if is_closed_single and 4 <= num_segs <= 5 and perim_ratio < 1.32:
            if diag_ratio > 0.65 and hv_ratio < 0.35:
                boosts["diamond"] = 0.93
            elif hv_ratio >= 0.52:
                if 0.76 <= aspect <= 1.32:
                    boosts["square"] = 0.94
                else:
                    boosts["rectangle"] = 0.94

        return boosts

    def _classify_single_glyph(
        self, strokes: List[np.ndarray], mode: str = "auto"
    ) -> Dict[str, Any]:
        feats = _extract_features(strokes)

        if mode == "shapes":
            allowed = {"shape3d", "shape2d"}
        elif mode == "letters":
            allowed = {"letter"}
        elif mode == "digits":
            allowed = {"digit"}
        elif mode == "roman":
            allowed = {"roman"}
        else:
            allowed = {"shape3d", "shape2d", "letter", "digit", "roman"}

        candidates = self._template_scores(feats, allowed_cats=allowed)

        # Fuse structural geometry analysis when shapes are permitted
        geo_boosts: Dict[str, float] = {}
        if mode in ("auto", "shapes"):
            geo_boosts = self._geometric_analysis(strokes)

        merged: Dict[str, Dict[str, Any]] = {}
        for c in candidates:
            score = c["score"]
            # In auto mode, avoid letting single-letter Roman duplicates eclipse Letters
            # unless explicitly in roman mode (we still surface Roman meaning!)
            if mode == "auto" and c["category"] == "roman":
                score -= 0.012
            # Disambiguate Circle vs O vs 0 in auto mode
            if mode == "auto":
                if c["key"] == "digit_0" and 0.80 <= feats.aspect <= 1.25:
                    score -= 0.045
                if c["key"] == "letter_O" and 0.80 <= feats.aspect <= 1.25:
                    score -= 0.035
                if c["key"] == "circle" and feats.aspect < 0.72:
                    score -= 0.06
                # Disambiguate straight line vs 1 / I
                if c["key"] == "digit_1" and feats.stroke_count == 1 and feats.aspect < 0.22:
                    score += 0.02
            merged[c["key"]] = {**c, "score": score}

        best_nonshape = max(
            (v["score"] for v in merged.values() if v["category"] not in ("shape3d", "shape2d")),
            default=0.0,
        )
        for gkey, gconf in geo_boosts.items():
            cat = "shape3d" if gkey in IS_3D_SHAPES else "shape2d"
            label = SHAPE_LABELS.get(gkey, gkey.upper())
            if gkey in ("cube", "cuboid"):
                tpl_sc = merged.get(gkey, {}).get("score", 0.0)
                if tpl_sc < 0.52 or (best_nonshape > 0.82 and tpl_sc < best_nonshape - 0.14):
                    continue
            if gkey in merged:
                merged[gkey]["score"] = max(merged[gkey]["score"], gconf)
            else:
                merged[gkey] = {
                    "key": gkey,
                    "category": cat,
                    "value": gkey,
                    "label": label,
                    "score": gconf,
                }

        ranked = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
        if not ranked:
            return {
                "key": "freehand",
                "category": "shape2d",
                "value": "freehand",
                "label": "FREEHAND SKETCH",
                "confidence": 0.4,
                "alternatives": [],
            }

        top = ranked[0]
        # Attach Roman value metadata if the single glyph is also a valid Roman symbol
        roman_val = roman_to_int(top["value"]) if top["category"] in ("roman", "letter") and top["value"] in ROMAN_CHARS else None

        alts = []
        seen_labels = {top["label"]}
        for item in ranked[1:8]:
            if item["label"] in seen_labels:
                continue
            seen_labels.add(item["label"])
            alts.append(
                {
                    "key": item["key"],
                    "category": item["category"],
                    "value": item["value"],
                    "label": item["label"],
                    "confidence": round(min(0.99, max(0.05, item["score"])), 3),
                }
            )
            if len(alts) >= 3:
                break

        return {
            "key": top["key"],
            "category": top["category"],
            "value": top["value"],
            "label": top["label"],
            "confidence": round(min(0.99, max(0.1, top["score"])), 3),
            "is_3d": top["key"] in IS_3D_SHAPES,
            "roman_value": roman_val,
            "alternatives": alts,
        }

    def recognize(
        self,
        strokes: List[List[Dict[str, float]]],
        mode: str = "auto",
        aspect_ratio: float = 1.0,
    ) -> Dict[str, Any]:
        """Main entry point: recognizes single drawings or multi-glyph Roman/numeric/word sequences."""
        mode = (mode or "auto").lower()
        clean = self._clean_strokes(strokes, aspect_ratio=aspect_ratio)
        if not clean:
            return {
                "key": "freehand",
                "category": "shape2d",
                "value": "",
                "label": "DRAW ON CANVAS",
                "confidence": 0.0,
                "is_3d": False,
                "roman_value": None,
                "bbox": [0.3, 0.3, 0.7, 0.7],
                "stroke_count": 0,
                "alternatives": [],
            }

        all_pts = np.vstack(clean)
        ar = max(0.25, min(4.0, float(aspect_ratio or 1.0)))
        mn = np.min(all_pts, axis=0)
        mx = np.max(all_pts, axis=0)
        bbox = [
            round(float(mn[0] / ar), 4),
            round(float(mn[1]), 4),
            round(float(mx[0] / ar), 4),
            round(float(mx[1]), 4),
        ]

        # Check for multi-glyph horizontal sequences (Roman numerals like IV, VI, IX, XII, XIV; or multi-digit/words)
        clusters = self._cluster_glyphs(clean)
        if len(clusters) >= 2 and mode != "shapes":
            # 1. Try Roman Numeral sequence first (if mode == roman or auto)
            if mode in ("roman", "auto"):
                roman_tokens = [self._classify_single_glyph(cl, mode="roman") for cl in clusters]
                seq = "".join(tok["value"] for tok in roman_tokens)
                avg_conf = sum(tok["confidence"] for tok in roman_tokens) / len(roman_tokens)
                rval = roman_to_int(seq)
                if rval is not None and (mode == "roman" or avg_conf >= 0.62):
                    return {
                        "key": f"roman_{seq}",
                        "category": "roman",
                        "value": seq,
                        "label": f"ROMAN {seq} (= {rval})",
                        "confidence": round(min(0.99, avg_conf), 3),
                        "is_3d": False,
                        "roman_value": rval,
                        "bbox": bbox,
                        "stroke_count": len(clean),
                        "glyph_count": len(clusters),
                        "alternatives": [
                            {
                                "key": f"text_{seq}",
                                "category": "letter",
                                "value": seq,
                                "label": f"LETTERS {seq}",
                                "confidence": round(min(0.96, avg_conf * 0.96), 3),
                            }
                        ],
                    }

            # 2. Try Multi-Digit sequence (if mode == digits or auto)
            if mode in ("digits", "auto"):
                digit_tokens = [self._classify_single_glyph(cl, mode="digits") for cl in clusters]
                dseq = "".join(tok["value"] for tok in digit_tokens)
                dconf = sum(tok["confidence"] for tok in digit_tokens) / len(digit_tokens)
                if mode == "digits" or dconf >= 0.68:
                    # In auto mode, compare against letters before committing
                    if mode == "digits":
                        return {
                            "key": f"digits_{dseq}",
                            "category": "digit",
                            "value": dseq,
                            "label": f"NUMBER {dseq}",
                            "confidence": round(min(0.99, dconf), 3),
                            "is_3d": False,
                            "roman_value": None,
                            "bbox": bbox,
                            "stroke_count": len(clean),
                            "glyph_count": len(clusters),
                            "alternatives": [],
                        }
                    letter_tokens = [self._classify_single_glyph(cl, mode="letters") for cl in clusters]
                    lseq = "".join(tok["value"] for tok in letter_tokens)
                    lconf = sum(tok["confidence"] for tok in letter_tokens) / len(letter_tokens)
                    if dconf >= lconf:
                        return {
                            "key": f"digits_{dseq}",
                            "category": "digit",
                            "value": dseq,
                            "label": f"NUMBER {dseq}",
                            "confidence": round(min(0.99, dconf), 3),
                            "is_3d": False,
                            "roman_value": None,
                            "bbox": bbox,
                            "stroke_count": len(clean),
                            "glyph_count": len(clusters),
                            "alternatives": [
                                {"key": f"text_{lseq}", "category": "letter", "value": lseq, "label": f"TEXT {lseq}", "confidence": round(lconf, 3)}
                            ],
                        }
                    else:
                        return {
                            "key": f"text_{lseq}",
                            "category": "letter",
                            "value": lseq,
                            "label": f"TEXT {lseq}",
                            "confidence": round(min(0.99, lconf), 3),
                            "is_3d": False,
                            "roman_value": None,
                            "bbox": bbox,
                            "stroke_count": len(clean),
                            "glyph_count": len(clusters),
                            "alternatives": [
                                {"key": f"digits_{dseq}", "category": "digit", "value": dseq, "label": f"NUMBER {dseq}", "confidence": round(dconf, 3)}
                            ],
                        }

            # 3. Multi-Letter word (mode == letters)
            if mode == "letters":
                letter_tokens = [self._classify_single_glyph(cl, mode="letters") for cl in clusters]
                lseq = "".join(tok["value"] for tok in letter_tokens)
                lconf = sum(tok["confidence"] for tok in letter_tokens) / len(letter_tokens)
                return {
                    "key": f"text_{lseq}",
                    "category": "letter",
                    "value": lseq,
                    "label": f"TEXT {lseq}",
                    "confidence": round(min(0.99, lconf), 3),
                    "is_3d": False,
                    "roman_value": None,
                    "bbox": bbox,
                    "stroke_count": len(clean),
                    "glyph_count": len(clusters),
                    "alternatives": [],
                }

        # Single composite glyph or shape
        res = self._classify_single_glyph(clean, mode=mode)
        res["bbox"] = bbox
        res["stroke_count"] = len(clean)
        res["glyph_count"] = 1
        return res
