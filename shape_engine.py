"""
VisionAI Geometric & 3D Polyhedral Air-Sketch Recognizer (shape_engine.py)
Recognizes freehand finger-drawn 2D shapes and 3D wireframe sketches:
- 3D Cube (multi-stroke extruded boxes, single-stroke wireframe cubes, isometric Necker cubes)
- 3D Pyramid (converging apex polyhedron / extruded triangle)
- 3D Sphere (circle + interior equator arc, or 3D-extruded circle)
- Square / Rectangle, Diamond, Triangle, Circle, 5-Point Star, Line / Arrow
"""

import math
from typing import Any, Dict, List, Tuple
import numpy as np


SHAPE_LABELS: Dict[str, str] = {
    "cube": "3D CUBE",
    "pyramid": "3D PYRAMID",
    "sphere": "3D SPHERE",
    "square": "SQUARE",
    "rectangle": "RECTANGLE",
    "diamond": "DIAMOND",
    "triangle": "TRIANGLE",
    "circle": "CIRCLE",
    "star": "5-POINT STAR",
    "line": "VECTOR LINE",
    "freehand": "FREEHAND SKETCH",
}

IS_3D_SHAPE = {"cube", "pyramid", "sphere"}


def _pt_seg_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-10:
        return float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / denom))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj))


def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification."""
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


def _segments_intersect(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    """Proper segment intersection check excluding shared endpoints."""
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
    pts = poly[:-1] if (closed and np.linalg.norm(poly[0] - poly[-1]) < 1e-5) else poly
    m = len(pts)
    if m < 3:
        return []
    angles: List[float] = []
    rng = range(m) if closed else range(1, m - 1)
    for i in rng:
        prev_p = pts[(i - 1) % m]
        curr_p = pts[i]
        next_p = pts[(i + 1) % m]
        v1 = prev_p - curr_p
        v2 = next_p - curr_p
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 > 1e-6 and n2 > 1e-6:
            c = max(-1.0, min(1.0, float(np.dot(v1, v2)) / (n1 * n2)))
            angles.append(math.degrees(math.acos(c)))
    return angles


class ShapeEngine:
    """Geometric & 3D Wireframe Air-Sketch Classifier."""

    def recognize_strokes(
        self, strokes: List[List[Dict[str, float]]], auto_3d: bool = False
    ) -> Dict[str, Any]:
        clean_strokes: List[np.ndarray] = []
        for st in strokes:
            if not st or len(st) < 2:
                continue
            arr = np.array([[float(p["x"]), float(p["y"])] for p in st], dtype=np.float64)
            # Filter consecutive duplicate points
            diffs = np.linalg.norm(np.diff(arr, axis=0), axis=1)
            keep = np.concatenate([[True], diffs > 1e-4])
            arr = arr[keep]
            if len(arr) >= 2:
                clean_strokes.append(arr)

        if not clean_strokes:
            return self._build_result("freehand", 0.0, [0.35, 0.35, 0.65, 0.65], 0, 0)

        all_pts = np.vstack(clean_strokes)
        min_xy = np.min(all_pts, axis=0)
        max_xy = np.max(all_pts, axis=0)
        w = float(max_xy[0] - min_xy[0])
        h = float(max_xy[1] - min_xy[1])
        diag = math.hypot(w, h)
        bbox = [round(float(min_xy[0]), 4), round(float(min_xy[1]), 4), round(float(max_xy[0]), 4), round(float(max_xy[1]), 4)]

        if diag < 0.03:
            return self._build_result("freehand", 0.45, bbox, len(clean_strokes), len(all_pts))

        total_len = sum(
            float(np.sum(np.linalg.norm(np.diff(st, axis=0), axis=1))) for st in clean_strokes
        )
        box_perim = max(1e-4, 2.0 * (w + h))
        perim_ratio = total_len / box_perim
        aspect = w / max(h, 1e-4)

        # RDP simplification per stroke
        eps = 0.058 * diag
        rdp_strokes = [_rdp(st, eps) for st in clean_strokes]
        segments: List[Tuple[np.ndarray, np.ndarray, float, float]] = []
        for rst in rdp_strokes:
            for i in range(len(rst) - 1):
                a, b = rst[i], rst[i + 1]
                seg_len = float(np.linalg.norm(b - a))
                if seg_len > 0.04 * diag:
                    ang = abs(math.degrees(math.atan2(float(b[1] - a[1]), float(b[0] - a[0])))) % 180.0
                    segments.append((a, b, seg_len, ang))

        num_strokes = len(clean_strokes)
        num_segs = len(segments)
        seg_total_len = max(1e-5, sum(s[2] for s in segments))

        # Segment orientation distribution (strict +/-17.5 deg for horizontal/vertical box walls)
        hv_len = 0.0
        diag_len = 0.0
        for _, _, slen, ang in segments:
            if ang <= 17.5 or ang >= 162.5 or abs(ang - 90.0) <= 17.5:
                hv_len += slen
            else:
                diag_len += slen

        hv_ratio = hv_len / seg_total_len
        diag_ratio = diag_len / seg_total_len

        # Count segment crossings (excluding adjacent segments in same stroke)
        crossings = 0
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                if _segments_intersect(segments[i][0], segments[i][1], segments[j][0], segments[j][1]):
                    crossings += 1

        # Elliptical circularity of primary outer stroke (aspect-invariant for 16:10 viewports!)
        first_st = clean_strokes[0]
        s0_min = np.min(first_st, axis=0)
        s0_max = np.max(first_st, axis=0)
        s0_half_w = max(1e-4, float(s0_max[0] - s0_min[0]) * 0.5)
        s0_half_h = max(1e-4, float(s0_max[1] - s0_min[1]) * 0.5)
        s0_center = (s0_min + s0_max) * 0.5
        norm_radii = np.hypot((first_st[:, 0] - s0_center[0]) / s0_half_w, (first_st[:, 1] - s0_center[1]) / s0_half_h)
        s0_radial_cv = float(np.std(norm_radii)) / max(1e-5, float(np.mean(norm_radii)))
        s0_segs = max(1, len(rdp_strokes[0]) - 1)
        s0_end_gap = float(np.linalg.norm(first_st[0] - first_st[-1])) / diag

        # Single-stroke closure check
        end_gap = s0_end_gap
        is_closed_single = (num_strokes == 1) and (end_gap < 0.34 or perim_ratio > 0.92)

        # Interior corner angles across simplified strokes
        all_angles: List[float] = []
        for idx_s, rst in enumerate(rdp_strokes):
            closed_s = (float(np.linalg.norm(rst[0] - rst[-1])) / diag) < 0.28
            # Merge duplicate closing vertex if very close
            poly = rst[:-1] if (closed_s and len(rst) > 3 and float(np.linalg.norm(rst[0] - rst[-1])) < 0.14 * diag) else rst
            all_angles.extend(_interior_angles(poly, closed_s))

        acute_spikes = sum(1 for a in all_angles if a < 72.0)
        sharp_corners = sum(1 for a in all_angles if a < 138.0)

        # --- 1. LINE ---
        if num_strokes == 1 and (min(w, h) / diag < 0.16 or (num_segs == 1 and end_gap > 0.72)):
            return self._build_result("line", 0.95, bbox, num_strokes, num_segs)

        # --- 2. 5-POINT STAR (Pentagram or radial star) ---
        if acute_spikes >= 4 and num_segs >= 5 and 0.55 <= aspect <= 1.8:
            return self._build_result("star", min(0.98, 0.84 + 0.03 * acute_spikes), bbox, num_strokes, num_segs)

        # --- 3. 3D CUBE (Multi-stroke wireframe box OR single-stroke extruded cube) ---
        is_good_box_aspect = 0.42 <= aspect <= 2.35
        if is_good_box_aspect and acute_spikes <= 3:
            # Multi-stroke cube: e.g. 2 squares + connectors, or front square + extruded L-faces
            if num_strokes >= 2 and num_segs >= 5 and perim_ratio >= 1.18 and hv_ratio >= 0.42:
                conf = min(0.98, 0.85 + 0.08 * hv_ratio + 0.05 * min(1.0, diag_ratio * 3))
                return self._build_result("cube", conf, bbox, num_strokes, num_segs)

            # Single-stroke continuous wireframe cube (front box + extruded 3D faces)
            if (
                num_strokes == 1
                and num_segs >= 6
                and perim_ratio >= 1.28
                and hv_ratio >= 0.42
                and (diag_ratio >= 0.08 or crossings >= 1 or num_segs >= 7)
            ):
                conf = min(0.97, 0.83 + 0.10 * hv_ratio + 0.04 * min(1.0, perim_ratio - 1.2))
                return self._build_result("cube", conf, bbox, num_strokes, num_segs)

        # --- 4. 3D PYRAMID (Extruded triangle / apex convergence with >=4 segments) ---
        upper_pts = all_pts[all_pts[:, 1] < (min_xy[1] + 0.35 * h)]
        lower_pts = all_pts[all_pts[:, 1] > (min_xy[1] + 0.62 * h)]
        upper_span = (float(np.max(upper_pts[:, 0]) - np.min(upper_pts[:, 0])) / max(w, 1e-4)) if len(upper_pts) >= 2 else 0.0
        lower_span = (float(np.max(lower_pts[:, 0]) - np.min(lower_pts[:, 0])) / max(w, 1e-4)) if len(lower_pts) >= 2 else 1.0

        if (
            is_good_box_aspect
            and 4 <= num_segs <= 7
            and perim_ratio >= 0.88
            and diag_ratio >= 0.45
            and upper_span < 0.60 * lower_span
            and (num_strokes >= 2 or crossings >= 1 or num_segs >= 5)
        ):
            return self._build_result("pyramid", 0.92, bbox, num_strokes, num_segs)

        # --- 5. 3D SPHERE (Closed circular outer ring + interior equator/meridian stroke) ---
        if (
            num_strokes >= 2
            and s0_end_gap < 0.32
            and s0_radial_cv < 0.105
            and s0_segs >= 6
            and 0.48 <= aspect <= 2.1
        ):
            return self._build_result("sphere", 0.95, bbox, num_strokes, num_segs)

        # --- 6. TRIANGLE (3 dominant sides) ---
        if (is_closed_single or num_strokes <= 3) and num_segs == 3 and perim_ratio < 1.25:
            key = "pyramid" if auto_3d else "triangle"
            return self._build_result(key, 0.94, bbox, num_strokes, 3)

        if is_closed_single and num_segs == 4 and acute_spikes >= 2 and hv_ratio < 0.45 and diag_ratio >= 0.48 and upper_span < 0.58 * lower_span:
            key = "pyramid" if auto_3d else "triangle"
            return self._build_result(key, 0.89, bbox, num_strokes, 3)

        # --- 7. SQUARE / RECTANGLE / DIAMOND (4-5 dominant sides, single loop) ---
        if (is_closed_single or num_strokes <= 4) and 3 <= num_segs <= 5 and perim_ratio < 1.32:
            if diag_ratio > 0.65 and hv_ratio < 0.35:
                return self._build_result("diamond", 0.92, bbox, num_strokes, 4)
            if hv_ratio >= 0.48:
                if auto_3d:
                    return self._build_result("cube", 0.93, bbox, num_strokes, 4)
                key = "square" if 0.72 <= aspect <= 1.38 else "rectangle"
                return self._build_result(key, 0.94, bbox, num_strokes, 4)

        # --- 8. CIRCLE (Smooth closed single loop with >=6 RDP chords & low elliptical CV) ---
        if is_closed_single and s0_radial_cv < 0.105 and s0_segs >= 6 and 0.48 <= aspect <= 2.1 and acute_spikes == 0:
            key = "sphere" if auto_3d else "circle"
            conf = min(0.98, 0.88 + max(0.0, 0.10 - s0_radial_cv) * 0.9)
            return self._build_result(key, conf, bbox, num_strokes, num_segs)

        # Fallback check: closed 4-corner box with slightly rounded finger corners
        if is_closed_single and hv_ratio >= 0.52 and perim_ratio < 1.30:
            key = "cube" if auto_3d else ("square" if 0.72 <= aspect <= 1.38 else "rectangle")
            return self._build_result(key, 0.86, bbox, num_strokes, num_segs)

        # Fallback check: high-segment rectilinear box sketch -> Cube!
        if num_segs >= 6 and hv_ratio >= 0.38 and perim_ratio >= 1.22 and is_good_box_aspect:
            return self._build_result("cube", 0.85, bbox, num_strokes, num_segs)

        return self._build_result("freehand", 0.68, bbox, num_strokes, num_segs)

    def _build_result(
        self,
        shape: str,
        confidence: float,
        bbox: List[float],
        stroke_count: int,
        segment_count: int,
    ) -> Dict[str, Any]:
        return {
            "shape": shape,
            "label": SHAPE_LABELS.get(shape, shape.upper()),
            "is_3d": shape in IS_3D_SHAPE,
            "confidence": round(float(confidence), 3),
            "bbox": bbox,
            "stroke_count": stroke_count,
            "segment_count": segment_count,
        }
