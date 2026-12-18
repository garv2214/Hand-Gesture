"""
Verification suite for hand.ai Universal DrawingRecognizer.
Run: python3 -m backend.tests.test_drawing_recognizer
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from backend.vision.drawing_recognizer import (
    DrawingRecognizer,
    _arc_pts,
    _build_template_specs,
    _heart_pts,
    _poly_pts,
    roman_to_int,
)


def to_stroke_dicts(
    raw_strokes: List[List[Tuple[float, float]]],
    ox: float = 0.25,
    oy: float = 0.20,
    scale: float = 0.45,
    wobble: float = 0.008,
    aspect: float = 1.4,
) -> List[List[Dict[str, float]]]:
    """Converts normalized [0..1] glyph strokes into noisy canvas-space strokes."""
    out: List[List[Dict[str, float]]] = []
    for s_idx, st in enumerate(raw_strokes):
        pts: List[Dict[str, float]] = []
        # Densify polyline so wobble resembles natural hand-drawn ink
        for i in range(len(st) - 1):
            x0, y0 = st[i]
            x1, y1 = st[i + 1]
            steps = max(2, int(math.hypot(x1 - x0, y1 - y0) * 18))
            for k in range(steps):
                t = k / steps
                px = x0 + (x1 - x0) * t
                py = y0 + (y1 - y0) * t
                phase = (s_idx * 7 + i * 3 + k) * 0.7
                wx = wobble * math.sin(phase)
                wy = wobble * math.cos(phase * 1.3)
                pts.append({"x": (ox + (px * scale + wx)) / aspect, "y": oy + py * scale + wy})
        lx, ly = st[-1]
        pts.append({"x": (ox + lx * scale) / aspect, "y": oy + ly * scale})
        out.append(pts)
    return out


def compose_sequence(
    glyph_strokes_list: List[List[List[Tuple[float, float]]]],
    aspect: float = 1.5,
) -> List[List[Dict[str, float]]]:
    """Places multiple glyphs side-by-side horizontally (e.g. Roman XIV, VIII, IV)."""
    combined: List[List[Dict[str, float]]] = []
    n = len(glyph_strokes_list)
    glyph_w = min(0.24, 0.95 / max(1, n))
    gap = glyph_w * 0.34
    total_w = n * glyph_w + (n - 1) * gap
    start_x = (aspect - total_w) * 0.5
    for idx, g_strokes in enumerate(glyph_strokes_list):
        ox = start_x + idx * (glyph_w + gap)
        combined.extend(
            to_stroke_dicts(
                g_strokes,
                ox=ox,
                oy=0.25,
                scale=glyph_w * 1.05,
                wobble=0.005,
                aspect=aspect,
            )
        )
    return combined


def run_all() -> None:
    rec = DrawingRecognizer()
    aspect = 1.45

    # 1. Core 3D & 2D Shapes in AUTO mode
    shape_cases = {
        "cube": [
            _poly_pts([(0.18, 0.34), (0.64, 0.34), (0.64, 0.80), (0.18, 0.80), (0.18, 0.34)]),
            _poly_pts([(0.36, 0.16), (0.82, 0.16), (0.82, 0.62), (0.36, 0.62), (0.36, 0.16)]),
            _poly_pts([(0.18, 0.34), (0.36, 0.16)]),
            _poly_pts([(0.64, 0.34), (0.82, 0.16)]),
            _poly_pts([(0.64, 0.80), (0.82, 0.62)]),
        ],
        "cuboid": [
            _poly_pts([(0.06, 0.42), (0.76, 0.42), (0.76, 0.80), (0.06, 0.80), (0.06, 0.42)]),
            _poly_pts([(0.22, 0.24), (0.92, 0.24), (0.92, 0.62), (0.22, 0.62), (0.22, 0.24)]),
            _poly_pts([(0.06, 0.42), (0.22, 0.24)]),
            _poly_pts([(0.76, 0.42), (0.92, 0.24)]),
            _poly_pts([(0.76, 0.80), (0.92, 0.62)]),
        ],
        "cylinder": [
            _arc_pts(0.5, 0.23, 0.28, 0.10, 0, 360, 26),
            _poly_pts([(0.22, 0.23), (0.22, 0.77)]),
            _poly_pts([(0.78, 0.23), (0.78, 0.77)]),
            _arc_pts(0.5, 0.77, 0.28, 0.10, 0, 180, 16),
        ],
        "cone": [
            _poly_pts([(0.20, 0.75), (0.50, 0.14), (0.80, 0.75)]),
            _arc_pts(0.5, 0.75, 0.30, 0.11, 0, 360, 24),
        ],
        "sphere": [
            _arc_pts(0.5, 0.5, 0.36, 0.36, 0, 360, 32),
            _arc_pts(0.5, 0.5, 0.36, 0.12, 0, 180, 18),
        ],
        "circle": [_arc_pts(0.5, 0.5, 0.38, 0.38, 0, 360, 36)],
        "heart": [_heart_pts(1.0)],
        "triangle": [_poly_pts([(0.5, 0.14), (0.86, 0.84), (0.14, 0.84), (0.5, 0.14)])],
        "square": [_poly_pts([(0.18, 0.18), (0.82, 0.18), (0.82, 0.82), (0.18, 0.82), (0.18, 0.18)])],
        "rectangle": [_poly_pts([(0.10, 0.28), (0.90, 0.28), (0.90, 0.72), (0.10, 0.72), (0.10, 0.28)])],
        "diamond": [_poly_pts([(0.5, 0.12), (0.86, 0.5), (0.5, 0.88), (0.14, 0.5), (0.5, 0.12)])],
    }

    for expected, raw in shape_cases.items():
        res = rec.recognize(to_stroke_dicts(raw, aspect=aspect), mode="auto", aspect_ratio=aspect)
        assert res["key"] == expected, f"Shape {expected} misclassified as {res['key']} ({res['label']}, conf={res['confidence']})"
    print(f"[PASS] All {len(shape_cases)} 3D & 2D shapes recognized accurately in AUTO mode!")

    # 2. All 26 Letters A-Z (with noise)
    specs = _build_template_specs()
    letter_specs: Dict[str, List[List[Tuple[float, float]]]] = {}
    digit_specs: Dict[str, List[List[Tuple[float, float]]]] = {}
    roman_specs: Dict[str, List[List[Tuple[float, float]]]] = {}
    for key, cat, val, _label, strokes in specs:
        if cat == "letter" and val not in letter_specs:
            letter_specs[val] = strokes
        elif cat == "digit" and val not in digit_specs:
            digit_specs[val] = strokes
        elif cat == "roman" and val not in roman_specs:
            roman_specs[val] = strokes

    for ch, raw in sorted(letter_specs.items()):
        res = rec.recognize(to_stroke_dicts(raw, aspect=aspect, wobble=0.009), mode="letters", aspect_ratio=aspect)
        assert res["value"] == ch, f"Letter {ch} misclassified as {res['value']} (conf={res['confidence']})"
    print(f"[PASS] All {len(letter_specs)} letters (A-Z) recognized accurately!")

    # 3. All 10 Digits 0-9 (with noise)
    for d, raw in sorted(digit_specs.items()):
        res = rec.recognize(to_stroke_dicts(raw, aspect=aspect, wobble=0.009), mode="digits", aspect_ratio=aspect)
        assert res["value"] == d, f"Digit {d} misclassified as {res['value']} (conf={res['confidence']})"
    print(f"[PASS] All {len(digit_specs)} digits (0-9) recognized accurately!")

    # 4. Single & Multi-Character Roman Numerals in BOTH 'roman' and 'auto' modes
    roman_tests = [
        ("I", 1), ("II", 2), ("III", 3), ("IV", 4), ("V", 5),
        ("VI", 6), ("VII", 7), ("VIII", 8), ("IX", 9), ("X", 10),
        ("XII", 12), ("XIV", 14), ("XV", 15), ("XIX", 19), ("XX", 20),
        ("XL", 40), ("L", 50), ("XC", 90), ("C", 100), ("D", 500), ("M", 1000),
    ]
    for rstr, expected_val in roman_tests:
        assert roman_to_int(rstr) == expected_val
        glyph_list = [roman_specs[ch] for ch in rstr]
        if len(rstr) == 1:
            strokes = to_stroke_dicts(glyph_list[0], aspect=aspect)
            res = rec.recognize(strokes, mode="roman", aspect_ratio=aspect)
        else:
            strokes = compose_sequence(glyph_list, aspect=1.6)
            res = rec.recognize(strokes, mode="auto", aspect_ratio=1.6)
        assert res["category"] == "roman" and res["value"] == rstr and res["roman_value"] == expected_val, (
            f"Roman {rstr} ({expected_val}) failed -> got {res}"
        )
    print(f"[PASS] All {len(roman_tests)} single & multi-character Roman numerals recognized accurately!")


if __name__ == "__main__":
    run_all()
