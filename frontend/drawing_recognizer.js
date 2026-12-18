/**
 * hand.ai // Universal Air-Canvas Drawing Recognition & Vector Snap Engine (Edge JS)
 * 1:1 mirror of backend/vision/drawing_recognizer.py for zero-latency client/GitHub Pages/Vercel inference.
 *
 * Recognizes:
 *   - 3D Solids: Cube, Cuboid, Cylinder, Cone, Pyramid, Sphere
 *   - 2D Shapes: Circle, Oval, Heart, Square, Rectangle, Triangle, Diamond, 5-Point Star, Pentagon, Hexagon, Arrow, Line
 *   - Letters:   A-Z (single & multi-stroke + multi-letter words)
 *   - Digits:    0-9 (single & multi-digit numbers)
 *   - Roman:     I, V, X, L, C, D, M & multi-character Roman numerals (II, III, IV, VI, VII, VIII, IX, XII, XIV, XX, XL, ...)
 */

(function (global) {
  'use strict';

  const GRID_SIZE = 24;
  const GRID_LEN = GRID_SIZE * GRID_SIZE;
  const ROMAN_REGEX = /^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$/;
  const ROMAN_VALUES = { I: 1, V: 5, X: 10, L: 50, C: 100, D: 500, M: 1000 };
  const IS_3D_SHAPES = new Set(['cube', 'cuboid', 'cylinder', 'cone', 'pyramid', 'sphere']);

  const SHAPE_LABELS = {
    cube: '3D CUBE',
    cuboid: '3D CUBOID',
    cylinder: '3D CYLINDER',
    cone: '3D CONE',
    pyramid: '3D PYRAMID',
    sphere: '3D SPHERE',
    circle: 'CIRCLE',
    oval: 'OVAL',
    heart: 'HEART',
    square: 'SQUARE',
    rectangle: 'RECTANGLE',
    triangle: 'TRIANGLE',
    diamond: 'DIAMOND',
    star: '5-POINT STAR',
    pentagon: 'PENTAGON',
    hexagon: 'HEXAGON',
    arrow: 'ARROW',
    line: 'LINE',
    freehand: 'FREEHAND SKETCH',
  };

  function romanToInt(seq) {
    const s = String(seq || '').trim().toUpperCase();
    if (!s || !ROMAN_REGEX.test(s)) return null;
    let total = 0;
    let prev = 0;
    for (let i = s.length - 1; i >= 0; i--) {
      const v = ROMAN_VALUES[s[i]];
      if (v < prev) total -= v;
      else {
        total += v;
        prev = v;
      }
    }
    return total > 0 ? total : null;
  }

  // --- Polyline Generators ---
  function arcPts(cx, cy, rx, ry, deg0, deg1, steps = 24) {
    const pts = [];
    for (let i = 0; i <= steps; i++) {
      const a = ((deg0 + (deg1 - deg0) * (i / steps)) * Math.PI) / 180;
      pts.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a)]);
    }
    return pts;
  }

  function heartPts(scaleX = 1.0) {
    const pts = [];
    const steps = 48;
    for (let i = 0; i <= steps; i++) {
      const t = (2 * Math.PI * i) / steps;
      const x = 16 * Math.pow(Math.sin(t), 3) * scaleX;
      const y = -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t));
      pts.push([0.5 + x / 38, 0.46 + y / 38]);
    }
    return pts;
  }

  // --- Geometry Helpers ---
  function dist2D(a, b) {
    return Math.hypot(a[0] - b[0], a[1] - b[1]);
  }

  function ptSegDist(pt, a, b) {
    const abx = b[0] - a[0];
    const aby = b[1] - a[1];
    const denom = abx * abx + aby * aby;
    if (denom < 1e-10) return Math.hypot(pt[0] - a[0], pt[1] - a[1]);
    const t = Math.max(0, Math.min(1, ((pt[0] - a[0]) * abx + (pt[1] - a[1]) * aby) / denom));
    return Math.hypot(pt[0] - (a[0] + t * abx), pt[1] - (a[1] + t * aby));
  }

  function rdp(points, eps) {
    if (points.length <= 2) return points;
    const a = points[0];
    const b = points[points.length - 1];
    let maxD = -1;
    let idx = 0;
    for (let i = 1; i < points.length - 1; i++) {
      const d = ptSegDist(points[i], a, b);
      if (d > maxD) {
        maxD = d;
        idx = i;
      }
    }
    if (maxD > eps) {
      const left = rdp(points.slice(0, idx + 1), eps);
      const right = rdp(points.slice(idx), eps);
      return left.slice(0, -1).concat(right);
    }
    return [a, b];
  }

  function segmentsIntersect(p1, p2, p3, p4) {
    if (dist2D(p1, p3) < 1e-4 || dist2D(p1, p4) < 1e-4 || dist2D(p2, p3) < 1e-4 || dist2D(p2, p4) < 1e-4) {
      return false;
    }
    const ccw = (u, v, w) => (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]);
    const d1 = ccw(p1, p2, p3);
    const d2 = ccw(p1, p2, p4);
    const d3 = ccw(p3, p4, p1);
    const d4 = ccw(p3, p4, p2);
    return d1 * d2 < 0 && d3 * d4 < 0;
  }

  function interiorAngles(poly, closed) {
    if (poly.length < 3) return [];
    const pts = closed && dist2D(poly[0], poly[poly.length - 1]) < 1e-5 ? poly.slice(0, -1) : poly;
    const m = pts.length;
    if (m < 3) return [];
    const angles = [];
    const start = closed ? 0 : 1;
    const end = closed ? m : m - 1;
    for (let i = start; i < end; i++) {
      const prev = pts[(i - 1 + m) % m];
      const curr = pts[i];
      const next = pts[(i + 1) % m];
      const v1x = prev[0] - curr[0], v1y = prev[1] - curr[1];
      const v2x = next[0] - curr[0], v2y = next[1] - curr[1];
      const n1 = Math.hypot(v1x, v1y);
      const n2 = Math.hypot(v2x, v2y);
      if (n1 > 1e-6 && n2 > 1e-6) {
        const c = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (n1 * n2)));
        angles.push((Math.acos(c) * 180) / Math.PI);
      }
    }
    return angles;
  }

  // --- Feature Extraction (24x24 Fine + Coarse Soft Raster + 3x3x4 HOG) ---
  function extractFeatures(strokes) {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const st of strokes) {
      for (const p of st) {
        if (p[0] < minX) minX = p[0];
        if (p[1] < minY) minY = p[1];
        if (p[0] > maxX) maxX = p[0];
        if (p[1] > maxY) maxY = p[1];
      }
    }
    const w = Math.max(1e-4, maxX - minX);
    const h = Math.max(1e-4, maxY - minY);
    const span = Math.max(w, h);
    const aspect = w / h;

    const pad = 2.5;
    const inner = GRID_SIZE - 2 * pad;
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    let scaleX = inner / span;
    let scaleY = inner / span;
    if (aspect >= 0.20 && aspect < 0.52) {
      const targetW = inner * (0.58 + 0.14 * ((aspect - 0.20) / 0.32));
      scaleX = targetW / w;
      scaleY = inner / h;
    }
    const halfG = (GRID_SIZE - 1) * 0.5;

    const minD2 = new Float32Array(GRID_LEN);
    minD2.fill(1e9);
    const hog = new Float32Array(36);
    let closedLoops = 0;

    for (const st of strokes) {
      let stLen = 0;
      for (let i = 0; i < st.length - 1; i++) stLen += dist2D(st[i], st[i + 1]);
      if (stLen > 0.35 * span && dist2D(st[0], st[st.length - 1]) < 0.24 * span) {
        closedLoops += 1;
      }

      for (let i = 0; i < st.length - 1; i++) {
        const ax = (st[i][0] - cx) * scaleX + halfG;
        const ay = (st[i][1] - cy) * scaleY + halfG;
        const bx = (st[i + 1][0] - cx) * scaleX + halfG;
        const by = (st[i + 1][1] - cy) * scaleY + halfG;
        const abx = bx - ax;
        const aby = by - ay;
        const segLen2 = abx * abx + aby * aby;

        for (let gy = 0; gy < GRID_SIZE; gy++) {
          const rowOff = gy * GRID_SIZE;
          for (let gx = 0; gx < GRID_SIZE; gx++) {
            let d2;
            if (segLen2 < 1e-6) {
              const dx = gx - ax, dy = gy - ay;
              d2 = dx * dx + dy * dy;
            } else {
              let t = ((gx - ax) * abx + (gy - ay) * aby) / segLen2;
              if (t < 0) t = 0;
              else if (t > 1) t = 1;
              const dx = gx - (ax + t * abx);
              const dy = gy - (ay + t * aby);
              d2 = dx * dx + dy * dy;
            }
            if (d2 < minD2[rowOff + gx]) minD2[rowOff + gx] = d2;
          }
        }

        if (segLen2 >= 1e-6) {
          const segLen = Math.sqrt(segLen2);
          const mx = (ax + bx) * 0.5;
          const my = (ay + by) * 0.5;
          const cellX = Math.min(2, Math.max(0, Math.floor((mx - pad) / (inner / 3))));
          const cellY = Math.min(2, Math.max(0, Math.floor((my - pad) / (inner / 3))));
          let ang = (Math.atan2(aby, abx) * 180) / Math.PI;
          ang = ((ang % 180) + 180) % 180;
          const binF = ang / 45;
          const b0 = Math.floor(binF) % 4;
          const b1 = (b0 + 1) % 4;
          const frac = binF - Math.floor(binF);
          const base = (cellY * 3 + cellX) * 4;
          hog[base + b0] += segLen * (1 - frac);
          hog[base + b1] += segLen * frac;
        }
      }
    }

    const fine = new Float32Array(GRID_LEN);
    const coarse = new Float32Array(GRID_LEN);
    const invF = -1 / (2 * 0.92 * 0.92);
    const invC = -1 / (2 * 1.95 * 1.95);
    let fn2 = 0, cn2 = 0, hn2 = 0;

    for (let i = 0; i < GRID_LEN; i++) {
      const fv = Math.exp(minD2[i] * invF);
      const cv = Math.exp(minD2[i] * invC);
      fine[i] = fv;
      coarse[i] = cv;
      fn2 += fv * fv;
      cn2 += cv * cv;
    }
    for (let i = 0; i < 36; i++) hn2 += hog[i] * hog[i];

    const fn = Math.sqrt(fn2);
    const cn = Math.sqrt(cn2);
    const hn = Math.sqrt(hn2);
    if (fn > 1e-6) for (let i = 0; i < GRID_LEN; i++) fine[i] /= fn;
    if (cn > 1e-6) for (let i = 0; i < GRID_LEN; i++) coarse[i] /= cn;
    if (hn > 1e-6) for (let i = 0; i < 36; i++) hog[i] /= hn;

    return { fine, coarse, hog, aspect, strokeCount: strokes.length, closedLoops };
  }

  function dotVec(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  // --- Canonical Multi-Variant Template Library ---
  function buildTemplates() {
    const list = [];
    const add = (key, category, value, label, strokes) => {
      list.push({ key, category, value, label, features: extractFeatures(strokes) });
    };

    // DIGITS 0-9
    add('digit_0', 'digit', '0', 'DIGIT 0', [arcPts(0.5, 0.5, 0.28, 0.42, -90, 270, 32)]);
    add('digit_0', 'digit', '0', 'DIGIT 0', [arcPts(0.5, 0.5, 0.24, 0.43, -90, 270, 32)]);
    add('digit_1', 'digit', '1', 'DIGIT 1', [[[0.5, 0.1], [0.5, 0.9]]]);
    add('digit_1', 'digit', '1', 'DIGIT 1', [[[0.34, 0.24], [0.5, 0.1], [0.5, 0.9]]]);
    add('digit_1', 'digit', '1', 'DIGIT 1', [[[0.32, 0.24], [0.5, 0.1], [0.5, 0.9]], [[0.28, 0.9], [0.72, 0.9]]]);
    add('digit_2', 'digit', '2', 'DIGIT 2', [arcPts(0.5, 0.3, 0.24, 0.2, 195, 395, 18).concat([[0.26, 0.88], [0.76, 0.88]])]);
    add('digit_2', 'digit', '2', 'DIGIT 2', [arcPts(0.5, 0.28, 0.22, 0.18, 185, 385, 16).concat([[0.3, 0.85], [0.75, 0.85]])]);
    add('digit_3', 'digit', '3', 'DIGIT 3', [arcPts(0.48, 0.3, 0.23, 0.2, 215, 450, 16).concat(arcPts(0.48, 0.7, 0.25, 0.2, -90, 145, 16))]);
    add('digit_3', 'digit', '3', 'DIGIT 3', [[[0.26, 0.14], [0.72, 0.14], [0.48, 0.46]].concat(arcPts(0.48, 0.69, 0.24, 0.21, -85, 145, 16))]);
    add('digit_4', 'digit', '4', 'DIGIT 4', [[[0.64, 0.1], [0.24, 0.62], [0.78, 0.62]], [[0.64, 0.1], [0.64, 0.9]]]);
    add('digit_4', 'digit', '4', 'DIGIT 4', [[[0.3, 0.12], [0.26, 0.56], [0.76, 0.56]], [[0.64, 0.12], [0.64, 0.9]]]);
    add('digit_5', 'digit', '5', 'DIGIT 5', [[[0.72, 0.12], [0.3, 0.12], [0.28, 0.45]].concat(arcPts(0.49, 0.67, 0.25, 0.23, -110, 155, 18))]);
    add('digit_5', 'digit', '5', 'DIGIT 5', [[[0.3, 0.12], [0.28, 0.46]].concat(arcPts(0.49, 0.68, 0.24, 0.22, -110, 155, 18)), [[0.3, 0.12], [0.74, 0.12]]]);
    add('digit_6', 'digit', '6', 'DIGIT 6', [arcPts(0.54, 0.42, 0.28, 0.34, -55, -185, 14).concat(arcPts(0.5, 0.68, 0.24, 0.22, 180, 540, 20))]);
    add('digit_7', 'digit', '7', 'DIGIT 7', [[[0.24, 0.14], [0.76, 0.14], [0.4, 0.9]]]);
    add('digit_7', 'digit', '7', 'DIGIT 7', [[[0.24, 0.14], [0.76, 0.14], [0.4, 0.9]], [[0.36, 0.52], [0.68, 0.52]]]);
    add('digit_8', 'digit', '8', 'DIGIT 8', [arcPts(0.5, 0.31, 0.21, 0.19, 90, 450, 20), arcPts(0.5, 0.69, 0.24, 0.21, -90, 270, 20)]);
    add('digit_9', 'digit', '9', 'DIGIT 9', [arcPts(0.48, 0.32, 0.23, 0.2, 0, 360, 20), [[0.71, 0.32], [0.64, 0.9]]]);
    add('digit_9', 'digit', '9', 'DIGIT 9', [arcPts(0.48, 0.32, 0.23, 0.2, 0, 360, 20), [[0.71, 0.32], [0.66, 0.76]].concat(arcPts(0.48, 0.74, 0.18, 0.16, 0, 150, 10))]);

    // LETTERS A-Z
    add('letter_A', 'letter', 'A', 'LETTER A', [[[0.2, 0.9], [0.5, 0.1], [0.8, 0.9]], [[0.31, 0.62], [0.69, 0.62]]]);
    add('letter_B', 'letter', 'B', 'LETTER B', [
      [[0.26, 0.1], [0.26, 0.9]],
      [[0.26, 0.1], [0.54, 0.1]].concat(arcPts(0.54, 0.29, 0.2, 0.19, -90, 90, 14), [[0.26, 0.48]]),
      [[0.26, 0.48], [0.56, 0.48]].concat(arcPts(0.56, 0.69, 0.22, 0.21, -90, 90, 14), [[0.26, 0.9]]),
    ]);
    add('letter_C', 'letter', 'C', 'LETTER C', [arcPts(0.54, 0.5, 0.32, 0.4, -45, -315, 26)]);
    add('letter_D', 'letter', 'D', 'LETTER D', [[[0.26, 0.1], [0.26, 0.9]], [[0.26, 0.1], [0.48, 0.1]].concat(arcPts(0.48, 0.5, 0.28, 0.4, -90, 90, 20), [[0.26, 0.9]])]);
    add('letter_E', 'letter', 'E', 'LETTER E', [[[0.74, 0.12], [0.26, 0.12], [0.26, 0.88], [0.74, 0.88]], [[0.26, 0.5], [0.66, 0.5]]]);
    add('letter_F', 'letter', 'F', 'LETTER F', [[[0.74, 0.12], [0.26, 0.12], [0.26, 0.88]], [[0.26, 0.5], [0.64, 0.5]]]);
    add('letter_G', 'letter', 'G', 'LETTER G', [arcPts(0.52, 0.5, 0.32, 0.4, -42, -355, 26).concat([[0.82, 0.52], [0.54, 0.52]])]);
    add('letter_G', 'letter', 'G', 'LETTER G', [arcPts(0.52, 0.5, 0.32, 0.4, -45, -345, 24).concat([[0.82, 0.54], [0.56, 0.54]]), [[0.82, 0.54], [0.82, 0.86]]]);
    add('letter_H', 'letter', 'H', 'LETTER H', [[[0.24, 0.1], [0.24, 0.9]], [[0.76, 0.1], [0.76, 0.9]], [[0.24, 0.5], [0.76, 0.5]]]);
    add('letter_I', 'letter', 'I', 'LETTER I', [[[0.5, 0.12], [0.5, 0.88]], [[0.28, 0.12], [0.72, 0.12]], [[0.28, 0.88], [0.72, 0.88]]]);
    add('letter_I', 'letter', 'I', 'LETTER I', [[[0.5, 0.1], [0.5, 0.9]]]);
    add('letter_J', 'letter', 'J', 'LETTER J', [[[0.66, 0.12], [0.66, 0.68]].concat(arcPts(0.46, 0.68, 0.2, 0.2, 0, 175, 14))]);
    add('letter_J', 'letter', 'J', 'LETTER J', [[[0.34, 0.12], [0.76, 0.12]], [[0.62, 0.12], [0.62, 0.68]].concat(arcPts(0.44, 0.68, 0.18, 0.2, 0, 175, 14))]);
    add('letter_K', 'letter', 'K', 'LETTER K', [[[0.26, 0.1], [0.26, 0.9]], [[0.76, 0.12], [0.26, 0.52], [0.78, 0.9]]]);
    add('letter_L', 'letter', 'L', 'LETTER L', [[[0.26, 0.1], [0.26, 0.88], [0.76, 0.88]]]);
    add('letter_M', 'letter', 'M', 'LETTER M', [[[0.16, 0.9], [0.22, 0.12], [0.5, 0.58], [0.78, 0.12], [0.84, 0.9]]]);
    add('letter_N', 'letter', 'N', 'LETTER N', [[[0.24, 0.9], [0.24, 0.12], [0.76, 0.88], [0.76, 0.12]]]);
    add('letter_O', 'letter', 'O', 'LETTER O', [arcPts(0.5, 0.5, 0.34, 0.4, -90, 270, 32)]);
    add('letter_P', 'letter', 'P', 'LETTER P', [[[0.28, 0.1], [0.28, 0.9]], [[0.28, 0.1], [0.54, 0.1]].concat(arcPts(0.54, 0.32, 0.22, 0.22, -90, 90, 16), [[0.28, 0.54]])]);
    add('letter_Q', 'letter', 'Q', 'LETTER Q', [arcPts(0.48, 0.48, 0.32, 0.36, -90, 270, 28), [[0.56, 0.64], [0.84, 0.92]]]);
    add('letter_R', 'letter', 'R', 'LETTER R', [
      [[0.26, 0.1], [0.26, 0.9]],
      [[0.26, 0.1], [0.54, 0.1]].concat(arcPts(0.54, 0.31, 0.22, 0.21, -90, 90, 16), [[0.26, 0.52]]),
      [[0.48, 0.52], [0.78, 0.9]],
    ]);
    add('letter_S', 'letter', 'S', 'LETTER S', [arcPts(0.5, 0.3, 0.24, 0.19, -25, -265, 16).concat(arcPts(0.5, 0.7, 0.25, 0.2, -85, 160, 16))]);
    add('letter_T', 'letter', 'T', 'LETTER T', [[[0.18, 0.14], [0.82, 0.14]], [[0.5, 0.14], [0.5, 0.9]]]);
    add('letter_U', 'letter', 'U', 'LETTER U', [[[0.24, 0.12], [0.24, 0.64]].concat(arcPts(0.5, 0.64, 0.26, 0.24, 180, 0, 16), [[0.76, 0.12]])]);
    add('letter_V', 'letter', 'V', 'LETTER V', [[[0.2, 0.12], [0.5, 0.9], [0.8, 0.12]]]);
    add('letter_W', 'letter', 'W', 'LETTER W', [[[0.12, 0.14], [0.3, 0.88], [0.5, 0.42], [0.7, 0.88], [0.88, 0.14]]]);
    add('letter_X', 'letter', 'X', 'LETTER X', [[[0.22, 0.12], [0.78, 0.88]], [[0.78, 0.12], [0.22, 0.88]]]);
    add('letter_Y', 'letter', 'Y', 'LETTER Y', [[[0.2, 0.12], [0.5, 0.52], [0.8, 0.12]], [[0.5, 0.52], [0.5, 0.9]]]);
    add('letter_Z', 'letter', 'Z', 'LETTER Z', [[[0.22, 0.14], [0.78, 0.14], [0.22, 0.86], [0.78, 0.86]]]);

    // ROMAN SINGLE SYMBOLS
    add('roman_I', 'roman', 'I', 'ROMAN I (1)', [[[0.5, 0.12], [0.5, 0.88]], [[0.28, 0.12], [0.72, 0.12]], [[0.28, 0.88], [0.72, 0.88]]]);
    add('roman_I', 'roman', 'I', 'ROMAN I (1)', [[[0.5, 0.1], [0.5, 0.9]]]);
    add('roman_V', 'roman', 'V', 'ROMAN V (5)', [[[0.2, 0.12], [0.5, 0.9], [0.8, 0.12]]]);
    add('roman_X', 'roman', 'X', 'ROMAN X (10)', [[[0.22, 0.12], [0.78, 0.88]], [[0.78, 0.12], [0.22, 0.88]]]);
    add('roman_L', 'roman', 'L', 'ROMAN L (50)', [[[0.26, 0.1], [0.26, 0.88], [0.76, 0.88]]]);
    add('roman_C', 'roman', 'C', 'ROMAN C (100)', [arcPts(0.54, 0.5, 0.32, 0.4, -45, -315, 26)]);
    add('roman_D', 'roman', 'D', 'ROMAN D (500)', [[[0.26, 0.1], [0.26, 0.9]], [[0.26, 0.1], [0.48, 0.1]].concat(arcPts(0.48, 0.5, 0.28, 0.4, -90, 90, 20), [[0.26, 0.9]])]);
    add('roman_M', 'roman', 'M', 'ROMAN M (1000)', [[[0.16, 0.9], [0.22, 0.12], [0.5, 0.58], [0.78, 0.12], [0.84, 0.9]]]);

    // 2D SHAPES
    add('circle', 'shape2d', 'circle', 'CIRCLE', [arcPts(0.5, 0.5, 0.38, 0.38, 0, 360, 36)]);
    add('oval', 'shape2d', 'oval', 'OVAL', [arcPts(0.5, 0.5, 0.44, 0.24, 0, 360, 36)]);
    add('heart', 'shape2d', 'heart', 'HEART', [heartPts(1.0)]);
    add('heart', 'shape2d', 'heart', 'HEART', [heartPts(1.18)]);
    add('square', 'shape2d', 'square', 'SQUARE', [[[0.18, 0.18], [0.82, 0.18], [0.82, 0.82], [0.18, 0.82], [0.18, 0.18]]]);
    add('rectangle', 'shape2d', 'rectangle', 'RECTANGLE', [[[0.1, 0.26], [0.9, 0.26], [0.9, 0.74], [0.1, 0.74], [0.1, 0.26]]]);
    add('triangle', 'shape2d', 'triangle', 'TRIANGLE', [[[0.5, 0.14], [0.86, 0.84], [0.14, 0.84], [0.5, 0.14]]]);
    add('diamond', 'shape2d', 'diamond', 'DIAMOND', [[[0.5, 0.12], [0.86, 0.5], [0.5, 0.88], [0.14, 0.5], [0.5, 0.12]]]);
    const starV = [];
    for (let k = 0; k < 6; k++) {
      const a = ((-90 + k * 144) * Math.PI) / 180;
      starV.push([0.5 + 0.38 * Math.cos(a), 0.52 + 0.38 * Math.sin(a)]);
    }
    add('star', 'shape2d', 'star', '5-POINT STAR', [starV]);
    const pentV = Array.from({ length: 6 }, (_, k) => {
      const a = ((-90 + k * 72) * Math.PI) / 180;
      return [0.5 + 0.38 * Math.cos(a), 0.52 + 0.38 * Math.sin(a)];
    });
    add('pentagon', 'shape2d', 'pentagon', 'PENTAGON', [pentV]);
    const hexV = Array.from({ length: 7 }, (_, k) => {
      const a = (k * 60 * Math.PI) / 180;
      return [0.5 + 0.38 * Math.cos(a), 0.5 + 0.38 * Math.sin(a)];
    });
    add('hexagon', 'shape2d', 'hexagon', 'HEXAGON', [hexV]);
    add('arrow', 'shape2d', 'arrow', 'ARROW', [[[0.14, 0.5], [0.86, 0.5]], [[0.64, 0.28], [0.86, 0.5], [0.64, 0.72]]]);

    // 3D SOLIDS: Cube, Cuboid, Cylinder, Cone, Pyramid, Sphere
    add('cube', 'shape3d', 'cube', '3D CUBE', [
      [[0.18, 0.34], [0.64, 0.34], [0.64, 0.82], [0.18, 0.82], [0.18, 0.34]],
      [[0.36, 0.16], [0.82, 0.16], [0.82, 0.64], [0.36, 0.64], [0.36, 0.16]],
      [[0.18, 0.34], [0.36, 0.16]], [[0.64, 0.34], [0.82, 0.16]],
      [[0.64, 0.82], [0.82, 0.64]], [[0.18, 0.82], [0.36, 0.64]],
    ]);
    add('cube', 'shape3d', 'cube', '3D CUBE', [
      [[0.18, 0.34], [0.66, 0.34], [0.66, 0.82], [0.18, 0.82], [0.18, 0.34]],
      [[0.18, 0.34], [0.36, 0.16], [0.84, 0.16], [0.84, 0.64], [0.66, 0.82]],
      [[0.66, 0.34], [0.84, 0.16]],
    ]);
    add('cube', 'shape3d', 'cube', '3D CUBE', [
      [[0.5, 0.12], [0.84, 0.31], [0.84, 0.69], [0.5, 0.88], [0.16, 0.69], [0.16, 0.31], [0.5, 0.12]],
      [[0.16, 0.31], [0.5, 0.5], [0.84, 0.31]],
      [[0.5, 0.5], [0.5, 0.88]],
    ]);
    add('cuboid', 'shape3d', 'cuboid', '3D CUBOID', [
      [[0.08, 0.42], [0.72, 0.42], [0.72, 0.82], [0.08, 0.82], [0.08, 0.42]],
      [[0.24, 0.24], [0.88, 0.24], [0.88, 0.64], [0.24, 0.64], [0.24, 0.24]],
      [[0.08, 0.42], [0.24, 0.24]], [[0.72, 0.42], [0.88, 0.24]],
      [[0.72, 0.82], [0.88, 0.64]], [[0.08, 0.82], [0.24, 0.64]],
    ]);
    add('cuboid', 'shape3d', 'cuboid', '3D CUBOID', [
      [[0.08, 0.42], [0.72, 0.42], [0.72, 0.82], [0.08, 0.82], [0.08, 0.42]],
      [[0.08, 0.42], [0.24, 0.24], [0.88, 0.24], [0.88, 0.64], [0.72, 0.82]],
      [[0.72, 0.42], [0.88, 0.24]],
    ]);
    add('cuboid', 'shape3d', 'cuboid', '3D CUBOID', [
      [[0.26, 0.24], [0.58, 0.24], [0.58, 0.9], [0.26, 0.9], [0.26, 0.24]],
      [[0.26, 0.24], [0.4, 0.1], [0.72, 0.1], [0.72, 0.76], [0.58, 0.9]],
      [[0.58, 0.24], [0.72, 0.1]],
    ]);
    add('cylinder', 'shape3d', 'cylinder', '3D CYLINDER', [
      arcPts(0.5, 0.24, 0.28, 0.11, 0, 360, 28),
      [[0.22, 0.24], [0.22, 0.76]],
      [[0.78, 0.24], [0.78, 0.76]],
      arcPts(0.5, 0.76, 0.28, 0.11, 0, 180, 18),
    ]);
    add('cylinder', 'shape3d', 'cylinder', '3D CYLINDER', [
      arcPts(0.5, 0.24, 0.28, 0.11, 0, 360, 28),
      [[0.22, 0.24], [0.22, 0.76]].concat(arcPts(0.5, 0.76, 0.28, 0.11, 180, 0, 18), [[0.78, 0.24]]),
    ]);
    add('cylinder', 'shape3d', 'cylinder', '3D CYLINDER', [
      arcPts(0.5, 0.24, 0.28, 0.11, 0, 360, 28),
      [[0.22, 0.24], [0.22, 0.76]],
      [[0.78, 0.24], [0.78, 0.76]],
      arcPts(0.5, 0.76, 0.28, 0.11, 0, 360, 28),
    ]);
    add('cone', 'shape3d', 'cone', '3D CONE', [
      [[0.2, 0.74], [0.5, 0.14], [0.8, 0.74]],
      arcPts(0.5, 0.74, 0.3, 0.11, 0, 360, 28),
    ]);
    add('cone', 'shape3d', 'cone', '3D CONE', [
      [[0.2, 0.74], [0.5, 0.14], [0.8, 0.74]],
      arcPts(0.5, 0.74, 0.3, 0.11, 0, 180, 18),
    ]);
    add('pyramid', 'shape3d', 'pyramid', '3D PYRAMID', [
      [[0.16, 0.76], [0.5, 0.14], [0.72, 0.84], [0.16, 0.76]],
      [[0.5, 0.14], [0.86, 0.66], [0.72, 0.84]],
    ]);
    add('sphere', 'shape3d', 'sphere', '3D SPHERE', [
      arcPts(0.5, 0.5, 0.36, 0.36, 0, 360, 32),
      arcPts(0.5, 0.5, 0.36, 0.13, 0, 180, 18),
    ]);

    return list;
  }

  const TEMPLATES = buildTemplates();

  function cleanStrokes(rawStrokes, aspectRatio = 1.0) {
    const ar = Math.max(0.25, Math.min(4.0, Number(aspectRatio) || 1.0));
    const clean = [];
    for (const st of rawStrokes || []) {
      if (!st || st.length < 2) continue;
      const pts = [];
      for (const p of st) {
        const pt = [Number(p.x) * ar, Number(p.y)];
        if (pts.length === 0 || dist2D(pts[pts.length - 1], pt) > 1e-4) {
          pts.push(pt);
        }
      }
      if (pts.length >= 2) clean.push(pts);
    }
    return clean;
  }

  function clusterGlyphs(strokes) {
    const n = strokes.length;
    if (n <= 1) return n === 1 ? [strokes] : [];

    const boxes = strokes.map((st) => {
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const p of st) {
        if (p[0] < x0) x0 = p[0];
        if (p[1] < y0) y0 = p[1];
        if (p[0] > x1) x1 = p[0];
        if (p[1] > y1) y1 = p[1];
      }
      return [x0, y0, x1, y1];
    });

    let gMinY = Infinity, gMaxY = -Infinity;
    for (const b of boxes) {
      if (b[1] < gMinY) gMinY = b[1];
      if (b[3] > gMaxY) gMaxY = b[3];
    }
    const totalH = Math.max(1e-4, gMaxY - gMinY);
    const proxThresh = 0.105 * totalH;

    const parent = Array.from({ length: n }, (_, i) => i);
    const find = (a) => (parent[a] === a ? a : (parent[a] = find(parent[a])));
    const union = (a, b) => {
      const ra = find(a), rb = find(b);
      if (ra !== rb) parent[ra] = rb;
    };

    for (let i = 0; i < n; i++) {
      const [x0a, y0a, x1a, y1a] = boxes[i];
      const wa = Math.max(1e-4, x1a - x0a);
      for (let j = i + 1; j < n; j++) {
        const [x0b, y0b, x1b, y1b] = boxes[j];
        const wb = Math.max(1e-4, x1b - x0b);

        const xOv = Math.min(x1a, x1b) - Math.max(x0a, x0b);
        const yGap = Math.max(0, Math.max(y0a - y1b, y0b - y1a));
        const minW = Math.min(wa, wb);
        const containsStem = xOv >= -0.015 * totalH && minW < 0.04 * totalH;
        if ((containsStem || xOv >= 0.22 * minW) && yGap <= 0.35 * totalH) {
          union(i, j);
          continue;
        }

        const xGap = Math.max(0, Math.max(x0a - x1b, x0b - x1a));
        if (xGap > proxThresh || yGap > proxThresh) continue;

        const stepA = Math.max(1, Math.floor(strokes[i].length / 24));
        const stepB = Math.max(1, Math.floor(strokes[j].length / 24));
        let minD = Infinity;
        for (let ia = 0; ia < strokes[i].length; ia += stepA) {
          for (let ib = 0; ib < strokes[j].length; ib += stepB) {
            const d = dist2D(strokes[i][ia], strokes[j][ib]);
            if (d < minD) minD = d;
          }
        }
        if (minD <= proxThresh) union(i, j);
      }
    }

    const groups = new Map();
    for (let i = 0; i < n; i++) {
      const r = find(i);
      if (!groups.has(r)) groups.set(r, []);
      groups.get(r).push(strokes[i]);
    }
    return Array.from(groups.values()).sort((ga, gb) => {
      const ma = Math.min(...ga.flat().map((p) => p[0]));
      const mb = Math.min(...gb.flat().map((p) => p[0]));
      return ma - mb;
    });
  }

  function templateScores(feats, allowedCats) {
    const best = new Map();
    for (const tpl of TEMPLATES) {
      if (allowedCats && !allowedCats.has(tpl.category)) continue;
      const fineSim = dotVec(feats.fine, tpl.features.fine);
      const coarseSim = dotVec(feats.coarse, tpl.features.coarse);
      const hogSim = dotVec(feats.hog, tpl.features.hog);
      const logAr = Math.abs(Math.log((feats.aspect + 0.08) / (tpl.features.aspect + 0.08)));
      const arScore = Math.exp(-0.42 * logAr * logAr);

      let score = 0.46 * fineSim + 0.26 * coarseSim + 0.20 * hogSim + 0.08 * arScore;
      if (tpl.features.closedLoops > 0 && feats.closedLoops > 0) score += 0.025;
      else if (tpl.features.closedLoops === 0 && feats.closedLoops === 0) score += 0.015;

      const prev = best.get(tpl.key);
      if (!prev || score > prev.score) {
        best.set(tpl.key, {
          key: tpl.key,
          category: tpl.category,
          value: tpl.value,
          label: tpl.label,
          score,
        });
      }
    }
    return Array.from(best.values()).sort((a, b) => b.score - a.score);
  }

  function geometricAnalysis(strokes) {
    const boosts = {};
    const allPts = strokes.flat();
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of allPts) {
      if (p[0] < minX) minX = p[0];
      if (p[1] < minY) minY = p[1];
      if (p[0] > maxX) maxX = p[0];
      if (p[1] > maxY) maxY = p[1];
    }
    const w = Math.max(1e-4, maxX - minX);
    const h = Math.max(1e-4, maxY - minY);
    const diag = Math.hypot(w, h);
    const aspect = w / h;
    const numStrokes = strokes.length;

    let totalLen = 0;
    for (const st of strokes) {
      for (let i = 0; i < st.length - 1; i++) totalLen += dist2D(st[i], st[i + 1]);
    }
    const perimRatio = totalLen / Math.max(1e-4, 2 * (w + h));

    const eps = 0.055 * diag;
    const rdpStrokes = strokes.map((st) => rdp(st, eps));
    const segments = [];
    for (const rst of rdpStrokes) {
      for (let i = 0; i < rst.length - 1; i++) {
        const a = rst[i], b = rst[i + 1];
        const slen = dist2D(a, b);
        if (slen > 0.04 * diag) {
          const ang = Math.abs((Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI) % 180;
          segments.push([a, b, slen, ang]);
        }
      }
    }

    const numSegs = segments.length;
    const segTotal = Math.max(1e-5, segments.reduce((acc, s) => acc + s[2], 0));
    let hvLen = 0, vertLen = 0;
    for (const s of segments) {
      const ang = s[3];
      if (ang <= 18 || ang >= 162 || Math.abs(ang - 90) <= 18) hvLen += s[2];
      if (Math.abs(ang - 90) <= 18) vertLen += s[2];
    }
    const hvRatio = hvLen / segTotal;
    const diagRatio = (segTotal - hvLen) / segTotal;

    let crossings = 0;
    for (let i = 0; i < segments.length; i++) {
      for (let j = i + 1; j < segments.length; j++) {
        if (segmentsIntersect(segments[i][0], segments[i][1], segments[j][0], segments[j][1])) crossings++;
      }
    }

    const allAngles = [];
    for (const rst of rdpStrokes) {
      const closedS = dist2D(rst[0], rst[rst.length - 1]) / diag < 0.28;
      const poly = closedS && rst.length > 3 && dist2D(rst[0], rst[rst.length - 1]) < 0.14 * diag ? rst.slice(0, -1) : rst;
      allAngles.push(...interiorAngles(poly, closedS));
    }
    const acuteSpikes = allAngles.filter((a) => a < 72).length;
    const normPts = allPts.map((p) => [(p[0] - minX) / w, (p[1] - minY) / h]);

    // 1. HEART
    if (numStrokes <= 2 && aspect >= 0.62 && aspect <= 1.65) {
      const botPts = normPts.filter((p) => p[1] > 0.85);
      const midPts = normPts.filter((p) => p[1] > 0.28 && p[1] < 0.62);
      const leftTop = normPts.filter((p) => p[0] < 0.42 && p[1] < 0.35);
      const rightTop = normPts.filter((p) => p[0] > 0.58 && p[1] < 0.35);
      const centerTop = normPts.filter((p) => p[0] > 0.40 && p[0] < 0.60 && p[1] < 0.50);
      if (botPts.length >= 1 && midPts.length >= 2 && leftTop.length >= 1 && rightTop.length >= 1 && centerTop.length >= 1) {
        const botCx = botPts.reduce((s, p) => s + p[0], 0) / botPts.length;
        const botSpan = Math.max(...botPts.map((p) => p[0])) - Math.min(...botPts.map((p) => p[0]));
        const midSpan = Math.max(...midPts.map((p) => p[0])) - Math.min(...midPts.map((p) => p[0]));
        const lPeak = Math.min(...leftTop.map((p) => p[1]));
        const rPeak = Math.min(...rightTop.map((p) => p[1]));
        const cValley = Math.min(...centerTop.map((p) => p[1]));
        if (botCx >= 0.34 && botCx <= 0.66 && botSpan < 0.34 * midSpan && cValley - Math.max(lPeak, rPeak) >= 0.055) {
          boosts.heart = 0.96;
        }
      }
    }

    // 2. 3D CYLINDER
    let hasTopOval = false;
    let hasBottomCurve = false;
    let hasUBodyBottom = false;

    for (let idxS = 0; idxS < strokes.length; idxS++) {
      const st = strokes[idxS];
      const sn = st.map((p) => [(p[0] - minX) / w, (p[1] - minY) / h]);
      const xs = sn.map((p) => p[0]);
      const ys = sn.map((p) => p[1]);
      const sw = Math.max(...xs) - Math.min(...xs);
      const sh = Math.max(...ys) - Math.min(...ys);
      const sCy = ys.reduce((a, b) => a + b, 0) / ys.length;
      const sGap = dist2D(st[0], st[st.length - 1]) / Math.max(1e-4, Math.hypot(sw * w, sh * h));
      const rSegs = Math.max(1, rdpStrokes[idxS].length - 1);

      if (sCy < 0.38 && sw > 0.50 && sh < 0.44 && sGap < 0.35 && rSegs >= 4) hasTopOval = true;
      if (sCy > 0.70 && sw > 0.48 && sh < 0.42) {
        const endY = 0.5 * (sn[0][1] + sn[sn.length - 1][1]);
        const sag = Math.abs(Math.max(...ys) - endY);
        const stAngles = interiorAngles(rdpStrokes[idxS], sGap < 0.32);
        const minAng = stAngles.length ? Math.min(...stAngles) : 180;
        if ((rSegs >= 4 && minAng > 105) || (sag >= 0.055 && minAng > 110)) hasBottomCurve = true;
      }
      if (Math.max(...ys) > 0.88 && Math.min(...ys) < 0.45 && sw > 0.58) {
        const botSlice = sn.filter((p) => p[1] > 0.82);
        if (botSlice.length >= 3) {
          const bxs = botSlice.map((p) => p[0]);
          if (Math.max(...bxs) - Math.min(...bxs) > 0.42) hasUBodyBottom = true;
        }
      }
    }

    const botCenterPts = normPts.filter((p) => p[1] > 0.72 && p[0] > 0.34 && p[0] < 0.66);
    const hasBottomBridge = botCenterPts.length >= 2;
    const midBand = normPts.filter((p) => p[1] > 0.35 && p[1] < 0.72);
    const leftWallPts = midBand.filter((p) => p[0] < 0.28).length;
    const rightWallPts = midBand.filter((p) => p[0] > 0.72).length;

    if (hasTopOval && (hasBottomCurve || hasUBodyBottom) && leftWallPts >= 2 && rightWallPts >= 2 && vertLen / segTotal >= 0.16) {
      boosts.cylinder = 0.96;
    }

    // 3. 3D CUBE vs 3D CUBOID
    const faceAspects = [];
    for (let idxS = 0; idxS < strokes.length; idxS++) {
      const st = strokes[idxS];
      const xs = st.map((p) => p[0]);
      const ys = st.map((p) => p[1]);
      const sw = Math.max(...xs) - Math.min(...xs);
      const sh = Math.max(...ys) - Math.min(...ys);
      const sDiag = Math.hypot(sw, sh);
      if (sDiag > 0.45 * diag && sh > 1e-4) {
        const sGap = dist2D(st[0], st[st.length - 1]) / sDiag;
        const rSegs = rdpStrokes[idxS].length - 1;
        if (sGap < 0.25 && rSegs >= 4 && rSegs <= 5) faceAspects.push(sw / sh);
      }
    }

    const has3dDepth = diagRatio >= 0.08 || faceAspects.length >= 2 || crossings >= 2;
    const isWireframeBox =
      acuteSpikes <= 3 &&
      !hasTopOval &&
      has3dDepth &&
      ((numStrokes >= 2 && numSegs >= 6 && perimRatio >= 1.25 && hvRatio >= 0.42) ||
        (numStrokes === 1 && numSegs >= 7 && perimRatio >= 1.32 && hvRatio >= 0.44 && (diagRatio >= 0.08 || crossings >= 1)) ||
        (numStrokes >= 2 && numSegs >= 8 && hvRatio >= 0.18 && hvRatio <= 0.55 && diagRatio >= 0.45 && perimRatio >= 1.22));

    if (isWireframeBox) {
      let elongated = aspect < 0.72 || aspect > 1.38;
      if (faceAspects.length && (faceAspects[0] < 0.74 || faceAspects[0] > 1.34)) elongated = true;
      if (elongated) boosts.cuboid = 0.96;
      else boosts.cube = 0.95;
    }

    // 4. 3D CONE & PYRAMID
    const upperPts = normPts.filter((p) => p[1] < 0.30);
    const lowerPts = normPts.filter((p) => p[1] > 0.70);
    const upperSpan = upperPts.length >= 2 ? Math.max(...upperPts.map((p) => p[0])) - Math.min(...upperPts.map((p) => p[0])) : 0;
    const lowerSpan = lowerPts.length >= 2 ? Math.max(...lowerPts.map((p) => p[0])) - Math.min(...lowerPts.map((p) => p[0])) : 1;

    if (upperSpan < 0.45 * lowerSpan && lowerSpan > 0.55 && hasBottomBridge && !hasTopOval) {
      if (hasBottomCurve && numStrokes >= 2) boosts.cone = 0.94;
      else if (numSegs >= 4 && numSegs <= 8 && diagRatio >= 0.42 && (numStrokes >= 2 || numSegs >= 5)) boosts.pyramid = 0.93;
    }

    // 5. CIRCLE / OVAL / 3D SPHERE
    const firstSt = strokes[0];
    const fxs = firstSt.map((p) => p[0]);
    const fys = firstSt.map((p) => p[1]);
    const s0Hw = Math.max(1e-4, (Math.max(...fxs) - Math.min(...fxs)) * 0.5);
    const s0Hh = Math.max(1e-4, (Math.max(...fys) - Math.min(...fys)) * 0.5);
    const s0Cx = (Math.min(...fxs) + Math.max(...fxs)) * 0.5;
    const s0Cy = (Math.min(...fys) + Math.max(...fys)) * 0.5;
    const radii = firstSt.map((p) => Math.hypot((p[0] - s0Cx) / s0Hw, (p[1] - s0Cy) / s0Hh));
    const rMean = radii.reduce((a, b) => a + b, 0) / radii.length;
    const rStd = Math.sqrt(radii.reduce((a, r) => a + (r - rMean) * (r - rMean), 0) / radii.length);
    const radialCv = rStd / Math.max(1e-5, rMean);
    const s0Gap = dist2D(firstSt[0], firstSt[firstSt.length - 1]) / diag;
    const s0Segs = Math.max(1, rdpStrokes[0].length - 1);

    if (numStrokes >= 2 && s0Gap < 0.30 && radialCv < 0.12 && s0Segs >= 6 && aspect >= 0.72 && aspect <= 1.38) {
      const st1 = strokes[1];
      const meanR1 = st1.reduce((acc, p) => acc + Math.hypot((p[0] - s0Cx) / s0Hw, (p[1] - s0Cy) / s0Hh), 0) / st1.length;
      if (meanR1 <= 1.12 && !hasTopOval) boosts.sphere = 0.94;
    }

    if (numStrokes === 1 && s0Gap < 0.32 && radialCv < 0.125 && s0Segs >= 6 && acuteSpikes === 0 && !boosts.heart) {
      if (aspect >= 0.78 && aspect <= 1.28) boosts.circle = 0.95;
      else boosts.oval = 0.91;
    }

    // 6. 2D Polygons & Line
    const isClosedSingle = numStrokes === 1 && (s0Gap < 0.32 || perimRatio > 0.92);
    if (numStrokes === 1 && (Math.min(w, h) / diag < 0.14 || (numSegs === 1 && s0Gap > 0.75))) boosts.line = 0.90;
    if (acuteSpikes >= 4 && numSegs >= 5 && aspect >= 0.55 && aspect <= 1.8) boosts.star = 0.95;
    if (isClosedSingle && numSegs === 3 && perimRatio < 1.25) boosts.triangle = 0.94;
    if (isClosedSingle && numSegs >= 4 && numSegs <= 5 && perimRatio < 1.32) {
      if (diagRatio > 0.65 && hvRatio < 0.35) boosts.diamond = 0.93;
      else if (hvRatio >= 0.52) boosts[aspect >= 0.76 && aspect <= 1.32 ? 'square' : 'rectangle'] = 0.94;
    }

    return boosts;
  }

  function classifySingleGlyph(strokes, mode = 'auto') {
    const feats = extractFeatures(strokes);
    let allowed = null;
    if (mode === 'shapes') allowed = new Set(['shape3d', 'shape2d']);
    else if (mode === 'letters') allowed = new Set(['letter']);
    else if (mode === 'digits') allowed = new Set(['digit']);
    else if (mode === 'roman') allowed = new Set(['roman']);
    else allowed = new Set(['shape3d', 'shape2d', 'letter', 'digit', 'roman']);

    const candidates = templateScores(feats, allowed);
    const geoBoosts = mode === 'auto' || mode === 'shapes' ? geometricAnalysis(strokes) : {};

    const merged = new Map();
    for (const c of candidates) {
      let score = c.score;
      if (mode === 'auto' && c.category === 'roman') score -= 0.012;
      if (mode === 'auto') {
        if (c.key === 'digit_0' && feats.aspect >= 0.80 && feats.aspect <= 1.25) score -= 0.045;
        if (c.key === 'letter_O' && feats.aspect >= 0.80 && feats.aspect <= 1.25) score -= 0.035;
        if (c.key === 'circle' && feats.aspect < 0.72) score -= 0.06;
        if (c.key === 'digit_1' && feats.strokeCount === 1 && feats.aspect < 0.22) score += 0.02;
      }
      merged.set(c.key, { ...c, score });
    }

    let bestNonShape = 0;
    for (const v of merged.values()) {
      if (v.category !== 'shape3d' && v.category !== 'shape2d' && v.score > bestNonShape) {
        bestNonShape = v.score;
      }
    }

    for (const [gkey, gconf] of Object.entries(geoBoosts)) {
      const cat = IS_3D_SHAPES.has(gkey) ? 'shape3d' : 'shape2d';
      const label = SHAPE_LABELS[gkey] || gkey.toUpperCase();
      if (gkey === 'cube' || gkey === 'cuboid') {
        const tplSc = merged.has(gkey) ? merged.get(gkey).score : 0;
        if (tplSc < 0.52 || (bestNonShape > 0.82 && tplSc < bestNonShape - 0.14)) continue;
      }
      if (merged.has(gkey)) {
        const cur = merged.get(gkey);
        cur.score = Math.max(cur.score, gconf);
      } else {
        merged.set(gkey, { key: gkey, category: cat, value: gkey, label, score: gconf });
      }
    }

    const ranked = Array.from(merged.values()).sort((a, b) => b.score - a.score);
    if (!ranked.length) {
      return { key: 'freehand', category: 'shape2d', value: 'freehand', label: 'FREEHAND SKETCH', confidence: 0.4, is_3d: false, roman_value: null, alternatives: [] };
    }

    const top = ranked[0];
    const romanVal = (top.category === 'roman' || top.category === 'letter') && ROMAN_VALUES[top.value] ? romanToInt(top.value) : null;

    const alts = [];
    const seen = new Set([top.label]);
    for (let i = 1; i < Math.min(ranked.length, 8); i++) {
      const it = ranked[i];
      if (seen.has(it.label)) continue;
      seen.add(it.label);
      alts.push({
        key: it.key,
        category: it.category,
        value: it.value,
        label: it.label,
        confidence: Number(Math.min(0.99, Math.max(0.05, it.score)).toFixed(3)),
      });
      if (alts.length >= 3) break;
    }

    return {
      key: top.key,
      category: top.category,
      value: top.value,
      label: top.label,
      confidence: Number(Math.min(0.99, Math.max(0.1, top.score)).toFixed(3)),
      is_3d: IS_3D_SHAPES.has(top.key),
      roman_value: romanVal,
      alternatives: alts,
    };
  }

  function recognize(rawStrokes, mode = 'auto', aspectRatio = 1.0) {
    const m = String(mode || 'auto').toLowerCase();
    const ar = Math.max(0.25, Math.min(4.0, Number(aspectRatio) || 1.0));
    const clean = cleanStrokes(rawStrokes, ar);
    if (!clean.length) {
      return {
        key: 'freehand',
        category: 'shape2d',
        value: '',
        label: 'DRAW ON CANVAS',
        confidence: 0,
        is_3d: false,
        roman_value: null,
        bbox: [0.3, 0.3, 0.7, 0.7],
        stroke_count: 0,
        glyph_count: 0,
        alternatives: [],
      };
    }

    const allPts = clean.flat();
    const xs = allPts.map((p) => p[0]);
    const ys = allPts.map((p) => p[1]);
    const bbox = [
      Number((Math.min(...xs) / ar).toFixed(4)),
      Number(Math.min(...ys).toFixed(4)),
      Number((Math.max(...xs) / ar).toFixed(4)),
      Number(Math.max(...ys).toFixed(4)),
    ];

    const clusters = clusterGlyphs(clean);
    if (clusters.length >= 2 && m !== 'shapes') {
      if (m === 'roman' || m === 'auto') {
        const rToks = clusters.map((cl) => classifySingleGlyph(cl, 'roman'));
        const seq = rToks.map((t) => t.value).join('');
        const avgC = rToks.reduce((a, t) => a + t.confidence, 0) / rToks.length;
        const rval = romanToInt(seq);
        if (rval !== null && (m === 'roman' || avgC >= 0.62)) {
          return {
            key: `roman_${seq}`,
            category: 'roman',
            value: seq,
            label: `ROMAN ${seq} (= ${rval})`,
            confidence: Number(Math.min(0.99, avgC).toFixed(3)),
            is_3d: false,
            roman_value: rval,
            bbox,
            stroke_count: clean.length,
            glyph_count: clusters.length,
            alternatives: [
              { key: `text_${seq}`, category: 'letter', value: seq, label: `LETTERS ${seq}`, confidence: Number(Math.min(0.96, avgC * 0.96).toFixed(3)) },
            ],
          };
        }
      }

      if (m === 'digits' || m === 'auto') {
        const dToks = clusters.map((cl) => classifySingleGlyph(cl, 'digits'));
        const dseq = dToks.map((t) => t.value).join('');
        const dconf = dToks.reduce((a, t) => a + t.confidence, 0) / dToks.length;
        if (m === 'digits') {
          return {
            key: `digits_${dseq}`,
            category: 'digit',
            value: dseq,
            label: `NUMBER ${dseq}`,
            confidence: Number(Math.min(0.99, dconf).toFixed(3)),
            is_3d: false,
            roman_value: null,
            bbox,
            stroke_count: clean.length,
            glyph_count: clusters.length,
            alternatives: [],
          };
        }
        if (dconf >= 0.68) {
          const lToks = clusters.map((cl) => classifySingleGlyph(cl, 'letters'));
          const lseq = lToks.map((t) => t.value).join('');
          const lconf = lToks.reduce((a, t) => a + t.confidence, 0) / lToks.length;
          if (dconf >= lconf) {
            return {
              key: `digits_${dseq}`,
              category: 'digit',
              value: dseq,
              label: `NUMBER ${dseq}`,
              confidence: Number(Math.min(0.99, dconf).toFixed(3)),
              is_3d: false,
              roman_value: null,
              bbox,
              stroke_count: clean.length,
              glyph_count: clusters.length,
              alternatives: [{ key: `text_${lseq}`, category: 'letter', value: lseq, label: `TEXT ${lseq}`, confidence: Number(lconf.toFixed(3)) }],
            };
          }
          return {
            key: `text_${lseq}`,
            category: 'letter',
            value: lseq,
            label: `TEXT ${lseq}`,
            confidence: Number(Math.min(0.99, lconf).toFixed(3)),
            is_3d: false,
            roman_value: null,
            bbox,
            stroke_count: clean.length,
            glyph_count: clusters.length,
            alternatives: [{ key: `digits_${dseq}`, category: 'digit', value: dseq, label: `NUMBER ${dseq}`, confidence: Number(dconf.toFixed(3)) }],
          };
        }
      }

      if (m === 'letters') {
        const lToks = clusters.map((cl) => classifySingleGlyph(cl, 'letters'));
        const lseq = lToks.map((t) => t.value).join('');
        const lconf = lToks.reduce((a, t) => a + t.confidence, 0) / lToks.length;
        return {
          key: `text_${lseq}`,
          category: 'letter',
          value: lseq,
          label: `TEXT ${lseq}`,
          confidence: Number(Math.min(0.99, lconf).toFixed(3)),
          is_3d: false,
          roman_value: null,
          bbox,
          stroke_count: clean.length,
          glyph_count: clusters.length,
          alternatives: [],
        };
      }
    }

    const res = classifySingleGlyph(clean, m);
    res.bbox = bbox;
    res.stroke_count = clean.length;
    res.glyph_count = 1;
    return res;
  }

  // =========================================================================
  // CLEAN VECTOR / 3D WIREFRAME SNAP RENDERER
  // Renders a crisp luminous geometric / 3D wireframe / typographic snap
  // =========================================================================
  function renderSnappedShape(ctx, rec, vpW, vpH, color = '#fbbf24') {
    if (!rec || !rec.bbox) return;
    const [bx0, by0, bx1, by1] = rec.bbox;
    const x0 = bx0 * vpW;
    const y0 = by0 * vpH;
    const w = Math.max(48, (bx1 - bx0) * vpW);
    const h = Math.max(48, (by1 - by0) * vpH);
    const cx = x0 + w * 0.5;
    const cy = y0 + h * 0.5;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.6;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.shadowColor = color;
    ctx.shadowBlur = 14;

    const k = rec.key;
    const drawPoly = (pts, close = true) => {
      ctx.beginPath();
      pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      if (close) ctx.closePath();
      ctx.stroke();
    };

    if (k === 'circle') {
      const r = Math.min(w, h) * 0.5;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
    } else if (k === 'oval') {
      ctx.beginPath();
      ctx.ellipse(cx, cy, w * 0.5, h * 0.5, 0, 0, Math.PI * 2);
      ctx.stroke();
    } else if (k === 'sphere') {
      const r = Math.min(w, h) * 0.5;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.globalAlpha = 0.65;
      ctx.beginPath();
      ctx.ellipse(cx, cy, r, r * 0.34, 0, Math.PI, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
      ctx.beginPath();
      ctx.ellipse(cx, cy, r, r * 0.34, 0, 0, Math.PI);
      ctx.stroke();
    } else if (k === 'heart') {
      const pts = heartPts(1.0);
      const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
      const mnX = Math.min(...xs), mxX = Math.max(...xs), mnY = Math.min(...ys), mxY = Math.max(...ys);
      const mapped = pts.map(([px, py]) => [x0 + ((px - mnX) / (mxX - mnX)) * w, y0 + ((py - mnY) / (mxY - mnY)) * h]);
      drawPoly(mapped, true);
    } else if (k === 'square' || k === 'rectangle') {
      const rw = k === 'square' ? Math.min(w, h) : w;
      const rh = k === 'square' ? Math.min(w, h) : h;
      ctx.strokeRect(cx - rw * 0.5, cy - rh * 0.5, rw, rh);
    } else if (k === 'triangle') {
      drawPoly([[cx, y0], [x0 + w, y0 + h], [x0, y0 + h]], true);
    } else if (k === 'diamond') {
      drawPoly([[cx, y0], [x0 + w, cy], [cx, y0 + h], [x0, cy]], true);
    } else if (k === 'star') {
      const rOuter = Math.min(w, h) * 0.5;
      const rInner = rOuter * 0.42;
      const pts = [];
      for (let i = 0; i < 10; i++) {
        const a = ((-90 + i * 36) * Math.PI) / 180;
        const r = i % 2 === 0 ? rOuter : rInner;
        pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
      }
      drawPoly(pts, true);
    } else if (k === 'pentagon' || k === 'hexagon') {
      const sides = k === 'pentagon' ? 5 : 6;
      const r = Math.min(w, h) * 0.5;
      const offset = k === 'pentagon' ? -90 : 0;
      const pts = Array.from({ length: sides }, (_, i) => {
        const a = ((offset + (i * 360) / sides) * Math.PI) / 180;
        return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
      });
      drawPoly(pts, true);
    } else if (k === 'cube' || k === 'cuboid') {
      const fw = k === 'cube' ? Math.min(w, h) * 0.72 : w * 0.76;
      const fh = k === 'cube' ? Math.min(w, h) * 0.72 : h * 0.72;
      const dx = Math.min(w, h) * 0.24;
      const dy = -Math.min(w, h) * 0.22;
      const fx = cx - (fw + dx) * 0.5;
      const fy = cy - (fh + dy) * 0.5;
      // Back hidden edges dashed
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.globalAlpha = 0.52;
      drawPoly([[fx + dx, fy + dy], [fx + dx, fy + fh + dy], [fx + fw + dx, fy + fh + dy]], false);
      drawPoly([[fx, fy + fh], [fx + dx, fy + fh + dy]], false);
      ctx.restore();
      // Front face & visible extruded faces
      ctx.strokeRect(fx, fy, fw, fh);
      drawPoly([[fx, fy], [fx + dx, fy + dy], [fx + fw + dx, fy + dy], [fx + fw + dx, fy + fh + dy], [fx + fw, fy + fh]], false);
      drawPoly([[fx + fw, fy], [fx + fw + dx, fy + dy]], false);
    } else if (k === 'cylinder') {
      const rx = w * 0.44;
      const ry = Math.min(h * 0.16, rx * 0.42);
      const topY = y0 + ry + 2;
      const botY = y0 + h - ry - 2;
      // Top oval
      ctx.beginPath();
      ctx.ellipse(cx, topY, rx, ry, 0, 0, Math.PI * 2);
      ctx.stroke();
      // Vertical walls
      drawPoly([[cx - rx, topY], [cx - rx, botY]], false);
      drawPoly([[cx + rx, topY], [cx + rx, botY]], false);
      // Bottom front arc + back dashed arc
      ctx.beginPath();
      ctx.ellipse(cx, botY, rx, ry, 0, 0, Math.PI);
      ctx.stroke();
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.globalAlpha = 0.5;
      ctx.beginPath();
      ctx.ellipse(cx, botY, rx, ry, 0, Math.PI, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    } else if (k === 'cone') {
      const rx = w * 0.45;
      const ry = Math.min(h * 0.16, rx * 0.42);
      const botY = y0 + h - ry - 2;
      drawPoly([[cx - rx, botY], [cx, y0 + 2], [cx + rx, botY]], false);
      ctx.beginPath();
      ctx.ellipse(cx, botY, rx, ry, 0, 0, Math.PI);
      ctx.stroke();
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.globalAlpha = 0.5;
      ctx.beginPath();
      ctx.ellipse(cx, botY, rx, ry, 0, Math.PI, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    } else if (k === 'pyramid') {
      const apex = [cx, y0 + 4];
      const bl = [x0 + w * 0.08, y0 + h * 0.84];
      const bf = [cx + w * 0.08, y0 + h];
      const br = [x0 + w * 0.94, y0 + h * 0.72];
      const bb = [cx - w * 0.06, y0 + h * 0.62];
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.globalAlpha = 0.48;
      drawPoly([bl, bb, br], false);
      drawPoly([apex, bb], false);
      ctx.restore();
      drawPoly([bl, apex, bf, bl], true);
      drawPoly([apex, br, bf], false);
    } else if (k === 'arrow') {
      drawPoly([[x0, cy], [x0 + w, cy]], false);
      drawPoly([[x0 + w * 0.72, y0 + h * 0.2], [x0 + w, cy], [x0 + w * 0.72, y0 + h * 0.8]], false);
    } else if (k === 'line') {
      drawPoly([[x0, y0 + h], [x0 + w, y0]], false);
    } else if (rec.value) {
      // Crisp luminous typography for Letters, Digits, and Roman Numerals!
      const fontSize = Math.max(36, Math.min(h * 0.92, (w * 1.45) / Math.max(1, rec.value.length * 0.72)));
      ctx.font = `700 ${Math.round(fontSize)}px ${rec.category === 'roman' ? 'Georgia, "Times New Roman", serif' : '"Plus Jakarta Sans", Inter, sans-serif'}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(rec.value, cx, cy);
    }

    ctx.restore();
  }

  global.HandAIDrawingRecognizer = {
    recognize,
    romanToInt,
    renderSnappedShape,
    SHAPE_LABELS,
    IS_3D_SHAPES,
  };
})(window);
