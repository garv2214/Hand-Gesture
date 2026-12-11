/**
 * VisionAI | Shared Geometric & 3D Polyhedral Recognizer, 3D Hologram Renderer & Vault Sync
 * Powers both the Air-Canvas Finger Drawing Studio (index.html) and Shapes Dashboard (dashboard.html)
 */

(function (global) {
  'use strict';

  const STORAGE_KEY = 'visionai_shapes_vault_v1';
  const CHANNEL_NAME = 'visionai_shapes_sync';

  const SHAPE_LABELS = {
    cube: '3D CUBE',
    pyramid: '3D PYRAMID',
    sphere: '3D SPHERE',
    square: 'SQUARE',
    rectangle: 'RECTANGLE',
    diamond: 'DIAMOND',
    triangle: 'TRIANGLE',
    circle: 'CIRCLE',
    star: '5-POINT STAR',
    line: 'VECTOR LINE',
    freehand: 'FREEHAND SKETCH',
  };

  const IS_3D = new Set(['cube', 'pyramid', 'sphere']);

  // =========================================================================
  // 1. GEOMETRIC & 3D WIREFRAME RECOGNIZER (Client-Side <1ms Engine)
  // =========================================================================
  function ptSegDist(pt, a, b) {
    const abx = b.x - a.x;
    const aby = b.y - a.y;
    const denom = abx * abx + aby * aby;
    if (denom < 1e-10) return Math.hypot(pt.x - a.x, pt.y - a.y);
    const t = Math.max(0, Math.min(1, ((pt.x - a.x) * abx + (pt.y - a.y) * aby) / denom));
    return Math.hypot(pt.x - (a.x + t * abx), pt.y - (a.y + t * aby));
  }

  function rdpSimplify(points, eps) {
    if (points.length <= 2) return points.slice();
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
      const left = rdpSimplify(points.slice(0, idx + 1), eps);
      const right = rdpSimplify(points.slice(idx), eps);
      return left.slice(0, -1).concat(right);
    }
    return [a, b];
  }

  function segmentsIntersect(p1, p2, p3, p4) {
    const near = (u, v) => Math.hypot(u.x - v.x, u.y - v.y) < 1e-4;
    if (near(p1, p3) || near(p1, p4) || near(p2, p3) || near(p2, p4)) return false;
    const ccw = (u, v, w) => (v.x - u.x) * (w.y - u.y) - (v.y - u.y) * (w.x - u.x);
    const d1 = ccw(p1, p2, p3);
    const d2 = ccw(p1, p2, p4);
    const d3 = ccw(p3, p4, p1);
    const d4 = ccw(p3, p4, p2);
    return d1 * d2 < 0 && d3 * d4 < 0;
  }

  function interiorAngles(poly, closed) {
    if (poly.length < 3) return [];
    let pts = poly;
    if (closed && Math.hypot(poly[0].x - poly[poly.length - 1].x, poly[0].y - poly[poly.length - 1].y) < 1e-5) {
      pts = poly.slice(0, -1);
    }
    const m = pts.length;
    if (m < 3) return [];
    const angles = [];
    const start = closed ? 0 : 1;
    const end = closed ? m : m - 1;
    for (let i = start; i < end; i++) {
      const prev = pts[(i - 1 + m) % m];
      const curr = pts[i];
      const next = pts[(i + 1) % m];
      const v1x = prev.x - curr.x;
      const v1y = prev.y - curr.y;
      const v2x = next.x - curr.x;
      const v2y = next.y - curr.y;
      const n1 = Math.hypot(v1x, v1y);
      const n2 = Math.hypot(v2x, v2y);
      if (n1 > 1e-6 && n2 > 1e-6) {
        const c = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (n1 * n2)));
        angles.push((Math.acos(c) * 180) / Math.PI);
      }
    }
    return angles;
  }

  function buildRecognitionResult(shape, confidence, bbox, strokeCount, segmentCount) {
    return {
      shape,
      label: SHAPE_LABELS[shape] || shape.toUpperCase(),
      is_3d: IS_3D.has(shape),
      confidence: Number(confidence.toFixed(3)),
      bbox,
      stroke_count: strokeCount,
      segment_count: segmentCount,
    };
  }

  function recognizeStrokes(rawStrokes, auto3d = false) {
    const cleanStrokes = [];
    for (const st of rawStrokes || []) {
      if (!st || st.length < 2) continue;
      const filtered = [st[0]];
      for (let i = 1; i < st.length; i++) {
        if (Math.hypot(st[i].x - filtered[filtered.length - 1].x, st[i].y - filtered[filtered.length - 1].y) > 1e-4) {
          filtered.push({ x: Number(st[i].x), y: Number(st[i].y) });
        }
      }
      if (filtered.length >= 2) cleanStrokes.push(filtered);
    }

    if (!cleanStrokes.length) {
      return buildRecognitionResult('freehand', 0, [0.35, 0.35, 0.65, 0.65], 0, 0);
    }

    const allPts = cleanStrokes.flat();
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const p of allPts) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }

    const w = maxX - minX;
    const h = maxY - minY;
    const diag = Math.hypot(w, h);
    const bbox = [Number(minX.toFixed(4)), Number(minY.toFixed(4)), Number(maxX.toFixed(4)), Number(maxY.toFixed(4))];

    if (diag < 0.03) {
      return buildRecognitionResult('freehand', 0.45, bbox, cleanStrokes.length, allPts.length);
    }

    let totalLen = 0;
    for (const st of cleanStrokes) {
      for (let i = 1; i < st.length; i++) {
        totalLen += Math.hypot(st[i].x - st[i - 1].x, st[i].y - st[i - 1].y);
      }
    }

    const boxPerim = Math.max(1e-4, 2 * (w + h));
    const perimRatio = totalLen / boxPerim;
    const aspect = w / Math.max(h, 1e-4);

    const eps = 0.058 * diag;
    const rdpStrokes = cleanStrokes.map((st) => rdpSimplify(st, eps));
    const segments = [];
    for (const rst of rdpStrokes) {
      for (let i = 0; i < rst.length - 1; i++) {
        const a = rst[i];
        const b = rst[i + 1];
        const len = Math.hypot(b.x - a.x, b.y - a.y);
        if (len > 0.04 * diag) {
          let ang = Math.abs((Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI) % 180;
          segments.push({ a, b, len, ang });
        }
      }
    }

    const numStrokes = cleanStrokes.length;
    const numSegs = segments.length;
    const segTotalLen = Math.max(1e-5, segments.reduce((acc, s) => acc + s.len, 0));

    let hvLen = 0;
    let diagLen = 0;
    for (const s of segments) {
      if (s.ang <= 17.5 || s.ang >= 162.5 || Math.abs(s.ang - 90) <= 17.5) hvLen += s.len;
      else diagLen += s.len;
    }
    const hvRatio = hvLen / segTotalLen;
    const diagRatio = diagLen / segTotalLen;

    let crossings = 0;
    for (let i = 0; i < segments.length; i++) {
      for (let j = i + 1; j < segments.length; j++) {
        if (segmentsIntersect(segments[i].a, segments[i].b, segments[j].a, segments[j].b)) {
          crossings += 1;
        }
      }
    }

    // Elliptical circularity of primary outer stroke (aspect-invariant for 16:10 viewports)
    const firstSt = cleanStrokes[0];
    let s0MinX = Infinity;
    let s0MinY = Infinity;
    let s0MaxX = -Infinity;
    let s0MaxY = -Infinity;
    for (const p of firstSt) {
      if (p.x < s0MinX) s0MinX = p.x;
      if (p.y < s0MinY) s0MinY = p.y;
      if (p.x > s0MaxX) s0MaxX = p.x;
      if (p.y > s0MaxY) s0MaxY = p.y;
    }
    const s0HalfW = Math.max(1e-4, (s0MaxX - s0MinX) * 0.5);
    const s0HalfH = Math.max(1e-4, (s0MaxY - s0MinY) * 0.5);
    const s0Cx = (s0MinX + s0MaxX) * 0.5;
    const s0Cy = (s0MinY + s0MaxY) * 0.5;
    const normRadii = firstSt.map((p) => Math.hypot((p.x - s0Cx) / s0HalfW, (p.y - s0Cy) / s0HalfH));
    const s0MeanR = Math.max(1e-5, normRadii.reduce((a, b) => a + b, 0) / normRadii.length);
    const s0VarR = normRadii.reduce((acc, r) => acc + (r - s0MeanR) * (r - s0MeanR), 0) / normRadii.length;
    const s0RadialCv = Math.sqrt(s0VarR) / s0MeanR;
    const s0Segs = Math.max(1, rdpStrokes[0].length - 1);

    const endGap = Math.hypot(firstSt[0].x - firstSt[firstSt.length - 1].x, firstSt[0].y - firstSt[firstSt.length - 1].y) / diag;
    const isClosedSingle = numStrokes === 1 && (endGap < 0.34 || perimRatio > 0.92);

    const allAngles = [];
    for (const rst of rdpStrokes) {
      const closedS = Math.hypot(rst[0].x - rst[rst.length - 1].x, rst[0].y - rst[rst.length - 1].y) / diag < 0.28;
      const poly =
        closedS && rst.length > 3 && Math.hypot(rst[0].x - rst[rst.length - 1].x, rst[0].y - rst[rst.length - 1].y) < 0.14 * diag
          ? rst.slice(0, -1)
          : rst;
      allAngles.push(...interiorAngles(poly, closedS));
    }

    const acuteSpikes = allAngles.filter((a) => a < 72).length;
    const sharpCorners = allAngles.filter((a) => a < 138).length;

    // 1. Line
    if (numStrokes === 1 && (Math.min(w, h) / diag < 0.16 || (numSegs === 1 && endGap > 0.72))) {
      return buildRecognitionResult('line', 0.95, bbox, numStrokes, numSegs);
    }

    // 2. 5-Point Star
    if (acuteSpikes >= 4 && numSegs >= 5 && aspect >= 0.55 && aspect <= 1.8) {
      return buildRecognitionResult('star', Math.min(0.98, 0.84 + 0.03 * acuteSpikes), bbox, numStrokes, numSegs);
    }

    // 3. 3D Cube (multi-stroke wireframe box OR single-stroke continuous extruded cube)
    const isGoodBoxAspect = aspect >= 0.42 && aspect <= 2.35;
    if (isGoodBoxAspect && acuteSpikes <= 3) {
      if (numStrokes >= 2 && numSegs >= 5 && perimRatio >= 1.18 && hvRatio >= 0.42) {
        const conf = Math.min(0.98, 0.85 + 0.08 * hvRatio + 0.05 * Math.min(1, diagRatio * 3));
        return buildRecognitionResult('cube', conf, bbox, numStrokes, numSegs);
      }
      if (
        numStrokes === 1 &&
        numSegs >= 6 &&
        perimRatio >= 1.28 &&
        hvRatio >= 0.42 &&
        (diagRatio >= 0.08 || crossings >= 1 || numSegs >= 7)
      ) {
        const conf = Math.min(0.97, 0.83 + 0.10 * hvRatio + 0.04 * Math.min(1, perimRatio - 1.2));
        return buildRecognitionResult('cube', conf, bbox, numStrokes, numSegs);
      }
    }

    // 4. 3D Pyramid
    const upperPts = allPts.filter((p) => p.y < minY + 0.35 * h);
    const lowerPts = allPts.filter((p) => p.y > minY + 0.62 * h);
    const spanX = (arr, fallback) => {
      if (arr.length < 2) return fallback;
      let lo = Infinity;
      let hi = -Infinity;
      for (const p of arr) {
        if (p.x < lo) lo = p.x;
        if (p.x > hi) hi = p.x;
      }
      return hi - lo;
    };
    const upperSpan = spanX(upperPts, 0) / Math.max(w, 1e-4);
    const lowerSpan = spanX(lowerPts, w) / Math.max(w, 1e-4);

    if (
      isGoodBoxAspect &&
      numSegs >= 4 &&
      numSegs <= 7 &&
      perimRatio >= 0.88 &&
      diagRatio >= 0.45 &&
      upperSpan < 0.60 * lowerSpan &&
      (numStrokes >= 2 || crossings >= 1 || numSegs >= 5)
    ) {
      return buildRecognitionResult('pyramid', 0.92, bbox, numStrokes, numSegs);
    }

    // 5. 3D Sphere (closed circular outer ring + interior equator stroke)
    if (
      numStrokes >= 2 &&
      endGap < 0.32 &&
      s0RadialCv < 0.105 &&
      s0Segs >= 6 &&
      aspect >= 0.48 &&
      aspect <= 2.1
    ) {
      return buildRecognitionResult('sphere', 0.95, bbox, numStrokes, numSegs);
    }

    // 6. Triangle
    if ((isClosedSingle || numStrokes <= 3) && numSegs === 3 && perimRatio < 1.25) {
      return buildRecognitionResult(auto3d ? 'pyramid' : 'triangle', 0.94, bbox, numStrokes, 3);
    }
    if (isClosedSingle && numSegs === 4 && acuteSpikes >= 2 && hvRatio < 0.45 && diagRatio >= 0.48 && upperSpan < 0.58 * lowerSpan) {
      return buildRecognitionResult(auto3d ? 'pyramid' : 'triangle', 0.89, bbox, numStrokes, 3);
    }

    // 7. Square / Rectangle / Diamond
    if ((isClosedSingle || numStrokes <= 4) && numSegs >= 3 && numSegs <= 5 && perimRatio < 1.32) {
      if (diagRatio > 0.65 && hvRatio < 0.35) {
        return buildRecognitionResult('diamond', 0.92, bbox, numStrokes, 4);
      }
      if (hvRatio >= 0.48) {
        if (auto3d) return buildRecognitionResult('cube', 0.93, bbox, numStrokes, 4);
        const key = aspect >= 0.72 && aspect <= 1.38 ? 'square' : 'rectangle';
        return buildRecognitionResult(key, 0.94, bbox, numStrokes, 4);
      }
    }

    // 8. Circle
    if (isClosedSingle && s0RadialCv < 0.105 && s0Segs >= 6 && aspect >= 0.48 && aspect <= 2.1 && acuteSpikes === 0) {
      const key = auto3d ? 'sphere' : 'circle';
      const conf = Math.min(0.98, 0.88 + Math.max(0, 0.10 - s0RadialCv) * 0.9);
      return buildRecognitionResult(key, conf, bbox, numStrokes, numSegs);
    }

    if (isClosedSingle && hvRatio >= 0.52 && perimRatio < 1.30) {
      const key = auto3d ? 'cube' : aspect >= 0.72 && aspect <= 1.38 ? 'square' : 'rectangle';
      return buildRecognitionResult(key, 0.86, bbox, numStrokes, numSegs);
    }

    if (numSegs >= 6 && hvRatio >= 0.38 && perimRatio >= 1.22 && isGoodBoxAspect) {
      return buildRecognitionResult('cube', 0.85, bbox, numStrokes, numSegs);
    }

    return buildRecognitionResult('freehand', 0.68, bbox, numStrokes, numSegs);
  }

  // =========================================================================
  // 2. 3D PERSPECTIVE HOLOGRAM & 2D BLUEPRINT CANVAS RENDERER
  // =========================================================================
  function hexToRgba(hex, alpha) {
    const clean = (hex || '#00f0ff').replace('#', '');
    const num = parseInt(clean.length === 3 ? clean.split('').map((c) => c + c).join('') : clean, 16);
    const r = (num >> 16) & 255;
    const g = (num >> 8) & 255;
    const b = num & 255;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function project3DPoint(pt, yaw, pitch, cx, cy, radius) {
    // Rotate around Y (yaw) then X (pitch)
    const cyaw = Math.cos(yaw);
    const syaw = Math.sin(yaw);
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);

    const x1 = pt[0] * cyaw - pt[2] * syaw;
    const z1 = pt[0] * syaw + pt[2] * cyaw;
    const y2 = pt[1] * cp - z1 * sp;
    const z2 = pt[1] * sp + z1 * cp;

    const fov = 3.6;
    const persp = fov / (fov + z2 * 0.85);
    return {
      x: cx + x1 * radius * persp,
      y: cy + y2 * radius * persp,
      z: z2,
    };
  }

  function drawRawStrokesOverlay(ctx, strokes, canvasW, canvasH, color, alpha = 0.28, lineWidth = 2) {
    if (!strokes || !strokes.length) return;
    ctx.save();
    ctx.strokeStyle = hexToRgba(color, alpha);
    ctx.lineWidth = lineWidth;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (const st of strokes) {
      if (!st || st.length < 2) continue;
      ctx.beginPath();
      st.forEach((p, idx) => {
        const px = p.x * canvasW;
        const py = p.y * canvasH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
    ctx.restore();
  }

  function renderHologramShape(ctx, record, targetBox, yaw = 0.55, pitch = 0.38, opts = {}) {
    if (!ctx || !record) return;
    const color = record.color || '#00f0ff';
    const { x, y, width, height } = targetBox;
    const cx = x + width * 0.5;
    const cy = y + height * 0.5;
    const radius = Math.min(width, height) * 0.38;
    const shape = record.shape || 'cube';

    ctx.save();

    // Subtle ambient hologram glow behind shape
    const glow = ctx.createRadialGradient(cx, cy, radius * 0.1, cx, cy, radius * 1.35);
    glow.addColorStop(0, hexToRgba(color, 0.16));
    glow.addColorStop(1, hexToRgba(color, 0.0));
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(cx, cy, radius * 1.35, 0, Math.PI * 2);
    ctx.fill();

    const drawNode = (px, py, r = 3.6) => {
      ctx.save();
      ctx.fillStyle = '#060a14';
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.shadowColor = color;
      ctx.shadowBlur = 7;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.shadowBlur = 0;
      ctx.beginPath();
      ctx.arc(px, py, 1.3, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    };

    if (shape === 'cube') {
      const verts = [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1],  [1, -1, 1],  [1, 1, 1],  [-1, 1, 1],
      ];
      const edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
      ];
      const faces = [
        [0, 1, 2, 3], [4, 5, 6, 7],
        [0, 1, 5, 4], [2, 3, 7, 6],
        [1, 2, 6, 5], [0, 3, 7, 4],
      ];
      const proj = verts.map((v) => project3DPoint(v, yaw, pitch, cx, cy, radius * 0.88));

      // Sort faces back-to-front
      const sortedFaces = faces
        .map((f) => ({ f, z: (proj[f[0]].z + proj[f[1]].z + proj[f[2]].z + proj[f[3]].z) / 4 }))
        .sort((a, b) => b.z - a.z);

      for (const { f, z } of sortedFaces) {
        ctx.fillStyle = hexToRgba(color, z < 0 ? 0.11 : 0.045);
        ctx.beginPath();
        f.forEach((vi, idx) => {
          if (idx === 0) ctx.moveTo(proj[vi].x, proj[vi].y);
          else ctx.lineTo(proj[vi].x, proj[vi].y);
        });
        ctx.closePath();
        ctx.fill();
      }

      // Draw back & front wireframe edges
      for (const [a, b] of edges) {
        const avgZ = (proj[a].z + proj[b].z) * 0.5;
        ctx.save();
        ctx.strokeStyle = hexToRgba(color, avgZ > 0.15 ? 0.42 : 0.95);
        ctx.lineWidth = avgZ > 0.15 ? 1.5 : 2.5;
        if (avgZ > 0.25) ctx.setLineDash([4, 4]);
        ctx.shadowColor = color;
        ctx.shadowBlur = avgZ > 0.15 ? 3 : 11;
        ctx.beginPath();
        ctx.moveTo(proj[a].x, proj[a].y);
        ctx.lineTo(proj[b].x, proj[b].y);
        ctx.stroke();
        ctx.restore();
      }

      proj.forEach((p) => drawNode(p.x, p.y, 3.5));
    } else if (shape === 'pyramid') {
      const verts = [
        [0, -1.15, 0],
        [-1, 0.85, -1], [1, 0.85, -1], [1, 0.85, 1], [-1, 0.85, 1],
      ];
      const edges = [
        [0, 1], [0, 2], [0, 3], [0, 4],
        [1, 2], [2, 3], [3, 4], [4, 1],
      ];
      const faces = [
        [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [1, 2, 3, 4],
      ];
      const proj = verts.map((v) => project3DPoint(v, yaw, pitch, cx, cy, radius * 0.92));

      faces.forEach((f) => {
        ctx.fillStyle = hexToRgba(color, 0.08);
        ctx.beginPath();
        f.forEach((vi, idx) => {
          if (idx === 0) ctx.moveTo(proj[vi].x, proj[vi].y);
          else ctx.lineTo(proj[vi].x, proj[vi].y);
        });
        ctx.closePath();
        ctx.fill();
      });

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.3;
      ctx.shadowColor = color;
      ctx.shadowBlur = 10;
      edges.forEach(([a, b]) => {
        ctx.beginPath();
        ctx.moveTo(proj[a].x, proj[a].y);
        ctx.lineTo(proj[b].x, proj[b].y);
        ctx.stroke();
      });
      ctx.restore();

      proj.forEach((p) => drawNode(p.x, p.y, 3.5));
    } else if (shape === 'sphere') {
      const r = radius * 1.05;
      // Outer glowing horizon ring
      ctx.save();
      ctx.fillStyle = hexToRgba(color, 0.08);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.4;
      ctx.shadowColor = color;
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      // Rotating 3D meridian & latitude rings
      const steps = 36;
      const drawRing = (pointFn, alpha = 0.55) => {
        ctx.save();
        ctx.strokeStyle = hexToRgba(color, alpha);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        for (let i = 0; i <= steps; i++) {
          const theta = (i / steps) * Math.PI * 2;
          const p3 = pointFn(theta);
          const pr = project3DPoint(p3, yaw, pitch, cx, cy, r * 0.98);
          if (i === 0) ctx.moveTo(pr.x, pr.y);
          else ctx.lineTo(pr.x, pr.y);
        }
        ctx.stroke();
        ctx.restore();
      };

      drawRing((t) => [Math.cos(t), 0, Math.sin(t)], 0.72);
      drawRing((t) => [Math.cos(t), Math.sin(t), 0], 0.52);
      drawRing((t) => [0, Math.cos(t), Math.sin(t)], 0.52);
    } else if (shape === 'square' || shape === 'rectangle') {
      const rw = shape === 'rectangle' ? radius * 2.25 : radius * 1.85;
      const rh = shape === 'rectangle' ? radius * 1.45 : radius * 1.85;
      const x0 = cx - rw * 0.5;
      const y0 = cy - rh * 0.5;
      ctx.fillStyle = hexToRgba(color, 0.09);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.shadowColor = color;
      ctx.shadowBlur = 11;
      ctx.fillRect(x0, y0, rw, rh);
      ctx.strokeRect(x0, y0, rw, rh);
      ctx.shadowBlur = 0;
      [[x0, y0], [x0 + rw, y0], [x0 + rw, y0 + rh], [x0, y0 + rh]].forEach(([px, py]) => drawNode(px, py));
    } else if (shape === 'diamond') {
      const r = radius * 1.15;
      const pts = [[cx, cy - r], [cx + r * 0.92, cy], [cx, cy + r], [cx - r * 0.92, cy]];
      ctx.fillStyle = hexToRgba(color, 0.09);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.shadowColor = color;
      ctx.shadowBlur = 11;
      ctx.beginPath();
      pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.shadowBlur = 0;
      pts.forEach(([px, py]) => drawNode(px, py));
    } else if (shape === 'triangle') {
      const r = radius * 1.18;
      const pts = [
        [cx, cy - r],
        [cx + r * 0.98, cy + r * 0.82],
        [cx - r * 0.98, cy + r * 0.82],
      ];
      ctx.fillStyle = hexToRgba(color, 0.09);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.shadowColor = color;
      ctx.shadowBlur = 11;
      ctx.beginPath();
      pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.shadowBlur = 0;
      pts.forEach(([px, py]) => drawNode(px, py));
    } else if (shape === 'circle') {
      const r = radius * 1.05;
      ctx.fillStyle = hexToRgba(color, 0.09);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.6;
      ctx.shadowColor = color;
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.shadowBlur = 0;
      drawNode(cx, cy, 3.0);
    } else if (shape === 'star') {
      const outerR = radius * 1.18;
      const innerR = outerR * 0.42;
      const pts = [];
      for (let i = 0; i < 10; i++) {
        const ang = -Math.PI / 2 + (i * Math.PI) / 5;
        const rad = i % 2 === 0 ? outerR : innerR;
        pts.push([cx + Math.cos(ang) * rad, cy + Math.sin(ang) * rad]);
      }
      ctx.fillStyle = hexToRgba(color, 0.10);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.4;
      ctx.shadowColor = color;
      ctx.shadowBlur = 11;
      ctx.beginPath();
      pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.shadowBlur = 0;
      pts.filter((_, i) => i % 2 === 0).forEach(([px, py]) => drawNode(px, py, 3.2));
    } else if (shape === 'line') {
      const x0 = cx - radius * 1.05;
      const y0 = cy + radius * 0.35;
      const x1 = cx + radius * 1.05;
      const y1 = cy - radius * 0.35;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.8;
      ctx.shadowColor = color;
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
      ctx.shadowBlur = 0;
      drawNode(x0, y0);
      drawNode(x1, y1);
    } else if (record.strokes && record.strokes.length) {
      // Normalize freehand strokes into targetBox
      const [bx0, by0, bx1, by1] = record.bbox || [0.2, 0.2, 0.8, 0.8];
      const bw = Math.max(0.05, bx1 - bx0);
      const bh = Math.max(0.05, by1 - by0);
      const scale = Math.min((width * 0.8) / bw, (height * 0.8) / bh);
      const ox = cx - (bx0 + bw * 0.5) * scale;
      const oy = cy - (by0 + bh * 0.5) * scale;

      ctx.strokeStyle = color;
      ctx.lineWidth = 2.6;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.shadowColor = color;
      ctx.shadowBlur = 10;
      for (const st of record.strokes) {
        if (!st || st.length < 2) continue;
        ctx.beginPath();
        st.forEach((p, idx) => {
          const px = ox + p.x * scale;
          const py = oy + p.y * scale;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }
    }

    // Optional label tag underneath hologram
    if (opts.showLabel) {
      const confPct = Math.round((record.confidence || 0.92) * 100);
      const caption = `${record.label || SHAPE_LABELS[shape] || 'SHAPE'} · ${confPct}%`;
      ctx.shadowBlur = 0;
      ctx.font = '700 11px "JetBrains Mono", monospace';
      const tw = ctx.measureText(caption).width + 18;
      const lx = cx - tw * 0.5;
      const ly = Math.min(opts.canvasHeight ? opts.canvasHeight - 54 : y + height + 8, y + height + 6);

      ctx.fillStyle = 'rgba(6, 10, 19, 0.88)';
      ctx.strokeStyle = hexToRgba(color, 0.65);
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(lx, ly, tw, 22, 6);
      else ctx.rect(lx, ly, tw, 22);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = color;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(caption, cx, ly + 11.5);
    }

    ctx.restore();
  }

  // =========================================================================
  // 3. DEMO FINGER SKETCH GENERATORS (Realistic Multi-Point Paths)
  // =========================================================================
  function interpolatePolyline(waypoints, stepsPerSeg = 14, jitter = 0.0025) {
    const pts = [];
    for (let i = 0; i < waypoints.length - 1; i++) {
      const [x0, y0] = waypoints[i];
      const [x1, y1] = waypoints[i + 1];
      for (let s = 0; s <= stepsPerSeg; s++) {
        if (i > 0 && s === 0) continue;
        const t = s / stepsPerSeg;
        pts.push({
          x: x0 + (x1 - x0) * t + (Math.random() - 0.5) * jitter,
          y: y0 + (y1 - y0) * t + (Math.random() - 0.5) * jitter,
        });
      }
    }
    return pts;
  }

  function generatePresetStrokes(preset) {
    if (preset === 'cube') {
      // Realistic 2-stroke finger-drawn wireframe 3D cube!
      // Stroke 1: Front square face
      const s1 = interpolatePolyline([
        [0.36, 0.38], [0.56, 0.38], [0.56, 0.66], [0.36, 0.66], [0.36, 0.38],
      ], 14);
      // Stroke 2: Extruded top + right 3D cube edges
      const s2 = interpolatePolyline([
        [0.36, 0.38], [0.45, 0.27], [0.65, 0.27], [0.56, 0.38],
      ], 12);
      const s3 = interpolatePolyline([
        [0.65, 0.27], [0.65, 0.55], [0.56, 0.66],
      ], 12);
      return [s1, s2, s3];
    }
    if (preset === 'pyramid') {
      const s1 = interpolatePolyline([
        [0.49, 0.26], [0.34, 0.65], [0.56, 0.69], [0.49, 0.26],
      ], 15);
      const s2 = interpolatePolyline([
        [0.49, 0.26], [0.67, 0.57], [0.56, 0.69],
      ], 13);
      return [s1, s2];
    }
    if (preset === 'sphere') {
      const ring = [];
      for (let i = 0; i <= 44; i++) {
        const a = (i / 44) * Math.PI * 2;
        ring.push({ x: 0.50 + Math.cos(a) * 0.14, y: 0.48 + Math.sin(a) * 0.19 });
      }
      const eq = [];
      for (let i = 0; i <= 24; i++) {
        const a = (i / 24) * Math.PI;
        eq.push({ x: 0.50 - Math.cos(a) * 0.14, y: 0.48 + Math.sin(a) * 0.055 });
      }
      return [ring, eq];
    }
    if (preset === 'star') {
      const pts = [];
      const order = [0, 2, 4, 1, 3, 0];
      const verts = [0, 1, 2, 3, 4].map((i) => {
        const a = -Math.PI / 2 + (i * 2 * Math.PI) / 5;
        return [0.50 + Math.cos(a) * 0.15, 0.49 + Math.sin(a) * 0.21];
      });
      return [interpolatePolyline(order.map((idx) => verts[idx]), 13)];
    }
    return [];
  }

  // =========================================================================
  // 4. CREATIONS VAULT STORE (LocalStorage + BroadcastChannel + FastAPI Sync)
  // =========================================================================
  const bc = typeof BroadcastChannel !== 'undefined' ? new BroadcastChannel(CHANNEL_NAME) : null;
  const listeners = new Set();

  function readLocalVault() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      return [];
    }
  }

  function writeLocalVault(items) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(items.slice(0, 120)));
    } catch (_) {
      // Ignore quota errors
    }
  }

  function notifyVaultListeners(items, eventMeta) {
    listeners.forEach((fn) => {
      try {
        fn(items, eventMeta);
      } catch (_) {}
    });
  }

  if (bc) {
    bc.onmessage = (ev) => {
      const items = readLocalVault();
      notifyVaultListeners(items, ev.data || { event: 'sync' });
    };
  }

  window.addEventListener('storage', (ev) => {
    if (ev.key === STORAGE_KEY) {
      notifyVaultListeners(readLocalVault(), { event: 'storage' });
    }
  });

  async function syncFromBackend() {
    try {
      const res = await fetch('/api/shapes');
      if (!res.ok) return readLocalVault();
      const data = await res.json();
      if (Array.isArray(data.shapes)) {
        const local = readLocalVault();
        const byId = new Map();
        [...data.shapes, ...local].forEach((item) => {
          if (item && item.id && !byId.has(item.id)) {
            byId.set(item.id, item);
          }
        });
        const merged = Array.from(byId.values()).sort((a, b) =>
          String(b.created_at || '').localeCompare(String(a.created_at || ''))
        );
        writeLocalVault(merged);
        notifyVaultListeners(merged, { event: 'synced' });
        return merged;
      }
    } catch (_) {
      // Standalone mode
    }
    return readLocalVault();
  }

  async function saveShapeToVault(record) {
    const item = {
      id: record.id || `shp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
      shape: record.shape || 'cube',
      label: record.label || SHAPE_LABELS[record.shape] || '3D CUBE',
      is_3d: record.is_3d !== undefined ? record.is_3d : IS_3D.has(record.shape),
      confidence: record.confidence || 0.94,
      color: record.color || '#00f0ff',
      bbox: record.bbox || [0.3, 0.3, 0.7, 0.7],
      stroke_count: record.stroke_count || (record.strokes ? record.strokes.length : 1),
      segment_count: record.segment_count || 6,
      strokes: record.strokes || [],
      source: record.source || 'finger-air-canvas',
      created_at: record.created_at || new Date().toISOString(),
    };

    const current = readLocalVault().filter((x) => x.id !== item.id);
    current.unshift(item);
    writeLocalVault(current);
    notifyVaultListeners(current, { event: 'shape_created', shape: item });
    if (bc) bc.postMessage({ event: 'shape_created', shape: item });

    try {
      await fetch('/api/shapes', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(item),
      });
    } catch (_) {
      // Saved locally when offline
    }

    return item;
  }

  async function deleteShapeFromVault(id) {
    const next = readLocalVault().filter((x) => x.id !== id);
    writeLocalVault(next);
    notifyVaultListeners(next, { event: 'shape_deleted', id });
    if (bc) bc.postMessage({ event: 'shape_deleted', id });

    try {
      await fetch(`/api/shapes/${encodeURIComponent(id)}`, { method: 'DELETE' });
    } catch (_) {}
    return next;
  }

  async function clearVault() {
    writeLocalVault([]);
    notifyVaultListeners([], { event: 'vault_cleared' });
    if (bc) bc.postMessage({ event: 'vault_cleared' });

    try {
      await fetch('/api/shapes', { method: 'DELETE' });
    } catch (_) {}
    return [];
  }

  function subscribeVault(callback) {
    listeners.add(callback);
    return () => listeners.delete(callback);
  }

  global.VisionAIShapes = {
    SHAPE_LABELS,
    IS_3D,
    recognizeStrokes,
    renderHologramShape,
    drawRawStrokesOverlay,
    generatePresetStrokes,
    readLocalVault,
    syncFromBackend,
    saveShapeToVault,
    deleteShapeFromVault,
    clearVault,
    subscribeVault,
  };
})(window);
