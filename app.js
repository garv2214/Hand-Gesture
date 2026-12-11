/**
 * VisionAI | Spatial Air-Canvas 3D Shape Studio & Biomechanical Gesture HUD (v2.6)
 * - Finger Air-Drawing (Index Point laser pen + multi-stroke lift + auto/Thumbs-Up snap)
 * - Mouse / Trackpad / Touch multi-stroke drawing & AI Hand live auto-sketcher
 * - Real-time 3D Cube, Pyramid, Sphere, Square, Triangle, Circle & Star recognition
 * - On-screen rotating 3D perspective hologram projection + Live Shapes Dashboard sync
 */

(function () {
  'use strict';

  const ShapesAPI = window.VisionAIShapes;

  function refreshIcons() {
    if (window.lucide) {
      window.lucide.createIcons();
    }
  }
  refreshIcons();

  // --- Math Helpers ---
  const clamp = (v, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));
  const ramp = (v, e0, e1) =>
    Math.abs(e1 - e0) < 1e-6 ? (v >= e1 ? 1 : 0) : clamp((v - e0) / (e1 - e0), 0, 1);

  function jointAngleDeg(a, b, c) {
    const v1x = a.x - b.x;
    const v1y = a.y - b.y;
    const v1z = (a.z || 0) - (b.z || 0);
    const v2x = c.x - b.x;
    const v2y = c.y - b.y;
    const v2z = (c.z || 0) - (b.z || 0);
    const n1 = Math.hypot(v1x, v1y, v1z);
    const n2 = Math.hypot(v2x, v2y, v2z);
    if (n1 < 1e-6 || n2 < 1e-6) return 180;
    const cosTheta = clamp((v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2), -1, 1);
    return (Math.acos(cosTheta) * 180) / Math.PI;
  }

  const SENSITIVITY_PRESETS = [
    { key: 'fast', label: 'SENS: FAST', minScore: 0.50, dwellFrames: 3, swipeSpeed: 3.6, hysteresis: 0.05 },
    { key: 'balanced', label: 'SENS: BALANCED', minScore: 0.56, dwellFrames: 5, swipeSpeed: 4.2, hysteresis: 0.08 },
    { key: 'strict', label: 'SENS: STRICT', minScore: 0.65, dwellFrames: 8, swipeSpeed: 5.0, hysteresis: 0.10 },
  ];

  // --- DOM References ---
  const rootHtml = document.documentElement;
  const videoElement = document.getElementById('webcamVideo');
  const canvasElement = document.getElementById('trackingCanvas');
  const canvasCtx = canvasElement ? canvasElement.getContext('2d') : null;
  const waveformCanvas = document.getElementById('waveformCanvas');
  const waveCtx = waveformCanvas ? waveformCanvas.getContext('2d') : null;

  // Header & Navigation
  const vaultCountBadge = document.getElementById('vaultCountBadge');
  const toggleCamBtn = document.getElementById('toggleCamBtn');
  const liveDot = document.getElementById('liveDot');
  const camBtnText = document.getElementById('camBtnText');
  const wsStatusText = document.getElementById('wsStatusText');
  const fpsCounter = document.getElementById('fpsCounter');
  const audioToggleBtn = document.getElementById('audioToggleBtn');
  const themeSwatches = document.querySelectorAll('.theme-swatch');

  // Studio Mode & Viewport Controls
  const feedModeTag = document.getElementById('feedModeTag');
  const modeDrawBtn = document.getElementById('modeDrawBtn');
  const modeCmdBtn = document.getElementById('modeCmdBtn');
  const airDrawDock = document.getElementById('airDrawDock');
  const sensitivityBtn = document.getElementById('sensitivityBtn');
  const sensitivityLabel = document.getElementById('sensitivityLabel');
  const toggleMeshBtn = document.getElementById('toggleMeshBtn');
  const toggleLabelsBtn = document.getElementById('toggleLabelsBtn');

  // Air-Canvas Controls
  const inkSwatches = document.querySelectorAll('.ink-swatch');
  const auto3dBtn = document.getElementById('auto3dBtn');
  const recognizeNowBtn = document.getElementById('recognizeNowBtn');
  const extrudeCubeBtn = document.getElementById('extrudeCubeBtn');
  const undoStrokeBtn = document.getElementById('undoStrokeBtn');
  const clearCanvasBtn = document.getElementById('clearCanvasBtn');
  const sketchPresetBtns = document.querySelectorAll('.sketch-preset-btn');

  // HUD Overlays & Biometrics
  const hudPenState = document.getElementById('hudPenState');
  const hudStrokeCount = document.getElementById('hudStrokeCount');
  const hudHandState = document.getElementById('hudHandState');
  const hudLockState = document.getElementById('hudLockState');
  const hudHoldPct = document.getElementById('hudHoldPct');
  const hudDwellFill = document.getElementById('hudDwellFill');
  const hudGestureBadge = document.getElementById('hudGestureBadge');
  const hudPinchDist = document.getElementById('hudPinchDist');
  const hudVelocity = document.getElementById('hudVelocity');
  const hudAngle = document.getElementById('hudAngle');
  const feedConfPercent = document.getElementById('feedConfPercent');
  const confProgressBar = document.getElementById('confProgressBar');
  const confProgressFill = document.getElementById('confProgressFill');
  const confProgressCursor = document.getElementById('confProgressCursor');
  const armFatigue = document.getElementById('armFatigue');
  const armFatiguePct = document.getElementById('armFatiguePct');

  const fingerBars = [0, 1, 2, 3, 4].map((i) => ({
    fill: document.getElementById(`fingerBar${i}`),
    val: document.getElementById(`fingerVal${i}`),
  }));

  // Mini-Vault & Terminal
  const miniVaultGrid = document.getElementById('miniVaultGrid');
  const terminalLog = document.getElementById('terminalLog');
  const selectedCommandDisplay = document.getElementById('selectedCommandDisplay');
  const clearTerminalBtn = document.getElementById('clearTerminalBtn');
  const eventCountBadge = document.getElementById('eventCountBadge');
  const terminalForm = document.getElementById('terminalForm');
  const terminalInput = document.getElementById('terminalInput');

  // Dialog Modal
  const guideBtn = document.getElementById('guideBtn');
  const guideModal = document.getElementById('guideModal');

  // Gesture Matrix Buttons
  const gestureCells = {
    'pinch': document.getElementById('cell-pinch'),
    'thumbs-up': document.getElementById('cell-thumbs-up'),
    'palm': document.getElementById('cell-palm'),
    'fist': document.getElementById('cell-fist'),
    'swipe-left': document.getElementById('cell-swipe-left'),
    'swipe-right': document.getElementById('cell-swipe-right'),
  };

  // Footer
  const sysStatus = document.getElementById('sysStatus');
  const gestureModeEl = document.getElementById('gestureMode');
  const activeHand = document.getElementById('activeHand');
  const sessionUptime = document.getElementById('sessionUptime');

  // --- Runtime State ---
  let studioMode = 'draw'; // 'draw' | 'command'
  let isWebcamActive = false;
  let isAudioEnabled = true;
  let showMesh = true;
  let showLabels = false;
  let auto3dExtrude = false;
  let inkColor = '#00f0ff';
  let presetIndex = 1;

  let cameraInstance = null;
  let handsDetector = null;
  let backendWs = null;
  let isBackendConnected = false;
  let lastSendTime = 0;
  let lastCommandDispatchAt = 0;

  let lastGesture = 'pinch';
  let manualPoseTarget = 'swipe-left';
  let currentSimLandmarks = null;

  let demoTime = 0;
  let hologramYaw = 0.55;
  let hologramPitch = 0.36;
  let fatigueScore = 12;
  let totalLogEvents = 2;
  const bootTimestamp = Date.now();

  // --- Air-Canvas Drawing State ---
  const AUTO_SNAP_DELAY_MS = 1550;
  let drawnStrokes = [];       // Completed strokes: [[{x, y}, ...], ...]
  let currentStroke = null;    // In-progress stroke: [{x, y}, ...]
  let snappedHologram = null;  // Recognized shape object currently projected on screen
  let lastPenUpAt = 0;
  let fingerPenFrames = 0;
  let isPointerDrawing = false;
  let pointerCursor = null;

  // AI Finger Auto-Sketch State
  let aiSketchState = null; // { strokes, strokeIdx, ptIdx, liftFrames }

  // Mini-Vault preview canvases for live 3D rotation
  let miniPreviewItems = [];

  // Oscilloscope buffers
  const WAVE_LEN = 48;
  const velocityHistory = Array(WAVE_LEN).fill(0.30);
  const apertureHistory = Array(WAVE_LEN).fill(0.45);

  let frameCounter = 0;
  let lastFpsSample = performance.now();

  const themeColors = {
    accent: '#00f0ff',
    accentRgb: '0, 240, 255',
    secondary: '#00ffa3',
    secondaryRgb: '0, 255, 163',
  };

  function syncThemeColors() {
    const styles = getComputedStyle(rootHtml);
    themeColors.accent = styles.getPropertyValue('--accent').trim() || '#00f0ff';
    themeColors.accentRgb = styles.getPropertyValue('--accent-rgb').trim() || '0, 240, 255';
    themeColors.secondary = styles.getPropertyValue('--secondary').trim() || '#00ffa3';
    themeColors.secondaryRgb = styles.getPropertyValue('--secondary-rgb').trim() || '0, 255, 163';
  }
  syncThemeColors();

  // --- Uptime Clock ---
  function formatUptime(ms) {
    const totalSec = Math.floor(ms / 1000);
    const hrs = String(Math.floor(totalSec / 3600)).padStart(2, '0');
    const mins = String(Math.floor((totalSec % 3600) / 60)).padStart(2, '0');
    const secs = String(totalSec % 60).padStart(2, '0');
    return `${hrs}:${mins}:${secs}`;
  }

  setInterval(() => {
    if (sessionUptime) sessionUptime.textContent = formatUptime(Date.now() - bootTimestamp);
  }, 1000);

  // --- Web Audio Synthesizer ---
  const AudioCtxClass = window.AudioContext || window.webkitAudioContext;
  const audioCtx = AudioCtxClass ? new AudioCtxClass() : null;

  function playCyberChirp(type = 'select') {
    if (!isAudioEnabled || !audioCtx) return;
    if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
    try {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.connect(gain);
      gain.connect(audioCtx.destination);

      const now = audioCtx.currentTime;
      if (type === 'select') {
        osc.type = 'sine';
        osc.frequency.setValueAtTime(860, now);
        osc.frequency.exponentialRampToValueAtTime(1680, now + 0.07);
        gain.gain.setValueAtTime(0.04, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.07);
        osc.start(now);
        osc.stop(now + 0.07);
      } else if (type === 'confirm') {
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(523.25, now);
        osc.frequency.setValueAtTime(659.25, now + 0.055);
        osc.frequency.setValueAtTime(1046.5, now + 0.11);
        gain.gain.setValueAtTime(0.065, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.20);
        osc.start(now);
        osc.stop(now + 0.20);
      } else if (type === 'alert') {
        osc.type = 'sawtooth';
        osc.frequency.setValueAtTime(400, now);
        osc.frequency.setValueAtTime(250, now + 0.07);
        gain.gain.setValueAtTime(0.04, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.12);
        osc.start(now);
        osc.stop(now + 0.12);
      }
    } catch (_) {}
  }

  // --- High-DPI Canvas Resize ---
  let viewWidth = 640;
  let viewHeight = 400;
  let waveWidth = 420;
  let waveHeight = 64;

  function resizeCanvases() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvasElement && canvasElement.parentElement) {
      const rect = canvasElement.parentElement.getBoundingClientRect();
      viewWidth = Math.max(200, rect.width);
      viewHeight = Math.max(180, rect.height);
      canvasElement.width = Math.round(viewWidth * dpr);
      canvasElement.height = Math.round(viewHeight * dpr);
      canvasCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    if (waveformCanvas) {
      const wRect = waveformCanvas.getBoundingClientRect();
      if (wRect.width > 0 && wRect.height > 0) {
        waveWidth = wRect.width;
        waveHeight = wRect.height;
        waveformCanvas.width = Math.round(waveWidth * dpr);
        waveformCanvas.height = Math.round(waveHeight * dpr);
        waveCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
    }
  }
  window.addEventListener('resize', resizeCanvases);
  resizeCanvases();

  // --- Terminal Logger ---
  function appendTerminalEntry(tag, message, variant = 'sys') {
    if (!terminalLog) return;
    totalLogEvents += 1;
    const entry = document.createElement('div');
    entry.className = `term-entry ${variant}`;

    const timeSpan = document.createElement('span');
    timeSpan.className = 'term-time';
    timeSpan.textContent = formatUptime(Date.now() - bootTimestamp);

    const tagSpan = document.createElement('span');
    tagSpan.className = 'term-tag';
    tagSpan.textContent = tag;

    const msgSpan = document.createElement('span');
    msgSpan.className = 'term-msg';
    msgSpan.textContent = message;

    entry.append(timeSpan, tagSpan, msgSpan);
    terminalLog.appendChild(entry);

    while (terminalLog.children.length > 40) {
      terminalLog.removeChild(terminalLog.firstElementChild);
    }
    terminalLog.scrollTop = terminalLog.scrollHeight;
    if (eventCountBadge) eventCountBadge.textContent = `${totalLogEvents} EVENTS`;
  }

  // =========================================================================
  // MINI-VAULT & SHAPES DASHBOARD LIVE SYNC
  // =========================================================================
  function updateVaultUI(items) {
    const list = Array.isArray(items) ? items : [];
    if (vaultCountBadge) vaultCountBadge.textContent = String(list.length);

    if (!miniVaultGrid) return;
    miniVaultGrid.innerHTML = '';
    miniPreviewItems = [];

    if (!list.length) {
      const empty = document.createElement('div');
      empty.className = 'mini-empty-msg';
      empty.textContent = 'Draw a Cube, Pyramid, Circle, or Star with your finger to populate your Shapes Dashboard.';
      miniVaultGrid.appendChild(empty);
      return;
    }

    const recent = list.slice(0, 3);
    recent.forEach((item) => {
      const card = document.createElement('a');
      card.href = `dashboard.html#${encodeURIComponent(item.id)}`;
      card.className = 'mini-shape-card';

      const cv = document.createElement('canvas');
      cv.className = 'mini-shape-canvas';
      cv.width = 160;
      cv.height = 110;

      const title = document.createElement('span');
      title.className = 'mini-shape-title';
      title.textContent = item.label || 'SHAPE';

      const meta = document.createElement('span');
      meta.className = 'mini-shape-meta';
      meta.textContent = `${Math.round((item.confidence || 0.92) * 100)}% • ${item.is_3d ? '3D HOLO' : '2D VEC'}`;

      card.append(cv, title, meta);
      miniVaultGrid.appendChild(card);
      miniPreviewItems.push({ canvas: cv, ctx: cv.getContext('2d'), item });
    });
  }

  function renderMiniVaultPreviews() {
    for (const entry of miniPreviewItems) {
      const { canvas, ctx, item } = entry;
      if (!ctx) continue;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ShapesAPI.renderHologramShape(
        ctx,
        item,
        { x: 10, y: 8, width: canvas.width - 20, height: canvas.height - 16 },
        hologramYaw,
        hologramPitch
      );
    }
  }

  if (ShapesAPI) {
    ShapesAPI.subscribeVault((items) => updateVaultUI(items));
    ShapesAPI.syncFromBackend().then((items) => {
      updateVaultUI(items);
      // Run a one-time welcome 3D Cube finger-sketch demonstration if vault is brand new!
      if (!items.length && !sessionStorage.getItem('visionai_demo_shown')) {
        sessionStorage.setItem('visionai_demo_shown', '1');
        setTimeout(() => {
          if (!isWebcamActive && !drawnStrokes.length && !currentStroke) {
            startAiSketch('cube');
          }
        }, 700);
      }
    });
  }

  // =========================================================================
  // AIR-CANVAS PEN STROKE ENGINE & 3D SHAPE RECOGNITION
  // =========================================================================
  function updateStrokeHud(penText, isDrawingNow = false) {
    const count = drawnStrokes.length + (currentStroke && currentStroke.length > 1 ? 1 : 0);
    if (hudStrokeCount) hudStrokeCount.textContent = String(count);
    if (hudPenState) {
      hudPenState.textContent = penText;
      hudPenState.classList.toggle('accent', isDrawingNow);
    }
  }

  function beginPenStroke(normX, normY) {
    // Starting a new drawing after a shape was already snapped clears the old hologram automatically
    if (snappedHologram && drawnStrokes.length === 0) {
      snappedHologram = null;
    }
    currentStroke = [{ x: clamp(normX, 0.02, 0.98), y: clamp(normY, 0.02, 0.98) }];
    updateStrokeHud('PEN DOWN (INK)', true);
  }

  function appendPenPoint(normX, normY) {
    if (!currentStroke) {
      beginPenStroke(normX, normY);
      return;
    }
    const cx = clamp(normX, 0.02, 0.98);
    const cy = clamp(normY, 0.02, 0.98);
    const prev = currentStroke[currentStroke.length - 1];
    // Smooth freehand stroke jitter
    const sx = prev.x * 0.42 + cx * 0.58;
    const sy = prev.y * 0.42 + cy * 0.58;
    if (Math.hypot(sx - prev.x, sy - prev.y) >= 0.0035) {
      currentStroke.push({ x: sx, y: sy });
      updateStrokeHud('DRAWING STROKE', true);
    }
  }

  function endPenStroke() {
    if (currentStroke) {
      if (currentStroke.length >= 4) {
        drawnStrokes.push(currentStroke);
        lastPenUpAt = performance.now();
        updateStrokeHud('PEN LIFTED', false);
      } else {
        updateStrokeHud(drawnStrokes.length ? 'PEN LIFTED' : 'READY TO DRAW', false);
      }
      currentStroke = null;
    }
  }

  function clearAirCanvas(silent = false) {
    aiSketchState = null;
    drawnStrokes = [];
    currentStroke = null;
    snappedHologram = null;
    lastPenUpAt = 0;
    updateStrokeHud('READY TO DRAW', false);
    if (hudLockState) hudLockState.textContent = 'AIR RECOGNIZER';
    if (hudHoldPct) hudHoldPct.textContent = 'READY';
    if (hudDwellFill) hudDwellFill.style.setProperty('--dwell-pct', '0%');
    if (hudGestureBadge) hudGestureBadge.textContent = 'POINT TO DRAW';
    if (!silent) {
      appendTerminalEntry('CANVAS', 'Air-Canvas cleared. Ready for next finger sketch.', 'info');
      playCyberChirp('select');
    }
  }

  async function finalizeAndRecognizeDrawing(source = 'finger-air-canvas', forceShape = null) {
    endPenStroke();
    if (!ShapesAPI) return;

    // Allow extruding an already snapped 2D shape into a 3D Cube!
    if (drawnStrokes.length === 0 && snappedHologram && forceShape) {
      const upgraded = {
        ...snappedHologram,
        shape: forceShape,
        label: ShapesAPI.SHAPE_LABELS[forceShape] || '3D CUBE',
        is_3d: true,
        confidence: Math.max(0.95, snappedHologram.confidence || 0.95),
      };
      snappedHologram = upgraded;
      await ShapesAPI.saveShapeToVault(upgraded);
      if (hudGestureBadge) hudGestureBadge.textContent = `${upgraded.label} LOCKED`;
      if (selectedCommandDisplay) selectedCommandDisplay.textContent = `${upgraded.label} -> VAULT`;
      appendTerminalEntry('3D', `Extruded shape to rotating ${upgraded.label} and updated Dashboard.`, 'exec');
      playCyberChirp('confirm');
      return;
    }

    if (drawnStrokes.length === 0) {
      appendTerminalEntry('INFO', 'Draw a Cube, Pyramid, Circle, or Square first (or click Draw 3D Cube)!', 'info');
      return;
    }

    const strokesCopy = drawnStrokes.map((st) => st.map((p) => ({ x: p.x, y: p.y })));
    const result = ShapesAPI.recognizeStrokes(strokesCopy, auto3dExtrude);
    const finalShape = forceShape || result.shape;
    const finalLabel = ShapesAPI.SHAPE_LABELS[finalShape] || result.label;

    const saved = await ShapesAPI.saveShapeToVault({
      shape: finalShape,
      label: finalLabel,
      is_3d: ShapesAPI.IS_3D.has(finalShape),
      confidence: forceShape ? 0.96 : result.confidence,
      color: inkColor,
      bbox: result.bbox,
      stroke_count: strokesCopy.length,
      segment_count: result.segment_count,
      strokes: strokesCopy,
      source,
    });

    snappedHologram = saved;
    drawnStrokes = [];
    currentStroke = null;
    lastPenUpAt = 0;

    const confPct = Math.round((saved.confidence || 0.92) * 100);
    updateStrokeHud(`SNAPPED: ${saved.label}`, false);
    if (hudLockState) hudLockState.textContent = saved.is_3d ? '3D HOLOGRAM' : '2D VECTOR';
    if (hudHoldPct) hudHoldPct.textContent = `${confPct}%`;
    if (hudDwellFill) hudDwellFill.style.setProperty('--dwell-pct', '100%');
    if (hudGestureBadge) hudGestureBadge.textContent = saved.label;
    if (feedConfPercent) feedConfPercent.textContent = `${confPct}%`;
    if (confProgressFill) confProgressFill.style.setProperty('--conf-pct', `${confPct}%`);
    if (confProgressCursor) confProgressCursor.style.setProperty('--conf-pct', `${confPct}%`);
    if (selectedCommandDisplay) selectedCommandDisplay.textContent = `${saved.label} SAVED TO VAULT`;

    appendTerminalEntry(
      'SHAPE',
      `Recognized ${saved.label} (${confPct}% match, ${saved.stroke_count} stroke${saved.stroke_count > 1 ? 's' : ''}) -> Synced to Shapes Dashboard.`,
      'exec'
    );
    playCyberChirp('confirm');
  }

  // --- Render Freehand Strokes + Snapped 3D Hologram onto Main Viewport ---
  function renderAirCanvasLayer(w, h, nowMs) {
    if (!canvasCtx || !ShapesAPI) return;
    hologramYaw += 0.016;

    // 1. Render finalized 3D Hologram / Vector Blueprint right at the drawn bounding box!
    if (snappedHologram) {
      // Faint ghost of the user's original finger strokes underneath the snapped hologram
      ShapesAPI.drawRawStrokesOverlay(canvasCtx, snappedHologram.strokes, w, h, snappedHologram.color, 0.18, 2);

      const [bx0, by0, bx1, by1] = snappedHologram.bbox || [0.32, 0.25, 0.68, 0.72];
      const boxW = clamp((bx1 - bx0) * w, 130, w * 0.62);
      const boxH = clamp((by1 - by0) * h, 130, h * 0.62);
      const centerX = ((bx0 + bx1) * 0.5) * w;
      const centerY = ((by0 + by1) * 0.5) * h;

      ShapesAPI.renderHologramShape(
        canvasCtx,
        snappedHologram,
        {
          x: centerX - boxW * 0.5,
          y: centerY - boxH * 0.5,
          width: boxW,
          height: boxH,
        },
        hologramYaw,
        hologramPitch,
        { showLabel: true, canvasHeight: h }
      );
    }

    // 2. Render active & completed neon finger ink strokes
    const allActiveStrokes = currentStroke ? [...drawnStrokes, currentStroke] : drawnStrokes;
    if (allActiveStrokes.length > 0) {
      canvasCtx.save();
      canvasCtx.lineCap = 'round';
      canvasCtx.lineJoin = 'round';

      for (const st of allActiveStrokes) {
        if (!st || st.length < 2) continue;
        // Outer neon aura
        canvasCtx.strokeStyle = inkColor;
        canvasCtx.lineWidth = 4.2;
        canvasCtx.shadowColor = inkColor;
        canvasCtx.shadowBlur = 14;
        canvasCtx.beginPath();
        st.forEach((p, idx) => {
          if (idx === 0) canvasCtx.moveTo(p.x * w, p.y * h);
          else canvasCtx.lineTo(p.x * w, p.y * h);
        });
        canvasCtx.stroke();

        // Crisp hot white core
        canvasCtx.shadowBlur = 0;
        canvasCtx.strokeStyle = 'rgba(255, 255, 255, 0.75)';
        canvasCtx.lineWidth = 1.4;
        canvasCtx.stroke();
      }
      canvasCtx.restore();
    }

    // 3. Auto-Snap Idle Countdown Check (when strokes are waiting & pen is lifted)
    if (
      studioMode === 'draw' &&
      drawnStrokes.length > 0 &&
      !currentStroke &&
      !isPointerDrawing &&
      !aiSketchState &&
      lastPenUpAt > 0
    ) {
      const elapsed = nowMs - lastPenUpAt;
      const pct = clamp(elapsed / AUTO_SNAP_DELAY_MS, 0, 1);
      const pctInt = Math.round(pct * 100);
      if (hudLockState) hudLockState.textContent = 'AUTO-RECOGNIZING...';
      if (hudHoldPct) hudHoldPct.textContent = `${pctInt}%`;
      if (hudDwellFill) hudDwellFill.style.setProperty('--dwell-pct', `${pctInt}%`);

      if (elapsed >= AUTO_SNAP_DELAY_MS) {
        finalizeAndRecognizeDrawing(isWebcamActive ? 'finger-air-canvas' : 'pointer-canvas');
      }
    }

    // 4. Pointer cursor halo when drawing with mouse/trackpad
    if (pointerCursor && isPointerDrawing) {
      canvasCtx.save();
      canvasCtx.strokeStyle = inkColor;
      canvasCtx.fillStyle = '#ffffff';
      canvasCtx.lineWidth = 2;
      canvasCtx.shadowColor = inkColor;
      canvasCtx.shadowBlur = 12;
      canvasCtx.beginPath();
      canvasCtx.arc(pointerCursor.x * w, pointerCursor.y * h, 9, 0, Math.PI * 2);
      canvasCtx.stroke();
      canvasCtx.beginPath();
      canvasCtx.arc(pointerCursor.x * w, pointerCursor.y * h, 3, 0, Math.PI * 2);
      canvasCtx.fill();
      canvasCtx.restore();
    }
  }

  // --- Mouse / Trackpad / Touch Drawing Handlers on #trackingCanvas ---
  if (canvasElement) {
    const getNormCoords = (ev) => {
      const rect = canvasElement.getBoundingClientRect();
      return {
        x: (ev.clientX - rect.left) / Math.max(rect.width, 1),
        y: (ev.clientY - rect.top) / Math.max(rect.height, 1),
      };
    };

    canvasElement.addEventListener('pointerdown', (ev) => {
      if (studioMode !== 'draw' || ev.button !== 0) return;
      aiSketchState = null;
      canvasElement.setPointerCapture(ev.pointerId);
      isPointerDrawing = true;
      const pt = getNormCoords(ev);
      pointerCursor = pt;
      beginPenStroke(pt.x, pt.y);
    });

    canvasElement.addEventListener('pointermove', (ev) => {
      if (!isPointerDrawing || studioMode !== 'draw') return;
      const pt = getNormCoords(ev);
      pointerCursor = pt;
      appendPenPoint(pt.x, pt.y);
    });

    const finishPointer = (ev) => {
      if (!isPointerDrawing) return;
      isPointerDrawing = false;
      pointerCursor = null;
      try {
        canvasElement.releasePointerCapture(ev.pointerId);
      } catch (_) {}
      endPenStroke();
    };

    canvasElement.addEventListener('pointerup', finishPointer);
    canvasElement.addEventListener('pointercancel', finishPointer);
  }

  // --- AI Cybernetic Finger Auto-Sketch Demo ---
  function startAiSketch(presetName) {
    if (!ShapesAPI) return;
    if (studioMode !== 'draw') setStudioMode('draw');
    const strokes = ShapesAPI.generatePresetStrokes(presetName);
    if (!strokes.length) return;

    drawnStrokes = [];
    currentStroke = null;
    snappedHologram = null;
    lastPenUpAt = 0;

    aiSketchState = {
      preset: presetName,
      strokes,
      strokeIdx: 0,
      ptIdx: 0,
      liftPauseFrames: 0,
    };

    appendTerminalEntry('DEMO', `AI Finger sketching ${presetName.toUpperCase()} wireframe...`, 'info');
    playCyberChirp('select');
  }

  sketchPresetBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.dataset.sketch) startAiSketch(btn.dataset.sketch);
    });
  });

  // =========================================================================
  // BIOMECHANICAL HAND GESTURE CLASSIFIER & TEMPORAL STABILIZER
  // =========================================================================
  const recognizerState = {
    smoothedNorm: null,
    prevPalmCenter: null,
    lastFrameAt: 0,
    palmTrace: [],
    swipeLockUntil: 0,
    activeSwipeGesture: 'neutral',
    lockedGesture: 'neutral',
    pendingCandidate: 'neutral',
    dwellCount: 0,
    dwellProgress: 1.0,
  };

  function resetRecognizerState() {
    recognizerState.smoothedNorm = null;
    recognizerState.prevPalmCenter = null;
    recognizerState.palmTrace = [];
    recognizerState.swipeLockUntil = 0;
    recognizerState.lockedGesture = 'neutral';
    recognizerState.pendingCandidate = 'neutral';
    recognizerState.dwellCount = 0;
    recognizerState.dwellProgress = 0;
    fingerPenFrames = 0;
  }

  function smoothLandmarks(rawLandmarks, nowMs) {
    const dt = (nowMs - recognizerState.lastFrameAt) / 1000;
    recognizerState.lastFrameAt = nowMs;

    if (!recognizerState.smoothedNorm || dt <= 0 || dt > 0.35) {
      recognizerState.smoothedNorm = rawLandmarks.map((p) => ({ x: p.x, y: p.y, z: p.z || 0 }));
      return { smoothed: recognizerState.smoothedNorm, dt: 0.016 };
    }

    let motionSum = 0;
    for (let i = 0; i < 21; i++) {
      motionSum += Math.hypot(
        rawLandmarks[i].x - recognizerState.smoothedNorm[i].x,
        rawLandmarks[i].y - recognizerState.smoothedNorm[i].y
      );
    }
    const meanSpeed = (motionSum / 21) / Math.max(dt, 0.004);
    const alpha = clamp(0.38 + meanSpeed * 0.45, 0.38, 0.90);

    for (let i = 0; i < 21; i++) {
      const prev = recognizerState.smoothedNorm[i];
      const curr = rawLandmarks[i];
      prev.x += alpha * (curr.x - prev.x);
      prev.y += alpha * (curr.y - prev.y);
      prev.z += alpha * ((curr.z || 0) - prev.z);
    }
    return { smoothed: recognizerState.smoothedNorm, dt };
  }

  function computeBiomechanicalKinematics(pts, palmCenter, palmScale) {
    const wrist = pts[0];

    const thmMcpAng = jointAngleDeg(pts[1], pts[2], pts[3]);
    const thmIpAng = jointAngleDeg(pts[2], pts[3], pts[4]);
    const thmStraight = ramp((thmMcpAng + thmIpAng) * 0.5, 128, 165);
    const thmIdxMcpDist = Math.hypot(pts[4].x - pts[5].x, pts[4].y - pts[5].y) / palmScale;
    const thmPnkMcpDist = Math.hypot(pts[4].x - pts[17].x, pts[4].y - pts[17].y) / palmScale;
    const thmAbduction = ramp(thmIdxMcpDist, 0.38, 0.85) * 0.55 + ramp(thmPnkMcpDist, 0.75, 1.35) * 0.45;
    const thumbExt = clamp(0.45 * thmStraight + 0.55 * thmAbduction);

    const extensions = [thumbExt];
    const chains = [
      [5, 6, 7, 8],
      [9, 10, 11, 12],
      [13, 14, 15, 16],
      [17, 18, 19, 20],
    ];

    for (let c = 0; c < chains.length; c++) {
      const [mcpI, pipI, dipI, tipI] = chains[c];
      const pMcp = { x: pts[mcpI].x, y: pts[mcpI].y, z: pts[mcpI].z * 0.35 };
      const pPip = { x: pts[pipI].x, y: pts[pipI].y, z: pts[pipI].z * 0.35 };
      const pDip = { x: pts[dipI].x, y: pts[dipI].y, z: pts[dipI].z * 0.35 };
      const pTip = { x: pts[tipI].x, y: pts[tipI].y, z: pts[tipI].z * 0.35 };

      const pipAng = jointAngleDeg(pMcp, pPip, pDip);
      const dipAng = jointAngleDeg(pPip, pDip, pTip);
      const meanAng = 0.65 * pipAng + 0.35 * dipAng;

      const tipWrist = Math.hypot(pts[tipI].x - wrist.x, pts[tipI].y - wrist.y);
      const pipWrist = Math.max(1e-4, Math.hypot(pts[pipI].x - wrist.x, pts[pipI].y - wrist.y));
      const mcpWrist = Math.max(1e-4, Math.hypot(pts[mcpI].x - wrist.x, pts[mcpI].y - wrist.y));
      const tipPalm = Math.hypot(pts[tipI].x - palmCenter.x, pts[tipI].y - palmCenter.y) / palmScale;

      const angleScore = ramp(meanAng, 110, 162);
      const radialScore = ramp(tipWrist / mcpWrist, 1.05, 1.68);
      const outwardScore = ramp(tipWrist / pipWrist, 0.96, 1.28);
      const palmClearScore = ramp(tipPalm, 0.52, 1.08);

      extensions.push(
        clamp(0.42 * angleScore + 0.28 * radialScore + 0.15 * outwardScore + 0.15 * palmClearScore)
      );
    }

    return extensions;
  }

  function detectDynamicSwipe(nowMs, palmX, palmY, palmScale, minSwipeSpeed) {
    const trace = recognizerState.palmTrace;
    trace.push({ t: nowMs, x: palmX, y: palmY });
    while (trace.length > 10) trace.shift();

    if (nowMs < recognizerState.swipeLockUntil) {
      return nowMs < recognizerState.swipeLockUntil - 260 ? recognizerState.activeSwipeGesture : null;
    }

    for (let i = 0; i < trace.length - 1; i++) {
      const dtSec = (nowMs - trace[i].t) / 1000;
      if (dtSec >= 0.09 && dtSec <= 0.27) {
        const dx = (palmX - trace[i].x) / Math.max(palmScale, 0.08);
        const dy = (palmY - trace[i].y) / Math.max(palmScale, 0.08);
        const speedNorm = Math.abs(dx) / dtSec;
        if (Math.abs(dx) > 0.85 && Math.abs(dx) > 2.0 * Math.abs(dy) && speedNorm > minSwipeSpeed) {
          const dir = dx > 0 ? 'swipe-right' : 'swipe-left';
          recognizerState.activeSwipeGesture = dir;
          recognizerState.swipeLockUntil = nowMs + 680;
          recognizerState.palmTrace = [];
          return dir;
        }
      }
    }
    return null;
  }

  function evaluateHandBiometrics(smoothedLandmarks, aspectRatio, dt, nowMs, isSimulation = false) {
    const preset = SENSITIVITY_PRESETS[presetIndex];
    const pts = smoothedLandmarks.map((p) => ({
      x: p.x * aspectRatio,
      y: p.y,
      z: (p.z || 0) * aspectRatio,
    }));

    const palmIndices = [0, 5, 9, 13, 17];
    let pcx = 0;
    let pcy = 0;
    palmIndices.forEach((idx) => {
      pcx += pts[idx].x;
      pcy += pts[idx].y;
    });
    const palmCenter = { x: pcx / 5, y: pcy / 5 };

    const palmLen = Math.hypot(pts[9].x - pts[0].x, pts[9].y - pts[0].y);
    const palmWid = Math.hypot(pts[5].x - pts[17].x, pts[5].y - pts[17].y);
    const palmScale = Math.max(0.05, 0.6 * palmLen + 0.4 * palmWid);

    let velocityMm = 0;
    if (recognizerState.prevPalmCenter && dt > 0 && dt < 0.4) {
      const dispNorm =
        Math.hypot(
          palmCenter.x - recognizerState.prevPalmCenter.x,
          palmCenter.y - recognizerState.prevPalmCenter.y
        ) / palmScale;
      velocityMm = Math.min(999, (dispNorm * 85) / dt);
    }
    recognizerState.prevPalmCenter = palmCenter;

    const ext = computeBiomechanicalKinematics(pts, palmCenter, palmScale);
    const [thmExt, idxExt, midExt, rngExt, pnkExt] = ext;
    const idxCurl = 1 - idxExt;
    const midCurl = 1 - midExt;
    const rngCurl = 1 - rngExt;
    const pnkCurl = 1 - pnkExt;

    const pinchNorm = Math.hypot(pts[4].x - pts[8].x, pts[4].y - pts[8].y) / palmScale;
    const idxTipPalm = Math.hypot(pts[8].x - palmCenter.x, pts[8].y - palmCenter.y) / palmScale;
    const thmTipPalm = Math.hypot(pts[4].x - palmCenter.x, pts[4].y - palmCenter.y) / palmScale;
    const vSpread = Math.hypot(pts[8].x - pts[12].x, pts[8].y - pts[12].y) / palmScale;

    const angleDeg =
      ((Math.atan2(pts[8].y - pts[0].y, pts[8].x - pts[0].x) * 180) / Math.PI + 450) % 360;

    // Dedicated Air-Pen Index Pointing Detector (works upright, tilted, or sideways!)
    const isIndexPenPose =
      idxExt >= 0.60 && (midExt + rngExt + pnkExt) / 3 <= 0.43 && pinchNorm >= 0.34;

    const scores = {};
    const fourFingerCurl = 0.28 * idxCurl + 0.26 * midCurl + 0.24 * rngCurl + 0.22 * pnkCurl;
    const thumbUpVec = (pts[2].y - pts[4].y) / palmScale;
    const thumbTucked = 1 - ramp(thumbUpVec, 0.48, 0.82) * ramp(thmExt, 0.55, 0.85);
    const otherThreeCurled = (midCurl + rngCurl + pnkCurl) / 3;
    scores['fist'] = fourFingerCurl * (0.35 + 0.65 * otherThreeCurled) * thumbTucked;

    const pinchTightHi = recognizerState.lockedGesture === 'pinch' ? 0.48 : 0.39;
    const pinchProx = 1 - ramp(pinchNorm, 0.16, pinchTightHi);
    const otherThreeExt = (midExt + rngExt + pnkExt) / 3;
    const tipsAwayFromCore = ramp(0.5 * (idxTipPalm + thmTipPalm), 0.52, 0.82);
    const notClenchedFist = Math.max(otherThreeExt, tipsAwayFromCore * (1 - 0.5 * idxCurl));
    scores['pinch'] = pinchProx * clamp(0.25 + 0.95 * notClenchedFist);

    const fourCurledGate = ramp(fourFingerCurl, 0.52, 0.82);
    const thumbUpward = ramp(thumbUpVec, 0.38, 0.76);
    const thumbClear = ramp(thmTipPalm, 0.62, 1.05);
    scores['thumbs-up'] = fourCurledGate * thumbUpward * (0.4 * thmExt + 0.6 * thumbClear);

    const fourExtMean = 0.25 * (idxExt + midExt + rngExt + pnkExt);
    const minFourExt = Math.min(idxExt, midExt, rngExt, pnkExt);
    const unpinched = ramp(pinchNorm, 0.42, 0.72);
    const steadyGate = 1 - ramp(velocityMm, 320, 560) * 0.45;
    scores['palm'] =
      ramp(fourExtMean, 0.65, 0.88) *
      ramp(minFourExt, 0.48, 0.75) *
      unpinched *
      (0.72 + 0.28 * thmExt) *
      steadyGate;

    const twoUp = ramp(Math.min(idxExt, midExt), 0.60, 0.85);
    const twoDown = ramp(Math.min(rngCurl, pnkCurl), 0.52, 0.82);
    const spreadBonus = 0.75 + 0.25 * ramp(vSpread, 0.22, 0.48);
    scores['peace'] = twoUp * twoDown * ramp(pinchNorm, 0.36, 0.58) * spreadBonus;

    const onlyIndex =
      ramp(idxExt, 0.62, 0.86) * ramp(otherThreeCurled, 0.55, 0.82) * ramp(pinchNorm, 0.38, 0.60);
    const idxDx = (pts[8].x - pts[5].x) / palmScale;
    const wristDx = (pts[8].x - pts[0].x) / palmScale;
    const horizDir = 0.65 * idxDx + 0.35 * wristDx;

    scores['swipe-left'] = onlyIndex * ramp(-horizDir, 0.18, 0.55);
    scores['swipe-right'] = onlyIndex * ramp(horizDir, 0.18, 0.55);

    const dynamicSwipe =
      !isSimulation && studioMode === 'command'
        ? detectDynamicSwipe(nowMs, palmCenter.x, palmCenter.y, palmScale, preset.swipeSpeed)
        : null;
    if (dynamicSwipe) scores[dynamicSwipe] = Math.max(scores[dynamicSwipe], 0.95);

    if (scores[recognizerState.lockedGesture] !== undefined) {
      scores[recognizerState.lockedGesture] = Math.min(
        1.0,
        scores[recognizerState.lockedGesture] + preset.hysteresis
      );
    }

    let bestGesture = 'neutral';
    let bestScore = 0;
    Object.keys(scores).forEach((key) => {
      if (scores[key] > bestScore) {
        bestScore = scores[key];
        bestGesture = key;
      }
    });

    const candidate = bestScore >= preset.minScore ? bestGesture : 'neutral';
    let newlyConfirmed = false;

    if (isSimulation) {
      recognizerState.lockedGesture = candidate;
      recognizerState.dwellProgress = 1.0;
    } else if (dynamicSwipe) {
      newlyConfirmed = recognizerState.lockedGesture !== dynamicSwipe;
      recognizerState.lockedGesture = dynamicSwipe;
      recognizerState.pendingCandidate = dynamicSwipe;
      recognizerState.dwellCount = preset.dwellFrames;
      recognizerState.dwellProgress = 1.0;
    } else if (candidate === recognizerState.lockedGesture) {
      recognizerState.pendingCandidate = candidate;
      recognizerState.dwellCount = preset.dwellFrames;
      recognizerState.dwellProgress = 1.0;
    } else {
      if (candidate === recognizerState.pendingCandidate) {
        recognizerState.dwellCount += 1;
      } else {
        recognizerState.pendingCandidate = candidate;
        recognizerState.dwellCount = Math.max(1, recognizerState.dwellCount - 1);
      }
      recognizerState.dwellProgress = clamp(recognizerState.dwellCount / preset.dwellFrames, 0, 1);
      if (recognizerState.dwellCount >= preset.dwellFrames) {
        recognizerState.lockedGesture = candidate;
        recognizerState.dwellProgress = 1.0;
        newlyConfirmed = candidate !== 'neutral';
      }
    }

    const activeGesture = recognizerState.lockedGesture;
    const confidence =
      activeGesture !== 'neutral'
        ? clamp(scores[activeGesture] || bestScore, 0.55, 0.995)
        : clamp(1 - bestScore * 0.5, 0.65, 0.92);

    return {
      gesture: activeGesture,
      isIndexPenPose,
      pendingCandidate: recognizerState.pendingCandidate,
      dwellProgress: recognizerState.dwellProgress,
      newlyConfirmed,
      confidence,
      velocityMm,
      angleDeg,
      pinchNorm,
      palmScale,
      extensionsPct: ext.map((e) => Math.round(e * 100)),
    };
  }

  // --- Dual-Trace Oscilloscope ---
  function drawWaveform(normVelocity, normAperture) {
    if (!waveCtx || !waveformCanvas) return;
    velocityHistory.push(clamp(normVelocity, 0.05, 0.95));
    velocityHistory.shift();
    apertureHistory.push(clamp(normAperture, 0.08, 0.92));
    apertureHistory.shift();

    const w = waveWidth;
    const h = waveHeight;
    waveCtx.clearRect(0, 0, w, h);

    waveCtx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
    waveCtx.lineWidth = 1;
    [0.25, 0.5, 0.75].forEach((ratio) => {
      waveCtx.beginPath();
      waveCtx.moveTo(0, h * ratio);
      waveCtx.lineTo(w, h * ratio);
      waveCtx.stroke();
    });

    const step = w / (WAVE_LEN - 1);

    waveCtx.save();
    waveCtx.setLineDash([4, 4]);
    waveCtx.strokeStyle = `rgba(${themeColors.secondaryRgb}, 0.75)`;
    waveCtx.lineWidth = 1.4;
    waveCtx.beginPath();
    apertureHistory.forEach((v, idx) => {
      const x = idx * step;
      const y = h - v * (h - 10) - 5;
      if (idx === 0) waveCtx.moveTo(x, y);
      else waveCtx.lineTo(x, y);
    });
    waveCtx.stroke();
    waveCtx.restore();

    waveCtx.save();
    const grad = waveCtx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, `rgba(${themeColors.accentRgb}, 0.30)`);
    grad.addColorStop(1, `rgba(${themeColors.accentRgb}, 0.0)`);

    waveCtx.beginPath();
    velocityHistory.forEach((v, idx) => {
      const x = idx * step;
      const y = h - v * (h - 10) - 5;
      if (idx === 0) waveCtx.moveTo(x, y);
      else waveCtx.lineTo(x, y);
    });
    waveCtx.strokeStyle = themeColors.accent;
    waveCtx.lineWidth = 2;
    waveCtx.shadowColor = themeColors.accent;
    waveCtx.shadowBlur = 8;
    waveCtx.stroke();

    waveCtx.shadowBlur = 0;
    waveCtx.lineTo(w, h);
    waveCtx.lineTo(0, h);
    waveCtx.closePath();
    waveCtx.fillStyle = grad;
    waveCtx.fill();
    waveCtx.restore();
  }

  // --- Update Biometrics DOM ---
  function updateTelemetry(biometrics, handState, activeHandStr = 'RIGHT') {
    const { confidence, velocityMm, angleDeg, pinchNorm, extensionsPct } = biometrics;
    const pctInt = clamp(Math.round(confidence * 100), 0, 100);

    if (!snappedHologram) {
      if (feedConfPercent) feedConfPercent.textContent = `${pctInt}%`;
      if (confProgressBar) confProgressBar.setAttribute('aria-valuenow', String(pctInt));
      if (confProgressFill) confProgressFill.style.setProperty('--conf-pct', `${pctInt}%`);
      if (confProgressCursor) confProgressCursor.style.setProperty('--conf-pct', `${pctInt}%`);
    }

    if (hudVelocity) hudVelocity.textContent = `${Math.round(velocityMm)} mm/s`;
    if (hudHandState) hudHandState.textContent = handState;
    if (hudAngle) hudAngle.textContent = `${Math.round(angleDeg)}°`;
    if (activeHand) activeHand.textContent = activeHandStr;
    if (hudPinchDist) hudPinchDist.textContent = pinchNorm.toFixed(3);

    extensionsPct.forEach((pct, idx) => {
      const bar = fingerBars[idx];
      if (bar.fill) bar.fill.style.setProperty('--ext-pct', `${pct}%`);
      if (bar.val) bar.val.textContent = `${pct}%`;
    });

    if (velocityMm > 75) fatigueScore = Math.min(100, fatigueScore + 0.06);
    else fatigueScore = Math.max(8, fatigueScore - 0.025);

    const roundedFatigue = Math.round(fatigueScore);
    if (armFatiguePct) armFatiguePct.textContent = `${roundedFatigue}%`;
    if (armFatigue) {
      if (roundedFatigue < 32) armFatigue.textContent = 'LOW';
      else if (roundedFatigue < 68) armFatigue.textContent = 'MODERATE';
      else armFatigue.textContent = 'ELEVATED';
    }

    drawWaveform(Math.min(0.95, 0.14 + velocityMm / 160), Math.min(0.92, pinchNorm * 0.85));
  }

  // --- Cyberpunk Hand Skeleton & Index Laser Pen Tip Renderer ---
  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  const KEY_LABELS = {
    0: 'WRIST [0]',
    4: 'THM [4]',
    8: 'PEN_TIP [8]',
    12: 'MID [12]',
  };

  function renderCyberpunkHand(landmarks, projection, isPenActive = false, opacity = 1.0) {
    if (!canvasCtx || !landmarks || landmarks.length < 21) return;
    const { offsetX, offsetY, drawW, drawH } = projection;
    const toX = (pt) => offsetX + pt.x * drawW;
    const toY = (pt) => offsetY + pt.y * drawH;

    canvasCtx.save();
    canvasCtx.globalAlpha = opacity;

    const palmIndices = [0, 5, 9, 13, 17];
    let cx = 0;
    let cy = 0;
    palmIndices.forEach((idx) => {
      cx += toX(landmarks[idx]);
      cy += toY(landmarks[idx]);
    });
    cx /= 5;
    cy /= 5;

    if (showMesh) {
      const meshGrad = canvasCtx.createRadialGradient(cx, cy, 4, cx, cy, 80);
      meshGrad.addColorStop(0, `rgba(${themeColors.accentRgb}, 0.16)`);
      meshGrad.addColorStop(1, `rgba(${themeColors.accentRgb}, 0.02)`);
      canvasCtx.fillStyle = meshGrad;
      canvasCtx.beginPath();
      palmIndices.forEach((idx, i) => {
        const px = toX(landmarks[idx]);
        const py = toY(landmarks[idx]);
        if (i === 0) canvasCtx.moveTo(px, py);
        else canvasCtx.lineTo(px, py);
      });
      canvasCtx.closePath();
      canvasCtx.fill();
    }

    canvasCtx.save();
    canvasCtx.strokeStyle = `rgba(${themeColors.accentRgb}, 0.78)`;
    canvasCtx.lineWidth = 2.2;
    canvasCtx.shadowColor = themeColors.accent;
    canvasCtx.shadowBlur = 9;
    canvasCtx.lineCap = 'round';
    HAND_CONNECTIONS.forEach(([a, b]) => {
      canvasCtx.beginPath();
      canvasCtx.moveTo(toX(landmarks[a]), toY(landmarks[a]));
      canvasCtx.lineTo(toX(landmarks[b]), toY(landmarks[b]));
      canvasCtx.stroke();
    });
    canvasCtx.restore();

    landmarks.forEach((p, idx) => {
      const px = toX(p);
      const py = toY(p);
      const isPenTip = idx === 8 && studioMode === 'draw';
      const radius = isPenTip && isPenActive ? 7.5 : idx === 8 || idx === 4 ? 5.0 : 3.2;

      canvasCtx.save();
      canvasCtx.fillStyle = '#070b14';
      canvasCtx.strokeStyle = isPenTip ? inkColor : themeColors.accent;
      canvasCtx.lineWidth = isPenTip ? 2.2 : 1.5;
      canvasCtx.shadowColor = isPenTip ? inkColor : themeColors.accent;
      canvasCtx.shadowBlur = isPenTip && isPenActive ? 16 : 6;
      canvasCtx.beginPath();
      canvasCtx.arc(px, py, radius, 0, Math.PI * 2);
      canvasCtx.fill();
      canvasCtx.stroke();

      if (isPenTip && isPenActive) {
        canvasCtx.beginPath();
        canvasCtx.arc(px, py, 14, 0, Math.PI * 2);
        canvasCtx.strokeStyle = inkColor;
        canvasCtx.lineWidth = 1.2;
        canvasCtx.stroke();
      }

      canvasCtx.shadowBlur = 0;
      canvasCtx.fillStyle = '#ffffff';
      canvasCtx.beginPath();
      canvasCtx.arc(px, py, 1.5, 0, Math.PI * 2);
      canvasCtx.fill();
      canvasCtx.restore();

      if (showLabels && KEY_LABELS[idx]) {
        canvasCtx.font = '600 10px "JetBrains Mono", monospace';
        canvasCtx.fillStyle = `rgba(${themeColors.accentRgb}, 0.9)`;
        canvasCtx.fillText(KEY_LABELS[idx], px + 10, py - 8);
      }
    });

    canvasCtx.restore();
  }

  // --- Backend WebSocket & REST Dispatch ---
  function initBackendWebSocket() {
    if (!window.location.host) return;
    try {
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      backendWs = new WebSocket(`${protocol}//${window.location.host}/ws/telemetry`);
      backendWs.onopen = () => {
        isBackendConnected = true;
        if (wsStatusText) wsStatusText.textContent = 'WS SYNCED';
      };
      backendWs.onclose = () => {
        isBackendConnected = false;
        if (wsStatusText) wsStatusText.textContent = 'LOCAL ENGINE';
        setTimeout(initBackendWebSocket, 6000);
      };
    } catch (_) {}
  }

  async function dispatchBackendCommand(commandText) {
    try {
      const res = await fetch('/api/terminal/command', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ command: commandText }),
      });
      if (!res.ok) return false;
      const data = await res.json();
      if (Array.isArray(data.output)) {
        const variant = data.status === 'ALERT' ? 'alert' : data.status === 'INFO' ? 'info' : 'exec';
        data.output.forEach((line) => appendTerminalEntry(data.status || 'API', line.replace(/^>\s*/, ''), variant));
      }
      return true;
    } catch (_) {
      return false;
    }
  }

  // --- Command HUD Gesture Mapping ---
  const GESTURE_META = {
    'pinch': { badge: 'PINCH / SELECT', command: 'GESTURE 2 (SIGNUP)', variant: 'gesture' },
    'thumbs-up': { badge: 'THUMBS UP / EXEC', command: 'COMMAND CONFIRMED [EXEC]', variant: 'exec' },
    'palm': { badge: 'OPEN PALM / MENU', command: 'OPEN MAIN_MENU.SH', variant: 'info' },
    'fist': { badge: 'FIST / ABORT', command: 'SESSION_TERMINATED', variant: 'alert' },
    'swipe-left': { badge: 'SWIPE LEFT / PREV', command: 'GESTURE 1 (LOGIN)', variant: 'gesture' },
    'swipe-right': { badge: 'SWIPE RIGHT / NEXT', command: 'GESTURE 2 (SIGNUP)', variant: 'gesture' },
    'peace': { badge: 'PEACE / OPTION 2', command: 'GESTURE 2 (SIGNUP)', variant: 'gesture' },
    'neutral': { badge: 'HAND TRACKED (IDLE)', command: null, variant: 'info' },
  };

  function setActiveGestureUI(gestureKey, customCommand = null, shouldDispatch = true) {
    if (!gestureKey || gestureKey === 'none') return;

    Object.keys(gestureCells).forEach((key) => {
      gestureCells[key]?.classList.toggle('active', key === gestureKey);
    });

    if (studioMode === 'draw' && !customCommand) {
      lastGesture = gestureKey;
      return;
    }

    const meta = GESTURE_META[gestureKey] || {
      badge: gestureKey.toUpperCase(),
      command: customCommand,
      variant: 'gesture',
    };

    if (hudGestureBadge && studioMode === 'command') hudGestureBadge.textContent = meta.badge;
    const cmd = customCommand || meta.command;
    if (selectedCommandDisplay && cmd) selectedCommandDisplay.textContent = cmd;

    const now = performance.now();
    if (shouldDispatch && cmd && now - lastCommandDispatchAt > 380) {
      lastCommandDispatchAt = now;
      appendTerminalEntry('VEC', `${meta.badge} -> ${cmd}`, meta.variant);
      dispatchBackendCommand(cmd);
      playCyberChirp(gestureKey === 'thumbs-up' ? 'confirm' : gestureKey === 'fist' ? 'alert' : 'select');
    }
    lastGesture = gestureKey;
  }

  Object.keys(gestureCells).forEach((key) => {
    gestureCells[key]?.addEventListener('click', () => {
      if (studioMode === 'draw') {
        if (key === 'thumbs-up') finalizeAndRecognizeDrawing('gesture-trigger');
        else if (key === 'palm') clearAirCanvas();
        else if (key === 'fist') endPenStroke();
        else setActiveGestureUI(key, GESTURE_META[key]?.command, true);
      } else {
        manualPoseTarget = key;
        setActiveGestureUI(key, null, true);
      }
    });
  });

  // --- FPS Counter ---
  function tickFps() {
    frameCounter += 1;
    const now = performance.now();
    if (now - lastFpsSample >= 600) {
      const fps = Math.min(60, Math.round((frameCounter * 1000) / (now - lastFpsSample)));
      if (fpsCounter) fpsCounter.textContent = `${fps} FPS`;
      frameCounter = 0;
      lastFpsSample = now;
    }
  }

  // --- Live Webcam MediaPipe Callback ---
  function onResults(results) {
    if (!canvasCtx) return;
    tickFps();
    renderMiniVaultPreviews();

    const w = viewWidth;
    const h = viewHeight;
    const nowMs = performance.now();
    canvasCtx.clearRect(0, 0, w, h);

    const srcW = (results.image && results.image.width) || 640;
    const srcH = (results.image && results.image.height) || 480;
    const aspectRatio = srcW / srcH;

    const scale = Math.max(w / srcW, h / srcH);
    const drawW = srcW * scale;
    const drawH = srcH * scale;
    const offsetX = (w - drawW) * 0.5;
    const offsetY = (h - drawH) * 0.5;
    const projection = { offsetX, offsetY, drawW, drawH };

    if (results.image && isWebcamActive) {
      canvasCtx.save();
      canvasCtx.translate(offsetX + drawW, offsetY);
      canvasCtx.scale(-1, 1);
      canvasCtx.drawImage(results.image, 0, 0, drawW, drawH);
      canvasCtx.restore();

      canvasCtx.fillStyle = 'rgba(5, 9, 18, 0.44)';
      canvasCtx.fillRect(0, 0, w, h);
    }

    let isPenActive = false;

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
      const rawLandmarks = results.multiHandLandmarks[0];
      const rawLabel = (results.multiHandedness && results.multiHandedness[0]?.label) || 'Left';
      const mirroredHandedness = rawLabel === 'Left' ? 'RIGHT' : 'LEFT';

      const mirroredRaw = rawLandmarks.map((pt) => ({
        x: 1 - pt.x,
        y: pt.y,
        z: pt.z || 0,
      }));

      const { smoothed, dt } = smoothLandmarks(mirroredRaw, nowMs);
      const biometrics = evaluateHandBiometrics(smoothed, aspectRatio, dt, nowMs, false);

      if (studioMode === 'draw' && !isPointerDrawing) {
        if (biometrics.isIndexPenPose) {
          fingerPenFrames += 1;
          if (fingerPenFrames >= 3) {
            isPenActive = true;
            // Map index fingertip through cover-fit projection into normalized [0..1] viewport space
            const tipCanvasX = (offsetX + smoothed[8].x * drawW) / w;
            const tipCanvasY = (offsetY + smoothed[8].y * drawH) / h;
            if (!currentStroke) beginPenStroke(tipCanvasX, tipCanvasY);
            else appendPenPoint(tipCanvasX, tipCanvasY);
            if (hudGestureBadge) hudGestureBadge.textContent = 'DRAWING STROKE...';
          }
        } else {
          fingerPenFrames = 0;
          if (currentStroke) endPenStroke();

          if (biometrics.newlyConfirmed) {
            if (biometrics.gesture === 'thumbs-up' && drawnStrokes.length > 0) {
              finalizeAndRecognizeDrawing('finger-air-canvas');
            } else if (biometrics.gesture === 'palm' && !currentStroke && drawnStrokes.length === 0 && snappedHologram) {
              clearAirCanvas();
            }
          }
        }
      } else if (studioMode === 'command') {
        setActiveGestureUI(biometrics.gesture, null, biometrics.newlyConfirmed);
      }

      renderCyberpunkHand(smoothed, projection, isPenActive, 0.92);

      if (backendWs && backendWs.readyState === WebSocket.OPEN && nowMs - lastSendTime > 100) {
        lastSendTime = nowMs;
        backendWs.send(JSON.stringify({ landmarks: smoothed, handedness: mirroredHandedness, aspect_ratio: aspectRatio }));
      }

      updateTelemetry(biometrics, isPenActive ? 'AIR PEN DOWN' : biometrics.gesture.toUpperCase(), mirroredHandedness);
    } else if (isWebcamActive) {
      if (currentStroke && !isPointerDrawing) endPenStroke();
      resetRecognizerState();
      if (hudHandState) hudHandState.textContent = 'SCANNING...';
    }

    renderAirCanvasLayer(w, h, nowMs);
  }

  // --- Build Simulated 21-Landmark Hand Guided by Target Tip Position ---
  function buildGuidedHandPose(tipX, tipY, penDown, t) {
    const lm = new Array(21);
    const idxVecX = -0.03;
    const idxVecY = -0.21;
    const cx = penDown ? tipX - idxVecX + 0.04 : 0.72 + Math.sin(t * 0.7) * 0.02;
    const cy = penDown ? tipY - idxVecY - 0.03 : 0.62 + Math.cos(t * 0.9) * 0.02;

    const wrist = { x: cx + 0.03, y: cy + 0.23, z: 0 };
    lm[0] = wrist;
    lm[1] = { x: wrist.x - 0.05, y: wrist.y - 0.05, z: 0 };
    lm[5] = { x: cx - 0.04, y: cy + 0.03, z: 0 };
    lm[9] = { x: cx, y: cy + 0.025, z: 0 };
    lm[13] = { x: cx + 0.04, y: cy + 0.04, z: 0 };
    lm[17] = { x: cx + 0.075, y: cy + 0.07, z: 0 };

    const fold = (mcp) => [
      { x: mcp.x, y: mcp.y - 0.02, z: 0 },
      { x: mcp.x, y: mcp.y + 0.022, z: 0 },
      { x: mcp.x, y: mcp.y + 0.038, z: 0 },
    ];

    [lm[2], lm[3], lm[4]] = [
      { x: lm[1].x - 0.01, y: lm[1].y - 0.03, z: 0 },
      { x: cx - 0.015, y: cy + 0.03, z: 0 },
      { x: cx + 0.01, y: cy + 0.035, z: 0 },
    ];

    if (penDown) {
      const dx = tipX - lm[5].x;
      const dy = tipY - lm[5].y;
      [lm[6], lm[7], lm[8]] = [
        { x: lm[5].x + dx * 0.36, y: lm[5].y + dy * 0.36, z: 0 },
        { x: lm[5].x + dx * 0.70, y: lm[5].y + dy * 0.70, z: 0 },
        { x: tipX, y: tipY, z: 0 },
      ];
    } else {
      [lm[6], lm[7], lm[8]] = fold(lm[5]);
    }

    [lm[10], lm[11], lm[12]] = fold(lm[9]);
    [lm[14], lm[15], lm[16]] = fold(lm[13]);
    [lm[18], lm[19], lm[20]] = fold(lm[17]);

    return lm;
  }

  // --- Simulation Animation Loop (When Webcam is Off) ---
  function runDemoSimulation() {
    if (isWebcamActive || !canvasCtx) return;

    tickFps();
    renderMiniVaultPreviews();
    demoTime += 0.03;

    const w = viewWidth;
    const h = viewHeight;
    const nowMs = performance.now();
    canvasCtx.clearRect(0, 0, w, h);

    let simPenDown = false;
    let targetTipX = 0.70;
    let targetTipY = 0.44;

    // Step AI Finger Auto-Sketcher if active
    if (aiSketchState) {
      const stList = aiSketchState.strokes;
      if (aiSketchState.liftPauseFrames > 0) {
        aiSketchState.liftPauseFrames -= 1;
        simPenDown = false;
        const nextSt = stList[aiSketchState.strokeIdx];
        if (nextSt && nextSt[0]) {
          targetTipX = nextSt[0].x;
          targetTipY = nextSt[0].y;
        }
      } else if (aiSketchState.strokeIdx < stList.length) {
        const st = stList[aiSketchState.strokeIdx];
        const pt = st[aiSketchState.ptIdx];
        targetTipX = pt.x;
        targetTipY = pt.y;
        simPenDown = true;

        if (aiSketchState.ptIdx === 0) beginPenStroke(pt.x, pt.y);
        else appendPenPoint(pt.x, pt.y);

        aiSketchState.ptIdx += 1;
        if (aiSketchState.ptIdx >= st.length) {
          endPenStroke();
          aiSketchState.strokeIdx += 1;
          aiSketchState.ptIdx = 0;
          aiSketchState.liftPauseFrames = 10;
        }
      } else {
        aiSketchState = null;
        finalizeAndRecognizeDrawing('ai-finger-demo');
      }
    } else if (isPointerDrawing && pointerCursor) {
      targetTipX = pointerCursor.x;
      targetTipY = pointerCursor.y;
      simPenDown = true;
    }

    const targetLandmarks = buildGuidedHandPose(targetTipX, targetTipY, simPenDown, demoTime);
    if (!currentSimLandmarks) {
      currentSimLandmarks = targetLandmarks.map((pt) => ({ ...pt }));
    } else {
      const lerp = simPenDown ? 0.55 : 0.16;
      for (let i = 0; i < 21; i++) {
        currentSimLandmarks[i].x += (targetLandmarks[i].x - currentSimLandmarks[i].x) * lerp;
        currentSimLandmarks[i].y += (targetLandmarks[i].y - currentSimLandmarks[i].y) * lerp;
        currentSimLandmarks[i].z = 0;
      }
    }

    const projection = { offsetX: 0, offsetY: 0, drawW: w, drawH: h };
    // Make idle hand subtly translucent once a 3D hologram is showcased on center stage
    const handOpacity = snappedHologram && !aiSketchState && !isPointerDrawing ? 0.42 : 0.92;
    renderCyberpunkHand(currentSimLandmarks, projection, simPenDown, handOpacity);
    renderAirCanvasLayer(w, h, nowMs);

    const biometrics = evaluateHandBiometrics(currentSimLandmarks, w / Math.max(h, 1), 0.016, nowMs, true);
    biometrics.velocityMm = simPenDown ? 92 + Math.sin(demoTime * 4) * 22 : 24 + Math.abs(Math.sin(demoTime)) * 14;
    updateTelemetry(biometrics, simPenDown ? 'AIR PEN DOWN' : 'STANDBY', 'RIGHT');

    requestAnimationFrame(runDemoSimulation);
  }

  // --- MediaPipe & Webcam Toggle ---
  function initMediaPipe() {
    if (window.Hands && !handsDetector) {
      handsDetector = new window.Hands({
        locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
      });
      handsDetector.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.65,
        minTrackingConfidence: 0.65,
      });
      handsDetector.onResults(onResults);
    }
  }

  async function toggleWebcam() {
    if (isWebcamActive) {
      if (cameraInstance) {
        await cameraInstance.stop();
        cameraInstance = null;
      }
      isWebcamActive = false;
      resetRecognizerState();
      toggleCamBtn?.classList.remove('is-live');
      liveDot?.classList.remove('pulse');
      if (camBtnText) camBtnText.textContent = 'ENABLE WEBCAM';
      if (feedModeTag) {
        feedModeTag.textContent = 'SIMULATION';
        feedModeTag.classList.remove('live');
      }
      if (sysStatus) sysStatus.textContent = 'SIMULATION';
      appendTerminalEntry('CAM', 'Webcam stopped. Pointer & AI Finger Simulator active.', 'info');
      runDemoSimulation();
      return;
    }

    try {
      initMediaPipe();
      if (!window.Camera || !videoElement || !handsDetector) {
        throw new Error('MediaPipe Camera utility unavailable');
      }
      aiSketchState = null;
      resetRecognizerState();
      cameraInstance = new window.Camera(videoElement, {
        onFrame: async () => {
          if (isWebcamActive && handsDetector) {
            await handsDetector.send({ image: videoElement });
          }
        },
        width: 640,
        height: 480,
      });
      await cameraInstance.start();
      isWebcamActive = true;
      toggleCamBtn?.classList.add('is-live');
      liveDot?.classList.add('pulse');
      if (camBtnText) camBtnText.textContent = 'LIVE WEBCAM';
      if (feedModeTag) {
        feedModeTag.textContent = 'LIVE FEED';
        feedModeTag.classList.add('live');
      }
      if (sysStatus) sysStatus.textContent = isBackendConnected ? 'ACTIVE (SYNC)' : 'ACTIVE';
      appendTerminalEntry('CAM', 'Live webcam engaged! Point your index finger to draw a 3D Cube in mid-air.', 'exec');
      playCyberChirp('confirm');
    } catch (_) {
      isWebcamActive = false;
      appendTerminalEntry(
        'ALERT',
        'Camera unavailable in this context. Draw directly on the canvas with your mouse/trackpad or use AI Finger Sketch!',
        'alert'
      );
      playCyberChirp('alert');
      runDemoSimulation();
    }
  }

  toggleCamBtn?.addEventListener('click', toggleWebcam);

  // --- Studio Mode Switcher (AIR DRAW vs CMD HUD) ---
  function setStudioMode(mode) {
    studioMode = mode;
    const isDraw = mode === 'draw';
    modeDrawBtn?.classList.toggle('active', isDraw);
    modeDrawBtn?.setAttribute('aria-pressed', String(isDraw));
    modeCmdBtn?.classList.toggle('active', !isDraw);
    modeCmdBtn?.setAttribute('aria-pressed', String(!isDraw));
    if (airDrawDock) airDrawDock.hidden = !isDraw;
    if (gestureModeEl) gestureModeEl.textContent = isDraw ? 'AIR DRAW' : 'CMD HUD';
    appendTerminalEntry('MODE', `Switched to ${isDraw ? 'AIR DRAW 3D SHAPE STUDIO' : 'COMMAND HUD'} mode.`, 'info');
    playCyberChirp('select');
  }

  modeDrawBtn?.addEventListener('click', () => setStudioMode('draw'));
  modeCmdBtn?.addEventListener('click', () => setStudioMode('command'));

  // --- Ink Palette & Air Toolbar Controls ---
  inkSwatches.forEach((sw) => {
    sw.addEventListener('click', () => {
      inkSwatches.forEach((b) => b.classList.remove('active'));
      sw.classList.add('active');
      inkColor = sw.dataset.ink || '#00f0ff';
      if (snappedHologram) snappedHologram.color = inkColor;
      playCyberChirp('select');
    });
  });

  auto3dBtn?.addEventListener('click', () => {
    auto3dExtrude = !auto3dExtrude;
    auto3dBtn.classList.toggle('active', auto3dExtrude);
    auto3dBtn.setAttribute('aria-pressed', String(auto3dExtrude));
    appendTerminalEntry(
      '3D',
      `Auto-3D Extrude ${auto3dExtrude ? 'ENABLED (Squares -> 3D Cubes, Triangles -> Pyramids, Circles -> Spheres)' : 'OFF'}.`,
      'info'
    );
    playCyberChirp('select');
  });

  recognizeNowBtn?.addEventListener('click', () => {
    finalizeAndRecognizeDrawing(isWebcamActive ? 'finger-air-canvas' : 'pointer-canvas');
  });

  extrudeCubeBtn?.addEventListener('click', () => {
    if (drawnStrokes.length > 0 || snappedHologram) {
      finalizeAndRecognizeDrawing(isWebcamActive ? 'finger-air-canvas' : 'pointer-canvas', 'cube');
    } else {
      startAiSketch('cube');
    }
  });

  undoStrokeBtn?.addEventListener('click', () => {
    if (drawnStrokes.length > 0) {
      drawnStrokes.pop();
      lastPenUpAt = drawnStrokes.length ? performance.now() : 0;
      updateStrokeHud(drawnStrokes.length ? 'UNDO STROKE' : 'READY TO DRAW', false);
      playCyberChirp('select');
    } else if (snappedHologram) {
      clearAirCanvas();
    }
  });

  clearCanvasBtn?.addEventListener('click', () => clearAirCanvas(false));

  // --- Sensitivity, Theme, Audio & Layer Controls ---
  sensitivityBtn?.addEventListener('click', () => {
    presetIndex = (presetIndex + 1) % SENSITIVITY_PRESETS.length;
    if (sensitivityLabel) sensitivityLabel.textContent = SENSITIVITY_PRESETS[presetIndex].label;
    playCyberChirp('select');
  });

  function applyTheme(themeName) {
    rootHtml.setAttribute('data-theme', themeName);
    try {
      localStorage.setItem('visionai_theme', themeName);
    } catch (_) {}
    themeSwatches.forEach((btn) => {
      const isMatch = btn.dataset.themeTarget === themeName;
      btn.classList.toggle('active', isMatch);
      btn.setAttribute('aria-pressed', String(isMatch));
    });
    syncThemeColors();
    playCyberChirp('select');
  }

  try {
    const savedTheme = localStorage.getItem('visionai_theme');
    if (savedTheme && ['cyan', 'emerald', 'amber', 'violet'].includes(savedTheme)) {
      rootHtml.setAttribute('data-theme', savedTheme);
      themeSwatches.forEach((btn) => {
        const isMatch = btn.dataset.themeTarget === savedTheme;
        btn.classList.toggle('active', isMatch);
        btn.setAttribute('aria-pressed', String(isMatch));
      });
      syncThemeColors();
    }
  } catch (_) {}

  themeSwatches.forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.dataset.themeTarget) applyTheme(btn.dataset.themeTarget);
    });
  });

  audioToggleBtn?.addEventListener('click', () => {
    isAudioEnabled = !isAudioEnabled;
    audioToggleBtn.setAttribute('aria-pressed', String(isAudioEnabled));
    if (isAudioEnabled) playCyberChirp('select');
  });

  toggleMeshBtn?.addEventListener('click', () => {
    showMesh = !showMesh;
    toggleMeshBtn.classList.toggle('active', showMesh);
    toggleMeshBtn.setAttribute('aria-pressed', String(showMesh));
  });

  toggleLabelsBtn?.addEventListener('click', () => {
    showLabels = !showLabels;
    toggleLabelsBtn.classList.toggle('active', showLabels);
    toggleLabelsBtn.setAttribute('aria-pressed', String(showLabels));
  });

  // --- Interactive CLI ---
  async function executeCliCommand(rawInput) {
    const trimmed = rawInput.trim();
    if (!trimmed) return;
    appendTerminalEntry('CMD', trimmed, 'gesture');
    const lower = trimmed.toLowerCase();

    if (lower === 'clear' || lower === 'cls') {
      if (terminalLog) terminalLog.innerHTML = '';
      totalLogEvents = 0;
      clearAirCanvas(true);
      appendTerminalEntry('SYS', 'Terminal & Air-Canvas cleared.', 'sys');
      return;
    }
    if (lower === 'dashboard' || lower === 'vault') {
      window.location.href = 'dashboard.html';
      return;
    }
    if (lower.startsWith('sketch ')) {
      const target = lower.split(/\s+/)[1];
      if (['cube', 'pyramid', 'sphere', 'star'].includes(target)) {
        startAiSketch(target);
      } else {
        appendTerminalEntry('INFO', 'Try: sketch cube | sketch pyramid | sketch sphere | sketch star', 'info');
      }
      return;
    }
    if (lower === 'help') {
      appendTerminalEntry(
        'HELP',
        'Commands: sketch <cube|pyramid|sphere|star> | dashboard | status | theme <cyan|emerald|amber|violet> | clear',
        'info'
      );
      return;
    }
    if (lower === 'status') {
      const count = ShapesAPI ? ShapesAPI.readLocalVault().length : 0;
      appendTerminalEntry(
        'STAT',
        `Studio=${studioMode.toUpperCase()} | SavedShapes=${count} | Cam=${isWebcamActive ? 'LIVE' : 'SIM'}`,
        'exec'
      );
      return;
    }
    if (lower.startsWith('theme ')) {
      const t = lower.split(/\s+/)[1];
      if (['cyan', 'emerald', 'amber', 'violet'].includes(t)) applyTheme(t);
      return;
    }

    const handled = await dispatchBackendCommand(trimmed);
    if (!handled) appendTerminalEntry('EXEC', `${trimmed.toUpperCase()} — Dispatched.`, 'exec');
  }

  terminalForm?.addEventListener('submit', (e) => {
    e.preventDefault();
    if (!terminalInput) return;
    const val = terminalInput.value;
    terminalInput.value = '';
    executeCliCommand(val);
  });

  clearTerminalBtn?.addEventListener('click', () => executeCliCommand('clear'));

  // --- Native <dialog> Guide & Light-Dismiss Fallback ---
  if (guideBtn && guideModal) {
    guideBtn.addEventListener('click', () => {
      guideModal.showModal();
      playCyberChirp('select');
    });
    guideModal.addEventListener('close', () => {
      guideModal.returnValue = '';
    });
    if (!('closedBy' in HTMLDialogElement.prototype)) {
      guideModal.addEventListener('click', (event) => {
        if (event.target !== guideModal) return;
        const rect = guideModal.getBoundingClientRect();
        const inside =
          rect.top <= event.clientY &&
          event.clientY <= rect.top + rect.height &&
          rect.left <= event.clientX &&
          event.clientX <= rect.left + rect.width;
        if (!inside) guideModal.close();
      });
    }
  }

  // --- Keyboard Shortcuts ---
  window.addEventListener('keydown', (e) => {
    const activeTag = document.activeElement?.tagName;
    if (activeTag === 'INPUT' || activeTag === 'TEXTAREA' || guideModal?.open) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    if (studioMode === 'draw') {
      if (e.key === 'Enter' && activeTag !== 'BUTTON') {
        finalizeAndRecognizeDrawing('keyboard-snap');
      } else if (e.key === 'c' || e.key === 'C') {
        extrudeCubeBtn?.click();
      } else if (e.key === 'Backspace' || e.key === 'Delete') {
        clearAirCanvas(false);
      } else if (e.key === 'z' || e.key === 'Z') {
        undoStrokeBtn?.click();
      }
      return;
    }

    if (e.key === '1') setActiveGestureUI('swipe-left', 'GESTURE 1 (LOGIN)', true);
    else if (e.key === '2') setActiveGestureUI('pinch', 'GESTURE 2 (SIGNUP)', true);
    else if (e.key === 'Enter' && activeTag !== 'BUTTON') setActiveGestureUI('thumbs-up', 'COMMAND CONFIRMED [EXEC]', true);
    else if (e.key === 'Escape') setActiveGestureUI('fist', 'SESSION_TERMINATED', true);
  });

  // --- Boot ---
  initMediaPipe();
  initBackendWebSocket();
  runDemoSimulation();
})();
