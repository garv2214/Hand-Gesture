/**
 * hand.ai // AIR-CANVAS — 3-Column High-Density Studio Client
 * - Streams 21-point 3D landmarks (MediaPipe Hands or Simulated Hand/Mouse) over /ws/telemetry
 * - Renders smooth quadratic Bézier neon strokes on High-DPI HTML5 Canvas
 * - Displays dynamic LM_08 cursor affordances (DRAW / HOVER / ERASE / IDLE)
 * - Powers 3 workspace modes (Air-Canvas Studio, Gesture HUD, 21-Point Landmark Debugger)
 */

(function () {
  'use strict';

  if (window.lucide) window.lucide.createIcons();

  // =========================================================================
  // 1. TACTILE CLICK SOUND ENGINE (Web Audio API — VisualSearch/PixelTrace Parity)
  // =========================================================================
  class ClickSoundEngine {
    constructor() {
      this.ctx = null;
      this.enabled = localStorage.getItem('ha_sound') !== 'off';
    }

    _ensureContext() {
      if (!this.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) this.ctx = new AudioCtx();
      }
      if (this.ctx && this.ctx.state === 'suspended') {
        this.ctx.resume().catch(() => {});
      }
    }

    play(variant = 'soft') {
      if (!this.enabled) return;
      this._ensureContext();
      if (!this.ctx) return;

      const now = this.ctx.currentTime;

      if (variant === 'confirm' || variant === 'clear') {
        const notes = variant === 'confirm' ? [660, 990] : [520, 320];
        notes.forEach((freq, idx) => {
          const osc = this.ctx.createOscillator();
          const gain = this.ctx.createGain();
          osc.type = 'sine';
          const t0 = now + idx * 0.055;
          osc.frequency.setValueAtTime(freq, t0);
          gain.gain.setValueAtTime(0.05, t0);
          gain.gain.exponentialRampToValueAtTime(0.0008, t0 + 0.09);
          osc.connect(gain);
          gain.connect(this.ctx.destination);
          osc.start(t0);
          osc.stop(t0 + 0.095);
        });
        return;
      }

      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      const filter = this.ctx.createBiquadFilter();

      filter.type = 'bandpass';
      filter.Q.setValueAtTime(1.8, now);

      if (variant === 'primary') {
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(760, now);
        osc.frequency.exponentialRampToValueAtTime(240, now + 0.038);
        filter.frequency.setValueAtTime(1400, now);
        gain.gain.setValueAtTime(0.085, now);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.044);
      } else if (variant === 'toggle') {
        osc.type = 'sine';
        osc.frequency.setValueAtTime(920, now);
        osc.frequency.exponentialRampToValueAtTime(420, now + 0.032);
        filter.frequency.setValueAtTime(1700, now);
        gain.gain.setValueAtTime(0.068, now);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.036);
      } else {
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(800, now);
        osc.frequency.exponentialRampToValueAtTime(250, now + 0.025);
        filter.frequency.setValueAtTime(1450, now);
        gain.gain.setValueAtTime(0.058, now);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.029);
      }

      osc.connect(filter);
      filter.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(now);
      osc.stop(now + 0.05);
    }

    setEnabled(val) {
      this.enabled = Boolean(val);
      localStorage.setItem('ha_sound', this.enabled ? 'on' : 'off');
    }
  }

  const clickAudio = new ClickSoundEngine();

  document.addEventListener('pointerdown', (e) => {
    const target = e.target.closest(
      'button, a, select, input[type="range"], .color-swatch, .mode-tab, .sim-pose-btn, .tb-btn, .copy-json-btn, .icon-toggle'
    );
    if (!target) return;
    const variant =
      target.dataset.clickSound ||
      (target.classList.contains('primary') || target.classList.contains('webcam-btn') ? 'primary' : 'soft');
    clickAudio.play(variant);
  });

  // =========================================================================
  // 2. FULL-VIEWPORT HAND.AI OPENING SEQUENCE CONTROLLER
  // =========================================================================
  const htmlEl = document.documentElement;
  const bodyEl = document.body;
  const introEl = document.getElementById('handaiIntro');
  const brandReplayBtn = document.getElementById('brandReplayBtn');
  const soundToggleBtn = document.getElementById('soundToggleBtn');
  const themeToggleBtn = document.getElementById('themeToggleBtn');

  let introFadeTimer = null;
  let introDoneTimer = null;
  let introActive = false;

  function clearIntroTimers() {
    if (introFadeTimer) {
      window.clearTimeout(introFadeTimer);
      introFadeTimer = null;
    }
    if (introDoneTimer) {
      window.clearTimeout(introDoneTimer);
      introDoneTimer = null;
    }
  }

  function finishIntroImmediate() {
    clearIntroTimers();
    introActive = false;
    if (introEl) {
      introEl.classList.remove('is-playing', 'is-exiting');
      introEl.classList.add('is-hidden');
    }
    bodyEl.classList.remove('is-intro-active');
    bodyEl.classList.add('is-workspace-ready');
  }

  function dismissIntro(fast = false) {
    if (!introEl || !introActive) return;
    clearIntroTimers();
    introActive = false;
    clickAudio.play('soft');
    introEl.classList.add('is-exiting');
    introDoneTimer = window.setTimeout(() => {
      introEl.classList.remove('is-playing', 'is-exiting');
      introEl.classList.add('is-hidden');
      bodyEl.classList.remove('is-intro-active');
      bodyEl.classList.add('is-workspace-ready');
    }, fast ? 240 : 520);
  }

  function playIntroSequence() {
    if (!introEl) {
      bodyEl.classList.remove('is-intro-active');
      bodyEl.classList.add('is-workspace-ready');
      return;
    }

    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      finishIntroImmediate();
      return;
    }

    clearIntroTimers();
    introActive = true;
    bodyEl.classList.add('is-intro-active');
    bodyEl.classList.remove('is-workspace-ready');

    introEl.classList.remove('is-hidden', 'is-exiting', 'is-playing');
    void introEl.offsetWidth;
    introEl.classList.add('is-playing');

    introFadeTimer = window.setTimeout(() => {
      if (introActive) introEl.classList.add('is-exiting');
    }, 1950);

    introDoneTimer = window.setTimeout(() => {
      introActive = false;
      introEl.classList.remove('is-playing', 'is-exiting');
      introEl.classList.add('is-hidden');
      bodyEl.classList.remove('is-intro-active');
      bodyEl.classList.add('is-workspace-ready');
    }, 2500);
  }

  if (introEl) introEl.addEventListener('click', () => dismissIntro(true));
  if (brandReplayBtn) brandReplayBtn.addEventListener('click', () => playIntroSequence());

  // Sound & Theme Toggle Wiring
  function syncSoundButton() {
    if (!soundToggleBtn) return;
    soundToggleBtn.classList.toggle('is-muted', !clickAudio.enabled);
    soundToggleBtn.setAttribute('aria-pressed', String(clickAudio.enabled));
    soundToggleBtn.title = clickAudio.enabled ? 'Mute click sounds' : 'Enable click sounds';
  }
  syncSoundButton();

  soundToggleBtn?.addEventListener('click', () => {
    const next = !clickAudio.enabled;
    clickAudio.setEnabled(next);
    syncSoundButton();
    if (next) clickAudio.play('toggle');
  });

  function applyTheme(theme) {
    const t = theme === 'light' ? 'light' : 'dark';
    htmlEl.setAttribute('data-theme', t);
    localStorage.setItem('ha_theme', t);
    themeToggleBtn?.setAttribute('aria-pressed', String(t === 'dark'));
  }
  applyTheme(localStorage.getItem('ha_theme') || 'dark');

  themeToggleBtn?.addEventListener('click', () => {
    const current = htmlEl.getAttribute('data-theme') || 'dark';
    applyTheme(current === 'dark' ? 'light' : 'dark');
  });

  // --- Constants ---
  const LANDMARK_LABELS = [
    'WRIST',
    'THUMB_CMC', 'THUMB_MCP', 'THUMB_IP', 'THUMB_TIP',
    'INDEX_MCP', 'INDEX_PIP', 'INDEX_DIP', 'INDEX_TIP',
    'MIDDLE_MCP', 'MIDDLE_PIP', 'MIDDLE_DIP', 'MIDDLE_TIP',
    'RING_MCP', 'RING_PIP', 'RING_DIP', 'RING_TIP',
    'PINKY_MCP', 'PINKY_PIP', 'PINKY_DIP', 'PINKY_TIP',
  ];

  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  const CORE_GESTURES = ['INDEX_POINT', 'VICTORY', 'PINCH', 'OPEN_PALM', 'FIST', 'THUMBS_UP'];
  const BG_MODES = [
    { key: 'dark-grid', label: 'Obsidian Grid', cls: 'bg-dark-grid' },
    { key: 'whiteboard', label: 'Whiteboard', cls: 'bg-whiteboard' },
    { key: 'webcam', label: 'AR Webcam', cls: 'bg-webcam' },
  ];

  // --- DOM Elements ---
  const wsConnBadge = document.getElementById('wsConnBadge');
  const wsConnText = document.getElementById('wsConnText');
  const headerFps = document.getElementById('headerFps');
  const headerLatency = document.getElementById('headerLatency');
  const headerHandedness = document.getElementById('headerHandedness');

  const modeTabs = document.querySelectorAll('.mode-tab');
  const simModeBtn = document.getElementById('simModeBtn');
  const webcamToggleBtn = document.getElementById('webcamToggleBtn');
  const webcamBtnText = document.getElementById('webcamBtnText');

  // Left Sidebar
  const activeGestureBadge = document.getElementById('activeGestureBadge');
  const stateNodes = document.querySelectorAll('.state-node');
  const debouncePctText = document.getElementById('debouncePctText');
  const debounceFill = document.getElementById('debounceFill');
  const palmHoldPctText = document.getElementById('palmHoldPctText');
  const palmHoldFill = document.getElementById('palmHoldFill');
  const topConfBadge = document.getElementById('topConfBadge');
  const bindingSelects = document.querySelectorAll('.binding-select');
  const marginSlider = document.getElementById('marginSlider');
  const marginValText = document.getElementById('marginValText');
  const cutoffSlider = document.getElementById('cutoffSlider');
  const cutoffValText = document.getElementById('cutoffValText');

  // Center Viewport
  const viewportFrame = document.getElementById('viewportFrame');
  const webcamVideo = document.getElementById('webcamVideo');
  const bgCanvas = document.getElementById('bgCanvas');
  const bgCtx = bgCanvas.getContext('2d');
  const inkCanvas = document.getElementById('inkCanvas');
  const inkCtx = inkCanvas.getContext('2d');
  const hudCanvas = document.getElementById('hudCanvas');
  const hudCtx = hudCanvas.getContext('2d');
  const eventToast = document.getElementById('eventToast');
  const vpStateDot = document.getElementById('vpStateDot');
  const vpModeLabel = document.getElementById('vpModeLabel');
  const vpCursorReadout = document.getElementById('vpCursorReadout');

  // Simulated Hand Helper
  const simHelperBar = document.getElementById('simHelperBar');
  const autoTourBtn = document.getElementById('autoTourBtn');
  const simPoseBtns = document.querySelectorAll('[data-sim-gesture]');

  // Floating Toolbar
  const colorSwatches = document.querySelectorAll('.color-swatch');
  const brushSizeSlider = document.getElementById('brushSizeSlider');
  const brushSizeText = document.getElementById('brushSizeText');
  const undoBtn = document.getElementById('undoBtn');
  const clearBtn = document.getElementById('clearBtn');
  const recognizeBtn = document.getElementById('recognizeBtn');
  const snapVectorBtn = document.getElementById('snapVectorBtn');
  const bgModeBtn = document.getElementById('bgModeBtn');
  const bgModeLabel = document.getElementById('bgModeLabel');
  const exportPngBtn = document.getElementById('exportPngBtn');

  // Drawing Recognition HUD & Sidebar Panel
  const vpRecogChip = document.getElementById('vpRecogChip');
  const vpRecogCat = document.getElementById('vpRecogCat');
  const vpRecogLabel = document.getElementById('vpRecogLabel');
  const vpRecogConf = document.getElementById('vpRecogConf');
  const recogCatBadge = document.getElementById('recogCatBadge');
  const recogModePills = document.querySelectorAll('.recog-mode-pill');
  const recogResultBox = document.getElementById('recogResultBox');
  const recogMainLabel = document.getElementById('recogMainLabel');
  const recogMainConf = document.getElementById('recogMainConf');
  const recogSubMeta = document.getElementById('recogSubMeta');
  const recogAltsList = document.getElementById('recogAltsList');
  const recogSnapBtn = document.getElementById('recogSnapBtn');
  const autoSnapToggleBtn = document.getElementById('autoSnapToggleBtn');
  const autoSnapLabel = document.getElementById('autoSnapLabel');
  const copyHistoryBtn = document.getElementById('copyHistoryBtn');
  const recogHistoryWrap = document.getElementById('recogHistoryWrap');
  const recogHistoryList = document.getElementById('recogHistoryList');
  const clearHistoryBtn = document.getElementById('clearHistoryBtn');

  // Right Sidebar
  const sparklineCanvas = document.getElementById('sparklineCanvas');
  const sparkCtx = sparklineCanvas.getContext('2d');
  const sparkFpsBadge = document.getElementById('sparkFpsBadge');
  const sparkFpsVal = document.getElementById('sparkFpsVal');
  const sparkLatVal = document.getElementById('sparkLatVal');
  const statPalmScale = document.getElementById('statPalmScale');
  const statPinchRatio = document.getElementById('statPinchRatio');
  const landmarkList = document.getElementById('landmarkList');
  const copyJsonBtn = document.getElementById('copyJsonBtn');
  const copyJsonText = document.getElementById('copyJsonText');

  // --- Runtime State ---
  let viewMode = 'studio'; // 'studio' | 'hud' | 'debugger'
  let bgModeIdx = 0;       // 0: Dark Grid, 1: Whiteboard, 2: AR Webcam
  let isSimulatedMode = true;
  let isWebcamActive = false;
  let autoTourActive = false;
  let autoTourPhase = 0;

  let brushColor = '#fbbf24';
  let brushSize = 6;
  let touchpadMargin = 0.15;
  let oneEuroMinCutoff = 1.2;
  const activeBindings = {
    INDEX_POINT: 'DRAW',
    VICTORY: 'HOVER',
    PINCH: 'ERASE',
    OPEN_PALM: 'HOVER',
    FIST: 'IDLE',
    THUMBS_UP: 'IDLE',
  };

  // =========================================================================
  // CLIENT-SIDE EDGE FALLBACK ENGINE (Used automatically on Vercel / Static Host)
  // Mirrors backend/vision/smoother.py + classifier.py (One-Euro + N=4 Debounce)
  // =========================================================================
  const edgeEngine = (() => {
    const clamp = (v, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));
    const ramp = (v, e0, e1) => (Math.abs(e1 - e0) < 1e-9 ? (v >= e1 ? 1 : 0) : clamp((v - e0) / (e1 - e0)));
    const alphaFor = (te, cutoff) => {
      const tau = 1 / (2 * Math.PI * Math.max(cutoff, 1e-5));
      return 1 / (1 + tau / Math.max(te, 1e-5));
    };
    const angleDeg = (a, b, c) => {
      const v1x = a.x - b.x, v1y = a.y - b.y, v1z = (a.z - b.z) * 0.5;
      const v2x = c.x - b.x, v2y = c.y - b.y, v2z = (c.z - b.z) * 0.5;
      const n1 = Math.hypot(v1x, v1y, v1z), n2 = Math.hypot(v2x, v2y, v2z);
      if (n1 < 1e-9 || n2 < 1e-9) return 180;
      return (Math.acos(clamp((v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2), -1, 1)) * 180) / Math.PI;
    };

    let fxPrev = null, fdxPrev = 0, fyPrev = null, fdyPrev = 0, ftPrev = null;
    let lastTs = null, emaFps = 35;
    let active = 'NONE', pending = 'NONE', pendingCount = 0;
    let palmHoldStart = null, palmHoldFired = false;

    function smooth2D(x, y, t) {
      if (ftPrev === null || t - ftPrev > 0.4) {
        fxPrev = x; fyPrev = y; fdxPrev = 0; fdyPrev = 0; ftPrev = t;
        return { x, y };
      }
      const te = Math.max(1 / 120, t - ftPrev);
      const ad = alphaFor(te, 1.0);
      const dx = (x - fxPrev) / te;
      const dy = (y - fyPrev) / te;
      fdxPrev = ad * dx + (1 - ad) * fdxPrev;
      fdyPrev = ad * dy + (1 - ad) * fdyPrev;
      const ax = alphaFor(te, oneEuroMinCutoff + 6.0 * Math.abs(fdxPrev));
      const ay = alphaFor(te, oneEuroMinCutoff + 6.0 * Math.abs(fdyPrev));
      fxPrev = ax * x + (1 - ax) * fxPrev;
      fyPrev = ay * y + (1 - ay) * fyPrev;
      ftPrev = t;
      return { x: fxPrev, y: fyPrev };
    }

    function buildSimLandmarks(gesture, cx, cy, aspect) {
      const scale = 0.20;
      const baseX = cx * aspect + 0.34 * scale;
      const baseY = cy + 1.85 * scale;
      const mcp = { 5: [-0.32, -0.95], 9: [0, -1.0], 13: [0.28, -0.95], 17: [0.52, -0.82] };
      const pts = { 0: [0, 0], ...mcp };
      const ext = (m, dir, len = 0.95) => {
        const [bx, by] = mcp[m];
        const n = Math.hypot(dir[0], dir[1]);
        const dx = dir[0] / n, dy = dir[1] / n;
        [0.42, 0.72, 1.0].forEach((f, k) => { pts[m + k + 1] = [bx + dx * len * f, by + dy * len * f]; });
      };
      const curl = (m) => {
        const [bx, by] = mcp[m];
        pts[m + 1] = [bx, by - 0.35]; pts[m + 2] = [bx + 0.02, by - 0.15]; pts[m + 3] = [bx + 0.03, by + 0.12];
      };
      pts[1] = [-0.35, -0.25]; pts[2] = [-0.42, -0.50]; pts[3] = [-0.22, -0.68]; pts[4] = [-0.02, -0.72];

      if (gesture === 'INDEX_POINT') { ext(5, [-0.05, -1]); curl(9); curl(13); curl(17); }
      else if (gesture === 'VICTORY') { ext(5, [-0.25, -1]); ext(9, [0.18, -1]); curl(13); curl(17); }
      else if (gesture === 'PINCH') {
        ext(9, [0, -1]); ext(13, [0.2, -1]); ext(17, [0.4, -1], 0.75);
        pts[6] = [-0.36, -1.30]; pts[7] = [-0.40, -1.40]; pts[8] = [-0.40, -1.47];
        pts[2] = [-0.50, -0.60]; pts[3] = [-0.48, -1.05]; pts[4] = [-0.44, -1.43];
      } else if (gesture === 'OPEN_PALM') {
        ext(5, [-0.25, -1]); ext(9, [0, -1]); ext(13, [0.2, -1]); ext(17, [0.4, -1], 0.75);
        pts[2] = [-0.48, -0.42]; pts[3] = [-0.70, -0.58]; pts[4] = [-0.92, -0.72];
      } else if (gesture === 'THUMBS_UP') {
        curl(5); curl(9); curl(13); curl(17);
        pts[2] = [-0.40, -0.55]; pts[3] = [-0.42, -0.95]; pts[4] = [-0.43, -1.35];
      } else { curl(5); curl(9); curl(13); curl(17); }

      const out = [];
      for (let i = 0; i < 21; i++) {
        out.push({ x: (baseX + pts[i][0] * scale) / aspect, y: baseY + pts[i][1] * scale, z: -0.02 * (i % 4) });
      }
      return out;
    }

    function process(rawLms, handedness = 'RIGHT', aspect = 4 / 3) {
      const t0 = performance.now();
      const now = t0 / 1000;
      if (lastTs !== null) {
        const inst = Math.min(120, 1 / Math.max(1e-4, now - lastTs));
        emaFps = 0.25 * inst + 0.75 * emaFps;
      }
      lastTs = now;

      if (!rawLms || rawLms.length < 21) {
        active = 'NONE'; pending = 'NONE'; pendingCount = 0; ftPrev = null; palmHoldStart = null;
        return {
          type: 'telemetry', fps: emaFps, latency_ms: performance.now() - t0,
          active_gesture: 'NONE', confidence: 0, probabilities: {}, state: 'IDLE',
          handedness: 'NONE', smoothed_cursor: { x: 0.5, y: 0.5 }, raw_cursor: { x: 0.5, y: 0.5 },
          landmarks: [], palm_scale: 0, pinch_ratio: 0, debounce_progress: 0,
          palm_hold_progress: 0, canvas_locked: false, hand_present: false, events: [],
          touchpad_margin: touchpadMargin,
        };
      }

      const pts = rawLms.map((p) => ({ x: p.x * aspect, y: p.y, z: (p.z || 0) * aspect }));
      const palmScale = Math.max(1e-4, Math.hypot(pts[9].x - pts[0].x, pts[9].y - pts[0].y));
      const thmStr = ramp(0.5 * (angleDeg(pts[1], pts[2], pts[3]) + angleDeg(pts[2], pts[3], pts[4])), 135, 165);
      const thmExt = clamp(0.35 * thmStr + 0.65 * ramp(Math.hypot(pts[4].x - pts[9].x, pts[4].y - pts[9].y) / palmScale, 0.55, 0.85));

      const ext = [thmExt];
      [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]].forEach(([m, pi, di, ti]) => {
        const str = ramp(0.6 * angleDeg(pts[m], pts[pi], pts[di]) + 0.4 * angleDeg(pts[pi], pts[di], pts[ti]), 120, 165);
        const reach = ramp(Math.hypot(pts[ti].x - pts[0].x, pts[ti].y - pts[0].y) / Math.max(1e-6, Math.hypot(pts[pi].x - pts[0].x, pts[pi].y - pts[0].y)), 1.0, 1.35);
        ext.push(clamp(0.55 * str + 0.45 * reach));
      });

      const [th, idx, mid, rng, pnk] = ext;
      const ci = 1 - idx, cm = 1 - mid, cr = 1 - rng, cp = 1 - pnk;
      const pcx = (pts[0].x + pts[5].x + pts[9].x + pts[13].x + pts[17].x) / 5;
      const pcy = (pts[0].y + pts[5].y + pts[9].y + pts[13].y + pts[17].y) / 5;
      const pinchRatio = Math.hypot(pts[4].x - pts[8].x, pts[4].y - pts[8].y) / palmScale;
      const pinchCore = Math.hypot((pts[4].x + pts[8].x) * 0.5 - pcx, (pts[4].y + pts[8].y) * 0.5 - pcy) / palmScale;
      const pThresh = active === 'PINCH' ? 0.32 : 0.25;
      const pinch = pinchRatio < pThresh && pinchCore > 0.55 ? 0.8 + 0.2 * (1 - pinchRatio / pThresh) : 0;
      const notPinch = pinch > 0 ? 0 : 1;

      const curl4 = 0.25 * (ci + cm + cr + cp) * ramp(Math.min(ci, cm, cr, cp), 0.4, 0.7);
      const meanPipY = (pts[6].y + pts[10].y + pts[14].y + pts[18].y) / 4;
      const thumbUp = ramp((pts[2].y - pts[4].y) / palmScale, 0.45, 0.8) * ramp((meanPipY - pts[4].y) / palmScale, -0.1, 0.12) * ramp(thmStr, 0.4, 0.8);

      const scores = {
        PINCH: pinch,
        INDEX_POINT: ramp(idx, 0.55, 0.8) * ramp((cm + cr + cp) / 3, 0.55, 0.8) * notPinch,
        VICTORY: ramp(Math.min(idx, mid), 0.55, 0.8) * ramp(Math.min(cr, cp), 0.5, 0.75) * notPinch,
        OPEN_PALM: ramp(Math.min(idx, mid, rng, pnk), 0.55, 0.8) * ramp(th, 0.45, 0.75) * notPinch,
        THUMBS_UP: curl4 * thumbUp,
        FIST: curl4 * (1 - thumbUp) * notPinch,
      };

      let bestG = 'NONE', bestS = 0;
      for (const k of CORE_GESTURES) { if (scores[k] > bestS) { bestS = scores[k]; bestG = k; } }
      const cand = bestS >= 0.5 ? bestG : 'NONE';
      const events = [];
      if (cand === active) { pending = cand; pendingCount = 0; }
      else if (cand === pending) { pendingCount += 1; }
      else { pending = cand; pendingCount = 1; }

      if (cand !== active && pendingCount >= 4) {
        active = cand; pendingCount = 0;
        events.push(`GESTURE_ENTER:${cand}`);
      }

      let palmHoldProgress = 0;
      if (active === 'OPEN_PALM') {
        if (palmHoldStart === null) { palmHoldStart = now; palmHoldFired = false; }
        palmHoldProgress = clamp((now - palmHoldStart) / 1.0);
        if (palmHoldProgress >= 1 && !palmHoldFired) { palmHoldFired = true; events.push('OPEN_PALM_HOLD_COMPLETE'); }
      } else { palmHoldStart = null; palmHoldFired = false; }

      const total = CORE_GESTURES.reduce((a, k) => a + scores[k], 0);
      const noneMass = Math.max(0, 1 - bestS);
      const denom = Math.max(1e-9, total + noneMass);
      const probabilities = {};
      CORE_GESTURES.forEach((k) => { probabilities[k] = scores[k] / denom; });

      const span = Math.max(1e-4, 1 - 2 * touchpadMargin);
      const mapX = clamp((rawLms[8].x - touchpadMargin) / span);
      const mapY = clamp((rawLms[8].y - touchpadMargin) / span);
      const smooth = smooth2D(mapX, mapY, now);

      return {
        type: 'telemetry',
        fps: Number(emaFps.toFixed(1)),
        latency_ms: Number((performance.now() - t0).toFixed(2)),
        active_gesture: active,
        confidence: clamp(active === 'NONE' ? noneMass : scores[active] || 0),
        probabilities,
        state: activeBindings[active] || 'HOVER',
        handedness: handedness.toUpperCase(),
        smoothed_cursor: smooth,
        raw_cursor: { x: mapX, y: mapY },
        landmarks: rawLms.map((lm, i) => ({ id: `LM_${String(i).padStart(2, '0')}`, name: LANDMARK_LABELS[i], x: lm.x, y: lm.y, z: lm.z || 0 })),
        palm_scale: palmScale,
        pinch_ratio: pinchRatio,
        debounce_progress: cand === active ? 1 : clamp(pendingCount / 4),
        palm_hold_progress: palmHoldProgress,
        canvas_locked: active === 'FIST',
        hand_present: true,
        events,
        touchpad_margin: touchpadMargin,
      };
    }

    return { process, buildSimLandmarks };
  })();

  // Dual-layer Canvas Geometry
  let vpWidth = 800;
  let vpHeight = 560;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);

  // Bézier Stroke History & Snapped Vector Objects for Undo & High-DPI Redraw
  const strokes = [];
  const snappedItems = [];
  let activeStroke = null;
  let lastDrawState = 'IDLE';

  // Universal Drawing Recognition State
  let recogMode = 'auto'; // 'auto' | 'shapes' | 'letters' | 'digits' | 'roman'
  let autoSnapEnabled = false;
  let latestRecognition = null;
  let autoRecogTimer = null;
  const recognizedHistory = [];

  // WebSocket & MediaPipe
  let ws = null;
  let wsOpen = false;
  let cameraInstance = null;
  let handsDetector = null;
  let latestTelemetry = null;

  // Sparkline history buffers
  const SPARK_LEN = 50;
  const fpsHistory = Array(SPARK_LEN).fill(30);
  const latHistory = Array(SPARK_LEN).fill(1.2);

  // Mouse / Virtual Hand state
  const virtualMouse = {
    x: 0.5,
    y: 0.5,
    isDown: false,
    isErase: false,
    overrideGesture: null,
    overrideUntil: 0,
  };

  // --- Build 21-Point Landmark Inspector Rows Once ---
  const lmRowCells = [];
  if (landmarkList) {
    for (let i = 0; i < 21; i++) {
      const row = document.createElement('div');
      row.className = 'lm-row' + ([0, 4, 8, 9].includes(i) ? ' highlight' : '');
      const idSpan = document.createElement('span');
      idSpan.innerHTML = `<span class="lm-id">LM_${String(i).padStart(2, '0')}</span> ${LANDMARK_LABELS[i]}`;
      const xSpan = document.createElement('span');
      const ySpan = document.createElement('span');
      const zSpan = document.createElement('span');
      xSpan.textContent = '0.000';
      ySpan.textContent = '0.000';
      zSpan.textContent = '0.000';
      row.append(idSpan, xSpan, ySpan, zSpan);
      landmarkList.appendChild(row);
      lmRowCells.push({ xSpan, ySpan, zSpan });
    }
  }

  // --- Toast Helper ---
  let toastTimer = null;
  function showToast(msg) {
    if (!eventToast) return;
    eventToast.textContent = msg;
    eventToast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      eventToast.hidden = true;
    }, 2200);
  }

  // --- Resize High-DPI Canvases ---
  function resizeViewport() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = viewportFrame.getBoundingClientRect();
    vpWidth = Math.max(300, rect.width);
    vpHeight = Math.max(300, rect.height);

    [bgCanvas, inkCanvas, hudCanvas].forEach((cv) => {
      cv.width = Math.round(vpWidth * dpr);
      cv.height = Math.round(vpHeight * dpr);
      cv.getContext('2d').setTransform(dpr, 0, 0, dpr, 0, 0);
    });
    redrawAllStrokes();

    const sRect = sparklineCanvas.getBoundingClientRect();
    if (sRect.width > 0 && sRect.height > 0) {
      sparklineCanvas.width = Math.round(sRect.width * dpr);
      sparklineCanvas.height = Math.round(sRect.height * dpr);
      sparkCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }
  window.addEventListener('resize', resizeViewport);
  resizeViewport();

  // =========================================================================
  // QUADRATIC BÉZIER NEON INK RENDERER (LAYER 2)
  // =========================================================================
  function renderSingleStroke(ctx, stroke) {
    const pts = stroke.points;
    if (!pts || pts.length === 0) return;

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    if (stroke.mode === 'erase') {
      ctx.globalCompositeOperation = 'destination-out';
      ctx.strokeStyle = 'rgba(0,0,0,1)';
      ctx.lineWidth = stroke.size * 3.2;
      ctx.shadowBlur = 0;
    } else {
      ctx.globalCompositeOperation = 'source-over';
      ctx.strokeStyle = stroke.color;
      ctx.lineWidth = stroke.size;
      ctx.shadowColor = stroke.color;
      ctx.shadowBlur = stroke.size * 2.2;
    }

    ctx.beginPath();
    if (pts.length === 1) {
      const px = pts[0].x * vpWidth;
      const py = pts[0].y * vpHeight;
      ctx.arc(px, py, ctx.lineWidth * 0.5, 0, Math.PI * 2);
      ctx.fillStyle = ctx.strokeStyle;
      ctx.fill();
    } else {
      ctx.moveTo(pts[0].x * vpWidth, pts[0].y * vpHeight);
      for (let i = 1; i < pts.length - 1; i++) {
        const cx = pts[i].x * vpWidth;
        const cy = pts[i].y * vpHeight;
        const nx = pts[i + 1].x * vpWidth;
        const ny = pts[i + 1].y * vpHeight;
        ctx.quadraticCurveTo(cx, cy, (cx + nx) * 0.5, (cy + ny) * 0.5);
      }
      const last = pts[pts.length - 1];
      ctx.lineTo(last.x * vpWidth, last.y * vpHeight);
      ctx.stroke();
    }
    ctx.restore();
  }

  function redrawAllStrokes() {
    inkCtx.clearRect(0, 0, vpWidth, vpHeight);
    if (window.HandAIDrawingRecognizer) {
      for (let i = 0; i < snappedItems.length; i++) {
        const item = snappedItems[i];
        window.HandAIDrawingRecognizer.renderSnappedShape(inkCtx, item.rec, vpWidth, vpHeight, item.color);
      }
    }
    for (let i = 0; i < strokes.length; i++) {
      renderSingleStroke(inkCtx, strokes[i]);
    }
    if (activeStroke) {
      renderSingleStroke(inkCtx, activeStroke);
    }
  }

  function scheduleAutoRecognize() {
    if (autoRecogTimer) window.clearTimeout(autoRecogTimer);
    if (autoTourActive) return;
    const drawStrokes = strokes.filter((s) => s.mode === 'draw' && s.points.length >= 2);
    if (!drawStrokes.length) return;
    autoRecogTimer = window.setTimeout(() => {
      runDrawingRecognition({ manual: false });
    }, 680);
  }

  function commitActiveStroke() {
    if (activeStroke && activeStroke.points.length > 0) {
      const wasDraw = activeStroke.mode === 'draw';
      strokes.push(activeStroke);
      if (strokes.length > 150) strokes.shift();
      activeStroke = null;
      if (wasDraw) scheduleAutoRecognize();
      return;
    }
    activeStroke = null;
  }

  function formatCategoryTag(cat) {
    if (cat === 'shape3d') return '3D SOLID';
    if (cat === 'shape2d') return '2D SHAPE';
    if (cat === 'letter') return 'LETTER';
    if (cat === 'digit') return 'DIGIT';
    if (cat === 'roman') return 'ROMAN';
    return 'SKETCH';
  }

  function resetRecognitionDisplay() {
    latestRecognition = null;
    if (vpRecogChip) vpRecogChip.hidden = true;
    if (recogResultBox) recogResultBox.classList.remove('has-match');
    if (recogCatBadge) recogCatBadge.textContent = recogMode.toUpperCase();
    if (recogMainLabel) recogMainLabel.textContent = 'Draw any shape, letter, digit, or Roman numeral';
    if (recogMainConf) recogMainConf.textContent = '—';
    if (recogSubMeta) recogSubMeta.textContent = 'Cube · Cuboid · Cylinder · Circle · Heart · A–Z · 0–9 · I–M';
    if (recogAltsList) {
      recogAltsList.innerHTML = '';
      recogAltsList.hidden = true;
    }
  }

  function renderHistoryTape() {
    if (!recogHistoryWrap || !recogHistoryList) return;
    if (!recognizedHistory.length) {
      recogHistoryWrap.hidden = true;
      recogHistoryList.innerHTML = '';
      return;
    }
    recogHistoryWrap.hidden = false;
    recogHistoryList.innerHTML = '';
    recognizedHistory.slice(-14).forEach((entry) => {
      const chip = document.createElement('span');
      chip.className = 'recog-hist-pill';
      chip.textContent = entry.short;
      chip.title = `${entry.label} (${Math.round(entry.confidence * 100)}%)`;
      recogHistoryList.appendChild(chip);
    });
  }

  function pushRecognizedHistory(rec) {
    if (!rec || !rec.label || rec.key === 'freehand') return;
    const short =
      rec.category === 'roman' && rec.roman_value
        ? `${rec.value}=${rec.roman_value}`
        : rec.category === 'letter' || rec.category === 'digit'
          ? rec.value
          : rec.label.replace(/^3D\s+/, '');
    recognizedHistory.push({ short, label: rec.label, value: rec.value || rec.label, confidence: rec.confidence || 0 });
    if (recognizedHistory.length > 40) recognizedHistory.shift();
    renderHistoryTape();
  }

  function applyRecognitionResult(rec, { manual = false, fromAlt = false } = {}) {
    if (!rec || !rec.label) return;
    latestRecognition = rec;
    const pct = Math.round((rec.confidence || 0) * 100);
    const catTag = formatCategoryTag(rec.category);

    if (vpRecogChip) vpRecogChip.hidden = false;
    if (vpRecogCat) vpRecogCat.textContent = catTag;
    if (vpRecogLabel) vpRecogLabel.textContent = rec.label;
    if (vpRecogConf) vpRecogConf.textContent = `${pct}%`;

    if (recogResultBox) recogResultBox.classList.add('has-match');
    if (recogCatBadge) recogCatBadge.textContent = catTag;
    if (recogMainLabel) recogMainLabel.textContent = rec.label;
    if (recogMainConf) recogMainConf.textContent = `${pct}%`;

    if (recogSubMeta) {
      const parts = [];
      if (rec.roman_value) parts.push(`Roman Decimal = ${rec.roman_value}`);
      if (rec.is_3d) parts.push('3D Wireframe Solid');
      else if (rec.category === 'shape2d') parts.push('2D Geometric Form');
      else if (rec.category === 'letter') parts.push(`Character "${rec.value}"`);
      else if (rec.category === 'digit') parts.push(`Numeric "${rec.value}"`);
      if (rec.stroke_count) parts.push(`${rec.stroke_count} stroke${rec.stroke_count > 1 ? 's' : ''}`);
      recogSubMeta.textContent = parts.join(' · ') || 'Universal CV Match';
    }

    if (recogAltsList && !fromAlt) {
      const alts = Array.isArray(rec.alternatives) ? rec.alternatives : [];
      recogAltsList.innerHTML = '';
      if (alts.length) {
        recogAltsList.hidden = false;
        alts.forEach((alt) => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'recog-alt-chip';
          btn.dataset.clickSound = 'soft';
          btn.textContent = `${alt.label} ${Math.round((alt.confidence || 0) * 100)}%`;
          btn.addEventListener('click', () => {
            applyRecognitionResult(
              {
                ...rec,
                key: alt.key,
                category: alt.category,
                value: alt.value,
                label: alt.label,
                confidence: alt.confidence,
                is_3d: window.HandAIDrawingRecognizer?.IS_3D_SHAPES?.has(alt.key) || false,
                roman_value: window.HandAIDrawingRecognizer?.romanToInt?.(alt.value) || null,
              },
              { manual: true, fromAlt: true }
            );
          });
          recogAltsList.appendChild(btn);
        });
      } else {
        recogAltsList.hidden = true;
      }
    }

    if (manual) {
      clickAudio.play('confirm');
      showToast(`RECOGNIZED: ${rec.label} (${pct}%)`);
    }

    if (!fromAlt && autoSnapEnabled && !manual && rec.confidence >= 0.65 && rec.key !== 'freehand') {
      snapCurrentDrawingToVector();
    }
  }

  async function runDrawingRecognition({ manual = false } = {}) {
    if (autoRecogTimer) {
      window.clearTimeout(autoRecogTimer);
      autoRecogTimer = null;
    }
    const drawStrokes = strokes
      .filter((s) => s.mode === 'draw' && s.points.length >= 2)
      .map((s) => s.points);

    if (!drawStrokes.length) {
      if (manual) showToast('DRAW ON CANVAS FIRST');
      return null;
    }

    const ar = vpWidth / Math.max(vpHeight, 1);
    let result = null;

    // Prefer FastAPI backend when locally connected, with instant Edge JS fallback
    if (wsOpen) {
      try {
        const resp = await fetch('/api/recognize-drawing', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ strokes: drawStrokes, mode: recogMode, aspect_ratio: ar }),
        });
        if (resp.ok) result = await resp.json();
      } catch (_) {}
    }

    if (!result && window.HandAIDrawingRecognizer) {
      result = window.HandAIDrawingRecognizer.recognize(drawStrokes, recogMode, ar);
    }

    if (result) {
      applyRecognitionResult(result, { manual });
    }
    return result;
  }

  async function snapCurrentDrawingToVector() {
    let rec = latestRecognition;
    const hasRough = strokes.some((s) => s.mode === 'draw' && s.points.length >= 2);
    if (!rec && hasRough) {
      rec = await runDrawingRecognition({ manual: false });
    }
    if (!rec || !hasRough) {
      showToast('DRAW SOMETHING TO SNAP');
      return;
    }
    const lastColor = [...strokes].reverse().find((s) => s.mode === 'draw')?.color || brushColor;
    snappedItems.push({ rec: { ...rec }, color: lastColor });
    if (snappedItems.length > 60) snappedItems.shift();
    strokes.length = 0;
    activeStroke = null;
    redrawAllStrokes();
    pushRecognizedHistory(rec);
    clickAudio.play('confirm');
    showToast(`SNAPPED: ${rec.label}`);
  }

  function undoStroke() {
    commitActiveStroke();
    if (strokes.length > 0) {
      strokes.pop();
      redrawAllStrokes();
      clickAudio.play('clear');
      showToast('UNDO STROKE');
      if (strokes.some((s) => s.mode === 'draw')) scheduleAutoRecognize();
      else resetRecognitionDisplay();
    } else if (snappedItems.length > 0) {
      snappedItems.pop();
      redrawAllStrokes();
      clickAudio.play('clear');
      showToast('UNDO SNAPPED SHAPE');
    }
  }

  function clearInkCanvas(notify = true) {
    if (autoRecogTimer) {
      window.clearTimeout(autoRecogTimer);
      autoRecogTimer = null;
    }
    strokes.length = 0;
    snappedItems.length = 0;
    activeStroke = null;
    inkCtx.clearRect(0, 0, vpWidth, vpHeight);
    resetRecognitionDisplay();
    if (notify) {
      clickAudio.play('clear');
      showToast('CANVAS CLEARED');
    }
  }

  function exportCanvasPng() {
    const out = document.createElement('canvas');
    out.width = Math.round(vpWidth * dpr);
    out.height = Math.round(vpHeight * dpr);
    const octx = out.getContext('2d');
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const bgKey = BG_MODES[bgModeIdx].key;
    if (bgKey === 'whiteboard') {
      octx.fillStyle = '#faf7f0';
      octx.fillRect(0, 0, vpWidth, vpHeight);
    } else if (bgKey === 'webcam' && isWebcamActive) {
      octx.drawImage(bgCanvas, 0, 0, vpWidth, vpHeight);
    } else {
      octx.fillStyle = '#0c0804';
      octx.fillRect(0, 0, vpWidth, vpHeight);
      const grad = octx.createRadialGradient(vpWidth * 0.5, vpHeight * 0.45, 20, vpWidth * 0.5, vpHeight * 0.45, Math.max(vpWidth, vpHeight) * 0.65);
      grad.addColorStop(0, 'rgba(245, 158, 11, 0.14)');
      grad.addColorStop(1, 'rgba(12, 8, 4, 0)');
      octx.fillStyle = grad;
      octx.fillRect(0, 0, vpWidth, vpHeight);

      octx.strokeStyle = 'rgba(251, 191, 36, 0.06)';
      octx.lineWidth = 1;
      for (let x = 0; x < vpWidth; x += 30) {
        octx.beginPath(); octx.moveTo(x, 0); octx.lineTo(x, vpHeight); octx.stroke();
      }
      for (let y = 0; y < vpHeight; y += 30) {
        octx.beginPath(); octx.moveTo(0, y); octx.lineTo(vpWidth, y); octx.stroke();
      }
    }

    octx.drawImage(inkCanvas, 0, 0, vpWidth, vpHeight);
    const link = document.createElement('a');
    link.download = `hand-ai-air-canvas-${Date.now()}.png`;
    link.href = out.toDataURL('image/png');
    link.click();
    clickAudio.play('confirm');
    showToast('SNAPSHOT EXPORTED (PNG)');
  }

  // =========================================================================
  // DYNAMIC CURSOR AFFORDANCES & 3-MODE HUD OVERLAY (LAYER 3)
  // =========================================================================
  function renderHudOverlay(telemetry) {
    hudCtx.clearRect(0, 0, vpWidth, vpHeight);
    if (!telemetry || !telemetry.hand_present) return;

    const { state, smoothed_cursor, raw_cursor, landmarks, palm_hold_progress, touchpad_margin } = telemetry;
    const cx = smoothed_cursor.x * vpWidth;
    const cy = smoothed_cursor.y * vpHeight;
    const margin = typeof touchpad_margin === 'number' ? touchpad_margin : touchpadMargin;

    // 1. Ergonomic Active Touchpad Zone Box (in HUD & Debugger modes)
    if (viewMode === 'hud' || viewMode === 'debugger') {
      const mx = margin * vpWidth;
      const my = margin * vpHeight;
      const mw = (1 - 2 * margin) * vpWidth;
      const mh = (1 - 2 * margin) * vpHeight;

      hudCtx.save();
      hudCtx.strokeStyle = 'rgba(251, 191, 36, 0.36)';
      hudCtx.lineWidth = 1.2;
      hudCtx.setLineDash([6, 6]);
      hudCtx.strokeRect(mx, my, mw, mh);
      hudCtx.setLineDash([]);
      hudCtx.font = '600 10px "JetBrains Mono", monospace';
      hudCtx.fillStyle = 'rgba(253, 224, 71, 0.78)';
      hudCtx.fillText(`ERGONOMIC TOUCHPAD ZONE (${Math.round(margin * 100)}% INSET -> 100% CANVAS)`, mx + 8, my + 16);
      hudCtx.restore();
    }

    // 2. 21-Point Landmark Skeleton Overlay (HUD & Debugger modes, plus subtle in Studio during Sim)
    if (landmarks && landmarks.length === 21 && (viewMode !== 'studio' || isSimulatedMode)) {
      const alpha = viewMode === 'studio' ? 0.3 : 0.88;
      hudCtx.save();
      hudCtx.globalAlpha = alpha;
      hudCtx.strokeStyle = viewMode === 'debugger' ? '#34d399' : '#fbbf24';
      hudCtx.lineWidth = viewMode === 'debugger' ? 1.8 : 2.1;
      hudCtx.lineCap = 'round';
      hudCtx.shadowColor = viewMode === 'debugger' ? 'rgba(52, 211, 153, 0.45)' : 'rgba(251, 191, 36, 0.5)';
      hudCtx.shadowBlur = 8;

      HAND_CONNECTIONS.forEach(([a, b]) => {
        hudCtx.beginPath();
        hudCtx.moveTo(landmarks[a].x * vpWidth, landmarks[a].y * vpHeight);
        hudCtx.lineTo(landmarks[b].x * vpWidth, landmarks[b].y * vpHeight);
        hudCtx.stroke();
      });

      // Palm scale vector (LM_00 -> LM_09) in HUD/Debugger
      if (viewMode !== 'studio') {
        hudCtx.shadowBlur = 0;
        hudCtx.strokeStyle = '#f59e0b';
        hudCtx.setLineDash([4, 3]);
        hudCtx.beginPath();
        hudCtx.moveTo(landmarks[0].x * vpWidth, landmarks[0].y * vpHeight);
        hudCtx.lineTo(landmarks[9].x * vpWidth, landmarks[9].y * vpHeight);
        hudCtx.stroke();
        hudCtx.setLineDash([]);
      }

      landmarks.forEach((lm, idx) => {
        const px = lm.x * vpWidth;
        const py = lm.y * vpHeight;
        const isKey = idx === 0 || idx === 4 || idx === 8 || idx === 9;
        hudCtx.fillStyle = idx === 8 ? brushColor : idx === 4 ? '#fb7185' : '#fde047';
        hudCtx.strokeStyle = isKey ? '#ffffff' : '#fbbf24';
        hudCtx.lineWidth = 1.4;
        hudCtx.beginPath();
        hudCtx.arc(px, py, isKey ? 4.5 : 3.0, 0, Math.PI * 2);
        hudCtx.fill();
        hudCtx.stroke();

        if (viewMode === 'debugger') {
          hudCtx.font = '600 9px "JetBrains Mono", monospace';
          hudCtx.fillStyle = '#f7f5f0';
          hudCtx.fillText(`LM_${String(idx).padStart(2, '0')}`, px + 6, py - 4);
        }
      });

      // Raw vs Smoothed One-Euro delta ray in Debugger mode
      if (viewMode === 'debugger' && raw_cursor) {
        const rx = raw_cursor.x * vpWidth;
        const ry = raw_cursor.y * vpHeight;
        hudCtx.strokeStyle = '#fb7185';
        hudCtx.lineWidth = 1.5;
        hudCtx.beginPath();
        hudCtx.moveTo(rx, ry);
        hudCtx.lineTo(cx, cy);
        hudCtx.stroke();
      }
      hudCtx.restore();
    }

    // 3. Dynamic Cursor Affordances at LM_08 (smoothed_cursor)
    hudCtx.save();
    if (state === 'DRAW') {
      // Solid glowing dot matching selected brush color
      const r = Math.max(4, brushSize * 0.65);
      hudCtx.fillStyle = brushColor;
      hudCtx.shadowColor = brushColor;
      hudCtx.shadowBlur = 16;
      hudCtx.beginPath();
      hudCtx.arc(cx, cy, r, 0, Math.PI * 2);
      hudCtx.fill();

      hudCtx.shadowBlur = 0;
      hudCtx.strokeStyle = '#ffffff';
      hudCtx.lineWidth = 1.4;
      hudCtx.beginPath();
      hudCtx.arc(cx, cy, r + 4, 0, Math.PI * 2);
      hudCtx.stroke();
    } else if (state === 'ERASE') {
      // Dashed rose-crimson circle showing exact eraser radius
      const er = brushSize * 1.6;
      hudCtx.strokeStyle = '#fb7185';
      hudCtx.lineWidth = 2;
      hudCtx.setLineDash([6, 4]);
      hudCtx.shadowColor = '#fb7185';
      hudCtx.shadowBlur = 10;
      hudCtx.beginPath();
      hudCtx.arc(cx, cy, er, 0, Math.PI * 2);
      hudCtx.stroke();
      hudCtx.setLineDash([]);
      hudCtx.fillStyle = 'rgba(251, 113, 133, 0.14)';
      hudCtx.fill();
    } else if (state === 'HOVER') {
      // Hollow golden reticle ring (pen lifted)
      hudCtx.strokeStyle = '#fbbf24';
      hudCtx.lineWidth = 1.8;
      hudCtx.shadowColor = '#fbbf24';
      hudCtx.shadowBlur = 10;
      hudCtx.beginPath();
      hudCtx.arc(cx, cy, 12, 0, Math.PI * 2);
      hudCtx.stroke();

      hudCtx.shadowBlur = 0;
      hudCtx.beginPath();
      hudCtx.moveTo(cx - 17, cy); hudCtx.lineTo(cx - 8, cy);
      hudCtx.moveTo(cx + 8, cy); hudCtx.lineTo(cx + 17, cy);
      hudCtx.moveTo(cx, cy - 17); hudCtx.lineTo(cx, cy - 8);
      hudCtx.moveTo(cx, cy + 8); hudCtx.lineTo(cx, cy + 17);
      hudCtx.stroke();
    } else {
      // IDLE / Locked Canvas warm amber ring
      hudCtx.strokeStyle = '#d97706';
      hudCtx.lineWidth = 1.8;
      hudCtx.beginPath();
      hudCtx.arc(cx, cy, 11, 0, Math.PI * 2);
      hudCtx.stroke();
    }

    // OPEN_PALM 1.0s Radial Clear Hold Ring
    if (palm_hold_progress > 0.02) {
      hudCtx.strokeStyle = '#fde047';
      hudCtx.lineWidth = 3;
      hudCtx.beginPath();
      hudCtx.arc(cx, cy, 24, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * palm_hold_progress);
      hudCtx.stroke();
    }
    hudCtx.restore();
  }

  // =========================================================================
  // SPARKLINE & TELEMETRY SIDEBAR UPDATER
  // =========================================================================
  function drawSparkline(fpsVal, latVal) {
    fpsHistory.push(Math.max(0, Math.min(90, fpsVal)));
    fpsHistory.shift();
    latHistory.push(Math.max(0, Math.min(40, latVal)));
    latHistory.shift();

    const rect = sparklineCanvas.getBoundingClientRect();
    const w = rect.width || 260;
    const h = rect.height || 72;
    sparkCtx.clearRect(0, 0, w, h);

    sparkCtx.strokeStyle = 'rgba(251, 191, 36, 0.12)';
    sparkCtx.lineWidth = 1;
    [0.33, 0.66].forEach((r) => {
      sparkCtx.beginPath();
      sparkCtx.moveTo(0, h * r);
      sparkCtx.lineTo(w, h * r);
      sparkCtx.stroke();
    });

    const step = w / (SPARK_LEN - 1);

    // FPS line (luminous gold) with soft gold area gradient
    const areaGrad = sparkCtx.createLinearGradient(0, 0, 0, h);
    areaGrad.addColorStop(0, 'rgba(251, 191, 36, 0.22)');
    areaGrad.addColorStop(1, 'rgba(251, 191, 36, 0)');
    sparkCtx.beginPath();
    fpsHistory.forEach((v, i) => {
      const y = h - (v / 75) * (h - 8) - 4;
      if (i === 0) sparkCtx.moveTo(i * step, y);
      else sparkCtx.lineTo(i * step, y);
    });
    sparkCtx.strokeStyle = '#fbbf24';
    sparkCtx.lineWidth = 1.8;
    sparkCtx.stroke();
    sparkCtx.lineTo(w, h);
    sparkCtx.lineTo(0, h);
    sparkCtx.closePath();
    sparkCtx.fillStyle = areaGrad;
    sparkCtx.fill();

    // Latency line (emerald)
    sparkCtx.strokeStyle = '#34d399';
    sparkCtx.lineWidth = 1.5;
    sparkCtx.setLineDash([3, 3]);
    sparkCtx.beginPath();
    latHistory.forEach((v, i) => {
      const y = h - (Math.min(25, v) / 25) * (h - 8) - 4;
      if (i === 0) sparkCtx.moveTo(i * step, y);
      else sparkCtx.lineTo(i * step, y);
    });
    sparkCtx.stroke();
    sparkCtx.setLineDash([]);
  }

  function handleTelemetryPacket(pkt) {
    latestTelemetry = pkt;

    // Header counters
    const fps = Number(pkt.fps || 0);
    const lat = Number(pkt.latency_ms || 0);
    if (headerFps) headerFps.textContent = fps.toFixed(1);
    if (headerLatency) headerLatency.textContent = `${lat.toFixed(2)} ms`;
    if (headerHandedness) headerHandedness.textContent = pkt.handedness || 'NONE';

    if (sparkFpsBadge) sparkFpsBadge.textContent = `${Math.round(fps)} FPS`;
    if (sparkFpsVal) sparkFpsVal.textContent = fps.toFixed(1);
    if (sparkLatVal) sparkLatVal.textContent = `${lat.toFixed(2)} ms`;
    if (statPalmScale) statPalmScale.textContent = Number(pkt.palm_scale || 0).toFixed(3);
    if (statPinchRatio) statPinchRatio.textContent = Number(pkt.pinch_ratio || 0).toFixed(3);
    drawSparkline(fps, lat);

    // Left Sidebar: Kinematic State Machine
    if (activeGestureBadge) activeGestureBadge.textContent = pkt.active_gesture || 'NONE';
    stateNodes.forEach((node) => {
      node.classList.toggle('active', node.dataset.state === pkt.state);
    });

    const debPct = Math.round((pkt.debounce_progress || 0) * 100);
    if (debouncePctText) debouncePctText.textContent = `${debPct}%`;
    if (debounceFill) debounceFill.style.setProperty('--pct', `${debPct}%`);

    const palmPct = Math.round((pkt.palm_hold_progress || 0) * 100);
    if (palmHoldPctText) palmHoldPctText.textContent = `${palmPct}%`;
    if (palmHoldFill) palmHoldFill.style.setProperty('--pct', `${palmPct}%`);

    if (topConfBadge) topConfBadge.textContent = `${Math.round((pkt.confidence || 0) * 100)}%`;

    // 6 Core Gesture Probability Bars
    const probs = pkt.probabilities || {};
    CORE_GESTURES.forEach((g) => {
      const pct = Math.round((probs[g] || 0) * 100);
      const valEl = document.getElementById(`prob-${g}`);
      const barEl = document.getElementById(`bar-${g}`);
      if (valEl) valEl.textContent = `${pct}%`;
      if (barEl) barEl.style.setProperty('--pct', `${pct}%`);
      const itemEl = barEl?.closest('.prob-item');
      if (itemEl) itemEl.classList.toggle('is-active', pkt.active_gesture === g);
    });

    // Right Sidebar: 21-Point Landmark Table
    if (Array.isArray(pkt.landmarks) && pkt.landmarks.length === 21) {
      for (let i = 0; i < 21; i++) {
        const lm = pkt.landmarks[i];
        const cell = lmRowCells[i];
        if (cell) {
          cell.xSpan.textContent = Number(lm.x).toFixed(3);
          cell.ySpan.textContent = Number(lm.y).toFixed(3);
          cell.zSpan.textContent = Number(lm.z).toFixed(3);
        }
      }
    }

    // Viewport Cursor Readout
    if (vpCursorReadout && pkt.smoothed_cursor) {
      vpCursorReadout.textContent = `LM_08 (${pkt.smoothed_cursor.x.toFixed(3)}, ${pkt.smoothed_cursor.y.toFixed(3)})`;
    }
    if (vpStateDot) {
      const colorMap = { DRAW: '#fbbf24', HOVER: '#38bdf8', ERASE: '#fb7185', IDLE: '#d97706' };
      const c = colorMap[pkt.state] || '#fbbf24';
      vpStateDot.style.background = c;
      vpStateDot.style.boxShadow = `0 0 8px ${c}`;
    }

    // Discrete Events from Backend Classifier
    if (Array.isArray(pkt.events)) {
      if (pkt.events.includes('OPEN_PALM_HOLD_COMPLETE')) {
        clearInkCanvas(false);
        clickAudio.play('clear');
        showToast('OPEN_PALM (1.0s) -> CANVAS CLEARED');
      }
      if (pkt.events.includes('GESTURE_ENTER:THUMBS_UP')) {
        exportCanvasPng();
        showToast('THUMBS_UP -> SNAPSHOT SAVED');
      }
    }

    // Drive Layer 2 Quadratic Bézier Ink Strokes from Debounced State Machine
    if (pkt.hand_present && !pkt.canvas_locked && (pkt.state === 'DRAW' || pkt.state === 'ERASE')) {
      if (autoRecogTimer) {
        window.clearTimeout(autoRecogTimer);
        autoRecogTimer = null;
      }
      const mode = pkt.state === 'ERASE' ? 'erase' : 'draw';
      if (!activeStroke || activeStroke.mode !== mode || lastDrawState !== pkt.state) {
        commitActiveStroke();
        activeStroke = {
          mode,
          color: brushColor,
          size: brushSize,
          points: [{ x: pkt.smoothed_cursor.x, y: pkt.smoothed_cursor.y }],
        };
      } else {
        const prev = activeStroke.points[activeStroke.points.length - 1];
        const dx = pkt.smoothed_cursor.x - prev.x;
        const dy = pkt.smoothed_cursor.y - prev.y;
        if (Math.hypot(dx, dy) > 0.0018) {
          activeStroke.points.push({ x: pkt.smoothed_cursor.x, y: pkt.smoothed_cursor.y });
        }
      }
      redrawAllStrokes();
    } else if (activeStroke) {
      commitActiveStroke();
    }

    lastDrawState = pkt.state;
    renderHudOverlay(pkt);
  }

  // =========================================================================
  // WEBSOCKET CONNECTION (/ws/telemetry)
  // =========================================================================
  function sendWsJson(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
    }
  }

  function pushConfigToBackend() {
    const bindings = {};
    bindingSelects.forEach((sel) => {
      if (sel.dataset.gesture) {
        bindings[sel.dataset.gesture] = sel.value;
        activeBindings[sel.dataset.gesture] = sel.value;
      }
    });
    oneEuroMinCutoff = parseFloat(cutoffSlider?.value || '1.2');
    sendWsJson({
      type: 'config',
      margin_inset: touchpadMargin,
      min_cutoff: oneEuroMinCutoff,
      bindings,
    });
  }

  let wsRetryCount = 0;
  function connectWebSocket() {
    const host = window.location.hostname || '';
    if (!window.location.host || host.endsWith('github.io') || host.endsWith('vercel.app')) {
      wsConnBadge?.classList.add('connected');
      if (wsConnText) wsConnText.textContent = 'EDGE ENGINE (LIVE)';
      return;
    }
    try {
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const url = `${proto}//${window.location.host}/ws/telemetry`;
      ws = new WebSocket(url);

      ws.onopen = () => {
        wsOpen = true;
        wsRetryCount = 0;
        wsConnBadge?.classList.add('connected');
        if (wsConnText) wsConnText.textContent = 'WS CONNECTED';
        pushConfigToBackend();
      };

      ws.onmessage = (ev) => {
        try {
          const pkt = JSON.parse(ev.data);
          if (pkt.type === 'telemetry') {
            handleTelemetryPacket(pkt);
          }
        } catch (_) {}
      };

      ws.onclose = () => {
        wsOpen = false;
        wsRetryCount += 1;
        wsConnBadge?.classList.add('connected');
        if (wsConnText) wsConnText.textContent = 'EDGE ENGINE (LIVE)';
        if (wsRetryCount <= 2) {
          setTimeout(connectWebSocket, 3500);
        }
      };

      ws.onerror = () => {
        wsOpen = false;
      };
    } catch (_) {
      wsOpen = false;
      wsConnBadge?.classList.add('connected');
      if (wsConnText) wsConnText.textContent = 'EDGE ENGINE (LIVE)';
    }
  }

  // =========================================================================
  // WEBCAM (MEDIAPIPE HANDS) & SIMULATED HAND / MOUSE TEST LOOP
  // =========================================================================
  function initMediaPipe() {
    if (!window.Hands || handsDetector) return;
    handsDetector = new window.Hands({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
    });
    handsDetector.setOptions({
      maxNumHands: 1,
      modelComplexity: 1,
      minDetectionConfidence: 0.65,
      minTrackingConfidence: 0.65,
    });
    handsDetector.onResults((results) => {
      if (!isWebcamActive) return;

      // Render mirrored webcam feed onto Layer 1 (#bgCanvas) when AR Webcam mode is active
      bgCtx.clearRect(0, 0, vpWidth, vpHeight);
      if (BG_MODES[bgModeIdx].key === 'webcam' && results.image) {
        bgCtx.save();
        bgCtx.translate(vpWidth, 0);
        bgCtx.scale(-1, 1);
        bgCtx.drawImage(results.image, 0, 0, vpWidth, vpHeight);
        bgCtx.restore();
      }

      if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        const mirrored = results.multiHandLandmarks[0].map((p) => ({
          x: 1 - p.x,
          y: p.y,
          z: p.z || 0,
        }));
        const rawHand = results.multiHandedness?.[0]?.label || 'Left';
        const handedness = rawHand === 'Left' ? 'RIGHT' : 'LEFT';
        if (wsOpen) {
          sendWsJson({
            type: 'frame',
            landmarks: mirrored,
            handedness,
            aspect_ratio: 640 / 480,
          });
        } else {
          handleTelemetryPacket(edgeEngine.process(mirrored, handedness, 640 / 480));
        }
      } else {
        if (wsOpen) sendWsJson({ type: 'frame', landmarks: null, handedness: 'NONE' });
        else handleTelemetryPacket(edgeEngine.process(null, 'NONE', 640 / 480));
      }
    });
  }

  async function toggleWebcam() {
    if (isWebcamActive) {
      if (cameraInstance) {
        await cameraInstance.stop();
        cameraInstance = null;
      }
      isWebcamActive = false;
      bgCtx.clearRect(0, 0, vpWidth, vpHeight);
      webcamToggleBtn.classList.remove('is-live');
      webcamToggleBtn.setAttribute('aria-pressed', 'false');
      if (webcamBtnText) webcamBtnText.textContent = 'Enable Webcam';
      setSimulatedMode(true);
      return;
    }

    try {
      initMediaPipe();
      if (!window.Camera || !handsDetector) throw new Error('MediaPipe unavailable');
      cameraInstance = new window.Camera(webcamVideo, {
        onFrame: async () => {
          if (isWebcamActive && handsDetector) {
            await handsDetector.send({ image: webcamVideo });
          }
        },
        width: 640,
        height: 480,
      });
      await cameraInstance.start();
      isWebcamActive = true;
      setSimulatedMode(false);
      setBackgroundMode(2); // Switch to AR Webcam automatically
      webcamToggleBtn.classList.add('is-live');
      webcamToggleBtn.setAttribute('aria-pressed', 'true');
      if (webcamBtnText) webcamBtnText.textContent = 'Webcam Live';
      showToast('WEBCAM TRACKING ENGAGED');
    } catch (_) {
      isWebcamActive = false;
      setSimulatedMode(true);
      showToast('CAMERA UNAVAILABLE — SIMULATED HAND ACTIVE');
    }
  }

  function setSimulatedMode(enabled) {
    isSimulatedMode = enabled;
    simModeBtn?.classList.toggle('active', enabled);
    simModeBtn?.setAttribute('aria-pressed', String(enabled));
    if (simHelperBar) simHelperBar.hidden = !enabled;
    if (!enabled) {
      autoTourActive = false;
      autoTourBtn?.classList.remove('active');
    }
  }

  // 35 FPS Simulated Hand / Mouse Telemetry Driver (uses FastAPI /ws/telemetry when online, Edge Engine on Vercel!)
  setInterval(() => {
    if (!isSimulatedMode || isWebcamActive) return;

    const now = performance.now();
    let gesture = 'VICTORY';
    let mx = virtualMouse.x;
    let my = virtualMouse.y;

    if (autoTourActive) {
      autoTourPhase += 0.045;
      mx = 0.5 + 0.27 * Math.sin(autoTourPhase);
      my = 0.5 + 0.22 * Math.sin(autoTourPhase * 2);
      gesture = Math.sin(autoTourPhase * 0.25) > -0.75 ? 'INDEX_POINT' : 'VICTORY';
    } else if (virtualMouse.overrideGesture && now < virtualMouse.overrideUntil) {
      gesture = virtualMouse.overrideGesture;
    } else if (virtualMouse.isDown) {
      gesture = virtualMouse.isErase ? 'PINCH' : 'INDEX_POINT';
    } else {
      gesture = 'VICTORY';
    }

    const camX = touchpadMargin + mx * (1 - 2 * touchpadMargin);
    const camY = touchpadMargin + my * (1 - 2 * touchpadMargin);
    const ar = vpWidth / Math.max(vpHeight, 1);

    if (wsOpen) {
      sendWsJson({ type: 'simulate', gesture, x: camX, y: camY, aspect_ratio: ar });
    } else {
      const simLms = edgeEngine.buildSimLandmarks(gesture, camX, camY, ar);
      handleTelemetryPacket(edgeEngine.process(simLms, 'RIGHT', ar));
    }
  }, 28);

  // Mouse / Trackpad Virtual Hand Input on #hudCanvas
  function updateVirtualPointer(ev) {
    const rect = hudCanvas.getBoundingClientRect();
    virtualMouse.x = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(rect.width, 1)));
    virtualMouse.y = Math.max(0, Math.min(1, (ev.clientY - rect.top) / Math.max(rect.height, 1)));
  }

  hudCanvas.addEventListener('contextmenu', (e) => e.preventDefault());
  hudCanvas.addEventListener('pointerdown', (ev) => {
    if (!isSimulatedMode || isWebcamActive) return;
    autoTourActive = false;
    autoTourBtn?.classList.remove('active');
    hudCanvas.setPointerCapture(ev.pointerId);
    updateVirtualPointer(ev);
    virtualMouse.isDown = true;
    virtualMouse.isErase = ev.button === 2 || ev.shiftKey;
  });

  hudCanvas.addEventListener('pointermove', (ev) => {
    if (!isSimulatedMode || isWebcamActive) return;
    updateVirtualPointer(ev);
  });

  const releaseVirtualPointer = (ev) => {
    virtualMouse.isDown = false;
    virtualMouse.isErase = false;
    try { hudCanvas.releasePointerCapture(ev.pointerId); } catch (_) {}
  };
  hudCanvas.addEventListener('pointerup', releaseVirtualPointer);
  hudCanvas.addEventListener('pointercancel', releaseVirtualPointer);

  // =========================================================================
  // UI CONTROL BINDINGS
  // =========================================================================
  modeTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      viewMode = tab.dataset.mode || 'studio';
      modeTabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle('active', active);
        t.setAttribute('aria-pressed', String(active));
      });
      const titles = {
        studio: 'LIVE AIR-CANVAS STUDIO',
        hud: 'GESTURE RECOGNITION HUD',
        debugger: '21-POINT LANDMARK DEBUGGER',
      };
      if (vpModeLabel) vpModeLabel.textContent = titles[viewMode];
      if (latestTelemetry) renderHudOverlay(latestTelemetry);
    });
  });

  simModeBtn?.addEventListener('click', () => {
    if (isWebcamActive) toggleWebcam();
    else setSimulatedMode(!isSimulatedMode);
  });

  webcamToggleBtn?.addEventListener('click', toggleWebcam);

  autoTourBtn?.addEventListener('click', () => {
    autoTourActive = !autoTourActive;
    autoTourBtn.classList.toggle('active', autoTourActive);
  });

  simPoseBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const g = btn.dataset.simGesture;
      if (!g) return;
      autoTourActive = false;
      autoTourBtn?.classList.remove('active');
      virtualMouse.overrideGesture = g;
      // Hold OPEN_PALM for 1.35s so the 1.0s hold trigger completes cleanly!
      virtualMouse.overrideUntil = performance.now() + (g === 'OPEN_PALM' ? 1350 : 900);
    });
  });

  colorSwatches.forEach((sw) => {
    sw.addEventListener('click', () => {
      colorSwatches.forEach((b) => b.classList.remove('active'));
      sw.classList.add('active');
      brushColor = sw.dataset.color || '#fbbf24';
    });
  });

  brushSizeSlider?.addEventListener('input', () => {
    brushSize = parseInt(brushSizeSlider.value, 10) || 6;
    if (brushSizeText) brushSizeText.textContent = `${brushSize}px`;
  });

  function setBackgroundMode(idx) {
    bgModeIdx = idx % BG_MODES.length;
    const mode = BG_MODES[bgModeIdx];
    viewportFrame.classList.remove('bg-dark-grid', 'bg-whiteboard', 'bg-webcam');
    viewportFrame.classList.add(mode.cls);
    if (bgModeLabel) bgModeLabel.textContent = mode.label;
    if (mode.key !== 'webcam') bgCtx.clearRect(0, 0, vpWidth, vpHeight);
  }

  bgModeBtn?.addEventListener('click', () => setBackgroundMode(bgModeIdx + 1));
  undoBtn?.addEventListener('click', undoStroke);
  clearBtn?.addEventListener('click', () => clearInkCanvas(true));
  exportPngBtn?.addEventListener('click', exportCanvasPng);

  // Universal Drawing Recognition Controls
  recognizeBtn?.addEventListener('click', async () => {
    const res = await runDrawingRecognition({ manual: true });
    if (res) pushRecognizedHistory(res);
  });
  snapVectorBtn?.addEventListener('click', snapCurrentDrawingToVector);
  recogSnapBtn?.addEventListener('click', snapCurrentDrawingToVector);

  recogModePills.forEach((pill) => {
    pill.addEventListener('click', () => {
      recogMode = pill.dataset.recogMode || 'auto';
      recogModePills.forEach((p) => p.classList.toggle('active', p === pill));
      if (recogCatBadge) recogCatBadge.textContent = recogMode.toUpperCase();
      if (strokes.some((s) => s.mode === 'draw' && s.points.length >= 2)) {
        runDrawingRecognition({ manual: false });
      }
    });
  });

  autoSnapToggleBtn?.addEventListener('click', () => {
    autoSnapEnabled = !autoSnapEnabled;
    autoSnapToggleBtn.classList.toggle('active', autoSnapEnabled);
    autoSnapToggleBtn.setAttribute('aria-pressed', String(autoSnapEnabled));
    if (autoSnapLabel) autoSnapLabel.textContent = autoSnapEnabled ? 'Auto-Snap: On' : 'Auto-Snap: Off';
    showToast(autoSnapEnabled ? 'AUTO-SNAP VECTOR ENABLED' : 'AUTO-SNAP VECTOR DISABLED');
  });

  copyHistoryBtn?.addEventListener('click', async () => {
    const text = recognizedHistory.map((h) => h.value).join(' ') || latestRecognition?.label || '';
    if (!text) {
      showToast('NO RECOGNIZED ITEMS YET');
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      showToast(`COPIED: ${text}`);
    } catch (_) {
      showToast('CLIPBOARD PERMISSION BLOCKED');
    }
  });

  clearHistoryBtn?.addEventListener('click', () => {
    recognizedHistory.length = 0;
    renderHistoryTape();
    showToast('RECOGNIZED LOG CLEARED');
  });

  bindingSelects.forEach((sel) => sel.addEventListener('change', pushConfigToBackend));

  marginSlider?.addEventListener('input', () => {
    const pct = parseInt(marginSlider.value, 10) || 15;
    touchpadMargin = pct / 100;
    if (marginValText) marginValText.textContent = `${pct}%`;
    pushConfigToBackend();
  });

  cutoffSlider?.addEventListener('input', () => {
    const val = parseFloat(cutoffSlider.value) || 1.2;
    if (cutoffValText) cutoffValText.textContent = `${val.toFixed(1)} Hz`;
    pushConfigToBackend();
  });

  copyJsonBtn?.addEventListener('click', async () => {
    const payload = JSON.stringify(latestTelemetry || { status: 'no_hand_yet', landmarks: [] }, null, 2);
    try {
      await navigator.clipboard.writeText(payload);
      if (copyJsonText) copyJsonText.textContent = 'Copied!';
      setTimeout(() => {
        if (copyJsonText) copyJsonText.textContent = 'Copy JSON';
      }, 1500);
    } catch (_) {
      showToast('CLIPBOARD PERMISSION BLOCKED');
    }
  });

  // Keyboard Shortcuts: Skip Intro, Undo (Ctrl+Z), Recognize (R), Snap Vector (S)
  window.addEventListener('keydown', (e) => {
    if (introActive && (e.key === 'Escape' || e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault();
      dismissIntro(true);
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      undoStroke();
      return;
    }
    if (!e.ctrlKey && !e.metaKey && !e.altKey && !['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) {
      if (e.key.toLowerCase() === 'r') {
        runDrawingRecognition({ manual: true }).then((res) => { if (res) pushRecognizedHistory(res); });
      } else if (e.key.toLowerCase() === 's') {
        snapCurrentDrawingToVector();
      }
    }
  });

  // --- Boot ---
  playIntroSequence();
  connectWebSocket();
})();
