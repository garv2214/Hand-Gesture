/**
 * VisionAI | Hand Gesture Recognition HUD
 * Complete Cyberpunk Interface Logic, MediaPipe Hands, Python Backend Sync & Telemetry Engine
 */

(function () {
  'use strict';

  // --- Initialize Lucide Icons ---
  if (window.lucide) {
    window.lucide.createIcons();
  }

  // --- DOM Elements ---
  const videoElement = document.getElementById('webcamVideo');
  const canvasElement = document.getElementById('trackingCanvas');
  const canvasCtx = canvasElement.getContext('2d');
  const waveformCanvas = document.getElementById('waveformCanvas');
  const waveCtx = waveformCanvas ? waveformCanvas.getContext('2d') : null;

  const toggleCamBtn = document.getElementById('toggleCamBtn');
  const liveDot = document.getElementById('liveDot');
  const camBtnText = document.getElementById('camBtnText');

  // Telemetry HUD Elements
  const hudHandState = document.getElementById('hudHandState');
  const hudConfidenceVal = document.getElementById('hudConfidenceVal');
  const hudVelocity = document.getElementById('hudVelocity');
  const hudGestureBadge = document.getElementById('hudGestureBadge');
  const hudAngle = document.getElementById('hudAngle');
  const hudProximal = document.getElementById('hudProximal');
  const hudDistal = document.getElementById('hudDistal');
  const feedConfPercent = document.getElementById('feedConfPercent');
  const confProgressFill = document.getElementById('confProgressFill');
  const confProgressCursor = document.getElementById('confProgressCursor');

  // Terminal Elements
  const terminalLog = document.getElementById('terminalLog');
  const selectedCommandDisplay = document.getElementById('selectedCommandDisplay');
  const guideBtn = document.getElementById('guideBtn');
  const guideModal = document.getElementById('guideModal');
  const closeGuideBtn = document.getElementById('closeGuideBtn');
  const modalOkBtn = document.getElementById('modalOkBtn');

  // Mapping Reference Cells
  const gestureCells = {
    'pinch': document.getElementById('cell-pinch'),
    'thumbs-up': document.getElementById('cell-thumbs-up'),
    'palm': document.getElementById('cell-palm'),
    'fist': document.getElementById('cell-fist'),
    'swipe-left': document.getElementById('cell-swipe-left'),
    'swipe-right': document.getElementById('cell-swipe-right'),
  };

  // Status Bar Elements
  const sysStatus = document.getElementById('sysStatus');
  const gestureMode = document.getElementById('gestureMode');
  const activeHand = document.getElementById('activeHand');
  const armFatigue = document.getElementById('armFatigue');

  // --- State Variables ---
  let isWebcamActive = false;
  let isDemoMode = true;
  let cameraInstance = null;
  let handsDetector = null;
  let lastGesture = 'pinch';
  let prevWristPos = { x: 0.5, y: 0.5 };
  let waveformPoints = Array(30).fill(14);
  let demoAngle = 0;
  let fatigueScore = 12;
  let backendWs = null;
  let lastSendTime = 0;

  // --- Audio Feedback (Web Audio API Synthesizer) ---
  const audioCtx = (window.AudioContext || window.webkitAudioContext) ? new (window.AudioContext || window.webkitAudioContext)() : null;

  function playCyberChirp(type = 'select') {
    if (!audioCtx) return;
    if (audioCtx.state === 'suspended') {
      audioCtx.resume();
    }
    try {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.connect(gain);
      gain.connect(audioCtx.destination);

      const now = audioCtx.currentTime;
      if (type === 'select') {
        osc.type = 'sine';
        osc.frequency.setValueAtTime(880, now);
        osc.frequency.exponentialRampToValueAtTime(1760, now + 0.08);
        gain.gain.setValueAtTime(0.06, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.08);
        osc.start(now);
        osc.stop(now + 0.08);
      } else if (type === 'confirm') {
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(587.33, now);
        osc.frequency.setValueAtTime(880, now + 0.06);
        gain.gain.setValueAtTime(0.08, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
        osc.start(now);
        osc.stop(now + 0.14);
      } else if (type === 'alert') {
        osc.type = 'sawtooth';
        osc.frequency.setValueAtTime(440, now);
        osc.frequency.setValueAtTime(330, now + 0.05);
        gain.gain.setValueAtTime(0.05, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.1);
        osc.start(now);
        osc.stop(now + 0.1);
      }
    } catch (e) {
      // Ignore user gesture restrictions
    }
  }

  // --- WebSocket Connection to Python Backend ---
  function initBackendWebSocket() {
    try {
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${protocol}//${window.location.host}/ws/telemetry`;
      backendWs = new WebSocket(wsUrl);

      backendWs.onopen = () => {
        console.log('[VisionAI] Connected to Python Backend WebSocket');
        if (sysStatus) sysStatus.textContent = 'ACTIVE (SYNC)';
      };

      backendWs.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.gesture) {
            setActiveGestureUI(data.gesture, null, false);
            updateTelemetry(
              data.confidence || 0.95,
              data.velocity_mms || 45,
              data.hand_state || 'SYNCED',
              data.metrics?.angle || 78,
              data.active_hand || 'RIGHT'
            );
          }
        } catch (e) {
          console.error('[VisionAI] WS parse error:', e);
        }
      };

      backendWs.onerror = () => {
        // Fall back gracefully to client-side standalone execution
      };

      backendWs.onclose = () => {
        setTimeout(initBackendWebSocket, 5000);
      };
    } catch (e) {
      // Standalone mode
    }
  }

  // --- REST Command Dispatch to Backend ---
  async function dispatchBackendCommand(commandText) {
    try {
      const res = await fetch('/api/terminal/command', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ command: commandText })
      });
      if (res.ok) {
        const data = await res.json();
        if (data.output && data.output.length > 0 && terminalLog) {
          data.output.forEach(line => {
            const el = document.createElement('div');
            el.className = 'term-line prompt-gray';
            el.textContent = line;
            terminalLog.appendChild(el);
          });
          while (terminalLog.children.length > 6) {
            terminalLog.removeChild(terminalLog.children[0]);
          }
          terminalLog.scrollTop = terminalLog.scrollHeight;
        }
      }
    } catch (e) {
      // Backend not running on this port, handled client-side
    }
  }

  // --- Resize Canvas ---
  function resizeCanvas() {
    const rect = canvasElement.parentElement.getBoundingClientRect();
    canvasElement.width = rect.width;
    canvasElement.height = rect.height;
  }
  window.addEventListener('resize', resizeCanvas);
  resizeCanvas();

  // --- Highlight Active Gesture Cell ---
  function setActiveGestureUI(gestureKey, commandText = null, shouldSendBackend = true) {
    if (gestureKey === lastGesture && !commandText) return;
    lastGesture = gestureKey;

    Object.keys(gestureCells).forEach((key) => {
      if (gestureCells[key]) {
        gestureCells[key].classList.toggle('active', key === gestureKey);
      }
    });

    // Update Telemetry Badge
    if (hudGestureBadge) {
      const badgeMap = {
        'pinch': 'PINCH / SELECT',
        'thumbs-up': 'THUMBS UP',
        'palm': 'OPEN PALM',
        'fist': 'FIST / ABORT',
        'swipe-left': 'SWIPE LEFT',
        'swipe-right': 'SWIPE RIGHT',
        'peace': 'OPTION 2',
      };
      hudGestureBadge.textContent = badgeMap[gestureKey] || gestureKey.toUpperCase();
    }

    // Update Terminal Selected Command
    let cmd = commandText;
    if (!cmd) {
      if (gestureKey === 'pinch') cmd = 'GESTURE 2 (SIGNUP)';
      else if (gestureKey === 'thumbs-up') cmd = 'COMMAND CONFIRMED [EXEC]';
      else if (gestureKey === 'palm') cmd = 'OPEN MAIN_MENU.SH';
      else if (gestureKey === 'fist') cmd = 'SESSION_TERMINATED';
      else if (gestureKey === 'swipe-left') cmd = 'GESTURE 1 (LOGIN)';
      else if (gestureKey === 'swipe-right') cmd = 'GESTURE 2 (SIGNUP)';
      else if (gestureKey === 'peace') cmd = 'GESTURE 2 (SIGNUP)';
    }

    if (selectedCommandDisplay && cmd) {
      selectedCommandDisplay.textContent = cmd;
      selectedCommandDisplay.style.transform = 'scale(1.04)';
      setTimeout(() => {
        if (selectedCommandDisplay) selectedCommandDisplay.style.transform = 'scale(1)';
      }, 150);
    }

    // Append to Terminal Log
    if (terminalLog && cmd) {
      const line = document.createElement('div');
      line.className = 'term-line prompt-gray';
      line.textContent = `> ${cmd}`;
      terminalLog.appendChild(line);
      if (terminalLog.children.length > 6) {
        terminalLog.removeChild(terminalLog.children[0]);
      }
      terminalLog.scrollTop = terminalLog.scrollHeight;
    }

    // Optional dispatch to backend REST API
    if (shouldSendBackend && cmd) {
      dispatchBackendCommand(cmd);
    }

    // Sound
    if (gestureKey === 'thumbs-up') playCyberChirp('confirm');
    else if (gestureKey === 'fist') playCyberChirp('alert');
    else playCyberChirp('select');
  }

  // Bind Click Handlers on Reference Sheet Cards
  Object.keys(gestureCells).forEach((key) => {
    const el = gestureCells[key];
    if (el) {
      el.addEventListener('click', () => {
        setActiveGestureUI(key);
      });
    }
  });

  // --- Waveform Mini Graph Drawer ---
  function drawWaveform(newVal) {
    if (!waveCtx || !waveformCanvas) return;
    waveformPoints.push(newVal);
    waveformPoints.shift();

    const w = waveformCanvas.width;
    const h = waveformCanvas.height;
    waveCtx.clearRect(0, 0, w, h);

    // Draw grid line
    waveCtx.strokeStyle = 'rgba(0, 240, 255, 0.15)';
    waveCtx.lineWidth = 1;
    waveCtx.beginPath();
    waveCtx.moveTo(0, h / 2);
    waveCtx.lineTo(w, h / 2);
    waveCtx.stroke();

    // Draw Smooth Wave
    waveCtx.strokeStyle = '#00f0ff';
    waveCtx.lineWidth = 1.5;
    waveCtx.shadowColor = '#00f0ff';
    waveCtx.shadowBlur = 4;
    waveCtx.beginPath();

    const step = w / (waveformPoints.length - 1);
    waveformPoints.forEach((val, i) => {
      const x = i * step;
      const y = Math.max(2, Math.min(h - 2, val));
      if (i === 0) waveCtx.moveTo(x, y);
      else waveCtx.lineTo(x, y);
    });
    waveCtx.stroke();
    waveCtx.shadowBlur = 0;
  }

  // --- Update Telemetry UI ---
  function updateTelemetry(confidence, velocityMm, handState, angle, activeHandStr = 'RIGHT') {
    if (hudConfidenceVal) hudConfidenceVal.textContent = `${(confidence * 100).toFixed(1)}%`;
    if (feedConfPercent) feedConfPercent.textContent = `${Math.round(confidence * 100)}%`;
    if (confProgressFill) confProgressFill.style.width = `${Math.round(confidence * 100)}%`;
    if (confProgressCursor) confProgressCursor.style.left = `${Math.round(confidence * 100)}%`;

    if (hudVelocity) hudVelocity.textContent = `${Math.round(velocityMm)} mm/s`;
    if (hudHandState) hudHandState.textContent = handState;
    if (hudAngle) hudAngle.textContent = `${Math.round(angle)}°`;
    if (activeHand) activeHand.textContent = activeHandStr;

    // Mini fatigue counter simulation
    if (velocityMm > 80) fatigueScore = Math.min(100, fatigueScore + 0.05);
    else fatigueScore = Math.max(5, fatigueScore - 0.02);

    if (armFatigue) {
      if (fatigueScore < 30) armFatigue.textContent = 'LOW';
      else if (fatigueScore < 70) armFatigue.textContent = 'MODERATE';
      else armFatigue.textContent = 'ELEVATED';
    }

    const waveY = 14 + Math.sin(demoAngle * 2) * 8 + (velocityMm / 30);
    drawWaveform(waveY);
  }

  // --- MediaPipe Cyberpunk Hand Skeleton Renderer ---
  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
    [0, 5], [5, 6], [6, 7], [7, 8],       // Index
    [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
    [9, 13], [13, 14], [14, 15], [15, 16],// Ring
    [13, 17], [17, 18], [18, 19], [19, 20],// Pinky
    [0, 17]                               // Palm base
  ];

  const KEY_LABELS = {
    4: 'Thumb Tip',
    8: 'Index Tip',
    5: 'MCP',
    6: 'PIP',
    7: 'DIP',
    0: 'Wrist',
    12: 'Middle Tip'
  };

  function renderCyberpunkHand(landmarks, w, h) {
    canvasCtx.save();

    // 1. Draw Glow Connections
    canvasCtx.strokeStyle = 'rgba(0, 240, 255, 0.7)';
    canvasCtx.lineWidth = 2.5;
    canvasCtx.shadowColor = '#00f0ff';
    canvasCtx.shadowBlur = 10;
    canvasCtx.lineCap = 'round';

    HAND_CONNECTIONS.forEach(([startIdx, endIdx]) => {
      const p1 = landmarks[startIdx];
      const p2 = landmarks[endIdx];
      if (p1 && p2) {
        canvasCtx.beginPath();
        canvasCtx.moveTo(p1.x * w, p1.y * h);
        canvasCtx.lineTo(p2.x * w, p2.y * h);
        canvasCtx.stroke();
      }
    });

    // 2. Draw Translucent Palm Wireframe Mesh
    canvasCtx.fillStyle = 'rgba(0, 240, 255, 0.06)';
    canvasCtx.beginPath();
    [0, 5, 9, 13, 17].forEach((idx, i) => {
      const p = landmarks[idx];
      if (p) {
        if (i === 0) canvasCtx.moveTo(p.x * w, p.y * h);
        else canvasCtx.lineTo(p.x * w, p.y * h);
      }
    });
    canvasCtx.closePath();
    canvasCtx.fill();

    // 3. Draw Joint Circles & Sci-Fi Crosshairs
    landmarks.forEach((p, idx) => {
      const px = p.x * w;
      const py = p.y * h;

      canvasCtx.shadowBlur = 6;
      canvasCtx.fillStyle = '#0a101d';
      canvasCtx.strokeStyle = '#00f0ff';
      canvasCtx.lineWidth = 1.5;

      const radius = (idx === 4 || idx === 8 || idx === 12) ? 5.5 : 3.5;
      canvasCtx.beginPath();
      canvasCtx.arc(px, py, radius, 0, Math.PI * 2);
      canvasCtx.fill();
      canvasCtx.stroke();

      canvasCtx.fillStyle = '#ffffff';
      canvasCtx.beginPath();
      canvasCtx.arc(px, py, 1.5, 0, Math.PI * 2);
      canvasCtx.fill();

      // Render Label for key joints
      if (KEY_LABELS[idx]) {
        canvasCtx.shadowBlur = 0;
        canvasCtx.font = '9px "Share Tech Mono", monospace';
        canvasCtx.fillStyle = '#7ce8ff';

        const labelOffset = (idx === 4) ? { x: -55, y: -8 } : { x: 10, y: -6 };
        canvasCtx.fillText(KEY_LABELS[idx], px + labelOffset.x, py + labelOffset.y);
      }
    });

    canvasCtx.restore();
  }

  // --- Gesture Classifier from MediaPipe Landmarks ---
  function classifyHandLandmarks(landmarks) {
    if (!landmarks || landmarks.length < 21) return 'none';

    const thumbTip = landmarks[4];
    const indexTip = landmarks[8];
    const middleTip = landmarks[12];
    const ringTip = landmarks[16];
    const pinkyTip = landmarks[20];

    const thumbPip = landmarks[2];
    const indexPip = landmarks[6];
    const middlePip = landmarks[10];
    const ringPip = landmarks[14];
    const pinkyPip = landmarks[18];

    const indexExtended = indexTip.y < indexPip.y;
    const middleExtended = middleTip.y < middlePip.y;
    const ringExtended = ringTip.y < ringPip.y;
    const pinkyExtended = pinkyTip.y < pinkyPip.y;

    const pinchDist = Math.hypot(thumbTip.x - indexTip.x, thumbTip.y - indexTip.y);

    if (pinchDist < 0.08) return 'pinch';
    if (thumbTip.y < thumbPip.y && !indexExtended && !middleExtended && !ringExtended && !pinkyExtended) return 'thumbs-up';
    if (!indexExtended && !middleExtended && !ringExtended && !pinkyExtended) return 'fist';
    if (indexExtended && middleExtended && ringExtended && pinkyExtended) return 'palm';
    if (indexExtended && middleExtended && !ringExtended && !pinkyExtended) return 'peace';
    if (indexExtended && !middleExtended && !ringExtended && !pinkyExtended) {
      if (indexTip.x < landmarks[0].x) return 'swipe-left';
      return 'swipe-right';
    }

    return 'pinch';
  }

  // --- MediaPipe Detection Callback ---
  function onResults(results) {
    if (!canvasCtx) return;
    const w = canvasElement.width;
    const h = canvasElement.height;

    canvasCtx.clearRect(0, 0, w, h);

    if (results.image && isWebcamActive) {
      canvasCtx.save();
      canvasCtx.translate(w, 0);
      canvasCtx.scale(-1, 1);
      canvasCtx.drawImage(results.image, 0, 0, w, h);
      
      canvasCtx.fillStyle = 'rgba(6, 12, 24, 0.45)';
      canvasCtx.fillRect(0, 0, w, h);
      canvasCtx.restore();
    }

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
      const landmarks = results.multiHandLandmarks[0];
      const handedness = (results.multiHandedness && results.multiHandedness[0]?.label) || 'Right';
      
      const mirroredLandmarks = landmarks.map(pt => ({
        x: 1 - pt.x,
        y: pt.y,
        z: pt.z
      }));

      // Render Cyberpunk Skeleton
      renderCyberpunkHand(mirroredLandmarks, w, h);

      // Classify gesture
      const detected = classifyHandLandmarks(mirroredLandmarks);
      setActiveGestureUI(detected);

      // Stream to Backend WebSocket (throttled ~10 Hz)
      const now = performance.now();
      if (backendWs && backendWs.readyState === WebSocket.OPEN && (now - lastSendTime > 90)) {
        lastSendTime = now;
        backendWs.send(JSON.stringify({
          landmarks: mirroredLandmarks,
          handedness: handedness
        }));
      }

      // Calculate wrist velocity
      const wrist = mirroredLandmarks[0];
      const dx = (wrist.x - prevWristPos.x) * 1000;
      const dy = (wrist.y - prevWristPos.y) * 1000;
      const vel = Math.hypot(dx, dy) * 1.8;
      prevWristPos = wrist;

      const stateStr = (detected === 'fist') ? 'CLOSED/FIST' : (detected === 'pinch') ? 'PINCH/FLEXED' : 'OPEN/FLEXED';
      updateTelemetry(0.96 + Math.random() * 0.038, vel, stateStr, 76 + (mirroredLandmarks[8].y * 20), handedness.toUpperCase());
    } else if (isWebcamActive) {
      if (hudHandState) hudHandState.textContent = 'SEARCHING...';
      if (hudConfidenceVal) hudConfidenceVal.textContent = '0.0%';
    }
  }

  // --- Realistic Cinematic Demo Engine (Sinusoidal Kinematics) ---
  function runDemoSimulation() {
    if (isWebcamActive) return;

    demoAngle += 0.035;
    const w = canvasElement.width;
    const h = canvasElement.height;

    canvasCtx.clearRect(0, 0, w, h);

    // Draw background cyber grid & vignette
    canvasCtx.fillStyle = '#06080e';
    canvasCtx.fillRect(0, 0, w, h);

    canvasCtx.strokeStyle = 'rgba(0, 240, 255, 0.08)';
    canvasCtx.lineWidth = 1;
    for (let x = 0; x < w; x += 32) {
      canvasCtx.beginPath();
      canvasCtx.moveTo(x, 0);
      canvasCtx.lineTo(x, h);
      canvasCtx.stroke();
    }
    for (let y = 0; y < h; y += 28) {
      canvasCtx.beginPath();
      canvasCtx.moveTo(0, y);
      canvasCtx.lineTo(w, y);
      canvasCtx.stroke();
    }

    // Generate Synthesized Cyber Hand Landmarks
    const centerX = 0.58 + Math.sin(demoAngle * 0.7) * 0.04;
    const centerY = 0.52 + Math.cos(demoAngle * 0.9) * 0.03;

    const cycleTime = (demoAngle % (Math.PI * 6));
    let gestureType = 'pinch';
    let pinchFactor = Math.abs(Math.sin(demoAngle * 1.5));

    if (cycleTime < Math.PI * 1.2) gestureType = 'pinch';
    else if (cycleTime < Math.PI * 2.4) gestureType = 'thumbs-up';
    else if (cycleTime < Math.PI * 3.6) gestureType = 'palm';
    else if (cycleTime < Math.PI * 4.8) gestureType = 'swipe-right';
    else gestureType = 'fist';

    const landmarks = [];
    const wrist = { x: centerX + 0.18, y: centerY + 0.28, z: 0 };
    landmarks[0] = wrist;

    const isFist = gestureType === 'fist';
    const isThumbUp = gestureType === 'thumbs-up';
    const isPinch = gestureType === 'pinch';

    // Thumb (1,2,3,4)
    landmarks[1] = { x: wrist.x - 0.05, y: wrist.y - 0.06, z: 0 };
    landmarks[2] = { x: wrist.x - 0.09, y: wrist.y - 0.12, z: 0 };
    landmarks[3] = { x: wrist.x - 0.13, y: wrist.y - 0.16, z: 0 };
    if (isThumbUp) landmarks[4] = { x: wrist.x - 0.14, y: wrist.y - 0.28, z: 0 };
    else if (isPinch) landmarks[4] = { x: centerX - 0.05 + (pinchFactor * 0.03), y: centerY - 0.06 + (pinchFactor * 0.02), z: 0 };
    else landmarks[4] = { x: wrist.x - 0.18, y: wrist.y - 0.18, z: 0 };

    // Index (5,6,7,8)
    landmarks[5] = { x: centerX + 0.03, y: centerY + 0.06, z: 0 };
    if (isPinch) {
      landmarks[6] = { x: centerX - 0.01, y: centerY + 0.01, z: 0 };
      landmarks[7] = { x: centerX - 0.04, y: centerY - 0.03, z: 0 };
      landmarks[8] = { x: centerX - 0.06 + (pinchFactor * 0.03), y: centerY - 0.06 + (pinchFactor * 0.02), z: 0 };
    } else if (isFist || isThumbUp) {
      landmarks[6] = { x: centerX + 0.02, y: centerY + 0.03, z: 0 };
      landmarks[7] = { x: centerX + 0.01, y: centerY + 0.01, z: 0 };
      landmarks[8] = { x: centerX + 0.01, y: centerY - 0.01, z: 0 };
    } else {
      landmarks[6] = { x: centerX - 0.04, y: centerY - 0.03, z: 0 };
      landmarks[7] = { x: centerX - 0.10, y: centerY - 0.11, z: 0 };
      landmarks[8] = { x: centerX - 0.16, y: centerY - 0.18, z: 0 };
    }

    // Middle (9,10,11,12)
    landmarks[9] = { x: centerX + 0.06, y: centerY + 0.08, z: 0 };
    if (isFist || isThumbUp) {
      landmarks[10] = { x: centerX + 0.05, y: centerY + 0.04, z: 0 };
      landmarks[11] = { x: centerX + 0.04, y: centerY + 0.02, z: 0 };
      landmarks[12] = { x: centerX + 0.04, y: centerY + 0.00, z: 0 };
    } else {
      landmarks[10] = { x: centerX + 0.01, y: centerY - 0.03, z: 0 };
      landmarks[11] = { x: centerX - 0.06, y: centerY - 0.12, z: 0 };
      landmarks[12] = { x: centerX - 0.12, y: centerY - 0.20, z: 0 };
    }

    // Ring (13,14,15,16)
    landmarks[13] = { x: centerX + 0.09, y: centerY + 0.12, z: 0 };
    if (isFist || isThumbUp || isPinch) {
      landmarks[14] = { x: centerX + 0.08, y: centerY + 0.07, z: 0 };
      landmarks[15] = { x: centerX + 0.07, y: centerY + 0.05, z: 0 };
      landmarks[16] = { x: centerX + 0.06, y: centerY + 0.03, z: 0 };
    } else {
      landmarks[14] = { x: centerX + 0.04, y: centerY + 0.01, z: 0 };
      landmarks[15] = { x: centerX - 0.02, y: centerY - 0.08, z: 0 };
      landmarks[16] = { x: centerX - 0.07, y: centerY - 0.16, z: 0 };
    }

    // Pinky (17,18,19,20)
    landmarks[17] = { x: centerX + 0.12, y: centerY + 0.16, z: 0 };
    if (isFist || isThumbUp || isPinch) {
      landmarks[18] = { x: centerX + 0.11, y: centerY + 0.12, z: 0 };
      landmarks[19] = { x: centerX + 0.10, y: centerY + 0.09, z: 0 };
      landmarks[20] = { x: centerX + 0.09, y: centerY + 0.07, z: 0 };
    } else {
      landmarks[18] = { x: centerX + 0.08, y: centerY + 0.05, z: 0 };
      landmarks[19] = { x: centerX + 0.03, y: centerY - 0.04, z: 0 };
      landmarks[20] = { x: centerX - 0.02, y: centerY - 0.12, z: 0 };
    }

    // Render Hand
    renderCyberpunkHand(landmarks, w, h);

    // Sync Telemetry & UI
    const handStateName = isFist ? 'CLOSED/FIST' : (isPinch ? 'OPEN/FLEXED' : 'OPEN/EXTENDED');
    const velocityVal = 38 + Math.abs(Math.sin(demoAngle * 2)) * 24;
    updateTelemetry(0.88 + Math.sin(demoAngle) * 0.08, velocityVal, handStateName, 78 + Math.sin(demoAngle) * 6, 'RIGHT');

    setActiveGestureUI(gestureType, null, false);

    requestAnimationFrame(runDemoSimulation);
  }

  // --- Initialize MediaPipe Detector ---
  function initMediaPipe() {
    if (window.Hands) {
      handsDetector = new window.Hands({
        locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
      });

      handsDetector.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.7,
        minTrackingConfidence: 0.6
      });

      handsDetector.onResults(onResults);
    }
  }

  // --- Toggle Webcam Stream ---
  async function toggleWebcam() {
    if (isWebcamActive) {
      if (cameraInstance) {
        await cameraInstance.stop();
        cameraInstance = null;
      }
      isWebcamActive = false;
      isDemoMode = true;
      if (liveDot) liveDot.classList.remove('pulse');
      if (camBtnText) camBtnText.textContent = 'DEMO FEED';
      if (sysStatus) sysStatus.textContent = 'SIMULATION';
      runDemoSimulation();
      return;
    }

    try {
      if (!handsDetector) initMediaPipe();

      if (window.Camera && videoElement && handsDetector) {
        cameraInstance = new window.Camera(videoElement, {
          onFrame: async () => {
            if (isWebcamActive && handsDetector) {
              await handsDetector.send({ image: videoElement });
            }
          },
          width: 640,
          height: 480
        });

        await cameraInstance.start();
        isWebcamActive = true;
        isDemoMode = false;
        if (liveDot) liveDot.classList.add('pulse');
        if (camBtnText) camBtnText.textContent = 'LIVE WEBCAM';
        if (sysStatus) sysStatus.textContent = 'ACTIVE';
        playCyberChirp('confirm');
      } else {
        throw new Error('Camera utility not ready');
      }
    } catch (err) {
      console.warn('Webcam initialization fallback to demo mode:', err);
      alert('Camera access not available in this context. Running futuristic simulation engine!');
      isWebcamActive = false;
      isDemoMode = true;
      runDemoSimulation();
    }
  }

  if (toggleCamBtn) {
    toggleCamBtn.addEventListener('click', toggleWebcam);
  }

  // --- Modal Guide Handlers ---
  if (guideBtn) {
    guideBtn.addEventListener('click', () => {
      if (guideModal) guideModal.style.display = 'flex';
      playCyberChirp('select');
    });
  }

  if (closeGuideBtn) {
    closeGuideBtn.addEventListener('click', () => {
      if (guideModal) guideModal.style.display = 'none';
    });
  }

  if (modalOkBtn) {
    modalOkBtn.addEventListener('click', () => {
      if (guideModal) guideModal.style.display = 'none';
      playCyberChirp('confirm');
    });
  }

  if (guideModal) {
    guideModal.addEventListener('click', (e) => {
      if (e.target === guideModal) {
        guideModal.style.display = 'none';
      }
    });
  }

  // Keyboard Shortcuts for presentation/testing
  window.addEventListener('keydown', (e) => {
    if (e.key === '1') setActiveGestureUI('pinch', 'GESTURE 1 (LOGIN)');
    else if (e.key === '2') setActiveGestureUI('pinch', 'GESTURE 2 (SIGNUP)');
    else if (e.key === 'Enter') setActiveGestureUI('thumbs-up', 'COMMAND CONFIRMED [EXEC]');
    else if (e.key === 'Escape') setActiveGestureUI('fist', 'EMERGENCY_ABORT()');
    else if (e.key === 'ArrowLeft') setActiveGestureUI('swipe-left', 'NAVIGATE PREV');
    else if (e.key === 'ArrowRight') setActiveGestureUI('swipe-right', 'NAVIGATE NEXT');
    else if (e.key === 'm' || e.key === 'M') setActiveGestureUI('palm', 'OPEN MAIN_MENU');
  });

  // Start initialization
  initMediaPipe();
  initBackendWebSocket();
  runDemoSimulation();

})();
