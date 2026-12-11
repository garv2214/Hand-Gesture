/**
 * VisionAI | Drawn Shapes Vault & Interactive 360° 3D Hologram Dashboard (dashboard.js)
 * Live-synced with the Air-Canvas Finger Studio via BroadcastChannel, LocalStorage & FastAPI WebSocket
 */

(function () {
  'use strict';

  const ShapesAPI = window.VisionAIShapes;
  const rootHtml = document.documentElement;

  function refreshIcons() {
    if (window.lucide) window.lucide.createIcons();
  }
  refreshIcons();

  // --- DOM Elements ---
  const dashNavCount = document.getElementById('dashNavCount');
  const dashSyncStatus = document.getElementById('dashSyncStatus');
  const themeSwatches = document.querySelectorAll('.theme-swatch');

  const kpiTotalCount = document.getElementById('kpiTotalCount');
  const kpi3dCount = document.getElementById('kpi3dCount');
  const kpiAvgConf = document.getElementById('kpiAvgConf');
  const kpiTotalStrokes = document.getElementById('kpiTotalStrokes');

  const filterPills = document.querySelectorAll('.filter-pill');
  const toggleRenderModeBtn = document.getElementById('toggleRenderModeBtn');
  const renderModeLabel = document.getElementById('renderModeLabel');
  const seedDemoShapesBtn = document.getElementById('seedDemoShapesBtn');
  const exportVaultBtn = document.getElementById('exportVaultBtn');
  const clearVaultBtn = document.getElementById('clearVaultBtn');
  const vaultGalleryGrid = document.getElementById('vaultGalleryGrid');

  // 3D Inspector Dialog
  const inspectorModal = document.getElementById('inspectorModal');
  const inspectorTitle = document.getElementById('inspectorTitle');
  const inspectorCanvas = document.getElementById('inspectorCanvas');
  const inspectorCtx = inspectorCanvas ? inspectorCanvas.getContext('2d') : null;
  const inspectorStatsText = document.getElementById('inspectorStatsText');
  const inspectorCreatedText = document.getElementById('inspectorCreatedText');
  const inspectorMakeCubeBtn = document.getElementById('inspectorMakeCubeBtn');
  const inspectorDownloadPngBtn = document.getElementById('inspectorDownloadPngBtn');
  const inspectorDeleteBtn = document.getElementById('inspectorDeleteBtn');

  // --- State ---
  let allShapes = [];
  let activeFilter = 'all';
  // Render modes: 'both' (Hologram + faint finger trace), 'hologram' (Clean 3D/2D only), 'raw' (Raw finger strokes only)
  const RENDER_MODES = [
    { key: 'both', label: 'VIEW: HOLOGRAM + TRACE' },
    { key: 'hologram', label: 'VIEW: CLEAN HOLOGRAM' },
    { key: 'raw', label: 'VIEW: RAW FINGER INK' },
  ];
  let renderModeIdx = 0;

  let cardRenderEntries = [];
  let globalYaw = 0.55;

  // Inspector interactive rotation state
  let inspectedItem = null;
  let inspYaw = 0.62;
  let inspPitch = 0.38;
  let isDraggingInspector = false;
  let dragPrev = { x: 0, y: 0 };

  // --- Theme Persistence ---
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
  }

  try {
    const savedTheme = localStorage.getItem('visionai_theme');
    if (savedTheme && ['cyan', 'emerald', 'amber', 'violet'].includes(savedTheme)) {
      applyTheme(savedTheme);
    }
  } catch (_) {}

  themeSwatches.forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.dataset.themeTarget) applyTheme(btn.dataset.themeTarget);
    });
  });

  // --- Format Relative / Readable Timestamp ---
  function formatTime(isoStr) {
    if (!isoStr) return 'Just now';
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return 'Recent';
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }

  // --- Update Analytics KPIs ---
  function updateKpis(items) {
    const total = items.length;
    const count3d = items.filter((it) => it.is_3d || ShapesAPI.IS_3D.has(it.shape)).length;
    const avgConf = total
      ? Math.round((items.reduce((acc, it) => acc + (it.confidence || 0.92), 0) / total) * 100)
      : 0;
    const totalStrokes = items.reduce(
      (acc, it) => acc + (it.stroke_count || (it.strokes ? it.strokes.length : 1)),
      0
    );

    if (dashNavCount) dashNavCount.textContent = String(total);
    if (kpiTotalCount) kpiTotalCount.textContent = String(total);
    if (kpi3dCount) kpi3dCount.textContent = String(count3d);
    if (kpiAvgConf) kpiAvgConf.textContent = `${avgConf}%`;
    if (kpiTotalStrokes) kpiTotalStrokes.textContent = String(totalStrokes);
  }

  // --- Filter & Build Gallery DOM ---
  function getFilteredItems() {
    if (activeFilter === 'all') return allShapes;
    if (activeFilter === '2d') {
      return allShapes.filter((it) => !it.is_3d && !ShapesAPI.IS_3D.has(it.shape));
    }
    return allShapes.filter((it) => it.shape === activeFilter);
  }

  function rebuildGallery() {
    if (!vaultGalleryGrid) return;
    vaultGalleryGrid.innerHTML = '';
    cardRenderEntries = [];

    const filtered = getFilteredItems();

    if (!filtered.length) {
      const empty = document.createElement('div');
      empty.className = 'empty-vault-box';

      const h2 = document.createElement('h2');
      h2.textContent = allShapes.length
        ? 'NO SHAPES MATCH CURRENT FILTER'
        : 'YOUR DRAWN SHAPES VAULT IS READY';

      const p = document.createElement('p');
      p.textContent = allShapes.length
        ? 'Switch the category filter above to view your other recognized creations.'
        : 'Draw a 3D Cube, Pyramid, Circle, Triangle, or Star using your index finger in the Air Draw Studio (or click "+ Sample 3D Cube" above to preview a 3D hologram right away).';

      const cta = document.createElement('a');
      cta.href = 'index.html';
      cta.className = 'primary-cam-btn';
      cta.style.textDecoration = 'none';
      cta.textContent = 'OPEN AIR DRAW STUDIO';

      empty.append(h2, p, cta);
      vaultGalleryGrid.appendChild(empty);
      return;
    }

    filtered.forEach((item, idx) => {
      const card = document.createElement('article');
      card.className = 'vault-shape-card';

      const stage = document.createElement('div');
      stage.className = 'vault-card-stage';
      stage.addEventListener('click', () => openInspector(item));

      const cv = document.createElement('canvas');
      cv.className = 'vault-card-canvas';
      cv.width = 360;
      cv.height = 270;

      const badge3d = document.createElement('span');
      badge3d.className = 'card-3d-badge';
      badge3d.textContent = item.is_3d || ShapesAPI.IS_3D.has(item.shape) ? '3D HOLOGRAM' : '2D VECTOR';

      const badgeConf = document.createElement('span');
      badgeConf.className = 'card-conf-badge';
      badgeConf.textContent = `${Math.round((item.confidence || 0.92) * 100)}% MATCH`;

      stage.append(cv, badge3d, badgeConf);

      const body = document.createElement('div');
      body.className = 'vault-card-body';

      const titleRow = document.createElement('div');
      titleRow.className = 'vault-card-title-row';

      const title = document.createElement('h2');
      title.className = 'vault-card-title';
      title.textContent = item.label || '3D CUBE';

      const timeEl = document.createElement('span');
      timeEl.className = 'vault-card-time';
      timeEl.textContent = formatTime(item.created_at);
      titleRow.append(title, timeEl);

      const stats = document.createElement('div');
      stats.className = 'vault-card-stats';
      const strokeCnt = item.stroke_count || (item.strokes ? item.strokes.length : 1);
      stats.textContent = `${strokeCnt} Stroke${strokeCnt > 1 ? 's' : ''} • ${item.segment_count || 6} Edges`;

      const actions = document.createElement('div');
      actions.className = 'vault-card-actions';

      const inspectBtn = document.createElement('button');
      inspectBtn.type = 'button';
      inspectBtn.className = 'air-btn primary';
      inspectBtn.textContent = 'INSPECT 3D';
      inspectBtn.addEventListener('click', () => openInspector(item));

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'air-btn danger';
      delBtn.textContent = 'DELETE';
      delBtn.addEventListener('click', async () => {
        await ShapesAPI.deleteShapeFromVault(item.id);
      });

      actions.append(inspectBtn, delBtn);
      body.append(titleRow, stats, actions);
      card.append(stage, body);
      vaultGalleryGrid.appendChild(card);

      cardRenderEntries.push({
        canvas: cv,
        ctx: cv.getContext('2d'),
        item,
        phaseOffset: idx * 0.55,
      });
    });
  }

  function applyItemsUpdate(items) {
    allShapes = Array.isArray(items) ? items : [];
    updateKpis(allShapes);
    rebuildGallery();
  }

  // --- Continuous 60 FPS Animation Loop for 3D Hologram Cards & Inspector ---
  function renderDashboardFrame() {
    globalYaw += 0.014;
    const mode = RENDER_MODES[renderModeIdx].key;

    for (const entry of cardRenderEntries) {
      const { canvas, ctx, item, phaseOffset } = entry;
      if (!ctx) continue;
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      if (mode === 'both' || mode === 'raw') {
        ShapesAPI.drawRawStrokesOverlay(
          ctx,
          item.strokes,
          w,
          h,
          item.color || '#00f0ff',
          mode === 'raw' ? 0.95 : 0.22,
          mode === 'raw' ? 3.2 : 1.8
        );
      }

      if (mode === 'both' || mode === 'hologram') {
        ShapesAPI.renderHologramShape(
          ctx,
          item,
          { x: 24, y: 18, width: w - 48, height: h - 36 },
          globalYaw + phaseOffset,
          0.38
        );
      }
    }

    // Render Interactive 360° 3D Inspector if open
    if (inspectorModal?.open && inspectedItem && inspectorCtx && inspectorCanvas) {
      if (!isDraggingInspector) {
        inspYaw += 0.008;
      }
      const iw = inspectorCanvas.width;
      const ih = inspectorCanvas.height;
      inspectorCtx.clearRect(0, 0, iw, ih);

      if (mode !== 'hologram') {
        ShapesAPI.drawRawStrokesOverlay(inspectorCtx, inspectedItem.strokes, iw, ih, inspectedItem.color, 0.20, 2);
      }
      ShapesAPI.renderHologramShape(
        inspectorCtx,
        inspectedItem,
        { x: 40, y: 24, width: iw - 80, height: ih - 56 },
        inspYaw,
        inspPitch,
        { showLabel: true, canvasHeight: ih }
      );
    }

    requestAnimationFrame(renderDashboardFrame);
  }

  // --- Interactive 3D Inspector Modal ---
  function openInspector(item) {
    if (!inspectorModal || !item) return;
    inspectedItem = item;
    inspYaw = 0.62;
    inspPitch = 0.38;

    if (inspectorTitle) inspectorTitle.textContent = `${item.label || 'SHAPE'} — 3D HOLOGRAM INSPECTOR`;
    if (inspectorStatsText) {
      const conf = Math.round((item.confidence || 0.94) * 100);
      const strokes = item.stroke_count || (item.strokes ? item.strokes.length : 1);
      inspectorStatsText.textContent = `Confidence: ${conf}% • Finger Strokes: ${strokes} • Mode: ${item.is_3d ? '3D Perspective' : '2D Blueprint'}`;
    }
    if (inspectorCreatedText) {
      inspectorCreatedText.textContent = `Captured: ${formatTime(item.created_at)}`;
    }
    if (inspectorMakeCubeBtn) {
      inspectorMakeCubeBtn.hidden = item.shape === 'cube';
    }

    inspectorModal.showModal();
  }

  // Drag-to-spin 3D pitch & yaw on inspector stage
  if (inspectorCanvas) {
    inspectorCanvas.addEventListener('pointerdown', (ev) => {
      isDraggingInspector = true;
      dragPrev = { x: ev.clientX, y: ev.clientY };
      inspectorCanvas.setPointerCapture(ev.pointerId);
    });

    inspectorCanvas.addEventListener('pointermove', (ev) => {
      if (!isDraggingInspector) return;
      const dx = ev.clientX - dragPrev.x;
      const dy = ev.clientY - dragPrev.y;
      dragPrev = { x: ev.clientX, y: ev.clientY };
      inspYaw += dx * 0.011;
      inspPitch = Math.max(-1.2, Math.min(1.2, inspPitch + dy * 0.011));
    });

    const endDrag = (ev) => {
      isDraggingInspector = false;
      try {
        inspectorCanvas.releasePointerCapture(ev.pointerId);
      } catch (_) {}
    };
    inspectorCanvas.addEventListener('pointerup', endDrag);
    inspectorCanvas.addEventListener('pointercancel', endDrag);
  }

  inspectorMakeCubeBtn?.addEventListener('click', async () => {
    if (!inspectedItem) return;
    const upgraded = {
      ...inspectedItem,
      shape: 'cube',
      label: '3D CUBE',
      is_3d: true,
      confidence: Math.max(0.95, inspectedItem.confidence || 0.95),
    };
    inspectedItem = upgraded;
    await ShapesAPI.saveShapeToVault(upgraded);
    if (inspectorTitle) inspectorTitle.textContent = '3D CUBE — 3D HOLOGRAM INSPECTOR';
    inspectorMakeCubeBtn.hidden = true;
  });

  inspectorDownloadPngBtn?.addEventListener('click', () => {
    if (!inspectorCanvas || !inspectedItem) return;
    const link = document.createElement('a');
    link.download = `visionai-${inspectedItem.shape || 'shape'}-${Date.now()}.png`;
    link.href = inspectorCanvas.toDataURL('image/png');
    link.click();
  });

  inspectorDeleteBtn?.addEventListener('click', async () => {
    if (!inspectedItem) return;
    const id = inspectedItem.id;
    inspectorModal?.close();
    inspectedItem = null;
    await ShapesAPI.deleteShapeFromVault(id);
  });

  // Mandatory light-dismiss fallback for browsers without native closedby="any"
  if (inspectorModal && !('closedBy' in HTMLDialogElement.prototype)) {
    inspectorModal.addEventListener('click', (event) => {
      if (event.target !== inspectorModal) return;
      const rect = inspectorModal.getBoundingClientRect();
      const inside =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!inside) inspectorModal.close();
    });
  }

  // --- Toolbar Actions ---
  filterPills.forEach((pill) => {
    pill.addEventListener('click', () => {
      filterPills.forEach((p) => p.classList.remove('active'));
      pill.classList.add('active');
      activeFilter = pill.dataset.filter || 'all';
      rebuildGallery();
    });
  });

  toggleRenderModeBtn?.addEventListener('click', () => {
    renderModeIdx = (renderModeIdx + 1) % RENDER_MODES.length;
    if (renderModeLabel) renderModeLabel.textContent = RENDER_MODES[renderModeIdx].label;
  });

  seedDemoShapesBtn?.addEventListener('click', async () => {
    const strokes = ShapesAPI.generatePresetStrokes('cube');
    const recognized = ShapesAPI.recognizeStrokes(strokes, true);
    const colors = ['#00f0ff', '#00ffa3', '#ffb020', '#c084fc'];
    const color = colors[allShapes.length % colors.length];
    await ShapesAPI.saveShapeToVault({
      ...recognized,
      shape: 'cube',
      label: '3D CUBE',
      is_3d: true,
      color,
      strokes,
      source: 'sample-generator',
    });
  });

  exportVaultBtn?.addEventListener('click', () => {
    const blob = new Blob([JSON.stringify(allShapes, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `visionai-shapes-vault-${Date.now()}.json`;
    link.click();
    URL.revokeObjectURL(url);
  });

  clearVaultBtn?.addEventListener('click', async () => {
    await ShapesAPI.clearVault();
  });

  // --- FastAPI Live WebSocket Push Listener (/ws/shapes) ---
  function connectDashboardWebSocket() {
    if (!window.location.host) return;
    try {
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const ws = new WebSocket(`${protocol}//${window.location.host}/ws/shapes`);
      ws.onopen = () => {
        if (dashSyncStatus) dashSyncStatus.textContent = 'WS LIVE SYNC';
      };
      ws.onmessage = () => {
        ShapesAPI.syncFromBackend();
      };
      ws.onclose = () => {
        setTimeout(connectDashboardWebSocket, 6000);
      };
    } catch (_) {}
  }

  // --- Boot Dashboard ---
  if (ShapesAPI) {
    ShapesAPI.subscribeVault((items) => applyItemsUpdate(items));
    applyItemsUpdate(ShapesAPI.readLocalVault());
    ShapesAPI.syncFromBackend().then((items) => {
      applyItemsUpdate(items);
      // Open deep-linked shape in 3D Inspector if hash present (#shp_...)
      const hashId = decodeURIComponent((window.location.hash || '').replace(/^#/, ''));
      if (hashId) {
        const target = items.find((x) => x.id === hashId);
        if (target) openInspector(target);
      }
    });
  }

  connectDashboardWebSocket();
  renderDashboardFrame();
})();
