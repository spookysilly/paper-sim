// Papel Official Landing Page & Interactive Physical Print Explainer
// Architecture:
//   - Full-sheet WebGL2 canvas (`preserveDrawingBuffer: true`) lives INSIDE normal document flow
//   - Scrolling runs 100% natively on iOS Core Animation at locked 120 FPS (0 JS, 0 rAF, 0 WebGL!)
//   - Slider & Split-Wipe drags use `gl.scissor` on the visible viewport slice during drag,
//     followed by 1 full-sheet draw on `pointerup` so off-screen regions stay 100% fresh
//   - Native CSS `caret-color` renders the blinking cursor with 0 JS / 0 WebGL

(function () {
  'use strict';

  const { PRESS_VS, PRESS_FS, PRESS_MODES, srgbToLinRgb } = window.PAPEL_SHADER;

  const SLIDER_DEFS = [
    { key: 'deboss',          label: 'Letterpress Deboss', min: 0.0,  max: 1.6,   step: 0.05, fmt: (v) => v.toFixed(2) },
    { key: 'misreg_px',       label: 'Plate / Drum Drift', min: 0.0,  max: 6.0,   step: 0.1,  fmt: (v) => `${v.toFixed(1)} px` },
    { key: 'lpi',             label: 'Screen Ruling',      min: 28,   max: 140,   step: 2,    fmt: (v) => `${Math.round(v)} lpi` },
    { key: 'grain',           label: 'Ink Grain & Tooth',  min: 0.0,  max: 1.1,   step: 0.02, fmt: (v) => v.toFixed(2) },
    { key: 'light_angle_deg', label: 'Raking Light Angle', min: 0,    max: 360,   step: 5,    fmt: (v) => `${Math.round(v)}°` },
    { key: 'paper_strength',  label: 'Paper Substrate',    min: 0.0,  max: 1.5,   step: 0.05, fmt: (v) => v.toFixed(2) },
  ];

  const FONT_SANS = '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", system-ui, sans-serif';
  const FONT_DISP = '-apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", system-ui, sans-serif';
  const FONT_MONO = 'ui-monospace, "SF Mono", Menlo, Monaco, monospace';

  const INK_DARK = '#111114';
  const INK_MID = '#3f3f46';
  const INK_SOFT = '#71717a';
  const ACCENT_RED = '#dc2626';
  const RULE = '#18181b';
  const SUBTLE_PRESS = '#e4e4e7';

  function normalizeMode(raw) {
    const k = String(raw || '').trim().toLowerCase();
    if (k === 'riso' || k === 'risograph') return 'riso';
    if (k === 'cmyk' || k === 'comic' || k === 'offset') return 'cmyk';
    if (k === 'xerox' || k === 'photocopy') return 'xerox';
    if (k === 'thermal' || k === 'receipt') return 'thermal';
    if (k === 'digital' || k === 'off') return 'digital';
    return 'letterpress';
  }

  const qs = new URLSearchParams(window.location.search);
  const initialMode = normalizeMode(qs.get('mode'));
  const rawSplit = parseFloat(qs.get('split') || '0');
  const initialSplit = Number.isFinite(rawSplit) ? Math.max(0, Math.min(0.95, rawSplit)) : 0;

  function cloneUniforms(modeKey) {
    const p = PRESS_MODES[modeKey].uniforms;
    return {
      lpi: p.lpi,
      dot_gain: p.dot_gain,
      misreg_px: p.misreg_px,
      deboss: p.deboss,
      light_angle_deg: p.light_angle_deg,
      grain: p.grain,
      contrast: p.contrast,
      speckle: p.speckle,
      paper_strength: p.paper_strength,
      vignette: p.vignette,
      ink1: p.ink1.slice(),
      ink2: p.ink2.slice(),
      ink1_lin: srgbToLinRgb(p.ink1),
      ink2_lin: srgbToLinRgb(p.ink2),
      dpi: p.dpi,
    };
  }

  const state = {
    mode: initialMode,
    splitX: initialSplit,
    wipeEnabled: initialSplit > 0.005,
    uniforms: cloneUniforms(initialMode),
    headline: 'PAPEL PRESS',
    copies: 250,
    tasks: [
      { title: 'Tap headline box to type live on paper', done: true },
      { title: 'Switch presses above to swap real paper stock', done: false },
      { title: 'Drag Wipe to compare digital vs. printed', done: false },
    ],
    inputFocused: false,
    pressedEl: null,
  };

  const perf = {
    sheetBakes: 0,
    partialUploads: 0,
    glDraws: 0,
    fullDraws: 0,
    scissoredDraws: 0,
    rafFrames: 0,
    dpr: 2,
    canvasW: 0,
    canvasH: 0,
  };
  window.__papelPerf = perf;

  // DOM References
  const sheetEl = document.getElementById('sheet');
  const glCanvas = document.getElementById('glCanvas');
  const metaThemeColor = document.getElementById('metaThemeColor');
  const btnWipe = document.getElementById('btnWipe');
  const btnReset = document.getElementById('btnReset');
  const linkGitHubTop = document.getElementById('linkGitHubTop');
  const linkGitHubBottom = document.getElementById('linkGitHubBottom');
  const modePills = Array.from(document.querySelectorAll('.mode-pill'));
  const heroKicker = document.getElementById('heroKicker');
  const heroHeadline = document.getElementById('heroHeadline');
  const heroSubnote = document.getElementById('heroSubnote');
  const notesCard = document.getElementById('notesCard');
  const notesPreset = document.getElementById('notesPreset');
  const notesStock = document.getElementById('notesStock');
  const notesBody = document.getElementById('notesBody');
  const headlineBox = document.getElementById('headlineBox');
  const headlineInput = document.getElementById('headlineInput');
  const swatchEls = Array.from(document.querySelectorAll('.swatch'));
  const counterCard = document.getElementById('counterCard');
  const copiesValue = document.getElementById('copiesValue');
  const copiesLabel = document.getElementById('copiesLabel');
  const btnDec = document.getElementById('btnDec');
  const btnInc = document.getElementById('btnInc');
  const checklistCard = document.getElementById('checklistCard');
  const btnAddProof = document.getElementById('btnAddProof');
  const taskListEl = document.getElementById('taskList');
  const controlsCard = document.getElementById('controlsCard');
  const sliderListEl = document.getElementById('sliderList');
  const aboutCard = document.getElementById('aboutCard');
  const aboutList = document.getElementById('aboutList');
  const cliBox = document.getElementById('cliBox');
  const cliCmd = document.getElementById('cliCmd');
  const colophon = document.getElementById('colophon');
  const wipeHandle = document.getElementById('wipeHandle');

  // Offscreen full-sheet Canvas2D + reusable strip canvas for partial slider uploads
  const sheetCanvas = document.createElement('canvas');
  const sheetCtx = sheetCanvas.getContext('2d', { alpha: false });
  const stripCanvas = document.createElement('canvas');
  const stripCtx = stripCanvas.getContext('2d', { alpha: false });

  const sliderLayout = Object.create(null);

  // WebGL2 state
  let gl = null;
  let prog = null;
  let vao = null;
  let uiTex = null;
  let grainTex = null;
  let fallbackPaperTex = null;
  let fallbackGrainTex = null;
  const paperTexCache = new Map();
  let uLoc = null;
  let maxDim = 4096;

  // Dimensions
  let sheetCssW = 0;
  let sheetCssH = 0;
  let curDpr = 2;
  let canvasW = 0;
  let canvasH = 0;
  let uiTexAllocW = 0;
  let uiTexAllocH = 0;

  // Render scheduling (ZERO work during native scrolling!)
  let pendingBake = true;
  let pendingFullDraw = true;
  let pendingScissorDraw = false;
  const dirtySliders = new Set();
  let rafId = 0;
  let keyDebounceTimer = 0;

  let resolveReady;
  window.__papelReady = new Promise((r) => { resolveReady = r; });

  function scheduleRender() {
    if (!rafId) {
      rafId = window.requestAnimationFrame(flushFrame);
    }
  }

  function requestFullBakeAndDraw() {
    pendingBake = true;
    pendingFullDraw = true;
    pendingScissorDraw = false;
    dirtySliders.clear();
    scheduleRender();
  }

  function requestFullDrawOnly() {
    pendingFullDraw = true;
    pendingScissorDraw = false;
    scheduleRender();
  }

  function requestScissoredViewportDraw() {
    if (!pendingFullDraw) {
      pendingScissorDraw = true;
    }
    scheduleRender();
  }

  function requestSliderDragDraw(key) {
    if (!pendingBake && sliderLayout[key]) {
      dirtySliders.add(key);
      requestScissoredViewportDraw();
    } else {
      requestFullBakeAndDraw();
    }
  }

  function requestSliderCommitDraw(key) {
    if (!pendingBake && sliderLayout[key]) {
      dirtySliders.add(key);
    } else {
      pendingBake = true;
    }
    requestFullDrawOnly();
  }

  // Align #wipeHandle sub-pixel-accurately to #sheet bounds on BOTH centered desktop & full-bleed mobile!
  function positionWipeHandle() {
    if (state.wipeEnabled && state.splitX > 0.005) {
      const sr = sheetEl.getBoundingClientRect();
      const xPx = sr.left + state.splitX * Math.max(sr.width, 1);
      wipeHandle.hidden = false;
      wipeHandle.style.transform = `translate3d(${xPx.toFixed(1)}px, 0, 0)`;
      wipeHandle.setAttribute('aria-valuenow', String(Math.round(state.splitX * 100)));
    } else {
      wipeHandle.hidden = true;
    }
  }

  // Only update CSS custom properties (so desktop @media desk backdrop stays untouched!)
  function applyThemeChrome() {
    const cfg = PRESS_MODES[state.mode];
    const bg = cfg.themeColor;
    const bgImg = state.mode === 'digital' ? 'none' : `url("${cfg.paperUrl}")`;
    const rootStyle = document.documentElement.style;
    rootStyle.setProperty('--paper-bg', bg);
    rootStyle.setProperty('--paper-img', bgImg);
    rootStyle.setProperty('--caret-col', cfg.caretColor);
    if (metaThemeColor) {
      metaThemeColor.setAttribute('content', bg);
    }
  }

  function updateDomSync() {
    const cfg = PRESS_MODES[state.mode];
    heroHeadline.textContent = state.headline || ' ';
    notesPreset.textContent = `preset: ${cfg.preset}`;
    notesStock.textContent = cfg.stockSpec;
    notesBody.textContent = cfg.fieldNote;
    copiesValue.textContent = String(state.copies);
    copiesLabel.textContent = cfg.stockNote;

    modePills.forEach((pill) => {
      pill.setAttribute('aria-pressed', pill.dataset.mode === state.mode ? 'true' : 'false');
    });
    btnWipe.setAttribute('aria-pressed', state.wipeEnabled ? 'true' : 'false');
    positionWipeHandle();

    for (const def of SLIDER_DEFS) {
      const valEl = document.getElementById(`sv_${def.key}`);
      const trackEl = document.getElementById(`st_${def.key}`);
      const v = state.uniforms[def.key];
      if (valEl) valEl.textContent = def.fmt(v);
      if (trackEl) trackEl.setAttribute('aria-valuenow', String(v));
    }

    applyThemeChrome();
  }

  function rebuildTasksDom() {
    taskListEl.innerHTML = '';
    state.tasks.forEach((task, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'switch-row';
      btn.setAttribute('role', 'switch');
      btn.setAttribute('aria-checked', task.done ? 'true' : 'false');
      btn.dataset.taskIdx = String(idx);

      const lbl = document.createElement('span');
      lbl.className = 'switch-label';
      lbl.textContent = task.title;

      const pill = document.createElement('span');
      pill.className = 'switch-pill';
      pill.setAttribute('aria-hidden', 'true');

      btn.appendChild(lbl);
      btn.appendChild(pill);

      btn.addEventListener('pointerdown', () => {
        state.pressedEl = btn;
        requestFullBakeAndDraw();
      });
      btn.addEventListener('click', () => {
        state.tasks[idx].done = !state.tasks[idx].done;
        btn.setAttribute('aria-checked', state.tasks[idx].done ? 'true' : 'false');
        requestFullBakeAndDraw();
      });
      taskListEl.appendChild(btn);
    });
  }

  function buildSlidersDom() {
    sliderListEl.innerHTML = '';
    for (const def of SLIDER_DEFS) {
      const row = document.createElement('div');
      row.className = 'slider-row';

      const hdr = document.createElement('div');
      hdr.className = 'slider-header';

      const lbl = document.createElement('span');
      lbl.className = 'slider-label';
      lbl.textContent = def.label;

      const val = document.createElement('span');
      val.className = 'slider-val';
      val.id = `sv_${def.key}`;
      val.textContent = def.fmt(state.uniforms[def.key]);

      hdr.appendChild(lbl);
      hdr.appendChild(val);

      const track = document.createElement('div');
      track.className = 'slider-track';
      track.id = `st_${def.key}`;
      track.dataset.sliderKey = def.key;
      track.setAttribute('role', 'slider');
      track.setAttribute('tabindex', '0');
      track.setAttribute('aria-label', def.label);
      track.setAttribute('aria-valuemin', String(def.min));
      track.setAttribute('aria-valuemax', String(def.max));
      track.setAttribute('aria-valuenow', String(state.uniforms[def.key]));

      const applyPointer = (clientX) => {
        const sr = sheetEl.getBoundingClientRect();
        const cached = sliderLayout[def.key];
        const left = cached ? (sr.left + cached.trackLeft) : track.getBoundingClientRect().left;
        const width = cached ? (cached.trackRight - cached.trackLeft) : track.getBoundingClientRect().width;
        if (width <= 1) return false;
        const pad = 10;
        const t = Math.max(0, Math.min(1, (clientX - (left + pad)) / Math.max(width - pad * 2, 1)));
        const raw = def.min + t * (def.max - def.min);
        const snapped = Math.round(raw / def.step) * def.step;
        const clamped = Math.max(def.min, Math.min(def.max, snapped));
        if (Math.abs(state.uniforms[def.key] - clamped) > 1e-6) {
          state.uniforms[def.key] = clamped;
          val.textContent = def.fmt(clamped);
          track.setAttribute('aria-valuenow', String(clamped));
          return true;
        }
        return false;
      };

      track.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        try { track.setPointerCapture(e.pointerId); } catch (_) {}
        state.pressedEl = track;
        applyPointer(e.clientX);
        requestSliderDragDraw(def.key);
      });
      track.addEventListener('pointermove', (e) => {
        const captured = track.hasPointerCapture && track.hasPointerCapture(e.pointerId);
        if (!captured && state.pressedEl !== track) return;
        if (applyPointer(e.clientX)) {
          requestSliderDragDraw(def.key);
        }
      });
      const finishDrag = (e) => {
        try {
          if (e && track.hasPointerCapture && track.hasPointerCapture(e.pointerId)) {
            track.releasePointerCapture(e.pointerId);
          }
        } catch (_) {}
        if (state.pressedEl === track) {
          state.pressedEl = null;
          requestSliderCommitDraw(def.key);
        }
      };
      track.addEventListener('pointerup', finishDrag);
      track.addEventListener('pointercancel', finishDrag);

      track.addEventListener('keydown', (e) => {
        let delta = 0;
        if (e.key === 'ArrowRight' || e.key === 'ArrowUp') delta = def.step;
        if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') delta = -def.step;
        if (delta !== 0) {
          e.preventDefault();
          const next = Math.max(def.min, Math.min(def.max, state.uniforms[def.key] + delta));
          state.uniforms[def.key] = next;
          val.textContent = def.fmt(next);
          track.setAttribute('aria-valuenow', String(next));
          requestSliderDragDraw(def.key);
          window.clearTimeout(keyDebounceTimer);
          keyDebounceTimer = window.setTimeout(() => requestFullDrawOnly(), 120);
        }
      });

      row.appendChild(hdr);
      row.appendChild(track);
      sliderListEl.appendChild(row);
    }
  }

  function wireControls() {
    const bindPressFeedback = (el) => {
      if (!el) return;
      el.addEventListener('pointerdown', () => {
        state.pressedEl = el;
        requestFullBakeAndDraw();
      });
    };

    const clearNonSliderPressed = () => {
      const prev = state.pressedEl;
      if (!prev) return;
      if (prev.dataset && prev.dataset.sliderKey) return;
      state.pressedEl = null;
      requestFullBakeAndDraw();
    };
    window.addEventListener('pointerup', clearNonSliderPressed);
    window.addEventListener('pointercancel', clearNonSliderPressed);

    bindPressFeedback(linkGitHubTop);
    bindPressFeedback(linkGitHubBottom);

    modePills.forEach((pill) => {
      bindPressFeedback(pill);
      pill.addEventListener('click', () => {
        const next = pill.dataset.mode;
        if (!next || next === state.mode) return;
        state.mode = next;
        state.uniforms = cloneUniforms(next);
        updateDomSync();
        ensurePaperTexture(next);
        requestFullBakeAndDraw();
      });
    });

    bindPressFeedback(btnWipe);
    btnWipe.addEventListener('click', () => {
      state.wipeEnabled = !state.wipeEnabled;
      state.splitX = state.wipeEnabled ? 0.45 : 0.0;
      updateDomSync();
      requestFullBakeAndDraw();
    });

    bindPressFeedback(btnReset);
    btnReset.addEventListener('click', () => {
      state.uniforms = cloneUniforms(state.mode);
      state.wipeEnabled = false;
      state.splitX = 0.0;
      updateDomSync();
      requestFullBakeAndDraw();
    });

    bindPressFeedback(btnDec);
    btnDec.addEventListener('click', () => {
      state.copies = Math.max(1, state.copies - 25);
      updateDomSync();
      requestFullBakeAndDraw();
    });

    bindPressFeedback(btnInc);
    btnInc.addEventListener('click', () => {
      state.copies = Math.min(10000, state.copies + 25);
      updateDomSync();
      requestFullBakeAndDraw();
    });

    bindPressFeedback(btnAddProof);
    btnAddProof.addEventListener('click', () => {
      const n = state.tasks.length + 1;
      state.tasks.push({ title: `Fresh press proof #${n}`, done: false });
      rebuildTasksDom();
      requestFullBakeAndDraw();
    });

    headlineInput.addEventListener('input', () => {
      state.headline = headlineInput.value;
      heroHeadline.textContent = state.headline || ' ';
      requestFullBakeAndDraw();
    });
    headlineInput.addEventListener('focus', () => {
      state.inputFocused = true;
      requestFullBakeAndDraw();
    });
    headlineInput.addEventListener('blur', () => {
      state.inputFocused = false;
      requestFullBakeAndDraw();
    });
    headlineInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        headlineInput.blur();
      }
    });

    // Fixed Draggable Split-Wipe Handle aligned to #sheet bounds
    let wipeDragging = false;
    const updateWipeFromX = (clientX) => {
      const sr = sheetEl.getBoundingClientRect();
      const t = (clientX - sr.left) / Math.max(sr.width, 1);
      state.splitX = Math.max(0.06, Math.min(0.94, t));
      state.wipeEnabled = true;
      positionWipeHandle();
      requestScissoredViewportDraw();
    };
    wipeHandle.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      wipeDragging = true;
      try { wipeHandle.setPointerCapture(e.pointerId); } catch (_) {}
      updateWipeFromX(e.clientX);
    });
    wipeHandle.addEventListener('pointermove', (e) => {
      if (!wipeDragging) return;
      updateWipeFromX(e.clientX);
    });
    const finishWipe = (e) => {
      if (!wipeDragging) return;
      wipeDragging = false;
      try {
        if (e && wipeHandle.hasPointerCapture && wipeHandle.hasPointerCapture(e.pointerId)) {
          wipeHandle.releasePointerCapture(e.pointerId);
        }
      } catch (_) {}
      requestFullDrawOnly();
    };
    wipeHandle.addEventListener('pointerup', finishWipe);
    wipeHandle.addEventListener('pointercancel', finishWipe);
    wipeHandle.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        state.splitX = Math.max(0.06, state.splitX - 0.03);
        positionWipeHandle();
        requestScissoredViewportDraw();
        window.clearTimeout(keyDebounceTimer);
        keyDebounceTimer = window.setTimeout(() => requestFullDrawOnly(), 120);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        state.splitX = Math.min(0.94, state.splitX + 0.03);
        positionWipeHandle();
        requestScissoredViewportDraw();
        window.clearTimeout(keyDebounceTimer);
        keyDebounceTimer = window.setTimeout(() => requestFullDrawOnly(), 120);
      }
    });

    window.addEventListener('keydown', (e) => {
      if (document.activeElement === headlineInput) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const map = { '1': 'letterpress', '2': 'riso', '3': 'cmyk', '4': 'xerox', '5': 'thermal', '6': 'digital' };
      if (map[e.key]) {
        state.mode = map[e.key];
        state.uniforms = cloneUniforms(state.mode);
        updateDomSync();
        ensurePaperTexture(state.mode);
        requestFullBakeAndDraw();
      } else if (e.key === 'w' || e.key === 'W') {
        btnWipe.click();
      } else if (e.key === 'r' || e.key === 'R') {
        btnReset.click();
      }
    });

    // Only re-bake when actual sheet dimensions change (ignore pure iOS Safari URL-bar scroll resize!)
    const checkSheetSize = () => {
      const sw = sheetEl.offsetWidth;
      const sh = sheetEl.offsetHeight;
      if (sw !== sheetCssW || sh !== sheetCssH) {
        positionWipeHandle();
        requestFullBakeAndDraw();
      } else if (state.wipeEnabled) {
        positionWipeHandle();
      }
    };
    window.addEventListener('resize', checkSheetSize, { passive: true });
    if (typeof ResizeObserver !== 'undefined') {
      new ResizeObserver(checkSheetSize).observe(sheetEl);
    }
  }

  // ============================================================================
  // Canvas2D Drawing Helpers
  // ============================================================================

  function roundRectPath(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w * 0.5, h * 0.5);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function fillRoundRect(ctx, x, y, w, h, r, fill, stroke, lineW) {
    roundRectPath(ctx, x, y, w, h, r);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke && lineW > 0) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineW;
      ctx.stroke();
    }
  }

  function drawWrappedText(ctx, text, x, y, maxW, lineH, align = 'left') {
    const words = String(text || '').split(/\s+/).filter(Boolean);
    if (words.length === 0) return;
    let line = '';
    let cy = y;
    const drawLine = (str) => {
      if (align === 'center') {
        ctx.fillText(str, x + maxW * 0.5, cy);
      } else {
        ctx.fillText(str, x, cy);
      }
      cy += lineH;
    };
    for (let i = 0; i < words.length; i++) {
      const test = line ? `${line} ${words[i]}` : words[i];
      if (ctx.measureText(test).width > maxW && line) {
        drawLine(line);
        line = words[i];
      } else {
        line = test;
      }
    }
    if (line) drawLine(line);
  }

  function drawBulletRich(ctx, leadBold, restText, x, y, maxW, lineH, sizePx) {
    // Draw bold lead-in + regular continuation cleanly wrapped
    const tokens = [];
    leadBold.split(/\s+/).filter(Boolean).forEach((w) => tokens.push({ w, bold: true }));
    restText.split(/\s+/).filter(Boolean).forEach((w) => tokens.push({ w, bold: false }));

    let cx = x;
    let cy = y;
    const spaceW = 3.5;
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      ctx.font = `${tok.bold ? 700 : 400} ${sizePx}px ${FONT_SANS}`;
      const ww = ctx.measureText(tok.w).width;
      if (cx > x && cx + ww > x + maxW) {
        cx = x;
        cy += lineH;
      }
      ctx.fillStyle = tok.bold ? INK_DARK : INK_MID;
      ctx.fillText(tok.w, cx, cy);
      cx += ww + spaceW;
    }
  }

  function drawSingleSlider(ctx, def, geom) {
    const v = state.uniforms[def.key];
    const trackEl = document.getElementById(`st_${def.key}`);

    ctx.font = `600 12px ${FONT_SANS}`;
    ctx.fillStyle = INK_DARK;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(def.label, geom.labelLeft, geom.labelMidY);

    ctx.font = `500 11.5px ${FONT_MONO}`;
    ctx.fillStyle = INK_MID;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(def.fmt(v), geom.valRight, geom.valMidY);

    const pad = 10;
    const x0 = geom.trackLeft + pad;
    const x1 = geom.trackRight - pad;
    const cy = geom.trackMidY;
    const t = Math.max(0, Math.min(1, (v - def.min) / (def.max - def.min)));
    const thumbX = x0 + t * (x1 - x0);

    fillRoundRect(ctx, x0, cy - 2.25, Math.max(x1 - x0, 1), 4.5, 2.25, '#d4d4d8', null, 0);
    if (thumbX > x0 + 1) {
      fillRoundRect(ctx, x0, cy - 2.25, thumbX - x0, 4.5, 2.25, ACCENT_RED, null, 0);
    }
    const thumbR = state.pressedEl === trackEl ? 9.5 : 8;
    ctx.beginPath();
    ctx.arc(thumbX, cy, thumbR, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    ctx.lineWidth = 1.75;
    ctx.strokeStyle = '#52525b';
    ctx.stroke();
  }

  // ============================================================================
  // Full-Sheet Sizing & Baking (NEVER called during scrolling!)
  // ============================================================================

  function syncCanvasSize() {
    const sw = Math.max(1, sheetEl.offsetWidth);
    const sh = Math.max(1, sheetEl.offsetHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2, maxDim / sw, maxDim / sh);
    const pw = Math.max(1, Math.round(sw * dpr));
    const ph = Math.max(1, Math.round(sh * dpr));

    sheetCssW = sw;
    sheetCssH = sh;
    curDpr = dpr;
    perf.dpr = dpr;

    if (pw !== canvasW || ph !== canvasH) {
      canvasW = pw;
      canvasH = ph;
      glCanvas.width = pw;
      glCanvas.height = ph;
      sheetCanvas.width = pw;
      sheetCanvas.height = ph;
      perf.canvasW = pw;
      perf.canvasH = ph;
      pendingFullDraw = true;
    }
  }

  function bakeSheetCanvas() {
    syncCanvasSize();

    const dpr = curDpr;
    const sw = sheetCssW;
    const sh = sheetCssH;
    const isDesktop = sw >= 700;
    const sheetRect = sheetEl.getBoundingClientRect();

    const boxOf = (el) => {
      const r = el.getBoundingClientRect();
      return {
        left: r.left - sheetRect.left,
        right: r.right - sheetRect.left,
        top: r.top - sheetRect.top,
        bottom: r.bottom - sheetRect.top,
        width: r.width,
        height: r.height,
      };
    };

    const ctx = sheetCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, sw, sh);

    // 1. Masthead Brand + Badge + Wipe + Reset + GitHub Link
    const brandEl = document.querySelector('.brand');
    const br = boxOf(brandEl);
    ctx.font = `800 ${isDesktop ? 20 : 16.5}px ${FONT_DISP}`;
    ctx.fillStyle = INK_DARK;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(brandEl.textContent, br.left, br.top + br.height * 0.5);

    const badgeEl = document.querySelector('.badge');
    const bgr = boxOf(badgeEl);
    fillRoundRect(ctx, bgr.left, bgr.top, bgr.width, bgr.height, 4, '#fee2e2', '#f87171', 1);
    ctx.font = `700 ${isDesktop ? 10 : 8.5}px ${FONT_MONO}`;
    ctx.fillStyle = '#b91c1c';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(badgeEl.textContent, bgr.left + bgr.width * 0.5, bgr.top + bgr.height * 0.5 + 0.5);

    const wr = boxOf(btnWipe);
    {
      const pressed = state.pressedEl === btnWipe;
      const active = state.wipeEnabled;
      const bg = active ? (pressed ? '#b91c1c' : ACCENT_RED) : (pressed ? '#fee2e2' : '#ffffff');
      fillRoundRect(ctx, wr.left + 0.75, wr.top + 0.75, wr.width - 1.5, wr.height - 1.5, 6, bg, ACCENT_RED, 1.5);
      ctx.font = `700 ${isDesktop ? 12 : 11.5}px ${FONT_SANS}`;
      ctx.fillStyle = active ? '#ffffff' : ACCENT_RED;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('Wipe', wr.left + wr.width * 0.5, wr.top + wr.height * 0.5 + 0.5);
    }

    const rr = boxOf(btnReset);
    if (state.pressedEl === btnReset) {
      fillRoundRect(ctx, rr.left, rr.top, rr.width, rr.height, 6, SUBTLE_PRESS, null, 0);
    }
    ctx.font = `600 ${isDesktop ? 12 : 11.5}px ${FONT_SANS}`;
    ctx.fillStyle = INK_MID;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Reset', rr.left + rr.width * 0.5, rr.top + rr.height * 0.5 + 0.5);

    const ghr = boxOf(linkGitHubTop);
    {
      const pressed = state.pressedEl === linkGitHubTop;
      fillRoundRect(ctx, ghr.left, ghr.top, ghr.width, ghr.height, 6, pressed ? '#27272a' : INK_DARK, null, 0);
      ctx.font = `700 ${isDesktop ? 11.5 : 11}px ${FONT_SANS}`;
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('GitHub ↗', ghr.left + ghr.width * 0.5, ghr.top + ghr.height * 0.5 + 0.5);
    }

    // Editorial Double Rule
    const r1 = boxOf(document.querySelector('.rule-thick'));
    ctx.fillStyle = RULE;
    ctx.fillRect(r1.left, r1.top, r1.width, r1.height);
    const r2 = boxOf(document.querySelector('.rule-thin'));
    ctx.fillRect(r2.left, r2.top, r2.width, r2.height);

    // 2. Process Selector Pills
    for (const pill of modePills) {
      const pr = boxOf(pill);
      const active = pill.dataset.mode === state.mode;
      const pressed = state.pressedEl === pill;
      const bg = active ? INK_DARK : (pressed ? SUBTLE_PRESS : '#ffffff');
      const inset = active ? 0 : 0.625;
      fillRoundRect(
        ctx,
        pr.left + inset,
        pr.top + inset,
        pr.width - inset * 2,
        pr.height - inset * 2,
        6,
        bg,
        active ? null : RULE,
        active ? 0 : 1.25
      );
      ctx.font = `${active ? 700 : 600} 12px ${FONT_SANS}`;
      ctx.fillStyle = active ? '#ffffff' : INK_DARK;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(pill.textContent, pr.left + pr.width * 0.5, pr.top + pr.height * 0.5 + 0.5);
    }

    // 3. Hero Specimen
    const kr = boxOf(heroKicker);
    ctx.font = `700 10px ${FONT_MONO}`;
    ctx.fillStyle = ACCENT_RED;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    drawWrappedText(ctx, heroKicker.textContent, kr.left, kr.top + 1, kr.width, 13.5);

    const hr = boxOf(heroHeadline);
    const hSize = isDesktop ? 40 : 32;
    ctx.font = `800 ${hSize}px ${FONT_DISP}`;
    ctx.fillStyle = INK_DARK;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    drawWrappedText(ctx, state.headline || ' ', hr.left, hr.top + 1, hr.width, hSize * 1.06);

    const sr = boxOf(heroSubnote);
    ctx.font = `400 13px ${FONT_SANS}`;
    ctx.fillStyle = INK_MID;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    drawWrappedText(ctx, heroSubnote.textContent, sr.left, sr.top + 1, sr.width, 18);

    // Dynamic Press Field Notes Card
    const ncr = boxOf(notesCard);
    fillRoundRect(ctx, ncr.left + 0.625, ncr.top + 0.625, ncr.width - 1.25, ncr.height - 1.25, 6, '#ffffff', RULE, 1.25);
    {
      const npr = boxOf(notesPreset);
      ctx.font = `700 11px ${FONT_MONO}`;
      ctx.fillStyle = ACCENT_RED;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(notesPreset.textContent, npr.left, npr.top + npr.height * 0.5);

      const nsr = boxOf(notesStock);
      ctx.font = `600 10px ${FONT_MONO}`;
      ctx.fillStyle = INK_SOFT;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(notesStock.textContent, nsr.right, nsr.top + nsr.height * 0.5);

      const nbr = boxOf(notesBody);
      ctx.font = `400 12.5px ${FONT_SANS}`;
      ctx.fillStyle = INK_DARK;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      drawWrappedText(ctx, notesBody.textContent, nbr.left, nbr.top + 1, nbr.width, 17.5);
    }

    // Section Labels
    document.querySelectorAll('.section-label').forEach((el) => {
      const r = boxOf(el);
      ctx.font = `700 10px ${FONT_SANS}`;
      ctx.fillStyle = INK_MID;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(el.textContent, r.left, r.top + 1);
    });

    // 4. Live Typesetter Input Box
    const ir = boxOf(headlineBox);
    const borderCol = state.inputFocused ? ACCENT_RED : RULE;
    const borderW = state.inputFocused ? 2 : 1.5;
    fillRoundRect(ctx, ir.left + 1, ir.top + 1, ir.width - 2, ir.height - 2, 6, '#ffffff', borderCol, borderW);

    ctx.save();
    roundRectPath(ctx, ir.left + 4, ir.top + 2, ir.width - 8, ir.height - 4, 4);
    ctx.clip();
    ctx.font = `600 16px ${FONT_SANS}`;
    ctx.fillStyle = INK_DARK;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const tx = ir.left + 12;
    const ty = ir.top + ir.height * 0.5 + 0.5;
    const valStr = headlineInput.value || '';
    if (valStr.length > 0) {
      ctx.fillText(valStr, tx, ty);
    } else {
      ctx.fillStyle = INK_SOFT;
      ctx.fillText('Type headline…', tx, ty);
    }
    ctx.restore();

    // 5. Color & Halftone Swatches
    for (const swEl of swatchEls) {
      const r = boxOf(swEl);
      fillRoundRect(ctx, r.left, r.top, r.width, r.height, 5, swEl.dataset.bg, null, 0);
      ctx.font = `800 10px ${FONT_SANS}`;
      ctx.fillStyle = swEl.dataset.fg;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(swEl.textContent, r.left + r.width * 0.5, r.top + r.height * 0.5 + 0.5);
    }

    // 6a. Print Run Counter Card
    const ccr = boxOf(counterCard);
    fillRoundRect(ctx, ccr.left + 0.625, ccr.top + 0.625, ccr.width - 1.25, ccr.height - 1.25, 6, '#ffffff', RULE, 1.25);
    {
      const titleEl = counterCard.querySelector('.card-title');
      const tr = boxOf(titleEl);
      ctx.font = `800 12px ${FONT_SANS}`;
      ctx.fillStyle = INK_DARK;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(titleEl.textContent, tr.left, tr.top + 1);

      const nr = boxOf(copiesValue);
      ctx.font = `800 32px ${FONT_DISP}`;
      ctx.fillStyle = ACCENT_RED;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(copiesValue.textContent, nr.left, nr.top);

      const clr = boxOf(copiesLabel);
      ctx.font = `400 11px ${FONT_SANS}`;
      ctx.fillStyle = INK_MID;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(copiesLabel.textContent, clr.left, clr.top + 1);

      const dr = boxOf(btnDec);
      const dPressed = state.pressedEl === btnDec;
      fillRoundRect(ctx, dr.left + 0.75, dr.top + 0.75, dr.width - 1.5, dr.height - 1.5, 6, dPressed ? SUBTLE_PRESS : '#ffffff', RULE, 1.25);
      ctx.font = `700 13px ${FONT_SANS}`;
      ctx.fillStyle = INK_DARK;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('-25', dr.left + dr.width * 0.5, dr.top + dr.height * 0.5 + 0.5);

      const inr = boxOf(btnInc);
      const iPressed = state.pressedEl === btnInc;
      fillRoundRect(ctx, inr.left, inr.top, inr.width, inr.height, 6, iPressed ? '#b91c1c' : ACCENT_RED, null, 0);
      ctx.font = `700 13px ${FONT_SANS}`;
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('+25', inr.left + inr.width * 0.5, inr.top + inr.height * 0.5 + 0.5);
    }

    // 6b. Press Checklist Card
    const chr = boxOf(checklistCard);
    fillRoundRect(ctx, chr.left + 0.625, chr.top + 0.625, chr.width - 1.25, chr.height - 1.25, 6, '#ffffff', RULE, 1.25);
    {
      const titleEl = checklistCard.querySelector('.card-title');
      const tr = boxOf(titleEl);
      ctx.font = `800 12px ${FONT_SANS}`;
      ctx.fillStyle = INK_DARK;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(titleEl.textContent, tr.left, tr.top + tr.height * 0.5);

      const apr = boxOf(btnAddProof);
      const apPressed = state.pressedEl === btnAddProof;
      fillRoundRect(ctx, apr.left + 0.625, apr.top + 0.625, apr.width - 1.25, apr.height - 1.25, 5, apPressed ? SUBTLE_PRESS : '#ffffff', RULE, 1.25);
      ctx.font = `700 11.5px ${FONT_SANS}`;
      ctx.fillStyle = INK_DARK;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('+1 Proof', apr.left + apr.width * 0.5, apr.top + apr.height * 0.5 + 0.5);

      const dvr = boxOf(checklistCard.querySelector('.card-divider'));
      ctx.fillStyle = INK_SOFT;
      ctx.fillRect(dvr.left, dvr.top, dvr.width, dvr.height);

      const rows = taskListEl.querySelectorAll('.switch-row');
      rows.forEach((row, idx) => {
        const rr2 = boxOf(row);
        const task = state.tasks[idx];
        const lr = boxOf(row.querySelector('.switch-label'));
        const pr = boxOf(row.querySelector('.switch-pill'));

        if (state.pressedEl === row) {
          fillRoundRect(ctx, rr2.left - 3, rr2.top + 2, rr2.width + 6, rr2.height - 4, 5, '#f4f4f5', null, 0);
        }

        ctx.font = `500 13px ${FONT_SANS}`;
        ctx.fillStyle = INK_DARK;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        drawWrappedText(ctx, task.title, lr.left, lr.top + 1, lr.width, 16.5);

        const trackCol = task.done ? ACCENT_RED : '#d4d4d8';
        fillRoundRect(ctx, pr.left, pr.top, pr.width, pr.height, pr.height * 0.5, trackCol, null, 0);
        const knobR = (pr.height - 6) * 0.5;
        const knobCx = task.done ? (pr.right - knobR - 3) : (pr.left + knobR + 3);
        const knobCy = pr.top + pr.height * 0.5;
        ctx.beginPath();
        ctx.arc(knobCx, knobCy, knobR, 0, Math.PI * 2);
        ctx.fillStyle = '#27272a';
        ctx.fill();
      });
    }

    // 7. Live Press Controls Card
    const ctr = boxOf(controlsCard);
    fillRoundRect(ctx, ctr.left + 0.75, ctr.top + 0.75, ctr.width - 1.5, ctr.height - 1.5, 6, '#ffffff', RULE, 1.5);
    {
      const titleEl = controlsCard.querySelector('.card-title');
      const tr = boxOf(titleEl);
      ctx.font = `800 12px ${FONT_SANS}`;
      ctx.fillStyle = INK_DARK;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(titleEl.textContent, tr.left, tr.top + tr.height * 0.5);

      const metaEl = document.getElementById('statusBake');
      const mr = boxOf(metaEl);
      ctx.font = `600 10px ${FONT_MONO}`;
      ctx.fillStyle = INK_SOFT;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(metaEl.textContent, mr.right, mr.top + mr.height * 0.5);

      controlsCard.querySelectorAll('.card-divider').forEach((divEl) => {
        const dvr = boxOf(divEl);
        ctx.fillStyle = RULE;
        ctx.fillRect(dvr.left, dvr.top, dvr.width, dvr.height);
      });

      for (const def of SLIDER_DEFS) {
        const track = document.getElementById(`st_${def.key}`);
        const valEl = document.getElementById(`sv_${def.key}`);
        if (!track || !valEl) continue;
        const rowEl = track.closest('.slider-row');
        const lblEl = rowEl.querySelector('.slider-label');
        const rowR = boxOf(rowEl);
        const lr = boxOf(lblEl);
        const vr = boxOf(valEl);
        const tkr = boxOf(track);

        const geom = {
          bandTop: Math.max(ctr.top + 4, rowR.top - 2),
          bandBottom: Math.min(ctr.bottom - 4, rowR.bottom + 2),
          labelLeft: lr.left,
          labelMidY: lr.top + lr.height * 0.5,
          valRight: vr.right,
          valMidY: vr.top + vr.height * 0.5,
          trackLeft: tkr.left,
          trackRight: tkr.right,
          trackMidY: tkr.top + tkr.height * 0.5,
          cardLeft: ctr.left + 0.75,
          cardRight: ctr.right - 0.75,
        };
        sliderLayout[def.key] = geom;
        drawSingleSlider(ctx, def, geom);
      }
    }

    // 8. About Papel + CLI Box + Bottom GitHub CTA + Colophon
    const abr = boxOf(aboutCard);
    fillRoundRect(ctx, abr.left + 0.625, abr.top + 0.625, abr.width - 1.25, abr.height - 1.25, 6, '#ffffff', RULE, 1.25);
    {
      const titleEl = aboutCard.querySelector('.card-title');
      const tr = boxOf(titleEl);
      ctx.font = `800 12px ${FONT_SANS}`;
      ctx.fillStyle = INK_DARK;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(titleEl.textContent, tr.left, tr.top + tr.height * 0.5);

      const metaEl = aboutCard.querySelector('.mono-meta');
      const mr = boxOf(metaEl);
      ctx.font = `600 10px ${FONT_MONO}`;
      ctx.fillStyle = INK_SOFT;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(metaEl.textContent, mr.right, mr.top + mr.height * 0.5);

      const dvr = boxOf(aboutCard.querySelector('.card-divider'));
      ctx.fillStyle = INK_SOFT;
      ctx.fillRect(dvr.left, dvr.top, dvr.width, dvr.height);

      const items = aboutList.querySelectorAll('.about-item');
      const bullets = [
        ['• papel Core:', '100% pure Blood with zero FFI — SIMD + multi-core physical paper, halftone, deboss, and ink simulation (~54–180 ms/render).'],
        ['• papel-studio & papel-live:', 'Native macOS print workbench plus a live 120 FPS Metal post-pass UI printed directly on paper.'],
        ['• Real Paper Substrates:', 'Every paper sheet on this page was synthesized directly by Blood’s papel engine and shaded live via WebGL2.'],
      ];
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      items.forEach((li, idx) => {
        const lr = boxOf(li);
        const pair = bullets[idx];
        if (pair) {
          drawBulletRich(ctx, pair[0], pair[1], lr.left, lr.top + 1, lr.width, 17, 12.5);
        }
      });

      // CLI Box
      const cbr = boxOf(cliBox);
      fillRoundRect(ctx, cbr.left + 0.625, cbr.top + 0.625, cbr.width - 1.25, cbr.height - 1.25, 5, '#f4f4f5', RULE, 1.25);
      const clLbl = boxOf(cliBox.querySelector('.cli-label'));
      ctx.font = `700 9.5px ${FONT_MONO}`;
      ctx.fillStyle = INK_MID;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText('CLI QUICKSTART', clLbl.left, clLbl.top + 0.5);

      const clCmd = boxOf(cliCmd);
      ctx.font = `600 11px ${FONT_MONO}`;
      ctx.fillStyle = INK_DARK;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      drawWrappedText(ctx, cliCmd.textContent, clCmd.left, clCmd.top + 0.5, clCmd.width, 15);

      // Prominent Bottom GitHub CTA
      const ctaR = boxOf(linkGitHubBottom);
      const ctaPressed = state.pressedEl === linkGitHubBottom;
      fillRoundRect(ctx, ctaR.left, ctaR.top, ctaR.width, ctaR.height, 6, ctaPressed ? '#27272a' : INK_DARK, null, 0);
      ctx.font = `700 14px ${FONT_SANS}`;
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('View on GitHub ↗', ctaR.left + ctaR.width * 0.5, ctaR.top + ctaR.height * 0.5 + 0.5);

      // Colophon
      const colR = boxOf(colophon);
      ctx.font = `500 10px ${FONT_MONO}`;
      ctx.fillStyle = INK_SOFT;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      drawWrappedText(ctx, colophon.textContent.trim(), colR.left, colR.top + 1, colR.width, 13.5, 'center');
    }

    // Upload full baked sheet to GPU
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, uiTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    if (uiTexAllocW !== canvasW || uiTexAllocH !== canvasH) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, sheetCanvas);
      uiTexAllocW = canvasW;
      uiTexAllocH = canvasH;
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, sheetCanvas);
    }
    perf.sheetBakes += 1;
  }

  function uploadDirtySliderBand(key) {
    const def = SLIDER_DEFS.find((d) => d.key === key);
    const geom = sliderLayout[key];
    if (!def || !geom || !gl || !uiTex) return;

    const dpr = curDpr;
    const bandY = Math.max(0, Math.floor(geom.bandTop * dpr));
    const bandEnd = Math.min(canvasH, Math.ceil(geom.bandBottom * dpr));
    const bandH = bandEnd - bandY;
    if (bandH <= 0) return;

    const stripX = Math.max(0, Math.floor((geom.cardLeft + 2.5) * dpr));
    const stripRight = Math.min(canvasW, Math.ceil((geom.cardRight - 2.5) * dpr));
    const stripW = stripRight - stripX;
    if (stripW <= 0) return;

    if (stripCanvas.width !== stripW || stripCanvas.height !== bandH) {
      stripCanvas.width = stripW;
      stripCanvas.height = bandH;
    }

    const ctx = stripCtx;
    ctx.setTransform(dpr, 0, 0, dpr, -stripX, -bandY);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(stripX / dpr, bandY / dpr, stripW / dpr, bandH / dpr);
    drawSingleSlider(ctx, def, geom);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, uiTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, stripX, bandY, gl.RGBA, gl.UNSIGNED_BYTE, stripCanvas);
    perf.partialUploads += 1;
  }

  // ============================================================================
  // WebGL2 Setup & Drawing
  // ============================================================================

  function compileShader(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const info = gl.getShaderInfoLog(sh) || 'unknown';
      gl.deleteShader(sh);
      throw new Error(`WebGL2 shader compile error: ${info}`);
    }
    return sh;
  }

  function makeSolidTex(r, g, b, a, wrapS, wrapT) {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapT);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([r, g, b, a]));
    return t;
  }

  function loadImageTexture(url, wrapS, wrapT) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => {
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapT);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
        resolve({ tex, w: img.naturalWidth, h: img.naturalHeight });
      };
      img.onerror = (e) => reject(new Error(`Failed to load ${url}: ${e}`));
      img.src = url;
    });
  }

  function ensurePaperTexture(modeKey) {
    const url = PRESS_MODES[modeKey].paperUrl;
    if (paperTexCache.has(url)) return paperTexCache.get(url);
    const p = loadImageTexture(url, gl.CLAMP_TO_EDGE, gl.MIRRORED_REPEAT).then((entry) => {
      paperTexCache.set(url, entry);
      requestFullDrawOnly();
      return entry;
    });
    paperTexCache.set(url, p);
    return p;
  }

  function initWebGL() {
    gl = glCanvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      console.error('WebGL2 not available; falling back to plain DOM rendering.');
      return false;
    }

    const maxVp = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
    maxDim = Math.min(
      gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096,
      gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) || 4096,
      maxVp ? Math.min(maxVp[0], maxVp[1]) : 4096,
      4096
    );

    const vs = compileShader(gl.VERTEX_SHADER, PRESS_VS);
    const fs = compileShader(gl.FRAGMENT_SHADER, PRESS_FS);
    prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`WebGL2 program link error: ${gl.getProgramInfoLog(prog)}`);
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);

    vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    uLoc = {
      ui_tex: gl.getUniformLocation(prog, 'u_ui_tex'),
      paper_tex: gl.getUniformLocation(prog, 'u_paper_tex'),
      grain_tex: gl.getUniformLocation(prog, 'u_grain_tex'),
      mode: gl.getUniformLocation(prog, 'u_mode'),
      split_x: gl.getUniformLocation(prog, 'u_split_x'),
      lpi: gl.getUniformLocation(prog, 'u_lpi'),
      dot_gain: gl.getUniformLocation(prog, 'u_dot_gain'),
      misreg_px: gl.getUniformLocation(prog, 'u_misreg_px'),
      deboss: gl.getUniformLocation(prog, 'u_deboss'),
      light_dir: gl.getUniformLocation(prog, 'u_light_dir'),
      grain: gl.getUniformLocation(prog, 'u_grain'),
      contrast: gl.getUniformLocation(prog, 'u_contrast'),
      speckle: gl.getUniformLocation(prog, 'u_speckle'),
      paper_strength: gl.getUniformLocation(prog, 'u_paper_strength'),
      vignette: gl.getUniformLocation(prog, 'u_vignette'),
      ink1_lin: gl.getUniformLocation(prog, 'u_ink1_lin'),
      ink2_lin: gl.getUniformLocation(prog, 'u_ink2_lin'),
      dpi: gl.getUniformLocation(prog, 'u_dpi'),
      scale: gl.getUniformLocation(prog, 'u_scale'),
      res: gl.getUniformLocation(prog, 'u_res'),
      paper_h_px: gl.getUniformLocation(prog, 'u_paper_h_px'),
    };

    uiTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, uiTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    fallbackPaperTex = makeSolidTex(238, 231, 213, 255, gl.CLAMP_TO_EDGE, gl.MIRRORED_REPEAT);
    fallbackGrainTex = makeSolidTex(128, 128, 128, 128, gl.REPEAT, gl.REPEAT);

    document.documentElement.classList.add('webgl-active');
    return true;
  }

  function drawWebGL(scissored) {
    if (!gl || canvasW <= 0 || canvasH <= 0) return;

    const cfg = PRESS_MODES[state.mode];
    const cached = paperTexCache.get(cfg.paperUrl);
    const paperEntry = cached && cached.tex ? cached : null;
    const pTex = paperEntry ? paperEntry.tex : fallbackPaperTex;
    const pAspect = paperEntry ? (paperEntry.h / Math.max(paperEntry.w, 1)) : (1280 / 768);
    const paperHPx = canvasW * pAspect;

    gl.viewport(0, 0, canvasW, canvasH);

    if (scissored) {
      // Sheet-relative visible band (accounts for desktop top margin automatically!)
      const sr = sheetEl.getBoundingClientRect();
      const topCss = Math.max(0, -sr.top - 24);
      const botCss = Math.min(sheetCssH, window.innerHeight - sr.top + 24);
      const topPx = Math.max(0, Math.floor(topCss * curDpr));
      const botPx = Math.min(canvasH, Math.ceil(botCss * curDpr));
      const scH = Math.max(0, botPx - topPx);
      if (scH <= 0) return;
      const scY = canvasH - botPx;
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, scY, canvasW, scH);
    } else {
      gl.disable(gl.SCISSOR_TEST);
    }

    gl.useProgram(prog);
    gl.bindVertexArray(vao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, uiTex);
    gl.uniform1i(uLoc.ui_tex, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, pTex);
    gl.uniform1i(uLoc.paper_tex, 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, grainTex || fallbackGrainTex);
    gl.uniform1i(uLoc.grain_tex, 2);

    const u = state.uniforms;
    const rad = u.light_angle_deg * 0.0174532925;

    gl.uniform1i(uLoc.mode, cfg.id);
    gl.uniform1f(uLoc.split_x, state.wipeEnabled ? state.splitX : 0.0);
    gl.uniform1f(uLoc.lpi, u.lpi);
    gl.uniform1f(uLoc.dot_gain, u.dot_gain);
    gl.uniform1f(uLoc.misreg_px, u.misreg_px);
    gl.uniform1f(uLoc.deboss, u.deboss);
    gl.uniform2f(uLoc.light_dir, Math.cos(rad), Math.sin(rad));
    gl.uniform1f(uLoc.grain, u.grain);
    gl.uniform1f(uLoc.contrast, u.contrast);
    gl.uniform1f(uLoc.speckle, u.speckle);
    gl.uniform1f(uLoc.paper_strength, u.paper_strength);
    gl.uniform1f(uLoc.vignette, u.vignette);
    gl.uniform3f(uLoc.ink1_lin, u.ink1_lin[0], u.ink1_lin[1], u.ink1_lin[2]);
    gl.uniform3f(uLoc.ink2_lin, u.ink2_lin[0], u.ink2_lin[1], u.ink2_lin[2]);
    gl.uniform1f(uLoc.dpi, u.dpi);
    gl.uniform1f(uLoc.scale, curDpr);
    gl.uniform2f(uLoc.res, canvasW, canvasH);
    gl.uniform1f(uLoc.paper_h_px, paperHPx);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (scissored) {
      gl.disable(gl.SCISSOR_TEST);
      perf.scissoredDraws += 1;
    } else {
      perf.fullDraws += 1;
    }
    perf.glDraws += 1;
  }

  function flushFrame() {
    rafId = 0;
    perf.rafFrames += 1;
    if (!gl) return;

    if (pendingBake) {
      bakeSheetCanvas();
      pendingBake = false;
      dirtySliders.clear();
      pendingFullDraw = true;
    } else if (dirtySliders.size > 0) {
      for (const key of dirtySliders) {
        uploadDirtySliderBand(key);
      }
      dirtySliders.clear();
    }

    if (pendingFullDraw) {
      pendingFullDraw = false;
      pendingScissorDraw = false;
      drawWebGL(false);
    } else if (pendingScissorDraw) {
      pendingScissorDraw = false;
      drawWebGL(true);
    }
  }

  // ============================================================================
  // Bootstrap
  // ============================================================================

  rebuildTasksDom();
  buildSlidersDom();
  updateDomSync();
  wireControls();

  if (initWebGL()) {
    requestFullBakeAndDraw();

    const grainP = loadImageTexture('./assets/grain.png', gl.REPEAT, gl.REPEAT).then((entry) => {
      grainTex = entry.tex;
      requestFullDrawOnly();
    });
    const paperP = Promise.resolve(ensurePaperTexture(state.mode));

    Promise.all([grainP, paperP]).then(() => {
      requestFullBakeAndDraw();
      for (const key of ['letterpress', 'riso', 'cmyk', 'xerox', 'thermal']) {
        if (key !== state.mode) ensurePaperTexture(key);
      }
      window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => {
          positionWipeHandle();
          resolveReady({
            ok: true,
            mode: state.mode,
            canvasW,
            canvasH,
            sheetCssW,
            sheetCssH,
            dpr: curDpr,
          });
        });
      });
    }).catch((err) => {
      console.error('Papel asset load error:', err);
      resolveReady({ ok: false, error: String(err) });
    });
  } else {
    resolveReady({ ok: false, error: 'WebGL2 unavailable' });
  }
})();
