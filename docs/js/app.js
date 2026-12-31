/**
 * PokéVault Main Application Controller
 * Integrates:
 *  - scanner-engine.js (Subagent 1): initScanner, getScannerStatus, searchCatalog, detectCardsInImage, identifyCard, refineCardMatch
 *  - condition-guide.js (Subagent 4): CONDITIONS, getConditionByCode, renderConditionLab, openConditionComparator
 *  - camera.js, pricing.js, portfolio.js, storage.js, deep-links.js
 */

import {
  CONDITIONS,
  getConditionByCode,
  renderConditionLab,
  openConditionComparator,
} from './condition-guide.js';
import {
  GreenRingCamera,
  wireBatchImageInputs,
  analyzeCanvasQuality,
  imageBlobToCanvas,
} from './camera.js';
import {
  fetchCardPricing,
  formatFinishLabel,
  formatPriceSourceStrip,
  getEurToUsdRate,
} from './pricing.js';
import {
  DEFAULT_SETTINGS,
  PLATFORM_DEFINITIONS,
  formatUsd,
  formatEur,
  describePreset,
  valuateItem,
  summarizePortfolio,
  filterAndSortItems,
  buildSparklineSvg,
} from './portfolio.js';
import {
  getPortfolioItems,
  savePortfolioItem,
  addOrMergePortfolioItem,
  deletePortfolioItem,
  getSnapshots,
  recordSnapshot,
  loadSettings,
  saveSettings,
  getJustTcgApiKey,
  setJustTcgApiKey,
  getGeminiApiKey,
  setGeminiApiKey,
  clearPriceCache,
  clearSnapshots,
  resetAllData,
  exportPortfolioJSON,
  importPortfolioJSON,
  exportPortfolioCSV,
  generateUid,
} from './storage.js';
import { buildDeepLinks } from './deep-links.js';

// ── App State ───────────────────────────────────────────────────────────────

const state = {
  activeTab: 'scan',
  settings: structuredClone(DEFAULT_SETTINGS),
  portfolio: [],
  snapshots: [],
  scanQueue: [], // [{ qid, previewDataUrl, cropCanvas, lastScanResult, baseCandidates, baseLookAlikeWarning, baseLookAlikeReason, refineSerial, refineFinish, refinedActive, suggestedFinish, userChangedFinish, candidates, selectedIdx, lookAlikeWarning, lookAlikeReason, ocr, mode, timingsMs, finish, condition, qty, pricing, pricingLoading, sourceLabel }]
  filters: {
    query: '',
    condition: 'ALL',
    onlyWarnings: false,
    sortBy: 'value',
    sortDir: 'desc',
  },
  scannerMod: null,
  scannerStatus: { stage: 'init', message: 'Initializing index…', progress: 0.1, mode: 'loading', count: 0, modelReady: false, modelFailed: false },
  drainingPendingQueue: false,
  conditionLabMounted: false,
  searchModalTargetQid: null, // null = add to portfolio/queue directly, string = override queue item
  camera: null,
  processingCount: 0,
  eurToUsd: 1.08,
};

const GEMINI_VISION_URL =
  'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent';

const REFINE_FINISH_OPTIONS = [
  { value: 'any', label: 'Any Finish' },
  { value: 'holofoil', label: 'Holofoil' },
  { value: 'reverseHolofoil', label: 'Reverse Holofoil' },
  { value: 'normal', label: 'Non-Holo / Standard' },
  { value: 'firstEdition', label: '1st Edition' },
  { value: 'fullArt', label: 'Full Art / Ultra' },
];

const FINISH_HINT_PRICING_MAP = {
  holofoil: ['holofoil', 'unlimited-holofoil'],
  reverseholofoil: ['reverse-holofoil', 'reverseHolofoil'],
  normal: ['normal', 'unlimited'],
  firstedition: ['1st-edition-holofoil', '1stEditionHolofoil', '1st-edition', '1stEdition'],
  '1steditionholofoil': ['1st-edition-holofoil', '1stEditionHolofoil', '1st-edition', '1stEdition'],
  '1stedition': ['1st-edition', '1stEdition', '1st-edition-holofoil', '1stEditionHolofoil'],
  '1steditionnormal': ['1st-edition', '1stEdition'],
  unlimitedholofoil: ['unlimited-holofoil', 'holofoil'],
  unlimited: ['unlimited', 'normal'],
};

const FINISH_HINT_DEFAULT_KEY = {
  holofoil: 'holofoil',
  reverseholofoil: 'reverse-holofoil',
  normal: 'normal',
  firstedition: '1st-edition-holofoil',
  '1steditionholofoil': '1st-edition-holofoil',
  '1stedition': '1st-edition',
  '1steditionnormal': '1st-edition',
  unlimitedholofoil: 'unlimited-holofoil',
  unlimited: 'unlimited',
};

function resolvePricingFinish(finishHint, availableFinishes = null) {
  const raw = String(finishHint || '').trim();
  if (!raw || raw.toLowerCase() === 'any') return null;

  const list = Array.isArray(availableFinishes) && availableFinishes.length ? availableFinishes : null;
  if (list && list.includes(raw)) return raw;

  const norm = raw.toLowerCase().replace(/[^a-z0-9]/g, '');
  const candidates = FINISH_HINT_PRICING_MAP[norm] || null;
  if (list) {
    if (candidates) {
      for (const key of candidates) {
        if (list.includes(key)) return key;
      }
    }
    const normMatch = list.find((f) => String(f).toLowerCase().replace(/[^a-z0-9]/g, '') === norm);
    return normMatch || null;
  }

  return FINISH_HINT_DEFAULT_KEY[norm] || null;
}

function formatRefineSummary(serial, finish) {
  const parts = [];
  const cleanSerial = String(serial || '').trim();
  if (cleanSerial) parts.push(cleanSerial);
  if (finish && finish !== 'any') {
    const opt = REFINE_FINISH_OPTIONS.find((o) => o.value === finish);
    parts.push(opt ? opt.label : finish);
  }
  return parts.join(' · ');
}

// ── Utility Helpers ─────────────────────────────────────────────────────────

function esc(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function showToast(message, variant = 'info', durationMs = 3000) {
  const container = document.getElementById('toastContainer');
  if (!container) return;
  const el = document.createElement('div');
  el.className = `toast ${variant}`;
  el.textContent = message;
  container.appendChild(el);
  window.setTimeout(() => {
    el.remove();
  }, durationMs);
}

function cardImageUrl(imageBase, size = 'low') {
  if (!imageBase) return 'assets/icon.svg';
  if (imageBase.endsWith('.webp') || imageBase.endsWith('.png') || imageBase.endsWith('.jpg')) {
    return imageBase;
  }
  return `${imageBase}/${size}.webp`;
}

function formatSerial(localId, setOfficial) {
  if (!localId) return '';
  if (setOfficial && /^\d+$/.test(String(localId))) {
    return `#${localId}/${setOfficial}`;
  }
  return `#${localId}`;
}

function confidenceClass(score) {
  if (score >= 0.75) return 'badge-emerald';
  if (score >= 0.52) return 'badge-amber';
  return 'badge-danger';
}

function downloadFile(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// ── Service Worker Registration ─────────────────────────────────────────────

function registerServiceWorker() {
  if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1')) {
    navigator.serviceWorker.register('./sw.js').catch((err) => {
      console.warn('[pwa] SW registration skipped:', err?.message || err);
    });
  }
}

// ── Scanner Engine Dynamic Loader (Contract: docs/js/scanner-engine.js) ────

function isVisionModelReady() {
  return Boolean(
    state.scannerStatus.modelReady ||
      state.scannerMod?.getScannerStatus?.()?.modelReady
  );
}

function isVisionModelUnavailable() {
  if (isVisionModelReady()) return false;
  const st = state.scannerMod?.getScannerStatus?.();
  return Boolean(
    state.scannerStatus.modelFailed ||
      state.scannerStatus.mode === 'error' ||
      (st && st.indexLoaded && !st.modelReady && !st.modelLoading) ||
      (typeof navigator !== 'undefined' && navigator.onLine === false)
  );
}

function getModelProgressPct() {
  return Math.max(4, Math.min(99, Math.round((state.scannerStatus.progress ?? 0.15) * 100)));
}

function updateEngineUI(info) {
  const modStatus = state.scannerMod?.getScannerStatus?.() || {};
  const prevModelFailed = Boolean(state.scannerStatus.modelFailed);
  const nextModelReady = Boolean(
    info?.modelReady || info?.mode === 'full-ready' || modStatus.modelReady
  );
  const nextModelFailed =
    !nextModelReady &&
    Boolean(
      info?.stage === 'phash-only' ||
        info?.mode === 'error' ||
        (modStatus.indexLoaded && !modStatus.modelReady && !modStatus.modelLoading)
    );

  state.scannerStatus = {
    ...state.scannerStatus,
    ...info,
    modelReady: nextModelReady,
    modelFailed: nextModelFailed,
  };
  const mode = state.scannerStatus.mode || 'loading';
  const pct = Math.max(4, Math.min(100, Math.round((state.scannerStatus.progress ?? 0.2) * 100)));

  document.querySelectorAll('[data-engine-dot]').forEach((dot) => {
    dot.dataset.mode = mode;
  });

  const label =
    mode === 'full-ready'
      ? 'DINOv2 + OCR Ready'
      : mode === 'phash-ready'
        ? nextModelFailed
          ? 'Offline Fast Mode'
          : `Loading AI Vision (${pct}%)…`
        : mode === 'error'
          ? 'Offline / Manual Mode'
          : 'Loading Scanner…';

  const shortLabel =
    mode === 'full-ready'
      ? 'AI Ready'
      : mode === 'phash-ready'
        ? nextModelFailed
          ? 'Offline'
          : `AI ${pct}%`
        : mode === 'error'
          ? 'Manual'
          : 'Loading…';

  const labelEl = document.querySelector('[data-engine-label]');
  const shortEl = document.querySelector('[data-engine-short]');
  const subEl = document.querySelector('[data-engine-sub]');
  const barEl = document.querySelector('[data-engine-bar]');

  if (labelEl) labelEl.textContent = label;
  if (shortEl) shortEl.textContent = shortLabel;
  if (subEl) subEl.textContent = state.scannerStatus.message || '';
  if (barEl) barEl.style.width = `${mode === 'full-ready' ? 100 : pct}%`;

  const modeBadge = document.getElementById('settingsEngineModeBadge');
  const idxCountEl = document.getElementById('settingsIndexCount');
  const modelStateEl = document.getElementById('settingsModelState');

  if (modeBadge) {
    modeBadge.textContent = label;
    modeBadge.className = `badge ${mode === 'full-ready' ? 'badge-emerald' : mode === 'phash-ready' ? 'badge-amber' : ''}`;
  }
  if (idxCountEl) {
    const count = state.scannerStatus.count || modStatus.count || 0;
    idxCountEl.textContent = count > 0 ? count.toLocaleString() : '—';
  }
  if (modelStateEl) {
    modelStateEl.textContent =
      mode === 'full-ready'
        ? 'DINOv2-small Loaded'
        : nextModelFailed
          ? 'Offline (pHash Standby)'
          : mode === 'phash-ready'
            ? `Downloading DINOv2 (${pct}%)`
            : 'Not Loaded';
  }

  // Handle any scans queued while DINOv2 WASM was downloading
  const hasPending = state.scanQueue.some((q) => q.pendingModel);
  if (hasPending) {
    if (nextModelReady) {
      drainPendingModelQueue();
    } else if (nextModelFailed && !prevModelFailed) {
      renderScanQueue();
    } else {
      document.querySelectorAll('[data-pending-model-msg]').forEach((el) => {
        el.textContent = `Waiting for AI Vision model (${getModelProgressPct()}%)…`;
      });
    }
  }
}

async function bootScannerEngine() {
  try {
    const mod = await import('./scanner-engine.js');
    state.scannerMod = mod;
    const res = await mod.initScanner((info) => {
      updateEngineUI(info);
    });
    const status = mod.getScannerStatus ? mod.getScannerStatus() : {};
    updateEngineUI({
      count: res?.count || status?.count || 0,
      modelReady: Boolean(res?.modelReady || status?.modelReady),
      mode: res?.mode || (res?.modelReady ? 'full-ready' : 'phash-ready'),
      progress: res?.modelReady ? 1 : Math.max(state.scannerStatus.progress || 0.65, 0.65),
      message: res?.count
        ? `${res.count.toLocaleString()} cards indexed`
        : 'Scanner engine ready',
    });
  } catch (err) {
    console.warn('[app] scanner-engine.js unavailable or index pending:', err);
    updateEngineUI({
      mode: 'error',
      progress: 0,
      message: 'Vision index unavailable — use Manual Lookup ID',
    });
  }
}

// ── Tab Navigation ──────────────────────────────────────────────────────────

function switchTab(tabName) {
  state.activeTab = tabName;

  document.querySelectorAll('.tab-panel').forEach((panel) => {
    const match = panel.id === `tab-${tabName}`;
    panel.hidden = !match;
    panel.classList.toggle('is-active', match);
  });

  document.querySelectorAll('[data-tab]').forEach((btn) => {
    const match = btn.dataset.tab === tabName;
    btn.classList.toggle('is-active', match);
    btn.setAttribute('aria-selected', String(match));
  });

  // Pause camera automatically when leaving Scan tab to save mobile battery
  if (tabName !== 'scan' && state.camera?.active) {
    state.camera.stop();
    syncCameraButtonState();
  }

  if (tabName === 'portfolio') {
    renderPortfolioTab();
  } else if (tabName === 'condition') {
    mountConditionLabIfNeeded();
  } else if (tabName === 'settings') {
    renderSettingsTab();
    loadBenchmarks();
  }
}

/** A catalogue or portfolio card in the shape the Condition Lab takes, so its specimens match the real card. */
function labCard(c, finish = c.finish) {
  const id = c.id || c.cardId;
  return {
    id,
    name: c.name,
    serial: formatSerial(c.localId, c.setOfficial),
    setId: c.setId || String(id || '').split('-')[0],
    setName: c.setName || '',
    finish: finish || '',
    image: c.imageBase ? cardImageUrl(c.imageBase, 'high') : null,
  };
}

/** Cards on hand for the lab: what is waiting in the scan queue, then the portfolio. */
function labCards() {
  const scanned = state.scanQueue.filter((q) => q.candidates?.[q.selectedIdx]).map((q) => labCard(q.candidates[q.selectedIdx], q.finish));
  const owned = state.portfolio.map((item) => labCard({ ...item, id: item.cardId }));
  const seen = new Set();
  return [...scanned, ...owned].filter((c) => c.id && !seen.has(c.id) && seen.add(c.id));
}

function mountConditionLabIfNeeded() {
  if (state.conditionLabMounted) {
    // Follow the newest scan (or a changed finish), but leave a hand-picked card alone
    const next = labCards()[0];
    const key = next && `${next.id}|${next.finish}`;
    if (key && key !== state.labCardKey) state.conditionLab?.setCard?.(next);
    state.labCardKey = key;
    return;
  }
  const container = document.getElementById('conditionLabContainer');
  if (!container) return;
  try {
    state.conditionLab = renderConditionLab(container, {
      initialTier: 'NM',
      card: labCards()[0] || null,
      getCards: labCards,
      searchCards: (query) => (state.scannerMod?.searchCatalog?.(query, 12) || []).map((c) => labCard(c)),
    });
    state.conditionLabMounted = true;
    state.labCardKey = labCards()[0] ? `${labCards()[0].id}|${labCards()[0].finish}` : undefined;
  } catch (err) {
    console.error('[app] Failed to mount Condition Lab:', err);
    container.innerHTML = `<div class="empty-inline">Could not load Condition Lab.</div>`;
  }
}

function syncHeaderAndBadges() {
  const summary = summarizePortfolio(state.portfolio, state.settings);
  const formattedTotal = formatUsd(summary.totalCondAdj);
  document.querySelectorAll('[data-header-total]').forEach((el) => {
    el.textContent = formattedTotal;
  });

  const qCount = state.scanQueue.length;
  document.querySelectorAll('[data-queue-badge]').forEach((el) => {
    el.textContent = String(qCount);
    el.hidden = qCount === 0;
  });

  const pCount = summary.totalCards;
  document.querySelectorAll('[data-portfolio-badge]').forEach((el) => {
    el.textContent = String(pCount);
    el.hidden = pCount === 0;
  });
}

// ── Camera & Batch Scan Pipeline ────────────────────────────────────────────

function initCameraAndInputs() {
  const videoEl = document.getElementById('cameraVideo');
  const overlayEl = document.getElementById('ringOverlay');
  const statusPillEl = document.getElementById('ringStatusPill');
  const metricsBadgeEl = document.getElementById('ringMetricsBadge');
  const torchBtnEl = document.getElementById('torchBtn');
  const switchBtnEl = document.getElementById('switchCameraBtn');
  const shutterBtnEl = document.getElementById('shutterBtn');
  const fallbackEl = document.getElementById('cameraFallback');
  const zoomWrapEl = document.getElementById('cameraZoomWrap');
  const zoomSliderEl = document.getElementById('cameraZoomSlider');
  const zoomValueEl = document.getElementById('cameraZoomValue');

  let lastZoomReq = null;
  const syncCameraZoomUI = (active, zoom) => {
    if (!zoomWrapEl || !zoomSliderEl) return;
    if (active && zoom && zoom.supported && zoom.max > zoom.min) {
      const wasHidden = zoomWrapEl.hidden;
      zoomWrapEl.hidden = false;
      zoomSliderEl.min = String(zoom.min);
      zoomSliderEl.max = String(zoom.max);
      zoomSliderEl.step = String(zoom.step || 0.1);
      if (wasHidden || document.activeElement !== zoomSliderEl) {
        zoomSliderEl.value = String(zoom.current);
        if (zoomValueEl) {
          zoomValueEl.textContent = `${Number(zoom.current).toFixed(1)}×`;
        }
      }
    } else {
      zoomWrapEl.hidden = true;
      lastZoomReq = null;
    }
  };

  state.camera = new GreenRingCamera({
    videoEl,
    overlayEl,
    statusPillEl,
    torchBtnEl,
    switchBtnEl,
    shutterBtnEl,
    fallbackEl,
    onCapture: (canvas, meta) => {
      processInputImages([
        {
          canvas,
          filename: meta.source === 'camera-still-hd' ? 'camera-still-hd.jpg' : 'camera-capture.jpg',
          source: meta.source,
          assumeSingleCard: true,
          ringAligned: Boolean(meta.ringAligned),
          qualityMetrics: meta.qualityMetrics || null,
          captureMeta: meta.captureMeta || null,
        },
      ]);
    },
    onStateChange: ({ active, metrics, zoom }) => {
      syncCameraButtonState();
      syncCameraZoomUI(active, zoom);
      if (metricsBadgeEl) {
        if (active && metrics) {
          metricsBadgeEl.hidden = false;
          const blurTag = metrics.isBlurry ? ' · Blurry' : '';
          metricsBadgeEl.textContent = `Sharp ${metrics.sharpness} · Edge ${metrics.edgeContrast} · Glare ${Math.round(metrics.glareRatio * 100)}%${blurTag}`;
        } else {
          metricsBadgeEl.hidden = true;
        }
      }
    },
  });

  const applyZoomFromSlider = async () => {
    if (!zoomSliderEl) return;
    const target = Number(zoomSliderEl.value);
    if (!Number.isFinite(target) || target === lastZoomReq) return;
    lastZoomReq = target;
    if (zoomValueEl) {
      zoomValueEl.textContent = `${target.toFixed(1)}×`;
    }
    const applied = await state.camera?.setZoom(target);
    if (applied != null) {
      if (zoomValueEl) zoomValueEl.textContent = `${Number(applied).toFixed(1)}×`;
    } else {
      lastZoomReq = null;
    }
  };
  zoomSliderEl?.addEventListener('input', applyZoomFromSlider);
  zoomSliderEl?.addEventListener('change', applyZoomFromSlider);

  state.camera.setAutoCapture(Boolean(state.settings.autoCapture));

  // While the camera is opening, the bubble shows a short wait state instead of flicking back to idle
  const rigEl = document.getElementById('bubbleRig');
  const whileOpening = async (action) => {
    if (rigEl) rigEl.dataset.starting = 'true';
    try {
      await action();
    } finally {
      if (rigEl) delete rigEl.dataset.starting;
      syncCameraButtonState();
    }
  };
  const startCameraAction = () => whileOpening(() => state.camera.start());

  document.getElementById('startCameraHeroBtn')?.addEventListener('click', startCameraAction);
  document.getElementById('toggleCameraBtn')?.addEventListener('click', async () => {
    if (state.camera.active) {
      state.camera.stop();
      syncCameraButtonState();
    } else {
      await startCameraAction();
    }
  });
  torchBtnEl?.addEventListener('click', () => state.camera.toggleTorch());
  switchBtnEl?.addEventListener('click', () => whileOpening(() => state.camera.switchCamera()));
  shutterBtnEl?.addEventListener('click', () => state.camera.captureFrame('camera-manual'));

  const autoToggle = document.getElementById('autoCaptureToggle');
  if (autoToggle) {
    autoToggle.checked = Boolean(state.settings.autoCapture);
    autoToggle.addEventListener('change', async () => {
      state.settings.autoCapture = autoToggle.checked;
      state.camera.setAutoCapture(autoToggle.checked);
      await saveSettings(state.settings);
      showToast(autoToggle.checked ? 'Auto-Capture enabled when ring locks green' : 'Auto-Capture disabled');
    });
  }

  const fileInputEl = document.getElementById('batchFileInput');
  const triggerUpload = () => fileInputEl?.click();
  document.getElementById('uploadTriggerBtn')?.addEventListener('click', triggerUpload);
  document.getElementById('heroUploadBtn')?.addEventListener('click', triggerUpload);

  const nativeHdInputEl = document.getElementById('nativeHdCameraInput');
  document.getElementById('nativeHdCameraBtn')?.addEventListener('click', () => {
    nativeHdInputEl?.click();
  });
  nativeHdInputEl?.addEventListener('change', async (ev) => {
    const files = Array.from(ev.target.files || []).filter(
      (f) => f && (!f.type || f.type.startsWith('image/'))
    );
    nativeHdInputEl.value = '';
    if (!files.length) return;
    const loaded = [];
    for (const file of files) {
      try {
        const canvas = await imageBlobToCanvas(file);
        loaded.push({
          canvas,
          filename: file.name || 'native-hd-camera.jpg',
          source: 'native-hd-camera',
          assumeSingleCard: true,
          ringAligned: true,
        });
      } catch (err) {
        console.warn('[camera] Could not decode native HD photo:', file.name, err);
      }
    }
    if (loaded.length) {
      processInputImages(loaded);
    }
  });

  wireBatchImageInputs({
    fileInputEl,
    dropZoneEl: document.getElementById('dropZone'),
    isPasteEnabled: () => state.activeTab === 'scan' && document.getElementById('searchModal')?.hidden,
    onImages: (items) => {
      processInputImages(items.map((it) => ({ ...it, assumeSingleCard: false })));
    },
  });
}

function syncCameraButtonState() {
  const active = Boolean(state.camera?.active);
  const btn = document.getElementById('toggleCameraBtn');
  const label = document.getElementById('toggleCameraLabel');
  if (btn) btn.classList.toggle('is-active', active);
  if (label) label.textContent = active ? 'Stop' : 'Start';

  // Bring the "Ready for a card" bubble back when the camera stops. A failed start leaves its own message showing.
  const rig = document.getElementById('bubbleRig');
  if (!rig || (!active && rig.dataset.starting)) return;
  rig.dataset.camera = active ? 'live' : 'idle';
  const fallback = document.getElementById('cameraFallback');
  if (!active && fallback?.hidden) {
    fallback.hidden = false;
    const msg = fallback.querySelector('[data-camera-fallback-msg]');
    if (msg) msg.textContent = 'Line it up inside the green corners and it scans by itself.';
  }
}

function updateProcessingBanner(text) {
  const banner = document.getElementById('scanProcessingBanner');
  const textEl = document.getElementById('scanProcessingText');
  if (!banner) return;
  banner.hidden = state.processingCount <= 0;
  if (text && textEl) textEl.textContent = text;
}

async function identifyQueuedItem(qid, { forcePhashOnly = false } = {}) {
  const qItem = state.scanQueue.find((q) => q.qid === qid);
  if (!qItem || !qItem.cropCanvas || !state.scannerMod?.identifyCard) return;

  qItem.identifying = true;
  renderScanQueue();

  try {
    const idRes = await state.scannerMod.identifyCard(qItem.cropCanvas, {
      topK: 5,
      useOcr: Boolean(state.settings.useOcr),
      forcePhashOnly: Boolean(forcePhashOnly),
      qualityMetrics: qItem.qualityMetrics || null,
    });
    const latest = state.scanQueue.find((q) => q.qid === qid);
    if (!latest) return;

    const candidates = Array.isArray(idRes?.candidates) ? idRes.candidates : [];
    const initialFinish = resolvePricingFinish(idRes?.suggestedFinish, null);
    latest.lastScanResult = idRes || null;
    latest.baseCandidates = candidates.slice();
    latest.baseLookAlikeWarning = Boolean(idRes?.lookAlikeWarning);
    latest.baseLookAlikeReason = idRes?.lookAlikeReason || null;
    latest.refineSerial = idRes?.ocr?.normalizedSerial || idRes?.numberReader?.freeRead?.text || '';
    latest.refineFinish = 'any';
    latest.refinedActive = false;
    latest.suggestedFinish = idRes?.suggestedFinish || null;
    if (!latest.userChangedFinish && initialFinish) {
      latest.finish = initialFinish;
    }
    latest.candidates = candidates;
    latest.selectedIdx = 0;
    latest.lookAlikeWarning = Boolean(idRes?.lookAlikeWarning);
    latest.lookAlikeReason = idRes?.lookAlikeReason || null;
    latest.ocr = idRes?.ocr || null;
    latest.mode = idRes?.mode || (forcePhashOnly ? 'phash-only' : 'manual');
    latest.timingsMs = idRes?.timingsMs || null;
    latest.quality = idRes?.quality || latest.qualityMetrics || null;
    latest.pendingModel = false;
    latest.identifying = false;
    latest.pricing = null;
    latest.pricingLoading = candidates.length > 0;

    renderScanQueue();
    syncHeaderAndBadges();

    if (candidates[0]) {
      loadPricingForQueueItem(latest.qid);
    }
  } catch (err) {
    console.warn('[scan] identifyQueuedItem failed:', err);
    const latest = state.scanQueue.find((q) => q.qid === qid);
    if (latest) {
      latest.identifying = false;
      renderScanQueue();
    }
  }
}

async function drainPendingModelQueue() {
  if (state.drainingPendingQueue || !isVisionModelReady()) return;
  state.drainingPendingQueue = true;
  try {
    while (isVisionModelReady()) {
      const next = state.scanQueue.find((q) => q.pendingModel && !q.identifying && q.cropCanvas);
      if (!next) break;
      await identifyQueuedItem(next.qid, { forcePhashOnly: false });
    }
  } finally {
    state.drainingPendingQueue = false;
  }
}

async function processInputImages(imageItems) {
  if (!imageItems.length) return;
  state.processingCount += imageItems.length;
  updateProcessingBanner(`Detecting & identifying ${imageItems.length} photo${imageItems.length > 1 ? 's' : ''}…`);

  try {
    for (const item of imageItems) {
      let crops = [];
      if (state.scannerMod?.detectCardsInImage) {
        try {
          crops = await state.scannerMod.detectCardsInImage(item.canvas, {
            maxCards: item.assumeSingleCard ? 1 : 9,
            assumeSingleCard: Boolean(item.assumeSingleCard),
            ringAligned: Boolean(item.ringAligned),
          });
        } catch (err) {
          console.warn('[scan] detectCardsInImage failed, using full frame:', err);
        }
      }

      if (!Array.isArray(crops) || crops.length === 0) {
        crops = [
          {
            quad: null,
            cropCanvas: item.canvas,
            previewDataUrl: item.canvas.toDataURL('image/jpeg', 0.85),
            confidence: 0.5,
          },
        ];
      }

      for (const crop of crops) {
        const cropQuality = item.qualityMetrics || analyzeCanvasQuality(crop.cropCanvas) || null;
        const modelReadyNow = isVisionModelReady();

        if (!modelReadyNow) {
          // Never silently run low-accuracy pHash-only while DINOv2 WASM is still loading!
          const qItem = {
            qid: generateUid(),
            previewDataUrl: crop.previewDataUrl || crop.cropCanvas.toDataURL('image/jpeg', 0.85),
            cropCanvas: crop.cropCanvas,
            lastScanResult: null,
            baseCandidates: [],
            baseLookAlikeWarning: false,
            baseLookAlikeReason: null,
            refineSerial: '',
            refineFinish: 'any',
            refinedActive: false,
            suggestedFinish: null,
            userChangedFinish: false,
            candidates: [],
            selectedIdx: 0,
            lookAlikeWarning: false,
            lookAlikeReason: null,
            ocr: null,
            mode: 'pending-model',
            pendingModel: true,
            identifying: false,
            geminiLoading: false,
            qualityMetrics: cropQuality,
            quality: cropQuality,
            timingsMs: null,
            finish: 'holofoil',
            condition: 'NM',
            qty: 1,
            pricing: null,
            pricingLoading: false,
            sourceLabel: item.filename || item.source || 'scan',
          };
          state.scanQueue.unshift(qItem);
          renderScanQueue();
          syncHeaderAndBadges();
          if (isVisionModelReady()) {
            drainPendingModelQueue();
          }
          continue;
        }

        let idRes = null;
        if (state.scannerMod?.identifyCard) {
          try {
            idRes = await state.scannerMod.identifyCard(crop.cropCanvas, {
              topK: 5,
              useOcr: Boolean(state.settings.useOcr),
              qualityMetrics: cropQuality,
            });
          } catch (err) {
            console.warn('[scan] identifyCard failed:', err);
          }
        }

        const candidates = Array.isArray(idRes?.candidates) ? idRes.candidates : [];
        const initialFinish = resolvePricingFinish(idRes?.suggestedFinish, null);
        const qItem = {
          qid: generateUid(),
          previewDataUrl: crop.previewDataUrl || crop.cropCanvas.toDataURL('image/jpeg', 0.85),
          cropCanvas: crop.cropCanvas,
          lastScanResult: idRes || null,
          baseCandidates: candidates.slice(),
          baseLookAlikeWarning: Boolean(idRes?.lookAlikeWarning),
          baseLookAlikeReason: idRes?.lookAlikeReason || null,
          refineSerial: idRes?.ocr?.normalizedSerial || idRes?.numberReader?.freeRead?.text || '',
          refineFinish: 'any',
          refinedActive: false,
          suggestedFinish: idRes?.suggestedFinish || null,
          userChangedFinish: false,
          candidates,
          selectedIdx: 0,
          lookAlikeWarning: Boolean(idRes?.lookAlikeWarning),
          lookAlikeReason: idRes?.lookAlikeReason || null,
          ocr: idRes?.ocr || null,
          mode: idRes?.mode || 'manual',
          pendingModel: false,
          identifying: false,
          geminiLoading: false,
          qualityMetrics: cropQuality,
          quality: idRes?.quality || cropQuality || null,
          timingsMs: idRes?.timingsMs || null,
          finish: initialFinish || 'holofoil',
          condition: 'NM',
          qty: 1,
          pricing: null,
          pricingLoading: candidates.length > 0,
          sourceLabel: item.filename || item.source || 'scan',
        };

        state.scanQueue.unshift(qItem);
        renderScanQueue();
        syncHeaderAndBadges();

        if (candidates[0]) {
          loadPricingForQueueItem(qItem.qid);
        }
      }
      state.processingCount = Math.max(0, state.processingCount - 1);
    }
  } finally {
    state.processingCount = 0;
    updateProcessingBanner('');
  }
}

// ── Optional 1-Tap Free Gemini 2.5 Flash Vision Rescue ──────────────────────

function extractBase64JpegFromQueueItem(qItem) {
  let dataUrl = '';
  if (qItem.cropCanvas) {
    try {
      dataUrl = qItem.cropCanvas.toDataURL('image/jpeg', 0.9);
    } catch {
      dataUrl = qItem.previewDataUrl || '';
    }
  } else {
    dataUrl = qItem.previewDataUrl || '';
  }
  const m = String(dataUrl).match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/);
  if (!m) return null;
  return { mimeType: m[1], base64: m[2] };
}

function pickBestCatalogMatchForGemini({ name, number, setName }) {
  if (!state.scannerMod?.searchCatalog) return null;
  const cleanName = String(name || '').trim();
  const cleanNumRaw = String(number || '').trim();
  const cleanSet = String(setName || '').trim();
  const numParts = cleanNumRaw.split('/');
  const localRaw = (numParts[0] || '').replace(/^#/, '').trim();
  const localNz = localRaw.replace(/^([A-Za-z]*)0+(\d+)$/, '$1$2').toLowerCase();
  const setTotal = numParts[1] ? parseInt(numParts[1].replace(/\D/g, ''), 10) : null;

  const queries = [];
  if (cleanName && localRaw) queries.push(`${cleanName} ${localRaw}`);
  if (cleanName && cleanSet) queries.push(`${cleanName} ${cleanSet}`);
  if (cleanName) queries.push(cleanName);
  if (localRaw) queries.push(localRaw);

  const byId = new Map();
  for (const q of queries) {
    const hits = state.scannerMod.searchCatalog(q, 25) || [];
    for (const h of hits) {
      if (h?.id && !byId.has(h.id)) byId.set(h.id, h);
    }
    if (byId.size >= 40) break;
  }

  if (byId.size === 0) return null;

  const norm = (s) => String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  const targetName = norm(cleanName);
  const targetSet = norm(cleanSet);

  let best = null;
  let bestScore = -1;
  for (const card of byId.values()) {
    let sc = 0;
    const cName = norm(card.name);
    const cSet = norm(card.setName);
    const cLocalRaw = String(card.localId || '').trim().toLowerCase();
    const cLocalNz = cLocalRaw.replace(/^([a-z]*)0+(\d+)$/, '$1$2');

    if (targetName && cName === targetName) sc += 50;
    else if (targetName && (cName.includes(targetName) || targetName.includes(cName))) sc += 30;

    if (localNz && (cLocalRaw === localRaw.toLowerCase() || cLocalNz === localNz)) sc += 60;
    if (Number.isFinite(setTotal) && card.setOfficial != null && Number(card.setOfficial) === setTotal) sc += 35;
    if (targetSet && cSet && (cSet === targetSet || cSet.includes(targetSet) || targetSet.includes(cSet))) sc += 25;

    if (sc > bestScore) {
      bestScore = sc;
      best = card;
    }
  }
  return bestScore >= 30 ? best : null;
}

async function runGeminiRescueForQueueItem(qid) {
  const qItem = state.scanQueue.find((q) => q.qid === qid);
  if (!qItem || qItem.geminiLoading) return;

  const apiKey = getGeminiApiKey();
  if (!apiKey) {
    showToast('Add a free Google AI Studio (Gemini) API key in Benchmarks & Settings to use AI Identify', 'warning', 4500);
    switchTab('settings');
    window.setTimeout(() => {
      const inp = document.getElementById('geminiKeyInput');
      if (inp) {
        inp.scrollIntoView({ behavior: 'smooth', block: 'center' });
        inp.focus();
      }
    }, 150);
    return;
  }

  const imgPayload = extractBase64JpegFromQueueItem(qItem);
  if (!imgPayload) {
    showToast('No card image available to send to Gemini', 'warning');
    return;
  }

  qItem.geminiLoading = true;
  renderScanQueue();

  try {
    const resp = await fetch(`${GEMINI_VISION_URL}?key=${encodeURIComponent(apiKey)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [
          {
            parts: [
              {
                text: 'Identify this Pokémon TCG card. Return ONLY a JSON object with exact keys {"name": string, "number": string, "setName": string}. Use the English card name (e.g. "Charizard ex", "Zekrom-EX"), the bottom printed number (e.g. "199/165" or "BW38"), and English set name if known. No markdown.',
              },
              {
                inline_data: {
                  mime_type: imgPayload.mimeType,
                  data: imgPayload.base64,
                },
              },
            ],
          },
        ],
        generationConfig: {
          responseMimeType: 'application/json',
          temperature: 0.1,
        },
      }),
    });

    if (!resp.ok) {
      const errBody = await resp.text().catch(() => '');
      throw new Error(`Gemini API HTTP ${resp.status}${errBody ? `: ${errBody.slice(0, 120)}` : ''}`);
    }

    const data = await resp.json();
    const rawText =
      data?.candidates?.[0]?.content?.parts
        ?.map((p) => p.text || '')
        .join('')
        .trim() || '';
    const cleanedJson = rawText.replace(/^```(?:json)?\s*/i, '').replace(/```\s*$/i, '').trim();
    const parsed = JSON.parse(cleanedJson);
    const gName = String(parsed?.name || '').trim();
    const gNum = String(parsed?.number || '').trim();
    const gSet = String(parsed?.setName || '').trim();

    const latest = state.scanQueue.find((q) => q.qid === qid);
    if (!latest) return;
    latest.geminiLoading = false;

    const match = pickBestCatalogMatchForGemini({ name: gName, number: gNum, setName: gSet });
    if (match) {
      const normalized = { ...match, score: 0.99, geminiMatch: true };
      const existingIdx = latest.candidates.findIndex((c) => c.id === match.id);
      if (existingIdx >= 0) {
        latest.candidates.splice(existingIdx, 1);
      }
      latest.candidates.unshift(normalized);
      latest.selectedIdx = 0;
      latest.pendingModel = false;
      latest.identifying = false;
      latest.mode = 'gemini-rescue';
      latest.lookAlikeWarning = false;
      latest.lookAlikeReason = null;
      latest.refinedActive = false;
      latest.userChangedFinish = false;
      latest.pricing = null;
      latest.pricingLoading = true;
      renderScanQueue();
      syncHeaderAndBadges();
      await loadPricingForQueueItem(latest.qid, true);
      showToast(`Gemini identified: ${match.name} (${formatSerial(match.localId, match.setOfficial)} · ${match.setName})`, 'success', 4000);
    } else {
      renderScanQueue();
      const queryHint = `${gName} ${gNum.split('/')[0] || ''}`.trim();
      showToast(`Gemini read "${queryHint || gSet}" — pick exact print from catalog`, 'warning', 4500);
      openSearchModal(qid);
      const inp = document.getElementById('catalogSearchInput');
      if (inp && queryHint) {
        inp.value = queryHint;
        runCatalogSearch(queryHint);
      }
    }
  } catch (err) {
    console.warn('[gemini] Vision rescue failed:', err);
    const latest = state.scanQueue.find((q) => q.qid === qid);
    if (latest) {
      latest.geminiLoading = false;
      renderScanQueue();
    }
    showToast(`Gemini Identify failed: ${err?.message || 'check API key / network'}`, 'error', 4500);
  }
}

async function loadPricingForQueueItem(qid, forceRefresh = false) {
  const qItem = state.scanQueue.find((q) => q.qid === qid);
  if (!qItem) return;
  const card = qItem.candidates[qItem.selectedIdx];
  if (!card) return;

  qItem.pricingLoading = true;
  renderScanQueue();

  try {
    const bundle = await fetchCardPricing(card, { forceRefresh });
    const latest = state.scanQueue.find((q) => q.qid === qid);
    if (!latest) return;
    latest.pricing = bundle;
    latest.pricingLoading = false;
    if (bundle.availableFinishes?.length) {
      if (!latest.userChangedFinish) {
        const activeRefineFinish =
          latest.refinedActive && latest.refineFinish && latest.refineFinish !== 'any'
            ? latest.refineFinish
            : null;
        const matchedFinish =
          resolvePricingFinish(activeRefineFinish, bundle.availableFinishes) ||
          resolvePricingFinish(latest.suggestedFinish, bundle.availableFinishes);
        if (matchedFinish) {
          latest.finish = matchedFinish;
        } else if (!bundle.availableFinishes.includes(latest.finish)) {
          latest.finish = bundle.defaultFinish || bundle.availableFinishes[0];
        }
      } else if (!bundle.availableFinishes.includes(latest.finish)) {
        latest.finish = bundle.defaultFinish || bundle.availableFinishes[0];
      }
    }
    renderScanQueue();
  } catch (err) {
    console.warn('[pricing] Queue item pricing failed:', err);
    const latest = state.scanQueue.find((q) => q.qid === qid);
    if (latest) {
      latest.pricingLoading = false;
      renderScanQueue();
    }
  }
}

async function applyRefineToQueueItem(qid) {
  const qItem = state.scanQueue.find((q) => q.qid === qid);
  if (!qItem || !qItem.lastScanResult) return;
  if (typeof state.scannerMod?.refineCardMatch !== 'function') {
    showToast('Match refinement requires the updated scanner engine — reload to update', 'warning');
    return;
  }

  // Read live DOM values in case input/select changed before state sync
  const queueList = document.getElementById('scanQueueList');
  let cardEl = null;
  if (queueList) {
    for (const el of queueList.querySelectorAll('.review-card[data-qid]')) {
      if (el.dataset.qid === qid) {
        cardEl = el;
        break;
      }
    }
  }
  const serialInput = cardEl?.querySelector('[data-qaction="refine-serial"]');
  const finishSelect = cardEl?.querySelector('[data-qaction="refine-finish"]');
  const serial = serialInput ? String(serialInput.value || '') : String(qItem.refineSerial || '');
  const finish = finishSelect ? String(finishSelect.value || 'any') : String(qItem.refineFinish || 'any');

  qItem.refineSerial = serial;
  qItem.refineFinish = finish;

  let res = null;
  try {
    res = await state.scannerMod.refineCardMatch(qItem.lastScanResult, {
      serial,
      finish,
      topK: 5,
    });
  } catch (err) {
    console.warn('[scan] refineCardMatch failed:', err);
    showToast('Could not refine card match — try another serial or finish', 'warning');
    return;
  }

  const nextCandidates = Array.isArray(res?.candidates) ? res.candidates : [];
  if (nextCandidates.length === 0) {
    showToast('No catalog matches found for that serial/finish filter', 'warning');
    return;
  }

  const prevCardId = qItem.candidates[qItem.selectedIdx]?.id || null;
  const nextCardId = nextCandidates[0]?.id || null;
  const cardChanged = prevCardId !== nextCardId;

  qItem.candidates = nextCandidates;
  qItem.selectedIdx = 0;
  qItem.lookAlikeWarning = Boolean(res.lookAlikeWarning);
  qItem.lookAlikeReason = res.lookAlikeReason || null;
  qItem.refinedActive = Boolean(serial.trim() || finish !== 'any');
  if (res.suggestedFinish !== undefined) {
    qItem.suggestedFinish = res.suggestedFinish || null;
  }

  const explicitFinish = finish && finish !== 'any' ? finish : null;
  const availFinishes = !cardChanged ? qItem.pricing?.availableFinishes : null;
  const syncedExplicit = explicitFinish ? resolvePricingFinish(explicitFinish, availFinishes) : null;
  const syncedSuggested = res.suggestedFinish
    ? resolvePricingFinish(res.suggestedFinish, availFinishes)
    : null;

  if (syncedExplicit) {
    qItem.finish = syncedExplicit;
    qItem.userChangedFinish = false;
  } else if (syncedSuggested && (!qItem.userChangedFinish || cardChanged)) {
    qItem.finish = syncedSuggested;
    qItem.userChangedFinish = false;
  } else if (cardChanged) {
    qItem.userChangedFinish = false;
  }

  if (cardChanged) {
    qItem.pricing = null;
    qItem.pricingLoading = true;
  }

  renderScanQueue();
  syncHeaderAndBadges();
  await loadPricingForQueueItem(qItem.qid);
}

async function resetRefineForQueueItem(qid) {
  const qItem = state.scanQueue.find((q) => q.qid === qid);
  if (!qItem) return;

  const prevCardId = qItem.candidates[qItem.selectedIdx]?.id || null;
  const restored =
    Array.isArray(qItem.baseCandidates) && qItem.baseCandidates.length > 0
      ? qItem.baseCandidates.slice()
      : qItem.candidates;
  const nextCardId = restored[0]?.id || null;
  const cardChanged = prevCardId !== nextCardId;

  qItem.candidates = restored;
  qItem.selectedIdx = 0;
  qItem.lookAlikeWarning = Boolean(qItem.baseLookAlikeWarning);
  qItem.lookAlikeReason = qItem.baseLookAlikeReason || null;
  qItem.refineSerial = '';
  qItem.refineFinish = 'any';
  qItem.refinedActive = false;
  qItem.suggestedFinish = qItem.lastScanResult?.suggestedFinish || null;
  qItem.userChangedFinish = false;

  const baseFinish = resolvePricingFinish(
    qItem.suggestedFinish,
    !cardChanged ? qItem.pricing?.availableFinishes : null
  );
  if (baseFinish) {
    qItem.finish = baseFinish;
  } else if (cardChanged) {
    qItem.finish = 'holofoil';
  } else if (qItem.pricing?.defaultFinish) {
    qItem.finish = qItem.pricing.defaultFinish;
  }

  if (cardChanged) {
    qItem.pricing = null;
    qItem.pricingLoading = restored.length > 0;
  }

  renderScanQueue();
  syncHeaderAndBadges();
  if (qItem.candidates[0]) {
    await loadPricingForQueueItem(qItem.qid);
  }
}

// ── Render Scan Review Queue ────────────────────────────────────────────────

function renderScanQueue() {
  const listEl = document.getElementById('scanQueueList');
  const countPill = document.getElementById('queueCountPill');
  const addAllBtn = document.getElementById('addAllHighConfBtn');
  const clearBtn = document.getElementById('clearQueueBtn');
  if (!listEl) return;

  // Preserve active Refine serial input focus & cursor position across async re-renders (e.g. pricing arrival)
  let focusedRefine = null;
  const activeEl = document.activeElement;
  if (
    activeEl &&
    listEl.contains(activeEl) &&
    activeEl.matches?.('[data-qaction="refine-serial"]') &&
    activeEl.dataset?.qid
  ) {
    focusedRefine = {
      qid: activeEl.dataset.qid,
      start: activeEl.selectionStart,
      end: activeEl.selectionEnd,
    };
  }

  const count = state.scanQueue.length;
  if (countPill) countPill.textContent = String(count);

  const highConfCount = state.scanQueue.filter((q) => {
    const top = q.candidates[q.selectedIdx];
    return top && (top.score ?? 1) >= 0.75;
  }).length;

  if (addAllBtn) {
    addAllBtn.hidden = highConfCount === 0;
    addAllBtn.textContent = `Add High-Conf (${highConfCount})`;
  }
  if (clearBtn) {
    clearBtn.hidden = count === 0;
  }

  if (count === 0) {
    listEl.innerHTML = `
      <div class="empty-state-card">
        <svg width="72" height="72" viewBox="0 0 48 48" fill="none" aria-hidden="true"><rect x="6" y="11" width="22" height="30" rx="5" transform="rotate(-14 17 26)" fill="#f29a72" stroke="#2f2747" stroke-width="3"/><rect x="18" y="9" width="22" height="30" rx="5" transform="rotate(8 29 24)" fill="#fff" stroke="#2f2747" stroke-width="3"/><circle cx="29" cy="24" r="5" fill="#ffc94a" stroke="#2f2747" stroke-width="2.6"/></svg>
        <h3>No cards yet</h3>
        <p>Check each match here before it joins your portfolio.</p>
      </div>
    `;
    return;
  }

  listEl.innerHTML = state.scanQueue.map((q) => renderReviewQueueCard(q)).join('');

  if (focusedRefine) {
    for (const el of listEl.querySelectorAll('[data-qaction="refine-serial"]')) {
      if (el.dataset.qid === focusedRefine.qid) {
        el.focus({ preventScroll: true });
        if (typeof focusedRefine.start === 'number' && typeof focusedRefine.end === 'number') {
          try {
            el.setSelectionRange(focusedRefine.start, focusedRefine.end);
          } catch {
            // ignore unsupported input selection ranges
          }
        }
        break;
      }
    }
  }
}

function renderBlurWarningHtml(q) {
  const isBlurry = Boolean(q.quality?.isBlurry || q.qualityMetrics?.isBlurry);
  if (!isBlurry) return '';
  const ocrSkipNote = q.ocr?.skippedLowSharpness
    ? ' (OCR skipped automatically to avoid blurry text errors.)'
    : '';
  return `
    <div class="lookalike-banner" data-blur-warning role="alert" style="background:#ffe3df;border-color:rgba(200,55,45,0.42);color:#7d1712;">
      <span>📷</span>
      <div>
        <strong style="color:#a3211a;">Blurry photo</strong> — pull back 2–4 in &amp; retake for best accuracy, or tap <strong>AI Identify (Gemini)</strong>.${esc(ocrSkipNote)}
      </div>
    </div>
  `;
}

function renderGeminiButtonHtml(q) {
  if (!q.cropCanvas && !q.previewDataUrl) return '';
  const hasKey = Boolean(getGeminiApiKey());
  const title = hasKey
    ? 'Identify this card using your free Google AI Studio (Gemini 2.5 Flash) key'
    : 'Add a free Google AI Studio (Gemini) API key in Benchmarks & Settings to enable 1-tap Gemini Vision rescue';
  return `
    <button class="btn btn-secondary btn-sm" type="button" data-qaction="gemini-rescue" data-qid="${esc(q.qid)}" title="${esc(title)}" ${q.geminiLoading ? 'disabled' : ''}>
      ${q.geminiLoading ? 'Gemini Identifying…' : '✨ AI Identify (Gemini)'}
    </button>
  `;
}

function renderRefineMatchHtml(q) {
  if (!q.lastScanResult || typeof state.scannerMod?.refineCardMatch !== 'function') return '';
  const serialVal = String(q.refineSerial || '');
  const finishVal = String(q.refineFinish || 'any');
  const canReset = Boolean(q.refinedActive || serialVal.trim() || finishVal !== 'any');
  const summaryText = q.refinedActive ? formatRefineSummary(serialVal, finishVal) : '';

  return `
    <div data-refine-bar style="display:flex;flex-direction:column;gap:6px;padding:8px 10px;border-radius:10px;background:rgba(148,163,184,0.06);border:1px solid var(--border-subtle);">
      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;">
        <span class="field-label">Refine Match</span>
        ${summaryText ? `<span class="badge badge-emerald" data-refine-status>Refined by: ${esc(summaryText)}</span>` : ''}
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
        <input
          type="text"
          class="text-input"
          data-qaction="refine-serial"
          data-qid="${esc(q.qid)}"
          placeholder="Serial # e.g. 51/99, BW38"
          aria-label="Refine by card serial number"
          value="${esc(serialVal)}"
          style="flex:1 1 130px;min-width:0;min-height:32px;padding:5px 9px;font-size:0.84rem;"
        />
        <select
          class="select-input"
          data-qaction="refine-finish"
          data-qid="${esc(q.qid)}"
          aria-label="Refine by card finish"
          style="flex:1 1 125px;min-width:0;min-height:32px;padding:5px 8px;font-size:0.84rem;"
        >
          ${REFINE_FINISH_OPTIONS.map(
            (opt) => `<option value="${esc(opt.value)}" ${opt.value === finishVal ? 'selected' : ''}>${esc(opt.label)}</option>`
          ).join('')}
        </select>
        <button
          class="btn btn-secondary btn-sm"
          type="button"
          data-qaction="refine-apply"
          data-qid="${esc(q.qid)}"
        >Refine</button>
        <button
          class="btn btn-ghost btn-sm"
          type="button"
          data-qaction="refine-clear"
          data-qid="${esc(q.qid)}"
          ${canReset ? '' : 'disabled'}
        >Reset</button>
      </div>
    </div>
  `;
}

function renderReviewQueueCard(q) {
  const blurWarningHtml = renderBlurWarningHtml(q);
  const geminiBtnHtml = renderGeminiButtonHtml(q);

  // Pending AI Vision model card (never silently falls back to garbage pHash-only while DINOv2 loads)
  if (q.pendingModel) {
    const unavailable = isVisionModelUnavailable();
    const pct = getModelProgressPct();
    const statusText = q.identifying
      ? 'Running AI Vision identification…'
      : unavailable
        ? 'AI Vision model unavailable offline. Retry online, use Fast Offline Match, or pick manually.'
        : `Waiting for AI Vision model (${pct}%)…`;
    return `
      <article class="review-card" data-qid="${esc(q.qid)}" data-pending-model="true">
        <div class="review-card-top">
          <div class="thumb-box">
            <img src="${esc(q.previewDataUrl)}" alt="Captured card crop" />
            <span class="thumb-tag">Queued</span>
          </div>
          <div class="review-meta">
            <div class="review-header-row">
              <h3 class="review-card-name" data-pending-model-msg>${esc(statusText)}</h3>
              <button class="btn btn-ghost btn-sm" type="button" data-qaction="dismiss" data-qid="${esc(q.qid)}">✕</button>
            </div>
            <p class="review-card-set">Queued automatically — full DINOv2 identification starts as soon as the model finishes loading.</p>
            <div class="review-badges" style="margin-top:8px;">
              ${unavailable ? `<button class="btn btn-secondary btn-sm" type="button" data-qaction="run-fast-offline" data-qid="${esc(q.qid)}">Try Fast Offline Match</button>` : `<span class="badge badge-amber">Queued for DINOv2</span>`}
              ${geminiBtnHtml}
              <button class="btn btn-ghost btn-sm" type="button" data-qaction="override" data-qid="${esc(q.qid)}">Manual Search</button>
            </div>
          </div>
        </div>
        ${blurWarningHtml}
      </article>
    `;
  }

  const card = q.candidates[q.selectedIdx] || null;
  if (!card) {
    return `
      <article class="review-card" data-qid="${esc(q.qid)}">
        <div class="review-card-top">
          <div class="thumb-box">
            <img src="${esc(q.previewDataUrl)}" alt="Captured card crop" />
            <span class="thumb-tag">Crop</span>
          </div>
          <div class="review-meta">
            <div class="review-header-row">
              <h3 class="review-card-name">No Automatic Match</h3>
              <button class="btn btn-ghost btn-sm" type="button" data-qaction="dismiss" data-qid="${esc(q.qid)}">✕</button>
            </div>
            <p class="review-card-set">Vision index not loaded or card unreadable. Pick it manually or try Gemini rescue below.</p>
            <div class="review-badges">
              <button class="btn btn-primary btn-sm" type="button" data-qaction="override" data-qid="${esc(q.qid)}">Search / Pick Card</button>
              ${geminiBtnHtml}
            </div>
          </div>
        </div>
        ${blurWarningHtml}
      </article>
    `;
  }

  const scorePct = Math.round((card.score ?? 1) * 100);
  const confCls = confidenceClass(card.score ?? 1);
  const finishes = q.pricing?.availableFinishes?.length ? q.pricing.availableFinishes : [q.finish || 'holofoil'];
  const condDef = getConditionByCode(q.condition) || CONDITIONS[0];

  const virtualItem = {
    cardId: card.id,
    name: card.name,
    localId: card.localId,
    setId: card.setId,
    setName: card.setName,
    finish: q.finish,
    condition: q.condition,
    qty: q.qty,
    pricing: q.pricing,
  };
  const val = valuateItem(virtualItem, state.settings);
  const links = buildDeepLinks(card, q.pricing, q.finish);
  const priceSourceLine = formatPriceSourceStrip(q.pricing, q.finish, state.settings, {
    loading: q.pricingLoading,
    condition: q.condition,
  });

  const ocrTag = q.ocr?.normalizedSerial
    ? `<span class="badge">OCR #${esc(q.ocr.normalizedSerial)}</span>`
    : q.ocr?.skippedLowSharpness
      ? `<span class="badge badge-amber" title="OCR skipped because image text strips were too blurry">OCR Skipped (Blurry)</span>`
      : '';
  const timingTag =
    q.mode === 'gemini-rescue'
      ? `<span class="badge badge-emerald">Gemini Vision</span>`
      : q.timingsMs?.total
        ? `<span class="badge">${Math.round(q.timingsMs.total)}ms · ${esc(q.mode)}</span>`
        : '';
  const sourceBadge =
    q.pricing?.sources?.tcgplayer === 'tcgcsv-fallback'
      ? `<span class="badge badge-amber" title="Loaded from offline TCGCSV fallback snapshot (USD)">TCGCSV Fallback (USD)</span>`
      : q.pricing?.sources?.tcgplayer === 'tcgdex-live'
        ? `<span class="badge badge-emerald">TCGplayer Live (USD)</span>`
        : '';
  const spreadBadge = val.spreadWarning
    ? `<span class="badge badge-danger" title="TCGplayer Market is ${val.spreadRatio}x Cardmarket USD Trend — possible buyout spike">⚠ Buyout Spread ${val.spreadRatio}×</span>`
    : '';

  const altPillsHtml =
    q.candidates.length > 1
      ? `<div class="alt-matches-row">
          <span class="field-label">Top Matches:</span>
          ${q.candidates
            .slice(0, 3)
            .map(
              (cand, idx) => `
              <button class="alt-pill ${idx === q.selectedIdx ? 'is-selected' : ''}" type="button" data-qaction="select-alt" data-qid="${esc(q.qid)}" data-alt-idx="${idx}">
                #${idx + 1} ${esc(cand.name)} ${esc(formatSerial(cand.localId, cand.setOfficial))} (${Math.round((cand.score ?? 1) * 100)}%)
              </button>
            `
            )
            .join('')}
        </div>`
      : '';

  const lookAlikeHtml = q.lookAlikeWarning
    ? `<div class="lookalike-banner" role="alert">
        <span>⚠️</span>
        <div>
          <strong>Look-Alike Print Detected:</strong> ${esc(q.lookAlikeReason || 'Multiple prints share similar artwork. Double-check the bottom card number and set symbol!')}
        </div>
      </div>`
    : '';

  const refineMatchHtml = renderRefineMatchHtml(q);

  return `
    <article class="review-card" data-qid="${esc(q.qid)}">
      <div class="review-card-top">
        <div class="review-compare-thumbs">
          <div class="thumb-box">
            <img src="${esc(q.previewDataUrl)}" alt="Your photo crop" />
            <span class="thumb-tag">Scan</span>
          </div>
          <div class="thumb-box">
            <img src="${esc(cardImageUrl(card.imageBase, 'low'))}" alt="${esc(card.name)}" onerror="this.src='assets/icon.svg'" />
            <span class="thumb-tag">Match</span>
          </div>
        </div>

        <div class="review-meta">
          <div class="review-header-row">
            <div>
              <h3 class="review-card-name">${esc(card.name)} <span class="muted-note">${esc(formatSerial(card.localId, card.setOfficial))}</span></h3>
              <div class="review-card-set">${esc(card.setName || card.setId)} · <code>${esc(card.id)}</code></div>
            </div>
            <button class="btn btn-ghost btn-sm" type="button" data-qaction="dismiss" data-qid="${esc(q.qid)}" title="Dismiss">✕</button>
          </div>

          <div class="review-badges">
            <span class="badge ${confCls}">${scorePct}% match</span>
            ${ocrTag}
            ${timingTag}
            ${sourceBadge}
            ${spreadBadge}
          </div>
        </div>
      </div>

      ${blurWarningHtml}
      ${lookAlikeHtml}
      ${altPillsHtml}
      ${refineMatchHtml}

      <div class="review-controls-grid">
        <div class="field-group">
          <label class="field-label" for="finish-${esc(q.qid)}">Finish</label>
          <select id="finish-${esc(q.qid)}" class="select-input" data-qaction="change-finish" data-qid="${esc(q.qid)}">
            ${finishes
              .map(
                (f) => `<option value="${esc(f)}" ${f === q.finish ? 'selected' : ''}>${esc(formatFinishLabel(f))}</option>`
              )
              .join('')}
          </select>
        </div>

        <div class="field-group">
          <span class="field-label">Condition</span>
          <button class="cond-btn" type="button" data-qaction="compare-cond" data-qid="${esc(q.qid)}" title="Open side-by-side Condition Comparator">
            <span style="display:inline-flex;align-items:center;gap:6px;">
              <span class="cond-dot" style="background:${esc(condDef.color)}"></span>
              ${esc(condDef.code)} (${Math.round((state.settings.conditionMultipliers[condDef.code] ?? 1) * 100)}%)
            </span>
            <span style="font-size:0.84rem;color:var(--text-secondary)">Lab ▸</span>
          </button>
        </div>

        <div class="field-group">
          <span class="field-label">Qty</span>
          <div class="qty-stepper">
            <button type="button" data-qaction="qty-dec" data-qid="${esc(q.qid)}" aria-label="Decrease quantity">−</button>
            <span>${q.qty}</span>
            <button type="button" data-qaction="qty-inc" data-qid="${esc(q.qid)}" aria-label="Increase quantity">+</button>
          </div>
        </div>
      </div>

      <div class="price-waterfall">
        <div class="wf-cell">
          <span class="wf-label">Market (USD)</span>
          <strong class="wf-val">${q.pricingLoading ? '…' : val.hasPrice ? formatUsd(val.totalMarket) : '—'}</strong>
        </div>
        <div class="wf-cell">
          <span class="wf-label">Cond-Adj (USD)</span>
          <strong class="wf-val">${q.pricingLoading ? '…' : val.hasPrice ? formatUsd(val.totalCondAdj) : '—'}</strong>
        </div>
        <div class="wf-cell">
          <span class="wf-label">Cash (USD)</span>
          <strong class="wf-val emerald">${q.pricingLoading ? '…' : val.hasPrice ? formatUsd(val.totalCash) : '—'}</strong>
        </div>
        <div class="wf-cell">
          <span class="wf-label">Credit (USD)</span>
          <strong class="wf-val">${q.pricingLoading ? '…' : val.hasPrice ? formatUsd(val.totalCredit) : '—'}</strong>
        </div>
      </div>

      <div class="muted-note" data-price-source-strip style="font-size:0.84rem;line-height:1.4;padding:6px 9px;border-radius:8px;background:rgba(90,70,130,0.08);border:1px solid var(--border-subtle);">
        ${esc(priceSourceLine)}
      </div>

      <div class="review-footer-row">
        <div class="deep-links-row">
          <a class="deep-link" href="${esc(links.tcgplayer)}" target="_blank" rel="noopener noreferrer">TCGplayer ↗</a>
          <a class="deep-link" href="${esc(links.ebaySold)}" target="_blank" rel="noopener noreferrer">eBay Sold ↗</a>
          <a class="deep-link" href="${esc(links.priceCharting)}" target="_blank" rel="noopener noreferrer">PriceCharting ↗</a>
          ${geminiBtnHtml}
          <button class="btn btn-ghost btn-sm" type="button" data-qaction="override" data-qid="${esc(q.qid)}">Override Card</button>
        </div>

        <button class="btn btn-primary btn-sm" type="button" data-qaction="add-to-portfolio" data-qid="${esc(q.qid)}">
          + Add to Portfolio
        </button>
      </div>
    </article>
  `;
}

async function commitQueueItemToPortfolio(qid) {
  const idx = state.scanQueue.findIndex((q) => q.qid === qid);
  if (idx === -1) return false;
  const q = state.scanQueue[idx];
  const card = q.candidates[q.selectedIdx];
  if (!card) return false;

  await addOrMergePortfolioItem({
    cardId: card.id,
    name: card.name,
    localId: card.localId,
    setId: card.setId,
    setName: card.setName,
    setOfficial: card.setOfficial ?? null,
    imageBase: card.imageBase || '',
    finish: q.finish,
    availableFinishes: q.pricing?.availableFinishes?.length ? q.pricing.availableFinishes : [q.finish],
    condition: q.condition,
    qty: q.qty,
    pricing: q.pricing,
  });

  state.scanQueue.splice(idx, 1);
  await reloadPortfolioAndSnapshot();
  renderScanQueue();
  showToast(`Added ${q.qty}× ${card.name} (${q.condition}) to Portfolio`, 'success');
  return true;
}

async function commitAllHighConfidence() {
  const highIds = state.scanQueue
    .filter((q) => {
      const top = q.candidates[q.selectedIdx];
      return top && (top.score ?? 1) >= 0.75;
    })
    .map((q) => q.qid);

  let added = 0;
  for (const qid of highIds) {
    const ok = await commitQueueItemToPortfolio(qid);
    if (ok) added += 1;
  }
  if (added > 0) {
    showToast(`Added ${added} high-confidence cards to Portfolio`, 'success');
  }
}

// ── Portfolio Rendering & Actions ───────────────────────────────────────────

async function reloadPortfolioAndSnapshot() {
  state.portfolio = await getPortfolioItems();
  const summary = summarizePortfolio(state.portfolio, state.settings);
  if (state.portfolio.length > 0) {
    await recordSnapshot({
      marketTotal: summary.totalCondAdj,
      cashTotal: summary.totalCash,
      creditTotal: summary.totalCredit,
      cardCount: summary.totalCards,
      uniqueCount: summary.uniqueCards,
    });
  }
  state.snapshots = await getSnapshots();
  syncHeaderAndBadges();
  if (state.activeTab === 'portfolio') {
    renderPortfolioTab();
  }
}

function renderPortfolioTab() {
  const summary = summarizePortfolio(state.portfolio, state.settings);
  const presets = state.settings.presets || DEFAULT_SETTINGS.presets;
  const activePreset = presets[state.settings.activePresetId] || presets.lgs_cash;

  // Currency Clarity Indicator
  const curBadge = document.getElementById('portfolioCurrencyBadge');
  const curNote = document.getElementById('portfolioCurrencyNote');
  const cmEnabled = Boolean(
    state.settings.activePlatforms?.cardmarketTrendUsd ||
      state.settings.activePlatforms?.cardmarketAvg30Usd
  );
  if (curBadge) {
    curBadge.textContent = cmEnabled
      ? 'All prices in USD · Blended (incl. EUR→USD)'
      : 'All prices in USD · TCGplayer Market';
  }
  if (curNote) {
    const fx = Number(state.eurToUsd || 1.08).toFixed(2);
    curNote.textContent = cmEnabled
      ? `Cardmarket EUR converted @ ${formatEur(1)} = $${fx} USD`
      : `EU Cardmarket EUR shown separately for reference (@ ${fx})`;
  }

  // KPIs
  document.getElementById('kpiMarket').textContent = formatUsd(summary.totalCondAdj);
  document.getElementById('kpiMarketSub').textContent = `NM basis: ${formatUsd(summary.totalMarket)}`;
  document.getElementById('kpiCash').textContent = formatUsd(summary.totalCash);
  document.getElementById('kpiCashSub').textContent = `${presets.lgs_cash.label} · ${describePreset(presets.lgs_cash)}`;
  document.getElementById('kpiCredit').textContent = formatUsd(summary.totalCredit);
  document.getElementById('kpiCreditSub').textContent = `${presets.lgs_credit.label} · ${describePreset(presets.lgs_credit)}`;
  document.getElementById('kpiCount').textContent = String(summary.totalCards);
  document.getElementById('kpiCountSub').textContent =
    `${summary.uniqueCards} unique${summary.spreadWarningCount ? ` · ⚠ ${summary.spreadWarningCount} spread` : ''}`;

  // Sparkline
  const sparkEl = document.getElementById('portfolioSparkline');
  if (sparkEl) {
    sparkEl.innerHTML = buildSparklineSvg(state.snapshots, {
      currentMarket: summary.totalCondAdj,
    });
  }

  // Basis & Platform Pills
  const basisSelect = document.getElementById('portfolioBasisSelect');
  if (basisSelect) basisSelect.value = state.settings.basisMode || 'blendedAvg';

  const platformPills = document.getElementById('portfolioPlatformPills');
  if (platformPills) {
    platformPills.innerHTML = PLATFORM_DEFINITIONS.map((p) => {
      const on = Boolean(state.settings.activePlatforms?.[p.key]);
      return `<button class="toggle-chip ${on ? 'is-active' : ''}" type="button" data-platform-toggle="${esc(p.key)}">${esc(p.shortLabel)}</button>`;
    }).join('');
  }

  // Haircut Preset Pills
  const presetHint = document.getElementById('activePresetHint');
  if (presetHint) presetHint.textContent = `${describePreset(activePreset)} → ${formatUsd(summary.totalActivePayout)}`;

  const presetPills = document.getElementById('portfolioPresetPills');
  if (presetPills) {
    presetPills.innerHTML = Object.values(presets)
      .map((preset) => {
        const on = preset.id === state.settings.activePresetId;
        return `<button class="toggle-chip ${on ? 'is-active' : ''}" type="button" data-preset-select="${esc(preset.id)}">${esc(preset.label)}</button>`;
      })
      .join('');
  }

  // List
  const listEl = document.getElementById('portfolioList');
  if (!listEl) return;

  if (state.portfolio.length === 0) {
    listEl.innerHTML = `
      <div class="empty-state-card">
        <h3>Your Portfolio is Empty</h3>
        <p>Scan cards on the Scan tab, batch-upload binder photos, or add a card manually to see live market value, cash payout, and store credit waterfalls.</p>
        <div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap;">
          <button class="btn btn-primary btn-sm" type="button" data-action="go-scan">Open Scanner</button>
          <button class="btn btn-secondary btn-sm" type="button" data-action="open-manual-add">+ Add Card Manually</button>
        </div>
      </div>
    `;
    return;
  }

  const rows = filterAndSortItems(state.portfolio, state.settings, state.filters);
  if (rows.length === 0) {
    listEl.innerHTML = `<div class="empty-inline">No cards match the current search/filter criteria.</div>`;
    return;
  }

  listEl.innerHTML = rows.map(({ item, val }) => renderPortfolioRow(item, val, activePreset)).join('');
}

function renderPortfolioRow(item, val, activePreset) {
  const finishes = item.availableFinishes?.length ? item.availableFinishes : [item.finish || 'holofoil'];
  const condDef = getConditionByCode(item.condition) || CONDITIONS[0];
  const links = buildDeepLinks(item, item.pricing, item.finish);

  const spreadChip = val.spreadWarning
    ? `<span class="badge badge-danger" title="TCGplayer Market is ${val.spreadRatio}x Cardmarket USD Trend">⚠ ${val.spreadRatio}×</span>`
    : '';
  const srcChip =
    val.sources?.tcgplayer === 'tcgcsv-fallback'
      ? `<span class="badge badge-amber">TCGCSV Fallback (USD)</span>`
      : val.usedJustTcgCondition
        ? `<span class="badge badge-emerald">JustTCG (USD)</span>`
        : '';
  const priceSourceLine = formatPriceSourceStrip(item.pricing, item.finish, state.settings, {
    loading: false,
    condition: item.condition,
  });

  return `
    <article class="portfolio-item-card" data-uid="${esc(item.uid)}">
      <img class="pf-thumb" src="${esc(cardImageUrl(item.imageBase, 'low'))}" alt="${esc(item.name)}" onerror="this.src='assets/icon.svg'" loading="lazy" />

      <div class="pf-identity">
        <div class="pf-name">
          <span>${esc(item.name)}</span>
          <span class="muted-note">${esc(formatSerial(item.localId, item.setOfficial))}</span>
          ${spreadChip}
          ${srcChip}
        </div>
        <div class="pf-set">${esc(item.setName || item.setId)} · <code>${esc(item.cardId)}</code></div>
        <div class="muted-note" data-price-source-strip style="font-size:0.84rem;line-height:1.35;margin-top:4px;">${esc(priceSourceLine)}</div>
        <div class="deep-links-row" style="margin-top:6px;">
          <a class="deep-link" href="${esc(links.tcgplayer)}" target="_blank" rel="noopener noreferrer">TCGplayer ↗</a>
          <a class="deep-link" href="${esc(links.ebaySold)}" target="_blank" rel="noopener noreferrer">eBay Sold ↗</a>
          <a class="deep-link" href="${esc(links.priceCharting)}" target="_blank" rel="noopener noreferrer">PriceCharting ↗</a>
        </div>
      </div>

      <div class="pf-inline-controls">
        <select class="mini-select" data-pfaction="finish" data-uid="${esc(item.uid)}" aria-label="Finish">
          ${finishes
            .map((f) => `<option value="${esc(f)}" ${f === item.finish ? 'selected' : ''}>${esc(formatFinishLabel(f))}</option>`)
            .join('')}
        </select>

        <button class="cond-btn" style="min-height:30px;padding:0 8px;font-size:0.84rem;" type="button" data-pfaction="compare-cond" data-uid="${esc(item.uid)}" title="Inspect & update condition in Condition Comparator">
          <span class="cond-dot" style="background:${esc(condDef.color)}"></span>
          ${esc(condDef.code)}
        </button>

        <div class="qty-stepper" style="height:30px;">
          <button type="button" data-pfaction="qty-dec" data-uid="${esc(item.uid)}" aria-label="Decrease quantity">−</button>
          <span>${item.qty}</span>
          <button type="button" data-pfaction="qty-inc" data-uid="${esc(item.uid)}" aria-label="Increase quantity">+</button>
        </div>
      </div>

      <div class="pf-prices">
        <div class="pf-price-col">
          <span>Cond-Adj</span>
          <strong>${val.hasPrice ? formatUsd(val.totalCondAdj) : '—'}</strong>
        </div>
        <div class="pf-price-col">
          <span>${esc(activePreset.label.split(' ')[0])} Out</span>
          <strong class="accent-text">${val.hasPrice ? formatUsd(val.totalActivePayout) : '—'}</strong>
        </div>
        <div class="pf-price-col">
          <span>Credit</span>
          <strong>${val.hasPrice ? formatUsd(val.totalCredit) : '—'}</strong>
        </div>
      </div>

      <div class="pf-actions">
        <button class="btn btn-ghost btn-sm" type="button" data-pfaction="refresh" data-uid="${esc(item.uid)}" title="Refresh live pricing">↻</button>
        <button class="btn btn-ghost btn-sm" type="button" data-pfaction="delete" data-uid="${esc(item.uid)}" title="Remove from portfolio">✕</button>
      </div>
    </article>
  `;
}

async function refreshAllPortfolioPrices() {
  if (!state.portfolio.length) return;
  const btn = document.getElementById('refreshAllPricesBtn');
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Refreshing…';
  }
  let okCount = 0;
  try {
    for (let i = 0; i < state.portfolio.length; i++) {
      const item = state.portfolio[i];
      if (btn) btn.textContent = `Refreshing ${i + 1}/${state.portfolio.length}…`;
      try {
        const bundle = await fetchCardPricing(
          { id: item.cardId, name: item.name, localId: item.localId, setName: item.setName },
          { forceRefresh: true }
        );
        await savePortfolioItem({
          ...item,
          pricing: bundle,
          availableFinishes: bundle.availableFinishes?.length ? bundle.availableFinishes : item.availableFinishes,
        });
        okCount += 1;
      } catch (err) {
        console.warn('[portfolio] Refresh failed for', item.cardId, err);
      }
    }
    await reloadPortfolioAndSnapshot();
    showToast(`Refreshed live pricing for ${okCount} card${okCount === 1 ? '' : 's'}`, 'success');
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Refresh Prices';
    }
  }
}

// ── Benchmarks & Settings Rendering ─────────────────────────────────────────

async function loadBenchmarks() {
  const host = document.getElementById('benchmarksContent');
  if (!host) return;

  try {
    const resp = await fetch(`./data/benchmark-summary.json?ts=${Date.now()}`);
    if (!resp.ok) {
      host.innerHTML = `<div class="empty-inline">Benchmark summary (<code>docs/data/benchmark-summary.json</code>) is not yet populated. Run the wild &amp; synthetic evaluation harness to display live accuracy curves here.</div>`;
      return;
    }
    const data = await resp.json();
    const rounds = Array.isArray(data?.rounds) ? data.rounds : [];
    if (rounds.length === 0) {
      host.innerHTML = `<div class="empty-inline">Benchmark file loaded, but no evaluation rounds have been recorded yet.</div>`;
      return;
    }

    const latest = rounds[rounds.length - 1];
    const wild = latest.real_wild || {};
    const syn = latest.synthetic_stress || {};

    const pct = (num, den) => {
      if (num == null) return '—';
      if (den && den > 0 && num <= den && num > 1) return `${((num / den) * 100).toFixed(1)}%`;
      if (num >= 0 && num <= 1 && (!den || den === 0 || num <= 1)) {
        // Handle fractional ratios (0.85 -> 85.0%) vs integer counts when den > 0
        if (den && den > 1 && Number.isInteger(num)) return `${((num / den) * 100).toFixed(1)}%`;
        return `${(num * 100).toFixed(1)}%`;
      }
      return `${Number(num).toFixed(1)}%`;
    };

    const rawPctVal = (num, den) => {
      if (num == null) return 0;
      if (den && den > 0 && num <= den && (num > 1 || Number.isInteger(num) && den > 1)) {
        return Math.min(100, (num / den) * 100);
      }
      return num <= 1 ? Math.min(100, num * 100) : Math.min(100, num);
    };

    const tagChips = wild.byTag && typeof wild.byTag === 'object'
      ? Object.entries(wild.byTag)
          .map(([tag, info]) => {
            const labelVal = typeof info === 'object' && info !== null
              ? `${pct(info.top1, info.total)} (${info.total ?? '?'})`
              : String(info);
            return `<span class="badge">${esc(tag)}: ${esc(labelVal)}</span>`;
          })
          .join('')
      : '';

    const chartSvg = buildBenchmarkChartSvg(rounds, rawPctVal);

    host.innerHTML = `
      <div class="bench-split-grid">
        <div class="bench-track-card wild">
          <div class="bench-track-head">
            <strong>Real-World Wild Photos</strong>
            <span class="badge badge-emerald">${esc(latest.label || `Round ${latest.round}`)}</span>
          </div>
          <div class="bench-metrics-grid">
            <div class="bench-metric"><span>Top-1 Acc</span><strong class="accent-text">${pct(wild.top1, wild.total)}</strong></div>
            <div class="bench-metric"><span>Top-3 Acc</span><strong>${pct(wild.top3, wild.total)}</strong></div>
            <div class="bench-metric"><span>Top-5 Acc</span><strong>${pct(wild.top5, wild.total)}</strong></div>
            <div class="bench-metric"><span>Serial Exact</span><strong>${pct(wild.serialExact, wild.total)}</strong></div>
            <div class="bench-metric"><span>Median Latency</span><strong>${wild.medianLatencyMs ? `${Math.round(wild.medianLatencyMs)} ms` : '—'}</strong></div>
            <div class="bench-metric"><span>Wild Photos</span><strong>${wild.total ?? 0}</strong></div>
          </div>
          ${tagChips ? `<div class="bench-tag-chips">${tagChips}</div>` : ''}
        </div>

        <div class="bench-track-card synthetic">
          <div class="bench-track-head">
            <strong>Synthetic Stress Suite</strong>
            <span class="badge">Isolated Stress Track</span>
          </div>
          <div class="bench-metrics-grid">
            <div class="bench-metric"><span>Top-1 Acc</span><strong>${pct(syn.top1, syn.total)}</strong></div>
            <div class="bench-metric"><span>Top-3 Acc</span><strong>${pct(syn.top3, syn.total)}</strong></div>
            <div class="bench-metric"><span>Look-Alike Top-1</span><strong>${pct(syn.lookAlikeTop1, syn.lookAlikeTotal)}</strong></div>
            <div class="bench-metric"><span>Multi Recall</span><strong>${pct(syn.multiCardRecall, 0)}</strong></div>
            <div class="bench-metric"><span>Multi Precision</span><strong>${pct(syn.multiCardPrecision, 0)}</strong></div>
            <div class="bench-metric"><span>Stress Cases</span><strong>${syn.total ?? 0}</strong></div>
          </div>
        </div>
      </div>

      ${chartSvg}

      <div class="bench-table-wrap">
        <table class="bench-table">
          <thead>
            <tr>
              <th>Round</th>
              <th>Changes</th>
              <th>Wild Top-1</th>
              <th>Wild Top-3</th>
              <th>Wild Serial</th>
              <th>Wild Lat.</th>
              <th>Synth Top-1</th>
              <th>Look-Alike</th>
            </tr>
          </thead>
          <tbody>
            ${rounds
              .map((r) => {
                const rw = r.real_wild || {};
                const sy = r.synthetic_stress || {};
                return `
                  <tr>
                    <td><strong>${esc(r.label || `R${r.round}`)}</strong></td>
                    <td>${esc(r.changes || '—')}</td>
                    <td class="accent-text"><strong>${pct(rw.top1, rw.total)}</strong></td>
                    <td>${pct(rw.top3, rw.total)}</td>
                    <td>${pct(rw.serialExact, rw.total)}</td>
                    <td>${rw.medianLatencyMs ? `${Math.round(rw.medianLatencyMs)}ms` : '—'}</td>
                    <td>${pct(sy.top1, sy.total)}</td>
                    <td>${pct(sy.lookAlikeTop1, sy.lookAlikeTotal)}</td>
                  </tr>
                `;
              })
              .join('')}
          </tbody>
        </table>
      </div>

      ${
        Array.isArray(data.notes) && data.notes.length
          ? `<ul class="muted-note" style="margin-top:10px;padding-left:18px;">${data.notes.map((n) => `<li>${esc(n)}</li>`).join('')}</ul>`
          : ''
      }
      <div class="muted-note" style="margin-top:8px;">Updated: ${esc(data.updatedAt || '—')}</div>
    `;
  } catch (err) {
    console.warn('[benchmarks] Failed to load:', err);
    host.innerHTML = `<div class="empty-inline">Benchmark summary not yet available.</div>`;
  }
}

function buildBenchmarkChartSvg(rounds, rawPctVal) {
  const w = 640;
  const h = 150;
  const padL = 36;
  const padB = 26;
  const padT = 16;
  const chartW = w - padL - 16;
  const chartH = h - padT - padB;
  const groupW = chartW / Math.max(1, rounds.length);
  const barW = Math.min(26, groupW * 0.24);

  const bars = rounds
    .map((r, i) => {
      const cx = padL + i * groupW + groupW / 2;
      const wildTop1 = rawPctVal(r.real_wild?.top1, r.real_wild?.total);
      const synTop1 = rawPctVal(r.synthetic_stress?.top1, r.synthetic_stress?.total);
      const lookTop1 = rawPctVal(r.synthetic_stress?.lookAlikeTop1, r.synthetic_stress?.lookAlikeTotal);

      const h1 = (wildTop1 / 100) * chartH;
      const h2 = (synTop1 / 100) * chartH;
      const h3 = (lookTop1 / 100) * chartH;
      const yBase = padT + chartH;

      return `
        <rect x="${(cx - barW * 1.6).toFixed(1)}" y="${(yBase - h1).toFixed(1)}" width="${barW.toFixed(1)}" height="${h1.toFixed(1)}" rx="3" fill="#5d9430"><title>Wild Top-1: ${wildTop1.toFixed(1)}%</title></rect>
        <rect x="${(cx - barW * 0.5).toFixed(1)}" y="${(yBase - h2).toFixed(1)}" width="${barW.toFixed(1)}" height="${h2.toFixed(1)}" rx="3" fill="#2f86c4"><title>Synthetic Top-1: ${synTop1.toFixed(1)}%</title></rect>
        <rect x="${(cx + barW * 0.6).toFixed(1)}" y="${(yBase - h3).toFixed(1)}" width="${barW.toFixed(1)}" height="${h3.toFixed(1)}" rx="3" fill="#e08a12"><title>Look-Alike Top-1: ${lookTop1.toFixed(1)}%</title></rect>
        <text x="${cx.toFixed(1)}" y="${h - 8}" text-anchor="middle" fill="#574b6e" font-size="11">R${esc(r.round ?? i + 1)}</text>
      `;
    })
    .join('');

  return `
    <div class="bench-chart-wrap">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;font-size:0.84rem;color:var(--text-secondary);">
        <strong>Accuracy Progression by Round</strong>
        <span style="display:inline-flex;gap:10px;">
          <span style="color:#4a7a1c;">■ Wild Top-1</span>
          <span style="color:#1f6fa8;">■ Synthetic Top-1</span>
          <span style="color:#9a5600;">■ Look-Alike Top-1</span>
        </span>
      </div>
      <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:140px;display:block;" role="img" aria-label="Benchmark accuracy progression">
        <line x1="${padL}" y1="${padT}" x2="${w - 16}" y2="${padT}" stroke="rgba(90,70,130,0.14)" stroke-dasharray="3 3"/>
        <line x1="${padL}" y1="${padT + chartH / 2}" x2="${w - 16}" y2="${padT + chartH / 2}" stroke="rgba(90,70,130,0.14)" stroke-dasharray="3 3"/>
        <line x1="${padL}" y1="${padT + chartH}" x2="${w - 16}" y2="${padT + chartH}" stroke="rgba(90,70,130,0.28)"/>
        <text x="${padL - 6}" y="${padT + 4}" text-anchor="end" fill="#574b6e" font-size="10">100%</text>
        <text x="${padL - 6}" y="${padT + chartH / 2 + 4}" text-anchor="end" fill="#574b6e" font-size="10">50%</text>
        <text x="${padL - 6}" y="${padT + chartH + 3}" text-anchor="end" fill="#574b6e" font-size="10">0%</text>
        ${bars}
      </svg>
    </div>
  `;
}

function renderSettingsTab() {
  document.getElementById('settingsFxRate').textContent = `€1 = $${Number(state.eurToUsd || 1.08).toFixed(3)} USD`;
  const useOcrCheck = document.getElementById('settingsUseOcrCheck');
  if (useOcrCheck) useOcrCheck.checked = Boolean(state.settings.useOcr);

  // Condition Multipliers Editor
  const multHost = document.getElementById('conditionMultipliersEditor');
  if (multHost) {
    multHost.innerHTML = CONDITIONS.map((c) => {
      const pct = Math.round((state.settings.conditionMultipliers[c.code] ?? c.defaultMultiplier) * 100);
      return `
        <div class="mult-box">
          <label for="mult-${esc(c.code)}">
            <span class="cond-dot" style="background:${esc(c.color)}"></span>
            ${esc(c.code)} · ${esc(c.shortLabel)}
          </label>
          <div class="mult-input-wrap">
            <input id="mult-${esc(c.code)}" class="text-input" type="number" min="5" max="150" step="1" value="${pct}" data-mult-code="${esc(c.code)}" />
            <span class="muted-note">%</span>
          </div>
        </div>
      `;
    }).join('');
  }

  // Presets Editor
  const presetsHost = document.getElementById('presetsEditor');
  if (presetsHost) {
    const p = state.settings.presets;
    const tiers = p.tiered_wholesaler?.tiers || DEFAULT_SETTINGS.presets.tiered_wholesaler.tiers;

    presetsHost.innerHTML = `
      <div class="preset-edit-row">
        <div><strong>LGS Cash</strong><div class="muted-note">Rate % &amp; optional flat fee ($)</div></div>
        <input class="text-input" type="number" min="1" max="100" step="1" value="${Math.round((p.lgs_cash.rate || 0.6) * 100)}" data-preset-rate="lgs_cash" aria-label="LGS Cash percent" />
        <input class="text-input" type="number" min="0" max="50" step="0.25" value="${Number(p.lgs_cash.flatFee || 0)}" data-preset-fee="lgs_cash" aria-label="LGS Cash fee" />
      </div>
      <div class="preset-edit-row">
        <div><strong>LGS Store Credit</strong><div class="muted-note">Rate % &amp; optional flat fee ($)</div></div>
        <input class="text-input" type="number" min="1" max="100" step="1" value="${Math.round((p.lgs_credit.rate || 0.75) * 100)}" data-preset-rate="lgs_credit" aria-label="LGS Credit percent" />
        <input class="text-input" type="number" min="0" max="50" step="0.25" value="${Number(p.lgs_credit.flatFee || 0)}" data-preset-fee="lgs_credit" aria-label="LGS Credit fee" />
      </div>
      <div class="preset-edit-row">
        <div><strong>Online Net</strong><div class="muted-note">Net % after fees &amp; shipping ($)</div></div>
        <input class="text-input" type="number" min="1" max="100" step="1" value="${Math.round((p.online_net.rate || 0.87) * 100)}" data-preset-rate="online_net" aria-label="Online Net percent" />
        <input class="text-input" type="number" min="0" max="50" step="0.25" value="${Number(p.online_net.flatFee || 1.25)}" data-preset-fee="online_net" aria-label="Online Net flat shipping" />
      </div>

      <div class="tier-table">
        <strong style="font-size:0.82rem;margin-bottom:4px;">Tiered Wholesaler Rules</strong>
        ${tiers
          .map((t, idx) => {
            const isLast = idx === tiers.length - 1;
            const prevMax = idx > 0 ? tiers[idx - 1].max : 0;
            const label = idx === 0 ? `Under $${t.max}` : isLast ? `$${prevMax}+` : `$${prevMax} – $${t.max}`;
            return `
              <div class="tier-row">
                <span>${esc(label)}</span>
                ${
                  isLast
                    ? `<span class="muted-note">No upper cap</span>`
                    : `<input class="text-input" type="number" min="1" max="10000" step="1" value="${t.max}" data-tier-max="${idx}" aria-label="Tier ${idx + 1} max USD" />`
                }
                <input class="text-input" type="number" min="1" max="100" step="1" value="${Math.round((t.rate || 0) * 100)}" data-tier-rate="${idx}" aria-label="Tier ${idx + 1} rate percent" />
              </div>
            `;
          })
          .join('')}
      </div>
    `;
  }

  // Platform Checkboxes
  const platHost = document.getElementById('settingsPlatformCheckboxes');
  if (platHost) {
    platHost.innerHTML = PLATFORM_DEFINITIONS.map((p) => {
      const checked = Boolean(state.settings.activePlatforms?.[p.key]);
      return `
        <label class="checkbox-row">
          <input type="checkbox" ${checked ? 'checked' : ''} data-settings-platform="${esc(p.key)}" />
          <span>${esc(p.label)}</span>
        </label>
      `;
    }).join('');
  }

  // JustTCG API Key
  const keyInput = document.getElementById('justTcgKeyInput');
  if (keyInput) {
    keyInput.value = getJustTcgApiKey();
  }

  // Optional Free Gemini API Key
  const geminiInput = document.getElementById('geminiKeyInput');
  if (geminiInput) {
    geminiInput.value = getGeminiApiKey();
  }
}

// ── Manual Serial / Card Search Modal ───────────────────────────────────────

function openSearchModal(targetQid = null) {
  state.searchModalTargetQid = targetQid;
  const modal = document.getElementById('searchModal');
  const title = document.getElementById('searchModalTitle');
  const input = document.getElementById('catalogSearchInput');
  const results = document.getElementById('catalogSearchResults');
  const meta = document.getElementById('catalogSearchMeta');

  if (!modal) return;
  title.textContent = targetQid ? 'Override Matched Card' : 'Add Card from Catalog';
  input.value = '';
  results.innerHTML = '';
  meta.textContent = 'Type a name, serial number (e.g. BW38, 51/99, 199), or exact TCGdex ID (e.g. bwp-BW38).';
  modal.hidden = false;
  window.setTimeout(() => input.focus(), 40);
}

function closeSearchModal() {
  const modal = document.getElementById('searchModal');
  if (modal) modal.hidden = true;
  state.searchModalTargetQid = null;
}

function runCatalogSearch(rawQuery) {
  const q = String(rawQuery || '').trim();
  const resultsEl = document.getElementById('catalogSearchResults');
  const metaEl = document.getElementById('catalogSearchMeta');
  if (!resultsEl || !metaEl) return;

  if (q.length < 2) {
    resultsEl.innerHTML = '';
    metaEl.textContent = 'Type at least 2 characters to search the offline catalog.';
    return;
  }

  let matches = [];
  if (state.scannerMod?.searchCatalog) {
    try {
      matches = state.scannerMod.searchCatalog(q, 25) || [];
    } catch (err) {
      console.warn('[search] searchCatalog error:', err);
    }
  }

  if (!matches.length) {
    metaEl.textContent = 'No local catalog hits. You can also click "Lookup ID" to fetch any TCGdex ID live (e.g. bwp-BW38, bw4-51, base1-4).';
    resultsEl.innerHTML = '';
    return;
  }

  metaEl.textContent = `Showing ${matches.length} result${matches.length === 1 ? '' : 's'}`;
  resultsEl.innerHTML = matches
    .map(
      (c, idx) => `
      <button class="search-result-btn" type="button" data-pick-idx="${idx}">
        <img src="${esc(cardImageUrl(c.imageBase, 'low'))}" alt="" onerror="this.src='assets/icon.svg'" loading="lazy" />
        <div>
          <div class="search-result-title">${esc(c.name)} <span class="muted-note">${esc(formatSerial(c.localId, c.setOfficial))}</span></div>
          <div class="search-result-sub">${esc(c.setName || c.setId)} · <code>${esc(c.id)}</code></div>
        </div>
      </button>
    `
    )
    .join('');

  // Store temp results for click lookup
  resultsEl._matches = matches;
}

async function lookupDirectTcgdexId(rawId) {
  const cardId = String(rawId || '').trim();
  if (!cardId) {
    showToast('Enter a TCGdex card ID like bwp-BW38 or bw4-51', 'warning');
    return;
  }
  const metaEl = document.getElementById('catalogSearchMeta');
  if (metaEl) metaEl.textContent = `Looking up ${cardId} on TCGdex…`;
  try {
    const resp = await fetch(`https://api.tcgdex.net/v2/en/cards/${encodeURIComponent(cardId)}`, { mode: 'cors' });
    if (!resp.ok) {
      if (metaEl) metaEl.textContent = `Card ID "${cardId}" not found on TCGdex (HTTP ${resp.status}).`;
      return;
    }
    const d = await resp.json();
    const card = {
      id: d.id,
      name: d.name,
      localId: d.localId,
      setId: d.set?.id || '',
      setName: d.set?.name || '',
      setOfficial: d.set?.cardCount?.official ?? null,
      imageBase: d.image || '',
      score: 1.0,
    };
    await applyPickedCatalogCard(card);
  } catch (err) {
    if (metaEl) metaEl.textContent = `TCGdex lookup failed: ${err?.message || 'network error'}`;
  }
}

async function applyPickedCatalogCard(card) {
  const targetQid = state.searchModalTargetQid;
  closeSearchModal();

  if (targetQid) {
    const qItem = state.scanQueue.find((q) => q.qid === targetQid);
    if (qItem) {
      const normalized = { ...card, score: 1.0 };
      const existingIdx = qItem.candidates.findIndex((c) => c.id === card.id);
      if (existingIdx >= 0) {
        qItem.selectedIdx = existingIdx;
      } else {
        qItem.candidates.unshift(normalized);
        qItem.selectedIdx = 0;
      }
      qItem.lookAlikeWarning = false;
      qItem.lookAlikeReason = null;
      qItem.pendingModel = false;
      qItem.identifying = false;
      qItem.refinedActive = false;
      qItem.userChangedFinish = false;
      renderScanQueue();
      await loadPricingForQueueItem(qItem.qid);
      showToast(`Updated match to ${card.name} (${card.id})`, 'success');
      return;
    }
  }

  // Add to Review Queue (on Scan tab) or directly to Portfolio (on Portfolio tab)
  if (state.activeTab === 'scan') {
    const qItem = {
      qid: generateUid(),
      previewDataUrl: cardImageUrl(card.imageBase, 'low'),
      cropCanvas: null,
      lastScanResult: null,
      baseCandidates: [{ ...card, score: 1.0 }],
      baseLookAlikeWarning: false,
      baseLookAlikeReason: null,
      refineSerial: '',
      refineFinish: 'any',
      refinedActive: false,
      suggestedFinish: null,
      userChangedFinish: false,
      candidates: [{ ...card, score: 1.0 }],
      selectedIdx: 0,
      lookAlikeWarning: false,
      lookAlikeReason: null,
      ocr: null,
      mode: 'manual',
      timingsMs: null,
      finish: 'holofoil',
      condition: 'NM',
      qty: 1,
      pricing: null,
      pricingLoading: true,
      sourceLabel: 'manual',
    };
    state.scanQueue.unshift(qItem);
    renderScanQueue();
    syncHeaderAndBadges();
    await loadPricingForQueueItem(qItem.qid);
  } else {
    showToast(`Fetching live price for ${card.name}…`);
    let bundle = null;
    try {
      bundle = await fetchCardPricing(card);
    } catch {
      bundle = null;
    }
    await addOrMergePortfolioItem({
      cardId: card.id,
      name: card.name,
      localId: card.localId,
      setId: card.setId,
      setName: card.setName,
      setOfficial: card.setOfficial ?? null,
      imageBase: card.imageBase || '',
      finish: bundle?.defaultFinish || 'holofoil',
      availableFinishes: bundle?.availableFinishes?.length ? bundle.availableFinishes : ['holofoil'],
      condition: 'NM',
      qty: 1,
      pricing: bundle,
    });
    await reloadPortfolioAndSnapshot();
    showToast(`Added ${card.name} to Portfolio`, 'success');
  }
}

// ── Event Delegation & Wiring ───────────────────────────────────────────────

function wireGlobalEvents() {
  // Navigation tabs (sidebar + mobile bottom nav)
  document.querySelectorAll('[data-tab]').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });
  document.getElementById('mobileEnginePill')?.addEventListener('click', () => switchTab('settings'));
  document.getElementById('mobileTotalChip')?.addEventListener('click', () => switchTab('portfolio'));

  // Scan Queue Toolbar
  document.getElementById('manualAddScanBtn')?.addEventListener('click', () => openSearchModal(null));
  document.getElementById('addAllHighConfBtn')?.addEventListener('click', commitAllHighConfidence);
  document.getElementById('clearQueueBtn')?.addEventListener('click', () => {
    state.scanQueue = [];
    renderScanQueue();
    syncHeaderAndBadges();
  });

  // Scan Queue Event Delegation
  const queueList = document.getElementById('scanQueueList');
  queueList?.addEventListener('click', async (e) => {
    const emptyAdd = e.target.closest('[data-action="open-manual-add"]');
    if (emptyAdd) {
      openSearchModal(null);
      return;
    }
    const btn = e.target.closest('[data-qaction]');
    if (!btn) return;
    const action = btn.dataset.qaction;
    const qid = btn.dataset.qid;
    const qItem = state.scanQueue.find((q) => q.qid === qid);
    if (!qItem) return;

    if (action === 'dismiss') {
      state.scanQueue = state.scanQueue.filter((q) => q.qid !== qid);
      renderScanQueue();
      syncHeaderAndBadges();
    } else if (action === 'select-alt') {
      const altIdx = parseInt(btn.dataset.altIdx, 10);
      if (Number.isInteger(altIdx) && qItem.candidates[altIdx]) {
        qItem.selectedIdx = altIdx;
        renderScanQueue();
        await loadPricingForQueueItem(qid);
      }
    } else if (action === 'override') {
      openSearchModal(qid);
    } else if (action === 'gemini-rescue') {
      await runGeminiRescueForQueueItem(qid);
    } else if (action === 'run-fast-offline') {
      await identifyQueuedItem(qid, { forcePhashOnly: true });
    } else if (action === 'refine-apply') {
      await applyRefineToQueueItem(qid);
    } else if (action === 'refine-clear') {
      await resetRefineForQueueItem(qid);
    } else if (action === 'qty-inc') {
      qItem.qty += 1;
      renderScanQueue();
    } else if (action === 'qty-dec') {
      qItem.qty = Math.max(1, qItem.qty - 1);
      renderScanQueue();
    } else if (action === 'compare-cond') {
      const card = qItem.candidates[qItem.selectedIdx];
      openConditionComparator({
        userPhotoDataUrl: qItem.previewDataUrl,
        cardName: card?.name || 'Scanned Card',
        currentTier: qItem.condition,
        card: card ? labCard(card, qItem.finish) : null,
        onSelect: (tierCode) => {
          qItem.condition = tierCode;
          renderScanQueue();
        },
      });
    } else if (action === 'add-to-portfolio') {
      await commitQueueItemToPortfolio(qid);
    }
  });

  queueList?.addEventListener('change', async (e) => {
    const sel = e.target.closest('[data-qaction="change-finish"]');
    if (sel) {
      const qItem = state.scanQueue.find((q) => q.qid === sel.dataset.qid);
      if (!qItem) return;
      qItem.finish = sel.value;
      qItem.userChangedFinish = true;
      renderScanQueue();
      return;
    }
    const refineFinishSel = e.target.closest('[data-qaction="refine-finish"]');
    if (refineFinishSel) {
      const qid = refineFinishSel.dataset.qid;
      const qItem = state.scanQueue.find((q) => q.qid === qid);
      if (!qItem) return;
      qItem.refineFinish = refineFinishSel.value;
      await applyRefineToQueueItem(qid);
    }
  });

  queueList?.addEventListener('input', (e) => {
    const serialInput = e.target.closest('[data-qaction="refine-serial"]');
    if (!serialInput) return;
    const qItem = state.scanQueue.find((q) => q.qid === serialInput.dataset.qid);
    if (!qItem) return;
    qItem.refineSerial = serialInput.value;
    const cardEl = serialInput.closest('.review-card');
    const clearBtn = cardEl?.querySelector('[data-qaction="refine-clear"]');
    if (clearBtn) {
      clearBtn.disabled = !(
        qItem.refinedActive ||
        qItem.refineSerial.trim() ||
        (qItem.refineFinish && qItem.refineFinish !== 'any')
      );
    }
  });

  queueList?.addEventListener('keydown', async (e) => {
    if (e.key !== 'Enter') return;
    const serialInput = e.target.closest('[data-qaction="refine-serial"]');
    if (!serialInput) return;
    e.preventDefault();
    const qid = serialInput.dataset.qid;
    const qItem = state.scanQueue.find((q) => q.qid === qid);
    if (!qItem) return;
    qItem.refineSerial = serialInput.value;
    await applyRefineToQueueItem(qid);
  });

  // Portfolio Controls
  document.getElementById('portfolioBasisSelect')?.addEventListener('change', async (e) => {
    state.settings.basisMode = e.target.value;
    await saveSettings(state.settings);
    syncHeaderAndBadges();
    renderPortfolioTab();
  });

  document.getElementById('portfolioPlatformPills')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-platform-toggle]');
    if (!btn) return;
    const key = btn.dataset.platformToggle;
    const cur = Boolean(state.settings.activePlatforms[key]);
    const activeCount = Object.values(state.settings.activePlatforms).filter(Boolean).length;
    if (cur && activeCount <= 1) {
      showToast('Keep at least one pricing platform enabled', 'warning');
      return;
    }
    state.settings.activePlatforms[key] = !cur;
    await saveSettings(state.settings);
    syncHeaderAndBadges();
    renderPortfolioTab();
    renderScanQueue();
  });

  document.getElementById('portfolioPresetPills')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-preset-select]');
    if (!btn) return;
    state.settings.activePresetId = btn.dataset.presetSelect;
    await saveSettings(state.settings);
    renderPortfolioTab();
  });

  document.getElementById('portfolioSearchInput')?.addEventListener('input', (e) => {
    state.filters.query = e.target.value;
    renderPortfolioTab();
  });

  document.getElementById('portfolioCondFilter')?.addEventListener('change', (e) => {
    state.filters.condition = e.target.value;
    renderPortfolioTab();
  });

  document.getElementById('portfolioSortSelect')?.addEventListener('change', (e) => {
    state.filters.sortBy = e.target.value;
    renderPortfolioTab();
  });

  document.getElementById('portfolioSortDirBtn')?.addEventListener('click', (e) => {
    state.filters.sortDir = state.filters.sortDir === 'desc' ? 'asc' : 'desc';
    e.currentTarget.textContent = state.filters.sortDir === 'desc' ? '↓' : '↑';
    renderPortfolioTab();
  });

  document.getElementById('portfolioSpreadOnlyCheck')?.addEventListener('change', (e) => {
    state.filters.onlyWarnings = e.target.checked;
    renderPortfolioTab();
  });

  document.getElementById('portfolioManualAddBtn')?.addEventListener('click', () => openSearchModal(null));
  document.getElementById('refreshAllPricesBtn')?.addEventListener('click', refreshAllPortfolioPrices);

  document.getElementById('exportCsvBtn')?.addEventListener('click', () => {
    if (!state.portfolio.length) {
      showToast('Portfolio is empty', 'warning');
      return;
    }
    const csv = exportPortfolioCSV(state.portfolio, (item) => valuateItem(item, state.settings));
    const stamp = new Date().toISOString().slice(0, 10);
    downloadFile(`pokevault-portfolio-${stamp}.csv`, csv, 'text/csv;charset=utf-8');
    showToast('Exported CSV spreadsheet', 'success');
  });

  document.getElementById('exportJsonBtn')?.addEventListener('click', async () => {
    const json = await exportPortfolioJSON(DEFAULT_SETTINGS);
    const stamp = new Date().toISOString().slice(0, 10);
    downloadFile(`pokevault-backup-${stamp}.json`, json, 'application/json');
    showToast('Downloaded JSON backup', 'success');
  });

  const importInput = document.getElementById('importJsonInput');
  document.getElementById('importJsonBtn')?.addEventListener('click', () => importInput?.click());
  importInput?.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const merge = state.portfolio.length > 0 && window.confirm('Merge into existing portfolio? Click Cancel to replace entirely.');
      const res = await importPortfolioJSON(text, { merge });
      state.settings = await loadSettings(DEFAULT_SETTINGS);
      await reloadPortfolioAndSnapshot();
      showToast(`Imported ${res.importedCount} cards from backup`, 'success');
    } catch (err) {
      showToast(`Import failed: ${err?.message || 'invalid JSON'}`, 'error');
    } finally {
      importInput.value = '';
    }
  });

  // Portfolio List Event Delegation
  const pfList = document.getElementById('portfolioList');
  pfList?.addEventListener('click', async (e) => {
    if (e.target.closest('[data-action="go-scan"]')) {
      switchTab('scan');
      return;
    }
    if (e.target.closest('[data-action="open-manual-add"]')) {
      openSearchModal(null);
      return;
    }
    const btn = e.target.closest('[data-pfaction]');
    if (!btn) return;
    const action = btn.dataset.pfaction;
    const uid = btn.dataset.uid;
    const item = state.portfolio.find((p) => p.uid === uid);
    if (!item) return;

    if (action === 'qty-inc') {
      await savePortfolioItem({ ...item, qty: item.qty + 1 });
      await reloadPortfolioAndSnapshot();
    } else if (action === 'qty-dec') {
      if (item.qty <= 1) {
        if (window.confirm(`Remove ${item.name} from portfolio?`)) {
          await deletePortfolioItem(uid);
          await reloadPortfolioAndSnapshot();
        }
      } else {
        await savePortfolioItem({ ...item, qty: item.qty - 1 });
        await reloadPortfolioAndSnapshot();
      }
    } else if (action === 'compare-cond') {
      openConditionComparator({
        userPhotoDataUrl: cardImageUrl(item.imageBase, 'high'),
        cardName: item.name,
        currentTier: item.condition,
        card: labCard({ ...item, id: item.cardId }),
        onSelect: async (tierCode) => {
          await savePortfolioItem({ ...item, condition: tierCode });
          await reloadPortfolioAndSnapshot();
          showToast(`Updated ${item.name} to ${tierCode}`, 'success');
        },
      });
    } else if (action === 'refresh') {
      showToast(`Refreshing ${item.name}…`);
      try {
        const bundle = await fetchCardPricing(
          { id: item.cardId, name: item.name, localId: item.localId, setName: item.setName },
          { forceRefresh: true }
        );
        await savePortfolioItem({
          ...item,
          pricing: bundle,
          availableFinishes: bundle.availableFinishes?.length ? bundle.availableFinishes : item.availableFinishes,
        });
        await reloadPortfolioAndSnapshot();
        showToast(`Updated pricing for ${item.name}`, 'success');
      } catch {
        showToast(`Could not refresh ${item.name}`, 'error');
      }
    } else if (action === 'delete') {
      await deletePortfolioItem(uid);
      await reloadPortfolioAndSnapshot();
      showToast(`Removed ${item.name}`);
    }
  });

  pfList?.addEventListener('change', async (e) => {
    const sel = e.target.closest('[data-pfaction="finish"]');
    if (!sel) return;
    const item = state.portfolio.find((p) => p.uid === sel.dataset.uid);
    if (!item) return;
    await savePortfolioItem({ ...item, finish: sel.value });
    await reloadPortfolioAndSnapshot();
  });

  // Settings & Benchmarks Events
  document.getElementById('reloadBenchmarksBtn')?.addEventListener('click', loadBenchmarks);

  document.getElementById('settingsUseOcrCheck')?.addEventListener('change', async (e) => {
    state.settings.useOcr = e.target.checked;
    await saveSettings(state.settings);
  });

  document.getElementById('preloadModelBtn')?.addEventListener('click', async () => {
    const btn = document.getElementById('preloadModelBtn');
    const statusText = document.getElementById('preloadStatusText');
    if (!state.scannerMod?.initScanner) {
      showToast('Scanner engine module not loaded yet', 'warning');
      return;
    }
    btn.disabled = true;
    statusText.textContent = 'Warming up full DINOv2-small ONNX vision model…';
    try {
      await state.scannerMod.initScanner((info) => {
        updateEngineUI(info);
        statusText.textContent = info.message || 'Loading…';
      });
      statusText.textContent = 'Vision model ready!';
      showToast('Full vision model ready', 'success');
    } catch (err) {
      statusText.textContent = `Preload failed: ${err?.message || 'error'}`;
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById('conditionMultipliersEditor')?.addEventListener('change', async (e) => {
    const input = e.target.closest('[data-mult-code]');
    if (!input) return;
    const code = input.dataset.multCode;
    const pct = Math.max(5, Math.min(150, Number(input.value) || 100));
    state.settings.conditionMultipliers[code] = pct / 100;
    await saveSettings(state.settings);
    syncHeaderAndBadges();
    showToast(`${code} multiplier set to ${pct}%`);
  });

  document.getElementById('resetMultipliersBtn')?.addEventListener('click', async () => {
    state.settings.conditionMultipliers = structuredClone(DEFAULT_SETTINGS.conditionMultipliers);
    await saveSettings(state.settings);
    renderSettingsTab();
    syncHeaderAndBadges();
    showToast('Reset condition multipliers to defaults');
  });

  document.getElementById('presetsEditor')?.addEventListener('change', async (e) => {
    const rateIn = e.target.closest('[data-preset-rate]');
    const feeIn = e.target.closest('[data-preset-fee]');
    const tierMax = e.target.closest('[data-tier-max]');
    const tierRate = e.target.closest('[data-tier-rate]');

    if (rateIn) {
      const id = rateIn.dataset.presetRate;
      state.settings.presets[id].rate = Math.max(0.01, Math.min(1, (Number(rateIn.value) || 0) / 100));
    } else if (feeIn) {
      const id = feeIn.dataset.presetFee;
      state.settings.presets[id].flatFee = Math.max(0, Number(feeIn.value) || 0);
    } else if (tierMax) {
      const idx = parseInt(tierMax.dataset.tierMax, 10);
      state.settings.presets.tiered_wholesaler.tiers[idx].max = Math.max(1, Number(tierMax.value) || 5);
    } else if (tierRate) {
      const idx = parseInt(tierRate.dataset.tierRate, 10);
      state.settings.presets.tiered_wholesaler.tiers[idx].rate = Math.max(0.01, Math.min(1, (Number(tierRate.value) || 0) / 100));
    } else {
      return;
    }
    await saveSettings(state.settings);
    renderSettingsTab();
    syncHeaderAndBadges();
  });

  document.getElementById('resetPresetsBtn')?.addEventListener('click', async () => {
    state.settings.presets = structuredClone(DEFAULT_SETTINGS.presets);
    await saveSettings(state.settings);
    renderSettingsTab();
    syncHeaderAndBadges();
    showToast('Reset haircut presets to defaults');
  });

  document.getElementById('settingsPlatformCheckboxes')?.addEventListener('change', async (e) => {
    const cb = e.target.closest('[data-settings-platform]');
    if (!cb) return;
    const key = cb.dataset.settingsPlatform;
    const next = { ...state.settings.activePlatforms, [key]: cb.checked };
    if (!Object.values(next).some(Boolean)) {
      cb.checked = true;
      showToast('At least one platform must remain active', 'warning');
      return;
    }
    state.settings.activePlatforms = next;
    await saveSettings(state.settings);
    syncHeaderAndBadges();
    renderScanQueue();
  });

  // JustTCG local-only API key
  document.getElementById('toggleJustTcgVisBtn')?.addEventListener('click', (e) => {
    const inp = document.getElementById('justTcgKeyInput');
    if (!inp) return;
    const show = inp.type === 'password';
    inp.type = show ? 'text' : 'password';
    e.currentTarget.textContent = show ? 'Hide' : 'Show';
  });

  document.getElementById('saveJustTcgKeyBtn')?.addEventListener('click', () => {
    const inp = document.getElementById('justTcgKeyInput');
    setJustTcgApiKey(inp?.value || '');
    showToast(inp?.value?.trim() ? 'Saved JustTCG key to localStorage' : 'Cleared JustTCG key', 'success');
  });

  document.getElementById('clearJustTcgKeyBtn')?.addEventListener('click', () => {
    const inp = document.getElementById('justTcgKeyInput');
    if (inp) inp.value = '';
    setJustTcgApiKey('');
    showToast('Cleared JustTCG API key');
  });

  // Optional Free Gemini local-only API key
  document.getElementById('toggleGeminiVisBtn')?.addEventListener('click', (e) => {
    const inp = document.getElementById('geminiKeyInput');
    if (!inp) return;
    const show = inp.type === 'password';
    inp.type = show ? 'text' : 'password';
    e.currentTarget.textContent = show ? 'Hide' : 'Show';
  });

  document.getElementById('saveGeminiKeyBtn')?.addEventListener('click', () => {
    const inp = document.getElementById('geminiKeyInput');
    setGeminiApiKey(inp?.value || '');
    renderScanQueue();
    showToast(inp?.value?.trim() ? 'Saved Gemini API key to localStorage' : 'Cleared Gemini API key', 'success');
  });

  document.getElementById('clearGeminiKeyBtn')?.addEventListener('click', () => {
    const inp = document.getElementById('geminiKeyInput');
    if (inp) inp.value = '';
    setGeminiApiKey('');
    renderScanQueue();
    showToast('Cleared Gemini API key');
  });

  // Maintenance
  document.getElementById('clearPriceCacheBtn')?.addEventListener('click', async () => {
    await clearPriceCache();
    showToast('Cleared 24h price cache', 'success');
  });

  document.getElementById('clearSnapshotsBtn')?.addEventListener('click', async () => {
    await clearSnapshots();
    state.snapshots = [];
    showToast('Cleared portfolio value history', 'success');
  });

  document.getElementById('resetAllDataBtn')?.addEventListener('click', async () => {
    if (!window.confirm('Erase all local portfolio items, cached prices, history snapshots, and settings?')) return;
    await resetAllData();
    setJustTcgApiKey('');
    setGeminiApiKey('');
    state.settings = structuredClone(DEFAULT_SETTINGS);
    state.portfolio = [];
    state.snapshots = [];
    state.scanQueue = [];
    syncHeaderAndBadges();
    renderScanQueue();
    renderSettingsTab();
    showToast('All local data cleared', 'warning');
  });

  // Search Modal Events
  document.getElementById('closeSearchModalBtn')?.addEventListener('click', closeSearchModal);
  document.getElementById('searchModal')?.addEventListener('click', (e) => {
    if (e.target.id === 'searchModal') closeSearchModal();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !document.getElementById('searchModal')?.hidden) {
      closeSearchModal();
    }
  });

  const searchInput = document.getElementById('catalogSearchInput');
  searchInput?.addEventListener('input', (e) => runCatalogSearch(e.target.value));
  searchInput?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      const resultsEl = document.getElementById('catalogSearchResults');
      if (resultsEl?._matches?.length) {
        applyPickedCatalogCard(resultsEl._matches[0]);
      } else {
        lookupDirectTcgdexId(searchInput.value);
      }
    }
  });

  document.getElementById('directIdLookupBtn')?.addEventListener('click', () => {
    lookupDirectTcgdexId(searchInput?.value || '');
  });

  document.getElementById('catalogSearchResults')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-pick-idx]');
    if (!btn) return;
    const idx = parseInt(btn.dataset.pickIdx, 10);
    const list = e.currentTarget._matches || [];
    if (list[idx]) {
      await applyPickedCatalogCard(list[idx]);
    }
  });
}

// ── Bootstrapping ───────────────────────────────────────────────────────────

async function bootstrap() {
  registerServiceWorker();

  state.settings = await loadSettings(DEFAULT_SETTINGS);
  state.portfolio = await getPortfolioItems();
  state.snapshots = await getSnapshots();

  initCameraAndInputs();
  wireGlobalEvents();
  renderScanQueue();
  syncHeaderAndBadges();

  // Fetch EUR->USD FX rate & boot scanner engine concurrently (non-blocking)
  getEurToUsdRate()
    .then((rate) => {
      state.eurToUsd = rate;
    })
    .catch(() => {});

  bootScannerEngine();
}

bootstrap();
