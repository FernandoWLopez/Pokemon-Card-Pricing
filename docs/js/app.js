/**
 * PokéVault Main Application Controller
 * Integrates:
 *  - scanner-engine.js: initScanner, getScannerStatus, searchCatalog, detectCardsInImage, identifyCard, refineCardMatch
 *  - condition-guide.js (lazy-loaded): renderConditionLab, openConditionComparator
 *  - camera.js, pricing.js, portfolio.js, storage.js, deep-links.js
 */

import {
  GreenRingCamera,
  wireBatchImageInputs,
  analyzeCanvasQuality,
  imageBlobToCanvas,
} from './camera.js?v=16';
import {
  fetchCardPricing,
  fetchCardPricingBatch,
  deriveFinishesFromMask,
  formatFinishLabel,
  formatPriceSourceStrip,
  recommendBestPrice,
  getEurToUsdRate,
  getFxRates,
  getCachedUsdToCadRate,
  releaseFallbackIndex,
} from './pricing.js?v=15';
import {
  DEFAULT_SETTINGS,
  PLATFORM_DEFINITIONS,
  describePreset,
  valuateItem,
  evaluatePortfolio,
  buildSparklineSvg,
  formatCad,
  formatMoney,
  convertUsdToDisplay,
  convertDisplayToUsd,
} from './portfolio.js?v=15';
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
  loadRipSessions,
  saveRipSession,
  deleteRipSession,
  clearRipSessions,
} from './storage.js?v=15';
import { buildDeepLinks } from './deep-links.js?v=15';
import {
  DEFAULT_SEALED_TEMPLATES,
  loadSealedProducts,
  getSealedProductsForSet,
  createRipSession,
  addPullToRipSession,
  removePullFromRipSession,
  updatePullInRipSession,
  computeRipPnl,
} from './rip-pnl.js';

// Lightweight static tier metadata (matches CONTRACTS.md & condition-guide.js)
// so initial boot never blocks on loading/parsing condition-guide.js + specimen.js + card-look.js.
const CONDITIONS = [
  { code: 'NM', label: 'Near Mint', shortLabel: 'Near Mint', defaultMultiplier: 1.00, color: '#10b981' },
  { code: 'LP', label: 'Lightly Played', shortLabel: 'Light Play', defaultMultiplier: 0.85, color: '#84cc16' },
  { code: 'MP', label: 'Moderately Played', shortLabel: 'Mod Play', defaultMultiplier: 0.68, color: '#f59e0b' },
  { code: 'HP', label: 'Heavily Played', shortLabel: 'Heavy Play', defaultMultiplier: 0.48, color: '#f97316' },
  { code: 'DMG', label: 'Damaged', shortLabel: 'Damaged', defaultMultiplier: 0.28, color: '#ef4444' },
];
const CONDITION_ORDER_INDEX = { NM: 0, LP: 1, MP: 2, HP: 3, DMG: 4 };

function getConditionByCode(code) {
  const key = String(code || '').trim().toUpperCase();
  return CONDITIONS.find((c) => c.code === key) || null;
}

let _conditionGuideMod = null;
let _conditionGuidePromise = null;

function loadConditionGuideMod() {
  if (_conditionGuideMod) return Promise.resolve(_conditionGuideMod);
  if (!_conditionGuidePromise) {
    _conditionGuidePromise = import('./condition-guide.js?v=16')
      .then((mod) => {
        _conditionGuideMod = mod;
        return mod;
      })
      .catch((err) => {
        _conditionGuidePromise = null;
        throw err;
      });
  }
  return _conditionGuidePromise;
}

// Cached Intl currency formatters (100x faster than constructing Intl.NumberFormat per card)
const USD_FMT = new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: 'USD',
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
const EUR_FMT = new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: 'EUR',
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

function formatUsd(amount) {
  if (amount == null || !Number.isFinite(amount)) return '—';
  return `${USD_FMT.format(amount)} USD`;
}

function getActiveCurrency() {
  return state.settings?.displayCurrency === 'CAD' ? 'CAD' : 'USD';
}

function formatActiveMoney(usdAmount) {
  if (usdAmount == null || !Number.isFinite(usdAmount)) return '—';
  return formatMoney(usdAmount, state.settings, state.settings.usdToCad);
}

function formatSignedActiveMoney(usdDelta) {
  if (usdDelta == null || !Number.isFinite(usdDelta)) return '—';
  if (usdDelta > 0.004) return `+${formatActiveMoney(usdDelta)}`;
  if (usdDelta < -0.004) return `-${formatActiveMoney(Math.abs(usdDelta))}`;
  return formatActiveMoney(0);
}

function formatDisplayRange(bestPrice) {
  if (!bestPrice || !bestPrice.hasPrice) return '—';
  if (getActiveCurrency() !== 'CAD') return bestPrice.rangeText || '—';
  const lowDisp = convertUsdToDisplay(bestPrice.lowUsd, state.settings, state.settings.usdToCad);
  const midDisp = convertUsdToDisplay(bestPrice.midUsd, state.settings, state.settings.usdToCad);
  const euDisp = convertUsdToDisplay(bestPrice.euUsd, state.settings, state.settings.usdToCad);
  if (lowDisp != null && midDisp != null && midDisp >= lowDisp) {
    return `CA${USD_FMT.format(lowDisp)} – CA${USD_FMT.format(midDisp)}`;
  }
  if (lowDisp != null) return `From CA${USD_FMT.format(lowDisp)}`;
  if (euDisp != null) return `EU Ref CA${USD_FMT.format(euDisp)}`;
  return '—';
}

function formatEur(amount) {
  if (amount == null || !Number.isFinite(amount)) return '—';
  return `${EUR_FMT.format(amount)} EUR`;
}

// ── App State ───────────────────────────────────────────────────────────────

const state = {
  activeTab: 'scan',
  scanMode: 'check', // 'check' | 'collection' | 'rip'
  reviewSheetQid: null,
  portfolioViewMode: 'list',
  settings: structuredClone(DEFAULT_SETTINGS),
  portfolio: [],
  snapshots: [],
  scanQueue: [], // [{ qid, previewDataUrl, cropCanvas, lastScanResult, baseCandidates, baseLookAlikeWarning, baseLookAlikeReason, refineSerial, refineFinish, refinedActive, suggestedFinish, userChangedFinish, candidates, selectedIdx, lookAlikeWarning, lookAlikeReason, ocr, mode, timingsMs, finish, condition, qty, pricing, pricingLoading, sourceLabel }]
  ripSessions: [],
  activeRipId: null,
  sealedIndex: null,
  catalogSets: [],
  catalogSetsPromise: null,
  sealedIndexPromise: null,
  ripProductOptions: [],
  filters: {
    query: '',
    condition: 'ALL',
    onlyWarnings: false,
    sortBy: 'value',
    sortDir: 'desc',
  },
  scannerMod: null,
  scannerStatus: { stage: 'init', message: 'Loading index…', progress: 0.1, mode: 'loading', count: 0, modelReady: false, modelFailed: false },
  drainingPendingQueue: false,
  conditionLabMounted: false,
  conditionLabMounting: false,
  benchmarksLoaded: false,
  searchModalTargetQid: null, // null = add to portfolio/queue directly, string = override queue item
  searchModalTargetMode: 'default', // 'default' | 'override' | 'rip'
  camera: null,
  resumeCameraAfterModal: false,
  processingCount: 0,
  eurToUsd: 1.08,
};

// ── Render Scheduling, Single-Pass Valuation Cache & DOM Node Caches ────────

let _valuationRev = 0;
let _valuationCache = null;

function invalidateValuationCache() {
  _valuationRev += 1;
}

function getValuationSnapshot() {
  if (_valuationCache && _valuationCache.rev === _valuationRev) {
    return _valuationCache;
  }

  const { summary, enriched: rawEnriched } = evaluatePortfolio(state.portfolio, state.settings);
  const enriched = new Array(rawEnriched.length);
  for (let i = 0; i < rawEnriched.length; i++) {
    const { item, val } = rawEnriched[i];
    enriched[i] = {
      item,
      val,
      searchHay: `${item.name || ''} ${item.localId || ''} ${item.setName || ''} ${item.setId || ''} ${item.cardId || ''}`.toLowerCase(),
    };
  }

  _valuationCache = { rev: _valuationRev, enriched, summary };
  return _valuationCache;
}

function filterAndSortEnriched(enriched, filters) {
  const q = String(filters.query || '').trim().toLowerCase();
  const cond = filters.condition || 'ALL';
  const onlyWarnings = Boolean(filters.onlyWarnings);
  const dir = filters.sortDir === 'asc' ? 1 : -1;
  const sortBy = filters.sortBy || 'value';

  const out = [];
  for (let i = 0; i < enriched.length; i++) {
    const row = enriched[i];
    if (cond !== 'ALL' && row.item.condition !== cond) continue;
    if (onlyWarnings && !row.val.spreadWarning) continue;
    if (q && !row.searchHay.includes(q)) continue;
    out.push(row);
  }

  out.sort((a, b) => {
    let cmp = 0;
    switch (sortBy) {
      case 'value':
        cmp = a.val.totalCondAdj - b.val.totalCondAdj;
        break;
      case 'cash':
        cmp = a.val.totalCash - b.val.totalCash;
        break;
      case 'credit':
        cmp = a.val.totalCredit - b.val.totalCredit;
        break;
      case 'payout':
        cmp = a.val.totalActivePayout - b.val.totalActivePayout;
        break;
      case 'spread':
        cmp = (a.val.spreadRatio || 0) - (b.val.spreadRatio || 0);
        break;
      case 'condition':
        cmp = (CONDITION_ORDER_INDEX[a.item.condition] ?? 99) - (CONDITION_ORDER_INDEX[b.item.condition] ?? 99);
        break;
      case 'set':
        cmp = (a.item.setName || '').localeCompare(b.item.setName || '');
        break;
      case 'name':
        cmp = (a.item.name || '').localeCompare(b.item.name || '');
        break;
      case 'addedAt':
      default:
        cmp = (a.item.addedAt || '').localeCompare(b.item.addedAt || '');
        break;
    }
    return cmp * dir;
  });

  return out;
}

let _queueRafId = 0;
function scheduleQueueRender() {
  if (_queueRafId) return;
  _queueRafId = requestAnimationFrame(() => {
    _queueRafId = 0;
    renderScanQueue();
  });
}

function flushQueueRender() {
  if (_queueRafId) {
    cancelAnimationFrame(_queueRafId);
    _queueRafId = 0;
  }
  renderScanQueue();
}

function flushPortfolioRender({ header = true, list = true } = {}) {
  renderPortfolioTab({ header, list });
}

function setTextIfChanged(el, text) {
  if (el && el.textContent !== text) {
    el.textContent = text;
  }
}

function syncOrderedChildren(parent, desiredNodes) {
  const len = desiredNodes.length;
  if (len === 0) {
    if (parent.childElementCount > 0) parent.replaceChildren();
    return;
  }
  const curChildren = parent.children;
  if (curChildren.length === len) {
    let same = true;
    for (let i = 0; i < len; i++) {
      if (curChildren[i] !== desiredNodes[i]) {
        same = false;
        break;
      }
    }
    if (same) return;
  }
  const desiredSet = new Set(desiredNodes);
  for (let i = curChildren.length - 1; i >= 0; i--) {
    const child = curChildren[i];
    if (!desiredSet.has(child)) {
      child.remove();
    }
  }
  if (parent.childElementCount === 0) {
    const frag = document.createDocumentFragment();
    for (let i = 0; i < len; i++) {
      frag.appendChild(desiredNodes[i]);
    }
    parent.appendChild(frag);
    return;
  }
  for (let i = 0; i < len; i++) {
    const node = desiredNodes[i];
    const current = curChildren[i];
    if (current !== node) {
      parent.insertBefore(node, current || null);
    }
  }
}

const queueCardCache = new Map(); // qid -> { el, kind, sigs, refs }
const portfolioRowCache = new Map(); // uid -> { el, dataSig, priceSig, finishesKey, chipsSig, refs }
const committingQids = new Set();
let committingAll = false;
let batchGen = 0;
let _scannerModPromise = null;
let _refreshingPrices = false;
let lastSearchTrigger = null;
let _prevBodyOverflow = '';
let _lastSparklineKey = '';
let _platformPillsReady = false;
let _presetPillsReady = false;
let _settingsRenderedSig = '';

const PRESET_SHORT_LABELS = {
  lgs_cash: 'Cash',
  lgs_credit: 'Credit',
  online_net: 'Online Net',
  tiered_wholesaler: 'Wholesale',
};

const BASIS_SHORT_LABELS = {
  blendedAvg: 'Blended Avg',
  blendedMedian: 'Blended Median',
  rangeMin: 'Range Low',
  rangeMax: 'Range High',
};

function getPresetShortLabel(preset) {
  if (!preset) return 'Cash';
  return PRESET_SHORT_LABELS[preset.id] || preset.label || 'Payout';
}

function getMobileSourcesSummaryText(collapsed) {
  const ap = state.settings.activePlatforms || DEFAULT_SETTINGS.activePlatforms;
  const activeDefs = PLATFORM_DEFINITIONS.filter((p) => Boolean(ap[p.key]));
  let sourcePart = '';
  if (activeDefs.length === 1) {
    sourcePart = activeDefs[0].shortLabel.replace(/\s*\([^)]*\)/g, '').trim();
  } else if (activeDefs.length > 1) {
    sourcePart = `${activeDefs.length} active`;
  }
  const basisLabel = BASIS_SHORT_LABELS[state.settings.basisMode] || 'Blended Avg';
  const arrow = collapsed ? '▾' : '▴';
  return sourcePart
    ? `Sources · ${sourcePart} · ${basisLabel} ${arrow}`
    : `Sources · ${basisLabel} ${arrow}`;
}

function syncMobileControlsToggle() {
  const toggleBtn = document.getElementById('mobileControlsToggle');
  const panel = toggleBtn?.closest('.controls-panel');
  if (!toggleBtn || !panel) return;
  const collapsed = panel.classList.contains('is-sources-collapsed');
  toggleBtn.setAttribute('aria-expanded', String(!collapsed));
  setTextIfChanged(toggleBtn, getMobileSourcesSummaryText(collapsed));
}

const MODAL_FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

const GEMINI_VISION_URL =
  'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent';

const REFINE_FINISH_OPTIONS = [
  { value: 'any', label: 'All prints', bit: 0 },
  { value: 'holofoil', label: 'Holofoil', bit: 2 },
  { value: 'reverseHolofoil', label: 'Reverse Holofoil', bit: 4 },
  { value: 'normal', label: 'Non-Holo / Standard', bit: 1 },
  { value: 'firstEdition', label: '1st Edition', bit: 8 },
  { value: 'fullArt', label: 'Full Art / Ultra', bit: 32 },
];

const FINISH_HINT_PRICING_MAP = {
  holofoil: ['holofoil', 'unlimited-holofoil', 'cosmos-holofoil', 'shadowless-holofoil'],
  reverseholofoil: ['reverse-holofoil', 'reverseHolofoil'],
  pokeballholofoil: ['pokeball-holofoil'],
  masterballholofoil: ['masterball-holofoil'],
  cosmosholofoil: ['cosmos-holofoil'],
  shadowlessholofoil: ['shadowless-holofoil'],
  '1steditionshadowlessholofoil': ['1st-edition-shadowless-holofoil'],
  normal: ['normal', 'unlimited'],
  firstedition: [
    '1st-edition-holofoil',
    '1stEditionHolofoil',
    '1st-edition-shadowless-holofoil',
    '1st-edition',
    '1stEdition',
  ],
  '1steditionholofoil': [
    '1st-edition-holofoil',
    '1stEditionHolofoil',
    '1st-edition-shadowless-holofoil',
    '1st-edition',
    '1stEdition',
  ],
  '1stedition': ['1st-edition', '1stEdition', '1st-edition-holofoil', '1stEditionHolofoil'],
  '1steditionnormal': ['1st-edition', '1stEdition'],
  unlimitedholofoil: ['unlimited-holofoil', 'holofoil'],
  unlimited: ['unlimited', 'normal'],
};

const FINISH_HINT_DEFAULT_KEY = {
  holofoil: 'holofoil',
  reverseholofoil: 'reverse-holofoil',
  pokeballholofoil: 'pokeball-holofoil',
  masterballholofoil: 'masterball-holofoil',
  cosmosholofoil: 'cosmos-holofoil',
  shadowlessholofoil: 'shadowless-holofoil',
  '1steditionshadowlessholofoil': '1st-edition-shadowless-holofoil',
  normal: 'normal',
  firstedition: '1st-edition-holofoil',
  '1steditionholofoil': '1st-edition-holofoil',
  '1stedition': '1st-edition',
  '1steditionnormal': '1st-edition',
  unlimitedholofoil: 'unlimited-holofoil',
  unlimited: 'unlimited',
};

function deriveInitialFinishes(finishMask, fallbackFinish = 'holofoil') {
  const derived = typeof deriveFinishesFromMask === 'function' ? deriveFinishesFromMask(finishMask) : null;
  if (Array.isArray(derived) && derived.length > 0) return derived;
  return [fallbackFinish || 'holofoil'];
}

function getCardFinishes(q) {
  if (q.pricing?.availableFinishes?.length) {
    return q.pricing.availableFinishes;
  }
  const card = q.candidates?.[q.selectedIdx];
  return deriveInitialFinishes(card?.finishMask, q.finish || 'holofoil');
}

function getPortfolioItemFinishes(item) {
  let list = item.pricing?.availableFinishes?.length
    ? item.pricing.availableFinishes
    : item.availableFinishes?.length
      ? item.availableFinishes
      : item.finishMask
        ? deriveInitialFinishes(item.finishMask, item.finish || 'holofoil')
        : [item.finish || 'holofoil'];
  if (item.finish && !list.includes(item.finish)) {
    list = [item.finish, ...list];
  }
  return list;
}

function formatFinishOptionLabel(finish, pricing, isSingle = false) {
  let label = formatFinishLabel(finish);
  const rec = pricing?.byFinish?.[finish];
  const priceCandidates = [rec?.effectiveMarketUsd, rec?.tcgplayerMarket, rec?.cardmarketTrendUsd];
  let unitPrice = null;
  for (let i = 0; i < priceCandidates.length; i++) {
    const raw = priceCandidates[i];
    if (raw != null && raw !== '' && typeof raw !== 'boolean') {
      const n = Number(raw);
      if (Number.isFinite(n) && n > 0) {
        unitPrice = n;
        break;
      }
    }
  }
  if (unitPrice != null) {
    label = `${label} — ${formatActiveMoney(unitPrice)}`;
  }
  if (isSingle && pricing) {
    return `${label} (Only print)`;
  }
  return label;
}

function getRefineFinishOptions(q) {
  const cands = Array.isArray(q?.candidates) ? q.candidates : [];
  const baseCands = Array.isArray(q?.baseCandidates) ? q.baseCandidates : [];
  const selected = cands[q?.selectedIdx ?? 0] || null;
  const baseTop = baseCands[0] || null;
  const anchor = selected || baseTop;

  const anchorName = String(anchor?.name || '').trim().toLowerCase();
  const anchorSetId = String(anchor?.setId || '').trim().toLowerCase();
  const baseTopName = String(baseTop?.name || '').trim().toLowerCase();
  const baseTopSetId = String(baseTop?.setId || '').trim().toLowerCase();

  let topScore = 0;
  for (const list of [cands, baseCands]) {
    for (const c of list) {
      const sc = Number(c?.score);
      if (Number.isFinite(sc) && sc > topScore) topScore = sc;
    }
  }

  let unionMask = 0;
  if (selected) unionMask |= Number(selected.finishMask) || 0;
  if (baseTop) unionMask |= Number(baseTop.finishMask) || 0;

  for (const list of [cands, baseCands]) {
    for (const c of list) {
      if (!c) continue;
      const mask = Number(c.finishMask) || 0;
      if (!mask) continue;
      const sc = Number(c.score);
      const cName = String(c.name || '').trim().toLowerCase();
      const cSetId = String(c.setId || '').trim().toLowerCase();
      const competitive =
        (Number.isFinite(sc) && topScore - sc <= 0.15) ||
        (anchorName && cName === anchorName) ||
        (baseTopName && cName === baseTopName) ||
        (anchorSetId && cSetId === anchorSetId) ||
        (baseTopSetId && cSetId === baseTopSetId);
      if (competitive) {
        unionMask |= mask;
      }
    }
  }

  if (unionMask === 0) {
    return REFINE_FINISH_OPTIONS;
  }

  const activeVal = String(q?.refineFinish || 'any');
  return REFINE_FINISH_OPTIONS.filter(
    (opt) => opt.value === 'any' || opt.value === activeVal || (unionMask & opt.bit) !== 0
  );
}

function resolvePricingFinish(finishHint, availableFinishes = null) {
  const raw = String(finishHint || '').trim();
  if (!raw || raw.toLowerCase() === 'any') return null;

  const list = Array.isArray(availableFinishes) && availableFinishes.length ? availableFinishes : null;
  if (list && list.includes(raw)) return raw;

  const norm = raw
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]/g, '');
  const candidates = FINISH_HINT_PRICING_MAP[norm] || null;
  if (list) {
    if (candidates) {
      for (const key of candidates) {
        if (list.includes(key)) return key;
      }
    }
    const normMatch = list.find(
      (f) =>
        String(f)
          .normalize('NFKD')
          .replace(/[\u0300-\u036f]/g, '')
          .toLowerCase()
          .replace(/[^a-z0-9]/g, '') === norm
    );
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

function showToast(message, variant = 'info', durationMs = 3000, action = null) {
  const container = document.getElementById('toastContainer');
  if (!container) return;
  const el = document.createElement('div');
  const hasAction = Boolean(action && action.label && typeof action.onClick === 'function');
  el.className = `toast ${variant}${hasAction ? ' has-action' : ''}`;
  if (variant === 'error') {
    el.setAttribute('role', 'alert');
  }
  const timerId = window.setTimeout(() => {
    el.remove();
  }, durationMs);
  if (hasAction) {
    const span = document.createElement('span');
    span.className = 'toast-msg';
    span.textContent = message;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'toast-undo-btn';
    btn.setAttribute('data-toast-action', '');
    btn.textContent = action.label;
    let fired = false;
    btn.addEventListener('click', () => {
      if (fired) return;
      fired = true;
      window.clearTimeout(timerId);
      el.remove();
      Promise.resolve(action.onClick()).catch((err) => {
        console.warn('[toast] Action failed:', err);
      });
    });
    el.appendChild(span);
    el.appendChild(btn);
  } else {
    el.textContent = message;
  }
  container.appendChild(el);
}

let _previewCanvas = null;
let _previewCtx = null;

function makeCompactPreviewUrl(canvas, maxEdge = 320, quality = 0.78) {
  if (!canvas || !canvas.width || !canvas.height) return '';
  try {
    const scale = Math.min(1, maxEdge / Math.max(canvas.width, canvas.height));
    const tw = Math.max(1, Math.round(canvas.width * scale));
    const th = Math.max(1, Math.round(canvas.height * scale));
    if (!_previewCanvas) {
      _previewCanvas = document.createElement('canvas');
      _previewCtx = _previewCanvas.getContext('2d');
    }
    if (_previewCanvas.width !== tw || _previewCanvas.height !== th) {
      _previewCanvas.width = tw;
      _previewCanvas.height = th;
    } else {
      _previewCtx?.clearRect(0, 0, tw, th);
    }
    if (!_previewCtx) return canvas.toDataURL('image/jpeg', quality);
    _previewCtx.imageSmoothingEnabled = true;
    _previewCtx.imageSmoothingQuality = 'medium';
    _previewCtx.drawImage(canvas, 0, 0, tw, th);
    return _previewCanvas.toDataURL('image/jpeg', quality);
  } catch {
    return '';
  }
}

function formatFoilBadge(foil) {
  if (!foil || typeof foil !== 'object' || !foil.ran) return null;
  const pred = String(foil.predictedFinish || 'uncertain').trim().toLowerCase();
  const conf = Number(foil.confidence || 0);
  if (pred === 'uncertain' || !Number.isFinite(conf) || conf < 0.45) return null;
  const pct = Math.round(conf * 100);
  if (pred === 'holofoil') {
    return { label: '✦ Auto: Holo', cls: 'foil-badge is-holo', title: `Foil detector (${pct}% confidence)` };
  }
  if (pred === 'reverse-holofoil' || pred === 'reverseholofoil') {
    return { label: '✦ Auto: Reverse Holo', cls: 'foil-badge is-reverse', title: `Foil detector (${pct}% confidence)` };
  }
  if (pred === 'normal') {
    return { label: 'Auto: Non-Holo', cls: 'foil-badge is-normal', title: `Foil detector (${pct}% confidence)` };
  }
  return null;
}

function releaseCropCanvas(c) {
  if (!c) return;
  if (c._ocrCanvas) {
    c._ocrCanvas.width = 0;
    c._ocrCanvas.height = 0;
    c._ocrCanvas = null;
  }
  if (c._rawCanvas) {
    c._rawCanvas.width = 0;
    c._rawCanvas.height = 0;
    c._rawCanvas = null;
  }
  if (c._ringCrop) {
    releaseCropCanvas(c._ringCrop);
    c._ringCrop = null;
  }
  if (Array.isArray(c._altCrops)) {
    for (const alt of c._altCrops) {
      releaseCropCanvas(alt?.cropCanvas || alt);
    }
    c._altCrops = null;
  }
  if (Array.isArray(c.altCrops)) {
    for (const alt of c.altCrops) {
      releaseCropCanvas(alt?.cropCanvas || alt);
    }
    c.altCrops = null;
  }
  if (typeof c.width === 'number') {
    c.width = 0;
    c.height = 0;
  }
}

function cardImageUrl(imageBase, size = 'low') {
  if (!imageBase || typeof imageBase !== 'string') return 'assets/icon.svg?v=3';
  imageBase = imageBase.trim();
  if (!imageBase || /[\s"'<>\\]/.test(imageBase)) return 'assets/icon.svg?v=3';
  if (imageBase.startsWith('assets/')) {
    if (!/^assets\/[A-Za-z0-9._/-]+$/.test(imageBase) || imageBase.includes('..')) {
      return 'assets/icon.svg?v=3';
    }
    if (/\.svg$/i.test(imageBase)) return imageBase;
  } else {
    try {
      const parsed = new URL(imageBase);
      if (parsed.protocol !== 'https:') return 'assets/icon.svg?v=3';
    } catch {
      return 'assets/icon.svg?v=3';
    }
  }
  if (/\.(?:webp|png|jpe?g|avif)$/i.test(imageBase)) {
    return imageBase;
  }
  const safeSize = size === 'high' ? 'high' : 'low';
  return `${imageBase}/${safeSize}.webp`;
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
      ? 'Scanner Ready'
      : mode === 'phash-ready'
        ? nextModelFailed
          ? 'Fast Offline'
          : `Loading Model (${pct}%)…`
        : mode === 'error'
          ? 'Offline / Manual'
          : 'Loading Scanner…';

  const settingsModeLabel =
    mode === 'full-ready'
      ? 'Ready'
      : mode === 'phash-ready'
        ? nextModelFailed
          ? 'Fast Offline'
          : 'Loading…'
        : mode === 'error'
          ? 'Offline'
          : 'Loading…';

  const shortLabel =
    mode === 'full-ready'
      ? 'Ready'
      : mode === 'phash-ready'
        ? nextModelFailed
          ? 'Offline'
          : `Model ${pct}%`
        : mode === 'error'
          ? 'Manual'
          : 'Loading…';

  const labelEl = document.querySelector('[data-engine-label]');
  const shortEl = document.querySelector('[data-engine-short]');
  const subEl = document.querySelector('[data-engine-sub]');
  const barEl = document.querySelector('[data-engine-bar]');

  setTextIfChanged(labelEl, label);
  setTextIfChanged(shortEl, shortLabel);
  setTextIfChanged(subEl, state.scannerStatus.message || '');
  if (barEl) barEl.style.width = `${mode === 'full-ready' ? 100 : pct}%`;

  const modeBadge = document.getElementById('settingsEngineModeBadge');
  const idxCountEl = document.getElementById('settingsIndexCount');
  const modelStateEl = document.getElementById('settingsModelState');

  if (modeBadge) {
    setTextIfChanged(modeBadge, settingsModeLabel);
    modeBadge.className = `badge ${mode === 'full-ready' ? 'badge-emerald' : mode === 'phash-ready' ? 'badge-amber' : ''}`;
  }
  if (idxCountEl) {
    const count = state.scannerStatus.count || modStatus.count || 0;
    setTextIfChanged(idxCountEl, count > 0 ? count.toLocaleString() : '—');
  }
  if (modelStateEl) {
    setTextIfChanged(
      modelStateEl,
      mode === 'full-ready'
        ? 'Ready'
        : nextModelFailed
          ? 'Fast Offline'
          : mode === 'phash-ready'
            ? `Downloading (${pct}%)`
            : 'Standby'
    );
  }

  // Handle any scans queued while the vision model was downloading
  const hasPending = state.scanQueue.some((q) => q.pendingModel);
  if (hasPending) {
    if (nextModelReady) {
      drainPendingModelQueue();
    } else if (nextModelFailed && !prevModelFailed) {
      scheduleQueueRender();
    } else if (!nextModelFailed && !isVisionModelUnavailable()) {
      const waitMsg = `Waiting for scanner model (${getModelProgressPct()}%)…`;
      for (const q of state.scanQueue) {
        if (!q.pendingModel || q.identifying) continue;
        const entry = queueCardCache.get(q.qid);
        if (entry?.kind === 'pending' && entry.refs?.statusEl) {
          setTextIfChanged(entry.refs.statusEl, waitMsg);
        }
      }
    }
  }
}

let _card3dModPromise = null;
function pauseCameraForModal() {
  if (state.camera?.active) {
    state.resumeCameraAfterModal = true;
    state.camera.stop();
    syncCameraButtonState();
  }
}

function resumeCameraAfterModal() {
  if (!state.resumeCameraAfterModal) return;
  state.resumeCameraAfterModal = false;
  if (state.activeTab === 'scan' && state.camera && !state.camera.active) {
    state.camera.start().catch(() => {});
  }
}

function loadCard3DViewerMod() {
  if (!_card3dModPromise) {
    _card3dModPromise = import('./card-3d-viewer.js?v=23').catch((err) => {
      _card3dModPromise = null;
      throw err;
    });
  }
  return _card3dModPromise;
}

function syncAutoCaptureUI(enabled) {
  const on = Boolean(enabled);
  const autoToggle = document.getElementById('autoCaptureToggle');
  if (autoToggle) autoToggle.checked = on;
  const label = document.getElementById('autoCaptureLabel');
  if (label) {
    label.classList.toggle('is-auto-on', on);
    label.setAttribute('aria-pressed', String(on));
  }
  const text = document.getElementById('autoCaptureText');
  if (text) text.textContent = on ? 'Auto ON' : 'Auto OFF';
}

function ensureScannerModLoaded() {
  if (state.scannerMod) return Promise.resolve(state.scannerMod);
  if (!_scannerModPromise) {
    _scannerModPromise = import('./scanner-engine.js?v=13')
      .then((mod) => {
        state.scannerMod = mod;
        return mod;
      })
      .catch((err) => {
        _scannerModPromise = null;
        throw err;
      });
  }
  return _scannerModPromise;
}

async function bootScannerEngine() {
  try {
    const mod = await ensureScannerModLoaded();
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
  try {
    window.scrollTo({ top: 0, left: 0, behavior: 'instant' });
  } catch {
    window.scrollTo(0, 0);
  }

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

  // Pause camera unconditionally when leaving Scan tab to save mobile battery & stop mid-start streams
  if (tabName !== 'scan') {
    if (state.reviewSheetQid) closeScanResultSheet({ resumeCamera: false });
    if (state.camera) {
      state.camera.setViewportPaused?.(false);
      state.camera.stop();
      syncCameraButtonState();
    }
  }

  if (tabName === 'portfolio') {
    flushPortfolioRender({ header: true, list: true });
  } else if (tabName === 'rip') {
    ensureRipDataLoaded().catch(() => {});
    renderRipTab();
  } else if (tabName === 'condition') {
    mountConditionLabIfNeeded();
  } else if (tabName === 'settings') {
    renderSettingsTab();
    const benchDrawer = document.getElementById('settingsBenchmarksDrawer');
    if (!benchDrawer || benchDrawer.open) {
      renderBenchmarksSection();
    }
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

async function mountConditionLabIfNeeded() {
  if (state.conditionLabMounted) {
    // Follow the newest scan (or a changed finish), but leave a hand-picked card alone
    const next = labCards()[0];
    const key = next && `${next.id}|${next.finish}`;
    if (key && key !== state.labCardKey) state.conditionLab?.setCard?.(next);
    state.labCardKey = key;
    return;
  }
  if (state.conditionLabMounting) return;
  const container = document.getElementById('conditionLabContainer');
  if (!container) return;

  state.conditionLabMounting = true;
  try {
    const mod = await loadConditionGuideMod();
    if (state.conditionLabMounted) return;
    const firstCard = labCards()[0] || null;
    state.conditionLab = mod.renderConditionLab(container, {
      initialTier: 'NM',
      card: firstCard,
      getCards: labCards,
      searchCards: (query) => (state.scannerMod?.searchCatalog?.(query, 12) || []).map((c) => labCard(c)),
    });
    state.conditionLabMounted = true;
    state.labCardKey = firstCard ? `${firstCard.id}|${firstCard.finish}` : undefined;
  } catch (err) {
    console.error('[app] Failed to mount Condition Lab:', err);
    container.innerHTML = `<div class="empty-inline">Could not load Condition Lab.</div>`;
  } finally {
    state.conditionLabMounting = false;
  }
}

function syncHeaderAndBadges() {
  const { summary } = getValuationSnapshot();
  const formattedTotal = formatActiveMoney(summary.totalCondAdj);
  document.querySelectorAll('[data-header-total]').forEach((el) => {
    setTextIfChanged(el, formattedTotal);
  });

  const qCount = state.scanQueue.length;
  const qStr = String(qCount);
  document.querySelectorAll('[data-queue-badge]').forEach((el) => {
    setTextIfChanged(el, qStr);
    el.hidden = qCount === 0;
  });
  const queueSec = document.getElementById('scanQueueSection');
  if (queueSec) {
    queueSec.classList.toggle('is-empty', qCount === 0);
  }

  const pCount = summary.totalCards;
  const pStr = String(pCount);
  document.querySelectorAll('[data-portfolio-badge]').forEach((el) => {
    setTextIfChanged(el, pStr);
    el.hidden = pCount === 0;
  });

  const activeRip = getActiveRipSession();
  const ripPullCount = activeRip
    ? (activeRip.pulls || []).reduce((sum, r) => sum + (Math.max(1, Math.trunc(Number(r?.qty)) || 1)), 0)
    : 0;
  document.querySelectorAll('[data-rip-badge]').forEach((el) => {
    setTextIfChanged(el, String(ripPullCount));
    el.hidden = ripPullCount === 0;
  });

  const sparkPanel = document.getElementById('portfolioSparkline') || document.querySelector('.sparkline-panel');
  if (sparkPanel) {
    sparkPanel.classList.toggle('is-empty', !(state.portfolio.length > 0 && state.snapshots.length > 0));
  }
  syncCurrencyUI();
  syncScanModeUI();
  syncMobileControlsToggle();
}

function syncCurrencyUI() {
  const cur = getActiveCurrency();
  const cadRate = Number(state.settings?.usdToCad || 1.39);
  document.querySelectorAll('[data-currency-label]').forEach((el) => {
    setTextIfChanged(el, cur);
  });
  document.querySelectorAll('[data-cur-opt]').forEach((el) => {
    el.classList.toggle('is-selected', el.getAttribute('data-cur-opt') === cur);
  });
  const sel = document.getElementById('settingsCurrencySelect');
  if (sel && sel.value !== cur) sel.value = cur;
  setTextIfChanged(
    document.getElementById('settingsCadRateNote'),
    `$1 USD = ${formatCad(cadRate)} (Frankfurter FX)`
  );
  setTextIfChanged(document.getElementById('ripCostCurrencyTag'), cur);
  setTextIfChanged(document.getElementById('kpiCashLabel'), `Cash Payout (${cur})`);
  setTextIfChanged(document.getElementById('kpiCreditLabel'), `Store Credit (${cur})`);
  setTextIfChanged(
    document.getElementById('ripFxHint'),
    cur === 'CAD' ? `Showing CAD @ ${cadRate.toFixed(2)}` : 'Live sealed & pull P&L (USD)'
  );
}

async function setDisplayCurrency(nextCur) {
  const target = nextCur === 'CAD' ? 'CAD' : 'USD';
  if (getActiveCurrency() === target) return;
  try {
    state.settings.displayCurrency = target;
    invalidateValuationCache();
    _settingsRenderedSig = '';
    await saveSettings(state.settings);
    syncHeaderAndBadges();
    scheduleQueueRender();
    if (state.reviewSheetQid) renderScanResultSheet();
    if (state.activeTab === 'portfolio') flushPortfolioRender({ header: true, list: true });
    if (state.activeTab === 'rip') {
      syncRipCostCurrencyDisplay();
      renderRipTab();
    }
    if (state.activeTab === 'settings') renderSettingsTab(true);
    showToast(`Currency switched to ${target}`);
  } catch (err) {
    console.warn('[currency] Failed to save currency:', err);
    showToast('Could not save currency preference', 'error');
  }
}

function toggleDisplayCurrency() {
  return setDisplayCurrency(getActiveCurrency() === 'CAD' ? 'USD' : 'CAD');
}

function getActiveRipSession() {
  if (!state.activeRipId) return null;
  return state.ripSessions.find((s) => s.ripId === state.activeRipId) || null;
}

function shortRipLabel(session) {
  if (!session) return 'Pack P&L';
  const base = String(session.setId || session.setName || session.productName || 'Rip').trim();
  const compact = base.length > 10 ? `${base.slice(0, 9)}…` : base;
  return `Rip: ${compact}`;
}

function getScanModeLabel(mode = state.scanMode) {
  if (mode === 'collection') return 'Adding to Collection';
  if (mode === 'rip') {
    const rip = getActiveRipSession();
    return rip ? shortRipLabel(rip) : 'Pack P&L';
  }
  return 'Price Check';
}

function syncScanModeUI() {
  const ripSession = getActiveRipSession();
  if (state.scanMode === 'rip' && !ripSession) {
    state.scanMode = 'check';
  }
  const activeMode = state.scanMode || 'check';
  const ripBtn = document.getElementById('scanModeRipBtn');
  if (ripBtn) {
    setTextIfChanged(ripBtn, ripSession ? shortRipLabel(ripSession) : 'Pack P&L');
  }
  document.querySelectorAll('#scanDestBar [data-scan-mode]').forEach((btn) => {
    const match = btn.getAttribute('data-scan-mode') === activeMode;
    btn.classList.toggle('is-active', match);
    btn.setAttribute('aria-pressed', String(match));
  });
  const ripFab = document.getElementById('ripScanFab');
  if (ripFab) {
    ripFab.hidden = !ripSession;
  }
}

function setScanMode(mode, { navigateIfNoRip = true } = {}) {
  if (mode === 'rip' && !getActiveRipSession()) {
    showToast('Create or select a Rip session first', 'warning');
    if (navigateIfNoRip) switchTab('rip');
    return false;
  }
  state.scanMode = mode === 'collection' || mode === 'rip' ? mode : 'check';
  syncScanModeUI();
  if (state.reviewSheetQid) renderScanResultSheet();
  return true;
}

// ── Camera & Batch Scan Pipeline ────────────────────────────────────────────

function initCameraAndInputs() {
  const videoEl = document.getElementById('cameraVideo');
  const overlayEl = document.getElementById('ringOverlay');
  const statusPillEl = document.getElementById('ringStatusPill');
  const metricsBadgeEl = document.getElementById('ringMetricsBadge');
  const confirmBannerEl = document.getElementById('captureConfirmBanner');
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
    onStateChange: ({ active, quality, message, metrics, zoom, lowLight }) => {
      syncCameraButtonState();
      syncCameraZoomUI(active, zoom);
      if (torchBtnEl) {
        torchBtnEl.classList.toggle('is-suggested', Boolean(active && lowLight && !state.camera?.torchOn));
      }
      if (confirmBannerEl) {
        confirmBannerEl.hidden = !(active && quality === 'captured');
      }
      if (metricsBadgeEl) {
        metricsBadgeEl.hidden = true;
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
  state.camera.setEcoMode(state.settings.ecoMode !== false);
  state.camera.setSoundEnabled(state.settings.soundEffects !== false);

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

  // Viewport pause: pause camera processing whenever viewfinder scrolls off-screen on Scan tab
  const stageEl = document.getElementById('viewfinderStage');
  if (stageEl && typeof IntersectionObserver === 'function') {
    const vpObserver = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (!entry) return;
        const offScreen = state.activeTab === 'scan' && entry.intersectionRatio < 0.35;
        state.camera?.setViewportPaused?.(offScreen);
      },
      { threshold: [0, 0.35] }
    );
    vpObserver.observe(stageEl);
  }

  stageEl?.addEventListener('click', (e) => {
    if (e.target.closest('button, input, label, a')) return;
    if (!state.camera) return;
    if (!state.camera.active) {
      startCameraAction();
    } else if (!state.camera.autoCapture) {
      state.camera.captureFrame('camera-manual');
    } else {
      state.camera.markActivity();
    }
  });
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
    syncAutoCaptureUI(Boolean(state.settings.autoCapture));
    autoToggle.addEventListener('change', async () => {
      try {
        state.settings.autoCapture = autoToggle.checked;
        syncAutoCaptureUI(autoToggle.checked);
        state.camera.setAutoCapture(autoToggle.checked);
        await saveSettings(state.settings);
        showToast(autoToggle.checked ? 'Auto-capture ON' : 'Auto-capture OFF');
      } catch (err) {
        console.warn('[settings] Failed to save auto-capture:', err);
        showToast('Could not save auto-capture setting', 'error');
      }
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
    isPasteEnabled: () =>
      state.activeTab === 'scan' &&
      Boolean(document.getElementById('searchModal')?.hidden) &&
      !document.querySelector('.cl-modal-backdrop'),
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

  // Bring the idle bubble back when the camera stops. A failed start leaves its own message showing.
  const rig = document.getElementById('bubbleRig');
  if (!rig || (!active && rig.dataset.starting)) return;
  rig.dataset.camera = active ? 'live' : 'idle';
  const fallback = document.getElementById('cameraFallback');
  if (!active && fallback?.hidden) {
    fallback.hidden = false;
    const msg = fallback.querySelector('[data-camera-fallback-msg]');
    if (msg) msg.textContent = 'Center card in frame.';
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
  if (!qItem || qItem.identifying || !qItem.cropCanvas || !state.scannerMod?.identifyCard) return;

  const gen = qItem.identifyGen || 0;
  const canvasToIdentify = qItem.cropCanvas;
  qItem.identifying = true;
  scheduleQueueRender();

  try {
    const idRes = await state.scannerMod.identifyCard(canvasToIdentify, {
      topK: 5,
      useOcr: Boolean(state.settings.useOcr),
      forcePhashOnly: Boolean(forcePhashOnly),
      fastPath: state.settings.ecoMode !== false,
      qualityMetrics: qItem.qualityMetrics || null,
    });
    const latest = state.scanQueue.find((q) => q.qid === qid);
    if (!latest || (latest.identifyGen || 0) !== gen) {
      if (!latest || latest.cropCanvas !== canvasToIdentify) {
        releaseCropCanvas(canvasToIdentify);
      }
      return;
    }

    if (!latest.previewDataUrl && canvasToIdentify) {
      latest.previewDataUrl = makeCompactPreviewUrl(canvasToIdentify, 320, 0.78);
    }
    releaseCropCanvas(latest.cropCanvas);
    latest.cropCanvas = null;

    const candidates = Array.isArray(idRes?.candidates) ? idRes.candidates : [];
    const isNotCard = idRes?.cardVerdict?.status === 'not_a_card';
    const topCard = candidates[0] || null;
    const maskFinishes = deriveInitialFinishes(topCard?.finishMask, 'holofoil');
    const initialFinish = resolvePricingFinish(idRes?.suggestedFinish, maskFinishes) || maskFinishes[0];
    latest.lastScanResult = idRes || null;
    latest.cardVerdict = idRes?.cardVerdict || null;
    latest.showGuessAnyway = false;
    latest.baseCandidates = candidates.slice();
    latest.baseLookAlikeWarning = Boolean(idRes?.lookAlikeWarning);
    latest.baseLookAlikeReason = idRes?.lookAlikeReason || null;
    latest.refineSerial = idRes?.ocr?.normalizedSerial || idRes?.numberReader?.freeRead?.text || '';
    latest.refineFinish = 'any';
    latest.refinedActive = false;
    latest.foil = idRes?.foil || null;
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
    latest.pricingLoading = !isNotCard && candidates.length > 0;

    scheduleQueueRender();
    syncHeaderAndBadges();

    if (candidates[0] && !isNotCard) {
      loadPricingForQueueItem(latest.qid);
    }
  } catch (err) {
    console.warn('[scan] identifyQueuedItem failed:', err);
    const latest = state.scanQueue.find((q) => q.qid === qid);
    if (latest && (latest.identifyGen || 0) === gen) {
      latest.pendingModel = false;
      latest.identifying = false;
      latest.mode = 'error';
      latest.candidates = [];
      releaseCropCanvas(latest.cropCanvas);
      latest.cropCanvas = null;
      scheduleQueueRender();
    } else if (latest) {
      latest.identifying = false;
      scheduleQueueRender();
    } else {
      releaseCropCanvas(canvasToIdentify);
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
  if (!Array.isArray(imageItems) || !imageItems.length) return;
  const myBatchGen = batchGen;
  let remaining = imageItems.length;
  state.processingCount += remaining;
  updateProcessingBanner(
    `Scanning ${state.processingCount} ${state.processingCount === 1 ? 'photo' : 'photos'}…`
  );

  try {
    if (!state.scannerMod) {
      try {
        await ensureScannerModLoaded();
      } catch {
        // Proceed gracefully with full-frame fallback if scanner module failed
      }
    }

    for (const item of imageItems) {
      let sourceRetained = false;
      try {
        if (myBatchGen !== batchGen) {
          releaseCropCanvas(item.canvas);
          continue;
        }

        let crops = [];
        if (state.scannerMod?.detectCardsInImage) {
          try {
            crops = await state.scannerMod.detectCardsInImage(item.canvas, {
              maxCards: item.assumeSingleCard ? 1 : 12,
              assumeSingleCard: Boolean(item.assumeSingleCard),
              ringAligned: Boolean(item.ringAligned),
            });
          } catch (err) {
            console.warn('[scan] detectCardsInImage failed, using full frame:', err);
          }
        }

        if (myBatchGen !== batchGen) {
          if (Array.isArray(crops)) {
            for (const c of crops) {
              if (c?._ringCrop) releaseCropCanvas(c._ringCrop);
              if (c?.cropCanvas && c.cropCanvas !== item.canvas) releaseCropCanvas(c.cropCanvas);
            }
          }
          releaseCropCanvas(item.canvas);
          continue;
        }

        if (!Array.isArray(crops) || crops.length === 0) {
          crops = [
            {
              quad: null,
              cropCanvas: item.canvas,
              previewDataUrl: makeCompactPreviewUrl(item.canvas, 320, 0.78),
              confidence: 0.5,
            },
          ];
        }

        // Process in reverse order so unshift preserves reading order on multi-card / binder pages
        for (let ci = crops.length - 1; ci >= 0; ci--) {
          const crop = crops[ci];
          if (crop._ringCrop && crop.cropCanvas && !crop.cropCanvas._ringCrop) {
            crop.cropCanvas._ringCrop = crop._ringCrop;
          }

          if (myBatchGen !== batchGen) {
            releaseCropCanvas(crop.cropCanvas);
            continue;
          }

          const cropQuality = item.qualityMetrics || analyzeCanvasQuality(crop.cropCanvas) || null;
          let previewDataUrl = crop.previewDataUrl || makeCompactPreviewUrl(crop.cropCanvas, 320, 0.78);
          if (previewDataUrl && previewDataUrl.length > 90000 && crop.cropCanvas) {
            const compact = makeCompactPreviewUrl(crop.cropCanvas, 560, 0.80);
            if (compact) previewDataUrl = compact;
          }
          const modelReadyNow = isVisionModelReady();

          if (!modelReadyNow) {
            // Never silently run low-accuracy pHash-only while DINOv3 ViT-S+/16 WASM is still loading!
            if (crop.cropCanvas === item.canvas) sourceRetained = true;
            const qItem = {
              qid: generateUid(),
              identifyGen: 0,
              previewDataUrl,
              cropCanvas: crop.cropCanvas,
              lastScanResult: null,
              cardVerdict: null,
              showGuessAnyway: false,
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
            scheduleQueueRender();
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
                fastPath: state.settings.ecoMode !== false,
                qualityMetrics: cropQuality,
              });
            } catch (err) {
              console.warn('[scan] identifyCard failed:', err);
            }
          }

          // Free crop backing stores immediately once previewDataUrl is captured & identification finished
          releaseCropCanvas(crop.cropCanvas);

          if (myBatchGen !== batchGen) {
            continue;
          }

          const candidates = Array.isArray(idRes?.candidates) ? idRes.candidates : [];
          const isNotCard = idRes?.cardVerdict?.status === 'not_a_card';
          const topCard = candidates[0] || null;
          const maskFinishes = deriveInitialFinishes(topCard?.finishMask, 'holofoil');
          const initialFinish = resolvePricingFinish(idRes?.suggestedFinish, maskFinishes) || maskFinishes[0];
          const qItem = {
            qid: generateUid(),
            identifyGen: 0,
            previewDataUrl,
            cropCanvas: null,
            lastScanResult: idRes || null,
            cardVerdict: idRes?.cardVerdict || null,
            showGuessAnyway: false,
            baseCandidates: candidates.slice(),
            baseLookAlikeWarning: Boolean(idRes?.lookAlikeWarning),
            baseLookAlikeReason: idRes?.lookAlikeReason || null,
            refineSerial: idRes?.ocr?.normalizedSerial || idRes?.numberReader?.freeRead?.text || '',
            refineFinish: 'any',
            refinedActive: false,
            foil: idRes?.foil || null,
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
            finish: initialFinish,
            condition: 'NM',
            qty: 1,
            pricing: null,
            pricingLoading: !isNotCard && candidates.length > 0,
            sourceLabel: item.filename || item.source || 'scan',
          };

          state.scanQueue.unshift(qItem);
          if (crops.length === 1) {
            flushQueueRender();
          } else {
            scheduleQueueRender();
          }
          syncHeaderAndBadges();

          if (
            (candidates[0] || isNotCard) &&
            typeof item.source === 'string' &&
            item.source.startsWith('camera') &&
            !state.settings.rapidStackMode
          ) {
            state.camera?.setReviewHold?.(true);
            openScanResultSheet(qItem.qid);
          }

          if (candidates[0] && !isNotCard) {
            loadPricingForQueueItem(qItem.qid);
          }

          if (crops.length > 1 && ci > 0) {
            await new Promise((r) => setTimeout(r, 16));
          }
        }
      } catch (err) {
        console.warn('[scan] Failed to process input photo:', err);
        showToast('Could not process photo', 'error');
      } finally {
        if (!sourceRetained) {
          releaseCropCanvas(item.canvas);
        }
        remaining -= 1;
        state.processingCount = Math.max(0, state.processingCount - 1);
        updateProcessingBanner(
          state.processingCount > 0
            ? `Scanning ${state.processingCount} ${state.processingCount === 1 ? 'photo' : 'photos'}…`
            : ''
        );
      }
    }
  } catch (err) {
    console.warn('[scan] Batch image processing failed:', err);
    showToast('Scanning interrupted', 'error');
  } finally {
    if (remaining > 0) {
      state.processingCount = Math.max(0, state.processingCount - remaining);
      remaining = 0;
    }
    updateProcessingBanner(
      state.processingCount > 0
        ? `Scanning ${state.processingCount} ${state.processingCount === 1 ? 'photo' : 'photos'}…`
        : ''
    );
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
    showToast('Add a Gemini API key in Settings to enable 1-tap vision rescue', 'warning', 4200);
    switchTab('settings');
    window.setTimeout(() => {
      const inp = document.getElementById('geminiKeyInput');
      if (inp) {
        const drawer = inp.closest('details');
        if (drawer) drawer.open = true;
        inp.scrollIntoView({ behavior: 'smooth', block: 'center' });
        inp.focus();
      }
    }, 150);
    return;
  }

  const imgPayload = extractBase64JpegFromQueueItem(qItem);
  if (!imgPayload) {
    showToast('No card image available for Gemini rescue', 'warning');
    return;
  }

  qItem.geminiLoading = true;
  scheduleQueueRender();

  try {
    const resp = await fetch(GEMINI_VISION_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-goog-api-key': apiKey,
      },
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
      throw new Error(`Gemini API HTTP ${resp.status}`);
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
      latest.identifyGen = (latest.identifyGen || 0) + 1;
      if (latest.cropCanvas) {
        releaseCropCanvas(latest.cropCanvas);
        latest.cropCanvas = null;
      }
      latest.pendingModel = false;
      latest.identifying = false;
      latest.mode = 'gemini-rescue';
      latest.cardVerdict = { status: 'confident', label: 'Manual Pick', reason: null };
      latest.showGuessAnyway = false;
      latest.lookAlikeWarning = false;
      latest.lookAlikeReason = null;
      latest.refinedActive = false;
      latest.userChangedFinish = false;
      latest.finish = deriveInitialFinishes(match.finishMask, 'holofoil')[0];
      latest.pricing = null;
      latest.pricingLoading = true;
      flushQueueRender();
      syncHeaderAndBadges();
      await loadPricingForQueueItem(latest.qid, true);
      showToast(`Gemini matched ${match.name} (${formatSerial(match.localId, match.setOfficial)})`, 'success', 3800);
    } else {
      flushQueueRender();
      const queryHint = `${gName} ${gNum.split('/')[0] || ''}`.trim();
      showToast(`Gemini read "${queryHint || gSet}" — pick print from catalog`, 'warning', 4200);
      openSearchModal(qid);
      const inp = document.getElementById('catalogSearchInput');
      if (inp && queryHint) {
        inp.value = queryHint;
        runCatalogSearch(queryHint);
      }
    }
  } catch (err) {
    const safeMsg = err instanceof Error ? err.message : 'request error';
    console.warn('[gemini] Vision rescue failed:', safeMsg);
    const latest = state.scanQueue.find((q) => q.qid === qid);
    if (latest) {
      latest.geminiLoading = false;
      scheduleQueueRender();
    }
    showToast(`Gemini rescue failed: ${safeMsg || 'check key / network'}`, 'error', 4200);
  }
}

async function loadPricingForQueueItem(qid, forceRefresh = false) {
  const qItem = state.scanQueue.find((q) => q.qid === qid);
  if (!qItem) return;
  const card = qItem.candidates[qItem.selectedIdx];
  if (!card) return;

  const reqSeq = (qItem._pricingReqSeq || 0) + 1;
  qItem._pricingReqSeq = reqSeq;
  const targetCardId = card.id;
  qItem.pricingLoading = true;
  scheduleQueueRender();

  try {
    const bundle = await fetchCardPricing(card, { forceRefresh });
    const latest = state.scanQueue.find((q) => q.qid === qid);
    if (!latest || latest._pricingReqSeq !== reqSeq) return;
    const latestCard = latest.candidates[latest.selectedIdx];
    if (!latestCard || latestCard.id !== targetCardId) return;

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
    flushQueueRender();
    if (state.reviewSheetQid === latest.qid) {
      renderScanResultSheet();
    }
  } catch (err) {
    console.warn('[pricing] Queue item pricing failed:', err);
    const latest = state.scanQueue.find((q) => q.qid === qid);
    if (latest && latest._pricingReqSeq === reqSeq) {
      const latestCard = latest.candidates[latest.selectedIdx];
      if (!latestCard || latestCard.id === targetCardId) {
        latest.pricingLoading = false;
        flushQueueRender();
        if (state.reviewSheetQid === latest.qid) {
          renderScanResultSheet();
        }
      }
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
  qItem.cardVerdict = { status: 'confident', label: 'Manual Pick', reason: null };
  qItem.showGuessAnyway = false;
  qItem.lookAlikeWarning = Boolean(res.lookAlikeWarning);
  qItem.lookAlikeReason = res.lookAlikeReason || null;
  qItem.refinedActive = Boolean(serial.trim() || finish !== 'any');
  if (res.suggestedFinish !== undefined) {
    qItem.suggestedFinish = res.suggestedFinish || null;
  }

  const explicitFinish = finish && finish !== 'any' ? finish : null;
  const nextCard = nextCandidates[0] || null;
  const availFinishes = !cardChanged
    ? qItem.pricing?.availableFinishes || deriveInitialFinishes(nextCard?.finishMask, qItem.finish)
    : deriveInitialFinishes(nextCard?.finishMask, 'holofoil');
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
    qItem.finish = availFinishes[0];
    qItem.userChangedFinish = false;
  }

  if (cardChanged) {
    qItem.pricing = null;
    qItem.pricingLoading = true;
  }

  flushQueueRender();
  syncHeaderAndBadges();
  if (cardChanged || !qItem.pricing) {
    await loadPricingForQueueItem(qItem.qid);
  }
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

  const restoredCard = restored[0] || null;
  const restoredAvail = !cardChanged
    ? qItem.pricing?.availableFinishes || deriveInitialFinishes(restoredCard?.finishMask, qItem.finish)
    : deriveInitialFinishes(restoredCard?.finishMask, 'holofoil');
  const baseFinish = resolvePricingFinish(qItem.suggestedFinish, restoredAvail);
  if (baseFinish) {
    qItem.finish = baseFinish;
  } else if (cardChanged) {
    qItem.finish = restoredAvail[0];
  } else if (qItem.pricing?.defaultFinish) {
    qItem.finish = qItem.pricing.defaultFinish;
  }

  if (cardChanged) {
    qItem.pricing = null;
    qItem.pricingLoading = restored.length > 0;
  }

  flushQueueRender();
  // Explicitly clear input value for Safari even if input retained focus
  const cachedSerialInput = queueCardCache.get(qid)?.refs?.refineSerialInput;
  if (cachedSerialInput) cachedSerialInput.value = '';
  syncHeaderAndBadges();
  if (qItem.candidates[0] && (cardChanged || !qItem.pricing)) {
    await loadPricingForQueueItem(qItem.qid);
  }
}

// ── Render Scan Review Queue (Keyed by data-qid with In-Place DOM Patching) ─

let _lastLiveHudSig = '';

function dismissQueueItem(qid) {
  const qItem = state.scanQueue.find((q) => q.qid === qid);
  if (!qItem) return false;
  if (state.reviewSheetQid === qid) {
    closeScanResultSheet({ resumeCamera: true });
  }
  if (qItem.cropCanvas) {
    releaseCropCanvas(qItem.cropCanvas);
    qItem.cropCanvas = null;
  }
  state.scanQueue = state.scanQueue.filter((q) => q.qid !== qid);
  queueCardCache.delete(qid);
  flushQueueRender();
  syncHeaderAndBadges();
  return true;
}

function retakeQueueItem(qid) {
  dismissQueueItem(qid);
  document.getElementById('viewfinderStage')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  if (state.camera && !state.camera.active) {
    state.camera.start().catch(() => {});
  }
}

function renderLiveScanHud() {
  const hud = document.getElementById('liveScanHud');
  if (!hud) return;
  const topQ = state.scanQueue.find((q) => !q.pendingModel) || null;
  if (!topQ) {
    hud.classList.remove('is-not-card', 'is-best-guess');
    if (!hud.hidden) hud.hidden = true;
    if (_lastLiveHudSig !== '') {
      _lastLiveHudSig = '';
      hud.innerHTML = '';
    }
    return;
  }

  if (topQ.cardVerdict?.status === 'not_a_card' && !topQ.showGuessAnyway) {
    const isBack = Boolean(topQ.cardVerdict?.isCardBack);
    const titleTxt = isBack ? 'Card back detected' : 'No Pokémon card detected';
    const subTxt = isBack ? 'Flip card over' : 'Retake centered';
    const thumbSrc = topQ.previewDataUrl || 'assets/icon.svg?v=3';
    const sig = `not_card|${topQ.qid}|${isBack ? 1 : 0}|${topQ.previewDataUrl ? 1 : 0}`;
    hud.classList.add('is-not-card');
    hud.classList.remove('is-best-guess');
    if (hud.hidden) hud.hidden = false;
    if (_lastLiveHudSig === sig) return;
    _lastLiveHudSig = sig;
    hud.innerHTML = `
      <img class="live-hud-thumb" src="${esc(thumbSrc)}" alt="${esc(titleTxt)}" onerror="this.src='assets/icon.svg?v=3'" />
      <div class="live-hud-info">
        <strong class="is-warn">${esc(titleTxt)}</strong>
        <span>${esc(subTxt)}</span>
      </div>
      <div class="live-hud-right">
        <div class="live-hud-actions">
          <button type="button" class="btn btn-primary btn-sm" data-hudaction="retake-scan" data-qid="${esc(topQ.qid)}">Retake</button>
          <button type="button" class="btn btn-ghost btn-sm" data-hudaction="dismiss" data-qid="${esc(topQ.qid)}" aria-label="Dismiss">✕</button>
        </div>
      </div>
    `;
    return;
  }

  if (!topQ.candidates?.[topQ.selectedIdx]) {
    hud.classList.remove('is-not-card', 'is-best-guess');
    if (!hud.hidden) hud.hidden = true;
    if (_lastLiveHudSig !== '') {
      _lastLiveHudSig = '';
      hud.innerHTML = '';
    }
    return;
  }

  const d = buildMatchedCardViewData(topQ);
  if (!d?.card) {
    hud.hidden = true;
    return;
  }
  const isBestGuess = d.verdictStatus === 'best_guess';
  const finishTxt = formatFinishLabel(d.selectedFinish);
  const sig = `${isBestGuess ? 'best_guess' : 'confident'}|${topQ.qid}|${d.card.id}|${d.selectedFinish}|${d.heroPriceText}|${d.condDef.code}`;
  hud.classList.remove('is-not-card');
  hud.classList.toggle('is-best-guess', isBestGuess);
  if (hud.hidden) hud.hidden = false;
  if (_lastLiveHudSig === sig) return;
  _lastLiveHudSig = sig;
  hud.innerHTML = isBestGuess
    ? `
      <img class="live-hud-thumb" src="${esc(cardImageUrl(d.card.imageBase, 'low'))}" alt="${esc(d.card.name)}" data-hudaction="inspect-3d" data-qid="${esc(topQ.qid)}" onerror="this.src='assets/icon.svg?v=3'" />
      <div class="live-hud-info">
        <span class="live-hud-pill is-amber">Best Guess</span>
        <strong>${esc(d.card.name)}</strong>
        <span>${esc(d.serialText)} · ${esc(finishTxt)}</span>
      </div>
      <div class="live-hud-right">
        <span class="live-hud-price is-amber">${esc(d.heroPriceText)}</span>
        <div class="live-hud-actions">
          <button type="button" class="btn btn-secondary btn-sm" data-hudaction="open-sheet" data-qid="${esc(topQ.qid)}">Review</button>
        </div>
      </div>
    `
    : `
      <img class="live-hud-thumb" src="${esc(cardImageUrl(d.card.imageBase, 'low'))}" alt="${esc(d.card.name)}" data-hudaction="inspect-3d" data-qid="${esc(topQ.qid)}" onerror="this.src='assets/icon.svg?v=3'" />
      <div class="live-hud-info">
        <strong>${esc(d.card.name)}</strong>
        <span>${esc(d.serialText)} · ${esc(finishTxt)}</span>
      </div>
      <div class="live-hud-right">
        <span class="live-hud-price">${esc(d.heroPriceText)}</span>
        <div class="live-hud-actions">
          <button type="button" class="btn btn-primary btn-sm" data-hudaction="quick-add" data-qid="${esc(topQ.qid)}">+ Add</button>
          <button type="button" class="btn btn-ghost btn-sm" data-hudaction="open-sheet" data-qid="${esc(topQ.qid)}">Review</button>
        </div>
      </div>
    `;
}

function renderScanQueue() {
  const queueSec = document.getElementById('scanQueueSection');
  const listEl = document.getElementById('scanQueueList');
  const countPill = document.getElementById('queueCountPill');
  const addAllBtn = document.getElementById('addAllHighConfBtn');
  const clearBtn = document.getElementById('clearQueueBtn');
  if (queueSec) {
    queueSec.classList.toggle('is-empty', state.scanQueue.length === 0);
  }
  renderLiveScanHud();
  if (!listEl) return;

  const count = state.scanQueue.length;
  setTextIfChanged(countPill, String(count));

  let highConfCount = 0;
  for (let i = 0; i < count; i++) {
    const q = state.scanQueue[i];
    const top = q.candidates[q.selectedIdx];
    const vStatus = q.cardVerdict?.status;
    if (vStatus !== 'not_a_card' && vStatus !== 'best_guess' && top && (top.score ?? 1) >= 0.75) {
      highConfCount += 1;
    }
  }

  if (addAllBtn) {
    addAllBtn.hidden = highConfCount === 0;
    addAllBtn.disabled = committingAll;
    setTextIfChanged(addAllBtn, `Add High-Conf (${highConfCount})`);
  }
  if (clearBtn) {
    clearBtn.hidden = count === 0;
  }

  if (count === 0) {
    queueCardCache.clear();
    if (listEl.dataset.queueState !== 'empty') {
      listEl.dataset.queueState = 'empty';
      listEl.innerHTML = `
        <div class="empty-state-card">
          <svg width="72" height="72" viewBox="0 0 48 48" fill="none" aria-hidden="true"><rect x="6" y="11" width="22" height="30" rx="5" transform="rotate(-14 17 26)" fill="#4db4ff" stroke="#1d2547" stroke-width="3"/><rect x="18" y="9" width="22" height="30" rx="5" transform="rotate(8 29 24)" fill="#fff" stroke="#2f2747" stroke-width="3"/><circle cx="29" cy="24" r="5" fill="#ffc94a" stroke="#2f2747" stroke-width="2.6"/></svg>
          <h3>Queue empty</h3>
          <p>Scan or drop cards to review matches and prices.</p>
        </div>
      `;
    }
    return;
  }

  if (listEl.dataset.queueState !== 'items') {
    listEl.dataset.queueState = 'items';
  }

  const activeQids = new Set();
  const desiredNodes = new Array(count);

  for (let i = 0; i < count; i++) {
    const q = state.scanQueue[i];
    activeQids.add(q.qid);
    const kind = q.pendingModel
      ? 'pending'
      : q.cardVerdict?.status === 'not_a_card' && !q.showGuessAnyway
        ? 'not_card'
        : q.candidates[q.selectedIdx]
          ? 'matched'
          : 'unmatched';
    let entry = queueCardCache.get(q.qid);
    if (!entry || entry.kind !== kind) {
      entry = createQueueCardEntry(q, kind);
      queueCardCache.set(q.qid, entry);
    } else {
      patchQueueCardEntry(entry, q);
    }
    desiredNodes[i] = entry.el;
  }

  if (queueCardCache.size > activeQids.size) {
    for (const qid of queueCardCache.keys()) {
      if (!activeQids.has(qid)) queueCardCache.delete(qid);
    }
  }

  syncOrderedChildren(listEl, desiredNodes);
}

function renderBlurWarningHtml(q) {
  const isBlurry = Boolean(q.quality?.isBlurry || q.qualityMetrics?.isBlurry);
  if (!isBlurry) return '';
  const ocrSkipNote = q.ocr?.skippedLowSharpness ? ' (OCR skipped)' : '';
  return `
    <div class="lookalike-banner blur-warning-banner" data-blur-warning role="alert">
      <span>📷</span>
      <div>
        <strong>Blurry photo</strong> — pull back 2–4 in &amp; retake, or tap <strong>Gemini Rescue</strong>.${esc(ocrSkipNote)}
      </div>
    </div>
  `;
}

function getGeminiButtonState(q) {
  const hasKey = Boolean(getGeminiApiKey());
  return {
    visible: Boolean(q.cropCanvas || q.previewDataUrl),
    disabled: Boolean(q.geminiLoading),
    label: q.geminiLoading ? 'Identifying…' : 'Gemini Rescue',
    title: hasKey
      ? 'Identify with Gemini 2.5 Flash'
      : 'Add a free Gemini API key in Settings to enable 1-tap rescue',
  };
}

function renderGeminiButtonHtml(q) {
  const st = getGeminiButtonState(q);
  if (!st.visible) return '';
  return `
    <button class="btn btn-secondary btn-sm" type="button" data-qaction="gemini-rescue" data-qid="${esc(q.qid)}" title="${esc(st.title)}" ${st.disabled ? 'disabled' : ''}>
      ${esc(st.label)}
    </button>
  `;
}

function renderRefineMatchHtml(q, refineOptions = getRefineFinishOptions(q)) {
  if (!q.lastScanResult || typeof state.scannerMod?.refineCardMatch !== 'function') return '';
  const serialVal = String(q.refineSerial || '');
  const finishVal = String(q.refineFinish || 'any');
  const canReset = Boolean(q.refinedActive || serialVal.trim() || finishVal !== 'any');
  const summaryText = q.refinedActive ? formatRefineSummary(serialVal, finishVal) : '';

  return `
    <div class="refine-bar" data-refine-bar>
      <div class="refine-bar-head">
        <span class="field-label">Refine Match</span>
        <span data-qslot="refine-status">${summaryText ? `<span class="badge badge-emerald" data-refine-status>Refined by: ${esc(summaryText)}</span>` : ''}</span>
      </div>
      <div class="refine-bar-controls">
        <input
          type="text"
          class="text-input"
          data-qaction="refine-serial"
          data-qid="${esc(q.qid)}"
          placeholder="Card # (e.g. 51/99)"
          aria-label="Refine by card serial number"
          value="${esc(serialVal)}"
        />
        <select
          class="select-input"
          data-qaction="refine-finish"
          data-qid="${esc(q.qid)}"
          aria-label="Refine by card finish"
        >
          ${refineOptions
            .map(
              (opt) => `<option value="${esc(opt.value)}" ${opt.value === finishVal ? 'selected' : ''}>${esc(opt.label)}</option>`
            )
            .join('')}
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

function buildMatchedCardViewData(q) {
  const card = q.candidates[q.selectedIdx];
  const scorePct = Math.round((card.score ?? 1) * 100);
  const confCls = confidenceClass(card.score ?? 1);
  const finishes = getCardFinishes(q);
  const selectedFinish = finishes.includes(q.finish) ? q.finish : finishes[0];
  const isSingleFinish = Boolean(q.pricing && finishes.length === 1);
  const finishOptions = finishes.map((f) => ({
    value: f,
    label: formatFinishOptionLabel(f, q.pricing, isSingleFinish),
  }));
  const finishLabelsKey = finishOptions.map((o) => `${o.value}=${o.label}`).join('|');
  const finishesKey = `${finishes.join('|')}::${finishLabelsKey}`;
  const condDef = getConditionByCode(q.condition) || CONDITIONS[0];
  const condPct = Math.round((state.settings.conditionMultipliers[condDef.code] ?? 1) * 100);

  const virtualItem = {
    cardId: card.id,
    name: card.name,
    localId: card.localId,
    setId: card.setId,
    setName: card.setName,
    finish: selectedFinish,
    condition: q.condition,
    qty: q.qty,
    pricing: q.pricing,
  };
  const val = valuateItem(virtualItem, state.settings);
  const bestPrice = recommendBestPrice(q.pricing, selectedFinish, q.condition, state.settings, q.qty);
  const links = buildDeepLinks(card, q.pricing, selectedFinish);
  const rawPriceSourceLine = formatPriceSourceStrip(q.pricing, selectedFinish, state.settings, {
    loading: q.pricingLoading,
    condition: q.condition,
  });
  const isDinov3 = String(q.mode || '').toLowerCase().includes('dinov3');
  const engineTag = isDinov3 ? ' · DINOv3' : '';
  const priceSourceLine = isDinov3 ? `${rawPriceSourceLine} · DINOv3` : rawPriceSourceLine;
  const verdictStatus = q.cardVerdict?.status || 'confident';

  const matchBadge =
    q.mode === 'gemini-rescue'
      ? `<span class="badge badge-emerald">Gemini Match</span>`
      : verdictStatus === 'best_guess'
        ? `<span class="badge badge-amber" data-q="verdict-badge">Best Guess · ${scorePct}%</span>`
        : `<span class="badge ${confCls}">${scorePct}% match</span>`;
  const hasSpreadRatio = val.spreadRatio != null && Number.isFinite(Number(val.spreadRatio));
  const spreadTitle = hasSpreadRatio
    ? `TCGplayer Market is ${val.spreadRatio}× Cardmarket USD Trend`
    : 'TCGplayer Market significantly exceeds Cardmarket USD Trend';
  const spreadBadge = val.spreadWarning
    ? `<span class="badge badge-danger" title="${esc(spreadTitle)}">⚠ Spread</span>`
    : '';
  const buyoutBadge = val.buyoutWarning
    ? `<span class="badge badge-danger" title="${esc(val.outlierReason || 'Possible buyout or active listing spike on TCGplayer')}">⚠ Buyout</span>`
    : '';
  const badgesHtml = `${matchBadge}${buyoutBadge}${spreadBadge}`;

  const bestGuessBannerHtml =
    verdictStatus === 'best_guess'
      ? `<div class="best-guess-banner" data-best-guess-banner role="alert">
          <span class="best-guess-banner-text">Best Guess — verify card number or retake</span>
          <button class="btn btn-ghost btn-sm" type="button" data-qaction="retake-scan" data-qid="${esc(q.qid)}">Retake</button>
        </div>`
      : '';

  const serialStr = formatSerial(card.localId, card.setOfficial);
  const ocrSerial = q.ocr?.normalizedSerial || q.lastScanResult?.numberReader?.freeRead?.text || '';
  const serialVerified = Boolean(ocrSerial && card.localId);
  const serialChipHtml = serialVerified
    ? `<span class="key-fact-chip is-verified" data-q="serial-chip" title="OCR serial matched (${esc(ocrSerial)})">✓ Serial ${esc(serialStr || card.id)}</span>`
    : `<span class="key-fact-chip" data-q="serial-chip">Serial ${esc(serialStr || card.id)}</span>`;

  const cur = getActiveCurrency();
  const heroEyebrow = bestPrice.guarded
    ? 'BEST EST. PRICE (OUTLIER FILTERED)'
    : bestPrice.hpDragGuarded
      ? 'BEST EST. PRICE (NM COMP EST.)'
      : 'EST. BEST PRICE';
  const heroPriceText = q.pricingLoading
    ? '…'
    : bestPrice.hasPrice
      ? formatActiveMoney(bestPrice.bestTotalUsd)
      : val.hasPrice
        ? formatActiveMoney(val.totalCondAdj)
        : '—';
  const heroPriceCaption = `Ungraded Market · ${condDef.label}${q.qty > 1 ? ` (×${q.qty})` : ''}${bestPrice.hasPrice ? ` · ${bestPrice.rationale}` : ''}`;
  const bestRangeText = q.pricingLoading ? '…' : formatDisplayRange(bestPrice);
  const finishCleanLabel = formatFinishLabel(selectedFinish);
  const linksVariantLabel = `Check ${finishCleanLabel} on`;

  const confirmBarHtml = q.matchConfirmed
    ? `<span class="confirm-verified">✓ Right card confirmed</span>
       <button type="button" class="btn btn-ghost btn-sm" data-qaction="change-card" data-qid="${esc(q.qid)}">Change</button>`
    : `<span class="confirm-prompt">Is this the right card?</span>
       <div class="confirm-actions">
         <button type="button" class="btn btn-secondary btn-sm" data-qaction="confirm-match" data-qid="${esc(q.qid)}">✓ Yes</button>
         <button type="button" class="btn btn-ghost btn-sm" data-qaction="change-card" data-qid="${esc(q.qid)}">Change Card</button>
       </div>`;

  const altPillsHtml =
    q.candidates.length > 1
      ? `<div class="alt-matches-section">
          <span class="field-label">Top Matches</span>
          <div class="alt-card-grid">
            ${q.candidates
              .slice(0, 4)
              .map(
                (cand, idx) => `
                <button class="alt-card-btn ${idx === q.selectedIdx ? 'is-selected' : ''}" type="button" data-qaction="select-alt" data-qid="${esc(q.qid)}" data-alt-idx="${idx}" aria-pressed="${idx === q.selectedIdx ? 'true' : 'false'}">
                  <img class="alt-card-thumb" src="${esc(cardImageUrl(cand.imageBase, 'low'))}" alt="" onerror="this.src='assets/icon.svg?v=3'" loading="lazy" />
                  <span class="alt-card-meta">
                    <strong>${esc(cand.name)}</strong>
                    <span>${esc(formatSerial(cand.localId, cand.setOfficial))} · ${Math.round((cand.score ?? 1) * 100)}%</span>
                  </span>
                </button>
              `
              )
              .join('')}
          </div>
        </div>`
      : '';

  const lookAlikeHtml = q.lookAlikeWarning
    ? `<div class="lookalike-banner" role="alert">
        <span>⚠️</span>
        <div>
          <strong>Look-Alike Print:</strong> ${esc(q.lookAlikeReason || 'Check bottom card number and set symbol.')}
        </div>
      </div>`
    : '';

  const blurHtml = renderBlurWarningHtml(q);
  const canRefine = Boolean(q.lastScanResult && typeof state.scannerMod?.refineCardMatch === 'function');
  const refineOptions = canRefine ? getRefineFinishOptions(q) : [];
  const refineOptionsKey = refineOptions.map((o) => `${o.value}=${o.label}`).join('|');
  const serialVal = String(q.refineSerial || '');
  const finishVal = String(q.refineFinish || 'any');
  const canResetRefine = Boolean(q.refinedActive || serialVal.trim() || finishVal !== 'any');
  const refineSummary = q.refinedActive ? formatRefineSummary(serialVal, finishVal) : '';

  return {
    card,
    matchSrc: cardImageUrl(card.imageBase, 'low'),
    serialText: formatSerial(card.localId, card.setOfficial),
    setLabel: card.setName || card.setId || '',
    engineTag,
    finishes,
    selectedFinish,
    isSingleFinish,
    finishOptions,
    finishLabelsKey,
    finishesKey,
    condDef,
    condLabel: `${condDef.code} (${condPct}%)`,
    val,
    links,
    linksSig: `${links.tcgplayer}|${links.ebaySold}|${links.priceCharting}`,
    priceSourceLine,
    badgesHtml,
    altPillsHtml,
    lookAlikeHtml,
    blurHtml,
    canRefine,
    refineOptions,
    refineOptionsKey,
    serialVal,
    finishVal,
    canResetRefine,
    refineSummary,
    foilBadge: formatFoilBadge(q.foil),
    serialChipHtml,
    verdictStatus,
    bestGuessBannerHtml,
    heroEyebrow,
    heroPriceText,
    heroPriceCaption,
    bestRangeText,
    linksVariantLabel,
    confirmBarHtml,
    matchConfirmed: Boolean(q.matchConfirmed),
    changingCard: Boolean(q.changingCard),
    wfMarket: q.pricingLoading ? '…' : val.hasPrice ? formatActiveMoney(val.totalMarket) : '—',
    wfCond: q.pricingLoading ? '…' : val.hasPrice ? formatActiveMoney(val.totalCondAdj) : '—',
    wfCash: q.pricingLoading ? '…' : val.hasPrice ? formatActiveMoney(val.totalCash) : '—',
    wfCredit: q.pricingLoading ? '…' : val.hasPrice ? formatActiveMoney(val.totalCredit) : '—',
    currencyCode: cur,
    bestPrice,
    gemini: getGeminiButtonState(q),
  };
}

function buildNotCardViewData(q) {
  const isCardBack = Boolean(q.cardVerdict?.isCardBack);
  const title = isCardBack ? 'Card Back Detected' : 'Not a Pokémon Card';
  const reason =
    q.cardVerdict?.reason ||
    'No Pokémon card detected — center the full front of a card inside the frame.';
  const topCand = q.candidates?.[0] || null;
  const drawerHtml = topCand
    ? `<details class="not-card-guess-drawer">
        <summary>Show closest visual guess anyway</summary>
        <div class="not-card-guess-body">
          <img class="not-card-guess-thumb" src="${esc(cardImageUrl(topCand.imageBase, 'low'))}" alt="${esc(topCand.name)}" onerror="this.src='assets/icon.svg?v=3'" loading="lazy" />
          <div class="not-card-guess-meta">
            <strong>${esc(topCand.name)}</strong>
            <span>${esc(formatSerial(topCand.localId, topCand.setOfficial) || topCand.id)}</span>
          </div>
          <button class="btn btn-ghost btn-sm" type="button" data-qaction="use-not-card-guess" data-qid="${esc(q.qid)}">Inspect Guess</button>
        </div>
      </details>`
    : '';
  return { title, reason, topCand, drawerHtml, gemini: getGeminiButtonState(q) };
}

function createQueueCardEntry(q, kind) {
  const tpl = document.createElement('template');

  if (kind === 'not_card') {
    const nc = buildNotCardViewData(q);
    tpl.innerHTML = `
      <article class="review-card is-not-card" data-qid="${esc(q.qid)}" data-card-kind="not_card">
        <div class="not-card-top">
          <div class="not-card-thumb">
            <img src="${esc(q.previewDataUrl || 'assets/icon.svg?v=3')}" alt="Scanned photo" onerror="this.src='assets/icon.svg?v=3'" />
          </div>
          <div class="not-card-meta">
            <div class="review-header-row">
              <h3 class="not-card-title" data-q="not-card-title">${esc(nc.title)}</h3>
              <button class="btn btn-ghost btn-sm" type="button" data-qaction="dismiss" data-qid="${esc(q.qid)}" title="Dismiss" aria-label="Dismiss scan">✕</button>
            </div>
            <p class="not-card-reason" data-q="not-card-reason">${esc(nc.reason)}</p>
            <div class="not-card-actions">
              <button class="btn btn-primary btn-sm" type="button" data-qaction="retake-scan" data-qid="${esc(q.qid)}">Retake Scan</button>
              <button class="btn btn-secondary btn-sm" type="button" data-qaction="override" data-qid="${esc(q.qid)}">Pick Manually</button>
              ${renderGeminiButtonHtml(q)}
            </div>
          </div>
        </div>
        <div data-qslot="not-card-drawer">${nc.drawerHtml}</div>
      </article>
    `;
    const el = tpl.content.firstElementChild;
    const drawerSlot = el.querySelector('[data-qslot="not-card-drawer"]');
    if (drawerSlot) drawerSlot.hidden = !nc.drawerHtml;
    return {
      el,
      kind,
      sigs: { drawerHtml: nc.drawerHtml },
      refs: {
        titleEl: el.querySelector('[data-q="not-card-title"]'),
        reasonEl: el.querySelector('[data-q="not-card-reason"]'),
        drawerSlot,
        geminiBtn: el.querySelector('[data-qaction="gemini-rescue"]'),
      },
    };
  }

  if (kind === 'pending') {
    const unavailable = isVisionModelUnavailable();
    const pct = getModelProgressPct();
    const statusText = q.identifying
      ? 'Identifying card…'
      : unavailable
        ? 'Model unavailable offline. Use Fast Offline Match or pick manually.'
        : `Waiting for scanner model (${pct}%)…`;
    const blurHtml = renderBlurWarningHtml(q);
    const pendingBadgeHtml = unavailable
      ? `<button class="btn btn-secondary btn-sm" type="button" data-qaction="run-fast-offline" data-qid="${esc(q.qid)}" ${q.identifying ? 'disabled' : ''}>Fast Offline Match</button>`
      : `<span class="badge badge-amber">Queued · Waiting for Model</span>`;
    tpl.innerHTML = `
      <article class="review-card" data-qid="${esc(q.qid)}" data-pending-model="true" data-card-kind="pending">
        <div class="review-card-top">
          <div class="thumb-box">
            <img src="${esc(q.previewDataUrl)}" alt="Captured card crop" />
            <span class="thumb-tag">Queued</span>
          </div>
          <div class="review-meta">
            <div class="review-header-row">
              <h3 class="review-card-name" data-pending-model-msg>${esc(statusText)}</h3>
              <button class="btn btn-ghost btn-sm" type="button" data-qaction="dismiss" data-qid="${esc(q.qid)}" title="Dismiss" aria-label="Dismiss queued card">✕</button>
            </div>
            <p class="review-card-set">Queued — identifies automatically once the vision model loads.</p>
            <div class="review-badges">
              <span data-qslot="pending-mode">${pendingBadgeHtml}</span>
              ${renderGeminiButtonHtml(q)}
              <button class="btn btn-ghost btn-sm" type="button" data-qaction="override" data-qid="${esc(q.qid)}">Manual Search</button>
            </div>
          </div>
        </div>
        <div data-qslot="blur">${blurHtml}</div>
      </article>
    `;
    const el = tpl.content.firstElementChild;
    return {
      el,
      kind,
      sigs: { unavailable, blurHtml },
      refs: {
        statusEl: el.querySelector('[data-pending-model-msg]'),
        modeSlot: el.querySelector('[data-qslot="pending-mode"]'),
        geminiBtn: el.querySelector('[data-qaction="gemini-rescue"]'),
        blurSlot: el.querySelector('[data-qslot="blur"]'),
      },
    };
  }

  if (kind === 'unmatched') {
    const blurHtml = renderBlurWarningHtml(q);
    tpl.innerHTML = `
      <article class="review-card" data-qid="${esc(q.qid)}" data-card-kind="unmatched">
        <div class="review-card-top">
          <div class="thumb-box">
            <img src="${esc(q.previewDataUrl)}" alt="Captured card crop" />
            <span class="thumb-tag">Crop</span>
          </div>
          <div class="review-meta">
            <div class="review-header-row">
              <h3 class="review-card-name">No Match</h3>
              <button class="btn btn-ghost btn-sm" type="button" data-qaction="dismiss" data-qid="${esc(q.qid)}" title="Dismiss" aria-label="Dismiss unmatched card">✕</button>
            </div>
            <p class="review-card-set">Card unreadable or index unavailable. Pick manually or use Gemini Rescue.</p>
            <div class="review-badges">
              <button class="btn btn-primary btn-sm" type="button" data-qaction="override" data-qid="${esc(q.qid)}">Pick Card</button>
              ${renderGeminiButtonHtml(q)}
            </div>
          </div>
        </div>
        <div data-qslot="blur">${blurHtml}</div>
      </article>
    `;
    const el = tpl.content.firstElementChild;
    return {
      el,
      kind,
      sigs: { blurHtml },
      refs: {
        geminiBtn: el.querySelector('[data-qaction="gemini-rescue"]'),
        blurSlot: el.querySelector('[data-qslot="blur"]'),
      },
    };
  }

  // kind === 'matched'
  const d = buildMatchedCardViewData(q);
  const refineHtml = d.canRefine ? renderRefineMatchHtml(q, d.refineOptions) : '';
  tpl.innerHTML = `
    <article class="review-card review-card-v12${d.verdictStatus === 'best_guess' ? ' is-best-guess' : ''}" data-qid="${esc(q.qid)}" data-card-kind="matched">
      <div class="review-hero-row">
        <div class="review-hero-media">
          <button type="button" class="thumb-box is-card-3d" data-qaction="inspect-3d" data-qid="${esc(q.qid)}" aria-label="Inspect ${esc(d.card.name)} in 3D">
            <img data-q="match-thumb" src="${esc(d.matchSrc)}" alt="${esc(d.card.name)}" onerror="this.src='assets/icon.svg?v=3'" />
            <span class="thumb-tag is-3d-tag">3D</span>
          </button>
          <button type="button" class="thumb-box is-user-photo" data-qaction="inspect-photo" data-qid="${esc(q.qid)}" aria-label="Zoom your scanned photo">
            <img data-q="scan-thumb" src="${esc(q.previewDataUrl)}" alt="Your scanned card photo" />
            <span class="thumb-tag">Photo</span>
          </button>
        </div>

        <div class="review-hero-info">
          <div class="review-header-row">
            <div>
              <h3 class="review-card-name"><span data-q="name">${esc(d.card.name)}</span></h3>
              <div class="review-card-set"><span data-q="set">${esc(d.setLabel)}</span> · <code data-q="card-id">${esc(d.card.id)}</code><span class="muted-note" data-q="engine-tag">${esc(d.engineTag)}</span></div>
            </div>
            <button class="btn btn-ghost btn-sm" type="button" data-qaction="dismiss" data-qid="${esc(q.qid)}" title="Dismiss" aria-label="Dismiss ${esc(d.card.name)}">✕</button>
          </div>

          <div class="review-key-facts">
            <div data-qslot="serial-chip">${d.serialChipHtml}</div>
            <div class="field-group is-inline-finish">
              <div class="field-label-row">
                <label class="field-label" for="finish-${esc(q.qid)}">Holo / Finish</label>
                <span class="${esc(d.foilBadge?.cls || 'foil-badge')}" data-q="foil-pill"${d.foilBadge ? ` title="${esc(d.foilBadge.title)}"` : ' hidden'}>${esc(d.foilBadge?.label || '')}</span>
              </div>
              <select id="finish-${esc(q.qid)}" class="select-input${d.isSingleFinish ? ' is-single-finish' : ''}" data-qaction="change-finish" data-qid="${esc(q.qid)}">
                ${d.finishOptions
                  .map(
                    (opt) => `<option value="${esc(opt.value)}" ${opt.value === d.selectedFinish ? 'selected' : ''}>${esc(opt.label)}</option>`
                  )
                  .join('')}
              </select>
            </div>
          </div>
        </div>
      </div>

      <div data-qslot="best-guess">${d.bestGuessBannerHtml}</div>

      <div class="review-hero-price">
        <div class="hero-price-eyebrow-row">
          <span class="hero-price-eyebrow" data-q="hero-eyebrow">${esc(d.heroEyebrow)}</span>
          <div class="review-badges" data-qslot="badges">${d.badgesHtml}</div>
        </div>
        <strong class="hero-price-val" data-q="hero-price">${esc(d.heroPriceText)}</strong>
        <span class="hero-price-caption" data-q="hero-price-caption">${esc(d.heroPriceCaption)}</span>
        <div class="hero-price-grid">
          <div class="hero-price-cell">
            <span>Fair Range</span>
            <strong data-q="best-range">${esc(d.bestRangeText)}</strong>
          </div>
          <div class="hero-price-cell">
            <span>Shop Cash</span>
            <strong class="emerald" data-wf="cash">${esc(d.wfCash)}</strong>
          </div>
          <div class="hero-price-cell">
            <span>Store Credit</span>
            <strong data-wf="credit">${esc(d.wfCredit)}</strong>
          </div>
        </div>
      </div>

      <div class="review-confirm-bar${d.matchConfirmed ? ' is-confirmed' : ''}" data-q="confirm-bar">${d.confirmBarHtml}</div>

      <button class="btn btn-primary review-add-cta" type="button" data-qaction="add-to-portfolio" data-qid="${esc(q.qid)}" ${committingQids.has(q.qid) || committingAll ? 'disabled' : ''}>
        + Add to Portfolio
      </button>

      <div data-qslot="blur">${d.blurHtml}</div>
      <div data-qslot="lookalike">${d.lookAlikeHtml}</div>

      <div class="review-below-fold">
        <div data-qslot="alts">${d.altPillsHtml}</div>

        <div class="review-links-section">
          <span class="field-label" data-q="links-variant-label">${esc(d.linksVariantLabel)}</span>
          <div class="review-links-grid">
            <a class="deep-link" data-link="tcgplayer" href="${esc(d.links.tcgplayer)}" target="_blank" rel="noopener noreferrer">TCGplayer ↗</a>
            <a class="deep-link" data-link="ebay" href="${esc(d.links.ebaySold)}" target="_blank" rel="noopener noreferrer">eBay Sold ↗</a>
            <a class="deep-link" data-link="pc" href="${esc(d.links.priceCharting)}" target="_blank" rel="noopener noreferrer">PriceCharting ↗</a>
          </div>
        </div>

        <div class="review-tools-footer">
          <div class="review-controls-grid is-compact-tools">
            <div class="field-group">
              <span class="field-label">Condition</span>
              <button class="cond-btn" type="button" data-qaction="compare-cond" data-qid="${esc(q.qid)}" title="Compare condition" aria-label="Compare condition, currently ${esc(d.condDef.label)}">
                <span class="cond-btn-inner">
                  <span class="cond-dot" data-q="cond-dot" style="background:${esc(d.condDef.color)}"></span>
                  <span data-q="cond-label">${esc(d.condLabel)}</span>
                </span>
                <span class="cond-btn-cue">Lab ▸</span>
              </button>
            </div>

            <div class="field-group">
              <span class="field-label">Qty</span>
              <div class="qty-stepper">
                <button type="button" data-qaction="qty-dec" data-qid="${esc(q.qid)}" aria-label="Decrease quantity">−</button>
                <span data-q="qty">${q.qty}</span>
                <button type="button" data-qaction="qty-inc" data-qid="${esc(q.qid)}" aria-label="Increase quantity">+</button>
              </div>
            </div>
          </div>

          <div class="price-waterfall is-quiet-payouts">
            <div class="wf-cell">
              <span class="wf-label" data-wf-label="market">Market (${esc(d.currencyCode)})</span>
              <strong class="wf-val" data-wf="market">${esc(d.wfMarket)}</strong>
            </div>
            <div class="wf-cell">
              <span class="wf-label" data-wf-label="cond">Cond-Adj (${esc(d.currencyCode)})</span>
              <strong class="wf-val" data-wf="cond">${esc(d.wfCond)}</strong>
            </div>
          </div>

          <div class="muted-note price-source-strip" data-price-source-strip>
            ${esc(d.priceSourceLine)}
          </div>

          <div data-qslot="refine" class="${d.changingCard ? 'is-changing-focus' : ''}">${refineHtml}</div>

          <div class="review-secondary-actions">
            <button class="btn btn-secondary btn-sm" type="button" data-qaction="open-sheet" data-qid="${esc(q.qid)}">Details</button>
            ${renderGeminiButtonHtml(q)}
            <button class="btn btn-ghost btn-sm" type="button" data-qaction="override" data-qid="${esc(q.qid)}">Search All Cards</button>
          </div>
        </div>
      </div>
    </article>
  `;

  const el = tpl.content.firstElementChild;
  const bestGuessSlot = el.querySelector('[data-qslot="best-guess"]');
  const refineSlot = el.querySelector('[data-qslot="refine"]');
  const blurSlot = el.querySelector('[data-qslot="blur"]');
  const lookAlikeSlot = el.querySelector('[data-qslot="lookalike"]');
  const altsSlot = el.querySelector('[data-qslot="alts"]');
  if (bestGuessSlot) bestGuessSlot.hidden = !d.bestGuessBannerHtml;
  if (blurSlot) blurSlot.hidden = !d.blurHtml;
  if (lookAlikeSlot) lookAlikeSlot.hidden = !d.lookAlikeHtml;
  if (altsSlot) altsSlot.hidden = !d.altPillsHtml;
  if (refineSlot) refineSlot.hidden = !d.canRefine;

  return {
    el,
    kind,
    sigs: {
      cardId: d.card.id,
      matchSrc: d.matchSrc,
      badgesHtml: d.badgesHtml,
      bestGuessBannerHtml: d.bestGuessBannerHtml,
      serialChipHtml: d.serialChipHtml,
      confirmBarHtml: d.confirmBarHtml,
      blurHtml: d.blurHtml,
      lookAlikeHtml: d.lookAlikeHtml,
      altPillsHtml: d.altPillsHtml,
      canRefine: d.canRefine,
      refineOptionsKey: d.refineOptionsKey,
      refineSummary: d.refineSummary,
      finishesKey: d.finishesKey,
      condColor: d.condDef.color,
      linksSig: d.linksSig,
    },
    refs: {
      matchThumb: el.querySelector('[data-q="match-thumb"]'),
      nameEl: el.querySelector('[data-q="name"]'),
      serialChipSlot: el.querySelector('[data-qslot="serial-chip"]'),
      setEl: el.querySelector('[data-q="set"]'),
      cardIdEl: el.querySelector('[data-q="card-id"]'),
      engineTagEl: el.querySelector('[data-q="engine-tag"]'),
      bestGuessSlot,
      heroEyebrowEl: el.querySelector('[data-q="hero-eyebrow"]'),
      heroPriceEl: el.querySelector('[data-q="hero-price"]'),
      heroPriceCaptionEl: el.querySelector('[data-q="hero-price-caption"]'),
      bestRangeEl: el.querySelector('[data-q="best-range"]'),
      confirmBarEl: el.querySelector('[data-q="confirm-bar"]'),
      linksVariantLabelEl: el.querySelector('[data-q="links-variant-label"]'),
      badgesSlot: el.querySelector('[data-qslot="badges"]'),
      blurSlot,
      lookAlikeSlot,
      altsSlot,
      refineSlot,
      refineStatusSlot: refineSlot?.querySelector('[data-qslot="refine-status"]') || null,
      refineSerialInput: refineSlot?.querySelector('[data-qaction="refine-serial"]') || null,
      refineFinishSelect: refineSlot?.querySelector('[data-qaction="refine-finish"]') || null,
      refineClearBtn: refineSlot?.querySelector('[data-qaction="refine-clear"]') || null,
      finishSelect: el.querySelector('[data-qaction="change-finish"]'),
      foilPillEl: el.querySelector('[data-q="foil-pill"]'),
      dismissBtn: el.querySelector('[data-qaction="dismiss"]'),
      condBtn: el.querySelector('[data-qaction="compare-cond"]'),
      addBtn: el.querySelector('[data-qaction="add-to-portfolio"]'),
      condDot: el.querySelector('[data-q="cond-dot"]'),
      condLabelEl: el.querySelector('[data-q="cond-label"]'),
      qtyEl: el.querySelector('[data-q="qty"]'),
      wfMarket: el.querySelector('[data-wf="market"]'),
      wfCond: el.querySelector('[data-wf="cond"]'),
      wfMarketLabel: el.querySelector('[data-wf-label="market"]'),
      wfCondLabel: el.querySelector('[data-wf-label="cond"]'),
      wfCash: el.querySelector('[data-wf="cash"]'),
      wfCredit: el.querySelector('[data-wf="credit"]'),
      priceStripEl: el.querySelector('[data-price-source-strip]'),
      linkTcg: el.querySelector('[data-link="tcgplayer"]'),
      linkEbay: el.querySelector('[data-link="ebay"]'),
      linkPc: el.querySelector('[data-link="pc"]'),
      geminiBtn: el.querySelector('[data-qaction="gemini-rescue"]'),
    },
  };
}

function patchQueueCardEntry(entry, q) {
  const { refs, sigs } = entry;

  if (entry.kind === 'not_card') {
    const nc = buildNotCardViewData(q);
    setTextIfChanged(refs.titleEl, nc.title);
    setTextIfChanged(refs.reasonEl, nc.reason);
    if (nc.drawerHtml !== sigs.drawerHtml && refs.drawerSlot) {
      sigs.drawerHtml = nc.drawerHtml;
      refs.drawerSlot.innerHTML = nc.drawerHtml;
      refs.drawerSlot.hidden = !nc.drawerHtml;
    }
    if (refs.geminiBtn) {
      refs.geminiBtn.disabled = nc.gemini.disabled;
      if (refs.geminiBtn.title !== nc.gemini.title) refs.geminiBtn.title = nc.gemini.title;
      setTextIfChanged(refs.geminiBtn, nc.gemini.label);
    }
    return;
  }

  if (entry.kind === 'pending') {
    const unavailable = isVisionModelUnavailable();
    const pct = getModelProgressPct();
    const statusText = q.identifying
      ? 'Identifying card…'
      : unavailable
        ? 'Model unavailable offline. Use Fast Offline Match or pick manually.'
        : `Waiting for scanner model (${pct}%)…`;
    setTextIfChanged(refs.statusEl, statusText);
    if (unavailable !== sigs.unavailable) {
      sigs.unavailable = unavailable;
      if (refs.modeSlot) {
        refs.modeSlot.innerHTML = unavailable
          ? `<button class="btn btn-secondary btn-sm" type="button" data-qaction="run-fast-offline" data-qid="${esc(q.qid)}" ${q.identifying ? 'disabled' : ''}>Fast Offline Match</button>`
          : `<span class="badge badge-amber">Queued · Waiting for Model</span>`;
      }
    } else if (unavailable && refs.modeSlot) {
      const fastBtn = refs.modeSlot.querySelector('[data-qaction="run-fast-offline"]');
      if (fastBtn) fastBtn.disabled = Boolean(q.identifying);
    }
    const g = getGeminiButtonState(q);
    if (refs.geminiBtn) {
      refs.geminiBtn.disabled = g.disabled;
      if (refs.geminiBtn.title !== g.title) refs.geminiBtn.title = g.title;
      setTextIfChanged(refs.geminiBtn, g.label);
    }
    const blurHtml = renderBlurWarningHtml(q);
    if (blurHtml !== sigs.blurHtml && refs.blurSlot) {
      sigs.blurHtml = blurHtml;
      refs.blurSlot.innerHTML = blurHtml;
    }
    return;
  }

  if (entry.kind === 'unmatched') {
    const g = getGeminiButtonState(q);
    if (refs.geminiBtn) {
      refs.geminiBtn.disabled = g.disabled;
      if (refs.geminiBtn.title !== g.title) refs.geminiBtn.title = g.title;
      setTextIfChanged(refs.geminiBtn, g.label);
    }
    const blurHtml = renderBlurWarningHtml(q);
    if (blurHtml !== sigs.blurHtml && refs.blurSlot) {
      sigs.blurHtml = blurHtml;
      refs.blurSlot.innerHTML = blurHtml;
    }
    return;
  }

  // kind === 'matched' — patch everything in-place without touching thumbnails or focused inputs
  const d = buildMatchedCardViewData(q);

  if (d.matchSrc !== sigs.matchSrc && refs.matchThumb) {
    sigs.matchSrc = d.matchSrc;
    refs.matchThumb.src = d.matchSrc;
    refs.matchThumb.alt = d.card.name;
  }
  if (d.card.id !== sigs.cardId) {
    sigs.cardId = d.card.id;
    setTextIfChanged(refs.nameEl, d.card.name);
    setTextIfChanged(refs.setEl, d.setLabel);
    setTextIfChanged(refs.cardIdEl, d.card.id);
    if (refs.dismissBtn) refs.dismissBtn.setAttribute('aria-label', `Dismiss ${d.card.name}`);
  }
  entry.el.classList.toggle('is-best-guess', d.verdictStatus === 'best_guess');
  setTextIfChanged(refs.engineTagEl, d.engineTag);
  if (d.serialChipHtml !== sigs.serialChipHtml && refs.serialChipSlot) {
    sigs.serialChipHtml = d.serialChipHtml;
    refs.serialChipSlot.innerHTML = d.serialChipHtml;
  }
  if (d.bestGuessBannerHtml !== sigs.bestGuessBannerHtml && refs.bestGuessSlot) {
    sigs.bestGuessBannerHtml = d.bestGuessBannerHtml;
    refs.bestGuessSlot.innerHTML = d.bestGuessBannerHtml;
    refs.bestGuessSlot.hidden = !d.bestGuessBannerHtml;
  }
  setTextIfChanged(refs.heroEyebrowEl, d.heroEyebrow);
  setTextIfChanged(refs.heroPriceEl, d.heroPriceText);
  setTextIfChanged(refs.heroPriceCaptionEl, d.heroPriceCaption);
  setTextIfChanged(refs.bestRangeEl, d.bestRangeText);
  setTextIfChanged(refs.linksVariantLabelEl, d.linksVariantLabel);
  if (d.confirmBarHtml !== sigs.confirmBarHtml && refs.confirmBarEl) {
    sigs.confirmBarHtml = d.confirmBarHtml;
    refs.confirmBarEl.innerHTML = d.confirmBarHtml;
    refs.confirmBarEl.classList.toggle('is-confirmed', d.matchConfirmed);
  }
  if (refs.refineSlot) {
    refs.refineSlot.classList.toggle('is-changing-focus', d.changingCard);
    const rBar = refs.refineSlot.querySelector('[data-refine-bar]');
    if (rBar) rBar.classList.toggle('is-changing-focus', d.changingCard);
  }
  if (d.badgesHtml !== sigs.badgesHtml && refs.badgesSlot) {
    sigs.badgesHtml = d.badgesHtml;
    refs.badgesSlot.innerHTML = d.badgesHtml;
  }
  if (d.blurHtml !== sigs.blurHtml && refs.blurSlot) {
    sigs.blurHtml = d.blurHtml;
    refs.blurSlot.innerHTML = d.blurHtml;
    refs.blurSlot.hidden = !d.blurHtml;
  }
  if (d.lookAlikeHtml !== sigs.lookAlikeHtml && refs.lookAlikeSlot) {
    sigs.lookAlikeHtml = d.lookAlikeHtml;
    refs.lookAlikeSlot.innerHTML = d.lookAlikeHtml;
    refs.lookAlikeSlot.hidden = !d.lookAlikeHtml;
  }
  if (d.altPillsHtml !== sigs.altPillsHtml && refs.altsSlot) {
    sigs.altPillsHtml = d.altPillsHtml;
    refs.altsSlot.innerHTML = d.altPillsHtml;
    refs.altsSlot.hidden = !d.altPillsHtml;
  }

  // Refine bar: mount once, then patch status/options/value/disabled cleanly in-place (preserving input focus!)
  if (d.canRefine !== sigs.canRefine && refs.refineSlot) {
    sigs.canRefine = d.canRefine;
    sigs.refineOptionsKey = d.refineOptionsKey;
    sigs.refineSummary = d.refineSummary;
    refs.refineSlot.innerHTML = d.canRefine ? renderRefineMatchHtml(q, d.refineOptions) : '';
    refs.refineSlot.hidden = !d.canRefine;
    refs.refineStatusSlot = refs.refineSlot.querySelector('[data-qslot="refine-status"]');
    refs.refineSerialInput = refs.refineSlot.querySelector('[data-qaction="refine-serial"]');
    refs.refineFinishSelect = refs.refineSlot.querySelector('[data-qaction="refine-finish"]');
    refs.refineClearBtn = refs.refineSlot.querySelector('[data-qaction="refine-clear"]');
  } else if (d.canRefine) {
    if (d.refineSummary !== sigs.refineSummary && refs.refineStatusSlot) {
      sigs.refineSummary = d.refineSummary;
      refs.refineStatusSlot.innerHTML = d.refineSummary
        ? `<span class="badge badge-emerald" data-refine-status>Refined by: ${esc(d.refineSummary)}</span>`
        : '';
    }
    if (
      refs.refineSerialInput &&
      document.activeElement !== refs.refineSerialInput &&
      refs.refineSerialInput.value !== d.serialVal
    ) {
      refs.refineSerialInput.value = d.serialVal;
    }
    if (refs.refineFinishSelect) {
      if (d.refineOptionsKey !== sigs.refineOptionsKey) {
        sigs.refineOptionsKey = d.refineOptionsKey;
        refs.refineFinishSelect.innerHTML = d.refineOptions
          .map((opt) => `<option value="${esc(opt.value)}">${esc(opt.label)}</option>`)
          .join('');
      }
      if (refs.refineFinishSelect.value !== d.finishVal) {
        refs.refineFinishSelect.value = d.finishVal;
      }
    }
    if (refs.refineClearBtn) {
      refs.refineClearBtn.disabled = !d.canResetRefine;
    }
  }

  // Auto-foil badge
  if (refs.foilPillEl) {
    if (d.foilBadge) {
      refs.foilPillEl.hidden = false;
      refs.foilPillEl.className = d.foilBadge.cls;
      refs.foilPillEl.title = d.foilBadge.title;
      setTextIfChanged(refs.foilPillEl, d.foilBadge.label);
    } else {
      refs.foilPillEl.hidden = true;
      setTextIfChanged(refs.foilPillEl, '');
    }
  }

  // Finish select
  if (refs.finishSelect) {
    refs.finishSelect.classList.toggle('is-single-finish', d.isSingleFinish);
    if (d.finishesKey !== sigs.finishesKey) {
      sigs.finishesKey = d.finishesKey;
      refs.finishSelect.innerHTML = d.finishOptions
        .map((opt) => `<option value="${esc(opt.value)}">${esc(opt.label)}</option>`)
        .join('');
    }
    if (refs.finishSelect.value !== d.selectedFinish) {
      refs.finishSelect.value = d.selectedFinish;
    }
  }

  // Condition & Qty
  if (d.condDef.color !== sigs.condColor && refs.condDot) {
    sigs.condColor = d.condDef.color;
    refs.condDot.style.background = d.condDef.color;
  }
  if (refs.condBtn) {
    const condAria = `Compare condition, currently ${d.condDef.label}`;
    if (refs.condBtn.getAttribute('aria-label') !== condAria) {
      refs.condBtn.setAttribute('aria-label', condAria);
    }
  }
  if (refs.addBtn) {
    refs.addBtn.disabled = committingQids.has(q.qid) || committingAll;
  }
  setTextIfChanged(refs.condLabelEl, d.condLabel);
  setTextIfChanged(refs.qtyEl, String(q.qty));

  // Price waterfall & strip
  setTextIfChanged(refs.wfMarketLabel, `Market (${d.currencyCode})`);
  setTextIfChanged(refs.wfCondLabel, `Cond-Adj (${d.currencyCode})`);
  setTextIfChanged(refs.wfMarket, d.wfMarket);
  setTextIfChanged(refs.wfCond, d.wfCond);
  setTextIfChanged(refs.wfCash, d.wfCash);
  setTextIfChanged(refs.wfCredit, d.wfCredit);
  setTextIfChanged(refs.priceStripEl, d.priceSourceLine);

  // Deep links & Gemini button
  if (d.linksSig !== sigs.linksSig) {
    sigs.linksSig = d.linksSig;
    if (refs.linkTcg) refs.linkTcg.href = d.links.tcgplayer;
    if (refs.linkEbay) refs.linkEbay.href = d.links.ebaySold;
    if (refs.linkPc) refs.linkPc.href = d.links.priceCharting;
  }
  if (refs.geminiBtn) {
    refs.geminiBtn.disabled = d.gemini.disabled;
    if (refs.geminiBtn.title !== d.gemini.title) refs.geminiBtn.title = d.gemini.title;
    setTextIfChanged(refs.geminiBtn, d.gemini.label);
  }
}

async function commitQueueItemToPortfolio(qid, { skipReload = false, silent = false } = {}) {
  if (committingQids.has(qid)) return false;
  const q = state.scanQueue.find((item) => item.qid === qid);
  if (!q) return false;
  const card = q.candidates[q.selectedIdx];
  if (!card) return false;

  committingQids.add(qid);
  const cachedAddBtn = queueCardCache.get(qid)?.refs?.addBtn;
  if (cachedAddBtn) cachedAddBtn.disabled = true;

  try {
    const availFinishes = getCardFinishes(q);
    const chosenFinish = availFinishes.includes(q.finish) ? q.finish : availFinishes[0];
    const savedRecord = await addOrMergePortfolioItem({
      cardId: card.id,
      name: card.name,
      localId: card.localId,
      setId: card.setId,
      setName: card.setName,
      setOfficial: card.setOfficial ?? null,
      imageBase: card.imageBase || '',
      finishMask: card.finishMask ?? 0,
      finish: chosenFinish,
      availableFinishes: availFinishes.length ? availFinishes : [chosenFinish],
      condition: q.condition,
      qty: q.qty,
      pricing: q.pricing,
    });

    // Re-lookup index AFTER async IndexedDB write in case queue shifted concurrently
    const liveIdx = state.scanQueue.findIndex((x) => x.qid === qid);
    if (liveIdx !== -1) {
      const [removed] = state.scanQueue.splice(liveIdx, 1);
      if (removed?.cropCanvas) {
        releaseCropCanvas(removed.cropCanvas);
        removed.cropCanvas = null;
      }
    }
    queueCardCache.delete(qid);
    flushQueueRender();
    if (!skipReload) {
      await reloadPortfolioAndSnapshot();
    }
    if (!silent) {
      const savedUid = savedRecord?.uid || null;
      const prevQty = savedRecord?.qty ? Number(savedRecord.qty) : 0;
      const addedQty = q.qty;
      showToast(
        `Added ${addedQty}× ${card.name} (${q.condition})`,
        'success',
        4500,
        savedUid && prevQty <= addedQty
          ? {
              label: 'Undo',
              onClick: async () => {
                await deletePortfolioItem(savedUid);
                portfolioRowCache.delete(savedUid);
                await reloadPortfolioAndSnapshot();
                showToast(`Undid ${card.name}`);
              },
            }
          : null
      );
    }
    return true;
  } catch (err) {
    console.warn('[portfolio] Failed to commit queued card:', err);
    if (!silent) {
      showToast('Could not add card to portfolio', 'error');
    }
    return false;
  } finally {
    committingQids.delete(qid);
    if (state.scanQueue.some((x) => x.qid === qid)) {
      flushQueueRender();
    }
  }
}

async function commitAllHighConfidence() {
  if (committingAll) return;
  const highIds = state.scanQueue
    .filter((q) => {
      if (committingQids.has(q.qid)) return false;
      const vStatus = q.cardVerdict?.status;
      if (vStatus === 'not_a_card' || vStatus === 'best_guess') return false;
      const top = q.candidates[q.selectedIdx];
      return top && (top.score ?? 1) >= 0.75;
    })
    .map((q) => q.qid);

  if (!highIds.length) return;
  committingAll = true;
  flushQueueRender();

  let added = 0;
  try {
    for (const qid of highIds) {
      const ok = await commitQueueItemToPortfolio(qid, { skipReload: true, silent: true });
      if (ok) added += 1;
    }
    if (added > 0) {
      await reloadPortfolioAndSnapshot();
      showToast(`Added ${added} high-confidence ${added === 1 ? 'card' : 'cards'}`, 'success');
    }
  } catch (err) {
    console.warn('[portfolio] Bulk commit failed:', err);
    showToast('Could not add all high-confidence cards', 'error');
  } finally {
    committingAll = false;
    flushQueueRender();
    syncHeaderAndBadges();
  }
}

// ── Scan-Complete Bottom-Sheet Pop-Up (#scanResultSheet) ───────────────────

function openScanResultSheet(qid) {
  const qItem = state.scanQueue.find((q) => q.qid === qid);
  const sheet = document.getElementById('scanResultSheet');
  if (!qItem || !sheet) return;
  state.reviewSheetQid = qid;
  state.camera?.setReviewHold?.(true);
  if (sheet.hidden) {
    _prevBodyOverflow = document.body.style.overflow;
    sheet.hidden = false;
    document.body.style.overflow = 'hidden';
  }
  renderScanResultSheet();
}

function closeScanResultSheet({ resumeCamera = true } = {}) {
  const sheet = document.getElementById('scanResultSheet');
  const hadSheet = Boolean(state.reviewSheetQid || (sheet && !sheet.hidden));
  state.reviewSheetQid = null;
  if (sheet && !sheet.hidden) {
    sheet.hidden = true;
  }
  if (hadSheet) {
    const searchModal = document.getElementById('searchModal');
    if ((!searchModal || searchModal.hidden) && !document.querySelector('.cl-modal-backdrop')) {
      document.body.style.overflow = _prevBodyOverflow;
    }
    state.camera?.setReviewHold?.(false);
    if (resumeCamera && state.activeTab === 'scan' && state.camera && !state.camera.active) {
      // Leave camera closed if user manually stopped it; setReviewHold(false) resumes active streams.
    }
  }
}

function renderScanResultSheet() {
  const sheet = document.getElementById('scanResultSheet');
  const qid = state.reviewSheetQid;
  if (!sheet || !qid) return;
  const qItem = state.scanQueue.find((q) => q.qid === qid);
  if (!qItem) {
    closeScanResultSheet({ resumeCamera: true });
    return;
  }

  const statusPill = document.getElementById('scanSheetStatusPill');
  const modePill = document.getElementById('scanSheetModePill');
  const thumbBtn = document.getElementById('scanSheetThumbBtn');
  const thumbImg = document.getElementById('scanSheetThumbImg');
  const titleEl = document.getElementById('scanSheetTitle');
  const metaEl = document.getElementById('scanSheetMeta');
  const selectsWrap = document.getElementById('scanSheetSelects');
  const finishSel = document.getElementById('scanSheetFinishSelect');
  const condSel = document.getElementById('scanSheetCondSelect');
  const priceCard = document.getElementById('scanSheetPriceCard');
  const priceEl = document.getElementById('scanSheetPrice');
  const priceBadge = document.getElementById('scanSheetPriceBadge');
  const rationaleEl = document.getElementById('scanSheetRationale');
  const rangeEl = document.getElementById('scanSheetRange');
  const cashEl = document.getElementById('scanSheetCash');
  const creditEl = document.getElementById('scanSheetCredit');
  const primaryBtn = document.getElementById('scanSheetPrimaryBtn');
  const secondaryBtn = document.getElementById('scanSheetSecondaryBtn');
  const fixBtn = document.getElementById('scanSheetFixBtn');
  const retakeBtn = document.getElementById('scanSheetRetakeBtn');

  const activeMode = state.scanMode || 'check';
  setTextIfChanged(modePill, getScanModeLabel(activeMode));

  const isNotCard = qItem.cardVerdict?.status === 'not_a_card' && !qItem.showGuessAnyway;
  if (isNotCard) {
    const isBack = Boolean(qItem.cardVerdict?.isCardBack);
    if (statusPill) {
      statusPill.className = 'scan-sheet-status is-err';
      setTextIfChanged(statusPill, isBack ? '✕ Card Back Detected' : '✕ Not a Pokémon Card');
    }
    if (thumbImg) {
      thumbImg.src = qItem.previewDataUrl || 'assets/icon.svg?v=3';
      thumbImg.alt = isBack ? 'Card back photo' : 'Unrecognized photo';
    }
    if (thumbBtn) thumbBtn.disabled = true;
    setTextIfChanged(titleEl, isBack ? 'Card Back Detected' : 'Not a Pokémon Card');
    setTextIfChanged(
      metaEl,
      qItem.cardVerdict?.reason || 'Flip card to the front side and center inside the frame.'
    );
    if (selectsWrap) selectsWrap.hidden = true;
    if (priceCard) priceCard.classList.add('is-warn');
    setTextIfChanged(priceEl, '—');
    if (priceBadge) priceBadge.hidden = true;
    setTextIfChanged(rationaleEl, 'No card matched — retake or pick manually.');
    setTextIfChanged(rangeEl, '—');
    setTextIfChanged(cashEl, '—');
    setTextIfChanged(creditEl, '—');
    setTextIfChanged(primaryBtn, 'Retake');
    if (primaryBtn) primaryBtn.dataset.sheetAction = 'retake';
    setTextIfChanged(secondaryBtn, 'Fix Match');
    if (secondaryBtn) secondaryBtn.dataset.sheetAction = 'fix';
    if (fixBtn) fixBtn.hidden = true;
    if (retakeBtn) retakeBtn.hidden = true;
    return;
  }

  if (fixBtn) fixBtn.hidden = false;
  if (retakeBtn) retakeBtn.hidden = false;
  if (thumbBtn) thumbBtn.disabled = false;
  if (selectsWrap) selectsWrap.hidden = false;

  const card = qItem.candidates?.[qItem.selectedIdx];
  if (!card) {
    if (statusPill) {
      statusPill.className = 'scan-sheet-status is-warn';
      setTextIfChanged(statusPill, '⚠ No Match');
    }
    if (thumbImg) thumbImg.src = qItem.previewDataUrl || 'assets/icon.svg?v=3';
    setTextIfChanged(titleEl, 'No Match Found');
    setTextIfChanged(metaEl, 'Try retaking or searching the catalog manually.');
    if (selectsWrap) selectsWrap.hidden = true;
    setTextIfChanged(priceEl, '—');
    if (priceBadge) priceBadge.hidden = true;
    setTextIfChanged(rationaleEl, 'Use Fix Match to choose the card.');
    setTextIfChanged(rangeEl, '—');
    setTextIfChanged(cashEl, '—');
    setTextIfChanged(creditEl, '—');
    setTextIfChanged(primaryBtn, 'Retake');
    if (primaryBtn) primaryBtn.dataset.sheetAction = 'retake';
    setTextIfChanged(secondaryBtn, 'Fix Match');
    if (secondaryBtn) secondaryBtn.dataset.sheetAction = 'fix';
    return;
  }

  const d = buildMatchedCardViewData(qItem);
  const isBestGuess = d.verdictStatus === 'best_guess';
  if (statusPill) {
    statusPill.className = `scan-sheet-status ${isBestGuess ? 'is-warn' : 'is-ok'}`;
    setTextIfChanged(statusPill, isBestGuess ? '⚠ Best Guess' : '✓ Scan Complete');
  }
  if (thumbImg) {
    thumbImg.src = cardImageUrl(card.imageBase, 'low');
    thumbImg.alt = card.name;
  }
  setTextIfChanged(titleEl, card.name);
  setTextIfChanged(metaEl, `${d.serialText || card.id} · ${d.setLabel}`);

  if (finishSel) {
    const optsSig = d.finishesKey;
    if (finishSel.dataset.optsSig !== optsSig) {
      finishSel.dataset.optsSig = optsSig;
      finishSel.innerHTML = d.finishOptions
        .map((opt) => `<option value="${esc(opt.value)}">${esc(opt.label)}</option>`)
        .join('');
    }
    if (finishSel.value !== d.selectedFinish) finishSel.value = d.selectedFinish;
  }
  if (condSel) {
    if (!condSel.dataset.ready) {
      condSel.dataset.ready = '1';
      condSel.innerHTML = CONDITIONS.map(
        (c) => `<option value="${esc(c.code)}">${esc(c.code)} · ${esc(c.shortLabel)}</option>`
      ).join('');
    }
    if (condSel.value !== d.condDef.code) condSel.value = d.condDef.code;
  }

  if (priceCard) priceCard.classList.toggle('is-warn', isBestGuess);
  setTextIfChanged(priceEl, d.heroPriceText);
  if (priceBadge) {
    if (d.bestPrice?.hpDragGuarded) {
      priceBadge.hidden = false;
      priceBadge.className = 'badge badge-amber';
      setTextIfChanged(priceBadge, 'NM Comp Est.');
    } else if (d.val?.buyoutWarning) {
      priceBadge.hidden = false;
      priceBadge.className = 'badge badge-danger';
      setTextIfChanged(priceBadge, '⚠ Buyout');
    } else if (d.val?.spreadWarning) {
      priceBadge.hidden = false;
      priceBadge.className = 'badge badge-danger';
      setTextIfChanged(priceBadge, '⚠ Spread');
    } else {
      priceBadge.hidden = true;
    }
  }
  const rationaleText = qItem.pricingLoading
    ? 'Fetching live market pricing…'
    : d.bestPrice?.hasPrice
      ? `${d.condDef.label} · ${d.bestPrice.rationale}`
      : 'No live price found — check links in queue.';
  setTextIfChanged(rationaleEl, rationaleText);
  setTextIfChanged(rangeEl, d.bestRangeText);
  setTextIfChanged(cashEl, d.wfCash);
  setTextIfChanged(creditEl, d.wfCredit);

  if (activeMode === 'collection') {
    setTextIfChanged(primaryBtn, '+ Add to Collection & Next');
    if (primaryBtn) primaryBtn.dataset.sheetAction = 'add-collection';
    setTextIfChanged(secondaryBtn, 'Scan Next');
    if (secondaryBtn) secondaryBtn.dataset.sheetAction = 'next';
  } else if (activeMode === 'rip') {
    setTextIfChanged(primaryBtn, '+ Add Pull to Rip & Next');
    if (primaryBtn) primaryBtn.dataset.sheetAction = 'add-rip';
    setTextIfChanged(secondaryBtn, 'Scan Next');
    if (secondaryBtn) secondaryBtn.dataset.sheetAction = 'next';
  } else {
    setTextIfChanged(primaryBtn, 'Scan Next Card');
    if (primaryBtn) primaryBtn.dataset.sheetAction = 'next';
    setTextIfChanged(secondaryBtn, '+ Add to Collection');
    if (secondaryBtn) secondaryBtn.dataset.sheetAction = 'add-collection';
  }
}

// ── Pack / Box P&L Tab (lazy-loaded catalog sets + sealed-products.json.gz) ─

function setSortWeight(setId) {
  const s = String(setId || '').toLowerCase();
  if (s === '30th' || s.startsWith('30th')) return [0, -1, s];
  let m;
  if ((m = s.match(/^me(\d+(?:\.\d+)?)/))) return [1, -parseFloat(m[1]), s];
  if ((m = s.match(/^sv(\d+(?:\.\d+)?)/))) return [2, -parseFloat(m[1]), s];
  if ((m = s.match(/^swsh(\d+(?:\.\d+)?)/))) return [3, -parseFloat(m[1]), s];
  if ((m = s.match(/^sm(\d+(?:\.\d+)?)/))) return [4, -parseFloat(m[1]), s];
  if ((m = s.match(/^xy(\d+(?:\.\d+)?)/))) return [5, -parseFloat(m[1]), s];
  if ((m = s.match(/^bw(\d+(?:\.\d+)?)/))) return [6, -parseFloat(m[1]), s];
  if ((m = s.match(/^hgss(\d+(?:\.\d+)?)/))) return [7, -parseFloat(m[1]), s];
  if ((m = s.match(/^dp(\d+(?:\.\d+)?)/))) return [8, -parseFloat(m[1]), s];
  if ((m = s.match(/^pl(\d+(?:\.\d+)?)/))) return [8.5, -parseFloat(m[1]), s];
  if ((m = s.match(/^ex(\d+(?:\.\d+)?)/))) return [9, -parseFloat(m[1]), s];
  if ((m = s.match(/^ecard(\d+(?:\.\d+)?)/))) return [9.5, -parseFloat(m[1]), s];
  if ((m = s.match(/^neo(\d+(?:\.\d+)?)/))) return [10, -parseFloat(m[1]), s];
  if ((m = s.match(/^base(\d+(?:\.\d+)?)/))) return [11, parseFloat(m[1]), s];
  if (s.startsWith('cel')) return [3.5, 0, s];
  if (s.includes('mcd') || /^\d{4}/.test(s)) return [12, 0, s];
  return [13, 0, s];
}

function compareSetsModernFirst(a, b) {
  const wa = setSortWeight(a.setId);
  const wb = setSortWeight(b.setId);
  if (wa[0] !== wb[0]) return wa[0] - wb[0];
  if (wa[1] !== wb[1]) return wa[1] - wb[1];
  return wa[2].localeCompare(wb[2]);
}

async function loadCatalogSetsLazily() {
  if (state.catalogSets.length > 0) return state.catalogSets;
  if (state.catalogSetsPromise) return state.catalogSetsPromise;
  state.catalogSetsPromise = (async () => {
    try {
      const resp = await fetch('./data/cards-meta.json.gz', { cache: 'default' });
      if (!resp.ok) return [];
      const buf = await resp.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let text = '';
      const isGzip = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
      if (isGzip && typeof DecompressionStream === 'function') {
        const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
        text = await new Response(stream).text();
      } else {
        text = new TextDecoder('utf-8').decode(bytes);
      }
      const rows = JSON.parse(text);
      const map = new Map();
      if (Array.isArray(rows)) {
        for (let i = 0; i < rows.length; i++) {
          const r = rows[i];
          const sid = String(r?.[3] || '').trim();
          if (!sid || map.has(sid)) continue;
          map.set(sid, { setId: sid, setName: String(r?.[4] || sid).trim() });
        }
      }
      const list = Array.from(map.values()).sort(compareSetsModernFirst);
      state.catalogSets = list;
      return list;
    } catch (err) {
      console.warn('[rip] Could not load catalog sets:', err);
      return [];
    } finally {
      state.catalogSetsPromise = null;
    }
  })();
  return state.catalogSetsPromise;
}

async function ensureRipDataLoaded() {
  if (!state.sealedIndexPromise && !state.sealedIndex) {
    state.sealedIndexPromise = loadSealedProducts()
      .then((idx) => {
        state.sealedIndex = idx;
        return idx;
      })
      .finally(() => {
        state.sealedIndexPromise = null;
      });
  }
  await Promise.all([
    state.sealedIndexPromise || Promise.resolve(state.sealedIndex),
    loadCatalogSetsLazily(),
  ]);
  populateRipSetSelect();
}

function populateRipSetSelect() {
  const sel = document.getElementById('ripSetSelect');
  if (!sel) return;
  const sealedBySet = state.sealedIndex?.bySetId || {};
  let sets = state.catalogSets.slice();
  if (sets.length === 0 && Object.keys(sealedBySet).length > 0) {
    sets = Object.keys(sealedBySet)
      .map((sid) => ({ setId: sid, setName: sid }))
      .sort(compareSetsModernFirst);
  }
  if (sets.length === 0) {
    sel.innerHTML = `<option value="custom">Custom Set</option>`;
    populateRipProducts('custom', 'Custom Set');
    return;
  }
  const prev = sel.value;
  sel.innerHTML = sets
    .map((s) => {
      const hasLive = Array.isArray(sealedBySet[s.setId]) && sealedBySet[s.setId].length > 0;
      const label = `${s.setName} (${s.setId})${hasLive ? ' · Live' : ''}`;
      return `<option value="${esc(s.setId)}">${esc(label)}</option>`;
    })
    .join('');

  if (prev && sets.some((s) => s.setId === prev)) {
    sel.value = prev;
  } else {
    const preferred =
      sets.find((s) => Array.isArray(sealedBySet[s.setId]) && sealedBySet[s.setId].length > 0) ||
      sets[0];
    sel.value = preferred.setId;
  }
  const activeSet = sets.find((s) => s.setId === sel.value) || sets[0];
  populateRipProducts(activeSet.setId, activeSet.setName);
}

function populateRipProducts(setId, setName) {
  const prodSel = document.getElementById('ripProductSelect');
  const metaEl = document.getElementById('ripProductMeta');
  if (!prodSel) return;
  const options = getSealedProductsForSet(setId, setName, state.sealedIndex) ||
    DEFAULT_SEALED_TEMPLATES.map((t) => ({
      productType: t.type,
      name: t.name,
      packCount: t.packCount,
      marketUsd: t.marketUsd,
      lowUsd: null,
      productId: null,
      isLive: false,
      isFallback: true,
    }));
  state.ripProductOptions = options;
  prodSel.innerHTML = options
    .map((p, idx) => {
      const priceHint = p.marketUsd > 0 ? ` — ${formatActiveMoney(p.marketUsd)}` : '';
      const tag = p.isLive ? '' : ' (MSRP Est.)';
      return `<option value="${idx}">${esc(p.name)}${esc(priceHint)}${esc(tag)}</option>`;
    })
    .join('');
  prodSel.selectedIndex = 0;
  syncRipCostCurrencyDisplay();
  if (metaEl && options[0]) {
    const p = options[0];
    setTextIfChanged(
      metaEl,
      p.isLive
        ? `${p.packCount} packs · Live sealed market ${formatActiveMoney(p.marketUsd)}`
        : `${p.packCount} packs · Editable MSRP fallback template`
    );
  }
}

function syncRipCostCurrencyDisplay() {
  const prodSel = document.getElementById('ripProductSelect');
  const costInput = document.getElementById('ripCostInput');
  const metaEl = document.getElementById('ripProductMeta');
  if (!prodSel || !costInput) return;
  const idx = parseInt(prodSel.value, 10);
  const p = Number.isInteger(idx) ? state.ripProductOptions[idx] : null;
  if (!p) return;
  const dispVal = convertUsdToDisplay(p.marketUsd || 0, state.settings, state.settings.usdToCad);
  costInput.value = dispVal != null ? dispVal.toFixed(2) : '0.00';
  costInput.dataset.baseMarketUsd = String(p.marketUsd || 0);
  if (metaEl) {
    setTextIfChanged(
      metaEl,
      p.isLive
        ? `${p.packCount} packs · Live sealed market ${formatActiveMoney(p.marketUsd)}`
        : `${p.packCount} packs · Editable MSRP fallback template`
    );
  }
}

function startNewRipSession() {
  const setSel = document.getElementById('ripSetSelect');
  const prodSel = document.getElementById('ripProductSelect');
  const costIn = document.getElementById('ripCostInput');
  const qtyIn = document.getElementById('ripQtyInput');

  const setId = setSel?.value || 'custom';
  const setObj = state.catalogSets.find((s) => s.setId === setId);
  const setName = setObj?.setName || setSel?.selectedOptions?.[0]?.textContent?.replace(/\s*\([^)]*\).*$/, '') || setId;
  const pIdx = parseInt(prodSel?.value || '0', 10);
  const prod = state.ripProductOptions[Number.isInteger(pIdx) ? pIdx : 0] || {
    name: 'Custom Sealed Product',
    productType: 'custom',
    packCount: 1,
    marketUsd: null,
    productId: null,
  };

  const qty = Math.max(1, Math.trunc(Number(qtyIn?.value) || 1));
  const rawCostDisplay = Number(costIn?.value);
  const costUnitUsd =
    Number.isFinite(rawCostDisplay) && rawCostDisplay >= 0
      ? convertDisplayToUsd(rawCostDisplay, state.settings, state.settings.usdToCad) ?? 0
      : 0;
  const totalCostUsd = Math.round(costUnitUsd * qty * 100) / 100;

  const session = createRipSession({
    setId,
    setName,
    productName: prod.name,
    productType: prod.productType || 'custom',
    packCount: prod.packCount || 1,
    qty,
    costPaidUsd: totalCostUsd,
    marketBoxUsd: prod.marketUsd ?? null,
    productId: prod.productId ?? null,
  });

  const saved = saveRipSession(session);
  state.ripSessions = loadRipSessions();
  state.activeRipId = saved.ripId;
  state.scanMode = 'rip';
  syncHeaderAndBadges();
  renderRipTab();
  showToast(`Started rip: ${saved.productName}`, 'success');
}

function addPullDataToActiveRip(pullData) {
  const session = getActiveRipSession();
  if (!session) {
    showToast('Create or select a Rip session first', 'warning');
    return null;
  }
  const updated = addPullToRipSession(session, pullData);
  const saved = saveRipSession(updated);
  state.ripSessions = loadRipSessions();
  state.activeRipId = saved.ripId;
  syncHeaderAndBadges();
  if (state.activeTab === 'rip') renderRipTab();
  return saved;
}

function addQueueItemToRip(qid) {
  const qItem = state.scanQueue.find((q) => q.qid === qid);
  if (!qItem) return false;
  const card = qItem.candidates?.[qItem.selectedIdx];
  if (!card) return false;
  const availFinishes = getCardFinishes(qItem);
  const chosenFinish = availFinishes.includes(qItem.finish) ? qItem.finish : availFinishes[0];
  const bestPrice = recommendBestPrice(qItem.pricing, chosenFinish, qItem.condition, state.settings, 1);

  const saved = addPullDataToActiveRip({
    cardId: card.id,
    name: card.name,
    localId: card.localId,
    setId: card.setId,
    setName: card.setName,
    setOfficial: card.setOfficial ?? null,
    imageBase: card.imageBase || '',
    imageUrl: cardImageUrl(card.imageBase, 'low'),
    finishMask: card.finishMask ?? 0,
    finish: chosenFinish,
    availableFinishes: availFinishes,
    condition: qItem.condition || 'NM',
    qty: qItem.qty || 1,
    pricing: qItem.pricing,
    unitUsd: bestPrice.hasPrice ? bestPrice.bestUnitUsd : undefined,
    marketUsd: bestPrice.hasPrice ? bestPrice.bestUnitUsd : undefined,
  });
  if (!saved) return false;

  dismissQueueItem(qid);
  showToast(`Added ${qItem.qty || 1}× ${card.name} to Rip`, 'success');
  return true;
}

async function addCatalogCardToRip(card) {
  const session = getActiveRipSession();
  if (!session) {
    showToast('Create or select a Rip session first', 'warning');
    return;
  }
  showToast(`Fetching live price for ${card.name}…`);
  let bundle = null;
  try {
    bundle = await fetchCardPricing(card);
  } catch {
    bundle = null;
  }
  const fallbackFinishes = deriveInitialFinishes(card.finishMask, 'holofoil');
  const chosenFinish = bundle?.defaultFinish || fallbackFinishes[0];
  const bestPrice = recommendBestPrice(bundle, chosenFinish, 'NM', state.settings, 1);
  addPullDataToActiveRip({
    cardId: card.id,
    name: card.name,
    localId: card.localId,
    setId: card.setId,
    setName: card.setName,
    setOfficial: card.setOfficial ?? null,
    imageBase: card.imageBase || '',
    imageUrl: cardImageUrl(card.imageBase, 'low'),
    finishMask: card.finishMask ?? 0,
    finish: chosenFinish,
    availableFinishes: bundle?.availableFinishes?.length ? bundle.availableFinishes : fallbackFinishes,
    condition: 'NM',
    qty: 1,
    pricing: bundle,
    unitUsd: bestPrice.hasPrice ? bestPrice.bestUnitUsd : undefined,
    marketUsd: bestPrice.hasPrice ? bestPrice.bestUnitUsd : undefined,
  });
  showToast(`Added ${card.name} to Rip`, 'success');
}

async function moveRipPullsToCollection() {
  const session = getActiveRipSession();
  const pulls = Array.isArray(session?.pulls) ? session.pulls : [];
  if (!session || pulls.length === 0) {
    showToast('No pulls to move yet', 'warning');
    return;
  }
  const btn = document.getElementById('moveRipToCollectionBtn');
  if (btn) btn.disabled = true;
  let moved = 0;
  try {
    for (const p of pulls) {
      await addOrMergePortfolioItem({
        cardId: p.cardId,
        name: p.name,
        localId: p.localId || '',
        setId: p.setId || '',
        setName: p.setName || '',
        setOfficial: p.setOfficial ?? null,
        imageBase: p.imageBase || p.imageUrl || '',
        finishMask: p.finishMask ?? 0,
        finish: p.finish || 'holofoil',
        availableFinishes: Array.isArray(p.availableFinishes) && p.availableFinishes.length ? p.availableFinishes : [p.finish || 'holofoil'],
        condition: p.condition || 'NM',
        qty: Math.max(1, Math.trunc(Number(p.qty)) || 1),
        pricing: p.pricing || null,
      });
      moved += 1;
    }
    await reloadPortfolioAndSnapshot();
    showToast(`Moved ${moved} pulled ${moved === 1 ? 'card' : 'cards'} to Collection`, 'success');
  } catch (err) {
    console.warn('[rip] Move to collection failed:', err);
    showToast('Could not move pulls to Collection', 'error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

function renderRipTab() {
  const sessionsWrap = document.getElementById('ripSessionsWrap');
  const sessionsList = document.getElementById('ripSessionList');
  const emptyCard = document.getElementById('ripEmptyCard');
  const pnlCard = document.getElementById('ripPnlCard');
  const ripFab = document.getElementById('ripScanFab');

  if (sessionsWrap && sessionsList) {
    if (state.ripSessions.length === 0) {
      sessionsWrap.hidden = true;
      sessionsList.innerHTML = '';
    } else {
      sessionsWrap.hidden = false;
      sessionsList.innerHTML = state.ripSessions
        .map((s) => {
          const active = s.ripId === state.activeRipId;
          const cnt = (s.pulls || []).reduce((n, p) => n + Math.max(1, Math.trunc(Number(p?.qty)) || 1), 0);
          return `<button type="button" class="rip-session-pill ${active ? 'is-active' : ''}" data-rip-select="${esc(s.ripId)}" aria-pressed="${active ? 'true' : 'false'}"><span>${esc(s.setName || s.setId || 'Rip')} · ${esc(s.productName)} (${cnt})</span></button>`;
        })
        .join('');
    }
  }

  const session = getActiveRipSession();
  if (ripFab) ripFab.hidden = !session;
  if (!session) {
    if (emptyCard) emptyCard.hidden = false;
    if (pnlCard) pnlCard.hidden = true;
    return;
  }

  if (emptyCard) emptyCard.hidden = true;
  if (pnlCard) pnlCard.hidden = false;

  const pnl = computeRipPnl(session, state.settings, (pull, s) => valuateItem(pull, s));
  pnlCard.classList.toggle('is-profit', pnl.status === 'profit');
  pnlCard.classList.toggle('is-loss', pnl.status === 'loss');

  setTextIfChanged(
    document.getElementById('ripActiveProductLabel'),
    `${session.qty || 1}× ${session.productName} · ${(session.packCount || 1) * (session.qty || 1)} packs`
  );
  setTextIfChanged(document.getElementById('ripActiveSetLabel'), session.setName || session.setId || 'Rip Session');

  const statusPill = document.getElementById('ripStatusPill');
  if (statusPill) {
    statusPill.className = `rip-status-pill is-${pnl.status}`;
    setTextIfChanged(
      statusPill,
      pnl.status === 'profit' ? 'PROFIT' : pnl.status === 'loss' ? 'LOSS' : 'BREAK-EVEN'
    );
  }

  setTextIfChanged(document.getElementById('ripNetPnl'), formatSignedActiveMoney(pnl.netPnlUsd));
  const roiSign = pnl.roiPct > 0 ? '+' : '';
  setTextIfChanged(document.getElementById('ripRoiPill'), `${roiSign}${pnl.roiPct.toFixed(1)}% ROI`);
  setTextIfChanged(document.getElementById('ripKpiCost'), formatActiveMoney(pnl.totalCostUsd));
  setTextIfChanged(document.getElementById('ripKpiPulls'), formatActiveMoney(pnl.totalPullsUsd));
  setTextIfChanged(
    document.getElementById('ripKpiTopHit'),
    pnl.topHit ? `${pnl.topHit.name} (${formatActiveMoney(pnl.topHit.unitUsd)})` : '—'
  );

  const pctNum = Math.max(0, Math.min(100, pnl.breakEvenPct || 0));
  const bar = document.getElementById('ripBreakevenBar');
  const track = document.getElementById('ripBreakevenTrack');
  if (bar) bar.style.width = `${pctNum.toFixed(1)}%`;
  if (track) track.setAttribute('aria-valuenow', String(Math.round(pctNum)));
  setTextIfChanged(document.getElementById('ripBreakevenPct'), `${Math.round(pnl.breakEvenPct || 0)}%`);
  setTextIfChanged(
    document.getElementById('ripBreakevenNote'),
    `Cost/pack ${formatActiveMoney(pnl.perPackCostUsd)} · EV/pack ${formatActiveMoney(pnl.perPackEvUsd)} · ${pnl.hitsCount} hit${pnl.hitsCount === 1 ? '' : 's'} ($2+)`
  );

  const moveBtn = document.getElementById('moveRipToCollectionBtn');
  const pulls = Array.isArray(session.pulls) ? session.pulls : [];
  if (moveBtn) moveBtn.disabled = pulls.length === 0;
  setTextIfChanged(document.getElementById('ripPullsCountPill'), String(pnl.totalCardsQty));

  const pullsList = document.getElementById('ripPullsList');
  if (!pullsList) return;
  if (pulls.length === 0) {
    pullsList.innerHTML = `<div class="empty-inline">No pulls yet — tap <strong>Scan Pulls</strong> or <strong>+ Add Pull Manually</strong>.</div>`;
    return;
  }

  pullsList.innerHTML = pulls
    .map((p) => {
      const val = valuateItem(p, state.settings);
      const unitFallback = Number(p.unitUsd ?? p.marketUsd ?? 0);
      const condMult = state.settings.conditionMultipliers?.[p.condition || 'NM'] ?? 1;
      const lineUsd = val.hasPrice
        ? val.totalCondAdj
        : unitFallback * condMult * Math.max(1, Math.trunc(Number(p.qty)) || 1);
      const finishes = getPortfolioItemFinishes(p);
      const thumb = cardImageUrl(p.imageBase || p.imageUrl || '', 'low');
      return `
        <div class="rip-pull-row" data-pull-uid="${esc(p.pullUid)}">
          <div class="rip-pull-thumb-wrap" data-ripaction="inspect-3d" data-pull-uid="${esc(p.pullUid)}" role="button" tabindex="0" aria-label="View ${esc(p.name)} in 3D">
            <img src="${esc(thumb)}" alt="${esc(p.name)}" onerror="this.src='assets/icon.svg?v=3'" loading="lazy" />
            <span class="pf-3d-badge" aria-hidden="true">3D</span>
          </div>
          <div class="rip-pull-main">
            <div class="rip-pull-title" data-ripaction="inspect-3d" data-pull-uid="${esc(p.pullUid)}">${esc(p.qty > 1 ? `${p.qty}× ` : '')}${esc(p.name)}</div>
            <div class="rip-pull-sub">${esc(formatSerial(p.localId, p.setOfficial))} · ${esc(p.setName || p.setId)}</div>
            <div class="rip-pull-controls">
              <select class="mini-select" data-ripaction="finish" data-pull-uid="${esc(p.pullUid)}" aria-label="Pull finish">
                ${finishes.map((f) => `<option value="${esc(f)}" ${f === p.finish ? 'selected' : ''}>${esc(formatFinishLabel(f))}</option>`).join('')}
              </select>
              <select class="mini-select" data-ripaction="condition" data-pull-uid="${esc(p.pullUid)}" aria-label="Pull condition">
                ${CONDITIONS.map((c) => `<option value="${esc(c.code)}" ${c.code === (p.condition || 'NM') ? 'selected' : ''}>${esc(c.code)}</option>`).join('')}
              </select>
            </div>
          </div>
          <div class="rip-pull-right">
            <strong class="rip-pull-price">${lineUsd > 0 ? formatActiveMoney(lineUsd) : '—'}</strong>
            <button type="button" class="btn btn-ghost btn-sm rip-pull-del" data-ripaction="delete" data-pull-uid="${esc(p.pullUid)}" aria-label="Remove ${esc(p.name)}">✕</button>
          </div>
        </div>
      `;
    })
    .join('');
}

// ── Portfolio Rendering & Actions (Single-Pass Valuation + Keyed DOM Cache) ─

async function reloadPortfolioAndSnapshot() {
  state.portfolio = await getPortfolioItems();
  invalidateValuationCache();
  const { summary } = getValuationSnapshot();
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
    flushPortfolioRender({ header: true, list: true });
  }
}

function renderPortfolioHeader(summary) {
  const presets = state.settings.presets || DEFAULT_SETTINGS.presets;
  const activePreset = presets[state.settings.activePresetId] || presets.lgs_cash;

  // Currency Clarity Indicator
  const curBadge = document.getElementById('portfolioCurrencyBadge');
  const curNote = document.getElementById('portfolioCurrencyNote');
  const ap = state.settings.activePlatforms || DEFAULT_SETTINGS.activePlatforms;
  const tcgMkt = Boolean(ap.tcgplayerMarket);
  const tcgLow = Boolean(ap.tcgplayerLow);
  const tcgMid = Boolean(ap.tcgplayerMid);
  const cmTrend = Boolean(ap.cardmarketTrendUsd);
  const cmAvg30 = Boolean(ap.cardmarketAvg30Usd);
  const tcgCount = (tcgMkt ? 1 : 0) + (tcgLow ? 1 : 0) + (tcgMid ? 1 : 0);
  const cmCount = (cmTrend ? 1 : 0) + (cmAvg30 ? 1 : 0);
  const cmEnabled = cmCount > 0;

  const cur = getActiveCurrency();
  let curBadgeText = `${cur} · TCGplayer Market`;
  if (tcgCount > 0 && cmEnabled) {
    curBadgeText = `${cur} · Blended (TCGplayer + EUR→${cur})`;
  } else if (tcgCount === 0 && cmEnabled) {
    curBadgeText =
      cmCount === 1
        ? cmTrend
          ? `${cur} · Cardmarket Trend (EUR→${cur})`
          : `${cur} · Cardmarket 30d Avg (EUR→${cur})`
        : `${cur} · Cardmarket Blended (EUR→${cur})`;
  } else if (tcgCount === 1) {
    curBadgeText = tcgMkt
      ? `${cur} · TCGplayer Market`
      : tcgLow
        ? `${cur} · TCGplayer Low`
        : `${cur} · TCGplayer Mid`;
  } else if (tcgCount > 1) {
    curBadgeText = `${cur} · TCGplayer Blended`;
  }
  setTextIfChanged(curBadge, curBadgeText);

  const fx = Number(state.eurToUsd || 1.08).toFixed(2);
  const cadRate = Number(state.settings?.usdToCad || 1.39).toFixed(2);
  setTextIfChanged(
    curNote,
    cur === 'CAD'
      ? `FX: $1 USD = CA$${cadRate} CAD · €1 EUR = $${fx} USD`
      : cmEnabled
        ? `Cardmarket EUR @ €1 EUR = $${fx} USD`
        : `Cardmarket EUR ref (€1 EUR = $${fx} USD)`
  );

  // KPIs
  setTextIfChanged(document.getElementById('kpiMarket'), formatActiveMoney(summary.totalCondAdj));
  setTextIfChanged(document.getElementById('kpiMarketSub'), `NM: ${formatActiveMoney(summary.totalMarket)}`);
  const deltaBadge = document.getElementById('kpiDeltaBadge');
  if (deltaBadge) {
    if (Array.isArray(state.snapshots) && state.snapshots.length >= 2) {
      const firstVal = Number(state.snapshots[0]?.marketTotal ?? 0);
      const diffUsd = summary.totalCondAdj - firstVal;
      const pct = firstVal > 0 ? (diffUsd / firstVal) * 100 : 0;
      const isUp = diffUsd > 0.004;
      const isDown = diffUsd < -0.004;
      deltaBadge.className = `ticker-delta-badge ${isUp ? 'is-up' : isDown ? 'is-down' : 'is-neutral'}`;
      setTextIfChanged(
        deltaBadge,
        `${formatSignedActiveMoney(diffUsd)} (${pct > 0 ? '+' : ''}${pct.toFixed(1)}%)`
      );
    } else {
      deltaBadge.className = 'ticker-delta-badge is-neutral';
      setTextIfChanged(deltaBadge, 'Live TCGplayer Market');
    }
  }
  setTextIfChanged(document.getElementById('kpiCash'), formatActiveMoney(summary.totalCash));
  setTextIfChanged(
    document.getElementById('kpiCashSub'),
    `${presets.lgs_cash.label} · ${describePreset(presets.lgs_cash)}`
  );
  setTextIfChanged(document.getElementById('kpiCredit'), formatActiveMoney(summary.totalCredit));
  setTextIfChanged(
    document.getElementById('kpiCreditSub'),
    `${presets.lgs_credit.label} · ${describePreset(presets.lgs_credit)}`
  );
  setTextIfChanged(document.getElementById('kpiCount'), String(summary.totalCards));
  setTextIfChanged(
    document.getElementById('kpiCountSub'),
    `${summary.uniqueCards} ${summary.uniqueCards === 1 ? 'print' : 'prints'}${summary.spreadWarningCount ? ` · ⚠ ${summary.spreadWarningCount} spread` : ''}`
  );

  // Sparkline (only show when portfolio has cards and at least one snapshot)
  const sparkEl = document.getElementById('portfolioSparkline') || document.querySelector('.sparkline-panel');
  if (sparkEl) {
    const showSparkline = state.portfolio.length > 0 && state.snapshots.length > 0;
    sparkEl.classList.toggle('is-empty', !showSparkline);
    if (!showSparkline) {
      if (_lastSparklineKey !== 'empty') {
        _lastSparklineKey = 'empty';
        sparkEl.innerHTML = '';
      }
    } else {
      const lastSnap = state.snapshots[state.snapshots.length - 1];
      const sparkKey = `1|${state.snapshots.length}|${lastSnap?.date || ''}|${lastSnap?.marketTotal ?? ''}|${Math.round(summary.totalCondAdj * 100)}`;
      if (sparkKey !== _lastSparklineKey) {
        _lastSparklineKey = sparkKey;
        sparkEl.innerHTML = buildSparklineSvg(state.snapshots, {
          currentMarket: summary.totalCondAdj,
        });
      }
    }
  }

  // Basis Select
  const basisSelect = document.getElementById('portfolioBasisSelect');
  const nextBasis = state.settings.basisMode || 'blendedAvg';
  if (basisSelect && basisSelect.value !== nextBasis) {
    basisSelect.value = nextBasis;
  }

  // Platform Pills (create once, then toggle .is-active & aria-pressed in-place)
  const platformPills = document.getElementById('portfolioPlatformPills');
  if (platformPills) {
    if (!_platformPillsReady || platformPills.children.length !== PLATFORM_DEFINITIONS.length) {
      platformPills.innerHTML = PLATFORM_DEFINITIONS.map((p) => {
        const on = Boolean(state.settings.activePlatforms?.[p.key]);
        return `<button class="toggle-chip ${on ? 'is-active' : ''}" type="button" data-platform-toggle="${esc(p.key)}" aria-pressed="${on ? 'true' : 'false'}">${esc(p.shortLabel)}</button>`;
      }).join('');
      _platformPillsReady = true;
    } else {
      for (let i = 0; i < platformPills.children.length; i++) {
        const btn = platformPills.children[i];
        const key = btn.dataset.platformToggle;
        const on = Boolean(state.settings.activePlatforms?.[key]);
        btn.classList.toggle('is-active', on);
        btn.setAttribute('aria-pressed', String(on));
      }
    }
  }

  // Haircut Preset Pills (create once, then toggle .is-active & aria-pressed in-place)
  const presetHint = document.getElementById('activePresetHint');
  setTextIfChanged(presetHint, `${describePreset(activePreset)} → ${formatActiveMoney(summary.totalActivePayout)}`);

  const presetPills = document.getElementById('portfolioPresetPills');
  const presetList = Object.values(presets);
  if (presetPills) {
    if (!_presetPillsReady || presetPills.children.length !== presetList.length) {
      presetPills.innerHTML = presetList
        .map((preset) => {
          const on = preset.id === state.settings.activePresetId;
          return `<button class="toggle-chip ${on ? 'is-active' : ''}" type="button" data-preset-select="${esc(preset.id)}" aria-pressed="${on ? 'true' : 'false'}">${esc(preset.label)}</button>`;
        })
        .join('');
      _presetPillsReady = true;
    } else {
      for (let i = 0; i < presetPills.children.length; i++) {
        const btn = presetPills.children[i];
        const on = btn.dataset.presetSelect === state.settings.activePresetId;
        btn.classList.toggle('is-active', on);
        btn.setAttribute('aria-pressed', String(on));
      }
    }
  }

  syncMobileControlsToggle();
}

function getActivePlatformsKey() {
  const ap = state.settings.activePlatforms || DEFAULT_SETTINGS.activePlatforms;
  let key = '';
  for (let i = 0; i < PLATFORM_DEFINITIONS.length; i++) {
    const k = PLATFORM_DEFINITIONS[i].key;
    if (ap[k]) key += `${i},`;
  }
  return key;
}

function getPortfolioRowSigs(item, val, activePresetShort, platKey) {
  const finishes = getPortfolioItemFinishes(item);
  const isSingleFinish = Boolean(item.pricing && finishes.length === 1);
  const finishOptions = finishes.map((f) => ({
    value: f,
    label: formatFinishOptionLabel(f, item.pricing, isSingleFinish),
  }));
  const finishLabelsKey = finishOptions.map((o) => `${o.value}=${o.label}`).join('|');
  const finishesKey = `${finishes.join('|')}::${finishLabelsKey}`;
  const chipsSig = `${val.spreadWarning ? (val.spreadRatio ?? 'spread') : ''}|${val.buyoutWarning ? 1 : 0}|${val.sources?.tcgplayer || ''}|${val.usedJustTcgCondition ? 1 : 0}`;
  const cur = getActiveCurrency();
  const dataSig = `${item.finish}|${item.condition}|${val.qty}|${finishesKey}|${isSingleFinish ? 1 : 0}|${chipsSig}|${item.pricing?.updatedAt || ''}|${item.updatedAt || ''}|${item.pricing?.eurToUsd || ''}|${val.buyoutWarning ? 1 : 0}|${platKey}`;
  const priceSig = `${cur}|${state.settings.usdToCad}|${val.hasPrice ? 1 : 0}|${Math.round(val.totalCondAdj * 100)}|${Math.round(val.totalActivePayout * 100)}|${Math.round(val.totalCredit * 100)}|${activePresetShort}`;
  return { finishes, finishOptions, isSingleFinish, finishesKey, chipsSig, dataSig, priceSig };
}

function buildPortfolioChipsHtml(val) {
  const hasSpreadRatio = val.spreadRatio != null && Number.isFinite(Number(val.spreadRatio));
  const ratioTxt = hasSpreadRatio ? `${esc(val.spreadRatio)}×` : 'Spread';
  const spreadTitle = hasSpreadRatio
    ? `TCGplayer Market is ${val.spreadRatio}× Cardmarket USD Trend`
    : 'TCGplayer Market significantly exceeds Cardmarket USD Trend';
  const spreadChip = val.spreadWarning
    ? `<span class="badge badge-danger" title="${esc(spreadTitle)}">⚠ ${ratioTxt}</span>`
    : '';
  const buyoutChip = val.buyoutWarning
    ? `<span class="badge badge-danger" title="${esc(val.outlierReason || 'Possible buyout or active listing spike on TCGplayer')}">⚠ Buyout</span>`
    : '';
  const srcChip =
    val.sources?.tcgplayer === 'tcgcsv-fallback'
      ? `<span class="badge badge-amber">TCGCSV Fallback (USD)</span>`
      : val.usedJustTcgCondition
        ? `<span class="badge badge-emerald">JustTCG (USD)</span>`
        : '';
  return `${spreadChip}${buyoutChip}${srcChip}`;
}

function buildPortfolioRowHtml(item, val, activePresetShort, sigs) {
  const cur = getActiveCurrency();
  const condDef = getConditionByCode(item.condition) || CONDITIONS[0];
  const links = buildDeepLinks(item, item.pricing, item.finish);
  const priceSourceLine = formatPriceSourceStrip(item.pricing, item.finish, state.settings, {
    loading: false,
    condition: item.condition,
  });

  return `
    <article class="portfolio-item-card" data-uid="${esc(item.uid)}">
      <div class="pf-thumb-wrap" data-pfaction="inspect-3d" data-uid="${esc(item.uid)}" role="button" tabindex="0" title="Tap to view in 3D" aria-label="View ${esc(item.name)} in 3D">
        <img class="pf-thumb is-clickable-3d" src="${esc(cardImageUrl(item.imageBase, 'low'))}" alt="${esc(item.name)}" onerror="this.src='assets/icon.svg?v=3'" loading="lazy" decoding="async" />
        <span class="pf-3d-badge" aria-hidden="true">3D</span>
      </div>

      <div class="pf-identity pf-card-tap-area" data-pfaction="inspect-3d" data-uid="${esc(item.uid)}">
        <div class="pf-name">
          <span>${esc(item.name)}</span>
          <span class="muted-note">${esc(formatSerial(item.localId, item.setOfficial))}</span>
          <span class="pf-chips" data-pf="chips">${buildPortfolioChipsHtml(val)}</span>
        </div>
        <div class="pf-set">${esc(item.setName || item.setId)} · <code>${esc(item.cardId)}</code></div>
        <div class="muted-note price-source-strip" data-price-source-strip>${esc(priceSourceLine)}</div>
        <div class="deep-links-row">
          <a class="deep-link" data-pf-link="tcgplayer" href="${esc(links.tcgplayer)}" target="_blank" rel="noopener noreferrer">TCGplayer ↗</a>
          <a class="deep-link" data-pf-link="ebay" href="${esc(links.ebaySold)}" target="_blank" rel="noopener noreferrer">eBay Sold ↗</a>
          <a class="deep-link" data-pf-link="pc" href="${esc(links.priceCharting)}" target="_blank" rel="noopener noreferrer">PriceCharting ↗</a>
        </div>
      </div>

      <div class="pf-inline-controls">
        <select class="mini-select${sigs.isSingleFinish ? ' is-single-finish' : ''}" data-pfaction="finish" data-uid="${esc(item.uid)}" aria-label="Finish">
          ${sigs.finishOptions
            .map((opt) => `<option value="${esc(opt.value)}" ${opt.value === item.finish ? 'selected' : ''}>${esc(opt.label)}</option>`)
            .join('')}
        </select>

        <button class="cond-btn" type="button" data-pfaction="compare-cond" data-uid="${esc(item.uid)}" title="Inspect condition" aria-label="Inspect condition for ${esc(item.name)}, currently ${esc(condDef.label)}">
          <span class="cond-dot" data-pf="cond-dot" style="background:${esc(condDef.color)}"></span>
          <span data-pf="cond-code">${esc(condDef.code)}</span>
        </button>

        <div class="qty-stepper">
          <button type="button" data-pfaction="qty-dec" data-uid="${esc(item.uid)}" aria-label="Decrease quantity">−</button>
          <span data-pf="qty">${val.qty}</span>
          <button type="button" data-pfaction="qty-inc" data-uid="${esc(item.uid)}" aria-label="Increase quantity">+</button>
        </div>
      </div>

      <div class="pf-prices">
        <div class="pf-price-col">
          <span data-pf="p-cond-label">Cond-Adj (${esc(cur)})</span>
          <strong data-pf="p-cond">${val.hasPrice ? formatActiveMoney(val.totalCondAdj) : '—'}</strong>
        </div>
        <div class="pf-price-col">
          <span data-pf="p-out-label">${esc(activePresetShort)} (${esc(cur)})</span>
          <strong class="accent-text" data-pf="p-out">${val.hasPrice ? formatActiveMoney(val.totalActivePayout) : '—'}</strong>
        </div>
        <div class="pf-price-col">
          <span data-pf="p-credit-label">Credit (${esc(cur)})</span>
          <strong data-pf="p-credit">${val.hasPrice ? formatActiveMoney(val.totalCredit) : '—'}</strong>
        </div>
      </div>

      <div class="pf-actions">
        <button class="btn btn-ghost btn-sm" type="button" data-pfaction="refresh" data-uid="${esc(item.uid)}" title="Refresh price" aria-label="Refresh price for ${esc(item.name)}">↻</button>
        <button class="btn btn-ghost btn-sm" type="button" data-pfaction="delete" data-uid="${esc(item.uid)}" title="Remove" aria-label="Remove ${esc(item.name)} from portfolio">✕</button>
      </div>
    </article>
  `;
}

function queryPortfolioRowRefs(el) {
  return {
    chipsSlot: el.querySelector('[data-pf="chips"]'),
    stripEl: el.querySelector('[data-price-source-strip]'),
    linkTcg: el.querySelector('[data-pf-link="tcgplayer"]'),
    linkEbay: el.querySelector('[data-pf-link="ebay"]'),
    linkPc: el.querySelector('[data-pf-link="pc"]'),
    finishSel: el.querySelector('[data-pfaction="finish"]'),
    condBtn: el.querySelector('[data-pfaction="compare-cond"]'),
    condDot: el.querySelector('[data-pf="cond-dot"]'),
    condCode: el.querySelector('[data-pf="cond-code"]'),
    qtyEl: el.querySelector('[data-pf="qty"]'),
    pCondLabel: el.querySelector('[data-pf="p-cond-label"]'),
    pCond: el.querySelector('[data-pf="p-cond"]'),
    pOutLabel: el.querySelector('[data-pf="p-out-label"]'),
    pOut: el.querySelector('[data-pf="p-out"]'),
    pCreditLabel: el.querySelector('[data-pf="p-credit-label"]'),
    pCredit: el.querySelector('[data-pf="p-credit"]'),
  };
}

function indexPortfolioRowEntry(el, sigs) {
  return {
    el,
    dataSig: sigs.dataSig,
    priceSig: sigs.priceSig,
    finishesKey: sigs.finishesKey,
    chipsSig: sigs.chipsSig,
    refs: null, // lazily resolved only on first in-place patch
  };
}

function patchPortfolioRowEntry(entry, item, val, activePresetShort, sigs) {
  const priceDirty = entry.priceSig !== sigs.priceSig;
  const dataDirty = entry.dataSig !== sigs.dataSig;
  if (!priceDirty && !dataDirty) return;

  if (!entry.refs) entry.refs = queryPortfolioRowRefs(entry.el);
  const { refs } = entry;

  if (priceDirty) {
    const cur = getActiveCurrency();
    entry.priceSig = sigs.priceSig;
    setTextIfChanged(refs.pCondLabel, `Cond-Adj (${cur})`);
    setTextIfChanged(refs.pCond, val.hasPrice ? formatActiveMoney(val.totalCondAdj) : '—');
    setTextIfChanged(refs.pOutLabel, `${activePresetShort} (${cur})`);
    setTextIfChanged(refs.pOut, val.hasPrice ? formatActiveMoney(val.totalActivePayout) : '—');
    setTextIfChanged(refs.pCreditLabel, `Credit (${cur})`);
    setTextIfChanged(refs.pCredit, val.hasPrice ? formatActiveMoney(val.totalCredit) : '—');
  }

  if (dataDirty) {
    entry.dataSig = sigs.dataSig;
    if (entry.chipsSig !== sigs.chipsSig && refs.chipsSlot) {
      entry.chipsSig = sigs.chipsSig;
      refs.chipsSlot.innerHTML = buildPortfolioChipsHtml(val);
    }
    if (refs.finishSel) {
      refs.finishSel.classList.toggle('is-single-finish', sigs.isSingleFinish);
      if (entry.finishesKey !== sigs.finishesKey) {
        entry.finishesKey = sigs.finishesKey;
        refs.finishSel.innerHTML = sigs.finishOptions
          .map((opt) => `<option value="${esc(opt.value)}">${esc(opt.label)}</option>`)
          .join('');
      }
      if (refs.finishSel.value !== item.finish) {
        refs.finishSel.value = item.finish;
      }
    }
    const condDef = getConditionByCode(item.condition) || CONDITIONS[0];
    if (refs.condDot) refs.condDot.style.background = condDef.color;
    setTextIfChanged(refs.condCode, condDef.code);
    if (refs.condBtn) {
      const condAria = `Inspect condition for ${item.name}, currently ${condDef.label}`;
      if (refs.condBtn.getAttribute('aria-label') !== condAria) {
        refs.condBtn.setAttribute('aria-label', condAria);
      }
    }
    setTextIfChanged(refs.qtyEl, String(val.qty));

    const priceSourceLine = formatPriceSourceStrip(item.pricing, item.finish, state.settings, {
      loading: false,
      condition: item.condition,
    });
    setTextIfChanged(refs.stripEl, priceSourceLine);

    const links = buildDeepLinks(item, item.pricing, item.finish);
    if (refs.linkTcg) refs.linkTcg.href = links.tcgplayer;
    if (refs.linkEbay) refs.linkEbay.href = links.ebaySold;
    if (refs.linkPc) refs.linkPc.href = links.priceCharting;
  }
}

function applyPortfolioViewMode(mode) {
  const next = mode === 'grid' ? 'grid' : 'list';
  state.portfolioViewMode = next;
  const listEl = document.getElementById('portfolioList');
  if (listEl) listEl.classList.toggle('is-grid-view', next === 'grid');
  const toggle = document.getElementById('portfolioViewToggle');
  if (toggle) {
    for (const btn of toggle.querySelectorAll('[data-view-mode]')) {
      const on = btn.dataset.viewMode === next;
      btn.classList.toggle('is-active', on);
      btn.setAttribute('aria-pressed', String(on));
    }
  }
}

function renderPortfolioList(enriched) {
  const listEl = document.getElementById('portfolioList');
  if (!listEl) return;
  listEl.classList.toggle('is-grid-view', state.portfolioViewMode === 'grid');

  if (state.portfolio.length === 0) {
    portfolioRowCache.clear();
    if (listEl.dataset.pfState !== 'empty') {
      listEl.dataset.pfState = 'empty';
      listEl.innerHTML = `
        <div class="empty-state-card">
          <h3>No cards yet</h3>
          <p>Scan cards or add from catalog to track value and payouts.</p>
          <div class="empty-state-actions">
            <button class="btn btn-primary btn-sm" type="button" data-action="go-scan">Open Scanner</button>
            <button class="btn btn-secondary btn-sm" type="button" data-action="open-manual-add">+ Add Card</button>
          </div>
        </div>
      `;
    }
    return;
  }

  // Prune deleted UIDs from cache
  if (portfolioRowCache.size > state.portfolio.length) {
    const liveUids = new Set(state.portfolio.map((p) => p.uid));
    for (const uid of portfolioRowCache.keys()) {
      if (!liveUids.has(uid)) portfolioRowCache.delete(uid);
    }
  }

  const rows = filterAndSortEnriched(enriched, state.filters);
  if (rows.length === 0) {
    if (listEl.dataset.pfState !== 'nomatch') {
      listEl.dataset.pfState = 'nomatch';
      listEl.innerHTML = `<div class="empty-inline">No matching cards.</div>`;
    }
    return;
  }

  listEl.dataset.pfState = 'items';
  const presets = state.settings.presets || DEFAULT_SETTINGS.presets;
  const activePreset = presets[state.settings.activePresetId] || presets.lgs_cash;
  const activePresetShort = getPresetShortLabel(activePreset);
  const platKey = getActivePlatformsKey();

  // Batch-create any uncached rows in a single template parse for fast cold renders
  const missingMeta = [];
  const missingHtml = [];
  const rowSigs = new Array(rows.length);

  for (let i = 0; i < rows.length; i++) {
    const { item, val } = rows[i];
    const sigs = getPortfolioRowSigs(item, val, activePresetShort, platKey);
    rowSigs[i] = sigs;
    if (!portfolioRowCache.has(item.uid)) {
      missingMeta.push({ uid: item.uid, sigs });
      missingHtml.push(buildPortfolioRowHtml(item, val, activePresetShort, sigs));
    }
  }

  if (missingHtml.length > 0) {
    const tpl = document.createElement('template');
    tpl.innerHTML = missingHtml.join('');
    const created = tpl.content.children;
    if (missingHtml.length === rows.length) {
      // Cold fast-path: all rows are brand new in exact sorted order
      for (let i = 0; i < missingMeta.length; i++) {
        const { uid, sigs } = missingMeta[i];
        portfolioRowCache.set(uid, indexPortfolioRowEntry(created[i], sigs));
      }
      listEl.replaceChildren(tpl.content);
      return;
    }
    for (let i = 0; i < missingMeta.length; i++) {
      const { uid, sigs } = missingMeta[i];
      portfolioRowCache.set(uid, indexPortfolioRowEntry(created[i], sigs));
    }
  }

  const desiredNodes = new Array(rows.length);
  for (let i = 0; i < rows.length; i++) {
    const { item, val } = rows[i];
    const entry = portfolioRowCache.get(item.uid);
    patchPortfolioRowEntry(entry, item, val, activePresetShort, rowSigs[i]);
    desiredNodes[i] = entry.el;
  }

  syncOrderedChildren(listEl, desiredNodes);
}

function renderPortfolioTab({ header = true, list = true } = {}) {
  const { summary, enriched } = getValuationSnapshot();
  if (header) renderPortfolioHeader(summary);
  if (list) renderPortfolioList(enriched);
}

async function refreshAllPortfolioPrices() {
  if (_refreshingPrices || !state.portfolio.length) return;
  _refreshingPrices = true;
  const btn = document.getElementById('refreshAllPricesBtn');
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Refreshing…';
  }
  try {
    const seenIds = new Set();
    const uniqueCards = [];
    for (const item of state.portfolio) {
      if (!item.cardId || seenIds.has(item.cardId)) continue;
      seenIds.add(item.cardId);
      uniqueCards.push({
        id: item.cardId,
        name: item.name,
        localId: item.localId,
        setName: item.setName,
        finishMask: item.finishMask ?? 0,
      });
    }
    const staleThresholdMs = 10 * 60 * 1000;
    const nowMs = Date.now();
    const staleCards = uniqueCards.filter((card) => {
      const sample = state.portfolio.find((p) => p.cardId === card.id);
      const fetchedMs = sample?.pricing?.fetchedAt ? Date.parse(sample.pricing.fetchedAt) : NaN;
      return !Number.isFinite(fetchedMs) || nowMs - fetchedMs > staleThresholdMs;
    });
    const targets = staleCards.length > 0 ? staleCards : uniqueCards;
    const refreshConcurrency = state.settings.ecoMode !== false && typeof window !== 'undefined' && window.innerWidth < 960 ? 2 : 4;
    if (btn) {
      btn.textContent = `Refreshing 0/${targets.length}…`;
    }

    const bundles = await fetchCardPricingBatch(targets, {
      forceRefresh: true,
      concurrency: refreshConcurrency,
      onProgress: (done, total) => {
        if (btn) btn.textContent = `Refreshing ${done}/${total}…`;
      },
    });

    const snapshotUids = state.portfolio.map((item) => item.uid);
    let okCount = 0;
    for (const uid of snapshotUids) {
      const liveItem = state.portfolio.find((p) => p.uid === uid);
      if (!liveItem) continue;
      const bundle = bundles.get(liveItem.cardId);
      if (!bundle) continue;
      try {
        const nextFinishes = bundle.availableFinishes?.length ? bundle.availableFinishes : liveItem.availableFinishes;
        const nextFinish =
          Array.isArray(nextFinishes) && nextFinishes.length > 0 && !nextFinishes.includes(liveItem.finish)
            ? resolvePricingFinish(liveItem.finish, nextFinishes) || bundle.defaultFinish || nextFinishes[0]
            : liveItem.finish;
        await savePortfolioItem({
          ...liveItem,
          finishMask: liveItem.finishMask ?? 0,
          finish: nextFinish,
          pricing: bundle,
          availableFinishes: nextFinishes,
        });
        okCount += 1;
      } catch (err) {
        console.warn('[portfolio] Refresh save failed for', liveItem.cardId, err);
      }
    }
    await reloadPortfolioAndSnapshot();
    showToast(`Refreshed live pricing for ${okCount} ${okCount === 1 ? 'card' : 'cards'}`, 'success');
  } catch (err) {
    console.warn('[portfolio] Batch price refresh failed:', err);
    showToast('Could not refresh portfolio prices', 'error');
  } finally {
    _refreshingPrices = false;
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Refresh Prices';
    }
  }
}

// ── Benchmarks & Settings Rendering (Lazy-Hydrated on Settings Open) ────────

async function renderBenchmarksSection({ force = false } = {}) {
  if (state.benchmarksLoaded && !force) return;
  const host = document.getElementById('benchmarksContent');
  if (!host) return;

  try {
    const resp = await fetch(`./data/benchmark-summary.json?ts=${Date.now()}`);
    if (!resp.ok) {
      host.innerHTML = `<div class="empty-inline">No benchmark data in <code>data/benchmark-summary.json</code>.</div>`;
      return;
    }
    const data = await resp.json();
    const rounds = Array.isArray(data?.rounds) ? data.rounds : [];
    if (rounds.length === 0) {
      host.innerHTML = `<div class="empty-inline">No benchmark rounds recorded yet.</div>`;
      return;
    }
    state.benchmarksLoaded = true;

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
            <div class="bench-metric"><span>Median Latency</span><strong>${Number.isFinite(Number(wild.medianLatencyMs)) && Number(wild.medianLatencyMs) > 0 ? `${Math.round(Number(wild.medianLatencyMs))} ms` : '—'}</strong></div>
            <div class="bench-metric"><span>Wild Photos</span><strong>${Number(wild.total) || 0}</strong></div>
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
            <div class="bench-metric"><span>Stress Cases</span><strong>${Number(syn.total) || 0}</strong></div>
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
    host.innerHTML = `<div class="empty-inline">Benchmark summary unavailable.</div>`;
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

function renderSettingsTab(force = false) {
  setTextIfChanged(
    document.getElementById('settingsFxRate'),
    `€1 EUR = $${Number(state.eurToUsd || 1.08).toFixed(3)} USD`
  );
  const useOcrCheck = document.getElementById('settingsUseOcrCheck');
  if (useOcrCheck) useOcrCheck.checked = Boolean(state.settings.useOcr);
  const ecoCheck = document.getElementById('settingsEcoModeCheck');
  if (ecoCheck) ecoCheck.checked = state.settings.ecoMode !== false;
  const soundCheck = document.getElementById('settingsSoundCheck');
  if (soundCheck) soundCheck.checked = state.settings.soundEffects !== false;
  const rapidStackCheck = document.getElementById('settingsRapidStackCheck');
  if (rapidStackCheck) rapidStackCheck.checked = Boolean(state.settings.rapidStackMode);
  syncCurrencyUI();

  const settingsSig = `${_valuationRev}|${state.settings.useOcr}|${state.settings.ecoMode !== false}|${state.settings.soundEffects !== false}|${Boolean(state.settings.rapidStackMode)}|${getActiveCurrency()}`;
  if (!force && _settingsRenderedSig === settingsSig) {
    const keyInput = document.getElementById('justTcgKeyInput');
    if (keyInput && document.activeElement !== keyInput) keyInput.value = getJustTcgApiKey();
    const geminiInput = document.getElementById('geminiKeyInput');
    if (geminiInput && document.activeElement !== geminiInput) geminiInput.value = getGeminiApiKey();
    return;
  }
  _settingsRenderedSig = settingsSig;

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
        <div><strong>LGS Cash</strong><div class="muted-note">Rate % · Fee (USD)</div></div>
        <input class="text-input" type="number" min="1" max="100" step="1" value="${Math.round((p.lgs_cash.rate || 0.6) * 100)}" data-preset-rate="lgs_cash" aria-label="LGS Cash percent" />
        <input class="text-input" type="number" min="0" max="50" step="0.25" value="${Number(p.lgs_cash.flatFee || 0)}" data-preset-fee="lgs_cash" aria-label="LGS Cash fee USD" />
      </div>
      <div class="preset-edit-row">
        <div><strong>LGS Store Credit</strong><div class="muted-note">Rate % · Fee (USD)</div></div>
        <input class="text-input" type="number" min="1" max="100" step="1" value="${Math.round((p.lgs_credit.rate || 0.75) * 100)}" data-preset-rate="lgs_credit" aria-label="LGS Credit percent" />
        <input class="text-input" type="number" min="0" max="50" step="0.25" value="${Number(p.lgs_credit.flatFee || 0)}" data-preset-fee="lgs_credit" aria-label="LGS Credit fee USD" />
      </div>
      <div class="preset-edit-row">
        <div><strong>Online Net</strong><div class="muted-note">Net % · Shipping (USD)</div></div>
        <input class="text-input" type="number" min="1" max="100" step="1" value="${Math.round((p.online_net.rate || 0.87) * 100)}" data-preset-rate="online_net" aria-label="Online Net percent" />
        <input class="text-input" type="number" min="0" max="50" step="0.25" value="${Number(p.online_net.flatFee || 1.25)}" data-preset-fee="online_net" aria-label="Online Net flat shipping USD" />
      </div>

      <div class="tier-table">
        <strong style="font-size:0.82rem;margin-bottom:4px;">Tiered Wholesaler (USD)</strong>
        ${tiers
          .map((t, idx) => {
            const isLast = idx === tiers.length - 1;
            const safeMax = Number.isFinite(Number(t.max)) ? Number(t.max) : 0;
            const prevRaw = idx > 0 ? tiers[idx - 1].max : 0;
            const prevMax = Number.isFinite(Number(prevRaw)) ? Number(prevRaw) : 0;
            const label = idx === 0 ? `Under $${safeMax} USD` : isLast ? `$${prevMax}+ USD` : `$${prevMax}–$${safeMax} USD`;
            return `
              <div class="tier-row">
                <span data-tier-label="${idx}">${esc(label)}</span>
                ${
                  isLast
                    ? `<span class="muted-note">No cap</span>`
                    : `<input class="text-input" type="number" min="1" max="10000" step="1" value="${esc(Number.isFinite(Number(t.max)) ? Number(t.max) : 0)}" data-tier-max="${idx}" aria-label="Tier ${idx + 1} max USD" />`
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
  if (keyInput && document.activeElement !== keyInput) {
    keyInput.value = getJustTcgApiKey();
  }

  // Optional Free Gemini API Key
  const geminiInput = document.getElementById('geminiKeyInput');
  if (geminiInput && document.activeElement !== geminiInput) {
    geminiInput.value = getGeminiApiKey();
  }
}

// ── Manual Serial / Card Search Modal ───────────────────────────────────────

function openSearchModal(targetQid = null, targetMode = null) {
  state.searchModalTargetQid = targetQid;
  state.searchModalTargetMode = targetMode || (targetQid ? 'override' : 'default');
  const modal = document.getElementById('searchModal');
  const title = document.getElementById('searchModalTitle');
  const input = document.getElementById('catalogSearchInput');
  const results = document.getElementById('catalogSearchResults');
  const meta = document.getElementById('catalogSearchMeta');

  if (!modal) return;
  if (modal.hidden) {
    pauseCameraForModal();
    lastSearchTrigger = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    _prevBodyOverflow = document.body.style.overflow;
  }
  title.textContent =
    state.searchModalTargetMode === 'rip'
      ? 'Add Pull to Rip'
      : targetQid
        ? 'Override Card'
        : 'Add from Catalog';
  input.value = '';
  results.innerHTML = '';
  results._matches = [];
  meta.textContent = 'Name, serial (BW38, 51/99), or TCGdex ID (bwp-BW38).';

  const appShell = document.querySelector('.app-shell');
  if (appShell) appShell.inert = true;
  document.body.style.overflow = 'hidden';

  modal.hidden = false;
  window.setTimeout(() => {
    if (!modal.hidden) input?.focus();
  }, 40);
}

function closeSearchModal() {
  const modal = document.getElementById('searchModal');
  const results = document.getElementById('catalogSearchResults');
  if (results) results._matches = [];
  if (modal && !modal.hidden) {
    modal.hidden = true;
    const appShell = document.querySelector('.app-shell');
    if (appShell) appShell.inert = false;
    if (!document.querySelector('.cl-modal-backdrop')) {
      document.body.style.overflow = _prevBodyOverflow;
    }
    resumeCameraAfterModal();
    const trigger = lastSearchTrigger;
    lastSearchTrigger = null;
    if (trigger && trigger.isConnected && typeof trigger.focus === 'function') {
      try {
        trigger.focus();
      } catch {
        // ignore focus restore failure
      }
    }
  }
  state.searchModalTargetQid = null;
  state.searchModalTargetMode = 'default';
}

function runCatalogSearch(rawQuery) {
  const q = String(rawQuery || '').trim();
  const resultsEl = document.getElementById('catalogSearchResults');
  const metaEl = document.getElementById('catalogSearchMeta');
  if (!resultsEl || !metaEl) return;

  if (q.length < 2) {
    resultsEl._matches = [];
    resultsEl.innerHTML = '';
    metaEl.textContent = 'Type 2+ characters to search 21,453 cards.';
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
    resultsEl._matches = [];
    metaEl.textContent = 'No local hits. Click "Lookup ID" for live TCGdex fetch (e.g. bwp-BW38).';
    resultsEl.innerHTML = '';
    return;
  }

  metaEl.textContent = `${matches.length} result${matches.length === 1 ? '' : 's'}`;
  resultsEl.innerHTML = matches
    .map(
      (c, idx) => `
      <button class="search-result-btn" type="button" data-pick-idx="${idx}">
        <img src="${esc(cardImageUrl(c.imageBase, 'low'))}" alt="" onerror="this.src='assets/icon.svg?v=3'" loading="lazy" />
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
  const targetMode = state.searchModalTargetMode;
  closeSearchModal();

  if (targetMode === 'rip') {
    await addCatalogCardToRip(card);
    return;
  }

  if (targetQid) {
    const qItem = state.scanQueue.find((q) => q.qid === targetQid);
    if (qItem) {
      const normalized = { ...card, score: 1.0 };
      const existingIdx = qItem.candidates.findIndex((c) => c.id === card.id);
      if (existingIdx >= 0) {
        qItem.candidates[existingIdx] = { ...qItem.candidates[existingIdx], ...normalized, score: 1.0 };
        qItem.selectedIdx = existingIdx;
      } else {
        qItem.candidates.unshift(normalized);
        qItem.selectedIdx = 0;
      }
      qItem.identifyGen = (qItem.identifyGen || 0) + 1;
      if (qItem.cropCanvas) {
        releaseCropCanvas(qItem.cropCanvas);
        qItem.cropCanvas = null;
      }
      qItem.lookAlikeWarning = false;
      qItem.lookAlikeReason = null;
      qItem.cardVerdict = { status: 'confident', label: 'Manual Pick', reason: null };
      qItem.showGuessAnyway = false;
      qItem.pendingModel = false;
      qItem.identifying = false;
      qItem.refinedActive = false;
      qItem.matchConfirmed = false;
      qItem.changingCard = false;
      qItem.userChangedFinish = false;
      qItem.finish = deriveInitialFinishes(card.finishMask, 'holofoil')[0];
      qItem.pricing = null;
      qItem.pricingLoading = true;
      flushQueueRender();
      syncHeaderAndBadges();
      await loadPricingForQueueItem(qItem.qid);
      showToast(`Matched ${card.name} (${card.id})`, 'success');
      return;
    }
  }

  // Add to Review Queue (on Scan tab) or directly to Portfolio (on Portfolio tab)
  if (state.activeTab === 'scan') {
    const qItem = {
      qid: generateUid(),
      identifyGen: 0,
      previewDataUrl: cardImageUrl(card.imageBase, 'low'),
      cropCanvas: null,
      lastScanResult: null,
      cardVerdict: { status: 'confident', label: 'Manual Pick', reason: null },
      showGuessAnyway: false,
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
      finish: deriveInitialFinishes(card.finishMask, 'holofoil')[0],
      condition: 'NM',
      qty: 1,
      pricing: null,
      pricingLoading: true,
      sourceLabel: 'manual',
    };
    state.scanQueue.unshift(qItem);
    flushQueueRender();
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
    try {
      const fallbackFinishes = deriveInitialFinishes(card.finishMask, 'holofoil');
      await addOrMergePortfolioItem({
        cardId: card.id,
        name: card.name,
        localId: card.localId,
        setId: card.setId,
        setName: card.setName,
        setOfficial: card.setOfficial ?? null,
        imageBase: card.imageBase || '',
        finishMask: card.finishMask ?? 0,
        finish: bundle?.defaultFinish || fallbackFinishes[0],
        availableFinishes: bundle?.availableFinishes?.length ? bundle.availableFinishes : fallbackFinishes,
        condition: 'NM',
        qty: 1,
        pricing: bundle,
      });
      await reloadPortfolioAndSnapshot();
      showToast(`Added ${card.name} to Portfolio`, 'success');
    } catch (err) {
      console.warn('[portfolio] Failed to add manual card:', err);
      showToast('Could not add card to Portfolio', 'error');
    }
  }
}

// ── Event Delegation & Wiring ───────────────────────────────────────────────

function wireGlobalEvents() {
  window.addEventListener('pagehide', () => {
    state.camera?.stop();
    releaseFallbackIndex();
  });

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) return;
    releaseFallbackIndex();
    const isNarrowEco = state.settings.ecoMode !== false && typeof window !== 'undefined' && window.innerWidth < 960;
    state.scannerMod?.releaseTransientMemory?.({ includeNumberReader: isNarrowEco })?.catch?.(() => {});
  });

  document.getElementById('liveScanHud')?.addEventListener('click', async (e) => {
    const actEl = e.target.closest('[data-hudaction]');
    if (!actEl) return;
    const action = actEl.getAttribute('data-hudaction');
    const qid = actEl.getAttribute('data-qid');
    if (!qid) return;
    if (action === 'quick-add') {
      await commitQueueItemToPortfolio(qid);
    } else if (action === 'retake-scan') {
      retakeQueueItem(qid);
    } else if (action === 'dismiss') {
      dismissQueueItem(qid);
    } else if (action === 'open-sheet') {
      openScanResultSheet(qid);
    } else if (action === 'jump-review') {
      document.getElementById('scanQueueSection')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } else if (action === 'inspect-3d') {
      const qItem = state.scanQueue.find((q) => q.qid === qid);
      const card = qItem?.candidates?.[qItem.selectedIdx];
      if (!card) return;
      const d = buildMatchedCardViewData(qItem);
      const mod = await loadCard3DViewerMod();
      pauseCameraForModal();
      mod.openCard3DViewer({
        mode: '3d',
        cardName: card.name,
        cardId: card.id,
        serialText: d.serialText,
        setLabel: d.setLabel,
        finish: d.selectedFinish,
        finishLabel: formatFinishLabel(d.selectedFinish),
        priceText: d.heroPriceText !== '—' ? `${d.heroPriceText} (${d.condDef.code})` : '—',
        cardLowUrl: cardImageUrl(card.imageBase, 'low'),
        cardHighUrl: cardImageUrl(card.imageBase, 'high'),
        userPhotoUrl: qItem.previewDataUrl || '',
        onClose: resumeCameraAfterModal,
      });
    }
  });

  // Global USD | CAD Currency Toggle (topbar + Collection + Pack P&L mirrors)
  document.addEventListener('click', (e) => {
    const curBtn = e.target.closest('[data-action="toggle-currency"]');
    if (!curBtn) return;
    toggleDisplayCurrency();
  });

  // 3-Mode Scan Destination Bar
  document.getElementById('scanDestBar')?.addEventListener('click', (e) => {
    const modeBtn = e.target.closest('[data-scan-mode]');
    if (!modeBtn) return;
    setScanMode(modeBtn.getAttribute('data-scan-mode'));
  });

  // Bottom-Right Floating Action Buttons (Collection & Pack P&L -> Scan with pre-selected mode)
  const launchScanForMode = (mode) => {
    if (mode === 'rip' && !getActiveRipSession()) {
      showToast('Create or select a Rip session first', 'warning');
      switchTab('rip');
      return;
    }
    switchTab('scan');
    setScanMode(mode, { navigateIfNoRip: false });
    if (state.camera && !state.camera.active) {
      const rigEl = document.getElementById('bubbleRig');
      if (rigEl) rigEl.dataset.starting = 'true';
      state.camera
        .start()
        .catch(() => {})
        .finally(() => {
          if (rigEl) delete rigEl.dataset.starting;
          syncCameraButtonState();
        });
    }
  };
  document.getElementById('collectionScanFab')?.addEventListener('click', () => launchScanForMode('collection'));
  document.getElementById('ripScanFab')?.addEventListener('click', () => launchScanForMode('rip'));

  // Scan-Complete Bottom Sheet (#scanResultSheet)
  const scanSheetEl = document.getElementById('scanResultSheet');
  scanSheetEl?.addEventListener('click', (e) => {
    if (e.target === scanSheetEl) {
      closeScanResultSheet({ resumeCamera: true });
    }
  });
  document.getElementById('closeScanSheetBtn')?.addEventListener('click', () => {
    closeScanResultSheet({ resumeCamera: true });
  });
  document.getElementById('scanSheetThumbBtn')?.addEventListener('click', async () => {
    const qid = state.reviewSheetQid;
    const qItem = qid ? state.scanQueue.find((q) => q.qid === qid) : null;
    const card = qItem?.candidates?.[qItem.selectedIdx];
    if (!card) return;
    const d = buildMatchedCardViewData(qItem);
    const mod = await loadCard3DViewerMod();
    pauseCameraForModal();
    mod.openCard3DViewer({
      mode: '3d',
      cardName: card.name,
      cardId: card.id,
      serialText: d.serialText,
      setLabel: d.setLabel,
      finish: d.selectedFinish,
      finishLabel: formatFinishLabel(d.selectedFinish),
      priceText: d.heroPriceText !== '—' ? `${d.heroPriceText} (${d.condDef.code})` : '—',
      cardLowUrl: cardImageUrl(card.imageBase, 'low'),
      cardHighUrl: cardImageUrl(card.imageBase, 'high'),
      userPhotoUrl: qItem.previewDataUrl || '',
      onClose: resumeCameraAfterModal,
    });
  });
  document.getElementById('scanSheetFinishSelect')?.addEventListener('change', (e) => {
    const qItem = state.reviewSheetQid ? state.scanQueue.find((q) => q.qid === state.reviewSheetQid) : null;
    if (!qItem) return;
    qItem.finish = e.target.value;
    qItem.userChangedFinish = true;
    flushQueueRender();
    renderScanResultSheet();
  });
  document.getElementById('scanSheetCondSelect')?.addEventListener('change', (e) => {
    const qItem = state.reviewSheetQid ? state.scanQueue.find((q) => q.qid === state.reviewSheetQid) : null;
    if (!qItem) return;
    qItem.condition = e.target.value;
    flushQueueRender();
    renderScanResultSheet();
  });
  const handleScanSheetAction = async (action) => {
    const qid = state.reviewSheetQid;
    if (!qid) {
      closeScanResultSheet({ resumeCamera: true });
      return;
    }
    if (action === 'next') {
      closeScanResultSheet({ resumeCamera: true });
    } else if (action === 'add-collection') {
      await commitQueueItemToPortfolio(qid);
      closeScanResultSheet({ resumeCamera: true });
    } else if (action === 'add-rip') {
      const ok = addQueueItemToRip(qid);
      if (ok) closeScanResultSheet({ resumeCamera: true });
    } else if (action === 'fix') {
      openSearchModal(qid, 'override');
    } else if (action === 'retake') {
      closeScanResultSheet({ resumeCamera: true });
      retakeQueueItem(qid);
    }
  };
  document.getElementById('scanSheetPrimaryBtn')?.addEventListener('click', (e) => {
    handleScanSheetAction(e.currentTarget.dataset.sheetAction || 'next');
  });
  document.getElementById('scanSheetSecondaryBtn')?.addEventListener('click', (e) => {
    handleScanSheetAction(e.currentTarget.dataset.sheetAction || 'add-collection');
  });
  document.getElementById('scanSheetFixBtn')?.addEventListener('click', () => handleScanSheetAction('fix'));
  document.getElementById('scanSheetRetakeBtn')?.addEventListener('click', () => handleScanSheetAction('retake'));

  // Pack / Box P&L Tab Controls (#tab-rip)
  document.getElementById('ripSetSelect')?.addEventListener('change', (e) => {
    const setId = e.target.value;
    const setObj = state.catalogSets.find((s) => s.setId === setId);
    populateRipProducts(setId, setObj?.setName || setId);
  });
  document.getElementById('ripProductSelect')?.addEventListener('change', () => {
    syncRipCostCurrencyDisplay();
  });
  document.getElementById('startRipBtn')?.addEventListener('click', () => startNewRipSession());
  document.getElementById('ripScanPullsBtn')?.addEventListener('click', () => launchScanForMode('rip'));
  document.getElementById('ripManualAddBtn')?.addEventListener('click', () => openSearchModal(null, 'rip'));
  document.getElementById('moveRipToCollectionBtn')?.addEventListener('click', () => moveRipPullsToCollection());
  document.getElementById('deleteActiveRipBtn')?.addEventListener('click', () => {
    const active = getActiveRipSession();
    if (!active) return;
    if (!window.confirm(`Delete rip session "${active.setName || active.setId} · ${active.productName}"?`)) return;
    deleteRipSession(active.ripId);
    state.ripSessions = loadRipSessions();
    state.activeRipId = state.ripSessions[0]?.ripId || null;
    if (!state.activeRipId && state.scanMode === 'rip') state.scanMode = 'check';
    syncHeaderAndBadges();
    renderRipTab();
    showToast('Deleted rip session');
  });
  document.getElementById('ripSessionList')?.addEventListener('click', (e) => {
    const pill = e.target.closest('[data-rip-select]');
    if (!pill) return;
    state.activeRipId = pill.getAttribute('data-rip-select');
    syncHeaderAndBadges();
    renderRipTab();
  });
  const ripPullsList = document.getElementById('ripPullsList');
  ripPullsList?.addEventListener('click', async (e) => {
    const actEl = e.target.closest('[data-ripaction]');
    if (!actEl) return;
    const action = actEl.getAttribute('data-ripaction');
    const pullUid = actEl.getAttribute('data-pull-uid');
    const session = getActiveRipSession();
    if (!session || !pullUid) return;
    if (action === 'delete') {
      const updated = removePullFromRipSession(session, pullUid);
      saveRipSession(updated);
      state.ripSessions = loadRipSessions();
      syncHeaderAndBadges();
      renderRipTab();
    } else if (action === 'inspect-3d') {
      const p = (session.pulls || []).find((r) => r.pullUid === pullUid);
      if (!p) return;
      const val = valuateItem(p, state.settings);
      const unitFallback = Number(p.unitUsd ?? p.marketUsd ?? 0);
      const condMult = state.settings.conditionMultipliers?.[p.condition || 'NM'] ?? 1;
      const dispUsd = val.hasPrice ? val.unitCondAdj : unitFallback * condMult;
      const mod = await loadCard3DViewerMod();
      pauseCameraForModal();
      mod.openCard3DViewer({
        mode: '3d',
        cardName: p.name,
        cardId: p.cardId,
        serialText: formatSerial(p.localId, p.setOfficial),
        setLabel: p.setName || p.setId || '',
        finish: p.finish,
        finishLabel: formatFinishLabel(p.finish),
        priceText: dispUsd > 0 ? `${formatActiveMoney(dispUsd)} (${p.condition || 'NM'})` : '—',
        cardLowUrl: cardImageUrl(p.imageBase || p.imageUrl || '', 'low'),
        cardHighUrl: cardImageUrl(p.imageBase || p.imageUrl || '', 'high'),
        userPhotoUrl: '',
        onClose: resumeCameraAfterModal,
      });
    }
  });
  ripPullsList?.addEventListener('change', (e) => {
    const sel = e.target.closest('[data-ripaction="finish"], [data-ripaction="condition"]');
    if (!sel) return;
    const action = sel.getAttribute('data-ripaction');
    const pullUid = sel.getAttribute('data-pull-uid');
    const session = getActiveRipSession();
    if (!session || !pullUid) return;
    const patch = action === 'finish' ? { finish: sel.value } : { condition: sel.value };
    const updated = updatePullInRipSession(session, pullUid, patch);
    saveRipSession(updated);
    state.ripSessions = loadRipSessions();
    renderRipTab();
  });

  // Navigation tabs (sidebar + mobile bottom nav)
  document.querySelectorAll('[data-tab]').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    if (btn.dataset.tab === 'condition') {
      // Warm-prefetch Condition Lab module on pointer hover/focus so human clicks feel 0ms
      const prefetch = () => {
        loadConditionGuideMod().catch(() => {});
      };
      btn.addEventListener('pointerenter', prefetch, { once: true, passive: true });
      btn.addEventListener('focus', prefetch, { once: true, passive: true });
    }
  });
  document.getElementById('mobileEnginePill')?.addEventListener('click', () => switchTab('settings'));
  document.getElementById('mobileTotalChip')?.addEventListener('click', () => switchTab('portfolio'));

  // Scan Queue Toolbar
  document.getElementById('manualAddScanBtn')?.addEventListener('click', () => openSearchModal(null));
  document.getElementById('addAllHighConfBtn')?.addEventListener('click', commitAllHighConfidence);
  document.getElementById('clearQueueBtn')?.addEventListener('click', () => {
    batchGen += 1;
    for (const q of state.scanQueue) {
      if (q.cropCanvas) {
        releaseCropCanvas(q.cropCanvas);
        q.cropCanvas = null;
      }
    }
    state.scanQueue = [];
    queueCardCache.clear();
    flushQueueRender();
    syncHeaderAndBadges();
  });

  // Scan Queue Event Delegation
  const queueList = document.getElementById('scanQueueList');
  queueList?.addEventListener('click', async (e) => {
    try {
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
        dismissQueueItem(qid);
      } else if (action === 'retake-scan') {
        retakeQueueItem(qid);
      } else if (action === 'use-not-card-guess') {
        qItem.showGuessAnyway = true;
        qItem.cardVerdict = {
          ...(qItem.cardVerdict || {}),
          status: 'best_guess',
          label: 'Best Guess',
          reason: 'Low-confidence visual guess — verify card carefully or retake.',
        };
        qItem.pricingLoading = Boolean(qItem.candidates[qItem.selectedIdx]);
        flushQueueRender();
        if (qItem.candidates[qItem.selectedIdx]) {
          await loadPricingForQueueItem(qid);
        }
      } else if (action === 'select-alt') {
        const altIdx = parseInt(btn.dataset.altIdx, 10);
        if (Number.isInteger(altIdx) && qItem.candidates[altIdx]) {
          qItem.selectedIdx = altIdx;
          qItem.cardVerdict = { status: 'confident', label: 'Manual Pick', reason: null };
          qItem.showGuessAnyway = false;
          qItem.pricing = null;
          qItem.pricingLoading = true;
          qItem.matchConfirmed = false;
          qItem.changingCard = false;
          qItem.userChangedFinish = false;
          qItem.finish = deriveInitialFinishes(qItem.candidates[altIdx].finishMask, 'holofoil')[0];
          flushQueueRender();
          await loadPricingForQueueItem(qid);
        }
      } else if (action === 'confirm-match') {
        qItem.matchConfirmed = true;
        qItem.changingCard = false;
        flushQueueRender();
        showToast('Card match confirmed', 'success');
      } else if (action === 'change-card') {
        qItem.matchConfirmed = false;
        qItem.changingCard = true;
        flushQueueRender();
        const entry = queueCardCache.get(qid);
        const refineBar = entry?.el?.querySelector('[data-refine-bar]');
        if (refineBar) {
          refineBar.classList.add('is-changing-focus');
          refineBar.scrollIntoView({ behavior: 'smooth', block: 'center' });
          const inp = refineBar.querySelector('[data-qaction="refine-serial"]');
          if (inp) setTimeout(() => inp.focus(), 180);
        } else {
          openSearchModal(qid);
        }
      } else if (action === 'inspect-3d' || action === 'inspect-photo') {
        const card = qItem.candidates[qItem.selectedIdx];
        if (!card) return;
        const d = buildMatchedCardViewData(qItem);
        const mod = await loadCard3DViewerMod();
        pauseCameraForModal();
        mod.openCard3DViewer({
          mode: action === 'inspect-photo' ? 'photo' : '3d',
          cardName: card.name,
          cardId: card.id,
          serialText: d.serialText,
          setLabel: d.setLabel,
          finish: d.selectedFinish,
          finishLabel: formatFinishLabel(d.selectedFinish),
          priceText: d.heroPriceText !== '—' ? `${d.heroPriceText} (${d.condDef.code})` : '—',
          cardLowUrl: cardImageUrl(card.imageBase, 'low'),
          cardHighUrl: cardImageUrl(card.imageBase, 'high'),
          userPhotoUrl: qItem.previewDataUrl || '',
          onClose: resumeCameraAfterModal,
        });
      } else if (action === 'override') {
        openSearchModal(qid);
      } else if (action === 'open-sheet') {
        openScanResultSheet(qid);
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
        flushQueueRender();
      } else if (action === 'qty-dec') {
        qItem.qty = Math.max(1, qItem.qty - 1);
        flushQueueRender();
      } else if (action === 'compare-cond') {
        const card = qItem.candidates[qItem.selectedIdx];
        try {
          const mod = await loadConditionGuideMod();
          mod.openConditionComparator({
            userPhotoDataUrl: qItem.previewDataUrl,
            cardName: card?.name || 'Scanned Card',
            currentTier: qItem.condition,
            card: card ? labCard(card, qItem.finish) : null,
            onSelect: (tierCode) => {
              try {
                qItem.condition = tierCode;
                flushQueueRender();
              } catch (err) {
                console.warn('[queue] Condition select failed:', err);
              }
            },
          });
        } catch (err) {
          console.error('[app] Could not open Condition Comparator:', err);
          showToast('Could not open Condition Comparator', 'error');
        }
      } else if (action === 'add-to-portfolio') {
        await commitQueueItemToPortfolio(qid);
      }
    } catch (err) {
      console.warn('[queue] Action failed:', err);
      showToast('Queue action failed', 'error');
    }
  });

  queueList?.addEventListener('change', async (e) => {
    try {
      const sel = e.target.closest('[data-qaction="change-finish"]');
      if (sel) {
        const qItem = state.scanQueue.find((q) => q.qid === sel.dataset.qid);
        if (!qItem) return;
        qItem.finish = sel.value;
        qItem.userChangedFinish = true;
        flushQueueRender();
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
    } catch (err) {
      console.warn('[queue] Change handler failed:', err);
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
    try {
      const qid = serialInput.dataset.qid;
      const qItem = state.scanQueue.find((q) => q.qid === qid);
      if (!qItem) return;
      qItem.refineSerial = serialInput.value;
      await applyRefineToQueueItem(qid);
    } catch (err) {
      console.warn('[queue] Refine keydown failed:', err);
    }
  });

  // Portfolio Controls
  const mobileControlsToggle = document.getElementById('mobileControlsToggle');
  const controlsPanel = mobileControlsToggle?.closest('.controls-panel');
  if (mobileControlsToggle && controlsPanel) {
    const mobileMq = window.matchMedia?.('(max-width: 899px)');
    const applyResponsiveCollapse = (isMobile) => {
      controlsPanel.classList.toggle('is-sources-collapsed', Boolean(isMobile));
      syncMobileControlsToggle();
    };
    applyResponsiveCollapse(mobileMq ? mobileMq.matches : true);
    mobileMq?.addEventListener?.('change', (ev) => applyResponsiveCollapse(ev.matches));
    mobileControlsToggle.addEventListener('click', () => {
      controlsPanel.classList.toggle('is-sources-collapsed');
      syncMobileControlsToggle();
    });
  }

  document.getElementById('portfolioBasisSelect')?.addEventListener('change', async (e) => {
    try {
      state.settings.basisMode = e.target.value;
      invalidateValuationCache();
      await saveSettings(state.settings);
      syncHeaderAndBadges();
      flushPortfolioRender({ header: true, list: true });
      scheduleQueueRender();
    } catch (err) {
      console.warn('[portfolio] Failed to save basis mode:', err);
      showToast('Could not save valuation basis', 'error');
    }
  });

  document.getElementById('portfolioPlatformPills')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-platform-toggle]');
    if (!btn) return;
    try {
      const key = btn.dataset.platformToggle;
      const cur = Boolean(state.settings.activePlatforms[key]);
      const activeCount = Object.values(state.settings.activePlatforms).filter(Boolean).length;
      if (cur && activeCount <= 1) {
        showToast('Keep at least one price source enabled', 'warning');
        return;
      }
      state.settings.activePlatforms[key] = !cur;
      invalidateValuationCache();
      await saveSettings(state.settings);
      syncHeaderAndBadges();
      flushPortfolioRender({ header: true, list: true });
      scheduleQueueRender();
    } catch (err) {
      console.warn('[portfolio] Failed to update price source:', err);
      showToast('Could not update price source', 'error');
    }
  });

  document.getElementById('portfolioPresetPills')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-preset-select]');
    if (!btn) return;
    try {
      state.settings.activePresetId = btn.dataset.presetSelect;
      invalidateValuationCache();
      await saveSettings(state.settings);
      flushPortfolioRender({ header: true, list: true });
    } catch (err) {
      console.warn('[portfolio] Failed to save payout preset:', err);
      showToast('Could not save payout preset', 'error');
    }
  });

  document.getElementById('portfolioSearchInput')?.addEventListener('input', (e) => {
    state.filters.query = e.target.value;
    flushPortfolioRender({ header: false, list: true });
  });

  document.getElementById('portfolioCondFilter')?.addEventListener('change', (e) => {
    state.filters.condition = e.target.value;
    flushPortfolioRender({ header: false, list: true });
  });

  document.getElementById('portfolioSortSelect')?.addEventListener('change', (e) => {
    state.filters.sortBy = e.target.value;
    flushPortfolioRender({ header: false, list: true });
  });

  document.getElementById('portfolioSortDirBtn')?.addEventListener('click', (e) => {
    state.filters.sortDir = state.filters.sortDir === 'desc' ? 'asc' : 'desc';
    e.currentTarget.textContent = state.filters.sortDir === 'desc' ? '↓' : '↑';
    flushPortfolioRender({ header: false, list: true });
  });

  document.getElementById('portfolioSpreadOnlyCheck')?.addEventListener('change', (e) => {
    state.filters.onlyWarnings = e.target.checked;
    flushPortfolioRender({ header: false, list: true });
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
    showToast('Exported CSV', 'success');
  });

  document.getElementById('exportJsonBtn')?.addEventListener('click', async () => {
    try {
      const json = await exportPortfolioJSON(DEFAULT_SETTINGS);
      const stamp = new Date().toISOString().slice(0, 10);
      downloadFile(`pokevault-backup-${stamp}.json`, json, 'application/json');
      showToast('Downloaded JSON backup', 'success');
    } catch (err) {
      console.warn('[backup] Export failed:', err);
      showToast('Could not export JSON backup', 'error');
    }
  });

  const importInput = document.getElementById('importJsonInput');
  document.getElementById('importJsonBtn')?.addEventListener('click', () => importInput?.click());
  importInput?.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      if (file.size > 25 * 1024 * 1024) {
        showToast('Backup file exceeds 25 MB limit', 'error');
        return;
      }
      const text = await file.text();
      let parsed;
      try {
        parsed = JSON.parse(text);
      } catch {
        throw new Error('File is not valid JSON');
      }
      if (!parsed || typeof parsed !== 'object' || !Array.isArray(parsed.portfolio)) {
        throw new Error('Invalid backup JSON: missing portfolio array');
      }
      const merge = state.portfolio.length > 0 && window.confirm('Merge into existing portfolio? Click Cancel to replace.');
      const res = await importPortfolioJSON(text, { merge });
      state.settings = await loadSettings(DEFAULT_SETTINGS);
      portfolioRowCache.clear();
      _lastSparklineKey = '';
      _settingsRenderedSig = '';
      invalidateValuationCache();
      await reloadPortfolioAndSnapshot();
      scheduleQueueRender();
      showToast(`Imported ${res.importedCount} ${res.importedCount === 1 ? 'card' : 'cards'}`, 'success');
    } catch (err) {
      showToast(`Import failed: ${err?.message || 'invalid JSON'}`, 'error');
    } finally {
      importInput.value = '';
    }
  });

  // Portfolio View Toggle (List vs Binder Grid)
  document.getElementById('portfolioViewToggle')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-view-mode]');
    if (!btn) return;
    const next = btn.dataset.viewMode === 'grid' ? 'grid' : 'list';
    applyPortfolioViewMode(next);
    try {
      localStorage.setItem('pv_portfolio_view_v1', next);
    } catch {
      // ignore private-mode quota errors
    }
  });

  // Portfolio List Event Delegation
  const pfList = document.getElementById('portfolioList');
  pfList?.addEventListener('click', async (e) => {
    try {
      if (e.target.closest('[data-action="go-scan"]')) {
        switchTab('scan');
        return;
      }
      if (e.target.closest('[data-action="open-manual-add"]')) {
        openSearchModal(null);
        return;
      }
      // Never hijack taps on interactive inline controls (+, -, delete, refresh, selects, links)
      if (e.target.closest('button, select, input, a, label')) {
        const btnOnly = e.target.closest('button[data-pfaction]');
        if (!btnOnly) return;
      }
      const btn = e.target.closest('[data-pfaction]');
      if (!btn) return;
      const action = btn.dataset.pfaction;
      const uid = btn.dataset.uid;
      const item = state.portfolio.find((p) => p.uid === uid);
      if (!item) return;

      const curQty = Math.max(1, Math.trunc(Number(item.qty)) || 1);

      if (action === 'inspect-3d') {
        const val = valuateItem(item, state.settings);
        const mod = await loadCard3DViewerMod();
        pauseCameraForModal();
        mod.openCard3DViewer({
          mode: '3d',
          cardName: item.name,
          cardId: item.cardId,
          serialText: formatSerial(item.localId, item.setOfficial),
          setLabel: item.setName || item.setId || '',
          finish: item.finish,
          finishLabel: formatFinishLabel(item.finish),
          priceText: val.hasPrice ? `${formatActiveMoney(val.totalCondAdj)} (${item.condition})` : '—',
          cardLowUrl: cardImageUrl(item.imageBase, 'low'),
          cardHighUrl: cardImageUrl(item.imageBase, 'high'),
          userPhotoUrl: '',
          onClose: resumeCameraAfterModal,
        });
      } else if (action === 'qty-inc') {
        await savePortfolioItem({ ...item, qty: curQty + 1 });
        await reloadPortfolioAndSnapshot();
      } else if (action === 'qty-dec') {
        if (curQty <= 1) {
          if (window.confirm(`Remove ${item.name} from portfolio?`)) {
            await deletePortfolioItem(uid);
            portfolioRowCache.delete(uid);
            await reloadPortfolioAndSnapshot();
          }
        } else {
          await savePortfolioItem({ ...item, qty: curQty - 1 });
          await reloadPortfolioAndSnapshot();
        }
      } else if (action === 'compare-cond') {
        try {
          const mod = await loadConditionGuideMod();
          mod.openConditionComparator({
            userPhotoDataUrl: cardImageUrl(item.imageBase, 'high'),
            cardName: item.name,
            currentTier: item.condition,
            card: labCard({ ...item, id: item.cardId }),
            onSelect: async (tierCode) => {
              try {
                const live = state.portfolio.find((p) => p.uid === uid) || item;
                await savePortfolioItem({ ...live, condition: tierCode });
                await reloadPortfolioAndSnapshot();
                showToast(`Updated ${live.name} to ${tierCode}`, 'success');
              } catch (err) {
                console.warn('[portfolio] Failed to save condition:', err);
                showToast('Could not update card condition', 'error');
              }
            },
          });
        } catch (err) {
          console.error('[app] Could not open Condition Comparator:', err);
          showToast('Could not open Condition Comparator', 'error');
        }
      } else if (action === 'refresh') {
        showToast(`Refreshing ${item.name}…`);
        try {
          const bundle = await fetchCardPricing(
            {
              id: item.cardId,
              name: item.name,
              localId: item.localId,
              setName: item.setName,
              finishMask: item.finishMask ?? 0,
            },
            { forceRefresh: true }
          );
          const live = state.portfolio.find((p) => p.uid === uid);
          if (live) {
            const nextFinishes = bundle.availableFinishes?.length ? bundle.availableFinishes : live.availableFinishes;
            const nextFinish =
              Array.isArray(nextFinishes) && nextFinishes.length > 0 && !nextFinishes.includes(live.finish)
                ? resolvePricingFinish(live.finish, nextFinishes) || bundle.defaultFinish || nextFinishes[0]
                : live.finish;
            await savePortfolioItem({
              ...live,
              finishMask: live.finishMask ?? 0,
              finish: nextFinish,
              pricing: bundle,
              availableFinishes: nextFinishes,
            });
            await reloadPortfolioAndSnapshot();
          }
          showToast(`Updated ${item.name}`, 'success');
        } catch {
          showToast(`Could not refresh ${item.name}`, 'error');
        }
      } else if (action === 'delete') {
        const removedCopy = { ...item };
        await deletePortfolioItem(uid);
        portfolioRowCache.delete(uid);
        await reloadPortfolioAndSnapshot();
        showToast(`Removed ${removedCopy.name}`, 'info', 5000, {
          label: 'Undo',
          onClick: async () => {
            await savePortfolioItem(removedCopy);
            await reloadPortfolioAndSnapshot();
            showToast(`Restored ${removedCopy.name}`, 'success');
          },
        });
      }
    } catch (err) {
      console.warn('[portfolio] Item action failed:', err);
      showToast('Could not update portfolio item', 'error');
    }
  });

  pfList?.addEventListener('change', async (e) => {
    const sel = e.target.closest('[data-pfaction="finish"]');
    if (!sel) return;
    try {
      const item = state.portfolio.find((p) => p.uid === sel.dataset.uid);
      if (!item) return;
      await savePortfolioItem({ ...item, finish: sel.value });
      await reloadPortfolioAndSnapshot();
    } catch (err) {
      console.warn('[portfolio] Finish update failed:', err);
      showToast('Could not update card finish', 'error');
    }
  });

  // Settings & Benchmarks Events
  document.getElementById('settingsBenchmarksDrawer')?.addEventListener('toggle', (e) => {
    if (e.currentTarget.open) {
      renderBenchmarksSection();
    }
  });
  document.getElementById('reloadBenchmarksBtn')?.addEventListener('click', () => {
    renderBenchmarksSection({ force: true });
  });

  document.getElementById('settingsUseOcrCheck')?.addEventListener('change', async (e) => {
    try {
      state.settings.useOcr = e.target.checked;
      await saveSettings(state.settings);
      if (!e.target.checked) {
        import('./ocr-parser.js?v=13')
          .then((mod) => mod.terminateOcrWorker?.())
          .catch(() => {});
      }
    } catch (err) {
      console.warn('[settings] Failed to save OCR preference:', err);
      showToast('Could not save OCR setting', 'error');
    }
  });

  document.getElementById('settingsEcoModeCheck')?.addEventListener('change', async (e) => {
    try {
      state.settings.ecoMode = e.target.checked;
      state.camera?.setEcoMode(e.target.checked);
      await saveSettings(state.settings);
      showToast(e.target.checked ? 'Cool & Battery Saver ON' : 'Cool & Battery Saver OFF');
    } catch (err) {
      console.warn('[settings] Failed to save eco mode:', err);
      showToast('Could not save battery saver setting', 'error');
    }
  });

  document.getElementById('settingsSoundCheck')?.addEventListener('change', async (e) => {
    try {
      state.settings.soundEffects = e.target.checked;
      state.camera?.setSoundEnabled(e.target.checked);
      await saveSettings(state.settings);
      showToast(e.target.checked ? 'Capture sound ON' : 'Capture sound muted');
    } catch (err) {
      console.warn('[settings] Failed to save sound setting:', err);
      showToast('Could not save sound setting', 'error');
    }
  });

  document.getElementById('settingsRapidStackCheck')?.addEventListener('change', async (e) => {
    try {
      state.settings.rapidStackMode = e.target.checked;
      await saveSettings(state.settings);
      showToast(
        e.target.checked ? 'Rapid Stack Mode ON (pop-up skipped)' : 'Rapid Stack Mode OFF'
      );
    } catch (err) {
      console.warn('[settings] Failed to save rapid stack mode:', err);
      showToast('Could not save rapid stack mode', 'error');
    }
  });

  document.getElementById('settingsCurrencySelect')?.addEventListener('change', (e) => {
    setDisplayCurrency(e.target.value);
  });

  document.getElementById('preloadModelBtn')?.addEventListener('click', async () => {
    const btn = document.getElementById('preloadModelBtn');
    const statusText = document.getElementById('preloadStatusText');
    if (!state.scannerMod?.initScanner) {
      showToast('Scanner engine loading…', 'warning');
      return;
    }
    btn.disabled = true;
    statusText.textContent = 'Loading vision model…';
    try {
      const res = await state.scannerMod.initScanner((info) => {
        updateEngineUI(info);
        statusText.textContent = info.message || 'Loading…';
      });
      const modSt = state.scannerMod.getScannerStatus?.() || {};
      if (res?.modelReady || modSt.modelReady) {
        statusText.textContent = 'Vision model ready.';
        showToast('Vision model ready', 'success');
      } else if (modSt.modelLoading) {
        statusText.textContent = 'Downloading vision model in background…';
      } else {
        statusText.textContent = 'Model unavailable offline — using fast mode.';
        showToast('Model unavailable offline — using fast mode', 'warning');
      }
    } catch (err) {
      statusText.textContent = `Preload failed: ${err?.message || 'error'}`;
      showToast('Model preload failed', 'error');
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById('conditionMultipliersEditor')?.addEventListener('change', async (e) => {
    const input = e.target.closest('[data-mult-code]');
    if (!input) return;
    try {
      const code = input.dataset.multCode;
      const pct = Math.max(5, Math.min(150, Number(input.value) || 100));
      input.value = String(pct);
      state.settings.conditionMultipliers[code] = pct / 100;
      invalidateValuationCache();
      _settingsRenderedSig = `${_valuationRev}|${state.settings.useOcr}`;
      await saveSettings(state.settings);
      syncHeaderAndBadges();
      scheduleQueueRender();
      showToast(`${code} multiplier: ${pct}%`);
    } catch (err) {
      console.warn('[settings] Failed to save condition multiplier:', err);
      showToast('Could not save multiplier', 'error');
    }
  });

  document.getElementById('resetMultipliersBtn')?.addEventListener('click', async () => {
    try {
      state.settings.conditionMultipliers = structuredClone(DEFAULT_SETTINGS.conditionMultipliers);
      invalidateValuationCache();
      await saveSettings(state.settings);
      renderSettingsTab(true);
      syncHeaderAndBadges();
      scheduleQueueRender();
      showToast('Multipliers reset');
    } catch (err) {
      console.warn('[settings] Failed to reset multipliers:', err);
      showToast('Could not reset multipliers', 'error');
    }
  });

  document.getElementById('presetsEditor')?.addEventListener('change', async (e) => {
    const rateIn = e.target.closest('[data-preset-rate]');
    const feeIn = e.target.closest('[data-preset-fee]');
    const tierMax = e.target.closest('[data-tier-max]');
    const tierRate = e.target.closest('[data-tier-rate]');

    try {
      if (rateIn) {
        const id = rateIn.dataset.presetRate;
        const clampedRate = Math.max(0.01, Math.min(1, (Number(rateIn.value) || 0) / 100));
        state.settings.presets[id].rate = clampedRate;
        rateIn.value = String(Math.round(clampedRate * 100));
      } else if (feeIn) {
        const id = feeIn.dataset.presetFee;
        const clampedFee = Math.max(0, Number(feeIn.value) || 0);
        state.settings.presets[id].flatFee = clampedFee;
        feeIn.value = String(clampedFee);
      } else if (tierMax) {
        const idx = parseInt(tierMax.dataset.tierMax, 10);
        const tiers = state.settings.presets.tiered_wholesaler.tiers;
        const prev = idx > 0 ? tiers[idx - 1] : null;
        const next = idx + 1 < tiers.length ? tiers[idx + 1] : null;
        const minBound = (prev && Number.isFinite(Number(prev.max)) ? Number(prev.max) : 0) + 1;
        const maxBound = (next && next.max != null && Number.isFinite(Number(next.max)) ? Number(next.max) : 10000) - 1;
        const parsedVal = Number(tierMax.value);
        const clampedMax = Math.max(minBound, Math.min(maxBound, Number.isFinite(parsedVal) ? parsedVal : minBound));
        tiers[idx].max = clampedMax;
        tierMax.value = String(clampedMax);

        // Update tier range labels in-place without rebuilding DOM or wiping input focus
        const presetsHost = document.getElementById('presetsEditor');
        if (presetsHost) {
          tiers.forEach((t, i) => {
            const lblEl = presetsHost.querySelector(`[data-tier-label="${i}"]`);
            if (!lblEl) return;
            const isLast = i === tiers.length - 1;
            const curM = Number.isFinite(Number(t.max)) ? Number(t.max) : 0;
            const prevM = i > 0 && Number.isFinite(Number(tiers[i - 1].max)) ? Number(tiers[i - 1].max) : 0;
            const nextLabel = i === 0 ? `Under $${curM} USD` : isLast ? `$${prevM}+ USD` : `$${prevM}–$${curM} USD`;
            setTextIfChanged(lblEl, nextLabel);
          });
        }
      } else if (tierRate) {
        const idx = parseInt(tierRate.dataset.tierRate, 10);
        const clampedRate = Math.max(0.01, Math.min(1, (Number(tierRate.value) || 0) / 100));
        state.settings.presets.tiered_wholesaler.tiers[idx].rate = clampedRate;
        tierRate.value = String(Math.round(clampedRate * 100));
      } else {
        return;
      }
      invalidateValuationCache();
      _settingsRenderedSig = `${_valuationRev}|${state.settings.useOcr}`;
      await saveSettings(state.settings);
      syncHeaderAndBadges();
      scheduleQueueRender();
    } catch (err) {
      console.warn('[settings] Failed to save payout preset:', err);
      showToast('Could not save payout preset', 'error');
    }
  });

  document.getElementById('resetPresetsBtn')?.addEventListener('click', async () => {
    try {
      state.settings.presets = structuredClone(DEFAULT_SETTINGS.presets);
      invalidateValuationCache();
      await saveSettings(state.settings);
      renderSettingsTab(true);
      syncHeaderAndBadges();
      scheduleQueueRender();
      showToast('Presets reset');
    } catch (err) {
      console.warn('[settings] Failed to reset presets:', err);
      showToast('Could not reset presets', 'error');
    }
  });

  document.getElementById('settingsPlatformCheckboxes')?.addEventListener('change', async (e) => {
    const cb = e.target.closest('[data-settings-platform]');
    if (!cb) return;
    try {
      const key = cb.dataset.settingsPlatform;
      const next = { ...state.settings.activePlatforms, [key]: cb.checked };
      if (!Object.values(next).some(Boolean)) {
        cb.checked = true;
        showToast('Keep at least one price source enabled', 'warning');
        return;
      }
      state.settings.activePlatforms = next;
      invalidateValuationCache();
      await saveSettings(state.settings);
      syncHeaderAndBadges();
      scheduleQueueRender();
    } catch (err) {
      console.warn('[settings] Failed to save platform settings:', err);
      showToast('Could not save price sources', 'error');
    }
  });

  // JustTCG local-only API key
  document.getElementById('toggleJustTcgVisBtn')?.addEventListener('click', (e) => {
    const inp = document.getElementById('justTcgKeyInput');
    if (!inp) return;
    const show = inp.type === 'password';
    inp.type = show ? 'text' : 'password';
    e.currentTarget.textContent = show ? 'Hide' : 'Show';
    e.currentTarget.setAttribute('aria-pressed', String(show));
  });

  document.getElementById('saveJustTcgKeyBtn')?.addEventListener('click', () => {
    const inp = document.getElementById('justTcgKeyInput');
    setJustTcgApiKey(inp?.value || '');
    showToast(inp?.value?.trim() ? 'Saved JustTCG key locally' : 'Cleared JustTCG key', 'success');
  });

  document.getElementById('clearJustTcgKeyBtn')?.addEventListener('click', () => {
    const inp = document.getElementById('justTcgKeyInput');
    if (inp) inp.value = '';
    setJustTcgApiKey('');
    showToast('Cleared JustTCG key');
  });

  // Optional Free Gemini local-only API key
  document.getElementById('toggleGeminiVisBtn')?.addEventListener('click', (e) => {
    const inp = document.getElementById('geminiKeyInput');
    if (!inp) return;
    const show = inp.type === 'password';
    inp.type = show ? 'text' : 'password';
    e.currentTarget.textContent = show ? 'Hide' : 'Show';
    e.currentTarget.setAttribute('aria-pressed', String(show));
  });

  document.getElementById('saveGeminiKeyBtn')?.addEventListener('click', () => {
    const inp = document.getElementById('geminiKeyInput');
    setGeminiApiKey(inp?.value || '');
    scheduleQueueRender();
    showToast(inp?.value?.trim() ? 'Saved Gemini key locally' : 'Cleared Gemini key', 'success');
  });

  document.getElementById('clearGeminiKeyBtn')?.addEventListener('click', () => {
    const inp = document.getElementById('geminiKeyInput');
    if (inp) inp.value = '';
    setGeminiApiKey('');
    scheduleQueueRender();
    showToast('Cleared Gemini key');
  });

  // Maintenance
  document.getElementById('clearPriceCacheBtn')?.addEventListener('click', async () => {
    try {
      await clearPriceCache();
      releaseFallbackIndex();
      showToast('Cleared price cache', 'success');
    } catch (err) {
      console.warn('[storage] Clear price cache failed:', err);
      showToast('Could not clear price cache', 'error');
    }
  });

  document.getElementById('clearSnapshotsBtn')?.addEventListener('click', async () => {
    try {
      await clearSnapshots();
      state.snapshots = [];
      _lastSparklineKey = '';
      syncHeaderAndBadges();
      showToast('Cleared value history', 'success');
    } catch (err) {
      console.warn('[storage] Clear snapshots failed:', err);
      showToast('Could not clear value history', 'error');
    }
  });

  document.getElementById('resetAllDataBtn')?.addEventListener('click', async () => {
    if (!window.confirm('Erase all local portfolio items, price cache, history, and settings?')) return;
    try {
      batchGen += 1;
      for (const q of state.scanQueue) {
        if (q.cropCanvas) {
          releaseCropCanvas(q.cropCanvas);
          q.cropCanvas = null;
        }
      }
      await resetAllData();
      clearRipSessions();
      releaseFallbackIndex();
      if (typeof caches !== 'undefined' && typeof caches.delete === 'function') {
        await caches.delete('pokevault-img-v1').catch(() => {});
      }
      setJustTcgApiKey('');
      setGeminiApiKey('');
      state.settings = structuredClone(DEFAULT_SETTINGS);
      state.portfolio = [];
      state.snapshots = [];
      state.scanQueue = [];
      state.ripSessions = [];
      state.activeRipId = null;
      state.scanMode = 'check';
      queueCardCache.clear();
      portfolioRowCache.clear();
      _lastSparklineKey = '';
      invalidateValuationCache();
      syncHeaderAndBadges();
      flushQueueRender();
      if (state.activeTab === 'rip') renderRipTab();
      renderSettingsTab(true);
      showToast('All local data cleared', 'warning');
    } catch (err) {
      console.warn('[storage] Reset all data failed:', err);
      showToast('Could not reset local data', 'error');
    }
  });

  // Search Modal Events
  document.getElementById('closeSearchModalBtn')?.addEventListener('click', closeSearchModal);
  document.getElementById('searchModal')?.addEventListener('click', (e) => {
    if (e.target.id === 'searchModal') closeSearchModal();
  });
  document.addEventListener('keydown', (e) => {
    const modal = document.getElementById('searchModal');
    if (modal && !modal.hidden) {
      if (e.key === 'Escape') {
        e.preventDefault();
        closeSearchModal();
        return;
      }
      if (e.key === 'Tab') {
        const focusables = Array.from(modal.querySelectorAll(MODAL_FOCUSABLE_SELECTOR)).filter(
          (el) => el.offsetParent !== null
        );
        if (!focusables.length) {
          e.preventDefault();
          return;
        }
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey) {
          if (document.activeElement === first || !modal.contains(document.activeElement)) {
            e.preventDefault();
            last.focus();
          }
        } else if (document.activeElement === last || !modal.contains(document.activeElement)) {
          e.preventDefault();
          first.focus();
        }
      }
      return;
    }
    const sheet = document.getElementById('scanResultSheet');
    if (sheet && !sheet.hidden && e.key === 'Escape') {
      e.preventDefault();
      closeScanResultSheet({ resumeCamera: true });
    }
  });

  const searchInput = document.getElementById('catalogSearchInput');
  searchInput?.addEventListener('input', (e) => runCatalogSearch(e.target.value));
  searchInput?.addEventListener('keydown', async (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      try {
        const resultsEl = document.getElementById('catalogSearchResults');
        if (resultsEl?._matches?.length) {
          await applyPickedCatalogCard(resultsEl._matches[0]);
        } else {
          await lookupDirectTcgdexId(searchInput.value);
        }
      } catch (err) {
        console.warn('[search] Enter submit failed:', err);
        showToast('Search lookup failed', 'error');
      }
    }
  });

  document.getElementById('directIdLookupBtn')?.addEventListener('click', async () => {
    try {
      await lookupDirectTcgdexId(searchInput?.value || '');
    } catch (err) {
      console.warn('[search] Direct ID lookup failed:', err);
      showToast('Direct ID lookup failed', 'error');
    }
  });

  document.getElementById('catalogSearchResults')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-pick-idx]');
    if (!btn) return;
    try {
      const idx = parseInt(btn.dataset.pickIdx, 10);
      const list = e.currentTarget._matches || [];
      if (list[idx]) {
        await applyPickedCatalogCard(list[idx]);
      }
    } catch (err) {
      console.warn('[search] Pick card failed:', err);
      showToast('Could not select card', 'error');
    }
  });
}

// ── Bootstrapping (Parallel IDB + Lazy Tab Hydration) ───────────────────────

async function bootstrap() {
  window.__pokevaultAppBooted = true;
  try {
    registerServiceWorker();

    // Wire controls & paint initial Scan shell immediately (zero wait on IDB or lazy tabs)
    try {
      const savedView = localStorage.getItem('pv_portfolio_view_v1');
      if (savedView === 'grid' || savedView === 'list') {
        state.portfolioViewMode = savedView;
      }
    } catch {
      // ignore
    }
    applyPortfolioViewMode(state.portfolioViewMode);
    initCameraAndInputs();
    wireGlobalEvents();
    flushQueueRender();

    // Restore saved rip sessions synchronously from localStorage
    state.ripSessions = loadRipSessions();
    state.activeRipId = state.ripSessions[0]?.ripId || null;

    // Stage scanner engine boot after first paint + macrotask so first-tap latency stays < 16 ms
    requestAnimationFrame(() => setTimeout(bootScannerEngine, 0));

    // Kick off non-blocking FX rate fetch (EUR->USD & USD->CAD) while IndexedDB hydrates in parallel
    const fxPromise = getFxRates()
      .then((rates) => {
        if (!rates) return null;
        if (Number.isFinite(rates.eurToUsd)) state.eurToUsd = rates.eurToUsd;
        return rates;
      })
      .catch(() => null);

    const [loadedSettings, loadedPortfolio, loadedSnapshots] = await Promise.all([
      loadSettings(DEFAULT_SETTINGS),
      getPortfolioItems(),
      getSnapshots(),
    ]);

    state.settings = loadedSettings;
    const cachedCad = getCachedUsdToCadRate();
    if (Number.isFinite(cachedCad) && cachedCad > 0.8 && cachedCad < 2.5) {
      state.settings.usdToCad = cachedCad;
    }
    state.portfolio = loadedPortfolio;
    state.snapshots = loadedSnapshots;
    invalidateValuationCache();

    // Sync persisted camera preferences once settings resolve
    syncAutoCaptureUI(Boolean(state.settings.autoCapture));
    state.camera?.setAutoCapture(Boolean(state.settings.autoCapture));
    state.camera?.setEcoMode(state.settings.ecoMode !== false);
    state.camera?.setSoundEnabled(state.settings.soundEffects !== false);

    syncHeaderAndBadges();
    if (state.activeTab === 'portfolio') {
      flushPortfolioRender({ header: true, list: true });
    } else if (state.activeTab === 'rip') {
      renderRipTab();
    } else if (state.activeTab === 'settings') {
      renderSettingsTab(true);
    }

    // Apply live FX update non-blockingly when it resolves
    fxPromise.then(async (rates) => {
      if (!rates) return;
      const prevCad = Number(state.settings.usdToCad || 1.39);
      const nextCad = Number(rates.usdToCad);
      if (Number.isFinite(nextCad) && nextCad > 0.8 && nextCad < 2.5) {
        state.settings.usdToCad = nextCad;
        if (!rates.isFallback && Math.abs(nextCad - prevCad) > 0.001) {
          saveSettings(state.settings).catch(() => {});
        }
      }
      invalidateValuationCache();
      syncHeaderAndBadges();
      scheduleQueueRender();
      if (state.reviewSheetQid) renderScanResultSheet();
      if (state.activeTab === 'settings') renderSettingsTab();
      if (state.activeTab === 'portfolio') flushPortfolioRender({ header: true, list: getActiveCurrency() === 'CAD' });
      if (state.activeTab === 'rip') {
        syncRipCostCurrencyDisplay();
        renderRipTab();
      }
    });
  } catch (err) {
    console.error('[app] Bootstrap failed:', err);
    showToast('Could not restore local data — running in session mode', 'error', 4500);
  }
}

bootstrap();
