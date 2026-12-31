/**
 * Browser-side Pokémon Card Scanner Engine — PokéVault V2 Multi-Domain Vision + OCR (pure ES6, zero-build).
 *
 * Implements CONTRACTS.md verbatim + 100% dual-parity with ml/recognizer.py & ml/fusion_config.json v4.0.0:
 *   - initScanner(onProgress)
 *   - getScannerStatus()
 *   - searchCatalog(query, limit)
 *   - detectCardsInImage(source, options)
 *   - identifyCard(cropCanvas, options)
 *
 * V2 Features:
 *   - Native DecompressionStream('gzip') decompression of V2 multi-domain assets:
 *       embeddings-int8.bin.gz (384-D sharp CLS), embeddings-blur-int8.bin.gz (384-D blur CLS+0.60*PatchMean),
 *       spatial-layout-int8.bin.gz (366-D blur-immune spatial layout), phash-index.bin.gz (28B), cards-meta.json.gz
 *   - Low-RAM typed arrays (~26 MB total in browser) + IndexedDB persistence keyed by manifest version 2.0.0
 *   - Single DINOv2-small forward pass extracts q_cls, q_patch, and q_blur = L2Norm(q_cls + 0.60 * q_patch)
 *   - Bit-exact JS mirror of ml/spatial_layout.py (exact integer box-bins, per_channel_chroma, artWeight=0.85)
 *   - Per-query z-score calibration + sharpness-adaptive multi-domain fusion + smooth sigmoid calibration
 *   - Image quality assessment (measureImageQuality), gentle enhancement (enhanceForRecognition),
 *     blurry-crop OCR suppression (isBlurry), 88% center-crop TTA, and _ringCrop fallback view selection
 */

import {
  CANONICAL_W,
  CANONICAL_H,
  detectCardsInCanvas,
  sourceToCanvas,
} from './quad-detector.js';
import {
  measureImageQuality,
  enhanceForRecognition,
} from './image-enhance.js';
import {
  normalizeAlnum,
  parseSerialText,
  stripLeadingZeros,
  runCardOcr,
  scoreOcrName,
  scoreOcrSerial,
} from './ocr-parser.js';
import {
  initNumberReader,
  isNumberReaderReady,
  readCardNumberAndFit,
} from './number-reader.js';
import { verifyCandidates } from './card-verifier.js';
import { detectCardMarks } from './card-marks.js';

const TRANSFORMERS_CDN_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.2/dist/transformers.min.js';
const IDB_NAME = 'pokemon-card-scanner-index';
const IDB_VERSION = 1;
const IDB_STORE = 'blobs';

// Mirrors ml/fusion_config.json v6.0.0 identically
const FUSION_CONFIG = {
  version: '6.0.0',
  dinov2InputSize: 224,
  imagenetMean: [0.485, 0.456, 0.406],
  imagenetStd: [0.229, 0.224, 0.225],
  excludePocketByDefault: true,
  v2: {
    patchTokenStart: 1,
    patchMeanAlpha: 0.60,
    blurrySharpnessThreshold: 48.0,
    sharpRampLow: 20.0,
    sharpRampHigh: 62.0,
    crispSharpnessLow: 65.0,
    crispSharpnessHigh: 95.0,
    domainWeightsSharp: { sharp: 0.60, blur: 0.24, spatial: 0.16 },
    domainWeightsCrisp: { sharp: 0.64, blur: 0.22, spatial: 0.14 },
    domainWeightsBlurry: { sharp: 0.12, blur: 0.48, spatial: 0.40 },
    spatialConfLow: 0.38,
    spatialConfHigh: 0.72,
    spatialConfMin: 0.12,
    spatialZFloor: -0.5,
    discordantBlurLag: 1.6,
    discordantBlurDamp: 0.30,
    discordantSpatialLag: 1.6,
    discordantSpatialDamp: 0.25,
    zSigmoidMid: 3.0,
    zSigmoidScale: 2.05,
    ttaCropFrac: 0.88,
    ttaMarginOffset: 0.10,
    ttaTriggerSharpnessBelow: 48.0,
    ttaTriggerVisBelow: 0.68,
    ringCropTriggerSharpnessBelow: 60.0,
    ringCropTriggerVisBelow: 0.74,
    ringCropWinMargin: 0.08,
    altCropTriggerZBelow: 5.3,
    altCropTriggerVisBelow: 0.76,
    altCropWinMarginZ: 99.0,
    altCropUnlockOcrNameMin: 0.55,
    altCropUnlockOcrNameMaxOrig: 0.25,
    altCropUnlockOcrMaxZDrop: 1.35,
    altCropUnlockMinZ: 3.5,
    adapterEnabled: true,
    adapterFile: 'data/adapter-weights.bin.gz',
    adapterAlphaSharpS: 0.30,
    adapterAlphaBlurS: 1.0,
    adapterAlphaSharpB: 0.90,
    adapterAlphaBlurB: 1.0,
  },
  numberReader: {
    enabled: true,
    grid: 'balanced',
    maxCandidates: 8,
    triggerScoreGap: 0.12,
    triggerVisualBelow: 0.80,
    votesGate: 5,
    numfitGate: -6.5,
    numfitScale: 5.0,
    abstainVotes: 10,
    abstainMargin: 0.8,
    fitSameSpeciesOnly: true,
    fitVisualGap: 0.08,
    fitWeight: 0.12,
    freeWeight: 0.18,
    freeVisualGap: 0.15,
  },
  verifier: {
    enabled: true,
    maxPrints: 5,
    weight: 0.24,
    maxVisualToRun: 0.78,
    triggerScoreGap: 0.10,
    triggerVisualBelow: 0.72,
    clearOcrSerialTop1: 0.95,
    clearOcrSerialTop2Below: 0.50,
    minOkCandidates: 2,
    sameArtworkEnabled: true,
    sameArtworkMinSiblings: 2,
    sameArtworkMaxPrints: 5,
    sameArtworkScoreGap: 0.05,
    sameArtworkVisualGap: 0.06,
    sameArtworkMinMargin: 0.12,
    sameArtworkFallbackGeneral: true,
    sameArtworkCrnnFitSep: 0.35,
    sameArtworkWeight: 0.24,
    sameArtworkPoolSize: 6,
  },
  phash: {
    fullWeight: 0.45,
    artworkWeight: 0.55,
    artworkBox: [0.08, 0.12, 0.92, 0.52],
  },
  retrieval: {
    shortlistSize: 220,
    ocrRescueLimit: 30,
    defaultTopK: 5,
    try180FlipBelowVisual: 0.70,
    try180FlipBelowPhash: 0.72,
    try180FlipTieMargin: 0.03,
    try180FlipTieMaxZ: 5.2,
    flipOrientGainMin: 0.045,
    try90FlipMaxZ: 4.2,
    try90FlipMaxOcrName: 0.35,
    try90FlipWinMarginZ: 0.80,
  },
  ocrVisualGate: {
    fullPowerGap: 0.08,
    decaySpan: 0.14,
    minGate: 0.15,
  },
  weights: {
    fullWithOcr: { visual: 0.60, phash: 0.05, color: 0.03, ocrName: 0.12, ocrSerial: 0.20 },
    fullWithNameOnly: { visual: 0.76, phash: 0.05, color: 0.04, ocrName: 0.15, ocrSerial: 0.00 },
    fullWithSerialOnly: { visual: 0.68, phash: 0.05, color: 0.03, ocrName: 0.00, ocrSerial: 0.24 },
    fullNoOcr: { visual: 0.90, phash: 0.06, color: 0.04, ocrName: 0.00, ocrSerial: 0.00 },
    blurNoOcr: { visual: 0.95, phash: 0.03, color: 0.02, ocrName: 0.00, ocrSerial: 0.00 },
    phashOnlyWithOcr: { visual: 0.00, phash: 0.42, color: 0.16, ocrName: 0.18, ocrSerial: 0.24 },
    phashOnlyNoOcr: { visual: 0.00, phash: 0.74, color: 0.26, ocrName: 0.00, ocrSerial: 0.00 },
  },
  lookAlike: {
    visualTopMargin: 0.045,
    visualMinHigh: 0.78,
    scoreTopMargin: 0.045,
    sameNameVisualMin: 0.56,
    sameNameVisualGap: 0.22,
    sameNameScoreGap: 0.18,
    speciesTokenGap: 0.14,
    catalogTwinCosine: 0.79,
    visualTensionMargin: 0.02,
  },
};

const DEFAULT_SPATIAL_CONFIG = {
  dim: 366,
  fullGrid: [8, 12],
  useArtBox: true,
  artGrid: [6, 4],
  artBox: [0.08, 0.12, 0.92, 0.52],
  artWeight: 0.85,
  normMode: 'per_channel_chroma',
  chromaWeight: 0.35,
  eps: 0.001,
  resample: 'box',
  quantMode: 'fixed',
  quantScale: 127.0,
};

const POCKET_SET_RE = /^(?:A\d+[a-z]?|B\d+[a-z]?|P-[A-Z])$/;
const BASE_NAME_SUFFIX_RE = /(?:[\s\-]+(?:ex|gx|vmax|vstar|v-union|v|break|prime|legend|lv\.?\s*x|star|\u03b4|delta|prism\s*star|tag\s*team))+\s*$/i;
const UPSIDE_DOWN_CUE_RE = /(?:\bdH\b|lepeds|8Jeu3|qOVN|ezoz|T35V|39VLS)/i;

function isPocketCard(setId, imageBase) {
  if (String(imageBase || '').includes('/tcgp/')) return true;
  return POCKET_SET_RE.test(String(setId || ''));
}

function basePokemonName(name) {
  const s = String(name || '').trim().replace(BASE_NAME_SUFFIX_RE, '').trim();
  return normalizeAlnum(s);
}

function hasUpsideDownCue(rawSerial) {
  return UPSIDE_DOWN_CUE_RE.test(String(rawSerial || ''));
}

function wholeSpeciesOverlap(baseA, nameB) {
  if (!baseA || baseA.length < 4) return false;
  const tokens = String(nameB || '').toLowerCase().match(/[a-z0-9]+/g) || [];
  return tokens.includes(baseA);
}

function hasFullQualityMetrics(q) {
  return Boolean(
    q &&
    typeof q === 'object' &&
    typeof q.sharpnessScore === 'number' &&
    Number.isFinite(q.sharpnessScore) &&
    typeof q.brightness === 'number' &&
    Number.isFinite(q.brightness) &&
    typeof q.isBlurry === 'boolean'
  );
}

// Precomputed 256-entry popcount table
const POPCOUNT = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  let c = 0;
  let v = i;
  while (v) {
    v &= v - 1;
    c++;
  }
  POPCOUNT[i] = c;
}

// Engine singleton state (~26 MB total typed arrays for 22,127 cards)
const state = {
  manifest: null,
  meta: null,              // Array<[id, name, localId, setId, setName, setOfficial, imageBase]>
  embeddings: null,        // Int8Array (count * 384) - sharp CLS
  embNorms: null,          // Float32Array (count)
  embeddingsBlur: null,    // Int8Array (count * 384) - blur CLS + 0.60*PatchMean
  embBlurNorms: null,      // Float32Array (count)
  spatialLayout: null,     // Int8Array (count * 366) - blur-immune spatial layout
  spatialNorms: null,      // Float32Array (count)
  spatialConfig: DEFAULT_SPATIAL_CONFIG,
  spatialDim: 366,
  patchTokenStart: 1,
  patchMeanAlpha: 0.60,
  adapter: null,           // Parsed rank-128 contrastive adapter weights (optional, ~188 KB gz)
  phash: null,             // Uint8Array (count * 28)
  isPocket: null,          // Uint8Array (count) - 1 if digital TCG Pocket card
  idToIdx: null,           // Map<string, number>
  speciesLookup: null,     // Map<string, number[]>
  serialLookup: null,      // Map<string, number[]>
  count: 0,
  dim: 384,
  indexLoaded: false,
  modelReady: false,
  modelLoading: false,
  modelBackend: null,
  model: null,
  TensorClass: null,
  mode: 'loading',         // 'loading' | 'phash-ready' | 'full-ready' | 'error'
  error: null,
  initPromise: null,
  modelPromise: null,
  listeners: new Set(),
};

function emitProgress(stage, message, progress, mode = state.mode) {
  const payload = { stage, message, progress, mode };
  for (const fn of state.listeners) {
    try {
      fn(payload);
    } catch (_) {
      // ignore listener errors
    }
  }
}

function resolveDataUrl(relPath) {
  const clean = String(relPath || '').replace(/^\/+/, '');
  return new URL(`../${clean}`, import.meta.url).href;
}

// --- IndexedDB Helpers ---

function openIndexDB() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      resolve(null);
      return;
    }
    const req = indexedDB.open(IDB_NAME, IDB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function idbGet(key) {
  try {
    const db = await openIndexDB();
    if (!db) return null;
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => resolve(req.result ?? null);
      req.onerror = () => reject(req.error);
    });
  } catch (_) {
    return null;
  }
}

async function idbSet(key, value) {
  try {
    const db = await openIndexDB();
    if (!db) return;
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).put(value, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (_) {
    // quota exceeded or private browsing — gracefully continue without persistence
  }
}

async function fetchAndDecompressGzip(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);
  }
  const rawBuf = await resp.arrayBuffer();

  const head = new Uint8Array(rawBuf, 0, Math.min(2, rawBuf.byteLength));
  const isGzip = head.length >= 2 && head[0] === 0x1f && head[1] === 0x8b;
  if (!isGzip) {
    return rawBuf;
  }

  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Browser does not support native DecompressionStream("gzip")');
  }
  const ds = new DecompressionStream('gzip');
  const stream = new Blob([rawBuf]).stream().pipeThrough(ds);
  return await new Response(stream).arrayBuffer();
}

function computeRowNormsInt8(arr, count, dim) {
  const norms = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const off = i * dim;
    let sumSq = 0;
    for (let d = 0; d < dim; d++) {
      const v = arr[off + d];
      sumSq += v * v;
    }
    norms[i] = Math.sqrt(sumSq) || 1.0;
  }
  return norms;
}

function buildAuxLookups() {
  const count = state.count;
  state.embNorms = computeRowNormsInt8(state.embeddings, count, state.dim);
  state.embBlurNorms = state.embeddingsBlur
    ? computeRowNormsInt8(state.embeddingsBlur, count, state.dim)
    : null;
  state.spatialNorms = state.spatialLayout
    ? computeRowNormsInt8(state.spatialLayout, count, state.spatialDim)
    : null;

  const pocketMask = new Uint8Array(count);
  const idMap = new Map();
  const speciesMap = new Map();
  const lookup = new Map();
  const addKey = (map, k, idx) => {
    let arr = map.get(k);
    if (!arr) {
      arr = [];
      map.set(k, arr);
    }
    arr.push(idx);
  };
  for (let i = 0; i < count; i++) {
    const row = state.meta[i];
    idMap.set(row[0], i);
    const isPkt = isPocketCard(row[3], row[6]);
    if (isPkt) {
      pocketMask[i] = 1;
    } else {
      const bname = basePokemonName(row[1]);
      if (bname.length >= 3) addKey(speciesMap, bname, i);
    }
    const lidNz = stripLeadingZeros(String(row[2]));
    const setId = String(row[3]).toLowerCase();
    const setOff = row[5];
    if (setOff !== null && setOff !== undefined) {
      addKey(lookup, `${lidNz}/${setOff}`, i);
    }
    addKey(lookup, `${setId}:${lidNz}`, i);
    if (lidNz && /[A-Z]/.test(lidNz)) {
      addKey(lookup, lidNz, i);
    }
  }
  state.isPocket = pocketMask;
  state.idToIdx = idMap;
  state.speciesLookup = speciesMap;
  state.serialLookup = lookup;
}

// --- Bit-Exact 366-D Blur-Immune Spatial Color Layout (mirrors ml/spatial_layout.py verbatim) ---

function exactBoxGridRgba(rgba, w, h, x0, y0, x1, y1, gw, gh) {
  const cx0 = Math.max(0, Math.min(x0, w - 1));
  const cx1 = Math.max(cx0 + 1, Math.min(x1, w));
  const cy0 = Math.max(0, Math.min(y0, h - 1));
  const cy1 = Math.max(cy0 + 1, Math.min(y1, h));
  const rw = cx1 - cx0;
  const rh = cy1 - cy0;

  const grid = new Float64Array(gh * gw * 3);
  for (let r = 0; r < gh; r++) {
    const ry0 = cy0 + Math.floor((r * rh) / gh);
    const ry1 = Math.max(ry0 + 1, cy0 + Math.floor(((r + 1) * rh) / gh));
    for (let c = 0; c < gw; c++) {
      const bx0 = cx0 + Math.floor((c * rw) / gw);
      const bx1 = Math.max(bx0 + 1, cx0 + Math.floor(((c + 1) * rw) / gw));
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let cnt = 0;
      for (let y = ry0; y < ry1; y++) {
        let p = (y * w + bx0) * 4;
        for (let x = bx0; x < bx1; x++, p += 4) {
          sr += rgba[p];
          sg += rgba[p + 1];
          sb += rgba[p + 2];
          cnt++;
        }
      }
      const inv = cnt > 0 ? 1 / cnt : 0;
      const gOff = (r * gw + c) * 3;
      grid[gOff] = sr * inv;
      grid[gOff + 1] = sg * inv;
      grid[gOff + 2] = sb * inv;
    }
  }
  return grid;
}

function normalizeSpatialGrid(grid, normMode, eps, chromaWeight) {
  const nVals = grid.length;
  const nCells = nVals / 3;
  const inv255 = 1.0 / 255.0;
  const g = new Float64Array(nVals);
  for (let i = 0; i < nVals; i++) g[i] = grid[i] * inv255;

  if (normMode === 'joint') {
    let mean = 0;
    for (let i = 0; i < nVals; i++) mean += g[i];
    mean /= nVals;
    let varSum = 0;
    for (let i = 0; i < nVals; i++) {
      const d = g[i] - mean;
      varSum += d * d;
    }
    const denom = Math.max(Math.sqrt(varSum / nVals), eps);
    const out = new Float32Array(nVals);
    for (let i = 0; i < nVals; i++) out[i] = (g[i] - mean) / denom;
    return out;
  }

  // Per-channel mean & population std (for both 'per_channel' and 'per_channel_chroma')
  const cMean = [0, 0, 0];
  for (let i = 0; i < nVals; i += 3) {
    cMean[0] += g[i];
    cMean[1] += g[i + 1];
    cMean[2] += g[i + 2];
  }
  cMean[0] /= nCells;
  cMean[1] /= nCells;
  cMean[2] /= nCells;

  const cVar = [0, 0, 0];
  for (let i = 0; i < nVals; i += 3) {
    const d0 = g[i] - cMean[0];
    const d1 = g[i + 1] - cMean[1];
    const d2 = g[i + 2] - cMean[2];
    cVar[0] += d0 * d0;
    cVar[1] += d1 * d1;
    cVar[2] += d2 * d2;
  }
  const denom0 = Math.max(Math.sqrt(cVar[0] / nCells), eps);
  const denom1 = Math.max(Math.sqrt(cVar[1] / nCells), eps);
  const denom2 = Math.max(Math.sqrt(cVar[2] / nCells), eps);

  const includeChroma = normMode === 'per_channel_chroma';
  const out = new Float32Array(includeChroma ? nVals + 3 : nVals);
  for (let i = 0; i < nVals; i += 3) {
    out[i] = (g[i] - cMean[0]) / denom0;
    out[i + 1] = (g[i + 1] - cMean[1]) / denom1;
    out[i + 2] = (g[i + 2] - cMean[2]) / denom2;
  }

  if (includeChroma) {
    const gMean = (cMean[0] + cMean[1] + cMean[2]) / 3.0;
    let gVar = 0;
    for (let i = 0; i < nVals; i++) {
      const d = g[i] - gMean;
      gVar += d * d;
    }
    const gStd = Math.max(Math.sqrt(gVar / nVals), eps);
    const scale = chromaWeight * Math.sqrt(nCells);
    out[nVals] = ((cMean[0] - gMean) / gStd) * scale;
    out[nVals + 1] = ((cMean[1] - gMean) / gStd) * scale;
    out[nVals + 2] = ((cMean[2] - gMean) / gStd) * scale;
  }
  return out;
}

/**
 * Compute L2-normalized float32 spatial layout descriptor matching ml/spatial_layout.py bit-for-bit.
 * @param {HTMLCanvasElement|ImageData} cropCanvasOrRgba
 * @param {object} [cfg]
 * @returns {Float32Array}
 */
export function computeSpatialFloat(cropCanvasOrRgba, cfg = state.spatialConfig || DEFAULT_SPATIAL_CONFIG) {
  let rgba;
  const w = CANONICAL_W;
  const h = CANONICAL_H;

  if (
    cropCanvasOrRgba &&
    cropCanvasOrRgba.data &&
    cropCanvasOrRgba.width === w &&
    cropCanvasOrRgba.height === h
  ) {
    rgba = cropCanvasOrRgba.data;
  } else {
    let canon = cropCanvasOrRgba;
    if (canon.width !== w || canon.height !== h) {
      canon = document.createElement('canvas');
      canon.width = w;
      canon.height = h;
      const cctx = canon.getContext('2d', { willReadFrequently: true });
      cctx.imageSmoothingEnabled = true;
      cctx.imageSmoothingQuality = 'medium';
      cctx.drawImage(cropCanvasOrRgba, 0, 0, w, h);
    }
    rgba = canon.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;
  }

  const [fw, fh] = cfg.fullGrid || [8, 12];
  const normMode = cfg.normMode || 'per_channel_chroma';
  const eps = cfg.eps ?? 0.001;
  const chromaWeight = cfg.chromaWeight ?? 0.35;

  const fullGrid = exactBoxGridRgba(rgba, w, h, 0, 0, w, h, fw, fh);
  const fullVec = normalizeSpatialGrid(fullGrid, normMode, eps, chromaWeight);

  let artVec = null;
  if (cfg.useArtBox && cfg.artGrid && cfg.artGrid[0] > 0 && cfg.artGrid[1] > 0) {
    const [bx0, by0, bx1, by1] = cfg.artBox || [0.08, 0.12, 0.92, 0.52];
    const ax0 = Math.round(bx0 * w);
    const ax1 = Math.round(bx1 * w);
    const ay0 = Math.round(by0 * h);
    const ay1 = Math.round(by1 * h);
    const artGrid = exactBoxGridRgba(rgba, w, h, ax0, ay0, ax1, ay1, cfg.artGrid[0], cfg.artGrid[1]);
    artVec = normalizeSpatialGrid(artGrid, normMode, eps, chromaWeight);

    let fullSq = 0;
    for (let i = 0; i < fullVec.length; i++) fullSq += fullVec[i] * fullVec[i];
    let artSq = 0;
    for (let i = 0; i < artVec.length; i++) artSq += artVec[i] * artVec[i];
    const fullNorm = Math.sqrt(fullSq);
    const artNorm = Math.sqrt(artSq);
    const artWeight = cfg.artWeight ?? 0.85;
    if (artNorm > 1e-12 && fullNorm > 1e-12) {
      const mul = artWeight * (fullNorm / artNorm);
      for (let i = 0; i < artVec.length; i++) artVec[i] *= mul;
    }
  }

  const totalLen = fullVec.length + (artVec ? artVec.length : 0);
  const vec = new Float32Array(totalLen);
  vec.set(fullVec, 0);
  if (artVec) vec.set(artVec, fullVec.length);

  let normSq = 0;
  for (let i = 0; i < totalLen; i++) normSq += vec[i] * vec[i];
  const invNorm = 1 / Math.max(Math.sqrt(normSq), 1e-12);
  for (let i = 0; i < totalLen; i++) vec[i] *= invNorm;
  return vec;
}

// --- Bit-Exact 28-Byte Multi-Zone pHash + 2x2 RGB Color (mirrors ml/phash.py) ---

function dhashRegionRgba(rgba, w, h, x0, y0, x1, y1) {
  const cx0 = Math.max(0, Math.min(x0, w - 1));
  const cx1 = Math.max(cx0 + 1, Math.min(x1, w));
  const cy0 = Math.max(0, Math.min(y0, h - 1));
  const cy1 = Math.max(cy0 + 1, Math.min(y1, h));
  const rw = cx1 - cx0;
  const rh = cy1 - cy0;

  const grid = new Float64Array(8 * 9);
  for (let r = 0; r < 8; r++) {
    const ry0 = cy0 + Math.floor((r * rh) / 8);
    const ry1 = Math.max(ry0 + 1, cy0 + Math.floor(((r + 1) * rh) / 8));
    for (let c = 0; c < 9; c++) {
      const bx0 = cx0 + Math.floor((c * rw) / 9);
      const bx1 = Math.max(bx0 + 1, cx0 + Math.floor(((c + 1) * rw) / 9));
      let sum = 0;
      let cnt = 0;
      for (let y = ry0; y < ry1; y++) {
        let p = (y * w + bx0) * 4;
        for (let x = bx0; x < bx1; x++, p += 4) {
          sum += 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
          cnt++;
        }
      }
      grid[r * 9 + c] = cnt > 0 ? sum / cnt : 0;
    }
  }

  const out = new Uint8Array(8);
  for (let r = 0; r < 8; r++) {
    let b = 0;
    const rowOff = r * 9;
    for (let c = 0; c < 8; c++) {
      if (grid[rowOff + c] > grid[rowOff + c + 1]) {
        b |= 1 << (7 - c);
      }
    }
    out[r] = b;
  }
  return out;
}

export function computePhashBytes(cropCanvas) {
  let canon = cropCanvas;
  if (cropCanvas.width !== CANONICAL_W || cropCanvas.height !== CANONICAL_H) {
    canon = document.createElement('canvas');
    canon.width = CANONICAL_W;
    canon.height = CANONICAL_H;
    const cctx = canon.getContext('2d', { willReadFrequently: true });
    cctx.imageSmoothingEnabled = true;
    cctx.imageSmoothingQuality = 'high';
    cctx.drawImage(cropCanvas, 0, 0, CANONICAL_W, CANONICAL_H);
  }
  const ctx = canon.getContext('2d', { willReadFrequently: true });
  const rgba = ctx.getImageData(0, 0, CANONICAL_W, CANONICAL_H).data;
  const w = CANONICAL_W;
  const h = CANONICAL_H;

  const out = new Uint8Array(28);
  out.set(dhashRegionRgba(rgba, w, h, 0, 0, w, h), 0);

  const ax0 = Math.round(0.08 * w);
  const ax1 = Math.round(0.92 * w);
  const ay0 = Math.round(0.12 * h);
  const ay1 = Math.round(0.52 * h);
  out.set(dhashRegionRgba(rgba, w, h, ax0, ay0, ax1, ay1), 8);

  const midX = w >> 1;
  const midY = h >> 1;
  const quads = [
    [0, 0, midX, midY],
    [midX, 0, w, midY],
    [0, midY, midX, h],
    [midX, midY, w, h],
  ];
  let offset = 16;
  for (const [qx0, qy0, qx1, qy1] of quads) {
    let sr = 0, sg = 0, sb = 0, cnt = 0;
    for (let y = qy0; y < qy1; y++) {
      let p = (y * w + qx0) * 4;
      for (let x = qx0; x < qx1; x++, p += 4) {
        sr += rgba[p];
        sg += rgba[p + 1];
        sb += rgba[p + 2];
        cnt++;
      }
    }
    const inv = cnt > 0 ? 1 / cnt : 0;
    out[offset++] = Math.max(0, Math.min(255, Math.round(sr * inv)));
    out[offset++] = Math.max(0, Math.min(255, Math.round(sg * inv)));
    out[offset++] = Math.max(0, Math.min(255, Math.round(sb * inv)));
  }

  return out;
}

// --- Lazy DINOv2-small ONNX Loader & Single-Pass Dual-Domain Inference ---

async function loadDinov2ModelBackground() {
  if (state.modelReady || state.modelLoading) return state.modelPromise;
  state.modelLoading = true;

  state.modelPromise = (async () => {
    try {
      emitProgress('model-import', 'Loading DINOv2-small vision runtime...', 0.68, 'phash-ready');
      const tf = await import(/* @vite-ignore */ TRANSFORMERS_CDN_URL);
      const AutoModel = tf.AutoModel || tf.default?.AutoModel;
      const Tensor = tf.Tensor || tf.default?.Tensor;
      const env = tf.env || tf.default?.env;
      if (!AutoModel || !Tensor) {
        throw new Error('@huggingface/transformers exports missing AutoModel/Tensor');
      }
      if (env) {
        env.allowLocalModels = false;
        env.useBrowserCache = true;
      }
      state.TensorClass = Tensor;

      const modelId = state.manifest?.modelId || 'onnx-community/dinov2-small';
      const progressCb = (info) => {
        if (info?.status === 'progress' && typeof info.progress === 'number') {
          const pct = Math.max(0, Math.min(100, info.progress));
          const overall = 0.70 + 0.28 * (pct / 100);
          emitProgress(
            'model-download',
            `Downloading DINOv2-small (${Math.round(pct)}%)...`,
            overall,
            'phash-ready',
          );
        }
      };

      // Use WASM backend with q8 quantization: verified cosine = 0.99035 vs Python ORT.
      const model = await AutoModel.from_pretrained(modelId, {
        dtype: 'q8',
        device: 'wasm',
        progress_callback: progressCb,
      });
      const backend = 'wasm';

      state.model = model;
      state.modelBackend = backend;
      state.modelReady = true;
      state.modelLoading = false;
      state.mode = 'full-ready';
      emitProgress('ready', `DINOv2-small V2 ready (${backend.toUpperCase()})`, 1.0, 'full-ready');
      return true;
    } catch (err) {
      console.warn('[scanner-engine] DINOv2-small unavailable; continuing in pHash+OCR mode:', err);
      state.modelLoading = false;
      state.modelReady = false;
      if (state.indexLoaded) {
        state.mode = 'phash-ready';
        emitProgress('phash-only', 'Offline/light mode: pHash + OCR ready', 1.0, 'phash-ready');
      }
      return false;
    }
  })();

  return state.modelPromise;
}

function preprocessCanvasToTensorData(cropCanvas) {
  const size = FUSION_CONFIG.dinov2InputSize;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(cropCanvas, 0, 0, size, size);

  const rgba = ctx.getImageData(0, 0, size, size).data;
  const plane = size * size;
  const data = new Float32Array(3 * plane);
  const [mR, mG, mB] = FUSION_CONFIG.imagenetMean;
  const [sR, sG, sB] = FUSION_CONFIG.imagenetStd;
  const inv255 = 1 / 255;

  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    data[i] = (rgba[p] * inv255 - mR) / sR;
    data[plane + i] = (rgba[p + 1] * inv255 - mG) / sG;
    data[2 * plane + i] = (rgba[p + 2] * inv255 - mB) / sB;
  }
  return data;
}

/**
 * Single DINOv2-small forward pass returning unit-normalized `{ qCls, qPatch, qBlur }`.
 * Mirrors ml/recognizer.py `embed_image_dual()` bit-for-bit.
 */
async function computeVisualEmbeddings(cropCanvas) {
  const tensorData = preprocessCanvasToTensorData(cropCanvas);
  const size = FUSION_CONFIG.dinov2InputSize;
  const pixelValues = new state.TensorClass('float32', tensorData, [1, 3, size, size]);
  const outputs = await state.model({ pixel_values: pixelValues });
  const hidden = outputs.last_hidden_state || Object.values(outputs)[0];
  const raw = hidden.data;
  const dim = state.dim;
  const seqLen = Math.floor(raw.length / dim);
  const patchStart = state.patchTokenStart;
  const alpha = state.patchMeanAlpha;

  const qCls = new Float32Array(dim);
  let clsSq = 0;
  for (let d = 0; d < dim; d++) {
    const v = raw[d]; // Token 0 = [CLS]
    qCls[d] = v;
    clsSq += v * v;
  }
  const invCls = 1 / Math.max(Math.sqrt(clsSq), 1e-12);
  for (let d = 0; d < dim; d++) qCls[d] *= invCls;

  const qPatch = new Float32Array(dim);
  const nPatch = Math.max(1, seqLen - patchStart);
  for (let t = patchStart; t < seqLen; t++) {
    const off = t * dim;
    for (let d = 0; d < dim; d++) {
      qPatch[d] += raw[off + d];
    }
  }
  const invCount = 1 / nPatch;
  let patchSq = 0;
  for (let d = 0; d < dim; d++) {
    const v = qPatch[d] * invCount;
    qPatch[d] = v;
    patchSq += v * v;
  }
  const invPatch = 1 / Math.max(Math.sqrt(patchSq), 1e-12);
  for (let d = 0; d < dim; d++) qPatch[d] *= invPatch;

  const qBlur = new Float32Array(dim);
  let blurSq = 0;
  for (let d = 0; d < dim; d++) {
    const v = qCls[d] + alpha * qPatch[d];
    qBlur[d] = v;
    blurSq += v * v;
  }
  const invBlur = 1 / Math.max(Math.sqrt(blurSq), 1e-12);
  for (let d = 0; d < dim; d++) qBlur[d] *= invBlur;

  return { qCls, qPatch, qBlur };
}

// --- Per-Query Z-Score & Multi-Domain Scoring Helpers (mirrors ml/recognizer.py) ---

function dotInt8Matrix(mat, norms, qVec, count, dim) {
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const off = i * dim;
    let dot = 0;
    for (let d = 0; d < dim; d++) {
      dot += mat[off + d] * qVec[d];
    }
    out[i] = dot / norms[i];
  }
  return out;
}

function znormActive(scores, excludePocket) {
  const n = scores.length;
  const pkt = state.isPocket;
  let sum = 0;
  let cnt = 0;
  for (let i = 0; i < n; i++) {
    if (excludePocket && pkt && pkt[i]) continue;
    sum += scores[i];
    cnt++;
  }
  const out = new Float32Array(n);
  if (cnt <= 0) return out;
  const mu = sum / cnt;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    if (excludePocket && pkt && pkt[i]) continue;
    const d = scores[i] - mu;
    varSum += d * d;
  }
  const invSd = 1 / Math.max(Math.sqrt(varSum / cnt), 1e-4);
  for (let i = 0; i < n; i++) {
    out[i] = (scores[i] - mu) * invSd;
  }
  return out;
}

function zToCalibratedVisualScalar(z, zMid, zScale) {
  const s = Math.max(-20, Math.min(20, (z - zMid) / Math.max(zScale, 1e-4)));
  return 1 / (1 + Math.exp(-s));
}

function zToCalibratedVisualArray(zScores, zMid, zScale) {
  const n = zScores.length;
  const out = new Float32Array(n);
  const invScale = 1 / Math.max(zScale, 1e-4);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-20, Math.min(20, (zScores[i] - zMid) * invScale));
    out[i] = 1 / (1 + Math.exp(-s));
  }
  return out;
}

function getDomainWeights(sharpnessScore) {
  const v2 = FUSION_CONFIG.v2;
  const t = Math.max(0, Math.min(1, (sharpnessScore - v2.sharpRampLow) / Math.max(v2.sharpRampHigh - v2.sharpRampLow, 1e-4)));
  const ws = v2.domainWeightsSharp;
  const wb = v2.domainWeightsBlurry;

  let wS = wb.sharp + (ws.sharp - wb.sharp) * t;
  let wB = wb.blur + (ws.blur - wb.blur) * t;
  let wSp = wb.spatial + (ws.spatial - wb.spatial) * t;

  const wc = v2.domainWeightsCrisp;
  if (wc) {
    const cLo = v2.crispSharpnessLow ?? 65.0;
    const cHi = v2.crispSharpnessHigh ?? 95.0;
    const ct = Math.max(0, Math.min(1, (sharpnessScore - cLo) / Math.max(cHi - cLo, 1e-4)));
    if (ct > 0) {
      wS += (wc.sharp - wS) * ct;
      wB += (wc.blur - wB) * ct;
      wSp += (wc.spatial - wSp) * ct;
    }
  }

  if (!state.embeddingsBlur) wB = 0;
  if (!state.spatialLayout) wSp = 0;
  const wSum = wS + wB + wSp;
  if (wSum <= 1e-8) return [1, 0, 0];
  return [wS / wSum, wB / wSum, wSp / wSum];
}

function ensureCanonicalCanvas(canvas) {
  if (canvas.width === CANONICAL_W && canvas.height === CANONICAL_H) {
    return canvas;
  }
  const out = document.createElement('canvas');
  out.width = CANONICAL_W;
  out.height = CANONICAL_H;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(canvas, 0, 0, CANONICAL_W, CANONICAL_H);
  return out;
}

function centerCropCanonical(canvas, frac = 0.88) {
  const w = canvas.width;
  const h = canvas.height;
  const mx = Math.max(1, Math.round(w * (1 - frac) * 0.5));
  const my = Math.max(1, Math.round(h * (1 - frac) * 0.5));
  const cw = Math.max(4, w - 2 * mx);
  const ch = Math.max(4, h - 2 * my);

  const out = document.createElement('canvas');
  out.width = CANONICAL_W;
  out.height = CANONICAL_H;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(canvas, mx, my, cw, ch, 0, 0, CANONICAL_W, CANONICAL_H);
  return out;
}

// --- Compact Binary Contrastive Residual Adapter Loader & Forward Pass (mirrors ml/train_adapter.py) ---

const ADAPTER_MAGIC = 0x41445032; // "ADP2"
const ADAPTER_VERSION = 1;

function dequantizeRowI8(buf, qOff, sOff, rows, cols) {
  const q = new Int8Array(buf, qOff, rows * cols);
  const scales = (sOff % 4 === 0)
    ? new Float32Array(buf, sOff, rows)
    : new Float32Array(buf.slice(sOff, sOff + rows * 4));
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const sc = scales[r];
    const rowOff = r * cols;
    for (let c = 0; c < cols; c++) {
      out[rowOff + c] = q[rowOff + c] * sc;
    }
  }
  return out;
}

export function parseAdapterWeights(arrayBuffer) {
  if (!arrayBuffer || arrayBuffer.byteLength < 32) return null;
  const dv = new DataView(arrayBuffer);
  const magic = dv.getUint32(0, true);
  const ver = dv.getUint32(4, true);
  if (magic !== ADAPTER_MAGIC || ver !== ADAPTER_VERSION) {
    console.warn('[scanner-engine] Invalid adapter binary header');
    return null;
  }
  const inDim = dv.getUint32(8, true);
  const rank = dv.getUint32(12, true);
  const outDim = dv.getUint32(16, true);
  const flags = dv.getUint32(20, true);
  const alphaS = dv.getFloat32(24, true);
  const alphaB = dv.getFloat32(28, true);

  let off = 32;
  const readMat = (rows, cols) => {
    const qOff = off;
    off += rows * cols;
    const sOff = off;
    off += rows * 4;
    return dequantizeRowI8(arrayBuffer, qOff, sOff, rows, cols);
  };
  const readF32 = (n) => {
    const arr = new Float32Array(arrayBuffer.slice(off, off + n * 4));
    off += n * 4;
    return arr;
  };

  const W1 = readMat(inDim, rank);
  const b1 = readF32(rank);
  const W2s = readMat(rank, outDim);
  const b2s = readF32(outDim);
  const W2b = readMat(rank, outDim);
  const b2b = readF32(outDim);

  return { inDim, rank, outDim, flags, alphaS, alphaB, W1, b1, W2s, b2s, W2b, b2b };
}

export function applyContrastiveAdapter(qCls, qPatch, qBlur, adapter, sharpnessScore = 100) {
  if (!adapter) return { qCls, qBlur };
  const v2 = FUSION_CONFIG.v2;
  const t = Math.max(0, Math.min(1, (sharpnessScore - v2.sharpRampLow) / Math.max(v2.sharpRampHigh - v2.sharpRampLow, 1e-4)));
  const aS = adapter.alphaS * (v2.adapterAlphaBlurS + (v2.adapterAlphaSharpS - v2.adapterAlphaBlurS) * t);
  const aB = adapter.alphaB * (v2.adapterAlphaBlurB + (v2.adapterAlphaSharpB - v2.adapterAlphaBlurB) * t);

  const dim = adapter.outDim;
  const inDim = adapter.inDim;
  const rank = adapter.rank;
  const x = new Float32Array(inDim);
  x.set(qCls, 0);
  x.set(qPatch, dim);

  const h = new Float32Array(rank);
  const W1 = adapter.W1;
  const b1 = adapter.b1;
  for (let r = 0; r < rank; r++) h[r] = b1[r];
  for (let i = 0; i < inDim; i++) {
    const xi = x[i];
    const rowOff = i * rank;
    for (let r = 0; r < rank; r++) {
      h[r] += xi * W1[rowOff + r];
    }
  }
  for (let r = 0; r < rank; r++) {
    const z = h[r];
    const zc = z < -20 ? -20 : (z > 20 ? 20 : z);
    h[r] = z / (1 + Math.exp(-zc));
  }

  const outS = new Float32Array(dim);
  const outB = new Float32Array(dim);
  const W2s = adapter.W2s;
  const b2s = adapter.b2s;
  const W2b = adapter.W2b;
  const b2b = adapter.b2b;
  for (let d = 0; d < dim; d++) {
    outS[d] = b2s[d];
    outB[d] = b2b[d];
  }
  for (let r = 0; r < rank; r++) {
    const hr = h[r];
    const rowOff = r * dim;
    for (let d = 0; d < dim; d++) {
      outS[d] += hr * W2s[rowOff + d];
      outB[d] += hr * W2b[rowOff + d];
    }
  }

  let sqS = 0;
  let sqB = 0;
  for (let d = 0; d < dim; d++) {
    const vs = qCls[d] + aS * outS[d];
    const vb = qBlur[d] + aB * outB[d];
    outS[d] = vs;
    outB[d] = vb;
    sqS += vs * vs;
    sqB += vb * vb;
  }
  const invS = 1 / Math.max(Math.sqrt(sqS), 1e-12);
  const invB = 1 / Math.max(Math.sqrt(sqB), 1e-12);
  for (let d = 0; d < dim; d++) {
    outS[d] *= invS;
    outB[d] *= invB;
  }
  return { qCls: outS, qBlur: outB };
}

async function scoreVisualDomains(enhancedCanon, excludePocket, wS, wB, wSp, sharpnessScore = 100) {
  const count = state.count;
  const v2 = FUSION_CONFIG.v2;
  let { qCls, qPatch, qBlur } = await computeVisualEmbeddings(enhancedCanon);

  if (v2.adapterEnabled && state.adapter) {
    const adapted = applyContrastiveAdapter(qCls, qPatch, qBlur, state.adapter, sharpnessScore);
    qCls = adapted.qCls;
    qBlur = adapted.qBlur;
  }

  const sSharp = dotInt8Matrix(state.embeddings, state.embNorms, qCls, count, state.dim);
  const zSharp = znormActive(sSharp, excludePocket);
  const pkt = state.isPocket;

  const hasBlur = Boolean(state.embeddingsBlur && state.embBlurNorms && wB > 0);
  let sBlur;
  let zBlur;
  if (hasBlur) {
    sBlur = dotInt8Matrix(state.embeddingsBlur, state.embBlurNorms, qBlur, count, state.dim);
    zBlur = znormActive(sBlur, excludePocket);
  } else {
    sBlur = new Float32Array(count);
    zBlur = new Float32Array(count);
  }

  let wSEff = wS;
  let wBEff = wB;
  let wSpEff = wSp;
  const hasSp = Boolean(state.spatialLayout && state.spatialNorms && wSp > 0);
  let sSpatial;
  let zSp;
  if (hasSp) {
    const qSp = computeSpatialFloat(enhancedCanon, state.spatialConfig);
    sSpatial = dotInt8Matrix(state.spatialLayout, state.spatialNorms, qSp, count, state.spatialDim);
    let maxSpRaw = -Infinity;
    for (let i = 0; i < count; i++) {
      if (excludePocket && pkt && pkt[i]) continue;
      if (sSpatial[i] > maxSpRaw) maxSpRaw = sSpatial[i];
    }
    if (!Number.isFinite(maxSpRaw)) maxSpRaw = 0;
    const spRamp = Math.max(0, Math.min(1, (maxSpRaw - v2.spatialConfLow) / Math.max(v2.spatialConfHigh - v2.spatialConfLow, 1e-4)));
    const spConf = v2.spatialConfMin + (1 - v2.spatialConfMin) * spRamp;
    wSpEff = wSp * spConf;
    const wTot = wSEff + wBEff + wSpEff;
    if (wTot > 1e-8) {
      wSEff /= wTot;
      wBEff /= wTot;
      wSpEff /= wTot;
    }
    zSp = znormActive(sSpatial, excludePocket);
    const zFloor = v2.spatialZFloor;
    for (let i = 0; i < count; i++) {
      if (zSp[i] < zFloor) zSp[i] = zFloor;
    }
  } else {
    sSpatial = new Float32Array(count);
    zSp = new Float32Array(count);
  }

  // Discordant-branch outlier protection (anchor-relative Huber damping; mirrors ml/recognizer.py verbatim)
  const cLo = v2.crispSharpnessLow ?? 65.0;
  const cHi = v2.crispSharpnessHigh ?? 95.0;
  const crispT = Math.max(0, Math.min(1, (sharpnessScore - cLo) / Math.max(cHi - cLo, 1e-4)));
  const blurLag = v2.discordantBlurLag ?? 1.6;
  const blurDamp = v2.discordantBlurDamp ?? 1.0;
  const spLag = v2.discordantSpatialLag ?? 1.6;
  const spDamp = v2.discordantSpatialDamp ?? 1.0;

  let maxB = -Infinity;
  let maxSpZ = -Infinity;
  const doBlurDamp = hasBlur && crispT > 0 && blurDamp < 1.0;
  const doSpDamp = hasSp && spDamp < 1.0;
  if (doBlurDamp || doSpDamp) {
    for (let i = 0; i < count; i++) {
      if (excludePocket && pkt && pkt[i]) continue;
      if (doBlurDamp && zBlur[i] > maxB) maxB = zBlur[i];
      if (doSpDamp && zSp[i] > maxSpZ) maxSpZ = zSp[i];
    }
  }
  const hasMaxB = Number.isFinite(maxB);
  const hasMaxSpZ = Number.isFinite(maxSpZ);
  const blurScale = crispT * (1.0 - blurDamp);
  const spScale = 1.0 - spDamp;

  const zRaw = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const zs = zSharp[i];
    const zb = zBlur[i];
    const zsp = zSp[i];

    let zbEff = zb;
    if (doBlurDamp && hasMaxB) {
      const zbThresh = (zs < maxB ? zs : maxB) - blurLag;
      if (zbThresh > 0 && zb < zbThresh) {
        zbEff = zb + blurScale * (zbThresh - zb);
      }
    }

    let zspEff = zsp;
    if (doSpDamp && hasMaxSpZ) {
      const zDino = hasBlur ? (zs > zb ? zs : zb) : zs;
      const zspThresh = (zDino < maxSpZ ? zDino : maxSpZ) - spLag;
      if (zspThresh > 0 && zsp < zspThresh) {
        zspEff = zsp + spScale * (zspThresh - zsp);
      }
    }

    zRaw[i] = wSEff * zs + wBEff * zbEff + wSpEff * zspEff;
  }
  const zVis = znormActive(zRaw, excludePocket);
  return { zVis, sSharp, sBlur, sSpatial };
}

// --- Public Contract Functions (CONTRACTS.md) ---

/**
 * Initializes the V2 multi-domain card index (from IndexedDB cache or docs/data/*.gz)
 * and lazily loads DINOv2-small ONNX via @huggingface/transformers (WASM).
 * @param {(info: { stage: string, message: string, progress: number, mode: 'loading'|'phash-ready'|'full-ready'|'error' }) => void} [onProgress]
 * @returns {Promise<{ count: number, modelReady: boolean, mode: string }>}
 */
export async function initScanner(onProgress) {
  if (typeof onProgress === 'function') {
    state.listeners.add(onProgress);
  }

  if (state.indexLoaded) {
    emitProgress(
      state.modelReady ? 'ready' : 'phash-ready',
      state.modelReady ? `Ready (${state.count.toLocaleString()} cards)` : `Index ready (${state.count.toLocaleString()} cards); vision model loading...`,
      state.modelReady ? 1.0 : 0.70,
      state.mode,
    );
    return { count: state.count, modelReady: state.modelReady, mode: state.mode };
  }

  if (state.initPromise) {
    return state.initPromise;
  }

  state.initPromise = (async () => {
    try {
      state.mode = 'loading';
      emitProgress('manifest', 'Loading V2 card index manifest...', 0.05, 'loading');

      const manifestResp = await fetch(resolveDataUrl('data/index-manifest.json'));
      if (!manifestResp.ok) {
        throw new Error(`Failed to fetch index-manifest.json (HTTP ${manifestResp.status})`);
      }
      const manifest = await manifestResp.json();
      state.manifest = manifest;
      state.count = Number(manifest.count) || 0;
      state.dim = Number(manifest.dim) || 384;
      state.patchTokenStart = Number(
        manifest.patchTokenStart ?? manifest.blurRecipe?.patchTokenStart ?? FUSION_CONFIG.v2.patchTokenStart
      );
      state.patchMeanAlpha = Number(
        manifest.blurRecipe?.patchMeanAlpha ?? FUSION_CONFIG.v2.patchMeanAlpha
      );
      state.spatialConfig = manifest.spatialConfig || DEFAULT_SPATIAL_CONFIG;
      state.spatialDim = Number(state.spatialConfig.dim) || 366;

      const hasBlurFile = Boolean(manifest.files?.embeddingsBlur);
      const hasSpatialFile = Boolean(manifest.files?.spatialLayout);
      const wantAdapter = Boolean(FUSION_CONFIG.v2.adapterEnabled && FUSION_CONFIG.v2.adapterFile);

      const cacheKey = `v3:${manifest.version}:${manifest.createdAt}:${manifest.count}:${FUSION_CONFIG.version}:${wantAdapter ? 'adp3' : 'base'}`;
      emitProgress('cache-check', 'Checking local IndexedDB cache...', 0.12, 'loading');
      const cached = await idbGet(cacheKey);

      if (
        cached &&
        Array.isArray(cached.meta) &&
        cached.meta.length === state.count &&
        cached.embeddings instanceof ArrayBuffer &&
        cached.phash instanceof ArrayBuffer &&
        (!hasBlurFile || cached.embeddingsBlur instanceof ArrayBuffer) &&
        (!hasSpatialFile || cached.spatialLayout instanceof ArrayBuffer) &&
        (!wantAdapter || cached.adapter instanceof ArrayBuffer || cached.adapter === null)
      ) {
        emitProgress('cache-hit', `Restoring ${state.count.toLocaleString()} V2 cards from cache...`, 0.50, 'loading');
        state.meta = cached.meta;
        state.embeddings = new Int8Array(cached.embeddings);
        state.embeddingsBlur = hasBlurFile ? new Int8Array(cached.embeddingsBlur) : null;
        state.spatialLayout = hasSpatialFile ? new Int8Array(cached.spatialLayout) : null;
        state.adapter = cached.adapter instanceof ArrayBuffer ? parseAdapterWeights(cached.adapter) : null;
        state.phash = new Uint8Array(cached.phash);
      } else {
        emitProgress('download-index', `Downloading ${state.count.toLocaleString()}-card V2 multi-domain index...`, 0.20, 'loading');
        const adapterUrl = wantAdapter ? resolveDataUrl(manifest.files?.adapter || FUSION_CONFIG.v2.adapterFile) : null;
        const fetches = [
          fetchAndDecompressGzip(resolveDataUrl(manifest.files.meta)),
          fetchAndDecompressGzip(resolveDataUrl(manifest.files.embeddings)),
          fetchAndDecompressGzip(resolveDataUrl(manifest.files.phash)),
          hasBlurFile ? fetchAndDecompressGzip(resolveDataUrl(manifest.files.embeddingsBlur)) : Promise.resolve(null),
          hasSpatialFile ? fetchAndDecompressGzip(resolveDataUrl(manifest.files.spatialLayout)) : Promise.resolve(null),
          adapterUrl ? fetchAndDecompressGzip(adapterUrl).catch(() => null) : Promise.resolve(null),
        ];
        const [metaBuf, embBuf, phashBuf, embBlurBuf, spatialBuf, adapterBuf] = await Promise.all(fetches);

        emitProgress('parse-index', 'Preparing multi-domain visual, spatial & pHash index...', 0.52, 'loading');
        const metaJson = new TextDecoder('utf-8').decode(metaBuf);
        state.meta = JSON.parse(metaJson);
        state.count = state.meta.length;
        state.embeddings = new Int8Array(embBuf);
        state.embeddingsBlur = embBlurBuf ? new Int8Array(embBlurBuf) : null;
        state.spatialLayout = spatialBuf ? new Int8Array(spatialBuf) : null;
        state.adapter = adapterBuf ? parseAdapterWeights(adapterBuf) : null;
        state.phash = new Uint8Array(phashBuf);

        // Cache in IndexedDB asynchronously without blocking scan readiness
        idbSet(cacheKey, {
          meta: state.meta,
          embeddings: embBuf,
          embeddingsBlur: embBlurBuf,
          spatialLayout: spatialBuf,
          adapter: adapterBuf || null,
          phash: phashBuf,
        });
      }

      buildAuxLookups();
      state.indexLoaded = true;
      state.mode = 'phash-ready';
      state.error = null;
      emitProgress(
        'phash-ready',
        `V2 Catalog ready (${state.count.toLocaleString()} cards). Loading DINOv2-small...`,
        0.65,
        'phash-ready',
      );

      loadDinov2ModelBackground();
      initNumberReader().catch(() => false);

      return { count: state.count, modelReady: state.modelReady, mode: state.mode };
    } catch (err) {
      state.mode = 'error';
      state.error = err?.message || String(err);
      emitProgress('error', `Scanner init failed: ${state.error}`, 0, 'error');
      state.initPromise = null;
      throw err;
    }
  })();

  return state.initPromise;
}

/**
 * Returns readiness and index stats.
 */
export function getScannerStatus() {
  return {
    ready: state.indexLoaded,
    indexLoaded: state.indexLoaded,
    modelReady: state.modelReady,
    modelLoading: state.modelLoading,
    modelBackend: state.modelBackend,
    mode: state.mode,
    count: state.count,
    version: state.manifest?.version || null,
    createdAt: state.manifest?.createdAt || null,
    hasBlurIndex: Boolean(state.embeddingsBlur),
    hasSpatialIndex: Boolean(state.spatialLayout),
    hasAdapter: Boolean(state.adapter),
    adapterRank: state.adapter?.rank || 0,
    hasNumberReader: isNumberReaderReady(),
    fusionVersion: FUSION_CONFIG.version,
    error: state.error,
  };
}

/**
 * Searches the loaded 22k+ card index by name / serial / set (for manual override).
 */
export function searchCatalog(query, limit = 20, includePocket = false) {
  if (!state.indexLoaded || !state.meta) return [];
  const q = String(query || '').trim().toLowerCase();
  if (!q) return [];
  const qAlnum = normalizeAlnum(q);
  const tokens = q.split(/\s+/).filter(Boolean);

  const hits = [];
  for (let i = 0; i < state.meta.length; i++) {
    if (!includePocket && state.isPocket && state.isPocket[i]) continue;
    const row = state.meta[i];
    const cid = row[0];
    const name = row[1];
    const localId = row[2];
    const setId = row[3];
    const setName = row[4];
    const hay = `${name} ${localId} ${setName} ${setId} ${cid}`.toLowerCase();

    let match = true;
    for (let t = 0; t < tokens.length; t++) {
      if (!hay.includes(tokens[t])) {
        match = false;
        break;
      }
    }
    if (match) {
      const nLow = name.toLowerCase();
      let rank = 1.0;
      if (nLow === q || String(localId).toLowerCase() === q || cid.toLowerCase() === q) rank = 3.0;
      else if (nLow.startsWith(q)) rank = 2.2;
      else if (nLow.includes(q)) rank = 1.6;
      hits.push({ rank, row });
    } else if (qAlnum.length >= 3 && normalizeAlnum(hay).includes(qAlnum)) {
      hits.push({ rank: 0.8, row });
    }
  }

  hits.sort((a, b) => (b.rank !== a.rank ? b.rank - a.rank : a.row[1].localeCompare(b.row[1])));
  return hits.slice(0, limit).map(({ row }) => ({
    id: row[0],
    name: row[1],
    localId: row[2],
    setId: row[3],
    setName: row[4],
    setOfficial: row[5],
    imageBase: row[6],
  }));
}

/**
 * Detects 1 or more Pokémon cards in a photo canvas and warps each to 245x342.
 * Attaches optional `_ringCrop` and `_altCrops` fallbacks onto `cropCanvas` for automatic rescue in identifyCard().
 */
export async function detectCardsInImage(source, options = {}) {
  const results = await detectCardsInCanvas(source, options);
  if (Array.isArray(results)) {
    for (const det of results) {
      if (det && det.cropCanvas) {
        if (det._ringCrop) {
          det.cropCanvas._ringCrop = det._ringCrop;
        }
        if (Array.isArray(det.altCrops) && det.altCrops.length > 0) {
          det.cropCanvas._altCrops = det.altCrops;
        }
        if (det.confidence !== undefined) {
          det.cropCanvas._quadConfidence = det.confidence;
        }
        if (det.source !== undefined) {
          det.cropCanvas._quadSource = det.source;
        }
      }
    }
  }
  return results;
}

function getOcrRescueIndices(ocrInfo, excludePocket) {
  const out = new Set();
  if (!state.serialLookup) return out;
  const limit = FUSION_CONFIG.retrieval.ocrRescueLimit;
  const lid = stripLeadingZeros(ocrInfo.localPart || '');
  const setTotal = ocrInfo.setTotal;
  const promoHint = ocrInfo.promoSetHint;

  const pushKey = (k) => {
    const arr = state.serialLookup.get(k);
    if (!arr) return;
    for (let i = 0; i < arr.length && out.size < limit; i++) {
      const idx = arr[i];
      if (excludePocket && state.isPocket && state.isPocket[idx]) continue;
      out.add(idx);
    }
  };
  if (promoHint && lid) pushKey(`${promoHint}:${lid}`);
  if (lid && setTotal !== null && setTotal !== undefined) pushKey(`${lid}/${setTotal}`);
  if (lid && /[A-Z]/.test(lid)) pushKey(lid);
  return out;
}

function rotateCanvas180(canvas) {
  const out = document.createElement('canvas');
  out.width = canvas.width;
  out.height = canvas.height;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.translate(out.width, out.height);
  ctx.rotate(Math.PI);
  ctx.drawImage(canvas, 0, 0);
  if (canvas._ocrCanvas) {
    out._ocrCanvas = rotateCanvas180(canvas._ocrCanvas);
  }
  return out;
}

function rotateCanvas90(canvas, deg) {
  // deg === 90 matches PIL rotate(90, expand=True) (90 deg CCW); deg === 270 is 90 deg CW
  const out = document.createElement('canvas');
  out.width = canvas.height;
  out.height = canvas.width;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  if (deg === 90) {
    ctx.translate(0, out.height);
    ctx.rotate(-Math.PI / 2);
  } else {
    ctx.translate(out.width, 0);
    ctx.rotate(Math.PI / 2);
  }
  ctx.drawImage(canvas, 0, 0);
  if (canvas._ocrCanvas) {
    out._ocrCanvas = rotateCanvas90(canvas._ocrCanvas, deg);
  }
  return out;
}

function mergeTimings(primary, secondary) {
  secondary.timingsMs = {
    total: Math.round(((primary.timingsMs?.total || 0) + (secondary.timingsMs?.total || 0)) * 100) / 100,
    embed: Math.round(((primary.timingsMs?.embed || 0) + (secondary.timingsMs?.embed || 0)) * 100) / 100,
    ocr: Math.round(((primary.timingsMs?.ocr || 0) + (secondary.timingsMs?.ocr || 0)) * 100) / 100,
    rank: Math.round(((primary.timingsMs?.rank || 0) + (secondary.timingsMs?.rank || 0)) * 100) / 100,
  };
}

async function rankSingleOrientation(cropCanvas, { topK, useOcr, forcePhashOnly, excludePocket, qualityMetrics = null, returnContext = false }) {
  const t0 = performance.now();
  const count = state.count;
  const dim = state.dim;
  const v2 = FUSION_CONFIG.v2;
  const useDinov2 = state.modelReady && !forcePhashOnly;

  const cropCanon = ensureCanonicalCanvas(cropCanvas);

  // 0. Image quality assessment + gentle non-destructive glare/dark/cast enhancement
  const quality = hasFullQualityMetrics(qualityMetrics) ? qualityMetrics : measureImageQuality(cropCanon);
  const sharpnessScore = Number(quality.sharpnessScore ?? 100);
  const isBlurry = Boolean(quality.isBlurry ?? (sharpnessScore < v2.blurrySharpnessThreshold));
  const enhancedCanon = enhanceForRecognition(cropCanon, quality);

  // 1. Multi-domain visual embedding (single pass + 366-D spatial layout + adaptive 88% TTA)
  const tEmb0 = performance.now();
  let zVis;
  let sSharp;
  let sBlur;
  let sSpatial;
  let visualScores;

  if (useDinov2) {
    const [wS, wB, wSp] = getDomainWeights(sharpnessScore);
    const d0 = await scoreVisualDomains(enhancedCanon, excludePocket, wS, wB, wSp, sharpnessScore);
    zVis = d0.zVis;
    sSharp = d0.sSharp;
    sBlur = d0.sBlur;
    sSpatial = d0.sSpatial;

    let top1Z0 = -Infinity;
    const pkt = state.isPocket;
    for (let i = 0; i < count; i++) {
      if (excludePocket && pkt && pkt[i]) continue;
      if (zVis[i] > top1Z0) top1Z0 = zVis[i];
    }
    if (!Number.isFinite(top1Z0)) top1Z0 = 0;
    const top1Vis0 = zToCalibratedVisualScalar(top1Z0, v2.zSigmoidMid, v2.zSigmoidScale);

    // Multi-Crop TTA (88% center crop) on blurry or low-confidence shots
    if (sharpnessScore < v2.ttaTriggerSharpnessBelow || top1Vis0 < v2.ttaTriggerVisBelow) {
      const cropTta = centerCropCanonical(enhancedCanon, v2.ttaCropFrac);
      const dt = await scoreVisualDomains(cropTta, excludePocket, wS, wB, wSp, sharpnessScore);
      const offset = v2.ttaMarginOffset;
      for (let i = 0; i < count; i++) {
        const zt = dt.zVis[i] - offset;
        if (zt > zVis[i]) {
          zVis[i] = zt;
          sSharp[i] = dt.sSharp[i];
          sBlur[i] = dt.sBlur[i];
          sSpatial[i] = dt.sSpatial[i];
        }
      }
    }

    visualScores = zToCalibratedVisualArray(zVis, v2.zSigmoidMid, v2.zSigmoidScale);
  } else {
    zVis = new Float32Array(count);
    sSharp = new Float32Array(count);
    sBlur = new Float32Array(count);
    sSpatial = new Float32Array(count);
    visualScores = new Float32Array(count);
  }
  const embedMs = performance.now() - tEmb0;

  // 2. Multi-zone pHash + 2x2 color similarity
  const qPhash = computePhashBytes(enhancedCanon);
  const phashScores = new Float32Array(count);
  const colorScores = new Float32Array(count);
  const phIdx = state.phash;
  const inv64 = 1 / 64;
  const invColorDenom = 1 / (12 * 255);

  for (let i = 0; i < count; i++) {
    const off = i * 28;
    let hamFull = 0;
    for (let b = 0; b < 8; b++) hamFull += POPCOUNT[phIdx[off + b] ^ qPhash[b]];
    let hamArt = 0;
    for (let b = 8; b < 16; b++) hamArt += POPCOUNT[phIdx[off + b] ^ qPhash[b]];
    phashScores[i] = 0.45 * (1 - hamFull * inv64) + 0.55 * (1 - hamArt * inv64);

    let cDiff = 0;
    for (let b = 16; b < 28; b++) {
      const diff = phIdx[off + b] - qPhash[b];
      cDiff += diff < 0 ? -diff : diff;
    }
    const cSim = 1 - cDiff * invColorDenom;
    colorScores[i] = cSim > 0 ? cSim : 0;
  }

  // 3. Targeted OCR (automatically suppressed on blurry crops!)
  const tOcr0 = performance.now();
  let ocrInfo = {
    rawName: '',
    cleanedName: '',
    rawSerial: '',
    normalizedSerial: '',
    localPart: '',
    promoSetHint: null,
    setTotal: null,
    skippedLowSharpness: false,
  };
  if (useOcr) {
    ocrInfo = await runCardOcr(cropCanvas, { isBlurry });
  }
  const ocrMs = performance.now() - tOcr0;

  // 4. Shortlist & Visual-Gated Multi-Signal Fusion (mirrors ml/recognizer.py)
  const tRank0 = performance.now();
  const hasName = Boolean(ocrInfo.cleanedName && ocrInfo.cleanedName.length >= 3);
  const hasSerial = Boolean(ocrInfo.normalizedSerial);

  let mode;
  let weights;
  const baseScores = new Float32Array(count);
  if (!useDinov2) {
    mode = 'phash-only';
    weights = (hasName || hasSerial) ? { ...FUSION_CONFIG.weights.phashOnlyWithOcr } : { ...FUSION_CONFIG.weights.phashOnlyNoOcr };
    if (hasName !== hasSerial) {
      if (!hasName) weights.ocrName = 0;
      if (!hasSerial) weights.ocrSerial = 0;
      const wSum = weights.phash + weights.color + weights.ocrName + weights.ocrSerial;
      if (wSum > 0) {
        weights.phash /= wSum;
        weights.color /= wSum;
        weights.ocrName /= wSum;
        weights.ocrSerial /= wSum;
      }
    }
    for (let i = 0; i < count; i++) {
      baseScores[i] = (excludePocket && state.isPocket && state.isPocket[i])
        ? -1
        : (0.74 * phashScores[i] + 0.26 * colorScores[i]);
    }
  } else {
    if (hasName && hasSerial) {
      weights = FUSION_CONFIG.weights.fullWithOcr;
      mode = 'dinov2+phash+ocr';
    } else if (hasSerial) {
      weights = FUSION_CONFIG.weights.fullWithSerialOnly;
      mode = 'dinov2+phash+ocr';
    } else if (hasName) {
      weights = FUSION_CONFIG.weights.fullWithNameOnly;
      mode = 'dinov2+phash+ocr';
    } else if (isBlurry && FUSION_CONFIG.weights.blurNoOcr) {
      weights = FUSION_CONFIG.weights.blurNoOcr;
      mode = 'dinov2+phash';
    } else {
      weights = FUSION_CONFIG.weights.fullNoOcr;
      mode = 'dinov2+phash';
    }
    const bw = isBlurry && FUSION_CONFIG.weights.blurNoOcr
      ? FUSION_CONFIG.weights.blurNoOcr
      : FUSION_CONFIG.weights.fullNoOcr;
    for (let i = 0; i < count; i++) {
      baseScores[i] = (excludePocket && state.isPocket && state.isPocket[i])
        ? -1
        : (bw.visual * visualScores[i] + bw.phash * phashScores[i] + bw.color * colorScores[i]);
    }
  }

  // Select top shortlistSize indices via thresholded min-tracking
  const shortlistSize = Math.min(count, FUSION_CONFIG.retrieval.shortlistSize);
  const topIdx = new Int32Array(shortlistSize);
  const topVal = new Float32Array(shortlistSize);
  topVal.fill(-1);
  let minPos = 0;
  let minVal = -1;

  for (let i = 0; i < count; i++) {
    const s = baseScores[i];
    if (s > minVal) {
      topIdx[minPos] = i;
      topVal[minPos] = s;
      minVal = topVal[0];
      minPos = 0;
      for (let k = 1; k < shortlistSize; k++) {
        if (topVal[k] < minVal) {
          minVal = topVal[k];
          minPos = k;
        }
      }
    }
  }

  const pool = new Set();
  for (let k = 0; k < shortlistSize; k++) {
    if (topVal[k] >= 0) pool.add(topIdx[k]);
  }
  if (hasSerial) {
    for (const ridx of getOcrRescueIndices(ocrInfo, excludePocket)) pool.add(ridx);
  }

  let maxVis = 0;
  if (useDinov2) {
    for (const idx of pool) {
      if (visualScores[idx] > maxVis) maxVis = visualScores[idx];
    }
  }
  const { fullPowerGap, decaySpan, minGate } = FUSION_CONFIG.ocrVisualGate;

  const scored = [];
  for (const idx of pool) {
    const row = state.meta[idx];
    const visS = visualScores[idx];
    const phS = phashScores[idx];
    const colS = colorScores[idx];
    const nameS = hasName ? scoreOcrName(ocrInfo.cleanedName, row[1]) : 0;
    const serS = hasSerial ? scoreOcrSerial(ocrInfo, row[2], row[3], row[5]) : 0;

    let ocrGate = 1.0;
    if (useDinov2) {
      const vgap = Math.max(0, maxVis - visS);
      if (vgap > fullPowerGap) {
        ocrGate = Math.max(minGate, 1.0 - (vgap - fullPowerGap) / Math.max(1e-6, decaySpan));
      }
    }

    const score =
      weights.visual * visS +
      weights.phash * phS +
      weights.color * colS +
      ocrGate * (weights.ocrName * nameS + weights.ocrSerial * serS);

    const shClamp = Math.max(0, Math.min(1, sSharp[idx]));
    const blClamp = Math.max(0, Math.min(1, sBlur[idx]));
    const spClamp = Math.max(0, Math.min(1, sSpatial[idx]));

    scored.push({
      id: row[0],
      name: row[1],
      localId: row[2],
      setId: row[3],
      setName: row[4],
      setOfficial: row[5],
      imageBase: row[6],
      score: Math.round(score * 100000) / 100000,
      signals: {
        visual: Math.round(visS * 100000) / 100000,
        sharp: Math.round(shClamp * 100000) / 100000,
        blur: Math.round(blClamp * 100000) / 100000,
        spatial: Math.round(spClamp * 100000) / 100000,
        zVisual: Math.round(zVis[idx] * 10000) / 10000,
        phash: Math.round(phS * 100000) / 100000,
        color: Math.round(colS * 100000) / 100000,
        ocrName: Math.round(nameS * 100000) / 100000,
        ocrSerial: Math.round(serS * 100000) / 100000,
      },
    });
  }

  scored.sort((a, b) => b.score - a.score);
  const candidates = scored.slice(0, Math.max(1, topK));

  // 5. High-recall Look-Alike ambiguity detection (scans top-12 + catalog twins)
  const { lookAlikeWarning, lookAlikeReason } = computeLookAlike(scored.slice(0, 12), ocrInfo, useDinov2);

  const rankMs = performance.now() - tRank0;
  const totalMs = performance.now() - t0;

  const out = {
    candidates,
    lookAlikeWarning,
    lookAlikeReason,
    quality,
    ocr: {
      rawName: ocrInfo.rawName,
      rawSerial: ocrInfo.rawSerial,
      normalizedSerial: ocrInfo.normalizedSerial,
      setTotal: ocrInfo.setTotal,
      skippedLowSharpness: Boolean(ocrInfo.skippedLowSharpness),
    },
    mode,
    timingsMs: {
      total: Math.round(totalMs * 100) / 100,
      embed: Math.round(embedMs * 100) / 100,
      ocr: Math.round(ocrMs * 100) / 100,
      rank: Math.round(rankMs * 100) / 100,
    },
  };
  if (returnContext) {
    out._ctx = {
      visualScores,
      zVis,
      sSharp,
      sBlur,
      sSpatial,
      phashScores,
      colorScores,
      maxVis,
      wVis: weights.visual,
      wPh: weights.phash,
      wCol: weights.color,
      wOn: weights.ocrName,
      wOs: weights.ocrSerial,
      fullGap: fullPowerGap,
      decaySpan,
      minGate,
      hasName,
      ocrInfo,
    };
  }
  return out;
}

function computeLookAlike(rankedList, ocrInfo, useDinov2) {
  const la = FUSION_CONFIG.lookAlike;
  const dim = state.dim;
  if (!Array.isArray(rankedList) || rankedList.length < 2) {
    return { lookAlikeWarning: false, lookAlikeReason: null };
  }

  const c1 = rankedList[0];
  const c2 = rankedList[1];
  const v1 = c1.signals.visual;
  const v2 = c2.signals.visual;
  const b1 = basePokemonName(c1.name);

  let sameSpeciesRival = null;
  for (let k = 1; k < Math.min(12, rankedList.length); k++) {
    const ck = rankedList[k];
    if (ck.id === c1.id) continue;
    const sameBase = Boolean(b1 && basePokemonName(ck.name) === b1);
    const tokOverlap = !sameBase && wholeSpeciesOverlap(b1, ck.name);
    if (!sameBase && !tokOverlap) continue;
    const vk = ck.signals.visual;
    if (useDinov2) {
      if (sameBase && vk >= la.sameNameVisualMin && ((v1 - vk) <= la.sameNameVisualGap || (c1.score - ck.score) <= la.sameNameScoreGap)) {
        sameSpeciesRival = ck;
        break;
      }
      if (tokOverlap && vk >= la.sameNameVisualMin && (v1 - vk) <= la.speciesTokenGap) {
        sameSpeciesRival = ck;
        break;
      }
    } else if (sameBase && (c1.score - ck.score) <= la.sameNameScoreGap) {
      sameSpeciesRival = ck;
      break;
    }
  }

  let catalogTwin = null;
  if (!sameSpeciesRival && useDinov2 && b1 && state.idToIdx && state.speciesLookup) {
    const idx1 = state.idToIdx.get(c1.id);
    const peers = state.speciesLookup.get(b1);
    if (idx1 !== undefined && peers && peers.length > 1) {
      const off1 = idx1 * dim;
      const n1 = state.embNorms[idx1];
      let bestSim = -1;
      let bestPeer = -1;
      for (let p = 0; p < peers.length; p++) {
        const j = peers[p];
        if (j === idx1) continue;
        const offJ = j * dim;
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += state.embeddings[off1 + d] * state.embeddings[offJ + d];
        const cos = dot / (n1 * state.embNorms[j]);
        if (cos > bestSim) {
          bestSim = cos;
          bestPeer = j;
        }
      }
      if (bestSim >= la.catalogTwinCosine && bestPeer >= 0) {
        const tr = state.meta[bestPeer];
        catalogTwin = { id: tr[0], name: tr[1], localId: tr[2], setName: tr[4] };
      }
    }
  }

  if (sameSpeciesRival) {
    if (c1.signals.ocrSerial >= 0.95 && sameSpeciesRival.signals.ocrSerial < 0.5) {
      return {
        lookAlikeWarning: true,
        lookAlikeReason: `Near-identical artwork (${c1.name}: ${c1.setName} #${c1.localId} vs ${sameSpeciesRival.setName} #${sameSpeciesRival.localId}); disambiguated via OCR serial ${ocrInfo?.normalizedSerial || ''}.`,
      };
    }
    return {
      lookAlikeWarning: true,
      lookAlikeReason: `Multiple look-alike printings of ${c1.name} detected (${c1.setName} #${c1.localId} vs ${sameSpeciesRival.setName} #${sameSpeciesRival.localId}). Verify the set symbol and card number at the bottom.`,
    };
  }
  if (catalogTwin) {
    return {
      lookAlikeWarning: true,
      lookAlikeReason: `${c1.name} (${c1.setName} #${c1.localId}) has a visually close reprint/promo (${catalogTwin.setName} #${catalogTwin.localId}). Verify set symbol & card number.`,
    };
  }
  if (useDinov2 && (v2 - v1) >= la.visualTensionMargin) {
    return {
      lookAlikeWarning: true,
      lookAlikeReason: `Visual/OCR tension between ${c1.name} #${c1.localId} and ${c2.name} #${c2.localId}. Verify set symbol & card number.`,
    };
  }
  if (
    (useDinov2 && v1 >= la.visualMinHigh && (v1 - v2) <= la.visualTopMargin) ||
    (c1.score - c2.score) <= la.scoreTopMargin * 0.62
  ) {
    return {
      lookAlikeWarning: true,
      lookAlikeReason: `Top candidates are visually very close (${c1.name} #${c1.localId} vs ${c2.name} #${c2.localId}). Double-check card number & set symbol.`,
    };
  }
  return { lookAlikeWarning: false, lookAlikeReason: null };
}

function normalizeFreeRead(freeRead) {
  if (!freeRead || typeof freeRead !== 'object') return null;
  const text = String(freeRead.text || '').trim();
  if (text) {
    const parsed = parseSerialText(text);
    if (parsed && parsed.normalizedSerial) return parsed;
  }
  const nVal = freeRead.n;
  const dVal = freeRead.d;
  if (Number.isInteger(nVal) && Number.isInteger(dVal) && nVal >= 1 && dVal >= 10) {
    return {
      rawSerial: `${nVal}/${dVal}`,
      normalizedSerial: `${nVal}/${dVal}`,
      localPart: String(nVal),
      promoSetHint: null,
      setTotal: dVal,
    };
  }
  return null;
}

function hasSameSpeciesPair(cands) {
  const seen = new Set();
  for (const c of cands) {
    const b = basePokemonName(c?.name || '');
    if (!b) continue;
    if (seen.has(b)) return true;
    seen.add(b);
  }
  return false;
}

function buildCandidateFromCtx(idx, ctx) {
  const row = state.meta[idx];
  const visS = ctx.visualScores[idx];
  const phS = ctx.phashScores[idx];
  const colS = ctx.colorScores[idx];
  const ocrInfo = ctx.ocrInfo;
  const hasSerial = Boolean(ocrInfo.normalizedSerial);
  const nameS = ctx.hasName ? scoreOcrName(ocrInfo.cleanedName, row[1]) : 0;
  const serS = hasSerial ? scoreOcrSerial(ocrInfo, row[2], row[3], row[5]) : 0;
  const vgap = Math.max(0, ctx.maxVis - visS);
  const ocrGate = vgap <= ctx.fullGap
    ? 1.0
    : Math.max(ctx.minGate, 1.0 - (vgap - ctx.fullGap) / Math.max(1e-6, ctx.decaySpan));
  const score =
    ctx.wVis * visS +
    ctx.wPh * phS +
    ctx.wCol * colS +
    ocrGate * (ctx.wOn * nameS + ctx.wOs * serS);
  const shClamp = Math.max(0, Math.min(1, ctx.sSharp[idx]));
  const blClamp = Math.max(0, Math.min(1, ctx.sBlur[idx]));
  const spClamp = Math.max(0, Math.min(1, ctx.sSpatial[idx]));
  return {
    id: row[0],
    name: row[1],
    localId: row[2],
    setId: row[3],
    setName: row[4],
    setOfficial: row[5],
    imageBase: row[6],
    score: Math.round(score * 100000) / 100000,
    signals: {
      visual: Math.round(visS * 100000) / 100000,
      sharp: Math.round(shClamp * 100000) / 100000,
      blur: Math.round(blClamp * 100000) / 100000,
      spatial: Math.round(spClamp * 100000) / 100000,
      zVisual: Math.round(ctx.zVis[idx] * 10000) / 10000,
      phash: Math.round(phS * 100000) / 100000,
      color: Math.round(colS * 100000) / 100000,
      ocrName: Math.round(nameS * 100000) / 100000,
      ocrSerial: Math.round(serS * 100000) / 100000,
    },
  };
}

function skippedMarks() {
  return {
    checked: false,
    firstEdition: false,
    editionStampScore: 0.0,
    editionStampRegion: null,
    ecardReading: null,
    ecardReverseScore: 0.0,
    ecardBottom: 0.0,
    ecardLeft: 0.0,
  };
}

/**
 * Identifies a single straightened card crop (canonical ~245x342 canvas).
 * V4: altCrops quad rescue + smart-gated CRNN collector number reader + 2-mode verifier + vintage marks.
 * @param {HTMLCanvasElement|HTMLImageElement|ImageBitmap} cropCanvas
 * @param {{
 *   topK?: number,
 *   useOcr?: boolean,
 *   forcePhashOnly?: boolean,
 *   allow180Flip?: boolean,
 *   allow90Flip?: boolean,
 *   useVerifier?: boolean,
 *   verifierOptions?: object,
 *   useNumberReader?: boolean,
 *   useMarks?: boolean,
 *   includePocket?: boolean,
 *   qualityMetrics?: object|null,
 *   ringCrop?: HTMLCanvasElement|null,
 *   altCrops?: Array<HTMLCanvasElement>|null
 * }} [options]
 */
export async function identifyCard(cropCanvas, options = {}) {
  if (!state.indexLoaded) {
    await initScanner();
  }
  const canvas = sourceToCanvas(cropCanvas);
  const topK = options.topK ?? FUSION_CONFIG.retrieval.defaultTopK;
  const useOcr = options.useOcr !== false;
  const forcePhashOnly = Boolean(options.forcePhashOnly);
  const allow180Flip = options.allow180Flip !== false;
  const allow90Flip = options.allow90Flip !== false;
  const useVerifier = options.useVerifier !== false;
  const useNumberReader = options.useNumberReader !== false;
  const useMarks = options.useMarks !== false;
  const excludePocket = options.includePocket !== undefined
    ? !options.includePocket
    : Boolean(FUSION_CONFIG.excludePocketByDefault);
  const v2 = FUSION_CONFIG.v2;
  const nrCfg = FUSION_CONFIG.numberReader || {};
  const verCfg = FUSION_CONFIG.verifier || {};
  const useDinov2 = state.modelReady && !forcePhashOnly;
  const qualityMetrics = options.qualityMetrics || null;

  const nrMaxCands = Math.max(2, Math.round(nrCfg.maxCandidates ?? 8));
  const saPoolSize = Math.max(2, Math.round(verCfg.sameArtworkPoolSize ?? 6));
  const internalK = Math.max(topK, nrMaxCands, saPoolSize, 12);

  let winningCanvas = canvas;
  let res = await rankSingleOrientation(canvas, {
    topK: internalK,
    useOcr,
    forcePhashOnly,
    excludePocket,
    qualityMetrics,
    returnContext: true,
  });
  let bestZ0180 = res.candidates.length > 0 ? Number(res.candidates[0].signals.zVisual ?? 0) : 0;

  // Optional _ringCrop fallback view check when quad was blurry or borderline
  const altRing = options.ringCrop || cropCanvas?._ringCrop || canvas._ringCrop || null;
  if (altRing && useDinov2 && res.candidates.length > 0) {
    const sig0 = res.candidates[0].signals;
    const sh0 = Number(res.quality?.sharpnessScore ?? 100);
    if (sh0 < v2.ringCropTriggerSharpnessBelow || sig0.visual < v2.ringCropTriggerVisBelow) {
      const ringCanvas = sourceToCanvas(altRing);
      if (altRing._ocrCanvas && !ringCanvas._ocrCanvas) ringCanvas._ocrCanvas = altRing._ocrCanvas;
      const resRing = await rankSingleOrientation(ringCanvas, {
        topK: internalK,
        useOcr,
        forcePhashOnly,
        excludePocket,
        returnContext: true,
      });
      if (resRing.candidates.length > 0) {
        const r0 = resRing.candidates[0];
        const o0 = res.candidates[0];
        const zRing = Number(r0.signals.zVisual ?? 0);
        const zOrig = Number(o0.signals.zVisual ?? 0);
        const ringUnlockedOcr =
          r0.signals.ocrSerial >= 0.75 &&
          o0.signals.ocrSerial < 0.5 &&
          zRing >= zOrig - 0.15;
        if (zRing >= zOrig + v2.ringCropWinMargin || ringUnlockedOcr) {
          mergeTimings(res, resRing);
          res = resRing;
          winningCanvas = ringCanvas;
          if (zRing > bestZ0180) bestZ0180 = zRing;
        } else {
          mergeTimings(resRing, res);
        }
      }
    }
  }

  // V4 altCrops Quad Rescue (center-card 0.80 & full-card 0.04) on non-ring low-conf/coarse/tiny/fallback
  const quadRescueMeta = { tried: false, swapped: false, source: null };
  const alts = options.altCrops || cropCanvas?._altCrops || canvas._altCrops || null;
  if (Array.isArray(alts) && alts.length > 0 && useDinov2 && res.candidates.length > 0) {
    const sig0 = res.candidates[0].signals;
    const primZ = Number(sig0.zVisual ?? 0);
    const primVis = Number(sig0.visual ?? 0);
    const altTrigZ = Number(v2.altCropTriggerZBelow ?? 4.8);
    const altTrigVis = Number(v2.altCropTriggerVisBelow ?? 0.72);
    if ((primZ < altTrigZ || primVis < altTrigVis) && Number(sig0.ocrSerial ?? 0) === 0) {
      quadRescueMeta.tried = true;
      const altWinMargin = Number(v2.altCropWinMarginZ ?? 99.0);
      const altUnlockNameMin = Number(v2.altCropUnlockOcrNameMin ?? 0.55);
      const altUnlockNameMaxOrig = Number(v2.altCropUnlockOcrNameMaxOrig ?? 0.25);
      const altUnlockNameZDrop = Number(v2.altCropUnlockOcrMaxZDrop ?? 1.35);
      const altUnlockMinZ = Number(v2.altCropUnlockMinZ ?? 3.5);
      const orig0 = res.candidates[0];
      let bestAltRes = null;
      let bestAltCanvas = null;
      let bestAltSrc = null;
      let bestAltPrio = -1;
      let bestAltZ = -Infinity;

      for (const altItem of alts) {
        if (!altItem) continue;
        const altCanvas = sourceToCanvas(altItem);
        if (altItem._ocrCanvas && !altCanvas._ocrCanvas) altCanvas._ocrCanvas = altItem._ocrCanvas;
        const altSrcTag = String(altItem._altSource || altItem.altSource || 'alt');
        const resAlt = await rankSingleOrientation(altCanvas, {
          topK: internalK,
          useOcr,
          forcePhashOnly,
          excludePocket,
          returnContext: true,
        });
        mergeTimings(resAlt, res);
        if (resAlt.candidates.length === 0) continue;
        const a0 = resAlt.candidates[0];
        const zAlt = Number(a0.signals.zVisual ?? 0);
        if (zAlt > bestZ0180) bestZ0180 = zAlt;

        const altUnlockedSer =
          Number(a0.signals.ocrSerial ?? 0) >= 0.75 &&
          Number(orig0.signals.ocrSerial ?? 0) < 0.50 &&
          zAlt >= primZ - 0.15;
        const altUnlockedName =
          altUnlockNameMin > 0 &&
          Number(a0.signals.ocrName ?? 0) >= altUnlockNameMin &&
          Number(orig0.signals.ocrName ?? 0) < altUnlockNameMaxOrig &&
          zAlt >= altUnlockMinZ &&
          zAlt >= primZ - altUnlockNameZDrop;
        const altWinsZ = zAlt >= primZ + altWinMargin;
        if (altWinsZ || altUnlockedSer || altUnlockedName) {
          const prio = altUnlockedSer ? 3 : (altWinsZ ? 2 : 1);
          if (prio > bestAltPrio || (prio === bestAltPrio && zAlt > bestAltZ)) {
            bestAltPrio = prio;
            bestAltZ = zAlt;
            bestAltRes = resAlt;
            bestAltCanvas = altCanvas;
            bestAltSrc = altSrcTag;
          }
        }
      }
      if (bestAltRes && bestAltCanvas) {
        bestAltRes.timingsMs = { ...res.timingsMs };
        res = bestAltRes;
        winningCanvas = bestAltCanvas;
        quadRescueMeta.swapped = true;
        quadRescueMeta.source = bestAltSrc;
      }
    }
  }

  // Automatic 180-degree flip check using apples-to-apples orientation scoring (0.80*visual + 0.20*phash)
  if (allow180Flip && useDinov2 && res.candidates.length > 0) {
    const sig0 = res.candidates[0].signals;
    const scoreGap = res.candidates.length >= 2 ? (res.candidates[0].score - res.candidates[1].score) : 1.0;
    const origInvCue = hasUpsideDownCue(res.ocr.rawSerial) && !res.ocr.rawName;
    const lowConfNoOcr =
      sig0.visual < FUSION_CONFIG.retrieval.try180FlipBelowVisual &&
      sig0.phash < FUSION_CONFIG.retrieval.try180FlipBelowPhash &&
      sig0.ocrSerial < 0.5 &&
      sig0.ocrName < 0.70;
    const symTieNoOcr =
      scoreGap <= FUSION_CONFIG.retrieval.try180FlipTieMargin &&
      sig0.ocrSerial === 0 &&
      Number(sig0.zVisual ?? 0) < (FUSION_CONFIG.retrieval.try180FlipTieMaxZ ?? 5.2);

    if (origInvCue || lowConfNoOcr || symTieNoOcr) {
      const flipped = rotateCanvas180(winningCanvas);
      const resFlip = await rankSingleOrientation(flipped, {
        topK: internalK,
        useOcr,
        forcePhashOnly,
        excludePocket,
        returnContext: true,
      });
      if (resFlip.candidates.length > 0) {
        const f0 = resFlip.candidates[0];
        const orig0 = res.candidates[0];
        const zFlip = Number(f0.signals.zVisual ?? 0);
        if (zFlip > bestZ0180) bestZ0180 = zFlip;
        const flipInvCue = hasUpsideDownCue(resFlip.ocr.rawSerial) && !resFlip.ocr.rawName;
        const orientOrig = 0.80 * orig0.signals.visual + 0.20 * orig0.signals.phash;
        const orientFlip = 0.80 * f0.signals.visual + 0.20 * f0.signals.phash;
        const unlockedOcr =
          ((f0.signals.ocrSerial >= 0.75 && orig0.signals.ocrSerial < 0.5) ||
            (f0.signals.ocrName >= 0.80 && orig0.signals.ocrName < 0.5)) &&
          f0.signals.visual >= orig0.signals.visual - 0.02;
        const uprightOcrGuard =
          (orig0.signals.ocrName >= 0.50 && f0.signals.ocrName < 0.30) ||
          (orig0.signals.ocrSerial >= 0.50 && f0.signals.ocrSerial < 0.30);
        const strongOrientWin =
          orientFlip >= orientOrig + FUSION_CONFIG.retrieval.flipOrientGainMin &&
          !(flipInvCue && !origInvCue) &&
          !uprightOcrGuard;

        if (strongOrientWin || (unlockedOcr && !flipInvCue)) {
          mergeTimings(res, resFlip);
          res = resFlip;
          winningCanvas = flipped;
        } else {
          mergeTimings(resFlip, res);
        }
      }
    }
  }

  // Selective 90/270 orientation rescue (only when low-confidence AND no OCR name/serial)
  if (allow90Flip && useDinov2 && res.candidates.length > 0) {
    const sig0 = res.candidates[0].signals;
    const retCfg = FUSION_CONFIG.retrieval;
    const maxZ90 = retCfg.try90FlipMaxZ ?? 4.2;
    const maxOcrName90 = retCfg.try90FlipMaxOcrName ?? 0.35;
    const winMargin90 = retCfg.try90FlipWinMarginZ ?? 0.80;
    if (bestZ0180 < maxZ90 && sig0.ocrSerial === 0 && sig0.ocrName < maxOcrName90) {
      let bestSideRes = null;
      let bestSideCanvas = null;
      let bestSideZ = -Infinity;
      for (const deg of [90, 270]) {
        const rotCanvas = rotateCanvas90(winningCanvas, deg);
        const resRot = await rankSingleOrientation(rotCanvas, {
          topK: internalK,
          useOcr,
          forcePhashOnly,
          excludePocket,
          returnContext: true,
        });
        mergeTimings(resRot, res);
        if (resRot.candidates.length > 0) {
          const zR = Number(resRot.candidates[0].signals.zVisual ?? 0);
          if (zR > bestSideZ) {
            bestSideZ = zR;
            bestSideRes = resRot;
            bestSideCanvas = rotCanvas;
          }
        }
      }
      if (bestSideRes && bestSideCanvas && bestSideZ >= bestZ0180 + winMargin90) {
        bestSideRes.timingsMs = { ...res.timingsMs };
        res = bestSideRes;
        winningCanvas = bestSideCanvas;
      }
    }
  }

  const rankCtx = res._ctx || null;
  delete res._ctx;

  // V4 Smart-Gated Neural Collector Number CRNN (CardCorpus INT8 ONNX WASM)
  const nrEnabled = Boolean(nrCfg.enabled ?? true) && useNumberReader;
  const nrGrid = String(nrCfg.grid || 'balanced');
  const nrTrigGap = Number(nrCfg.triggerScoreGap ?? 0.12);
  const nrTrigVis = Number(nrCfg.triggerVisualBelow ?? 0.80);
  const nrVotesGate = Math.round(nrCfg.votesGate ?? 5);
  const nrNumfitGate = Number(nrCfg.numfitGate ?? -6.5);
  const nrNumfitScale = Math.max(1e-4, Number(nrCfg.numfitScale ?? 5.0));
  const nrAbstainVotes = Math.round(nrCfg.abstainVotes ?? 10);
  const nrAbstainMargin = Number(nrCfg.abstainMargin ?? 0.8);
  const nrFitSameSpecies = Boolean(nrCfg.fitSameSpeciesOnly ?? true);
  const nrFitVisGap = Number(nrCfg.fitVisualGap ?? 0.08);
  const nrFitWeight = Number(nrCfg.fitWeight ?? 0.12);
  const nrFreeWeight = Number(nrCfg.freeWeight ?? 0.18);
  const nrFreeVisGap = Number(nrCfg.freeVisualGap ?? 0.15);

  const nrMeta = {
    ran: false,
    grid: nrGrid,
    freeRead: null,
    appliedFit: false,
    appliedFree: false,
    bestLl: null,
    margin: null,
  };
  let cands = res.candidates || [];
  if (nrEnabled && useOcr && useDinov2 && isNumberReaderReady() && cands.length >= 2) {
    const c0 = cands[0];
    const c1 = cands[1];
    const vis0 = Number(c0.signals.visual ?? 0);
    const clearOcrTop =
      Number(c0.signals.ocrSerial ?? 0) >= 0.95 &&
      Number(c1.signals.ocrSerial ?? 0) < 0.50;
    let nrTargets = cands.slice(0, nrMaxCands);
    const shouldRunNr = !clearOcrTop && (
      Boolean(res.lookAlikeWarning) ||
      (c0.score - c1.score) <= nrTrigGap ||
      vis0 < nrTrigVis ||
      hasSameSpeciesPair(nrTargets)
    );
    if (shouldRunNr) {
      const tNr0 = performance.now();
      let nrRes = { ok: false, freeRead: null, fit: {} };
      try {
        nrRes = await readCardNumberAndFit(winningCanvas, nrTargets, { grid: nrGrid });
      } catch (_) {
        nrRes = { ok: false, freeRead: null, fit: {} };
      }
      const nrMs = performance.now() - tNr0;
      res.timingsMs.numberReader = Math.round(nrMs * 100) / 100;
      res.timingsMs.total = Math.round(((res.timingsMs.total || 0) + nrMs) * 100) / 100;

      if (nrRes && nrRes.ok) {
        const oldTop1Id = c0.id;
        const freeRead = nrRes.freeRead || null;
        const fitMap = nrRes.fit || {};
        nrMeta.ran = true;
        nrMeta.freeRead = freeRead;
        const votes = freeRead ? Number(freeRead.votes ?? 0) : 0;

        // Free-read shortlist rescue + crnnFree boost (guarded by votesGate & freeVisualGap)
        if (nrFreeWeight > 0 && votes >= nrVotesGate) {
          const ocrFree = normalizeFreeRead(freeRead);
          if (ocrFree && ocrFree.normalizedSerial) {
            const maxVis = rankCtx ? Number(rankCtx.maxVis) : vis0;
            const freeFloor = maxVis - nrFreeVisGap;
            if (rankCtx) {
              const presentIds = new Set(cands.map((c) => c.id));
              for (const ridx of getOcrRescueIndices(ocrFree, excludePocket)) {
                const rcid = state.meta[ridx][0];
                if (presentIds.has(rcid)) continue;
                if (rankCtx.visualScores[ridx] >= freeFloor) {
                  cands.push(buildCandidateFromCtx(ridx, rankCtx));
                  presentIds.add(rcid);
                }
              }
            }
            let freeHitAny = false;
            for (const c of cands) {
              if (Number(c.signals.visual ?? 0) < freeFloor) continue;
              const fSc = Number(scoreOcrSerial(ocrFree, c.localId, c.setId, c.setOfficial));
              if (fSc > 0) {
                c.signals.crnnFree = Math.round(fSc * 100000) / 100000;
                c.score = Math.round(((1.0 - nrFreeWeight) * c.score + nrFreeWeight * fSc) * 100000) / 100000;
                freeHitAny = true;
              } else {
                c.signals.crnnFree = 0.0;
                c.score = Math.round(((1.0 - nrFreeWeight) * c.score) * 100000) / 100000;
              }
            }
            if (freeHitAny) {
              nrMeta.appliedFree = true;
              cands.sort((a, b) => b.score - a.score);
              nrTargets = cands.slice(0, nrMaxCands);
            } else {
              const invFree = 1.0 / Math.max(1e-6, 1.0 - nrFreeWeight);
              for (const c of cands) {
                if ('crnnFree' in c.signals) {
                  c.score = Math.round((c.score * invFree) * 100000) / 100000;
                  delete c.signals.crnnFree;
                }
              }
            }
          }
        }

        // Constrained CTC fit() fusion (strictly same-species + visual-gated + abstain-guarded)
        if (nrFitWeight > 0 && Object.keys(fitMap).length >= 2) {
          const topC = cands[0];
          const topBase = basePokemonName(topC?.name || '');
          const topVis = Number(topC.signals.visual ?? 0);
          const fitSlots = [];
          for (let si = 0; si < nrTargets.length; si++) {
            const c = nrTargets[si];
            if (!(c.id in fitMap) || !Number.isFinite(Number(fitMap[c.id]))) continue;
            if (nrFitSameSpecies && (!topBase || basePokemonName(c.name || '') !== topBase)) continue;
            if (si > 0 && (topVis - Number(c.signals.visual ?? 0)) > nrFitVisGap) continue;
            fitSlots.push([si, c]);
          }
          if (fitSlots.length >= 2 && fitSlots[0][0] === 0) {
            const fitVals = fitSlots.map(([, c]) => Number(fitMap[c.id])).sort((a, b) => b - a);
            const bestLl = fitVals[0];
            const secondLl = fitVals[1];
            const margin = bestLl - secondLl;
            nrMeta.bestLl = Math.round(bestLl * 1000) / 1000;
            nrMeta.margin = Math.round(margin * 1000) / 1000;
            const abstain = votes < nrAbstainVotes && margin < nrAbstainMargin;
            if (bestLl >= nrNumfitGate && !abstain) {
              const fitSlotIndices = fitSlots.map(([si]) => si);
              const fitCands = fitSlots.map(([, c]) => c);
              for (const c of fitCands) {
                const llI = Number(fitMap[c.id]);
                const cf = Math.exp(Math.max(-20, Math.min(0, (llI - bestLl) / nrNumfitScale)));
                c.signals.crnnFit = Math.round(cf * 100000) / 100000;
                c.score = Math.round(((1.0 - nrFitWeight) * c.score + nrFitWeight * cf) * 100000) / 100000;
              }
              fitCands.sort((a, b) => b.score - a.score);
              for (let i = 0; i < fitSlotIndices.length; i++) {
                cands[fitSlotIndices[i]] = fitCands[i];
              }
              res.candidates = cands;
              nrMeta.appliedFit = true;
            }
          }
        }

        if (nrMeta.appliedFree && !nrMeta.appliedFit) {
          res.candidates = cands;
        }
        if ((nrMeta.appliedFit || nrMeta.appliedFree) && res.candidates[0].id !== oldTop1Id) {
          const laNext = computeLookAlike(res.candidates, res.ocr || {}, useDinov2);
          if (laNext.lookAlikeWarning) {
            res.lookAlikeWarning = true;
            res.lookAlikeReason = laNext.lookAlikeReason;
          }
        }
      }
    }
  }

  res.numberReader = nrMeta;
  res.quadRescue = quadRescueMeta;

  // Two-Mode Glare-Masked Visual Verifier (offline-safe no-op):
  //   Mode A: Same-Species Reprint (sameArtworkMode=true, 160x224, maxShift=3, runs EVEN when vis0 >= 0.78!)
  //   Mode B: General V3 Top-5 glare-masked verifier (sameArtworkMode=false, vis0 < 0.78)
  const verEnabled = Boolean(verCfg.enabled ?? true) && useVerifier;
  const verWeight = Number(verCfg.weight ?? 0.24);
  const verMaxPrints = Math.max(2, Math.round(verCfg.maxPrints ?? 5));
  const verMaxVis = Number(verCfg.maxVisualToRun ?? 0.78);
  const verGap = Number(verCfg.triggerScoreGap ?? 0.10);
  const verVisBelow = Number(verCfg.triggerVisualBelow ?? 0.72);
  const verClearOcr1 = Number(verCfg.clearOcrSerialTop1 ?? 0.95);
  const verClearOcr2 = Number(verCfg.clearOcrSerialTop2Below ?? 0.50);
  const verMinOk = Math.max(2, Math.round(verCfg.minOkCandidates ?? 2));

  const saEnabled = Boolean(verCfg.sameArtworkEnabled ?? true);
  const saMinSibs = Math.max(2, Math.round(verCfg.sameArtworkMinSiblings ?? 2));
  const saMaxPrints = Math.max(2, Math.round(verCfg.sameArtworkMaxPrints ?? 5));
  const saScoreGap = Number(verCfg.sameArtworkScoreGap ?? 0.05);
  const saVisGap = Number(verCfg.sameArtworkVisualGap ?? 0.06);
  const saMinMargin = Number(verCfg.sameArtworkMinMargin ?? 0.12);
  const saFallbackGen = Boolean(verCfg.sameArtworkFallbackGeneral ?? true);
  const saCrnnSep = Number(verCfg.sameArtworkCrnnFitSep ?? 0.35);
  const saWeight = Number(verCfg.sameArtworkWeight ?? 0.24);

  let verifierMeta = { ran: false, mode: null, weight: 0.0, countOk: 0 };
  cands = res.candidates || [];
  if (verEnabled && useDinov2 && cands.length >= 2) {
    let c0 = cands[0];
    let c1 = cands[1];
    let vis0 = Number(c0.signals.visual ?? 0);
    const base0 = basePokemonName(c0.name || '');
    const winVerQuery = ensureCanonicalCanvas(winningCanvas);
    if (winningCanvas._ocrCanvas && !winVerQuery._ocrCanvas) {
      winVerQuery._ocrCanvas = winningCanvas._ocrCanvas;
    }

    const siblingSlots = [];
    if (saEnabled && base0 && saWeight > 0) {
      for (let slotI = 0; slotI < Math.min(saPoolSize, cands.length); slotI++) {
        const cand = cands[slotI];
        if (basePokemonName(cand.name || '') !== base0) continue;
        const sDiff = c0.score - cand.score;
        const vDiff = vis0 - Number(cand.signals.visual ?? 0);
        if (slotI === 0 || sDiff <= saScoreGap || vDiff <= saVisGap) {
          siblingSlots.push([slotI, cand]);
        }
      }
    }

    let saClearOcr = false;
    let saClearCrnn = false;
    if (siblingSlots.length >= saMinSibs) {
      const s0 = siblingSlots[0][1];
      const s1 = siblingSlots[1][1];
      saClearOcr =
        (Number(s0.signals.ocrSerial ?? 0) >= verClearOcr1 && Number(s1.signals.ocrSerial ?? 0) < verClearOcr2) ||
        (Number(s0.signals.crnnFree ?? 0) >= 0.95 && Number(s1.signals.crnnFree ?? 0) < 0.50);
      saClearCrnn = Boolean(
        nrMeta.appliedFit &&
        (Number(s0.signals.crnnFit ?? 0) - Number(s1.signals.crnnFit ?? 0)) >= saCrnnSep
      );
    }

    const runSameArt = saEnabled && siblingSlots.length >= saMinSibs && saWeight > 0 && !saClearOcr && !saClearCrnn;
    let appliedSameArt = false;
    if (runSameArt) {
      const tVer0 = performance.now();
      const activeSlots = siblingSlots.slice(0, saMaxPrints);
      const slotIndices = activeSlots.map(([si]) => si);
      const verTargets = activeSlots.map(([, c]) => c);
      let verResults = [];
      try {
        const userVerOpts = options.verifierOptions || {};
        verResults = await verifyCandidates(winVerQuery, verTargets, {
          ...userVerOpts,
          config: { ...(userVerOpts.config || {}), maxPrints: saMaxPrints, sameArtworkMode: true },
        });
      } catch (_) {
        verResults = [];
      }
      const verMs = performance.now() - tVer0;
      res.timingsMs.verify = Math.round(((res.timingsMs.verify || 0) + verMs) * 100) / 100;
      res.timingsMs.total = Math.round(((res.timingsMs.total || 0) + verMs) * 100) / 100;

      const okList = verResults.filter((v) => v && v.ok);
      const countOk = okList.length;
      verifierMeta = { ran: true, mode: 'same-artwork', weight: 0.0, countOk };
      if (countOk >= verMinOk) {
        const verById = new Map(verResults.map((v) => [v.id, v]));
        if (verById.get(verTargets[0].id)?.ok && verById.get(verTargets[1].id)?.ok) {
          const okScores = okList.map((v) => Number(v.score)).sort((a, b) => b - a);
          const verMargin = okScores[0] - okScores[1];
          verifierMeta.margin = Math.round(verMargin * 10000) / 10000;
          if (verMargin >= saMinMargin) {
            const oldTop1Id = cands[0].id;
            const meanOk = okScores.reduce((acc, s) => acc + s, 0) / countOk;
            for (const c of verTargets) {
              const vr = verById.get(c.id);
              if (vr && vr.ok) {
                const vSc = Number(vr.score);
                c.signals.verifier = Math.round(vSc * 100000) / 100000;
                c.score = Math.round(((1.0 - saWeight) * c.score + saWeight * vSc) * 100000) / 100000;
              } else if (vr) {
                c.score = Math.round(((1.0 - saWeight) * c.score + saWeight * meanOk) * 100000) / 100000;
              }
            }
            verTargets.sort((a, b) => b.score - a.score);
            for (let i = 0; i < slotIndices.length; i++) {
              cands[slotIndices[i]] = verTargets[i];
            }
            res.candidates = cands;
            verifierMeta.weight = saWeight;
            appliedSameArt = true;

            const newC0 = res.candidates[0];
            if (newC0.id !== oldTop1Id) {
              const wasWarned = Boolean(res.lookAlikeWarning);
              const laNext = computeLookAlike(res.candidates, res.ocr || {}, useDinov2);
              if (laNext.lookAlikeWarning) {
                res.lookAlikeWarning = true;
                res.lookAlikeReason = laNext.lookAlikeReason;
              } else if (wasWarned) {
                const newC1 = res.candidates[1];
                res.lookAlikeWarning = true;
                res.lookAlikeReason = `Close candidates refined by visual verifier (${newC0.name} ${newC0.setName} #${newC0.localId} vs ${newC1.name} ${newC1.setName} #${newC1.localId}). Verify set symbol & card number.`;
              }
            }
          }
        }
      }
    }

    c0 = res.candidates[0];
    c1 = res.candidates[1];
    vis0 = Number(c0.signals.visual ?? 0);
    const genClearOcr =
      (Number(c0.signals.ocrSerial ?? 0) >= verClearOcr1 && Number(c1.signals.ocrSerial ?? 0) < verClearOcr2) ||
      (Number(c0.signals.crnnFree ?? 0) >= 0.95 && Number(c1.signals.crnnFree ?? 0) < 0.50);
    const genClearCrnn = Boolean(
      nrMeta.appliedFit &&
      (Number(c0.signals.crnnFit ?? 0) - Number(c1.signals.crnnFit ?? 0)) >= saCrnnSep
    );
    const runGeneral = !appliedSameArt && (!runSameArt || saFallbackGen) && verWeight > 0 && !genClearOcr && !genClearCrnn && (vis0 < verMaxVis) && (
      ((c0.score - c1.score) <= verGap) ||
      Boolean(res.lookAlikeWarning) ||
      (vis0 < verVisBelow)
    );

    if (runGeneral) {
      const tVer0 = performance.now();
      const lim = Math.min(verMaxPrints, cands.length);
      const slotIndices = [];
      const verTargets = [];
      for (let si = 0; si < lim; si++) {
        slotIndices.push(si);
        verTargets.push(cands[si]);
      }
      let verResults = [];
      try {
        const userVerOpts = options.verifierOptions || {};
        verResults = await verifyCandidates(winVerQuery, verTargets, {
          ...userVerOpts,
          config: { ...(userVerOpts.config || {}), maxPrints: verMaxPrints, sameArtworkMode: false },
        });
      } catch (_) {
        verResults = [];
      }
      const verMs = performance.now() - tVer0;
      res.timingsMs.verify = Math.round(((res.timingsMs.verify || 0) + verMs) * 100) / 100;
      res.timingsMs.total = Math.round(((res.timingsMs.total || 0) + verMs) * 100) / 100;

      const okList = verResults.filter((v) => v && v.ok);
      const countOk = okList.length;
      verifierMeta = { ran: true, mode: 'general', weight: 0.0, countOk };

      if (countOk >= verMinOk) {
        const verById = new Map(verResults.map((v) => [v.id, v]));
        if (verById.get(verTargets[0].id)?.ok && verById.get(verTargets[1].id)?.ok) {
          const oldTop1Id = cands[0].id;
          const meanOk = okList.reduce((acc, v) => acc + Number(v.score), 0) / countOk;
          for (const c of verTargets) {
            const vr = verById.get(c.id);
            if (vr && vr.ok) {
              const vSc = Number(vr.score);
              c.signals.verifier = Math.round(vSc * 100000) / 100000;
              c.score = Math.round(((1.0 - verWeight) * c.score + verWeight * vSc) * 100000) / 100000;
            } else if (vr) {
              c.score = Math.round(((1.0 - verWeight) * c.score + verWeight * meanOk) * 100000) / 100000;
            }
          }
          verTargets.sort((a, b) => b.score - a.score);
          for (let i = 0; i < slotIndices.length; i++) {
            cands[slotIndices[i]] = verTargets[i];
          }
          res.candidates = cands;
          verifierMeta.weight = verWeight;

          const newC0 = res.candidates[0];
          if (newC0.id !== oldTop1Id) {
            const wasWarned = Boolean(res.lookAlikeWarning);
            const laNext = computeLookAlike(res.candidates, res.ocr || {}, useDinov2);
            if (laNext.lookAlikeWarning) {
              res.lookAlikeWarning = true;
              res.lookAlikeReason = laNext.lookAlikeReason;
            } else if (wasWarned) {
              const newC1 = res.candidates[1];
              res.lookAlikeWarning = true;
              res.lookAlikeReason = `Close candidates refined by visual verifier (${newC0.name} ${newC0.setName} #${newC0.localId} vs ${newC1.name} ${newC1.setName} #${newC1.localId}). Verify set symbol & card number.`;
            }
          }
        }
      }
    }
  }

  res.verifier = verifierMeta;

  // Final slice to requested topK before marks detection
  res.candidates = res.candidates.slice(0, Math.max(1, topK));

  // Vintage Marks (0.0 ms skip on modern sets; WOTC 1st Ed & e-Card reverse strips)
  if (useMarks && res.candidates.length > 0) {
    const tM0 = performance.now();
    let marksRes;
    try {
      marksRes = detectCardMarks(winningCanvas, res.candidates[0]);
    } catch (_) {
      marksRes = skippedMarks();
    }
    const marksMs = performance.now() - tM0;
    if (marksRes && marksRes.checked) {
      res.timingsMs.marks = Math.round(marksMs * 100) / 100;
      res.timingsMs.total = Math.round(((res.timingsMs.total || 0) + marksMs) * 100) / 100;
    }
    res.marks = marksRes || skippedMarks();
  } else {
    res.marks = skippedMarks();
  }

  return res;
}
