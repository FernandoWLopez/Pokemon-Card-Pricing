/**
 * Browser-side Pokémon Card Scanner Engine (pure zero-build ES6 module).
 *
 * Implements CONTRACTS.md verbatim:
 *   - initScanner(onProgress)
 *   - getScannerStatus()
 *   - searchCatalog(query, limit)
 *   - detectCardsInImage(source, options)
 *   - identifyCard(cropCanvas, options)
 *
 * Features:
 *   - Native DecompressionStream('gzip') decompression of docs/data/*.gz
 *   - IndexedDB persistence for instant repeat visits
 *   - Instant pHash+color recognition while onnx-community/dinov2-small loads lazily
 *     via @huggingface/transformers v3 (WebGPU with automatic WASM fallback)
 *   - Bit-exact 28-byte multi-zone pHash/color parity with ml/phash.py
 *   - Identical fusion weights & look-alike detection rules as ml/fusion_config.json
 */

import {
  CANONICAL_W,
  CANONICAL_H,
  detectCardsInCanvas,
  sourceToCanvas,
} from './quad-detector.js';
import {
  normalizeAlnum,
  stripLeadingZeros,
  runCardOcr,
  scoreOcrName,
  scoreOcrSerial,
} from './ocr-parser.js';

const TRANSFORMERS_CDN_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.2/dist/transformers.min.js';
const IDB_NAME = 'pokemon-card-scanner-index';
const IDB_VERSION = 1;
const IDB_STORE = 'blobs';

// Mirrors ml/fusion_config.json v3.0.0 identically
const FUSION_CONFIG = {
  dinov2InputSize: 224,
  imagenetMean: [0.485, 0.456, 0.406],
  imagenetStd: [0.229, 0.224, 0.225],
  excludePocketByDefault: true,
  phash: {
    fullWeight: 0.45,
    artworkWeight: 0.55,
    artworkBox: [0.08, 0.12, 0.92, 0.52],
  },
  retrieval: {
    shortlistSize: 180,
    ocrRescueLimit: 30,
    defaultTopK: 5,
    try180FlipBelowVisual: 0.78,
    try180FlipBelowPhash: 0.72,
    try180FlipTieMargin: 0.03,
    flipOrientGainMin: 0.045,
  },
  ocrVisualGate: {
    fullPowerGap: 0.08,
    decaySpan: 0.14,
    minGate: 0.15,
  },
  weights: {
    fullWithOcr: { visual: 0.58, phash: 0.06, color: 0.04, ocrName: 0.12, ocrSerial: 0.20 },
    fullWithNameOnly: { visual: 0.72, phash: 0.06, color: 0.05, ocrName: 0.17, ocrSerial: 0.00 },
    fullWithSerialOnly: { visual: 0.66, phash: 0.06, color: 0.04, ocrName: 0.00, ocrSerial: 0.24 },
    fullNoOcr: { visual: 0.87, phash: 0.07, color: 0.06, ocrName: 0.00, ocrSerial: 0.00 },
    phashOnlyWithOcr: { visual: 0.00, phash: 0.42, color: 0.16, ocrName: 0.18, ocrSerial: 0.24 },
    phashOnlyNoOcr: { visual: 0.00, phash: 0.74, color: 0.26, ocrName: 0.00, ocrSerial: 0.00 },
  },
  lookAlike: {
    visualTopMargin: 0.035,
    visualMinHigh: 0.84,
    scoreTopMargin: 0.045,
    sameNameVisualMin: 0.64,
    sameNameVisualGap: 0.15,
    sameNameScoreGap: 0.14,
    speciesTokenGap: 0.11,
    catalogTwinCosine: 0.82,
    visualTensionMargin: 0.02,
  },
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

// Engine singleton state
const state = {
  manifest: null,
  meta: null,           // Array<[id, name, localId, setId, setName, setOfficial, imageBase]>
  embeddings: null,     // Int8Array (count * 384)
  embNorms: null,       // Float32Array (count) - L2 norm of raw int8 vectors
  phash: null,          // Uint8Array (count * 28)
  isPocket: null,       // Uint8Array (count) - 1 if digital TCG Pocket card
  idToIdx: null,        // Map<string, number>
  speciesLookup: null,  // Map<string, number[]>
  serialLookup: null,   // Map<string, number[]>
  count: 0,
  dim: 384,
  indexLoaded: false,
  modelReady: false,
  modelLoading: false,
  modelBackend: null,
  model: null,
  TensorClass: null,
  mode: 'loading',      // 'loading' | 'phash-ready' | 'full-ready' | 'error'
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
  // Resolves relative to docs/ (works both at root / and GitHub Pages /<repo>/)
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

  // Handle servers that already transparently gunzipped or raw gzip bytes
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

function buildAuxLookups() {
  const count = state.count;
  const dim = state.dim;
  const emb = state.embeddings;
  const norms = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const off = i * dim;
    let sumSq = 0;
    for (let d = 0; d < dim; d++) {
      const v = emb[off + d];
      sumSq += v * v;
    }
    norms[i] = Math.sqrt(sumSq) || 1.0;
  }
  state.embNorms = norms;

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
  // Bytes 0..7: full-card dHash
  out.set(dhashRegionRgba(rgba, w, h, 0, 0, w, h), 0);

  // Bytes 8..15: artwork-box dHash (x: 0.08..0.92, y: 0.12..0.52)
  const ax0 = Math.round(0.08 * w);
  const ax1 = Math.round(0.92 * w);
  const ay0 = Math.round(0.12 * h);
  const ay1 = Math.round(0.52 * h);
  out.set(dhashRegionRgba(rgba, w, h, ax0, ay0, ax1, ay1), 8);

  // Bytes 16..27: 2x2 grid mean RGB (TL, TR, BL, BR)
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

// --- Lazy DINOv2-small ONNX Loader & Inference ---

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
      // (WebGPU + q8 in @huggingface/transformers@3.4.2 produces corrupted embeddings, cosine = -0.01.)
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
      emitProgress('ready', `DINOv2-small ready (${backend.toUpperCase()})`, 1.0, 'full-ready');
      return true;
    } catch (err) {
      console.warn('[scanner-engine] DINOv2-small unavailable; continuing in pHash+OCR mode:', err);
      state.modelLoading = false;
      state.modelReady = false;
      // Keep pHash-ready mode functional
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

async function computeVisualEmbedding(cropCanvas) {
  const tensorData = preprocessCanvasToTensorData(cropCanvas);
  const size = FUSION_CONFIG.dinov2InputSize;
  const pixelValues = new state.TensorClass('float32', tensorData, [1, 3, size, size]);
  const outputs = await state.model({ pixel_values: pixelValues });
  const hidden = outputs.last_hidden_state || Object.values(outputs)[0];
  const raw = hidden.data;
  const dim = state.dim;
  const cls = new Float32Array(dim);
  let sumSq = 0;
  for (let d = 0; d < dim; d++) {
    const v = raw[d]; // Token 0 = [CLS]
    cls[d] = v;
    sumSq += v * v;
  }
  const invNorm = 1 / (Math.sqrt(sumSq) || 1e-12);
  for (let d = 0; d < dim; d++) cls[d] *= invNorm;
  return cls;
}

// --- Public Contract Functions (CONTRACTS.md) ---

/**
 * Initializes the card index (from IndexedDB cache or docs/data/*.gz) and lazily
 * loads DINOv2-small ONNX via @huggingface/transformers (WASM/WebGPU).
 * Falls back immediately to pHash+color index while ONNX model downloads.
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
      emitProgress('manifest', 'Loading card index manifest...', 0.05, 'loading');

      const manifestResp = await fetch(resolveDataUrl('data/index-manifest.json'));
      if (!manifestResp.ok) {
        throw new Error(`Failed to fetch index-manifest.json (HTTP ${manifestResp.status})`);
      }
      const manifest = await manifestResp.json();
      state.manifest = manifest;
      state.count = Number(manifest.count) || 0;
      state.dim = Number(manifest.dim) || 384;

      const cacheKey = `v1:${manifest.version}:${manifest.createdAt}:${manifest.count}`;
      emitProgress('cache-check', 'Checking local IndexedDB cache...', 0.12, 'loading');
      const cached = await idbGet(cacheKey);

      if (
        cached &&
        Array.isArray(cached.meta) &&
        cached.meta.length === state.count &&
        cached.embeddings instanceof ArrayBuffer &&
        cached.phash instanceof ArrayBuffer
      ) {
        emitProgress('cache-hit', `Restoring ${state.count.toLocaleString()} cards from cache...`, 0.50, 'loading');
        state.meta = cached.meta;
        state.embeddings = new Int8Array(cached.embeddings);
        state.phash = new Uint8Array(cached.phash);
      } else {
        emitProgress('download-index', `Downloading ${state.count.toLocaleString()}-card index...`, 0.20, 'loading');
        const [metaBuf, embBuf, phashBuf] = await Promise.all([
          fetchAndDecompressGzip(resolveDataUrl(manifest.files.meta)),
          fetchAndDecompressGzip(resolveDataUrl(manifest.files.embeddings)),
          fetchAndDecompressGzip(resolveDataUrl(manifest.files.phash)),
        ]);

        emitProgress('parse-index', 'Preparing visual & pHash index...', 0.52, 'loading');
        const metaJson = new TextDecoder('utf-8').decode(metaBuf);
        state.meta = JSON.parse(metaJson);
        state.count = state.meta.length;
        state.embeddings = new Int8Array(embBuf);
        state.phash = new Uint8Array(phashBuf);

        // Cache in IndexedDB asynchronously without blocking scan readiness
        idbSet(cacheKey, {
          meta: state.meta,
          embeddings: embBuf,
          phash: phashBuf,
        });
      }

      buildAuxLookups();
      state.indexLoaded = true;
      state.mode = 'phash-ready';
      state.error = null;
      emitProgress(
        'phash-ready',
        `Catalog ready (${state.count.toLocaleString()} cards). Loading DINOv2-small...`,
        0.65,
        'phash-ready',
      );

      // Kick off DINOv2-small lazy background download (do not block pHash-ready return!)
      loadDinov2ModelBackground();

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
    error: state.error,
  };
}

/**
 * Searches the loaded 22k+ card index by name / serial / set (for manual override).
 * @param {string} query
 * @param {number} [limit=20]
 * @returns {Array<{ id, name, localId, setId, setName, setOfficial, imageBase }>}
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
    // [id, name, localId, setId, setName, setOfficial, imageBase]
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
 * @param {HTMLCanvasElement|HTMLImageElement|ImageBitmap} source
 * @param {{ maxCards?: number, assumeSingleCard?: boolean }} [options]
 * @returns {Promise<Array<{ quad: Array<[number, number]>, cropCanvas: HTMLCanvasElement, previewDataUrl: string, confidence: number }>>}
 */
export async function detectCardsInImage(source, options = {}) {
  return detectCardsInCanvas(source, options);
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

async function rankSingleOrientation(cropCanvas, { topK, useOcr, forcePhashOnly, excludePocket }) {
  const t0 = performance.now();
  const count = state.count;
  const dim = state.dim;
  const useDinov2 = state.modelReady && !forcePhashOnly;

  // 1. Visual embedding (DINOv2-small)
  const tEmb0 = performance.now();
  const visualScores = new Float32Array(count);
  if (useDinov2) {
    const qVec = await computeVisualEmbedding(cropCanvas);
    const emb = state.embeddings;
    const norms = state.embNorms;
    for (let i = 0; i < count; i++) {
      const off = i * dim;
      let dot = 0;
      for (let d = 0; d < dim; d++) {
        dot += emb[off + d] * qVec[d];
      }
      const cos = dot / norms[i];
      visualScores[i] = cos > 0 ? (cos < 1 ? cos : 1) : 0;
    }
  }
  const embedMs = performance.now() - tEmb0;

  // 2. Multi-zone pHash + 2x2 color similarity
  const qPhash = computePhashBytes(cropCanvas);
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

  // 3. Targeted OCR
  const tOcr0 = performance.now();
  let ocrInfo = {
    rawName: '',
    cleanedName: '',
    rawSerial: '',
    normalizedSerial: '',
    localPart: '',
    promoSetHint: null,
    setTotal: null,
  };
  if (useOcr) {
    ocrInfo = await runCardOcr(cropCanvas);
  }
  const ocrMs = performance.now() - tOcr0;

  // 4. Shortlist & Fusion Ranking (mirrors ml/recognizer.py)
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
    } else {
      weights = FUSION_CONFIG.weights.fullNoOcr;
      mode = 'dinov2+phash';
    }
    for (let i = 0; i < count; i++) {
      baseScores[i] = (excludePocket && state.isPocket && state.isPocket[i])
        ? -1
        : (0.87 * visualScores[i] + 0.07 * phashScores[i] + 0.06 * colorScores[i]);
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
        phash: Math.round(phS * 100000) / 100000,
        color: Math.round(colS * 100000) / 100000,
        ocrName: Math.round(nameS * 100000) / 100000,
        ocrSerial: Math.round(serS * 100000) / 100000,
      },
    });
  }

  scored.sort((a, b) => b.score - a.score);
  const candidates = scored.slice(0, Math.max(1, topK));

  // 5. High-recall Look-Alike ambiguity detection (scans top-12 + catalog twins, mirrors ml/recognizer.py)
  const la = FUSION_CONFIG.lookAlike;
  let lookAlikeWarning = false;
  let lookAlikeReason = null;

  if (candidates.length >= 2) {
    const c1 = candidates[0];
    const c2 = candidates[1];
    const v1 = c1.signals.visual;
    const v2 = c2.signals.visual;
    const b1 = basePokemonName(c1.name);

    let sameSpeciesRival = null;
    for (let k = 1; k < Math.min(12, scored.length); k++) {
      const ck = scored[k];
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

    // Check catalog-to-catalog near-identical reprint/promo twin for top-1 card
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
      lookAlikeWarning = true;
      if (c1.signals.ocrSerial >= 0.95 && sameSpeciesRival.signals.ocrSerial < 0.5) {
        lookAlikeReason = `Near-identical artwork (${c1.name}: ${c1.setName} #${c1.localId} vs ${sameSpeciesRival.setName} #${sameSpeciesRival.localId}); disambiguated via OCR serial ${ocrInfo.normalizedSerial}.`;
      } else {
        lookAlikeReason = `Multiple look-alike printings of ${c1.name} detected (${c1.setName} #${c1.localId} vs ${sameSpeciesRival.setName} #${sameSpeciesRival.localId}). Verify the set symbol and card number at the bottom.`;
      }
    } else if (catalogTwin) {
      lookAlikeWarning = true;
      lookAlikeReason = `${c1.name} (${c1.setName} #${c1.localId}) has a visually close reprint/promo (${catalogTwin.setName} #${catalogTwin.localId}). Verify set symbol & card number.`;
    } else if (useDinov2 && (v2 - v1) >= la.visualTensionMargin) {
      lookAlikeWarning = true;
      lookAlikeReason = `Visual/OCR tension between ${c1.name} #${c1.localId} and ${c2.name} #${c2.localId}. Verify set symbol & card number.`;
    } else if (
      (useDinov2 && v1 >= la.visualMinHigh && (v1 - v2) <= la.visualTopMargin) ||
      (c1.score - c2.score) <= la.scoreTopMargin * 0.62
    ) {
      lookAlikeWarning = true;
      lookAlikeReason = `Top candidates are visually very close (${c1.name} #${c1.localId} vs ${c2.name} #${c2.localId}). Double-check card number & set symbol.`;
    }
  }

  const rankMs = performance.now() - tRank0;
  const totalMs = performance.now() - t0;

  return {
    candidates,
    lookAlikeWarning,
    lookAlikeReason,
    ocr: {
      rawName: ocrInfo.rawName,
      rawSerial: ocrInfo.rawSerial,
      normalizedSerial: ocrInfo.normalizedSerial,
      setTotal: ocrInfo.setTotal,
    },
    mode,
    timingsMs: {
      total: Math.round(totalMs * 100) / 100,
      embed: Math.round(embedMs * 100) / 100,
      ocr: Math.round(ocrMs * 100) / 100,
      rank: Math.round(rankMs * 100) / 100,
    },
  };
}

/**
 * Identifies a single straightened card crop (canonical ~245x342 canvas).
 * @param {HTMLCanvasElement|HTMLImageElement|ImageBitmap} cropCanvas
 * @param {{ topK?: number, useOcr?: boolean, forcePhashOnly?: boolean }} [options]
 */
export async function identifyCard(cropCanvas, options = {}) {
  if (!state.indexLoaded) {
    await initScanner();
  }
  const canvas = sourceToCanvas(cropCanvas);
  const topK = options.topK ?? FUSION_CONFIG.retrieval.defaultTopK;
  const useOcr = options.useOcr !== false;
  const forcePhashOnly = Boolean(options.forcePhashOnly);
  const excludePocket = options.includePocket !== undefined
    ? !options.includePocket
    : Boolean(FUSION_CONFIG.excludePocketByDefault);

  const res = await rankSingleOrientation(canvas, { topK, useOcr, forcePhashOnly, excludePocket });

  // Automatic 180-degree flip check using apples-to-apples orientation scoring (0.80*visual + 0.20*phash)
  if (state.modelReady && !forcePhashOnly && res.candidates.length > 0) {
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
      sig0.ocrSerial === 0;

    if (origInvCue || lowConfNoOcr || symTieNoOcr) {
      const flipped = rotateCanvas180(canvas);
      const resFlip = await rankSingleOrientation(flipped, { topK, useOcr, forcePhashOnly, excludePocket });
      if (resFlip.candidates.length > 0) {
        const f0 = resFlip.candidates[0];
        const orig0 = res.candidates[0];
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
          resFlip.timingsMs = {
            total: Math.round((res.timingsMs.total + resFlip.timingsMs.total) * 100) / 100,
            embed: Math.round((res.timingsMs.embed + resFlip.timingsMs.embed) * 100) / 100,
            ocr: Math.round((res.timingsMs.ocr + resFlip.timingsMs.ocr) * 100) / 100,
            rank: Math.round((res.timingsMs.rank + resFlip.timingsMs.rank) * 100) / 100,
          };
          return resFlip;
        }
      }
    }
  }

  return res;
}
