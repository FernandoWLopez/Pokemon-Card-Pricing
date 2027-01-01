/**
 * Browser-side CardCorpus-inspired glare-masked Top-5 card verifier (pure zero-build ES6 module).
 *
 * 100% dual-parity mirror of `ml/verifier.py`:
 *   - VERIFIER_CONFIG
 *   - verifyCandidates(queryCanvas, candidates, options = {})
 *   - clearVerifierCache()
 *
 * Offline-safe & non-blocking:
 *   - Fetches `imageBase + '/low.webp'` (CORS: *, crossOrigin='anonymous') in parallel with a
 *     2.5s per-image AbortController timeout.
 *   - If offline, blocked, or timed out, silently returns `{ ok: false, score: 0.5, ... }` so
 *     scanning never hangs or throws.
 *   - Bounded in-memory LRU cache (max 500 compact 122x171 RGB thumbnails; zero disk/IDB bloat).
 *
 * V8 Performance Architecture:
 *   - Module-scoped hoisted sRGB->linear (exact uint8 + kink-split quadratic) and CIE Lab
 *     sqrt-indexed cbrt LUT + 1 Newton-Raphson step (< 1e-11 precision, zero Math.pow/cbrt).
 *   - Checked-out reusable workspace pool for buffers surviving across `await Promise.all(...)`
 *     (zero allocation across sequential scans, zero aliasing under concurrent calls).
 *   - Reusable synchronous-only scratch typed buffers + single `{ willReadFrequently: true }`
 *     readback canvas (zero per-candidate canvas/array GC churn, 0 Chrome warnings).
 *   - O(1) 2D integral images + fused 1-pass 4x-unrolled shift/NCC/Cauchy inner loops with
 *     exact 2-pass variance fallback on degenerate constant patches.
 */

export const VERIFIER_CONFIG = Object.freeze({
  maxPrints: 5,
  workWidth: 122,
  workHeight: 171,
  sigmaD: 2.5,
  tau: 0.3,
  minMass: 0.005,
  border: 0.05,
  glare: 0.96,
  artBox: Object.freeze([0.07, 0.09, 0.93, 0.54]),
  headerBox: Object.freeze([0.05, 0.03, 0.95, 0.14]),
  midBandBox: Object.freeze([0.05, 0.50, 0.95, 0.60]),
  midRightBox: Object.freeze([0.74, 0.50, 0.96, 0.60]),
  setSymbolBox: Object.freeze([0.81, 0.535, 0.925, 0.590]),
  footerBox: Object.freeze([0.05, 0.85, 0.95, 0.96]),
  footerLeftBox: Object.freeze([0.05, 0.86, 0.45, 0.96]),
  footerRightBox: Object.freeze([0.62, 0.86, 0.96, 0.96]),
  maxShift: 2,
  fetchTimeoutMs: 2500,
  cacheMaxEntries: 500,
  sameArtworkMode: false,
  artKeep: 0.25,
});

const SNAKE_TO_CAMEL = {
  max_prints: 'maxPrints',
  work_width: 'workWidth',
  work_height: 'workHeight',
  sigma_d: 'sigmaD',
  min_mass: 'minMass',
  art_box: 'artBox',
  header_box: 'headerBox',
  mid_band_box: 'midBandBox',
  mid_right_box: 'midRightBox',
  set_symbol_box: 'setSymbolBox',
  footer_box: 'footerBox',
  footer_left_box: 'footerLeftBox',
  footer_right_box: 'footerRightBox',
  max_shift: 'maxShift',
  fetch_timeout_ms: 'fetchTimeoutMs',
  cache_max_entries: 'cacheMaxEntries',
  same_artwork_mode: 'sameArtworkMode',
  art_keep: 'artKeep',
};

const SAME_ART_WORK_WIDTH = 160;
const SAME_ART_WORK_HEIGHT = 224;
const SAME_ART_MAX_SHIFT = 3;
const SAME_ART_ART_KEEP = 0.18;

const MICRO_COUNT = 5;
const MICRO_DX = new Int8Array([0, -1, 1, 0, 0]);
const MICRO_DY = new Int8Array([0, 0, 0, -1, 1]);

const DIRECT_IMAGE_EXT_RE = /\.(?:webp|png|jpe?g|avif)$/i;

// ---------------------------------------------------------------------------
// Hoisted sRGB -> Linear & CIE Lab (D65) constants and lookup tables
// ---------------------------------------------------------------------------
const INV_255 = 1.0 / 255.0;
const INV_1292 = 1.0 / 12.92;
const INV_1055 = 1.0 / 1.055;
const SRGB_KINK = 0.04045;
const INV_3 = 1.0 / 3.0;

const LAB_EPS = 216.0 / 24389.0;
const LAB_KAP = 24389.0 / 27.0;
const LAB_INV116 = 1.0 / 116.0;
const LAB_INV_XN = 1.0 / 0.95047;
const LAB_INV_ZN = 1.0 / 1.08883;

// Pre-divided D65 sRGB -> XYZ matrix rows (X/Xn, Y, Z/Zn)
const LAB_XR = 0.4124564 * LAB_INV_XN;
const LAB_XG = 0.3575761 * LAB_INV_XN;
const LAB_XB = 0.1804375 * LAB_INV_XN;
const LAB_YR = 0.2126729;
const LAB_YG = 0.7151522;
const LAB_YB = 0.0721750;
const LAB_ZR = 0.0193339 * LAB_INV_ZN;
const LAB_ZG = 0.1191920 * LAB_INV_ZN;
const LAB_ZB = 0.9503041 * LAB_INV_ZN;

// Conservative Y fast-reject envelope around L* in (10, 95):
// (26/116)^3 = 0.011260199..., (111/116)^3 = 0.876187259...
const LAB_Y_LO_FAST = 0.011258;
const LAB_Y_HI_FAST = 0.876190;

// 1) Exact 256-entry uint8 sRGB -> linear LUT (0.0 ULP error for all integer RGB channels)
const SRGB_U8_TO_LINEAR = new Float64Array(256);
for (let i = 0; i < 256; i++) {
  const s = i * INV_255;
  SRGB_U8_TO_LINEAR[i] = s <= SRGB_KINK ? s * INV_1292 : Math.pow((s + 0.055) * INV_1055, 2.4);
}

// 2) Kink-split quadratic sRGB -> linear LUT over smooth [0.04045, 1.0] (max err < 4e-12)
const SRGB_LUT_N = 2048;
const SRGB_LUT_SCALE = SRGB_LUT_N / (1.0 - SRGB_KINK);
const SRGB_LIN_C0 = new Float64Array(SRGB_LUT_N + 1);
const SRGB_LIN_C1 = new Float64Array(SRGB_LUT_N);
const SRGB_LIN_C2 = new Float64Array(SRGB_LUT_N);
{
  const invScale = (1.0 - SRGB_KINK) / SRGB_LUT_N;
  for (let i = 0; i <= SRGB_LUT_N; i++) {
    const s = SRGB_KINK + i * invScale;
    SRGB_LIN_C0[i] = Math.pow((s + 0.055) * INV_1055, 2.4);
  }
  for (let i = 0; i < SRGB_LUT_N; i++) {
    const y0 = SRGB_LIN_C0[i];
    const sm = SRGB_KINK + (i + 0.5) * invScale;
    const ym = Math.pow((sm + 0.055) * INV_1055, 2.4);
    const y1 = SRGB_LIN_C0[i + 1];
    const d2 = 2.0 * (y0 - 2.0 * ym + y1);
    SRGB_LIN_C2[i] = d2;
    SRGB_LIN_C1[i] = (y1 - y0) - d2;
  }
}

// 3) Sqrt-indexed CIE Lab cbrt(t) LUT + 1 Newton-Raphson step over [LAB_EPS, 1.001] (max err < 1.3e-12)
const LAB_CBRT_N = 1024;
const LAB_CBRT_SQRT_MIN = Math.sqrt(LAB_EPS);
const LAB_CBRT_SQRT_MAX = Math.sqrt(1.001);
const LAB_CBRT_SCALE = LAB_CBRT_N / (LAB_CBRT_SQRT_MAX - LAB_CBRT_SQRT_MIN);
const LAB_CBRT_LUT = new Float64Array(LAB_CBRT_N + 2);
{
  const invScale = (LAB_CBRT_SQRT_MAX - LAB_CBRT_SQRT_MIN) / LAB_CBRT_N;
  for (let i = 0; i <= LAB_CBRT_N + 1; i++) {
    const u = LAB_CBRT_SQRT_MIN + i * invScale;
    LAB_CBRT_LUT[i] = Math.cbrt(u * u);
  }
}

function srgbChannelToLinear(v) {
  const vi = v | 0;
  if (vi === v && vi >= 0 && vi <= 255) {
    return SRGB_U8_TO_LINEAR[vi];
  }
  const s = v * INV_255;
  if (s <= 0.0) return 0.0;
  if (s >= 1.0) return 1.0;
  if (s <= SRGB_KINK) return s * INV_1292;
  const pos = (s - SRGB_KINK) * SRGB_LUT_SCALE;
  const idx = pos | 0;
  if (idx >= SRGB_LUT_N) return 1.0;
  const t = pos - idx;
  return SRGB_LIN_C0[idx] + t * (SRGB_LIN_C1[idx] + t * SRGB_LIN_C2[idx]);
}

function labTransferF(t) {
  if (t <= LAB_EPS) {
    return (LAB_KAP * t + 16.0) * LAB_INV116;
  }
  const pos = (Math.sqrt(t) - LAB_CBRT_SQRT_MIN) * LAB_CBRT_SCALE;
  let idx = pos | 0;
  if (idx < 0) idx = 0;
  else if (idx > LAB_CBRT_N) idx = LAB_CBRT_N;
  const y0 = LAB_CBRT_LUT[idx] + (pos - idx) * (LAB_CBRT_LUT[idx + 1] - LAB_CBRT_LUT[idx]);
  return (2.0 * y0 + t / (y0 * y0)) * INV_3;
}

// ---------------------------------------------------------------------------
// Bounded caches + Reusable scratch buffers & concurrency-safe workspace pool
// ---------------------------------------------------------------------------

// Bounded in-memory LRU cache: key -> Uint8Array(workW * workH * 3)
const refThumbCache = new Map();
const resampleTapsCache = new Map();

// Single reusable offscreen readback canvas (always `{ willReadFrequently: true }`)
let _readbackCanvas = null;
let _readbackCtx = null;

function getReadbackContext(w, h) {
  if (!_readbackCanvas) {
    if (typeof document !== 'undefined') {
      _readbackCanvas = document.createElement('canvas');
      _readbackCanvas.width = w;
      _readbackCanvas.height = h;
    } else if (typeof OffscreenCanvas !== 'undefined') {
      _readbackCanvas = new OffscreenCanvas(w, h);
    } else {
      return null;
    }
    _readbackCtx = _readbackCanvas.getContext('2d', { willReadFrequently: true });
    return _readbackCtx;
  }
  if (_readbackCanvas.width !== w || _readbackCanvas.height !== h) {
    _readbackCanvas.width = w;
    _readbackCanvas.height = h;
  }
  if (!_readbackCtx) {
    _readbackCtx = _readbackCanvas.getContext('2d', { willReadFrequently: true });
  }
  return _readbackCtx;
}

// Synchronous-only scratch buffers (NEVER held across an `await` boundary -> zero re-entrancy hazard)
const _sync = {
  rgbSrc: new Float32Array(0),
  resampleTmp: new Float32Array(0),
  thumbF32: new Float32Array(0),
  qRgb: new Float32Array(0),
  qRawRgb: new Float32Array(0),
  rRgb: new Float32Array(0),
  rg: new Float32Array(0),
  by: new Float32Array(0),
  blurTmp: new Float32Array(0),
  blurPing: new Float32Array(0),
  glareMask: new Uint8Array(0),
  glareDx2: new Int32Array(0),
  glareDist2: new Int32Array(0),
  glareExpLut: new Float32Array(0),
  rf: null,
  rfCap: 0,
  qn: null,
  qnCap: 0,
  wqGx: new Float64Array(0),
  wqGy: new Float64Array(0),
  wqGm: new Float64Array(0),
  qIntW: new Float64Array(0),
  qIntGq2: new Float64Array(0),
  qIntGm: new Float64Array(0),
  qIntGm2: new Float64Array(0),
  rGr2: new Float32Array(0),
  rGm2: new Float32Array(0),
  rIntGr2: new Float64Array(0),
  rIntGm: new Float64Array(0),
  rIntGm2: new Float64Array(0),
  wIJ: new Float32Array(0),
  aligned: [],
  alignedCap: 0,
  advSum: new Float64Array(0),
  advMin: new Float64Array(0),
  advCnt: new Float64Array(0),
};

function ensureSyncF32(key, len) {
  let buf = _sync[key];
  if (buf.length < len) {
    buf = new Float32Array(len);
    _sync[key] = buf;
  }
  return buf;
}

function ensureSyncF64(key, len) {
  let buf = _sync[key];
  if (buf.length < len) {
    buf = new Float64Array(len);
    _sync[key] = buf;
  }
  return buf;
}

function ensureSyncU8(key, len) {
  let buf = _sync[key];
  if (buf.length < len) {
    buf = new Uint8Array(len);
    _sync[key] = buf;
  }
  return buf;
}

function ensureSyncI32(key, len) {
  let buf = _sync[key];
  if (buf.length < len) {
    buf = new Int32Array(len);
    _sync[key] = buf;
  }
  return buf;
}

function createFeatureSet(cap) {
  return {
    luma: new Float32Array(cap),
    lLoc: new Float32Array(cap),
    gx: new Float32Array(cap),
    gy: new Float32Array(cap),
    gmag: new Float32Array(cap),
    rgLoc: new Float32Array(cap),
    byLoc: new Float32Array(cap),
  };
}

function createNormSet(cap) {
  return {
    lLoc: new Float32Array(cap),
    gx: new Float32Array(cap),
    gy: new Float32Array(cap),
    gmag: new Float32Array(cap),
  };
}

function ensureSyncRf(n) {
  if (!_sync.rf || _sync.rfCap < n) {
    _sync.rf = createFeatureSet(n);
    _sync.rfCap = n;
  }
  return _sync.rf;
}

function ensureSyncQn(n) {
  if (!_sync.qn || _sync.qnCap < n) {
    _sync.qn = createNormSet(n);
    _sync.qnCap = n;
  }
  return _sync.qn;
}

function ensureSyncAlignedSlots(count, n) {
  const arr = _sync.aligned;
  if (_sync.alignedCap < n) {
    for (let i = 0; i < arr.length; i++) {
      arr[i] = createNormSet(n);
    }
    _sync.alignedCap = n;
  }
  while (arr.length < count) {
    arr.push(createNormSet(_sync.alignedCap));
  }
  return arr;
}

// Per-call checked-out workspaces for buffers that MUST survive across `await Promise.all(...)`
const MAX_WORKSPACE_POOL = 2;
const _workspacePool = [];

function createWorkspace(n) {
  return {
    cap: n,
    qf: createFeatureSet(n),
    wq: new Float32Array(n),
    wqNonArt: new Float32Array(n),
    refSlotRgbs: [],
    refSlotCap: 0,
  };
}

function acquireWorkspace(n) {
  let ws = _workspacePool.length > 0 ? _workspacePool.pop() : createWorkspace(n);
  if (ws.cap < n) {
    ws.cap = n;
    ws.qf = createFeatureSet(n);
    ws.wq = new Float32Array(n);
    ws.wqNonArt = new Float32Array(n);
  }
  return ws;
}

function ensureWorkspaceRefSlots(ws, count, rgbLen) {
  if (ws.refSlotCap < rgbLen) {
    for (let i = 0; i < ws.refSlotRgbs.length; i++) {
      ws.refSlotRgbs[i] = new Float32Array(rgbLen);
    }
    ws.refSlotCap = rgbLen;
  }
  while (ws.refSlotRgbs.length < count) {
    ws.refSlotRgbs.push(new Float32Array(ws.refSlotCap));
  }
  return ws.refSlotRgbs;
}

function releaseWorkspace(ws) {
  if (ws && _workspacePool.length < MAX_WORKSPACE_POOL) {
    _workspacePool.push(ws);
  }
}

export function clearVerifierCache() {
  refThumbCache.clear();
}

function resolveConfig(override) {
  const merged = { ...VERIFIER_CONFIG };
  let explicitW = false;
  let explicitH = false;
  let explicitShift = false;
  let explicitArtKeep = false;
  let explicitCacheMax = false;
  if (override) {
    for (const [k, v] of Object.entries(override)) {
      const canon = SNAKE_TO_CAMEL[k] || k;
      if (canon in merged && v !== undefined && v !== null) {
        merged[canon] = v;
        if (canon === 'workWidth') explicitW = true;
        else if (canon === 'workHeight') explicitH = true;
        else if (canon === 'maxShift') explicitShift = true;
        else if (canon === 'artKeep') explicitArtKeep = true;
        else if (canon === 'cacheMaxEntries') explicitCacheMax = true;
      }
    }
  }
  if (
    !explicitCacheMax &&
    typeof navigator !== 'undefined' &&
    /iPhone|iPad|iPod|Android/i.test(navigator.userAgent || '')
  ) {
    merged.cacheMaxEntries = 120;
  }
  if (merged.sameArtworkMode) {
    if (!explicitW) merged.workWidth = SAME_ART_WORK_WIDTH;
    if (!explicitH) merged.workHeight = SAME_ART_WORK_HEIGHT;
    if (!explicitShift) merged.maxShift = SAME_ART_MAX_SHIFT;
    if (!explicitArtKeep) merged.artKeep = SAME_ART_ART_KEEP;
  }
  return merged;
}

function round6(x) {
  return Math.round(x * 1e6) / 1e6;
}

function boxCoords(box, w, h) {
  const x0 = Math.max(0, Math.min(w - 1, Math.round(Number(box[0]) * w)));
  const y0 = Math.max(0, Math.min(h - 1, Math.round(Number(box[1]) * h)));
  const x1 = Math.max(x0 + 1, Math.min(w, Math.round(Number(box[2]) * w)));
  const y1 = Math.max(y0 + 1, Math.min(h, Math.round(Number(box[3]) * h)));
  return [x0, y0, x1, y1];
}

function build1dResampleTaps(srcN, dstN) {
  const key = `${srcN}_${dstN}`;
  const cached = resampleTapsCache.get(key);
  if (cached) return cached;

  const starts = new Int32Array(dstN);
  const counts = new Int32Array(dstN);
  const weightsList = [];

  if (srcN === dstN) {
    for (let i = 0; i < dstN; i++) {
      starts[i] = i;
      counts[i] = 1;
      weightsList.push(1.0);
    }
  } else if (srcN > dstN) {
    const scale = srcN / dstN;
    for (let i = 0; i < dstN; i++) {
      const f0 = i * scale;
      const f1 = (i + 1) * scale;
      const j0 = Math.floor(f0);
      const j1 = Math.min(srcN - 1, Math.ceil(f1) - 1);
      starts[i] = j0;
      const localW = [];
      let total = 0;
      for (let j = j0; j <= j1; j++) {
        const ov = Math.min(f1, j + 1) - Math.max(f0, j);
        const w = ov > 0 ? ov : 0;
        localW.push(w);
        total += w;
      }
      counts[i] = localW.length;
      const inv = total > 0 ? 1.0 / total : 0.0;
      for (let k = 0; k < localW.length; k++) {
        weightsList.push(localW[k] * inv);
      }
    }
  } else {
    const scale = srcN / dstN;
    for (let i = 0; i < dstN; i++) {
      let pos = (i + 0.5) * scale - 0.5;
      if (pos < 0) pos = 0;
      else if (pos > srcN - 1) pos = srcN - 1;
      const j0 = Math.floor(pos);
      const j1 = Math.min(srcN - 1, j0 + 1);
      const frac = pos - j0;
      if (j0 === j1) {
        starts[i] = j0;
        counts[i] = 1;
        weightsList.push(1.0);
      } else {
        starts[i] = j0;
        counts[i] = 2;
        weightsList.push(1.0 - frac);
        weightsList.push(frac);
      }
    }
  }

  const taps = {
    starts,
    counts,
    weights: Float32Array.from(weightsList),
  };
  if (resampleTapsCache.size > 256) resampleTapsCache.clear();
  resampleTapsCache.set(key, taps);
  return taps;
}

function sourceToRgba(source) {
  if (!source) return null;
  // Raw ImageData or { data, width, height }
  if (source.data && typeof source.width === 'number' && typeof source.height === 'number') {
    return { data: source.data, width: source.width, height: source.height };
  }
  // HTMLCanvasElement or OffscreenCanvas
  if (typeof source.getContext === 'function' && typeof source.width === 'number' && typeof source.height === 'number') {
    const w = source.width;
    const h = source.height;
    if (w < 1 || h < 1) return null;
    const ctx = source.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    if (ctx.getContextAttributes?.()?.willReadFrequently === false) {
      const rbCtx = getReadbackContext(w, h);
      if (rbCtx) {
        rbCtx.imageSmoothingEnabled = false;
        rbCtx.clearRect(0, 0, w, h);
        rbCtx.drawImage(source, 0, 0, w, h);
        const imgData = rbCtx.getImageData(0, 0, w, h);
        return { data: imgData.data, width: w, height: h };
      }
    }
    const imgData = ctx.getImageData(0, 0, w, h);
    return { data: imgData.data, width: w, height: h };
  }
  // ImageBitmap / HTMLImageElement / HTMLVideoElement via reusable readback canvas
  const w = source.naturalWidth || source.videoWidth || source.width || 0;
  const h = source.naturalHeight || source.videoHeight || source.height || 0;
  if (w < 1 || h < 1) return null;
  const ctx = getReadbackContext(w, h);
  if (!ctx) return null;
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(source, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  return { data: imgData.data, width: w, height: h };
}

function rgbaToRgbF32PremultBlack(rgba, w, h) {
  const n = w * h;
  const out = ensureSyncF32('rgbSrc', n * 3);
  const n4 = n & ~3;
  let i = 0;
  let p = 0;
  let q = 0;
  for (; i < n4; i += 4, p += 16, q += 12) {
    const a0 = rgba[p + 3];
    const a1 = rgba[p + 7];
    const a2 = rgba[p + 11];
    const a3 = rgba[p + 15];
    if ((a0 & a1 & a2 & a3) === 255) {
      out[q] = rgba[p];
      out[q + 1] = rgba[p + 1];
      out[q + 2] = rgba[p + 2];
      out[q + 3] = rgba[p + 4];
      out[q + 4] = rgba[p + 5];
      out[q + 5] = rgba[p + 6];
      out[q + 6] = rgba[p + 8];
      out[q + 7] = rgba[p + 9];
      out[q + 8] = rgba[p + 10];
      out[q + 9] = rgba[p + 12];
      out[q + 10] = rgba[p + 13];
      out[q + 11] = rgba[p + 14];
    } else {
      for (let k = 0; k < 4; k++) {
        const pk = p + (k << 2);
        const qk = q + k * 3;
        const a = rgba[pk + 3];
        if (a === 255) {
          out[qk] = rgba[pk];
          out[qk + 1] = rgba[pk + 1];
          out[qk + 2] = rgba[pk + 2];
        } else if (a === 0) {
          out[qk] = 0;
          out[qk + 1] = 0;
          out[qk + 2] = 0;
        } else {
          const af = a * INV_255;
          out[qk] = rgba[pk] * af;
          out[qk + 1] = rgba[pk + 1] * af;
          out[qk + 2] = rgba[pk + 2] * af;
        }
      }
    }
  }
  for (; i < n; i++, p += 4, q += 3) {
    const a = rgba[p + 3];
    if (a === 255) {
      out[q] = rgba[p];
      out[q + 1] = rgba[p + 1];
      out[q + 2] = rgba[p + 2];
    } else if (a === 0) {
      out[q] = 0;
      out[q + 1] = 0;
      out[q + 2] = 0;
    } else {
      const af = a * INV_255;
      out[q] = rgba[p] * af;
      out[q + 1] = rgba[p + 1] * af;
      out[q + 2] = rgba[p + 2] * af;
    }
  }
  return out;
}

/**
 * Separable area/bilinear resample writing strictly into caller-supplied `out`
 * (never aliases `_sync.rgbSrc` or `_sync.resampleTmp`).
 */
function resampleRgbF32Into(rgb, srcW, srcH, dstW, dstH, out) {
  const dstLen = dstW * dstH * 3;
  if (srcW === dstW && srcH === dstH) {
    if (rgb !== out) {
      for (let i = 0; i < dstLen; i++) out[i] = rgb[i];
    }
    return out;
  }

  // Vertical pass: (srcH, srcW, 3) -> (dstH, srcW, 3)
  let tmp;
  if (srcH !== dstH) {
    const ty = build1dResampleTaps(srcH, dstH);
    const tyStarts = ty.starts;
    const tyCounts = ty.counts;
    const tyWeights = ty.weights;
    const rowStride = srcW * 3;
    const rowEnd4 = rowStride & ~3;
    tmp = srcW === dstW ? out : ensureSyncF32('resampleTmp', dstH * rowStride);
    let wOff = 0;
    for (let y = 0; y < dstH; y++) {
      const j0 = tyStarts[y];
      const cnt = tyCounts[y];
      const dstRow = y * rowStride;
      // k = 0 initializes tmp directly (avoids full fill(0) pass)
      const wt0 = tyWeights[wOff];
      const srcRow0 = j0 * rowStride;
      let c = 0;
      for (; c < rowEnd4; c += 4) {
        tmp[dstRow + c] = wt0 * rgb[srcRow0 + c];
        tmp[dstRow + c + 1] = wt0 * rgb[srcRow0 + c + 1];
        tmp[dstRow + c + 2] = wt0 * rgb[srcRow0 + c + 2];
        tmp[dstRow + c + 3] = wt0 * rgb[srcRow0 + c + 3];
      }
      for (; c < rowStride; c++) {
        tmp[dstRow + c] = wt0 * rgb[srcRow0 + c];
      }
      for (let k = 1; k < cnt; k++) {
        const wt = tyWeights[wOff + k];
        const srcRow = (j0 + k) * rowStride;
        c = 0;
        for (; c < rowEnd4; c += 4) {
          tmp[dstRow + c] += wt * rgb[srcRow + c];
          tmp[dstRow + c + 1] += wt * rgb[srcRow + c + 1];
          tmp[dstRow + c + 2] += wt * rgb[srcRow + c + 2];
          tmp[dstRow + c + 3] += wt * rgb[srcRow + c + 3];
        }
        for (; c < rowStride; c++) {
          tmp[dstRow + c] += wt * rgb[srcRow + c];
        }
      }
      wOff += cnt;
    }
    if (srcW === dstW) return out;
  } else {
    tmp = rgb;
  }

  // Horizontal pass: (dstH, srcW, 3) -> (dstH, dstW, 3)
  const tx = build1dResampleTaps(srcW, dstW);
  const txStarts = tx.starts;
  const txCounts = tx.counts;
  const txWeights = tx.weights;
  const srcStride = srcW * 3;
  const dstStride = dstW * 3;
  for (let y = 0; y < dstH; y++) {
    const sRow = y * srcStride;
    const dRow = y * dstStride;
    let wOff = 0;
    for (let x = 0; x < dstW; x++) {
      const j0 = txStarts[x];
      const cnt = txCounts[x];
      const wt0 = txWeights[wOff];
      const p0 = sRow + j0 * 3;
      let r = wt0 * tmp[p0];
      let g = wt0 * tmp[p0 + 1];
      let b = wt0 * tmp[p0 + 2];
      for (let k = 1; k < cnt; k++) {
        const wt = txWeights[wOff + k];
        const p = p0 + k * 3;
        r += wt * tmp[p];
        g += wt * tmp[p + 1];
        b += wt * tmp[p + 2];
      }
      wOff += cnt;
      const dp = dRow + x * 3;
      out[dp] = r;
      out[dp + 1] = g;
      out[dp + 2] = b;
    }
  }
  return out;
}

function boxBlur3Into(src, tmp, dst, w, h) {
  const w1 = w - 1;
  const xEnd4 = 1 + ((w - 2) & ~3);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    tmp[row] = 0.25 * src[row] + 0.5 * src[row] + 0.25 * src[row + (w1 > 0 ? 1 : 0)];
    let x = 1;
    for (; x < xEnd4; x += 4) {
      const i = row + x;
      const a0 = src[i - 1];
      const a1 = src[i];
      const a2 = src[i + 1];
      const a3 = src[i + 2];
      const a4 = src[i + 3];
      const a5 = src[i + 4];
      tmp[i] = 0.25 * a0 + 0.5 * a1 + 0.25 * a2;
      tmp[i + 1] = 0.25 * a1 + 0.5 * a2 + 0.25 * a3;
      tmp[i + 2] = 0.25 * a2 + 0.5 * a3 + 0.25 * a4;
      tmp[i + 3] = 0.25 * a3 + 0.5 * a4 + 0.25 * a5;
    }
    for (; x < w1; x++) {
      const i = row + x;
      tmp[i] = 0.25 * src[i - 1] + 0.5 * src[i] + 0.25 * src[i + 1];
    }
    if (w1 > 0) {
      tmp[row + w1] = 0.25 * src[row + w1 - 1] + 0.5 * src[row + w1] + 0.25 * src[row + w1];
    }
  }
  const wEnd4 = w & ~3;
  for (let y = 0; y < h; y++) {
    const ym = (y > 0 ? y - 1 : 0) * w;
    const yc = y * w;
    const yp = (y + 1 < h ? y + 1 : h - 1) * w;
    let x = 0;
    for (; x < wEnd4; x += 4) {
      dst[yc + x] = 0.25 * tmp[ym + x] + 0.5 * tmp[yc + x] + 0.25 * tmp[yp + x];
      dst[yc + x + 1] = 0.25 * tmp[ym + x + 1] + 0.5 * tmp[yc + x + 1] + 0.25 * tmp[yp + x + 1];
      dst[yc + x + 2] = 0.25 * tmp[ym + x + 2] + 0.5 * tmp[yc + x + 2] + 0.25 * tmp[yp + x + 2];
      dst[yc + x + 3] = 0.25 * tmp[ym + x + 3] + 0.5 * tmp[yc + x + 3] + 0.25 * tmp[yp + x + 3];
    }
    for (; x < w; x++) {
      dst[yc + x] = 0.25 * tmp[ym + x] + 0.5 * tmp[yc + x] + 0.25 * tmp[yp + x];
    }
  }
}

/**
 * Computes `out[i] = src[i] - localMeanBlur(src, passes)[i]` without mutating `src`,
 * ping-ponging exclusively in reusable `_sync.blurTmp` / `_sync.blurPing`.
 */
function highPassLocalInto(src, out, w, h, passes = 4) {
  const n = w * h;
  const tmp = ensureSyncF32('blurTmp', n);
  const ping = ensureSyncF32('blurPing', n);
  let curSrc = src;
  // Choose first target so the final pass always lands in `out`
  let writeToOut = (passes & 1) === 1;
  for (let p = 0; p < passes; p++) {
    const dst = writeToOut ? out : ping;
    boxBlur3Into(curSrc, tmp, dst, w, h);
    curSrc = dst;
    writeToOut = !writeToOut;
  }
  const n4 = n & ~3;
  let i = 0;
  for (; i < n4; i += 4) {
    out[i] = src[i] - out[i];
    out[i + 1] = src[i + 1] - out[i + 1];
    out[i + 2] = src[i + 2] - out[i + 2];
    out[i + 3] = src[i + 3] - out[i + 3];
  }
  for (; i < n; i++) {
    out[i] = src[i] - out[i];
  }
}

/**
 * Exact truncated 2D Euclidean glare-distance weight map into `outWeights`.
 * Uses O(w*h) 2-pass horizontal distance scan + integer vertical pass + exp LUT.
 * Returns `true` if any glare pixel was detected, `false` if `outWeights` is all `1.0`.
 */
function glareDistanceWeightsInto(luma, w, h, glareThr, sigmaD, outWeights) {
  const n = w * h;
  const mask = ensureSyncU8('glareMask', n);
  let hasGlare = false;
  for (let i = 0; i < n; i++) {
    if (luma[i] > glareThr) {
      mask[i] = 1;
      hasGlare = true;
    } else {
      mask[i] = 0;
    }
  }
  if (!hasGlare) {
    outWeights.fill(1.0, 0, n);
    return false;
  }

  const r = Math.max(1, Math.ceil(4.0 * sigmaD));
  const big = (r + 1) * (r + 1) * 4;
  const dx2 = ensureSyncI32('glareDx2', n);

  // Exact O(w*h) 2-pass horizontal distance scan -> squared distance clamped at r
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let d = r + 1;
    for (let x = 0; x < w; x++) {
      d = mask[row + x] ? 0 : d + 1;
      dx2[row + x] = d;
    }
    d = r + 1;
    for (let x = w - 1; x >= 0; x--) {
      d = mask[row + x] ? 0 : d + 1;
      const dl = dx2[row + x];
      const dm = dl < d ? dl : d;
      dx2[row + x] = dm <= r ? dm * dm : big;
    }
  }

  // Vertical min-plus convolution on Int32Array
  const dist2 = ensureSyncI32('glareDist2', n);
  for (let i = 0; i < n; i++) dist2[i] = dx2[i];

  const w4 = w & ~3;
  for (let d = 1; d <= r; d++) {
    const d2 = d * d;
    for (let y = d; y < h; y++) {
      const dstRow = y * w;
      const srcRow = (y - d) * w;
      let x = 0;
      for (; x < w4; x += 4) {
        const c0 = dx2[srcRow + x] + d2;
        if (c0 < dist2[dstRow + x]) dist2[dstRow + x] = c0;
        const c1 = dx2[srcRow + x + 1] + d2;
        if (c1 < dist2[dstRow + x + 1]) dist2[dstRow + x + 1] = c1;
        const c2 = dx2[srcRow + x + 2] + d2;
        if (c2 < dist2[dstRow + x + 2]) dist2[dstRow + x + 2] = c2;
        const c3 = dx2[srcRow + x + 3] + d2;
        if (c3 < dist2[dstRow + x + 3]) dist2[dstRow + x + 3] = c3;
      }
      for (; x < w; x++) {
        const cand = dx2[srcRow + x] + d2;
        if (cand < dist2[dstRow + x]) dist2[dstRow + x] = cand;
      }
    }
    for (let y = 0; y < h - d; y++) {
      const dstRow = y * w;
      const srcRow = (y + d) * w;
      let x = 0;
      for (; x < w4; x += 4) {
        const c0 = dx2[srcRow + x] + d2;
        if (c0 < dist2[dstRow + x]) dist2[dstRow + x] = c0;
        const c1 = dx2[srcRow + x + 1] + d2;
        if (c1 < dist2[dstRow + x + 1]) dist2[dstRow + x + 1] = c1;
        const c2 = dx2[srcRow + x + 2] + d2;
        if (c2 < dist2[dstRow + x + 2]) dist2[dstRow + x + 2] = c2;
        const c3 = dx2[srcRow + x + 3] + d2;
        if (c3 < dist2[dstRow + x + 3]) dist2[dstRow + x + 3] = c3;
      }
      for (; x < w; x++) {
        const cand = dx2[srcRow + x] + d2;
        if (cand < dist2[dstRow + x]) dist2[dstRow + x] = cand;
      }
    }
  }

  // Integer squared-distance exp LUT (bit-exact with Float64 Math.exp -> Float32Array)
  const inv2s2 = 1.0 / Math.max(2.0 * sigmaD * sigmaD, 1e-6);
  const maxD2 = r * r;
  const expLut = ensureSyncF32('glareExpLut', maxD2 + 1);
  for (let v = 0; v <= maxD2; v++) {
    expLut[v] = 1.0 - Math.exp(-v * inv2s2);
  }
  for (let i = 0; i < n; i++) {
    const v = dist2[i];
    outWeights[i] = v > maxD2 ? 1.0 : expLut[v];
  }
  return true;
}

function computeFeaturesInto(rgb, w, h, out) {
  const n = w * h;
  const luma = out.luma;
  const lLoc = out.lLoc;
  const rgLoc = out.rgLoc;
  const byLoc = out.byLoc;
  const gx = out.gx;
  const gy = out.gy;
  const gmag = out.gmag;

  const rg = ensureSyncF32('rg', n);
  const by = ensureSyncF32('by', n);

  const n4 = n & ~3;
  let i = 0;
  let p = 0;
  for (; i < n4; i += 4, p += 12) {
    const r0 = rgb[p], g0 = rgb[p + 1], b0 = rgb[p + 2];
    luma[i] = (0.299 * r0 + 0.587 * g0 + 0.114 * b0) * INV_255;
    rg[i] = (r0 - g0) * INV_255;
    by[i] = (0.5 * (r0 + g0) - b0) * INV_255;

    const r1 = rgb[p + 3], g1 = rgb[p + 4], b1 = rgb[p + 5];
    luma[i + 1] = (0.299 * r1 + 0.587 * g1 + 0.114 * b1) * INV_255;
    rg[i + 1] = (r1 - g1) * INV_255;
    by[i + 1] = (0.5 * (r1 + g1) - b1) * INV_255;

    const r2 = rgb[p + 6], g2 = rgb[p + 7], b2 = rgb[p + 8];
    luma[i + 2] = (0.299 * r2 + 0.587 * g2 + 0.114 * b2) * INV_255;
    rg[i + 2] = (r2 - g2) * INV_255;
    by[i + 2] = (0.5 * (r2 + g2) - b2) * INV_255;

    const r3 = rgb[p + 9], g3 = rgb[p + 10], b3 = rgb[p + 11];
    luma[i + 3] = (0.299 * r3 + 0.587 * g3 + 0.114 * b3) * INV_255;
    rg[i + 3] = (r3 - g3) * INV_255;
    by[i + 3] = (0.5 * (r3 + g3) - b3) * INV_255;
  }
  for (; i < n; i++, p += 3) {
    const r = rgb[p];
    const g = rgb[p + 1];
    const b = rgb[p + 2];
    luma[i] = (0.299 * r + 0.587 * g + 0.114 * b) * INV_255;
    rg[i] = (r - g) * INV_255;
    by[i] = (0.5 * (r + g) - b) * INV_255;
  }

  highPassLocalInto(luma, lLoc, w, h, 4);
  highPassLocalInto(rg, rgLoc, w, h, 4);
  highPassLocalInto(by, byLoc, w, h, 4);

  // Sliding-window branchless interior Sobel (3 loads/px instead of 8)
  const w1 = w - 1;
  for (let y = 0; y < h; y++) {
    const ym = (y > 0 ? y - 1 : 0) * w;
    const yc = y * w;
    const yp = (y + 1 < h ? y + 1 : h - 1) * w;

    let p00 = luma[ym];
    let p01 = p00;
    let p02 = luma[ym + (w1 > 0 ? 1 : 0)];
    let p10 = luma[yc];
    let p11 = p10;
    let p12 = luma[yc + (w1 > 0 ? 1 : 0)];
    let p20 = luma[yp];
    let p21 = p20;
    let p22 = luma[yp + (w1 > 0 ? 1 : 0)];

    // x = 0
    {
      const gxv = (-p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22) * 0.25;
      const gyv = (-p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22) * 0.25;
      gx[yc] = gxv;
      gy[yc] = gyv;
      gmag[yc] = Math.sqrt(gxv * gxv + gyv * gyv + 1e-12);
    }

    // x = 1 .. w - 2 (branchless sliding window)
    for (let x = 1; x < w1; x++) {
      p00 = p01;
      p01 = p02;
      p02 = luma[ym + x + 1];
      p10 = p11;
      p11 = p12;
      p12 = luma[yc + x + 1];
      p20 = p21;
      p21 = p22;
      p22 = luma[yp + x + 1];

      const gxv = (-p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22) * 0.25;
      const gyv = (-p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22) * 0.25;
      const idx = yc + x;
      gx[idx] = gxv;
      gy[idx] = gyv;
      gmag[idx] = Math.sqrt(gxv * gxv + gyv * gyv + 1e-12);
    }

    // x = w - 1
    if (w1 > 0) {
      p00 = p01;
      p01 = p02;
      p10 = p11;
      p11 = p12;
      p20 = p21;
      p21 = p22;
      const gxv = (-p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22) * 0.25;
      const gyv = (-p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22) * 0.25;
      const idx = yc + w1;
      gx[idx] = gxv;
      gy[idx] = gyv;
      gmag[idx] = Math.sqrt(gxv * gxv + gyv * gyv + 1e-12);
    }
  }
  return out;
}

/**
 * Deterministic sRGB -> CIE Lab (D65) warm-gold vs cool-silver chromaticity signature.
 * Stride-2 exact float64 parity mirror of `_compute_metallic_chroma_sig` in `ml/verifier.py`.
 * Uses hoisted sRGB->linear & Lab cbrt LUTs (< 1e-11 precision; exact 0.0 error on uint8 refs).
 */
function computeMetallicChromaSig(rgb, w, h, wGlare) {
  const sw = Math.ceil(w / 2);
  const sh = Math.ceil(h / 2);
  const [ix0, iy0, ix1, iy1] = boxCoords([0.03, 0.03, 0.97, 0.97], sw, sh);
  const [bx0, by0, bx1, by1] = boxCoords([0.02, 0.02, 0.98, 0.98], sw, sh);
  const [cx0, cy0, cx1, cy1] = boxCoords([0.10, 0.10, 0.90, 0.90], sw, sh);

  const syMin = iy0 < by0 ? iy0 : by0;
  const syMax = iy1 > by1 ? iy1 : by1;
  const sxMin = ix0 < bx0 ? ix0 : bx0;
  const sxMax = ix1 > bx1 ? ix1 : bx1;

  let wsum = 0;
  let sa = 0;
  let sb = 0;
  let goldW = 0;
  let silvW = 0;
  let wbsum = 0;
  let sba = 0;
  let sbb = 0;

  for (let sy = syMin; sy < syMax; sy++) {
    const inIntY = sy >= iy0 && sy < iy1;
    const inBdrY = sy >= by0 && sy < by1;
    const inCtrY = sy >= cy0 && sy < cy1;
    if (!inIntY && !inBdrY) continue;
    const row = (sy << 1) * w;
    for (let sx = sxMin; sx < sxMax; sx++) {
      const inInt = inIntY && sx >= ix0 && sx < ix1;
      const inBdr = inBdrY && sx >= bx0 && sx < bx1 && !(inCtrY && sx >= cx0 && sx < cx1);
      if (!inInt && !inBdr) continue;

      const idx = row + (sx << 1);
      const wt = wGlare ? wGlare[idx] : 1.0;
      if (wt === 0) continue;

      const p = idx * 3;
      const lr = srgbChannelToLinear(rgb[p]);
      const lg = srgbChannelToLinear(rgb[p + 1]);
      const lb = srgbChannelToLinear(rgb[p + 2]);

      const Y = LAB_YR * lr + LAB_YG * lg + LAB_YB * lb;
      if (Y <= LAB_Y_LO_FAST || Y >= LAB_Y_HI_FAST) continue;

      const fy = labTransferF(Y);
      const L = 116.0 * fy - 16.0;
      if (!(L > 10.0 && L < 95.0)) continue;

      const X = LAB_XR * lr + LAB_XG * lg + LAB_XB * lb;
      const Z = LAB_ZR * lr + LAB_ZG * lg + LAB_ZB * lb;
      const fx = labTransferF(X);
      const fz = labTransferF(Z);

      const a = 500.0 * (fx - fy);
      const b = 200.0 * (fy - fz);
      if (inInt) {
        wsum += wt;
        sa += wt * a;
        sb += wt * b;
        const absA = a < 0 ? -a : a;
        if (b > 26.0 && a > -10.0 && a < 34.0 && b > 1.15 * absA) {
          goldW += wt;
        }
        if (a * a + b * b < 144.0 && L > 38.0) {
          silvW += wt;
        }
      }
      if (inBdr) {
        wbsum += wt;
        sba += wt * a;
        sbb += wt * b;
      }
    }
  }

  if (wsum < 1e-4) {
    return { a: 0.0, b: 0.0, ba: 0.0, bb: 0.0, goldF: 0.0, silvF: 0.0, ok: false };
  }
  const ma = sa / wsum;
  const mb = sb / wsum;
  const ba = wbsum >= 1e-4 ? sba / wbsum : ma;
  const bb = wbsum >= 1e-4 ? sbb / wbsum : mb;
  return {
    a: ma,
    b: mb,
    ba,
    bb,
    goldF: goldW / wsum,
    silvF: silvW / wsum,
    ok: true,
  };
}

/**
 * Standardize query features over weighted interior box `[ix0..ix1, iy0..iy1]` into `out`.
 */
function standardizeQueryInto(feat, wq, w, h, ix0, iy0, ix1, iy1, out) {
  const n = w * h;
  const fLl = feat.lLoc;
  const fGx = feat.gx;
  const fGy = feat.gy;
  const fGm = feat.gmag;

  let wsum = 0;
  let ml = 0;
  for (let y = iy0; y < iy1; y++) {
    const row = y * w;
    for (let x = ix0; x < ix1; x++) {
      const idx = row + x;
      const wt = wq[idx];
      wsum += wt;
      ml += wt * fLl[idx];
    }
  }
  wsum = Math.max(wsum, 1e-6);
  ml /= wsum;

  let vl = 0;
  let vg = 0;
  let vgm = 0;
  for (let y = iy0; y < iy1; y++) {
    const row = y * w;
    for (let x = ix0; x < ix1; x++) {
      const idx = row + x;
      const wt = wq[idx];
      const dl = fLl[idx] - ml;
      vl += wt * dl * dl;
      const gxv = fGx[idx];
      const gyv = fGy[idx];
      vg += wt * (gxv * gxv + gyv * gyv);
      const gm = fGm[idx];
      vgm += wt * gm * gm;
    }
  }
  const invSl = 1.0 / Math.sqrt(vl / wsum + 1e-8);
  const invG = 1.0 / Math.sqrt(vg / wsum + 1e-8);
  const invGm = 1.0 / Math.sqrt(vgm / wsum + 1e-8);

  const oLl = out.lLoc;
  const oGx = out.gx;
  const oGy = out.gy;
  const oGm = out.gmag;
  const n4 = n & ~3;
  let i = 0;
  for (; i < n4; i += 4) {
    oLl[i] = (fLl[i] - ml) * invSl;
    oGx[i] = fGx[i] * invG;
    oGy[i] = fGy[i] * invG;
    oGm[i] = fGm[i] * invGm;

    oLl[i + 1] = (fLl[i + 1] - ml) * invSl;
    oGx[i + 1] = fGx[i + 1] * invG;
    oGy[i + 1] = fGy[i + 1] * invG;
    oGm[i + 1] = fGm[i + 1] * invGm;

    oLl[i + 2] = (fLl[i + 2] - ml) * invSl;
    oGx[i + 2] = fGx[i + 2] * invG;
    oGy[i + 2] = fGy[i + 2] * invG;
    oGm[i + 2] = fGm[i + 2] * invGm;

    oLl[i + 3] = (fLl[i + 3] - ml) * invSl;
    oGx[i + 3] = fGx[i + 3] * invG;
    oGy[i + 3] = fGy[i + 3] * invG;
    oGm[i + 3] = fGm[i + 3] * invGm;
  }
  for (; i < n; i++) {
    oLl[i] = (fLl[i] - ml) * invSl;
    oGx[i] = fGx[i] * invG;
    oGy[i] = fGy[i] * invG;
    oGm[i] = fGm[i] * invGm;
  }
  return out;
}

/**
 * Fused `standardizeGlobal(rf, intMask)` + `shiftArrayEdge(..., dx, dy)` into `out`.
 * Bit-for-bit identical to separate standardize + edge-clamped shift while avoiding
 * 20 per-verify Float32Array allocations and an entire memory copy pass.
 */
function standardizeAndShiftRefInto(feat, w, h, ix0, iy0, ix1, iy1, dx, dy, out) {
  const fLl = feat.lLoc;
  const fGx = feat.gx;
  const fGy = feat.gy;
  const fGm = feat.gmag;

  const wsum = Math.max((ix1 - ix0) * (iy1 - iy0), 1e-6);
  let ml = 0;
  for (let y = iy0; y < iy1; y++) {
    const row = y * w;
    for (let x = ix0; x < ix1; x++) {
      ml += fLl[row + x];
    }
  }
  ml /= wsum;

  let vl = 0;
  let vg = 0;
  let vgm = 0;
  for (let y = iy0; y < iy1; y++) {
    const row = y * w;
    for (let x = ix0; x < ix1; x++) {
      const idx = row + x;
      const dl = fLl[idx] - ml;
      vl += dl * dl;
      const gxv = fGx[idx];
      const gyv = fGy[idx];
      vg += gxv * gxv + gyv * gyv;
      const gm = fGm[idx];
      vgm += gm * gm;
    }
  }
  const invSl = 1.0 / Math.sqrt(vl / wsum + 1e-8);
  const invG = 1.0 / Math.sqrt(vg / wsum + 1e-8);
  const invGm = 1.0 / Math.sqrt(vgm / wsum + 1e-8);

  const oLl = out.lLoc;
  const oGx = out.gx;
  const oGy = out.gy;
  const oGm = out.gmag;

  if (dx === 0 && dy === 0) {
    const n = w * h;
    const n4 = n & ~3;
    let i = 0;
    for (; i < n4; i += 4) {
      oLl[i] = (fLl[i] - ml) * invSl;
      oGx[i] = fGx[i] * invG;
      oGy[i] = fGy[i] * invG;
      oGm[i] = fGm[i] * invGm;

      oLl[i + 1] = (fLl[i + 1] - ml) * invSl;
      oGx[i + 1] = fGx[i + 1] * invG;
      oGy[i + 1] = fGy[i + 1] * invG;
      oGm[i + 1] = fGm[i + 1] * invGm;

      oLl[i + 2] = (fLl[i + 2] - ml) * invSl;
      oGx[i + 2] = fGx[i + 2] * invG;
      oGy[i + 2] = fGy[i + 2] * invG;
      oGm[i + 2] = fGm[i + 2] * invGm;

      oLl[i + 3] = (fLl[i + 3] - ml) * invSl;
      oGx[i + 3] = fGx[i + 3] * invG;
      oGy[i + 3] = fGy[i + 3] * invG;
      oGm[i + 3] = fGm[i + 3] * invGm;
    }
    for (; i < n; i++) {
      oLl[i] = (fLl[i] - ml) * invSl;
      oGx[i] = fGx[i] * invG;
      oGy[i] = fGy[i] * invG;
      oGm[i] = fGm[i] * invGm;
    }
    return out;
  }

  const xSafe0 = dx > 0 ? (dx < w ? dx : w) : 0;
  const xSafe1 = dx < 0 ? (w + dx > 0 ? w + dx : 0) : w;
  for (let y = 0; y < h; y++) {
    let sy = y - dy;
    if (sy < 0) sy = 0;
    else if (sy >= h) sy = h - 1;
    const dRow = y * w;
    const sRow = sy * w;

    // Left clamped border (sx = 0)
    if (xSafe0 > 0) {
      const s0 = sRow;
      const vLl = (fLl[s0] - ml) * invSl;
      const vGx = fGx[s0] * invG;
      const vGy = fGy[s0] * invG;
      const vGm = fGm[s0] * invGm;
      for (let x = 0; x < xSafe0; x++) {
        const d = dRow + x;
        oLl[d] = vLl;
        oGx[d] = vGx;
        oGy[d] = vGy;
        oGm[d] = vGm;
      }
    }

    // Unclamped interior span
    for (let x = xSafe0; x < xSafe1; x++) {
      const d = dRow + x;
      const s = sRow + x - dx;
      oLl[d] = (fLl[s] - ml) * invSl;
      oGx[d] = fGx[s] * invG;
      oGy[d] = fGy[s] * invG;
      oGm[d] = fGm[s] * invGm;
    }

    // Right clamped border (sx = w - 1)
    if (xSafe1 < w) {
      const sLast = sRow + w - 1;
      const vLl = (fLl[sLast] - ml) * invSl;
      const vGx = fGx[sLast] * invG;
      const vGy = fGy[sLast] * invG;
      const vGm = fGm[sLast] * invGm;
      for (let x = xSafe1; x < w; x++) {
        const d = dRow + x;
        oLl[d] = vLl;
        oGx[d] = vGx;
        oGy[d] = vGy;
        oGm[d] = vGm;
      }
    }
  }
  return out;
}

/**
 * Exact 2-pass weighted NCC over a rectangular shifted window (degenerate/cancellation fallback).
 */
function exactZoneNcc(aArr, bArr, wq, w, qx0, qy0, qx1, qy1, dx, dy) {
  let wsum = 0;
  let sA = 0;
  let sB = 0;
  for (let y = qy0; y < qy1; y++) {
    const qRow = y * w;
    const rRow = (y - dy) * w;
    for (let x = qx0; x < qx1; x++) {
      const qIdx = qRow + x;
      const wt = wq[qIdx];
      if (wt === 0) continue;
      wsum += wt;
      sA += wt * aArr[qIdx];
      sB += wt * bArr[rRow + x - dx];
    }
  }
  if (wsum < 1e-4) return 0.0;
  const mA = sA / wsum;
  const mB = sB / wsum;
  let va = 0;
  let vb = 0;
  let cov = 0;
  for (let y = qy0; y < qy1; y++) {
    const qRow = y * w;
    const rRow = (y - dy) * w;
    for (let x = qx0; x < qx1; x++) {
      const qIdx = qRow + x;
      const wt = wq[qIdx];
      if (wt === 0) continue;
      const da = aArr[qIdx] - mA;
      const db = bArr[rRow + x - dx] - mB;
      const wda = wt * da;
      va += wda * da;
      vb += wt * db * db;
      cov += wda * db;
    }
  }
  const den = Math.sqrt(va * vb);
  if (den < 1e-8) return 0.0;
  const v = cov / den;
  return v < -1 ? -1 : v > 1 ? 1 : v;
}

/**
 * Exact box gradient energy fallback when 2D integral-image subtraction nears ULP floor.
 */
function exactBoxGradEnergy(gx, gy, wq, w, x0, y0, x1, y1) {
  let sum = 0;
  if (wq) {
    for (let y = y0; y < y1; y++) {
      const row = y * w;
      for (let x = x0; x < x1; x++) {
        const idx = row + x;
        const wt = wq[idx];
        if (wt === 0) continue;
        const gxv = gx[idx];
        const gyv = gy[idx];
        sum += wt * (gxv * gxv + gyv * gyv);
      }
    }
  } else {
    for (let y = y0; y < y1; y++) {
      const row = y * w;
      for (let x = x0; x < x1; x++) {
        const idx = row + x;
        const gxv = gx[idx];
        const gyv = gy[idx];
        sum += gxv * gxv + gyv * gyv;
      }
    }
  }
  return sum;
}

function finalizeNcc(sAA, sBB, sA, sB, sAB, invWsum, scaleA, scaleB, aArr, bArr, wq, w, qx0, qy0, qx1, qy1, dx, dy) {
  if (scaleA <= 0 || scaleB <= 0) return 0.0;
  const mA = sA * invWsum;
  const mB = sB * invWsum;
  const va = sAA - sA * mA;
  const vb = sBB - sB * mB;
  if (va <= 1e-10 * scaleA || vb <= 1e-10 * scaleB) {
    return exactZoneNcc(aArr, bArr, wq, w, qx0, qy0, qx1, qy1, dx, dy);
  }
  const den = Math.sqrt(va * vb);
  if (den < 1e-8) return 0.0;
  const v = (sAB - sA * mB) / den;
  return v < -1 ? -1 : v > 1 ? 1 : v;
}

/**
 * Precompute O(1) query 2D prefix sums (and weighted maps when glared) once per verify call.
 */
function prepareQueryShiftCache(qf, wq, hasGlare, w, h) {
  const n = w * h;
  const iw = w + 1;
  const intLen = iw * (h + 1);
  const qIntW = ensureSyncF64('qIntW', intLen);
  const qIntGq2 = ensureSyncF64('qIntGq2', intLen);
  const qIntGm = ensureSyncF64('qIntGm', intLen);
  const qIntGm2 = ensureSyncF64('qIntGm2', intLen);
  const qGx = qf.gx;
  const qGy = qf.gy;
  const qGm = qf.gmag;

  for (let x = 0; x <= w; x++) {
    qIntW[x] = 0;
    qIntGq2[x] = 0;
    qIntGm[x] = 0;
    qIntGm2[x] = 0;
  }

  let wqGx = null;
  let wqGy = null;
  let wqGm = null;
  if (hasGlare) {
    wqGx = ensureSyncF64('wqGx', n);
    wqGy = ensureSyncF64('wqGy', n);
    wqGm = ensureSyncF64('wqGm', n);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      const prevI = y * iw;
      const currI = (y + 1) * iw;
      qIntW[currI] = 0;
      qIntGq2[currI] = 0;
      qIntGm[currI] = 0;
      qIntGm2[currI] = 0;
      let rW = 0;
      let rGq2 = 0;
      let rGm = 0;
      let rGm2 = 0;
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        const wt = wq[idx];
        const gxv = qGx[idx];
        const gyv = qGy[idx];
        const gmv = qGm[idx];
        const wgm = wt * gmv;
        wqGx[idx] = wt * gxv;
        wqGy[idx] = wt * gyv;
        wqGm[idx] = wgm;
        rW += wt;
        rGq2 += wt * (gxv * gxv + gyv * gyv);
        rGm += wgm;
        rGm2 += wgm * gmv;
        const pOff = prevI + x + 1;
        const cOff = currI + x + 1;
        qIntW[cOff] = qIntW[pOff] + rW;
        qIntGq2[cOff] = qIntGq2[pOff] + rGq2;
        qIntGm[cOff] = qIntGm[pOff] + rGm;
        qIntGm2[cOff] = qIntGm2[pOff] + rGm2;
      }
    }
  } else {
    for (let y = 0; y < h; y++) {
      const row = y * w;
      const prevI = y * iw;
      const currI = (y + 1) * iw;
      qIntW[currI] = 0;
      qIntGq2[currI] = 0;
      qIntGm[currI] = 0;
      qIntGm2[currI] = 0;
      let rGq2 = 0;
      let rGm = 0;
      let rGm2 = 0;
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        const gxv = qGx[idx];
        const gyv = qGy[idx];
        const gmv = qGm[idx];
        rGq2 += gxv * gxv + gyv * gyv;
        rGm += gmv;
        rGm2 += gmv * gmv;
        const pOff = prevI + x + 1;
        const cOff = currI + x + 1;
        qIntW[cOff] = qIntW[pOff] + (x + 1);
        qIntGq2[cOff] = qIntGq2[pOff] + rGq2;
        qIntGm[cOff] = qIntGm[pOff] + rGm;
        qIntGm2[cOff] = qIntGm2[pOff] + rGm2;
      }
    }
  }
  return { qIntW, qIntGq2, qIntGm, qIntGm2, wqGx, wqGy, wqGm, iw };
}

function findBestShift(qf, rf, wq, hasGlare, qCache, w, h, x0, y0, x1, y1, maxShift) {
  const qGx = qf.gx;
  const qGy = qf.gy;
  const qGm = qf.gmag;
  const rGx = rf.gx;
  const rGy = rf.gy;
  const rGm = rf.gmag;

  const { qIntW, qIntGq2, qIntGm, qIntGm2, wqGx, wqGy, wqGm, iw } = qCache;

  let bestS = -2.0;
  let bestDx = 0;
  let bestDy = 0;

  if (!hasGlare) {
    // Glare-free fast path: O(1) integral sums for both query and reference;
    // inner loop does only 3 multiply-adds per pixel (4x unrolled)!
    const intLen = iw * (h + 1);
    const rIntGr2 = ensureSyncF64('rIntGr2', intLen);
    const rIntGm = ensureSyncF64('rIntGm', intLen);
    const rIntGm2 = ensureSyncF64('rIntGm2', intLen);
    for (let x = 0; x <= w; x++) {
      rIntGr2[x] = 0;
      rIntGm[x] = 0;
      rIntGm2[x] = 0;
    }
    for (let y = 0; y < h; y++) {
      const row = y * w;
      const prevI = y * iw;
      const currI = (y + 1) * iw;
      rIntGr2[currI] = 0;
      rIntGm[currI] = 0;
      rIntGm2[currI] = 0;
      let sGr2 = 0;
      let sGm = 0;
      let sGm2 = 0;
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        const gxv = rGx[idx];
        const gyv = rGy[idx];
        const gmv = rGm[idx];
        sGr2 += gxv * gxv + gyv * gyv;
        sGm += gmv;
        sGm2 += gmv * gmv;
        const pOff = prevI + x + 1;
        const cOff = currI + x + 1;
        rIntGr2[cOff] = rIntGr2[pOff] + sGr2;
        rIntGm[cOff] = rIntGm[pOff] + sGm;
        rIntGm2[cOff] = rIntGm2[pOff] + sGm2;
      }
    }

    for (let dy = -maxShift; dy <= maxShift; dy++) {
      const qy0 = y0 > dy ? y0 : dy;
      const qy1 = y1 < h + dy ? y1 : h + dy;
      if (qy1 <= qy0) continue;
      const ry0 = qy0 - dy;
      const ry1 = qy1 - dy;
      const qiy0 = qy0 * iw;
      const qiy1 = qy1 * iw;
      const riy0 = ry0 * iw;
      const riy1 = ry1 * iw;

      for (let dx = -maxShift; dx <= maxShift; dx++) {
        const qx0 = x0 > dx ? x0 : dx;
        const qx1 = x1 < w + dx ? x1 : w + dx;
        if (qx1 <= qx0) continue;
        const rx0 = qx0 - dx;
        const rx1 = qx1 - dx;

        const wsum = (qx1 - qx0) * (qy1 - qy0);
        const qA = qiy1 + qx1;
        const qB = qiy0 + qx1;
        const qC = qiy1 + qx0;
        const qD = qiy0 + qx0;
        let nq = qIntGq2[qA] - qIntGq2[qB] - qIntGq2[qC] + qIntGq2[qD];
        const sa = qIntGm[qA] - qIntGm[qB] - qIntGm[qC] + qIntGm[qD];
        const saa = qIntGm2[qA] - qIntGm2[qB] - qIntGm2[qC] + qIntGm2[qD];

        const rA = riy1 + rx1;
        const rB = riy0 + rx1;
        const rC = riy1 + rx0;
        const rD = riy0 + rx0;
        let nr = rIntGr2[rA] - rIntGr2[rB] - rIntGr2[rC] + rIntGr2[rD];
        const sb = rIntGm[rA] - rIntGm[rB] - rIntGm[rC] + rIntGm[rD];
        const sbb = rIntGm2[rA] - rIntGm2[rB] - rIntGm2[rC] + rIntGm2[rD];

        if (qIntGq2[qA] > 0 && nq <= 1e-10 * qIntGq2[qA]) {
          nq = exactBoxGradEnergy(qGx, qGy, null, w, qx0, qy0, qx1, qy1);
        }
        if (rIntGr2[rA] > 0 && nr <= 1e-10 * rIntGr2[rA]) {
          nr = exactBoxGradEnergy(rGx, rGy, null, w, rx0, ry0, rx1, ry1);
        }

        let dot = 0;
        let sab = 0;
        const span4 = (qx1 - qx0) & ~3;
        for (let y = qy0; y < qy1; y++) {
          let qi = y * w + qx0;
          let ri = (y - dy) * w + rx0;
          const qiEnd4 = qi + span4;
          const qiEnd = y * w + qx1;
          for (; qi < qiEnd4; qi += 4, ri += 4) {
            dot += qGx[qi] * rGx[ri] + qGy[qi] * rGy[ri]
              + qGx[qi + 1] * rGx[ri + 1] + qGy[qi + 1] * rGy[ri + 1]
              + qGx[qi + 2] * rGx[ri + 2] + qGy[qi + 2] * rGy[ri + 2]
              + qGx[qi + 3] * rGx[ri + 3] + qGy[qi + 3] * rGy[ri + 3];
            sab += qGm[qi] * rGm[ri]
              + qGm[qi + 1] * rGm[ri + 1]
              + qGm[qi + 2] * rGm[ri + 2]
              + qGm[qi + 3] * rGm[ri + 3];
          }
          for (; qi < qiEnd; qi++, ri++) {
            dot += qGx[qi] * rGx[ri] + qGy[qi] * rGy[ri];
            sab += qGm[qi] * rGm[ri];
          }
        }

        const denG = nq > 0 && nr > 0 ? Math.sqrt(nq * nr) : 0.0;
        let sOri = denG >= 1e-8 ? dot / denG : 0.0;
        if (sOri < -1) sOri = -1;
        else if (sOri > 1) sOri = 1;

        const sMag = finalizeNcc(
          saa, sbb, sa, sb, sab, 1.0 / wsum, qIntGm2[qA], rIntGm2[rA], qGm, rGm, wq, w, qx0, qy0, qx1, qy1, dx, dy
        );
        const s = 0.60 * sOri + 0.40 * sMag;
        if (s > bestS) {
          bestS = s;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }
    return [bestDx, bestDy];
  }

  // Glare-weighted path: precompute rGr2/rGm2 once per candidate + O(1) query integral sums + 1-pass 4x unrolled
  const n = w * h;
  const rGr2 = ensureSyncF32('rGr2', n);
  const rGm2 = ensureSyncF32('rGm2', n);
  const n4 = n & ~3;
  let k = 0;
  for (; k < n4; k += 4) {
    rGr2[k] = rGx[k] * rGx[k] + rGy[k] * rGy[k];
    rGm2[k] = rGm[k] * rGm[k];
    rGr2[k + 1] = rGx[k + 1] * rGx[k + 1] + rGy[k + 1] * rGy[k + 1];
    rGm2[k + 1] = rGm[k + 1] * rGm[k + 1];
    rGr2[k + 2] = rGx[k + 2] * rGx[k + 2] + rGy[k + 2] * rGy[k + 2];
    rGm2[k + 2] = rGm[k + 2] * rGm[k + 2];
    rGr2[k + 3] = rGx[k + 3] * rGx[k + 3] + rGy[k + 3] * rGy[k + 3];
    rGm2[k + 3] = rGm[k + 3] * rGm[k + 3];
  }
  for (; k < n; k++) {
    rGr2[k] = rGx[k] * rGx[k] + rGy[k] * rGy[k];
    rGm2[k] = rGm[k] * rGm[k];
  }

  for (let dy = -maxShift; dy <= maxShift; dy++) {
    const qy0 = y0 > dy ? y0 : dy;
    const qy1 = y1 < h + dy ? y1 : h + dy;
    if (qy1 <= qy0) continue;
    const qiy0 = qy0 * iw;
    const qiy1 = qy1 * iw;

    for (let dx = -maxShift; dx <= maxShift; dx++) {
      const qx0 = x0 > dx ? x0 : dx;
      const qx1 = x1 < w + dx ? x1 : w + dx;
      if (qx1 <= qx0) continue;

      const qA = qiy1 + qx1;
      const qB = qiy0 + qx1;
      const qC = qiy1 + qx0;
      const qD = qiy0 + qx0;
      const wsum = qIntW[qA] - qIntW[qB] - qIntW[qC] + qIntW[qD];

      let s = 0.0;
      if (wsum >= 1e-4) {
        let nq = qIntGq2[qA] - qIntGq2[qB] - qIntGq2[qC] + qIntGq2[qD];
        const sa = qIntGm[qA] - qIntGm[qB] - qIntGm[qC] + qIntGm[qD];
        const saa = qIntGm2[qA] - qIntGm2[qB] - qIntGm2[qC] + qIntGm2[qD];

        if (qIntGq2[qA] > 0 && nq <= 1e-10 * qIntGq2[qA]) {
          nq = exactBoxGradEnergy(qGx, qGy, wq, w, qx0, qy0, qx1, qy1);
        }

        let dot = 0;
        let nr = 0;
        let sb = 0;
        let sbb = 0;
        let sab = 0;
        const rx0 = qx0 - dx;
        const span4 = (qx1 - qx0) & ~3;
        for (let y = qy0; y < qy1; y++) {
          let qi = y * w + qx0;
          let ri = (y - dy) * w + rx0;
          const qiEnd4 = qi + span4;
          const qiEnd = y * w + qx1;
          for (; qi < qiEnd4; qi += 4, ri += 4) {
            const w0 = wq[qi], w1 = wq[qi + 1], w2 = wq[qi + 2], w3 = wq[qi + 3];
            const gm0 = rGm[ri], gm1 = rGm[ri + 1], gm2 = rGm[ri + 2], gm3 = rGm[ri + 3];
            dot += wqGx[qi] * rGx[ri] + wqGy[qi] * rGy[ri]
              + wqGx[qi + 1] * rGx[ri + 1] + wqGy[qi + 1] * rGy[ri + 1]
              + wqGx[qi + 2] * rGx[ri + 2] + wqGy[qi + 2] * rGy[ri + 2]
              + wqGx[qi + 3] * rGx[ri + 3] + wqGy[qi + 3] * rGy[ri + 3];
            nr += w0 * rGr2[ri] + w1 * rGr2[ri + 1] + w2 * rGr2[ri + 2] + w3 * rGr2[ri + 3];
            sb += w0 * gm0 + w1 * gm1 + w2 * gm2 + w3 * gm3;
            sbb += w0 * rGm2[ri] + w1 * rGm2[ri + 1] + w2 * rGm2[ri + 2] + w3 * rGm2[ri + 3];
            sab += wqGm[qi] * gm0 + wqGm[qi + 1] * gm1 + wqGm[qi + 2] * gm2 + wqGm[qi + 3] * gm3;
          }
          for (; qi < qiEnd; qi++, ri++) {
            const wt = wq[qi];
            const gmr = rGm[ri];
            dot += wqGx[qi] * rGx[ri] + wqGy[qi] * rGy[ri];
            nr += wt * rGr2[ri];
            sb += wt * gmr;
            sbb += wt * rGm2[ri];
            sab += wqGm[qi] * gmr;
          }
        }

        const denG = nq > 0 && nr > 0 ? Math.sqrt(nq * nr) : 0.0;
        let sOri = denG >= 1e-8 ? dot / denG : 0.0;
        if (sOri < -1) sOri = -1;
        else if (sOri > 1) sOri = 1;

        const sMag = finalizeNcc(
          saa, sbb, sa, sb, sab, 1.0 / wsum, qIntGm2[qA], sbb, qGm, rGm, wq, w, qx0, qy0, qx1, qy1, dx, dy
        );
        s = 0.60 * sOri + 0.40 * sMag;
      }

      if (s > bestS) {
        bestS = s;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }
  return [bestDx, bestDy];
}

/**
 * Fast fused 1-pass band/footer scorer (`useCauchy = false, useChroma = false`).
 * Called 30x per candidate; eliminates Pass 2 completely with exact fallback on constant patches.
 */
function scoreZoneBandFast(qf, rf, wq, w, h, x0, y0, x1, y1, dx, dy, minMass) {
  const qx0 = x0 > dx ? x0 : dx;
  const qy0 = y0 > dy ? y0 : dy;
  const qx1 = x1 < w + dx ? x1 : w + dx;
  const qy1 = y1 < h + dy ? y1 : h + dy;
  if (qx1 <= qx0 || qy1 <= qy0) return 0.5;
  const area = Math.max(1, (y1 - y0) * (x1 - x0));

  const qGx = qf.gx;
  const qGy = qf.gy;
  const qGm = qf.gmag;
  const qLl = qf.lLoc;
  const rGx = rf.gx;
  const rGy = rf.gy;
  const rGm = rf.gmag;
  const rLl = rf.lLoc;

  let wsum = 0;
  let dot = 0;
  let nq = 0;
  let nr = 0;
  let sGmA = 0;
  let sGmB = 0;
  let sGmAA = 0;
  let sGmBB = 0;
  let sGmAB = 0;
  let sLA = 0;
  let sLB = 0;
  let sLAA = 0;
  let sLBB = 0;
  let sLAB = 0;

  const rx0 = qx0 - dx;
  const span2 = (qx1 - qx0) & ~1;
  for (let y = qy0; y < qy1; y++) {
    let qi = y * w + qx0;
    let ri = (y - dy) * w + rx0;
    const qiEnd2 = qi + span2;
    const qiEnd = y * w + qx1;
    for (; qi < qiEnd2; qi += 2, ri += 2) {
      const w0 = wq[qi];
      if (w0 !== 0) {
        const gxq0 = qGx[qi], gyq0 = qGy[qi], gxr0 = rGx[ri], gyr0 = rGy[ri];
        const gmA0 = qGm[qi], gmB0 = rGm[ri];
        const lA0 = qLl[qi], lB0 = rLl[ri];
        const wGmA0 = w0 * gmA0;
        const wLA0 = w0 * lA0;
        wsum += w0;
        dot += w0 * (gxq0 * gxr0 + gyq0 * gyr0);
        nq += w0 * (gxq0 * gxq0 + gyq0 * gyq0);
        nr += w0 * (gxr0 * gxr0 + gyr0 * gyr0);
        sGmA += wGmA0;
        sGmB += w0 * gmB0;
        sGmAA += wGmA0 * gmA0;
        sGmBB += w0 * gmB0 * gmB0;
        sGmAB += wGmA0 * gmB0;
        sLA += wLA0;
        sLB += w0 * lB0;
        sLAA += wLA0 * lA0;
        sLBB += w0 * lB0 * lB0;
        sLAB += wLA0 * lB0;
      }

      const qi1 = qi + 1;
      const w1 = wq[qi1];
      if (w1 !== 0) {
        const ri1 = ri + 1;
        const gxq1 = qGx[qi1], gyq1 = qGy[qi1], gxr1 = rGx[ri1], gyr1 = rGy[ri1];
        const gmA1 = qGm[qi1], gmB1 = rGm[ri1];
        const lA1 = qLl[qi1], lB1 = rLl[ri1];
        const wGmA1 = w1 * gmA1;
        const wLA1 = w1 * lA1;
        wsum += w1;
        dot += w1 * (gxq1 * gxr1 + gyq1 * gyr1);
        nq += w1 * (gxq1 * gxq1 + gyq1 * gyq1);
        nr += w1 * (gxr1 * gxr1 + gyr1 * gyr1);
        sGmA += wGmA1;
        sGmB += w1 * gmB1;
        sGmAA += wGmA1 * gmA1;
        sGmBB += w1 * gmB1 * gmB1;
        sGmAB += wGmA1 * gmB1;
        sLA += wLA1;
        sLB += w1 * lB1;
        sLAA += wLA1 * lA1;
        sLBB += w1 * lB1 * lB1;
        sLAB += wLA1 * lB1;
      }
    }
    if (qi < qiEnd) {
      const wt = wq[qi];
      if (wt !== 0) {
        const gxq = qGx[qi], gyq = qGy[qi], gxr = rGx[ri], gyr = rGy[ri];
        const gmA = qGm[qi], gmB = rGm[ri];
        const lA = qLl[qi], lB = rLl[ri];
        const wGmA = wt * gmA;
        const wLA = wt * lA;
        wsum += wt;
        dot += wt * (gxq * gxr + gyq * gyr);
        nq += wt * (gxq * gxq + gyq * gyq);
        nr += wt * (gxr * gxr + gyr * gyr);
        sGmA += wGmA;
        sGmB += wt * gmB;
        sGmAA += wGmA * gmA;
        sGmBB += wt * gmB * gmB;
        sGmAB += wGmA * gmB;
        sLA += wLA;
        sLB += wt * lB;
        sLAA += wLA * lA;
        sLBB += wt * lB * lB;
        sLAB += wLA * lB;
      }
    }
  }

  if (wsum / area < minMass || wsum < 1e-4) return 0.5;

  const denG = Math.sqrt(nq * nr);
  let gOri = denG >= 1e-8 ? dot / denG : 0.0;
  if (gOri < -1) gOri = -1;
  else if (gOri > 1) gOri = 1;

  const invW = 1.0 / wsum;
  const gMag = finalizeNcc(sGmAA, sGmBB, sGmA, sGmB, sGmAB, invW, sGmAA, sGmBB, qGm, rGm, wq, w, qx0, qy0, qx1, qy1, dx, dy);
  const lNcc = finalizeNcc(sLAA, sLBB, sLA, sLB, sLAB, invW, sLAA, sLBB, qLl, rLl, wq, w, qx0, qy0, qx1, qy1, dx, dy);

  const raw = 0.40 * gOri + 0.25 * gMag + 0.35 * lNcc;
  const mapped = 0.5 * (raw + 1.0);
  return mapped < 0 ? 0 : mapped > 1 ? 1 : mapped;
}

/**
 * Fused 2-pass art/interior scorer (`useCauchy = true, useChroma = true`).
 * Cuts 4 full-zone passes down to 2 passes (Pass 1: moments, Pass 2: fused Cauchy NCC).
 */
function scoreZoneCauchyChroma(qf, rf, wq, w, h, x0, y0, x1, y1, dx, dy, tau, minMass, validArea = null) {
  const qx0 = x0 > dx ? x0 : dx;
  const qy0 = y0 > dy ? y0 : dy;
  const qx1 = x1 < w + dx ? x1 : w + dx;
  const qy1 = y1 < h + dy ? y1 : h + dy;
  if (qx1 <= qx0 || qy1 <= qy0) return 0.5;
  const area = Math.max(1, validArea !== null ? Number(validArea) : (y1 - y0) * (x1 - x0));

  const qGx = qf.gx;
  const qGy = qf.gy;
  const qGm = qf.gmag;
  const qLl = qf.lLoc;
  const rGx = rf.gx;
  const rGy = rf.gy;
  const rGm = rf.gmag;
  const rLl = rf.lLoc;
  const qRg = qf.rgLoc;
  const rRg = rf.rgLoc;
  const qBy = qf.byLoc;
  const rBy = rf.byLoc;

  let wsum = 0;
  let dot = 0;
  let nq = 0;
  let nr = 0;
  let sGmA = 0, sGmB = 0, sGmAA = 0, sGmBB = 0, sGmAB = 0;
  let sLA = 0, sLB = 0, sLAA = 0, sLBB = 0;
  let sRgA = 0, sRgB = 0, sRgAA = 0, sRgBB = 0, sRgAB = 0;
  let sByA = 0, sByB = 0, sByAA = 0, sByBB = 0, sByAB = 0;

  const rx0 = qx0 - dx;
  for (let y = qy0; y < qy1; y++) {
    let qi = y * w + qx0;
    let ri = (y - dy) * w + rx0;
    const qiEnd = y * w + qx1;
    for (; qi < qiEnd; qi++, ri++) {
      const wt = wq[qi];
      if (wt === 0) continue;

      const gxq = qGx[qi], gyq = qGy[qi], gxr = rGx[ri], gyr = rGy[ri];
      wsum += wt;
      dot += wt * (gxq * gxr + gyq * gyr);
      nq += wt * (gxq * gxq + gyq * gyq);
      nr += wt * (gxr * gxr + gyr * gyr);

      const gmA = qGm[qi], gmB = rGm[ri];
      const wGmA = wt * gmA;
      sGmA += wGmA;
      sGmB += wt * gmB;
      sGmAA += wGmA * gmA;
      sGmBB += wt * gmB * gmB;
      sGmAB += wGmA * gmB;

      const lA = qLl[qi], lB = rLl[ri];
      sLA += wt * lA;
      sLB += wt * lB;
      sLAA += wt * lA * lA;
      sLBB += wt * lB * lB;

      const rgA = qRg[qi], rgB = rRg[ri];
      const wRgA = wt * rgA;
      sRgA += wRgA;
      sRgB += wt * rgB;
      sRgAA += wRgA * rgA;
      sRgBB += wt * rgB * rgB;
      sRgAB += wRgA * rgB;

      const byA = qBy[qi], byB = rBy[ri];
      const wByA = wt * byA;
      sByA += wByA;
      sByB += wt * byB;
      sByAA += wByA * byA;
      sByBB += wt * byB * byB;
      sByAB += wByA * byB;
    }
  }

  if (wsum / area < minMass || wsum < 1e-4) return 0.5;

  const denG = Math.sqrt(nq * nr);
  let gOri = denG >= 1e-8 ? dot / denG : 0.0;
  if (gOri < -1) gOri = -1;
  else if (gOri > 1) gOri = 1;

  const invW = 1.0 / wsum;
  const gMag = finalizeNcc(sGmAA, sGmBB, sGmA, sGmB, sGmAB, invW, sGmAA, sGmBB, qGm, rGm, wq, w, qx0, qy0, qx1, qy1, dx, dy);
  const nccRg = finalizeNcc(sRgAA, sRgBB, sRgA, sRgB, sRgAB, invW, sRgAA, sRgBB, qRg, rRg, wq, w, qx0, qy0, qx1, qy1, dx, dy);
  const nccBy = finalizeNcc(sByAA, sByBB, sByA, sByB, sByAB, invW, sByAA, sByBB, qBy, rBy, wq, w, qx0, qy0, qx1, qy1, dx, dy);

  const mLA = sLA * invW;
  const mLB = sLB * invW;
  let vLA = sLAA - sLA * mLA;
  let vLB = sLBB - sLB * mLB;
  if (vLA <= 1e-12 * sLAA || vLB <= 1e-12 * sLBB) {
    vLA = 0;
    vLB = 0;
    for (let y = qy0; y < qy1; y++) {
      let qi = y * w + qx0;
      let ri = (y - dy) * w + rx0;
      const qiEnd = y * w + qx1;
      for (; qi < qiEnd; qi++, ri++) {
        const wt = wq[qi];
        if (wt === 0) continue;
        const da = qLl[qi] - mLA;
        const db = rLl[ri] - mLB;
        vLA += wt * da * da;
        vLB += wt * db * db;
      }
    }
  }

  // Fused single-pass Cauchy-reweighted lLoc NCC (eliminates duplicate wr division pass)
  const invSa = 1.0 / Math.sqrt(vLA * invW + 1e-8);
  const invSb = 1.0 / Math.sqrt(vLB * invW + 1e-8);
  const inv3Tau = 1.0 / (3.0 * Math.max(tau, 1e-4));

  let rwSum = 0;
  let sza = 0;
  let szb = 0;
  let szaa = 0;
  let szbb = 0;
  let szab = 0;
  for (let y = qy0; y < qy1; y++) {
    let qi = y * w + qx0;
    let ri = (y - dy) * w + rx0;
    const qiEnd = y * w + qx1;
    for (; qi < qiEnd; qi++, ri++) {
      const wt = wq[qi];
      if (wt === 0) continue;
      const za = (qLl[qi] - mLA) * invSa;
      const zb = (rLl[ri] - mLB) * invSb;
      const e = (za - zb) * inv3Tau;
      const wr = wt / (1.0 + e * e);
      const wza = wr * za;
      rwSum += wr;
      sza += wza;
      szb += wr * zb;
      szaa += wza * za;
      szbb += wr * zb * zb;
      szab += wza * zb;
    }
  }

  let lNcc;
  if (rwSum < 1e-4) {
    lNcc = 0.0;
  } else {
    const invRw = 1.0 / rwSum;
    const mza = sza * invRw;
    const mzb = szb * invRw;
    let va = szaa - sza * mza;
    let vb = szbb - szb * mzb;
    let cov = szab - sza * mzb;
    if (va <= 1e-12 * szaa || vb <= 1e-12 * szbb) {
      va = 0;
      vb = 0;
      cov = 0;
      for (let y = qy0; y < qy1; y++) {
        let qi = y * w + qx0;
        let ri = (y - dy) * w + rx0;
        const qiEnd = y * w + qx1;
        for (; qi < qiEnd; qi++, ri++) {
          const wt = wq[qi];
          if (wt === 0) continue;
          const za = (qLl[qi] - mLA) * invSa;
          const zb = (rLl[ri] - mLB) * invSb;
          const e = (za - zb) * inv3Tau;
          const wr = wt / (1.0 + e * e);
          const da = za - mza;
          const db = zb - mzb;
          const wda = wr * da;
          va += wda * da;
          vb += wr * db * db;
          cov += wda * db;
        }
      }
    }
    const denL = Math.sqrt(va * vb);
    lNcc = denL >= 1e-8 ? cov / denL : 0.0;
    if (lNcc < -1) lNcc = -1;
    else if (lNcc > 1) lNcc = 1;
  }

  const raw = 0.35 * gOri + 0.25 * gMag + 0.28 * lNcc + 0.06 * nccRg + 0.06 * nccBy;
  const mapped = 0.5 * (raw + 1.0);
  return mapped < 0 ? 0 : mapped > 1 ? 1 : mapped;
}

/**
 * Fused pairwise Cauchy residual similarity for `(ri, rj)` at a single micro-offset `(ddx, ddy)`.
 * Reads `qn` directly with offset `qOff = -ddy * w - ddx` (zero `qMicro` allocations) and skips
 * `artBox` spans when `maskArt` is true.
 */
function cauchyResidualSimPair(
  qn, ri, rj, wIJ, w, h, bx0, by0, bx1, by1, ddx, ddy, invT2, maskArt, ax0, ay0, ax1, ay1
) {
  const qLl = qn.lLoc, qGx = qn.gx, qGy = qn.gy, qGm = qn.gmag;
  const iLl = ri.lLoc, iGx = ri.gx, iGy = ri.gy, iGm = ri.gmag;
  const jLl = rj.lLoc, jGx = rj.gx, jGy = rj.gy, jGm = rj.gmag;

  const safeOffset =
    bx0 - ddx >= 0 && bx1 - 1 - ddx < w && by0 - ddy >= 0 && by1 - 1 - ddy < h;

  let wsum = 0;
  let ssumI = 0;
  let ssumJ = 0;

  if (safeOffset) {
    const qOff = -ddy * w - ddx;
    for (let y = by0; y < by1; y++) {
      const row = y * w;
      if (maskArt && y >= ay0 && y < ay1) {
        const leftEnd = ax0 < bx1 ? ax0 : bx1;
        for (let x = bx0; x < leftEnd; x++) {
          const p = row + x;
          const wt = wIJ[p];
          if (wt === 0) continue;
          const qp = p + qOff;
          const ql = qLl[qp], qgx = qGx[qp], qgy = qGy[qp], qgm = qGm[qp];
          const dli = ql - iLl[p], dgxi = qgx - iGx[p], dgyi = qgy - iGy[p], dmi = qgm - iGm[p];
          const e2i = 0.45 * dli * dli + 0.35 * (dgxi * dgxi + dgyi * dgyi) + 0.20 * dmi * dmi;
          const dlj = ql - jLl[p], dgxj = qgx - jGx[p], dgyj = qgy - jGy[p], dmj = qgm - jGm[p];
          const e2j = 0.45 * dlj * dlj + 0.35 * (dgxj * dgxj + dgyj * dgyj) + 0.20 * dmj * dmj;
          wsum += wt;
          ssumI += wt / (1.0 + e2i * invT2);
          ssumJ += wt / (1.0 + e2j * invT2);
        }
        const rightStart = ax1 > bx0 ? ax1 : bx0;
        for (let x = rightStart; x < bx1; x++) {
          const p = row + x;
          const wt = wIJ[p];
          if (wt === 0) continue;
          const qp = p + qOff;
          const ql = qLl[qp], qgx = qGx[qp], qgy = qGy[qp], qgm = qGm[qp];
          const dli = ql - iLl[p], dgxi = qgx - iGx[p], dgyi = qgy - iGy[p], dmi = qgm - iGm[p];
          const e2i = 0.45 * dli * dli + 0.35 * (dgxi * dgxi + dgyi * dgyi) + 0.20 * dmi * dmi;
          const dlj = ql - jLl[p], dgxj = qgx - jGx[p], dgyj = qgy - jGy[p], dmj = qgm - jGm[p];
          const e2j = 0.45 * dlj * dlj + 0.35 * (dgxj * dgxj + dgyj * dgyj) + 0.20 * dmj * dmj;
          wsum += wt;
          ssumI += wt / (1.0 + e2i * invT2);
          ssumJ += wt / (1.0 + e2j * invT2);
        }
      } else {
        let p = row + bx0;
        const pEnd = row + bx1;
        for (; p < pEnd; p++) {
          const wt = wIJ[p];
          if (wt === 0) continue;
          const qp = p + qOff;
          const ql = qLl[qp], qgx = qGx[qp], qgy = qGy[qp], qgm = qGm[qp];
          const dli = ql - iLl[p], dgxi = qgx - iGx[p], dgyi = qgy - iGy[p], dmi = qgm - iGm[p];
          const e2i = 0.45 * dli * dli + 0.35 * (dgxi * dgxi + dgyi * dgyi) + 0.20 * dmi * dmi;
          const dlj = ql - jLl[p], dgxj = qgx - jGx[p], dgyj = qgy - jGy[p], dmj = qgm - jGm[p];
          const e2j = 0.45 * dlj * dlj + 0.35 * (dgxj * dgxj + dgyj * dgyj) + 0.20 * dmj * dmj;
          wsum += wt;
          ssumI += wt / (1.0 + e2i * invT2);
          ssumJ += wt / (1.0 + e2j * invT2);
        }
      }
    }
  } else {
    for (let y = by0; y < by1; y++) {
      let sy = y - ddy;
      if (sy < 0) sy = 0;
      else if (sy >= h) sy = h - 1;
      const row = y * w;
      const qRow = sy * w;
      const inArtY = maskArt && y >= ay0 && y < ay1;
      for (let x = bx0; x < bx1; x++) {
        if (inArtY && x >= ax0 && x < ax1) continue;
        const p = row + x;
        const wt = wIJ[p];
        if (wt === 0) continue;
        let sx = x - ddx;
        if (sx < 0) sx = 0;
        else if (sx >= w) sx = w - 1;
        const qp = qRow + sx;
        const ql = qLl[qp], qgx = qGx[qp], qgy = qGy[qp], qgm = qGm[qp];
        const dli = ql - iLl[p], dgxi = qgx - iGx[p], dgyi = qgy - iGy[p], dmi = qgm - iGm[p];
        const e2i = 0.45 * dli * dli + 0.35 * (dgxi * dgxi + dgyi * dgyi) + 0.20 * dmi * dmi;
        const dlj = ql - jLl[p], dgxj = qgx - jGx[p], dgyj = qgy - jGy[p], dmj = qgm - jGm[p];
        const e2j = 0.45 * dlj * dlj + 0.35 * (dgxj * dgxj + dgyj * dgyj) + 0.20 * dmj * dmj;
        wsum += wt;
        ssumI += wt / (1.0 + e2i * invT2);
        ssumJ += wt / (1.0 + e2j * invT2);
      }
    }
  }

  if (wsum < 1e-5) return [0.5, 0.5];
  const invW = 1.0 / wsum;
  return [ssumI * invW, ssumJ * invW];
}

/**
 * Exact 2-pass weighted NCC over `[bx0..bx1, by0..by1]` (skipping `artBox` if `maskArt`)
 * used only as degenerate constant-signal fallback for pairwise refinement.
 */
function exactPairwiseNcc(qArr, rArr, wIJ, w, bx0, by0, bx1, by1, mQ, mR, maskArt, ax0, ay0, ax1, ay1) {
  let vq = 0;
  let vr = 0;
  let cov = 0;
  for (let y = by0; y < by1; y++) {
    const row = y * w;
    const inArtY = maskArt && y >= ay0 && y < ay1;
    for (let x = bx0; x < bx1; x++) {
      if (inArtY && x >= ax0 && x < ax1) continue;
      const p = row + x;
      const wt = wIJ[p];
      if (wt === 0) continue;
      const dq = qArr[p] - mQ;
      const dr = rArr[p] - mR;
      const wdq = wt * dq;
      vq += wdq * dq;
      vr += wt * dr * dr;
      cov += wdq * dr;
    }
  }
  const den = Math.sqrt(vq * vr);
  if (den < 1e-8) return 0.0;
  const v = cov / den;
  return v < -1 ? -1 : v > 1 ? 1 : v;
}

/**
 * Fused 1-pass pairwise `mNcc = 0.5 * (siL + siG) - 0.5 * (sjL + sjG)` replacing
 * 6 separate full-image passes (`weightedNccFlat` x2 + `weightedGradOrientFlat` x2).
 */
function pairwiseNccMargin(qn, ri, rj, wIJ, w, bx0, by0, bx1, by1, maskArt, ax0, ay0, ax1, ay1) {
  const qLl = qn.lLoc, qGx = qn.gx, qGy = qn.gy;
  const iLl = ri.lLoc, iGx = ri.gx, iGy = ri.gy;
  const jLl = rj.lLoc, jGx = rj.gx, jGy = rj.gy;

  let wsum = 0;
  let sQ = 0, sQQ = 0;
  let sI = 0, sII = 0, sQI = 0;
  let sJ = 0, sJJ = 0, sQJ = 0;
  let nq = 0, ni = 0, nj = 0, dotI = 0, dotJ = 0;

  for (let y = by0; y < by1; y++) {
    const row = y * w;
    if (maskArt && y >= ay0 && y < ay1) {
      const leftEnd = ax0 < bx1 ? ax0 : bx1;
      for (let x = bx0; x < leftEnd; x++) {
        const p = row + x;
        const wt = wIJ[p];
        if (wt === 0) continue;
        const ql = qLl[p], il = iLl[p], jl = jLl[p];
        const wqL = wt * ql;
        wsum += wt;
        sQ += wqL;
        sQQ += wqL * ql;
        sI += wt * il;
        sII += wt * il * il;
        sQI += wqL * il;
        sJ += wt * jl;
        sJJ += wt * jl * jl;
        sQJ += wqL * jl;
        const gxq = qGx[p], gyq = qGy[p];
        const gxi = iGx[p], gyi = iGy[p];
        const gxj = jGx[p], gyj = jGy[p];
        nq += wt * (gxq * gxq + gyq * gyq);
        ni += wt * (gxi * gxi + gyi * gyi);
        nj += wt * (gxj * gxj + gyj * gyj);
        dotI += wt * (gxq * gxi + gyq * gyi);
        dotJ += wt * (gxq * gxj + gyq * gyj);
      }
      const rightStart = ax1 > bx0 ? ax1 : bx0;
      for (let x = rightStart; x < bx1; x++) {
        const p = row + x;
        const wt = wIJ[p];
        if (wt === 0) continue;
        const ql = qLl[p], il = iLl[p], jl = jLl[p];
        const wqL = wt * ql;
        wsum += wt;
        sQ += wqL;
        sQQ += wqL * ql;
        sI += wt * il;
        sII += wt * il * il;
        sQI += wqL * il;
        sJ += wt * jl;
        sJJ += wt * jl * jl;
        sQJ += wqL * jl;
        const gxq = qGx[p], gyq = qGy[p];
        const gxi = iGx[p], gyi = iGy[p];
        const gxj = jGx[p], gyj = jGy[p];
        nq += wt * (gxq * gxq + gyq * gyq);
        ni += wt * (gxi * gxi + gyi * gyi);
        nj += wt * (gxj * gxj + gyj * gyj);
        dotI += wt * (gxq * gxi + gyq * gyi);
        dotJ += wt * (gxq * gxj + gyq * gyj);
      }
    } else {
      let p = row + bx0;
      const pEnd = row + bx1;
      for (; p < pEnd; p++) {
        const wt = wIJ[p];
        if (wt === 0) continue;
        const ql = qLl[p], il = iLl[p], jl = jLl[p];
        const wqL = wt * ql;
        wsum += wt;
        sQ += wqL;
        sQQ += wqL * ql;
        sI += wt * il;
        sII += wt * il * il;
        sQI += wqL * il;
        sJ += wt * jl;
        sJJ += wt * jl * jl;
        sQJ += wqL * jl;
        const gxq = qGx[p], gyq = qGy[p];
        const gxi = iGx[p], gyi = iGy[p];
        const gxj = jGx[p], gyj = jGy[p];
        nq += wt * (gxq * gxq + gyq * gyq);
        ni += wt * (gxi * gxi + gyi * gyi);
        nj += wt * (gxj * gxj + gyj * gyj);
        dotI += wt * (gxq * gxi + gyq * gyi);
        dotJ += wt * (gxq * gxj + gyq * gyj);
      }
    }
  }

  let siL = 0.0;
  let sjL = 0.0;
  if (wsum >= 1e-4) {
    const invW = 1.0 / wsum;
    const mQ = sQ * invW;
    const mI = sI * invW;
    const mJ = sJ * invW;
    const vQ = sQQ - sQ * mQ;
    const vI = sII - sI * mI;
    const vJ = sJJ - sJ * mJ;

    if (vQ <= 1e-12 * sQQ || vI <= 1e-12 * sII) {
      siL = exactPairwiseNcc(qLl, iLl, wIJ, w, bx0, by0, bx1, by1, mQ, mI, maskArt, ax0, ay0, ax1, ay1);
    } else {
      const denI = Math.sqrt(vQ * vI);
      if (denI >= 1e-8) {
        const v = (sQI - sQ * mI) / denI;
        siL = v < -1 ? -1 : v > 1 ? 1 : v;
      }
    }

    if (vQ <= 1e-12 * sQQ || vJ <= 1e-12 * sJJ) {
      sjL = exactPairwiseNcc(qLl, jLl, wIJ, w, bx0, by0, bx1, by1, mQ, mJ, maskArt, ax0, ay0, ax1, ay1);
    } else {
      const denJ = Math.sqrt(vQ * vJ);
      if (denJ >= 1e-8) {
        const v = (sQJ - sQ * mJ) / denJ;
        sjL = v < -1 ? -1 : v > 1 ? 1 : v;
      }
    }
  }

  const denGI = Math.sqrt(nq * ni);
  let siG = denGI >= 1e-8 ? dotI / denGI : 0.0;
  if (siG < -1) siG = -1;
  else if (siG > 1) siG = 1;

  const denGJ = Math.sqrt(nq * nj);
  let sjG = denGJ >= 1e-8 ? dotJ / denGJ : 0.0;
  if (sjG < -1) sjG = -1;
  else if (sjG > 1) sjG = 1;

  return 0.5 * (siL + siG) - 0.5 * (sjL + sjG);
}

function loadImageFallback(url, timeoutMs) {
  return new Promise((resolve) => {
    if (typeof Image === 'undefined') {
      resolve(null);
      return;
    }
    let settled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        resolve(null);
      }
    }, timeoutMs);
    img.onload = () => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        resolve(img);
      }
    };
    img.onerror = () => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        resolve(null);
      }
    };
    img.src = url;
  });
}

/**
 * Fetch reference image & return compact cached `Uint8Array(workW * workH * 3)` directly
 * (zero per-hit Float32Array allocation; Phase 2 unpacks sequentially into `_sync.rRgb`).
 */
async function fetchRefThumbU8(cand, workW, workH, timeoutMs, cacheMax) {
  const imageBase = String(cand?.imageBase || '').replace(/\/+$/, '');
  if (!imageBase) return null;

  const cacheKey = `${imageBase}|${workW}x${workH}`;
  if (refThumbCache.has(cacheKey)) {
    const cached = refThumbCache.get(cacheKey);
    refThumbCache.delete(cacheKey);
    refThumbCache.set(cacheKey, cached);
    return cached;
  }

  const url = DIRECT_IMAGE_EXT_RE.test(imageBase) ? imageBase : `${imageBase}/low.webp`;
  let srcRgba = null;

  if (typeof fetch === 'function') {
    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
    try {
      const resp = await fetch(url, {
        mode: 'cors',
        credentials: 'omit',
        signal: controller ? controller.signal : undefined,
      });
      if (resp && resp.ok) {
        const blob = await resp.blob();
        if (typeof createImageBitmap === 'function') {
          const bmp = await createImageBitmap(blob);
          try {
            srcRgba = sourceToRgba(bmp);
          } finally {
            if (typeof bmp.close === 'function') bmp.close();
          }
        } else if (typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
          const objUrl = URL.createObjectURL(blob);
          try {
            const img = await loadImageFallback(objUrl, timeoutMs);
            if (img) srcRgba = sourceToRgba(img);
          } finally {
            URL.revokeObjectURL(objUrl);
          }
        }
      }
    } catch {
      srcRgba = null;
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  } else {
    const img = await loadImageFallback(url, timeoutMs);
    if (img) srcRgba = sourceToRgba(img);
  }

  if (!srcRgba) return null;
  const dstLen = workW * workH * 3;
  const rgbSrc = rgbaToRgbF32PremultBlack(srcRgba.data, srcRgba.width, srcRgba.height);
  const rgbSmall = resampleRgbF32Into(
    rgbSrc, srcRgba.width, srcRgba.height, workW, workH, ensureSyncF32('thumbF32', dstLen)
  );

  // Store compact uint8 in bounded LRU (~62 KB per card)
  const thumbU8 = new Uint8Array(dstLen);
  for (let i = 0; i < dstLen; i++) {
    const v = Math.round(rgbSmall[i]);
    thumbU8[i] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  refThumbCache.set(cacheKey, thumbU8);
  while (refThumbCache.size > Math.max(1, cacheMax)) {
    const oldest = refThumbCache.keys().next().value;
    refThumbCache.delete(oldest);
  }
  return thumbU8;
}

function decodeRefCanvasInto(cand, refCanvases, workW, workH, outRgb) {
  const cid = String(cand?.id || '');
  const ibase = String(cand?.imageBase || '');
  const src = refCanvases instanceof Map
    ? (refCanvases.get(cid) ?? (ibase ? refCanvases.get(ibase) : null))
    : (refCanvases[cid] ?? (ibase ? refCanvases[ibase] : null));
  if (!src) return null;
  const rgba = sourceToRgba(src);
  if (!rgba) return null;
  const rgbSrc = rgbaToRgbF32PremultBlack(rgba.data, rgba.width, rgba.height);
  return resampleRgbF32Into(rgbSrc, rgba.width, rgba.height, workW, workH, outRgb);
}

async function loadRefViaLoaderInto(cand, refLoader, workW, workH, outRgb) {
  try {
    const src = await refLoader(cand);
    if (!src) return null;
    const rgba = sourceToRgba(src);
    if (!rgba) return null;
    const rgbSrc = rgbaToRgbF32PremultBlack(rgba.data, rgba.width, rgba.height);
    return resampleRgbF32Into(rgbSrc, rgba.width, rgba.height, workW, workH, outRgb);
  } catch {
    return null;
  }
}

function unpackU8ToF32(srcU8, dstF32, len) {
  const len4 = len & ~3;
  let i = 0;
  for (; i < len4; i += 4) {
    dstF32[i] = srcU8[i];
    dstF32[i + 1] = srcU8[i + 1];
    dstF32[i + 2] = srcU8[i + 2];
    dstF32[i + 3] = srcU8[i + 3];
  }
  for (; i < len; i++) {
    dstF32[i] = srcU8[i];
  }
  return dstF32;
}

function neutralEntry(id, validMass) {
  return {
    id,
    score: 0.5,
    artScore: 0.5,
    bandScore: 0.5,
    footerScore: 0.5,
    validMass: round6(validMass),
    alignmentShift: [0, 0],
    ok: false,
  };
}

/**
 * Verify Top-K candidate cards against a canonical query card canvas.
 *
 * When `sameArtworkMode` is enabled (via `options.config.sameArtworkMode`,
 * `options.config.same_artwork_mode`, or `options.sameArtworkMode`), defaults to
 * 160x224 resolution, automatically prefers `queryCanvas._ocrCanvas` when attached,
 * masks holo-dominated `artBox` pairs when differing fraction >= `artKeep` (0.25),
 * reweights `absScore` to print-disambiguating regions, and uses worst-opponent
 * min-margin pairwise aggregation.
 *
 * @param {HTMLCanvasElement|OffscreenCanvas|ImageBitmap|HTMLImageElement|ImageData} queryCanvas
 * @param {Array<{ id: string, imageBase?: string }>} candidates
 * @param {{
 *   refCanvases?: Map<string, any>|Record<string, any>,
 *   refLoader?: (cand: object) => Promise<any>|any,
 *   rawQueryCanvas?: HTMLCanvasElement|OffscreenCanvas|ImageBitmap|HTMLImageElement|ImageData,
 *   rawQuery?: HTMLCanvasElement|OffscreenCanvas|ImageBitmap|HTMLImageElement|ImageData,
 *   sameArtworkMode?: boolean,
 *   same_artwork_mode?: boolean,
 *   artKeep?: number,
 *   art_keep?: number,
 *   config?: object,
 * }} [options={}]
 * @returns {Promise<Array<{
 *   id: string,
 *   score: number,
 *   artScore: number,
 *   bandScore: number,
 *   footerScore: number,
 *   validMass: number,
 *   alignmentShift: [number, number],
 *   ok: boolean
 * }>>}
 */
export async function verifyCandidates(queryCanvas, candidates, options = {}) {
  if (!Array.isArray(candidates) || candidates.length === 0) return [];

  const cfgOverride = options?.config ? { ...options.config } : {};
  const optSameArt = options?.sameArtworkMode ?? options?.same_artwork_mode;
  if (optSameArt !== undefined && optSameArt !== null && !('sameArtworkMode' in cfgOverride) && !('same_artwork_mode' in cfgOverride)) {
    cfgOverride.sameArtworkMode = Boolean(optSameArt);
  }
  const optArtKeep = options?.artKeep ?? options?.art_keep;
  if (optArtKeep !== undefined && optArtKeep !== null && !('artKeep' in cfgOverride) && !('art_keep' in cfgOverride)) {
    cfgOverride.artKeep = Number(optArtKeep);
  }

  const cfg = resolveConfig(cfgOverride);
  const workW = Math.max(16, Math.round(cfg.workWidth));
  const workH = Math.max(16, Math.round(cfg.workHeight));
  const n = workW * workH;
  const rgbLen = n * 3;
  const maxPrints = Math.max(1, Math.round(cfg.maxPrints));
  const sigmaD = Number(cfg.sigmaD);
  const tau = Number(cfg.tau);
  const minMass = Number(cfg.minMass);
  const border = Number(cfg.border);
  const glareThr = Number(cfg.glare);
  const maxShift = Math.max(0, Math.round(cfg.maxShift));
  const timeoutMs = Math.max(200, Math.round(cfg.fetchTimeoutMs));
  const cacheMax = Math.max(1, Math.round(cfg.cacheMaxEntries));
  const sameArt = Boolean(cfg.sameArtworkMode);
  const artKeepThr = Number(cfg.artKeep);

  const interiorBox = [border, border, 1.0 - border, 1.0 - border];
  let qRgba = null;
  if (sameArt && queryCanvas && queryCanvas._ocrCanvas) {
    const candRgba = sourceToRgba(queryCanvas._ocrCanvas);
    if (candRgba && candRgba.width >= 8 && candRgba.height >= 8) {
      qRgba = candRgba;
    }
  }
  if (!qRgba) {
    qRgba = sourceToRgba(queryCanvas);
  }
  if (!qRgba || qRgba.width < 8 || qRgba.height < 8) {
    return candidates.map((c) => neutralEntry(String(c?.id || ''), 0.0));
  }

  // Hoist all box integer coordinates once per verifyCandidates call
  const [ix0, iy0, ix1, iy1] = boxCoords(interiorBox, workW, workH);
  const [ax0, ay0, ax1, ay1] = boxCoords(cfg.artBox, workW, workH);
  const [hx0, hy0, hx1, hy1] = boxCoords(cfg.headerBox, workW, workH);
  const [mx0, my0, mx1, my1] = boxCoords(cfg.midBandBox, workW, workH);
  const [mrx0, mry0, mrx1, mry1] = boxCoords(cfg.midRightBox, workW, workH);
  const [sx0, sy0, sx1, sy1] = boxCoords(cfg.setSymbolBox, workW, workH);
  const [fx0, fy0, fx1, fy1] = boxCoords(cfg.footerBox, workW, workH);
  const [flx0, fly0, flx1, fly1] = boxCoords(cfg.footerLeftBox, workW, workH);
  const [frx0, fry0, frx1, fry1] = boxCoords(cfg.footerRightBox, workW, workH);

  const ws = acquireWorkspace(n);
  try {
    // --- Phase 1 (synchronous): Query preprocessing into checked-out workspace `ws` ---
    const qRgbSrc = rgbaToRgbF32PremultBlack(qRgba.data, qRgba.width, qRgba.height);
    const qRgb = resampleRgbF32Into(
      qRgbSrc, qRgba.width, qRgba.height, workW, workH, ensureSyncF32('qRgb', rgbLen)
    );
    const qf = computeFeaturesInto(qRgb, workW, workH, ws.qf);
    const wq = ws.wq;
    const hasGlare = glareDistanceWeightsInto(qf.luma, workW, workH, glareThr, sigmaD, wq);

    const rawIn = options?.rawQueryCanvas ?? options?.rawQuery ?? options?.raw_query_pil ?? queryCanvas?._rawCanvas ?? null;
    let qRawRgb = qRgb;
    if (rawIn) {
      const rawRgba = sourceToRgba(rawIn);
      if (rawRgba && rawRgba.width >= 8 && rawRgba.height >= 8) {
        const rawSrc = rgbaToRgbF32PremultBlack(rawRgba.data, rawRgba.width, rawRgba.height);
        qRawRgb = resampleRgbF32Into(
          rawSrc, rawRgba.width, rawRgba.height, workW, workH, ensureSyncF32('qRawRgb', rgbLen)
        );
      }
    }
    const qChromaSig = computeMetallicChromaSig(qRawRgb, workW, workH, wq);

    let intSum = 0;
    const intArea = Math.max(1, (ix1 - ix0) * (iy1 - iy0));
    if (hasGlare) {
      for (let y = iy0; y < iy1; y++) {
        const row = y * workW;
        for (let x = ix0; x < ix1; x++) {
          intSum += wq[row + x];
        }
      }
    } else {
      intSum = intArea;
    }
    const validMass = intSum / intArea;

    if (validMass < minMass) {
      return candidates.map((c) => neutralEntry(String(c?.id || ''), validMass));
    }

    let wqNonArt = null;
    let nonArtIntArea = 1;
    let qBodG = 1e-4;
    if (sameArt) {
      wqNonArt = ws.wqNonArt;
      for (let i = 0; i < n; i++) wqNonArt[i] = wq[i];
      for (let y = ay0; y < ay1; y++) {
        const row = y * workW;
        for (let x = ax0; x < ax1; x++) {
          wqNonArt[row + x] = 0.0;
        }
      }
      let cnt = 0;
      let naWsum = 0;
      let naGsum = 0;
      const qGm = qf.gmag;
      for (let y = iy0; y < iy1; y++) {
        const row = y * workW;
        const inArtY = y >= ay0 && y < ay1;
        for (let x = ix0; x < ix1; x++) {
          if (!(inArtY && x >= ax0 && x < ax1)) {
            cnt++;
            const idx = row + x;
            const wt = wqNonArt[idx];
            naWsum += wt;
            naGsum += wt * qGm[idx];
          }
        }
      }
      nonArtIntArea = Math.max(1, cnt);
      qBodG = Math.max(1e-4, naGsum / Math.max(1e-4, naWsum));
    }

    // --- Async Reference Load Phase (only `ws.qf`, `ws.wq`, `ws.wqNonArt` persist across await) ---
    const activeCount = Math.min(candidates.length, maxPrints);
    const refCanvases = options?.refCanvases || null;
    const refLoader = !refCanvases && typeof options?.refLoader === 'function' ? options.refLoader : null;

    let fetchedRefs = null;
    if (refLoader) {
      const slots = ensureWorkspaceRefSlots(ws, activeCount, rgbLen);
      const promises = new Array(activeCount);
      for (let i = 0; i < activeCount; i++) {
        promises[i] = loadRefViaLoaderInto(candidates[i], refLoader, workW, workH, slots[i]);
      }
      fetchedRefs = await Promise.all(promises);
    } else if (!refCanvases) {
      const promises = new Array(activeCount);
      for (let i = 0; i < activeCount; i++) {
        promises[i] = fetchRefThumbU8(candidates[i], workW, workH, timeoutMs, cacheMax);
      }
      fetchedRefs = await Promise.all(promises);
    }

    // --- Phase 2 (100% synchronous): Candidate scoring + pairwise refinement ---
    const rf = ensureSyncRf(n);
    const rRgbScratch = ensureSyncF32('rRgb', rgbLen);
    const alignedSlots = ensureSyncAlignedSlots(activeCount, n);
    let qCache = null;

    const absScores = new Array(candidates.length);
    const refChromaSigs = new Array(candidates.length);
    const refSymRatios = new Array(candidates.length);
    const qSymRatios = new Array(candidates.length);
    const results = new Array(candidates.length);
    const validIdxs = [];
    const symArea = Math.max(1, (sy1 - sy0) * (sx1 - sx0));

    for (let i = 0; i < candidates.length; i++) {
      const cand = candidates[i];
      const cid = String(cand?.id || '');
      let rRgb = null;
      if (i < activeCount) {
        if (refCanvases) {
          rRgb = decodeRefCanvasInto(cand, refCanvases, workW, workH, rRgbScratch);
        } else if (refLoader) {
          rRgb = fetchedRefs[i];
        } else {
          const thumbU8 = fetchedRefs[i];
          if (thumbU8) {
            rRgb = unpackU8ToF32(thumbU8, rRgbScratch, rgbLen);
          }
        }
      }

      if (!rRgb) {
        absScores[i] = 0.5;
        refChromaSigs[i] = null;
        refSymRatios[i] = null;
        qSymRatios[i] = null;
        results[i] = neutralEntry(cid, validMass);
        continue;
      }

      if (!qCache) {
        qCache = prepareQueryShiftCache(qf, wq, hasGlare, workW, workH);
      }

      computeFeaturesInto(rRgb, workW, workH, rf);
      const [dx, dy] = findBestShift(qf, rf, wq, hasGlare, qCache, workW, workH, ix0, iy0, ix1, iy1, maxShift);
      standardizeAndShiftRefInto(rf, workW, workH, ix0, iy0, ix1, iy1, dx, dy, alignedSlots[i]);
      refChromaSigs[i] = computeMetallicChromaSig(rRgb, workW, workH, null);

      if (sameArt) {
        const rGm = rf.gmag;
        let rBodSum = 0;
        for (let y = iy0; y < iy1; y++) {
          const row = y * workW;
          const inArtY = y >= ay0 && y < ay1;
          for (let x = ix0; x < ix1; x++) {
            if (!(inArtY && x >= ax0 && x < ax1)) {
              rBodSum += rGm[row + x];
            }
          }
        }
        const rBodG = Math.max(1e-4, rBodSum / nonArtIntArea);
        let rSymSum = 0;
        for (let y = sy0; y < sy1; y++) {
          const row = y * workW;
          for (let x = sx0; x < sx1; x++) {
            rSymSum += rGm[row + x];
          }
        }
        const rSymR = (rSymSum / symArea) / rBodG;

        const qx0S = Math.max(0, Math.min(workW - 1, sx0 + dx));
        const qy0S = Math.max(0, Math.min(workH - 1, sy0 + dy));
        const qx1S = Math.max(qx0S + 1, Math.min(workW, sx1 + dx));
        const qy1S = Math.max(qy0S + 1, Math.min(workH, sy1 + dy));
        let qws = 0;
        let qgs = 0;
        const qGm = qf.gmag;
        for (let y = qy0S; y < qy1S; y++) {
          const row = y * workW;
          for (let x = qx0S; x < qx1S; x++) {
            const idx = row + x;
            const wt = wq[idx];
            qws += wt;
            qgs += wt * qGm[idx];
          }
        }
        refSymRatios[i] = rSymR;
        qSymRatios[i] = qws >= 10.0 ? (qgs / qws) / qBodG : null;
      } else {
        refSymRatios[i] = null;
        qSymRatios[i] = null;
      }

      const artS = scoreZoneCauchyChroma(qf, rf, wq, workW, workH, ax0, ay0, ax1, ay1, dx, dy, tau, minMass);

      let hdrS = -1.0;
      let midS = -1.0;
      let midRS = -1.0;
      let ftrFull = -1.0;
      let ftrL = -1.0;
      let ftrR = -1.0;
      for (let m = 0; m < MICRO_COUNT; m++) {
        const mdx = dx + MICRO_DX[m];
        const mdy = dy + MICRO_DY[m];
        const vh = scoreZoneBandFast(qf, rf, wq, workW, workH, hx0, hy0, hx1, hy1, mdx, mdy, minMass);
        if (vh > hdrS) hdrS = vh;
        const vm = scoreZoneBandFast(qf, rf, wq, workW, workH, mx0, my0, mx1, my1, mdx, mdy, minMass);
        if (vm > midS) midS = vm;
        const vmr = scoreZoneBandFast(qf, rf, wq, workW, workH, mrx0, mry0, mrx1, mry1, mdx, mdy, minMass);
        if (vmr > midRS) midRS = vmr;
        const vf = scoreZoneBandFast(qf, rf, wq, workW, workH, fx0, fy0, fx1, fy1, mdx, mdy, minMass);
        if (vf > ftrFull) ftrFull = vf;
        const vfl = scoreZoneBandFast(qf, rf, wq, workW, workH, flx0, fly0, flx1, fly1, mdx, mdy, minMass);
        if (vfl > ftrL) ftrL = vfl;
        const vfr = scoreZoneBandFast(qf, rf, wq, workW, workH, frx0, fry0, frx1, fry1, mdx, mdy, minMass);
        if (vfr > ftrR) ftrR = vfr;
      }
      const bandS = 0.35 * hdrS + 0.35 * midS + 0.30 * midRS;
      const ftrS = 0.40 * ftrFull + 0.30 * ftrL + 0.30 * ftrR;

      let absScore;
      if (sameArt) {
        absScore = scoreZoneCauchyChroma(
          qf, rf, wqNonArt, workW, workH, ix0, iy0, ix1, iy1, dx, dy, tau, minMass, nonArtIntArea
        );
      } else {
        const intS = scoreZoneCauchyChroma(qf, rf, wq, workW, workH, ix0, iy0, ix1, iy1, dx, dy, tau, minMass);
        absScore = 0.36 * artS + 0.24 * intS + 0.20 * bandS + 0.20 * ftrS;
      }
      absScores[i] = absScore;
      validIdxs.push(i);
      results[i] = {
        id: cid,
        score: absScore,
        artScore: artS,
        bandScore: bandS,
        footerScore: ftrS,
        validMass,
        alignmentShift: [dx, dy],
        ok: true,
      };
    }

    // CardCorpus pairwise soft-Cauchy discriminative refinement
    if (validIdxs.length >= 2) {
      const qn = standardizeQueryInto(qf, wq, workW, workH, ix0, iy0, ix1, iy1, ensureSyncQn(n));
      const [bx0, by0, bx1, by1] = boxCoords([0.04, 0.03, 0.96, 0.96], workW, workH);
      const totalArea = Math.max(1, (by1 - by0) * (bx1 - bx0));

      const advSum = ensureSyncF64('advSum', results.length);
      const advMin = ensureSyncF64('advMin', results.length);
      const advCnt = ensureSyncF64('advCnt', results.length);
      for (let i = 0; i < results.length; i++) {
        advSum[i] = 0;
        advMin[i] = Infinity;
        advCnt[i] = 0;
      }

      const tauS = Math.max(tau * 3.0, 1e-4);
      const tauS2 = tauS * tauS;
      const invT2 = 1.0 / Math.max(tauS2, 1e-6);
      const wIJ = ensureSyncF32('wIJ', n);

      for (let ap = 0; ap < validIdxs.length; ap++) {
        const i = validIdxs[ap];
        const ri = alignedSlots[i];
        const iLl = ri.lLoc, iGx = ri.gx, iGy = ri.gy, iGm = ri.gmag;

        for (let bp = ap + 1; bp < validIdxs.length; bp++) {
          const j = validIdxs[bp];
          const rj = alignedSlots[j];
          const jLl = rj.lLoc, jGx = rj.gx, jGy = rj.gy, jGm = rj.gmag;

          let wSumArt = 0;
          let wSumNonArt = 0;
          let nArtValid = 0;
          let nArtDiff = 0;
          for (let y = by0; y < by1; y++) {
            const inArtY = sameArt && y >= ay0 && y < ay1;
            const row = y * workW;
            for (let x = bx0; x < bx1; x++) {
              const p = row + x;
              const bw = wq[p];
              if (bw === 0) {
                wIJ[p] = 0;
                continue;
              }
              const dl = iLl[p] - jLl[p];
              const dgx = iGx[p] - jGx[p];
              const dgy = iGy[p] - jGy[p];
              const dm = iGm[p] - jGm[p];
              const d2 = 0.45 * dl * dl + 0.35 * (dgx * dgx + dgy * dgy) + 0.20 * dm * dm;
              const softM = d2 / (d2 + tauS2);
              const wt = bw * softM * softM;
              wIJ[p] = wt;
              if (inArtY && x >= ax0 && x < ax1) {
                nArtValid++;
                if (softM > 0.5) nArtDiff++;
                wSumArt += wt;
              } else {
                wSumNonArt += wt;
              }
            }
          }

          // CardCorpus holo-art masking: exclude artBox when foil/art diffs dominate
          const maskArt = sameArt && nArtValid > 0 && (nArtDiff / nArtValid) >= artKeepThr;
          const wSumIJ = maskArt ? wSumNonArt : (wSumNonArt + wSumArt);

          let hasSig = (wSumIJ / totalArea) >= minMass;
          let margin = 0.0;
          if (hasSig) {
            let bestTop = -1.0;
            let cSi = 0.5;
            let cSj = 0.5;
            for (let m = 0; m < MICRO_COUNT; m++) {
              const [si, sj] = cauchyResidualSimPair(
                qn, ri, rj, wIJ, workW, workH, bx0, by0, bx1, by1,
                MICRO_DX[m], MICRO_DY[m], invT2, maskArt, ax0, ay0, ax1, ay1
              );
              const top = si >= sj ? si : sj;
              if (top > bestTop) {
                bestTop = top;
                cSi = si;
                cSj = sj;
              }
            }
            const mCauchy = (cSi - cSj) * 2.0;
            const mNcc = pairwiseNccMargin(
              qn, ri, rj, wIJ, workW, bx0, by0, bx1, by1, maskArt, ax0, ay0, ax1, ay1
            );
            margin = 0.55 * mCauchy + 0.45 * mNcc;
          }

          // WOTC/vintage set-symbol presence/absence contrast (sameArtworkMode)
          if (sameArt) {
            const isr = refSymRatios[i];
            const jsr = refSymRatios[j];
            const qsrI = qSymRatios[i];
            const qsrJ = qSymRatios[j];
            if (isr !== null && jsr !== null && qsrI !== null && qsrJ !== null && Math.abs(isr - jsr) >= 0.35) {
              const diffSr = isr - jsr;
              const ramp = Math.min(1.0, (Math.abs(diffSr) - 0.35) / 0.40 + 0.35);
              let projS = (2.0 * (0.5 * (qsrI + qsrJ) - 0.5 * (isr + jsr))) / diffSr;
              if (projS < -1.0) projS = -1.0;
              else if (projS > 1.0) projS = 1.0;
              margin += 0.45 * ramp * projS;
              hasSig = true;
            }
          }

          // Pre-WB Gold-vs-Silver CIE Lab metallic chromaticity comparison
          // Strictly gated on BOTH interior & outer-border reference chromaticity shift
          const ci = refChromaSigs[i];
          const cj = refChromaSigs[j];
          if (qChromaSig.ok && ci && cj && ci.ok && cj.ok) {
            const refDb = Math.abs(ci.b - cj.b);
            const refDbb = Math.abs(ci.bb - cj.bb);
            const refDg = Math.abs(ci.goldF - cj.goldF);
            const minGf = ci.goldF <= cj.goldF ? ci.goldF : cj.goldF;
            if (refDb >= 16.0 && refDbb >= 14.0 && refDg >= 0.22 && minGf <= 0.16) {
              const cg = Math.min(
                1.0,
                Math.min((refDb - 14.0) / 14.0, (refDbb - 12.0) / 14.0, (refDg - 0.18) / 0.22)
              );
              const daG = ci.a - cj.a;
              const dbG = ci.b - cj.b;
              const dn2G = daG * daG + dbG * dbG;
              let pg = 0.0;
              if (dn2G > 16.0) {
                pg = (2.0 * ((qChromaSig.a - 0.5 * (ci.a + cj.a)) * daG + (qChromaSig.b - 0.5 * (ci.b + cj.b)) * dbG)) / dn2G;
                if (pg < -1.2) pg = -1.2;
                else if (pg > 1.2) pg = 1.2;
              }
              const daB = ci.ba - cj.ba;
              const dbB = ci.bb - cj.bb;
              const dn2B = daB * daB + dbB * dbB;
              let pb = 0.0;
              if (dn2B > 16.0) {
                pb = (2.0 * ((qChromaSig.ba - 0.5 * (ci.ba + cj.ba)) * daB + (qChromaSig.bb - 0.5 * (ci.bb + cj.bb)) * dbB)) / dn2B;
                if (pb < -1.2) pb = -1.2;
                else if (pb > 1.2) pb = 1.2;
              }
              let pgf = (2.0 * (qChromaSig.goldF - 0.5 * (ci.goldF + cj.goldF))) / (ci.goldF - cj.goldF);
              if (pgf < -1.2) pgf = -1.2;
              else if (pgf > 1.2) pgf = 1.2;

              const mCh = 0.40 * pg + 0.35 * pb + 0.25 * pgf;
              margin += 0.55 * cg * mCh;
              hasSig = true;
            }
          }

          if (!hasSig) continue;

          advSum[i] += margin;
          advSum[j] -= margin;
          if (margin < advMin[i]) advMin[i] = margin;
          if (-margin < advMin[j]) advMin[j] = -margin;
          advCnt[i] += 1.0;
          advCnt[j] += 1.0;
        }
      }

      const pairWeight = sameArt ? 0.26 : 0.28;
      const absWeight = 1.0 - pairWeight;
      for (let k = 0; k < validIdxs.length; k++) {
        const i = validIdxs[k];
        if (advCnt[i] > 0) {
          const aggAdv = sameArt ? advMin[i] : (advSum[i] / advCnt[i]);
          const diffScore = 0.5 + 0.5 * Math.tanh(aggAdv * 2.5);
          const combined = absWeight * absScores[i] + pairWeight * diffScore;
          results[i].score = combined < 0 ? 0 : combined > 1 ? 1 : combined;
        }
      }
    }

    for (let i = 0; i < results.length; i++) {
      const r = results[i];
      r.score = round6(r.score);
      r.artScore = round6(r.artScore);
      r.bandScore = round6(r.bandScore);
      r.footerScore = round6(r.footerScore);
      r.validMass = round6(r.validMass);
    }
    return results;
  } finally {
    releaseWorkspace(ws);
  }
}
