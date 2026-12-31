/**
 * Browser-side zero-weight deterministic Pokémon card foil / holo / reverse-holo / metallic classifier.
 *
 * Pure zero-build ES6 module and 100% dual-parity mirror of `ml/foil_detector.py`:
 *   - classifyFoil(rawImageData, referenceImageData = null)
 *   - scoreFinishCompatibility(foilResult, finishMask)
 *   - Constants: FRAME_W, FRAME_H, WORK_W, WORK_H,
 *                FINISH_NORMAL, FINISH_HOLOFOIL, FINISH_REVERSE_HOLOFOIL,
 *                FINISH_FIRST_EDITION, FINISH_PROMO, FINISH_FULL_ART_OR_ULTRA
 *
 * Zero dependencies, zero model weights, zero network calls, zero disk writes,
 * zero per-call TypedArray/canvas allocations, and `< 0.2 ms` per card.
 * Every Canvas `getContext('2d')` call uses `{ willReadFrequently: true }`.
 */

export const FRAME_W = 600;
export const FRAME_H = 825;

export const WORK_W = 64;
export const WORK_H = 88;

// V5 Card finish bitmask flags (1 byte per card in docs/data/card-finishes.bin.gz)
export const FINISH_NORMAL = 1;
export const FINISH_HOLOFOIL = 2;
export const FINISH_REVERSE_HOLOFOIL = 4;
export const FINISH_FIRST_EDITION = 8;
export const FINISH_PROMO = 16;
export const FINISH_FULL_ART_OR_ULTRA = 32;

// Hoisted canonical grid geometry & box constants
const WORK_N = WORK_W * WORK_H;   // 5632
const WORK_W2 = WORK_W * 2;       // 128
const INTERIOR_N = 82 * 58;       // 4756 (y=[3..85), x=[3..61))
const ART_N = 30 * 52;            // 1560 (y=[13..43), x=[6..58))
const BORDER_N = 792;             // outer ring pixel count
const CORE_N = 70 * 50;           // 3500 (y=[9..79), x=[7..57))

// Hoisted CIE L*a*b* (D65) & gradient/high-pass constants
const FLAB_N = 4096;
const FLAB_MAX = 1.05;
const FLAB_SCALE = FLAB_N / FLAB_MAX;
const FLAB_EPS = 0.008856451679035631; // (6/29)^3
const FLAB_KAPPA = 7.787037037037037;  // (29/6)^2 / 3
const FLAB_OFF = 16.0 / 116.0;
const LAB_L_SCALE = 116.0;
const LAB_L_OFF = 16.0;
const LAB_A_SCALE = 500.0;
const LAB_B_SCALE = 200.0;
const GRAD_HALF = 0.5;
const HP_QUARTER = 0.25;
const LOG_12 = Math.log(12.0);

// Hoisted HSV saturation / glare bitmask flags (packed into 1 byte/pixel)
const FLAG_GLARE = 1;
const FLAG_CHROM = 2;
const FLAG_GOLD_SAT = 4;
const FLAG_SILV_SAT = 8;
const FLAG_GOLD_MASK = FLAG_GLARE | FLAG_GOLD_SAT;
const FLAG_SILV_MASK = FLAG_GLARE | FLAG_SILV_SAT;

// Hoisted physics / BRDF threshold constants
const SPOT_ART_T = 4.0;
const SPOT_ART_HI_T = 7.0;
const SPOT_BODY_T = 3.5;
const SPOT_BORD_T = 3.5;
const ART_SPK_L_MIN = 40.0;
const ART_SPK_HI_L_MIN = 48.0;
const ART_CGLINT_T = 4.0;
const ART_CGLINT_L_MIN = 42.0;
const BODY_DARK_L_MIN = 34.0;
const GOLD_B_MIN = 22.0;
const GOLD_L_MIN = 26.0;
const GOLD_L_MAX = 95.0;
const GOLD_BRIGHT_L = 68.0;
const GOLD_BRONZE_L_MAX = 54.0;
const SILV_B_MAX = 7.0;
const SILV_CHROMA_SQ_MAX = 196.0;
const SILV_L_MIN = 22.0;
const SILV_L_MAX = 93.0;
const SILV_BRIGHT_L = 65.0;
const SILV_DARK_L = 46.0;

// Precomputed IEEE-754 float64 sRGB -> D65 XYZ/whitepoint -> FLAB index LUTs
// matching ml/foil_detector.py bit-for-bit
const SRGB_LUT = new Float64Array(256);
const XR_S = new Float64Array(256);
const XG_S = new Float64Array(256);
const XB_S = new Float64Array(256);
const YR_S = new Float64Array(256);
const YG_S = new Float64Array(256);
const YB_S = new Float64Array(256);
const ZR_S = new Float64Array(256);
const ZG_S = new Float64Array(256);
const ZB_S = new Float64Array(256);

for (let i = 0; i < 256; i++) {
  const c = i / 255.0;
  const lin = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  SRGB_LUT[i] = lin;
  XR_S[i] = (0.43395303 * lin) * FLAB_SCALE;
  XG_S[i] = (0.37621908 * lin) * FLAB_SCALE;
  XB_S[i] = (0.18982789 * lin) * FLAB_SCALE;
  YR_S[i] = (0.21267290 * lin) * FLAB_SCALE;
  YG_S[i] = (0.71515220 * lin) * FLAB_SCALE;
  YB_S[i] = (0.07217500 * lin) * FLAB_SCALE;
  ZR_S[i] = (0.01775658 * lin) * FLAB_SCALE;
  ZG_S[i] = (0.10946796 * lin) * FLAB_SCALE;
  ZB_S[i] = (0.87277546 * lin) * FLAB_SCALE;
}

const FLAB_LUT = new Float64Array(FLAB_N + 1);
for (let i = 0; i <= FLAB_N; i++) {
  const t = i / FLAB_SCALE;
  FLAB_LUT[i] = t > FLAB_EPS ? Math.cbrt(t) : FLAB_KAPPA * t + FLAB_OFF;
}

// Precomputed branchless RGB(max, min) -> glare/saturation flag LUT:
// index = (mx << 8) | mn (exact integer equivalence for all 65,536 (mx, mn) pairs)
const HSV_FLAG_LUT = new Uint8Array(65536);
for (let mx = 0; mx < 256; mx++) {
  const rowBase = mx << 8;
  const mx14 = mx * 14;
  const mx17 = mx * 17;
  const mx22 = mx * 22;
  const highV = mx >= 238;
  const chromV = mx >= 56;
  for (let mn = 0; mn <= mx; mn++) {
    const df100 = (mx - mn) * 100;
    let fl = 0;
    if ((highV && df100 < mx14) || mn > 242) fl |= FLAG_GLARE;
    if (chromV && df100 > mx22) fl |= FLAG_CHROM;
    if (df100 >= mx22) fl |= FLAG_GOLD_SAT;
    if (df100 <= mx17) fl |= FLAG_SILV_SAT;
    HSV_FLAG_LUT[rowBase | mn] = fl;
  }
}

// Precomputed Gold HSV hue-sector bounds (28 deg .. 53 deg) without per-pixel multiplies:
// 60*dg < 28*dr <=> dg < GOLD_MIN_DG[dr],  60*dg > 53*dr <=> dg > GOLD_MAX_DG[dr]
const GOLD_MIN_DG = new Uint8Array(256);
const GOLD_MAX_DG = new Uint8Array(256);
for (let dr = 0; dr < 256; dr++) {
  GOLD_MIN_DG[dr] = ((28 * dr + 59) / 60) | 0;
  GOLD_MAX_DG[dr] = ((53 * dr) / 60) | 0;
}

// Persistent reusable scratch TypedArrays (zero per-call allocations / zero GC churn)
const SCRATCH_R8 = new Uint8Array(WORK_N);
const SCRATCH_G8 = new Uint8Array(WORK_N);
const SCRATCH_B8 = new Uint8Array(WORK_N);
const SCRATCH_L = new Float64Array(WORK_N);
const SCRATCH_A = new Float64Array(WORK_N);
const SCRATCH_B = new Float64Array(WORK_N);
const SCRATCH_FLAGS = new Uint8Array(WORK_N);
const SCRATCH_LAP = new Float64Array(INTERIOR_N);
const SCRATCH_HIST_L = new Int32Array(100);
const SCRATCH_HIST_HUE = new Int32Array(12);

// Persistent reusable input buffer descriptors & monomorphic feature structs
const _srcBuf = { data: null, width: 0, height: 0, stride: 0 };
const _refBuf = { data: null, width: 0, height: 0, stride: 0 };

function createFeatureStruct() {
  return {
    hasGlare: 0,
    glareInSum: 0,
    glareFrac: 0.0,
    sharpness: 0.0,
    artChromaStd: 0.0,
    artLSpan: 0.0,
    artSparkle: 0.0,
    artSparkleHi: 0.0,
    artChromaGlint: 0.0,
    artChromaHP: 0.0,
    artRainbow: 0.0,
    bodyChromaStd: 0.0,
    bodyLSpan: 0.0,
    bodySparkle: 0.0,
    bodyGradL: 0.0,
    bodyChromaHP: 0.0,
    bodyRainbow: 0.0,
    borderSpec: 16.0,
    borderSparkle: 0.0,
  };
}

const _featMain = createFeatureStruct();
const _featRef = createFeatureStruct();
const _goldOut = { goldMetallic: 0.0, goldWarmExcess: 0.0 };
const _silvOut = { silverMetallic: 0.0, silverSheen: 0.0 };

// Persistent reusable readback canvas (acquired once with willReadFrequently: true)
let _readbackCanvas = null;
let _readbackCtx = null;

function getReadbackCtx(w, h) {
  if (!_readbackCanvas) {
    if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
      _readbackCanvas = document.createElement('canvas');
    } else if (typeof OffscreenCanvas !== 'undefined') {
      _readbackCanvas = new OffscreenCanvas(w, h);
    } else {
      return null;
    }
    _readbackCanvas.width = w;
    _readbackCanvas.height = h;
    _readbackCtx = _readbackCanvas.getContext('2d', { willReadFrequently: true });
    if (!_readbackCtx) {
      _readbackCanvas = null;
      return null;
    }
  } else if (_readbackCanvas.width !== w || _readbackCanvas.height !== h) {
    _readbackCanvas.width = w;
    _readbackCanvas.height = h;
  } else {
    _readbackCtx.clearRect(0, 0, w, h);
  }
  return _readbackCtx;
}

const sampleGridCache = new Map();

function clamp01(x) {
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  return x;
}

function smoothstep(x, lo, hi) {
  if (hi <= lo) return x >= hi ? 1.0 : 0.0;
  const t = clamp01((x - lo) / (hi - lo));
  return t * t * (3.0 - 2.0 * t);
}

function round2(x) {
  const r = Math.round(x * 1e2) / 1e2;
  return r === 0 ? 0.0 : r;
}

function round4(x) {
  const r = Math.round(x * 1e4) / 1e4;
  return r === 0 ? 0.0 : r;
}

function round5(x) {
  const r = Math.round(x * 1e5) / 1e5;
  return r === 0 ? 0.0 : r;
}

function round6(x) {
  const r = Math.round(x * 1e6) / 1e6;
  return r === 0 ? 0.0 : r;
}

function neutralResult(usedRef = false) {
  return {
    isHoloLikelihood: 0.0,
    isReverseLikelihood: 0.0,
    goldMetallicScore: 0.0,
    silverMetallicScore: 0.0,
    predictedFinish: 'uncertain',
    confidence: 0.0,
    glareFraction: 0.0,
    diagnostics: {
      artChromaStd: 0.0,
      bodyChromaStd: 0.0,
      artSpecRatio: 0.0,
      bodySpecRatio: 0.0,
      goldWarmExcess: 0.0,
      artSparkle: 0.0,
      bodySparkle: 0.0,
      artRainbow: 0.0,
      bodyRainbow: 0.0,
      borderSpec: 0.0,
      silverSheen: 0.0,
      sharpness: 0.0,
      usedReference: Boolean(usedRef),
    },
  };
}

function selectSource(src) {
  if (!src) return null;
  const ocrCanvas = src._ocrCanvas;
  const srcW = src.width || 0;
  if (
    ocrCanvas &&
    typeof ocrCanvas.width === 'number' &&
    srcW > 0 &&
    srcW < WORK_W &&
    ocrCanvas.width > srcW
  ) {
    return ocrCanvas;
  }
  return src;
}

function sourceToRgbBuffer(rawSrc, out) {
  const src = selectSource(rawSrc);
  if (!src) return false;

  // ImageData or { data, width, height }
  if (src.data && typeof src.width === 'number' && typeof src.height === 'number') {
    const w = src.width | 0;
    const h = src.height | 0;
    if (w < 8 || h < 8) return false;
    const data = src.data;
    const n = w * h;
    let stride = 0;
    if (data.length >= n * 4) stride = 4;
    else if (data.length >= n * 3) stride = 3;
    else if (data.length >= n) stride = 1;
    else return false;
    out.data = data;
    out.width = w;
    out.height = h;
    out.stride = stride;
    return true;
  }

  // HTMLCanvasElement or OffscreenCanvas
  if (typeof src.getContext === 'function' && typeof src.width === 'number' && typeof src.height === 'number') {
    const w = src.width | 0;
    const h = src.height | 0;
    if (w < 8 || h < 8) return false;
    const ctx = src.getContext('2d', { willReadFrequently: true });
    if (!ctx) return false;
    const attrs = typeof ctx.getContextAttributes === 'function' ? ctx.getContextAttributes() : null;
    // If an external canvas was already bound without willReadFrequently: true,
    // blit 1:1 into our persistent willReadFrequently scratch canvas so Chromium
    // never emits a readback warning.
    if (attrs && attrs.willReadFrequently === false) {
      const rCtx = getReadbackCtx(w, h);
      if (rCtx) {
        rCtx.imageSmoothingEnabled = false;
        rCtx.drawImage(src, 0, 0, w, h);
        const imgData = rCtx.getImageData(0, 0, w, h);
        out.data = imgData.data;
        out.width = w;
        out.height = h;
        out.stride = 4;
        return true;
      }
    }
    const imgData = ctx.getImageData(0, 0, w, h);
    out.data = imgData.data;
    out.width = w;
    out.height = h;
    out.stride = 4;
    return true;
  }

  // HTMLImageElement / ImageBitmap / HTMLVideoElement via persistent readback canvas
  const w = (src.naturalWidth || src.videoWidth || src.width || 0) | 0;
  const h = (src.naturalHeight || src.videoHeight || src.height || 0) | 0;
  if (w < 8 || h < 8) return false;
  const rCtx = getReadbackCtx(w, h);
  if (!rCtx) return false;
  rCtx.imageSmoothingEnabled = false;
  rCtx.drawImage(src, 0, 0, w, h);
  const imgData = rCtx.getImageData(0, 0, w, h);
  out.data = imgData.data;
  out.width = w;
  out.height = h;
  out.stride = 4;
  return true;
}

function getSampleGrid(srcW, srcH) {
  const key = (srcW * 65536) + srcH;
  const cached = sampleGridCache.get(key);
  if (cached) return cached;

  const xs1 = new Int32Array(WORK_W);
  const xs3 = new Int32Array(WORK_W);
  const xs4 = new Int32Array(WORK_W);
  const ys = new Int32Array(WORK_H);
  const sx = srcW / WORK_W;
  const sy = srcH / WORK_H;
  for (let x = 0; x < WORK_W; x++) {
    let idx = Math.floor((x + 0.5) * sx);
    if (idx < 0) idx = 0;
    else if (idx >= srcW) idx = srcW - 1;
    xs1[x] = idx;
    xs3[x] = idx * 3;
    xs4[x] = idx << 2;
  }
  for (let y = 0; y < WORK_H; y++) {
    let idx = Math.floor((y + 0.5) * sy);
    if (idx < 0) idx = 0;
    else if (idx >= srcH) idx = srcH - 1;
    ys[y] = idx;
  }
  const grid = { xs1, xs3, xs4, ys };
  if (sampleGridCache.size > 256) sampleGridCache.clear();
  sampleGridCache.set(key, grid);
  return grid;
}

function loadNativeRgbaToLab(data) {
  const r8 = SCRATCH_R8;
  const g8 = SCRATCH_G8;
  const b8 = SCRATCH_B8;
  const L = SCRATCH_L;
  const a = SCRATCH_A;
  const b = SCRATCH_B;
  const flags = SCRATCH_FLAGS;
  const flab = FLAB_LUT;
  const hsvFlags = HSV_FLAG_LUT;
  const xr = XR_S; const xg = XG_S; const xb = XB_S;
  const yr = YR_S; const yg = YG_S; const yb = YB_S;
  const zr = ZR_S; const zg = ZG_S; const zb = ZB_S;

  let anyFlags = 0;
  for (let i = 0, p = 0; i < WORK_N; i += 4, p += 16) {
    let rv = data[p]; let gv = data[p + 1]; let bv = data[p + 2];
    r8[i] = rv; g8[i] = gv; b8[i] = bv;
    let fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
    let fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
    let fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
    L[i] = LAB_L_SCALE * fy - LAB_L_OFF;
    a[i] = LAB_A_SCALE * (fx - fy);
    b[i] = LAB_B_SCALE * (fy - fz);
    let mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
    let mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
    let fl = hsvFlags[(mx << 8) | mn];
    flags[i] = fl; anyFlags |= fl;

    rv = data[p + 4]; gv = data[p + 5]; bv = data[p + 6];
    r8[i + 1] = rv; g8[i + 1] = gv; b8[i + 1] = bv;
    fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
    fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
    fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
    L[i + 1] = LAB_L_SCALE * fy - LAB_L_OFF;
    a[i + 1] = LAB_A_SCALE * (fx - fy);
    b[i + 1] = LAB_B_SCALE * (fy - fz);
    mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
    mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
    fl = hsvFlags[(mx << 8) | mn];
    flags[i + 1] = fl; anyFlags |= fl;

    rv = data[p + 8]; gv = data[p + 9]; bv = data[p + 10];
    r8[i + 2] = rv; g8[i + 2] = gv; b8[i + 2] = bv;
    fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
    fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
    fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
    L[i + 2] = LAB_L_SCALE * fy - LAB_L_OFF;
    a[i + 2] = LAB_A_SCALE * (fx - fy);
    b[i + 2] = LAB_B_SCALE * (fy - fz);
    mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
    mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
    fl = hsvFlags[(mx << 8) | mn];
    flags[i + 2] = fl; anyFlags |= fl;

    rv = data[p + 12]; gv = data[p + 13]; bv = data[p + 14];
    r8[i + 3] = rv; g8[i + 3] = gv; b8[i + 3] = bv;
    fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
    fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
    fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
    L[i + 3] = LAB_L_SCALE * fy - LAB_L_OFF;
    a[i + 3] = LAB_A_SCALE * (fx - fy);
    b[i + 3] = LAB_B_SCALE * (fy - fz);
    mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
    mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
    fl = hsvFlags[(mx << 8) | mn];
    flags[i + 3] = fl; anyFlags |= fl;
  }
  return anyFlags & FLAG_GLARE;
}

function loadNativeRgbToLab(data) {
  const r8 = SCRATCH_R8;
  const g8 = SCRATCH_G8;
  const b8 = SCRATCH_B8;
  const L = SCRATCH_L;
  const a = SCRATCH_A;
  const b = SCRATCH_B;
  const flags = SCRATCH_FLAGS;
  const flab = FLAB_LUT;
  const hsvFlags = HSV_FLAG_LUT;
  const xr = XR_S; const xg = XG_S; const xb = XB_S;
  const yr = YR_S; const yg = YG_S; const yb = YB_S;
  const zr = ZR_S; const zg = ZG_S; const zb = ZB_S;

  let anyFlags = 0;
  for (let i = 0, p = 0; i < WORK_N; i += 4, p += 12) {
    let rv = data[p]; let gv = data[p + 1]; let bv = data[p + 2];
    r8[i] = rv; g8[i] = gv; b8[i] = bv;
    let fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
    let fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
    let fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
    L[i] = LAB_L_SCALE * fy - LAB_L_OFF;
    a[i] = LAB_A_SCALE * (fx - fy);
    b[i] = LAB_B_SCALE * (fy - fz);
    let mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
    let mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
    let fl = hsvFlags[(mx << 8) | mn];
    flags[i] = fl; anyFlags |= fl;

    rv = data[p + 3]; gv = data[p + 4]; bv = data[p + 5];
    r8[i + 1] = rv; g8[i + 1] = gv; b8[i + 1] = bv;
    fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
    fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
    fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
    L[i + 1] = LAB_L_SCALE * fy - LAB_L_OFF;
    a[i + 1] = LAB_A_SCALE * (fx - fy);
    b[i + 1] = LAB_B_SCALE * (fy - fz);
    mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
    mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
    fl = hsvFlags[(mx << 8) | mn];
    flags[i + 1] = fl; anyFlags |= fl;

    rv = data[p + 6]; gv = data[p + 7]; bv = data[p + 8];
    r8[i + 2] = rv; g8[i + 2] = gv; b8[i + 2] = bv;
    fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
    fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
    fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
    L[i + 2] = LAB_L_SCALE * fy - LAB_L_OFF;
    a[i + 2] = LAB_A_SCALE * (fx - fy);
    b[i + 2] = LAB_B_SCALE * (fy - fz);
    mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
    mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
    fl = hsvFlags[(mx << 8) | mn];
    flags[i + 2] = fl; anyFlags |= fl;

    rv = data[p + 9]; gv = data[p + 10]; bv = data[p + 11];
    r8[i + 3] = rv; g8[i + 3] = gv; b8[i + 3] = bv;
    fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
    fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
    fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
    L[i + 3] = LAB_L_SCALE * fy - LAB_L_OFF;
    a[i + 3] = LAB_A_SCALE * (fx - fy);
    b[i + 3] = LAB_B_SCALE * (fy - fz);
    mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
    mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
    fl = hsvFlags[(mx << 8) | mn];
    flags[i + 3] = fl; anyFlags |= fl;
  }
  return anyFlags & FLAG_GLARE;
}

function loadResampledColorToLab(data, xs, ys, rowStride) {
  const r8 = SCRATCH_R8;
  const g8 = SCRATCH_G8;
  const b8 = SCRATCH_B8;
  const L = SCRATCH_L;
  const a = SCRATCH_A;
  const b = SCRATCH_B;
  const flags = SCRATCH_FLAGS;
  const flab = FLAB_LUT;
  const hsvFlags = HSV_FLAG_LUT;
  const xr = XR_S; const xg = XG_S; const xb = XB_S;
  const yr = YR_S; const yg = YG_S; const yb = YB_S;
  const zr = ZR_S; const zg = ZG_S; const zb = ZB_S;

  let anyFlags = 0;
  let di = 0;
  for (let dy = 0; dy < WORK_H; dy++) {
    const rowBase = ys[dy] * rowStride;
    for (let dx = 0; dx < WORK_W; dx += 4, di += 4) {
      let p = rowBase + xs[dx];
      let rv = data[p]; let gv = data[p + 1]; let bv = data[p + 2];
      r8[di] = rv; g8[di] = gv; b8[di] = bv;
      let fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
      let fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
      let fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
      L[di] = LAB_L_SCALE * fy - LAB_L_OFF;
      a[di] = LAB_A_SCALE * (fx - fy);
      b[di] = LAB_B_SCALE * (fy - fz);
      let mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
      let mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
      let fl = hsvFlags[(mx << 8) | mn];
      flags[di] = fl; anyFlags |= fl;

      p = rowBase + xs[dx + 1];
      rv = data[p]; gv = data[p + 1]; bv = data[p + 2];
      r8[di + 1] = rv; g8[di + 1] = gv; b8[di + 1] = bv;
      fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
      fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
      fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
      L[di + 1] = LAB_L_SCALE * fy - LAB_L_OFF;
      a[di + 1] = LAB_A_SCALE * (fx - fy);
      b[di + 1] = LAB_B_SCALE * (fy - fz);
      mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
      mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
      fl = hsvFlags[(mx << 8) | mn];
      flags[di + 1] = fl; anyFlags |= fl;

      p = rowBase + xs[dx + 2];
      rv = data[p]; gv = data[p + 1]; bv = data[p + 2];
      r8[di + 2] = rv; g8[di + 2] = gv; b8[di + 2] = bv;
      fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
      fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
      fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
      L[di + 2] = LAB_L_SCALE * fy - LAB_L_OFF;
      a[di + 2] = LAB_A_SCALE * (fx - fy);
      b[di + 2] = LAB_B_SCALE * (fy - fz);
      mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
      mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
      fl = hsvFlags[(mx << 8) | mn];
      flags[di + 2] = fl; anyFlags |= fl;

      p = rowBase + xs[dx + 3];
      rv = data[p]; gv = data[p + 1]; bv = data[p + 2];
      r8[di + 3] = rv; g8[di + 3] = gv; b8[di + 3] = bv;
      fx = flab[(xr[rv] + xg[gv] + xb[bv] + 0.5) | 0];
      fy = flab[(yr[rv] + yg[gv] + yb[bv] + 0.5) | 0];
      fz = flab[(zr[rv] + zg[gv] + zb[bv] + 0.5) | 0];
      L[di + 3] = LAB_L_SCALE * fy - LAB_L_OFF;
      a[di + 3] = LAB_A_SCALE * (fx - fy);
      b[di + 3] = LAB_B_SCALE * (fy - fz);
      mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
      mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
      fl = hsvFlags[(mx << 8) | mn];
      flags[di + 3] = fl; anyFlags |= fl;
    }
  }
  return anyFlags & FLAG_GLARE;
}

/**
 * Fused centered resampling (src -> 64x88) + CIE L*a*b* (D65) + HSV glare/sat flags
 * into module-level scratch TypedArrays with 4x-unrolled inner loops.
 * Returns `1` if any glare pixel was detected, else `0`.
 */
function loadAndConvertLab(buf) {
  const data = buf.data;
  const sw = buf.width;
  const sh = buf.height;
  const stride = buf.stride;

  if (sw === WORK_W && sh === WORK_H) {
    if (stride === 4) return loadNativeRgbaToLab(data);
    if (stride === 3) return loadNativeRgbToLab(data);
    const r8 = SCRATCH_R8; const g8 = SCRATCH_G8; const b8 = SCRATCH_B8;
    const L = SCRATCH_L; const a = SCRATCH_A; const b = SCRATCH_B;
    const flags = SCRATCH_FLAGS; const flab = FLAB_LUT; const hsvFlags = HSV_FLAG_LUT;
    let anyFlags = 0;
    for (let i = 0; i < WORK_N; i++) {
      const v = data[i];
      r8[i] = v; g8[i] = v; b8[i] = v;
      const fx = flab[(XR_S[v] + XG_S[v] + XB_S[v] + 0.5) | 0];
      const fy = flab[(YR_S[v] + YG_S[v] + YB_S[v] + 0.5) | 0];
      const fz = flab[(ZR_S[v] + ZG_S[v] + ZB_S[v] + 0.5) | 0];
      L[i] = LAB_L_SCALE * fy - LAB_L_OFF;
      a[i] = LAB_A_SCALE * (fx - fy);
      b[i] = LAB_B_SCALE * (fy - fz);
      const fl = hsvFlags[(v << 8) | v];
      flags[i] = fl; anyFlags |= fl;
    }
    return anyFlags & FLAG_GLARE;
  }

  const grid = getSampleGrid(sw, sh);
  if (stride === 4) return loadResampledColorToLab(data, grid.xs4, grid.ys, sw * 4);
  if (stride === 3) return loadResampledColorToLab(data, grid.xs3, grid.ys, sw * 3);

  const xs = grid.xs1;
  const ys = grid.ys;
  const r8 = SCRATCH_R8; const g8 = SCRATCH_G8; const b8 = SCRATCH_B8;
  const L = SCRATCH_L; const a = SCRATCH_A; const b = SCRATCH_B;
  const flags = SCRATCH_FLAGS; const flab = FLAB_LUT; const hsvFlags = HSV_FLAG_LUT;
  let anyFlags = 0;
  let di = 0;
  for (let dy = 0; dy < WORK_H; dy++) {
    const rowBase = ys[dy] * sw;
    for (let dx = 0; dx < WORK_W; dx++, di++) {
      const v = data[rowBase + xs[dx]];
      r8[di] = v; g8[di] = v; b8[di] = v;
      const fx = flab[(XR_S[v] + XG_S[v] + XB_S[v] + 0.5) | 0];
      const fy = flab[(YR_S[v] + YG_S[v] + YB_S[v] + 0.5) | 0];
      const fz = flab[(ZR_S[v] + ZG_S[v] + ZB_S[v] + 0.5) | 0];
      L[di] = LAB_L_SCALE * fy - LAB_L_OFF;
      a[di] = LAB_A_SCALE * (fx - fy);
      b[di] = LAB_B_SCALE * (fy - fz);
      const fl = hsvFlags[(v << 8) | v];
      flags[di] = fl; anyFlags |= fl;
    }
  }
  return anyFlags & FLAG_GLARE;
}

/**
 * O(N) 100-bin histogram (q95 - q10) span on CIE L* [0..100] with zero array allocation.
 */
function histSpan10_95(hist, count) {
  if (count <= 0) return 0.0;
  const t0 = 0.10 * count;
  const t1 = 0.95 * count;
  let acc = 0;
  let b0 = 99;
  let b1 = 99;
  let found0 = false;
  for (let b = 0; b < 100; b++) {
    acc += hist[b];
    if (!found0 && acc >= t0) {
      b0 = b;
      found0 = true;
    }
    if (acc >= t1) {
      b1 = b;
      break;
    }
  }
  return b1 - b0;
}

function entropy12FromHist(hist, cnt) {
  if (cnt < 16) return 0.0;
  const inv = 1.0 / cnt;
  let ent = 0.0;
  for (let i = 0; i < 12; i++) {
    const c = hist[i];
    if (c > 0) {
      const p = c * inv;
      ent -= p * Math.log(p);
    }
  }
  return ent / LOG_12;
}

/**
 * Pure-integer 12-bin HSV hue classifier (zero float divisions, verified bit-exact
 * across all 16,776,960 chromatic 24-bit RGB triplets with max - min >= 1).
 */
function hueBin12(r, g, b) {
  if (r >= g && r >= b) {
    if (g >= b) {
      const df = r - b;
      return ((g - b) << 1) < df ? 0 : (g < r ? 1 : 2);
    }
    return ((b - g) << 1) <= r - g ? 11 : 10;
  }
  if (g >= b) {
    if (b >= r) {
      const df = g - r;
      return ((b - r) << 1) < df ? 4 : (b < g ? 5 : 6);
    }
    return ((r - b) << 1) <= g - b ? 3 : 2;
  }
  if (r >= g) {
    return ((r - g) << 1) < b - g ? 8 : 9;
  }
  return ((g - r) << 1) <= b - r ? 7 : 6;
}

/**
 * Short-circuit radius-2 4-axis bright spot prominence predicate:
 * exact IEEE-754 equivalent to `spot4_r2(L, idx) > threshold`.
 */
function isSpotPeak(L, idx, c, thr) {
  return (
    c - L[idx - 2] > thr &&
    c - L[idx + 2] > thr &&
    c - L[idx - WORK_W2] > thr &&
    c - L[idx + WORK_W2] > thr &&
    c - L[idx - WORK_W2 - 2] > thr &&
    c - L[idx + WORK_W2 + 2] > thr &&
    c - L[idx - WORK_W2 + 2] > thr &&
    c - L[idx + WORK_W2 - 2] > thr
  );
}

// 1. Interior glare fraction & 5-point discrete Laplacian variance: y=[3..85), x=[3..61)
function computeInteriorLaplacian(hasGlare, out) {
  const W = WORK_W;
  const L = SCRATCH_L;
  const flags = SCRATCH_FLAGS;
  const lapBuf = SCRATCH_LAP;

  let glareSum = 0;
  let lapSum = 0.0;
  let lp = 0;
  if (!hasGlare) {
    for (let y = 3; y < 85; y++) {
      const row = y * W;
      for (let x = 3; x < 59; x += 4) {
        const i0 = row + x;
        const lv0 = L[i0 - W] + L[i0 + W] + L[i0 - 1] + L[i0 + 1] - 4.0 * L[i0];
        const i1 = i0 + 1;
        const lv1 = L[i1 - W] + L[i1 + W] + L[i1 - 1] + L[i1 + 1] - 4.0 * L[i1];
        const i2 = i0 + 2;
        const lv2 = L[i2 - W] + L[i2 + W] + L[i2 - 1] + L[i2 + 1] - 4.0 * L[i2];
        const i3 = i0 + 3;
        const lv3 = L[i3 - W] + L[i3 + W] + L[i3 - 1] + L[i3 + 1] - 4.0 * L[i3];
        lapBuf[lp] = lv0;
        lapBuf[lp + 1] = lv1;
        lapBuf[lp + 2] = lv2;
        lapBuf[lp + 3] = lv3;
        lp += 4;
        lapSum += lv0;
        lapSum += lv1;
        lapSum += lv2;
        lapSum += lv3;
      }
      const t0 = row + 59;
      const lvt0 = L[t0 - W] + L[t0 + W] + L[t0 - 1] + L[t0 + 1] - 4.0 * L[t0];
      const t1 = t0 + 1;
      const lvt1 = L[t1 - W] + L[t1 + W] + L[t1 - 1] + L[t1 + 1] - 4.0 * L[t1];
      lapBuf[lp] = lvt0;
      lapBuf[lp + 1] = lvt1;
      lp += 2;
      lapSum += lvt0;
      lapSum += lvt1;
    }
  } else {
    for (let y = 3; y < 85; y++) {
      const row = y * W;
      for (let x = 3; x < 59; x += 4) {
        const i0 = row + x;
        const i1 = i0 + 1;
        const i2 = i0 + 2;
        const i3 = i0 + 3;
        glareSum +=
          (flags[i0] & FLAG_GLARE) +
          (flags[i1] & FLAG_GLARE) +
          (flags[i2] & FLAG_GLARE) +
          (flags[i3] & FLAG_GLARE);
        const lv0 = L[i0 - W] + L[i0 + W] + L[i0 - 1] + L[i0 + 1] - 4.0 * L[i0];
        const lv1 = L[i1 - W] + L[i1 + W] + L[i1 - 1] + L[i1 + 1] - 4.0 * L[i1];
        const lv2 = L[i2 - W] + L[i2 + W] + L[i2 - 1] + L[i2 + 1] - 4.0 * L[i2];
        const lv3 = L[i3 - W] + L[i3 + W] + L[i3 - 1] + L[i3 + 1] - 4.0 * L[i3];
        lapBuf[lp] = lv0;
        lapBuf[lp + 1] = lv1;
        lapBuf[lp + 2] = lv2;
        lapBuf[lp + 3] = lv3;
        lp += 4;
        lapSum += lv0;
        lapSum += lv1;
        lapSum += lv2;
        lapSum += lv3;
      }
      const t0 = row + 59;
      const t1 = t0 + 1;
      glareSum += (flags[t0] & FLAG_GLARE) + (flags[t1] & FLAG_GLARE);
      const lvt0 = L[t0 - W] + L[t0 + W] + L[t0 - 1] + L[t0 + 1] - 4.0 * L[t0];
      const lvt1 = L[t1 - W] + L[t1 + W] + L[t1 - 1] + L[t1 + 1] - 4.0 * L[t1];
      lapBuf[lp] = lvt0;
      lapBuf[lp + 1] = lvt1;
      lp += 2;
      lapSum += lvt0;
      lapSum += lvt1;
    }
  }
  const lapMean = lapSum / INTERIOR_N;
  let lapSq = 0.0;
  for (let i = 0; i < INTERIOR_N; i += 4) {
    const d0 = lapBuf[i] - lapMean;
    const d1 = lapBuf[i + 1] - lapMean;
    const d2 = lapBuf[i + 2] - lapMean;
    const d3 = lapBuf[i + 3] - lapMean;
    lapSq += d0 * d0;
    lapSq += d1 * d1;
    lapSq += d2 * d2;
    lapSq += d3 * d3;
  }
  out.hasGlare = hasGlare;
  out.glareInSum = glareSum;
  out.glareFrac = glareSum / INTERIOR_N;
  out.sharpness = lapSq / INTERIOR_N;
}

// 2. Art Box: y=[13..43), x=[6..58) (1560 px)
function computeArtBox(hasGlare, out) {
  const W = WORK_W;
  const L = SCRATCH_L;
  const a = SCRATCH_A;
  const b = SCRATCH_B;
  const r8 = SCRATCH_R8;
  const g8 = SCRATCH_G8;
  const b8 = SCRATCH_B8;
  const flags = SCRATCH_FLAGS;
  const histL = SCRATCH_HIST_L;
  const histHue = SCRATCH_HIST_HUE;

  histL.fill(0);
  histHue.fill(0);
  let artCnt = 0;
  let artASum = 0.0;
  let artBSum = 0.0;
  let artSpkCnt = 0;
  let artSpkHiCnt = 0;
  let artCGlintCnt = 0;
  let artCHPSum = 0.0;
  let artChromCnt = 0;

  if (!hasGlare) {
    artCnt = ART_N;
    for (let y = 13; y < 43; y++) {
      const row = y * W;
      for (let x = 6; x < 58; x++) {
        const idx = row + x;
        const lv = L[idx];
        const av = a[idx];
        const bv = b[idx];
        artASum += av;
        artBSum += bv;
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
        if (lv > ART_SPK_L_MIN && isSpotPeak(L, idx, lv, SPOT_ART_T)) {
          artSpkCnt++;
          if (lv > ART_SPK_HI_L_MIN && isSpotPeak(L, idx, lv, SPOT_ART_HI_T)) {
            artSpkHiCnt++;
          }
        }
        const da = av - HP_QUARTER * (a[idx - W] + a[idx + W] + a[idx - 1] + a[idx + 1]);
        const db = bv - HP_QUARTER * (b[idx - W] + b[idx + W] + b[idx - 1] + b[idx + 1]);
        const ch = Math.sqrt(da * da + db * db);
        artCHPSum += ch;
        if (ch > ART_CGLINT_T && lv > ART_CGLINT_L_MIN) artCGlintCnt++;
        if (flags[idx] & FLAG_CHROM) {
          artChromCnt++;
          histHue[hueBin12(r8[idx], g8[idx], b8[idx])]++;
        }
      }
    }
  } else {
    for (let y = 13; y < 43; y++) {
      const row = y * W;
      for (let x = 6; x < 58; x++) {
        const idx = row + x;
        const fl = flags[idx];
        if (fl & FLAG_GLARE) continue;
        artCnt++;
        const lv = L[idx];
        const av = a[idx];
        const bv = b[idx];
        artASum += av;
        artBSum += bv;
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
        if (lv > ART_SPK_L_MIN && isSpotPeak(L, idx, lv, SPOT_ART_T)) {
          artSpkCnt++;
          if (lv > ART_SPK_HI_L_MIN && isSpotPeak(L, idx, lv, SPOT_ART_HI_T)) {
            artSpkHiCnt++;
          }
        }
        const da = av - HP_QUARTER * (a[idx - W] + a[idx + W] + a[idx - 1] + a[idx + 1]);
        const db = bv - HP_QUARTER * (b[idx - W] + b[idx + W] + b[idx - 1] + b[idx + 1]);
        const ch = Math.sqrt(da * da + db * db);
        artCHPSum += ch;
        if (ch > ART_CGLINT_T && lv > ART_CGLINT_L_MIN) artCGlintCnt++;
        if (fl & FLAG_CHROM) {
          artChromCnt++;
          histHue[hueBin12(r8[idx], g8[idx], b8[idx])]++;
        }
      }
    }
  }

  if (artCnt >= 20) {
    const aMean = artASum / artCnt;
    const bMean = artBSum / artCnt;
    let abVar = 0.0;
    if (!hasGlare) {
      for (let y = 13; y < 43; y++) {
        const row = y * W;
        for (let x = 6; x < 58; x += 4) {
          const i0 = row + x;
          let da0 = a[i0] - aMean; let db0 = b[i0] - bMean;
          abVar += da0 * da0 + db0 * db0;
          da0 = a[i0 + 1] - aMean; db0 = b[i0 + 1] - bMean;
          abVar += da0 * da0 + db0 * db0;
          da0 = a[i0 + 2] - aMean; db0 = b[i0 + 2] - bMean;
          abVar += da0 * da0 + db0 * db0;
          da0 = a[i0 + 3] - aMean; db0 = b[i0 + 3] - bMean;
          abVar += da0 * da0 + db0 * db0;
        }
      }
    } else {
      for (let y = 13; y < 43; y++) {
        const row = y * W;
        for (let x = 6; x < 58; x++) {
          const idx = row + x;
          if (flags[idx] & FLAG_GLARE) continue;
          const da0 = a[idx] - aMean;
          const db0 = b[idx] - bMean;
          abVar += da0 * da0 + db0 * db0;
        }
      }
    }
    out.artChromaStd = Math.sqrt(abVar / artCnt);
    out.artLSpan = histSpan10_95(histL, artCnt);
    out.artSparkle = artSpkCnt / artCnt;
    out.artSparkleHi = artSpkHiCnt / artCnt;
    out.artChromaGlint = artCGlintCnt / artCnt;
    out.artChromaHP = artCHPSum / artCnt;
    out.artRainbow = entropy12FromHist(histHue, artChromCnt);
  } else {
    out.artChromaStd = 0.0;
    out.artLSpan = 0.0;
    out.artSparkle = 0.0;
    out.artSparkleHi = 0.0;
    out.artChromaGlint = 0.0;
    out.artChromaHP = 0.0;
    out.artRainbow = 0.0;
  }
}

// 3. Text Body: y=[48..78), x=[6..58) (fused pass 1+2 for common L > 34 background)
function computeTextBody(hasGlare, out) {
  const W = WORK_W;
  const L = SCRATCH_L;
  const a = SCRATCH_A;
  const b = SCRATCH_B;
  const r8 = SCRATCH_R8;
  const g8 = SCRATCH_G8;
  const b8 = SCRATCH_B8;
  const flags = SCRATCH_FLAGS;
  const histL = SCRATCH_HIST_L;
  const histHue = SCRATCH_HIST_HUE;

  histL.fill(0);
  histHue.fill(0);
  let bodyGCnt = 0;
  let bodyBgCnt = 0;
  let bodySpkCnt = 0;
  let bodyGradSum = 0.0;
  let baSum = 0.0;
  let bbSum = 0.0;
  let bCHPSum = 0.0;
  let bChromCnt = 0;

  if (!hasGlare) {
    bodyGCnt = ART_N;
    for (let y = 48; y < 78; y++) {
      const row = y * W;
      for (let x = 6; x < 58; x++) {
        const idx = row + x;
        const lv = L[idx];
        if (isSpotPeak(L, idx, lv, SPOT_BODY_T)) bodySpkCnt++;
        const gx = L[idx + 1] - L[idx - 1];
        const gy = L[idx + W] - L[idx - W];
        bodyGradSum += GRAD_HALF * Math.sqrt(gx * gx + gy * gy);
        if (lv > BODY_DARK_L_MIN) {
          bodyBgCnt++;
          const av = a[idx];
          const bv = b[idx];
          baSum += av;
          bbSum += bv;
          const da = av - HP_QUARTER * (a[idx - W] + a[idx + W] + a[idx - 1] + a[idx + 1]);
          const db = bv - HP_QUARTER * (b[idx - W] + b[idx + W] + b[idx - 1] + b[idx + 1]);
          bCHPSum += Math.sqrt(da * da + db * db);
          let lb = lv | 0;
          if (lb > 99) lb = 99;
          histL[lb]++;
          if (flags[idx] & FLAG_CHROM) {
            bChromCnt++;
            histHue[hueBin12(r8[idx], g8[idx], b8[idx])]++;
          }
        }
      }
    }
  } else {
    for (let y = 48; y < 78; y++) {
      const row = y * W;
      for (let x = 6; x < 58; x++) {
        const idx = row + x;
        const fl = flags[idx];
        if (fl & FLAG_GLARE) continue;
        bodyGCnt++;
        const lv = L[idx];
        if (isSpotPeak(L, idx, lv, SPOT_BODY_T)) bodySpkCnt++;
        const gx = L[idx + 1] - L[idx - 1];
        const gy = L[idx + W] - L[idx - W];
        bodyGradSum += GRAD_HALF * Math.sqrt(gx * gx + gy * gy);
        if (lv > BODY_DARK_L_MIN) {
          bodyBgCnt++;
          const av = a[idx];
          const bv = b[idx];
          baSum += av;
          bbSum += bv;
          const da = av - HP_QUARTER * (a[idx - W] + a[idx + W] + a[idx - 1] + a[idx + 1]);
          const db = bv - HP_QUARTER * (b[idx - W] + b[idx + W] + b[idx - 1] + b[idx + 1]);
          bCHPSum += Math.sqrt(da * da + db * db);
          let lb = lv | 0;
          if (lb > 99) lb = 99;
          histL[lb]++;
          if (fl & FLAG_CHROM) {
            bChromCnt++;
            histHue[hueBin12(r8[idx], g8[idx], b8[idx])]++;
          }
        }
      }
    }
  }

  const useBodyDarkFilter = bodyBgCnt >= 30;
  const effBgCnt = useBodyDarkFilter ? bodyBgCnt : bodyGCnt;

  if (effBgCnt >= 20 && bodyGCnt >= 20) {
    // Rare dark-card fallback (bodyBgCnt < 30): recompute over all non-glare pixels
    if (!useBodyDarkFilter) {
      baSum = 0.0;
      bbSum = 0.0;
      bCHPSum = 0.0;
      bChromCnt = 0;
      histL.fill(0);
      histHue.fill(0);
      for (let y = 48; y < 78; y++) {
        const row = y * W;
        for (let x = 6; x < 58; x++) {
          const idx = row + x;
          const fl = flags[idx];
          if (fl & FLAG_GLARE) continue;
          const av = a[idx];
          const bv = b[idx];
          baSum += av;
          bbSum += bv;
          const da = av - HP_QUARTER * (a[idx - W] + a[idx + W] + a[idx - 1] + a[idx + 1]);
          const db = bv - HP_QUARTER * (b[idx - W] + b[idx + W] + b[idx - 1] + b[idx + 1]);
          bCHPSum += Math.sqrt(da * da + db * db);
          let lb = L[idx] | 0;
          if (lb > 99) lb = 99;
          histL[lb]++;
          if (fl & FLAG_CHROM) {
            bChromCnt++;
            histHue[hueBin12(r8[idx], g8[idx], b8[idx])]++;
          }
        }
      }
    }

    const baMean = baSum / effBgCnt;
    const bbMean = bbSum / effBgCnt;
    let babVar = 0.0;
    if (!hasGlare) {
      if (useBodyDarkFilter) {
        for (let y = 48; y < 78; y++) {
          const row = y * W;
          for (let x = 6; x < 58; x++) {
            const idx = row + x;
            if (!(L[idx] > BODY_DARK_L_MIN)) continue;
            const da0 = a[idx] - baMean;
            const db0 = b[idx] - bbMean;
            babVar += da0 * da0 + db0 * db0;
          }
        }
      } else {
        for (let y = 48; y < 78; y++) {
          const row = y * W;
          for (let x = 6; x < 58; x += 4) {
            const i0 = row + x;
            let da0 = a[i0] - baMean; let db0 = b[i0] - bbMean;
            babVar += da0 * da0 + db0 * db0;
            da0 = a[i0 + 1] - baMean; db0 = b[i0 + 1] - bbMean;
            babVar += da0 * da0 + db0 * db0;
            da0 = a[i0 + 2] - baMean; db0 = b[i0 + 2] - bbMean;
            babVar += da0 * da0 + db0 * db0;
            da0 = a[i0 + 3] - baMean; db0 = b[i0 + 3] - bbMean;
            babVar += da0 * da0 + db0 * db0;
          }
        }
      }
    } else if (useBodyDarkFilter) {
      for (let y = 48; y < 78; y++) {
        const row = y * W;
        for (let x = 6; x < 58; x++) {
          const idx = row + x;
          if ((flags[idx] & FLAG_GLARE) || !(L[idx] > BODY_DARK_L_MIN)) continue;
          const da0 = a[idx] - baMean;
          const db0 = b[idx] - bbMean;
          babVar += da0 * da0 + db0 * db0;
        }
      }
    } else {
      for (let y = 48; y < 78; y++) {
        const row = y * W;
        for (let x = 6; x < 58; x++) {
          const idx = row + x;
          if (flags[idx] & FLAG_GLARE) continue;
          const da0 = a[idx] - baMean;
          const db0 = b[idx] - bbMean;
          babVar += da0 * da0 + db0 * db0;
        }
      }
    }
    out.bodyChromaStd = Math.sqrt(babVar / effBgCnt);
    out.bodyLSpan = histSpan10_95(histL, effBgCnt);
    out.bodySparkle = bodySpkCnt / bodyGCnt;
    out.bodyGradL = bodyGradSum / bodyGCnt;
    out.bodyChromaHP = bCHPSum / effBgCnt;
    out.bodyRainbow = entropy12FromHist(histHue, bChromCnt);
  } else {
    out.bodyChromaStd = 0.0;
    out.bodyLSpan = 0.0;
    out.bodySparkle = 0.0;
    out.bodyGradL = 0.0;
    out.bodyChromaHP = 0.0;
    out.bodyRainbow = 0.0;
  }
}

// 4. Outer Border Ring: top [2..5,5..59], bot [83..86,5..59], lft [5..83,2..5], rgt [5..83,59..62]
function computeBorderRing(hasGlare, out) {
  const W = WORK_W;
  const L = SCRATCH_L;
  const flags = SCRATCH_FLAGS;
  const histL = SCRATCH_HIST_L;

  histL.fill(0);
  let bordCnt = 0;
  let bordSpkCnt = 0;

  if (!hasGlare) {
    bordCnt = BORDER_N;
    for (let y = 2; y < 5; y++) {
      const row = y * W;
      for (let x = 5; x < 59; x++) {
        const idx = row + x;
        const lv = L[idx];
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
        if (isSpotPeak(L, idx, lv, SPOT_BORD_T)) bordSpkCnt++;
      }
    }
    for (let y = 83; y < 86; y++) {
      const row = y * W;
      for (let x = 5; x < 59; x++) {
        const idx = row + x;
        const lv = L[idx];
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
        if (isSpotPeak(L, idx, lv, SPOT_BORD_T)) bordSpkCnt++;
      }
    }
    for (let y = 5; y < 83; y++) {
      const row = y * W;
      for (let x = 2; x < 5; x++) {
        const idx = row + x;
        const lv = L[idx];
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
        if (isSpotPeak(L, idx, lv, SPOT_BORD_T)) bordSpkCnt++;
      }
      for (let x = 59; x < 62; x++) {
        const idx = row + x;
        const lv = L[idx];
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
        if (isSpotPeak(L, idx, lv, SPOT_BORD_T)) bordSpkCnt++;
      }
    }
  } else {
    for (let y = 2; y < 5; y++) {
      const row = y * W;
      for (let x = 5; x < 59; x++) {
        const idx = row + x;
        if (flags[idx] & FLAG_GLARE) continue;
        bordCnt++;
        const lv = L[idx];
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
        if (isSpotPeak(L, idx, lv, SPOT_BORD_T)) bordSpkCnt++;
      }
    }
    for (let y = 83; y < 86; y++) {
      const row = y * W;
      for (let x = 5; x < 59; x++) {
        const idx = row + x;
        if (flags[idx] & FLAG_GLARE) continue;
        bordCnt++;
        const lv = L[idx];
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
        if (isSpotPeak(L, idx, lv, SPOT_BORD_T)) bordSpkCnt++;
      }
    }
    for (let y = 5; y < 83; y++) {
      const row = y * W;
      for (let x = 2; x < 5; x++) {
        const idx = row + x;
        if (flags[idx] & FLAG_GLARE) continue;
        bordCnt++;
        const lv = L[idx];
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
        if (isSpotPeak(L, idx, lv, SPOT_BORD_T)) bordSpkCnt++;
      }
      for (let x = 59; x < 62; x++) {
        const idx = row + x;
        if (flags[idx] & FLAG_GLARE) continue;
        bordCnt++;
        const lv = L[idx];
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
        if (isSpotPeak(L, idx, lv, SPOT_BORD_T)) bordSpkCnt++;
      }
    }
  }

  if (bordCnt >= 16) {
    out.borderSpec = histSpan10_95(histL, bordCnt);
    out.borderSparkle = bordSpkCnt / bordCnt;
  } else {
    out.borderSpec = 16.0;
    out.borderSparkle = 0.0;
  }
}

function extractRegionFeatures(buf, out) {
  const hasGlare = loadAndConvertLab(buf);
  computeInteriorLaplacian(hasGlare, out);
  computeArtBox(hasGlare, out);
  computeTextBody(hasGlare, out);
  computeBorderRing(hasGlare, out);
  return out;
}

// Warm Gold Metallic BRDF on inner core y=[9..79), x=[7..57)
function computeGoldBrdf(hasGlare, borderSpec, out) {
  const W = WORK_W;
  const L = SCRATCH_L;
  const a = SCRATCH_A;
  const b = SCRATCH_B;
  const r8 = SCRATCH_R8;
  const g8 = SCRATCH_G8;
  const b8 = SCRATCH_B8;
  const flags = SCRATCH_FLAGS;
  const histL = SCRATCH_HIST_L;
  const goldMinDg = GOLD_MIN_DG;
  const goldMaxDg = GOLD_MAX_DG;

  histL.fill(0);
  let coreCnt = hasGlare ? 0 : CORE_N;
  let cgCnt = 0;
  let cgBrightCnt = 0;
  let cgBronzeCnt = 0;
  let cgaSum = 0.0;
  let gWarmSum = 0.0;

  if (!hasGlare) {
    for (let y = 9; y < 79; y++) {
      const row = y * W;
      for (let x = 7; x < 57; x++) {
        const idx = row + x;
        if (!(flags[idx] & FLAG_GOLD_SAT)) continue;
        const bvLab = b[idx];
        if (bvLab < GOLD_B_MIN) continue;
        const rv = r8[idx];
        const gv = g8[idx];
        const bv = b8[idx];
        const dr = rv - bv;
        if (dr <= 0 || rv < gv || gv < bv) continue;
        const dg = gv - bv;
        if (dg < goldMinDg[dr] || dg > goldMaxDg[dr]) continue;
        const lv = L[idx];
        if (lv < GOLD_L_MIN || lv > GOLD_L_MAX) continue;
        const avLab = a[idx];
        if (!(avLab >= 1.5 || (lv >= 66.0 && avLab >= -3.0))) continue;

        cgCnt++;
        if (lv >= GOLD_BRIGHT_L) cgBrightCnt++;
        if (lv >= GOLD_L_MIN && lv <= GOLD_BRONZE_L_MAX) cgBronzeCnt++;
        cgaSum += avLab;
        const ap = avLab + 1.0 > 0.0 ? avLab + 1.0 : 0.0;
        const bp = bvLab - 20.0 > 0.0 ? bvLab - 20.0 : 0.0;
        gWarmSum += ap * bp;
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
      }
    }
  } else {
    for (let y = 9; y < 79; y++) {
      const row = y * W;
      for (let x = 7; x < 57; x++) {
        const idx = row + x;
        const fl = flags[idx];
        if (fl & FLAG_GLARE) continue;
        coreCnt++;
        if ((fl & FLAG_GOLD_MASK) !== FLAG_GOLD_SAT) continue;
        const bvLab = b[idx];
        if (bvLab < GOLD_B_MIN) continue;
        const rv = r8[idx];
        const gv = g8[idx];
        const bv = b8[idx];
        const dr = rv - bv;
        if (dr <= 0 || rv < gv || gv < bv) continue;
        const dg = gv - bv;
        if (dg < goldMinDg[dr] || dg > goldMaxDg[dr]) continue;
        const lv = L[idx];
        if (lv < GOLD_L_MIN || lv > GOLD_L_MAX) continue;
        const avLab = a[idx];
        if (!(avLab >= 1.5 || (lv >= 66.0 && avLab >= -3.0))) continue;

        cgCnt++;
        if (lv >= GOLD_BRIGHT_L) cgBrightCnt++;
        if (lv >= GOLD_L_MIN && lv <= GOLD_BRONZE_L_MAX) cgBronzeCnt++;
        cgaSum += avLab;
        const ap = avLab + 1.0 > 0.0 ? avLab + 1.0 : 0.0;
        const bp = bvLab - 20.0 > 0.0 ? bvLab - 20.0 : 0.0;
        gWarmSum += ap * bp;
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
      }
    }
  }

  let cgFrac = 0.0;
  let cgBright = 0.0;
  let cgBronze = 0.0;
  let cgSpan = 0.0;
  let meanGa = 0.0;
  let goldWarmExcess = 0.0;
  if (cgCnt >= 16 && coreCnt > 0) {
    cgFrac = cgCnt / coreCnt;
    cgBright = cgBrightCnt / coreCnt;
    cgBronze = cgBronzeCnt / coreCnt;
    cgSpan = histSpan10_95(histL, cgCnt);
    meanGa = cgaSum / cgCnt;
    goldWarmExcess = ((gWarmSum / cgCnt) / 500.0) * cgFrac;
  }

  const dualLobeG = cgBright <= cgBronze ? cgBright : cgBronze;
  const warmGate = smoothstep(meanGa, 0.5, 4.5);
  out.goldMetallic = clamp01(
    smoothstep(cgFrac, 0.12, 0.34) *
      smoothstep(cgSpan, 22.0, 38.0) *
      (0.35 + 0.65 * warmGate) *
      (0.65 * smoothstep(dualLobeG, 0.025, 0.095) +
        0.35 * smoothstep(cgBright, 0.04, 0.16) * smoothstep(borderSpec, 24.0, 44.0))
  );
  out.goldWarmExcess = goldWarmExcess;
}

// Cool/Neutral Silver Metallic BRDF on card interior y=[3..85), x=[3..61)
function computeSilverBrdf(ivCnt, goldMetallic, out) {
  const W = WORK_W;
  const L = SCRATCH_L;
  const a = SCRATCH_A;
  const b = SCRATCH_B;
  const flags = SCRATCH_FLAGS;
  const histL = SCRATCH_HIST_L;

  histL.fill(0);
  let sCnt = 0;
  let sBrightCnt = 0;
  let sDarkCnt = 0;
  let sGradSum = 0.0;

  if (ivCnt > 0) {
    for (let y = 3; y < 85; y++) {
      const row = y * W;
      for (let x = 3; x < 61; x++) {
        const idx = row + x;
        if ((flags[idx] & FLAG_SILV_MASK) !== FLAG_SILV_SAT) continue;
        const bv = b[idx];
        if (bv > SILV_B_MAX) continue;
        const av = a[idx];
        if (av * av + bv * bv > SILV_CHROMA_SQ_MAX) continue;
        const lv = L[idx];
        if (lv < SILV_L_MIN || lv > SILV_L_MAX) continue;
        sCnt++;
        if (lv >= SILV_BRIGHT_L) sBrightCnt++;
        if (lv <= SILV_DARK_L) sDarkCnt++;
        const gx = L[idx + 1] - L[idx - 1];
        const gy = L[idx + W] - L[idx - W];
        sGradSum += GRAD_HALF * Math.sqrt(gx * gx + gy * gy);
        let lb = lv | 0;
        if (lb > 99) lb = 99;
        histL[lb]++;
      }
    }
  }

  let silvFrac = 0.0;
  let silvSpan = 0.0;
  let silvBright = 0.0;
  let silvDark = 0.0;
  let silvGradL = 0.0;
  if (sCnt >= 25 && ivCnt > 0) {
    silvFrac = sCnt / ivCnt;
    silvSpan = histSpan10_95(histL, sCnt);
    silvBright = sBrightCnt / sCnt;
    silvDark = sDarkCnt / sCnt;
    silvGradL = sGradSum / sCnt;
  }

  const silverSheen =
    0.50 * smoothstep(silvBright <= silvDark ? silvBright : silvDark, 0.06, 0.26) +
    0.30 * smoothstep(silvBright, 0.12, 0.42) +
    0.20 * smoothstep(silvGradL, 3.0, 8.0);
  out.silverSheen = silverSheen;
  out.silverMetallic = clamp01(
    smoothstep(silvFrac, 0.20, 0.52) *
      smoothstep(silvSpan, 24.0, 46.0) *
      silverSheen *
      (1.0 - 0.85 * goldMetallic)
  );
}

/**
 * Classify foil/holo/reverse-holo/metallic finish on a straightened card image.
 *
 * 100% deterministic zero-weight mirror of `ml/foil_detector.py` `classify_foil()`.
 */
export function classifyFoil(rawImageData, referenceImageData = null) {
  const hasSrc = sourceToRgbBuffer(rawImageData, _srcBuf);
  const usedRef =
    referenceImageData !== null &&
    referenceImageData !== undefined &&
    sourceToRgbBuffer(referenceImageData, _refBuf);
  if (!hasSrc) {
    _srcBuf.data = null;
    _refBuf.data = null;
    return neutralResult(usedRef);
  }

  const m = extractRegionFeatures(_srcBuf, _featMain);

  const artSpecRatio = m.artLSpan / Math.max(8.0, m.borderSpec);
  const bodySpecRatio = m.bodyLSpan / Math.max(8.0, m.artLSpan);

  // 1. Warm Gold Metallic BRDF & 2. Cool/Neutral Silver Metallic BRDF
  computeGoldBrdf(m.hasGlare, m.borderSpec, _goldOut);
  const goldMetallic = _goldOut.goldMetallic;
  const goldWarmExcess = _goldOut.goldWarmExcess;

  computeSilverBrdf(INTERIOR_N - m.glareInSum, goldMetallic, _silvOut);
  const silverMetallic = _silvOut.silverMetallic;
  const silverSheen = _silvOut.silverSheen;

  // 3. Body & Art Foil Signals
  const bSpk = smoothstep(m.bodySparkle, 0.0040, 0.021);
  const bGrd = smoothstep(m.bodyGradL, 4.6, 8.4);
  const bCst = smoothstep(m.bodyChromaStd, 9.2, 19.0);
  const bSpn = smoothstep(m.bodyLSpan, 20.5, 39.0);
  const bChp = smoothstep(m.bodyChromaHP, 1.5, 3.8);
  const bRbw = smoothstep(m.bodyRainbow, 0.24, 0.56);
  const bdSh = Math.max(
    smoothstep(m.borderSpec, 36.0, 66.0),
    smoothstep(m.borderSparkle, 0.006, 0.024)
  );

  let bodyFoil =
    0.29 * bSpk +
    0.21 * bGrd +
    0.16 * bCst +
    0.15 * bSpn +
    0.07 * bChp +
    0.07 * bRbw +
    0.05 * bdSh;

  const aSpk = smoothstep(m.artSparkle, 0.0105, 0.027);
  const aSpkH = smoothstep(m.artSparkleHi, 0.0032, 0.011);
  const aCgl = smoothstep(m.artChromaGlint, 0.10, 0.34);
  const aRbw = smoothstep(m.artRainbow, 0.36, 0.78);
  const aSpec = smoothstep(artSpecRatio, 1.20, 2.60);
  let artFoil = 0.37 * aSpk + 0.23 * aSpkH + 0.14 * aCgl + 0.14 * aRbw + 0.12 * aSpec;

  // Optional clean-reference foil excess comparison (safely reuses scratch TypedArrays)
  if (usedRef) {
    const mr = extractRegionFeatures(_refBuf, _featRef);
    const exASpk = Math.max(0.0, m.artSparkle - 0.80 * mr.artSparkle);
    const exASpkH = Math.max(0.0, m.artSparkleHi - 0.80 * mr.artSparkleHi);
    const exASpan = Math.max(0.0, m.artLSpan - 0.85 * mr.artLSpan);
    const exAChp = Math.max(0.0, m.artChromaHP - 0.85 * mr.artChromaHP);
    const artRefFoil =
      0.38 * smoothstep(exASpk, 0.004, 0.019) +
      0.24 * smoothstep(exASpkH, 0.0015, 0.0085) +
      0.20 * smoothstep(exASpan, 5.0, 22.0) +
      0.18 * smoothstep(exAChp, 0.5, 2.4);

    const exBSpk = Math.max(0.0, m.bodySparkle - 0.80 * mr.bodySparkle);
    const exBSpan = Math.max(0.0, m.bodyLSpan - 0.85 * mr.bodyLSpan);
    const exBCst = Math.max(0.0, m.bodyChromaStd - 0.85 * mr.bodyChromaStd);
    const exBGrd = Math.max(0.0, m.bodyGradL - 0.85 * mr.bodyGradL);
    const bodyRefFoil =
      0.35 * smoothstep(exBSpk, 0.003, 0.018) +
      0.25 * smoothstep(exBSpan, 5.0, 22.0) +
      0.25 * smoothstep(exBCst, 2.5, 11.0) +
      0.15 * smoothstep(exBGrd, 1.0, 4.5);

    artFoil = 0.30 * artFoil + 0.70 * artRefFoil;
    bodyFoil = 0.30 * bodyFoil + 0.70 * bodyRefFoil;
  }

  // Release references to caller pixel buffers so GC can collect caller ImageData
  _srcBuf.data = null;
  _refBuf.data = null;

  // Art-box holo corroboration
  const glareCue =
    smoothstep(m.glareFrac, 0.003, 0.025) * (1.0 - smoothstep(m.glareFrac, 0.12, 0.25));
  const artCorr = usedRef
    ? 1.0
    : 0.44 +
      0.56 *
        Math.max(
          bodyFoil,
          0.65 * smoothstep(m.bodyGradL, 4.2, 6.8) +
            0.35 * smoothstep(m.bodyChromaStd, 8.0, 13.5),
          glareCue
        );
  const artHoloBranch = artFoil * artCorr;

  // Reverse holo dominance
  const bodyOverArtSpn = smoothstep(bodySpecRatio, 0.94, 1.32);
  const bodyOverArtC = smoothstep(m.bodyChromaStd / Math.max(8.0, m.artChromaStd), 0.92, 1.30);
  const bodyOverArtSpk = smoothstep(m.bodySparkle - 1.35 * m.artSparkle, 0.004, 0.026);
  const revDom = Math.max(bodyOverArtSpn, bodyOverArtC, bodyOverArtSpk);
  const fullArtGuard =
    smoothstep(m.artSparkle, 0.016, 0.030) * (1.0 - smoothstep(bodySpecRatio, 0.94, 1.20));

  const isReverse = clamp01(
    bodyFoil *
      (0.20 + 0.80 * revDom) *
      (1.0 - 0.55 * fullArtGuard) *
      (1.0 - 0.85 * goldMetallic)
  );

  const revDamp = 1.0 - 0.52 * revDom * (1.0 - fullArtGuard);
  const fullCardHolo = (0.78 * bodyFoil + 0.22 * artFoil) * revDamp;
  const stdArtHolo =
    (0.68 * artHoloBranch + 0.32 * bodyFoil) * (1.0 - 0.35 * revDom * (1.0 - fullArtGuard));
  const metallicHolo = Math.max(0.92 * goldMetallic, 0.78 * silverMetallic);
  const isHolo = clamp01(Math.max(fullCardHolo, stdArtHolo, metallicHolo));

  // Honest quality reliability gate
  const sharpQ = smoothstep(m.sharpness, 280.0, 620.0);
  const glareQ = 1.0 - smoothstep(m.glareFrac, 0.10, 0.25);
  const quality = sharpQ * glareQ;

  const mxF = isHolo >= isReverse ? isHolo : isReverse;
  let pred;
  let conf;
  if (quality < 0.42) {
    pred = 'uncertain';
    conf = clamp01(0.20 * quality);
  } else if (mxF >= 0.46) {
    if (isReverse > isHolo + 0.02 && isReverse >= 0.48) {
      pred = 'reverse-holofoil';
      conf = clamp01(quality * smoothstep(isReverse, 0.42, 0.84));
    } else {
      pred = 'holofoil';
      conf = clamp01(quality * smoothstep(isHolo, 0.42, 0.84));
    }
  } else if (mxF <= 0.30) {
    pred = 'normal';
    conf = clamp01(quality * smoothstep(0.34 - mxF, 0.04, 0.26));
  } else {
    pred = 'uncertain';
    conf = clamp01(quality * 0.22 * (1.0 - Math.abs(mxF - 0.38) / 0.10));
  }

  return {
    isHoloLikelihood: round6(isHolo),
    isReverseLikelihood: round6(isReverse),
    goldMetallicScore: round6(goldMetallic),
    silverMetallicScore: round6(silverMetallic),
    predictedFinish: pred,
    confidence: round6(conf),
    glareFraction: round6(m.glareFrac),
    diagnostics: {
      artChromaStd: round4(m.artChromaStd),
      bodyChromaStd: round4(m.bodyChromaStd),
      artSpecRatio: round4(artSpecRatio),
      bodySpecRatio: round4(bodySpecRatio),
      goldWarmExcess: round4(goldWarmExcess),
      artSparkle: round5(m.artSparkle),
      bodySparkle: round5(m.bodySparkle),
      artRainbow: round4(m.artRainbow),
      bodyRainbow: round4(m.bodyRainbow),
      borderSpec: round4(m.borderSpec),
      silverSheen: round4(silverSheen),
      sharpness: round2(m.sharpness),
      usedReference: usedRef,
    },
  };
}

/**
 * Bounded tie-breaker compatibility score in [-1.0, +1.0] against V5 FINISH_* bitmasks.
 *
 * Returns neutral `0.0` whenever `foilResult` is `'uncertain'`, confidence is zero,
 * `finishMask` is zero, or the card supports both conflicting finishes (e.g., both
 * `FINISH_HOLOFOIL` and `FINISH_NORMAL`).
 */
export function scoreFinishCompatibility(foilResult, finishMask) {
  if (!foilResult || typeof foilResult !== 'object') return 0.0;
  const mask = (finishMask | 0);
  if (mask <= 0) return 0.0;

  const pred = String(foilResult.predictedFinish || 'uncertain');
  const conf = clamp01(Number(foilResult.confidence || 0.0));
  if (pred === 'uncertain' || conf <= 0.0) return 0.0;

  const hasNormal = (mask & FINISH_NORMAL) !== 0;
  const hasHolo = (mask & (FINISH_HOLOFOIL | FINISH_FULL_ART_OR_ULTRA)) !== 0;
  const hasReverse = (mask & FINISH_REVERSE_HOLOFOIL) !== 0;
  const hasFullArt = (mask & FINISH_FULL_ART_OR_ULTRA) !== 0;

  let score = 0.0;
  if (pred === 'holofoil') {
    if (hasHolo && hasNormal) return 0.0;
    if (hasHolo && !hasNormal) score = conf;
    else if (!hasHolo && hasNormal) score = hasReverse ? -0.65 * conf : -conf;
    else if (hasReverse) score = -0.35 * conf;
  } else if (pred === 'normal') {
    if (hasNormal && hasHolo) return 0.0;
    if (hasNormal && !hasHolo) score = conf;
    else if (hasHolo && !hasNormal) score = -conf;
  } else if (pred === 'reverse-holofoil') {
    if (hasReverse) {
      score = (!hasNormal && !hasHolo) ? conf : 0.75 * conf;
    } else if (hasFullArt) {
      score = -0.45 * conf;
    } else if (hasNormal || hasHolo) {
      score = -0.85 * conf;
    }
  }

  if (score > 1.0) score = 1.0;
  else if (score < -1.0) score = -1.0;
  return round6(score);
}
