/**
 * Browser-side image quality assessment & gentle, non-destructive restoration (pure ES6, zero-build).
 *
 * 100% dual-parity mirror of ml/enhance.py:
 *   - measureImageQuality(canvas)
 *   - enhanceForRecognition(canvas, quality = null, options = {})
 *   - enhanceStripForOcr(canvas, invert = false)
 *   - fuseBurstFrames(frames, metricsList = null, options = {})
 *
 * Performance architecture:
 *   - Persistent internal scratch canvases (all acquired with { willReadFrequently: true })
 *     and grow-only typed-array scratch pools avoid per-call allocation & GC churn while
 *     never aliasing caller-returned canvases or ImageData.
 *   - Precomputed glare soft-knee LUTs & reusable 256-entry Uint32Array/Uint8Array/Float32Array
 *     histograms/LUTs turn exposure, white-balance, and glare clamping into single-pass lookups.
 */

export const QUALITY_THRESHOLDS = Object.freeze({
  maxMeasureSide: 512,
  blurryScoreMax: 48.0,
  severelyBlurryScoreMax: 26.0,
  darkBrightnessMax: 68.0,
  heavyGlareRatioMin: 0.04,
  glarePixelMin: 244,
  glareKneeStart: 232.0,
  glareKneeCeiling: 240.0,
  castDiffMin: 65.0,
  castMinP99Max: 155.0,
  goldP99RMin: 195.0,
  goldP99GMin: 165.0,
  goldP99BMax: 155.0,
  goldWarmExcessMin: 28.0,
});

// Exact white-noise variance transfer factors (matches ml/enhance.py verbatim)
const NOISE_C_RAW = 20.0;
const NOISE_C_SM = 0.408;
const NOISE_C_TEN = 0.344;
const NOISE_RATIO_GUARD = 10.0;
const NOISE_DENOM = NOISE_C_RAW - NOISE_RATIO_GUARD * NOISE_C_SM;

// Hoisted log-scale sharpness calibration constants
const LOG1P_LAP_LO = Math.log1p(1.2);
const LOG1P_LAP_SPAN = Math.log1p(140.0) - LOG1P_LAP_LO;
const LOG1P_TEN_LO = Math.log1p(20.0);
const LOG1P_TEN_SPAN = Math.log1p(450.0) - LOG1P_TEN_LO;

// Hoisted glare & arithmetic constants (powers-of-2 reciprocals are bit-exact in IEEE-754)
const GLARE_PIXEL_MIN = QUALITY_THRESHOLDS.glarePixelMin;
const GLARE_KNEE_START = QUALITY_THRESHOLDS.glareKneeStart;
const GLARE_KNEE_SPAN = QUALITY_THRESHOLDS.glareKneeCeiling - GLARE_KNEE_START; // 8.0
const INV_GLARE_KNEE_SPAN = 1.0 / GLARE_KNEE_SPAN; // 0.125 (exact)
const INV_16 = 1.0 / 16.0; // 0.0625 (exact)
const INV_3 = 1.0 / 3.0;

// Precomputed 256-entry glare soft-knee LUTs (float32 for chained math / deblur, uint8 for direct remap)
const GLARE_KNEE_LUT_F32 = new Float32Array(256);
const GLARE_KNEE_LUT_U8 = new Uint8Array(256);
for (let v = 0; v < 256; v++) {
  const kv = v <= GLARE_KNEE_START
    ? v
    : GLARE_KNEE_START + GLARE_KNEE_SPAN * (1.0 - Math.exp(-(v - GLARE_KNEE_START) * INV_GLARE_KNEE_SPAN));
  GLARE_KNEE_LUT_F32[v] = kv;
  const rounded = Math.round(GLARE_KNEE_LUT_F32[v]);
  GLARE_KNEE_LUT_U8[v] = rounded < 0 ? 0 : (rounded > 255 ? 255 : rounded);
}

// Persistent internal scratch canvases (never returned to callers; always willReadFrequently: true)
const _scratchCanvases = {
  measure: { canvas: null, ctx: null },
  src: { canvas: null, ctx: null },
};

function getScratchCanvasSlot(slotName, w, h) {
  const slot = _scratchCanvases[slotName];
  const cw = Math.max(1, w);
  const ch = Math.max(1, h);
  if (!slot.canvas) {
    slot.canvas = document.createElement('canvas');
    slot.canvas.width = cw;
    slot.canvas.height = ch;
    slot.ctx = slot.canvas.getContext('2d', { willReadFrequently: true });
  } else if (slot.canvas.width !== cw || slot.canvas.height !== ch) {
    slot.canvas.width = cw;
    slot.canvas.height = ch;
  } else {
    slot.ctx.clearRect(0, 0, cw, ch);
  }
  return slot;
}

function createOwnedCanvas(w, h) {
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, w);
  canvas.height = Math.max(1, h);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  return { canvas, ctx };
}

function isCanvasLike(source) {
  if (typeof HTMLCanvasElement !== 'undefined' && source instanceof HTMLCanvasElement) {
    return true;
  }
  return Boolean(source && typeof source.getContext === 'function' && typeof source.width === 'number');
}

function toOwnedSourceCanvas(source) {
  if (isCanvasLike(source)) {
    return source;
  }
  const w = source?.naturalWidth || source?.videoWidth || source?.width || 0;
  const h = source?.naturalHeight || source?.videoHeight || source?.height || 0;
  const { canvas, ctx } = createOwnedCanvas(w, h);
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

// Grow-only named typed-array scratch pools returning exact-length views (zero per-call GC churn)
const _f32Pool = Object.create(null);
const _f64Pool = Object.create(null);
const _u8Pool = Object.create(null);
const _i32Pool = Object.create(null);

function getF32(name, len) {
  let buf = _f32Pool[name];
  if (!buf || buf.length < len) {
    buf = new Float32Array(len);
    _f32Pool[name] = buf;
  }
  return buf.length === len ? buf : buf.subarray(0, len);
}

function getF64(name, len) {
  let buf = _f64Pool[name];
  if (!buf || buf.length < len) {
    buf = new Float64Array(len);
    _f64Pool[name] = buf;
  }
  return buf.length === len ? buf : buf.subarray(0, len);
}

function getU8(name, len) {
  let buf = _u8Pool[name];
  if (!buf || buf.length < len) {
    buf = new Uint8Array(len);
    _u8Pool[name] = buf;
  }
  return buf.length === len ? buf : buf.subarray(0, len);
}

function getI32(name, len) {
  let buf = _i32Pool[name];
  if (!buf || buf.length < len) {
    buf = new Int32Array(len);
    _i32Pool[name] = buf;
  }
  return buf.length === len ? buf : buf.subarray(0, len);
}

// Persistent 256-bin histograms, percentile scratch output, and per-channel enhancement LUTs
const _histR = new Uint32Array(256);
const _histG = new Uint32Array(256);
const _histB = new Uint32Array(256);
const _hist1 = new Uint32Array(256);
const _pctOut = new Float64Array(3); // [lo, hi, sum]

const _lutRF32 = new Float32Array(256);
const _lutGF32 = new Float32Array(256);
const _lutBF32 = new Float32Array(256);
const _lutRU8 = new Uint8Array(256);
const _lutGU8 = new Uint8Array(256);
const _lutBU8 = new Uint8Array(256);

function boxBlur3HorizInto(arr, w, h, tmp) {
  if (w <= 0 || h <= 0) return;
  if (w === 1) {
    for (let y = 0; y < h; y++) tmp[y] = arr[y];
    return;
  }
  const wM1 = w - 1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    const rowEnd = row + wM1;
    let a = arr[row];
    let b = arr[row + 1];
    tmp[row] = 0.25 * a + 0.5 * a + 0.25 * b;
    for (let i = row + 1; i < rowEnd; i++) {
      const c = arr[i + 1];
      tmp[i] = 0.25 * a + 0.5 * b + 0.25 * c;
      a = b;
      b = c;
    }
    tmp[rowEnd] = 0.25 * a + 0.5 * b + 0.25 * b;
  }
}

function boxBlur3FloatInto(arr, w, h, tmpKey, outKey) {
  const n = w * h;
  const tmp = getF32(tmpKey, n);
  const out = getF32(outKey, n);
  boxBlur3HorizInto(arr, w, h, tmp);
  for (let y = 0; y < h; y++) {
    const ym = (y > 0 ? y - 1 : 0) * w;
    const yc = y * w;
    const yp = (y + 1 < h ? y + 1 : h - 1) * w;
    for (let x = 0; x < w; x++) {
      out[yc + x] = 0.25 * tmp[ym + x] + 0.5 * tmp[yc + x] + 0.25 * tmp[yp + x];
    }
  }
  return out;
}

function unsharpMask3FloatInPlace(arr, w, h, amount, tmpKey) {
  const n = w * h;
  if (n <= 0) return;
  const tmp = getF32(tmpKey, n);
  boxBlur3HorizInto(arr, w, h, tmp);
  for (let y = 0; y < h; y++) {
    const ym = (y > 0 ? y - 1 : 0) * w;
    const yc = y * w;
    const yp = (y + 1 < h ? y + 1 : h - 1) * w;
    for (let x = 0; x < w; x++) {
      const idx = yc + x;
      const bVal = Math.fround(0.25 * tmp[ym + x] + 0.5 * tmp[yc + x] + 0.25 * tmp[yp + x]);
      const v = arr[idx];
      arr[idx] = v + amount * (v - bVal);
    }
  }
}

function histPercentilesAndSumInto(hist, pixelCount, lowPct, highPct, out) {
  const lowTarget = (lowPct / 100) * pixelCount;
  const highTarget = (highPct / 100) * pixelCount;
  let acc = 0;
  let lo = 0;
  let hi = 255;
  let foundLo = false;
  let foundHi = false;
  let sum = 0;
  for (let i = 0; i < 256; i++) {
    const c = hist[i];
    sum += i * c;
    acc += c;
    if (!foundLo && acc >= lowTarget) {
      lo = i;
      foundLo = true;
    }
    if (!foundHi && acc >= highTarget) {
      hi = i;
      foundHi = true;
    }
  }
  out[0] = lo;
  out[1] = hi;
  out[2] = sum;
}

function histPercentilesInto(hist, pixelCount, lowPct, highPct, out) {
  if (pixelCount <= 0) {
    out[0] = 0;
    out[1] = 255;
    return;
  }
  const lowTarget = (lowPct / 100) * pixelCount;
  const highTarget = (highPct / 100) * pixelCount;
  let acc = 0;
  let lo = 0;
  let hi = 255;
  let foundLo = false;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (!foundLo && acc >= lowTarget) {
      lo = i;
      foundLo = true;
    }
    if (acc >= highTarget) {
      hi = i;
      break;
    }
  }
  out[0] = lo;
  out[1] = hi;
}

function buildAdvice(isSeverelyBlurry, isBlurry, hasHeavyGlare, isDark) {
  if (isSeverelyBlurry) return 'Too blurry — pull card back 2–4 inches & hold steady';
  if (isBlurry) return 'Slightly blurry — hold steady or tap to focus';
  if (hasHeavyGlare) return 'Heavy glare — tilt card 10–15° away from light';
  if (isDark) return 'Too dark — move to brighter light or turn on flash';
  return '';
}

function measureQualityFromRgba(rgba, w, h) {
  const n = w * h;
  if (w < 4 || h < 4 || n <= 0) {
    return {
      sharpness: 0,
      sharpnessScore: 0,
      tenengrad: 0,
      glareRatio: 0,
      brightness: 0,
      isBlurry: true,
      isSeverelyBlurry: true,
      isDark: true,
      hasHeavyGlare: false,
      advice: buildAdvice(true, true, false, true),
    };
  }

  const luma = getF32('mqLuma', n);
  const glareThr = GLARE_PIXEL_MIN;
  let glareCount = 0;
  let lumaSum = 0;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    const lv = 0.299 * r + 0.587 * g + 0.114 * b;
    luma[i] = lv;
    lumaSum += lv;
    glareCount += ((glareThr - r) & (glareThr - g) & (glareThr - b)) >>> 31;
  }

  const yEnd = h - 1;
  const xEnd = w - 1;
  const innerCount = (w - 2) * (h - 2);

  // 1. Raw 4-neighbor Laplacian variance (sliding horizontal registers)
  let lapSum = 0;
  let lapSqSum = 0;
  for (let y = 1; y < yEnd; y++) {
    const row = y * w;
    const rowEnd = row + xEnd;
    let left = luma[row];
    let center = luma[row + 1];
    for (let idx = row + 1; idx < rowEnd; idx++) {
      const right = luma[idx + 1];
      const lap = -4 * center + luma[idx - w] + luma[idx + w] + left + right;
      lapSum += lap;
      lapSqSum += lap * lap;
      left = center;
      center = right;
    }
  }
  const lapMean = lapSum / innerCount;
  const lapVar = Math.max(0, lapSqSum / innerCount - lapMean * lapMean);

  // 2. 3x3 smoothed Laplacian + Sobel Tenengrad (3x3 sliding window: 3 loads/px vs 17)
  const lumaS = boxBlur3FloatInto(luma, w, h, 'mqBlurTmp', 'mqBlurOut');
  let lapSSum = 0;
  let lapSSqSum = 0;
  let tenSum = 0;
  for (let y = 1; y < yEnd; y++) {
    const ym = (y - 1) * w;
    const yc = y * w;
    const yp = (y + 1) * w;
    let tl = lumaS[ym];
    let tc = lumaS[ym + 1];
    let ml = lumaS[yc];
    let mc = lumaS[yc + 1];
    let bl = lumaS[yp];
    let bc = lumaS[yp + 1];
    for (let x = 1; x < xEnd; x++) {
      const xp = x + 1;
      const tr = lumaS[ym + xp];
      const mr = lumaS[yc + xp];
      const br = lumaS[yp + xp];

      const lapS = -4 * mc + tc + bc + ml + mr;
      lapSSum += lapS;
      lapSSqSum += lapS * lapS;

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      tenSum += (gx * gx + gy * gy) * INV_16;

      tl = tc;
      tc = tr;
      ml = mc;
      mc = mr;
      bl = bc;
      bc = br;
    }
  }
  const lapSMean = lapSSum / innerCount;
  const lapSVar = Math.max(0, lapSSqSum / innerCount - lapSMean * lapSMean);
  const tenRaw = tenSum / innerCount;

  // 3. White sensor-noise floor subtraction
  const noiseVar = Math.max(0, (lapVar - NOISE_RATIO_GUARD * lapSVar) / NOISE_DENOM);
  const lapClean = Math.max(0, lapSVar - NOISE_C_SM * noiseVar);
  const tenClean = Math.max(0, tenRaw - NOISE_C_TEN * noiseVar);

  // 4. Calibrated 0..100 sharpnessScore
  let lapSub = (100.0 * (Math.log1p(lapClean) - LOG1P_LAP_LO)) / LOG1P_LAP_SPAN;
  if (lapSub < 0) lapSub = 0;
  else if (lapSub > 100) lapSub = 100;
  let tenSub = (100.0 * (Math.log1p(tenClean) - LOG1P_TEN_LO)) / LOG1P_TEN_SPAN;
  if (tenSub < 0) tenSub = 0;
  else if (tenSub > 100) tenSub = 100;

  const lapEff = Math.min(lapSub, tenSub + 10.0);
  let sharpnessScore = 0.72 * lapEff + 0.28 * tenSub;
  if (sharpnessScore < 0) sharpnessScore = 0;
  else if (sharpnessScore > 100) sharpnessScore = 100;

  const glareRatio = glareCount / n;
  const brightness = lumaSum / n;

  const isSeverelyBlurry = sharpnessScore < QUALITY_THRESHOLDS.severelyBlurryScoreMax;
  const isBlurry = sharpnessScore < QUALITY_THRESHOLDS.blurryScoreMax;
  const isDark = brightness < QUALITY_THRESHOLDS.darkBrightnessMax;
  const hasHeavyGlare = glareRatio > QUALITY_THRESHOLDS.heavyGlareRatioMin;

  return {
    sharpness: Math.round(lapVar * 100) / 100,
    sharpnessScore: Math.round(sharpnessScore * 10) / 10,
    tenengrad: Math.round(tenClean * 100) / 100,
    glareRatio: Math.round(glareRatio * 10000) / 10000,
    brightness: Math.round(brightness * 10) / 10,
    isBlurry,
    isSeverelyBlurry,
    isDark,
    hasHeavyGlare,
    advice: buildAdvice(isSeverelyBlurry, isBlurry, hasHeavyGlare, isDark),
  };
}

/**
 * Measure sharpness, Tenengrad, specular glare ratio, and brightness of a canvas or ImageData.
 * @param {HTMLCanvasElement|HTMLImageElement|ImageBitmap|HTMLVideoElement|ImageData} source
 * @returns {{
 *   sharpness: number, sharpnessScore: number, tenengrad: number,
 *   glareRatio: number, brightness: number,
 *   isBlurry: boolean, isSeverelyBlurry: boolean, isDark: boolean, hasHeavyGlare: boolean,
 *   advice: string
 * }}
 */
export function measureImageQuality(source) {
  // Fast path if caller passed raw ImageData / { data, width, height }
  if (source && source.data && typeof source.width === 'number' && typeof source.height === 'number') {
    return measureQualityFromRgba(source.data, source.width, source.height);
  }

  const maxSide = QUALITY_THRESHOLDS.maxMeasureSide;
  if (isCanvasLike(source)) {
    const w = source.width;
    const h = source.height;
    const scale = Math.min(1, maxSide / Math.max(w, h, 1));
    if (scale < 1) {
      const rw = Math.max(16, Math.round(w * scale));
      const rh = Math.max(16, Math.round(h * scale));
      const { ctx: wctx } = getScratchCanvasSlot('measure', rw, rh);
      wctx.imageSmoothingEnabled = true;
      wctx.imageSmoothingQuality = 'medium';
      wctx.drawImage(source, 0, 0, rw, rh);
      const rgba = wctx.getImageData(0, 0, rw, rh).data;
      return measureQualityFromRgba(rgba, rw, rh);
    }
    const rgba = source
      .getContext('2d', { willReadFrequently: true })
      .getImageData(0, 0, w, h).data;
    return measureQualityFromRgba(rgba, w, h);
  }

  const w = Math.max(1, source?.naturalWidth || source?.videoWidth || source?.width || 0);
  const h = Math.max(1, source?.naturalHeight || source?.videoHeight || source?.height || 0);
  const scale = Math.min(1, maxSide / Math.max(w, h, 1));
  const rw = scale < 1 ? Math.max(16, Math.round(w * scale)) : w;
  const rh = scale < 1 ? Math.max(16, Math.round(h * scale)) : h;
  const { ctx: wctx } = getScratchCanvasSlot('measure', rw, rh);
  if (scale < 1) {
    wctx.imageSmoothingEnabled = true;
    wctx.imageSmoothingQuality = 'medium';
  }
  wctx.drawImage(source, 0, 0, rw, rh);
  const rgba = wctx.getImageData(0, 0, rw, rh).data;
  return measureQualityFromRgba(rgba, rw, rh);
}

function applyGlareSoftKneeValue(v) {
  if (v <= GLARE_KNEE_START) return v;
  return GLARE_KNEE_START + GLARE_KNEE_SPAN * (1.0 - Math.exp(-(v - GLARE_KNEE_START) * INV_GLARE_KNEE_SPAN));
}

function buildEnhanceChannelLut(p1, span, alpha, invAlpha, needGlare, lutF32, lutU8) {
  for (let v = 0; v < 256; v++) {
    const v0 = needGlare ? GLARE_KNEE_LUT_F32[v] : v;
    let nr = (v0 - p1) / span;
    if (nr < 0) nr = 0;
    else if (nr > 1) nr = 1;
    let rv = invAlpha * v0 + alpha * (4.0 + nr * 244.0);
    if (needGlare) {
      rv = applyGlareSoftKneeValue(rv);
    }
    lutF32[v] = rv;
    if (lutU8) {
      const rounded = Math.round(lutF32[v]);
      lutU8[v] = rounded < 0 ? 0 : (rounded > 255 ? 255 : rounded);
    }
  }
}

/**
 * Gentle, non-destructive restoration ONLY when needed (glare clamping, dim-room / color-cast lift).
 * Crisp, well-lit cards are returned unmodified so DINOv2 embeddings are never distorted.
 *
 * @param {HTMLCanvasElement|HTMLImageElement|ImageBitmap} source
 * @param {object|null} [quality=null]
 * @param {{ deblurMild?: boolean }|boolean} [options={}]
 * @returns {HTMLCanvasElement}
 */
export function enhanceForRecognition(source, quality = null, options = {}) {
  const deblurMild = typeof options === 'boolean' ? options : Boolean(options?.deblurMild);

  let srcCanvas;
  let srcCtx;
  let fromScratch = false;
  if (isCanvasLike(source)) {
    srcCanvas = source;
    srcCtx = srcCanvas.getContext('2d', { willReadFrequently: true });
  } else {
    const sw = Math.max(1, source?.naturalWidth || source?.videoWidth || source?.width || 0);
    const sh = Math.max(1, source?.naturalHeight || source?.videoHeight || source?.height || 0);
    const slot = getScratchCanvasSlot('src', sw, sh);
    slot.ctx.drawImage(source, 0, 0, sw, sh);
    srcCanvas = slot.canvas;
    srcCtx = slot.ctx;
    fromScratch = true;
  }

  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const n = w * h;
  const imgData = srcCtx.getImageData(0, 0, w, h);
  const d = imgData.data;

  // Reuse already-read RGBA when unscaled quality measurement matches maxMeasureSide
  const q = quality || (
    Math.max(w, h) <= QUALITY_THRESHOLDS.maxMeasureSide
      ? measureQualityFromRgba(d, w, h)
      : measureImageQuality(srcCanvas)
  );

  const needGlare = Boolean(q.hasHeavyGlare || (q.glareRatio ?? 0) > QUALITY_THRESHOLDS.heavyGlareRatioMin);
  const needDark = Boolean(q.isDark || (q.brightness ?? 128) < QUALITY_THRESHOLDS.darkBrightnessMax);

  // Single-pass RGB histogram (replaces 3 separate channel scans + separate mean sum scan)
  _histR.fill(0);
  _histG.fill(0);
  _histB.fill(0);
  const byteLen = n << 2;
  for (let p = 0; p < byteLen; p += 4) {
    _histR[d[p]]++;
    _histG[d[p + 1]]++;
    _histB[d[p + 2]]++;
  }

  histPercentilesAndSumInto(_histR, n, 1, 99, _pctOut);
  const p1R = _pctOut[0];
  const p99R = _pctOut[1];
  const sumR = _pctOut[2];

  histPercentilesAndSumInto(_histG, n, 1, 99, _pctOut);
  const p1G = _pctOut[0];
  const p99G = _pctOut[1];
  const sumG = _pctOut[2];

  histPercentilesAndSumInto(_histB, n, 1, 99, _pctOut);
  const p1B = _pctOut[0];
  const p99B = _pctOut[1];
  const sumB = _pctOut[2];

  const castDiff = Math.abs(p99R - p99B);
  const minP99 = Math.min(p99R, p99G, p99B);
  const rawNeedCast =
    castDiff >= QUALITY_THRESHOLDS.castDiffMin &&
    minP99 <= QUALITY_THRESHOLDS.castMinP99Max;

  // Gold/Yellow/Metallic guard: genuine warm gold/yellow card stock has high R & G
  // highlights with low B and strong warm excess ((R+G)/2 - B); do NOT stretch B toward silver!
  const warmExcess = n > 0 ? (((sumR + sumG) * 0.5 - sumB) / n) : 0.0;
  const isGoldPalette =
    p99R >= QUALITY_THRESHOLDS.goldP99RMin &&
    p99G >= QUALITY_THRESHOLDS.goldP99GMin &&
    p99B < QUALITY_THRESHOLDS.goldP99BMax &&
    warmExcess > QUALITY_THRESHOLDS.goldWarmExcessMin;
  const needCast = rawNeedCast && !isGoldPalette;

  if (!needGlare && !needDark && !needCast && !deblurMild) {
    if (!fromScratch) {
      return srcCanvas;
    }
    const { canvas: outCanvas, ctx: outCtx } = createOwnedCanvas(w, h);
    outCtx.putImageData(imgData, 0, 0);
    return outCanvas;
  }

  // Fast single-pass Uint8 LUT path for default recognition mode (no unsharp mask)
  if (!deblurMild) {
    if (!needDark && !needCast) {
      // Glare clamping only -> precomputed module-level LUT
      const lut = GLARE_KNEE_LUT_U8;
      for (let p = 0; p < byteLen; p += 4) {
        d[p] = lut[d[p]];
        d[p + 1] = lut[d[p + 1]];
        d[p + 2] = lut[d[p + 2]];
        d[p + 3] = 255;
      }
    } else {
      const alpha = needDark ? 0.50 : 0.38;
      const invAlpha = 1.0 - alpha;

      if (needCast) {
        buildEnhanceChannelLut(p1R, Math.max(40.0, p99R - p1R), alpha, invAlpha, needGlare, _lutRF32, _lutRU8);
        buildEnhanceChannelLut(p1G, Math.max(40.0, p99G - p1G), alpha, invAlpha, needGlare, _lutGF32, _lutGU8);
        buildEnhanceChannelLut(p1B, Math.max(40.0, p99B - p1B), alpha, invAlpha, needGlare, _lutBF32, _lutBU8);
        for (let p = 0; p < byteLen; p += 4) {
          d[p] = _lutRU8[d[p]];
          d[p + 1] = _lutGU8[d[p + 1]];
          d[p + 2] = _lutBU8[d[p + 2]];
          d[p + 3] = 255;
        }
      } else {
        const uLo = Math.min(p1R, p1G, p1B);
        const uHi = Math.max(p99R, p99G, p99B);
        buildEnhanceChannelLut(uLo, Math.max(40.0, uHi - uLo), alpha, invAlpha, needGlare, _lutRF32, _lutRU8);
        for (let p = 0; p < byteLen; p += 4) {
          d[p] = _lutRU8[d[p]];
          d[p + 1] = _lutRU8[d[p + 1]];
          d[p + 2] = _lutRU8[d[p + 2]];
          d[p + 3] = 255;
        }
      }
    }

    const { canvas: outCanvas, ctx: outCtx } = createOwnedCanvas(w, h);
    outCtx.putImageData(imgData, 0, 0);
    return outCanvas;
  }

  // Mild unsharp mask path (OCR strips only; never default for DINOv2)
  const rArr = getF32('enhR', n);
  const gArr = getF32('enhG', n);
  const bArr = getF32('enhB', n);

  if (!needGlare && !needDark && !needCast) {
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      rArr[i] = d[p];
      gArr[i] = d[p + 1];
      bArr[i] = d[p + 2];
    }
  } else if (!needDark && !needCast) {
    const lut = GLARE_KNEE_LUT_F32;
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      rArr[i] = lut[d[p]];
      gArr[i] = lut[d[p + 1]];
      bArr[i] = lut[d[p + 2]];
    }
  } else {
    const alpha = needDark ? 0.50 : 0.38;
    const invAlpha = 1.0 - alpha;

    if (needCast) {
      buildEnhanceChannelLut(p1R, Math.max(40.0, p99R - p1R), alpha, invAlpha, needGlare, _lutRF32, null);
      buildEnhanceChannelLut(p1G, Math.max(40.0, p99G - p1G), alpha, invAlpha, needGlare, _lutGF32, null);
      buildEnhanceChannelLut(p1B, Math.max(40.0, p99B - p1B), alpha, invAlpha, needGlare, _lutBF32, null);
      for (let i = 0, p = 0; i < n; i++, p += 4) {
        rArr[i] = _lutRF32[d[p]];
        gArr[i] = _lutGF32[d[p + 1]];
        bArr[i] = _lutBF32[d[p + 2]];
      }
    } else {
      const uLo = Math.min(p1R, p1G, p1B);
      const uHi = Math.max(p99R, p99G, p99B);
      buildEnhanceChannelLut(uLo, Math.max(40.0, uHi - uLo), alpha, invAlpha, needGlare, _lutRF32, null);
      for (let i = 0, p = 0; i < n; i++, p += 4) {
        rArr[i] = _lutRF32[d[p]];
        gArr[i] = _lutRF32[d[p + 1]];
        bArr[i] = _lutRF32[d[p + 2]];
      }
    }
  }

  unsharpMask3FloatInPlace(rArr, w, h, 0.70, 'blurTmp');
  unsharpMask3FloatInPlace(gArr, w, h, 0.70, 'blurTmp');
  unsharpMask3FloatInPlace(bArr, w, h, 0.70, 'blurTmp');

  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const rv = Math.round(rArr[i]);
    const gv = Math.round(gArr[i]);
    const bv = Math.round(bArr[i]);
    d[p] = rv < 0 ? 0 : (rv > 255 ? 255 : rv);
    d[p + 1] = gv < 0 ? 0 : (gv > 255 ? 255 : gv);
    d[p + 2] = bv < 0 ? 0 : (bv > 255 ? 255 : bv);
    d[p + 3] = 255;
  }

  const { canvas: outCanvas, ctx: outCtx } = createOwnedCanvas(w, h);
  outCtx.putImageData(imgData, 0, 0);
  return outCanvas;
}

/**
 * Enhance a cropped OCR strip via 2%..98% percentile stretch + gentle unsharp mask + optional invert.
 * Replaces fragile min..max stretching for crisp light-on-dark EX/V/GX serial text.
 *
 * @param {HTMLCanvasElement|HTMLImageElement|ImageBitmap} source
 * @param {boolean} [invert=false]
 * @returns {HTMLCanvasElement}
 */
export function enhanceStripForOcr(source, invert = false) {
  let srcCanvas;
  let srcCtx;
  if (isCanvasLike(source)) {
    srcCanvas = source;
    srcCtx = srcCanvas.getContext('2d', { willReadFrequently: true });
  } else {
    const sw = Math.max(1, source?.naturalWidth || source?.videoWidth || source?.width || 0);
    const sh = Math.max(1, source?.naturalHeight || source?.videoHeight || source?.height || 0);
    const slot = getScratchCanvasSlot('src', sw, sh);
    slot.ctx.drawImage(source, 0, 0, sw, sh);
    srcCanvas = slot.canvas;
    srcCtx = slot.ctx;
  }

  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const n = w * h;
  const imgData = srcCtx.getImageData(0, 0, w, h);
  const d = imgData.data;

  // Compute luma + accumulate 256-bin histogram directly in one pass (no intermediate Uint8Array)
  const luma = getF32('ocrLuma', n);
  _hist1.fill(0);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const lv = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
    luma[i] = lv;
    const bin = Math.round(lv);
    _hist1[bin < 0 ? 0 : (bin > 255 ? 255 : bin)]++;
  }

  histPercentilesInto(_hist1, n, 2, 98, _pctOut);
  const p2 = _pctOut[0];
  const p98 = _pctOut[1];
  const span = Math.max(16.0, p98 - p2);
  const invSpan = 255.0 / span;

  // Stretch in-place inside pooled luma buffer
  for (let i = 0; i < n; i++) {
    const s = (luma[i] - p2) * invSpan;
    luma[i] = s < 0 ? 0 : (s > 255 ? 255 : s);
  }

  // Horizontal blur pass into scratch tmp, then fuse vertical blur + unsharp + invert + RGBA write
  const tmp = getF32('blurTmp', n);
  boxBlur3HorizInto(luma, w, h, tmp);

  for (let y = 0; y < h; y++) {
    const ym = (y > 0 ? y - 1 : 0) * w;
    const yc = y * w;
    const yp = (y + 1 < h ? y + 1 : h - 1) * w;
    for (let x = 0; x < w; x++) {
      const idx = yc + x;
      const s = luma[idx];
      const bVal = Math.fround(0.25 * tmp[ym + x] + 0.5 * tmp[yc + x] + 0.25 * tmp[yp + x]);
      let v = s + 0.65 * (s - bVal);
      if (v < 0) v = 0;
      else if (v > 255) v = 255;
      if (invert) v = 255 - v;
      const vi = Math.round(v);
      const p = idx << 2;
      d[p] = vi;
      d[p + 1] = vi;
      d[p + 2] = vi;
      d[p + 3] = 255;
    }
  }

  const { canvas: outCanvas, ctx: outCtx } = createOwnedCanvas(w, h);
  outCtx.putImageData(imgData, 0, 0);
  return outCanvas;
}

// Deterministic multi-frame sub-pixel burst stacking defaults (matches ml/enhance.py verbatim)
export const BURST_FUSION_DEFAULTS = Object.freeze({
  maxFrames: 4,
  maxShiftPx: 10,
  minNcc: 0.72,
  maxOutW: 640,
  maxOutLong: 980,
  glareThresh: 242.0,
  outlierMadMult: 2.5,
  deconvAmount: 0.30,
});

function burstFrameScore(m) {
  const sharp = Number(m?.sharpness) || 0;
  const ten = Number(m?.tenengrad) || 0;
  const glare = Number(m?.glareRatio) || 0;
  return (sharp + 0.5 * ten) * Math.max(0.2, 1.0 - 2.0 * glare);
}

function rgbaRoiToLumaFloat64Into(rgba, w, rx0, ry0, rw, rh, out) {
  for (let y = 0; y < rh; y++) {
    let p = ((ry0 + y) * w + rx0) << 2;
    let dst = y * rw;
    const dstEnd = dst + rw;
    for (; dst < dstEnd; dst++, p += 4) {
      out[dst] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
    }
  }
  return out;
}

function alignTranslationNcc(
  refZm, refNorm, refZmC, refNormC, cw, ch, supLuma, w, px0, py0, patchW, patchH, maxShiftPx, searchPad
) {
  const nPix = patchW * patchH;
  const nPixC = cw * ch;
  const stride = 2 * searchPad + 1;
  const cacheSize = stride * stride;
  const cacheVal = getF64('bfNccVal', cacheSize);
  const cacheHit = getU8('bfNccHit', cacheSize);
  cacheHit.fill(0);

  const evalNccCoarse = (dxI, dyI) => {
    let sumF = 0;
    let sumF2 = 0;
    let sumRF = 0;
    const xBase = px0 + dxI;
    const yBase = py0 + dyI;
    for (let cy = 0; cy < ch; cy++) {
      let rIdx = cy * cw;
      const rEnd = rIdx + cw;
      for (let fIdx = (yBase + (cy << 1)) * w + xBase; rIdx < rEnd; rIdx++, fIdx += 2) {
        const fv = supLuma[fIdx];
        sumF += fv;
        sumF2 += fv * fv;
        sumRF += refZmC[rIdx] * fv;
      }
    }
    const varF = Math.max(0, sumF2 - (sumF * sumF) / nPixC);
    const denom = refNormC * Math.sqrt(varF);
    return denom > 1e-6 ? sumRF / denom : 0;
  };

  const evalNcc = (dxI, dyI) => {
    const ci = (dyI + searchPad) * stride + (dxI + searchPad);
    if (cacheHit[ci]) return cacheVal[ci];
    let sumF = 0;
    let sumF2 = 0;
    let sumRF = 0;
    const xBase = px0 + dxI;
    const yBase = py0 + dyI;
    for (let y = 0; y < patchH; y++) {
      let rIdx = y * patchW;
      const rEnd = rIdx + patchW;
      for (let fIdx = (yBase + y) * w + xBase; rIdx < rEnd; rIdx++, fIdx++) {
        const fv = supLuma[fIdx];
        sumF += fv;
        sumF2 += fv * fv;
        sumRF += refZm[rIdx] * fv;
      }
    }
    const varF = Math.max(0, sumF2 - (sumF * sumF) / nPix);
    const denom = refNorm * Math.sqrt(varF);
    const val = denom > 1e-6 ? sumRF / denom : 0;
    cacheHit[ci] = 1;
    cacheVal[ci] = val;
    return val;
  };

  // 1. Coarse pass: [-maxShiftPx..+maxShiftPx] step 2 (stride-2 patch, 4x faster)
  let bestDx = 0;
  let bestDy = 0;
  let bestC = -2.0;
  for (let dyI = -maxShiftPx; dyI <= maxShiftPx; dyI += 2) {
    for (let dxI = -maxShiftPx; dxI <= maxShiftPx; dxI += 2) {
      const c = evalNccCoarse(dxI, dyI);
      if (c > bestC) {
        bestC = c;
        bestDx = dxI;
        bestDy = dyI;
      }
    }
  }

  // 2. Fine integer pass: +-2 px around coarse peak, step 1 (full stride-1 patch)
  const cdx = bestDx;
  const cdy = bestDy;
  const yLo = Math.max(-searchPad, cdy - 2);
  const yHi = Math.min(searchPad, cdy + 2);
  const xLo = Math.max(-searchPad, cdx - 2);
  const xHi = Math.min(searchPad, cdx + 2);
  let bestNcc = -2.0;
  for (let dyI = yLo; dyI <= yHi; dyI++) {
    for (let dxI = xLo; dxI <= xHi; dxI++) {
      const c = evalNcc(dxI, dyI);
      if (c > bestNcc) {
        bestNcc = c;
        bestDx = dxI;
        bestDy = dyI;
      }
    }
  }

  if (Math.abs(bestDx) > maxShiftPx || Math.abs(bestDy) > maxShiftPx) {
    return { dx: bestDx, dy: bestDy, ncc: bestNcc, within: false };
  }

  // 3. Parabolic sub-pixel peak refinement to 0.25 px precision
  let subX = 0;
  if (Math.abs(bestDx) < searchPad) {
    const cm = evalNcc(bestDx - 1, bestDy);
    const c0 = bestNcc;
    const cp = evalNcc(bestDx + 1, bestDy);
    const denomX = cm - 2.0 * c0 + cp;
    if (denomX < -1e-9) {
      const rawSx = (0.5 * (cm - cp)) / denomX;
      subX = Math.round(Math.max(-0.5, Math.min(0.5, rawSx)) * 4.0) / 4.0;
    }
  }

  let subY = 0;
  if (Math.abs(bestDy) < searchPad) {
    const cm = evalNcc(bestDx, bestDy - 1);
    const c0 = bestNcc;
    const cp = evalNcc(bestDx, bestDy + 1);
    const denomY = cm - 2.0 * c0 + cp;
    if (denomY < -1e-9) {
      const rawSy = (0.5 * (cm - cp)) / denomY;
      subY = Math.round(Math.max(-0.5, Math.min(0.5, rawSy)) * 4.0) / 4.0;
    }
  }

  const dx = bestDx + subX;
  const dy = bestDy + subY;
  const within = Math.abs(dx) <= maxShiftPx && Math.abs(dy) <= maxShiftPx;
  return { dx, dy, ncc: bestNcc, within };
}

function estimateAlignedMadStride2(refRgba, supRgba, w, h, dx, dy) {
  const maxX = w - 1;
  const maxY = h - 1;
  if (maxX < 0 || maxY < 0) return 4.0;

  let xStart = Math.ceil(-dx);
  if (xStart < 0) xStart = 0;
  if (xStart & 1) xStart++;
  let xEnd = Math.floor(maxX - dx);
  if (xEnd > maxX) xEnd = maxX;
  if (xEnd & 1) xEnd--;

  let yStart = Math.ceil(-dy);
  if (yStart < 0) yStart = 0;
  if (yStart & 1) yStart++;
  let yEnd = Math.floor(maxY - dy);
  if (yEnd > maxY) yEnd = maxY;
  if (yEnd & 1) yEnd--;

  if (xStart > xEnd || yStart > yEnd) return 4.0;

  // Constant sub-pixel weights across the entire frame (dx, dy are exact 0.25 px steps)
  const dxFloor = Math.floor(dx);
  const dyFloor = Math.floor(dy);
  const fx = dx - dxFloor;
  const fy = dy - dyFloor;
  const ix = 1 - fx;
  const iy = 1 - fy;
  const w00 = ix * iy;
  const w10 = fx * iy;
  const w01 = ix * fy;
  const w11 = fx * fy;

  const hist = _hist1;
  hist.fill(0);
  const xEndInt = (xEnd + dxFloor === maxX) ? xEnd - 2 : xEnd;
  const x0Start4 = (xStart + dxFloor) << 2;
  const xRefStart4 = xStart << 2;

  for (let y = yStart; y <= yEnd; y += 2) {
    const y0 = y + dyFloor;
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const row0_4 = (y0 * w) << 2;
    const row1_4 = (y1 * w) << 2;
    let p00 = row0_4 + x0Start4;
    let p01 = row1_4 + x0Start4;
    let rp = ((y * w) << 2) + xRefStart4;

    for (let x = xStart; x <= xEndInt; x += 2, p00 += 8, p01 += 8, rp += 8) {
      const sr = w00 * supRgba[p00] + w10 * supRgba[p00 + 4] + w01 * supRgba[p01] + w11 * supRgba[p01 + 4];
      const sg = w00 * supRgba[p00 + 1] + w10 * supRgba[p00 + 5] + w01 * supRgba[p01 + 1] + w11 * supRgba[p01 + 5];
      const sb = w00 * supRgba[p00 + 2] + w10 * supRgba[p00 + 6] + w01 * supRgba[p01 + 2] + w11 * supRgba[p01 + 6];
      const diff = (Math.abs(sr - refRgba[rp]) + Math.abs(sg - refRgba[rp + 1]) + Math.abs(sb - refRgba[rp + 2])) / 3.0;
      const bin = diff < 0 ? 0 : (diff > 255 ? 255 : (diff | 0));
      hist[bin]++;
    }

    if (xEndInt < xEnd) {
      const sr = w00 * supRgba[p00] + w10 * supRgba[p00] + w01 * supRgba[p01] + w11 * supRgba[p01];
      const sg = w00 * supRgba[p00 + 1] + w10 * supRgba[p00 + 1] + w01 * supRgba[p01 + 1] + w11 * supRgba[p01 + 1];
      const sb = w00 * supRgba[p00 + 2] + w10 * supRgba[p00 + 2] + w01 * supRgba[p01 + 2] + w11 * supRgba[p01 + 2];
      const diff = (Math.abs(sr - refRgba[rp]) + Math.abs(sg - refRgba[rp + 1]) + Math.abs(sb - refRgba[rp + 2])) / 3.0;
      const bin = diff < 0 ? 0 : (diff > 255 ? 255 : (diff | 0));
      hist[bin]++;
    }
  }

  const total = (((yEnd - yStart) >> 1) + 1) * (((xEnd - xStart) >> 1) + 1);
  const target = 0.5 * total;
  let acc = 0;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= target) return i;
  }
  return 255;
}

/**
 * Deterministic multi-frame sub-pixel burst stacking (ZERO AI hallucination).
 * 100% dual-parity mirror of ml/enhance.py `fuse_burst_frames()`.
 *
 * @param {Array<HTMLCanvasElement|HTMLImageElement|ImageBitmap>} frames
 * @param {Array<object|null>|null} [metricsList=null]
 * @param {{
 *   maxFrames?: number,
 *   maxShiftPx?: number,
 *   minNcc?: number,
 *   maxOutW?: number,
 *   maxOutLong?: number,
 *   glareThresh?: number,
 *   outlierMadMult?: number,
 *   deconvAmount?: number
 * }} [options={}]
 * @returns {{
 *   canvas: HTMLCanvasElement|null,
 *   framesUsed: number,
 *   framesRejected: number,
 *   scaleFactor: number,
 *   shifts: Array<{ frameIndex: number, dx: number, dy: number, ncc: number, weight: number, accepted: boolean, reason: string }>,
 *   fallbackReason: string|null
 * }}
 */
export function fuseBurstFrames(frames, metricsList = null, options = {}) {
  if (metricsList && !Array.isArray(metricsList) && typeof metricsList === 'object') {
    options = metricsList;
    metricsList = null;
  }
  if (!Array.isArray(frames) || frames.length === 0) {
    return {
      canvas: null,
      framesUsed: 0,
      framesRejected: 0,
      scaleFactor: 1.0,
      shifts: [],
      fallbackReason: 'empty_frames',
    };
  }

  const maxFrames = Math.max(1, Math.round(options.maxFrames ?? BURST_FUSION_DEFAULTS.maxFrames));
  const maxShiftPx = Math.max(1, Math.round(options.maxShiftPx ?? BURST_FUSION_DEFAULTS.maxShiftPx));
  const minNcc = Number(options.minNcc ?? BURST_FUSION_DEFAULTS.minNcc);
  const maxOutW = Math.max(32, Math.round(options.maxOutW ?? BURST_FUSION_DEFAULTS.maxOutW));
  const maxOutLong = Math.max(32, Math.round(options.maxOutLong ?? BURST_FUSION_DEFAULTS.maxOutLong));
  const glareThresh = Number(options.glareThresh ?? BURST_FUSION_DEFAULTS.glareThresh);
  const outlierMadMult = Number(options.outlierMadMult ?? BURST_FUSION_DEFAULTS.outlierMadMult);
  const deconvAmount = Number(options.deconvAmount ?? BURST_FUSION_DEFAULTS.deconvAmount);

  const canvases = frames.map((f) => toOwnedSourceCanvas(f));
  const w = canvases[0].width;
  const h = canvases[0].height;

  const validItems = [];
  let dimRejected = 0;
  for (let i = 0; i < canvases.length; i++) {
    const c = canvases[i];
    if (c.width !== w || c.height !== h) {
      dimRejected++;
      continue;
    }
    const mIn = Array.isArray(metricsList) && i < metricsList.length ? metricsList[i] : null;
    const qMetrics =
      mIn && typeof mIn === 'object' && typeof mIn.sharpness === 'number' && Number.isFinite(mIn.sharpness)
        ? mIn
        : measureImageQuality(c);
    validItems.push({
      frameIndex: i,
      canvas: c,
      metrics: qMetrics,
      score: burstFrameScore(qMetrics),
    });
  }

  if (validItems.length === 1) {
    return {
      canvas: validItems[0].canvas,
      framesUsed: 1,
      framesRejected: dimRejected,
      scaleFactor: 1.0,
      shifts: [{
        frameIndex: validItems[0].frameIndex,
        dx: 0,
        dy: 0,
        ncc: 1.0,
        weight: 1.0,
        accepted: true,
        reason: 'reference',
      }],
      fallbackReason: 'single_frame',
    };
  }

  // 1. Pick top K frames by quality score (descending, index tie-break)
  validItems.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.frameIndex - b.frameIndex));
  const selected = validItems.slice(0, Math.min(maxFrames, validItems.length));
  const refItem = selected[0];
  const refCanvas = refItem.canvas;
  const refScore = Math.max(refItem.score, 1e-6);

  const searchPad = maxShiftPx + 1;
  const maxPatchW = w - 2 * searchPad;
  const maxPatchH = h - 2 * searchPad;
  if (maxPatchW < 16 || maxPatchH < 16) {
    return {
      canvas: refCanvas,
      framesUsed: 1,
      framesRejected: dimRejected,
      scaleFactor: 1.0,
      shifts: [{
        frameIndex: refItem.frameIndex,
        dx: 0,
        dy: 0,
        ncc: 1.0,
        weight: 1.0,
        accepted: true,
        reason: 'reference',
      }],
      fallbackReason: 'image_too_small',
    };
  }

  const patchSide = Math.min(128, Math.floor(Math.min(w, h) / 2));
  const patchW = Math.max(16, Math.min(patchSide, maxPatchW));
  const patchH = Math.max(16, Math.min(patchSide, maxPatchH));
  const px0 = Math.floor((w - patchW) / 2);
  const py0 = Math.floor((h - patchH) / 2);

  const refRgba = refCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;
  const roiX0 = px0 - searchPad;
  const roiY0 = py0 - searchPad;
  const roiW = patchW + 2 * searchPad;
  const roiH = patchH + 2 * searchPad;

  const nPatch = patchW * patchH;
  const refZm = getF64('bfRefZm', nPatch);
  let refMean = 0;
  for (let y = 0; y < patchH; y++) {
    let p = ((py0 + y) * w + px0) << 2;
    let dst = y * patchW;
    const dstEnd = dst + patchW;
    for (; dst < dstEnd; dst++, p += 4) {
      const v = 0.299 * refRgba[p] + 0.587 * refRgba[p + 1] + 0.114 * refRgba[p + 2];
      refZm[dst] = v;
      refMean += v;
    }
  }

  // Extract coarse stride-2 reference patch directly from raw luma in refZm before zero-meaning
  const cw = (patchW + 1) >> 1;
  const ch = (patchH + 1) >> 1;
  const nPatchC = cw * ch;
  const refZmC = getF64('bfRefZmC', nPatchC);
  let refMeanC = 0;
  for (let cy = 0; cy < ch; cy++) {
    let src = (cy << 1) * patchW;
    let dst = cy * cw;
    const dstEnd = dst + cw;
    for (; dst < dstEnd; dst++, src += 2) {
      const v = refZm[src];
      refZmC[dst] = v;
      refMeanC += v;
    }
  }

  refMean /= nPatch;
  let refNormSq = 0;
  for (let i = 0; i < nPatch; i++) {
    const zm = refZm[i] - refMean;
    refZm[i] = zm;
    refNormSq += zm * zm;
  }
  const refNorm = Math.sqrt(refNormSq);

  refMeanC /= nPatchC;
  let refNormCSq = 0;
  for (let i = 0; i < nPatchC; i++) {
    const zm = refZmC[i] - refMeanC;
    refZmC[i] = zm;
    refNormCSq += zm * zm;
  }
  const refNormC = Math.sqrt(refNormCSq);

  if (refNorm < 1e-3 || refNormC < 1e-3) {
    return {
      canvas: refCanvas,
      framesUsed: 1,
      framesRejected: dimRejected + (selected.length - 1),
      scaleFactor: 1.0,
      shifts: [{
        frameIndex: refItem.frameIndex,
        dx: 0,
        dy: 0,
        ncc: 1.0,
        weight: 1.0,
        accepted: true,
        reason: 'reference',
      }],
      fallbackReason: 'low_texture_reference',
    };
  }

  // 2. Align each supporting frame against the sharpest reference
  const shifts = [{
    frameIndex: refItem.frameIndex,
    dx: 0,
    dy: 0,
    ncc: 1.0,
    weight: 1.0,
    accepted: true,
    reason: 'reference',
  }];
  const acceptedSup = [];
  let framesRejected = dimRejected;
  const supRoiLuma = getF64('bfSupRoi', roiW * roiH);

  for (let k = 1; k < selected.length; k++) {
    const item = selected[k];
    const supRgba = item.canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;
    rgbaRoiToLumaFloat64Into(supRgba, w, roiX0, roiY0, roiW, roiH, supRoiLuma);
    const { dx, dy, ncc, within } = alignTranslationNcc(
      refZm, refNorm, refZmC, refNormC, cw, ch, supRoiLuma, roiW, searchPad, searchPad, patchW, patchH, maxShiftPx, searchPad
    );

    if (!within) {
      framesRejected++;
      shifts.push({
        frameIndex: item.frameIndex,
        dx: Math.round(dx * 1000) / 1000,
        dy: Math.round(dy * 1000) / 1000,
        ncc: Math.round(ncc * 10000) / 10000,
        weight: 0,
        accepted: false,
        reason: 'shift_exceeds_max',
      });
      continue;
    }
    if (ncc < minNcc) {
      framesRejected++;
      shifts.push({
        frameIndex: item.frameIndex,
        dx: Math.round(dx * 1000) / 1000,
        dy: Math.round(dy * 1000) / 1000,
        ncc: Math.round(ncc * 10000) / 10000,
        weight: 0,
        accepted: false,
        reason: 'low_correlation',
      });
      continue;
    }

    const wFrame = Math.max(0.35, Math.min(1.0, item.score / refScore));
    acceptedSup.push({ rgba: supRgba, dx, dy, wFrame });
    shifts.push({
      frameIndex: item.frameIndex,
      dx: Math.round(dx * 1000) / 1000,
      dy: Math.round(dy * 1000) / 1000,
      ncc: Math.round(ncc * 10000) / 10000,
      weight: Math.round(wFrame * 10000) / 10000,
      accepted: true,
      reason: 'aligned',
    });
  }

  if (acceptedSup.length === 0) {
    return {
      canvas: refCanvas,
      framesUsed: 1,
      framesRejected,
      scaleFactor: 1.0,
      shifts,
      fallbackReason: 'no_aligned_supporting_frames',
    };
  }

  // 3. Bilinearly warp & accumulate onto 2x super-resolution grid with glare/outlier rejection
  const scale = Math.min(2.0, maxOutW / w, maxOutLong / Math.max(w, h));
  const outW = Math.max(1, Math.round(w * scale));
  const outH = Math.max(1, Math.round(h * scale));
  const scaleFactor = Math.round((outW / w) * 10000) / 10000;
  const outN = outW * outH;

  const sxRef1D = getF32('bfSxRef', outW);
  const syRef1D = getF32('bfSyRef', outH);
  const stepX = w / outW;
  const stepY = h / outH;
  for (let ox = 0; ox < outW; ox++) sxRef1D[ox] = (ox + 0.5) * stepX - 0.5;
  for (let oy = 0; oy < outH; oy++) syRef1D[oy] = (oy + 0.5) * stepY - 0.5;

  // Interleaved [R, G, B, isGlare] and [accR, accG, accB, accW] keep all 4 lanes in 1 cache line
  const refUp4 = getF32('bfRefUp4', outN << 2);
  const acc4 = getF32('bfAcc4', outN << 2);

  const maxX = w - 1;
  const maxY = h - 1;
  const glareSpan = Math.max(1.0, 255.0 - glareThresh);

  // Precompute 1D horizontal interpolation tables (pre-shifted by 4 bytes for RGBA offsets)
  const x0Table = getI32('bfX0', outW);
  const x1Table = getI32('bfX1', outW);
  const fxTable = getF32('bfFx', outW);
  const ixTable = getF32('bfIx', outW);
  for (let ox = 0; ox < outW; ox++) {
    let sx = sxRef1D[ox];
    if (sx < 0) sx = 0;
    else if (sx > maxX) sx = maxX;
    const x0 = sx | 0;
    x0Table[ox] = x0 << 2;
    x1Table[ox] = (x0 < maxX ? x0 + 1 : maxX) << 2;
    const fx = sx - x0;
    fxTable[ox] = fx;
    ixTable[ox] = 1 - fx;
  }

  for (let oy = 0; oy < outH; oy++) {
    let sy = syRef1D[oy];
    if (sy < 0) sy = 0;
    else if (sy > maxY) sy = maxY;
    const y0 = sy | 0;
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const fy = sy - y0;
    const iy = 1 - fy;
    const row0_4 = (y0 * w) << 2;
    const row1_4 = (y1 * w) << 2;
    let oi4 = (oy * outW) << 2;

    for (let ox = 0; ox < outW; ox++, oi4 += 4) {
      const x0_4 = x0Table[ox];
      const x1_4 = x1Table[ox];
      const fx = fxTable[ox];
      const ix = ixTable[ox];

      const w00 = ix * iy;
      const w10 = fx * iy;
      const w01 = ix * fy;
      const w11 = fx * fy;

      const p00 = row0_4 + x0_4;
      const p10 = row0_4 + x1_4;
      const p01 = row1_4 + x0_4;
      const p11 = row1_4 + x1_4;

      const r0 = w00 * refRgba[p00] + w10 * refRgba[p10] + w01 * refRgba[p01] + w11 * refRgba[p11];
      const g0 = w00 * refRgba[p00 + 1] + w10 * refRgba[p10 + 1] + w01 * refRgba[p01 + 1] + w11 * refRgba[p11 + 1];
      const b0 = w00 * refRgba[p00 + 2] + w10 * refRgba[p10 + 2] + w01 * refRgba[p01 + 2] + w11 * refRgba[p11 + 2];

      refUp4[oi4] = r0;
      refUp4[oi4 + 1] = g0;
      refUp4[oi4 + 2] = b0;

      if (r0 > glareThresh && g0 > glareThresh && b0 > glareThresh) {
        const minCh = r0 < g0 ? (r0 < b0 ? r0 : b0) : (g0 < b0 ? g0 : b0);
        const wGlare = Math.max(0.08, 1.0 - 0.92 * ((minCh - glareThresh) / glareSpan));
        refUp4[oi4 + 3] = 1;
        acc4[oi4] = r0 * wGlare;
        acc4[oi4 + 1] = g0 * wGlare;
        acc4[oi4 + 2] = b0 * wGlare;
        acc4[oi4 + 3] = wGlare;
      } else {
        refUp4[oi4 + 3] = 0;
        acc4[oi4] = r0;
        acc4[oi4 + 1] = g0;
        acc4[oi4 + 2] = b0;
        acc4[oi4 + 3] = 1.0;
      }
    }
  }

  for (let sIdx = 0; sIdx < acceptedSup.length; sIdx++) {
    const sup = acceptedSup[sIdx];
    const supRgba = sup.rgba;
    const dx = sup.dx;
    const dy = sup.dy;
    const wFrame = sup.wFrame;
    const madVal = estimateAlignedMadStride2(refRgba, supRgba, w, h, dx, dy);
    const thr = outlierMadMult * Math.max(4.0, madVal);

    // Precompute valid X range and 1D horizontal interpolation tables for this frame
    let oxStart = outW;
    let oxEnd = -1;
    for (let ox = 0; ox < outW; ox++) {
      const sx = sxRef1D[ox] + dx;
      if (sx >= 0 && sx <= maxX) {
        if (ox < oxStart) oxStart = ox;
        oxEnd = ox;
        const x0 = sx | 0;
        x0Table[ox] = x0 << 2;
        x1Table[ox] = (x0 < maxX ? x0 + 1 : maxX) << 2;
        const fx = sx - x0;
        fxTable[ox] = fx;
        ixTable[ox] = 1 - fx;
      }
    }
    if (oxStart > oxEnd) continue;

    for (let oy = 0; oy < outH; oy++) {
      const sy = syRef1D[oy] + dy;
      if (sy < 0 || sy > maxY) continue;
      const y0 = sy | 0;
      const y1 = y0 < maxY ? y0 + 1 : maxY;
      const fy = sy - y0;
      const iy = 1 - fy;
      const row0_4 = (y0 * w) << 2;
      const row1_4 = (y1 * w) << 2;
      let oi4 = (oy * outW + oxStart) << 2;

      for (let ox = oxStart; ox <= oxEnd; ox++, oi4 += 4) {
        const x0_4 = x0Table[ox];
        const x1_4 = x1Table[ox];
        const fx = fxTable[ox];
        const ix = ixTable[ox];

        const w00 = ix * iy;
        const w10 = fx * iy;
        const w01 = ix * fy;
        const w11 = fx * fy;

        const p00 = row0_4 + x0_4;
        const p10 = row0_4 + x1_4;
        const p01 = row1_4 + x0_4;
        const p11 = row1_4 + x1_4;

        const sr = w00 * supRgba[p00] + w10 * supRgba[p10] + w01 * supRgba[p01] + w11 * supRgba[p11];
        const sg = w00 * supRgba[p00 + 1] + w10 * supRgba[p10 + 1] + w01 * supRgba[p01 + 1] + w11 * supRgba[p11 + 1];
        const sb = w00 * supRgba[p00 + 2] + w10 * supRgba[p10 + 2] + w01 * supRgba[p01 + 2] + w11 * supRgba[p11 + 2];

        const dr = sr - refUp4[oi4];
        const dg = sg - refUp4[oi4 + 1];
        const db = sb - refUp4[oi4 + 2];
        const diff = ((dr < 0 ? -dr : dr) + (dg < 0 ? -dg : dg) + (db < 0 ? -db : db)) * INV_3;

        let wTot = wFrame;
        if (sr > glareThresh && sg > glareThresh && sb > glareThresh) {
          const minCh = sr < sg ? (sr < sb ? sr : sb) : (sg < sb ? sg : sb);
          wTot *= Math.max(0.08, 1.0 - 0.92 * ((minCh - glareThresh) / glareSpan));
          if (diff > thr) {
            const ratio = thr / (diff > 1e-4 ? diff : 1e-4);
            wTot *= ratio * ratio;
          }
        } else if (diff > thr && !refUp4[oi4 + 3]) {
          const ratio = thr / (diff > 1e-4 ? diff : 1e-4);
          wTot *= ratio * ratio;
        }

        acc4[oi4] += sr * wTot;
        acc4[oi4 + 1] += sg * wTot;
        acc4[oi4 + 2] += sb * wTot;
        acc4[oi4 + 3] += wTot;
      }
    }
  }

  const { canvas: outCanvas, ctx: outCtx } = createOwnedCanvas(outW, outH);
  const outImg = outCtx.createImageData(outW, outH);
  const od = outImg.data;

  // 4. Normalize (+ gentle deterministic tent-filter deconvolution finish when upscaled with >=2 frames)
  if (deconvAmount > 0 && scaleFactor > 1.05) {
    const accR = getF32('bfDeconvR', outN);
    const accG = getF32('bfDeconvG', outN);
    const accB = getF32('bfDeconvB', outN);
    for (let i = 0, p = 0; i < outN; i++, p += 4) {
      const aw = acc4[p + 3];
      const invW = 1.0 / (aw > 1e-6 ? aw : 1e-6);
      accR[i] = acc4[p] * invW;
      accG[i] = acc4[p + 1] * invW;
      accB[i] = acc4[p + 2] * invW;
    }

    unsharpMask3FloatInPlace(accR, outW, outH, deconvAmount, 'blurTmp');
    unsharpMask3FloatInPlace(accG, outW, outH, deconvAmount, 'blurTmp');
    unsharpMask3FloatInPlace(accB, outW, outH, deconvAmount, 'blurTmp');

    for (let i = 0, p = 0; i < outN; i++, p += 4) {
      const rv = Math.round(accR[i]);
      const gv = Math.round(accG[i]);
      const bv = Math.round(accB[i]);
      od[p] = rv < 0 ? 0 : (rv > 255 ? 255 : rv);
      od[p + 1] = gv < 0 ? 0 : (gv > 255 ? 255 : gv);
      od[p + 2] = bv < 0 ? 0 : (bv > 255 ? 255 : bv);
      od[p + 3] = 255;
    }
  } else {
    for (let i = 0, p = 0; i < outN; i++, p += 4) {
      const aw = acc4[p + 3];
      const invW = 1.0 / (aw > 1e-6 ? aw : 1e-6);
      const rv = Math.round(Math.fround(acc4[p] * invW));
      const gv = Math.round(Math.fround(acc4[p + 1] * invW));
      const bv = Math.round(Math.fround(acc4[p + 2] * invW));
      od[p] = rv < 0 ? 0 : (rv > 255 ? 255 : rv);
      od[p + 1] = gv < 0 ? 0 : (gv > 255 ? 255 : gv);
      od[p + 2] = bv < 0 ? 0 : (bv > 255 ? 255 : bv);
      od[p + 3] = 255;
    }
  }

  outCtx.putImageData(outImg, 0, 0);

  return {
    canvas: outCanvas,
    framesUsed: 1 + acceptedSup.length,
    framesRejected,
    scaleFactor,
    shifts,
    fallbackReason: null,
  };
}
