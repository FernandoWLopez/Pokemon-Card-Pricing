/**
 * Browser-side image quality assessment & gentle, non-destructive restoration (pure ES6, zero-build).
 *
 * 100% dual-parity mirror of ml/enhance.py:
 *   - measureImageQuality(canvas)
 *   - enhanceForRecognition(canvas, quality = null, options = {})
 *   - enhanceStripForOcr(canvas, invert = false)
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

function toSourceCanvas(source) {
  if (typeof HTMLCanvasElement !== 'undefined' && source instanceof HTMLCanvasElement) {
    return source;
  }
  if (source && typeof source.getContext === 'function' && typeof source.width === 'number') {
    return source;
  }
  const w = source?.naturalWidth || source?.videoWidth || source?.width || 0;
  const h = source?.naturalHeight || source?.videoHeight || source?.height || 0;
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, w);
  canvas.height = Math.max(1, h);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function boxBlur3Float(arr, w, h) {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < w ? x + 1 : w - 1;
      tmp[row + x] = 0.25 * arr[row + xm] + 0.5 * arr[row + x] + 0.25 * arr[row + xp];
    }
  }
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

function histPercentilesRgbaChannel(rgba, pixelCount, channelOffset, lowPct, highPct) {
  const hist = new Uint32Array(256);
  for (let i = 0, p = channelOffset; i < pixelCount; i++, p += 4) {
    hist[rgba[p]]++;
  }
  const lowTarget = (lowPct / 100) * pixelCount;
  const highTarget = (highPct / 100) * pixelCount;
  let acc = 0;
  let lo = 0;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= lowTarget) {
      lo = i;
      break;
    }
  }
  acc = 0;
  let hi = 255;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= highTarget) {
      hi = i;
      break;
    }
  }
  return [lo, hi];
}

function histPercentilesU8(arr, lowPct, highPct) {
  const n = arr.length;
  if (n <= 0) return [0, 255];
  const hist = new Uint32Array(256);
  for (let i = 0; i < n; i++) hist[arr[i]]++;
  const lowTarget = (lowPct / 100) * n;
  const highTarget = (highPct / 100) * n;
  let acc = 0;
  let lo = 0;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= lowTarget) {
      lo = i;
      break;
    }
  }
  acc = 0;
  let hi = 255;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= highTarget) {
      hi = i;
      break;
    }
  }
  return [lo, hi];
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

  const luma = new Float32Array(n);
  const glareThr = QUALITY_THRESHOLDS.glarePixelMin;
  let glareCount = 0;
  let lumaSum = 0;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    const lv = 0.299 * r + 0.587 * g + 0.114 * b;
    luma[i] = lv;
    lumaSum += lv;
    if (r > glareThr && g > glareThr && b > glareThr) glareCount++;
  }

  const innerCount = (w - 2) * (h - 2);

  // 1. Raw 4-neighbor Laplacian variance
  let lapSum = 0;
  let lapSqSum = 0;
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = row + x;
      const lap = -4 * luma[idx] + luma[idx - w] + luma[idx + w] + luma[idx - 1] + luma[idx + 1];
      lapSum += lap;
      lapSqSum += lap * lap;
    }
  }
  const lapMean = lapSum / innerCount;
  const lapVar = Math.max(0, lapSqSum / innerCount - lapMean * lapMean);

  // 2. 3x3 smoothed Laplacian + Sobel Tenengrad
  const lumaS = boxBlur3Float(luma, w, h);
  let lapSSum = 0;
  let lapSSqSum = 0;
  let tenSum = 0;
  for (let y = 1; y < h - 1; y++) {
    const ym = (y - 1) * w;
    const yc = y * w;
    const yp = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const xm = x - 1;
      const xp = x + 1;
      const lapS = -4 * lumaS[yc + x] + lumaS[ym + x] + lumaS[yp + x] + lumaS[yc + xm] + lumaS[yc + xp];
      lapSSum += lapS;
      lapSSqSum += lapS * lapS;

      const gx =
        -lumaS[ym + xm] + lumaS[ym + xp] -
        2 * lumaS[yc + xm] + 2 * lumaS[yc + xp] -
        lumaS[yp + xm] + lumaS[yp + xp];
      const gy =
        -lumaS[ym + xm] - 2 * lumaS[ym + x] - lumaS[ym + xp] +
        lumaS[yp + xm] + 2 * lumaS[yp + x] + lumaS[yp + xp];
      tenSum += (gx * gx + gy * gy) / 16.0;
    }
  }
  const lapSMean = lapSSum / innerCount;
  const lapSVar = Math.max(0, lapSSqSum / innerCount - lapSMean * lapSMean);
  const tenRaw = tenSum / innerCount;

  // 3. White sensor-noise floor subtraction
  const denom = NOISE_C_RAW - NOISE_RATIO_GUARD * NOISE_C_SM;
  const noiseVar = Math.max(0, (lapVar - NOISE_RATIO_GUARD * lapSVar) / denom);
  const lapClean = Math.max(0, lapSVar - NOISE_C_SM * noiseVar);
  const tenClean = Math.max(0, tenRaw - NOISE_C_TEN * noiseVar);

  // 4. Calibrated 0..100 sharpnessScore
  let lapSub = (100.0 * (Math.log1p(lapClean) - Math.log1p(1.2))) / (Math.log1p(140.0) - Math.log1p(1.2));
  lapSub = Math.max(0, Math.min(100, lapSub));
  let tenSub = (100.0 * (Math.log1p(tenClean) - Math.log1p(20.0))) / (Math.log1p(450.0) - Math.log1p(20.0));
  tenSub = Math.max(0, Math.min(100, tenSub));

  const lapEff = Math.min(lapSub, tenSub + 10.0);
  const sharpnessScore = Math.max(0, Math.min(100, 0.72 * lapEff + 0.28 * tenSub));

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

  const srcCanvas = toSourceCanvas(source);
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const maxSide = QUALITY_THRESHOLDS.maxMeasureSide;
  const scale = Math.min(1, maxSide / Math.max(w, h, 1));

  let workCanvas = srcCanvas;
  if (scale < 1) {
    workCanvas = document.createElement('canvas');
    workCanvas.width = Math.max(16, Math.round(w * scale));
    workCanvas.height = Math.max(16, Math.round(h * scale));
    const wctx = workCanvas.getContext('2d', { willReadFrequently: true });
    wctx.imageSmoothingEnabled = true;
    wctx.imageSmoothingQuality = 'medium';
    wctx.drawImage(srcCanvas, 0, 0, workCanvas.width, workCanvas.height);
  }
  const rgba = workCanvas
    .getContext('2d', { willReadFrequently: true })
    .getImageData(0, 0, workCanvas.width, workCanvas.height).data;
  return measureQualityFromRgba(rgba, workCanvas.width, workCanvas.height);
}

function applyGlareSoftKneeValue(v) {
  const knee = QUALITY_THRESHOLDS.glareKneeStart;
  if (v <= knee) return v;
  const span = QUALITY_THRESHOLDS.glareKneeCeiling - knee; // 8.0
  return knee + span * (1.0 - Math.exp(-(v - knee) / span));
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
  const srcCanvas = toSourceCanvas(source);
  const q = quality || measureImageQuality(srcCanvas);
  const deblurMild = typeof options === 'boolean' ? options : Boolean(options?.deblurMild);

  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const n = w * h;
  const srcCtx = srcCanvas.getContext('2d', { willReadFrequently: true });
  const imgData = srcCtx.getImageData(0, 0, w, h);
  const d = imgData.data;

  const needGlare = Boolean(q.hasHeavyGlare || (q.glareRatio ?? 0) > QUALITY_THRESHOLDS.heavyGlareRatioMin);
  const needDark = Boolean(q.isDark || (q.brightness ?? 128) < QUALITY_THRESHOLDS.darkBrightnessMax);

  const [p1R, p99R] = histPercentilesRgbaChannel(d, n, 0, 1, 99);
  const [p1G, p99G] = histPercentilesRgbaChannel(d, n, 1, 1, 99);
  const [p1B, p99B] = histPercentilesRgbaChannel(d, n, 2, 1, 99);
  const castDiff = Math.abs(p99R - p99B);
  const minP99 = Math.min(p99R, p99G, p99B);
  const rawNeedCast =
    castDiff >= QUALITY_THRESHOLDS.castDiffMin &&
    minP99 <= QUALITY_THRESHOLDS.castMinP99Max;

  // Gold/Yellow/Metallic guard: genuine warm gold/yellow card stock has high R & G
  // highlights with low B and strong warm excess ((R+G)/2 - B); do NOT stretch B toward silver!
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    sumR += d[p];
    sumG += d[p + 1];
    sumB += d[p + 2];
  }
  const warmExcess = n > 0 ? (((sumR + sumG) * 0.5 - sumB) / n) : 0.0;
  const isGoldPalette =
    p99R >= QUALITY_THRESHOLDS.goldP99RMin &&
    p99G >= QUALITY_THRESHOLDS.goldP99GMin &&
    p99B < QUALITY_THRESHOLDS.goldP99BMax &&
    warmExcess > QUALITY_THRESHOLDS.goldWarmExcessMin;
  const needCast = rawNeedCast && !isGoldPalette;

  if (!needGlare && !needDark && !needCast && !deblurMild) {
    return srcCanvas;
  }

  const rArr = new Float32Array(n);
  const gArr = new Float32Array(n);
  const bArr = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    rArr[i] = d[p];
    gArr[i] = d[p + 1];
    bArr[i] = d[p + 2];
  }

  // 1. Specular glare clamping (>232 -> smooth knee to 240)
  if (needGlare) {
    for (let i = 0; i < n; i++) {
      rArr[i] = applyGlareSoftKneeValue(rArr[i]);
      gArr[i] = applyGlareSoftKneeValue(gArr[i]);
      bArr[i] = applyGlareSoftKneeValue(bArr[i]);
    }
  }

  // 2. Gentle 1%..99% exposure / white-balance lift (blended 0.38..0.50):
  //    - True non-gold lighting cast: per-channel R/G/B stretch
  //    - Dim-room / dark card without true cast (or gold palette): uniform luminance-preserving
  //      RGB scalar range scaling so hue ratios (R:G:B) stay intact
  if (needDark || needCast) {
    const alpha = needDark ? 0.50 : 0.38;
    const invAlpha = 1.0 - alpha;

    if (needCast) {
      const spanR = Math.max(40.0, p99R - p1R);
      const spanG = Math.max(40.0, p99G - p1G);
      const spanB = Math.max(40.0, p99B - p1B);

      for (let i = 0; i < n; i++) {
        const nr = Math.max(0, Math.min(1, (rArr[i] - p1R) / spanR));
        const ng = Math.max(0, Math.min(1, (gArr[i] - p1G) / spanG));
        const nb = Math.max(0, Math.min(1, (bArr[i] - p1B) / spanB));
        let rv = invAlpha * rArr[i] + alpha * (4.0 + nr * 244.0);
        let gv = invAlpha * gArr[i] + alpha * (4.0 + ng * 244.0);
        let bv = invAlpha * bArr[i] + alpha * (4.0 + nb * 244.0);
        if (needGlare) {
          rv = applyGlareSoftKneeValue(rv);
          gv = applyGlareSoftKneeValue(gv);
          bv = applyGlareSoftKneeValue(bv);
        }
        rArr[i] = rv;
        gArr[i] = gv;
        bArr[i] = bv;
      }
    } else {
      const uLo = Math.min(p1R, p1G, p1B);
      const uHi = Math.max(p99R, p99G, p99B);
      const uSpan = Math.max(40.0, uHi - uLo);

      for (let i = 0; i < n; i++) {
        const nr = Math.max(0, Math.min(1, (rArr[i] - uLo) / uSpan));
        const ng = Math.max(0, Math.min(1, (gArr[i] - uLo) / uSpan));
        const nb = Math.max(0, Math.min(1, (bArr[i] - uLo) / uSpan));
        let rv = invAlpha * rArr[i] + alpha * (4.0 + nr * 244.0);
        let gv = invAlpha * gArr[i] + alpha * (4.0 + ng * 244.0);
        let bv = invAlpha * bArr[i] + alpha * (4.0 + nb * 244.0);
        if (needGlare) {
          rv = applyGlareSoftKneeValue(rv);
          gv = applyGlareSoftKneeValue(gv);
          bv = applyGlareSoftKneeValue(bv);
        }
        rArr[i] = rv;
        gArr[i] = gv;
        bArr[i] = bv;
      }
    }
  }

  // 3. Optional mild unsharp mask (OCR strips only; never default for DINOv2)
  if (deblurMild) {
    const amount = 0.70;
    const rBlur = boxBlur3Float(rArr, w, h);
    const gBlur = boxBlur3Float(gArr, w, h);
    const bBlur = boxBlur3Float(bArr, w, h);
    for (let i = 0; i < n; i++) {
      rArr[i] += amount * (rArr[i] - rBlur[i]);
      gArr[i] += amount * (gArr[i] - gBlur[i]);
      bArr[i] += amount * (bArr[i] - bBlur[i]);
    }
  }

  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  const outCtx = outCanvas.getContext('2d', { willReadFrequently: true });
  const outData = outCtx.createImageData(w, h);
  const od = outData.data;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    od[p] = Math.max(0, Math.min(255, Math.round(rArr[i])));
    od[p + 1] = Math.max(0, Math.min(255, Math.round(gArr[i])));
    od[p + 2] = Math.max(0, Math.min(255, Math.round(bArr[i])));
    od[p + 3] = 255;
  }
  outCtx.putImageData(outData, 0, 0);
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
  const srcCanvas = toSourceCanvas(source);
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const n = w * h;
  const d = srcCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;

  const luma = new Float32Array(n);
  const lumaU8 = new Uint8Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const lv = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
    luma[i] = lv;
    lumaU8[i] = Math.max(0, Math.min(255, Math.round(lv)));
  }

  const [p2, p98] = histPercentilesU8(lumaU8, 2, 98);
  const span = Math.max(16.0, p98 - p2);
  const invSpan = 255.0 / span;
  const stretched = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = (luma[i] - p2) * invSpan;
    stretched[i] = s < 0 ? 0 : (s > 255 ? 255 : s);
  }

  const blurred = boxBlur3Float(stretched, w, h);

  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  const outCtx = outCanvas.getContext('2d', { willReadFrequently: true });
  const outImg = outCtx.createImageData(w, h);
  const od = outImg.data;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    let v = stretched[i] + 0.65 * (stretched[i] - blurred[i]);
    if (v < 0) v = 0;
    else if (v > 255) v = 255;
    if (invert) v = 255 - v;
    const vi = Math.round(v);
    od[p] = vi;
    od[p + 1] = vi;
    od[p + 2] = vi;
    od[p + 3] = 255;
  }
  outCtx.putImageData(outImg, 0, 0);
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

function rgbaRoiToLumaFloat64(rgba, w, rx0, ry0, rw, rh) {
  const out = new Float64Array(rw * rh);
  for (let y = 0; y < rh; y++) {
    const srcRow = (ry0 + y) * w + rx0;
    const dstRow = y * rw;
    for (let x = 0; x < rw; x++) {
      const p = (srcRow + x) << 2;
      out[dstRow + x] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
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
  const cacheVal = new Float64Array(stride * stride);
  const cacheHit = new Uint8Array(stride * stride);

  const evalNccCoarse = (dxI, dyI) => {
    let sumF = 0;
    let sumF2 = 0;
    let sumRF = 0;
    const xBase = px0 + dxI;
    const yBase = py0 + dyI;
    for (let cy = 0; cy < ch; cy++) {
      const rRow = cy * cw;
      const fRow = (yBase + (cy << 1)) * w + xBase;
      for (let cx = 0; cx < cw; cx++) {
        const fv = supLuma[fRow + (cx << 1)];
        sumF += fv;
        sumF2 += fv * fv;
        sumRF += refZmC[rRow + cx] * fv;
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
      const rRow = y * patchW;
      const fRow = (yBase + y) * w + xBase;
      for (let x = 0; x < patchW; x++) {
        const fv = supLuma[fRow + x];
        sumF += fv;
        sumF2 += fv * fv;
        sumRF += refZm[rRow + x] * fv;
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
  const hist = new Uint32Array(256);
  let total = 0;

  for (let y = 0; y < h; y += 2) {
    const sy = y + dy;
    if (sy < 0 || sy > maxY) continue;
    const y0 = Math.floor(sy);
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const fy = sy - y0;
    const iy = 1 - fy;
    const row0 = y0 * w;
    const row1 = y1 * w;
    const refRow = y * w;

    for (let x = 0; x < w; x += 2) {
      const sx = x + dx;
      if (sx < 0 || sx > maxX) continue;
      const x0 = Math.floor(sx);
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const fx = sx - x0;
      const ix = 1 - fx;

      const w00 = ix * iy;
      const w10 = fx * iy;
      const w01 = ix * fy;
      const w11 = fx * fy;

      const p00 = (row0 + x0) * 4;
      const p10 = (row0 + x1) * 4;
      const p01 = (row1 + x0) * 4;
      const p11 = (row1 + x1) * 4;

      const sr = w00 * supRgba[p00] + w10 * supRgba[p10] + w01 * supRgba[p01] + w11 * supRgba[p11];
      const sg = w00 * supRgba[p00 + 1] + w10 * supRgba[p10 + 1] + w01 * supRgba[p01 + 1] + w11 * supRgba[p11 + 1];
      const sb = w00 * supRgba[p00 + 2] + w10 * supRgba[p10 + 2] + w01 * supRgba[p01 + 2] + w11 * supRgba[p11 + 2];

      const rp = (refRow + x) * 4;
      const diff = (Math.abs(sr - refRgba[rp]) + Math.abs(sg - refRgba[rp + 1]) + Math.abs(sb - refRgba[rp + 2])) / 3.0;
      const bin = diff < 0 ? 0 : (diff > 255 ? 255 : Math.floor(diff));
      hist[bin]++;
      total++;
    }
  }

  if (total <= 0) return 4.0;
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

  const canvases = frames.map((f) => toSourceCanvas(f));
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
  const refZm = new Float64Array(nPatch);
  let refMean = 0;
  for (let y = 0; y < patchH; y++) {
    const srcRow = (py0 + y) * w + px0;
    const dstRow = y * patchW;
    for (let x = 0; x < patchW; x++) {
      const p = (srcRow + x) << 2;
      const v = 0.299 * refRgba[p] + 0.587 * refRgba[p + 1] + 0.114 * refRgba[p + 2];
      refZm[dstRow + x] = v;
      refMean += v;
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

  const cw = (patchW + 1) >> 1;
  const ch = (patchH + 1) >> 1;
  const nPatchC = cw * ch;
  const refZmC = new Float64Array(nPatchC);
  let refMeanC = 0;
  for (let cy = 0; cy < ch; cy++) {
    const srcRow = (py0 + (cy << 1)) * w + px0;
    const dstRow = cy * cw;
    for (let cx = 0; cx < cw; cx++) {
      const p = (srcRow + (cx << 1)) << 2;
      const v = 0.299 * refRgba[p] + 0.587 * refRgba[p + 1] + 0.114 * refRgba[p + 2];
      refZmC[dstRow + cx] = v;
      refMeanC += v;
    }
  }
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

  for (let k = 1; k < selected.length; k++) {
    const item = selected[k];
    const supRgba = item.canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;
    const supRoiLuma = rgbaRoiToLumaFloat64(supRgba, w, roiX0, roiY0, roiW, roiH);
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

  const sxRef1D = new Float32Array(outW);
  const syRef1D = new Float32Array(outH);
  const stepX = w / outW;
  const stepY = h / outH;
  for (let ox = 0; ox < outW; ox++) sxRef1D[ox] = (ox + 0.5) * stepX - 0.5;
  for (let oy = 0; oy < outH; oy++) syRef1D[oy] = (oy + 0.5) * stepY - 0.5;

  const refUpR = new Float32Array(outN);
  const refUpG = new Float32Array(outN);
  const refUpB = new Float32Array(outN);
  const refIsGlare = new Uint8Array(outN);
  const accR = new Float32Array(outN);
  const accG = new Float32Array(outN);
  const accB = new Float32Array(outN);
  const accW = new Float32Array(outN);

  const maxX = w - 1;
  const maxY = h - 1;
  const glareSpan = Math.max(1.0, 255.0 - glareThresh);

  // Precompute 1D horizontal interpolation tables for the reference warp
  const rx0 = new Int32Array(outW);
  const rx1 = new Int32Array(outW);
  const rfx = new Float32Array(outW);
  const rix = new Float32Array(outW);
  for (let ox = 0; ox < outW; ox++) {
    const sx = Math.max(0, Math.min(maxX, sxRef1D[ox]));
    const x0 = sx | 0;
    rx0[ox] = x0;
    rx1[ox] = x0 < maxX ? x0 + 1 : maxX;
    const fx = sx - x0;
    rfx[ox] = fx;
    rix[ox] = 1 - fx;
  }

  for (let oy = 0; oy < outH; oy++) {
    const sy = Math.max(0, Math.min(maxY, syRef1D[oy]));
    const y0 = sy | 0;
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const fy = sy - y0;
    const iy = 1 - fy;
    const row0 = y0 * w;
    const row1 = y1 * w;
    const outRow = oy * outW;

    for (let ox = 0; ox < outW; ox++) {
      const x0 = rx0[ox];
      const x1 = rx1[ox];
      const fx = rfx[ox];
      const ix = rix[ox];

      const w00 = ix * iy;
      const w10 = fx * iy;
      const w01 = ix * fy;
      const w11 = fx * fy;

      const p00 = (row0 + x0) << 2;
      const p10 = (row0 + x1) << 2;
      const p01 = (row1 + x0) << 2;
      const p11 = (row1 + x1) << 2;

      const r0 = w00 * refRgba[p00] + w10 * refRgba[p10] + w01 * refRgba[p01] + w11 * refRgba[p11];
      const g0 = w00 * refRgba[p00 + 1] + w10 * refRgba[p10 + 1] + w01 * refRgba[p01 + 1] + w11 * refRgba[p11 + 1];
      const b0 = w00 * refRgba[p00 + 2] + w10 * refRgba[p10 + 2] + w01 * refRgba[p01 + 2] + w11 * refRgba[p11 + 2];

      const oi = outRow + ox;
      refUpR[oi] = r0;
      refUpG[oi] = g0;
      refUpB[oi] = b0;

      const minCh = r0 < g0 ? (r0 < b0 ? r0 : b0) : (g0 < b0 ? g0 : b0);
      let wGlare = 1.0;
      if (minCh > glareThresh) {
        refIsGlare[oi] = 1;
        wGlare = Math.max(0.08, 1.0 - 0.92 * ((minCh - glareThresh) / glareSpan));
      }
      accR[oi] = r0 * wGlare;
      accG[oi] = g0 * wGlare;
      accB[oi] = b0 * wGlare;
      accW[oi] = wGlare;
    }
  }

  const sx0Arr = new Int32Array(outW);
  const sx1Arr = new Int32Array(outW);
  const sfxArr = new Float32Array(outW);
  const sixArr = new Float32Array(outW);

  for (const sup of acceptedSup) {
    const { rgba: supRgba, dx, dy, wFrame } = sup;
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
        sx0Arr[ox] = x0;
        sx1Arr[ox] = x0 < maxX ? x0 + 1 : maxX;
        const fx = sx - x0;
        sfxArr[ox] = fx;
        sixArr[ox] = 1 - fx;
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
      const row0 = y0 * w;
      const row1 = y1 * w;
      const outRow = oy * outW;

      for (let ox = oxStart; ox <= oxEnd; ox++) {
        const x0 = sx0Arr[ox];
        const x1 = sx1Arr[ox];
        const fx = sfxArr[ox];
        const ix = sixArr[ox];

        const w00 = ix * iy;
        const w10 = fx * iy;
        const w01 = ix * fy;
        const w11 = fx * fy;

        const p00 = (row0 + x0) << 2;
        const p10 = (row0 + x1) << 2;
        const p01 = (row1 + x0) << 2;
        const p11 = (row1 + x1) << 2;

        const sr = w00 * supRgba[p00] + w10 * supRgba[p10] + w01 * supRgba[p01] + w11 * supRgba[p11];
        const sg = w00 * supRgba[p00 + 1] + w10 * supRgba[p10 + 1] + w01 * supRgba[p01 + 1] + w11 * supRgba[p11 + 1];
        const sb = w00 * supRgba[p00 + 2] + w10 * supRgba[p10 + 2] + w01 * supRgba[p01 + 2] + w11 * supRgba[p11 + 2];

        const oi = outRow + ox;
        const minCh = sr < sg ? (sr < sb ? sr : sb) : (sg < sb ? sg : sb);
        const supIsGlare = minCh > glareThresh;
        const wGlare = supIsGlare
          ? Math.max(0.08, 1.0 - 0.92 * ((minCh - glareThresh) / glareSpan))
          : 1.0;

        const diff = (Math.abs(sr - refUpR[oi]) + Math.abs(sg - refUpG[oi]) + Math.abs(sb - refUpB[oi])) * 0.3333333333333333;
        let wOut = 1.0;
        if (!(refIsGlare[oi] && !supIsGlare) && diff > thr) {
          const ratio = thr / (diff > 1e-4 ? diff : 1e-4);
          wOut = ratio * ratio;
        }

        const wTot = wFrame * wGlare * wOut;
        accR[oi] += sr * wTot;
        accG[oi] += sg * wTot;
        accB[oi] += sb * wTot;
        accW[oi] += wTot;
      }
    }
  }

  for (let i = 0; i < outN; i++) {
    const invW = 1.0 / Math.max(accW[i], 1e-6);
    accR[i] *= invW;
    accG[i] *= invW;
    accB[i] *= invW;
  }

  // 4. Gentle deterministic tent-filter deconvolution finish (only when upscaled with >=2 frames)
  if (deconvAmount > 0 && scaleFactor > 1.05) {
    const rBlur = boxBlur3Float(accR, outW, outH);
    const gBlur = boxBlur3Float(accG, outW, outH);
    const bBlur = boxBlur3Float(accB, outW, outH);
    for (let i = 0; i < outN; i++) {
      accR[i] += deconvAmount * (accR[i] - rBlur[i]);
      accG[i] += deconvAmount * (accG[i] - gBlur[i]);
      accB[i] += deconvAmount * (accB[i] - bBlur[i]);
    }
  }

  const outCanvas = document.createElement('canvas');
  outCanvas.width = outW;
  outCanvas.height = outH;
  const outCtx = outCanvas.getContext('2d', { willReadFrequently: true });
  const outImg = outCtx.createImageData(outW, outH);
  const od = outImg.data;
  for (let i = 0, p = 0; i < outN; i++, p += 4) {
    od[p] = Math.max(0, Math.min(255, Math.round(accR[i])));
    od[p + 1] = Math.max(0, Math.min(255, Math.round(accG[i])));
    od[p + 2] = Math.max(0, Math.min(255, Math.round(accB[i])));
    od[p + 3] = 255;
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
