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
 * and `< 3 ms` per card. Every Canvas `getContext('2d')` call uses `{ willReadFrequently: true }`.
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

const FLAB_N = 4096;
const FLAB_MAX = 1.05;
const FLAB_SCALE = FLAB_N / FLAB_MAX;
const FLAB_EPS = 0.008856451679035631; // (6/29)^3
const FLAB_KAPPA = 7.787037037037037;  // (29/6)^2 / 3
const FLAB_OFF = 16.0 / 116.0;
const LOG_12 = Math.log(12.0);

// Precomputed IEEE-754 float64 LUTs matching ml/foil_detector.py bit-for-bit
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

function sourceToRgbBuffer(rawSrc) {
  const src = selectSource(rawSrc);
  if (!src) return null;

  // ImageData or { data, width, height }
  if (src.data && typeof src.width === 'number' && typeof src.height === 'number') {
    const w = src.width | 0;
    const h = src.height | 0;
    if (w < 8 || h < 8) return null;
    const data = src.data;
    const n = w * h;
    if (data.length >= n * 4) return { data, width: w, height: h, stride: 4 };
    if (data.length >= n * 3) return { data, width: w, height: h, stride: 3 };
    if (data.length >= n) return { data, width: w, height: h, stride: 1 };
    return null;
  }

  // HTMLCanvasElement or OffscreenCanvas
  if (typeof src.getContext === 'function' && typeof src.width === 'number' && typeof src.height === 'number') {
    const w = src.width | 0;
    const h = src.height | 0;
    if (w < 8 || h < 8) return null;
    const ctx = src.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    const imgData = ctx.getImageData(0, 0, w, h);
    return { data: imgData.data, width: w, height: h, stride: 4 };
  }

  // HTMLImageElement / ImageBitmap fallback via scratch canvas
  const w = (src.naturalWidth || src.videoWidth || src.width || 0) | 0;
  const h = (src.naturalHeight || src.videoHeight || src.height || 0) | 0;
  if (w < 8 || h < 8) return null;
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(src, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  return { data: imgData.data, width: w, height: h, stride: 4 };
}

function getSampleGrid(srcW, srcH) {
  const key = `${srcW}_${srcH}`;
  const cached = sampleGridCache.get(key);
  if (cached) return cached;

  const xs = new Int32Array(WORK_W);
  const ys = new Int32Array(WORK_H);
  const sx = srcW / WORK_W;
  const sy = srcH / WORK_H;
  for (let x = 0; x < WORK_W; x++) {
    let idx = Math.floor((x + 0.5) * sx);
    if (idx < 0) idx = 0;
    else if (idx >= srcW) idx = srcW - 1;
    xs[x] = idx;
  }
  for (let y = 0; y < WORK_H; y++) {
    let idx = Math.floor((y + 0.5) * sy);
    if (idx < 0) idx = 0;
    else if (idx >= srcH) idx = srcH - 1;
    ys[y] = idx;
  }
  const grid = { xs, ys };
  if (sampleGridCache.size > 256) sampleGridCache.clear();
  sampleGridCache.set(key, grid);
  return grid;
}

function resampleWorkU8(buf) {
  const { data, width: sw, height: sh, stride } = buf;
  const n = WORK_W * WORK_H;
  const r8 = new Uint8Array(n);
  const g8 = new Uint8Array(n);
  const b8 = new Uint8Array(n);

  if (sw === WORK_W && sh === WORK_H) {
    if (stride === 4 || stride === 3) {
      for (let i = 0, p = 0; i < n; i++, p += stride) {
        r8[i] = data[p];
        g8[i] = data[p + 1];
        b8[i] = data[p + 2];
      }
    } else {
      for (let i = 0; i < n; i++) {
        const v = data[i];
        r8[i] = v;
        g8[i] = v;
        b8[i] = v;
      }
    }
    return { r8, g8, b8 };
  }

  const { xs, ys } = getSampleGrid(sw, sh);
  if (stride === 4 || stride === 3) {
    let di = 0;
    for (let dy = 0; dy < WORK_H; dy++) {
      const rowOff = ys[dy] * sw;
      for (let dx = 0; dx < WORK_W; dx++, di++) {
        const p = (rowOff + xs[dx]) * stride;
        r8[di] = data[p];
        g8[di] = data[p + 1];
        b8[di] = data[p + 2];
      }
    }
  } else {
    let di = 0;
    for (let dy = 0; dy < WORK_H; dy++) {
      const rowOff = ys[dy] * sw;
      for (let dx = 0; dx < WORK_W; dx++, di++) {
        const v = data[rowOff + xs[dx]];
        r8[di] = v;
        g8[di] = v;
        b8[di] = v;
      }
    }
  }
  return { r8, g8, b8 };
}

function histQuantiles2(hist, count, q0, q1) {
  if (count <= 0) return [0.0, 0.0];
  const t0 = q0 * count;
  const t1 = q1 * count;
  let acc = 0;
  let v0 = 99.5;
  let v1 = 99.5;
  let found0 = false;
  for (let b = 0; b < 100; b++) {
    acc += hist[b];
    if (!found0 && acc >= t0) {
      v0 = b + 0.5;
      found0 = true;
    }
    if (acc >= t1) {
      v1 = b + 0.5;
      break;
    }
  }
  return [v0, v1];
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

function hueBin12(r, g, b) {
  const mx = r >= g ? (r >= b ? r : b) : (g >= b ? g : b);
  const mn = r <= g ? (r <= b ? r : b) : (g <= b ? g : b);
  const df = mx - mn > 1.0 ? mx - mn : 1.0;
  let h;
  if (mx === r) h = ((g - b) / df) * 60.0;
  else if (mx === g) h = ((b - r) / df) * 60.0 + 120.0;
  else h = ((r - g) / df) * 60.0 + 240.0;
  if (h < 0.0) h += 360.0;
  let bin = Math.floor(h * (1.0 / 30.0));
  if (bin < 0) bin = 0;
  else if (bin > 11) bin = 11;
  return bin;
}

function extractRegionFeatures(r8, g8, b8) {
  const W = WORK_W;
  const H = WORK_H;
  const n = W * H;

  const L = new Float64Array(n);
  const a = new Float64Array(n);
  const b = new Float64Array(n);
  const df16 = new Int32Array(n);
  const mx16 = new Int32Array(n);
  const glare = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const rv = r8[i];
    const gv = g8[i];
    const bv = b8[i];

    let ix = Math.floor(XR_S[rv] + XG_S[gv] + XB_S[bv] + 0.5);
    if (ix < 0) ix = 0;
    else if (ix > FLAB_N) ix = FLAB_N;
    let iy = Math.floor(YR_S[rv] + YG_S[gv] + YB_S[bv] + 0.5);
    if (iy < 0) iy = 0;
    else if (iy > FLAB_N) iy = FLAB_N;
    let iz = Math.floor(ZR_S[rv] + ZG_S[gv] + ZB_S[bv] + 0.5);
    if (iz < 0) iz = 0;
    else if (iz > FLAB_N) iz = FLAB_N;

    const fx = FLAB_LUT[ix];
    const fy = FLAB_LUT[iy];
    const fz = FLAB_LUT[iz];
    L[i] = 116.0 * fy - 16.0;
    a[i] = 500.0 * (fx - fy);
    b[i] = 200.0 * (fy - fz);

    const mx = rv >= gv ? (rv >= bv ? rv : bv) : (gv >= bv ? gv : bv);
    const mn = rv <= gv ? (rv <= bv ? rv : bv) : (gv <= bv ? gv : bv);
    const df = mx - mn;
    mx16[i] = mx;
    df16[i] = df;
    glare[i] =
      ((mx >= 238 && df * 100 < mx * 14) || (rv > 242 && gv > 242 && bv > 242)) ? 1 : 0;
  }

  // Interior glare fraction & 5-point discrete Laplacian variance sharpness: y=[3..85), x=[3..61)
  let glareSum = 0;
  const lapN = 82 * 58;
  const lapBuf = new Float64Array(lapN);
  let lapSum = 0.0;
  let lp = 0;
  for (let y = 3; y < 85; y++) {
    const row = y * W;
    for (let x = 3; x < 61; x++) {
      const idx = row + x;
      glareSum += glare[idx];
      const lv = L[idx - W] + L[idx + W] + L[idx - 1] + L[idx + 1] - 4.0 * L[idx];
      lapBuf[lp++] = lv;
      lapSum += lv;
    }
  }
  const glareFrac = glareSum / lapN;
  const lapMean = lapSum / lapN;
  let lapSq = 0.0;
  for (let i = 0; i < lapN; i++) {
    const d = lapBuf[i] - lapMean;
    lapSq += d * d;
  }
  const sharpness = lapSq / lapN;

  // Radius-2 omnidirectional 4-axis bright spot prominence
  const spL = new Float64Array(n);
  const w2 = 2 * W;
  for (let y = 2; y < H - 2; y++) {
    const row = y * W;
    for (let x = 2; x < W - 2; x++) {
      const idx = row + x;
      const c = L[idx];
      const m1 = L[idx - 2] >= L[idx + 2] ? L[idx - 2] : L[idx + 2];
      const m2 = L[idx - w2] >= L[idx + w2] ? L[idx - w2] : L[idx + w2];
      const m3 = L[idx - w2 - 2] >= L[idx + w2 + 2] ? L[idx - w2 - 2] : L[idx + w2 + 2];
      const m4 = L[idx - w2 + 2] >= L[idx + w2 - 2] ? L[idx - w2 + 2] : L[idx + w2 - 2];
      const d1 = c - m1;
      const d2 = c - m2;
      const d3 = c - m3;
      const d4 = c - m4;
      const mn12 = d1 <= d2 ? d1 : d2;
      const mn34 = d3 <= d4 ? d3 : d4;
      const mnAll = mn12 <= mn34 ? mn12 : mn34;
      spL[idx] = mnAll > 0.0 ? mnAll : 0.0;
    }
  }

  // Spatial luminance gradient & 4-neighbor Lab chromatic high-pass
  const gradL = new Float64Array(n);
  const chromaHP = new Float64Array(n);
  for (let y = 1; y < H - 1; y++) {
    const row = y * W;
    for (let x = 1; x < W - 1; x++) {
      const idx = row + x;
      const gx = L[idx + 1] - L[idx - 1];
      const gy = L[idx + W] - L[idx - W];
      gradL[idx] = 0.5 * Math.sqrt(gx * gx + gy * gy);
      const da = a[idx] - 0.25 * (a[idx - W] + a[idx + W] + a[idx - 1] + a[idx + 1]);
      const db = b[idx] - 0.25 * (b[idx - W] + b[idx + W] + b[idx - 1] + b[idx + 1]);
      chromaHP[idx] = Math.sqrt(da * da + db * db);
    }
  }

  // Art Box: y=[13..43), x=[6..58)
  let artCnt = 0;
  let artASum = 0.0;
  let artBSum = 0.0;
  let artSpkCnt = 0;
  let artSpkHiCnt = 0;
  let artCGlintCnt = 0;
  let artCHPSum = 0.0;
  let artChromCnt = 0;
  const artLHist = new Int32Array(100);
  const artHueHist = new Int32Array(12);

  for (let y = 13; y < 43; y++) {
    const row = y * W;
    for (let x = 6; x < 58; x++) {
      const idx = row + x;
      if (glare[idx]) continue;
      artCnt++;
      const lv = L[idx];
      artASum += a[idx];
      artBSum += b[idx];
      let lb = Math.floor(lv);
      if (lb < 0) lb = 0;
      else if (lb > 99) lb = 99;
      artLHist[lb]++;
      const sp = spL[idx];
      if (sp > 4.0 && lv > 40.0) artSpkCnt++;
      if (sp > 7.0 && lv > 48.0) artSpkHiCnt++;
      const ch = chromaHP[idx];
      artCHPSum += ch;
      if (ch > 4.0 && lv > 42.0) artCGlintCnt++;
      if (df16[idx] * 100 > mx16[idx] * 22 && mx16[idx] >= 56) {
        artChromCnt++;
        artHueHist[hueBin12(r8[idx], g8[idx], b8[idx])]++;
      }
    }
  }

  let artChromaStd = 0.0;
  let artLSpan = 0.0;
  let artSparkle = 0.0;
  let artSparkleHi = 0.0;
  let artChromaGlint = 0.0;
  let artChromaHP = 0.0;
  let artRainbow = 0.0;
  if (artCnt >= 20) {
    const aMean = artASum / artCnt;
    const bMean = artBSum / artCnt;
    let abVar = 0.0;
    for (let y = 13; y < 43; y++) {
      const row = y * W;
      for (let x = 6; x < 58; x++) {
        const idx = row + x;
        if (glare[idx]) continue;
        const da0 = a[idx] - aMean;
        const db0 = b[idx] - bMean;
        abVar += da0 * da0 + db0 * db0;
      }
    }
    artChromaStd = Math.sqrt(abVar / artCnt);
    const [aq10, aq95] = histQuantiles2(artLHist, artCnt, 0.10, 0.95);
    artLSpan = aq95 - aq10;
    artSparkle = artSpkCnt / artCnt;
    artSparkleHi = artSpkHiCnt / artCnt;
    artChromaGlint = artCGlintCnt / artCnt;
    artChromaHP = artCHPSum / artCnt;
    artRainbow = entropy12FromHist(artHueHist, artChromCnt);
  }

  // Text Body: y=[48..78), x=[6..58)
  let bodyGCnt = 0;
  let bodyBgCnt = 0;
  let bodySpkCnt = 0;
  let bodyGradSum = 0.0;
  for (let y = 48; y < 78; y++) {
    const row = y * W;
    for (let x = 6; x < 58; x++) {
      const idx = row + x;
      if (glare[idx]) continue;
      bodyGCnt++;
      if (spL[idx] > 3.5) bodySpkCnt++;
      bodyGradSum += gradL[idx];
      if (L[idx] > 34.0) bodyBgCnt++;
    }
  }
  const useBodyDarkFilter = bodyBgCnt >= 30;
  const effBgCnt = useBodyDarkFilter ? bodyBgCnt : bodyGCnt;

  let bodyChromaStd = 0.0;
  let bodyLSpan = 0.0;
  let bodySparkle = 0.0;
  let bodyGradL = 0.0;
  let bodyChromaHP = 0.0;
  let bodyRainbow = 0.0;

  if (effBgCnt >= 20 && bodyGCnt >= 20) {
    let baSum = 0.0;
    let bbSum = 0.0;
    let bCHPSum = 0.0;
    let bChromCnt = 0;
    const bodyLHist = new Int32Array(100);
    const bodyHueHist = new Int32Array(12);
    for (let y = 48; y < 78; y++) {
      const row = y * W;
      for (let x = 6; x < 58; x++) {
        const idx = row + x;
        if (glare[idx]) continue;
        if (useBodyDarkFilter && !(L[idx] > 34.0)) continue;
        baSum += a[idx];
        bbSum += b[idx];
        bCHPSum += chromaHP[idx];
        let lb = Math.floor(L[idx]);
        if (lb < 0) lb = 0;
        else if (lb > 99) lb = 99;
        bodyLHist[lb]++;
        if (df16[idx] * 100 > mx16[idx] * 22 && mx16[idx] >= 56) {
          bChromCnt++;
          bodyHueHist[hueBin12(r8[idx], g8[idx], b8[idx])]++;
        }
      }
    }
    const baMean = baSum / effBgCnt;
    const bbMean = bbSum / effBgCnt;
    let babVar = 0.0;
    for (let y = 48; y < 78; y++) {
      const row = y * W;
      for (let x = 6; x < 58; x++) {
        const idx = row + x;
        if (glare[idx]) continue;
        if (useBodyDarkFilter && !(L[idx] > 34.0)) continue;
        const da0 = a[idx] - baMean;
        const db0 = b[idx] - bbMean;
        babVar += da0 * da0 + db0 * db0;
      }
    }
    bodyChromaStd = Math.sqrt(babVar / effBgCnt);
    const [bq10, bq95] = histQuantiles2(bodyLHist, effBgCnt, 0.10, 0.95);
    bodyLSpan = bq95 - bq10;
    bodySparkle = bodySpkCnt / bodyGCnt;
    bodyGradL = bodyGradSum / bodyGCnt;
    bodyChromaHP = bCHPSum / effBgCnt;
    bodyRainbow = entropy12FromHist(bodyHueHist, bChromCnt);
  }

  // Outer Border Ring: top [2..5,5..59], bot [83..86,5..59], lft [5..83,2..5], rgt [5..83,59..62]
  let bordCnt = 0;
  let bordSpkCnt = 0;
  const bordLHist = new Int32Array(100);
  const addBordPixel = (idx) => {
    if (glare[idx]) return;
    bordCnt++;
    let lb = Math.floor(L[idx]);
    if (lb < 0) lb = 0;
    else if (lb > 99) lb = 99;
    bordLHist[lb]++;
    if (spL[idx] > 3.5) bordSpkCnt++;
  };
  for (let y = 2; y < 5; y++) {
    const row = y * W;
    for (let x = 5; x < 59; x++) addBordPixel(row + x);
  }
  for (let y = 83; y < 86; y++) {
    const row = y * W;
    for (let x = 5; x < 59; x++) addBordPixel(row + x);
  }
  for (let y = 5; y < 83; y++) {
    const row = y * W;
    for (let x = 2; x < 5; x++) addBordPixel(row + x);
    for (let x = 59; x < 62; x++) addBordPixel(row + x);
  }

  let borderSpec = 16.0;
  let borderSparkle = 0.0;
  if (bordCnt >= 16) {
    const [bd10, bd95] = histQuantiles2(bordLHist, bordCnt, 0.10, 0.95);
    borderSpec = bd95 - bd10;
    borderSparkle = bordSpkCnt / bordCnt;
  }

  return {
    L,
    a,
    b,
    df16,
    mx16,
    r8,
    g8,
    b8,
    glare,
    gradL,
    glareFrac,
    sharpness,
    artChromaStd,
    artLSpan,
    artSparkle,
    artSparkleHi,
    artChromaGlint,
    artChromaHP,
    artRainbow,
    bodyChromaStd,
    bodyLSpan,
    bodySparkle,
    bodyGradL,
    bodyChromaHP,
    bodyRainbow,
    borderSpec,
    borderSparkle,
  };
}

/**
 * Classify foil/holo/reverse-holo/metallic finish on a straightened card image.
 *
 * 100% deterministic zero-weight mirror of `ml/foil_detector.py` `classify_foil()`.
 */
export function classifyFoil(rawImageData, referenceImageData = null) {
  const rgbBuf = sourceToRgbBuffer(rawImageData);
  const refBuf = referenceImageData !== null && referenceImageData !== undefined
    ? sourceToRgbBuffer(referenceImageData)
    : null;
  const usedRef = refBuf !== null;
  if (!rgbBuf) return neutralResult(usedRef);

  const { r8, g8, b8 } = resampleWorkU8(rgbBuf);
  const m = extractRegionFeatures(r8, g8, b8);
  const W = WORK_W;
  const { L, a, b, df16, mx16, glare, gradL } = m;

  const artSpecRatio = m.artLSpan / Math.max(8.0, m.borderSpec);
  const bodySpecRatio = m.bodyLSpan / Math.max(8.0, m.artLSpan);

  // 1. Warm Gold Metallic BRDF (inner core y=[9..79), x=[7..57))
  let coreCnt = 0;
  let cgCnt = 0;
  let cgBrightCnt = 0;
  let cgBronzeCnt = 0;
  let cgaSum = 0.0;
  let gWarmSum = 0.0;
  const goldLHist = new Int32Array(100);

  for (let y = 9; y < 79; y++) {
    const row = y * W;
    for (let x = 7; x < 57; x++) {
      const idx = row + x;
      if (glare[idx]) continue;
      coreCnt++;
      const rv = r8[idx];
      const gv = g8[idx];
      const bv = b8[idx];
      const dr = rv - bv;
      if (dr <= 0 || rv < gv || gv < bv) continue;
      const dg = gv - bv;
      if (60 * dg < 28 * dr || 60 * dg > 53 * dr) continue;
      if (df16[idx] * 100 < mx16[idx] * 22) continue;
      const bvLab = b[idx];
      if (bvLab < 22.0) continue;
      const lv = L[idx];
      if (lv < 26.0 || lv > 95.0) continue;
      const avLab = a[idx];
      if (!(avLab >= 1.5 || (lv >= 66.0 && avLab >= -3.0))) continue;

      cgCnt++;
      if (lv >= 68.0) cgBrightCnt++;
      if (lv >= 26.0 && lv <= 54.0) cgBronzeCnt++;
      cgaSum += avLab;
      const ap = avLab + 1.0 > 0.0 ? avLab + 1.0 : 0.0;
      const bp = bvLab - 20.0 > 0.0 ? bvLab - 20.0 : 0.0;
      gWarmSum += ap * bp;
      let lb = Math.floor(lv);
      if (lb < 0) lb = 0;
      else if (lb > 99) lb = 99;
      goldLHist[lb]++;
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
    const [cq10, cq95] = histQuantiles2(goldLHist, cgCnt, 0.10, 0.95);
    cgSpan = cq95 - cq10;
    meanGa = cgaSum / cgCnt;
    goldWarmExcess = ((gWarmSum / cgCnt) / 500.0) * cgFrac;
  }

  const dualLobeG = cgBright <= cgBronze ? cgBright : cgBronze;
  const warmGate = smoothstep(meanGa, 0.5, 4.5);
  const goldMetallic = clamp01(
    smoothstep(cgFrac, 0.12, 0.34) *
      smoothstep(cgSpan, 22.0, 38.0) *
      (0.35 + 0.65 * warmGate) *
      (0.65 * smoothstep(dualLobeG, 0.025, 0.095) +
        0.35 * smoothstep(cgBright, 0.04, 0.16) * smoothstep(m.borderSpec, 24.0, 44.0))
  );

  // 2. Cool/Neutral Silver Metallic BRDF on card interior y=[3..85), x=[3..61)
  let ivCnt = 0;
  let sCnt = 0;
  let sBrightCnt = 0;
  let sDarkCnt = 0;
  let sGradSum = 0.0;
  const silvLHist = new Int32Array(100);

  for (let y = 3; y < 85; y++) {
    const row = y * W;
    for (let x = 3; x < 61; x++) {
      const idx = row + x;
      if (glare[idx]) continue;
      ivCnt++;
      if (df16[idx] * 100 > mx16[idx] * 17) continue;
      const av = a[idx];
      const bv = b[idx];
      if (av * av + bv * bv > 196.0 || bv > 7.0) continue;
      const lv = L[idx];
      if (lv < 22.0 || lv > 93.0) continue;
      sCnt++;
      if (lv >= 65.0) sBrightCnt++;
      if (lv <= 46.0) sDarkCnt++;
      sGradSum += gradL[idx];
      let lb = Math.floor(lv);
      if (lb < 0) lb = 0;
      else if (lb > 99) lb = 99;
      silvLHist[lb]++;
    }
  }

  let silvFrac = 0.0;
  let silvSpan = 0.0;
  let silvBright = 0.0;
  let silvDark = 0.0;
  let silvGradL = 0.0;
  if (sCnt >= 25 && ivCnt > 0) {
    silvFrac = sCnt / ivCnt;
    const [sq10, sq95] = histQuantiles2(silvLHist, sCnt, 0.10, 0.95);
    silvSpan = sq95 - sq10;
    silvBright = sBrightCnt / sCnt;
    silvDark = sDarkCnt / sCnt;
    silvGradL = sGradSum / sCnt;
  }

  const silverSheen =
    0.50 * smoothstep(silvBright <= silvDark ? silvBright : silvDark, 0.06, 0.26) +
    0.30 * smoothstep(silvBright, 0.12, 0.42) +
    0.20 * smoothstep(silvGradL, 3.0, 8.0);
  const silverMetallic = clamp01(
    smoothstep(silvFrac, 0.20, 0.52) *
      smoothstep(silvSpan, 24.0, 46.0) *
      silverSheen *
      (1.0 - 0.85 * goldMetallic)
  );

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

  // Optional clean-reference foil excess comparison
  if (usedRef && refBuf) {
    const refU8 = resampleWorkU8(refBuf);
    const mr = extractRegionFeatures(refU8.r8, refU8.g8, refU8.b8);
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
