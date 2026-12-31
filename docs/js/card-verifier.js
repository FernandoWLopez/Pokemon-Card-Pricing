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

const MICRO_OFFSETS = [
  [0, 0],
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
];

// Bounded in-memory LRU cache: key -> Uint8Array(workW * workH * 3)
const refThumbCache = new Map();
const resampleTapsCache = new Map();

export function clearVerifierCache() {
  refThumbCache.clear();
}

function resolveConfig(override) {
  const merged = { ...VERIFIER_CONFIG };
  let explicitW = false;
  let explicitH = false;
  let explicitShift = false;
  let explicitArtKeep = false;
  if (override) {
    for (const [k, v] of Object.entries(override)) {
      const canon = SNAKE_TO_CAMEL[k] || k;
      if (canon in merged && v !== undefined && v !== null) {
        merged[canon] = v;
        if (canon === 'workWidth') explicitW = true;
        else if (canon === 'workHeight') explicitH = true;
        else if (canon === 'maxShift') explicitShift = true;
        else if (canon === 'artKeep') explicitArtKeep = true;
      }
    }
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
    const imgData = ctx.getImageData(0, 0, w, h);
    return { data: imgData.data, width: w, height: h };
  }
  // ImageBitmap / HTMLImageElement / HTMLVideoElement
  const w = source.naturalWidth || source.videoWidth || source.width || 0;
  const h = source.naturalHeight || source.videoHeight || source.height || 0;
  if (w < 1 || h < 1) return null;
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(source, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  return { data: imgData.data, width: w, height: h };
}

function rgbaToRgbF32PremultBlack(rgba, w, h) {
  const n = w * h;
  const out = new Float32Array(n * 3);
  const inv255 = 1.0 / 255.0;
  for (let i = 0, p = 0, q = 0; i < n; i++, p += 4, q += 3) {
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
      const af = a * inv255;
      out[q] = rgba[p] * af;
      out[q + 1] = rgba[p + 1] * af;
      out[q + 2] = rgba[p + 2] * af;
    }
  }
  return out;
}

function resampleRgbF32(rgb, srcW, srcH, dstW, dstH) {
  if (srcW === dstW && srcH === dstH) return rgb;

  // Vertical pass: (srcH, srcW, 3) -> (dstH, srcW, 3)
  let tmp;
  if (srcH !== dstH) {
    const ty = build1dResampleTaps(srcH, dstH);
    tmp = new Float32Array(dstH * srcW * 3);
    const rowStride = srcW * 3;
    let wOff = 0;
    for (let y = 0; y < dstH; y++) {
      const j0 = ty.starts[y];
      const cnt = ty.counts[y];
      const dstRow = y * rowStride;
      for (let k = 0; k < cnt; k++) {
        const wt = ty.weights[wOff + k];
        const srcRow = (j0 + k) * rowStride;
        for (let c = 0; c < rowStride; c++) {
          tmp[dstRow + c] += wt * rgb[srcRow + c];
        }
      }
      wOff += cnt;
    }
  } else {
    tmp = rgb;
  }

  // Horizontal pass: (dstH, srcW, 3) -> (dstH, dstW, 3)
  if (srcW !== dstW) {
    const tx = build1dResampleTaps(srcW, dstW);
    const out = new Float32Array(dstH * dstW * 3);
    const srcStride = srcW * 3;
    const dstStride = dstW * 3;
    for (let y = 0; y < dstH; y++) {
      const sRow = y * srcStride;
      const dRow = y * dstStride;
      let wOff = 0;
      for (let x = 0; x < dstW; x++) {
        const j0 = tx.starts[x];
        const cnt = tx.counts[x];
        let r = 0;
        let g = 0;
        let b = 0;
        for (let k = 0; k < cnt; k++) {
          const wt = tx.weights[wOff + k];
          const p = sRow + (j0 + k) * 3;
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
  return tmp;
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

function localMeanBlur(arr, w, h, passes = 4) {
  let out = arr;
  for (let p = 0; p < passes; p++) {
    out = boxBlur3Float(out, w, h);
  }
  return out;
}

function glareDistanceWeights(luma, w, h, glareThr, sigmaD) {
  const n = w * h;
  const mask = new Uint8Array(n);
  let hasGlare = false;
  for (let i = 0; i < n; i++) {
    if (luma[i] > glareThr) {
      mask[i] = 1;
      hasGlare = true;
    }
  }
  const weights = new Float32Array(n);
  if (!hasGlare) {
    weights.fill(1.0);
    return weights;
  }

  const r = Math.max(1, Math.ceil(4.0 * sigmaD));
  const big = (r + 1) * (r + 1) * 4;
  const dx2 = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    dx2[i] = mask[i] ? 0 : big;
  }

  // 1D horizontal squared distance
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let d = 1; d <= r; d++) {
      const d2 = d * d;
      for (let x = d; x < w; x++) {
        if (mask[row + x - d] && d2 < dx2[row + x]) dx2[row + x] = d2;
      }
      for (let x = 0; x < w - d; x++) {
        if (mask[row + x + d] && d2 < dx2[row + x]) dx2[row + x] = d2;
      }
    }
  }

  // 1D vertical min-plus convolution
  const dist2 = new Float32Array(dx2);
  for (let d = 1; d <= r; d++) {
    const d2 = d * d;
    for (let y = d; y < h; y++) {
      const dstRow = y * w;
      const srcRow = (y - d) * w;
      for (let x = 0; x < w; x++) {
        const cand = dx2[srcRow + x] + d2;
        if (cand < dist2[dstRow + x]) dist2[dstRow + x] = cand;
      }
    }
    for (let y = 0; y < h - d; y++) {
      const dstRow = y * w;
      const srcRow = (y + d) * w;
      for (let x = 0; x < w; x++) {
        const cand = dx2[srcRow + x] + d2;
        if (cand < dist2[dstRow + x]) dist2[dstRow + x] = cand;
      }
    }
  }

  const inv2s2 = 1.0 / Math.max(2.0 * sigmaD * sigmaD, 1e-6);
  const maxD2 = r * r;
  for (let i = 0; i < n; i++) {
    const v = dist2[i];
    weights[i] = v > maxD2 ? 1.0 : 1.0 - Math.exp(-v * inv2s2);
  }
  return weights;
}

function computeFeatures(rgb, w, h) {
  const n = w * h;
  const inv255 = 1.0 / 255.0;
  const luma = new Float32Array(n);
  const rg = new Float32Array(n);
  const by = new Float32Array(n);

  for (let i = 0, p = 0; i < n; i++, p += 3) {
    const r = rgb[p];
    const g = rgb[p + 1];
    const b = rgb[p + 2];
    luma[i] = (0.299 * r + 0.587 * g + 0.114 * b) * inv255;
    rg[i] = (r - g) * inv255;
    by[i] = (0.5 * (r + g) - b) * inv255;
  }

  const lSmooth = localMeanBlur(luma, w, h, 4);
  const rgSmooth = localMeanBlur(rg, w, h, 4);
  const bySmooth = localMeanBlur(by, w, h, 4);

  const lLoc = new Float32Array(n);
  const rgLoc = new Float32Array(n);
  const byLoc = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    lLoc[i] = luma[i] - lSmooth[i];
    rgLoc[i] = rg[i] - rgSmooth[i];
    byLoc[i] = by[i] - bySmooth[i];
  }

  const gx = new Float32Array(n);
  const gy = new Float32Array(n);
  const gmag = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const ym = (y > 0 ? y - 1 : 0) * w;
    const yc = y * w;
    const yp = (y + 1 < h ? y + 1 : h - 1) * w;
    for (let x = 0; x < w; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < w ? x + 1 : w - 1;
      const p00 = luma[ym + xm];
      const p01 = luma[ym + x];
      const p02 = luma[ym + xp];
      const p10 = luma[yc + xm];
      const p12 = luma[yc + xp];
      const p20 = luma[yp + xm];
      const p21 = luma[yp + x];
      const p22 = luma[yp + xp];
      const gxv = (-p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22) * 0.25;
      const gyv = (-p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22) * 0.25;
      const idx = yc + x;
      gx[idx] = gxv;
      gy[idx] = gyv;
      gmag[idx] = Math.sqrt(gxv * gxv + gyv * gyv + 1e-12);
    }
  }

  return { luma, lLoc, gx, gy, gmag, rgLoc, byLoc };
}

/**
 * Deterministic sRGB -> CIE Lab (D65) warm-gold vs cool-silver chromaticity signature.
 * Stride-2 exact float64 parity mirror of `_compute_metallic_chroma_sig` in `ml/verifier.py`.
 */
function computeMetallicChromaSig(rgb, w, h, wGlare) {
  const sw = Math.ceil(w / 2);
  const sh = Math.ceil(h / 2);
  const [ix0, iy0, ix1, iy1] = boxCoords([0.03, 0.03, 0.97, 0.97], sw, sh);
  const [bx0, by0, bx1, by1] = boxCoords([0.02, 0.02, 0.98, 0.98], sw, sh);
  const [cx0, cy0, cx1, cy1] = boxCoords([0.10, 0.10, 0.90, 0.90], sw, sh);

  const eps = 216.0 / 24389.0;
  const kap = 24389.0 / 27.0;
  const inv116 = 1.0 / 116.0;
  const inv255 = 1.0 / 255.0;
  const inv1292 = 1.0 / 12.92;
  const inv1055 = 1.0 / 1.055;
  const invXn = 1.0 / 0.95047;
  const invZn = 1.0 / 1.08883;

  let wsum = 0;
  let sa = 0;
  let sb = 0;
  let goldW = 0;
  let silvW = 0;
  let wbsum = 0;
  let sba = 0;
  let sbb = 0;

  for (let sy = 0; sy < sh; sy++) {
    const inIntY = sy >= iy0 && sy < iy1;
    const inBdrY = sy >= by0 && sy < by1;
    const inCtrY = sy >= cy0 && sy < cy1;
    if (!inIntY && !inBdrY) continue;
    const row = (sy * 2) * w;
    for (let sx = 0; sx < sw; sx++) {
      const inInt = inIntY && sx >= ix0 && sx < ix1;
      const inBdr = inBdrY && sx >= bx0 && sx < bx1 && !(inCtrY && sx >= cx0 && sx < cx1);
      if (!inInt && !inBdr) continue;

      const idx = row + sx * 2;
      const p = idx * 3;
      let sr = rgb[p] * inv255;
      let sg = rgb[p + 1] * inv255;
      let sbv = rgb[p + 2] * inv255;
      if (sr < 0) sr = 0; else if (sr > 1) sr = 1;
      if (sg < 0) sg = 0; else if (sg > 1) sg = 1;
      if (sbv < 0) sbv = 0; else if (sbv > 1) sbv = 1;

      const lr = sr <= 0.04045 ? sr * inv1292 : Math.pow((sr + 0.055) * inv1055, 2.4);
      const lg = sg <= 0.04045 ? sg * inv1292 : Math.pow((sg + 0.055) * inv1055, 2.4);
      const lb = sbv <= 0.04045 ? sbv * inv1292 : Math.pow((sbv + 0.055) * inv1055, 2.4);

      const X = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) * invXn;
      const Y = 0.2126729 * lr + 0.7151522 * lg + 0.0721750 * lb;
      const Z = (0.0193339 * lr + 0.1191920 * lg + 0.9503041 * lb) * invZn;

      const fx = X > eps ? Math.cbrt(X) : (kap * X + 16.0) * inv116;
      const fy = Y > eps ? Math.cbrt(Y) : (kap * Y + 16.0) * inv116;
      const fz = Z > eps ? Math.cbrt(Z) : (kap * Z + 16.0) * inv116;

      const L = 116.0 * fy - 16.0;
      if (!(L > 10.0 && L < 95.0)) continue;
      const wt = wGlare ? wGlare[idx] : 1.0;
      if (wt === 0) continue;

      const a = 500.0 * (fx - fy);
      const b = 200.0 * (fy - fz);
      if (inInt) {
        wsum += wt;
        sa += wt * a;
        sb += wt * b;
        if (b > 26.0 && a > -10.0 && a < 34.0 && b > 1.15 * Math.abs(a)) {
          goldW += wt;
        }
        if (Math.hypot(a, b) < 12.0 && L > 38.0) {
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

function standardizeGlobal(feat, wArr, n) {
  let wsum = 0;
  let ml = 0;
  for (let i = 0; i < n; i++) {
    const wt = wArr[i];
    wsum += wt;
    ml += wt * feat.lLoc[i];
  }
  wsum = Math.max(wsum, 1e-6);
  ml /= wsum;

  let vl = 0;
  let vg = 0;
  let vgm = 0;
  for (let i = 0; i < n; i++) {
    const wt = wArr[i];
    const dl = feat.lLoc[i] - ml;
    vl += wt * dl * dl;
    const gxv = feat.gx[i];
    const gyv = feat.gy[i];
    vg += wt * (gxv * gxv + gyv * gyv);
    const gm = feat.gmag[i];
    vgm += wt * gm * gm;
  }
  const sl = Math.sqrt(vl / wsum + 1e-8);
  const gRms = Math.sqrt(vg / wsum + 1e-8);
  const gmRms = Math.sqrt(vgm / wsum + 1e-8);

  const lLoc = new Float32Array(n);
  const gx = new Float32Array(n);
  const gy = new Float32Array(n);
  const gmag = new Float32Array(n);
  const invSl = 1.0 / sl;
  const invG = 1.0 / gRms;
  const invGm = 1.0 / gmRms;
  for (let i = 0; i < n; i++) {
    lLoc[i] = (feat.lLoc[i] - ml) * invSl;
    gx[i] = feat.gx[i] * invG;
    gy[i] = feat.gy[i] * invG;
    gmag[i] = feat.gmag[i] * invGm;
  }
  return { lLoc, gx, gy, gmag };
}

function shiftArrayEdge(arr, w, h, dx, dy) {
  if (dx === 0 && dy === 0) return arr;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    let sy = y - dy;
    if (sy < 0) sy = 0;
    else if (sy >= h) sy = h - 1;
    const dRow = y * w;
    const sRow = sy * w;
    for (let x = 0; x < w; x++) {
      let sx = x - dx;
      if (sx < 0) sx = 0;
      else if (sx >= w) sx = w - 1;
      out[dRow + x] = arr[sRow + sx];
    }
  }
  return out;
}

function weightedNccFlat(a, b, wArr, n) {
  let wsum = 0;
  let sa = 0;
  let sb = 0;
  for (let i = 0; i < n; i++) {
    const wt = wArr[i];
    if (wt === 0) continue;
    wsum += wt;
    sa += wt * a[i];
    sb += wt * b[i];
  }
  if (wsum < 1e-4) return 0.0;
  const ma = sa / wsum;
  const mb = sb / wsum;
  let va = 0;
  let vb = 0;
  let cov = 0;
  for (let i = 0; i < n; i++) {
    const wt = wArr[i];
    if (wt === 0) continue;
    const da = a[i] - ma;
    const db = b[i] - mb;
    va += wt * da * da;
    vb += wt * db * db;
    cov += wt * da * db;
  }
  const denom = Math.sqrt(va * vb);
  if (denom < 1e-8) return 0.0;
  const v = cov / denom;
  return v < -1 ? -1 : v > 1 ? 1 : v;
}

function weightedGradOrientFlat(gxQ, gyQ, gxR, gyR, wArr, n) {
  let dot = 0;
  let nq = 0;
  let nr = 0;
  for (let i = 0; i < n; i++) {
    const wt = wArr[i];
    if (wt === 0) continue;
    const gxq = gxQ[i];
    const gyq = gyQ[i];
    const gxr = gxR[i];
    const gyr = gyR[i];
    dot += wt * (gxq * gxr + gyq * gyr);
    nq += wt * (gxq * gxq + gyq * gyq);
    nr += wt * (gxr * gxr + gyr * gyr);
  }
  const denom = Math.sqrt(nq * nr);
  if (denom < 1e-8) return 0.0;
  const v = dot / denom;
  return v < -1 ? -1 : v > 1 ? 1 : v;
}

function cauchyResidualSimFlat(qn, rn, wArr, n, tauScale) {
  let wsum = 0;
  let ssum = 0;
  const invT2 = 1.0 / Math.max(tauScale * tauScale, 1e-6);
  const ql = qn.lLoc;
  const qgx = qn.gx;
  const qgy = qn.gy;
  const qgm = qn.gmag;
  const rl = rn.lLoc;
  const rgx = rn.gx;
  const rgy = rn.gy;
  const rgm = rn.gmag;

  for (let i = 0; i < n; i++) {
    const wt = wArr[i];
    if (wt === 0) continue;
    const dl = ql[i] - rl[i];
    const dgx = qgx[i] - rgx[i];
    const dgy = qgy[i] - rgy[i];
    const dm = qgm[i] - rgm[i];
    const e2 = 0.45 * dl * dl + 0.35 * (dgx * dgx + dgy * dgy) + 0.20 * dm * dm;
    wsum += wt;
    ssum += wt / (1.0 + e2 * invT2);
  }
  if (wsum < 1e-5) return 0.5;
  return ssum / wsum;
}

function findBestShift(qf, rf, wq, w, h, interiorBox, maxShift) {
  const [x0, y0, x1, y1] = boxCoords(interiorBox, w, h);
  const qGx = qf.gx;
  const qGy = qf.gy;
  const qGm = qf.gmag;
  const rGx = rf.gx;
  const rGy = rf.gy;
  const rGm = rf.gmag;

  let bestS = -2.0;
  let bestDx = 0;
  let bestDy = 0;
  for (let dy = -maxShift; dy <= maxShift; dy++) {
    const qy0 = Math.max(y0, dy);
    const qy1 = Math.min(y1, h + dy);
    for (let dx = -maxShift; dx <= maxShift; dx++) {
      const qx0 = Math.max(x0, dx);
      const qx1 = Math.min(x1, w + dx);
      if (qx1 <= qx0 || qy1 <= qy0) continue;

      // Fused Pass 1: grad orient + means of gmag
      let wsum = 0;
      let dot = 0;
      let nq = 0;
      let nr = 0;
      let sa = 0;
      let sb = 0;
      for (let y = qy0; y < qy1; y++) {
        const qRow = y * w;
        const rRow = (y - dy) * w;
        for (let x = qx0; x < qx1; x++) {
          const qIdx = qRow + x;
          const wt = wq[qIdx];
          if (wt === 0) continue;
          const rIdx = rRow + x - dx;
          const gxq = qGx[qIdx];
          const gyq = qGy[qIdx];
          const gxr = rGx[rIdx];
          const gyr = rGy[rIdx];
          wsum += wt;
          dot += wt * (gxq * gxr + gyq * gyr);
          nq += wt * (gxq * gxq + gyq * gyq);
          nr += wt * (gxr * gxr + gyr * gyr);
          sa += wt * qGm[qIdx];
          sb += wt * rGm[rIdx];
        }
      }

      let s = 0.0;
      if (wsum >= 1e-4) {
        const denG = Math.sqrt(nq * nr);
        let sOri = denG >= 1e-8 ? dot / denG : 0.0;
        if (sOri < -1) sOri = -1;
        else if (sOri > 1) sOri = 1;

        const ma = sa / wsum;
        const mb = sb / wsum;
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
            const da = qGm[qIdx] - ma;
            const db = rGm[rRow + x - dx] - mb;
            const wda = wt * da;
            va += wda * da;
            vb += wt * db * db;
            cov += wda * db;
          }
        }
        const denM = Math.sqrt(va * vb);
        let sMag = denM >= 1e-8 ? cov / denM : 0.0;
        if (sMag < -1) sMag = -1;
        else if (sMag > 1) sMag = 1;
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

function scoreZone(qf, rf, wq, w, h, box, dx, dy, tau, minMass, useCauchy, useChroma, validArea = null) {
  const [x0, y0, x1, y1] = boxCoords(box, w, h);
  const qx0 = Math.max(x0, dx);
  const qy0 = Math.max(y0, dy);
  const qx1 = Math.min(x1, w + dx);
  const qy1 = Math.min(y1, h + dy);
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

  // Fused Pass 1: mass, grad orient, and means for gmag, lLoc (+ chroma if enabled)
  let wsum = 0;
  let dot = 0;
  let nq = 0;
  let nr = 0;
  let sGmA = 0;
  let sGmB = 0;
  let sLA = 0;
  let sLB = 0;
  let sRgA = 0;
  let sRgB = 0;
  let sByA = 0;
  let sByB = 0;
  for (let y = qy0; y < qy1; y++) {
    const qRow = y * w;
    const rRow = (y - dy) * w;
    for (let x = qx0; x < qx1; x++) {
      const qIdx = qRow + x;
      const wt = wq[qIdx];
      if (wt === 0) continue;
      const rIdx = rRow + x - dx;
      const gxq = qGx[qIdx];
      const gyq = qGy[qIdx];
      const gxr = rGx[rIdx];
      const gyr = rGy[rIdx];
      wsum += wt;
      dot += wt * (gxq * gxr + gyq * gyr);
      nq += wt * (gxq * gxq + gyq * gyq);
      nr += wt * (gxr * gxr + gyr * gyr);
      sGmA += wt * qGm[qIdx];
      sGmB += wt * rGm[rIdx];
      sLA += wt * qLl[qIdx];
      sLB += wt * rLl[rIdx];
      if (useChroma) {
        sRgA += wt * qRg[qIdx];
        sRgB += wt * rRg[rIdx];
        sByA += wt * qBy[qIdx];
        sByB += wt * rBy[rIdx];
      }
    }
  }
  const mass = wsum / area;
  if (mass < minMass || wsum < 1e-4) return 0.5;

  const denG = Math.sqrt(nq * nr);
  let gOri = denG >= 1e-8 ? dot / denG : 0.0;
  if (gOri < -1) gOri = -1;
  else if (gOri > 1) gOri = 1;

  const mGmA = sGmA / wsum;
  const mGmB = sGmB / wsum;
  const mLA = sLA / wsum;
  const mLB = sLB / wsum;
  const mRgA = useChroma ? sRgA / wsum : 0;
  const mRgB = useChroma ? sRgB / wsum : 0;
  const mByA = useChroma ? sByA / wsum : 0;
  const mByB = useChroma ? sByB / wsum : 0;

  // Fused Pass 2: variances & covariances for gmag, lLoc (+ chroma if enabled)
  let vGmA = 0;
  let vGmB = 0;
  let cGm = 0;
  let vLA = 0;
  let vLB = 0;
  let cL = 0;
  let vRgA = 0;
  let vRgB = 0;
  let cRg = 0;
  let vByA = 0;
  let vByB = 0;
  let cBy = 0;
  for (let y = qy0; y < qy1; y++) {
    const qRow = y * w;
    const rRow = (y - dy) * w;
    for (let x = qx0; x < qx1; x++) {
      const qIdx = qRow + x;
      const wt = wq[qIdx];
      if (wt === 0) continue;
      const rIdx = rRow + x - dx;

      const dGmA = qGm[qIdx] - mGmA;
      const dGmB = rGm[rIdx] - mGmB;
      vGmA += wt * dGmA * dGmA;
      vGmB += wt * dGmB * dGmB;
      cGm += wt * dGmA * dGmB;

      const dLA = qLl[qIdx] - mLA;
      const dLB = rLl[rIdx] - mLB;
      vLA += wt * dLA * dLA;
      vLB += wt * dLB * dLB;
      cL += wt * dLA * dLB;

      if (useChroma) {
        const dRgA = qRg[qIdx] - mRgA;
        const dRgB = rRg[rIdx] - mRgB;
        vRgA += wt * dRgA * dRgA;
        vRgB += wt * dRgB * dRgB;
        cRg += wt * dRgA * dRgB;

        const dByA = qBy[qIdx] - mByA;
        const dByB = rBy[rIdx] - mByB;
        vByA += wt * dByA * dByA;
        vByB += wt * dByB * dByB;
        cBy += wt * dByA * dByB;
      }
    }
  }

  const denGm = Math.sqrt(vGmA * vGmB);
  let gMag = denGm >= 1e-8 ? cGm / denGm : 0.0;
  if (gMag < -1) gMag = -1;
  else if (gMag > 1) gMag = 1;

  let lNcc;
  if (useCauchy) {
    const invSa = 1.0 / Math.sqrt(vLA / wsum + 1e-8);
    const invSb = 1.0 / Math.sqrt(vLB / wsum + 1e-8);
    const inv3Tau = 1.0 / (3.0 * Math.max(tau, 1e-4));
    let rwSum = 0;
    let sza = 0;
    let szb = 0;
    for (let y = qy0; y < qy1; y++) {
      const qRow = y * w;
      const rRow = (y - dy) * w;
      for (let x = qx0; x < qx1; x++) {
        const qIdx = qRow + x;
        const wt = wq[qIdx];
        if (wt === 0) continue;
        const za = (qLl[qIdx] - mLA) * invSa;
        const zb = (rLl[rRow + x - dx] - mLB) * invSb;
        const e = (za - zb) * inv3Tau;
        const wr = wt / (1.0 + e * e);
        rwSum += wr;
        sza += wr * za;
        szb += wr * zb;
      }
    }
    if (rwSum < 1e-4) {
      lNcc = 0.0;
    } else {
      const mza = sza / rwSum;
      const mzb = szb / rwSum;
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
          const za = (qLl[qIdx] - mLA) * invSa;
          const zb = (rLl[rRow + x - dx] - mLB) * invSb;
          const e = (za - zb) * inv3Tau;
          const wr = wt / (1.0 + e * e);
          const da = za - mza;
          const db = zb - mzb;
          va += wr * da * da;
          vb += wr * db * db;
          cov += wr * da * db;
        }
      }
      const denL = Math.sqrt(va * vb);
      lNcc = denL >= 1e-8 ? cov / denL : 0.0;
      if (lNcc < -1) lNcc = -1;
      else if (lNcc > 1) lNcc = 1;
    }
  } else {
    const denL = Math.sqrt(vLA * vLB);
    lNcc = denL >= 1e-8 ? cL / denL : 0.0;
    if (lNcc < -1) lNcc = -1;
    else if (lNcc > 1) lNcc = 1;
  }

  let raw;
  if (useChroma) {
    const denRg = Math.sqrt(vRgA * vRgB);
    let nccRg = denRg >= 1e-8 ? cRg / denRg : 0.0;
    if (nccRg < -1) nccRg = -1;
    else if (nccRg > 1) nccRg = 1;

    const denBy = Math.sqrt(vByA * vByB);
    let nccBy = denBy >= 1e-8 ? cBy / denBy : 0.0;
    if (nccBy < -1) nccBy = -1;
    else if (nccBy > 1) nccBy = 1;

    raw = 0.35 * gOri + 0.25 * gMag + 0.28 * lNcc + 0.06 * nccRg + 0.06 * nccBy;
  } else {
    raw = 0.40 * gOri + 0.25 * gMag + 0.35 * lNcc;
  }
  const mapped = 0.5 * (raw + 1.0);
  return mapped < 0 ? 0 : mapped > 1 ? 1 : mapped;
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

async function fetchRefRgbF32(cand, workW, workH, timeoutMs, cacheMax) {
  const imageBase = String(cand?.imageBase || '').replace(/\/+$/, '');
  if (!imageBase) return null;

  const cacheKey = `${imageBase}|${workW}x${workH}`;
  if (refThumbCache.has(cacheKey)) {
    const cached = refThumbCache.get(cacheKey);
    refThumbCache.delete(cacheKey);
    refThumbCache.set(cacheKey, cached);
    return Float32Array.from(cached);
  }

  const url = /\.(?:webp|png|jpe?g|avif)$/i.test(imageBase) ? imageBase : `${imageBase}/low.webp`;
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
  const rgbSrc = rgbaToRgbF32PremultBlack(srcRgba.data, srcRgba.width, srcRgba.height);
  const rgbSmall = resampleRgbF32(rgbSrc, srcRgba.width, srcRgba.height, workW, workH);

  // Store compact uint8 in bounded LRU (~62 KB per card)
  const thumbU8 = new Uint8Array(rgbSmall.length);
  for (let i = 0; i < rgbSmall.length; i++) {
    const v = Math.round(rgbSmall[i]);
    thumbU8[i] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  refThumbCache.set(cacheKey, thumbU8);
  while (refThumbCache.size > Math.max(1, cacheMax)) {
    const oldest = refThumbCache.keys().next().value;
    refThumbCache.delete(oldest);
  }
  return Float32Array.from(thumbU8);
}

async function loadCandidateRgbF32(cand, options, workW, workH, timeoutMs, cacheMax) {
  const refCanvases = options?.refCanvases;
  if (refCanvases) {
    const cid = String(cand?.id || '');
    const ibase = String(cand?.imageBase || '');
    const src = refCanvases instanceof Map
      ? (refCanvases.get(cid) ?? (ibase ? refCanvases.get(ibase) : null))
      : (refCanvases[cid] ?? (ibase ? refCanvases[ibase] : null));
    if (!src) return null;
    const rgba = sourceToRgba(src);
    if (!rgba) return null;
    const rgbSrc = rgbaToRgbF32PremultBlack(rgba.data, rgba.width, rgba.height);
    return resampleRgbF32(rgbSrc, rgba.width, rgba.height, workW, workH);
  }

  if (typeof options?.refLoader === 'function') {
    try {
      const src = await options.refLoader(cand);
      if (!src) return null;
      const rgba = sourceToRgba(src);
      if (!rgba) return null;
      const rgbSrc = rgbaToRgbF32PremultBlack(rgba.data, rgba.width, rgba.height);
      return resampleRgbF32(rgbSrc, rgba.width, rgba.height, workW, workH);
    } catch {
      return null;
    }
  }

  return fetchRefRgbF32(cand, workW, workH, timeoutMs, cacheMax);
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

  const qRgbSrc = rgbaToRgbF32PremultBlack(qRgba.data, qRgba.width, qRgba.height);
  const qRgb = resampleRgbF32(qRgbSrc, qRgba.width, qRgba.height, workW, workH);
  const qf = computeFeatures(qRgb, workW, workH);
  const wq = glareDistanceWeights(qf.luma, workW, workH, glareThr, sigmaD);

  const rawIn = options?.rawQueryCanvas ?? options?.rawQuery ?? options?.raw_query_pil ?? queryCanvas?._rawCanvas ?? null;
  let qRawRgb = qRgb;
  if (rawIn) {
    const rawRgba = sourceToRgba(rawIn);
    if (rawRgba && rawRgba.width >= 8 && rawRgba.height >= 8) {
      const rawSrc = rgbaToRgbF32PremultBlack(rawRgba.data, rawRgba.width, rawRgba.height);
      qRawRgb = resampleRgbF32(rawSrc, rawRgba.width, rawRgba.height, workW, workH);
    }
  }
  const qChromaSig = computeMetallicChromaSig(qRawRgb, workW, workH, wq);

  const [ix0, iy0, ix1, iy1] = boxCoords(interiorBox, workW, workH);
  const intMask = new Float32Array(n);
  const wInt = new Float32Array(n);
  let intSum = 0;
  const intArea = Math.max(1, (ix1 - ix0) * (iy1 - iy0));
  for (let y = iy0; y < iy1; y++) {
    const row = y * workW;
    for (let x = ix0; x < ix1; x++) {
      const idx = row + x;
      intMask[idx] = 1.0;
      const wt = wq[idx];
      wInt[idx] = wt;
      intSum += wt;
    }
  }
  const validMass = intSum / intArea;

  if (validMass < minMass) {
    return candidates.map((c) => neutralEntry(String(c?.id || ''), validMass));
  }

  const [ax0, ay0, ax1, ay1] = boxCoords(cfg.artBox, workW, workH);
  const [sx0, sy0, sx1, sy1] = boxCoords(cfg.setSymbolBox, workW, workH);
  let wqNonArt = null;
  let nonArtIntArea = 1;
  let qBodG = 1e-4;
  if (sameArt) {
    wqNonArt = new Float32Array(wq);
    for (let y = ay0; y < ay1; y++) {
      const row = y * workW;
      for (let x = ax0; x < ax1; x++) {
        wqNonArt[row + x] = 0.0;
      }
    }
    let cnt = 0;
    let naWsum = 0;
    let naGsum = 0;
    for (let y = iy0; y < iy1; y++) {
      const row = y * workW;
      for (let x = ix0; x < ix1; x++) {
        if (!(x >= ax0 && x < ax1 && y >= ay0 && y < ay1)) {
          cnt++;
          const idx = row + x;
          const wt = wqNonArt[idx];
          naWsum += wt;
          naGsum += wt * qf.gmag[idx];
        }
      }
    }
    nonArtIntArea = Math.max(1, cnt);
    qBodG = Math.max(1e-4, naGsum / Math.max(1e-4, naWsum));
  }

  const qn = standardizeGlobal(qf, wInt, n);

  // Fetch / load top `maxPrints` references in parallel (non-blocking & offline-safe)
  const activeCands = candidates.slice(0, maxPrints);
  const refRgbs = await Promise.all(
    activeCands.map((cand) => loadCandidateRgbF32(cand, options, workW, workH, timeoutMs, cacheMax))
  );

  const normList = [];
  const shifts = [];
  const absScores = [];
  const refChromaSigs = [];
  const refSymRatios = [];
  const qSymRatios = [];
  const results = [];

  for (let i = 0; i < candidates.length; i++) {
    const cand = candidates[i];
    const cid = String(cand?.id || '');
    const rRgb = i < refRgbs.length ? refRgbs[i] : null;
    if (!rRgb) {
      normList.push(null);
      shifts.push([0, 0]);
      absScores.push(0.5);
      refChromaSigs.push(null);
      refSymRatios.push(null);
      qSymRatios.push(null);
      results.push(neutralEntry(cid, validMass));
      continue;
    }

    const rf = computeFeatures(rRgb, workW, workH);
    const [dx, dy] = findBestShift(qf, rf, wq, workW, workH, interiorBox, maxShift);
    const rn = standardizeGlobal(rf, intMask, n);
    normList.push(rn);
    shifts.push([dx, dy]);
    refChromaSigs.push(computeMetallicChromaSig(rRgb, workW, workH, null));

    if (sameArt) {
      let rBodSum = 0;
      for (let y = iy0; y < iy1; y++) {
        const row = y * workW;
        for (let x = ix0; x < ix1; x++) {
          if (!(x >= ax0 && x < ax1 && y >= ay0 && y < ay1)) {
            rBodSum += rf.gmag[row + x];
          }
        }
      }
      const rBodG = Math.max(1e-4, rBodSum / nonArtIntArea);
      let rSymSum = 0;
      const symArea = Math.max(1, (sy1 - sy0) * (sx1 - sx0));
      for (let y = sy0; y < sy1; y++) {
        const row = y * workW;
        for (let x = sx0; x < sx1; x++) {
          rSymSum += rf.gmag[row + x];
        }
      }
      const rSymR = (rSymSum / symArea) / rBodG;

      const qx0S = Math.max(0, Math.min(workW - 1, sx0 + dx));
      const qy0S = Math.max(0, Math.min(workH - 1, sy0 + dy));
      const qx1S = Math.max(qx0S + 1, Math.min(workW, sx1 + dx));
      const qy1S = Math.max(qy0S + 1, Math.min(workH, sy1 + dy));
      let qws = 0;
      let qgs = 0;
      for (let y = qy0S; y < qy1S; y++) {
        const row = y * workW;
        for (let x = qx0S; x < qx1S; x++) {
          const idx = row + x;
          const wt = wq[idx];
          qws += wt;
          qgs += wt * qf.gmag[idx];
        }
      }
      const qSymR = qws >= 10.0 ? (qgs / qws) / qBodG : null;
      refSymRatios.push(rSymR);
      qSymRatios.push(qSymR);
    } else {
      refSymRatios.push(null);
      qSymRatios.push(null);
    }

    const artS = scoreZone(qf, rf, wq, workW, workH, cfg.artBox, dx, dy, tau, minMass, true, true);

    const bestBand = (box) => {
      let bestV = -1.0;
      for (let k = 0; k < MICRO_OFFSETS.length; k++) {
        const [ddx, ddy] = MICRO_OFFSETS[k];
        const v = scoreZone(qf, rf, wq, workW, workH, box, dx + ddx, dy + ddy, tau, minMass, false, false);
        if (v > bestV) bestV = v;
      }
      return bestV;
    };

    const hdrS = bestBand(cfg.headerBox);
    const midS = bestBand(cfg.midBandBox);
    const midRS = bestBand(cfg.midRightBox);
    const bandS = 0.35 * hdrS + 0.35 * midS + 0.30 * midRS;

    const ftrFull = bestBand(cfg.footerBox);
    const ftrL = bestBand(cfg.footerLeftBox);
    const ftrR = bestBand(cfg.footerRightBox);
    const ftrS = 0.40 * ftrFull + 0.30 * ftrL + 0.30 * ftrR;

    let absScore;
    if (sameArt) {
      const nonArtIntS = scoreZone(
        qf, rf, wqNonArt, workW, workH, interiorBox, dx, dy, tau, minMass, true, true, nonArtIntArea
      );
      absScore = nonArtIntS;
    } else {
      const intS = scoreZone(qf, rf, wq, workW, workH, interiorBox, dx, dy, tau, minMass, true, true);
      absScore = 0.36 * artS + 0.24 * intS + 0.20 * bandS + 0.20 * ftrS;
    }
    absScores.push(absScore);
    results.push({
      id: cid,
      score: absScore,
      artScore: artS,
      bandScore: bandS,
      footerScore: ftrS,
      validMass,
      alignmentShift: [dx, dy],
      ok: true,
    });
  }

  // CardCorpus pairwise soft-Cauchy discriminative refinement
  const validIdxs = [];
  for (let i = 0; i < results.length; i++) {
    if (results[i].ok) validIdxs.push(i);
  }

  if (validIdxs.length >= 2) {
    const [bx0, by0, bx1, by1] = boxCoords([0.04, 0.03, 0.96, 0.96], workW, workH);
    const baseW = new Float32Array(n);
    const totalArea = Math.max(1, (by1 - by0) * (bx1 - bx0));
    for (let y = by0; y < by1; y++) {
      const row = y * workW;
      for (let x = bx0; x < bx1; x++) {
        baseW[row + x] = wq[row + x];
      }
    }

    const aligned = new Map();
    for (const i of validIdxs) {
      const rn = normList[i];
      const [dx, dy] = shifts[i];
      aligned.set(i, {
        lLoc: shiftArrayEdge(rn.lLoc, workW, workH, dx, dy),
        gx: shiftArrayEdge(rn.gx, workW, workH, dx, dy),
        gy: shiftArrayEdge(rn.gy, workW, workH, dx, dy),
        gmag: shiftArrayEdge(rn.gmag, workW, workH, dx, dy),
      });
    }

    const qMicro = MICRO_OFFSETS.map(([ddx, ddy]) => ({
      lLoc: shiftArrayEdge(qn.lLoc, workW, workH, ddx, ddy),
      gx: shiftArrayEdge(qn.gx, workW, workH, ddx, ddy),
      gy: shiftArrayEdge(qn.gy, workW, workH, ddx, ddy),
      gmag: shiftArrayEdge(qn.gmag, workW, workH, ddx, ddy),
    }));

    const advSum = new Float64Array(results.length);
    const advMin = new Float64Array(results.length);
    advMin.fill(Infinity);
    const advCnt = new Float64Array(results.length);
    const tauS = Math.max(tau * 3.0, 1e-4);
    const tauS2 = tauS * tauS;
    const wIJ = new Float32Array(n);

    for (let ap = 0; ap < validIdxs.length; ap++) {
      const i = validIdxs[ap];
      const ri = aligned.get(i);
      for (let bp = ap + 1; bp < validIdxs.length; bp++) {
        const j = validIdxs[bp];
        const rj = aligned.get(j);

        let wSumIJ = 0;
        let nArtValid = 0;
        let nArtDiff = 0;
        for (let y = 0; y < workH; y++) {
          const inArtY = sameArt && y >= ay0 && y < ay1;
          const row = y * workW;
          for (let x = 0; x < workW; x++) {
            const p = row + x;
            const bw = baseW[p];
            if (bw === 0) {
              wIJ[p] = 0;
              continue;
            }
            const dl = ri.lLoc[p] - rj.lLoc[p];
            const dgx = ri.gx[p] - rj.gx[p];
            const dgy = ri.gy[p] - rj.gy[p];
            const dm = ri.gmag[p] - rj.gmag[p];
            const d2 = 0.45 * dl * dl + 0.35 * (dgx * dgx + dgy * dgy) + 0.20 * dm * dm;
            const softM = d2 / (d2 + tauS2);
            if (inArtY && x >= ax0 && x < ax1) {
              nArtValid++;
              if (softM > 0.5) nArtDiff++;
            }
            const wt = bw * softM * softM;
            wIJ[p] = wt;
            wSumIJ += wt;
          }
        }

        // CardCorpus holo-art masking: zero out artBox when foil/art diffs dominate
        if (sameArt && nArtValid > 0 && (nArtDiff / nArtValid) >= artKeepThr) {
          for (let y = ay0; y < ay1; y++) {
            const row = y * workW;
            for (let x = ax0; x < ax1; x++) {
              const p = row + x;
              wSumIJ -= wIJ[p];
              wIJ[p] = 0;
            }
          }
        }

        let hasSig = (wSumIJ / totalArea) >= minMass;
        let margin = 0.0;
        if (hasSig) {
          let bestTop = -1.0;
          let cSi = 0.5;
          let cSj = 0.5;
          for (let m = 0; m < qMicro.length; m++) {
            const qm = qMicro[m];
            const si = cauchyResidualSimFlat(qm, ri, wIJ, n, tauS);
            const sj = cauchyResidualSimFlat(qm, rj, wIJ, n, tauS);
            const top = si >= sj ? si : sj;
            if (top > bestTop) {
              bestTop = top;
              cSi = si;
              cSj = sj;
            }
          }
          const mCauchy = (cSi - cSj) * 2.0;

          const siL = weightedNccFlat(qn.lLoc, ri.lLoc, wIJ, n);
          const sjL = weightedNccFlat(qn.lLoc, rj.lLoc, wIJ, n);
          const siG = weightedGradOrientFlat(qn.gx, qn.gy, ri.gx, ri.gy, wIJ, n);
          const sjG = weightedGradOrientFlat(qn.gx, qn.gy, rj.gx, rj.gy, wIJ, n);
          const mNcc = 0.5 * (siL + siG) - 0.5 * (sjL + sjG);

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
    for (const i of validIdxs) {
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
}
