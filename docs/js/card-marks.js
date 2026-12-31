/**
 * Browser-side vintage Pokémon card marks detector (pure zero-build ES6 module).
 *
 * 100% dual-parity mirror of `ml/marks.py`:
 *   - detectEditionStamp(crop)
 *   - detectEcardReverse(crop)
 *   - detectCardMarks(crop, cardMeta)
 *   - ecardReading(result)
 *   - Constants: FRAME_W, FRAME_H, EDITION_SETS, ECARD_SETS,
 *                STAMP_THRESHOLD, BARS_BOTTOM, BARS_LEFT, STANDARD_THRESHOLD
 *
 * Zero dependencies, zero external template files, zero network calls.
 * Every Canvas `getContext('2d')` call uses `{ willReadFrequently: true }`.
 *
 * Attribution (Apache-2.0):
 *   Algorithm and the embedded 48x36 grayscale 1st Edition stamp template
 *   (`EDITION_STAMP_B64`, sha256 9db211dbd5a7d3a4a3ef436037a2562501df42917e597f1476e285d8cb105b26)
 *   are adapted from `cardcorpus/pokemon-card-scanner` (`cardcorpus_scanner/marks.py`
 *   and `cardcorpus_scanner/edition-stamp.png`), licensed under the Apache License,
 *   Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
 *   Changes from upstream:
 *     - Embedded the 48x36 grayscale template directly as base64 (no file I/O).
 *     - Replaced OpenCV calls with pure JS Float64 2D-FFT masked TM_CCOEFF_NORMED,
 *       exact separable sparse area/bilinear resampling, and exact separable
 *       BORDER_REFLECT_101 Gaussian blurs + Parseval-equivalent band-pass DFT.
 *     - Added smart set gating (`detectCardMarks`) and automatic `_ocrCanvas`
 *       upgrade for crisp 600x825 detail.
 */

export const FRAME_W = 600;
export const FRAME_H = 825;

export const EDITION_SETS = Object.freeze([
  'base1',
  'base2',
  'base3',
  'base5',
  'gym1',
  'gym2',
  'neo1',
  'neo2',
  'neo3',
  'neo4',
]);

export const ECARD_SETS = Object.freeze([
  'ecard1',
  'ecard2',
  'ecard3',
]);

const EDITION_SET_LOOKUP = new Set(EDITION_SETS);
const ECARD_SET_LOOKUP = new Set(ECARD_SETS);

// --- 1st Edition stamp constants (verbatim CardCorpus 600x825 coordinates) ---
const TPL_W = 48;
const TPL_H = 36;
const STAMP_REGIONS = [
  ['pokemon', 0, 110, 355, 510, [0.9, 1.0, 1.1]],
  ['trainer', 60, 180, 700, 800, [0.6, 0.7, 0.8, 0.9]],
  ['energy', 450, 595, 15, 125, [0.6, 0.7, 0.8, 0.9, 1.0]],
];
const MASK_DARK = 110;
const MASK_GROW = 5;
export const STAMP_THRESHOLD = 0.60;

// --- e-Card reverse holo constants (verbatim CardCorpus 600x825 coordinates) ---
const ECARD_BOTTOM = [260, 540, 735, 825, 30];
const ECARD_LEFT = [80, 720, 0, 75, 30];
const ECARD_PERIODS = [12.0, 28.0];
const ECARD_SLIDE_STEP = 3;
export const BARS_BOTTOM = 0.75;
export const BARS_LEFT = 0.72;
export const STANDARD_THRESHOLD = 0.60;

// Embedded raw 48x36 uint8 grayscale pixels (1,728 bytes) from Apache-2.0
// cardcorpus_scanner/edition-stamp.png.
const EDITION_STAMP_B64 =
  'qqqpqqqqqqusq6qop6ioqamoqKinpqamp6ampKKfnZqYlpKPjImFgX15dXFua2llq6qrq6qrq6yuraypqqmrqqmop6imp6Sb' +
  'mpiZk5Gan5yamZWRjYqJhIB8eXVyb2xrqqqqqqqqqqutrauqq6utq6qqp6anpo1dUVRTS1F+nqCTj5STj4yJhYWAe3h0cnBt' +
  'qqqqqaqqrKysrKurq6usrauYgYOiqX47JCIhIjl2pJdiUXGNk5CMiYaDf316d3VzqqqqqqurrKurrKytra6srJ5sOEiLq5dw' +
  'UiwmSnWVpoI3IlWKlpOPi4iHhYJ+fHt6qqqqq6qqqqysrK2sra2sraRuKCpvpayhfTUoZp6poWsoKGmUl5WTkY6LiIaEgoB/' +
  'q6urq6urq62ura2sr66tra6MQiNOkqyrhDQlZqOokU8gPYGcm5iVkJGQjYqJhYWDrKytra6trK2trq+tpqCjqrSnZigzdqav' +
  'hzclYaGmfzchVpKglIFrYGyAkI6KiomHra2trq+vrq2usKeJZVNffqKyiTsiVJmzizkiXKGgZSUscZ6Ua0EmISxPgJGQj46K' +
  'rq6tra+wr62xpntFKSEiNmSapF4kNH2tjjcgWaGTSB5AippoMRkmMyQrZJCUkpCPrq6urq6ura+ofUAkPVlCIi1po4M0IFmg' +
  'lUw3Z6CCMx9cm4A6GzNqeUAiUo6Yl5SUrq6vr6+vra6eYykhSYeJTyI8jJxTM1+Yl3Jld5OBUUl+nF4hLXOaejUiWZKcmpmX' +
  'rq6vsK+vra2ohlIqJ1SKgTspdqyQc21lUkI7PEhUYHSboFEeRIZ9QR44eZ6fnZybrq+vr6+urq2sqZBdLB9LajoteqqLXDol' +
  'Hh0bGBkgLUZvjGImKUQyGy9nl6KgoZ+dr7CwsK+ur62rra2WYy4hLSVGhnlFJRwaGBkfKiQcHB8wVmdGJhsfOWmZqaaloqGi' +
  'r6+wsK+ur7GwrrOvmWo2HDZrcDsfHBwgKjxcdEshHB0cKExsZ1ZjhqGqoZWJe4Sgr66vrq6ql5Kjra2vsKBvRmp6Qh4cHiNF' +
  'cI6mpV4hGx4dHCxjmJ+XkoVzXk4/MFGUr62urq6fX0V5j3+PoZSFho9bJBwdHCdNcpizplwjHR0dHR84f5BWOS4mIx8cIE2U' +
  'rq2urq+XRS1waDZhiE5Iin81HR0cHB8oPH2up1wiHBwbHhwiVXg3HSUiHx4lSXuira6urrCOPzJmUilgfzMzhGMmHR0cHB0c' +
  'Lnewp10iGxwaHB0cOndxYFIxISM5Wm6JrK2ur66BNSM9MyZMWipBhVAfHRwbHR8dL3ewp10iGxwaGx4cLXqbdEgmHiEnKy9b' +
  'rKysrKZ2NiEiHRwjJB1RhUMcHRwcGx8eLnaupVwjHBwbGx0eJWiDQRsZHyAlKjVjrKysq6iPc2VXS0IzJilhhT4dHx0cHB8e' +
  'L3eupVwiGxscHR0dI2B3MyM3RlVoeoibrK2trKupqqedlo+Bc2yGjUIfHx0cHR8eLniupFsiHB0dHR8eJ2qTc3eKlaCnq6+w' +
  'rKysrKurra2qqqqmpaOmmE4iHx8dHR8eMHivpVsjHh4dHiAhL3asqayusK+urq2traytrKuqqqmmqKimqqmsoWApHh8cHSEf' +
  'L3ewplsiHh8dHyEhPYiwsbGwrq2tra2sra2trKqpp6ampqamqaipp3o3Hh8eHR8dLXavpVohHR8fICAmVJuyr6+tra2ura2s' +
  'rK6tq6mnp6empqeoqKioqpRXJh0gHx4nRISwqG02Ix4gISE4eqyyr6+vrq6vrq6trK2tq6qop6enp6iop6imqaeAQSIeISlO' +
  'epypppBrPiYhIC5hnbOwr7Cvr6+vrq2trKysq6yrqKioqKinp6inqK2hbzohHSVDXGFeYGFVNiEfK1ORs7OvsLCwsLCura2t' +
  'ra2srK2sqamop6enqamqqKqsmm9CJhsgJCQjIyYlHx8wVoqutLCxs7GwsbCurq2ur62rrKyrqqmpqKioqaqqqqmrrKB8UzIj' +
  'Hh0bGxseKEBokq6zr6+xsrCxsbCvrq6trqyrrKupqqqqqqmrq6yqq6uqrK2nlHddSDw0NT5QaIajsrSwr7CwsK+wsLGwr62s' +
  'q6qqq6qpq6ysrKysra6tra2trq2uramhmI2Fho+bpa2zsrCvsLCvr6+vr7CwrqyrqKmqq6qpq62trK2sra6vra2trKqqra+x' +
  'sK6sra6urq6urq6vr6+vr6+ur6+vr6yrqKmqq6usrK2rqqqrrK6vrKuqq6qpqq2vsLCwsLCura2trq6vr66vrq+vr66ura2t';

const resampleTapsCache = new Map();
const fftMetaCache = new Map();
const gaussKernelCache = new Map();
const dftTableCache = new Map();
let stampPlanCache = null;

function round4(x) {
  const r = Math.round(x * 1e4) / 1e4;
  return r === 0 ? 0.0 : r;
}

function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

function skippedResult() {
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

function selectBestSource(crop) {
  if (!crop) return null;
  const ocrCanvas = crop._ocrCanvas;
  if (ocrCanvas && typeof ocrCanvas.width === 'number' && ocrCanvas.width >= (crop.width || 0) && ocrCanvas.width > 0) {
    return ocrCanvas;
  }
  return crop;
}

function sourceToGrayFloat32(source) {
  if (!source) return null;

  // Raw ImageData or { data, width, height }
  if (source.data && typeof source.width === 'number' && typeof source.height === 'number') {
    const w = source.width;
    const h = source.height;
    const n = w * h;
    const data = source.data;
    const out = new Float32Array(n);
    if (data.length === n) {
      for (let i = 0; i < n; i++) out[i] = data[i];
      return { data: out, width: w, height: h };
    }
    const stride = data.length >= n * 4 ? 4 : 3;
    for (let i = 0, p = 0; i < n; i++, p += stride) {
      out[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    }
    return { data: out, width: w, height: h };
  }

  // HTMLCanvasElement or OffscreenCanvas
  if (typeof source.getContext === 'function' && typeof source.width === 'number' && typeof source.height === 'number') {
    const w = source.width;
    const h = source.height;
    if (w < 1 || h < 1) return null;
    const ctx = source.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const n = w * h;
    const out = new Float32Array(n);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      out[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
    }
    return { data: out, width: w, height: h };
  }

  // HTMLImageElement / ImageBitmap fallback via scratch canvas
  const w = source.naturalWidth || source.videoWidth || source.width || 0;
  const h = source.naturalHeight || source.videoHeight || source.height || 0;
  if (w < 1 || h < 1) return null;
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(source, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const n = w * h;
  const out = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    out[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
  }
  return { data: out, width: w, height: h };
}

function buildResampleTaps(srcN, dstN) {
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
      let total = 0.0;
      for (let j = j0; j <= j1; j++) {
        const ov = Math.min(f1, j + 1) - Math.max(f0, j);
        const w = ov > 0.0 ? ov : 0.0;
        localW.push(w);
        total += w;
      }
      counts[i] = localW.length;
      const inv = total > 0.0 ? 1.0 / total : 0.0;
      for (let k = 0; k < localW.length; k++) {
        weightsList.push(localW[k] * inv);
      }
    }
  } else {
    const scale = srcN / dstN;
    for (let i = 0; i < dstN; i++) {
      let pos = (i + 0.5) * scale - 0.5;
      if (pos < 0.0) pos = 0.0;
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

  const taps = { starts, counts, weights: Float64Array.from(weightsList) };
  if (resampleTapsCache.size > 256) resampleTapsCache.clear();
  resampleTapsCache.set(key, taps);
  return taps;
}

function applyResample2d(src, srcW, srcH, dstW, dstH) {
  if (srcW === dstW && srcH === dstH) {
    return src instanceof Float64Array ? src : Float64Array.from(src);
  }
  const tx = buildResampleTaps(srcW, dstW);
  const ty = buildResampleTaps(srcH, dstH);

  let tmp;
  if (srcW !== dstW) {
    tmp = new Float64Array(srcH * dstW);
    const sx = tx.starts;
    const cx = tx.counts;
    const wx = tx.weights;
    for (let y = 0; y < srcH; y++) {
      const sRow = y * srcW;
      const tRow = y * dstW;
      let wp = 0;
      for (let x = 0; x < dstW; x++) {
        const s0 = sx[x];
        const cnt = cx[x];
        let acc = 0.0;
        for (let k = 0; k < cnt; k++) {
          acc += src[sRow + s0 + k] * wx[wp++];
        }
        tmp[tRow + x] = acc;
      }
    }
  } else {
    tmp = src;
  }

  if (srcH === dstH) {
    return tmp instanceof Float64Array ? tmp : Float64Array.from(tmp);
  }

  const out = new Float64Array(dstH * dstW);
  const sy = ty.starts;
  const cy = ty.counts;
  const wy = ty.weights;
  let wp = 0;
  for (let y = 0; y < dstH; y++) {
    const s0 = sy[y];
    const cnt = cy[y];
    const oRow = y * dstW;
    for (let k = 0; k < cnt; k++) {
      const w = wy[wp++];
      const tRow = (s0 + k) * dstW;
      for (let x = 0; x < dstW; x++) {
        out[oRow + x] += tmp[tRow + x] * w;
      }
    }
  }
  return out;
}

function resizeNearest(src, srcW, srcH, dstW, dstH) {
  const out = new Float64Array(dstW * dstH);
  for (let dy = 0; dy < dstH; dy++) {
    const sy = Math.min(srcH - 1, Math.floor((dy * srcH) / dstH));
    const sRow = sy * srcW;
    const dRow = dy * dstW;
    for (let dx = 0; dx < dstW; dx++) {
      const sx = Math.min(srcW - 1, Math.floor((dx * srcW) / dstW));
      out[dRow + dx] = src[sRow + sx];
    }
  }
  return out;
}

function dilateOnes(binary, w, h, ksize) {
  const r = ksize >> 1;
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(h - 1, y + r);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(w - 1, x + r);
      let hit = 0;
      for (let yy = y0; yy <= y1 && !hit; yy++) {
        const row = yy * w;
        for (let xx = x0; xx <= x1; xx++) {
          if (binary[row + xx]) {
            hit = 1;
            break;
          }
        }
      }
      out[y * w + x] = hit;
    }
  }
  return out;
}

function getFftMeta(n) {
  const cached = fftMetaCache.get(n);
  if (cached) return cached;

  const bits = Math.round(Math.log2(n));
  const bitRev = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    bitRev[i] = r;
  }

  const stageCos = [];
  const stageSin = [];
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const c = new Float64Array(half);
    const s = new Float64Array(half);
    const step = (-2.0 * Math.PI) / len;
    for (let k = 0; k < half; k++) {
      const ang = step * k;
      c[k] = Math.cos(ang);
      s[k] = Math.sin(ang);
    }
    stageCos.push(c);
    stageSin.push(s);
  }

  const meta = { n, bitRev, stageCos, stageSin };
  fftMetaCache.set(n, meta);
  return meta;
}

function fft1dInPlace(re, im, meta, inverse) {
  const n = meta.n;
  const bitRev = meta.bitRev;
  for (let i = 0; i < n; i++) {
    const j = bitRev[i];
    if (j > i) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }

  const sign = inverse ? -1.0 : 1.0;
  let stageIdx = 0;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const cs = meta.stageCos[stageIdx];
    const sn = meta.stageSin[stageIdx];
    stageIdx++;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < half; k++) {
        const wr = cs[k];
        const wi = sign * sn[k];
        const p = i + k;
        const q = p + half;
        const tr = wr * re[q] - wi * im[q];
        const ti = wr * im[q] + wi * re[q];
        re[q] = re[p] - tr;
        im[q] = im[p] - ti;
        re[p] += tr;
        im[p] += ti;
      }
    }
  }

  if (inverse) {
    const inv = 1.0 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= inv;
      im[i] *= inv;
    }
  }
}

function fft2dInPlace(re, im, fy, fx, inverse, scratchRe, scratchIm) {
  const mx = getFftMeta(fx);
  const my = getFftMeta(fy);

  // Row FFTs
  for (let y = 0; y < fy; y++) {
    const row = y * fx;
    for (let x = 0; x < fx; x++) {
      scratchRe[x] = re[row + x];
      scratchIm[x] = im[row + x];
    }
    fft1dInPlace(scratchRe, scratchIm, mx, inverse);
    for (let x = 0; x < fx; x++) {
      re[row + x] = scratchRe[x];
      im[row + x] = scratchIm[x];
    }
  }

  // Column FFTs
  for (let x = 0; x < fx; x++) {
    for (let y = 0; y < fy; y++) {
      const idx = y * fx + x;
      scratchRe[y] = re[idx];
      scratchIm[y] = im[idx];
    }
    fft1dInPlace(scratchRe, scratchIm, my, inverse);
    for (let y = 0; y < fy; y++) {
      const idx = y * fx + x;
      re[idx] = scratchRe[y];
      im[idx] = scratchIm[y];
    }
  }
}

function decodeBase64Bytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

function getStampPlans() {
  if (stampPlanCache) return stampPlanCache;

  const raw = decodeBase64Bytes(EDITION_STAMP_B64);
  if (raw.length !== TPL_W * TPL_H) {
    throw new Error(`Embedded edition stamp template size mismatch: ${raw.length}`);
  }
  const tpl = new Float64Array(TPL_W * TPL_H);
  const dark = new Uint8Array(TPL_W * TPL_H);
  for (let i = 0; i < raw.length; i++) {
    tpl[i] = raw[i];
    dark[i] = raw[i] < MASK_DARK ? 1 : 0;
  }
  const dilated = dilateOnes(dark, TPL_W, TPL_H, MASK_GROW);
  const mask = new Float64Array(TPL_W * TPL_H);
  for (let i = 0; i < dilated.length; i++) mask[i] = dilated[i];

  const plans = [];
  for (const [name, x0, x1, y0, y1, scales] of STAMP_REGIONS) {
    const rw = x1 - x0;
    const rh = y1 - y0;
    const fx = nextPow2(rw);
    const fy = nextPow2(rh);
    const maxDim = Math.max(fx, fy);
    const scratchRe = new Float64Array(maxDim);
    const scratchIm = new Float64Array(maxDim);
    const size = fx * fy;
    const entries = [];

    for (const s of scales) {
      const tw = Math.round(TPL_W * s);
      const th = Math.round(TPL_H * s);
      const t = applyResample2d(tpl, TPL_W, TPL_H, tw, th);
      const m = resizeNearest(mask, TPL_W, TPL_H, tw, th);
      let maskSum = 0.0;
      let tWeightedSum = 0.0;
      for (let i = 0; i < tw * th; i++) {
        maskSum += m[i];
        tWeightedSum += m[i] * t[i];
      }
      if (maskSum <= 0.0) continue;
      const tMean = tWeightedSum / maskSum;
      let tEnergy = 0.0;

      const tmRe = new Float64Array(size);
      const tmIm = new Float64Array(size);
      const mRe = new Float64Array(size);
      const mIm = new Float64Array(size);

      for (let y = 0; y < th; y++) {
        const sRow = y * tw;
        const dRow = y * fx;
        for (let x = 0; x < tw; x++) {
          const mv = m[sRow + x];
          const tp = mv * (t[sRow + x] - tMean);
          tEnergy += tp * tp;
          tmRe[dRow + x] = tp;
          tmIm[dRow + x] = mv;
          mRe[dRow + x] = mv;
        }
      }
      if (tEnergy <= 1e-12) continue;

      fft2dInPlace(tmRe, tmIm, fy, fx, false, scratchRe, scratchIm);
      fft2dInPlace(mRe, mIm, fy, fx, false, scratchRe, scratchIm);
      for (let i = 0; i < size; i++) {
        tmIm[i] = -tmIm[i];
        mIm[i] = -mIm[i];
      }

      entries.push({
        scale: s,
        tw,
        th,
        maskSum,
        tEnergy,
        fkTmRe: tmRe,
        fkTmIm: tmIm,
        fkMRe: mRe,
        fkMIm: mIm,
      });
    }

    plans.push({ name, x0, x1, y0, y1, rw, rh, fx, fy, entries });
  }

  stampPlanCache = plans;
  return plans;
}

function frameTo600x825(crop) {
  const bestSrc = selectBestSource(crop);
  if (!bestSrc) throw new Error('Cannot run marks detection on null image');
  const gray = sourceToGrayFloat32(bestSrc);
  if (!gray) throw new Error('Unsupported image source for marks detection');
  return applyResample2d(gray.data, gray.width, gray.height, FRAME_W, FRAME_H);
}

function editionStampFromFrame(frame) {
  const plans = getStampPlans();
  let bestScore = -1.0;
  let bestRegion = null;
  let bestX = 0;
  let bestY = 0;
  let bestScale = 1.0;

  for (const plan of plans) {
    const { name, x0, y0, rw, rh, fx, fy, entries } = plan;
    const size = fx * fy;
    const maxDim = Math.max(fx, fy);
    const scratchRe = new Float64Array(maxDim);
    const scratchIm = new Float64Array(maxDim);

    const fiRe = new Float64Array(size);
    const fiIm = new Float64Array(size);
    const fi2Re = new Float64Array(size);
    const fi2Im = new Float64Array(size);

    for (let y = 0; y < rh; y++) {
      const fRow = (y0 + y) * FRAME_W + x0;
      const dRow = y * fx;
      for (let x = 0; x < rw; x++) {
        const v = frame[fRow + x];
        fiRe[dRow + x] = v;
        fi2Re[dRow + x] = v * v;
      }
    }

    fft2dInPlace(fiRe, fiIm, fy, fx, false, scratchRe, scratchIm);
    fft2dInPlace(fi2Re, fi2Im, fy, fx, false, scratchRe, scratchIm);

    const rtmRe = new Float64Array(size);
    const rtmIm = new Float64Array(size);
    const rmRe = new Float64Array(size);
    const rmIm = new Float64Array(size);

    for (const entry of entries) {
      const { scale, tw, th, maskSum, tEnergy, fkTmRe, fkTmIm, fkMRe, fkMIm } = entry;
      const vh = rh - th + 1;
      const vw = rw - tw + 1;
      if (vh <= 0 || vw <= 0) continue;

      for (let i = 0; i < size; i++) {
        const ar = fiRe[i];
        const ai = fiIm[i];
        const br = fkTmRe[i];
        const bi = fkTmIm[i];
        rtmRe[i] = ar * br - ai * bi;
        rtmIm[i] = ar * bi + ai * br;

        const a2r = fi2Re[i];
        const a2i = fi2Im[i];
        const mrr = fkMRe[i];
        const mri = fkMIm[i];
        rmRe[i] = a2r * mrr - a2i * mri;
        rmIm[i] = a2r * mri + a2i * mrr;
      }

      fft2dInPlace(rtmRe, rtmIm, fy, fx, true, scratchRe, scratchIm);
      fft2dInPlace(rmRe, rmIm, fy, fx, true, scratchRe, scratchIm);

      for (let ly = 0; ly < vh; ly++) {
        const row = ly * fx;
        for (let lx = 0; lx < vw; lx++) {
          const idx = row + lx;
          const num = rtmRe[idx];
          const sumMi = -rtmIm[idx];
          const sumMi2 = rmRe[idx];
          const varI = sumMi2 - (sumMi * sumMi) / maskSum;
          const varFloor = Math.max(1e-4, 1e-9 * sumMi2);
          if (!(varI > varFloor) || !Number.isFinite(num) || !Number.isFinite(varI)) continue;
          let val = num / Math.sqrt(tEnergy * varI);
          if (val > 1.0) val = 1.0;
          else if (val < -1.0) val = -1.0;
          if (val > bestScore) {
            bestScore = val;
            bestRegion = name;
            bestX = x0 + lx;
            bestY = y0 + ly;
            bestScale = scale;
          }
        }
      }
    }
  }

  const scoreR = round4(bestScore);
  return {
    firstEdition: scoreR >= STAMP_THRESHOLD,
    score: scoreR,
    region: bestRegion,
    x: bestX,
    y: bestY,
    scale: bestScale,
  };
}

function getGaussianKernel(sigma) {
  const cached = gaussKernelCache.get(sigma);
  if (cached) return cached;
  const radius = Math.ceil(4.0 * sigma);
  const klen = 2 * radius + 1;
  const kernel = new Float64Array(klen);
  let sum = 0.0;
  for (let i = 0; i < klen; i++) {
    const x = i - radius;
    const v = Math.exp(-0.5 * (x / sigma) * (x / sigma));
    kernel[i] = v;
    sum += v;
  }
  const inv = 1.0 / sum;
  for (let i = 0; i < klen; i++) kernel[i] *= inv;
  const val = { radius, kernel };
  gaussKernelCache.set(sigma, val);
  return val;
}

function reflect101Indices(length, radius) {
  const total = length + 2 * radius;
  const idx = new Int32Array(total);
  if (length <= 1) return idx;
  const period = 2 * (length - 1);
  for (let i = 0; i < total; i++) {
    let p = (i - radius) % period;
    if (p < 0) p += period;
    idx[i] = p >= length ? period - p : p;
  }
  return idx;
}

function blurAxis1(src, w, h, sigma) {
  const { radius, kernel } = getGaussianKernel(sigma);
  const klen = kernel.length;
  const idx = reflect101Indices(w, radius);
  const out = new Float64Array(w * h);
  const pad = new Float64Array(w + 2 * radius);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let i = 0; i < pad.length; i++) pad[i] = src[row + idx[i]];
    for (let x = 0; x < w; x++) {
      let acc = 0.0;
      for (let t = 0; t < klen; t++) acc += pad[x + t] * kernel[t];
      out[row + x] = acc;
    }
  }
  return out;
}

function blurAxis0(src, w, h, sigma) {
  const { radius, kernel } = getGaussianKernel(sigma);
  const klen = kernel.length;
  const idx = reflect101Indices(h, radius);
  const out = new Float64Array(w * h);

  for (let y = 0; y < h; y++) {
    const oRow = y * w;
    for (let t = 0; t < klen; t++) {
      const kw = kernel[t];
      const sRow = idx[y + t] * w;
      for (let x = 0; x < w; x++) {
        out[oRow + x] += src[sRow + x] * kw;
      }
    }
  }
  return out;
}

function getDftTable(length) {
  const cached = dftTableCache.get(length);
  if (cached) return cached;
  const [pLo, pHi] = ECARD_PERIODS;
  const kMax = length >> 1;
  const ks = [];
  for (let k = 1; k <= kMax; k++) {
    const period = length / k;
    if (period >= pLo && period <= pHi) ks.push(k);
  }
  const nBins = ks.length;
  const cosTable = new Float64Array(nBins * length);
  const sinTable = new Float64Array(nBins * length);
  const base = (-2.0 * Math.PI) / length;
  for (let bi = 0; bi < nBins; bi++) {
    const k = ks[bi];
    const row = bi * length;
    for (let n = 0; n < length; n++) {
      const ang = base * k * n;
      cosTable[row + n] = Math.cos(ang);
      sinTable[row + n] = Math.sin(ang);
    }
  }
  const table = { nBins, length, cosTable, sinTable };
  dftTableCache.set(length, table);
  return table;
}

function bandStrength(diff, w, h, axis) {
  const n = w * h;
  let sum = 0.0;
  for (let i = 0; i < n; i++) sum += diff[i];
  const mean = sum / n;
  let sq = 0.0;
  for (let i = 0; i < n; i++) {
    const d = diff[i] - mean;
    sq += d * d;
  }
  const spread = Math.sqrt(sq / n);
  if (spread < 1e-3) return 0.0;

  let p;
  if (axis === 0) {
    p = new Float64Array(w);
    const invH = 1.0 / h;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) p[x] += diff[row + x];
    }
    for (let x = 0; x < w; x++) p[x] *= invH;
  } else {
    p = new Float64Array(h);
    const invW = 1.0 / w;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let rs = 0.0;
      for (let x = 0; x < w; x++) rs += diff[row + x];
      p[y] = rs * invW;
    }
  }

  let pMean = 0.0;
  for (let i = 0; i < p.length; i++) pMean += p[i];
  pMean /= p.length;
  for (let i = 0; i < p.length; i++) p[i] -= pMean;

  const { nBins, length, cosTable, sinTable } = getDftTable(p.length);
  let powerSum = 0.0;
  for (let bi = 0; bi < nBins; bi++) {
    const row = bi * length;
    let re = 0.0;
    let im = 0.0;
    for (let i = 0; i < length; i++) {
      const pv = p[i];
      re += cosTable[row + i] * pv;
      im += sinTable[row + i] * pv;
    }
    powerSum += re * re + im * im;
  }
  const bpStd = Math.sqrt(2.0 * powerSum) / length;
  return bpStd / spread;
}

/**
 * Turn an e-Card reverse-holo result object into 'bars', 'dot_code', or null.
 */
export function ecardReading(result) {
  if (!result) return null;
  const bottom = Number(result.bottom !== undefined ? result.bottom : (result.ecardBottom || 0.0));
  const left = Number(result.left !== undefined ? result.left : (result.ecardLeft || 0.0));
  const score = Number(result.score !== undefined ? result.score : (result.ecardReverseScore || 0.0));
  if (bottom >= BARS_BOTTOM && left >= BARS_LEFT) return 'bars';
  if (score <= STANDARD_THRESHOLD) return 'dot_code';
  return null;
}

function ecardReverseFromFrame(frame) {
  // Exact separable pre-pass optimization mirroring ml/marks.py
  const [bx0, bx1, bya, byb, bh] = ECARD_BOTTOM;
  const bwStrip = bx1 - bx0;
  const bhStrip = byb - bya;
  const bStrip = new Float64Array(bwStrip * bhStrip);
  for (let y = 0; y < bhStrip; y++) {
    const fRow = (bya + y) * FRAME_W + bx0;
    const dRow = y * bwStrip;
    for (let x = 0; x < bwStrip; x++) bStrip[dRow + x] = frame[fRow + x];
  }
  const bx15 = blurAxis1(bStrip, bwStrip, bhStrip, 1.5);
  const bx80 = blurAxis1(bStrip, bwStrip, bhStrip, 8.0);
  const bandB15 = new Float64Array(bwStrip * bh);
  const bandB80 = new Float64Array(bwStrip * bh);
  let bottom = 0.0;
  for (let yRel = 0; yRel <= bhStrip - bh; yRel += ECARD_SLIDE_STEP) {
    const off = yRel * bwStrip;
    bandB15.set(bx15.subarray(off, off + bwStrip * bh));
    bandB80.set(bx80.subarray(off, off + bwStrip * bh));
    const v15 = blurAxis0(bandB15, bwStrip, bh, 1.5);
    const v80 = blurAxis0(bandB80, bwStrip, bh, 8.0);
    for (let i = 0; i < v15.length; i++) v15[i] -= v80[i];
    const val = bandStrength(v15, bwStrip, bh, 0);
    if (val > bottom) bottom = val;
  }

  const [ly0, ly1, lxa, lxb, lw] = ECARD_LEFT;
  const lwStrip = lxb - lxa;
  const lhStrip = ly1 - ly0;
  const lStrip = new Float64Array(lwStrip * lhStrip);
  for (let y = 0; y < lhStrip; y++) {
    const fRow = (ly0 + y) * FRAME_W + lxa;
    const dRow = y * lwStrip;
    for (let x = 0; x < lwStrip; x++) lStrip[dRow + x] = frame[fRow + x];
  }
  const ly15 = blurAxis0(lStrip, lwStrip, lhStrip, 1.5);
  const ly80 = blurAxis0(lStrip, lwStrip, lhStrip, 8.0);
  const bandL15 = new Float64Array(lw * lhStrip);
  const bandL80 = new Float64Array(lw * lhStrip);
  let left = 0.0;
  for (let xRel = 0; xRel <= lwStrip - lw; xRel += ECARD_SLIDE_STEP) {
    for (let y = 0; y < lhStrip; y++) {
      const sRow = y * lwStrip + xRel;
      const dRow = y * lw;
      for (let x = 0; x < lw; x++) {
        bandL15[dRow + x] = ly15[sRow + x];
        bandL80[dRow + x] = ly80[sRow + x];
      }
    }
    const h15 = blurAxis1(bandL15, lw, lhStrip, 1.5);
    const h80 = blurAxis1(bandL80, lw, lhStrip, 8.0);
    for (let i = 0; i < h15.length; i++) h15[i] -= h80[i];
    const val = bandStrength(h15, lw, lhStrip, 1);
    if (val > left) left = val;
  }

  const bottomR = round4(bottom);
  const leftR = round4(left);
  const scoreR = round4((bottom + left) / 2.0);
  const out = { score: scoreR, bottom: bottomR, left: leftR };
  out.reading = ecardReading(out);
  return out;
}

/**
 * Detect WOTC 1st Edition stamp on a straightened card canvas / ImageData.
 */
export function detectEditionStamp(crop) {
  const frame = frameTo600x825(crop);
  return editionStampFromFrame(frame);
}

/**
 * Detect e-Card reverse-holo bars vs dot-code strips on a straightened card canvas / ImageData.
 */
export function detectEcardReverse(crop) {
  const frame = frameTo600x825(crop);
  return ecardReverseFromFrame(frame);
}

/**
 * Smart set-gated vintage marks check matching `ml/marks.py` verbatim.
 */
export function detectCardMarks(crop, cardMeta = null) {
  let setId = '';
  if (cardMeta && typeof cardMeta === 'object') {
    const rawSid = cardMeta.setId || cardMeta.set_id;
    if (typeof rawSid === 'string') setId = rawSid.trim().toLowerCase();
  }

  const checkEdition = EDITION_SET_LOOKUP.has(setId);
  const checkEcard = ECARD_SET_LOOKUP.has(setId);
  if (!checkEdition && !checkEcard) {
    return skippedResult();
  }

  const frame = frameTo600x825(crop);
  const result = skippedResult();
  result.checked = true;

  if (checkEdition) {
    const st = editionStampFromFrame(frame);
    result.firstEdition = st.firstEdition;
    result.editionStampScore = st.score;
    result.editionStampRegion = st.region;
  }

  if (checkEcard) {
    const ec = ecardReverseFromFrame(frame);
    result.ecardReading = ec.reading;
    result.ecardReverseScore = ec.score;
    result.ecardBottom = ec.bottom;
    result.ecardLeft = ec.left;
  }

  return result;
}
