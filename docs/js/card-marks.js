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
 * Every Canvas `getContext('2d')` call uses `{ willReadFrequently: true }`,
 * backed by a single persistent grow-only working canvas and reusable typed
 * scratch buffers (zero per-call canvas/typed-array reallocation churn).
 *
 * Attribution (Apache-2.0):
 *   Algorithm and the embedded 48x36 grayscale 1st Edition stamp template
 *   (`EDITION_STAMP_B64`, sha256 9db211dbd5a7d3a4a3ef436037a2562501df42917e597f1476e285d8cb105b26)
 *   are adapted from `cardcorpus/pokemon-card-scanner` (`cardcorpus_scanner/marks.py`
 *   and `cardcorpus_scanner/edition-stamp.png`), licensed under the Apache License,
 *   Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
 *   Changes from upstream:
 *     - Embedded the 48x36 grayscale template directly as base64 (no file I/O).
 *     - Replaced OpenCV calls with pure JS Float64 Radix-4 2D-FFT masked TM_CCOEFF_NORMED,
 *       exact separable ROI-only sparse area/bilinear resampling, and exact separable
 *       BORDER_REFLECT_101 symmetric/folded Gaussian blurs + Parseval-equivalent DFT.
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
const STAMP_REGIONS = Object.freeze([
  ['pokemon', 0, 110, 355, 510, [0.9, 1.0, 1.1]],
  ['trainer', 60, 180, 700, 800, [0.6, 0.7, 0.8, 0.9]],
  ['energy', 450, 595, 15, 125, [0.6, 0.7, 0.8, 0.9, 1.0]],
]);
const MASK_DARK = 110;
const MASK_GROW = 5;
export const STAMP_THRESHOLD = 0.60;

// --- e-Card reverse holo constants (verbatim CardCorpus 600x825 coordinates) ---
const ECARD_BOTTOM = Object.freeze([260, 540, 735, 825, 30]);
const ECARD_LEFT = Object.freeze([80, 720, 0, 75, 30]);
const ECARD_PERIODS = Object.freeze([12.0, 28.0]);
const ECARD_SLIDE_STEP = 3;
export const BARS_BOTTOM = 0.75;
export const BARS_LEFT = 0.72;
export const STANDARD_THRESHOLD = 0.60;

// Derived strip geometry constants (hoisted to module scope)
const ECARD_B_X0 = ECARD_BOTTOM[0];
const ECARD_B_X1 = ECARD_BOTTOM[1];
const ECARD_B_YA = ECARD_BOTTOM[2];
const ECARD_B_YB = ECARD_BOTTOM[3];
const ECARD_B_H = ECARD_BOTTOM[4];                  // 30
const ECARD_B_W = ECARD_B_X1 - ECARD_B_X0;          // 280
const ECARD_B_STRIP_H = ECARD_B_YB - ECARD_B_YA;    // 90

const ECARD_L_Y0 = ECARD_LEFT[0];
const ECARD_L_Y1 = ECARD_LEFT[1];
const ECARD_L_XA = ECARD_LEFT[2];
const ECARD_L_XB = ECARD_LEFT[3];
const ECARD_L_W = ECARD_LEFT[4];                    // 30
const ECARD_L_STRIP_W = ECARD_L_XB - ECARD_L_XA;    // 75
const ECARD_L_H = ECARD_L_Y1 - ECARD_L_Y0;          // 640

const ECARD_BAND_DEPTH = ECARD_B_H;                 // 30 (ECARD_B_H === ECARD_L_W)
const ECARD_BAND_HALF = ECARD_BAND_DEPTH >> 1;      // 15
const INV_ECARD_BAND_DEPTH = 1.0 / ECARD_BAND_DEPTH;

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
  'rK6tq6mnp6empqeoqKioqpRXJh0gHx4nRISwqG02Ix4gISE4eqyyr6+vr6+vrq6trK2tq6qop6enp6iop6imqaeAQSIeISlO' +
  'epypppBrPiYhIC5hnbOwr7Cvr6+vrq2trKysq6yrqKioqKinp6inqK2hbzohHSVDXGFeYGFVNiEfK1ORs7OvsLCwsLCura2t' +
  'ra2srK2sqamop6enqamqqKqsmm9CJhsgJCQjIyYlHx8wVoqutLCxs7GwsbCurq2ur62rrKyrqqmpqKioqaqqqqmrrKB8UzIj' +
  'Hh0bGxseKEBokq6zr6+xsrCxsbCvrq6trqyrrKupqqqqqqmrq6yqq6uqrK2nlHddSDw0NT5QaIajsrSwr7CwsK+wsLGwr62s' +
  'q6qqq6qpq6ysrKysra6tra2trq2uramhmI2Fho+bpa2zsrCvsLCvr6+vr7CwrqyrqKmqq6qpq62trK2sra6vra2trKqqra+x' +
  'sK6sra6urq6urq6vr6+vr6+ur6+vr6yrqKmqq6usrK2rqqqrrK6vrKuqq6qpqq2vsLCwsLCura2trq6vr66vrq+vr66ura2t';

// --- Module-scoped BT.601 grayscale LUTs (bit-for-bit identical to 0.299*r + 0.587*g + 0.114*b) ---
const LUMA_R = new Float64Array(256);
const LUMA_G = new Float64Array(256);
const LUMA_B = new Float64Array(256);
for (let i = 0; i < 256; i++) {
  LUMA_R[i] = 0.299 * i;
  LUMA_G[i] = 0.587 * i;
  LUMA_B[i] = 0.114 * i;
}

// --- Module-scoped caches & persistent scratch pools (zero per-call allocation churn) ---
const resampleTapsCache = new Map();
const fftMetaCache = new Map();
let stampPlanCache = null;

// Persistent grow-only working canvas (acquired once with { willReadFrequently: true })
const WORK_CANVAS_INIT_W = 320;
const WORK_CANVAS_INIT_H = 640;
let _workCanvas = null;
let _workCtx = null;

// Grow-only ROI grayscale & resample scratch buffers
let _roiGrayPool = new Float32Array(0);
let _roiTmpPool = new Float64Array(0);
let _tapsScratch = new Float64Array(64);

// Fixed-size module-scoped scratch buffers for stamp FFT (max region FFT: 256x128 = 32,768)
const MAX_FFT_DIM = 256;
const MAX_FFT_SIZE = 32768;
const MAX_ROI_PIXELS = Math.max(
  110 * 155,
  120 * 100,
  145 * 110,
  ECARD_B_W * ECARD_B_STRIP_H,
  ECARD_L_STRIP_W * ECARD_L_H,
);
const _roiBuf = new Float64Array(MAX_ROI_PIXELS);
const _fftColTileRe = new Float64Array(4 * MAX_FFT_DIM);
const _fftColTileIm = new Float64Array(4 * MAX_FFT_DIM);
const _fiRe = new Float64Array(MAX_FFT_SIZE);
const _fiIm = new Float64Array(MAX_FFT_SIZE);
const _fi2Re = new Float64Array(MAX_FFT_SIZE);
const _fi2Im = new Float64Array(MAX_FFT_SIZE);
const _rtmRe = new Float64Array(MAX_FFT_SIZE);
const _rtmIm = new Float64Array(MAX_FFT_SIZE);
const _rmRe = new Float64Array(MAX_FFT_SIZE);
const _rmIm = new Float64Array(MAX_FFT_SIZE);

// Fixed-size module-scoped scratch buffers for unified e-Card strip blur & band projection
// (Left strip 75x640 is transposed once into 75 rows x 640 cols to share the linear streaming kernel)
const ECARD_MAX_STRIP_N = Math.max(ECARD_B_W * ECARD_B_STRIP_H, ECARD_L_STRIP_W * ECARD_L_H); // 48,000
const ECARD_MAX_LEN = Math.max(ECARD_B_W, ECARD_L_H); // 640
const _ecStrip = new Float64Array(ECARD_MAX_STRIP_N);
const _ecPre15 = new Float64Array(ECARD_MAX_STRIP_N);
const _ecPre80 = new Float64Array(ECARD_MAX_STRIP_N);
const _ecV15Int = new Float64Array(ECARD_MAX_STRIP_N);
const _ecDiff = new Float64Array(ECARD_BAND_DEPTH * ECARD_MAX_LEN);     // 19,200
const _ecProj = new Float64Array(ECARD_MAX_LEN);                         // 640
const _ecEven = new Float64Array(ECARD_BAND_HALF * ECARD_MAX_LEN);       // 9,600
const _ecOdd = new Float64Array(ECARD_BAND_HALF * ECARD_MAX_LEN);        // 9,600
const _ecEvAcc = new Float64Array(ECARD_MAX_LEN);                        // 640
const _ecOdAcc = new Float64Array(ECARD_MAX_LEN);                        // 640

// --- Module-scoped hoisted Gaussian kernels, reflect101 LUTs, folded matrices & DFT tables ---
function buildGaussianKernel(sigma) {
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
  const half = new Float64Array(radius + 1);
  for (let d = 0; d <= radius; d++) half[d] = kernel[radius + d];
  return { radius, kernel, center: kernel[radius], half };
}

function buildReflect101Indices(length, radius) {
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

function buildFoldedEvenOddMatrix(length, gauss) {
  const halfN = length >> 1;
  const { radius, kernel } = gauss;
  const klen = kernel.length;
  const idx = buildReflect101Indices(length, radius);
  const full = new Float64Array(length * length);
  for (let y = 0; y < length; y++) {
    const row = y * length;
    for (let t = 0; t < klen; t++) {
      full[row + idx[y + t]] += kernel[t];
    }
  }
  const even = new Float64Array(halfN * halfN);
  const odd = new Float64Array(halfN * halfN);
  for (let y = 0; y < halfN; y++) {
    const fRow = y * length;
    const hRow = y * halfN;
    for (let s = 0; s < halfN; s++) {
      const a = full[fRow + s];
      const b = full[fRow + (length - 1 - s)];
      even[hRow + s] = 0.5 * (a + b);
      odd[hRow + s] = 0.5 * (a - b);
    }
  }
  return { halfN, even, odd };
}

// Fast unit-circle DFT table builder (only `length` cos/sin calls instead of `nBins * length`)
function buildDftTable(length) {
  const pLo = ECARD_PERIODS[0];
  const pHi = ECARD_PERIODS[1];
  const kMax = length >> 1;
  let nBins = 0;
  for (let k = 1; k <= kMax; k++) {
    const period = length / k;
    if (period >= pLo && period <= pHi) nBins++;
  }
  const cos1 = new Float64Array(length);
  const sin1 = new Float64Array(length);
  const base = (-2.0 * Math.PI) / length;
  for (let m = 0; m < length; m++) {
    const ang = base * m;
    cos1[m] = Math.cos(ang);
    sin1[m] = Math.sin(ang);
  }
  const cosTable = new Float64Array(nBins * length);
  const sinTable = new Float64Array(nBins * length);
  let bi = 0;
  for (let k = 1; k <= kMax; k++) {
    const period = length / k;
    if (period >= pLo && period <= pHi) {
      const row = bi * length;
      let idx = 0;
      for (let n = 0; n < length; n++) {
        cosTable[row + n] = cos1[idx];
        sinTable[row + n] = sin1[idx];
        idx += k;
        if (idx >= length) idx -= length;
      }
      bi++;
    }
  }
  return { nBins, length, cosTable, sinTable };
}

const GAUSS_15 = buildGaussianKernel(1.5);
const GAUSS_80 = buildGaussianKernel(8.0);
const R15 = GAUSS_15.radius; // 6
const R80 = GAUSS_80.radius; // 32
const K15_0 = GAUSS_15.half[0];
const K15_1 = GAUSS_15.half[1];
const K15_2 = GAUSS_15.half[2];
const K15_3 = GAUSS_15.half[3];
const K15_4 = GAUSS_15.half[4];
const K15_5 = GAUSS_15.half[5];
const K15_6 = GAUSS_15.half[6];
const K80_0 = GAUSS_80.center;
const K80_H = GAUSS_80.half;

const REFLECT_B_80 = buildReflect101Indices(ECARD_B_W, R80);
const REFLECT_L_80 = buildReflect101Indices(ECARD_L_H, R80);
const REFLECT_30_15 = buildReflect101Indices(ECARD_BAND_DEPTH, R15);
const _ecPadRow = new Float64Array(ECARD_MAX_LEN + 2 * R80);

const BAND_W30_80 = buildFoldedEvenOddMatrix(ECARD_BAND_DEPTH, GAUSS_80);
const BAND_W30_80_EVEN = BAND_W30_80.even;
const BAND_W30_80_ODD = BAND_W30_80.odd;

const DFT_TABLE_280 = buildDftTable(ECARD_B_W);
const DFT_TABLE_640 = buildDftTable(ECARD_L_H);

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

function hasCanvasFactory() {
  return (
    (typeof document !== 'undefined' && typeof document.createElement === 'function') ||
    typeof OffscreenCanvas !== 'undefined'
  );
}

function getWorkCanvasCtx(reqW, reqH) {
  if (!_workCanvas) {
    const initW = reqW > WORK_CANVAS_INIT_W ? reqW : WORK_CANVAS_INIT_W;
    const initH = reqH > WORK_CANVAS_INIT_H ? reqH : WORK_CANVAS_INIT_H;
    if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
      _workCanvas = document.createElement('canvas');
      _workCanvas.width = initW;
      _workCanvas.height = initH;
    } else if (typeof OffscreenCanvas !== 'undefined') {
      _workCanvas = new OffscreenCanvas(initW, initH);
    } else {
      return null;
    }
    _workCtx = _workCanvas.getContext('2d', { willReadFrequently: true });
    return _workCtx;
  }
  if (_workCanvas.width < reqW || _workCanvas.height < reqH) {
    if (_workCanvas.width < reqW) _workCanvas.width = reqW;
    if (_workCanvas.height < reqH) _workCanvas.height = reqH;
  } else if (_workCtx) {
    _workCtx.clearRect(0, 0, reqW, reqH);
  }
  return _workCtx;
}

function getRoiGrayBuf(len) {
  if (_roiGrayPool.length < len) _roiGrayPool = new Float32Array(len);
  return _roiGrayPool;
}

function getRoiTmpBuf(len) {
  if (_roiTmpPool.length < len) _roiTmpPool = new Float64Array(len);
  return _roiTmpPool;
}

function selectBestSource(crop) {
  if (!crop) return null;
  const ocrCanvas = crop._ocrCanvas;
  if (ocrCanvas && typeof ocrCanvas.width === 'number' && ocrCanvas.width >= (crop.width || 0) && ocrCanvas.width > 0) {
    return ocrCanvas;
  }
  return crop;
}

function resolveSource(crop) {
  const source = selectBestSource(crop);
  if (!source) throw new Error('Cannot run marks detection on null image');

  // Raw ImageData or { data, width, height }
  if (source.data && typeof source.width === 'number' && typeof source.height === 'number') {
    const w = source.width;
    const h = source.height;
    if (w < 1 || h < 1) throw new Error('Unsupported image source for marks detection');
    const data = source.data;
    const n = w * h;
    const stride = data.length === n ? 1 : (data.length >= n * 4 ? 4 : 3);
    const isUint8 = data instanceof Uint8ClampedArray || data instanceof Uint8Array;
    return { kind: 'raw', data, width: w, height: h, stride, isUint8 };
  }

  // HTMLCanvasElement or OffscreenCanvas
  if (typeof source.getContext === 'function' && typeof source.width === 'number' && typeof source.height === 'number') {
    const w = source.width;
    const h = source.height;
    if (w < 1 || h < 1) throw new Error('Unsupported image source for marks detection');
    const ctx = source.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Unsupported image source for marks detection');
    const attrs = typeof ctx.getContextAttributes === 'function' ? ctx.getContextAttributes() : null;
    if (attrs && attrs.willReadFrequently === false && hasCanvasFactory()) {
      return { kind: 'drawable', source, width: w, height: h };
    }
    return { kind: 'canvas', ctx, width: w, height: h };
  }

  // HTMLImageElement / ImageBitmap / HTMLVideoElement via persistent working canvas
  const w = source.naturalWidth || source.videoWidth || source.width || 0;
  const h = source.naturalHeight || source.videoHeight || source.height || 0;
  if (w < 1 || h < 1 || !hasCanvasFactory()) {
    throw new Error('Unsupported image source for marks detection');
  }
  return { kind: 'drawable', source, width: w, height: h };
}

function readSubRectGray(srcDesc, sx0, sy0, subW, subH, dstBuf, asFloat64) {
  const n = subW * subH;
  if (srcDesc.kind === 'raw') {
    const { data, width: srcW, stride, isUint8 } = srcDesc;
    if (stride === 1) {
      if (asFloat64) {
        for (let y = 0; y < subH; y++) {
          const sRow = (sy0 + y) * srcW + sx0;
          const dRow = y * subW;
          for (let x = 0; x < subW; x++) dstBuf[dRow + x] = Math.fround(data[sRow + x]);
        }
      } else {
        for (let y = 0; y < subH; y++) {
          const sRow = (sy0 + y) * srcW + sx0;
          const dRow = y * subW;
          for (let x = 0; x < subW; x++) dstBuf[dRow + x] = data[sRow + x];
        }
      }
      return;
    }
    if (isUint8) {
      if (asFloat64) {
        for (let y = 0; y < subH; y++) {
          let p = ((sy0 + y) * srcW + sx0) * stride;
          const dRow = y * subW;
          for (let x = 0; x < subW; x++, p += stride) {
            dstBuf[dRow + x] = Math.fround(LUMA_R[data[p]] + LUMA_G[data[p + 1]] + LUMA_B[data[p + 2]]);
          }
        }
      } else {
        for (let y = 0; y < subH; y++) {
          let p = ((sy0 + y) * srcW + sx0) * stride;
          const dRow = y * subW;
          for (let x = 0; x < subW; x++, p += stride) {
            dstBuf[dRow + x] = LUMA_R[data[p]] + LUMA_G[data[p + 1]] + LUMA_B[data[p + 2]];
          }
        }
      }
    } else if (asFloat64) {
      for (let y = 0; y < subH; y++) {
        let p = ((sy0 + y) * srcW + sx0) * stride;
        const dRow = y * subW;
        for (let x = 0; x < subW; x++, p += stride) {
          dstBuf[dRow + x] = Math.fround(0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]);
        }
      }
    } else {
      for (let y = 0; y < subH; y++) {
        let p = ((sy0 + y) * srcW + sx0) * stride;
        const dRow = y * subW;
        for (let x = 0; x < subW; x++, p += stride) {
          dstBuf[dRow + x] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
        }
      }
    }
    return;
  }

  let rgba;
  if (srcDesc.kind === 'canvas') {
    rgba = srcDesc.ctx.getImageData(sx0, sy0, subW, subH).data;
  } else {
    const ctx = getWorkCanvasCtx(subW, subH);
    if (!ctx) throw new Error('Unsupported image source for marks detection');
    ctx.drawImage(srcDesc.source, sx0, sy0, subW, subH, 0, 0, subW, subH);
    rgba = ctx.getImageData(0, 0, subW, subH).data;
  }

  if (asFloat64) {
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      dstBuf[i] = Math.fround(LUMA_R[rgba[p]] + LUMA_G[rgba[p + 1]] + LUMA_B[rgba[p + 2]]);
    }
  } else {
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      dstBuf[i] = LUMA_R[rgba[p]] + LUMA_G[rgba[p + 1]] + LUMA_B[rgba[p + 2]];
    }
  }
}

function buildResampleTaps(srcN, dstN) {
  const key = (srcN << 14) | dstN;
  const cached = resampleTapsCache.get(key);
  if (cached) return cached;

  const starts = new Int32Array(dstN);
  const counts = new Int32Array(dstN);
  const offsets = new Int32Array(dstN);
  let totalWeights = 0;

  if (srcN === dstN) {
    const weights = new Float64Array(dstN);
    for (let i = 0; i < dstN; i++) {
      starts[i] = i;
      counts[i] = 1;
      offsets[i] = i;
      weights[i] = 1.0;
    }
    const taps = { starts, counts, offsets, weights };
    if (resampleTapsCache.size > 256) resampleTapsCache.clear();
    resampleTapsCache.set(key, taps);
    return taps;
  }

  const scale = srcN / dstN;
  if (srcN > dstN) {
    for (let i = 0; i < dstN; i++) {
      const f0 = i * scale;
      const f1 = (i + 1) * scale;
      const j0 = Math.floor(f0);
      const j1 = Math.min(srcN - 1, Math.ceil(f1) - 1);
      const cnt = j1 - j0 + 1;
      starts[i] = j0;
      counts[i] = cnt;
      offsets[i] = totalWeights;
      totalWeights += cnt;
    }
    const weights = new Float64Array(totalWeights);
    for (let i = 0; i < dstN; i++) {
      const f0 = i * scale;
      const f1 = (i + 1) * scale;
      const j0 = starts[i];
      const cnt = counts[i];
      if (_tapsScratch.length < cnt) _tapsScratch = new Float64Array(cnt);
      let total = 0.0;
      for (let k = 0; k < cnt; k++) {
        const j = j0 + k;
        const ov = Math.min(f1, j + 1) - Math.max(f0, j);
        const w = ov > 0.0 ? ov : 0.0;
        _tapsScratch[k] = w;
        total += w;
      }
      const inv = total > 0.0 ? 1.0 / total : 0.0;
      const off = offsets[i];
      for (let k = 0; k < cnt; k++) {
        weights[off + k] = _tapsScratch[k] * inv;
      }
    }
    const taps = { starts, counts, offsets, weights };
    if (resampleTapsCache.size > 256) resampleTapsCache.clear();
    resampleTapsCache.set(key, taps);
    return taps;
  }

  // Bilinear upsampling (srcN < dstN)
  const weights = new Float64Array(dstN * 2);
  for (let i = 0; i < dstN; i++) {
    let pos = (i + 0.5) * scale - 0.5;
    if (pos < 0.0) pos = 0.0;
    else if (pos > srcN - 1) pos = srcN - 1;
    const j0 = Math.floor(pos);
    const j1 = Math.min(srcN - 1, j0 + 1);
    const frac = pos - j0;
    starts[i] = j0;
    offsets[i] = totalWeights;
    if (j0 === j1) {
      counts[i] = 1;
      weights[totalWeights++] = 1.0;
    } else {
      counts[i] = 2;
      weights[totalWeights++] = 1.0 - frac;
      weights[totalWeights++] = frac;
    }
  }
  const taps = {
    starts,
    counts,
    offsets,
    weights: totalWeights === weights.length ? weights : weights.subarray(0, totalWeights),
  };
  if (resampleTapsCache.size > 256) resampleTapsCache.clear();
  resampleTapsCache.set(key, taps);
  return taps;
}

// Exact ROI-only separable resample into `outBuf` — bit-for-bit identical to
// resampling the full 600x825 frame and slicing [x0, x1) x [y0, y1).
function resampleRoiToBuf(srcDesc, x0, x1, y0, y1, outBuf) {
  const srcW = srcDesc.width;
  const srcH = srcDesc.height;
  const roiW = x1 - x0;
  const roiH = y1 - y0;

  if (srcW === FRAME_W && srcH === FRAME_H) {
    readSubRectGray(srcDesc, x0, y0, roiW, roiH, outBuf, true);
    return;
  }

  const tx = buildResampleTaps(srcW, FRAME_W);
  const ty = buildResampleTaps(srcH, FRAME_H);
  const sx = tx.starts;
  const cx = tx.counts;
  const wx = tx.weights;
  const sy = ty.starts;
  const cy = ty.counts;
  const wy = ty.weights;

  const sx0 = sx[x0];
  const sx1 = sx[x1 - 1] + cx[x1 - 1];
  const sy0 = sy[y0];
  const sy1 = sy[y1 - 1] + cy[y1 - 1];
  const subW = sx1 - sx0;
  const subH = sy1 - sy0;

  const roiGray = getRoiGrayBuf(subW * subH);
  readSubRectGray(srcDesc, sx0, sy0, subW, subH, roiGray, false);

  let tmp;
  if (srcW !== FRAME_W) {
    tmp = getRoiTmpBuf(subH * roiW);
    const wxStart = tx.offsets[x0];
    for (let y = 0; y < subH; y++) {
      const sRow = y * subW;
      const tRow = y * roiW;
      let wp = wxStart;
      for (let dx = 0; dx < roiW; dx++) {
        const gx = x0 + dx;
        const s0 = sRow + sx[gx] - sx0;
        const cnt = cx[gx];
        if (cnt === 2) {
          tmp[tRow + dx] = roiGray[s0] * wx[wp] + roiGray[s0 + 1] * wx[wp + 1];
          wp += 2;
        } else if (cnt === 1) {
          tmp[tRow + dx] = roiGray[s0] * wx[wp++];
        } else {
          let acc = 0.0;
          for (let k = 0; k < cnt; k++) {
            acc += roiGray[s0 + k] * wx[wp++];
          }
          tmp[tRow + dx] = acc;
        }
      }
    }
  } else {
    tmp = roiGray;
  }

  if (srcH === FRAME_H) {
    const n = roiW * roiH;
    for (let i = 0; i < n; i++) outBuf[i] = tmp[i];
    return;
  }

  let wp = ty.offsets[y0];
  for (let dy = 0; dy < roiH; dy++) {
    const gy = y0 + dy;
    const s0 = sy[gy] - sy0;
    const cnt = cy[gy];
    const oRow = dy * roiW;
    if (cnt === 2) {
      const w0 = wy[wp++];
      const w1 = wy[wp++];
      const tRow0 = s0 * roiW;
      const tRow1 = tRow0 + roiW;
      for (let dx = 0; dx < roiW; dx++) {
        outBuf[oRow + dx] = tmp[tRow0 + dx] * w0 + tmp[tRow1 + dx] * w1;
      }
    } else if (cnt === 1) {
      const w0 = wy[wp++];
      const tRow0 = s0 * roiW;
      for (let dx = 0; dx < roiW; dx++) {
        outBuf[oRow + dx] = tmp[tRow0 + dx] * w0;
      }
    } else {
      const w0 = wy[wp++];
      const tRow0 = s0 * roiW;
      for (let dx = 0; dx < roiW; dx++) {
        outBuf[oRow + dx] = tmp[tRow0 + dx] * w0;
      }
      for (let k = 1; k < cnt; k++) {
        const w = wy[wp++];
        const tRow = (s0 + k) * roiW;
        for (let dx = 0; dx < roiW; dx++) {
          outBuf[oRow + dx] += tmp[tRow + dx] * w;
        }
      }
    }
  }
}

// Used once during stamp template plan construction (48x36 -> tw x th)
function applyResample2dTemplate(src, srcW, srcH, dstW, dstH) {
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
  let swapCount = 0;
  const bitRev = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    bitRev[i] = r;
    if (r > i) swapCount++;
  }
  const swapA = new Int32Array(swapCount);
  const swapB = new Int32Array(swapCount);
  let sp = 0;
  for (let i = 0; i < n; i++) {
    const j = bitRev[i];
    if (j > i) {
      swapA[sp] = i;
      swapB[sp] = j;
      sp++;
    }
  }

  // Radix-4 DIT stages for len = 16, 64, 256, ... (after fused len=2,4 stage)
  const r4Stages = [];
  let len = 16;
  for (; len <= n; len <<= 2) {
    const q = len >> 2;
    const c1 = new Float64Array(q), s1f = new Float64Array(q), s1i = new Float64Array(q);
    const c2 = new Float64Array(q), s2f = new Float64Array(q), s2i = new Float64Array(q);
    const c3 = new Float64Array(q), s3f = new Float64Array(q), s3i = new Float64Array(q);
    const step = (-2.0 * Math.PI) / len;
    for (let k = 0; k < q; k++) {
      const a1 = step * k;
      const a2 = a1 * 2.0;
      const a3 = a1 * 3.0;
      c1[k] = Math.cos(a1); s1f[k] = Math.sin(a1); s1i[k] = -s1f[k];
      c2[k] = Math.cos(a2); s2f[k] = Math.sin(a2); s2i[k] = -s2f[k];
      c3[k] = Math.cos(a3); s3f[k] = Math.sin(a3); s3i[k] = -s3f[k];
    }
    r4Stages.push({ len, q, c1, s1f, s1i, c2, s2f, s2i, c3, s3f, s3i });
  }

  // Odd power-of-2 (e.g. n = 128) ends with one final Radix-2 stage
  let r2Final = null;
  if ((len >> 1) === n) {
    const half = n >> 1;
    const c = new Float64Array(half);
    const sf = new Float64Array(half);
    const si = new Float64Array(half);
    const step = (-2.0 * Math.PI) / n;
    for (let k = 0; k < half; k++) {
      const ang = step * k;
      c[k] = Math.cos(ang);
      sf[k] = Math.sin(ang);
      si[k] = -sf[k];
    }
    r2Final = { half, c, sf, si };
  }

  const meta = { n, swapA, swapB, r4Stages, r2Final };
  fftMetaCache.set(n, meta);
  return meta;
}

// Hoist Radix-4 FFT twiddle tables for the exact stamp region dimensions (128, 256)
getFftMeta(128);
getFftMeta(256);

// Specialized Radix-4 DIT Forward 1D FFT (in-place at offset `off`, unscaled)
function fft1dFwd(re, im, off, meta) {
  const n = meta.n;
  const swapA = meta.swapA;
  const swapB = meta.swapB;
  const swapLen = swapA.length;
  for (let s = 0; s < swapLen; s++) {
    const i = off + swapA[s];
    const j = off + swapB[s];
    let t = re[i]; re[i] = re[j]; re[j] = t;
    t = im[i]; im[i] = im[j]; im[j] = t;
  }

  const end = off + n;
  // Fused stage 1+2 (radix-4, len=4, zero multiplies)
  for (let i = off; i < end; i += 4) {
    const ar = re[i], ai = im[i];
    const br = re[i + 1], bi = im[i + 1];
    const cr = re[i + 2], ci = im[i + 2];
    const dr = re[i + 3], di = im[i + 3];
    const t0r = ar + br, t0i = ai + bi;
    const t1r = ar - br, t1i = ai - bi;
    const t2r = cr + dr, t2i = ci + di;
    const t3r = cr - dr, t3i = ci - di;
    re[i] = t0r + t2r;     im[i] = t0i + t2i;
    re[i + 2] = t0r - t2r; im[i + 2] = t0i - t2i;
    re[i + 1] = t1r + t3i; im[i + 1] = t1i - t3r;
    re[i + 3] = t1r - t3i; im[i + 3] = t1i + t3r;
  }

  const r4Stages = meta.r4Stages;
  for (let si = 0; si < r4Stages.length; si++) {
    const { len, q, c1, s1f, c2, s2f, c3, s3f } = r4Stages[si];
    const q2 = q << 1;
    const q3 = q2 + q;
    for (let i = off; i < end; i += len) {
      // k = 0: w1 = w2 = w3 = (1, 0)
      {
        const i1 = i + q, i2 = i + q2, i3 = i + q3;
        const r0 = re[i], j0 = im[i];
        const r1 = re[i1], j1 = im[i1];
        const r2 = re[i2], j2 = im[i2];
        const r3 = re[i3], j3 = im[i3];
        const a0r = r0 + r1, a0i = j0 + j1;
        const a1r = r0 - r1, a1i = j0 - j1;
        const b0r = r2 + r3, b0i = j2 + j3;
        const b1r = r2 - r3, b1i = j2 - j3;
        re[i] = a0r + b0r;  im[i] = a0i + b0i;
        re[i2] = a0r - b0r; im[i2] = a0i - b0i;
        re[i1] = a1r + b1i; im[i1] = a1i - b1r;
        re[i3] = a1r - b1i; im[i3] = a1i + b1r;
      }
      for (let k = 1; k < q; k++) {
        const i0 = i + k, i1 = i0 + q, i2 = i0 + q2, i3 = i0 + q3;
        const r0 = re[i0], j0 = im[i0];
        const r1 = re[i1], j1 = im[i1];
        const r2 = re[i2], j2 = im[i2];
        const r3 = re[i3], j3 = im[i3];
        const wc2 = c2[k], ws2 = s2f[k];
        const wc1 = c1[k], ws1 = s1f[k];
        const wc3 = c3[k], ws3 = s3f[k];
        const t1r = wc2 * r1 - ws2 * j1, t1i = wc2 * j1 + ws2 * r1;
        const t2r = wc1 * r2 - ws1 * j2, t2i = wc1 * j2 + ws1 * r2;
        const t3r = wc3 * r3 - ws3 * j3, t3i = wc3 * j3 + ws3 * r3;
        const a0r = r0 + t1r, a0i = j0 + t1i;
        const a1r = r0 - t1r, a1i = j0 - t1i;
        const b0r = t2r + t3r, b0i = t2i + t3i;
        const b1r = t2r - t3r, b1i = t2i - t3i;
        re[i0] = a0r + b0r; im[i0] = a0i + b0i;
        re[i2] = a0r - b0r; im[i2] = a0i - b0i;
        re[i1] = a1r + b1i; im[i1] = a1i - b1r;
        re[i3] = a1r - b1i; im[i3] = a1i + b1r;
      }
    }
  }

  const r2 = meta.r2Final;
  if (r2) {
    const { half, c, sf } = r2;
    const q0 = off + half;
    const tr0 = re[q0], ti0 = im[q0];
    const pr0 = re[off], pi0 = im[off];
    re[q0] = pr0 - tr0; im[q0] = pi0 - ti0;
    re[off] = pr0 + tr0; im[off] = pi0 + ti0;
    for (let k = 1; k < half; k++) {
      const p = off + k, q = p + half;
      const wr = c[k], wi = sf[k];
      const rq = re[q], iq = im[q];
      const tr = wr * rq - wi * iq;
      const ti = wr * iq + wi * rq;
      const rp = re[p], ip = im[p];
      re[q] = rp - tr; im[q] = ip - ti;
      re[p] = rp + tr; im[p] = ip + ti;
    }
  }
}

// Specialized Radix-4 DIT Inverse 1D FFT (in-place at offset `off`, unscaled)
function fft1dInv(re, im, off, meta) {
  const n = meta.n;
  const swapA = meta.swapA;
  const swapB = meta.swapB;
  const swapLen = swapA.length;
  for (let s = 0; s < swapLen; s++) {
    const i = off + swapA[s];
    const j = off + swapB[s];
    let t = re[i]; re[i] = re[j]; re[j] = t;
    t = im[i]; im[i] = im[j]; im[j] = t;
  }

  const end = off + n;
  // Fused stage 1+2 (radix-4, len=4, zero multiplies)
  for (let i = off; i < end; i += 4) {
    const ar = re[i], ai = im[i];
    const br = re[i + 1], bi = im[i + 1];
    const cr = re[i + 2], ci = im[i + 2];
    const dr = re[i + 3], di = im[i + 3];
    const t0r = ar + br, t0i = ai + bi;
    const t1r = ar - br, t1i = ai - bi;
    const t2r = cr + dr, t2i = ci + di;
    const t3r = cr - dr, t3i = ci - di;
    re[i] = t0r + t2r;     im[i] = t0i + t2i;
    re[i + 2] = t0r - t2r; im[i + 2] = t0i - t2i;
    re[i + 1] = t1r - t3i; im[i + 1] = t1i + t3r;
    re[i + 3] = t1r + t3i; im[i + 3] = t1i - t3r;
  }

  const r4Stages = meta.r4Stages;
  for (let si = 0; si < r4Stages.length; si++) {
    const { len, q, c1, s1i, c2, s2i, c3, s3i } = r4Stages[si];
    const q2 = q << 1;
    const q3 = q2 + q;
    for (let i = off; i < end; i += len) {
      // k = 0: w1 = w2 = w3 = (1, 0)
      {
        const i1 = i + q, i2 = i + q2, i3 = i + q3;
        const r0 = re[i], j0 = im[i];
        const r1 = re[i1], j1 = im[i1];
        const r2 = re[i2], j2 = im[i2];
        const r3 = re[i3], j3 = im[i3];
        const a0r = r0 + r1, a0i = j0 + j1;
        const a1r = r0 - r1, a1i = j0 - j1;
        const b0r = r2 + r3, b0i = j2 + j3;
        const b1r = r2 - r3, b1i = j2 - j3;
        re[i] = a0r + b0r;  im[i] = a0i + b0i;
        re[i2] = a0r - b0r; im[i2] = a0i - b0i;
        re[i1] = a1r - b1i; im[i1] = a1i + b1r;
        re[i3] = a1r + b1i; im[i3] = a1i - b1r;
      }
      for (let k = 1; k < q; k++) {
        const i0 = i + k, i1 = i0 + q, i2 = i0 + q2, i3 = i0 + q3;
        const r0 = re[i0], j0 = im[i0];
        const r1 = re[i1], j1 = im[i1];
        const r2 = re[i2], j2 = im[i2];
        const r3 = re[i3], j3 = im[i3];
        const wc2 = c2[k], ws2 = s2i[k];
        const wc1 = c1[k], ws1 = s1i[k];
        const wc3 = c3[k], ws3 = s3i[k];
        const t1r = wc2 * r1 - ws2 * j1, t1i = wc2 * j1 + ws2 * r1;
        const t2r = wc1 * r2 - ws1 * j2, t2i = wc1 * j2 + ws1 * r2;
        const t3r = wc3 * r3 - ws3 * j3, t3i = wc3 * j3 + ws3 * r3;
        const a0r = r0 + t1r, a0i = j0 + t1i;
        const a1r = r0 - t1r, a1i = j0 - t1i;
        const b0r = t2r + t3r, b0i = t2i + t3i;
        const b1r = t2r - t3r, b1i = t2i - t3i;
        re[i0] = a0r + b0r; im[i0] = a0i + b0i;
        re[i2] = a0r - b0r; im[i2] = a0i - b0i;
        re[i1] = a1r - b1i; im[i1] = a1i + b1r;
        re[i3] = a1r + b1i; im[i3] = a1i - b1r;
      }
    }
  }

  const r2 = meta.r2Final;
  if (r2) {
    const { half, c, si } = r2;
    const q0 = off + half;
    const tr0 = re[q0], ti0 = im[q0];
    const pr0 = re[off], pi0 = im[off];
    re[q0] = pr0 - tr0; im[q0] = pi0 - ti0;
    re[off] = pr0 + tr0; im[off] = pi0 + ti0;
    for (let k = 1; k < half; k++) {
      const p = off + k, q = p + half;
      const wr = c[k], wi = si[k];
      const rq = re[q], iq = im[q];
      const tr = wr * rq - wi * iq;
      const ti = wr * iq + wi * rq;
      const rp = re[p], ip = im[p];
      re[q] = rp - tr; im[q] = ip - ti;
      re[p] = rp + tr; im[p] = ip + ti;
    }
  }
}

// Forward 2D FFT skipping trailing all-zero rows [activeRows..fy-1] with 4-column cache blocking
function fft2dForward(re, im, fy, fx, activeRows, mx, my) {
  for (let y = 0; y < activeRows; y++) {
    fft1dFwd(re, im, y * fx, mx);
  }
  const c1 = fy, c2 = fy << 1, c3 = c1 + c2;
  for (let x = 0; x < fx; x += 4) {
    for (let y = 0; y < fy; y++) {
      const idx = y * fx + x;
      _fftColTileRe[y] = re[idx];          _fftColTileIm[y] = im[idx];
      _fftColTileRe[c1 + y] = re[idx + 1]; _fftColTileIm[c1 + y] = im[idx + 1];
      _fftColTileRe[c2 + y] = re[idx + 2]; _fftColTileIm[c2 + y] = im[idx + 2];
      _fftColTileRe[c3 + y] = re[idx + 3]; _fftColTileIm[c3 + y] = im[idx + 3];
    }
    fft1dFwd(_fftColTileRe, _fftColTileIm, 0, my);
    fft1dFwd(_fftColTileRe, _fftColTileIm, c1, my);
    fft1dFwd(_fftColTileRe, _fftColTileIm, c2, my);
    fft1dFwd(_fftColTileRe, _fftColTileIm, c3, my);
    for (let y = 0; y < fy; y++) {
      const idx = y * fx + x;
      re[idx] = _fftColTileRe[y];          im[idx] = _fftColTileIm[y];
      re[idx + 1] = _fftColTileRe[c1 + y]; im[idx + 1] = _fftColTileIm[c1 + y];
      re[idx + 2] = _fftColTileRe[c2 + y]; im[idx + 2] = _fftColTileIm[c2 + y];
      re[idx + 3] = _fftColTileRe[c3 + y]; im[idx + 3] = _fftColTileIm[c3 + y];
    }
  }
}

// Partial-output inverse 2D FFT: exact for [0..vh-1] x [0..vw-1] with 4-column cache blocking
function fft2dInversePartial(re, im, fy, fx, vh, vw, mx, my) {
  for (let y = 0; y < fy; y++) {
    fft1dInv(re, im, y * fx, mx);
  }
  const invSize = 1.0 / (fx * fy);
  const c1 = fy, c2 = fy << 1, c3 = c1 + c2;
  const vw4 = vw & ~3;
  for (let x = 0; x < vw4; x += 4) {
    for (let y = 0; y < fy; y++) {
      const idx = y * fx + x;
      _fftColTileRe[y] = re[idx];          _fftColTileIm[y] = im[idx];
      _fftColTileRe[c1 + y] = re[idx + 1]; _fftColTileIm[c1 + y] = im[idx + 1];
      _fftColTileRe[c2 + y] = re[idx + 2]; _fftColTileIm[c2 + y] = im[idx + 2];
      _fftColTileRe[c3 + y] = re[idx + 3]; _fftColTileIm[c3 + y] = im[idx + 3];
    }
    fft1dInv(_fftColTileRe, _fftColTileIm, 0, my);
    fft1dInv(_fftColTileRe, _fftColTileIm, c1, my);
    fft1dInv(_fftColTileRe, _fftColTileIm, c2, my);
    fft1dInv(_fftColTileRe, _fftColTileIm, c3, my);
    for (let y = 0; y < vh; y++) {
      const idx = y * fx + x;
      re[idx] = _fftColTileRe[y] * invSize;          im[idx] = _fftColTileIm[y] * invSize;
      re[idx + 1] = _fftColTileRe[c1 + y] * invSize; im[idx + 1] = _fftColTileIm[c1 + y] * invSize;
      re[idx + 2] = _fftColTileRe[c2 + y] * invSize; im[idx + 2] = _fftColTileIm[c2 + y] * invSize;
      re[idx + 3] = _fftColTileRe[c3 + y] * invSize; im[idx + 3] = _fftColTileIm[c3 + y] * invSize;
    }
  }
  for (let x = vw4; x < vw; x++) {
    for (let y = 0; y < fy; y++) {
      const idx = y * fx + x;
      _fftColTileRe[y] = re[idx];
      _fftColTileIm[y] = im[idx];
    }
    fft1dInv(_fftColTileRe, _fftColTileIm, 0, my);
    for (let y = 0; y < vh; y++) {
      const idx = y * fx + x;
      re[idx] = _fftColTileRe[y] * invSize;
      im[idx] = _fftColTileIm[y] * invSize;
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

// Hoist decoded 48x36 stamp template and dilated mask at module scope (< 0.1 ms)
const STAMP_TPL_F64 = (() => {
  const raw = decodeBase64Bytes(EDITION_STAMP_B64);
  if (raw.length !== TPL_W * TPL_H) {
    throw new Error(`Embedded edition stamp template size mismatch: ${raw.length}`);
  }
  const tpl = new Float64Array(TPL_W * TPL_H);
  for (let i = 0; i < raw.length; i++) tpl[i] = raw[i];
  return tpl;
})();

const STAMP_MASK_F64 = (() => {
  const dark = new Uint8Array(TPL_W * TPL_H);
  for (let i = 0; i < STAMP_TPL_F64.length; i++) {
    dark[i] = STAMP_TPL_F64[i] < MASK_DARK ? 1 : 0;
  }
  const dilated = dilateOnes(dark, TPL_W, TPL_H, MASK_GROW);
  const mask = new Float64Array(TPL_W * TPL_H);
  for (let i = 0; i < dilated.length; i++) mask[i] = dilated[i];
  return mask;
})();

function getStampPlans() {
  if (stampPlanCache) return stampPlanCache;

  const plans = [];
  for (const [name, x0, x1, y0, y1, scales] of STAMP_REGIONS) {
    const rw = x1 - x0;
    const rh = y1 - y0;
    const fx = nextPow2(rw);
    const fy = nextPow2(rh);
    const mx = getFftMeta(fx);
    const my = getFftMeta(fy);
    const size = fx * fy;
    const entries = [];

    for (const s of scales) {
      const tw = Math.round(TPL_W * s);
      const th = Math.round(TPL_H * s);
      const vh = rh - th + 1;
      const vw = rw - tw + 1;
      if (vh <= 0 || vw <= 0) continue;

      const t = applyResample2dTemplate(STAMP_TPL_F64, TPL_W, TPL_H, tw, th);
      const m = resizeNearest(STAMP_MASK_F64, TPL_W, TPL_H, tw, th);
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

      fft2dForward(tmRe, tmIm, fy, fx, th, mx, my);
      fft2dForward(mRe, mIm, fy, fx, th, mx, my);
      for (let i = 0; i < size; i++) {
        tmIm[i] = -tmIm[i];
        mIm[i] = -mIm[i];
      }

      entries.push({
        scale: s,
        tw,
        th,
        vh,
        vw,
        maskSum,
        invMaskSum: 1.0 / maskSum,
        tEnergy,
        fkTmRe: tmRe,
        fkTmIm: tmIm,
        fkMRe: mRe,
        fkMIm: mIm,
      });
    }

    // Pack pairs of purely-real `sumMi2` correlations (M_A + i*M_B) to halve `rm` IFFTs
    const pairs = [];
    for (let i = 0; i < entries.length; i += 2) {
      const a = entries[i];
      const b = i + 1 < entries.length ? entries[i + 1] : null;
      if (b) {
        const fkMABRe = new Float64Array(size);
        const fkMABIm = new Float64Array(size);
        const aRe = a.fkMRe, aIm = a.fkMIm;
        const bRe = b.fkMRe, bIm = b.fkMIm;
        for (let k = 0; k < size; k++) {
          fkMABRe[k] = aRe[k] - bIm[k];
          fkMABIm[k] = aIm[k] + bRe[k];
        }
        a.fkMRe = null; a.fkMIm = null;
        b.fkMRe = null; b.fkMIm = null;
        pairs.push({
          a,
          b,
          fkMABRe,
          fkMABIm,
          maxVh: a.vh > b.vh ? a.vh : b.vh,
          maxVw: a.vw > b.vw ? a.vw : b.vw,
        });
      } else {
        pairs.push({
          a,
          b: null,
          fkMABRe: a.fkMRe,
          fkMABIm: a.fkMIm,
          maxVh: a.vh,
          maxVw: a.vw,
        });
        a.fkMRe = null; a.fkMIm = null;
      }
    }

    plans.push({ name, x0, x1, y0, y1, rw, rh, fx, fy, mx, my, size, pairs });
  }

  stampPlanCache = plans;
  return plans;
}

function editionStampFromSource(srcDesc) {
  const plans = getStampPlans();
  let bestScore = -1.0;
  let bestRegion = null;
  let bestX = 0;
  let bestY = 0;
  let bestScale = 1.0;

  for (let pi = 0; pi < plans.length; pi++) {
    const { name, x0, x1, y0, y1, rw, rh, fx, fy, mx, my, size, pairs } = plans[pi];

    // Resample ONLY this region's pixels from the source image
    resampleRoiToBuf(srcDesc, x0, x1, y0, y1, _roiBuf);

    // Pack real I and I^2 into one complex buffer (_rtmRe + i*_rtmIm) for a single forward 2D FFT
    _rtmRe.fill(0, 0, size);
    _rtmIm.fill(0, 0, size);
    for (let y = 0; y < rh; y++) {
      const sRow = y * rw;
      const dRow = y * fx;
      for (let x = 0; x < rw; x++) {
        const v = _roiBuf[sRow + x];
        _rtmRe[dRow + x] = v;
        _rtmIm[dRow + x] = v * v;
      }
    }

    fft2dForward(_rtmRe, _rtmIm, fy, fx, rh, mx, my);

    // Unpack FI = FFT2(I) and FI2 = FFT2(I^2) via Hermitian symmetry
    const fxMask = fx - 1;
    for (let ky = 0; ky < fy; ky++) {
      const row = ky * fx;
      const cRow = (ky === 0 ? 0 : fy - ky) * fx;
      for (let kx = 0; kx < fx; kx++) {
        const k = row + kx;
        const kc = cRow + ((fx - kx) & fxMask);
        const ar = _rtmRe[k], ai = _rtmIm[k];
        const br = _rtmRe[kc], bi = _rtmIm[kc];
        _fiRe[k] = 0.5 * (ar + br);
        _fiIm[k] = 0.5 * (ai - bi);
        _fi2Re[k] = 0.5 * (ai + bi);
        _fi2Im[k] = 0.5 * (br - ar);
      }
    }

    for (let j = 0; j < pairs.length; j++) {
      const pair = pairs[j];
      const fkMABRe = pair.fkMABRe;
      const fkMABIm = pair.fkMABIm;

      // Single inverse 2D FFT yields sumMi2 for pair.a in _rmRe and pair.b in _rmIm
      for (let k = 0; k < size; k++) {
        const a2r = _fi2Re[k], a2i = _fi2Im[k];
        const mr = fkMABRe[k], mi = fkMABIm[k];
        _rmRe[k] = a2r * mr - a2i * mi;
        _rmIm[k] = a2r * mi + a2i * mr;
      }
      fft2dInversePartial(_rmRe, _rmIm, fy, fx, pair.maxVh, pair.maxVw, mx, my);

      const count = pair.b ? 2 : 1;
      for (let side = 0; side < count; side++) {
        const entry = side === 0 ? pair.a : pair.b;
        const sumMi2Arr = side === 0 ? _rmRe : _rmIm;
        const { scale, vh, vw, invMaskSum, tEnergy, fkTmRe, fkTmIm } = entry;

        for (let k = 0; k < size; k++) {
          const ar = _fiRe[k], ai = _fiIm[k];
          const br = fkTmRe[k], bi = fkTmIm[k];
          _rtmRe[k] = ar * br - ai * bi;
          _rtmIm[k] = ar * bi + ai * br;
        }
        fft2dInversePartial(_rtmRe, _rtmIm, fy, fx, vh, vw, mx, my);

        let threshCoeff = bestScore > 0.0 ? bestScore * bestScore * tEnergy * (1.0 - 1e-12) : 0.0;
        for (let ly = 0; ly < vh; ly++) {
          const row = ly * fx;
          for (let lx = 0; lx < vw; lx++) {
            const idx = row + lx;
            const num = _rtmRe[idx];
            if (bestScore >= 0.0 && num <= 0.0) continue;
            const sumMi = _rtmIm[idx];
            const sumMi2 = sumMi2Arr[idx];
            const varI = sumMi2 - sumMi * sumMi * invMaskSum;
            const vf = 1e-9 * sumMi2;
            const varFloor = vf > 1e-4 ? vf : 1e-4;
            if (!(varI > varFloor)) continue;
            if (bestScore > 0.0 && !(num * num > threshCoeff * varI)) continue;
            if (!Number.isFinite(num) || !Number.isFinite(varI)) continue;
            let val = num / Math.sqrt(tEnergy * varI);
            if (val > 1.0) val = 1.0;
            else if (val < -1.0) val = -1.0;
            if (val > bestScore) {
              bestScore = val;
              bestRegion = name;
              bestX = x0 + lx;
              bestY = y0 + ly;
              bestScale = scale;
              threshCoeff = bestScore > 0.0 ? bestScore * bestScore * tEnergy * (1.0 - 1e-12) : 0.0;
            }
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

function bandStrengthFromScratch(diff, n, totalSum, invN, proj, projLen, invProjLen, dftTable) {
  const mean = totalSum * invN;
  let sq = 0.0;
  for (let i = 0; i < n; i++) {
    const d = diff[i] - mean;
    sq += d * d;
  }
  const spread = Math.sqrt(sq * invN);
  if (spread < 1e-3) return 0.0;

  let pMean = 0.0;
  for (let i = 0; i < projLen; i++) pMean += proj[i];
  pMean *= invProjLen;
  for (let i = 0; i < projLen; i++) proj[i] -= pMean;

  const { nBins, length, cosTable, sinTable } = dftTable;
  let powerSum = 0.0;
  for (let bi = 0; bi < nBins; bi++) {
    const row = bi * length;
    let re = 0.0;
    let im = 0.0;
    for (let i = 0; i < length; i++) {
      const pv = proj[i];
      re += cosTable[row + i] * pv;
      im += sinTable[row + i] * pv;
    }
    powerSum += re * re + im * im;
  }
  const bpStd = Math.sqrt(2.0 * powerSum) * invProjLen;
  return bpStd / spread;
}

/**
 * Unified linear-streaming e-Card strip scorer for both Bottom (90x280) and
 * transposed Left (75x640) strips:
 *   1. Single-pass symmetric horizontal pre-blur (sigma=1.5 & 8.0) along `longLen`
 *   2. Single-pass interior cross-blur (sigma=1.5) for rows [6 .. stripDepth-7]
 *      (reused across all overlapping sliding windows with 0 boundary drift)
 *   3. Exact centrosymmetric 15x15 Even/Odd sigma=8.0 cross-blur (unrolled x3)
 *      fused with sigma=1.5 DoG subtraction and 1D projection
 */
function scoreEcardStrip(strip, stripDepth, longLen, reflectLong80, dftTable) {
  const padLen = longLen + 2 * R80;
  for (let r = 0; r < stripDepth; r++) {
    const row = r * longLen;
    for (let i = 0; i < padLen; i++) {
      _ecPadRow[i] = strip[row + reflectLong80[i]];
    }
    for (let x = 0; x < longLen; x++) {
      const c = x + R80;
      const cv = _ecPadRow[c];
      _ecPre15[row + x] =
        cv * K15_0 +
        (_ecPadRow[c - 1] + _ecPadRow[c + 1]) * K15_1 +
        (_ecPadRow[c - 2] + _ecPadRow[c + 2]) * K15_2 +
        (_ecPadRow[c - 3] + _ecPadRow[c + 3]) * K15_3 +
        (_ecPadRow[c - 4] + _ecPadRow[c + 4]) * K15_4 +
        (_ecPadRow[c - 5] + _ecPadRow[c + 5]) * K15_5 +
        (_ecPadRow[c - 6] + _ecPadRow[c + 6]) * K15_6;

      let a80 = cv * K80_0;
      for (let d = 1; d <= R80; d++) {
        a80 += (_ecPadRow[c - d] + _ecPadRow[c + d]) * K80_H[d];
      }
      _ecPre80[row + x] = a80;
    }
  }

  // Precompute interior sigma=1.5 cross-blur once for rows [R15 .. stripDepth - R15 - 1]
  const intEnd = stripDepth - R15;
  for (let r = R15; r < intEnd; r++) {
    const r0 = r * longLen;
    const r1p = r0 - longLen,      r1n = r0 + longLen;
    const r2p = r0 - 2 * longLen,  r2n = r0 + 2 * longLen;
    const r3p = r0 - 3 * longLen,  r3n = r0 + 3 * longLen;
    const r4p = r0 - 4 * longLen,  r4n = r0 + 4 * longLen;
    const r5p = r0 - 5 * longLen,  r5n = r0 + 5 * longLen;
    const r6p = r0 - 6 * longLen,  r6n = r0 + 6 * longLen;
    for (let x = 0; x < longLen; x++) {
      _ecV15Int[r0 + x] =
        _ecPre15[r0 + x] * K15_0 +
        (_ecPre15[r1p + x] + _ecPre15[r1n + x]) * K15_1 +
        (_ecPre15[r2p + x] + _ecPre15[r2n + x]) * K15_2 +
        (_ecPre15[r3p + x] + _ecPre15[r3n + x]) * K15_3 +
        (_ecPre15[r4p + x] + _ecPre15[r4n + x]) * K15_4 +
        (_ecPre15[r5p + x] + _ecPre15[r5n + x]) * K15_5 +
        (_ecPre15[r6p + x] + _ecPre15[r6n + x]) * K15_6;
    }
  }

  const bandN = ECARD_BAND_DEPTH * longLen;
  const invBandN = 1.0 / bandN;
  const invLongLen = 1.0 / longLen;
  const maxRel = stripDepth - ECARD_BAND_DEPTH;
  const wE = BAND_W30_80_EVEN;
  const wO = BAND_W30_80_ODD;
  let best = 0.0;

  for (let rel = 0; rel <= maxRel; rel += ECARD_SLIDE_STEP) {
    // Decompose 30 rows of _ecPre80 into 15 even + 15 odd rows
    for (let s = 0; s < ECARD_BAND_HALF; s++) {
      const rTop = (rel + s) * longLen;
      const rBot = (rel + (ECARD_BAND_DEPTH - 1 - s)) * longLen;
      const hRow = s * longLen;
      for (let x = 0; x < longLen; x++) {
        const a = _ecPre80[rTop + x];
        const b = _ecPre80[rBot + x];
        _ecEven[hRow + x] = a + b;
        _ecOdd[hRow + x] = a - b;
      }
    }

    _ecProj.fill(0, 0, longLen);
    let totalSum = 0.0;

    for (let y = 0; y < ECARD_BAND_HALF; y++) {
      const yMir = ECARD_BAND_DEPTH - 1 - y;
      const wRow = y * ECARD_BAND_HALF;

      // Exact centrosymmetric folded sigma=8.0 blur (15 terms, unrolled x3 to cut acc traffic 3x)
      {
        const e0 = wE[wRow],     e1 = wE[wRow + 1], e2 = wE[wRow + 2];
        const o0 = wO[wRow],     o1 = wO[wRow + 1], o2 = wO[wRow + 2];
        const h1 = longLen,      h2 = longLen << 1;
        for (let x = 0; x < longLen; x++) {
          _ecEvAcc[x] = _ecEven[x] * e0 + _ecEven[h1 + x] * e1 + _ecEven[h2 + x] * e2;
          _ecOdAcc[x] = _ecOdd[x] * o0 + _ecOdd[h1 + x] * o1 + _ecOdd[h2 + x] * o2;
        }
      }
      for (let s = 3; s < ECARD_BAND_HALF; s += 3) {
        const e0 = wE[wRow + s], e1 = wE[wRow + s + 1], e2 = wE[wRow + s + 2];
        const o0 = wO[wRow + s], o1 = wO[wRow + s + 1], o2 = wO[wRow + s + 2];
        const h0 = s * longLen,  h1 = h0 + longLen,     h2 = h1 + longLen;
        for (let x = 0; x < longLen; x++) {
          _ecEvAcc[x] += _ecEven[h0 + x] * e0 + _ecEven[h1 + x] * e1 + _ecEven[h2 + x] * e2;
          _ecOdAcc[x] += _ecOdd[h0 + x] * o0 + _ecOdd[h1 + x] * o1 + _ecOdd[h2 + x] * o2;
        }
      }

      const dRowA = y * longLen;
      const dRowB = yMir * longLen;

      if (y >= R15) {
        // Interior rows [6..23]: read precomputed _ecV15Int directly (0 sigma=1.5 ops!)
        const srcA = (rel + y) * longLen;
        const srcB = (rel + yMir) * longLen;
        for (let x = 0; x < longLen; x++) {
          const ev = _ecEvAcc[x];
          const od = _ecOdAcc[x];
          const da = _ecV15Int[srcA + x] - (ev + od);
          const db = _ecV15Int[srcB + x] - (ev - od);
          _ecDiff[dRowA + x] = da;
          _ecDiff[dRowB + x] = db;
          const pairSum = da + db;
          _ecProj[x] += pairSum;
          totalSum += pairSum;
        }
      } else {
        // Boundary rows [0..5] and [24..29]: exact per-band BORDER_REFLECT_101 sigma=1.5
        const a0 = (rel + y) * longLen;
        const a1p = (rel + REFLECT_30_15[y + 5]) * longLen, a1n = (rel + REFLECT_30_15[y + 7]) * longLen;
        const a2p = (rel + REFLECT_30_15[y + 4]) * longLen, a2n = (rel + REFLECT_30_15[y + 8]) * longLen;
        const a3p = (rel + REFLECT_30_15[y + 3]) * longLen, a3n = (rel + REFLECT_30_15[y + 9]) * longLen;
        const a4p = (rel + REFLECT_30_15[y + 2]) * longLen, a4n = (rel + REFLECT_30_15[y + 10]) * longLen;
        const a5p = (rel + REFLECT_30_15[y + 1]) * longLen, a5n = (rel + REFLECT_30_15[y + 11]) * longLen;
        const a6p = (rel + REFLECT_30_15[y]) * longLen,     a6n = (rel + REFLECT_30_15[y + 12]) * longLen;

        const b0 = (rel + yMir) * longLen;
        const b1p = (rel + REFLECT_30_15[yMir + 5]) * longLen, b1n = (rel + REFLECT_30_15[yMir + 7]) * longLen;
        const b2p = (rel + REFLECT_30_15[yMir + 4]) * longLen, b2n = (rel + REFLECT_30_15[yMir + 8]) * longLen;
        const b3p = (rel + REFLECT_30_15[yMir + 3]) * longLen, b3n = (rel + REFLECT_30_15[yMir + 9]) * longLen;
        const b4p = (rel + REFLECT_30_15[yMir + 2]) * longLen, b4n = (rel + REFLECT_30_15[yMir + 10]) * longLen;
        const b5p = (rel + REFLECT_30_15[yMir + 1]) * longLen, b5n = (rel + REFLECT_30_15[yMir + 11]) * longLen;
        const b6p = (rel + REFLECT_30_15[yMir]) * longLen,     b6n = (rel + REFLECT_30_15[yMir + 12]) * longLen;

        for (let x = 0; x < longLen; x++) {
          const ev = _ecEvAcc[x];
          const od = _ecOdAcc[x];
          const v15a =
            _ecPre15[a0 + x] * K15_0 +
            (_ecPre15[a1p + x] + _ecPre15[a1n + x]) * K15_1 +
            (_ecPre15[a2p + x] + _ecPre15[a2n + x]) * K15_2 +
            (_ecPre15[a3p + x] + _ecPre15[a3n + x]) * K15_3 +
            (_ecPre15[a4p + x] + _ecPre15[a4n + x]) * K15_4 +
            (_ecPre15[a5p + x] + _ecPre15[a5n + x]) * K15_5 +
            (_ecPre15[a6p + x] + _ecPre15[a6n + x]) * K15_6;
          const da = v15a - (ev + od);
          _ecDiff[dRowA + x] = da;

          const v15b =
            _ecPre15[b0 + x] * K15_0 +
            (_ecPre15[b1p + x] + _ecPre15[b1n + x]) * K15_1 +
            (_ecPre15[b2p + x] + _ecPre15[b2n + x]) * K15_2 +
            (_ecPre15[b3p + x] + _ecPre15[b3n + x]) * K15_3 +
            (_ecPre15[b4p + x] + _ecPre15[b4n + x]) * K15_4 +
            (_ecPre15[b5p + x] + _ecPre15[b5n + x]) * K15_5 +
            (_ecPre15[b6p + x] + _ecPre15[b6n + x]) * K15_6;
          const db = v15b - (ev - od);
          _ecDiff[dRowB + x] = db;

          const pairSum = da + db;
          _ecProj[x] += pairSum;
          totalSum += pairSum;
        }
      }
    }

    for (let x = 0; x < longLen; x++) _ecProj[x] *= INV_ECARD_BAND_DEPTH;
    const val = bandStrengthFromScratch(
      _ecDiff, bandN, totalSum, invBandN,
      _ecProj, longLen, invLongLen, dftTable,
    );
    if (val > best) best = val;
  }

  return best;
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

function ecardReverseFromSource(srcDesc) {
  // 1. Bottom strip: x=[260..540), y=[735..825) -> 90 rows x 280 cols
  resampleRoiToBuf(srcDesc, ECARD_B_X0, ECARD_B_X1, ECARD_B_YA, ECARD_B_YB, _ecStrip);
  const bottom = scoreEcardStrip(_ecStrip, ECARD_B_STRIP_H, ECARD_B_W, REFLECT_B_80, DFT_TABLE_280);

  // 2. Left strip: y=[80..720), x=[0..75) -> resample 640x75 into _roiBuf, transpose once into 75x640 _ecStrip
  resampleRoiToBuf(srcDesc, ECARD_L_XA, ECARD_L_XB, ECARD_L_Y0, ECARD_L_Y1, _roiBuf);
  for (let y = 0; y < ECARD_L_H; y++) {
    const sRow = y * ECARD_L_STRIP_W;
    for (let x = 0; x < ECARD_L_STRIP_W; x++) {
      _ecStrip[x * ECARD_L_H + y] = _roiBuf[sRow + x];
    }
  }
  const left = scoreEcardStrip(_ecStrip, ECARD_L_STRIP_W, ECARD_L_H, REFLECT_L_80, DFT_TABLE_640);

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
  const srcDesc = resolveSource(crop);
  return editionStampFromSource(srcDesc);
}

/**
 * Detect e-Card reverse-holo bars vs dot-code strips on a straightened card canvas / ImageData.
 */
export function detectEcardReverse(crop) {
  const srcDesc = resolveSource(crop);
  return ecardReverseFromSource(srcDesc);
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

  const srcDesc = resolveSource(crop);
  const result = skippedResult();
  result.checked = true;

  if (checkEdition) {
    const st = editionStampFromSource(srcDesc);
    result.firstEdition = st.firstEdition;
    result.editionStampScore = st.score;
    result.editionStampRegion = st.region;
  }

  if (checkEcard) {
    const ec = ecardReverseFromSource(srcDesc);
    result.ecardReading = ec.reading;
    result.ecardReverseScore = ec.score;
    result.ecardBottom = ec.bottom;
    result.ecardLeft = ec.left;
  }

  return result;
}
