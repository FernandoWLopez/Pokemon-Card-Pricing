/**
 * Browser-side CardCorpus CRNN collector-number reader & constrained CTC scorer
 * (pure zero-build ES6 module, 100% dual-parity mirror of `ml/number_reader.py`).
 *
 * Uses the Apache-2.0 `cardcorpus/pokemon-card-scanner` CRNN model exported to
 * symmetric INT8 ONNX opset-14 (`docs/data/number-reader-i8.onnx.gz`).
 *
 * Exports:
 *   NUMBER_READER_SETTINGS
 *   initNumberReader
 *   isNumberReaderReady
 *   readCardNumberAndFit
 *   ctcLogLikelihood
 *   candidateNumberStrings
 */

// Embedded verbatim from cardcorpus/pokemon-card-scanner models/number-reader.json (Apache-2.0)
export const NUMBER_READER_SETTINGS = Object.freeze({
  charset: '0123456789/No.-ABCDEFGHIJKLMOPQRSTUVWXYZ',
  strip: Object.freeze([48, 384]),
  slots: Object.freeze([
    Object.freeze({ cx: 0.2183, cy: 0.9585, w: 0.1, h: 0.0149, n: 4601 }),
    Object.freeze({ cx: 0.83, cy: 0.9566, w: 0.0984, h: 0.0159, n: 2540 }),
    Object.freeze({ cx: 0.161, cy: 0.9497, w: 0.1866, h: 0.0254, n: 1968 }),
    Object.freeze({ cx: 0.6829, cy: 0.959, w: 0.3802, h: 0.0212, n: 401 }),
    Object.freeze({ cx: 0.7219, cy: 0.958, w: 0.3594, h: 0.0239, n: 179 }),
    Object.freeze({ cx: 0.288, cy: 0.9583, w: 0.2115, h: 0.0239, n: 42 }),
  ]),
  denominators: Object.freeze([
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 58, 59, 60, 61, 62, 63,
    64, 66, 67, 68, 69, 70, 71, 72, 73, 75, 76, 78, 80, 81, 82, 83, 84, 86, 87,
    88, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 105, 106,
    107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 119, 122, 123, 124, 125,
    126, 127, 128, 129, 130, 131, 132, 135, 136, 138, 139, 140, 141, 142, 144,
    145, 146, 147, 149, 150, 151, 153, 154, 156, 157, 158, 159, 160, 162, 163,
    164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178,
    181, 182, 183, 184, 185, 186, 187, 189, 190, 191, 192, 193, 194, 195, 196,
    197, 198, 200, 202, 203, 204, 205, 207, 208, 214, 217, 222, 236, 264, 324,
    342, 414, 742,
  ]),
});

const CHARSET = NUMBER_READER_SETTINGS.charset;
const NUM_CLASSES = CHARSET.length + 1; // 41 (0 = CTC blank)
const STRIP_H = NUMBER_READER_SETTINGS.strip[0];
const STRIP_W = NUMBER_READER_SETTINGS.strip[1];
const DENOM_SET = new Set(NUMBER_READER_SETTINGS.denominators);

const CHAR_TO_IDX = new Map();
for (let i = 0; i < CHARSET.length; i++) {
  CHAR_TO_IDX.set(CHARSET[i], i + 1);
}

// Mirror of GRIDS in ml/number_reader.py: [dys, dxs, scales]
const GRIDS = Object.freeze({
  compact: [[-0.012, 0.0, 0.012], [0.0], [1.0]],                           // 18 strips
  balanced: [[-0.014, 0.0, 0.014], [0.0], [0.92, 1.12]],                  // 36 base + 12 corner = 48 strips
  wide: [[-0.02, -0.01, 0.0, 0.01, 0.02], [0.0], [0.92, 1.12]],           // 60 base + 12 corner = 72 strips
  aligned: [[-0.008, 0.0, 0.008], [0.0], [0.92, 1.12]],                   // 36 strips
  box: [[-0.025, -0.012, 0.0, 0.012, 0.025], [-0.04, 0.0, 0.04], [0.92, 1.12]], // 180 strips
});

// Targeted corner/e-Card/binder strips appended for 'balanced' and 'wide' grids: [cx, cy, w, h, scale].
// Verbatim parity with EXTRA_CORNER_STRIPS in ml/number_reader.py.
export const EXTRA_CORNER_STRIPS = Object.freeze([
  // Extreme bottom-right WOTC / LC / EX / e-Card corner
  Object.freeze([0.905, 0.950, 0.108, 0.017, 0.92]),
  Object.freeze([0.905, 0.950, 0.108, 0.017, 1.12]),
  Object.freeze([0.905, 0.964, 0.108, 0.017, 0.92]),
  Object.freeze([0.905, 0.964, 0.108, 0.017, 1.12]),
  Object.freeze([0.905, 0.976, 0.108, 0.017, 0.92]),
  Object.freeze([0.905, 0.976, 0.108, 0.017, 1.12]),
  // Mid-right shifted WOTC / binder pocket
  Object.freeze([0.870, 0.968, 0.102, 0.017, 1.12]),
  // Upper-right e-Card dot-code clearance & tilted cards
  Object.freeze([0.830, 0.932, 0.102, 0.017, 1.12]),
  Object.freeze([0.875, 0.932, 0.105, 0.017, 1.12]),
  // Tight/binder extreme bottom-right wide footer
  Object.freeze([0.722, 0.983, 0.360, 0.023, 1.00]),
  // Tight/binder extreme bottom-left SV / ME / SWSH corner
  Object.freeze([0.130, 0.976, 0.130, 0.020, 1.12]),
  Object.freeze([0.161, 0.976, 0.187, 0.025, 1.00]),
]);
const GRIDS_WITH_CORNER_EXPANSION = new Set(['balanced', 'wide']);
const FREE_READ_MIN_CHAR_CONF = 0.72;

const DEFAULT_GRID = 'balanced';
const ORT_CDN_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs';
const ORT_WASM_PATHS = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const IDB_NAME = 'pokevault-number-reader-v1';
const IDB_STORE = 'models';
const IDB_KEY_PREFIX = 'number-reader-i8-v1:';

const ND_RE = /^(\d{1,3})\/(\d{1,3})$/;
const CODE_RE = /^[0-9A-Z][0-9A-Z/.\-]{1,11}$/;
const NUM_ONLY_RE = /^(\d{1,3})$/;
const PREFIX_NUM_RE = /^([A-Za-z]+)(\d{1,3})([a-z]?)$/;

const PROMO_SET_PREFIX = Object.freeze({
  svp: 'SVP',
  bwp: 'BW',
  swshp: 'SWSH',
  xyp: 'XY',
  smp: 'SM',
  dpp: 'DP',
  hgssp: 'HGSS',
  mep: 'MEP',
});

const SUBSET_FRAC_PREFIXES = new Set(['SL', 'SH', 'SV', 'RC', 'TG', 'GG', 'AR', 'RT', 'H']);
const PROMO_PAD3_PREFIXES = new Set(['SWSH', 'SM', 'SVP', 'XY', 'BW', 'DP', 'HGSS', 'MEP']);

let _ort = null;
let _session = null;
let _inputName = 'x';
let _outputName = 'logits';
let _initPromise = null;
let _modelUrlLoaded = null;

// ---------------------------------------------------------------------------
// IndexedDB cache (dedicated DB so it never collides with scanner-engine.js)
// ---------------------------------------------------------------------------

function openModelDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB unavailable'));
      return;
    }
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error('IndexedDB open failed'));
  });
}

async function idbGet(key) {
  try {
    const db = await openModelDb();
    return await new Promise((resolve) => {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => {
        db.close();
        resolve(req.result || null);
      };
      req.onerror = () => {
        db.close();
        resolve(null);
      };
    });
  } catch {
    return null;
  }
}

async function idbSet(key, value) {
  try {
    const db = await openModelDb();
    await new Promise((resolve) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).put(value, key);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    });
  } catch {
    // Ignore storage quota or private browsing failures.
  }
}

async function loadOrt(ortUrl = ORT_CDN_URL, wasmPaths = ORT_WASM_PATHS) {
  if (_ort) return _ort;
  let ortMod = globalThis.ort || null;
  if (!ortMod) {
    const imported = await import(ortUrl);
    ortMod = imported?.InferenceSession ? imported : (imported?.default || globalThis.ort || imported);
  }
  if (!ortMod || typeof ortMod.InferenceSession?.create !== 'function') {
    throw new Error('Failed to load onnxruntime-web InferenceSession');
  }
  if (ortMod.env?.wasm) {
    ortMod.env.wasm.numThreads = 1;
    if (wasmPaths && !globalThis.ort) {
      ortMod.env.wasm.wasmPaths = wasmPaths;
    } else if (wasmPaths && !ortMod.env.wasm.wasmPaths) {
      ortMod.env.wasm.wasmPaths = wasmPaths;
    }
  }
  _ort = ortMod;
  return _ort;
}

async function fetchAndDecompressModel(modelUrl) {
  const cacheKey = IDB_KEY_PREFIX + modelUrl;
  const cached = await idbGet(cacheKey);
  if (cached && cached.byteLength > 100000) {
    return cached instanceof Uint8Array ? cached : new Uint8Array(cached);
  }

  const resp = await fetch(modelUrl);
  if (!resp.ok) {
    throw new Error(`Number reader model fetch failed: HTTP ${resp.status} (${modelUrl})`);
  }
  const rawBuf = await resp.arrayBuffer();
  const rawU8 = new Uint8Array(rawBuf);

  let onnxBuf;
  if (rawU8.length >= 2 && rawU8[0] === 0x1f && rawU8[1] === 0x8b) {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('Browser lacks DecompressionStream("gzip")');
    }
    const ds = new DecompressionStream('gzip');
    const stream = new Response(rawU8).body.pipeThrough(ds);
    onnxBuf = await new Response(stream).arrayBuffer();
  } else {
    // Static host already decoded Content-Encoding: gzip (or uncompressed URL was passed).
    onnxBuf = rawBuf;
  }

  await idbSet(cacheKey, onnxBuf);
  return new Uint8Array(onnxBuf);
}

// ---------------------------------------------------------------------------
// Public lifecycle API
// ---------------------------------------------------------------------------

export function isNumberReaderReady() {
  return _session !== null;
}

export async function initNumberReader(options = {}) {
  const modelUrl = options.modelUrl || new URL('../data/number-reader-i8.onnx.gz', import.meta.url).href;
  if (_session && _modelUrlLoaded === modelUrl) {
    return { ready: true, modelUrl };
  }
  if (_initPromise && _modelUrlLoaded === modelUrl) {
    return _initPromise;
  }

  _modelUrlLoaded = modelUrl;
  _initPromise = (async () => {
    try {
      const [ort, modelBytes] = await Promise.all([
        loadOrt(options.ortUrl || ORT_CDN_URL, options.wasmPaths || ORT_WASM_PATHS),
        fetchAndDecompressModel(modelUrl),
      ]);
      const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      _session = session;
      _inputName = session.inputNames?.[0] || 'x';
      _outputName = session.outputNames?.[0] || 'logits';
      return { ready: true, modelUrl };
    } catch (err) {
      _session = null;
      _initPromise = null;
      throw err;
    }
  })();

  return _initPromise;
}

// ---------------------------------------------------------------------------
// Candidate number spellings & constrained CTC forward log-likelihood
// ---------------------------------------------------------------------------

function isCharsetOk(s) {
  if (!s) return false;
  for (let i = 0; i < s.length; i++) {
    if (!CHAR_TO_IDX.has(s[i])) return false;
  }
  return true;
}

function padStartNum(n, width) {
  return String(n).padStart(width, '0');
}

export function candidateNumberStrings(localId = '', setTotal = null, setId = '') {
  const lid = String(localId ?? '').replace(/\s+/g, '');
  if (!lid) return [];
  const sid = String(setId ?? '').trim().toLowerCase();
  const parsedTot = setTotal !== null && setTotal !== undefined ? Number(setTotal) : NaN;
  const tot = Number.isFinite(parsedTot) && parsedTot > 0 ? Math.trunc(parsedTot) : null;

  const ordered = [];
  const seen = new Set();
  const push = (s) => {
    if (s && !seen.has(s) && isCharsetOk(s)) {
      seen.add(s);
      ordered.push(s);
    }
  };

  if (lid.includes('/')) {
    push(lid);
    push(lid.toUpperCase());
    const m = ND_RE.exec(lid);
    if (m) {
      const nInt = Number.parseInt(m[1], 10);
      const dInt = Number.parseInt(m[2], 10);
      const dUnpad = String(dInt);
      const dPad3 = padStartNum(dInt, 3);
      push(`${nInt}/${dUnpad}`);
      push(`${padStartNum(nInt, dUnpad.length)}/${dUnpad}`);
      if (dUnpad.length <= 3) {
        push(`${padStartNum(nInt, 3)}/${dPad3}`);
      }
    }
    return ordered;
  }

  if (NUM_ONLY_RE.test(lid)) {
    const nInt = Number.parseInt(lid, 10);
    const nUnpad = String(nInt);
    if (tot !== null) {
      const dStr = String(tot);
      push(`${nUnpad}/${dStr}`);
      push(`${padStartNum(nInt, dStr.length)}/${dStr}`);
      if (dStr.length < 3) {
        push(`${padStartNum(nInt, 3)}/${padStartNum(tot, 3)}`);
      }
      if (lid !== nUnpad) {
        push(`${lid}/${dStr}`);
      }
    }
    const promoPfx = PROMO_SET_PREFIX[sid];
    if (promoPfx) {
      push(`${promoPfx}${lid}`);
      push(`${promoPfx}${padStartNum(nInt, 3)}`);
      push(`${promoPfx}${nUnpad}`);
      push(lid);
      push(nUnpad);
    } else if (tot === null) {
      push(lid);
      push(nUnpad);
    }
    return ordered;
  }

  const mPfx = PREFIX_NUM_RE.exec(lid);
  if (mPfx) {
    const pfx = mPfx[1].toUpperCase();
    const numRaw = mPfx[2];
    const suffix = mPfx[3].toUpperCase();
    const nInt = Number.parseInt(numRaw, 10);
    const numUnpad = String(nInt);
    const numPad2 = padStartNum(nInt, 2);
    const numPad3 = padStartNum(nInt, 3);

    if (tot !== null && SUBSET_FRAC_PREFIXES.has(pfx)) {
      const dStr = String(tot);
      push(`${pfx}${numRaw}/${dStr}`);
      push(`${pfx}${numUnpad}/${dStr}`);
      push(`${pfx}${numPad2}/${dStr}`);
      push(`${pfx}${numUnpad}/${pfx}${dStr}`);
      push(`${pfx}${numPad2}/${pfx}${dStr}`);
    }
    push(`${pfx}${numRaw}${suffix}`);
    push(`${pfx}${numUnpad}${suffix}`);
    push(`${pfx}${numPad2}${suffix}`);
    if (PROMO_PAD3_PREFIXES.has(pfx)) {
      push(`${pfx}${numPad3}${suffix}`);
    }
    return ordered;
  }

  push(lid.toUpperCase());
  return ordered;
}

function logAddExp(a, b) {
  if (a <= -1e29) return b;
  if (b <= -1e29) return a;
  if (a > b) return a + Math.log1p(Math.exp(b - a));
  return b + Math.log1p(Math.exp(a - b));
}

/**
 * Exact constrained CTC forward log-likelihood for `targetStr`.
 *
 * Accepts either:
 *   - flat `Float32Array`/`Float64Array` of length `T * C` (row-major `[t][c]`), OR
 *   - array of timestep rows (`number[][]` / `Float32Array[]`).
 */
export function ctcLogLikelihood(logProbs, targetStr, timeSteps = 96, numClasses = NUM_CLASSES) {
  if (!targetStr) return -Infinity;
  const L = targetStr.length;
  const labels = new Int32Array(L);
  for (let i = 0; i < L; i++) {
    const idx = CHAR_TO_IDX.get(targetStr[i]);
    if (idx === undefined) return -Infinity;
    labels[i] = idx;
  }

  const isNested = Array.isArray(logProbs) && ArrayBuffer.isView(logProbs[0]) || (Array.isArray(logProbs) && Array.isArray(logProbs[0]));
  const T = isNested ? logProbs.length : timeSteps;
  const C = isNested ? logProbs[0].length : numClasses;
  if (L === 0 || T < L) return -Infinity;

  let repeats = 0;
  for (let i = 1; i < L; i++) {
    if (labels[i] === labels[i - 1]) repeats++;
  }
  if (T < L + repeats) return -Infinity;

  const S = 2 * L + 1;
  const ext = new Int32Array(S);
  for (let i = 0; i < L; i++) {
    ext[2 * i + 1] = labels[i];
  }

  const NEG_INF = -1e30;
  let prev = new Float64Array(S);
  let cur = new Float64Array(S);
  prev.fill(NEG_INF);

  if (isNested) {
    prev[0] = logProbs[0][0];
    prev[1] = logProbs[0][ext[1]];
  } else {
    prev[0] = logProbs[0];
    prev[1] = logProbs[ext[1]];
  }

  for (let t = 1; t < T; t++) {
    const rowOff = t * C;
    const row = isNested ? logProbs[t] : null;
    cur.fill(NEG_INF);
    for (let s = 0; s < S; s++) {
      let a = prev[s];
      let b = s >= 1 ? prev[s - 1] : NEG_INF;
      let m = a > b ? a : b;
      const canSkip = s >= 3 && (s & 1) === 1 && ext[s] !== ext[s - 2];
      const c = canSkip ? prev[s - 2] : NEG_INF;
      if (c > m) m = c;
      if (m <= -1e29) continue;

      let acc = Math.exp(a - m);
      if (s >= 1) acc += Math.exp(b - m);
      if (canSkip) acc += Math.exp(c - m);
      const emit = row ? row[ext[s]] : logProbs[rowOff + ext[s]];
      cur[s] = m + Math.log(acc) + emit;
    }
    const tmp = prev;
    prev = cur;
    cur = tmp;
  }

  return logAddExp(prev[S - 1], prev[S - 2]);
}

function logSoftmaxRow(logits, off, out, outOff, C) {
  let maxV = -Infinity;
  for (let c = 0; c < C; c++) {
    const v = logits[off + c];
    if (v > maxV) maxV = v;
  }
  let sumExp = 0;
  for (let c = 0; c < C; c++) {
    sumExp += Math.exp(logits[off + c] - maxV);
  }
  const lse = maxV + Math.log(sumExp);
  for (let c = 0; c < C; c++) {
    out[outOff + c] = logits[off + c] - lse;
  }
}

function parseNd(s) {
  const m = ND_RE.exec(s);
  if (!m) return null;
  const n = Number.parseInt(m[1], 10);
  const d = Number.parseInt(m[2], 10);
  if (d < 10 || d > 300 || n < 1 || n > d + 60) return null;
  return [n, d];
}

function plausibleCode(s) {
  return CODE_RE.test(s) && /\d/.test(s) && s.length >= 3;
}

function decodeStrip(logits, stripOff, T, C) {
  let confSum = 0;
  let charConfSum = 0;
  let charCount = 0;
  let prev = 0;
  let text = '';
  for (let t = 0; t < T; t++) {
    const rowOff = stripOff + t * C;
    let bestIdx = 0;
    let bestVal = logits[rowOff];
    for (let c = 1; c < C; c++) {
      const v = logits[rowOff + c];
      if (v > bestVal) {
        bestVal = v;
        bestIdx = c;
      }
    }
    let sumExp = 0;
    for (let c = 0; c < C; c++) {
      sumExp += Math.exp(logits[rowOff + c] - bestVal);
    }
    const pMax = 1.0 / sumExp;
    confSum += pMax;
    if (bestIdx !== 0 && bestIdx !== prev) {
      text += CHARSET[bestIdx - 1];
      charConfSum += pMax;
      charCount += 1;
    }
    prev = bestIdx;
  }
  return {
    text,
    conf: confSum / T,
    charConf: charCount > 0 ? charConfSum / charCount : 0.0,
  };
}

export function readLogits(logits, V, T = 96, C = NUM_CLASSES, denoms = DENOM_SET, minCharConf = FREE_READ_MIN_CHAR_CONF) {
  const votes = new Map();
  const stride = T * C;
  for (let j = 0; j < V; j++) {
    const { text, conf, charConf } = decodeStrip(logits, j * stride, T, C);
    if (charConf < minCharConf) continue;
    const nd = parseNd(text);
    const key = nd ? `nd:${nd[0]}/${nd[1]}` : (plausibleCode(text) ? `cd:${text}` : null);
    if (!key) continue;
    let entry = votes.get(key);
    if (!entry) {
      entry = { text, nd, conf, votes: 1 };
      votes.set(key, entry);
    } else {
      entry.votes += 1;
      if (conf > entry.conf) entry.conf = conf;
    }
  }
  if (votes.size === 0) return null;

  let best = null;
  let bestScore = -Infinity;
  let bestConf = -Infinity;
  for (const entry of votes.values()) {
    const isNd = entry.nd !== null;
    let score = entry.votes;
    if (isNd && denoms.has(entry.nd[1])) score += 6;
    if (isNd) score += 2;
    if (score > bestScore || (score === bestScore && entry.conf > bestConf)) {
      best = entry;
      bestScore = score;
      bestConf = entry.conf;
    }
  }

  return {
    text: best.text,
    n: best.nd ? best.nd[0] : null,
    d: best.nd ? best.nd[1] : null,
    code: best.nd ? null : best.text,
    conf: Math.round(best.conf * 1000) / 1000,
    votes: best.votes,
  };
}

// ---------------------------------------------------------------------------
// Strip extraction (matches ml/number_reader.py coordinates & padding)
// ---------------------------------------------------------------------------

function resolveSourceImage(input) {
  if (!input) throw new Error('Missing image/canvas input for readCardNumberAndFit');
  if (input._ocrCanvas) return input._ocrCanvas;
  if (input.ocrCanvas) return input.ocrCanvas;
  return input;
}

function getDimensions(src) {
  const w = src.videoWidth || src.naturalWidth || src.width || 0;
  const h = src.videoHeight || src.naturalHeight || src.height || 0;
  if (w <= 0 || h <= 0) throw new Error('Invalid source image dimensions');
  return { w, h };
}

function createWorkCanvas(w, h) {
  if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    return c;
  }
  if (typeof OffscreenCanvas !== 'undefined') {
    return new OffscreenCanvas(w, h);
  }
  throw new Error('No Canvas implementation available');
}

export function extractStrips(imageOrCanvas, grid = DEFAULT_GRID, settings = NUMBER_READER_SETTINGS) {
  const src = resolveSourceImage(imageOrCanvas);
  const { w: W, h: H } = getDimensions(src);
  const [stripH, stripW] = settings.strip || [STRIP_H, STRIP_W];
  const slots = settings.slots;
  const effGrid = GRIDS[grid] ? grid : DEFAULT_GRID;
  const gridSpec = GRIDS[effGrid];
  const [dys, dxs, scs] = gridSpec;
  const addCorner = GRIDS_WITH_CORNER_EXPANSION.has(effGrid);

  const numStrips = slots.length * dys.length * dxs.length * scs.length + (addCorner ? EXTRA_CORNER_STRIPS.length : 0);
  const planeSize = stripH * stripW;
  const out = new Float32Array(numStrips * planeSize);
  out.fill(0.5);

  const stripCanvas = createWorkCanvas(stripW, stripH);
  const ctx = stripCanvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  if ('imageSmoothingQuality' in ctx) {
    ctx.imageSmoothingQuality = 'high';
  }

  let idx = 0;
  const renderBox = (cx, cy, bw, bh) => {
    const x0 = Math.trunc(cx - bw / 2);
    const y0 = Math.trunc(cy - bh / 2);
    const x1 = Math.trunc(cx + bw / 2);
    const y1 = Math.trunc(cy + bh / 2);
    const cw = Math.max(1, x1 - x0);
    const ch = Math.max(1, y1 - y0);
    const dstW = Math.min(stripW, Math.max(16, Math.trunc(cw * stripH / ch)));

    // PIL crop pads out-of-bounds areas with black (0) without stretching.
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, dstW, stripH);

    const sx0 = Math.max(0, x0);
    const sy0 = Math.max(0, y0);
    const sx1 = Math.min(W, x1);
    const sy1 = Math.min(H, y1);
    if (sx1 > sx0 && sy1 > sy0) {
      const dx0 = ((sx0 - x0) * dstW) / cw;
      const dy0 = ((sy0 - y0) * stripH) / ch;
      const dw = ((sx1 - sx0) * dstW) / cw;
      const dh = ((sy1 - sy0) * stripH) / ch;
      ctx.drawImage(src, sx0, sy0, sx1 - sx0, sy1 - sy0, dx0, dy0, dw, dh);
    }

    const imgData = ctx.getImageData(0, 0, dstW, stripH).data;
    const base = idx * planeSize;
    for (let y = 0; y < stripH; y++) {
      const rowOut = base + y * stripW;
      const rowIn = y * dstW * 4;
      for (let x = 0; x < dstW; x++) {
        const p = rowIn + x * 4;
        // Match Pillow convert('L') ITU-R 601 luminance
        const luma = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
        out[rowOut + x] = luma / 255.0;
      }
    }
    idx++;
  };

  for (let si = 0; si < slots.length; si++) {
    const s = slots[si];
    for (let yi = 0; yi < dys.length; yi++) {
      const dy = dys[yi];
      for (let xi = 0; xi < dxs.length; xi++) {
        const dx = dxs[xi];
        for (let ki = 0; ki < scs.length; ki++) {
          const sc = scs[ki];
          const bw = s.w * W * 1.55 * sc;
          const bh = s.h * H * 2.1 * sc;
          const cx = (s.cx + dx) * W;
          const cy = (s.cy + dy) * H;
          renderBox(cx, cy, bw, bh);
        }
      }
    }
  }
  if (addCorner) {
    for (let ci = 0; ci < EXTRA_CORNER_STRIPS.length; ci++) {
      const [cxF, cyF, wF, hF, sc] = EXTRA_CORNER_STRIPS[ci];
      renderBox(cxF * W, cyF * H, wF * W * 1.55 * sc, hF * H * 2.1 * sc);
    }
  }

  return { data: out, numStrips, stripH, stripW };
}

export async function runStripBatch(stripsFloat32, numStrips, batchSize = 48) {
  if (!_session || !_ort) {
    throw new Error('Number reader not initialized; call initNumberReader() first');
  }
  const planeSize = STRIP_H * STRIP_W;
  let T = 96;
  let C = NUM_CLASSES;
  const chunks = [];

  for (let start = 0; start < numStrips; start += batchSize) {
    const count = Math.min(batchSize, numStrips - start);
    const sub = (start === 0 && count === numStrips)
      ? stripsFloat32
      : stripsFloat32.subarray(start * planeSize, (start + count) * planeSize);
    const tensor = new _ort.Tensor('float32', sub, [count, 1, STRIP_H, STRIP_W]);
    const outMap = await _session.run({ [_inputName]: tensor });
    const outTensor = outMap[_outputName];
    T = outTensor.dims[1];
    C = outTensor.dims[2];
    chunks.push(outTensor.data);
  }

  if (chunks.length === 1) {
    return { logits: chunks[0], numStrips, T, C };
  }
  const merged = new Float32Array(numStrips * T * C);
  let off = 0;
  for (const ch of chunks) {
    merged.set(ch, off);
    off += ch.length;
  }
  return { logits: merged, numStrips, T, C };
}

function fitFromLogits(logits, V, T, C, candidates) {
  if (!candidates || candidates.length === 0) return {};
  const stride = T * C;
  const logProbs = new Float32Array(V * stride);
  for (let j = 0; j < V; j++) {
    const sOff = j * stride;
    for (let t = 0; t < T; t++) {
      logSoftmaxRow(logits, sOff + t * C, logProbs, sOff + t * C, C);
    }
  }

  const out = {};
  const spellingCache = new Map();

  for (let i = 0; i < candidates.length; i++) {
    const item = candidates[i];
    let key;
    let spellings;
    if (typeof item === 'string') {
      key = item;
      spellings = candidateNumberStrings(item);
    } else if (item && typeof item === 'object') {
      key = String(item.id || item.card_id || item.cardId || '');
      if (!key) continue;
      const lid = item.localId ?? item.local_id ?? item.number ?? '';
      const tot = item.setTotal ?? item.set_total ?? item.setOfficial ?? item.set_official ?? null;
      const sid = item.setId ?? item.set_id ?? '';
      spellings = candidateNumberStrings(String(lid), tot, sid);
    } else {
      continue;
    }

    let best = null;
    for (let k = 0; k < spellings.length; k++) {
      const sp = spellings[k];
      let ll = spellingCache.get(sp);
      if (ll === undefined) {
        let bestV = -Infinity;
        for (let v = 0; v < V; v++) {
          const stripSlice = logProbs.subarray(v * stride, (v + 1) * stride);
          const sLl = ctcLogLikelihood(stripSlice, sp, T, C);
          if (sLl > bestV) bestV = sLl;
        }
        ll = bestV;
        spellingCache.set(sp, ll);
      }
      if (best === null || ll > best) best = ll;
    }
    if (best !== null && Number.isFinite(best)) {
      out[key] = Math.round(best * 1000) / 1000;
    }
  }
  return out;
}

export async function readCardNumberAndFit(imageOrCanvas, candidates = [], options = {}) {
  if (!_session) {
    return {
      ok: false,
      freeRead: null,
      fit: {},
      numStrips: 0,
      grid: options.grid || DEFAULT_GRID,
      elapsedMs: 0,
    };
  }
  const t0 = performance.now();
  const grid = options.grid || DEFAULT_GRID;
  const { data, numStrips } = extractStrips(imageOrCanvas, grid);
  const { logits, T, C } = await runStripBatch(data, numStrips, options.batchSize || 48);
  const freeRead = readLogits(logits, numStrips, T, C);
  const fit = fitFromLogits(logits, numStrips, T, C, candidates);
  const elapsedMs = Math.round((performance.now() - t0) * 100) / 100;
  return {
    ok: true,
    freeRead,
    fit,
    numStrips,
    grid,
    elapsedMs,
  };
}
