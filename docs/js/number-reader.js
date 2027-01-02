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
const CHARSET_LEN = CHARSET.length;
const NUM_CLASSES = CHARSET_LEN + 1; // 41 (0 = CTC blank)
const STRIP_H = NUMBER_READER_SETTINGS.strip[0];
const STRIP_W = NUMBER_READER_SETTINGS.strip[1];
const DENOM_SET = new Set(NUMBER_READER_SETTINGS.denominators);

// Precomputed ASCII char-code tables for zero-allocation CTC decode & label lookup
const CHARSET_CODES = new Uint16Array(CHARSET_LEN);
const CHAR_CODE_TO_IDX = new Int8Array(128);
CHAR_CODE_TO_IDX.fill(-1);
for (let i = 0; i < CHARSET_LEN; i++) {
  const code = CHARSET.charCodeAt(i);
  CHARSET_CODES[i] = code;
  if (code < 128) CHAR_CODE_TO_IDX[code] = i + 1;
}

// Precomputed ITU-R 601 luminance-to-[0,1] coefficients (bit-exact in Float32)
const LUMA_R = 0.299 / 255.0;
const LUMA_G = 0.587 / 255.0;
const LUMA_B = 0.114 / 255.0;

// Mirror of GRIDS in ml/number_reader.py: [dys, dxs, scales]
const GRIDS = Object.freeze({
  compact: [[-0.014, 0.0, 0.014], [0.0], [1.12]],                           // 18 strips (exact subset of balanced)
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
let _lastCompactStage = null;

// Serializes ORT-Web WASM session.run() calls so overlapping invocations never collide.
let _inferQueue = Promise.resolve();

// Shared working canvas reused across all base + 12 corner strips and scans (synchronous).
let _workCanvas = null;
let _workCtx = null;
let _workW = 0;
let _workH = 0;

// Free-list pool of grayscale strip-batch Float32Array tensors (released only after
// session.run() finishes consuming the input Tensor, so live tensors are never aliased).
const _stripTensorPool = [];
const STRIP_TENSOR_POOL_MAX = 3;

// Synchronous scratch buffers for greedy CTC decoding, log-softmax, and CTC forward DP.
// Never returned to callers and never held across an `await`.
const _decodeCharCodes = new Uint16Array(12); // max valid parseNd/plausibleCode length is 12
let _logProbsScratch = null;
const CTC_INIT_STATES = 64;
const CTC_NEG_INF = -1e30;
const CTC_VALID_THRESH = -1e29;
let _ctcExt = new Int32Array(CTC_INIT_STATES);
let _ctcCanSkip = new Uint8Array(CTC_INIT_STATES);
let _ctcPrev = new Float64Array(CTC_INIT_STATES);
let _ctcCur = new Float64Array(CTC_INIT_STATES);

function acquireStripTensorBuf(len) {
  for (let i = _stripTensorPool.length - 1; i >= 0; i--) {
    const buf = _stripTensorPool[i];
    if (buf.length === len && buf.buffer.byteLength > 0) {
      _stripTensorPool.splice(i, 1);
      return buf;
    }
  }
  return new Float32Array(len);
}

function releaseStripTensorBuf(buf) {
  if (!buf || !buf.buffer || buf.buffer.byteLength === 0) return;
  if (_stripTensorPool.length >= STRIP_TENSOR_POOL_MAX) {
    _stripTensorPool.shift();
  }
  _stripTensorPool.push(buf);
}

function getLogProbsScratch(needed) {
  if (!_logProbsScratch || _logProbsScratch.length < needed) {
    _logProbsScratch = new Float32Array(needed);
  }
  return _logProbsScratch;
}

function ensureCtcScratch(S) {
  if (_ctcExt.length < S) {
    _ctcExt = new Int32Array(S);
    _ctcCanSkip = new Uint8Array(S);
    _ctcPrev = new Float64Array(S);
    _ctcCur = new Float64Array(S);
  }
}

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

/**
 * Release the active CRNN ONNX session and pooled strip tensors to reclaim mobile RAM.
 * Safe to call repeatedly; `initNumberReader()` reloads cleanly from IndexedDB on demand.
 */
export async function disposeNumberReaderSession() {
  const sess = _session;
  _session = null;
  _initPromise = null;
  _modelUrlLoaded = null;
  _lastCompactStage = null;
  _stripTensorPool.length = 0;
  await _inferQueue.catch(() => {});
  if (sess && typeof sess.release === 'function') {
    try {
      await sess.release();
    } catch {
      // ignore already-released session errors
    }
  }
}

// ---------------------------------------------------------------------------
// Candidate number spellings & constrained CTC forward log-likelihood
// ---------------------------------------------------------------------------

function isCharsetOk(s) {
  if (!s) return false;
  for (let i = 0; i < s.length; i++) {
    const code = s.charCodeAt(i);
    if (code >= 128 || CHAR_CODE_TO_IDX[code] < 0) return false;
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
    if ((sid === 'ecard2' || sid === 'ecard3') && pfx === 'H') {
      push(`H${numRaw}/H32`);
      push(`H${numUnpad}/H32`);
      push(`H${numPad2}/H32`);
      push(`H${numUnpad}/32`);
      push(`H${numPad2}/32`);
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
 * Encodes `targetStr` into reusable `_ctcExt` / `_ctcCanSkip` scratch buffers.
 * Returns extended state count `S = 2 * L + 1`, or `0` if unsupported/impossible.
 */
function prepareCtcTarget(targetStr, T) {
  if (!targetStr) return 0;
  const L = targetStr.length;
  if (L === 0 || T < L) return 0;
  const S = (L << 1) + 1;
  ensureCtcScratch(S);

  let repeats = 0;
  let prevIdx = 0;
  _ctcExt[0] = 0;
  _ctcCanSkip[0] = 0;
  for (let i = 0; i < L; i++) {
    const code = targetStr.charCodeAt(i);
    const idx = code < 128 ? CHAR_CODE_TO_IDX[code] : -1;
    if (idx < 0) return 0;
    const s = (i << 1) + 1;
    _ctcExt[s] = idx;
    _ctcExt[s + 1] = 0;
    _ctcCanSkip[s + 1] = 0;
    if (i > 0) {
      if (idx === prevIdx) {
        repeats++;
        _ctcCanSkip[s] = 0;
      } else {
        _ctcCanSkip[s] = 1;
      }
    } else {
      _ctcCanSkip[s] = 0;
    }
    prevIdx = idx;
  }
  if (T < L + repeats) return 0;
  return S;
}

function ctcForwardFlat(logProbs, baseOff, T, C, S) {
  const ext = _ctcExt;
  const canSkip = _ctcCanSkip;
  let prev = _ctcPrev;
  let cur = _ctcCur;

  prev[0] = logProbs[baseOff];
  prev[1] = logProbs[baseOff + ext[1]];
  for (let s = 2; s < S; s++) {
    prev[s] = CTC_NEG_INF;
  }

  let rowOff = baseOff;
  for (let t = 1; t < T; t++) {
    rowOff += C;
    const p0 = prev[0];
    cur[0] = p0 > CTC_VALID_THRESH ? p0 + logProbs[rowOff] : CTC_NEG_INF;

    let maxS = (t << 1) + 2;
    if (maxS > S) maxS = S;

    for (let s = 1; s < maxS; s++) {
      const a = prev[s];
      const b = prev[s - 1];
      let m = a > b ? a : b;
      const skip = canSkip[s] === 1;
      const c = skip ? prev[s - 2] : CTC_NEG_INF;
      if (c > m) m = c;
      if (m <= CTC_VALID_THRESH) {
        cur[s] = CTC_NEG_INF;
        continue;
      }

      let acc = a === m ? 1.0 : (a > CTC_VALID_THRESH ? Math.exp(a - m) : 0.0);
      acc += b === m ? 1.0 : (b > CTC_VALID_THRESH ? Math.exp(b - m) : 0.0);
      if (skip && c > CTC_VALID_THRESH) {
        acc += c === m ? 1.0 : Math.exp(c - m);
      }
      cur[s] = m + Math.log(acc) + logProbs[rowOff + ext[s]];
    }
    for (let s = maxS; s < S; s++) {
      cur[s] = CTC_NEG_INF;
    }

    const tmp = prev;
    prev = cur;
    cur = tmp;
  }

  return logAddExp(prev[S - 1], prev[S - 2]);
}

function ctcForwardNested(logProbs, T, S) {
  const ext = _ctcExt;
  const canSkip = _ctcCanSkip;
  let prev = _ctcPrev;
  let cur = _ctcCur;

  const row0 = logProbs[0];
  prev[0] = row0[0];
  prev[1] = row0[ext[1]];
  for (let s = 2; s < S; s++) {
    prev[s] = CTC_NEG_INF;
  }

  for (let t = 1; t < T; t++) {
    const row = logProbs[t];
    const p0 = prev[0];
    cur[0] = p0 > CTC_VALID_THRESH ? p0 + row[0] : CTC_NEG_INF;

    let maxS = (t << 1) + 2;
    if (maxS > S) maxS = S;

    for (let s = 1; s < maxS; s++) {
      const a = prev[s];
      const b = prev[s - 1];
      let m = a > b ? a : b;
      const skip = canSkip[s] === 1;
      const c = skip ? prev[s - 2] : CTC_NEG_INF;
      if (c > m) m = c;
      if (m <= CTC_VALID_THRESH) {
        cur[s] = CTC_NEG_INF;
        continue;
      }

      let acc = a === m ? 1.0 : (a > CTC_VALID_THRESH ? Math.exp(a - m) : 0.0);
      acc += b === m ? 1.0 : (b > CTC_VALID_THRESH ? Math.exp(b - m) : 0.0);
      if (skip && c > CTC_VALID_THRESH) {
        acc += c === m ? 1.0 : Math.exp(c - m);
      }
      cur[s] = m + Math.log(acc) + row[ext[s]];
    }
    for (let s = maxS; s < S; s++) {
      cur[s] = CTC_NEG_INF;
    }

    const tmp = prev;
    prev = cur;
    cur = tmp;
  }

  return logAddExp(prev[S - 1], prev[S - 2]);
}

/**
 * Exact constrained CTC forward log-likelihood for `targetStr`.
 *
 * Accepts either:
 *   - flat `Float32Array`/`Float64Array` of length `T * C` (row-major `[t][c]`), OR
 *   - array of timestep rows (`number[][]` / `Float32Array[]`).
 */
export function ctcLogLikelihood(logProbs, targetStr, timeSteps = 96, numClasses = NUM_CLASSES) {
  if (!targetStr || !logProbs || logProbs.length === 0) return -Infinity;
  const isNested = Array.isArray(logProbs) && (ArrayBuffer.isView(logProbs[0]) || Array.isArray(logProbs[0]));
  const T = isNested ? logProbs.length : timeSteps;
  const C = isNested ? logProbs[0].length : numClasses;
  if (T <= 0 || C <= 0) return -Infinity;

  const S = prepareCtcTarget(targetStr, T);
  if (S === 0) return -Infinity;

  return isNested
    ? ctcForwardNested(logProbs, T, S)
    : ctcForwardFlat(logProbs, 0, T, C, S);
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

function decodeCharCodesToString(codes, len) {
  switch (len) {
    case 3: return String.fromCharCode(codes[0], codes[1], codes[2]);
    case 4: return String.fromCharCode(codes[0], codes[1], codes[2], codes[3]);
    case 5: return String.fromCharCode(codes[0], codes[1], codes[2], codes[3], codes[4]);
    case 6: return String.fromCharCode(codes[0], codes[1], codes[2], codes[3], codes[4], codes[5]);
    case 7: return String.fromCharCode(codes[0], codes[1], codes[2], codes[3], codes[4], codes[5], codes[6]);
    case 8: return String.fromCharCode(codes[0], codes[1], codes[2], codes[3], codes[4], codes[5], codes[6], codes[7]);
    case 9: return String.fromCharCode(codes[0], codes[1], codes[2], codes[3], codes[4], codes[5], codes[6], codes[7], codes[8]);
    case 10: return String.fromCharCode(codes[0], codes[1], codes[2], codes[3], codes[4], codes[5], codes[6], codes[7], codes[8], codes[9]);
    case 11: return String.fromCharCode(codes[0], codes[1], codes[2], codes[3], codes[4], codes[5], codes[6], codes[7], codes[8], codes[9], codes[10]);
    case 12: return String.fromCharCode(codes[0], codes[1], codes[2], codes[3], codes[4], codes[5], codes[6], codes[7], codes[8], codes[9], codes[10], codes[11]);
    default: return String.fromCharCode.apply(null, codes.subarray(0, len));
  }
}

/**
 * Single-pass CTC greedy decode over `V` strips without per-timestep string
 * concatenation or array churn. When `logProbsOut` is supplied, computes
 * row-wise log-softmax in the same pass (halving `Math.exp` evaluations in
 * `readCardNumberAndFit`).
 */
function decodeLogitsPass(logits, V, T, C, denoms, minCharConf, logProbsOut) {
  if (V <= 0 || T <= 0 || C <= 0) return null;
  const votes = new Map();
  const stride = T * C;
  const charCodes = _decodeCharCodes;
  const writeLogProbs = logProbsOut !== null;

  for (let j = 0; j < V; j++) {
    const stripOff = j * stride;
    let confSum = 0;
    let charConfSum = 0;
    let charCount = 0;
    let prev = 0;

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

      // exp(bestVal - bestVal) === 1.0; diffs <= -42 are < 6e-19 (below Float64 ULP of 1.0)
      let sumExp = 1.0;
      for (let c = 0; c < bestIdx; c++) {
        const d = logits[rowOff + c] - bestVal;
        if (d > -42) sumExp += Math.exp(d);
      }
      for (let c = bestIdx + 1; c < C; c++) {
        const d = logits[rowOff + c] - bestVal;
        if (d > -42) sumExp += Math.exp(d);
      }

      if (writeLogProbs) {
        const lse = bestVal + Math.log(sumExp);
        for (let c = 0; c < C; c++) {
          logProbsOut[rowOff + c] = logits[rowOff + c] - lse;
        }
      }

      const pMax = 1.0 / sumExp;
      confSum += pMax;
      if (bestIdx !== 0 && bestIdx !== prev && bestIdx <= CHARSET_LEN) {
        if (charCount < 12) {
          charCodes[charCount] = CHARSET_CODES[bestIdx - 1];
        }
        charConfSum += pMax;
        charCount += 1;
        if (!writeLogProbs && charCount > 12) break;
      }
      prev = bestIdx;
    }

    // Valid collector numbers (parseNd or plausibleCode) are always 3..12 chars;
    // skip string materialization entirely for rejected or noisy strips.
    if (charCount < 3 || charCount > 12) continue;
    const charConf = charConfSum / charCount;
    if (charConf < minCharConf) continue;

    const text = decodeCharCodesToString(charCodes, charCount);
    const nd = parseNd(text);
    const key = nd ? `nd:${nd[0]}/${nd[1]}` : (plausibleCode(text) ? `cd:${text}` : null);
    if (!key) continue;

    const conf = confSum / T;
    let entry = votes.get(key);
    if (!entry) {
      votes.set(key, { text, nd, conf, votes: 1 });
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

export function readLogits(logits, V, T = 96, C = NUM_CLASSES, denoms = DENOM_SET, minCharConf = FREE_READ_MIN_CHAR_CONF) {
  return decodeLogitsPass(logits, V, T, C, denoms, minCharConf, null);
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

function getWorkContext(w, h) {
  if (!_workCanvas || !_workCtx) {
    const canvas = createWorkCanvas(w, h);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Failed to acquire 2D context for number reader work canvas');
    _workCanvas = canvas;
    _workCtx = ctx;
    _workW = w;
    _workH = h;
  } else if (_workW !== w || _workH !== h) {
    _workCanvas.width = w;
    _workCanvas.height = h;
    _workW = w;
    _workH = h;
  }
  _workCtx.imageSmoothingEnabled = true;
  if ('imageSmoothingQuality' in _workCtx) {
    _workCtx.imageSmoothingQuality = 'high';
  }
  _workCtx.fillStyle = '#000000';
  return _workCtx;
}

function countGridStrips(effGrid, settings) {
  const slots = settings.slots;
  const [dys, dxs, scs] = GRIDS[effGrid];
  const addCorner = GRIDS_WITH_CORNER_EXPANSION.has(effGrid);
  return slots.length * dys.length * dxs.length * scs.length + (addCorner ? EXTRA_CORNER_STRIPS.length : 0);
}

function makeStripRenderer(src, W, H, stripH, stripW, out) {
  const ctx = getWorkContext(stripW, stripH);
  const planeSize = stripH * stripW;
  let idx = 0;

  return (cx, cy, bw, bh) => {
    const x0 = Math.trunc(cx - bw / 2);
    const y0 = Math.trunc(cy - bh / 2);
    const x1 = Math.trunc(cx + bw / 2);
    const y1 = Math.trunc(cy + bh / 2);
    const cw = Math.max(1, x1 - x0);
    const ch = Math.max(1, y1 - y0);
    const dstW = Math.min(stripW, Math.max(16, Math.trunc(cw * stripH / ch)));

    const sx0 = Math.max(0, x0);
    const sy0 = Math.max(0, y0);
    const sx1 = Math.min(W, x1);
    const sy1 = Math.min(H, y1);
    let rowOut = idx * planeSize;

    if (sx1 <= sx0 || sy1 <= sy0) {
      // Out-of-bounds strip: black (0.0) inside [0..dstW), 0.5 pad in [dstW..stripW)
      for (let y = 0; y < stripH; y++) {
        for (let x = 0; x < dstW; x++) out[rowOut + x] = 0.0;
        for (let x = dstW; x < stripW; x++) out[rowOut + x] = 0.5;
        rowOut += stripW;
      }
      idx++;
      return;
    }

    // PIL crop pads out-of-bounds areas with black (0) without stretching.
    ctx.fillRect(0, 0, dstW, stripH);

    const dx0 = ((sx0 - x0) * dstW) / cw;
    const dy0 = ((sy0 - y0) * stripH) / ch;
    const dw = ((sx1 - sx0) * dstW) / cw;
    const dh = ((sy1 - sy0) * stripH) / ch;
    ctx.drawImage(src, sx0, sy0, sx1 - sx0, sy1 - sy0, dx0, dy0, dw, dh);

    const imgData = ctx.getImageData(0, 0, dstW, stripH).data;
    let p = 0;
    for (let y = 0; y < stripH; y++) {
      for (let x = 0; x < dstW; x++) {
        // Match Pillow convert('L') ITU-R 601 luminance
        out[rowOut + x] = LUMA_R * imgData[p] + LUMA_G * imgData[p + 1] + LUMA_B * imgData[p + 2];
        p += 4;
      }
      for (let x = dstW; x < stripW; x++) {
        out[rowOut + x] = 0.5;
      }
      rowOut += stripW;
    }
    idx++;
  };
}

function extractStripsInto(imageOrCanvas, grid, settings, outBuffer) {
  const src = resolveSourceImage(imageOrCanvas);
  const { w: W, h: H } = getDimensions(src);
  const [stripH, stripW] = settings.strip || [STRIP_H, STRIP_W];
  const slots = settings.slots;
  const effGrid = GRIDS[grid] ? grid : DEFAULT_GRID;
  const [dys, dxs, scs] = GRIDS[effGrid];
  const addCorner = GRIDS_WITH_CORNER_EXPANSION.has(effGrid);

  const numStrips = slots.length * dys.length * dxs.length * scs.length + (addCorner ? EXTRA_CORNER_STRIPS.length : 0);
  const planeSize = stripH * stripW;
  const needed = numStrips * planeSize;
  const out = (outBuffer instanceof Float32Array && outBuffer.length === needed)
    ? outBuffer
    : new Float32Array(needed);

  const renderBox = makeStripRenderer(src, W, H, stripH, stripW, out);

  for (let si = 0; si < slots.length; si++) {
    const s = slots[si];
    const baseW = s.w * W * 1.55;
    const baseH = s.h * H * 2.1;
    for (let yi = 0; yi < dys.length; yi++) {
      const cy = (s.cy + dys[yi]) * H;
      for (let xi = 0; xi < dxs.length; xi++) {
        const cx = (s.cx + dxs[xi]) * W;
        for (let ki = 0; ki < scs.length; ki++) {
          const sc = scs[ki];
          renderBox(cx, cy, baseW * sc, baseH * sc);
        }
      }
    }
  }
  if (addCorner) {
    for (let ci = 0; ci < EXTRA_CORNER_STRIPS.length; ci++) {
      const ec = EXTRA_CORNER_STRIPS[ci];
      const sc = ec[4];
      renderBox(ec[0] * W, ec[1] * H, ec[2] * W * 1.55 * sc, ec[3] * H * 2.1 * sc);
    }
  }

  return { data: out, numStrips, stripH, stripW };
}

export function extractBalancedRemainderInto(imageOrCanvas, settings = NUMBER_READER_SETTINGS, outBuffer = null) {
  const src = resolveSourceImage(imageOrCanvas);
  const { w: W, h: H } = getDimensions(src);
  const [stripH, stripW] = settings.strip || [STRIP_H, STRIP_W];
  const slots = settings.slots;
  const dys = [-0.014, 0.0, 0.014];
  const remScale = 0.92;

  const numStrips = slots.length * dys.length + EXTRA_CORNER_STRIPS.length;
  const planeSize = stripH * stripW;
  const needed = numStrips * planeSize;
  const out = (outBuffer instanceof Float32Array && outBuffer.length === needed)
    ? outBuffer
    : new Float32Array(needed);

  const renderBox = makeStripRenderer(src, W, H, stripH, stripW, out);

  for (let si = 0; si < slots.length; si++) {
    const s = slots[si];
    const baseW = s.w * W * 1.55;
    const baseH = s.h * H * 2.1;
    const cx = s.cx * W;
    for (let yi = 0; yi < dys.length; yi++) {
      const cy = (s.cy + dys[yi]) * H;
      renderBox(cx, cy, baseW * remScale, baseH * remScale);
    }
  }
  for (let ci = 0; ci < EXTRA_CORNER_STRIPS.length; ci++) {
    const ec = EXTRA_CORNER_STRIPS[ci];
    const sc = ec[4];
    renderBox(ec[0] * W, ec[1] * H, ec[2] * W * 1.55 * sc, ec[3] * H * 2.1 * sc);
  }

  return { data: out, numStrips, stripH, stripW };
}

export function extractStrips(imageOrCanvas, grid = DEFAULT_GRID, settings = NUMBER_READER_SETTINGS) {
  return extractStripsInto(imageOrCanvas, grid, settings, null);
}

export async function runStripBatch(stripsFloat32, numStrips, batchSize = 48) {
  if (!_session || !_ort) {
    throw new Error('Number reader not initialized; call initNumberReader() first');
  }
  // Serialize ORT-Web WASM session.run() calls so overlapping invocations never
  // collide on the single-threaded session or race on pooled input tensors.
  const runOp = async () => {
    if (!_session || !_ort) {
      throw new Error('Number reader not initialized; call initNumberReader() first');
    }
    const planeSize = STRIP_H * STRIP_W;
    const effBatch = Math.max(1, Math.trunc(batchSize) || 48);
    let T = 96;
    let C = NUM_CLASSES;
    const chunks = [];

    for (let start = 0; start < numStrips; start += effBatch) {
      const count = Math.min(effBatch, numStrips - start);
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
  };

  const chained = _inferQueue.then(runOp, runOp);
  _inferQueue = chained.catch(() => {});
  return chained;
}

function fitFromLogProbs(logProbs, V, T, C, candidates) {
  if (!candidates || candidates.length === 0) return {};
  const stride = T * C;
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
        const S = prepareCtcTarget(sp, T);
        let bestV = -Infinity;
        if (S > 0) {
          for (let v = 0; v < V; v++) {
            const sLl = ctcForwardFlat(logProbs, v * stride, T, C, S);
            if (sLl > bestV) bestV = sLl;
          }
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
      reusedCompactStrips: 0,
      grid: options.grid || DEFAULT_GRID,
      elapsedMs: 0,
    };
  }
  const t0 = performance.now();
  const grid = options.grid || DEFAULT_GRID;
  const effGrid = GRIDS[grid] ? grid : DEFAULT_GRID;
  const [stripH, stripW] = NUMBER_READER_SETTINGS.strip || [STRIP_H, STRIP_W];
  const src = resolveSourceImage(imageOrCanvas);

  const stage1 = (
    effGrid === 'balanced' &&
    _lastCompactStage &&
    _lastCompactStage.src === src &&
    _lastCompactStage.numStrips === 18
  )
    ? _lastCompactStage
    : null;
  _lastCompactStage = null;

  let logits;
  let numStrips;
  let T;
  let C;
  let reusedCompactStrips = 0;
  if (stage1) {
    const remExpected = NUMBER_READER_SETTINGS.slots.length * 3 + EXTRA_CORNER_STRIPS.length;
    const stripBuf = acquireStripTensorBuf(remExpected * stripH * stripW);
    try {
      const extracted = extractBalancedRemainderInto(imageOrCanvas, NUMBER_READER_SETTINGS, stripBuf);
      const batchRes = await runStripBatch(extracted.data, extracted.numStrips, options.batchSize || 48);
      T = batchRes.T;
      C = batchRes.C;
      const s1Len = stage1.numStrips * T * C;
      const s2Len = batchRes.numStrips * T * C;
      const merged = new Float32Array(s1Len + s2Len);
      merged.set(stage1.logits, 0);
      merged.set(batchRes.logits, s1Len);
      logits = merged;
      numStrips = stage1.numStrips + batchRes.numStrips;
      reusedCompactStrips = stage1.numStrips;
    } finally {
      releaseStripTensorBuf(stripBuf);
    }
  } else {
    const expectedStrips = countGridStrips(effGrid, NUMBER_READER_SETTINGS);
    const stripBuf = acquireStripTensorBuf(expectedStrips * stripH * stripW);
    try {
      const extracted = extractStripsInto(imageOrCanvas, effGrid, NUMBER_READER_SETTINGS, stripBuf);
      numStrips = extracted.numStrips;
      const batchRes = await runStripBatch(extracted.data, numStrips, options.batchSize || 48);
      logits = batchRes.logits;
      T = batchRes.T;
      C = batchRes.C;
    } finally {
      releaseStripTensorBuf(stripBuf);
    }
    if (effGrid === 'compact' && numStrips === 18) {
      _lastCompactStage = {
        src,
        logits: new Float32Array(logits),
        numStrips,
        T,
        C,
      };
    }
  }

  const hasCandidates = Boolean(candidates && candidates.length > 0);
  let freeRead;
  let fit;
  if (hasCandidates) {
    const logProbs = getLogProbsScratch(numStrips * T * C);
    freeRead = decodeLogitsPass(logits, numStrips, T, C, DENOM_SET, FREE_READ_MIN_CHAR_CONF, logProbs);
    fit = fitFromLogProbs(logProbs, numStrips, T, C, candidates);
  } else {
    freeRead = decodeLogitsPass(logits, numStrips, T, C, DENOM_SET, FREE_READ_MIN_CHAR_CONF, null);
    fit = {};
  }

  const elapsedMs = Math.round((performance.now() - t0) * 100) / 100;
  return {
    ok: true,
    freeRead,
    fit,
    numStrips,
    reusedCompactStrips,
    grid,
    elapsedMs,
  };
}
