/**
 * Browser-side DINOv3 ViT-S/16+ (Q4 ONNX) direct loader & embedder
 * (pure zero-build ES6 module, direct `onnxruntime-web@1.20.1` WASM runtime).
 *
 * Completely eliminates `@huggingface/transformers` by loading
 * `onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX`
 * (`onnx/model_q4.onnx` + `onnx/model_q4.onnx_data`, 19.34 MB total) directly
 * through `onnxruntime-web@1.20.1` — sharing the exact CDN runtime & WASM
 * configuration with `docs/js/number-reader.js`.
 *
 * Key guarantees:
 *   - Cache API persistence (`pokevault-models-v1`) for both `.onnx` and
 *     `.onnx_data` with length verification, streaming byte progress, retry
 *     with exponential backoff, and automatic corrupt-cache recovery.
 *   - Bit-exact JS mirror of Pillow `PIL.Image.Resampling.BILINEAR`
 *     (`Resample.c`: center-aligned anti-aliased separable 22-bit fixed-point
 *     resampling with exact Pillow horizontal/vertical pass selection) — zero
 *     `ctx.drawImage` browser-filtering drift.
 *   - Single forward pass extracts unit-normalized `cls` (token 0),
 *     `patchMean` (mean of patch tokens `5..200`, skipping 1 CLS + 4 register
 *     tokens), and `blurProto = L2Norm(cls + 0.60 * patchMean)`.
 *
 * Exports:
 *   DINOV3_MODEL_CONFIG
 *   loadDinov3Session
 *   preprocessBilinearToTensor
 *   embedCardCrop
 *   isDinov3Ready
 *   disposeDinov3Session
 */

const DEFAULT_CACHE_NAME = 'pokevault-models-v1';
const ORT_CDN_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs';
const ORT_WASM_PATHS = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';

const MAX_FETCH_ATTEMPTS = 3;
const RETRY_BASE_DELAY_MS = 450;

// Pillow Resample.c 8bpc fixed-point constants (PRECISION_BITS = 32 - 8 - 2 = 22)
const PILLOW_PRECISION_BITS = 22;
const PILLOW_PRECISION_SCALE = 1 << PILLOW_PRECISION_BITS; // 4194304
const PILLOW_ROUND_BIAS = 1 << (PILLOW_PRECISION_BITS - 1); // 2097152
const COEFF_CACHE_MAX_ENTRIES = 16;

export const DINOV3_MODEL_CONFIG = Object.freeze({
  modelId: 'onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX',
  baseUrl: 'https://huggingface.co/onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX/resolve/main',
  onnxFile: 'onnx/model_q4.onnx',
  externalDataFile: 'onnx/model_q4.onnx_data',
  externalDataName: 'model_q4.onnx_data',
  inputSize: 224,
  dim: 384,
  patchTokenStart: 5, // Token 0 = [CLS], tokens 1..4 = 4 register tokens, tokens 5..200 = 196 patches
  patchMeanAlpha: 0.60,
  imagenetMean: Object.freeze([0.485, 0.456, 0.406]),
  imagenetStd: Object.freeze([0.229, 0.224, 0.225]),
  ortCdnUrl: ORT_CDN_URL,
  ortWasmPaths: ORT_WASM_PATHS,
  cacheName: DEFAULT_CACHE_NAME,
  expectedOnnxBytes: 162791,
  expectedExternalDataBytes: 19181568,
});

// ---------------------------------------------------------------------------
// Module singleton state
// ---------------------------------------------------------------------------

let _ort = null;
let _ortPromise = null;
let _session = null;
let _inputName = 'pixel_values';
let _outputName = 'last_hidden_state';
let _activeConfig = null;
let _activeKey = null;
let _activeTotalBytes = 0;
let _loadPromise = null;
let _loadKey = null;
let _sessionGen = 0;
let _inferQueue = Promise.resolve();
const _progressListeners = new Set();

// Small LRU cache of Pillow 1D bilinear coefficient tables keyed by `${inSize}->${outSize}`
const _coeffCache = new Map();
// Cached 256-entry ImageNet normalization LUTs for default mean/std
let _defaultNormLut = null;
// Reusable scratch buffers for zero-GC synchronous bilinear preprocessing
let _resampleBufA = null;
let _resampleBufB = null;
let _extractCanvas = null;
let _extractCtx = null;
let _patchAccBuf = null;
// Free-list pool of CHW Float32Array input tensors (released after session.run() finishes)
const _tensorPool = [];
const TENSOR_POOL_MAX = 4;

function getResampleBufA(needed) {
  if (!_resampleBufA || _resampleBufA.length < needed) {
    _resampleBufA = new Uint8Array(needed);
  }
  return _resampleBufA;
}

function getResampleBufB(needed) {
  if (!_resampleBufB || _resampleBufB.length < needed) {
    _resampleBufB = new Uint8Array(needed);
  }
  return _resampleBufB;
}

function acquireTensorBuf(len) {
  for (let i = _tensorPool.length - 1; i >= 0; i--) {
    if (_tensorPool[i].length === len) {
      const buf = _tensorPool[i];
      _tensorPool.splice(i, 1);
      return buf;
    }
  }
  return new Float32Array(len);
}

function releaseTensorBuf(buf) {
  if (!buf || !buf.buffer || buf.buffer.byteLength === 0) return;
  if (_tensorPool.length < TENSOR_POOL_MAX) {
    _tensorPool.push(buf);
  }
}

// ---------------------------------------------------------------------------
// Helpers: URL resolution, sleep, progress dispatch
// ---------------------------------------------------------------------------

function resolveModelFileUrl(baseUrl, relPath) {
  if (/^https?:\/\//i.test(relPath) || relPath.startsWith('/')) {
    return relPath;
  }
  const cleanBase = String(baseUrl || '').replace(/\/+$/, '');
  const cleanRel = String(relPath || '').replace(/^\/+/, '');
  return `${cleanBase}/${cleanRel}`;
}

function mergeModelConfig(overrides) {
  if (!overrides) return DINOV3_MODEL_CONFIG;
  return {
    ...DINOV3_MODEL_CONFIG,
    ...overrides,
    imagenetMean: overrides.imagenetMean || DINOV3_MODEL_CONFIG.imagenetMean,
    imagenetStd: overrides.imagenetStd || DINOV3_MODEL_CONFIG.imagenetStd,
  };
}

function sleepMs(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function emitProgress(event) {
  for (const listener of _progressListeners) {
    try {
      listener(event);
    } catch {
      // Never let a user progress callback abort model loading.
    }
  }
}

function makeProgressPayload(stage, loadedBytes, totalBytes) {
  const safeLoaded = Math.max(0, Math.floor(loadedBytes || 0));
  const safeTotal = Math.max(0, Math.floor(totalBytes || 0));
  let pct = 0;
  if (safeTotal > 0) {
    pct = Math.max(0, Math.min(100, (safeLoaded / safeTotal) * 100));
  } else if (stage === 'ready') {
    pct = 100;
  }
  return {
    stage,
    loadedBytes: safeLoaded,
    totalBytes: safeTotal,
    pct: Math.round(pct * 10) / 10,
  };
}

// ---------------------------------------------------------------------------
// Shared onnxruntime-web@1.20.1 loader (coexists cleanly with number-reader.js)
// ---------------------------------------------------------------------------

async function loadOrtRuntime(ortCdnUrl = ORT_CDN_URL, ortWasmPaths = ORT_WASM_PATHS) {
  if (_ort) return _ort;
  if (_ortPromise) return _ortPromise;

  _ortPromise = (async () => {
    try {
      let ortMod = globalThis.ort || null;
      if (!ortMod) {
        const imported = await import(/* @vite-ignore */ ortCdnUrl);
        ortMod = imported?.InferenceSession
          ? imported
          : (imported?.default || globalThis.ort || imported);
      }
      if (!ortMod || typeof ortMod.InferenceSession?.create !== 'function') {
        throw new Error('Failed to load onnxruntime-web InferenceSession');
      }

      if (ortMod.env?.wasm) {
        // GitHub Pages lacks COOP/COEP headers (SharedArrayBuffer unavailable).
        if (!globalThis.crossOriginIsolated) {
          ortMod.env.wasm.numThreads = 1;
        }
        ortMod.env.wasm.proxy = false;
        if (ortWasmPaths && !ortMod.env.wasm.wasmPaths) {
          ortMod.env.wasm.wasmPaths = ortWasmPaths;
        }
      }

      // Publish on globalThis.ort so sibling modules (e.g. number-reader.js)
      // reuse the exact same configured ORT-Web runtime instance.
      if (!globalThis.ort) {
        try {
          globalThis.ort = ortMod;
        } catch {
          // Ignore non-writable global environments.
        }
      }

      _ort = ortMod;
      return _ort;
    } catch (err) {
      _ortPromise = null;
      throw err;
    }
  })();

  return _ortPromise;
}

// ---------------------------------------------------------------------------
// Cache API helpers & streaming fetch with retry/backoff
// ---------------------------------------------------------------------------

async function openModelCache(cacheName) {
  try {
    if (typeof caches === 'undefined' || typeof caches.open !== 'function') {
      return null;
    }
    return await caches.open(cacheName);
  } catch {
    // Private browsing or non-secure origin where CacheStorage throws SecurityError.
    return null;
  }
}

async function readCachedBytes(cache, url, minValidBytes = 1) {
  if (!cache) return null;
  try {
    const resp = await cache.match(url);
    if (!resp) return null;
    if (!resp.ok) {
      await cache.delete(url).catch(() => {});
      return null;
    }
    const expectedLenHeader = resp.headers.get('Content-Length');
    const expectedLen = expectedLenHeader ? Number.parseInt(expectedLenHeader, 10) : NaN;
    const buf = await resp.arrayBuffer();
    const bytes = new Uint8Array(buf);
    if (bytes.byteLength < minValidBytes) {
      await cache.delete(url).catch(() => {});
      return null;
    }
    if (Number.isFinite(expectedLen) && expectedLen > 0 && bytes.byteLength !== expectedLen) {
      await cache.delete(url).catch(() => {});
      return null;
    }
    return bytes;
  } catch {
    await cache.delete(url).catch(() => {});
    return null;
  }
}

async function writeCachedBytes(cache, url, bytes) {
  if (!cache || !bytes || bytes.byteLength === 0) return;
  try {
    const resp = new Response(bytes, {
      status: 200,
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(bytes.byteLength),
      },
    });
    await cache.put(url, resp);
  } catch {
    // Ignore CacheStorage quota or opaque storage errors; model still runs from RAM.
  }
}

function isRetryableStatus(status) {
  return status === 408 || status === 429 || (status >= 500 && status <= 599);
}

function isLikelyNetworkOrWasmFetchError(err) {
  if (typeof navigator !== 'undefined' && navigator.onLine === false) {
    return true;
  }
  const msg = String(err?.message || err || '').toLowerCase();
  const name = String(err?.name || '').toLowerCase();
  if (name === 'typeerror' && (msg.includes('fetch') || msg.includes('network') || msg.includes('load failed'))) {
    return true;
  }
  if (
    msg.includes('failed to fetch') ||
    msg.includes('networkerror') ||
    msg.includes('network error') ||
    msg.includes('load failed') ||
    msg.includes('err_internet_disconnected') ||
    msg.includes('err_network') ||
    msg.includes('err_name_not_resolved') ||
    msg.includes('err_connection') ||
    msg.includes('offline') ||
    msg.includes('dynamically imported module') ||
    msg.includes('importing a module script failed') ||
    msg.includes('ort-wasm')
  ) {
    return true;
  }
  if (
    msg.includes('wasm') &&
    (
      msg.includes('fetch') ||
      msg.includes('http') ||
      msg.includes('network') ||
      msg.includes('download') ||
      msg.includes('magic word') ||
      msg.includes('webassembly.instantiate') ||
      msg.includes('webassembly.compile')
    )
  ) {
    return true;
  }
  if (msg.includes('no available backend found') && !msg.includes('protobuf') && !msg.includes('model')) {
    return true;
  }
  return false;
}

async function streamFetchBytesWithRetry(url, onChunk, maxAttempts = MAX_FETCH_ATTEMPTS) {
  let lastErr = null;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const resp = await fetch(url, { mode: 'cors', credentials: 'omit' });
      if (!resp.ok) {
        const retryable = isRetryableStatus(resp.status);
        const err = new Error(`HTTP ${resp.status} fetching ${url}`);
        err.status = resp.status;
        err.retryable = retryable;
        if (attempt < maxAttempts && retryable) {
          lastErr = err;
          await sleepMs(RETRY_BASE_DELAY_MS * (2 ** (attempt - 1)));
          continue;
        }
        throw err;
      }

      const contentLenHeader = resp.headers.get('Content-Length');
      const contentLen = contentLenHeader ? Number.parseInt(contentLenHeader, 10) : 0;
      const knownLen = Number.isFinite(contentLen) && contentLen > 0 ? contentLen : 0;

      if (!resp.body || typeof resp.body.getReader !== 'function') {
        const buf = await resp.arrayBuffer();
        const bytes = new Uint8Array(buf);
        if (knownLen > 0 && bytes.byteLength !== knownLen) {
          throw new Error(`Truncated download for ${url}: got ${bytes.byteLength}, expected ${knownLen}`);
        }
        if (onChunk) onChunk(bytes.byteLength, knownLen || bytes.byteLength);
        return bytes;
      }

      const reader = resp.body.getReader();
      let received = 0;
      let resultBytes;

      if (knownLen > 0) {
        resultBytes = new Uint8Array(knownLen);
        let overflowChunks = null;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!value || value.byteLength === 0) continue;
          if (overflowChunks) {
            overflowChunks.push(value);
          } else if (received + value.byteLength <= knownLen) {
            resultBytes.set(value, received);
          } else {
            overflowChunks = [resultBytes.subarray(0, received), value];
          }
          received += value.byteLength;
          if (onChunk) onChunk(received, Math.max(knownLen, received));
        }
        if (overflowChunks) {
          const merged = new Uint8Array(received);
          let off = 0;
          for (const ch of overflowChunks) {
            merged.set(ch, off);
            off += ch.byteLength;
          }
          resultBytes = merged;
        } else if (received !== knownLen) {
          throw new Error(`Truncated stream for ${url}: got ${received}, expected ${knownLen}`);
        }
      } else {
        const chunks = [];
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!value || value.byteLength === 0) continue;
          chunks.push(value);
          received += value.byteLength;
          if (onChunk) onChunk(received, 0);
        }
        resultBytes = new Uint8Array(received);
        let off = 0;
        for (const ch of chunks) {
          resultBytes.set(ch, off);
          off += ch.byteLength;
        }
      }

      return resultBytes;
    } catch (err) {
      if (err && err.retryable === false) {
        throw err;
      }
      lastErr = err;
      if (attempt < maxAttempts) {
        await sleepMs(RETRY_BASE_DELAY_MS * (2 ** (attempt - 1)));
      }
    }
  }

  throw lastErr || new Error(`Failed to fetch ${url} after ${maxAttempts} attempts`);
}

async function acquireModelArtifacts(cfg, cache, { bypassCache = false, stage = 'download' } = {}) {
  const onnxUrl = resolveModelFileUrl(cfg.baseUrl, cfg.onnxFile);
  const extUrl = resolveModelFileUrl(cfg.baseUrl, cfg.externalDataFile);

  let onnxBytes = null;
  let extBytes = null;
  let onnxFromCache = false;
  let extFromCache = false;

  if (!bypassCache && cache) {
    emitProgress(makeProgressPayload('cache-check', 0, cfg.expectedOnnxBytes + cfg.expectedExternalDataBytes));
    [onnxBytes, extBytes] = await Promise.all([
      readCachedBytes(cache, onnxUrl, 1024),
      readCachedBytes(cache, extUrl, 65536),
    ]);
    onnxFromCache = onnxBytes !== null;
    extFromCache = extBytes !== null;
  }

  let onnxTotal = onnxBytes ? onnxBytes.byteLength : (cfg.expectedOnnxBytes || 0);
  let extTotal = extBytes ? extBytes.byteLength : (cfg.expectedExternalDataBytes || 0);
  let onnxLoaded = onnxBytes ? onnxBytes.byteLength : 0;
  let extLoaded = extBytes ? extBytes.byteLength : 0;

  if (onnxFromCache && extFromCache) {
    const total = onnxTotal + extTotal;
    emitProgress(makeProgressPayload('cache-hit', total, total));
    return {
      onnxBytes,
      extBytes,
      fromCache: true,
      onnxFromCache: true,
      extFromCache: true,
      totalBytes: total,
    };
  }

  emitProgress(makeProgressPayload(stage, onnxLoaded + extLoaded, onnxTotal + extTotal));

  const fetchTasks = [];
  if (!onnxBytes) {
    fetchTasks.push(
      streamFetchBytesWithRetry(onnxUrl, (loaded, fileTotal) => {
        onnxLoaded = loaded;
        if (fileTotal > 0) onnxTotal = fileTotal;
        emitProgress(makeProgressPayload(stage, onnxLoaded + extLoaded, onnxTotal + extTotal));
      }).then((bytes) => {
        onnxBytes = bytes;
        onnxLoaded = bytes.byteLength;
        onnxTotal = bytes.byteLength;
      }),
    );
  }

  if (!extBytes) {
    fetchTasks.push(
      streamFetchBytesWithRetry(extUrl, (loaded, fileTotal) => {
        extLoaded = loaded;
        if (fileTotal > 0) extTotal = fileTotal;
        emitProgress(makeProgressPayload(stage, onnxLoaded + extLoaded, onnxTotal + extTotal));
      }).then((bytes) => {
        extBytes = bytes;
        extLoaded = bytes.byteLength;
        extTotal = bytes.byteLength;
      }),
    );
  }

  if (fetchTasks.length > 0) {
    await Promise.all(fetchTasks);
  }

  const totalBytes = onnxBytes.byteLength + extBytes.byteLength;
  emitProgress(makeProgressPayload(stage, totalBytes, totalBytes));

  return {
    onnxBytes,
    extBytes,
    fromCache: onnxFromCache || extFromCache,
    onnxFromCache,
    extFromCache,
    totalBytes,
  };
}

// ---------------------------------------------------------------------------
// Public lifecycle API
// ---------------------------------------------------------------------------

/**
 * Returns true if the DINOv3 ONNX InferenceSession is initialized and ready.
 * @returns {boolean}
 */
export function isDinov3Ready() {
  return _session !== null;
}

/**
 * Load (or reuse) the DINOv3 ViT-S/16+ Q4 `onnxruntime-web@1.20.1` WASM session.
 *
 * - Persists both `.onnx` and `.onnx_data` via Browser Cache API.
 * - Deduplicates concurrent calls via a singleton promise.
 * - Automatically clears and re-fetches once if cached bytes are corrupted.
 *
 * @param {object} [options]
 * @param {(info: {stage: string, loadedBytes: number, totalBytes: number, pct: number}) => void} [options.onProgress]
 * @param {Partial<typeof DINOV3_MODEL_CONFIG>} [options.modelConfig]
 * @param {string} [options.cacheName]
 * @returns {Promise<{session: any, ready: boolean, fromCache: boolean, inputName: string, outputName: string, totalBytes: number, config: object}>}
 */
export async function loadDinov3Session({ onProgress, modelConfig, cacheName } = {}) {
  const cfg = mergeModelConfig(modelConfig);
  const resolvedCacheName = cacheName || cfg.cacheName || DEFAULT_CACHE_NAME;
  const onnxUrl = resolveModelFileUrl(cfg.baseUrl, cfg.onnxFile);
  const extUrl = resolveModelFileUrl(cfg.baseUrl, cfg.externalDataFile);
  const loadKey = `${onnxUrl}|${extUrl}|${resolvedCacheName}`;

  if (_session && _activeKey === loadKey) {
    const totalBytes =
      _activeTotalBytes ||
      ((_activeConfig?.expectedOnnxBytes || 0) + (_activeConfig?.expectedExternalDataBytes || 0));
    if (typeof onProgress === 'function') {
      try {
        onProgress(makeProgressPayload('ready', totalBytes, totalBytes));
      } catch {
        // ignore listener errors
      }
    }
    return {
      session: _session,
      ready: true,
      fromCache: true,
      inputName: _inputName,
      outputName: _outputName,
      totalBytes,
      config: _activeConfig,
    };
  }

  if (typeof onProgress === 'function') {
    _progressListeners.add(onProgress);
  }

  if (_loadPromise && _loadKey === loadKey) {
    try {
      return await _loadPromise;
    } finally {
      if (typeof onProgress === 'function') {
        _progressListeners.delete(onProgress);
      }
    }
  }

  // If switching model configs while a prior session exists, release it first.
  if (_session && _activeKey !== loadKey) {
    await disposeDinov3Session();
  }

  const myGen = ++_sessionGen;
  _loadKey = loadKey;

  const promise = (async () => {
    try {
      const estTotal = (cfg.expectedOnnxBytes || 0) + (cfg.expectedExternalDataBytes || 0);
      emitProgress(makeProgressPayload('ort', 0, estTotal));

      const [ort, cache] = await Promise.all([
        loadOrtRuntime(cfg.ortCdnUrl, cfg.ortWasmPaths),
        openModelCache(resolvedCacheName),
      ]);

      let artifacts = await acquireModelArtifacts(cfg, cache, {
        bypassCache: false,
        stage: 'download',
      });

      const createSession = async (onnxBytes, extBytes, totalBytes) => {
        emitProgress(makeProgressPayload('session', totalBytes, totalBytes));
        // Yield 1 macrotask so progress UI paints ("Loading Model (99%)…") cleanly
        // before synchronous WASM graph compilation runs on iPhone Safari.
        await new Promise((r) => setTimeout(r, 0));
        return await ort.InferenceSession.create(onnxBytes, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
          externalData: [
            {
              path: cfg.externalDataName,
              data: extBytes,
            },
          ],
        });
      };

      let session;
      let usedCache = artifacts.fromCache;
      try {
        session = await createSession(artifacts.onnxBytes, artifacts.extBytes, artifacts.totalBytes);
      } catch (sessionErr) {
        if (
          !artifacts.fromCache ||
          (typeof navigator !== 'undefined' && navigator.onLine === false) ||
          isLikelyNetworkOrWasmFetchError(sessionErr)
        ) {
          throw sessionErr;
        }
        // Cache corruption recovery: re-fetch replacements into RAM first, verify createSession()
        // succeeds, and only then overwrite CacheStorage (never wipe cache before verified replacement).
        const freshArtifacts = await acquireModelArtifacts(cfg, cache, {
          bypassCache: true,
          stage: 'retry-download',
        });
        session = await createSession(
          freshArtifacts.onnxBytes,
          freshArtifacts.extBytes,
          freshArtifacts.totalBytes,
        );
        artifacts = freshArtifacts;
        usedCache = false;
      }

      // Guard against disposeDinov3Session() called while load was in-flight.
      if (myGen !== _sessionGen) {
        if (session && typeof session.release === 'function') {
          await session.release().catch(() => {});
        }
        throw new Error('DINOv3 session was disposed while loading');
      }

      // Persist verified model bytes to CacheStorage only after createSession() succeeds.
      if (cache) {
        const writeTasks = [];
        if (!artifacts.onnxFromCache) {
          writeTasks.push(writeCachedBytes(cache, onnxUrl, artifacts.onnxBytes));
        }
        if (!artifacts.extFromCache) {
          writeTasks.push(writeCachedBytes(cache, extUrl, artifacts.extBytes));
        }
        if (writeTasks.length > 0) {
          await Promise.all(writeTasks);
        }
      }

      const inputName = session.inputNames?.[0] || 'pixel_values';
      const outputName = session.outputNames?.includes('last_hidden_state')
        ? 'last_hidden_state'
        : (session.outputNames?.[0] || 'last_hidden_state');

      _session = session;
      _inputName = inputName;
      _outputName = outputName;
      _activeConfig = Object.freeze({ ...cfg });
      _activeKey = loadKey;
      _activeTotalBytes = artifacts.totalBytes;

      emitProgress(makeProgressPayload('ready', artifacts.totalBytes, artifacts.totalBytes));

      return {
        session,
        ready: true,
        fromCache: usedCache,
        inputName,
        outputName,
        totalBytes: artifacts.totalBytes,
        config: _activeConfig,
      };
    } catch (err) {
      if (myGen === _sessionGen) {
        _session = null;
        _activeConfig = null;
        _activeKey = null;
        _activeTotalBytes = 0;
      }
      throw err;
    } finally {
      if (_loadPromise === promise) {
        _loadPromise = null;
        _loadKey = null;
      }
    }
  })();

  _loadPromise = promise;

  try {
    return await promise;
  } finally {
    if (typeof onProgress === 'function') {
      _progressListeners.delete(onProgress);
    }
  }
}

/**
 * Dispose the active DINOv3 InferenceSession and free WASM heap resources.
 * Safe to call repeatedly or while idle.
 * @returns {Promise<void>}
 */
export async function disposeDinov3Session() {
  _sessionGen++;
  const sess = _session;
  _session = null;
  _activeConfig = null;
  _activeKey = null;
  _activeTotalBytes = 0;
  _loadPromise = null;
  _loadKey = null;
  _inputName = 'pixel_values';
  _outputName = 'last_hidden_state';

  // Wait for any active inference run to finish before releasing WASM memory.
  await _inferQueue.catch(() => {});

  if (sess && typeof sess.release === 'function') {
    try {
      await sess.release();
    } catch {
      // Ignore already-released session errors.
    }
  }
}

// ---------------------------------------------------------------------------
// Exact Pillow BILINEAR separable resampler (bit-exact mirror of Resample.c)
// ---------------------------------------------------------------------------

function getBilinearCoeffs8bpc(inSize, outSize) {
  const key = `${inSize}->${outSize}`;
  const cached = _coeffCache.get(key);
  if (cached) return cached;

  const scale = inSize / outSize;
  const filterscale = scale < 1.0 ? 1.0 : scale;
  const support = filterscale; // bilinear filter support = 1.0
  const ksize = Math.ceil(support) * 2 + 1;
  const invFilterscale = 1.0 / filterscale;

  const bounds = new Int32Array(outSize * 2);
  const kk = new Int32Array(outSize * ksize);
  const tmp = new Float64Array(ksize);

  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    const count = xmax - xmin;

    let ww = 0.0;
    for (let x = 0; x < count; x++) {
      let dx = (x + xmin - center + 0.5) * invFilterscale;
      if (dx < 0.0) dx = -dx;
      const w = dx < 1.0 ? (1.0 - dx) : 0.0;
      tmp[x] = w;
      ww += w;
    }

    const kOff = xx * ksize;
    if (ww !== 0.0) {
      for (let x = 0; x < count; x++) {
        kk[kOff + x] = Math.trunc(0.5 + (tmp[x] / ww) * PILLOW_PRECISION_SCALE);
      }
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = count;
  }

  const entry = { bounds, kk, ksize };
  if (_coeffCache.size >= COEFF_CACHE_MAX_ENTRIES) {
    const oldestKey = _coeffCache.keys().next().value;
    _coeffCache.delete(oldestKey);
  }
  _coeffCache.set(key, entry);
  return entry;
}

function resampleHorizontalRgb(src, srcW, srcH, srcStride, dstW, outBuf = null) {
  const { bounds, kk, ksize } = getBilinearCoeffs8bpc(srcW, dstW);
  const needed = srcH * dstW * 3;
  const out = outBuf && outBuf.length >= needed ? outBuf : new Uint8Array(needed);
  const inRowStride = srcW * srcStride;
  const outRowStride = dstW * 3;

  for (let yy = 0; yy < srcH; yy++) {
    const inRowOff = yy * inRowStride;
    const outRowOff = yy * outRowStride;
    for (let xx = 0; xx < dstW; xx++) {
      const bOff = xx << 1;
      const xmin = bounds[bOff];
      const count = bounds[bOff + 1];
      const kOff = xx * ksize;
      let ssR = PILLOW_ROUND_BIAS;
      let ssG = PILLOW_ROUND_BIAS;
      let ssB = PILLOW_ROUND_BIAS;
      let p = inRowOff + xmin * srcStride;
      for (let x = 0; x < count; x++, p += srcStride) {
        const k = kk[kOff + x];
        ssR += src[p] * k;
        ssG += src[p + 1] * k;
        ssB += src[p + 2] * k;
      }
      const o = outRowOff + xx * 3;
      const r8 = ssR >> PILLOW_PRECISION_BITS;
      const g8 = ssG >> PILLOW_PRECISION_BITS;
      const b8 = ssB >> PILLOW_PRECISION_BITS;
      out[o] = r8 <= 0 ? 0 : (r8 >= 255 ? 255 : r8);
      out[o + 1] = g8 <= 0 ? 0 : (g8 >= 255 ? 255 : g8);
      out[o + 2] = b8 <= 0 ? 0 : (b8 >= 255 ? 255 : b8);
    }
  }
  return out;
}

function resampleVerticalRgb(src, srcW, srcH, srcStride, dstH, outBuf = null) {
  const { bounds, kk, ksize } = getBilinearCoeffs8bpc(srcH, dstH);
  const needed = dstH * srcW * 3;
  const out = outBuf && outBuf.length >= needed ? outBuf : new Uint8Array(needed);
  const inRowStride = srcW * srcStride;
  const outRowStride = srcW * 3;

  for (let yy = 0; yy < dstH; yy++) {
    const bOff = yy << 1;
    const ymin = bounds[bOff];
    const count = bounds[bOff + 1];
    const kOff = yy * ksize;
    const outRowOff = yy * outRowStride;
    const baseIn = ymin * inRowStride;
    for (let xx = 0; xx < srcW; xx++) {
      let ssR = PILLOW_ROUND_BIAS;
      let ssG = PILLOW_ROUND_BIAS;
      let ssB = PILLOW_ROUND_BIAS;
      let p = baseIn + xx * srcStride;
      for (let y = 0; y < count; y++, p += inRowStride) {
        const k = kk[kOff + y];
        ssR += src[p] * k;
        ssG += src[p + 1] * k;
        ssB += src[p + 2] * k;
      }
      const o = outRowOff + xx * 3;
      const r8 = ssR >> PILLOW_PRECISION_BITS;
      const g8 = ssG >> PILLOW_PRECISION_BITS;
      const b8 = ssB >> PILLOW_PRECISION_BITS;
      out[o] = r8 <= 0 ? 0 : (r8 >= 255 ? 255 : r8);
      out[o + 1] = g8 <= 0 ? 0 : (g8 >= 255 ? 255 : g8);
      out[o + 2] = b8 <= 0 ? 0 : (b8 >= 255 ? 255 : b8);
    }
  }
  return out;
}

function buildNormLuts(mean, std) {
  const isDefault =
    mean[0] === DINOV3_MODEL_CONFIG.imagenetMean[0] &&
    mean[1] === DINOV3_MODEL_CONFIG.imagenetMean[1] &&
    mean[2] === DINOV3_MODEL_CONFIG.imagenetMean[2] &&
    std[0] === DINOV3_MODEL_CONFIG.imagenetStd[0] &&
    std[1] === DINOV3_MODEL_CONFIG.imagenetStd[1] &&
    std[2] === DINOV3_MODEL_CONFIG.imagenetStd[2];

  if (isDefault && _defaultNormLut) return _defaultNormLut;

  const lutR = new Float32Array(256);
  const lutG = new Float32Array(256);
  const lutB = new Float32Array(256);
  const inv255 = Math.fround(1.0 / 255.0);
  const mR = Math.fround(mean[0]);
  const mG = Math.fround(mean[1]);
  const mB = Math.fround(mean[2]);
  const sR = Math.fround(std[0]);
  const sG = Math.fround(std[1]);
  const sB = Math.fround(std[2]);

  for (let v = 0; v < 256; v++) {
    const f = Math.fround(v * inv255);
    lutR[v] = Math.fround(Math.fround(f - mR) / sR);
    lutG[v] = Math.fround(Math.fround(f - mG) / sG);
    lutB[v] = Math.fround(Math.fround(f - mB) / sB);
  }

  const luts = { lutR, lutG, lutB };
  if (isDefault) _defaultNormLut = luts;
  return luts;
}

function extractPixelsNoScale(source) {
  if (!source) {
    throw new Error('preprocessBilinearToTensor requires a canvas, ImageData, or image source');
  }

  // Case 1: ImageData or raw pixel descriptor { data, width, height }
  if (source.data && typeof source.width === 'number' && typeof source.height === 'number') {
    const w = source.width | 0;
    const h = source.height | 0;
    if (w <= 0 || h <= 0) {
      throw new Error(`Invalid ImageData dimensions: ${w}x${h}`);
    }
    const stride = source.data.length === w * h * 3 ? 3 : 4;
    if (source.data.length < w * h * stride) {
      throw new Error('ImageData buffer is smaller than width * height * channels');
    }
    return { pixels: source.data, width: w, height: h, stride };
  }

  // Case 2: HTMLCanvasElement or OffscreenCanvas — read pixels directly (zero drawImage)
  if (typeof source.getContext === 'function') {
    const w = source.width | 0;
    const h = source.height | 0;
    if (w <= 0 || h <= 0) {
      throw new Error(`Invalid canvas dimensions: ${w}x${h}`);
    }
    const ctx = source.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Could not acquire 2D canvas context');
    }
    const imgData = ctx.getImageData(0, 0, w, h);
    return { pixels: imgData.data, width: w, height: h, stride: 4 };
  }

  // Case 3: HTMLImageElement, ImageBitmap, HTMLVideoElement — 1:1 native copy via reusable scratch canvas
  const w = (source.videoWidth || source.naturalWidth || source.width || 0) | 0;
  const h = (source.videoHeight || source.naturalHeight || source.height || 0) | 0;
  if (w <= 0 || h <= 0) {
    throw new Error(`Invalid image source dimensions: ${w}x${h}`);
  }
  if (!_extractCanvas) {
    if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
      _extractCanvas = document.createElement('canvas');
    } else if (typeof OffscreenCanvas !== 'undefined') {
      _extractCanvas = new OffscreenCanvas(w, h);
    } else {
      throw new Error('No Canvas implementation available to read pixel data');
    }
    _extractCanvas.width = w;
    _extractCanvas.height = h;
    _extractCtx = _extractCanvas.getContext('2d', { willReadFrequently: true });
  } else if (_extractCanvas.width !== w || _extractCanvas.height !== h) {
    _extractCanvas.width = w;
    _extractCanvas.height = h;
  } else {
    _extractCtx.clearRect(0, 0, w, h);
  }
  _extractCtx.imageSmoothingEnabled = false;
  _extractCtx.drawImage(source, 0, 0, w, h);
  const imgData = _extractCtx.getImageData(0, 0, w, h);
  return { pixels: imgData.data, width: w, height: h, stride: 4 };
}

/**
 * Deterministic separable bilinear resampler bit-exact with
 * `PIL.Image.Resampling.BILINEAR` + ImageNet CHW float32 normalization.
 *
 * Avoids `ctx.drawImage` scaling entirely so browser-side tensors match Python
 * Pillow preprocessing identically across platforms and GPU/CPU drivers.
 *
 * @param {HTMLCanvasElement|OffscreenCanvas|ImageData|HTMLImageElement|ImageBitmap} canvasOrImageData
 * @param {number} [inputSize=224]
 * @param {object} [options]
 * @param {readonly number[]} [options.mean]
 * @param {readonly number[]} [options.std]
 * @param {Float32Array} [options.outBuffer]
 * @returns {Float32Array} Normalized CHW float32 tensor data of length `3 * inputSize * inputSize`
 */
export function preprocessBilinearToTensor(
  canvasOrImageData,
  inputSize = DINOV3_MODEL_CONFIG.inputSize,
  options = {},
) {
  const dstSize = inputSize | 0;
  if (dstSize <= 0) {
    throw new Error(`Invalid inputSize: ${inputSize}`);
  }
  const mean = options.mean || DINOV3_MODEL_CONFIG.imagenetMean;
  const std = options.std || DINOV3_MODEL_CONFIG.imagenetStd;

  const { pixels, width: srcW, height: srcH, stride: srcStride } = extractPixelsNoScale(canvasOrImageData);

  let rgb;
  let rgbStride;
  const plane = dstSize * dstSize;

  if (srcW === dstSize && srcH === dstSize) {
    rgb = pixels;
    rgbStride = srcStride;
  } else if (srcW !== dstSize && srcH === dstSize) {
    rgb = resampleHorizontalRgb(pixels, srcW, srcH, srcStride, dstSize, getResampleBufB(plane * 3));
    rgbStride = 3;
  } else if (srcW === dstSize && srcH !== dstSize) {
    rgb = resampleVerticalRgb(pixels, srcW, srcH, srcStride, dstSize, getResampleBufB(plane * 3));
    rgbStride = 3;
  } else {
    // Exact Pillow ImagingResampleInner pass-order rule (src/libImaging/Resample.c)
    const horizontalFirst = !((srcH - dstSize) > 0 && (srcH - dstSize) > (srcW - dstSize) * 2);
    if (horizontalFirst) {
      const mid = resampleHorizontalRgb(
        pixels,
        srcW,
        srcH,
        srcStride,
        dstSize,
        getResampleBufA(srcH * dstSize * 3),
      );
      rgb = resampleVerticalRgb(mid, dstSize, srcH, 3, dstSize, getResampleBufB(plane * 3));
    } else {
      const mid = resampleVerticalRgb(
        pixels,
        srcW,
        srcH,
        srcStride,
        dstSize,
        getResampleBufA(dstSize * srcW * 3),
      );
      rgb = resampleHorizontalRgb(mid, srcW, dstSize, 3, dstSize, getResampleBufB(plane * 3));
    }
    rgbStride = 3;
  }

  const { lutR, lutG, lutB } = buildNormLuts(mean, std);
  const outLen = 3 * plane;
  const optOut = options.outBuffer;
  const out = (optOut instanceof Float32Array && optOut.length === outLen)
    ? optOut
    : new Float32Array(outLen);
  const plane2 = 2 * plane;

  for (let i = 0, p = 0; i < plane; i++, p += rgbStride) {
    out[i] = lutR[rgb[p]];
    out[plane + i] = lutG[rgb[p + 1]];
    out[plane2 + i] = lutB[rgb[p + 2]];
  }

  return out;
}

// ---------------------------------------------------------------------------
// Inference & dual-domain embedding extraction (CLS + PatchMean + BlurProto)
// ---------------------------------------------------------------------------

/**
 * Run a single DINOv3 ViT-S/16+ forward pass on a card crop and extract
 * unit-normalized `cls`, `patchMean`, and `blurProto` embeddings.
 *
 * Accepts a Canvas, ImageData, HTMLImageElement, or a precomputed CHW
 * `Float32Array(3 * inputSize * inputSize)` tensor.
 *
 * @param {HTMLCanvasElement|OffscreenCanvas|ImageData|HTMLImageElement|ImageBitmap|Float32Array} canvasOrImageData
 * @param {object} [options]
 * @param {number} [options.inputSize]
 * @param {number} [options.patchTokenStart]
 * @param {number} [options.patchMeanAlpha]
 * @param {number} [options.dim]
 * @returns {Promise<{cls: Float32Array, patchMean: Float32Array, blurProto: Float32Array, latencyMs: number, preprocessMs: number, inferenceMs: number, seqLen: number, dim: number}>}
 */
export async function embedCardCrop(canvasOrImageData, options = {}) {
  const session = options.session || _session;
  const ort = _ort || globalThis.ort;
  if (!session || !ort) {
    throw new Error('DINOv3 session is not loaded; call loadDinov3Session() first');
  }

  const cfg = _activeConfig || DINOV3_MODEL_CONFIG;
  const inputSize = options.inputSize ?? cfg.inputSize ?? DINOV3_MODEL_CONFIG.inputSize;
  const dim = options.dim ?? cfg.dim ?? DINOV3_MODEL_CONFIG.dim;
  const patchTokenStart = options.patchTokenStart ?? cfg.patchTokenStart ?? DINOV3_MODEL_CONFIG.patchTokenStart;
  const patchMeanAlpha = options.patchMeanAlpha ?? cfg.patchMeanAlpha ?? DINOV3_MODEL_CONFIG.patchMeanAlpha;
  const inputName = options.inputName || _inputName || 'pixel_values';
  const outputName = options.outputName || _outputName || 'last_hidden_state';

  const t0 = performance.now();

  let tensorData;
  let ownsTensorBuf = false;
  const expectedLen = 3 * inputSize * inputSize;
  if (canvasOrImageData instanceof Float32Array) {
    if (canvasOrImageData.length !== expectedLen) {
      throw new Error(`Expected Float32Array of length ${expectedLen}, got ${canvasOrImageData.length}`);
    }
    tensorData = canvasOrImageData;
  } else {
    const pooled = acquireTensorBuf(expectedLen);
    ownsTensorBuf = true;
    try {
      tensorData = preprocessBilinearToTensor(canvasOrImageData, inputSize, {
        mean: cfg.imagenetMean,
        std: cfg.imagenetStd,
        outBuffer: pooled,
      });
    } catch (err) {
      releaseTensorBuf(pooled);
      throw err;
    }
  }

  const tPre = performance.now();

  // Serialize session.run() calls so single-threaded ORT-Web WASM never throws
  // "Session already started" if two callers overlap, and only return pooled
  // tensorData to _tensorPool after session.run() finishes consuming it.
  const runOp = async () => {
    let inputTensor = null;
    try {
      inputTensor = new ort.Tensor('float32', tensorData, [1, 3, inputSize, inputSize]);
      const tInf0 = performance.now();
      const outputs = await session.run({ [inputName]: inputTensor }, [outputName]);
      const tInf1 = performance.now();
      return { outputs, inferenceMs: tInf1 - tInf0 };
    } finally {
      try {
        inputTensor?.dispose?.();
      } catch {
        // ignore unsupported dispose
      }
      if (ownsTensorBuf) {
        releaseTensorBuf(tensorData);
      }
    }
  };

  const chained = _inferQueue.then(runOp, runOp);
  _inferQueue = chained.then(() => {}, () => {});
  const { outputs, inferenceMs } = await chained;

  let cls;
  let patchMean;
  let blurProto;
  let seqLen;
  try {
    const hidden = outputs[outputName] || outputs.last_hidden_state || Object.values(outputs)[0];
    if (!hidden || !hidden.data) {
      throw new Error('DINOv3 InferenceSession returned empty output');
    }

    const raw = hidden.data;
    seqLen = Math.floor(raw.length / dim);
    if (seqLen <= patchTokenStart) {
      throw new Error(`Unexpected DINOv3 output shape: length=${raw.length}, dim=${dim}, patchTokenStart=${patchTokenStart}`);
    }

    // 1. CLS token (token 0), L2-normalized
    cls = new Float32Array(dim);
    let clsSq = 0.0;
    for (let d = 0; d < dim; d++) {
      const v = raw[d];
      cls[d] = v;
      clsSq += v * v;
    }
    const invCls = 1.0 / Math.max(Math.sqrt(clsSq), 1e-12);
    for (let d = 0; d < dim; d++) {
      cls[d] *= invCls;
    }

    // 2. Patch mean over tokens [patchTokenStart .. seqLen - 1] (5..200), L2-normalized
    if (!_patchAccBuf || _patchAccBuf.length < dim) {
      _patchAccBuf = new Float64Array(dim);
    } else {
      _patchAccBuf.fill(0, 0, dim);
    }
    const patchAcc = _patchAccBuf;
    const numPatches = seqLen - patchTokenStart;
    for (let t = patchTokenStart; t < seqLen; t++) {
      const off = t * dim;
      for (let d = 0; d < dim; d++) {
        patchAcc[d] += raw[off + d];
      }
    }
    const invPatches = 1.0 / numPatches;
    let patchSq = 0.0;
    for (let d = 0; d < dim; d++) {
      const v = patchAcc[d] * invPatches;
      patchAcc[d] = v;
      patchSq += v * v;
    }
    const invPatch = 1.0 / Math.max(Math.sqrt(patchSq), 1e-12);
    patchMean = new Float32Array(dim);
    for (let d = 0; d < dim; d++) {
      patchMean[d] = patchAcc[d] * invPatch;
    }

    // 3. Blur prototype: L2Norm(cls + patchMeanAlpha * patchMean)
    blurProto = new Float32Array(dim);
    let blurSq = 0.0;
    for (let d = 0; d < dim; d++) {
      const v = cls[d] + patchMeanAlpha * patchMean[d];
      blurProto[d] = v;
      blurSq += v * v;
    }
    const invBlur = 1.0 / Math.max(Math.sqrt(blurSq), 1e-12);
    for (let d = 0; d < dim; d++) {
      blurProto[d] *= invBlur;
    }
  } finally {
    if (outputs && typeof outputs === 'object') {
      for (const key of Object.keys(outputs)) {
        try {
          outputs[key]?.dispose?.();
        } catch {
          // ignore unsupported dispose
        }
      }
    }
  }

  const tEnd = performance.now();

  return {
    cls,
    patchMean,
    blurProto,
    latencyMs: tEnd - t0,
    preprocessMs: tPre - t0,
    inferenceMs,
    seqLen,
    dim,
  };
}
