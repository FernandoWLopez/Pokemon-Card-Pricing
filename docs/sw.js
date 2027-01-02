/**
 * PokéVault PWA Service Worker
 * - Network-first for HTML, JS, CSS & data/*.json(.gz) (prevents split ES module mismatches)
 * - Cache-first (with background refresh) for immutable same-origin media/fonts/SVG/assets
 * - Never caches external API calls (TCGdex, Frankfurter, JustTCG, HuggingFace CDN)
 */

const CACHE_NAME = 'pokevault-static-v28';
const MODEL_CACHE_NAME = 'pokevault-models-v1';
const IMG_CACHE_NAME = 'pokevault-img-v1';
const MAX_IMG_CACHE_ENTRIES = 240;
const TCGDEX_IMG_ORIGIN = 'https://assets.tcgdex.net';
const CORE_ASSETS = [
  './',
  './index.html',
  './manifest.json',
  './assets/icon.svg?v=4',
  './assets/icon.svg?v=3', // missing-picture thumbnail in app.js
  './assets/apple-touch-icon.png?v=4',
  './assets/icon-192.png?v=4',
  './assets/icon-512.png?v=4',
  './assets/wordmark.svg?v=2',
  './assets/logo.svg?v=1',
  './assets/card-edges.bin.gz',
  './data/sealed-products.json.gz',
  './css/styles.css?v=23',
  './css/condition-lab.css?v=23',
  './css/bubble.css?v=24',
  './css/card-3d-viewer.css?v=24',
  './css/intro.css?v=23',
  './js/intro.js?v=6',
  './js/bubble-ui.js?v=23',
  './js/app.js?v=23',
  './js/rip-pnl.js',
  './js/card-3d-viewer.js',
  './js/camera.js',
  './js/pricing.js',
  './js/portfolio.js',
  './js/storage.js',
  './js/deep-links.js',
  './js/condition-guide.js',
  './js/specimen.js',
  './js/card-look.js',
  './js/image-enhance.js',
  './js/quad-detector.js',
  './js/ocr-parser.js',
  './js/number-reader.js',
  './js/card-verifier.js',
  './js/card-marks.js',
  './js/foil-detector.js',
  './js/dinov3-loader.js',
  './js/scanner-engine.js',
];

async function pruneImageCache(cache) {
  try {
    const keys = await cache.keys();
    if (keys.length <= MAX_IMG_CACHE_ENTRIES) return;
    const dropCount = keys.length - MAX_IMG_CACHE_ENTRIES;
    await Promise.all(keys.slice(0, dropCount).map((k) => cache.delete(k).catch(() => {})));
  } catch {
    // ignore quota or iteration errors
  }
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(async (cache) => {
      await Promise.allSettled(
        CORE_ASSETS.map((url) =>
          cache.add(new Request(url, { cache: 'reload' })).catch(() => {})
        )
      );
    })
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter(
              (k) =>
                k !== CACHE_NAME &&
                k !== MODEL_CACHE_NAME &&
                k !== 'pokevault-models-v1' &&
                k !== IMG_CACHE_NAME
            )
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);

  // Bounded CORS-safe card artwork cache (saves cellular data & speeds binder/3D/verifier loads)
  if (url.origin === TCGDEX_IMG_ORIGIN) {
    event.respondWith(
      caches
        .open(IMG_CACHE_NAME)
        .then(async (cache) => {
          const cached = await cache.match(url.href);
          if (cached) return cached;
          let resp;
          try {
            resp = await fetch(new Request(url.href, { mode: 'cors', credentials: 'omit' }));
          } catch (_) {
            resp = await fetch(req);
          }
          if (resp && resp.ok && resp.type === 'cors') {
            cache
              .put(url.href, resp.clone())
              .then(() => pruneImageCache(cache))
              .catch(() => {});
          }
          return resp;
        })
        .catch(() => fetch(req))
    );
    return;
  }

  // Never intercept other cross-origin requests (external APIs, ONNX/HF CDNs)
  if (url.origin !== self.location.origin) {
    return;
  }

  const pathname = url.pathname;
  // Video needs byte-range responses (Safari), so leave the intro to the browser's own cache
  if (pathname.endsWith('.mp4')) return;

  const isBinaryData =
    pathname.includes('/data/') &&
    (pathname.endsWith('.bin.gz') || pathname.endsWith('.onnx.gz'));
  if (isBinaryData) {
    event.respondWith(
      caches
        .open(CACHE_NAME)
        .then(async (cache) => {
          const cached = await cache.match(url.origin + url.pathname);
          if (cached) return cached;
          const resp = await fetch(req);
          if (resp && resp.ok && resp.type === 'basic') {
            cache.put(url.origin + url.pathname, resp.clone()).catch(() => {});
          }
          return resp;
        })
        .catch(() => fetch(req))
    );
    return;
  }

  const isData = pathname.includes('/data/');
  const isCode = pathname.endsWith('.js') || pathname.endsWith('.css');
  const isNetworkFirst =
    req.mode === 'navigate' ||
    pathname.endsWith('/') ||
    pathname.endsWith('.html') ||
    isData ||
    isCode;

  if (isNetworkFirst) {
    // Network-first for HTML, JS, CSS & data files (normalized key avoids stale query-string bloat)
    let cacheWrite = Promise.resolve();
    const responsePromise = fetch(req)
      .then((resp) => {
        if (resp && resp.ok && resp.type === 'basic') {
          const copy = resp.clone();
          const cacheKey = (isData || isCode) ? url.origin + url.pathname : req;
          cacheWrite = caches
            .open(CACHE_NAME)
            .then((cache) => cache.put(cacheKey, copy))
            .catch(() => {});
        }
        return resp;
      })
      .catch(async () => {
        try {
          const matchOpts = (isData || isCode)
            ? { cacheName: CACHE_NAME, ignoreSearch: true }
            : { cacheName: CACHE_NAME };
          const cached = await caches.match(req, matchOpts);
          if (cached) return cached;
          if (req.mode === 'navigate') {
            const fallback = await caches.match('./index.html', { cacheName: CACHE_NAME });
            if (fallback) return fallback;
          }
        } catch (_) {
          // Fall through to Response.error()
        }
        return Response.error();
      });

    event.respondWith(responsePromise);
    event.waitUntil(responsePromise.then(() => cacheWrite).catch(() => {}));
    return;
  }

  // Cache-first with background revalidation for immutable static media/fonts/SVG/assets
  let cacheWrite = Promise.resolve();
  const networkFetch = fetch(req)
    .then((resp) => {
      if (resp && resp.ok && resp.type === 'basic') {
        const copy = resp.clone();
        cacheWrite = caches
          .open(CACHE_NAME)
          .then((cache) => cache.put(req, copy))
          .catch(() => {});
      }
      return resp;
    })
    .catch(() => null);

  event.waitUntil(networkFetch.then(() => cacheWrite).catch(() => {}));

  event.respondWith(
    caches
      .match(req, { cacheName: CACHE_NAME })
      .catch(() => undefined)
      .then(async (cached) => {
        if (cached) return cached;
        const networkResp = await networkFetch;
        return networkResp || Response.error();
      })
  );
});
