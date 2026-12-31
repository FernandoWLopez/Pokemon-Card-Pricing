/**
 * PokéVault PWA Service Worker
 * - Network-first for HTML, JS, CSS & data/*.json(.gz) (prevents split ES module mismatches)
 * - Cache-first (with background refresh) for immutable same-origin media/fonts/SVG/assets
 * - Never caches external API calls (TCGdex, Frankfurter, JustTCG, HuggingFace CDN)
 */

const CACHE_NAME = 'pokevault-static-v19';
const MODEL_CACHE_NAME = 'pokevault-models-v1';
const CORE_ASSETS = [
  './',
  './index.html',
  './manifest.json',
  './assets/icon.svg?v=2',
  './assets/apple-touch-icon.png?v=2',
  './assets/icon-192.png?v=2',
  './assets/icon-512.png?v=2',
  './assets/fonts/fredoka.woff2',
  './assets/scene-wide.webp',
  './assets/scene-tall.webp',
  './assets/card-edges.bin.gz',
  './css/styles.css?v=15',
  './css/condition-lab.css?v=15',
  './css/bubble.css?v=15',
  './css/intro.css?v=15',
  './js/intro.js?v=5',
  './js/bubble-ui.js?v=15',
  './js/app.js?v=15',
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
                k !== 'pokevault-models-v1'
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
  // Never intercept cross-origin requests (external APIs, card artwork CDN, ONNX CDN)
  if (url.origin !== self.location.origin) {
    return;
  }

  const pathname = url.pathname;
  // Video needs byte-range responses (Safari), so leave the intro to the browser's own cache
  if (pathname.endsWith('.mp4')) return;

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
