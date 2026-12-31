/**
 * PokéVault PWA Service Worker
 * - Network-first for HTML & data/*.json(.gz)
 * - Cache-first (with background refresh) for same-origin static assets
 * - Never caches external API calls (TCGdex, Frankfurter, JustTCG, HuggingFace CDN)
 */

const CACHE_NAME = 'pokevault-static-v14';
const MODEL_CACHE_NAME = 'pokevault-models-v1';
const CORE_ASSETS = [
  './',
  './index.html',
  './manifest.json',
  './assets/icon.svg',
  './assets/fonts/fredoka.woff2',
  './assets/scene-wide.webp',
  './assets/scene-tall.webp',
  './assets/card-edges.bin.gz',
  './css/styles.css?v=11',
  './css/condition-lab.css?v=11',
  './css/bubble.css?v=11',
  './css/intro.css?v=11',
  './js/intro.js?v=4',
  './js/bubble-ui.js?v=11',
  './js/app.js?v=11',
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
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((k) => k !== CACHE_NAME && k !== MODEL_CACHE_NAME && k !== 'pokevault-models-v1')
          .map((k) => caches.delete(k))
      )
    )
  );
  self.clients.claim();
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
  const isHtmlOrData =
    req.mode === 'navigate' ||
    pathname.endsWith('/') ||
    pathname.endsWith('.html') ||
    pathname.includes('/data/');

  if (isHtmlOrData) {
    // Network-first for HTML & data files
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp && resp.ok && resp.type === 'basic') {
            const copy = resp.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy)).catch(() => {});
          }
          return resp;
        })
        .catch(() => caches.match(req))
    );
    return;
  }

  // Cache-first with background revalidation for static JS/CSS/SVG
  event.respondWith(
    caches.match(req).then((cached) => {
      const networkFetch = fetch(req)
        .then((resp) => {
          if (resp && resp.ok && resp.type === 'basic') {
            const copy = resp.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy)).catch(() => {});
          }
          return resp;
        })
        .catch(() => cached);

      return cached || networkFetch;
    })
  );
});
