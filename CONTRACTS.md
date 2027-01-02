# Project Contracts — Pokémon Card Scanner & Portfolio PWA

Root workspace: `C:\Users\ferna\.gemini\antigravity\scratch\pokemon-card-scanner`

This document defines the exact binary formats, JSON schemas, JS module exports, and file ownership boundaries shared across all parallel lanes. **Do not break these contracts without coordinating with the Orchestrator.**

## Hard Project Guardrails
- **Zero-cost ($0):** No paid APIs, no required API keys, no server hosting required.
- **Zero-build browser PWA:** No `node_modules` / bundler. Pure HTML5 + modern CSS + ES6 modules in `docs/` with native `DecompressionStream('gzip')` and CDN imports only where needed.
- **Lean disk usage:** Never install PyTorch, never download multi-GB datasets. Keep `docs/data/` < 15 MB, git-tracked repo < 25 MB, and total workspace (including temp caches/raw photos) < 250 MB.
- **Never use `pokemontcg.io`** (sunsetting March 2027). Use **TCGdex** (`https://api.tcgdex.net/v2/en/...`, `CORS: *`) as primary, and **TCGCSV** (`https://tcgcsv.com/tcgplayer/3/...`, fetched in Python only since `CORS: None`) as compact static fallback.
- **No CAPTCHA / Cloudflare / 403 bypassing** when sourcing wild benchmark photos. Log blocked sources transparently.

---

## File Ownership Boundaries

| Lane | Role | Owns |
|---|---|---|
| Subagent 1 | Vision & Index Architect | `ml/*`, `docs/js/quad-detector.js`, `docs/js/ocr-parser.js`, `docs/js/scanner-engine.js`, `docs/data/index-manifest.json`, `docs/data/cards-meta.json.gz`, `docs/data/embeddings-int8.bin.gz`, `docs/data/phash-index.bin.gz`, `docs/data/card-finishes.bin.gz` |
| Subagent 2 | Wild Photo Benchmark Engineer | `benchmarks/*` (`METHODOLOGY.md`, `fetch_wild_photos.py`, `generate_stress_suite.py`, `evaluate.py`, `ground_truth.json`, `reports/*`) |
| Subagent 3 | Mobile PWA & Portfolio Engineer | `docs/index.html`, `docs/manifest.json`, `docs/sw.js`, `docs/css/styles.css`, `docs/js/app.js`, `docs/js/camera.js`, `docs/js/pricing.js`, `docs/js/portfolio.js`, `docs/js/storage.js`, `docs/js/deep-links.js`, `scripts/sync_fallback_prices.py`, `.github/workflows/refresh-data.yml`, `docs/data/tcgcsv-fallback.json.gz` |
| Subagent 4 | Condition Lab & QA Auditor | `docs/js/condition-guide.js`, `docs/css/condition-lab.css`, `tests/*`, `AUDIT_REPORT.md` |

---

## Shared Data Formats (`docs/data/`)

### 1. `docs/data/index-manifest.json`
```json
{
  "version": "1.0.0",
  "modelId": "onnx-community/dinov2-small",
  "onnxVariant": "onnx/model_quantized.onnx",
  "dim": 384,
  "count": 22131,
  "createdAt": "2026-12-30T00:00:00Z",
  "quantization": "int8_unit_norm_127",
  "quantScale": 127.0,
  "phashBytesPerCard": 28,
  "files": {
    "meta": "data/cards-meta.json.gz",
    "embeddings": "data/embeddings-int8.bin.gz",
    "phash": "data/phash-index.bin.gz"
  },
  "sizesBytes": {
    "meta": 0,
    "embeddings": 0,
    "phash": 0
  }
}
```

### 2. `docs/data/cards-meta.json.gz`
Gzipped JSON array of length `count`, aligned 1:1 by row index with embeddings and phash arrays. Each row is a compact 7-element tuple:
```json
[id, name, localId, setId, setName, setOfficial, imageBase]
```
Example:
```json
["bw4-51", "Zekrom-EX", "51", "bw4", "Next Destinies", 99, "https://assets.tcgdex.net/en/bw/bw4/51"]
```
- `setOfficial`: integer official card count of the set (or `null` if unknown).
- `imageBase`: base URL without `/low.webp` or `/high.webp` suffix. Append `/low.webp` for thumbnails, `/high.webp` for full previews.

### 3. `docs/data/embeddings-int8.bin.gz`
Gzipped raw binary `Int8Array` of length `count * 384` bytes (row-major).
Encoding: given L2-normalized `float32` vector `v` (`||v||_2 == 1`), `q = round(clamp(v * 127, -127, 127)).astype(int8)`.
Decoding: `v_hat = q.astype(float32) / 127.0` (optionally re-normalized, or directly dot-producted against query unit vector divided by `127.0 * ||q_norm||`).

### 4. `docs/data/phash-index.bin.gz`
Gzipped raw binary `Uint8Array` of length `count * 28` bytes (row-major):
- Bytes `0..7` (8 bytes = 64 bits): Full-card dHash (9×8 grayscale luminance horizontal gradient comparison, row-major MSB first).
- Bytes `8..15` (8 bytes = 64 bits): Artwork-box dHash (`x: 0.08..0.92`, `y: 0.12..0.52`, resized 9×8 grayscale horizontal gradient comparison, MSB first).
- Bytes `16..27` (12 bytes): 2×2 grid mean RGB signature (`TL[R,G,B], TR[R,G,B], BL[R,G,B], BR[R,G,B]`, uint8 `0..255`).

### 5. `docs/data/tcgcsv-fallback.json.gz`
Gzipped JSON object keyed by normalized `"<lowercase_alnum_name>|<lowercase_alnum_localId>"` (also supporting stripped leading zeros, e.g. `"zekromex|bw38"`, `"zekromex|51"`).
Value:
```json
{
  "productId": 90740,
  "groupId": 1412,
  "name": "Zekrom EX",
  "number": "BW38",
  "setName": "BW Black Star Promos",
  "prices": {
    "holofoil": {
      "lowPrice": 12.0,
      "midPrice": 20.0,
      "highPrice": 40.0,
      "marketPrice": 18.5,
      "directLowPrice": null
    }
  },
  "updated": "2026-12-30"
}
```

### 6. `docs/data/benchmark-summary.json`
Displayed inside the PWA's "Benchmarks & Settings" tab. Strictly separates `real_wild` and `synthetic_stress`:
```json
{
  "updatedAt": "2026-12-30T00:00:00Z",
  "rounds": [
    {
      "round": 1,
      "label": "Round 1 — Baseline",
      "changes": "Initial DINOv2-small + pHash + OCR fusion",
      "real_wild": {
        "total": 0,
        "top1": 0,
        "top3": 0,
        "top5": 0,
        "serialExact": 0,
        "medianLatencyMs": 0,
        "byTag": {}
      },
      "synthetic_stress": {
        "total": 0,
        "top1": 0,
        "top3": 0,
        "lookAlikeTotal": 0,
        "lookAlikeTop1": 0,
        "multiCardRecall": 0,
        "multiCardPrecision": 0
      }
    }
  ],
  "notes": []
}
```

### 7. `docs/data/card-finishes.bin.gz`
Gzipped raw binary `Uint8Array` of length `count` bytes (1 byte per card, aligned 1:1 by row index with `cards-meta.json.gz`).
- Each byte is a compact bitmask encoding the card's known finish/variant availability (normal, holofoil, reverseHolofoil, firstEdition, fullArt/ultra, etc., with the exact bit layout declared in `docs/data/index-manifest.json`).
- Loaded lazily alongside the card index so `identifyCard()` (via `suggestedFinish`) and `refineCardMatch()` can filter and re-rank candidate finishes 100% offline with zero extra network calls.

---

## Shared JavaScript Module Interfaces

### `docs/js/scanner-engine.js`
```js
/**
 * Initializes the card index (from IndexedDB cache or docs/data/*.gz) and lazily
 * loads DINOv2-small ONNX via @huggingface/transformers (WASM/WebGPU).
 * Falls back immediately to pHash+color index while ONNX model downloads.
 * @param {(info: { stage: string, message: string, progress: number, mode: 'loading'|'phash-ready'|'full-ready'|'error' }) => void} [onProgress]
 * @returns {Promise<{ count: number, modelReady: boolean, mode: string }>}
 */
export async function initScanner(onProgress) {}

/**
 * Returns readiness and index stats.
 */
export function getScannerStatus() {}

/**
 * Searches the loaded 22k+ card index by name / serial / set (for manual override).
 * @param {string} query
 * @param {number} [limit=20]
 * @returns {Array<{ id, name, localId, setId, setName, setOfficial, imageBase }>}
 */
export function searchCatalog(query, limit = 20) {}

/**
 * Detects 1 or more Pokémon cards in a photo canvas and warps each to 245x342.
 * @param {HTMLCanvasElement|HTMLImageElement|ImageBitmap} source
 * @param {{ maxCards?: number, assumeSingleCard?: boolean }} [options]
 * @returns {Promise<Array<{ quad: Array<[number, number]>, cropCanvas: HTMLCanvasElement, previewDataUrl: string, confidence: number }>>}
 */
export async function detectCardsInImage(source, options = {}) {}

/**
 * Identifies a single straightened card crop (canonical ~245x342 canvas).
 * @param {HTMLCanvasElement} cropCanvas
 * @param {{ topK?: number, useOcr?: boolean, forcePhashOnly?: boolean }} [options]
 * @returns {Promise<{
 *   candidates: Array<{
 *     id: string, name: string, localId: string, setId: string,
 *     setName: string, setOfficial: number|null, imageBase: string,
 *     score: number,
 *     signals: { visual: number, phash: number, color: number, ocrName: number, ocrSerial: number }
 *   }>,
 *   lookAlikeWarning: boolean,
 *   lookAlikeReason: string|null,
 *   suggestedFinish: string|null, // additive V5 finish suggestion (e.g. 'holofoil'|'reverseHolofoil'|'normal'|'1stEditionHolofoil')
 *   _shortlist?: Array<object>,   // additive V5 cached candidate pool used by refineCardMatch()
 *   ocr: { rawName: string, rawSerial: string, normalizedSerial: string, setTotal: number|null },
 *   mode: 'dinov2+phash+ocr'|'dinov2+phash'|'phash-only',
 *   timingsMs: { total: number, embed: number, ocr: number, rank: number }
 * }>}
 */
export async function identifyCard(cropCanvas, options = {}) {}

/**
 * Refines an existing identifyCard() result using a user-entered serial number,
 * finish filter, and/or optional set hint without re-running DINOv2 inference.
 * Consumers should guard `if (scannerMod?.refineCardMatch)` for backward compatibility
 * with cached older engine builds.
 * @param {object} scanResult - Full result object returned by identifyCard()
 * @param {{
 *   serial?: string,    // e.g. '51/99', 'BW38', '13', 'SL1', '223/197'
 *   finish?: 'any'|'holofoil'|'reverseHolofoil'|'normal'|'firstEdition'|'fullArt',
 *   setHint?: string,
 *   topK?: number
 * }} [options]
 * @returns {{
 *   candidates: Array<object>,
 *   refinedBy: { serial: string, finish: string, setHint: string },
 *   suggestedFinish: string|null,
 *   lookAlikeWarning: boolean,
 *   lookAlikeReason: string|null
 * }}
 */
export function refineCardMatch(scanResult, options = {}) {}
```

### Scan Review Queue Refine Hooks (`docs/js/app.js` — Preserved for UI Redesigns)
Each identified `.review-card` inside `#scanQueueList` renders a compact Refine Match bar (when `q.lastScanResult` and `scannerMod.refineCardMatch` are available) using only existing `docs/css/styles.css` classes (`.field-label`, `.text-input`, `.select-input`, `.btn`, `.btn-secondary`, `.btn-ghost`, `.btn-sm`, `.badge`, `.badge-emerald`) and these preserved `data-*` hooks (each action element carries `data-qid`):
- `data-refine-bar` — outer wrapper for the Refine Match controls
- `data-refine-status` — subtle status pill shown when `refinedActive` is true (e.g. `Refined by: BW38 · Holofoil`)
- `data-qaction="refine-serial"` — `<input type="text">` for card serial (`input` syncs state without re-rendering; `Enter` triggers refine)
- `data-qaction="refine-finish"` — `<select>` with options `any`, `holofoil`, `reverseHolofoil`, `normal`, `firstEdition`, `fullArt` (`change` triggers refine immediately)
- `data-qaction="refine-apply"` — `<button type="button">` to apply serial/finish refinement
- `data-qaction="refine-clear"` — `<button type="button">` to reset to original `baseCandidates` and clear refine inputs

### `docs/js/condition-guide.js`
```js
/**
 * Ordered ungraded condition definitions (NM -> DMG).
 */
export const CONDITIONS = [
  {
    code: 'NM',
    label: 'Near Mint',
    shortLabel: 'Near Mint',
    defaultMultiplier: 1.00,
    color: '#10b981',
    summary: '...',
    defects: ['...'],
    hotspots: [/* front & back annotated defect hotspots */]
  },
  // LP (0.85), MP (0.68), HP (0.48), DMG (0.28)
];

export function getConditionByCode(code) {}

/**
 * Mounts the full interactive Condition Lab inside containerEl.
 * @param {HTMLElement} containerEl
 * @param {{ initialTier?: string, userPhotoDataUrl?: string|null, onApplyTier?: (tierCode: string) => void }} [opts]
 */
export function renderConditionLab(containerEl, opts = {}) {}

/**
 * Opens a modal comparing the user's card photo side-by-side with the interactive
 * front/back defect guide, loupe zoom, and defect checklist wizard.
 * @param {{ userPhotoDataUrl?: string|null, cardName?: string, currentTier?: string, onSelect?: (tierCode: string) => void }} opts
 */
export function openConditionComparator(opts = {}) {}
```

### `docs/js/intro.js` (opening animation, Opus lane)
Classic script with no exports. It runs first in `<body>` so the app never flashes before it.
- **Independent of the app:** `app.js` and the scanner start loading underneath and must not wait for it. It does not read or change app state.
- **While playing:** a fixed `.intro` element covers the page and takes all clicks, and `<html>` has the class `intro-playing`. Both are removed at the end.
- **Always ends:** it gives up if playback has not started after 2.5 s, and has an 8.5 s overall limit.
- **Skipped for:** `prefers-reduced-motion` and data saver. Otherwise it plays on every page load.
- **URL parameter:** `?intro=1` forces it and `?intro=0` skips it. Browser tests that do not test the intro can use `?intro=0`.
- **Updating it:** raise the `?v=` number on `intro.js` in both `docs/index.html` and `docs/sw.js`, or returning visitors get the old copy first.
- **Service worker:** `docs/sw.js` must not intercept `.mp4` requests, because Safari needs byte-range responses.
- **Size limit:** each video stays under 900 KB (checked in `tests/test_core.py`).

### Condition Lab specimens (Opus lane)
- `docs/js/card-look.js`: `loadCardEdges()` resolves to `(cardId) => row` or `null`; `cardLook(card, row)` returns `{ family, edge, body, borderless, foil: { area, pattern }, label }`. The lab card shape is `{ id, name, serial, setId, setName, finish, image }` (`labCard()` in `docs/js/app.js`).
- `docs/js/specimen.js`: `specimenSvg({ tier, side, image, focus, label, look, measure })` draws a card at 10 units per mm (630 x 880), so wear sizes are real measurements.
- `docs/assets/card-edges.bin.gz`: 5 bytes per card, in the order of `docs/data/cards-meta.json.gz`. **After adding cards to the catalog, run `python tools/build_card_edges.py` and commit the result**, or `test-core` fails.
- `renderConditionLab()` and `openConditionComparator()` also take `card`; the lab also takes `getCards` and `searchCards`, and its controller has `setCard(card)`.
- Limits shown in the lab come from TCGplayer's grading guide. The checklist rules are unchanged.

### `docs/js/bubble-ui.js` (motion layer, Opus lane)
Module with no exports. Decoration only: it watches the page and never changes app state, so the app works without it.
- Reads: `.is-active` on `[data-tab]` buttons, `hidden` on `.tab-panel`, and `data-camera` on `#bubbleRig`.
- Writes: `data-view` and `data-camera` on `<body>`, inline styles on `.dock-bubble`, `--ride` on the menu buttons, `.is-fluid` on `.dock`, and its own canvases and particles.
- The menu bar and its bubble are drawn as soft film on a canvas. The buttons themselves never move, only their icons and labels, so taps and tests stay reliable. With reduced motion the plain CSS bubble is used.
- `docs/js/app.js` owns the camera states: `data-camera="idle|live"`, plus `data-starting` while the camera opens.

### Viewfinder geometry
`#viewfinderStage` is square (drawn as a circle) and the ring SVG uses `viewBox="0 0 480 480"`, with the card outline at `x=112 y=61 w=256 h=358`. This keeps the drawn outline lined up with the area `camera.js` captures (`_computeVideoRingRect`: 78% of the visible height). Change one and you must change the other.

### Cache versions
Stylesheets, `app.js`, `bubble-ui.js` and `intro.js` have a `?v=` number. When you change one, raise its number in both `docs/index.html` and `docs/sw.js`, and raise `CACHE_NAME`. Otherwise returning visitors can get a new page with old code. `tests/test_core.py` checks that the two files match.

### CSS / Theme Tokens (`docs/css/styles.css` defines on `:root`; `condition-lab.css` and `bubble.css` reuse them)
- `--bg-base: #e6e1f5`
- `--bg-surface: #fffdf9`
- `--bg-elevated: #fffaf2`
- `--border-subtle: rgba(90, 70, 130, 0.16)`
- `--text-primary: #2f2747`
- `--text-secondary: #574b6e`
- `--accent: #5d9430` (meadow green)
- `--accent-hover: #4a7a1c`
- `--amber: #d98207`
- `--danger: #c8372d`
- `--radius: 28px`

### Canonical Card Crop Geometry
Both Python (`ml/recognizer.py`) and browser (`docs/js/quad-detector.js` & `docs/js/scanner-engine.js`) warp detected cards to **`245 × 342`** (`width × height`, matching Pokémon card `2.5 : 3.5` ratio) before computing:
- Full-card dHash (`9×8` grayscale)
- Artwork-box dHash (`x: 0.08..0.92`, `y: 0.12..0.52`, `9×8` grayscale)
- 2×2 RGB mean color signature
- DINOv2-small input (standard `224×224` bicubic resize + ImageNet normalize `mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`)
- OCR Name Strip (`x: 0.04..0.80`, `y: 0.02..0.15`)
- OCR Serial Strip (`x: 0.02..0.98`, `y: 0.86..0.99`, plus left-corner and right-corner crops for SV/SWSH vs BW/XY/WOTC layouts)

### Shared Fusion Config (`ml/fusion_config.json`)
Python and JS both mirror the same weights & thresholds stored in `ml/fusion_config.json`.

### Prism brand (Opus lane)
- `docs/assets/wordmark.svg` (header), `docs/assets/logo.svg` (card back in the Condition Lab and 3D viewer) and `docs/assets/icon.svg` plus PNGs (app icon and missing-picture thumbnail) are built by `tools/build_brand.py` (wordmark and card back) and `tools/build_icon.py` (the crystal creature app icon, original art, plus `icon-maskable-512.png` for Android). When one changes, raise its `?v=` in `docs/index.html`, `docs/manifest.json`, `docs/sw.js` and the JS that uses it.
- Colours: `--prism-*` in `docs/css/bubble.css` and `--accent` in `docs/css/styles.css`. Blue to violet marks actions, selection and focus. Green (`--emerald`) is kept for prices, success and Near Mint.
- `#prismStroke` in `docs/index.html` colours the idle scan frame.

---

## V17 UI Contracts & Claude Opus UX/UI Polish Lane

V17 ships capture-first workflows, global `USD | CAD` conversion, a Collection stock-ticker header, direct 3D tap, and Pack / Box P&L on top of the Prism dark theme.

### Claude Opus UX/UI Polish Ownership Boundary
- **CSS / visual layout / branding polish:** `docs/css/*`, `docs/assets/*`, `docs/js/bubble-ui.js`, `docs/js/intro.js`, `docs/js/condition-guide.js`, `docs/js/specimen.js`, `docs/js/card-look.js`, and visual layout markup in `docs/index.html`.
- **Functional / data / ML seam:** Keep `docs/js/camera.js`, `docs/js/pricing.js`, `docs/js/portfolio.js`, `docs/js/storage.js`, `docs/js/rip-pnl.js`, `docs/js/scanner-engine.js`, and `docs/data/*` untouched from UI-only polish PRs, and preserve every DOM ID / `data-*` hook below.

### V17 Navigation & Global Currency Hooks
- **5-tab dock** in both `.dock-top` and `.dock-bottom`: `data-tab="scan"` (`Scan`), `data-tab="portfolio"` (`Collection`), `data-tab="rip"` (`Pack P&L`), `data-tab="condition"` (`Condition Lab` / `Condition`), `data-tab="settings"` (`Settings`), plus `[data-rip-badge]` showing pulled card count for the active rip session.
- **Currency toggle:** `#currencyToggleBtn` (topbar), inline quick-toggle mirrors `[data-action="toggle-currency"]` (with `[data-cur-opt="USD"|"CAD"]` and `[data-currency-label]`), and `#settingsCurrencySelect` (`USD` / `CAD`) inside Settings. Rates refresh lazily via `getFxRates()` from `docs/js/pricing.js?v=15` and format via `formatMoney(...)` from `docs/js/portfolio.js?v=15`.

### V17 Scan Modes, Viewport Pause & Scan-Complete Bottom Sheet
- **Scan mode bar:** `#scanDestBar` above `#viewfinderStage` with `[data-scan-mode="check"|"collection"|"rip"]` and `#scanModeRipBtn`. Default mode is `'check'` (Price Check).
- **Floating Action Buttons:** `#collectionScanFab` (inside `#tab-portfolio`, launches Scan in `'collection'` mode) and `#ripScanFab` (inside `#tab-rip`, visible when an active rip session exists, launches Scan in `'rip'` mode).
- **Viewport pause:** `IntersectionObserver` on `#viewfinderStage` (`threshold: [0, 0.35]`) calls `camera.setViewportPaused(true)` when scrolled off-screen (`intersectionRatio < 0.35`).
- **Scan-complete bottom sheet:** `#scanResultSheet` (`#closeScanSheetBtn`, `#scanSheetStatusPill`, `#scanSheetModePill`, `#scanSheetThumbBtn`, `#scanSheetThumbImg`, `#scanSheetTitle`, `#scanSheetMeta`, `#scanSheetFinishSelect`, `#scanSheetCondSelect`, `#scanSheetPriceCard`, `#scanSheetPrice`, `#scanSheetPriceBadge`, `#scanSheetRationale`, `#scanSheetRange`, `#scanSheetCash`, `#scanSheetCredit`, `#scanSheetPrimaryBtn`, `#scanSheetSecondaryBtn`, `#scanSheetFixBtn`, `#scanSheetRetakeBtn`). Camera captures hold scanning via `camera.setReviewHold(true)` while open and resume via `camera.setReviewHold(false)` on close unless `#settingsRapidStackCheck` (`rapidStackMode`) is enabled.
- **Queue/HUD review triggers:** `[data-hudaction="open-sheet"]` and `[data-qaction="open-sheet"]`.

### V17 Collection Ticker & Direct 3D Tap
- **Ticker container:** `.collection-ticker-card` wraps `#portfolioKpiGrid`, `#kpiMarket`, `#kpiDeltaBadge`, `#kpiMarketSub`, `#portfolioSparkline`, `#kpiCash`, `#kpiCashLabel`, `#kpiCashSub`, `#kpiCredit`, `#kpiCreditLabel`, `#kpiCreditSub`, `#kpiCount`, `#kpiCountSub`.
- **Direct 3D tap:** `.pf-thumb-wrap` / `.pf-3d-badge` and `.pf-card-tap-area` open `card-3d-viewer.js?v=23` in both List and Binder Grid views (clicks on `button, select, input, a, label` are ignored).

### V17 Pack / Box P&L Panel (`#tab-rip`)
- **Rip builder:** `#ripSetSelect`, `#ripProductSelect`, `#ripProductMeta`, `#ripCostInput`, `#ripCostCurrencyTag`, `#ripQtyInput`, `#startRipBtn`, `#ripSessionsWrap`, `#ripSessionList`.
- **P&L ticker:** `#ripEmptyCard`, `#ripPnlCard`, `#ripActiveProductLabel`, `#ripActiveSetLabel`, `#ripStatusPill`, `#deleteActiveRipBtn`, `#ripNetPnl`, `#ripRoiPill`, `#ripKpiCost`, `#ripKpiPulls`, `#ripKpiTopHit`, `#ripBreakevenTrack`, `#ripBreakevenBar`, `#ripBreakevenPct`, `#ripBreakevenNote`, `#ripScanPullsBtn`, `#ripManualAddBtn`, `#moveRipToCollectionBtn`, `#ripPullsCountPill`, `#ripPullsList`.
- **Persistence:** `loadRipSessions()`, `saveRipSession()`, `deleteRipSession()`, `clearRipSessions()` from `docs/js/storage.js?v=15` and sealed product/P&L math from `docs/js/rip-pnl.js` + `docs/data/sealed-products.json.gz`.

### V17 Cache & Service Worker
- `docs/sw.js`: `CACHE_NAME = 'pokevault-static-v28'`, precaches `./js/rip-pnl.js` and `./data/sealed-products.json.gz`, assets bumped `?v=22 → ?v=23` (`pv_sw_heal_v27`). Brand assets: `wordmark.svg?v=2`, `logo.svg?v=1`, `icon*.png?v=4`, `icon.svg?v=4` (`icon.svg?v=3` stays precached for the missing-picture thumbnail in `app.js`). The Opus polish raised `bubble.css` and `card-3d-viewer.css` to `?v=24`.
