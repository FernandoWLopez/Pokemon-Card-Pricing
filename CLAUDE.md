# CLAUDE.md — Collaboration & Engineering Rules (`Pokemon-Card-Pricing`)

This repository is actively co-developed by **Claude Opus** (UI/UX lane) and **Gemini** (Vision / ML / Camera / Pricing / Data lane). **Read this file and `CONTRACTS.md` before making any edits.**

---

## 1. Branch & PR Workflow (Never Push Directly to `main`)

1. Start every session with:
   ```bash
   git fetch origin
   git pull --rebase origin main
   ```
2. Work on a namespaced feature branch:
   - **Claude Opus / UI-UX:** `opus/<short-topic>` or `ui/<short-topic>`
   - **Gemini / Vision-ML-Data:** `gemini/<short-topic>` or `ml/<short-topic>`
3. Open a Pull Request into `main`. **`CI — Core Tests & Contract Checks` (`test-core`) must pass green before merging.**
4. Never force-push `main`, and never rewrite another lane's active branch.

---

## 2. Strict Non-Overlapping File Ownership

| Owner / Lane | Exclusive Paths | Do NOT Edit |
| :--- | :--- | :--- |
| **Claude Opus (UI/UX Lane)** | `docs/css/*`, `docs/index.html` layout & visual markup, `docs/assets/*`, `docs/js/condition-guide.js`, `docs/js/specimen.js`, `docs/js/card-look.js`, `docs/js/intro.js`, `docs/js/bubble-ui.js`, `tools/*`, UI rendering markup/templates inside `docs/js/app.js` | `ml/*`, `benchmarks/*`, `scripts/*`, `docs/data/*`, `docs/js/scanner-engine.js`, `docs/js/quad-detector.js`, `docs/js/ocr-parser.js`, `docs/js/image-enhance.js`, `docs/js/card-verifier.js`, `docs/js/camera.js`, `docs/js/pricing.js`, `docs/js/portfolio.js`, `docs/js/storage.js`, `docs/js/deep-links.js` |
| **Gemini (Vision, ML, Camera, Pricing & Data Lane)** | `ml/*`, `benchmarks/*`, `scripts/*`, `docs/data/*`, `docs/js/scanner-engine.js`, `docs/js/quad-detector.js`, `docs/js/ocr-parser.js`, `docs/js/image-enhance.js`, `docs/js/card-verifier.js`, `docs/js/camera.js`, `docs/js/pricing.js`, `docs/js/portfolio.js`, `docs/js/storage.js`, `docs/js/deep-links.js` | `docs/css/*`, `docs/js/condition-guide.js`, `docs/js/specimen.js`, `docs/js/card-look.js`, `docs/js/intro.js`, `docs/js/bubble-ui.js`, `tools/*` (only add minimal unstyled functional hooks to `docs/index.html` / `docs/js/app.js` when required, documenting them below!) |
| **Shared Seam Files** | `docs/index.html`, `docs/js/app.js`, `CONTRACTS.md`, `CLAUDE.md`, `AGENTS.md`, `tests/*` | Preserve all DOM IDs, `data-*` hooks, and ES module export signatures! |

- **Never touch `docs/data/*.bin.gz` or `docs/data/*.json.gz` from a UI/UX branch** — Git cannot merge binary gzip diffs.

---

## 3. Preserved DOM Hooks Contract (`docs/index.html` ↔ `docs/js/app.js` & `camera.js`)

Claude Opus may completely redesign layout, colors, spacing, typography, cards, and animations in `docs/css/*` and `docs/index.html`, **as long as these IDs & `data-*` hooks stay intact** (or are coordinated via PR updating both `docs/index.html` and `docs/js/app.js`):

- **Opening animation:** `docs/js/intro.js` creates and removes its own `.intro` element. Keep its `<script>` first in `<body>`, before `.app-shell` (see `CONTRACTS.md`).
- **Big Bubble:** `bubbleRig` with `data-camera` (`idle` or `live`) and `data-starting`, set by `docs/js/app.js`. `.dock`, `.dock-bubble`, `sceneGrass` and `sceneMotes` are used by `docs/js/bubble-ui.js`. `<body>` carries `data-view` and `data-camera`, never `data-tab` (that marks menu buttons).
- **Navigation & Shell:** `mainStage`, `tab-scan`, `tab-portfolio`, `tab-condition`, `tab-settings`, `toastContainer`, `mobileEnginePill`, `mobileTotalChip`, `sidebarEngineCard`, `data-tab`, `data-header-total`, `data-portfolio-badge`, `data-queue-badge`, `data-engine-bar`, `data-engine-dot`, `data-engine-label`, `data-engine-short`, `data-engine-sub`
- **Scan & Camera:** `viewfinderStage`, `cameraVideo`, `ringOverlay`, `cardCutoutMask`, `ringStatusPill`, `ringMetricsBadge`, `cameraFallback`, `data-camera-fallback-msg`, `data-ring-state`, `startCameraHeroBtn`, `toggleCameraBtn`, `toggleCameraLabel`, `switchCameraBtn`, `torchBtn`, `shutterBtn`, `autoCaptureToggle`, `batchFileInput`, `dropZone`, `uploadTriggerBtn`, `heroUploadBtn`, `manualAddScanBtn`, `scanProcessingBanner`, `scanProcessingText`, `scanQueueSection`, `scanQueueList`, `queueCountPill`, `addAllHighConfBtn`, `clearQueueBtn`
  - *V3 Optional Capture Hooks (if added by Gemini lane):* `nativeHdCameraInput` (`capture="environment"`), `nativeHdCameraBtn`, `cameraZoomWrap`, `cameraZoomSlider`, `cameraZoomValue`
  - *V10 Optional Capture Confirmation Hook:* `captureConfirmBanner`
  - *V12 Optional Auto-Capture, Match Confirm & 3D Viewer Hooks:* `autoCaptureLabel`, `autoCaptureText`, `card3dModal`, `data-qaction="confirm-match|change-card|inspect-3d|inspect-photo"`, `data-pfaction="inspect-3d"`
  - *V5 Scan Review Refine Hooks (rendered inside identified `.review-card` items in `#scanQueueList`, each carrying `data-qid`):* `data-qaction="refine-serial"` (`<input type="text">`), `data-qaction="refine-finish"` (`<select>` with values `any`, `holofoil`, `reverseHolofoil`, `normal`, `firstEdition`, `fullArt`), `data-qaction="refine-apply"` (`<button>`), `data-qaction="refine-clear"` (`<button>`), plus styling containers `data-refine-bar` and `data-refine-status`. Preserve all existing `data-qaction` hooks (`dismiss`, `select-alt`, `override`, `gemini-rescue`, `run-fast-offline`, `change-finish`, `compare-cond`, `qty-dec`, `qty-inc`, `add-to-portfolio`).
  - *V5 Engine & Data Contract:* `docs/data/card-finishes.bin.gz` (1 byte/card finish availability bitmask, owned by Gemini lane), additive `suggestedFinish` on `identifyCard()`, and `refineCardMatch(scanResult, { serial, finish, setHint, topK })` in `docs/js/scanner-engine.js` (see `CONTRACTS.md`).
- **Portfolio:** `portfolioCurrencyBadge`, `portfolioCurrencyNote`, `portfolioKpiGrid`, `kpiMarket`, `kpiMarketSub`, `kpiCash`, `kpiCashSub`, `kpiCredit`, `kpiCreditSub`, `kpiCount`, `kpiCountSub`, `portfolioSparkline`, `portfolioPlatformPills`, `portfolioPresetPills`, `activePresetHint`, `portfolioBasisSelect`, `portfolioCondFilter`, `portfolioSearchInput`, `portfolioSortSelect`, `portfolioSortDirBtn`, `portfolioSpreadOnlyCheck`, `portfolioManualAddBtn`, `refreshAllPricesBtn`, `portfolioList`, `exportCsvBtn`, `exportJsonBtn`, `importJsonBtn`, `importJsonInput`
  - *V11 Optional Portfolio Layout Toggle:* `portfolioViewToggle` (`data-view-mode="list" | "grid"`)
- **Condition Lab:** `conditionLabContainer`
- **Benchmarks & Settings:** `benchmarksCard`, `benchmarksContent`, `reloadBenchmarksBtn`, `settingsEngineModeBadge`, `settingsIndexCount`, `settingsModelState`, `settingsFxRate`, `preloadModelBtn`, `preloadStatusText`, `settingsUseOcrCheck`, `settingsPlatformCheckboxes`, `conditionMultipliersEditor`, `resetMultipliersBtn`, `presetsEditor`, `resetPresetsBtn`, `justTcgKeyInput`, `toggleJustTcgVisBtn`, `saveJustTcgKeyBtn`, `clearJustTcgKeyBtn`, `geminiKeyInput`, `toggleGeminiVisBtn`, `saveGeminiKeyBtn`, `clearGeminiKeyBtn`, `clearPriceCacheBtn`, `clearSnapshotsBtn`, `resetAllDataBtn`
  - *V10 Optional Collapsible Settings Drawer Hooks (closed by default):* `settingsPricingDrawer`, `settingsKeysDrawer`, `settingsBenchmarksDrawer`
  - *V13 Optional Thermal-Cool & Battery Saver Hook:* `settingsEcoModeCheck`
  - *V14 Optional Live Stack-Scan HUD & Capture Sound Hooks:* `liveScanHud`, `settingsSoundCheck`
- **Search Modal:** `searchModal`, `searchModalTitle`, `searchModalSub`, `closeSearchModalBtn`, `catalogSearchInput`, `catalogSearchMeta`, `catalogSearchResults`, `directIdLookupBtn`

---

## 4. Non-Negotiable Technical Invariants

1. **Zero-build GitHub Pages PWA:** No `node_modules`, no bundler, pure ES6 modules in `docs/`.
2. **Relative paths only in `docs/`:** Always use `./`, `data/`, `assets/`, `css/`, `js/` — never root-relative `/data/...` (breaks on `/Pokemon-Card-Pricing/` subpath).
3. **Browser WASM `q8` only (never WebGPU `q8`):** `@huggingface/transformers@3.4.2` with `device: 'webgpu', dtype: 'q8'` corrupts DINOv2 embeddings (`cosine = -0.01`). Keep `device: 'wasm', dtype: 'q8'` (`cosine = 0.99035`).
4. **Free, CORS-safe endpoints only:** Never use `pokemontcg.io` (sunsetting March 2027) and never fetch `tcgcsv.com` directly from browser JS (`CORS: None`). Use TCGdex (`CORS: *`), `api.frankfurter.dev/v1/latest`, and static `docs/data/tcgcsv-fallback.json.gz`.
5. **Explicit Currency Clarity:** Always keep `USD` / `EUR` explicitly visible (`formatUsd` → `$XX.XX USD`, `formatEur` → `€XX.XX EUR`) and default to pure US TCGplayer Market USD.
6. **Secrets & Disk Safety:** Never commit API keys (JustTCG / Gemini stay in `localStorage` only), `ml/.cache/`, `*.onnx`, `benchmarks/raw_photos/`, `benchmarks/stress_images/`, or `tests/screenshots/`. Host `C:` shares disk with higher-priority projects (Onyx Capital Markets) — keep `docs/data/ <= 20 MB`, git-tracked repo `< 25 MB`, and never install multi-GB ML frameworks like PyTorch locally without explicit approval.
7. **Benchmark Honesty:** Never mix `synthetic_stress` or `webcam_blur_gauntlet` scores into `real_wild` metrics; never train on IDs in `benchmarks/held_out_ids.json`.

---

## 5. Verification Before Opening Any PR

```bash
python -m pytest tests/test_core.py -v
python -m pytest tests/test_e2e_playwright.py -v   # when touching UI, camera, or scanner JS
```
