# Independent Adversarial Audit Report — PokéVault (Pokémon Card Scanner & Portfolio PWA)

**Audit Date:** 2026-12-30  
**Auditor Role:** Condition Lab & QA Auditor (independent read-only audit of Vision/Index, Benchmarks, and PWA lanes)  
**Overall Verdict:** **CONFIRMED — RELEASE-READY** *(both release-blocking bugs caught during initial Wave 3 E2E were fixed and independently re-verified in real Chrome at `390×844` and `1440×900`)*

> [!NOTE]
> **Audit Value-Add (Fixed Before Sign-Off):** Initial live Chrome E2E caught two real bugs that Python-only benchmarks could not see:
> 1. **CRITICAL (FIXED):** `device: 'webgpu', dtype: 'q8'` in `@huggingface/transformers@3.4.2` corrupted DINOv2 embeddings (`cosine = -0.01062` vs Python CPU ORT). Locked to `device: 'wasm', dtype: 'q8'` (**`cosine = 0.99035`**, 0 ORT console errors).
> 2. **HIGH (FIXED):** Mobile `390×844` Benchmarks & Settings tab overflowed horizontally (`scrollWidth = 694 > 390`). Fixed via `minmax(0, 1fr)` on `.settings-grid`, `min-width: 0; max-width: 100%` on `.settings-card`, and `max-width: 100%` on `.bench-table-wrap` (**`scrollWidth = 390 === innerWidth`**).

---

## 1. Verdict Summary Matrix

| Area | Verdict | Evidence / Key Metric |
|---|---|---|
| Core Unit & Contract Suite (`tests/test_core.py`) | **CONFIRMED** | **21 passed, 2 skipped (`node` unavailable), 0 failed** in `0.62s` (all 12 OCR serial vectors also verified live in Chrome: **12/12 PASS**) |
| Binary Index Integrity (`docs/data/*.gz`) | **CONFIRMED** | `22,127` cards, `dim=384`, `phashBytesPerCard=28`, finite decoded floats, L2 norm median `≈ 1.0`, non-degenerate dHash/RGB variance, `docs/data/` = **7.38 MB** (< 15 MB) |
| TCGCSV Fallback (`tcgcsv-fallback.json.gz`) | **CONFIRMED** | `1.21 MB`, valid `name\|localId` keys, **Zekrom BW38** promo lookup verified with positive prices |
| Benchmark Separation & Round 1→4 Parity | **CONFIRMED** | `ground_truth.json` (144 entries), **0 missing files**, **0 duplicate SHA-256 hashes**, strict `real_wild` vs `synthetic_stress` separation, exact numeric match between `round_1..4.json` and `benchmark-summary.json` |
| Python Benchmark Accuracy (Round 4) | **CONFIRMED (with excluded-item caveat)** | `real_wild` single: **68/75 (90.7%)** Top-1, **71/75 (94.7%)** Top-3; incl. 5 TCGdex-unindexed `excluded: true` singles = `68/80 (85.0%)`. `real_wild` multi: **14/21 (66.7%)** recall/prec (`21/21` cropped). `synthetic_stress` single: **48/50 (96.0%)** Top-1, **49/50 (98.0%)** Top-3; look-alike Top-1 **20/22 (90.9%)**, warning **19/22 (86.4%)**; multi **28/30 (93.3%)**. |
| Live Browser Scanner Parity (`scanner-engine.js`) | **CONFIRMED (FIXED)** | Switched to `device: 'wasm', dtype: 'q8'` → **`cosine = 0.99035`** vs Python CPU ORT; **`rw_edo_01.jpg` (`ex1-95` Rainbow Energy)** resolves **#1 (`65%`, `1032ms` desktop / `1140ms` mobile, 0 errors)**; **`rw_leo_03.jpg` (`sv03.5-205` Mew ex)** resolves **#1 (`visual > 0.77`) w/o OCR & Top-3 w/ OCR**. |
| Mobile Responsive Layout (`390×844`) | **CONFIRMED (FIXED)** | **0 horizontal overflow** across ALL 4 tabs (Scan, Portfolio, Condition Lab, Benchmarks & Settings: **`scrollWidth = 390 === innerWidth = 390`**). |
| Condition Lab & Comparator Modal | **CONFIRMED** | Both standalone (`390×844`, `1440×900`) and integrated PWA pass all tier clicks, Front/Back/Both toggle, hotspot pins, 3× SVG circular loupe, photo zoom/reticle, Defect Checklist Wizard (incl. 3×LP→MP stacking rule), and `Apply LP` callback. |
| Portfolio Math, Presets & Exports | **CONFIRMED** | Live `Rainbow Energy` (`ex1-95`) `Normal`, NM `$1.30` → LP `85%` = `$1.10`, LGS Cash `60%` = `$0.66`, Store Credit `75%` = `$0.83`, Online Net `87% - $1.25` = `$0.00`, Tiered Wholesaler `<$5: 40%` = `$0.44`. CSV & JSON backup downloads verified in Chrome. |
| Disk Footprint & Zero-Cost Guardrails | **CONFIRMED** | `docs/data/` **7.38 MB** (<15 MB), est. git-tracked **8.40 MB** (<25 MB), total workspace **62.95 MB** (<250 MB), `C:` free **24.20 GB**. Zero `pokemontcg.io` URLs, zero `tcgcsv.com` in `docs/`, zero API keys, zero `node_modules`. |

---

## 2. Detailed Findings & Exact Root Causes

### BUG #1 — CRITICAL (FIXED & RE-VERIFIED): WebGPU `q8` Corrupted DINOv2 Embeddings in Browser
- **Location:** `docs/js/scanner-engine.js` lines 428–457 (`loadDinov2ModelBackground()`)
- **Observed Behavior:** Uploading a real wild photo (`benchmarks/raw_photos/rw_leo_03.jpg`, ground truth **`sv03.5-205` Mew ex**) into the live PWA returned **`Dwebble #011/182` (`24% match`, `3469ms · dinov2+phash+ocr`)** on desktop Chrome and `4484ms` on mobile viewport.
- **Controlled A/B Reproduction (exact same canonical PNG crop fed to Python, Browser WebGPU `q8`, and Browser WASM `q8`):**

| Runtime | Backend / Dtype | Output Shape | Raw `[CLS]` Norm | First 4 Normalized Dims | Cosine vs Python | Top-1 Match (`useOcr=false`) |
|---|---|---|---:|---|---:|---|
| Python (`ml/recognizer.py`) | CPU `onnxruntime` / `model_quantized.onnx` | `[1, 257, 384]` | — | `[-0.05753, 0.00044, -0.02558, 0.08277]` | `1.00000` | **`sv03.5-205` Mew ex (`visual=0.7793`, `score=0.7272` w/ OCR)** |
| Chrome `@huggingface/transformers@3.4.2` | `device: 'webgpu'`, `dtype: 'q8'` | `[1, 257, 384]` | `48.3623` | `[-0.06674, -0.06742, -0.02703, 0.00535]` | **`-0.01062`** | **`swsh3.5-63` Rotom Bike (`visual=0.1344`)** ❌ |
| Chrome `@huggingface/transformers@3.4.2` | `device: 'wasm'`, `dtype: 'q8'` | `[1, 257, 384]` | `45.7040` | `[-0.05584, -0.00174, -0.02821, 0.07731]` | **`0.99035`** | **Exact parity with Python** ✅ |

- **Console Error Side-Effect:** WebGPU `q8` also emits two `[W:onnxruntime:, session_state.cc:1263/1265 VerifyEachNodeIsAssignedToAnEp]` warnings via `console.error`, failing strict zero-console-error checks.
- **Recommended Fix:** In `docs/js/scanner-engine.js`, **do not use `device: 'webgpu'` with `dtype: 'q8'`** — default directly to `device: 'wasm', dtype: 'q8'` (which also keeps the model download compact at `q8` and guarantees `0.99035` parity with `ml/build_index.py`). Re-run `tests/test_e2e_playwright.py` afterward to verify **`rw_leo_03.jpg` identifies `Mew ex (sv03.5-205)` #1 live in Chrome**.

### BUG #2 — HIGH (FIXED & RE-VERIFIED): Horizontal Overflow on Mobile `390×844` Benchmarks & Settings Tab
- **Location:** `docs/css/styles.css` lines 1697–1718 (`.settings-grid`, `.settings-card`) and line 1966 (`.bench-table-wrap`).
- **Observed Behavior:** `document.documentElement.scrollWidth === 694` vs `window.innerWidth === 390` (+304 px overflow). Offending elements: `.panel-card.settings-card` (`width: 680px`), `#benchmarksCard` (`width: 680px`), `.engine-stats-row` (`width: 642px`).
- **Root Cause:** `.settings-grid` uses `grid-template-columns: 1fr` (which in CSS Grid computes to `minmax(auto, 1fr)`), so `.bench-table { min-width: 640px }` expands the grid track to `680px` instead of scrolling inside `.bench-table-wrap`.
- **Recommended Fix:**
  - `.settings-grid { grid-template-columns: minmax(0, 1fr); }` (and `repeat(2, minmax(0, 1fr))` inside `@media (min-width: 960px)`).
  - `.settings-card { min-width: 0; max-width: 100%; }`
  - `.bench-table-wrap { max-width: 100%; }`

### Minor Observations (Non-Blocking UX / Hygiene)
1. **KPI Card #2 Label Clarity:** On Portfolio tab, clicking `Online Net` or `Tiered Wholesaler` updates the preset hint text and card-row payout column accurately (`$0.00` / `$0.05`), while KPI card #2 (`CASH PAYOUT`) stays pinned to `LGS Cash · 60%` (`$0.08`) and KPI #3 stays pinned to `LGS Store Credit · 75%` (`$0.10`). Mathematically correct, though relabeling or dynamically showing the active preset payout KPI would reduce ambiguity.
2. **Canvas2D Warning:** Benign console warning `Canvas2D: Multiple readback operations using getImageData are faster with the willReadFrequently attribute set to true` (add `{ willReadFrequently: true }` where missed).
3. **Node.js Absence:** `node` is not installed locally, so 2 `test_core.py` Node-bridge tests skipped; `tests/test_e2e_playwright.py` compensated by running `test_ocr_parser_vectors_in_browser` live in Chrome (all **12/12** vectors passed).
4. **TCGdex v2 API `image: null` Gaps:** Five visually verified English wild photos are excluded (`rw_excl_01`–`rw_excl_05`) because TCGdex v2 returns `image: null` / 404: `swsh12.5gg-GG05`, `svp-085`, `smp-SM241`, `sm3.5-78`, `sm3.5-25`. See honest denominators in Section 3.
5. **Pre-existing `tmp/` Directory:** `tmp/` contains `0.40 MB` (gitignored).
6. **Remaining Limitation — Browser Tesseract.js OCR vs Desktop WinRT OCR:** While DINOv2 visual embeddings now match Python at `cosine = 0.99035`, in-browser **Tesseract.js** reads stylized metallic card titles slightly noisier than Windows WinRT OCR. Example observed on `rw_leo_03.jpg` (`sv03.5-205` Mew ex): visual-only (`useOcr: false`) ranks **`sv03.5-205` #1 (`0.775`)**; when `useOcr: true` runs under `maxCards: 9`, Tesseract.js returned `rawName: "| pal CNC Weg"` with missed serial, nudging `sm3-151` (`0.7001`) ahead of `sv03.5-205` (`0.6999`) by `0.0002` — whereas **`rw_edo_01.jpg` (`ex1-95` Rainbow Energy)** and **`rw_leo_01.jpg` (`bw1-26` Reshiram)** resolve **#1 exact** with OCR enabled in real Chrome. Real-world browser Top-1 accuracy may trail Python WinRT's `90.7%` slightly on stylized foil headers; adding a stronger OCR gibberish/entropy filter is a nice future optimization.
7. **Known Hard Miss Sample:** `rw_leo_02.jpg` (`swshp-SWSH121` Marnie promo, heavy full-art glare) missed in both `noOcr` and `wOcr` browser checks (`sm12-230` Lillie's Full Force).

---

## 3. Independent Benchmark Audit (`ground_truth.json` vs `round_1..4.json` vs `benchmark-summary.json`)

- **Ground Truth Integrity:**
  - Total entries: **144** (`real_wild`: 79 active [75 single + 4 multi containing 21 labeled cards] + **5 excluded**; `synthetic_stress`: 60 active [50 single + 10 multi containing 30 labeled cards]).
  - Missing files on disk: **0**
  - Duplicate SHA-256 image hashes: **0**
  - Strict separation verified across `ground_truth.json`, `round_1..4.json`, and `docs/data/benchmark-summary.json` (synthetic cases never leak into `real_wild`).
- **Round-by-Round Verified Match (`round_N.json` == `benchmark-summary.json`):**

| Round | `real_wild` Single Top-1 | `real_wild` Single Top-3 | `real_wild` Median Latency | `real_wild` Multi Recall/Prec | `synthetic_stress` Single Top-1 | `synthetic_stress` Top-3 | Look-Alike Top-1 | Look-Alike Warn | `synthetic_stress` Multi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 — Baseline | 46/75 (61.3%) | 53/75 (70.7%) | 1024.10 ms | 12/21 (57.1%) | 43/50 (86.0%) | 46/50 (92.0%) | 19/22 (86.4%) | 11/22 (50.0%) | 28/30 (93.3%) |
| R2 — Quad/Slab/Binder/OCR | 68/75 (90.7%) | 71/75 (94.7%) | 962.60 ms | 14/21 (66.7%) | 47/50 (94.0%) | 49/50 (98.0%) | 20/22 (90.9%) | 18/22 (81.8%) | 28/30 (93.3%) |
| R3 — Orientation/Twin Warn | 67/75 (89.3%) | 70/75 (93.3%) | 944.91 ms | 14/21 (66.7%) | 48/50 (96.0%) | 49/50 (98.0%) | 20/22 (90.9%) | 19/22 (86.4%) | 28/30 (93.3%) |
| **R4 — Upright OCR Flip Guard** | **68/75 (90.7%)** | **71/75 (94.7%)** | **860.11 ms** | **14/21 (66.7%)** | **48/50 (96.0%)** | **49/50 (98.0%)** | **20/22 (90.9%)** | **19/22 (86.4%)** | **28/30 (93.3%)** |

- **Raw Denominator Transparency:** Including the 5 unindexed TCGdex-missing English wild singles (`rw_excl_01`–`rw_excl_05`) in the denominator yields **68/80 = 85.0%** effective real-world single-card Top-1 coverage against TCGdex v2.
- **Round 4 Failure Records (18 total):** `real_wild`: 7 single-card misses (`ecard3-6`, `ex4-88`, `ex8-14`, `ex1-93`, `lc-99`, `sm9-161`, `xy12-20`) + 7 multi-card misses (`base3-29`, `base2-30`, `base3-26`, `base3-23`, `base1-13`, `base1-11`, `base1-5` — all from the dense 12-card binder photo, while crop recall remained `21/21 = 100%`). `synthetic_stress`: 2 single-card misses (incl. `bw1-114`) + 2 multi-card misses.

---

## 4. Disk Footprint & Guardrails Audit

| Guardrail | Limit | Measured | Status |
|---|---:|---:|---|
| `docs/data/` total size | < 15.00 MB | **7.38 MB** | **PASS** |
| Est. git-tracked repo size | < 25.00 MB | **8.40 MB** | **PASS** |
| Total workspace size (incl. caches/photos) | < 250.00 MB | **62.95 MB** | **PASS** |
| `ml/.cache/` (gitignored) | — | 28.39 MB | OK |
| `benchmarks/` (incl. gitignored `raw_photos/` + `stress_images/`) | — | 25.43 MB | OK |
| `tmp/` | — | 0.40 MB | OK |
| `C:` free disk space | — | **24.20 GB** | **PASS** |
| `pokemontcg.io` URLs in `docs/` | 0 | **0** | **PASS** |
| `tcgcsv.com` URLs in `docs/` | 0 | **0** | **PASS** |
| Hardcoded API key/token patterns repo-wide | 0 | **0** | **PASS** |
| `node_modules/` present | None | **Absent** | **PASS** |

*Largest tracked files (>0.5 MB):* `docs/data/embeddings-int8.bin.gz` (5.64 MB), `docs/data/tcgcsv-fallback.json.gz` (1.21 MB), `docs/data/phash-index.bin.gz` (0.58 MB).

---

## 5. Browser Runtime & CDN / WASM Observation Log

- `DecompressionStream('gzip')`: **Supported (`true`)**, successfully decompressed `cards-meta.json.gz`, `embeddings-int8.bin.gz`, and `phash-index.bin.gz` to **`22,127`** cards; `phash-ready` fired immediately before DINOv2 finished downloading.
- External CDN calls (all **HTTP 200** / normal HuggingFace 302/307 redirects, zero blocks or CORS errors):
  - `cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.2/dist/transformers.min.js` (`200`)
  - `huggingface.co/onnx-community/dinov2-small/resolve/main/onnx/model_quantized.onnx` (`302` → `200` HF CDN)
  - `cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.2/dist/ort-wasm-simd-threaded.jsep.{mjs,wasm}` (`200`)
  - `cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.esm.min.js` + `eng.traineddata.gz` (`200`)
- Live APIs observed: TCGdex Live pricing (`TCGdex Live` badge populated `Normal` & `Reverse Holo` finishes accurately) and Frankfurter EUR→USD FX (`$1.060`).
- Local HTTP 4xx/5xx responses: **0**. Uncaught page errors: **0**.

---

## 6. Visual Screenshots Inspected (`read_file`)

- **Condition Lab (Wave 1 + Fixes):** `mobile-condition-hp-back.png`, `mobile-condition-loupe.png`, `desktop-condition-dmg.png`, `desktop-comparator-modal.png`
  - *Wave 1 fixes already applied & verified:* `[hidden]` override on `.cl-photo-card`, organic jagged white edge chipping on HP/DMG specimens, compact above-the-fold modal layout, pin repositioning clear of HP orb & pinhole, `white-space: nowrap` on `3× LOUPE` pill.
- **Full Integrated PWA (Wave 3 — Post-Fix Re-Verification):** `pwa-desktop-scan-review.png` (`Rainbow Energy #95/109`, `65%`, `1032ms · dinov2+phash+ocr`, `DINOv2-small ready (WASM)`), `pwa-mobile-scan-review.png` (`1140ms`, clean single-column layout), `pwa-desktop-comparator.png`, `pwa-mobile-comparator.png`, `pwa-desktop-portfolio.png`, `pwa-mobile-portfolio.png`, `pwa-desktop-benchmarks.png`, **`pwa-mobile-benchmarks.png` (`scrollWidth = 390 === innerWidth`, clean stacked wild vs synthetic cards)**, `pwa-desktop-condition-dmg.png`, `pwa-mobile-condition-dmg.png`.
- **Visual Verdict:** Zero clipping, zero overlap, zero horizontal overflow, sharp contrast, crisp Look-Alike warning banners, accurate pricing/multiplier badges, and clean bottom navigation on `390×844`.

---

## 7. Test Execution Commands & Exact Results

### Pre-Fix Audit Run (Caught Both Release Blockers)
- `python -m pytest tests/test_core.py -v --tb=short` → `21 passed, 2 skipped in 0.62s`
- `python -m pytest tests/test_e2e_playwright.py -v --tb=short` → `3 passed, 2 failed in 42.91s` (BUG #1 WebGPU ORT errors + BUG #2 mobile overflow `694 > 390`)

### Post-Fix Final Verification Run (`2026-12-30`)
- `python -m pytest tests/test_core.py tests/test_e2e_playwright.py -v --tb=short` → **`27 passed, 2 skipped in 44.31s` (exit code `0`)**
  - `test_core.py`: **21 passed, 2 skipped (`node` unavailable), 0 failed**
  - `test_condition_lab_standalone_and_modal[mobile & desktop]`: **2 passed**
  - `test_ocr_parser_vectors_in_browser`: **passed (12/12 vectors live in Chrome)**
  - `test_browser_wasm_dinov2_mew_ex_parity`: **passed** (`modelBackend == "wasm"`, `sv03.5-205` #1 w/o OCR `visual > 0.75`, `sv03.5-205` in OCR Top-3, 0 ORT console errors)
  - `test_full_pwa_navigation_scan_portfolio_and_condition[mobile & desktop]`: **2 passed** (`consoleErrors: []`, `pageErrors: []`, `local404s: []`, `Rainbow Energy ex1-95` #1, Condition Comparator `Apply LP`, Portfolio KPIs + 4 presets, CSV/JSON downloads, Condition Lab, Benchmarks Round 1→4, **`390 === 390` zero overflow on all 4 tabs**)
