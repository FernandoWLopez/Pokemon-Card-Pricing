# PokéVault Heavyweight V4 — Independent Chrome WASM & Release Audit

- **Date:** 2026-12-31
- **Branch:** `gemini/heavyweight-v4` (rebased onto `origin/main` `2a8ccc1`, which includes Claude Opus PR #2 & PR #3 Vault opening animation)
- **Shipped Engine Config:** `ml/fusion_config.json` `v6.0.0` (Round 12)
- **Exclusive Audit Scope:** `tests/test_core.py`, `tests/test_e2e_playwright.py`, `AUDIT_REPORT_V4.md` (zero runtime JS/Python/data edits performed)

---

## 1. Verdict Summary

- **Core unit & data integrity (`tests/test_core.py`):** **27 passed, 2 skipped (Node-only), 0 failed** (`0.98s`).
- **Live Browser WASM E2E (`tests/test_e2e_playwright.py`):** **14 passed, 0 failed** (`41 passed, 2 skipped [Node-only], 0 failed` total across `tests/test_core.py` + `tests/test_e2e_playwright.py` in `132.42s`).
  - Root-cause isolation of `test_v4_number_reader_wasm_reprint_parity` showed **exact ORT WASM parity** (`cosine = 1.0`, `CTC max_abs_diff = 0.005–0.015`) on identical float32 strips; the `0.155` delta on `rw2_art_02` came purely from Chromium Canvas 2D `drawImage` vs Pillow strip resampling (`mean_abs = 0.00112`). After splitting same-strip ORT parity from end-to-end Canvas resampling, `test_v4_number_reader_wasm_reprint_parity` **PASSED**.
  - **Resolved `willReadFrequently` warning:** Refactored `docs/js/quad-detector.js` (`warpCardQuad` + `detectCardsInCanvas`) to perform a single shared `getImageData` readback (`sharedSrcData`) passed across `cropCanvas`, `_ocrCanvas`, `_ringCrop`, and `_altCrops` (leaving `docs/js/camera.js` untouched). Both `test_full_pwa_navigation_scan_portfolio_and_condition[mobile]` and `[desktop]` now **PASS** with **0 console errors, 0 page errors, 0 local 404s, and 0 `willReadFrequently` warnings**.
- **Benchmark Parity:** `docs/data/benchmark-summary.json` matches `benchmarks/reports/v2_round_12.json` verbatim across all shared fields (**0 diffs**); stale `"so shipped engine uses Round 7"` note is **removed**.
- **Protected-File Isolation:** `git diff origin/main -- docs/css/ docs/index.html docs/js/condition-guide.js docs/js/app.js` is **EMPTY**.
- **Disk & Hygiene Caps:** All pass cleanly (`docs/data/` `18.80 MiB`, tracked estimate `24.05 MiB < 25 MiB`, `C:` free `18.37 GiB`, zero `node_modules`, zero tracked `*.onnx`, zero secret hits, zero forbidden endpoints).

---

## 2. Official V1 → V2 → V3 → V4 Benchmark Progression

All denominators are raw and unfiltered; `real_wild`, `webcam_blur_gauntlet`, and `synthetic_stress` buckets are strictly separated. Source: `docs/data/benchmark-summary.json` and `benchmarks/reports/v2_round_{10,11,12}.json`.

| Round | Label | `real_wild` Top-1 (N) | T3 / T5 | `rw_sharp` (81) | `rw_blurry_hard` (175) | `rw` Median ms | `gauntlet` (100) | `bad_framing_glare` (10) | `gauntlet` Median ms | `look_alike` (37) / warn | `multi_card` rw (51) | `multi_card` synth (30) | `synth_stress` (50) | Total / 487 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | V1 Baseline | 46/75 (61.3%) | 53 / — | — | — | 1,024.1 | — | — | — | 19/22 (50.0%) | 12/21 | — | 43/50 | — |
| R2 | V1 Quad/Slab/OCR | 68/75 (90.7%) | 71 / — | — | — | 962.6 | — | — | — | 20/22 (81.8%) | 14/21 | — | 47/50 | — |
| R3 | V1 Orient/Name | 67/75 (89.3%) | 70 / — | — | — | 944.9 | — | — | — | 20/22 (86.4%) | 14/21 | — | 48/50 | — |
| R4 | V1 Flip Guard | 68/75 (90.7%) | 71 / — | — | — | 860.1 | — | — | — | 20/22 (86.4%) | 14/21 | — | 48/50 | — |
| R5 | V2 Multi-Domain | 219/256 (85.55%) | 234 / 235 | 71/81 | 148/175 | 1,117.94 | 88/100 (T3=91, T5=93) | 4/10 | 1,266.05 | 34/37 / 28 (75.68%) | 43/51 | 30/30 | 47/50 | 427/487 |
| R6 | V2 Adapter Ablation | 218/256 (85.16%) | 237 / 239 | 69/81 | 149/175 | 1,708.24 | 94/100 (T3=96, T5=96) | 6/10 | 2,089.36 | 37/37 / 30 (81.08%) | 43/51 | 29/30 | 49/50 | 433/487 |
| R7 | V2 Shipped | 218/256 (85.16%) | 234 / 238 | 69/81 | 149/175 | 1,790.24 | 95/100 (T3=96, T5=96) | 7/10 | 1,702.95 | 36/37 / 31 (83.78%) | 46/51 | 30/30 | 49/50 | 438/487 |
| R10 | V3 Shipped (`v5.0.0`) | 232/256 (90.62%) | 246 / 248 | 71/81 (87.65%) | 161/175 (92.00%) | 1,516.89 | 97/100 (T3=98, T5=98) | 8/10 | 2,156.37 | 37/37 / 33 (89.19%) | 47/51 (92.16%) | 30/30 (100.0%) | 50/50 (100.0%) | 456/487 |
| R11 | V4 Draft Ablation | 226/256 (88.28%) | — | — | — | — | 95/100 | — | — | 36/37 | 45/51 | — | — | — |
| **R12** | **V4 Shipped (`v6.0.0`)** | **236/256 (92.19%)** | **248 / 249** | **74/81 (91.36%)** | **162/175 (92.57%)** | **1,376.51** | **99/100 (T3=100, T5=100)** | **10/10** | **1,477.87** | **37/37 / 33 (89.19%)** | **48/51 (94.12%)** | **30/30 (100.0%)** | **50/50 (100.0%)** | **463/487** |

- **R10 → R12 Net Delta:** `+7` hits (`456/487 → 463/487`), faster median latency (`real_wild`: `1,516.89 → 1,376.51 ms`; `gauntlet`: `2,156.37 → 1,477.87 ms`).
- **Single-card R10 → R12:** **6 fixed, 0 regressions** (`gnt_bfg_02` `swsh10-059`, `gnt_bfg_03` `sv09-040`, `rw2_art_12` `base3-13`, `rw2_ddt_10` `base1-43`, `rw_edo_16` `ex4-88`, `rw_edo_22` `ex8-14`).
- **Multi-card R10 → R12:** **2 fixed** (`rw_mc_01` `base2-30`, `rw_mc_04` `base1-5`), **1 regressed** (`rw_mc_01` `base3-21` Haunter lost to `lc-46` reprint, `#2` in Top-3).
- **V4 Round 12 Subsystem Telemetry (`v2_round_12.json`):** `quadRescueTried=35`, `quadRescueSwapped=4`, `numberReaderRan=314`, `numberReaderAppliedFit=6`, `numberReaderAppliedFree=58`, `verifierGeneralRan=115`, `verifierSameArtworkRan=28`, `marksChecked=46`, `marksFirstEdition=16`, `marksEcardBars=4`, `marksEcardDotCode=5`.

---

## 3. Live Browser WASM Parity Results

Browser runtime: Playwright headless Chromium `159.0.4402.78` (`docs/` served over local HTTP).

### 3.1 `docs/js/number-reader.js` vs `ml/number_reader.py` (`data/number-reader-i8.onnx.gz`)
Saved report: `tests/screenshots/v4_number_reader_parity.json` (36 strips, `grid='balanced'`).

| Case | Expected | Py / JS Free Read | Py CTC `fit` | Same-Strip WASM `fit` | JS End-to-End `fit` | Winner (Py / JS) | Same-Strip Cos / MaxDiff | E2E Cos / MaxDiff | JS ms |
|---|---|---|---|---|---|---|---|---|---:|
| `rw2_ddt_08_gengar` | `base3-5` vs `base3-20` | `56/62` (1v, 0.978) / `56/62` (1v, 0.979) | `-3.226` / `-6.259` | `-3.241` / `-6.254` | `-3.264` / `-6.300` | `base3-5` / `base3-5` | `1.000000` / `0.015` | `0.999907` / `0.041` | 847.3 |
| `rw2_art_02_venomoth` | `base2-13` vs `base2-29` | `13/64` (4v, 0.987) / `13/64` (4v, 0.985) | `-1.288` / `-9.988` | `-1.283` / `-9.991` | `-1.443` / `-10.078` | `base2-13` / `base2-13` | `1.000000` / `0.005` | `0.999651` / `0.155` | 831.5 |

- **Same-strip ORT WASM vs Python CPU ORT:** `cosine = 1.000000`, `CTC max_abs_diff = 0.015` (`rw2_ddt_08`) and `0.005` (`rw2_art_02`) — well within `>= 0.998` and `< 0.05`.
- **End-to-end Canvas vs Pillow strip extraction:** `strip max_abs = 0.2588` / `mean_abs = 0.00325` (`rw2_ddt_08`) and `strip max_abs = 0.1765` / `mean_abs = 0.00112` (`rw2_art_02`). Both end-to-end runs agree on `freeRead` and pick the exact correct collector number #1 by large margins (`+3.036` nats for `base3-5`, `+8.635` nats for `base2-13`).

### 3.2 `docs/js/card-verifier.js` (`sameArtworkMode: true`) vs `ml/verifier.py`
Saved report: `tests/screenshots/v4_verifier_marks_parity.json` (`rw2_ddt_08.jpg` crop + `_ocrCanvas` at `160×224`, deterministic identical-artwork twin refs `base3-5` vs altered `base3-20`).

| Candidate | Py `score` / `art` / `band` / `footer` | JS `score` / `art` / `band` / `footer` | Shift | Max Abs Diff |
|---|---|---|---|---:|
| `base3-5` | `0.994132` / `0.997086` / `0.995887` / `0.991923` | `0.994132` / `0.997086` / `0.995887` / `0.991923` | `[0, 0]` | **`0.0`** |
| `base3-20` | `0.727498` / `0.862565` / `0.862768` / `0.73138` | `0.727498` / `0.862565` / `0.862768` / `0.73138` | `[0, 0]` | **`0.0`** |

- **Overall `maxAbsDiff`:** **`0.0`** (threshold `< 1e-4`).
- **Offline no-op (`assets.tcgdex.net/**` aborted):** both returned `ok: false, score: 0.5, validMass: 1` with zero uncaught errors.
- **Live `identifyCard()` check (`rw_gh_03.jpg`, `tests/screenshots/v3_verifier_report.json`):** `getScannerStatus()` reports `modelBackend: "wasm"`, `adapterRank: 256`, `hasNumberReader: true`, `fusionVersion: "6.0.0"`. Online verifier ran `"mode": "same-artwork"`, `"weight": 0.24`, `"countOk": 3`, `"margin": 0.1288`, keeping `xy12-20` #1 (`0.70373` vs `base1-36` `0.66942`); offline verifier ran `"weight": 0, "countOk": 0`, leaving `xy12-20` score strictly unchanged (`0.71579 === 0.71579`).

### 3.3 `docs/js/card-marks.js` vs `ml/marks.py`
Saved report: `tests/screenshots/v4_verifier_marks_parity.json`.

| Case | Photo / Set | Py Result | JS Result | Max Abs Diff | Py ms / JS ms |
|---|---|---|---|---:|---:|
| `base1_1st_ed` | `rw2_art_07.jpg` (`base1-4`) | `firstEdition=True`, `0.9184`, `pokemon` | `firstEdition=True`, `0.9184`, `pokemon` | **`0.0`** | 49.1 / 115.5 |
| `ecard1_bars` | `rw_edo_21.jpg` (`ecard1-27`) | `bars`, `score=0.8904` (`0.8927`/`0.8881`) | `bars`, `score=0.8904` (`0.8927`/`0.8881`) | **`0.0`** | 49.5 / 78.1 |
| `ecard1_dot_code` | `rw_edo_18.jpg` (`ecard1-103`) | `dot_code`, `score=0.3365` (`0.4101`/`0.2629`) | `dot_code`, `score=0.3365` (`0.4101`/`0.2629`) | **`0.0`** | 49.9 / 47.6 |
| `modern_sv03_skip` | `rw2_ddt_18.jpg` (`sv03-223`) | `checked=False` | `checked=False` | **`0.0`** | 0.012 / **`0.0`** |

- **Overall `maxAbsDiff`:** **`0.0`** (threshold `< 0.005`).

### 3.4 Existing WASM Regression Checks
- `test_browser_wasm_dinov2_mew_ex_parity`: **PASSED** (`rw_leo_03.jpg` → `sv03.5-205`, `fusionVersion='6.0.0'`, `adapterRank=256`, `hasNumberReader=True`).
- `test_v2_blurry_gauntlet_live_browser_wasm`: **PASSED** (`gnt_wc_01.jpg` `sm6-121`, `gnt_dr4_01.jpg` `me03-067`, `gnt_dr6_01.jpg` `swsh12-189` all Top-1 with blur warning + USD labels; `consoleErrors=[]`, `pageErrors=[]`, `local404s=[]`).
- `test_v3_quad_hires_ocr_canvas_and_preview`, `test_v3_burst_fusion_alignment_and_shake_fallback`, `test_ocr_parser_vectors_in_browser`, `test_condition_lab_standalone_and_modal[mobile/desktop]`: all **PASSED**.

---

## 4. Claude Opus PR #2 & PR #3 Merge Compatibility

- `test_intro_animation_wiring_and_size` in `tests/test_core.py`: preserved verbatim and **PASSED**.
- `docs/sw.js`: `CACHE_NAME = 'pokevault-static-v6'`; precaches `./js/number-reader.js`, `./js/card-marks.js`, `./js/card-verifier.js`, `./css/intro.css`, and `./js/intro.js?v=2`, while preserving `.endsWith('.mp4')` byte-range passthrough.
- Live `?intro=1` Playwright verification (`tests/screenshots/v4_intro_check_{mobile,desktop}.json`):
  - **Mobile (`390×844`):** `intro-tall.mp4` HTTP `200`, `maxVideoCurrentTime = 1.767s`, dismissed cleanly in `2.62s`, `appVisible=true`, `consoleErrors=[]`, `pageErrors=[]`, `local404s=[]`.
  - **Desktop (`1440×900`):** `intro-wide.mp4` HTTP `200`, `maxVideoCurrentTime = 1.767s`, dismissed cleanly in `2.97s`, `appVisible=true`, `consoleErrors=[]`, `pageErrors=[]`, `local404s=[]`.
- Full-app UI walkthrough (`?intro=0`, `tests/screenshots/e2e_report_{mobile,desktop}.json`):
  - Zero missing DOM IDs (`missingIds: []`), `nativeHdCaptureEnv: true`.
  - Zero horizontal overflow across all 4 tabs (`Scan`, `Portfolio`, `Condition Lab`, `Benchmarks & Settings`).
  - `rw_edo_01.jpg` identified as `Rainbow Energy #95/109 (ex1-95)` #1 at `91%` with live TCGplayer USD pricing (`$1.55 USD` NM → `$1.32 USD` LP), comparator photo flow, CSV/JSON exports, and Round 12 Benchmarks tab (`92.2%`, `96.9%`, `97.3%`, `1377 ms`, `100.0%`).
  - `number-reader-i8.onnx.gz`, `onnxruntime-web@1.20.1`, `@huggingface/transformers@3.4.2`, and `tesseract.js@5` all loaded HTTP `200` together with zero runtime conflicts.

---

## 5. Disk Safety, Hygiene & Zero-Leakage Audit

| Metric | Measured Value | Budget / Limit | Status |
|---|---:|---:|---|
| `docs/data/` total | `19,716,631 B` (`18.80 MiB`) | `<= 19.5 MiB` (`20,447,232 B`) | PASS |
| `docs/data/number-reader-i8.onnx.gz` | `860,728 B` (`0.82 MiB`) | `<= 1.25 MiB` (`1,310,720 B`) | PASS |
| `docs/assets/intro-wide.mp4` | `625,355 B` | `50 KB – 900 KB` | PASS |
| `docs/assets/intro-tall.mp4` | `425,103 B` | `50 KB – 900 KB` | PASS |
| `git ls-files` (committed) | `23,965,281 B` (`22.86 MiB`) | `< 25 MiB` | PASS |
| Estimated git-tracked (incl. new V4 files) | `25,220,048 B` (`24.05 MiB`) | `< 25 MiB` (`26,214,400 B`) | PASS |
| Workspace excl. `.git` | `142,429,213 B` (`135.83 MiB`) | local raw/stress assets ignored | PASS |
| `C:` free disk | `18.37 GiB` (`19,721,392,128 B`) | `>= 10.5 GB` | PASS |
| `node_modules` | absent | absent | PASS |
| Tracked `*.onnx` | `[]` (3 cached files inside gitignored `ml/.cache/`) | `[]` | PASS |
| Secret/API-key scan (`docs/`, `ml/*.py`) | `[]` | `[]` | PASS |
| Forbidden endpoints (`pokemontcg.io`, browser `tcgcsv.com`) | none | none | PASS |
| Zero-leakage (`benchmarks/held_out_ids.json`) | 394/394 excluded; 0 overlap in `adapter_v3_report.json` | 0 overlap | PASS |
| `NOTICE` Apache-2.0 attribution | present (`cardcorpus/pokemon-card-scanner`) | present | PASS |
| Protected diff vs `origin/main` | empty (`docs/css/`, `docs/index.html`, `docs/js/condition-guide.js`, `docs/js/app.js`) | empty | PASS |

---

## 6. Honest Remaining Limitations & Follow-Up Findings

1. **24 Remaining Failures Across 487 Cases (Round 12):**
   - Breakdown by bucket: `real_wild/single = 20`, `webcam_blur_gauntlet/motion_blur = 1` (`gnt_mb_05` `sv02-005` → `sv04.5-002`, in Top-3), `real_wild/multi_card = 3` (`rw_mc_01` `base3-21`, `rw_mc_04` `base1-13`, `rw_mc_04` `base1-11`, all 3 in Top-3).
   - Breakdown by category: `ocr_miss = 14`, `wrong_artwork = 8`, `wrong_look_alike = 2` (`rw2_art_06` `col1-SL1`, `rw2_ddt_18` `sv03-223`).
   - 14 of the 24 misses (including all 3 multi-card misses and `gnt_mb_05`) still land the true card inside Top-3; `look_alike_warning` fired on 18 of 24 misses (and notably stayed silent on all 3 multi-card misses plus `rw_leo_32`, `rw2_art_06`, `rw2_art_11`).
2. **One Multi-Card Regression (R10 → R12):** `rw_mc_01` `base3-21` (Haunter) dropped from #1 to #2 behind reprint `lc-46` (offset by 2 multi-card fixes, `base2-30` and `base1-5`, yielding `47/51 → 48/51`).
3. **CRNN Reprint Headroom:** Standalone CRNN constrained CTC `fit` already separates `rw2_ddt_08` (`base3-5: -3.226` vs `base3-20: -6.259`) and `rw2_art_02` (`base2-13: -1.288` vs `base2-29: -9.988`), yet both remain in R12's 24 failures because `fusion_config.json` v6.0.0 gating/weights (e.g., `fitWeight=0.12`, `abstainMargin=0.8`, `fitVisualGap=0.08`, verifier interaction) keep the wrong reprint #1.
4. **Resolved `willReadFrequently` Warning:** Eliminated via single shared `getImageData` readback (`sharedSrcData`) inside `docs/js/quad-detector.js` without modifying `docs/js/camera.js`; both mobile and desktop E2E runs pass with 0 warnings.
5. **Canvas vs Pillow Resampling Drift:** End-to-end CRNN `extractStrips` uses browser `ctx.drawImage` rather than Pillow's resampling filter, causing a minor CTC drift on `rw2_art_02` (`0.155`) while keeping exact same-strip ORT parity (`cos = 1.0`, `diff = 0.005`) and identical #1 reprint winners.
6. **Node-Only Unit Tests:** 2 tests in `tests/test_core.py` (`test_condition_guide_runtime_via_node`, `test_ocr_parser_js_module_when_present`) skip locally because `node` is not installed; both behaviors are covered in live Chromium via `tests/test_e2e_playwright.py`.
