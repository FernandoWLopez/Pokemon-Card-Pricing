# PokéVault Heavyweight V3 — Independent Audit Report

**Branch:** `gemini/heavyweight-v3`  
**Audit Date:** 2026-12-31  
**Fusion Config:** `ml/fusion_config.json` v`5.0.0`  
**Index Manifest:** `docs/data/index-manifest.json` v`2.0.0` (`22,127` cards)  
**Promoted Adapter:** `docs/data/adapter-weights.bin.gz` (`ADP2` v1, `(768, 256, 384)`, `376,937` bytes = `368.10 KiB` gz)  
**Overall Gate Verdict:** **PASS** (35 passed, 2 skipped [Node absent], 0 failed; zero CSS encroachment; zero held-out leakage; within Onyx disk guardrails)

---

## 1. Benchmark Progression (V1 → V2 → V3)

Strictly separated tracks — `real_wild` (`n=75` V1 / `n=256` V2–V3), `webcam_blur_gauntlet` (`n=100`), and `synthetic_stress` (`n=50`) are never mixed. All denominators are raw and unfiltered.

| Version / Round | Real-Wild Top-1 | Real-Wild Top-3 | Real-Wild Top-5 | Real-Wild Latency | Gauntlet Top-1 / Top-3 | Synth Top-1 | Real-Wild Multi-Card | Look-Alike Traps (Top-1 / Warn) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V1 R1 — Baseline** | 46/75 (61.3%) | 53/75 (70.7%) | 53/75 (70.7%) | 1,024 ms | — | 43/50 (86.0%) | 12/21 (57.1%) | 19/22 / 50.0% |
| **V1 R2 — Quad/Slab/OCR** | 68/75 (90.7%) | 71/75 (94.7%) | 71/75 (94.7%) | 963 ms | — | 47/50 (94.0%) | 14/21 (66.7%) | 20/22 / 81.8% |
| **V1 R3 — Orient/Twins** | 67/75 (89.3%) | 70/75 (93.3%) | 70/75 (93.3%) | 945 ms | — | 48/50 (96.0%) | 14/21 (66.7%) | 20/22 / 86.4% |
| **V1 R4 — Flip Guard** | 68/75 (90.7%) | 71/75 (94.7%) | 71/75 (94.7%) | 860 ms | 64/100 / 74/100† | 48/50 (96.0%) | 14/21 (66.7%) | 20/22 / 86.4% |
| **V2 R5 — 3-Domain Index** | 219/256 (85.55%) | 234/256 (91.41%) | 235/256 (91.80%) | 1,118 ms | 88/100 / 91/100 | 47/50 (94.0%) | 43/51 (84.31%) | 34/37 / 28 (75.68%) |
| **V2 R6 — Rank-128 Adapter** | 218/256 (85.16%) | 237/256 (92.58%) | 239/256 (93.36%) | 1,708 ms | 94/100 / 96/100 | 49/50 (98.0%) | 43/51 (84.31%) | 37/37 / 30 (81.08%) |
| **V2 R7 — Shipped V2** | 218/256 (85.16%) | 234/256 (91.41%) | 238/256 (92.97%) | 1,790 ms | 95/100 / 96/100 | 49/50 (98.0%) | 46/51 (90.20%) | 36/37 / 31 (83.78%) |
| *V2 R8 — Ablation (reverted)* | *218/256 (85.16%)* | *236/256 (92.19%)* | — | *2,514 ms* | *95/100* | — | *43/51 (84.31%)* | — |
| **V3 R9 — Initial V3 + r256** | 230/256 (89.84%) | 247/256 (96.48%) | 248/256 (96.88%) | 1,707 ms | 97/100 / — | — | 44/51 (86.27%) | — |
| **V3 R10 — Shipped V3** | **232/256 (90.62%)** | **246/256 (96.09%)** | **248/256 (96.88%)** | **1,517 ms** | **97/100 / 98/100** | **50/50 (100.0%)** | **47/51 (92.16%)** | **37/37 / 33 (89.19%)** |

†V1 R4 evaluated unmodified on the V2 100-case `webcam_blur_gauntlet` (recorded in `benchmarks/reports/v2_summary.json`).

### V3 Round 10 Sub-Track & Tag Verification
- **`real_wild_sharp` (n=81):** Top-1 `71/81` (`87.65%`), Top-3 `76/81` (`93.83%`), Top-5 `77/81` (`95.06%`).
- **`real_wild_blurry_hard` (n=175):** Top-1 `161/175` (`92.00%`), Top-3 `170/175` (`97.14%`), Top-5 `171/175` (`97.71%`).
- **`webcam_blur_gauntlet` (n=100, median latency `2,156.37 ms`):**
  - `webcam_320p`: `25/25` (`100%`)
  - `defocus_r4`: `20/20` (`100%`)
  - `defocus_r6`: `15/15` (`100%`)
  - `motion_blur`: `14/15` Top-1 (`93.33%`), `15/15` Top-3 (`100%`)
  - `bad_framing_glare`: `8/10` (`80.0%`)
  - `look_alike_blur`: `15/15` (`100%`)
  - `ringAligned=true`: `21/21` (`100%`); `ringAligned=false`: `76/79` (`96.20%`)
- **Verbatim Parity Check:** All shared fields in `docs/data/benchmark-summary.json` (Round 10, `updatedAt: 2026-12-31T05:38:35Z`) match `benchmarks/reports/v2_round_10.json` (`createdAt: 2026-12-31T05:38:34Z`) with **0 diffs** across `real_wild_all`, `real_wild_sharp`, `real_wild_blurry_hard`, `webcam_blur_gauntlet`, `byTag`, `bySubBucket`, `byRingAligned`, `multi_card`, and `look_alike_traps`.
- **History Preserved:** `docs/data/benchmark-summary.json` contains rounds `[1, 2, 3, 4, 5, 6, 7, 10]`; `benchmarks/reports/v2_summary.json` preserves `[4, 5, 6, 7, 8, 9, 10]`.

---

## 2. Live Browser WASM & Core Test Results

Command executed:
```bash
python -m pytest tests/test_core.py tests/test_e2e_playwright.py -v
```
Result: **`35 passed, 2 skipped, 0 failed in 116.96s`**

- **Skipped (expected):** `test_condition_guide_runtime_via_node` and `test_ocr_parser_js_module_when_present` skipped because `node` is not installed on this host. Both modules are verified live in Chromium via `test_condition_lab_standalone_and_modal` and `test_ocr_parser_vectors_in_browser`.
- **Browser binary note:** Playwright launched its bundled headless Chromium (`chromium-1248/chrome-win64/chrome.exe`, v`159.0.4402.78`), falling back cleanly after `channel="msedge"` was attempted in the fixture.
- **`test_core.py` (25 collected: 23 passed, 2 skipped):**
  - Promoted V3 adapter `ADP2` v1 verified: `(768, 256, 384)`, `376,937` bytes (`<= 500 KB`), all per-row scales, biases, and dequantized matrices finite and non-zero, exact EOF byte consumption.
  - `ml/fusion_config.json` version `"5.0.0"`, `v2.adapterEnabled === true`, `verifier.enabled === true`.
  - Required exports confirmed:
    - `ml/verifier.py`: `VERIFIER_CONFIG`, `verify_candidates`, `clear_verifier_cache`
    - `docs/js/card-verifier.js`: `VERIFIER_CONFIG`, `verifyCandidates`, `clearVerifierCache`
    - `ml/enhance.py`: `fuse_burst_frames`
    - `docs/js/image-enhance.js`: `fuseBurstFrames`
  - `docs/sw.js` precaches `./js/card-verifier.js` (`pokevault-static-v3`).
  - Zero forbidden endpoints (`api.pokemontcg.io`, stripped-comment JS `pokemontcg.io` / `tcgcsv.com`), zero `node_modules`, zero API keys.
- **`test_e2e_playwright.py` (12 collected: 12 passed):**
  - `getScannerStatus()` confirmed: `adapterRank === 256`, `fusionVersion === '5.0.0'`, `modelBackend === 'wasm'`, `hasBlurIndex === true`, `hasSpatialIndex === true`, `hasAdapter === true`, `count === 22127`.
  - `test_browser_wasm_dinov2_mew_ex_parity`: `rw_leo_03.jpg` resolved `sv03.5-205` (Mew ex) #1 on WASM q8 with sharp/visual/zVisual thresholds intact and zero ORT errors.
  - `test_v3_quad_hires_ocr_canvas_and_preview`: confirmed source `>= 260px` produces canonical `cropCanvas` (`245×342`), crisp `_ocrCanvas` (`490×684`), and decoded `previewDataUrl` (`490×684`); source `< 260px` leaves `_ocrCanvas` unset and preview at `245×342`.
  - `test_v3_burst_fusion_alignment_and_shake_fallback`: synthetic jittered frames `(0,0)`, `(2,-1)`, `(-1,2)` aligned and stacked (`framesUsed >= 2`) with bit-identical repeat determinism; large shake `(42,-38)` cleanly fell back to `framesUsed === 1` with rejected shaken frame and non-empty `fallbackReason`.
  - `test_v3_card_verifier_rw_gh_03_online_and_offline` (evidence in `tests/screenshots/v3_verifier_report.json`):
    - **Online (`assets.tcgdex.net` reachable):** `ran: true`, `weight: 0.24`, `countOk: 5`. On `rw_gh_03.jpg` (tilted Magmar `xy12-20`), the V3 rank-256 base pass narrowly placed `xy12-20` #1 (`0.71579`) ahead of `base1-36` (`0.71130`, margin `+0.00449`, with DINOv2 `visual` slightly favoring `base1-36` at `0.69826` vs `0.69522`). Online verification scored `xy12-20` at **`0.72914`** vs `base1-36` **`0.63704`**, widening the #1-over-#2 margin **5.7×** to **`+0.02551`** (`0.71899` vs `0.69348`).
    - **Offline (`assets.tcgdex.net` aborted):** `ran: true`, `weight: 0`, `countOk: 0`. Top-1 ID (`xy12-20`) and score (`0.71579`) remained bit-identical to `useVerifier: false`, proving strict no-op degradation with zero page errors.
  - `test_v2_blurry_gauntlet_live_browser_wasm`: all 3 live blurry gauntlet uploads (`gnt_wc_01.jpg` → `sm6-121`, `gnt_dr4_01.jpg` → `me03-067`, `gnt_dr6_01.jpg` → `swsh12-189`) hit **Top-1** in browser WASM, with automatic OCR skip + blur warning banner on both defocus shots and zero console/page/404 errors.
  - `test_full_pwa_navigation_scan_portfolio_and_condition` on **both `390×844` (mobile) and `1440×900` (desktop)**:
    - Zero console errors (`consoleErrors: []`), zero uncaught page errors (`pageErrors: []`), zero local 404s (`local404s: []`).
    - Zero horizontal overflow on all 4 tabs (`scan`, `portfolio`, `condition`, `settings`).
    - Explicit currency labels verified: `All prices in USD · TCGplayer Market`, `EU Cardmarket EUR shown separately for reference (@ 1.06)`, `$1.32 USD`, `€1 = $1.060 USD`.
    - All `CLAUDE.md` Section 3 DOM IDs and V3 camera hooks (`#nativeHdCameraInput` with `capture="environment"`, `#nativeHdCameraBtn`, `#cameraZoomWrap`, `#cameraZoomSlider`, `#cameraZoomValue`) present (`missingIds: []`).
    - Benchmarks tab renders `Round 1`..`Round 7`..`Round 10`, `90.6%` / `96.1%`, and `100.0%`; live fetched `data/benchmark-summary.json` verified `232/256` (`real_wild_all`), `97/100` (`webcam_blur_gauntlet`), and `50/50` (`synthetic_stress`).

---

## 3. Lane Ownership & Zero-Leakage Audit

- **CSS / Opus Lane Isolation:** `git diff main -- docs/css/` is **EMPTY** (0 bytes, 0 files touched). `docs/js/condition-guide.js` is untouched.
- **Exclusive Audit Lane Edits:** Only `tests/test_core.py`, `tests/test_e2e_playwright.py`, and `AUDIT_REPORT_V3.md` were edited/created in this wave.
- **Zero-Leakage Confirmation (`ml/adapter_v3_report.json` vs `benchmarks/held_out_ids.json`):**
  - `held_out_ids.json`: `394` IDs (`allBenchmarkIdsExcluded: 394`).
  - `trainValOverlap: 0`, `trainHeldOutOverlap: 0`, `valHeldOutOverlap: 0`.
  - `hashMod5Excluded: true`, `pocketCardsExcluded: true`.
  - Eligible physical pool: `15,664` (`10,000` train cards + `500` val cards; `trainGalleryNegatives: 15,164`).
  - Card-ID regex scan of `ml/adapter_v3_report.json` against `held_out_ids.json`: **0 overlaps**.
  - `ml/train_adapter_v3.py` explicitly references `held_out_ids` and `is_held_out_test_card`.

---

## 4. Onyx Disk Safety & Forbidden-Artifact Check

| Metric | Measured Value | Guardrail | Status |
| :--- | :---: | :---: | :---: |
| Host `C:` free space | `17.51 GiB` | Shared host safety | OK |
| `docs/data/` total size | `17.975 MiB` (`18.848 MB` decimal / `18,848,023 B`) | `<= 19.5 MB` | PASS |
| Est. git-tracked repo size | `21.722 MiB` (`22.777 MB` decimal / `22,777,028 B`) | `< 25 MB` | PASS |
| Workspace size (excl. `.git`) | `124.24 MiB` (`149.05 MiB` incl. `.git`) | `< 350 MB` | PASS |
| `node_modules/` present | `False` | Forbidden | PASS |
| PyTorch (`torch`) installed | `False` | Forbidden | PASS |
| Tracked `*.onnx` files | None (`ml/.cache/dinov2-small/onnx/model_quantized.onnx` is `.gitignore`d on line 9) | Forbidden in git | PASS |
| Hardcoded API keys in `docs/` | None | Forbidden | PASS |
| `pokemontcg.io` / browser `tcgcsv.com` calls | None (`docs/js/pricing.js:13` is a comment only) | Forbidden | PASS |

---

## 5. Honest Remaining Limitations

1. **Remaining `real_wild` failures (28/256):** `16` `ocr_miss`, `6` `wrong_artwork`, `2` `wrong_look_alike` in singles (plus `4/51` `wrong_artwork` across `real_wild` multi-card crops). Hardest tags remain `blurry` (`66.7%` Top-1, `n=15`), `low_res` (`72.2%`, `n=18`), and `hand_held` (`73.3%`, `n=15`).
2. **Remaining `webcam_blur_gauntlet` failures (3/100):** `1` `motion_blur` (`sv02-005`) and `2` severely clipped/dark/glared/sleeved shots (`swsh10-059`, `sv09-040` in `bad_framing_glare`, `8/10`).
3. **Stale `notes` string in benchmark JSONs:** Both `docs/data/benchmark-summary.json` and `benchmarks/reports/v2_summary.json` still retain an older Round 8 note reading `"so shipped engine uses Round 7 (fusion_config v4.1.0 + 188 KB contrastive adapter)."` despite Round 10 being promoted and active. (Not edited here to respect exclusive file ownership.)
4. **Benchmarks UI omits `webcam_blur_gauntlet` card:** `docs/js/app.js` renders `Real-World Wild Photos` (`90.6%` / `96.1%` / `96.9%`) and `Synthetic Stress Suite` (`100.0%`), plus `R1..R7, R10` progression, but does not yet render a dedicated `webcam_blur_gauntlet` (`97/100`) readout even though the JSON serves it.
5. **Minor Canvas2D performance warning:** Headless Chromium logs 1 non-error console warning recommending `willReadFrequently: true` on a canvas readback (does not affect accuracy or pass/fail).
6. **Verifier needs network for reprint refinement:** When offline, `card-verifier.js` safely acts as a strict no-op (`weight: 0`), so identical-artwork reprint/promo disambiguation offline still falls back to DINOv2 + adapter + OCR.
7. **Node.js not installed locally:** The 2 Node-bridged unit tests in `tests/test_core.py` skip locally and are covered via live Chromium instead.
8. **Low raw OCR serial exactness (`53/256` = `20.7%` on `real_wild`, `0%` on blurry gauntlet):** Overall accuracy stays high (`90.62%` / `97.0%`) because the visual/blur/spatial/verifier pipeline compensates, and blurry OCR is intentionally suppressed to prevent text-hallucination regressions.
