# Independent Adversarial Audit Report — PokéVault V2

**Audit Date:** 2026-12-31  
**Auditor Role:** Condition Lab & QA Auditor (independent verification of Vision V2, Residual Adapter, Benchmarks V2, and Mobile/Desktop PWA)  
**Overall Verdict:** **CONFIRMED — RELEASE-READY** *(with 1 non-blocking host-disk flag: `C:` free is `15.98 GB` vs `> 20 GB` target; all code, index, zero-leakage, browser WASM V2, currency clarity, mobile overflow, and accuracy checks pass)*

---

## 1. Verdict Summary Matrix

| Area | Verdict | Evidence / Key Metric |
|---|---|---|
| Core Unit, V2 Binary & Contract Suite (`tests/test_core.py`) | **CONFIRMED** | **21 passed, 2 skipped (`node` unavailable), 0 failed**. Covers V2 `index-manifest.json` (`2.0.0`, `22,127` rows), `embeddings-int8.bin.gz`, `embeddings-blur-int8.bin.gz`, `spatial-layout-int8.bin.gz` (`366`-D), `phash-index.bin.gz`, `adapter-weights.bin.gz` (`ADP2`, `188.3 KiB` / `192,846 B`), `tcgcsv-fallback.json.gz`, `run_card_ocr(is_blurry=True)` skip, USD defaults, and forbidden endpoints. |
| Zero Train/Test Leakage (`ml/train_adapter.py`) | **CONFIRMED** | **`held_out_ids.json` = 394 unique IDs** — `0` missing IDs across `ground_truth.json` (135 IDs), `ground_truth_v2.json` (394 IDs), and `gauntlet_manifest.json` (100 IDs). Positive training rows AND full-gallery InfoNCE negatives exclude all `held_out_ids`, all benchmark manifests, `md5(cid)[:8] % 5 == 0`, and `/tcgp/` Pocket cards. |
| Live Browser WASM V2 (`scanner-engine.js`) | **CONFIRMED** | Verified `modelBackend === "wasm"`, `hasBlurIndex === true`, `hasSpatialIndex === true`, `hasAdapter === true`. **0 ORT console errors, 0 page errors, 0 local 404s.** |
| Blurry/Bad-Camera Live Browser Gauntlet Test | **CONFIRMED** | **3 / 3 (100%) Top-1** in real Chrome WASM V2: `gnt_wc_01.jpg` (`webcam_320p`) → **Naganadel GX `sm6-121` #1 (`75%`)**; `gnt_dr4_01.jpg` (`defocus_r4`) → **Furfrou `me03-067` #1 (`85%`)**; `gnt_dr6_01.jpg` (`defocus_r6`) → **Candice `swsh12-189` #1 (`96%`)**. Blur warning banner + `OCR Skipped (Blurry)` rendered on both defocus uploads. |
| Currency Clarity & USD Defaults | **CONFIRMED** | `DEFAULT_SETTINGS.activePlatforms` defaults strictly to `tcgplayerMarket: true` (all others `false`). Explicit `$XX.XX USD` labels on Scan Review & Portfolio, `Source: TCGplayer Market (USD) · ... · EU ref: €XX.XX EUR (≈ $XX.XX USD @ 1.06)`, and **`All prices in USD · TCGplayer Market`** badge on Portfolio tab. |
| Mobile Responsive Layout (`390×844`) | **CONFIRMED** | **0 horizontal overflow (`scrollWidth === 390`)** across all 4 tabs (Scan, Portfolio, Condition Lab, Benchmarks & Settings). |
| Benchmark Separation & Round 1→7 Parity | **CONFIRMED** | `real_wild`, `synthetic_stress`, and `webcam_blur_gauntlet` strictly separated; exact numeric parity between `benchmarks/reports/v2_round_5..7.json` and `docs/data/benchmark-summary.json`. |
| Repo & Disk Guardrails | **CONFIRMED (1 host-disk flag)** | `docs/data/` = **17.79 MB** (< 20 MB), `git ls-files` = **8.55 MiB** (est. working-tree tracked excl. `.git` = **20.69 MiB / 21.69 MB** < 25 MB), total workspace = **122.56 MB** (< 350 MB). **FLAG:** `C:` free = **15.98 GB** (below `20 GB` target; down from `24.20 GB` during V1 — outside-repo or system growth accounts for ~8.1 GB of the 8.22 GB drop, since this workspace only grew +59.6 MB). |

---

## 2. Before (V1) vs After (V2) — Apples-to-Apples Accuracy Table

| Benchmark Track | V1 Baseline (`v2_round_4`) | V2 Round 5 (Multi-Domain + Blur Quad + Zero-Garbage OCR) | V2 Round 6 (+ Contrastive Residual Adapter) | **V2 Round 7 (Shipped — `fusion_config.json` v4.1.0)** | Delta vs V1 |
|---|---:|---:|---:|---:|---:|
| **`webcam_blur_gauntlet` (100)** | **64/100 (64.0%)** | 88/100 (88.0%) | 94/100 (94.0%) | **95/100 (95.0%)** *(Top-3: 96%)* | **+31.0 pp** |
| — `webcam_320p` (25) | 16/25 (64.0%) | 23/25 (92.0%) | 24/25 (96.0%) | **24/25 (96.0%)** | **+32.0 pp** |
| — `defocus_r4` (20) | 11/20 (55.0%) | 19/20 (95.0%) | 20/20 (100.0%) | **20/20 (100.0%)** | **+45.0 pp** |
| — `defocus_r6` (15) | 8/15 (53.3%) | 15/15 (100.0%) | 15/15 (100.0%) | **15/15 (100.0%)** | **+46.7 pp** |
| — `motion_blur` (15) | 10/15 (66.7%) | 13/15 (86.7%) | 14/15 (93.3%) | **14/15 (93.3%)** | **+26.6 pp** |
| — `bad_framing_glare` (10) | 5/10 (50.0%) | 4/10 (40.0%) | 6/10 (60.0%) | **7/10 (70.0%)** | **+20.0 pp** |
| — `look_alike_blur` (15) | 14/15 (93.3%) | 14/15 (93.3%) | 15/15 (100.0%) | **15/15 (100.0%)** | **+6.7 pp** |
| **`real_wild_all` (256 singles)** | *(V1 was 75-photo subset: 68/75 = 90.7%)* | 219/256 (85.5%) | 218/256 (85.2%) | **218/256 (85.2%)** *(Top-3: 234/256 = 91.4%)* | 3.4× harder/larger suite |
| — `real_wild_sharp` (81) | — | **71/81 (87.6%)** | 69/81 (85.2%) | **69/81 (85.2%)** *(Top-3: 91.4%)* | -2.4 pp vs R5 (adapter tradeoff) |
| — `real_wild_blurry_hard` (175) | — | 148/175 (84.6%) | 149/175 (85.1%) | **149/175 (85.1%)** *(Top-3: 91.4%)* | +0.5 pp vs R5 |
| **`synthetic_stress` (50)** | 48/50 (96.0%) | 47/50 (94.0%) | 49/50 (98.0%) | **49/50 (98.0%)** *(Top-3: 50/50 = 100.0%)* | **+2.0 pp** |
| **`multi_card` `real_wild` (9 imgs / 51 cards)** | *(V1: 14/21 = 66.7%)* | 43/51 (84.3%) | 43/51 (84.3%) | **46/51 (90.2%)** *(51/51 cropped)* | **+23.5 pp** |
| **`multi_card` `synthetic_stress` (10 imgs / 30)** | 28/30 (93.3%) | 30/30 (100.0%) | 29/30 (96.7%) | **30/30 (100.0%)** | **+6.7 pp** |
| **`look_alike_traps` combined (37)** | *(V1: 20/22 = 90.9%)* | 34/37 (91.9%) | **37/37 (100.0%)** | **36/37 (97.3%)** *(warn: 31/37 = 83.8%)* | **+6.4 pp** |
| **Median Latency (`real_wild`)** | 860 ms | 1118 ms | 1708 ms | **1790 ms** | +930 ms (multi-domain + adapter) |

- **Excluded Item Transparency:** `ground_truth_v2.json` retains **5** TCGdex-unindexed `excluded: true` wild singles (`image: null` / 404). Counting them in the raw denominator yields **218/261 = 83.5%** on `real_wild_all`.
- **Exploratory Round 8 Note:** `benchmarks/reports/v2_round_8.json` exists on disk (rebalanced sharp-dominant weights ablation: `real_wild_all 218/256`, `top3 236/256`, `gauntlet 95/100`, **`medLat 2514.45 ms`** — slower than Round 7's `1790.24 ms`). Shipped `docs/data/benchmark-summary.json` accurately reflects **Rounds 1–7**.

---

## 3. Live Chrome WASM V2 Verification (`tests/test_e2e_playwright.py`)

### Blurry / Bad-Camera Live Uploads (`test_v2_blurry_gauntlet_live_browser_wasm`)
| Sub-Bucket | Photo | Ground Truth | Browser WASM V2 Top-1 | Score & Mode | Latency | Blur Warning / OCR Skip | Currency Clarity |
|---|---|---|---|---|---:|---|---|
| `webcam_320p` | `gnt_wc_01.jpg` | `sm6-121` Naganadel GX | **Naganadel GX `#121/131` (`sm6-121`)** ✅ | `75%` · `dinov2+phash` | `2640 ms` | `false` *(sharpness ≥ 48)* | `$13.26 USD` + `EU ref: €14.04 EUR` |
| `defocus_r4` | `gnt_dr4_01.jpg` | `me03-067` Furfrou | **Furfrou `#067/88` (`me03-067`)** ✅ | `85%` · `dinov2+phash` | `1275 ms` | **`true` + `OCR Skipped (Blurry)`** | `$0.09 USD` |
| `defocus_r6` | `gnt_dr6_01.jpg` | `swsh12-189` Candice | **Candice `#189/195` (`swsh12-189`)** ✅ | `96%` · `dinov2+phash` | `1371 ms` | **`true` + `OCR Skipped (Blurry)`** | `$5.11 USD` + `EU ref: €6.28 EUR` |

### Real Wild Photos & Full Integrated Flow
- **`rw_edo_01.jpg` (`ex1-95` Rainbow Energy):** Resolved **#1** (`91%` mobile / `87%` desktop, `dinov2+phash`, `TCGplayer Live (USD)`, Look-Alike warning rendered). Condition Comparator applied `LP` → **`$1.55 USD` NM → `$1.32 USD` LP**, LGS Cash `60%` **`$0.79 USD`**, Store Credit `75%` **`$0.99 USD`**, Online Net **`$0.00 USD`**, Tiered Wholesaler `<$5: 40%` **`$0.53 USD`**. CSV (`pokevault-portfolio-2026-12-31.csv`) & JSON backup (`pokevault-backup-2026-12-31.json`) downloads verified.
- **`rw_leo_03.jpg` (`sv03.5-205` Mew ex):** `test_browser_wasm_dinov2_mew_ex_parity` verified `modelBackend === "wasm"`, `hasBlurIndex/hasSpatialIndex/hasAdapter === true`, **`noOcrTop1 === sv03.5-205`** (`sharp = 0.75714`, `spatial = 0.65432`, `blur = 0.33976`, `zVisual = 4.1106`, blended `visual = 0.63222`), and `sv03.5-205` in **OCR Top-3**.
- **OCR Serial Vectors (`test_ocr_parser_vectors_in_browser`):** **12/12 PASS** live in Chrome.
- **Condition Lab & Comparator Modal:** **PASS** on both `390×844` and `1440×900` (all 5 tiers, Front/Back/Both toggle, hotspot pins, 3× SVG circular loupe, photo zoom/reticle, Defect Checklist Wizard, sticky-column comparison matrix).

---

## 4. Disk Footprint, Zero-Leakage & Guardrails Audit

| Guardrail | Limit | Measured | Status |
|---|---:|---:|---|
| `docs/data/` total size | < 20.00 MB | **17.79 MB** | **PASS** |
| `docs/data/adapter-weights.bin.gz` | < 1.00 MB | **0.184 MiB (192,846 B)** | **PASS** |
| `git ls-files` (tracked committed) | < 25.00 MB | **8.55 MiB (8.97 MB)** | **PASS** |
| Est. working-tree tracked (excl. `.git`, caches, raw/stress photos) | < 25.00 MB | **20.69 MiB (21.69 MB)** | **PASS** |
| Total workspace size (incl. `benchmarks/` 65.38 MB, `ml/.cache/` 33.29 MB) | < 350.00 MB | **122.56 MB** | **PASS** |
| `C:` free disk space | > 20.00 GB | **15.98 GB** | **WARNING (host disk)** |
| `pokemontcg.io` URLs in `docs/` | 0 | **0** | **PASS** |
| `tcgcsv.com` URLs in `docs/` | 0 | **0** | **PASS** |
| `node_modules/` present | None | **Absent** | **PASS** |
| Held-out ID coverage (`held_out_ids.json`) | 100% of test IDs | **394 / 394 (0 missing)** | **PASS** |
| Overlap between `train_adapter.py` train/negatives & test IDs | 0 | **0 (hard-asserted)** | **PASS** |

*Largest files in `docs/data/`:* `embeddings-int8.bin.gz` (5.38 MiB), `embeddings-blur-int8.bin.gz` (5.38 MiB), `spatial-layout-int8.bin.gz` (4.82 MiB), `tcgcsv-fallback.json.gz` (1.15 MiB), `phash-index.bin.gz` (0.56 MiB), `cards-meta.json.gz` (0.29 MiB), `adapter-weights.bin.gz` (0.18 MiB).

---

## 5. Visual Screenshots Inspected (`read_file`)

- `pwa-desktop-v2-blurry-review.png` — `Candice #189/195` (`96% match`, `OCR Skipped (Blurry)`, red Blurry photo banner + Look-Alike warning + `TCGplayer Live (USD)` + `$5.11 USD` + `EU ref: €6.28 EUR` + `✨ AI Identify (Gemini)` button). Crisp, uncluttered, zero overlap.
- `pwa-desktop-portfolio.png` — green pill **`All prices in USD · TCGplayer Market`**, `EU Cardmarket EUR shown separately for reference (@ 1.06)`, `$1.32 USD` / `$0.79 USD` / `$0.99 USD` / `$0.53 USD`, `Rainbow Energy #95/109 (LP)`.
- `pwa-desktop-benchmarks.png` — clean R1→R7 bar chart, separated Real-World Wild (`256`) vs Synthetic Stress (`50`) panels, crisp progression table.
- `pwa-mobile-scan-review.png` — `Rainbow Energy #95/109` (`91% match`, `TCGplayer Live (USD)`, `$1.55 USD` + `EU ref: €0.98 EUR`, zero overflow).
- `pwa-mobile-portfolio.png` — clean mobile sparkline, USD-labeled platform pills (`TCG Mkt (USD)`, `CM Trend (EUR→USD)`), zero overflow.
- `pwa-mobile-benchmarks.png` — **`scrollWidth === 390`**, V2 Round 7 `85.2%` / `91.4%` / `256` wild photos and `98.0%` / `100.0%` synthetic track.

---

## 6. Honest Remaining Limitations & Minor Observations

1. **Host `C:` Free Space (`15.98 GB`):** Below the `20 GB` target (was `24.20 GB` in V1). Workspace growth was only `+59.6 MB` (`62.95 → 122.56 MB`), so freeing temp/external files on `C:` is recommended before adding more datasets.
2. **Low-Res Sharpness Gate on `webcam_320p`:** `gnt_wc_01.jpg` was identified cleanly (`Naganadel GX #1` at `75%`), though its Laplacian sharpness scored above `48.0`, so the red Blurry photo banner did not appear on that low-res webcam shot (it rendered cleanly on both `defocus_r4` and `defocus_r6`).
3. **Adapter Tradeoff on Sharp Singles:** On `real_wild_sharp` (81), Round 5 scored `71/81 (87.6%)` vs Round 6/7 `69/81 (85.2%)`, traded for massive gains on `webcam_blur_gauntlet` (`88→95/100`), `multi_card real_wild` (`43→46/51`), and `synthetic_stress` (`47→49/50`).
4. **Minor UI Polish:** On `390×844` mobile Benchmarks, the long Round 7 green pill wraps to 3 lines beside the `Real-World Wild Photos` title (still zero overflow and fully readable).
5. **Single Transient Network Glitch Observed Once:** One earlier desktop test run logged a single `Failed to load resource: net::ERR_CONNECTION_REFUSED` (external host; `local404s: []`). Added `requestfailed` URL logging; did not recur on the final green run (`31 passed, 2 skipped`).
6. **Hard Extreme Angles/Hand-Held & Glare:** `real_wild` tag slices remain hardest on `blurry` (`46.7%`, n=15), `low_res` (`50.0%`, n=18), `hand_held` (`53.3%`, n=15), and `tilted` (`69.0%`, n=42) — where the optional **`AI Identify (Gemini)`** fallback or manual serial search adds clear collector value.
7. **Node.js Absence:** `node` is not installed locally (2 skips in `test_core.py`); covered by live Chrome `test_ocr_parser_vectors_in_browser` (**12/12 PASS**).

---

## 7. Final Test Execution Result

```text
python -m pytest tests/test_core.py tests/test_e2e_playwright.py -v --tb=short
================== 31 passed, 2 skipped in 92.40s (0:01:32) ===================
Exit code: 0
```
