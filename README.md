# PokéVault V2 — Free Mobile Pokémon Card Scanner & Portfolio PWA

Zero-cost, zero-build Progressive Web App (PWA) for scanning ungraded English Pokémon cards on your phone (including blurry, low-res, and bad-webcam photos), verifying exact print/serial matches (e.g., `Zekrom-EX 51/99` vs `52/113` vs `BW38`), pricing with clear **USD / EUR** free live feeds, visually grading condition (`NM`–`DMG`), and estimating shop cash / store-credit payouts.

- **Live Mobile App (GitHub Pages):** https://fernandowlopez.github.io/Pokemon-Card-Pricing/
- **No API costs, no `node_modules`, no server required** — runs directly in your phone browser via HTTPS. Add it to your Home Screen for a native-feeling scanner.

## What's New in V2 (Huge Blur & Bad-Camera Breakthrough)

1. **Multi-Domain 22,127-Card Index (`docs/data/`, `17.79 MB` total):**
   - Sharp `CLS` embeddings (`5.38 MB`) + folded **Multi-Blur + PatchMean Prototype** (`5.38 MB`, zero extra browser inference passes) + **366-D Blur-Immune Z-Normalized Spatial Color Layout** (`4.82 MB`, bit-exact Python/JS box-averaging).
   - **Zero-Leakage Contrastive Residual ML Adapter** (`adapter-weights.bin.gz`, `188.3 KB`): pure-NumPy rank-128 dual-head bottleneck adapter trained on 2,000 non-held-out physical cards (8,000 paired webcam/blur/glare/crop-shift views; **0 overlap** with all 394 held-out test IDs).
2. **Blurry Quad Detector, Image Quality & Restoration (`ml/enhance.py` + `docs/js/image-enhance.js`):**
   - Denoised Laplacian+Tenengrad sharpness scorer (`0/75` false blur flags on sharp real photos, `75/75` detection even under sensor noise).
   - `160px` coarse-pyramid blur segmentation + **Green-Ring Trust Mode** (`20/20` zero-slice recovery on blurry 10%-padded ring shots).
   - Gentle glare soft-knee clamping and dim-light percentile restoration (non-destructive on crisp cards).
3. **8-Frame Lucky-Imaging Burst Camera & Zero-Garbage OCR (`docs/js/camera.js`, `docs/js/ocr-parser.js`):**
   - Requests continuous autofocus / exposure / white balance when supported, snaps an 8-frame burst over ~500ms and picks the single sharpest frame, with live focus/blur coaching.
   - Tesseract word-confidence gating (`>= 60`), `2%..98%` percentile stretch, and automatic OCR skip on blurry frames so gibberish can never hijack visual matching.
   - Queues scans while `DINOv2` WASM loads (no silent `pHash-only` guesses), plus optional **free Gemini 2.5 Flash Vision Rescue** using your own `localStorage`-only Google AI Studio key.
4. **Crystal-Clear USD / EUR Currency Transparency (`docs/js/pricing.js`, `docs/js/portfolio.js`):**
   - Defaults to **100% pure US TCGplayer Market USD** (Cardmarket EUR→USD remains opt-in and fetched for buyout-spread alerts).
   - Explicit **`$13.27 USD`** / **`€10.69 EUR`** formatting and per-card **Price Source & Currency Strip** (`TCGplayer Market (USD)` / `TCGCSV Fallback (USD)` / `EU ref`).
   - Static daily-refreshed **TCGCSV fallback** (`1.15 MB`, `29,987` entries resolving promos like `bwp-BW38`) updated automatically via `.github/workflows/refresh-data.yml`.
5. **Interactive Condition Lab (`NM`–`DMG`) & Portfolio Valuation Engine:**
   - Custom Front & Back SVG defect specimen cards with **30 tappable hotspot pins**, **3× circular macro loupes**, side-by-side user photo comparator (`1×–4×` zoom + pan), 26-item checklist wizard, and comparison matrix.
   - Editable `NM`–`DMG` multipliers and payout presets: **LGS Cash** (`60%`), **LGS Store Credit** (`75%`), **Online Net** (`87% - $1.25`), and **Tiered Wholesaler**.

## Official Benchmark Progression (V1 → V2 Rounds 5–7)

Strict bucket separation with raw unfiltered denominators. `real_wild_all` expanded from `75` (V1) to **`256` single + `9` multi-card (`307` labeled instances)** genuine camera photos; `webcam_blur_gauntlet` adds **100 brutal bad-camera torture cases** on strictly held-out cards (`394` unique IDs in `benchmarks/held_out_ids.json`, **0.0% overlap** with adapter training). See [benchmarks/METHODOLOGY.md](benchmarks/METHODOLOGY.md) and [AUDIT_REPORT_V2.md](AUDIT_REPORT_V2.md).

| Bucket / Sub-Bucket | V1 Baseline (R4) | V2 R5 (Multi-Domain) | V2 R6 (+ ML Adapter) | **V2 R7 (Shipped — v4.1.0)** |
| :--- | :---: | :---: | :---: | :---: |
| **`webcam_blur_gauntlet` (`N=100`)** | **64/100 (64.0%)** | 88/100 (88.0%) | 94/100 (94.0%) | **95/100 (95.0%)** *(Top-3: 96.0%)* |
| `  webcam_320p` (`N=25`) | 16/25 (64.0%) | 23/25 (92.0%) | 24/25 (96.0%) | **24/25 (96.0%)** |
| `  defocus_r4` (`N=20`) | 11/20 (55.0%) | 19/20 (95.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| `  defocus_r6` (`N=15`) | 8/15 (53.3%) | 15/15 (100.0%) | 15/15 (100.0%) | **15/15 (100.0%)** |
| `  motion_blur` (`N=15`) | 10/15 (66.7%) | 13/15 (86.7%) | 14/15 (93.3%) | **14/15 (93.3%)** *(Top-3: 100.0%)* |
| `  bad_framing_glare` (`N=10`) | 5/10 (50.0%) | 4/10 (40.0%) | 6/10 (60.0%) | **7/10 (70.0%)** |
| `  look_alike_blur` (`N=15`) | 14/15 (93.3%) | 14/15 (93.3%) | 15/15 (100.0%) | **15/15 (100.0%)** |
| `  ring_aligned=True` (`N=21`) | 17/21 (81.0%) | 21/21 (100.0%) | 21/21 (100.0%) | **21/21 (100.0%)** |
| `  ring_aligned=False` (`N=79`) | 47/79 (59.5%) | 67/79 (84.8%) | 73/79 (92.4%) | **74/79 (93.7%)** |
| **`look_alike_traps` (`N=37`)** | 34/37 (91.9%) | 34/37 (91.9%) | 37/37 (100.0%) | **36/37 (97.3%)** *(Top-3: 100.0%)* |
| **`multi_card` — `real_wild` (`51` cards)** | *(4 imgs: 14/21 = 66.7%)* | 43/51 (84.3%) | 43/51 (84.3%) | **46/51 (90.2%)** |
| **`multi_card` — `synthetic` (`30` cards)** | 28/30 (93.3%) | 30/30 (100.0%) | 29/30 (96.7%) | **30/30 (100.0%)** |
| **`real_wild_all` (`N=256`)** | *(V1 N=75: 68/75 = 90.7%)* | 219/256 (85.5%) | 218/256 (85.2%) | **218/256 (85.2%)** *(Top-3: 91.4%, Top-5: 93.0%)* |

*Note: Round 8 ablation was tested and reverted cleanly after dropping `multi_card real_wild` from 46/51 (90.2%) to 43/51 (84.3%). Full V1 Round 1–4 and V2 Round 5–7 history is preserved in `docs/data/benchmark-summary.json`.*

## Local Development & Verification

```bash
# Serve the zero-build PWA locally
python -m http.server -d docs 8000

# Install Python dependencies & run unit/E2E tests
pip install -r requirements.txt
python -m pytest tests/test_core.py tests/test_e2e_playwright.py -v

# Re-fetch V1 + V2 wild photos, generate stress + webcam gauntlets & evaluate
python benchmarks/fetch_wild_photos.py
python benchmarks/fetch_wild_photos_v2.py
python benchmarks/generate_stress_suite.py
python benchmarks/generate_webcam_gauntlet.py
python benchmarks/evaluate_v2.py --round 7 --bucket all

# Refresh static TCGCSV fallback prices (Python stdlib only)
python scripts/sync_fallback_prices.py
```

## Repository Layout

- `docs/` — GitHub Pages PWA (HTML, CSS, zero-build ES6 modules, `17.79 MB` multi-domain index + adapter + fallback prices)
- `ml/` — Python indexer, spatial layout, image restoration, blurry quad detector, OCR parser, contrastive adapter trainer, `fusion_config.json` v4.1.0
- `benchmarks/` — V1+V2 wild photo fetchers, synthetic stress & webcam/blur gauntlet generators, zero-leakage `held_out_ids.json`, Round 1–8 reports
- `scripts/` — Zero-dependency TCGCSV fallback sync script
- `tests/` — Pytest unit/contract tests and mobile/desktop Playwright E2E tests
- `.github/workflows/` — Free CI (`ci.yml`) and daily TCGCSV fallback pricing refresh (`refresh-data.yml`)
