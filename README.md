# PokéVault V3 — Free Mobile Pokémon Card Scanner & Portfolio PWA

Zero-cost, zero-build Progressive Web App (PWA) for scanning ungraded English Pokémon cards on your phone (including blurry, low-res, glared, angled, and bad-webcam photos), verifying exact print/serial matches (e.g., `Zekrom-EX 51/99` vs `52/113` vs `BW38`), pricing with clear **USD / EUR** free live feeds, visually grading condition (`NM`–`DMG`), and estimating shop cash / store-credit payouts.

- **Live Mobile App (GitHub Pages):** https://fernandowlopez.github.io/Pokemon-Card-Pricing/
- **Collaborating (Claude Opus + Gemini):** Read [CLAUDE.md](CLAUDE.md), [AGENTS.md](AGENTS.md), and [CONTRACTS.md](CONTRACTS.md) first!
- **No API costs, no `node_modules`, no server required** — runs directly in your phone browser via HTTPS.

## What's New in Heavyweight V3 (Round 10 Shipped — `v5.0.0`)

1. **Master Hardware Camera & Deterministic Sub-Pixel Burst Stacking (`docs/js/camera.js`, `docs/js/image-enhance.js`):**
   - **4K → 1080p → fallback** stream cascade + hardware zoom slider hook (`#cameraZoomWrap`).
   - Full-sensor **`ImageCapture.takePhoto()`** still capture (Android Chrome) + 1-tap **`HD Photo`** button (`capture="environment"` for full 12–48 MP native stills on iOS Safari & Android).
   - Automatic **8-frame Lucky-Imaging burst → top-4 deterministic sub-pixel stacking** (`fuseBurstFrames`: `+2.19 dB` PSNR, `-71%` transient glare cancellation, zero digit hallucination, `115 ms` in Chrome).
2. **Crisp `490×684` (`2×`) Previews, Quad Surgery & Orientation Rescue (`ml/quad_detector.py`, `docs/js/quad-detector.js`):**
   - Perpendicular inner-box containment promotion, improved slab aspect/bevel handling, tight-scan precision, and selective `90°/270°` orientation rescue (keeping canonical `245×342` math intact while outputting sharp `490×684` Review Queue thumbnails & OCR strips).
3. **CardCorpus-Inspired Glare-Masked Top-5 Verifier (`ml/verifier.py`, `docs/js/card-verifier.js`):**
   - Adapted from `cardcorpus/pokemon-card-scanner`'s Apache 2.0 verifier spec (`sigma_d=2.5`, `tau=0.3`, `border=0.05`, `glare=0.96`, `art_box=[0.07,0.09,0.93,0.54]`) — **27/27 (100% #1)** across Zekrom/Charizard/Pikachu twin/reprint regimes, **+7** Round-7 real-wild Top-5 flips, **0/40** regressions, strict offline no-op, live Chromium parity `max_abs_diff = 1.0e-6`.
4. **Full-Catalog Rank-256 Contrastive ML Adapter (`docs/data/adapter-weights.bin.gz`, `368.1 KB`):**
   - Trained in pure NumPy on **10,000 eligible physical English cards × 6 realistic degraded views = 60,000 examples** (plus 500 disjoint unseen val cards), streamed in RAM with **0.0% overlap** against all **394** IDs in `benchmarks/held_out_ids.json`.
   - Total `docs/data/` footprint: **`17.98 MB`** (`<= 19.5 MB`).
5. **Sharpness-Gated Domain Weighting, Zero-Garbage OCR & Explicit USD/EUR Clarity:**
   - Smooth crisp-to-blur domain ramp + anchor-relative discordant-branch Huber outlier damping (no single-branch holo/glare outlier knocks down `#1` DINOv2 matches).
   - Pure US **TCGplayer Market USD** default (`$13.27 USD`), explicit `€XX.XX EUR` Cardmarket ref + buyout-spread warnings, static daily-refreshed **TCGCSV fallback** (`1.15 MB`, `29,987` entries resolving promos like `bwp-BW38`), and interactive **`NM`–`DMG` Condition Lab** (30 hotspot pins, 3× macro loupes, photo comparator, 26-item checklist wizard).

## Big Bubble Interface

The whole app shares one golden hour look: the scanner is a big soap bubble, buttons are bubbles that lift and squish, and the scenery matches the opening animation.

- **Files:** `docs/css/bubble.css` (look), `docs/js/bubble-ui.js` (motion), `docs/assets/scene-*.webp` (scenery), `docs/assets/fonts/fredoka.woff2` (font, hosted here so it works offline).
- **Motion:** Start Camera pops and the film clears to show the live camera. The gold menu bubble floats to the tab you pick. Grass, pollen, small bubbles and light rays move behind the app.
- **Saves power:** scenery rests while the camera is live, and motion is reduced for people who ask their device for that.
- **Scanner and pricing:** unchanged. The motion file only watches the page and never changes app data.

## Opening Animation

Corin, an original character, throws a gold ball at the screen and a golden flash opens onto the app. It lasts about 2.6 seconds and plays every time the site is opened, while the app and scanner load underneath.

- **Player:** `docs/js/intro.js` and `docs/css/intro.css`. **Videos:** `docs/assets/intro-wide.mp4` and `docs/assets/intro-tall.mp4` (phones).
- **Skip it:** add `?intro=0` to the address.
- **Never blocks the app:** it is skipped for reduced motion and data saver, and removes itself if the video cannot start.
- **3D source:** the [`opus/vault-intro-source`](https://github.com/FernandoWLopez/Pokemon-Card-Pricing/tree/opus/vault-intro-source) branch. Do not merge it: the models would exceed the 25 MB repo limit.

See [CONTRACTS.md](CONTRACTS.md) for the rules the intro and the app both follow.

## Official Benchmark Progression (V1 → V2 → Heavyweight V3)

Strict bucket separation with raw unfiltered denominators. `real_wild_all` contains **256 single + 9 multi-card (`307` labeled instances)** genuine camera photos; `webcam_blur_gauntlet` contains **100** held-out bad-camera torture cases (`394` unique IDs in `benchmarks/held_out_ids.json`, **0.0% overlap** with training). Full history preserved in `docs/data/benchmark-summary.json`; see [benchmarks/METHODOLOGY.md](benchmarks/METHODOLOGY.md) and [AUDIT_REPORT_V3.md](AUDIT_REPORT_V3.md).

| Bucket / Metric | V1 (R4) | V2 (R7) | V3 R9 (V3 Adapter) | **V3 R10 (Shipped — v5.0.0)** |
| :--- | :---: | :---: | :---: | :---: |
| **`real_wild_all` Top-1 (`N=256`)** | *(V1 N=75: 90.7%)* | 218/256 (85.2%) | 230/256 (89.8%) | **232/256 (90.6%)** *(Top-3: **96.1%**, Top-5: **96.9%**)* |
| `  real_wild_blurry_hard` (`N=175`) | — | 149/175 (85.1%) | 158/175 (90.3%) | **161/175 (92.0%)** |
| `  real_wild_sharp` (`N=81`) | — | 69/81 (85.2%) | 72/81 (88.9%) | **71/81 (87.6%)** |
| **`webcam_blur_gauntlet` Top-1 (`N=100`)** | 64/100 (64.0%) | 95/100 (95.0%) | 97/100 (97.0%) | **97/100 (97.0%)** |
| `  webcam_320p` (`N=25`) | 16/25 (64.0%) | 24/25 (96.0%) | 25/25 (100.0%) | **25/25 (100.0%)** |
| `  defocus_r4` (`N=20`) | 11/20 (55.0%) | 20/20 (100.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| `  defocus_r6` (`N=15`) | 8/15 (53.3%) | 15/15 (100.0%) | 15/15 (100.0%) | **15/15 (100.0%)** |
| `  motion_blur` (`N=15`) | 10/15 (66.7%) | 14/15 (93.3%) | 14/15 (93.3%) | **14/15 (93.3%)** *(Top-3: **100%**)* |
| `  bad_framing_glare` (`N=10`) | 5/10 (50.0%) | 7/10 (70.0%) | 8/10 (80.0%) | **8/10 (80.0%)** |
| `  look_alike_blur` (`N=15`) | 14/15 (93.3%) | 15/15 (100.0%) | 15/15 (100.0%) | **15/15 (100.0%)** |
| `  ring_aligned=True` (`N=21`) | 17/21 (81.0%) | 21/21 (100.0%) | 21/21 (100.0%) | **21/21 (100.0%)** |
| **`look_alike_traps` Top-1 (`N=37`)** | 34/37 (91.9%) | 36/37 (97.3%) | 36/37 (97.3%) | **37/37 (100.0%)** *(WarnRecall: **89.2%**)* |
| **`synthetic_stress` V1 (`N=50`)** | 48/50 (96.0%) | 49/50 (98.0%) | 49/50 (98.0%) | **50/50 (100.0%)** |
| **`multi_card` — `real_wild` (`51` cards)** | *(4 imgs: 66.7%)* | 46/51 (90.2%) | 44/51 (86.3%) | **47/51 (92.2%)** |
| **`multi_card` — `synthetic` (`30` cards)** | 28/30 (93.3%) | 30/30 (100.0%) | 30/30 (100.0%) | **30/30 (100.0%)** |

*(For reference: the 647 MB 7-model PyTorch `cardcorpus/pokemon-card-scanner` reports **87.8%** on 139 phone photos and **87.1%** on 672 varied real-world photos.)*

## Local Development & Verification

```bash
# Serve the zero-build PWA locally
python -m http.server -d docs 8000

# Install Python dependencies & run unit/E2E tests
pip install -r requirements.txt
python -m pytest tests/test_core.py tests/test_e2e_playwright.py -v

# Run full V3 evaluation across all 4 held-out buckets
python benchmarks/evaluate_v2.py --round 10 --bucket all
```

## Collaboration Rules (Claude Opus + Gemini)

See [CLAUDE.md](CLAUDE.md) and [AGENTS.md](AGENTS.md): branch + PR only into protected `main` (`CI — Core Tests & Contract Checks` required), strict UI/ML lane ownership, preserved DOM hook IDs, and Python ↔ Browser JS dual-parity invariants.
