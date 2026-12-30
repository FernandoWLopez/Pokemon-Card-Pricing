# PokéVault — Free Mobile Pokémon Card Scanner & Portfolio PWA

Zero-cost, zero-build Progressive Web App (PWA) for scanning ungraded English Pokémon cards on your phone, verifying exact print/serial matches (e.g., `Zekrom-EX 51/99` vs `52/113` vs `BW38`), pricing with free live TCGplayer + Cardmarket feeds, visually grading condition (`NM`–`DMG`), and estimating shop cash / store-credit payouts.

- **Live Mobile App (GitHub Pages):** https://fernandowlopez.github.io/Pokemon-Card-Pricing/
- **No API costs, no `node_modules`, no server required** — runs directly in your phone browser via HTTPS. Add it to your Home Screen for a native-feeling scanner.

## Features

1. **Green-Ring Camera Scanner & Batch Upload**
   - Live rear-camera `2.5:3.5` alignment frame that transitions from amber dashed to solid emerald green when sharp and centered (optional auto-capture & torch toggle).
   - Multi-photo batch upload, drag-and-drop, and `Ctrl+V` clipboard paste with multi-card & graded-slab inner-card extraction.
   - Instant client-side recognition against **22,127 English Pokémon cards** using quantized **DINOv2-small (`onnx-community/dinov2-small`, WASM `q8`)** + 28-byte multi-zone perceptual hashing + targeted **Tesseract.js** OCR for card names & serial numbers.
   - Top-3 alternative match pills, **Look-Alike Warning** banners for identical-artwork reprints/promos, **valid-only Finish dropdown** (`Normal`, `Holofoil`, `Reverse Holofoil`, `1st Edition`, `Unlimited`), and instant manual catalog search override.
2. **Layered Free Ungraded Pricing**
   - Live **TCGplayer USD** + **Cardmarket EUR→USD** (via `api.frankfurter.dev/v1/latest`) pulled from **TCGdex** (`CORS: *`, zero key required).
   - Static daily-refreshed **TCGCSV fallback** (`docs/data/tcgcsv-fallback.json.gz`, `1.15 MB`, `29,987` single-card entries) resolving promos missing in TCGdex (such as `bwp-BW38`). Updated automatically by `.github/workflows/refresh-data.yml`.
   - Optional user-supplied free **JustTCG** API key stored only in browser `localStorage`.
   - Buyout / spread divergence warning when TCGplayer Market exceeds Cardmarket Trend (USD) by `>1.6×`.
   - 1-click deep links to TCGplayer, eBay Sold Listings, PriceCharting, and Cardmarket.
3. **Portfolio & Advance-Rate / Haircut Engine**
   - Toggle active price platforms and blend by Average / Median / Range.
   - Customizable `NM` (`100%`), `LP` (`85%`), `MP` (`68%`), `HP` (`48%`), `DMG` (`28%`) condition multipliers.
   - Reusable payout presets: **LGS Cash** (`60%`), **LGS Store Credit** (`75%`), **Online Net** (`87% - $1.25`), and editable **Tiered Wholesaler** rules.
   - Local IndexedDB storage with value history sparkline, sorting/filtering, JSON backup/restore, and CSV export.
4. **Interactive Condition Lab (`NM`–`DMG`)**
   - Custom Front & Back SVG defect specimen cards with **30 tappable hotspot pins** and **3× circular macro loupe close-ups** (white ticks, edge silvering, corner whitening/fraying, holo scratches, print lines, fingerprints, dents, creases, folds, peeling, pinholes, ink, water damage).
   - Side-by-side user photo comparator (`1×–4×` zoom + drag/touch pan), 26-item defect checklist wizard, and full Tier-vs-Tier comparison matrix.

## Official Benchmark Progression (Rounds 1 → 4)

Real-world photographed cards (`real_wild`) and programmatic stress/look-alike traps (`synthetic_stress`) are kept strictly separated with raw unfiltered denominators. See [benchmarks/METHODOLOGY.md](benchmarks/METHODOLOGY.md) and [AUDIT_REPORT.md](AUDIT_REPORT.md).

| Metric | Round 1 (Baseline) | Round 2 | Round 3 | **Round 4 (Final)** |
| :--- | :---: | :---: | :---: | :---: |
| **`real_wild` Single Top-1** | 46/75 (61.3%) | 68/75 (90.7%) | 67/75 (89.3%) | **68/75 (90.7%)** |
| **`real_wild` Single Top-3** | 53/75 (70.7%) | 71/75 (94.7%) | 70/75 (93.3%) | **71/75 (94.7%)** |
| **`real_wild` Multi-Card Recall** | 12/21 (57.1%) | 14/21 (66.7%) | 14/21 (66.7%) | **14/21 (66.7%)** |
| **`synthetic_stress` Single Top-1** | 43/50 (86.0%) | 47/50 (94.0%) | 48/50 (96.0%) | **48/50 (96.0%)** |
| **`synthetic_stress` Single Top-3** | 46/50 (92.0%) | 49/50 (98.0%) | 49/50 (98.0%) | **49/50 (98.0%)** |
| **Look-Alike Traps Top-1** | 19/22 (86.4%) | 20/22 (90.9%) | 20/22 (90.9%) | **20/22 (90.9%)** |
| **Look-Alike Warning Recall** | 11/22 (50.0%) | 18/22 (81.8%) | 19/22 (86.4%) | **19/22 (86.4%)** |
| **`synthetic_stress` Multi-Card** | 28/30 (93.3%) | 28/30 (93.3%) | 28/30 (93.3%) | **28/30 (93.3%)** |

*Note: Including 5 upstream TCGdex `image: null` cards excluded from the index, raw `real_wild` single Top-1 is 68/80 (85.0%).*

## Local Development & Verification

```bash
# Serve the zero-build PWA locally
python -m http.server -d docs 8000

# Refresh static TCGCSV fallback prices (Python stdlib only)
python scripts/sync_fallback_prices.py

# Run unit/contract tests & mobile/desktop Playwright E2E suite
python -m pytest tests/test_core.py tests/test_e2e_playwright.py -v

# Re-fetch benchmark photos & run evaluation
python benchmarks/fetch_wild_photos.py
python benchmarks/generate_stress_suite.py
python benchmarks/evaluate.py --round 4 --bucket all
```

## Repository Layout

- `docs/` — GitHub Pages PWA (HTML, CSS, ES6 modules, `7.38 MB` compressed index + fallback prices)
- `ml/` — Python indexer (`build_index.py`), multi-card/slab quad detector, OCR parser, and `fusion_config.json`
- `benchmarks/` — Wild photo fetcher, synthetic stress generator, ground truth, and Round 1–4 JSON reports
- `scripts/` — Zero-dependency TCGCSV fallback sync script
- `tests/` — Pytest unit/contract tests and mobile/desktop Playwright E2E tests
- `.github/workflows/refresh-data.yml` — Free daily GitHub Actions pricing refresh
