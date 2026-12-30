# Contributing to PokéVault (`Pokemon-Card-Pricing`)

Thanks for collaborating! This repository is intentionally **zero-cost** and **zero-build** — anyone can run the mobile PWA, tests, and benchmarks with just Python and a browser.

## Quickstart

### 1. Run the PWA locally
```bash
git clone https://github.com/FernandoWLopez/Pokemon-Card-Pricing.git
cd Pokemon-Card-Pricing
python -m http.server -d docs 8000
```
Open `http://localhost:8000` (no `npm install`, no bundler, no API keys required).

### 2. Set up Python for tests, indexing, and benchmarks
```bash
pip install -r requirements.txt
python -m pytest tests/test_core.py -v
```
To run the mobile + desktop browser E2E suite as well:
```bash
python -m pytest tests/test_e2e_playwright.py -v
```
*(Automatically reuses installed Chrome/Edge on Windows when available.)*

### 3. Regenerate local benchmark photos & ONNX model (gitignored)
Third-party wild photos, generated stress images, and the 24 MB ONNX model are intentionally kept out of git so the repo stays lightweight (`~8.4 MB`) and clean:

```bash
# Re-fetch the 79 verified real-world photos + generate 60 synthetic stress/look-alike cases
python benchmarks/fetch_wild_photos.py
python benchmarks/generate_stress_suite.py

# Run an evaluation round (auto-downloads onnx-community/dinov2-small quantized ONNX to ml/.cache/)
python benchmarks/evaluate.py --round 4 --bucket all
```

### 4. Refresh static TCGCSV promo fallback prices (optional)
`docs/data/tcgcsv-fallback.json.gz` is updated daily by `.github/workflows/refresh-data.yml`, or manually via Python stdlib only:
```bash
python scripts/sync_fallback_prices.py
```

---

## Core Engineering Rules (Read `CONTRACTS.md` First!)

1. **Keep Python ↔ Browser JS in 1:1 parity:**
   - Any change to `ml/quad_detector.py` must be mirrored in `docs/js/quad-detector.js`.
   - Any change to `ml/ocr.py` serial regexes/typo fixes must be mirrored in `docs/js/ocr-parser.js`.
   - Any change to `ml/fusion_config.json` or `ml/recognizer.py` fusion/flip/look-alike logic must be mirrored in `docs/js/scanner-engine.js`.
2. **Use `device: 'wasm', dtype: 'q8'` in the browser** (`docs/js/scanner-engine.js`) — WebGPU + `q8` in `@huggingface/transformers@3.4.2` currently produces corrupted embeddings (`cosine = -0.01` vs Python).
3. **Zero paid APIs & subpath-safe URLs:**
   - Never use `pokemontcg.io` (sunsetting) and never fetch `tcgcsv.com` directly from browser JS (`CORS: None`).
   - Keep all paths in `docs/` relative (`./`, `data/`, `assets/`) so GitHub Pages subpath hosting works seamlessly.
4. **Keep the repo lean:** Do not commit `ml/.cache/`, `*.onnx`, `benchmarks/raw_photos/`, `benchmarks/stress_images/`, `tests/screenshots/`, or API keys.

---

## Pull Request Workflow

1. Create a feature branch: `git checkout -b feat/your-change`
2. Make focused changes and keep `CONTRACTS.md` schemas intact (or document changes clearly in your PR).
3. Run `python -m pytest tests/test_core.py -v` (and `benchmarks/evaluate.py` if touching `ml/` or `docs/js/scanner-engine.js` / `quad-detector.js` / `ocr-parser.js`).
4. Never mix `synthetic_stress` scores into `real_wild` benchmark numbers.
5. Open a PR against `main` — GitHub Actions CI (`.github/workflows/ci.yml`) will automatically run unit & contract checks.
