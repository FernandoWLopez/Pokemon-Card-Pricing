# AGENTS.md — Multi-Agent & Cross-Model Collaboration Guide (`Pokemon-Card-Pricing`)

Read **`CLAUDE.md`** and **`CONTRACTS.md`** before making any edits in this repository. They are the single source of truth shared between **Claude Opus** (UI/UX lane) and **Gemini** (Vision / ML / Camera / Pricing / Data lane).

## Quick Summary
1. **Branch + PR only:** Never push directly to `main`. Use `opus/<topic>` / `ui/<topic>` (Opus) and `gemini/<topic>` / `ml/<topic>` (Gemini). Always `git pull --rebase origin main` first.
2. **Respect Lane Ownership (`CLAUDE.md` Section 2):**
   - Opus owns `docs/css/*`, `docs/index.html` layout/styling, `docs/assets/*`, `docs/js/condition-guide.js`, `docs/js/specimen.js`, `docs/js/card-look.js`, `docs/js/intro.js`, `docs/js/bubble-ui.js`, `tools/*`, and visual component templates in `docs/js/app.js`.
   - Gemini owns `ml/*`, `benchmarks/*`, `scripts/*`, `docs/data/*`, and core JS modules (`scanner-engine.js`, `quad-detector.js`, `ocr-parser.js`, `image-enhance.js`, `card-verifier.js`, `camera.js`, `pricing.js`, `portfolio.js`, `storage.js`, `deep-links.js`).
   - Do **not** modify `docs/data/*.bin.gz` or `docs/data/*.json.gz` from UI/UX branches.
3. **Preserve DOM Hook IDs & `data-*` attributes** listed in `CLAUDE.md` Section 3 so UI redesigns never break scanner, camera, or portfolio wiring.
4. **Keep Python ↔ Browser JS in 1:1 parity** for `ml/quad_detector.py` ↔ `docs/js/quad-detector.js`, `ml/ocr.py` ↔ `docs/js/ocr-parser.js`, `ml/enhance.py` ↔ `docs/js/image-enhance.js`, `ml/verifier.py` ↔ `docs/js/card-verifier.js`, and `ml/recognizer.py` + `ml/fusion_config.json` ↔ `docs/js/scanner-engine.js`.
5. **Disk Safety (Shared Laptop with Onyx Capital Markets):** Never install PyTorch, never commit `ml/.cache/` / `*.onnx` / raw benchmark images / API keys, keep `docs/data/ <= 20 MB`, and keep git-tracked files `< 25 MB`.
6. **Mandatory Checks:** Run `python -m pytest tests/test_core.py -v` before pushing, and ensure `CI — Core Tests & Contract Checks` is green before merging into `main`.
