# Wild Photo Benchmark Methodology

This benchmark evaluates the Pokémon Card Scanner & Portfolio PWA under realistic mobile photography conditions **without leaking synthetic augmentations into real-world accuracy metrics**.

## Core Evaluation Principles

1. **Strict Bucket Separation:**
   - `bucket: "real_wild"` — genuine photographs taken with real cameras/phones (binders, penny sleeves, top-loaders, graded slabs, carpets, wood desks, cluttered beds/tables, hands/thumbs, dim indoor lighting, rainbow holo glare, tilted angles).
   - `bucket: "synthetic_stress"` — programmatic phone-distortion and look-alike serial traps synthesized from clean TCGdex v2 English scans.
   - `evaluate.py` reports raw, unfiltered denominators separately for each bucket and never blends them together.

2. **Honest Visual Ground Truth:**
   - Every candidate `real_wild` image was visually inspected via image viewer (`read_file`) to confirm:
     1. It is a genuine photograph (not a clean digital scan or studio crop).
     2. The printed card text is **English** (since the scanner index covers English TCGdex v2).
     3. The exact TCGdex `card_id` (`name`, `localId`, `setId`, `setOfficial`) matches the printed card artwork, set symbol, and collector number.
   - Filenames and listing titles were **not** trusted blindly (for example, `Elkortya/detect-pokemon-cards/imgs/slowpoke.jpg` is actually **Slowbro `ex10-13`**, and several `subito.it` / `marktplaats.nl` / `kleinanzeigen.de` listings omitted language tags while picturing Italian, German, Dutch, or Spanish cards).

3. **Zero Circumvention & Lean Disk Guardrails:**
   - No CAPTCHAs, Cloudflare gates, or 403/429 blocks were bypassed.
   - No multi-GB HuggingFace Parquet archives were downloaded; HuggingFace data was sampled via `https://datasets-server.huggingface.co/rows`.
   - All `raw_photos/` images are EXIF-transposed and resized to longest side `<= 1280 px` (JPEG `q=85`), keeping `benchmarks/raw_photos/` ~16 MB (< 35 MB cap) and `benchmarks/stress_images/` ~9 MB (< 20 MB cap). Both folders are gitignored and reproducible via `fetch_wild_photos.py` and `generate_stress_suite.py`.

---

## Sources Tried (Transparent Audit Log)

### Accepted Open Sources (`real_wild`)

| Source | Access Method | License | What Was Used | Notes |
|---|---|---|---|---|
| `Edobranchi/pokemon-card-phone-photos` (HuggingFace) | `datasets-server.huggingface.co/rows` | CC-BY-NC-4.0 | 34 English real phone photos | 894 total rows (88 English). Covers WOTC/e-Card/EX/DP eras; binder pockets with neighboring cards & thumbs, penny sleeves on carpet, holo/reverse foil glare. |
| `LeoTri/pokemon-card-photos` (`classifieds` config, HuggingFace) | `datasets-server.huggingface.co/rows` | CC-BY-NC-4.0 | 35 English singles + 3 multi-card photos (9 cards) | 1,000 classifieds rows. Visually filtered out German, Italian, Dutch, and Spanish listings. Spans Base, Neo, LC, DP, PL, HGSS, BW, XY, SM, SWSH, SV (raw, sleeved, top-loaded, graded slabs). |
| `cardcorpus/pokemon-card-scanner` (GitHub) | `raw.githubusercontent.com` | CC BY 4.0 | 1 multi-card binder photo (`vintage-english-binder.jpg`, 12 Jungle & Fossil EN cards) | `english-prismatic-evolutions.jpg` was skipped because 1 of 9 pockets contains a Japanese Diglett. |
| `t-sinclair2500/pokemon-scanner` (GitHub) | `raw.githubusercontent.com` | Public repo | 2 real photos (`s-l1600-5.jpg` = `bwp-BW92`, `s-l1600-6.jpg` = `swshp-SWSH174`) | `s-l1600.jpg` through `s-l1600-4.jpg` were clean black/white-background digital scans/studio crops and were dropped. |
| `NolanAmblard/Pokemon-Card-Scanner` (GitHub) | `raw.githubusercontent.com` | Public repo | 2 real tilted photos (`tiltleft.jpg`, `tiltright.jpg` = `xy12-20`) | `horizontal.jpg` and `vertical.jpg` (5–6 KB) were skipped. |
| `Elkortya/detect-pokemon-cards` (GitHub) | `raw.githubusercontent.com` | Public repo | 2 messy real photos (`elec.jpg` = `ex5-5`, `slowpoke.jpg` = `ex10-13` Slowbro) | Visually corrected `slowpoke.jpg` -> **Slowbro `ex10-13`**. Rotated, dim, cluttered bedsheet/desk backgrounds. |

### Checked but Blocked, Unavailable, or Skipped

| Source | Status | Reason |
|---|---|---|
| `fzhu17/pokemon_card_edges` (HuggingFace) | **HTTP 401** | Private or nonexistent on HuggingFace API; skipped without workaround. |
| `Matthieu68857/pokemon-cards-detection` (HuggingFace) | **HTTP 401** | Private or nonexistent on HuggingFace API; skipped without workaround. |
| `ZeeshanGeoPk/pokemon-card-detection` (HuggingFace) | **HTTP 401** | Private or nonexistent on HuggingFace API; skipped without workaround. |
| `jyesr/pokemon-tcg-grading` (HuggingFace) | **HTTP 501** on `rows` API | Dataset viewer generation failed; only multi-GB `.tar` shards available — skipped due to disk guardrail. |
| `cardcorpus/pokemon-card-pictures` (HuggingFace) | Skipped | 297k images stored in 43 Parquet shards; first rows appear to be clean 600×825 marketplace scans. |
| `magnatseva-prog/HoloScan` (GitHub `tools/testset`) | Skipped for `real_wild` | Appears to be clean PNG card scans (`en__bw7-130.png`) plus synthetic `harsh/` augmentations — kept strictly out of `real_wild`. |
| `marcospaulo/pokemon-card-recognition` (GitHub) | Skipped | Only clean digital PNG scans (`*_high.png`). |
| `EldonT123/Pokemon_card_detector` (`manaphy.jpeg`) | Visually verified, **Excluded** | Genuine EN hand-held photo of `sm3.5-25` (Manaphy, Shining Legends), excluded because TCGdex v2 API omits its image (`404`). |
| `Wikimedia Commons API` | 0 usable hits | Searches for `pokemon trading card` / `pokemon card photo` / `pokemon card holo` returned 0 image results via public API. |
| Non-English listings in `LeoTri/classifieds` | Dropped after visual check | Dropped German (`cel25-5`, `dp4-104`, `swsh7-215`, `sv03-198`, `leo_314`, `leo_451`), Italian (`bw4-38`, `xy12-11`, `sm9-121`, `sm12-246`, `swshp-SWSH044`, `swsh11tg-TG08`, `base3-50`), Dutch (`base2-6`/`base1-12`), and Spanish (`base1-44`). |

---

## TCGdex v2 Catalog Image Gaps Discovered

While cross-checking every label against `https://api.tcgdex.net/v2/en/cards/<id>`, we discovered that several subsets/promos return `image: null` (and `404` on the expected CDN path), meaning an index built solely from TCGdex v2 `image` URLs cannot contain them:

- `swsh12.5gg` (Crown Zenith Galarian Gallery): `0/70` cards have `image` in the API (`swsh12.5gg-GG05` returns `image: null`; CDN path `swsh12.5/GG05/low.webp` returns HTTP `200`, while API `/cards/swsh12.5-GG05` returns `404`).
- `swsh11tg` (Lost Origin Trainer Gallery): `0/30` cards have `image` in the API.
- `cel25cc` (Celebrations Classic Collection): `0/25` cards have `image` in the API.
- `sm3.5` (Shining Legends): e.g., `sm3.5-25` (Manaphy) and `sm3.5-78` (Mewtwo-GX) return `image: null` / CDN `404`.
- `svp-085` (Pikachu with Grey Felt Hat): returns `image: null` / CDN `404` (`svp` has `192/226` images).
- `smp-SM241` (Umbreon & Darkrai-GX promo): returns `image: null`.

Five visually verified English real-world photos hitting these gaps (`rw_excl_01`–`rw_excl_05`) are preserved in `ground_truth.json` with `"excluded": true` and exact reasons rather than silently dropped or falsely counted against the scanner.

---

## Difficulty Tags

- `glare` — specular reflection or rainbow holo washout across artwork/text/name.
- `sleeved` — penny sleeve, top-loader, binder pocket film, or graded slab (PSA/CGC/BGS/Gold).
- `tilted` — noticeable rotation (`> 10°`) or perspective skew.
- `blurry` — soft focus or motion blur.
- `dark` — dim indoor lighting, deep shadows, or strong colored ambient light.
- `cluttered_bg` — competing objects/cards/carpet/fabric/notes/hands in frame.
- `hand_held` — fingers/thumb holding the card, binder, or slab (often partially occluding an edge).
- `binder` — card photographed inside a binder page with neighboring pockets visible.
- `multi_card` — 2 or more fully labeled target cards in one photo.
- `holo_foil` — holographic, reverse holo, stamped holo, full art, prism star, or firework foil surface.
- `promo_or_reprint` — Black Star promo, prerelease promo, or iconic reprint sharing artwork across sets.
- `low_res` — heavily compressed or low-resolution capture.

---

## Reproducing & Running the Benchmark

```bash
# 1. Re-fetch the 79 verified real_wild photos (<=1280px JPEG q=85)
python benchmarks/fetch_wild_photos.py

# 2. Regenerate the 60 synthetic_stress cases (deterministic seed 20261230)
python benchmarks/generate_stress_suite.py

# 3. Run evaluation against ml.recognizer
python benchmarks/evaluate.py --round 1 --label "Round 1 — Baseline" --bucket all

# Optional: pHash+color fallback evaluation
python benchmarks/evaluate.py --round 1 --phash-only --bucket all
```

Detailed round reports (including full per-failure logs with `failure_category` in `missed_quad`, `wrong_look_alike`, `wrong_artwork`, `ocr_miss`, `timeout/error`) are written to `benchmarks/reports/round_<N>.json`, and the PWA-compatible summary is written to `benchmarks/reports/summary.json`.

---

## V2 Expanded Wild Photo Sourcing Log

To strengthen real-world evaluation coverage—especially **modern Scarlet & Violet / Mega Evolution / 30th Celebration cards**, **blurry / low-resolution / webcam captures**, **rotated/skewed perspective shots**, **graded slabs**, and **multi-card tabletop/binder layouts**—V2 adds **186 new visually verified English `real_wild` photos** (`benchmarks/wild_sources_manifest_v2.json`, prefixed `rw2_*.jpg` in `benchmarks/raw_photos/`). Combined with the 79 active V1 photos, the benchmark now spans **265 active `real_wild` photos** (`256 single` + `9 multi_card`), totaling **50.79 MB** (`15.96 MB` V1 + `34.84 MB` V2, well under the 60 MB guardrail).

All 186 V2 photos passed:
1. Visual inspection via high-resolution contact sheets (`12–16` tiles/sheet), zoomed bottom-left serial crops, and side-by-side artwork checks against official TCGdex English scans.
2. Exact `card_id` validation against `docs/data/cards-meta.json.gz` (211 labeled card instances across all 186 photos; 0 invalid IDs).
3. SHA-256 deduplication against all 79 V1 photos and all V2 candidates (0 duplicates).
4. EXIF-transposed resizing to `<= 1280 px` longest side (JPEG `q=85`).

### V2 Accepted Open Sources (`real_wild`)

| Source | Access Method | New Photos | What Was Used |
|---|---|---:|---|
| `github:brandanl33/pokemon-card-photos` | `raw.githubusercontent.com` | 35 | Modern English SV, Mega Evolution (`me01`), SWSH, and promo cards photographed on acrylic stands with sleeve glare and dark backgrounds (sampled across 164 photos in `ALL ENGLISH CARDS ONLY/`). |
| `github:Deliver-Different-Testing/pokemon-card-photos` | `raw.githubusercontent.com` | 25 | English eBay listing photos in PSA/CGC slabs and top-loaders across Base, Fossil, Team Rocket, XY, SM, SV, ME, and `30th` Celebration—includes 6 true `low_res`/`blurry` angled shots (`159–269 px`). |
| `github:Artur-Gar/pokemon-card-identification-computer-vision` | `raw.githubusercontent.com` | 24 | Messy real-world WOTC, e-Card, Call of Legends, and SM photos: hand-held, 90°/180° rotated slabs, laptop/comic/sticky-note backgrounds, and 7 true `low_res`/`blurry` captures (`168–363 px`). |
| `stevelohwc/pokemon_card_image_for_authenticity_classification` (HuggingFace, MIT) | Direct `resolve/main/` JPEGs | 22 | Authentic (`side=0, labels=1` per `labels.csv` / README) English `me01` Mega Evolution phone photos on a dim desk surface (commons, uncommons, reverse holos, trainers, holos). Counterfeit (`labels=0`) and basic energy photos were excluded. |
| `github:anneroyal/pokemon-card-images` | `raw.githubusercontent.com` | 18 | Modern English SV (`sv06`, `sv08.5`, `sv10`, `svp`) and Mega Evolution (`me01`–`me05`) ex / Stadium fronts photographed on a dark textured mat with holo glare. |
| `LeoTri/pokemon-card-photos` (`eval-ebay` config, HuggingFace, CC-BY-NC-4.0) | Direct `resolve/` URLs via viewer metadata | 18 | Real English raw photos spanning EX, Generations, SM, SWSH, SV, and `me01`/`me04`/`me06` (including full-art trainers, rainbow/gold secrets, and `404×540` `low_res`). Excluded French/foreign titles and clean digital scans. |
| `github:Bejochan/pokemon-card-value-analytic-tool` | `raw.githubusercontent.com` | 17 | Real desk, laptop-keyboard, tilted, reverse-holo, and webcam (`me2pt5-80__Togepi__oncam.webp`, `370×518` — visually corrected to **`sv08-070` Togepi**) photos from `backend/dataset/val_samples/` (`frontend/public/organic-cards/` duplicates were skipped). |
| `Alexleplusmeilleur/pokemon-card-dataset` (HuggingFace) | Direct `resolve/main/` JPEGs | 13 | Real Pixel phone photos with steep perspective skew, 90° rotation, holo glare, and dark backgrounds (visually corrected mislabeled folders such as `rotom_079_196_lost_origin` → **`sv01-070`**). |
| `github:suwungtandon/pokeCardDetection` | `raw.githubusercontent.com` | 12 | 8 single + 4 `multi_card` (`2`, `4`, `8`, and `8` card layouts) real EX/BW/XY English photos on a green mat with shadows and slight tilt. |
| `github:ZeeshanGeoPk/pokemon-card-detection` | `raw.githubusercontent.com` | 1 | `perrserker_firstgen_1.png` (`swsh2-127`, `413×553` `low_res` desk photo; other clean digital scans skipped). |
| `github:gael-gitgit/pokemon-card-detector` | `raw.githubusercontent.com` | 1 | `completed-my-sun-moon-alternate-art-collection` — 8-card English Cosmic Eclipse (`sm12`) Tag Team / GX Alt Art binder page with rainbow sleeve glare. |

### V2 Checked but Blocked, Rate-Limited, or Skipped

| Source | Status | Reason |
|---|---|---|
| HuggingFace `datasets-server.huggingface.co/rows` (during secondary probing) | **HTTP 429** | Rate-limited after fetching `LeoTri/eval-ebay` metadata (700 rows). Stopped hitting the viewer API immediately without workaround; used direct `resolve/main/` URLs for `stevelohwc` and `Alexleplusmeilleur` and skipped `lukassvihel`, `vwu142`, `heftyTuna`, and `turing552`. |
| `dimasreza/pokemondetector-fake-or-real-pokemoncards` (HuggingFace) | **HTTP 501** | Splits endpoint unavailable on HuggingFace viewer; skipped. |
| `tooni/pokemoncards` (HuggingFace) | **HTTP 501** | Rows endpoint unavailable on HuggingFace viewer; skipped. |
| `antokun/pokemon-card-segmentation` (HuggingFace) | No splits | Viewer exposes no splits; skipped. |
| `xxlillusion/card-lab-log` (GitHub, 186 webps) | Skipped | Contact-sheet sample showed mostly flat-cropped Japanese/Indonesian/English scans rather than real camera environments. |
| `Openverse API` (Flickr CC) | Skipped | API returned HTTP 200, but top results were predominantly event/crowd/meme photos or distant piles unsuitable for exact per-card ground truth. |
| `brassmonkey381/pokemon_card_scanner` & `masonmmorano/packcapture` (GitHub) | Skipped | Clean digital card images / set thumbnails, not real-world camera photos. |
| `0x4rch/gradeorskip` & `owengenge/Skewtle` (GitHub) | Skipped | Synthetic test fixtures / annotated UI screenshots. |
| `gael-gitgit/pokemon-card-detector` (`87lc.jpg`, `found-my-old-pokemon-card-binder`, `my-modern-alt-art-collection`, `Lot-n°3`) | Skipped after visual check | `87lc.jpg` and `Lot-n°3` are French; `found-my-old-pokemon-card-binder` contains a Japanese Lt. Surge's Raichu; `my-modern-alt-art-collection` contains `TG` / `cel25cc` cards absent from `docs/data/cards-meta.json.gz`. |
| `Alexleplusmeilleur` (`manglouton_12_12`, `drifloon_055_182`) | Skipped after visual check | `manglouton` is French (`Manglouton`); `drifloon_055_182` (`Pull` attack) did not match available entries in `docs/data/cards-meta.json.gz`. |
| `brandanl33` (`MEP 007/008/009`, `TG29/TG30`, late `SVP 191/209/210/212/217/218`, 2 dup angles) & `anneroyal` (`MEP 011/012`) & `Artur-Gar` (`swsh10tg-TG10/TG13/TG23`) | Skipped | Catalog gaps: `mep`, `swsh*tg`, and late `svp` promos are not present in `docs/data/cards-meta.json.gz`. |
| `Deliver-Different-Testing` (8 Japanese slabs, `cel25-25`, 1 dup, 1 cropped) | Skipped after visual check | Non-English cards, catalog gap (`cel25-25`), duplicate listing, and truncated frame. |
| `Artur-Gar` (`ancient_origins_inkay.jpg`, `florizare_base_set_2.jpg`, `elektek_base_set.jpg`) | Skipped | Clean digital scan and images with red-arrow / text overlays. |
| `LeoTri/eval-ebay` (6 sampled items) | Skipped after visual check | Clean white/black-background studio scans or watermarked images. |

### Reproducing V2

```bash
# Re-fetch the 186 verified V2 real_wild photos (<=1280px JPEG q=85, rw2_*.jpg)
python benchmarks/fetch_wild_photos_v2.py --skip-existing
```

Combined V1 + V2 active `real_wild` coverage: **265 photos** (`256 single` + `9 multi_card`; **18 `low_res`**, **15 `blurry`**, **44 `tilted`**, **15 `hand_held`**, **166 `glare`**, **170 `dark`**, **126 `sleeved`**, **196 `holo_foil`**, **93 `cluttered_bg`**, **30 `binder`**, **23 `promo_or_reprint`**).

