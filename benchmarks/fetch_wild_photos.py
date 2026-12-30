#!/usr/bin/env python3
"""Reproducibly download and resize the 79 verified `real_wild` benchmark photos.

Reads `benchmarks/wild_sources_manifest.json` (generated during visual curation)
and fetches each image from open, CAPTCHA-free public APIs:
  - HuggingFace `datasets-server.huggingface.co/rows` (no bulk Parquet downloads)
  - GitHub `raw.githubusercontent.com` single-file raw assets

Every image is EXIF-transposed and resized so its longest side is <= 1280 px
(JPEG quality=85) to keep `benchmarks/raw_photos/` well under 35 MB.

Usage:
    python benchmarks/fetch_wild_photos.py [--skip-existing]
"""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "benchmarks" / "wild_sources_manifest.json"
OUT_DIR = REPO_ROOT / "benchmarks" / "raw_photos"
MAX_SIDE = 1280
JPEG_QUALITY = 85


def _save_resized(img_bytes: bytes, out_path: Path) -> int:
    with Image.open(BytesIO(img_bytes)) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = img.size
        if max(w, h) > MAX_SIDE:
            scale = MAX_SIDE / max(w, h)
            img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        img.save(out_path, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return out_path.stat().st_size


def _resolve_hf_row_url(item: dict, session: requests.Session) -> str | None:
    r = session.get(
        "https://datasets-server.huggingface.co/rows",
        params={
            "dataset": item["dataset"],
            "config": item["config"],
            "split": item["split"],
            "offset": item["row_idx"],
            "length": 1,
        },
        timeout=25,
    )
    if r.status_code != 200:
        print(f"  FAIL HF rows API {item['id']} ({item['dataset']}[{item['row_idx']}]): HTTP {r.status_code}")
        return None
    rows = r.json().get("rows") or []
    if not rows:
        print(f"  FAIL HF empty row {item['id']}")
        return None
    img = rows[0].get("row", {}).get("image") or {}
    return img.get("src")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch curated real_wild Pokémon card benchmark photos.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip files already present in benchmarks/raw_photos/")
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        raise SystemExit(f"Missing manifest: {MANIFEST_PATH}")

    entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "PokemonCardScannerBenchmark/1.0"

    ok = 0
    failed = 0
    for item in entries:
        out_path = OUT_DIR / f"{item['id']}.jpg"
        if args.skip_existing and out_path.exists():
            ok += 1
            continue
        url = item["url"] if item["kind"] == "url" else _resolve_hf_row_url(item, session)
        if not url:
            failed += 1
            continue
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code != 200:
                print(f"  FAIL download {item['id']}: HTTP {resp.status_code}")
                failed += 1
                continue
            _save_resized(resp.content, out_path)
            ok += 1
        except Exception as exc:
            print(f"  ERR {item['id']}: {exc}")
            failed += 1

    total_mb = sum(p.stat().st_size for p in OUT_DIR.glob("*.jpg")) / (1024 * 1024)
    print(f"Fetched {ok}/{len(entries)} real_wild photos (failed={failed}), size={total_mb:.2f} MB")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
