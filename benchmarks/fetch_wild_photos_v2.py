#!/usr/bin/env python3
"""Reproducibly download and resize the 186 verified V2 `real_wild` benchmark photos.

Reads `benchmarks/wild_sources_manifest_v2.json` and fetches each curated photo
from open, CAPTCHA-free public endpoints:
  - GitHub `raw.githubusercontent.com` single-file assets (10 repos)
  - HuggingFace direct `resolve/main/` image URLs (`stevelohwc`, `Alexleplusmeilleur`)
  - HuggingFace `datasets-server.huggingface.co/rows` (`LeoTri/pokemon-card-photos`, `eval-ebay`)

Every image is EXIF-transposed and resized so its longest side is <= 1280 px
(JPEG quality=85, optimize=True). All V2 files use the `rw2_` prefix so V1
`benchmarks/raw_photos/` assets remain untouched. Total V1+V2 size stays <= 60 MB.

Usage:
    python benchmarks/fetch_wild_photos_v2.py [--skip-existing]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "benchmarks" / "wild_sources_manifest_v2.json"
OUT_DIR = REPO_ROOT / "benchmarks" / "raw_photos"
MAX_SIDE = 1280
JPEG_QUALITY = 85


def _save_resized(img_bytes: bytes, out_path: Path) -> int:
    with Image.open(BytesIO(img_bytes)) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = img.size
        if max(w, h) > MAX_SIDE:
            scale = MAX_SIDE / max(w, h)
            img = img.resize(
                (int(round(w * scale)), int(round(h * scale))),
                Image.Resampling.LANCZOS,
            )
        img.save(out_path, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return out_path.stat().st_size


def _resolve_hf_row_url(fetch: dict, session: requests.Session) -> str | None:
    r = session.get(
        "https://datasets-server.huggingface.co/rows",
        params={
            "dataset": fetch["dataset"],
            "config": fetch["config"],
            "split": fetch["split"],
            "offset": fetch["row_idx"],
            "length": 1,
        },
        timeout=25,
    )
    if r.status_code != 200:
        print(f"  FAIL HF rows API {fetch['dataset']}[{fetch['row_idx']}]: HTTP {r.status_code}")
        return None
    rows = r.json().get("rows") or []
    if not rows:
        print(f"  FAIL HF empty row {fetch['dataset']}[{fetch['row_idx']}]")
        return None
    img = rows[0].get("row", {}).get("image") or {}
    return img.get("src")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch curated V2 real_wild Pokémon card benchmark photos.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip rw2_*.jpg files already present in benchmarks/raw_photos/",
    )
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        raise SystemExit(f"Missing manifest: {MANIFEST_PATH}")

    entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "PokemonCardScannerBenchmark/2.0"

    ok = 0
    failed = 0
    for item in entries:
        out_path = OUT_DIR / f"{item['id']}.jpg"
        if args.skip_existing and out_path.exists():
            ok += 1
            continue

        fetch = item.get("fetch") or {"kind": "url", "url": item["source_url"]}
        if fetch["kind"] == "url":
            url = fetch["url"]
        else:
            # Prefer cached direct HF resolve URL from source_url first to avoid viewer rate limits.
            url = item.get("source_url") or _resolve_hf_row_url(fetch, session)
        if not url:
            failed += 1
            continue

        try:
            resp = session.get(url, timeout=30)
            if resp.status_code != 200 and fetch["kind"] == "hf_rows":
                fallback_url = _resolve_hf_row_url(fetch, session)
                if fallback_url:
                    resp = session.get(fallback_url, timeout=30)
            if resp.status_code != 200:
                print(f"  FAIL download {item['id']}: HTTP {resp.status_code}")
                failed += 1
                continue
            _save_resized(resp.content, out_path)
            digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
            expected = item.get("sha256")
            if expected and digest != expected:
                print(f"  WARN sha256 mismatch {item['id']} (re-encoded JPEG may differ across Pillow versions)")
            ok += 1
        except Exception as exc:
            print(f"  ERR {item['id']}: {exc}")
            failed += 1

    v2_mb = sum(p.stat().st_size for p in OUT_DIR.glob("rw2_*.jpg")) / (1024 * 1024)
    total_mb = sum(p.stat().st_size for p in OUT_DIR.glob("*")) / (1024 * 1024)
    print(f"Fetched {ok}/{len(entries)} V2 real_wild photos (failed={failed}), v2={v2_mb:.2f} MB, total_raw={total_mb:.2f} MB")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
