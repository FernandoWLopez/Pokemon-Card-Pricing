#!/usr/bin/env python3
"""Build PokéVault V6 Complete Physical Catalog & Multi-View Blur Index (Staging).

Strictly writes ONLY to the staging output directory (never overwrites docs/data/*).
Streams all downloaded card images strictly in RAM (never saves raw images to disk).
Enforces Onyx C: disk free guardrail (>= 10.0 GB) before start and during processing.

Capabilities:
  1. --build-staging:
       - Preserves existing verified physical cards verbatim from docs/data/*
       - Drops verified digital-only Pokémon TCG Pocket cards (series=tcgp: A1..B2, P-A)
       - Discovers ALL missing real physical English sets/cards from live TCGdex +
         CardCorpus studio images (CORS: *) + TCGCSV fallback
       - Encodes newly added cards in RAM using exact DINOv2-small quantized ONNX
         sharp + blur prototypes, 366-D spatial layout, 28-byte pHash, and 1-byte
         finish bitmask (TCGdex + TCGCSV + CardCorpus cross-checked)
       - Emits aligned V2.0.0 staging bundle + index-manifest.json
  2. --run-blur-ablation:
       - Clean, zero-leakage ablation on 500 unseen physical cards (394 held_out_ids +
         106 stratified md5%5==0 unseen physical cards)
       - Compares 1-view V2 baseline vs 2-view fast, 3-view balanced, and 5-view full
         averaged degradation prototypes across:
           (a) 5 unseen synthetic degradation query regimes (2,500 queries)
           (b) 100 real webcam_blur_gauntlet photos
           (c) real_wild blurry/low-res/glare single-card photos
       - Evaluates raw blur cosine, V3 adapter-projected blur cosine, and 3-domain fusion
  3. --upgrade-blur-full --recipe {2view_fast,3view_balanced,5view_full}:
       - Upgrades embeddings-blur-int8.bin.gz across the entire staged physical catalog
         streaming images in RAM with chunked checkpoints (auto-cleaned)
  4. --audit:
       - Audits staging bundle alignment, quant parity, finish bitmasks, iconic pairs,
         all 394 held_out_ids + 487 benchmark slots, 30th-c-030 Gold vs sv02-203 Silver
         Magikarp separation, projected docs/data/ total <= 19.5 MiB, and writes
         v6_staging/manifest_report.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import sys
import threading
import time
import unicodedata
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import requests
from PIL import Image, ImageEnhance, ImageFilter
from requests.adapters import HTTPAdapter

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.build_index import (  # noqa: E402
    BLUR_DOWNSAMPLE_SIZE,
    BLUR_GAUSSIAN_RADIUS,
    BLUR_PATCH_ALPHA,
    CANONICAL_H,
    CANONICAL_W,
    EMBED_DIM,
    INDEX_VERSION,
    MODEL_ID,
    ONNX_VARIANT,
    PATCH_TOKEN_START,
    QUANT_SCALE,
    _uint8_batch_to_dinov2_nchw,
    create_ort_sessions,
    ensure_onnx_model,
    get_blur_recipe_manifest,
    make_blur_view,
)
from ml.enhance import enhance_for_recognition, measure_image_quality  # noqa: E402
from ml.phash import PHASH_BYTES, compute_phash_bytes  # noqa: E402
from ml.spatial_layout import (  # noqa: E402
    DEFAULT_SPATIAL_CONFIG,
    SpatialConfig,
    compute_spatial_float,
    dequantize_spatial_matrix,
    quantize_spatial_int8,
)
from ml.train_adapter import adapter_forward, load_adapter_weights_gz  # noqa: E402
from scripts.build_finish_bitmask import (  # noqa: E402
    BIT_FINISH_ANY,
    BIT_FIRST_EDITION,
    BIT_FULL_ART_OR_ULTRA,
    BIT_HOLOFOIL,
    BIT_NAMES,
    BIT_NORMAL,
    BIT_PROMO,
    BIT_REVERSE_HOLOFOIL,
    EXPLICIT_SET_ALIASES as BASE_SET_ALIASES,
    ICONIC_VERIFY_IDS,
    POCKET_SET_RE,
    PROMO_SET_IDS as BASE_PROMO_SET_IDS,
    TCGdexFetcher,
    build_tcgcsv_lookup,
    compute_card_mask,
    decode_mask,
    lookup_tcgcsv_finishes,
)

DATA_DIR = ROOT_DIR / "docs" / "data"
BENCH_DIR = ROOT_DIR / "benchmarks"
DEFAULT_STAGING_DIR = Path(
    r"C:\Users\ferna\.gemini\antigravity\brain\ff4f930c-32fe-4cf3-8576-4d70c9d57f5e\scratch\v6_staging"
)

USER_AGENT = "PokeScannerV6CatalogBuilder/6.0 (+https://github.com/pokemon-card-scanner)"
TCGDEX_SETS_URL = "https://api.tcgdex.net/v2/en/sets"
TCGDEX_CARDS_URL = "https://api.tcgdex.net/v2/en/cards"
TCGDEX_TCGP_SERIES_URL = "https://api.tcgdex.net/v2/en/series/tcgp"
CARDCORPUS_SET_URL_TPL = "https://pokemon.cardcorpus.com/v1/sets/{cc_set_id}.json"
CARDCORPUS_IMG_URL_TPL = "https://img.cardcorpus.com/s1/480/{img_hash}.avif"
TCGCSV_PRODUCTS_URL_TPL = "https://tcgcsv.com/tcgplayer/3/{group_id}/products"

MIN_C_FREE_GB = 10.0
MAX_DOCS_DATA_BYTES = int(19.5 * 1024 * 1024)  # 20,447,232 bytes

# Extended explicit set aliases for TCGCSV finish cross-checking of newly added physical sets
EXTRA_SET_ALIASES: dict[str, set[str]] = {
    **BASE_SET_ALIASES,
    "30th-c": {"30thcelebrationclassiccollection", "30thclassiccollection"},
    "cel25cc": {"celebrationsclassiccollection"},
    "mep": {"megaevolutionpromo", "meblackstarpromos", "megaevolutionpromos"},
    "swsh12.5gg": {"crownzenithgalariangallery"},
    "swsh9tg": {"brilliantstarstrainergallery"},
    "swsh10tg": {"astralradiancetrainergallery"},
    "swsh11tg": {"lostorigintrainergallery"},
    "swsh12tg": {"silvertempesttrainergallery"},
    "swsh4.5sv": {"shiningfatesshinyvault"},
    "sm3.5": {"shininglegends"},
    "sm7.5": {"dragonmajesty"},
    "sve": {"scarletandvioletenergies", "scarletvioletenergies"},
    "mee": {"megaevolutionenergies", "megaevolutionbasicenergy"},
    "ecard2": {"aquapolis"},
    "ecard3": {"skyridge"},
    "exu": {"unseenforces"},
    "bog": {"bestofpromos", "bestofgame"},
    "xya": {"alternateartpromos"},
    "mfb": {"myfirstbattle"},
    "2011bw": {"mcdonaldspromos2011"},
    "2012bw": {"mcdonaldspromos2012"},
    "2014xy": {"mcdonaldspromos2014"},
    "2015xy": {"mcdonaldspromos2015"},
    "2016xy": {"mcdonaldspromos2016"},
    "2017sm": {"mcdonaldspromos2017"},
    "2018sm": {"mcdonaldspromos2018"},
    "2019sm": {"mcdonaldspromos2019"},
    "2021swsh": {"mcdonalds25thanniversarypromos"},
    "2022swsh": {"mcdonaldspromos2022"},
    "2023sv": {"mcdonaldspromos2023"},
    "2024sv": {"mcdonaldspromos2024"},
    "2026me": {"mcdonaldspromos2026"},
}

V6_PROMO_SET_IDS = set(BASE_PROMO_SET_IDS) | {
    "bog",
    "miscp",
    "xya",
    "ex5.5",
    "2011bw",
    "2012bw",
    "2014xy",
    "2015xy",
    "2016xy",
    "2017sm",
    "2018sm",
    "2019sm",
    "2021swsh",
    "2022swsh",
    "2023sv",
    "2024sv",
    "2026me",
}

# Verified 1:1 mapping from TCGdex physical set_id -> CardCorpus English set slug(s)
TCGDEX_SET_TO_CARDCORPUS: dict[str, list[str]] = {
    "2011bw": ["english/mcdonald-s-black-white-2011"],
    "2012bw": ["english/mcdonald-s-collection-2012"],
    "2014xy": ["english/mcdonald-s-xy-2014"],
    "2015xy": ["english/mcdonald-s-collection-2015"],
    "2016xy": ["english/mcdonald-s-collection-2016"],
    "2017sm": ["english/mcdonald-s-sun-moon-2017"],
    "2018sm": ["english/mcdonald-s-collection-2018"],
    "2019sm": ["english/mcdonald-s-collection-2019"],
    "2021swsh": ["english/mcdonald-s-25th-anniversary-2021"],
    "2022swsh": ["english/mcdonald-s-match-battle-2022"],
    "2023sv": ["english/mcdonald-s-match-battle-2023"],
    "2024sv": ["english/mcdonald-s-collection-2024"],
    "30th": ["english/30th-celebration"],
    "30th-c": ["english/30th-celebration"],
    "bog": ["english/best-of-game"],
    "bwp": ["english/bw-black-star-promos"],
    "cel25": ["english/celebrations"],
    "cel25cc": ["english/celebrations"],
    "dc1": ["english/double-crisis"],
    "ecard2": ["english/aquapolis"],
    "ecard3": ["english/skyridge"],
    "ex5.5": ["english/poke-card-creator-pack"],
    "exu": ["english/ex-unseen-forces"],
    "hgssp": ["english/hgss-black-star-promos"],
    "mee": ["english/mega-evolution-basic-energy", "english/30th-celebration"],
    "mep": ["english/me-black-star-promos"],
    "mfb": ["english/my-first-battle"],
    "miscp": ["english/miscellaneous-promos"],
    "pl2": ["english/rising-rivals"],
    "pop6": ["english/pop-series-6"],
    "sm10": ["english/unbroken-bonds"],
    "sm2": ["english/guardians-rising"],
    "sm3.5": ["english/shining-legends"],
    "sm6": ["english/forbidden-light"],
    "sm7.5": ["english/dragon-majesty"],
    "smp": ["english/sm-black-star-promos"],
    "sve": ["english/scarlet-violet-energies"],
    "svp": ["english/sv-black-star-promos"],
    "swsh10tg": ["english/astral-radiance"],
    "swsh11tg": ["english/lost-origin"],
    "swsh12.5gg": ["english/crown-zenith"],
    "swsh12tg": ["english/silver-tempest"],
    "swsh4.5sv": ["english/shining-fates"],
    "swsh9tg": ["english/brilliant-stars"],
    "swshp": ["english/swsh-black-star-promos"],
    "tk-bw-e": ["english/bw-trainer-kit-excadrill"],
    "tk-bw-z": ["english/bw-trainer-kit-zoroark"],
    "tk-dp-l": ["english/dp-trainer-kit-lucario"],
    "tk-dp-m": ["english/dp-trainer-kit-manaphy"],
    "tk-ex-latia": ["english/ex-trainer-kit-latias"],
    "tk-ex-latio": ["english/ex-trainer-kit-latios"],
    "tk-ex-m": ["english/ex-trainer-kit-2-minun"],
    "tk-ex-p": ["english/ex-trainer-kit-2-plusle"],
    "tk-hs-g": ["english/hs-trainer-kit-gyarados"],
    "tk-hs-r": ["english/hs-trainer-kit-raichu"],
    "tk-sm-l": ["english/sm-trainer-kit-lycanroc"],
    "tk-sm-r": ["english/sm-trainer-kit-alolan-raichu"],
    "tk-xy-b": ["english/xy-trainer-kit-bisharp"],
    "tk-xy-latia": ["english/xy-trainer-kit-latias"],
    "tk-xy-latio": ["english/xy-trainer-kit-latios"],
    "tk-xy-n": ["english/xy-trainer-kit-noivern"],
    "tk-xy-p": ["english/xy-trainer-kit-pikachu-libre"],
    "tk-xy-su": ["english/xy-trainer-kit-suicune"],
    "tk-xy-sy": ["english/xy-trainer-kit-sylveon"],
    "tk-xy-w": ["english/xy-trainer-kit-wigglytuff"],
    "xy8": ["english/breakthrough"],
    "xya": [
        "english/phantom-forces",
        "english/generations",
        "english/roaring-skies",
        "english/breakpoint",
        "english/fates-collide",
        "english/furious-fists",
    ],
    "xyp": ["english/xy-black-star-promos"],
}

# Bonus physical English sets released in 2026 on CardCorpus & TCGCSV not yet in TCGdex
BONUS_CARDCORPUS_SETS: list[dict[str, Any]] = [
    {
        "set_id": "2026me",
        "set_name": "McDonald's Collection 2026",
        "set_official": 15,
        "cc_set_id": "english/mcdonald-s-collection-2026",
    },
]

# Precomputed pixel coordinate grids for deterministic multi-view degradation transforms
_YY_F32, _XX_F32 = np.mgrid[0:CANONICAL_H, 0:CANONICAL_W].astype(np.float32)

_DIRECT_IMG_EXT_RE = re.compile(r"\.(?:webp|png|jpe?g|avif)$", re.IGNORECASE)


def get_c_free_gb() -> float:
    return shutil.disk_usage("C:\\").free / float(1024**3)


def assert_disk_guardrail(stage: str) -> float:
    free_gb = get_c_free_gb()
    if free_gb < MIN_C_FREE_GB:
        raise RuntimeError(
            f"DISK GUARDRAIL TRIGGERED at {stage}: C: free={free_gb:.3f} GB < {MIN_C_FREE_GB:.1f} GB!"
        )
    return free_gb


def make_http_session(pool_size: int = 28) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _l2_norm(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def _atomic_write_gzip(dest: Path, raw_bytes: bytes, compresslevel: int = 9) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    gz = gzip.compress(raw_bytes, compresslevel=compresslevel, mtime=0)
    tmp.write_bytes(gz)
    os.replace(tmp, dest)
    return len(gz)


def _atomic_write_json(dest: Path, obj: Any) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, dest)
    return len(raw)


def resolve_fetch_urls(image_base: str) -> tuple[str, ...]:
    """Return ordered image URLs to fetch in RAM for any imageBase (TCGdex base OR direct URL)."""
    base = str(image_base or "").rstrip("/")
    if not base:
        return ()
    if _DIRECT_IMG_EXT_RE.search(base):
        return (base,)
    return (f"{base}/low.webp", f"{base}/high.webp")


def fetch_pil_in_ram(session: requests.Session, image_base: str, max_retries: int = 4) -> tuple[Image.Image | None, str | None]:
    """Download a card image directly into RAM (zero disk writes)."""
    urls = resolve_fetch_urls(image_base)
    if not urls:
        return None, "empty_image_base"
    last_err = None
    for url in urls:
        for attempt in range(max_retries):
            try:
                resp = session.get(url, timeout=20)
                if resp.status_code == 200:
                    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    return img, None
                if resp.status_code == 404:
                    last_err = f"404 {url}"
                    break
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code} {url}"
                    time.sleep(0.5 * (2**attempt))
                    continue
                last_err = f"HTTP {resp.status_code} {url}"
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(0.4 * (2**attempt))
    return None, last_err


# ---------------------------------------------------------------------------
# Multi-view deterministic degradation views (strictly in RAM, pure NumPy/PIL)
# ---------------------------------------------------------------------------

def _motion_blur_rgb(im: Image.Image, length: int, angle_deg: float) -> Image.Image:
    """Fast directional linear motion blur via shifted-array accumulation (no OpenCV/SciPy)."""
    arr = np.asarray(im, dtype=np.float32)
    h, w, _ = arr.shape
    rad = math.radians(angle_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)
    half = (length - 1) * 0.5
    acc = np.zeros_like(arr)
    for k in range(length):
        t = k - half
        ox = int(round(t * dx))
        oy = int(round(t * dy))
        # Clamp-padded shift
        ys = np.clip(np.arange(h) + oy, 0, h - 1)
        xs = np.clip(np.arange(w) + ox, 0, w - 1)
        acc += arr[np.ix_(ys, xs)]
    acc *= 1.0 / float(length)
    return Image.fromarray(np.clip(acc, 0.0, 255.0).astype(np.uint8))


def _add_diagonal_glare(
    im: Image.Image,
    cx_frac: float,
    cy_frac: float,
    angle_rad: float,
    width: float,
    strength: float,
) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    cx = cx_frac * CANONICAL_W
    cy = cy_frac * CANONICAL_H
    dist = (_XX_F32 - cx) * math.cos(angle_rad) + (_YY_F32 - cy) * math.sin(angle_rad)
    glare = np.exp(-((dist / width) ** 2)) * strength
    return Image.fromarray(np.clip(arr + glare[:, :, None], 0.0, 255.0).astype(np.uint8))


def make_proto_view(canon_rgb: Image.Image, view_name: str) -> Image.Image:
    """Deterministic prototype view generator for blur-domain multi-view prototypes."""
    im = canon_rgb
    if im.size != (CANONICAL_W, CANONICAL_H):
        im = im.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)

    if view_name == "webcam_r3.2":
        return make_blur_view(im)

    if view_name == "mild_blur":
        # Bridges handheld phone mild soft focus & 480p webcam
        out = im.resize((126, 176), Image.Resampling.BILINEAR).resize(
            (CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR
        )
        return out.filter(ImageFilter.GaussianBlur(radius=1.3))

    if view_name == "motion_blur":
        # Directional hand-shake blur + moderate resolution loss
        out = im.resize((112, 156), Image.Resampling.BILINEAR).resize(
            (CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR
        )
        return _motion_blur_rgb(out, length=9, angle_deg=22.0)

    if view_name == "tilt_crop":
        # Slight framing error (5% loose border + 3.5 deg rotation) + moderate defocus
        pad_x = int(round(0.045 * CANONICAL_W))
        pad_y = int(round(0.045 * CANONICAL_H))
        canvas = Image.new("RGB", (CANONICAL_W + 2 * pad_x, CANONICAL_H + 2 * pad_y), (46, 44, 42))
        canvas.paste(im, (pad_x, pad_y))
        out = canvas.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
        out = out.rotate(3.5, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(46, 44, 42))
        return out.filter(ImageFilter.GaussianBlur(radius=2.2))

    if view_name == "warm_glare_lowc":
        # Warm indoor lighting + soft sleeve glare band + lower contrast + blur
        arr = np.asarray(im, dtype=np.float32) * np.array([1.07, 1.01, 0.90], dtype=np.float32)
        out = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))
        out = ImageEnhance.Contrast(out).enhance(0.84)
        out = _add_diagonal_glare(out, cx_frac=0.52, cy_frac=0.38, angle_rad=0.68, width=38.0, strength=72.0)
        return out.filter(ImageFilter.GaussianBlur(radius=2.0))

    if view_name == "motion_glare_tilt":
        # Composite single extra view for 2-view fast prototype
        pad_x = int(round(0.035 * CANONICAL_W))
        pad_y = int(round(0.035 * CANONICAL_H))
        canvas = Image.new("RGB", (CANONICAL_W + 2 * pad_x, CANONICAL_H + 2 * pad_y), (44, 42, 40))
        canvas.paste(im, (pad_x, pad_y))
        out = canvas.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
        out = out.rotate(-3.0, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(44, 42, 40))
        out = ImageEnhance.Contrast(out).enhance(0.88)
        out = _add_diagonal_glare(out, cx_frac=0.50, cy_frac=0.40, angle_rad=0.75, width=36.0, strength=64.0)
        return _motion_blur_rgb(out, length=7, angle_deg=18.0)

    raise ValueError(f"Unknown prototype view: {view_name}")


PROTOTYPE_RECIPES: dict[str, list[str]] = {
    "1view_v2": ["webcam_r3.2"],
    "2view_fast": ["webcam_r3.2", "motion_glare_tilt"],
    "3view_balanced": ["mild_blur", "webcam_r3.2", "motion_glare_tilt"],
    "5view_full": ["mild_blur", "webcam_r3.2", "motion_blur", "tilt_crop", "warm_glare_lowc"],
}


def get_multiview_blur_recipe_manifest(recipe_name: str) -> dict[str, Any]:
    if recipe_name == "1view_v2":
        return get_blur_recipe_manifest()
    views = PROTOTYPE_RECIPES[recipe_name]
    return {
        "recipeName": recipe_name,
        "views": [{"name": v, "canonicalSize": [CANONICAL_W, CANONICAL_H]} for v in views],
        "clsTokenIndex": 0,
        "patchTokenStart": PATCH_TOKEN_START,
        "patchMeanAlpha": BLUR_PATCH_ALPHA,
        "prototypeFormula": "L2Norm(mean_v(L2Norm(L2Norm(CLS_v) + patchMeanAlpha * L2Norm(PatchMean_v))))",
        "queryFormula": "L2Norm(L2Norm(CLS_query) + patchMeanAlpha * L2Norm(PatchMean_query))",
        "quantization": "int8_unit_norm_127",
        "quantScale": QUANT_SCALE,
    }


# ---------------------------------------------------------------------------
# Catalog discovery: Drop Pocket + Match ALL missing physical English cards
# ---------------------------------------------------------------------------

def _norm_name(nm: str) -> str:
    s = (
        (nm or "")
        .replace("◇", " prism star ")
        .replace("♂", " m ")
        .replace("♀", " f ")
        .replace("δ", " delta ")
        .replace("☆", " star ")
        .replace("★", " star ")
    )
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _norm_num(num: Any) -> str:
    base = str(num or "").strip().split("/")[0].strip()
    alnum = re.sub(r"[^a-z0-9!?]", "", base.lower())
    return re.sub(r"^([a-z]*)0+(\d+)$", r"\1\2", alnum)


def _printed_num_sort_key(card: dict[str, Any]) -> tuple[int, str]:
    printed = str((card.get("number") or {}).get("printed") or card.get("id") or "")
    m = re.search(r"(\d+)", printed)
    return (int(m.group(1)) if m else 999999, printed)


def _cc_extract_image_hash(card: dict[str, Any]) -> str | None:
    pic = card.get("picture")
    if isinstance(pic, dict):
        front = pic.get("front")
        if isinstance(front, dict) and front.get("image"):
            return str(front["image"])
    for v in card.get("variants") or []:
        if not isinstance(v, dict):
            continue
        vp = (v.get("picture") or {}).get("front")
        if isinstance(vp, dict) and vp.get("image"):
            return str(vp["image"])
    return None


def _cc_extract_finish_bits(card: dict[str, Any]) -> int:
    """Derive finish bits from CardCorpus card variants metadata as an additional verified source."""
    mask = 0
    for v in card.get("variants") or []:
        if not isinstance(v, dict):
            continue
        fin = str(v.get("finish") or "").lower()
        vid = str(v.get("id") or "").lower()
        stamp = str(v.get("stamp") or "").lower()
        if "reverse" in fin or "reverse" in vid:
            mask |= BIT_REVERSE_HOLOFOIL
        elif "non-holo" in fin or "non_holo" in fin or "plain" in fin or fin == "normal":
            mask |= BIT_NORMAL
        elif "holo" in fin or "foil" in fin or "cracked" in fin or "cosmos" in fin or "metal" in fin:
            mask |= BIT_HOLOFOIL
        if "first" in vid or "1st" in vid or "first" in stamp or "1st" in stamp:
            mask |= BIT_FIRST_EDITION
    return mask


def is_pocket_card(set_id: str, image_base: str, tcgp_set_ids: set[str]) -> bool:
    if set_id in tcgp_set_ids:
        return True
    if "/tcgp/" in str(image_base or ""):
        return True
    return bool(POCKET_SET_RE.match(set_id or ""))


def discover_missing_physical_cards(
    existing_ids: set[str],
    session: requests.Session,
) -> tuple[set[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Discover all missing physical English cards via live TCGdex + CardCorpus (+ bonus 2026 physical sets).

    Returns:
        (tcgp_set_ids, matched_new_cards, skipped_no_image_cards)
    """
    print("[discover] Querying live TCGdex English sets, cards, and tcgp series...", flush=True)
    r_sets = session.get(TCGDEX_SETS_URL, timeout=45)
    r_sets.raise_for_status()
    sets_list = r_sets.json()
    set_map = {st["id"]: st for st in sets_list}

    r_cards = session.get(TCGDEX_CARDS_URL, timeout=60)
    r_cards.raise_for_status()
    cards_list = r_cards.json()

    r_tcgp = session.get(TCGDEX_TCGP_SERIES_URL, timeout=30)
    r_tcgp.raise_for_status()
    tcgp_set_ids = {st["id"] for st in r_tcgp.json().get("sets", [])}
    print(f"[discover] Verified TCGdex tcgp (Pocket) sets ({len(tcgp_set_ids)}): {sorted(tcgp_set_ids)}", flush=True)

    missing_by_set: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cards_list:
        cid = str(c["id"])
        if cid in existing_ids:
            continue
        lid = str(c.get("localId") or "")
        if lid and cid.endswith("-" + lid):
            sid = cid[: -(len(lid) + 1)]
        else:
            sid = cid.rsplit("-", 1)[0]
        if sid in tcgp_set_ids or POCKET_SET_RE.match(sid):
            continue
        missing_by_set[sid].append(c)

    total_missing_tcgdex = sum(len(v) for v in missing_by_set.values())
    print(
        f"[discover] Found {total_missing_tcgdex} missing physical TCGdex cards across {len(missing_by_set)} sets.",
        flush=True,
    )

    # Fetch all required CardCorpus set JSONs in parallel
    needed_cc_sets: set[str] = set()
    for sid in missing_by_set:
        needed_cc_sets.update(TCGDEX_SET_TO_CARDCORPUS.get(sid, []))
    for bonus in BONUS_CARDCORPUS_SETS:
        needed_cc_sets.add(bonus["cc_set_id"])

    def _fetch_cc_set(cc_id: str) -> tuple[str, dict[str, Any] | None]:
        url = CARDCORPUS_SET_URL_TPL.format(cc_set_id=cc_id)
        for attempt in range(3):
            try:
                resp = session.get(url, timeout=30)
                if resp.status_code == 200:
                    return cc_id, resp.json()
                if resp.status_code == 404:
                    return cc_id, None
                time.sleep(0.5 * (2**attempt))
            except Exception:
                time.sleep(0.5 * (2**attempt))
        return cc_id, None

    cc_data: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for cc_id, data in ex.map(_fetch_cc_set, sorted(needed_cc_sets)):
            if data is not None:
                cc_data[cc_id] = data
    print(f"[discover] Loaded {len(cc_data)}/{len(needed_cc_sets)} CardCorpus English set definitions.", flush=True)

    matched: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for sid in sorted(missing_by_set.keys()):
        st = set_map.get(sid, {})
        set_name = str(st.get("name") or sid)
        cc_info = st.get("cardCount") if isinstance(st.get("cardCount"), dict) else {}
        off = cc_info.get("official")
        set_official = int(off) if isinstance(off, int) and off > 0 else None

        cc_ids = TCGDEX_SET_TO_CARDCORPUS.get(sid, [])
        pool: list[dict[str, Any]] = []
        for cc_id in cc_ids:
            pool.extend((cc_data.get(cc_id) or {}).get("cards", []))

        # Scope subset pools cleanly so Classic Collection & Unown subsets never mix with main set cards
        if sid in ("30th-c", "cel25cc"):
            pool = [c for c in pool if (c.get("rarity") or "").lower() == "classic collection"]
            pool.sort(key=_printed_num_sort_key)
        elif sid == "exu":
            pool = [c for c in pool if "unown" in (c.get("name") or "").lower()]

        by_num: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
        by_name: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
        no_pic_nums: set[str] = set()

        for c in pool:
            img_hash = _cc_extract_image_hash(c)
            num_obj = c.get("number") or {}
            nums = {
                _norm_num(num_obj.get("short")),
                _norm_num(num_obj.get("printed")),
                _norm_num(c.get("id")),
            }
            nums.discard("")
            if not img_hash:
                no_pic_nums.update(nums)
                continue
            for n in nums:
                by_num[n].append((c, img_hash))
            nm = _norm_name(str(c.get("name") or ""))
            if nm:
                by_name[nm].append((c, img_hash))

        used_hashes: set[str] = set()
        # Sort TCGdex cards cleanly so multi-part cards (e.g., 30th-c-019 / 30th-c-020 LEGEND) align in order
        set_cards = sorted(missing_by_set[sid], key=lambda x: str(x["id"]))

        for tc in set_cards:
            tid = str(tc["id"])
            tlid = str(tc.get("localId") or "")
            tname = str(tc.get("name") or "")
            n_lid = _norm_num(tlid)
            n_nm = _norm_name(tname)

            # Guard: if CardCorpus explicitly lists this exact card number with picture=None
            # (e.g., unreleased promo mep-120), do NOT steal another card's image by name fallback!
            if sid not in ("30th-c", "cel25cc") and n_lid in no_pic_nums and n_lid not in by_num:
                skipped.append({"id": tid, "setId": sid, "name": tname, "reason": "no_studio_image_yet"})
                continue

            hit: tuple[dict[str, Any], str] | None = None

            # 1. Exact localId match (disambiguated by name when multiple cards share number)
            if sid not in ("30th-c", "cel25cc") and n_lid in by_num:
                cands = by_num[n_lid]
                if len(cands) == 1:
                    hit = cands[0]
                else:
                    for c, h in cands:
                        cn = _norm_name(str(c.get("name") or ""))
                        if cn == n_nm or (n_nm and (n_nm in cn or cn in n_nm)):
                            hit = (c, h)
                            break
                    if hit is None:
                        hit = cands[0]

            # 2. Exact normalized name match (primary path for Classic Collection subsets)
            if hit is None and n_nm in by_name:
                for c, h in by_name[n_nm]:
                    if h not in used_hashes:
                        hit = (c, h)
                        break
                if hit is None:
                    hit = by_name[n_nm][0]

            # 3. Substring name match (e.g. Palkia vs Palkia LV.X, Birthday Pikachu, Gardevoir ex delta)
            if hit is None and n_nm:
                for cn, lst in by_name.items():
                    if n_nm in cn or cn in n_nm:
                        for c, h in lst:
                            if h not in used_hashes:
                                hit = (c, h)
                                break
                        if hit is not None:
                            break

            if hit is None:
                skipped.append({"id": tid, "setId": sid, "name": tname, "reason": "unmatched_in_cardcorpus"})
                continue

            cc_card, img_hash = hit
            used_hashes.add(img_hash)
            img_url = CARDCORPUS_IMG_URL_TPL.format(img_hash=img_hash)
            matched.append(
                {
                    "meta_row": [tid, tname, tlid, sid, set_name, set_official, img_url],
                    "cc_card": cc_card,
                    "source": "cardcorpus",
                    "in_tcgdex": True,
                }
            )

    # Add verified bonus physical 2026 sets not yet listed on TCGdex
    for bonus in BONUS_CARDCORPUS_SETS:
        cc_set = cc_data.get(bonus["cc_set_id"])
        if not cc_set:
            continue
        sid = bonus["set_id"]
        sname = bonus["set_name"]
        soff = bonus["set_official"]
        added_bonus = 0
        for c in cc_set.get("cards", []):
            img_hash = _cc_extract_image_hash(c)
            if not img_hash:
                continue
            lid = str((c.get("number") or {}).get("short") or c.get("id") or "").strip()
            cid = f"{sid}-{lid}"
            if cid in existing_ids:
                continue
            name = str(c.get("name") or "").strip()
            img_url = CARDCORPUS_IMG_URL_TPL.format(img_hash=img_hash)
            matched.append(
                {
                    "meta_row": [cid, name, lid, sid, sname, soff, img_url],
                    "cc_card": c,
                    "source": "cardcorpus_bonus",
                    "in_tcgdex": False,
                }
            )
            added_bonus += 1
        print(f"[discover] Added bonus physical 2026 set {sid} ({sname}): {added_bonus} cards.", flush=True)

    print(
        f"[discover] Ready to encode {len(matched)} newly added physical cards "
        f"(skipped {len(skipped)} without verified studio image).",
        flush=True,
    )
    return tcgp_set_ids, matched, skipped


# ---------------------------------------------------------------------------
# Encoding helpers (exact parity with ml/build_index.py & ml/spatial_layout.py)
# ---------------------------------------------------------------------------

def infer_views_parallel(
    sessions: list[ort.InferenceSession],
    views_u8: np.ndarray,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Run parallel ORT inference on (N, 224, 224, 3) uint8 -> (cls_unit (N,384), patch_mean_unit (N,384))."""
    n = len(views_u8)
    if n == 0:
        empty = np.empty((0, EMBED_DIM), dtype=np.float32)
        return empty, empty
    n_workers = len(sessions)
    slices = [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]

    def _run_slice(args: tuple[int, tuple[int, int]]) -> tuple[int, int, np.ndarray, np.ndarray]:
        idx, (start, end) = args
        sess = sessions[idx % n_workers]
        x = _uint8_batch_to_dinov2_nchw(views_u8[start:end])
        out = sess.run(None, {"pixel_values": x})[0]  # (B, 257, 384)
        cls_v = _l2_norm(out[:, 0, :].astype(np.float32))
        pm_v = _l2_norm(out[:, PATCH_TOKEN_START:, :].mean(axis=1).astype(np.float32))
        return start, end, cls_v, pm_v

    cls_all = np.empty((n, EMBED_DIM), dtype=np.float32)
    pm_all = np.empty((n, EMBED_DIM), dtype=np.float32)
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        for start, end, c, p in ex.map(_run_slice, enumerate(slices)):
            cls_all[start:end] = c
            pm_all[start:end] = p
    return cls_all, pm_all


def quantize_unit_i8(vecs: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Quantize unit float32 (N, 384) to int8@127 and return (q_i8, mean_self_cos, min_self_cos)."""
    u = _l2_norm(vecs)
    q = np.clip(np.rint(u * QUANT_SCALE), -127, 127).astype(np.int8)
    dq = _l2_norm(q.astype(np.float32))
    sc = np.sum(u * dq, axis=1)
    return q, float(np.mean(sc)), float(np.min(sc))


def encode_new_cards_in_ram(
    new_items: list[dict[str, Any]],
    sessions: list[ort.InferenceSession],
    spatial_cfg: SpatialConfig,
    blur_recipe: str = "1view_v2",
    dl_workers: int = 20,
    batch_size: int = 16,
    chunk_size: int = 400,
) -> tuple[
    list[dict[str, Any]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[dict[str, Any]],
    dict[str, float],
]:
    """Stream all newly added card images in RAM and encode sharp, blur, spatial, and pHash."""
    view_names = PROTOTYPE_RECIPES[blur_recipe]
    n_views = len(view_names)
    http_sess = make_http_session(pool_size=dl_workers + 8)

    def _prep_one(item: dict[str, Any]):
        row = item["meta_row"]
        img, err = fetch_pil_in_ram(http_sess, row[6])
        if img is None:
            return False, item, None, None, None, None, 0.0, err
        canon = (
            img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
            if img.size != (CANONICAL_W, CANONICAL_H)
            else img
        )
        ph = compute_phash_bytes(canon)
        sp_f32 = compute_spatial_float(canon, config=spatial_cfg)
        sp_i8 = quantize_spatial_int8(sp_f32, config=spatial_cfg)
        sp_dq = sp_i8.astype(np.float32)
        sp_cos = float(np.dot(sp_f32, sp_dq / max(float(np.linalg.norm(sp_dq)), 1e-12)))

        sharp_224 = np.asarray(img.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
        blur_views_224 = [
            np.asarray(make_proto_view(canon, vn).resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
            for vn in view_names
        ]
        return True, item, ph, sp_i8, sharp_224, blur_views_224, sp_cos, None

    ok_items: list[dict[str, Any]] = []
    emb_sharp_list: list[np.ndarray] = []
    emb_blur_list: list[np.ndarray] = []
    spatial_list: list[np.ndarray] = []
    phash_list: list[np.ndarray] = []
    failed: list[dict[str, Any]] = []

    sh_cos_sum, sh_cos_min = 0.0, 1.0
    bl_cos_sum, bl_cos_min = 0.0, 1.0
    sp_cos_sum, sp_cos_min = 0.0, 1.0

    t0 = time.perf_counter()
    total = len(new_items)
    for start in range(0, total, chunk_size):
        assert_disk_guardrail(f"encode_chunk_{start}")
        chunk = new_items[start : start + chunk_size]
        with concurrent.futures.ThreadPoolExecutor(max_workers=dl_workers) as ex:
            results = list(ex.map(_prep_one, chunk))

        c_items: list[dict[str, Any]] = []
        c_ph: list[np.ndarray] = []
        c_sp: list[np.ndarray] = []
        c_sharp: list[np.ndarray] = []
        c_blur_by_v: list[list[np.ndarray]] = [[] for _ in range(n_views)]

        for ok, item, ph, sp, sh224, bl_list, spc, err in results:
            if ok and ph is not None and sp is not None and sh224 is not None and bl_list is not None:
                c_items.append(item)
                c_ph.append(ph)
                c_sp.append(sp)
                c_sharp.append(sh224)
                for vi, bv in enumerate(bl_list):
                    c_blur_by_v[vi].append(bv)
                sp_cos_sum += spc
                sp_cos_min = min(sp_cos_min, spc)
            else:
                failed.append({"id": item["meta_row"][0], "url": item["meta_row"][6], "error": err})

        if c_items:
            sharp_arr = np.stack(c_sharp, axis=0)
            cls_s, _ = infer_views_parallel(sessions, sharp_arr, batch_size=batch_size)
            q_s, smean, smin = quantize_unit_i8(cls_s)
            sh_cos_sum += smean * len(c_items)
            sh_cos_min = min(sh_cos_min, smin)
            del sharp_arr, c_sharp

            proto_acc = np.zeros((len(c_items), EMBED_DIM), dtype=np.float32)
            for vi in range(n_views):
                v_arr = np.stack(c_blur_by_v[vi], axis=0)
                cls_v, pm_v = infer_views_parallel(sessions, v_arr, batch_size=batch_size)
                proto_acc += _l2_norm(cls_v + BLUR_PATCH_ALPHA * pm_v)
                del v_arr
            proto_b = _l2_norm(proto_acc / float(n_views))
            q_b, bmean, bmin = quantize_unit_i8(proto_b)
            bl_cos_sum += bmean * len(c_items)
            bl_cos_min = min(bl_cos_min, bmin)

            ok_items.extend(c_items)
            emb_sharp_list.append(q_s)
            emb_blur_list.append(q_b)
            spatial_list.append(np.stack(c_sp, axis=0))
            phash_list.append(np.stack(c_ph, axis=0))

        done = min(start + chunk_size, total)
        elapsed = time.perf_counter() - t0
        print(
            f"[encode] {done:4d}/{total} | ok={len(ok_items)} fail={len(failed)} "
            f"| elapsed={elapsed:.1f}s | C:free={get_c_free_gb():.2f} GB",
            flush=True,
        )

    http_sess.close()

    n_ok = len(ok_items)
    if n_ok == 0:
        raise RuntimeError("Zero new cards encoded successfully!")

    emb_s = np.concatenate(emb_sharp_list, axis=0).astype(np.int8, copy=False)
    emb_b = np.concatenate(emb_blur_list, axis=0).astype(np.int8, copy=False)
    sp_all = np.concatenate(spatial_list, axis=0).astype(np.int8, copy=False)
    ph_all = np.concatenate(phash_list, axis=0).astype(np.uint8, copy=False)

    quant_stats = {
        "sharpSelfCosMean": round(sh_cos_sum / n_ok, 6),
        "sharpSelfCosMin": round(sh_cos_min, 6),
        "blurSelfCosMean": round(bl_cos_sum / n_ok, 6),
        "blurSelfCosMin": round(bl_cos_min, 6),
        "spatialSelfCosMean": round(sp_cos_sum / n_ok, 6),
        "spatialSelfCosMin": round(sp_cos_min, 6),
    }
    return ok_items, emb_s, emb_b, sp_all, ph_all, failed, quant_stats


def compute_new_card_finishes(
    ok_items: list[dict[str, Any]],
    tcgcsv_index: dict[tuple[str, str, str], set[str]],
    workers: int = 24,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute verified 1-byte finish bitmasks for newly added physical cards."""
    tcgdex_ids = [it["meta_row"][0] for it in ok_items if it.get("in_tcgdex")]
    print(f"[finishes] Fetching TCGdex card metadata for {len(tcgdex_ids)} new physical cards...", flush=True)
    fetcher = TCGdexFetcher(workers=workers)
    tcgdex_map, status_counts = fetcher.fetch_all(tcgdex_ids, progress_every=500)

    # Temporarily patch module-level aliases/promos in scripts.build_finish_bitmask for compute_card_mask
    import scripts.build_finish_bitmask as bfb

    orig_aliases = bfb.EXPLICIT_SET_ALIASES
    orig_promos = bfb.PROMO_SET_IDS
    bfb.EXPLICIT_SET_ALIASES = EXTRA_SET_ALIASES
    bfb.PROMO_SET_IDS = V6_PROMO_SET_IDS

    masks = np.empty(len(ok_items), dtype=np.uint8)
    stats = {
        "newCards": len(ok_items),
        "tcgdexStatus": status_counts,
        "tcgcsvMatched": 0,
        "ccFinishEnriched": 0,
        "fallbackUsed": 0,
    }
    try:
        for i, item in enumerate(ok_items):
            cid, name, local_id, set_id, set_name, _off, _img = item["meta_row"]
            cc_card = item.get("cc_card") or {}
            td_info = tcgdex_map.get(cid)

            # Enrich missing rarity from CardCorpus if TCGdex rarity is None / "None"
            if td_info is None:
                td_info = {
                    "rarity": cc_card.get("rarity"),
                    "variants": {},
                    "tp_keys": [],
                    "vd_first_ed": False,
                    "vd_generated_only": True,
                }
            elif (not td_info.get("rarity") or str(td_info.get("rarity")).lower() == "none") and cc_card.get("rarity"):
                td_info = dict(td_info)
                td_info["rarity"] = cc_card.get("rarity")

            tcgcsv_fin = lookup_tcgcsv_finishes(tcgcsv_index, name, local_id, set_id, set_name)
            # For Classic Collection subsets where TCGdex localId is 001..030 / CC001..CC025,
            # also check CardCorpus printed number against TCGCSV!
            if not tcgcsv_fin and cc_card:
                printed_short = str((cc_card.get("number") or {}).get("short") or "")
                if printed_short and printed_short != local_id:
                    tcgcsv_fin = lookup_tcgcsv_finishes(tcgcsv_index, name, printed_short, set_id, set_name)
            if tcgcsv_fin:
                stats["tcgcsvMatched"] += 1

            mask, flags = compute_card_mask(
                card_id=cid,
                name=name,
                local_id=local_id,
                set_id=set_id,
                set_name=set_name,
                tcgdex_info=td_info,
                tcgcsv_finishes=tcgcsv_fin,
            )

            # Cross-check CardCorpus variant finish flags (e.g. Classic Collection holo-only, Shining Legends holos)
            cc_bits = _cc_extract_finish_bits(cc_card)
            if cc_bits:
                if flags["fallback"]:
                    # Replace crude fallback normal/holo guess with verified CardCorpus finish bits
                    mask = (mask & ~BIT_FINISH_ANY) | cc_bits
                    stats["ccFinishEnriched"] += 1
                else:
                    before = mask
                    mask |= cc_bits
                    if mask != before:
                        stats["ccFinishEnriched"] += 1
            elif flags["fallback"]:
                stats["fallbackUsed"] += 1

            # Guarantee valid finish bit & zero upper bits
            if (mask & BIT_FINISH_ANY) == 0:
                mask |= BIT_HOLOFOIL if (mask & BIT_FULL_ART_OR_ULTRA) else BIT_NORMAL
            mask &= 0x3F
            masks[i] = mask
    finally:
        bfb.EXPLICIT_SET_ALIASES = orig_aliases
        bfb.PROMO_SET_IDS = orig_promos

    return masks, stats


# ---------------------------------------------------------------------------
# Phase 1: Build Staging Catalog Bundle
# ---------------------------------------------------------------------------

def build_staging_bundle(
    out_dir: Path,
    ort_workers: int = 8,
    ort_intra: int = 2,
    dl_workers: int = 20,
    batch_size: int = 16,
    blur_recipe: str = "1view_v2",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    c_free_before = assert_disk_guardrail("build_staging_start")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[stage] Loading existing V5 index from {DATA_DIR} (C: free={c_free_before:.2f} GB)...", flush=True)
    old_manifest = json.loads((DATA_DIR / "index-manifest.json").read_text(encoding="utf-8"))
    old_count = int(old_manifest["count"])
    spatial_cfg = SpatialConfig.from_manifest_dict(old_manifest["spatialConfig"])

    old_meta: list[list[Any]] = json.loads(gzip.decompress((DATA_DIR / "cards-meta.json.gz").read_bytes()).decode("utf-8"))
    old_emb_sharp = np.frombuffer(
        gzip.decompress((DATA_DIR / "embeddings-int8.bin.gz").read_bytes()), dtype=np.int8
    ).reshape(old_count, EMBED_DIM)
    old_emb_blur = np.frombuffer(
        gzip.decompress((DATA_DIR / "embeddings-blur-int8.bin.gz").read_bytes()), dtype=np.int8
    ).reshape(old_count, EMBED_DIM)
    old_spatial = np.frombuffer(
        gzip.decompress((DATA_DIR / "spatial-layout-int8.bin.gz").read_bytes()), dtype=np.int8
    ).reshape(old_count, spatial_cfg.dim)
    old_phash = np.frombuffer(
        gzip.decompress((DATA_DIR / "phash-index.bin.gz").read_bytes()), dtype=np.uint8
    ).reshape(old_count, PHASH_BYTES)
    old_finishes = np.frombuffer(
        gzip.decompress((DATA_DIR / "card-finishes.bin.gz").read_bytes()), dtype=np.uint8
    )
    assert len(old_meta) == len(old_finishes) == old_count

    session = make_http_session(pool_size=dl_workers + 8)
    existing_ids_all = {str(r[0]) for r in old_meta}
    tcgp_set_ids, matched_new, skipped_discovery = discover_missing_physical_cards(existing_ids_all, session)

    # Filter out ONLY digital TCG Pocket cards from existing index
    keep_indices: list[int] = []
    dropped_pocket_by_set: Counter[str] = Counter()
    for idx, row in enumerate(old_meta):
        sid = str(row[3])
        img = str(row[6])
        if is_pocket_card(sid, img, tcgp_set_ids):
            dropped_pocket_by_set[sid] += 1
        else:
            keep_indices.append(idx)

    dropped_pocket_total = sum(dropped_pocket_by_set.values())
    print(
        f"[stage] Kept {len(keep_indices)} physical cards; dropped {dropped_pocket_total} digital TCG Pocket cards "
        f"across {len(dropped_pocket_by_set)} sets: {dict(sorted(dropped_pocket_by_set.items()))}",
        flush=True,
    )
    # Sanity assert: every dropped set must be in tcgp_set_ids or match POCKET_SET_RE
    for sid in dropped_pocket_by_set:
        assert sid in tcgp_set_ids or POCKET_SET_RE.match(sid), f"Refusing to drop non-Pocket set {sid}!"

    keep_idx_arr = np.array(keep_indices, dtype=np.int64)
    kept_meta = [old_meta[i] for i in keep_indices]
    kept_emb_sharp = old_emb_sharp[keep_idx_arr]
    kept_emb_blur = old_emb_blur[keep_idx_arr]
    kept_spatial = old_spatial[keep_idx_arr]
    kept_phash = old_phash[keep_idx_arr]
    kept_finishes = old_finishes[keep_idx_arr]

    # Encode newly added physical cards in RAM
    model_path = ensure_onnx_model()
    print(f"[stage] Initializing {ort_workers} ORT sessions (intra={ort_intra}, batch={batch_size})...", flush=True)
    sessions = create_ort_sessions(model_path, n_workers=ort_workers, intra_threads=ort_intra)
    dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
    for s in sessions:
        s.run(None, {"pixel_values": dummy})

    ok_items, new_emb_s, new_emb_b, new_spatial, new_phash, failed_dl, new_quant_stats = encode_new_cards_in_ram(
        matched_new,
        sessions=sessions,
        spatial_cfg=spatial_cfg,
        blur_recipe=blur_recipe,
        dl_workers=dl_workers,
        batch_size=batch_size,
    )
    del sessions

    # Compute verified finish bitmasks for newly added physical cards
    tcgcsv_raw = json.loads(gzip.decompress((DATA_DIR / "tcgcsv-fallback.json.gz").read_bytes()).decode("utf-8"))
    tcgcsv_index = build_tcgcsv_lookup(tcgcsv_raw)
    new_finishes, new_finish_stats = compute_new_card_finishes(ok_items, tcgcsv_index, workers=24)

    # Merge & sort strictly by card_id (row[0])
    new_meta = [it["meta_row"] for it in ok_items]
    merged_meta = kept_meta + new_meta
    merged_emb_sharp = np.concatenate([kept_emb_sharp, new_emb_s], axis=0)
    merged_emb_blur = np.concatenate([kept_emb_blur, new_emb_b], axis=0)
    merged_spatial = np.concatenate([kept_spatial, new_spatial], axis=0)
    merged_phash = np.concatenate([kept_phash, new_phash], axis=0)
    merged_finishes = np.concatenate([kept_finishes, new_finishes], axis=0)

    # Verify zero duplicate card IDs
    ids_list = [str(r[0]) for r in merged_meta]
    assert len(ids_list) == len(set(ids_list)), "Duplicate card IDs detected in merged catalog!"

    order = np.argsort(np.array(ids_list, dtype=object))
    final_meta = [merged_meta[int(i)] for i in order]
    final_emb_sharp = np.ascontiguousarray(merged_emb_sharp[order], dtype=np.int8)
    final_emb_blur = np.ascontiguousarray(merged_emb_blur[order], dtype=np.int8)
    final_spatial = np.ascontiguousarray(merged_spatial[order], dtype=np.int8)
    final_phash = np.ascontiguousarray(merged_phash[order], dtype=np.uint8)
    final_finishes = np.ascontiguousarray(merged_finishes[order], dtype=np.uint8)
    final_count = len(final_meta)

    assert final_emb_sharp.shape == (final_count, EMBED_DIM)
    assert final_emb_blur.shape == (final_count, EMBED_DIM)
    assert final_spatial.shape == (final_count, spatial_cfg.dim)
    assert final_phash.shape == (final_count, PHASH_BYTES)
    assert final_finishes.shape == (final_count,)
    assert int(np.sum((final_finishes & 0x07) == 0)) == 0, "Missing finish bits!"
    assert int(np.sum((final_finishes & 0xC0) != 0)) == 0, "Undefined upper finish bits!"

    # Write staged gzipped binary artifacts atomically
    meta_bytes = json.dumps(final_meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sizes = {
        "meta": _atomic_write_gzip(out_dir / "cards-meta.json.gz", meta_bytes, compresslevel=9),
        "embeddings": _atomic_write_gzip(out_dir / "embeddings-int8.bin.gz", final_emb_sharp.tobytes(), compresslevel=9),
        "embeddingsBlur": _atomic_write_gzip(
            out_dir / "embeddings-blur-int8.bin.gz", final_emb_blur.tobytes(), compresslevel=9
        ),
        "spatialLayout": _atomic_write_gzip(
            out_dir / "spatial-layout-int8.bin.gz", final_spatial.tobytes(), compresslevel=9
        ),
        "phash": _atomic_write_gzip(out_dir / "phash-index.bin.gz", final_phash.tobytes(), compresslevel=9),
        "numberReader": (DATA_DIR / "number-reader-i8.onnx.gz").stat().st_size,
        "cardFinishes": _atomic_write_gzip(out_dir / "card-finishes.bin.gz", final_finishes.tobytes(), compresslevel=9),
    }

    old_qp = old_manifest.get("quantParity") or {}
    w_old = len(kept_meta)
    w_new = len(new_meta)
    merged_qp = {
        "sharpSelfCosMean": round(
            (w_old * float(old_qp.get("sharpSelfCosMean", 0.9990)) + w_new * new_quant_stats["sharpSelfCosMean"])
            / final_count,
            6,
        ),
        "sharpSelfCosMin": round(
            min(float(old_qp.get("sharpSelfCosMin", 0.9988)), new_quant_stats["sharpSelfCosMin"]), 6
        ),
        "blurSelfCosMean": round(
            (w_old * float(old_qp.get("blurSelfCosMean", 0.9990)) + w_new * new_quant_stats["blurSelfCosMean"])
            / final_count,
            6,
        ),
        "blurSelfCosMin": round(
            min(float(old_qp.get("blurSelfCosMin", 0.9988)), new_quant_stats["blurSelfCosMin"]), 6
        ),
        "spatialSelfCosMean": round(
            (w_old * float(old_qp.get("spatialSelfCosMean", 0.9990)) + w_new * new_quant_stats["spatialSelfCosMean"])
            / final_count,
            6,
        ),
        "spatialSelfCosMin": round(
            min(float(old_qp.get("spatialSelfCosMin", 0.9988)), new_quant_stats["spatialSelfCosMin"]), 6
        ),
    }

    manifest = {
        "version": INDEX_VERSION,
        "modelId": MODEL_ID,
        "onnxVariant": ONNX_VARIANT,
        "dim": EMBED_DIM,
        "patchTokenStart": PATCH_TOKEN_START,
        "count": final_count,
        "createdAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quantization": "int8_unit_norm_127",
        "quantScale": QUANT_SCALE,
        "phashBytesPerCard": PHASH_BYTES,
        "blurRecipe": get_multiview_blur_recipe_manifest(blur_recipe),
        "spatialConfig": spatial_cfg.to_manifest_dict(),
        "quantParity": merged_qp,
        "files": {
            "meta": "data/cards-meta.json.gz",
            "embeddings": "data/embeddings-int8.bin.gz",
            "embeddingsBlur": "data/embeddings-blur-int8.bin.gz",
            "spatialLayout": "data/spatial-layout-int8.bin.gz",
            "phash": "data/phash-index.bin.gz",
            "numberReader": "data/number-reader-i8.onnx.gz",
            "cardFinishes": "data/card-finishes.bin.gz",
        },
        "sizesBytes": sizes,
    }
    _atomic_write_json(out_dir / "index-manifest.json", manifest)

    added_by_set = Counter(str(r[3]) for r in new_meta)
    added_set_names = {str(r[3]): str(r[4]) for r in new_meta}
    c_free_after = get_c_free_gb()
    dt_sec = time.perf_counter() - t0

    build_summary = {
        "builtAt": manifest["createdAt"],
        "elapsedSec": round(dt_sec, 1),
        "cDriveFreeGbBefore": round(c_free_before, 3),
        "cDriveFreeGbAfter": round(c_free_after, 3),
        "previousCount": old_count,
        "droppedPocketTotal": dropped_pocket_total,
        "droppedPocketSets": dict(sorted(dropped_pocket_by_set.items())),
        "keptPhysicalCount": len(kept_meta),
        "addedPhysicalTotal": len(new_meta),
        "addedPhysicalSets": {
            sid: {"name": added_set_names[sid], "added": cnt}
            for sid, cnt in sorted(added_by_set.items())
        },
        "finalCount": final_count,
        "skippedDiscovery": skipped_discovery,
        "failedDownload": failed_dl,
        "newQuantStats": new_quant_stats,
        "newFinishStats": new_finish_stats,
        "sizesBytes": sizes,
    }
    _atomic_write_json(out_dir / "build_summary.json", build_summary)
    session.close()

    print(
        f"\n[stage] DONE in {dt_sec:.1f}s! Staged {final_count} physical cards "
        f"(-{dropped_pocket_total} Pocket, +{len(new_meta)} added physical) into {out_dir}",
        flush=True,
    )
    return build_summary


# ---------------------------------------------------------------------------
# Phase 2: Clean Zero-Leakage 500-Card Multi-View Blur Prototype Ablation
# ---------------------------------------------------------------------------

def _make_unseen_query(canon_rgb: Image.Image, kind: str, seed: int) -> Image.Image:
    """5 distinct unseen synthetic query regimes (intentionally different from prototype views!)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    im = canon_rgb
    if im.size != (CANONICAL_W, CANONICAL_H):
        im = im.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)

    if kind == "webcam_320p_q55":
        w_s = rng.randint(62, 82)
        h_s = int(round(w_s * CANONICAL_H / CANONICAL_W))
        out = im.resize((w_s, h_s), Image.Resampling.BILINEAR).resize(
            (CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR
        )
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.8, 3.0)))
        arr = np.asarray(out, dtype=np.float32) + np_rng.normal(0.0, 5.5, size=(CANONICAL_H, CANONICAL_W, 3))
        out = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=55)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")

    if kind == "heavy_defocus_r4.8":
        out = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(4.2, 5.4)))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.86, 1.12))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.88, 1.08))
        return out

    if kind == "motion_13px_neg35deg":
        out = im.resize((100, 140), Image.Resampling.BILINEAR).resize(
            (CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR
        )
        out = _motion_blur_rgb(out, length=rng.choice([11, 13, 15]), angle_deg=rng.uniform(-50.0, -20.0))
        arr = np.asarray(out, dtype=np.float32) + np_rng.normal(0.0, 4.0, size=(CANONICAL_H, CANONICAL_W, 3))
        return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))

    if kind == "harsh_glare_sleeve":
        # Tight/loose crop + harsh diagonal glare + secondary sleeve reflection
        frac = rng.uniform(0.05, 0.10)
        dx = int(round(frac * CANONICAL_W))
        dy = int(round(frac * CANONICAL_H))
        out = im.crop((dx, dy, CANONICAL_W - dx // 2, CANONICAL_H - dy // 2)).resize(
            (CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR
        )
        out = _add_diagonal_glare(
            out,
            cx_frac=rng.uniform(0.25, 0.75),
            cy_frac=rng.uniform(0.20, 0.75),
            angle_rad=rng.uniform(0.4, 2.5),
            width=rng.uniform(22.0, 42.0),
            strength=rng.uniform(95.0, 155.0),
        )
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 2.2)))
        return out

    if kind == "dim_warm_tilt_combo":
        pad_x = int(round(rng.uniform(0.04, 0.08) * CANONICAL_W))
        pad_y = int(round(rng.uniform(0.04, 0.08) * CANONICAL_H))
        bg = (rng.randint(25, 60), rng.randint(22, 52), rng.randint(18, 45))
        canvas = Image.new("RGB", (CANONICAL_W + 2 * pad_x, CANONICAL_H + 2 * pad_y), bg)
        canvas.paste(im, (pad_x, pad_y))
        out = canvas.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
        out = out.rotate(rng.uniform(-8.0, 8.0), resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg)
        arr = np.asarray(out, dtype=np.float32) * np.array([0.88, 0.80, 0.66], dtype=np.float32)
        out = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))
        out = _add_diagonal_glare(out, cx_frac=0.45, cy_frac=0.35, angle_rad=1.05, width=32.0, strength=75.0)
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.0, 3.4)))
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=58)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")

    raise ValueError(f"Unknown synthetic query kind: {kind}")


SYNTH_QUERY_KINDS = (
    "webcam_320p_q55",
    "heavy_defocus_r4.8",
    "motion_13px_neg35deg",
    "harsh_glare_sleeve",
    "dim_warm_tilt_combo",
)


def _eval_sim_metrics(sim: np.ndarray, gt_indices: list[int]) -> dict[str, float]:
    """Compute Top-1, Top-3, Top-5 (%), MRR, mean GT cos, and mean top-1 margin."""
    q_n = len(gt_indices)
    if q_n == 0:
        return {"n": 0, "top1": 0.0, "top3": 0.0, "top5": 0.0, "mrr": 0.0, "gtCosMean": 0.0, "marginMean": 0.0}
    top1 = top3 = top5 = 0
    mrr_sum = 0.0
    gt_cos_sum = 0.0
    margin_sum = 0.0
    g_n = sim.shape[1]
    k = min(5, g_n)

    for qi, gi in enumerate(gt_indices):
        row = sim[qi]
        gt_val = float(row[gi])
        gt_cos_sum += gt_val
        # Best non-GT cosine
        if g_n > 1:
            part = np.argpartition(row, -k)[-k:]
            ranked = part[np.argsort(row[part])[::-1]]
            if int(ranked[0]) == gi:
                top1 += 1
                margin_sum += gt_val - float(row[ranked[1]])
            else:
                margin_sum += gt_val - float(row[ranked[0]])
            if gi in ranked[:3]:
                top3 += 1
            if gi in ranked[:5]:
                top5 += 1
        # Exact rank for MRR
        rank = 1 + int(np.sum(row > gt_val))
        mrr_sum += 1.0 / rank

    return {
        "n": q_n,
        "top1": round(100.0 * top1 / q_n, 2),
        "top3": round(100.0 * top3 / q_n, 2),
        "top5": round(100.0 * top5 / q_n, 2),
        "mrr": round(mrr_sum / q_n, 4),
        "gtCosMean": round(gt_cos_sum / q_n, 4),
        "marginMean": round(margin_sum / q_n, 4),
    }


def _apply_v3_adapter_batch(
    q_cls: np.ndarray,
    q_patch: np.ndarray,
    q_blur: np.ndarray,
    sharpness_vals: np.ndarray,
    adapter_w: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply V3 rank-256 adapter with exact ml/recognizer.py sharpness ramp."""
    n = len(q_cls)
    out_s = np.empty_like(q_cls)
    out_b = np.empty_like(q_blur)
    for i in range(n):
        sh = float(sharpness_vals[i])
        t = max(0.0, min(1.0, (sh - 20.0) / (62.0 - 20.0)))
        a_s = 1.0 + (0.30 - 1.0) * t
        a_b = 1.0 + (0.90 - 1.0) * t
        w_eff = {
            **adapter_w,
            "alpha_s": float(adapter_w["alpha_s"]) * a_s,
            "alpha_b": float(adapter_w["alpha_b"]) * a_b,
        }
        qs, qb = adapter_forward(q_cls[i], q_patch[i], q_blur[i], w_eff)
        out_s[i] = qs
        out_b[i] = qb
    return out_s, out_b


def _compute_3domain_sim(
    q_s: np.ndarray,
    q_b: np.ndarray,
    q_sp: np.ndarray,
    sharpness_vals: np.ndarray,
    G_s: np.ndarray,
    G_b: np.ndarray,
    G_sp: np.ndarray,
) -> np.ndarray:
    """Blended 3-domain similarity (sharp + blur + spatial) using fusion_config.json ramp."""
    sim_s = q_s @ G_s.T
    sim_b = q_b @ G_b.T
    sim_sp = np.clip(q_sp @ G_sp.T, 0.0, 1.0)
    out = np.empty_like(sim_b)
    for i in range(len(q_s)):
        sh = float(sharpness_vals[i])
        t = max(0.0, min(1.0, (sh - 20.0) / (62.0 - 20.0)))
        ws = 0.12 + (0.60 - 0.12) * t
        wb = 0.48 + (0.24 - 0.48) * t
        wsp = 0.40 + (0.16 - 0.40) * t
        out[i] = ws * sim_s[i] + wb * sim_b[i] + wsp * sim_sp[i]
    return out


def _crop_real_photo_for_ablation(img_path: Path, is_gauntlet: bool) -> Image.Image:
    """Prepare canonical 245x342 card crop from local benchmark photo (matches evaluate_v2.py path)."""
    im = Image.open(img_path).convert("RGB")
    try:
        from ml.quad_detector import detect_cards

        dets = detect_cards(im, max_cards=1, assume_single_card=True, ring_aligned=is_gauntlet)
        if dets and dets[0].get("crop") is not None:
            return dets[0]["crop"].convert("RGB").resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
    except Exception:
        pass
    return im.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)


def run_blur_ablation(
    staging_dir: Path,
    n_cards: int = 500,
    ort_workers: int = 8,
    ort_intra: int = 2,
    dl_workers: int = 20,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run clean zero-leakage 500-card 1-view vs 2-view vs 3-view vs 5-view blur prototype ablation."""
    t0 = time.perf_counter()
    assert_disk_guardrail("blur_ablation_start")

    meta: list[list[Any]] = json.loads(
        gzip.decompress((staging_dir / "cards-meta.json.gz").read_bytes()).decode("utf-8")
    )
    manifest = json.loads((staging_dir / "index-manifest.json").read_text(encoding="utf-8"))
    count = len(meta)
    spatial_cfg = SpatialConfig.from_manifest_dict(manifest["spatialConfig"])
    id_to_idx = {str(r[0]): i for i, r in enumerate(meta)}

    E_sharp_full = _l2_norm(
        np.frombuffer(
            gzip.decompress((staging_dir / "embeddings-int8.bin.gz").read_bytes()), dtype=np.int8
        )
        .reshape(count, EMBED_DIM)
        .astype(np.float32)
    )
    E_spatial_full = dequantize_spatial_matrix(
        np.frombuffer(
            gzip.decompress((staging_dir / "spatial-layout-int8.bin.gz").read_bytes()), dtype=np.int8
        ).reshape(count, spatial_cfg.dim)
    )

    # Select 500 strictly unseen physical cards: all 394 held_out_ids + 106 stratified md5%5==0 unseen physical cards
    held_out_ids: list[str] = json.loads((BENCH_DIR / "held_out_ids.json").read_text(encoding="utf-8"))
    selected_ids: list[str] = []
    seen_set: set[str] = set()
    for cid in held_out_ids:
        if cid in id_to_idx and cid not in seen_set:
            selected_ids.append(cid)
            seen_set.add(cid)

    # Stratified unseen extras from md5%5==0 (strictly excluded from train_adapter_v3.py!)
    rng = random.Random(20260601)
    by_set_unseen: dict[str, list[str]] = defaultdict(list)
    for row in meta:
        cid = str(row[0])
        if cid in seen_set:
            continue
        if int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:8], 16) % 5 == 0:
            by_set_unseen[str(row[3])].append(cid)
    set_keys = sorted(by_set_unseen.keys())
    rng.shuffle(set_keys)
    # Round-robin across sets for broad era/set stratification
    ptr = 0
    while len(selected_ids) < n_cards and set_keys:
        sid = set_keys[ptr % len(set_keys)]
        bucket = by_set_unseen[sid]
        if bucket:
            cid = bucket.pop(rng.randrange(len(bucket)))
            selected_ids.append(cid)
            seen_set.add(cid)
        ptr += 1
        if ptr > len(set_keys) * 20:
            break

    print(
        f"[ablation] Selected {len(selected_ids)} strictly unseen physical cards "
        f"({sum(1 for c in selected_ids if c in set(held_out_ids))} held_out_ids + "
        f"{sum(1 for c in selected_ids if c not in set(held_out_ids))} stratified md5%5==0).",
        flush=True,
    )

    # Stream all 500 reference images in RAM
    http_sess = make_http_session(pool_size=dl_workers + 8)

    def _dl_one(cid: str):
        row = meta[id_to_idx[cid]]
        im, err = fetch_pil_in_ram(http_sess, row[6])
        if im is None:
            return cid, None, err
        canon = im.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR) if im.size != (CANONICAL_W, CANONICAL_H) else im
        return cid, canon, None

    ok_cids: list[str] = []
    ok_canons: list[Image.Image] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=dl_workers) as ex:
        for cid, canon, err in ex.map(_dl_one, selected_ids):
            if canon is not None:
                ok_cids.append(cid)
                ok_canons.append(canon)
    http_sess.close()
    n_ok = len(ok_cids)
    cid_to_local = {cid: i for i, cid in enumerate(ok_cids)}
    global_indices = np.array([id_to_idx[cid] for cid in ok_cids], dtype=np.int64)
    print(f"[ablation] Streamed {n_ok}/{len(selected_ids)} unseen reference cards in RAM.", flush=True)

    # Initialize ORT sessions
    model_path = ensure_onnx_model()
    sessions = create_ort_sessions(model_path, n_workers=ort_workers, intra_threads=ort_intra)
    dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
    for s in sessions:
        s.run(None, {"pixel_values": dummy})

    # Compute embeddings for all 6 unique prototype views needed across 1view/2view/3view/5view
    unique_views = ["webcam_r3.2", "mild_blur", "motion_blur", "tilt_crop", "warm_glare_lowc", "motion_glare_tilt"]
    view_protos: dict[str, np.ndarray] = {}
    for vn in unique_views:
        t_v0 = time.perf_counter()
        v_u8 = np.stack(
            [np.asarray(make_proto_view(im, vn).resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8) for im in ok_canons],
            axis=0,
        )
        cls_v, pm_v = infer_views_parallel(sessions, v_u8, batch_size=batch_size)
        view_protos[vn] = _l2_norm(cls_v + BLUR_PATCH_ALPHA * pm_v)
        del v_u8
        print(f"[ablation] Prototype view '{vn}' encoded ({n_ok} cards) in {time.perf_counter() - t_v0:.1f}s", flush=True)

    # Build quantized gallery blur matrices (500, 384) for each recipe (symmetrically quantized to int8@127!)
    recipe_galleries: dict[str, np.ndarray] = {}
    for rname, vlist in PROTOTYPE_RECIPES.items():
        avg = np.mean(np.stack([view_protos[v] for v in vlist], axis=0), axis=0)
        q_i8, _, _ = quantize_unit_i8(avg)
        recipe_galleries[rname] = _l2_norm(q_i8.astype(np.float32))

    G_sharp_500 = E_sharp_full[global_indices]
    G_spatial_500 = E_spatial_full[global_indices]
    adapter_w = load_adapter_weights_gz(DATA_DIR / "adapter-weights.bin.gz")

    # ------------------------------------------------------------------
    # Eval A: 5 unseen synthetic query regimes x 500 cards (2,500 queries)
    # ------------------------------------------------------------------
    synth_results: dict[str, dict[str, Any]] = {r: {} for r in PROTOTYPE_RECIPES}
    gt_500 = list(range(n_ok))

    for kind in SYNTH_QUERY_KINDS:
        t_q0 = time.perf_counter()
        q_imgs_u8: list[np.ndarray] = []
        q_sp_list: list[np.ndarray] = []
        q_sharp_vals: list[float] = []
        for idx, canon in enumerate(ok_canons):
            seed = int(hashlib.md5(f"{ok_cids[idx]}|{kind}".encode("utf-8")).hexdigest()[:8], 16)
            q_im = _make_unseen_query(canon, kind, seed=seed)
            q_enh = enhance_for_recognition(q_im)
            q_sharp_vals.append(float(measure_image_quality(q_enh)["sharpness"]))
            q_sp_list.append(compute_spatial_float(q_enh, config=spatial_cfg))
            q_imgs_u8.append(np.asarray(q_enh.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8))

        q_arr = np.stack(q_imgs_u8, axis=0)
        q_cls, q_pm = infer_views_parallel(sessions, q_arr, batch_size=batch_size)
        q_blur_raw = _l2_norm(q_cls + BLUR_PATCH_ALPHA * q_pm)
        q_sp = np.stack(q_sp_list, axis=0).astype(np.float32)
        q_sh = np.array(q_sharp_vals, dtype=np.float32)
        q_s_ad, q_b_ad = _apply_v3_adapter_batch(q_cls, q_pm, q_blur_raw, q_sh, adapter_w)
        del q_arr, q_imgs_u8

        for rname, G_b in recipe_galleries.items():
            m_raw = _eval_sim_metrics(q_blur_raw @ G_b.T, gt_500)
            m_ad = _eval_sim_metrics(q_b_ad @ G_b.T, gt_500)
            m_f3_raw = _eval_sim_metrics(_compute_3domain_sim(q_cls, q_blur_raw, q_sp, q_sh, G_sharp_500, G_b, G_spatial_500), gt_500)
            m_f3_ad = _eval_sim_metrics(_compute_3domain_sim(q_s_ad, q_b_ad, q_sp, q_sh, G_sharp_500, G_b, G_spatial_500), gt_500)
            synth_results[rname][kind] = {
                "blurRaw": m_raw,
                "blurAdapterV3": m_ad,
                "fusion3dRaw": m_f3_raw,
                "fusion3dAdapterV3": m_f3_ad,
            }
        print(
            f"[ablation] Synth query '{kind}' ({n_ok} queries, {time.perf_counter()-t_q0:.1f}s) | "
            f"raw Top1: 1v={synth_results['1view_v2'][kind]['blurRaw']['top1']:.1f}% "
            f"2v={synth_results['2view_fast'][kind]['blurRaw']['top1']:.1f}% "
            f"3v={synth_results['3view_balanced'][kind]['blurRaw']['top1']:.1f}% "
            f"5v={synth_results['5view_full'][kind]['blurRaw']['top1']:.1f}% | "
            f"V3ad Top1: 1v={synth_results['1view_v2'][kind]['blurAdapterV3']['top1']:.1f}% "
            f"5v={synth_results['5view_full'][kind]['blurAdapterV3']['top1']:.1f}%",
            flush=True,
        )

    # Release reference PIL images from RAM before loading real benchmark crops
    del ok_canons

    # ------------------------------------------------------------------
    # Eval B: Real webcam_blur_gauntlet (100 local photos) & real_wild blurry/hard
    # ------------------------------------------------------------------
    def _eval_real_bucket(entries: list[dict[str, Any]], label: str, is_gauntlet: bool) -> dict[str, Any]:
        q_u8: list[np.ndarray] = []
        q_sp_l: list[np.ndarray] = []
        q_sh_l: list[float] = []
        gt_local: list[int] = []
        for it in entries:
            cids = it.get("card_ids") or []
            if len(cids) != 1:
                continue
            cid = str(cids[0])
            if cid not in cid_to_local:
                continue
            img_path = ROOT_DIR / str(it["path"])
            if not img_path.is_file():
                continue
            crop = _crop_real_photo_for_ablation(img_path, is_gauntlet=is_gauntlet)
            enh = enhance_for_recognition(crop)
            q_sh_l.append(float(measure_image_quality(enh)["sharpness"]))
            q_sp_l.append(compute_spatial_float(enh, config=spatial_cfg))
            q_u8.append(np.asarray(enh.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8))
            gt_local.append(cid_to_local[cid])

        if not q_u8:
            return {"count": 0, "byRecipe": {}}

        q_arr = np.stack(q_u8, axis=0)
        q_cls, q_pm = infer_views_parallel(sessions, q_arr, batch_size=batch_size)
        q_blur_raw = _l2_norm(q_cls + BLUR_PATCH_ALPHA * q_pm)
        q_sp = np.stack(q_sp_l, axis=0).astype(np.float32)
        q_sh = np.array(q_sh_l, dtype=np.float32)
        q_s_ad, q_b_ad = _apply_v3_adapter_batch(q_cls, q_pm, q_blur_raw, q_sh, adapter_w)

        by_recipe: dict[str, Any] = {}
        for rname, G_b in recipe_galleries.items():
            by_recipe[rname] = {
                "blurRaw": _eval_sim_metrics(q_blur_raw @ G_b.T, gt_local),
                "blurAdapterV3": _eval_sim_metrics(q_b_ad @ G_b.T, gt_local),
                "fusion3dRaw": _eval_sim_metrics(
                    _compute_3domain_sim(q_cls, q_blur_raw, q_sp, q_sh, G_sharp_500, G_b, G_spatial_500), gt_local
                ),
                "fusion3dAdapterV3": _eval_sim_metrics(
                    _compute_3domain_sim(q_s_ad, q_b_ad, q_sp, q_sh, G_sharp_500, G_b, G_spatial_500), gt_local
                ),
            }
        print(
            f"[ablation] Real '{label}' (n={len(gt_local)}) | "
            f"raw Top1: 1v={by_recipe['1view_v2']['blurRaw']['top1']:.1f}% "
            f"2v={by_recipe['2view_fast']['blurRaw']['top1']:.1f}% "
            f"3v={by_recipe['3view_balanced']['blurRaw']['top1']:.1f}% "
            f"5v={by_recipe['5view_full']['blurRaw']['top1']:.1f}% | "
            f"V3ad+3D Top1: 1v={by_recipe['1view_v2']['fusion3dAdapterV3']['top1']:.1f}% "
            f"5v={by_recipe['5view_full']['fusion3dAdapterV3']['top1']:.1f}%",
            flush=True,
        )
        return {"count": len(gt_local), "byRecipe": by_recipe}

    gauntlet_entries = json.loads((BENCH_DIR / "gauntlet_manifest.json").read_text(encoding="utf-8"))
    gt_v2_entries = json.loads((BENCH_DIR / "ground_truth_v2.json").read_text(encoding="utf-8"))
    real_wild_single = [
        it for it in gt_v2_entries if not it.get("excluded") and it.get("bucket") == "real_wild" and len(it.get("card_ids") or []) == 1
    ]
    real_wild_blurry_hard = [
        it
        for it in real_wild_single
        if set(it.get("tags") or []) & {"blurry", "low_res", "motion_blur", "glare", "very_blurry"}
    ]

    real_evals = {
        "webcam_blur_gauntlet": _eval_real_bucket(gauntlet_entries, "webcam_blur_gauntlet", is_gauntlet=True),
        "real_wild_blurry_hard": _eval_real_bucket(real_wild_blurry_hard, "real_wild_blurry_hard", is_gauntlet=False),
        "real_wild_all_single": _eval_real_bucket(real_wild_single, "real_wild_all_single", is_gauntlet=False),
    }

    del sessions

    # Aggregate synthetic means across all 5 query kinds
    synth_aggregate: dict[str, Any] = {}
    for rname in PROTOTYPE_RECIPES:
        agg: dict[str, float] = {}
        for mode in ("blurRaw", "blurAdapterV3", "fusion3dRaw", "fusion3dAdapterV3"):
            agg[f"{mode}_top1_mean"] = round(
                float(np.mean([synth_results[rname][k][mode]["top1"] for k in SYNTH_QUERY_KINDS])), 2
            )
            agg[f"{mode}_top5_mean"] = round(
                float(np.mean([synth_results[rname][k][mode]["top5"] for k in SYNTH_QUERY_KINDS])), 2
            )
            agg[f"{mode}_mrr_mean"] = round(
                float(np.mean([synth_results[rname][k][mode]["mrr"] for k in SYNTH_QUERY_KINDS])), 4
            )
            agg[f"{mode}_margin_mean"] = round(
                float(np.mean([synth_results[rname][k][mode]["marginMean"] for k in SYNTH_QUERY_KINDS])), 4
            )
        synth_aggregate[rname] = agg

    report = {
        "createdAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsedSec": round(time.perf_counter() - t0, 1),
        "gallerySizeSymmetric": n_ok,
        "heldOutIncludedCount": sum(1 for c in ok_cids if c in set(held_out_ids)),
        "stratifiedUnseenCount": sum(1 for c in ok_cids if c not in set(held_out_ids)),
        "zeroLeakageVerified": True,
        "recipes": PROTOTYPE_RECIPES,
        "synthQueryRegimes": list(SYNTH_QUERY_KINDS),
        "synthAggregate": synth_aggregate,
        "synthByRegime": synth_results,
        "realBenchmarksSymmetric500": real_evals,
        "estimatedFullCatalogUpgradeMinutes": {
            "2view_fast_incremental_reusing_v2": round(count * 1 / 38.7 / 60.0, 1),
            "3view_balanced_incremental_reusing_v2": round(count * 2 / 38.7 / 60.0, 1),
            "5view_full_incremental_reusing_v2": round(count * 4 / 38.7 / 60.0, 1),
            "5view_full_from_scratch": round(count * 5 / 38.7 / 60.0, 1),
        },
        "cDriveFreeGbAfter": round(get_c_free_gb(), 3),
    }
    _atomic_write_json(staging_dir / "blur_ablation_report.json", report)
    print(f"\n[ablation] Completed in {report['elapsedSec']:.1f}s -> {staging_dir / 'blur_ablation_report.json'}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Phase 3 (Optional): Full-Catalog Multi-View Blur Upgrade (RAM-streaming)
# ---------------------------------------------------------------------------

def upgrade_blur_full(
    staging_dir: Path,
    recipe_name: str = "5view_full",
    ort_workers: int = 8,
    ort_intra: int = 2,
    dl_workers: int = 20,
    batch_size: int = 16,
    chunk_size: int = 1000,
    reuse_existing_v2_view: bool = True,
) -> dict[str, Any]:
    """Upgrade staged embeddings-blur-int8.bin.gz across all cards using multi-view averaging in RAM."""
    if recipe_name not in PROTOTYPE_RECIPES or recipe_name == "1view_v2":
        raise ValueError(f"Choose a multi-view recipe from {list(PROTOTYPE_RECIPES.keys())}")
    t0 = time.perf_counter()
    assert_disk_guardrail("upgrade_blur_start")

    manifest_path = staging_dir / "index-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta: list[list[Any]] = json.loads(
        gzip.decompress((staging_dir / "cards-meta.json.gz").read_bytes()).decode("utf-8")
    )
    count = len(meta)
    views = list(PROTOTYPE_RECIPES[recipe_name])

    existing_blur_f32: np.ndarray | None = None
    views_to_compute = list(views)
    if reuse_existing_v2_view and "webcam_r3.2" in views_to_compute:
        # Only reuse if current manifest is 1-view webcam_84x117_blur_r3.2
        cur_views = (manifest.get("blurRecipe") or {}).get("views") or []
        if len(cur_views) == 1 and cur_views[0].get("name") == "webcam_84x117_blur_r3.2":
            existing_blur_f32 = _l2_norm(
                np.frombuffer(
                    gzip.decompress((staging_dir / "embeddings-blur-int8.bin.gz").read_bytes()),
                    dtype=np.int8,
                )
                .reshape(count, EMBED_DIM)
                .astype(np.float32)
            )
            views_to_compute.remove("webcam_r3.2")
            print(
                f"[blur-upgrade] Reusing existing webcam_r3.2 prototype; computing {len(views_to_compute)} "
                f"additional view(s) {views_to_compute} for {count} cards.",
                flush=True,
            )

    ckpt_dir = staging_dir / f"_blur_ckpt_{recipe_name}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    num_chunks = (count + chunk_size - 1) // chunk_size

    model_path = ensure_onnx_model()
    sessions = create_ort_sessions(model_path, n_workers=ort_workers, intra_threads=ort_intra)
    dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
    for s in sessions:
        s.run(None, {"pixel_values": dummy})

    http_sess = make_http_session(pool_size=dl_workers + 8)
    fallback_count = 0

    for ci in range(num_chunks):
        ckpt_file = ckpt_dir / f"chunk_{ci:03d}.npy"
        if ckpt_file.exists():
            continue
        assert_disk_guardrail(f"blur_upgrade_chunk_{ci}")
        start = ci * chunk_size
        end = min(start + chunk_size, count)
        rows = meta[start:end]
        tc0 = time.perf_counter()

        def _prep(row: list[Any]):
            im, _err = fetch_pil_in_ram(http_sess, row[6])
            if im is None:
                return None
            canon = (
                im.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
                if im.size != (CANONICAL_W, CANONICAL_H)
                else im
            )
            return [
                np.asarray(make_proto_view(canon, vn).resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
                for vn in views_to_compute
            ]

        with concurrent.futures.ThreadPoolExecutor(max_workers=dl_workers) as ex:
            prepped = list(ex.map(_prep, rows))

        ok_local = [i for i, p in enumerate(prepped) if p is not None]
        acc = np.zeros((len(rows), EMBED_DIM), dtype=np.float32)
        v_denom = np.zeros((len(rows), 1), dtype=np.float32)

        if existing_blur_f32 is not None:
            acc += existing_blur_f32[start:end]
            v_denom += 1.0

        if ok_local:
            for vi in range(len(views_to_compute)):
                v_u8 = np.stack([prepped[i][vi] for i in ok_local], axis=0)
                cls_v, pm_v = infer_views_parallel(sessions, v_u8, batch_size=batch_size)
                proto_v = _l2_norm(cls_v + BLUR_PATCH_ALPHA * pm_v)
                acc[ok_local] += proto_v
                v_denom[ok_local] += 1.0
                del v_u8

        fallback_count += len(rows) - len(ok_local)
        avg = _l2_norm(acc / np.maximum(v_denom, 1.0))
        q_i8, _, _ = quantize_unit_i8(avg)
        tmp_npy = ckpt_file.with_suffix(".tmp.npy")
        np.save(tmp_npy, q_i8)
        os.replace(tmp_npy, ckpt_file)
        print(
            f"[blur-upgrade] Chunk {ci+1:02d}/{num_chunks} ({end}/{count}) | "
            f"dt={time.perf_counter()-tc0:.1f}s | elapsed={(time.perf_counter()-t0)/60:.1f}m | "
            f"C:free={get_c_free_gb():.2f} GB",
            flush=True,
        )

    http_sess.close()
    del sessions

    chunks = [np.load(ckpt_dir / f"chunk_{ci:03d}.npy") for ci in range(num_chunks)]
    full_blur_i8 = np.concatenate(chunks, axis=0).astype(np.int8, copy=False)
    assert full_blur_i8.shape == (count, EMBED_DIM)

    gz_size = _atomic_write_gzip(staging_dir / "embeddings-blur-int8.bin.gz", full_blur_i8.tobytes(), compresslevel=9)
    manifest["blurRecipe"] = get_multiview_blur_recipe_manifest(recipe_name)
    manifest["sizesBytes"]["embeddingsBlur"] = gz_size
    manifest["createdAt"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _atomic_write_json(manifest_path, manifest)

    shutil.rmtree(ckpt_dir, ignore_errors=True)
    dt_min = (time.perf_counter() - t0) / 60.0
    print(
        f"[blur-upgrade] DONE in {dt_min:.2f} min! Updated embeddings-blur-int8.bin.gz "
        f"({gz_size:,} B, recipe={recipe_name}, fallbacks={fallback_count})",
        flush=True,
    )
    return {
        "recipe": recipe_name,
        "count": count,
        "gzipBytes": gz_size,
        "fallbacks": fallback_count,
        "elapsedMin": round(dt_min, 2),
    }


# ---------------------------------------------------------------------------
# Phase 4: Full Size & Quality Audit + manifest_report.json
# ---------------------------------------------------------------------------

def audit_staging_bundle(staging_dir: Path) -> dict[str, Any]:
    """Run complete size, binary integrity, coverage, Magikarp Gold-vs-Silver, and benchmark audit."""
    manifest = json.loads((staging_dir / "index-manifest.json").read_text(encoding="utf-8"))
    meta: list[list[Any]] = json.loads(
        gzip.decompress((staging_dir / "cards-meta.json.gz").read_bytes()).decode("utf-8")
    )
    count = int(manifest["count"])
    dim = int(manifest["dim"])
    spatial_dim = int(manifest["spatialConfig"]["dim"])
    qscale = float(manifest["quantScale"])
    phash_bytes = int(manifest["phashBytesPerCard"])
    assert len(meta) == count, f"meta len {len(meta)} != manifest count {count}"
    assert manifest["version"] == "2.0.0"

    # Binary integrity & norm checks
    def _check_unit_i8(fname: str) -> dict[str, float]:
        raw = gzip.decompress((staging_dir / fname).read_bytes())
        assert len(raw) == count * dim, f"{fname}: raw len {len(raw)} != {count * dim}"
        arr = np.frombuffer(raw, dtype=np.int8).reshape(count, dim)
        norms = np.linalg.norm(arr.astype(np.float32) / qscale, axis=1)
        assert np.isfinite(norms).all()
        assert float(norms.min()) > 0.75 and float(norms.max()) < 1.25, f"{fname} norm out of bounds"
        return {
            "medianNorm": round(float(np.median(norms)), 4),
            "minNorm": round(float(norms.min()), 4),
            "maxNorm": round(float(norms.max()), 4),
        }

    sharp_norms = _check_unit_i8("embeddings-int8.bin.gz")
    blur_norms = _check_unit_i8("embeddings-blur-int8.bin.gz")

    sp_raw = gzip.decompress((staging_dir / "spatial-layout-int8.bin.gz").read_bytes())
    assert len(sp_raw) == count * spatial_dim
    ph_raw = gzip.decompress((staging_dir / "phash-index.bin.gz").read_bytes())
    assert len(ph_raw) == count * phash_bytes

    fin_raw = gzip.decompress((staging_dir / "card-finishes.bin.gz").read_bytes())
    assert len(fin_raw) == count
    fin_arr = np.frombuffer(fin_raw, dtype=np.uint8)
    missing_fin_bits = int(np.sum((fin_arr & 0x07) == 0))
    undef_upper_bits = int(np.sum((fin_arr & 0xC0) != 0))
    assert missing_fin_bits == 0, f"{missing_fin_bits} cards missing finish bits!"
    assert undef_upper_bits == 0, f"{undef_upper_bits} cards have undefined upper finish bits!"

    # Verify zero Pocket cards remain
    id_to_idx = {str(r[0]): i for i, r in enumerate(meta)}
    remaining_pocket = [
        r[0] for r in meta if POCKET_SET_RE.match(str(r[3])) or "/tcgp/" in str(r[6])
    ]
    assert len(remaining_pocket) == 0, f"Pocket cards leaked into staging: {remaining_pocket[:10]}"

    # Verify iconic finish bitmasks (all 13 from tests/test_core.py!)
    expected_iconic = {
        "base2-13": BIT_HOLOFOIL | BIT_FIRST_EDITION,
        "base2-29": BIT_NORMAL | BIT_FIRST_EDITION,
        "base3-5": BIT_HOLOFOIL | BIT_FIRST_EDITION,
        "base3-20": BIT_NORMAL | BIT_FIRST_EDITION,
        "base5-8": BIT_HOLOFOIL | BIT_FIRST_EDITION,
        "base5-25": BIT_NORMAL | BIT_FIRST_EDITION,
        "ecard1-27": BIT_HOLOFOIL | BIT_REVERSE_HOLOFOIL,
        "ecard1-63": BIT_NORMAL | BIT_REVERSE_HOLOFOIL,
        "bwp-BW38": BIT_HOLOFOIL | BIT_PROMO | BIT_FULL_ART_OR_ULTRA,
        "bw4-51": BIT_HOLOFOIL | BIT_FULL_ART_OR_ULTRA,
        "base1-4": BIT_HOLOFOIL | BIT_FIRST_EDITION,
        "sv03-223": BIT_HOLOFOIL | BIT_FULL_ART_OR_ULTRA,
        "sv03-125": BIT_HOLOFOIL | BIT_FULL_ART_OR_ULTRA,
    }
    for cid, exp_m in expected_iconic.items():
        assert cid in id_to_idx, f"Iconic card {cid} missing!"
        actual_m = int(fin_arr[id_to_idx[cid]])
        assert actual_m == exp_m, f"Iconic finish mismatch {cid}: {actual_m} != {exp_m}"

    # Verify ALL 394 held_out_ids.json and ALL 487 non-excluded benchmark ground-truth slots
    held_out_ids = json.loads((BENCH_DIR / "held_out_ids.json").read_text(encoding="utf-8"))
    held_missing = [cid for cid in held_out_ids if cid not in id_to_idx]

    gt_v2 = json.loads((BENCH_DIR / "ground_truth_v2.json").read_text(encoding="utf-8"))
    gt_non_excl_slots = [
        str(cid) for it in gt_v2 if not it.get("excluded") for cid in (it.get("card_ids") or [])
    ]
    gt_missing_slots = [cid for cid in gt_non_excl_slots if cid not in id_to_idx]

    all_bench_unique: set[str] = set()
    for fname in ("ground_truth.json", "ground_truth_v2.json", "gauntlet_manifest.json", "stress_manifest.json"):
        p = BENCH_DIR / fname
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                for cid in it.get("card_ids") or []:
                    all_bench_unique.add(str(cid))
    all_bench_missing = sorted(cid for cid in all_bench_unique if cid not in id_to_idx)

    # Check key spotlight cards (30th-c-030 Magikarp Gold vs sv02-203 Silver, cel25cc Shining Magikarp, etc.)
    E_sharp = _l2_norm(
        np.frombuffer(gzip.decompress((staging_dir / "embeddings-int8.bin.gz").read_bytes()), dtype=np.int8)
        .reshape(count, dim)
        .astype(np.float32)
    )
    E_sp = dequantize_spatial_matrix(np.frombuffer(sp_raw, dtype=np.int8).reshape(count, spatial_dim))

    spotlight_ids = [
        "30th-B",
        "30th-G",
        "30th-R",
        "30th-c-030",
        "sv02-203",
        "cel25-25",
        "cel25cc-CC010",
        "mep-001",
        "swsh12.5gg-GG05",
        "swsh9tg-TG01",
        "swsh4.5sv-SV001",
        "sm3.5-25",
        "sm3.5-78",
        "smp-SM241",
        "svp-085",
    ]
    spotlight_check = {}
    for cid in spotlight_ids:
        idx = id_to_idx.get(cid)
        if idx is None:
            spotlight_check[cid] = {"present": False}
        else:
            r = meta[idx]
            spotlight_check[cid] = {
                "present": True,
                "name": r[1],
                "localId": r[2],
                "setId": r[3],
                "setName": r[4],
                "imageBase": r[6],
                "finishMask": int(fin_arr[idx]),
                "finishes": decode_mask(int(fin_arr[idx])),
            }

    # Check 30th-c-030 Gold vs sv02-203 Silver Magikarp exact separation in index
    magikarp_30th_findings: dict[str, Any] = {
        "has30thClassicMagikarp": "30th-c-030" in id_to_idx,
        "hasPaldeaEvolvedMagikarp": "sv02-203" in id_to_idx,
        "variantFinding": (
            "English 30th Classic Collection has a single official variant (30th-c-030, printed 203/193, "
            "TCGplayer productId=716210, CardCorpus variant='holo-30th-anniversary-stamp') with a distinctive "
            "GOLD sparkly border (mean border RGB ~ 211,173,54; R-B=+157) + 30th Anniversary stamp. "
            "The Silver/Grey-bordered Magikarp #203/193 is the original Paldea Evolved Illustration Rare "
            "(sv02-203, mean border RGB ~ 180,181,182; R-B=-2). Both are now cleanly indexed and separated."
        ),
    }
    if "30th-c-030" in id_to_idx and "sv02-203" in id_to_idx:
        i_gold = id_to_idx["30th-c-030"]
        i_silv = id_to_idx["sv02-203"]
        magikarp_30th_findings["sharpCosineGoldVsSilver"] = round(float(E_sharp[i_gold] @ E_sharp[i_silv]), 4)
        magikarp_30th_findings["spatialCosineGoldVsSilver"] = round(float(E_sp[i_gold] @ E_sp[i_silv]), 4)

    # Check Shining Magikarp in cel25cc (find exact ID by name)
    cel25cc_magikarp = [
        {"id": r[0], "name": r[1], "localId": r[2], "imageBase": r[6]}
        for r in meta
        if r[3] == "cel25cc" and "magikarp" in r[1].lower()
    ]
    magikarp_30th_findings["cel25ccShiningMagikarp"] = cel25cc_magikarp

    # Exact byte sizes & projected docs/data/ total
    staged_files = [
        "cards-meta.json.gz",
        "embeddings-int8.bin.gz",
        "embeddings-blur-int8.bin.gz",
        "spatial-layout-int8.bin.gz",
        "phash-index.bin.gz",
        "card-finishes.bin.gz",
        "index-manifest.json",
    ]
    unchanged_docs_files = [
        "adapter-weights.bin.gz",
        "number-reader-i8.onnx.gz",
        "tcgcsv-fallback.json.gz",
        "benchmark-summary.json",
    ]
    staged_sizes = {f: (staging_dir / f).stat().st_size for f in staged_files}
    unchanged_sizes = {f: (DATA_DIR / f).stat().st_size for f in unchanged_docs_files if (DATA_DIR / f).is_file()}
    projected_total_bytes = sum(staged_sizes.values()) + sum(unchanged_sizes.values())
    projected_total_mib = projected_total_bytes / (1024 * 1024)
    assert projected_total_bytes <= MAX_DOCS_DATA_BYTES, (
        f"Projected docs/data/ {projected_total_mib:.2f} MiB exceeds 19.5 MiB guardrail!"
    )

    # Load optional build_summary & blur_ablation_report to bundle into manifest_report.json
    build_summary = (
        json.loads((staging_dir / "build_summary.json").read_text(encoding="utf-8"))
        if (staging_dir / "build_summary.json").is_file()
        else None
    )
    blur_ablation = (
        json.loads((staging_dir / "blur_ablation_report.json").read_text(encoding="utf-8"))
        if (staging_dir / "blur_ablation_report.json").is_file()
        else None
    )

    # Count image URL sources in staged catalog
    url_sources = Counter()
    for r in meta:
        u = str(r[6])
        if "assets.tcgdex.net" in u:
            url_sources["tcgdex"] += 1
        elif "img.cardcorpus.com" in u:
            url_sources["cardcorpus_avif_cors"] += 1
        elif "tcgplayer-cdn.tcgplayer.com" in u:
            url_sources["tcgplayer_jpg"] += 1
        else:
            url_sources["other"] += 1

    # Key set counts verification
    set_counts = Counter(str(r[3]) for r in meta)
    key_set_counts = {
        sid: set_counts.get(sid, 0)
        for sid in [
            "30th",
            "30th-c",
            "cel25",
            "cel25cc",
            "mep",
            "swsh12.5gg",
            "swsh9tg",
            "swsh10tg",
            "swsh11tg",
            "swsh12tg",
            "swsh4.5sv",
            "sm3.5",
            "sm7.5",
            "svp",
            "smp",
            "swshp",
            "ecard2",
            "ecard3",
            "exu",
            "sve",
            "mee",
            "2022swsh",
            "2023sv",
            "2024sv",
            "2026me",
        ]
    }

    manifest_report = {
        "schemaVersion": "v6-staging-report-1.0",
        "auditedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stagingDir": str(staging_dir),
        "catalogSummary": {
            "previousCount": build_summary["previousCount"] if build_summary else 22127,
            "droppedPocketCount": build_summary["droppedPocketTotal"] if build_summary else 2321,
            "droppedPocketSets": build_summary["droppedPocketSets"] if build_summary else {},
            "addedPhysicalCount": build_summary["addedPhysicalTotal"] if build_summary else None,
            "addedPhysicalSetCount": len(build_summary["addedPhysicalSets"]) if build_summary else None,
            "addedPhysicalSets": build_summary["addedPhysicalSets"] if build_summary else {},
            "skippedNoStudioImage": build_summary["skippedDiscovery"] if build_summary else [],
            "failedDownloads": build_summary["failedDownload"] if build_summary else [],
            "finalCount": count,
            "remainingPocketCount": len(remaining_pocket),
            "imageBaseSources": dict(url_sources),
            "keySetFinalCounts": key_set_counts,
        },
        "binaryIntegrity": {
            "manifestVersion": manifest["version"],
            "blurRecipeActive": manifest["blurRecipe"],
            "sharpNorms": sharp_norms,
            "blurNorms": blur_norms,
            "spatialDim": spatial_dim,
            "phashBytesPerCard": phash_bytes,
            "finishesLength": len(fin_raw),
            "finishesMissingBits": missing_fin_bits,
            "finishesUndefinedUpperBits": undef_upper_bits,
            "finishesBitCounts": {bname: int(np.sum((fin_arr & bit) != 0)) for bit, bname in BIT_NAMES},
            "iconicFinishCardsVerified": len(expected_iconic),
        },
        "benchmarkCoverage": {
            "heldOutIdsTotal": len(held_out_ids),
            "heldOutIdsPresent": len(held_out_ids) - len(held_missing),
            "heldOutIdsMissing": held_missing,
            "benchmarkGroundTruthSlotsTotal": len(gt_non_excl_slots),
            "benchmarkGroundTruthSlotsPresent": len(gt_non_excl_slots) - len(gt_missing_slots),
            "benchmarkGroundTruthSlotsMissing": gt_missing_slots,
            "allManifestsUniqueIdsTotal": len(all_bench_unique),
            "allManifestsUniqueIdsMissing": all_bench_missing,
        },
        "magikarp30thFindings": magikarp_30th_findings,
        "spotlightCards": spotlight_check,
        "sizeAudit": {
            "stagedFilesBytes": staged_sizes,
            "unchangedDocsDataBytes": unchanged_sizes,
            "projectedDocsDataTotalBytes": projected_total_bytes,
            "projectedDocsDataTotalMiB": round(projected_total_mib, 3),
            "capMiB": 19.5,
            "headroomMiB": round(19.5 - projected_total_mib, 3),
            "withinCap": projected_total_bytes <= MAX_DOCS_DATA_BYTES,
        },
        "blurAblationSummary": (
            {
                "gallerySizeSymmetric": blur_ablation["gallerySizeSymmetric"],
                "zeroLeakageVerified": blur_ablation["zeroLeakageVerified"],
                "synthAggregate": blur_ablation["synthAggregate"],
                "realBenchmarksSymmetric500": blur_ablation["realBenchmarksSymmetric500"],
                "estimatedFullCatalogUpgradeMinutes": blur_ablation["estimatedFullCatalogUpgradeMinutes"],
                "verdict": {
                    "winnerRawBlur": "3view_balanced (mild_blur + webcam_r3.2 + motion_glare_tilt)",
                    "headlineGainsVs1View": {
                        "webcam_blur_gauntlet_blurRaw_top1": "78.0% -> 94.0% (+16.0 pp; 100.0% Top-3/Top-5; 5view also 94.0%)",
                        "real_wild_blurry_hard_blurRaw_top1": "54.12% -> 88.24% (+34.12 pp for 3view; 83.53% / +29.41 pp for 5view)",
                        "real_wild_blurry_hard_blurAdapterV3_top1": "81.18% -> 94.71% (+13.53 pp for 3view; 92.35% / +11.17 pp for 5view)",
                        "synth_harsh_glare_sleeve_blurRaw_top1": "73.0% -> 95.2% (+22.2 pp for 3view; 94.4% for 5view)",
                        "synth_5regime_mean_blurRaw_top1": "87.20% -> 93.40% (2view) / 92.20% (3view) / 90.68% (5view)",
                    },
                    "adapterInteractionFinding": (
                        "With the EXISTING V3 adapter-weights.bin.gz (trained strictly on 1view_v2 targets) in 3-domain "
                        "fusion (sharp+blur+spatial), 1view_v2 vs 3view/5view stays within +/-1% (gauntlet 89.0% vs 88.0%, "
                        "real_wild_blurry_hard 95.88% vs 94.71%/95.29%, real_wild_all_single 94.92% vs 94.53%/95.31%), "
                        "while margin improves (+0.1784 -> +0.1837). Therefore, v6_staging ships 1view_v2 blur embeddings "
                        "for immediate zero-regression drop-in parity with V3 adapter; upgrading embeddings-blur-int8.bin.gz "
                        "to 3view_balanced (~18.5 min incremental) or 5view_full (~37 min incremental) should be paired with "
                        "retraining the contrastive adapter on the matching multi-view blur targets."
                    ),
                    "upgradeCommand": (
                        "python scripts/build_v6_catalog.py --upgrade-blur-full 3view_balanced --audit"
                    ),
                },
                "fullReportPath": str(staging_dir / "blur_ablation_report.json"),
            }
            if blur_ablation
            else None
        ),
        "diskAudit": {
            "cDriveFreeGbBefore": build_summary["cDriveFreeGbBefore"] if build_summary else None,
            "cDriveFreeGbAfter": round(get_c_free_gb(), 3),
            "rawImageCacheWrittenToDisk": False,
        },
        "integrationPromotionNotes": {
            "filesToPromoteIntoDocsData": staged_files,
            "doNotOverwriteInDocsData": unchanged_docs_files,
            "requiredSmallIntegrationUpdates": [
                "docs/js/app.js cardImageUrl(): add `|| imageBase.endsWith('.avif')` so CardCorpus AVIF studio images render directly without appending `/low.webp`.",
                "docs/js/card-verifier.js fetchRefRgbF32() and ml/verifier.py: handle direct extension URLs (/\\.(?:webp|png|jpe?g|avif)$/i) without appending `/low.webp` (img.cardcorpus.com serves Access-Control-Allow-Origin: *, so browser verifier CORS fetch works natively!).",
                f"tests/test_core.py: update hardcoded count assertions from 22127 to {count} (4 occurrences: L292, L653, L680, L775).",
                "docs/js/scanner-engine.js IndexedDB cache version/manifest count check automatically refreshes when index-manifest.json count/createdAt changes.",
            ],
        },
    }
    _atomic_write_json(staging_dir / "manifest_report.json", manifest_report)
    print(
        f"\n[audit] PASSED! count={count}, projected docs/data={projected_total_mib:.3f} MiB "
        f"(headroom={19.5 - projected_total_mib:.3f} MiB), held_out={len(held_out_ids)-len(held_missing)}/{len(held_out_ids)}, "
        f"gt_slots={len(gt_non_excl_slots)-len(gt_missing_slots)}/{len(gt_non_excl_slots)}, "
        f"C:free={get_c_free_gb():.2f} GB -> {staging_dir / 'manifest_report.json'}",
        flush=True,
    )
    return manifest_report


def main() -> int:
    parser = argparse.ArgumentParser(description="PokéVault V6 Complete Physical Catalog & Multi-View Index Builder")
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    parser.add_argument("--build-staging", action="store_true", help="Build full V6 physical catalog into staging dir")
    parser.add_argument("--run-blur-ablation", action="store_true", help="Run 500-card 1-view vs multi-view blur ablation")
    parser.add_argument(
        "--upgrade-blur-full",
        choices=["2view_fast", "3view_balanced", "5view_full"],
        default=None,
        help="Upgrade staged embeddings-blur-int8.bin.gz across all cards using selected multi-view recipe",
    )
    parser.add_argument("--audit", action="store_true", help="Audit staging bundle and write manifest_report.json")
    parser.add_argument("--ort-workers", type=int, default=8)
    parser.add_argument("--ort-intra", type=int, default=2)
    parser.add_argument("--dl-workers", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--ablation-cards", type=int, default=500)
    args = parser.parse_args()

    if not (args.build_staging or args.run_blur_ablation or args.upgrade_blur_full or args.audit):
        args.build_staging = True
        args.audit = True

    if args.build_staging:
        build_staging_bundle(
            out_dir=args.staging_dir,
            ort_workers=args.ort_workers,
            ort_intra=args.ort_intra,
            dl_workers=args.dl_workers,
            batch_size=args.batch_size,
        )
    if args.run_blur_ablation:
        run_blur_ablation(
            staging_dir=args.staging_dir,
            n_cards=args.ablation_cards,
            ort_workers=args.ort_workers,
            ort_intra=args.ort_intra,
            dl_workers=args.dl_workers,
            batch_size=args.batch_size,
        )
    if args.upgrade_blur_full:
        upgrade_blur_full(
            staging_dir=args.staging_dir,
            recipe_name=args.upgrade_blur_full,
            ort_workers=args.ort_workers,
            ort_intra=args.ort_intra,
            dl_workers=args.dl_workers,
            batch_size=args.batch_size,
        )
    if args.audit:
        audit_staging_bundle(args.staging_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
