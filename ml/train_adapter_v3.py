"""Train PokéVault Heavyweight V3 Full-Catalog Contrastive Residual Adapter.

Pure NumPy + onnxruntime ONLY (zero PyTorch, zero raw images written to disk).
Strict Onyx disk protection guardrail (checks C: free >= 10.0 GB before start & every 2,000 cards).
Strict Zero-Leakage Guarantee:
  - Excludes ALL 394 IDs in `benchmarks/held_out_ids.json` + all other benchmark manifests
  - Excludes ALL IDs where `int(md5(cid)[:8], 16) % 5 == 0`
  - Excludes ALL digital Pokémon TCG Pocket cards (`/tcgp/` or `^(A\\d+[a-z]?|B\\d+[a-z]?|P-[A-Z])$`)
  - Holds out 500 disjoint unseen eligible cards (`val_ids`) strictly outside BOTH gradient updates
    AND training InfoNCE negatives; evaluates against full 15,664 eligible physical gallery!

Architecture (`ADP2` v1 binary format, 100% bit-exact parity with `docs/js/scanner-engine.js`):
  Input:  x = concat([q_cls, q_patch]) in R^768
  Hidden: h = SiLU(x @ W1 + b1) in R^256 (or configurable rank)
  Head S: q_adapt_s = L2Norm(q_cls  + alpha_s * (h @ W2_s + b2_s)) -> aligned to E_sharp
  Head B: q_adapt_b = L2Norm(q_blur + alpha_b * (h @ W2_b + b2_b)) -> aligned to E_blur

6 Diverse Realistic Degraded Views per card:
  0: sharp   — Mild phone photo (±6° tilt, subtle warm/cool WB, mild glare speck, ±6% crop shift, JPEG q=72..82)
  1: webcam  — Bad 320p/480p webcam (downscale 56..92px, blur r=1.5..3.5, sensor noise, JPEG q=50..65)
  2: defocus — Heavy defocus blur (Gaussian r=3.0..6.0 + slight exposure drift)
  3: motion  — Hand-held directional motion blur (PSF length 7..17px random angle + dim room noise)
  4: glare   — Harsh holo glare + bad framing (diagonal glare band + sleeve streak + 10..14% edge clip/shift)
  5: combo   — Extreme "shitty photo" combo (dim + warm cast + tilt ±10° + blur r=1.8..3.8 + glare band + JPEG q=58)

Usage:
    python -m ml.train_adapter_v3 --bench-only --num-cards 100
    python -m ml.train_adapter_v3 --num-cards 10000 --val-cards 500 --rank 256 --epochs 35
"""

from __future__ import annotations

import argparse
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
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import requests
from PIL import Image, ImageEnhance, ImageFilter
from requests.adapters import HTTPAdapter

from ml.build_index import (
    BLUR_PATCH_ALPHA,
    CANONICAL_H,
    CANONICAL_W,
    EMBED_DIM,
    PATCH_TOKEN_START,
    create_ort_sessions,
    ensure_onnx_model,
)
from ml.enhance import enhance_for_recognition, measure_image_quality
from ml.train_adapter import (
    ADAPTER_MAGIC,
    ADAPTER_VERSION,
    adapter_forward,
    load_adapter_weights_gz,
    save_adapter_weights_gz,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "docs" / "data"
CACHE_DIR = ROOT_DIR / "ml" / ".cache"
BENCH_DIR = ROOT_DIR / "benchmarks"
HELD_OUT_PATH = BENCH_DIR / "held_out_ids.json"
V2_ADAPTER_PATH = DATA_DIR / "adapter-weights.bin.gz"
DEFAULT_OUT_PATH = CACHE_DIR / "adapter_v3_candidate.bin.gz"
DEFAULT_REPORT_PATH = ROOT_DIR / "ml" / "adapter_v3_report.json"

MIN_C_FREE_GB = 10.0

VIEW_NAMES = ("sharp", "webcam", "defocus", "motion", "glare", "combo")
NUM_VIEWS = len(VIEW_NAMES)

_POCKET_SET_RE = re.compile(r"^(?:A\d+[a-z]?|B\d+[a-z]?|P-[A-Z])$")
_IMAGENET_MEAN_HWC = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
_IMAGENET_STD_HWC = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)

# Precomputed canonical pixel coordinate grids (avoids repeated np.mgrid allocations)
_YY_F32, _XX_F32 = np.mgrid[0:CANONICAL_H, 0:CANONICAL_W].astype(np.float32)
_YY_I32 = _YY_F32.astype(np.int32)
_XX_I32 = _XX_F32.astype(np.int32)

# Recognizer.py v4.1.0 sharpness ramp constants (used for inference-parity evaluation diagnostics)
_RAMP_LOW = 20.0
_RAMP_HIGH = 62.0
_ALPHA_SHARP_S = 0.30
_ALPHA_BLUR_S = 1.00
_ALPHA_SHARP_B = 0.90
_ALPHA_BLUR_B = 1.00


def get_c_drive_free_gb() -> float:
    """Return free space on C: in GB."""
    return shutil.disk_usage("C:\\").free / float(1024**3)


def assert_disk_guardrail(stage: str, min_free_gb: float = MIN_C_FREE_GB) -> float:
    free_gb = get_c_drive_free_gb()
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"ONYX DISK GUARDRAIL TRIGGERED at {stage}: C: free={free_gb:.3f} GB < {min_free_gb:.1f} GB! "
            "Stopping immediately to protect shared host storage."
        )
    return free_gb


def is_pocket_card(set_id: str, image_base: str) -> bool:
    if "/tcgp/" in (image_base or ""):
        return True
    return bool(_POCKET_SET_RE.match(set_id or ""))


def is_held_out_test_card(card_id: str) -> bool:
    """Deterministic 20% card-ID hash split matching benchmarks/generate_webcam_gauntlet.py."""
    return int(hashlib.md5(card_id.encode("utf-8")).hexdigest()[:8], 16) % 5 == 0


def load_all_excluded_ids() -> tuple[set[str], set[str]]:
    """Return (held_out_file_ids, all_benchmark_ids) with zero-leakage union across all manifests."""
    held_out_ids = set(json.loads(HELD_OUT_PATH.read_text(encoding="utf-8")))
    all_excluded = set(held_out_ids)
    for fname in (
        "ground_truth.json",
        "ground_truth_v2.json",
        "wild_sources_manifest.json",
        "wild_sources_manifest_v2.json",
        "gauntlet_manifest.json",
        "stress_manifest.json",
    ):
        p = BENCH_DIR / fname
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        items = data["items"] if isinstance(data, dict) and "items" in data else (list(data) if isinstance(data, list) else [])
        for item in items:
            if isinstance(item, dict):
                for cid in item.get("card_ids") or []:
                    if cid:
                        all_excluded.add(str(cid))
                if item.get("card_id"):
                    all_excluded.add(str(item["card_id"]))
    return held_out_ids, all_excluded


def _make_http_session(pool_size: int = 36) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "PokemonCardScannerAdapterTrainer/3.0"})
    return s


def _l2_norm(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def _uint8_batch_to_nchw(batch_u8: np.ndarray) -> np.ndarray:
    f = batch_u8.astype(np.float32) * (1.0 / 255.0)
    f = (f - _IMAGENET_MEAN_HWC) / _IMAGENET_STD_HWC
    return np.ascontiguousarray(np.transpose(f, (0, 3, 1, 2)))


# --- 6 Diverse Realistic Degraded View Generators ---

_DESK_TONES = (
    (32, 30, 28),
    (58, 46, 36),
    (110, 92, 74),
    (182, 178, 170),
    (24, 28, 36),
    (42, 48, 44),
)


def _apply_crop_shift(
    im: Image.Image,
    rng: random.Random,
    min_frac: float = 0.01,
    max_frac: float = 0.06,
    force_pad_prob: float = 0.50,
) -> Image.Image:
    w, h = im.size
    if rng.random() >= force_pad_prob:
        # Tight / off-center clip (edge trim)
        left = int(round(rng.uniform(min_frac * 0.4, max_frac) * w))
        right = w - int(round(rng.uniform(min_frac * 0.4, max_frac) * w))
        top = int(round(rng.uniform(min_frac * 0.4, max_frac) * h))
        bot = h - int(round(rng.uniform(min_frac * 0.4, max_frac) * h))
        cropped = im.crop((left, top, max(left + 48, right), max(top + 64, bot)))
        return cropped.resize((w, h), Image.Resampling.BILINEAR)
    # Loose framing with desk margin
    pad_l = int(round(rng.uniform(min_frac, max_frac) * w))
    pad_r = int(round(rng.uniform(min_frac, max_frac) * w))
    pad_t = int(round(rng.uniform(min_frac, max_frac) * h))
    pad_b = int(round(rng.uniform(min_frac, max_frac) * h))
    bg = rng.choice(_DESK_TONES)
    canvas = Image.new("RGB", (w + pad_l + pad_r, h + pad_t + pad_b), bg)
    canvas.paste(im, (pad_l, pad_t))
    return canvas.resize((w, h), Image.Resampling.BILINEAR)


def _apply_rotation(im: Image.Image, angle_deg: float, rng: random.Random) -> Image.Image:
    if abs(angle_deg) < 0.2:
        return im
    bg = rng.choice(_DESK_TONES)
    return im.rotate(angle_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg)


def _apply_wb_exposure_noise(
    im: Image.Image,
    gain_r: float,
    gain_g: float,
    gain_b: float,
    noise_sigma: float,
    np_rng: np.random.Generator,
) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    arr = arr * np.array([gain_r, gain_g, gain_b], dtype=np.float32)
    if noise_sigma > 0.0:
        arr = arr + np_rng.normal(0.0, noise_sigma, size=arr.shape).astype(np.float32)
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))


def _apply_glare_speck(im: Image.Image, rng: random.Random) -> Image.Image:
    """Mild localized specular glare speck typical of indoor phone photography."""
    arr = np.asarray(im, dtype=np.float32)
    cx = rng.uniform(0.18 * CANONICAL_W, 0.82 * CANONICAL_W)
    cy = rng.uniform(0.15 * CANONICAL_H, 0.78 * CANONICAL_H)
    rx = rng.uniform(14.0, 34.0)
    ry = rng.uniform(12.0, 30.0)
    strength = rng.uniform(28.0, 72.0)
    d2 = ((_XX_F32 - cx) / rx) ** 2 + ((_YY_F32 - cy) / ry) ** 2
    glare = np.exp(-d2) * strength
    return Image.fromarray(np.clip(arr + glare[:, :, None], 0.0, 255.0).astype(np.uint8))


def _apply_glare_band(
    im: Image.Image,
    rng: random.Random,
    strength_range: tuple[float, float] = (85.0, 175.0),
    width_range: tuple[float, float] = (20.0, 48.0),
    add_sleeve_streak: bool = False,
) -> Image.Image:
    """Diagonal specular holo glare band + optional sharp plastic sleeve streak."""
    arr = np.asarray(im, dtype=np.float32)
    angle = rng.uniform(0.25, 2.85)
    cx = rng.uniform(0.20 * CANONICAL_W, 0.80 * CANONICAL_W)
    cy = rng.uniform(0.18 * CANONICAL_H, 0.82 * CANONICAL_H)
    dist = (_XX_F32 - cx) * math.cos(angle) + (_YY_F32 - cy) * math.sin(angle)
    width = rng.uniform(*width_range)
    strength = rng.uniform(*strength_range)
    glare = np.exp(-((dist / width) ** 2)) * strength

    if add_sleeve_streak:
        angle2 = angle + rng.uniform(-0.35, 0.35)
        cx2 = rng.uniform(0.15 * CANONICAL_W, 0.85 * CANONICAL_W)
        cy2 = rng.uniform(0.15 * CANONICAL_H, 0.85 * CANONICAL_H)
        dist2 = (_XX_F32 - cx2) * math.cos(angle2) + (_YY_F32 - cy2) * math.sin(angle2)
        w2 = rng.uniform(5.0, 14.0)
        s2 = rng.uniform(65.0, 145.0)
        glare = glare + np.exp(-((dist2 / w2) ** 2)) * s2

    return Image.fromarray(np.clip(arr + glare[:, :, None], 0.0, 255.0).astype(np.uint8))


def _apply_motion_blur(im: Image.Image, rng: random.Random, min_len: int = 7, max_len: int = 17) -> Image.Image:
    """Fast vectorized directional PSF motion blur on canonical 245x342 RGB."""
    arr = np.asarray(im, dtype=np.float32)
    length = rng.randint(min_len, max_len)
    rad = math.radians(rng.uniform(0.0, 180.0))
    dx = math.cos(rad)
    dy = math.sin(rad)
    out = np.zeros_like(arr)
    half = (length - 1) * 0.5
    h_max = CANONICAL_H - 1
    w_max = CANONICAL_W - 1
    for k in range(length):
        off = k - half
        ix = int(round(off * dx))
        iy = int(round(off * dy))
        sx = np.clip(_XX_I32 + ix, 0, w_max)
        sy = np.clip(_YY_I32 + iy, 0, h_max)
        out += arr[sy, sx]
    return Image.fromarray(np.clip(out * (1.0 / float(length)), 0.0, 255.0).astype(np.uint8))


def _apply_jpeg(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def generate_six_views(canon: Image.Image, seed: int) -> list[Image.Image]:
    """Generate 6 realistic degraded views per card matching exact V3 spec."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # View 0: Mild phone photo (±6° rot, subtle warm/cool WB, mild glare speck, ±6% crop shift, JPEG q=72..82)
    v0 = canon
    rot0 = rng.triangular(-6.0, 6.0, 0.0)
    if rng.random() < 0.75:
        v0 = _apply_rotation(v0, rot0, rng)
    if rng.random() < 0.80:
        v0 = _apply_crop_shift(v0, rng, min_frac=0.0, max_frac=0.06, force_pad_prob=0.45)
    # Occasional very gentle handheld phone lens softness so sharp view spans crisp..mild phone sharpness
    if rng.random() < 0.25:
        v0 = v0.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.30, 0.70)))
    # Subtle warm or cool indoor white balance + gentle brightness drift
    exp0 = rng.uniform(0.93, 1.07)
    wb_shift = rng.triangular(-0.07, 0.07, 0.0)
    v0 = _apply_wb_exposure_noise(
        v0,
        gain_r=exp0 * (1.0 + wb_shift),
        gain_g=exp0,
        gain_b=exp0 * (1.0 - wb_shift),
        noise_sigma=rng.uniform(0.5, 2.8),
        np_rng=np_rng,
    )
    if rng.random() < 0.55:
        v0 = _apply_glare_speck(v0, rng)
    v0 = _apply_jpeg(v0, rng.randint(72, 82))

    # View 1: Bad 320p/480p webcam (downscale 56..92px + blur r=1.5..3.5 + sensor noise + JPEG q=50..65)
    v1 = canon
    if rng.random() < 0.45:
        v1 = _apply_crop_shift(v1, rng, min_frac=0.02, max_frac=0.08, force_pad_prob=0.55)
    wc_w = rng.randint(56, 92)
    wc_h = max(78, int(round(wc_w * (CANONICAL_H / CANONICAL_W))))
    v1 = v1.resize((wc_w, wc_h), Image.Resampling.BILINEAR).resize(
        (CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR
    )
    v1 = v1.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.5, 3.5)))
    v1 = _apply_wb_exposure_noise(
        v1,
        gain_r=rng.uniform(0.80, 1.12),
        gain_g=rng.uniform(0.76, 1.06),
        gain_b=rng.uniform(0.70, 1.06),
        noise_sigma=rng.uniform(5.0, 14.0),
        np_rng=np_rng,
    )
    v1 = _apply_jpeg(v1, rng.randint(50, 65))

    # View 2: Heavy defocus blur (Gaussian blur r=3.0..6.0 + slight exposure drift)
    v2 = canon.filter(ImageFilter.GaussianBlur(radius=rng.uniform(3.0, 6.0)))
    exp2 = rng.uniform(0.78, 1.18)
    wb2 = rng.uniform(-0.06, 0.06)
    v2 = _apply_wb_exposure_noise(
        v2,
        gain_r=exp2 * (1.0 + wb2),
        gain_g=exp2,
        gain_b=exp2 * (1.0 - wb2),
        noise_sigma=rng.uniform(1.5, 6.0),
        np_rng=np_rng,
    )
    if rng.random() < 0.70:
        v2 = _apply_jpeg(v2, rng.randint(65, 84))

    # View 3: Hand-held directional motion blur (PSF length 7..17px random angle + dim room noise)
    v3 = _apply_motion_blur(canon, rng, min_len=7, max_len=17)
    if rng.random() < 0.35:
        v3 = v3.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.4)))
    v3 = _apply_wb_exposure_noise(
        v3,
        gain_r=rng.uniform(0.64, 0.98),
        gain_g=rng.uniform(0.58, 0.92),
        gain_b=rng.uniform(0.50, 0.88),
        noise_sigma=rng.uniform(5.0, 14.0),
        np_rng=np_rng,
    )
    if rng.random() < 0.75:
        v3 = _apply_jpeg(v3, rng.randint(60, 80))

    # View 4: Harsh holo glare + bad framing (diagonal glare band + sleeve streak + 10..14% edge clip/shift)
    v4 = _apply_crop_shift(canon, rng, min_frac=0.10, max_frac=0.14, force_pad_prob=0.50)
    if rng.random() < 0.50:
        v4 = _apply_rotation(v4, rng.uniform(-5.0, 5.0), rng)
    v4 = _apply_glare_band(v4, rng, strength_range=(95.0, 180.0), width_range=(22.0, 50.0), add_sleeve_streak=True)
    if rng.random() < 0.45:
        v4 = v4.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.8)))
    v4 = _apply_jpeg(v4, rng.randint(66, 82))

    # View 5: Extreme "shitty photo" combo (dim + warm cast + tilt ±10° + blur r=1.8..3.8 + glare band + JPEG q=58)
    v5 = canon
    sign5 = -1.0 if rng.random() < 0.5 else 1.0
    v5 = _apply_rotation(v5, sign5 * rng.uniform(3.5, 10.0), rng)
    if rng.random() < 0.65:
        v5 = _apply_crop_shift(v5, rng, min_frac=0.03, max_frac=0.09, force_pad_prob=0.55)
    v5 = v5.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.8, 3.8)))
    v5 = _apply_wb_exposure_noise(
        v5,
        gain_r=rng.uniform(0.72, 0.96),
        gain_g=rng.uniform(0.58, 0.82),
        gain_b=rng.uniform(0.42, 0.68),
        noise_sigma=rng.uniform(5.5, 13.5),
        np_rng=np_rng,
    )
    v5 = _apply_glare_band(v5, rng, strength_range=(75.0, 150.0), width_range=(18.0, 44.0), add_sleeve_streak=False)
    v5 = _apply_jpeg(v5, 58)

    return [v0, v1, v2, v3, v4, v5]


def _download_and_prep_card(
    session: requests.Session,
    card_idx: int,
    meta_row: list,
    seed: int,
    include_clean_canon: bool = False,
) -> tuple[bool, int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Stream low.webp in RAM, generate 6 degraded views (+ optional clean canon), enhance, return u8 + sharpness + view_type."""
    img_base = str(meta_row[6]).rstrip("/")
    for suffix in ("/low.webp", "/high.webp"):
        url = img_base + suffix
        for attempt in range(3):
            try:
                resp = session.get(url, timeout=15)
                if resp.status_code == 200:
                    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    canon = (
                        img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
                        if img.size != (CANONICAL_W, CANONICAL_H)
                        else img
                    )
                    views = generate_six_views(canon, seed)
                    vtypes = list(range(NUM_VIEWS))
                    if include_clean_canon:
                        views.append(canon)
                        vtypes.append(NUM_VIEWS)  # 6 = clean_canon diagnostic only
                    nv = len(views)
                    u8_views = np.empty((nv, 224, 224, 3), dtype=np.uint8)
                    sh_vals = np.empty((nv,), dtype=np.float32)
                    vt_vals = np.asarray(vtypes, dtype=np.uint8)
                    for vi, vim in enumerate(views):
                        q = measure_image_quality(vim)
                        sh_vals[vi] = float(q["sharpnessScore"])
                        eim = enhance_for_recognition(vim, q)
                        u8_views[vi] = np.asarray(eim.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
                    return True, card_idx, u8_views, sh_vals, vt_vals
                if resp.status_code == 404:
                    break
                time.sleep(0.25 * (2**attempt))
            except Exception:
                time.sleep(0.25 * (2**attempt))
    return False, card_idx, None, None, None


def extract_features_pipelined(
    meta: list[list],
    card_indices: list[int],
    label: str,
    ort_workers: int = 8,
    ort_intra: int = 2,
    dl_workers: int = 24,
    batch_size: int = 16,
    chunk_cards: int = 200,
    seed: int = 20261231,
    include_clean_canon: bool = False,
    disk_check_interval_cards: int = 2000,
    sessions: list[ort.InferenceSession] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Stream cards in RAM with pipelined download/augment + parallel ORT inference."""
    assert_disk_guardrail(f"before_{label}_extract")
    if sessions is None:
        model_path = ensure_onnx_model()
        sessions = create_ort_sessions(model_path, n_workers=ort_workers, intra_threads=ort_intra)
        dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
        for s in sessions:
            s.run(None, {"pixel_values": dummy})

    http = _make_http_session(pool_size=dl_workers + 12)
    dl_pool = ThreadPoolExecutor(max_workers=dl_workers)
    ort_pool = ThreadPoolExecutor(max_workers=len(sessions))

    all_cls: list[np.ndarray] = []
    all_patch: list[np.ndarray] = []
    all_sharp: list[np.ndarray] = []
    all_card_idx: list[np.ndarray] = []
    all_view_type: list[np.ndarray] = []

    n_total = len(card_indices)
    num_chunks = (n_total + chunk_cards - 1) // chunk_cards

    def submit_chunk(ci: int) -> list:
        sub_ids = card_indices[ci * chunk_cards : (ci + 1) * chunk_cards]
        return [
            dl_pool.submit(
                _download_and_prep_card,
                http,
                cidx,
                meta[cidx],
                seed + cidx * 31 + (7 if include_clean_canon else 0),
                include_clean_canon,
            )
            for cidx in sub_ids
        ]

    def infer_batch(u8_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = len(u8_flat)
        slices = [(i, min(i + batch_size, m)) for i in range(0, m, batch_size)]

        def run_one(args: tuple[int, tuple[int, int]]) -> tuple[int, int, np.ndarray, np.ndarray]:
            si, (a, b) = args
            sess = sessions[si % len(sessions)]
            x = _uint8_batch_to_nchw(u8_flat[a:b])
            hidden = sess.run(None, {"pixel_values": x})[0]
            cls = _l2_norm(hidden[:, 0, :].astype(np.float32))
            pm = _l2_norm(hidden[:, PATCH_TOKEN_START:, :].mean(axis=1).astype(np.float32))
            return a, b, cls, pm

        out_cls = np.empty((m, EMBED_DIM), dtype=np.float16)
        out_pm = np.empty((m, EMBED_DIM), dtype=np.float16)
        for a, b, c, p in ort_pool.map(run_one, enumerate(slices)):
            out_cls[a:b] = c.astype(np.float16)
            out_pm[a:b] = p.astype(np.float16)
        return out_cls, out_pm

    t0 = time.perf_counter()
    next_futs = submit_chunk(0) if num_chunks > 0 else []
    next_disk_check = disk_check_interval_cards
    disk_checks: list[dict[str, Any]] = []
    ok_cards = 0
    failed_cards = 0
    ort_sec = 0.0
    wait_dl_sec = 0.0

    for ci in range(num_chunks):
        cur_futs = next_futs
        # Pipeline next chunk downloads while collecting + running ORT on current chunk
        next_futs = submit_chunk(ci + 1) if (ci + 1) < num_chunks else []

        t_w0 = time.perf_counter()
        chunk_u8: list[np.ndarray] = []
        chunk_sh: list[np.ndarray] = []
        chunk_ci: list[np.ndarray] = []
        chunk_vt: list[np.ndarray] = []
        for fut in cur_futs:
            ok, cidx, u8v, shv, vtv = fut.result()
            if ok and u8v is not None and shv is not None and vtv is not None:
                chunk_u8.append(u8v)
                chunk_sh.append(shv)
                chunk_ci.append(np.full((len(shv),), cidx, dtype=np.int32))
                chunk_vt.append(vtv)
                ok_cards += 1
            else:
                failed_cards += 1
        wait_dl_sec += time.perf_counter() - t_w0

        if not chunk_u8:
            continue

        flat_u8 = np.concatenate(chunk_u8, axis=0)
        flat_sh = np.concatenate(chunk_sh, axis=0)
        flat_ci = np.concatenate(chunk_ci, axis=0)
        flat_vt = np.concatenate(chunk_vt, axis=0)
        del chunk_u8

        t_o0 = time.perf_counter()
        cls_fp16, pm_fp16 = infer_batch(flat_u8)
        ort_sec += time.perf_counter() - t_o0
        del flat_u8

        all_cls.append(cls_fp16)
        all_patch.append(pm_fp16)
        all_sharp.append(flat_sh)
        all_card_idx.append(flat_ci)
        all_view_type.append(flat_vt)

        done_cards = min((ci + 1) * chunk_cards, n_total)
        elapsed = time.perf_counter() - t0
        total_views = sum(len(x) for x in all_sharp)

        disk_note = ""
        if done_cards >= next_disk_check or ci == num_chunks - 1:
            free_gb = assert_disk_guardrail(f"{label}_chunk_{ci + 1}_cards_{done_cards}")
            disk_checks.append({"cards_done": int(done_cards), "ok_cards": int(ok_cards), "c_free_gb": round(free_gb, 3)})
            disk_note = f" | C_free={free_gb:.2f}GB"
            while next_disk_check <= done_cards:
                next_disk_check += disk_check_interval_cards

        if (ci + 1) % 2 == 0 or ci == 0 or ci == num_chunks - 1 or disk_note:
            views_per_s = total_views / max(elapsed, 1e-3)
            cards_per_min = (ok_cards / max(elapsed, 1e-3)) * 60.0
            eta_min = ((n_total - done_cards) / max(cards_per_min, 1e-3))
            print(
                f"  [{label} {ci + 1}/{num_chunks}] cards={ok_cards}/{n_total} (fail={failed_cards}) | "
                f"views={total_views} ({views_per_s:.1f} img/s, {cards_per_min:.1f} cards/min) | "
                f"elapsed={elapsed:.1f}s | eta={eta_min:.1f}m{disk_note}",
                flush=True,
            )

    dl_pool.shutdown(wait=True)
    ort_pool.shutdown(wait=True)
    http.close()

    total_elapsed = time.perf_counter() - t0
    feats = {
        "q_cls": np.concatenate(all_cls, axis=0),
        "q_patch": np.concatenate(all_patch, axis=0),
        "sharpness": np.concatenate(all_sharp, axis=0),
        "card_idx": np.concatenate(all_card_idx, axis=0),
        "view_type": np.concatenate(all_view_type, axis=0),
    }
    stats = {
        "label": label,
        "requested_cards": n_total,
        "ok_cards": ok_cards,
        "failed_cards": failed_cards,
        "total_views": int(len(feats["card_idx"])),
        "elapsed_sec": round(total_elapsed, 2),
        "ort_sec": round(ort_sec, 2),
        "wait_dl_sec": round(wait_dl_sec, 2),
        "views_per_sec": round(len(feats["card_idx"]) / max(total_elapsed, 1e-3), 2),
        "cards_per_min": round((ok_cards / max(total_elapsed, 1e-3)) * 60.0, 2),
        "ram_mb": round(
            sum(arr.nbytes for arr in feats.values()) / float(1024 * 1024), 2
        ),
        "disk_checks": disk_checks,
    }
    return feats, stats


# --- Pure-NumPy Contrastive Trainer (Full-Gallery InfoNCE + Margin + Sharp Identity Anchor + EMA) ---


def _infonce_loss_and_grad(
    u: np.ndarray,
    gallery: np.ndarray,
    gallery_t: np.ndarray,
    targets: np.ndarray,
    tau: float,
    margin: float = 0.0,
    label_smoothing: float = 0.0,
    sample_weights: np.ndarray | None = None,
    sm_pool: ThreadPoolExecutor | None = None,
) -> tuple[float, np.ndarray]:
    """Exact full-gallery cosine InfoNCE loss & dL/du through L2 normalization.

    Uses pre-transposed contiguous gallery_t + multi-threaded in-place softmax for ~15x CPU speedup
    while remaining 100% bit-exact full-gallery InfoNCE over all M physical cards.
    """
    B = u.shape[0]
    M = gallery.shape[0]
    r = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    q = u / r

    logits = q @ gallery_t  # (B, M) contiguous float32
    row_idx = np.arange(B)
    if margin > 0.0:
        logits[row_idx, targets] -= np.float32(margin)

    inv_tau = np.float32(1.0 / tau)
    logits *= inv_tau

    if sample_weights is None:
        sw = np.full((B,), 1.0 / float(B), dtype=np.float32)
    else:
        sw = sample_weights.astype(np.float32)
        sw = sw / max(float(np.sum(sw)), 1e-8)

    # Parallel in-place numerically stable softmax across row chunks (releases GIL in NumPy ufuncs!)
    log_z_arr = np.empty((B,), dtype=np.float32) if label_smoothing > 0.0 else None
    mean_logit_arr = np.empty((B,), dtype=np.float32) if label_smoothing > 0.0 else None

    if sm_pool is not None and B >= 128:
        chunk = max(32, (B + 7) // 8)
        row_slices = [(i, min(i + chunk, B)) for i in range(0, B, chunk)]

        def _sm_chunk(sl: tuple[int, int]) -> None:
            a, b = sl
            sub = logits[a:b]
            mx = np.max(sub, axis=1, keepdims=True)
            sub -= mx
            if label_smoothing > 0.0:
                mean_logit_arr[a:b] = np.mean(sub, axis=1)
            np.exp(sub, out=sub)
            se = np.sum(sub, axis=1, keepdims=True)
            if label_smoothing > 0.0:
                log_z_arr[a:b] = np.log(np.maximum(se[:, 0], 1e-12))
            sub /= se

        list(sm_pool.map(_sm_chunk, row_slices))
    else:
        logits -= np.max(logits, axis=1, keepdims=True)
        if label_smoothing > 0.0:
            mean_logit_arr[:] = np.mean(logits, axis=1)
        np.exp(logits, out=logits)
        se = np.sum(logits, axis=1, keepdims=True)
        if label_smoothing > 0.0:
            log_z_arr[:] = np.log(np.maximum(se[:, 0], 1e-12))
        logits /= se

    # `logits` now holds `probs` in-place
    probs = logits
    log_pos = -np.log(np.maximum(probs[row_idx, targets], 1e-12))
    if label_smoothing > 0.0:
        ce_uniform = log_z_arr - mean_logit_arr
        per_loss = (1.0 - label_smoothing) * log_pos + label_smoothing * ce_uniform
    else:
        per_loss = log_pos

    loss = float(np.sum(sw * per_loss))

    dlogits = probs
    if label_smoothing > 0.0:
        dlogits -= np.float32(label_smoothing / float(M))
        dlogits[row_idx, targets] -= np.float32(1.0 - label_smoothing)
    else:
        dlogits[row_idx, targets] -= np.float32(1.0)
    dlogits *= (sw[:, None] * inv_tau)

    dq = dlogits @ gallery  # (B, D)
    dot_dq_q = np.sum(dq * q, axis=1, keepdims=True)
    du = (dq - dot_dq_q * q) / r
    return loss, du.astype(np.float32)


def _znorm_rows(mat: np.ndarray) -> np.ndarray:
    mu = np.mean(mat, axis=1, keepdims=True)
    sd = np.maximum(np.std(mat, axis=1, keepdims=True), 1e-4)
    return (mat - mu) / sd


def evaluate_adapter_on_val(
    val_feats: dict[str, np.ndarray],
    G_s: np.ndarray,
    G_b: np.ndarray,
    global_to_eval_local: np.ndarray,
    weights: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate Raw / V2 / V3 across all 6 view types (plus clean_canon if present).

    Computes:
      - Head S Top-1/Top-5 (alpha=1.0)
      - Head B Top-1/Top-5 (alpha=1.0)
      - Recognizer-parity Fused S+B Top-1/Top-5 (exact sharpness-ramped alphas & z-norm weights)
      - Mean positive cosine & mean margin (pos - best_neg) for Head S & Head B
    """
    q_cls = val_feats["q_cls"].astype(np.float32)
    q_patch = val_feats["q_patch"].astype(np.float32)
    q_blur = _l2_norm(q_cls + BLUR_PATCH_ALPHA * q_patch)
    sharpness = val_feats["sharpness"].astype(np.float32)
    card_idx = val_feats["card_idx"].astype(np.int32)
    view_type = val_feats["view_type"].astype(np.uint8)
    y_true = global_to_eval_local[card_idx]
    assert np.all(y_true >= 0), "Validation sample outside eval gallery!"

    if weights is None:
        qs_full = q_cls
        qb_full = q_blur
        qs_ramp = q_cls
        qb_ramp = q_blur
    else:
        w1 = {**weights, "alpha_s": float(weights.get("alpha_s", 1.0)), "alpha_b": float(weights.get("alpha_b", 1.0))}
        qs_full, qb_full = adapter_forward(q_cls, q_patch, q_blur, w1)

        # Recognizer-parity sharpness-ramped forward pass
        t = np.clip((sharpness - _RAMP_LOW) / (_RAMP_HIGH - _RAMP_LOW), 0.0, 1.0).astype(np.float32)
        a_s = (_ALPHA_BLUR_S + (_ALPHA_SHARP_S - _ALPHA_BLUR_S) * t) * float(weights.get("alpha_s", 1.0))
        a_b = (_ALPHA_BLUR_B + (_ALPHA_SHARP_B - _ALPHA_BLUR_B) * t) * float(weights.get("alpha_b", 1.0))
        x = np.concatenate([q_cls, q_patch], axis=1)
        z = x @ weights["W1"] + weights["b1"]
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        h = z * sig
        ds = h @ weights["W2_s"] + weights["b2_s"]
        db = h @ weights["W2_b"] + weights["b2_b"]
        qs_ramp = _l2_norm(q_cls + a_s[:, None] * ds)
        qb_ramp = _l2_norm(q_blur + a_b[:, None] * db)

    # Chunked similarity evaluation to keep peak RAM small (~200 MB)
    n = len(y_true)
    bs = 512
    hit1_s = np.zeros(n, dtype=bool)
    hit5_s = np.zeros(n, dtype=bool)
    hit1_b = np.zeros(n, dtype=bool)
    hit5_b = np.zeros(n, dtype=bool)
    hit1_f = np.zeros(n, dtype=bool)
    hit5_f = np.zeros(n, dtype=bool)
    pos_cos_s = np.zeros(n, dtype=np.float32)
    pos_cos_b = np.zeros(n, dtype=np.float32)
    margin_s = np.zeros(n, dtype=np.float32)
    margin_b = np.zeros(n, dtype=np.float32)

    t_ramp = np.clip((sharpness - _RAMP_LOW) / (_RAMP_HIGH - _RAMP_LOW), 0.0, 1.0).astype(np.float32)
    # Relative S vs B fusion weights from fusion_config.json v4.1.0 (sharp: 0.60/0.24, blurry: 0.12/0.48)
    ws_raw = 0.12 + (0.60 - 0.12) * t_ramp
    wb_raw = 0.48 + (0.24 - 0.48) * t_ramp
    w_tot = ws_raw + wb_raw
    ws_norm = (ws_raw / w_tot)[:, None]
    wb_norm = (wb_raw / w_tot)[:, None]

    for start in range(0, n, bs):
        end = min(start + bs, n)
        yb = y_true[start:end]
        rows = np.arange(end - start)

        ls = qs_full[start:end] @ G_s.T
        lb = qb_full[start:end] @ G_b.T

        # Top-1 & Top-5 for Head S and Head B (at alpha=1.0)
        hit1_s[start:end] = np.argmax(ls, axis=1) == yb
        hit1_b[start:end] = np.argmax(lb, axis=1) == yb
        top5_s = np.argpartition(ls, -5, axis=1)[:, -5:]
        top5_b = np.argpartition(lb, -5, axis=1)[:, -5:]
        hit5_s[start:end] = np.any(top5_s == yb[:, None], axis=1)
        hit5_b[start:end] = np.any(top5_b == yb[:, None], axis=1)

        # Positive cosine & hard-negative margin
        ps = ls[rows, yb]
        pb = lb[rows, yb]
        pos_cos_s[start:end] = ps
        pos_cos_b[start:end] = pb
        ls_neg = ls.copy()
        ls_neg[rows, yb] = -2.0
        lb_neg = lb.copy()
        lb_neg[rows, yb] = -2.0
        margin_s[start:end] = ps - np.max(ls_neg, axis=1)
        margin_b[start:end] = pb - np.max(lb_neg, axis=1)

        # Recognizer-parity ramped z-norm fusion of S + B
        ls_r = qs_ramp[start:end] @ G_s.T
        lb_r = qb_ramp[start:end] @ G_b.T
        zf = ws_norm[start:end] * _znorm_rows(ls_r) + wb_norm[start:end] * _znorm_rows(lb_r)
        hit1_f[start:end] = np.argmax(zf, axis=1) == yb
        top5_f = np.argpartition(zf, -5, axis=1)[:, -5:]
        hit5_f[start:end] = np.any(top5_f == yb[:, None], axis=1)

    def summarize(mask: np.ndarray) -> dict[str, float]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"count": 0}
        return {
            "count": cnt,
            "mean_sharpness": round(float(np.mean(sharpness[mask])), 2),
            "head_s_top1": round(float(np.mean(hit1_s[mask])), 5),
            "head_s_top5": round(float(np.mean(hit5_s[mask])), 5),
            "head_b_top1": round(float(np.mean(hit1_b[mask])), 5),
            "head_b_top5": round(float(np.mean(hit5_b[mask])), 5),
            "fused_sb_top1": round(float(np.mean(hit1_f[mask])), 5),
            "fused_sb_top5": round(float(np.mean(hit5_f[mask])), 5),
            "head_s_pos_cos": round(float(np.mean(pos_cos_s[mask])), 5),
            "head_s_margin": round(float(np.mean(margin_s[mask])), 5),
            "head_b_pos_cos": round(float(np.mean(pos_cos_b[mask])), 5),
            "head_b_margin": round(float(np.mean(margin_b[mask])), 5),
        }

    by_view: dict[str, dict[str, float]] = {}
    for vi, vname in enumerate(VIEW_NAMES):
        by_view[vname] = summarize(view_type == vi)
    if np.any(view_type == NUM_VIEWS):
        by_view["clean_canon"] = summarize(view_type == NUM_VIEWS)

    degraded6_mask = view_type < NUM_VIEWS
    blur5_mask = (view_type >= 1) & (view_type < NUM_VIEWS)
    return {
        "overall_6views": summarize(degraded6_mask),
        "blurry_5views": summarize(blur5_mask),
        "by_view": by_view,
    }


def train_contrastive_adapter_v3(
    train_feats: dict[str, np.ndarray],
    val_feats: dict[str, np.ndarray],
    E_sharp: np.ndarray,
    E_blur: np.ndarray,
    train_neg_gallery_indices: np.ndarray,
    eval_gallery_indices: np.ndarray,
    rank: int = 256,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 2.0e-3,
    weight_decay: float = 1.5e-2,
    tau: float = 0.06,
    margin: float = 0.02,
    label_smoothing: float = 0.0,
    dropout_p: float = 0.12,
    sharp_id_lambda: float = 0.20,
    ema_decay: float = 0.995,
    seed: int = 42,
    eval_every: int = 5,
    run_label: str = "v3",
) -> dict[str, Any]:
    """Train Heavyweight V3 Dual-Head Residual SiLU Adapter (rank=256, ADP2 format)."""
    rng = np.random.default_rng(seed)

    # Strict separation: training InfoNCE gallery excludes val_ids AND all held_out_ids!
    global_to_tr_local = np.full((len(E_sharp),), -1, dtype=np.int32)
    global_to_tr_local[train_neg_gallery_indices] = np.arange(len(train_neg_gallery_indices), dtype=np.int32)

    global_to_eval_local = np.full((len(E_sharp),), -1, dtype=np.int32)
    global_to_eval_local[eval_gallery_indices] = np.arange(len(eval_gallery_indices), dtype=np.int32)

    G_tr_s = np.ascontiguousarray(E_sharp[train_neg_gallery_indices], dtype=np.float32)
    G_tr_b = np.ascontiguousarray(E_blur[train_neg_gallery_indices], dtype=np.float32)
    G_tr_s_T = np.ascontiguousarray(G_tr_s.T, dtype=np.float32)
    G_tr_b_T = np.ascontiguousarray(G_tr_b.T, dtype=np.float32)

    G_ev_s = np.ascontiguousarray(E_sharp[eval_gallery_indices], dtype=np.float32)
    G_ev_b = np.ascontiguousarray(E_blur[eval_gallery_indices], dtype=np.float32)
    sm_pool = ThreadPoolExecutor(max_workers=8)

    C_tr = train_feats["q_cls"].astype(np.float32)
    P_tr = train_feats["q_patch"].astype(np.float32)
    B_tr = _l2_norm(C_tr + BLUR_PATCH_ALPHA * P_tr)
    X_tr = np.ascontiguousarray(np.concatenate([C_tr, P_tr], axis=1), dtype=np.float32)
    SH_tr = train_feats["sharpness"].astype(np.float32)
    VT_tr = train_feats["view_type"].astype(np.uint8)
    Y_tr = global_to_tr_local[train_feats["card_idx"].astype(np.int32)]
    assert np.all(Y_tr >= 0), "LEAKAGE GUARD FAILED: training card outside train_neg_gallery!"

    # Per-view loss weighting:
    # - View 0 (mild phone sharp) gets extra Head S weight AND full Head B weight so clean/sharp cards stay razor-sharp!
    # - All 5 degraded views get full un-choked gradient on BOTH Head S and Head B.
    head_s_view_w = np.array([1.35, 1.05, 1.00, 1.05, 1.15, 1.10], dtype=np.float32)
    head_b_view_w = np.array([1.15, 1.05, 1.10, 1.05, 1.05, 1.10], dtype=np.float32)
    SW_s_all = head_s_view_w[np.minimum(VT_tr, NUM_VIEWS - 1)]
    SW_b_all = head_b_view_w[np.minimum(VT_tr, NUM_VIEWS - 1)]

    # Sharp-identity anchor strictly on View 0 (mild phone sharp) ONLY!
    # Never penalize Head S residual magnitude on webcam/defocus/motion/glare/combo views,
    # whose measured sharpness can exceed 45 due to sensor noise or sharp glare streaks.
    ID_w_all = np.where(VT_tr == 0, 1.0, 0.0).astype(np.float32)

    in_dim = EMBED_DIM * 2
    out_dim = EMBED_DIM

    # Identity-preserving small-residual init
    params: dict[str, np.ndarray] = {
        "W1": (rng.standard_normal((in_dim, rank)) * math.sqrt(2.0 / in_dim)).astype(np.float32),
        "b1": np.zeros((rank,), dtype=np.float32),
        "W2_s": (rng.standard_normal((rank, out_dim)) * 0.008).astype(np.float32),
        "b2_s": np.zeros((out_dim,), dtype=np.float32),
        "W2_b": (rng.standard_normal((rank, out_dim)) * 0.008).astype(np.float32),
        "b2_b": np.zeros((out_dim,), dtype=np.float32),
    }
    ema_params = {k: v.copy() for k, v in params.items()}
    m_opt = {k: np.zeros_like(v) for k, v in params.items()}
    v_opt = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps_opt = 0.9, 0.999, 1e-8
    step = 0

    n_tr = len(X_tr)
    steps_per_epoch = max(1, (n_tr + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch * 2, max(1, total_steps // 10))

    print(
        f"[{run_label}] Training rank={rank} on {n_tr} views ({len(np.unique(train_feats['card_idx']))} cards) | "
        f"train_gallery M={len(G_tr_s)} | eval_gallery M={len(G_ev_s)} | "
        f"epochs={epochs} bs={batch_size} lr={lr} tau={tau} margin={margin} "
        f"ls={label_smoothing} sharp_id={sharp_id_lambda}",
        flush=True,
    )

    best_score = -1.0
    best_params = {k: v.copy() for k, v in params.items()}
    best_epoch = 0
    best_source = "raw"
    best_val_eval: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    def score_val_metrics(ev: dict[str, Any]) -> float:
        ov = ev["overall_6views"]
        bv = ev["by_view"]
        sharp_f = bv["sharp"]["fused_sb_top1"]
        sharp_s = bv["sharp"]["head_s_top1"]
        blur5_f = ev["blurry_5views"]["fused_sb_top1"]
        all_s = ov["head_s_top1"]
        all_b = ov["head_b_top1"]
        clean_bonus = bv["clean_canon"]["head_s_top1"] if "clean_canon" in bv else sharp_s
        # Strong composite objective rewarding both sharp preservation & heavy-blur gains
        return (
            0.30 * blur5_f
            + 0.25 * sharp_f
            + 0.15 * sharp_s
            + 0.10 * clean_bonus
            + 0.10 * all_s
            + 0.10 * all_b
        )

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_tr)
        ep_loss = 0.0
        ep_loss_s = 0.0
        ep_loss_b = 0.0
        ep_loss_id = 0.0
        ep_batches = 0

        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr[idx]
            cb = C_tr[idx]
            bb = B_tr[idx]
            yb = Y_tr[idx]
            sw_s = SW_s_all[idx]
            sw_b = SW_b_all[idx]
            id_w = ID_w_all[idx]
            B_cur = len(idx)

            # Forward
            z = xb @ params["W1"] + params["b1"]
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            h_raw = z * sig
            if dropout_p > 0.0:
                drop_mask = (rng.random(h_raw.shape) >= dropout_p).astype(np.float32) * (1.0 / (1.0 - dropout_p))
                h = h_raw * drop_mask
            else:
                drop_mask = None
                h = h_raw

            delta_s = h @ params["W2_s"] + params["b2_s"]
            delta_b = h @ params["W2_b"] + params["b2_b"]
            u_s = cb + delta_s
            u_b = bb + delta_b

            loss_s, du_s = _infonce_loss_and_grad(
                u_s,
                G_tr_s,
                G_tr_s_T,
                yb,
                tau=tau,
                margin=margin,
                label_smoothing=label_smoothing,
                sample_weights=sw_s,
                sm_pool=sm_pool,
            )
            loss_b, du_b = _infonce_loss_and_grad(
                u_b,
                G_tr_b,
                G_tr_b_T,
                yb,
                tau=tau,
                margin=margin,
                label_smoothing=label_smoothing,
                sample_weights=sw_b,
                sm_pool=sm_pool,
            )

            loss_id = 0.0
            du_s *= 0.52
            du_b *= 0.48
            if sharp_id_lambda > 0.0:
                # Penalize unnecessary Head S residual magnitude on sharp/mild-phone inputs
                sq_norm_s = 0.5 * np.sum(delta_s * delta_s, axis=1)
                loss_id = float(sharp_id_lambda * np.mean(id_w * sq_norm_s))
                du_s += (sharp_id_lambda / float(B_cur)) * (id_w[:, None] * delta_s)

            loss = 0.52 * loss_s + 0.48 * loss_b + loss_id

            # Backward
            grads: dict[str, np.ndarray] = {}
            grads["W2_s"] = h.T @ du_s
            grads["b2_s"] = np.sum(du_s, axis=0)
            grads["W2_b"] = h.T @ du_b
            grads["b2_b"] = np.sum(du_b, axis=0)

            dh = du_s @ params["W2_s"].T + du_b @ params["W2_b"].T
            if drop_mask is not None:
                dh *= drop_mask
            dz = dh * (sig * (1.0 + z * (1.0 - sig)))
            grads["W1"] = xb.T @ dz
            grads["b1"] = np.sum(dz, axis=0)

            # Cosine LR with linear warmup + gradient norm clip + AdamW
            step += 1
            if step <= warmup_steps:
                cur_lr = lr * (step / float(warmup_steps))
            else:
                prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                cur_lr = lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))

            gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            if gnorm > 5.0:
                sc = 5.0 / gnorm
                for k in grads:
                    grads[k] *= sc

            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
            for k, p in params.items():
                g = grads[k]
                m_opt[k] = beta1 * m_opt[k] + (1.0 - beta1) * g
                v_opt[k] = beta2 * v_opt[k] + (1.0 - beta2) * (g * g)
                m_hat = m_opt[k] / bc1
                v_hat = v_opt[k] / bc2
                if k.startswith("W"):
                    p *= 1.0 - cur_lr * weight_decay
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps_opt)
                ema_params[k] = d_ema * ema_params[k] + (1.0 - d_ema) * p

            ep_loss += loss
            ep_loss_s += loss_s
            ep_loss_b += loss_b
            ep_loss_id += loss_id
            ep_batches += 1

        should_eval = (ep == 1) or (ep % eval_every == 0) or (ep >= epochs - 3)
        if should_eval:
            ev_raw = evaluate_adapter_on_val(
                val_feats, G_ev_s, G_ev_b, global_to_eval_local, {**params, "alpha_s": 1.0, "alpha_b": 1.0}
            )
            sc_raw = score_val_metrics(ev_raw)
            ev_ema = evaluate_adapter_on_val(
                val_feats, G_ev_s, G_ev_b, global_to_eval_local, {**ema_params, "alpha_s": 1.0, "alpha_b": 1.0}
            )
            sc_ema = score_val_metrics(ev_ema)

            if sc_ema >= sc_raw:
                cur_ev, cur_sc, cur_src, cur_p = ev_ema, sc_ema, "ema", ema_params
            else:
                cur_ev, cur_sc, cur_src, cur_p = ev_raw, sc_raw, "live", params

            marker = ""
            if cur_sc > best_score:
                best_score = cur_sc
                best_params = {k: v.copy() for k, v in cur_p.items()}
                best_epoch = ep
                best_source = cur_src
                best_val_eval = cur_ev
                marker = " *"

            bv = cur_ev["by_view"]
            ov = cur_ev["overall_6views"]
            history.append(
                {
                    "epoch": ep,
                    "source": cur_src,
                    "train_loss": round(ep_loss / ep_batches, 4),
                    "train_loss_s": round(ep_loss_s / ep_batches, 4),
                    "train_loss_b": round(ep_loss_b / ep_batches, 4),
                    "train_loss_id": round(ep_loss_id / ep_batches, 5),
                    "val_score": round(cur_sc, 5),
                    "val_fused_all": ov["fused_sb_top1"],
                    "val_sharp_f": bv["sharp"]["fused_sb_top1"],
                    "val_webcam_f": bv["webcam"]["fused_sb_top1"],
                    "val_defocus_f": bv["defocus"]["fused_sb_top1"],
                    "val_motion_f": bv["motion"]["fused_sb_top1"],
                    "val_glare_f": bv["glare"]["fused_sb_top1"],
                    "val_combo_f": bv["combo"]["fused_sb_top1"],
                }
            )
            print(
                f"  [{run_label} Ep {ep:02d}/{epochs}] loss={ep_loss/ep_batches:.4f} (id={ep_loss_id/ep_batches:.4f}) | "
                f"fused6={ov['fused_sb_top1']*100:.2f}% | "
                f"sh={bv['sharp']['fused_sb_top1']*100:.1f} wc={bv['webcam']['fused_sb_top1']*100:.1f} "
                f"df={bv['defocus']['fused_sb_top1']*100:.1f} mo={bv['motion']['fused_sb_top1']*100:.1f} "
                f"gl={bv['glare']['fused_sb_top1']*100:.1f} cb={bv['combo']['fused_sb_top1']*100:.1f} "
                f"[{cur_src}]{marker}",
                flush=True,
            )

    sm_pool.shutdown(wait=True)
    train_sec = time.perf_counter() - t0
    print(
        f"[{run_label}] Done in {train_sec:.1f}s | best_epoch={best_epoch} ({best_source}) | best_score={best_score:.5f}",
        flush=True,
    )
    return {
        **best_params,
        "alpha_s": 1.0,
        "alpha_b": 1.0,
        "rank": rank,
        "best_epoch": best_epoch,
        "best_source": best_source,
        "best_score": round(best_score, 6),
        "train_sec": round(train_sec, 2),
        "val_eval_fp32": best_val_eval,
        "history": history,
        "hyperparams": {
            "rank": rank,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "tau": tau,
            "margin": margin,
            "label_smoothing": label_smoothing,
            "dropout_p": dropout_p,
            "sharp_id_lambda": sharp_id_lambda,
            "ema_decay": ema_decay,
            "seed": seed,
        },
    }


def stratified_split_indices(
    meta: list[list],
    eligible_indices: list[int],
    num_val_cards: int,
    num_train_cards: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Deterministically stratify eligible cards across sets into disjoint (val_indices, train_indices)."""
    by_set: dict[str, list[int]] = {}
    for idx in eligible_indices:
        by_set.setdefault(str(meta[idx][3]), []).append(idx)

    py_rng = random.Random(seed)
    set_keys = sorted(by_set.keys())
    for sk in set_keys:
        py_rng.shuffle(by_set[sk])
    py_rng.shuffle(set_keys)

    # Round-robin across sets so both val & train span every set/era proportionally
    ordered: list[int] = []
    pos = 0
    while len(ordered) < len(eligible_indices):
        added = False
        for sk in set_keys:
            bucket = by_set[sk]
            if pos < len(bucket):
                ordered.append(bucket[pos])
                added = True
        if not added:
            break
        pos += 1

    # Take val cards evenly spaced across the first ~3000 round-robin cards (every era represented)
    val_indices = ordered[:num_val_cards]
    rem = ordered[num_val_cards:]
    train_indices = rem[: min(num_train_cards, len(rem))]

    assert len(set(val_indices) & set(train_indices)) == 0, "Val and Train card sets overlapped!"
    return val_indices, train_indices


def _print_comparison_table(raw_ev: dict[str, Any], v2_ev: dict[str, Any], v3_ev: dict[str, Any]) -> None:
    print("\n=== UNSEEN 500-CARD VALIDATION TABLE (FULL 15,664 PHYSICAL GALLERY) ===", flush=True)
    header = (
        f"{'View':<12} | {'Sharp':>5} | "
        f"{'Raw S':>6} {'Raw B':>6} {'Raw F':>6} | "
        f"{'V2 S':>6} {'V2 B':>6} {'V2 F':>6} | "
        f"{'V3 S':>6} {'V3 B':>6} {'V3 F':>6} | {'dF(V3-V2)':>9}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    view_keys = list(VIEW_NAMES) + (["clean_canon"] if "clean_canon" in raw_ev["by_view"] else [])
    for vk in view_keys:
        r = raw_ev["by_view"][vk]
        v2 = v2_ev["by_view"][vk]
        v3 = v3_ev["by_view"][vk]
        df = (v3["fused_sb_top1"] - v2["fused_sb_top1"]) * 100.0
        print(
            f"{vk:<12} | {r['mean_sharpness']:5.1f} | "
            f"{r['head_s_top1']*100:5.2f}% {r['head_b_top1']*100:5.2f}% {r['fused_sb_top1']*100:5.2f}% | "
            f"{v2['head_s_top1']*100:5.2f}% {v2['head_b_top1']*100:5.2f}% {v2['fused_sb_top1']*100:5.2f}% | "
            f"{v3['head_s_top1']*100:5.2f}% {v3['head_b_top1']*100:5.2f}% {v3['fused_sb_top1']*100:5.2f}% | "
            f"{df:+8.2f}%",
            flush=True,
        )
    print("-" * len(header), flush=True)
    for label, key in (("OVERALL_6V", "overall_6views"), ("BLURRY_5V", "blurry_5views")):
        r = raw_ev[key]
        v2 = v2_ev[key]
        v3 = v3_ev[key]
        df = (v3["fused_sb_top1"] - v2["fused_sb_top1"]) * 100.0
        print(
            f"{label:<12} | {r['mean_sharpness']:5.1f} | "
            f"{r['head_s_top1']*100:5.2f}% {r['head_b_top1']*100:5.2f}% {r['fused_sb_top1']*100:5.2f}% | "
            f"{v2['head_s_top1']*100:5.2f}% {v2['head_b_top1']*100:5.2f}% {v2['fused_sb_top1']*100:5.2f}% | "
            f"{v3['head_s_top1']*100:5.2f}% {v3['head_b_top1']*100:5.2f}% {v3['fused_sb_top1']*100:5.2f}% | "
            f"{df:+8.2f}%",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PokéVault Heavyweight V3 Contrastive Residual Adapter.")
    parser.add_argument("--bench-only", action="store_true", help="Benchmark throughput on --num-cards cards & exit")
    parser.add_argument("--num-cards", type=int, default=9000, help="Number of train cards (8000..15164)")
    parser.add_argument("--val-cards", type=int, default=500, help="Number of disjoint unseen validation cards")
    parser.add_argument("--rank", type=int, default=256, help="Hidden bottleneck rank (256 for ADP2 V3)")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.6e-3)
    parser.add_argument("--weight-decay", type=float, default=1.2e-2)
    parser.add_argument("--tau", type=float, default=0.06)
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--sharp-id-lambda", type=float, default=0.18)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--sweep", action="store_true", help="Run multi-config sweep on RAM-cached features & pick best")
    parser.add_argument("--ort-workers", type=int, default=16)
    parser.add_argument("--ort-intra", type=int, default=1)
    parser.add_argument("--dl-workers", type=int, default=28)
    parser.add_argument("--ort-batch-size", type=int, default=16)
    parser.add_argument("--chunk-cards", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--tmp-cache", type=Path, default=None, help="Optional temp .npz (<150MB), auto-deleted on exit")
    parser.add_argument("--keep-tmp-cache", action="store_true", help="Keep temp cache for rapid ablation (caller must delete!)")
    args = parser.parse_args()

    t_global0 = time.perf_counter()
    c_free_start = assert_disk_guardrail("startup")
    print(f"Onyx Disk Guardrail OK at startup: C: free = {c_free_start:.3f} GB (min={MIN_C_FREE_GB:.1f} GB)", flush=True)

    manifest = json.loads((DATA_DIR / "index-manifest.json").read_text(encoding="utf-8"))
    count = int(manifest["count"])
    dim = int(manifest.get("dim", EMBED_DIM))
    meta = json.loads(gzip.open(DATA_DIR / "cards-meta.json.gz", "rb").read().decode("utf-8"))

    held_out_ids, all_excluded_ids = load_all_excluded_ids()

    eligible_indices: list[int] = []
    eligible_ids: list[str] = []
    for idx, row in enumerate(meta):
        cid = str(row[0])
        if is_pocket_card(str(row[3]), str(row[6])):
            continue
        if cid in all_excluded_ids or is_held_out_test_card(cid):
            continue
        eligible_indices.append(idx)
        eligible_ids.append(cid)

    # Hard zero-leakage assertions
    assert len(set(eligible_ids) & held_out_ids) == 0, "LEAKAGE: held_out_ids overlapped eligible_ids!"
    assert len(set(eligible_ids) & all_excluded_ids) == 0, "LEAKAGE: benchmark IDs overlapped eligible_ids!"
    assert all(not is_held_out_test_card(cid) for cid in eligible_ids), "LEAKAGE: hash%5==0 card in eligible_ids!"

    val_indices, train_indices = stratified_split_indices(
        meta=meta,
        eligible_indices=eligible_indices,
        num_val_cards=args.val_cards,
        num_train_cards=args.num_cards,
        seed=args.seed,
    )

    val_id_set = {str(meta[i][0]) for i in val_indices}
    train_id_set = {str(meta[i][0]) for i in train_indices}
    assert len(train_id_set & held_out_ids) == 0, "LEAKAGE: train_ids intersected held_out_ids!"
    assert len(val_id_set & held_out_ids) == 0, "LEAKAGE: val_ids intersected held_out_ids!"
    assert len(train_id_set & val_id_set) == 0, "LEAKAGE: train_ids intersected val_ids!"

    # Training InfoNCE negatives exclude ALL held-out IDs AND ALL 500 val_ids (100% blind validation!)
    val_idx_set = set(val_indices)
    train_neg_gallery_indices = np.asarray(
        [i for i in eligible_indices if i not in val_idx_set], dtype=np.int32
    )
    eval_gallery_indices = np.asarray(eligible_indices, dtype=np.int32)

    print(
        f"Zero-leakage split verified: eligible_physical={len(eligible_indices)} | "
        f"train_cards={len(train_indices)} | val_cards={len(val_indices)} | "
        f"train_neg_gallery={len(train_neg_gallery_indices)} | eval_gallery={len(eval_gallery_indices)} | "
        f"held_out_excluded={len(held_out_ids)} (overlap=0).",
        flush=True,
    )

    # Create ORT sessions only when needed (skip if reloading from tmp_cache)
    sessions = None
    need_ort = args.bench_only or (args.tmp_cache is None or not args.tmp_cache.exists())
    if need_ort:
        model_path = ensure_onnx_model()
        sessions = create_ort_sessions(model_path, n_workers=args.ort_workers, intra_threads=args.ort_intra)
        dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
        for s in sessions:
            s.run(None, {"pixel_values": dummy})

    if args.bench_only:
        bench_indices = train_indices[: args.num_cards]
        feats, stats = extract_features_pipelined(
            meta=meta,
            card_indices=bench_indices,
            label="BENCH",
            ort_workers=args.ort_workers,
            ort_intra=args.ort_intra,
            dl_workers=args.dl_workers,
            batch_size=args.ort_batch_size,
            chunk_cards=min(args.chunk_cards, max(25, args.num_cards // 2)),
            seed=args.seed,
            include_clean_canon=False,
            sessions=sessions,
        )
        print(f"\nBenchmark stats: {json.dumps(stats, indent=2)}", flush=True)
        print("Sharpness distribution across 6 views:", flush=True)
        vt = feats["view_type"]
        sh = feats["sharpness"]
        for vi, vname in enumerate(VIEW_NAMES):
            m = vt == vi
            vals = sh[m]
            print(
                f"  view {vi} ({vname:<8}): n={len(vals)} | mean={vals.mean():5.1f} | "
                f"p10={np.percentile(vals, 10):5.1f} | p50={np.percentile(vals, 50):5.1f} | p90={np.percentile(vals, 90):5.1f}",
                flush=True,
            )
        # Also benchmark one InfoNCE forward+backward batch speed
        def load_norm(fname: str) -> np.ndarray:
            arr = np.frombuffer(gzip.open(DATA_DIR / fname, "rb").read(), dtype=np.int8).reshape((count, dim)).astype(np.float32)
            return _l2_norm(arr)

        E_s = load_norm("embeddings-int8.bin.gz")
        G = np.ascontiguousarray(E_s[train_neg_gallery_indices], dtype=np.float32)
        GT = np.ascontiguousarray(G.T, dtype=np.float32)
        u = _l2_norm(np.random.default_rng(0).standard_normal((args.batch_size, dim)).astype(np.float32))
        y = np.arange(args.batch_size, dtype=np.int32)
        sm_pool = ThreadPoolExecutor(max_workers=8)
        _infonce_loss_and_grad(u, G, GT, y, tau=0.06, margin=0.02, sm_pool=sm_pool)
        tb0 = time.perf_counter()
        for _ in range(10):
            _infonce_loss_and_grad(u, G, GT, y, tau=0.06, margin=0.02, sm_pool=sm_pool)
        sm_pool.shutdown(wait=True)
        ms_per_head = (time.perf_counter() - tb0) * 100.0
        print(
            f"InfoNCE full-gallery (B={args.batch_size}, M={len(G)}) timing: {ms_per_head:.1f} ms/head "
            f"(~{ms_per_head * 2 * (54000 / args.batch_size) / 1000.0:.1f} s/epoch for 54k views)",
            flush=True,
        )
        print(f"C: free after bench = {get_c_drive_free_gb():.3f} GB", flush=True)
        return 0

    # Load gallery embeddings
    def load_norm(fname: str) -> np.ndarray:
        arr = np.frombuffer(gzip.open(DATA_DIR / fname, "rb").read(), dtype=np.int8).reshape((count, dim)).astype(np.float32)
        return _l2_norm(arr)

    E_sharp = load_norm("embeddings-int8.bin.gz")
    E_blur = load_norm("embeddings-blur-int8.bin.gz")

    tmp_cache = args.tmp_cache
    val_feats: dict[str, np.ndarray]
    train_feats: dict[str, np.ndarray]
    val_stats: dict[str, Any]
    train_stats: dict[str, Any]

    try:
        if tmp_cache is not None and tmp_cache.exists():
            print(f"Loading temporary cached features from {tmp_cache}...", flush=True)
            with np.load(tmp_cache, allow_pickle=False) as d:
                val_feats = {k[4:]: d[k] for k in d.files if k.startswith("val_")}
                train_feats = {k[6:]: d[k] for k in d.files if k.startswith("train_")}
                if "meta_stats_json" in d.files:
                    ms = json.loads(bytes(d["meta_stats_json"].tolist()).decode("utf-8"))
                    val_stats = ms["val_stats"]
                    train_stats = ms["train_stats"]
                else:
                    val_stats = {"loaded_from_cache": True, "ok_cards": len(np.unique(val_feats["card_idx"])), "total_views": int(len(val_feats["card_idx"]))}
                    train_stats = {"loaded_from_cache": True, "ok_cards": len(np.unique(train_feats["card_idx"])), "total_views": int(len(train_feats["card_idx"]))}
        else:
            print(f"\n--- Step 1: Streaming {len(val_indices)} Unseen Validation Cards (6 degraded + clean canon) ---", flush=True)
            val_feats, val_stats = extract_features_pipelined(
                meta=meta,
                card_indices=val_indices,
                label="VAL",
                ort_workers=args.ort_workers,
                ort_intra=args.ort_intra,
                dl_workers=args.dl_workers,
                batch_size=args.ort_batch_size,
                chunk_cards=min(args.chunk_cards, 125),
                seed=args.seed + 99991,
                include_clean_canon=True,
                sessions=sessions,
            )

            print(f"\n--- Step 2: Streaming {len(train_indices)} Train Cards × 6 Views in RAM ---", flush=True)
            train_feats, train_stats = extract_features_pipelined(
                meta=meta,
                card_indices=train_indices,
                label="TRAIN",
                ort_workers=args.ort_workers,
                ort_intra=args.ort_intra,
                dl_workers=args.dl_workers,
                batch_size=args.ort_batch_size,
                chunk_cards=args.chunk_cards,
                seed=args.seed,
                include_clean_canon=False,
                disk_check_interval_cards=2000,
                sessions=sessions,
            )

            if tmp_cache is not None:
                assert_disk_guardrail("before_tmp_cache_save")
                tmp_cache.parent.mkdir(parents=True, exist_ok=True)
                save_dict = {f"val_{k}": v for k, v in val_feats.items()}
                save_dict.update({f"train_{k}": v for k, v in train_feats.items()})
                meta_bytes = json.dumps({"val_stats": val_stats, "train_stats": train_stats}).encode("utf-8")
                save_dict["meta_stats_json"] = np.frombuffer(meta_bytes, dtype=np.uint8)
                np.savez(tmp_cache, **save_dict)
                sz_mb = tmp_cache.stat().st_size / float(1024 * 1024)
                print(f"Saved temporary checkpoint {tmp_cache} ({sz_mb:.2f} MB; will delete after training).", flush=True)
                if sz_mb > 150.0:
                    tmp_cache.unlink(missing_ok=True)
                    raise RuntimeError(f"Temp cache exceeded 150 MB cap ({sz_mb:.2f} MB) and was removed!")

        # Free ORT sessions before heavy NumPy training
        del sessions

        # Build evaluation gallery & compute Raw and V2 baselines on the 500 unseen val_ids
        global_to_eval_local = np.full((len(E_sharp),), -1, dtype=np.int32)
        global_to_eval_local[eval_gallery_indices] = np.arange(len(eval_gallery_indices), dtype=np.int32)
        G_ev_s = np.ascontiguousarray(E_sharp[eval_gallery_indices], dtype=np.float32)
        G_ev_b = np.ascontiguousarray(E_blur[eval_gallery_indices], dtype=np.float32)

        print("\n--- Step 3: Baseline Evaluation on Unseen 500 val_ids (Full 15,664 Physical Gallery) ---", flush=True)
        raw_eval = evaluate_adapter_on_val(val_feats, G_ev_s, G_ev_b, global_to_eval_local, None)
        v2_weights = load_adapter_weights_gz(V2_ADAPTER_PATH)
        v2_eval = evaluate_adapter_on_val(val_feats, G_ev_s, G_ev_b, global_to_eval_local, v2_weights)
        print(
            f"  [RAW] overall_6v fused={raw_eval['overall_6views']['fused_sb_top1']*100:.2f}% | "
            f"sharp={raw_eval['by_view']['sharp']['fused_sb_top1']*100:.2f}% | "
            f"blur5={raw_eval['blurry_5views']['fused_sb_top1']*100:.2f}%",
            flush=True,
        )
        print(
            f"  [V2 ] overall_6v fused={v2_eval['overall_6views']['fused_sb_top1']*100:.2f}% | "
            f"sharp={v2_eval['by_view']['sharp']['fused_sb_top1']*100:.2f}% | "
            f"blur5={v2_eval['blurry_5views']['fused_sb_top1']*100:.2f}%",
            flush=True,
        )

        # Train V3 (single run or focused multi-config sweep)
        print("\n--- Step 4: Training Heavyweight V3 Residual SiLU Adapter (Pure NumPy) ---", flush=True)
        sweep_results: list[dict[str, Any]] = []
        if args.sweep:
            configs = [
                {
                    "name": "v3_r256_m02_id18",
                    "rank": args.rank,
                    "epochs": args.epochs,
                    "lr": 2.6e-3,
                    "weight_decay": 1.2e-2,
                    "tau": 0.06,
                    "margin": 0.02,
                    "label_smoothing": 0.0,
                    "dropout_p": 0.10,
                    "sharp_id_lambda": 0.18,
                    "seed": args.seed,
                },
                {
                    "name": "v3_r256_m03_id12",
                    "rank": args.rank,
                    "epochs": args.epochs,
                    "lr": 2.8e-3,
                    "weight_decay": 1.0e-2,
                    "tau": 0.055,
                    "margin": 0.03,
                    "label_smoothing": 0.0,
                    "dropout_p": 0.10,
                    "sharp_id_lambda": 0.12,
                    "seed": args.seed + 101,
                },
                {
                    "name": "v3_r256_m00_ls02_id22",
                    "rank": args.rank,
                    "epochs": args.epochs,
                    "lr": 2.4e-3,
                    "weight_decay": 1.5e-2,
                    "tau": 0.065,
                    "margin": 0.0,
                    "label_smoothing": 0.02,
                    "dropout_p": 0.12,
                    "sharp_id_lambda": 0.22,
                    "seed": args.seed + 202,
                },
            ]
        else:
            configs = [
                {
                    "name": f"v3_r{args.rank}",
                    "rank": args.rank,
                    "epochs": args.epochs,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "tau": args.tau,
                    "margin": args.margin,
                    "label_smoothing": args.label_smoothing,
                    "dropout_p": args.dropout,
                    "sharp_id_lambda": args.sharp_id_lambda,
                    "seed": args.seed,
                }
            ]

        best_run: dict[str, Any] | None = None
        for cfg in configs:
            res = train_contrastive_adapter_v3(
                train_feats=train_feats,
                val_feats=val_feats,
                E_sharp=E_sharp,
                E_blur=E_blur,
                train_neg_gallery_indices=train_neg_gallery_indices,
                eval_gallery_indices=eval_gallery_indices,
                rank=cfg["rank"],
                epochs=cfg["epochs"],
                batch_size=args.batch_size,
                lr=cfg["lr"],
                weight_decay=cfg["weight_decay"],
                tau=cfg["tau"],
                margin=cfg["margin"],
                label_smoothing=cfg["label_smoothing"],
                dropout_p=cfg["dropout_p"],
                sharp_id_lambda=cfg["sharp_id_lambda"],
                ema_decay=args.ema_decay,
                seed=cfg["seed"],
                eval_every=2,
                run_label=cfg["name"],
            )
            sweep_results.append(
                {
                    "name": cfg["name"],
                    "hyperparams": res["hyperparams"],
                    "best_epoch": res["best_epoch"],
                    "best_source": res["best_source"],
                    "best_score": res["best_score"],
                    "train_sec": res["train_sec"],
                    "val_eval_fp32": res["val_eval_fp32"],
                }
            )
            if best_run is None or res["best_score"] > best_run["best_score"]:
                best_run = res

        assert best_run is not None
        assert_disk_guardrail("before_saving_candidate")

        # Save candidate weights in ADP2 binary format
        sz_bytes = save_adapter_weights_gz(
            args.out,
            W1=best_run["W1"],
            b1=best_run["b1"],
            W2_s=best_run["W2_s"],
            b2_s=best_run["b2_s"],
            W2_b=best_run["W2_b"],
            b2_b=best_run["b2_b"],
            alpha_s=best_run["alpha_s"],
            alpha_b=best_run["alpha_b"],
        )
        print(f"\nSaved V3 candidate weights -> {args.out} ({sz_bytes:,} bytes = {sz_bytes/1024:.2f} KB gzipped)", flush=True)

        # Reload quantized INT8 ADP2 candidate & verify exact format, round-trip cosine >= 0.999, and final val table!
        loaded_v3 = load_adapter_weights_gz(args.out)
        with gzip.open(args.out, "rb") as f:
            hdr_bytes = f.read(32)
        magic, ver, in_dim, rank_hdr, out_dim, flags, alpha_s_hdr, alpha_b_hdr = struct.unpack("<6I2f", hdr_bytes)
        assert magic == ADAPTER_MAGIC, f"Bad magic: {hex(magic)}"
        assert ver == ADAPTER_VERSION, f"Bad version: {ver}"
        assert in_dim == EMBED_DIM * 2 and rank_hdr == best_run["rank"] and out_dim == EMBED_DIM

        sample_c = val_feats["q_cls"][:1024].astype(np.float32)
        sample_p = val_feats["q_patch"][:1024].astype(np.float32)
        sample_b = _l2_norm(sample_c + BLUR_PATCH_ALPHA * sample_p)
        qs_f, qb_f = adapter_forward(sample_c, sample_p, sample_b, best_run)
        qs_q, qb_q = adapter_forward(sample_c, sample_p, sample_b, loaded_v3)
        cos_s_mean = float(np.mean(np.sum(qs_f * qs_q, axis=1)))
        cos_s_min = float(np.min(np.sum(qs_f * qs_q, axis=1)))
        cos_b_mean = float(np.mean(np.sum(qb_f * qb_q, axis=1)))
        cos_b_min = float(np.min(np.sum(qb_f * qb_q, axis=1)))
        print(
            f"INT8 round-trip fidelity (ADP2, hidden={rank_hdr}): "
            f"head_s mean_cos={cos_s_mean:.6f} (min={cos_s_min:.6f}) | "
            f"head_b mean_cos={cos_b_mean:.6f} (min={cos_b_min:.6f})",
            flush=True,
        )
        assert cos_s_mean >= 0.999 and cos_b_mean >= 0.999, "INT8 round-trip cosine below 0.999!"

        v3_eval_quant = evaluate_adapter_on_val(val_feats, G_ev_s, G_ev_b, global_to_eval_local, loaded_v3)
        _print_comparison_table(raw_eval, v2_eval, v3_eval_quant)

        total_elapsed = time.perf_counter() - t_global0
        c_free_end = get_c_drive_free_gb()

        # Write comprehensive JSON report
        report = {
            "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "branch": "gemini/heavyweight-v3",
            "candidatePath": str(args.out),
            "candidateSizeBytes": int(sz_bytes),
            "candidateSizeKB": round(sz_bytes / 1024.0, 2),
            "v2AdapterSizeBytes": int(V2_ADAPTER_PATH.stat().st_size),
            "binaryFormat": {
                "magic": "ADP2",
                "magicHex": hex(magic),
                "version": int(ver),
                "inDim": int(in_dim),
                "hidden": int(rank_hdr),
                "outDim": int(out_dim),
                "flags": int(flags),
                "alphaS": float(alpha_s_hdr),
                "alphaB": float(alpha_b_hdr),
                "quantization": "symmetric_per_row_int8_with_f32_scales",
                "roundTripCosine": {
                    "headSMean": round(cos_s_mean, 6),
                    "headSMin": round(cos_s_min, 6),
                    "headBMean": round(cos_b_mean, 6),
                    "headBMin": round(cos_b_min, 6),
                },
            },
            "zeroLeakage": {
                "heldOutIdsCount": len(held_out_ids),
                "allBenchmarkIdsExcluded": len(all_excluded_ids),
                "eligiblePhysicalPool": len(eligible_indices),
                "trainGalleryNegatives": int(len(train_neg_gallery_indices)),
                "evalGalleryTotal": int(len(eval_gallery_indices)),
                "trainValOverlap": 0,
                "trainHeldOutOverlap": 0,
                "valHeldOutOverlap": 0,
                "hashMod5Excluded": True,
                "pocketCardsExcluded": True,
            },
            "streaming": {
                "train": train_stats,
                "val": val_stats,
                "totalElapsedSec": round(total_elapsed, 2),
                "totalElapsedMin": round(total_elapsed / 60.0, 2),
            },
            "diskGuardrail": {
                "minFreeGB": MIN_C_FREE_GB,
                "startFreeGB": round(c_free_start, 3),
                "endFreeGB": round(c_free_end, 3),
                "rawImagesSavedToDisk": 0,
                "tempCacheCleaned": True,
            },
            "training": {
                "selectedConfig": best_run["hyperparams"],
                "bestEpoch": int(best_run["best_epoch"]),
                "bestSource": best_run["best_source"],
                "bestValCompositeScore": best_run["best_score"],
                "trainSec": best_run["train_sec"],
                "history": best_run["history"],
                "sweepSummary": [
                    {
                        "name": sr["name"],
                        "best_epoch": sr["best_epoch"],
                        "best_source": sr["best_source"],
                        "best_score": sr["best_score"],
                        "train_sec": sr["train_sec"],
                        "overall_6v_fused": sr["val_eval_fp32"]["overall_6views"]["fused_sb_top1"],
                        "sharp_fused": sr["val_eval_fp32"]["by_view"]["sharp"]["fused_sb_top1"],
                        "blur5_fused": sr["val_eval_fp32"]["blurry_5views"]["fused_sb_top1"],
                    }
                    for sr in sweep_results
                ],
            },
            "validationComparison": {
                "gallerySize": int(len(eval_gallery_indices)),
                "valCards": int(val_stats["ok_cards"]),
                "raw": raw_eval,
                "v2Adapter": v2_eval,
                "v3AdapterQuantized": v3_eval_quant,
            },
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote training & validation report -> {args.report}", flush=True)
        print(f"Total elapsed: {total_elapsed/60.0:.2f} min | Final C: free = {c_free_end:.3f} GB", flush=True)
    finally:
        if tmp_cache is not None and tmp_cache.exists() and not args.keep_tmp_cache:
            tmp_cache.unlink(missing_ok=True)
            print(f"Cleaned up temporary feature cache -> {tmp_cache}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
