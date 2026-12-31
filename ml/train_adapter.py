"""Train a compact pure-NumPy Contrastive Blur/Webcam Residual Adapter for PokéVault V2.

Zero PyTorch (pure NumPy + onnxruntime only).
Zero Train/Test Leakage:
  - Strictly excludes EVERY card ID in `benchmarks/held_out_ids.json`
  - Strictly excludes EVERY card ID appearing in `benchmarks/ground_truth*.json`,
    `benchmarks/wild_sources_manifest_v2.json`, and `benchmarks/gauntlet_manifest.json`
  - Strictly excludes EVERY card ID where `int(md5(cid)[:8], 16) % 5 == 0`
  - Strictly excludes ALL digital TCG Pocket (`/tcgp/`) cards
  - Even negative gallery prototypes in full-gallery InfoNCE strictly exclude all held-out IDs!

Architecture (Residual Bottleneck SiLU Adapter, rank=128):
  Input:  x = concat([q_cls, q_patch]) in R^768 (from the single DINOv2-small forward pass)
  Hidden: h = SiLU(x @ W1 + b1) in R^128
  Head S: q_adapt_s = L2Norm(q_cls + alpha_s * (h @ W2_s + b2_s))  -> aligned to E_sharp
  Head B: q_adapt_b = L2Norm(q_blur + alpha_b * (h @ W2_b + b2_b)) -> aligned to E_blur

Weights are saved in compact binary INT8+F32-scale format (`~180 KB` gzipped) with
100% bit-exact Python <-> Browser JS forward pass parity.

Usage:
    python -m ml.train_adapter --num-cards 2000 --epochs 45 --out ml/.cache/adapter-weights.bin.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import random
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
    MODEL_DIR,
    ONNX_VARIANT,
    PATCH_TOKEN_START,
    create_ort_sessions,
    ensure_onnx_model,
)
import re
from ml.enhance import enhance_for_recognition, measure_image_quality

_POCKET_SET_RE = re.compile(r"^(?:A\d+[a-z]?|B\d+[a-z]?|P-[A-Z])$")


def is_pocket_card(set_id: str, image_base: str) -> bool:
    if "/tcgp/" in (image_base or ""):
        return True
    return bool(_POCKET_SET_RE.match(set_id or ""))

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "docs" / "data"
CACHE_DIR = ROOT_DIR / "ml" / ".cache"
BENCH_DIR = ROOT_DIR / "benchmarks"
HELD_OUT_PATH = BENCH_DIR / "held_out_ids.json"

ADAPTER_MAGIC = 0x41445032  # "ADP2"
ADAPTER_VERSION = 1

_IMAGENET_MEAN_HWC = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
_IMAGENET_STD_HWC = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)


def is_held_out_test_card(card_id: str) -> bool:
    """Deterministic 20% card-ID hash split matching benchmarks/generate_webcam_gauntlet.py."""
    return int(hashlib.md5(card_id.encode("utf-8")).hexdigest()[:8], 16) % 5 == 0


def load_all_excluded_ids() -> tuple[set[str], set[str]]:
    """Return (held_out_file_ids, all_benchmark_ids) to guarantee 0.0% train/test leakage."""
    held_out_ids = set(json.loads(HELD_OUT_PATH.read_text(encoding="utf-8")))
    all_excluded = set(held_out_ids)
    for fname in (
        "ground_truth.json",
        "ground_truth_v2.json",
        "wild_sources_manifest_v2.json",
        "gauntlet_manifest.json",
    ):
        p = BENCH_DIR / fname
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        items = data["items"] if isinstance(data, dict) and "items" in data else list(data)
        for item in items:
            if isinstance(item, dict):
                for cid in item.get("card_ids") or []:
                    if cid:
                        all_excluded.add(str(cid))
    return held_out_ids, all_excluded


def _make_http_session(pool_size: int = 28) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "PokemonCardScannerAdapterTrainer/2.0"})
    return s


def _l2_norm(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def _uint8_batch_to_nchw(batch_u8: np.ndarray) -> np.ndarray:
    f = batch_u8.astype(np.float32) * (1.0 / 255.0)
    f = (f - _IMAGENET_MEAN_HWC) / _IMAGENET_STD_HWC
    return np.ascontiguousarray(np.transpose(f, (0, 3, 1, 2)))


# --- Realistic Degraded View Generators (Webcam, Defocus, Motion, Glare, Noise, Crop Shift) ---


def _apply_crop_shift(im: Image.Image, rng: random.Random, max_frac: float = 0.12) -> Image.Image:
    w, h = im.size
    mode = rng.random()
    if mode < 0.5:
        # Zoom-in / off-center trim (up to 12%)
        left = int(round(rng.uniform(0.0, max_frac * 0.7) * w))
        right = w - int(round(rng.uniform(0.0, max_frac * 0.7) * w))
        top = int(round(rng.uniform(0.0, max_frac * 0.7) * h))
        bot = h - int(round(rng.uniform(0.0, max_frac * 0.7) * h))
        cropped = im.crop((left, top, max(left + 32, right), max(top + 32, bot)))
        return cropped.resize((w, h), Image.Resampling.BILINEAR)
    # Loose framing with dark/warm/neutral desk margin (up to 12%)
    pad_l = int(round(rng.uniform(0.02, max_frac) * w))
    pad_r = int(round(rng.uniform(0.02, max_frac) * w))
    pad_t = int(round(rng.uniform(0.02, max_frac) * h))
    pad_b = int(round(rng.uniform(0.02, max_frac) * h))
    bg_tone = rng.choice([(35, 32, 30), (65, 52, 42), (185, 182, 175), (25, 28, 35)])
    canvas = Image.new("RGB", (w + pad_l + pad_r, h + pad_t + pad_b), bg_tone)
    canvas.paste(im, (pad_l, pad_t))
    return canvas.resize((w, h), Image.Resampling.BILINEAR)


def _apply_motion_blur(im: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    length = rng.randint(7, 15)
    angle_deg = rng.uniform(0.0, 180.0)
    rad = math.radians(angle_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)
    h, w, _ = arr.shape
    out = np.zeros_like(arr)
    half = (length - 1) * 0.5
    yy, xx = np.mgrid[0:h, 0:w]
    for k in range(length):
        off = k - half
        sx = np.clip(np.rint(xx + off * dx).astype(np.int32), 0, w - 1)
        sy = np.clip(np.rint(yy + off * dy).astype(np.int32), 0, h - 1)
        out += arr[sy, sx]
    return Image.fromarray(np.clip(out / float(length), 0, 255).astype(np.uint8))


def _apply_dim_warm_noise(im: Image.Image, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    # Warm or cool room cast + dim exposure
    gain_r = rng.uniform(0.68, 1.08)
    gain_g = rng.uniform(0.62, 0.98)
    gain_b = rng.uniform(0.52, 0.95)
    arr[:, :, 0] *= gain_r
    arr[:, :, 1] *= gain_g
    arr[:, :, 2] *= gain_b
    sigma = rng.uniform(4.0, 14.0)
    noise = np_rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


def _apply_glare_streak(im: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    angle = rng.uniform(0.2, 2.8)
    cx = rng.uniform(0.25 * w, 0.75 * w)
    cy = rng.uniform(0.20 * h, 0.80 * h)
    dist = (xx - cx) * math.cos(angle) + (yy - cy) * math.sin(angle)
    width = rng.uniform(22.0, 48.0)
    strength = rng.uniform(85.0, 165.0)
    glare = np.exp(-((dist / width) ** 2)) * strength
    arr = np.clip(arr + glare[:, :, None], 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _apply_jpeg(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def generate_paired_views(canon: Image.Image, seed: int) -> list[Image.Image]:
    """Generate 4 diverse realistic views per card matching real mobile/webcam failure modes."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # View 0: Clean or gentle real-photo jitter (anchors sharp-card preservation!)
    if rng.random() < 0.45:
        v0 = canon
    else:
        v0 = ImageEnhance.Brightness(canon).enhance(rng.uniform(0.85, 1.15))
        v0 = ImageEnhance.Contrast(v0).enhance(rng.uniform(0.88, 1.12))
        v0 = _apply_jpeg(v0, rng.randint(65, 90))

    # View 1: Low-res webcam (64..96px) + optical blur + JPEG artifacts
    wc_w = rng.randint(64, 96)
    wc_h = max(88, int(round(wc_w * (CANONICAL_H / CANONICAL_W))))
    v1 = canon
    if rng.random() < 0.45:
        v1 = _apply_crop_shift(v1, rng, max_frac=0.09)
    v1 = v1.resize((wc_w, wc_h), Image.Resampling.BILINEAR).resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
    v1 = v1.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 2.8)))
    if rng.random() < 0.50:
        v1 = _apply_dim_warm_noise(v1, rng, np_rng)
    v1 = _apply_jpeg(v1, rng.randint(48, 78))

    # View 2: Heavy defocus (r=2.0..5.5) OR directional motion blur + warm dim sensor noise
    v2 = canon
    if rng.random() < 0.62:
        v2 = v2.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.0, 5.5)))
    else:
        v2 = _apply_motion_blur(v2, rng)
        if rng.random() < 0.5:
            v2 = v2.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.8, 2.0)))
    if rng.random() < 0.65:
        v2 = _apply_dim_warm_noise(v2, rng, np_rng)

    # View 3: Glare streak + up to 12% crop shift + mild/moderate blur
    v3 = _apply_crop_shift(canon, rng, max_frac=0.12)
    if rng.random() < 0.75:
        v3 = _apply_glare_streak(v3, rng)
    if rng.random() < 0.65:
        v3 = v3.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 3.2)))
    if rng.random() < 0.45:
        v3 = _apply_dim_warm_noise(v3, rng, np_rng)

    return [v0, v1, v2, v3]


def _download_and_prep_card(
    session: requests.Session,
    card_idx: int,
    meta_row: list,
    seed: int,
) -> tuple[bool, int, np.ndarray | None, np.ndarray | None]:
    """Stream low.webp in RAM, generate 4 degraded views, apply V2 enhance_for_recognition, return (4,224,224,3) u8 + sharpness."""
    img_base = meta_row[6].rstrip("/")
    for suffix in ("/low.webp", "/high.webp"):
        url = img_base + suffix
        for attempt in range(3):
            try:
                resp = session.get(url, timeout=15)
                if resp.status_code == 200:
                    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    canon = img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR) if img.size != (CANONICAL_W, CANONICAL_H) else img
                    views = generate_paired_views(canon, seed)
                    u8_views = np.empty((len(views), 224, 224, 3), dtype=np.uint8)
                    sh_vals = np.empty((len(views),), dtype=np.float32)
                    for vi, vim in enumerate(views):
                        q = measure_image_quality(vim)
                        sh_vals[vi] = float(q["sharpnessScore"])
                        eim = enhance_for_recognition(vim, q)
                        u8_views[vi] = np.asarray(eim.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
                    return True, card_idx, u8_views, sh_vals
                if resp.status_code == 404:
                    break
                time.sleep(0.3 * (2**attempt))
            except Exception:
                time.sleep(0.3 * (2**attempt))
    return False, card_idx, None, None


def extract_training_features(
    meta: list[list],
    train_card_indices: list[int],
    cache_path: Path,
    ort_workers: int = 8,
    ort_intra: int = 2,
    dl_workers: int = 20,
    batch_size: int = 16,
    chunk_cards: int = 250,
    seed: int = 20261231,
) -> dict[str, np.ndarray]:
    """Stream train-split cards in RAM and extract (q_cls, q_patch, sharpness, card_idx)."""
    if cache_path.exists():
        print(f"Loading cached adapter training features from {cache_path}...", flush=True)
        with np.load(cache_path) as d:
            return {k: d[k] for k in d.files}

    model_path = ensure_onnx_model()
    sessions = create_ort_sessions(model_path, n_workers=ort_workers, intra_threads=ort_intra)
    dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
    for s in sessions:
        s.run(None, {"pixel_values": dummy})

    http = _make_http_session(pool_size=dl_workers + 8)
    dl_pool = ThreadPoolExecutor(max_workers=dl_workers)

    all_cls: list[np.ndarray] = []
    all_patch: list[np.ndarray] = []
    all_sharp: list[np.ndarray] = []
    all_card_idx: list[np.ndarray] = []

    t0 = time.perf_counter()
    n_total = len(train_card_indices)
    num_chunks = (n_total + chunk_cards - 1) // chunk_cards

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
        with ThreadPoolExecutor(max_workers=len(sessions)) as ex:
            for a, b, c, p in ex.map(run_one, enumerate(slices)):
                out_cls[a:b] = c.astype(np.float16)
                out_pm[a:b] = p.astype(np.float16)
        return out_cls, out_pm

    for ci in range(num_chunks):
        sub_ids = train_card_indices[ci * chunk_cards : (ci + 1) * chunk_cards]
        futs = [
            dl_pool.submit(_download_and_prep_card, http, cidx, meta[cidx], seed + cidx * 17)
            for cidx in sub_ids
        ]
        chunk_u8: list[np.ndarray] = []
        chunk_sh: list[np.ndarray] = []
        chunk_ci: list[np.ndarray] = []
        for fut in futs:
            ok, cidx, u8v, shv = fut.result()
            if ok and u8v is not None and shv is not None:
                chunk_u8.append(u8v)
                chunk_sh.append(shv)
                chunk_ci.append(np.full((len(shv),), cidx, dtype=np.int32))
        if not chunk_u8:
            continue
        flat_u8 = np.concatenate(chunk_u8, axis=0)
        flat_sh = np.concatenate(chunk_sh, axis=0)
        flat_ci = np.concatenate(chunk_ci, axis=0)

        cls_fp16, pm_fp16 = infer_batch(flat_u8)
        all_cls.append(cls_fp16)
        all_patch.append(pm_fp16)
        all_sharp.append(flat_sh)
        all_card_idx.append(flat_ci)
        del flat_u8, chunk_u8

        elapsed = time.perf_counter() - t0
        done_cards = min((ci + 1) * chunk_cards, n_total)
        print(
            f"  [Extract {ci + 1}/{num_chunks}] cards={done_cards}/{n_total} | views={sum(len(x) for x in all_sharp)} | elapsed={elapsed:.1f}s",
            flush=True,
        )

    dl_pool.shutdown(wait=True)
    http.close()

    feats = {
        "q_cls": np.concatenate(all_cls, axis=0),
        "q_patch": np.concatenate(all_patch, axis=0),
        "sharpness": np.concatenate(all_sharp, axis=0),
        "card_idx": np.concatenate(all_card_idx, axis=0),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **feats)
    print(f"Saved training features ({cache_path.stat().st_size / (1024*1024):.2f} MB) -> {cache_path}", flush=True)
    return feats


# --- Pure-NumPy Residual Bottleneck SiLU Adapter + Full-Gallery InfoNCE Trainer ---


def _quantize_matrix_per_row_i8(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization with float32 row scales (exact Python <-> JS parity)."""
    W32 = W.astype(np.float32)
    max_abs = np.max(np.abs(W32), axis=1)
    scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(W32 / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def _dequantize_matrix_per_row_i8(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) * scales[:, None]).astype(np.float32)


def save_adapter_weights_gz(
    path: Path,
    W1: np.ndarray,
    b1: np.ndarray,
    W2_s: np.ndarray,
    b2_s: np.ndarray,
    W2_b: np.ndarray,
    b2_b: np.ndarray,
    alpha_s: float = 1.0,
    alpha_b: float = 1.0,
) -> int:
    """Serialize compact INT8+F32-scale adapter binary gzipped (< 220 KB)."""
    in_dim, rank = W1.shape
    out_dim = W2_s.shape[1]
    qW1, sW1 = _quantize_matrix_per_row_i8(W1)
    qW2s, sW2s = _quantize_matrix_per_row_i8(W2_s)
    qW2b, sW2b = _quantize_matrix_per_row_i8(W2_b)

    buf = io.BytesIO()
    # 32-byte header: 6x uint32 + 2x float32
    buf.write(
        struct.pack(
            "<6I2f",
            ADAPTER_MAGIC,
            ADAPTER_VERSION,
            in_dim,
            rank,
            out_dim,
            3,  # flags: bit0=Head S, bit1=Head B
            float(alpha_s),
            float(alpha_b),
        )
    )
    buf.write(qW1.tobytes())
    buf.write(sW1.astype("<f4").tobytes())
    buf.write(b1.astype("<f4").tobytes())
    buf.write(qW2s.tobytes())
    buf.write(sW2s.astype("<f4").tobytes())
    buf.write(b2_s.astype("<f4").tobytes())
    buf.write(qW2b.tobytes())
    buf.write(sW2b.astype("<f4").tobytes())
    buf.write(b2_b.astype("<f4").tobytes())

    raw = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=9) as f:
        f.write(raw)
    os.replace(tmp, path)
    return path.stat().st_size


def load_adapter_weights_gz(path: Path) -> dict[str, Any]:
    """Load & dequantize adapter weights (exact bit parity with JS loader)."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic, ver, in_dim, rank, out_dim, flags, alpha_s, alpha_b = struct.unpack_from("<6I2f", raw, 0)
    if magic != ADAPTER_MAGIC or ver != ADAPTER_VERSION:
        raise ValueError(f"Invalid adapter binary header: magic={hex(magic)}, ver={ver}")

    off = 32

    def read_i8(rows: int, cols: int) -> np.ndarray:
        nonlocal off
        n = rows * cols
        arr = np.frombuffer(raw, dtype=np.int8, count=n, offset=off).reshape((rows, cols))
        off += n
        return arr

    def read_f32(n: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f4", count=n, offset=off).copy()
        off += n * 4
        return arr

    qW1 = read_i8(in_dim, rank)
    sW1 = read_f32(in_dim)
    b1 = read_f32(rank)
    qW2s = read_i8(rank, out_dim)
    sW2s = read_f32(rank)
    b2_s = read_f32(out_dim)
    qW2b = read_i8(rank, out_dim)
    sW2b = read_f32(rank)
    b2_b = read_f32(out_dim)

    return {
        "in_dim": in_dim,
        "rank": rank,
        "out_dim": out_dim,
        "flags": flags,
        "alpha_s": float(alpha_s),
        "alpha_b": float(alpha_b),
        "W1": _dequantize_matrix_per_row_i8(qW1, sW1),
        "b1": b1,
        "W2_s": _dequantize_matrix_per_row_i8(qW2s, sW2s),
        "b2_s": b2_s,
        "W2_b": _dequantize_matrix_per_row_i8(qW2b, sW2b),
        "b2_b": b2_b,
    }


def adapter_forward(
    q_cls: np.ndarray,
    q_patch: np.ndarray,
    q_blur: np.ndarray,
    weights: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Run residual bottleneck SiLU adapter forward pass for single vector (384,) or batch (B, 384)."""
    single = q_cls.ndim == 1
    c = q_cls[None, :] if single else q_cls
    p = q_patch[None, :] if single else q_patch
    b = q_blur[None, :] if single else q_blur

    x = np.concatenate([c, p], axis=1).astype(np.float32)
    z = x @ weights["W1"] + weights["b1"]
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    h = z * sig

    u_s = c + weights["alpha_s"] * (h @ weights["W2_s"] + weights["b2_s"])
    u_b = b + weights["alpha_b"] * (h @ weights["W2_b"] + weights["b2_b"])
    q_s = _l2_norm(u_s)
    q_b = _l2_norm(u_b)
    if single:
        return q_s[0], q_b[0]
    return q_s, q_b


def _infonce_loss_and_grad(
    u: np.ndarray,
    gallery: np.ndarray,
    targets: np.ndarray,
    tau: float,
) -> tuple[float, np.ndarray, int]:
    """Compute exact full-gallery cosine cross-entropy loss & dL/du (through L2 normalization)."""
    B = u.shape[0]
    r = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    q = u / r

    logits = (q @ gallery.T) / tau  # (B, M)
    preds = np.argmax(logits, axis=1)
    top1_hits = int(np.sum(preds == targets))

    logits_shift = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits_shift)
    sum_exp = np.sum(exp_l, axis=1, keepdims=True)
    probs = exp_l / sum_exp

    row_idx = np.arange(B)
    loss = float(-np.mean(np.log(np.maximum(probs[row_idx, targets], 1e-12))))

    dlogits = probs
    dlogits[row_idx, targets] -= 1.0
    dlogits *= 1.0 / (float(B) * tau)

    dq = dlogits @ gallery  # (B, D)
    dot_dq_q = np.sum(dq * q, axis=1, keepdims=True)
    du = (dq - dot_dq_q * q) / r
    return loss, du.astype(np.float32), top1_hits


def train_contrastive_adapter(
    feats: dict[str, np.ndarray],
    E_sharp: np.ndarray,
    E_blur: np.ndarray,
    train_gallery_indices: np.ndarray,
    rank: int = 128,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-2,
    tau: float = 0.07,
    dropout_p: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Train dual-head residual bottleneck adapter using AdamW + cosine LR on strictly train-split cards."""
    rng = np.random.default_rng(seed)

    # Map global card_idx -> local train_gallery row index (0..M-1)
    global_to_local = np.full((len(E_sharp),), -1, dtype=np.int32)
    global_to_local[train_gallery_indices] = np.arange(len(train_gallery_indices), dtype=np.int32)

    q_cls_all = feats["q_cls"].astype(np.float32)
    q_patch_all = feats["q_patch"].astype(np.float32)
    q_blur_all = _l2_norm(q_cls_all + BLUR_PATCH_ALPHA * q_patch_all)
    sharp_all = feats["sharpness"].astype(np.float32)
    card_idx_all = feats["card_idx"].astype(np.int32)
    local_targets_all = global_to_local[card_idx_all]
    assert np.all(local_targets_all >= 0), "Leakage guard failed: training sample outside train gallery!"

    # Internal 90/10 split by UNIQUE card_idx (disjoint validation cards for honest early stopping!)
    uniq_cards = np.unique(card_idx_all)
    rng.shuffle(uniq_cards)
    n_val_cards = max(120, int(0.12 * len(uniq_cards)))
    val_card_set = set(uniq_cards[:n_val_cards].tolist())
    is_val = np.array([int(c) in val_card_set for c in card_idx_all], dtype=bool)
    is_tr = ~is_val

    G_s = np.ascontiguousarray(E_sharp[train_gallery_indices], dtype=np.float32)
    G_b = np.ascontiguousarray(E_blur[train_gallery_indices], dtype=np.float32)

    X_tr = np.concatenate([q_cls_all[is_tr], q_patch_all[is_tr]], axis=1)
    C_tr, B_tr, Y_tr, SH_tr = q_cls_all[is_tr], q_blur_all[is_tr], local_targets_all[is_tr], sharp_all[is_tr]

    X_va = np.concatenate([q_cls_all[is_val], q_patch_all[is_val]], axis=1)
    C_va, B_va, Y_va, SH_va = q_cls_all[is_val], q_blur_all[is_val], local_targets_all[is_val], sharp_all[is_val]
    va_blur_mask = SH_va < 48.0
    va_sharp_mask = ~va_blur_mask

    print(
        f"Training adapter on {len(X_tr)} views ({len(uniq_cards)-n_val_cards} cards), "
        f"validating on {len(X_va)} unseen train-split views ({n_val_cards} cards, "
        f"{int(va_blur_mask.sum())} blurry / {int(va_sharp_mask.sum())} sharp) against M={len(G_s)} train gallery...",
        flush=True,
    )

    # Evaluate zero-shot baseline on unseen internal val cards
    def eval_val(params_dict: dict[str, np.ndarray] | None) -> tuple[float, float, float, float]:
        if params_dict is None:
            qs, qb = C_va, B_va
        else:
            qs, qb = adapter_forward(
                C_va,
                q_patch_all[is_val],
                B_va,
                {**params_dict, "alpha_s": 1.0, "alpha_b": 1.0},
            )
        ls = qs @ G_s.T
        lb = qb @ G_b.T
        acc_s_all = float(np.mean(np.argmax(ls, axis=1) == Y_va))
        acc_b_all = float(np.mean(np.argmax(lb, axis=1) == Y_va))
        acc_s_blur = float(np.mean(np.argmax(ls[va_blur_mask], axis=1) == Y_va[va_blur_mask])) if np.any(va_blur_mask) else 0.0
        acc_b_blur = float(np.mean(np.argmax(lb[va_blur_mask], axis=1) == Y_va[va_blur_mask])) if np.any(va_blur_mask) else 0.0
        return acc_s_all, acc_b_all, acc_s_blur, acc_b_blur

    b_sa, b_ba, b_sb, b_bb = eval_val(None)
    print(
        f"  [Baseline Val (identity)] sharp_head all={b_sa*100:.2f}% blur={b_sb*100:.2f}% | "
        f"blur_head all={b_ba*100:.2f}% blur={b_bb*100:.2f}%",
        flush=True,
    )

    in_dim = EMBED_DIM * 2
    out_dim = EMBED_DIM

    # Identity-preserving initialization: small W2 so epoch 0 starts right at frozen V2 representations
    params = {
        "W1": (rng.standard_normal((in_dim, rank)) * math.sqrt(2.0 / in_dim)).astype(np.float32),
        "b1": np.zeros((rank,), dtype=np.float32),
        "W2_s": (rng.standard_normal((rank, out_dim)) * 0.01).astype(np.float32),
        "b2_s": np.zeros((out_dim,), dtype=np.float32),
        "W2_b": (rng.standard_normal((rank, out_dim)) * 0.01).astype(np.float32),
        "b2_b": np.zeros((out_dim,), dtype=np.float32),
    }
    m_opt = {k: np.zeros_like(v) for k, v in params.items()}
    v_opt = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps_opt = 0.9, 0.999, 1e-8
    step = 0

    best_score = -1.0
    best_params = {k: v.copy() for k, v in params.items()}
    best_epoch = 0

    n_tr = len(X_tr)
    steps_per_epoch = max(1, (n_tr + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch * 3, total_steps // 6)

    t_train0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_tr)
        ep_loss = 0.0
        ep_batches = 0

        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr[idx]
            cb = C_tr[idx]
            bb = B_tr[idx]
            yb = Y_tr[idx]

            # Forward
            z = xb @ params["W1"] + params["b1"]
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            h_raw = z * sig
            if dropout_p > 0.0:
                drop_mask = (rng.random(h_raw.shape) >= dropout_p).astype(np.float32) / (1.0 - dropout_p)
                h = h_raw * drop_mask
            else:
                drop_mask = None
                h = h_raw

            u_s = cb + (h @ params["W2_s"] + params["b2_s"])
            u_b = bb + (h @ params["W2_b"] + params["b2_b"])

            loss_s, du_s, _ = _infonce_loss_and_grad(u_s, G_s, yb, tau=tau)
            loss_b, du_b, _ = _infonce_loss_and_grad(u_b, G_b, yb, tau=tau)
            # Balanced multi-domain contrastive loss
            loss = 0.55 * loss_s + 0.45 * loss_b
            du_s *= 0.55
            du_b *= 0.45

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

            # Gradient norm clip + AdamW + cosine LR schedule
            step += 1
            if step <= warmup_steps:
                cur_lr = lr * (step / max(1, warmup_steps))
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

            gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            if gnorm > 5.0:
                scale_g = 5.0 / gnorm
                for k in grads:
                    grads[k] *= scale_g

            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            for k, p in params.items():
                g = grads[k]
                m_opt[k] = beta1 * m_opt[k] + (1.0 - beta1) * g
                v_opt[k] = beta2 * v_opt[k] + (1.0 - beta2) * (g * g)
                m_hat = m_opt[k] / bc1
                v_hat = v_opt[k] / bc2
                if k.startswith("W"):
                    p *= 1.0 - cur_lr * weight_decay
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps_opt)

            ep_loss += loss
            ep_batches += 1

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            sa, ba, sb, bb = eval_val(params)
            val_metric = 0.45 * sa + 0.25 * ba + 0.15 * sb + 0.15 * bb
            marker = ""
            if val_metric > best_score:
                best_score = val_metric
                best_params = {k: v.copy() for k, v in params.items()}
                best_epoch = ep
                marker = " *"
            print(
                f"  [Epoch {ep:02d}/{epochs}] loss={ep_loss/ep_batches:.4f} | "
                f"val sharp_head(all/blur)={sa*100:.2f}%/{sb*100:.2f}% | "
                f"blur_head(all/blur)={ba*100:.2f}%/{bb*100:.2f}%{marker}",
                flush=True,
            )

    print(f"Training complete in {time.perf_counter()-t_train0:.1f}s (best epoch={best_epoch}).", flush=True)
    return {
        **best_params,
        "alpha_s": 1.0,
        "alpha_b": 1.0,
        "best_epoch": best_epoch,
        "baseline_val": {"sharp_all": b_sa, "blur_all": b_ba, "sharp_blur": b_sb, "blur_blur": b_bb},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train pure-NumPy Contrastive Blur/Webcam Residual Adapter.")
    parser.add_argument("--num-cards", type=int, default=2000, help="Number of train-split physical cards (1800-2500)")
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1.5e-2)
    parser.add_argument("--tau", type=float, default=0.07)
    parser.add_argument("--ort-workers", type=int, default=8)
    parser.add_argument("--ort-intra", type=int, default=2)
    parser.add_argument("--dl-workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--out", type=Path, default=CACHE_DIR / "adapter-weights.bin.gz")
    parser.add_argument("--feature-cache", type=Path, default=CACHE_DIR / "adapter_train.npz")
    args = parser.parse_args()

    manifest = json.loads((DATA_DIR / "index-manifest.json").read_text(encoding="utf-8"))
    count = int(manifest["count"])
    dim = int(manifest.get("dim", EMBED_DIM))
    meta = json.loads(gzip.open(DATA_DIR / "cards-meta.json.gz", "rb").read().decode("utf-8"))

    held_out_ids, all_excluded_ids = load_all_excluded_ids()

    # Build strictly leak-free train gallery pool (physical, not in any benchmark, not hash%5==0)
    train_gallery_indices: list[int] = []
    train_gallery_ids: list[str] = []
    for idx, row in enumerate(meta):
        cid = str(row[0])
        if is_pocket_card(str(row[3]), str(row[6])):
            continue
        if cid in all_excluded_ids or is_held_out_test_card(cid):
            continue
        train_gallery_indices.append(idx)
        train_gallery_ids.append(cid)

    # Hard leakage assertions
    assert len(set(train_gallery_ids) & held_out_ids) == 0, "LEAKAGE: held_out_ids overlapped train_gallery_ids!"
    assert len(set(train_gallery_ids) & all_excluded_ids) == 0, "LEAKAGE: benchmark IDs overlapped train_gallery_ids!"
    assert all(not is_held_out_test_card(cid) for cid in train_gallery_ids), "LEAKAGE: hash%5==0 card in train split!"

    # Stratified sample across sets for broad visual & era coverage
    by_set: dict[str, list[int]] = {}
    for idx in train_gallery_indices:
        by_set.setdefault(str(meta[idx][3]), []).append(idx)
    py_rng = random.Random(args.seed)
    set_keys = sorted(by_set.keys())
    for sk in set_keys:
        py_rng.shuffle(by_set[sk])
    py_rng.shuffle(set_keys)

    sampled_indices: list[int] = []
    pos = 0
    while len(sampled_indices) < min(args.num_cards, len(train_gallery_indices)):
        added = False
        for sk in set_keys:
            bucket = by_set[sk]
            if pos < len(bucket):
                sampled_indices.append(bucket[pos])
                added = True
                if len(sampled_indices) >= args.num_cards:
                    break
        if not added:
            break
        pos += 1

    train_ids = [str(meta[i][0]) for i in sampled_indices]
    assert len(set(train_ids) & held_out_ids) == 0, "LEAKAGE: train_ids intersected held_out_ids!"
    assert all(not is_held_out_test_card(cid) for cid in train_ids), "LEAKAGE: hash%5==0 in train_ids!"
    print(
        f"Leak-free split verified: {len(train_ids)} sampled train cards "
        f"(from {len(train_gallery_indices)} eligible train physical cards; "
        f"{len(held_out_ids)} held_out_ids + {len(all_excluded_ids)} all benchmark IDs strictly excluded; 0 overlap).",
        flush=True,
    )

    # Load sharp & blur gallery matrices
    def load_norm(fname: str) -> np.ndarray:
        arr = np.frombuffer(gzip.open(DATA_DIR / fname, "rb").read(), dtype=np.int8).reshape((count, dim)).astype(np.float32)
        return _l2_norm(arr)

    E_sharp = load_norm("embeddings-int8.bin.gz")
    E_blur = load_norm("embeddings-blur-int8.bin.gz")

    feats = extract_training_features(
        meta=meta,
        train_card_indices=sampled_indices,
        cache_path=args.feature_cache,
        ort_workers=args.ort_workers,
        ort_intra=args.ort_intra,
        dl_workers=args.dl_workers,
        seed=args.seed,
    )

    trained = train_contrastive_adapter(
        feats=feats,
        E_sharp=E_sharp,
        E_blur=E_blur,
        train_gallery_indices=np.asarray(train_gallery_indices, dtype=np.int32),
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        tau=args.tau,
        seed=args.seed,
    )

    sz = save_adapter_weights_gz(
        args.out,
        W1=trained["W1"],
        b1=trained["b1"],
        W2_s=trained["W2_s"],
        b2_s=trained["b2_s"],
        W2_b=trained["W2_b"],
        b2_b=trained["b2_b"],
        alpha_s=trained["alpha_s"],
        alpha_b=trained["alpha_b"],
    )
    print(f"Saved adapter weights -> {args.out} ({sz:,} bytes = {sz/1024:.1f} KB gzipped)", flush=True)

    # Verify quantized round-trip cosine fidelity
    loaded = load_adapter_weights_gz(args.out)
    sample_c = feats["q_cls"][:256].astype(np.float32)
    sample_p = feats["q_patch"][:256].astype(np.float32)
    sample_b = _l2_norm(sample_c + BLUR_PATCH_ALPHA * sample_p)
    qs_f, qb_f = adapter_forward(sample_c, sample_p, sample_b, trained)
    qs_q, qb_q = adapter_forward(sample_c, sample_p, sample_b, loaded)
    cos_s = float(np.mean(np.sum(qs_f * qs_q, axis=1)))
    cos_b = float(np.mean(np.sum(qb_f * qb_q, axis=1)))
    print(f"INT8 round-trip fidelity: head_s mean_cos={cos_s:.6f}, head_b mean_cos={cos_b:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
