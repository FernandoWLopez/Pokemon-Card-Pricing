#!/usr/bin/env python3
"""Build PokéVault V7 DINOv3 ViT-S+/16 (q4) Multi-Domain Index (Sharp + 3view_balanced).

Streams all 21,453 physical English card images strictly in RAM (ZERO raw image disk
cache), encodes exact DINOv3 ViT-S+/16 q4 embeddings matching the Chrome WASM probe
bit-for-bit, stages artifacts into `v7_staging/`, and runs a raw zero-adapter full-catalog
evaluation on `real_wild_all` (256) and `webcam_blur_gauntlet` (100).

Strict file ownership:
  - Model cache: `ml/.cache/dinov3-vits16plus-q4/` (`onnx/model_q4.onnx` + `onnx/model_q4.onnx_data`)
  - Staging out: `C:\\Users\\ferna\\.gemini\\antigravity\\brain\\ff4f930c-32fe-4cf3-8576-4d70c9d57f5e\\scratch\\v7_staging\\`
  - Never overwrites `docs/data/*` directly.
  - Never touches `ml/.cache/dinov2-small/`.

Model & preprocessing contract (verified cls_cos=1.000000, patch_cos=1.000000 in Chrome WASM):
  - Repo: `onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX`
  - Files: `onnx/model_q4.onnx` (162,791 B) + `onnx/model_q4.onnx_data` (19,181,568 B)
  - Input: `pixel_values` Float32 `(N, 3, 224, 224)`, resized via `PIL.Image.Resampling.BILINEAR`,
           ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
  - Output: `last_hidden_state` `[N, 201, 384]` (`patchTokenStart = 5`: 1 CLS + 4 registers + 196 patches).

Prototypes (384-D int8 unit-norm, scale=127.0):
  1. `embeddings-int8.bin.gz` (sharp):
       `L2Norm(CLS_sharp)`
  2. `embeddings-blur-int8.bin.gz` (`3view_balanced`):
       Mean across 3 deterministic views (`mild_blur`, `webcam_84x117_blur_r3.2`, `motion_glare_tilt`) of
       `L2Norm(L2Norm(CLS_v) + 0.60 * L2Norm(PatchMean_v))`, then L2-normalized and quantized int8@127.

Usage:
    python scripts/build_v7_dinov3_index.py --verify-only
    python scripts/build_v7_dinov3_index.py --resume
    python scripts/build_v7_dinov3_index.py --eval-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gc
import gzip
import io
import json
import math
import os
import queue
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import requests
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from requests.adapters import HTTPAdapter

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.enhance import enhance_for_recognition, measure_image_quality  # noqa: E402
from ml.quad_detector import detect_cards  # noqa: E402

DATA_DIR = ROOT_DIR / "docs" / "data"
BENCH_DIR = ROOT_DIR / "benchmarks"
MODEL_CACHE_DIR = ROOT_DIR / "ml" / ".cache" / "dinov3-vits16plus-q4"
DEFAULT_STAGING_DIR = Path(
    r"C:\Users\ferna\.gemini\antigravity\brain\ff4f930c-32fe-4cf3-8576-4d70c9d57f5e\scratch\v7_staging"
)
WASM_PROBE_PATH = Path(
    r"C:\Users\ferna\.gemini\antigravity\brain\ff4f930c-32fe-4cf3-8576-4d70c9d57f5e\scratch\dinov3_wasm_probe.json"
)

# Model constants (bit-for-bit match with Chrome WASM probe)
INDEX_VERSION = "3.0.0"
MODEL_ID = "onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX"
ONNX_VARIANT = "onnx/model_q4.onnx"
EXTERNAL_DATA = "onnx/model_q4.onnx_data"
EXPECTED_MODEL_FILES: tuple[tuple[str, int | None], ...] = (
    ("onnx/model_q4.onnx", 162791),
    ("onnx/model_q4.onnx_data", 19181568),
    ("config.json", None),
    ("preprocessor_config.json", None),
)
EMBED_DIM = 384
PATCH_TOKEN_START = 5
EXPECTED_NUM_TOKENS = 201  # 1 CLS + 4 register tokens + 196 patch tokens (14x14)
INPUT_SIZE = 224
QUANT_SCALE = 127.0
BLUR_PATCH_ALPHA = 0.60

# Canonical card dimensions matching ml/phash.py & scripts/build_v6_catalog.py
CANONICAL_W = 245
CANONICAL_H = 342
BLUR_DOWNSAMPLE_SIZE = (84, 117)
BLUR_GAUSSIAN_RADIUS = 3.2

# ImageNet normalization constants
_IMAGENET_MEAN_HWC = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
_IMAGENET_STD_HWC = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)

# Precomputed pixel coordinate grids for deterministic diagonal glare view
_YY_F32, _XX_F32 = np.mgrid[0:CANONICAL_H, 0:CANONICAL_W].astype(np.float32)

# Direct image extension check (CardCorpus .avif or direct .webp/.png/.jpg)
_DIRECT_IMG_EXT_RE = re.compile(r"\.(?:webp|png|jpe?g|avif)$", re.IGNORECASE)

USER_AGENT = "PokeVaultV7DINOv3IndexBuilder/3.0 (+https://github.com/pokemon-card-scanner)"
MIN_C_FREE_GB = 10.0
MAX_DOCS_DATA_BYTES = int(19.5 * 1024 * 1024)  # 20,447,232 bytes

BLUR_VIEWS_3VIEW = ("mild_blur", "webcam_r3.2", "motion_glare_tilt")

# Matches benchmarks/evaluate_v2.py definitions for transparent bucket breakdown
BLURRY_HARD_TAGS = {
    "blurry",
    "low_res",
    "dark",
    "motion_blur",
    "defocus",
    "out_of_focus",
    "webcam",
}
GAUNTLET_SUB_BUCKETS = (
    "webcam_320p",
    "defocus_r4",
    "defocus_r6",
    "motion_blur",
    "bad_framing_glare",
    "look_alike_blur",
)


# ---------------------------------------------------------------------------
# Disk & HTTP helpers
# ---------------------------------------------------------------------------

def get_c_free_gb() -> float:
    return shutil.disk_usage("C:\\").free / float(1024**3)


def assert_disk_guardrail(stage: str) -> float:
    free_gb = get_c_free_gb()
    if free_gb < MIN_C_FREE_GB:
        raise RuntimeError(
            f"DISK GUARDRAIL TRIGGERED at {stage}: C: free={free_gb:.3f} GB < {MIN_C_FREE_GB:.1f} GB!"
        )
    return free_gb


def make_http_session(pool_size: int = 32) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": USER_AGENT})
    return s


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


# ---------------------------------------------------------------------------
# Model cache management & ORT session helpers
# ---------------------------------------------------------------------------

def ensure_dinov3_model(model_dir: Path = MODEL_CACHE_DIR) -> Path:
    """Ensure `onnx/model_q4.onnx` + `onnx/model_q4.onnx_data` (+ configs) exist in ml/.cache/dinov3-vits16plus-q4/."""
    (model_dir / "onnx").mkdir(parents=True, exist_ok=True)
    sess = make_http_session(pool_size=4)
    try:
        for rel, exp_size in EXPECTED_MODEL_FILES:
            dst = model_dir / rel
            if dst.is_file() and (exp_size is None or dst.stat().st_size == exp_size):
                continue
            url = f"https://huggingface.co/{MODEL_ID}/resolve/main/{rel}"
            print(f"[model] Downloading {url} -> {dst} ...", flush=True)
            t0 = time.perf_counter()
            with sess.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                tmp = dst.with_name(dst.name + ".tmp")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                os.replace(tmp, dst)
            sz = dst.stat().st_size
            if exp_size is not None and sz != exp_size:
                raise RuntimeError(f"Model file size mismatch for {rel}: got {sz:,} B, expected {exp_size:,} B")
            print(f"[model] Downloaded {rel}: {sz:,} B in {time.perf_counter() - t0:.2f}s", flush=True)
    finally:
        sess.close()

    onnx_path = model_dir / ONNX_VARIANT
    ext_path = model_dir / EXTERNAL_DATA
    assert onnx_path.stat().st_size == 162791, f"Unexpected {ONNX_VARIANT} size"
    assert ext_path.stat().st_size == 19181568, f"Unexpected {EXTERNAL_DATA} size"
    return onnx_path


def create_ort_sessions(model_path: Path, n_workers: int, intra_threads: int) -> list[ort.InferenceSession]:
    sessions: list[ort.InferenceSession] = []
    for _ in range(n_workers):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        sessions.append(sess)
    return sessions


# ---------------------------------------------------------------------------
# Exact DINOv3 preprocessing & 3view_balanced degradation recipe
# ---------------------------------------------------------------------------

def _l2_norm(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    norms = np.linalg.norm(x32, axis=-1, keepdims=True)
    return (x32 / np.maximum(norms, 1e-12)).astype(np.float32)


def _uint8_batch_to_dinov3_nchw(batch_u8: np.ndarray) -> np.ndarray:
    """Convert (B, 224, 224, 3) uint8 RGB -> ImageNet-normalized (B, 3, 224, 224) float32 NCHW."""
    f = batch_u8.astype(np.float32) * (1.0 / 255.0)
    f = (f - _IMAGENET_MEAN_HWC) / _IMAGENET_STD_HWC
    return np.ascontiguousarray(np.transpose(f, (0, 3, 1, 2)))


def _resize_224_bilinear_u8(im: Image.Image) -> np.ndarray:
    """Exact PIL.Image.Resampling.BILINEAR 224x224 resize matching Chrome WASM probe bit-for-bit."""
    return np.asarray(im.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)


def _motion_blur_rgb(im: Image.Image, length: int, angle_deg: float) -> Image.Image:
    """Exact directional linear motion blur from scripts/build_v6_catalog.py."""
    arr = np.asarray(im, dtype=np.float32)
    h, w, _ = arr.shape
    rad = math.radians(angle_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)
    half = (length - 1) * 0.5
    acc = np.zeros_like(arr)
    ys_base = np.arange(h)
    xs_base = np.arange(w)
    for k in range(length):
        t = k - half
        ox = int(round(t * dx))
        oy = int(round(t * dy))
        ys = np.clip(ys_base + oy, 0, h - 1)
        xs = np.clip(xs_base + ox, 0, w - 1)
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
    """Exact diagonal sleeve glare band from scripts/build_v6_catalog.py."""
    arr = np.asarray(im, dtype=np.float32)
    cx = cx_frac * CANONICAL_W
    cy = cy_frac * CANONICAL_H
    dist = (_XX_F32 - cx) * math.cos(angle_rad) + (_YY_F32 - cy) * math.sin(angle_rad)
    glare = np.exp(-((dist / width) ** 2)) * strength
    return Image.fromarray(np.clip(arr + glare[:, :, None], 0.0, 255.0).astype(np.uint8))


def make_proto_view(canon_rgb: Image.Image, view_name: str) -> Image.Image:
    """Exact deterministic `3view_balanced` prototype views from scripts/build_v6_catalog.py."""
    im = canon_rgb
    if im.size != (CANONICAL_W, CANONICAL_H):
        im = im.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)

    if view_name == "mild_blur":
        out = im.resize((126, 176), Image.Resampling.BILINEAR).resize(
            (CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR
        )
        return out.filter(ImageFilter.GaussianBlur(radius=1.3))

    if view_name == "webcam_r3.2":
        out = im.resize(BLUR_DOWNSAMPLE_SIZE, Image.Resampling.BILINEAR).resize(
            (CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR
        )
        return out.filter(ImageFilter.GaussianBlur(radius=BLUR_GAUSSIAN_RADIUS))

    if view_name == "motion_glare_tilt":
        pad_x = int(round(0.035 * CANONICAL_W))
        pad_y = int(round(0.035 * CANONICAL_H))
        canvas = Image.new("RGB", (CANONICAL_W + 2 * pad_x, CANONICAL_H + 2 * pad_y), (44, 42, 40))
        canvas.paste(im, (pad_x, pad_y))
        out = canvas.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
        out = out.rotate(-3.0, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(44, 42, 40))
        out = ImageEnhance.Contrast(out).enhance(0.88)
        out = _add_diagonal_glare(out, cx_frac=0.50, cy_frac=0.40, angle_rad=0.75, width=36.0, strength=64.0)
        return _motion_blur_rgb(out, length=7, angle_deg=18.0)

    raise ValueError(f"Unknown view_name: {view_name}")


def get_v7_blur_recipe_manifest() -> dict[str, Any]:
    return {
        "recipeName": "3view_balanced",
        "views": [
            {
                "name": "mild_blur",
                "canonicalSize": [CANONICAL_W, CANONICAL_H],
                "downsampleSize": [126, 176],
                "downsampleResample": "bilinear",
                "upsampleResample": "bilinear",
                "gaussianBlurRadius": 1.3,
            },
            {
                "name": "webcam_84x117_blur_r3.2",
                "canonicalSize": [CANONICAL_W, CANONICAL_H],
                "downsampleSize": list(BLUR_DOWNSAMPLE_SIZE),
                "downsampleResample": "bilinear",
                "upsampleResample": "bilinear",
                "gaussianBlurRadius": BLUR_GAUSSIAN_RADIUS,
            },
            {
                "name": "motion_glare_tilt",
                "canonicalSize": [CANONICAL_W, CANONICAL_H],
                "borderPadFraction": 0.035,
                "borderFillRgb": [44, 42, 40],
                "rotateDegrees": -3.0,
                "contrastFactor": 0.88,
                "glare": {
                    "cxFrac": 0.50,
                    "cyFrac": 0.40,
                    "angleRad": 0.75,
                    "width": 36.0,
                    "strength": 64.0,
                },
                "motionBlurLength": 7,
                "motionBlurAngleDeg": 18.0,
            },
        ],
        "clsTokenIndex": 0,
        "patchTokenStart": PATCH_TOKEN_START,
        "patchMeanAlpha": BLUR_PATCH_ALPHA,
        "resizeResample": "bilinear",
        "prototypeFormula": "L2Norm(mean_v(L2Norm(L2Norm(CLS_v) + patchMeanAlpha * L2Norm(PatchMean_v))))",
        "queryFormula": "L2Norm(L2Norm(CLS_query) + patchMeanAlpha * L2Norm(PatchMean_query))",
        "quantization": "int8_unit_norm_127",
        "quantScale": QUANT_SCALE,
    }


# ---------------------------------------------------------------------------
# RAM-only image fetching (handles both TCGdex base URLs & direct CardCorpus AVIF)
# ---------------------------------------------------------------------------

def resolve_fetch_urls(image_base: str) -> tuple[str, ...]:
    base = str(image_base or "").rstrip("/")
    if not base:
        return ()
    if _DIRECT_IMG_EXT_RE.search(base):
        return (base,)
    return (f"{base}/low.webp", f"{base}/high.webp")


def fetch_raw_image_bytes_in_ram(
    session: requests.Session,
    image_base: str,
    max_retries: int = 5,
    timeout: float = 20.0,
    backoff_base: float = 0.5,
) -> tuple[bytes | None, str | None, str | None]:
    """Download and decode-verify card image bytes strictly in RAM (zero disk writes)."""
    urls = resolve_fetch_urls(image_base)
    if not urls:
        return None, None, "empty_image_base"
    last_err = None
    for url in urls:
        for attempt in range(max_retries):
            try:
                resp = session.get(url, timeout=timeout)
                if resp.status_code == 200 and len(resp.content) > 256:
                    # Quick decode check so truncated/corrupt payloads retry immediately
                    with Image.open(io.BytesIO(resp.content)) as im:
                        im.load()
                    return resp.content, url, None
                if resp.status_code == 404:
                    last_err = f"404 {url}"
                    break
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code} {url}"
                    time.sleep(min(12.0, backoff_base * (2**attempt)))
                    continue
                last_err = f"HTTP {resp.status_code} {url}"
                time.sleep(min(6.0, backoff_base * (2**attempt)))
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(min(12.0, backoff_base * (2**attempt)))
    return None, None, last_err


def decode_card_views_u8(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode compressed WebP/AVIF bytes in RAM into 4 uint8 (224,224,3) BILINEAR views."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
    sharp_u8 = _resize_224_bilinear_u8(rgb)
    canon = (
        rgb.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
        if rgb.size != (CANONICAL_W, CANONICAL_H)
        else rgb
    )
    v0 = _resize_224_bilinear_u8(make_proto_view(canon, BLUR_VIEWS_3VIEW[0]))
    v1 = _resize_224_bilinear_u8(make_proto_view(canon, BLUR_VIEWS_3VIEW[1]))
    v2 = _resize_224_bilinear_u8(make_proto_view(canon, BLUR_VIEWS_3VIEW[2]))
    return sharp_u8, v0, v1, v2


# ---------------------------------------------------------------------------
# Parallel ORT inference & quantization
# ---------------------------------------------------------------------------

def infer_dinov3_parallel(
    sessions: list[ort.InferenceSession],
    views_u8: np.ndarray,
    batch_size: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Run parallel ORT inference on (N, 224, 224, 3) uint8 -> (cls_unit (N,384), patch_mean_unit (N,384))."""
    n = len(views_u8)
    if n == 0:
        empty = np.empty((0, EMBED_DIM), dtype=np.float32)
        return empty, empty

    n_workers = len(sessions)
    slices = [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]
    sess_pool: queue.SimpleQueue[ort.InferenceSession] = queue.SimpleQueue()
    for s in sessions:
        sess_pool.put(s)

    def _run_slice(bounds: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray]:
        start, end = bounds
        sess = sess_pool.get()
        try:
            x = _uint8_batch_to_dinov3_nchw(views_u8[start:end])
            out = sess.run(["last_hidden_state"], {"pixel_values": x})[0]  # (B, 201, 384)
            cls_v = _l2_norm(out[:, 0, :])
            pm_v = _l2_norm(out[:, PATCH_TOKEN_START:, :].mean(axis=1))
            return start, end, cls_v, pm_v
        finally:
            sess_pool.put(sess)

    cls_all = np.empty((n, EMBED_DIM), dtype=np.float32)
    pm_all = np.empty((n, EMBED_DIM), dtype=np.float32)
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        for start, end, c, p in ex.map(_run_slice, slices):
            cls_all[start:end] = c
            pm_all[start:end] = p
    return cls_all, pm_all


def quantize_unit_i8(vecs: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Quantize unit float32 (N, 384) -> int8@127; return (q_i8, cos_sum, cos_min)."""
    u = _l2_norm(vecs)
    q = np.clip(np.rint(u * QUANT_SCALE), -127, 127).astype(np.int8)
    dq = _l2_norm(q.astype(np.float32))
    sc = np.sum(u * dq, axis=1)
    return q, float(np.sum(sc)), float(np.min(sc))


# ---------------------------------------------------------------------------
# Pre-flight verification (model shape, batch parity, AVIF decode, throughput)
# ---------------------------------------------------------------------------

def run_preflight_checks(
    model_path: Path,
    ort_workers: int,
    ort_intra: int,
    batch_size: int,
    sample_count: int = 32,
) -> dict[str, Any]:
    """Verify model output shape [N, 201, 384], batch parity vs bs=1, 30th-c-030 AVIF, and throughput."""
    print("[preflight] Verifying DINOv3 q4 model, AVIF decode, and batch parity...", flush=True)
    probe_img_path = BENCH_DIR / "raw_photos" / "rw2_alx_01.jpg"
    with Image.open(probe_img_path) as im:
        base_u8 = _resize_224_bilinear_u8(im.convert("RGB"))

    rng = np.random.default_rng(20260701)
    test_u8 = np.stack(
        [
            base_u8
            if i == 0
            else np.clip(base_u8.astype(np.int16) + rng.integers(-8, 9, size=base_u8.shape), 0, 255).astype(np.uint8)
            for i in range(sample_count)
        ],
        axis=0,
    )

    # 1. Verify exact shape and batch parity (bs=1 vs bs=8,16,32)
    s0 = create_ort_sessions(model_path, n_workers=1, intra_threads=4)[0]
    x_all = _uint8_batch_to_dinov3_nchw(test_u8)
    out_b1 = np.concatenate(
        [s0.run(["last_hidden_state"], {"pixel_values": x_all[i : i + 1]})[0] for i in range(sample_count)],
        axis=0,
    )
    assert out_b1.shape == (sample_count, EXPECTED_NUM_TOKENS, EMBED_DIM), f"Unexpected output shape: {out_b1.shape}"
    cls_b1 = _l2_norm(out_b1[:, 0, :])
    pm_b1 = _l2_norm(out_b1[:, PATCH_TOKEN_START:, :].mean(axis=1))

    batch_parity: dict[str, Any] = {}
    for bs in (1, 8, 16, 32):
        outs = [
            s0.run(["last_hidden_state"], {"pixel_values": x_all[i : i + bs]})[0]
            for i in range(0, sample_count, bs)
        ]
        out_bn = np.concatenate(outs, axis=0)
        cls_bn = _l2_norm(out_bn[:, 0, :])
        pm_bn = _l2_norm(out_bn[:, PATCH_TOKEN_START:, :].mean(axis=1))
        batch_parity[f"bs_{bs}"] = {
            "minClsCos": round(float(np.min(np.sum(cls_b1 * cls_bn, axis=1))), 8),
            "minPatchCos": round(float(np.min(np.sum(pm_b1 * pm_bn, axis=1))), 8),
            "maxRawAbsDiff": float(np.max(np.abs(out_b1 - out_bn))),
        }
    del s0

    # 2. Verify live AVIF decode on 30th-c-030 (CardCorpus Gold Magikarp)
    http_sess = make_http_session(pool_size=4)
    avif_url = "https://img.cardcorpus.com/s1/480/5bccd6cad4bbba38e69439208b9fefd9.avif"
    raw_avif, _, avif_err = fetch_raw_image_bytes_in_ram(http_sess, avif_url, max_retries=3)
    http_sess.close()
    if raw_avif is None:
        raise RuntimeError(f"AVIF preflight failed on 30th-c-030 ({avif_url}): {avif_err}")
    with Image.open(io.BytesIO(raw_avif)) as aim:
        avif_size = list(aim.size)

    # 3. Benchmark chosen worker/thread/batch config on 64 passes
    bench_u8 = np.concatenate([test_u8, test_u8], axis=0)
    sessions = create_ort_sessions(model_path, n_workers=ort_workers, intra_threads=ort_intra)
    dummy = _uint8_batch_to_dinov3_nchw(bench_u8[:1])
    for s in sessions:
        s.run(["last_hidden_state"], {"pixel_values": dummy})
    t0 = time.perf_counter()
    infer_dinov3_parallel(sessions, bench_u8, batch_size=batch_size)
    dt_64 = time.perf_counter() - t0
    del sessions
    gc.collect()

    ms_per_img = dt_64 / len(bench_u8) * 1000.0
    est_min_full = (21453 * 4 * ms_per_img / 1000.0) / 60.0

    # Load Chrome WASM probe summary if present for audit provenance
    wasm_ref = None
    if WASM_PROBE_PATH.is_file():
        wp = json.loads(WASM_PROBE_PATH.read_text(encoding="utf-8"))
        cand = (wp.get("candidates") or {}).get("dinov3-vits16plus-q4") or {}
        wasm_ref = cand.get("summary")

    result = {
        "modelOutputShape": list(out_b1.shape),
        "patchTokenStart": PATCH_TOKEN_START,
        "resizeResample": "bilinear",
        "avifTest30thC030": {"ok": True, "url": avif_url, "size": avif_size, "bytes": len(raw_avif)},
        "batchParityVsBs1": batch_parity,
        "selectedOrtConfig": {
            "ortWorkers": ort_workers,
            "ortIntraThreads": ort_intra,
            "batchSize": batch_size,
            "bench64PassesSec": round(dt_64, 3),
            "msPerForwardPass": round(ms_per_img, 2),
            "estimatedFull85812PassesMin": round(est_min_full, 1),
        },
        "chromeWasmProbeRef": wasm_ref,
    }
    print(
        f"[preflight] OK! out={out_b1.shape} | 30th-c-030 AVIF={avif_size} | "
        f"bs16_vs_bs1 max_diff={batch_parity['bs_16']['maxRawAbsDiff']:.2e} | "
        f"config=({ort_workers}w x {ort_intra}t, bs={batch_size}): {ms_per_img:.2f} ms/pass "
        f"(ETA 85,812 passes = {est_min_full:.1f} min)",
        flush=True,
    )
    return result


# ---------------------------------------------------------------------------
# Full 21,453-card RAM-streaming V7 index build with compact --resume checkpoints
# ---------------------------------------------------------------------------

def build_v7_index(
    staging_dir: Path,
    ort_workers: int = 16,
    ort_intra: int = 1,
    batch_size: int = 1,
    dl_workers: int = 20,
    chunk_size: int = 1000,
    resume: bool = True,
    keep_checkpoints: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    c_free_before = assert_disk_guardrail("v7_build_start")
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Load exact 21,453 physical catalog & V2 manifest from docs/data/ (read-only!)
    old_manifest = json.loads((DATA_DIR / "index-manifest.json").read_text(encoding="utf-8"))
    meta: list[list[Any]] = json.loads(
        gzip.decompress((DATA_DIR / "cards-meta.json.gz").read_bytes()).decode("utf-8")
    )
    if limit is not None:
        meta = meta[:limit]
    total_cards = len(meta)
    assert limit is not None or total_cards == 21453, f"Expected 21453 cards in cards-meta.json.gz, got {total_cards}"

    model_path = ensure_dinov3_model()
    preflight = run_preflight_checks(
        model_path=model_path,
        ort_workers=ort_workers,
        ort_intra=ort_intra,
        batch_size=batch_size,
    )

    ckpt_dir = staging_dir / ("_ckpt_v7" if limit is None else "_ckpt_v7_test")
    if not resume and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    num_chunks = (total_cards + chunk_size - 1) // chunk_size
    pending_chunks: list[int] = []
    for ci in range(num_chunks):
        sh_f = ckpt_dir / f"chunk_{ci:03d}_sharp.npy"
        bl_f = ckpt_dir / f"chunk_{ci:03d}_blur.npy"
        st_f = ckpt_dir / f"chunk_{ci:03d}_stats.json"
        if resume and sh_f.is_file() and bl_f.is_file() and st_f.is_file():
            continue
        pending_chunks.append(ci)

    print(
        f"\n[build] V7 DINOv3 ViT-S+/16 q4 index build: {total_cards:,} cards across {num_chunks} chunks "
        f"({len(pending_chunks)} pending, {num_chunks - len(pending_chunks)} resumed from ckpt)\n"
        f"        Model:   {MODEL_ID} ({ONNX_VARIANT} + {EXTERNAL_DATA})\n"
        f"        Blur:    3view_balanced ({', '.join(BLUR_VIEWS_3VIEW)}), patchTokenStart={PATCH_TOKEN_START}, alpha={BLUR_PATCH_ALPHA}\n"
        f"        ORT:     {ort_workers} workers x {ort_intra} intra-threads, batch_size={batch_size} | dl_workers={dl_workers}\n"
        f"        Staging: {staging_dir} | C: free={c_free_before:.2f} GB",
        flush=True,
    )

    if pending_chunks:
        sessions = create_ort_sessions(model_path, n_workers=ort_workers, intra_threads=ort_intra)
        dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        for s in sessions:
            s.run(["last_hidden_state"], {"pixel_values": dummy})

        http_sess = make_http_session(pool_size=dl_workers + 8)
        io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=dl_workers)
        prep_pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 8))

        def _start_chunk_io(ci: int):
            start = ci * chunk_size
            end = min(start + chunk_size, total_cards)
            rows = meta[start:end]
            futs = [io_pool.submit(fetch_raw_image_bytes_in_ram, http_sess, r[6], 5, 20.0, 0.5) for r in rows]
            return ci, start, end, rows, futs

        # Kick off chunk 0 I/O immediately
        next_io = _start_chunk_io(pending_chunks[0])
        t_inf_loop0 = time.perf_counter()
        cards_done_this_run = 0
        cards_target_this_run = sum(
            min((ci + 1) * chunk_size, total_cards) - ci * chunk_size for ci in pending_chunks
        )

        try:
            for pos, ci in enumerate(pending_chunks):
                t_c0 = time.perf_counter()
                assert_disk_guardrail(f"v7_chunk_{ci:03d}")
                _, start, end, rows, futs = next_io
                n_chunk = len(rows)

                # Collect raw bytes for this chunk
                raw_list: list[bytes | None] = [None] * n_chunk
                url_sources_chunk: Counter[str] = Counter()
                retry_indices: list[tuple[int, str]] = []
                for li, fut in enumerate(futs):
                    raw_b, used_url, err = fut.result()
                    if raw_b is not None:
                        raw_list[li] = raw_b
                        if used_url and "img.cardcorpus.com" in used_url:
                            url_sources_chunk["cardcorpus_avif"] += 1
                        elif used_url and "/high.webp" in used_url:
                            url_sources_chunk["tcgdex_high_webp"] += 1
                        else:
                            url_sources_chunk["tcgdex_low_webp"] += 1
                    else:
                        retry_indices.append((li, err or "unknown"))

                # Patient second-pass retry for any transient failures in this chunk
                still_failed: list[dict[str, Any]] = []
                if retry_indices:
                    print(
                        f"  [Chunk {ci + 1:02d}/{num_chunks}] Retrying {len(retry_indices)} transient download(s) patiently...",
                        flush=True,
                    )
                    retry_sess = make_http_session(pool_size=8)
                    for li, first_err in retry_indices:
                        row = rows[li]
                        raw_b, used_url, err2 = fetch_raw_image_bytes_in_ram(
                            retry_sess, row[6], max_retries=6, timeout=35.0, backoff_base=1.5
                        )
                        if raw_b is not None:
                            raw_list[li] = raw_b
                            if used_url and "img.cardcorpus.com" in used_url:
                                url_sources_chunk["cardcorpus_avif_retried"] += 1
                            elif used_url and "/high.webp" in used_url:
                                url_sources_chunk["tcgdex_high_webp_retried"] += 1
                            else:
                                url_sources_chunk["tcgdex_low_webp_retried"] += 1
                        else:
                            still_failed.append(
                                {
                                    "index": start + li,
                                    "id": row[0],
                                    "url": row[6],
                                    "firstError": first_err,
                                    "retryError": err2,
                                }
                            )
                    retry_sess.close()

                if still_failed:
                    raise RuntimeError(
                        f"Chunk {ci} had {len(still_failed)} unrecoverable image download failure(s): "
                        f"{still_failed[:5]}"
                    )

                t_io_done = time.perf_counter()

                # Pipeline next chunk HTTP I/O (compressed bytes only -> ~30 MB RAM, ~0% CPU) while we encode this chunk!
                if pos + 1 < len(pending_chunks):
                    next_io = _start_chunk_io(pending_chunks[pos + 1])

                # Decode & build 4 uint8 views in parallel across CPU cores (~1.5s for 1,000 cards)
                decoded = list(prep_pool.map(decode_card_views_u8, raw_list))
                del raw_list
                sharp_u8 = np.stack([d[0] for d in decoded], axis=0)
                v0_u8 = np.stack([d[1] for d in decoded], axis=0)
                v1_u8 = np.stack([d[2] for d in decoded], axis=0)
                v2_u8 = np.stack([d[3] for d in decoded], axis=0)
                del decoded
                t_prep_done = time.perf_counter()

                # 1. Sharp pass -> L2Norm(CLS_sharp)
                cls_s, _ = infer_dinov3_parallel(sessions, sharp_u8, batch_size=batch_size)
                del sharp_u8
                q_s, sh_cos_sum, sh_cos_min = quantize_unit_i8(cls_s)
                del cls_s

                # 2. 3view_balanced blur passes -> mean_v(L2Norm(CLS_v + 0.60 * PatchMean_v))
                proto_acc = np.zeros((n_chunk, EMBED_DIM), dtype=np.float32)
                for v_arr in (v0_u8, v1_u8, v2_u8):
                    cls_v, pm_v = infer_dinov3_parallel(sessions, v_arr, batch_size=batch_size)
                    proto_acc += _l2_norm(cls_v + BLUR_PATCH_ALPHA * pm_v)
                del v0_u8, v1_u8, v2_u8
                proto_b = _l2_norm(proto_acc * (1.0 / 3.0))
                q_b, bl_cos_sum, bl_cos_min = quantize_unit_i8(proto_b)
                del proto_acc, proto_b

                # Atomic compact .npy checkpoint (768 KB total per 1,000 cards!)
                sh_tmp = ckpt_dir / f"chunk_{ci:03d}_sharp.tmp.npy"
                bl_tmp = ckpt_dir / f"chunk_{ci:03d}_blur.tmp.npy"
                st_tmp = ckpt_dir / f"chunk_{ci:03d}_stats.tmp.json"
                np.save(sh_tmp, q_s)
                os.replace(sh_tmp, ckpt_dir / f"chunk_{ci:03d}_sharp.npy")
                np.save(bl_tmp, q_b)
                os.replace(bl_tmp, ckpt_dir / f"chunk_{ci:03d}_blur.npy")
                st_payload = {
                    "chunkIndex": ci,
                    "start": start,
                    "end": end,
                    "count": n_chunk,
                    "sharpCosSum": sh_cos_sum,
                    "sharpCosMin": sh_cos_min,
                    "blurCosSum": bl_cos_sum,
                    "blurCosMin": bl_cos_min,
                    "urlSources": dict(url_sources_chunk),
                    "retryCount": len(retry_indices),
                }
                st_tmp.write_text(json.dumps(st_payload), encoding="utf-8")
                os.replace(st_tmp, ckpt_dir / f"chunk_{ci:03d}_stats.json")

                cards_done_this_run += n_chunk
                dt_chunk = time.perf_counter() - t_c0
                dt_io = t_io_done - t_c0
                dt_prep = t_prep_done - t_io_done
                dt_ort = time.perf_counter() - t_prep_done
                elapsed_run = time.perf_counter() - t_inf_loop0
                rate = cards_done_this_run / max(elapsed_run, 1e-6)
                rem_cards = max(0, cards_target_this_run - cards_done_this_run)
                eta_min = (rem_cards / max(rate, 1e-6)) / 60.0
                ms_per_pass = (dt_ort / (n_chunk * 4)) * 1000.0
                print(
                    f"  [Chunk {ci + 1:02d}/{num_chunks}] {end:5d}/{total_cards} | "
                    f"tot={dt_chunk:5.1f}s (io={dt_io:4.1f}s prep={dt_prep:3.1f}s ort={dt_ort:5.1f}s, {ms_per_pass:4.1f}ms/p) | "
                    f"qCos(s/b)={sh_cos_sum/n_chunk:.5f}/{bl_cos_sum/n_chunk:.5f} | "
                    f"el={elapsed_run/60:4.1f}m ETA={eta_min:4.1f}m | C:free={get_c_free_gb():.2f}GB",
                    flush=True,
                )
        finally:
            io_pool.shutdown(wait=True)
            prep_pool.shutdown(wait=True)
            http_sess.close()
            sessions.clear()
            gc.collect()

    # Assemble all chunks in exact order 0..total_cards-1
    print("\n[assemble] Assembling and verifying V7 gzipped embeddings...", flush=True)
    sharp_parts: list[np.ndarray] = []
    blur_parts: list[np.ndarray] = []
    tot_sh_sum, tot_sh_min = 0.0, 1.0
    tot_bl_sum, tot_bl_min = 0.0, 1.0
    tot_url_sources: Counter[str] = Counter()
    tot_retries = 0
    cursor = 0

    for ci in range(num_chunks):
        st = json.loads((ckpt_dir / f"chunk_{ci:03d}_stats.json").read_text(encoding="utf-8"))
        qs = np.load(ckpt_dir / f"chunk_{ci:03d}_sharp.npy")
        qb = np.load(ckpt_dir / f"chunk_{ci:03d}_blur.npy")
        assert int(st["start"]) == cursor, f"Chunk {ci} start mismatch: {st['start']} != {cursor}"
        assert len(qs) == len(qb) == int(st["count"]), f"Chunk {ci} row mismatch!"
        cursor += int(st["count"])
        sharp_parts.append(qs)
        blur_parts.append(qb)
        tot_sh_sum += float(st["sharpCosSum"])
        tot_sh_min = min(tot_sh_min, float(st["sharpCosMin"]))
        tot_bl_sum += float(st["blurCosSum"])
        tot_bl_min = min(tot_bl_min, float(st["blurCosMin"]))
        tot_url_sources.update(st.get("urlSources") or {})
        tot_retries += int(st.get("retryCount", 0))

    assert cursor == total_cards, f"Total assembled cards {cursor} != {total_cards}"
    final_sharp = np.ascontiguousarray(np.concatenate(sharp_parts, axis=0), dtype=np.int8)
    final_blur = np.ascontiguousarray(np.concatenate(blur_parts, axis=0), dtype=np.int8)
    del sharp_parts, blur_parts

    assert final_sharp.shape == (total_cards, EMBED_DIM)
    assert final_blur.shape == (total_cards, EMBED_DIM)

    # Write final gzipped artifacts atomically
    emb_sharp_path = staging_dir / "embeddings-int8.bin.gz"
    emb_blur_path = staging_dir / "embeddings-blur-int8.bin.gz"
    emb_sharp_gz = _atomic_write_gzip(emb_sharp_path, final_sharp.tobytes(), compresslevel=9)
    emb_blur_gz = _atomic_write_gzip(emb_blur_path, final_blur.tobytes(), compresslevel=9)

    # Read-back verification of both final .bin.gz files BEFORE deleting checkpoints!
    def _verify_gz_unit_i8(path: Path) -> dict[str, float]:
        raw = gzip.decompress(path.read_bytes())
        assert len(raw) == total_cards * EMBED_DIM, f"{path.name}: len {len(raw)} != {total_cards * EMBED_DIM}"
        arr = np.frombuffer(raw, dtype=np.int8).reshape(total_cards, EMBED_DIM)
        norms = np.linalg.norm(arr.astype(np.float32) / QUANT_SCALE, axis=1)
        assert np.isfinite(norms).all(), f"{path.name}: non-finite values!"
        assert float(norms.min()) > 0.75 and float(norms.max()) < 1.25, f"{path.name}: norm out of range!"
        return {
            "medianNorm": round(float(np.median(norms)), 4),
            "minNorm": round(float(norms.min()), 4),
            "maxNorm": round(float(norms.max()), 4),
        }

    sharp_norm_stats = _verify_gz_unit_i8(emb_sharp_path)
    blur_norm_stats = _verify_gz_unit_i8(emb_blur_path)

    # Clean up temporary checkpoint .npy files now that final .bin.gz files are verified!
    if not keep_checkpoints and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
        assert not ckpt_dir.exists(), f"Failed to clean up checkpoint dir {ckpt_dir}"
        print(f"[assemble] Verified final .bin.gz files and cleaned up {ckpt_dir}.", flush=True)

    # Build V3.0.0 index-manifest.json
    old_qp = old_manifest.get("quantParity") or {}
    sizes_bytes = {
        "meta": (DATA_DIR / "cards-meta.json.gz").stat().st_size,
        "embeddings": emb_sharp_gz,
        "embeddingsBlur": emb_blur_gz,
        "spatialLayout": (DATA_DIR / "spatial-layout-int8.bin.gz").stat().st_size,
        "phash": (DATA_DIR / "phash-index.bin.gz").stat().st_size,
        "numberReader": (DATA_DIR / "number-reader-i8.onnx.gz").stat().st_size,
        "cardFinishes": (DATA_DIR / "card-finishes.bin.gz").stat().st_size,
    }
    manifest = {
        "version": INDEX_VERSION,
        "modelId": MODEL_ID,
        "onnxVariant": ONNX_VARIANT,
        "externalData": EXTERNAL_DATA,
        "dim": EMBED_DIM,
        "patchTokenStart": PATCH_TOKEN_START,
        "resizeResample": "bilinear",
        "count": total_cards,
        "createdAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quantization": "int8_unit_norm_127",
        "quantScale": QUANT_SCALE,
        "phashBytesPerCard": int(old_manifest.get("phashBytesPerCard", 28)),
        "blurRecipe": get_v7_blur_recipe_manifest(),
        "spatialConfig": old_manifest["spatialConfig"],
        "quantParity": {
            "sharpSelfCosMean": round(tot_sh_sum / total_cards, 6),
            "sharpSelfCosMin": round(tot_sh_min, 6),
            "blurSelfCosMean": round(tot_bl_sum / total_cards, 6),
            "blurSelfCosMin": round(tot_bl_min, 6),
            "spatialSelfCosMean": float(old_qp.get("spatialSelfCosMean", 0.999058)),
            "spatialSelfCosMin": float(old_qp.get("spatialSelfCosMin", 0.998854)),
        },
        "files": {
            "meta": "data/cards-meta.json.gz",
            "embeddings": "data/embeddings-int8.bin.gz",
            "embeddingsBlur": "data/embeddings-blur-int8.bin.gz",
            "spatialLayout": "data/spatial-layout-int8.bin.gz",
            "phash": "data/phash-index.bin.gz",
            "numberReader": "data/number-reader-i8.onnx.gz",
            "cardFinishes": "data/card-finishes.bin.gz",
        },
        "sizesBytes": sizes_bytes,
    }
    manifest_bytes = _atomic_write_json(staging_dir / "index-manifest.json", manifest)

    # Size budget audit (projected docs/data/ total <= 19.5 MiB)
    staged_bytes = {
        "embeddings-int8.bin.gz": emb_sharp_gz,
        "embeddings-blur-int8.bin.gz": emb_blur_gz,
        "index-manifest.json": manifest_bytes,
    }
    unchanged_files = [
        "cards-meta.json.gz",
        "spatial-layout-int8.bin.gz",
        "phash-index.bin.gz",
        "card-finishes.bin.gz",
        "number-reader-i8.onnx.gz",
        "adapter-weights.bin.gz",
        "tcgcsv-fallback.json.gz",
        "benchmark-summary.json",
    ]
    unchanged_bytes = {f: (DATA_DIR / f).stat().st_size for f in unchanged_files if (DATA_DIR / f).is_file()}
    projected_total_bytes = sum(staged_bytes.values()) + sum(unchanged_bytes.values())
    projected_total_mib = projected_total_bytes / (1024 * 1024)

    # Magikarp Gold (30th-c-030) vs Silver (sv02-203) sanity separation check
    id_to_idx = {str(r[0]): i for i, r in enumerate(meta)}
    magikarp_check: dict[str, Any] = {}
    if "30th-c-030" in id_to_idx and "sv02-203" in id_to_idx:
        ig = id_to_idx["30th-c-030"]
        isv = id_to_idx["sv02-203"]
        gs = _l2_norm(final_sharp[ig].astype(np.float32))
        ss = _l2_norm(final_sharp[isv].astype(np.float32))
        gb = _l2_norm(final_blur[ig].astype(np.float32))
        sb = _l2_norm(final_blur[isv].astype(np.float32))
        magikarp_check = {
            "goldId": "30th-c-030",
            "silverId": "sv02-203",
            "sharpCosGoldVsSilver": round(float(np.dot(gs, ss)), 4),
            "blurCosGoldVsSilver": round(float(np.dot(gb, sb)), 4),
        }

    elapsed_build = time.perf_counter() - t_start
    c_free_after_build = get_c_free_gb()

    print(
        f"\n[build] DONE in {elapsed_build / 60.0:.2f} min! Encoded {total_cards:,}/{total_cards:,} cards (0 failures).\n"
        f"        embeddings-int8.bin.gz:      {emb_sharp_gz:,} B ({emb_sharp_gz / 1048576:.3f} MiB) | "
        f"qCos mean={manifest['quantParity']['sharpSelfCosMean']:.6f} min={manifest['quantParity']['sharpSelfCosMin']:.6f}\n"
        f"        embeddings-blur-int8.bin.gz: {emb_blur_gz:,} B ({emb_blur_gz / 1048576:.3f} MiB) | "
        f"qCos mean={manifest['quantParity']['blurSelfCosMean']:.6f} min={manifest['quantParity']['blurSelfCosMin']:.6f}\n"
        f"        Projected docs/data/:        {projected_total_mib:.3f} MiB / 19.500 MiB "
        f"(headroom={19.5 - projected_total_mib:.3f} MiB)\n"
        f"        C: free: {c_free_before:.3f} GB -> {c_free_after_build:.3f} GB",
        flush=True,
    )

    return {
        "schemaVersion": "v7-dinov3-index-report-1.0",
        "builtAt": manifest["createdAt"],
        "model": {
            "modelId": MODEL_ID,
            "onnxVariant": ONNX_VARIANT,
            "externalData": EXTERNAL_DATA,
            "cacheDir": str(MODEL_CACHE_DIR),
            "totalModelBytes": 162791 + 19181568,
            "totalModelMB": round((162791 + 19181568) / 1e6, 2),
            "dim": EMBED_DIM,
            "patchTokenStart": PATCH_TOKEN_START,
            "resizeResample": "bilinear",
        },
        "preflight": preflight,
        "buildStats": {
            "totalTarget": total_cards,
            "totalEncoded": total_cards,
            "failures": 0,
            "transientRetriesSucceeded": tot_retries,
            "urlSources": dict(tot_url_sources),
            "elapsedSec": round(elapsed_build, 1),
            "elapsedMin": round(elapsed_build / 60.0, 2),
            "ortWorkers": ort_workers,
            "ortIntraThreads": ort_intra,
            "batchSize": batch_size,
            "dlWorkers": dl_workers,
            "chunkSize": chunk_size,
        },
        "binaryVerification": {
            "manifestVersion": manifest["version"],
            "sharpNorms": sharp_norm_stats,
            "blurNorms": blur_norm_stats,
            "quantParity": manifest["quantParity"],
            "magikarpGoldVsSilver": magikarp_check,
            "checkpointsCleaned": not ckpt_dir.exists(),
        },
        "sizeAudit": {
            "stagedFilesBytes": staged_bytes,
            "unchangedDocsDataBytes": unchanged_bytes,
            "projectedDocsDataTotalBytes": projected_total_bytes,
            "projectedDocsDataTotalMiB": round(projected_total_mib, 3),
            "capMiB": 19.5,
            "headroomMiB": round(19.5 - projected_total_mib, 3),
            "withinCap": projected_total_bytes <= MAX_DOCS_DATA_BYTES,
        },
        "diskAudit": {
            "cDriveFreeGbBefore": round(c_free_before, 3),
            "cDriveFreeGbAfterBuild": round(c_free_after_build, 3),
            "rawImageCacheWrittenToDisk": False,
            "dinov2SmallCacheUntouched": (ROOT_DIR / "ml" / ".cache" / "dinov2-small" / "onnx" / "model_quantized.onnx").is_file(),
        },
    }


# ---------------------------------------------------------------------------
# Raw Zero-Adapter Full-Catalog Evaluation (21,453 gallery):
#   real_wild_all (256) + webcam_blur_gauntlet (100)
#   comparing sharp vs 3view_balanced vs Dual-Max vs Dual-Z
# ---------------------------------------------------------------------------

def _zscore_rows(m: np.ndarray) -> np.ndarray:
    mu = m.mean(axis=1, keepdims=True)
    sd = np.maximum(m.std(axis=1, keepdims=True), 1e-6)
    return (m - mu) / sd


def _eval_sim_subset(
    sim: np.ndarray,
    gt_indices: list[int],
    subset_indices: list[int],
) -> dict[str, Any]:
    n = len(subset_indices)
    if n == 0:
        return {"n": 0, "top1_n": 0, "top1": 0.0, "top3_n": 0, "top3": 0.0, "top5_n": 0, "top5": 0.0, "mrr": 0.0, "gtCosMean": 0.0, "marginMean": 0.0}
    top1 = top3 = top5 = 0
    rr_sum = 0.0
    gt_sum = 0.0
    margin_sum = 0.0
    for qi in subset_indices:
        gi = gt_indices[qi]
        row = sim[qi]
        gt_val = float(row[gi])
        gt_sum += gt_val
        greater = int(np.sum(row > gt_val))
        earlier_tie = int(np.sum(row[:gi] == gt_val))
        rank = greater + earlier_tie + 1
        if rank == 1:
            top1 += 1
            # Margin over best non-GT card
            part2 = np.argpartition(row, -2)[-2:]
            other = part2[0] if int(part2[1]) == gi else part2[1]
            margin_sum += gt_val - float(row[other])
        else:
            margin_sum += gt_val - float(np.max(row))
        if rank <= 3:
            top3 += 1
        if rank <= 5:
            top5 += 1
        rr_sum += 1.0 / float(rank)
    return {
        "n": n,
        "top1_n": top1,
        "top1": round(100.0 * top1 / n, 2),
        "top3_n": top3,
        "top3": round(100.0 * top3 / n, 2),
        "top5_n": top5,
        "top5": round(100.0 * top5 / n, 2),
        "mrr": round(rr_sum / n, 4),
        "gtScoreMean": round(gt_sum / n, 4),
        "marginMean": round(margin_sum / n, 4),
    }


def _crop_benchmark_entry(entry: dict[str, Any]) -> tuple[Image.Image, float]:
    """Run canonical ml.quad_detector.detect_cards crop (exact match with evaluate_v2.py & backbone_bakeoff.py)."""
    img_path = ROOT_DIR / str(entry["path"])
    with Image.open(img_path) as raw:
        pil_img = ImageOps.exif_transpose(raw).convert("RGB")
    ring_aligned = bool(entry.get("ring_aligned", False))
    dets = detect_cards(pil_img, max_cards=1, assume_single_card=True, ring_aligned=ring_aligned)
    if dets and isinstance(dets[0].get("crop"), Image.Image):
        crop = dets[0]["crop"].convert("RGB")
    else:
        crop = pil_img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
    # Compute sharpness on canonical crop for sharpness-bucket diagnostics
    q_stats = measure_image_quality(crop)
    return crop, float(q_stats["sharpness"])


def run_raw_full_catalog_eval(
    staging_dir: Path,
    ort_workers: int = 16,
    ort_intra: int = 1,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Evaluate raw zero-adapter DINOv3 V7 index (ALL 21,453 cards) on real_wild_all (256) + webcam_blur_gauntlet (100)."""
    t0 = time.perf_counter()
    print("\n[eval] Loading full 21,453-card staged V7 DINOv3 index for raw zero-adapter evaluation...", flush=True)
    meta: list[list[Any]] = json.loads(
        gzip.decompress((DATA_DIR / "cards-meta.json.gz").read_bytes()).decode("utf-8")
    )
    count = len(meta)
    id_to_idx = {str(r[0]): i for i, r in enumerate(meta)}
    E_sharp = _l2_norm(
        np.frombuffer(
            gzip.decompress((staging_dir / "embeddings-int8.bin.gz").read_bytes()), dtype=np.int8
        )
        .reshape(count, EMBED_DIM)
        .astype(np.float32)
    )
    E_blur = _l2_norm(
        np.frombuffer(
            gzip.decompress((staging_dir / "embeddings-blur-int8.bin.gz").read_bytes()), dtype=np.int8
        )
        .reshape(count, EMBED_DIM)
        .astype(np.float32)
    )

    gt2 = json.loads((BENCH_DIR / "ground_truth_v2.json").read_text(encoding="utf-8"))
    rw_entries = [
        e for e in gt2
        if e.get("bucket") == "real_wild" and e.get("sub_bucket") == "single" and not e.get("excluded")
    ]
    gnt_entries = [
        e for e in gt2
        if e.get("bucket") == "webcam_blur_gauntlet" and not e.get("excluded")
    ]
    assert len(rw_entries) == 256, f"Expected 256 real_wild_all single entries, got {len(rw_entries)}"
    assert len(gnt_entries) == 100, f"Expected 100 webcam_blur_gauntlet entries, got {len(gnt_entries)}"

    all_entries = rw_entries + gnt_entries
    gt_indices = [id_to_idx[str(e["card_ids"][0])] for e in all_entries]

    # Crop all 356 queries once in RAM
    t_crop0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        crop_results = list(ex.map(_crop_benchmark_entry, all_entries))
    raw_crops = [c for c, _ in crop_results]
    crop_sharpness = np.array([sh for _, sh in crop_results], dtype=np.float32)
    enh_crops = [enhance_for_recognition(c) for c in raw_crops]
    print(f"[eval] Cropped {len(all_entries)} queries in {time.perf_counter() - t_crop0:.1f}s.", flush=True)

    # Encode raw crops & enhanced crops with exact DINOv3 q4 BILINEAR preprocessing
    model_path = ensure_dinov3_model()
    sessions = create_ort_sessions(model_path, n_workers=ort_workers, intra_threads=ort_intra)
    dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    for s in sessions:
        s.run(["last_hidden_state"], {"pixel_values": dummy})

    raw_u8 = np.stack([_resize_224_bilinear_u8(c) for c in raw_crops], axis=0)
    enh_u8 = np.stack([_resize_224_bilinear_u8(c) for c in enh_crops], axis=0)

    q_cls_raw, q_pm_raw = infer_dinov3_parallel(sessions, raw_u8, batch_size=batch_size)
    q_blur_raw = _l2_norm(q_cls_raw + BLUR_PATCH_ALPHA * q_pm_raw)

    q_cls_enh, q_pm_enh = infer_dinov3_parallel(sessions, enh_u8, batch_size=batch_size)
    q_blur_enh = _l2_norm(q_cls_enh + BLUR_PATCH_ALPHA * q_pm_enh)

    sessions.clear()
    gc.collect()

    # Build query splits matching evaluate_v2.py exactly
    rw_idxs = list(range(0, len(rw_entries)))
    gnt_idxs = list(range(len(rw_entries), len(all_entries)))

    rw_blurry_hard_idxs = [
        i for i in rw_idxs
        if (set(all_entries[i].get("tags") or []) & BLURRY_HARD_TAGS) or crop_sharpness[i] < 48.0
    ]
    rw_sharp_idxs = [i for i in rw_idxs if i not in set(rw_blurry_hard_idxs)]

    gnt_sub_splits = {
        sb: [i for i in gnt_idxs if all_entries[i].get("sub_bucket") == sb]
        for sb in GAUNTLET_SUB_BUCKETS
    }

    # Load R12 20 real_wild misses if available for continuity tracking
    r12_miss_idxs: list[int] = []
    r12_path = BENCH_DIR / "reports" / "v2_round_12.json"
    if r12_path.is_file():
        r12 = json.loads(r12_path.read_text(encoding="utf-8"))
        r12_ids = {
            f["image_id"]
            for f in r12.get("failures", [])
            if f.get("bucket") == "real_wild" and f.get("sub_bucket") == "single"
        }
        r12_miss_idxs = [i for i in rw_idxs if all_entries[i]["id"] in r12_ids]

    gnt_mb_05_idx = next((i for i in gnt_idxs if all_entries[i]["id"] == "gnt_mb_05"), None)

    def _evaluate_variant(q_cls: np.ndarray, q_blur: np.ndarray, tag: str) -> dict[str, Any]:
        sim_sharp = (q_cls @ E_sharp.T).astype(np.float32)
        sim_blur = (q_blur @ E_blur.T).astype(np.float32)
        sim_dual_max = np.maximum(sim_sharp, sim_blur)
        z_s = _zscore_rows(sim_sharp)
        z_b = _zscore_rows(sim_blur)
        sim_dual_z_max = np.maximum(z_s, z_b)
        sim_dual_z_mean = 0.5 * z_s + 0.5 * z_b

        modes = {
            "sharp": sim_sharp,
            "3view_balanced": sim_blur,
            "dual_max": sim_dual_max,
            "dual_z": sim_dual_z_max,
            "dual_z_mean": sim_dual_z_mean,
        }
        out_modes: dict[str, Any] = {}
        for mname, smat in modes.items():
            rec: dict[str, Any] = {
                "real_wild_all": _eval_sim_subset(smat, gt_indices, rw_idxs),
                "real_wild_sharp": _eval_sim_subset(smat, gt_indices, rw_sharp_idxs),
                "real_wild_blurry_hard": _eval_sim_subset(smat, gt_indices, rw_blurry_hard_idxs),
                "webcam_blur_gauntlet": _eval_sim_subset(smat, gt_indices, gnt_idxs),
                "gauntlet_sub_buckets": {
                    sb: _eval_sim_subset(smat, gt_indices, idxs) for sb, idxs in gnt_sub_splits.items()
                },
            }
            if r12_miss_idxs:
                rec["r12_20_misses"] = _eval_sim_subset(smat, gt_indices, r12_miss_idxs)
            if gnt_mb_05_idx is not None:
                row = smat[gnt_mb_05_idx]
                gi = gt_indices[gnt_mb_05_idx]
                gv = float(row[gi])
                rank = int(np.sum(row > gv)) + int(np.sum(row[:gi] == gv)) + 1
                top1_i = int(np.argmax(row))
                rec["gnt_mb_05"] = {
                    "rank": rank,
                    "hit1": rank == 1,
                    "gtId": meta[gi][0],
                    "top1Id": meta[top1_i][0],
                    "top1Name": meta[top1_i][1],
                }
            out_modes[mname] = rec

        print(
            f"[eval:{tag}] FULL 21,453 gallery (raw zero-adapter DINOv3 q4):\n"
            f"  real_wild_all (256):        sharp={out_modes['sharp']['real_wild_all']['top1']:.2f}% (T5 {out_modes['sharp']['real_wild_all']['top5']:.2f}%) | "
            f"3view={out_modes['3view_balanced']['real_wild_all']['top1']:.2f}% (T5 {out_modes['3view_balanced']['real_wild_all']['top5']:.2f}%) | "
            f"Dual-Z={out_modes['dual_z']['real_wild_all']['top1']:.2f}% (T5 {out_modes['dual_z']['real_wild_all']['top5']:.2f}%) | "
            f"Dual-Z-Mean={out_modes['dual_z_mean']['real_wild_all']['top1']:.2f}% (T5 {out_modes['dual_z_mean']['real_wild_all']['top5']:.2f}%)\n"
            f"  webcam_blur_gauntlet (100): sharp={out_modes['sharp']['webcam_blur_gauntlet']['top1']:.2f}% (T5 {out_modes['sharp']['webcam_blur_gauntlet']['top5']:.2f}%) | "
            f"3view={out_modes['3view_balanced']['webcam_blur_gauntlet']['top1']:.2f}% (T5 {out_modes['3view_balanced']['webcam_blur_gauntlet']['top5']:.2f}%) | "
            f"Dual-Z={out_modes['dual_z']['webcam_blur_gauntlet']['top1']:.2f}% (T5 {out_modes['dual_z']['webcam_blur_gauntlet']['top5']:.2f}%) | "
            f"Dual-Z-Mean={out_modes['dual_z_mean']['webcam_blur_gauntlet']['top1']:.2f}% (T5 {out_modes['dual_z_mean']['webcam_blur_gauntlet']['top5']:.2f}%)",
            flush=True,
        )
        return out_modes

    eval_report = {
        "galleryCount": count,
        "zeroAdapter": True,
        "elapsedSec": round(time.perf_counter() - t0, 1),
        "rawQuadCrop": _evaluate_variant(q_cls_raw, q_blur_raw, "raw_crop"),
        "enhancedQuadCrop": _evaluate_variant(q_cls_enh, q_blur_enh, "enhanced_crop"),
    }
    return eval_report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Build PokéVault V7 DINOv3 ViT-S+/16 q4 Multi-Domain Index")
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    parser.add_argument("--ort-workers", type=int, default=16)
    parser.add_argument("--ort-intra", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dl-workers", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from compact .npy checkpoints (default)")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Ignore any existing checkpoints and start fresh")
    parser.add_argument("--keep-checkpoints", action="store_true", help="Keep temporary _ckpt_v7 directory (for debugging only)")
    parser.add_argument("--verify-only", action="store_true", help="Run model/AVIF/batch-parity/throughput preflight only")
    parser.add_argument("--eval-only", action="store_true", help="Skip build and run raw zero-adapter eval on existing v7_staging/")
    parser.add_argument("--skip-eval", action="store_true", help="Skip post-build raw zero-adapter evaluation")
    parser.add_argument("--limit", type=int, default=None, help="Optional card limit for smoke testing")
    args = parser.parse_args()

    if args.verify_only:
        model_path = ensure_dinov3_model()
        res = run_preflight_checks(
            model_path=model_path,
            ort_workers=args.ort_workers,
            ort_intra=args.ort_intra,
            batch_size=args.batch_size,
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0

    report_path = args.staging_dir / "build_v7_report.json"

    if args.eval_only:
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        report["rawZeroAdapterEval"] = run_raw_full_catalog_eval(
            staging_dir=args.staging_dir,
            ort_workers=args.ort_workers,
            ort_intra=args.ort_intra,
            batch_size=args.batch_size,
        )
        report["diskAudit"] = {
            **(report.get("diskAudit") or {}),
            "cDriveFreeGbAfterEval": round(get_c_free_gb(), 3),
        }
        _atomic_write_json(report_path, report)
        print(f"[eval] Updated {report_path}", flush=True)
        return 0

    report = build_v7_index(
        staging_dir=args.staging_dir,
        ort_workers=args.ort_workers,
        ort_intra=args.ort_intra,
        batch_size=args.batch_size,
        dl_workers=args.dl_workers,
        chunk_size=args.chunk_size,
        resume=args.resume,
        keep_checkpoints=args.keep_checkpoints,
        limit=args.limit,
    )

    if not args.skip_eval and args.limit is None:
        report["rawZeroAdapterEval"] = run_raw_full_catalog_eval(
            staging_dir=args.staging_dir,
            ort_workers=args.ort_workers,
            ort_intra=args.ort_intra,
            batch_size=args.batch_size,
        )
        report["diskAudit"]["cDriveFreeGbAfterEval"] = round(get_c_free_gb(), 3)

    _atomic_write_json(report_path, report)
    print(f"\n[done] Wrote full V7 report -> {report_path} (C: free = {get_c_free_gb():.3f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
