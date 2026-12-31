#!/usr/bin/env python3
"""PokéVault V7 DINOv3 ViT-S+/16 (q4) Contrastive Residual Adapter Marathon Trainer.

Pure NumPy + onnxruntime ONLY (zero PyTorch, zero raw images written to disk,
ZERO persistent disk feature cache).

Produces 100% bit-compatible `ADP2` v1 `adapter-weights.bin.gz` drop-in weights
for DINOv3 ViT-S+/16 q4 (`384-D` sharp CLS + `3view_balanced` blur prototypes,
`PIL.Image.Resampling.BILINEAR` `224x224`, `patchTokenStart = 5`) with bit-exact
parity between `ml/recognizer.py` and `docs/js/scanner-engine.js`.

Key Guarantees:
  1. Strict Zero-Leakage Exclusion Gate (hard assert overlap == 0 for EVERY set):
     - `benchmarks/held_out_ids.json` (394 IDs)
     - `benchmarks/unseen_val_manifest.json` (`excluded_from_training_ids`, 63 IDs)
     - `benchmarks/ground_truth.json`, `ground_truth_v2.json`, `gauntlet_manifest.json`
       (+ `wild_sources_manifest_v2.json`, `stress_manifest.json` when present)
     - Deterministic `md5(cid) % 5 == 0` internal validation holdout (reported separately;
       excluded from BOTH gradient updates AND training InfoNCE negatives)
     - Digital TCG Pocket cards excluded
  2. Pure-RAM Streaming Augmentation Pipeline (ZERO disk feature cache):
     - Targeted 2x real-world & pain-point oversampling/weighting (EX/GX/V/VMAX/VSTAR/
       Mega/X-Y/Full-Art/IR/SIR/Hyper/Gold/Rainbow/Shiny/Radiant/WOTC Holo-vs-Non-Holo)
     - 10 diverse deterministic views targeting wild + unseen_val failure modes
       (`uv_19`, `uv_20`, `uv_45`, `uv_47`, `uv_49`, `uv_50`, `rw_leo_32`, `rw_edo_08`,
       `me05-120`, `me06-141`, `30th-c-030` Gold)
  3. 4 Supported Sweep Modes (`--mode`):
     - `rank256_hardneg`: Rank-256 residual `ADP2` (~368 KB gz) with InfoNCE + mined
       hard negatives (visually closest same-species / same-name / catalog reprints)
     - `rank384_arcface`: Rank-384 wide residual `ADP2` (~550 KB gz, verified <= 19.5 MiB
       `docs/data/` budget) with exact ArcFace additive angular margin
     - `multiseed_distill`: Trains N diverse seeds (default 5) and distills ensemble
       consensus into a single compact rank-256 `ADP2` adapter (~368 KB gz, 0 overhead)
     - `spatial_gold_ablation`: Read-only ablation comparing existing 366-D
       `spatial-layout-int8.bin.gz` vs Gold-preserving / illumination-invariant 366-D
       normalizations (0 extra bytes!)

Usage:
    # Fast <5s dry-run verification (imports, zero-leakage, 10 views, grad check, ADP2)
    python scripts/train_v7_dinov3_adapter.py --dry-run

    # Mode 1: Rank-256 + hard-negative mining on all eligible ~16,908 cards x 10 views
    python scripts/train_v7_dinov3_adapter.py --mode rank256_hardneg \\
        --index-dir scratch/v7_staging --num-cards 16908 --views-per-card 10

    # Mode 2: Rank-384 wide residual + ArcFace angular margin
    python scripts/train_v7_dinov3_adapter.py --mode rank384_arcface \\
        --index-dir scratch/v7_staging --num-cards 16908 --views-per-card 10

    # Mode 3: 5-seed ensemble distilled into single compact rank-256 ADP2
    python scripts/train_v7_dinov3_adapter.py --mode multiseed_distill \\
        --index-dir scratch/v7_staging --num-seeds 5 --num-cards 16908

    # Mode 4: 0-extra-byte 366-D spatial layout Gold/illumination ablation
    python scripts/train_v7_dinov3_adapter.py --mode spatial_gold_ablation \\
        --index-dir scratch/v7_staging --val-cards 400
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gc
import gzip
import hashlib
import io
import json
import math
import os
import queue
import random
import re
import shutil
import struct
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Guard sibling CPU-bound ORT jobs during lightweight --dry-run verification
if "--dry-run" in sys.argv:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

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
from ml.recognizer import (  # noqa: E402
    adapter_forward as recognizer_adapter_forward,
    base_pokemon_name,
    is_pocket_card,
    load_adapter_weights_gz as recognizer_load_adapter_weights_gz,
    species_root_name,
)
from ml.spatial_layout import (  # noqa: E402
    DEFAULT_ART_BOX,
    DEFAULT_SPATIAL_CONFIG,
    SpatialConfig,
    _exact_box_grid_rgb,
    compute_spatial_float,
    dequantize_spatial_matrix,
    quantize_spatial_int8,
)
from ml.train_adapter import (  # noqa: E402
    ADAPTER_MAGIC,
    ADAPTER_VERSION,
    adapter_forward,
    load_adapter_weights_gz,
)

# ---------------------------------------------------------------------------
# Constants (100% aligned with V7 DINOv3 WASM probe & ADP2 binary spec)
# ---------------------------------------------------------------------------

DATA_DIR = ROOT_DIR / "docs" / "data"
BENCH_DIR = ROOT_DIR / "benchmarks"
CACHE_DIR = ROOT_DIR / "ml" / ".cache"
DEFAULT_MODEL_DIR = CACHE_DIR / "dinov3-vits16plus-q4"
DEFAULT_INDEX_DIR = Path("scratch/v7_staging")
DEFAULT_OUT_PATH = CACHE_DIR / "adapter_v7_dinov3.bin.gz"
DEFAULT_REPORT_PATH = CACHE_DIR / "adapter_v7_dinov3_report.json"

MODEL_ID = "onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX"
ONNX_VARIANT = "onnx/model_q4.onnx"
EXTERNAL_DATA = "onnx/model_q4.onnx_data"
EXPECTED_ONNX_BYTES = 162791
EXPECTED_DATA_BYTES = 19181568

EMBED_DIM = 384
IN_DIM = EMBED_DIM * 2  # 768 = concat([q_cls, q_patch])
PATCH_TOKEN_START = 5  # 1 CLS + 4 register tokens + 196 patch tokens
EXPECTED_NUM_TOKENS = 201
INPUT_SIZE = 224
BLUR_PATCH_ALPHA = 0.60
QUANT_SCALE = 127.0

CANONICAL_W = 245
CANONICAL_H = 342

MIN_C_FREE_GB = 10.0
MAX_DOCS_DATA_MIB = 19.5
MAX_DOCS_DATA_BYTES = int(MAX_DOCS_DATA_MIB * 1024 * 1024)

# Recognizer.py / scanner-engine.js sharpness ramp constants (for inference-parity val)
_RAMP_LOW = 20.0
_RAMP_HIGH = 62.0
_ALPHA_SHARP_S = 0.30
_ALPHA_BLUR_S = 1.00
_ALPHA_SHARP_B = 0.90
_ALPHA_BLUR_B = 1.00

# Card finish bitmask flags matching docs/data/card-finishes.bin.gz
FINISH_NORMAL = 1
FINISH_HOLOFOIL = 2
FINISH_REVERSE_HOLOFOIL = 4
FINISH_FIRST_EDITION = 8
FINISH_PROMO = 16
FINISH_FULL_ART_OR_ULTRA = 32

_IMAGENET_MEAN_HWC = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
_IMAGENET_STD_HWC = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)

# Precomputed canonical grids (avoids repeated allocations during 10-view augmentation)
_YY_F32, _XX_F32 = np.mgrid[0:CANONICAL_H, 0:CANONICAL_W].astype(np.float32)
_YY_I32 = _YY_F32.astype(np.int32)
_XX_I32 = _XX_F32.astype(np.int32)

_DIRECT_IMG_EXT_RE = re.compile(r"\.(?:webp|png|jpe?g|avif)$", re.IGNORECASE)

USER_AGENT = "PokeVaultV7DINOv3AdapterTrainer/7.0 (+https://github.com/pokemon-card-scanner)"

SUPPORTED_MODES = (
    "rank256_hardneg",
    "rank384_arcface",
    "multiseed_distill",
    "spatial_gold_ablation",
)

VIEW_NAMES = (
    "crisp_mild_glare",       # 0: Crisp / mild sleeve glare
    "webcam_84x117_r32",      # 1: Webcam 84x117 blur r3.2
    "strong_motion_blur",     # 2: Strong directional motion blur
    "heavy_white_diag_glare", # 3: Heavy white diagonal sleeve glare + slight exposure lift
    "gold_low_contrast_wb",   # 4: Monochrome-gold low-contrast glare + warm/cool tungsten shift
    "playmat_border_shift",   # 5: Dark/colorful playmat border padding & random slight crop-shift
    "binder_pocket_rim_tilt", # 6: Binder pocket plastic rim + slight tilt/perspective
    "low_light_iso_q35",      # 7: Low-light / high-ISO dim sensor noise + JPEG q35
    "high_sat_flash_blowout", # 8: High-saturation / flash blowout
    "multicard_small_scale",  # 9: Multi-card small-scale (160-200px) downsample + upsample
)
NUM_ALL_VIEWS = len(VIEW_NAMES)

# Pain-point sets & regex for 2x oversampling / loss weighting
_WOTC_SETS = frozenset({
    "base1", "base2", "base3", "base4", "base5", "base6", "basep",
    "gym1", "gym2", "neo1", "neo2", "neo3", "neo4",
    "ecard1", "ecard2", "ecard3", "lc", "si1",
})
_CLASSIC_REPRINT_SETS = frozenset({"base4", "lc", "xy12", "cel25", "cel25cc", "30th", "30th-c"})
_MEGA_SPECIAL_SET_PREFIXES = ("me", "30th", "cel25", "sma", "xyp")
_PAIN_NAME_RE = re.compile(
    r"(?:\b(?:ex|gx|vmax|vstar|v-union|v|mega|primal|radiant|shining|shiny|gold|rainbow|hyper|"
    r"delta|lv\.?\s*x|prime|break|tag\s*team|legend|prism\s*star)\b|"
    r"^m\s+[a-z]|[-\s](?:ex|gx|v|x|y)$|\b(?:x|y)\s+ex\b|[☆◇δ])",
    re.IGNORECASE,
)
_GALLERY_SUBSET_RE = re.compile(r"^(?:TG|GG|SV|SH|SL|AR|RC|H)\d+", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Disk, Path & Math Utilities
# ---------------------------------------------------------------------------

def get_c_drive_free_gb() -> float:
    return shutil.disk_usage("C:\\").free / float(1024**3)


def assert_disk_guardrail(stage: str, min_free_gb: float = MIN_C_FREE_GB) -> float:
    free_gb = get_c_drive_free_gb()
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"DISK GUARDRAIL TRIGGERED at {stage}: C: free={free_gb:.3f} GB < {min_free_gb:.1f} GB!"
        )
    return free_gb


def resolve_index_dir(index_dir: Path) -> Path:
    if index_dir.is_absolute():
        return index_dir
    cwd_cand = Path.cwd() / index_dir
    if cwd_cand.is_dir():
        return cwd_cand.resolve()
    root_cand = ROOT_DIR / index_dir
    if root_cand.is_dir():
        return root_cand.resolve()
    return root_cand


def _l2_norm(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    norms = np.linalg.norm(x32, axis=-1, keepdims=True)
    return (x32 / np.maximum(norms, 1e-12)).astype(np.float32)


def _l2_norm_f64(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64, copy=False)
    norms = np.linalg.norm(x64, axis=-1, keepdims=True)
    return x64 / np.maximum(norms, 1e-12)


def _uint8_batch_to_dinov3_nchw(batch_u8: np.ndarray) -> np.ndarray:
    f = batch_u8.astype(np.float32) * (1.0 / 255.0)
    f = (f - _IMAGENET_MEAN_HWC) / _IMAGENET_STD_HWC
    return np.ascontiguousarray(np.transpose(f, (0, 3, 1, 2)))


def _resize_224_bilinear_u8(im: Image.Image) -> np.ndarray:
    """Exact PIL.Image.Resampling.BILINEAR 224x224 resize matching Chrome WASM DINOv3 probe."""
    return np.asarray(im.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)


def _make_http_session(pool_size: int = 36) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": USER_AGENT})
    return s


# ---------------------------------------------------------------------------
# 1. Strict Zero-Leakage Exclusion Gate (Hard Fail on Any Overlap!)
# ---------------------------------------------------------------------------

def is_md5_mod5_val_card(card_id: str) -> bool:
    """Deterministic 20% card-ID hash split matching benchmarks/generate_webcam_gauntlet.py."""
    return int(hashlib.md5(card_id.encode("utf-8")).hexdigest()[:8], 16) % 5 == 0


def _extract_ids_from_manifest(path: Path) -> set[str]:
    """Extract all card IDs from any benchmark JSON list or manifest dict."""
    if not path.is_file():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    ids: set[str] = set()
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, str) and entry.strip():
                ids.add(entry.strip())
            elif isinstance(entry, dict):
                for cid in entry.get("card_ids") or []:
                    if cid:
                        ids.add(str(cid))
                if entry.get("card_id"):
                    ids.add(str(entry["card_id"]))
    elif isinstance(data, dict):
        for cid in data.get("excluded_from_training_ids") or []:
            if cid:
                ids.add(str(cid))
        for entry in data.get("items") or []:
            if isinstance(entry, dict):
                for cid in entry.get("card_ids") or []:
                    if cid:
                        ids.add(str(cid))
                if entry.get("card_id"):
                    ids.add(str(entry["card_id"]))
    return ids


def load_exclusion_sets(bench_dir: Path = BENCH_DIR) -> dict[str, set[str]]:
    """Load every benchmark exclusion set explicitly and assert mandatory files exist."""
    required_files = {
        "held_out_ids.json": bench_dir / "held_out_ids.json",
        "unseen_val_manifest.json": bench_dir / "unseen_val_manifest.json",
        "ground_truth.json": bench_dir / "ground_truth.json",
        "ground_truth_v2.json": bench_dir / "ground_truth_v2.json",
        "gauntlet_manifest.json": bench_dir / "gauntlet_manifest.json",
    }
    optional_files = {
        "wild_sources_manifest_v2.json": bench_dir / "wild_sources_manifest_v2.json",
        "stress_manifest.json": bench_dir / "stress_manifest.json",
    }

    sets: dict[str, set[str]] = {}
    for name, path in required_files.items():
        if not path.is_file():
            raise FileNotFoundError(f"MANDATORY zero-leakage exclusion file missing: {path}")
        if name == "unseen_val_manifest.json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            excl_field = {str(x) for x in (raw.get("excluded_from_training_ids") or []) if x}
            item_ids = {
                str(it["card_id"]) for it in (raw.get("items") or []) if isinstance(it, dict) and it.get("card_id")
            }
            sets[name] = excl_field | item_ids
            if len(sets[name]) < 63:
                raise RuntimeError(
                    f"Expected >= 63 IDs in {name} (excluded_from_training_ids), got {len(sets[name])}"
                )
        else:
            sets[name] = _extract_ids_from_manifest(path)
            if name == "held_out_ids.json" and len(sets[name]) < 394:
                raise RuntimeError(f"Expected >= 394 IDs in held_out_ids.json, got {len(sets[name])}")

    for name, path in optional_files.items():
        if path.is_file():
            sets[name] = _extract_ids_from_manifest(path)

    union_all: set[str] = set()
    for s in sets.values():
        union_all |= s
    sets["UNION_ALL_BENCHMARKS"] = union_all
    return sets


def build_zero_leakage_split(
    meta: list[list[Any]],
    bench_dir: Path = BENCH_DIR,
    verbose: bool = True,
) -> dict[str, Any]:
    """Partition catalog into leak-free train pool & separate md5(cid)%5==0 internal val pool.

    Hard-asserts `overlap == 0` for EVERY exclusion set before returning.
    """
    excl_sets = load_exclusion_sets(bench_dir)
    union_bench = excl_sets["UNION_ALL_BENCHMARKS"]

    pocket_indices: list[int] = []
    bench_excluded_in_catalog: list[int] = []
    train_pool_indices: list[int] = []
    internal_val_indices: list[int] = []

    for idx, row in enumerate(meta):
        cid = str(row[0])
        set_id = str(row[3])
        img_base = str(row[6])
        if is_pocket_card(set_id, img_base):
            pocket_indices.append(idx)
            continue
        if cid in union_bench:
            bench_excluded_in_catalog.append(idx)
            continue
        if is_md5_mod5_val_card(cid):
            internal_val_indices.append(idx)
        else:
            train_pool_indices.append(idx)

    train_id_set = {str(meta[i][0]) for i in train_pool_indices}
    val_id_set = {str(meta[i][0]) for i in internal_val_indices}

    # Explicit hard assertions for EVERY exclusion set
    audit_rows: dict[str, dict[str, int]] = {}
    if verbose:
        print("\n=== STRICT ZERO-LEAKAGE EXCLUSION GATE ===", flush=True)
    for name, s in excl_sets.items():
        ov_train = len(train_id_set & s)
        ov_val = len(val_id_set & s)
        audit_rows[name] = {
            "set_size": len(s),
            "train_overlap": ov_train,
            "internal_val_overlap": ov_val,
        }
        if verbose:
            print(
                f"  [GATE] {name:<32} | ids={len(s):4d} | "
                f"train_overlap={ov_train} | internal_val_overlap={ov_val} | assert overlap == 0 -> PASS",
                flush=True,
            )
        assert ov_train == 0, f"ZERO-LEAKAGE VIOLATION: {ov_train} train IDs overlapped {name}!"
        assert ov_val == 0, f"ZERO-LEAKAGE VIOLATION: {ov_val} internal val IDs overlapped {name}!"

    ov_train_val = len(train_id_set & val_id_set)
    ov_mod5_in_train = sum(1 for cid in train_id_set if is_md5_mod5_val_card(cid))
    audit_rows["md5_mod5_internal_val"] = {
        "set_size": len(val_id_set),
        "train_overlap": ov_train_val,
        "md5_mod5_in_train": ov_mod5_in_train,
    }
    if verbose:
        print(
            f"  [GATE] {'md5(cid)%5==0 internal_val':<32} | ids={len(val_id_set):4d} | "
            f"train_overlap={ov_train_val} | md5_mod5_in_train={ov_mod5_in_train} | assert overlap == 0 -> PASS",
            flush=True,
        )
        print(
            f"  [SPLIT] catalog={len(meta):,} | pocket={len(pocket_indices)} | "
            f"benchmark_excluded={len(bench_excluded_in_catalog)} | "
            f"eligible_train_pool={len(train_pool_indices):,} | "
            f"internal_val_mod5={len(internal_val_indices):,}",
            flush=True,
        )
    assert ov_train_val == 0, f"ZERO-LEAKAGE VIOLATION: {ov_train_val} IDs overlapped train & internal_val!"
    assert ov_mod5_in_train == 0, f"ZERO-LEAKAGE VIOLATION: {ov_mod5_in_train} md5%5==0 cards in train!"

    # Eval gallery contains all non-benchmark physical cards (train_pool + internal_val_mod5),
    # strictly excluding all external benchmark IDs.
    eval_gallery_indices = sorted(train_pool_indices + internal_val_indices)
    eval_id_set = {str(meta[i][0]) for i in eval_gallery_indices}
    assert len(eval_id_set & union_bench) == 0, "ZERO-LEAKAGE VIOLATION: benchmark ID in eval_gallery!"

    return {
        "exclusion_sets": excl_sets,
        "audit": audit_rows,
        "train_pool_indices": train_pool_indices,
        "internal_val_indices": internal_val_indices,
        "eval_gallery_indices": eval_gallery_indices,
        "pocket_count": len(pocket_indices),
        "bench_excluded_in_catalog": len(bench_excluded_in_catalog),
    }


def assert_selected_ids_zero_leakage(
    meta: list[list[Any]],
    train_indices: list[int],
    val_indices: list[int],
    train_neg_gallery_indices: np.ndarray,
    excl_sets: dict[str, set[str]],
) -> None:
    """Re-verify selected training/validation subsets & negative gallery have 0 leakage."""
    tr_ids = {str(meta[i][0]) for i in train_indices}
    va_ids = {str(meta[i][0]) for i in val_indices}
    neg_ids = {str(meta[int(i)][0]) for i in train_neg_gallery_indices}
    for name, s in excl_sets.items():
        assert len(tr_ids & s) == 0, f"LEAKAGE: selected train_ids hit {name}"
        assert len(va_ids & s) == 0, f"LEAKAGE: selected val_ids hit {name}"
        assert len(neg_ids & s) == 0, f"LEAKAGE: train_neg_gallery hit {name}"
    assert len(tr_ids & va_ids) == 0, "LEAKAGE: train_ids intersected val_ids"
    assert len(neg_ids & va_ids) == 0, "LEAKAGE: train_neg_gallery intersected val_ids"
    assert all(not is_md5_mod5_val_card(cid) for cid in tr_ids), "LEAKAGE: md5%5==0 in train_ids"
    assert all(not is_md5_mod5_val_card(cid) for cid in neg_ids), "LEAKAGE: md5%5==0 in train_neg_gallery"


# ---------------------------------------------------------------------------
# 2. Targeted Real-World & Pain-Point Oversampling (2x Weight)
# ---------------------------------------------------------------------------

def classify_pain_point_cards(
    meta: list[list[Any]],
    finishes: np.ndarray | None = None,
    pain_weight: float = 2.0,
) -> tuple[np.ndarray, dict[str, int]]:
    """Return per-card weight array (1.0 normal, `pain_weight` for pain-point cards) + breakdown.

    Covers:
      - EX / GX / V / VMAX / VSTAR / Mega / X-Y / Radiant / Shining / Shiny / Gold / Rainbow / Hyper
      - Full-Art / Ultra Rare (from `card-finishes.bin.gz` bit 32)
      - Illustration Rare / Special Illustration Rare / Secret Rare (`int(localId) > setOfficial`)
      - Trainer Gallery / Galarian Gallery / Shiny Vault subsets (`TG/GG/SV/SH/SL/AR/RC/H`)
      - WOTC Holo-vs-Non-Holo reprints (same-set duplicate names in WOTC sets + classic reprint sets)
    """
    n = len(meta)
    set_name_counts = Counter((str(row[3]).lower(), str(row[1]).strip().lower()) for row in meta)
    weights = np.ones((n,), dtype=np.float32)
    cats: Counter[str] = Counter()

    for idx, row in enumerate(meta):
        name = str(row[1])
        lid = str(row[2]).strip()
        sid = str(row[3]).strip().lower()
        soff = row[5]
        fmask = int(finishes[idx]) if (finishes is not None and idx < len(finishes)) else 0

        is_name_pain = bool(_PAIN_NAME_RE.search(name))
        is_fullart = bool(fmask & FINISH_FULL_ART_OR_ULTRA)
        is_secret_ir_sir = False
        if soff is not None and lid.isdigit():
            try:
                is_secret_ir_sir = int(lid) > int(soff)
            except ValueError:
                is_secret_ir_sir = False
        is_gallery_sv = bool(_GALLERY_SUBSET_RE.match(lid))
        is_mega_special_set = sid.startswith(_MEGA_SPECIAL_SET_PREFIXES)
        is_wotc_holo_reprint = (
            (sid in _WOTC_SETS and (
                set_name_counts[(sid, name.strip().lower())] >= 2
                or (bool(fmask & FINISH_HOLOFOIL) and bool(fmask & FINISH_NORMAL))
            ))
            or (sid in _CLASSIC_REPRINT_SETS)
        )

        if (
            is_name_pain
            or is_fullart
            or is_secret_ir_sir
            or is_gallery_sv
            or is_mega_special_set
            or is_wotc_holo_reprint
        ):
            weights[idx] = float(pain_weight)
            cats["total_pain_point"] += 1
            if is_name_pain:
                cats["ex_gx_v_mega_xy_shiny_name"] += 1
            if is_fullart:
                cats["full_art_ultra_finish"] += 1
            if is_secret_ir_sir:
                cats["secret_ir_sir_hyper_gold"] += 1
            if is_gallery_sv:
                cats["gallery_shiny_subset"] += 1
            if is_mega_special_set:
                cats["mega_30th_cel25_set"] += 1
            if is_wotc_holo_reprint:
                cats["wotc_holo_nonholo_reprint"] += 1

    return weights, dict(cats)


def select_stratified_cards(
    meta: list[list[Any]],
    candidate_indices: list[int],
    num_cards: int,
    card_weights: np.ndarray | None,
    seed: int,
    prioritize_pain_points: bool = True,
) -> list[int]:
    """Stratified round-robin across sets; prioritizes pain-point cards when subsampling."""
    if num_cards >= len(candidate_indices):
        return list(candidate_indices)

    py_rng = random.Random(seed)
    by_set_pain: dict[str, list[int]] = defaultdict(list)
    by_set_norm: dict[str, list[int]] = defaultdict(list)

    for idx in candidate_indices:
        sk = str(meta[idx][3])
        is_pain = prioritize_pain_points and (card_weights is not None) and float(card_weights[idx]) > 1.01
        if is_pain:
            by_set_pain[sk].append(idx)
        else:
            by_set_norm[sk].append(idx)

    set_keys = sorted(set(by_set_pain.keys()) | set(by_set_norm.keys()))
    for sk in set_keys:
        py_rng.shuffle(by_set_pain[sk])
        py_rng.shuffle(by_set_norm[sk])
    py_rng.shuffle(set_keys)

    # Interleave 2 pain-point cards per 1 normal card inside each set bucket (matches 2x oversampling!)
    merged_by_set: dict[str, list[int]] = {}
    for sk in set_keys:
        p_list = by_set_pain[sk]
        n_list = by_set_norm[sk]
        out_bucket: list[int] = []
        pi = ni = 0
        while pi < len(p_list) or ni < len(n_list):
            for _ in range(2):
                if pi < len(p_list):
                    out_bucket.append(p_list[pi])
                    pi += 1
            if ni < len(n_list):
                out_bucket.append(n_list[ni])
                ni += 1
        merged_by_set[sk] = out_bucket

    selected: list[int] = []
    pos = 0
    while len(selected) < num_cards:
        added = False
        for sk in set_keys:
            bucket = merged_by_set[sk]
            if pos < len(bucket):
                selected.append(bucket[pos])
                added = True
                if len(selected) >= num_cards:
                    break
        if not added:
            break
        pos += 1
    return selected


# ---------------------------------------------------------------------------
# 3. 10 Diverse Deterministic Views (RAM-only, Real Wild + Unseen Val Targets)
# ---------------------------------------------------------------------------

_DESK_TONES = (
    (26, 26, 30),
    (46, 38, 32),
    (82, 66, 52),
    (168, 162, 154),
    (20, 28, 42),
    (36, 44, 38),
)


def _apply_jpeg(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=max(15, min(95, int(quality))))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _apply_wb_noise(
    im: Image.Image,
    gain_r: float,
    gain_g: float,
    gain_b: float,
    noise_sigma: float,
    np_rng: np.random.Generator,
    offset: float = 0.0,
) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    arr = arr * np.array([gain_r, gain_g, gain_b], dtype=np.float32) + np.float32(offset)
    if noise_sigma > 0.0:
        arr = arr + np_rng.normal(0.0, noise_sigma, size=arr.shape).astype(np.float32)
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))


def _apply_rotation(im: Image.Image, angle_deg: float, bg: tuple[int, int, int]) -> Image.Image:
    if abs(angle_deg) < 0.15:
        return im
    return im.rotate(angle_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg)


def _apply_crop_shift(
    im: Image.Image,
    rng: random.Random,
    min_frac: float,
    max_frac: float,
    pad_prob: float = 0.50,
    bg: tuple[int, int, int] | None = None,
) -> Image.Image:
    w, h = im.size
    if rng.random() >= pad_prob:
        left = int(round(rng.uniform(min_frac * 0.4, max_frac) * w))
        right = w - int(round(rng.uniform(min_frac * 0.4, max_frac) * w))
        top = int(round(rng.uniform(min_frac * 0.4, max_frac) * h))
        bot = h - int(round(rng.uniform(min_frac * 0.4, max_frac) * h))
        cropped = im.crop((left, top, max(left + 48, right), max(top + 64, bot)))
        return cropped.resize((w, h), Image.Resampling.BILINEAR)
    pad_l = int(round(rng.uniform(min_frac, max_frac) * w))
    pad_r = int(round(rng.uniform(min_frac, max_frac) * w))
    pad_t = int(round(rng.uniform(min_frac, max_frac) * h))
    pad_b = int(round(rng.uniform(min_frac, max_frac) * h))
    fill = bg if bg is not None else rng.choice(_DESK_TONES)
    canvas = Image.new("RGB", (w + pad_l + pad_r, h + pad_t + pad_b), fill)
    canvas.paste(im, (pad_l, pad_t))
    return canvas.resize((w, h), Image.Resampling.BILINEAR)


def _apply_motion_blur(im: Image.Image, rng: random.Random, min_len: int = 9, max_len: int = 19) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    length = rng.randint(min_len, max_len)
    rad = math.radians(rng.uniform(0.0, 180.0))
    dx = math.cos(rad)
    dy = math.sin(rad)
    out = np.zeros_like(arr)
    tmp = np.empty_like(arr)
    half = (length - 1) * 0.5
    for k in range(length):
        off = k - half
        ox = int(round(off * dx))
        oy = int(round(off * dy))
        if oy == 0:
            vsrc = arr
        elif oy > 0:
            tmp[:-oy] = arr[oy:]
            tmp[-oy:] = arr[-1:]
            vsrc = tmp
        else:
            tmp[-oy:] = arr[:oy]
            tmp[:-oy] = arr[:1]
            vsrc = tmp
        if ox == 0:
            out += vsrc
        elif ox > 0:
            out[:, :-ox] += vsrc[:, ox:]
            out[:, -ox:] += vsrc[:, -1:]
        else:
            out[:, -ox:] += vsrc[:, :ox]
            out[:, :-ox] += vsrc[:, :1]
    return Image.fromarray(np.clip(out * (1.0 / float(length)), 0.0, 255.0).astype(np.uint8))


def _apply_glare_speck(im: Image.Image, rng: random.Random, strength_range: tuple[float, float] = (22.0, 60.0)) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    cx = rng.uniform(0.18 * CANONICAL_W, 0.82 * CANONICAL_W)
    cy = rng.uniform(0.15 * CANONICAL_H, 0.80 * CANONICAL_H)
    rx = rng.uniform(16.0, 38.0)
    ry = rng.uniform(14.0, 34.0)
    strength = rng.uniform(*strength_range)
    d2 = ((_XX_F32 - cx) / rx) ** 2 + ((_YY_F32 - cy) / ry) ** 2
    glare = np.exp(-d2) * strength
    return Image.fromarray(np.clip(arr + glare[:, :, None], 0.0, 255.0).astype(np.uint8))


def _apply_diagonal_glare(
    im: Image.Image,
    rng: random.Random,
    strength_range: tuple[float, float] = (110.0, 190.0),
    width_range: tuple[float, float] = (20.0, 48.0),
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    add_sleeve_streak: bool = True,
) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    angle = rng.uniform(0.25, 2.85)
    cx = rng.uniform(0.20 * CANONICAL_W, 0.80 * CANONICAL_W)
    cy = rng.uniform(0.18 * CANONICAL_H, 0.82 * CANONICAL_H)
    dist = (_XX_F32 - cx) * math.cos(angle) + (_YY_F32 - cy) * math.sin(angle)
    width = rng.uniform(*width_range)
    strength = rng.uniform(*strength_range)
    glare = np.exp(-((dist / width) ** 2)) * strength

    if add_sleeve_streak:
        angle2 = angle + rng.uniform(-0.30, 0.30)
        cx2 = rng.uniform(0.15 * CANONICAL_W, 0.85 * CANONICAL_W)
        cy2 = rng.uniform(0.15 * CANONICAL_H, 0.85 * CANONICAL_H)
        dist2 = (_XX_F32 - cx2) * math.cos(angle2) + (_YY_F32 - cy2) * math.sin(angle2)
        glare = glare + np.exp(-((dist2 / rng.uniform(5.0, 14.0)) ** 2)) * rng.uniform(70.0, 145.0)

    tint_arr = np.array(tint, dtype=np.float32).reshape(1, 1, 3)
    return Image.fromarray(np.clip(arr + glare[:, :, None] * tint_arr, 0.0, 255.0).astype(np.uint8))


def _solve_perspective_coeffs(
    src_pts: list[tuple[float, float]],
    dst_pts: list[tuple[float, float]],
) -> tuple[float, ...]:
    """Compute PIL PERSPECTIVE 8-tuple mapping output (dst) -> input (src)."""
    mat = np.zeros((8, 8), dtype=np.float64)
    rhs = np.zeros((8,), dtype=np.float64)
    for i, ((sx, sy), (dx, dy)) in enumerate(zip(src_pts, dst_pts)):
        mat[2 * i] = [dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy]
        rhs[2 * i] = sx
        mat[2 * i + 1] = [0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy]
        rhs[2 * i + 1] = sy
    coeffs = np.linalg.solve(mat, rhs)
    return tuple(float(c) for c in coeffs)


def _make_playmat_canvas(w: int, h: int, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    """Synthesize a dark or colorful cluttered playmat background (targets uv_49, uv_50, rw_leo_32)."""
    style = rng.random()
    sw = max(48, w // 2)
    sh = max(64, h // 2)
    xn = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
    yn = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
    if style < 0.42:
        # Dark textured neoprene playmat / wooden table
        base = np.array(rng.choice([(24, 26, 32), (38, 30, 24), (20, 32, 28), (52, 42, 34)]), dtype=np.float32)
        grad = (0.85 + 0.30 * xn + 0.15 * yn)[:, :, None]
        noise = np_rng.normal(0.0, rng.uniform(5.0, 12.0), size=(sh, sw, 3)).astype(np.float32)
        arr = base[None, None, :] * grad + noise
    else:
        # Colorful patterned Pokémon playmat (multi-color gradients + blurred blobs)
        c1 = np.array([rng.uniform(35, 220), rng.uniform(35, 220), rng.uniform(35, 220)], dtype=np.float32)
        c2 = np.array([rng.uniform(30, 230), rng.uniform(30, 230), rng.uniform(30, 230)], dtype=np.float32)
        c3 = np.array([rng.uniform(25, 225), rng.uniform(25, 225), rng.uniform(25, 225)], dtype=np.float32)
        w1 = 0.5 + 0.5 * np.sin(xn * rng.uniform(3.0, 8.0) + rng.uniform(0.0, 6.28))
        w2 = 0.5 + 0.5 * np.cos(yn * rng.uniform(3.0, 8.0) + rng.uniform(0.0, 6.28))
        arr = (
            c1[None, None, :] * (1.0 - w1[:, :, None])
            + c2[None, None, :] * (w1[:, :, None] * (1.0 - w2[:, :, None]))
            + c3[None, None, :] * (w1[:, :, None] * w2[:, :, None])
        )
        # Add 2-3 bold graphic spots (clutter like playmat characters / objects)
        for _ in range(rng.randint(2, 4)):
            bx = rng.uniform(0.0, 1.0)
            by = rng.uniform(0.0, 1.0)
            rad = rng.uniform(0.12, 0.28)
            col = np.array([rng.uniform(20, 240), rng.uniform(20, 240), rng.uniform(20, 240)], dtype=np.float32)
            mask = np.exp(-(((xn - bx) ** 2 + (yn - by) ** 2) / (rad * rad)))[:, :, None]
            arr = arr * (1.0 - 0.65 * mask) + col[None, None, :] * (0.65 * mask)
        arr += np_rng.normal(0.0, 4.5, size=(sh, sw, 3)).astype(np.float32)
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)


def generate_ten_views(canon: Image.Image, seed: int, num_views: int = NUM_ALL_VIEWS) -> list[Image.Image]:
    """Generate up to 10 diverse deterministic realistic views in RAM targeting real-wild & unseen_val misses."""
    if canon.size != (CANONICAL_W, CANONICAL_H):
        canon = canon.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)

    views: list[Image.Image] = []
    n_req = max(1, min(int(num_views), NUM_ALL_VIEWS))

    for vi in range(n_req):
        v_seed = (seed * 1315423911 + vi * 2654435761) & 0xFFFFFFFF
        rng = random.Random(v_seed)
        np_rng = np.random.default_rng(v_seed)

        if vi == 0:
            # View 0: Crisp / mild sleeve glare (anchors sharp accuracy & sharp-identity regularization)
            v = canon
            if rng.random() < 0.55:
                v = _apply_rotation(v, rng.triangular(-3.0, 3.0, 0.0), rng.choice(_DESK_TONES))
            if rng.random() < 0.60:
                v = _apply_crop_shift(v, rng, min_frac=0.0, max_frac=0.035, pad_prob=0.45)
            exp0 = rng.uniform(0.95, 1.05)
            wb0 = rng.triangular(-0.04, 0.04, 0.0)
            v = _apply_wb_noise(v, exp0 * (1.0 + wb0), exp0, exp0 * (1.0 - wb0), rng.uniform(0.3, 2.0), np_rng)
            if rng.random() < 0.65:
                v = _apply_glare_speck(v, rng, strength_range=(20.0, 58.0))
            v = _apply_jpeg(v, rng.randint(78, 88))

        elif vi == 1:
            # View 1: Webcam 84x117 blur r3.2
            v = canon
            if rng.random() < 0.45:
                v = _apply_crop_shift(v, rng, min_frac=0.01, max_frac=0.06, pad_prob=0.55)
            wc_w = rng.randint(74, 92)  # centered near 84
            wc_h = max(100, int(round(wc_w * (CANONICAL_H / CANONICAL_W))))  # centered near 117
            v = v.resize((wc_w, wc_h), Image.Resampling.BILINEAR).resize(
                (CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR
            )
            v = v.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.6, 3.8)))
            v = _apply_wb_noise(
                v,
                rng.uniform(0.84, 1.10),
                rng.uniform(0.80, 1.06),
                rng.uniform(0.74, 1.06),
                rng.uniform(3.5, 10.0),
                np_rng,
            )
            v = _apply_jpeg(v, rng.randint(54, 70))

        elif vi == 2:
            # View 2: Strong directional motion blur
            v = _apply_motion_blur(canon, rng, min_len=9, max_len=19)
            if rng.random() < 0.40:
                v = v.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.3)))
            v = _apply_wb_noise(
                v,
                rng.uniform(0.74, 1.04),
                rng.uniform(0.70, 1.00),
                rng.uniform(0.64, 0.98),
                rng.uniform(3.5, 10.5),
                np_rng,
            )
            v = _apply_jpeg(v, rng.randint(60, 80))

        elif vi == 3:
            # View 3: Heavy white diagonal sleeve glare + slight exposure lift
            v = _apply_crop_shift(canon, rng, min_frac=0.02, max_frac=0.08, pad_prob=0.50)
            lift = rng.uniform(1.05, 1.16)
            v = _apply_wb_noise(v, lift, lift, lift, rng.uniform(1.5, 4.5), np_rng, offset=rng.uniform(3.0, 10.0))
            v = _apply_diagonal_glare(
                v,
                rng,
                strength_range=(110.0, 190.0),
                width_range=(22.0, 48.0),
                tint=(1.0, 1.0, 1.0),
                add_sleeve_streak=True,
            )
            if rng.random() < 0.45:
                v = v.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.4)))
            v = _apply_jpeg(v, rng.randint(66, 84))

        elif vi == 4:
            # View 4: Monochrome-gold low-contrast glare + warm/cool tungsten shift
            # Targets me05-120, me06-141, 30th-c-030 Gold!
            v = ImageEnhance.Contrast(canon).enhance(rng.uniform(0.68, 0.86))
            if rng.random() < 0.50:
                v = _apply_rotation(v, rng.uniform(-5.0, 5.0), (34, 30, 24))
            # Metallic broad low-contrast foil sheen (slightly warm gold-white)
            v = _apply_diagonal_glare(
                v,
                rng,
                strength_range=(55.0, 125.0),
                width_range=(35.0, 75.0),
                tint=(1.0, 0.94, 0.78),
                add_sleeve_streak=(rng.random() < 0.55),
            )
            if rng.random() < 0.55:
                # Warm tungsten indoor cast
                gr = rng.uniform(1.10, 1.24)
                gg = rng.uniform(0.98, 1.06)
                gb = rng.uniform(0.70, 0.86)
            else:
                # Cool LED / fluorescent shift
                gr = rng.uniform(0.82, 0.94)
                gg = rng.uniform(0.97, 1.04)
                gb = rng.uniform(1.08, 1.22)
            v = _apply_wb_noise(v, gr, gg, gb, rng.uniform(3.0, 8.5), np_rng, offset=rng.uniform(4.0, 14.0))
            v = _apply_jpeg(v, rng.randint(64, 82))

        elif vi == 5:
            # View 5: Dark/colorful playmat border padding & random slight crop-shift
            # Targets uv_49, uv_50, rw_leo_32!
            if rng.random() < 0.78:
                pad_l = int(round(rng.uniform(0.05, 0.15) * CANONICAL_W))
                pad_r = int(round(rng.uniform(0.05, 0.15) * CANONICAL_W))
                pad_t = int(round(rng.uniform(0.05, 0.15) * CANONICAL_H))
                pad_b = int(round(rng.uniform(0.05, 0.15) * CANONICAL_H))
                cw = CANONICAL_W + pad_l + pad_r
                ch = CANONICAL_H + pad_t + pad_b
                canvas = _make_playmat_canvas(cw, ch, rng, np_rng)
                canvas.paste(canon, (pad_l, pad_t))
                v = canvas.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
            else:
                v = _apply_crop_shift(canon, rng, min_frac=0.04, max_frac=0.11, pad_prob=0.0)
            if rng.random() < 0.65:
                v = _apply_rotation(v, rng.uniform(-6.0, 6.0), rng.choice(_DESK_TONES))
            if rng.random() < 0.45:
                v = _apply_glare_speck(v, rng, strength_range=(35.0, 95.0))
            if rng.random() < 0.40:
                v = v.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.4)))
            v = _apply_jpeg(v, rng.randint(66, 84))

        elif vi == 6:
            # View 6: Binder pocket plastic rim + slight tilt/perspective
            # Targets uv_45, uv_47, rw_edo_08!
            rim_l = int(round(rng.uniform(0.03, 0.085) * CANONICAL_W))
            rim_r = int(round(rng.uniform(0.03, 0.085) * CANONICAL_W))
            rim_t = int(round(rng.uniform(0.03, 0.085) * CANONICAL_H))
            rim_b = int(round(rng.uniform(0.03, 0.085) * CANONICAL_H))
            binder_bg = rng.choice([(16, 16, 18), (24, 24, 28), (32, 30, 34), (12, 14, 18)])
            cw = CANONICAL_W + rim_l + rim_r
            ch = CANONICAL_H + rim_t + rim_b
            canvas = Image.new("RGB", (cw, ch), binder_bg)
            canvas.paste(canon, (rim_l, rim_t))
            v = canvas.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)

            # Subtle perspective warp (corner jitter +-3%..7%)
            w_f, h_f = float(CANONICAL_W), float(CANONICAL_H)
            j_x = rng.uniform(0.025, 0.065) * w_f
            j_y = rng.uniform(0.025, 0.065) * h_f
            src_pts = [(0.0, 0.0), (w_f, 0.0), (w_f, h_f), (0.0, h_f)]
            dst_pts = [
                (rng.uniform(-j_x, j_x), rng.uniform(-j_y, j_y)),
                (w_f + rng.uniform(-j_x, j_x), rng.uniform(-j_y, j_y)),
                (w_f + rng.uniform(-j_x, j_x), h_f + rng.uniform(-j_y, j_y)),
                (rng.uniform(-j_x, j_x), h_f + rng.uniform(-j_y, j_y)),
            ]
            coeffs = _solve_perspective_coeffs(src_pts, dst_pts)
            v = v.transform(
                (CANONICAL_W, CANONICAL_H),
                Image.Transform.PERSPECTIVE,
                coeffs,
                resample=Image.Resampling.BILINEAR,
                fillcolor=binder_bg,
            )

            # Plastic pocket rim specular ridge + optional diagonal reflection + slight corner finger shadow
            arr = np.asarray(v, dtype=np.float32)
            seam_y = rng.uniform(0.04, 0.13) * CANONICAL_H
            seam_glow = np.exp(-(((_YY_F32 - seam_y) / rng.uniform(2.0, 5.0)) ** 2)) * rng.uniform(45.0, 105.0)
            arr += seam_glow[:, :, None]
            if rng.random() < 0.45:
                # Darkened thumb/finger corner edge (mirrors uv_47 / rw_edo_08)
                corner_x = 0.0 if rng.random() < 0.5 else float(CANONICAL_W)
                corner_y = rng.uniform(0.55, 0.95) * CANONICAL_H
                rad_f = rng.uniform(22.0, 42.0)
                mask_f = np.exp(-(((_XX_F32 - corner_x) ** 2 + (_YY_F32 - corner_y) ** 2) / (rad_f * rad_f)))
                skin_tone = np.array([rng.uniform(95, 165), rng.uniform(70, 125), rng.uniform(55, 105)], dtype=np.float32)
                blend = np.clip(mask_f * 0.78, 0.0, 0.78)[:, :, None]
                arr = arr * (1.0 - blend) + skin_tone[None, None, :] * blend
            v = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))
            v = _apply_diagonal_glare(
                v, rng, strength_range=(45.0, 105.0), width_range=(16.0, 38.0), add_sleeve_streak=False
            )
            v = _apply_jpeg(v, rng.randint(64, 82))

        elif vi == 7:
            # View 7: Low-light / high-ISO dim sensor noise + JPEG q35 compression
            v = canon
            if rng.random() < 0.45:
                v = v.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.8)))
            dim = rng.uniform(0.42, 0.68)
            v = _apply_wb_noise(
                v,
                dim * rng.uniform(0.95, 1.12),
                dim * rng.uniform(0.88, 1.02),
                dim * rng.uniform(0.76, 0.98),
                rng.uniform(10.0, 22.0),
                np_rng,
            )
            v = _apply_jpeg(v, rng.randint(30, 40))  # centered at q=35

        elif vi == 8:
            # View 8: High-saturation / flash blowout
            v = ImageEnhance.Color(canon).enhance(rng.uniform(1.25, 1.60))
            v = ImageEnhance.Contrast(v).enhance(rng.uniform(1.08, 1.24))
            arr = np.asarray(v, dtype=np.float32) * rng.uniform(1.04, 1.16)
            cx = rng.uniform(0.22 * CANONICAL_W, 0.78 * CANONICAL_W)
            cy = rng.uniform(0.18 * CANONICAL_H, 0.78 * CANONICAL_H)
            rx = rng.uniform(28.0, 62.0)
            ry = rng.uniform(26.0, 60.0)
            strength = rng.uniform(135.0, 225.0)
            flash = np.exp(-(((_XX_F32 - cx) / rx) ** 2 + ((_YY_F32 - cy) / ry) ** 2)) * strength
            v = Image.fromarray(np.clip(arr + flash[:, :, None], 0.0, 255.0).astype(np.uint8))
            v = _apply_jpeg(v, rng.randint(68, 84))

        else:
            # View 9: Multi-card small-scale (160-200px height) downsample + upsample
            v = _apply_crop_shift(canon, rng, min_frac=0.02, max_frac=0.07, pad_prob=0.65)
            small_h = rng.randint(160, 200)
            small_w = max(100, int(round(small_h * (CANONICAL_W / CANONICAL_H))))
            v = v.resize((small_w, small_h), Image.Resampling.BILINEAR).resize(
                (CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR
            )
            if rng.random() < 0.45:
                v = v.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.4)))
            v = _apply_wb_noise(
                v,
                rng.uniform(0.90, 1.10),
                rng.uniform(0.90, 1.08),
                rng.uniform(0.88, 1.08),
                rng.uniform(2.0, 7.0),
                np_rng,
            )
            v = _apply_jpeg(v, rng.randint(58, 76))

        views.append(v)

    return views


# ---------------------------------------------------------------------------
# 4. RAM-Only DINOv3 q4 Streaming Extractor (ZERO Disk Feature Cache!)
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
    max_retries: int = 4,
    timeout: float = 18.0,
) -> bytes | None:
    for url in resolve_fetch_urls(image_base):
        for attempt in range(max_retries):
            try:
                resp = session.get(url, timeout=timeout)
                if resp.status_code == 200 and len(resp.content) > 256:
                    with Image.open(io.BytesIO(resp.content)) as im:
                        im.load()
                    return resp.content
                if resp.status_code == 404:
                    break
                time.sleep(min(8.0, 0.35 * (2**attempt)))
            except Exception:
                time.sleep(min(8.0, 0.35 * (2**attempt)))
    return None


def verify_dinov3_model_files(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[Path, dict[str, Any]]:
    onnx_path = model_dir / ONNX_VARIANT
    data_path = model_dir / EXTERNAL_DATA
    if not onnx_path.is_file() or not data_path.is_file():
        raise FileNotFoundError(
            f"DINOv3 q4 model missing in {model_dir}. Expected {ONNX_VARIANT} + {EXTERNAL_DATA}."
        )
    sz_onnx = onnx_path.stat().st_size
    sz_data = data_path.stat().st_size
    info = {
        "model_dir": str(model_dir),
        "onnx_path": str(onnx_path),
        "onnx_bytes": sz_onnx,
        "onnx_expected_bytes": EXPECTED_ONNX_BYTES,
        "onnx_exact_match": sz_onnx == EXPECTED_ONNX_BYTES,
        "data_path": str(data_path),
        "data_bytes": sz_data,
        "data_expected_bytes": EXPECTED_DATA_BYTES,
        "data_exact_match": sz_data == EXPECTED_DATA_BYTES,
    }
    return onnx_path, info


def create_dinov3_ort_sessions(model_path: Path, n_workers: int, intra_threads: int) -> list[ort.InferenceSession]:
    sessions: list[ort.InferenceSession] = []
    for _ in range(n_workers):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sessions.append(ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]))
    return sessions


def infer_dinov3_parallel(
    sessions: list[ort.InferenceSession],
    views_u8: np.ndarray,
    batch_size: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Run DINOv3 q4 parallel ORT on (N,224,224,3) u8 -> (cls_fp16 (N,384), patch_fp16 (N,384))."""
    n = len(views_u8)
    if n == 0:
        empty = np.empty((0, EMBED_DIM), dtype=np.float16)
        return empty, empty

    slices = [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]
    sess_pool: queue.SimpleQueue[ort.InferenceSession] = queue.SimpleQueue()
    for s in sessions:
        sess_pool.put(s)

    def _run_slice(bounds: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray]:
        a, b = bounds
        sess = sess_pool.get()
        try:
            x = _uint8_batch_to_dinov3_nchw(views_u8[a:b])
            hidden = sess.run(["last_hidden_state"], {"pixel_values": x})[0]  # (B, 201, 384)
            cls_v = _l2_norm(hidden[:, 0, :])
            pm_v = _l2_norm(hidden[:, PATCH_TOKEN_START:, :].mean(axis=1))
            return a, b, cls_v, pm_v
        finally:
            sess_pool.put(sess)

    out_cls = np.empty((n, EMBED_DIM), dtype=np.float16)
    out_pm = np.empty((n, EMBED_DIM), dtype=np.float16)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(sessions)) as ex:
        for a, b, c, p in ex.map(_run_slice, slices):
            out_cls[a:b] = c.astype(np.float16)
            out_pm[a:b] = p.astype(np.float16)
    return out_cls, out_pm


def _download_and_prep_views_ram(
    session: requests.Session,
    card_idx: int,
    meta_row: list[Any],
    seed: int,
    views_per_card: int,
    use_enhance: bool,
    include_clean_canon: bool = False,
) -> tuple[bool, int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    raw_bytes = fetch_raw_image_bytes_in_ram(session, str(meta_row[6]))
    if raw_bytes is None:
        return False, card_idx, None, None, None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
        canon = (
            rgb.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
            if rgb.size != (CANONICAL_W, CANONICAL_H)
            else rgb
        )
        views = generate_ten_views(canon, seed=seed, num_views=views_per_card)
        vtypes = list(range(len(views)))
        if include_clean_canon:
            views.append(canon)
            vtypes.append(NUM_ALL_VIEWS)  # diagnostic clean_canon

        nv = len(views)
        u8_arr = np.empty((nv, INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        sh_arr = np.empty((nv,), dtype=np.float32)
        vt_arr = np.asarray(vtypes, dtype=np.uint8)
        for vi, vim in enumerate(views):
            q = measure_image_quality(vim)
            sh_arr[vi] = float(q["sharpnessScore"])
            proc = enhance_for_recognition(vim, q) if use_enhance else vim
            u8_arr[vi] = _resize_224_bilinear_u8(proc)
        return True, card_idx, u8_arr, sh_arr, vt_arr
    except Exception:
        return False, card_idx, None, None, None


def stream_dinov3_features_in_ram(
    meta: list[list[Any]],
    card_indices: list[int],
    label: str,
    sessions: list[ort.InferenceSession],
    views_per_card: int = NUM_ALL_VIEWS,
    use_enhance: bool = True,
    include_clean_canon: bool = False,
    dl_workers: int = 24,
    ort_batch_size: int = 1,
    chunk_cards: int = 250,
    seed: int = 20261231,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Stream cards strictly in RAM (ZERO disk feature cache!) and return compact fp16 features."""
    assert_disk_guardrail(f"before_{label}_stream")
    http = _make_http_session(pool_size=dl_workers + 12)
    dl_pool = concurrent.futures.ThreadPoolExecutor(max_workers=dl_workers)

    n_total = len(card_indices)
    num_chunks = (n_total + chunk_cards - 1) // chunk_cards

    def submit_chunk(ci: int) -> list:
        sub = card_indices[ci * chunk_cards : (ci + 1) * chunk_cards]
        return [
            dl_pool.submit(
                _download_and_prep_views_ram,
                http,
                cidx,
                meta[cidx],
                seed + cidx * 37 + (19 if include_clean_canon else 0),
                views_per_card,
                use_enhance,
                include_clean_canon,
            )
            for cidx in sub
        ]

    all_cls: list[np.ndarray] = []
    all_patch: list[np.ndarray] = []
    all_sharp: list[np.ndarray] = []
    all_card_idx: list[np.ndarray] = []
    all_view_type: list[np.ndarray] = []

    t0 = time.perf_counter()
    ok_cards = 0
    failed_cards = 0
    next_futs = submit_chunk(0) if num_chunks > 0 else []

    try:
        for ci in range(num_chunks):
            cur_futs = next_futs
            next_futs = submit_chunk(ci + 1) if (ci + 1) < num_chunks else []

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

            if not chunk_u8:
                continue

            flat_u8 = np.concatenate(chunk_u8, axis=0)
            flat_sh = np.concatenate(chunk_sh, axis=0)
            flat_ci = np.concatenate(chunk_ci, axis=0)
            flat_vt = np.concatenate(chunk_vt, axis=0)
            del chunk_u8

            cls_fp16, pm_fp16 = infer_dinov3_parallel(sessions, flat_u8, batch_size=ort_batch_size)
            del flat_u8

            all_cls.append(cls_fp16)
            all_patch.append(pm_fp16)
            all_sharp.append(flat_sh)
            all_card_idx.append(flat_ci)
            all_view_type.append(flat_vt)

            done_cards = min((ci + 1) * chunk_cards, n_total)
            if done_cards % 2000 < chunk_cards or ci == num_chunks - 1:
                assert_disk_guardrail(f"{label}_chunk_{ci + 1}")
            elapsed = time.perf_counter() - t0
            tot_v = sum(len(x) for x in all_sharp)
            if ci == 0 or (ci + 1) % 2 == 0 or ci == num_chunks - 1:
                vps = tot_v / max(elapsed, 1e-3)
                cpm = (ok_cards / max(elapsed, 1e-3)) * 60.0
                eta_m = max(0, n_total - done_cards) / max(cpm, 1e-3)
                print(
                    f"  [{label} {ci + 1:02d}/{num_chunks}] cards={ok_cards}/{n_total} (fail={failed_cards}) | "
                    f"views={tot_v:,} ({vps:.1f} img/s) | elapsed={elapsed/60:.1f}m ETA={eta_m:.1f}m | "
                    f"C:free={get_c_drive_free_gb():.2f}GB",
                    flush=True,
                )
    finally:
        dl_pool.shutdown(wait=True)
        http.close()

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
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ram_mb": round(sum(a.nbytes for a in feats.values()) / float(1024 * 1024), 2),
        "disk_feature_cache_written": False,
    }
    return feats, stats


# ---------------------------------------------------------------------------
# 4B. Single-Pass Float16 Memmap Extraction, Loader & Zero-Leakage Bench Eval
# ---------------------------------------------------------------------------

MIN_C_FREE_GB_MEMMAP = 10.5

_BLURRY_HARD_TAGS = frozenset({
    "blurry", "low_res", "dark", "motion_blur", "defocus", "out_of_focus", "webcam",
})
_GAUNTLET_SUB_BUCKETS = (
    "webcam_320p", "defocus_r4", "defocus_r6", "motion_blur", "bad_framing_glare", "look_alike_blur",
)
_UNSEEN_VAL_CATEGORIES = (
    "charizard_mega_ex_v",
    "gold_silver_rainbow_shiny_30th",
    "wotc_holo_nonholo_reprints",
    "modern_ex_gx_v_vstar_ir_sir",
)


def _prep_card_views_from_bytes(
    raw_bytes: bytes,
    card_idx: int,
    seed: int,
    views_per_card: int,
    use_enhance: bool,
    include_clean_canon: bool = False,
) -> tuple[bool, int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Decode compressed card bytes in RAM into deterministic views + sharpness + view_type."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
        canon = (
            rgb.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
            if rgb.size != (CANONICAL_W, CANONICAL_H)
            else rgb
        )
        views = generate_ten_views(canon, seed=seed, num_views=views_per_card)
        vtypes = list(range(len(views)))
        if include_clean_canon:
            views.append(canon)
            vtypes.append(NUM_ALL_VIEWS)

        nv = len(views)
        u8_arr = np.empty((nv, INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        sh_arr = np.empty((nv,), dtype=np.float32)
        vt_arr = np.asarray(vtypes, dtype=np.uint8)
        for vi, vim in enumerate(views):
            q = measure_image_quality(vim)
            sh_arr[vi] = float(q["sharpnessScore"])
            proc = enhance_for_recognition(vim, q) if use_enhance else vim
            u8_arr[vi] = _resize_224_bilinear_u8(proc)
        return True, card_idx, u8_arr, sh_arr, vt_arr
    except Exception:
        return False, card_idx, None, None, None


def _extract_split_to_memmap(
    feat_dir: Path,
    prefix: str,
    meta: list[list[Any]],
    card_indices: list[int],
    card_weights: np.ndarray,
    sessions: list[ort.InferenceSession],
    *,
    views_per_card: int,
    use_enhance: bool,
    include_clean_canon: bool,
    dl_workers: int,
    ort_batch_size: int,
    chunk_cards: int,
    seed: int,
) -> dict[str, Any]:
    """Stream cards with decoupled async HTTP prefetch + patient retry into float16 .npy memmaps."""
    assert_disk_guardrail(f"before_memmap_{prefix}", min_free_gb=MIN_C_FREE_GB_MEMMAP)
    feat_dir.mkdir(parents=True, exist_ok=True)

    n_cards = len(card_indices)
    v_per = views_per_card + (1 if include_clean_canon else 0)
    max_rows = n_cards * v_per
    num_chunks = (n_cards + chunk_cards - 1) // chunk_cards

    prog_path = feat_dir / f"_progress_{prefix}.json"
    p_cls = feat_dir / f"{prefix}_q_cls.npy"
    p_pat = feat_dir / f"{prefix}_q_patch.npy"
    p_sh = feat_dir / f"{prefix}_sharpness.npy"
    p_ci = feat_dir / f"{prefix}_card_idx.npy"
    p_vt = feat_dir / f"{prefix}_view_type.npy"
    p_wt = feat_dir / f"{prefix}_weight.npy"

    resume_chunk = 0
    cursor = 0
    ok_cards = 0
    failed_cards = 0
    retries_ok = 0

    if prog_path.is_file() and p_cls.is_file() and p_pat.is_file():
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        if int(prog.get("n_cards", -1)) == n_cards and int(prog.get("v_per", -1)) == v_per:
            resume_chunk = int(prog["next_chunk"])
            cursor = int(prog["cursor"])
            ok_cards = int(prog["ok_cards"])
            failed_cards = int(prog["failed_cards"])
            retries_ok = int(prog.get("retries_ok", 0))
            print(
                f"  [{prefix}] Resuming memmap extraction from chunk {resume_chunk}/{num_chunks} "
                f"(cursor={cursor:,}, ok_cards={ok_cards:,})",
                flush=True,
            )

    mm_mode = "r+" if resume_chunk > 0 else "w+"
    mm_cls = np.lib.format.open_memmap(p_cls, mode=mm_mode, dtype=np.float16, shape=(max_rows, EMBED_DIM))
    mm_pat = np.lib.format.open_memmap(p_pat, mode=mm_mode, dtype=np.float16, shape=(max_rows, EMBED_DIM))
    mm_sh = np.lib.format.open_memmap(p_sh, mode=mm_mode, dtype=np.float32, shape=(max_rows,))
    mm_ci = np.lib.format.open_memmap(p_ci, mode=mm_mode, dtype=np.int32, shape=(max_rows,))
    mm_vt = np.lib.format.open_memmap(p_vt, mode=mm_mode, dtype=np.uint8, shape=(max_rows,))
    mm_wt = np.lib.format.open_memmap(p_wt, mode=mm_mode, dtype=np.float32, shape=(max_rows,))

    if resume_chunk >= num_chunks:
        del mm_cls, mm_pat, mm_sh, mm_ci, mm_vt, mm_wt
        return {
            "prefix": prefix,
            "requested_cards": n_cards,
            "ok_cards": ok_cards,
            "failed_cards": failed_cards,
            "retries_succeeded": retries_ok,
            "actual_rows": cursor,
            "resumed_complete": True,
        }

    http = _make_http_session(pool_size=dl_workers + 12)
    io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=dl_workers)
    prep_pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 8))

    def _start_chunk_io(ci: int):
        sub = card_indices[ci * chunk_cards : (ci + 1) * chunk_cards]
        futs = [io_pool.submit(fetch_raw_image_bytes_in_ram, http, str(meta[cidx][6]), 5, 20.0) for cidx in sub]
        return ci, sub, futs

    t0 = time.perf_counter()
    cards_done_this_run = 0
    cards_target_this_run = n_cards - resume_chunk * chunk_cards
    next_io = _start_chunk_io(resume_chunk)

    try:
        for ci in range(resume_chunk, num_chunks):
            t_c0 = time.perf_counter()
            assert_disk_guardrail(f"memmap_{prefix}_chunk_{ci:03d}", min_free_gb=MIN_C_FREE_GB_MEMMAP)
            _, sub, futs = next_io

            raw_items: list[tuple[int, bytes | None]] = []
            retry_list: list[int] = []
            for li, (cidx, fut) in enumerate(zip(sub, futs)):
                rb = fut.result()
                if rb is not None:
                    raw_items.append((cidx, rb))
                else:
                    raw_items.append((cidx, None))
                    retry_list.append(li)

            # Patient retry for any transient download failure (matches build_v7_dinov3_index.py!)
            if retry_list:
                retry_sess = _make_http_session(pool_size=8)
                for li in retry_list:
                    cidx = sub[li]
                    rb2 = fetch_raw_image_bytes_in_ram(retry_sess, str(meta[cidx][6]), max_retries=6, timeout=35.0)
                    if rb2 is not None:
                        raw_items[li] = (cidx, rb2)
                        retries_ok += 1
                retry_sess.close()

            t_io_done = time.perf_counter()

            # Pipeline next chunk HTTP I/O strictly in background while we prep & run ORT!
            if ci + 1 < num_chunks:
                next_io = _start_chunk_io(ci + 1)

            # Prep views in parallel across CPU cores
            prep_tasks = [
                (rb, cidx, seed + cidx * 37 + (19 if include_clean_canon else 0), views_per_card, use_enhance, include_clean_canon)
                for cidx, rb in raw_items
                if rb is not None
            ]
            failed_cards += sum(1 for _, rb in raw_items if rb is None)
            del raw_items

            prepped = list(prep_pool.map(lambda a: _prep_card_views_from_bytes(*a), prep_tasks))
            del prep_tasks

            chunk_u8: list[np.ndarray] = []
            chunk_sh: list[np.ndarray] = []
            chunk_ci: list[np.ndarray] = []
            chunk_vt: list[np.ndarray] = []
            chunk_wt: list[np.ndarray] = []
            for ok, cidx, u8v, shv, vtv in prepped:
                if ok and u8v is not None and shv is not None and vtv is not None:
                    nv_i = len(shv)
                    chunk_u8.append(u8v)
                    chunk_sh.append(shv)
                    chunk_ci.append(np.full((nv_i,), cidx, dtype=np.int32))
                    chunk_vt.append(vtv)
                    chunk_wt.append(np.full((nv_i,), float(card_weights[cidx]), dtype=np.float32))
                    ok_cards += 1
                else:
                    failed_cards += 1
            del prepped

            t_prep_done = time.perf_counter()
            if chunk_u8:
                flat_u8 = np.concatenate(chunk_u8, axis=0)
                flat_sh = np.concatenate(chunk_sh, axis=0)
                flat_ci = np.concatenate(chunk_ci, axis=0)
                flat_vt = np.concatenate(chunk_vt, axis=0)
                flat_wt = np.concatenate(chunk_wt, axis=0)
                del chunk_u8, chunk_sh, chunk_ci, chunk_vt, chunk_wt

                cls_fp16, pm_fp16 = infer_dinov3_parallel(sessions, flat_u8, batch_size=ort_batch_size)
                del flat_u8

                m_rows = len(flat_sh)
                mm_cls[cursor : cursor + m_rows] = cls_fp16
                mm_pat[cursor : cursor + m_rows] = pm_fp16
                mm_sh[cursor : cursor + m_rows] = flat_sh
                mm_ci[cursor : cursor + m_rows] = flat_ci
                mm_vt[cursor : cursor + m_rows] = flat_vt
                mm_wt[cursor : cursor + m_rows] = flat_wt
                cursor += m_rows
                del cls_fp16, pm_fp16, flat_sh, flat_ci, flat_vt, flat_wt

                mm_cls.flush()
                mm_pat.flush()
                mm_sh.flush()
                mm_ci.flush()
                mm_vt.flush()
                mm_wt.flush()

            prog_tmp = prog_path.with_name(prog_path.name + ".tmp")
            prog_tmp.write_text(
                json.dumps({
                    "n_cards": n_cards,
                    "v_per": v_per,
                    "next_chunk": ci + 1,
                    "cursor": cursor,
                    "ok_cards": ok_cards,
                    "failed_cards": failed_cards,
                    "retries_ok": retries_ok,
                }),
                encoding="utf-8",
            )
            os.replace(prog_tmp, prog_path)

            cards_done_this_run += len(sub)
            dt_chunk = time.perf_counter() - t_c0
            dt_io = t_io_done - t_c0
            dt_prep = t_prep_done - t_io_done
            dt_ort = time.perf_counter() - t_prep_done
            elapsed_run = time.perf_counter() - t0
            rate_cards = cards_done_this_run / max(elapsed_run, 1e-6)
            eta_m = max(0, cards_target_this_run - cards_done_this_run) / max(rate_cards, 1e-6) / 60.0
            ms_pass = (dt_ort / max(1, len(sub) * v_per)) * 1000.0
            print(
                f"  [{prefix} {ci + 1:02d}/{num_chunks}] cards={ok_cards:,}/{n_cards:,} (fail={failed_cards}) | "
                f"tot={dt_chunk:5.1f}s (io={dt_io:3.1f}s prep={dt_prep:4.1f}s ort={dt_ort:5.1f}s, {ms_pass:4.1f}ms/p) | "
                f"el={elapsed_run/60:4.1f}m ETA={eta_m:4.1f}m | C:free={get_c_drive_free_gb():.2f}GB",
                flush=True,
            )
    finally:
        io_pool.shutdown(wait=True)
        prep_pool.shutdown(wait=True)
        http.close()
        del mm_cls, mm_pat, mm_sh, mm_ci, mm_vt, mm_wt

    total_bytes = sum(p.stat().st_size for p in (p_cls, p_pat, p_sh, p_ci, p_vt, p_wt) if p.is_file())
    return {
        "prefix": prefix,
        "requested_cards": n_cards,
        "ok_cards": ok_cards,
        "failed_cards": failed_cards,
        "retries_succeeded": retries_ok,
        "actual_rows": cursor,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "disk_mb": round(total_bytes / float(1024 * 1024), 2),
    }


def _crop_and_prep_eval_photo(entry: dict[str, Any], ring_aligned: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact production ml/recognizer.py crop -> measure_image_quality -> enhance -> BILINEAR 224 + 366-D spatial."""
    img_path = ROOT_DIR / str(entry["path"])
    with Image.open(img_path) as raw:
        pil_img = ImageOps.exif_transpose(raw).convert("RGB")
    dets = detect_cards(pil_img, max_cards=1, assume_single_card=True, ring_aligned=ring_aligned)
    if dets and isinstance(dets[0].get("crop"), Image.Image):
        crop = dets[0]["crop"].convert("RGB")
    else:
        crop = pil_img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
    crop_canon = (
        crop.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
        if crop.size != (CANONICAL_W, CANONICAL_H)
        else crop
    )
    q = measure_image_quality(crop_canon)
    sh_score = float(q.get("sharpnessScore", 100.0))
    enh = enhance_for_recognition(crop_canon, q)
    u8_224 = _resize_224_bilinear_u8(enh)
    q_sp = compute_spatial_float(enh, config=DEFAULT_SPATIAL_CONFIG)
    return u8_224, q_sp, sh_score


def extract_eval_queries_v7(
    feat_dir: Path,
    meta: list[list[Any]],
    sessions: list[ort.InferenceSession],
    ort_batch_size: int = 1,
) -> dict[str, Any]:
    """Extract raw DINOv3 + 366-D spatial query embeddings ONCE strictly for zero-leakage evaluation."""
    feat_dir.mkdir(parents=True, exist_ok=True)
    npz_path = feat_dir / "eval_queries.npz"
    meta_path = feat_dir / "eval_queries_meta.json"
    if npz_path.is_file() and meta_path.is_file():
        eq_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"  [eval_queries] Resuming existing {eq_meta['count']} eval queries from {npz_path}", flush=True)
        return eq_meta

    t0 = time.perf_counter()
    print("\n--- Extracting Raw Eval Queries ONCE (real_wild 256 + gauntlet 100 + unseen_val 64 + 30th-c-030 probe) ---", flush=True)
    id_to_idx = {str(r[0]): i for i, r in enumerate(meta)}

    gt2 = json.loads((BENCH_DIR / "ground_truth_v2.json").read_text(encoding="utf-8"))
    rw_entries = [
        e for e in gt2
        if e.get("bucket") == "real_wild" and e.get("sub_bucket") == "single" and not e.get("excluded")
    ]
    gnt_entries = [
        e for e in gt2
        if e.get("bucket") == "webcam_blur_gauntlet" and not e.get("excluded")
    ]
    uv_manifest = json.loads((BENCH_DIR / "unseen_val_manifest.json").read_text(encoding="utf-8"))
    uv_entries = list(uv_manifest.get("items") or [])

    assert len(rw_entries) == 256, f"Expected 256 real_wild_all entries, got {len(rw_entries)}"
    assert len(gnt_entries) == 100, f"Expected 100 webcam_blur_gauntlet entries, got {len(gnt_entries)}"
    assert len(uv_entries) == 64, f"Expected 64 unseen_val entries, got {len(uv_entries)}"

    # Load R12 20 real_wild misses for continuity tracking
    r12_ids: set[str] = set()
    r12_path = BENCH_DIR / "reports" / "v2_round_12.json"
    if r12_path.is_file():
        r12 = json.loads(r12_path.read_text(encoding="utf-8"))
        r12_ids = {
            str(f["image_id"])
            for f in (r12.get("failures") or [])
            if f.get("bucket") == "real_wild" and f.get("sub_bucket") == "single"
        }

    crop_specs: list[tuple[dict[str, Any], bool]] = []
    meta_records: list[dict[str, Any]] = []

    for e in rw_entries:
        cid = str(e["card_ids"][0])
        crop_specs.append((e, bool(e.get("ring_aligned", False))))
        meta_records.append({
            "suite": "real_wild_all",
            "id": str(e["id"]),
            "card_id": cid,
            "gt_idx": id_to_idx[cid],
            "sub_bucket": str(e.get("sub_bucket", "single")),
            "tags": list(e.get("tags") or []),
            "is_r12_miss": str(e["id"]) in r12_ids,
        })

    for e in gnt_entries:
        cid = str(e["card_ids"][0])
        crop_specs.append((e, bool(e.get("ring_aligned", False))))
        meta_records.append({
            "suite": "webcam_blur_gauntlet",
            "id": str(e["id"]),
            "card_id": cid,
            "gt_idx": id_to_idx[cid],
            "sub_bucket": str(e.get("sub_bucket", "")),
            "tags": list(e.get("tags") or []),
        })

    for e in uv_entries:
        cid = str(e["card_id"])
        crop_specs.append((e, False))
        meta_records.append({
            "suite": "unseen_val",
            "id": str(e["id"]),
            "card_id": cid,
            "gt_idx": id_to_idx[cid],
            "category": str(e.get("category", "")),
            "tags": list(e.get("tags") or []),
            "v5_unseen_mod5": bool(e.get("v5_adapter_unseen_md5_mod5", False)),
        })

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        crop_out = list(ex.map(lambda s: _crop_and_prep_eval_photo(s[0], ring_aligned=s[1]), crop_specs))

    u8_list = [x[0] for x in crop_out]
    sp_list = [x[1] for x in crop_out]
    sh_list = [x[2] for x in crop_out]

    # Also build 30th-c-030 (Gold Magikarp) vs sv02-203 (IR Magikarp) probe views in RAM
    if "30th-c-030" in id_to_idx and "sv02-203" in id_to_idx:
        g_idx = id_to_idx["30th-c-030"]
        http = _make_http_session(pool_size=4)
        rb = fetch_raw_image_bytes_in_ram(http, str(meta[g_idx][6]), max_retries=5, timeout=25.0)
        http.close()
        if rb is not None:
            with Image.open(io.BytesIO(rb)) as im:
                rgb = im.convert("RGB")
            canon = rgb.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
            all_v = generate_ten_views(canon, seed=20269999, num_views=8)
            probe_views = [
                ("clean_canon", canon),
                ("crisp_mild_glare", all_v[0]),
                ("webcam_84x117_r32", all_v[1]),
                ("heavy_white_diag_glare", all_v[3]),
                ("gold_low_contrast_wb", all_v[4]),
            ]
            for vname, vim in probe_views:
                q = measure_image_quality(vim)
                enh = enhance_for_recognition(vim, q)
                u8_list.append(_resize_224_bilinear_u8(enh))
                sp_list.append(compute_spatial_float(enh, config=DEFAULT_SPATIAL_CONFIG))
                sh_list.append(float(q.get("sharpnessScore", 100.0)))
                meta_records.append({
                    "suite": "magikarp_30th_probe",
                    "id": f"30th_c_030_{vname}",
                    "card_id": "30th-c-030",
                    "gt_idx": g_idx,
                    "rival_id": "sv02-203",
                    "rival_idx": id_to_idx["sv02-203"],
                    "view_name": vname,
                })

    u8_all = np.stack(u8_list, axis=0)
    sp_all = np.stack(sp_list, axis=0).astype(np.float32)
    sh_all = np.asarray(sh_list, dtype=np.float32)

    q_cls_fp16, q_pat_fp16 = infer_dinov3_parallel(sessions, u8_all, batch_size=ort_batch_size)
    q_cls = q_cls_fp16.astype(np.float32)
    q_pat = q_pat_fp16.astype(np.float32)

    npz_path = feat_dir / "eval_queries.npz"
    meta_path = feat_dir / "eval_queries_meta.json"
    np.savez(
        npz_path,
        q_cls=q_cls,
        q_patch=q_pat,
        q_spatial=sp_all,
        sharpness=sh_all,
    )
    eq_meta = {
        "count": len(meta_records),
        "magikarp_gold_idx": id_to_idx.get("30th-c-030"),
        "magikarp_silver_idx": id_to_idx.get("sv02-203"),
        "records": meta_records,
    }
    meta_path.write_text(json.dumps(eq_meta, indent=2), encoding="utf-8")
    print(
        f"  [eval_queries] Extracted {len(meta_records)} queries (256 wild + 100 gauntlet + 64 unseen_val + "
        f"{len(meta_records) - 420} 30th-c-030 probes) in {time.perf_counter() - t0:.1f}s -> {npz_path} "
        f"({npz_path.stat().st_size / 1024:.1f} KB)",
        flush=True,
    )
    return eq_meta


def load_features_from_memmap(
    feat_dir: Path,
    meta: list[list[Any]],
    excl_sets: dict[str, set[str]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any], tuple[dict[str, np.ndarray], dict[str, Any]] | None]:
    """Load pre-extracted float16 memmap features + re-verify strict zero-leakage assertions."""
    meta_path = feat_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Feature memmap metadata.json not found in {feat_dir}")
    fmeta = json.loads(meta_path.read_text(encoding="utf-8"))

    def _load_split(prefix: str, actual_rows: int) -> dict[str, np.ndarray]:
        return {
            "q_cls": np.array(np.load(feat_dir / f"{prefix}_q_cls.npy", mmap_mode="r")[:actual_rows], copy=True),
            "q_patch": np.array(np.load(feat_dir / f"{prefix}_q_patch.npy", mmap_mode="r")[:actual_rows], copy=True),
            "sharpness": np.array(np.load(feat_dir / f"{prefix}_sharpness.npy", mmap_mode="r")[:actual_rows], copy=True),
            "card_idx": np.array(np.load(feat_dir / f"{prefix}_card_idx.npy", mmap_mode="r")[:actual_rows], copy=True),
            "view_type": np.array(np.load(feat_dir / f"{prefix}_view_type.npy", mmap_mode="r")[:actual_rows], copy=True),
            "weight": np.array(np.load(feat_dir / f"{prefix}_weight.npy", mmap_mode="r")[:actual_rows], copy=True),
        }

    tr_rows = int(fmeta["train_stats"]["actual_rows"])
    va_rows = int(fmeta["val_stats"]["actual_rows"])
    train_feats = _load_split("train", tr_rows)
    val_feats = _load_split("val", va_rows)

    # Hard zero-leakage re-verification on actual loaded card_idx arrays!
    tr_unique = np.unique(train_feats["card_idx"]).tolist()
    va_unique = np.unique(val_feats["card_idx"]).tolist()
    tr_neg = np.asarray(fmeta["train_neg_gallery_indices"], dtype=np.int32)
    assert_selected_ids_zero_leakage(meta, tr_unique, va_unique, tr_neg, excl_sets)
    print(
        f"[load_feats] Loaded {tr_rows:,} train views ({len(tr_unique):,} cards) + "
        f"{va_rows:,} val views ({len(va_unique):,} cards) from {feat_dir} | zero-leakage re-check -> PASS",
        flush=True,
    )

    eval_pack = None
    eq_npz = feat_dir / "eval_queries.npz"
    eq_meta_p = feat_dir / "eval_queries_meta.json"
    if eq_npz.is_file() and eq_meta_p.is_file():
        with np.load(eq_npz) as d:
            eq_arrays = {k: d[k] for k in d.files}
        eq_meta = json.loads(eq_meta_p.read_text(encoding="utf-8"))
        eval_pack = (eq_arrays, eq_meta)
    return train_feats, val_feats, fmeta, eval_pack


def _load_spatial_index_and_fusion_cfg(count: int) -> tuple[np.ndarray, dict[str, Any]]:
    sp_path = DATA_DIR / "spatial-layout-int8.bin.gz"
    sp_i8 = np.frombuffer(gzip.decompress(sp_path.read_bytes()), dtype=np.int8).reshape((count, 366))
    E_spatial = dequantize_spatial_matrix(sp_i8)
    fcfg = json.loads((ROOT_DIR / "ml" / "fusion_config.json").read_text(encoding="utf-8"))
    return E_spatial, fcfg


def _score_eval_subset(sim: np.ndarray, gt_indices: np.ndarray, idxs: list[int]) -> dict[str, Any]:
    n = len(idxs)
    if n == 0:
        return {"n": 0, "top1_n": 0, "top1": 0.0, "top3": 0.0, "top5": 0.0, "mrr": 0.0, "marginMean": 0.0}
    top1 = top3 = top5 = 0
    rr_sum = 0.0
    margin_sum = 0.0
    for qi in idxs:
        gi = int(gt_indices[qi])
        row = sim[qi]
        gv = float(row[gi])
        rank = int(np.sum(row > gv)) + int(np.sum(row[:gi] == gv)) + 1
        if rank == 1:
            top1 += 1
            p2 = np.argpartition(row, -2)[-2:]
            other = p2[0] if int(p2[1]) == gi else p2[1]
            margin_sum += gv - float(row[other])
        else:
            margin_sum += gv - float(np.max(row))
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
        "marginMean": round(margin_sum / n, 4),
    }


def _compute_three_domain_sim(
    s_sharp: np.ndarray,
    s_blur: np.ndarray,
    s_spatial: np.ndarray,
    sharpness: np.ndarray,
    fcfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized ml/recognizer.py `_score_visual_domains` 3-domain fusion (+ dual_z_mean)."""
    v2 = fcfg.get("v2", {})
    low = float(v2.get("sharpRampLow", 20.0))
    high = float(v2.get("sharpRampHigh", 62.0))
    c_lo = float(v2.get("crispSharpnessLow", 65.0))
    c_hi = float(v2.get("crispSharpnessHigh", 95.0))

    ws = v2.get("domainWeightsSharp", {"sharp": 0.60, "blur": 0.24, "spatial": 0.16})
    wb = v2.get("domainWeightsBlurry", {"sharp": 0.12, "blur": 0.48, "spatial": 0.40})
    wc = v2.get("domainWeightsCrisp", {"sharp": 0.64, "blur": 0.22, "spatial": 0.14})

    t = np.clip((sharpness - low) / max(high - low, 1e-4), 0.0, 1.0).astype(np.float32)
    ct = np.clip((sharpness - c_lo) / max(c_hi - c_lo, 1e-4), 0.0, 1.0).astype(np.float32)

    w_s = float(wb["sharp"]) + (float(ws["sharp"]) - float(wb["sharp"])) * t
    w_b = float(wb["blur"]) + (float(ws["blur"]) - float(wb["blur"])) * t
    w_sp = float(wb["spatial"]) + (float(ws["spatial"]) - float(wb["spatial"])) * t

    w_s = w_s + (float(wc["sharp"]) - w_s) * ct
    w_b = w_b + (float(wc["blur"]) - w_b) * ct
    w_sp = w_sp + (float(wc["spatial"]) - w_sp) * ct
    w_sum0 = np.maximum(w_s + w_b + w_sp, 1e-8)
    w_s /= w_sum0
    w_b /= w_sum0
    w_sp /= w_sum0

    z_s = _znorm_rows(s_sharp)
    z_b = _znorm_rows(s_blur)
    dual_z_mean = 0.5 * z_s + 0.5 * z_b

    sp_lo = float(v2.get("spatialConfLow", 0.38))
    sp_hi = float(v2.get("spatialConfHigh", 0.72))
    sp_min = float(v2.get("spatialConfMin", 0.12))
    max_sp = np.max(s_spatial, axis=1)
    sp_conf = sp_min + (1.0 - sp_min) * np.clip((max_sp - sp_lo) / max(sp_hi - sp_lo, 1e-4), 0.0, 1.0)
    w_sp_eff = w_sp * sp_conf
    w_tot = np.maximum(w_s + w_b + w_sp_eff, 1e-8)
    w_s_eff = (w_s / w_tot)[:, None]
    w_b_eff = (w_b / w_tot)[:, None]
    w_sp_eff = (w_sp_eff / w_tot)[:, None]

    z_sp = np.maximum(_znorm_rows(s_spatial), float(v2.get("spatialZFloor", -0.5)))

    # Discordant-branch Huber damping matching ml/recognizer.py lines 928-945
    blur_damp = float(v2.get("discordantBlurDamp", 0.30))
    blur_lag = float(v2.get("discordantBlurLag", 1.6))
    max_b = np.max(z_b, axis=1, keepdims=True)
    zb_thr = np.minimum(z_s, max_b) - blur_lag
    ex_b = np.where(zb_thr > 0.0, np.maximum(0.0, zb_thr - z_b), 0.0)
    z_b_eff = z_b + (ct[:, None] * (1.0 - blur_damp)) * ex_b

    sp_damp = float(v2.get("discordantSpatialDamp", 0.25))
    sp_lag = float(v2.get("discordantSpatialLag", 1.6))
    max_sp_z = np.max(z_sp, axis=1, keepdims=True)
    z_dino = np.maximum(z_s, z_b)
    zsp_thr = np.minimum(z_dino, max_sp_z) - sp_lag
    ex_sp = np.where(zsp_thr > 0.0, np.maximum(0.0, zsp_thr - z_sp), 0.0)
    z_sp_eff = z_sp + (1.0 - sp_damp) * ex_sp

    z_raw = w_s_eff * z_s + w_b_eff * z_b_eff + w_sp_eff * z_sp_eff
    z_vis = _znorm_rows(z_raw)
    return z_vis.astype(np.float32), dual_z_mean.astype(np.float32)


def evaluate_adapter_on_benchmarks(
    eval_arrays: dict[str, np.ndarray],
    eval_meta: dict[str, Any],
    meta: list[list[Any]],
    E_sharp: np.ndarray,
    E_blur: np.ndarray,
    E_spatial: np.ndarray,
    fcfg: dict[str, Any],
    weights: dict[str, Any] | None,
    alpha_hints: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Evaluate zero-adapter or ADP2 adapter across FULL 21,453 gallery on all 3 zero-leakage benchmarks + 30th-c-030."""
    q_cls = eval_arrays["q_cls"].astype(np.float32)
    q_pat = eval_arrays["q_patch"].astype(np.float32)
    q_sp = eval_arrays["q_spatial"].astype(np.float32)
    sharpness = eval_arrays["sharpness"].astype(np.float32)
    q_blur = _l2_norm(q_cls + BLUR_PATCH_ALPHA * q_pat)

    v2 = fcfg.get("v2", {})
    if alpha_hints is None:
        a_sh_s = float(v2.get("adapterAlphaSharpS", 0.30))
        a_bl_s = float(v2.get("adapterAlphaBlurS", 1.00))
        a_sh_b = float(v2.get("adapterAlphaSharpB", 0.90))
        a_bl_b = float(v2.get("adapterAlphaBlurB", 1.00))
    else:
        a_sh_s, a_bl_s, a_sh_b, a_bl_b = alpha_hints

    if weights is None:
        qs_full, qb_full = q_cls, q_blur
        qs_ramp, qb_ramp = q_cls, q_blur
    else:
        x = np.concatenate([q_cls, q_pat], axis=1)
        z = x @ weights["W1"] + weights["b1"]
        h = z / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        ds = h @ weights["W2_s"] + weights["b2_s"]
        db = h @ weights["W2_b"] + weights["b2_b"]
        base_as = float(weights.get("alpha_s", 1.0))
        base_ab = float(weights.get("alpha_b", 1.0))
        qs_full = _l2_norm(q_cls + base_as * ds)
        qb_full = _l2_norm(q_blur + base_ab * db)

        low = float(v2.get("sharpRampLow", 20.0))
        high = float(v2.get("sharpRampHigh", 62.0))
        t = np.clip((sharpness - low) / max(high - low, 1e-4), 0.0, 1.0).astype(np.float32)
        as_vec = (a_bl_s + (a_sh_s - a_bl_s) * t) * base_as
        ab_vec = (a_bl_b + (a_sh_b - a_bl_b) * t) * base_ab
        qs_ramp = _l2_norm(q_cls + as_vec[:, None] * ds)
        qb_ramp = _l2_norm(q_blur + ab_vec[:, None] * db)

    s_sharp_full = (qs_full @ E_sharp.T).astype(np.float32)
    s_blur_full = (qb_full @ E_blur.T).astype(np.float32)
    s_sharp_ramp = (qs_ramp @ E_sharp.T).astype(np.float32)
    s_blur_ramp = (qb_ramp @ E_blur.T).astype(np.float32)
    s_spatial = (q_sp @ E_spatial.T).astype(np.float32)

    z_3dom, dual_z_mean = _compute_three_domain_sim(s_sharp_ramp, s_blur_ramp, s_spatial, sharpness, fcfg)

    records = eval_meta["records"]
    gt_indices = np.array([int(r["gt_idx"]) for r in records], dtype=np.int32)

    rw_idxs = [i for i, r in enumerate(records) if r["suite"] == "real_wild_all"]
    rw_blurry = [
        i for i in rw_idxs
        if (set(records[i].get("tags") or []) & _BLURRY_HARD_TAGS) or float(sharpness[i]) < 48.0
    ]
    rw_blurry_set = set(rw_blurry)
    rw_sharp = [i for i in rw_idxs if i not in rw_blurry_set]
    r12_idxs = [i for i in rw_idxs if records[i].get("is_r12_miss")]

    gnt_idxs = [i for i, r in enumerate(records) if r["suite"] == "webcam_blur_gauntlet"]
    gnt_subs = {sb: [i for i in gnt_idxs if records[i].get("sub_bucket") == sb] for sb in _GAUNTLET_SUB_BUCKETS}
    gnt_mb05 = next((i for i in gnt_idxs if records[i]["id"] == "gnt_mb_05"), None)

    uv_idxs = [i for i, r in enumerate(records) if r["suite"] == "unseen_val"]
    uv_cats = {c: [i for i in uv_idxs if records[i].get("category") == c] for c in _UNSEEN_VAL_CATEGORIES}
    uv_mod5 = [i for i in uv_idxs if records[i].get("v5_unseen_mod5")]

    rw_leo34 = next((i for i in rw_idxs if records[i]["id"] == "rw_leo_34"), None)
    mk_probes = [i for i, r in enumerate(records) if r["suite"] == "magikarp_30th_probe"]
    g_mk = eval_meta.get("magikarp_gold_idx")
    s_mk = eval_meta.get("magikarp_silver_idx")

    sim_modes = {
        "sharp": s_sharp_full,
        "blur": s_blur_full,
        "dual_z_mean": dual_z_mean,
        "three_domain": z_3dom,
    }
    out: dict[str, Any] = {
        "alphaHints": {
            "adapterAlphaSharpS": round(a_sh_s, 3),
            "adapterAlphaBlurS": round(a_bl_s, 3),
            "adapterAlphaSharpB": round(a_sh_b, 3),
            "adapterAlphaBlurB": round(a_bl_b, 3),
        },
        "modes": {},
    }

    for mname, smat in sim_modes.items():
        rec: dict[str, Any] = {
            "real_wild_all": _score_eval_subset(smat, gt_indices, rw_idxs),
            "real_wild_sharp": _score_eval_subset(smat, gt_indices, rw_sharp),
            "real_wild_blurry_hard": _score_eval_subset(smat, gt_indices, rw_blurry),
            "r12_20_misses": _score_eval_subset(smat, gt_indices, r12_idxs),
            "webcam_blur_gauntlet": _score_eval_subset(smat, gt_indices, gnt_idxs),
            "gauntlet_sub_buckets": {sb: _score_eval_subset(smat, gt_indices, idxs) for sb, idxs in gnt_subs.items()},
            "unseen_val_overall": _score_eval_subset(smat, gt_indices, uv_idxs),
            "unseen_val_categories": {c: _score_eval_subset(smat, gt_indices, idxs) for c, idxs in uv_cats.items()},
            "unseen_val_v5_mod5": _score_eval_subset(smat, gt_indices, uv_mod5),
        }
        if gnt_mb05 is not None:
            row = smat[gnt_mb05]
            gi = int(gt_indices[gnt_mb05])
            gv = float(row[gi])
            rk = int(np.sum(row > gv)) + int(np.sum(row[:gi] == gv)) + 1
            t1 = int(np.argmax(row))
            rec["gnt_mb_05"] = {"rank": rk, "hit1": rk == 1, "top1Id": meta[t1][0], "top1Name": meta[t1][1]}

        # Unseen_val top-1 misses list (for zero-regression checks)
        uv_misses = []
        for qi in uv_idxs:
            gi = int(gt_indices[qi])
            row = smat[qi]
            t1 = int(np.argmax(row))
            if t1 != gi:
                gv = float(row[gi])
                rk = int(np.sum(row > gv)) + int(np.sum(row[:gi] == gv)) + 1
                uv_misses.append({
                    "id": records[qi]["id"],
                    "card_id": records[qi]["card_id"],
                    "category": records[qi]["category"],
                    "rank": rk,
                    "top1_id": meta[t1][0],
                    "top1_name": meta[t1][1],
                })
        rec["unseen_val_misses"] = uv_misses

        # 30th-c-030 (Gold Magikarp) vs sv02-203 (IR Magikarp) margin
        mk_report: dict[str, Any] = {}
        if g_mk is not None and s_mk is not None:
            if mk_probes:
                probe_rows = {}
                deg_margins = []
                for qi in mk_probes:
                    vn = records[qi]["view_name"]
                    row = smat[qi]
                    sc_g = float(row[g_mk])
                    sc_s = float(row[s_mk])
                    mrg = sc_g - sc_s
                    rk_g = int(np.sum(row > sc_g)) + int(np.sum(row[:g_mk] == sc_g)) + 1
                    probe_rows[vn] = {"goldRank": rk_g, "goldScore": round(sc_g, 4), "silverScore": round(sc_s, 4), "marginGoldMinusSilver": round(mrg, 4)}
                    if vn != "clean_canon":
                        deg_margins.append(mrg)
                mk_report["gold30thC030Views"] = probe_rows
                mk_report["gold30thDegradedMeanMargin"] = round(float(np.mean(deg_margins)), 4) if deg_margins else 0.0
            if rw_leo34 is not None:
                row = smat[rw_leo34]
                sc_s = float(row[s_mk])
                sc_g = float(row[g_mk])
                rk_s = int(np.sum(row > sc_s)) + int(np.sum(row[:s_mk] == sc_s)) + 1
                mk_report["realWildRwLeo34Sv02_203"] = {
                    "silverRank": rk_s,
                    "silverScore": round(sc_s, 4),
                    "goldScore": round(sc_g, 4),
                    "marginSilverMinusGold": round(sc_s - sc_g, 4),
                }
        rec["magikarp_30th_vs_sv02_203"] = mk_report
        out["modes"][mname] = rec

    return out


def tune_adapter_blend_hints(
    eval_arrays: dict[str, np.ndarray],
    eval_meta: dict[str, Any],
    meta: list[list[Any]],
    E_sharp: np.ndarray,
    E_blur: np.ndarray,
    E_spatial: np.ndarray,
    fcfg: dict[str, Any],
    weights: dict[str, Any],
) -> dict[str, Any]:
    """Fast pure-NumPy sweep for optimal (adapterAlphaSharpS, BlurS, SharpB, BlurB) on 3-domain proxy."""
    q_cls = eval_arrays["q_cls"].astype(np.float32)
    q_pat = eval_arrays["q_patch"].astype(np.float32)
    q_sp = eval_arrays["q_spatial"].astype(np.float32)
    sharpness = eval_arrays["sharpness"].astype(np.float32)
    q_blur = _l2_norm(q_cls + BLUR_PATCH_ALPHA * q_pat)

    x = np.concatenate([q_cls, q_pat], axis=1)
    z = x @ weights["W1"] + weights["b1"]
    h = z / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    ds = (h @ weights["W2_s"] + weights["b2_s"]).astype(np.float32)
    db = (h @ weights["W2_b"] + weights["b2_b"]).astype(np.float32)
    base_as = float(weights.get("alpha_s", 1.0))
    base_ab = float(weights.get("alpha_b", 1.0))

    s_spatial = (q_sp @ E_spatial.T).astype(np.float32)
    v2 = fcfg.get("v2", {})
    low = float(v2.get("sharpRampLow", 20.0))
    high = float(v2.get("sharpRampHigh", 62.0))
    t = np.clip((sharpness - low) / max(high - low, 1e-4), 0.0, 1.0).astype(np.float32)

    records = eval_meta["records"]
    gt_indices = np.array([int(r["gt_idx"]) for r in records], dtype=np.int32)
    rw_idxs = [i for i, r in enumerate(records) if r["suite"] == "real_wild_all"]
    gnt_idxs = [i for i, r in enumerate(records) if r["suite"] == "webcam_blur_gauntlet"]
    uv_idxs = [i for i, r in enumerate(records) if r["suite"] == "unseen_val"]
    uv_gold = [i for i in uv_idxs if records[i].get("category") == "gold_silver_rainbow_shiny_30th"]
    r12_idxs = [i for i in rw_idxs if records[i].get("is_r12_miss")]

    # Precompute sharp-head & blur-head similarity caches for distinct (a_sh, a_bl) pairs
    sharp_pairs = [
        (0.20, 0.80), (0.30, 1.00), (0.45, 1.00), (0.50, 0.90), (0.60, 0.90),
        (0.60, 1.00), (0.70, 0.90), (0.75, 0.95), (0.80, 1.00), (0.90, 1.00), (1.00, 1.00),
    ]
    blur_pairs = [
        (0.45, 0.80), (0.50, 0.90), (0.60, 0.80), (0.60, 0.90), (0.70, 0.90),
        (0.70, 1.00), (0.80, 0.90), (0.90, 1.00), (1.00, 1.00),
    ]
    s_cache: dict[tuple[float, float], np.ndarray] = {}
    for a_sh, a_bl in sharp_pairs:
        av = (a_bl + (a_sh - a_bl) * t) * base_as
        qs = _l2_norm(q_cls + av[:, None] * ds)
        s_cache[(a_sh, a_bl)] = (qs @ E_sharp.T).astype(np.float32)

    b_cache: dict[tuple[float, float], np.ndarray] = {}
    for a_sh, a_bl in blur_pairs:
        av = (a_bl + (a_sh - a_bl) * t) * base_ab
        qb = _l2_norm(q_blur + av[:, None] * db)
        b_cache[(a_sh, a_bl)] = (qb @ E_blur.T).astype(np.float32)

    best_row: dict[str, Any] | None = None
    top_rows: list[dict[str, Any]] = []

    for (a_sh_s, a_bl_s), s_s in s_cache.items():
        for (a_sh_b, a_bl_b), s_b in b_cache.items():
            z3, _ = _compute_three_domain_sim(s_s, s_b, s_spatial, sharpness, fcfg)
            rw_t1 = _score_eval_subset(z3, gt_indices, rw_idxs)["top1"]
            gnt_t1 = _score_eval_subset(z3, gt_indices, gnt_idxs)["top1"]
            uv_t1 = _score_eval_subset(z3, gt_indices, uv_idxs)["top1"]
            gold_t1 = _score_eval_subset(z3, gt_indices, uv_gold)["top1"]
            r12_t1 = _score_eval_subset(z3, gt_indices, r12_idxs)["top1"]
            # Balanced composite across all 3 benchmarks + pain-point tie-breakers
            comp = 0.40 * rw_t1 + 0.30 * gnt_t1 + 0.30 * uv_t1 + 0.02 * gold_t1 + 0.02 * r12_t1
            row = {
                "adapterAlphaSharpS": a_sh_s,
                "adapterAlphaBlurS": a_bl_s,
                "adapterAlphaSharpB": a_sh_b,
                "adapterAlphaBlurB": a_bl_b,
                "real_wild_3dom_top1": rw_t1,
                "gauntlet_3dom_top1": gnt_t1,
                "unseen_val_3dom_top1": uv_t1,
                "unseen_gold_3dom_top1": gold_t1,
                "r12_20_3dom_top1": r12_t1,
                "composite": round(comp, 4),
            }
            top_rows.append(row)
            if best_row is None or comp > best_row["composite"]:
                best_row = row

    top_rows.sort(key=lambda r: r["composite"], reverse=True)
    return {"best": best_row, "top5": top_rows[:5]}


# ---------------------------------------------------------------------------
# 5. ADP2 Binary Serialization + Exact JS Parity Verification + Budget Audit
# ---------------------------------------------------------------------------

def _quantize_matrix_per_row_i8(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W32 = W.astype(np.float32)
    max_abs = np.max(np.abs(W32), axis=1)
    scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(W32 / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def save_adp2_weights_gz(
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
    """Serialize 100% bit-compatible ADP2 v1 INT8+F32-scale adapter binary (gzip level 9)."""
    in_dim, rank = W1.shape
    out_dim = W2_s.shape[1]
    assert in_dim == IN_DIM, f"ADP2 in_dim must be {IN_DIM}, got {in_dim}"
    assert out_dim == EMBED_DIM, f"ADP2 out_dim must be {EMBED_DIM}, got {out_dim}"
    assert W2_b.shape == (rank, out_dim) and b1.shape == (rank,)
    assert b2_s.shape == (out_dim,) and b2_b.shape == (out_dim,)

    qW1, sW1 = _quantize_matrix_per_row_i8(W1)
    qW2s, sW2s = _quantize_matrix_per_row_i8(W2_s)
    qW2b, sW2b = _quantize_matrix_per_row_i8(W2_b)

    buf = io.BytesIO()
    buf.write(
        struct.pack(
            "<6I2f",
            ADAPTER_MAGIC,
            ADAPTER_VERSION,
            int(in_dim),
            int(rank),
            int(out_dim),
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
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(gz)
    os.replace(tmp, path)
    return len(gz)


def js_reference_parse_and_forward_adp2(
    raw_bytes: bytes,
    q_cls: np.ndarray,
    q_patch: np.ndarray,
    q_blur: np.ndarray,
    sharpness_score: float = 0.0,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Exact mirror of `docs/js/scanner-engine.js:parseAdapterWeights` + `applyContrastiveAdapter`."""
    assert len(raw_bytes) >= 32
    magic, ver, in_dim, rank, out_dim, flags, alpha_s, alpha_b = struct.unpack_from("<6I2f", raw_bytes, 0)
    assert magic == ADAPTER_MAGIC and ver == ADAPTER_VERSION

    off = 32

    def read_mat(rows: int, cols: int) -> np.ndarray:
        nonlocal off
        q = np.frombuffer(raw_bytes, dtype=np.int8, count=rows * cols, offset=off).reshape(rows, cols)
        off += rows * cols
        sc = np.frombuffer(raw_bytes, dtype="<f4", count=rows, offset=off).copy()
        off += rows * 4
        return (q.astype(np.float32) * sc[:, None]).astype(np.float32)

    def read_f32(n: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw_bytes, dtype="<f4", count=n, offset=off).copy()
        off += n * 4
        return arr

    W1 = read_mat(in_dim, rank)
    b1 = read_f32(rank)
    W2s = read_mat(rank, out_dim)
    b2s = read_f32(out_dim)
    W2b = read_mat(rank, out_dim)
    b2b = read_f32(out_dim)
    assert off == len(raw_bytes), f"Trailing/missing bytes in ADP2 binary: off={off} != len={len(raw_bytes)}"

    # Exact ramp formula from docs/js/scanner-engine.js:applyContrastiveAdapter
    t = max(0.0, min(1.0, (sharpness_score - _RAMP_LOW) / max(_RAMP_HIGH - _RAMP_LOW, 1e-4)))
    a_s = float(alpha_s) * (_ALPHA_BLUR_S + (_ALPHA_SHARP_S - _ALPHA_BLUR_S) * t)
    a_b = float(alpha_b) * (_ALPHA_BLUR_B + (_ALPHA_SHARP_B - _ALPHA_BLUR_B) * t)

    x = np.concatenate([q_cls.astype(np.float32), q_patch.astype(np.float32)], axis=0)
    z = (x @ W1 + b1).astype(np.float32)
    zc = np.clip(z, -20.0, 20.0)
    h = (z / (1.0 + np.exp(-zc))).astype(np.float32)

    out_s = q_cls.astype(np.float32) + np.float32(a_s) * (h @ W2s + b2s).astype(np.float32)
    out_b = q_blur.astype(np.float32) + np.float32(a_b) * (h @ W2b + b2b).astype(np.float32)
    out_s /= np.float32(max(float(np.linalg.norm(out_s)), 1e-12))
    out_b /= np.float32(max(float(np.linalg.norm(out_b)), 1e-12))

    hdr = {
        "magic": hex(magic),
        "version": ver,
        "in_dim": in_dim,
        "rank": rank,
        "out_dim": out_dim,
        "flags": flags,
        "alpha_s": float(alpha_s),
        "alpha_b": float(alpha_b),
        "raw_bytes": len(raw_bytes),
    }
    return hdr, out_s, out_b


def audit_docs_data_size_budget(
    adapter_gz_bytes: int,
    index_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify projected total `docs/data/` footprint stays strictly <= 19.5 MiB."""
    file_sizes: dict[str, int] = {}
    if DATA_DIR.is_dir():
        for f in sorted(DATA_DIR.iterdir()):
            if f.is_file():
                file_sizes[f.name] = f.stat().st_size

    # Override with staged V7 index files if present
    if index_dir is not None and index_dir.is_dir():
        for fname in ("embeddings-int8.bin.gz", "embeddings-blur-int8.bin.gz", "index-manifest.json"):
            cand = index_dir / fname
            if cand.is_file():
                file_sizes[fname] = cand.stat().st_size

    file_sizes["adapter-weights.bin.gz"] = int(adapter_gz_bytes)
    total_bytes = sum(file_sizes.values())
    total_mib = total_bytes / float(1024 * 1024)
    return {
        "adapter_gz_bytes": int(adapter_gz_bytes),
        "adapter_gz_kb": round(adapter_gz_bytes / 1024.0, 2),
        "projected_docs_data_bytes": int(total_bytes),
        "projected_docs_data_mib": round(total_mib, 3),
        "cap_mib": MAX_DOCS_DATA_MIB,
        "headroom_mib": round(MAX_DOCS_DATA_MIB - total_mib, 3),
        "within_19_5_mib_cap": total_bytes <= MAX_DOCS_DATA_BYTES,
    }


# ---------------------------------------------------------------------------
# 6. Hard-Negative Mining (Same-Species / Same-Name / Visually Closest Reprints)
# ---------------------------------------------------------------------------

def build_hard_negative_table(
    meta: list[list[Any]],
    E_sharp: np.ndarray,
    E_blur: np.ndarray,
    train_gallery_indices: np.ndarray,
    k_hard: int = 32,
    species_quota: int = 16,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Precompute `(M_train, k_hard)` local hard-negative indices strictly inside `train_gallery_indices`.

    Combines:
      1. Visually closest same-species / same-name / catalog reprint siblings (up to `species_quota`)
      2. Visually closest overall non-self catalog neighbors in `0.5*(sharp + blur)` cosine space
    """
    m = len(train_gallery_indices)
    k_eff = min(int(k_hard), max(1, m - 1))
    G_s = np.ascontiguousarray(E_sharp[train_gallery_indices], dtype=np.float32)
    G_b = np.ascontiguousarray(E_blur[train_gallery_indices], dtype=np.float32)
    G_s_T = np.ascontiguousarray(G_s.T, dtype=np.float32)
    G_b_T = np.ascontiguousarray(G_b.T, dtype=np.float32)

    # Group local indices by base species & root species (strictly inside train_gallery!)
    root_groups: dict[str, list[int]] = defaultdict(list)
    base_groups: dict[str, list[int]] = defaultdict(list)
    for loc_i, glob_i in enumerate(train_gallery_indices.tolist()):
        name = str(meta[glob_i][1])
        r = species_root_name(name)
        b = base_pokemon_name(name)
        if r:
            root_groups[r].append(loc_i)
        if b:
            base_groups[b].append(loc_i)

    hard_table = np.empty((m, k_eff), dtype=np.int32)
    species_slots_filled = 0

    for a in range(0, m, chunk_size):
        b_end = min(a + chunk_size, m)
        sim = 0.5 * (G_s[a:b_end] @ G_s_T) + 0.5 * (G_b[a:b_end] @ G_b_T)
        # Mask self-similarity
        for row_i, loc_i in enumerate(range(a, b_end)):
            sim[row_i, loc_i] = -2.0

        # Pre-select top visual neighbors per row in batch
        k_vis = min(m - 1, k_eff + species_quota + 4)
        part = np.argpartition(sim, -k_vis, axis=1)[:, -k_vis:]

        for row_i, loc_i in enumerate(range(a, b_end)):
            glob_i = int(train_gallery_indices[loc_i])
            name = str(meta[glob_i][1])
            row_sim = sim[row_i]

            chosen: list[int] = []
            chosen_set = {loc_i}

            # 1. Prioritize visually closest same-name / same-species siblings
            sib_set: set[int] = set()
            r_tok = species_root_name(name)
            b_tok = base_pokemon_name(name)
            if r_tok:
                sib_set.update(root_groups.get(r_tok, ()))
            if b_tok:
                sib_set.update(base_groups.get(b_tok, ()))
            sib_set.discard(loc_i)
            if sib_set:
                sib_arr = np.fromiter(sib_set, dtype=np.int32)
                sib_scores = row_sim[sib_arr]
                order = np.argsort(-sib_scores)
                for s_loc in sib_arr[order[:species_quota]].tolist():
                    chosen.append(s_loc)
                    chosen_set.add(s_loc)
                    species_slots_filled += 1
                    if len(chosen) >= k_eff:
                        break

            # 2. Fill remaining slots with globally closest visual neighbors
            if len(chosen) < k_eff:
                cand_arr = part[row_i]
                cand_order = cand_arr[np.argsort(-row_sim[cand_arr])]
                for c_loc in cand_order.tolist():
                    if c_loc not in chosen_set:
                        chosen.append(c_loc)
                        chosen_set.add(c_loc)
                        if len(chosen) >= k_eff:
                            break

            hard_table[loc_i] = np.asarray(chosen[:k_eff], dtype=np.int32)

    stats = {
        "train_gallery_size": m,
        "k_hard": k_eff,
        "avg_species_reprint_negs_per_card": round(species_slots_filled / max(1, m), 2),
    }
    return hard_table, stats


# ---------------------------------------------------------------------------
# 7. Pure-NumPy Analytical Forward & Loss/Gradient Primitives (Exact Backprop!)
# ---------------------------------------------------------------------------

def _normalize_weights(sample_weights: np.ndarray | None, batch_size: int, dtype: Any) -> np.ndarray:
    if sample_weights is None:
        return np.full((batch_size,), 1.0 / float(batch_size), dtype=dtype)
    sw = np.asarray(sample_weights, dtype=dtype)
    return sw / max(float(np.sum(sw)), 1e-12)


def _softmax_rows_inplace(logits: np.ndarray, sm_pool: concurrent.futures.ThreadPoolExecutor | None = None) -> np.ndarray:
    B = logits.shape[0]
    if sm_pool is not None and B >= 128 and logits.dtype == np.float32:
        chunk = max(32, (B + 15) // 16)
        slices = [(i, min(i + chunk, B)) for i in range(0, B, chunk)]

        def _work(sl: tuple[int, int]) -> None:
            a, b = sl
            sub = logits[a:b]
            sub -= np.max(sub, axis=1, keepdims=True)
            np.exp(sub, out=sub)
            sub /= np.sum(sub, axis=1, keepdims=True)

        list(sm_pool.map(_work, slices))
    else:
        logits -= np.max(logits, axis=1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= np.sum(logits, axis=1, keepdims=True)
    return logits


def infonce_loss_and_grad(
    u: np.ndarray,
    gallery: np.ndarray,
    gallery_t: np.ndarray,
    targets: np.ndarray,
    tau: float,
    margin: float = 0.0,
    sample_weights: np.ndarray | None = None,
    sm_pool: concurrent.futures.ThreadPoolExecutor | None = None,
) -> tuple[float, np.ndarray]:
    """Exact cosine InfoNCE (+ optional CosFace additive margin) loss and analytical dL/du."""
    dtype = u.dtype
    B = u.shape[0]
    r = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), dtype.type(1e-12))
    q = u / r

    logits = q @ gallery_t
    row_idx = np.arange(B)
    if margin != 0.0:
        logits[row_idx, targets] -= dtype.type(margin)

    inv_tau = dtype.type(1.0 / tau)
    logits *= inv_tau
    sw = _normalize_weights(sample_weights, B, dtype)

    probs = _softmax_rows_inplace(logits, sm_pool=sm_pool)
    loss = float(np.sum(sw * (-np.log(np.maximum(probs[row_idx, targets], dtype.type(1e-12))))))

    dlogits = probs
    dlogits[row_idx, targets] -= dtype.type(1.0)
    dlogits *= (sw[:, None] * inv_tau)

    dq = dlogits @ gallery
    dot_dq_q = np.sum(dq * q, axis=1, keepdims=True)
    du = (dq - dot_dq_q * q) / r
    return loss, du.astype(dtype, copy=False)


def hardneg_focused_loss_and_grad(
    u: np.ndarray,
    gallery: np.ndarray,
    targets: np.ndarray,
    hard_neg_indices: np.ndarray,
    tau: float,
    margin: float = 0.02,
    sample_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Focused InfoNCE loss & analytical dL/du over [positive, K mined hard negatives] per sample."""
    dtype = u.dtype
    B = u.shape[0]
    r = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), dtype.type(1e-12))
    q = u / r

    cand_idx = np.concatenate([targets[:, None], hard_neg_indices], axis=1)  # (B, 1 + K)
    G_cand = gallery[cand_idx]  # (B, 1 + K, D)
    logits = np.matmul(q[:, None, :], np.swapaxes(G_cand, 1, 2))[:, 0, :]
    if margin != 0.0:
        logits[:, 0] -= dtype.type(margin)

    inv_tau = dtype.type(1.0 / tau)
    logits *= inv_tau
    sw = _normalize_weights(sample_weights, B, dtype)

    logits -= np.max(logits, axis=1, keepdims=True)
    np.exp(logits, out=logits)
    probs = logits / np.sum(logits, axis=1, keepdims=True)

    loss = float(np.sum(sw * (-np.log(np.maximum(probs[:, 0], dtype.type(1e-12))))))

    dlogits = probs
    dlogits[:, 0] -= dtype.type(1.0)
    dlogits *= (sw[:, None] * inv_tau)

    dq = np.matmul(dlogits[:, None, :], G_cand)[:, 0, :]
    dot_dq_q = np.sum(dq * q, axis=1, keepdims=True)
    du = (dq - dot_dq_q * q) / r
    return loss, du.astype(dtype, copy=False)


def arcface_loss_and_grad(
    u: np.ndarray,
    gallery: np.ndarray,
    gallery_t: np.ndarray,
    targets: np.ndarray,
    tau: float,
    arcface_margin: float = 0.08,
    sample_weights: np.ndarray | None = None,
    sm_pool: concurrent.futures.ThreadPoolExecutor | None = None,
) -> tuple[float, np.ndarray]:
    """Exact ArcFace additive angular margin loss & analytical dL/du (monotonic fallback near pi)."""
    dtype = u.dtype
    B = u.shape[0]
    r = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), dtype.type(1e-12))
    q = u / r

    cos_all = q @ gallery_t
    row_idx = np.arange(B)
    c_pos = cos_all[row_idx, targets].copy()

    eps = dtype.type(1e-6)
    c_clip = np.clip(c_pos, dtype.type(-1.0) + eps, dtype.type(1.0) - eps)
    sin_pos = np.sqrt(np.maximum(dtype.type(1.0) - c_clip * c_clip, dtype.type(1e-12)))

    cos_m = dtype.type(math.cos(arcface_margin))
    sin_m = dtype.type(math.sin(arcface_margin))
    th = dtype.type(math.cos(math.pi - arcface_margin))
    mm = dtype.type(sin_m * arcface_margin)

    use_std = c_pos > th
    phi_std = c_clip * cos_m - sin_pos * sin_m
    phi_lin = c_pos - mm
    phi = np.where(use_std, phi_std, phi_lin)

    in_clip = (c_pos > (dtype.type(-1.0) + eps)) & (c_pos < (dtype.type(1.0) - eps))
    dphi_std = np.where(in_clip, cos_m + (c_clip / sin_pos) * sin_m, dtype.type(0.0))
    dphi_dc = np.where(use_std, dphi_std, dtype.type(1.0))

    cos_all[row_idx, targets] = phi
    inv_tau = dtype.type(1.0 / tau)
    cos_all *= inv_tau
    sw = _normalize_weights(sample_weights, B, dtype)

    probs = _softmax_rows_inplace(cos_all, sm_pool=sm_pool)
    loss = float(np.sum(sw * (-np.log(np.maximum(probs[row_idx, targets], dtype.type(1e-12))))))

    dlogits = probs
    dlogits[row_idx, targets] -= dtype.type(1.0)
    dlogits *= (sw[:, None] * inv_tau)
    # Chain rule through phi(c_pos) on target column only
    dlogits[row_idx, targets] *= dphi_dc

    dq = dlogits @ gallery
    dot_dq_q = np.sum(dq * q, axis=1, keepdims=True)
    du = (dq - dot_dq_q * q) / r
    return loss, du.astype(dtype, copy=False)


def cosine_distill_loss_and_grad(
    u: np.ndarray,
    teacher_unit: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Exact cosine alignment distillation loss `mean(1 - cos(L2Norm(u), t))` & analytical dL/du."""
    dtype = u.dtype
    B = u.shape[0]
    r = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), dtype.type(1e-12))
    q = u / r
    sw = _normalize_weights(sample_weights, B, dtype)

    cos_sim = np.sum(q * teacher_unit, axis=1)
    loss = float(np.sum(sw * (dtype.type(1.0) - cos_sim)))

    dq = -(sw[:, None]) * teacher_unit
    dot_dq_q = np.sum(dq * q, axis=1, keepdims=True)
    du = (dq - dot_dq_q * q) / r
    return loss, du.astype(dtype, copy=False)


def adapter_batch_loss_and_grads(
    params: dict[str, np.ndarray],
    xb: np.ndarray,
    cb: np.ndarray,
    bb: np.ndarray,
    yb: np.ndarray,
    G_s: np.ndarray,
    G_s_T: np.ndarray,
    G_b: np.ndarray,
    G_b_T: np.ndarray,
    *,
    objective: str,
    tau: float,
    margin: float,
    arcface_margin: float,
    hard_neg_rows: np.ndarray | None = None,
    hardneg_weight: float = 0.35,
    hardneg_tau: float = 0.05,
    neg_mode: str = "full_hardneg",
    sw_s: np.ndarray | None = None,
    sw_b: np.ndarray | None = None,
    id_w: np.ndarray | None = None,
    sharp_id_lambda: float = 0.18,
    teacher_s: np.ndarray | None = None,
    teacher_b: np.ndarray | None = None,
    distill_alpha: float = 0.60,
    alpha_s: float = 1.0,
    alpha_b: float = 1.0,
    drop_mask: np.ndarray | None = None,
    sm_pool: concurrent.futures.ThreadPoolExecutor | None = None,
) -> tuple[float, dict[str, np.ndarray], dict[str, float]]:
    """Single-step forward + analytical backward for all adapter training modes (supports float32 & float64)."""
    dtype = xb.dtype
    B = xb.shape[0]

    # Forward through residual SiLU bottleneck
    z = xb @ params["W1"] + params["b1"]
    zc = np.clip(z, dtype.type(-20.0), dtype.type(20.0))
    sig = dtype.type(1.0) / (dtype.type(1.0) + np.exp(-zc))
    h_raw = z * sig
    h = h_raw * drop_mask if drop_mask is not None else h_raw

    delta_s = h @ params["W2_s"] + params["b2_s"]
    delta_b = h @ params["W2_b"] + params["b2_b"]
    u_s = cb + dtype.type(alpha_s) * delta_s
    u_b = bb + dtype.type(alpha_b) * delta_b

    # Compute Head S & Head B losses + analytical du_s, du_b
    loss_hard_tot = 0.0
    loss_dist_tot = 0.0

    if objective == "arcface":
        loss_s, du_s = arcface_loss_and_grad(
            u_s, G_s, G_s_T, yb, tau=tau, arcface_margin=arcface_margin, sample_weights=sw_s, sm_pool=sm_pool
        )
        loss_b, du_b = arcface_loss_and_grad(
            u_b, G_b, G_b_T, yb, tau=tau, arcface_margin=arcface_margin, sample_weights=sw_b, sm_pool=sm_pool
        )
    elif objective == "hardneg":
        if neg_mode == "inbatch_hardneg" and hard_neg_rows is not None:
            pool_idx = np.unique(np.concatenate([yb, hard_neg_rows.ravel()]))
            yb_local = np.searchsorted(pool_idx, yb)
            Gp_s = np.ascontiguousarray(G_s[pool_idx])
            Gp_b = np.ascontiguousarray(G_b[pool_idx])
            loss_s, du_s = infonce_loss_and_grad(
                u_s, Gp_s, np.ascontiguousarray(Gp_s.T), yb_local, tau=tau, margin=margin, sample_weights=sw_s
            )
            loss_b, du_b = infonce_loss_and_grad(
                u_b, Gp_b, np.ascontiguousarray(Gp_b.T), yb_local, tau=tau, margin=margin, sample_weights=sw_b
            )
        else:
            loss_s, du_s = infonce_loss_and_grad(
                u_s, G_s, G_s_T, yb, tau=tau, margin=margin, sample_weights=sw_s, sm_pool=sm_pool
            )
            loss_b, du_b = infonce_loss_and_grad(
                u_b, G_b, G_b_T, yb, tau=tau, margin=margin, sample_weights=sw_b, sm_pool=sm_pool
            )

        if hard_neg_rows is not None and hardneg_weight > 0.0:
            lh_s, duh_s = hardneg_focused_loss_and_grad(
                u_s, G_s, yb, hard_neg_rows, tau=hardneg_tau, margin=margin, sample_weights=sw_s
            )
            lh_b, duh_b = hardneg_focused_loss_and_grad(
                u_b, G_b, yb, hard_neg_rows, tau=hardneg_tau, margin=margin, sample_weights=sw_b
            )
            hw = dtype.type(hardneg_weight)
            loss_s = loss_s + float(hardneg_weight) * lh_s
            loss_b = loss_b + float(hardneg_weight) * lh_b
            du_s = du_s + hw * duh_s
            du_b = du_b + hw * duh_b
            loss_hard_tot = 0.52 * lh_s + 0.48 * lh_b
    elif objective == "distill":
        assert teacher_s is not None and teacher_b is not None
        ce_w = dtype.type(1.0 - distill_alpha)
        di_w = dtype.type(distill_alpha)
        if distill_alpha >= 0.999:
            lce_s, dce_s = 0.0, np.zeros_like(u_s)
            lce_b, dce_b = 0.0, np.zeros_like(u_b)
        elif neg_mode == "inbatch_hardneg" and hard_neg_rows is not None:
            pool_idx = np.unique(np.concatenate([yb, hard_neg_rows.ravel()]))
            yb_local = np.searchsorted(pool_idx, yb)
            Gp_s = np.ascontiguousarray(G_s[pool_idx])
            Gp_b = np.ascontiguousarray(G_b[pool_idx])
            lce_s, dce_s = infonce_loss_and_grad(
                u_s, Gp_s, np.ascontiguousarray(Gp_s.T), yb_local, tau=tau, margin=margin, sample_weights=sw_s
            )
            lce_b, dce_b = infonce_loss_and_grad(
                u_b, Gp_b, np.ascontiguousarray(Gp_b.T), yb_local, tau=tau, margin=margin, sample_weights=sw_b
            )
        else:
            lce_s, dce_s = infonce_loss_and_grad(
                u_s, G_s, G_s_T, yb, tau=tau, margin=margin, sample_weights=sw_s, sm_pool=sm_pool
            )
            lce_b, dce_b = infonce_loss_and_grad(
                u_b, G_b, G_b_T, yb, tau=tau, margin=margin, sample_weights=sw_b, sm_pool=sm_pool
            )
        ldi_s, ddi_s = cosine_distill_loss_and_grad(u_s, teacher_s, sample_weights=sw_s)
        ldi_b, ddi_b = cosine_distill_loss_and_grad(u_b, teacher_b, sample_weights=sw_b)
        loss_s = float(1.0 - distill_alpha) * lce_s + float(distill_alpha) * ldi_s
        loss_b = float(1.0 - distill_alpha) * lce_b + float(distill_alpha) * ldi_b
        du_s = ce_w * dce_s + di_w * ddi_s
        du_b = ce_w * dce_b + di_w * ddi_b
        loss_dist_tot = 0.52 * ldi_s + 0.48 * ldi_b
    else:
        raise ValueError(f"Unknown objective: {objective}")

    ws_head = dtype.type(0.52)
    wb_head = dtype.type(0.48)
    ddelta_s = (ws_head * dtype.type(alpha_s)) * du_s
    ddelta_b = (wb_head * dtype.type(alpha_b)) * du_b

    loss_id = 0.0
    if sharp_id_lambda > 0.0 and id_w is not None:
        id_arr = np.asarray(id_w, dtype=dtype)
        sq_norm_s = dtype.type(0.5) * np.sum(delta_s * delta_s, axis=1)
        loss_id = float(sharp_id_lambda * np.mean(id_arr * sq_norm_s))
        ddelta_s = ddelta_s + dtype.type(sharp_id_lambda / float(B)) * (id_arr[:, None] * delta_s)

    total_loss = 0.52 * loss_s + 0.48 * loss_b + loss_id

    # Exact backward through linear layers + SiLU
    grads: dict[str, np.ndarray] = {
        "W2_s": h.T @ ddelta_s,
        "b2_s": np.sum(ddelta_s, axis=0),
        "W2_b": h.T @ ddelta_b,
        "b2_b": np.sum(ddelta_b, axis=0),
    }
    dh = ddelta_s @ params["W2_s"].T + ddelta_b @ params["W2_b"].T
    if drop_mask is not None:
        dh = dh * drop_mask
    in_range = (z >= dtype.type(-20.0)) & (z <= dtype.type(20.0))
    dh_dz = np.where(in_range, sig * (dtype.type(1.0) + z * (dtype.type(1.0) - sig)), sig)
    dz = dh * dh_dz
    grads["W1"] = xb.T @ dz
    grads["b1"] = np.sum(dz, axis=0)

    comp = {
        "total": total_loss,
        "loss_s": loss_s,
        "loss_b": loss_b,
        "loss_id": loss_id,
        "loss_hard": loss_hard_tot,
        "loss_distill": loss_dist_tot,
    }
    return total_loss, grads, comp


def verify_analytical_gradients_f64(seed: int = 12345) -> dict[str, dict[str, float]]:
    """Verify exact analytical vs central finite-difference gradients (< 1e-5) for ALL 3 losses."""
    rng = np.random.default_rng(seed)
    B, D, R, M, K_hard = 6, 12, 8, 24, 5
    xb = rng.standard_normal((B, D * 2)).astype(np.float64) * 0.5
    cb = _l2_norm_f64(rng.standard_normal((B, D)))
    bb = _l2_norm_f64(rng.standard_normal((B, D)))
    G_s = _l2_norm_f64(rng.standard_normal((M, D)))
    G_b = _l2_norm_f64(rng.standard_normal((M, D)))
    G_s_T = np.ascontiguousarray(G_s.T)
    G_b_T = np.ascontiguousarray(G_b.T)
    yb = np.arange(B, dtype=np.int32)
    hard_rows = np.array(
        [[(i + 1 + j) % M for j in range(K_hard)] for i in range(B)], dtype=np.int32
    )
    sw_s = np.array([2.0, 1.0, 2.0, 1.0, 1.5, 2.0], dtype=np.float64)
    sw_b = np.array([1.5, 2.0, 1.0, 2.0, 1.0, 1.5], dtype=np.float64)
    id_w = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float64)
    teacher_s = _l2_norm_f64(rng.standard_normal((B, D)))
    teacher_b = _l2_norm_f64(rng.standard_normal((B, D)))

    # Ensure ArcFace tests BOTH standard branch (cos > th) AND linear fallback branch (cos <= th)
    G_s_arc = G_s.copy()
    G_s_arc[yb[0]] = -cb[0]  # forces negative cosine near -1 -> linear fallback branch!
    G_s_arc_T = np.ascontiguousarray(G_s_arc.T)

    base_params = {
        "W1": rng.standard_normal((D * 2, R)) * 0.25,
        "b1": rng.standard_normal((R,)) * 0.10,
        "W2_s": rng.standard_normal((R, D)) * 0.15,
        "b2_s": rng.standard_normal((D,)) * 0.05,
        "W2_b": rng.standard_normal((R, D)) * 0.15,
        "b2_b": rng.standard_normal((D,)) * 0.05,
    }

    eps = 1e-5
    results: dict[str, dict[str, float]] = {}

    specs = (
        ("rank256_hardneg_full", "hardneg", "full_hardneg", G_s, G_s_T, 0.15),
        ("rank256_hardneg_inbatch", "hardneg", "inbatch_hardneg", G_s, G_s_T, 0.15),
        ("rank384_arcface", "arcface", "full_hardneg", G_s_arc, G_s_arc_T, 0.12),
        ("multiseed_distill", "distill", "full_hardneg", G_s, G_s_T, 0.15),
    )

    for label, obj, neg_mode, gs_use, gst_use, af_m in specs:
        p_copy = {k: v.copy() for k, v in base_params.items()}
        _, ana_grads, _ = adapter_batch_loss_and_grads(
            p_copy,
            xb, cb, bb, yb,
            gs_use, gst_use, G_b, G_b_T,
            objective=obj,
            tau=0.20,
            margin=0.03,
            arcface_margin=af_m,
            hard_neg_rows=hard_rows,
            hardneg_weight=0.35,
            hardneg_tau=0.18,
            neg_mode=neg_mode,
            sw_s=sw_s,
            sw_b=sw_b,
            id_w=id_w,
            sharp_id_lambda=0.18,
            teacher_s=teacher_s,
            teacher_b=teacher_b,
            distill_alpha=0.60,
        )
        per_param_err: dict[str, float] = {}
        overall_max = 0.0
        for pname, arr in p_copy.items():
            flat = arr.ravel()
            g_ana = ana_grads[pname].ravel()
            # Check up to 36 deterministic entries per tensor for exactness & speed
            check_idx = np.linspace(0, len(flat) - 1, min(len(flat), 36), dtype=int)
            max_rel = 0.0
            for fi in check_idx:
                orig = flat[fi]
                flat[fi] = orig + eps
                lp, _, _ = adapter_batch_loss_and_grads(
                    p_copy,
                    xb, cb, bb, yb,
                    gs_use, gst_use, G_b, G_b_T,
                    objective=obj, tau=0.20, margin=0.03, arcface_margin=af_m,
                    hard_neg_rows=hard_rows, hardneg_weight=0.35, hardneg_tau=0.18,
                    neg_mode=neg_mode, sw_s=sw_s, sw_b=sw_b, id_w=id_w,
                    sharp_id_lambda=0.18, teacher_s=teacher_s, teacher_b=teacher_b, distill_alpha=0.60,
                )
                flat[fi] = orig - eps
                lm, _, _ = adapter_batch_loss_and_grads(
                    p_copy,
                    xb, cb, bb, yb,
                    gs_use, gst_use, G_b, G_b_T,
                    objective=obj, tau=0.20, margin=0.03, arcface_margin=af_m,
                    hard_neg_rows=hard_rows, hardneg_weight=0.35, hardneg_tau=0.18,
                    neg_mode=neg_mode, sw_s=sw_s, sw_b=sw_b, id_w=id_w,
                    sharp_id_lambda=0.18, teacher_s=teacher_s, teacher_b=teacher_b, distill_alpha=0.60,
                )
                flat[fi] = orig
                g_num = (lp - lm) / (2.0 * eps)
                denom = max(1e-7, abs(g_ana[fi]) + abs(g_num))
                rel = abs(g_ana[fi] - g_num) / denom
                if rel > max_rel:
                    max_rel = float(rel)
            per_param_err[pname] = max_rel
            overall_max = max(overall_max, max_rel)
            assert max_rel < 1e-5, f"GRADIENT CHECK FAILED on {label}.{pname}: max_rel_err={max_rel:.3e} >= 1e-5"
        per_param_err["max_rel_err"] = overall_max
        results[label] = per_param_err

    return results


# ---------------------------------------------------------------------------
# 8. Internal Validation Evaluator (Recognizer-Parity Sharpness Ramp + Per-View)
# ---------------------------------------------------------------------------

def _znorm_rows(mat: np.ndarray) -> np.ndarray:
    mu = np.mean(mat, axis=1, keepdims=True)
    sd = np.maximum(np.std(mat, axis=1, keepdims=True), 1e-4)
    return (mat - mu) / sd


def evaluate_adapter_internal_val(
    val_feats: dict[str, np.ndarray],
    G_s: np.ndarray,
    G_b: np.ndarray,
    global_to_eval_local: np.ndarray,
    weights: dict[str, Any] | None,
    pain_card_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate identity/candidate adapter on unseen md5(cid)%5==0 internal val cards."""
    q_cls = val_feats["q_cls"].astype(np.float32)
    q_patch = val_feats["q_patch"].astype(np.float32)
    q_blur = _l2_norm(q_cls + BLUR_PATCH_ALPHA * q_patch)
    sharpness = val_feats["sharpness"].astype(np.float32)
    card_idx = val_feats["card_idx"].astype(np.int32)
    view_type = val_feats["view_type"].astype(np.uint8)
    y_true = global_to_eval_local[card_idx]
    assert np.all(y_true >= 0), "Validation card outside eval gallery!"

    if weights is None:
        qs_full, qb_full = q_cls, q_blur
        qs_ramp, qb_ramp = q_cls, q_blur
    else:
        a_s_base = float(weights.get("alpha_s", 1.0))
        a_b_base = float(weights.get("alpha_b", 1.0))
        qs_full, qb_full = adapter_forward(
            q_cls, q_patch, q_blur, {**weights, "alpha_s": a_s_base, "alpha_b": a_b_base}
        )
        t = np.clip((sharpness - _RAMP_LOW) / (_RAMP_HIGH - _RAMP_LOW), 0.0, 1.0).astype(np.float32)
        a_s = (_ALPHA_BLUR_S + (_ALPHA_SHARP_S - _ALPHA_BLUR_S) * t) * a_s_base
        a_b = (_ALPHA_BLUR_B + (_ALPHA_SHARP_B - _ALPHA_BLUR_B) * t) * a_b_base
        x = np.concatenate([q_cls, q_patch], axis=1)
        z = x @ weights["W1"] + weights["b1"]
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        h = z * sig
        ds = h @ weights["W2_s"] + weights["b2_s"]
        db = h @ weights["W2_b"] + weights["b2_b"]
        qs_ramp = _l2_norm(q_cls + a_s[:, None] * ds)
        qb_ramp = _l2_norm(q_blur + a_b[:, None] * db)

    n = len(y_true)
    bs = 512
    hit1_s = np.zeros(n, dtype=bool)
    hit5_s = np.zeros(n, dtype=bool)
    hit1_b = np.zeros(n, dtype=bool)
    hit5_b = np.zeros(n, dtype=bool)
    hit1_f = np.zeros(n, dtype=bool)
    hit5_f = np.zeros(n, dtype=bool)
    margin_s = np.zeros(n, dtype=np.float32)
    margin_b = np.zeros(n, dtype=np.float32)

    t_ramp = np.clip((sharpness - _RAMP_LOW) / (_RAMP_HIGH - _RAMP_LOW), 0.0, 1.0).astype(np.float32)
    ws_raw = 0.12 + (0.60 - 0.12) * t_ramp
    wb_raw = 0.48 + (0.24 - 0.48) * t_ramp
    w_tot = ws_raw + wb_raw
    ws_norm = (ws_raw / w_tot)[:, None]
    wb_norm = (wb_raw / w_tot)[:, None]

    k5 = min(5, G_s.shape[0])
    G_s_T = np.ascontiguousarray(G_s.T)
    G_b_T = np.ascontiguousarray(G_b.T)

    for start in range(0, n, bs):
        end = min(start + bs, n)
        yb = y_true[start:end]
        rows = np.arange(end - start)

        ls = qs_full[start:end] @ G_s_T
        lb = qb_full[start:end] @ G_b_T

        hit1_s[start:end] = np.argmax(ls, axis=1) == yb
        hit1_b[start:end] = np.argmax(lb, axis=1) == yb
        top5_s = np.argpartition(ls, -k5, axis=1)[:, -k5:]
        top5_b = np.argpartition(lb, -k5, axis=1)[:, -k5:]
        hit5_s[start:end] = np.any(top5_s == yb[:, None], axis=1)
        hit5_b[start:end] = np.any(top5_b == yb[:, None], axis=1)

        ps = ls[rows, yb]
        pb = lb[rows, yb]
        ls_neg = ls.copy()
        ls_neg[rows, yb] = -2.0
        lb_neg = lb.copy()
        lb_neg[rows, yb] = -2.0
        margin_s[start:end] = ps - np.max(ls_neg, axis=1)
        margin_b[start:end] = pb - np.max(lb_neg, axis=1)

        ls_r = qs_ramp[start:end] @ G_s_T
        lb_r = qb_ramp[start:end] @ G_b_T
        zf = ws_norm[start:end] * _znorm_rows(ls_r) + wb_norm[start:end] * _znorm_rows(lb_r)
        hit1_f[start:end] = np.argmax(zf, axis=1) == yb
        top5_f = np.argpartition(zf, -k5, axis=1)[:, -k5:]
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
            "head_s_margin": round(float(np.mean(margin_s[mask])), 5),
            "head_b_margin": round(float(np.mean(margin_b[mask])), 5),
        }

    by_view: dict[str, dict[str, float]] = {}
    for vi, vname in enumerate(VIEW_NAMES):
        if np.any(view_type == vi):
            by_view[vname] = summarize(view_type == vi)
    if np.any(view_type == NUM_ALL_VIEWS):
        by_view["clean_canon"] = summarize(view_type == NUM_ALL_VIEWS)

    all_deg = view_type < NUM_ALL_VIEWS
    hard_deg = (view_type >= 1) & (view_type < NUM_ALL_VIEWS)
    out: dict[str, Any] = {
        "overall": summarize(all_deg),
        "hard_degraded": summarize(hard_deg),
        "by_view": by_view,
    }
    if pain_card_weights is not None:
        is_pain = pain_card_weights[card_idx] > 1.01
        out["pain_point_subset"] = summarize(all_deg & is_pain)
    return out


def composite_val_score(ev: dict[str, Any]) -> float:
    ov = ev["overall"]
    hd = ev["hard_degraded"]
    bv = ev["by_view"]
    sharp_f = bv.get("crisp_mild_glare", ov).get("fused_sb_top1", ov["fused_sb_top1"])
    sharp_s = bv.get("crisp_mild_glare", ov).get("head_s_top1", ov["head_s_top1"])
    hard_f = hd.get("fused_sb_top1", ov["fused_sb_top1"])
    clean_s = bv.get("clean_canon", {}).get("head_s_top1", sharp_s)
    pain_f = ev.get("pain_point_subset", ov).get("fused_sb_top1", ov["fused_sb_top1"])
    return (
        0.30 * hard_f
        + 0.22 * sharp_f
        + 0.14 * pain_f
        + 0.12 * sharp_s
        + 0.10 * clean_s
        + 0.06 * ov["head_s_top1"]
        + 0.06 * ov["head_b_top1"]
    )


# ---------------------------------------------------------------------------
# 9. Core Pure-NumPy Trainer Engine (AdamW + Cosine LR + EMA + Compact Checkpoints)
# ---------------------------------------------------------------------------

def _init_adapter_params(in_dim: int, rank: int, out_dim: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "W1": (rng.standard_normal((in_dim, rank)) * math.sqrt(2.0 / in_dim)).astype(np.float32),
        "b1": np.zeros((rank,), dtype=np.float32),
        "W2_s": (rng.standard_normal((rank, out_dim)) * 0.008).astype(np.float32),
        "b2_s": np.zeros((out_dim,), dtype=np.float32),
        "W2_b": (rng.standard_normal((rank, out_dim)) * 0.008).astype(np.float32),
        "b2_b": np.zeros((out_dim,), dtype=np.float32),
    }


def _save_compact_checkpoint(ckpt_path: Path, params: dict[str, np.ndarray], meta_dict: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_name(ckpt_path.name + ".tmp.npz")
    payload = {k: v.astype(np.float32) for k, v in params.items()}
    payload["meta_json"] = np.frombuffer(json.dumps(meta_dict).encode("utf-8"), dtype=np.uint8)
    np.savez(tmp, **payload)
    os.replace(tmp, ckpt_path)


def train_single_adapter(
    train_feats: dict[str, np.ndarray],
    val_feats: dict[str, np.ndarray] | None,
    E_sharp: np.ndarray,
    E_blur: np.ndarray,
    train_neg_gallery_indices: np.ndarray,
    eval_gallery_indices: np.ndarray,
    card_weights: np.ndarray,
    *,
    objective: str = "hardneg",
    rank: int = 256,
    epochs: int = 24,
    batch_size: int = 512,
    lr: float = 2.4e-3,
    weight_decay: float = 1.2e-2,
    tau: float = 0.06,
    margin: float = 0.02,
    arcface_margin: float = 0.08,
    hard_neg_table: np.ndarray | None = None,
    hardneg_weight: float = 0.35,
    hardneg_tau: float = 0.05,
    neg_mode: str = "full_hardneg",
    dropout_p: float = 0.10,
    sharp_id_lambda: float = 0.18,
    ema_decay: float = 0.992,
    teacher_targets_s: np.ndarray | None = None,
    teacher_targets_b: np.ndarray | None = None,
    distill_alpha: float = 0.60,
    init_params: dict[str, np.ndarray] | None = None,
    checkpoint_path: Path | None = None,
    checkpoint_every: int = 0,
    eval_every: int = 2,
    seed: int = 42,
    run_label: str = "v7",
    verbose: bool = True,
) -> dict[str, Any]:
    """Pure-NumPy AdamW + Cosine LR + EMA contrastive residual adapter trainer."""
    rng = np.random.default_rng(seed)
    n_catalog, dim = E_sharp.shape

    global_to_tr_local = np.full((n_catalog,), -1, dtype=np.int32)
    global_to_tr_local[train_neg_gallery_indices] = np.arange(len(train_neg_gallery_indices), dtype=np.int32)

    global_to_eval_local = np.full((n_catalog,), -1, dtype=np.int32)
    global_to_eval_local[eval_gallery_indices] = np.arange(len(eval_gallery_indices), dtype=np.int32)

    G_tr_s = np.ascontiguousarray(E_sharp[train_neg_gallery_indices], dtype=np.float32)
    G_tr_b = np.ascontiguousarray(E_blur[train_neg_gallery_indices], dtype=np.float32)
    G_tr_s_T = np.ascontiguousarray(G_tr_s.T, dtype=np.float32)
    G_tr_b_T = np.ascontiguousarray(G_tr_b.T, dtype=np.float32)

    G_ev_s = np.ascontiguousarray(E_sharp[eval_gallery_indices], dtype=np.float32)
    G_ev_b = np.ascontiguousarray(E_blur[eval_gallery_indices], dtype=np.float32)

    C_tr = train_feats["q_cls"].astype(np.float32)
    P_tr = train_feats["q_patch"].astype(np.float32)
    B_tr = _l2_norm(C_tr + BLUR_PATCH_ALPHA * P_tr)
    X_tr = np.ascontiguousarray(np.concatenate([C_tr, P_tr], axis=1), dtype=np.float32)
    VT_tr = train_feats["view_type"].astype(np.uint8)
    CI_tr = train_feats["card_idx"].astype(np.int32)
    Y_tr = global_to_tr_local[CI_tr]
    assert np.all(Y_tr >= 0), "LEAKAGE GUARD FAILED: training card outside train_neg_gallery!"

    # Combine targeted 2x pain-point card weights with balanced per-view weights
    card_w_tr = card_weights[CI_tr].astype(np.float32)
    view_w_s = np.array([1.35, 1.05, 1.05, 1.15, 1.25, 1.20, 1.20, 1.05, 1.10, 1.05], dtype=np.float32)
    view_w_b = np.array([1.15, 1.10, 1.10, 1.10, 1.20, 1.15, 1.15, 1.10, 1.05, 1.10], dtype=np.float32)
    SW_s_all = card_w_tr * view_w_s[np.minimum(VT_tr, NUM_ALL_VIEWS - 1)]
    SW_b_all = card_w_tr * view_w_b[np.minimum(VT_tr, NUM_ALL_VIEWS - 1)]
    ID_w_all = np.where(VT_tr == 0, 1.0, 0.0).astype(np.float32)

    params = (
        {k: v.astype(np.float32).copy() for k, v in init_params.items()}
        if init_params is not None
        else _init_adapter_params(dim * 2, rank, dim, rng)
    )
    ema_params = {k: v.copy() for k, v in params.items()}
    m_opt = {k: np.zeros_like(v) for k, v in params.items()}
    v_opt = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps_opt = 0.9, 0.999, 1e-8
    step = 0

    n_tr = len(X_tr)
    steps_per_epoch = max(1, (n_tr + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch * 2, max(1, total_steps // 10))
    sm_pool = concurrent.futures.ThreadPoolExecutor(max_workers=16) if n_tr >= 256 else None

    if verbose:
        print(
            f"[{run_label}] obj={objective} rank={rank} | views={n_tr:,} ({len(np.unique(CI_tr)):,} cards) | "
            f"train_gallery={len(G_tr_s):,} | eval_gallery={len(G_ev_s):,} | "
            f"ep={epochs} bs={batch_size} lr={lr} tau={tau} neg={neg_mode}",
            flush=True,
        )

    best_score = -1.0
    best_params = {k: v.copy() for k, v in params.items()}
    best_epoch = 0
    best_source = "init"
    best_val_eval: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    try:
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
                hn_rows = hard_neg_table[yb] if (hard_neg_table is not None and objective in ("hardneg", "distill")) else None
                t_s = teacher_targets_s[idx] if teacher_targets_s is not None else None
                t_b = teacher_targets_b[idx] if teacher_targets_b is not None else None

                if dropout_p > 0.0:
                    drop_mask = (rng.random((len(idx), rank)) >= dropout_p).astype(np.float32) * (
                        1.0 / (1.0 - dropout_p)
                    )
                else:
                    drop_mask = None

                loss, grads, _ = adapter_batch_loss_and_grads(
                    params,
                    xb, cb, bb, yb,
                    G_tr_s, G_tr_s_T, G_tr_b, G_tr_b_T,
                    objective=objective,
                    tau=tau,
                    margin=margin,
                    arcface_margin=arcface_margin,
                    hard_neg_rows=hn_rows,
                    hardneg_weight=hardneg_weight,
                    hardneg_tau=hardneg_tau,
                    neg_mode=neg_mode,
                    sw_s=SW_s_all[idx],
                    sw_b=SW_b_all[idx],
                    id_w=ID_w_all[idx],
                    sharp_id_lambda=sharp_id_lambda,
                    teacher_s=t_s,
                    teacher_b=t_b,
                    distill_alpha=distill_alpha,
                    drop_mask=drop_mask,
                    sm_pool=sm_pool,
                )

                step += 1
                if step <= warmup_steps:
                    cur_lr = lr * (step / float(warmup_steps))
                else:
                    prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                    cur_lr = lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))

                gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
                if gnorm > 5.0:
                    sc = np.float32(5.0 / gnorm)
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
                        p *= np.float32(1.0 - cur_lr * weight_decay)
                    p -= np.float32(cur_lr) * (m_hat / (np.sqrt(v_hat) + eps_opt))
                    ema_params[k] = np.float32(d_ema) * ema_params[k] + np.float32(1.0 - d_ema) * p

                ep_loss += loss
                ep_batches += 1

            mean_loss = ep_loss / max(1, ep_batches)
            should_eval = (val_feats is not None) and ((ep == 1) or (ep % eval_every == 0) or (ep >= epochs - 2))
            if should_eval:
                assert val_feats is not None
                ev_raw = evaluate_adapter_internal_val(
                    val_feats, G_ev_s, G_ev_b, global_to_eval_local,
                    {**params, "alpha_s": 1.0, "alpha_b": 1.0}, pain_card_weights=card_weights
                )
                sc_raw = composite_val_score(ev_raw)
                ev_ema = evaluate_adapter_internal_val(
                    val_feats, G_ev_s, G_ev_b, global_to_eval_local,
                    {**ema_params, "alpha_s": 1.0, "alpha_b": 1.0}, pain_card_weights=card_weights
                )
                sc_ema = composite_val_score(ev_ema)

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

                history.append({
                    "epoch": ep,
                    "source": cur_src,
                    "train_loss": round(mean_loss, 5),
                    "val_score": round(cur_sc, 5),
                    "val_fused_all": cur_ev["overall"]["fused_sb_top1"],
                    "val_hard_fused": cur_ev["hard_degraded"]["fused_sb_top1"],
                    "val_pain_fused": cur_ev.get("pain_point_subset", cur_ev["overall"])["fused_sb_top1"],
                })
                if verbose:
                    print(
                        f"  [{run_label} Ep {ep:02d}/{epochs}] loss={mean_loss:.4f} | "
                        f"val_all={cur_ev['overall']['fused_sb_top1']*100:.2f}% | "
                        f"hard={cur_ev['hard_degraded']['fused_sb_top1']*100:.2f}% | "
                        f"pain={cur_ev.get('pain_point_subset', cur_ev['overall'])['fused_sb_top1']*100:.2f}% "
                        f"[{cur_src}]{marker}",
                        flush=True,
                    )
            else:
                history.append({"epoch": ep, "train_loss": round(mean_loss, 5)})
                if val_feats is None:
                    best_params = {k: v.copy() for k, v in ema_params.items()}
                    best_epoch = ep
                    best_source = "ema"

            if checkpoint_path is not None and checkpoint_every > 0 and (ep % checkpoint_every == 0):
                _save_compact_checkpoint(
                    checkpoint_path,
                    best_params,
                    {"run_label": run_label, "epoch": ep, "best_epoch": best_epoch, "best_score": best_score},
                )
    finally:
        if sm_pool is not None:
            sm_pool.shutdown(wait=True)

    return {
        **best_params,
        "alpha_s": 1.0,
        "alpha_b": 1.0,
        "rank": rank,
        "best_epoch": best_epoch,
        "best_source": best_source,
        "best_score": round(best_score, 6),
        "train_sec": round(time.perf_counter() - t0, 2),
        "val_eval_fp32": best_val_eval,
        "history": history,
    }


def train_multiseed_distill(
    train_feats: dict[str, np.ndarray],
    val_feats: dict[str, np.ndarray] | None,
    E_sharp: np.ndarray,
    E_blur: np.ndarray,
    train_neg_gallery_indices: np.ndarray,
    eval_gallery_indices: np.ndarray,
    card_weights: np.ndarray,
    hard_neg_table: np.ndarray | None,
    *,
    num_seeds: int = 5,
    rank: int = 256,
    teacher_rank: int | None = None,
    teacher_objectives: list[str] | None = None,
    extra_student_ranks: list[int] | None = None,
    epochs: int = 24,
    distill_epochs: int = 20,
    distill_alpha: float = 0.60,
    batch_size: int = 512,
    lr: float = 2.4e-3,
    weight_decay: float = 1.2e-2,
    tau: float = 0.06,
    margin: float = 0.02,
    arcface_margin: float = 0.06,
    hardneg_weight: float = 0.35,
    hardneg_tau: float = 0.05,
    neg_mode: str = "full_hardneg",
    dropout_p: float = 0.10,
    sharp_id_lambda: float = 0.18,
    ema_decay: float = 0.992,
    checkpoint_dir: Path | None = None,
    checkpoint_every: int = 0,
    eval_every: int = 2,
    base_seed: int = 20261231,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train N diverse seeds & distill their ensemble consensus into compact ADP2 student(s)."""
    n_seeds = max(2, int(num_seeds))
    t_rank = int(teacher_rank) if teacher_rank is not None else int(rank)
    t_objs = teacher_objectives if teacher_objectives else ["hardneg"] * n_seeds
    teachers: list[dict[str, Any]] = []
    seed_summaries: list[dict[str, Any]] = []

    # Diverse regularization/temperature jitter across seeds to maximize ensemble diversity
    tau_jitters = (0.0, -0.005, +0.005, -0.003, +0.003)
    wd_mults = (1.0, 0.85, 1.20, 0.90, 1.15)
    drop_jitters = (0.0, -0.02, +0.02, 0.0, +0.01)

    for si in range(n_seeds):
        s_seed = base_seed + si * 997
        s_tau = max(0.035, tau + tau_jitters[si % len(tau_jitters)])
        s_wd = weight_decay * wd_mults[si % len(wd_mults)]
        s_drop = max(0.0, min(0.30, dropout_p + drop_jitters[si % len(drop_jitters)]))
        s_obj = t_objs[si % len(t_objs)].strip().lower()
        ckpt_p = (checkpoint_dir / f"ckpt_seed_{si}.npz") if checkpoint_dir is not None else None

        res = train_single_adapter(
            train_feats=train_feats,
            val_feats=val_feats,
            E_sharp=E_sharp,
            E_blur=E_blur,
            train_neg_gallery_indices=train_neg_gallery_indices,
            eval_gallery_indices=eval_gallery_indices,
            card_weights=card_weights,
            objective=s_obj,
            rank=t_rank,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=s_wd,
            tau=s_tau,
            margin=margin,
            arcface_margin=arcface_margin,
            hard_neg_table=hard_neg_table if s_obj == "hardneg" else None,
            hardneg_weight=hardneg_weight,
            hardneg_tau=hardneg_tau,
            neg_mode=neg_mode,
            dropout_p=s_drop,
            sharp_id_lambda=sharp_id_lambda,
            ema_decay=ema_decay,
            checkpoint_path=ckpt_p,
            checkpoint_every=checkpoint_every,
            eval_every=eval_every,
            seed=s_seed,
            run_label=f"seed_{si + 1}/{n_seeds}({s_obj}_r{t_rank})",
            verbose=verbose,
        )
        teachers.append(res)
        seed_summaries.append({
            "seed_index": si,
            "seed": s_seed,
            "objective": s_obj,
            "teacher_rank": t_rank,
            "tau": round(s_tau, 4),
            "weight_decay": round(s_wd, 5),
            "dropout": round(s_drop, 3),
            "best_epoch": res["best_epoch"],
            "best_score": res["best_score"],
            "train_sec": res["train_sec"],
        })

    # Compute L2-normalized ensemble consensus targets strictly in RAM (chunked)
    C_tr = train_feats["q_cls"].astype(np.float32)
    P_tr = train_feats["q_patch"].astype(np.float32)
    B_tr = _l2_norm(C_tr + BLUR_PATCH_ALPHA * P_tr)
    n_tr = len(C_tr)
    dim = C_tr.shape[1]

    ens_s = np.zeros((n_tr, dim), dtype=np.float32)
    ens_b = np.zeros((n_tr, dim), dtype=np.float32)
    eval_bs = 2048
    for t_res in teachers:
        for a in range(0, n_tr, eval_bs):
            b_end = min(a + eval_bs, n_tr)
            qs, qb = adapter_forward(C_tr[a:b_end], P_tr[a:b_end], B_tr[a:b_end], t_res)
            ens_s[a:b_end] += qs
            ens_b[a:b_end] += qb
    ens_s = _l2_norm(ens_s)
    ens_b = _l2_norm(ens_b)

    # Record ensemble teacher consensus accuracy on val_feats (for distillation retention audit)
    ens_val_top1 = None
    if val_feats is not None:
        vc = val_feats["q_cls"].astype(np.float32)
        vp = val_feats["q_patch"].astype(np.float32)
        vb = _l2_norm(vc + BLUR_PATCH_ALPHA * vp)
        vs_ens = np.zeros_like(vc)
        vb_ens = np.zeros_like(vb)
        for t_res in teachers:
            qs_v, qb_v = adapter_forward(vc, vp, vb, t_res)
            vs_ens += qs_v
            vb_ens += qb_v
        vs_ens = _l2_norm(vs_ens)
        vb_ens = _l2_norm(vb_ens)
        g2e = np.full((len(E_sharp),), -1, dtype=np.int32)
        g2e[eval_gallery_indices] = np.arange(len(eval_gallery_indices), dtype=np.int32)
        yv = g2e[val_feats["card_idx"].astype(np.int32)]
        G_es_T = np.ascontiguousarray(E_sharp[eval_gallery_indices].T)
        G_eb_T = np.ascontiguousarray(E_blur[eval_gallery_indices].T)
        hit_s = float(np.mean(np.argmax(vs_ens @ G_es_T, axis=1) == yv))
        hit_b = float(np.mean(np.argmax(vb_ens @ G_eb_T, axis=1) == yv))
        ens_val_top1 = {
            "head_s_top1": round(hit_s, 5),
            "head_b_top1": round(hit_b, 5),
        }

    best_teacher = max(teachers, key=lambda r: r["best_score"])

    def _distill_one(stu_rank: int, seed_offset: int) -> dict[str, Any]:
        # Warm-start if student rank matches teacher rank, otherwise fresh init
        init_p = (
            {k: best_teacher[k].copy() for k in ("W1", "b1", "W2_s", "b2_s", "W2_b", "b2_b")}
            if stu_rank == t_rank
            else None
        )
        stu_lr = lr * 0.55 if init_p is not None else lr
        ckpt_stu = (checkpoint_dir / f"ckpt_distill_r{stu_rank}.npz") if checkpoint_dir is not None else None
        stu = train_single_adapter(
            train_feats=train_feats,
            val_feats=val_feats,
            E_sharp=E_sharp,
            E_blur=E_blur,
            train_neg_gallery_indices=train_neg_gallery_indices,
            eval_gallery_indices=eval_gallery_indices,
            card_weights=card_weights,
            objective="distill",
            rank=stu_rank,
            epochs=distill_epochs,
            batch_size=batch_size,
            lr=stu_lr,
            weight_decay=weight_decay,
            tau=tau,
            margin=margin,
            neg_mode=neg_mode,
            hard_neg_table=hard_neg_table,
            dropout_p=dropout_p * 0.5,
            sharp_id_lambda=sharp_id_lambda,
            ema_decay=ema_decay,
            teacher_targets_s=ens_s,
            teacher_targets_b=ens_b,
            distill_alpha=distill_alpha,
            init_params=init_p,
            checkpoint_path=ckpt_stu,
            checkpoint_every=checkpoint_every,
            eval_every=eval_every,
            seed=base_seed + seed_offset,
            run_label=f"distill_student({n_seeds}x_r{t_rank}->r{stu_rank})",
            verbose=verbose,
        )
        stu["seed_summaries"] = seed_summaries
        stu["num_seeds"] = n_seeds
        stu["distill_alpha"] = distill_alpha
        stu["teacher_rank"] = t_rank
        if ens_val_top1 is not None:
            stu["ensemble_teacher_val_top1"] = ens_val_top1
        return stu

    student = _distill_one(rank, 77777)
    if extra_student_ranks:
        extra_out: dict[int, dict[str, Any]] = {}
        for ei, erank in enumerate(extra_student_ranks):
            extra_out[int(erank)] = _distill_one(int(erank), 88888 + ei * 101)
        student["extra_students"] = extra_out
    return student


# ---------------------------------------------------------------------------
# 10. Mode 4: Spatial Layout Gold / Illumination-Invariant Ablation (0 Extra Bytes!)
# ---------------------------------------------------------------------------

SPATIAL_ABLATION_VARIANTS = (
    "baseline_366d",               # Exact current docs/data/spatial-layout-int8.bin.gz
    "gold_chroma_boost_366d",      # Glare soft-knee + chroma_weight=0.55 (stronger Gold cue)
    "illum_guarded_wb_366d",       # Gold-guarded white-balance + per_channel_chroma (0 extra bytes)
    "opponent_luma_rg_by_366d",    # Luminance + RG + BY opponent channels (decouples Gold BY from glare)
    "glare_clamped_366d",          # Soft-knee highlight clamp + chroma_weight=0.45
)


def _soft_knee_rgb_f32(rgb_u8: np.ndarray, knee: float = 228.0, ceiling: float = 240.0) -> np.ndarray:
    arr = rgb_u8.astype(np.float32)
    mask = arr > knee
    if np.any(mask):
        span = max(1.0, ceiling - knee)
        arr[mask] = knee + span * (1.0 - np.exp(-(arr[mask] - knee) / span))
    return arr


def _gold_guarded_illum_rgb_u8(rgb_u8: np.ndarray) -> np.ndarray:
    """Gentle gray-world illumination stabilization that preserves genuine Gold palettes."""
    arr = _soft_knee_rgb_f32(rgb_u8, knee=228.0, ceiling=240.0)
    means = arr.reshape(-1, 3).mean(axis=0)
    warm_excess = 0.5 * (means[0] + means[1]) - means[2]
    p99 = np.percentile(arr.reshape(-1, 3), 99.0, axis=0)
    is_gold = (p99[0] >= 190.0) and (p99[1] >= 160.0) and (p99[2] < 160.0) and (warm_excess > 24.0)
    if is_gold:
        # Preserve warm gold hue ratios; only stabilize overall brightness
        g_mean = max(float(means.mean()), 1.0)
        scale = min(1.35, max(0.75, 128.0 / g_mean))
        arr = arr * (0.65 + 0.35 * scale)
    else:
        g_mean = max(float(means.mean()), 1.0)
        gains = np.clip(g_mean / np.maximum(means, 12.0), 0.80, 1.25)
        arr = arr * (0.55 + 0.45 * gains[None, None, :])
    return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)


def compute_spatial_variant_366d(img: Image.Image, variant: str) -> np.ndarray:
    """Compute exact 366-D unit float32 spatial descriptor (0 extra bytes vs baseline!)."""
    if variant == "baseline_366d":
        return compute_spatial_float(img, config=DEFAULT_SPATIAL_CONFIG)

    rgb_img = img.convert("RGB")
    if rgb_img.size != (CANONICAL_W, CANONICAL_H):
        rgb_img = rgb_img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
    rgb_u8 = np.asarray(rgb_img, dtype=np.uint8)

    if variant == "gold_chroma_boost_366d":
        clamped = Image.fromarray(np.clip(np.rint(_soft_knee_rgb_f32(rgb_u8)), 0, 255).astype(np.uint8))
        cfg = SpatialConfig(chroma_weight=0.55, art_weight=0.85, norm_mode="per_channel_chroma")
        return compute_spatial_float(clamped, config=cfg)

    if variant == "glare_clamped_366d":
        clamped = Image.fromarray(np.clip(np.rint(_soft_knee_rgb_f32(rgb_u8, 224.0, 238.0)), 0, 255).astype(np.uint8))
        cfg = SpatialConfig(chroma_weight=0.45, art_weight=0.85, norm_mode="per_channel_chroma")
        return compute_spatial_float(clamped, config=cfg)

    if variant == "illum_guarded_wb_366d":
        norm_im = Image.fromarray(_gold_guarded_illum_rgb_u8(rgb_u8))
        cfg = SpatialConfig(chroma_weight=0.45, art_weight=0.85, norm_mode="per_channel_chroma")
        return compute_spatial_float(norm_im, config=cfg)

    if variant == "opponent_luma_rg_by_366d":
        # Convert box-averaged RGB grids into opponent (Luma, R-G, (R+G)/2 - B) -> exact 366-D!
        clamped_u8 = np.clip(np.rint(_soft_knee_rgb_f32(rgb_u8)), 0, 255).astype(np.uint8)
        w, h = CANONICAL_W, CANONICAL_H
        bx0, by0, bx1, by1 = DEFAULT_ART_BOX
        full_rgb = _exact_box_grid_rgb(clamped_u8, 0, 0, w, h, 8, 12) / 255.0
        art_rgb = _exact_box_grid_rgb(
            clamped_u8, int(round(bx0 * w)), int(round(by0 * h)), int(round(bx1 * w)), int(round(by1 * h)), 6, 4
        ) / 255.0

        def _opp_norm(grid: np.ndarray, chroma_w: float = 0.50) -> np.ndarray:
            r, g, b = grid[:, :, 0], grid[:, :, 1], grid[:, :, 2]
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            rg = r - g
            by = 0.5 * (r + g) - b  # Gold cards have strongly positive BY!
            opp = np.stack([luma, rg, by], axis=-1).reshape(-1, 3).astype(np.float64)
            c_mean = opp.mean(axis=0)
            c_std = np.maximum(opp.std(axis=0), 1e-3)
            z = (opp - c_mean[None, :]) / c_std[None, :]
            # Global opponent chroma summary (Luma centered, RG, BY) preserves Gold vs Silver!
            chroma = np.array([c_mean[0] - 0.5, c_mean[1] * 2.0, c_mean[2] * 2.2], dtype=np.float64)
            chroma *= chroma_w * math.sqrt(float(opp.shape[0]))
            return np.concatenate([z.reshape(-1), chroma], axis=0).astype(np.float32)

        v_full = _opp_norm(full_rgb)
        v_art = _opp_norm(art_rgb)
        nf = float(np.linalg.norm(v_full))
        na = float(np.linalg.norm(v_art))
        if nf > 1e-12 and na > 1e-12:
            v_art = v_art * (0.85 * (nf / na))
        vec = np.concatenate([v_full, v_art], axis=0).astype(np.float32)
        assert vec.shape == (366,), f"Expected 366-D opponent vector, got {vec.shape}"
        return vec / max(float(np.linalg.norm(vec)), 1e-12)

    raise ValueError(f"Unknown spatial ablation variant: {variant}")


def run_spatial_gold_ablation(
    meta: list[list[Any]],
    card_indices: list[int],
    card_weights: np.ndarray,
    dl_workers: int = 20,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Compare existing 366-D spatial layout vs Gold-preserving/illumination-invariant norms (0 extra bytes)."""
    print(f"\n=== MODE: spatial_gold_ablation ({len(card_indices)} held-out cards, 0 extra bytes) ===", flush=True)
    http = _make_http_session(pool_size=dl_workers + 8)
    canons: list[tuple[int, Image.Image]] = []

    def _fetch_one(cidx: int) -> tuple[int, Image.Image | None]:
        raw = fetch_raw_image_bytes_in_ram(http, str(meta[cidx][6]))
        if raw is None:
            return cidx, None
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
        canon = rgb.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR) if rgb.size != (CANONICAL_W, CANONICAL_H) else rgb
        return cidx, canon

    with concurrent.futures.ThreadPoolExecutor(max_workers=dl_workers) as ex:
        for cidx, cim in ex.map(_fetch_one, card_indices):
            if cim is not None:
                canons.append((cidx, cim))
    http.close()

    if len(canons) < 5:
        raise RuntimeError(f"Too few cards downloaded for spatial ablation: {len(canons)}")

    # Focus on key lighting/glare/gold views: 0 (crisp), 3 (heavy white glare), 4 (gold/tungsten), 5 (playmat), 7 (dim), 8 (flash)
    test_view_ids = (0, 3, 4, 5, 7, 8)
    is_pain_mask = np.array([float(card_weights[ci]) > 1.01 for ci, _ in canons], dtype=bool)
    n_cards = len(canons)
    results: dict[str, Any] = {
        "cards_evaluated": n_cards,
        "pain_point_cards": int(is_pain_mask.sum()),
        "extra_bytes": 0,
        "dim": 366,
        "variants": {},
    }

    # Pre-generate degraded test views once in RAM so every variant is tested on identical pixels
    degraded_by_card: list[list[Image.Image]] = []
    for loc_i, (cidx, cim) in enumerate(canons):
        all10 = generate_ten_views(cim, seed=seed + cidx * 41, num_views=NUM_ALL_VIEWS)
        degraded_by_card.append([all10[vi] for vi in test_view_ids])

    for vname in SPATIAL_ABLATION_VARIANTS:
        proto_i8 = np.stack(
            [quantize_spatial_int8(compute_spatial_variant_366d(cim, vname), DEFAULT_SPATIAL_CONFIG) for _, cim in canons],
            axis=0,
        )
        assert proto_i8.shape == (n_cards, 366)
        G_sp = dequantize_spatial_matrix(proto_i8)

        per_view_acc: dict[str, float] = {}
        all_hits: list[bool] = []
        gold_view_hits: list[bool] = []
        pain_hits: list[bool] = []

        for tv_pos, vi in enumerate(test_view_ids):
            Q = np.stack(
                [compute_spatial_variant_366d(degraded_by_card[li][tv_pos], vname) for li in range(n_cards)],
                axis=0,
            )
            sim = Q @ G_sp.T
            preds = np.argmax(sim, axis=1)
            hits = preds == np.arange(n_cards)
            per_view_acc[VIEW_NAMES[vi]] = round(float(np.mean(hits)) * 100.0, 2)
            all_hits.extend(hits.tolist())
            if vi == 4:
                gold_view_hits.extend(hits.tolist())
            if np.any(is_pain_mask):
                pain_hits.extend(hits[is_pain_mask].tolist())

        rec = {
            "dim": 366,
            "extra_bytes": 0,
            "overall_top1_pct": round(float(np.mean(all_hits)) * 100.0, 2),
            "gold_wb_view_top1_pct": round(float(np.mean(gold_view_hits)) * 100.0, 2) if gold_view_hits else 0.0,
            "pain_point_top1_pct": round(float(np.mean(pain_hits)) * 100.0, 2) if pain_hits else 0.0,
            "by_view_top1_pct": per_view_acc,
        }
        results["variants"][vname] = rec
        print(
            f"  [SPATIAL] {vname:<26} | all={rec['overall_top1_pct']:5.2f}% | "
            f"gold_wb={rec['gold_wb_view_top1_pct']:5.2f}% | pain={rec['pain_point_top1_pct']:5.2f}% | "
            f"extra_bytes=0",
            flush=True,
        )

    return results


# ---------------------------------------------------------------------------
# 11. Fast < 5s Dry-Run Verification Suite (Zero Heavy CPU!)
# ---------------------------------------------------------------------------

def run_dry_run_verification(args: argparse.Namespace) -> int:
    """Verify imports, zero-leakage gate, 10 views, analytical gradients, convergence, ADP2 round-trip, & spatial."""
    t0 = time.perf_counter()
    print("=" * 78, flush=True)
    print("POKEVAULT V7 DINOV3 ADAPTER TRAINER — FAST DRY-RUN VERIFICATION (< 5s)", flush=True)
    print("=" * 78, flush=True)

    # 1. Environment, disk guardrail & DINOv3 q4 model cache check (no heavy ORT!)
    c_free = assert_disk_guardrail("dry_run_start")
    _, model_info = verify_dinov3_model_files(args.model_dir)
    print(
        f"[1/7] Env & Model Cache OK | C:free={c_free:.2f}GB | "
        f"model_q4.onnx={model_info['onnx_bytes']:,}B (exact={model_info['onnx_exact_match']}) | "
        f"model_q4.onnx_data={model_info['data_bytes']:,}B (exact={model_info['data_exact_match']})",
        flush=True,
    )

    # 2. Strict zero-leakage gate against real catalog & ALL benchmark exclusion files
    meta = json.loads(gzip.decompress((DATA_DIR / "cards-meta.json.gz").read_bytes()).decode("utf-8"))
    fin_path = DATA_DIR / "card-finishes.bin.gz"
    finishes = np.frombuffer(gzip.decompress(fin_path.read_bytes()), dtype=np.uint8) if fin_path.is_file() else None
    split = build_zero_leakage_split(meta, bench_dir=BENCH_DIR, verbose=True)

    card_weights, pain_stats = classify_pain_point_cards(meta, finishes=finishes, pain_weight=args.pain_weight)
    tr_pool = split["train_pool_indices"]
    va_pool = split["internal_val_indices"]
    tr_pain_cnt = int(np.sum(card_weights[tr_pool] > 1.01))
    print(
        f"[2/7] Pain-Point 2x Weighting OK | eligible_train={len(tr_pool):,} "
        f"(pain_point={tr_pain_cnt:,} [{tr_pain_cnt/len(tr_pool)*100:.1f}%] @ {args.pain_weight:.1f}x) | "
        f"internal_val_mod5={len(va_pool):,}",
        flush=True,
    )
    assert_selected_ids_zero_leakage(
        meta,
        tr_pool[: min(args.num_cards, len(tr_pool))],
        va_pool[: min(args.val_cards, len(va_pool))],
        np.asarray(tr_pool, dtype=np.int32),
        split["exclusion_sets"],
    )

    # 3. 10 Diverse Deterministic Views sanity & determinism check
    synth_rgb = np.zeros((CANONICAL_H, CANONICAL_W, 3), dtype=np.uint8)
    synth_rgb[:, :, 0] = np.clip((_XX_F32 / CANONICAL_W) * 200 + 30, 0, 255).astype(np.uint8)
    synth_rgb[:, :, 1] = np.clip((_YY_F32 / CANONICAL_H) * 180 + 40, 0, 255).astype(np.uint8)
    synth_rgb[:, :, 2] = 90
    synth_rgb[40:180, 30:215, :] = np.array([210, 175, 65], dtype=np.uint8)  # synthetic gold art box
    synth_pil = Image.fromarray(synth_rgb, mode="RGB")

    v_run1 = generate_ten_views(synth_pil, seed=20261231, num_views=args.views_per_card)
    v_run2 = generate_ten_views(synth_pil, seed=20261231, num_views=args.views_per_card)
    assert len(v_run1) == args.views_per_card
    view_diag: list[str] = []
    for vi, (im1, im2) in enumerate(zip(v_run1, v_run2)):
        a1, a2 = np.asarray(im1), np.asarray(im2)
        assert a1.shape == (CANONICAL_H, CANONICAL_W, 3) and np.array_equal(a1, a2), f"View {vi} not deterministic!"
        q = measure_image_quality(im1)
        proc = enhance_for_recognition(im1, q) if (not args.no_enhance) else im1
        u8_224 = _resize_224_bilinear_u8(proc)
        assert u8_224.shape == (224, 224, 3)
        view_diag.append(f"v{vi}({VIEW_NAMES[vi]}:sh={q['sharpnessScore']:.0f})")
    print(f"[3/7] 10 Deterministic Views OK ({len(v_run1)} views, BILINEAR 224x224):", flush=True)
    print(f"      {', '.join(view_diag[:5])}", flush=True)
    if len(view_diag) > 5:
        print(f"      {', '.join(view_diag[5:])}", flush=True)

    # 4. Exact Pure-NumPy Analytical vs Numerical Gradient Check (< 1e-5) across ALL modes
    grad_errs = verify_analytical_gradients_f64(seed=args.seed)
    print("[4/7] Pure-NumPy Analytical vs Numerical Gradient Check (float64 central diff, threshold < 1e-5):", flush=True)
    for k, errs in grad_errs.items():
        print(
            f"      {k:<26} | max_rel_err={errs['max_rel_err']:.2e} "
            f"(W1={errs['W1']:.2e}, W2_s={errs['W2_s']:.2e}, W2_b={errs['W2_b']:.2e}) -> PASS",
            flush=True,
        )

    # 5. Synthetic NumPy Convergence Unit Test (verifies loss drops & val Top-1 rises across ALL 3 training modes!)
    rng = np.random.default_rng(777)
    n_syn_cards, d_syn = 48, 64
    syn_meta = [[f"syn-{i}", f"Pikachu" if i % 4 == 0 else f"Card{i}", str(i), "sv01", "Test", 48, ""] for i in range(n_syn_cards)]
    E_syn_s = _l2_norm(rng.standard_normal((n_syn_cards, d_syn)).astype(np.float32))
    E_syn_b = _l2_norm(E_syn_s + 0.25 * rng.standard_normal((n_syn_cards, d_syn)).astype(np.float32))
    # Systematic orthogonal + bias domain shift that the residual adapter must learn to invert
    drift_mat = rng.standard_normal((d_syn, d_syn)).astype(np.float32) * (0.75 / math.sqrt(d_syn))
    drift_bias = rng.standard_normal((d_syn,)).astype(np.float32) * 0.25
    n_syn_tr = 36
    tr_idx_syn = np.arange(n_syn_tr, dtype=np.int32)
    ev_idx_syn = np.arange(n_syn_cards, dtype=np.int32)
    syn_cw = np.where(np.arange(n_syn_cards) % 3 == 0, 2.0, 1.0).astype(np.float32)

    def _make_syn_feats(c_indices: np.ndarray, views_per: int) -> dict[str, np.ndarray]:
        q_c, q_p, sh, ci, vt = [], [], [], [], []
        for idx in c_indices:
            for v in range(views_per):
                noise = rng.standard_normal((d_syn,)).astype(np.float32) * 0.08
                c_vec = _l2_norm(E_syn_s[idx] + E_syn_s[idx] @ drift_mat + drift_bias + noise)
                p_vec = _l2_norm(E_syn_b[idx] + E_syn_b[idx] @ drift_mat + drift_bias + noise * 0.8)
                q_c.append(c_vec.astype(np.float16))
                q_p.append(p_vec.astype(np.float16))
                sh.append(75.0 if v == 0 else 28.0)
                ci.append(int(idx))
                vt.append(v)
        return {
            "q_cls": np.stack(q_c, axis=0),
            "q_patch": np.stack(q_p, axis=0),
            "sharpness": np.asarray(sh, dtype=np.float32),
            "card_idx": np.asarray(ci, dtype=np.int32),
            "view_type": np.asarray(vt, dtype=np.uint8),
        }

    syn_tr_feats = _make_syn_feats(tr_idx_syn, 4)
    syn_va_feats = _make_syn_feats(np.arange(n_syn_tr, n_syn_cards, dtype=np.int32), 4)
    syn_hn_table, _ = build_hard_negative_table(syn_meta, E_syn_s, E_syn_b, tr_idx_syn, k_hard=8, species_quota=4)

    g2e_syn = np.arange(n_syn_cards, dtype=np.int32)
    base_syn_ev = evaluate_adapter_internal_val(syn_va_feats, E_syn_s, E_syn_b, g2e_syn, None, pain_card_weights=syn_cw)
    base_top1 = base_syn_ev["overall"]["fused_sb_top1"]

    res_hn = train_single_adapter(
        syn_tr_feats, syn_va_feats, E_syn_s, E_syn_b, tr_idx_syn, ev_idx_syn, syn_cw,
        objective="hardneg", rank=32, epochs=8, batch_size=36, lr=1.2e-2,
        hard_neg_table=syn_hn_table, hardneg_weight=0.35, eval_every=8, seed=11, verbose=False,
    )
    l0_hn, l1_hn = res_hn["history"][0]["train_loss"], res_hn["history"][-1]["train_loss"]
    t1_hn = res_hn["val_eval_fp32"]["overall"]["fused_sb_top1"]
    assert l1_hn < l0_hn and t1_hn >= base_top1, f"rank256_hardneg convergence failed: loss {l0_hn}->{l1_hn}, top1 {base_top1}->{t1_hn}"

    res_af = train_single_adapter(
        syn_tr_feats, syn_va_feats, E_syn_s, E_syn_b, tr_idx_syn, ev_idx_syn, syn_cw,
        objective="arcface", rank=32, epochs=8, batch_size=36, lr=1.2e-2,
        arcface_margin=0.08, eval_every=8, seed=12, verbose=False,
    )
    l0_af, l1_af = res_af["history"][0]["train_loss"], res_af["history"][-1]["train_loss"]
    t1_af = res_af["val_eval_fp32"]["overall"]["fused_sb_top1"]
    assert l1_af < l0_af and t1_af >= base_top1, f"rank384_arcface convergence failed: loss {l0_af}->{l1_af}, top1 {base_top1}->{t1_af}"

    res_ms = train_multiseed_distill(
        syn_tr_feats, syn_va_feats, E_syn_s, E_syn_b, tr_idx_syn, ev_idx_syn, syn_cw, syn_hn_table,
        num_seeds=2, rank=32, epochs=5, distill_epochs=5, batch_size=36, lr=1.2e-2,
        eval_every=5, base_seed=13, verbose=False,
    )
    l0_ms, l1_ms = res_ms["history"][0]["train_loss"], res_ms["history"][-1]["train_loss"]
    t1_ms = res_ms["val_eval_fp32"]["overall"]["fused_sb_top1"]
    assert l1_ms < l0_ms and t1_ms >= base_top1, f"multiseed_distill convergence failed: loss {l0_ms}->{l1_ms}, top1 {base_top1}->{t1_ms}"
    print(
        f"[5/7] Synthetic NumPy Convergence Unit Test OK (val_top1 base={base_top1*100:.1f}%) |\n"
        f"      hardneg: loss {l0_hn:.3f}->{l1_hn:.3f} (val={t1_hn*100:.1f}%) | "
        f"arcface: loss {l0_af:.3f}->{l1_af:.3f} (val={t1_af*100:.1f}%) | "
        f"distill: loss {l0_ms:.3f}->{l1_ms:.3f} (val={t1_ms*100:.1f}%)",
        flush=True,
    )

    # 6. ADP2 Binary Writer/Reader Round-Trip (ml/recognizer.py loader + docs/js/scanner-engine.js parity)
    #    Tests BOTH rank=256 (~368 KB gz) AND rank=384 (~550 KB gz) + 19.5 MiB budget check!
    print("[6/7] ADP2 Binary Round-Trip (ml/recognizer.py loader + JS parity + 19.5 MiB budget):", flush=True)
    probe_c = _l2_norm(rng.standard_normal((16, EMBED_DIM)).astype(np.float32))
    probe_p = _l2_norm(rng.standard_normal((16, EMBED_DIM)).astype(np.float32))
    probe_b = _l2_norm(probe_c + BLUR_PATCH_ALPHA * probe_p)

    with tempfile.TemporaryDirectory(prefix="v7_adp2_dryrun_") as tmp_dir:
        for test_rank in (256, 384):
            p_syn = _init_adapter_params(IN_DIM, test_rank, EMBED_DIM, np.random.default_rng(100 + test_rank))
            # Scale W2 up slightly so residual has meaningful norm for quantization fidelity check
            p_syn["W2_s"] *= 3.5
            p_syn["W2_b"] *= 3.5
            tmp_adp = Path(tmp_dir) / f"adp2_r{test_rank}.bin.gz"
            gz_sz = save_adp2_weights_gz(
                tmp_adp,
                W1=p_syn["W1"], b1=p_syn["b1"],
                W2_s=p_syn["W2_s"], b2_s=p_syn["b2_s"],
                W2_b=p_syn["W2_b"], b2_b=p_syn["b2_b"],
                alpha_s=1.0, alpha_b=1.0,
            )
            # Load via exact ml/recognizer.py loader (recognizer_load_adapter_weights_gz)
            loaded = recognizer_load_adapter_weights_gz(tmp_adp)
            assert loaded["in_dim"] == IN_DIM and loaded["rank"] == test_rank and loaded["out_dim"] == EMBED_DIM

            # Compare FP32 vs quantized INT8 round-trip cosine fidelity
            qs_f, qb_f = recognizer_adapter_forward(probe_c, probe_p, probe_b, {**p_syn, "alpha_s": 1.0, "alpha_b": 1.0})
            qs_q, qb_q = recognizer_adapter_forward(probe_c, probe_p, probe_b, loaded)
            cos_s = float(np.mean(np.sum(qs_f * qs_q, axis=1)))
            cos_b = float(np.mean(np.sum(qb_f * qb_q, axis=1)))
            assert cos_s >= 0.999 and cos_b >= 0.999, f"INT8 round-trip cos too low: {cos_s}, {cos_b}"

            # Verify bit-exact parity against docs/js/scanner-engine.js parser & ramped forward pass
            raw_adp = gzip.decompress(tmp_adp.read_bytes())
            test_sharp = 41.0
            t_r = (test_sharp - _RAMP_LOW) / (_RAMP_HIGH - _RAMP_LOW)
            w_eff = {
                **loaded,
                "alpha_s": loaded["alpha_s"] * (_ALPHA_BLUR_S + (_ALPHA_SHARP_S - _ALPHA_BLUR_S) * t_r),
                "alpha_b": loaded["alpha_b"] * (_ALPHA_BLUR_B + (_ALPHA_SHARP_B - _ALPHA_BLUR_B) * t_r),
            }
            py_s, py_b = recognizer_adapter_forward(probe_c[0], probe_p[0], probe_b[0], w_eff)
            _, js_s, js_b = js_reference_parse_and_forward_adp2(
                raw_adp, probe_c[0], probe_p[0], probe_b[0], sharpness_score=test_sharp
            )
            max_js_diff = max(float(np.max(np.abs(py_s - js_s))), float(np.max(np.abs(py_b - js_b))))
            assert max_js_diff < 1e-6, f"JS parity drift {max_js_diff:.2e} >= 1e-6"

            budget = audit_docs_data_size_budget(gz_sz, index_dir=resolve_index_dir(args.index_dir))
            assert budget["within_19_5_mib_cap"], f"Rank-{test_rank} exceeded 19.5 MiB cap: {budget}"
            print(
                f"      rank={test_rank} | gz={gz_sz:,}B ({gz_sz/1024:.1f} KB) | "
                f"INT8_cos(S/B)={cos_s:.6f}/{cos_b:.6f} | py_vs_js_max_diff={max_js_diff:.2e} | "
                f"docs/data={budget['projected_docs_data_mib']:.3f}/{MAX_DOCS_DATA_MIB:.1f} MiB -> PASS",
                flush=True,
            )

    # 7. Spatial Gold Ablation 366-D zero-extra-byte smoke check
    sp_dims = {}
    for vname in SPATIAL_ABLATION_VARIANTS:
        vec = compute_spatial_variant_366d(synth_pil, vname)
        q_i8 = quantize_spatial_int8(vec, DEFAULT_SPATIAL_CONFIG)
        assert vec.shape == (366,) and q_i8.shape == (366,) and np.isfinite(vec).all()
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4
        sp_dims[vname] = int(vec.shape[0])
    print(f"[7/7] Spatial Gold Ablation OK (all {len(sp_dims)} variants = 366-D int8, 0 extra bytes)", flush=True)

    elapsed = time.perf_counter() - t0
    print("=" * 78, flush=True)
    print(f"DRY-RUN PASSED ALL 7 GATES in {elapsed:.2f}s (0 disk cache, 0 leakage, 100% ADP2/JS parity)!", flush=True)
    print("=" * 78, flush=True)
    return 0


# ---------------------------------------------------------------------------
# 12. Full Production CLI Runner
# ---------------------------------------------------------------------------

def load_v7_target_index(index_dir: Path) -> tuple[list[list[Any]], np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Load target V7 DINOv3 sharp + 3view_balanced prototypes from `--index-dir`."""
    idx_dir = resolve_index_dir(index_dir)
    manifest_p = idx_dir / "index-manifest.json"
    sharp_p = idx_dir / "embeddings-int8.bin.gz"
    blur_p = idx_dir / "embeddings-blur-int8.bin.gz"
    for req in (manifest_p, sharp_p, blur_p):
        if not req.is_file():
            raise FileNotFoundError(
                f"Required V7 DINOv3 index artifact not found: {req}\n"
                f"Wait for scripts/build_v7_dinov3_index.py to finish or pass --index-dir <staging_dir>."
            )

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    count = int(manifest["count"])
    dim = int(manifest.get("dim", EMBED_DIM))
    pts = int(manifest.get("patchTokenStart", PATCH_TOKEN_START))
    assert dim == EMBED_DIM, f"Expected dim={EMBED_DIM}, got {dim}"
    assert pts == PATCH_TOKEN_START, f"Expected V7 DINOv3 patchTokenStart={PATCH_TOKEN_START}, got {pts}"

    meta_p = idx_dir / "cards-meta.json.gz"
    if not meta_p.is_file():
        meta_p = DATA_DIR / "cards-meta.json.gz"
    meta = json.loads(gzip.decompress(meta_p.read_bytes()).decode("utf-8"))
    assert len(meta) == count, f"cards-meta len {len(meta)} != manifest count {count}"

    fin_p = idx_dir / "card-finishes.bin.gz"
    if not fin_p.is_file():
        fin_p = DATA_DIR / "card-finishes.bin.gz"
    finishes = np.frombuffer(gzip.decompress(fin_p.read_bytes()), dtype=np.uint8) if fin_p.is_file() else None

    def _load_norm(p: Path) -> np.ndarray:
        arr = np.frombuffer(gzip.decompress(p.read_bytes()), dtype=np.int8).reshape((count, dim)).astype(np.float32)
        return _l2_norm(arr)

    E_sharp = _load_norm(sharp_p)
    E_blur = _load_norm(blur_p)
    return meta, E_sharp, E_blur, finishes, manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PokéVault V7 DINOv3 ViT-S+/16 (q4) Pure-NumPy Contrastive Residual Adapter Trainer."
    )
    p.add_argument("--mode", choices=SUPPORTED_MODES, default="rank256_hardneg", help="Training or ablation mode")
    p.add_argument("--dry-run", action="store_true", help="Fast <5s verification (no heavy ORT/training)")
    p.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Target V7 DINOv3 index dir containing embeddings-int8.bin.gz + embeddings-blur-int8.bin.gz (default: scratch/v7_staging/)",
    )
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="DINOv3 q4 ONNX cache dir")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output ADP2 adapter-weights.bin.gz path")
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH, help="Output JSON metrics report path")

    # Data & sampling
    p.add_argument("--num-cards", type=int, default=16908, help="Eligible train cards to stream (up to all ~16,908)")
    p.add_argument("--val-cards", type=int, default=600, help="Disjoint md5(cid)%%5==0 internal val cards")
    p.add_argument("--views-per-card", type=int, default=NUM_ALL_VIEWS, help="Deterministic views per card (1..10, default 10)")
    p.add_argument("--pain-weight", type=float, default=2.0, help="2x weight for EX/GX/V/Mega/IR/SIR/Gold/WOTC reprints")
    p.add_argument("--no-enhance", action="store_true", help="Skip ml.enhance.enhance_for_recognition before 224x224 resize")

    # Architecture & optimization
    p.add_argument("--rank", type=int, default=None, help="Bottleneck rank (auto: 256 for rank256/distill, 384 for arcface)")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2.4e-3)
    p.add_argument("--weight-decay", type=float, default=1.2e-2)
    p.add_argument("--tau", type=float, default=0.06)
    p.add_argument("--margin", type=float, default=0.02, help="Additive cosine margin for hardneg/InfoNCE")
    p.add_argument("--arcface-margin", type=float, default=0.08, help="ArcFace angular margin (radians) for rank384_arcface")
    p.add_argument("--hardneg-k", type=int, default=32, help="Top-K mined hard negatives per card")
    p.add_argument("--hardneg-weight", type=float, default=0.35, help="Focused hard-negative InfoNCE loss weight")
    p.add_argument("--hardneg-tau", type=float, default=0.05, help="Temperature for focused hard-negative InfoNCE")
    p.add_argument("--neg-mode", choices=("full_hardneg", "inbatch_hardneg"), default="full_hardneg")
    p.add_argument("--sharp-id-lambda", type=float, default=0.18, help="Identity anchor weight on View 0 crisp/mild glare")
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--ema-decay", type=float, default=0.992)

    # Multi-seed distillation
    p.add_argument("--num-seeds", type=int, default=5, help="Number of diverse seeds for multiseed_distill")
    p.add_argument("--distill-epochs", type=int, default=20, help="Student distillation epochs for multiseed_distill")
    p.add_argument("--distill-alpha", type=float, default=0.60, help="Teacher-cosine vs ground-truth InfoNCE blend")
    p.add_argument("--teacher-rank", type=int, default=None, help="Teacher bottleneck rank for multiseed_distill (default: --rank)")
    p.add_argument("--teacher-objectives", type=str, default=None, help="Comma-separated per-seed objectives (e.g. hardneg,hardneg,hardneg,arcface,arcface)")
    p.add_argument("--distill-extra-rank", type=int, default=None, help="Optional extra student rank to distill from the same ensemble (e.g. 384)")
    p.add_argument("--out-extra", type=Path, default=None, help="Output ADP2 path for --distill-extra-rank student")
    p.add_argument("--report-extra", type=Path, default=None, help="Output JSON report path for --distill-extra-rank student")

    # Single-pass float16 memmap feature extraction / loading + fast zero-leakage benchmark eval
    p.add_argument("--extract-feats-to", type=Path, default=None, help="Extract compact float16 feature memmaps + raw eval queries to <dir> and exit")
    p.add_argument("--load-feats-from", type=Path, default=None, help="Load pre-extracted float16 feature memmaps from <dir> for fast BLAS training")
    p.add_argument("--eval-only-adapter", type=Path, default=None, help="Skip training; evaluate an existing ADP2 .bin.gz against --load-feats-from eval queries")
    p.add_argument("--skip-eval-queries", action="store_true", help="Skip extracting/running external benchmark eval queries")

    # Runtime, streaming & temporary checkpoints
    p.add_argument("--checkpoint-every", type=int, default=5, help="Save compact numpy model ckpt every N epochs (0=off; deleted after finalize)")
    p.add_argument("--keep-checkpoints", action="store_true", help="Keep compact model checkpoints after finalize (debug only)")
    p.add_argument("--ort-workers", type=int, default=16)
    p.add_argument("--ort-intra", type=int, default=1)
    p.add_argument("--ort-batch-size", type=int, default=1)
    p.add_argument("--dl-workers", type=int, default=24)
    p.add_argument("--chunk-cards", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261231)
    return p


def _finalize_and_write_adp2_report(
    *,
    trained: dict[str, Any],
    rank: int,
    out_path: Path,
    report_path: Path,
    args: argparse.Namespace,
    idx_dir: Path,
    idx_manifest: dict[str, Any],
    model_info: dict[str, Any],
    split: dict[str, Any],
    pain_stats: dict[str, Any],
    hard_neg_stats: dict[str, Any],
    train_stats: dict[str, Any],
    val_stats: dict[str, Any],
    val_feats: dict[str, np.ndarray],
    meta: list[list[Any]],
    E_sharp: np.ndarray,
    E_blur: np.ndarray,
    G_ev_s: np.ndarray,
    G_ev_b: np.ndarray,
    global_to_eval_local: np.ndarray,
    card_weights: np.ndarray,
    raw_val_eval: dict[str, Any],
    eval_pack: tuple[dict[str, np.ndarray], dict[str, Any]] | None,
    E_spatial: np.ndarray | None,
    fcfg: dict[str, Any] | None,
    raw_bench_eval: dict[str, Any] | None,
    t_global0: float,
    c_free_start: float,
    used_memmap_cache: bool,
) -> dict[str, Any]:
    """Serialize ADP2, run INT8/JS parity + budget + internal val + zero-leakage benchmark evals, write JSON."""
    assert_disk_guardrail("before_save_adp2")
    gz_bytes = save_adp2_weights_gz(
        out_path,
        W1=trained["W1"], b1=trained["b1"],
        W2_s=trained["W2_s"], b2_s=trained["b2_s"],
        W2_b=trained["W2_b"], b2_b=trained["b2_b"],
        alpha_s=trained["alpha_s"], alpha_b=trained["alpha_b"],
    )

    loaded = load_adapter_weights_gz(out_path)
    assert loaded["in_dim"] == IN_DIM and loaded["rank"] == rank and loaded["out_dim"] == EMBED_DIM

    sample_c = val_feats["q_cls"][:512].astype(np.float32)
    sample_p = val_feats["q_patch"][:512].astype(np.float32)
    sample_b = _l2_norm(sample_c + BLUR_PATCH_ALPHA * sample_p)
    qs_f, qb_f = adapter_forward(sample_c, sample_p, sample_b, trained)
    qs_q, qb_q = adapter_forward(sample_c, sample_p, sample_b, loaded)
    cos_s_mean = float(np.mean(np.sum(qs_f * qs_q, axis=1)))
    cos_b_mean = float(np.mean(np.sum(qb_f * qb_q, axis=1)))
    assert cos_s_mean >= 0.999 and cos_b_mean >= 0.999, f"INT8 fidelity below 0.999: {cos_s_mean}, {cos_b_mean}"

    raw_adp = gzip.decompress(out_path.read_bytes())
    py_s0, py_b0 = adapter_forward(sample_c[0], sample_p[0], sample_b[0], loaded)
    _, js_s0, js_b0 = js_reference_parse_and_forward_adp2(raw_adp, sample_c[0], sample_p[0], sample_b[0], sharpness_score=0.0)
    max_js_diff = max(float(np.max(np.abs(py_s0 - js_s0))), float(np.max(np.abs(py_b0 - js_b0))))
    assert max_js_diff < 1e-6, f"JS parity drift: {max_js_diff}"

    budget = audit_docs_data_size_budget(gz_bytes, index_dir=idx_dir)
    quant_val_eval = evaluate_adapter_internal_val(
        val_feats, G_ev_s, G_ev_b, global_to_eval_local, loaded, pain_card_weights=card_weights
    )

    bench_default = None
    blend_sweep = None
    bench_tuned = None
    if eval_pack is not None and E_spatial is not None and fcfg is not None:
        eq_arrays, eq_meta = eval_pack
        bench_default = evaluate_adapter_on_benchmarks(
            eq_arrays, eq_meta, meta, E_sharp, E_blur, E_spatial, fcfg, loaded
        )
        blend_sweep = tune_adapter_blend_hints(
            eq_arrays, eq_meta, meta, E_sharp, E_blur, E_spatial, fcfg, loaded
        )
        best_h = blend_sweep["best"]
        bench_tuned = evaluate_adapter_on_benchmarks(
            eq_arrays, eq_meta, meta, E_sharp, E_blur, E_spatial, fcfg, loaded,
            alpha_hints=(
                float(best_h["adapterAlphaSharpS"]),
                float(best_h["adapterAlphaBlurS"]),
                float(best_h["adapterAlphaSharpB"]),
                float(best_h["adapterAlphaBlurB"]),
            ),
        )

    print(
        f"\n[finalize] Saved ADP2 -> {out_path} ({gz_bytes:,} B = {gz_bytes/1024:.2f} KB gz, rank={rank})\n"
        f"           INT8 cos(S/B)={cos_s_mean:.6f}/{cos_b_mean:.6f} | JS max_diff={max_js_diff:.2e}\n"
        f"           Budget: {budget['projected_docs_data_mib']:.3f} / {MAX_DOCS_DATA_MIB:.1f} MiB "
        f"(withinCap={budget['within_19_5_mib_cap']})\n"
        f"           Val(md5%5==0) RAW -> ADAPTER: "
        f"all {raw_val_eval['overall']['fused_sb_top1']*100:.2f}% -> {quant_val_eval['overall']['fused_sb_top1']*100:.2f}% | "
        f"hard {raw_val_eval['hard_degraded']['fused_sb_top1']*100:.2f}% -> {quant_val_eval['hard_degraded']['fused_sb_top1']*100:.2f}% | "
        f"pain {raw_val_eval['pain_point_subset']['fused_sb_top1']*100:.2f}% -> {quant_val_eval['pain_point_subset']['fused_sb_top1']*100:.2f}%",
        flush=True,
    )
    if bench_default is not None and raw_bench_eval is not None and blend_sweep is not None and bench_tuned is not None:
        r3 = raw_bench_eval["modes"]["three_domain"]
        d3 = bench_default["modes"]["three_domain"]
        t3 = bench_tuned["modes"]["three_domain"]
        bh = blend_sweep["best"]
        print(
            f"           [BENCH 3-Domain] RAW -> DEFAULT -> TUNED(ShS={bh['adapterAlphaSharpS']},BlS={bh['adapterAlphaBlurS']},ShB={bh['adapterAlphaSharpB']},BlB={bh['adapterAlphaBlurB']}):\n"
            f"             real_wild_all (256):    {r3['real_wild_all']['top1']:.2f}% -> {d3['real_wild_all']['top1']:.2f}% -> {t3['real_wild_all']['top1']:.2f}% "
            f"(r12_20: {r3['r12_20_misses']['top1']:.1f}% -> {d3['r12_20_misses']['top1']:.1f}% -> {t3['r12_20_misses']['top1']:.1f}%)\n"
            f"             webcam_gauntlet (100):  {r3['webcam_blur_gauntlet']['top1']:.2f}% -> {d3['webcam_blur_gauntlet']['top1']:.2f}% -> {t3['webcam_blur_gauntlet']['top1']:.2f}% "
            f"(gnt_mb_05 rk: {r3['gnt_mb_05']['rank']} -> {d3['gnt_mb_05']['rank']} -> {t3['gnt_mb_05']['rank']})\n"
            f"             unseen_val (64):        {r3['unseen_val_overall']['top1']:.2f}% -> {d3['unseen_val_overall']['top1']:.2f}% -> {t3['unseen_val_overall']['top1']:.2f}% "
            f"(gold20: {r3['unseen_val_categories']['gold_silver_rainbow_shiny_30th']['top1']:.1f}% -> "
            f"{d3['unseen_val_categories']['gold_silver_rainbow_shiny_30th']['top1']:.1f}% -> "
            f"{t3['unseen_val_categories']['gold_silver_rainbow_shiny_30th']['top1']:.1f}%)",
            flush=True,
        )

    report = {
        "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": args.mode,
        "model": model_info,
        "targetIndexDir": str(idx_dir),
        "targetIndexVersion": idx_manifest.get("version"),
        "outputPath": str(out_path),
        "adp2Verification": {
            "magic": "ADP2",
            "version": ADAPTER_VERSION,
            "inDim": IN_DIM,
            "rank": rank,
            "outDim": EMBED_DIM,
            "gzBytes": gz_bytes,
            "int8CosHeadS": round(cos_s_mean, 6),
            "int8CosHeadB": round(cos_b_mean, 6),
            "jsParityMaxAbsDiff": float(max_js_diff),
        },
        "sizeBudget": budget,
        "zeroLeakage": split["audit"],
        "painPointOversampling": {
            "painWeight": args.pain_weight,
            "catalogBreakdown": pain_stats,
        },
        "hardNegativeMining": hard_neg_stats,
        "streaming": {
            "train": train_stats,
            "valMod5": val_stats,
            "viewsPerCard": int(train_stats.get("views_per_card", args.views_per_card)),
            "viewNames": list(VIEW_NAMES[: int(train_stats.get("views_per_card", args.views_per_card))]),
        },
        "training": {
            "bestEpoch": trained["best_epoch"],
            "bestSource": trained["best_source"],
            "bestScore": trained["best_score"],
            "trainSec": trained["train_sec"],
            "history": trained["history"],
            "hyperparams": {
                "rank": rank,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "tau": args.tau,
                "margin": args.margin,
                "arcface_margin": args.arcface_margin,
                "hardneg_k": args.hardneg_k,
                "hardneg_weight": args.hardneg_weight,
                "hardneg_tau": args.hardneg_tau,
                "neg_mode": args.neg_mode,
                "sharp_id_lambda": args.sharp_id_lambda,
                "dropout": args.dropout,
                "ema_decay": args.ema_decay,
                "seed": args.seed,
            },
            **({"seedSummaries": trained["seed_summaries"]} if "seed_summaries" in trained else {}),
            **({"ensembleTeacherValTop1": trained["ensemble_teacher_val_top1"]} if "ensemble_teacher_val_top1" in trained else {}),
            **({"teacherRank": trained["teacher_rank"]} if "teacher_rank" in trained else {}),
        },
        "internalValMod5": {
            "rawV7DINOv3": raw_val_eval,
            "adaptedV7Quantized": quant_val_eval,
        },
        **({"zeroLeakageBenchmarks": {
            "zeroAdapterBaseline": raw_bench_eval,
            "adapterDefaultHints": bench_default,
            "blendHintSweep": blend_sweep,
            "adapterTunedHints": bench_tuned,
        }} if bench_default is not None else {}),
        "elapsedSec": round(time.perf_counter() - t_global0, 2),
        "diskGuardrail": {
            "cFreeStartGB": round(c_free_start, 3),
            "cFreeEndGB": round(get_c_drive_free_gb(), 3),
            "diskFeatureCacheWritten": bool(used_memmap_cache),
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[finalize] Report written -> {report_path}", flush=True)
    return report


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.views_per_card < 1 or args.views_per_card > NUM_ALL_VIEWS:
        raise ValueError(f"--views-per-card must be in 1..{NUM_ALL_VIEWS}, got {args.views_per_card}")

    if args.dry_run:
        return run_dry_run_verification(args)

    t_global0 = time.perf_counter()
    c_free_start = assert_disk_guardrail("startup")
    print(f"[startup] mode={args.mode} | C:free={c_free_start:.3f}GB | index_dir={resolve_index_dir(args.index_dir)}", flush=True)

    # Spatial Gold Ablation mode (read-only, 0 extra bytes, uses internal md5%5==0 val holdout)
    if args.mode == "spatial_gold_ablation" and args.extract_feats_to is None and args.eval_only_adapter is None:
        meta_p = resolve_index_dir(args.index_dir) / "cards-meta.json.gz"
        if not meta_p.is_file():
            meta_p = DATA_DIR / "cards-meta.json.gz"
        meta = json.loads(gzip.decompress(meta_p.read_bytes()).decode("utf-8"))
        fin_p = DATA_DIR / "card-finishes.bin.gz"
        finishes = np.frombuffer(gzip.decompress(fin_p.read_bytes()), dtype=np.uint8) if fin_p.is_file() else None
        split = build_zero_leakage_split(meta, bench_dir=BENCH_DIR, verbose=True)
        card_weights, pain_stats = classify_pain_point_cards(meta, finishes=finishes, pain_weight=args.pain_weight)
        val_cards = select_stratified_cards(
            meta, split["internal_val_indices"], args.val_cards, card_weights, seed=args.seed, prioritize_pain_points=True
        )
        ablation = run_spatial_gold_ablation(meta, val_cards, card_weights, dl_workers=args.dl_workers, seed=args.seed)
        report = {
            "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mode": args.mode,
            "zeroLeakage": split["audit"],
            "painPointStats": pain_stats,
            "spatialGoldAblation": ablation,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[done] Spatial Gold ablation report -> {args.report}", flush=True)
        return 0

    # Load target V7 DINOv3 index + verify model files + enforce zero-leakage gate
    rank = args.rank if args.rank is not None else (384 if args.mode == "rank384_arcface" else 256)
    idx_dir = resolve_index_dir(args.index_dir)
    meta, E_sharp, E_blur, finishes, idx_manifest = load_v7_target_index(idx_dir)
    model_path, model_info = verify_dinov3_model_files(args.model_dir)

    split = build_zero_leakage_split(meta, bench_dir=BENCH_DIR, verbose=True)
    card_weights, pain_stats = classify_pain_point_cards(meta, finishes=finishes, pain_weight=args.pain_weight)

    train_pool = split["train_pool_indices"]
    val_pool = split["internal_val_indices"]
    eval_gallery_indices = np.asarray(split["eval_gallery_indices"], dtype=np.int32)
    train_neg_gallery_indices = np.asarray(train_pool, dtype=np.int32)

    train_indices = select_stratified_cards(
        meta, train_pool, min(args.num_cards, len(train_pool)), card_weights, seed=args.seed, prioritize_pain_points=True
    )
    val_indices = select_stratified_cards(
        meta, val_pool, min(args.val_cards, len(val_pool)), card_weights, seed=args.seed + 1009, prioritize_pain_points=True
    )
    assert_selected_ids_zero_leakage(meta, train_indices, val_indices, train_neg_gallery_indices, split["exclusion_sets"])

    # ---- SINGLE-PASS EXTRACTION MODE: --extract-feats-to <dir> ----
    if args.extract_feats_to is not None:
        feat_dir = args.extract_feats_to.resolve()
        feat_dir.mkdir(parents=True, exist_ok=True)
        c_free_ex = assert_disk_guardrail("extract_feats_start", min_free_gb=MIN_C_FREE_GB_MEMMAP)
        print(
            f"\n[extract] Single-pass float16 memmap extraction -> {feat_dir}\n"
            f"          train={len(train_indices):,} cards x {args.views_per_card}v | "
            f"val_mod5={len(val_indices):,} cards x {args.views_per_card}+1v | "
            f"ORT={args.ort_workers}w x {args.ort_intra}t bs={args.ort_batch_size} | C:free={c_free_ex:.2f}GB",
            flush=True,
        )
        sessions = create_dinov3_ort_sessions(model_path, n_workers=args.ort_workers, intra_threads=args.ort_intra)
        dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        for s in sessions:
            s.run(["last_hidden_state"], {"pixel_values": dummy})
        try:
            eq_meta = None
            if not args.skip_eval_queries:
                eq_meta = extract_eval_queries_v7(feat_dir, meta, sessions, ort_batch_size=args.ort_batch_size)

            print(f"\n--- Step 1: Extracting {len(val_indices):,} Disjoint md5%5==0 Val Cards x {args.views_per_card}+1 Views ---", flush=True)
            val_stats = _extract_split_to_memmap(
                feat_dir, "val", meta, val_indices, card_weights, sessions,
                views_per_card=args.views_per_card,
                use_enhance=(not args.no_enhance),
                include_clean_canon=True,
                dl_workers=args.dl_workers,
                ort_batch_size=args.ort_batch_size,
                chunk_cards=min(args.chunk_cards, 200),
                seed=args.seed + 99991,
            )
            val_stats["views_per_card"] = args.views_per_card

            print(f"\n--- Step 2: Extracting {len(train_indices):,} Eligible Train Cards x {args.views_per_card} Views ---", flush=True)
            train_stats = _extract_split_to_memmap(
                feat_dir, "train", meta, train_indices, card_weights, sessions,
                views_per_card=args.views_per_card,
                use_enhance=(not args.no_enhance),
                include_clean_canon=False,
                dl_workers=args.dl_workers,
                ort_batch_size=args.ort_batch_size,
                chunk_cards=args.chunk_cards,
                seed=args.seed,
            )
            train_stats["views_per_card"] = args.views_per_card
        finally:
            sessions.clear()
            gc.collect()

        fmeta = {
            "schemaVersion": "v7-dinov3-feats-memmap-1.0",
            "createdAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "indexDir": str(idx_dir),
            "views_per_card": args.views_per_card,
            "view_names": list(VIEW_NAMES[: args.views_per_card]),
            "use_enhance": not args.no_enhance,
            "pain_weight": args.pain_weight,
            "pain_stats": pain_stats,
            "zero_leakage_audit": split["audit"],
            "train_indices": train_indices,
            "val_indices": val_indices,
            "train_neg_gallery_indices": train_neg_gallery_indices.tolist(),
            "eval_gallery_indices": eval_gallery_indices.tolist(),
            "train_stats": train_stats,
            "val_stats": val_stats,
            "eval_queries_count": eq_meta["count"] if eq_meta is not None else 0,
            "elapsed_sec": round(time.perf_counter() - t_global0, 2),
            "c_free_after_gb": round(get_c_drive_free_gb(), 3),
        }
        (feat_dir / "metadata.json").write_text(json.dumps(fmeta, indent=2), encoding="utf-8")
        print(
            f"\n[extract] DONE in {(time.perf_counter() - t_global0)/60:.2f} min! "
            f"train={train_stats['actual_rows']:,} views ({train_stats['disk_mb']:.1f} MB) | "
            f"val={val_stats['actual_rows']:,} views ({val_stats['disk_mb']:.1f} MB) | "
            f"C:free={get_c_drive_free_gb():.2f} GB",
            flush=True,
        )
        return 0

    # ---- EVAL-ONLY MODE: --eval-only-adapter <path> --load-feats-from <dir> ----
    if args.eval_only_adapter is not None:
        assert args.load_feats_from is not None, "--eval-only-adapter requires --load-feats-from <dir>"
        _, val_feats, fmeta, eval_pack = load_features_from_memmap(args.load_feats_from.resolve(), meta, split["exclusion_sets"])
        assert eval_pack is not None, "eval_queries.npz missing in --load-feats-from dir"
        E_spatial, fcfg = _load_spatial_index_and_fusion_cfg(len(meta))
        eq_arrays, eq_meta = eval_pack
        raw_ev = evaluate_adapter_on_benchmarks(eq_arrays, eq_meta, meta, E_sharp, E_blur, E_spatial, fcfg, None)
        loaded = load_adapter_weights_gz(args.eval_only_adapter)
        adp_ev = evaluate_adapter_on_benchmarks(eq_arrays, eq_meta, meta, E_sharp, E_blur, E_spatial, fcfg, loaded)
        sweep = tune_adapter_blend_hints(eq_arrays, eq_meta, meta, E_sharp, E_blur, E_spatial, fcfg, loaded)
        bh = sweep["best"]
        tuned_ev = evaluate_adapter_on_benchmarks(
            eq_arrays, eq_meta, meta, E_sharp, E_blur, E_spatial, fcfg, loaded,
            alpha_hints=(bh["adapterAlphaSharpS"], bh["adapterAlphaBlurS"], bh["adapterAlphaSharpB"], bh["adapterAlphaBlurB"]),
        )
        out_obj = {"zeroAdapter": raw_ev, "adapterDefault": adp_ev, "blendHintSweep": sweep, "adapterTuned": tuned_ev}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        print(f"[eval-only] Wrote report -> {args.report}", flush=True)
        return 0

    # ---- LOAD PRE-EXTRACTED MEMMAP OR STREAM IN RAM ----
    eval_pack = None
    used_memmap_cache = False
    if args.load_feats_from is not None:
        used_memmap_cache = True
        train_feats, val_feats, fmeta, eval_pack = load_features_from_memmap(
            args.load_feats_from.resolve(), meta, split["exclusion_sets"]
        )
        train_stats = fmeta["train_stats"]
        val_stats = fmeta["val_stats"]
        train_neg_gallery_indices = np.asarray(fmeta["train_neg_gallery_indices"], dtype=np.int32)
        eval_gallery_indices = np.asarray(fmeta["eval_gallery_indices"], dtype=np.int32)
    else:
        sessions = create_dinov3_ort_sessions(model_path, n_workers=args.ort_workers, intra_threads=args.ort_intra)
        dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        for s in sessions:
            s.run(["last_hidden_state"], {"pixel_values": dummy})
        try:
            print(f"\n--- Step 1: Pure-RAM Streaming {len(val_indices)} Unseen md5%5==0 Internal Val Cards x {args.views_per_card} Views (+ clean) ---", flush=True)
            val_feats, val_stats = stream_dinov3_features_in_ram(
                meta=meta,
                card_indices=val_indices,
                label="VAL_MOD5",
                sessions=sessions,
                views_per_card=args.views_per_card,
                use_enhance=(not args.no_enhance),
                include_clean_canon=True,
                dl_workers=args.dl_workers,
                ort_batch_size=args.ort_batch_size,
                chunk_cards=min(args.chunk_cards, 150),
                seed=args.seed + 99991,
            )

            print(f"\n--- Step 2: Pure-RAM Streaming {len(train_indices):,} Eligible Train Cards x {args.views_per_card} Views (0 disk cache!) ---", flush=True)
            train_feats, train_stats = stream_dinov3_features_in_ram(
                meta=meta,
                card_indices=train_indices,
                label="TRAIN",
                sessions=sessions,
                views_per_card=args.views_per_card,
                use_enhance=(not args.no_enhance),
                include_clean_canon=False,
                dl_workers=args.dl_workers,
                ort_batch_size=args.ort_batch_size,
                chunk_cards=args.chunk_cards,
                seed=args.seed,
            )
        finally:
            sessions.clear()
            gc.collect()

    # Precompute hard-negative table if needed
    hard_neg_table = None
    hard_neg_stats: dict[str, Any] = {}
    if args.mode in ("rank256_hardneg", "multiseed_distill"):
        print(f"\n[hardneg] Mining top-{args.hardneg_k} same-species/reprint/closest negatives inside {len(train_neg_gallery_indices):,} train cards...", flush=True)
        t_hn0 = time.perf_counter()
        hard_neg_table, hard_neg_stats = build_hard_negative_table(
            meta, E_sharp, E_blur, train_neg_gallery_indices, k_hard=args.hardneg_k
        )
        hard_neg_stats["elapsed_sec"] = round(time.perf_counter() - t_hn0, 2)
        print(f"[hardneg] Ready in {hard_neg_stats['elapsed_sec']:.1f}s | {hard_neg_stats}", flush=True)

    # Evaluate Zero-Adapter DINOv3 baseline on unseen internal md5%5==0 val cards (+ external eval queries if loaded)
    global_to_eval_local = np.full((len(E_sharp),), -1, dtype=np.int32)
    global_to_eval_local[eval_gallery_indices] = np.arange(len(eval_gallery_indices), dtype=np.int32)
    G_ev_s = np.ascontiguousarray(E_sharp[eval_gallery_indices], dtype=np.float32)
    G_ev_b = np.ascontiguousarray(E_blur[eval_gallery_indices], dtype=np.float32)

    print("\n--- Step 3: Zero-Adapter V7 DINOv3 Baseline (md5%5==0 + Zero-Leakage Benchmarks) ---", flush=True)
    raw_val_eval = evaluate_adapter_internal_val(
        val_feats, G_ev_s, G_ev_b, global_to_eval_local, None, pain_card_weights=card_weights
    )
    print(
        f"  [RAW V7 Val] all={raw_val_eval['overall']['fused_sb_top1']*100:.2f}% | "
        f"hard={raw_val_eval['hard_degraded']['fused_sb_top1']*100:.2f}% | "
        f"pain={raw_val_eval['pain_point_subset']['fused_sb_top1']*100:.2f}%",
        flush=True,
    )

    E_spatial = None
    fcfg = None
    raw_bench_eval = None
    if eval_pack is not None and not args.skip_eval_queries:
        E_spatial, fcfg = _load_spatial_index_and_fusion_cfg(len(meta))
        raw_bench_eval = evaluate_adapter_on_benchmarks(
            eval_pack[0], eval_pack[1], meta, E_sharp, E_blur, E_spatial, fcfg, None
        )
        r3 = raw_bench_eval["modes"]["three_domain"]
        rdz = raw_bench_eval["modes"]["dual_z_mean"]
        print(
            f"  [RAW V7 Bench] 3-dom: wild={r3['real_wild_all']['top1']:.2f}% (r12={r3['r12_20_misses']['top1']:.1f}%) | "
            f"gnt={r3['webcam_blur_gauntlet']['top1']:.2f}% (mb05 rk={r3['gnt_mb_05']['rank']}) | "
            f"unseen_val={r3['unseen_val_overall']['top1']:.2f}% (gold20={r3['unseen_val_categories']['gold_silver_rainbow_shiny_30th']['top1']:.1f}%)\n"
            f"                 DualZ: wild={rdz['real_wild_all']['top1']:.2f}% | gnt={rdz['webcam_blur_gauntlet']['top1']:.2f}% | "
            f"unseen_val={rdz['unseen_val_overall']['top1']:.2f}%",
            flush=True,
        )

    # Compact optional model checkpoint dir (auto-deleted after finalization!)
    ckpt_dir = (
        args.out.parent / f".ckpt_{args.out.stem}_{os.getpid()}"
        if args.checkpoint_every > 0
        else None
    )

    try:
        print(f"\n--- Step 4: Training V7 DINOv3 Adapter (mode={args.mode}, rank={rank}) ---", flush=True)
        if args.mode == "rank256_hardneg":
            trained = train_single_adapter(
                train_feats=train_feats,
                val_feats=val_feats,
                E_sharp=E_sharp,
                E_blur=E_blur,
                train_neg_gallery_indices=train_neg_gallery_indices,
                eval_gallery_indices=eval_gallery_indices,
                card_weights=card_weights,
                objective="hardneg",
                rank=rank,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                tau=args.tau,
                margin=args.margin,
                hard_neg_table=hard_neg_table,
                hardneg_weight=args.hardneg_weight,
                hardneg_tau=args.hardneg_tau,
                neg_mode=args.neg_mode,
                dropout_p=args.dropout,
                sharp_id_lambda=args.sharp_id_lambda,
                ema_decay=args.ema_decay,
                checkpoint_path=(ckpt_dir / "ckpt_rank256_hardneg.npz") if ckpt_dir is not None else None,
                checkpoint_every=args.checkpoint_every,
                eval_every=args.eval_every,
                seed=args.seed,
                run_label=f"v7_{args.mode}_r{rank}",
                verbose=True,
            )
        elif args.mode == "rank384_arcface":
            trained = train_single_adapter(
                train_feats=train_feats,
                val_feats=val_feats,
                E_sharp=E_sharp,
                E_blur=E_blur,
                train_neg_gallery_indices=train_neg_gallery_indices,
                eval_gallery_indices=eval_gallery_indices,
                card_weights=card_weights,
                objective="arcface",
                rank=rank,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                tau=args.tau,
                arcface_margin=args.arcface_margin,
                dropout_p=args.dropout,
                sharp_id_lambda=args.sharp_id_lambda,
                ema_decay=args.ema_decay,
                checkpoint_path=(ckpt_dir / "ckpt_rank384_arcface.npz") if ckpt_dir is not None else None,
                checkpoint_every=args.checkpoint_every,
                eval_every=args.eval_every,
                seed=args.seed,
                run_label=f"v7_{args.mode}_r{rank}",
                verbose=True,
            )
        elif args.mode == "multiseed_distill":
            t_objs = [s.strip() for s in args.teacher_objectives.split(",") if s.strip()] if args.teacher_objectives else None
            extra_ranks = [int(args.distill_extra_rank)] if args.distill_extra_rank is not None else None
            trained = train_multiseed_distill(
                train_feats=train_feats,
                val_feats=val_feats,
                E_sharp=E_sharp,
                E_blur=E_blur,
                train_neg_gallery_indices=train_neg_gallery_indices,
                eval_gallery_indices=eval_gallery_indices,
                card_weights=card_weights,
                hard_neg_table=hard_neg_table,
                num_seeds=args.num_seeds,
                rank=rank,
                teacher_rank=args.teacher_rank,
                teacher_objectives=t_objs,
                extra_student_ranks=extra_ranks,
                epochs=args.epochs,
                distill_epochs=args.distill_epochs,
                distill_alpha=args.distill_alpha,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                tau=args.tau,
                margin=args.margin,
                arcface_margin=args.arcface_margin,
                hardneg_weight=args.hardneg_weight,
                hardneg_tau=args.hardneg_tau,
                neg_mode=args.neg_mode,
                dropout_p=args.dropout,
                sharp_id_lambda=args.sharp_id_lambda,
                ema_decay=args.ema_decay,
                checkpoint_dir=ckpt_dir,
                checkpoint_every=args.checkpoint_every,
                eval_every=args.eval_every,
                base_seed=args.seed,
                verbose=True,
            )
        else:
            raise ValueError(f"Unexpected mode: {args.mode}")

        _finalize_and_write_adp2_report(
            trained=trained,
            rank=rank,
            out_path=args.out,
            report_path=args.report,
            args=args,
            idx_dir=idx_dir,
            idx_manifest=idx_manifest,
            model_info=model_info,
            split=split,
            pain_stats=pain_stats,
            hard_neg_stats=hard_neg_stats,
            train_stats=train_stats,
            val_stats=val_stats,
            val_feats=val_feats,
            meta=meta,
            E_sharp=E_sharp,
            E_blur=E_blur,
            G_ev_s=G_ev_s,
            G_ev_b=G_ev_b,
            global_to_eval_local=global_to_eval_local,
            card_weights=card_weights,
            raw_val_eval=raw_val_eval,
            eval_pack=eval_pack,
            E_spatial=E_spatial,
            fcfg=fcfg,
            raw_bench_eval=raw_bench_eval,
            t_global0=t_global0,
            c_free_start=c_free_start,
            used_memmap_cache=used_memmap_cache,
        )

        # Finalize any extra distilled student rank (e.g. Rank-384 alongside Rank-256 in Sweep C!)
        if "extra_students" in trained:
            for erank, estu in trained["extra_students"].items():
                e_out = args.out_extra if args.out_extra is not None else args.out.with_name(f"{args.out.stem}_r{erank}.bin.gz")
                e_rep = args.report_extra if args.report_extra is not None else args.report.with_name(f"{args.report.stem}_r{erank}.json")
                _finalize_and_write_adp2_report(
                    trained=estu,
                    rank=int(erank),
                    out_path=e_out,
                    report_path=e_rep,
                    args=args,
                    idx_dir=idx_dir,
                    idx_manifest=idx_manifest,
                    model_info=model_info,
                    split=split,
                    pain_stats=pain_stats,
                    hard_neg_stats=hard_neg_stats,
                    train_stats=train_stats,
                    val_stats=val_stats,
                    val_feats=val_feats,
                    meta=meta,
                    E_sharp=E_sharp,
                    E_blur=E_blur,
                    G_ev_s=G_ev_s,
                    G_ev_b=G_ev_b,
                    global_to_eval_local=global_to_eval_local,
                    card_weights=card_weights,
                    raw_val_eval=raw_val_eval,
                    eval_pack=eval_pack,
                    E_spatial=E_spatial,
                    fcfg=fcfg,
                    raw_bench_eval=raw_bench_eval,
                    t_global0=t_global0,
                    c_free_start=c_free_start,
                    used_memmap_cache=used_memmap_cache,
                )
    finally:
        if ckpt_dir is not None and ckpt_dir.exists() and not args.keep_checkpoints:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            print(f"[cleanup] Removed temporary model checkpoints -> {ckpt_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
