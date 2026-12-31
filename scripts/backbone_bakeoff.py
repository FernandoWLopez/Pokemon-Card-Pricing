#!/usr/bin/env python3
"""V6 Stronger Vision Backbone Bake-Off (RAM-only, Zero-Leakage, Disk-Safe).

Compares the production baseline (`onnx-community/dinov2-small`) against
stronger browser-WASM-feasible open-source ONNX vision backbones on a strict,
zero-leakage ~1,250-card physical gallery and 160 raw unfiltered real queries:
  - 120 `real_wild` single-card crops (including ALL 20 Round 12 misses)
  - 40 `webcam_blur_gauntlet` crops (including `gnt_mb_05`)

Disk & RAM guardrails:
  - Gallery studio images are streamed directly into RAM as compressed WebP bytes
    (zero disk image cache).
  - Existing `ml/.cache/dinov2-small` is used in-place and left untouched.
  - Candidate ONNX models are downloaded ONE AT A TIME into an isolated temp
    directory (both `local_dir` and `cache_dir`), benchmarked in RAM, and
    deleted immediately after measurement before the next download starts.

Outputs:
  `benchmarks/reports/v6_backbone_bakeoff.json`
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import gzip
import io
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import requests
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter, ImageOps
from requests.adapters import HTTPAdapter

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.build_index import (  # noqa: E402
    BLUR_GAUSSIAN_RADIUS,
    BLUR_PATCH_ALPHA,
    CANONICAL_H,
    CANONICAL_W,
    MODEL_DIR as BASELINE_MODEL_DIR,
    ONNX_VARIANT as BASELINE_ONNX_VARIANT,
    QUANT_SCALE,
    make_blur_view,
)
from ml.quad_detector import detect_cards  # noqa: E402
from ml.recognizer import is_pocket_card  # noqa: E402

DATA_DIR = ROOT_DIR / "docs" / "data"
GT_V2_PATH = ROOT_DIR / "benchmarks" / "ground_truth_v2.json"
HELD_OUT_PATH = ROOT_DIR / "benchmarks" / "held_out_ids.json"
R12_REPORT_PATH = ROOT_DIR / "benchmarks" / "reports" / "v2_round_12.json"
REPORT_PATH = ROOT_DIR / "benchmarks" / "reports" / "v6_backbone_bakeoff.json"

PROJECTED_PHYSICAL_CARDS = 20_500
DOCS_DATA_BUDGET_MIB = 19.5
GALLERY_TARGET_SIZE = 1_260  # Leaves >1,200 even after any transient 404s, and >830 non-held-out cards for full-rank 768-D PCA

_BASE_NAME_CLEAN_RE = re.compile(
    r"(?:[\s\-]+(?:ex|gx|vmax|vstar|v-union|v|break|prime|legend|lv\.?\s*x|star|\u03b4|delta|prism\s*star|tag\s*team))+\s*$",
    re.IGNORECASE,
)

WOTC_AND_REPRINT_SETS = {
    "base1", "base2", "base3", "base4", "base5", "basep",
    "gym1", "gym2", "neo1", "neo2", "neo3", "neo4",
    "lc", "ecard1", "ecard2", "ecard3", "xy12", "cel25", "cel25c",
}


@dataclass
class BackboneSpec:
    key: str
    repo_id: str
    onnx_filename: str
    download_files: list[str]
    family: str  # "dinov2" | "dinov3" | "siglip2" | "clip"
    resample: str  # "bicubic" | "bilinear"
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    patch_start: int | None  # token index where spatial patches begin; None for SigLIP (all tokens are patches)
    is_baseline_local: bool = False
    max_download_mb: float = 180.0
    notes: str = ""


CANDIDATES: list[BackboneSpec] = [
    BackboneSpec(
        key="dinov2-small",
        repo_id="onnx-community/dinov2-small",
        onnx_filename=BASELINE_ONNX_VARIANT,
        download_files=[BASELINE_ONNX_VARIANT, "config.json", "preprocessor_config.json"],
        family="dinov2",
        resample="bicubic",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        patch_start=1,
        is_baseline_local=True,
        notes="Current production V2-V5 baseline (cached locally in ml/.cache/dinov2-small).",
    ),
    BackboneSpec(
        key="dinov3-vits16",
        repo_id="onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX",
        onnx_filename="onnx/model_quantized.onnx",
        download_files=[
            "onnx/model_quantized.onnx",
            "onnx/model_quantized.onnx_data",
            "config.json",
            "preprocessor_config.json",
        ],
        family="dinov3",
        resample="bilinear",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        patch_start=5,  # 1 CLS + 4 register tokens + 196 patch tokens
        notes="DINOv3 ViT-S/16 q8 (384-D, 21.9 MB) — drop-in 384-D budget parity with dinov2-small.",
    ),
    BackboneSpec(
        key="dinov3-vits16-q4",
        repo_id="onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX",
        onnx_filename="onnx/model_q4.onnx",
        download_files=[
            "onnx/model_q4.onnx",
            "onnx/model_q4.onnx_data",
            "config.json",
            "preprocessor_config.json",
        ],
        family="dinov3",
        resample="bilinear",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        patch_start=5,
        notes="DINOv3 ViT-S/16 q4 weight-only (384-D, 14.8 MB, FP32 activations) — ultra-light mobile WASM.",
    ),
    BackboneSpec(
        key="dinov3-vits16plus-q8",
        repo_id="onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX",
        onnx_filename="onnx/model_quantized.onnx",
        download_files=[
            "onnx/model_quantized.onnx",
            "onnx/model_quantized.onnx_data",
            "config.json",
            "preprocessor_config.json",
        ],
        family="dinov3",
        resample="bilinear",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        patch_start=5,
        notes="DINOv3 ViT-S+/16 q8 SwiGLU (384-D, 29.1 MB) — stronger 29M-param 384-D DINOv3.",
    ),
    BackboneSpec(
        key="dinov3-vits16plus-q4",
        repo_id="onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX",
        onnx_filename="onnx/model_q4.onnx",
        download_files=[
            "onnx/model_q4.onnx",
            "onnx/model_q4.onnx_data",
            "config.json",
            "preprocessor_config.json",
        ],
        family="dinov3",
        resample="bilinear",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        patch_start=5,
        notes="DINOv3 ViT-S+/16 q4 weight-only SwiGLU (384-D, 19.3 MB, FP32 activations) — 384-D drop-in.",
    ),
    BackboneSpec(
        key="dinov2-base",
        repo_id="onnx-community/dinov2-base",
        onnx_filename="onnx/model_quantized.onnx",
        download_files=["onnx/model_quantized.onnx", "config.json", "preprocessor_config.json"],
        family="dinov2",
        resample="bicubic",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        patch_start=1,
        notes="DINOv2 ViT-B/14 q8 (768-D, 91.0 MB) — dynamic uint8 activation quant.",
    ),
    BackboneSpec(
        key="dinov2-base-q4",
        repo_id="onnx-community/dinov2-base",
        onnx_filename="onnx/model_q4.onnx",
        download_files=["onnx/model_q4.onnx", "config.json", "preprocessor_config.json"],
        family="dinov2",
        resample="bicubic",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        patch_start=1,
        notes="DINOv2 ViT-B/14 q4 weight-only (768-D, 60.0 MB, FP32 activations) — avoids dynamic uint8 collapse.",
    ),
    BackboneSpec(
        key="dinov3-vitb16",
        repo_id="onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX",
        onnx_filename="onnx/model_quantized.onnx",
        download_files=[
            "onnx/model_quantized.onnx",
            "onnx/model_quantized.onnx_data",
            "config.json",
            "preprocessor_config.json",
        ],
        family="dinov3",
        resample="bilinear",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        patch_start=5,  # 1 CLS + 4 register tokens + 196 patch tokens
        notes="DINOv3 ViT-B/16 q8 (768-D, 86.2 MB) — dynamic uint8 activation quant.",
    ),
    BackboneSpec(
        key="dinov3-vitb16-q4",
        repo_id="onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX",
        onnx_filename="onnx/model_q4.onnx",
        download_files=[
            "onnx/model_q4.onnx",
            "onnx/model_q4.onnx_data",
            "config.json",
            "preprocessor_config.json",
        ],
        family="dinov3",
        resample="bilinear",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        patch_start=5,
        notes="DINOv3 ViT-B/16 q4 weight-only (768-D, 56.1 MB, FP32 activations) — avoids dynamic uint8 collapse.",
    ),
    BackboneSpec(
        key="siglip2-base-patch16-224",
        repo_id="onnx-community/siglip2-base-patch16-224-ONNX",
        onnx_filename="onnx/vision_model_quantized.onnx",
        download_files=["onnx/vision_model_quantized.onnx", "config.json", "preprocessor_config.json"],
        family="siglip2",
        resample="bilinear",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        patch_start=0,  # SigLIP2 has no CLS token: pooler_output is MAP-pooled, last_hidden_state is 196 patches
        notes="SigLIP2 Base Patch16-224 Vision Encoder q8 (768-D, 94.6 MB) — contrastive VLM pretraining.",
    ),
    BackboneSpec(
        key="siglip2-base-patch16-224-q4",
        repo_id="onnx-community/siglip2-base-patch16-224-ONNX",
        onnx_filename="onnx/vision_model_q4.onnx",
        download_files=["onnx/vision_model_q4.onnx", "config.json", "preprocessor_config.json"],
        family="siglip2",
        resample="bilinear",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        patch_start=0,
        notes="SigLIP2 Base Patch16-224 Vision Encoder q4 weight-only (768-D, 63.3 MB, FP32 activations).",
    ),
]


def free_disk_gb(drive: str = "C:\\") -> float:
    return round(shutil.disk_usage(drive).free / 1e9, 3)


def make_http_session(pool_size: int = 20) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "PokemonCardScannerV6Bakeoff/1.0 (+research)"})
    return s


def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    norms = np.linalg.norm(x32, axis=1, keepdims=True)
    return (x32 / np.maximum(norms, 1e-12)).astype(np.float32)


def quantize_dequantize_int8(x_unit: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    q = np.clip(np.rint(x_unit * QUANT_SCALE), -127, 127).astype(np.int8)
    dq = l2_norm_rows(q.astype(np.float32))
    cos = np.sum(x_unit * dq, axis=1)
    return q, dq, float(np.mean(cos)), float(np.min(cos))


def normalize_card_name(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def base_species_name(name: str) -> str:
    s = _BASE_NAME_CLEAN_RE.sub("", (name or "").strip())
    return normalize_card_name(s)


def load_catalog_meta() -> list[list]:
    with gzip.open(DATA_DIR / "cards-meta.json.gz", "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def compute_current_docs_data_overhead() -> dict[str, Any]:
    """Measure exact non-embedding docs/data overhead and project to 20,500 physical cards."""
    sizes: dict[str, int] = {}
    for p in sorted(DATA_DIR.iterdir()):
        if p.is_file():
            sizes[p.name] = p.stat().st_size

    cur_total = sum(sizes.values())
    emb_sharp = sizes.get("embeddings-int8.bin.gz", 0)
    emb_blur = sizes.get("embeddings-blur-int8.bin.gz", 0)
    non_emb_cur = cur_total - emb_sharp - emb_blur

    # Scale per-card non-embedding tables (spatial, phash, meta, finishes) by 20500 / 22127;
    # keep fixed assets (number-reader, adapter, fallback prices, manifest, benchmark-summary) constant.
    manifest = json.loads((DATA_DIR / "index-manifest.json").read_text(encoding="utf-8"))
    cur_count = int(manifest.get("count", 22127))
    scale = PROJECTED_PHYSICAL_CARDS / float(cur_count)
    per_card_non_emb = (
        sizes.get("spatial-layout-int8.bin.gz", 0)
        + sizes.get("phash-index.bin.gz", 0)
        + sizes.get("cards-meta.json.gz", 0)
        + sizes.get("card-finishes.bin.gz", 0)
    )
    fixed_non_emb = non_emb_cur - per_card_non_emb
    proj_non_emb = int(round(per_card_non_emb * scale)) + fixed_non_emb
    return {
        "current_catalog_count": cur_count,
        "projected_physical_count": PROJECTED_PHYSICAL_CARDS,
        "budget_mib": DOCS_DATA_BUDGET_MIB,
        "current_total_mib": round(cur_total / 1048576.0, 3),
        "current_non_embedding_mib": round(non_emb_cur / 1048576.0, 3),
        "projected_non_embedding_20500_mib": round(proj_non_emb / 1048576.0, 3),
        "remaining_budget_for_embeddings_mib": round(DOCS_DATA_BUDGET_MIB - proj_non_emb / 1048576.0, 3),
        "file_sizes_bytes": sizes,
    }


def select_queries(
    gt2: list[dict[str, Any]],
    r12: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    """Deterministically select 120 real_wild (incl. all 20 R12 misses) + 40 gauntlet (incl. gnt_mb_05)."""
    r12_rw_miss_ids = {
        f["image_id"]
        for f in r12.get("failures", [])
        if f.get("bucket") == "real_wild" and f.get("sub_bucket") == "single"
    }
    assert len(r12_rw_miss_ids) == 20, f"Expected 20 R12 real_wild single misses, got {len(r12_rw_miss_ids)}"

    rw_active = [
        e for e in gt2
        if e.get("bucket") == "real_wild" and e.get("sub_bucket") == "single" and not e.get("excluded")
    ]
    gnt_active = [
        e for e in gt2
        if e.get("bucket") == "webcam_blur_gauntlet" and not e.get("excluded")
    ]

    # 1. real_wild (N=120): all 20 R12 misses + all remaining very-hard tagged + stratified fill
    rw_selected: list[dict[str, Any]] = []
    rw_seen: set[str] = set()

    for e in sorted(rw_active, key=lambda x: x["id"]):
        if e["id"] in r12_rw_miss_ids:
            rw_selected.append(e)
            rw_seen.add(e["id"])

    very_hard_tags = {"blurry", "low_res", "hand_held", "promo_or_reprint"}
    remaining_vh = [
        e for e in sorted(rw_active, key=lambda x: x["id"])
        if e["id"] not in rw_seen and (set(e.get("tags") or []) & very_hard_tags)
    ]
    for e in remaining_vh:
        rw_selected.append(e)
        rw_seen.add(e["id"])

    # Stratified sample across sources from the remaining pool to hit exact N=120
    need_rw = 120 - len(rw_selected)
    pool = [e for e in sorted(rw_active, key=lambda x: x["id"]) if e["id"] not in rw_seen]
    rng = random.Random(20260601)
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in pool:
        by_src[str(e.get("source", "unknown"))].append(e)
    for src_list in by_src.values():
        rng.shuffle(src_list)
    # Round-robin across sources (sorted by descending count for proportional coverage)
    src_order = sorted(by_src.keys(), key=lambda s: (-len(by_src[s]), s))
    picked_fill: list[dict[str, Any]] = []
    while len(picked_fill) < need_rw:
        progressed = False
        for s in src_order:
            if by_src[s] and len(picked_fill) < need_rw:
                picked_fill.append(by_src[s].pop())
                progressed = True
        if not progressed:
            break
    rw_selected.extend(picked_fill)
    assert len(rw_selected) == 120, f"Expected 120 real_wild queries, got {len(rw_selected)}"

    # 2. gauntlet (N=40): exact 40% stratified across all 6 sub-buckets, MUST include gnt_mb_05
    gnt_quotas = {
        "webcam_320p": 10,
        "defocus_r4": 8,
        "defocus_r6": 6,
        "motion_blur": 6,
        "look_alike_blur": 6,
        "bad_framing_glare": 4,
    }
    gnt_selected: list[dict[str, Any]] = []
    rng_g = random.Random(20260602)
    by_sb: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in sorted(gnt_active, key=lambda x: x["id"]):
        by_sb[str(e.get("sub_bucket", ""))].append(e)

    for sb, quota in gnt_quotas.items():
        items = list(by_sb[sb])
        must = [e for e in items if e["id"] == "gnt_mb_05"]
        rest = [e for e in items if e["id"] != "gnt_mb_05"]
        # Preserve ring_aligned ratio deterministically
        ring_yes = [e for e in rest if e.get("ring_aligned")]
        ring_no = [e for e in rest if not e.get("ring_aligned")]
        rng_g.shuffle(ring_yes)
        rng_g.shuffle(ring_no)
        rem = quota - len(must)
        target_ring = int(round(rem * (len(ring_yes) / max(len(rest), 1))))
        chosen = must + ring_yes[:target_ring] + ring_no[: max(0, rem - target_ring)]
        if len(chosen) < quota:
            leftover = ring_yes[target_ring:] + ring_no[max(0, rem - target_ring) :]
            chosen.extend(leftover[: quota - len(chosen)])
        gnt_selected.extend(chosen[:quota])

    assert len(gnt_selected) == 40, f"Expected 40 gauntlet queries, got {len(gnt_selected)}"
    assert any(e["id"] == "gnt_mb_05" for e in gnt_selected), "gnt_mb_05 missing from gauntlet selection!"
    return rw_selected, gnt_selected, r12_rw_miss_ids


def build_gallery_rows(
    meta: list[list],
    held_out_ids: list[str],
    queries: list[dict[str, Any]],
    r12: dict[str, Any],
    target_size: int = GALLERY_TARGET_SIZE,
) -> tuple[list[list], dict[str, int]]:
    """Build ~1,260 hard physical card gallery with zero leakage to held_out PCA split."""
    phys_rows = [r for r in meta if not is_pocket_card(r[3], r[6])]
    id_to_row = {r[0]: r for r in phys_rows}

    selected_ids: list[str] = []
    seen: set[str] = set()
    tier_counts: dict[str, int] = Counter()

    def add_id(cid: str, tier: str) -> bool:
        if cid in id_to_row and cid not in seen:
            seen.add(cid)
            selected_ids.append(cid)
            tier_counts[tier] += 1
            return True
        return False

    # Tier 1: ALL held_out_ids present in physical catalog (389 of 394; covers all query GT IDs)
    for cid in held_out_ids:
        add_id(cid, "held_out_ids")

    # Tier 2: Ensure 100% of query GT IDs are included
    for q in queries:
        for cid in q.get("card_ids", []):
            add_id(cid, "query_gt_extra")

    # Tier 3: ALL Round 12 predicted_top3 confusers for single/gauntlet misses
    for f in r12.get("failures", []):
        if f.get("bucket") in ("real_wild", "webcam_blur_gauntlet"):
            for pred in f.get("predicted_top3") or []:
                pid = pred.get("id")
                if pid:
                    add_id(str(pid), "r12_confusers")

    # Index physical catalog by exact name and base species name for hard reprint/look-alike mining
    by_exact_name: dict[str, list[list]] = defaultdict(list)
    by_base_name: dict[str, list[list]] = defaultdict(list)
    for r in phys_rows:
        by_exact_name[normalize_card_name(r[1])].append(r)
        by_base_name[base_species_name(r[1])].append(r)

    rng = random.Random(20260603)

    # Tier 4: Same-name reprints & WOTC Holo-vs-Non-Holo siblings of every query card!
    query_cids = [q["card_ids"][0] for q in queries if q.get("card_ids")]
    query_exact_names = sorted({normalize_card_name(id_to_row[cid][1]) for cid in query_cids if cid in id_to_row})
    for nm in query_exact_names:
        siblings = [r for r in by_exact_name[nm] if r[0] not in seen]
        # Prioritize WOTC/reprint sets first, then deterministic shuffle
        wotc_sibs = [r for r in siblings if r[3] in WOTC_AND_REPRINT_SETS]
        other_sibs = [r for r in siblings if r[3] not in WOTC_AND_REPRINT_SETS]
        rng.shuffle(wotc_sibs)
        rng.shuffle(other_sibs)
        for r in (wotc_sibs + other_sibs)[:4]:
            add_id(r[0], "query_same_name_reprints")

    # Tier 5: Hard EX / Mega Charizard X-Y / Gold / Shining / WOTC Holo-vs-Non-Holo distractors
    hard_pools: dict[str, tuple[list[list], int]] = {
        "mega_charizard_xy_and_charizards": (
            [r for r in phys_rows if r[0] not in seen and "charizard" in r[1].lower()],
            55,
        ),
        "mega_and_ex_cards": (
            [
                r for r in phys_rows
                if r[0] not in seen
                and (r[1].startswith("M ") or "mega " in r[1].lower() or r[1].endswith("-EX") or r[1].endswith(" EX") or r[1].endswith(" ex"))
            ],
            140,
        ),
        "shining_and_gold_star_and_secret": (
            [
                r for r in phys_rows
                if r[0] not in seen
                and (
                    "shining " in r[1].lower()
                    or "gold" in r[1].lower()
                    or "★" in r[1]
                    or "star" in r[1].lower()
                    or (r[5] is not None and r[2].isdigit() and int(r[2]) > int(r[5]))
                )
            ],
            100,
        ),
        "wotc_holo_nonholo_era": (
            [r for r in phys_rows if r[0] not in seen and r[3] in WOTC_AND_REPRINT_SETS],
            150,
        ),
        "iconic_lookalike_species": (
            [
                r for r in phys_rows
                if r[0] not in seen
                and any(
                    kw in r[1].lower()
                    for kw in (
                        "pikachu", "mewtwo", "rayquaza", "umbreon", "gengar",
                        "gyarados", "lugia", "zekrom", "reshiram", "eevee", "energy",
                    )
                )
            ],
            110,
        ),
    }
    for tier, (pool_rows, quota) in hard_pools.items():
        pool_copy = [r for r in pool_rows if r[0] not in seen]
        rng.shuffle(pool_copy)
        added = 0
        for r in pool_copy:
            if len(selected_ids) >= target_size or added >= quota:
                break
            if add_id(r[0], tier):
                added += 1

    # Tier 6: Same-set frame neighbors + diverse physical cards to reach target_size
    query_sets = {id_to_row[cid][3] for cid in query_cids if cid in id_to_row}
    same_set_pool = [r for r in phys_rows if r[0] not in seen and r[3] in query_sets]
    other_pool = [r for r in phys_rows if r[0] not in seen and r[3] not in query_sets]
    rng.shuffle(same_set_pool)
    rng.shuffle(other_pool)

    for r in same_set_pool[:120]:
        if len(selected_ids) >= target_size:
            break
        add_id(r[0], "same_set_neighbors")
    for r in other_pool:
        if len(selected_ids) >= target_size:
            break
        add_id(r[0], "diverse_physical_fill")

    return [id_to_row[cid] for cid in selected_ids], dict(tier_counts)


def crop_queries_in_ram(queries: list[dict[str, Any]], max_workers: int = 8) -> list[Image.Image]:
    """Run canonical quad detection once on all 160 queries so every backbone sees identical crops."""
    def _crop_one(entry: dict[str, Any]) -> Image.Image:
        img_path = ROOT_DIR / str(entry["path"])
        with Image.open(img_path) as raw:
            pil_img = ImageOps.exif_transpose(raw).convert("RGB")
        ring_aligned = bool(entry.get("ring_aligned", False))
        dets = detect_cards(pil_img, max_cards=1, assume_single_card=True, ring_aligned=ring_aligned)
        if dets and isinstance(dets[0].get("crop"), Image.Image):
            return dets[0]["crop"].convert("RGB")
        return pil_img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        crops = list(ex.map(_crop_one, queries))
    print(f"Cropped {len(crops)} queries in RAM in {time.perf_counter() - t0:.1f}s.", flush=True)
    return crops


def fetch_gallery_bytes_in_ram(
    rows: list[list],
    must_have_ids: set[str],
    max_workers: int = 16,
) -> tuple[list[list], list[bytes], int]:
    """Stream studio card WebP bytes directly into RAM (zero disk cache!)."""
    sess = make_http_session(pool_size=max_workers + 6)

    def _fetch_one(row: list, retries: int = 4) -> tuple[list, bytes | None]:
        base = str(row[6]).rstrip("/")
        for url in (f"{base}/low.webp", f"{base}/high.webp"):
            for attempt in range(retries):
                try:
                    resp = sess.get(url, timeout=18)
                    if resp.status_code == 200 and len(resp.content) > 512:
                        # Quick header validation to ensure valid image bytes
                        with Image.open(io.BytesIO(resp.content)) as im:
                            im.verify()
                        return row, resp.content
                    if resp.status_code == 404:
                        break
                    if resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(0.4 * (2 ** attempt))
                        continue
                    break
                except Exception:
                    time.sleep(0.35 * (2 ** attempt))
        return row, None

    t0 = time.perf_counter()
    ok_rows: list[list] = []
    ok_bytes: list[bytes] = []
    failed_rows: list[list] = []

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for i, (row, raw) in enumerate(ex.map(_fetch_one, rows), 1):
            if raw is not None:
                ok_rows.append(row)
                ok_bytes.append(raw)
            else:
                failed_rows.append(row)
            if i % 300 == 0 or i == len(rows):
                ram_mb = sum(len(b) for b in ok_bytes) / 1e6
                print(
                    f"  Fetched {i}/{len(rows)} gallery images in RAM "
                    f"(ok={len(ok_rows)}, fail={len(failed_rows)}, bytes={ram_mb:.1f} MB, {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    # Extra patient retry for any query GT card that transiently failed
    still_failed = 0
    for row in failed_rows:
        if row[0] in must_have_ids:
            _, raw = _fetch_one(row, retries=6)
            if raw is not None:
                ok_rows.append(row)
                ok_bytes.append(raw)
            else:
                still_failed += 1
        else:
            still_failed += 1

    sess.close()
    missing_must = [cid for cid in must_have_ids if cid not in {r[0] for r in ok_rows}]
    if missing_must:
        raise RuntimeError(f"Failed to fetch required query GT gallery images: {missing_must}")
    return ok_rows, ok_bytes, still_failed


def preprocess_pil_batch(
    imgs: list[Image.Image],
    spec: BackboneSpec,
    size: int = 224,
) -> np.ndarray:
    """Convert PIL images -> contiguous (B, 3, size, size) float32 NCHW tensor for spec."""
    resample = Image.Resampling.BICUBIC if spec.resample == "bicubic" else Image.Resampling.BILINEAR
    mean = np.array(spec.mean, dtype=np.float32).reshape(1, 1, 1, 3)
    std = np.array(spec.std, dtype=np.float32).reshape(1, 1, 1, 3)
    arr = np.empty((len(imgs), size, size, 3), dtype=np.uint8)
    for i, im in enumerate(imgs):
        arr[i] = np.asarray(im.convert("RGB").resize((size, size), resample), dtype=np.uint8)
    f = arr.astype(np.float32) * (1.0 / 255.0)
    f = (f - mean) / std
    return np.ascontiguousarray(np.transpose(f, (0, 3, 1, 2)))


def decode_gallery_slice(raw_slice: list[bytes], make_blur: bool) -> list[Image.Image]:
    """Decode compressed WebP bytes on-the-fly in RAM (zero disk I/O) into sharp or blur PIL images."""
    out: list[Image.Image] = []
    for raw in raw_slice:
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
        if make_blur:
            if rgb.size != (CANONICAL_W, CANONICAL_H):
                rgb = rgb.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
            out.append(make_blur_view(rgb))
        else:
            out.append(rgb)
    return out


class CandidateRunner:
    """Downloads (unless local baseline), inspects, benchmarks, and deletes a single ONNX backbone."""

    def __init__(self, spec: BackboneSpec):
        self.spec = spec
        self.tmp_root: Path | None = None
        self.model_dir: Path
        self.onnx_path: Path
        self.download_bytes: int = 0
        self.input_name: str = "pixel_values"
        self.input_size: int = 224
        self.output_names: list[str] = []
        self.output_shapes: dict[str, list[int]] = {}
        self.embed_dim: int = 0
        self.sessions: list[ort.InferenceSession] = []

    def prepare(self) -> None:
        if self.spec.is_baseline_local:
            self.model_dir = BASELINE_MODEL_DIR
            self.onnx_path = self.model_dir / self.spec.onnx_filename
            if not self.onnx_path.is_file():
                raise FileNotFoundError(f"Baseline model missing at {self.onnx_path}")
        else:
            self.tmp_root = Path(tempfile.mkdtemp(prefix=f"poke_bakeoff_{self.spec.key}_"))
            self.model_dir = self.tmp_root / "model"
            hf_cache = self.tmp_root / "hf_cache"
            self.model_dir.mkdir(parents=True, exist_ok=True)
            hf_cache.mkdir(parents=True, exist_ok=True)
            print(f"[{self.spec.key}] Downloading {self.spec.repo_id} -> {self.model_dir} ...", flush=True)
            for fn in self.spec.download_files:
                hf_hub_download(
                    repo_id=self.spec.repo_id,
                    filename=fn,
                    local_dir=str(self.model_dir),
                    cache_dir=str(hf_cache),
                )
            self.onnx_path = self.model_dir / self.spec.onnx_filename

        # Exact disk size of ONNX weight files (.onnx + optional .onnx_data)
        total_b = 0
        for fn in self.spec.download_files:
            if fn.endswith((".onnx", ".onnx_data")):
                p = self.model_dir / fn
                if p.is_file():
                    total_b += p.stat().st_size
        self.download_bytes = total_b

        # Inspect via single session (intra=4)
        s0 = self._make_session(intra_threads=4)
        inp = s0.get_inputs()[0]
        self.input_name = inp.name
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
            self.input_size = int(inp.shape[2])
        self.output_names = [o.name for o in s0.get_outputs()]

        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        outs = s0.run(None, {self.input_name: dummy})
        for name, arr in zip(self.output_names, outs):
            self.output_shapes[name] = [int(d) for d in arr.shape]

        cls_v, patch_v = self._extract_cls_and_patch(outs)
        self.embed_dim = int(cls_v.shape[1])
        self.sessions = [s0]
        print(
            f"[{self.spec.key}] Loaded! size={self.download_bytes/1e6:.2f} MB | "
            f"in={self.input_name}(1,3,{self.input_size},{self.input_size}) | "
            f"outs={self.output_shapes} | dim={self.embed_dim} | patch_avail={patch_v is not None}",
            flush=True,
        )

    def _make_session(self, intra_threads: int) -> ort.InferenceSession:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def _extract_cls_and_patch(self, outs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray | None]:
        out_map = dict(zip(self.output_names, outs))
        if self.spec.family == "siglip2":
            # SigLIP2: pooler_output is MAP-pooled global embedding; last_hidden_state is (B, 196, D) patches
            pool = out_map.get("pooler_output")
            lhs = out_map.get("last_hidden_state")
            if pool is None:
                # Fallback if output names differ: pick 2D tensor as pooler, 3D tensor as patches
                for arr in outs:
                    if arr.ndim == 2 and pool is None:
                        pool = arr
                    elif arr.ndim == 3 and lhs is None:
                        lhs = arr
            assert pool is not None, f"SigLIP2 missing 2D pooler_output in {self.output_shapes}"
            cls_v = l2_norm_rows(pool)
            patch_v = l2_norm_rows(lhs.mean(axis=1)) if (lhs is not None and lhs.ndim == 3) else None
            return cls_v, patch_v

        # DINOv2 / DINOv3: last_hidden_state is (B, T, D); token 0 = CLS, tokens[patch_start:] = spatial patches
        lhs = out_map.get("last_hidden_state")
        if lhs is None:
            for arr in outs:
                if arr.ndim == 3:
                    lhs = arr
                    break
        assert lhs is not None and lhs.ndim == 3, f"Expected 3D last_hidden_state, got {self.output_shapes}"
        cls_v = l2_norm_rows(lhs[:, 0, :])
        p_start = self.spec.patch_start if self.spec.patch_start is not None else 1
        patch_v = l2_norm_rows(lhs[:, p_start:, :].mean(axis=1)) if lhs.shape[1] > p_start else None
        return cls_v, patch_v

    def measure_single_image_latency(self, sample_img: Image.Image, warmup: int = 3, runs: int = 10) -> dict[str, float]:
        """Single-image steady-state CPU ONNX latency (10-run median, intra=4, batch=1)."""
        sess = self.sessions[0]
        x = preprocess_pil_batch([sample_img], self.spec, size=self.input_size)
        for _ in range(warmup):
            sess.run(None, {self.input_name: x})
        times_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(None, {self.input_name: x})
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        return {
            "median_ms": round(float(statistics.median(times_ms)), 2),
            "mean_ms": round(float(statistics.mean(times_ms)), 2),
            "min_ms": round(float(min(times_ms)), 2),
            "max_ms": round(float(max(times_ms)), 2),
            "runs": runs,
            "intra_threads": 4,
        }

    def _ensure_worker_pool(self, n_workers: int = 8, intra_threads: int = 2) -> None:
        if len(self.sessions) != n_workers:
            # Replace initial latency session (intra=4) with uniform worker pool (e.g., 8 x 2 intra)
            self.sessions = [self._make_session(intra_threads=intra_threads) for _ in range(n_workers)]

    def embed_pil_list(
        self,
        imgs: list[Image.Image],
        batch_size: int = 16,
        n_workers: int = 8,
    ) -> tuple[np.ndarray, np.ndarray | None, float]:
        self._ensure_worker_pool(n_workers=n_workers, intra_threads=2)
        n = len(imgs)
        cls_all = np.empty((n, self.embed_dim), dtype=np.float32)
        patch_all: np.ndarray | None = None
        slices = [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]

        def _run_slice(item: tuple[int, tuple[int, int]]):
            idx, (s, e) = item
            sess = self.sessions[idx % n_workers]
            x = preprocess_pil_batch(imgs[s:e], self.spec, size=self.input_size)
            outs = sess.run(None, {self.input_name: x})
            c, p = self._extract_cls_and_patch(outs)
            return s, e, c, p

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for s, e, c, p in ex.map(_run_slice, enumerate(slices)):
                cls_all[s:e] = c
                if p is not None:
                    if patch_all is None:
                        patch_all = np.empty((n, self.embed_dim), dtype=np.float32)
                    patch_all[s:e] = p
        return cls_all, patch_all, time.perf_counter() - t0

    def embed_gallery_from_ram_bytes(
        self,
        raw_bytes_list: list[bytes],
        make_blur: bool,
        batch_size: int = 16,
        n_workers: int = 8,
    ) -> tuple[np.ndarray, np.ndarray | None, float]:
        """Decode WebP bytes in small slices and infer in parallel — keeps RAM tiny."""
        self._ensure_worker_pool(n_workers=n_workers, intra_threads=2)
        n = len(raw_bytes_list)
        cls_all = np.empty((n, self.embed_dim), dtype=np.float32)
        patch_all: np.ndarray | None = None
        slices = [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]

        def _run_slice(item: tuple[int, tuple[int, int]]):
            idx, (s, e) = item
            sess = self.sessions[idx % n_workers]
            imgs = decode_gallery_slice(raw_bytes_list[s:e], make_blur=make_blur)
            x = preprocess_pil_batch(imgs, self.spec, size=self.input_size)
            outs = sess.run(None, {self.input_name: x})
            c, p = self._extract_cls_and_patch(outs)
            return s, e, c, p

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for s, e, c, p in ex.map(_run_slice, enumerate(slices)):
                cls_all[s:e] = c
                if p is not None:
                    if patch_all is None:
                        patch_all = np.empty((n, self.embed_dim), dtype=np.float32)
                    patch_all[s:e] = p
        return cls_all, patch_all, time.perf_counter() - t0

    def cleanup(self) -> float:
        """Close all ORT sessions and DELETE downloaded candidate weights (never baseline!)."""
        self.sessions.clear()
        gc.collect()
        if not self.spec.is_baseline_local and self.tmp_root is not None and self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
            assert not self.tmp_root.exists(), f"Failed to delete temp dir {self.tmp_root}"
            print(f"[{self.spec.key}] Deleted temp cache {self.tmp_root} | C: free = {free_disk_gb():.2f} GB", flush=True)
        return free_disk_gb()


def eval_retrieval(
    sim_matrix: np.ndarray,
    gt_indices: list[int],
    subset_indices: list[int],
) -> dict[str, Any]:
    """Compute exact Top-1, Top-3, Top-5, and MRR on subset_indices."""
    n = len(subset_indices)
    if n == 0:
        return {"n": 0, "top1_n": 0, "top1": 0.0, "top3": 0.0, "top5": 0.0, "mrr": 0.0}
    top1 = 0
    top3 = 0
    top5 = 0
    rr_sum = 0.0
    for qi in subset_indices:
        gt_idx = gt_indices[qi]
        row = sim_matrix[qi]
        gt_score = float(row[gt_idx])
        greater = int(np.sum(row > gt_score))
        earlier_tie = int(np.sum(row[:gt_idx] == gt_score))
        rank = greater + earlier_tie + 1
        if rank == 1:
            top1 += 1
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
    }


def eval_all_splits(
    sim_matrix: np.ndarray,
    gt_indices: list[int],
    splits: dict[str, list[int]],
    gnt_mb_05_qidx: int,
    gallery_ids: list[str],
) -> dict[str, Any]:
    res = {name: eval_retrieval(sim_matrix, gt_indices, idxs) for name, idxs in splits.items()}
    # Track exact rank of gnt_mb_05
    row = sim_matrix[gnt_mb_05_qidx]
    gt_idx = gt_indices[gnt_mb_05_qidx]
    gt_score = float(row[gt_idx])
    rank = int(np.sum(row > gt_score)) + int(np.sum(row[:gt_idx] == gt_score)) + 1
    top1_idx = int(np.argmax(row))
    res["gnt_mb_05"] = {
        "rank": rank,
        "hit1": rank == 1,
        "gt_id": gallery_ids[gt_idx],
        "top1_id": gallery_ids[top1_idx],
        "gt_score": round(float(row[gt_idx]), 4),
        "top1_score": round(float(row[top1_idx]), 4),
    }
    return res


def per_miss_diagnostics(
    sim_matrix: np.ndarray,
    gt_indices: list[int],
    r12_miss_qidxs: list[int],
    queries: list[dict[str, Any]],
    gallery_ids: list[str],
    gallery_names: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for qi in r12_miss_qidxs:
        gt_idx = gt_indices[qi]
        row = sim_matrix[qi]
        gt_score = float(row[gt_idx])
        rank = int(np.sum(row > gt_score)) + int(np.sum(row[:gt_idx] == gt_score)) + 1
        top1_idx = int(np.argmax(row))
        rows.append({
            "image_id": queries[qi]["id"],
            "gt_id": gallery_ids[gt_idx],
            "gt_name": gallery_names[gt_idx],
            "rank": rank,
            "hit1": rank == 1,
            "top1_id": gallery_ids[top1_idx],
            "top1_name": gallery_names[top1_idx],
            "gt_sim": round(float(row[gt_idx]), 4),
            "top1_sim": round(float(row[top1_idx]), 4),
        })
    return rows


def estimate_index_storage(
    q_int8: np.ndarray,
    dim: int,
    overhead_info: dict[str, Any],
    pca_from_dim: int | None = None,
) -> dict[str, Any]:
    """Measure exact gzip ratio on the ~1,200 int8 embeddings and project to 20,500 physical cards."""
    raw_bytes = q_int8.tobytes()
    gz_bytes = len(gzip.compress(raw_bytes, compresslevel=9))
    n = len(q_int8)
    raw_per_card = float(dim)
    gz_per_card = gz_bytes / max(n, 1)
    comp_ratio = gz_per_card / max(raw_per_card, 1.0)

    single_raw_mib = (raw_per_card * PROJECTED_PHYSICAL_CARDS) / 1048576.0
    single_gz_mib = (gz_per_card * PROJECTED_PHYSICAL_CARDS) / 1048576.0
    dual_gz_mib = single_gz_mib * 2.0

    # If PCA projection matrix is needed in browser (fp16 weights + fp32 mean, gzipped estimate ~0.92x)
    pca_proj_mib = 0.0
    if pca_from_dim is not None and pca_from_dim > dim:
        # 2 projection matrices (sharp + blur) or 1 shared; estimate 1 fp16 (from_dim * dim * 2 B) gzipped ~0.92
        pca_raw_bytes = (pca_from_dim * dim * 2) + (pca_from_dim * 4)
        pca_proj_mib = (pca_raw_bytes * 0.92) / 1048576.0

    non_emb_mib = float(overhead_info["projected_non_embedding_20500_mib"])
    total_dual_mib = non_emb_mib + dual_gz_mib + pca_proj_mib
    total_single_mib = non_emb_mib + single_gz_mib + pca_proj_mib

    return {
        "dim": dim,
        "measured_gallery_n": n,
        "raw_bytes_per_card": int(dim),
        "gzip_bytes_per_card": round(gz_per_card, 2),
        "gzip_compression_ratio": round(comp_ratio, 4),
        "proj_20500_single_raw_mib": round(single_raw_mib, 2),
        "proj_20500_single_gz_mib": round(single_gz_mib, 2),
        "proj_20500_dual_gz_mib": round(dual_gz_mib, 2),
        "pca_matrix_est_mib": round(pca_proj_mib, 3),
        "proj_docs_data_dual_mib": round(total_dual_mib, 2),
        "proj_docs_data_single_mib": round(total_single_mib, 2),
        "fits_19_5_mib_dual": total_dual_mib <= DOCS_DATA_BUDGET_MIB,
        "fits_19_5_mib_single_only": total_single_mib <= DOCS_DATA_BUDGET_MIB,
    }


def fit_and_eval_pca_truncation(
    gal_sharp_f32: np.ndarray,
    q_sharp_f32: np.ndarray,
    gal_blur_f32: np.ndarray,
    q_blur_f32: np.ndarray,
    fit_mask: np.ndarray,
    gt_indices: list[int],
    splits: dict[str, list[int]],
    gnt_mb_05_qidx: int,
    gallery_ids: list[str],
    overhead_info: dict[str, Any],
    target_dims: tuple[int, ...] = (512, 384, 256),
) -> dict[str, Any]:
    """Zero-leakage out-of-sample PCA (fit ONLY on non-held-out distractor cards) + Matryoshka prefix check."""
    orig_dim = gal_sharp_f32.shape[1]
    n_fit = int(np.sum(fit_mask))

    # Fit PCA strictly on non-held-out gallery distractors (zero overlap with held_out_ids or query GTs!)
    def _fit_pca(x_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu = x_fit.mean(axis=0, keepdims=True).astype(np.float32)
        xc = (x_fit - mu).astype(np.float32)
        _, s_vals, vt = np.linalg.svd(xc, full_matrices=False)
        var = (s_vals ** 2)
        cum_var = np.cumsum(var) / max(float(np.sum(var)), 1e-12)
        return mu, vt.astype(np.float32), cum_var

    mu_s, vt_s, cum_s = _fit_pca(gal_sharp_f32[fit_mask])
    mu_b, vt_b, cum_b = _fit_pca(gal_blur_f32[fit_mask])

    out: dict[str, Any] = {
        "fit_cards_non_held_out": n_fit,
        "zero_leakage_verified": True,
        "pca": {},
        "matryoshka_prefix": {},
    }

    for k in target_dims:
        if k >= orig_dim or k > vt_s.shape[0]:
            continue
        # PCA projection -> L2 norm -> int8 gallery quantization
        g_s_proj = l2_norm_rows((gal_sharp_f32 - mu_s) @ vt_s[:k].T)
        q_s_proj = l2_norm_rows((q_sharp_f32 - mu_s) @ vt_s[:k].T)
        g_s_q, g_s_dq, s_cos_m, _ = quantize_dequantize_int8(g_s_proj)

        g_b_proj = l2_norm_rows((gal_blur_f32 - mu_b) @ vt_b[:k].T)
        q_b_proj = l2_norm_rows((q_blur_f32 - mu_b) @ vt_b[:k].T)
        g_b_q, g_b_dq, b_cos_m, _ = quantize_dequantize_int8(g_b_proj)

        sim_s = q_s_proj @ g_s_dq.T
        sim_b = q_b_proj @ g_b_dq.T
        sim_dual = np.maximum(sim_s, sim_b)
        sim_dual_z = np.maximum(zscore_rows(sim_s), zscore_rows(sim_b))

        out["pca"][str(k)] = {
            "explained_var_sharp": round(float(cum_s[k - 1]), 4),
            "explained_var_blur": round(float(cum_b[k - 1]), 4),
            "sharp_int8_self_cos": round(s_cos_m, 6),
            "blur_int8_self_cos": round(b_cos_m, 6),
            "storage": estimate_index_storage(g_s_q, dim=k, overhead_info=overhead_info, pca_from_dim=orig_dim),
            "sharp_cls": eval_all_splits(sim_s, gt_indices, splits, gnt_mb_05_qidx, gallery_ids),
            "dual_max_sharp_blur": eval_all_splits(sim_dual, gt_indices, splits, gnt_mb_05_qidx, gallery_ids),
            "dual_zscore_sharp_blur": eval_all_splits(sim_dual_z, gt_indices, splits, gnt_mb_05_qidx, gallery_ids),
        }

        # Raw prefix slice (Matryoshka-style, zero PCA projection matrix!)
        if k in (512, 384):
            g_sp = l2_norm_rows(gal_sharp_f32[:, :k])
            q_sp = l2_norm_rows(q_sharp_f32[:, :k])
            g_sp_q, g_sp_dq, _, _ = quantize_dequantize_int8(g_sp)
            g_bp = l2_norm_rows(gal_blur_f32[:, :k])
            q_bp = l2_norm_rows(q_blur_f32[:, :k])
            _, g_bp_dq, _, _ = quantize_dequantize_int8(g_bp)
            sim_sp = q_sp @ g_sp_dq.T
            sim_dp = np.maximum(sim_sp, q_bp @ g_bp_dq.T)
            out["matryoshka_prefix"][str(k)] = {
                "storage": estimate_index_storage(g_sp_q, dim=k, overhead_info=overhead_info, pca_from_dim=None),
                "sharp_cls": eval_all_splits(sim_sp, gt_indices, splits, gnt_mb_05_qidx, gallery_ids),
                "dual_max_sharp_blur": eval_all_splits(sim_dp, gt_indices, splits, gnt_mb_05_qidx, gallery_ids),
            }

    return out


def zscore_rows(m: np.ndarray) -> np.ndarray:
    mu = m.mean(axis=1, keepdims=True)
    sd = np.maximum(m.std(axis=1, keepdims=True), 1e-6)
    return (m - mu) / sd


def eval_fusion_ensembles(
    sim_store: dict[str, dict[str, np.ndarray]],
    backbone_reports: dict[str, Any],
    gt_indices: list[int],
    splits: dict[str, list[int]],
    gnt_mb_05_qidx: int,
    gallery_ids: list[str],
) -> dict[str, Any]:
    """Evaluate dinov2-small + candidate score blends (both raw cosine & per-query z-score)."""
    base_key = "dinov2-small"
    if base_key not in sim_store:
        return {}

    weights = [0.25, 0.40, 0.50, 0.60, 0.75]
    ensembles: dict[str, Any] = {}
    base_mb = backbone_reports[base_key]["download_mb"]
    base_ms = backbone_reports[base_key]["latency_cpu_single"]["median_ms"]

    for cand_key, cand_sims in sim_store.items():
        if cand_key == base_key:
            continue
        cand_mb = backbone_reports[cand_key]["download_mb"]
        cand_ms = backbone_reports[cand_key]["latency_cpu_single"]["median_ms"]
        pair_res: dict[str, Any] = {
            "combined_download_mb": round(base_mb + cand_mb, 2),
            "combined_latency_median_ms": round(base_ms + cand_ms, 2),
            "modes": {},
        }
        for mode in ("sharp_cls", "sharp_cls_patch_a060", "dual_max_sharp_blur", "dual_zscore_sharp_blur"):
            if mode not in sim_store[base_key] or mode not in cand_sims:
                continue
            s_base = sim_store[base_key][mode]
            s_cand = cand_sims[mode]
            z_base = zscore_rows(s_base)
            z_cand = zscore_rows(s_cand)

            best_raw = None
            best_z = None
            raw_grid: dict[str, Any] = {}
            z_grid: dict[str, Any] = {}
            for w in weights:
                tag = f"w_small_{int(round(w * 100))}"
                ev_raw = eval_all_splits(w * s_base + (1.0 - w) * s_cand, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)
                ev_z = eval_all_splits(w * z_base + (1.0 - w) * z_cand, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)
                raw_grid[tag] = {
                    "real_wild_top1": ev_raw["real_wild"]["top1"],
                    "real_wild_mrr": ev_raw["real_wild"]["mrr"],
                    "r12_20_top1_n": ev_raw["r12_20_misses"]["top1_n"],
                    "gauntlet_top1": ev_raw["gauntlet"]["top1"],
                    "all_160_top1": ev_raw["all_160"]["top1"],
                    "all_160_mrr": ev_raw["all_160"]["mrr"],
                }
                z_grid[tag] = {
                    "real_wild_top1": ev_z["real_wild"]["top1"],
                    "real_wild_mrr": ev_z["real_wild"]["mrr"],
                    "r12_20_top1_n": ev_z["r12_20_misses"]["top1_n"],
                    "gauntlet_top1": ev_z["gauntlet"]["top1"],
                    "all_160_top1": ev_z["all_160"]["top1"],
                    "all_160_mrr": ev_z["all_160"]["mrr"],
                }
                score_raw = (ev_raw["all_160"]["top1"], ev_raw["all_160"]["mrr"])
                if best_raw is None or score_raw > best_raw[0]:
                    best_raw = (score_raw, tag, ev_raw)
                score_z = (ev_z["all_160"]["top1"], ev_z["all_160"]["mrr"])
                if best_z is None or score_z > best_z[0]:
                    best_z = (score_z, tag, ev_z)

            pair_res["modes"][mode] = {
                "best_raw_weight": best_raw[1],
                "best_raw_metrics": best_raw[2],
                "best_zscore_weight": best_z[1],
                "best_zscore_metrics": best_z[2],
                "raw_grid": raw_grid,
                "zscore_grid": z_grid,
            }
        ensembles[f"{base_key}+{cand_key}"] = pair_res
    return ensembles


def run_bakeoff(only_keys: list[str] | None = None, merge_existing: bool = False) -> dict[str, Any]:
    t_all = time.perf_counter()
    c_free_start = free_disk_gb()
    print(f"=== V6 Stronger Vision Backbone Bake-Off ===", flush=True)
    print(f"Initial C: free = {c_free_start:.2f} GB | CPUs = {os.cpu_count()}", flush=True)
    if c_free_start < 16.0:
        raise RuntimeError(f"Insufficient starting disk space on C:: {c_free_start:.2f} GB < 16.0 GB")

    selected_specs = CANDIDATES
    if only_keys:
        wanted = set(only_keys)
        selected_specs = [c for c in CANDIDATES if c.key in wanted]
        missing_keys = wanted - {c.key for c in selected_specs}
        if missing_keys:
            raise ValueError(f"Unknown --only candidate keys: {sorted(missing_keys)}")
        print(f"Running filtered candidates ({len(selected_specs)}): {[c.key for c in selected_specs]}", flush=True)

    prior_report: dict[str, Any] = {}
    if merge_existing and REPORT_PATH.is_file():
        prior_report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        print(f"Loaded existing report with {len(prior_report.get('backbones', {}))} backbones for clean merge.", flush=True)

    meta = load_catalog_meta()
    held_out_ids = json.loads(HELD_OUT_PATH.read_text(encoding="utf-8"))
    held_out_set = set(held_out_ids)
    gt2 = json.loads(GT_V2_PATH.read_text(encoding="utf-8"))
    r12 = json.loads(R12_REPORT_PATH.read_text(encoding="utf-8"))
    overhead_info = compute_current_docs_data_overhead()

    # 1. Select queries (120 real_wild + 40 gauntlet = 160 raw unfiltered)
    rw_queries, gnt_queries, r12_rw_miss_ids = select_queries(gt2, r12)
    all_queries = rw_queries + gnt_queries
    must_have_ids = {q["card_ids"][0] for q in all_queries}

    # 2. Build gallery (~1,260 hard physical cards)
    gallery_rows_target, gallery_tiers = build_gallery_rows(meta, held_out_ids, all_queries, r12)
    print(f"Selected {len(gallery_rows_target)} target gallery cards: {gallery_tiers}", flush=True)

    # 3. Crop all 160 queries ONCE in RAM
    query_crops = crop_queries_in_ram(all_queries, max_workers=8)

    # 4. Stream gallery studio images directly into RAM as compressed WebP bytes
    gallery_rows, gallery_raw_bytes, fetch_failures = fetch_gallery_bytes_in_ram(
        gallery_rows_target, must_have_ids=must_have_ids, max_workers=16
    )
    gallery_ids = [r[0] for r in gallery_rows]
    gallery_names = [r[1] for r in gallery_rows]
    id_to_gidx = {cid: i for i, cid in enumerate(gallery_ids)}
    gt_indices = [id_to_gidx[q["card_ids"][0]] for q in all_queries]

    # Zero-leakage PCA fit mask: strictly gallery cards NOT in held_out_ids and NOT query GTs
    fit_mask = np.array(
        [(cid not in held_out_set and cid not in must_have_ids) for cid in gallery_ids],
        dtype=bool,
    )
    n_held_in_gal = sum(1 for cid in gallery_ids if cid in held_out_set)
    print(
        f"Gallery ready in RAM: N={len(gallery_rows)} (held_out={n_held_in_gal}, "
        f"non_held_out_pca_fit={int(np.sum(fit_mask))}, fetch_skips={fetch_failures}, "
        f"ram_webp_mb={sum(len(b) for b in gallery_raw_bytes)/1e6:.1f})",
        flush=True,
    )

    # Build query index splits
    splits = {
        "real_wild": list(range(0, len(rw_queries))),
        "r12_20_misses": [i for i, q in enumerate(rw_queries) if q["id"] in r12_rw_miss_ids],
        "real_wild_other_100": [i for i, q in enumerate(rw_queries) if q["id"] not in r12_rw_miss_ids],
        "gauntlet": list(range(len(rw_queries), len(all_queries))),
        "all_160": list(range(0, len(all_queries))),
    }
    gnt_mb_05_qidx = next(i for i, q in enumerate(all_queries) if q["id"] == "gnt_mb_05")
    assert len(splits["r12_20_misses"]) == 20
    assert len(splits["real_wild_other_100"]) == 100

    # 5. Benchmark backbones ONE AT A TIME with immediate cache cleanup
    backbone_reports: dict[str, Any] = dict(prior_report.get("backbones", {})) if merge_existing else {}
    sim_store: dict[str, dict[str, np.ndarray]] = {}
    disk_trace: list[dict[str, Any]] = list(prior_report.get("environment", {}).get("disk_trace", [])) if merge_existing else []
    disk_trace.append({"stage": "run_start", "c_free_gb": c_free_start})

    for spec in selected_specs:
        print(f"\n--- Benchmarking [{spec.key}] ({spec.repo_id}) ---", flush=True)
        runner = CandidateRunner(spec)
        t_cand = time.perf_counter()
        try:
            runner.prepare()
            disk_after_dl = free_disk_gb()
            disk_trace.append({"stage": f"{spec.key}_loaded", "c_free_gb": disk_after_dl})

            # Single-image steady-state CPU latency (10-run median, intra=4, batch=1)
            latency = runner.measure_single_image_latency(query_crops[0], warmup=3, runs=10)
            print(f"[{spec.key}] Single-image CPU latency: median={latency['median_ms']} ms", flush=True)

            # Embed gallery sharp, gallery blur, and 160 queries (8 workers x 2 intra)
            g_cls_s, g_pm_s, t_gs = runner.embed_gallery_from_ram_bytes(gallery_raw_bytes, make_blur=False, batch_size=16, n_workers=8)
            print(f"[{spec.key}] Embedded {len(gallery_rows)} sharp gallery cards in {t_gs:.1f}s ({t_gs/len(gallery_rows)*1000:.1f} ms/img)", flush=True)

            g_cls_b, g_pm_b, t_gb = runner.embed_gallery_from_ram_bytes(gallery_raw_bytes, make_blur=True, batch_size=16, n_workers=8)
            print(f"[{spec.key}] Embedded {len(gallery_rows)} blur gallery cards in {t_gb:.1f}s ({t_gb/len(gallery_rows)*1000:.1f} ms/img)", flush=True)

            q_cls, q_pm, t_q = runner.embed_pil_list(query_crops, batch_size=16, n_workers=8)
            print(f"[{spec.key}] Embedded {len(query_crops)} queries in {t_q:.1f}s", flush=True)

            # Construct quantized galleries and similarity matrices
            # Mode 1: Pure CLS (or SigLIP2 pooler_output) sharp-only
            g_cls_q, g_cls_dq, s_cos_mean, s_cos_min = quantize_dequantize_int8(g_cls_s)
            sim_sharp_cls_i8 = (q_cls @ g_cls_dq.T).astype(np.float32)
            sim_sharp_cls_f32 = (q_cls @ g_cls_s.T).astype(np.float32)

            # Blur CLS-only (0 extra inference cost)
            _, g_blur_cls_dq, _, _ = quantize_dequantize_int8(g_cls_b)
            sim_blur_cls = (q_cls @ g_blur_cls_dq.T).astype(np.float32)
            sim_dual_z_cls = np.maximum(zscore_rows(sim_sharp_cls_i8), zscore_rows(sim_blur_cls)).astype(np.float32)

            modes_report: dict[str, Any] = {
                "sharp_cls": eval_all_splits(sim_sharp_cls_i8, gt_indices, splits, gnt_mb_05_qidx, gallery_ids),
                "sharp_cls_f32_check": eval_all_splits(sim_sharp_cls_f32, gt_indices, splits, gnt_mb_05_qidx, gallery_ids),
                "blur_cls": eval_all_splits(sim_blur_cls, gt_indices, splits, gnt_mb_05_qidx, gallery_ids),
                "dual_zscore_sharp_blur_cls": eval_all_splits(sim_dual_z_cls, gt_indices, splits, gnt_mb_05_qidx, gallery_ids),
            }
            sim_store[spec.key] = {"sharp_cls": sim_sharp_cls_i8}

            # Modes with PatchMean (if spatial patch tokens exist)
            g_blur_proto_f32 = g_cls_b
            q_blur_proto_f32 = q_cls
            b_cos_mean = 0.0
            b_cos_min = 0.0
            if g_pm_s is not None and g_pm_b is not None and q_pm is not None:
                # Sharp CLS + 0.35 * PatchMean
                g_sp35 = l2_norm_rows(g_cls_s + 0.35 * g_pm_s)
                q_sp35 = l2_norm_rows(q_cls + 0.35 * q_pm)
                _, g_sp35_dq, _, _ = quantize_dequantize_int8(g_sp35)
                sim_sp35 = (q_sp35 @ g_sp35_dq.T).astype(np.float32)
                modes_report["sharp_cls_patch_a035"] = eval_all_splits(sim_sp35, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)

                # Sharp CLS + 0.60 * PatchMean
                g_sp60 = l2_norm_rows(g_cls_s + BLUR_PATCH_ALPHA * g_pm_s)
                q_sp60 = l2_norm_rows(q_cls + BLUR_PATCH_ALPHA * q_pm)
                _, g_sp60_dq, _, _ = quantize_dequantize_int8(g_sp60)
                sim_sp60 = (q_sp60 @ g_sp60_dq.T).astype(np.float32)
                modes_report["sharp_cls_patch_a060"] = eval_all_splits(sim_sp60, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)
                sim_store[spec.key]["sharp_cls_patch_a060"] = sim_sp60

                # Pure PatchMean-only diagnostic (interesting for SigLIP2 & DINOv3)
                _, g_pm_dq, _, _ = quantize_dequantize_int8(g_pm_s)
                sim_pm_only = (q_pm @ g_pm_dq.T).astype(np.float32)
                modes_report["sharp_patch_only"] = eval_all_splits(sim_pm_only, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)

                # Blur prototype: L2(CLS_blur + 0.60 * PatchMean_blur) vs L2(CLS_q + 0.60 * PatchMean_q)
                g_blur_proto_f32 = l2_norm_rows(g_cls_b + BLUR_PATCH_ALPHA * g_pm_b)
                q_blur_proto_f32 = q_sp60
                _, g_blur_dq, b_cos_mean, b_cos_min = quantize_dequantize_int8(g_blur_proto_f32)
                sim_blur = (q_blur_proto_f32 @ g_blur_dq.T).astype(np.float32)
                modes_report["blur_proto_a060"] = eval_all_splits(sim_blur, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)

                # Dual-domain max(sharp_cls, blur_proto_a060) — raw and z-score calibrated
                sim_dual = np.maximum(sim_sharp_cls_i8, sim_blur).astype(np.float32)
                sim_dual_z = np.maximum(zscore_rows(sim_sharp_cls_i8), zscore_rows(sim_blur)).astype(np.float32)
                modes_report["dual_max_sharp_blur"] = eval_all_splits(sim_dual, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)
                modes_report["dual_zscore_sharp_blur"] = eval_all_splits(sim_dual_z, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)
                sim_store[spec.key]["dual_max_sharp_blur"] = sim_dual
                sim_store[spec.key]["dual_zscore_sharp_blur"] = sim_dual_z
            else:
                _, g_blur_dq, b_cos_mean, b_cos_min = quantize_dequantize_int8(g_cls_b)
                sim_blur = (q_cls @ g_blur_dq.T).astype(np.float32)
                modes_report["blur_proto_cls"] = eval_all_splits(sim_blur, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)
                sim_dual = np.maximum(sim_sharp_cls_i8, sim_blur).astype(np.float32)
                sim_dual_z = np.maximum(zscore_rows(sim_sharp_cls_i8), zscore_rows(sim_blur)).astype(np.float32)
                modes_report["dual_max_sharp_blur"] = eval_all_splits(sim_dual, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)
                modes_report["dual_zscore_sharp_blur"] = eval_all_splits(sim_dual_z, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)
                sim_store[spec.key]["dual_max_sharp_blur"] = sim_dual
                sim_store[spec.key]["dual_zscore_sharp_blur"] = sim_dual_z

            # Storage projection at full dim
            storage_full = estimate_index_storage(g_cls_q, dim=runner.embed_dim, overhead_info=overhead_info)

            # Out-of-sample PCA & Matryoshka truncation for dim > 384
            truncation_report = None
            if runner.embed_dim > 384:
                truncation_report = fit_and_eval_pca_truncation(
                    gal_sharp_f32=g_cls_s,
                    q_sharp_f32=q_cls,
                    gal_blur_f32=g_blur_proto_f32,
                    q_blur_f32=q_blur_proto_f32,
                    fit_mask=fit_mask,
                    gt_indices=gt_indices,
                    splits=splits,
                    gnt_mb_05_qidx=gnt_mb_05_qidx,
                    gallery_ids=gallery_ids,
                    overhead_info=overhead_info,
                    target_dims=(512, 384, 256),
                )

            # Per-miss diagnostics on the 20 Round 12 misses (for sharp_cls and dual_max_sharp_blur)
            r12_diag = {
                "sharp_cls": per_miss_diagnostics(
                    sim_sharp_cls_i8, gt_indices, splits["r12_20_misses"], all_queries, gallery_ids, gallery_names
                ),
                "dual_max_sharp_blur": per_miss_diagnostics(
                    sim_store[spec.key]["dual_max_sharp_blur"],
                    gt_indices,
                    splits["r12_20_misses"],
                    all_queries,
                    gallery_ids,
                    gallery_names,
                ),
            }

            backbone_reports[spec.key] = {
                "status": "ok",
                "repo_id": spec.repo_id,
                "onnx_filename": spec.onnx_filename,
                "family": spec.family,
                "notes": spec.notes,
                "dim": runner.embed_dim,
                "input_size": runner.input_size,
                "output_shapes": runner.output_shapes,
                "patch_start": spec.patch_start,
                "download_bytes": runner.download_bytes,
                "download_mb": round(runner.download_bytes / 1e6, 2),
                "download_mib": round(runner.download_bytes / 1048576.0, 2),
                "latency_cpu_single": latency,
                "throughput_ms_per_img_4w": {
                    "gallery_sharp": round(t_gs / len(gallery_rows) * 1000.0, 2),
                    "gallery_blur": round(t_gb / len(gallery_rows) * 1000.0, 2),
                    "queries": round(t_q / len(query_crops) * 1000.0, 2),
                },
                "quant_parity": {
                    "sharp_int8_self_cos_mean": round(s_cos_mean, 6),
                    "sharp_int8_self_cos_min": round(s_cos_min, 6),
                    "blur_int8_self_cos_mean": round(b_cos_mean, 6),
                    "blur_int8_self_cos_min": round(b_cos_min, 6),
                },
                "storage_full_dim": storage_full,
                "modes": modes_report,
                "truncation_pca_and_prefix": truncation_report,
                "r12_20_miss_breakdown": r12_diag,
                "eval_elapsed_sec": round(time.perf_counter() - t_cand, 1),
            }

            # Concise live summary
            sc = modes_report["sharp_cls"]
            sp = modes_report.get("sharp_cls_patch_a060", sc)
            dz = modes_report["dual_zscore_sharp_blur"]
            print(
                f"[{spec.key}] SUMMARY | dim={runner.embed_dim} | dl={runner.download_bytes/1e6:.1f}MB | "
                f"lat={latency['median_ms']}ms | "
                f"CLS rw={sc['real_wild']['top1']}% r12={sc['r12_20_misses']['top1_n']}/20 gnt={sc['gauntlet']['top1']}% | "
                f"CLS+0.6P rw={sp['real_wild']['top1']}% r12={sp['r12_20_misses']['top1_n']}/20 gnt={sp['gauntlet']['top1']}% | "
                f"DUAL_Z rw={dz['real_wild']['top1']}% r12={dz['r12_20_misses']['top1_n']}/20 gnt={dz['gauntlet']['top1']}%",
                flush=True,
            )
        except Exception as exc:
            print(f"[{spec.key}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            backbone_reports[spec.key] = {
                "status": "error",
                "repo_id": spec.repo_id,
                "onnx_filename": spec.onnx_filename,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            c_free_after = runner.cleanup()
            disk_trace.append({"stage": f"{spec.key}_cleaned", "c_free_gb": c_free_after})

    # 6. Fusion ensemble potential (dinov2-small + each candidate)
    new_ensembles = eval_fusion_ensembles(sim_store, backbone_reports, gt_indices, splits, gnt_mb_05_qidx, gallery_ids)
    ensembles = dict(prior_report.get("fusion_ensembles", {})) if merge_existing else {}
    ensembles.update(new_ensembles)

    c_free_end = free_disk_gb()
    baseline_intact = (BASELINE_MODEL_DIR / BASELINE_ONNX_VARIANT).is_file()

    report: dict[str, Any] = {
        "createdAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsedSec": round(time.perf_counter() - t_all, 1),
        "environment": {
            "python": sys.version.split()[0],
            "onnxruntime": ort.__version__,
            "cpu_count": os.cpu_count(),
            "c_free_start_gb": c_free_start,
            "c_free_end_gb": c_free_end,
            "baseline_dinov2_small_intact": baseline_intact,
            "disk_trace": disk_trace,
        },
        "benchmark_design": {
            "gallery_count": len(gallery_rows),
            "gallery_tiers": gallery_tiers,
            "gallery_fetch_skips": fetch_failures,
            "held_out_total_in_file": len(held_out_ids),
            "held_out_in_gallery": n_held_in_gal,
            "non_held_out_pca_fit_count": int(np.sum(fit_mask)),
            "query_counts": {k: len(v) for k, v in splits.items()},
            "r12_20_miss_ids": sorted(r12_rw_miss_ids),
            "gauntlet_sub_buckets": dict(Counter(q.get("sub_bucket") for q in gnt_queries)),
            "includes_gnt_mb_05": True,
            "blur_recipe": {
                "downsample": [84, 117],
                "gaussian_radius": BLUR_GAUSSIAN_RADIUS,
                "patch_alpha": BLUR_PATCH_ALPHA,
            },
            "zero_disk_image_cache": True,
            "zero_leakage_pca": True,
        },
        "docs_data_budget": overhead_info,
        "backbones": backbone_reports,
        "fusion_ensembles": ensembles,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {REPORT_PATH} | Total time: {report['elapsedSec']}s | C: free = {c_free_end:.2f} GB", flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="V6 Stronger Vision Backbone Bake-Off")
    ap.add_argument("--only", type=str, default=None, help="Comma-separated candidate keys to run")
    ap.add_argument("--merge-existing", action="store_true", help="Merge results into existing report JSON")
    args = ap.parse_args()
    keys = [k.strip() for k in args.only.split(",") if k.strip()] if args.only else None
    run_bakeoff(only_keys=keys, merge_existing=args.merge_existing)
