"""Scientific V2 Backbone, Blur-Prototype, PatchMean & Spatial-Layout Bake-Off.

Streams ~280-300 hard physical Pokémon TCG cards in RAM (never saves raw card
images to disk), evaluates:
  1. Backbone: `onnx-community/dinov2-small` vs `onnx-community/dinov2-with-registers-small`
  2. Blur prototype recipes (1-view / 2-view / 3-view, CLS-only vs folded PatchMean vs separate PatchMean)
  3. Spatial color layout resolutions, normalization modes, resampling, and INT8 quantization
  4. Multi-domain fusion + exact projected docs/data/ gzipped sizes & 22k build times

Outputs structured report to `ml/bakeoff_v2_report.json`.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import requests
from huggingface_hub import hf_hub_download
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from requests.adapters import HTTPAdapter

from ml.build_index import IMAGENET_MEAN, IMAGENET_STD, preprocess_for_dinov2
from ml.quad_detector import CANONICAL_H, CANONICAL_W, detect_cards
from ml.recognizer import is_pocket_card
from ml.spatial_layout import (
    SpatialConfig,
    compute_spatial_float,
    dequantize_spatial_matrix,
    quantize_spatial_int8,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "docs" / "data"
CACHE_DIR = ROOT_DIR / "ml" / ".cache"
GT_PATH = ROOT_DIR / "benchmarks" / "ground_truth.json"
REPORT_PATH = ROOT_DIR / "ml" / "bakeoff_v2_report.json"

TOTAL_CATALOG_COUNT = 22127


def make_http_session(pool_size: int = 24) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "PokemonCardScannerBakeoffV2/1.0"})
    return s


def load_catalog_meta() -> list[list]:
    with gzip.open(DATA_DIR / "cards-meta.json.gz", "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def build_gallery_selection(meta: list[list], gt: list[dict[str, Any]], target_size: int = 285) -> list[list]:
    """Select ~285 hard physical cards: all active real_wild singles, all stress cards, + hard distractors."""
    id_to_row = {r[0]: r for r in meta}
    selected_ids: list[str] = []
    seen: set[str] = set()

    def add_id(cid: str):
        if cid in id_to_row and cid not in seen:
            row = id_to_row[cid]
            if not is_pocket_card(row[3], row[6]):
                seen.add(cid)
                selected_ids.append(cid)

    # 1. All active real_wild singles
    for e in gt:
        if e.get("bucket") == "real_wild" and e.get("sub_bucket") == "single" and not e.get("excluded"):
            for cid in e.get("card_ids", []):
                add_id(cid)

    # 2. All synthetic_stress single & look_alike cards (includes bw4-51, bw11-52, bwp-BW38, etc.)
    for e in gt:
        if e.get("bucket") == "synthetic_stress" and e.get("sub_bucket") in ("single", "look_alike"):
            for cid in e.get("card_ids", []):
                add_id(cid)

    # 3. Explicit hard look-alike clusters
    must_have = [
        "bw4-51", "bw11-52", "bwp-BW38", "bw1-114", "bw11-115",
        "base1-4", "base4-4", "xy12-11", "cel25-4", "base1-58", "xy12-35",
        "base1-10", "xy12-51", "swshp-SWSH020", "swsh12.5-160",
    ]
    for cid in must_have:
        add_id(cid)

    # 4. Hard physical distractors: Charizards, Pikachus, Mewtwos, Zekroms, Reshirams, Energies, Trainers
    rng = random.Random(42)
    keywords = ("charizard", "pikachu", "mewtwo", "zekrom", "reshiram", "rayquaza", "umbreon", "gengar", "energy")
    phys_rows = [r for r in meta if not is_pocket_card(r[3], r[6]) and r[0] not in seen]

    kw_buckets: dict[str, list[list]] = {k: [] for k in keywords}
    same_set_ids = {id_to_row[cid][3] for cid in selected_ids if cid in id_to_row}
    same_set_rows: list[list] = []
    other_rows: list[list] = []

    for r in phys_rows:
        nl = r[1].lower()
        matched = False
        for k in keywords:
            if k in nl:
                kw_buckets[k].append(r)
                matched = True
                break
        if not matched:
            if r[3] in same_set_ids:
                same_set_rows.append(r)
            else:
                other_rows.append(r)

    per_kw = {
        "charizard": 18,
        "pikachu": 22,
        "mewtwo": 14,
        "zekrom": 10,
        "reshiram": 8,
        "rayquaza": 10,
        "umbreon": 10,
        "gengar": 10,
        "energy": 20,
    }
    for k, quota in per_kw.items():
        pool = kw_buckets[k]
        rng.shuffle(pool)
        for r in pool[:quota]:
            add_id(r[0])

    # Add same-set neighbors (visually similar borders/frames!)
    rng.shuffle(same_set_rows)
    for r in same_set_rows[:45]:
        if len(selected_ids) >= target_size:
            break
        add_id(r[0])

    # Fill remainder with random physical cards
    rng.shuffle(other_rows)
    for r in other_rows:
        if len(selected_ids) >= target_size:
            break
        add_id(r[0])

    return [id_to_row[cid] for cid in selected_ids]


def download_gallery_images(rows: list[list], max_workers: int = 20) -> tuple[list[list], list[Image.Image]]:
    """Stream low.webp images directly into RAM."""
    sess = make_http_session(max_workers + 4)

    def fetch_one(row: list) -> tuple[list, Image.Image | None]:
        base = row[6].rstrip("/")
        for url in (f"{base}/low.webp", f"{base}/high.webp"):
            for attempt in range(3):
                try:
                    resp = sess.get(url, timeout=15)
                    if resp.status_code == 200:
                        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                        if img.size != (CANONICAL_W, CANONICAL_H):
                            img = img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
                        return row, img
                    if resp.status_code == 404:
                        break
                    time.sleep(0.3 * (attempt + 1))
                except Exception:
                    time.sleep(0.3 * (attempt + 1))
        return row, None

    ok_rows: list[list] = []
    ok_imgs: list[Image.Image] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for row, img in ex.map(fetch_one, rows):
            if img is not None:
                ok_rows.append(row)
                ok_imgs.append(img)
    sess.close()
    return ok_rows, ok_imgs


def apply_degradation(img: Image.Image, kind: str, seed: int = 0) -> Image.Image:
    """Apply reproducible camera/webcam/blur degradations."""
    rng = random.Random(seed)
    im = img.convert("RGB")
    if im.size != (CANONICAL_W, CANONICAL_H):
        im = im.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)

    if kind == "clean":
        return im
    if kind == "clean_jitter":
        # Mild real-world crop/exposure jitter + JPEG Q=85
        dx = rng.randint(0, 4)
        dy = rng.randint(0, 5)
        im = im.crop((dx, dy, CANONICAL_W - dx, CANONICAL_H - dy)).resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.92, 1.08))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if kind == "webcam_70x98":
        im = im.resize((70, 98), Image.Resampling.BILINEAR).resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.15))
        im = ImageEnhance.Color(im).enhance(rng.uniform(0.85, 1.12))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=55)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if kind == "webcam_75x105":
        return im.resize((75, 105), Image.Resampling.BILINEAR).resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
    if kind == "combo_wc84_r2.5":
        im = im.resize((84, 117), Image.Resampling.BILINEAR).resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
        return im.filter(ImageFilter.GaussianBlur(radius=2.5))
    if kind == "combo_wc96_r3.0":
        im = im.resize((96, 134), Image.Resampling.BILINEAR).resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
        return im.filter(ImageFilter.GaussianBlur(radius=3.0))
    if kind == "combo_wc84_r3.2":
        im = im.resize((84, 117), Image.Resampling.BILINEAR).resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
        return im.filter(ImageFilter.GaussianBlur(radius=3.2))
    if kind == "blur_r4_eval":
        im = im.filter(ImageFilter.GaussianBlur(radius=4.0))
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.88, 1.12))
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.88, 1.10))
        return im
    if kind == "blur_r6_eval":
        im = im.filter(ImageFilter.GaussianBlur(radius=6.0))
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.90, 1.10))
        return im
    if kind.startswith("blur_r"):
        r = float(kind.split("blur_r", 1)[1])
        return im.filter(ImageFilter.GaussianBlur(radius=r))
    if kind == "rw_blur_wc":
        im = im.resize((84, 117), Image.Resampling.BILINEAR).resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
        return im.filter(ImageFilter.GaussianBlur(radius=3.2))
    raise ValueError(f"Unknown degradation: {kind}")


class ONNXBackbone:
    def __init__(self, name: str, repo_id: str, variant: str, local_dir: Path, patch_start: int, intra_threads: int = 4):
        self.name = name
        self.repo_id = repo_id
        self.variant = variant
        self.local_dir = local_dir
        self.patch_start = patch_start
        self.model_path = local_dir / variant
        if not self.model_path.exists():
            local_dir.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {repo_id} ({variant})...", flush=True)
            hf_hub_download(repo_id=repo_id, filename=variant, local_dir=str(local_dir))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        # Verify shape on dummy
        dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
        out = self.sess.run(None, {"pixel_values": dummy})[0]
        self.hidden_shape = tuple(int(x) for x in out.shape)
        print(f"Loaded {name}: {self.model_path.name} | hidden_shape={self.hidden_shape} | patch_start={patch_start}", flush=True)

    def embed_cls_and_patch(self, imgs: list[Image.Image], batch_size: int = 16) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (cls_unit (N,384), patch_mean_unit (N,384), total_sec)."""
        tensors = np.stack([preprocess_for_dinov2(im) for im in imgs], axis=0)
        n = len(tensors)
        cls_out = np.empty((n, 384), dtype=np.float32)
        pm_out = np.empty((n, 384), dtype=np.float32)
        t0 = time.perf_counter()
        for i in range(0, n, batch_size):
            b = tensors[i : i + batch_size]
            hidden = self.sess.run(None, {"pixel_values": b})[0]  # (B, T, 384)
            c = hidden[:, 0, :].astype(np.float32)
            p = hidden[:, self.patch_start :, :].mean(axis=1).astype(np.float32)
            c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
            p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
            cls_out[i : i + len(b)] = c
            pm_out[i : i + len(b)] = p
        dt = time.perf_counter() - t0
        return cls_out, pm_out, dt


def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def quant_dequant_127(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    q = np.clip(np.rint(x * 127.0), -127, 127).astype(np.int8)
    dq = l2_norm_rows(q.astype(np.float32))
    self_cos = float(np.mean(np.sum(x * dq, axis=1)))
    return q, dq, self_cos


def eval_scores(sim_matrix: np.ndarray, gt_indices: list[int]) -> dict[str, float]:
    """Evaluate Top-1, Top-3, Top-5 accuracy (%) given sim_matrix (Q, G) and gt_indices (Q,)."""
    q_n = len(gt_indices)
    top1 = 0
    top3 = 0
    top5 = 0
    for qi, gt_idx in enumerate(gt_indices):
        row = sim_matrix[qi]
        top5_idx = np.argpartition(row, -5)[-5:]
        top5_idx = top5_idx[np.argsort(row[top5_idx])[::-1]]
        if int(top5_idx[0]) == gt_idx:
            top1 += 1
        if gt_idx in top5_idx[:3]:
            top3 += 1
        if gt_idx in top5_idx:
            top5 += 1
    return {
        "n": q_n,
        "top1": round(100.0 * top1 / max(q_n, 1), 2),
        "top3": round(100.0 * top3 / max(q_n, 1), 2),
        "top5": round(100.0 * top5 / max(q_n, 1), 2),
    }


def estimate_gz_mb_for_22k(arr: np.ndarray) -> float:
    raw_bytes = arr.tobytes()
    gz_len = len(gzip.compress(raw_bytes, compresslevel=9))
    bytes_per_card = gz_len / max(len(arr), 1)
    return round((bytes_per_card * TOTAL_CATALOG_COUNT) / (1024 * 1024), 2)


def prepare_query_suites(
    gallery_rows: list[list],
    gallery_imgs: list[Image.Image],
    gt: list[dict[str, Any]],
) -> dict[str, tuple[list[Image.Image], list[int]]]:
    """Build all 7 evaluation query suites aligned to gallery indices."""
    id_to_gidx = {r[0]: i for i, r in enumerate(gallery_rows)}
    suites: dict[str, tuple[list[Image.Image], list[int]]] = {}

    # 1. Real wild cropped phone photos (75 active singles) — parallelized
    rw_entries = [
        e for e in gt
        if e.get("bucket") == "real_wild" and e.get("sub_bucket") == "single" and not e.get("excluded")
        and e["card_ids"][0] in id_to_gidx and (ROOT_DIR / e["path"]).exists()
    ]

    def _crop_entry(e: dict[str, Any]) -> tuple[Image.Image, int]:
        with Image.open(ROOT_DIR / e["path"]) as raw:
            pil_img = ImageOps.exif_transpose(raw).convert("RGB")
        dets = detect_cards(pil_img, max_cards=1, assume_single_card=True)
        crop = dets[0]["crop"] if dets else pil_img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
        return crop, id_to_gidx[e["card_ids"][0]]

    with ThreadPoolExecutor(max_workers=8) as ex:
        rw_pairs = list(ex.map(_crop_entry, rw_entries))
    rw_imgs = [c for c, _ in rw_pairs]
    rw_blur_imgs = [apply_degradation(c, "rw_blur_wc") for c in rw_imgs]
    rw_gidx = [g for _, g in rw_pairs]
    suites["real_wild"] = (rw_imgs, rw_gidx)
    suites["real_wild_blur"] = (rw_blur_imgs, rw_gidx)

    # 2. Synthetic stress look-alikes (22 real stress images cropped via quad_detector)
    la_entries = [
        e for e in gt
        if e.get("bucket") == "synthetic_stress" and e.get("sub_bucket") == "look_alike"
        and e["card_ids"][0] in id_to_gidx and (ROOT_DIR / e["path"]).exists()
    ]
    with ThreadPoolExecutor(max_workers=8) as ex:
        la_pairs = list(ex.map(_crop_entry, la_entries))
    suites["stress_look_alike"] = ([c for c, _ in la_pairs], [g for _, g in la_pairs])

    # 3. 60 diverse gallery cards (mix of real_wild, look-alikes, and distractors)
    rng_eval = random.Random(123)
    eval_indices = sorted(rng_eval.sample(range(len(gallery_imgs)), min(60, len(gallery_imgs))))
    suites["clean_sharp"] = (
        [apply_degradation(gallery_imgs[i], "clean_jitter", seed=100 + i) for i in eval_indices],
        eval_indices,
    )
    suites["webcam_70x98"] = (
        [apply_degradation(gallery_imgs[i], "webcam_70x98", seed=200 + i) for i in eval_indices],
        eval_indices,
    )
    suites["blur_r4"] = (
        [apply_degradation(gallery_imgs[i], "blur_r4_eval", seed=300 + i) for i in eval_indices],
        eval_indices,
    )
    suites["blur_r6"] = (
        [apply_degradation(gallery_imgs[i], "blur_r6_eval", seed=400 + i) for i in eval_indices],
        eval_indices,
    )

    print("Query suites ready:", {k: len(v[1]) for k, v in suites.items()}, flush=True)
    return suites


def run_bakeoff():
    t0 = time.perf_counter()
    meta = load_catalog_meta()
    gt = json.loads(GT_PATH.read_text("utf-8"))

    gallery_rows_target = build_gallery_selection(meta, gt, target_size=285)
    print(f"Downloading {len(gallery_rows_target)} gallery cards in RAM...", flush=True)
    gallery_rows, gallery_imgs = download_gallery_images(gallery_rows_target, max_workers=20)
    print(f"Downloaded {len(gallery_imgs)} gallery cards in {time.perf_counter() - t0:.1f}s.", flush=True)

    suites = prepare_query_suites(gallery_rows, gallery_imgs, gt)

    # Pre-generate gallery degraded views needed for recipes
    view_names = [
        "blur_r2.5",
        "blur_r3.5",
        "blur_r4.0",
        "blur_r4.5",
        "webcam_75x105",
        "combo_wc84_r2.5",
        "combo_wc96_r3.0",
        "combo_wc84_r3.2",
    ]
    gallery_views: dict[str, list[Image.Image]] = {"sharp": gallery_imgs}
    for vn in view_names:
        gallery_views[vn] = [apply_degradation(im, vn) for im in gallery_imgs]

    # =========================================================================
    # PART 1: SPATIAL LAYOUT ABLATION (independent of backbone!)
    # =========================================================================
    print("\n=== PART 1: SPATIAL COLOR LAYOUT ABLATION ===", flush=True)
    spatial_candidates: dict[str, SpatialConfig] = {
        "full_8x12_perch_box_pmax": SpatialConfig(8, 12, False, 0, 0, norm_mode="per_channel", resample="box", quant_mode="per_vec_max"),
        "full_8x12_joint_box_pmax": SpatialConfig(8, 12, False, 0, 0, norm_mode="joint", resample="box", quant_mode="per_vec_max"),
        "full_8x12_chroma_box_pmax": SpatialConfig(8, 12, False, 0, 0, norm_mode="per_channel_chroma", resample="box", quant_mode="per_vec_max"),
        "full_10x14_perch_box_pmax": SpatialConfig(10, 14, False, 0, 0, norm_mode="per_channel", resample="box", quant_mode="per_vec_max"),
        "full_10x14_joint_box_pmax": SpatialConfig(10, 14, False, 0, 0, norm_mode="joint", resample="box", quant_mode="per_vec_max"),
        "full_12x16_perch_box_pmax": SpatialConfig(12, 16, False, 0, 0, norm_mode="per_channel", resample="box", quant_mode="per_vec_max"),
        "8x12+art6x4_perch_box_pmax": SpatialConfig(8, 12, True, 6, 4, art_weight=0.85, norm_mode="per_channel", resample="box", quant_mode="per_vec_max"),
        "8x12+art6x4_joint_box_pmax": SpatialConfig(8, 12, True, 6, 4, art_weight=0.85, norm_mode="joint", resample="box", quant_mode="per_vec_max"),
        "8x12+art6x4_chroma_box_pmax": SpatialConfig(8, 12, True, 6, 4, art_weight=0.85, norm_mode="per_channel_chroma", resample="box", quant_mode="per_vec_max"),
        "8x12+art8x6_perch_box_pmax": SpatialConfig(8, 12, True, 8, 6, art_weight=0.85, norm_mode="per_channel", resample="box", quant_mode="per_vec_max"),
        "8x12+art8x6_joint_box_pmax": SpatialConfig(8, 12, True, 8, 6, art_weight=0.85, norm_mode="joint", resample="box", quant_mode="per_vec_max"),
        "10x14+art6x4_perch_box_pmax": SpatialConfig(10, 14, True, 6, 4, art_weight=0.85, norm_mode="per_channel", resample="box", quant_mode="per_vec_max"),
        "8x12+art6x4_perch_bilin_pmax": SpatialConfig(8, 12, True, 6, 4, art_weight=0.85, norm_mode="per_channel", resample="bilinear", quant_mode="per_vec_max"),
        "8x12+art6x4_perch_box_fix512": SpatialConfig(8, 12, True, 6, 4, art_weight=0.85, norm_mode="per_channel", resample="box", quant_mode="fixed", quant_scale=512.0),
        "8x12+art6x4_perch_box_fix400": SpatialConfig(8, 12, True, 6, 4, art_weight=0.85, norm_mode="per_channel", resample="box", quant_mode="fixed", quant_scale=400.0),
        "8x12+art6x4_perch_box_fix127": SpatialConfig(8, 12, True, 6, 4, art_weight=0.85, norm_mode="per_channel", resample="box", quant_mode="fixed", quant_scale=127.0),
    }

    spatial_results: dict[str, Any] = {}
    spatial_mats: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}

    for sname, cfg in spatial_candidates.items():
        g_f32 = np.stack([compute_spatial_float(im, cfg) for im in gallery_imgs], axis=0)
        g_i8 = quantize_spatial_int8(g_f32, cfg)
        g_dq = dequantize_spatial_matrix(g_i8)
        self_cos_arr = np.sum(g_f32 * g_dq, axis=1)
        est_mb = estimate_gz_mb_for_22k(g_i8)

        suite_metrics: dict[str, Any] = {}
        q_vecs_by_suite: dict[str, np.ndarray] = {}
        for sk, (q_imgs, q_gt) in suites.items():
            q_f32 = np.stack([compute_spatial_float(im, cfg) for im in q_imgs], axis=0)
            q_vecs_by_suite[sk] = q_f32
            sim = np.clip(q_f32 @ g_dq.T, 0.0, 1.0)
            suite_metrics[sk] = eval_scores(sim, q_gt)

        spatial_mats[sname] = (g_dq, q_vecs_by_suite)
        spatial_results[sname] = {
            "dim": cfg.dim,
            "est_22k_gz_mb": est_mb,
            "self_cos_mean": round(float(np.mean(self_cos_arr)), 6),
            "self_cos_min": round(float(np.min(self_cos_arr)), 6),
            "suites": suite_metrics,
        }
        print(
            f"  {sname:32s} dim={cfg.dim:3d} ~{est_mb:4.2f}MB selfCos={np.mean(self_cos_arr):.5f} "
            f"| rw={suite_metrics['real_wild']['top1']:5.1f} rwB={suite_metrics['real_wild_blur']['top1']:5.1f} "
            f"wc={suite_metrics['webcam_70x98']['top1']:5.1f} r4={suite_metrics['blur_r4']['top1']:5.1f} "
            f"r6={suite_metrics['blur_r6']['top1']:5.1f} clean={suite_metrics['clean_sharp']['top1']:5.1f}",
            flush=True,
        )

    # Pick top 3 spatial configs by average (real_wild + real_wild_blur + webcam + blur_r4 + blur_r6) within size <= 5.5 MB
    def spatial_score_key(item: tuple[str, Any]) -> float:
        name, d = item
        if d["est_22k_gz_mb"] > 5.8:
            return -1.0
        sm = d["suites"]
        return (
            0.25 * sm["real_wild"]["top1"]
            + 0.25 * sm["real_wild_blur"]["top1"]
            + 0.20 * sm["webcam_70x98"]["top1"]
            + 0.15 * sm["blur_r4"]["top1"]
            + 0.15 * sm["blur_r6"]["top1"]
        )

    ranked_spatial = sorted(spatial_results.items(), key=spatial_score_key, reverse=True)
    best_spatial_name = ranked_spatial[0][0]
    best_spatial_cfg = spatial_candidates[best_spatial_name]
    print(f"Best spatial candidate (<=5.8 MB): {best_spatial_name} (score={spatial_score_key(ranked_spatial[0]):.2f})", flush=True)

    # =========================================================================
    # PART 2: BACKBONE BAKE-OFF (dinov2-small vs dinov2-with-registers-small)
    # =========================================================================
    print("\n=== PART 2: BACKBONE BAKE-OFF ===", flush=True)
    backbones_spec = [
        (
            "dinov2-small",
            "onnx-community/dinov2-small",
            "onnx/model_quantized.onnx",
            CACHE_DIR / "dinov2-small",
            1,
        ),
        (
            "dinov2-with-registers-small",
            "onnx-community/dinov2-with-registers-small",
            "onnx/model_int8.onnx",
            CACHE_DIR / "dinov2-with-registers-small",
            5,
        ),
    ]

    backbone_reports: dict[str, Any] = {}
    backbone_caches: dict[str, dict[str, Any]] = {}

    best_sp_g, best_sp_qs = spatial_mats[best_spatial_name]

    for bname, repo_id, variant, ldir, pstart in backbones_spec:
        bb = ONNXBackbone(bname, repo_id, variant, ldir, patch_start=pstart, intra_threads=4)
        # Embed key views for backbone comparison
        g_cls: dict[str, np.ndarray] = {}
        g_pm: dict[str, np.ndarray] = {}
        view_secs: dict[str, float] = {}
        for vn in ("sharp", "blur_r2.5", "blur_r4.5", "webcam_75x105"):
            c, p, dt = bb.embed_cls_and_patch(gallery_views[vn], batch_size=16)
            g_cls[vn], g_pm[vn], view_secs[vn] = c, p, dt
        ms_per_img = 1000.0 * view_secs["sharp"] / len(gallery_imgs)

        # Embed all 7 query suites
        q_cls: dict[str, np.ndarray] = {}
        q_pm: dict[str, np.ndarray] = {}
        for sk, (q_imgs, _) in suites.items():
            c, p, _ = bb.embed_cls_and_patch(q_imgs, batch_size=16)
            q_cls[sk], q_pm[sk] = c, p

        # Quantize sharp & 3-view blur prototype + folded patch
        q_sharp_i8, e_sharp, self_cos_sharp = quant_dequant_127(g_cls["sharp"])
        blur_cls_3v = l2_norm_rows(g_cls["blur_r2.5"] + g_cls["blur_r4.5"] + g_cls["webcam_75x105"])
        blur_pm_3v = l2_norm_rows(g_pm["blur_r2.5"] + g_pm["blur_r4.5"] + g_pm["webcam_75x105"])
        blur_fold_05 = l2_norm_rows(blur_cls_3v + 0.5 * blur_pm_3v)
        q_b3_i8, e_blur_cls, self_cos_blur = quant_dequant_127(blur_cls_3v)
        q_bf_i8, e_blur_fold, _ = quant_dequant_127(blur_fold_05)

        est_sharp_mb = estimate_gz_mb_for_22k(q_sharp_i8)
        est_blur_mb = estimate_gz_mb_for_22k(q_bf_i8)

        modes_eval: dict[str, dict[str, Any]] = {
            "cls_sharp_only": {},
            "blur3v_cls_only": {},
            "max_sharp_blur3v_cls": {},
            "max_sharp_blur3v_fold05": {},
            "fused_max_blurfold05_spatial": {},
        }

        for sk, (_, q_gt) in suites.items():
            s_sharp = np.clip(q_cls[sk] @ e_sharp.T, 0.0, 1.0)
            s_bcls = np.clip(q_cls[sk] @ e_blur_cls.T, 0.0, 1.0)
            q_fold = l2_norm_rows(q_cls[sk] + 0.5 * q_pm[sk])
            s_bfold = np.clip(q_fold @ e_blur_fold.T, 0.0, 1.0)
            s_sp = np.clip(best_sp_qs[sk] @ best_sp_g.T, 0.0, 1.0)

            modes_eval["cls_sharp_only"][sk] = eval_scores(s_sharp, q_gt)
            modes_eval["blur3v_cls_only"][sk] = eval_scores(s_bcls, q_gt)
            modes_eval["max_sharp_blur3v_cls"][sk] = eval_scores(np.maximum(s_sharp, s_bcls), q_gt)
            modes_eval["max_sharp_blur3v_fold05"][sk] = eval_scores(np.maximum(s_sharp, s_bfold), q_gt)
            fused = 0.78 * np.maximum(s_sharp, s_bfold) + 0.22 * s_sp
            modes_eval["fused_max_blurfold05_spatial"][sk] = eval_scores(fused, q_gt)

        backbone_reports[bname] = {
            "repo_id": repo_id,
            "variant": variant,
            "hidden_shape": list(bb.hidden_shape),
            "patch_start": pstart,
            "ms_per_img_single_sess": round(ms_per_img, 2),
            "sharp_self_cos": round(self_cos_sharp, 6),
            "blur_self_cos": round(self_cos_blur, 6),
            "est_22k_sharp_gz_mb": est_sharp_mb,
            "est_22k_blur_gz_mb": est_blur_mb,
            "modes": modes_eval,
        }
        backbone_caches[bname] = {"bb": bb, "g_cls": g_cls, "g_pm": g_pm, "q_cls": q_cls, "q_pm": q_pm}

        print(f"\n  Backbone: {bname} ({ms_per_img:.1f} ms/img, sharp~{est_sharp_mb:.2f}MB, blur~{est_blur_mb:.2f}MB)", flush=True)
        for mname, sm in modes_eval.items():
            print(
                f"    {mname:30s} | rw={sm['real_wild']['top1']:5.1f} rwB={sm['real_wild_blur']['top1']:5.1f} "
                f"wc={sm['webcam_70x98']['top1']:5.1f} r4={sm['blur_r4']['top1']:5.1f} "
                f"r6={sm['blur_r6']['top1']:5.1f} clean={sm['clean_sharp']['top1']:5.1f} la={sm['stress_look_alike']['top1']:5.1f}",
                flush=True,
            )

    # Decide winning backbone (>+3 pts on blur/wild without hurting sharp/look-alikes)
    m_base = backbone_reports["dinov2-small"]["modes"]["fused_max_blurfold05_spatial"]
    m_reg = backbone_reports["dinov2-with-registers-small"]["modes"]["fused_max_blurfold05_spatial"]
    blur_wild_base = np.mean([
        m_base["real_wild"]["top1"],
        m_base["real_wild_blur"]["top1"],
        m_base["webcam_70x98"]["top1"],
        m_base["blur_r4"]["top1"],
        m_base["blur_r6"]["top1"],
    ])
    blur_wild_reg = np.mean([
        m_reg["real_wild"]["top1"],
        m_reg["real_wild_blur"]["top1"],
        m_reg["webcam_70x98"]["top1"],
        m_reg["blur_r4"]["top1"],
        m_reg["blur_r6"]["top1"],
    ])
    sharp_la_base = 0.5 * (m_base["clean_sharp"]["top1"] + m_base["stress_look_alike"]["top1"])
    sharp_la_reg = 0.5 * (m_reg["clean_sharp"]["top1"] + m_reg["stress_look_alike"]["top1"])
    delta_bw = float(blur_wild_reg - blur_wild_base)
    delta_sl = float(sharp_la_reg - sharp_la_base)

    if delta_bw > 3.0 and delta_sl >= -2.0:
        winner_name = "dinov2-with-registers-small"
    else:
        winner_name = "dinov2-small"

    print(
        f"\n>>> BACKBONE VERDICT: winner={winner_name} "
        f"(blur/wild avg: dinov2-small={blur_wild_base:.2f}% vs reg={blur_wild_reg:.2f}%, delta={delta_bw:+.2f}pts; "
        f"sharp/la avg: base={sharp_la_base:.2f}% vs reg={sharp_la_reg:.2f}%, delta={delta_sl:+.2f}pts)",
        flush=True,
    )

    # Free losing backbone session and delete temp model if dinov2-with-registers-small lost
    loser_name = "dinov2-with-registers-small" if winner_name == "dinov2-small" else "dinov2-small"
    del backbone_caches[loser_name]
    if loser_name == "dinov2-with-registers-small":
        reg_dir = CACHE_DIR / "dinov2-with-registers-small"
        if reg_dir.exists():
            shutil.rmtree(reg_dir, ignore_errors=True)
            print(f"Deleted losing temporary model directory: {reg_dir}", flush=True)

    # =========================================================================
    # PART 3: BLUR PROTOTYPE & PATCHMEAN ABLATION ON WINNING BACKBONE
    # =========================================================================
    print(f"\n=== PART 3: BLUR PROTOTYPE & PATCHMEAN ABLATION ({winner_name}) ===", flush=True)
    wcache = backbone_caches[winner_name]
    wbb: ONNXBackbone = wcache["bb"]
    g_cls = wcache["g_cls"]
    g_pm = wcache["g_pm"]
    q_cls = wcache["q_cls"]
    q_pm = wcache["q_pm"]

    # Embed remaining gallery views on winning backbone only
    for vn in ("blur_r3.5", "blur_r4.0", "combo_wc84_r2.5", "combo_wc96_r3.0", "combo_wc84_r3.2"):
        c, p, _ = wbb.embed_cls_and_patch(gallery_views[vn], batch_size=16)
        g_cls[vn], g_pm[vn] = c, p

    _, e_sharp, _ = quant_dequant_127(g_cls["sharp"])

    recipes: dict[str, dict[str, Any]] = {
        # 1 extra ORT view (2 passes total)
        "1v_blur_r3.5_cls": {"views": ["blur_r3.5"], "alpha": 0.0, "extra_views": 1},
        "1v_blur_r3.5_fold035": {"views": ["blur_r3.5"], "alpha": 0.35, "extra_views": 1},
        "1v_blur_r3.5_fold050": {"views": ["blur_r3.5"], "alpha": 0.50, "extra_views": 1},
        "1v_blur_r3.5_fold070": {"views": ["blur_r3.5"], "alpha": 0.70, "extra_views": 1},
        "1v_blur_r4.0_fold050": {"views": ["blur_r4.0"], "alpha": 0.50, "extra_views": 1},
        "1v_wc84_r2.5_cls": {"views": ["combo_wc84_r2.5"], "alpha": 0.0, "extra_views": 1},
        "1v_wc84_r2.5_fold050": {"views": ["combo_wc84_r2.5"], "alpha": 0.50, "extra_views": 1},
        "1v_wc96_r3.0_fold050": {"views": ["combo_wc96_r3.0"], "alpha": 0.50, "extra_views": 1},
        "1v_wc84_r3.2_fold050": {"views": ["combo_wc84_r3.2"], "alpha": 0.50, "extra_views": 1},
        # 2 extra ORT views (3 passes total)
        "2v_r2.5_r4.5_cls": {"views": ["blur_r2.5", "blur_r4.5"], "alpha": 0.0, "extra_views": 2},
        "2v_r2.5_r4.5_fold035": {"views": ["blur_r2.5", "blur_r4.5"], "alpha": 0.35, "extra_views": 2},
        "2v_r2.5_r4.5_fold050": {"views": ["blur_r2.5", "blur_r4.5"], "alpha": 0.50, "extra_views": 2},
        "2v_wc75_r4.0_fold050": {"views": ["webcam_75x105", "blur_r4.0"], "alpha": 0.50, "extra_views": 2},
        "2v_wc75_r4.5_fold050": {"views": ["webcam_75x105", "blur_r4.5"], "alpha": 0.50, "extra_views": 2},
        # 3 extra ORT views (4 passes total)
        "3v_r2.5_r4.5_wc75_cls": {"views": ["blur_r2.5", "blur_r4.5", "webcam_75x105"], "alpha": 0.0, "extra_views": 3},
        "3v_r2.5_r4.5_wc75_fold035": {"views": ["blur_r2.5", "blur_r4.5", "webcam_75x105"], "alpha": 0.35, "extra_views": 3},
        "3v_r2.5_r4.5_wc75_fold050": {"views": ["blur_r2.5", "blur_r4.5", "webcam_75x105"], "alpha": 0.50, "extra_views": 3},
        "3v_r2.5_r4.5_wc75_fold070": {"views": ["blur_r2.5", "blur_r4.5", "webcam_75x105"], "alpha": 0.70, "extra_views": 3},
        # Pure PatchMean blur prototype (alpha = inf)
        "2v_wc75_r4.0_pure_patch": {"views": ["webcam_75x105", "blur_r4.0"], "alpha": -1.0, "extra_views": 2},
        # Separate 3rd index check: sharp CLS + blur CLS + blur PatchMean (3x 384-D)
        "3idx_sep_patch_2v_wc75_r4.0": {"views": ["webcam_75x105", "blur_r4.0"], "alpha": 99.0, "extra_views": 2},
    }

    recipe_results: dict[str, Any] = {}
    for rname, rcfg in recipes.items():
        views = rcfg["views"]
        alpha = rcfg["alpha"]
        b_cls = l2_norm_rows(sum(g_cls[v] for v in views))
        b_pm = l2_norm_rows(sum(g_pm[v] for v in views))

        if alpha == 99.0:
            # Separate 3rd index (blur CLS + separate blur PatchMean)
            _, e_bcls, _ = quant_dequant_127(b_cls)
            _, e_bpm, _ = quant_dequant_127(b_pm)
            suite_res_vis: dict[str, Any] = {}
            suite_res_fused: dict[str, Any] = {}
            for sk, (_, q_gt) in suites.items():
                s_sh = np.clip(q_cls[sk] @ e_sharp.T, 0.0, 1.0)
                s_bc = np.clip(q_cls[sk] @ e_bcls.T, 0.0, 1.0)
                s_bp = np.clip(q_pm[sk] @ e_bpm.T, 0.0, 1.0)
                s_vis = 0.70 * np.maximum(s_sh, s_bc) + 0.30 * s_bp
                s_sp = np.clip(best_sp_qs[sk] @ best_sp_g.T, 0.0, 1.0)
                suite_res_vis[sk] = eval_scores(s_vis, q_gt)
                suite_res_fused[sk] = eval_scores(0.78 * s_vis + 0.22 * s_sp, q_gt)
            recipe_results[rname] = {
                "extra_views": rcfg["extra_views"],
                "alpha": "separate_3rd_index",
                "est_extra_gz_mb": round(2 * backbone_reports[winner_name]["est_22k_blur_gz_mb"], 2),
                "visual_only": suite_res_vis,
                "fused_with_spatial": suite_res_fused,
            }
        else:
            if alpha < 0:
                proto = b_pm
            elif alpha == 0.0:
                proto = b_cls
            else:
                proto = l2_norm_rows(b_cls + alpha * b_pm)
            _, e_proto, self_c = quant_dequant_127(proto)
            suite_res_vis = {}
            suite_res_fused = {}
            for sk, (_, q_gt) in suites.items():
                s_sh = np.clip(q_cls[sk] @ e_sharp.T, 0.0, 1.0)
                if alpha < 0:
                    q_b = q_pm[sk]
                elif alpha == 0.0:
                    q_b = q_cls[sk]
                else:
                    q_b = l2_norm_rows(q_cls[sk] + alpha * q_pm[sk])
                s_bl = np.clip(q_b @ e_proto.T, 0.0, 1.0)
                s_vis = np.maximum(s_sh, s_bl)
                s_sp = np.clip(best_sp_qs[sk] @ best_sp_g.T, 0.0, 1.0)
                suite_res_vis[sk] = eval_scores(s_vis, q_gt)
                suite_res_fused[sk] = eval_scores(0.78 * s_vis + 0.22 * s_sp, q_gt)
            recipe_results[rname] = {
                "extra_views": rcfg["extra_views"],
                "views": views,
                "alpha": alpha,
                "self_cos": round(self_c, 6),
                "est_extra_gz_mb": backbone_reports[winner_name]["est_22k_blur_gz_mb"],
                "visual_only": suite_res_vis,
                "fused_with_spatial": suite_res_fused,
            }

        sf = recipe_results[rname]["fused_with_spatial"]
        sv = recipe_results[rname]["visual_only"]
        bw_avg = np.mean([sf["real_wild"]["top1"], sf["real_wild_blur"]["top1"], sf["webcam_70x98"]["top1"], sf["blur_r4"]["top1"], sf["blur_r6"]["top1"]])
        print(
            f"  {rname:28s} (ev={rcfg['extra_views']}) "
            f"| VIS rw={sv['real_wild']['top1']:5.1f} r4={sv['blur_r4']['top1']:5.1f} r6={sv['blur_r6']['top1']:5.1f} "
            f"| FUSED rw={sf['real_wild']['top1']:5.1f} rwB={sf['real_wild_blur']['top1']:5.1f} "
            f"wc={sf['webcam_70x98']['top1']:5.1f} r4={sf['blur_r4']['top1']:5.1f} r6={sf['blur_r6']['top1']:5.1f} "
            f"cln={sf['clean_sharp']['top1']:5.1f} la={sf['stress_look_alike']['top1']:5.1f} | avgBW={bw_avg:5.2f}",
            flush=True,
        )

    # =========================================================================
    # PART 4: FUSION WEIGHT & COMBINATION SWEEP ON TOP RECIPES
    # =========================================================================
    print("\n=== PART 4: FUSION SWEEP (MAX vs WEIGHTED + SPATIAL) ===", flush=True)
    # Pick top 1-view and top 2-view/3-view recipes
    def recipe_bw_avg(rn: str) -> float:
        sf = recipe_results[rn]["fused_with_spatial"]
        return float(np.mean([sf["real_wild"]["top1"], sf["real_wild_blur"]["top1"], sf["webcam_70x98"]["top1"], sf["blur_r4"]["top1"], sf["blur_r6"]["top1"]]))

    single_view_recipes = [k for k, v in recipe_results.items() if v["extra_views"] == 1]
    multi_view_recipes = [k for k, v in recipe_results.items() if v["extra_views"] >= 2 and v["alpha"] != "separate_3rd_index"]
    best_1v = max(single_view_recipes, key=recipe_bw_avg)
    best_mv = max(multi_view_recipes, key=recipe_bw_avg)
    print(f"Best 1-extra-view recipe: {best_1v} (avgBW={recipe_bw_avg(best_1v):.2f}%)", flush=True)
    print(f"Best multi-view recipe:   {best_mv} (avgBW={recipe_bw_avg(best_mv):.2f}%)", flush=True)

    # Also test top 3 spatial configs fused with best_mv
    fusion_sweep: dict[str, Any] = {}
    for rn in (best_1v, best_mv):
        rcfg = recipes[rn]
        alpha = rcfg["alpha"]
        b_cls = l2_norm_rows(sum(g_cls[v] for v in rcfg["views"]))
        b_pm = l2_norm_rows(sum(g_pm[v] for v in rcfg["views"]))
        proto = b_cls if alpha == 0 else l2_norm_rows(b_cls + alpha * b_pm)
        _, e_proto, _ = quant_dequant_127(proto)

        for sp_name, _ in ranked_spatial[:4]:
            sp_g, sp_qs = spatial_mats[sp_name]
            for w_sp in (0.15, 0.22, 0.28):
                for mode_comb in ("max", "max_plus_015min"):
                    key = f"{rn}__{sp_name}__wsp{int(w_sp*100)}__{mode_comb}"
                    sm: dict[str, Any] = {}
                    for sk, (_, q_gt) in suites.items():
                        s_sh = np.clip(q_cls[sk] @ e_sharp.T, 0.0, 1.0)
                        q_b = q_cls[sk] if alpha == 0 else l2_norm_rows(q_cls[sk] + alpha * q_pm[sk])
                        s_bl = np.clip(q_b @ e_proto.T, 0.0, 1.0)
                        if mode_comb == "max":
                            s_vis = np.maximum(s_sh, s_bl)
                        else:
                            s_vis = 0.85 * np.maximum(s_sh, s_bl) + 0.15 * np.minimum(s_sh, s_bl)
                        s_sp = np.clip(sp_qs[sk] @ sp_g.T, 0.0, 1.0)
                        sim = (1.0 - w_sp) * s_vis + w_sp * s_sp
                        sm[sk] = eval_scores(sim, q_gt)
                    fusion_sweep[key] = sm

    ranked_fusions = sorted(
        fusion_sweep.items(),
        key=lambda kv: (
            0.22 * kv[1]["real_wild"]["top1"]
            + 0.22 * kv[1]["real_wild_blur"]["top1"]
            + 0.18 * kv[1]["webcam_70x98"]["top1"]
            + 0.16 * kv[1]["blur_r4"]["top1"]
            + 0.12 * kv[1]["blur_r6"]["top1"]
            + 0.05 * kv[1]["clean_sharp"]["top1"]
            + 0.05 * kv[1]["stress_look_alike"]["top1"]
        ),
        reverse=True,
    )
    print("Top 8 fused combinations:", flush=True)
    for k, sm in ranked_fusions[:8]:
        print(
            f"  {k}\n"
            f"     rw={sm['real_wild']['top1']:5.1f}({sm['real_wild']['top3']:5.1f}) "
            f"rwB={sm['real_wild_blur']['top1']:5.1f}({sm['real_wild_blur']['top3']:5.1f}) "
            f"wc={sm['webcam_70x98']['top1']:5.1f} r4={sm['blur_r4']['top1']:5.1f} "
            f"r6={sm['blur_r6']['top1']:5.1f} cln={sm['clean_sharp']['top1']:5.1f} la={sm['stress_look_alike']['top1']:5.1f}",
            flush=True,
        )

    # =========================================================================
    # PART 5: PROJECTED 22K BUILD SPEED BENCHMARK (6 ORT workers x intra=2)
    # =========================================================================
    print("\n=== PART 5: 6-WORKER PARALLEL ORT THROUGHPUT CHECK (100 cards) ===", flush=True)
    winner_spec = [s for s in backbones_spec if s[0] == winner_name][0]
    w_model_path = winner_spec[3] / winner_spec[2]
    sessions = []
    for _ in range(6):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sessions.append(ort.InferenceSession(str(w_model_path), sess_options=opts, providers=["CPUExecutionProvider"]))
    dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
    for s in sessions:
        s.run(None, {"pixel_values": dummy})

    test_100 = np.stack([preprocess_for_dinov2(im) for im in gallery_imgs[:100]], axis=0)
    slices = [(i, min(i + 8, 100)) for i in range(0, 100, 8)]

    def _run_slice(args):
        idx, (st, en) = args
        return sessions[idx % 6].run(None, {"pixel_values": test_100[st:en]})[0]

    t_b0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_run_slice, enumerate(slices)))
    sec_100_1view = time.perf_counter() - t_b0
    min_22k_per_view = (sec_100_1view / 100.0) * TOTAL_CATALOG_COUNT / 60.0
    print(
        f"  100 cards x 1 view (6 workers, intra=2, bs=8): {sec_100_1view:.2f}s "
        f"-> projected 22,127 cards: 2-view={2*min_22k_per_view:.1f}m, 3-view={3*min_22k_per_view:.1f}m, 4-view={4*min_22k_per_view:.1f}m",
        flush=True,
    )

    report = {
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "galleryCount": len(gallery_imgs),
        "suiteCounts": {k: len(v[1]) for k, v in suites.items()},
        "backboneWinner": winner_name,
        "backboneDeltaBlurWildPts": round(delta_bw, 2),
        "backboneDeltaSharpLookAlikePts": round(delta_sl, 2),
        "backbones": backbone_reports,
        "spatialLayoutAblation": spatial_results,
        "bestSpatialName": best_spatial_name,
        "bestSpatialConfig": best_spatial_cfg.to_manifest_dict(),
        "blurRecipeAblation": recipe_results,
        "best1ViewRecipe": best_1v,
        "bestMultiViewRecipe": best_mv,
        "topFusions": [{"name": k, "suites": v} for k, v in ranked_fusions[:12]],
        "throughputProjection": {
            "secPer100Cards1View": round(sec_100_1view, 3),
            "projectedMin22k_2Views": round(2 * min_22k_per_view, 2),
            "projectedMin22k_3Views": round(3 * min_22k_per_view, 2),
            "projectedMin22k_4Views": round(4 * min_22k_per_view, 2),
        },
        "totalBakeoffSec": round(time.perf_counter() - t0, 1),
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"\nSaved full bake-off report to {REPORT_PATH} in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    run_bakeoff()
