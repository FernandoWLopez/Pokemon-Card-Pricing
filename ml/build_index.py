"""Build the full English Pokémon TCG V2 Multi-Domain visual index from TCGdex.

Streams low.webp images directly in RAM (never saves raw card images to disk)
and generates 5 aligned gzipped index artifacts in `docs/data/`:
  1. `cards-meta.json.gz`             — 7-element card metadata tuples
  2. `embeddings-int8.bin.gz`         — 384-D INT8 sharp DINOv2-small CLS embeddings
  3. `embeddings-blur-int8.bin.gz`    — 384-D INT8 webcam+blur CLS+0.60*PatchMean prototypes
  4. `spatial-layout-int8.bin.gz`     — 366-D INT8 blur-immune spatial color layout descriptors
  5. `phash-index.bin.gz`             — 28-byte multi-zone dHash + 2x2 color signatures
  6. `index-manifest.json`            — V2.0.0 schema with exact modelId, blurRecipe, spatialConfig

Checkpoints every 1,000 cards to `ml/.cache/build_ckpt_v2/` for safe resume,
writes final artifacts atomically, verifies alignment & self-cosine parity,
and cleans up temporary checkpoints.

Usage:
    python -m ml.build_index
    python -m ml.build_index --limit 200 --out-dir ml/.cache/test_out
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import requests
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter
from requests.adapters import HTTPAdapter

from ml.phash import CANONICAL_H, CANONICAL_W, PHASH_BYTES, compute_phash_bytes
from ml.spatial_layout import (
    DEFAULT_SPATIAL_CONFIG,
    SpatialConfig,
    compute_spatial_float,
    dequantize_spatial_matrix,
    quantize_spatial_int8,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "ml" / ".cache"
MODEL_DIR = CACHE_DIR / "dinov2-small"
CKPT_DIR = CACHE_DIR / "build_ckpt_v2"
DATA_DIR = ROOT_DIR / "docs" / "data"

INDEX_VERSION = "2.0.0"
MODEL_ID = "onnx-community/dinov2-small"
ONNX_VARIANT = "onnx/model_quantized.onnx"
EMBED_DIM = 384
PATCH_TOKEN_START = 1
QUANT_SCALE = 127.0

# Winning V2 blur prototype recipe (validated in ml/bakeoff_v2_report.json)
BLUR_DOWNSAMPLE_SIZE = (84, 117)
BLUR_GAUSSIAN_RADIUS = 3.2
BLUR_PATCH_ALPHA = 0.60

TCGDEX_SETS_URL = "https://api.tcgdex.net/v2/en/sets"
TCGDEX_CARDS_URL = "https://api.tcgdex.net/v2/en/cards"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_MEAN_HWC = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
_IMAGENET_STD_HWC = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)


def get_blur_recipe_manifest() -> dict[str, Any]:
    return {
        "views": [
            {
                "name": "webcam_84x117_blur_r3.2",
                "canonicalSize": [CANONICAL_W, CANONICAL_H],
                "downsampleSize": list(BLUR_DOWNSAMPLE_SIZE),
                "downsampleResample": "bilinear",
                "upsampleResample": "bilinear",
                "gaussianBlurRadius": BLUR_GAUSSIAN_RADIUS,
            }
        ],
        "clsTokenIndex": 0,
        "patchTokenStart": PATCH_TOKEN_START,
        "patchMeanAlpha": BLUR_PATCH_ALPHA,
        "prototypeFormula": "L2Norm(L2Norm(CLS_blur) + patchMeanAlpha * L2Norm(PatchMean_blur))",
        "queryFormula": "L2Norm(L2Norm(CLS_query) + patchMeanAlpha * L2Norm(PatchMean_query))",
        "quantization": "int8_unit_norm_127",
        "quantScale": QUANT_SCALE,
    }


def ensure_onnx_model() -> Path:
    """Download onnx/model_quantized.onnx (and preprocessor_config.json) if missing."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / ONNX_VARIANT
    if not model_path.exists():
        print(f"Downloading {MODEL_ID} ({ONNX_VARIANT})...", flush=True)
        hf_hub_download(repo_id=MODEL_ID, filename=ONNX_VARIANT, local_dir=str(MODEL_DIR))
    cfg_path = MODEL_DIR / "preprocessor_config.json"
    if not cfg_path.exists():
        hf_hub_download(repo_id=MODEL_ID, filename="preprocessor_config.json", local_dir=str(MODEL_DIR))
    return model_path


def preprocess_for_dinov2(img: Image.Image) -> np.ndarray:
    """Canonical 224x224 bicubic resize + ImageNet normalization -> CHW float32."""
    rgb = img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) * (1.0 / 255.0)
    arr = np.transpose(arr, (2, 0, 1))
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


def _uint8_batch_to_dinov2_nchw(batch_u8: np.ndarray) -> np.ndarray:
    """Convert (B, 224, 224, 3) uint8 RGB array -> ImageNet-normalized (B, 3, 224, 224) float32."""
    f = batch_u8.astype(np.float32) * (1.0 / 255.0)
    f = (f - _IMAGENET_MEAN_HWC) / _IMAGENET_STD_HWC
    return np.ascontiguousarray(np.transpose(f, (0, 3, 1, 2)))


def make_blur_view(canon_rgb: Image.Image) -> Image.Image:
    """Generate the canonical webcam+defocus blur view for offline blur-domain prototype."""
    im = canon_rgb
    if im.size != (CANONICAL_W, CANONICAL_H):
        im = im.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
    im = im.resize(BLUR_DOWNSAMPLE_SIZE, Image.Resampling.BILINEAR)
    im = im.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
    return im.filter(ImageFilter.GaussianBlur(radius=BLUR_GAUSSIAN_RADIUS))


def make_http_session(pool_size: int = 32) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "PokemonCardScannerIndexBuilder/2.0 (+github-pages-pwa)"})
    return s


def fetch_catalog() -> list[list]:
    """Fetch English sets and cards from TCGdex, returning sorted 7-element metadata tuples."""
    print("Fetching TCGdex English sets and cards...", flush=True)
    s = make_http_session(8)
    r_sets = s.get(TCGDEX_SETS_URL, timeout=45)
    r_sets.raise_for_status()
    sets_list = r_sets.json()
    set_map: dict[str, dict] = {st["id"]: st for st in sets_list}

    r_cards = s.get(TCGDEX_CARDS_URL, timeout=60)
    r_cards.raise_for_status()
    cards_raw = r_cards.json()

    tuples: list[list] = []
    for c in cards_raw:
        img_base = c.get("image")
        if not img_base:
            continue
        cid = str(c["id"])
        name = str(c.get("name", ""))
        local_id = str(c.get("localId", ""))
        if local_id and cid.endswith("-" + local_id):
            set_id = cid[: -(len(local_id) + 1)]
        else:
            set_id = cid.rsplit("-", 1)[0]
        st = set_map.get(set_id)
        if st is None:
            parts = img_base.rstrip("/").split("/")
            if len(parts) >= 2 and parts[-2] in set_map:
                set_id = parts[-2]
                st = set_map[set_id]
        set_name = str(st["name"]) if st else set_id
        set_official = None
        if st and isinstance(st.get("cardCount"), dict):
            off = st["cardCount"].get("official")
            if isinstance(off, int):
                set_official = off
        tuples.append([cid, name, local_id, set_id, set_name, set_official, img_base])

    tuples.sort(key=lambda row: row[0])
    print(f"Catalog ready: {len(tuples)} English cards with images across {len(sets_list)} sets.", flush=True)
    return tuples


def download_and_prep_one(
    session: requests.Session,
    meta_row: list,
    spatial_cfg: SpatialConfig,
    max_retries: int = 4,
) -> tuple[bool, list, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, float, str | None]:
    """Download low.webp (fallback high.webp) in RAM; compute pHash, spatial int8, and 224x224 uint8 sharp & blur views."""
    img_base = meta_row[6].rstrip("/")
    urls = (f"{img_base}/low.webp", f"{img_base}/high.webp")

    last_err = None
    for url in urls:
        for attempt in range(max_retries):
            try:
                resp = session.get(url, timeout=18)
                if resp.status_code == 200:
                    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    # Canonical 245x342 for pHash, spatial layout, and blur view
                    if img.size != (CANONICAL_W, CANONICAL_H):
                        canon = img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
                    else:
                        canon = img
                    ph = compute_phash_bytes(canon)
                    sp_f32 = compute_spatial_float(canon, config=spatial_cfg)
                    sp_i8 = quantize_spatial_int8(sp_f32, config=spatial_cfg)
                    sp_dq = sp_i8.astype(np.float32)
                    sp_norm = float(np.linalg.norm(sp_dq))
                    sp_cos = float(np.dot(sp_f32, sp_dq / max(sp_norm, 1e-12)))

                    # Compact uint8 (224, 224, 3) for low-RAM sharp & blur ORT passes
                    sharp_224 = np.asarray(img.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
                    blur_img = make_blur_view(canon)
                    blur_224 = np.asarray(blur_img.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
                    return True, meta_row, ph, sp_i8, sharp_224, blur_224, sp_cos, None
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

    return False, meta_row, None, None, None, None, 0.0, last_err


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


def _l2_norm(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def infer_dual_domain_parallel(
    sessions: list[ort.InferenceSession],
    sharp_u8: np.ndarray,
    blur_u8: np.ndarray,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], tuple[float, float]]:
    """Run parallel ORT inference for sharp CLS + blur(CLS + 0.60*PatchMean) prototypes.

    Returns:
        (emb_sharp_i8, emb_blur_i8, (sharp_cos_sum, sharp_cos_min), (blur_cos_sum, blur_cos_min))
    """
    n = len(sharp_u8)
    if n == 0:
        empty = np.empty((0, EMBED_DIM), dtype=np.int8)
        return empty, empty, (0.0, 1.0), (0.0, 1.0)

    n_workers = len(sessions)
    slices = [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]

    def run_slice(args: tuple[int, tuple[int, int]]) -> tuple[int, int, np.ndarray, np.ndarray, float, float, float, float]:
        idx, (start, end) = args
        sess = sessions[idx % n_workers]

        # 1. Sharp pass -> CLS unit vector
        x_sharp = _uint8_batch_to_dinov2_nchw(sharp_u8[start:end])
        out_sharp = sess.run(None, {"pixel_values": x_sharp})[0]  # (B, 257, 384)
        cls_s = _l2_norm(out_sharp[:, 0, :].astype(np.float32))
        q_sharp = np.clip(np.rint(cls_s * QUANT_SCALE), -127, 127).astype(np.int8)
        dq_s = _l2_norm(q_sharp.astype(np.float32))
        sc_s = np.sum(cls_s * dq_s, axis=1)

        # 2. Blur pass -> L2Norm(CLS_blur + alpha * PatchMean_blur)
        x_blur = _uint8_batch_to_dinov2_nchw(blur_u8[start:end])
        out_blur = sess.run(None, {"pixel_values": x_blur})[0]  # (B, 257, 384)
        cls_b = _l2_norm(out_blur[:, 0, :].astype(np.float32))
        pm_b = _l2_norm(out_blur[:, PATCH_TOKEN_START:, :].mean(axis=1).astype(np.float32))
        proto_b = _l2_norm(cls_b + BLUR_PATCH_ALPHA * pm_b)
        q_blur = np.clip(np.rint(proto_b * QUANT_SCALE), -127, 127).astype(np.int8)
        dq_b = _l2_norm(q_blur.astype(np.float32))
        sc_b = np.sum(proto_b * dq_b, axis=1)

        return (
            start,
            end,
            q_sharp,
            q_blur,
            float(np.sum(sc_s)),
            float(np.min(sc_s)),
            float(np.sum(sc_b)),
            float(np.min(sc_b)),
        )

    emb_sharp = np.empty((n, EMBED_DIM), dtype=np.int8)
    emb_blur = np.empty((n, EMBED_DIM), dtype=np.int8)
    s_sum, s_min = 0.0, 1.0
    b_sum, b_min = 0.0, 1.0

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for start, end, qs, qb, ss, sm, bs, bm in ex.map(run_slice, enumerate(slices)):
            emb_sharp[start:end] = qs
            emb_blur[start:end] = qb
            s_sum += ss
            s_min = min(s_min, sm)
            b_sum += bs
            b_min = min(b_min, bm)

    return emb_sharp, emb_blur, (s_sum, s_min), (b_sum, b_min)


def _atomic_write_gzip(dest: Path, raw_bytes: bytes, compresslevel: int = 9) -> int:
    tmp = dest.with_name(dest.name + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=compresslevel) as f:
        f.write(raw_bytes)
    os.replace(tmp, dest)
    return dest.stat().st_size


def build_index(
    out_dir: Path = DATA_DIR,
    chunk_size: int = 1000,
    dl_workers: int = 20,
    ort_workers: int = 8,
    ort_intra: int = 2,
    batch_size: int = 16,
    limit: int | None = None,
    keep_checkpoints: bool = False,
    spatial_cfg: SpatialConfig = DEFAULT_SPATIAL_CONFIG,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    model_path = ensure_onnx_model()

    ckpt_dir = CKPT_DIR if limit is None else (CACHE_DIR / "build_ckpt_v2_test")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    catalog_ckpt = ckpt_dir / "catalog.json"

    if limit is None and catalog_ckpt.exists():
        with open(catalog_ckpt, "r", encoding="utf-8") as f:
            catalog = json.load(f)
        print(f"Resumed cached catalog list: {len(catalog)} cards.", flush=True)
    else:
        catalog = fetch_catalog()
        if limit is not None:
            catalog = catalog[:limit]
        else:
            with open(catalog_ckpt, "w", encoding="utf-8") as f:
                json.dump(catalog, f)

    total_target = len(catalog)
    num_chunks = (total_target + chunk_size - 1) // chunk_size

    pending_chunks = []
    for ci in range(num_chunks):
        ckpt_npz = ckpt_dir / f"chunk_{ci:03d}.npz"
        ckpt_meta = ckpt_dir / f"chunk_{ci:03d}.json"
        if limit is None and ckpt_npz.exists() and ckpt_meta.exists():
            continue
        pending_chunks.append(ci)

    print(
        f"V2 Index build: {total_target} cards in {num_chunks} chunks of {chunk_size} "
        f"({len(pending_chunks)} pending, {num_chunks - len(pending_chunks)} cached).\n"
        f"  Backbone: {MODEL_ID} ({ONNX_VARIANT}), patchTokenStart={PATCH_TOKEN_START}\n"
        f"  Blur:     wc={BLUR_DOWNSAMPLE_SIZE} + r={BLUR_GAUSSIAN_RADIUS} + alpha={BLUR_PATCH_ALPHA}*PatchMean\n"
        f"  Spatial:  dim={spatial_cfg.dim} ({spatial_cfg.full_w}x{spatial_cfg.full_h} + art {spatial_cfg.art_w}x{spatial_cfg.art_h}, "
        f"{spatial_cfg.norm_mode}, {spatial_cfg.quant_mode}@{spatial_cfg.quant_scale})",
        flush=True,
    )

    if pending_chunks:
        print(f"Initializing {ort_workers} ORT sessions (intra={ort_intra}, batch={batch_size})...", flush=True)
        sessions = create_ort_sessions(model_path, n_workers=ort_workers, intra_threads=ort_intra)
        dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
        for s in sessions:
            s.run(None, {"pixel_values": dummy})

        http_sess = make_http_session(pool_size=dl_workers + 8)
        dl_pool = ThreadPoolExecutor(max_workers=dl_workers)

        def fetch_chunk_async(chunk_idx: int):
            start = chunk_idx * chunk_size
            end = min(start + chunk_size, total_target)
            rows = catalog[start:end]
            futs = [dl_pool.submit(download_and_prep_one, http_sess, r, spatial_cfg) for r in rows]
            return chunk_idx, futs

        next_fetch = fetch_chunk_async(pending_chunks[0])
        processed_cards = (num_chunks - len(pending_chunks)) * chunk_size

        for pos, ci in enumerate(pending_chunks):
            t_c0 = time.perf_counter()
            _, futs = next_fetch

            ok_meta: list[list] = []
            ok_phash: list[np.ndarray] = []
            ok_spatial: list[np.ndarray] = []
            ok_sharp: list[np.ndarray] = []
            ok_blur: list[np.ndarray] = []
            sp_cos_sum = 0.0
            sp_cos_min = 1.0
            chunk_skipped: list[dict] = []

            for fut in futs:
                ok, mrow, ph, sp, sh224, bl224, spc, err = fut.result()
                if ok and ph is not None and sp is not None and sh224 is not None and bl224 is not None:
                    ok_meta.append(mrow)
                    ok_phash.append(ph)
                    ok_spatial.append(sp)
                    ok_sharp.append(sh224)
                    ok_blur.append(bl224)
                    sp_cos_sum += spc
                    sp_cos_min = min(sp_cos_min, spc)
                else:
                    chunk_skipped.append({"id": mrow[0], "error": err})

            t_dl_done = time.perf_counter()

            # Pipeline next chunk download immediately while ORT runs on current chunk
            if pos + 1 < len(pending_chunks):
                next_fetch = fetch_chunk_async(pending_chunks[pos + 1])

            if ok_sharp:
                sharp_batch = np.stack(ok_sharp, axis=0)
                blur_batch = np.stack(ok_blur, axis=0)
                emb_s_i8, emb_b_i8, (sh_sum, sh_min), (bl_sum, bl_min) = infer_dual_domain_parallel(
                    sessions, sharp_batch, blur_batch, batch_size=batch_size
                )
                phash_arr = np.stack(ok_phash, axis=0)
                spatial_arr = np.stack(ok_spatial, axis=0)
                del sharp_batch, blur_batch, ok_sharp, ok_blur
            else:
                emb_s_i8 = np.empty((0, EMBED_DIM), dtype=np.int8)
                emb_b_i8 = np.empty((0, EMBED_DIM), dtype=np.int8)
                phash_arr = np.empty((0, PHASH_BYTES), dtype=np.uint8)
                spatial_arr = np.empty((0, spatial_cfg.dim), dtype=np.int8)
                sh_sum, sh_min, bl_sum, bl_min = 0.0, 1.0, 0.0, 1.0

            tmp_npz = ckpt_dir / f"chunk_{ci:03d}.tmp.npz"
            final_npz = ckpt_dir / f"chunk_{ci:03d}.npz"
            tmp_meta = ckpt_dir / f"chunk_{ci:03d}.tmp.json"
            final_meta = ckpt_dir / f"chunk_{ci:03d}.json"

            np.savez(
                tmp_npz,
                emb_sharp=emb_s_i8,
                emb_blur=emb_b_i8,
                spatial=spatial_arr,
                phash=phash_arr,
            )
            os.replace(tmp_npz, final_npz)
            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "meta": ok_meta,
                        "skipped": chunk_skipped,
                        "cosStats": {
                            "sharpSum": sh_sum,
                            "sharpMin": sh_min,
                            "blurSum": bl_sum,
                            "blurMin": bl_min,
                            "spatialSum": sp_cos_sum,
                            "spatialMin": sp_cos_min,
                        },
                    },
                    f,
                )
            os.replace(tmp_meta, final_meta)

            processed_cards += len(ok_meta)
            dt_chunk = time.perf_counter() - t_c0
            dt_inf = time.perf_counter() - t_dl_done
            elapsed_all = time.perf_counter() - t_start
            done_now = (pos + 1) * chunk_size
            rate = done_now / max(elapsed_all, 1e-6)
            rem_cards = max(0, (len(pending_chunks) - (pos + 1)) * chunk_size)
            eta_min = (rem_cards / max(rate, 1e-6)) / 60.0
            n_ok = max(len(ok_meta), 1)
            print(
                f"  [Chunk {ci + 1:02d}/{num_chunks}] ok={len(ok_meta)} skip={len(chunk_skipped)} "
                f"| chunk={dt_chunk:.1f}s (inf={dt_inf:.1f}s) | selfCos(s/b/sp)="
                f"{sh_sum/n_ok:.4f}/{bl_sum/n_ok:.4f}/{sp_cos_sum/n_ok:.4f} "
                f"| elapsed={elapsed_all/60:.1f}m | ETA={eta_min:.1f}m",
                flush=True,
            )

        dl_pool.shutdown(wait=True)
        http_sess.close()

    # Assemble all aligned chunks
    print("Assembling final V2 gzipped index files...", flush=True)
    all_meta: list[list] = []
    all_emb_sharp: list[np.ndarray] = []
    all_emb_blur: list[np.ndarray] = []
    all_spatial: list[np.ndarray] = []
    all_phash: list[np.ndarray] = []
    all_skipped: list[dict] = []

    tot_sh_sum, tot_sh_min = 0.0, 1.0
    tot_bl_sum, tot_bl_min = 0.0, 1.0
    tot_sp_sum, tot_sp_min = 0.0, 1.0

    for ci in range(num_chunks):
        ckpt_npz = ckpt_dir / f"chunk_{ci:03d}.npz"
        ckpt_meta = ckpt_dir / f"chunk_{ci:03d}.json"
        with open(ckpt_meta, "r", encoding="utf-8") as f:
            mj = json.load(f)
        meta_c = mj["meta"]
        cs = mj.get("cosStats", {})
        tot_sh_sum += float(cs.get("sharpSum", 0.0))
        tot_sh_min = min(tot_sh_min, float(cs.get("sharpMin", 1.0)))
        tot_bl_sum += float(cs.get("blurSum", 0.0))
        tot_bl_min = min(tot_bl_min, float(cs.get("blurMin", 1.0)))
        tot_sp_sum += float(cs.get("spatialSum", 0.0))
        tot_sp_min = min(tot_sp_min, float(cs.get("spatialMin", 1.0)))

        with np.load(ckpt_npz) as data:
            es_c = data["emb_sharp"]
            eb_c = data["emb_blur"]
            sp_c = data["spatial"]
            ph_c = data["phash"]
        assert len(meta_c) == len(es_c) == len(eb_c) == len(sp_c) == len(ph_c), f"Chunk {ci} alignment mismatch!"
        all_meta.extend(meta_c)
        all_emb_sharp.append(es_c)
        all_emb_blur.append(eb_c)
        all_spatial.append(sp_c)
        all_phash.append(ph_c)
        all_skipped.extend(mj.get("skipped", []))

    final_emb_sharp = np.concatenate(all_emb_sharp, axis=0).astype(np.int8, copy=False)
    final_emb_blur = np.concatenate(all_emb_blur, axis=0).astype(np.int8, copy=False)
    final_spatial = np.concatenate(all_spatial, axis=0).astype(np.int8, copy=False)
    final_phash = np.concatenate(all_phash, axis=0).astype(np.uint8, copy=False)
    count = len(all_meta)

    assert final_emb_sharp.shape == (count, EMBED_DIM), f"Unexpected sharp shape {final_emb_sharp.shape}"
    assert final_emb_blur.shape == (count, EMBED_DIM), f"Unexpected blur shape {final_emb_blur.shape}"
    assert final_spatial.shape == (count, spatial_cfg.dim), f"Unexpected spatial shape {final_spatial.shape}"
    assert final_phash.shape == (count, PHASH_BYTES), f"Unexpected phash shape {final_phash.shape}"

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "cards-meta.json.gz"
    emb_path = out_dir / "embeddings-int8.bin.gz"
    emb_blur_path = out_dir / "embeddings-blur-int8.bin.gz"
    spatial_path = out_dir / "spatial-layout-int8.bin.gz"
    phash_path = out_dir / "phash-index.bin.gz"
    manifest_path = out_dir / "index-manifest.json"

    meta_bytes = json.dumps(all_meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sizes = {
        "meta": _atomic_write_gzip(meta_path, meta_bytes, compresslevel=9),
        "embeddings": _atomic_write_gzip(emb_path, final_emb_sharp.tobytes(), compresslevel=9),
        "embeddingsBlur": _atomic_write_gzip(emb_blur_path, final_emb_blur.tobytes(), compresslevel=9),
        "spatialLayout": _atomic_write_gzip(spatial_path, final_spatial.tobytes(), compresslevel=9),
        "phash": _atomic_write_gzip(phash_path, final_phash.tobytes(), compresslevel=9),
    }
    vision_mb = sum(sizes.values()) / (1024 * 1024)

    mean_sh_cos = tot_sh_sum / max(count, 1)
    mean_bl_cos = tot_bl_sum / max(count, 1)
    mean_sp_cos = tot_sp_sum / max(count, 1)

    manifest = {
        "version": INDEX_VERSION,
        "modelId": MODEL_ID,
        "onnxVariant": ONNX_VARIANT,
        "dim": EMBED_DIM,
        "patchTokenStart": PATCH_TOKEN_START,
        "count": count,
        "createdAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quantization": "int8_unit_norm_127",
        "quantScale": QUANT_SCALE,
        "phashBytesPerCard": PHASH_BYTES,
        "blurRecipe": get_blur_recipe_manifest(),
        "spatialConfig": spatial_cfg.to_manifest_dict(),
        "quantParity": {
            "sharpSelfCosMean": round(mean_sh_cos, 6),
            "sharpSelfCosMin": round(tot_sh_min, 6),
            "blurSelfCosMean": round(mean_bl_cos, 6),
            "blurSelfCosMin": round(tot_bl_min, 6),
            "spatialSelfCosMean": round(mean_sp_cos, 6),
            "spatialSelfCosMin": round(tot_sp_min, 6),
        },
        "files": {
            "meta": "data/cards-meta.json.gz",
            "embeddings": "data/embeddings-int8.bin.gz",
            "embeddingsBlur": "data/embeddings-blur-int8.bin.gz",
            "spatialLayout": "data/spatial-layout-int8.bin.gz",
            "phash": "data/phash-index.bin.gz",
        },
        "sizesBytes": sizes,
    }
    tmp_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    os.replace(tmp_manifest, manifest_path)

    if not keep_checkpoints and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        print(f"Cleaned up temporary checkpoints in {ckpt_dir}.", flush=True)

    total_sec = time.perf_counter() - t_start
    print(
        f"\nDONE in {total_sec / 60:.2f} min! Indexed {count} cards (skipped {len(all_skipped)}).\n"
        f"  cards-meta.json.gz:          {sizes['meta'] / 1024:.1f} KB\n"
        f"  embeddings-int8.bin.gz:      {sizes['embeddings'] / (1024 * 1024):.2f} MB (selfCos mean={mean_sh_cos:.5f}, min={tot_sh_min:.5f})\n"
        f"  embeddings-blur-int8.bin.gz: {sizes['embeddingsBlur'] / (1024 * 1024):.2f} MB (selfCos mean={mean_bl_cos:.5f}, min={tot_bl_min:.5f})\n"
        f"  spatial-layout-int8.bin.gz:  {sizes['spatialLayout'] / (1024 * 1024):.2f} MB (selfCos mean={mean_sp_cos:.5f}, min={tot_sp_min:.5f})\n"
        f"  phash-index.bin.gz:          {sizes['phash'] / 1024:.1f} KB\n"
        f"  TOTAL vision index files:    {vision_mb:.2f} MB",
        flush=True,
    )
    if all_skipped:
        print(f"  Skipped examples (up to 10): {all_skipped[:10]}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build Pokémon TCG V2 Multi-Domain visual index.")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--dl-workers", type=int, default=20)
    parser.add_argument("--ort-workers", type=int, default=8)
    parser.add_argument("--ort-intra", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--keep-checkpoints", action="store_true")
    args = parser.parse_args()

    build_index(
        out_dir=args.out_dir,
        chunk_size=args.chunk_size,
        dl_workers=args.dl_workers,
        ort_workers=args.ort_workers,
        ort_intra=args.ort_intra,
        batch_size=args.batch_size,
        limit=args.limit,
        keep_checkpoints=args.keep_checkpoints,
    )


if __name__ == "__main__":
    main()
