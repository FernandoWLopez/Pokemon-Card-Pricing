"""Build the full English Pokémon TCG visual + perceptual hash index from TCGdex.

Streams low.webp images directly in RAM (never saves raw card images to disk),
computes 384-dim L2-normalized INT8 DINOv2-small CLS embeddings + 28-byte pHash/color
signatures, checkpoints every 1,000 cards to ml/.cache/build_ckpt/ for safe resume,
writes gzipped artifacts to docs/data/, and cleans up temporary checkpoints.

Usage:
    python -m ml.build_index
    python -m ml.build_index --limit 500   # quick test run (writes to custom out-dir if specified)
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
from huggingface_hub import hf_hub_download
from PIL import Image
from requests.adapters import HTTPAdapter

from ml.phash import PHASH_BYTES, compute_phash_bytes

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "ml" / ".cache"
MODEL_DIR = CACHE_DIR / "dinov2-small"
CKPT_DIR = CACHE_DIR / "build_ckpt"
DATA_DIR = ROOT_DIR / "docs" / "data"

MODEL_ID = "onnx-community/dinov2-small"
ONNX_VARIANT = "onnx/model_quantized.onnx"
EMBED_DIM = 384
QUANT_SCALE = 127.0

TCGDEX_SETS_URL = "https://api.tcgdex.net/v2/en/sets"
TCGDEX_CARDS_URL = "https://api.tcgdex.net/v2/en/cards"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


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


def make_http_session(pool_size: int = 32) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "PokemonCardScannerIndexBuilder/1.0 (+github-pages-pwa)"})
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
            # Fallback: extract setId from image URL https://assets.tcgdex.net/en/<serie>/<setId>/<localId>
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

    # Sort deterministically by card id so checkpoints stay aligned across runs
    tuples.sort(key=lambda row: row[0])
    print(f"Catalog ready: {len(tuples)} English cards with images across {len(sets_list)} sets.", flush=True)
    return tuples


def download_and_prep_one(
    session: requests.Session, meta_row: list, max_retries: int = 4
) -> tuple[bool, list, np.ndarray | None, np.ndarray | None, str | None]:
    """Download low.webp (fallback high.webp) in memory, compute pHash + DINOv2 tensor."""
    img_base = meta_row[6].rstrip("/")
    urls = (f"{img_base}/low.webp", f"{img_base}/high.webp")

    last_err = None
    for url in urls:
        for attempt in range(max_retries):
            try:
                resp = session.get(url, timeout=18)
                if resp.status_code == 200:
                    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    ph = compute_phash_bytes(img)
                    tensor = preprocess_for_dinov2(img)
                    return True, meta_row, ph, tensor, None
                if resp.status_code == 404:
                    last_err = f"404 {url}"
                    break  # Try fallback URL instead of retrying 404
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code} {url}"
                    time.sleep(0.5 * (2**attempt))
                    continue
                last_err = f"HTTP {resp.status_code} {url}"
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(0.4 * (2**attempt))

    return False, meta_row, None, None, last_err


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


def infer_batch_parallel(
    sessions: list[ort.InferenceSession],
    tensors: np.ndarray,
    batch_size: int = 8,
) -> np.ndarray:
    """Run parallel ORT inference over tensors (N, 3, 224, 224) -> int8 embeddings (N, 384)."""
    n = len(tensors)
    if n == 0:
        return np.empty((0, EMBED_DIM), dtype=np.int8)

    n_workers = len(sessions)
    slices = [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]

    def run_slice(args: tuple[int, tuple[int, int]]) -> tuple[int, int, np.ndarray]:
        idx, (start, end) = args
        sess = sessions[idx % n_workers]
        out = sess.run(None, {"pixel_values": tensors[start:end]})[0]  # (B, 257, 384)
        cls = out[:, 0, :]
        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        cls_unit = cls / norms
        q = np.clip(np.rint(cls_unit * QUANT_SCALE), -127, 127).astype(np.int8)
        return start, end, q

    emb = np.empty((n, EMBED_DIM), dtype=np.int8)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for start, end, q in ex.map(run_slice, enumerate(slices)):
            emb[start:end] = q
    return emb


def build_index(
    out_dir: Path = DATA_DIR,
    chunk_size: int = 1000,
    dl_workers: int = 20,
    ort_workers: int = 6,
    ort_intra: int = 2,
    batch_size: int = 8,
    limit: int | None = None,
    keep_checkpoints: bool = False,
) -> dict:
    t_start = time.perf_counter()
    model_path = ensure_onnx_model()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    catalog_ckpt = CKPT_DIR / "catalog.json"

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

    # Check which chunks remain to process
    pending_chunks = []
    for ci in range(num_chunks):
        ckpt_npz = CKPT_DIR / f"chunk_{ci:03d}.npz"
        ckpt_meta = CKPT_DIR / f"chunk_{ci:03d}.json"
        if limit is None and ckpt_npz.exists() and ckpt_meta.exists():
            continue
        pending_chunks.append(ci)

    print(
        f"Index build: {total_target} cards in {num_chunks} chunks of {chunk_size} "
        f"({len(pending_chunks)} pending, {num_chunks - len(pending_chunks)} cached).",
        flush=True,
    )

    if pending_chunks:
        print(f"Initializing {ort_workers} ORT sessions (intra={ort_intra}, batch={batch_size})...", flush=True)
        sessions = create_ort_sessions(model_path, n_workers=ort_workers, intra_threads=ort_intra)
        # Warmup each session
        dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
        for s in sessions:
            s.run(None, {"pixel_values": dummy})

        http_sess = make_http_session(pool_size=dl_workers + 8)
        dl_pool = ThreadPoolExecutor(max_workers=dl_workers)

        def fetch_chunk_async(chunk_idx: int):
            start = chunk_idx * chunk_size
            end = min(start + chunk_size, total_target)
            rows = catalog[start:end]
            futs = [dl_pool.submit(download_and_prep_one, http_sess, r) for r in rows]
            return chunk_idx, futs

        # Pipeline: start fetching pending_chunks[0], and while inferring chunk k, fetch chunk k+1
        next_fetch = fetch_chunk_async(pending_chunks[0])
        processed_cards = (num_chunks - len(pending_chunks)) * chunk_size
        skipped_total = 0

        for pos, ci in enumerate(pending_chunks):
            t_c0 = time.perf_counter()
            _, futs = next_fetch

            # Collect downloaded results for current chunk
            ok_meta: list[list] = []
            ok_phash: list[np.ndarray] = []
            ok_tensors: list[np.ndarray] = []
            chunk_skipped: list[dict] = []

            for fut in futs:
                ok, mrow, ph, ten, err = fut.result()
                if ok and ph is not None and ten is not None:
                    ok_meta.append(mrow)
                    ok_phash.append(ph)
                    ok_tensors.append(ten)
                else:
                    chunk_skipped.append({"id": mrow[0], "error": err})

            t_dl_done = time.perf_counter()

            # Launch download of NEXT chunk immediately while ORT runs on CURRENT chunk!
            if pos + 1 < len(pending_chunks):
                next_fetch = fetch_chunk_async(pending_chunks[pos + 1])

            if ok_tensors:
                tensor_batch = np.stack(ok_tensors, axis=0)
                emb_i8 = infer_batch_parallel(sessions, tensor_batch, batch_size=batch_size)
                phash_arr = np.stack(ok_phash, axis=0)
                del tensor_batch, ok_tensors
            else:
                emb_i8 = np.empty((0, EMBED_DIM), dtype=np.int8)
                phash_arr = np.empty((0, PHASH_BYTES), dtype=np.uint8)

            # Save checkpoint atomically
            tmp_npz = CKPT_DIR / f"chunk_{ci:03d}.tmp.npz"
            final_npz = CKPT_DIR / f"chunk_{ci:03d}.npz"
            tmp_meta = CKPT_DIR / f"chunk_{ci:03d}.tmp.json"
            final_meta = CKPT_DIR / f"chunk_{ci:03d}.json"

            np.savez(tmp_npz, emb=emb_i8, phash=phash_arr)
            os.replace(tmp_npz, final_npz)
            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump({"meta": ok_meta, "skipped": chunk_skipped}, f)
            os.replace(tmp_meta, final_meta)

            processed_cards += len(ok_meta)
            skipped_total += len(chunk_skipped)
            dt_chunk = time.perf_counter() - t_c0
            dt_inf = time.perf_counter() - t_dl_done
            elapsed_all = time.perf_counter() - t_start
            rate = (pos + 1) * chunk_size / max(elapsed_all, 1e-6)
            rem_chunks = len(pending_chunks) - (pos + 1)
            eta_min = (rem_chunks * chunk_size / max(rate, 1e-6)) / 60.0
            print(
                f"  [Chunk {ci + 1:02d}/{num_chunks}] ok={len(ok_meta)} skip={len(chunk_skipped)} "
                f"| chunk={dt_chunk:.1f}s (inf={dt_inf:.1f}s) | total_ok={processed_cards} "
                f"| elapsed={elapsed_all / 60:.1f}m | ETA={eta_min:.1f}m",
                flush=True,
            )

        dl_pool.shutdown(wait=True)
        http_sess.close()

    # Assemble final aligned files
    print("Assembling final gzipped index files...", flush=True)
    all_meta: list[list] = []
    all_emb: list[np.ndarray] = []
    all_phash: list[np.ndarray] = []
    all_skipped: list[dict] = []

    for ci in range(num_chunks):
        ckpt_npz = CKPT_DIR / f"chunk_{ci:03d}.npz"
        ckpt_meta = CKPT_DIR / f"chunk_{ci:03d}.json"
        with open(ckpt_meta, "r", encoding="utf-8") as f:
            mj = json.load(f)
        meta_c = mj["meta"]
        with np.load(ckpt_npz) as data:
            emb_c = data["emb"]
            ph_c = data["phash"]
        assert len(meta_c) == len(emb_c) == len(ph_c), f"Chunk {ci} alignment mismatch!"
        all_meta.extend(meta_c)
        all_emb.append(emb_c)
        all_phash.append(ph_c)
        all_skipped.extend(mj.get("skipped", []))

    final_emb = np.concatenate(all_emb, axis=0).astype(np.int8, copy=False)
    final_phash = np.concatenate(all_phash, axis=0).astype(np.uint8, copy=False)
    count = len(all_meta)
    assert final_emb.shape == (count, EMBED_DIM), f"Unexpected emb shape {final_emb.shape}"
    assert final_phash.shape == (count, PHASH_BYTES), f"Unexpected phash shape {final_phash.shape}"

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "cards-meta.json.gz"
    emb_path = out_dir / "embeddings-int8.bin.gz"
    phash_path = out_dir / "phash-index.bin.gz"
    manifest_path = out_dir / "index-manifest.json"

    meta_bytes = json.dumps(all_meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with gzip.open(meta_path, "wb", compresslevel=9) as f:
        f.write(meta_bytes)
    with gzip.open(emb_path, "wb", compresslevel=9) as f:
        f.write(final_emb.tobytes())
    with gzip.open(phash_path, "wb", compresslevel=9) as f:
        f.write(final_phash.tobytes())

    sizes = {
        "meta": meta_path.stat().st_size,
        "embeddings": emb_path.stat().st_size,
        "phash": phash_path.stat().st_size,
    }
    total_gz_mb = sum(sizes.values()) / (1024 * 1024)

    manifest = {
        "version": "1.0.0",
        "modelId": MODEL_ID,
        "onnxVariant": ONNX_VARIANT,
        "dim": EMBED_DIM,
        "count": count,
        "createdAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quantization": "int8_unit_norm_127",
        "quantScale": QUANT_SCALE,
        "phashBytesPerCard": PHASH_BYTES,
        "files": {
            "meta": "data/cards-meta.json.gz",
            "embeddings": "data/embeddings-int8.bin.gz",
            "phash": "data/phash-index.bin.gz",
        },
        "sizesBytes": sizes,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    if not keep_checkpoints and CKPT_DIR.exists():
        shutil.rmtree(CKPT_DIR, ignore_errors=True)
        print("Cleaned up temporary checkpoint files in ml/.cache/build_ckpt/.", flush=True)

    total_sec = time.perf_counter() - t_start
    print(
        f"\nDONE in {total_sec / 60:.2f} min! Indexed {count} cards (skipped {len(all_skipped)}).\n"
        f"  cards-meta.json.gz:     {sizes['meta'] / 1024:.1f} KB\n"
        f"  embeddings-int8.bin.gz: {sizes['embeddings'] / (1024 * 1024):.2f} MB\n"
        f"  phash-index.bin.gz:     {sizes['phash'] / 1024:.1f} KB\n"
        f"  TOTAL docs/data:        {total_gz_mb:.2f} MB",
        flush=True,
    )
    if all_skipped:
        print(f"  Skipped examples (up to 10): {all_skipped[:10]}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build Pokémon TCG visual + pHash index.")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--dl-workers", type=int, default=20)
    parser.add_argument("--ort-workers", type=int, default=6)
    parser.add_argument("--ort-intra", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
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
