"""CardCorpus-inspired glare-masked Top-5 visual verifier for PokéVault Heavyweight V3.

Deterministic, zero-weight, 100% dual-parity mirror of `docs/js/card-verifier.js`.
Adapts the open-source `cardcorpus/pokemon-card-scanner` (Apache 2.0) verifier
specification (`max_prints=5, sigma_d=2.5, tau=0.3, min_mass=0.005, border=0.05,
glare=0.96, art_box=[0.07, 0.09, 0.93, 0.54]`) to resolve two classic Pokémon
card failure modes:

1. Different-artwork misses under glare/sleeves via glare-masked local gradient
   orientation & magnitude + Cauchy-reweighted illumination-normalized structure
   inside `artBox` and the card interior.
2. Identical-artwork reprint / promo collisions (Base Set vs Base Set 2 vs
   Legendary Collection vs Evolutions; BW/XY/SWSH/SV promos & reprints) via
   print-disambiguating bands (header/HP, middle/set-symbol, footer/collector
   number) plus CardCorpus-style pairwise soft-Cauchy discriminative masking.

Disk Safety (Onyx): Reference thumbnails are cached strictly in a tiny bounded
in-memory LRU cache (`cacheMaxEntries = 500`, ~31 MB max RAM). Zero disk writes.
"""

from __future__ import annotations

import io
import math
import re
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np
import requests
from PIL import Image, ImageOps
from requests.adapters import HTTPAdapter

# Shared CardCorpus-aligned verifier configuration (verbatim parity with docs/js/card-verifier.js)
VERIFIER_CONFIG: dict[str, Any] = {
    "maxPrints": 5,
    "workWidth": 122,
    "workHeight": 171,
    "sigmaD": 2.5,
    "tau": 0.3,
    "minMass": 0.005,
    "border": 0.05,
    "glare": 0.96,
    "artBox": [0.07, 0.09, 0.93, 0.54],
    "headerBox": [0.05, 0.03, 0.95, 0.14],
    "midBandBox": [0.05, 0.50, 0.95, 0.60],
    "midRightBox": [0.74, 0.50, 0.96, 0.60],
    "setSymbolBox": [0.81, 0.535, 0.925, 0.590],
    "footerBox": [0.05, 0.85, 0.95, 0.96],
    "footerLeftBox": [0.05, 0.86, 0.45, 0.96],
    "footerRightBox": [0.62, 0.86, 0.96, 0.96],
    "maxShift": 2,
    "fetchTimeoutMs": 2500,
    "cacheMaxEntries": 500,
    "sameArtworkMode": False,
    "artKeep": 0.25,
}

# Accept either camelCase or CardCorpus snake_case keys in caller config overrides
_SNAKE_TO_CAMEL: dict[str, str] = {
    "max_prints": "maxPrints",
    "work_width": "workWidth",
    "work_height": "workHeight",
    "sigma_d": "sigmaD",
    "min_mass": "minMass",
    "art_box": "artBox",
    "header_box": "headerBox",
    "mid_band_box": "midBandBox",
    "mid_right_box": "midRightBox",
    "set_symbol_box": "setSymbolBox",
    "footer_box": "footerBox",
    "footer_left_box": "footerLeftBox",
    "footer_right_box": "footerRightBox",
    "max_shift": "maxShift",
    "fetch_timeout_ms": "fetchTimeoutMs",
    "cache_max_entries": "cacheMaxEntries",
    "same_artwork_mode": "sameArtworkMode",
    "art_keep": "artKeep",
}

_SAME_ART_WORK_WIDTH = 160
_SAME_ART_WORK_HEIGHT = 224
_SAME_ART_MAX_SHIFT = 3
_SAME_ART_ART_KEEP = 0.18

_MICRO_OFFSETS: tuple[tuple[int, int], ...] = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
_DIRECT_IMAGE_EXT_RE = re.compile(r"\.(?:webp|png|jpe?g|avif)$", re.IGNORECASE)

# Bounded in-memory LRU cache of already-resampled (H, W, 3) uint8 RGB thumbnails
_REF_CACHE_LOCK = threading.Lock()
_REF_CACHE: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()

# Small cache of 1D deterministic sparse resample tables keyed by (src_n, dst_n)
_RESAMPLE_LOCK = threading.Lock()
_RESAMPLE_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

# Persistent keep-alive HTTP session (thread-safe urllib3 pool) + persistent worker pool
_HTTP_LOCK = threading.Lock()
_HTTP_SESSION: requests.Session | None = None
_FETCH_EXECUTOR: ThreadPoolExecutor | None = None


def _get_http_session() -> requests.Session:
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        with _HTTP_LOCK:
            if _HTTP_SESSION is None:
                sess = requests.Session()
                adapter = HTTPAdapter(pool_connections=10, pool_maxsize=10)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
                sess.headers.update({"User-Agent": "PokeVault-Verifier/3.0"})
                _HTTP_SESSION = sess
    return _HTTP_SESSION


def _get_fetch_executor() -> ThreadPoolExecutor:
    global _FETCH_EXECUTOR
    if _FETCH_EXECUTOR is None:
        with _HTTP_LOCK:
            if _FETCH_EXECUTOR is None:
                _FETCH_EXECUTOR = ThreadPoolExecutor(max_workers=5, thread_name_prefix="verifier-fetch")
    return _FETCH_EXECUTOR


def clear_verifier_cache() -> None:
    """Clear the bounded in-memory reference thumbnail LRU cache."""
    with _REF_CACHE_LOCK:
        _REF_CACHE.clear()


def _resolve_config(config: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(VERIFIER_CONFIG)
    explicit_w = False
    explicit_h = False
    explicit_shift = False
    explicit_art_keep = False
    if config:
        for k, v in config.items():
            canon = _SNAKE_TO_CAMEL.get(k, k)
            if canon in merged and v is not None:
                merged[canon] = v
                if canon == "workWidth":
                    explicit_w = True
                elif canon == "workHeight":
                    explicit_h = True
                elif canon == "maxShift":
                    explicit_shift = True
                elif canon == "artKeep":
                    explicit_art_keep = True
    if merged["sameArtworkMode"]:
        if not explicit_w:
            merged["workWidth"] = _SAME_ART_WORK_WIDTH
        if not explicit_h:
            merged["workHeight"] = _SAME_ART_WORK_HEIGHT
        if not explicit_shift:
            merged["maxShift"] = _SAME_ART_MAX_SHIFT
        if not explicit_art_keep:
            merged["artKeep"] = _SAME_ART_ART_KEEP
    return merged


def _js_round(x: float) -> int:
    """Half-up rounding matching JavaScript `Math.round(x)` for non-negative coordinates."""
    return int(math.floor(x + 0.5))


def _box_coords(box: list[float] | tuple[float, ...], w: int, h: int) -> tuple[int, int, int, int]:
    x0 = max(0, min(w - 1, _js_round(float(box[0]) * w)))
    y0 = max(0, min(h - 1, _js_round(float(box[1]) * h)))
    x1 = max(x0 + 1, min(w, _js_round(float(box[2]) * w)))
    y1 = max(y0 + 1, min(h, _js_round(float(box[3]) * h)))
    return x0, y0, x1, y1


def _build_1d_resample_table(src_n: int, dst_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact separable continuous box (area) downsampler / centered bilinear upsampler.

    Returns compact sparse tap arrays `(indices, weights)` of shape `(dst_n, max_taps)`,
    avoiding dense BLAS thread-pool overhead while matching JS tap sums bit-for-bit.
    """
    key = (src_n, dst_n)
    with _RESAMPLE_LOCK:
        cached = _RESAMPLE_CACHE.get(key)
        if cached is not None:
            return cached

    rows_idx: list[list[int]] = []
    rows_wt: list[list[float]] = []

    if src_n == dst_n:
        for i in range(dst_n):
            rows_idx.append([i])
            rows_wt.append([1.0])
    elif src_n > dst_n:
        scale = src_n / float(dst_n)
        for i in range(dst_n):
            f0 = i * scale
            f1 = (i + 1) * scale
            j0 = int(math.floor(f0))
            j1 = min(src_n - 1, int(math.ceil(f1)) - 1)
            idxs: list[int] = []
            wts: list[float] = []
            total = 0.0
            for j in range(j0, j1 + 1):
                ov = min(f1, float(j + 1)) - max(f0, float(j))
                if ov > 0.0:
                    idxs.append(j)
                    wts.append(ov)
                    total += ov
            inv = (1.0 / total) if total > 0.0 else 0.0
            rows_idx.append(idxs)
            rows_wt.append([w * inv for w in wts])
    else:
        scale = src_n / float(dst_n)
        for i in range(dst_n):
            pos = (i + 0.5) * scale - 0.5
            pos = max(0.0, min(float(src_n - 1), pos))
            j0 = int(math.floor(pos))
            j1 = min(src_n - 1, j0 + 1)
            frac = pos - j0
            if j0 == j1:
                rows_idx.append([j0])
                rows_wt.append([1.0])
            else:
                rows_idx.append([j0, j1])
                rows_wt.append([1.0 - frac, frac])

    max_taps = max(len(r) for r in rows_idx)
    idx_arr = np.zeros((dst_n, max_taps), dtype=np.int32)
    wt_arr = np.zeros((dst_n, max_taps), dtype=np.float32)
    for i in range(dst_n):
        k = len(rows_idx[i])
        idx_arr[i, :k] = rows_idx[i]
        wt_arr[i, :k] = rows_wt[i]

    table = (idx_arr, wt_arr)
    with _RESAMPLE_LOCK:
        if len(_RESAMPLE_CACHE) > 256:
            _RESAMPLE_CACHE.clear()
        _RESAMPLE_CACHE[key] = table
    return table


def _to_rgb_f32_premult_black(image_or_arr: Any) -> np.ndarray | None:
    """Convert PIL Image / ndarray / file-like to (H, W, 3) float32 RGB in [0, 255].

    Alpha channels (e.g. TCGdex rounded-corner RGBA WebPs) are composited over
    black (0, 0, 0) to match browser Canvas 2D getImageData() byte-for-byte.
    """
    if image_or_arr is None:
        return None
    if isinstance(image_or_arr, np.ndarray):
        arr = np.asarray(image_or_arr)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3 or arr.shape[2] < 3:
            return None
        f = arr.astype(np.float32, copy=False)
        if f.shape[2] == 4:
            alpha = f[:, :, 3:4] * np.float32(1.0 / 255.0)
            return (f[:, :, :3] * alpha).astype(np.float32)
        return f[:, :, :3].astype(np.float32, copy=False)

    if isinstance(image_or_arr, Image.Image):
        img = image_or_arr
    else:
        img = Image.open(image_or_arr)
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass

    has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    if has_alpha:
        rgba = np.asarray(img.convert("RGBA"), dtype=np.float32)
        alpha = rgba[:, :, 3:4] * np.float32(1.0 / 255.0)
        return (rgba[:, :, :3] * alpha).astype(np.float32)
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def _resample_rgb_f32(rgb_f32: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """Fast sparse-tap separable resample of (src_h, src_w, 3) -> (dst_h, dst_w, 3) float32."""
    src_h, src_w, _ = rgb_f32.shape
    if src_w == dst_w and src_h == dst_h:
        return rgb_f32.astype(np.float32, copy=False)

    if src_h != dst_h:
        iy, wy = _build_1d_resample_table(src_h, dst_h)
        tmp = np.zeros((dst_h, src_w, 3), dtype=np.float32)
        for t in range(iy.shape[1]):
            tmp += rgb_f32[iy[:, t]] * wy[:, t, None, None]
    else:
        tmp = rgb_f32

    if src_w != dst_w:
        ix, wx = _build_1d_resample_table(src_w, dst_w)
        out = np.zeros((dst_h, dst_w, 3), dtype=np.float32)
        for t in range(ix.shape[1]):
            out += tmp[:, ix[:, t], :] * wx[None, :, t, None]
    else:
        out = tmp
    return out


def _box_blur3_3ch_f32(arr3: np.ndarray) -> np.ndarray:
    """Batched separable [0.25, 0.5, 0.25] edge-padded 3x3 blur on (H, W, 3) float32."""
    p = np.pad(arr3, ((1, 1), (1, 1), (0, 0)), mode="edge")
    h = np.float32(0.25) * p[:, :-2, :] + np.float32(0.5) * p[:, 1:-1, :] + np.float32(0.25) * p[:, 2:, :]
    return (np.float32(0.25) * h[:-2, :, :] + np.float32(0.5) * h[1:-1, :, :] + np.float32(0.25) * h[2:, :, :])


def _glare_distance_weights(luma: np.ndarray, glare_thr: float, sigma_d: float) -> np.ndarray:
    """Exact truncated 2D Euclidean distance transform -> 1 - exp(-d^2 / (2 * sigma_d^2))."""
    mask = luma > glare_thr
    h, w = luma.shape
    if not np.any(mask):
        return np.ones((h, w), dtype=np.float32)

    r = max(1, int(math.ceil(4.0 * sigma_d)))
    big = float((r + 1) * (r + 1) * 4)

    dx2 = np.where(mask, 0.0, big).astype(np.float32)
    for d in range(1, r + 1):
        d2 = np.float32(d * d)
        dx2[:, d:] = np.minimum(dx2[:, d:], np.where(mask[:, :-d], d2, big))
        dx2[:, :-d] = np.minimum(dx2[:, :-d], np.where(mask[:, d:], d2, big))

    dist2 = dx2.copy()
    for d in range(1, r + 1):
        d2 = np.float32(d * d)
        dist2[d:, :] = np.minimum(dist2[d:, :], dx2[:-d, :] + d2)
        dist2[:-d, :] = np.minimum(dist2[:-d, :], dx2[d:, :] + d2)

    inv_2s2 = np.float32(1.0 / max(2.0 * sigma_d * sigma_d, 1e-6))
    max_d2 = float(r * r)
    return np.where(dist2 > max_d2, 1.0, 1.0 - np.exp(-dist2 * inv_2s2)).astype(np.float32)


def _compute_features(rgb_f32: np.ndarray) -> dict[str, np.ndarray]:
    """Compute Rec.601 luminance, high-pass local structure, Sobel gradients, and local chroma."""
    r = rgb_f32[:, :, 0]
    g = rgb_f32[:, :, 1]
    b = rgb_f32[:, :, 2]
    inv255 = np.float32(1.0 / 255.0)

    luma = (np.float32(0.299) * r + np.float32(0.587) * g + np.float32(0.114) * b) * inv255
    rg = (r - g) * inv255
    by = (np.float32(0.5) * (r + g) - b) * inv255

    # Batched 4-pass [0.25, 0.5, 0.25] local mean across (luma, rg, by)
    stack = np.stack((luma, rg, by), axis=-1)
    sm = stack
    for _ in range(4):
        sm = _box_blur3_3ch_f32(sm)
    hp = stack - sm

    # Edge-padded 3x3 Sobel scaled by 0.25
    p = np.pad(luma, ((1, 1), (1, 1)), mode="edge")
    gx = (
        -p[:-2, :-2]
        + p[:-2, 2:]
        - np.float32(2.0) * p[1:-1, :-2]
        + np.float32(2.0) * p[1:-1, 2:]
        - p[2:, :-2]
        + p[2:, 2:]
    ) * np.float32(0.25)
    gy = (
        -p[:-2, :-2]
        - np.float32(2.0) * p[:-2, 1:-1]
        - p[:-2, 2:]
        + p[2:, :-2]
        + np.float32(2.0) * p[2:, 1:-1]
        + p[2:, 2:]
    ) * np.float32(0.25)
    gmag = np.sqrt(gx * gx + gy * gy + np.float32(1e-12))

    return {
        "luma": np.ascontiguousarray(luma, dtype=np.float32),
        "l_loc": np.ascontiguousarray(hp[:, :, 0], dtype=np.float32),
        "gx": np.ascontiguousarray(gx, dtype=np.float32),
        "gy": np.ascontiguousarray(gy, dtype=np.float32),
        "gmag": np.ascontiguousarray(gmag, dtype=np.float32),
        "rg_loc": np.ascontiguousarray(hp[:, :, 1], dtype=np.float32),
        "by_loc": np.ascontiguousarray(hp[:, :, 2], dtype=np.float32),
    }


def _compute_metallic_chroma_sig(
    rgb_f32: np.ndarray, w_glare: np.ndarray | None
) -> dict[str, Any]:
    """Deterministic sRGB -> CIE Lab (D65) warm-gold vs cool-silver chromaticity signature.

    Evaluated on stride-2 non-glare pixels (10 < L* < 95) across interior [0.03..0.97] and outer
    metallic border ring [0.02..0.98] \\ [0.10..0.90] (exact float64 parity with JS).
    """
    sub_rgb = rgb_f32[::2, ::2]
    sub_wg = w_glare[::2, ::2] if w_glare is not None else None
    h, w, _ = sub_rgb.shape
    s = np.clip(sub_rgb.astype(np.float64) * (1.0 / 255.0), 0.0, 1.0)
    lin = np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4))
    X = (0.4124564 * lin[:, :, 0] + 0.3575761 * lin[:, :, 1] + 0.1804375 * lin[:, :, 2]) / 0.95047
    Y = 0.2126729 * lin[:, :, 0] + 0.7151522 * lin[:, :, 1] + 0.0721750 * lin[:, :, 2]
    Z = (0.0193339 * lin[:, :, 0] + 0.1191920 * lin[:, :, 1] + 0.9503041 * lin[:, :, 2]) / 1.08883

    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    inv116 = 1.0 / 116.0
    fx = np.where(X > eps, np.cbrt(X), (kap * X + 16.0) * inv116)
    fy = np.where(Y > eps, np.cbrt(Y), (kap * Y + 16.0) * inv116)
    fz = np.where(Z > eps, np.cbrt(Z), (kap * Z + 16.0) * inv116)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)

    non_glare = (L > 10.0) & (L < 95.0)
    if sub_wg is not None:
        wt = np.where(non_glare, sub_wg.astype(np.float64), 0.0)
    else:
        wt = np.where(non_glare, 1.0, 0.0)

    ix0, iy0, ix1, iy1 = _box_coords([0.03, 0.03, 0.97, 0.97], w, h)
    wi = wt[iy0:iy1, ix0:ix1]
    wsum = float(wi.sum())
    if wsum < 1e-4:
        return {"a": 0.0, "b": 0.0, "ba": 0.0, "bb": 0.0, "goldF": 0.0, "silvF": 0.0, "ok": False}

    ai = a[iy0:iy1, ix0:ix1]
    bi = b[iy0:iy1, ix0:ix1]
    Li = L[iy0:iy1, ix0:ix1]
    ma = float((wi * ai).sum()) / wsum
    mb = float((wi * bi).sum()) / wsum

    bx0, by0, bx1, by1 = _box_coords([0.02, 0.02, 0.98, 0.98], w, h)
    cx0, cy0, cx1, cy1 = _box_coords([0.10, 0.10, 0.90, 0.90], w, h)
    bmask = np.zeros((h, w), dtype=np.float64)
    bmask[by0:by1, bx0:bx1] = 1.0
    bmask[cy0:cy1, cx0:cx1] = 0.0
    wb = wt * bmask
    wbsum = float(wb.sum())
    if wbsum >= 1e-4:
        ba = float((wb * a).sum()) / wbsum
        bb = float((wb * b).sum()) / wbsum
    else:
        ba, bb = ma, mb

    gold_px = (bi > 26.0) & (ai > -10.0) & (ai < 34.0) & (bi > 1.15 * np.abs(ai))
    silv_px = (np.hypot(ai, bi) < 12.0) & (Li > 38.0)
    gold_f = float(wi[gold_px].sum()) / wsum
    silv_f = float(wi[silv_px].sum()) / wsum
    return {"a": ma, "b": mb, "ba": ba, "bb": bb, "goldF": gold_f, "silvF": silv_f, "ok": True}


def _standardize_global(feat: dict[str, np.ndarray], w: np.ndarray) -> dict[str, np.ndarray]:
    """Globally standardize local structure & Sobel maps over the interior mask."""
    wf = w.ravel()
    wsum = max(float(wf.sum()), 1e-6)
    l_loc = feat["l_loc"]
    ml = float(np.dot(wf, l_loc.ravel())) / wsum
    dl = l_loc - np.float32(ml)
    dl_r = dl.ravel()
    sl = math.sqrt(float(np.dot(wf, dl_r * dl_r)) / wsum + 1e-8)

    gx = feat["gx"]
    gy = feat["gy"]
    gmag = feat["gmag"]
    g2 = (gx * gx + gy * gy).ravel()
    g_rms = math.sqrt(float(np.dot(wf, g2)) / wsum + 1e-8)
    gm_r = gmag.ravel()
    gm_rms = math.sqrt(float(np.dot(wf, gm_r * gm_r)) / wsum + 1e-8)

    return {
        "l_loc": (dl * np.float32(1.0 / sl)),
        "gx": (gx * np.float32(1.0 / g_rms)),
        "gy": (gy * np.float32(1.0 / g_rms)),
        "gmag": (gmag * np.float32(1.0 / gm_rms)),
    }


def _shifted_slices(
    x0: int, y0: int, x1: int, y1: int, dx: int, dy: int, w: int, h: int
) -> tuple[tuple[slice, slice], tuple[slice, slice]]:
    """Aligned slices where ref_aligned[y, x] = ref[y - dy, x - dx]."""
    qx0 = max(x0, dx)
    qy0 = max(y0, dy)
    qx1 = min(x1, w + dx)
    qy1 = min(y1, h + dy)
    if qx1 <= qx0 or qy1 <= qy0:
        empty = (slice(0, 0), slice(0, 0))
        return empty, empty
    rx0, ry0, rx1, ry1 = qx0 - dx, qy0 - dy, qx1 - dx, qy1 - dy
    return (slice(qy0, qy1), slice(qx0, qx1)), (slice(ry0, ry1), slice(rx0, rx1))


def _shift_array_edge(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return arr
    h, w = arr.shape
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return np.ascontiguousarray(arr[np.ix_(ys, xs)])


def _weighted_ncc_pre(a: np.ndarray, b: np.ndarray, w: np.ndarray, wsum: float | None = None) -> float:
    ws = float(w.sum()) if wsum is None else wsum
    if ws < 1e-4:
        return 0.0
    wa = w * a
    ma = float(wa.sum()) / ws
    mb = float((w * b).sum()) / ws
    da = a - np.float32(ma)
    db = b - np.float32(mb)
    wda = w * da
    va = float((wda * da).sum())
    vb = float((w * db * db).sum())
    denom = math.sqrt(va * vb)
    if denom < 1e-8:
        return 0.0
    return max(-1.0, min(1.0, float((wda * db).sum()) / denom))


def _robust_cauchy_ncc(a: np.ndarray, b: np.ndarray, w: np.ndarray, tau: float, wsum: float) -> float:
    """Glare-masked + Cauchy-reweighted NCC (protects art/interior against foil sparkles)."""
    if wsum < 1e-4:
        return 0.0
    ma = float((w * a).sum()) / wsum
    mb = float((w * b).sum()) / wsum
    da = a - np.float32(ma)
    db = b - np.float32(mb)
    sa = math.sqrt(float((w * da * da).sum()) / wsum + 1e-8)
    sb = math.sqrt(float((w * db * db).sum()) / wsum + 1e-8)
    za = da * np.float32(1.0 / sa)
    zb = db * np.float32(1.0 / sb)
    err = (za - zb) * np.float32(1.0 / (3.0 * max(tau, 1e-4)))
    w_rob = w / (np.float32(1.0) + err * err)
    return _weighted_ncc_pre(za, zb, w_rob)


def _weighted_grad_orient_corr(
    gx_q: np.ndarray,
    gy_q: np.ndarray,
    gx_r: np.ndarray,
    gy_r: np.ndarray,
    w: np.ndarray,
) -> float:
    dot = float((w * (gx_q * gx_r + gy_q * gy_r)).sum())
    nq = float((w * (gx_q * gx_q + gy_q * gy_q)).sum())
    nr = float((w * (gx_r * gx_r + gy_r * gy_r)).sum())
    denom = math.sqrt(nq * nr)
    if denom < 1e-8:
        return 0.0
    return max(-1.0, min(1.0, dot / denom))


def _cauchy_residual_sim(
    qn: dict[str, np.ndarray],
    rn: dict[str, np.ndarray],
    w: np.ndarray,
    wsum: float,
    inv_t2: float,
) -> float:
    if wsum < 1e-5:
        return 0.5
    dl = qn["l_loc"] - rn["l_loc"]
    dgx = qn["gx"] - rn["gx"]
    dgy = qn["gy"] - rn["gy"]
    dm = qn["gmag"] - rn["gmag"]
    e2 = (
        np.float32(0.45) * (dl * dl)
        + np.float32(0.35) * (dgx * dgx + dgy * dgy)
        + np.float32(0.20) * (dm * dm)
    )
    sim = np.float32(1.0) / (np.float32(1.0) + e2 * np.float32(inv_t2))
    return float(np.dot(w.ravel(), sim.ravel())) / wsum


def _find_best_shift(
    qf: dict[str, np.ndarray],
    rf: dict[str, np.ndarray],
    wq: np.ndarray,
    wq_gx: np.ndarray,
    wq_gy: np.ndarray,
    wq_gq2: np.ndarray,
    wq_gm: np.ndarray,
    interior_box: list[float],
    max_shift: int,
) -> tuple[int, int]:
    """Search (dx, dy) in [-max_shift..+max_shift]^2 maximizing masked gradient alignment."""
    h, w = wq.shape
    x0, y0, x1, y1 = _box_coords(interior_box, w, h)
    rf_gx = rf["gx"]
    rf_gy = rf["gy"]
    rf_gr2 = rf_gx * rf_gx + rf_gy * rf_gy
    rf_gm = rf["gmag"]
    qf_gm = qf["gmag"]

    best_s = -2.0
    best_dx, best_dy = 0, 0
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            qs, rs = _shifted_slices(x0, y0, x1, y1, dx, dy, w, h)
            wz = wq[qs]
            wsum = float(wz.sum())
            if wsum < 1e-4:
                s = 0.0
            else:
                # Gradient orientation correlation using pre-weighted query maps
                dot = float((wq_gx[qs] * rf_gx[rs] + wq_gy[qs] * rf_gy[rs]).sum())
                nq = float(wq_gq2[qs].sum())
                nr = float((wz * rf_gr2[rs]).sum())
                den_g = math.sqrt(nq * nr)
                s_ori = max(-1.0, min(1.0, dot / den_g)) if den_g >= 1e-8 else 0.0

                # Gradient magnitude NCC
                a = qf_gm[qs]
                b = rf_gm[rs]
                ma = float(wq_gm[qs].sum()) / wsum
                mb = float((wz * b).sum()) / wsum
                da = a - np.float32(ma)
                db = b - np.float32(mb)
                wda = wz * da
                va = float((wda * da).sum())
                vb = float((wz * db * db).sum())
                den_m = math.sqrt(va * vb)
                s_mag = max(-1.0, min(1.0, float((wda * db).sum()) / den_m)) if den_m >= 1e-8 else 0.0

                s = 0.60 * s_ori + 0.40 * s_mag
            if s > best_s:
                best_s = s
                best_dx, best_dy = dx, dy
    return best_dx, best_dy


def _score_zone(
    qf: dict[str, np.ndarray],
    rf: dict[str, np.ndarray],
    wq: np.ndarray,
    box: list[float],
    dx: int,
    dy: int,
    tau: float,
    min_mass: float,
    use_cauchy: bool = True,
    use_chroma: bool = False,
    valid_area: float | None = None,
) -> tuple[float, float]:
    h, w = wq.shape
    x0, y0, x1, y1 = _box_coords(box, w, h)
    qs, rs = _shifted_slices(x0, y0, x1, y1, dx, dy, w, h)
    wz = wq[qs]
    area = max(1.0, float((y1 - y0) * (x1 - x0)) if valid_area is None else float(valid_area))
    wsum = float(wz.sum())
    mass = wsum / area
    if mass < min_mass:
        return 0.5, mass

    g_ori = _weighted_grad_orient_corr(qf["gx"][qs], qf["gy"][qs], rf["gx"][rs], rf["gy"][rs], wz)
    g_mag = _weighted_ncc_pre(qf["gmag"][qs], rf["gmag"][rs], wz, wsum)
    if use_cauchy:
        l_ncc = _robust_cauchy_ncc(qf["l_loc"][qs], rf["l_loc"][rs], wz, tau=tau, wsum=wsum)
    else:
        l_ncc = _weighted_ncc_pre(qf["l_loc"][qs], rf["l_loc"][rs], wz, wsum)

    if use_chroma:
        c_rg = _weighted_ncc_pre(qf["rg_loc"][qs], rf["rg_loc"][rs], wz, wsum)
        c_by = _weighted_ncc_pre(qf["by_loc"][qs], rf["by_loc"][rs], wz, wsum)
        raw = 0.35 * g_ori + 0.25 * g_mag + 0.28 * l_ncc + 0.06 * c_rg + 0.06 * c_by
    else:
        raw = 0.40 * g_ori + 0.25 * g_mag + 0.35 * l_ncc

    return max(0.0, min(1.0, 0.5 * (raw + 1.0))), mass


def _fetch_ref_thumbnail_rgb(
    cand: dict[str, Any],
    work_w: int,
    work_h: int,
    timeout_sec: float,
    cache_max: int,
) -> np.ndarray | None:
    image_base = str(cand.get("imageBase") or "").rstrip("/")
    if not image_base:
        return None
    cache_key = (image_base, work_w, work_h)
    with _REF_CACHE_LOCK:
        cached = _REF_CACHE.get(cache_key)
        if cached is not None:
            _REF_CACHE.move_to_end(cache_key)
            return cached.astype(np.float32)

    url = image_base if _DIRECT_IMAGE_EXT_RE.search(image_base) else f"{image_base}/low.webp"
    try:
        sess = _get_http_session()
        resp = sess.get(url, timeout=timeout_sec)
        if resp.status_code != 200 or not resp.content:
            return None
        with Image.open(io.BytesIO(resp.content)) as im:
            im.load()
            rgb_src = _to_rgb_f32_premult_black(im)
        if rgb_src is None:
            return None
        rgb_small = _resample_rgb_f32(rgb_src, work_w, work_h)
        # Store compact uint8 in bounded LRU (~62 KB per card, <= 31 MB total at 500 cap)
        thumb_u8 = np.clip(np.floor(rgb_small + 0.5), 0, 255).astype(np.uint8)
        with _REF_CACHE_LOCK:
            _REF_CACHE[cache_key] = thumb_u8
            _REF_CACHE.move_to_end(cache_key)
            while len(_REF_CACHE) > max(1, cache_max):
                _REF_CACHE.popitem(last=False)
        return thumb_u8.astype(np.float32)
    except Exception:
        return None


def _load_candidate_rgb(
    cand: dict[str, Any],
    ref_loader: Callable[[Any], Any] | dict[str, Any] | None,
    work_w: int,
    work_h: int,
    timeout_sec: float,
    cache_max: int,
) -> np.ndarray | None:
    if ref_loader is None:
        return _fetch_ref_thumbnail_rgb(cand, work_w, work_h, timeout_sec, cache_max)

    if isinstance(ref_loader, dict):
        cid = str(cand.get("id") or "")
        ibase = str(cand.get("imageBase") or "")
        raw = ref_loader.get(cid)
        if raw is None and ibase:
            raw = ref_loader.get(ibase)
        rgb_src = _to_rgb_f32_premult_black(raw)
        return _resample_rgb_f32(rgb_src, work_w, work_h) if rgb_src is not None else None

    try:
        raw = ref_loader(cand)
    except TypeError:
        raw = ref_loader(str(cand.get("imageBase") or ""))
    except Exception:
        return None
    if raw is None:
        return None
    rgb_src = _to_rgb_f32_premult_black(raw)
    return _resample_rgb_f32(rgb_src, work_w, work_h) if rgb_src is not None else None


def _neutral_entry(cid: str, valid_mass: float) -> dict[str, Any]:
    return {
        "id": cid,
        "score": 0.5,
        "artScore": 0.5,
        "bandScore": 0.5,
        "footerScore": 0.5,
        "validMass": round(float(valid_mass), 6),
        "alignmentShift": [0, 0],
        "ok": False,
    }


def verify_candidates(
    query_pil: Any,
    candidates: list[dict[str, Any]],
    ref_loader: Callable[[Any], Any] | dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    *,
    same_artwork_mode: bool | None = None,
    sameArtworkMode: bool | None = None,
    art_keep: float | None = None,
    artKeep: float | None = None,
    raw_query_pil: Any = None,
    rawQueryCanvas: Any = None,
) -> list[dict[str, Any]]:
    """Verify Top-K candidate cards against a canonical query crop using glare-masked structure.

    Args:
        query_pil: PIL Image (or RGB/RGBA ndarray / file path) of the canonical card crop.
            When `sameArtworkMode=True` and `query_pil.info["ocr_crop"]` is attached (e.g.
            490x684 hi-res warp), it is used automatically for sharper set symbols & footers.
        candidates: Ordered list of candidate dicts containing at least `id` and `imageBase`.
        ref_loader: Optional reference loader — either a callable `fn(cand) -> PIL.Image|None`
            (or `fn(image_base) -> PIL.Image|None`), a dict `{id_or_imageBase: PIL.Image}`, or
            `None` to use the thread-pooled, bounded in-memory cached `requests` fetcher for
            `cand["imageBase"] + "/low.webp"`.
        config: Optional dict overriding any keys in `VERIFIER_CONFIG` (camelCase or snake_case).
        same_artwork_mode / sameArtworkMode: Optional override enabling reprint-aware mode
            (default 160x224, holo-art masking, set-symbol presence contrast, worst-opponent margin).
        art_keep / artKeep: Optional override for holo-art masking threshold (default 0.18 in
            sameArtworkMode, 0.25 otherwise).
        raw_query_pil / rawQueryCanvas: Optional raw pre-white-balance (pre-`enhance`) canonical
            image used for warm-gold vs cool-silver CIE Lab metallic chromaticity comparison.
            Falls back to `query_pil.info["raw_crop"]` or `query_pil` when omitted.

    Returns:
        List of verification dicts in the exact same order as `candidates`:
        `{ id, score, artScore, bandScore, footerScore, validMass, alignmentShift, ok }`.
    """
    if not candidates:
        return []

    cfg_override = dict(config) if config else {}
    if same_artwork_mode is not None or sameArtworkMode is not None:
        if "sameArtworkMode" not in cfg_override and "same_artwork_mode" not in cfg_override:
            cfg_override["sameArtworkMode"] = bool(
                same_artwork_mode if same_artwork_mode is not None else sameArtworkMode
            )
    if art_keep is not None or artKeep is not None:
        if "artKeep" not in cfg_override and "art_keep" not in cfg_override:
            cfg_override["artKeep"] = float(art_keep if art_keep is not None else artKeep)

    cfg = _resolve_config(cfg_override)
    work_w = max(16, int(cfg["workWidth"]))
    work_h = max(16, int(cfg["workHeight"]))
    max_prints = max(1, int(cfg["maxPrints"]))
    sigma_d = float(cfg["sigmaD"])
    tau = float(cfg["tau"])
    min_mass = float(cfg["minMass"])
    border = float(cfg["border"])
    glare_thr = float(cfg["glare"])
    max_shift = max(0, int(cfg["maxShift"]))
    timeout_sec = max(0.2, float(cfg["fetchTimeoutMs"]) / 1000.0)
    cache_max = max(1, int(cfg["cacheMaxEntries"]))
    same_art = bool(cfg["sameArtworkMode"])
    art_keep_thr = float(cfg["artKeep"])

    art_box = list(cfg["artBox"])
    header_box = list(cfg["headerBox"])
    mid_band_box = list(cfg["midBandBox"])
    mid_right_box = list(cfg["midRightBox"])
    set_symbol_box = list(cfg["setSymbolBox"])
    footer_box = list(cfg["footerBox"])
    footer_left_box = list(cfg["footerLeftBox"])
    footer_right_box = list(cfg["footerRightBox"])
    interior_box = [border, border, 1.0 - border, 1.0 - border]

    q_src = None
    if same_art and isinstance(query_pil, Image.Image):
        ocr_crop = query_pil.info.get("ocr_crop")
        if ocr_crop is not None:
            cand_src = _to_rgb_f32_premult_black(ocr_crop)
            if cand_src is not None and cand_src.shape[0] >= 8 and cand_src.shape[1] >= 8:
                q_src = cand_src
    if q_src is None:
        q_src = _to_rgb_f32_premult_black(query_pil)
    if q_src is None or q_src.shape[0] < 8 or q_src.shape[1] < 8:
        return [_neutral_entry(str(c.get("id", "")), 0.0) for c in candidates]

    q_rgb = _resample_rgb_f32(q_src, work_w, work_h)
    qf = _compute_features(q_rgb)
    wq = _glare_distance_weights(qf["luma"], glare_thr, sigma_d)

    raw_in = raw_query_pil if raw_query_pil is not None else rawQueryCanvas
    if raw_in is None and isinstance(query_pil, Image.Image):
        raw_in = query_pil.info.get("raw_crop")
    q_raw_rgb = q_rgb
    if raw_in is not None:
        raw_src = _to_rgb_f32_premult_black(raw_in)
        if raw_src is not None and raw_src.shape[0] >= 8 and raw_src.shape[1] >= 8:
            q_raw_rgb = _resample_rgb_f32(raw_src, work_w, work_h)
    q_chroma_sig = _compute_metallic_chroma_sig(q_raw_rgb, wq)

    ix0, iy0, ix1, iy1 = _box_coords(interior_box, work_w, work_h)
    int_mask = np.zeros((work_h, work_w), dtype=np.float32)
    int_mask[iy0:iy1, ix0:ix1] = 1.0
    w_int = wq * int_mask
    valid_mass = float(wq[iy0:iy1, ix0:ix1].mean())

    if valid_mass < min_mass:
        return [_neutral_entry(str(c.get("id", "")), valid_mass) for c in candidates]

    ax0, ay0, ax1, ay1 = _box_coords(art_box, work_w, work_h)
    sx0, sy0, sx1, sy1 = _box_coords(set_symbol_box, work_w, work_h)
    non_art_mask: np.ndarray | None = None
    wq_non_art: np.ndarray | None = None
    non_art_int_area = 1.0
    q_bod_g = 1e-4
    if same_art:
        non_art_mask = np.ones((work_h, work_w), dtype=np.float32)
        non_art_mask[ay0:ay1, ax0:ax1] = 0.0
        wq_non_art = wq * non_art_mask
        non_art_int_area = float(max(1.0, float(non_art_mask[iy0:iy1, ix0:ix1].sum())))
        na_wsum = max(1e-4, float(wq_non_art[iy0:iy1, ix0:ix1].sum()))
        q_bod_g = max(1e-4, float((wq_non_art[iy0:iy1, ix0:ix1] * qf["gmag"][iy0:iy1, ix0:ix1]).sum()) / na_wsum)

    qn = _standardize_global(qf, w_int)
    # Pre-multiply query maps by glare weights once for fast shift search
    wq_gx = wq * qf["gx"]
    wq_gy = wq * qf["gy"]
    wq_gq2 = wq * (qf["gx"] * qf["gx"] + qf["gy"] * qf["gy"])
    wq_gm = wq * qf["gmag"]

    # Fetch / load top `max_prints` reference images (in parallel via persistent keep-alive pool)
    active_cands = candidates[:max_prints]
    if ref_loader is None and len(active_cands) > 1:
        pool = _get_fetch_executor()
        futs = [
            pool.submit(_fetch_ref_thumbnail_rgb, c, work_w, work_h, timeout_sec, cache_max)
            for c in active_cands
        ]
        ref_rgbs = [f.result() for f in futs]
    else:
        ref_rgbs = [
            _load_candidate_rgb(c, ref_loader, work_w, work_h, timeout_sec, cache_max)
            for c in active_cands
        ]

    norm_list: list[dict[str, np.ndarray] | None] = []
    shifts: list[tuple[int, int]] = []
    abs_scores: list[float] = []
    ref_chroma_sigs: list[dict[str, Any] | None] = []
    ref_sym_ratios: list[float | None] = []
    q_sym_ratios: list[float | None] = []
    results: list[dict[str, Any]] = []

    for i, cand in enumerate(candidates):
        cid = str(cand.get("id", ""))
        r_rgb = ref_rgbs[i] if i < len(ref_rgbs) else None
        if r_rgb is None:
            norm_list.append(None)
            shifts.append((0, 0))
            abs_scores.append(0.5)
            ref_chroma_sigs.append(None)
            ref_sym_ratios.append(None)
            q_sym_ratios.append(None)
            results.append(_neutral_entry(cid, valid_mass))
            continue

        rf = _compute_features(r_rgb)
        dx, dy = _find_best_shift(qf, rf, wq, wq_gx, wq_gy, wq_gq2, wq_gm, interior_box, max_shift)
        rn = _standardize_global(rf, int_mask)
        norm_list.append(rn)
        shifts.append((dx, dy))
        ref_chroma_sigs.append(_compute_metallic_chroma_sig(r_rgb, None))

        if same_art:
            assert non_art_mask is not None
            r_bod_g = max(
                1e-4,
                float((non_art_mask[iy0:iy1, ix0:ix1] * rf["gmag"][iy0:iy1, ix0:ix1]).sum()) / non_art_int_area,
            )
            r_sym_r = float(rf["gmag"][sy0:sy1, sx0:sx1].mean()) / r_bod_g
            qx0_s = max(0, min(work_w - 1, sx0 + dx))
            qy0_s = max(0, min(work_h - 1, sy0 + dy))
            qx1_s = max(qx0_s + 1, min(work_w, sx1 + dx))
            qy1_s = max(qy0_s + 1, min(work_h, sy1 + dy))
            qws = float(wq[qy0_s:qy1_s, qx0_s:qx1_s].sum())
            q_sym_r = (
                (float((wq[qy0_s:qy1_s, qx0_s:qx1_s] * qf["gmag"][qy0_s:qy1_s, qx0_s:qx1_s]).sum()) / qws) / q_bod_g
                if qws >= 10.0
                else None
            )
            ref_sym_ratios.append(r_sym_r)
            q_sym_ratios.append(q_sym_r)
        else:
            ref_sym_ratios.append(None)
            q_sym_ratios.append(None)

        art_s, _ = _score_zone(qf, rf, wq, art_box, dx, dy, tau, min_mass, use_cauchy=True, use_chroma=True)

        def _best_band(box: list[float]) -> float:
            best_v = -1.0
            for ddx, ddy in _MICRO_OFFSETS:
                v, _ = _score_zone(
                    qf, rf, wq, box, dx + ddx, dy + ddy, tau, min_mass, use_cauchy=False, use_chroma=False
                )
                if v > best_v:
                    best_v = v
            return best_v

        hdr_s = _best_band(header_box)
        mid_s = _best_band(mid_band_box)
        mid_r_s = _best_band(mid_right_box)
        band_s = 0.35 * hdr_s + 0.35 * mid_s + 0.30 * mid_r_s

        ftr_full = _best_band(footer_box)
        ftr_l = _best_band(footer_left_box)
        ftr_r = _best_band(footer_right_box)
        ftr_s = 0.40 * ftr_full + 0.30 * ftr_l + 0.30 * ftr_r

        if same_art:
            assert wq_non_art is not None
            non_art_int_s, _ = _score_zone(
                qf,
                rf,
                wq_non_art,
                interior_box,
                dx,
                dy,
                tau,
                min_mass,
                use_cauchy=True,
                use_chroma=True,
                valid_area=non_art_int_area,
            )
            abs_score = non_art_int_s
        else:
            int_s, _ = _score_zone(qf, rf, wq, interior_box, dx, dy, tau, min_mass, use_cauchy=True, use_chroma=True)
            abs_score = 0.36 * art_s + 0.24 * int_s + 0.20 * band_s + 0.20 * ftr_s
        abs_scores.append(abs_score)
        results.append(
            {
                "id": cid,
                "score": abs_score,
                "artScore": art_s,
                "bandScore": band_s,
                "footerScore": ftr_s,
                "validMass": valid_mass,
                "alignmentShift": [int(dx), int(dy)],
                "ok": True,
            }
        )

    # CardCorpus pairwise soft-Cauchy discriminative refinement over valid candidates
    valid_idxs = [i for i, r in enumerate(results) if r["ok"]]
    if len(valid_idxs) >= 2:
        bx0, by0, bx1, by1 = _box_coords([0.04, 0.03, 0.96, 0.96], work_w, work_h)
        band_mask = np.zeros((work_h, work_w), dtype=np.float32)
        band_mask[by0:by1, bx0:bx1] = 1.0
        base_w = wq * band_mask
        total_area = float(max(1, (by1 - by0) * (bx1 - bx0)))

        aligned: dict[int, dict[str, np.ndarray]] = {}
        for i in valid_idxs:
            rn = norm_list[i]
            assert rn is not None
            dx, dy = shifts[i]
            aligned[i] = {
                "l_loc": _shift_array_edge(rn["l_loc"], dx, dy),
                "gx": _shift_array_edge(rn["gx"], dx, dy),
                "gy": _shift_array_edge(rn["gy"], dx, dy),
                "gmag": _shift_array_edge(rn["gmag"], dx, dy),
            }

        q_micro: list[dict[str, np.ndarray]] = [
            {
                "l_loc": _shift_array_edge(qn["l_loc"], ddx, ddy),
                "gx": _shift_array_edge(qn["gx"], ddx, ddy),
                "gy": _shift_array_edge(qn["gy"], ddx, ddy),
                "gmag": _shift_array_edge(qn["gmag"], ddx, ddy),
            }
            for ddx, ddy in _MICRO_OFFSETS
        ]

        adv_sum = {i: 0.0 for i in valid_idxs}
        adv_min = {i: math.inf for i in valid_idxs}
        adv_cnt = {i: 0.0 for i in valid_idxs}
        tau_s = max(tau * 3.0, 1e-4)
        tau_s2 = np.float32(tau_s * tau_s)
        inv_t2 = 1.0 / max(tau_s * tau_s, 1e-6)

        for ap in range(len(valid_idxs)):
            i = valid_idxs[ap]
            for bp in range(ap + 1, len(valid_idxs)):
                j = valid_idxs[bp]
                ri = aligned[i]
                rj = aligned[j]
                dl = ri["l_loc"] - rj["l_loc"]
                dgx = ri["gx"] - rj["gx"]
                dgy = ri["gy"] - rj["gy"]
                dm = ri["gmag"] - rj["gmag"]
                d2 = (
                    np.float32(0.45) * (dl * dl)
                    + np.float32(0.35) * (dgx * dgx + dgy * dgy)
                    + np.float32(0.20) * (dm * dm)
                )

                soft_m = d2 / (d2 + tau_s2)
                w_ij = base_w * (soft_m * soft_m)

                # CardCorpus holo-art masking: zero out artBox when foil/art diffs dominate
                if same_art:
                    bw_art = base_w[ay0:ay1, ax0:ax1]
                    valid_art = bw_art > 0.0
                    n_art_valid = int(valid_art.sum())
                    if n_art_valid > 0:
                        diff_art = int((soft_m[ay0:ay1, ax0:ax1][valid_art] > 0.5).sum())
                        if (diff_art / float(n_art_valid)) >= art_keep_thr:
                            w_ij[ay0:ay1, ax0:ax1] = 0.0

                wsum_ij = float(w_ij.sum())
                has_sig = (wsum_ij / total_area) >= min_mass
                margin = 0.0
                if has_sig:
                    best_top = -1.0
                    c_si = 0.5
                    c_sj = 0.5
                    for qm in q_micro:
                        si = _cauchy_residual_sim(qm, ri, w_ij, wsum_ij, inv_t2)
                        sj = _cauchy_residual_sim(qm, rj, w_ij, wsum_ij, inv_t2)
                        top = si if si >= sj else sj
                        if top > best_top:
                            best_top = top
                            c_si = si
                            c_sj = sj
                    m_cauchy = (c_si - c_sj) * 2.0

                    si_l = _weighted_ncc_pre(qn["l_loc"], ri["l_loc"], w_ij, wsum_ij)
                    sj_l = _weighted_ncc_pre(qn["l_loc"], rj["l_loc"], w_ij, wsum_ij)
                    si_g = _weighted_grad_orient_corr(qn["gx"], qn["gy"], ri["gx"], ri["gy"], w_ij)
                    sj_g = _weighted_grad_orient_corr(qn["gx"], qn["gy"], rj["gx"], rj["gy"], w_ij)
                    m_ncc = 0.5 * (si_l + si_g) - 0.5 * (sj_l + sj_g)

                    margin = 0.55 * m_cauchy + 0.45 * m_ncc

                # WOTC/vintage set-symbol presence/absence contrast (sameArtworkMode)
                if same_art:
                    isr = ref_sym_ratios[i]
                    jsr = ref_sym_ratios[j]
                    qsr_i = q_sym_ratios[i]
                    qsr_j = q_sym_ratios[j]
                    if (
                        isr is not None
                        and jsr is not None
                        and qsr_i is not None
                        and qsr_j is not None
                        and abs(isr - jsr) >= 0.35
                    ):
                        diff_sr = isr - jsr
                        ramp = min(1.0, (abs(diff_sr) - 0.35) / 0.40 + 0.35)
                        proj_s = max(-1.0, min(1.0, 2.0 * (0.5 * (qsr_i + qsr_j) - 0.5 * (isr + jsr)) / diff_sr))
                        margin += 0.45 * ramp * proj_s
                        has_sig = True

                # Pre-WB Gold-vs-Silver CIE Lab metallic chromaticity comparison
                # Strictly gated on BOTH interior & outer-border reference chromaticity shift
                ci = ref_chroma_sigs[i]
                cj = ref_chroma_sigs[j]
                if q_chroma_sig["ok"] and ci is not None and cj is not None and ci["ok"] and cj["ok"]:
                    ref_db = abs(ci["b"] - cj["b"])
                    ref_dbb = abs(ci["bb"] - cj["bb"])
                    ref_dg = abs(ci["goldF"] - cj["goldF"])
                    min_gf = ci["goldF"] if ci["goldF"] <= cj["goldF"] else cj["goldF"]
                    if ref_db >= 16.0 and ref_dbb >= 14.0 and ref_dg >= 0.22 and min_gf <= 0.16:
                        cg = min(
                            1.0,
                            min((ref_db - 14.0) / 14.0, (ref_dbb - 12.0) / 14.0, (ref_dg - 0.18) / 0.22),
                        )
                        da_g = ci["a"] - cj["a"]
                        db_g = ci["b"] - cj["b"]
                        dn2_g = da_g * da_g + db_g * db_g
                        pg = (
                            max(
                                -1.2,
                                min(
                                    1.2,
                                    2.0
                                    * (
                                        (q_chroma_sig["a"] - 0.5 * (ci["a"] + cj["a"])) * da_g
                                        + (q_chroma_sig["b"] - 0.5 * (ci["b"] + cj["b"])) * db_g
                                    )
                                    / dn2_g,
                                ),
                            )
                            if dn2_g > 16.0
                            else 0.0
                        )
                        da_b = ci["ba"] - cj["ba"]
                        db_b = ci["bb"] - cj["bb"]
                        dn2_b = da_b * da_b + db_b * db_b
                        pb = (
                            max(
                                -1.2,
                                min(
                                    1.2,
                                    2.0
                                    * (
                                        (q_chroma_sig["ba"] - 0.5 * (ci["ba"] + cj["ba"])) * da_b
                                        + (q_chroma_sig["bb"] - 0.5 * (ci["bb"] + cj["bb"])) * db_b
                                    )
                                    / dn2_b,
                                ),
                            )
                            if dn2_b > 16.0
                            else 0.0
                        )
                        pgf = max(
                            -1.2,
                            min(
                                1.2,
                                2.0 * (q_chroma_sig["goldF"] - 0.5 * (ci["goldF"] + cj["goldF"])) / (ci["goldF"] - cj["goldF"]),
                            ),
                        )
                        m_ch = 0.40 * pg + 0.35 * pb + 0.25 * pgf
                        margin += 0.55 * cg * m_ch
                        has_sig = True

                if not has_sig:
                    continue

                adv_sum[i] += margin
                adv_sum[j] -= margin
                if margin < adv_min[i]:
                    adv_min[i] = margin
                if -margin < adv_min[j]:
                    adv_min[j] = -margin
                adv_cnt[i] += 1.0
                adv_cnt[j] += 1.0

        pair_weight = 0.26 if same_art else 0.28
        abs_weight = 1.0 - pair_weight
        for i in valid_idxs:
            if adv_cnt[i] > 0.0:
                agg_adv = adv_min[i] if same_art else (adv_sum[i] / adv_cnt[i])
                diff_score = 0.5 + 0.5 * math.tanh(agg_adv * 2.5)
                results[i]["score"] = max(0.0, min(1.0, abs_weight * abs_scores[i] + pair_weight * diff_score))

    for r in results:
        r["score"] = round(float(r["score"]), 6)
        r["artScore"] = round(float(r["artScore"]), 6)
        r["bandScore"] = round(float(r["bandScore"]), 6)
        r["footerScore"] = round(float(r["footerScore"]), 6)
        r["validMass"] = round(float(r["validMass"]), 6)
    return results
