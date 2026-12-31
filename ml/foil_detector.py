"""Zero-weight deterministic Pokémon card foil / holo / reverse-holo / metallic classifier.

Pure NumPy + Pillow implementation and 100% dual-parity mirror of
`docs/js/foil-detector.js`. Zero ML weights, zero external model files, zero
network calls, zero disk writes, and `< 3 ms` per card in both Python and Chrome JS.

Public API:
  - `classify_foil(raw_rgb_or_image, reference_rgb=None)`
  - `score_finish_compatibility(foil_result, finish_mask)`
  - Constants: `FRAME_W`, `FRAME_H`, `WORK_W`, `WORK_H`,
               `FINISH_NORMAL`, `FINISH_HOLOFOIL`, `FINISH_REVERSE_HOLOFOIL`,
               `FINISH_FIRST_EDITION`, `FINISH_PROMO`, `FINISH_FULL_ART_OR_ULTRA`

Physics signals (computed on a canonical 64x88 grid, exact 8:11 ratio of 600x825):
  1. Blown-out specular glare masking (`glareFraction`) & discrete Laplacian
     sharpness gate so heavy glare, extreme blur, and matte ambiguity abstain
     honestly as `'uncertain'` with low confidence.
  2. Omnidirectional 4-axis radius-2 bright spot prominence (`_spot4_r2`), which
     detects isolated 2D starlight/cosmos/etched foil micro-sparkles while
     mathematically rejecting black printed text, dark outlines, and 1D edges.
  3. CIE L*a*b* (D65) high-frequency chromatic micro-variation, 12-bin HSV hue
     Shannon entropy (rainbow diffraction dispersion), and O(N) 100-bin histogram
     luminance dynamic range across Art Box, Text Body (dark ink excluded), and
     Outer Border Ring.
  4. Dual-lobe metallic BRDF detection for warm Gold metallic foil (coexistence
     of gleaming bright gold highlights L*>=68 and burnished bronze shadows
     L*<=54 inside the card core, separating real gold foil from flat matte
     yellow Lightning cards and dark matte orange Fighting cards) and cool
     neutral Silver metallic foil (low saturation + high specular dynamic range).
  5. Optional reference-image comparison (`reference_rgb`) subtracting clean
     digital artwork baselines so pure physical foil excess drives classification.
"""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np
from PIL import Image

# Canonical Pokémon card reference dimensions (matching ml/marks.py & docs/js/card-marks.js)
FRAME_W = 600
FRAME_H = 825

# Fast canonical analysis grid (exact 8:11 aspect ratio of 600x825; 5,632 pixels)
WORK_W = 64
WORK_H = 88

# V5 Card finish bitmask flags (1 byte per card in docs/data/card-finishes.bin.gz)
FINISH_NORMAL = 1
FINISH_HOLOFOIL = 2
FINISH_REVERSE_HOLOFOIL = 4
FINISH_FIRST_EDITION = 8
FINISH_PROMO = 16
FINISH_FULL_ART_OR_ULTRA = 32

# Precomputed IEEE-754 float64 LUTs for exact bit-parity CIE L*a*b* (D65)
_FLAB_N = 4096
_FLAB_MAX = 1.05
_FLAB_SCALE = _FLAB_N / _FLAB_MAX
_FLAB_EPS = 0.008856451679035631  # (6/29)^3
_FLAB_KAPPA = 7.787037037037037   # (29/6)^2 / 3
_FLAB_OFF = 16.0 / 116.0

_SRGB_LUT = np.array(
    [
        (i / 255.0) / 12.92
        if (i / 255.0) <= 0.04045
        else (((i / 255.0) + 0.055) / 1.055) ** 2.4
        for i in range(256)
    ],
    dtype=np.float64,
)

_FLAB_LUT = np.array(
    [
        math.cbrt(i / _FLAB_SCALE)
        if (i / _FLAB_SCALE) > _FLAB_EPS
        else (_FLAB_KAPPA * (i / _FLAB_SCALE) + _FLAB_OFF)
        for i in range(_FLAB_N + 1)
    ],
    dtype=np.float64,
)

# Pre-scaled sRGB -> D65 XYZ/whitepoint -> FLAB index LUTs (zero per-pixel multiplies)
_XR_S = (0.43395303 * _SRGB_LUT) * _FLAB_SCALE
_XG_S = (0.37621908 * _SRGB_LUT) * _FLAB_SCALE
_XB_S = (0.18982789 * _SRGB_LUT) * _FLAB_SCALE
_YR_S = (0.21267290 * _SRGB_LUT) * _FLAB_SCALE
_YG_S = (0.71515220 * _SRGB_LUT) * _FLAB_SCALE
_YB_S = (0.07217500 * _SRGB_LUT) * _FLAB_SCALE
_ZR_S = (0.01775658 * _SRGB_LUT) * _FLAB_SCALE
_ZG_S = (0.10946796 * _SRGB_LUT) * _FLAB_SCALE
_ZB_S = (0.87277546 * _SRGB_LUT) * _FLAB_SCALE

_LOG_12 = math.log(12.0)

_I16_14 = np.int16(14)
_I16_17 = np.int16(17)
_I16_22 = np.int16(22)
_I16_28 = np.int16(28)
_I16_53 = np.int16(53)
_I16_60 = np.int16(60)
_I16_100 = np.int16(100)

_GRID_LOCK = threading.RLock()
_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _clamp01(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return float(x)


def _smoothstep(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    t = _clamp01((x - lo) / (hi - lo))
    return t * t * (3.0 - 2.0 * t)


def _js_round_scale(x: float, scale: float) -> float:
    """Half-up decimal rounding matching JavaScript `Math.round(x * scale) / scale`."""
    v = float(x) * scale
    r = math.floor(v + 0.5) / scale
    return 0.0 if r == 0.0 else r


def _round4(x: float) -> float:
    return _js_round_scale(x, 1e4)


def _round5(x: float) -> float:
    return _js_round_scale(x, 1e5)


def _round6(x: float) -> float:
    return _js_round_scale(x, 1e6)


def _round2(x: float) -> float:
    return _js_round_scale(x, 1e2)


def _neutral_result(used_ref: bool = False) -> dict[str, Any]:
    return {
        "isHoloLikelihood": 0.0,
        "isReverseLikelihood": 0.0,
        "goldMetallicScore": 0.0,
        "silverMetallicScore": 0.0,
        "predictedFinish": "uncertain",
        "confidence": 0.0,
        "glareFraction": 0.0,
        "diagnostics": {
            "artChromaStd": 0.0,
            "bodyChromaStd": 0.0,
            "artSpecRatio": 0.0,
            "bodySpecRatio": 0.0,
            "goldWarmExcess": 0.0,
            "artSparkle": 0.0,
            "bodySparkle": 0.0,
            "artRainbow": 0.0,
            "bodyRainbow": 0.0,
            "borderSpec": 0.0,
            "silverSheen": 0.0,
            "sharpness": 0.0,
            "usedReference": bool(used_ref),
        },
    }


def _select_source(src: Any) -> Any:
    """Upgrade to attached `ocr_crop` only if primary crop is smaller than `WORK_W`."""
    if src is None:
        return None
    info = getattr(src, "info", None)
    if isinstance(info, dict):
        ocr_crop = info.get("ocr_crop")
        if ocr_crop is not None:
            src_w = (
                src.size[0]
                if isinstance(src, Image.Image)
                else (src.shape[1] if isinstance(src, np.ndarray) and src.ndim >= 2 else 0)
            )
            ocr_w = (
                ocr_crop.size[0]
                if isinstance(ocr_crop, Image.Image)
                else (ocr_crop.shape[1] if isinstance(ocr_crop, np.ndarray) and ocr_crop.ndim >= 2 else 0)
            )
            if 0 < src_w < WORK_W and ocr_w > src_w:
                return ocr_crop
    return src


def _to_rgb_uint8(src: Any) -> np.ndarray | None:
    """Convert PIL Image, numpy ndarray, or ImageData-like dict to (H, W, 3) uint8 RGB."""
    src = _select_source(src)
    if src is None:
        return None

    if isinstance(src, Image.Image):
        rgb_im = src if src.mode == "RGB" else src.convert("RGB")
        arr = np.asarray(rgb_im, dtype=np.uint8)
        return arr if arr.ndim == 3 and arr.shape[0] >= 8 and arr.shape[1] >= 8 else None

    if isinstance(src, dict) and "data" in src and "width" in src and "height" in src:
        w = int(src["width"])
        h = int(src["height"])
        if w < 8 or h < 8:
            return None
        buf = np.asarray(src["data"])
        n = w * h
        if buf.size == n * 4:
            arr = buf.reshape((h, w, 4))[..., :3]
        elif buf.size == n * 3:
            arr = buf.reshape((h, w, 3))
        elif buf.size == n:
            g = buf.reshape((h, w))
            arr = np.stack((g, g, g), axis=-1)
        else:
            return None
        if arr.dtype != np.uint8:
            f = arr.astype(np.float64)
            if f.size > 0 and float(f.max()) <= 1.0:
                f = f * 255.0
            arr = np.clip(np.floor(f + 0.5), 0.0, 255.0).astype(np.uint8)
        return arr

    arr = np.asarray(src)
    if arr.ndim == 2:
        h, w = arr.shape
        if w < 8 or h < 8:
            return None
        if arr.dtype != np.uint8:
            f = arr.astype(np.float64)
            if f.size > 0 and float(f.max()) <= 1.0:
                f = f * 255.0
            arr = np.clip(np.floor(f + 0.5), 0.0, 255.0).astype(np.uint8)
        return np.stack((arr, arr, arr), axis=-1)

    if arr.ndim == 3 and arr.shape[2] >= 3:
        h, w = arr.shape[:2]
        if w < 8 or h < 8:
            return None
        rgb = arr[..., :3]
        if rgb.dtype != np.uint8:
            f = rgb.astype(np.float64)
            if f.size > 0 and float(f.max()) <= 1.0:
                f = f * 255.0
            rgb = np.clip(np.floor(f + 0.5), 0.0, 255.0).astype(np.uint8)
        return rgb

    return None


def _get_sample_grid(src_w: int, src_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic centered sampling coordinates onto WORK_W x WORK_H."""
    key = (src_w, src_h)
    with _GRID_LOCK:
        cached = _GRID_CACHE.get(key)
        if cached is not None:
            return cached
    sx = src_w / float(WORK_W)
    sy = src_h / float(WORK_H)
    xs = np.clip(np.floor((np.arange(WORK_W, dtype=np.float64) + 0.5) * sx).astype(np.intp), 0, src_w - 1)[None, :]
    ys = np.clip(np.floor((np.arange(WORK_H, dtype=np.float64) + 0.5) * sy).astype(np.intp), 0, src_h - 1)[:, None]
    val = (ys, xs)
    with _GRID_LOCK:
        if len(_GRID_CACHE) > 256:
            _GRID_CACHE.clear()
        _GRID_CACHE[key] = val
    return val


def _resample_work_u8(rgb: np.ndarray) -> np.ndarray:
    sh, sw = rgb.shape[:2]
    if sw == WORK_W and sh == WORK_H:
        return rgb
    ys, xs = _get_sample_grid(sw, sh)
    return rgb[ys, xs]


def _hist_q10_q95(vals: np.ndarray) -> tuple[float, float]:
    """O(N) 100-bin histogram (q10, q95) on CIE L* [0..100] (bit-exact with JS)."""
    n = vals.size
    if n == 0:
        return 0.0, 0.0
    # CIE L* is in [0.0, 100.0]; int32 truncation equals floor bit-for-bit
    idx = vals.ravel().astype(np.int32)
    idx[idx > 99] = 99
    hist = np.bincount(idx, minlength=100)
    t0 = 0.10 * n
    t1 = 0.95 * n
    acc = 0
    v0 = 99.5
    v1 = 99.5
    found0 = False
    for b, cnt in enumerate(hist.tolist()):
        acc += cnt
        if not found0 and acc >= t0:
            v0 = b + 0.5
            found0 = True
        if acc >= t1:
            v1 = b + 0.5
            break
    return v0, v1


def _var_flat(arr: np.ndarray) -> float:
    """Fast zero-BLAS population variance (ddof=0) matching JS two-pass float64."""
    v = arr.ravel()
    n = v.size
    if n == 0:
        return 0.0
    d = v - (float(v.sum()) / n)
    return float((d * d).sum()) / n


def _spot4_r2_inner(L: np.ndarray) -> np.ndarray:
    """Omnidirectional 4-axis radius-2 bright spot peak on valid interior [2:-2, 2:-2]."""
    h, w = L.shape
    c = L[2 : h - 2, 2 : w - 2]
    d = c - np.maximum(L[2 : h - 2, 0 : w - 4], L[2 : h - 2, 4:w])
    np.minimum(d, c - np.maximum(L[0 : h - 4, 2 : w - 2], L[4:h, 2 : w - 2]), out=d)
    np.minimum(d, c - np.maximum(L[0 : h - 4, 0 : w - 4], L[4:h, 4:w]), out=d)
    np.minimum(d, c - np.maximum(L[0 : h - 4, 4:w], L[4:h, 0 : w - 4]), out=d)
    np.maximum(d, 0.0, out=d)
    return d


def _hue_entropy_12(r8: np.ndarray, g8: np.ndarray, b8: np.ndarray, mask: np.ndarray) -> float:
    """Normalized 12-bin Hue Shannon entropy (0..1) on chromatic pixels."""
    cnt = int(np.count_nonzero(mask))
    if cnt < 16:
        return 0.0
    rr = r8[mask].astype(np.float64)
    gg = g8[mask].astype(np.float64)
    bb = b8[mask].astype(np.float64)
    mx = np.maximum(np.maximum(rr, gg), bb)
    mn = np.minimum(np.minimum(rr, gg), bb)
    df = mx - mn
    df[df < 1.0] = 1.0
    h = np.empty_like(rr)
    m_r = mx == rr
    m_g = (~m_r) & (mx == gg)
    m_b = (~m_r) & (~m_g)
    if np.any(m_r):
        h[m_r] = ((gg[m_r] - bb[m_r]) / df[m_r]) * 60.0
    if np.any(m_g):
        h[m_g] = ((bb[m_g] - rr[m_g]) / df[m_g]) * 60.0 + 120.0
    if np.any(m_b):
        h[m_b] = ((rr[m_b] - gg[m_b]) / df[m_b]) * 60.0 + 240.0
    h[h < 0.0] += 360.0
    bins = (h * (1.0 / 30.0)).astype(np.int32)
    bins[bins > 11] = 11
    hist = np.bincount(bins, minlength=12).tolist()
    ent = 0.0
    inv = 1.0 / float(cnt)
    for c in hist:
        if c > 0:
            p = c * inv
            ent -= p * math.log(p)
    return ent / _LOG_12


def _extract_region_features(u8: np.ndarray) -> dict[str, Any]:
    # Contiguous 5.6 KB L1-resident channel planes double downstream NumPy SIMD speed
    r8 = np.ascontiguousarray(u8[..., 0])
    g8 = np.ascontiguousarray(u8[..., 1])
    b8 = np.ascontiguousarray(u8[..., 2])

    # Pre-scaled sRGB -> XYZ -> FLAB index lookup (values strictly in [0.5, 3901.5] <= 4096)
    fx = _FLAB_LUT[(_XR_S[r8] + _XG_S[g8] + _XB_S[b8] + 0.5).astype(np.int32)]
    fy = _FLAB_LUT[(_YR_S[r8] + _YG_S[g8] + _YB_S[b8] + 0.5).astype(np.int32)]
    fz = _FLAB_LUT[(_ZR_S[r8] + _ZG_S[g8] + _ZB_S[b8] + 0.5).astype(np.int32)]

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)

    # Pure integer HSV bounds in int16 (max df*100 = 25500 < 32767)
    mx8 = np.maximum(np.maximum(r8, g8), b8)
    mn8 = np.minimum(np.minimum(r8, g8), b8)
    df100 = (mx8 - mn8).astype(np.int16) * _I16_100
    mx16 = mx8.astype(np.int16)

    # Blown-out specular white glare: (V > 0.93 & S < 0.14) OR (R>242 & G>242 & B>242)
    glare = ((mx8 >= 238) & (df100 < mx16 * _I16_14)) | ((r8 > 242) & (g8 > 242) & (b8 > 242))
    glare_any = bool(glare.any())
    if glare_any:
        glare_in_sum = int(np.count_nonzero(glare[3:85, 3:61]))
        glare_frac = glare_in_sum / 4756.0
    else:
        glare_in_sum = 0
        glare_frac = 0.0

    # Discrete 5-point Laplacian variance on interior L* for blur/defocus detection
    lap = L[2:84, 3:61] + L[4:86, 3:61] + L[3:85, 2:60] + L[3:85, 4:62] - 4.0 * L[3:85, 3:61]
    sharpness = _var_flat(lap)

    # Radius-2 isolated sparkle peaks on [2:86, 2:62] (offset by -2, -2 from L)
    spL_in = _spot4_r2_inner(L)

    # Canonical 64x88 Pokémon card layout boxes:
    #   Art Box:    y=[13..43), x=[6..58)
    #   Text Body:  y=[48..78), x=[6..58)
    art_L = L[13:43, 6:58]
    art_a = a[13:43, 6:58]
    art_b = b[13:43, 6:58]
    if glare_in_sum > 0:
        art_gl = glare[13:43, 6:58]
        art_v = (~art_gl) if art_gl.any() else None
    else:
        art_v = None
    art_cnt = int(np.count_nonzero(art_v)) if art_v is not None else 1560

    if art_cnt >= 20:
        ada = art_a - 0.25 * (a[12:42, 6:58] + a[14:44, 6:58] + a[13:43, 5:57] + a[13:43, 7:59])
        adb = art_b - 0.25 * (b[12:42, 6:58] + b[14:44, 6:58] + b[13:43, 5:57] + b[13:43, 7:59])
        art_ch_map = np.sqrt(ada * ada + adb * adb)
        art_sp_map = spL_in[11:41, 4:56]
        if art_v is None:
            aL = art_L
            aa = art_a
            ab = art_b
            asp = art_sp_map
            ach = art_ch_map
            art_cmask = (df100[13:43, 6:58] > mx16[13:43, 6:58] * _I16_22) & (mx8[13:43, 6:58] >= 56)
        else:
            aL = art_L[art_v]
            aa = art_a[art_v]
            ab = art_b[art_v]
            asp = art_sp_map[art_v]
            ach = art_ch_map[art_v]
            art_cmask = art_v & (df100[13:43, 6:58] > mx16[13:43, 6:58] * _I16_22) & (mx8[13:43, 6:58] >= 56)
        art_chroma_std = math.sqrt(_var_flat(aa) + _var_flat(ab))
        aq10, aq95 = _hist_q10_q95(aL)
        art_l_span = aq95 - aq10
        inv_art = 1.0 / art_cnt
        art_sparkle = np.count_nonzero((asp > 4.0) & (aL > 40.0)) * inv_art
        art_sparkle_hi = np.count_nonzero((asp > 7.0) & (aL > 48.0)) * inv_art
        art_chroma_glint = np.count_nonzero((ach > 4.0) & (aL > 42.0)) * inv_art
        art_chroma_hp = float(ach.sum()) * inv_art
        art_rainbow = _hue_entropy_12(r8[13:43, 6:58], g8[13:43, 6:58], b8[13:43, 6:58], art_cmask)
    else:
        art_chroma_std = 0.0
        art_l_span = 0.0
        art_sparkle = 0.0
        art_sparkle_hi = 0.0
        art_chroma_glint = 0.0
        art_chroma_hp = 0.0
        art_rainbow = 0.0

    body_L = L[48:78, 6:58]
    body_a = a[48:78, 6:58]
    body_b = b[48:78, 6:58]
    if glare_in_sum > 0:
        body_gl = glare[48:78, 6:58]
        body_g = (~body_gl) if body_gl.any() else None
    else:
        body_g = None
    body_g_cnt = int(np.count_nonzero(body_g)) if body_g is not None else 1560

    body_bg = (body_L > 34.0) if body_g is None else (body_g & (body_L > 34.0))
    body_bg_cnt = int(np.count_nonzero(body_bg))
    if body_bg_cnt < 30:
        body_bg = body_g
        body_bg_cnt = body_g_cnt

    if body_bg_cnt >= 20 and body_g_cnt >= 20:
        bda = body_a - 0.25 * (a[47:77, 6:58] + a[49:79, 6:58] + a[48:78, 5:57] + a[48:78, 7:59])
        bdb = body_b - 0.25 * (b[47:77, 6:58] + b[49:79, 6:58] + b[48:78, 5:57] + b[48:78, 7:59])
        body_ch_map = np.sqrt(bda * bda + bdb * bdb)
        body_sp_map = spL_in[46:76, 4:56]
        bgx = L[48:78, 7:59] - L[48:78, 5:57]
        bgy = L[49:79, 6:58] - L[47:77, 6:58]
        body_gr_map = 0.5 * np.sqrt(bgx * bgx + bgy * bgy)

        if body_bg is None:
            bL = body_L
            ba = body_a
            bb = body_b
            bch = body_ch_map
            body_cmask = (df100[48:78, 6:58] > mx16[48:78, 6:58] * _I16_22) & (mx8[48:78, 6:58] >= 56)
        else:
            bL = body_L[body_bg]
            ba = body_a[body_bg]
            bb = body_b[body_bg]
            bch = body_ch_map[body_bg]
            body_cmask = body_bg & (df100[48:78, 6:58] > mx16[48:78, 6:58] * _I16_22) & (mx8[48:78, 6:58] >= 56)

        inv_bg = 1.0 / body_g_cnt
        if body_g is None:
            body_sparkle = np.count_nonzero(body_sp_map > 3.5) * inv_bg
            body_gradL = float(body_gr_map.sum()) * inv_bg
        else:
            body_sparkle = np.count_nonzero(body_sp_map[body_g] > 3.5) * inv_bg
            body_gradL = float(body_gr_map[body_g].sum()) * inv_bg

        body_chroma_std = math.sqrt(_var_flat(ba) + _var_flat(bb))
        bq10, bq95 = _hist_q10_q95(bL)
        body_l_span = bq95 - bq10
        body_chroma_hp = float(bch.sum()) / body_bg_cnt
        body_rainbow = _hue_entropy_12(r8[48:78, 6:58], g8[48:78, 6:58], b8[48:78, 6:58], body_cmask)
    else:
        body_chroma_std = 0.0
        body_l_span = 0.0
        body_sparkle = 0.0
        body_gradL = 0.0
        body_chroma_hp = 0.0
        body_rainbow = 0.0

    # Outer Border Ring: top [2:5, 5:59], bot [83:86, 5:59], lft [5:83, 2:5], rgt [5:83, 59:62]
    if not glare_any:
        bord_L = np.concatenate(
            (L[2:5, 5:59].ravel(), L[83:86, 5:59].ravel(), L[5:83, 2:5].ravel(), L[5:83, 59:62].ravel())
        )
        bd10, bd95 = _hist_q10_q95(bord_L)
        border_spec = bd95 - bd10
        bord_spk_cnt = (
            np.count_nonzero(spL_in[0:3, 3:57] > 3.5)
            + np.count_nonzero(spL_in[81:84, 3:57] > 3.5)
            + np.count_nonzero(spL_in[3:81, 0:3] > 3.5)
            + np.count_nonzero(spL_in[3:81, 57:60] > 3.5)
        )
        border_sparkle = bord_spk_cnt / 792.0
    else:
        b_top = ~glare[2:5, 5:59]
        b_bot = ~glare[83:86, 5:59]
        b_lft = ~glare[5:83, 2:5]
        b_rgt = ~glare[5:83, 59:62]
        bord_L = np.concatenate(
            (L[2:5, 5:59][b_top], L[83:86, 5:59][b_bot], L[5:83, 2:5][b_lft], L[5:83, 59:62][b_rgt])
        )
        if bord_L.size >= 16:
            bd10, bd95 = _hist_q10_q95(bord_L)
            border_spec = bd95 - bd10
            bord_spk_cnt = (
                np.count_nonzero(spL_in[0:3, 3:57][b_top] > 3.5)
                + np.count_nonzero(spL_in[81:84, 3:57][b_bot] > 3.5)
                + np.count_nonzero(spL_in[3:81, 0:3][b_lft] > 3.5)
                + np.count_nonzero(spL_in[3:81, 57:60][b_rgt] > 3.5)
            )
            border_sparkle = bord_spk_cnt / float(bord_L.size)
        else:
            border_spec = 16.0
            border_sparkle = 0.0

    return {
        "L": L,
        "a": a,
        "b": b,
        "df100": df100,
        "mx16": mx16,
        "r8": r8,
        "g8": g8,
        "b8": b8,
        "glare": glare,
        "glare_in_sum": glare_in_sum,
        "glare_frac": glare_frac,
        "sharpness": sharpness,
        "art_chroma_std": art_chroma_std,
        "art_l_span": art_l_span,
        "art_sparkle": art_sparkle,
        "art_sparkle_hi": art_sparkle_hi,
        "art_chroma_glint": art_chroma_glint,
        "art_chroma_hp": art_chroma_hp,
        "art_rainbow": art_rainbow,
        "body_chroma_std": body_chroma_std,
        "body_l_span": body_l_span,
        "body_sparkle": body_sparkle,
        "body_gradL": body_gradL,
        "body_chroma_hp": body_chroma_hp,
        "body_rainbow": body_rainbow,
        "border_spec": border_spec,
        "border_sparkle": border_sparkle,
    }


def classify_foil(raw_rgb_or_image: Any, reference_rgb: Any = None) -> dict[str, Any]:
    """Classify foil/holo/reverse-holo/metallic finish on a straightened card image.

    100% deterministic zero-weight mirror of `docs/js/foil-detector.js` `classifyFoil()`.
    """
    rgb = _to_rgb_uint8(raw_rgb_or_image)
    ref_arr = _to_rgb_uint8(reference_rgb) if reference_rgb is not None else None
    used_ref = ref_arr is not None
    if rgb is None:
        return _neutral_result(used_ref=used_ref)

    u8 = _resample_work_u8(rgb)
    m = _extract_region_features(u8)

    L = m["L"]
    a = m["a"]
    b = m["b"]
    df100 = m["df100"]
    mx16 = m["mx16"]
    r8 = m["r8"]
    g8 = m["g8"]
    b8 = m["b8"]
    glare = m["glare"]
    glare_in_sum = m["glare_in_sum"]

    art_spec_ratio = m["art_l_span"] / max(8.0, m["border_spec"])
    body_spec_ratio = m["body_l_span"] / max(8.0, m["art_l_span"])

    # 1. Warm Gold Metallic BRDF (inner core [9:79, 7:57] excludes WOTC matte yellow border)
    Lc = L[9:79, 7:57]
    ac = a[9:79, 7:57]
    bc = b[9:79, 7:57]
    rc = r8[9:79, 7:57]
    gc = g8[9:79, 7:57]
    bvc = b8[9:79, 7:57]
    core_gl = glare[9:79, 7:57]
    core_has_glare = glare_in_sum > 0 and bool(core_gl.any())
    core_cnt = int(core_gl.size - int(core_gl.sum())) if core_has_glare else core_gl.size

    # Early prefilter avoids full-grid int32 math on non-yellow cards
    g_pre = (bc >= 22.0) & (rc >= gc) & (gc >= bvc) & (rc > bvc)
    if core_has_glare:
        g_pre &= ~core_gl
    cg_frac = 0.0
    cg_bright = 0.0
    cg_bronze = 0.0
    cg_span = 0.0
    mean_ga = 0.0
    gold_warm_excess = 0.0
    if int(np.count_nonzero(g_pre)) >= 16 and core_cnt > 0:
        r_p = rc[g_pre].astype(np.int16)
        g_p = gc[g_pre].astype(np.int16)
        b_p = bvc[g_pre].astype(np.int16)
        dg_p = g_p - b_p
        dr_p = r_p - b_p
        L_p = Lc[g_pre]
        a_p = ac[g_pre]
        b_p_lab = bc[g_pre]
        df100_p = df100[9:79, 7:57][g_pre]
        mx16_p = mx16[9:79, 7:57][g_pre]
        # Hue in [28°, 53°] without float division: 60*(g-b) in [28*(r-b), 53*(r-b)]
        ok = (
            (_I16_60 * dg_p >= _I16_28 * dr_p)
            & (_I16_60 * dg_p <= _I16_53 * dr_p)
            & (df100_p >= mx16_p * _I16_22)
            & (L_p >= 26.0)
            & (L_p <= 95.0)
            & ((a_p >= 1.5) | ((L_p >= 66.0) & (a_p >= -3.0)))
        )
        cg_cnt = int(np.count_nonzero(ok))
        if cg_cnt >= 16:
            cgL = L_p[ok]
            cga = a_p[ok]
            cgb = b_p_lab[ok]
            cg_frac = cg_cnt / float(core_cnt)
            cg_bright = np.count_nonzero(cgL >= 68.0) / float(core_cnt)
            cg_bronze = np.count_nonzero((cgL >= 26.0) & (cgL <= 54.0)) / float(core_cnt)
            cq10, cq95 = _hist_q10_q95(cgL)
            cg_span = cq95 - cq10
            mean_ga = float(cga.sum()) / cg_cnt
            gold_warm_excess = (
                float((np.maximum(0.0, cga + 1.0) * np.maximum(0.0, cgb - 20.0)).sum())
                / (500.0 * cg_cnt)
                * cg_frac
            )

    dual_lobe_g = min(cg_bright, cg_bronze)
    warm_gate = _smoothstep(mean_ga, 0.5, 4.5)
    gold_metallic = _clamp01(
        _smoothstep(cg_frac, 0.12, 0.34)
        * _smoothstep(cg_span, 22.0, 38.0)
        * (0.35 + 0.65 * warm_gate)
        * (
            0.65 * _smoothstep(dual_lobe_g, 0.025, 0.095)
            + 0.35 * _smoothstep(cg_bright, 0.04, 0.16) * _smoothstep(m["border_spec"], 24.0, 44.0)
        )
    )

    # 2. Cool/Neutral Silver Metallic BRDF on card interior [3:85, 3:61]
    Li = L[3:85, 3:61]
    ai = a[3:85, 3:61]
    bi = b[3:85, 3:61]
    iv_cnt = 4756 - glare_in_sum
    s_pre = (df100[3:85, 3:61] <= mx16[3:85, 3:61] * _I16_17) & (bi <= 7.0)
    if glare_in_sum > 0:
        s_pre &= ~glare[3:85, 3:61]
    silv_frac = 0.0
    silv_span = 0.0
    silv_bright = 0.0
    silv_dark = 0.0
    silv_gradL = 0.0
    if int(np.count_nonzero(s_pre)) >= 25 and iv_cnt > 0:
        a_sp = ai[s_pre]
        b_sp = bi[s_pre]
        L_sp = Li[s_pre]
        sok = (a_sp * a_sp + b_sp * b_sp <= 196.0) & (L_sp >= 22.0) & (L_sp <= 93.0)
        s_cnt = int(np.count_nonzero(sok))
        if s_cnt >= 25:
            sL = L_sp[sok]
            silv_frac = s_cnt / float(iv_cnt)
            sq10, sq95 = _hist_q10_q95(sL)
            silv_span = sq95 - sq10
            silv_bright = np.count_nonzero(sL >= 65.0) / float(s_cnt)
            silv_dark = np.count_nonzero(sL <= 46.0) / float(s_cnt)
            sgx = (L[3:85, 4:62] - L[3:85, 2:60])[s_pre][sok]
            sgy = (L[4:86, 3:61] - L[2:84, 3:61])[s_pre][sok]
            silv_gradL = float((0.5 * np.sqrt(sgx * sgx + sgy * sgy)).sum()) / s_cnt

    silver_sheen = (
        0.50 * _smoothstep(min(silv_bright, silv_dark), 0.06, 0.26)
        + 0.30 * _smoothstep(silv_bright, 0.12, 0.42)
        + 0.20 * _smoothstep(silv_gradL, 3.0, 8.0)
    )
    silver_metallic = _clamp01(
        _smoothstep(silv_frac, 0.20, 0.52)
        * _smoothstep(silv_span, 24.0, 46.0)
        * silver_sheen
        * (1.0 - 0.85 * gold_metallic)
    )

    # 3. Body & Art Foil Signals
    b_spk = _smoothstep(m["body_sparkle"], 0.0040, 0.021)
    b_grd = _smoothstep(m["body_gradL"], 4.6, 8.4)
    b_cst = _smoothstep(m["body_chroma_std"], 9.2, 19.0)
    b_spn = _smoothstep(m["body_l_span"], 20.5, 39.0)
    b_chp = _smoothstep(m["body_chroma_hp"], 1.5, 3.8)
    b_rbw = _smoothstep(m["body_rainbow"], 0.24, 0.56)
    bd_sh = max(
        _smoothstep(m["border_spec"], 36.0, 66.0),
        _smoothstep(m["border_sparkle"], 0.006, 0.024),
    )

    body_foil = (
        0.29 * b_spk
        + 0.21 * b_grd
        + 0.16 * b_cst
        + 0.15 * b_spn
        + 0.07 * b_chp
        + 0.07 * b_rbw
        + 0.05 * bd_sh
    )

    a_spk = _smoothstep(m["art_sparkle"], 0.0105, 0.027)
    a_spkh = _smoothstep(m["art_sparkle_hi"], 0.0032, 0.011)
    a_cgl = _smoothstep(m["art_chroma_glint"], 0.10, 0.34)
    a_rbw = _smoothstep(m["art_rainbow"], 0.36, 0.78)
    a_spec = _smoothstep(art_spec_ratio, 1.20, 2.60)
    art_foil = 0.37 * a_spk + 0.23 * a_spkh + 0.14 * a_cgl + 0.14 * a_rbw + 0.12 * a_spec

    # Optional clean-reference foil excess comparison
    if used_ref and ref_arr is not None:
        u8_ref = _resample_work_u8(ref_arr)
        mr = _extract_region_features(u8_ref)
        ex_a_spk = max(0.0, m["art_sparkle"] - 0.80 * mr["art_sparkle"])
        ex_a_spkh = max(0.0, m["art_sparkle_hi"] - 0.80 * mr["art_sparkle_hi"])
        ex_a_span = max(0.0, m["art_l_span"] - 0.85 * mr["art_l_span"])
        ex_a_chp = max(0.0, m["art_chroma_hp"] - 0.85 * mr["art_chroma_hp"])
        art_ref_foil = (
            0.38 * _smoothstep(ex_a_spk, 0.004, 0.019)
            + 0.24 * _smoothstep(ex_a_spkh, 0.0015, 0.0085)
            + 0.20 * _smoothstep(ex_a_span, 5.0, 22.0)
            + 0.18 * _smoothstep(ex_a_chp, 0.5, 2.4)
        )
        ex_b_spk = max(0.0, m["body_sparkle"] - 0.80 * mr["body_sparkle"])
        ex_b_span = max(0.0, m["body_l_span"] - 0.85 * mr["body_l_span"])
        ex_b_cst = max(0.0, m["body_chroma_std"] - 0.85 * mr["body_chroma_std"])
        ex_b_grd = max(0.0, m["body_gradL"] - 0.85 * mr["body_gradL"])
        body_ref_foil = (
            0.35 * _smoothstep(ex_b_spk, 0.003, 0.018)
            + 0.25 * _smoothstep(ex_b_span, 5.0, 22.0)
            + 0.25 * _smoothstep(ex_b_cst, 2.5, 11.0)
            + 0.15 * _smoothstep(ex_b_grd, 1.0, 4.5)
        )
        art_foil = 0.30 * art_foil + 0.70 * art_ref_foil
        body_foil = 0.30 * body_foil + 0.70 * body_ref_foil

    # Art-box holo corroboration against dead-flat matte painted artwork dots
    glare_cue = _smoothstep(m["glare_frac"], 0.003, 0.025) * (1.0 - _smoothstep(m["glare_frac"], 0.12, 0.25))
    if used_ref:
        art_corr = 1.0
    else:
        art_corr = 0.44 + 0.56 * max(
            body_foil,
            0.65 * _smoothstep(m["body_gradL"], 4.2, 6.8)
            + 0.35 * _smoothstep(m["body_chroma_std"], 8.0, 13.5),
            glare_cue,
        )
    art_holo_branch = art_foil * art_corr

    # Reverse holo dominance: body specular + chromatic sheen clearly exceeding art box
    body_over_art_spn = _smoothstep(body_spec_ratio, 0.94, 1.32)
    body_over_art_c = _smoothstep(m["body_chroma_std"] / max(8.0, m["art_chroma_std"]), 0.92, 1.30)
    body_over_art_spk = _smoothstep(m["body_sparkle"] - 1.35 * m["art_sparkle"], 0.004, 0.026)
    rev_dom = max(body_over_art_spn, body_over_art_c, body_over_art_spk)
    full_art_guard = _smoothstep(m["art_sparkle"], 0.016, 0.030) * (
        1.0 - _smoothstep(body_spec_ratio, 0.94, 1.20)
    )

    is_reverse = _clamp01(
        body_foil
        * (0.20 + 0.80 * rev_dom)
        * (1.0 - 0.55 * full_art_guard)
        * (1.0 - 0.85 * gold_metallic)
    )

    rev_damp = 1.0 - 0.52 * rev_dom * (1.0 - full_art_guard)
    full_card_holo = (0.78 * body_foil + 0.22 * art_foil) * rev_damp
    std_art_holo = (0.68 * art_holo_branch + 0.32 * body_foil) * (
        1.0 - 0.35 * rev_dom * (1.0 - full_art_guard)
    )
    metallic_holo = max(0.92 * gold_metallic, 0.78 * silver_metallic)
    is_holo = _clamp01(max(full_card_holo, std_art_holo, metallic_holo))

    # Honest quality reliability gate (abstains on extreme blur / heavy glare)
    sharp_q = _smoothstep(m["sharpness"], 280.0, 620.0)
    glare_q = 1.0 - _smoothstep(m["glare_frac"], 0.10, 0.25)
    quality = sharp_q * glare_q

    mx_f = max(is_holo, is_reverse)
    if quality < 0.42:
        pred = "uncertain"
        conf = _clamp01(0.20 * quality)
    elif mx_f >= 0.46:
        if is_reverse > is_holo + 0.02 and is_reverse >= 0.48:
            pred = "reverse-holofoil"
            conf = _clamp01(quality * _smoothstep(is_reverse, 0.42, 0.84))
        else:
            pred = "holofoil"
            conf = _clamp01(quality * _smoothstep(is_holo, 0.42, 0.84))
    elif mx_f <= 0.30:
        pred = "normal"
        conf = _clamp01(quality * _smoothstep(0.34 - mx_f, 0.04, 0.26))
    else:
        pred = "uncertain"
        conf = _clamp01(quality * 0.22 * (1.0 - abs(mx_f - 0.38) / 0.10))

    return {
        "isHoloLikelihood": _round6(is_holo),
        "isReverseLikelihood": _round6(is_reverse),
        "goldMetallicScore": _round6(gold_metallic),
        "silverMetallicScore": _round6(silver_metallic),
        "predictedFinish": pred,
        "confidence": _round6(conf),
        "glareFraction": _round6(m["glare_frac"]),
        "diagnostics": {
            "artChromaStd": _round4(m["art_chroma_std"]),
            "bodyChromaStd": _round4(m["body_chroma_std"]),
            "artSpecRatio": _round4(art_spec_ratio),
            "bodySpecRatio": _round4(body_spec_ratio),
            "goldWarmExcess": _round4(gold_warm_excess),
            "artSparkle": _round5(m["art_sparkle"]),
            "bodySparkle": _round5(m["body_sparkle"]),
            "artRainbow": _round4(m["art_rainbow"]),
            "bodyRainbow": _round4(m["body_rainbow"]),
            "borderSpec": _round4(m["border_spec"]),
            "silverSheen": _round4(silver_sheen),
            "sharpness": _round2(m["sharpness"]),
            "usedReference": used_ref,
        },
    }


def score_finish_compatibility(foil_result: dict[str, Any] | None, finish_mask: int) -> float:
    """Bounded tie-breaker compatibility score in [-1.0, +1.0] against V5 FINISH_* bitmasks.

    Returns neutral `0.0` whenever `foil_result` is `'uncertain'`, confidence is zero,
    `finish_mask` is zero, or the card supports both conflicting finishes (e.g., both
    `FINISH_HOLOFOIL` and `FINISH_NORMAL`).
    """
    if not isinstance(foil_result, dict):
        return 0.0
    mask = int(finish_mask or 0)
    if mask <= 0:
        return 0.0

    pred = str(foil_result.get("predictedFinish") or "uncertain")
    conf = _clamp01(float(foil_result.get("confidence") or 0.0))
    if pred == "uncertain" or conf <= 0.0:
        return 0.0

    has_normal = (mask & FINISH_NORMAL) != 0
    has_holo = (mask & (FINISH_HOLOFOIL | FINISH_FULL_ART_OR_ULTRA)) != 0
    has_reverse = (mask & FINISH_REVERSE_HOLOFOIL) != 0
    has_full_art = (mask & FINISH_FULL_ART_OR_ULTRA) != 0

    score = 0.0
    if pred == "holofoil":
        if has_holo and has_normal:
            return 0.0
        if has_holo and not has_normal:
            score = conf
        elif not has_holo and has_normal:
            score = -0.65 * conf if has_reverse else -conf
        elif has_reverse:
            score = -0.35 * conf
    elif pred == "normal":
        if has_normal and has_holo:
            return 0.0
        if has_normal and not has_holo:
            score = conf
        elif has_holo and not has_normal:
            score = -conf
    elif pred == "reverse-holofoil":
        if has_reverse:
            score = conf if (not has_normal and not has_holo) else (0.75 * conf)
        elif has_full_art:
            score = -0.45 * conf
        elif has_normal or has_holo:
            score = -0.85 * conf

    if score > 1.0:
        score = 1.0
    elif score < -1.0:
        score = -1.0
    return _round6(score)
