"""Image quality assessment and gentle, non-destructive restoration for Pokémon card scanning.

Dual-parity with docs/js/image-enhance.js: identical metrics, noise-compensated sharpness
calibration, specular glare soft-knee rolloff, percentile dim-room/color-cast lift, and
2%..98% OCR strip contrast enhancement.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageOps

# Calibrated quality thresholds (shared verbatim with docs/js/image-enhance.js)
QUALITY_THRESHOLDS: dict[str, float] = {
    "maxMeasureSide": 512.0,
    "blurryScoreMax": 48.0,
    "severelyBlurryScoreMax": 26.0,
    "darkBrightnessMax": 68.0,
    "heavyGlareRatioMin": 0.04,
    "glarePixelMin": 244.0,
    "glareKneeStart": 232.0,
    "glareKneeCeiling": 240.0,
    "castDiffMin": 65.0,
    "castMinP99Max": 155.0,
    "goldP99RMin": 195.0,
    "goldP99GMin": 165.0,
    "goldP99BMax": 155.0,
    "goldWarmExcessMin": 28.0,
}

# Exact white-noise variance transfer factors for 4-neighbor Laplacian,
# [1,2,1]/4 smoothed Laplacian, and [1,2,1]/4 smoothed Sobel Tenengrad.
_NOISE_C_RAW = 20.0
_NOISE_C_SM = 0.408
_NOISE_C_TEN = 0.344
_NOISE_RATIO_GUARD = 10.0


def _to_rgb_pil(image_or_pil: Any) -> Image.Image:
    if isinstance(image_or_pil, Image.Image):
        img = image_or_pil
    elif isinstance(image_or_pil, np.ndarray):
        arr = np.asarray(image_or_pil)
        if arr.dtype != np.uint8:
            arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
    else:
        img = Image.open(image_or_pil)
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass
    return img.convert("RGB")


def _box_blur3_f32(arr: np.ndarray) -> np.ndarray:
    """Separable [1, 2, 1] / 4 Gaussian-like 3x3 blur on 2D float32 array."""
    p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    h = 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]
    return (0.25 * h[:-2, :] + 0.5 * h[1:-1, :] + 0.25 * h[2:, :]).astype(np.float32)


def _hist_percentile_u8(channel_u8: np.ndarray, low_pct: float, high_pct: float) -> tuple[float, float]:
    """Exact 256-bin histogram percentile lookup (matches JS byte-for-byte)."""
    hist = np.bincount(channel_u8.ravel(), minlength=256)
    total = int(hist.sum())
    if total <= 0:
        return 0.0, 255.0
    low_target = (low_pct / 100.0) * total
    high_target = (high_pct / 100.0) * total

    acc = 0
    lo_val = 0
    for i in range(256):
        acc += int(hist[i])
        if acc >= low_target:
            lo_val = i
            break

    acc = 0
    hi_val = 255
    for i in range(256):
        acc += int(hist[i])
        if acc >= high_target:
            hi_val = i
            break
    return float(lo_val), float(hi_val)


def _build_advice(
    is_severely_blurry: bool,
    is_blurry: bool,
    has_heavy_glare: bool,
    is_dark: bool,
) -> str:
    if is_severely_blurry:
        return "Too blurry — pull card back 2–4 inches & hold steady"
    if is_blurry:
        return "Slightly blurry — hold steady or tap to focus"
    if has_heavy_glare:
        return "Heavy glare — tilt card 10–15° away from light"
    if is_dark:
        return "Too dark — move to brighter light or turn on flash"
    return ""


def measure_image_quality(pil_img: Any) -> dict[str, Any]:
    """Measure sharpness, sensor-noise-compensated Tenengrad, glare ratio, and brightness.

    Returns:
        {
            "sharpness": float,         # raw 4-neighbor Laplacian variance
            "sharpnessScore": float,    # 0..100 calibrated against crisp phone photos vs r=2/4/6 blur
            "tenengrad": float,         # noise-compensated Sobel gradient energy
            "glareRatio": float,        # fraction of clipped specular pixels (r,g,b > 244)
            "brightness": float,        # mean luminance (0..255)
            "isBlurry": bool,
            "isSeverelyBlurry": bool,
            "isDark": bool,
            "hasHeavyGlare": bool,
            "advice": str,
        }
    """
    img = _to_rgb_pil(pil_img)
    w, h = img.size
    if w < 4 or h < 4:
        return {
            "sharpness": 0.0,
            "sharpnessScore": 0.0,
            "tenengrad": 0.0,
            "glareRatio": 0.0,
            "brightness": 0.0,
            "isBlurry": True,
            "isSeverelyBlurry": True,
            "isDark": True,
            "hasHeavyGlare": False,
            "advice": _build_advice(True, True, False, True),
        }

    max_side = int(QUALITY_THRESHOLDS["maxMeasureSide"])
    scale = min(1.0, max_side / float(max(w, h)))
    if scale < 1.0:
        rw = max(16, int(round(w * scale)))
        rh = max(16, int(round(h * scale)))
        work = img.resize((rw, rh), Image.Resampling.BILINEAR)
    else:
        work = img

    arr = np.asarray(work, dtype=np.float32)
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    luma = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float32)

    # 1. Raw 4-neighbor Laplacian variance
    lap_raw = (
        -4.0 * luma[1:-1, 1:-1]
        + luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
    )
    lap_var = float(lap_raw.var())

    # 2. 3x3 smoothed Laplacian + Sobel Tenengrad (separates true edges from high-freq sensor noise)
    luma_s = _box_blur3_f32(luma)
    lap_s = (
        -4.0 * luma_s[1:-1, 1:-1]
        + luma_s[:-2, 1:-1]
        + luma_s[2:, 1:-1]
        + luma_s[1:-1, :-2]
        + luma_s[1:-1, 2:]
    )
    lap_s_var = float(lap_s.var())

    gx = (
        -luma_s[:-2, :-2] + luma_s[:-2, 2:]
        - 2.0 * luma_s[1:-1, :-2] + 2.0 * luma_s[1:-1, 2:]
        - luma_s[2:, :-2] + luma_s[2:, 2:]
    )
    gy = (
        -luma_s[:-2, :-2] - 2.0 * luma_s[:-2, 1:-1] - luma_s[:-2, 2:]
        + luma_s[2:, :-2] + 2.0 * luma_s[2:, 1:-1] + luma_s[2:, 2:]
    )
    ten_raw = float(np.mean((gx * gx + gy * gy) / 16.0))

    # 3. White sensor-noise floor subtraction (triggers only when rawLap >> 10 * smLap)
    denom = _NOISE_C_RAW - _NOISE_RATIO_GUARD * _NOISE_C_SM
    noise_var = max(0.0, (lap_var - _NOISE_RATIO_GUARD * lap_s_var) / denom)
    lap_clean = max(0.0, lap_s_var - _NOISE_C_SM * noise_var)
    ten_clean = max(0.0, ten_raw - _NOISE_C_TEN * noise_var)

    # 4. Calibrated 0..100 sharpnessScore (log-scale fusion of denoised Laplacian & Tenengrad)
    lap_sub = 100.0 * (math.log1p(lap_clean) - math.log1p(1.2)) / (math.log1p(140.0) - math.log1p(1.2))
    lap_sub = max(0.0, min(100.0, lap_sub))
    ten_sub = 100.0 * (math.log1p(ten_clean) - math.log1p(20.0)) / (math.log1p(450.0) - math.log1p(20.0))
    ten_sub = max(0.0, min(100.0, ten_sub))

    lap_eff = min(lap_sub, ten_sub + 10.0)
    sharpness_score = max(0.0, min(100.0, 0.72 * lap_eff + 0.28 * ten_sub))

    # 5. Specular glare ratio & mean luminance
    glare_thr = QUALITY_THRESHOLDS["glarePixelMin"]
    glare_ratio = float(np.mean((r > glare_thr) & (g > glare_thr) & (b > glare_thr)))
    brightness = float(luma.mean())

    is_severely_blurry = sharpness_score < QUALITY_THRESHOLDS["severelyBlurryScoreMax"]
    is_blurry = sharpness_score < QUALITY_THRESHOLDS["blurryScoreMax"]
    is_dark = brightness < QUALITY_THRESHOLDS["darkBrightnessMax"]
    has_heavy_glare = glare_ratio > QUALITY_THRESHOLDS["heavyGlareRatioMin"]

    return {
        "sharpness": round(lap_var, 2),
        "sharpnessScore": round(sharpness_score, 1),
        "tenengrad": round(ten_clean, 2),
        "glareRatio": round(glare_ratio, 4),
        "brightness": round(brightness, 1),
        "isBlurry": bool(is_blurry),
        "isSeverelyBlurry": bool(is_severely_blurry),
        "isDark": bool(is_dark),
        "hasHeavyGlare": bool(has_heavy_glare),
        "advice": _build_advice(is_severely_blurry, is_blurry, has_heavy_glare, is_dark),
    }


def _apply_glare_soft_knee(arr_f32: np.ndarray) -> np.ndarray:
    """C1-smooth highlight rolloff for values > 232 toward 240.0 (leaves 0..232 untouched)."""
    knee = QUALITY_THRESHOLDS["glareKneeStart"]
    span = QUALITY_THRESHOLDS["glareKneeCeiling"] - knee  # 8.0
    out = arr_f32.copy()
    mask = out > knee
    if np.any(mask):
        excess = out[mask].astype(np.float64) - knee
        out[mask] = (knee + span * (1.0 - np.exp(-excess / span))).astype(np.float32)
    return out


def enhance_for_recognition(
    pil_img: Any,
    quality: dict[str, Any] | None = None,
    deblur_mild: bool = False,
) -> Image.Image:
    """Gentle, non-destructive restoration ONLY when needed for card recognition.

    Crisp, well-lit cards with no heavy glare or strong lighting cast are returned untouched.
    Never apply aggressive sharpening to blurry DINOv2 inputs; `deblur_mild=True` is reserved
    strictly for OCR strip pipelines.
    """
    img = _to_rgb_pil(pil_img)
    q = quality if quality is not None else measure_image_quality(img)

    arr_u8 = np.asarray(img, dtype=np.uint8)
    need_glare = bool(q.get("hasHeavyGlare") or float(q.get("glareRatio", 0.0)) > QUALITY_THRESHOLDS["heavyGlareRatioMin"])
    need_dark = bool(q.get("isDark") or float(q.get("brightness", 128.0)) < QUALITY_THRESHOLDS["darkBrightnessMax"])

    # Highlight-anchor check for warm/blue room lighting cast (avoids shifting authentic Fire/Water cards!)
    p1_r, p99_r = _hist_percentile_u8(arr_u8[:, :, 0], 1.0, 99.0)
    p1_g, p99_g = _hist_percentile_u8(arr_u8[:, :, 1], 1.0, 99.0)
    p1_b, p99_b = _hist_percentile_u8(arr_u8[:, :, 2], 1.0, 99.0)
    cast_diff = abs(p99_r - p99_b)
    min_p99 = min(p99_r, p99_g, p99_b)
    raw_need_cast = (
        cast_diff >= QUALITY_THRESHOLDS["castDiffMin"]
        and min_p99 <= QUALITY_THRESHOLDS["castMinP99Max"]
    )

    # Gold/Yellow/Metallic guard: genuine warm gold/yellow card stock has high R & G
    # highlights with low B and strong warm excess ((R+G)/2 - B); do NOT stretch B toward silver!
    n_pix = int(arr_u8.shape[0]) * int(arr_u8.shape[1])
    if n_pix > 0:
        sum_r = int(arr_u8[:, :, 0].sum(dtype=np.int64))
        sum_g = int(arr_u8[:, :, 1].sum(dtype=np.int64))
        sum_b = int(arr_u8[:, :, 2].sum(dtype=np.int64))
        warm_excess = ((sum_r + sum_g) * 0.5 - sum_b) / float(n_pix)
    else:
        warm_excess = 0.0

    is_gold_palette = (
        p99_r >= QUALITY_THRESHOLDS["goldP99RMin"]
        and p99_g >= QUALITY_THRESHOLDS["goldP99GMin"]
        and p99_b < QUALITY_THRESHOLDS["goldP99BMax"]
        and warm_excess > QUALITY_THRESHOLDS["goldWarmExcessMin"]
    )
    need_cast = raw_need_cast and (not is_gold_palette)

    if not (need_glare or need_dark or need_cast or deblur_mild):
        return img

    arr = arr_u8.astype(np.float32)

    # 1. Specular glare soft-knee clamping (>232 -> smooth knee to 240)
    if need_glare:
        arr = _apply_glare_soft_knee(arr)

    # 2. Gentle 1%..99% exposure / white-balance lift (blended 0.38..0.50):
    #    - True non-gold lighting cast: per-channel R/G/B stretch
    #    - Dim-room / dark card without true cast (or gold palette): uniform luminance-preserving
    #      RGB scalar range scaling so hue ratios (R:G:B) stay intact
    if need_dark or need_cast:
        alpha = 0.50 if need_dark else 0.38
        inv_alpha = 1.0 - alpha
        arr64 = arr.astype(np.float64)
        if need_cast:
            pcts = ((p1_r, p99_r), (p1_g, p99_g), (p1_b, p99_b))
            out64 = np.empty_like(arr64)
            for c, (lo, hi) in enumerate(pcts):
                span = max(40.0, hi - lo)
                norm = np.clip((arr64[:, :, c] - lo) / span, 0.0, 1.0)
                out64[:, :, c] = inv_alpha * arr64[:, :, c] + alpha * (4.0 + norm * 244.0)
        else:
            u_lo = min(p1_r, p1_g, p1_b)
            u_hi = max(p99_r, p99_g, p99_b)
            u_span = max(40.0, u_hi - u_lo)
            norm = np.clip((arr64 - u_lo) / u_span, 0.0, 1.0)
            out64 = inv_alpha * arr64 + alpha * (4.0 + norm * 244.0)
        if need_glare:
            knee = QUALITY_THRESHOLDS["glareKneeStart"]
            gspan = QUALITY_THRESHOLDS["glareKneeCeiling"] - knee
            gmask = out64 > knee
            if np.any(gmask):
                out64[gmask] = knee + gspan * (1.0 - np.exp(-(out64[gmask] - knee) / gspan))
        arr = out64.astype(np.float32)

    # 3. Optional mild unsharp mask (for OCR strips ONLY; never enabled by default for DINOv2)
    if deblur_mild:
        amount = 0.70
        for c in range(3):
            ch = arr[:, :, c]
            blurred = _box_blur3_f32(ch)
            arr[:, :, c] = ch + amount * (ch - blurred)

    out_u8 = np.floor(np.clip(arr, 0.0, 255.0) + 0.5).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB")


def enhance_strip_for_ocr(pil_strip: Any, invert: bool = False) -> Image.Image:
    """Enhance a cropped name/serial OCR strip via 2%..98% percentile stretch + gentle unsharp mask.

    Args:
        pil_strip: PIL Image (RGB or L) of the cropped text strip.
        invert: Set True for light-on-dark EX/V/GX/Full-Art serial or name strips.

    Returns:
        Enhanced grayscale ("L") PIL Image ready for OCR engines.
    """
    img = _to_rgb_pil(pil_strip)
    arr = np.asarray(img, dtype=np.float32)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    luma_u8 = np.clip(np.rint(luma), 0, 255).astype(np.uint8)

    p2, p98 = _hist_percentile_u8(luma_u8, 2.0, 98.0)
    span = max(16.0, p98 - p2)
    stretched = np.clip((luma - p2) * (255.0 / span), 0.0, 255.0).astype(np.float32)

    # Gentle unsharp mask for crisp character strokes without halo explosion
    blurred = _box_blur3_f32(stretched)
    sharpened = np.clip(stretched + 0.65 * (stretched - blurred), 0.0, 255.0)

    if invert:
        sharpened = 255.0 - sharpened

    out_u8 = np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="L")


# Deterministic multi-frame sub-pixel burst stacking defaults (shared verbatim with docs/js/image-enhance.js)
BURST_FUSION_DEFAULTS: dict[str, float] = {
    "maxFrames": 4,
    "maxShiftPx": 10,
    "minNcc": 0.72,
    "maxOutW": 640,
    "maxOutLong": 980,
    "glareThresh": 242.0,
    "outlierMadMult": 2.5,
    "deconvAmount": 0.30,
}


def _bilinear_sample_rgb_separable(
    arr_f32: np.ndarray, sx_1d: np.ndarray, sy_1d: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Separable bilinear sampling of (H, W, 3) float32 image at 1D coordinate grids (sx_1d, sy_1d).

    Algebraically identical to 2D bilinear sampling, but 5-10x faster in NumPy.
    Returns (sampled_rgb (out_h, out_w, 3), valid_mask (out_h, out_w)).
    """
    h, w, _ = arr_f32.shape
    max_x = float(w - 1)
    max_y = float(h - 1)
    vx = (sx_1d >= 0.0) & (sx_1d <= max_x)
    vy = (sy_1d >= 0.0) & (sy_1d <= max_y)
    valid = vy[:, None] & vx[None, :]

    xc = np.clip(sx_1d, 0.0, max_x)
    yc = np.clip(sy_1d, 0.0, max_y)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (xc - x0).astype(np.float32)[None, :, None]
    fy = (yc - y0).astype(np.float32)[:, None, None]

    horiz = (1.0 - fx) * arr_f32[:, x0, :] + fx * arr_f32[:, x1, :]
    out = (1.0 - fy) * horiz[y0, :, :] + fy * horiz[y1, :, :]
    return out, valid


def _align_translation_ncc(
    ref_zm: np.ndarray,
    ref_norm: float,
    ref_zm_c: np.ndarray,
    ref_norm_c: float,
    sup_luma: np.ndarray,
    px0: int,
    py0: int,
    patch_w: int,
    patch_h: int,
    max_shift_px: int,
    search_pad: int,
) -> tuple[float, float, float, bool]:
    """Coarse-to-fine NCC translation alignment with parabolic 0.25px sub-pixel refinement.

    Coarse pass (+-max_shift_px, step 2) uses stride-2 patch sampling (4x faster);
    fine pass (+-2 px, step 1) and parabolic 0.25px refinement use full stride-1 patch.
    Returns (dx, dy, best_ncc, within_max_shift).
    Sign convention: sup(x + dx, y + dy) matches ref(x, y).
    """
    n_pix = float(patch_w * patch_h)
    n_pix_c = float(ref_zm_c.size)
    cache: dict[tuple[int, int], float] = {}

    def eval_ncc_coarse(dx_i: int, dy_i: int) -> float:
        y_start = py0 + dy_i
        x_start = px0 + dx_i
        patch = sup_luma[y_start : y_start + patch_h : 2, x_start : x_start + patch_w : 2]
        sum_f = float(patch.sum(dtype=np.float64))
        sum_f2 = float(np.einsum("ij,ij->", patch, patch))
        sum_rf = float(np.einsum("ij,ij->", ref_zm_c, patch))
        var_f = max(0.0, sum_f2 - (sum_f * sum_f) / n_pix_c)
        denom = ref_norm_c * math.sqrt(var_f)
        return (sum_rf / denom) if denom > 1e-6 else 0.0

    def eval_ncc(dx_i: int, dy_i: int) -> float:
        key = (dx_i, dy_i)
        if key in cache:
            return cache[key]
        y_start = py0 + dy_i
        x_start = px0 + dx_i
        patch = sup_luma[y_start : y_start + patch_h, x_start : x_start + patch_w]
        sum_f = float(patch.sum(dtype=np.float64))
        sum_f2 = float(np.einsum("ij,ij->", patch, patch))
        sum_rf = float(np.einsum("ij,ij->", ref_zm, patch))
        var_f = max(0.0, sum_f2 - (sum_f * sum_f) / n_pix)
        denom = ref_norm * math.sqrt(var_f)
        val = (sum_rf / denom) if denom > 1e-6 else 0.0
        cache[key] = val
        return val

    # 1. Coarse pass: [-max_shift_px..+max_shift_px] step 2 (stride-2 patch)
    best_dx = 0
    best_dy = 0
    best_c = -2.0
    for dy_i in range(-max_shift_px, max_shift_px + 1, 2):
        for dx_i in range(-max_shift_px, max_shift_px + 1, 2):
            c = eval_ncc_coarse(dx_i, dy_i)
            if c > best_c:
                best_c = c
                best_dx = dx_i
                best_dy = dy_i

    # 2. Fine integer pass: +-2 px around coarse peak, step 1 (full stride-1 patch)
    cdx, cdy = best_dx, best_dy
    best_ncc = -2.0
    for dy_i in range(max(-search_pad, cdy - 2), min(search_pad, cdy + 2) + 1):
        for dx_i in range(max(-search_pad, cdx - 2), min(search_pad, cdx + 2) + 1):
            c = eval_ncc(dx_i, dy_i)
            if c > best_ncc:
                best_ncc = c
                best_dx = dx_i
                best_dy = dy_i

    if abs(best_dx) > max_shift_px or abs(best_dy) > max_shift_px:
        return float(best_dx), float(best_dy), float(best_ncc), False

    # 3. Parabolic sub-pixel peak refinement to 0.25 px precision
    sub_x = 0.0
    if abs(best_dx) < search_pad:
        cm = eval_ncc(best_dx - 1, best_dy)
        c0 = best_ncc
        cp = eval_ncc(best_dx + 1, best_dy)
        denom_x = cm - 2.0 * c0 + cp
        if denom_x < -1e-9:
            raw_sx = 0.5 * (cm - cp) / denom_x
            sub_x = round(max(-0.5, min(0.5, raw_sx)) * 4.0) / 4.0

    sub_y = 0.0
    if abs(best_dy) < search_pad:
        cm = eval_ncc(best_dx, best_dy - 1)
        c0 = best_ncc
        cp = eval_ncc(best_dx, best_dy + 1)
        denom_y = cm - 2.0 * c0 + cp
        if denom_y < -1e-9:
            raw_sy = 0.5 * (cm - cp) / denom_y
            sub_y = round(max(-0.5, min(0.5, raw_sy)) * 4.0) / 4.0

    dx = float(best_dx + sub_x)
    dy = float(best_dy + sub_y)
    within = abs(dx) <= float(max_shift_px) and abs(dy) <= float(max_shift_px)
    return dx, dy, float(best_ncc), within


def _burst_frame_score(m: dict[str, Any]) -> float:
    sharp = float(m.get("sharpness", 0.0) or 0.0)
    ten = float(m.get("tenengrad", 0.0) or 0.0)
    glare = float(m.get("glareRatio", 0.0) or 0.0)
    return (sharp + 0.5 * ten) * max(0.2, 1.0 - 2.0 * glare)


def fuse_burst_frames(
    frames: list[Any],
    metrics_list: list[dict[str, Any] | None] | None = None,
    *,
    max_frames: int = 4,
    max_shift_px: int = 10,
    min_ncc: float = 0.72,
    max_out_w: int = 640,
    max_out_long: int = 980,
    glare_thresh: float = 242.0,
    outlier_mad_mult: float = 2.5,
    deconv_amount: float = 0.30,
) -> dict[str, Any]:
    """Deterministic multi-frame sub-pixel burst stacking (ZERO AI hallucination).

    100% dual-parity mirror of `fuseBurstFrames` in docs/js/image-enhance.js:
      1. Ranks burst frames by `(sharpness + 0.5 * tenengrad) * max(0.2, 1 - 2 * glareRatio)`
         and picks the top `K = min(max_frames, len(frames))` frames (#0 = sharpest reference).
      2. Aligns each supporting frame `(dx, dy)` via coarse-to-fine NCC on a centered
         `min(128, min(W,H)//2)` luminance patch (`+-max_shift_px` step 2 -> `+-2` step 1 ->
         parabolic `0.25 px` sub-pixel peak). Rejects shifts `> max_shift_px` or `NCC < min_ncc`.
      3. Bilinearly warps & accumulates accepted frames onto a 2x super-resolution grid
         (capped at `max_out_w` width / `max_out_long` long side) weighted by
         `frameSharpnessWeight * perPixelGlareWeight * outlierRejectionWeight`.
      4. Falls back cleanly to the single sharpest reference frame if < 2 frames align.

    Returns:
        {
            "canvas": PIL.Image | None,
            "image": PIL.Image | None,
            "framesUsed": int,
            "framesRejected": int,
            "scaleFactor": float,
            "shifts": list[dict],
            "fallbackReason": str | None,
        }
    """
    if not frames:
        return {
            "canvas": None,
            "image": None,
            "framesUsed": 0,
            "framesRejected": 0,
            "scaleFactor": 1.0,
            "shifts": [],
            "fallbackReason": "empty_frames",
        }

    pil_frames = [_to_rgb_pil(f) for f in frames]
    w, h = pil_frames[0].size

    valid_items: list[dict[str, Any]] = []
    dim_rejected = 0
    for idx, img in enumerate(pil_frames):
        if img.size != (w, h):
            dim_rejected += 1
            continue
        m_in = metrics_list[idx] if (metrics_list is not None and idx < len(metrics_list)) else None
        if isinstance(m_in, dict) and isinstance(m_in.get("sharpness"), (int, float)):
            q_metrics = m_in
        else:
            q_metrics = measure_image_quality(img)
        valid_items.append(
            {
                "frameIndex": idx,
                "img": img,
                "metrics": q_metrics,
                "score": _burst_frame_score(q_metrics),
            }
        )

    if len(valid_items) == 1:
        ref_img = valid_items[0]["img"]
        return {
            "canvas": ref_img,
            "image": ref_img,
            "framesUsed": 1,
            "framesRejected": dim_rejected,
            "scaleFactor": 1.0,
            "shifts": [
                {
                    "frameIndex": valid_items[0]["frameIndex"],
                    "dx": 0.0,
                    "dy": 0.0,
                    "ncc": 1.0,
                    "weight": 1.0,
                    "accepted": True,
                    "reason": "reference",
                }
            ],
            "fallbackReason": "single_frame",
        }

    # 1. Pick top K frames by quality score (descending, deterministic index tie-break)
    valid_items.sort(key=lambda it: (-it["score"], it["frameIndex"]))
    k_lim = max(1, min(int(max_frames), len(valid_items)))
    selected = valid_items[:k_lim]
    ref_item = selected[0]
    ref_img = ref_item["img"]
    ref_score = max(float(ref_item["score"]), 1e-6)

    search_pad = int(max_shift_px) + 1
    max_patch_w = w - 2 * search_pad
    max_patch_h = h - 2 * search_pad
    if max_patch_w < 16 or max_patch_h < 16:
        return {
            "canvas": ref_img,
            "image": ref_img,
            "framesUsed": 1,
            "framesRejected": dim_rejected,
            "scaleFactor": 1.0,
            "shifts": [
                {
                    "frameIndex": ref_item["frameIndex"],
                    "dx": 0.0,
                    "dy": 0.0,
                    "ncc": 1.0,
                    "weight": 1.0,
                    "accepted": True,
                    "reason": "reference",
                }
            ],
            "fallbackReason": "image_too_small",
        }

    patch_side = min(128, min(w, h) // 2)
    patch_w = max(16, min(patch_side, max_patch_w))
    patch_h = max(16, min(patch_side, max_patch_h))
    px0 = (w - patch_w) // 2
    py0 = (h - patch_h) // 2

    ref_rgb = np.asarray(ref_img, dtype=np.float32)
    ref_luma = (0.299 * ref_rgb[:, :, 0] + 0.587 * ref_rgb[:, :, 1] + 0.114 * ref_rgb[:, :, 2]).astype(np.float64)
    ref_patch = ref_luma[py0 : py0 + patch_h, px0 : px0 + patch_w]
    ref_zm = ref_patch - float(ref_patch.mean())
    ref_norm = math.sqrt(float(np.einsum("ij,ij->", ref_zm, ref_zm)))
    ref_patch_c = ref_patch[::2, ::2]
    ref_zm_c = ref_patch_c - float(ref_patch_c.mean())
    ref_norm_c = math.sqrt(float(np.einsum("ij,ij->", ref_zm_c, ref_zm_c)))

    if ref_norm < 1e-3 or ref_norm_c < 1e-3:
        return {
            "canvas": ref_img,
            "image": ref_img,
            "framesUsed": 1,
            "framesRejected": dim_rejected + (len(selected) - 1),
            "scaleFactor": 1.0,
            "shifts": [
                {
                    "frameIndex": ref_item["frameIndex"],
                    "dx": 0.0,
                    "dy": 0.0,
                    "ncc": 1.0,
                    "weight": 1.0,
                    "accepted": True,
                    "reason": "reference",
                }
            ],
            "fallbackReason": "low_texture_reference",
        }

    # 2. Align each supporting frame against the sharpest reference
    shifts: list[dict[str, Any]] = [
        {
            "frameIndex": ref_item["frameIndex"],
            "dx": 0.0,
            "dy": 0.0,
            "ncc": 1.0,
            "weight": 1.0,
            "accepted": True,
            "reason": "reference",
        }
    ]
    accepted_sup: list[tuple[np.ndarray, float, float, float]] = []
    frames_rejected = dim_rejected

    for item in selected[1:]:
        sup_rgb = np.asarray(item["img"], dtype=np.float32)
        sup_luma = (0.299 * sup_rgb[:, :, 0] + 0.587 * sup_rgb[:, :, 1] + 0.114 * sup_rgb[:, :, 2]).astype(np.float64)
        dx, dy, ncc, within = _align_translation_ncc(
            ref_zm, ref_norm, ref_zm_c, ref_norm_c, sup_luma, px0, py0, patch_w, patch_h, int(max_shift_px), search_pad
        )
        if not within:
            frames_rejected += 1
            shifts.append(
                {
                    "frameIndex": item["frameIndex"],
                    "dx": round(dx, 3),
                    "dy": round(dy, 3),
                    "ncc": round(ncc, 4),
                    "weight": 0.0,
                    "accepted": False,
                    "reason": "shift_exceeds_max",
                }
            )
            continue
        if ncc < float(min_ncc):
            frames_rejected += 1
            shifts.append(
                {
                    "frameIndex": item["frameIndex"],
                    "dx": round(dx, 3),
                    "dy": round(dy, 3),
                    "ncc": round(ncc, 4),
                    "weight": 0.0,
                    "accepted": False,
                    "reason": "low_correlation",
                }
            )
            continue

        w_frame = max(0.35, min(1.0, float(item["score"]) / ref_score))
        accepted_sup.append((sup_rgb, dx, dy, w_frame))
        shifts.append(
            {
                "frameIndex": item["frameIndex"],
                "dx": round(dx, 3),
                "dy": round(dy, 3),
                "ncc": round(ncc, 4),
                "weight": round(w_frame, 4),
                "accepted": True,
                "reason": "aligned",
            }
        )

    if not accepted_sup:
        return {
            "canvas": ref_img,
            "image": ref_img,
            "framesUsed": 1,
            "framesRejected": frames_rejected,
            "scaleFactor": 1.0,
            "shifts": shifts,
            "fallbackReason": "no_aligned_supporting_frames",
        }

    # 3. Bilinearly warp & accumulate onto 2x super-resolution grid with glare/outlier rejection
    scale = min(2.0, float(max_out_w) / float(w), float(max_out_long) / float(max(w, h)))
    out_w = max(1, int(round(w * scale)))
    out_h = max(1, int(round(h * scale)))
    scale_factor = round(out_w / float(w), 4)

    ox = np.arange(out_w, dtype=np.float32)
    oy = np.arange(out_h, dtype=np.float32)
    sx_1d = (ox + 0.5) * (float(w) / float(out_w)) - 0.5
    sy_1d = (oy + 0.5) * (float(h) / float(out_h)) - 0.5

    ref_up, _ = _bilinear_sample_rgb_separable(ref_rgb, sx_1d, sy_1d)
    ref_min_ch = ref_up.min(axis=2)
    glare_span = max(1.0, 255.0 - float(glare_thresh))
    w_glare_ref = np.where(
        ref_min_ch <= glare_thresh,
        1.0,
        np.maximum(0.08, 1.0 - 0.92 * ((ref_min_ch - glare_thresh) / glare_span)),
    ).astype(np.float32)
    ref_is_glare = ref_min_ch > glare_thresh

    acc_rgb = ref_up * w_glare_ref[..., None]
    acc_w = w_glare_ref.copy()

    # Stride-2 native sampling grid for fast, exact MAD estimation per supporting frame
    nat_x = np.arange(0, w, 2, dtype=np.float32)
    nat_y = np.arange(0, h, 2, dtype=np.float32)
    ref_nat_sub = ref_rgb[0:h:2, 0:w:2]

    for sup_rgb, dx, dy, w_frame in accepted_sup:
        # Estimate median absolute difference on stride-2 native overlap (matches JS histogram median)
        sup_nat, nat_valid = _bilinear_sample_rgb_separable(sup_rgb, nat_x + dx, nat_y + dy)
        if np.any(nat_valid):
            nat_diff = np.mean(np.abs(sup_nat - ref_nat_sub), axis=2)[nat_valid]
            nat_diff_u8 = np.clip(np.floor(nat_diff), 0, 255).astype(np.uint8)
            mad_val, _ = _hist_percentile_u8(nat_diff_u8, 50.0, 50.0)
        else:
            mad_val = 4.0
        thr = float(outlier_mad_mult) * max(4.0, float(mad_val))

        sup_up, valid = _bilinear_sample_rgb_separable(sup_rgb, sx_1d + dx, sy_1d + dy)
        diff = np.mean(np.abs(sup_up - ref_up), axis=2)

        sup_min_ch = sup_up.min(axis=2)
        sup_is_glare = sup_min_ch > glare_thresh
        w_glare = np.where(
            sup_min_ch <= glare_thresh,
            1.0,
            np.maximum(0.08, 1.0 - 0.92 * ((sup_min_ch - glare_thresh) / glare_span)),
        ).astype(np.float32)

        # Smooth quadratic outlier rolloff (clean pixel rescues glare-clipped reference pixel!)
        safe_diff = np.maximum(diff, 1e-4)
        w_out = np.where(
            (ref_is_glare & (~sup_is_glare)) | (diff <= thr),
            1.0,
            (thr / safe_diff) ** 2,
        ).astype(np.float32)

        w_tot = np.where(valid, float(w_frame) * w_glare * w_out, 0.0).astype(np.float32)
        acc_rgb += sup_up * w_tot[..., None]
        acc_w += w_tot

    fused = acc_rgb / np.maximum(acc_w[..., None], 1e-6)

    # 4. Gentle deterministic tent-filter deconvolution finish (only when upscaled with >=2 frames)
    if float(deconv_amount) > 0.0 and scale_factor > 1.05:
        amt = float(deconv_amount)
        for c in range(3):
            ch = fused[:, :, c]
            blurred = _box_blur3_f32(ch)
            fused[:, :, c] = ch + amt * (ch - blurred)

    out_u8 = np.clip(np.rint(fused), 0, 255).astype(np.uint8)
    out_pil = Image.fromarray(out_u8, mode="RGB")

    return {
        "canvas": out_pil,
        "image": out_pil,
        "framesUsed": 1 + len(accepted_sup),
        "framesRejected": frames_rejected,
        "scaleFactor": scale_factor,
        "shifts": shifts,
        "fallbackReason": None,
    }
