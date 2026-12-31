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
        excess = out[mask] - knee
        out[mask] = knee + span * (1.0 - np.exp(-excess / span))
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
    need_cast = (
        cast_diff >= QUALITY_THRESHOLDS["castDiffMin"]
        and min_p99 <= QUALITY_THRESHOLDS["castMinP99Max"]
    )

    if not (need_glare or need_dark or need_cast or deblur_mild):
        return img

    arr = arr_u8.astype(np.float32)

    # 1. Specular glare soft-knee clamping (>232 -> smooth knee to 240)
    if need_glare:
        arr = _apply_glare_soft_knee(arr)

    # 2. Gentle 1%..99% clipped per-channel exposure / white-balance lift (blended 0.38..0.50)
    if need_dark or need_cast:
        alpha = 0.50 if need_dark else 0.38
        pcts = ((p1_r, p99_r), (p1_g, p99_g), (p1_b, p99_b))
        stretched = np.empty_like(arr)
        for c, (lo, hi) in enumerate(pcts):
            span = max(40.0, hi - lo)
            norm = np.clip((arr[:, :, c] - lo) / span, 0.0, 1.0)
            stretched[:, :, c] = 4.0 + norm * 244.0
        arr = (1.0 - alpha) * arr + alpha * stretched
        if need_glare:
            arr = _apply_glare_soft_knee(arr)

    # 3. Optional mild unsharp mask (for OCR strips ONLY; never enabled by default for DINOv2)
    if deblur_mild:
        amount = 0.70
        for c in range(3):
            ch = arr[:, :, c]
            blurred = _box_blur3_f32(ch)
            arr[:, :, c] = ch + amount * (ch - blurred)

    out_u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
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
