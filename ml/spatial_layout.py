"""Blur-immune spatial color layout descriptor for Pokémon card recognition.

Designed for 100% bit-exact parity between Python (NumPy/Pillow) and browser
JavaScript (`docs/js/scanner-engine.js` via Canvas 2D ImageData) with zero
library-dependent resampling drift:

1. Resize input card crop to canonical 245x342 RGB (only if not already 245x342).
2. Compute exact integer-bounded box-averaged RGB grids (identical bin math to
   `ml/phash.py`) over:
     - Full card `[0, 0, W, H]` -> `(full_w, full_h, 3)`
     - Optional artwork sub-box `[x0, y0, x1, y1]` -> `(art_w, art_h, 3)`
3. Normalize each grid using `norm_mode`:
     - "per_channel": per-channel Z-score `(c - mean_c) / max(std_c, eps)`
       (invariant to brightness, contrast, AND white-balance/color cast!)
     - "joint": global RGB Z-score `(v - mean) / max(std, eps)`
       (invariant to brightness & contrast, preserves relative hue)
     - "per_channel_chroma": per-channel Z-score concatenated with 3 normalized
       relative-chroma scalars `((mean_R, mean_G, mean_B) - mean_rgb) / max(std_rgb, eps)`
       weighted by `chroma_weight`
4. Concatenate full-card (+ optional artwork sub-box scaled by `art_weight`)
   and L2-normalize to a unit float32 vector.
5. Quantize to INT8 for compact storage in `docs/data/spatial-layout-int8.bin.gz`:
     - "per_vec_max": `scale = 127.0 / max(max(|v|), 1e-6); round(clamp(v * scale, -127, 127))`
       (uses full [-127, +127] dynamic range per card, >= 0.999 self-cosine, and scale
       cancels out completely upon L2 re-normalization during cosine similarity!)
     - "fixed": `round(clamp(v * quant_scale, -127, 127))` (e.g. quant_scale=512.0)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image

CANONICAL_W = 245
CANONICAL_H = 342
DEFAULT_ART_BOX = (0.08, 0.12, 0.92, 0.52)


@dataclass(frozen=True)
class SpatialConfig:
    full_w: int = 8
    full_h: int = 12
    use_art_box: bool = True
    art_w: int = 6
    art_h: int = 4
    art_box: tuple[float, float, float, float] = DEFAULT_ART_BOX
    art_weight: float = 0.85
    norm_mode: str = "per_channel_chroma"  # "per_channel" | "joint" | "per_channel_chroma"
    chroma_weight: float = 0.35
    eps: float = 1e-3
    resample: str = "box"  # "box" (exact integer box-avg) | "bilinear"
    quant_mode: str = "fixed"  # "per_vec_max" | "fixed"
    quant_scale: float = 127.0  # used when quant_mode == "fixed"

    @property
    def dim(self) -> int:
        d = self.full_w * self.full_h * 3
        if self.norm_mode == "per_channel_chroma":
            d += 3
        if self.use_art_box and self.art_w > 0 and self.art_h > 0:
            d += self.art_w * self.art_h * 3
            if self.norm_mode == "per_channel_chroma":
                d += 3
        return d

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "canonicalSize": [CANONICAL_W, CANONICAL_H],
            "fullGrid": [self.full_w, self.full_h],
            "useArtBox": self.use_art_box,
            "artGrid": [self.art_w, self.art_h] if self.use_art_box else None,
            "artBox": list(self.art_box) if self.use_art_box else None,
            "artWeight": self.art_weight if self.use_art_box else 0.0,
            "normMode": self.norm_mode,
            "chromaWeight": self.chroma_weight if self.norm_mode == "per_channel_chroma" else 0.0,
            "eps": self.eps,
            "resample": self.resample,
            "quantMode": self.quant_mode,
            "quantScale": self.quant_scale if self.quant_mode == "fixed" else 127.0,
            "layoutOrder": "row_major_hwc_rgb",
        }

    @classmethod
    def from_manifest_dict(cls, d: dict[str, Any]) -> "SpatialConfig":
        fg = d["fullGrid"]
        use_art = bool(d.get("useArtBox", False))
        ag = d.get("artGrid") or [0, 0]
        ab = tuple(d.get("artBox") or DEFAULT_ART_BOX)
        return cls(
            full_w=int(fg[0]),
            full_h=int(fg[1]),
            use_art_box=use_art,
            art_w=int(ag[0]),
            art_h=int(ag[1]),
            art_box=(float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3])),
            art_weight=float(d.get("artWeight", 0.85)),
            norm_mode=str(d.get("normMode", "per_channel")),
            chroma_weight=float(d.get("chromaWeight", 0.35)),
            eps=float(d.get("eps", 1e-3)),
            resample=str(d.get("resample", "box")),
            quant_mode=str(d.get("quantMode", "per_vec_max")),
            quant_scale=float(d.get("quantScale", 512.0)),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# Canonical default config — updated after bakeoff_v2 confirms winner.
DEFAULT_SPATIAL_CONFIG = SpatialConfig()


def _exact_box_grid_rgb(
    rgb: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    gw: int,
    gh: int,
) -> np.ndarray:
    """Exact integer-bounded box-averaged RGB grid of shape (gh, gw, 3) float32 in [0, 255].

    Bin boundaries match JS integer math verbatim:
        ry0 = y0 + Math.floor((r * rh) / gh)
        ry1 = Math.max(ry0 + 1, y0 + Math.floor(((r + 1) * rh) / gh))
        cx0 = x0 + Math.floor((c * rw) / gw)
        cx1 = Math.max(cx0 + 1, x0 + Math.floor(((c + 1) * rw) / gw))
    """
    h, w, _ = rgb.shape
    x0 = max(0, min(x0, w - 1))
    x1 = max(x0 + 1, min(x1, w))
    y0 = max(0, min(y0, h - 1))
    y1 = max(y0 + 1, min(y1, h))
    rw = x1 - x0
    rh = y1 - y0
    sub = rgb[y0:y1, x0:x1].astype(np.float64, copy=False)

    # Row bin sums via exact slices, then column bin sums -> fast & bit-exact
    row_means = np.empty((gh, rw, 3), dtype=np.float64)
    for r in range(gh):
        ry0 = (r * rh) // gh
        ry1 = max(ry0 + 1, ((r + 1) * rh) // gh)
        row_means[r] = sub[ry0:ry1].mean(axis=0)

    grid = np.empty((gh, gw, 3), dtype=np.float64)
    for c in range(gw):
        cx0 = (c * rw) // gw
        cx1 = max(cx0 + 1, ((c + 1) * rw) // gw)
        grid[:, c, :] = row_means[:, cx0:cx1, :].mean(axis=1)

    return grid.astype(np.float32)


def _bilinear_grid_rgb(
    img_rgb: Image.Image,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    gw: int,
    gh: int,
) -> np.ndarray:
    """PIL bilinear downsampled RGB grid of shape (gh, gw, 3) float32 in [0, 255]."""
    crop = img_rgb.crop((x0, y0, x1, y1)) if (x0, y0, x1, y1) != (0, 0, img_rgb.width, img_rgb.height) else img_rgb
    resized = crop.resize((gw, gh), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def _normalize_grid(grid: np.ndarray, norm_mode: str, eps: float, chroma_weight: float) -> np.ndarray:
    """Normalize a (gh, gw, 3) float32 RGB grid into a 1D float32 feature vector."""
    # Scale to [0, 1] first so eps=1e-3 has consistent physical meaning across JS/Python
    g = grid.astype(np.float64) * (1.0 / 255.0)
    flat = g.reshape(-1, 3)

    if norm_mode == "per_channel":
        mean = flat.mean(axis=0, keepdims=True)
        std = flat.std(axis=0, keepdims=True)
        z = (flat - mean) / np.maximum(std, eps)
        return z.reshape(-1).astype(np.float32)

    if norm_mode == "joint":
        mean = float(flat.mean())
        std = float(flat.std())
        z = (flat - mean) / max(std, eps)
        return z.reshape(-1).astype(np.float32)

    if norm_mode == "per_channel_chroma":
        c_mean = flat.mean(axis=0)
        c_std = flat.std(axis=0)
        z = (flat - c_mean[None, :]) / np.maximum(c_std[None, :], eps)
        # Relative hue/chroma preserved against global brightness shift
        g_mean = float(flat.mean())
        g_std = max(float(flat.std()), eps)
        chroma = ((c_mean - g_mean) / g_std) * (chroma_weight * np.sqrt(flat.shape[0]))
        return np.concatenate([z.reshape(-1), chroma], axis=0).astype(np.float32)

    raise ValueError(f"Unknown spatial norm_mode: {norm_mode}")


def compute_spatial_float(
    img: Image.Image,
    config: SpatialConfig = DEFAULT_SPATIAL_CONFIG,
) -> np.ndarray:
    """Compute L2-normalized float32 spatial layout descriptor of shape (config.dim,)."""
    rgb_img = img.convert("RGB")
    if rgb_img.size != (CANONICAL_W, CANONICAL_H):
        rgb_img = rgb_img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)

    w, h = CANONICAL_W, CANONICAL_H
    if config.resample == "box":
        rgb = np.asarray(rgb_img, dtype=np.uint8)
        full_grid = _exact_box_grid_rgb(rgb, 0, 0, w, h, config.full_w, config.full_h)
    elif config.resample == "bilinear":
        rgb = None
        full_grid = _bilinear_grid_rgb(rgb_img, 0, 0, w, h, config.full_w, config.full_h)
    else:
        raise ValueError(f"Unknown resample mode: {config.resample}")

    parts = [_normalize_grid(full_grid, config.norm_mode, config.eps, config.chroma_weight)]

    if config.use_art_box and config.art_w > 0 and config.art_h > 0:
        bx0, by0, bx1, by1 = config.art_box
        ax0 = int(round(bx0 * w))
        ax1 = int(round(bx1 * w))
        ay0 = int(round(by0 * h))
        ay1 = int(round(by1 * h))
        if config.resample == "box":
            assert rgb is not None
            art_grid = _exact_box_grid_rgb(rgb, ax0, ay0, ax1, ay1, config.art_w, config.art_h)
        else:
            art_grid = _bilinear_grid_rgb(rgb_img, ax0, ay0, ax1, ay1, config.art_w, config.art_h)
        art_vec = _normalize_grid(art_grid, config.norm_mode, config.eps, config.chroma_weight)
        # Scale artwork sub-box so its L2 energy relative to full card matches art_weight
        full_norm = float(np.linalg.norm(parts[0]))
        art_norm = float(np.linalg.norm(art_vec))
        if art_norm > 1e-12 and full_norm > 1e-12:
            art_vec = art_vec * (config.art_weight * (full_norm / art_norm))
        parts.append(art_vec.astype(np.float32))

    vec = np.concatenate(parts, axis=0).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-12)


def quantize_spatial_int8(
    vec: np.ndarray,
    config: SpatialConfig = DEFAULT_SPATIAL_CONFIG,
) -> np.ndarray:
    """Quantize a unit float32 spatial descriptor (D,) or (N, D) into int8."""
    arr = np.asarray(vec, dtype=np.float32)
    if config.quant_mode == "per_vec_max":
        if arr.ndim == 1:
            max_abs = float(np.max(np.abs(arr)))
            scale = 127.0 / max(max_abs, 1e-6)
            return np.clip(np.rint(arr * scale), -127, 127).astype(np.int8)
        max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
        scale = 127.0 / np.maximum(max_abs, 1e-6)
        return np.clip(np.rint(arr * scale), -127, 127).astype(np.int8)

    if config.quant_mode == "fixed":
        return np.clip(np.rint(arr * config.quant_scale), -127, 127).astype(np.int8)

    raise ValueError(f"Unknown quant_mode: {config.quant_mode}")


def compute_spatial_int8(
    img: Image.Image,
    config: SpatialConfig = DEFAULT_SPATIAL_CONFIG,
) -> np.ndarray:
    """Compute INT8-quantized spatial layout descriptor of shape (config.dim,)."""
    return quantize_spatial_int8(compute_spatial_float(img, config=config), config=config)


def dequantize_spatial_matrix(index_i8: np.ndarray) -> np.ndarray:
    """Convert stored int8 spatial index (N, D) into L2-normalized float32 matrix (N, D)."""
    f32 = index_i8.astype(np.float32)
    norms = np.linalg.norm(f32, axis=1, keepdims=True)
    return f32 / np.maximum(norms, 1e-12)


def score_spatial_index(query_unit_f32: np.ndarray, index_unit_f32: np.ndarray) -> np.ndarray:
    """Compute cosine similarity in [-1, 1] (clipped to [0, 1]) against normalized spatial matrix."""
    return np.clip(index_unit_f32 @ query_unit_f32.astype(np.float32), 0.0, 1.0).astype(np.float32)
