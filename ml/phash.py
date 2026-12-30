"""Multi-zone perceptual hash (dHash) and 2x2 color signature.

Exact 28-byte layout per CONTRACTS.md (100% bit-exact parity with docs/js/scanner-engine.js):
  - Bytes 0..7   (8 bytes = 64 bits): Full-card dHash (9x8 grayscale luminance horizontal gradient, MSB first)
  - Bytes 8..15  (8 bytes = 64 bits): Artwork-box dHash (x: 0.08..0.92, y: 0.12..0.52, 9x8 grayscale, MSB first)
  - Bytes 16..27 (12 bytes): 2x2 grid mean RGB (TL, TR, BL, BR; each [R, G, B] uint8 0..255)
"""

from __future__ import annotations

import numpy as np
from PIL import Image

CANONICAL_W = 245
CANONICAL_H = 342
PHASH_BYTES = 28

# Precompute 256-entry popcount lookup table for fast Hamming distance
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _dhash_region_rgb(rgb: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Compute 8-byte (64-bit) horizontal dHash over an RGB sub-region using exact box-averaging.

    Matches the JavaScript implementation bit-for-bit (no library-dependent resample kernels).
    """
    h, w, _ = rgb.shape
    x0 = max(0, min(x0, w - 1))
    x1 = max(x0 + 1, min(x1, w))
    y0 = max(0, min(y0, h - 1))
    y1 = max(y0 + 1, min(y1, h))
    rw = x1 - x0
    rh = y1 - y0

    # Rec. 601 luminance
    sub = rgb[y0:y1, x0:x1]
    luma = (
        0.299 * sub[:, :, 0].astype(np.float64)
        + 0.587 * sub[:, :, 1].astype(np.float64)
        + 0.114 * sub[:, :, 2].astype(np.float64)
    )

    grid = np.empty((8, 9), dtype=np.float64)
    for r in range(8):
        ry0 = (r * rh) // 8
        ry1 = max(ry0 + 1, ((r + 1) * rh) // 8)
        for c in range(9):
            cx0 = (c * rw) // 9
            cx1 = max(cx0 + 1, ((c + 1) * rw) // 9)
            grid[r, c] = luma[ry0:ry1, cx0:cx1].mean()

    out = np.zeros(8, dtype=np.uint8)
    for r in range(8):
        byte_val = 0
        for c in range(8):
            if grid[r, c] > grid[r, c + 1]:
                byte_val |= 1 << (7 - c)
        out[r] = byte_val
    return out


def compute_phash_bytes(img: Image.Image) -> np.ndarray:
    """Compute the 28-byte multi-zone pHash + 2x2 color fingerprint for a card image.

    Accepts any PIL Image; converts to RGB (resizing only if not already near canonical aspect).
    Returns uint8 ndarray of shape (28,).
    """
    rgb_img = img.convert("RGB")
    if rgb_img.size != (CANONICAL_W, CANONICAL_H):
        # Match canonical 245x342 geometry so box bin boundaries are identical everywhere
        rgb_img = rgb_img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    h, w, _ = rgb.shape

    out = np.empty(PHASH_BYTES, dtype=np.uint8)
    # Bytes 0..7: full-card dHash
    out[0:8] = _dhash_region_rgb(rgb, 0, 0, w, h)

    # Bytes 8..15: artwork-box dHash (x: 0.08..0.92, y: 0.12..0.52)
    ax0 = int(round(0.08 * w))
    ax1 = int(round(0.92 * w))
    ay0 = int(round(0.12 * h))
    ay1 = int(round(0.52 * h))
    out[8:16] = _dhash_region_rgb(rgb, ax0, ay0, ax1, ay1)

    # Bytes 16..27: 2x2 grid mean RGB (TL, TR, BL, BR)
    mid_y = h // 2
    mid_x = w // 2
    quads = (
        rgb[0:mid_y, 0:mid_x],
        rgb[0:mid_y, mid_x:w],
        rgb[mid_y:h, 0:mid_x],
        rgb[mid_y:h, mid_x:w],
    )
    offset = 16
    for q in quads:
        means = np.rint(q.reshape(-1, 3).mean(axis=0)).clip(0, 255).astype(np.uint8)
        out[offset : offset + 3] = means
        offset += 3

    return out


def score_phash_index(query_bytes: np.ndarray, index_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized pHash similarity and color similarity against the full index.

    Args:
        query_bytes: uint8 array of shape (28,)
        index_matrix: uint8 array of shape (N, 28)

    Returns:
        (phash_sim, color_sim): two float32 arrays of shape (N,) in [0, 1].
            phash_sim weights full-card dHash (0.45) + artwork-box dHash (0.55).
            color_sim is 1 - mean_abs_rgb_diff / 255.0 across the 12 color bytes.
    """
    q = np.asarray(query_bytes, dtype=np.uint8)
    xor_full = np.bitwise_xor(index_matrix[:, 0:8], q[0:8])
    ham_full = _POPCOUNT_LUT[xor_full].sum(axis=1, dtype=np.float32)  # 0..64

    xor_art = np.bitwise_xor(index_matrix[:, 8:16], q[8:16])
    ham_art = _POPCOUNT_LUT[xor_art].sum(axis=1, dtype=np.float32)  # 0..64

    sim_full = 1.0 - (ham_full / 64.0)
    sim_art = 1.0 - (ham_art / 64.0)
    phash_sim = (0.45 * sim_full + 0.55 * sim_art).astype(np.float32)

    color_diff = np.abs(
        index_matrix[:, 16:28].astype(np.float32) - q[16:28].astype(np.float32)
    ).mean(axis=1)
    color_sim = np.clip(1.0 - (color_diff / 255.0), 0.0, 1.0).astype(np.float32)

    return phash_sim, color_sim
