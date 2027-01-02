"""Pure Python (NumPy + Pillow) multi-card quadrilateral detector and perspective warper.

V2 upgrades (100% dual-parity with docs/js/quad-detector.js):
- Multi-pathway segmentation: edge-enclosed flood-fill, border-color deviation,
  chroma/saturation foreground (separates cards from dark desks, white paper & glare beams),
  Otsu adaptive luminance, and local-mean binder-pocket separator (splits 12-card binder pages)
- Coarse Pyramid Pass (work_max_side=160, edge_sup>=0.18) triggered when image quality
  reports isBlurry OR normal pass returns fallback / conf < 0.55 — rescues heavily defocused
  webcam & motion-blurred photos with zero latency/regression impact on crisp photos
- Green-Ring Trust Mode (ring_aligned=True): prevents partial interior boxes, white slab
  headers, or blurry edges from slicing cards aligned in the 2.5:3.5 camera ring; accepts
  only well-centered full-card quads (score>=0.68, areaFrac>=0.42, 0.56<=aspect<=0.84,
  dist_center<=0.20), otherwise returns clean 8%-trimmed inner-ring crop (conf=0.72,
  source="ring-trust"), plus attaches optional `ring_crop` fallback when quad conf < 0.82
- Interior texture validation, card-back blue-oval penalty, PSA/CGC/BGS slab inner-card
  extraction, and content-verified tight-scan guard
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from ml.enhance import measure_image_quality

CANONICAL_W = 245
CANONICAL_H = 342
CARD_ASPECT = CANONICAL_W / CANONICAL_H  # 0.716374
OCR_HI_RES_MIN_WIDTH = 260.0

COARSE_WORK_MAX_SIDE = 160
RING_TRUST_TRIM_FRAC = 0.08
RING_TRUST_MIN_SCORE = 0.68
RING_TRUST_MIN_AREA = 0.42
RING_TRUST_MIN_ASPECT = 0.56
RING_TRUST_MAX_ASPECT = 0.84
RING_TRUST_MAX_DIST_CENTER = 0.20
RING_TRUST_FALLBACK_CONF = 0.72
RING_ALT_CROP_CONF_THRESHOLD = 0.82
LANDSCAPE_QUAD_RATIO = 1.18
ALT_CROP_CONF_THRESHOLD = 0.72
ALT_CROP_MIN_BBOX_AREA = 0.28
ALT_CENTER_FRAC = 0.80
ALT_FULL_TRIM_FRAC = 0.04
EDGE_PROJ_WORK_MAX_SIDE = 160
EDGE_PROJ_TRIGGER_CONF = 0.56
EDGE_PROJ_ACCEPT_SCORE = 1.01
EDGE_PROJ_EMPTY_ACCEPT_SCORE = 0.90


def _load_pil(image_path_or_pil: Any) -> Image.Image:
    if isinstance(image_path_or_pil, Image.Image):
        img = image_path_or_pil
    else:
        img = Image.open(image_path_or_pil)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    return img.convert("RGB")


def _box_blur3(arr: np.ndarray) -> np.ndarray:
    """Fast 3x3 Gaussian-like blur ([1,2,1]/4 separable)."""
    p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    h = 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]
    v = 0.25 * h[:-2, :] + 0.5 * h[1:-1, :] + 0.25 * h[2:, :]
    return v


def _box_mean(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast O(HW) 2D box mean via integral image."""
    h, w = arr.shape
    r = max(1, min(radius, min(h, w) // 2))
    p = np.pad(arr.astype(np.float64), ((r, r), (r, r)), mode="edge")
    cs_h = np.zeros((p.shape[0], p.shape[1] + 1), dtype=np.float64)
    np.cumsum(p, axis=1, out=cs_h[:, 1:])
    win = 2 * r + 1
    row_mean = (cs_h[:, win:] - cs_h[:, :-win]) / float(win)
    cs_v = np.zeros((row_mean.shape[0] + 1, row_mean.shape[1]), dtype=np.float64)
    np.cumsum(row_mean, axis=0, out=cs_v[1:, :])
    return ((cs_v[win:, :] - cs_v[:-win, :]) / float(win)).astype(np.float32)


def _otsu_threshold(luma: np.ndarray) -> float:
    """Compute Otsu threshold on [0..255] grayscale array."""
    hist, _ = np.histogram(np.clip(luma, 0, 255), bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 128.0
    bins = np.arange(256, dtype=np.float64)
    sum_total = float(np.dot(bins, hist))
    w_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    best_t = 128
    for t in range(256):
        w_bg += hist[t]
        if w_bg <= 0:
            continue
        w_fg = total - w_bg
        if w_fg <= 0:
            break
        sum_bg += t * hist[t]
        m_bg = sum_bg / w_bg
        m_fg = (sum_total - sum_bg) / w_fg
        var_between = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_t = t
    return float(best_t)


def _dilate3(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = mask
    for _ in range(iterations):
        p = np.pad(out, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        out = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
            | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
            | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
        )
    return out


def _erode3(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = mask
    for _ in range(iterations):
        p = np.pad(out, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        out = (
            p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
            & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
            & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
        )
    return out


def _compute_gradients(rgb: np.ndarray, skip_preblur: bool = False) -> np.ndarray:
    """Combined luminance + max-channel color Sobel gradient magnitude."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    if not skip_preblur:
        r = _box_blur3(r)
        g = _box_blur3(g)
        b = _box_blur3(b)
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    def sobel(ch: np.ndarray) -> np.ndarray:
        p = np.pad(ch, ((1, 1), (1, 1)), mode="edge")
        gx = (
            -p[:-2, :-2] + p[:-2, 2:]
            - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
            - p[2:, :-2] + p[2:, 2:]
        )
        gy = (
            -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
            + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
        )
        return np.hypot(gx, gy) * 0.25

    gl = sobel(luma)
    gc = np.maximum(np.maximum(sobel(r), sobel(g)), sobel(b))
    return np.maximum(gl, 0.85 * gc)


def _flood_background_from_edges(blocked: np.ndarray) -> np.ndarray:
    """Return boolean mask of pixels reachable from image border without crossing blocked pixels."""
    h, w = blocked.shape
    visited = np.zeros((h, w), dtype=np.bool_)
    q: deque[tuple[int, int]] = deque()

    for x in range(w):
        if not blocked[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if not blocked[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(1, h - 1):
        if not blocked[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if not blocked[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        if cy > 0 and not visited[cy - 1, cx] and not blocked[cy - 1, cx]:
            visited[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < h and not visited[cy + 1, cx] and not blocked[cy + 1, cx]:
            visited[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and not visited[cy, cx - 1] and not blocked[cy, cx - 1]:
            visited[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < w and not visited[cy, cx + 1] and not blocked[cy, cx + 1]:
            visited[cy, cx + 1] = True
            q.append((cy, cx + 1))
    return visited


def _connected_components(mask: np.ndarray, min_area: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Fast BFS connected components returning list of (area, ys, xs) for boundary pixels of each component."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=np.bool_)
    comps: list[tuple[int, np.ndarray, np.ndarray]] = []

    p = np.pad(mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    is_boundary = mask & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])

    ys_true, xs_true = np.nonzero(mask)
    if len(ys_true) < min_area:
        return comps

    for sy, sx in zip(ys_true.tolist(), xs_true.tolist()):
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        area = 0
        by: list[int] = []
        bx: list[int] = []
        while q:
            cy, cx = q.popleft()
            area += 1
            if is_boundary[cy, cx]:
                by.append(cy)
                bx.append(cx)
            if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                q.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                q.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                q.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                q.append((cy, cx + 1))
        if area >= min_area and len(bx) >= 12:
            comps.append((area, np.asarray(by, dtype=np.float64), np.asarray(bx, dtype=np.float64)))
    return comps


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull. Input (N, 2) [x, y], returns CCW hull (M, 2)."""
    pts = sorted({(float(p[0]), float(p[1])) for p in points})
    if len(pts) <= 3:
        return np.asarray(pts, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _polygon_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _min_area_rect(hull: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute minimum-area bounding rectangle of a convex hull. Returns (4x2 corners, area)."""
    n = len(hull)
    if n < 3:
        return hull, 0.0
    best_area = float("inf")
    best_quad = None
    for i in range(n):
        p1 = hull[i]
        p2 = hull[(i + 1) % n]
        edge = p2 - p1
        elen = math.hypot(edge[0], edge[1])
        if elen < 1e-9:
            continue
        ux, uy = edge[0] / elen, edge[1] / elen
        vx, vy = -uy, ux
        proj_u = hull[:, 0] * ux + hull[:, 1] * uy
        proj_v = hull[:, 0] * vx + hull[:, 1] * vy
        min_u, max_u = float(proj_u.min()), float(proj_u.max())
        min_v, max_v = float(proj_v.min()), float(proj_v.max())
        area = (max_u - min_u) * (max_v - min_v)
        if area < best_area:
            best_area = area
            corners_uv = [(min_u, min_v), (max_u, min_v), (max_u, max_v), (min_u, max_v)]
            best_quad = np.array(
                [[u * ux + v * vx, u * uy + v * vy] for (u, v) in corners_uv],
                dtype=np.float64,
            )
    return best_quad, best_area


def _simplify_hull_to_quad(hull: np.ndarray, min_opp_ratio: float = 0.0) -> np.ndarray | None:
    """Reduce convex hull to 4 corners by iteratively merging collinear or lowest-area vertices."""
    pts = [p.copy() for p in hull]
    if len(pts) < 4:
        return None

    changed = True
    while changed and len(pts) > 4:
        changed = False
        n = len(pts)
        for i in range(n):
            p_prev = pts[(i - 1) % n]
            p_curr = pts[i]
            p_next = pts[(i + 1) % n]
            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            n1 = math.hypot(v1[0], v1[1])
            n2 = math.hypot(v2[0], v2[1])
            if n1 < 1e-6 or n2 < 1e-6:
                pts.pop(i)
                changed = True
                break
            cos_a = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
            if cos_a > 0.992:
                pts.pop(i)
                changed = True
                break

    while len(pts) > 4:
        n = len(pts)
        best_idx = 0
        best_loss = float("inf")
        for i in range(n):
            a = pts[(i - 1) % n]
            b = pts[i]
            c = pts[(i + 1) % n]
            loss = 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if loss < best_loss:
                best_loss = loss
                best_idx = i
        pts.pop(best_idx)

    quad = np.asarray(pts, dtype=np.float64)
    for i in range(4):
        a = quad[(i - 1) % 4] - quad[i]
        b = quad[(i + 1) % 4] - quad[i]
        na = math.hypot(a[0], a[1])
        nb = math.hypot(b[0], b[1])
        if na < 5.0 or nb < 5.0:
            return None
        cos_t = max(-1.0, min(1.0, (a[0] * b[0] + a[1] * b[1]) / (na * nb)))
        deg = math.degrees(math.acos(cos_t))
        if deg < 50.0 or deg > 130.0:
            return None
    if min_opp_ratio > 0.0:
        # In multi-card flat-lay photos, reject lopsided notched trapezoids (fall back to min_area_rect)
        e0 = math.hypot(quad[1, 0] - quad[0, 0], quad[1, 1] - quad[0, 1])
        e1 = math.hypot(quad[2, 0] - quad[1, 0], quad[2, 1] - quad[1, 1])
        e2 = math.hypot(quad[3, 0] - quad[2, 0], quad[3, 1] - quad[2, 1])
        e3 = math.hypot(quad[0, 0] - quad[3, 0], quad[0, 1] - quad[3, 1])
        if min(e0, e2) / max(e0, e2, 1e-6) < min_opp_ratio or min(e1, e3) / max(e1, e3, 1e-6) < min_opp_ratio:
            return None
    return quad


def order_quad_portrait(quad: np.ndarray) -> tuple[np.ndarray, bool]:
    """Order 4 points as [TL, TR, BR, BL] clockwise in image coords (y down).

    Returns (ordered_quad, was_rotated_90). If the quad is landscape (width > height * 1.15),
    rotates corners 90 deg so the warped output is portrait (height >= width).
    """
    pts = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    cx, cy = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    pts = pts[np.argsort(angles)]
    tl_idx = int(np.argmin(pts[:, 0] + pts[:, 1]))
    pts = np.roll(pts, -tl_idx, axis=0)

    v_top = pts[1] - pts[0]
    v_left = pts[3] - pts[0]
    if v_top[0] * v_left[1] - v_top[1] * v_left[0] < 0:
        pts = np.array([pts[0], pts[3], pts[2], pts[1]], dtype=np.float64)

    w_est = 0.5 * (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3]))
    h_est = 0.5 * (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1]))
    was_rotated = False
    if w_est > h_est * 1.15:
        pts = np.array([pts[1], pts[2], pts[3], pts[0]], dtype=np.float64)
        was_rotated = True
    return pts, was_rotated


def _quad_edge_support(quad: np.ndarray, grad: np.ndarray, grad_thresh: float) -> float:
    """Measure fraction of sample points along the 4 edges that have strong interior gradient within 2px."""
    h, w = grad.shape
    hits = 0
    total = 0
    for i in range(4):
        p1 = quad[i]
        p2 = quad[(i + 1) % 4]
        for t in np.linspace(0.08, 0.92, 18):
            x = int(round(p1[0] + t * (p2[0] - p1[0])))
            y = int(round(p1[1] + t * (p2[1] - p1[1])))
            total += 1
            if 2 <= x < w - 2 and 2 <= y < h - 2:
                y0, y1 = max(1, y - 2), min(h - 1, y + 3)
                x0, x1 = max(1, x - 2), min(w - 1, x + 3)
                if float(grad[y0:y1, x0:x1].max()) >= grad_thresh:
                    hits += 1
    return hits / max(total, 1)


def _quad_edges_touching_frame(quad: np.ndarray, w: int, h: int, frac: float = 0.025) -> int:
    mx = max(3.0, w * frac)
    my = max(3.0, h * frac)
    touches = 0
    if quad[:, 0].min() <= mx:
        touches += 1
    if quad[:, 0].max() >= w - 1 - mx:
        touches += 1
    if quad[:, 1].min() <= my:
        touches += 1
    if quad[:, 1].max() >= h - 1 - my:
        touches += 1
    return touches


def _quad_interior_stats(quad: np.ndarray, rgb: np.ndarray, grad: np.ndarray) -> tuple[float, float, float, bool]:
    """Sample a 12x16 bilinear grid inside the quad (inset 12%) to measure visual texture & card-back likelihood.

    Returns (mean_grad, mean_rgb_std, mean_chroma, looks_like_card_back).
    """
    h, w, _ = rgb.shape
    tl, tr, br, bl = quad[0], quad[1], quad[2], quad[3]
    us = np.linspace(0.12, 0.88, 12)
    vs = np.linspace(0.12, 0.88, 16)
    uu, vv = np.meshgrid(us, vs)  # (16, 12)
    pts = (
        (1.0 - uu)[..., None] * (1.0 - vv)[..., None] * tl
        + uu[..., None] * (1.0 - vv)[..., None] * tr
        + uu[..., None] * vv[..., None] * br
        + (1.0 - uu)[..., None] * vv[..., None] * bl
    )
    xs = np.clip(np.rint(pts[:, :, 0]).astype(np.int32), 0, w - 1)
    ys = np.clip(np.rint(pts[:, :, 1]).astype(np.int32), 0, h - 1)

    samp_rgb = rgb[ys, xs].astype(np.float32)  # (16, 12, 3)
    samp_grad = grad[ys, xs]
    mean_grad = float(samp_grad.mean())
    mean_rgb_std = float(samp_rgb.reshape(-1, 3).std(axis=0).mean())
    chroma = samp_rgb.max(axis=2) - samp_rgb.min(axis=2)
    mean_chroma = float(chroma.mean())

    r, g, b = samp_rgb[:, :, 0], samp_rgb[:, :, 1], samp_rgb[:, :, 2]
    blue_mask = (b > r + 22.0) & (b > g + 8.0) & (b > 70.0) & (r < 135.0)
    blue_frac = float(blue_mask.mean())

    rim_u = np.concatenate([np.linspace(0.1, 0.9, 10), np.linspace(0.1, 0.9, 10), np.full(10, 0.04), np.full(10, 0.96)])
    rim_v = np.concatenate([np.full(10, 0.04), np.full(10, 0.96), np.linspace(0.1, 0.9, 10), np.linspace(0.1, 0.9, 10)])
    rpts = (
        (1.0 - rim_u)[:, None] * (1.0 - rim_v)[:, None] * tl
        + rim_u[:, None] * (1.0 - rim_v)[:, None] * tr
        + rim_u[:, None] * rim_v[:, None] * br
        + (1.0 - rim_u)[:, None] * rim_v[:, None] * bl
    )
    rxs = np.clip(np.rint(rpts[:, 0]).astype(np.int32), 0, w - 1)
    rys = np.clip(np.rint(rpts[:, 1]).astype(np.int32), 0, h - 1)
    rim_rgb = rgb[rys, rxs].astype(np.float32)
    # Require true deep-navy card-back rim (never cyan Water-type front cards or cool-lit acrylic borders)
    rim_blue = float(
        (
            (rim_rgb[:, 2] > rim_rgb[:, 0] + 24.0)
            & (rim_rgb[:, 2] > rim_rgb[:, 1] + 14.0)
            & (rim_rgb[:, 0] < 110.0)
            & (rim_rgb[:, 2] > 65.0)
        ).mean()
    )
    looks_like_back = (blue_frac >= 0.42 and rim_blue >= 0.55) or (blue_frac >= 0.58 and rim_blue >= 0.35)

    return mean_grad, mean_rgb_std, mean_chroma, looks_like_back


def _quad_bbox_iou(q1: np.ndarray, q2: np.ndarray) -> float:
    x1a, y1a = q1[:, 0].min(), q1[:, 1].min()
    x2a, y2a = q1[:, 0].max(), q1[:, 1].max()
    x1b, y1b = q2[:, 0].min(), q2[:, 1].min()
    x2b, y2b = q2[:, 0].max(), q2[:, 1].max()
    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(1e-6, (x2a - x1a) * (y2a - y1a))
    ab = max(1e-6, (x2b - x1b) * (y2b - y1b))
    return inter / (aa + ab - inter)


def _quad_center_inside(q_inner: np.ndarray, q_outer: np.ndarray) -> bool:
    cx, cy = q_inner.mean(axis=0)
    return (
        q_outer[:, 0].min() <= cx <= q_outer[:, 0].max()
        and q_outer[:, 1].min() <= cy <= q_outer[:, 1].max()
    )


def _quad_metrics_orig(quad_orig: np.ndarray, orig_w: int, orig_h: int) -> tuple[float, float, float]:
    """Return (area_frac, aspect, dist_center) for a quad in original image coordinates."""
    w_est = 0.5 * (np.linalg.norm(quad_orig[1] - quad_orig[0]) + np.linalg.norm(quad_orig[2] - quad_orig[3]))
    h_est = 0.5 * (np.linalg.norm(quad_orig[3] - quad_orig[0]) + np.linalg.norm(quad_orig[2] - quad_orig[1]))
    aspect = float(w_est / max(h_est, 1e-6))
    area_frac = float(_polygon_area(quad_orig) / max(1.0, float(orig_w * orig_h)))
    cx_n = float(quad_orig[:, 0].mean()) / max(1.0, float(orig_w))
    cy_n = float(quad_orig[:, 1].mean()) / max(1.0, float(orig_h))
    dist_center = math.hypot(cx_n - 0.5, cy_n - 0.5)
    return area_frac, aspect, dist_center


def _solve_perspective_coeffs(src_quad: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Solve 8 perspective coeffs mapping dst (u,v) in [0..out_w, 0..out_h] -> src (x,y)."""
    src = np.asarray(src_quad, dtype=np.float64).reshape(4, 2)
    dst = np.array(
        [[0.0, 0.0], [float(out_w), 0.0], [float(out_w), float(out_h)], [0.0, float(out_h)]],
        dtype=np.float64,
    )
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i in range(4):
        u, v = dst[i]
        x, y = src[i]
        A[2 * i] = [u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x]
        b[2 * i] = x
        A[2 * i + 1] = [0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y]
        b[2 * i + 1] = y
    return np.linalg.solve(A, b)


def _map_dst_point_to_src(coeffs: np.ndarray, u: float, v: float) -> list[float]:
    a, b, c, d, e, f, g, h = coeffs
    denom = g * u + h * v + 1.0
    return [float((a * u + b * v + c) / denom), float((d * u + e * v + f) / denom)]


def warp_card_quad(
    img: Image.Image,
    quad: np.ndarray | list[list[float]],
    out_w: int = CANONICAL_W,
    out_h: int = CANONICAL_H,
) -> Image.Image:
    """Perspective-warp an ordered [TL, TR, BR, BL] quad to canonical out_w x out_h RGB PIL Image."""
    coeffs = _solve_perspective_coeffs(np.asarray(quad, dtype=np.float64), out_w, out_h)
    return img.convert("RGB").transform(
        (out_w, out_h),
        Image.Transform.PERSPECTIVE,
        coeffs.tolist(),
        resample=Image.Resampling.BICUBIC,
    )


def _maybe_extract_slab_inner_quad(
    orig_img: Image.Image,
    quad_orig: np.ndarray,
    warped_crop: Image.Image,
) -> tuple[np.ndarray, Image.Image, bool]:
    """Detect PSA / CGC / BGS graded slab header labels and re-project directly onto the inner card."""
    w_est = 0.5 * (np.linalg.norm(quad_orig[1] - quad_orig[0]) + np.linalg.norm(quad_orig[2] - quad_orig[3]))
    h_est = 0.5 * (np.linalg.norm(quad_orig[3] - quad_orig[0]) + np.linalg.norm(quad_orig[2] - quad_orig[1]))
    if h_est < 40:
        return quad_orig, warped_crop, False
    aspect = w_est / h_est
    if not (0.50 <= aspect <= 0.69):
        return quad_orig, warped_crop, False

    arr = np.asarray(warped_crop, dtype=np.float32)  # (342, 245, 3)
    H, W, _ = arr.shape
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    chroma = arr.max(axis=2) - arr.min(axis=2)

    hdr_y0, hdr_y1 = int(0.05 * H), int(0.20 * H)
    hdr_x0, hdr_x1 = int(0.14 * W), int(0.86 * W)
    hdr_luma = luma[hdr_y0:hdr_y1, hdr_x0:hdr_x1]
    hdr_chroma = chroma[hdr_y0:hdr_y1, hdr_x0:hdr_x1]

    body_y0, body_y1 = int(0.32 * H), int(0.86 * H)
    body_luma = luma[body_y0:body_y1, hdr_x0:hdr_x1]
    body_chroma = chroma[body_y0:body_y1, hdr_x0:hdr_x1]

    white_luma_thr = max(100.0, min(145.0, float(np.percentile(luma, 60))))
    hdr_white_frac = float(((hdr_luma >= white_luma_thr) & (hdr_chroma <= 48.0)).mean())
    body_white_frac = float(((body_luma >= white_luma_thr) & (body_chroma <= 48.0)).mean())
    hdr_mean_luma = float(hdr_luma.mean())
    hdr_med_chroma = float(np.median(hdr_chroma))

    inner_hdr = arr[int(0.08 * H) : int(0.18 * H), int(0.16 * W) : int(0.84 * W)]
    hdr_bg_std = float(np.std(inner_hdr[:, :, 2] - inner_hdr[:, :, 1]))

    is_slab_header_neutral = (
        hdr_white_frac >= 0.38
        and hdr_mean_luma >= 95.0
        and hdr_med_chroma <= 40.0
        and hdr_bg_std <= 14.6
        and (
            hdr_white_frac >= body_white_frac + 0.12
            or hdr_mean_luma >= float(body_luma.mean()) + 14.0
        )
    )
    is_slab_header_wb = (
        hdr_mean_luma >= 95.0
        and hdr_mean_luma >= float(body_luma.mean()) + 12.0
        and hdr_bg_std <= 12.0
    )
    if not (is_slab_header_neutral or is_slab_header_wb):
        return quad_orig, warped_crop, False

    def _first_outer_peak(prof: np.ndarray, start: int, end: int, step: int, min_val: float, rel_frac: float) -> float | None:
        idx_list = [i for i in range(start, end, step) if 0 <= i < len(prof)]
        if not idx_list:
            return None
        mx = max(float(prof[i]) for i in idx_list)
        if mx <= min_val:
            return None
        thr = max(min_val, mx * rel_frac)
        for k, idx in enumerate(idx_list):
            v = float(prof[idx])
            if v >= thr:
                best_i, best_v = idx, v
                for dk in range(1, 4):
                    if k + dk < len(idx_list):
                        ni = idx_list[k + dk]
                        nv = float(prof[ni])
                        if nv >= best_v:
                            best_v, best_i = nv, ni
                        else:
                            break
                return float(best_i)
        return None

    gy = np.abs(luma[2:, hdr_x0:hdr_x1] - luma[:-2, hdr_x0:hdr_x1]).mean(axis=1)
    gy_drop = (luma[:-2, hdr_x0:hdr_x1] - luma[2:, hdr_x0:hdr_x1]).mean(axis=1)
    gy_chr_rise = np.maximum(0.0, chroma[2:, hdr_x0:hdr_x1] - chroma[:-2, hdr_x0:hdr_x1]).mean(axis=1)
    gy_chr_drop = np.maximum(0.0, chroma[:-2, hdr_x0:hdr_x1] - chroma[2:, hdr_x0:hdr_x1]).mean(axis=1)

    div_y0, div_y1 = int(0.14 * H), int(0.27 * H)
    div_slice = gy[div_y0:div_y1]
    min_div = 10.0 if is_slab_header_neutral else 16.0
    if len(div_slice) == 0 or float(div_slice.max()) < min_div:
        return quad_orig, warped_crop, False

    drop_slice = gy_drop[div_y0:div_y1]
    if len(drop_slice) and float(drop_slice.max()) >= max(8.0, float(div_slice.max()) * 0.40):
        y_label_end = div_y0 + int(np.argmax(drop_slice))
    else:
        y_label_end = div_y0 + int(np.argmax(div_slice))

    # Left/right outer card borders: prefer argmax of neutral-acrylic -> colored-card chroma rise
    # (zero at inner yellow-to-artwork borders, ignores weak outer acrylic tracks & colored backgrounds!)
    body_chr = chroma[int(0.32 * H) : int(0.86 * H), :]
    gx_l_chr = np.maximum(0.0, body_chr[:, 2:] - body_chr[:, :-2]).mean(axis=0)
    gx_r_chr = np.maximum(0.0, body_chr[:, :-2] - body_chr[:, 2:]).mean(axis=0)
    gx_luma = np.abs(luma[int(0.32 * H) : int(0.86 * H), 2:] - luma[int(0.32 * H) : int(0.86 * H), :-2]).mean(axis=0)

    l_s0 = int(0.04 * W)
    l_s1 = int(0.22 * W) if aspect >= 0.66 else int(0.16 * W)
    r_s0 = int(0.75 * W) if aspect >= 0.66 else int(0.84 * W)
    r_s1 = int(0.96 * W)
    if float(gx_l_chr[l_s0:l_s1].max()) >= 10.0:
        u0 = float(l_s0 + int(np.argmax(gx_l_chr[l_s0:l_s1])))
    else:
        u0_p = _first_outer_peak(gx_luma, int(0.05 * W), l_s1, 1, 8.0, 0.48)
        u0 = u0_p if u0_p is not None else 0.095 * W

    if float(gx_r_chr[r_s0:r_s1].max()) >= 10.0:
        u1 = float(r_s0 + int(np.argmax(gx_r_chr[r_s0:r_s1])))
    else:
        u1_p = _first_outer_peak(gx_luma, int(0.95 * W) - 1, r_s0 - 1, -1, 8.0, 0.48)
        u1 = u1_p if u1_p is not None else 0.905 * W

    # Top card edge: prefer argmax of neutral-acrylic -> colored-card chroma rise (ignores bright acrylic lips)
    top_search_0 = min(int(0.30 * H), max(int(0.22 * H), y_label_end + int(0.03 * H)))
    top_search_1 = min(int(0.34 * H), top_search_0 + int(0.10 * H))
    chr_top_slice = gy_chr_rise[top_search_0:top_search_1]
    if len(chr_top_slice) and float(chr_top_slice.max()) >= 12.0:
        v0 = float(top_search_0 + int(np.argmax(chr_top_slice)))
    else:
        v0_p = _first_outer_peak(gy, top_search_0, top_search_1, 1, 10.0, 0.48)
        v0 = v0_p if v0_p is not None else max(0.25 * H, y_label_end + 0.05 * H)

    # Bottom card edge: prefer argmax of colored-card -> acrylic chroma drop around expected bottom
    card_w_orig = (u1 - u0) * (w_est / W)
    expected_v_span = (card_w_orig / CARD_ASPECT) * (H / h_est)
    v1_est = min(0.992 * H, v0 + expected_v_span)
    bot_s0 = max(int(0.86 * H), int(v1_est - 0.05 * H))
    bot_s1 = min(int(0.995 * H), int(v1_est + 0.04 * H))
    if bot_s1 > bot_s0 and float(gy_chr_drop[bot_s0:bot_s1].max()) >= 12.0:
        v1 = float(bot_s0 + int(np.argmax(gy_chr_drop[bot_s0:bot_s1])))
    else:
        gy_safe = np.where(gy_chr_rise > 12.0, 0.0, gy)
        v1_p = _first_outer_peak(gy_safe, bot_s1 - 1, bot_s0 - 1, -1, 10.0, 0.48)
        v1 = v1_p if v1_p is not None else v1_est

    if (u1 - u0) < 0.58 * W or (v1 - v0) < 0.52 * H:
        u0, u1 = 0.095 * W, 0.905 * W
        v0, v1 = 0.25 * H, 0.95 * H

    # Aspect sanity: prevent outer slab acrylic bevel from inflating inner card width (>0.78 aspect)
    inner_w_orig = (u1 - u0) * (w_est / W)
    inner_h_orig = (v1 - v0) * (h_est / H)
    if inner_h_orig > 1e-6 and (inner_w_orig / inner_h_orig) > 0.78:
        target_u_span = (inner_h_orig * CARD_ASPECT) * (W / max(w_est, 1e-6))
        u_mid = 0.5 * (u0 + u1)
        u0 = max(0.03 * W, u_mid - 0.5 * target_u_span)
        u1 = min(0.97 * W, u_mid + 0.5 * target_u_span)

    coeffs = _solve_perspective_coeffs(quad_orig, W, H)
    inner_quad = np.array(
        [
            _map_dst_point_to_src(coeffs, u0, v0),
            _map_dst_point_to_src(coeffs, u1, v0),
            _map_dst_point_to_src(coeffs, u1, v1),
            _map_dst_point_to_src(coeffs, u0, v1),
        ],
        dtype=np.float64,
    )
    inner_crop = warp_card_quad(orig_img, inner_quad, CANONICAL_W, CANONICAL_H)
    return inner_quad, inner_crop, True


def _is_tight_card_scan(rgb: np.ndarray, grad: np.ndarray, orig_ratio: float, border_med: np.ndarray, border_std: float) -> bool:
    """Distinguish a clean tight card scan (e.g. 600x825 TCGdex) from a 3:4 (0.75) portrait desk photo!"""
    if not (0.66 <= orig_ratio <= 0.78):
        return False
    h, w, _ = rgb.shape
    top_med = np.median(rgb[:4, :, :].reshape(-1, 3).astype(np.float32), axis=0)
    bot_med = np.median(rgb[-4:, :, :].reshape(-1, 3).astype(np.float32), axis=0)
    tb_diff = float(np.linalg.norm(top_med - bot_med))
    if tb_diff > 75.0:
        return False

    y_out0, y_out1 = max(2, int(0.07 * h)), min(h - 2, int(0.93 * h))
    y_in0, y_in1 = max(y_out0 + 2, int(0.16 * h)), min(y_out1 - 2, int(0.84 * h))
    x_out0, x_out1 = max(2, int(0.07 * w)), min(w - 2, int(0.93 * w))
    x_in0, x_in1 = max(x_out0 + 2, int(0.16 * w)), min(x_out1 - 2, int(0.84 * w))

    ring_mask = np.zeros((h, w), dtype=np.bool_)
    ring_mask[y_out0:y_out1, x_out0:x_out1] = True
    ring_mask[y_in0:y_in1, x_in0:x_in1] = False

    ring_rgb = rgb[ring_mask].astype(np.float32)
    ring_grad = grad[ring_mask]
    ring_cdist = float(np.linalg.norm(ring_rgb - border_med.reshape(1, 3), axis=1).mean())
    ring_grad_mean = float(ring_grad.mean())
    ring_rgb_std = float(ring_rgb.std(axis=0).mean())

    if tb_diff > 58.0:
        return (ring_grad_mean >= 18.0 and ring_cdist >= 65.0 and ring_rgb_std >= 38.0)
    return (ring_grad_mean >= 11.0 and ring_cdist >= 32.0 and ring_rgb_std >= 28.0)


def _smart_fallback_quad(orig_w: int, orig_h: int, grad_small: np.ndarray, rgb_small: np.ndarray) -> tuple[np.ndarray, float]:
    """Return saliency-centered 245:342 crop (weighted by gradient + chroma so desk margins don't dominate)."""
    gh, gw = grad_small.shape
    chroma = (rgb_small.max(axis=2).astype(np.float32) - rgb_small.min(axis=2).astype(np.float32))
    sal = np.maximum(grad_small - float(np.percentile(grad_small, 55)), 0.0) + 0.35 * np.maximum(chroma - 25.0, 0.0)

    yy, xx = np.mgrid[0:gh, 0:gw]
    cy_prior = np.exp(-0.5 * (((yy / max(gh, 1)) - 0.5) / 0.32) ** 2)
    cx_prior = np.exp(-0.5 * (((xx / max(gw, 1)) - 0.5) / 0.32) ** 2)
    w_map = sal * cy_prior * cx_prior
    w_sum = float(w_map.sum())
    if w_sum > 1e-6:
        cx_norm = float((w_map * xx).sum() / w_sum) / gw
        cy_norm = float((w_map * yy).sum() / w_sum) / gh
    else:
        cx_norm, cy_norm = 0.5, 0.5
    cx_norm = max(0.32, min(0.68, cx_norm))
    cy_norm = max(0.32, min(0.68, cy_norm))

    ratio = orig_w / max(orig_h, 1)
    if ratio > CARD_ASPECT:
        crop_h = orig_h * 0.84
        crop_w = crop_h * CARD_ASPECT
    else:
        crop_w = orig_w * 0.84
        crop_h = crop_w / CARD_ASPECT

    cx = cx_norm * orig_w
    cy = cy_norm * orig_h
    x0 = max(0.0, min(orig_w - crop_w, cx - crop_w * 0.5))
    y0 = max(0.0, min(orig_h - crop_h, cy - crop_h * 0.5))
    quad = np.array(
        [[x0, y0], [x0 + crop_w, y0], [x0 + crop_w, y0 + crop_h], [x0, y0 + crop_h]],
        dtype=np.float64,
    )
    return quad, 0.35


def _build_ring_trust_quad(orig_w: int, orig_h: int) -> np.ndarray:
    """Trim 8% outer padding around a 2.5:3.5 camera alignment ring capture."""
    pad_x = orig_w * RING_TRUST_TRIM_FRAC
    pad_y = orig_h * RING_TRUST_TRIM_FRAC
    inner_w = max(8.0, orig_w - 2.0 * pad_x)
    inner_h = max(8.0, orig_h - 2.0 * pad_y)
    inner_ratio = inner_w / inner_h

    if 0.66 <= inner_ratio <= 0.77:
        x0, y0 = pad_x, pad_y
        cw, ch = inner_w, inner_h
    elif inner_ratio > CARD_ASPECT:
        ch = inner_h
        cw = ch * CARD_ASPECT
        x0 = (orig_w - cw) * 0.5
        y0 = pad_y
    else:
        cw = inner_w
        ch = cw / CARD_ASPECT
        x0 = pad_x
        y0 = (orig_h - ch) * 0.5

    return np.array(
        [[x0, y0], [x0 + cw, y0], [x0 + cw, y0 + ch], [x0, y0 + ch]],
        dtype=np.float64,
    )


def _segment_at_scale(
    img: Image.Image,
    orig_w: int,
    orig_h: int,
    orig_ratio: float,
    work_max_side: int,
    assume_single_card: bool,
    edge_sup_min: float = 0.28,
    is_coarse: bool = False,
    ring_aligned: bool = False,
) -> dict[str, Any]:
    """Run multi-pathway segmentation + NMS at a target working scale.

    Returns quads mapped cleanly back into original image pixel coordinates.
    """
    scale = min(1.0, work_max_side / float(max(orig_w, orig_h)))
    work_w = max(32, int(round(orig_w * scale)))
    work_h = max(32, int(round(orig_h * scale)))
    work_img = img.resize((work_w, work_h), Image.Resampling.BILINEAR)
    rgb = np.asarray(work_img, dtype=np.uint8)
    work_area = float(work_w * work_h)

    grad = _compute_gradients(rgb, skip_preblur=is_coarse)
    g_p75 = float(np.percentile(grad, 75))
    g_p85 = float(np.percentile(grad, 85))
    g_thresh = max(6.5, g_p85 * 0.62) if is_coarse else max(12.0, g_p85 * 0.68)

    b_px = max(2, min(4, min(work_w, work_h) // 24)) if is_coarse else 4
    border_pixels = np.concatenate(
        [
            rgb[:b_px, :, :].reshape(-1, 3),
            rgb[-b_px:, :, :].reshape(-1, 3),
            rgb[:, :b_px, :].reshape(-1, 3),
            rgb[:, -b_px:, :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    border_med = np.median(border_pixels, axis=0)
    border_std = float(np.mean(np.std(border_pixels, axis=0)))
    color_dist = np.linalg.norm(rgb.astype(np.float32) - border_med.reshape(1, 1, 3), axis=2)

    tight_scan = (
        False
        if (ring_aligned or is_coarse)
        else _is_tight_card_scan(rgb, grad, orig_ratio, border_med, border_std)
    )

    luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
    chroma = (rgb.max(axis=2).astype(np.float32) - rgb.min(axis=2).astype(np.float32))
    b_luma = float(0.299 * border_med[0] + 0.587 * border_med[1] + 0.114 * border_med[2])

    masks: list[tuple[str, np.ndarray]] = []

    # Pathway 1: Edge-enclosed regions
    edge_specs = (
        (("edge_hi", max(8.5, g_p85), 1), ("edge_lo", max(6.5, g_p75 * 1.05), 1), ("edge_tight", max(8.0, g_p85 * 0.92), 0))
        if is_coarse
        else (("edge_hi", max(16.0, g_p85), 1), ("edge_lo", max(11.0, g_p75 * 1.05), 1), ("edge_tight", max(15.0, g_p85 * 0.95), 0))
    )
    for tag_e, thr_e, dil_it in edge_specs:
        em = grad > thr_e
        blocked = _dilate3(em, dil_it) if dil_it > 0 else em
        bg_reach = _flood_background_from_edges(blocked)
        if float(bg_reach.mean()) >= 0.05:
            enc = ~bg_reach
            clean = _dilate3(_erode3(enc, 1), 1)
            masks.append((tag_e, clean))
            if is_coarse:
                masks.append((f"{tag_e}_raw", enc))

    # Pathway 2: Border-color deviation
    if border_std < 62.0:
        cd_specs = (
            (max(22.0, border_std * 1.5), max(36.0, border_std * 2.2))
            if is_coarse
            else (max(24.0, border_std * 1.6), max(40.0, border_std * 2.4))
        )
        for thresh in cd_specs:
            fg = color_dist > thresh
            masks.append((f"cdist_{int(thresh)}", _dilate3(_erode3(fg, 1), 1)))
            if is_coarse:
                masks.append((f"cdist_{int(thresh)}_raw", fg))

    # Pathway 3: Otsu global luminance
    otsu_t = _otsu_threshold(luma)
    fg_hi = luma > max(otsu_t, b_luma + (16.0 if is_coarse else 18.0)) if b_luma < 130.0 else (luma > otsu_t)
    masks.append(("otsu_hi", _dilate3(_erode3(fg_hi, 1), 1)))
    if not assume_single_card:
        masks.append(("otsu_hi_split", _erode3(fg_hi, 1)))
    if b_luma > 140.0:
        fg_lo = luma < min(otsu_t, b_luma - (20.0 if is_coarse else 22.0))
        masks.append(("otsu_lo", _dilate3(_erode3(fg_lo, 1), 1)))

    # Pathway 4: Chroma / color-saturation foreground
    chroma_thrs = (22.0, 34.0) if is_coarse else (26.0, 40.0)
    for cthr in chroma_thrs:
        c_fg = chroma > cthr
        c_closed = _erode3(_dilate3(c_fg, 1), 1)
        masks.append((f"chroma_{int(cthr)}", c_closed))
        if cthr == chroma_thrs[0]:
            bg_c = _flood_background_from_edges(c_closed)
            if float(bg_c.mean()) >= 0.08:
                masks.append(("chroma_filled", _dilate3(_erode3(~bg_c, 1), 1)))

    # Pathway 5: Local-mean adaptive contrast
    loc_rad = max(8 if is_coarse else 14, min(work_w, work_h) // 10)
    loc_mean = _box_mean(luma, loc_rad)
    loc_delta = 6.0 if is_coarse else 8.0
    loc_luma = luma > loc_mean + loc_delta
    loc_fg = loc_luma | (chroma > (40.0 if is_coarse else 46.0))
    masks.append(("local_luma_split", _erode3(loc_luma, 1)))
    masks.append(("local_binder", _erode3(loc_fg, 1)))

    min_area_frac = 0.045 if assume_single_card else 0.018
    min_area_px = max(70 if is_coarse else 200, int(work_area * min_area_frac))
    min_w = 10 if is_coarse else 16
    min_h = 14 if is_coarse else 22

    candidates: list[tuple[float, np.ndarray, float, bool, float, int, float, float, float]] = []

    for _, m in masks:
        frac_on = float(m.mean())
        if frac_on < min_area_frac or frac_on > 0.94:
            continue
        comps = _connected_components(m, min_area=min_area_px)
        for comp_area, by, bx in comps:
            area_frac = comp_area / work_area
            if area_frac > 0.90:
                continue
            pts = np.stack([bx, by], axis=1)
            hull = _convex_hull(pts)
            if len(hull) < 4:
                continue
            rect_quad, rect_area = _min_area_rect(hull)
            if rect_quad is None or rect_area < min_area_px:
                continue

            simp_quad = _simplify_hull_to_quad(hull, min_opp_ratio=(0.0 if assume_single_card else 0.80))
            quad = rect_quad
            quad_area = rect_area
            if simp_quad is not None:
                sa = _polygon_area(simp_quad)
                if sa > 0 and 0.80 <= (sa / rect_area) <= 1.15:
                    quad = simp_quad
                    quad_area = sa

            fill_ratio = comp_area / max(quad_area, 1.0)
            if fill_ratio < 0.60:
                continue

            ordered, was_rotated = order_quad_portrait(quad)
            edges_hit = _quad_edges_touching_frame(ordered, work_w, work_h)
            if edges_hit >= 3:
                continue
            if tight_scan and area_frac > 0.25 and _quad_edges_touching_frame(ordered, work_w, work_h, frac=0.05) >= 2:
                continue

            w_est = 0.5 * (np.linalg.norm(ordered[1] - ordered[0]) + np.linalg.norm(ordered[2] - ordered[3]))
            h_est = 0.5 * (np.linalg.norm(ordered[3] - ordered[0]) + np.linalg.norm(ordered[2] - ordered[1]))
            if w_est < min_w or h_est < min_h:
                continue
            aspect = w_est / h_est
            if aspect < 0.48 or aspect > 0.92:
                continue

            if 0.56 <= aspect <= 0.66:
                aspect_err = abs(aspect - 0.61) / 0.61
                aspect_score = max(0.55, 0.92 - aspect_err * 1.4)
            else:
                aspect_err = abs(aspect - CARD_ASPECT) / CARD_ASPECT
                aspect_score = max(0.0, 1.0 - aspect_err * 2.2)

            edge_sup = _quad_edge_support(ordered, grad, g_thresh)
            if edge_sup < edge_sup_min:
                continue

            int_grad, int_std, int_chroma, looks_like_back = _quad_interior_stats(ordered, rgb, grad)
            if is_coarse:
                if int_grad < 2.5 and int_std < 16.0:
                    continue
                if int_std < 12.0:
                    continue
                tex_score = min(1.0, (int_grad / 15.0) * 0.6 + (int_std / 42.0) * 0.4)
                chroma_bonus = min(0.06, (int_chroma / 60.0) * 0.06)
                edge_denom = 0.85
            else:
                if int_grad < 5.0 and int_std < 18.0:
                    continue
                if int_std < 14.0:
                    continue
                tex_score = min(1.0, (int_grad / 16.0) * 0.6 + (int_std / 42.0) * 0.4)
                chroma_bonus = min(0.06, (int_chroma / 60.0) * 0.06)
                edge_denom = 0.85

            size_bonus = min(1.0, math.sqrt(area_frac / 0.16))

            score = (
                0.28 * aspect_score
                + 0.28 * min(1.0, edge_sup / edge_denom)
                + 0.18 * min(1.0, fill_ratio / 0.92)
                + 0.18 * tex_score
                + 0.08 * size_bonus
                + chroma_bonus
            )

            if looks_like_back:
                score -= 0.42

            cx_n = float(ordered[:, 0].mean()) / work_w
            cy_n = float(ordered[:, 1].mean()) / work_h
            dist_c = math.hypot(cx_n - 0.5, cy_n - 0.5)

            if assume_single_card:
                score += 0.16 * max(0.0, 1.0 - dist_c / 0.52)
                if edges_hit >= 1:
                    score -= 0.14 * edges_hit
                if was_rotated and edges_hit >= 1:
                    score -= 0.18

            # In ring-aligned mode, pre-filter partial interior boxes & off-center clutter
            # before NMS so they can never shadow a valid full-card quad!
            if ring_aligned:
                poly_area_frac = _polygon_area(ordered) / work_area
                if (
                    score < RING_TRUST_MIN_SCORE
                    or poly_area_frac < RING_TRUST_MIN_AREA
                    or not (RING_TRUST_MIN_ASPECT <= aspect <= RING_TRUST_MAX_ASPECT)
                    or dist_c > RING_TRUST_MAX_DIST_CENTER
                ):
                    continue

            if score >= 0.46:
                candidates.append((score, ordered, area_frac, was_rotated, edge_sup, edges_hit, int_chroma, fill_ratio, aspect))

    # NMS + nested-box filtering
    candidates.sort(key=lambda item: item[0], reverse=True)
    kept: list[tuple[float, np.ndarray, float, bool, float, int, float, float, float]] = []
    for score, q, afrac, wrot, esup, ehit, ichr, fill_r, asp in candidates:
        if not assume_single_card:
            enclosed_count = sum(
                1 for kitem in kept if _quad_center_inside(kitem[1], q) and kitem[2] <= afrac * 0.65
            )
            if enclosed_count >= 2:
                continue

        duplicate = False
        for k_idx, (ks, kq, ka, krot, kesup, kehit, kchr, kfill, kasp) in enumerate(kept):
            iou = _quad_bbox_iou(q, kq)
            perp_outer_upgrade = (
                assume_single_card
                and not ring_aligned
                and (wrot != krot)
                and score >= 0.62
                and (_polygon_area(q) / work_area) <= 0.78
                and (_polygon_area(q) >= _polygon_area(kq) * 1.65)
            )
            border_outer_upgrade = (
                assume_single_card
                and not ring_aligned
                and iou > 0.72
                and (afrac >= ka * 1.12)
                and (afrac <= ka * 1.40)
                and (score >= ks - 0.08)
                and (esup >= kesup + 0.05 or (esup >= 0.96 and kesup < 0.95))
                and (0.65 <= asp <= 0.78)
                and (fill_r >= 0.90)
                and (ehit <= kehit)
                and ((not wrot) or krot)
            )
            if iou > 0.40:
                if (afrac > ka * 1.55 and score >= ks - 0.12) or perp_outer_upgrade or border_outer_upgrade:
                    other_overlaps = sum(
                        1 for j, kitem in enumerate(kept)
                        if j != k_idx and (_quad_bbox_iou(q, kitem[1]) > 0.18 or _quad_center_inside(kitem[1], q))
                    )
                    if other_overlaps == 0:
                        kept[k_idx] = (score, q, afrac, wrot, esup, ehit, ichr, fill_r, asp)
                duplicate = True
                break
            if _quad_center_inside(q, kq) and afrac < ka * 0.65:
                duplicate = True
                break
            if _quad_center_inside(kq, q) and ((ka < afrac * 0.65 and score >= ks - 0.12) or perp_outer_upgrade):
                other_overlaps = sum(
                    1 for j, kitem in enumerate(kept)
                    if j != k_idx and (_quad_bbox_iou(q, kitem[1]) > 0.18 or _quad_center_inside(kitem[1], q))
                )
                if other_overlaps == 0:
                    kept[k_idx] = (score, q, afrac, wrot, esup, ehit, ichr, fill_r, asp)
                duplicate = True
                break
        if not duplicate:
            kept.append((score, q, afrac, wrot, esup, ehit, ichr, fill_r, asp))

    # Single-card perpendicular inner-box containment promotion:
    # A Pokémon card's artwork window / lower text box is perpendicular (LAND inside PORT or vice versa)
    # and often outscores the enclosing full card due to razor-sharp borders & high chroma.
    if assume_single_card and not ring_aligned and len(kept) >= 2:
        s0, q0, af0, rot0 = kept[0][:4]
        paf0 = _polygon_area(q0) / work_area
        best_outer_idx = -1
        best_outer_score = -1.0
        for idx_k in range(1, len(kept)):
            sk, qk, afk, rotk = kept[idx_k][:4]
            pafk = _polygon_area(qk) / work_area
            if (
                rotk != rot0
                and sk >= 0.62
                and pafk >= paf0 * 1.65
                and pafk <= 0.78
                and _quad_center_inside(q0, qk)
                and sk > best_outer_score
            ):
                best_outer_score = sk
                best_outer_idx = idx_k
        if best_outer_idx > 0:
            kept.insert(0, kept.pop(best_outer_idx))

    # Split oversized merged multi-card blobs back into separate cards when present
    if not assume_single_card and len(kept) >= 3:
        med_area = float(np.median([item[2] for item in kept]))
        split_replacements: dict[int, list[tuple[float, np.ndarray, float, bool, float, int, float, float, float]]] = {}
        for k_idx, kitem in enumerate(kept):
            ks, kq, ka = kitem[:3]
            if ka < med_area * 1.65:
                continue
            sub_cands = []
            for citem in candidates:
                sc, cq, ca = citem[:3]
                if ca < med_area * 0.55 or ca > med_area * 1.45:
                    continue
                if not _quad_center_inside(cq, kq):
                    continue
                if all(_quad_bbox_iou(cq, sitem[1]) < 0.25 for sitem in sub_cands):
                    sub_cands.append(citem)
            if len(sub_cands) >= 2:
                split_replacements[k_idx] = sub_cands
        if split_replacements:
            new_kept = []
            for k_idx, item in enumerate(kept):
                if k_idx in split_replacements:
                    new_kept.extend(split_replacements[k_idx])
                else:
                    new_kept.append(item)
            kept = new_kept

    if len(kept) > 1 and not assume_single_card:
        max_afrac = max(item[2] for item in kept)
        kept = [item for item in kept if item[2] >= max_afrac * 0.30]

    # Map kept quads to original image pixel coordinates
    sx = orig_w / float(work_w)
    sy = orig_h / float(work_h)
    src_tag = "quad-coarse" if is_coarse else "quad"
    kept_orig: list[tuple[float, np.ndarray, float, str, bool, int, float]] = []
    for item in kept:
        sc, qw, af, wrot, _, ehit, ichr = item[:7]
        qo = np.stack([qw[:, 0] * sx, qw[:, 1] * sy], axis=1)
        qo[:, 0] = np.clip(qo[:, 0], 0.0, float(orig_w))
        qo[:, 1] = np.clip(qo[:, 1], 0.0, float(orig_h))
        kept_orig.append((sc, qo, af, src_tag, wrot, ehit, ichr))

    kept_work_compat = [item[:4] for item in kept]
    return {
        "kept_work": kept_work_compat,
        "kept_orig": kept_orig,
        "tight_scan": tight_scan,
        "work_w": work_w,
        "work_h": work_h,
        "grad": grad,
        "rgb": rgb,
    }


def _select_multiscale_kept(
    normal_kept: list[tuple[float, np.ndarray, float, str, bool, int, float]],
    coarse_kept: list[tuple[float, np.ndarray, float, str, bool, int, float]],
    orig_w: int,
    orig_h: int,
    assume_single_card: bool,
    quality: dict[str, Any],
    ring_aligned: bool = False,
) -> list[tuple[float, np.ndarray, float, str, bool, int, float]]:
    """Fuse normal-scale and coarse-160px detections without regressing strong normal detections."""
    if not normal_kept:
        return coarse_kept
    if not coarse_kept:
        return normal_kept

    if not assume_single_card:
        if normal_kept[0][0] < 0.55:
            return coarse_kept
        if quality.get("isBlurry") and len(coarse_kept) > len(normal_kept) and coarse_kept[0][0] >= 0.55:
            return coarse_kept
        return normal_kept

    n_sc, n_q, n_af, _, n_rot, n_ehit, n_chr = normal_kept[0]
    c_sc, c_q, c_af, _, c_rot, c_ehit, c_chr = coarse_kept[0]

    # 1. Normal pass was low-confidence (< 0.55) -> prefer coarse pyramid only if it beats normal
    if n_sc < 0.55 and c_sc >= max(0.46, n_sc + 0.02):
        return coarse_kept

    # 2. Perpendicular inner-box rescue from coarse pyramid (e.g. normal only found inner artwork/text box).
    # Guard against low-score, edge-clipped, low-chroma foreground objects (e.g. white bubble mailer)
    # replacing a sharp, unclipped, high-chroma upright card!
    if not ring_aligned:
        orig_area = max(1.0, float(orig_w * orig_h))
        n_paf = _polygon_area(n_q) / orig_area
        for item in coarse_kept:
            csc, cq, caf, ctag, crot, cehit, cchr = item
            cpaf = _polygon_area(cq) / orig_area
            if (
                crot != n_rot
                and csc >= 0.64
                and cchr >= max(18.0, n_chr * 0.45)
                and cpaf >= n_paf * 1.70
                and cpaf <= 0.78
                and _quad_center_inside(n_q, cq)
            ):
                return [item]

    # 3. Blurry photo heuristics: rescue tiny specks, inner-art boxes, or merged blobs
    if quality.get("isBlurry"):
        _, _, c_dist = _quad_metrics_orig(c_q, orig_w, orig_h)
        # Tiny normal noise box while coarse found a proper centered card
        if n_af < 0.14 and c_af >= 0.16 and c_sc >= 0.55:
            return coarse_kept
        # Normal caught an inner artwork box enclosed inside coarse's full card
        if _quad_center_inside(n_q, c_q) and c_af > n_af * 1.40 and c_af <= 0.72 and c_sc >= n_sc - 0.14:
            return coarse_kept
        # Normal merged card+background into an oversized blurry blob while coarse isolated the card
        if n_af > 0.54 and n_sc < 0.78 and 0.15 <= c_af <= 0.50 and c_sc >= 0.65 and c_dist <= 0.24:
            return coarse_kept
        # Coarse decisively outscored a weak normal detection
        if n_sc < 0.82 and c_sc >= n_sc + 0.16 and c_af >= 0.16:
            return coarse_kept

    return normal_kept


def _edge_projection_rescue(
    img: Image.Image,
    orig_w: int,
    orig_h: int,
) -> tuple[float, np.ndarray, float] | None:
    """Fast 160px inward-step + focus-sharpness directional rectangle finder for single-card rescue.

    Recovers sharp portrait cards inside binders (adjacent pockets merged by flood-fill) or
    hand-held lower-frame photos (thumb touching one border) when normal+coarse segmentation
    fails or returns low confidence (< 0.56).
    """
    scale = min(1.0, EDGE_PROJ_WORK_MAX_SIDE / float(max(orig_w, orig_h)))
    ww = max(48, int(round(orig_w * scale)))
    wh = max(48, int(round(orig_h * scale)))
    rgb = np.asarray(img.resize((ww, wh), Image.Resampling.BILINEAR), dtype=np.uint8)

    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = rgb.max(axis=2).astype(np.float32) - rgb.min(axis=2).astype(np.float32)
    fg_sig = luma + 0.65 * chroma

    pad_fg = np.pad(fg_sig, ((3, 3), (3, 3)), mode="edge")
    step_lft = np.maximum(0.0, pad_fg[3:-3, 5:-1] - pad_fg[3:-3, 1:-5])
    step_rgt = np.maximum(0.0, pad_fg[3:-3, 1:-5] - pad_fg[3:-3, 5:-1])
    step_top = np.maximum(0.0, pad_fg[5:-1, 3:-3] - pad_fg[1:-5, 3:-3])
    step_bot = np.maximum(0.0, pad_fg[1:-5, 3:-3] - pad_fg[5:-1, 3:-3])

    pad_r = np.pad(r, ((3, 3), (3, 3)), mode="edge")
    pad_g = np.pad(g, ((3, 3), (3, 3)), mode="edge")
    pad_b = np.pad(b, ((3, 3), (3, 3)), mode="edge")
    cdist_h = np.sqrt(
        (pad_r[3:-3, 5:-1] - pad_r[3:-3, 1:-5]) ** 2
        + (pad_g[3:-3, 5:-1] - pad_g[3:-3, 1:-5]) ** 2
        + (pad_b[3:-3, 5:-1] - pad_b[3:-3, 1:-5]) ** 2
    )
    cdist_v = np.sqrt(
        (pad_r[5:-1, 3:-3] - pad_r[1:-5, 3:-3]) ** 2
        + (pad_g[5:-1, 3:-3] - pad_g[1:-5, 3:-3]) ** 2
        + (pad_b[5:-1, 3:-3] - pad_b[1:-5, 3:-3]) ** 2
    )

    grad = _compute_gradients(rgb, skip_preblur=True)

    # 2D Laplacian magnitude integral image (distinguishes in-focus cards from bokeh background clutter)
    pl = np.pad(luma, ((1, 1), (1, 1)), mode="edge")
    lap = np.abs(pl[:-2, 1:-1] + pl[2:, 1:-1] + pl[1:-1, :-2] + pl[1:-1, 2:] - 4.0 * pl[1:-1, 1:-1])
    ii_lap = np.zeros((wh + 1, ww + 1), dtype=np.float32)
    np.cumsum(np.cumsum(lap, axis=0), axis=1, out=ii_lap[1:, 1:])

    def _rect_mean_lap(x0: int, y0: int, x1: int, y1: int) -> float:
        if x1 <= x0 or y1 <= y0:
            return 0.0
        return float(ii_lap[y1, x1] - ii_lap[y0, x1] - ii_lap[y1, x0] + ii_lap[y0, x0]) / float((x1 - x0) * (y1 - y0))

    def _max_h(arr: np.ndarray, rad: int = 2) -> np.ndarray:
        p = np.pad(arr, ((0, 0), (rad, rad)), mode="edge")
        return np.maximum.reduce([p[:, k : k + arr.shape[1]] for k in range(2 * rad + 1)])

    def _max_v(arr: np.ndarray, rad: int = 2) -> np.ndarray:
        p = np.pad(arr, ((rad, rad), (0, 0)), mode="edge")
        return np.maximum.reduce([p[k : k + arr.shape[0], :] for k in range(2 * rad + 1)])

    s_thr, c_thr = 38.0, 42.0
    m_lft = 0.70 * np.clip(_max_h(step_lft, 2) / s_thr, 0.0, 1.0) + 0.30 * np.clip(_max_h(cdist_h, 2) / c_thr, 0.0, 1.0)
    m_rgt = 0.70 * np.clip(_max_h(step_rgt, 2) / s_thr, 0.0, 1.0) + 0.30 * np.clip(_max_h(cdist_h, 2) / c_thr, 0.0, 1.0)
    m_top = 0.70 * np.clip(_max_v(step_top, 2) / s_thr, 0.0, 1.0) + 0.30 * np.clip(_max_v(cdist_v, 2) / c_thr, 0.0, 1.0)
    m_bot = 0.70 * np.clip(_max_v(step_bot, 2) / s_thr, 0.0, 1.0) + 0.30 * np.clip(_max_v(cdist_v, 2) / c_thr, 0.0, 1.0)

    cs_lft = np.zeros((wh + 1, ww), dtype=np.float32)
    np.cumsum(m_lft, axis=0, out=cs_lft[1:, :])
    cs_rgt = np.zeros((wh + 1, ww), dtype=np.float32)
    np.cumsum(m_rgt, axis=0, out=cs_rgt[1:, :])
    cs_top = np.zeros((wh, ww + 1), dtype=np.float32)
    np.cumsum(m_top, axis=1, out=cs_top[:, 1:])
    cs_bot = np.zeros((wh, ww + 1), dtype=np.float32)
    np.cumsum(m_bot, axis=1, out=cs_bot[:, 1:])

    content = ((chroma > 20.0) | (luma > 105.0)).astype(np.float32)
    ii_c = np.zeros((wh + 1, ww + 1), dtype=np.float32)
    np.cumsum(np.cumsum(content, axis=0), axis=1, out=ii_c[1:, 1:])

    def _rect_mean_c(x0: int, y0: int, x1: int, y1: int) -> float:
        x0, x1 = max(0, min(ww, x0)), max(0, min(ww, x1))
        y0, y1 = max(0, min(wh, y0)), max(0, min(wh, y1))
        if x1 <= x0 or y1 <= y0:
            return 0.0
        return float(ii_c[y1, x1] - ii_c[y0, x1] - ii_c[y1, x0] + ii_c[y0, x0]) / float((x1 - x0) * (y1 - y0))

    stride = max(3, min(ww, wh) // 32)
    xs = list(range(2, ww - 2, stride))
    ys = list(range(2, wh - 2, stride))

    best_score = -1.0
    best_box: tuple[int, int, int, int, float] | None = None
    work_area = float(ww * wh)
    img_lap_p80 = max(12.0, float(np.percentile(lap, 80)))

    for ix1 in range(len(xs)):
        x1 = xs[ix1]
        for ix2 in range(ix1 + 1, len(xs)):
            x2 = xs[ix2]
            bw = x2 - x1
            if bw < ww * 0.25 or bw > ww * 0.94:
                continue
            min_bh = max(int(wh * 0.24), int(bw / 0.80))
            max_bh = min(int(wh * 0.94), int(bw / 0.62))
            if min_bh > max_bh:
                continue
            for iy1 in range(len(ys)):
                y1 = ys[iy1]
                if y1 + min_bh >= wh - 1:
                    break
                for iy2 in range(iy1 + 1, len(ys)):
                    y2 = ys[iy2]
                    bh = y2 - y1
                    if bh < min_bh:
                        continue
                    if bh > max_bh:
                        break
                    af = (bw * bh) / work_area
                    if af < 0.10 or af > 0.78:
                        continue

                    s_top = float(cs_top[y1, x2] - cs_top[y1, x1]) / bw
                    s_bot = float(cs_bot[y2, x2] - cs_bot[y2, x1]) / bw
                    s_lft = float(cs_lft[y2, x1] - cs_lft[y1, x1]) / bh
                    s_rgt = float(cs_rgt[y2, x2] - cs_rgt[y1, x2]) / bh
                    sides = sorted((s_top, s_bot, s_lft, s_rgt))
                    if sides[1] < 0.60 or sides[0] < 0.30:
                        continue

                    my = max(2, int(round(bh * 0.10)))
                    mx = max(2, int(round(bw * 0.10)))
                    c_top = _rect_mean_c(x1 + mx, y1 + 1, x2 - mx, y1 + my)
                    c_bot = _rect_mean_c(x1 + mx, y2 - my, x2 - mx, y2 - 1)
                    c_lft = _rect_mean_c(x1 + 1, y1 + my, x1 + mx, y2 - my)
                    c_rgt = _rect_mean_c(x2 - mx, y1 + my, x2 - 1, y2 - my)
                    min_rim_c = min(c_top, c_bot, c_lft, c_rgt)
                    if min_rim_c < 0.40:
                        continue

                    aspect = bw / float(bh)
                    mean_4 = 0.25 * (s_top + s_bot + s_lft + s_rgt)
                    edge_comb = 0.55 * mean_4 + 0.30 * sides[1] + 0.15 * sides[0]
                    asp_err = abs(aspect - CARD_ASPECT) / CARD_ASPECT
                    asp_sc = max(0.0, 1.0 - asp_err * 2.4)
                    cx_n = (x1 + x2) * 0.5 / ww
                    cy_n = (y1 + y2) * 0.5 / wh
                    dist_c = math.hypot((cx_n - 0.5) * 1.15, (cy_n - 0.5) * 0.55)
                    rim_sc = 0.5 * min_rim_c + 0.5 * (0.25 * (c_top + c_bot + c_lft + c_rgt))
                    mean_lap = _rect_mean_lap(x1 + mx, y1 + my, x2 - mx, y2 - my)
                    focus_sc = min(1.0, mean_lap / max(img_lap_p80 * 1.35, 18.0))
                    pre_sc = (
                        0.44 * edge_comb
                        + 0.16 * asp_sc
                        + 0.12 * rim_sc
                        + 0.16 * focus_sc
                        + 0.06 * min(1.0, math.sqrt(af / 0.22))
                        + 0.08 * max(0.0, 1.0 - dist_c / 0.55)
                    )
                    if pre_sc > best_score - 0.12:
                        quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
                        ehit = _quad_edges_touching_frame(quad, ww, wh)
                        if ehit >= 3:
                            continue
                        ig, istd, ichr, is_back = _quad_interior_stats(quad, rgb, grad)
                        if istd < 18.0 or ig < 5.0:
                            continue
                        tex_sc = min(1.0, (ig / 16.0) * 0.6 + (istd / 42.0) * 0.4)
                        sc = pre_sc + 0.12 * tex_sc + min(0.05, (ichr / 60.0) * 0.05) - 0.12 * ehit
                        if is_back:
                            sc -= 0.42
                        if sc > best_score:
                            best_score = sc
                            best_box = (x1, y1, x2, y2, af)

    if best_box is None:
        return None

    x1, y1, x2, y2, af = best_box
    raw_top = 0.70 * np.clip(step_top / s_thr, 0.0, 1.0) + 0.30 * np.clip(cdist_v / c_thr, 0.0, 1.0)
    raw_bot = 0.70 * np.clip(step_bot / s_thr, 0.0, 1.0) + 0.30 * np.clip(cdist_v / c_thr, 0.0, 1.0)
    raw_lft = 0.70 * np.clip(step_lft / s_thr, 0.0, 1.0) + 0.30 * np.clip(cdist_h / c_thr, 0.0, 1.0)
    raw_rgt = 0.70 * np.clip(step_rgt / s_thr, 0.0, 1.0) + 0.30 * np.clip(cdist_h / c_thr, 0.0, 1.0)

    def _refine_1d(cur: int, lo: int, hi: int, fn) -> int:
        bi, bv = cur, fn(cur)
        for cand in range(max(lo, cur - 4), min(hi, cur + 5)):
            v = fn(cand)
            if v > bv:
                bv, bi = v, cand
        return bi

    y1 = _refine_1d(y1, 1, y2 - 16, lambda y: float(raw_top[y, x1:x2].mean()))
    y2 = _refine_1d(y2, y1 + 16, wh - 2, lambda y: float(raw_bot[y, x1:x2].mean()))
    x1 = _refine_1d(x1, 1, x2 - 12, lambda x: float(raw_lft[y1:y2, x].mean()))
    x2 = _refine_1d(x2, x1 + 12, ww - 2, lambda x: float(raw_rgt[y1:y2, x].mean()))

    sx, sy = orig_w / float(ww), orig_h / float(wh)
    qo = np.array(
        [[x1 * sx, y1 * sy], [x2 * sx, y1 * sy], [x2 * sx, y2 * sy], [x1 * sx, y2 * sy]],
        dtype=np.float64,
    )
    return best_score, qo, af


def _ensure_portrait_quad(quad: np.ndarray | list[list[float]]) -> tuple[np.ndarray, bool]:
    """Ensure a quad maps its longer edge pair to canonical portrait height (rolls 90 deg CCW if w > 1.18 * h)."""
    pts = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    w_quad = 0.5 * (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3]))
    h_quad = 0.5 * (np.linalg.norm(pts[2] - pts[1]) + np.linalg.norm(pts[3] - pts[0]))
    if w_quad > LANDSCAPE_QUAD_RATIO * h_quad:
        return np.array([pts[1], pts[2], pts[3], pts[0]], dtype=np.float64), True
    return pts, False


def _quad_bbox_area_frac(quad: np.ndarray, orig_w: int, orig_h: int) -> float:
    x0 = max(0.0, min(float(orig_w), float(quad[:, 0].min())))
    x1 = max(0.0, min(float(orig_w), float(quad[:, 0].max())))
    y0 = max(0.0, min(float(orig_h), float(quad[:, 1].min())))
    y1 = max(0.0, min(float(orig_h), float(quad[:, 1].max())))
    return max(0.0, x1 - x0) * max(0.0, y1 - y0) / max(1.0, float(orig_w * orig_h))


def _should_emit_alt_crops(confidence: float, source: str, bbox_area_frac: float, fallback: bool) -> bool:
    return (
        fallback
        or confidence < ALT_CROP_CONF_THRESHOLD
        or source == "quad-coarse"
        or bbox_area_frac < ALT_CROP_MIN_BBOX_AREA
    )


def _build_alt_crops(img: Image.Image, orig_w: int, orig_h: int) -> list[Image.Image]:
    """Build deterministic center-card (80% 5:7) and full-card (4%-trimmed) fallback hypotheses."""
    # Alt 1: center-card — centered 5:7 portrait box covering 80% of limiting dimension
    ratio = orig_w / float(max(orig_h, 1))
    if ratio > CARD_ASPECT:
        ch = orig_h * ALT_CENTER_FRAC
        cw = ch * CARD_ASPECT
    else:
        cw = orig_w * ALT_CENTER_FRAC
        ch = cw / CARD_ASPECT
    cx0 = (orig_w - cw) * 0.5
    cy0 = (orig_h - ch) * 0.5
    center_quad = np.array(
        [[cx0, cy0], [cx0 + cw, cy0], [cx0 + cw, cy0 + ch], [cx0, cy0 + ch]],
        dtype=np.float64,
    )

    # Alt 2: full-card — 4%-trimmed full-frame quad, rolled 90 deg CCW if strongly landscape
    fx0 = orig_w * ALT_FULL_TRIM_FRAC
    fx1 = orig_w * (1.0 - ALT_FULL_TRIM_FRAC)
    fy0 = orig_h * ALT_FULL_TRIM_FRAC
    fy1 = orig_h * (1.0 - ALT_FULL_TRIM_FRAC)
    full_quad = np.array(
        [[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]],
        dtype=np.float64,
    )
    full_quad, _ = _ensure_portrait_quad(full_quad)

    hi_res = orig_w >= OCR_HI_RES_MIN_WIDTH
    alts: list[Image.Image] = []
    for alt_src, alt_quad in (("center-card", center_quad), ("full-card", full_quad)):
        alt_crop = warp_card_quad(img, alt_quad, CANONICAL_W, CANONICAL_H)
        alt_crop.info["alt_source"] = alt_src
        if hi_res:
            alt_crop.info["ocr_crop"] = warp_card_quad(img, alt_quad, CANONICAL_W * 2, CANONICAL_H * 2)
        alts.append(alt_crop)
    return alts


def _quad_avg_width(quad: np.ndarray) -> float:
    return 0.5 * float(np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3]))


def detect_cards(
    image_path_or_pil: Any,
    max_cards: int = 16,
    assume_single_card: bool = False,
    ring_aligned: bool = False,
) -> list[dict[str, Any]]:
    """Detect 1 or more Pokémon cards and return canonical 245x342 warped crops.

    Args:
        image_path_or_pil: PIL Image or path to image file.
        max_cards: Maximum number of cards to return in multi-card mode.
        assume_single_card: Prefer centered single card (single-scan mode).
        ring_aligned: Set True when image came directly from the 2.5:3.5 camera alignment
            ring (~10% outer padding). Prevents partial interior boxes or blurry edges from
            slicing up the card and falls back cleanly to an 8%-trimmed inner-ring crop.

    Returns:
        List of dicts:
            {
                "quad": [[x0, y0], [x1, y1], [x2, y2], [x3, y3]],
                "crop": PIL.Image (245x342 RGB),
                "confidence": float (0..1),
                "fallback": bool,
                "source": str,        # "quad" | "quad-coarse" | "ring-trust" | "tight-scan" | "fallback"
                # Optional when ring_aligned=True and quad confidence < 0.82:
                "ring_crop": PIL.Image (245x342 RGB),
                # Optional when assume_single_card=True (non-ring) and detection is low-conf/coarse/tiny/fallback:
                "alt_crops": list[PIL.Image] (245x342 RGB, tagged with info["alt_source"]),
            }
    """
    img = _load_pil(image_path_or_pil)
    orig_w, orig_h = img.size
    if orig_w < 20 or orig_h < 20:
        return []

    single_mode = bool(assume_single_card or ring_aligned)
    orig_ratio = orig_w / float(orig_h)
    quality = measure_image_quality(img)

    # Pass 1: Normal full working resolution (384px)
    normal_pass = _segment_at_scale(
        img=img,
        orig_w=orig_w,
        orig_h=orig_h,
        orig_ratio=orig_ratio,
        work_max_side=384,
        assume_single_card=single_mode,
        edge_sup_min=0.28,
        is_coarse=False,
        ring_aligned=ring_aligned,
    )

    def _make_full_frame(conf: float) -> list[dict[str, Any]]:
        full_quad = np.array(
            [[0.0, 0.0], [float(orig_w), 0.0], [float(orig_w), float(orig_h)], [0.0, float(orig_h)]],
            dtype=np.float64,
        )
        crop = img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
        if orig_w >= OCR_HI_RES_MIN_WIDTH:
            crop.info["ocr_crop"] = img.resize((CANONICAL_W * 2, CANONICAL_H * 2), Image.Resampling.BICUBIC)
        return [
            {
                "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in full_quad],
                "crop": crop,
                "confidence": conf,
                "fallback": False,
                "source": "tight-scan",
            }
        ]

    # Content-verified tight card scan guard (preserved on non-ring sharp scans, never overwrites high-conf portrait cards)
    if normal_pass["tight_scan"]:
        kept_w = normal_pass["kept_work"]
        ww, wh = normal_pass["work_w"], normal_pass["work_h"]
        if not kept_w or kept_w[0][2] > 0.76:
            return _make_full_frame(0.92)
        sc0, q0, a0, rot0 = kept_w[0]
        px_w0 = float(q0[:, 0].max() - q0[:, 0].min())
        px_h0 = float(q0[:, 1].max() - q0[:, 1].min())
        w0 = px_w0 / ww
        h0 = px_h0 / wh
        cx0 = float(q0[:, 0].mean()) / ww
        cy0 = float(q0[:, 1].mean()) / wh
        if a0 < 0.55 and 0.34 <= cx0 <= 0.66 and cy0 <= 0.45 and w0 >= 0.64:
            return _make_full_frame(0.90)
        is_strong_portrait_card = (
            a0 >= 0.08
            and sc0 >= 0.95
            and (not rot0)
            and (px_h0 > px_w0 * 1.15)
            and (0.34 <= cx0 <= 0.66)
        )
        if (
            len(kept_w) == 1
            and not is_strong_portrait_card
            and (a0 < 0.22 or (a0 < 0.45 and 0.34 <= cx0 <= 0.66 and 0.16 <= cy0 <= 0.58 and w0 > h0))
        ):
            return _make_full_frame(0.88)

    # Pass 2: Coarse Pyramid Pass (160px, relaxed edge_sup=0.18) when blurry, weak/empty, or suspicious inner box
    normal_kept = normal_pass["kept_orig"]
    normal_top_conf = normal_kept[0][0] if normal_kept else 0.0
    suspicious_inner = False
    if single_mode and not ring_aligned and normal_kept:
        n_paf = _polygon_area(normal_kept[0][1]) / max(1.0, float(orig_w * orig_h))
        n_rot = bool(normal_kept[0][4])
        suspicious_inner = (n_paf < 0.22) or (n_rot and n_paf < 0.36)
    need_coarse = bool(quality["isBlurry"]) or (not normal_kept) or (normal_top_conf < 0.55) or suspicious_inner

    if need_coarse:
        coarse_pass = _segment_at_scale(
            img=img,
            orig_w=orig_w,
            orig_h=orig_h,
            orig_ratio=orig_ratio,
            work_max_side=COARSE_WORK_MAX_SIDE,
            assume_single_card=single_mode,
            edge_sup_min=0.18,
            is_coarse=True,
            ring_aligned=ring_aligned,
        )
        kept = _select_multiscale_kept(
            normal_kept=normal_kept,
            coarse_kept=coarse_pass["kept_orig"],
            orig_w=orig_w,
            orig_h=orig_h,
            assume_single_card=single_mode,
            quality=quality,
            ring_aligned=ring_aligned,
        )
    else:
        kept = normal_kept

    # Pass 3: Directional edge-projection rescue for sharp non-ring single cards when segmentation
    # failed, returned weak confidence (< 0.56), returned a weak edge-clipped rotated card, or
    # latched onto a tiny rotated landscape inner-artwork box inside an upright full card.
    if single_mode and not ring_aligned and not quality["isBlurry"]:
        ep_mode = ""
        if not kept:
            ep_mode = "empty"
        else:
            top_sc, top_q, _, _, top_rot, top_ehit, _ = kept[0]
            top_paf = _polygon_area(top_q) / max(1.0, float(orig_w * orig_h))
            if top_sc < EDGE_PROJ_TRIGGER_CONF:
                ep_mode = "weak"
            elif top_rot and top_ehit >= 1 and top_sc < 0.72:
                ep_mode = "clipped_rot"
            elif top_rot and top_paf < 0.18:
                ep_mode = "tiny_rot"
        if ep_mode:
            ep_res = _edge_projection_rescue(img, orig_w, orig_h)
            if ep_res is not None:
                ep_score, ep_quad, ep_af = ep_res
                accept_ep = False
                if ep_mode == "empty":
                    accept_ep = ep_score >= EDGE_PROJ_EMPTY_ACCEPT_SCORE
                elif ep_mode == "weak":
                    accept_ep = ep_score >= EDGE_PROJ_ACCEPT_SCORE
                elif ep_mode == "clipped_rot":
                    ep_ehit = _quad_edges_touching_frame(ep_quad, orig_w, orig_h)
                    accept_ep = ep_score >= EDGE_PROJ_ACCEPT_SCORE and ep_ehit == 0 and ep_af >= 0.15
                elif ep_mode == "tiny_rot":
                    top_q = kept[0][1]
                    orig_area = max(1.0, float(orig_w * orig_h))
                    top_paf = _polygon_area(top_q) / orig_area
                    ep_paf = _polygon_area(ep_quad) / orig_area
                    accept_ep = (
                        ep_score >= EDGE_PROJ_ACCEPT_SCORE
                        and _quad_center_inside(top_q, ep_quad)
                        and ep_paf >= top_paf * 1.70
                        and ep_paf <= 0.78
                    )
                if accept_ep:
                    kept = [(min(0.95, ep_score * 0.85), ep_quad, ep_af, "quad", False, 0, 0.0)]

    # Green-Ring Trust Mode: verify strict full-card ring gates or return clean 8%-trimmed ring crop
    if ring_aligned:
        ring_quad = _build_ring_trust_quad(orig_w, orig_h)
        accepted = None
        for item in kept:
            score, q_orig, _, src_tag = item[:4]
            area_frac, aspect, dist_c = _quad_metrics_orig(q_orig, orig_w, orig_h)
            if (
                score >= RING_TRUST_MIN_SCORE
                and area_frac >= RING_TRUST_MIN_AREA
                and RING_TRUST_MIN_ASPECT <= aspect <= RING_TRUST_MAX_ASPECT
                and dist_c <= RING_TRUST_MAX_DIST_CENTER
            ):
                accepted = (score, q_orig, src_tag)
                break

        if accepted is None:
            ring_crop = warp_card_quad(img, ring_quad, CANONICAL_W, CANONICAL_H)
            if _quad_avg_width(ring_quad) >= OCR_HI_RES_MIN_WIDTH:
                ring_crop.info["ocr_crop"] = warp_card_quad(img, ring_quad, CANONICAL_W * 2, CANONICAL_H * 2)
            return [
                {
                    "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in ring_quad],
                    "crop": ring_crop,
                    "confidence": RING_TRUST_FALLBACK_CONF,
                    "fallback": False,
                    "source": "ring-trust",
                }
            ]

        score, q_orig, src_tag = accepted
        q_orig, _ = _ensure_portrait_quad(q_orig)
        crop = warp_card_quad(img, q_orig, CANONICAL_W, CANONICAL_H)
        q_final, crop_final, _ = _maybe_extract_slab_inner_quad(img, q_orig, crop)
        q_final, _ = _ensure_portrait_quad(q_final)
        if _quad_avg_width(q_final) >= OCR_HI_RES_MIN_WIDTH:
            crop_final.info["ocr_crop"] = warp_card_quad(img, q_final, CANONICAL_W * 2, CANONICAL_H * 2)

        conf_val = round(float(min(0.99, score)), 3)
        res_item: dict[str, Any] = {
            "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in q_final],
            "crop": crop_final,
            "confidence": conf_val,
            "fallback": False,
            "source": src_tag,
        }
        if conf_val < RING_ALT_CROP_CONF_THRESHOLD:
            ring_crop = warp_card_quad(img, ring_quad, CANONICAL_W, CANONICAL_H)
            if _quad_avg_width(ring_quad) >= OCR_HI_RES_MIN_WIDTH:
                ring_crop.info["ocr_crop"] = warp_card_quad(img, ring_quad, CANONICAL_W * 2, CANONICAL_H * 2)
            res_item["ring_crop"] = ring_crop
        return [res_item]

    limit = 1 if single_mode else max(1, max_cards)
    if kept:
        kept = kept[:limit]
        if len(kept) > 1:
            kept.sort(
                key=lambda item: (
                    round(float(item[1][:, 1].mean()) / max(orig_h * 0.20, 1.0)),
                    float(item[1][:, 0].mean()),
                )
            )
        results = []
        for item in kept:
            score, q_orig, _, src_tag, was_rot = item[:5]
            # Bottom-clipped partial card orientation guard: if a low-confidence single card is cut off
            # by the bottom frame edge (while top is well inside), rolling 90 deg sideways ruins recognition.
            preserve_bottom_clipped = False
            if (
                single_mode
                and not ring_aligned
                and was_rot
                and score < 0.58
                and float(q_orig[:, 1].max()) >= orig_h * 0.96
                and float(q_orig[:, 1].min()) >= orig_h * 0.15
            ):
                q_orig = np.array([q_orig[3], q_orig[0], q_orig[1], q_orig[2]], dtype=np.float64)
                preserve_bottom_clipped = True

            if not preserve_bottom_clipped:
                q_orig, _ = _ensure_portrait_quad(q_orig)
            crop = warp_card_quad(img, q_orig, CANONICAL_W, CANONICAL_H)
            q_final, crop_final, _ = _maybe_extract_slab_inner_quad(img, q_orig, crop)
            if not preserve_bottom_clipped:
                q_final, _ = _ensure_portrait_quad(q_final)

            if _quad_avg_width(q_final) >= OCR_HI_RES_MIN_WIDTH:
                crop_final.info["ocr_crop"] = warp_card_quad(img, q_final, CANONICAL_W * 2, CANONICAL_H * 2)

            conf_val = round(float(min(0.99, score)), 3)
            res_item = {
                "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in q_final],
                "crop": crop_final,
                "confidence": conf_val,
                "fallback": False,
                "source": src_tag,
            }
            if single_mode and _should_emit_alt_crops(
                conf_val, src_tag, _quad_bbox_area_frac(q_final, orig_w, orig_h), False
            ):
                alt_crops = _build_alt_crops(img, orig_w, orig_h)
                res_item["alt_crops"] = alt_crops
                crop_final.info["alt_crops"] = alt_crops
            results.append(res_item)
        return results

    # Fallback: saliency-centered aspect crop (honest fallback=True, conf=0.35!)
    fb_quad, fb_conf = _smart_fallback_quad(orig_w, orig_h, normal_pass["grad"], normal_pass["rgb"])
    fb_quad, _ = _ensure_portrait_quad(fb_quad)
    fb_crop = warp_card_quad(img, fb_quad, CANONICAL_W, CANONICAL_H)
    if _quad_avg_width(fb_quad) >= OCR_HI_RES_MIN_WIDTH:
        fb_crop.info["ocr_crop"] = warp_card_quad(img, fb_quad, CANONICAL_W * 2, CANONICAL_H * 2)
    fb_item: dict[str, Any] = {
        "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in fb_quad],
        "crop": fb_crop,
        "confidence": round(float(fb_conf), 3),
        "fallback": True,
        "source": "fallback",
    }
    if single_mode:
        alt_crops = _build_alt_crops(img, orig_w, orig_h)
        fb_item["alt_crops"] = alt_crops
        fb_crop.info["alt_crops"] = alt_crops
    return [fb_item]
