"""Pure Python (NumPy + Pillow) multi-card quadrilateral detector and perspective warper.

Round 2 upgrades (dual-parity with docs/js/quad-detector.js):
- Multi-pathway segmentation: edge-enclosed flood-fill, border-color deviation,
  chroma/saturation foreground (separates cards from dark desks, white paper & glare beams),
  Otsu adaptive luminance, and local-mean binder-pocket separator (splits 12-card binder pages)
- Interior texture validation (hard-rejects blank paper / uniform desk false positives)
- Card-back blue-oval penalty + center-proximity & non-clipped prior for single-card mode
- Automatic PSA/CGC/BGS graded slab header detection & inner-card re-projection warp
- Content-verified tight-scan guard (never mistakes 3:4 portrait desk photos for tight scans!)
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np
from PIL import Image, ImageOps

CANONICAL_W = 245
CANONICAL_H = 342
CARD_ASPECT = CANONICAL_W / CANONICAL_H  # 0.716374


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
    # Horizontal prefix sum
    cs_h = np.zeros((p.shape[0], p.shape[1] + 1), dtype=np.float64)
    np.cumsum(p, axis=1, out=cs_h[:, 1:])
    win = 2 * r + 1
    row_mean = (cs_h[:, win:] - cs_h[:, :-win]) / float(win)
    # Vertical prefix sum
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


def _compute_gradients(rgb: np.ndarray) -> np.ndarray:
    """Combined luminance + max-channel color Sobel gradient magnitude."""
    r = _box_blur3(rgb[:, :, 0].astype(np.float32))
    g = _box_blur3(rgb[:, :, 1].astype(np.float32))
    b = _box_blur3(rgb[:, :, 2].astype(np.float32))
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


def _simplify_hull_to_quad(hull: np.ndarray) -> np.ndarray | None:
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

    # Pokémon card back signature: dominant royal/navy blue across interior + dark blue rim, no yellow/silver card border
    r, g, b = samp_rgb[:, :, 0], samp_rgb[:, :, 1], samp_rgb[:, :, 2]
    blue_mask = (b > r + 22.0) & (b > g + 8.0) & (b > 70.0) & (r < 135.0)
    blue_frac = float(blue_mask.mean())
    # Sample outer rim (3..8% inset) to check if it's navy blue border (card back) vs yellow/silver/black front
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
    rim_blue = float(((rim_rgb[:, 2] > rim_rgb[:, 0] + 18.0) & (rim_rgb[:, 2] > rim_rgb[:, 1] + 5.0)).mean())
    looks_like_back = (blue_frac >= 0.42 and rim_blue >= 0.55) or (blue_frac >= 0.58)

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
    """Detect PSA / CGC / BGS graded slab header labels and re-project directly onto the inner card.

    Checks slab outer aspect ratio (0.50..0.675), bright low-saturation top label band (y: 0.04..0.21),
    and strong horizontal divider seam (y: 0.19..0.31). If matched, maps the inner card window back
    through the slab homography to original image coordinates and re-warps cleanly from full-res pixels.
    """
    w_est = 0.5 * (np.linalg.norm(quad_orig[1] - quad_orig[0]) + np.linalg.norm(quad_orig[2] - quad_orig[3]))
    h_est = 0.5 * (np.linalg.norm(quad_orig[3] - quad_orig[0]) + np.linalg.norm(quad_orig[2] - quad_orig[1]))
    if h_est < 40:
        return quad_orig, warped_crop, False
    aspect = w_est / h_est
    if not (0.50 <= aspect <= 0.71):
        return quad_orig, warped_crop, False

    arr = np.asarray(warped_crop, dtype=np.float32)  # (342, 245, 3)
    H, W, _ = arr.shape
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    chroma = arr.max(axis=2) - arr.min(axis=2)

    # Inspect top grading label band (y: 5%..20%, x: 14%..86%) using adaptive brightness so dimly-lit slabs work too!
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

    # White-balance-invariant slab check (handles blue/warm tinted lighting on PSA/CGC labels!)
    inner_hdr = arr[int(0.08 * H) : int(0.18 * H), int(0.16 * W) : int(0.84 * W)]
    hdr_bg_std = float(np.std(inner_hdr[:, :, 2] - inner_hdr[:, :, 1]))

    # Require unmistakable slab label paper in header (monochrome paper label brighter/less-saturated than card body)
    is_slab_header_neutral = (
        hdr_white_frac >= 0.38
        and hdr_mean_luma >= 95.0
        and hdr_med_chroma <= 40.0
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

    # Locate the horizontal label-to-card divider ridge in y: 19%..30%
    gy = np.abs(luma[2:, hdr_x0:hdr_x1] - luma[:-2, hdr_x0:hdr_x1]).mean(axis=1)
    div_y0, div_y1 = int(0.19 * H), int(0.30 * H)
    div_slice = gy[div_y0:div_y1]
    min_div = 10.0 if is_slab_header_neutral else 16.0
    if len(div_slice) == 0 or float(div_slice.max()) < min_div:
        return quad_orig, warped_crop, False
    y_label_end = div_y0 + int(np.argmax(div_slice))

    # Find actual inner card top edge just below the label divider (y_label_end + 3%..9%)
    # and bottom/left/right inner card edges via strong 1D gradient peaks
    gx = np.abs(luma[int(0.30 * H) : int(0.88 * H), 2:] - luma[int(0.30 * H) : int(0.88 * H), :-2]).mean(axis=0)
    left_band = gx[int(0.05 * W) : int(0.16 * W)]
    right_band = gx[int(0.84 * W) : int(0.95 * W)]
    u0 = float(int(0.05 * W) + int(np.argmax(left_band))) if len(left_band) and float(left_band.max()) > 8 else 0.095 * W
    u1 = float(int(0.84 * W) + int(np.argmax(right_band))) if len(right_band) and float(right_band.max()) > 8 else 0.905 * W

    # Top of card sits just below plastic divider bar (typically y ~ 0.255..0.285 of slab)
    top_search_0 = min(int(0.31 * H), max(int(0.24 * H), y_label_end + int(0.025 * H)))
    top_search_1 = min(int(0.34 * H), top_search_0 + int(0.06 * H))
    top_band = gy[top_search_0:top_search_1]
    v0 = float(top_search_0 + int(np.argmax(top_band))) if len(top_band) and float(top_band.max()) > 10 else max(0.26 * H, y_label_end + 0.04 * H)

    # Bottom of card sits around 0.90..0.95 of slab; also enforce exact Pokémon card aspect (~0.716)
    # In slab normalized coords, card width in pixels is (u1 - u0) * (w_est / W), height is (v1 - v0) * (h_est / H)
    card_w_orig = (u1 - u0) * (w_est / W)
    expected_v_span = (card_w_orig / CARD_ASPECT) * (H / h_est)
    v1_est = min(0.955 * H, v0 + expected_v_span)
    bot_s0 = max(int(0.86 * H), int(v1_est - 0.04 * H))
    bot_s1 = min(int(0.97 * H), int(v1_est + 0.04 * H))
    bot_band = gy[bot_s0:bot_s1]
    if len(bot_band) and float(bot_band.max()) > 10:
        v1 = float(bot_s0 + int(np.argmax(bot_band)))
    else:
        v1 = v1_est

    # Sanity-check inner card bounds
    if (u1 - u0) < 0.65 * W or (v1 - v0) < 0.52 * H:
        u0, u1 = 0.095 * W, 0.905 * W
        v0, v1 = 0.26 * H, 0.925 * H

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
    """Distinguish a clean tight card scan (e.g. 600x825 TCGdex) from a 3:4 (0.75) portrait desk photo!

    On a tight card scan:
      - Outer 0..3.5% rim is uniform card border (yellow/silver/gold/black), while
      - The inner card ring (7..16% inset from all 4 edges) ALREADY contains card art/header/text,
        showing strong color contrast & edge gradient vs the outer border!
    On a 3:4 desk photo (rw_gh_03, rw_gh_04, rw_gh_06, rw_leo_08):
      - Both 0..3.5% AND 7..16% are smooth desk background (low gradient, similar color to outer rim)!
    """
    if not (0.66 <= orig_ratio <= 0.78):
        return False
    h, w, _ = rgb.shape
    # A genuine tight card scan has matching top & bottom card borders
    # (rejects cluttered hand-held / shelf backgrounds like bright objects on top & desk/hand on bottom!)
    top_med = np.median(rgb[:4, :, :].reshape(-1, 3).astype(np.float32), axis=0)
    bot_med = np.median(rgb[-4:, :, :].reshape(-1, 3).astype(np.float32), axis=0)
    if float(np.linalg.norm(top_med - bot_med)) > 58.0:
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

    # Tight card scans have rich card artwork/text right inside the 7..16% ring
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


def detect_cards(
    image_path_or_pil: Any,
    max_cards: int = 16,
    assume_single_card: bool = False,
) -> list[dict[str, Any]]:
    """Detect 1 or more Pokémon cards and return canonical 245x342 warped crops.

    Returns a list of dicts:
        {
            "quad": [[x0, y0], [x1, y1], [x2, y2], [x3, y3]],
            "crop": PIL.Image (245x342 RGB),
            "confidence": float (0..1),
            "fallback": bool,
        }
    """
    img = _load_pil(image_path_or_pil)
    orig_w, orig_h = img.size
    if orig_w < 20 or orig_h < 20:
        return []

    orig_ratio = orig_w / float(orig_h)

    max_dim = 384
    scale = min(1.0, max_dim / float(max(orig_w, orig_h)))
    work_w = max(32, int(round(orig_w * scale)))
    work_h = max(32, int(round(orig_h * scale)))
    work_img = img.resize((work_w, work_h), Image.Resampling.BILINEAR)
    rgb = np.asarray(work_img, dtype=np.uint8)
    work_area = float(work_w * work_h)

    grad = _compute_gradients(rgb)
    g_p75 = float(np.percentile(grad, 75))
    g_p85 = float(np.percentile(grad, 85))
    g_thresh = max(12.0, g_p85 * 0.68)

    # Outer 4px border color statistics
    border_pixels = np.concatenate(
        [
            rgb[:4, :, :].reshape(-1, 3),
            rgb[-4:, :, :].reshape(-1, 3),
            rgb[:, :4, :].reshape(-1, 3),
            rgb[:, -4:, :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    border_med = np.median(border_pixels, axis=0)
    border_std = float(np.mean(np.std(border_pixels, axis=0)))
    color_dist = np.linalg.norm(rgb.astype(np.float32) - border_med.reshape(1, 1, 3), axis=2)

    tight_scan = _is_tight_card_scan(rgb, grad, orig_ratio, border_med, border_std)

    luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
    chroma = (rgb.max(axis=2).astype(np.float32) - rgb.min(axis=2).astype(np.float32))
    b_luma = float(0.299 * border_med[0] + 0.587 * border_med[1] + 0.114 * border_med[2])

    # Build complementary segmentation masks
    masks: list[tuple[str, np.ndarray]] = []

    # Pathway 1: Edge-enclosed regions (with & without bridging dilation)
    for tag_e, thr_e, dil_it in (
        ("edge_hi", max(16.0, g_p85), 1),
        ("edge_lo", max(11.0, g_p75 * 1.05), 1),
        ("edge_tight", max(15.0, g_p85 * 0.95), 0),
    ):
        em = grad > thr_e
        blocked = _dilate3(em, dil_it) if dil_it > 0 else em
        bg_reach = _flood_background_from_edges(blocked)
        if float(bg_reach.mean()) >= 0.05:
            enc = ~bg_reach
            clean = _dilate3(_erode3(enc, 1), 1)
            masks.append((tag_e, clean))

    # Pathway 2: Border-color deviation (great on clean desks & mats)
    if border_std < 62.0:
        for thresh in (max(24.0, border_std * 1.6), max(40.0, border_std * 2.4)):
            fg = color_dist > thresh
            masks.append((f"cdist_{int(thresh)}", _dilate3(_erode3(fg, 1), 1)))

    # Pathway 3: Otsu global luminance (handles dark desks, bright desks, cluttered edges)
    otsu_t = _otsu_threshold(luma)
    fg_hi = luma > max(otsu_t, b_luma + 18.0) if b_luma < 130.0 else (luma > otsu_t)
    masks.append(("otsu_hi", _dilate3(_erode3(fg_hi, 1), 1)))
    if not assume_single_card:
        # Extra eroded pass splits closely-spaced binder pockets cleanly across thin dark seams!
        masks.append(("otsu_hi_split", _erode3(fg_hi, 1)))
    if b_luma > 140.0:
        fg_lo = luma < min(otsu_t, b_luma - 22.0)
        masks.append(("otsu_lo", _dilate3(_erode3(fg_lo, 1), 1)))

    # Pathway 4: Chroma / color-saturation foreground
    # Separates colorful Pokémon cards from dark desks, blank white paper (rw_gh_05),
    # white diagonal glare beams (syn_la_15), and black/gray binder pages!
    for cthr in (26.0, 40.0):
        c_fg = chroma > cthr
        # Close tiny internal neutral gaps (white text/eyes) via dilate->erode, then fill holes
        c_closed = _erode3(_dilate3(c_fg, 1), 1)
        masks.append((f"chroma_{int(cthr)}", c_closed))
        if cthr == 26.0:
            # Fill interior holes enclosed by colored card border (e.g. white text box inside yellow border)
            bg_c = _flood_background_from_edges(c_closed)
            if float(bg_c.mean()) >= 0.08:
                masks.append(("chroma_filled", _dilate3(_erode3(~bg_c, 1), 1)))

    # Pathway 5: Local-mean adaptive contrast (splits adjacent cards in binder pages!)
    loc_rad = max(14, min(work_w, work_h) // 10)
    loc_mean = _box_mean(luma, loc_rad)
    # Pure luminance binder splitter (keeps dark plastic seams open even when glare/yellow neighbors touch)
    masks.append(("local_luma_split", _erode3(luma > loc_mean + 8.0, 1)))
    loc_fg = (luma > loc_mean + 8.0) | (chroma > 46.0)
    masks.append(("local_binder", _erode3(loc_fg, 1)))

    # Allow smaller tilted cards down to 2.0% of image area even in single-card mode
    min_area_frac = 0.020 if assume_single_card else 0.018
    min_area_px = max(200, int(work_area * min_area_frac))

    candidates: list[tuple[float, np.ndarray, float]] = []

    for tag, m in masks:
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

            simp_quad = _simplify_hull_to_quad(hull)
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
            if w_est < 16 or h_est < 22:
                continue
            aspect = w_est / h_est
            # Allow raw cards (~0.716) AND PSA/CGC/BGS slabs (~0.58-0.63) with perspective tolerance
            if aspect < 0.48 or aspect > 0.92:
                continue

            # Aspect score: peak at card aspect 0.716, gentler shoulder down to slab aspect 0.58
            if 0.56 <= aspect <= 0.66:
                aspect_err = abs(aspect - 0.61) / 0.61
                aspect_score = max(0.55, 0.92 - aspect_err * 1.4)
            else:
                aspect_err = abs(aspect - CARD_ASPECT) / CARD_ASPECT
                aspect_score = max(0.0, 1.0 - aspect_err * 2.2)

            edge_sup = _quad_edge_support(ordered, grad, g_thresh)
            if edge_sup < 0.28:
                continue

            # Interior texture check: reject blank white paper / empty walls / flat mats!
            int_grad, int_std, int_chroma, looks_like_back = _quad_interior_stats(ordered, rgb, grad)
            if int_grad < 5.0 and int_std < 18.0:
                continue
            if int_std < 14.0:
                continue

            # Texture richness bonus (real Pokémon cards have high art/text gradient & color variance)
            tex_score = min(1.0, (int_grad / 16.0) * 0.6 + (int_std / 42.0) * 0.4)
            chroma_bonus = min(0.06, (int_chroma / 60.0) * 0.06)
            size_bonus = min(1.0, math.sqrt(area_frac / 0.16))

            score = (
                0.28 * aspect_score
                + 0.28 * min(1.0, edge_sup / 0.85)
                + 0.18 * min(1.0, fill_ratio / 0.92)
                + 0.18 * tex_score
                + 0.08 * size_bonus
                + chroma_bonus
            )

            # Card-back penalty (prevents picking blue Pokémon card back in binder photos!)
            if looks_like_back:
                score -= 0.42

            if assume_single_card:
                # Center-proximity bonus & border-clipped penalty (avoids off-center binder neighbors!)
                cx_n = float(ordered[:, 0].mean()) / work_w
                cy_n = float(ordered[:, 1].mean()) / work_h
                dist_c = math.hypot(cx_n - 0.5, cy_n - 0.5)
                score += 0.16 * max(0.0, 1.0 - dist_c / 0.52)
                if edges_hit >= 1:
                    score -= 0.14 * edges_hit
                if was_rotated and edges_hit >= 1:
                    # Half-cut top/bottom binder neighbor looks landscape & gets rotated 90 deg
                    score -= 0.18

            if score >= 0.46:
                candidates.append((score, ordered, area_frac))

    # NMS + nested-box filtering (discard inner artwork boxes inside a larger valid card,
    # while preventing a merged 2-card blob from eating two separate valid cards in multi-card mode!)
    candidates.sort(key=lambda item: item[0], reverse=True)
    kept: list[tuple[float, np.ndarray, float]] = []
    for score, q, afrac in candidates:
        # In multi-card mode, if q encloses 2+ already-kept disjoint cards, q is a merged multi-card blob -> reject!
        if not assume_single_card:
            enclosed_count = sum(
                1 for _, kq, ka in kept if _quad_center_inside(kq, q) and ka <= afrac * 0.65
            )
            if enclosed_count >= 2:
                continue

        duplicate = False
        for k_idx, (ks, kq, ka) in enumerate(kept):
            iou = _quad_bbox_iou(q, kq)
            if iou > 0.40:
                if afrac > ka * 1.55 and score >= ks - 0.12:
                    # Only replace if q doesn't also overlap another kept card
                    other_overlaps = sum(
                        1 for j, (_, oq, _) in enumerate(kept) if j != k_idx and (_quad_bbox_iou(q, oq) > 0.18 or _quad_center_inside(oq, q))
                    )
                    if other_overlaps == 0:
                        kept[k_idx] = (score, q, afrac)
                duplicate = True
                break
            if _quad_center_inside(q, kq) and afrac < ka * 0.65:
                duplicate = True
                break
            if _quad_center_inside(kq, q) and ka < afrac * 0.65 and score >= ks - 0.12:
                other_overlaps = sum(
                    1 for j, (_, oq, _) in enumerate(kept) if j != k_idx and (_quad_bbox_iou(q, oq) > 0.18 or _quad_center_inside(oq, q))
                )
                if other_overlaps == 0:
                    kept[k_idx] = (score, q, afrac)
                duplicate = True
                break
        if not duplicate:
            kept.append((score, q, afrac))

    # In multi-card mode, also check if any kept box is a merged 2-card container that arrived BEFORE
    # two separate smaller candidates — if we drop merged wide blobs (>1.75x median area of other cards)
    # when separate cards exist inside, re-run pass: even simpler, check if a kept card has aspect ~0.58-0.66
    # AND its width > height (i.e. 2 side-by-side cards merged horizontally) while other kept cards are upright!
    if not assume_single_card and len(kept) >= 3:
        med_area = float(np.median([item[2] for item in kept]))
        # Find any raw candidate that cleanly splits a suspiciously oversized (>1.65x median) merged blob
        split_replacements: dict[int, list[tuple[float, np.ndarray, float]]] = {}
        for k_idx, (ks, kq, ka) in enumerate(kept):
            if ka < med_area * 1.65:
                continue
            # Look for 2+ non-overlapping candidates inside kq whose areas match med_area
            sub_cands = []
            for sc, cq, ca in candidates:
                if ca < med_area * 0.55 or ca > med_area * 1.45:
                    continue
                if not _quad_center_inside(cq, kq):
                    continue
                if all(_quad_bbox_iou(cq, sq) < 0.25 for _, sq, _ in sub_cands):
                    sub_cands.append((sc, cq, ca))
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

    # Drop tiny spurious boxes much smaller than the main card(s)
    if len(kept) > 1 and not assume_single_card:
        max_afrac = max(item[2] for item in kept)
        kept = [item for item in kept if item[2] >= max_afrac * 0.30]

    def _make_full_frame(conf: float) -> list[dict[str, Any]]:
        full_quad = np.array(
            [[0.0, 0.0], [float(orig_w), 0.0], [float(orig_w), float(orig_h)], [0.0, float(orig_h)]],
            dtype=np.float64,
        )
        crop = img.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
        if orig_w >= 320:
            crop.info["ocr_crop"] = img.resize((CANONICAL_W * 2, CANONICAL_H * 2), Image.Resampling.BICUBIC)
        return [
            {
                "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in full_quad],
                "crop": crop,
                "confidence": conf,
                "fallback": False,
            }
        ]

    # Content-verified tight card scan guard (ONLY triggers on true tight scans, NEVER 3:4 desk photos!)
    if tight_scan:
        if not kept or kept[0][2] > 0.76:
            return _make_full_frame(0.92)
        q0, a0 = kept[0][1], kept[0][2]
        w0 = float(q0[:, 0].max() - q0[:, 0].min()) / work_w
        h0 = float(q0[:, 1].max() - q0[:, 1].min()) / work_h
        cx0 = float(q0[:, 0].mean()) / work_w
        cy0 = float(q0[:, 1].mean()) / work_h
        if a0 < 0.55 and 0.34 <= cx0 <= 0.66 and cy0 <= 0.45 and w0 >= 0.64:
            return _make_full_frame(0.90)
        if len(kept) == 1 and (a0 < 0.22 or (a0 < 0.45 and 0.34 <= cx0 <= 0.66 and 0.16 <= cy0 <= 0.58 and w0 > h0)):
            return _make_full_frame(0.88)

    limit = 1 if assume_single_card else max(1, max_cards)
    if kept:
        kept = kept[:limit]
        if len(kept) > 1:
            kept.sort(
                key=lambda item: (
                    round(float(item[1][:, 1].mean()) / max(work_h * 0.20, 1.0)),
                    float(item[1][:, 0].mean()),
                )
            )
        sx = orig_w / float(work_w)
        sy = orig_h / float(work_h)
        results = []
        for score, q_work, _ in kept:
            q_orig = np.stack([q_work[:, 0] * sx, q_work[:, 1] * sy], axis=1)
            q_orig[:, 0] = np.clip(q_orig[:, 0], 0.0, float(orig_w))
            q_orig[:, 1] = np.clip(q_orig[:, 1], 0.0, float(orig_h))
            crop = warp_card_quad(img, q_orig, CANONICAL_W, CANONICAL_H)

            # Check for PSA / CGC / BGS graded slab header & extract inner card cleanly
            q_final, crop_final, _ = _maybe_extract_slab_inner_quad(img, q_orig, crop)

            q_w = float(np.linalg.norm(q_final[1] - q_final[0]))
            if q_w >= 300.0:
                crop_final.info["ocr_crop"] = warp_card_quad(img, q_final, CANONICAL_W * 2, CANONICAL_H * 2)

            results.append(
                {
                    "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in q_final],
                    "crop": crop_final,
                    "confidence": round(float(min(0.99, score)), 3),
                    "fallback": False,
                }
            )
        return results

    # Fallback: saliency-centered aspect crop (honest fallback=True, conf=0.35!)
    fb_quad, fb_conf = _smart_fallback_quad(orig_w, orig_h, grad, rgb)
    fb_crop = warp_card_quad(img, fb_quad, CANONICAL_W, CANONICAL_H)
    if float(np.linalg.norm(fb_quad[1] - fb_quad[0])) >= 300.0:
        fb_crop.info["ocr_crop"] = warp_card_quad(img, fb_quad, CANONICAL_W * 2, CANONICAL_H * 2)
    return [
        {
            "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in fb_quad],
            "crop": fb_crop,
            "confidence": round(float(fb_conf), 3),
            "fallback": True,
        }
    ]
