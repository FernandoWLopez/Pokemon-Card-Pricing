#!/usr/bin/env python3
"""Generate the reproducible V2 Brutal Webcam/Blur Gauntlet (100 cases).

Strictly separated in `bucket: "webcam_blur_gauntlet"` and NEVER mixed into
`real_wild` metrics. Uses a deterministic card-ID hash split shared with Wave 2
training (`ml/train_adapter.py`) to guarantee 0.0% train/test leakage:

    def is_held_out_test_card(card_id: str) -> bool:
        return int(hashlib.md5(card_id.encode("utf-8")).hexdigest()[:8], 16) % 5 == 0

85 non-look-alike gauntlet cases strictly select cards where
`is_held_out_test_card(card_id) == True` (excluding cards already used in V1
benchmarks and V2 wild manifest if present). 15 explicit look-alike trap probes
are tagged `split: "look_alike_probe"`. Every test card ID across V1 real_wild,
V1 synthetic_stress, webcam_blur_gauntlet, and (if present)
wild_sources_manifest_v2.json is exported to `benchmarks/held_out_ids.json`.

Usage:
    python benchmarks/generate_webcam_gauntlet.py
    python benchmarks/generate_webcam_gauntlet.py --rebuild-held-out-only
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
CARDS_META_PATH = REPO_ROOT / "docs" / "data" / "cards-meta.json.gz"
GROUND_TRUTH_V1_PATH = REPO_ROOT / "benchmarks" / "ground_truth.json"
WILD_V2_MANIFEST_PATH = REPO_ROOT / "benchmarks" / "wild_sources_manifest_v2.json"
OUT_DIR = REPO_ROOT / "benchmarks" / "stress_images" / "gauntlet"
MANIFEST_PATH = REPO_ROOT / "benchmarks" / "gauntlet_manifest.json"
HELD_OUT_PATH = REPO_ROOT / "benchmarks" / "held_out_ids.json"
CACHE_DIR = REPO_ROOT / "ml" / ".cache" / "stress_refs"

RNG_SEED = 20261231
CARD_W, CARD_H = 350, 489
MAX_LONG_SIDE = 960
JPEG_QUALITY = 82
DISK_BUDGET_MB = 20.0

_POCKET_SET_RE = re.compile(r"^(?:A\d+[a-z]?|B\d+[a-z]?|P-[A-Z])$")

# 15 explicit must-test look-alike serial/reprint traps
LOOK_ALIKE_PROBE_IDS = [
    "bw4-51",
    "bw11-52",
    "bwp-BW38",
    "bw1-47",
    "bw1-114",
    "base1-4",
    "base4-4",
    "xy12-11",
    "base1-58",
    "xy12-35",
    "cel25-5",
    "swshp-SWSH020",
    "swsh12.5-160",
    "base1-10",
    "xy12-51",
]


def is_held_out_test_card(card_id: str) -> bool:
    """Deterministic card-ID split shared with Wave 2 adapter training."""
    return int(hashlib.md5(card_id.encode("utf-8")).hexdigest()[:8], 16) % 5 == 0


def is_pocket_card(set_id: str, image_base: str) -> bool:
    if "/tcgp/" in (image_base or ""):
        return True
    return bool(_POCKET_SET_RE.match(set_id or ""))


def compute_sharpness(img: Image.Image) -> dict[str, float]:
    """Pure-NumPy discrete Laplacian variance sharpness at native and 480px scale."""
    gray_native = np.asarray(img.convert("L"), dtype=np.float32)

    def _lap_var(arr: np.ndarray) -> float:
        if arr.shape[0] < 3 or arr.shape[1] < 3:
            return 0.0
        lap = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * arr[1:-1, 1:-1]
        )
        return float(np.var(lap))

    native_var = _lap_var(gray_native)
    w, h = img.size
    scale = 480.0 / float(max(w, h))
    nw, nh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    gray_480 = np.asarray(
        img.convert("L").resize((nw, nh), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    norm_var = _lap_var(gray_480)
    return {
        "sharpness_native": round(native_var, 2),
        "sharpness_norm480": round(norm_var, 2),
        "brightness_mean": round(float(np.mean(gray_native)), 2),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_physical_cards() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    with gzip.open(CARDS_META_PATH, "rt", encoding="utf-8") as f:
        rows = json.load(f)
    physical: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for r in rows:
        cid, name, local_id, set_id, set_name, set_off, img_base = r[:7]
        if not img_base or is_pocket_card(str(set_id), str(img_base)):
            continue
        meta = {
            "id": str(cid),
            "name": str(name),
            "localId": str(local_id),
            "setId": str(set_id),
            "setName": str(set_name),
            "setOfficial": set_off,
            "imageBase": str(img_base),
        }
        physical.append(meta)
        by_id[meta["id"]] = meta
    return physical, by_id


def _load_manifest_card_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"] if isinstance(data, dict) and "items" in data else list(data)
    ids: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            for cid in item.get("card_ids") or []:
                if cid:
                    ids.add(str(cid))
    return ids


def rebuild_held_out_ids() -> list[str]:
    """Collect sorted unique test card IDs across V1, gauntlet, and V2 wild manifests."""
    ids: set[str] = set()
    sources = [
        ("v1_ground_truth", GROUND_TRUTH_V1_PATH),
        ("gauntlet_manifest", MANIFEST_PATH),
        ("wild_v2_manifest", WILD_V2_MANIFEST_PATH),
    ]
    for label, path in sources:
        got = _load_manifest_card_ids(path)
        print(f"  held-out source {label}: {len(got)} card IDs ({'present' if path.exists() else 'absent'})")
        ids.update(got)

    sorted_ids = sorted(ids)
    HELD_OUT_PATH.write_text(json.dumps(sorted_ids, indent=2), encoding="utf-8")
    print(f"Wrote {len(sorted_ids)} unique held-out card IDs -> {HELD_OUT_PATH}")
    return sorted_ids


def _stratified_held_out_pool(
    physical_cards: list[dict[str, Any]],
    exclude_ids: set[str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build a deterministic era/set-diverse pool of held-out test cards."""
    by_set: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for meta in physical_cards:
        cid = meta["id"]
        if cid in exclude_ids:
            continue
        if not is_held_out_test_card(cid):
            continue
        by_set[meta["setId"]].append(meta)

    set_keys = sorted(by_set.keys())
    rng.shuffle(set_keys)
    for sk in set_keys:
        by_set[sk].sort(key=lambda m: m["id"])
        rng.shuffle(by_set[sk])

    # Round-robin across sets so vintage, EX, DP, BW, XY, SM, SWSH, SV, and promos mix evenly
    pool: list[dict[str, Any]] = []
    idx = 0
    while True:
        added = 0
        for sk in set_keys:
            bucket = by_set[sk]
            if idx < len(bucket):
                pool.append(bucket[idx])
                added += 1
        if added == 0:
            break
        idx += 1
    return pool


def _fetch_card_image(meta: dict[str, Any], session: requests.Session, prefer_high: bool = True) -> Image.Image | None:
    """Stream TCGdex card scan through ml/.cache/stress_refs/, reusing existing cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cid = meta["id"]
    img_file = CACHE_DIR / f"{cid}.webp"
    meta_file = CACHE_DIR / f"{cid}.json"

    if not meta_file.exists():
        meta_file.write_text(json.dumps(meta), encoding="utf-8")

    if img_file.exists():
        try:
            with Image.open(img_file) as im:
                return im.convert("RGBA").resize((CARD_W, CARD_H), Image.Resampling.LANCZOS)
        except Exception:
            img_file.unlink(missing_ok=True)

    urls = (
        [f"{meta['imageBase']}/high.webp", f"{meta['imageBase']}/low.webp"]
        if prefer_high
        else [f"{meta['imageBase']}/low.webp", f"{meta['imageBase']}/high.webp"]
    )
    for url in urls:
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 200 and len(r.content) > 1000:
                img_file.write_bytes(r.content)
                with Image.open(BytesIO(r.content)) as im:
                    return im.convert("RGBA").resize((CARD_W, CARD_H), Image.Resampling.LANCZOS)
        except Exception:
            continue
    return None


def _solve_perspective_coeffs(
    dst_pts: list[tuple[float, float]],
    src_pts: list[tuple[float, float]],
) -> tuple[float, ...]:
    matrix = []
    rhs = []
    for (xd, yd), (xs, ys) in zip(dst_pts, src_pts):
        matrix.append([xd, yd, 1, 0, 0, 0, -xs * xd, -xs * yd])
        matrix.append([0, 0, 0, xd, yd, 1, -ys * xd, -ys * yd])
        rhs.extend([xs, ys])
    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    return tuple(float(x) for x in np.linalg.solve(a, b))


def _make_background(kind: str, size: tuple[int, int], rng: random.Random) -> Image.Image:
    w, h = size
    np_rng = np.random.default_rng(rng.randint(0, 10**9))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if kind == "wood":
        base = np.array([rng.uniform(102, 138), rng.uniform(72, 102), rng.uniform(46, 70)], dtype=np.float32)
        grain = (
            np.sin(yy * 0.14 + np.sin(xx * 0.013) * 3.5) * 14.0
            + np.sin(yy * 0.41 + xx * 0.005) * 5.0
            + np_rng.normal(0, 4.5, (h, w))
        )
        plank = ((yy // 180) % 2) * 11.0 - 5.5
        rgb = base[None, None, :] + (grain + plank)[:, :, None] * np.array([1.0, 0.78, 0.55])
    elif kind == "fabric":
        base = np.array([rng.uniform(46, 82), rng.uniform(54, 88), rng.uniform(66, 98)], dtype=np.float32)
        weave = (np.sin(xx * 0.9) * np.cos(yy * 0.9)) * 7.0 + np_rng.normal(0, 6.0, (h, w))
        vignette = 1.0 - 0.22 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        rgb = (base[None, None, :] + weave[:, :, None]) * vignette[:, :, None]
    elif kind == "clutter":
        # Busy indoor desk clutter: muted colored blocks, stripes, and soft blobs
        base = np.array([rng.uniform(58, 92), rng.uniform(56, 88), rng.uniform(58, 96)], dtype=np.float32)
        rgb = base[None, None, :] + np_rng.normal(0, 8.0, (h, w, 3))
        img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(8, 16)):
            x0 = rng.randint(-40, w - 20)
            y0 = rng.randint(-40, h - 20)
            x1 = x0 + rng.randint(50, w // 2)
            y1 = y0 + rng.randint(40, h // 3)
            col = (rng.randint(30, 175), rng.randint(30, 165), rng.randint(30, 175))
            if rng.random() < 0.6:
                draw.rectangle([x0, y0, x1, y1], fill=col)
            else:
                draw.ellipse([x0, y0, x1, y1], fill=col)
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.0, 5.0)))
        rgb = np.asarray(img, dtype=np.float32)
    else:  # slate
        base = np.array([rng.uniform(36, 58), rng.uniform(40, 62), rng.uniform(46, 68)], dtype=np.float32)
        mottle = (
            np.sin(xx * 0.022) * np.cos(yy * 0.018) * 10.0
            + np.sin((xx + yy) * 0.044) * 4.5
            + np_rng.normal(0, 5.5, (h, w))
        )
        rgb = base[None, None, :] + mottle[:, :, None]

    lx = rng.uniform(-0.18, 0.18)
    ly = rng.uniform(-0.18, 0.18)
    grad = 1.0 + lx * ((xx - w / 2) / w) + ly * ((yy - h / 2) / h)
    rgb = np.clip(rgb * grad[:, :, None], 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _add_sleeve(card_rgba: Image.Image, rng: random.Random) -> Image.Image:
    pad_x, pad_y = 12, 16
    w, h = card_rgba.size
    canvas = Image.new("RGBA", (w + 2 * pad_x, h + 2 * pad_y), (226, 234, 245, 56))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([1, 1, canvas.width - 2, canvas.height - 2], outline=(246, 250, 255, 130), width=2)
    canvas.alpha_composite(card_rgba, (pad_x, pad_y))

    streak = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(streak)
    x_start = rng.randint(-60, canvas.width // 2)
    sd.polygon(
        [
            (x_start, 0),
            (x_start + rng.randint(45, 100), 0),
            (x_start + rng.randint(200, 320), canvas.height),
            (x_start + rng.randint(140, 240), canvas.height),
        ],
        fill=(255, 255, 255, rng.randint(58, 105)),
    )
    streak = streak.filter(ImageFilter.GaussianBlur(radius=rng.uniform(7, 12)))
    canvas.alpha_composite(streak)
    return canvas


def _add_glare_band(
    img: Image.Image,
    rng: random.Random,
    holo_rainbow: bool = False,
    strength_range: tuple[float, float] = (145.0, 215.0),
) -> Image.Image:
    w, h = img.size
    overlay = np.zeros((h, w, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = math.radians(rng.uniform(20, 62) * rng.choice([-1, 1]))
    cx = w * rng.uniform(0.30, 0.70)
    cy = h * rng.uniform(0.25, 0.72)
    dist = (xx - cx) * math.cos(angle) + (yy - cy) * math.sin(angle)
    sigma = rng.uniform(22, 54)
    band = np.exp(-0.5 * (dist / sigma) ** 2)
    strength = rng.uniform(*strength_range)
    if holo_rainbow:
        r = 0.55 + 0.45 * np.sin(dist * 0.09)
        g = 0.55 + 0.45 * np.sin(dist * 0.09 + 2.1)
        b = 0.55 + 0.45 * np.sin(dist * 0.09 + 4.2)
        overlay[:, :, 0] = band * strength * (0.65 + 0.35 * r)
        overlay[:, :, 1] = band * strength * (0.65 + 0.35 * g)
        overlay[:, :, 2] = band * strength * (0.65 + 0.35 * b)
    else:
        overlay[:, :, :] = (band * strength)[:, :, None]
    arr = np.asarray(img, dtype=np.float32)
    return Image.fromarray(np.clip(arr + overlay, 0, 255).astype(np.uint8), mode="RGB")


def _add_thumb_occlusion(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    out = img.copy().convert("RGBA")
    draw = ImageDraw.Draw(out)
    corner = rng.choice(["bl", "br", "ml", "mr"])
    skin = (rng.randint(172, 224), rng.randint(128, 178), rng.randint(102, 150), 255)
    shadow = (35, 22, 18, 95)
    if corner == "bl":
        box = (int(w * 0.02), int(h * 0.66), int(w * 0.36), int(h * 0.99))
        sbox = (box[0] + 10, box[1] - 6, box[2] + 14, box[3] + 6)
    elif corner == "br":
        box = (int(w * 0.64), int(h * 0.66), int(w * 0.98), int(h * 0.99))
        sbox = (box[0] - 14, box[1] - 6, box[2] - 10, box[3] + 6)
    elif corner == "ml":
        box = (int(w * 0.0), int(h * 0.37), int(w * 0.29), int(h * 0.63))
        sbox = (box[0] + 8, box[1] + 4, box[2] + 12, box[3] + 8)
    else:
        box = (int(w * 0.71), int(h * 0.37), int(w * 1.0), int(h * 0.63))
        sbox = (box[0] - 12, box[1] + 4, box[2] - 8, box[3] + 8)
    ov = Image.new("RGBA", out.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.ellipse(sbox, fill=shadow)
    ov = ov.filter(ImageFilter.GaussianBlur(radius=9))
    out.alpha_composite(ov)
    draw.ellipse(box, fill=skin, outline=(140, 100, 78, 255), width=2)
    return out.convert("RGB")


def _place_card_perspective(
    bg: Image.Image,
    card_rgba: Image.Image,
    center: tuple[float, float],
    scale: float,
    tilt_deg: float,
    skew_strength: float,
    rng: random.Random,
) -> Image.Image:
    cw, ch = card_rgba.size
    hw, hh = cw * scale / 2.0, ch * scale / 2.0
    top_narrow = skew_strength * hw * rng.choice([0.6, 1.0])
    shear = skew_strength * hw * rng.uniform(-0.35, 0.35)
    corners = [
        (-hw + top_narrow + shear, -hh),
        (hw - top_narrow + shear, -hh),
        (hw, hh),
        (-hw, hh),
    ]
    rad = math.radians(tilt_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    cx, cy = center
    dst_pts = [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in corners]
    src_pts = [(0.0, 0.0), (float(cw), 0.0), (float(cw), float(ch)), (0.0, float(ch))]
    coeffs = _solve_perspective_coeffs(dst_pts, src_pts)
    warped = card_rgba.transform(bg.size, Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC)
    alpha = warped.split()[3]
    shadow_layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    shadow_mask = alpha.filter(ImageFilter.GaussianBlur(radius=9))
    shadow_layer.paste((0, 0, 0, 128), (8, 12), shadow_mask)
    canvas = bg.convert("RGBA")
    canvas.alpha_composite(shadow_layer)
    canvas.alpha_composite(warped)
    return canvas.convert("RGB")


def _apply_warm_noise(
    img: Image.Image,
    rng: random.Random,
    dim: bool = False,
    noise_sigma: tuple[float, float] = (3.5, 8.5),
) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    np_rng = np.random.default_rng(rng.randint(0, 10**9))
    if dim:
        gain = np.array(
            [rng.uniform(0.64, 0.80), rng.uniform(0.56, 0.72), rng.uniform(0.42, 0.56)],
            dtype=np.float32,
        )
    else:
        gain = np.array(
            [rng.uniform(0.94, 1.08), rng.uniform(0.86, 0.98), rng.uniform(0.70, 0.86)],
            dtype=np.float32,
        )
    sigma = rng.uniform(*noise_sigma)
    noise = np_rng.normal(0.0, sigma, arr.shape)
    out = np.clip(arr * gain[None, None, :] + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _apply_sensor_noise(img: Image.Image, rng: random.Random, sigma_range: tuple[float, float]) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    np_rng = np.random.default_rng(rng.randint(0, 10**9))
    noise = np_rng.normal(0.0, rng.uniform(*sigma_range), arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")


def _apply_directional_motion_blur(img: Image.Image, length: int, angle_deg: float) -> Image.Image:
    """Apply anti-aliased directional linear PSF via edge-padded FFT convolution."""
    ksize = max(3, int(length) | 1)
    half = ksize // 2
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    # Supersample line segment for smooth anti-aliased weights
    steps = max(32, ksize * 8)
    ts = np.linspace(-length / 2.0, length / 2.0, steps)
    for t in ts:
        x = half + t * ca
        y = half + t * sa
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for dx, wx in ((0, 1.0 - fx), (1, fx)):
            for dy, wy in ((0, 1.0 - fy), (1, fy)):
                xi, yi = x0 + dx, y0 + dy
                if 0 <= xi < ksize and 0 <= yi < ksize:
                    kernel[yi, xi] += wx * wy
    ksum = float(kernel.sum())
    if ksum <= 1e-8:
        return img
    kernel /= ksum

    arr = np.asarray(img, dtype=np.float32)
    h, w, c = arr.shape
    pad = half + 1
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    ph, pw, _ = padded.shape

    k_pad = np.zeros((ph, pw), dtype=np.float32)
    k_pad[:ksize, :ksize] = kernel
    k_pad = np.roll(k_pad, -half, axis=0)
    k_pad = np.roll(k_pad, -half, axis=1)
    k_fft = np.fft.rfft2(k_pad)

    out = np.empty_like(padded)
    for ch in range(c):
        out[:, :, ch] = np.fft.irfft2(np.fft.rfft2(padded[:, :, ch]) * k_fft, s=(ph, pw))
    cropped = out[pad : pad + h, pad : pad + w, :]
    return Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8), mode="RGB")


def _jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _cap_long_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    sc = max_side / float(longest)
    return img.resize(
        (max(1, int(round(w * sc))), max(1, int(round(h * sc)))),
        Image.Resampling.BICUBIC,
    )


def _render_case(
    card_rgba: Image.Image,
    sub_bucket: str,
    ring_aligned: bool,
    rng: random.Random,
) -> tuple[Image.Image, list[str], dict[str, Any], str]:
    """Render one torture case. Returns (img, tags, params, note)."""
    bg_choices = ["wood", "slate", "fabric"]
    params: dict[str, Any] = {}
    tags: list[str] = ["blurry"]

    if sub_bucket == "webcam_320p":
        bg_kind = rng.choice(bg_choices)
        if ring_aligned:
            canvas_sz = (460, 620)
            scale = rng.uniform(1.06, 1.18)
            tilt = rng.uniform(-6.0, 6.0)
            skew = rng.uniform(0.02, 0.06)
            cx = canvas_sz[0] / 2.0 + rng.uniform(-16, 16)
            cy = canvas_sz[1] / 2.0 + rng.uniform(-18, 18)
            tags.append("ring_aligned")
        else:
            canvas_sz = (720, 960)
            scale = rng.uniform(1.05, 1.24)
            tilt = rng.uniform(-12.0, 12.0)
            skew = rng.uniform(0.04, 0.11)
            cx = canvas_sz[0] / 2.0 + rng.uniform(-70, 70)
            cy = canvas_sz[1] / 2.0 + rng.uniform(-75, 75)
            tags.append("tilted")

        work = _add_sleeve(card_rgba, rng) if rng.random() < 0.35 else card_rgba.copy()
        if work is not card_rgba:
            tags.append("sleeved")
        img = _place_card_perspective(
            _make_background(bg_kind, canvas_sz, rng),
            work,
            center=(cx, cy),
            scale=scale,
            tilt_deg=tilt,
            skew_strength=skew,
            rng=rng,
        )
        if rng.random() < 0.55:
            img = _apply_warm_noise(img, rng, dim=False, noise_sigma=(4.0, 9.0))
            tags.append("warm_light")
        else:
            img = _apply_sensor_noise(img, rng, (3.0, 7.5))
        blur_r = rng.uniform(1.8, 3.2)
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))
        img = _cap_long_side(img, 320)
        img = _jpeg_roundtrip(img, quality=60)
        tags.extend(["low_res", "webcam"])
        params = {
            "bg": bg_kind,
            "tilt_deg": round(tilt, 2),
            "blur_radius": round(blur_r, 2),
            "downscale_long_side": 320,
            "jpeg_roundtrip_q": 60,
        }
        note = f"320p webcam ({'ring-aligned' if ring_aligned else 'desk'}), r={blur_r:.2f}, q=60"

    elif sub_bucket == "defocus_r4":
        bg_kind = rng.choice(["clutter", "wood", "slate", "fabric"])
        if ring_aligned:
            canvas_sz = (480, 640)
            scale = rng.uniform(1.10, 1.24)
            tilt = rng.uniform(-6.5, 6.5)
            skew = rng.uniform(0.02, 0.06)
            cx = canvas_sz[0] / 2.0 + rng.uniform(-16, 16)
            cy = canvas_sz[1] / 2.0 + rng.uniform(-18, 18)
            tags.append("ring_aligned")
        else:
            canvas_sz = (720, 960)
            scale = rng.uniform(1.08, 1.26)
            tilt = rng.uniform(-11.0, 11.0)
            skew = rng.uniform(0.04, 0.12)
            cx = canvas_sz[0] / 2.0 + rng.uniform(-55, 55)
            cy = canvas_sz[1] / 2.0 + rng.uniform(-60, 60)
            if bg_kind == "clutter":
                tags.append("cluttered_bg")

        img = _place_card_perspective(
            _make_background(bg_kind, canvas_sz, rng),
            card_rgba.copy(),
            center=(cx, cy),
            scale=scale,
            tilt_deg=tilt,
            skew_strength=skew,
            rng=rng,
        )
        if rng.random() < 0.45:
            img = _apply_warm_noise(img, rng, dim=False, noise_sigma=(2.5, 6.0))
        else:
            img = _apply_sensor_noise(img, rng, (2.0, 5.0))
        blur_r = rng.uniform(3.5, 4.8)
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))
        tags.append("defocus_r4")
        params = {"bg": bg_kind, "tilt_deg": round(tilt, 2), "blur_radius": round(blur_r, 2)}
        note = f"Heavy defocus r={blur_r:.2f} ({'ring-aligned' if ring_aligned else bg_kind})"

    elif sub_bucket == "defocus_r6":
        bg_kind = rng.choice(["clutter", "wood", "slate", "fabric"])
        if ring_aligned:
            canvas_sz = (480, 640)
            scale = rng.uniform(1.12, 1.25)
            tilt = rng.uniform(-5.5, 5.5)
            skew = rng.uniform(0.02, 0.05)
            cx = canvas_sz[0] / 2.0 + rng.uniform(-14, 14)
            cy = canvas_sz[1] / 2.0 + rng.uniform(-16, 16)
            tags.append("ring_aligned")
        else:
            canvas_sz = (720, 960)
            scale = rng.uniform(1.12, 1.28)
            tilt = rng.uniform(-9.0, 9.0)
            skew = rng.uniform(0.03, 0.10)
            cx = canvas_sz[0] / 2.0 + rng.uniform(-45, 45)
            cy = canvas_sz[1] / 2.0 + rng.uniform(-50, 50)
            if bg_kind == "clutter":
                tags.append("cluttered_bg")

        img = _place_card_perspective(
            _make_background(bg_kind, canvas_sz, rng),
            card_rgba.copy(),
            center=(cx, cy),
            scale=scale,
            tilt_deg=tilt,
            skew_strength=skew,
            rng=rng,
        )
        img = _apply_sensor_noise(img, rng, (2.0, 5.5))
        blur_r = rng.uniform(5.2, 6.5)
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))
        tags.append("defocus_r6")
        params = {"bg": bg_kind, "tilt_deg": round(tilt, 2), "blur_radius": round(blur_r, 2)}
        note = f"Extreme defocus r={blur_r:.2f} ({'ring-aligned' if ring_aligned else bg_kind})"

    elif sub_bucket == "motion_blur":
        bg_kind = rng.choice(bg_choices)
        canvas_sz = (720, 960)
        scale = rng.uniform(1.10, 1.28)
        tilt = rng.uniform(-12.0, 12.0)
        skew = rng.uniform(0.05, 0.14)
        cx = canvas_sz[0] / 2.0 + rng.uniform(-48, 48)
        cy = canvas_sz[1] / 2.0 + rng.uniform(-52, 52)
        img = _place_card_perspective(
            _make_background(bg_kind, canvas_sz, rng),
            card_rgba.copy(),
            center=(cx, cy),
            scale=scale,
            tilt_deg=tilt,
            skew_strength=skew,
            rng=rng,
        )
        if rng.random() < 0.50:
            img = _apply_warm_noise(img, rng, dim=False, noise_sigma=(2.5, 6.0))
        else:
            img = _apply_sensor_noise(img, rng, (2.5, 5.5))
        length = rng.randint(9, 17)
        angle = rng.uniform(0.0, 180.0)
        img = _apply_directional_motion_blur(img, length=length, angle_deg=angle)
        tags.extend(["motion_blur", "tilted"])
        params = {"bg": bg_kind, "tilt_deg": round(tilt, 2), "motion_length": length, "motion_angle": round(angle, 1)}
        note = f"Directional motion blur len={length}px angle={angle:.1f} deg"

    elif sub_bucket == "bad_framing_glare":
        bg_kind = rng.choice(bg_choices)
        canvas_sz = (720, 960)
        scale = rng.uniform(1.42, 1.62)
        clip_edge = rng.choice(["left", "right", "top", "bottom"])
        clip_frac = rng.uniform(0.10, 0.18)
        vis_w = CARD_W * scale
        vis_h = CARD_H * scale
        if clip_edge == "left":
            cx = vis_w / 2.0 - clip_frac * vis_w
            cy = canvas_sz[1] / 2.0 + rng.uniform(-30, 30)
        elif clip_edge == "right":
            cx = canvas_sz[0] - vis_w / 2.0 + clip_frac * vis_w
            cy = canvas_sz[1] / 2.0 + rng.uniform(-30, 30)
        elif clip_edge == "top":
            cx = canvas_sz[0] / 2.0 + rng.uniform(-30, 30)
            cy = vis_h / 2.0 - clip_frac * vis_h
        else:
            cx = canvas_sz[0] / 2.0 + rng.uniform(-30, 30)
            cy = canvas_sz[1] - vis_h / 2.0 + clip_frac * vis_h

        work = _add_sleeve(card_rgba, rng)
        tilt = rng.uniform(-8.0, 8.0)
        skew = rng.uniform(0.05, 0.12)
        img = _place_card_perspective(
            _make_background(bg_kind, canvas_sz, rng),
            work,
            center=(cx, cy),
            scale=scale,
            tilt_deg=tilt,
            skew_strength=skew,
            rng=rng,
        )
        img = _add_glare_band(img, rng, holo_rainbow=(rng.random() < 0.4), strength_range=(155.0, 220.0))
        img = _add_thumb_occlusion(img, rng)
        img = _apply_warm_noise(img, rng, dim=True, noise_sigma=(6.0, 11.0))
        blur_r = rng.uniform(1.5, 2.5)
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))
        tags.extend(["clipped", "hand_held", "sleeved", "glare", "dark"])
        params = {
            "bg": bg_kind,
            "clip_edge": clip_edge,
            "clip_fraction": round(clip_frac, 3),
            "tilt_deg": round(tilt, 2),
            "blur_radius": round(blur_r, 2),
        }
        note = f"Clipped {clip_edge} {clip_frac*100:.0f}%, thumb + harsh glare + dim + r={blur_r:.2f}"

    elif sub_bucket == "look_alike_blur":
        bg_kind = rng.choice(bg_choices)
        canvas_sz = (720, 960)
        scale = rng.uniform(1.16, 1.30)
        tilt = rng.uniform(-8.0, 8.0)
        skew = rng.uniform(0.05, 0.11)
        cx = canvas_sz[0] / 2.0 + rng.uniform(-34, 34)
        cy = canvas_sz[1] / 2.0 + rng.uniform(-38, 38)
        sleeved = rng.random() < 0.55
        work = _add_sleeve(card_rgba, rng) if sleeved else card_rgba.copy()
        if sleeved:
            tags.append("sleeved")
        img = _place_card_perspective(
            _make_background(bg_kind, canvas_sz, rng),
            work,
            center=(cx, cy),
            scale=scale,
            tilt_deg=tilt,
            skew_strength=skew,
            rng=rng,
        )
        img = _apply_warm_noise(img, rng, dim=False, noise_sigma=(3.0, 7.0))
        blur_r = rng.uniform(1.0, 2.0)
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))
        tags.extend(["look_alike", "promo_or_reprint", "warm_light"])
        params = {"bg": bg_kind, "tilt_deg": round(tilt, 2), "blur_radius": round(blur_r, 2), "sleeved": sleeved}
        note = f"Look-alike probe under mild webcam blur r={blur_r:.2f} + warm light"
    else:
        raise ValueError(f"Unknown sub_bucket: {sub_bucket}")

    # Contrast jitter on a small fraction for realism
    if rng.random() < 0.25:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.86, 1.06))

    img = _cap_long_side(img, MAX_LONG_SIDE)
    return img, sorted(set(tags)), params, note


def _build_slot_plan() -> list[dict[str, Any]]:
    """Exact 100-case plan across the 6 sub-buckets."""
    plan: list[dict[str, Any]] = []

    # 25 webcam_320p (10 ring_aligned: true, 15 desk)
    for i in range(25):
        plan.append({
            "id": f"gnt_wc_{i+1:02d}",
            "sub_bucket": "webcam_320p",
            "ring_aligned": i < 10,
            "split": "held_out_test",
            "card_id": None,
        })

    # 20 defocus_r4 (6 ring_aligned: true, 14 cluttered/desk)
    for i in range(20):
        plan.append({
            "id": f"gnt_dr4_{i+1:02d}",
            "sub_bucket": "defocus_r4",
            "ring_aligned": i < 6,
            "split": "held_out_test",
            "card_id": None,
        })

    # 15 defocus_r6 (5 ring_aligned: true, 10 cluttered/desk)
    for i in range(15):
        plan.append({
            "id": f"gnt_dr6_{i+1:02d}",
            "sub_bucket": "defocus_r6",
            "ring_aligned": i < 5,
            "split": "held_out_test",
            "card_id": None,
        })

    # 15 motion_blur
    for i in range(15):
        plan.append({
            "id": f"gnt_mb_{i+1:02d}",
            "sub_bucket": "motion_blur",
            "ring_aligned": False,
            "split": "held_out_test",
            "card_id": None,
        })

    # 10 bad_framing_glare
    for i in range(10):
        plan.append({
            "id": f"gnt_bfg_{i+1:02d}",
            "sub_bucket": "bad_framing_glare",
            "ring_aligned": False,
            "split": "held_out_test",
            "card_id": None,
        })

    # 15 look_alike_blur (fixed list)
    for i, cid in enumerate(LOOK_ALIKE_PROBE_IDS):
        plan.append({
            "id": f"gnt_la_{i+1:02d}",
            "sub_bucket": "look_alike_blur",
            "ring_aligned": False,
            "split": "look_alike_probe",
            "card_id": cid,
        })

    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the V2 brutal webcam/blur gauntlet (100 cases).")
    parser.add_argument("--rebuild-held-out-only", action="store_true", help="Only refresh benchmarks/held_out_ids.json")
    args = parser.parse_args()

    if args.rebuild_held_out_only:
        rebuild_held_out_ids()
        return 0

    rng = random.Random(RNG_SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale files inside gauntlet/ so counts stay exact
    for old in OUT_DIR.glob("*.jpg"):
        old.unlink()

    physical_cards, by_id = _load_physical_cards()
    print(f"Loaded {len(physical_cards)} physical English cards from cards-meta.json.gz (Pocket excluded)")

    # Exclude V1 benchmark card IDs + V2 wild manifest IDs + explicit look-alike probes from random pool
    exclude_for_random = (
        _load_manifest_card_ids(GROUND_TRUTH_V1_PATH)
        | _load_manifest_card_ids(WILD_V2_MANIFEST_PATH)
        | set(LOOK_ALIKE_PROBE_IDS)
    )
    pool = _stratified_held_out_pool(physical_cards, exclude_for_random, rng)
    print(f"Held-out stratified random pool (mod 5 == 0, non-overlapping with V1): {len(pool)} cards")

    session = requests.Session()
    session.headers["User-Agent"] = "PokeVaultV2Gauntlet/1.0"

    plan = _build_slot_plan()
    pool_cursor = 0
    manifest: list[dict[str, Any]] = []

    for slot in plan:
        sub = slot["sub_bucket"]
        if slot["card_id"] is not None:
            cid = slot["card_id"]
            if cid not in by_id:
                raise RuntimeError(f"Mandatory look-alike probe card missing from cards-meta: {cid}")
            meta = by_id[cid]
            card_rgba = _fetch_card_image(meta, session, prefer_high=True)
            if card_rgba is None:
                raise RuntimeError(f"Failed to fetch mandatory look-alike probe card: {cid}")
        else:
            meta = None
            card_rgba = None
            while pool_cursor < len(pool):
                cand = pool[pool_cursor]
                pool_cursor += 1
                assert is_held_out_test_card(cand["id"]), f"Leakage violation: {cand['id']}"
                got = _fetch_card_image(cand, session, prefer_high=True)
                if got is not None:
                    meta = cand
                    card_rgba = got
                    break
            if meta is None or card_rgba is None:
                raise RuntimeError(f"Exhausted held-out pool while filling {slot['id']}")

        img, tags, params, note = _render_case(card_rgba, sub, slot["ring_aligned"], rng)
        out_path = OUT_DIR / f"{slot['id']}.jpg"
        img.save(out_path, format="JPEG", quality=JPEG_QUALITY, optimize=True)

        sharp = compute_sharpness(img)
        serial = f"{meta['localId']}/{meta['setOfficial']}" if meta["setOfficial"] else meta["localId"]
        manifest.append({
            "id": slot["id"],
            "path": f"benchmarks/stress_images/gauntlet/{out_path.name}",
            "bucket": "webcam_blur_gauntlet",
            "sub_bucket": sub,
            "split": slot["split"],
            "ring_aligned": bool(slot["ring_aligned"]),
            "source": "synthetic:tcgdex_v2_gauntlet",
            "source_url": f"https://api.tcgdex.net/v2/en/cards/{meta['id']}",
            "card_ids": [meta["id"]],
            "expected_names": [meta["name"]],
            "expected_serials": [serial],
            "tags": tags,
            "width": img.size[0],
            "height": img.size[1],
            **sharp,
            "distortion_params": params,
            "sha256": _sha256_file(out_path),
            "verified_by_visual_inspection": False,
            "notes": note,
        })

    # Verify zero leakage rule on the 85 non-look-alike slots
    non_probe = [m for m in manifest if m["split"] == "held_out_test"]
    bad_split = [m["card_ids"][0] for m in non_probe if not is_held_out_test_card(m["card_ids"][0])]
    if bad_split:
        raise RuntimeError(f"SPLIT LEAKAGE ERROR: non-held-out cards in held_out_test: {bad_split}")

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    gauntlet_bytes = sum(p.stat().st_size for p in OUT_DIR.glob("*.jpg"))
    gauntlet_mb = gauntlet_bytes / (1024 * 1024)
    cache_mb = sum(p.stat().st_size for p in CACHE_DIR.glob("*") if p.is_file()) / (1024 * 1024)
    sub_counts = Counter(m["sub_bucket"] for m in manifest)
    ring_counts = Counter((m["sub_bucket"], m["ring_aligned"]) for m in manifest if m["ring_aligned"])

    print(f"\nGenerated {len(manifest)} gauntlet cases -> {OUT_DIR}")
    print(f"Sub-bucket counts: {dict(sub_counts)}")
    print(f"ring_aligned=True counts: {dict((k[0], v) for k, v in ring_counts.items())}")
    print(f"Gauntlet disk usage: {gauntlet_mb:.2f} MB (budget <= {DISK_BUDGET_MB:.0f} MB)")
    print(f"Ref cache disk usage ({CACHE_DIR}): {cache_mb:.2f} MB")

    if gauntlet_mb > DISK_BUDGET_MB:
        print(f"WARNING: Gauntlet exceeded {DISK_BUDGET_MB:.0f} MB budget!", flush=True)
        return 2

    print("\nBuilding benchmarks/held_out_ids.json...")
    rebuild_held_out_ids()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
