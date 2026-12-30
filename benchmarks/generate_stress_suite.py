#!/usr/bin/env python3
"""Generate the reproducible synthetic adversarial & look-alike stress suite.

Strictly labeled `bucket: "synthetic_stress"` and NEVER mixed into `real_wild`
metrics. Uses clean TCGdex v2 English scans with realistic phone distortions,
reprint/serial look-alike traps (including Zekrom-EX bw4-51 / bw11-52 / bwp-BW38),
and multi-card desk layouts (2-4 cards per photo).

Usage:
    python benchmarks/generate_stress_suite.py
"""

from __future__ import annotations

import json
import math
import random
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "benchmarks" / "stress_images"
MANIFEST_PATH = REPO_ROOT / "benchmarks" / "stress_manifest.json"
CACHE_DIR = REPO_ROOT / "ml" / ".cache" / "stress_refs"

CARD_W, CARD_H = 350, 489  # ~2.5:3.5 aspect ratio before desk placement
RNG_SEED = 20261230


def _solve_perspective_coeffs(dst_pts: list[tuple[float, float]], src_pts: list[tuple[float, float]]) -> tuple[float, ...]:
    """Compute Pillow Image.PERSPECTIVE coefficients mapping dst -> src."""
    matrix = []
    rhs = []
    for (xd, yd), (xs, ys) in zip(dst_pts, src_pts):
        matrix.append([xd, yd, 1, 0, 0, 0, -xs * xd, -xs * yd])
        matrix.append([0, 0, 0, xd, yd, 1, -ys * xd, -ys * yd])
        rhs.extend([xs, ys])
    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    coeffs = np.linalg.solve(a, b)
    return tuple(float(x) for x in coeffs)


def _fetch_card(card_id: str, session: requests.Session) -> tuple[Image.Image, dict[str, Any]] | None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_file = CACHE_DIR / f"{card_id}.json"
    img_file = CACHE_DIR / f"{card_id}.webp"

    meta: dict[str, Any]
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    else:
        r = session.get(f"https://api.tcgdex.net/v2/en/cards/{card_id}", timeout=15)
        if r.status_code != 200:
            print(f"  SKIP {card_id}: TCGdex API HTTP {r.status_code}")
            return None
        d = r.json()
        img_base = d.get("image")
        if not img_base:
            print(f"  SKIP {card_id}: TCGdex has no image URL")
            return None
        meta = {
            "id": d["id"],
            "name": d["name"],
            "localId": str(d["localId"]),
            "setId": d["set"]["id"],
            "setName": d["set"]["name"],
            "setOfficial": d.get("set", {}).get("cardCount", {}).get("official"),
            "imageBase": img_base,
        }
        meta_file.write_text(json.dumps(meta), encoding="utf-8")

    if img_file.exists():
        im = Image.open(img_file).convert("RGBA")
    else:
        url = f"{meta['imageBase']}/high.webp"
        r = session.get(url, timeout=20)
        if r.status_code != 200:
            url = f"{meta['imageBase']}/low.webp"
            r = session.get(url, timeout=20)
        if r.status_code != 200:
            print(f"  SKIP {card_id}: image HTTP {r.status_code}")
            return None
        img_file.write_bytes(r.content)
        im = Image.open(BytesIO(r.content)).convert("RGBA")

    im = im.resize((CARD_W, CARD_H), Image.Resampling.LANCZOS)
    return im, meta


def _make_background(kind: str, size: tuple[int, int], rng: random.Random) -> Image.Image:
    w, h = size
    np_rng = np.random.default_rng(rng.randint(0, 10**9))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if kind == "wood":
        base = np.array([122, 86, 56], dtype=np.float32)
        grain = (
            np.sin(yy * 0.14 + np.sin(xx * 0.012) * 3.5) * 14.0
            + np.sin(yy * 0.42 + xx * 0.004) * 5.0
            + np_rng.normal(0, 4.0, (h, w))
        )
        plank = ((yy // 180) % 2) * 10.0 - 5.0
        rgb = base[None, None, :] + (grain + plank)[:, :, None] * np.array([1.0, 0.78, 0.55])
    elif kind == "fabric":
        base = np.array([58, 66, 78], dtype=np.float32)
        weave = (np.sin(xx * 0.9) * np.cos(yy * 0.9)) * 6.5 + np_rng.normal(0, 6.0, (h, w))
        vignette = 1.0 - 0.18 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        rgb = (base[None, None, :] + weave[:, :, None]) * vignette[:, :, None]
    else:  # slate
        base = np.array([44, 48, 54], dtype=np.float32)
        mottle = (
            np.sin(xx * 0.021) * np.cos(yy * 0.017) * 9.0
            + np.sin((xx + yy) * 0.043) * 4.0
            + np_rng.normal(0, 5.5, (h, w))
        )
        rgb = base[None, None, :] + mottle[:, :, None]

    # Subtle room lighting gradient
    lx = rng.uniform(-0.15, 0.15)
    ly = rng.uniform(-0.15, 0.15)
    grad = 1.0 + lx * ((xx - w / 2) / w) + ly * ((yy - h / 2) / h)
    rgb = np.clip(rgb * grad[:, :, None], 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _add_sleeve(card_rgba: Image.Image, rng: random.Random) -> Image.Image:
    pad_x, pad_y = 14, 18
    w, h = card_rgba.size
    canvas = Image.new("RGBA", (w + 2 * pad_x, h + 2 * pad_y), (228, 236, 245, 58))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([1, 1, canvas.width - 2, canvas.height - 2], outline=(245, 250, 255, 130), width=2)
    canvas.alpha_composite(card_rgba, (pad_x, pad_y))

    # Diagonal plastic reflection streak
    streak = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(streak)
    x_start = rng.randint(-60, canvas.width // 2)
    sd.polygon(
        [
            (x_start, 0),
            (x_start + rng.randint(45, 95), 0),
            (x_start + rng.randint(220, 320), canvas.height),
            (x_start + rng.randint(150, 240), canvas.height),
        ],
        fill=(255, 255, 255, rng.randint(52, 88)),
    )
    streak = streak.filter(ImageFilter.GaussianBlur(radius=9))
    canvas.alpha_composite(streak)
    return canvas


def _add_glare_band(img: Image.Image, rng: random.Random, holo_rainbow: bool = False) -> Image.Image:
    w, h = img.size
    overlay = np.zeros((h, w, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = math.radians(rng.uniform(22, 58) * rng.choice([-1, 1]))
    cx = w * rng.uniform(0.35, 0.65)
    cy = h * rng.uniform(0.28, 0.68)
    dist = (xx - cx) * math.cos(angle) + (yy - cy) * math.sin(angle)
    sigma = rng.uniform(24, 52)
    band = np.exp(-0.5 * (dist / sigma) ** 2)
    strength = rng.uniform(135, 195)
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
    out = np.clip(arr + overlay, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _add_thumb_occlusion(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    out = img.copy().convert("RGBA")
    draw = ImageDraw.Draw(out)
    corner = rng.choice(["bl", "br", "ml", "mr"])
    skin = (rng.randint(185, 222), rng.randint(140, 175), rng.randint(115, 148), 255)
    shadow = (40, 25, 20, 90)
    if corner == "bl":
        box = (int(w * 0.04), int(h * 0.68), int(w * 0.34), int(h * 0.99))
        sbox = (box[0] + 10, box[1] - 6, box[2] + 14, box[3] + 6)
    elif corner == "br":
        box = (int(w * 0.66), int(h * 0.68), int(w * 0.96), int(h * 0.99))
        sbox = (box[0] - 14, box[1] - 6, box[2] - 10, box[3] + 6)
    elif corner == "ml":
        box = (int(w * 0.01), int(h * 0.39), int(w * 0.28), int(h * 0.61))
        sbox = (box[0] + 8, box[1] + 4, box[2] + 12, box[3] + 8)
    else:
        box = (int(w * 0.72), int(h * 0.39), int(w * 0.99), int(h * 0.61))
        sbox = (box[0] - 12, box[1] + 4, box[2] - 8, box[3] + 8)
    ov = Image.new("RGBA", out.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.ellipse(sbox, fill=shadow)
    ov = ov.filter(ImageFilter.GaussianBlur(radius=8))
    out.alpha_composite(ov)
    draw.ellipse(box, fill=skin, outline=(150, 108, 86, 255), width=2)
    return out.convert("RGB")


def _apply_motion_blur(img: Image.Image, radius: int = 7) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    out = np.zeros_like(arr)
    for k in range(radius):
        shifted = np.roll(arr, shift=k - radius // 2, axis=1)
        out += shifted / radius
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def _apply_dim_warm_noise(img: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    np_rng = np.random.default_rng(rng.randint(0, 10**9))
    gain = np.array([rng.uniform(0.62, 0.78), rng.uniform(0.55, 0.70), rng.uniform(0.42, 0.56)], dtype=np.float32)
    noise = np_rng.normal(0, rng.uniform(7.0, 12.0), arr.shape)
    out = np.clip(arr * gain[None, None, :] + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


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
    # Slight perspective trapezoid (simulate 20-40 deg viewing angle)
    top_narrow = skew_strength * hw * rng.choice([0.65, 1.0])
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
    # Drop shadow
    alpha = warped.split()[3]
    shadow_layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    shadow_mask = alpha.filter(ImageFilter.GaussianBlur(radius=9))
    shadow_layer.paste((0, 0, 0, 125), (8, 12), shadow_mask)

    canvas = bg.convert("RGBA")
    canvas.alpha_composite(shadow_layer)
    canvas.alpha_composite(warped)
    return canvas.convert("RGB")


def _build_specs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (single_specs, multi_specs) totaling 60 hard cases."""
    single_specs: list[dict[str, Any]] = [
        # --- LOOK-ALIKE SERIAL TRAPS (22 cases, includes Zekrom-EX trio!) ---
        {"id": "syn_la_01", "card_id": "bw4-51", "sub": "look_alike", "bg": "wood", "ops": ["skew_mild"], "tags": ["tilted", "promo_or_reprint"], "note": "Zekrom-EX 51/99 Next Destinies look-alike trap"},
        {"id": "syn_la_02", "card_id": "bw4-51", "sub": "look_alike", "bg": "slate", "ops": ["sleeve", "glare"], "tags": ["sleeved", "glare", "holo_foil"], "note": "Zekrom-EX 51/99 sleeved with glare"},
        {"id": "syn_la_03", "card_id": "bw11-52", "sub": "look_alike", "bg": "slate", "ops": ["skew_mild"], "tags": ["tilted", "promo_or_reprint"], "note": "Zekrom-EX 52/113 Legendary Treasures look-alike trap"},
        {"id": "syn_la_04", "card_id": "bw11-52", "sub": "look_alike", "bg": "fabric", "ops": ["sleeve", "dim"], "tags": ["sleeved", "dark", "holo_foil"], "note": "Zekrom-EX 52/113 dim sleeved"},
        {"id": "syn_la_05", "card_id": "bwp-BW38", "sub": "look_alike", "bg": "fabric", "ops": ["skew_mild"], "tags": ["tilted", "promo_or_reprint"], "note": "Zekrom-EX BW38 Black Star Promo look-alike trap"},
        {"id": "syn_la_06", "card_id": "bwp-BW38", "sub": "look_alike", "bg": "wood", "ops": ["glare_holo", "thumb"], "tags": ["glare", "hand_held", "promo_or_reprint"], "note": "Zekrom-EX BW38 with holo glare and thumb"},
        {"id": "syn_la_07", "card_id": "bw1-47", "sub": "look_alike", "bg": "wood", "ops": ["sleeve", "tilt"], "tags": ["sleeved", "tilted"], "note": "Zekrom 47/114 BW1 regular"},
        {"id": "syn_la_08", "card_id": "bw1-114", "sub": "look_alike", "bg": "slate", "ops": ["glare_holo"], "tags": ["glare", "holo_foil"], "note": "Zekrom 114/114 BW1 full art"},
        {"id": "syn_la_09", "card_id": "bw11-115", "sub": "look_alike", "bg": "fabric", "ops": ["sleeve", "skew_mild"], "tags": ["sleeved", "tilted", "holo_foil"], "note": "Zekrom 115/113 gold secret rare vs bw1-114"},
        {"id": "syn_la_10", "card_id": "bw1-26", "sub": "look_alike", "bg": "wood", "ops": ["tilt"], "tags": ["tilted"], "note": "Reshiram 26/114 BW1"},
        {"id": "syn_la_11", "card_id": "bw1-113", "sub": "look_alike", "bg": "slate", "ops": ["glare"], "tags": ["glare", "holo_foil"], "note": "Reshiram 113/114 BW1 full art"},
        {"id": "syn_la_12", "card_id": "bw11-114", "sub": "look_alike", "bg": "wood", "ops": ["sleeve", "dim"], "tags": ["sleeved", "dark", "holo_foil"], "note": "Reshiram 114/113 secret rare vs bw1-113"},
        {"id": "syn_la_13", "card_id": "base1-4", "sub": "look_alike", "bg": "wood", "ops": ["sleeve", "tilt"], "tags": ["sleeved", "tilted", "holo_foil", "promo_or_reprint"], "note": "Charizard 4/102 Base Set reprint trap"},
        {"id": "syn_la_14", "card_id": "base4-4", "sub": "look_alike", "bg": "slate", "ops": ["sleeve", "glare"], "tags": ["sleeved", "glare", "holo_foil", "promo_or_reprint"], "note": "Charizard 4/130 Base Set 2 identical-art trap"},
        {"id": "syn_la_15", "card_id": "xy12-11", "sub": "look_alike", "bg": "fabric", "ops": ["skew_mild", "glare"], "tags": ["tilted", "glare", "holo_foil", "promo_or_reprint"], "note": "Charizard 11/108 Evolutions identical-art trap"},
        {"id": "syn_la_16", "card_id": "base1-58", "sub": "look_alike", "bg": "wood", "ops": ["tilt"], "tags": ["tilted", "promo_or_reprint"], "note": "Pikachu 58/102 Base Set"},
        {"id": "syn_la_17", "card_id": "xy12-35", "sub": "look_alike", "bg": "slate", "ops": ["sleeve", "dim"], "tags": ["sleeved", "dark", "promo_or_reprint"], "note": "Pikachu 35/108 Evolutions identical-art trap"},
        {"id": "syn_la_18", "card_id": "cel25-5", "sub": "look_alike", "bg": "fabric", "ops": ["glare_holo"], "tags": ["glare", "holo_foil", "promo_or_reprint"], "note": "Pikachu 5/25 Celebrations reprint trap"},
        {"id": "syn_la_19", "card_id": "base1-10", "sub": "look_alike", "bg": "wood", "ops": ["sleeve"], "tags": ["sleeved", "promo_or_reprint"], "note": "Mewtwo 10/102 Base Set"},
        {"id": "syn_la_20", "card_id": "xy12-51", "sub": "look_alike", "bg": "slate", "ops": ["sleeve", "skew_mild"], "tags": ["sleeved", "tilted", "promo_or_reprint"], "note": "Mewtwo 51/108 Evolutions identical-art trap"},
        {"id": "syn_la_21", "card_id": "swshp-SWSH020", "sub": "look_alike", "bg": "fabric", "ops": ["glare", "tilt"], "tags": ["glare", "tilted", "promo_or_reprint"], "note": "Pikachu SWSH020 promo"},
        {"id": "syn_la_22", "card_id": "swsh12.5-160", "sub": "look_alike", "bg": "slate", "ops": ["sleeve", "glare_holo"], "tags": ["sleeved", "glare", "holo_foil", "promo_or_reprint"], "note": "Crown Zenith Pikachu 160/159 secret rare look-alike trap"},

        # --- REALISTIC PHONE DISTORTIONS (28 cases across eras) ---
        # Diagonal specular holo glare bands (4)
        {"id": "syn_ph_01", "card_id": "ex6-105", "sub": "single", "bg": "slate", "ops": ["glare_holo"], "tags": ["glare", "holo_foil"], "note": "EX FireRed & LeafGreen Charizard ex strong rainbow glare"},
        {"id": "syn_ph_02", "card_id": "sv04.5-234", "sub": "single", "bg": "wood", "ops": ["glare_holo", "tilt"], "tags": ["glare", "holo_foil", "tilted"], "note": "Paldean Fates Charizard ex specular band"},
        {"id": "syn_ph_03", "card_id": "sm12-215", "sub": "single", "bg": "fabric", "ops": ["glare"], "tags": ["glare", "holo_foil"], "note": "Cosmic Eclipse Tag Team harsh diagonal glare"},
        {"id": "syn_ph_04", "card_id": "neo1-9", "sub": "single", "bg": "wood", "ops": ["glare_holo"], "tags": ["glare", "holo_foil"], "note": "Neo Genesis Lugia holo glare"},
        # Penny-sleeve reflections (4)
        {"id": "syn_ph_05", "card_id": "swsh7-215", "sub": "single", "bg": "slate", "ops": ["sleeve", "glare"], "tags": ["sleeved", "glare", "holo_foil"], "note": "Umbreon VMAX penny sleeve streak"},
        {"id": "syn_ph_06", "card_id": "sv03.5-199", "sub": "single", "bg": "wood", "ops": ["sleeve"], "tags": ["sleeved"], "note": "SV 151 Charizard ex in penny sleeve"},
        {"id": "syn_ph_07", "card_id": "hgss4-94", "sub": "single", "bg": "fabric", "ops": ["sleeve", "tilt"], "tags": ["sleeved", "tilted", "holo_foil"], "note": "HS Triumphant Gengar Prime sleeved"},
        {"id": "syn_ph_08", "card_id": "xy7-98", "sub": "single", "bg": "slate", "ops": ["sleeve", "glare_holo"], "tags": ["sleeved", "glare", "holo_foil"], "note": "Ancient Origins M Rayquaza EX sleeved"},
        # 20-40 deg perspective skew (4)
        {"id": "syn_ph_09", "card_id": "base2-1", "sub": "single", "bg": "wood", "ops": ["skew_hard"], "tags": ["tilted"], "note": "Jungle Clefable steep ~35 deg skew"},
        {"id": "syn_ph_10", "card_id": "ecard1-40", "sub": "single", "bg": "fabric", "ops": ["skew_hard"], "tags": ["tilted"], "note": "Expedition Charizard steep skew"},
        {"id": "syn_ph_11", "card_id": "sm9-174", "sub": "single", "bg": "slate", "ops": ["skew_hard", "sleeve"], "tags": ["tilted", "sleeved"], "note": "Team Up Erika's Hospitality steep skew"},
        {"id": "syn_ph_12", "card_id": "sv02-203", "sub": "single", "bg": "wood", "ops": ["skew_hard"], "tags": ["tilted"], "note": "Paldea Evolved Magikarp steep skew"},
        # Motion / Gaussian blur (4)
        {"id": "syn_ph_13", "card_id": "base3-4", "sub": "single", "bg": "wood", "ops": ["motion_blur"], "tags": ["blurry"], "note": "Fossil Dragonite horizontal motion blur"},
        {"id": "syn_ph_14", "card_id": "swsh9-154", "sub": "single", "bg": "slate", "ops": ["gauss_blur"], "tags": ["blurry"], "note": "Brilliant Stars Charizard V soft focus"},
        {"id": "syn_ph_15", "card_id": "sma-SV69", "sub": "single", "bg": "fabric", "ops": ["motion_blur", "sleeve"], "tags": ["blurry", "sleeved"], "note": "Hidden Fates Umbreon-GX motion blur + sleeve"},
        {"id": "syn_ph_16", "card_id": "pl3-147", "sub": "single", "bg": "wood", "ops": ["gauss_blur"], "tags": ["blurry"], "note": "Supreme Victors Staraptor FB LV.X out of focus"},
        # Dim warm indoor lighting + sensor noise (4)
        {"id": "syn_ph_17", "card_id": "ex1-100", "sub": "single", "bg": "wood", "ops": ["dim"], "tags": ["dark"], "note": "EX Ruby & Sapphire Magmar ex dim warm tungsten"},
        {"id": "syn_ph_18", "card_id": "dp1-121", "sub": "single", "bg": "fabric", "ops": ["dim", "sleeve"], "tags": ["dark", "sleeved"], "note": "Diamond & Pearl Infernape LV.X dim indoor noise"},
        {"id": "syn_ph_19", "card_id": "sv08.5-059", "sub": "single", "bg": "slate", "ops": ["dim", "tilt"], "tags": ["dark", "tilted"], "note": "Prismatic Evolutions Umbreon dim + tilted"},
        {"id": "syn_ph_20", "card_id": "xy10-124", "sub": "single", "bg": "wood", "ops": ["dim", "glare"], "tags": ["dark", "glare"], "note": "Fates Collide Team Rocket's Handiwork dim + glare"},
        # Thumb/finger occlusion (4)
        {"id": "syn_ph_21", "card_id": "sv01-198", "sub": "single", "bg": "fabric", "ops": ["thumb"], "tags": ["hand_held"], "note": "SV Base Youngster thumb occlusion"},
        {"id": "syn_ph_22", "card_id": "sma-SV70", "sub": "single", "bg": "wood", "ops": ["thumb", "sleeve"], "tags": ["hand_held", "sleeved"], "note": "Hidden Fates Darkrai-GX thumb + sleeve"},
        {"id": "syn_ph_23", "card_id": "sv03.5-205", "sub": "single", "bg": "slate", "ops": ["thumb", "glare"], "tags": ["hand_held", "glare", "holo_foil"], "note": "151 Mew ex Gold thumb + glare"},
        {"id": "syn_ph_24", "card_id": "svp-027", "sub": "single", "bg": "wood", "ops": ["thumb", "tilt"], "tags": ["hand_held", "tilted", "promo_or_reprint"], "note": "Pikachu SVP 027 promo thumb occlusion"},
        # Rotation (90 deg, 180 deg, heavy combo) (4)
        {"id": "syn_ph_25", "card_id": "bwp-BW01", "sub": "single", "bg": "slate", "ops": ["rot90"], "tags": ["tilted", "promo_or_reprint"], "note": "Snivy BW01 rotated 90 deg"},
        {"id": "syn_ph_26", "card_id": "bw11-113", "sub": "single", "bg": "wood", "ops": ["rot180"], "tags": ["tilted"], "note": "Double Colorless Energy rotated 180 deg upside-down"},
        {"id": "syn_ph_27", "card_id": "base1-2", "sub": "single", "bg": "fabric", "ops": ["rot90", "sleeve", "glare"], "tags": ["tilted", "sleeved", "glare", "holo_foil"], "note": "Base Blastoise 90 deg + sleeve + glare"},
        {"id": "syn_ph_28", "card_id": "base1-15", "sub": "single", "bg": "slate", "ops": ["rot180", "dim"], "tags": ["tilted", "dark"], "note": "Base Venusaur 180 deg + dim warm"},
    ]

    multi_specs: list[dict[str, Any]] = [
        {"id": "syn_mc_01", "card_ids": ["bw4-51", "bw11-52"], "bg": "wood", "ops": [], "tags": ["multi_card", "tilted"], "note": "2 Zekrom-EX look-alikes side-by-side"},
        {"id": "syn_mc_02", "card_ids": ["base1-4", "base4-4", "xy12-11"], "bg": "slate", "ops": ["sleeve"], "tags": ["multi_card", "sleeved", "promo_or_reprint"], "note": "3 Charizard identical-art reprints side-by-side"},
        {"id": "syn_mc_03", "card_ids": ["base1-58", "xy12-35", "cel25-5"], "bg": "fabric", "ops": [], "tags": ["multi_card", "tilted", "promo_or_reprint"], "note": "3 Pikachu reprints on fabric"},
        {"id": "syn_mc_04", "card_ids": ["base1-2", "base1-15"], "bg": "wood", "ops": ["glare"], "tags": ["multi_card", "glare", "holo_foil"], "note": "2 Base starters with glare"},
        {"id": "syn_mc_05", "card_ids": ["sv03.5-199", "sv03.5-205", "sv04.5-234", "sv02-203"], "bg": "slate", "ops": ["sleeve"], "tags": ["multi_card", "sleeved"], "note": "4 SV chase cards in 2x2 grid"},
        {"id": "syn_mc_06", "card_ids": ["bw1-47", "bw1-114", "bw1-26", "bw1-113"], "bg": "fabric", "ops": ["dim"], "tags": ["multi_card", "dark"], "note": "4 BW1 Zekrom/Reshiram cards dim warm"},
        {"id": "syn_mc_07", "card_ids": ["sm9-174", "sm12-215", "sma-SV69"], "bg": "wood", "ops": ["glare"], "tags": ["multi_card", "glare", "holo_foil"], "note": "3 Sun & Moon cards with glare"},
        {"id": "syn_mc_08", "card_ids": ["base2-1", "base3-4", "neo1-9", "ecard1-40"], "bg": "slate", "ops": [], "tags": ["multi_card", "tilted"], "note": "4 vintage WOTC/e-Card layout"},
        {"id": "syn_mc_09", "card_ids": ["swsh7-215", "swsh9-154"], "bg": "fabric", "ops": ["sleeve", "glare"], "tags": ["multi_card", "sleeved", "glare"], "note": "2 SWSH alt arts sleeved with glare"},
        {"id": "syn_mc_10", "card_ids": ["ex1-100", "hgss4-94", "dp1-121"], "bg": "wood", "ops": ["dim"], "tags": ["multi_card", "dark", "tilted"], "note": "3 EX/DP/HGSS cards dim angled"},
    ]
    return single_specs, multi_specs


def main() -> int:
    rng = random.Random(RNG_SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "PokemonCardScannerBenchmark/1.0"

    single_specs, multi_specs = _build_specs()
    all_ids = {s["card_id"] for s in single_specs}
    for m in multi_specs:
        all_ids.update(m["card_ids"])

    print(f"Fetching/caching {len(all_ids)} clean TCGdex reference scans...")
    cache: dict[str, tuple[Image.Image, dict[str, Any]]] = {}
    for cid in sorted(all_ids):
        got = _fetch_card(cid, session)
        if got is not None:
            cache[cid] = got
    print(f"Available reference cards: {len(cache)}/{len(all_ids)}")

    # Fallback swaps if any single card lacks an image in TCGdex
    manifest: list[dict[str, Any]] = []

    for spec in single_specs:
        cid = spec["card_id"]
        if cid not in cache:
            print(f"  WARN skipping {spec['id']} ({cid} missing)")
            continue
        card_rgba, meta = cache[cid]
        ops = set(spec["ops"])

        work = _add_sleeve(card_rgba, rng) if "sleeve" in ops else card_rgba.copy()
        tilt = rng.uniform(-14, 14) if "tilt" in ops else rng.uniform(-5, 5)
        skew = 0.08
        if "skew_mild" in ops:
            skew = rng.uniform(0.10, 0.16)
            tilt = rng.uniform(-10, 10)
        elif "skew_hard" in ops:
            skew = rng.uniform(0.20, 0.28)
            tilt = rng.uniform(-18, 18)

        bg = _make_background(spec["bg"], (760, 960), rng)
        img = _place_card_perspective(bg, work, center=(380 + rng.uniform(-25, 25), 480 + rng.uniform(-25, 25)), scale=1.22, tilt_deg=tilt, skew_strength=skew, rng=rng)

        if "glare_holo" in ops:
            img = _add_glare_band(img, rng, holo_rainbow=True)
        elif "glare" in ops:
            img = _add_glare_band(img, rng, holo_rainbow=False)
        if "thumb" in ops:
            img = _add_thumb_occlusion(img, rng)
        if "dim" in ops:
            img = _apply_dim_warm_noise(img, rng)
        if "motion_blur" in ops:
            img = _apply_motion_blur(img, radius=8)
        elif "gauss_blur" in ops:
            img = img.filter(ImageFilter.GaussianBlur(radius=2.2))
        if "rot90" in ops:
            img = img.rotate(90, expand=True)
        elif "rot180" in ops:
            img = img.rotate(180, expand=False)

        # Ensure longest side <= 1024
        if max(img.size) > 1024:
            sc = 1024 / max(img.size)
            img = img.resize((int(round(img.width * sc)), int(round(img.height * sc))), Image.Resampling.LANCZOS)

        out_path = OUT_DIR / f"{spec['id']}.jpg"
        img.save(out_path, format="JPEG", quality=85, optimize=True)
        serial = f"{meta['localId']}/{meta['setOfficial']}" if meta["setOfficial"] else meta["localId"]
        manifest.append({
            "id": spec["id"],
            "path": f"benchmarks/stress_images/{out_path.name}",
            "bucket": "synthetic_stress",
            "sub_bucket": spec["sub"],
            "source": "synthetic:tcgdex_v2_distorted",
            "source_url": f"https://api.tcgdex.net/v2/en/cards/{cid}",
            "card_ids": [cid],
            "expected_names": [meta["name"]],
            "expected_serials": [serial],
            "tags": spec["tags"],
            "verified_by_visual_inspection": False,
            "notes": spec["note"],
        })

    for spec in multi_specs:
        cids = [c for c in spec["card_ids"] if c in cache]
        if len(cids) < 2:
            print(f"  WARN skipping {spec['id']} (<2 cards available)")
            continue
        ops = set(spec["ops"])
        n = len(cids)
        if n == 2:
            canvas_sz = (1024, 720)
            centers = [(285, 360), (735, 360)]
            scale = 0.98
        elif n == 3:
            canvas_sz = (1024, 620)
            centers = [(195, 310), (512, 310), (829, 310)]
            scale = 0.72
        else:  # 4 cards 2x2
            canvas_sz = (960, 1024)
            centers = [(270, 275), (690, 275), (270, 745), (690, 745)]
            scale = 0.78

        img = _make_background(spec["bg"], canvas_sz, rng)
        for cid, ctr in zip(cids, centers):
            card_rgba, _ = cache[cid]
            work = _add_sleeve(card_rgba, rng) if "sleeve" in ops else card_rgba.copy()
            tilt = rng.uniform(-9, 9)
            skew = rng.uniform(0.03, 0.08)
            jx = ctr[0] + rng.uniform(-16, 16)
            jy = ctr[1] + rng.uniform(-16, 16)
            img = _place_card_perspective(img, work, center=(jx, jy), scale=scale, tilt_deg=tilt, skew_strength=skew, rng=rng)

        if "glare" in ops:
            img = _add_glare_band(img, rng, holo_rainbow=False)
        if "dim" in ops:
            img = _apply_dim_warm_noise(img, rng)

        out_path = OUT_DIR / f"{spec['id']}.jpg"
        img.save(out_path, format="JPEG", quality=85, optimize=True)
        manifest.append({
            "id": spec["id"],
            "path": f"benchmarks/stress_images/{out_path.name}",
            "bucket": "synthetic_stress",
            "sub_bucket": "multi_card",
            "source": "synthetic:tcgdex_v2_multicard",
            "source_url": "https://api.tcgdex.net/v2/en/cards/" + ",".join(cids),
            "card_ids": cids,
            "expected_names": [cache[c][1]["name"] for c in cids],
            "expected_serials": [f"{cache[c][1]['localId']}/{cache[c][1]['setOfficial']}" if cache[c][1]["setOfficial"] else cache[c][1]["localId"] for c in cids],
            "tags": spec["tags"],
            "verified_by_visual_inspection": False,
            "notes": spec["note"],
        })

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_mb = sum(p.stat().st_size for p in OUT_DIR.glob("*.jpg")) / (1024 * 1024)
    print(f"Generated {len(manifest)} stress cases ({total_mb:.2f} MB) -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
