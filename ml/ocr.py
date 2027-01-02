"""Targeted zone OCR (WinRT Windows.Media.Ocr) and Pokémon TCG serial/name parser.

Dual-parity with docs/js/ocr-parser.js: identical serial regexes, OCR typo normalization,
name cleaning, and fuzzy/serial candidate scoring.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from rapidfuzz import fuzz

# --- Constants & Regexes (mirrored identically in docs/js/ocr-parser.js) ---

NAME_NOISE_WORDS = frozenset(
    {
        "basic",
        "bask",
        "baslc",
        "stage",
        "stage1",
        "stage2",
        "5tage",
        "5tage1",
        "5tage2",
        "hp",
        "trainer",
        "item",
        "supporter",
        "stadium",
        "tool",
        "pokemon",
        "pokémon",
        "evolves",
        "from",
        "rom",
        "restored",
        "fusion",
        "strike",
        "single",
        "rapid",
        "ancient",
        "future",
        "ace",
        "spec",
        "energy",
        "special",
        "level",
        "lv",
        "put",
        "onto",
        "active",
        "certified",
        "guaranty",
        "comp",
        "company",
        "gem",
        "mint",
        "cgc",
        "psa",
        "bgs",
        "holo",
        "game",
    }
)

PROMO_PREFIX_FIXES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:BVV|8W|B\\/|B\\/V|8VV)", re.IGNORECASE), "BW"),
    (re.compile(r"\b(?:SVVSH|5W5H|5WSH|SW5H|S\\\/SH)", re.IGNORECASE), "SWSH"),
    (re.compile(r"\b(?:5VP|SV8|5V8)", re.IGNORECASE), "SVP"),
    (re.compile(r"\b(?:5M)", re.IGNORECASE), "SM"),
    (re.compile(r"\b(?:H6SS|HG55|HG5S|HGS5)", re.IGNORECASE), "HGSS"),
    (re.compile(r"\b(?:0P)", re.IGNORECASE), "DP"),
]

# Known promo/subset alphanumeric prefixes (supports optional 'EN' tag, e.g. 'SVP EN 044')
PROMO_CODE_RE = re.compile(
    r"\b(SWSH|HGSS|SVP|BW|XY|SM|DP|MEP)\s*(?:-|EN|EM|CN)?\s*([0-9OoIl|SBZgq]{1,4})\b",
    re.IGNORECASE,
)

# Gallery / subset fraction: TG05/TG30, GG45/GG70, RC21/RC25, SV10/SV94, SH1/SH12, SL1/SL11, H1/H32
GALLERY_FRAC_RE = re.compile(
    r"\b(TG|GG|RC|SV|SH|SL|H)\s*([0-9OoIl|SB]{1,3})\s*[/\\|']\s*(?:TG|GG|RC|SV|SH|SL|H)?\s*([0-9OoIl|SB]{1,3})\b",
    re.IGNORECASE,
)

# Standard fraction: 51/99, 025/193, 102/102, 5l/99, O25/193
STD_FRAC_RE = re.compile(
    r"(?<![A-Za-z0-9])([0-9OoIl|SB]{1,3})\s*[/\\|']\s*([0-9OoIl|SB]{2,3})(?![A-Za-z0-9])"
)

# Standalone gallery code without slash (e.g. TG05, GG45, RC21)
GALLERY_SOLO_RE = re.compile(
    r"\b(?!SVI\b)(TG|GG|RC|SV)\s*([0-9OoIl|SB]{1,3})\b",
    re.IGNORECASE,
)

MODERN_SET_CODE_MAP: dict[str, str] = {
    "SVI": "sv01",
    "PAL": "sv02",
    "OBF": "sv03",
    "MEW": "sv03.5",
    "PAR": "sv04",
    "PAF": "sv04.5",
    "TEF": "sv05",
    "TWM": "sv06",
    "SFA": "sv06.5",
    "SCR": "sv07",
    "SSP": "sv08",
    "PRE": "sv08.5",
    "JTG": "sv09",
    "DRI": "sv10",
    "BLK": "sv10.5b",
    "WHT": "sv10.5w",
    "MEG": "me01",
    "PFL": "me02",
    "ASC": "me02.5",
    "MEP": "mep",
}

# Modern SV/ME 3-letter set-code fallback (e.g. "176 | m PREEN" -> 176, PRE -> sv08.5)
MODERN_CODE_AFTER_RE = re.compile(
    r"\b(\d{1,3})\s*[^A-Za-z0-9]{0,5}\s*(?:[a-z]\s+)?(SVI|PAL|OBF|MEW|PAR|PAF|TEF|TWM|SFA|SCR|SSP|PRE|JTG|DRI|BLK|WHT|MEG|PFL|ASC)(?:\s*EN)?\b",
    re.IGNORECASE,
)
MODERN_CODE_BEFORE_RE = re.compile(
    r"\b(SVI|PAL|OBF|MEW|PAR|PAF|TEF|TWM|SFA|SCR|SSP|PRE|JTG|DRI|BLK|WHT|MEG|PFL|ASC)(?:\s*EN)?\s*[-#]?\s*(\d{1,3})\b",
    re.IGNORECASE,
)

_DIGIT_MAP = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "S": "5",
        "s": "5",
        "B": "8",
        "Z": "2",
        "z": "2",
        "g": "9",
        "q": "9",
    }
)


def _fix_digits(s: str) -> str:
    fixed = s.translate(_DIGIT_MAP)
    return re.sub(r"[^0-9]", "", fixed)


def normalize_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def strip_leading_zeros(s: str) -> str:
    """Strip leading zeros from numeric portion: '025'->'25', 'BW01'->'BW1', 'TG05'->'TG5'."""
    m = re.match(r"^([A-Za-z]*)0*([0-9]+)$", (s or "").strip())
    if m:
        return f"{m.group(1).upper()}{m.group(2)}"
    return (s or "").strip().upper()


def parse_serial_text(raw_text: str) -> dict[str, Any]:
    """Parse and normalize a Pokémon card serial from raw OCR text.

    Supports: BW38, SWSH123, XY76, SVP 044, SM138, 51/99, 025/193,
    TG05/TG30, GG45/GG70, RC21/RC25, 102/102, plus common OCR typos.

    Returns:
        {
            "rawSerial": str,
            "normalizedSerial": str,  # e.g. "51/99", "BW38", "SVP044", "TG05/TG30"
            "localPart": str,         # e.g. "51", "BW38", "044", "TG05"
            "promoSetHint": str|None, # e.g. "svp", "bwp", "swshp", "xyp", "smp", "dpp", "hgssp"
            "setTotal": int|None,     # e.g. 99, 193, 30, None
        }
    """
    text = (raw_text or "").strip()
    if not text:
        return {
            "rawSerial": "",
            "normalizedSerial": "",
            "localPart": "",
            "promoSetHint": None,
            "setTotal": None,
        }

    # Pre-normalize multi-character OCR confusions
    cleaned = text.replace("\n", " ").replace("\r", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Remove copyright years 1995..2035 so they never masquerade as serials
    cleaned_no_years = re.sub(r"\b(?:199[5-9]|20[0-3][0-9])\b", " ", cleaned)
    for pat, repl in PROMO_PREFIX_FIXES:
        cleaned_no_years = pat.sub(repl, cleaned_no_years)

    # 1. Gallery / subset fraction (TG05/TG30, GG45/GG70, RC21/RC25, SV70/SV94, SV70/94, H1/H32)
    m_gal = GALLERY_FRAC_RE.search(cleaned_no_years)
    if m_gal:
        prefix = m_gal.group(1).upper()
        num_s = _fix_digits(m_gal.group(2))
        den_s = _fix_digits(m_gal.group(3))
        if num_s and den_s:
            num_i, den_i = int(num_s), int(den_s)
            if 1 <= num_i <= 350 and 1 <= den_i <= 350:
                local_part = f"{prefix}{num_s}"
                norm = f"{prefix}{num_s}/{prefix}{den_s}"
                return {
                    "rawSerial": m_gal.group(0).strip(),
                    "normalizedSerial": norm,
                    "localPart": local_part,
                    "promoSetHint": None,
                    "setTotal": den_i,
                }

    # Strip orphaned denominator fragments after a slash (e.g. '/SV94', '/TG30', '/GG70')
    # so standalone promo/gallery matchers NEVER emit the set denominator as the card number!
    cleaned_no_denom = re.sub(
        r"[/\\]\s*(?:TG|GG|RC|SV|SH|SL|H|BW|XY|SM|SWSH|SVP)?\s*[0-9OoIl|SB]{1,4}\b",
        " ",
        cleaned_no_years,
        flags=re.IGNORECASE,
    )

    # 2. Promo codes (BW38, SWSH123, XY76, SVP 044, SM138, DP51, HGSS01)
    m_promo = PROMO_CODE_RE.search(cleaned_no_denom)
    if m_promo:
        prefix = m_promo.group(1).upper()
        num_s = _fix_digits(m_promo.group(2))
        if num_s and 1 <= int(num_s) <= 999:
            promo_set_map = {
                "BW": "bwp",
                "SWSH": "swshp",
                "XY": "xyp",
                "SM": "smp",
                "SVP": "svp",
                "DP": "dpp",
                "HGSS": "hgssp",
                "MEP": "mep",
            }
            norm = f"{prefix}{num_s}"
            # Note: TCGdex stores SVP promos with numeric localId (e.g. "044") under setId "svp"
            local_part = num_s if prefix == "SVP" else norm
            return {
                "rawSerial": m_promo.group(0).strip(),
                "normalizedSerial": norm,
                "localPart": local_part,
                "promoSetHint": promo_set_map.get(prefix),
                "setTotal": None,
            }

    # 3. Standard numeric fraction (51/99, 025/193, 102/102, 5l/99 -> 51/99, 205/'65 -> 205/165)
    cleaned_frac = re.sub(r"(/\s*)['`!]([0-9]{2}\b)", r"\g<1>1\2", cleaned_no_years)
    best_std = None
    for m_std in STD_FRAC_RE.finditer(cleaned_frac):
        num_s = _fix_digits(m_std.group(1))
        den_s = _fix_digits(m_std.group(2))
        if not num_s or not den_s:
            continue
        num_i, den_i = int(num_s), int(den_s)
        # Valid Pokémon set denominators are 10..350 (except tiny 3-9 promo subsets)
        if 1 <= num_i <= 400 and 5 <= den_i <= 350:
            # Prefer real slash '/' matches over apostrophe/pipe fallbacks
            has_slash = "/" in m_std.group(0)
            priority = (2 if has_slash else 1, 1 if num_i <= den_i + 80 else 0)
            if best_std is None or priority > best_std[0]:
                best_std = (priority, m_std.group(0).strip(), num_s, den_i)

    if best_std is not None:
        _, raw_match, num_s, den_i = best_std
        den_str = str(den_i)
        # Preserve leading zero padding on numerator (e.g. 025/193)
        norm = f"{num_s}/{den_str}"
        return {
            "rawSerial": raw_match,
            "normalizedSerial": norm,
            "localPart": num_s,
            "promoSetHint": None,
            "setTotal": den_i,
        }

    # 4. Standalone gallery code (TG05, GG45, RC21, SV10) — NEVER from denominator side of slash!
    m_gsolo = GALLERY_SOLO_RE.search(cleaned_no_denom)
    if m_gsolo:
        prefix = m_gsolo.group(1).upper()
        num_s = _fix_digits(m_gsolo.group(2))
        if num_s and 1 <= int(num_s) <= 200:
            norm = f"{prefix}{num_s}"
            return {
                "rawSerial": m_gsolo.group(0).strip(),
                "normalizedSerial": norm,
                "localPart": norm,
                "promoSetHint": None,
                "setTotal": None,
            }

    # 5. Modern SV/ME 3-letter set-code fallback (e.g. "176 | m PREEN" -> 176, PRE -> sv08.5)
    m_mod_after = MODERN_CODE_AFTER_RE.search(cleaned_no_denom)
    if m_mod_after:
        num_s = m_mod_after.group(1)
        code = m_mod_after.group(2).upper()
        num_i = int(num_s)
        if 1 <= num_i <= 350 and code in MODERN_SET_CODE_MAP:
            return {
                "rawSerial": m_mod_after.group(0).strip(),
                "normalizedSerial": f"{code}{num_s}",
                "localPart": num_s,
                "promoSetHint": MODERN_SET_CODE_MAP[code],
                "setTotal": None,
            }

    m_mod_before = MODERN_CODE_BEFORE_RE.search(cleaned_no_denom)
    if m_mod_before:
        code = m_mod_before.group(1).upper()
        num_s = m_mod_before.group(2)
        num_i = int(num_s)
        if 1 <= num_i <= 350 and code in MODERN_SET_CODE_MAP:
            return {
                "rawSerial": m_mod_before.group(0).strip(),
                "normalizedSerial": f"{code}{num_s}",
                "localPart": num_s,
                "promoSetHint": MODERN_SET_CODE_MAP[code],
                "setTotal": None,
            }

    return {
        "rawSerial": cleaned[:40],
        "normalizedSerial": "",
        "localPart": "",
        "promoSetHint": None,
        "setTotal": None,
    }


def clean_ocr_name(raw_name: str) -> str:
    """Clean top-strip OCR text by removing evolution text, stage labels, HP numbers, and noise."""
    if not raw_name:
        return ""
    text = raw_name.replace("\n", " ").replace("\r", " ")
    # Strip "Evolves from <PrevEvo>" and "Put <Name> on the" so previous evolution never hijacks card name!
    text = re.sub(r"\bevolves\s+(?:from|rom)\s+[A-Za-z0-9'\-]+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bput\s+[A-Za-z0-9'\-]+\s+on\s+the\b", " ", text, flags=re.IGNORECASE)
    # Strip "STAGE 1" / "5TAGE 1" / "STAGE 2"
    text = re.sub(r"\b[S5]TAGE\s*[0-9Il]?\b", " ", text, flags=re.IGNORECASE)
    # Strip trailing HP + digits (e.g., "HP 180", "180 HP", "HP180")
    text = re.sub(r"\bHP\s*\d{2,3}\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b\d{2,3}\s*HP\b", " ", text, flags=re.IGNORECASE)
    # Strip standalone 2-4 digit numbers (HP values, years)
    text = re.sub(r"\b\d{2,4}\b", " ", text)
    text = re.sub(r"[^A-Za-z0-9'\-\séÉ]", " ", text)
    tokens = []
    for tok in text.split():
        low = tok.lower().strip("-'")
        if not low:
            continue
        if low in NAME_NOISE_WORDS:
            continue
        if len(low) == 1 and low not in ("v", "x", "n"):
            continue
        tokens.append(tok)
    cleaned = " ".join(tokens).strip()
    if sum(ch.isalpha() for ch in cleaned) < 3:
        return ""
    return cleaned


def score_ocr_name(cleaned_ocr_name: str, card_name: str) -> float:
    """Return similarity score in [0, 1] between cleaned OCR name strip and catalog card name.

    Preserves Delta Species ('δ') distinctions and applies a length-ratio penalty to token-set
    matches so extra owner/variant prefixes (e.g. "Erika's Clefairy", "Raichu δ") do not tie
    an exact base name match ("Clefairy", "Raichu").
    """
    if not cleaned_ocr_name or len(cleaned_ocr_name) < 2 or not card_name:
        return 0.0
    a_src = cleaned_ocr_name.replace("δ", " delta ")
    b_src = card_name.replace("δ", " delta ")
    a = normalize_alnum(a_src)
    b = normalize_alnum(b_src)
    if not a or not b or len(a) < 2:
        return 0.0
    if a == b:
        return 1.0
    len_ratio = min(len(a), len(b)) / max(len(a), len(b))
    r_full = fuzz.ratio(a, b) / 100.0
    r_tok_raw = fuzz.token_set_ratio(a_src.lower(), b_src.lower()) / 100.0
    # Penalize extra missing owner/variant tokens when catalog name is noticeably longer than OCR
    if len(b) > len(a) + 2:
        r_tok = r_tok_raw * (0.58 + 0.42 * len_ratio)
    else:
        r_tok = r_tok_raw * 0.96
    # Guard partial ratio so tiny names like "Mew" don't match long noisy strings spuriously
    if len(b) >= 4 and len(a) >= 3:
        r_part = fuzz.partial_ratio(a, b) / 100.0
        r_part_adj = r_part * (0.64 + 0.36 * len_ratio)
    else:
        r_part_adj = r_full
    return float(max(r_full, r_tok, r_part_adj))


def score_ocr_serial(
    parsed_serial: dict[str, Any],
    card_local_id: str,
    card_set_id: str,
    card_set_official: int | None,
) -> float:
    """Return serial match score in [0, 1] matching parsed OCR serial against a catalog card."""
    norm_serial = parsed_serial.get("normalizedSerial") or ""
    local_part = parsed_serial.get("localPart") or ""
    promo_hint = parsed_serial.get("promoSetHint")
    set_total = parsed_serial.get("setTotal")

    if not norm_serial or not local_part:
        return 0.0

    c_local_raw = (card_local_id or "").strip().upper()
    c_local_nz = strip_leading_zeros(c_local_raw)
    c_set = (card_set_id or "").strip().lower()

    q_local_raw = local_part.strip().upper()
    q_local_nz = strip_leading_zeros(q_local_raw)
    q_norm_nz = strip_leading_zeros(norm_serial.split("/")[0])

    # Promo set hint match (e.g. BW38 -> bwp + BW38; SVP 044 -> svp + 044)
    if promo_hint:
        local_match = (c_local_raw == q_local_raw) or (c_local_nz == q_local_nz) or (c_local_nz == q_norm_nz)
        set_match = c_set == promo_hint
        if local_match and set_match:
            return 1.0
        if local_match:
            return 0.85
        # Single-char typo tolerance within matching promo set
        if set_match and abs(len(c_local_nz) - len(q_local_nz)) <= 1:
            if fuzz.ratio(c_local_nz, q_local_nz) >= 75.0:
                return 0.45
        return 0.0

    # Standard or Gallery match
    local_exact = (c_local_raw == q_local_raw) or (c_local_nz == q_local_nz)
    # Also check numeric-only match for gallery cards if TCGdex omitted TG/GG prefix
    if not local_exact and re.match(r"^(TG|GG|RC|SV)", q_local_raw):
        q_digits = re.sub(r"[^0-9]", "", q_local_raw).lstrip("0")
        c_digits = re.sub(r"[^0-9]", "", c_local_raw).lstrip("0")
        if q_digits and q_digits == c_digits and ("tg" in c_set or "gg" in c_set or c_local_raw.startswith(("TG", "GG", "RC", "SV"))):
            local_exact = True

    total_exact = (set_total is not None) and (card_set_official is not None) and (int(set_total) == int(card_set_official))
    total_conflict = (set_total is not None) and (card_set_official is not None) and (int(set_total) != int(card_set_official))

    if local_exact and total_exact:
        return 1.0
    if local_exact and not total_conflict:
        return 0.78
    if local_exact and total_conflict:
        return 0.25
    # Single-digit OCR typo or 1-digit truncation on localId when setTotal matches exactly!
    # (e.g. glare drops leading '1' from '188/203' -> '88/203')
    if total_exact:
        if len(c_local_nz) == len(q_local_nz) and sum(ch1 != ch2 for ch1, ch2 in zip(c_local_nz, q_local_nz)) == 1:
            return 0.45
        if abs(len(c_local_nz) - len(q_local_nz)) == 1 and (
            c_local_nz.endswith(q_local_nz)
            or c_local_nz.startswith(q_local_nz)
            or q_local_nz.endswith(c_local_nz)
        ):
            return 0.50
        return 0.12
    return 0.0


# --- WinRT OCR Engine Runner ---

_WINRT_ENGINE = None
_WINRT_INIT_FAILED = False


def _get_winrt_engine():
    global _WINRT_ENGINE, _WINRT_INIT_FAILED
    if _WINRT_INIT_FAILED:
        return None
    if _WINRT_ENGINE is None:
        try:
            from winrt.windows.media.ocr import OcrEngine

            _WINRT_ENGINE = OcrEngine.try_create_from_user_profile_languages()
            if _WINRT_ENGINE is None:
                _WINRT_INIT_FAILED = True
        except Exception:
            _WINRT_INIT_FAILED = True
            return None
    return _WINRT_ENGINE


async def _winrt_recognize_pil_async(img: Image.Image) -> str:
    engine = _get_winrt_engine()
    if engine is None:
        return ""
    from winrt.windows.graphics.imaging import (
        BitmapAlphaMode,
        BitmapPixelFormat,
        SoftwareBitmap,
    )
    from winrt.windows.storage.streams import DataWriter

    rgba = img.convert("RGBA")
    writer = DataWriter()
    writer.write_bytes(rgba.tobytes())
    buf = writer.detach_buffer()
    bmp = SoftwareBitmap.create_copy_from_buffer(
        buf,
        BitmapPixelFormat.RGBA8,
        rgba.width,
        rgba.height,
        BitmapAlphaMode.PREMULTIPLIED,
    )
    res = await engine.recognize_async(bmp)
    return (res.text or "").strip()


_MIN_STRIP_SHARPNESS_BOTH = 18.0
_MIN_STRIP_CONTRAST_BOTH = 22.0
_MIN_SINGLE_STRIP_SHARPNESS = 14.0
_MIN_SINGLE_STRIP_CONTRAST = 18.0


def _measure_strip_readability(crop_pil: Image.Image, box: tuple[float, float, float, float]) -> tuple[float, float]:
    """Compute canonical-scale (245x342) Laplacian sharpness variance and 2%..98% contrast."""
    gray = crop_pil.convert("L")
    if gray.size != (245, 342):
        gray = gray.resize((245, 342), Image.Resampling.BILINEAR)
    w, h = 245, 342
    x0 = max(0, int(round(box[0] * w)))
    y0 = max(0, int(round(box[1] * h)))
    x1 = min(w, max(x0 + 6, int(round(box[2] * w))))
    y1 = min(h, max(y0 + 6, int(round(box[3] * h))))
    arr = np.asarray(gray.crop((x0, y0, x1, y1)), dtype=np.float32)
    if arr.size < 16:
        return 0.0, 0.0
    p2, p98 = np.percentile(arr, [2, 98])
    lap = -4.0 * arr[1:-1, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:] + arr[:-2, 1:-1] + arr[2:, 1:-1]
    return float(np.var(lap)), float(max(0.0, p98 - p2))


def _prep_strip_variants(strip: Image.Image, scale: int = 3) -> list[Image.Image]:
    """Generate dual-polarity upscaled variants using 2%..98% percentile stretch + gentle unsharp mask."""
    w, h = strip.size
    up = strip.convert("L").resize((max(16, w * scale), max(16, h * scale)), Image.Resampling.BICUBIC)
    arr = np.asarray(up, dtype=np.float32)
    p2, p98 = np.percentile(arr, [2, 98])
    low = float(p2) if p98 > p2 else float(arr.min())
    high = float(p98) if p98 > p2 else float(arr.max())
    span = max(1.0, high - low)
    stretched = np.clip(((arr - low) * 255.0) / span, 0.0, 255.0)
    stretched = np.clip((stretched - 128.0) * 1.35 + 128.0, 0.0, 255.0).astype(np.uint8)
    up_img = Image.fromarray(stretched, mode="L")
    up_img = up_img.filter(ImageFilter.UnsharpMask(radius=1, percent=65, threshold=2))
    # Add white padding border because WinRT OCR performs much better with margin around text
    pad = 12
    normal = ImageOps.expand(up_img, border=pad, fill=255)
    inverted = ImageOps.expand(ImageOps.invert(up_img), border=pad, fill=255)
    return [normal, inverted]


def _crop_frac(img: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    w, h = img.size
    x0 = max(0, int(round(box[0] * w)))
    y0 = max(0, int(round(box[1] * h)))
    x1 = min(w, max(x0 + 4, int(round(box[2] * w))))
    y1 = min(h, max(y0 + 4, int(round(box[3] * h))))
    return img.crop((x0, y0, x1, y1))


async def _run_card_ocr_async(crop_pil: Image.Image, is_blurry: bool = False) -> dict[str, Any]:
    empty: dict[str, Any] = {
        "rawName": "",
        "cleanedName": "",
        "rawSerial": "",
        "normalizedSerial": "",
        "localPart": "",
        "promoSetHint": None,
        "setTotal": None,
        "skippedLowSharpness": False,
    }
    if is_blurry:
        return {**empty, "skippedLowSharpness": True}

    name_sharp, name_contrast = _measure_strip_readability(crop_pil, (0.04, 0.02, 0.80, 0.15))
    serial_sharp, serial_contrast = _measure_strip_readability(crop_pil, (0.02, 0.86, 0.98, 0.99))
    if (
        (name_sharp < _MIN_STRIP_SHARPNESS_BOTH and serial_sharp < _MIN_STRIP_SHARPNESS_BOTH)
        or (name_contrast < _MIN_STRIP_CONTRAST_BOTH and serial_contrast < _MIN_STRIP_CONTRAST_BOTH)
    ):
        return {**empty, "skippedLowSharpness": True}

    engine = _get_winrt_engine()
    if engine is None:
        return empty

    # Adaptive upscale factor depending on input resolution
    w_in = crop_pil.size[0]
    name_scale = 2 if w_in >= 450 else 3
    serial_scale = 2 if w_in >= 450 else 4

    # 1. Name strip: x: 0.04..0.80, y: 0.02..0.15
    name_texts = []
    if name_sharp >= _MIN_SINGLE_STRIP_SHARPNESS and name_contrast >= _MIN_SINGLE_STRIP_CONTRAST:
        name_strip = _crop_frac(crop_pil, (0.04, 0.02, 0.80, 0.15))
        for var in _prep_strip_variants(name_strip, scale=name_scale):
            txt = await _winrt_recognize_pil_async(var)
            if txt:
                name_texts.append(txt)

    # Pick the pass that yields the cleanest alphabetic name
    best_raw_name = ""
    best_clean_name = ""
    for txt in name_texts:
        cl = clean_ocr_name(txt)
        alpha_len = sum(ch.isalpha() for ch in cl)
        best_alpha = sum(ch.isalpha() for ch in best_clean_name)
        if alpha_len > best_alpha:
            best_raw_name = txt
            best_clean_name = cl
    if not best_raw_name and name_texts:
        best_raw_name = name_texts[0]

    # 2. Serial strips: tight bottom-left & bottom-right corners first (avoids flavor text noise),
    # then wider bottom corners & full bottom strip
    serial_zones = [
        (0.02, 0.93, 0.36, 0.995),  # ultra-tight bottom-left footer (SV/ME/SWSH set-code & number)
        (0.64, 0.93, 0.98, 0.995),  # ultra-tight bottom-right footer (WOTC/BW/XY/DP numbers)
        (0.02, 0.90, 0.44, 0.99),   # tight bottom-left (SV/SWSH/SM promos & numbers)
        (0.60, 0.90, 0.98, 0.99),   # tight bottom-right (WOTC/BW/XY/DP numbers)
        (0.02, 0.86, 0.48, 0.99),   # wider bottom-left
        (0.52, 0.86, 0.98, 0.99),   # wider bottom-right
        (0.02, 0.86, 0.98, 0.99),   # full bottom strip
    ]

    best_parsed = parse_serial_text("")
    all_raw_serials: list[str] = []

    if serial_sharp >= _MIN_SINGLE_STRIP_SHARPNESS and serial_contrast >= _MIN_SINGLE_STRIP_CONTRAST:
        for zone in serial_zones:
            strip = _crop_frac(crop_pil, zone)
            for var in _prep_strip_variants(strip, scale=serial_scale):
                txt = await _winrt_recognize_pil_async(var)
                if not txt:
                    continue
                all_raw_serials.append(txt)
                parsed = parse_serial_text(txt)
                if parsed["normalizedSerial"]:
                    # Rank parsed hits: fraction with setTotal or promo code > solo gallery
                    cur_rank = (
                        2 if (parsed["setTotal"] is not None or parsed["promoSetHint"]) else 1,
                        len(parsed["normalizedSerial"]),
                    )
                    best_rank = (
                        2 if (best_parsed["setTotal"] is not None or best_parsed["promoSetHint"]) else (1 if best_parsed["normalizedSerial"] else 0),
                        len(best_parsed["normalizedSerial"]),
                    )
                    if cur_rank > best_rank:
                        best_parsed = parsed
                    # Early exit if we got a crisp high-confidence serial with setTotal or promoSetHint!
                    if best_rank[0] >= 2 and cur_rank[0] >= 2:
                        break
            if best_parsed["setTotal"] is not None or best_parsed["promoSetHint"]:
                break

    raw_serial_out = best_parsed["rawSerial"] or (" | ".join(dict.fromkeys(all_raw_serials))[:60] if all_raw_serials else "")

    return {
        "rawName": best_raw_name,
        "cleanedName": best_clean_name,
        "rawSerial": raw_serial_out,
        "normalizedSerial": best_parsed["normalizedSerial"],
        "localPart": best_parsed["localPart"],
        "promoSetHint": best_parsed["promoSetHint"],
        "setTotal": best_parsed["setTotal"],
        "skippedLowSharpness": False,
    }


def run_card_ocr(crop_pil: Image.Image, is_blurry: bool = False) -> dict[str, Any]:
    """Run targeted zone OCR (Name Strip + Serial Strip) on a canonical ~245x342 card crop."""
    if is_blurry:
        return {
            "rawName": "",
            "cleanedName": "",
            "rawSerial": "",
            "normalizedSerial": "",
            "localPart": "",
            "promoSetHint": None,
            "setTotal": None,
            "skippedLowSharpness": True,
        }
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is not None and loop.is_running():
        # Run in a separate thread if called from an already-running async loop
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(lambda: asyncio.run(_run_card_ocr_async(crop_pil, is_blurry=is_blurry))).result()
    return asyncio.run(_run_card_ocr_async(crop_pil, is_blurry=is_blurry))
