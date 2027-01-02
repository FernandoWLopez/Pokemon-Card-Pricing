"""Unified Pokémon Card Recognizer — PokéVault V7 DINOv3 Multi-Domain Vision + OCR Engine.

V7 upgrades (100% dual-parity with docs/js/scanner-engine.js, docs/js/dinov3-loader.js & ml/fusion_config.json):
- Multi-domain 21,453-card physical English index (manifest v3.0.0):
    * Sharp DINOv3 ViT-S+/16 Q4 CLS embeddings (`embeddings-int8.bin.gz`)
    * Blur-domain DINOv3 ViT-S+/16 Q4 `3view_balanced` CLS + 0.60*PatchMean prototypes (`embeddings-blur-int8.bin.gz`)
    * Blur-immune 366-D spatial color layout descriptors (`spatial-layout-int8.bin.gz`)
    * 28-byte multi-zone dHash + 2x2 color signatures (`phash-index.bin.gz`)
- Single DINOv3 ViT-S+/16 Q4 ONNX forward pass (`PIL.Image.Resampling.BILINEAR` 224x224, ImageNet mean/std)
  extracts both `q_cls` (token 0) and `q_blur = L2Norm(q_cls + 0.60 * q_patch)` (`patchTokenStart=5`, skipping 1 CLS + 4 registers)
- Per-query z-score calibration across active physical cards eliminates blur/spatial baseline
  drift before sharpness-adaptive fusion + smooth sigmoid mapping into calibrated [0, 1] scores
- Image quality assessment (`measure_image_quality`) + gentle glare/dark/cast enhancement
  (`enhance_for_recognition`) + blurry-crop OCR suppression (`is_blurry=True`)
- Multi-crop TTA (88% center crop on blurry/low-confidence shots) + `ring_crop` fallback view
  selection when attached by `detect_cards(..., ring_aligned=True)`
- Physical-card default filtering (excludes digital TCG Pocket `/tcgp/` cards unless overridden),
  visual-gated OCR fusion, 180° orientation recovery, and high-recall look-alike warnings
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
from PIL import Image

from ml.enhance import enhance_for_recognition, measure_image_quality
from ml.foil_detector import classify_foil, score_finish_compatibility
from ml.marks import detect_card_marks
from ml.number_reader import get_number_reader, read_card_number_and_fit
from ml.ocr import (
    normalize_alnum,
    parse_serial_text,
    run_card_ocr,
    score_ocr_name,
    score_ocr_serial,
    strip_leading_zeros,
)
from ml.phash import PHASH_BYTES, compute_phash_bytes, score_phash_index
from ml.quad_detector import CANONICAL_H, CANONICAL_W, detect_cards as _detect_cards
from ml.spatial_layout import (
    DEFAULT_SPATIAL_CONFIG,
    SpatialConfig,
    compute_spatial_float,
    dequantize_spatial_matrix,
)
from ml.train_adapter import adapter_forward, load_adapter_weights_gz
from ml.verifier import verify_candidates

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "docs" / "data"
FUSION_CONFIG_PATH = ROOT_DIR / "ml" / "fusion_config.json"

# V7 DINOv3 ViT-S+/16 Q4 backbone contract (bit-exact with docs/js/dinov3-loader.js)
EMBED_DIM = 384
QUANT_SCALE = 127.0
BLUR_PATCH_ALPHA = 0.60
PATCH_TOKEN_START = 5  # Token 0 = CLS, tokens 1..4 = 4 register tokens, tokens 5..200 = 196 patches
DINOV3_INPUT_SIZE = 224
DINOV3_MODEL_ID = "onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX"
DINOV3_MODEL_DIR = ROOT_DIR / "ml" / ".cache" / "dinov3-vits16plus-q4"
DINOV3_ONNX_VARIANT = "onnx/model_q4.onnx"
DINOV3_EXTERNAL_DATA = "onnx/model_q4.onnx_data"
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def ensure_dinov3_onnx_model(
    model_dir: Path = DINOV3_MODEL_DIR,
    model_id: str = DINOV3_MODEL_ID,
    onnx_variant: str = DINOV3_ONNX_VARIANT,
    external_data: str | None = DINOV3_EXTERNAL_DATA,
) -> Path:
    """Return local DINOv3 ViT-S+/16 Q4 ONNX path (+ sibling .onnx_data), downloading via hf_hub_download if absent."""
    model_dir = Path(model_dir)
    onnx_path = model_dir / onnx_variant
    ext_path = (model_dir / external_data) if external_data else None
    need_onnx = not (onnx_path.is_file() and onnx_path.stat().st_size > 0)
    need_ext = bool(ext_path is not None and not (ext_path.is_file() and ext_path.stat().st_size > 0))
    if not need_onnx and not need_ext:
        return onnx_path

    from huggingface_hub import hf_hub_download

    model_dir.mkdir(parents=True, exist_ok=True)
    if need_onnx:
        hf_hub_download(repo_id=model_id, filename=onnx_variant, local_dir=str(model_dir))
    if need_ext and external_data:
        hf_hub_download(repo_id=model_id, filename=external_data, local_dir=str(model_dir))
    return onnx_path


def preprocess_for_dinov3(
    img: Image.Image,
    input_size: int = DINOV3_INPUT_SIZE,
    mean: np.ndarray = _IMAGENET_MEAN,
    std: np.ndarray = _IMAGENET_STD,
) -> np.ndarray:
    """Canonical 224x224 PIL BILINEAR resize + ImageNet normalization -> contiguous CHW float32."""
    rgb = img.convert("RGB").resize((input_size, input_size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) * (1.0 / 255.0)
    arr = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray((arr - mean) / std, dtype=np.float32)

_POCKET_SET_RE = re.compile(r"^(?:A\d+[a-z]?|B\d+[a-z]?|P-[A-Z])$")
_BASE_NAME_SUFFIX_RE = re.compile(
    r"(?:[\s\-]+(?:ex|gx|vmax|vstar|v-union|v|break|prime|legend|lv\.?\s*x|star|δ|delta|prism\s*star|tag\s*team))+\s*$",
    re.IGNORECASE,
)
_SPECIES_POSSESSIVE_RE = re.compile(r"^.+?['\u2019]s\s+", re.IGNORECASE)
_SPECIES_PREFIX_RE = re.compile(
    r"^(?:mega|m|primal|shining|dark|light|radiant|alolan|galarian|hisuian|paldean|"
    r"flying|surfing|detective|armored|origin\s+forme|shadow\s+rider|ice\s+rider|"
    r"rapid\s+strike|single\s+strike|fusion\s+strike)\s+",
    re.IGNORECASE,
)
_SPECIES_SUFFIX_RE = re.compile(
    r"(?:[\s\-]+(?:ex|gx|vmax|vstar|v-union|v|break|prime|legend|lv\.?\s*x|star|"
    r"\u2606|\u25c7|\u03b4|delta|prism\s*star|tag\s*team|x|y|gl|fb|e4|sp|g|c|4))+\s*$",
    re.IGNORECASE,
)
_UPSIDE_DOWN_CUE_RE = re.compile(r"(?:\bdH\b|lepeds|8Jeu3|qOVN|ezoz|T35V|39VLS|U01J|UOP!P)", re.IGNORECASE)
# Anniversary Classic Collection subsets whose physical cards print the original set's historical serial number
_CLASSIC_REPRINT_SETS = frozenset({"30th-c", "cel25cc"})

# V5 Contextual sibling surfacing constants (100% dual-parity with docs/js/scanner-engine.js)
SIBLING_WEAK_VISUAL_GAP = 0.08
SIBLING_WEAK_SCORE_GAP = 0.06
SIBLING_MAX_RELATED = 6

# V5 Card finish bitmask flags (1 byte per card in docs/data/card-finishes.bin.gz)
FINISH_NORMAL = 1
FINISH_HOLOFOIL = 2
FINISH_REVERSE_HOLOFOIL = 4
FINISH_FIRST_EDITION = 8
FINISH_PROMO = 16
FINISH_FULL_ART_OR_ULTRA = 32

_REFINE_DIGIT_TRANS = str.maketrans({"O": "0", "o": "0", "Q": "0", "I": "1", "l": "1", "|": "1"})
_REFINE_SUBSET_FRAC_RE = re.compile(
    r"^(TG|GG|RC|SV|SH|SL|AR|RT|H)\s*([0-9OoIl|]{1,3})\s*[/\\]\s*(TG|GG|RC|SV|SH|SL|AR|RT|H)?\s*([0-9OoIl|]{1,3})$",
    re.IGNORECASE,
)
_REFINE_PROMO_RE = re.compile(
    r"^(SWSH|HGSS|SVP|BW|XY|SM|DP|MEP)\s*(?:-|EN|EM|CN)?\s*([0-9OoIl|]{1,4})(?:\s*[/\\]\s*([0-9OoIl|]{1,3}))?$",
    re.IGNORECASE,
)
_REFINE_SUBSET_SOLO_RE = re.compile(
    r"^(TG|GG|RC|SV|SH|SL|AR|RT|H)\s*-?\s*([0-9OoIl|]{1,3})$",
    re.IGNORECASE,
)
_REFINE_STD_FRAC_RE = re.compile(r"^([0-9OoIl|]{1,4})\s*[/\\]\s*([0-9OoIl|]{1,4})$")
_REFINE_NUM_ONLY_RE = re.compile(r"^([0-9OoIl|]{1,4})$")
_REFINE_PROMO_SET_MAP = {
    "BW": "bwp",
    "SWSH": "swshp",
    "XY": "xyp",
    "SM": "smp",
    "SVP": "svp",
    "DP": "dpp",
    "HGSS": "hgssp",
    "MEP": "mep",
}
_FINISH_ALIASES = {
    "": "any",
    "any": "any",
    "all": "any",
    "auto": "any",
    "holo": "holofoil",
    "holofoil": "holofoil",
    "foil": "holofoil",
    "unlimitedholo": "holofoil",
    "unlimitedholofoil": "holofoil",
    "reverse": "reverseHolofoil",
    "reverseholo": "reverseHolofoil",
    "reverseholofoil": "reverseHolofoil",
    "rev": "reverseHolofoil",
    "revholo": "reverseHolofoil",
    "normal": "normal",
    "nonholo": "normal",
    "nonfoil": "normal",
    "standard": "normal",
    "regular": "normal",
    "unlimited": "normal",
    "1st": "firstEdition",
    "1sted": "firstEdition",
    "1stedition": "firstEdition",
    "first": "firstEdition",
    "firstedition": "firstEdition",
    "1steditionholofoil": "firstEdition",
    "1steditionnormal": "firstEdition",
    "fullart": "fullArt",
    "ultra": "fullArt",
    "ultrarare": "fullArt",
    "fullartorultra": "fullArt",
    "sir": "fullArt",
    "ir": "fullArt",
    "sar": "fullArt",
    "altart": "fullArt",
    "secret": "fullArt",
    "secretrare": "fullArt",
}


def compute_suggested_finish(
    marks: dict[str, Any] | None,
    finish_mask: int = 0,
    foil_res: dict[str, Any] | None = None,
) -> str:
    """Compute smart default finish from vintage marks + foil detection + 1-byte card finish bitmask."""
    mask = int(finish_mask or 0)
    if marks and marks.get("firstEdition"):
        return "1stEditionHolofoil" if (mask & FINISH_HOLOFOIL) else "1stEditionNormal"
    if marks and marks.get("ecardReading") == "bars" and (mask & FINISH_REVERSE_HOLOFOIL):
        return "reverseHolofoil"
    if foil_res and isinstance(foil_res, dict):
        pred = str(foil_res.get("predictedFinish") or "uncertain").strip().lower()
        conf = float(foil_res.get("confidence") or 0.0)
        if pred != "uncertain" and conf >= 0.45:
            if pred in ("reverse-holofoil", "reverseholofoil") and (mask & FINISH_REVERSE_HOLOFOIL):
                return "reverseHolofoil"
            if pred == "holofoil":
                if mask & (FINISH_HOLOFOIL | FINISH_FULL_ART_OR_ULTRA):
                    return "holofoil"
                if (mask & FINISH_REVERSE_HOLOFOIL) and (mask & FINISH_NORMAL):
                    return "reverseHolofoil"
            if pred == "normal" and (mask & FINISH_NORMAL):
                return "normal"
    if (mask & FINISH_HOLOFOIL) and not (mask & FINISH_NORMAL):
        return "holofoil"
    if (mask & FINISH_NORMAL) and not (mask & FINISH_HOLOFOIL):
        return "normal"
    if mask & FINISH_HOLOFOIL:
        return "holofoil"
    if mask & FINISH_NORMAL:
        return "normal"
    return "holofoil"


def _normalize_finish(raw_finish: str | None) -> str:
    key = re.sub(r"[\s_\-]+", "", str(raw_finish or "").strip().lower())
    return _FINISH_ALIASES.get(key, "any")


def _fix_refine_digits(s: str) -> str:
    return re.sub(r"[^0-9]", "", (s or "").translate(_REFINE_DIGIT_TRANS))


def _parse_refine_serial(raw_serial: str | None) -> dict[str, Any]:
    """Parse user-typed or OCR full/partial serial for instant refine_card_match()."""
    empty = {
        "rawSerial": "",
        "normalizedSerial": "",
        "localPart": "",
        "promoSetHint": None,
        "setTotal": None,
        "isPartial": False,
    }
    raw = str(raw_serial or "").strip()
    if not raw:
        return empty
    cleaned = re.sub(r"^[\s#]+", "", raw).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return empty

    # 1. Alphanumeric subset/gallery fraction (TG05/TG30, SL1/95, SL1/SL11, RC21/RC25, SV10/SV94, H1/H32)
    m = _REFINE_SUBSET_FRAC_RE.match(cleaned)
    if m:
        prefix = m.group(1).upper()
        num_s = _fix_refine_digits(m.group(2))
        den_prefix = (m.group(3) or "").upper()
        den_s = _fix_refine_digits(m.group(4))
        if num_s and den_s and int(num_s) >= 1 and int(den_s) >= 1:
            local_part = f"{prefix}{num_s}"
            den_display = f"{den_prefix}{den_s}" if den_prefix else str(int(den_s))
            return {
                "rawSerial": cleaned,
                "normalizedSerial": f"{local_part}/{den_display}",
                "localPart": local_part,
                "promoSetHint": None,
                "setTotal": int(den_s),
                "isPartial": False,
            }

    # 2. Known promo code (BW38, SWSH123, SVP 044, XY76, SM138, DP51, HGSS01, MEP001)
    m = _REFINE_PROMO_RE.match(cleaned)
    if m:
        prefix = m.group(1).upper()
        num_s = _fix_refine_digits(m.group(2))
        den_s = _fix_refine_digits(m.group(3)) if m.group(3) else ""
        if num_s and int(num_s) >= 1:
            code = f"{prefix}{num_s}"
            norm = f"{code}/{int(den_s)}" if (den_s and int(den_s) >= 1) else code
            local_part = num_s if prefix == "SVP" else code
            return {
                "rawSerial": cleaned,
                "normalizedSerial": norm,
                "localPart": local_part,
                "promoSetHint": _REFINE_PROMO_SET_MAP.get(prefix),
                "setTotal": int(den_s) if (den_s and int(den_s) >= 1) else None,
                "isPartial": False,
            }

    # 3. Standalone subset/gallery code (SL1, TG05, GG45, RC21, SV10, SH1, AR1, RT1, H1)
    m = _REFINE_SUBSET_SOLO_RE.match(cleaned)
    if m:
        prefix = m.group(1).upper()
        num_s = _fix_refine_digits(m.group(2))
        if num_s and int(num_s) >= 1:
            code = f"{prefix}{num_s}"
            return {
                "rawSerial": cleaned,
                "normalizedSerial": code,
                "localPart": code,
                "promoSetHint": None,
                "setTotal": None,
                "isPartial": False,
            }

    # 4. Standard numeric fraction (51/99, 058/132, 223/197, O58/l32)
    m = _REFINE_STD_FRAC_RE.match(cleaned)
    if m:
        num_s = _fix_refine_digits(m.group(1))
        den_s = _fix_refine_digits(m.group(2))
        if num_s and den_s and int(num_s) >= 1 and int(den_s) >= 1:
            den_i = int(den_s)
            return {
                "rawSerial": cleaned,
                "normalizedSerial": f"{num_s}/{den_i}",
                "localPart": num_s,
                "promoSetHint": None,
                "setTotal": den_i,
                "isPartial": False,
            }

    # 5. Partial bare numeric localId (13, 013, #13, O13, l3)
    m = _REFINE_NUM_ONLY_RE.match(cleaned)
    if m:
        num_s = _fix_refine_digits(m.group(1))
        if num_s and int(num_s) >= 1:
            return {
                "rawSerial": cleaned,
                "normalizedSerial": num_s,
                "localPart": num_s,
                "promoSetHint": None,
                "setTotal": None,
                "isPartial": True,
            }

    # 6. Fallback to full OCR serial parser (handles BVV38, noisy phrases, etc.)
    fallback = parse_serial_text(cleaned)
    if fallback.get("normalizedSerial"):
        return {**fallback, "isPartial": False}
    return empty


def _fast_strip_zeros(s: str) -> str:
    """Fast zero-stripper matching strip_leading_zeros() without regex on numeric IDs."""
    u = (s or "").strip().upper()
    if u and u.isdigit():
        return u.lstrip("0") or "0"
    return strip_leading_zeros(u)


def _score_refine_serial(
    parsed: dict[str, Any],
    card_local_id: str,
    card_set_id: str,
    card_set_official: int | None,
) -> tuple[float, bool]:
    """Return `(match_score_0_1, exact_raw_local_match)` for refine_card_match()."""
    norm_serial = parsed.get("normalizedSerial") or ""
    local_part = parsed.get("localPart") or ""
    promo_hint = parsed.get("promoSetHint")
    set_total = parsed.get("setTotal")
    if not norm_serial or not local_part:
        return 0.0, False

    c_local_raw = str(card_local_id or "").strip().upper()
    c_local_nz = _fast_strip_zeros(c_local_raw)
    c_set = str(card_set_id or "").strip().lower()

    q_local_raw = parsed.get("_qLocalRaw")
    if q_local_raw is None:
        q_local_raw = local_part.strip().upper()
        q_local_nz = _fast_strip_zeros(q_local_raw)
        q_norm_nz = _fast_strip_zeros(norm_serial.split("/")[0])
        has_alpha = any(ch.isalpha() for ch in q_local_nz)
        is_gal = q_local_raw.startswith(("TG", "GG", "RC", "SV"))
        q_digits = re.sub(r"[^0-9]", "", q_local_raw).lstrip("0") if is_gal else ""
        parsed["_qLocalRaw"] = q_local_raw
        parsed["_qLocalNz"] = q_local_nz
        parsed["_qNormNz"] = q_norm_nz
        parsed["_hasAlpha"] = has_alpha
        parsed["_isGal"] = is_gal
        parsed["_qDigits"] = q_digits
    else:
        q_local_nz = parsed["_qLocalNz"]
        q_norm_nz = parsed["_qNormNz"]
        has_alpha = parsed["_hasAlpha"]
        is_gal = parsed["_isGal"]
        q_digits = parsed["_qDigits"]

    exact_raw = c_local_raw == q_local_raw

    if promo_hint:
        local_match = exact_raw or (c_local_nz == q_local_nz) or (c_local_nz == q_norm_nz)
        set_match = c_set == promo_hint
        if local_match and set_match:
            return 1.0, exact_raw
        if local_match:
            return 0.90, exact_raw
        return 0.0, False

    local_exact = exact_raw or (c_local_nz == q_local_nz)
    if not local_exact and is_gal and q_digits:
        c_digits = re.sub(r"[^0-9]", "", c_local_raw).lstrip("0")
        if q_digits == c_digits and (
            "tg" in c_set or "gg" in c_set or c_local_raw.startswith(("TG", "GG", "RC", "SV"))
        ):
            local_exact = True

    total_exact = (
        set_total is not None
        and card_set_official is not None
        and int(set_total) == int(card_set_official)
    )
    total_conflict = (
        set_total is not None
        and card_set_official is not None
        and int(set_total) != int(card_set_official)
    )

    if has_alpha:
        if local_exact and total_exact:
            return 1.0, exact_raw
        if local_exact:
            return 0.96, exact_raw
        return 0.0, False

    if set_total is not None:
        if local_exact and total_exact:
            return 1.0, exact_raw
        if local_exact and not total_conflict:
            return 0.82, exact_raw
        if local_exact and total_conflict:
            return 0.20, False
        if total_exact:
            return 0.10, False
        return 0.0, False

    # Partial numeric serial (e.g. "13" or "013")
    if local_exact:
        return 0.90, exact_raw
    return 0.0, False


def _finish_refine_delta(norm_finish: str, mask: int) -> float:
    """Exact V5 finish filter/boost delta from 1-byte finish bitmask."""
    if norm_finish == "holofoil":
        if (mask & FINISH_HOLOFOIL) and not (mask & FINISH_NORMAL):
            return 0.32
        if mask & FINISH_HOLOFOIL:
            return 0.16
        if mask & FINISH_NORMAL:
            return -0.22
        return -0.10
    if norm_finish == "normal":
        if (mask & FINISH_NORMAL) and not (mask & FINISH_HOLOFOIL):
            return 0.32
        if mask & FINISH_NORMAL:
            return 0.16
        return -0.25
    if norm_finish == "reverseHolofoil":
        return 0.28 if (mask & FINISH_REVERSE_HOLOFOIL) else -0.22
    if norm_finish == "firstEdition":
        return 0.28 if (mask & FINISH_FIRST_EDITION) else -0.22
    if norm_finish == "fullArt":
        return 0.30 if (mask & FINISH_FULL_ART_OR_ULTRA) else -0.20
    return 0.0


def _score_set_hint(clean_set_hint: str, card_set_id: str, card_set_name: str) -> float:
    if not clean_set_hint:
        return 0.0
    h_low = clean_set_hint.lower()
    sid_low = str(card_set_id or "").strip().lower()
    sname_low = str(card_set_name or "").strip().lower()
    if sid_low == h_low or sname_low == h_low:
        return 0.25
    h_alnum = normalize_alnum(clean_set_hint)
    if not h_alnum:
        return 0.0
    sid_alnum = normalize_alnum(sid_low)
    sname_alnum = normalize_alnum(sname_low)
    if sid_alnum == h_alnum or sname_alnum == h_alnum:
        return 0.25
    if len(h_alnum) >= 4 and h_alnum in sname_alnum:
        return 0.18
    return 0.0


def _compress_refine_score(raw_score: float) -> float:
    """Strictly monotone compression of refined scores into [0, 0.998] (preserves exact rank order)."""
    if raw_score <= 0.0:
        return 0.0
    if raw_score <= 0.94:
        return raw_score
    return 0.94 + 0.058 * (1.0 - math.exp(-(raw_score - 0.94) * 2.2))


def has_upside_down_cue(raw_serial: str) -> bool:
    return bool(_UPSIDE_DOWN_CUE_RE.search(raw_serial or ""))


def _whole_species_overlap(base_a: str, name_b: str) -> bool:
    """Return True if species base_a (len>=4) appears as a whole word inside name_b."""
    if len(base_a) < 4:
        return False
    low_b = (name_b or "").lower()
    if base_a not in low_b:
        return False
    tokens = re.findall(r"[a-z0-9]+", low_b)
    return base_a in tokens


def is_pocket_card(set_id: str, image_base: str) -> bool:
    """Return True if card belongs to digital Pokémon TCG Pocket (not a physical printed card)."""
    if "/tcgp/" in (image_base or ""):
        return True
    return bool(_POCKET_SET_RE.match(set_id or ""))


def base_pokemon_name(name: str) -> str:
    """Normalize a card name to its base species/character for look-alike detection."""
    s = (name or "").strip()
    s = _BASE_NAME_SUFFIX_RE.sub("", s).strip()
    return normalize_alnum(s)


def species_root_name(name: str) -> str:
    """Normalize a card name to its core species root for contextual sibling matching.

    Strips owner possessives (Misty's, Blaine's, Team Rocket's), variant prefixes
    (Mega, M, Shining, Dark, Light, Radiant, regional/form prefixes), and mechanical/form
    suffixes (ex, EX, GX, V, VMAX, VSTAR, X, Y, LV.X, δ, ☆, etc.) so variants like
    `Mega Charizard X ex` / `Mega Charizard Y ex` / `M Charizard EX` / `Charizard EX`
    and `Magikarp` / `Shining Magikarp` / `Misty's Magikarp` share the same root token.
    """
    s = str(name or "").strip()
    if not s:
        return ""
    s = _SPECIES_POSSESSIVE_RE.sub("", s).strip()
    for _ in range(3):
        nxt = _SPECIES_PREFIX_RE.sub("", s).strip()
        if not nxt or nxt == s:
            break
        s = nxt
    for _ in range(4):
        nxt = _SPECIES_SUFFIX_RE.sub("", s).strip()
        if not nxt or nxt == s:
            break
        s = nxt
    return normalize_alnum(s)


def load_fusion_config() -> dict[str, Any]:
    with open(FUSION_CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _center_crop_canonical(img: Image.Image, frac: float = 0.88) -> Image.Image:
    """Return a centered `frac` crop resized back to canonical 245x342."""
    w, h = img.size
    margin_x = max(1, int(round(w * (1.0 - frac) * 0.5)))
    margin_y = max(1, int(round(h * (1.0 - frac) * 0.5)))
    x1 = max(margin_x + 4, w - margin_x)
    y1 = max(margin_y + 4, h - margin_y)
    return img.crop((margin_x, margin_y, x1, y1)).resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)


def _znorm_active(scores: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Per-query z-score normalization computed over the active gallery subset."""
    vals = scores[active_mask]
    if vals.size == 0:
        return np.zeros_like(scores, dtype=np.float32)
    mu = float(vals.mean())
    sd = max(float(vals.std()), 1e-4)
    return ((scores - mu) / sd).astype(np.float32)


def _z_to_calibrated_visual(z_scores: np.ndarray, z_mid: float, z_scale: float) -> np.ndarray:
    """Monotone smooth mapping from gallery-normalized z-score to calibrated [0, 1] visual score."""
    scaled = np.clip((z_scores - z_mid) / max(z_scale, 1e-4), -20.0, 20.0)
    return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float32)


def _has_full_quality_metrics(q: Any) -> bool:
    return (
        isinstance(q, dict)
        and isinstance(q.get("sharpnessScore"), (int, float))
        and isinstance(q.get("brightness"), (int, float))
        and "isBlurry" in q
    )


def detect_card_back_heuristic(img_pil: Image.Image | None) -> bool:
    """Detect classic blue Pokémon card backs using a 32x44 rim vs interior blue fraction."""
    if img_pil is None or not isinstance(img_pil, Image.Image):
        return False
    if img_pil.width <= 0 or img_pil.height <= 0:
        return False
    try:
        arr = np.asarray(
            img_pil.convert("RGB").resize((32, 44), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]
        is_blue = (b > 95.0) & (b > r * 1.45) & (b > g * 1.15)
        ys = np.arange(44)[:, None]
        xs = np.arange(32)[None, :]
        rim_mask = (xs < 4) | (xs >= 28) | (ys < 5) | (ys >= 39)
        border_blue_frac = float(is_blue[rim_mask].mean())
        interior_blue_frac = float(is_blue[~rim_mask].mean())
        return bool(border_blue_frac >= 0.48 and interior_blue_frac >= 0.28)
    except Exception:
        return False


def classify_card_verdict(
    scan_result: dict[str, Any] | None,
    use_dinov2: bool = True,
    is_card_back: bool = False,
) -> dict[str, Any]:
    """3-tier card confidence verdict (`not_a_card` / `best_guess` / `confident`)."""
    candidates = scan_result.get("candidates") if isinstance(scan_result, dict) else None
    c0 = candidates[0] if (isinstance(candidates, list) and len(candidates) > 0) else None
    if not c0:
        return {
            "status": "not_a_card",
            "label": "Not a Pokémon Card",
            "reason": "No Pokémon card detected — center the full front of a card inside the frame.",
            "rawCos": 0,
            "zVisual": 0,
            "isCardBack": False,
        }
    sig0 = c0.get("signals") if isinstance(c0.get("signals"), dict) else {}
    raw_cos_raw = max(float(sig0.get("sharp") or 0.0), float(sig0.get("blur") or 0.0))
    z0 = float(sig0.get("zVisual") or 0.0)
    sp0 = float(sig0.get("spatial") or 0.0)
    score0 = float(c0.get("score") or 0.0)
    ocr_strong = (
        float(sig0.get("ocrSerial") or 0.0) >= 0.75
        or float(sig0.get("crnnFree") or 0.0) >= 0.75
        or float(sig0.get("ocrName") or 0.0) >= 0.75
    )
    quality = scan_result.get("quality") if isinstance(scan_result, dict) else None
    is_blurry = bool(quality.get("isBlurry")) if isinstance(quality, dict) else False
    raw_cos = round(raw_cos_raw, 4)
    z_visual = round(z0, 2)

    is_not_a_card = (
        (
            not ocr_strong
            and (
                raw_cos_raw < 0.33
                or (raw_cos_raw < 0.38 and z0 < 4.90 and sp0 < 0.25)
                or (bool(is_card_back) and raw_cos_raw < 0.48)
            )
        )
        if use_dinov2
        else (not ocr_strong and score0 < 0.45)
    )
    if is_not_a_card:
        return {
            "status": "not_a_card",
            "label": "Card Back Detected" if is_card_back else "Not a Pokémon Card",
            "reason": (
                "Looks like the back of a Pokémon card — flip it over to scan the front."
                if is_card_back
                else "No Pokémon card detected — center the full front of a card inside the frame."
            ),
            "rawCos": raw_cos,
            "zVisual": z_visual,
            "isCardBack": bool(is_card_back),
        }

    is_best_guess = (
        (
            raw_cos_raw < 0.48
            or z0 < 5.10
            or (not ocr_strong and score0 < 0.76)
            or (is_blurry and raw_cos_raw < 0.56 and not ocr_strong)
        )
        if use_dinov2
        else (not ocr_strong and score0 < 0.65)
    )
    if is_best_guess:
        return {
            "status": "best_guess",
            "label": "Best Guess",
            "reason": (
                "Photo is blurry — verify the card below or retake from 6–8 in away."
                if is_blurry
                else "Close match, but not 100% sure — verify card number or pick from Top Matches."
            ),
            "rawCos": raw_cos,
            "zVisual": z_visual,
            "isCardBack": False,
        }

    return {
        "status": "confident",
        "label": "Verified Match" if ocr_strong else "Confident Match",
        "reason": None,
        "rawCos": raw_cos,
        "zVisual": z_visual,
        "isCardBack": False,
    }


class CardRecognizer:
    """In-memory V7 multi-domain card index + ONNX DINOv3 ViT-S+/16 Q4 session + adaptive fusion ranker."""

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        model_path: Path | None = None,
        intra_threads: int = 4,
        adapter_path: Path | str | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.config = load_fusion_config()
        self.manifest = self._load_manifest()
        self.count: int = int(self.manifest["count"])
        self.dim: int = int(self.manifest.get("dim", EMBED_DIM))
        self.quant_scale: float = float(self.manifest.get("quantScale", QUANT_SCALE))

        v2_cfg = self.config.get("v2", {})
        blur_recipe = self.manifest.get("blurRecipe") or {}
        self.patch_token_start: int = int(
            self.manifest.get(
                "patchTokenStart",
                blur_recipe.get("patchTokenStart", v2_cfg.get("patchTokenStart", PATCH_TOKEN_START)),
            )
        )
        self.patch_mean_alpha: float = float(
            blur_recipe.get("patchMeanAlpha", v2_cfg.get("patchMeanAlpha", BLUR_PATCH_ALPHA))
        )

        sp_manifest = self.manifest.get("spatialConfig")
        self.spatial_config: SpatialConfig = (
            SpatialConfig.from_manifest_dict(sp_manifest) if sp_manifest else DEFAULT_SPATIAL_CONFIG
        )

        self.meta: list[list] = self._load_meta()

        # 1. Sharp DINOv2 CLS index (required)
        self.embeddings_i8: np.ndarray = self._load_int8_matrix("embeddings-int8.bin.gz", self.dim)
        self.embeddings_f32: np.ndarray = self._normalize_i8_matrix(self.embeddings_i8)

        # 2. Blur-domain DINOv2 CLS+alpha*PatchMean index (V2)
        blur_path = self.data_dir / "embeddings-blur-int8.bin.gz"
        if blur_path.exists():
            self.embeddings_blur_i8: np.ndarray | None = self._load_int8_matrix("embeddings-blur-int8.bin.gz", self.dim)
            self.embeddings_blur_f32: np.ndarray | None = self._normalize_i8_matrix(self.embeddings_blur_i8)
        else:
            self.embeddings_blur_i8 = None
            self.embeddings_blur_f32 = None

        # 3. Blur-immune 366-D spatial color layout index (V2)
        spatial_path = self.data_dir / "spatial-layout-int8.bin.gz"
        if spatial_path.exists():
            self.spatial_i8: np.ndarray | None = self._load_int8_matrix(
                "spatial-layout-int8.bin.gz", self.spatial_config.dim
            )
            self.spatial_f32: np.ndarray | None = dequantize_spatial_matrix(self.spatial_i8)
        else:
            self.spatial_i8 = None
            self.spatial_f32 = None

        # 4. 28-byte multi-zone pHash + 2x2 color index
        self.phash_index: np.ndarray = self._load_phash()

        # 4b. Optional V5 1-byte per-card finish bitmask (docs/data/card-finishes.bin.gz)
        self.finishes: np.ndarray | None = self._load_finishes()

        # 5. Optional V2/V3 Contrastive Blur/Webcam Residual Adapter (supports env POKEVAULT_ADAPTER_PATH)
        self.adapter_weights: dict[str, Any] | None = None
        self.adapter_path: Path | None = None
        env_adapter = os.environ.get("POKEVAULT_ADAPTER_PATH")
        override_raw = adapter_path if adapter_path is not None else env_adapter
        if override_raw is not None:
            override_str = str(override_raw).strip()
            if override_str.lower() not in ("", "none", "off", "false", "0"):
                cand_path = Path(override_str)
                if not cand_path.is_absolute():
                    cand_path = ROOT_DIR / cand_path
                if not cand_path.exists():
                    raise FileNotFoundError(f"Requested adapter weights not found: {cand_path}")
                self.adapter_weights = load_adapter_weights_gz(cand_path)
                self.adapter_path = cand_path
        elif bool(v2_cfg.get("adapterEnabled", False)):
            adapter_name = str(v2_cfg.get("adapterFile", "adapter-weights.bin.gz"))
            default_path = self.data_dir / adapter_name
            if not default_path.exists():
                default_path = ROOT_DIR / "ml" / ".cache" / adapter_name
            if default_path.exists():
                self.adapter_weights = load_adapter_weights_gz(default_path)
                self.adapter_path = default_path

        # Precompute Pocket boolean mask (2,321 digital-only TCG Pocket cards)
        self.is_pocket_mask: np.ndarray = np.array(
            [is_pocket_card(row[3], row[6]) for row in self.meta], dtype=np.bool_
        )
        self._phys_mask: np.ndarray = ~self.is_pocket_mask
        self._all_mask: np.ndarray = np.ones(self.count, dtype=np.bool_)

        # Build fast serial lookup maps (OCR rescue & V5 instant refine) & species maps (twin + sibling surfacing)
        self._id_to_idx: dict[str, int] = {}
        self._species_lookup: dict[str, list[int]] = {}
        self._root_species_lookup: dict[str, list[int]] = {}
        self._serial_lookup: dict[str, list[int]] = {}
        self._local_id_lookup: dict[str, list[int]] = {}
        self._base_names: list[str] = [""] * self.count
        self._root_names: list[str] = [""] * self.count
        for idx, row in enumerate(self.meta):
            self._id_to_idx[row[0]] = idx
            bname = base_pokemon_name(row[1])
            rname = species_root_name(row[1])
            self._base_names[idx] = bname
            self._root_names[idx] = rname
            if not self.is_pocket_mask[idx] and len(bname) >= 3:
                self._species_lookup.setdefault(bname, []).append(idx)
            if rname:
                self._root_species_lookup.setdefault(rname, []).append(idx)
            lid_nz = strip_leading_zeros(str(row[2]))
            set_id = str(row[3]).lower()
            set_off = row[5]
            if set_off is not None:
                self._serial_lookup.setdefault(f"{lid_nz}/{set_off}", []).append(idx)
            self._serial_lookup.setdefault(f"{set_id}:{lid_nz}", []).append(idx)
            if lid_nz:
                self._local_id_lookup.setdefault(lid_nz, []).append(idx)
                if any(ch.isalpha() for ch in lid_nz):
                    self._serial_lookup.setdefault(lid_nz, []).append(idx)

        self._model_id: str = str(self.manifest.get("modelId") or DINOV3_MODEL_ID)
        self._onnx_variant: str = str(self.manifest.get("onnxVariant") or DINOV3_ONNX_VARIANT)
        self._external_data: str | None = (
            str(self.manifest["externalData"])
            if self.manifest.get("externalData")
            else (DINOV3_EXTERNAL_DATA if self._onnx_variant == DINOV3_ONNX_VARIANT else None)
        )
        self._input_size: int = int(self.config.get("dinov2InputSize", DINOV3_INPUT_SIZE))
        mean_cfg = self.config.get("imagenetMean") or [0.485, 0.456, 0.406]
        std_cfg = self.config.get("imagenetStd") or [0.229, 0.224, 0.225]
        self._imagenet_mean: np.ndarray = np.array(mean_cfg, dtype=np.float32).reshape(3, 1, 1)
        self._imagenet_std: np.ndarray = np.array(std_cfg, dtype=np.float32).reshape(3, 1, 1)
        self._model_path = Path(model_path) if model_path else (DINOV3_MODEL_DIR / self._onnx_variant)
        self._intra_threads = intra_threads
        self._ort_session: ort.InferenceSession | None = None
        self._ort_input_name: str = "pixel_values"
        self._ort_output_name: str = "last_hidden_state"

    @staticmethod
    def _normalize_i8_matrix(arr_i8: np.ndarray) -> np.ndarray:
        f32 = arr_i8.astype(np.float32)
        norms = np.linalg.norm(f32, axis=1, keepdims=True)
        return f32 / np.maximum(norms, 1e-12)

    def _load_manifest(self) -> dict[str, Any]:
        p = self.data_dir / "index-manifest.json"
        if not p.exists():
            raise FileNotFoundError(f"Index manifest not found at {p}. Run `python -m ml.build_index` first.")
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_meta(self) -> list[list]:
        with gzip.open(self.data_dir / "cards-meta.json.gz", "rb") as f:
            return json.loads(f.read().decode("utf-8"))

    def _load_int8_matrix(self, filename: str, dim: int) -> np.ndarray:
        with gzip.open(self.data_dir / filename, "rb") as f:
            buf = f.read()
        return np.frombuffer(buf, dtype=np.int8).reshape((self.count, dim))

    def _load_phash(self) -> np.ndarray:
        with gzip.open(self.data_dir / "phash-index.bin.gz", "rb") as f:
            buf = f.read()
        return np.frombuffer(buf, dtype=np.uint8).reshape((self.count, PHASH_BYTES))

    def _load_finishes(self) -> np.ndarray | None:
        """Load optional 1-byte per-card finish bitmask (returns None gracefully if absent)."""
        finishes_rel = (self.manifest.get("files") or {}).get("cardFinishes") or "card-finishes.bin.gz"
        finishes_path = self.data_dir / Path(str(finishes_rel)).name
        if not finishes_path.exists():
            return None
        try:
            raw = finishes_path.read_bytes()
            buf = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
            if len(buf) != self.count:
                return None
            return np.frombuffer(buf, dtype=np.uint8).copy()
        except Exception:
            return None

    def _get_session(self) -> ort.InferenceSession:
        if self._ort_session is None:
            ext_missing = False
            if self._external_data:
                sib_ext = self._model_path.parent / Path(self._external_data).name
                ext_missing = not (sib_ext.is_file() and sib_ext.stat().st_size > 0)
            if not self._model_path.is_file() or ext_missing:
                self._model_path = ensure_dinov3_onnx_model(
                    model_dir=DINOV3_MODEL_DIR,
                    model_id=self._model_id,
                    onnx_variant=self._onnx_variant,
                    external_data=self._external_data,
                )
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self._intra_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_session = ort.InferenceSession(
                str(self._model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            in_names = [inp.name for inp in self._ort_session.get_inputs()]
            out_names = [out.name for out in self._ort_session.get_outputs()]
            if in_names:
                self._ort_input_name = in_names[0]
            if "last_hidden_state" in out_names:
                self._ort_output_name = "last_hidden_state"
            elif out_names:
                self._ort_output_name = out_names[0]
        return self._ort_session

    def embed_image_dual(self, crop_pil: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single DINOv3 ONNX forward pass returning `(q_cls, q_patch, q_blur)` unit float32 vectors (384,)."""
        sess = self._get_session()
        tensor = preprocess_for_dinov3(
            crop_pil,
            input_size=self._input_size,
            mean=self._imagenet_mean,
            std=self._imagenet_std,
        )[None, ...]
        hidden = sess.run([self._ort_output_name], {self._ort_input_name: tensor})[0]  # (1, 201, 384)
        cls = hidden[0, 0, :].astype(np.float32)
        cls /= max(float(np.linalg.norm(cls)), 1e-12)

        patch_mean = hidden[0, self.patch_token_start :, :].mean(axis=0).astype(np.float32)
        patch_mean /= max(float(np.linalg.norm(patch_mean)), 1e-12)

        q_blur = cls + self.patch_mean_alpha * patch_mean
        q_blur /= max(float(np.linalg.norm(q_blur)), 1e-12)
        return cls, patch_mean, q_blur

    def embed_image(self, crop_pil: Image.Image) -> np.ndarray:
        """Compute L2-normalized 384-dim DINOv3 ViT-S+/16 CLS embedding (float32)."""
        q_cls, _, _ = self.embed_image_dual(crop_pil)
        return q_cls

    def detect_cards(
        self,
        image_path_or_pil: Any,
        max_cards: int = 16,
        assume_single_card: bool = False,
        ring_aligned: bool = False,
    ) -> list[dict[str, Any]]:
        detections = _detect_cards(
            image_path_or_pil,
            max_cards=max_cards,
            assume_single_card=assume_single_card,
            ring_aligned=ring_aligned,
        )
        # Attach ring_crop / alt_crops fallback onto crop.info so callers passing only crop_pil benefit seamlessly
        for det in detections:
            crop = det.get("crop")
            if isinstance(crop, Image.Image):
                if isinstance(det.get("ring_crop"), Image.Image):
                    crop.info["ring_crop"] = det["ring_crop"]
                if det.get("alt_crops"):
                    crop.info["alt_crops"] = det["alt_crops"]
                if "confidence" in det:
                    crop.info["quad_confidence"] = det["confidence"]
                if "source" in det:
                    crop.info["quad_source"] = det["source"]
        return detections

    def _get_ocr_rescue_indices(self, ocr_info: dict[str, Any], exclude_pocket: bool) -> list[int]:
        limit = int(self.config["retrieval"]["ocrRescueLimit"])
        indices: list[int] = []
        lid = strip_leading_zeros(ocr_info.get("localPart") or "")
        set_total = ocr_info.get("setTotal")
        promo_hint = ocr_info.get("promoSetHint")
        if promo_hint and lid:
            indices.extend(self._serial_lookup.get(f"{promo_hint}:{lid}", []))
        if lid and set_total is not None:
            indices.extend(self._serial_lookup.get(f"{lid}/{set_total}", []))
        if lid and any(ch.isalpha() for ch in lid):
            indices.extend(self._serial_lookup.get(lid, []))
        out: list[int] = []
        seen: set[int] = set()
        for idx in indices:
            if idx in seen:
                continue
            if exclude_pocket and self.is_pocket_mask[idx]:
                continue
            seen.add(idx)
            out.append(idx)
            if len(out) >= limit:
                break
        return out

    def _get_domain_weights(self, sharpness_score: float) -> tuple[float, float, float]:
        """Compute sharpness-adaptive `(w_sharp, w_blur, w_spatial)` weights (blurry -> sharp -> crisp)."""
        v2 = self.config.get("v2", {})
        low = float(v2.get("sharpRampLow", 20.0))
        high = float(v2.get("sharpRampHigh", 62.0))
        t = max(0.0, min(1.0, (sharpness_score - low) / max(high - low, 1e-4)))

        ws = v2.get("domainWeightsSharp", {"sharp": 0.60, "blur": 0.24, "spatial": 0.16})
        wb = v2.get("domainWeightsBlurry", {"sharp": 0.12, "blur": 0.48, "spatial": 0.40})

        w_s = float(wb["sharp"]) + (float(ws["sharp"]) - float(wb["sharp"])) * t
        w_b = float(wb["blur"]) + (float(ws["blur"]) - float(wb["blur"])) * t
        w_sp = float(wb["spatial"]) + (float(ws["spatial"]) - float(wb["spatial"])) * t

        # Optional smooth sharp-regime tilt on crisp shots (sharpnessScore >= crispSharpnessLow)
        wc = v2.get("domainWeightsCrisp")
        if isinstance(wc, dict):
            c_lo = float(v2.get("crispSharpnessLow", 65.0))
            c_hi = float(v2.get("crispSharpnessHigh", 95.0))
            ct = max(0.0, min(1.0, (sharpness_score - c_lo) / max(c_hi - c_lo, 1e-4)))
            if ct > 0.0:
                w_s = w_s + (float(wc["sharp"]) - w_s) * ct
                w_b = w_b + (float(wc["blur"]) - w_b) * ct
                w_sp = w_sp + (float(wc["spatial"]) - w_sp) * ct

        # Graceful fallback if blur or spatial index is unavailable
        if self.embeddings_blur_f32 is None:
            w_b = 0.0
        if self.spatial_f32 is None:
            w_sp = 0.0
        w_sum = w_s + w_b + w_sp
        if w_sum <= 1e-8:
            return 1.0, 0.0, 0.0
        return w_s / w_sum, w_b / w_sum, w_sp / w_sum

    def _score_visual_domains(
        self,
        enhanced_canon: Image.Image,
        active_mask: np.ndarray,
        w_s: float,
        w_b: float,
        w_sp: float,
        sharpness_score: float = 100.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run 1x DINOv2 forward pass (+ contrastive adapter) + discordant-protected multi-domain fusion."""
        v2 = self.config.get("v2", {})
        q_cls, q_patch, q_blur = self.embed_image_dual(enhanced_canon)

        if self.adapter_weights is not None:
            low = float(v2.get("sharpRampLow", 20.0))
            high = float(v2.get("sharpRampHigh", 62.0))
            t = max(0.0, min(1.0, (sharpness_score - low) / max(high - low, 1e-4)))
            a_s = float(v2.get("adapterAlphaBlurS", 1.0)) + (
                float(v2.get("adapterAlphaSharpS", 0.30)) - float(v2.get("adapterAlphaBlurS", 1.0))
            ) * t
            a_b = float(v2.get("adapterAlphaBlurB", 1.0)) + (
                float(v2.get("adapterAlphaSharpB", 0.90)) - float(v2.get("adapterAlphaBlurB", 1.0))
            ) * t
            w_eff = {
                **self.adapter_weights,
                "alpha_s": float(self.adapter_weights["alpha_s"]) * a_s,
                "alpha_b": float(self.adapter_weights["alpha_b"]) * a_b,
            }
            q_cls, q_blur = adapter_forward(q_cls, q_patch, q_blur, w_eff)

        s_sharp = (self.embeddings_f32 @ q_cls).astype(np.float32)
        z_sharp = _znorm_active(s_sharp, active_mask)

        has_blur = self.embeddings_blur_f32 is not None and w_b > 0.0
        if has_blur:
            s_blur = (self.embeddings_blur_f32 @ q_blur).astype(np.float32)
            z_blur = _znorm_active(s_blur, active_mask)
        else:
            s_blur = np.zeros(self.count, dtype=np.float32)
            z_blur = np.zeros(self.count, dtype=np.float32)

        w_s_eff, w_b_eff, w_sp_eff = w_s, w_b, w_sp
        has_sp = self.spatial_f32 is not None and w_sp > 0.0
        if has_sp:
            q_sp = compute_spatial_float(enhanced_canon, config=self.spatial_config)
            s_spatial = (self.spatial_f32 @ q_sp).astype(np.float32)
            max_sp_raw = float(s_spatial[active_mask].max()) if np.any(active_mask) else 0.0
            sp_lo = float(v2.get("spatialConfLow", 0.38))
            sp_hi = float(v2.get("spatialConfHigh", 0.72))
            sp_min = float(v2.get("spatialConfMin", 0.12))
            sp_conf = sp_min + (1.0 - sp_min) * max(0.0, min(1.0, (max_sp_raw - sp_lo) / max(sp_hi - sp_lo, 1e-4)))
            w_sp_eff = w_sp * sp_conf
            w_tot = w_s_eff + w_b_eff + w_sp_eff
            if w_tot > 1e-8:
                w_s_eff /= w_tot
                w_b_eff /= w_tot
                w_sp_eff /= w_tot
            z_spatial = _znorm_active(s_spatial, active_mask)
            sp_z_floor = float(v2.get("spatialZFloor", -0.5))
            z_spatial = np.maximum(z_spatial, sp_z_floor)
        else:
            s_spatial = np.zeros(self.count, dtype=np.float32)
            z_spatial = np.zeros(self.count, dtype=np.float32)

        # Discordant-branch outlier protection (anchor-relative Huber damping; leaves gallery background untouched)
        c_lo = float(v2.get("crispSharpnessLow", 65.0))
        c_hi = float(v2.get("crispSharpnessHigh", 95.0))
        crisp_t = max(0.0, min(1.0, (sharpness_score - c_lo) / max(c_hi - c_lo, 1e-4)))

        z_blur_eff = z_blur
        blur_damp = float(v2.get("discordantBlurDamp", 1.0))
        if has_blur and crisp_t > 0.0 and blur_damp < 1.0 and np.any(active_mask):
            max_b = float(z_blur[active_mask].max())
            blur_lag = float(v2.get("discordantBlurLag", 1.6))
            zb_thresh = np.minimum(z_sharp, max_b) - blur_lag
            ex_b = np.where(zb_thresh > 0.0, np.maximum(0.0, zb_thresh - z_blur), 0.0)
            z_blur_eff = (z_blur + (crisp_t * (1.0 - blur_damp)) * ex_b).astype(np.float32)

        z_spatial_eff = z_spatial
        sp_damp = float(v2.get("discordantSpatialDamp", 1.0))
        if has_sp and sp_damp < 1.0 and np.any(active_mask):
            max_sp_z = float(z_spatial[active_mask].max())
            sp_lag = float(v2.get("discordantSpatialLag", 1.6))
            z_dino = np.maximum(z_sharp, z_blur) if has_blur else z_sharp
            zsp_thresh = np.minimum(z_dino, max_sp_z) - sp_lag
            ex_sp = np.where(zsp_thresh > 0.0, np.maximum(0.0, zsp_thresh - z_spatial), 0.0)
            z_spatial_eff = (z_spatial + (1.0 - sp_damp) * ex_sp).astype(np.float32)

        z_raw = w_s_eff * z_sharp + w_b_eff * z_blur_eff + w_sp_eff * z_spatial_eff
        z_vis = _znorm_active(z_raw, active_mask)
        return z_vis, s_sharp, s_blur, s_spatial

    def _rank_once(
        self,
        crop_pil: Image.Image,
        top_k: int,
        use_ocr: bool,
        force_phash_only: bool,
        exclude_pocket: bool,
        quality_metrics: dict[str, Any] | None = None,
        return_context: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        v2 = self.config.get("v2", {})

        attached_ocr = crop_pil.info.get("ocr_crop") if hasattr(crop_pil, "info") else None
        crop_rgb = crop_pil.convert("RGB")
        ocr_input = attached_ocr.convert("RGB") if isinstance(attached_ocr, Image.Image) else crop_rgb

        if crop_rgb.size != (CANONICAL_W, CANONICAL_H):
            crop_canon = crop_rgb.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
        else:
            crop_canon = crop_rgb

        # 0. Image quality assessment + gentle non-destructive glare/dark/cast enhancement
        quality = quality_metrics if _has_full_quality_metrics(quality_metrics) else measure_image_quality(crop_canon)
        sharpness_score = float(quality.get("sharpnessScore", 100.0))
        is_blurry = bool(quality.get("isBlurry", sharpness_score < float(v2.get("blurrySharpnessThreshold", 48.0))))
        enhanced_canon = enhance_for_recognition(crop_canon, quality)

        active_mask = self._phys_mask if exclude_pocket else self._all_mask

        # 1. Multi-domain visual embedding (single ONNX pass + 366-D spatial layout + adaptive TTA)
        t_emb0 = time.perf_counter()
        z_mid = float(v2.get("zSigmoidMid", 3.0))
        z_scale = float(v2.get("zSigmoidScale", 1.15))

        if not force_phash_only:
            w_s, w_b, w_sp = self._get_domain_weights(sharpness_score)
            z_vis, s_sharp, s_blur, s_spatial = self._score_visual_domains(
                enhanced_canon, active_mask, w_s, w_b, w_sp, sharpness_score=sharpness_score
            )
            top1_z0 = float(z_vis[active_mask].max()) if np.any(active_mask) else 0.0
            top1_vis0 = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (top1_z0 - z_mid) / max(z_scale, 1e-4)))))

            # Multi-Crop TTA (88% center crop) on blurry or low-confidence shots
            tta_sharp_thr = float(v2.get("ttaTriggerSharpnessBelow", 48.0))
            tta_vis_thr = float(v2.get("ttaTriggerVisBelow", 0.72))
            if sharpness_score < tta_sharp_thr or top1_vis0 < tta_vis_thr:
                tta_frac = float(v2.get("ttaCropFrac", 0.88))
                tta_offset = float(v2.get("ttaMarginOffset", 0.10))
                crop_tta = _center_crop_canonical(enhanced_canon, frac=tta_frac)
                z_vis_t, s_sharp_t, s_blur_t, s_spatial_t = self._score_visual_domains(
                    crop_tta, active_mask, w_s, w_b, w_sp, sharpness_score=sharpness_score
                )
                take_tta = (z_vis_t - tta_offset) > z_vis
                z_vis = np.where(take_tta, z_vis_t - tta_offset, z_vis)
                s_sharp = np.where(take_tta, s_sharp_t, s_sharp)
                s_blur = np.where(take_tta, s_blur_t, s_blur)
                s_spatial = np.where(take_tta, s_spatial_t, s_spatial)

            visual_scores = _z_to_calibrated_visual(z_vis, z_mid=z_mid, z_scale=z_scale)
        else:
            z_vis = np.zeros(self.count, dtype=np.float32)
            s_sharp = np.zeros(self.count, dtype=np.float32)
            s_blur = np.zeros(self.count, dtype=np.float32)
            s_spatial = np.zeros(self.count, dtype=np.float32)
            visual_scores = np.zeros(self.count, dtype=np.float32)
        t_emb_ms = (time.perf_counter() - t_emb0) * 1000.0

        # 2. Multi-zone pHash + 2x2 color similarity
        q_phash = compute_phash_bytes(enhanced_canon)
        phash_scores, color_scores = score_phash_index(q_phash, self.phash_index)

        # 3. Targeted zone OCR (automatically suppressed on blurry crops!)
        t_ocr0 = time.perf_counter()
        if use_ocr:
            ocr_full = run_card_ocr(ocr_input, is_blurry=is_blurry)
        else:
            ocr_full = {
                "rawName": "",
                "cleanedName": "",
                "rawSerial": "",
                "normalizedSerial": "",
                "localPart": "",
                "promoSetHint": None,
                "setTotal": None,
                "skippedLowSharpness": False,
            }
        t_ocr_ms = (time.perf_counter() - t_ocr0) * 1000.0

        # 4. Shortlist & Visual-Gated Multi-Signal Fusion
        t_rank0 = time.perf_counter()
        shortlist_n = min(self.count, int(self.config["retrieval"]["shortlistSize"]))
        w_cfg = self.config["weights"]
        gate_cfg = self.config.get("ocrVisualGate", {"fullPowerGap": 0.08, "decaySpan": 0.14, "minGate": 0.15})

        has_name = bool(ocr_full.get("cleanedName")) and len(ocr_full["cleanedName"]) >= 3
        has_serial = bool(ocr_full.get("normalizedSerial"))

        if force_phash_only:
            base_scores = 0.74 * phash_scores + 0.26 * color_scores
            weights = w_cfg["phashOnlyWithOcr"] if (has_name or has_serial) else w_cfg["phashOnlyNoOcr"]
            mode = "phash-only"
        else:
            if has_name and has_serial:
                weights = w_cfg["fullWithOcr"]
                mode = "dinov3+phash+ocr"
            elif has_serial:
                weights = w_cfg["fullWithSerialOnly"]
                mode = "dinov3+phash+ocr"
            elif has_name:
                weights = w_cfg["fullWithNameOnly"]
                mode = "dinov3+phash+ocr"
            elif is_blurry and "blurNoOcr" in w_cfg:
                weights = w_cfg["blurNoOcr"]
                mode = "dinov3+phash"
            else:
                weights = w_cfg["fullNoOcr"]
                mode = "dinov3+phash"

            bw = w_cfg.get("blurNoOcr", w_cfg["fullNoOcr"]) if is_blurry else w_cfg["fullNoOcr"]
            base_scores = (
                float(bw["visual"]) * visual_scores
                + float(bw["phash"]) * phash_scores
                + float(bw["color"]) * color_scores
            )

        if exclude_pocket:
            base_scores = np.where(self.is_pocket_mask, -1.0, base_scores)

        part_idx = np.argpartition(base_scores, -shortlist_n)[-shortlist_n:]
        pool_set = {int(i) for i in part_idx.tolist() if base_scores[i] >= 0.0}
        if has_serial:
            for ridx in self._get_ocr_rescue_indices(ocr_full, exclude_pocket=exclude_pocket):
                pool_set.add(ridx)

        max_vis = float(max((visual_scores[i] for i in pool_set), default=0.0)) if not force_phash_only else 0.0
        full_gap = float(gate_cfg["fullPowerGap"])
        decay_span = max(1e-6, float(gate_cfg["decaySpan"]))
        min_gate = float(gate_cfg["minGate"])

        w_vis = float(weights["visual"])
        w_ph = float(weights["phash"])
        w_col = float(weights["color"])
        w_on = float(weights["ocrName"])
        w_os = float(weights["ocrSerial"])

        if force_phash_only and (has_name ^ has_serial):
            if not has_name:
                w_on = 0.0
            if not has_serial:
                w_os = 0.0
            w_sum = w_vis + w_ph + w_col + w_on + w_os
            if w_sum > 0:
                w_vis, w_ph, w_col, w_on, w_os = (
                    w_vis / w_sum,
                    w_ph / w_sum,
                    w_col / w_sum,
                    w_on / w_sum,
                    w_os / w_sum,
                )

        cleaned_name = ocr_full.get("cleanedName") or ""
        scored: list[dict[str, Any]] = []
        for idx in pool_set:
            row = self.meta[idx]
            vis_s = float(visual_scores[idx])
            ph_s = float(phash_scores[idx])
            col_s = float(color_scores[idx])
            name_s = score_ocr_name(cleaned_name, row[1]) if has_name else 0.0
            ser_s = score_ocr_serial(ocr_full, row[2], row[3], row[5]) if has_serial else 0.0

            if not force_phash_only:
                vgap = max(0.0, max_vis - vis_s)
                if vgap <= full_gap:
                    ocr_gate = 1.0
                else:
                    ocr_gate = max(min_gate, 1.0 - (vgap - full_gap) / decay_span)
            else:
                ocr_gate = 1.0

            final_score = (
                w_vis * vis_s
                + w_ph * ph_s
                + w_col * col_s
                + ocr_gate * (w_on * name_s + w_os * ser_s)
            )
            scored.append(
                {
                    "id": row[0],
                    "name": row[1],
                    "localId": row[2],
                    "setId": row[3],
                    "setName": row[4],
                    "setOfficial": row[5],
                    "imageBase": row[6],
                    "score": round(float(final_score), 5),
                    "finishMask": int(self.finishes[idx]) if self.finishes is not None else 0,
                    "signals": {
                        "visual": round(vis_s, 5),
                        "sharp": round(float(max(0.0, min(1.0, s_sharp[idx]))), 5),
                        "blur": round(float(max(0.0, min(1.0, s_blur[idx]))), 5),
                        "spatial": round(float(max(0.0, min(1.0, s_spatial[idx]))), 5),
                        "zVisual": round(float(z_vis[idx]), 4),
                        "phash": round(ph_s, 5),
                        "color": round(col_s, 5),
                        "ocrName": round(name_s, 5),
                        "ocrSerial": round(ser_s, 5),
                    },
                }
            )

        scored.sort(key=lambda c: c["score"], reverse=True)
        candidates = scored[: max(1, top_k)]

        # 5. High-recall Look-Alike / Reprint Ambiguity Detection (scans top-12 + catalog twins)
        look_alike_warning, look_alike_reason = self._compute_look_alike(
            scored[:12], ocr_full, force_phash_only=force_phash_only
        )

        t_rank_ms = (time.perf_counter() - t_rank0) * 1000.0
        t_total_ms = (time.perf_counter() - t0) * 1000.0

        out: dict[str, Any] = {
            "candidates": candidates,
            "_shortlist": scored[:60],
            "lookAlikeWarning": look_alike_warning,
            "lookAlikeReason": look_alike_reason,
            "quality": quality,
            "ocr": {
                "rawName": ocr_full["rawName"],
                "rawSerial": ocr_full["rawSerial"],
                "normalizedSerial": ocr_full["normalizedSerial"],
                "setTotal": ocr_full["setTotal"],
                "skippedLowSharpness": bool(ocr_full.get("skippedLowSharpness", False)),
            },
            "mode": mode,
            "timingsMs": {
                "total": round(t_total_ms, 2),
                "embed": round(t_emb_ms, 2),
                "ocr": round(t_ocr_ms, 2),
                "rank": round(t_rank_ms, 2),
            },
        }
        if return_context:
            out["_ctx"] = {
                "visual_scores": visual_scores,
                "z_vis": z_vis,
                "s_sharp": s_sharp,
                "s_blur": s_blur,
                "s_spatial": s_spatial,
                "phash_scores": phash_scores,
                "color_scores": color_scores,
                "max_vis": max_vis,
                "w_vis": w_vis,
                "w_ph": w_ph,
                "w_col": w_col,
                "w_on": w_on,
                "w_os": w_os,
                "full_gap": full_gap,
                "decay_span": decay_span,
                "min_gate": min_gate,
                "has_name": has_name,
                "cleaned_name": cleaned_name,
                "ocr_full": ocr_full,
                "force_phash_only": force_phash_only,
            }
        return out

    def _compute_look_alike(
        self,
        ranked_list: list[dict[str, Any]],
        ocr_info: dict[str, Any],
        force_phash_only: bool,
    ) -> tuple[bool, str | None]:
        """High-recall Look-Alike / Reprint Ambiguity Detection (shared pre/post verifier)."""
        la_cfg = self.config["lookAlike"]
        if len(ranked_list) < 2:
            return False, None

        c1 = ranked_list[0]
        c2 = ranked_list[1]
        v1 = c1["signals"]["visual"]
        v2 = c2["signals"]["visual"]
        b1 = base_pokemon_name(c1["name"])

        same_species_rival = None
        tok_gap = float(la_cfg.get("speciesTokenGap", 0.12))
        for ck in ranked_list[1:12]:
            if ck["id"] == c1["id"]:
                continue
            bk = base_pokemon_name(ck["name"])
            same_base = bool(b1 and bk == b1)
            tok_overlap = (not same_base) and _whole_species_overlap(b1, ck["name"])
            if not same_base and not tok_overlap:
                continue
            vk = ck["signals"]["visual"]
            if not force_phash_only:
                if same_base and vk >= float(la_cfg["sameNameVisualMin"]) and (
                    (v1 - vk) <= float(la_cfg["sameNameVisualGap"])
                    or (c1["score"] - ck["score"]) <= float(la_cfg["sameNameScoreGap"])
                ):
                    same_species_rival = ck
                    break
                if tok_overlap and vk >= float(la_cfg["sameNameVisualMin"]) and (v1 - vk) <= tok_gap:
                    same_species_rival = ck
                    break
            elif same_base and (c1["score"] - ck["score"]) <= float(la_cfg["sameNameScoreGap"]):
                same_species_rival = ck
                break

        catalog_twin = None
        if same_species_rival is None and not force_phash_only and b1:
            twin_thr = float(la_cfg.get("catalogTwinCosine", 0.82))
            idx1 = self._id_to_idx.get(c1["id"])
            peers = [j for j in self._species_lookup.get(b1, []) if j != idx1]
            if idx1 is not None and peers:
                sims = self.embeddings_f32[peers] @ self.embeddings_f32[idx1]
                best_k = int(np.argmax(sims))
                if float(sims[best_k]) >= twin_thr:
                    tr = self.meta[peers[best_k]]
                    catalog_twin = {"id": tr[0], "name": tr[1], "localId": tr[2], "setName": tr[4]}

        if same_species_rival is not None:
            if c1["signals"]["ocrSerial"] >= 0.95 and same_species_rival["signals"]["ocrSerial"] < 0.5:
                return True, (
                    f"Near-identical artwork ({c1['name']}: {c1['setName']} #{c1['localId']} vs "
                    f"{same_species_rival['setName']} #{same_species_rival['localId']}); "
                    f"disambiguated via OCR serial {ocr_info.get('normalizedSerial', '')}."
                )
            return True, (
                f"Multiple look-alike printings of {c1['name']} detected "
                f"({c1['setName']} #{c1['localId']} vs {same_species_rival['setName']} #{same_species_rival['localId']}). "
                f"Verify the set symbol and card number at the bottom."
            )
        if catalog_twin is not None:
            return True, (
                f"{c1['name']} ({c1['setName']} #{c1['localId']}) has a visually close reprint/promo "
                f"({catalog_twin['setName']} #{catalog_twin['localId']}). Verify set symbol & card number."
            )
        if not force_phash_only and (v2 - v1) >= float(la_cfg.get("visualTensionMargin", 0.02)):
            return True, (
                f"Visual/OCR tension between {c1['name']} #{c1['localId']} and "
                f"{c2['name']} #{c2['localId']}. Verify set symbol & card number."
            )
        if (
            not force_phash_only
            and v1 >= float(la_cfg["visualMinHigh"])
            and (v1 - v2) <= float(la_cfg["visualTopMargin"])
        ) or ((c1["score"] - c2["score"]) <= float(la_cfg["scoreTopMargin"]) * 0.62):
            return True, (
                f"Top candidates are visually very close ({c1['name']} #{c1['localId']} vs "
                f"{c2['name']} #{c2['localId']}). Double-check card number & set symbol."
            )
        return False, None

    @staticmethod
    def _merge_timings(primary: dict[str, Any], secondary: dict[str, Any]) -> None:
        for key in ("total", "embed", "ocr", "rank"):
            secondary["timingsMs"][key] = round(
                float(primary["timingsMs"].get(key, 0.0)) + float(secondary["timingsMs"].get(key, 0.0)), 2
            )

    @staticmethod
    def _normalize_free_read(free_read: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(free_read, dict):
            return None
        text = str(free_read.get("text") or "").strip()
        if text:
            parsed = parse_serial_text(text)
            if parsed.get("normalizedSerial"):
                return parsed
        n_val = free_read.get("n")
        d_val = free_read.get("d")
        if isinstance(n_val, int) and isinstance(d_val, int) and n_val >= 1 and d_val >= 10:
            return {
                "rawSerial": f"{n_val}/{d_val}",
                "normalizedSerial": f"{n_val}/{d_val}",
                "localPart": str(n_val),
                "promoSetHint": None,
                "setTotal": d_val,
            }
        return None

    @staticmethod
    def _has_same_species_pair(cands: list[dict[str, Any]]) -> bool:
        seen: set[str] = set()
        for c in cands:
            b = base_pokemon_name(c.get("name", ""))
            if not b:
                continue
            if b in seen:
                return True
            seen.add(b)
        return False

    def _build_candidate_from_ctx(self, idx: int, ctx: dict[str, Any]) -> dict[str, Any]:
        row = self.meta[idx]
        vis_s = float(ctx["visual_scores"][idx])
        ph_s = float(ctx["phash_scores"][idx])
        col_s = float(ctx["color_scores"][idx])
        ocr_full = ctx["ocr_full"]
        has_name = bool(ctx["has_name"])
        has_serial = bool(ocr_full.get("normalizedSerial"))
        name_s = score_ocr_name(ctx["cleaned_name"], row[1]) if has_name else 0.0
        ser_s = score_ocr_serial(ocr_full, row[2], row[3], row[5]) if has_serial else 0.0
        vgap = max(0.0, float(ctx["max_vis"]) - vis_s)
        ocr_gate = (
            1.0
            if vgap <= float(ctx["full_gap"])
            else max(float(ctx["min_gate"]), 1.0 - (vgap - float(ctx["full_gap"])) / max(1e-6, float(ctx["decay_span"])))
        )
        final_score = (
            float(ctx["w_vis"]) * vis_s
            + float(ctx["w_ph"]) * ph_s
            + float(ctx["w_col"]) * col_s
            + ocr_gate * (float(ctx["w_on"]) * name_s + float(ctx["w_os"]) * ser_s)
        )
        return {
            "id": row[0],
            "name": row[1],
            "localId": row[2],
            "setId": row[3],
            "setName": row[4],
            "setOfficial": row[5],
            "imageBase": row[6],
            "score": round(float(final_score), 5),
            "finishMask": int(self.finishes[idx]) if self.finishes is not None else 0,
            "signals": {
                "visual": round(vis_s, 5),
                "sharp": round(float(max(0.0, min(1.0, ctx["s_sharp"][idx]))), 5),
                "blur": round(float(max(0.0, min(1.0, ctx["s_blur"][idx]))), 5),
                "spatial": round(float(max(0.0, min(1.0, ctx["s_spatial"][idx]))), 5),
                "zVisual": round(float(ctx["z_vis"][idx]), 4),
                "phash": round(ph_s, 5),
                "color": round(col_s, 5),
                "ocrName": round(name_s, 5),
                "ocrSerial": round(ser_s, 5),
            },
        }

    def identify_card(
        self,
        crop_pil: Image.Image,
        top_k: int | None = None,
        use_ocr: bool = True,
        force_phash_only: bool = False,
        allow_180_flip: bool = True,
        allow_90_flip: bool = True,
        use_verifier: bool = True,
        verifier_ref_loader: Callable[[Any], Any] | dict[str, Any] | None = None,
        include_pocket: bool | None = None,
        quality_metrics: dict[str, Any] | None = None,
        ring_crop: Image.Image | None = None,
        alt_crops: list[Image.Image] | None = None,
        use_number_reader: bool = True,
        use_marks: bool = True,
        use_foil: bool = True,
    ) -> dict[str, Any]:
        """Identify a single straightened ~245x342 card crop (V4: alt-crop rescue + CRNN + 2-mode verifier + marks)."""
        k = int(top_k or self.config["retrieval"]["defaultTopK"])
        exclude_pocket = (
            (not include_pocket)
            if include_pocket is not None
            else bool(self.config.get("excludePocketByDefault", True))
        )
        v2 = self.config.get("v2", {})
        nr_cfg = self.config.get("numberReader", {})
        ver_cfg = self.config.get("verifier", {})

        nr_max_cands = max(2, int(nr_cfg.get("maxCandidates", 8)))
        sa_pool_size = max(2, int(ver_cfg.get("sameArtworkPoolSize", 6)))
        internal_k = max(k, nr_max_cands, sa_pool_size, 12)

        winning_crop: Image.Image = crop_pil
        res = self._rank_once(
            crop_pil,
            top_k=internal_k,
            use_ocr=use_ocr,
            force_phash_only=force_phash_only,
            exclude_pocket=exclude_pocket,
            quality_metrics=quality_metrics,
            return_context=True,
        )
        best_z_0_180 = float(res["candidates"][0]["signals"].get("zVisual", 0.0)) if res["candidates"] else 0.0
        prim_sig0 = (res["candidates"][0].get("signals") or {}) if res["candidates"] else {}
        prim_raw_cos = max(float(prim_sig0.get("sharp") or 0.0), float(prim_sig0.get("blur") or 0.0))
        prim_ocr_strong = (
            float(prim_sig0.get("ocrSerial") or 0.0) >= 0.75
            or float(prim_sig0.get("crnnFree") or 0.0) >= 0.75
            or float(prim_sig0.get("ocrName") or 0.0) >= 0.75
        )
        early_non_card_skip = (not force_phash_only) and bool(res["candidates"]) and prim_raw_cos < 0.26 and (not prim_ocr_strong)

        # Optional ring_crop fallback check when quad was blurry or borderline
        alt_ring = ring_crop
        if alt_ring is None and hasattr(crop_pil, "info") and isinstance(crop_pil.info.get("ring_crop"), Image.Image):
            alt_ring = crop_pil.info["ring_crop"]

        if (not early_non_card_skip) and alt_ring is not None and not force_phash_only and res["candidates"]:
            sig0 = res["candidates"][0]["signals"]
            sh0 = float(res["quality"].get("sharpnessScore", 100.0))
            if sh0 < float(v2.get("ringCropTriggerSharpnessBelow", 60.0)) or sig0["visual"] < float(
                v2.get("ringCropTriggerVisBelow", 0.78)
            ):
                res_ring = self._rank_once(
                    alt_ring,
                    top_k=internal_k,
                    use_ocr=use_ocr,
                    force_phash_only=force_phash_only,
                    exclude_pocket=exclude_pocket,
                    return_context=True,
                )
                if res_ring["candidates"]:
                    r0 = res_ring["candidates"][0]
                    o0 = res["candidates"][0]
                    z_ring = float(r0["signals"].get("zVisual", 0.0))
                    z_orig = float(o0["signals"].get("zVisual", 0.0))
                    ring_margin = float(v2.get("ringCropWinMargin", 0.08))
                    ring_unlocked_ocr = (
                        r0["signals"]["ocrSerial"] >= 0.75
                        and o0["signals"]["ocrSerial"] < 0.5
                        and z_ring >= z_orig - 0.15
                    )
                    if z_ring >= z_orig + ring_margin or ring_unlocked_ocr:
                        self._merge_timings(res, res_ring)
                        res = res_ring
                        winning_crop = alt_ring
                        best_z_0_180 = max(best_z_0_180, z_ring)
                    else:
                        self._merge_timings(res_ring, res)

        # V4 alt_crops Quad Rescue (center-card 0.80 & full-card 0.04) on non-ring low-conf/coarse/tiny/fallback
        quad_rescue_meta: dict[str, Any] = {"tried": False, "swapped": False, "source": None}
        alts = alt_crops
        if alts is None and hasattr(crop_pil, "info") and isinstance(crop_pil.info.get("alt_crops"), list):
            alts = crop_pil.info["alt_crops"]
        if (not early_non_card_skip) and alts and not force_phash_only and res["candidates"]:
            sig0 = res["candidates"][0]["signals"]
            prim_z = float(sig0.get("zVisual", 0.0))
            prim_vis = float(sig0.get("visual", 0.0))
            alt_trig_z = float(v2.get("altCropTriggerZBelow", 4.8))
            alt_trig_vis = float(v2.get("altCropTriggerVisBelow", 0.72))
            if (prim_z < alt_trig_z or prim_vis < alt_trig_vis) and float(sig0.get("ocrSerial", 0.0)) == 0.0:
                quad_rescue_meta["tried"] = True
                alt_win_margin = float(v2.get("altCropWinMarginZ", 99.0))
                alt_win_min_z = float(v2.get("altCropWinMinZ", 5.2))
                alt_unlock_name_min = float(v2.get("altCropUnlockOcrNameMin", 0.55))
                alt_unlock_name_max_orig = float(v2.get("altCropUnlockOcrNameMaxOrig", 0.25))
                alt_unlock_name_zdrop = float(v2.get("altCropUnlockOcrMaxZDrop", 1.35))
                alt_unlock_min_z = float(v2.get("altCropUnlockMinZ", 3.5))
                orig0 = res["candidates"][0]
                best_alt_res: dict[str, Any] | None = None
                best_alt_crop: Image.Image | None = None
                best_alt_src: str | None = None
                best_alt_key: tuple[int, float] = (-1, -1e9)
                for alt_img in alts:
                    if not isinstance(alt_img, Image.Image):
                        continue
                    res_alt = self._rank_once(
                        alt_img,
                        top_k=internal_k,
                        use_ocr=use_ocr,
                        force_phash_only=force_phash_only,
                        exclude_pocket=exclude_pocket,
                        return_context=True,
                    )
                    self._merge_timings(res_alt, res)
                    if not res_alt["candidates"]:
                        continue
                    a0 = res_alt["candidates"][0]
                    z_alt = float(a0["signals"].get("zVisual", 0.0))
                    best_z_0_180 = max(best_z_0_180, z_alt)
                    alt_unlocked_ser = (
                        float(a0["signals"].get("ocrSerial", 0.0)) >= 0.75
                        and float(orig0["signals"].get("ocrSerial", 0.0)) < 0.50
                        and z_alt >= prim_z - 0.15
                    )
                    alt_unlocked_name = (
                        alt_unlock_name_min > 0.0
                        and float(a0["signals"].get("ocrName", 0.0)) >= alt_unlock_name_min
                        and float(orig0["signals"].get("ocrName", 0.0)) < alt_unlock_name_max_orig
                        and z_alt >= alt_unlock_min_z
                        and z_alt >= prim_z - alt_unlock_name_zdrop
                    )
                    alt_wins_z = (z_alt >= prim_z + alt_win_margin) and (z_alt >= alt_win_min_z)
                    if alt_wins_z or alt_unlocked_ser or alt_unlocked_name:
                        # Prefer serial unlock > strong z win > name unlock, tie-broken by z_alt
                        prio = 3 if alt_unlocked_ser else (2 if alt_wins_z else 1)
                        key = (prio, z_alt)
                        if key > best_alt_key:
                            best_alt_key = key
                            best_alt_res = res_alt
                            best_alt_crop = alt_img
                            best_alt_src = str(alt_img.info.get("alt_source", "alt"))
                if best_alt_res is not None and best_alt_crop is not None:
                    best_alt_res["timingsMs"] = dict(res["timingsMs"])
                    res = best_alt_res
                    winning_crop = best_alt_crop
                    quad_rescue_meta["swapped"] = True
                    quad_rescue_meta["source"] = best_alt_src

        # Automatic 180-degree flip check using apples-to-apples orientation scoring (0.80*visual + 0.20*phash)
        if (not early_non_card_skip) and allow_180_flip and not force_phash_only and res["candidates"]:
            sig0 = res["candidates"][0]["signals"]
            vis_lim = float(self.config["retrieval"]["try180FlipBelowVisual"])
            ph_lim = float(self.config["retrieval"].get("try180FlipBelowPhash", 0.72))
            tie_lim = float(self.config["retrieval"].get("try180FlipTieMargin", 0.03))
            tie_max_z = float(self.config["retrieval"].get("try180FlipTieMaxZ", 5.2))
            gain_min = float(self.config["retrieval"].get("flipOrientGainMin", 0.045))
            score_gap = (
                (res["candidates"][0]["score"] - res["candidates"][1]["score"])
                if len(res["candidates"]) >= 2
                else 1.0
            )
            orig_inv_cue = has_upside_down_cue(res["ocr"]["rawSerial"]) and not res["ocr"]["rawName"]
            low_conf_no_ocr = (
                sig0["visual"] < vis_lim
                and sig0["phash"] < ph_lim
                and sig0["ocrSerial"] < 0.5
                and sig0["ocrName"] < 0.70
            )
            symmetric_tie_no_ocr = (
                score_gap <= tie_lim
                and sig0["ocrSerial"] == 0.0
                and float(sig0.get("zVisual", 0.0)) < tie_max_z
            )
            if orig_inv_cue or low_conf_no_ocr or symmetric_tie_no_ocr:
                flipped = winning_crop.rotate(180)
                if hasattr(winning_crop, "info") and isinstance(winning_crop.info.get("ocr_crop"), Image.Image):
                    flipped.info["ocr_crop"] = winning_crop.info["ocr_crop"].rotate(180)
                if hasattr(winning_crop, "info") and isinstance(winning_crop.info.get("raw_crop"), Image.Image):
                    flipped.info["raw_crop"] = winning_crop.info["raw_crop"].rotate(180)
                res_flip = self._rank_once(
                    flipped,
                    top_k=internal_k,
                    use_ocr=use_ocr,
                    force_phash_only=force_phash_only,
                    exclude_pocket=exclude_pocket,
                    return_context=True,
                )
                if res_flip["candidates"]:
                    f0 = res_flip["candidates"][0]
                    orig0 = res["candidates"][0]
                    best_z_0_180 = max(best_z_0_180, float(f0["signals"].get("zVisual", 0.0)))
                    flip_inv_cue = has_upside_down_cue(res_flip["ocr"]["rawSerial"]) and not res_flip["ocr"]["rawName"]
                    orient_orig = 0.80 * orig0["signals"]["visual"] + 0.20 * orig0["signals"]["phash"]
                    orient_flip = 0.80 * f0["signals"]["visual"] + 0.20 * f0["signals"]["phash"]
                    unlocked_ocr = (
                        (f0["signals"]["ocrSerial"] >= 0.75 and orig0["signals"]["ocrSerial"] < 0.5)
                        or (f0["signals"]["ocrName"] >= 0.80 and orig0["signals"]["ocrName"] < 0.5)
                    ) and f0["signals"]["visual"] >= orig0["signals"]["visual"] - 0.02
                    upright_ocr_guard = (
                        (orig0["signals"]["ocrName"] >= 0.50 and f0["signals"]["ocrName"] < 0.30)
                        or (orig0["signals"]["ocrSerial"] >= 0.50 and f0["signals"]["ocrSerial"] < 0.30)
                    )
                    strong_orient_win = (
                        (orient_flip >= orient_orig + gain_min)
                        and not (flip_inv_cue and not orig_inv_cue)
                        and not upright_ocr_guard
                    )
                    if strong_orient_win or (unlocked_ocr and not flip_inv_cue):
                        self._merge_timings(res, res_flip)
                        res = res_flip
                        winning_crop = flipped
                    else:
                        self._merge_timings(res_flip, res)

        # Selective 90°/270° orientation rescue (only when low-confidence AND no OCR name/serial)
        if (not early_non_card_skip) and allow_90_flip and not force_phash_only and res["candidates"]:
            sig0 = res["candidates"][0]["signals"]
            ret_cfg = self.config["retrieval"]
            max_z_90 = float(ret_cfg.get("try90FlipMaxZ", 4.2))
            max_ocr_name_90 = float(ret_cfg.get("try90FlipMaxOcrName", 0.35))
            win_margin_90 = float(ret_cfg.get("try90FlipWinMarginZ", 0.80))
            if (
                best_z_0_180 < max_z_90
                and sig0["ocrSerial"] == 0.0
                and sig0["ocrName"] < max_ocr_name_90
            ):
                best_side_res: dict[str, Any] | None = None
                best_side_crop: Image.Image | None = None
                best_side_z = -1e9
                for deg in (90, 270):
                    rot_crop = winning_crop.rotate(deg, expand=True)
                    if hasattr(winning_crop, "info") and isinstance(winning_crop.info.get("ocr_crop"), Image.Image):
                        rot_crop.info["ocr_crop"] = winning_crop.info["ocr_crop"].rotate(deg, expand=True)
                    if hasattr(winning_crop, "info") and isinstance(winning_crop.info.get("raw_crop"), Image.Image):
                        rot_crop.info["raw_crop"] = winning_crop.info["raw_crop"].rotate(deg, expand=True)
                    res_rot = self._rank_once(
                        rot_crop,
                        top_k=internal_k,
                        use_ocr=use_ocr,
                        force_phash_only=force_phash_only,
                        exclude_pocket=exclude_pocket,
                        return_context=True,
                    )
                    self._merge_timings(res_rot, res)
                    if res_rot["candidates"]:
                        z_r = float(res_rot["candidates"][0]["signals"].get("zVisual", 0.0))
                        if z_r > best_side_z:
                            best_side_z = z_r
                            best_side_res = res_rot
                            best_side_crop = rot_crop
                if best_side_res is not None and best_side_crop is not None and best_side_z >= best_z_0_180 + win_margin_90:
                    best_side_res["timingsMs"] = dict(res["timingsMs"])
                    res = best_side_res
                    winning_crop = best_side_crop

        rank_ctx = res.pop("_ctx", None)

        # V4 Smart-Gated Neural Collector Number CRNN (CardCorpus INT8 ONNX)
        nr_enabled = bool(nr_cfg.get("enabled", True)) and bool(use_number_reader)
        nr_grid = str(nr_cfg.get("grid", "balanced"))
        nr_trig_gap = float(nr_cfg.get("triggerScoreGap", 0.12))
        nr_trig_vis = float(nr_cfg.get("triggerVisualBelow", 0.80))
        nr_votes_gate = int(nr_cfg.get("votesGate", 5))
        nr_numfit_gate = float(nr_cfg.get("numfitGate", -6.5))
        nr_numfit_scale = max(1e-4, float(nr_cfg.get("numfitScale", 5.0)))
        nr_abstain_votes = int(nr_cfg.get("abstainVotes", 10))
        nr_abstain_margin = float(nr_cfg.get("abstainMargin", 0.8))
        nr_abstain_top1_gap = float(nr_cfg.get("abstainTop1Gap", 2.5))
        nr_fit_same_species = bool(nr_cfg.get("fitSameSpeciesOnly", True))
        nr_fit_vis_gap = float(nr_cfg.get("fitVisualGap", 0.06))
        nr_fit_vis_gap_reprint = float(nr_cfg.get("fitVisualGapReprint", nr_fit_vis_gap))
        nr_fit_weight = float(nr_cfg.get("fitWeight", 0.12))
        nr_free_weight = float(nr_cfg.get("freeWeight", 0.18))
        nr_free_vis_gap = float(nr_cfg.get("freeVisualGap", 0.22))

        nr_meta: dict[str, Any] = {
            "ran": False,
            "grid": nr_grid,
            "freeRead": None,
            "appliedFit": False,
            "appliedFree": False,
            "bestLl": None,
            "margin": None,
            "reusedCompactStrips": 0,
        }

        # Early non-card reject: skip CRNN, Verifier, Foil Tie-Breaker, and Marks cleanly
        pre_verdict = classify_card_verdict(
            res,
            use_dinov2=(not force_phash_only),
            is_card_back=detect_card_back_heuristic(winning_crop),
        )
        if pre_verdict["status"] == "not_a_card":
            res["candidates"] = (res.get("candidates") or [])[: max(1, k)]
            res["numberReader"] = nr_meta
            res["fastPath"] = {
                "enabled": False,
                "skippedOcr": bool(res.get("fastPathVisualSkip", False)),
                "nonCardSkip": True,
                "nrGrid": None,
            }
            res["quadRescue"] = quad_rescue_meta
            res["verifier"] = {"ran": False, "mode": None, "weight": 0.0, "countOk": 0}
            res["foil"] = {"ran": False, "applied": False, "predictedFinish": "uncertain", "confidence": 0.0}
            res["marks"] = {
                "checked": False,
                "firstEdition": False,
                "editionStampScore": 0.0,
                "editionStampRegion": None,
                "ecardReading": None,
                "ecardReverseScore": 0.0,
                "ecardBottom": 0.0,
                "ecardLeft": 0.0,
            }
            res["relatedSiblings"] = []
            res["cardVerdict"] = pre_verdict
            return res
        cands = res.get("candidates") or []
        if nr_enabled and use_ocr and not force_phash_only and len(cands) >= 2:
            c0 = cands[0]
            c1 = cands[1]
            vis0 = float(c0["signals"].get("visual", 0.0))
            clear_ocr_top = (
                float(c0["signals"].get("ocrSerial", 0.0)) >= 0.95
                and float(c1["signals"].get("ocrSerial", 0.0)) < 0.50
            )
            nr_targets = cands[:nr_max_cands]
            should_run_nr = (not clear_ocr_top) and (
                bool(res.get("lookAlikeWarning"))
                or (float(c0["score"]) - float(c1["score"])) <= nr_trig_gap
                or vis0 < nr_trig_vis
                or self._has_same_species_pair(nr_targets)
            )
            if should_run_nr:
                try:
                    reader = get_number_reader()
                except Exception:
                    reader = None
                if reader is not None:
                    t_nr0 = time.perf_counter()
                    try:
                        nr_res = read_card_number_and_fit(winning_crop, candidates=nr_targets, grid=nr_grid)
                    except Exception:
                        nr_res = {"ok": False, "freeRead": None, "fit": {}}
                    nr_ms = (time.perf_counter() - t_nr0) * 1000.0
                    res["timingsMs"]["numberReader"] = round(nr_ms, 2)
                    res["timingsMs"]["total"] = round(float(res["timingsMs"].get("total", 0.0)) + nr_ms, 2)

                    if nr_res.get("ok"):
                        old_top1_id = c0["id"]
                        free_read = nr_res.get("freeRead")
                        fit_map = nr_res.get("fit") or {}
                        nr_meta["ran"] = True
                        nr_meta["freeRead"] = free_read
                        nr_meta["reusedCompactStrips"] = int(nr_res.get("reusedCompactStrips") or 0)
                        votes = int(free_read.get("votes", 0)) if isinstance(free_read, dict) else 0

                        # Free-read shortlist rescue + crnnFree boost (guarded by votesGate & freeVisualGap)
                        if nr_free_weight > 0.0 and votes >= nr_votes_gate:
                            ocr_free = self._normalize_free_read(free_read)
                            if ocr_free and ocr_free.get("normalizedSerial"):
                                max_vis = float(rank_ctx["max_vis"]) if rank_ctx else vis0
                                free_floor = max_vis - nr_free_vis_gap
                                if rank_ctx is not None:
                                    present_ids = {c["id"] for c in cands}
                                    for ridx in self._get_ocr_rescue_indices(ocr_free, exclude_pocket=exclude_pocket):
                                        rcid = self.meta[ridx][0]
                                        if rcid in present_ids:
                                            continue
                                        if float(rank_ctx["visual_scores"][ridx]) >= free_floor:
                                            cands.append(self._build_candidate_from_ctx(ridx, rank_ctx))
                                            present_ids.add(rcid)
                                free_hit_any = False
                                for c in cands:
                                    if float(c["signals"].get("visual", 0.0)) < free_floor:
                                        continue
                                    f_sc = float(score_ocr_serial(ocr_free, c["localId"], c["setId"], c["setOfficial"]))
                                    if f_sc > 0.0:
                                        c["signals"]["crnnFree"] = round(f_sc, 5)
                                        c["score"] = round((1.0 - nr_free_weight) * float(c["score"]) + nr_free_weight * f_sc, 5)
                                        free_hit_any = True
                                    else:
                                        c["signals"]["crnnFree"] = 0.0
                                        c["score"] = round((1.0 - nr_free_weight) * float(c["score"]), 5)
                                if free_hit_any:
                                    nr_meta["appliedFree"] = True
                                    cands.sort(key=lambda x: x["score"], reverse=True)
                                    nr_targets = cands[:nr_max_cands]
                                else:
                                    # Revert free-weight scaling if zero candidates matched
                                    for c in cands:
                                        if "crnnFree" in c["signals"]:
                                            c["score"] = round(float(c["score"]) / max(1e-6, 1.0 - nr_free_weight), 5)
                                            del c["signals"]["crnnFree"]

                        # Constrained CTC fit() fusion (strictly same-species + visual-gated + abstain-guarded)
                        if nr_fit_weight > 0.0 and len(fit_map) >= 2:
                            top_c = cands[0]
                            top_base = base_pokemon_name(top_c.get("name", ""))
                            top_vis = float(top_c["signals"].get("visual", 0.0))
                            fit_slots: list[tuple[int, dict[str, Any]]] = []
                            for si, c in enumerate(nr_targets):
                                if c["id"] not in fit_map:
                                    continue
                                try:
                                    ll_chk = float(fit_map[c["id"]])
                                except (TypeError, ValueError):
                                    continue
                                if not math.isfinite(ll_chk):
                                    continue
                                if nr_fit_same_species and (not top_base or base_pokemon_name(c.get("name", "")) != top_base):
                                    continue
                                if si > 0 and (top_vis - float(c["signals"].get("visual", 0.0))) > nr_fit_vis_gap:
                                    continue
                                fit_slots.append((si, c))
                            if nr_fit_vis_gap_reprint > nr_fit_vis_gap and top_base and votes >= max(5, nr_votes_gate):
                                wider_slots: list[tuple[int, dict[str, Any]]] = []
                                for si, c in enumerate(nr_targets):
                                    if c["id"] not in fit_map:
                                        continue
                                    try:
                                        ll_chk = float(fit_map[c["id"]])
                                    except (TypeError, ValueError):
                                        continue
                                    if not math.isfinite(ll_chk):
                                        continue
                                    if base_pokemon_name(c.get("name", "")) != top_base:
                                        continue
                                    if si > 0 and (top_vis - float(c["signals"].get("visual", 0.0))) > nr_fit_vis_gap_reprint:
                                        continue
                                    wider_slots.append((si, c))
                                if len(wider_slots) >= 2 and wider_slots[0][0] == 0 and len(wider_slots) > len(fit_slots):
                                    wider_vals = sorted((float(fit_map[c["id"]]) for _, c in wider_slots), reverse=True)
                                    if wider_vals[0] >= nr_numfit_gate and (wider_vals[0] - wider_vals[1]) >= 2.0:
                                        fit_slots = wider_slots
                            if len(fit_slots) >= 2 and fit_slots[0][0] == 0:
                                fit_vals = sorted((float(fit_map[c["id"]]) for _, c in fit_slots), reverse=True)
                                best_ll = fit_vals[0]
                                second_ll = fit_vals[1]
                                margin = best_ll - second_ll
                                top1_ll = float(fit_map[fit_slots[0][1]["id"]])
                                top1_rejected = (nr_abstain_top1_gap > 0.0) and ((best_ll - top1_ll) >= nr_abstain_top1_gap)
                                nr_meta["bestLl"] = round(best_ll, 3)
                                nr_meta["margin"] = round(margin, 3)
                                abstain = (votes < nr_abstain_votes) and (margin < nr_abstain_margin) and (not top1_rejected)
                                if best_ll >= nr_numfit_gate and not abstain:
                                    fit_slot_indices = [si for si, _ in fit_slots]
                                    fit_cands = [c for _, c in fit_slots]
                                    for c in fit_cands:
                                        ll_i = float(fit_map[c["id"]])
                                        cf = math.exp(max(-20.0, min(0.0, (ll_i - best_ll) / nr_numfit_scale)))
                                        c["signals"]["crnnFit"] = round(cf, 5)
                                        c["score"] = round((1.0 - nr_fit_weight) * float(c["score"]) + nr_fit_weight * cf, 5)
                                    fit_cands.sort(key=lambda x: x["score"], reverse=True)
                                    for si, updated_c in zip(fit_slot_indices, fit_cands):
                                        cands[si] = updated_c
                                    res["candidates"] = cands
                                    nr_meta["appliedFit"] = True

                        if nr_meta["appliedFree"] and not nr_meta["appliedFit"]:
                            res["candidates"] = cands

                        if (nr_meta["appliedFit"] or nr_meta["appliedFree"]) and res["candidates"][0]["id"] != old_top1_id:
                            la_warn, la_reason = self._compute_look_alike(
                                res["candidates"], res.get("ocr") or {}, force_phash_only=force_phash_only
                            )
                            if la_warn:
                                res["lookAlikeWarning"] = True
                                res["lookAlikeReason"] = la_reason

        res["numberReader"] = nr_meta
        res["quadRescue"] = quad_rescue_meta

        # Two-Mode Glare-Masked Visual Verifier:
        #   Mode A: Same-Species Reprint (sameArtworkMode=True, 160x224, maxShift=3, runs EVEN when vis0 >= 0.78!)
        #   Mode B: General V3 Top-5 glare-masked verifier (sameArtworkMode=False, vis0 < 0.78)
        ver_enabled = bool(ver_cfg.get("enabled", True)) and bool(use_verifier)
        ver_weight = float(ver_cfg.get("weight", 0.24))
        ver_max_prints = max(2, int(ver_cfg.get("maxPrints", 5)))
        ver_max_vis = float(ver_cfg.get("maxVisualToRun", 0.78))
        ver_gap = float(ver_cfg.get("triggerScoreGap", 0.10))
        ver_vis_below = float(ver_cfg.get("triggerVisualBelow", 0.72))
        ver_clear_ocr1 = float(ver_cfg.get("clearOcrSerialTop1", 0.95))
        ver_clear_ocr2 = float(ver_cfg.get("clearOcrSerialTop2Below", 0.50))
        ver_min_ok = max(2, int(ver_cfg.get("minOkCandidates", 2)))

        sa_enabled = bool(ver_cfg.get("sameArtworkEnabled", True))
        sa_min_sibs = max(2, int(ver_cfg.get("sameArtworkMinSiblings", 2)))
        sa_max_prints = max(2, int(ver_cfg.get("sameArtworkMaxPrints", 5)))
        sa_score_gap = float(ver_cfg.get("sameArtworkScoreGap", 0.05))
        sa_vis_gap = float(ver_cfg.get("sameArtworkVisualGap", 0.06))
        sa_min_margin = float(ver_cfg.get("sameArtworkMinMargin", 0.12))
        sa_fallback_gen = bool(ver_cfg.get("sameArtworkFallbackGeneral", True))
        sa_crnn_sep = float(ver_cfg.get("sameArtworkCrnnFitSep", 0.35))
        sa_weight = float(ver_cfg.get("sameArtworkWeight", 0.24))
        sa_pool_size = max(2, int(ver_cfg.get("sameArtworkPoolSize", 6)))

        verifier_meta: dict[str, Any] = {"ran": False, "mode": None, "weight": 0.0, "countOk": 0}
        cands = res.get("candidates") or []
        if ver_enabled and not force_phash_only and len(cands) >= 2:
            c0 = cands[0]
            c1 = cands[1]
            vis0 = float(c0["signals"].get("visual", 0.0))
            base0 = base_pokemon_name(c0.get("name", ""))
            win_rgb = winning_crop.convert("RGB")
            if win_rgb.size != (CANONICAL_W, CANONICAL_H):
                win_ver_query = win_rgb.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
            else:
                win_ver_query = win_rgb
            if hasattr(winning_crop, "info") and isinstance(winning_crop.info.get("ocr_crop"), Image.Image):
                win_ver_query.info["ocr_crop"] = winning_crop.info["ocr_crop"]
            raw_ver_query = (
                winning_crop.info["raw_crop"]
                if hasattr(winning_crop, "info") and isinstance(winning_crop.info.get("raw_crop"), Image.Image)
                else win_ver_query
            )

            # Build same-species sibling slots strictly within cands[:sa_pool_size]
            sibling_slots: list[tuple[int, dict[str, Any]]] = []
            if sa_enabled and base0 and sa_weight > 0.0:
                for slot_i, cand in enumerate(cands[:sa_pool_size]):
                    if base_pokemon_name(cand.get("name", "")) != base0:
                        continue
                    s_diff = float(c0["score"]) - float(cand["score"])
                    v_diff = vis0 - float(cand["signals"].get("visual", 0.0))
                    if slot_i == 0 or s_diff <= sa_score_gap or v_diff <= sa_vis_gap:
                        sibling_slots.append((slot_i, cand))

            has_classic_reprint = any(
                str(cand.get("setId") or "").lower() in _CLASSIC_REPRINT_SETS
                for _, cand in sibling_slots
            )
            sa_clear_ocr = False
            sa_clear_crnn = False
            if len(sibling_slots) >= sa_min_sibs and not has_classic_reprint:
                s0 = sibling_slots[0][1]
                s1 = sibling_slots[1][1]
                sa_clear_ocr = (
                    (float(s0["signals"].get("ocrSerial", 0.0)) >= ver_clear_ocr1 and float(s1["signals"].get("ocrSerial", 0.0)) < ver_clear_ocr2)
                    or (float(s0["signals"].get("crnnFree", 0.0)) >= 0.95 and float(s1["signals"].get("crnnFree", 0.0)) < 0.50)
                )
                sa_clear_crnn = bool(
                    nr_meta["appliedFit"]
                    and (float(s0["signals"].get("crnnFit", 0.0)) - float(s1["signals"].get("crnnFit", 0.0))) >= sa_crnn_sep
                )

            run_same_art = (
                sa_enabled
                and len(sibling_slots) >= sa_min_sibs
                and sa_weight > 0.0
                and (not sa_clear_ocr)
                and (not sa_clear_crnn)
            )
            applied_same_art = False
            if run_same_art:
                t_ver0 = time.perf_counter()
                active_slots = sibling_slots[:sa_max_prints]
                slot_indices = [si for si, _ in active_slots]
                ver_targets = [c for _, c in active_slots]
                try:
                    ver_results = verify_candidates(
                        win_ver_query,
                        ver_targets,
                        ref_loader=verifier_ref_loader,
                        config={"maxPrints": sa_max_prints, "sameArtworkMode": True},
                        raw_query_pil=raw_ver_query,
                    )
                except Exception:
                    ver_results = []
                ver_ms = (time.perf_counter() - t_ver0) * 1000.0
                res["timingsMs"]["verify"] = round(float(res["timingsMs"].get("verify", 0.0)) + ver_ms, 2)
                res["timingsMs"]["total"] = round(float(res["timingsMs"].get("total", 0.0)) + ver_ms, 2)

                ok_list = [v for v in ver_results if v.get("ok")]
                count_ok = len(ok_list)
                verifier_meta = {"ran": True, "mode": "same-artwork", "weight": 0.0, "countOk": count_ok}
                if count_ok >= ver_min_ok:
                    ver_by_id = {v["id"]: v for v in ver_results}
                    if ver_by_id.get(ver_targets[0]["id"], {}).get("ok") and ver_by_id.get(ver_targets[1]["id"], {}).get("ok"):
                        ok_scores = sorted((float(v["score"]) for v in ok_list), reverse=True)
                        ver_margin = ok_scores[0] - ok_scores[1]
                        verifier_meta["margin"] = round(ver_margin, 4)
                        if ver_margin >= sa_min_margin:
                            old_top1_id = cands[0]["id"]
                            mean_ok = sum(ok_scores) / count_ok
                            max_non_classic_ser = (
                                max(
                                    (
                                        float(c["signals"].get("ocrSerial", 0.0))
                                        for c in ver_targets
                                        if str(c.get("setId") or "").lower() not in _CLASSIC_REPRINT_SETS
                                    ),
                                    default=0.0,
                                )
                                if has_classic_reprint
                                else 0.0
                            )
                            max_non_classic_free = (
                                max(
                                    (
                                        float(c["signals"].get("crnnFree", 0.0))
                                        for c in ver_targets
                                        if str(c.get("setId") or "").lower() not in _CLASSIC_REPRINT_SETS
                                    ),
                                    default=0.0,
                                )
                                if has_classic_reprint
                                else 0.0
                            )
                            w_os_eff = float(rank_ctx["w_os"]) if rank_ctx is not None else 0.20
                            for c in ver_targets:
                                base_sc = float(c["score"])
                                if has_classic_reprint and str(c.get("setId") or "").lower() in _CLASSIC_REPRINT_SETS:
                                    if max_non_classic_ser >= 0.75 and float(c["signals"].get("ocrSerial", 0.0)) < 0.50:
                                        if rank_ctx is not None:
                                            vg = max(0.0, float(rank_ctx["max_vis"]) - float(c["signals"].get("visual", 0.0)))
                                            og = (
                                                1.0
                                                if vg <= float(rank_ctx["full_gap"])
                                                else max(
                                                    float(rank_ctx["min_gate"]),
                                                    1.0 - (vg - float(rank_ctx["full_gap"])) / max(1e-6, float(rank_ctx["decay_span"])),
                                                )
                                            )
                                        else:
                                            og = 1.0
                                        ser_comp = og * w_os_eff * max_non_classic_ser
                                        if nr_meta["appliedFree"]:
                                            ser_comp *= 1.0 - nr_free_weight
                                        base_sc = min(1.0, base_sc + ser_comp)
                                    if nr_meta["appliedFree"] and max_non_classic_free >= 0.75 and float(c["signals"].get("crnnFree", 0.0)) < 0.50:
                                        base_sc = min(1.0, base_sc + nr_free_weight * max_non_classic_free)
                                vr = ver_by_id.get(c["id"])
                                if vr and vr.get("ok"):
                                    v_sc = float(vr["score"])
                                    c["signals"]["verifier"] = round(v_sc, 5)
                                    c["score"] = round((1.0 - sa_weight) * base_sc + sa_weight * v_sc, 5)
                                elif vr is not None:
                                    c["score"] = round((1.0 - sa_weight) * base_sc + sa_weight * mean_ok, 5)
                            ver_targets.sort(key=lambda x: x["score"], reverse=True)
                            for si, updated_c in zip(slot_indices, ver_targets):
                                cands[si] = updated_c
                            res["candidates"] = cands
                            verifier_meta["weight"] = sa_weight
                            applied_same_art = True

                            new_c0 = res["candidates"][0]
                            if new_c0["id"] != old_top1_id:
                                was_warned = bool(res.get("lookAlikeWarning"))
                                la_warn, la_reason = self._compute_look_alike(
                                    res["candidates"],
                                    res.get("ocr") or {},
                                    force_phash_only=force_phash_only,
                                )
                                if la_warn:
                                    res["lookAlikeWarning"] = True
                                    res["lookAlikeReason"] = la_reason
                                elif was_warned:
                                    new_c1 = res["candidates"][1]
                                    res["lookAlikeWarning"] = True
                                    res["lookAlikeReason"] = (
                                        f"Close candidates refined by visual verifier "
                                        f"({new_c0['name']} {new_c0['setName']} #{new_c0['localId']} vs "
                                        f"{new_c1['name']} {new_c1['setName']} #{new_c1['localId']}). "
                                        f"Verify set symbol & card number."
                                    )

            c0 = res["candidates"][0]
            c1 = res["candidates"][1]
            vis0 = float(c0["signals"].get("visual", 0.0))
            gen_clear_ocr = (
                (float(c0["signals"].get("ocrSerial", 0.0)) >= ver_clear_ocr1 and float(c1["signals"].get("ocrSerial", 0.0)) < ver_clear_ocr2)
                or (float(c0["signals"].get("crnnFree", 0.0)) >= 0.95 and float(c1["signals"].get("crnnFree", 0.0)) < 0.50)
            )
            gen_clear_crnn = bool(
                nr_meta["appliedFit"]
                and (float(c0["signals"].get("crnnFit", 0.0)) - float(c1["signals"].get("crnnFit", 0.0))) >= sa_crnn_sep
            )
            run_general = (
                (not applied_same_art)
                and ((not run_same_art) or sa_fallback_gen)
                and ver_weight > 0.0
                and (not gen_clear_ocr)
                and (not gen_clear_crnn)
                and (vis0 < ver_max_vis)
                and (
                    ((float(c0["score"]) - float(c1["score"])) <= ver_gap)
                    or bool(res.get("lookAlikeWarning"))
                    or (vis0 < ver_vis_below)
                )
            )
            if run_general:
                t_ver0 = time.perf_counter()
                slot_indices = list(range(min(ver_max_prints, len(cands))))
                ver_targets = [cands[si] for si in slot_indices]
                try:
                    ver_results = verify_candidates(
                        win_ver_query,
                        ver_targets,
                        ref_loader=verifier_ref_loader,
                        config={"maxPrints": ver_max_prints, "sameArtworkMode": False},
                        raw_query_pil=raw_ver_query,
                    )
                except Exception:
                    ver_results = []
                ver_ms = (time.perf_counter() - t_ver0) * 1000.0
                res["timingsMs"]["verify"] = round(float(res["timingsMs"].get("verify", 0.0)) + ver_ms, 2)
                res["timingsMs"]["total"] = round(float(res["timingsMs"].get("total", 0.0)) + ver_ms, 2)

                count_ok = sum(1 for v in ver_results if v.get("ok"))
                verifier_meta = {"ran": True, "mode": "general", "weight": 0.0, "countOk": count_ok}

                if count_ok >= ver_min_ok:
                    ver_by_id = {v["id"]: v for v in ver_results}
                    if ver_by_id.get(ver_targets[0]["id"], {}).get("ok") and ver_by_id.get(ver_targets[1]["id"], {}).get("ok"):
                        old_top1_id = cands[0]["id"]
                        ok_scores = [float(v["score"]) for v in ver_results if v.get("ok")]
                        mean_ok = sum(ok_scores) / len(ok_scores)
                        for c in ver_targets:
                            vr = ver_by_id.get(c["id"])
                            if vr and vr.get("ok"):
                                v_sc = float(vr["score"])
                                c["signals"]["verifier"] = round(v_sc, 5)
                                c["score"] = round((1.0 - ver_weight) * float(c["score"]) + ver_weight * v_sc, 5)
                            elif vr is not None:
                                c["score"] = round((1.0 - ver_weight) * float(c["score"]) + ver_weight * mean_ok, 5)

                        ver_targets.sort(key=lambda x: x["score"], reverse=True)
                        for si, updated_c in zip(slot_indices, ver_targets):
                            cands[si] = updated_c
                        res["candidates"] = cands
                        verifier_meta["weight"] = ver_weight

                        new_c0 = res["candidates"][0]
                        if new_c0["id"] != old_top1_id:
                            was_warned = bool(res.get("lookAlikeWarning"))
                            la_warn, la_reason = self._compute_look_alike(
                                res["candidates"],
                                res.get("ocr") or {},
                                force_phash_only=force_phash_only,
                            )
                            if la_warn:
                                res["lookAlikeWarning"] = True
                                res["lookAlikeReason"] = la_reason
                            elif was_warned:
                                new_c1 = res["candidates"][1]
                                res["lookAlikeWarning"] = True
                                res["lookAlikeReason"] = (
                                    f"Close candidates refined by visual verifier "
                                    f"({new_c0['name']} {new_c0['setName']} #{new_c0['localId']} vs "
                                    f"{new_c1['name']} {new_c1['setName']} #{new_c1['localId']}). "
                                    f"Verify set symbol & card number."
                                )

        res["verifier"] = verifier_meta

        # V6 Bounded Foil/Finish Tie-Breaker (0.0 ms skip unless close same-artwork/species tie differs in NORMAL-only vs HOLOFOIL-only mask)
        foil_cfg = self.config.get("foilTieBreaker", {})
        foil_enabled = bool(foil_cfg.get("enabled", True)) and bool(use_foil)
        foil_weight = float(foil_cfg.get("weight", 0.035))
        foil_max_cands = max(2, int(foil_cfg.get("maxCandidates", 5)))
        foil_score_gap = float(foil_cfg.get("scoreGap", 0.035))
        foil_vis_gap = float(foil_cfg.get("visualGap", 0.045))
        foil_sa_cos = float(foil_cfg.get("sameArtworkCosine", 0.78))
        foil_min_conf = float(foil_cfg.get("minConfidence", 0.25))
        foil_same_species = bool(foil_cfg.get("sameSpeciesOnly", True))
        foil_clear_ocr1 = float(foil_cfg.get("clearOcrSerialTop1", 0.95))
        foil_clear_ocr2 = float(foil_cfg.get("clearOcrSerialTop2Below", 0.50))
        foil_clear_crnn_sep = float(foil_cfg.get("clearCrnnFitSep", 0.35))

        foil_meta: dict[str, Any] = {
            "ran": False,
            "applied": False,
            "predictedFinish": "uncertain",
            "confidence": 0.0,
        }
        cands = res.get("candidates") or []
        if foil_enabled and foil_weight > 0.0 and not force_phash_only and len(cands) >= 2:
            c0 = cands[0]
            vis0 = float(c0["signals"].get("visual", 0.0))
            score0 = float(c0["score"])
            base0 = base_pokemon_name(c0.get("name", ""))
            idx0 = self._id_to_idx.get(c0["id"])
            foil_slots: list[tuple[int, dict[str, Any]]] = []
            for slot_i, cand in enumerate(cands[:foil_max_cands]):
                if slot_i == 0:
                    foil_slots.append((slot_i, cand))
                    continue
                if foil_same_species and (not base0 or base_pokemon_name(cand.get("name", "")) != base0):
                    continue
                if (score0 - float(cand["score"])) > foil_score_gap or (vis0 - float(cand["signals"].get("visual", 0.0))) > foil_vis_gap:
                    continue
                if foil_sa_cos > 0.0 and idx0 is not None:
                    idx_j = self._id_to_idx.get(cand["id"])
                    if idx_j is not None:
                        emb_cos = float(self.embeddings_f32[idx0] @ self.embeddings_f32[idx_j])
                        if emb_cos < foil_sa_cos:
                            continue
                foil_slots.append((slot_i, cand))

            if len(foil_slots) >= 2:
                f0 = foil_slots[0][1]
                f1 = foil_slots[1][1]
                foil_clear_ocr = (
                    (float(f0["signals"].get("ocrSerial", 0.0)) >= foil_clear_ocr1 and float(f1["signals"].get("ocrSerial", 0.0)) < foil_clear_ocr2)
                    or (float(f0["signals"].get("crnnFree", 0.0)) >= 0.95 and float(f1["signals"].get("crnnFree", 0.0)) < 0.50)
                )
                foil_clear_crnn = bool(
                    nr_meta["appliedFit"]
                    and (float(f0["signals"].get("crnnFit", 0.0)) - float(f1["signals"].get("crnnFit", 0.0))) >= foil_clear_crnn_sep
                )
                has_normal_only = any(
                    ((int(c.get("finishMask", 0)) & FINISH_NORMAL) != 0)
                    and ((int(c.get("finishMask", 0)) & (FINISH_HOLOFOIL | FINISH_REVERSE_HOLOFOIL | FINISH_FULL_ART_OR_ULTRA)) == 0)
                    for _, c in foil_slots
                )
                has_holo_only = any(
                    ((int(c.get("finishMask", 0)) & (FINISH_HOLOFOIL | FINISH_FULL_ART_OR_ULTRA)) != 0)
                    and ((int(c.get("finishMask", 0)) & FINISH_NORMAL) == 0)
                    for _, c in foil_slots
                )
                if (not foil_clear_ocr) and (not foil_clear_crnn) and has_normal_only and has_holo_only:
                    raw_foil_src = (
                        winning_crop.info["raw_crop"]
                        if hasattr(winning_crop, "info") and isinstance(winning_crop.info.get("raw_crop"), Image.Image)
                        else winning_crop
                    )
                    t_f0 = time.perf_counter()
                    try:
                        foil_res = classify_foil(raw_foil_src)
                    except Exception:
                        foil_res = None
                    foil_ms = (time.perf_counter() - t_f0) * 1000.0
                    res["timingsMs"]["foil"] = round(foil_ms, 2)
                    res["timingsMs"]["total"] = round(float(res["timingsMs"].get("total", 0.0)) + foil_ms, 2)

                    if isinstance(foil_res, dict):
                        pred_f = str(foil_res.get("predictedFinish") or "uncertain")
                        conf_f = float(foil_res.get("confidence") or 0.0)
                        foil_meta = {
                            "ran": True,
                            "applied": False,
                            "predictedFinish": pred_f,
                            "confidence": round(conf_f, 4),
                            "isHoloLikelihood": round(float(foil_res.get("isHoloLikelihood") or 0.0), 4),
                            "isReverseLikelihood": round(float(foil_res.get("isReverseLikelihood") or 0.0), 4),
                            "goldMetallicScore": round(float(foil_res.get("goldMetallicScore") or 0.0), 4),
                            "silverMetallicScore": round(float(foil_res.get("silverMetallicScore") or 0.0), 4),
                            "glareFraction": round(float(foil_res.get("glareFraction") or 0.0), 4),
                        }
                        if pred_f != "uncertain" and conf_f >= foil_min_conf:
                            compats = [
                                score_finish_compatibility(foil_res, int(c.get("finishMask", 0)))
                                for _, c in foil_slots
                            ]
                            if max(compats) - min(compats) > 1e-6:
                                old_top1_id = cands[0]["id"]
                                slot_indices = [si for si, _ in foil_slots]
                                foil_cands = [c for _, c in foil_slots]
                                for c, compat_v in zip(foil_cands, compats):
                                    c["signals"]["foilCompat"] = round(float(compat_v), 5)
                                    new_sc = max(0.0, min(1.0, float(c["score"]) + foil_weight * float(compat_v)))
                                    c["score"] = round(new_sc, 5)
                                foil_cands.sort(key=lambda x: x["score"], reverse=True)
                                for si, updated_c in zip(slot_indices, foil_cands):
                                    cands[si] = updated_c
                                res["candidates"] = cands
                                foil_meta["applied"] = True

                                new_c0 = res["candidates"][0]
                                if new_c0["id"] != old_top1_id:
                                    was_warned = bool(res.get("lookAlikeWarning"))
                                    la_warn, la_reason = self._compute_look_alike(
                                        res["candidates"],
                                        res.get("ocr") or {},
                                        force_phash_only=force_phash_only,
                                    )
                                    if la_warn:
                                        res["lookAlikeWarning"] = True
                                        res["lookAlikeReason"] = la_reason
                                    elif was_warned:
                                        new_c1 = res["candidates"][1]
                                        res["lookAlikeWarning"] = True
                                        res["lookAlikeReason"] = (
                                            f"Close finish variants refined by foil detector ({pred_f}: "
                                            f"{new_c0['name']} {new_c0['setName']} #{new_c0['localId']} vs "
                                            f"{new_c1['name']} {new_c1['setName']} #{new_c1['localId']}). "
                                            f"Verify finish & card number."
                                        )

        res["foil"] = foil_meta

        # Retain lightweight Top-60 shortlist (with any CRNN/verifier updates synced) before slicing to top_k
        raw_shortlist = res.pop("_shortlist", None) or []
        merged_shortlist: list[dict[str, Any]] = []
        seen_sl: set[str] = set()
        for c in res["candidates"]:
            cid = c["id"]
            if cid in seen_sl:
                continue
            seen_sl.add(cid)
            merged_shortlist.append({**c, "signals": dict(c.get("signals") or {})})
        for c in raw_shortlist:
            if len(merged_shortlist) >= 60:
                break
            cid = c["id"]
            if cid in seen_sl:
                continue
            seen_sl.add(cid)
            merged_shortlist.append({**c, "signals": dict(c.get("signals") or {})})
        res["_shortlist"] = merged_shortlist[:60]

        # Final slice to requested top_k before marks detection
        res["candidates"] = res["candidates"][: max(1, k)]

        # Vintage Marks (0.0 ms skip on modern sets; WOTC 1st Ed & e-Card reverse strips)
        if use_marks and res["candidates"]:
            t_m0 = time.perf_counter()
            try:
                marks_res = detect_card_marks(winning_crop, res["candidates"][0])
            except Exception:
                marks_res = {
                    "checked": False,
                    "firstEdition": False,
                    "editionStampScore": 0.0,
                    "editionStampRegion": None,
                    "ecardReading": None,
                    "ecardReverseScore": 0.0,
                    "ecardBottom": 0.0,
                    "ecardLeft": 0.0,
                }
            marks_ms = (time.perf_counter() - t_m0) * 1000.0
            if marks_res.get("checked"):
                res["timingsMs"]["marks"] = round(marks_ms, 2)
                res["timingsMs"]["total"] = round(float(res["timingsMs"].get("total", 0.0)) + marks_ms, 2)
            res["marks"] = marks_res
        else:
            res["marks"] = {
                "checked": False,
                "firstEdition": False,
                "editionStampScore": 0.0,
                "editionStampRegion": None,
                "ecardReading": None,
                "ecardReverseScore": 0.0,
                "ecardBottom": 0.0,
                "ecardLeft": 0.0,
            }

        top_mask = int(res["candidates"][0].get("finishMask", 0)) if res["candidates"] else 0
        res["suggestedFinish"] = compute_suggested_finish(res.get("marks"), top_mask, res.get("foil"))

        # V5 Contextual Sibling Surfacing (never modifies Top-1; replaces weak unrelated slots 1..top_k-1)
        self.inject_contextual_siblings(
            res,
            top_k=k,
            rank_ctx=rank_ctx,
            include_pocket=not exclude_pocket,
        )
        res["cardVerdict"] = classify_card_verdict(
            res,
            use_dinov2=(not force_phash_only),
            is_card_back=False,
        )
        return res

    def inject_contextual_siblings(
        self,
        scan_result: dict[str, Any],
        top_k: int | None = None,
        rank_ctx: dict[str, Any] | None = None,
        include_pocket: bool | None = None,
    ) -> dict[str, Any]:
        """Surface same-species/reprint siblings in `relatedSiblings` (Top-6) and weak slots `candidates[1..top_k-1]`.

        Invariants (100% dual-parity with docs/js/scanner-engine.js `injectContextualSiblings`):
        - NEVER changes `candidates[0]` (Top-1) or its score/fields (only adds `matchContext: "top"`).
        - NEVER reorders or displaces strong visual runners-up (`cand.visual >= c0.visual - 0.08` or
          `cand.score >= c0.score - 0.06`).
        - Replaces only weak unrelated slots (`cand.visual < c0.visual - 0.08` and
          `cand.score < c0.score - 0.06`) with the highest-scoring contextual siblings not already present.
        - Ensures zero duplicate IDs in `candidates` and `len(candidates) <= top_k`.
        - Zero extra model inference (`< 1 ms` using pre-computed query visual scores or catalog dot-products).
        """
        if not isinstance(scan_result, dict):
            return scan_result

        orig_cands = list(scan_result.get("candidates") or [])
        if not orig_cands:
            scan_result["relatedSiblings"] = []
            return scan_result

        k = max(1, int(top_k)) if top_k is not None else max(1, len(orig_cands))
        exclude_pocket = (
            (not bool(include_pocket))
            if include_pocket is not None
            else bool(self.config.get("excludePocketByDefault", True))
        )

        # Preserve Top-1 intact (only additive matchContext tag)
        c0 = orig_cands[0]
        c0["matchContext"] = "top"
        c0_id = str(c0.get("id") or "")
        c0_name = str(c0.get("name") or "")
        c0_sigs = c0.get("signals") if isinstance(c0.get("signals"), dict) else {}
        c0_vis = float(c0_sigs.get("visual", 0.0) or 0.0)
        c0_score = float(c0.get("score", 0.0) or 0.0)

        # Deduplicate initial candidates[0..k-1] while keeping c0 at index 0
        work: list[dict[str, Any]] = [c0]
        work_seen: set[str] = {c0_id} if c0_id else set()
        for cand in orig_cands[1:]:
            if len(work) >= k:
                break
            if not isinstance(cand, dict):
                continue
            cid = str(cand.get("id") or "")
            if cid and cid in work_seen:
                continue
            if cid:
                work_seen.add(cid)
            work.append(cand)

        root0 = species_root_name(c0_name)
        norm_name0 = normalize_alnum(c0_name)
        if not root0:
            for i in range(1, len(work)):
                work[i]["matchContext"] = "visual"
            scan_result["candidates"] = work
            scan_result["relatedSiblings"] = []
            return scan_result

        # Build fast lookup of already-scored candidates/shortlist (first-seen preserves CRNN/verifier updates)
        shortlist_by_id: dict[str, dict[str, Any]] = {}
        for src_list in (orig_cands, scan_result.get("_shortlist") or []):
            for item in src_list:
                if not isinstance(item, dict):
                    continue
                iid = str(item.get("id") or "")
                if iid and iid not in shortlist_by_id:
                    shortlist_by_id[iid] = item

        idx0 = self._id_to_idx.get(c0_id) if c0_id else None
        twin_thr = float((self.config.get("lookAlike") or {}).get("catalogTwinCosine", 0.79))
        has_emb = idx0 is not None and self.embeddings_f32 is not None
        force_phash = bool(rank_ctx.get("force_phash_only", False)) if isinstance(rank_ctx, dict) else False
        use_ctx_vis = isinstance(rank_ctx, dict) and (not force_phash)

        # Gather all catalog siblings sharing root0 (excluding c0 and Pocket if exclude_pocket)
        raw_peers = self._root_species_lookup.get(root0, ())
        peer_indices: list[int] = []
        for j in raw_peers:
            if j == idx0:
                continue
            if exclude_pocket and self.is_pocket_mask[j]:
                continue
            peer_indices.append(j)

        peer_cos: dict[int, float] = {}
        if has_emb and peer_indices:
            sims = self.embeddings_f32[peer_indices] @ self.embeddings_f32[idx0]
            for j, sim_v in zip(peer_indices, sims.tolist()):
                peer_cos[j] = float(sim_v)

        sibling_entries: list[dict[str, Any]] = []
        seen_sib: set[str] = {c0_id} if c0_id else set()

        # Pass A: Catalog peers in _root_species_lookup[root0]
        for j in peer_indices:
            row = self.meta[j]
            cid = row[0]
            if cid in seen_sib:
                continue
            seen_sib.add(cid)

            emb_cos = peer_cos.get(j, 0.0)
            if has_emb and emb_cos >= twin_thr:
                relation = "same-artwork"
            elif norm_name0 and normalize_alnum(row[1]) == norm_name0:
                relation = "same-name"
            else:
                relation = "same-species"

            existing = shortlist_by_id.get(cid)
            if existing is not None:
                ex_sigs = existing.get("signals") if isinstance(existing.get("signals"), dict) else {}
                if "visual" in ex_sigs and ex_sigs["visual"] is not None:
                    vis_score = float(ex_sigs["visual"])
                else:
                    vis_score = float(existing.get("score", 0.0) or 0.0)
                if use_ctx_vis and vis_score <= 0.0:
                    vis_score = float(rank_ctx["visual_scores"][j])
                elif isinstance(rank_ctx, dict) and force_phash:
                    vis_score = 0.74 * float(rank_ctx["phash_scores"][j]) + 0.26 * float(rank_ctx["color_scores"][j])
                cand_score = float(existing.get("score", 0.0) or 0.0)
                if c0_score > 0.0 and cand_score > c0_score:
                    cand_score = c0_score
                mask = int(self.finishes[j]) if self.finishes is not None else int(existing.get("finishMask", 0) or 0)
                cand_template: dict[str, Any] = {
                    **existing,
                    "score": round(cand_score, 5),
                    "finishMask": mask,
                    "signals": dict(ex_sigs),
                    "matchContext": relation,
                    "relation": relation,
                }
            elif isinstance(rank_ctx, dict):
                built = self._build_candidate_from_ctx(j, rank_ctx)
                if use_ctx_vis:
                    vis_score = float(built["signals"]["visual"])
                else:
                    vis_score = 0.74 * float(rank_ctx["phash_scores"][j]) + 0.26 * float(rank_ctx["color_scores"][j])
                raw_sc = float(built["score"])
                cand_score = min(c0_score, raw_sc) if c0_score > 0.0 else raw_sc
                mask = int(built.get("finishMask", 0) or 0)
                built["score"] = round(cand_score, 5)
                built["matchContext"] = relation
                built["relation"] = relation
                cand_template = built
            else:
                vis_score = max(0.0, min(1.0, emb_cos * (c0_vis if c0_vis > 0.0 else 1.0)))
                raw_sc = vis_score * 0.90
                cand_score = min(c0_score, raw_sc) if c0_score > 0.0 else raw_sc
                mask = int(self.finishes[j]) if self.finishes is not None else 0
                cand_template = {
                    "id": row[0],
                    "name": row[1],
                    "localId": row[2],
                    "setId": row[3],
                    "setName": row[4],
                    "setOfficial": row[5],
                    "imageBase": row[6],
                    "score": round(cand_score, 5),
                    "finishMask": mask,
                    "signals": {
                        "visual": round(vis_score, 5),
                        "phash": 0.0,
                        "color": 0.0,
                        "ocrName": 0.0,
                        "ocrSerial": 0.0,
                    },
                    "matchContext": relation,
                    "relation": relation,
                }

            sibling_entries.append(
                {
                    "id": row[0],
                    "name": row[1],
                    "localId": row[2],
                    "setId": row[3],
                    "setName": row[4],
                    "setOfficial": row[5],
                    "imageBase": row[6],
                    "finishMask": mask,
                    "visScoreR": round(vis_score, 5),
                    "embCosR": round(emb_cos, 5),
                    "candScoreR": round(cand_score, 5),
                    "relation": relation,
                    "candidate": cand_template,
                }
            )

        # Pass B: Any non-catalog siblings already in candidates/_shortlist (supports synthetic fixtures)
        for cid, ex in shortlist_by_id.items():
            if cid in seen_sib:
                continue
            if exclude_pocket and is_pocket_card(str(ex.get("setId", "")), str(ex.get("imageBase", ""))):
                continue
            ex_name = str(ex.get("name") or "")
            if species_root_name(ex_name) != root0:
                continue
            seen_sib.add(cid)

            ex_sigs = ex.get("signals") if isinstance(ex.get("signals"), dict) else {}
            if "visual" in ex_sigs and ex_sigs["visual"] is not None:
                vis_score = float(ex_sigs["visual"])
            else:
                vis_score = float(ex.get("score", 0.0) or 0.0)
            cand_score = float(ex.get("score", 0.0) or 0.0)
            if c0_score > 0.0 and cand_score > c0_score:
                cand_score = c0_score
            relation = "same-name" if (norm_name0 and normalize_alnum(ex_name) == norm_name0) else "same-species"
            mask = int(ex.get("finishMask", 0) or 0)
            cand_template = {
                **ex,
                "score": round(cand_score, 5),
                "finishMask": mask,
                "signals": dict(ex_sigs),
                "matchContext": relation,
                "relation": relation,
            }
            sibling_entries.append(
                {
                    "id": cid,
                    "name": ex_name,
                    "localId": ex.get("localId", ""),
                    "setId": ex.get("setId", ""),
                    "setName": ex.get("setName", ""),
                    "setOfficial": ex.get("setOfficial"),
                    "imageBase": ex.get("imageBase", ""),
                    "finishMask": mask,
                    "visScoreR": round(vis_score, 5),
                    "embCosR": 0.0,
                    "candScoreR": round(cand_score, 5),
                    "relation": relation,
                    "candidate": cand_template,
                }
            )

        # Deterministic sort: highest visualScore, then catalog artwork cosine, then score, then ASCII id
        sibling_entries.sort(key=lambda e: (-e["visScoreR"], -e["embCosR"], -e["candScoreR"], e["id"]))

        sibling_rel_by_id: dict[str, str] = {e["id"]: e["relation"] for e in sibling_entries}
        related_siblings: list[dict[str, Any]] = [
            {
                "id": e["id"],
                "name": e["name"],
                "localId": e["localId"],
                "number": e["localId"],
                "setId": e["setId"],
                "setCode": e["setId"],
                "setName": e["setName"],
                "set": e["setName"],
                "setOfficial": e["setOfficial"],
                "imageBase": e["imageBase"],
                "visualScore": e["visScoreR"],
                "score": e["candScoreR"],
                "finishMask": e["finishMask"],
                "relation": e["relation"],
                "matchContext": e["relation"],
            }
            for e in sibling_entries[:SIBLING_MAX_RELATED]
        ]

        # Tag strong slots & replace weak unrelated slots in candidates[1..k-1]
        if k > 1:
            replaceable_slots: list[int] = []
            kept_ids: set[str] = {c0_id} if c0_id else set()
            for i in range(1, len(work)):
                cand = work[i]
                cid = str(cand.get("id") or "")
                sib_rel = sibling_rel_by_id.get(cid)
                if sib_rel is None and species_root_name(cand.get("name", "")) == root0:
                    sib_rel = (
                        "same-name"
                        if (norm_name0 and normalize_alnum(cand.get("name", "")) == norm_name0)
                        else "same-species"
                    )
                cand_sigs = cand.get("signals") if isinstance(cand.get("signals"), dict) else {}
                cand_vis = float(cand_sigs.get("visual", 0.0) or 0.0)
                cand_score = float(cand.get("score", 0.0) or 0.0)
                is_weak = (
                    (c0_vis - cand_vis) > (SIBLING_WEAK_VISUAL_GAP + 1e-9)
                    and (c0_score - cand_score) > (SIBLING_WEAK_SCORE_GAP + 1e-9)
                )
                if sib_rel is None and is_weak:
                    replaceable_slots.append(i)
                else:
                    cand["matchContext"] = sib_rel if sib_rel is not None else "visual"
                    if sib_rel is not None:
                        cand["relation"] = sib_rel
                    if cid:
                        kept_ids.add(cid)

            available_sibs = [e for e in sibling_entries if e["id"] not in kept_ids]
            sib_cursor = 0
            for slot_i in replaceable_slots:
                if sib_cursor < len(available_sibs):
                    entry = available_sibs[sib_cursor]
                    sib_cursor += 1
                    kept_ids.add(entry["id"])
                    work[slot_i] = entry["candidate"]
                else:
                    work[slot_i]["matchContext"] = "visual"

            while len(work) < k and sib_cursor < len(available_sibs):
                entry = available_sibs[sib_cursor]
                sib_cursor += 1
                if entry["id"] in kept_ids:
                    continue
                kept_ids.add(entry["id"])
                work.append(entry["candidate"])

        scan_result["candidates"] = work[:k]
        scan_result["relatedSiblings"] = related_siblings
        return scan_result

    def refine_card_match(
        self,
        scan_result: dict[str, Any],
        serial: str = "",
        finish: str = "any",
        set_hint: str = "",
        top_k: int = 5,
        include_pocket: bool = False,
    ) -> dict[str, Any]:
        """Instant (<5 ms) user-assisted re-ranking by card serial, finish, and/or set hint."""
        parsed = _parse_refine_serial(serial)
        norm_serial = parsed["normalizedSerial"]
        has_serial = bool(norm_serial)
        norm_finish = _normalize_finish(finish)
        clean_set_hint = str(set_hint or "").strip()
        has_set_hint = bool(clean_set_hint)
        has_any_refinement = has_serial or (norm_finish != "any") or has_set_hint
        k = max(1, int(top_k or 5))
        exclude_pocket = not bool(include_pocket)

        orig_cands = (scan_result.get("candidates") if isinstance(scan_result, dict) else None) or []
        orig_shortlist = (scan_result.get("_shortlist") if isinstance(scan_result, dict) else None) or []
        c0 = orig_cands[0] if orig_cands else (orig_shortlist[0] if orig_shortlist else None)
        c0_name_raw = str(c0.get("name", "")) if isinstance(c0, dict) else ""
        c0_base_species = base_pokemon_name(c0_name_raw) if c0_name_raw else ""

        # 1. Seed pool from scan_result candidates + _shortlist (non-mutating, deduplicated)
        pool: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for src_list in (orig_cands, orig_shortlist):
            for c in src_list:
                if not isinstance(c, dict):
                    continue
                cid = str(c.get("id") or "")
                if not cid or cid in seen_ids:
                    continue
                if exclude_pocket and is_pocket_card(str(c.get("setId", "")), str(c.get("imageBase", ""))):
                    continue
                seen_ids.add(cid)
                idx = self._id_to_idx.get(cid)
                if self.finishes is not None and idx is not None:
                    mask = int(self.finishes[idx])
                else:
                    mask = int(c.get("finishMask", 0) or 0)
                orig_score = float(c.get("score", 0.0) or 0.0)
                orig_sigs = dict(c.get("signals") or {})
                base_vis = float(orig_sigs.get("visual", orig_score * 0.85))
                pool.append(
                    {
                        "id": cid,
                        "name": c.get("name", ""),
                        "localId": c.get("localId", ""),
                        "setId": c.get("setId", ""),
                        "setName": c.get("setName", ""),
                        "setOfficial": c.get("setOfficial"),
                        "imageBase": c.get("imageBase", ""),
                        "finishMask": mask,
                        "baseScore": orig_score,
                        "baseVis": base_vis,
                        "origSignals": orig_sigs,
                    }
                )

        # 2. Catalog serial rescue (+ fast O(1) partial localId lookup / linear scan fallback)
        rescued_indices: list[int] = []
        seen_rescue: set[int] = set()

        def _add_rescue_idx(ridx: int) -> None:
            if ridx in seen_rescue:
                return
            if exclude_pocket and self.is_pocket_mask[ridx]:
                return
            seen_rescue.add(ridx)
            rescued_indices.append(ridx)

        if has_serial:
            lid_nz = strip_leading_zeros(parsed["localPart"])
            set_total = parsed["setTotal"]
            promo_hint = parsed["promoSetHint"]
            if promo_hint and lid_nz:
                for ridx in self._serial_lookup.get(f"{promo_hint}:{lid_nz}", ()):
                    _add_rescue_idx(ridx)
            if lid_nz and set_total is not None:
                for ridx in self._serial_lookup.get(f"{lid_nz}/{set_total}", ()):
                    _add_rescue_idx(ridx)
            if has_set_hint and lid_nz:
                for ridx in self._serial_lookup.get(f"{clean_set_hint.lower()}:{lid_nz}", ()):
                    _add_rescue_idx(ridx)
            if lid_nz and any(ch.isalpha() for ch in lid_nz):
                for ridx in self._serial_lookup.get(lid_nz, ()):
                    _add_rescue_idx(ridx)
            if lid_nz and (parsed.get("isPartial") or not rescued_indices):
                local_hits = self._local_id_lookup.get(lid_nz)
                if local_hits is not None:
                    for ridx in local_hits:
                        _add_rescue_idx(ridx)
                else:
                    for ridx, row in enumerate(self.meta):
                        if strip_leading_zeros(str(row[2])) == lid_nz:
                            _add_rescue_idx(ridx)

        if has_set_hint and c0_base_species:
            for ridx in self._species_lookup.get(c0_base_species, ()):
                row = self.meta[ridx]
                if _score_set_hint(clean_set_hint, str(row[3]), str(row[4])) > 0.0:
                    _add_rescue_idx(ridx)

        for ridx in rescued_indices:
            row = self.meta[ridx]
            cid = row[0]
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            cand_base = self._base_names[ridx] if ridx < len(self._base_names) else base_pokemon_name(row[1])
            same_species = bool(c0_base_species and cand_base == c0_base_species)
            tok_overlap = (not same_species) and bool(c0_base_species) and (
                _whole_species_overlap(c0_base_species, row[1]) or _whole_species_overlap(cand_base, c0_name_raw)
            )
            rescued_base = 0.35 if same_species else (0.22 if tok_overlap else 0.05)
            mask = int(self.finishes[ridx]) if self.finishes is not None else 0
            pool.append(
                {
                    "id": cid,
                    "name": row[1],
                    "localId": row[2],
                    "setId": row[3],
                    "setName": row[4],
                    "setOfficial": row[5],
                    "imageBase": row[6],
                    "finishMask": mask,
                    "baseScore": rescued_base,
                    "baseVis": rescued_base,
                    "origSignals": {
                        "visual": round(rescued_base, 5),
                        "phash": 0.0,
                        "color": 0.0,
                        "ocrName": 0.0,
                        "ocrSerial": 0.0,
                    },
                }
            )

        has_bitmask = (self.finishes is not None) or any(e["finishMask"] > 0 for e in pool)

        # 3. Re-rank every candidate in pool
        ranked_entries: list[tuple[float, dict[str, Any]]] = []
        for entry in pool:
            mask = entry["finishMask"]
            base_score = entry["baseScore"]

            ser_match = 0.0
            serial_delta = 0.0
            if has_serial:
                ser_match, exact_raw = _score_refine_serial(
                    parsed, entry["localId"], entry["setId"], entry["setOfficial"]
                )
                if ser_match >= 0.85:
                    serial_delta = 0.85 * ser_match + (0.015 if exact_raw else 0.0)
                elif ser_match >= 0.50:
                    serial_delta = 0.50 * ser_match
                elif ser_match > 0.0:
                    serial_delta = -0.15
                else:
                    serial_delta = -0.20 if parsed.get("isPartial") else -0.25

            finish_delta = 0.0
            if norm_finish != "any" and has_bitmask:
                finish_delta = _finish_refine_delta(norm_finish, mask)

            set_delta = _score_set_hint(clean_set_hint, entry["setId"], entry["setName"]) if has_set_hint else 0.0

            if not has_any_refinement:
                raw_score = base_score
                display_score = round(base_score, 5)
            else:
                raw_score = base_score + serial_delta + finish_delta + set_delta
                display_score = round(_compress_refine_score(raw_score), 5)

            sigs = dict(entry["origSignals"])
            sigs.setdefault("visual", round(entry["baseVis"], 5))
            sigs["refineSerial"] = round(ser_match, 5)
            sigs["refineFinish"] = round(finish_delta, 5)
            if has_set_hint:
                sigs["refineSet"] = round(set_delta, 5)

            cand_out = {
                "id": entry["id"],
                "name": entry["name"],
                "localId": entry["localId"],
                "setId": entry["setId"],
                "setName": entry["setName"],
                "setOfficial": entry["setOfficial"],
                "imageBase": entry["imageBase"],
                "score": display_score,
                "finishMask": mask,
                "signals": sigs,
            }
            ranked_entries.append((raw_score, cand_out))

        ranked_entries.sort(key=lambda item: (item[0], item[1]["signals"].get("visual", 0.0)), reverse=True)
        top_entries = ranked_entries[:k]
        top_raw_scores = [item[0] for item in top_entries]
        top_k_list = [item[1] for item in top_entries]

        # 4. Smart suggestedFinish & updated look-alike warning
        marks = scan_result.get("marks") if isinstance(scan_result, dict) else None
        top_mask = int(top_k_list[0]["finishMask"]) if top_k_list else 0
        if norm_finish == "reverseHolofoil":
            suggested_finish = "reverseHolofoil"
        elif norm_finish == "firstEdition":
            suggested_finish = "1stEditionHolofoil" if (top_mask & FINISH_HOLOFOIL) else "1stEditionNormal"
        elif norm_finish == "normal":
            suggested_finish = "1stEditionNormal" if (marks and marks.get("firstEdition")) else "normal"
        elif norm_finish in ("holofoil", "fullArt"):
            suggested_finish = "1stEditionHolofoil" if (marks and marks.get("firstEdition")) else "holofoil"
        else:
            suggested_finish = compute_suggested_finish(marks, top_mask)

        if not has_any_refinement:
            look_alike_warning = bool(scan_result.get("lookAlikeWarning", False)) if isinstance(scan_result, dict) else False
            look_alike_reason = scan_result.get("lookAlikeReason") if isinstance(scan_result, dict) else None
        elif len(top_k_list) < 2:
            look_alike_warning = False
            look_alike_reason = None
        else:
            r0 = top_k_list[0]
            r1 = top_k_list[1]
            raw_gap = top_raw_scores[0] - top_raw_scores[1]
            b0 = base_pokemon_name(r0["name"])
            close_rival = None
            for idx_k in range(1, len(top_k_list)):
                ck = top_k_list[idx_k]
                bk = base_pokemon_name(ck["name"])
                if b0 and bk == b0 and (top_raw_scores[0] - top_raw_scores[idx_k]) <= 0.15:
                    close_rival = ck
                    break
            if close_rival is not None:
                look_alike_warning = True
                look_alike_reason = (
                    f"Multiple look-alike printings of {r0['name']} still match "
                    f"({r0['setName']} #{r0['localId']} vs {close_rival['setName']} #{close_rival['localId']}). "
                    f"Try adding the card number or set."
                )
            elif raw_gap <= 0.04:
                look_alike_warning = True
                look_alike_reason = (
                    f"Top refined candidates are very close ({r0['name']} #{r0['localId']} vs "
                    f"{r1['name']} #{r1['localId']}). Verify card number & set symbol."
                )
            else:
                look_alike_warning = False
                look_alike_reason = None

        return {
            "candidates": top_k_list,
            "refinedBy": {
                "serial": norm_serial,
                "finish": norm_finish,
                "setHint": clean_set_hint,
            },
            "suggestedFinish": suggested_finish,
            "lookAlikeWarning": look_alike_warning,
            "lookAlikeReason": look_alike_reason,
        }

    def search_catalog(self, query: str, limit: int = 20, include_pocket: bool = False) -> list[dict[str, Any]]:
        """Search the loaded catalog by name, localId, setName, or card id."""
        q = (query or "").strip().lower()
        if not q:
            return []
        q_alnum = normalize_alnum(q)
        scored: list[tuple[float, list]] = []
        for idx, row in enumerate(self.meta):
            if not include_pocket and self.is_pocket_mask[idx]:
                continue
            cid, name, lid, sid, sname, soff, img = row
            hay = f"{name} {lid} {sname} {sid} {cid}".lower()
            if q in hay:
                bonus = 2.0 if name.lower().startswith(q) else (1.5 if lid.lower() == q else 1.0)
                scored.append((bonus, row))
            elif q_alnum and q_alnum in normalize_alnum(hay):
                scored.append((0.8, row))
        scored.sort(key=lambda item: (-item[0], item[1][1], item[1][0]))
        return [
            {
                "id": r[0],
                "name": r[1],
                "localId": r[2],
                "setId": r[3],
                "setName": r[4],
                "setOfficial": r[5],
                "imageBase": r[6],
            }
            for _, r in scored[:limit]
        ]


_DEFAULT_RECOGNIZER: CardRecognizer | None = None


def get_recognizer() -> CardRecognizer:
    global _DEFAULT_RECOGNIZER
    if _DEFAULT_RECOGNIZER is None:
        _DEFAULT_RECOGNIZER = CardRecognizer()
    return _DEFAULT_RECOGNIZER


def detect_cards(
    image_path_or_pil: Any,
    max_cards: int = 16,
    assume_single_card: bool = False,
    ring_aligned: bool = False,
) -> list[dict[str, Any]]:
    detections = _detect_cards(
        image_path_or_pil,
        max_cards=max_cards,
        assume_single_card=assume_single_card,
        ring_aligned=ring_aligned,
    )
    for det in detections:
        crop = det.get("crop")
        if isinstance(crop, Image.Image):
            if isinstance(det.get("ring_crop"), Image.Image):
                crop.info["ring_crop"] = det["ring_crop"]
            if det.get("alt_crops"):
                crop.info["alt_crops"] = det["alt_crops"]
            if "confidence" in det:
                crop.info["quad_confidence"] = det["confidence"]
            if "source" in det:
                crop.info["quad_source"] = det["source"]
    return detections


def identify_card(
    crop_pil: Image.Image,
    top_k: int = 5,
    use_ocr: bool = True,
    force_phash_only: bool = False,
    use_verifier: bool = True,
    include_pocket: bool | None = None,
    quality_metrics: dict[str, Any] | None = None,
    ring_crop: Image.Image | None = None,
    alt_crops: list[Image.Image] | None = None,
    use_number_reader: bool = True,
    use_marks: bool = True,
    use_foil: bool = True,
) -> dict[str, Any]:
    return get_recognizer().identify_card(
        crop_pil,
        top_k=top_k,
        use_ocr=use_ocr,
        force_phash_only=force_phash_only,
        use_verifier=use_verifier,
        include_pocket=include_pocket,
        quality_metrics=quality_metrics,
        ring_crop=ring_crop,
        alt_crops=alt_crops,
        use_number_reader=use_number_reader,
        use_marks=use_marks,
        use_foil=use_foil,
    )


def refine_card_match(
    scan_result: dict[str, Any],
    serial: str = "",
    finish: str = "any",
    set_hint: str = "",
    top_k: int = 5,
    include_pocket: bool = False,
) -> dict[str, Any]:
    return get_recognizer().refine_card_match(
        scan_result,
        serial=serial,
        finish=finish,
        set_hint=set_hint,
        top_k=top_k,
        include_pocket=include_pocket,
    )


def inject_contextual_siblings(
    scan_result: dict[str, Any],
    top_k: int | None = None,
    include_pocket: bool | None = None,
) -> dict[str, Any]:
    return get_recognizer().inject_contextual_siblings(
        scan_result,
        top_k=top_k,
        include_pocket=include_pocket,
    )


def main():
    parser = argparse.ArgumentParser(description="Identify Pokémon cards in an image.")
    parser.add_argument("image", help="Path to photo or card image")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-cards", type=int, default=16)
    parser.add_argument("--single", action="store_true", help="Assume single card in image")
    parser.add_argument("--ring-aligned", action="store_true", help="Enable Green-Ring Trust Mode")
    parser.add_argument("--no-detect", action="store_true", help="Skip quad detection; treat input as pre-cropped card")
    parser.add_argument("--no-ocr", action="store_true", help="Disable WinRT OCR")
    parser.add_argument("--phash-only", action="store_true", help="Force pHash+color only mode (skip DINOv2)")
    parser.add_argument("--include-pocket", action="store_true", help="Include digital Pokémon TCG Pocket sets")
    args = parser.parse_args()

    rec = get_recognizer()
    if args.no_detect:
        img = Image.open(args.image).convert("RGB")
        result = rec.identify_card(
            img,
            top_k=args.top_k,
            use_ocr=not args.no_ocr,
            force_phash_only=args.phash_only,
            include_pocket=True if args.include_pocket else None,
        )
        print(json.dumps(result, indent=2))
        return

    t_det0 = time.perf_counter()
    detections = rec.detect_cards(
        args.image,
        max_cards=args.max_cards,
        assume_single_card=args.single,
        ring_aligned=args.ring_aligned,
    )
    det_ms = round((time.perf_counter() - t_det0) * 1000.0, 2)
    out = {
        "image": str(args.image),
        "detectMs": det_ms,
        "detectedCount": len(detections),
        "cards": [],
    }
    for det in detections:
        ident = rec.identify_card(
            det["crop"],
            top_k=args.top_k,
            use_ocr=not args.no_ocr,
            force_phash_only=args.phash_only,
            include_pocket=True if args.include_pocket else None,
            ring_crop=det.get("ring_crop"),
        )
        out["cards"].append(
            {
                "quad": det["quad"],
                "confidence": det["confidence"],
                "fallback": det["fallback"],
                "source": det.get("source"),
                "result": ident,
            }
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
