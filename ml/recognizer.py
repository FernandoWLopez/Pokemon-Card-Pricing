"""Unified Pokémon Card Recognizer — PokéVault V2 Multi-Domain Vision + OCR Engine.

V2 upgrades (100% dual-parity with docs/js/scanner-engine.js & ml/fusion_config.json):
- Multi-domain 22,127-card index:
    * Sharp DINOv2-small CLS embeddings (`embeddings-int8.bin.gz`)
    * Blur-domain DINOv2-small CLS + 0.60*PatchMean prototypes (`embeddings-blur-int8.bin.gz`)
    * Blur-immune 366-D spatial color layout descriptors (`spatial-layout-int8.bin.gz`)
    * 28-byte multi-zone dHash + 2x2 color signatures (`phash-index.bin.gz`)
- Single ONNX forward pass extracts both `q_cls` and `q_blur = L2Norm(q_cls + 0.60 * q_patch)`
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

from ml.build_index import (
    BLUR_PATCH_ALPHA,
    EMBED_DIM,
    MODEL_DIR,
    ONNX_VARIANT,
    PATCH_TOKEN_START,
    QUANT_SCALE,
    ensure_onnx_model,
    preprocess_for_dinov2,
)
from ml.enhance import enhance_for_recognition, measure_image_quality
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

_POCKET_SET_RE = re.compile(r"^(?:A\d+[a-z]?|B\d+[a-z]?|P-[A-Z])$")
_BASE_NAME_SUFFIX_RE = re.compile(
    r"(?:[\s\-]+(?:ex|gx|vmax|vstar|v-union|v|break|prime|legend|lv\.?\s*x|star|δ|delta|prism\s*star|tag\s*team))+\s*$",
    re.IGNORECASE,
)
_UPSIDE_DOWN_CUE_RE = re.compile(r"(?:\bdH\b|lepeds|8Jeu3|qOVN|ezoz|T35V|39VLS)", re.IGNORECASE)


def has_upside_down_cue(raw_serial: str) -> bool:
    return bool(_UPSIDE_DOWN_CUE_RE.search(raw_serial or ""))


def _whole_species_overlap(base_a: str, name_b: str) -> bool:
    """Return True if species base_a (len>=4) appears as a whole word inside name_b."""
    if len(base_a) < 4:
        return False
    tokens = re.findall(r"[a-z0-9]+", (name_b or "").lower())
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


class CardRecognizer:
    """In-memory V2 multi-domain card index + ONNX DINOv2-small session + adaptive fusion ranker."""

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

        # Build fast serial lookup maps (OCR rescue) & species map (reprint twin detection)
        self._id_to_idx: dict[str, int] = {}
        self._species_lookup: dict[str, list[int]] = {}
        self._serial_lookup: dict[str, list[int]] = {}
        for idx, row in enumerate(self.meta):
            self._id_to_idx[row[0]] = idx
            if not self.is_pocket_mask[idx]:
                bname = base_pokemon_name(row[1])
                if len(bname) >= 3:
                    self._species_lookup.setdefault(bname, []).append(idx)
            lid_nz = strip_leading_zeros(str(row[2]))
            set_id = str(row[3]).lower()
            set_off = row[5]
            if set_off is not None:
                self._serial_lookup.setdefault(f"{lid_nz}/{set_off}", []).append(idx)
            self._serial_lookup.setdefault(f"{set_id}:{lid_nz}", []).append(idx)
            if lid_nz and any(ch.isalpha() for ch in lid_nz):
                self._serial_lookup.setdefault(lid_nz, []).append(idx)

        self._model_path = Path(model_path) if model_path else (MODEL_DIR / ONNX_VARIANT)
        self._intra_threads = intra_threads
        self._ort_session: ort.InferenceSession | None = None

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

    def _get_session(self) -> ort.InferenceSession:
        if self._ort_session is None:
            if not self._model_path.exists():
                self._model_path = ensure_onnx_model()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self._intra_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_session = ort.InferenceSession(
                str(self._model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        return self._ort_session

    def embed_image_dual(self, crop_pil: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single ONNX forward pass returning `(q_cls, q_patch, q_blur)` unit float32 vectors (384,)."""
        sess = self._get_session()
        tensor = preprocess_for_dinov2(crop_pil)[None, ...]
        hidden = sess.run(None, {"pixel_values": tensor})[0]  # (1, 257, 384)
        cls = hidden[0, 0, :].astype(np.float32)
        cls /= max(float(np.linalg.norm(cls)), 1e-12)

        patch_mean = hidden[0, self.patch_token_start :, :].mean(axis=0).astype(np.float32)
        patch_mean /= max(float(np.linalg.norm(patch_mean)), 1e-12)

        q_blur = cls + self.patch_mean_alpha * patch_mean
        q_blur /= max(float(np.linalg.norm(q_blur)), 1e-12)
        return cls, patch_mean, q_blur

    def embed_image(self, crop_pil: Image.Image) -> np.ndarray:
        """Compute L2-normalized 384-dim DINOv2-small CLS embedding (float32)."""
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
                mode = "dinov2+phash+ocr"
            elif has_serial:
                weights = w_cfg["fullWithSerialOnly"]
                mode = "dinov2+phash+ocr"
            elif has_name:
                weights = w_cfg["fullWithNameOnly"]
                mode = "dinov2+phash+ocr"
            elif is_blurry and "blurNoOcr" in w_cfg:
                weights = w_cfg["blurNoOcr"]
                mode = "dinov2+phash"
            else:
                weights = w_cfg["fullNoOcr"]
                mode = "dinov2+phash"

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

        # Optional ring_crop fallback check when quad was blurry or borderline
        alt_ring = ring_crop
        if alt_ring is None and hasattr(crop_pil, "info") and isinstance(crop_pil.info.get("ring_crop"), Image.Image):
            alt_ring = crop_pil.info["ring_crop"]

        if alt_ring is not None and not force_phash_only and res["candidates"]:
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
        if alts and not force_phash_only and res["candidates"]:
            sig0 = res["candidates"][0]["signals"]
            prim_z = float(sig0.get("zVisual", 0.0))
            prim_vis = float(sig0.get("visual", 0.0))
            alt_trig_z = float(v2.get("altCropTriggerZBelow", 4.8))
            alt_trig_vis = float(v2.get("altCropTriggerVisBelow", 0.72))
            if (prim_z < alt_trig_z or prim_vis < alt_trig_vis) and float(sig0.get("ocrSerial", 0.0)) == 0.0:
                quad_rescue_meta["tried"] = True
                alt_win_margin = float(v2.get("altCropWinMarginZ", 99.0))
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
                    alt_wins_z = z_alt >= prim_z + alt_win_margin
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
        if allow_180_flip and not force_phash_only and res["candidates"]:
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
        if allow_90_flip and not force_phash_only and res["candidates"]:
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
        nr_fit_same_species = bool(nr_cfg.get("fitSameSpeciesOnly", True))
        nr_fit_vis_gap = float(nr_cfg.get("fitVisualGap", 0.08))
        nr_fit_weight = float(nr_cfg.get("fitWeight", 0.12))
        nr_free_weight = float(nr_cfg.get("freeWeight", 0.18))
        nr_free_vis_gap = float(nr_cfg.get("freeVisualGap", 0.15))

        nr_meta: dict[str, Any] = {
            "ran": False,
            "grid": nr_grid,
            "freeRead": None,
            "appliedFit": False,
            "appliedFree": False,
            "bestLl": None,
            "margin": None,
        }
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
                                if nr_fit_same_species and (not top_base or base_pokemon_name(c.get("name", "")) != top_base):
                                    continue
                                if si > 0 and (top_vis - float(c["signals"].get("visual", 0.0))) > nr_fit_vis_gap:
                                    continue
                                fit_slots.append((si, c))
                            if len(fit_slots) >= 2 and fit_slots[0][0] == 0:
                                fit_vals = sorted((float(fit_map[c["id"]]) for _, c in fit_slots), reverse=True)
                                best_ll = fit_vals[0]
                                second_ll = fit_vals[1]
                                margin = best_ll - second_ll
                                nr_meta["bestLl"] = round(best_ll, 3)
                                nr_meta["margin"] = round(margin, 3)
                                abstain = votes < nr_abstain_votes and margin < nr_abstain_margin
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

            sa_clear_ocr = False
            sa_clear_crnn = False
            if len(sibling_slots) >= sa_min_sibs:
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
                            for c in ver_targets:
                                vr = ver_by_id.get(c["id"])
                                if vr and vr.get("ok"):
                                    v_sc = float(vr["score"])
                                    c["signals"]["verifier"] = round(v_sc, 5)
                                    c["score"] = round((1.0 - sa_weight) * float(c["score"]) + sa_weight * v_sc, 5)
                                elif vr is not None:
                                    c["score"] = round((1.0 - sa_weight) * float(c["score"]) + sa_weight * mean_ok, 5)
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
        return res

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
