"""Unified Pokémon Card Recognizer (DINOv2-small ONNX + Multi-Zone pHash + Targeted WinRT OCR).

Round 2 upgrades (dual-parity with docs/js/scanner-engine.js):
- Excludes digital Pokémon TCG Pocket (/tcgp/) cards by default for physical scanning
  (overridable via include_pocket=True)
- Visual-gated OCR fusion (OCR breaks visual look-alike ties at 100% power without letting
  misread digits hijack completely different artworks)
- Rebalanced DINOv2-primary weights (0.87 visual / 0.07 phash / 0.06 color when no OCR)
- Smarter 180-degree flip trigger (catches rotationally symmetric upside-down cards on close ties)
- High-recall look-alike warning scanning top-5 candidates by base Pokémon name
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from ml.build_index import (
    EMBED_DIM,
    MODEL_DIR,
    ONNX_VARIANT,
    QUANT_SCALE,
    ensure_onnx_model,
    preprocess_for_dinov2,
)
from ml.ocr import (
    normalize_alnum,
    run_card_ocr,
    score_ocr_name,
    score_ocr_serial,
    strip_leading_zeros,
)
from ml.phash import PHASH_BYTES, compute_phash_bytes, score_phash_index
from ml.quad_detector import CANONICAL_H, CANONICAL_W, detect_cards as _detect_cards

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
    """Return True if species base_a (len>=4) appears as a whole word inside name_b (e.g. Zekrom in Pikachu & Zekrom GX)."""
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


class CardRecognizer:
    """In-memory card index + ONNX DINOv2-small session + multi-signal fusion ranker."""

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        model_path: Path | None = None,
        intra_threads: int = 4,
    ):
        self.data_dir = Path(data_dir)
        self.config = load_fusion_config()
        self.manifest = self._load_manifest()
        self.count: int = int(self.manifest["count"])
        self.dim: int = int(self.manifest.get("dim", EMBED_DIM))
        self.quant_scale: float = float(self.manifest.get("quantScale", QUANT_SCALE))

        self.meta: list[list] = self._load_meta()
        self.embeddings_i8: np.ndarray = self._load_embeddings()
        self.embeddings_f32: np.ndarray = self.embeddings_i8.astype(np.float32) / self.quant_scale
        norms = np.linalg.norm(self.embeddings_f32, axis=1, keepdims=True)
        self.embeddings_f32 /= np.maximum(norms, 1e-12)

        self.phash_index: np.ndarray = self._load_phash()

        # Precompute Pocket boolean mask (2,321 digital-only TCG Pocket cards)
        self.is_pocket_mask: np.ndarray = np.array(
            [is_pocket_card(row[3], row[6]) for row in self.meta], dtype=np.bool_
        )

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

    def _load_manifest(self) -> dict[str, Any]:
        p = self.data_dir / "index-manifest.json"
        if not p.exists():
            raise FileNotFoundError(f"Index manifest not found at {p}. Run `python -m ml.build_index` first.")
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_meta(self) -> list[list]:
        with gzip.open(self.data_dir / "cards-meta.json.gz", "rb") as f:
            return json.loads(f.read().decode("utf-8"))

    def _load_embeddings(self) -> np.ndarray:
        with gzip.open(self.data_dir / "embeddings-int8.bin.gz", "rb") as f:
            buf = f.read()
        return np.frombuffer(buf, dtype=np.int8).reshape((self.count, self.dim))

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

    def embed_image(self, crop_pil: Image.Image) -> np.ndarray:
        """Compute L2-normalized 384-dim DINOv2-small CLS embedding (float32)."""
        sess = self._get_session()
        tensor = preprocess_for_dinov2(crop_pil)[None, ...]
        hidden = sess.run(None, {"pixel_values": tensor})[0]
        cls = hidden[0, 0, :].astype(np.float32)
        norm = float(np.linalg.norm(cls))
        return cls / max(norm, 1e-12)

    def detect_cards(
        self,
        image_path_or_pil: Any,
        max_cards: int = 16,
        assume_single_card: bool = False,
    ) -> list[dict[str, Any]]:
        return _detect_cards(image_path_or_pil, max_cards=max_cards, assume_single_card=assume_single_card)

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

    def _rank_once(
        self,
        crop_pil: Image.Image,
        top_k: int,
        use_ocr: bool,
        force_phash_only: bool,
        exclude_pocket: bool,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        attached_ocr = crop_pil.info.get("ocr_crop") if hasattr(crop_pil, "info") else None
        crop_rgb = crop_pil.convert("RGB")
        if isinstance(attached_ocr, Image.Image):
            ocr_input = attached_ocr.convert("RGB")
        else:
            ocr_input = crop_rgb

        if crop_rgb.size != (CANONICAL_W, CANONICAL_H):
            crop_canon = crop_rgb.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
        else:
            crop_canon = crop_rgb

        # 1. Visual embedding (DINOv2-small) unless phash-only
        t_emb0 = time.perf_counter()
        if not force_phash_only:
            q_vec = self.embed_image(crop_canon)
            visual_scores = np.clip(self.embeddings_f32 @ q_vec, 0.0, 1.0)
        else:
            visual_scores = np.zeros(self.count, dtype=np.float32)
        t_emb_ms = (time.perf_counter() - t_emb0) * 1000.0

        # 2. Multi-zone pHash + 2x2 color similarity
        q_phash = compute_phash_bytes(crop_canon)
        phash_scores, color_scores = score_phash_index(q_phash, self.phash_index)

        # 3. Targeted zone OCR
        t_ocr0 = time.perf_counter()
        if use_ocr:
            ocr_full = run_card_ocr(ocr_input)
        else:
            ocr_full = {
                "rawName": "",
                "cleanedName": "",
                "rawSerial": "",
                "normalizedSerial": "",
                "localPart": "",
                "promoSetHint": None,
                "setTotal": None,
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
            base_scores = 0.87 * visual_scores + 0.07 * phash_scores + 0.06 * color_scores
            if has_name and has_serial:
                weights = w_cfg["fullWithOcr"]
                mode = "dinov2+phash+ocr"
            elif has_serial:
                weights = w_cfg["fullWithSerialOnly"]
                mode = "dinov2+phash+ocr"
            elif has_name:
                weights = w_cfg["fullWithNameOnly"]
                mode = "dinov2+phash+ocr"
            else:
                weights = w_cfg["fullNoOcr"]
                mode = "dinov2+phash"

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

            # Visual-plausibility gate for OCR boosts (keeps 100% power on look-alikes within
            # 0.08 visual gap while preventing truncated OCR digits from hijacking wrong artworks!)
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
                        "phash": round(ph_s, 5),
                        "color": round(col_s, 5),
                        "ocrName": round(name_s, 5),
                        "ocrSerial": round(ser_s, 5),
                    },
                }
            )

        scored.sort(key=lambda c: c["score"], reverse=True)
        candidates = scored[: max(1, top_k)]

        # 5. High-recall Look-Alike / Reprint Ambiguity Detection (scans top-12 + catalog twins!)
        la_cfg = self.config["lookAlike"]
        look_alike_warning = False
        look_alike_reason: str | None = None

        if len(candidates) >= 2:
            c1 = candidates[0]
            c2 = candidates[1]
            v1 = c1["signals"]["visual"]
            v2 = c2["signals"]["visual"]
            b1 = base_pokemon_name(c1["name"])

            # Case A: Another printing of the SAME Pokémon species sits close in top-12 shortlist
            same_species_rival = None
            tok_gap = float(la_cfg.get("speciesTokenGap", 0.12))
            for ck in scored[1:12]:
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

            # Case A2: Check catalog-to-catalog near-identical reprint/promo twin for top-1 card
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
                look_alike_warning = True
                if c1["signals"]["ocrSerial"] >= 0.95 and same_species_rival["signals"]["ocrSerial"] < 0.5:
                    look_alike_reason = (
                        f"Near-identical artwork ({c1['name']}: {c1['setName']} #{c1['localId']} vs "
                        f"{same_species_rival['setName']} #{same_species_rival['localId']}); "
                        f"disambiguated via OCR serial {ocr_full['normalizedSerial']}."
                    )
                else:
                    look_alike_reason = (
                        f"Multiple look-alike printings of {c1['name']} detected "
                        f"({c1['setName']} #{c1['localId']} vs {same_species_rival['setName']} #{same_species_rival['localId']}). "
                        f"Verify the set symbol and card number at the bottom."
                    )
            elif catalog_twin is not None:
                look_alike_warning = True
                look_alike_reason = (
                    f"{c1['name']} ({c1['setName']} #{c1['localId']}) has a visually close reprint/promo "
                    f"({catalog_twin['setName']} #{catalog_twin['localId']}). Verify set symbol & card number."
                )
            # Case B: OCR overruled a visually stronger #2 candidate (visual/OCR tension)
            elif not force_phash_only and (v2 - v1) >= float(la_cfg.get("visualTensionMargin", 0.02)):
                look_alike_warning = True
                look_alike_reason = (
                    f"Visual/OCR tension between {c1['name']} #{c1['localId']} and "
                    f"{c2['name']} #{c2['localId']}. Verify set symbol & card number."
                )
            # Case C: Visually near-identical top-2 or tight score tie
            elif (
                not force_phash_only
                and v1 >= float(la_cfg["visualMinHigh"])
                and (v1 - v2) <= float(la_cfg["visualTopMargin"])
            ) or ((c1["score"] - c2["score"]) <= float(la_cfg["scoreTopMargin"]) * 0.62):
                look_alike_warning = True
                look_alike_reason = (
                    f"Top candidates are visually very close ({c1['name']} #{c1['localId']} vs "
                    f"{c2['name']} #{c2['localId']}). Double-check card number & set symbol."
                )

        t_rank_ms = (time.perf_counter() - t_rank0) * 1000.0
        t_total_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "candidates": candidates,
            "lookAlikeWarning": look_alike_warning,
            "lookAlikeReason": look_alike_reason,
            "ocr": {
                "rawName": ocr_full["rawName"],
                "rawSerial": ocr_full["rawSerial"],
                "normalizedSerial": ocr_full["normalizedSerial"],
                "setTotal": ocr_full["setTotal"],
            },
            "mode": mode,
            "timingsMs": {
                "total": round(t_total_ms, 2),
                "embed": round(t_emb_ms, 2),
                "ocr": round(t_ocr_ms, 2),
                "rank": round(t_rank_ms, 2),
            },
        }

    def identify_card(
        self,
        crop_pil: Image.Image,
        top_k: int | None = None,
        use_ocr: bool = True,
        force_phash_only: bool = False,
        allow_180_flip: bool = True,
        include_pocket: bool | None = None,
    ) -> dict[str, Any]:
        """Identify a single straightened ~245x342 card crop, matching CONTRACTS.md exactly."""
        k = int(top_k or self.config["retrieval"]["defaultTopK"])
        exclude_pocket = (
            (not include_pocket)
            if include_pocket is not None
            else bool(self.config.get("excludePocketByDefault", True))
        )

        res = self._rank_once(
            crop_pil,
            top_k=k,
            use_ocr=use_ocr,
            force_phash_only=force_phash_only,
            exclude_pocket=exclude_pocket,
        )

        # Automatic 180-degree flip check using apples-to-apples orientation scoring (0.80*visual + 0.20*phash)
        if allow_180_flip and not force_phash_only and res["candidates"]:
            sig0 = res["candidates"][0]["signals"]
            vis_lim = float(self.config["retrieval"]["try180FlipBelowVisual"])
            ph_lim = float(self.config["retrieval"].get("try180FlipBelowPhash", 0.72))
            tie_lim = float(self.config["retrieval"].get("try180FlipTieMargin", 0.03))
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
            )
            if orig_inv_cue or low_conf_no_ocr or symmetric_tie_no_ocr:
                flipped = crop_pil.rotate(180)
                if hasattr(crop_pil, "info") and isinstance(crop_pil.info.get("ocr_crop"), Image.Image):
                    flipped.info["ocr_crop"] = crop_pil.info["ocr_crop"].rotate(180)
                res_flip = self._rank_once(
                    flipped,
                    top_k=k,
                    use_ocr=use_ocr,
                    force_phash_only=force_phash_only,
                    exclude_pocket=exclude_pocket,
                )
                if res_flip["candidates"]:
                    f0 = res_flip["candidates"][0]
                    orig0 = res["candidates"][0]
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
                        res_flip["timingsMs"]["total"] = round(res["timingsMs"]["total"] + res_flip["timingsMs"]["total"], 2)
                        res_flip["timingsMs"]["embed"] = round(res["timingsMs"]["embed"] + res_flip["timingsMs"]["embed"], 2)
                        res_flip["timingsMs"]["ocr"] = round(res["timingsMs"]["ocr"] + res_flip["timingsMs"]["ocr"], 2)
                        res_flip["timingsMs"]["rank"] = round(res["timingsMs"]["rank"] + res_flip["timingsMs"]["rank"], 2)
                        return res_flip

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
) -> list[dict[str, Any]]:
    return _detect_cards(image_path_or_pil, max_cards=max_cards, assume_single_card=assume_single_card)


def identify_card(
    crop_pil: Image.Image,
    top_k: int = 5,
    use_ocr: bool = True,
    force_phash_only: bool = False,
    include_pocket: bool | None = None,
) -> dict[str, Any]:
    return get_recognizer().identify_card(
        crop_pil,
        top_k=top_k,
        use_ocr=use_ocr,
        force_phash_only=force_phash_only,
        include_pocket=include_pocket,
    )


def main():
    parser = argparse.ArgumentParser(description="Identify Pokémon cards in an image.")
    parser.add_argument("image", help="Path to photo or card image")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-cards", type=int, default=16)
    parser.add_argument("--single", action="store_true", help="Assume single card in image")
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
    detections = rec.detect_cards(args.image, max_cards=args.max_cards, assume_single_card=args.single)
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
        )
        out["cards"].append(
            {
                "quad": det["quad"],
                "confidence": det["confidence"],
                "fallback": det["fallback"],
                "result": ident,
            }
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
