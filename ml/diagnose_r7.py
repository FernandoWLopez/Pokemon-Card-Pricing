#!/usr/bin/env python3
"""Read-only Round-7 failure diagnostic script for PokéVault Heavyweight V3.

Analyzes ALL 38 `real_wild` single failures, ALL 5 `webcam_blur_gauntlet` failures,
ALL 5 `real_wild` multi-card misses (and the 1 `synthetic_stress/look_alike` miss)
from `benchmarks/reports/v2_round_7.json` + `benchmarks/ground_truth_v2.json`.

Tests for each failure:
  1. 0 / 90 / 180 / 270 deg orientations on detected quad crop & raw full image
     (plus re-running quad detection on 90/270-rotated image when needed)
  2. Detected quad crop vs raw full image (exposes missing quads, slab headers,
     wrong neighbors, tiny/clipped crops, fallback crops)
  3. Exact 1-indexed rank across all 19,806 physical cards in:
     sharp DINOv2, blur DINOv2, spatial layout, fused zVisual, and pHash
  4. Gallery cosine between expected card & top-1 prediction (separates visual
     artwork failures from identical-artwork reprint ties vs OCR overrides)
  5. Crisp 490x684 (2x) OCR strip test vs 245x342 crop

Outputs compact JSON report to `ml/diagnose_r7_report.json` (no large images).
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.enhance import enhance_for_recognition, measure_image_quality
from ml.ocr import run_card_ocr
from ml.phash import compute_phash_bytes, score_phash_index
from ml.quad_detector import (
    CANONICAL_H,
    CANONICAL_W,
    _maybe_extract_slab_inner_quad,
    _quad_edges_touching_frame,
    _quad_metrics_orig,
    warp_card_quad,
)
from ml.recognizer import CardRecognizer, base_pokemon_name

REPORT_R7_PATH = REPO_ROOT / "benchmarks" / "reports" / "v2_round_7.json"
GT_V2_PATH = REPO_ROOT / "benchmarks" / "ground_truth_v2.json"
OUT_JSON_PATH = REPO_ROOT / "ml" / "diagnose_r7_report.json"


def _rotate_to_canonical(img: Image.Image, deg: int) -> Image.Image:
    if deg % 360 == 0:
        out = img
    else:
        out = img.rotate(deg, expand=True)
    if out.size != (CANONICAL_W, CANONICAL_H):
        out = out.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
    return out.convert("RGB")


def _rank_1based(scores: np.ndarray, target_idx: int, active_mask: np.ndarray) -> int:
    if target_idx < 0 or not active_mask[target_idx]:
        return -1
    t_val = float(scores[target_idx])
    return int(np.sum(active_mask & (scores > t_val))) + 1


def analyze_visual_ranks(
    rec: CardRecognizer,
    crop_pil: Image.Image,
    expected_id: str,
) -> dict[str, Any]:
    """Compute exact 1-indexed ranks in sharp, blur, spatial, fused zVisual, and pHash."""
    crop_rgb = crop_pil.convert("RGB")
    if crop_rgb.size != (CANONICAL_W, CANONICAL_H):
        crop_canon = crop_rgb.resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BICUBIC)
    else:
        crop_canon = crop_rgb

    q = measure_image_quality(crop_canon)
    sh = float(q.get("sharpnessScore", 100.0))
    enhanced = enhance_for_recognition(crop_canon, q)
    active = rec._phys_mask
    w_s, w_b, w_sp = rec._get_domain_weights(sh)
    z_vis, s_sharp, s_blur, s_spatial = rec._score_visual_domains(
        enhanced, active, w_s, w_b, w_sp, sharpness_score=sh
    )
    q_ph = compute_phash_bytes(enhanced)
    ph_scores, col_scores = score_phash_index(q_ph, rec.phash_index)

    v2 = rec.config.get("v2", {})
    z_mid = float(v2.get("zSigmoidMid", 3.0))
    z_scale = float(v2.get("zSigmoidScale", 2.05))

    z_masked = np.where(active, z_vis, -1e9)
    top1_idx = int(np.argmax(z_masked))
    top1_row = rec.meta[top1_idx]
    top1_z = float(z_vis[top1_idx])
    top1_vis = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (top1_z - z_mid) / max(z_scale, 1e-4)))))

    exp_idx = rec._id_to_idx.get(expected_id, -1)
    if exp_idx >= 0:
        exp_row = rec.meta[exp_idx]
        rank_sharp = _rank_1based(s_sharp, exp_idx, active)
        rank_blur = _rank_1based(s_blur, exp_idx, active)
        rank_spatial = _rank_1based(s_spatial, exp_idx, active)
        rank_zvis = _rank_1based(z_vis, exp_idx, active)
        rank_phash = _rank_1based(ph_scores, exp_idx, active)
        exp_z = float(z_vis[exp_idx])
        exp_vis = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (exp_z - z_mid) / max(z_scale, 1e-4)))))
        exp_s_sharp = float(s_sharp[exp_idx])
        exp_s_blur = float(s_blur[exp_idx])
        exp_s_spatial = float(s_spatial[exp_idx])
        exp_ph = float(ph_scores[exp_idx])
        gal_cos = float(np.dot(rec.embeddings_f32[exp_idx], rec.embeddings_f32[top1_idx]))
        same_species = bool(
            base_pokemon_name(exp_row[1])
            and base_pokemon_name(exp_row[1]) == base_pokemon_name(top1_row[1])
        )
    else:
        rank_sharp = rank_blur = rank_spatial = rank_zvis = rank_phash = -1
        exp_z = exp_vis = exp_s_sharp = exp_s_blur = exp_s_spatial = exp_ph = gal_cos = 0.0
        same_species = False

    return {
        "sharpnessScore": round(sh, 1),
        "glareRatio": q["glareRatio"],
        "brightness": q["brightness"],
        "isBlurry": q["isBlurry"],
        "top1_id": top1_row[0],
        "top1_name": top1_row[1],
        "top1_zvis": round(top1_z, 3),
        "top1_vis": round(top1_vis, 4),
        "exp_zvis": round(exp_z, 3),
        "exp_vis": round(exp_vis, 4),
        "exp_s_sharp": round(exp_s_sharp, 4),
        "exp_s_blur": round(exp_s_blur, 4),
        "exp_s_spatial": round(exp_s_spatial, 4),
        "exp_phash": round(exp_ph, 4),
        "rank_zvis": rank_zvis,
        "rank_sharp": rank_sharp,
        "rank_blur": rank_blur,
        "rank_spatial": rank_spatial,
        "rank_phash": rank_phash,
        "gallery_cos_exp_vs_top1": round(gal_cos, 4),
        "same_species_as_top1": same_species,
    }


def _check_4_orientations(
    rec: CardRecognizer,
    img: Image.Image,
    expected_id: str,
) -> dict[str, dict[str, Any]]:
    out = {}
    for deg in (0, 90, 180, 270):
        rot = _rotate_to_canonical(img, deg)
        out[str(deg)] = analyze_visual_ranks(rec, rot, expected_id)
    return out


def _best_orient(orient_map: dict[str, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    best_deg = 0
    best_val = None
    for deg_s, info in orient_map.items():
        # Primary: best rank_zvis, tiebreak: highest exp_zvis
        rk = info["rank_zvis"] if info["rank_zvis"] > 0 else 999999
        key = (rk, -info["exp_zvis"])
        if best_val is None or key < best_val:
            best_val = key
            best_deg = int(deg_s)
    return best_deg, orient_map[str(best_deg)]


def _best_by_top1_zvis(orient_map: dict[str, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    """Which orientation would an oracle-free recognizer pick purely by max top1_zvis?"""
    best_deg = 0
    best_z = -1e9
    for deg_s, info in orient_map.items():
        if info["top1_zvis"] > best_z:
            best_z = info["top1_zvis"]
            best_deg = int(deg_s)
    return best_deg, orient_map[str(best_deg)]


def diagnose_single_failure(
    rec: CardRecognizer,
    fail: dict[str, Any],
    gt_entry: dict[str, Any],
) -> dict[str, Any]:
    img_id = fail["image_id"]
    img_path = REPO_ROOT / gt_entry["path"]
    expected_id = fail["expected"]["id"]
    expected_name = fail["expected"]["name"]
    expected_serial = fail["expected"]["serial"]
    ring_aligned = bool(gt_entry.get("ring_aligned", False))

    with Image.open(img_path) as raw:
        orig_img = ImageOps.exif_transpose(raw).convert("RGB")
    orig_w, orig_h = orig_img.size
    orig_q = measure_image_quality(orig_img)

    dets = rec.detect_cards(orig_img, max_cards=1, assume_single_card=True, ring_aligned=ring_aligned)
    det = dets[0] if dets else None
    if det is None:
        return {"image_id": img_id, "root_cause": "no_detection"}

    quad = np.asarray(det["quad"], dtype=np.float64)
    crop = det["crop"]
    q_w = float(0.5 * (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])))
    q_h = float(0.5 * (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])))
    area_frac, aspect, dist_c = _quad_metrics_orig(quad, orig_w, orig_h)
    edges_hit = _quad_edges_touching_frame(quad, orig_w, orig_h)

    # Check if detected crop is portrait/rotated at 0, 90, 180, 270
    crop_orients = _check_4_orientations(rec, crop, expected_id)
    raw_orients = _check_4_orientations(rec, orig_img, expected_id)

    # Also test rolling quad corners (re-warping same quad rotated 90/270 directly from source)
    quad_roll_orients: dict[str, dict[str, Any]] = {}
    for deg, k in ((90, 1), (270, 3)):
        rq = np.roll(quad, k, axis=0)
        rcrop = warp_card_quad(orig_img, rq, CANONICAL_W, CANONICAL_H)
        quad_roll_orients[str(deg)] = analyze_visual_ranks(rec, rcrop, expected_id)

    # Also test rotating the ORIGINAL photo 90/270 before quad detection if 0/180 on crop wasn't top-3
    rot_det_orients: dict[str, Any] = {}
    if min(crop_orients["0"]["rank_zvis"], crop_orients["180"]["rank_zvis"]) > 3:
        for deg in (90, 270):
            rot_orig = orig_img.rotate(deg, expand=True)
            rdets = rec.detect_cards(rot_orig, max_cards=1, assume_single_card=True, ring_aligned=ring_aligned)
            if rdets:
                rinfo = analyze_visual_ranks(rec, rdets[0]["crop"], expected_id)
                rinfo["det_source"] = rdets[0].get("source")
                rinfo["det_conf"] = rdets[0].get("confidence")
                rot_det_orients[str(deg)] = rinfo

    # Test OCR on 245x342 vs 490x684 re-warped quad (if q_w >= 260)
    ocr_245 = run_card_ocr(crop, is_blurry=crop_orients["0"]["isBlurry"])
    ocr_490 = None
    if q_w >= 260.0:
        hi_crop = warp_card_quad(orig_img, quad, CANONICAL_W * 2, CANONICAL_H * 2)
        ocr_490 = run_card_ocr(hi_crop, is_blurry=crop_orients["0"]["isBlurry"])

    # Determine root cause cleanly
    r0 = crop_orients["0"]
    r90 = crop_orients["90"]
    r180 = crop_orients["180"]
    r270 = crop_orients["270"]
    best_crop_deg, best_crop = _best_orient(crop_orients)
    best_raw_deg, best_raw = _best_orient(raw_orients)
    blind_crop_deg, blind_crop = _best_by_top1_zvis(crop_orients)

    # Check best 90/270 across crop_rot, quad_roll, and rot_det
    cand_90_270 = [
        ("crop_90", 90, r90),
        ("crop_270", 270, r270),
        ("quad_roll_90", 90, quad_roll_orients["90"]),
        ("quad_roll_270", 270, quad_roll_orients["270"]),
    ]
    for deg_s, rinfo in rot_det_orients.items():
        cand_90_270.append((f"rot_det_{deg_s}", int(deg_s), rinfo))
    best_90_label, best_90_deg, best_90_info = min(
        cand_90_270, key=lambda t: (t[2]["rank_zvis"] if t[2]["rank_zvis"] > 0 else 999999, -t[2]["exp_zvis"])
    )

    # Check what Round-7 actually predicted
    r7_pred1 = fail["predicted_top3"][0] if fail.get("predicted_top3") else {}
    r7_pred1_id = r7_pred1.get("id", "")
    r7_pred1_idx = rec._id_to_idx.get(r7_pred1_id, -1)
    exp_idx = rec._id_to_idx.get(expected_id, -1)
    r7_gal_cos = (
        float(np.dot(rec.embeddings_f32[exp_idx], rec.embeddings_f32[r7_pred1_idx]))
        if (exp_idx >= 0 and r7_pred1_idx >= 0)
        else 0.0
    )
    r7_same_species = bool(
        expected_name
        and r7_pred1.get("name")
        and base_pokemon_name(expected_name) == base_pokemon_name(r7_pred1.get("name"))
    )

    # Classify primary root cause
    best_0_180_rank = min(r0["rank_zvis"], r180["rank_zvis"])
    best_0_180_z = max(r0["exp_zvis"], r180["exp_zvis"])

    if (
        best_90_info["rank_zvis"] <= 5
        and best_0_180_rank > 5
        and best_90_info["exp_zvis"] >= best_0_180_z + 1.5
    ) or (
        best_90_info["rank_zvis"] == 1
        and best_0_180_rank > 1
        and best_90_info["exp_zvis"] >= best_0_180_z + 1.0
    ):
        root_cause = "rotation_90_270"
        root_detail = f"best={best_90_label} rank={best_90_info['rank_zvis']} z={best_90_info['exp_zvis']} (vs 0/180 rank={best_0_180_rank} z={best_0_180_z})"
    elif r180["rank_zvis"] <= 3 and r0["rank_zvis"] > 5 and r180["exp_zvis"] >= r0["exp_zvis"] + 1.2:
        root_cause = "rotation_180_missed"
        root_detail = f"180deg rank={r180['rank_zvis']} z={r180['exp_zvis']} (vs 0deg rank={r0['rank_zvis']} z={r0['exp_zvis']})"
    elif (
        best_raw["rank_zvis"] <= 3
        and best_crop["rank_zvis"] > 3
        and best_raw["exp_zvis"] >= best_crop["exp_zvis"] + 1.0
    ) or (
        best_raw["rank_zvis"] == 1
        and best_crop["rank_zvis"] > 1
        and best_raw["exp_zvis"] >= best_crop["exp_zvis"] + 1.0
    ):
        # Raw image beats quad crop -> quad crop bug!
        if det.get("fallback"):
            sub = "fallback_bad_crop"
        elif area_frac < 0.12:
            sub = "tiny_wrong_quad"
        elif aspect < 0.62:
            sub = "slab_or_narrow_quad"
        else:
            sub = "misaligned_or_clipped_quad"
        root_cause = f"bad_quad_crop:{sub}"
        root_detail = (
            f"raw@{best_raw_deg}deg rank={best_raw['rank_zvis']} z={best_raw['exp_zvis']} "
            f"vs crop@{best_crop_deg}deg rank={best_crop['rank_zvis']} z={best_crop['exp_zvis']} "
            f"(det={det.get('source')} conf={det.get('confidence')} area={area_frac:.2f})"
        )
    elif r0["rank_zvis"] == 1 and r7_pred1_id != expected_id:
        root_cause = "visual_rank1_overridden"
        root_detail = (
            f"Visual z_vis rank=1 (z={r0['exp_zvis']}), overridden by phash/color/OCR/TTA -> "
            f"pred={r7_pred1_id} ({r7_pred1.get('name')}) ocr={fail.get('ocr_output', {}).get('normalizedSerial')!r}"
        )
    elif (r0["rank_zvis"] <= 10 or r180["rank_zvis"] <= 10) and (
        r7_same_species or r7_gal_cos >= 0.85 or r0["same_species_as_top1"] or r0["gallery_cos_exp_vs_top1"] >= 0.85
    ):
        root_cause = "reprint_or_lookalike_tie"
        root_detail = (
            f"rank_zvis={r0['rank_zvis']} (sharp={r0['rank_sharp']}, blur={r0['rank_blur']}, sp={r0['rank_spatial']}), "
            f"gal_cos={r7_gal_cos:.3f}, same_species={r7_same_species}, "
            f"ocr245={ocr_245.get('normalizedSerial')!r}, ocr490={(ocr_490 or {}).get('normalizedSerial')!r}"
        )
    elif r0["rank_zvis"] <= 5:
        root_cause = "near_miss_top5_visual"
        root_detail = (
            f"rank_zvis={r0['rank_zvis']} (sharp={r0['rank_sharp']}, blur={r0['rank_blur']}, sp={r0['rank_spatial']}, "
            f"ph={r0['rank_phash']}), gal_cos={r7_gal_cos:.3f}, top1={r0['top1_id']} ({r0['top1_name']})"
        )
    else:
        # Check if raw@90/270 worked even if crop didn't
        if min(raw_orients["90"]["rank_zvis"], raw_orients["270"]["rank_zvis"]) <= 5:
            best_rd = 90 if raw_orients["90"]["rank_zvis"] <= raw_orients["270"]["rank_zvis"] else 270
            root_cause = "rotation_90_270_plus_quad"
            root_detail = (
                f"raw@{best_rd}deg rank={raw_orients[str(best_rd)]['rank_zvis']} z={raw_orients[str(best_rd)]['exp_zvis']}, "
                f"crop best rank={best_crop['rank_zvis']} z={best_crop['exp_zvis']}"
            )
        elif orig_q["isBlurry"] or r0["isBlurry"]:
            root_cause = "severe_blur_or_lowres"
            root_detail = (
                f"sharp={r0['sharpnessScore']} orig_sharp={orig_q['sharpnessScore']} "
                f"rank_zvis={r0['rank_zvis']} (sharp={r0['rank_sharp']}, blur={r0['rank_blur']}, sp={r0['rank_spatial']})"
            )
        elif r0["glareRatio"] > 0.04 or orig_q["glareRatio"] > 0.04 or "glare" in (gt_entry.get("tags") or []):
            root_cause = "glare_or_holo_or_crop"
            root_detail = (
                f"glare={r0['glareRatio']} area={area_frac:.2f} src={det.get('source')} "
                f"rank_zvis={r0['rank_zvis']} (sharp={r0['rank_sharp']}, blur={r0['rank_blur']}, sp={r0['rank_spatial']})"
            )
        else:
            root_cause = "hard_visual_or_framing"
            root_detail = (
                f"src={det.get('source')} conf={det.get('confidence')} area={area_frac:.2f} aspect={aspect:.2f} "
                f"rank_zvis={r0['rank_zvis']} raw_best_rank={best_raw['rank_zvis']}@{best_raw_deg}deg"
            )

    return {
        "image_id": img_id,
        "bucket": fail["bucket"],
        "sub_bucket": fail.get("sub_bucket"),
        "source_dataset": gt_entry.get("source"),
        "path": gt_entry.get("path"),
        "notes": gt_entry.get("notes", ""),
        "tags": gt_entry.get("tags", []),
        "ring_aligned": ring_aligned,
        "expected": fail["expected"],
        "r7_pred1": {
            "id": r7_pred1_id,
            "name": r7_pred1.get("name"),
            "score": r7_pred1.get("score"),
            "signals": r7_pred1.get("signals"),
        },
        "r7_failure_category": fail.get("failure_category"),
        "r7_gallery_cos": round(r7_gal_cos, 4),
        "r7_same_species": r7_same_species,
        "orig_size": [orig_w, orig_h],
        "orig_quality": orig_q,
        "detection": {
            "source": det.get("source"),
            "confidence": det.get("confidence"),
            "fallback": det.get("fallback"),
            "quad_w": round(q_w, 1),
            "quad_h": round(q_h, 1),
            "area_frac": round(area_frac, 3),
            "aspect": round(aspect, 3),
            "dist_center": round(dist_c, 3),
            "edges_hit": edges_hit,
            "quad": det["quad"],
        },
        "crop_0": r0,
        "crop_orients_summary": {
            deg_s: {
                "rank_zvis": v["rank_zvis"],
                "exp_zvis": v["exp_zvis"],
                "top1_id": v["top1_id"],
                "top1_zvis": v["top1_zvis"],
                "rank_sharp": v["rank_sharp"],
                "rank_blur": v["rank_blur"],
                "rank_spatial": v["rank_spatial"],
            }
            for deg_s, v in crop_orients.items()
        },
        "quad_roll_90_270": {
            deg_s: {
                "rank_zvis": v["rank_zvis"],
                "exp_zvis": v["exp_zvis"],
                "top1_id": v["top1_id"],
                "top1_zvis": v["top1_zvis"],
            }
            for deg_s, v in quad_roll_orients.items()
        },
        "rot_det_90_270": {
            deg_s: {
                "rank_zvis": v["rank_zvis"],
                "exp_zvis": v["exp_zvis"],
                "top1_id": v["top1_id"],
                "top1_zvis": v["top1_zvis"],
                "det_source": v.get("det_source"),
                "det_conf": v.get("det_conf"),
            }
            for deg_s, v in rot_det_orients.items()
        },
        "raw_orients_summary": {
            deg_s: {
                "rank_zvis": v["rank_zvis"],
                "exp_zvis": v["exp_zvis"],
                "top1_id": v["top1_id"],
                "top1_zvis": v["top1_zvis"],
            }
            for deg_s, v in raw_orients.items()
        },
        "blind_4way_crop_pick": {
            "picked_deg": blind_crop_deg,
            "picked_top1_id": blind_crop["top1_id"],
            "picked_top1_zvis": blind_crop["top1_zvis"],
            "picked_hits_expected": blind_crop["top1_id"] == expected_id,
            "gain_over_0_zvis": round(blind_crop["top1_zvis"] - r0["top1_zvis"], 3),
        },
        "ocr_245": {
            "rawName": ocr_245.get("rawName", ""),
            "normalizedSerial": ocr_245.get("normalizedSerial", ""),
            "skipped": ocr_245.get("skippedLowSharpness", False),
        },
        "ocr_490": (
            {
                "rawName": ocr_490.get("rawName", ""),
                "normalizedSerial": ocr_490.get("normalizedSerial", ""),
                "skipped": ocr_490.get("skippedLowSharpness", False),
            }
            if ocr_490 is not None
            else None
        ),
        "root_cause": root_cause,
        "root_detail": root_detail,
    }


def diagnose_multicard_image(
    rec: CardRecognizer,
    gt_entry: dict[str, Any],
) -> dict[str, Any]:
    img_id = gt_entry["id"]
    img_path = REPO_ROOT / gt_entry["path"]
    expected_ids = list(gt_entry["card_ids"])
    expected_names = list(gt_entry.get("expected_names") or [""] * len(expected_ids))
    expected_serials = list(gt_entry.get("expected_serials") or [""] * len(expected_ids))

    with Image.open(img_path) as raw:
        orig_img = ImageOps.exif_transpose(raw).convert("RGB")
    orig_w, orig_h = orig_img.size

    dets = rec.detect_cards(orig_img, max_cards=16, assume_single_card=False, ring_aligned=False)

    # Identify every detected crop with full pipeline AND compute ranks for all expected IDs
    det_reports = []
    matched_expected: set[str] = set()
    for i, det in enumerate(dets):
        quad = np.asarray(det["quad"], dtype=np.float64)
        crop = det["crop"]
        area_frac, aspect, dist_c = _quad_metrics_orig(quad, orig_w, orig_h)
        q_w = float(0.5 * (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])))
        q_h = float(0.5 * (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])))
        ident = rec.identify_card(crop, top_k=5, use_ocr=True)
        top1 = ident["candidates"][0] if ident["candidates"] else {}
        top5_ids = [c["id"] for c in ident["candidates"][:5]]
        hit = top1.get("id") in expected_ids
        if hit:
            matched_expected.add(top1["id"])

        # Find which expected ID ranks highest visually on this crop (at 0 and 180)
        best_exp_match = None
        for eid, ename in zip(expected_ids, expected_names):
            r0 = analyze_visual_ranks(rec, crop, eid)
            if best_exp_match is None or r0["rank_zvis"] < best_exp_match["rank_zvis"]:
                best_exp_match = {
                    "expected_id": eid,
                    "expected_name": ename,
                    "rank_zvis": r0["rank_zvis"],
                    "exp_zvis": r0["exp_zvis"],
                    "rank_sharp": r0["rank_sharp"],
                    "rank_blur": r0["rank_blur"],
                    "rank_spatial": r0["rank_spatial"],
                    "gal_cos_vs_top1": r0["gallery_cos_exp_vs_top1"],
                    "same_species": r0["same_species_as_top1"],
                }

        # For missed crops, also check 90/180/270 rotations & 490px OCR
        rot_check = None
        if not hit and best_exp_match is not None:
            eid = best_exp_match["expected_id"]
            orients = _check_4_orientations(rec, crop, eid)
            rot_check = {
                d: {"rank_zvis": v["rank_zvis"], "exp_zvis": v["exp_zvis"], "top1_id": v["top1_id"], "top1_zvis": v["top1_zvis"]}
                for d, v in orients.items()
            }

        det_reports.append(
            {
                "det_idx": i,
                "source": det.get("source"),
                "confidence": det.get("confidence"),
                "quad_w": round(q_w, 1),
                "quad_h": round(q_h, 1),
                "area_frac": round(area_frac, 4),
                "aspect": round(aspect, 3),
                "center_xy_norm": [
                    round(float(quad[:, 0].mean()) / orig_w, 3),
                    round(float(quad[:, 1].mean()) / orig_h, 3),
                ],
                "top1_id": top1.get("id"),
                "top1_name": top1.get("name"),
                "top1_score": top1.get("score"),
                "top1_signals": top1.get("signals"),
                "top5_ids": top5_ids,
                "ocr": ident.get("ocr"),
                "hit_expected": hit,
                "closest_expected": best_exp_match,
                "rot_check_if_miss": rot_check,
            }
        )

    missing_cards = [
        {"id": eid, "name": ename, "serial": eser}
        for eid, ename, eser in zip(expected_ids, expected_names, expected_serials)
        if eid not in matched_expected
    ]

    return {
        "image_id": img_id,
        "path": gt_entry["path"],
        "notes": gt_entry.get("notes", ""),
        "orig_size": [orig_w, orig_h],
        "expected_count": len(expected_ids),
        "detected_count": len(dets),
        "matched_count": len(matched_expected),
        "missing_cards": missing_cards,
        "detections": det_reports,
    }


def main() -> None:
    t0 = time.perf_counter()
    report_r7 = json.loads(REPORT_R7_PATH.read_text(encoding="utf-8"))
    gt_list = json.loads(GT_V2_PATH.read_text(encoding="utf-8"))
    gt_by_id = {x["id"]: x for x in gt_list}

    rec = CardRecognizer()
    failures = report_r7["failures"]

    single_rw_fails = [f for f in failures if f["bucket"] == "real_wild" and f.get("sub_bucket") == "single"]
    gauntlet_fails = [f for f in failures if f["bucket"] == "webcam_blur_gauntlet"]
    syn_la_fails = [f for f in failures if f["bucket"] == "synthetic_stress"]
    mc_img_ids = sorted({f["image_id"] for f in failures if f.get("sub_bucket") == "multi_card"})

    print(
        f"Diagnosing: {len(single_rw_fails)} real_wild singles, "
        f"{len(gauntlet_fails)} webcam_blur_gauntlet, "
        f"{len(syn_la_fails)} synthetic_stress, "
        f"{len(mc_img_ids)} multi_card images ({mc_img_ids})..."
    )

    rw_results = []
    for i, f in enumerate(single_rw_fails, 1):
        res = diagnose_single_failure(rec, f, gt_by_id[f["image_id"]])
        rw_results.append(res)
        print(
            f"  [RW {i:02d}/{len(single_rw_fails)}] {res['image_id']:12s} exp={res['expected']['id']:12s} "
            f"-> {res['root_cause']:28s} | {res['root_detail']}"
        )

    gnt_results = []
    for i, f in enumerate(gauntlet_fails, 1):
        res = diagnose_single_failure(rec, f, gt_by_id[f["image_id"]])
        gnt_results.append(res)
        print(
            f"  [GNT {i:02d}/{len(gauntlet_fails)}] {res['image_id']:12s} exp={res['expected']['id']:12s} "
            f"-> {res['root_cause']:28s} | {res['root_detail']}"
        )

    syn_results = []
    for f in syn_la_fails:
        res = diagnose_single_failure(rec, f, gt_by_id[f["image_id"]])
        syn_results.append(res)
        print(
            f"  [SYN] {res['image_id']:12s} exp={res['expected']['id']:12s} "
            f"-> {res['root_cause']:28s} | {res['root_detail']}"
        )

    mc_results = []
    for img_id in mc_img_ids:
        res = diagnose_multicard_image(rec, gt_by_id[img_id])
        mc_results.append(res)
        print(
            f"  [MC] {img_id}: {res['matched_count']}/{res['expected_count']} matched "
            f"(detected={res['detected_count']}), missing={[m['id'] for m in res['missing_cards']]}"
        )
        for d in res["detections"]:
            if not d["hit_expected"]:
                ce = d["closest_expected"]
                print(
                    f"       miss det#{d['det_idx']} pred={d['top1_id']} ({d['top1_name']}) "
                    f"aspect={d['aspect']} area={d['area_frac']} "
                    f"closest_exp={ce['expected_id']} ({ce['expected_name']}) rank_zvis={ce['rank_zvis']} "
                    f"gal_cos={ce['gal_cos_vs_top1']} same_sp={ce['same_species']} ocr={d['ocr'].get('normalizedSerial')!r}"
                )

    rw_counts = Counter(r["root_cause"] for r in rw_results)
    gnt_counts = Counter(r["root_cause"] for r in gnt_results)

    # Count how many 90/270 blind picks actually rescue real_wild failures
    blind_90_270_rescues = [
        r["image_id"]
        for r in rw_results
        if r["blind_4way_crop_pick"]["picked_deg"] in (90, 270)
        and r["blind_4way_crop_pick"]["picked_hits_expected"]
    ]
    blind_180_rescues = [
        r["image_id"]
        for r in rw_results
        if r["blind_4way_crop_pick"]["picked_deg"] == 180
        and r["blind_4way_crop_pick"]["picked_hits_expected"]
    ]
    ocr_490_gains = [
        r["image_id"]
        for r in rw_results
        if r.get("ocr_490")
        and r["ocr_490"]["normalizedSerial"]
        and not r["ocr_245"]["normalizedSerial"]
    ]

    summary = {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsedSec": round(time.perf_counter() - t0, 2),
        "counts": {
            "real_wild_single_total_failures": len(rw_results),
            "real_wild_single_by_root_cause": dict(rw_counts),
            "webcam_blur_gauntlet_total_failures": len(gnt_results),
            "webcam_blur_gauntlet_by_root_cause": dict(gnt_counts),
            "multi_card_images": len(mc_results),
            "multi_card_total_misses": sum(len(m["missing_cards"]) for m in mc_results),
            "real_wild_blind_4way_90_270_crop_rescues": blind_90_270_rescues,
            "real_wild_blind_4way_180_crop_rescues": blind_180_rescues,
            "ocr_490_unlocked_serial_ids": ocr_490_gains,
        },
        "real_wild_single": rw_results,
        "webcam_blur_gauntlet": gnt_results,
        "synthetic_stress": syn_results,
        "multi_card": mc_results,
    }

    OUT_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary["counts"], indent=2))
    print(f"Saved report to {OUT_JSON_PATH} ({OUT_JSON_PATH.stat().st_size / 1024:.1f} KB) in {summary['elapsedSec']}s")


if __name__ == "__main__":
    main()
