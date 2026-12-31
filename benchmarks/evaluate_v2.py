#!/usr/bin/env python3
"""V2 reproducible benchmark harness for PokéVault V2.

Dynamically merges:
  - `benchmarks/ground_truth.json` (V1 real_wild + synthetic_stress)
  - `benchmarks/wild_sources_manifest_v2.json` (optional, deduped by SHA-256)
  - `benchmarks/gauntlet_manifest.json` (100 webcam/blur torture cases)
into `benchmarks/ground_truth_v2.json`, then evaluates `CardRecognizer` with
strictly separated buckets and raw, unfiltered denominators:

  1. `real_wild_all` (disjointly broken into `real_wild_sharp` vs `real_wild_blurry_hard`)
  2. `webcam_blur_gauntlet` (all 6 sub-buckets broken down individually + ring_aligned split)
  3. `look_alike_traps` (V1 synthetic look-alikes + gauntlet look_alike_blur, separate & combined)
  4. `multi_card` (`real_wild` vs `synthetic_stress`, strictly separate)

Writes `benchmarks/reports/v2_round_<N>.json` and `benchmarks/reports/v2_summary.json`.
Optional `--export-summary docs/data/benchmark-summary.json` preserves Round 1-4
history inside `"rounds"` while adding V2 Round N entries containing `"v2"`.

Usage:
    python benchmarks/evaluate_v2.py --round 4 --label "V1 Baseline on V2 Gauntlet" --bucket webcam_blur_gauntlet
    python benchmarks/evaluate_v2.py --round 5 --label "V2 Round 5" --bucket all --export-summary docs/data/benchmark-summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
GT_V1_PATH = REPO_ROOT / "benchmarks" / "ground_truth.json"
WILD_V2_PATH = REPO_ROOT / "benchmarks" / "wild_sources_manifest_v2.json"
GAUNTLET_PATH = REPO_ROOT / "benchmarks" / "gauntlet_manifest.json"
GT_V2_PATH = REPO_ROOT / "benchmarks" / "ground_truth_v2.json"
REPORTS_DIR = REPO_ROOT / "benchmarks" / "reports"
V2_SUMMARY_PATH = REPORTS_DIR / "v2_summary.json"

GAUNTLET_SUB_BUCKETS = [
    "webcam_320p",
    "defocus_r4",
    "defocus_r6",
    "motion_blur",
    "bad_framing_glare",
    "look_alike_blur",
]

BLURRY_HARD_TAGS = {
    "blurry",
    "low_res",
    "dark",
    "motion_blur",
    "defocus",
    "out_of_focus",
    "webcam",
}

DEFAULT_SHARPNESS_THRESHOLD = 120.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_entries(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "items" in data:
        return list(data["items"])
    return list(data)


def merge_ground_truth_v2(out_path: Path = GT_V2_PATH) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge V1 + optional V2 wild + gauntlet manifests, deduplicating by SHA-256."""
    sources: list[tuple[str, Path]] = [
        ("v1_ground_truth", GT_V1_PATH),
        ("wild_sources_manifest_v2", WILD_V2_PATH),
        ("gauntlet_manifest", GAUNTLET_PATH),
    ]
    merged: list[dict[str, Any]] = []
    seen_sha: dict[str, str] = {}
    seen_ids: set[str] = set()
    stats: dict[str, Any] = {
        "sources": {},
        "duplicatesDroppedBySha": 0,
        "duplicatesDroppedById": 0,
        "missingFiles": 0,
    }

    for label, path in sources:
        if not path.exists():
            stats["sources"][label] = {"present": False, "loaded": 0, "kept": 0}
            continue
        entries = _load_entries(path)
        kept = 0
        for raw_entry in entries:
            entry = dict(raw_entry)
            eid = str(entry.get("id", ""))
            if eid in seen_ids:
                stats["duplicatesDroppedById"] += 1
                continue

            raw_path = str(entry.get("path") or "").strip()
            img_path = REPO_ROOT / raw_path if raw_path else None
            sha = entry.get("sha256")
            if not sha:
                if img_path is not None and img_path.is_file():
                    sha = _sha256_file(img_path)
                    entry["sha256"] = sha
                else:
                    stats["missingFiles"] += 1
            if sha:
                if sha in seen_sha:
                    stats["duplicatesDroppedBySha"] += 1
                    continue
                seen_sha[sha] = eid

            seen_ids.add(eid)
            merged.append(entry)
            kept += 1
        stats["sources"][label] = {"present": True, "loaded": len(entries), "kept": kept}

    stats["totalMerged"] = len(merged)
    stats["activeMerged"] = sum(1 for x in merged if not x.get("excluded", False))
    stats["excludedMerged"] = sum(1 for x in merged if x.get("excluded", False))
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged, stats


def compute_image_stats(pil_img: Image.Image) -> dict[str, Any]:
    """Pure-NumPy Laplacian variance sharpness (native & 480px) + brightness."""
    gray_native = np.asarray(pil_img.convert("L"), dtype=np.float32)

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

    w, h = pil_img.size
    scale = 480.0 / float(max(w, h))
    nw, nh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    gray_480 = np.asarray(
        pil_img.convert("L").resize((nw, nh), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    return {
        "width": w,
        "height": h,
        "sharpness_native": round(_lap_var(gray_native), 2),
        "sharpness_norm480": round(_lap_var(gray_480), 2),
        "brightness_mean": round(float(np.mean(gray_native)), 2),
    }


def _normalize_crop_item(item: Any) -> tuple[Image.Image | None, dict[str, Any]]:
    if isinstance(item, Image.Image):
        return item, {}
    if isinstance(item, dict):
        for key in ("crop_pil", "crop", "image", "pil"):
            if key in item and isinstance(item[key], Image.Image):
                return item[key], item
    return None, {"raw": str(type(item))}


def _call_detect(
    rec: Any,
    pil_img: Image.Image,
    is_multi: bool,
    ring_aligned: bool,
) -> tuple[list[Any], bool]:
    """Call rec.detect_cards, passing ring_aligned=True if supported by signature."""
    fn = rec.detect_cards
    params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {}
    if "assume_single_card" in params:
        kwargs["assume_single_card"] = not is_multi
    elif "assumeSingleCard" in params:
        kwargs["assumeSingleCard"] = not is_multi
    if "max_cards" in params:
        kwargs["max_cards"] = 16 if is_multi else 1
    elif "maxCards" in params:
        kwargs["maxCards"] = 16 if is_multi else 1

    ring_supported = False
    if "ring_aligned" in params:
        ring_supported = True
        kwargs["ring_aligned"] = ring_aligned
    elif "ringAligned" in params:
        ring_supported = True
        kwargs["ringAligned"] = ring_aligned

    return fn(pil_img, **kwargs), ring_supported


def _call_identify(
    rec: Any,
    crop_pil: Image.Image,
    phash_only: bool,
    no_ocr: bool,
) -> dict[str, Any]:
    fn = rec.identify_card
    params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {}
    if "top_k" in params:
        kwargs["top_k"] = 5
    elif "topK" in params:
        kwargs["topK"] = 5
    if phash_only:
        if "force_phash_only" in params:
            kwargs["force_phash_only"] = True
        elif "phash_only" in params:
            kwargs["phash_only"] = True
        elif "use_phash_only" in params:
            kwargs["use_phash_only"] = True
        if "use_ocr" in params:
            kwargs["use_ocr"] = False
    elif no_ocr and "use_ocr" in params:
        kwargs["use_ocr"] = False
    return fn(crop_pil, **kwargs)


def _norm_str(s: str | None) -> str:
    if not s:
        return ""
    return "".join(ch for ch in s.lower() if ch.isalnum())


def _norm_serial(s: str | None) -> str:
    if not s:
        return ""
    left = s.split("/")[0].strip()
    alnum = _norm_str(left)
    return alnum.lstrip("0") or alnum


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def _classify_failure(
    expected_id: str,
    expected_name: str,
    expected_serial: str,
    sub_bucket: str,
    candidates: list[dict[str, Any]],
    ocr_info: dict[str, Any],
    error_msg: str | None,
    missed_quad: bool,
) -> str:
    if error_msg:
        return "timeout/error"
    if missed_quad or not candidates:
        return "missed_quad"
    top1 = candidates[0]
    top1_name = _norm_str(top1.get("name"))
    exp_name_norm = _norm_str(expected_name)
    exp_serial_norm = _norm_serial(expected_serial)
    ocr_serial = _norm_serial(ocr_info.get("normalizedSerial") or ocr_info.get("rawSerial"))
    top5_ids = [c.get("id") for c in candidates[:5]]

    if top1_name and exp_name_norm and (
        top1_name == exp_name_norm or exp_name_norm in top1_name or top1_name in exp_name_norm
    ):
        if ocr_serial != exp_serial_norm and expected_id in top5_ids:
            return "ocr_miss"
        return "wrong_look_alike"
    if sub_bucket in ("look_alike", "look_alike_blur"):
        return "wrong_look_alike"
    if expected_id in top5_ids and ocr_serial != exp_serial_norm:
        return "ocr_miss"
    return "wrong_artwork"


def _eval_single_entry(
    entry: dict[str, Any],
    rec: Any,
    phash_only: bool,
    no_ocr: bool,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Run inference once on a single/look_alike/gauntlet entry."""
    img_path = REPO_ROOT / str(entry["path"])
    expected_id = entry["card_ids"][0]
    expected_name = (entry.get("expected_names") or [""])[0]
    expected_serial = (entry.get("expected_serials") or [""])[0]
    tags = list(entry.get("tags") or [])
    ring_aligned = bool(entry.get("ring_aligned", False))

    t0 = time.perf_counter()
    error_msg: str | None = None
    candidates: list[dict[str, Any]] = []
    ocr_info: dict[str, Any] = {}
    warned = False
    warn_reason: str | None = None
    missed_quad = False
    ring_supported = False
    img_stats: dict[str, Any] = {}
    nr_meta: dict[str, Any] = {}
    ver_meta: dict[str, Any] = {}
    marks_meta: dict[str, Any] = {}
    qr_meta: dict[str, Any] = {}

    try:
        with Image.open(img_path) as raw:
            pil_img = ImageOps.exif_transpose(raw).convert("RGB")
        img_stats = compute_image_stats(pil_img)
        crops, ring_supported = _call_detect(rec, pil_img, is_multi=False, ring_aligned=ring_aligned)
        if not crops:
            missed_quad = True
        else:
            crop_pil, _ = _normalize_crop_item(crops[0])
            if crop_pil is None:
                missed_quad = True
            else:
                res = _call_identify(rec, crop_pil, phash_only=phash_only, no_ocr=no_ocr)
                candidates = list(res.get("candidates") or [])
                ocr_info = dict(res.get("ocr") or {})
                warned = bool(res.get("lookAlikeWarning"))
                warn_reason = res.get("lookAlikeReason")
                nr_meta = dict(res.get("numberReader") or {})
                ver_meta = dict(res.get("verifier") or {})
                marks_meta = dict(res.get("marks") or {})
                qr_meta = dict(res.get("quadRescue") or {})
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if elapsed_ms > timeout_s * 1000.0 and error_msg is None:
        error_msg = f"Timeout>{timeout_s}s ({elapsed_ms:.0f}ms)"

    pred_ids = [c.get("id") for c in candidates]
    hit1 = bool(pred_ids) and pred_ids[0] == expected_id and error_msg is None and not missed_quad
    hit3 = expected_id in pred_ids[:3] and error_msg is None and not missed_quad
    hit5 = expected_id in pred_ids[:5] and error_msg is None and not missed_quad

    exp_ser_norm = _norm_serial(expected_serial)
    ocr_ser_norm = _norm_serial(ocr_info.get("normalizedSerial") or ocr_info.get("rawSerial"))
    ocr_serial_exact = bool(exp_ser_norm and ocr_ser_norm and exp_ser_norm == ocr_ser_norm)

    failure_record: dict[str, Any] | None = None
    if not hit1:
        top3_summary = [
            {
                "id": c.get("id"),
                "name": c.get("name"),
                "localId": c.get("localId"),
                "setId": c.get("setId"),
                "score": round(float(c.get("score", 0.0)), 4),
                "signals": c.get("signals", {}),
            }
            for c in candidates[:3]
        ]
        gap = (
            round(float(candidates[0].get("score", 0.0)) - float(candidates[1].get("score", 0.0)), 4)
            if len(candidates) >= 2
            else 0.0
        )
        cat = _classify_failure(
            expected_id,
            expected_name,
            expected_serial,
            str(entry.get("sub_bucket", "")),
            candidates,
            ocr_info,
            error_msg,
            missed_quad,
        )
        failure_record = {
            "image_id": entry["id"],
            "bucket": entry["bucket"],
            "sub_bucket": entry.get("sub_bucket"),
            "split": entry.get("split"),
            "ring_aligned": ring_aligned,
            "expected": {
                "id": expected_id,
                "name": expected_name,
                "serial": expected_serial,
            },
            "predicted_top3": top3_summary,
            "score_gap": gap,
            "look_alike_warning": warned,
            "look_alike_reason": warn_reason,
            "ocr_output": ocr_info,
            "blur_sharpness": img_stats,
            "tags": tags,
            "latency_ms": round(elapsed_ms, 2),
            "failure_category": cat,
            "error": error_msg,
        }

    return {
        "entry": entry,
        "hit1": hit1,
        "hit3": hit3,
        "hit5": hit5,
        "warned": warned,
        "ocr_serial_exact": ocr_serial_exact,
        "elapsed_ms": elapsed_ms,
        "img_stats": img_stats,
        "ring_supported": ring_supported,
        "nr_meta": nr_meta,
        "ver_meta": ver_meta,
        "marks_meta": marks_meta,
        "qr_meta": qr_meta,
        "failure": failure_record,
    }


def _aggregate_singles(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    top1 = sum(1 for r in records if r["hit1"])
    top3 = sum(1 for r in records if r["hit3"])
    top5 = sum(1 for r in records if r["hit5"])
    warned = sum(1 for r in records if r["warned"])
    ocr_ser = sum(1 for r in records if r["ocr_serial_exact"])
    latencies = [r["elapsed_ms"] for r in records]
    sharp_vals = [
        float(r["img_stats"]["sharpness_norm480"])
        for r in records
        if r["img_stats"] and "sharpness_norm480" in r["img_stats"]
    ]
    fail_cats = Counter(r["failure"]["failure_category"] for r in records if r["failure"] is not None)
    by_tag: dict[str, dict[str, Any]] = defaultdict(lambda: {"total": 0, "top1": 0, "top3": 0, "top5": 0})
    for r in records:
        for tag in r["entry"].get("tags") or []:
            st = by_tag[tag]
            st["total"] += 1
            if r["hit1"]:
                st["top1"] += 1
            if r["hit3"]:
                st["top3"] += 1
            if r["hit5"]:
                st["top5"] += 1
    by_tag_out = {
        tag: {
            **by_tag[tag],
            "top1Rate": round(by_tag[tag]["top1"] / by_tag[tag]["total"], 4) if by_tag[tag]["total"] else 0.0,
            "top3Rate": round(by_tag[tag]["top3"] / by_tag[tag]["total"], 4) if by_tag[tag]["total"] else 0.0,
        }
        for tag in sorted(by_tag)
    }

    return {
        "total": total,
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "top1Rate": round(top1 / total, 4) if total else 0.0,
        "top3Rate": round(top3 / total, 4) if total else 0.0,
        "top5Rate": round(top5 / total, 4) if total else 0.0,
        "serialExact": top1,
        "serialExactRate": round(top1 / total, 4) if total else 0.0,
        "ocrSerialExact": ocr_ser,
        "ocrSerialExactRate": round(ocr_ser / total, 4) if total else 0.0,
        "warningCount": warned,
        "warningRecall": round(warned / total, 4) if total else 0.0,
        "medianLatencyMs": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95LatencyMs": _percentile(latencies, 0.95),
        "medianSharpnessNorm480": round(statistics.median(sharp_vals), 2) if sharp_vals else 0.0,
        "failureCategories": dict(fail_cats),
        "byTag": by_tag_out,
    }


def _eval_multi_entries(
    entries: list[dict[str, Any]],
    rec: Any,
    phash_only: bool,
    no_ocr: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    expected_total = 0
    detected_total = 0
    matched_total = 0
    crop_hits_capped = 0
    latencies: list[float] = []
    failures: list[dict[str, Any]] = []

    for entry in entries:
        img_path = REPO_ROOT / str(entry["path"])
        gt_ids = list(entry["card_ids"])
        gt_remaining = Counter(gt_ids)
        expected_total += len(gt_ids)
        tags = list(entry.get("tags") or [])
        t0 = time.perf_counter()
        error_msg: str | None = None
        detected_top1: list[tuple[str | None, list[dict[str, Any]], dict[str, Any]]] = []
        img_stats: dict[str, Any] = {}

        try:
            with Image.open(img_path) as raw:
                pil_img = ImageOps.exif_transpose(raw).convert("RGB")
            img_stats = compute_image_stats(pil_img)
            crops, _ = _call_detect(rec, pil_img, is_multi=True, ring_aligned=False)
            for crop_item in crops:
                crop_pil, _ = _normalize_crop_item(crop_item)
                if crop_pil is None:
                    continue
                res = _call_identify(rec, crop_pil, phash_only=phash_only, no_ocr=no_ocr)
                cands = list(res.get("candidates") or [])
                top_id = cands[0].get("id") if cands else None
                detected_top1.append((top_id, cands, dict(res.get("ocr") or {})))
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)
        detected_total += len(detected_top1)
        crop_hits_capped += min(len(detected_top1), len(gt_ids))

        matched_this = 0
        wrong_crops = []
        for top_id, cands, ocr_info in detected_top1:
            if top_id and gt_remaining[top_id] > 0:
                gt_remaining[top_id] -= 1
                matched_this += 1
            else:
                wrong_crops.append((top_id, cands, ocr_info))
        matched_total += matched_this

        missing_gt = list(gt_remaining.elements())
        for idx_m, miss_id in enumerate(missing_gt):
            if idx_m < len(wrong_crops) and not error_msg:
                _, cands, ocr_info = wrong_crops[idx_m]
                cat = _classify_failure(miss_id, "", "", "multi_card", cands, ocr_info, None, False)
                top3_sum = [
                    {
                        "id": c.get("id"),
                        "name": c.get("name"),
                        "localId": c.get("localId"),
                        "setId": c.get("setId"),
                        "score": round(float(c.get("score", 0.0)), 4),
                        "signals": c.get("signals", {}),
                    }
                    for c in cands[:3]
                ]
                gap = (
                    round(float(cands[0].get("score", 0.0)) - float(cands[1].get("score", 0.0)), 4)
                    if len(cands) >= 2
                    else 0.0
                )
            else:
                cat = "timeout/error" if error_msg else "missed_quad"
                top3_sum = []
                ocr_info = {}
                gap = 0.0
            failures.append({
                "image_id": entry["id"],
                "bucket": entry["bucket"],
                "sub_bucket": "multi_card",
                "split": entry.get("split"),
                "ring_aligned": False,
                "expected": {"id": miss_id, "name": "", "serial": ""},
                "predicted_top3": top3_sum,
                "score_gap": gap,
                "look_alike_warning": False,
                "ocr_output": ocr_info,
                "blur_sharpness": img_stats,
                "tags": tags,
                "latency_ms": round(elapsed_ms, 2),
                "failure_category": cat,
                "error": error_msg,
            })

    summary = {
        "multiCardImages": len(entries),
        "expectedTotal": expected_total,
        "detectedTotal": detected_total,
        "matchedTotal": matched_total,
        "recall": round(matched_total / expected_total, 4) if expected_total else 0.0,
        "precision": round(matched_total / detected_total, 4) if detected_total else 0.0,
        "cropRecall": round(crop_hits_capped / expected_total, 4) if expected_total else 0.0,
        "top1AmongDetected": round(matched_total / crop_hits_capped, 4) if crop_hits_capped else 0.0,
        "medianLatencyMs": round(statistics.median(latencies), 2) if latencies else 0.0,
        "failureCategories": dict(Counter(f["failure_category"] for f in failures)),
    }
    return summary, failures


def _is_blurry_hard_real_wild(record: dict[str, Any], sharp_threshold: float) -> bool:
    tags = set(record["entry"].get("tags") or [])
    if tags & BLURRY_HARD_TAGS:
        return True
    st = record.get("img_stats") or {}
    w = int(st.get("width") or 0)
    h = int(st.get("height") or 0)
    if (w and h) and (min(w, h) < 400 or max(w, h) < 480):
        return True
    if "sharpness_norm480" in st and float(st["sharpness_norm480"]) < sharp_threshold:
        return True
    return False


def _update_summary_file(summary_path: Path, round_entry: dict[str, Any], notes: list[str], preserve_existing: bool = True) -> dict[str, Any]:
    if preserve_existing and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {"updatedAt": "", "rounds": [], "notes": []}

    rounds = [r for r in summary.get("rounds", []) if r.get("round") != round_entry["round"]]
    rounds.append(round_entry)
    rounds.sort(key=lambda r: r.get("round", 0))
    summary["rounds"] = rounds
    summary["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    existing_notes = list(summary.get("notes") or [])
    for n in notes:
        if n not in existing_notes:
            existing_notes.append(n)
    summary["notes"] = existing_notes
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _print_summary(round_num: int, label: str, payload: dict[str, Any]) -> None:
    print(f"\n=== V2 Benchmark Round {round_num}: {label} ({payload['mode']}) ===")

    rw = payload.get("real_wild_all") or {}
    if rw.get("total"):
        print(
            f"\n[1. real_wild_all] N={rw['total']} | "
            f"Top-1: {rw['top1']}/{rw['total']} ({rw['top1Rate']*100:.1f}%) | "
            f"Top-3: {rw['top3']}/{rw['total']} ({rw['top3Rate']*100:.1f}%) | "
            f"Top-5: {rw['top5']}/{rw['total']} ({rw['top5Rate']*100:.1f}%) | "
            f"med={rw['medianLatencyMs']}ms"
        )
        sh = payload.get("real_wild_sharp") or {}
        bh = payload.get("real_wild_blurry_hard") or {}
        print(
            f"  sharp N={sh.get('total', 0)}: Top-1 {sh.get('top1', 0)}/{sh.get('total', 0)} ({sh.get('top1Rate', 0)*100:.1f}%) | "
            f"blurry_hard N={bh.get('total', 0)}: Top-1 {bh.get('top1', 0)}/{bh.get('total', 0)} ({bh.get('top1Rate', 0)*100:.1f}%)"
        )

    gnt = payload.get("webcam_blur_gauntlet") or {}
    if gnt.get("total"):
        print(
            f"\n[2. webcam_blur_gauntlet] N={gnt['total']} | "
            f"Top-1: {gnt['top1']}/{gnt['total']} ({gnt['top1Rate']*100:.1f}%) | "
            f"Top-3: {gnt['top3']}/{gnt['total']} ({gnt['top3Rate']*100:.1f}%) | "
            f"Top-5: {gnt['top5']}/{gnt['total']} ({gnt['top5Rate']*100:.1f}%) | "
            f"med={gnt['medianLatencyMs']}ms"
        )
        for sub in GAUNTLET_SUB_BUCKETS:
            sm = (gnt.get("bySubBucket") or {}).get(sub)
            if sm and sm["total"]:
                print(
                    f"  - {sub:18s}: Top-1 {sm['top1']:2d}/{sm['total']:2d} ({sm['top1Rate']*100:5.1f}%) | "
                    f"Top-3 {sm['top3']:2d}/{sm['total']:2d} ({sm['top3Rate']*100:5.1f}%) | "
                    f"sharp={sm['medianSharpnessNorm480']:6.1f} | fails={sm['failureCategories']}"
                )
        ra = gnt.get("byRingAligned") or {}
        if ra.get("true", {}).get("total") or ra.get("false", {}).get("total"):
            rt, rf = ra.get("true", {}), ra.get("false", {})
            print(
                f"  - ring_aligned=True : Top-1 {rt.get('top1', 0)}/{rt.get('total', 0)} ({rt.get('top1Rate', 0)*100:.1f}%) | "
                f"ring_aligned=False: Top-1 {rf.get('top1', 0)}/{rf.get('total', 0)} ({rf.get('top1Rate', 0)*100:.1f}%) | "
                f"param_supported={payload.get('ringAlignedParamSupported')}"
            )

    la = payload.get("look_alike_traps") or {}
    if any((la.get(k) or {}).get("total") for k in ("v1_synthetic_look_alike", "gauntlet_look_alike_blur")):
        print("\n[3. look_alike_traps]")
        for key in ("v1_synthetic_look_alike", "gauntlet_look_alike_blur", "combined"):
            m = la.get(key) or {}
            if m.get("total"):
                print(
                    f"  - {key:24s}: Top-1 {m['top1']}/{m['total']} ({m['top1Rate']*100:.1f}%) | "
                    f"Top-3 {m['top3']}/{m['total']} ({m['top3Rate']*100:.1f}%) | "
                    f"SerialExact {m['serialExact']}/{m['total']} ({m['serialExactRate']*100:.1f}%) | "
                    f"WarnRecall {m['warningCount']}/{m['total']} ({m['warningRecall']*100:.1f}%)"
                )

    mc = payload.get("multi_card") or {}
    if any((mc.get(k) or {}).get("multiCardImages") for k in ("real_wild", "synthetic_stress")):
        print("\n[4. multi_card] (strictly separated)")
        for key in ("real_wild", "synthetic_stress"):
            m = mc.get(key) or {}
            if m.get("multiCardImages"):
                print(
                    f"  - {key:18s}: {m['multiCardImages']} imgs, {m['matchedTotal']}/{m['expectedTotal']} "
                    f"(recall={m['recall']*100:.1f}%, prec={m['precision']*100:.1f}%, "
                    f"top1_among_det={m['top1AmongDetected']*100:.1f}%)"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PokéVault V2 across strictly separated buckets.")
    parser.add_argument("--round", type=int, default=4, help="Benchmark round number")
    parser.add_argument("--label", type=str, default=None, help="Short human-readable label")
    parser.add_argument("--changes", type=str, default="", help="Description of changes tested")
    parser.add_argument(
        "--bucket",
        choices=["all", "real_wild", "synthetic_stress", "webcam_blur_gauntlet", "look_alike_traps", "multi_card"],
        default="all",
    )
    parser.add_argument("--phash-only", action="store_true", help="Force pHash+color fallback mode")
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap per bucket for quick smoke tests")
    parser.add_argument("--sharpness-threshold", type=float, default=DEFAULT_SHARPNESS_THRESHOLD)
    parser.add_argument("--export-summary", type=Path, default=None, help="Optional path to merge into benchmark-summary.json")
    parser.add_argument("--sync-held-out", action="store_true", help="Also refresh benchmarks/held_out_ids.json")
    args = parser.parse_args()

    merged_items, merge_stats = merge_ground_truth_v2(GT_V2_PATH)
    print(f"Merged ground_truth_v2.json: {merge_stats['activeMerged']} active, {merge_stats['excludedMerged']} excluded, "
          f"sha_dupes={merge_stats['duplicatesDroppedBySha']}, id_dupes={merge_stats['duplicatesDroppedById']}")

    if args.sync_held_out:
        held_ids = sorted({str(c) for x in merged_items for c in (x.get("card_ids") or []) if c})
        held_path = REPO_ROOT / "benchmarks" / "held_out_ids.json"
        held_path.write_text(json.dumps(held_ids, indent=2), encoding="utf-8")
        print(f"Synced {len(held_ids)} unique IDs -> {held_path}")

    active = [x for x in merged_items if not x.get("excluded", False)]

    # Decide which images actually need inference (run each selected image at most once)
    rw_singles = [x for x in active if x["bucket"] == "real_wild" and x.get("sub_bucket") in ("single", "look_alike")]
    rw_multis = [x for x in active if x["bucket"] == "real_wild" and x.get("sub_bucket") == "multi_card"]
    ss_singles = [x for x in active if x["bucket"] == "synthetic_stress" and x.get("sub_bucket") in ("single", "look_alike")]
    ss_look_alikes = [x for x in ss_singles if x.get("sub_bucket") == "look_alike"]
    ss_multis = [x for x in active if x["bucket"] == "synthetic_stress" and x.get("sub_bucket") == "multi_card"]
    gnt_all = [x for x in active if x["bucket"] == "webcam_blur_gauntlet"]
    gnt_look_alikes = [x for x in gnt_all if x.get("sub_bucket") == "look_alike_blur"]

    selected_singles: list[dict[str, Any]] = []
    selected_multis: list[dict[str, Any]] = []
    if args.bucket == "all":
        selected_singles = rw_singles + ss_singles + gnt_all
        selected_multis = rw_multis + ss_multis
    elif args.bucket == "real_wild":
        selected_singles = rw_singles
        selected_multis = rw_multis
    elif args.bucket == "synthetic_stress":
        selected_singles = ss_singles
        selected_multis = ss_multis
    elif args.bucket == "webcam_blur_gauntlet":
        selected_singles = gnt_all
    elif args.bucket == "look_alike_traps":
        selected_singles = ss_look_alikes + gnt_look_alikes
    elif args.bucket == "multi_card":
        selected_multis = rw_multis + ss_multis

    if args.limit > 0:
        selected_singles = selected_singles[: args.limit]
        selected_multis = selected_multis[: args.limit]

    sys.path.insert(0, str(REPO_ROOT))
    try:
        from ml import recognizer as _rec_mod  # type: ignore
    except ImportError as exc:
        print(f"ERROR: Could not import ml.recognizer ({exc}).", file=sys.stderr)
        return 3

    print("Loading Recognizer...")
    if hasattr(_rec_mod, "CardRecognizer"):
        _cls = _rec_mod.CardRecognizer
        rec = _cls.load() if hasattr(_cls, "load") else _cls()
    elif hasattr(_rec_mod, "Recognizer"):
        _cls = _rec_mod.Recognizer
        rec = _cls.load() if hasattr(_cls, "load") else _cls()
    else:
        print("ERROR: ml.recognizer exposes neither CardRecognizer nor Recognizer.", file=sys.stderr)
        return 3

    # Probe ring_aligned parameter support once
    det_params = inspect.signature(rec.detect_cards).parameters
    ring_param_supported = ("ring_aligned" in det_params) or ("ringAligned" in det_params)

    mode = "phash-only" if args.phash_only else ("dinov2+phash (no-ocr)" if args.no_ocr else "full")
    print(f"Evaluating {len(selected_singles)} single/gauntlet images + {len(selected_multis)} multi-card images (mode={mode}, ring_aligned_param={ring_param_supported})...")

    single_results: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(selected_singles, 1):
        res = _eval_single_entry(entry, rec, phash_only=args.phash_only, no_ocr=args.no_ocr)
        single_results[entry["id"]] = res
        if idx % 20 == 0 or idx == len(selected_singles):
            print(f"  progress: {idx}/{len(selected_singles)} single/gauntlet done", flush=True)

    multi_rw_entries = [x for x in selected_multis if x["bucket"] == "real_wild"]
    multi_ss_entries = [x for x in selected_multis if x["bucket"] == "synthetic_stress"]
    multi_rw_summary, multi_rw_fails = _eval_multi_entries(multi_rw_entries, rec, args.phash_only, args.no_ocr) if multi_rw_entries else ({}, [])
    multi_ss_summary, multi_ss_fails = _eval_multi_entries(multi_ss_entries, rec, args.phash_only, args.no_ocr) if multi_ss_entries else ({}, [])

    # Bucket 1: real_wild_all (+ sharp vs blurry_hard)
    rw_recs = [single_results[e["id"]] for e in rw_singles if e["id"] in single_results]
    rw_sharp_recs = [r for r in rw_recs if not _is_blurry_hard_real_wild(r, args.sharpness_threshold)]
    rw_hard_recs = [r for r in rw_recs if _is_blurry_hard_real_wild(r, args.sharpness_threshold)]
    rw_all_metrics = _aggregate_singles(rw_recs) if rw_recs else {}
    rw_sharp_metrics = _aggregate_singles(rw_sharp_recs) if rw_sharp_recs else {}
    rw_hard_metrics = _aggregate_singles(rw_hard_recs) if rw_hard_recs else {}

    # Bucket 2: webcam_blur_gauntlet (+ all 6 sub-buckets + ring_aligned breakdown)
    gnt_recs = [single_results[e["id"]] for e in gnt_all if e["id"] in single_results]
    gnt_metrics: dict[str, Any] = {}
    if gnt_recs:
        gnt_metrics = _aggregate_singles(gnt_recs)
        gnt_metrics["bySubBucket"] = {}
        for sub in GAUNTLET_SUB_BUCKETS:
            sub_recs = [r for r in gnt_recs if r["entry"].get("sub_bucket") == sub]
            sub_m = _aggregate_singles(sub_recs) if sub_recs else {}
            if sub == "webcam_320p" and sub_recs:
                sub_m["byRingAligned"] = {
                    "true": _aggregate_singles([r for r in sub_recs if r["entry"].get("ring_aligned")]),
                    "false": _aggregate_singles([r for r in sub_recs if not r["entry"].get("ring_aligned")]),
                }
            gnt_metrics["bySubBucket"][sub] = sub_m
        gnt_metrics["byRingAligned"] = {
            "true": _aggregate_singles([r for r in gnt_recs if r["entry"].get("ring_aligned")]),
            "false": _aggregate_singles([r for r in gnt_recs if not r["entry"].get("ring_aligned")]),
        }

    # Bucket 3: look_alike_traps (separate & combined)
    la_v1_recs = [single_results[e["id"]] for e in ss_look_alikes if e["id"] in single_results]
    la_gnt_recs = [single_results[e["id"]] for e in gnt_look_alikes if e["id"] in single_results]
    la_metrics = {
        "v1_synthetic_look_alike": _aggregate_singles(la_v1_recs) if la_v1_recs else {},
        "gauntlet_look_alike_blur": _aggregate_singles(la_gnt_recs) if la_gnt_recs else {},
        "combined": _aggregate_singles(la_v1_recs + la_gnt_recs) if (la_v1_recs or la_gnt_recs) else {},
    }

    # Bucket 4: multi_card (strictly separate)
    mc_metrics = {
        "real_wild": multi_rw_summary,
        "synthetic_stress": multi_ss_summary,
    }

    # V1 continuity summary: synthetic_stress overall
    ss_recs = [single_results[e["id"]] for e in ss_singles if e["id"] in single_results]
    ss_metrics = _aggregate_singles(ss_recs) if ss_recs else {}

    all_failures = [r["failure"] for r in single_results.values() if r["failure"] is not None]
    all_failures.extend(multi_rw_fails)
    all_failures.extend(multi_ss_fails)

    sr_vals = list(single_results.values())
    v4_telemetry = {
        "quadRescueTried": sum(1 for r in sr_vals if (r.get("qr_meta") or {}).get("tried")),
        "quadRescueSwapped": sum(1 for r in sr_vals if (r.get("qr_meta") or {}).get("swapped")),
        "numberReaderRan": sum(1 for r in sr_vals if (r.get("nr_meta") or {}).get("ran")),
        "numberReaderAppliedFit": sum(1 for r in sr_vals if (r.get("nr_meta") or {}).get("appliedFit")),
        "numberReaderAppliedFree": sum(1 for r in sr_vals if (r.get("nr_meta") or {}).get("appliedFree")),
        "verifierGeneralRan": sum(1 for r in sr_vals if (r.get("ver_meta") or {}).get("ran") and (r.get("ver_meta") or {}).get("mode") == "general"),
        "verifierSameArtworkRan": sum(1 for r in sr_vals if (r.get("ver_meta") or {}).get("ran") and (r.get("ver_meta") or {}).get("mode") == "same-artwork"),
        "marksChecked": sum(1 for r in sr_vals if (r.get("marks_meta") or {}).get("checked")),
        "marksFirstEdition": sum(1 for r in sr_vals if (r.get("marks_meta") or {}).get("firstEdition")),
        "marksEcardBars": sum(1 for r in sr_vals if (r.get("marks_meta") or {}).get("ecardReading") == "bars"),
        "marksEcardDotCode": sum(1 for r in sr_vals if (r.get("marks_meta") or {}).get("ecardReading") == "dot_code"),
    }

    label = args.label or f"V2 Round {args.round} — {mode}"
    payload: dict[str, Any] = {
        "round": args.round,
        "label": label,
        "mode": mode,
        "bucketFilter": args.bucket,
        "changes": args.changes,
        "createdAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "groundTruthPath": "benchmarks/ground_truth_v2.json",
        "mergeStats": merge_stats,
        "sharpnessThresholdNorm480": args.sharpness_threshold,
        "blurryHardTags": sorted(BLURRY_HARD_TAGS),
        "ringAlignedParamSupported": ring_param_supported,
        "v4Telemetry": v4_telemetry,
        "real_wild_all": rw_all_metrics,
        "real_wild_sharp": rw_sharp_metrics,
        "real_wild_blurry_hard": rw_hard_metrics,
        "webcam_blur_gauntlet": gnt_metrics,
        "look_alike_traps": la_metrics,
        "multi_card": mc_metrics,
        "synthetic_stress": ss_metrics,
        "failures": all_failures,
    }

    _print_summary(args.round, label, payload)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"v2_round_{args.round}.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved V2 report: {report_path}")

    # Compact v2 summary block
    compact_v2 = {
        "bucketFilter": args.bucket,
        "ringAlignedParamSupported": ring_param_supported,
        "real_wild_all": {k: rw_all_metrics.get(k) for k in ("total", "top1", "top3", "top5", "top1Rate", "top3Rate", "serialExact", "medianLatencyMs")} if rw_all_metrics else {},
        "real_wild_sharp": {k: rw_sharp_metrics.get(k) for k in ("total", "top1", "top3", "top1Rate")} if rw_sharp_metrics else {},
        "real_wild_blurry_hard": {k: rw_hard_metrics.get(k) for k in ("total", "top1", "top3", "top1Rate")} if rw_hard_metrics else {},
        "webcam_blur_gauntlet": {
            "total": gnt_metrics.get("total", 0),
            "top1": gnt_metrics.get("top1", 0),
            "top3": gnt_metrics.get("top3", 0),
            "top5": gnt_metrics.get("top5", 0),
            "top1Rate": gnt_metrics.get("top1Rate", 0.0),
            "top3Rate": gnt_metrics.get("top3Rate", 0.0),
            "medianLatencyMs": gnt_metrics.get("medianLatencyMs", 0.0),
            "bySubBucket": {
                sub: {
                    k: (gnt_metrics.get("bySubBucket", {}).get(sub) or {}).get(k, 0)
                    for k in ("total", "top1", "top3", "top5", "top1Rate", "top3Rate")
                }
                for sub in GAUNTLET_SUB_BUCKETS
            },
            "byRingAligned": {
                k: {
                    m: (gnt_metrics.get("byRingAligned", {}).get(k) or {}).get(m, 0)
                    for m in ("total", "top1", "top3", "top1Rate")
                }
                for k in ("true", "false")
            },
        } if gnt_metrics else {},
        "look_alike_traps": {
            k: {
                m: (la_metrics.get(k) or {}).get(m, 0)
                for m in ("total", "top1", "top3", "serialExact", "warningCount", "warningRecall")
            }
            for k in ("v1_synthetic_look_alike", "gauntlet_look_alike_blur", "combined")
        },
        "multi_card": {
            k: {
                m: (mc_metrics.get(k) or {}).get(m, 0)
                for m in ("multiCardImages", "expectedTotal", "detectedTotal", "matchedTotal", "recall", "precision", "top1AmongDetected")
            }
            for k in ("real_wild", "synthetic_stress")
        },
    }

    summary_entry: dict[str, Any] = {
        "round": args.round,
        "label": label,
        "changes": args.changes,
        "v2": compact_v2,
    }
    if rw_all_metrics:
        summary_entry["real_wild"] = {
            "total": rw_all_metrics.get("total", 0),
            "top1": rw_all_metrics.get("top1", 0),
            "top3": rw_all_metrics.get("top3", 0),
            "top5": rw_all_metrics.get("top5", 0),
            "serialExact": rw_all_metrics.get("serialExact", 0),
            "medianLatencyMs": rw_all_metrics.get("medianLatencyMs", 0),
            "multiCardImages": multi_rw_summary.get("multiCardImages", 0),
            "multiCardExpectedTotal": multi_rw_summary.get("expectedTotal", 0),
            "multiCardMatchedTotal": multi_rw_summary.get("matchedTotal", 0),
            "multiCardRecall": multi_rw_summary.get("recall", 0),
            "multiCardPrecision": multi_rw_summary.get("precision", 0),
            "byTag": rw_all_metrics.get("byTag", {}),
        }
    if ss_metrics:
        la_v1 = la_metrics.get("v1_synthetic_look_alike") or {}
        summary_entry["synthetic_stress"] = {
            "total": ss_metrics.get("total", 0),
            "top1": ss_metrics.get("top1", 0),
            "top3": ss_metrics.get("top3", 0),
            "top5": ss_metrics.get("top5", 0),
            "lookAlikeTotal": la_v1.get("total", 0),
            "lookAlikeTop1": la_v1.get("top1", 0),
            "lookAlikeWarningRecall": la_v1.get("warningRecall", 0),
            "multiCardRecall": multi_ss_summary.get("recall", 0),
            "multiCardPrecision": multi_ss_summary.get("precision", 0),
        }

    notes = [
        "real_wild, synthetic_stress, and webcam_blur_gauntlet buckets are strictly separated; synthetic distortions are never mixed into real-world metrics.",
        "All denominators are raw and unfiltered; multi_card reports real_wild and synthetic_stress separately.",
        "Zero train/test leakage enforced via deterministic hash split + benchmarks/held_out_ids.json.",
    ]

    v2_sum = _update_summary_file(V2_SUMMARY_PATH, summary_entry, notes, preserve_existing=True)
    print(f"Updated V2 summary: {V2_SUMMARY_PATH}")

    if args.export_summary is not None:
        # Preserve V1 Rounds 1-4 history inside docs/data/benchmark-summary.json when merging
        if args.export_summary.exists():
            existing = json.loads(args.export_summary.read_text(encoding="utf-8"))
        else:
            v1_sum_path = REPORTS_DIR / "summary.json"
            existing = json.loads(v1_sum_path.read_text(encoding="utf-8")) if v1_sum_path.exists() else {"updatedAt": "", "rounds": [], "notes": []}

        rounds = existing.get("rounds", [])
        # If updating an existing V1 round (e.g. Round 4), attach "v2" without wiping its V1 metrics!
        matched_idx = next((i for i, r in enumerate(rounds) if r.get("round") == args.round), None)
        if matched_idx is not None:
            merged_round = dict(rounds[matched_idx])
            merged_round["v2"] = compact_v2
            if "real_wild" in summary_entry and not merged_round.get("real_wild"):
                merged_round["real_wild"] = summary_entry["real_wild"]
            if "synthetic_stress" in summary_entry and not merged_round.get("synthetic_stress"):
                merged_round["synthetic_stress"] = summary_entry["synthetic_stress"]
            rounds[matched_idx] = merged_round
        else:
            rounds.append(summary_entry)
        rounds.sort(key=lambda r: r.get("round", 0))
        existing["rounds"] = rounds
        existing["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        existing_notes = list(existing.get("notes") or [])
        for n in notes:
            if n not in existing_notes:
                existing_notes.append(n)
        existing["notes"] = existing_notes
        args.export_summary.parent.mkdir(parents=True, exist_ok=True)
        args.export_summary.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"Exported merged summary (preserving Round 1-4 history): {args.export_summary}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
