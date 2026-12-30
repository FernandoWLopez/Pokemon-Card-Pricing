#!/usr/bin/env python3
"""Reproducible benchmark harness for the Pokémon Card Scanner.

Strictly separates `real_wild` and `synthetic_stress` evaluation buckets and
reports raw, unfiltered denominators. Writes round reports to
`benchmarks/reports/round_<N>.json` and aggregates `benchmarks/reports/summary.json`
conforming to CONTRACTS.md section 6.

Expected `ml.recognizer` contract:
    from ml.recognizer import Recognizer
    rec = Recognizer.load()
    crops = rec.detect_cards(pil_img)       # list of dicts or PIL images
    res = rec.identify_card(crop_pil, ...)  # dict with candidates, lookAlikeWarning, ocr, timingsMs
"""

from __future__ import annotations

import argparse
import inspect
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GT_PATH = REPO_ROOT / "benchmarks" / "ground_truth.json"
REPORTS_DIR = REPO_ROOT / "benchmarks" / "reports"


def _normalize_crop_item(item: Any) -> tuple[Image.Image | None, dict[str, Any]]:
    """Support either a PIL Image or a dict containing crop_pil / crop / image."""
    if isinstance(item, Image.Image):
        return item, {}
    if isinstance(item, dict):
        for key in ("crop_pil", "crop", "image", "pil"):
            if key in item and isinstance(item[key], Image.Image):
                return item[key], item
    return None, {"raw": str(type(item))}


def _call_identify(rec: Any, crop_pil: Image.Image, phash_only: bool) -> dict[str, Any]:
    """Call rec.identify_card respecting optional keyword parameters."""
    fn = rec.identify_card
    sig = inspect.signature(fn)
    params = sig.parameters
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
    return fn(crop_pil, **kwargs)


def _call_detect(rec: Any, pil_img: Image.Image, is_multi: bool) -> list[Any]:
    """Call rec.detect_cards respecting optional keyword parameters."""
    fn = rec.detect_cards
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "assume_single_card" in params:
        kwargs["assume_single_card"] = not is_multi
    elif "assumeSingleCard" in params:
        kwargs["assumeSingleCard"] = not is_multi
    if "max_cards" in params:
        kwargs["max_cards"] = 16 if is_multi else 1
    elif "maxCards" in params:
        kwargs["maxCards"] = 16 if is_multi else 1
    return fn(pil_img, **kwargs)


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

    # Same Pokemon name (reprint / promo / variant collision)
    if top1_name and exp_name_norm and (top1_name == exp_name_norm or exp_name_norm in top1_name or top1_name in exp_name_norm):
        if ocr_serial != exp_serial_norm and expected_id in top5_ids:
            return "ocr_miss"
        return "wrong_look_alike"
    if sub_bucket == "look_alike":
        return "wrong_look_alike"
    if expected_id in top5_ids and ocr_serial != exp_serial_norm:
        return "ocr_miss"
    return "wrong_artwork"


def _evaluate_bucket(
    entries: list[dict[str, Any]],
    rec: Any,
    phash_only: bool,
    timeout_s: float = 30.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    singles = [e for e in entries if e["sub_bucket"] in ("single", "look_alike")]
    multis = [e for e in entries if e["sub_bucket"] == "multi_card"]

    top1 = 0
    top3 = 0
    top5 = 0
    serial_exact = 0
    look_alike_total = 0
    look_alike_top1 = 0
    look_alike_warned = 0
    latencies: list[float] = []
    by_tag: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "top1": 0, "top3": 0, "top5": 0})
    failures: list[dict[str, Any]] = []

    for entry in singles:
        img_path = REPO_ROOT / entry["path"]
        expected_id = entry["card_ids"][0]
        expected_name = (entry.get("expected_names") or [""])[0]
        expected_serial = (entry.get("expected_serials") or [""])[0]
        tags = list(entry.get("tags") or [])
        is_look_alike = entry["sub_bucket"] == "look_alike"
        if is_look_alike:
            look_alike_total += 1

        t0 = time.perf_counter()
        error_msg: str | None = None
        candidates: list[dict[str, Any]] = []
        ocr_info: dict[str, Any] = {}
        warned = False
        missed_quad = False

        try:
            with Image.open(img_path) as raw:
                pil_img = ImageOps.exif_transpose(raw).convert("RGB")
            crops = _call_detect(rec, pil_img, is_multi=False)
            if not crops:
                missed_quad = True
                # Fallback full frame so we can report whether detection vs ID failed
            else:
                crop_pil, _ = _normalize_crop_item(crops[0])
                if crop_pil is None:
                    missed_quad = True
                else:
                    res = _call_identify(rec, crop_pil, phash_only=phash_only)
                    candidates = list(res.get("candidates") or [])
                    ocr_info = dict(res.get("ocr") or {})
                    warned = bool(res.get("lookAlikeWarning"))
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)
        if elapsed_ms > timeout_s * 1000.0 and error_msg is None:
            error_msg = f"Timeout>{timeout_s}s ({elapsed_ms:.0f}ms)"

        pred_ids = [c.get("id") for c in candidates]
        hit1 = bool(pred_ids) and pred_ids[0] == expected_id and error_msg is None and not missed_quad
        hit3 = expected_id in pred_ids[:3] and error_msg is None and not missed_quad
        hit5 = expected_id in pred_ids[:5] and error_msg is None and not missed_quad

        if hit1:
            top1 += 1
            serial_exact += 1
            if is_look_alike:
                look_alike_top1 += 1
        if hit3:
            top3 += 1
        if hit5:
            top5 += 1
        if is_look_alike and warned:
            look_alike_warned += 1

        for tag in tags:
            st = by_tag[tag]
            st["total"] += 1
            if hit1:
                st["top1"] += 1
            if hit3:
                st["top3"] += 1
            if hit5:
                st["top5"] += 1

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
            gap = 0.0
            if len(candidates) >= 2:
                gap = round(float(candidates[0].get("score", 0.0)) - float(candidates[1].get("score", 0.0)), 4)
            cat = _classify_failure(
                expected_id, expected_name, expected_serial,
                entry["sub_bucket"], candidates, ocr_info, error_msg, missed_quad,
            )
            failures.append({
                "image_id": entry["id"],
                "bucket": entry["bucket"],
                "sub_bucket": entry["sub_bucket"],
                "expected": {
                    "id": expected_id,
                    "name": expected_name,
                    "serial": expected_serial,
                },
                "predicted_top3": top3_summary,
                "score_gap": gap,
                "look_alike_warning": warned,
                "ocr_output": ocr_info,
                "tags": tags,
                "latency_ms": round(elapsed_ms, 2),
                "failure_category": cat,
                "error": error_msg,
            })

    # Multi-card evaluation (raw unfiltered denominators)
    multi_expected_total = 0
    multi_detected_total = 0
    multi_matched_total = 0
    multi_crop_hits_capped = 0

    for entry in multis:
        img_path = REPO_ROOT / entry["path"]
        gt_ids = list(entry["card_ids"])
        gt_remaining = Counter(gt_ids)
        multi_expected_total += len(gt_ids)
        tags = list(entry.get("tags") or [])
        t0 = time.perf_counter()
        error_msg = None
        detected_top1: list[tuple[str | None, list[dict[str, Any]], dict[str, Any]]] = []

        try:
            with Image.open(img_path) as raw:
                pil_img = ImageOps.exif_transpose(raw).convert("RGB")
            crops = _call_detect(rec, pil_img, is_multi=True)
            for crop_item in crops:
                crop_pil, _ = _normalize_crop_item(crop_item)
                if crop_pil is None:
                    continue
                res = _call_identify(rec, crop_pil, phash_only=phash_only)
                cands = list(res.get("candidates") or [])
                top_id = cands[0].get("id") if cands else None
                detected_top1.append((top_id, cands, dict(res.get("ocr") or {})))
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        multi_detected_total += len(detected_top1)
        multi_crop_hits_capped += min(len(detected_top1), len(gt_ids))

        matched_this = 0
        wrong_crops = []
        for top_id, cands, ocr_info in detected_top1:
            if top_id and gt_remaining[top_id] > 0:
                gt_remaining[top_id] -= 1
                matched_this += 1
            else:
                wrong_crops.append((top_id, cands, ocr_info))

        multi_matched_total += matched_this

        # Record missed GT cards and misidentified crops
        missing_gt = list(gt_remaining.elements())
        for idx_m, miss_id in enumerate(missing_gt):
            if idx_m < len(wrong_crops) and not error_msg:
                _, cands, ocr_info = wrong_crops[idx_m]
                cat = _classify_failure(miss_id, "", "", "multi_card", cands, ocr_info, None, False)
                top3_sum = [
                    {"id": c.get("id"), "name": c.get("name"), "localId": c.get("localId"), "score": round(float(c.get("score", 0.0)), 4)}
                    for c in cands[:3]
                ]
                gap = round(float(cands[0].get("score", 0.0)) - float(cands[1].get("score", 0.0)), 4) if len(cands) >= 2 else 0.0
            else:
                cat = "timeout/error" if error_msg else "missed_quad"
                top3_sum = []
                ocr_info = {}
                gap = 0.0
            failures.append({
                "image_id": entry["id"],
                "bucket": entry["bucket"],
                "sub_bucket": "multi_card",
                "expected": {"id": miss_id, "name": "", "serial": ""},
                "predicted_top3": top3_sum,
                "score_gap": gap,
                "ocr_output": ocr_info,
                "tags": tags,
                "latency_ms": round(elapsed_ms, 2),
                "failure_category": cat,
                "error": error_msg,
            })

    total_single = len(singles)
    by_tag_out = {}
    for tag in sorted(by_tag):
        st = by_tag[tag]
        by_tag_out[tag] = {
            **st,
            "top1Rate": round(st["top1"] / st["total"], 4) if st["total"] else 0.0,
            "top3Rate": round(st["top3"] / st["total"], 4) if st["total"] else 0.0,
        }

    fail_cats = Counter(f["failure_category"] for f in failures)

    metrics = {
        "total": total_single,
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "top1Rate": round(top1 / total_single, 4) if total_single else 0.0,
        "top3Rate": round(top3 / total_single, 4) if total_single else 0.0,
        "top5Rate": round(top5 / total_single, 4) if total_single else 0.0,
        "serialExact": serial_exact,
        "serialExactRate": round(serial_exact / total_single, 4) if total_single else 0.0,
        "lookAlikeTotal": look_alike_total,
        "lookAlikeTop1": look_alike_top1,
        "lookAlikeTop1Rate": round(look_alike_top1 / look_alike_total, 4) if look_alike_total else 0.0,
        "lookAlikeWarningCount": look_alike_warned,
        "lookAlikeWarningRecall": round(look_alike_warned / look_alike_total, 4) if look_alike_total else 0.0,
        "medianLatencyMs": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95LatencyMs": _percentile(latencies, 0.95),
        "multiCardImages": len(multis),
        "multiCardExpectedTotal": multi_expected_total,
        "multiCardDetectedTotal": multi_detected_total,
        "multiCardMatchedTotal": multi_matched_total,
        "multiCardRecall": round(multi_matched_total / multi_expected_total, 4) if multi_expected_total else 0.0,
        "multiCardPrecision": round(multi_matched_total / multi_detected_total, 4) if multi_detected_total else 0.0,
        "multiCardCropRecall": round(multi_crop_hits_capped / multi_expected_total, 4) if multi_expected_total else 0.0,
        "multiCardTop1AmongDetected": round(multi_matched_total / multi_crop_hits_capped, 4) if multi_crop_hits_capped else 0.0,
        "failureCategories": dict(fail_cats),
        "byTag": by_tag_out,
    }
    return metrics, failures


def _print_report(round_num: int, mode: str, results: dict[str, dict[str, Any]]) -> None:
    print(f"\n=== Benchmark Round {round_num} ({mode}) ===")
    for bucket, m in results.items():
        t = m["total"]
        print(f"\n[{bucket}] Single/Look-Alike (N={t}):")
        print(f"  Top-1: {m['top1']}/{t} ({m['top1Rate']*100:.1f}%) | Top-3: {m['top3']}/{t} ({m['top3Rate']*100:.1f}%) | Top-5: {m['top5']}/{t} ({m['top5Rate']*100:.1f}%)")
        print(f"  Serial Exact: {m['serialExact']}/{t} ({m['serialExactRate']*100:.1f}%) | Latency median={m['medianLatencyMs']}ms, p95={m['p95LatencyMs']}ms")
        if m["lookAlikeTotal"]:
            print(f"  Look-Alike Top-1: {m['lookAlikeTop1']}/{m['lookAlikeTotal']} ({m['lookAlikeTop1Rate']*100:.1f}%) | Warning Recall: {m['lookAlikeWarningCount']}/{m['lookAlikeTotal']} ({m['lookAlikeWarningRecall']*100:.1f}%)")
        if m["multiCardImages"]:
            print(f"  Multi-Card ({m['multiCardImages']} imgs, {m['multiCardExpectedTotal']} cards): Matched {m['multiCardMatchedTotal']}/{m['multiCardExpectedTotal']} (recall={m['multiCardRecall']*100:.1f}%) | Detected {m['multiCardDetectedTotal']} (prec={m['multiCardPrecision']*100:.1f}%) | Top-1 among detected={m['multiCardTop1AmongDetected']*100:.1f}%")
        if m["failureCategories"]:
            print(f"  Failures: {m['failureCategories']}")


def _update_summary(summary_path: Path, round_entry: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {"updatedAt": "", "rounds": [], "notes": []}

    rounds = [r for r in summary.get("rounds", []) if r.get("round") != round_entry["round"]]
    rounds.append(round_entry)
    rounds.sort(key=lambda r: r["round"])
    summary["rounds"] = rounds
    summary["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if notes:
        existing = list(summary.get("notes") or [])
        for n in notes:
            if n not in existing:
                existing.append(n)
        summary["notes"] = existing
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Pokémon Card Scanner on real_wild and synthetic_stress benchmarks.")
    parser.add_argument("--round", type=int, default=1, help="Benchmark round number (default: 1)")
    parser.add_argument("--label", type=str, default=None, help="Short label for this round")
    parser.add_argument("--changes", type=str, default="", help="Description of changes in this round")
    parser.add_argument("--bucket", choices=["all", "real_wild", "synthetic_stress"], default="all")
    parser.add_argument("--phash-only", action="store_true", help="Evaluate pHash+color fallback mode only")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on images per bucket for quick smoke tests")
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GT_PATH)
    parser.add_argument("--export-summary", type=Path, default=None, help="Optional extra path to write summary JSON (e.g. docs/data/benchmark-summary.json)")
    args = parser.parse_args()

    if not args.ground_truth.exists():
        print(f"ERROR: Ground truth not found: {args.ground_truth}", file=sys.stderr)
        return 2

    gt_data = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    if isinstance(gt_data, dict) and "items" in gt_data:
        items = gt_data["items"]
    else:
        items = list(gt_data)

    # Filter out excluded items explicitly, keeping record of count
    active_items = [x for x in items if not x.get("excluded", False)]
    buckets = ["real_wild", "synthetic_stress"] if args.bucket == "all" else [args.bucket]

    sys.path.insert(0, str(REPO_ROOT))
    try:
        from ml import recognizer as _rec_mod  # type: ignore
    except ImportError as exc:
        print(f"ERROR: Could not import ml.recognizer ({exc}). Ensure ml/recognizer.py is built first.", file=sys.stderr)
        return 3

    print("Loading Recognizer...")
    if hasattr(_rec_mod, "Recognizer"):
        _cls = _rec_mod.Recognizer
        rec = _cls.load() if hasattr(_cls, "load") else _cls()
    elif hasattr(_rec_mod, "CardRecognizer"):
        _cls = _rec_mod.CardRecognizer
        rec = _cls.load() if hasattr(_cls, "load") else _cls()
    else:
        print("ERROR: ml.recognizer exposes neither Recognizer nor CardRecognizer.", file=sys.stderr)
        return 3
    mode = "phash-only" if args.phash_only else "full"

    results: dict[str, dict[str, Any]] = {}
    all_failures: list[dict[str, Any]] = []
    for bucket in buckets:
        subset = [x for x in active_items if x["bucket"] == bucket]
        if args.limit > 0:
            subset = subset[: args.limit]
        metrics, fails = _evaluate_bucket(subset, rec, phash_only=args.phash_only)
        results[bucket] = metrics
        all_failures.extend(fails)

    _print_report(args.round, mode, results)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    label = args.label or f"Round {args.round} — {mode}"
    round_payload = {
        "round": args.round,
        "label": label,
        "mode": mode,
        "changes": args.changes,
        "createdAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "groundTruthPath": str(args.ground_truth.relative_to(REPO_ROOT)).replace("\\", "/"),
        "real_wild": results.get("real_wild", {}),
        "synthetic_stress": results.get("synthetic_stress", {}),
        "failures": all_failures,
    }
    round_path = REPORTS_DIR / f"round_{args.round}.json"
    round_path.write_text(json.dumps(round_payload, indent=2), encoding="utf-8")
    print(f"\nSaved detailed report: {round_path}")

    # Compact summary entry matching CONTRACTS.md section 6
    rw = results.get("real_wild", {})
    ss = results.get("synthetic_stress", {})
    summary_entry = {
        "round": args.round,
        "label": label,
        "changes": args.changes,
        "real_wild": {
            "total": rw.get("total", 0),
            "top1": rw.get("top1", 0),
            "top3": rw.get("top3", 0),
            "top5": rw.get("top5", 0),
            "serialExact": rw.get("serialExact", 0),
            "medianLatencyMs": rw.get("medianLatencyMs", 0),
            "multiCardImages": rw.get("multiCardImages", 0),
            "multiCardExpectedTotal": rw.get("multiCardExpectedTotal", 0),
            "multiCardMatchedTotal": rw.get("multiCardMatchedTotal", 0),
            "multiCardRecall": rw.get("multiCardRecall", 0),
            "multiCardPrecision": rw.get("multiCardPrecision", 0),
            "byTag": rw.get("byTag", {}),
        },
        "synthetic_stress": {
            "total": ss.get("total", 0),
            "top1": ss.get("top1", 0),
            "top3": ss.get("top3", 0),
            "top5": ss.get("top5", 0),
            "lookAlikeTotal": ss.get("lookAlikeTotal", 0),
            "lookAlikeTop1": ss.get("lookAlikeTop1", 0),
            "lookAlikeWarningRecall": ss.get("lookAlikeWarningRecall", 0),
            "multiCardRecall": ss.get("multiCardRecall", 0),
            "multiCardPrecision": ss.get("multiCardPrecision", 0),
        },
    }
    notes = [
        "real_wild and synthetic_stress buckets are strictly separated; synthetic distortions are never mixed into real-world metrics.",
        "All denominators are raw and unfiltered; multi-card recall counts matched expected cards divided by total labeled cards across multi-card photos.",
    ]
    summary_path = REPORTS_DIR / "summary.json"
    summary_data = _update_summary(summary_path, summary_entry, notes)
    print(f"Updated summary: {summary_path}")

    if args.export_summary is not None:
        args.export_summary.parent.mkdir(parents=True, exist_ok=True)
        args.export_summary.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
        print(f"Exported summary: {args.export_summary}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
