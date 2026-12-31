#!/usr/bin/env python3
"""Standalone evaluator for the V6 Unseen EX & Variant Validation Pack.

Evaluates `ml.recognizer.CardRecognizer` on `benchmarks/unseen_val_manifest.json`
without touching or mixing into the locked 487-case benchmark suite.

Reports:
  - Live zero-leakage & disk-cap verification against locked benchmark manifests
  - Overall & per-category Top-1, Top-3, Top-5, MRR@5, Sibling-in-Top-5 rates
  - V5-adapter MD5-mod-5 strictly-unseen card subset metrics
  - Per-tag breakdown, latency percentiles, and full raw Top-1 failure log

Usage:
    python scripts/eval_unseen_val.py
    python scripts/eval_unseen_val.py --label "V5 Baseline"
    python scripts/eval_unseen_val.py --no-ocr --json-out /tmp/unseen_report.json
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

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.recognizer import CardRecognizer, species_root_name  # noqa: E402

DEFAULT_MANIFEST = REPO_ROOT / "benchmarks" / "unseen_val_manifest.json"
DEFAULT_PHOTOS_DIR = REPO_ROOT / "benchmarks" / "unseen_val_photos"
LOCKED_MANIFESTS = (
    REPO_ROOT / "benchmarks" / "ground_truth.json",
    REPO_ROOT / "benchmarks" / "ground_truth_v2.json",
    REPO_ROOT / "benchmarks" / "wild_sources_manifest_v2.json",
    REPO_ROOT / "benchmarks" / "gauntlet_manifest.json",
    REPO_ROOT / "benchmarks" / "held_out_ids.json",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_str(s: str | None) -> str:
    if not s:
        return ""
    return "".join(ch for ch in s.lower() if ch.isalnum())


def _norm_serial(s: str | None) -> str:
    if not s:
        return ""
    left = str(s).split("/")[0].strip()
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


def run_live_zero_leakage_audit(
    manifest: dict[str, Any],
    photos_dir: Path = DEFAULT_PHOTOS_DIR,
) -> dict[str, Any]:
    """Independently verify 0.0% overlap with locked 487-case suite & <= 20 MB disk cap."""
    locked_ids: set[str] = set()
    locked_urls: set[str] = set()
    locked_shas: set[str] = set()

    for p in LOCKED_MANIFESTS:
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        if p.name == "held_out_ids.json":
            locked_ids.update(str(x) for x in raw)
            continue
        entries = raw["items"] if isinstance(raw, dict) and "items" in raw else list(raw)
        for e in entries:
            if not isinstance(e, dict):
                continue
            for cid in e.get("card_ids") or []:
                locked_ids.add(str(cid))
            if e.get("source_url"):
                locked_urls.add(str(e["source_url"]))
            if e.get("sha256"):
                locked_shas.add(str(e["sha256"]))
            rel = e.get("path")
            if rel and not e.get("sha256"):
                fp = REPO_ROOT / rel
                if fp.is_file():
                    locked_shas.add(_sha256_file(fp))

    items = list(manifest.get("items") or [])
    val_ids = {str(it["card_id"]) for it in items}
    val_urls = {str(it.get("source_url") or "") for it in items if it.get("source_url")}
    val_shas: set[str] = set()
    missing_files: list[str] = []
    for it in items:
        fp = REPO_ROOT / str(it["path"])
        if not fp.is_file():
            missing_files.append(str(it["path"]))
        else:
            val_shas.add(_sha256_file(fp))

    disk_bytes = sum(p.stat().st_size for p in photos_dir.rglob("*") if p.is_file()) if photos_dir.exists() else 0
    disk_mb = round(disk_bytes / (1024.0 * 1024.0), 3)

    id_overlap = sorted(val_ids & locked_ids)
    url_overlap = sorted(val_urls & locked_urls)
    sha_overlap = sorted(val_shas & locked_shas)

    return {
        "locked_card_ids_checked": len(locked_ids),
        "locked_urls_checked": len(locked_urls),
        "locked_sha256_checked": len(locked_shas),
        "val_photos": len(items),
        "val_unique_card_ids": len(val_ids),
        "card_id_overlap_count": len(id_overlap),
        "card_id_overlap": id_overlap,
        "source_url_overlap_count": len(url_overlap),
        "sha256_overlap_count": len(sha_overlap),
        "missing_files": missing_files,
        "photos_dir_bytes": disk_bytes,
        "photos_dir_mb": disk_mb,
        "disk_cap_mb": 20.0,
        "disk_cap_ok": disk_mb <= 20.0,
        "zero_leakage_passed": (
            len(id_overlap) == 0
            and len(url_overlap) == 0
            and len(sha_overlap) == 0
            and len(missing_files) == 0
        ),
    }


def _normalize_crop(item: Any) -> Image.Image | None:
    if isinstance(item, Image.Image):
        return item
    if isinstance(item, dict):
        for key in ("crop_pil", "crop", "image", "pil"):
            if key in item and isinstance(item[key], Image.Image):
                return item[key]
    return None


def _call_detect(rec: CardRecognizer, pil_img: Image.Image) -> list[Any]:
    fn = rec.detect_cards
    params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {}
    if "assume_single_card" in params:
        kwargs["assume_single_card"] = True
    if "max_cards" in params:
        kwargs["max_cards"] = 1
    if "ring_aligned" in params:
        kwargs["ring_aligned"] = False
    return fn(pil_img, **kwargs)


def _call_identify(
    rec: CardRecognizer,
    crop_pil: Image.Image,
    top_k: int = 5,
    no_ocr: bool = False,
    phash_only: bool = False,
) -> dict[str, Any]:
    fn = rec.identify_card
    params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {}
    if "top_k" in params:
        kwargs["top_k"] = top_k
    if phash_only:
        if "force_phash_only" in params:
            kwargs["force_phash_only"] = True
        if "use_ocr" in params:
            kwargs["use_ocr"] = False
    elif no_ocr and "use_ocr" in params:
        kwargs["use_ocr"] = False
    return fn(crop_pil, **kwargs)


def _classify_failure(
    expected_id: str,
    expected_name: str,
    expected_local_id: str,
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
    exp_root = species_root_name(expected_name)
    top1_root = species_root_name(str(top1.get("name") or ""))
    top1_name = _norm_str(str(top1.get("name") or ""))
    exp_name_norm = _norm_str(expected_name)
    exp_ser = _norm_serial(expected_local_id)
    ocr_ser = _norm_serial(ocr_info.get("normalizedSerial") or ocr_info.get("rawSerial"))
    top5_ids = [c.get("id") for c in candidates[:5]]

    same_species = bool(
        (exp_root and top1_root and exp_root == top1_root)
        or (top1_name and exp_name_norm and (top1_name == exp_name_norm or exp_name_norm in top1_name or top1_name in exp_name_norm))
    )
    if same_species:
        if expected_id in top5_ids and ocr_ser != exp_ser:
            return "ocr_miss"
        return "wrong_look_alike"
    if expected_id in top5_ids and ocr_ser != exp_ser:
        return "ocr_miss"
    return "wrong_artwork"


def evaluate_entry(
    entry: dict[str, Any],
    rec: CardRecognizer,
    no_ocr: bool = False,
    phash_only: bool = False,
) -> dict[str, Any]:
    img_path = REPO_ROOT / str(entry["path"])
    expected_id = str(entry["card_id"])
    expected_name = str(entry["name"])
    expected_local_id = str(entry["localId"])
    expected_set_id = str(entry["setId"])
    expected_official = entry.get("setOfficial", 0)
    exp_root = species_root_name(expected_name)

    t0 = time.perf_counter()
    error_msg: str | None = None
    missed_quad = False
    candidates: list[dict[str, Any]] = []
    related_siblings: list[dict[str, Any]] = []
    ocr_info: dict[str, Any] = {}
    suggested_finish: str | None = None
    warned = False

    try:
        with Image.open(img_path) as raw:
            pil_img = ImageOps.exif_transpose(raw).convert("RGB")
        crops = _call_detect(rec, pil_img)
        if not crops:
            missed_quad = True
        else:
            crop_pil = _normalize_crop(crops[0])
            if crop_pil is None:
                missed_quad = True
            else:
                res = _call_identify(rec, crop_pil, top_k=5, no_ocr=no_ocr, phash_only=phash_only)
                candidates = list(res.get("candidates") or [])
                related_siblings = list(res.get("relatedSiblings") or [])
                ocr_info = dict(res.get("ocr") or {})
                suggested_finish = res.get("suggestedFinish")
                warned = bool(res.get("lookAlikeWarning"))
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    valid = error_msg is None and not missed_quad and bool(candidates)
    top5 = candidates[:5]
    top5_ids = [str(c.get("id") or "") for c in top5]
    rel_ids = [str(c.get("id") or "") for c in related_siblings]

    rank: int | None = None
    if valid and expected_id in top5_ids:
        rank = top5_ids.index(expected_id) + 1
    hit1 = rank == 1
    hit3 = rank is not None and rank <= 3
    hit5 = rank is not None and rank <= 5
    rr = (1.0 / float(rank)) if rank is not None else 0.0

    # Sibling-in-Top-5 metrics
    # 1. species_or_exact_in_top5: at least one candidate in Top-5 shares expected species root (includes exact match)
    # 2. other_sibling_in_top5: at least one OTHER variant (id != expected_id) of the same species root is in Top-5
    # 3. expected_in_top5_or_related: expected_id appears in Top-5 OR V5 relatedSiblings (Top-6)
    species_in_top5 = valid and any(
        (str(c.get("id") or "") == expected_id)
        or (exp_root and species_root_name(str(c.get("name") or "")) == exp_root)
        for c in top5
    )
    other_sibling_in_top5 = valid and any(
        (str(c.get("id") or "") != expected_id)
        and exp_root
        and species_root_name(str(c.get("name") or "")) == exp_root
        for c in top5
    )
    expected_in_related = valid and (expected_id in rel_ids)
    expected_in_top5_or_related = hit5 or expected_in_related

    exp_ser_norm = _norm_serial(expected_local_id)
    ocr_ser_norm = _norm_serial(ocr_info.get("normalizedSerial") or ocr_info.get("rawSerial"))
    ocr_serial_exact = bool(exp_ser_norm and ocr_ser_norm and exp_ser_norm == ocr_ser_norm)

    failure: dict[str, Any] | None = None
    if not hit1:
        fail_cat = _classify_failure(
            expected_id, expected_name, expected_local_id, top5, ocr_info, error_msg, missed_quad
        )
        failure = {
            "id": entry["id"],
            "category": entry["category"],
            "path": entry["path"],
            "expected": {
                "card_id": expected_id,
                "name": expected_name,
                "setId": expected_set_id,
                "localId": expected_local_id,
                "setOfficial": expected_official,
                "finish_if_known": entry.get("finish_if_known"),
            },
            "rank_in_top5": rank,
            "expected_in_top5": hit5,
            "expected_in_related_siblings": expected_in_related,
            "species_sibling_in_top5": species_in_top5,
            "predicted_top5": [
                {
                    "id": c.get("id"),
                    "name": c.get("name"),
                    "setId": c.get("setId"),
                    "localId": c.get("localId"),
                    "score": round(float(c.get("score", 0.0)), 4),
                    "visual": round(float((c.get("signals") or {}).get("visual", 0.0)), 4),
                    "matchContext": c.get("matchContext"),
                }
                for c in top5
            ],
            "related_sibling_ids": rel_ids,
            "ocr": {
                "rawSerial": ocr_info.get("rawSerial"),
                "normalizedSerial": ocr_info.get("normalizedSerial"),
                "nameText": ocr_info.get("nameText"),
            },
            "suggested_finish": suggested_finish,
            "look_alike_warning": warned,
            "tags": entry.get("tags") or [],
            "v5_adapter_unseen_md5_mod5": bool(entry.get("v5_adapter_unseen_md5_mod5", False)),
            "latency_ms": round(elapsed_ms, 2),
            "failure_category": fail_cat,
            "error": error_msg,
        }

    return {
        "id": entry["id"],
        "category": entry["category"],
        "card_id": expected_id,
        "v5_adapter_unseen_md5_mod5": bool(entry.get("v5_adapter_unseen_md5_mod5", False)),
        "tags": list(entry.get("tags") or []),
        "rank": rank,
        "hit1": hit1,
        "hit3": hit3,
        "hit5": hit5,
        "rr": rr,
        "species_in_top5": species_in_top5,
        "other_sibling_in_top5": other_sibling_in_top5,
        "expected_in_related": expected_in_related,
        "expected_in_top5_or_related": expected_in_top5_or_related,
        "ocr_serial_exact": ocr_serial_exact,
        "warned": warned,
        "latency_ms": elapsed_ms,
        "failure": failure,
    }


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"total": 0}
    top1 = sum(1 for r in records if r["hit1"])
    top3 = sum(1 for r in records if r["hit3"])
    top5 = sum(1 for r in records if r["hit5"])
    mrr = sum(r["rr"] for r in records) / float(n)
    sp_top5 = sum(1 for r in records if r["species_in_top5"])
    other_sib = sum(1 for r in records if r["other_sibling_in_top5"])
    exp_top5_or_rel = sum(1 for r in records if r["expected_in_top5_or_related"])
    misses = [r for r in records if not r["hit1"]]
    miss_sp_top5 = sum(1 for r in misses if r["species_in_top5"])
    miss_exp_top5_or_rel = sum(1 for r in misses if r["expected_in_top5_or_related"])
    ocr_exact = sum(1 for r in records if r["ocr_serial_exact"])
    lats = [r["latency_ms"] for r in records]
    fail_cats = Counter(r["failure"]["failure_category"] for r in misses if r["failure"] is not None)

    return {
        "total": n,
        "top1": top1,
        "top1Rate": round(top1 / n, 4),
        "top3": top3,
        "top3Rate": round(top3 / n, 4),
        "top5": top5,
        "top5Rate": round(top5 / n, 4),
        "mrrAt5": round(mrr, 4),
        "speciesOrExactInTop5": sp_top5,
        "speciesOrExactInTop5Rate": round(sp_top5 / n, 4),
        "otherSiblingInTop5": other_sib,
        "otherSiblingInTop5Rate": round(other_sib / n, 4),
        "expectedInTop5OrRelated": exp_top5_or_rel,
        "expectedInTop5OrRelatedRate": round(exp_top5_or_rel / n, 4),
        "top1MissCount": len(misses),
        "top1MissWithSpeciesInTop5": miss_sp_top5,
        "top1MissWithExpectedInTop5OrRelated": miss_exp_top5_or_rel,
        "ocrSerialExact": ocr_exact,
        "ocrSerialExactRate": round(ocr_exact / n, 4),
        "medianLatencyMs": round(statistics.median(lats), 2),
        "p95LatencyMs": _percentile(lats, 0.95),
        "failureCategories": dict(fail_cats),
    }


def _pct(val: float) -> str:
    return f"{val * 100.0:5.1f}%"


def print_report(report: dict[str, Any]) -> None:
    zl = report["zero_leakage_audit"]
    ov = report["overall"]
    print("=" * 96)
    print(f"UNSEEN EX & VARIANT VALIDATION PACK — {report['label']}")
    print("=" * 96)
    print(
        f"Zero-Leakage Audit: {'PASS' if zl['zero_leakage_passed'] else 'FAIL'} | "
        f"card_id_overlap={zl['card_id_overlap_count']} | "
        f"sha256_overlap={zl['sha256_overlap_count']} | "
        f"url_overlap={zl['source_url_overlap_count']} | "
        f"disk={zl['photos_dir_mb']:.3f} MB / {zl['disk_cap_mb']:.1f} MB"
    )
    print(
        f"Overall ({ov['total']} photos, {zl['val_unique_card_ids']} unique IDs): "
        f"Top-1={ov['top1']}/{ov['total']} ({_pct(ov['top1Rate'])}) | "
        f"Top-3={ov['top3']}/{ov['total']} ({_pct(ov['top3Rate'])}) | "
        f"Top-5={ov['top5']}/{ov['total']} ({_pct(ov['top5Rate'])}) | "
        f"MRR@5={ov['mrrAt5']:.4f}"
    )
    print(
        f"Sibling Metrics: "
        f"Species-in-Top5={ov['speciesOrExactInTop5']}/{ov['total']} ({_pct(ov['speciesOrExactInTop5Rate'])}) | "
        f"Other-Sibling-in-Top5={ov['otherSiblingInTop5']}/{ov['total']} ({_pct(ov['otherSiblingInTop5Rate'])}) | "
        f"Expected-in-Top5-or-Related={ov['expectedInTop5OrRelated']}/{ov['total']} ({_pct(ov['expectedInTop5OrRelatedRate'])})"
    )
    print(
        f"OCR Serial Exact: {ov['ocrSerialExact']}/{ov['total']} ({_pct(ov['ocrSerialExactRate'])}) | "
        f"Latency: median={ov['medianLatencyMs']:.1f}ms, p95={ov['p95LatencyMs']:.1f}ms | "
        f"Failure Cats: {ov['failureCategories']}"
    )

    u5 = report["v5_adapter_md5_mod5_unseen"]
    if u5.get("total"):
        print(
            f"V5-Adapter MD5%5==0 Strictly-Unseen Subset ({u5['total']} photos): "
            f"Top-1={u5['top1']}/{u5['total']} ({_pct(u5['top1Rate'])}) | "
            f"Top-3={u5['top3']}/{u5['total']} ({_pct(u5['top3Rate'])}) | "
            f"Top-5={u5['top5']}/{u5['total']} ({_pct(u5['top5Rate'])}) | "
            f"MRR@5={u5['mrrAt5']:.4f}"
        )

    print("\n--- Per-Category Breakdown ---")
    hdr = f"{'Category':34s} | {'N':>3s} | {'Top-1':>12s} | {'Top-3':>12s} | {'Top-5':>12s} | {'MRR@5':>6s} | {'Sib@5':>12s} | {'OthSib@5':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for cat, st in report["by_category"].items():
        print(
            f"{cat:34s} | {st['total']:3d} | "
            f"{st['top1']:2d}/{st['total']:<2d} {_pct(st['top1Rate'])} | "
            f"{st['top3']:2d}/{st['total']:<2d} {_pct(st['top3Rate'])} | "
            f"{st['top5']:2d}/{st['total']:<2d} {_pct(st['top5Rate'])} | "
            f"{st['mrrAt5']:6.4f} | "
            f"{st['speciesOrExactInTop5']:2d}/{st['total']:<2d} {_pct(st['speciesOrExactInTop5Rate'])} | "
            f"{st['otherSiblingInTop5']:2d}/{st['total']:<2d}"
        )

    fails = report["failures"]
    print(f"\n--- Raw Top-1 Failures ({len(fails)}/{ov['total']}) ---")
    for f in fails:
        exp = f["expected"]
        p1 = f["predicted_top5"][0] if f["predicted_top5"] else {}
        p2 = f["predicted_top5"][1] if len(f["predicted_top5"]) > 1 else {}
        print(
            f"  [{f['id']}] ({f['category']}) {f['failure_category']} | "
            f"EXP: {exp['card_id']} {exp['name']} ({exp['localId']}/{exp['setOfficial']}) | "
            f"TOP1: {p1.get('id')} {p1.get('name')} ({p1.get('localId')}, s={p1.get('score')}) | "
            f"TOP2: {p2.get('id')} ({p2.get('score')}) | "
            f"rank5={f['rank_in_top5']} inRel={f['expected_in_related_siblings']} ocr={f['ocr'].get('normalizedSerial') or f['ocr'].get('rawSerial')}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate CardRecognizer on the unseen EX & variant validation pack.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to unseen_val_manifest.json")
    parser.add_argument("--label", type=str, default="V5 Baseline", help="Run label for reporting")
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR fusion")
    parser.add_argument("--phash-only", action="store_true", help="Force pHash-only fallback mode")
    parser.add_argument("--category", type=str, default="", help="Optional filter to one category")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON report")
    args = parser.parse_args()

    if not args.manifest.is_file():
        raise SystemExit(f"Manifest not found: {args.manifest}")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    zl_audit = run_live_zero_leakage_audit(manifest)
    if not zl_audit["zero_leakage_passed"]:
        print("WARNING: Zero-leakage audit failed:", json.dumps(zl_audit, indent=2), file=sys.stderr)

    items = list(manifest.get("items") or [])
    if args.category:
        items = [it for it in items if it.get("category") == args.category]

    rec = CardRecognizer()
    records: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for idx, entry in enumerate(items, 1):
        rec_out = evaluate_entry(entry, rec, no_ocr=args.no_ocr, phash_only=args.phash_only)
        records.append(rec_out)
        status = "OK" if rec_out["hit1"] else f"MISS({rec_out['failure']['failure_category']})"
        print(
            f"[{idx:2d}/{len(items)}] {entry['id']} {entry['card_id']:14s} ({entry['category'][:14]:14s}) -> "
            f"{status:22s} rank={rec_out['rank']} ({rec_out['latency_ms']:.0f}ms)",
            flush=True,
        )
    wall_s = round(time.perf_counter() - t_start, 2)

    by_cat_lists: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_tag_lists: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat_lists[r["category"]].append(r)
        for tag in r["tags"]:
            by_tag_lists[tag].append(r)

    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": args.label,
        "manifest": str(args.manifest.relative_to(REPO_ROOT)).replace("\\", "/") if args.manifest.is_relative_to(REPO_ROOT) else str(args.manifest),
        "options": {"no_ocr": args.no_ocr, "phash_only": args.phash_only, "category": args.category or "all"},
        "wall_seconds": wall_s,
        "zero_leakage_audit": zl_audit,
        "overall": aggregate(records),
        "v5_adapter_md5_mod5_unseen": aggregate([r for r in records if r["v5_adapter_unseen_md5_mod5"]]),
        "by_category": {cat: aggregate(by_cat_lists[cat]) for cat in sorted(by_cat_lists)},
        "by_tag": {tag: aggregate(by_tag_lists[tag]) for tag in sorted(by_tag_lists)},
        "failures": [r["failure"] for r in records if r["failure"] is not None],
    }

    print_report(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report to {args.json_out}")

    return 0 if zl_audit["zero_leakage_passed"] and zl_audit["disk_cap_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
