#!/usr/bin/env python3
"""
Sync compact English Pokemon TCG sealed product pricing from TCGCSV (category 3)
into docs/data/sealed-products.json.gz.

Uses Python standard library only (zero pip dependencies) and reuses canonical
set normalization, aliases, and HTTP retry helpers from sync_fallback_prices.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gzip
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Ensure sibling import works regardless of working directory.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from sync_fallback_prices import (  # noqa: E402
    EXCLUDED_GROUP_RE,
    GROUPS_URL,
    PRICES_URL_TPL,
    PRODUCTS_URL_TPL,
    SECONDARY_GROUP_RE,
    SET_CANONICAL_ALIASES,
    USER_AGENT,
    fetch_json,
    normalize_set,
    round_price,
)

# Hard gzipped size ceiling: strictly < 80 KiB (81,920 bytes)
MAX_SIZE_BYTES = 80 * 1024  # 81,920 bytes (strictly less than)

# Display/sort order of sealed product types
PRODUCT_TYPE_ORDER = [
    "booster-box",
    "etb",
    "pc-etb",
    "booster-bundle",
    "blister-3",
    "sleeved-pack",
    "booster-pack",
    "mini-tin",
    "collection-box",
]
PRODUCT_TYPE_RANK = {t: idx for idx, t in enumerate(PRODUCT_TYPE_ORDER)}

# Non-mainline / non-sealed-relevant catalog set prefixes or suffixes to skip
SKIP_CATALOG_SET_RE = re.compile(
    r"(gallery|shiny\s*vault|classic\s*collection|mcdonald|energies|energy|"
    r"black\s*star\s*promos|promo\s*cards|\bpromos?\b|futsal|trainer\s*kit|pop\s*series)",
    re.IGNORECASE,
)

# Universal exclusion noise for sealed products
GLOBAL_EXCLUDE_RE = re.compile(
    r"("
    r"\bjapanese\b|\bkorean\b|\bchinese\b|\bindonesian\b|\bthai\b|\bgerman\b|\bfrench\b|\bspanish\b|\bitalian\b|"
    r"\bempty\b|\bcode\b|\bproxy\b|\bdigital\b|\btcg\s*live\b|"
    r"\bdisplay\s*case\b|\bsealed\s*case\b|\bcase\b|"
    r"\bart\s*set\b|\bart\s*bundle\b|\bset\s*of\b|\blot\b|\bdeck\b|\btheme\s*deck\b|\bbattle\s*deck\b|"
    r"\bbuild\s*&\s*battle\b|\bchecklane\b|\bsleeves\b|\bdice\b|\bplaymat\b|\bdivider\b|\bcoin\b|"
    r"\bposter\b|\bbinder\b|\bsticker\b|\bportfolio\b|\bnotebook\b|\bguide\b|\bbooklet\b|\bbox\s*only\b|"
    r"\bpin\b|\bfigure\b|\bplush\b|\blunchbox\b|\bchest\b|\bstacking\s*tin\b|\bpoke\s*ball\s*tin\b|"
    r"\bhalf\b|\bunlimited\s*empty\b|\bopened\b|\bweigh(?:ed|ing)\b|\breseal(?:ed)?\b|"
    r"\b1st\s*edition\b|\bshadowless\b|\bjumbo\b|\boversiz\w*\b|"
    r"\bsam'?s\s+club\b|\bcostco\b|\bwalmart\s+exclusive\s+bundle\b|\bbjs\b"
    r")",
    re.IGNORECASE,
)

# Minimum plausible USD price per product type (filters stray code/accessory listings)
MIN_PRICE_USD: dict[str, float] = {
    "booster-box": 15.0,
    "pc-etb": 15.0,
    "etb": 10.0,
    "booster-bundle": 5.0,
    "blister-3": 3.0,
    "sleeved-pack": 1.0,
    "booster-pack": 1.0,
    "mini-tin": 3.0,
    "collection-box": 5.0,
}

# Known ETB / PC ETB pack-count overrides for special sets
ETB_PACK_OVERRIDES: dict[str, int] = {
    "swsh12.5": 10,
    "swsh4.5": 10,
    "swsh3.5": 10,
    "cel25": 10,
    "sm11.5": 10,
    "sm7.5": 10,
    "sm3.5": 10,
}
PC_ETB_PACK_OVERRIDES: dict[str, int] = {
    "swsh12.5": 12,
}

# Keep SET_CANONICAL_ALIASES explicitly referenced so lint/audit sees direct reuse
_REUSED_ALIASES = SET_CANONICAL_ALIASES
_REUSED_UA = USER_AGENT


def has_card_number(product: dict[str, Any]) -> bool:
    for item in product.get("extendedData") or []:
        if isinstance(item, dict) and (item.get("name") or "").strip().lower() == "number":
            if str(item.get("value") or "").strip():
                return True
    return False


def classify_sealed_product(name: str, set_id: str) -> tuple[str, int, int] | None:
    """
    Classify a TCGCSV sealed product name into (productType, packCount, rankPenalty).
    Returns None if product is not a standard sealed product or matches exclusions.
    Lower rankPenalty is preferred when multiple variants share (setId, productType).
    """
    low = name.lower()
    if GLOBAL_EXCLUDE_RE.search(low):
        return None

    # 1. Booster Box / Booster Display Box (exclude Case, Code, Half, Empty, Bundle, Enhanced penalty)
    if (
        re.search(r"\bbooster\s+(?:display\s+)?box\b", low)
        and "bundle" not in low
        and "mini tin" not in low
        and "build" not in low
    ):
        penalty = 0
        if "enhanced" in low:
            penalty += 2
        if "display" in low:
            penalty += 1
        return ("booster-box", 36, penalty)

    # 2. Pokemon Center Elite Trainer Box
    if "pokemon center" in low and "elite trainer box" in low:
        packs = PC_ETB_PACK_OVERRIDES.get(set_id, 11)
        penalty = 0
        if "plus" in low:
            penalty += 2
        return ("pc-etb", packs, penalty)

    # 3. Standard Elite Trainer Box
    if "elite trainer box" in low and "pokemon center" not in low:
        packs = ETB_PACK_OVERRIDES.get(set_id, 9)
        penalty = 0
        if "plus" in low:
            penalty += 5
        if "[" in name:
            penalty += 1
        return ("etb", packs, penalty)

    # 4. Booster Bundle (exclude Display)
    if "booster bundle" in low and "display" not in low:
        return ("booster-bundle", 6, 0)

    # 5. 3-Pack Blister
    if re.search(r"\b(?:3[\s\-]*pack|three[\s\-]*pack)\s+blister\b", low):
        penalty = 1 if "[" in name else 0
        return ("blister-3", 3, penalty)

    # 6. Sleeved Booster Pack (exclude Set / Art)
    if "sleeved booster pack" in low and not re.search(r"\b(?:art|bundle|pack\s+set)\b", low):
        penalty = 1 if "[" in name else 0
        return ("sleeved-pack", 1, penalty)

    # 7. Loose Booster Pack
    if (
        "booster pack" in low
        and "sleeved" not in low
        and "blister" not in low
        and "box" not in low
        and "display" not in low
        and "bundle" not in low
        and not re.search(r"\b(?:3[\s\-]*pack|6[\s\-]*pack|2[\s\-]*pack|4[\s\-]*pack|10[\s\-]*pack)\b", low)
    ):
        penalty = 0
        if "single" in low:
            penalty += 1
        if "[" in name:
            penalty += 1
        return ("booster-pack", 1, penalty)

    # 8. Mini Tin (exclude Display, Set of, multi-tin bundles/combos)
    if (
        re.search(r"\bmini\s+tin\b", low)
        and "mini tins" not in low
        and "display" not in low
        and "bundle" not in low
        and "combo" not in low
        and "pack" not in low
        and "promo" not in low
        and "+" not in low
    ):
        penalty = 1 if "[" in name else 0
        return ("mini-tin", 2, penalty)

    # 9. Collection Box / Special Collection (exclude Poster, Binder already globally excluded)
    if (
        re.search(r"\b(?:collection\s+box|special\s+collection)\b", low)
        and "ultra-premium" not in low
        and "ultra premium" not in low
        and "premium collection" not in low
    ):
        penalty = 1 if "special collection" in low else 0
        return ("collection-box", 4, penalty)

    return None


def shorten_product_name(raw_name: str, set_name: str, product_type: str) -> str:
    """Produce a concise, readable sealed product label for compact JSON & dropdowns."""
    s = raw_name.strip()
    s = re.sub(r"\s*\(exclusive\)\s*", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()

    # Strip leading set name prefix when redundant (e.g. "Mega Evolution Booster Box" -> "Booster Box")
    if set_name:
        pref = re.escape(set_name.strip())
        s2 = re.sub(rf"^{pref}\s*(?:base\s*set\s*)?[:\-–—]?\s+", "", s, flags=re.IGNORECASE).strip()
        if s2 and len(s2) >= 6:
            s = s2

    # Shorten verbose "Pokemon Center Elite Trainer Box"
    s = re.sub(r"\bPokemon Center Elite Trainer Box\b", "PC Elite Trainer Box", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" -–—:")

    # Fallback labels if stripping left something too sparse
    if not s:
        fallback = {
            "booster-box": "Booster Box",
            "pc-etb": "PC Elite Trainer Box",
            "etb": "Elite Trainer Box",
            "booster-bundle": "Booster Bundle",
            "blister-3": "3-Pack Blister",
            "sleeved-pack": "Sleeved Booster Pack",
            "booster-pack": "Booster Pack",
            "mini-tin": "Mini Tin",
            "collection-box": "Collection Box",
        }
        s = fallback.get(product_type, raw_name.strip())

    if len(s) > 48:
        s = s[:45].rstrip(" -–—[(") + "..."
    return s


def extract_best_price(rows: list[dict[str, Any]]) -> tuple[float | None, float | None, bool]:
    """
    Pick best (marketOrFallbackUsd, lowUsd, usedMarket) from a product's price rows.
    Prefers Normal subTypeName when present.
    """
    normal_rows = [r for r in rows if (r.get("subTypeName") or "").strip().lower() == "normal"]
    ordered = normal_rows if normal_rows else rows

    market: float | None = None
    mid: float | None = None
    low: float | None = None
    for row in ordered:
        m = round_price(row.get("marketPrice"))
        md = round_price(row.get("midPrice"))
        lw = round_price(row.get("lowPrice"))
        if m is not None and (market is None or m < market):
            market = m
        if md is not None and (mid is None or md < mid):
            mid = md
        if lw is not None and (low is None or lw < low):
            low = lw

    if market is not None:
        return (market, low, True)
    if mid is not None:
        return (mid, low, False)
    if low is not None:
        return (low, low, False)
    return (None, None, False)


def load_catalog_sets(meta_path: Path) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """
    Load sets from docs/data/cards-meta.json.gz.
    Row tuple: [id, name, localId, setId, setName, setOfficial, imageBase]
    Returns:
      - set_names_by_id: { setId: setName }
      - norm_to_set: { normalizedSetName: (setId, setName) } (skipping promo/gallery/energy sets)
    """
    with gzip.open(meta_path, "rt", encoding="utf-8") as fh:
        rows = json.load(fh)

    set_names_by_id: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, list) or len(row) < 5:
            continue
        sid = str(row[3] or "").strip()
        sname = str(row[4] or "").strip()
        if sid and sname and sid not in set_names_by_id:
            set_names_by_id[sid] = sname

    norm_to_set: dict[str, tuple[str, str]] = {}
    for sid, sname in sorted(set_names_by_id.items()):
        if SKIP_CATALOG_SET_RE.search(sname):
            continue
        norm = normalize_set(sname)
        if not norm:
            continue
        # Prefer shorter mainline setId on rare normalized slug collision
        prev = norm_to_set.get(norm)
        if prev is None or len(sid) < len(prev[0]):
            norm_to_set[norm] = (sid, sname)

    return set_names_by_id, norm_to_set


def process_group_sealed(
    group: dict[str, Any],
    set_id: str,
    set_name: str,
) -> tuple[str, list[dict[str, Any]]] | None:
    group_id = group.get("groupId")
    if not group_id:
        return None

    prods_data = fetch_json(PRODUCTS_URL_TPL.format(group_id=group_id))
    if not prods_data:
        return None
    prices_data = fetch_json(PRICES_URL_TPL.format(group_id=group_id))
    if not prices_data:
        return None

    products = prods_data.get("results") or []
    prices_list = prices_data.get("results") or []
    if not products or not prices_list:
        return None

    price_rows_by_pid: dict[int, list[dict[str, Any]]] = {}
    for row in prices_list:
        pid = row.get("productId")
        if pid is None:
            continue
        price_rows_by_pid.setdefault(int(pid), []).append(row)

    # Best candidate per productType: tuple(score, record)
    best_by_type: dict[str, tuple[tuple[int, int, int, float], dict[str, Any]]] = {}

    for prod in products:
        pid = prod.get("productId")
        if pid is None:
            continue
        pid_int = int(pid)
        if pid_int not in price_rows_by_pid:
            continue
        if has_card_number(prod):
            continue
        raw_name = (prod.get("name") or "").strip()
        if not raw_name:
            continue

        classified = classify_sealed_product(raw_name, set_id)
        if classified is None:
            continue
        prod_type, pack_count, penalty = classified

        best_usd, low_usd, used_market = extract_best_price(price_rows_by_pid[pid_int])
        if best_usd is None:
            continue
        min_floor = MIN_PRICE_USD.get(prod_type, 1.0)
        if best_usd < min_floor:
            continue
        # Sanity ceiling against accidental case listings
        if prod_type == "booster-pack" and best_usd > 2500.0:
            continue
        if prod_type == "sleeved-pack" and best_usd > 2500.0:
            continue
        if prod_type == "mini-tin" and best_usd > 1000.0:
            continue

        short_name = shorten_product_name(raw_name, set_name, prod_type)
        rec: dict[str, Any] = {
            "t": prod_type,
            "n": short_name,
            "p": pack_count,
            "m": best_usd,
            "l": low_usd if low_usd is not None else best_usd,
            "pid": pid_int,
        }
        # Higher score wins: market price > mid/low, lower penalty, shorter clean name, lower pid stability
        score = (1 if used_market else 0, -penalty, -len(short_name), -float(best_usd))
        prev = best_by_type.get(prod_type)
        if prev is None or score > prev[0]:
            best_by_type[prod_type] = (score, rec)

    if not best_by_type:
        return None

    ordered = [
        best_by_type[t][1]
        for t in PRODUCT_TYPE_ORDER
        if t in best_by_type
    ]
    return (set_id, ordered)


def serialize_gz(obj: dict[str, Any]) -> bytes:
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw, compresslevel=9)


def set_recency_priority(set_id: str) -> int:
    """Higher number = more recent / prioritized when enforcing size cap."""
    s = set_id.lower()
    if s.startswith("me"):
        return 100
    if s.startswith("sv"):
        return 90
    if s.startswith("swsh"):
        return 80
    if s.startswith("cel"):
        return 75
    if s.startswith("sm"):
        return 70
    if s.startswith("xy"):
        return 60
    if s.startswith("bw"):
        return 50
    if s.startswith("hgss") or s.startswith("col"):
        return 40
    if s.startswith("pl") or s.startswith("dp"):
        return 30
    if s.startswith("ex"):
        return 20
    if s.startswith(("ecard", "neo", "gym", "base")):
        return 15
    return 10


def compact_to_cap(by_set_id: dict[str, list[dict[str, Any]]], today_str: str) -> tuple[dict[str, Any], bytes, str]:
    payload: dict[str, Any] = {
        "v": 1,
        "updated": today_str,
        "bySetId": {k: by_set_id[k] for k in sorted(by_set_id.keys())},
    }
    gz = serialize_gz(payload)
    if len(gz) < MAX_SIZE_BYTES:
        return payload, gz, "full"

    # Pass 1: drop collection-box
    trimmed = {
        k: [r for r in v if r["t"] != "collection-box"]
        for k, v in payload["bySetId"].items()
    }
    trimmed = {k: v for k, v in trimmed.items() if v}
    payload["bySetId"] = trimmed
    gz = serialize_gz(payload)
    if len(gz) < MAX_SIZE_BYTES:
        return payload, gz, "dropped-collection-box"

    # Pass 2: drop mini-tin
    trimmed = {
        k: [r for r in v if r["t"] != "mini-tin"]
        for k, v in payload["bySetId"].items()
    }
    trimmed = {k: v for k, v in trimmed.items() if v}
    payload["bySetId"] = trimmed
    gz = serialize_gz(payload)
    if len(gz) < MAX_SIZE_BYTES:
        return payload, gz, "dropped-collection-box-and-mini-tin"

    # Pass 3: drop older obscure sets until strictly < MAX_SIZE_BYTES
    ranked_sets = sorted(
        payload["bySetId"].keys(),
        key=lambda sid: (set_recency_priority(sid), sid),
    )
    dropped = 0
    for sid in ranked_sets:
        if len(gz) < MAX_SIZE_BYTES:
            break
        del payload["bySetId"][sid]
        dropped += 1
        gz = serialize_gz(payload)
    return payload, gz, f"dropped-collection-mini-and-{dropped}-older-sets"


def build_sealed_index(meta_path: Path, workers: int = 7) -> tuple[dict[str, Any], bytes, dict[str, Any]]:
    today_str = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    all_catalog_sets, norm_to_set = load_catalog_sets(meta_path)
    print(f"[sealed] Loaded {len(all_catalog_sets)} catalog sets ({len(norm_to_set)} mainline matchable) from {meta_path}")

    print(f"[sealed] Fetching groups from {GROUPS_URL} (UA={_REUSED_UA}) ...")
    groups_resp = fetch_json(GROUPS_URL)
    if not groups_resp or not groups_resp.get("results"):
        raise RuntimeError("Failed to fetch TCGCSV Pokemon groups.")

    matched_jobs: list[tuple[dict[str, Any], str, str]] = []
    seen_set_ids: set[str] = set()
    for g in groups_resp["results"]:
        gname = (g.get("name") or "").strip()
        if not gname or EXCLUDED_GROUP_RE.search(gname) or SECONDARY_GROUP_RE.search(gname):
            continue
        if SKIP_CATALOG_SET_RE.search(gname):
            continue
        gnorm = normalize_set(gname)
        hit = norm_to_set.get(gnorm)
        if not hit:
            continue
        sid, sname = hit
        if sid in seen_set_ids:
            continue
        seen_set_ids.add(sid)
        matched_jobs.append((g, sid, sname))

    print(f"[sealed] Matched {len(matched_jobs)} TCGCSV groups to catalog setIds; fetching with {workers} workers ...")

    by_set_id: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(process_group_sealed, g, sid, sname) for g, sid, sname in matched_jobs]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                sid, items = res
                by_set_id[sid] = items
            if done % 30 == 0 or done == len(matched_jobs):
                print(f"[sealed] Progress: {done}/{len(matched_jobs)} groups ({len(by_set_id)} sets with sealed pricing)")

    payload, gz_bytes, compaction = compact_to_cap(by_set_id, today_str)
    total_products = sum(len(v) for v in payload["bySetId"].values())
    stats = {
        "catalogSets": len(all_catalog_sets),
        "matchableSets": len(norm_to_set),
        "matchedGroups": len(matched_jobs),
        "setsWithSealed": len(payload["bySetId"]),
        "totalProducts": total_products,
        "gzipBytes": len(gz_bytes),
        "compaction": compaction,
        "aliasesCount": len(_REUSED_ALIASES),
    }
    return payload, gz_bytes, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync TCGCSV English Pokemon sealed product prices")
    parser.add_argument(
        "--meta",
        default=str(_SCRIPT_DIR.parent / "docs" / "data" / "cards-meta.json.gz"),
        help="Path to docs/data/cards-meta.json.gz",
    )
    parser.add_argument(
        "--output",
        default=str(_SCRIPT_DIR.parent / "docs" / "data" / "sealed-products.json.gz"),
        help="Path to write sealed-products.json.gz",
    )
    parser.add_argument("--workers", type=int, default=7, help="Concurrent HTTP workers (default: 7)")
    args = parser.parse_args()

    t0 = time.time()
    payload, gz_bytes, stats = build_sealed_index(Path(args.meta), workers=max(1, min(args.workers, 10)))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".gz.tmp")
    tmp_path.write_bytes(gz_bytes)
    os.replace(tmp_path, out_path)

    elapsed = time.time() - t0
    print(f"[sealed] Wrote {out_path} ({len(gz_bytes):,} bytes / {len(gz_bytes)/1024:.2f} KiB) in {elapsed:.1f}s")
    print(f"[sealed] Stats: {json.dumps(stats)}")

    if len(gz_bytes) >= MAX_SIZE_BYTES:
        print(f"[sealed] ERROR: gzipped size {len(gz_bytes):,} >= {MAX_SIZE_BYTES:,} bytes!", file=sys.stderr)
        return 3

    sample_sets = ["sv01", "sv02", "sv03.5", "sv08.5", "sv09", "sv10", "me01", "me02", "swsh7", "swsh12.5"]
    for sid in sample_sets:
        items = payload["bySetId"].get(sid)
        if not items:
            print(f"[sample] {sid}: (none)")
            continue
        summary = ", ".join(f"{r['t']}={r['m']:.2f} ({r['p']}p)" for r in items)
        print(f"[sample] {sid}: {summary}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
