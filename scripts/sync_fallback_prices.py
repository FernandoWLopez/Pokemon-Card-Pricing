#!/usr/bin/env python3
"""
Sync compact TCGplayer fallback pricing from TCGCSV (Pokemon category 3)
into docs/data/tcgcsv-fallback.json.gz.

Uses Python standard library only (zero pip dependencies) so it runs cleanly
locally and in GitHub Actions ($0 free tier).

Contract: CONTRACTS.md §5 (docs/data/tcgcsv-fallback.json.gz)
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
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "PokeScannerApp/1.0 (+https://github.com/pokemon-card-scanner)"
GROUPS_URL = "https://tcgcsv.com/tcgplayer/3/groups"
PRODUCTS_URL_TPL = "https://tcgcsv.com/tcgplayer/3/{group_id}/products"
PRICES_URL_TPL = "https://tcgcsv.com/tcgplayer/3/{group_id}/prices"

MAX_SIZE_BYTES = 2_500_000  # 2.5 MB hard ceiling

SUBTYPE_MAP = {
    "normal": "normal",
    "holofoil": "holofoil",
    "reverse holofoil": "reverse-holofoil",
    "1st edition holofoil": "1st-edition-holofoil",
    "1st edition": "1st-edition",
    "1st edition normal": "1st-edition",
    "unlimited holofoil": "unlimited-holofoil",
    "unlimited": "unlimited",
    "unlimited normal": "unlimited",
}

EXCLUDE_NAME_PATTERNS = re.compile(
    r"\b("
    r"oversize|oversized|jumbo|code\s*card|booster\s*(box|pack|bundle)|"
    r"elite\s*trainer\s*box|theme\s*deck|battle\s*deck|build\s*&\s*battle|"
    r"blister|collection\s*box|collector\s*chest|tin\b|mini\s*tin|"
    r"sealed\s*case|display\s*box|binder|playmat|deck\s*box|sleeves|"
    r"coin\b|pin\b|sticker|poster|digital|tcg\s*live|world\s*championships"
    r")\b",
    re.IGNORECASE,
)

SPECIAL_VARIANT_PENALTY_RE = re.compile(
    r"\b(staff|prerelease|pre-release|cosmos|cracked\s*ice|shattered\s*glass|"
    r"league|professor|stamped|pokemon\s*center|master\s*ball|poke\s*ball|"
    r"shadowless|error|misprint|deck\s*exclusiv|non-holo)\b",
    re.IGNORECASE,
)

# Parenthetical suffixes that TCGplayer adds but TCGdex card names omit
STRIP_PAREN_RE = re.compile(
    r"\s*\((?:"
    r"full\s*art|alternate\s*full\s*art|alternate\s*art|alt\s*art|"
    r"secret|rainbow|gold|hyper|illustration\s*rare|special\s*illustration\s*rare|"
    r"shiny|radiant|galarian\s*gallery|trainer\s*gallery|amazing\s*rare|"
    r"classic\s*collection|promo|black\s*star\s*promo|box\s*topper|"
    r"team\s*plasma|delta\s*species|cosmos\s*holo|cracked\s*ice\s*holo|"
    r"non-holo|holo|reverse\s*holo|prerelease|staff|stamped|"
    r"jp\s*exclusive|exclusive|red\s*cheeks|yellow\s*cheeks|"
    r"unlimited|1st\s*edition|shadowless|\d+/\d+|#\d+"
    r")[^)]*\)",
    re.IGNORECASE,
)


def fetch_json(url: str, retries: int = 3, timeout: int = 25) -> dict[str, Any] | None:
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            last_err = e
            backoff = (1.5 ** attempt) + (0.5 if e.code == 429 else 0.2)
            time.sleep(backoff)
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    print(f"[warn] Failed {url}: {last_err}", file=sys.stderr)
    return None


def extract_number(product: dict[str, Any]) -> str | None:
    ext = product.get("extendedData") or []
    for item in ext:
        if not isinstance(item, dict):
            continue
        k = (item.get("name") or "").strip().lower()
        if k == "number":
            val = str(item.get("value") or "").strip()
            if val:
                return val
    # Fallback: parse trailing " - BW38" or " - 199/165" from name
    name = product.get("name") or ""
    m = re.search(r"\s-\s([A-Za-z]{0,4}\d+[A-Za-z]?(?:/[A-Za-z]?\d+)?)\s*$", name)
    if m:
        return m.group(1)
    return None


def normalize_local_id(raw_number: str) -> str:
    """
    Normalize card number to match TCGdex localId:
    - Takes token before '/' (e.g. '051/099' -> '051', 'BW38' -> 'BW38')
    - Keeps alnum only, lowercased
    - Strips leading zeros after optional alpha prefix ('051'->'51', 'bw005'->'bw5', 'sv001'->'sv1')
    """
    base = raw_number.strip().split("/")[0].strip()
    alnum = re.sub(r"[^a-z0-9]", "", base.lower())
    if not alnum:
        return ""
    return re.sub(r"^([a-z]*)0+(\d+)$", r"\1\2", alnum)


def clean_card_name(raw_name: str, raw_number: str | None) -> str:
    name = raw_name.strip()
    # Strip trailing " - <number>" or " - 123/456" or " - BW38"
    if raw_number:
        num_esc = re.escape(raw_number.strip())
        name = re.sub(rf"\s*[-–—]\s*{num_esc}\s*$", "", name, flags=re.IGNORECASE)
        base_num = raw_number.strip().split("/")[0].strip()
        if base_num:
            base_esc = re.escape(base_num)
            name = re.sub(
                rf"\s*[-–—]\s*{base_esc}(?:/[A-Za-z0-9]+)?\s*$",
                "",
                name,
                flags=re.IGNORECASE,
            )
    # Generic trailing " - 051/099" or " - BW38"
    name = re.sub(
        r"\s*[-–—]\s*[A-Za-z]{0,4}\d+[A-Za-z]?(?:/[A-Za-z]?\d+)?\s*$",
        "",
        name,
    )
    # Strip bracketed/parenthetical TCGplayer descriptors
    name = STRIP_PAREN_RE.sub("", name)
    name = re.sub(r"\s*\[[^\]]+\]\s*", " ", name)
    # Clean stray whitespace/dashes
    name = re.sub(r"\s+", " ", name).strip(" -–—")
    return name


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def normalize_set(set_name: str) -> str:
    s = set_name.lower()
    s = re.sub(r"^(sv|swsh|sm|xy|bw|hgss|dp|ex|me)\s*:\s*", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def round_price(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if f <= 0:
            return None
        return round(f, 2)
    except (TypeError, ValueError):
        return None


def price_score(entry: dict[str, Any]) -> tuple[int, int, float]:
    """Ranking tie-breaker when two products share the same primary key."""
    is_special = 1 if SPECIAL_VARIANT_PENALTY_RE.search(entry.get("_rawName", "")) else 0
    prices = entry.get("prices", {})
    has_market = sum(1 for p in prices.values() if p.get("marketPrice") is not None)
    best_market = max((p.get("marketPrice") or 0.0 for p in prices.values()), default=0.0)
    # Lower is_special is better (0 beats 1), then more priced finishes, then positive market
    return (-is_special, has_market, 1.0 if best_market > 0 else 0.0)


def process_group(group: dict[str, Any], today_str: str) -> list[tuple[str, str, dict[str, Any]]]:
    group_id = group.get("groupId")
    set_name = (group.get("name") or "").strip()
    if not group_id:
        return []

    prods_data = fetch_json(PRODUCTS_URL_TPL.format(group_id=group_id))
    if not prods_data:
        return []
    prices_data = fetch_json(PRICES_URL_TPL.format(group_id=group_id))
    if not prices_data:
        return []

    products = prods_data.get("results") or []
    prices_list = prices_data.get("results") or []
    if not products or not prices_list:
        return []

    prices_by_pid: dict[int, dict[str, dict[str, float | None]]] = {}
    for row in prices_list:
        pid = row.get("productId")
        if pid is None:
            continue
        sub_raw = (row.get("subTypeName") or "").strip().lower()
        sub_key = SUBTYPE_MAP.get(sub_raw)
        if not sub_key:
            continue
        low = round_price(row.get("lowPrice"))
        mid = round_price(row.get("midPrice"))
        high = round_price(row.get("highPrice"))
        market = round_price(row.get("marketPrice"))
        direct_low = round_price(row.get("directLowPrice"))
        if market is None and mid is None and low is None:
            continue
        prices_by_pid.setdefault(pid, {})[sub_key] = {
            "lowPrice": low,
            "midPrice": mid,
            "highPrice": high,
            "marketPrice": market,
            "directLowPrice": direct_low,
        }

    records: list[tuple[str, str, dict[str, Any]]] = []
    norm_set = normalize_set(set_name)

    for prod in products:
        pid = prod.get("productId")
        if pid not in prices_by_pid:
            continue
        raw_name = (prod.get("name") or "").strip()
        if not raw_name or EXCLUDE_NAME_PATTERNS.search(raw_name):
            continue

        raw_number = extract_number(prod)
        if not raw_number:
            continue
        norm_num = normalize_local_id(raw_number)
        if not norm_num:
            continue

        cleaned_name = clean_card_name(raw_name, raw_number)
        norm_name = normalize_name(cleaned_name)
        if not norm_name:
            continue

        primary_key = f"{norm_name}|{norm_num}"
        set_key = f"{norm_name}|{norm_num}|{norm_set}" if norm_set else primary_key

        entry = {
            "productId": int(pid),
            "groupId": int(group_id),
            "name": cleaned_name,
            "number": raw_number,
            "setName": set_name,
            "prices": prices_by_pid[pid],
            "updated": today_str,
            "_rawName": raw_name,
        }
        records.append((primary_key, set_key, entry))

    return records


def is_promo_group(set_name: str) -> bool:
    s = set_name.lower()
    return any(
        tok in s
        for tok in ("promo", "mcdonald", "pop series", "trainer kit", "prize pack", "trick or trade", "celebrations", "futsal", "burger king")
    )


def serialize_gz(obj: dict[str, Any]) -> bytes:
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw, compresslevel=9)


def build_fallback_index(workers: int = 7, only_groups: list[int] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    today_str = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    print(f"[sync] Fetching groups from {GROUPS_URL} ...")
    groups_resp = fetch_json(GROUPS_URL)
    if not groups_resp or not groups_resp.get("results"):
        raise RuntimeError("Failed to fetch TCGCSV Pokemon groups.")

    groups = groups_resp["results"]
    if only_groups:
        only_set = set(only_groups)
        groups = [g for g in groups if g.get("groupId") in only_set]

    print(f"[sync] Processing {len(groups)} groups with {workers} workers ...")

    primary_map: dict[str, dict[str, Any]] = {}
    set_specific_map: dict[str, dict[str, Any]] = {}
    collided_primaries: set[str] = set()
    groups_ok = 0
    total_singles = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        fut_to_group = {ex.submit(process_group, g, today_str): g for g in groups}
        done_count = 0
        for fut in concurrent.futures.as_completed(fut_to_group):
            done_count += 1
            recs = fut.result()
            if recs:
                groups_ok += 1
                total_singles += len(recs)
            for primary_key, set_key, entry in recs:
                existing = primary_map.get(primary_key)
                if existing is None:
                    primary_map[primary_key] = entry
                else:
                    collided_primaries.add(primary_key)
                    # Record old primary in set-specific map too
                    old_set_key = f"{primary_key}|{normalize_set(existing['setName'])}"
                    if old_set_key not in set_specific_map or price_score(existing) > price_score(set_specific_map[old_set_key]):
                        set_specific_map[old_set_key] = existing
                    if price_score(entry) > price_score(existing):
                        primary_map[primary_key] = entry
                if set_key != primary_key:
                    prev_s = set_specific_map.get(set_key)
                    if prev_s is None or price_score(entry) > price_score(prev_s):
                        set_specific_map[set_key] = entry
            if done_count % 40 == 0 or done_count == len(groups):
                print(f"[sync] Progress: {done_count}/{len(groups)} groups ({len(primary_map)} unique keys)")

    def strip_internal(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    # Merge primary keys + set-specific disambiguation keys ONLY for collided primaries
    output: dict[str, Any] = {}
    for k, v in primary_map.items():
        output[k] = strip_internal(v)

    collision_keys_added = 0
    for sk, sv in set_specific_map.items():
        pk = "|".join(sk.split("|")[:2])
        if pk in collided_primaries and sk not in output:
            output[sk] = strip_internal(sv)
            collision_keys_added += 1

    # Size check & smart compaction if needed to stay strictly < MAX_SIZE_BYTES
    gz_bytes = serialize_gz(output)
    compaction_note = "full-all-groups"

    if len(gz_bytes) > MAX_SIZE_BYTES:
        print(f"[sync] Full index {len(gz_bytes):,}B > {MAX_SIZE_BYTES:,}B; dropping collision aliases ...")
        output = {k: strip_internal(v) for k, v in primary_map.items()}
        collision_keys_added = 0
        gz_bytes = serialize_gz(output)
        compaction_note = "primary-keys-only"

    if len(gz_bytes) > MAX_SIZE_BYTES:
        print(f"[sync] Primary-only {len(gz_bytes):,}B > {MAX_SIZE_BYTES:,}B; trimming null sub-price keys ...")
        for entry in output.values():
            for pdict in entry["prices"].values():
                for pk in list(pdict.keys()):
                    if pdict[pk] is None:
                        del pdict[pk]
        gz_bytes = serialize_gz(output)
        compaction_note = "trimmed-nulls"

    if len(gz_bytes) > MAX_SIZE_BYTES:
        print(f"[sync] Still {len(gz_bytes):,}B > {MAX_SIZE_BYTES:,}B; prioritizing promos + higher-value cards ...")
        # Always keep all promo groups + cards with marketPrice >= $1.00
        filtered: dict[str, Any] = {}
        for k, entry in output.items():
            best = max((p.get("marketPrice") or p.get("midPrice") or 0.0 for p in entry["prices"].values()), default=0.0)
            if is_promo_group(entry["setName"]) or best >= 1.0:
                filtered[k] = entry
        output = filtered
        gz_bytes = serialize_gz(output)
        compaction_note = "promos-plus-1usd"

    stats = {
        "groupsTotal": len(groups),
        "groupsWithPrices": groups_ok,
        "singlesScanned": total_singles,
        "primaryKeys": len(primary_map),
        "collisionKeysAdded": collision_keys_added,
        "outputEntries": len(output),
        "gzipBytes": len(gz_bytes),
        "compaction": compaction_note,
    }
    return output, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync TCGCSV Pokemon fallback prices")
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent.parent / "docs" / "data" / "tcgcsv-fallback.json.gz"),
        help="Path to write tcgcsv-fallback.json.gz",
    )
    parser.add_argument("--workers", type=int, default=7, help="Concurrent HTTP workers (default: 7)")
    parser.add_argument("--verify-key", default="zekromex|bw38", help="Key to verify in output")
    args = parser.parse_args()

    t0 = time.time()
    output, stats = build_fallback_index(workers=max(1, min(args.workers, 10)))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gz_bytes = serialize_gz(output)

    tmp_path = out_path.with_suffix(".gz.tmp")
    tmp_path.write_bytes(gz_bytes)
    os.replace(tmp_path, out_path)

    elapsed = time.time() - t0
    print(f"[sync] Wrote {out_path} ({len(gz_bytes):,} bytes / {len(gz_bytes)/1_048_576:.2f} MB) in {elapsed:.1f}s")
    print(f"[sync] Stats: {json.dumps(stats)}")

    if args.verify_key:
        hit = output.get(args.verify_key)
        if hit:
            print(f"[verify] FOUND '{args.verify_key}': {json.dumps(hit)}")
        else:
            print(f"[verify] WARNING: '{args.verify_key}' NOT FOUND!", file=sys.stderr)
            return 2

    if len(gz_bytes) > MAX_SIZE_BYTES:
        print(f"[verify] ERROR: File exceeds {MAX_SIZE_BYTES:,} bytes!", file=sys.stderr)
        return 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
