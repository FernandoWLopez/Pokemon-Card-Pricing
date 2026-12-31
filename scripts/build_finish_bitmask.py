#!/usr/bin/env python3
"""
Build the compact 1-byte-per-card finish bitmask aligned 1-to-1 with
docs/data/cards-meta.json.gz and write docs/data/card-finishes.bin.gz.

Data sources:
  1. TCGdex REST API: https://api.tcgdex.net/v2/en/cards/{id}
     (never uses pokemontcg.io)
  2. Local cross-check: docs/data/tcgcsv-fallback.json.gz

Bitmask layout (1 unsigned byte per card, length == len(cards-meta.json.gz)):
  bit 0 ( 1): normal          (non-holo)
  bit 1 ( 2): holofoil
  bit 2 ( 4): reverseHolofoil
  bit 3 ( 8): firstEdition
  bit 4 (16): promo           (wPromo or promo set IDs)
  bit 5 (32): fullArtOrUltra  (ultra/secret/SIR/IR/shiny/EX/ex/GX/VMAX/VSTAR/...)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import re
import threading
import time
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter

USER_AGENT = "PokeScannerApp/1.0 (+https://github.com/pokemon-card-scanner)"
TCGDEX_CARD_URL = "https://api.tcgdex.net/v2/en/cards/{card_id}"

# Bitmask definitions
BIT_NORMAL = 1 << 0             # 1
BIT_HOLOFOIL = 1 << 1           # 2
BIT_REVERSE_HOLOFOIL = 1 << 2   # 4
BIT_FIRST_EDITION = 1 << 3      # 8
BIT_PROMO = 1 << 4              # 16
BIT_FULL_ART_OR_ULTRA = 1 << 5  # 32

BIT_FINISH_ANY = BIT_NORMAL | BIT_HOLOFOIL | BIT_REVERSE_HOLOFOIL

BIT_NAMES: list[tuple[int, str]] = [
    (BIT_NORMAL, "normal"),
    (BIT_HOLOFOIL, "holofoil"),
    (BIT_REVERSE_HOLOFOIL, "reverseHolofoil"),
    (BIT_FIRST_EDITION, "firstEdition"),
    (BIT_PROMO, "promo"),
    (BIT_FULL_ART_OR_ULTRA, "fullArtOrUltra"),
]

PROMO_SET_IDS = {
    "bwp",
    "xyp",
    "smp",
    "swshp",
    "svp",
    "dpp",
    "hgssp",
    "basep",
    "np",
    "mep",
    "p-a",
    "fut2020",
}

# Explicit TCGdex setId -> allowed normalized TCGCSV set names so cross-checking
# never mixes finishes across different sets that share card name + number.
EXPLICIT_SET_ALIASES: dict[str, set[str]] = {
    "base1": {"baseset", "basesetshadowless"},
    "basep": {"wotcpromo"},
    "bwp": {"blackandwhitepromos"},
    "dpp": {"diamondandpearlpromos"},
    "hgssp": {"hgsspromos"},
    "np": {"nintendopromos"},
    "smp": {"smpromos"},
    "svp": {"scarletandvioletpromocards"},
    "swshp": {"swordandshieldpromocards"},
    "xyp": {"xypromos"},
    "mep": {"megaevolutionpromo"},
    "ecard1": {"expedition", "expeditionbaseset"},
    "ru1": {"rumble", "pokemonrumble"},
    "sm1": {"smbaseset", "sunandmoon"},
    "sm115": {"hiddenfates"},
    "sma": {"hiddenfatesshinyvault"},
    "sv01": {"scarletandvioletbaseset", "scarletandviolet"},
    "sv03.5": {"scarletandviolet151", "151"},
    "swsh1": {"swordandshieldbaseset", "swordandshield"},
    "swsh4.5": {"shiningfates", "shiningfatesshinyvault"},
    "swsh9": {"brilliantstars", "brilliantstarstrainergallery"},
    "swsh10": {"astralradiance", "astralradiancetrainergallery"},
    "swsh11": {"lostorigin", "lostorigintrainergallery"},
    "swsh12": {"silvertempest", "silvertempesttrainergallery"},
    "swsh12.5": {"crownzenith", "crownzenithgalariangallery"},
    "xy1": {"xybaseset", "xy"},
    "cel25": {"celebrations", "celebrationsclassiccollection"},
    "g1": {"generations", "generationsradiantcollection"},
    "bw11": {"legendarytreasures", "legendarytreasuresradiantcollection"},
    "30th": {"30thcelebration", "30thcelebrationclassiccollection"},
}

# Pocket digital sets never appear in physical TCGCSV data.
POCKET_SET_RE = re.compile(r"^(?:[AB]\d+[a-z]?|P-[A-Z])$")

# Full-art / ultra rarity substring terms
ULTRA_RARITY_SUBSTRINGS = (
    "ultra",
    "secret",
    "hyper",
    "illustration",
    "special illustration",
    "shiny",
    "rainbow",
    "gold",
    "amazing",
    "radiant",
    "full art",
    "ace spec",
    "double rare",
    "prime",
    "legend",
    "vmax",
    "vstar",
    "mega hyper",
    "mega attack rare",
    "black white rare",
    "futuristic rare",
    "one star",
    "two star",
    "three star",
    "crown",
)
# Word-bounded short rarity tokens so "ex"/"gx" don't accidentally match unrelated words
ULTRA_RARITY_WORD_RE = re.compile(r"\b(?:ex|gx|vmax|vstar|lv\.?\s*x)\b", re.IGNORECASE)

# Card name patterns indicating Ultra / Full-Art / Special mechanic cards.
# Verified across all 22,127 catalog cards: lowercase \bex\b matches ONLY Pokemon ex cards.
ULTRA_NAME_RE = re.compile(r"\b(?:VMAX|VSTAR|V-UNION|GX|EX|ex|BREAK|LEGEND|Prime)\b")
ENDS_WITH_V_RE = re.compile(r"\sV$")

ICONIC_VERIFY_IDS = [
    "base2-13",
    "base2-29",
    "base3-5",
    "base3-20",
    "base5-8",
    "base5-25",
    "ecard1-27",
    "ecard1-63",
    "bwp-BW38",
    "bw4-51",
    "base1-4",
    "sv03-223",
    "sv03-125",
]


def decode_mask(mask: int) -> list[str]:
    return [name for bit, name in BIT_NAMES if mask & bit]


def normalize_local_id(raw_number: str) -> str:
    base = raw_number.strip().split("/")[0].strip()
    alnum = re.sub(r"[^a-z0-9]", "", base.lower())
    if not alnum:
        return ""
    return re.sub(r"^([a-z]*)0+(\d+)$", r"\1\2", alnum)


def normalize_name(name: str) -> str:
    s = name.replace("◇", " prism star ").replace("♂", " m ").replace("♀", " f ")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", s.lower())


def strip_trailing_card_code(name: str) -> str:
    """
    Strip trailing TCGplayer disambiguation suffixes like:
      'Venomoth (13)', 'Tepig (BW02)', 'Dragalge - XY10'.
    """
    s = re.sub(r"\s*\([A-Za-z]{0,4}\d+[A-Za-z]?\)\s*$", "", name).strip()
    s = re.sub(r"\s*[-–—]\s*[A-Za-z]{0,4}\d+[A-Za-z]?\s*$", "", s).strip()
    return s


def normalize_set_canonical(set_name: str) -> str:
    s = set_name.lower().strip()
    # Strip era/code prefixes like 'SV03:', 'SWSH09:', 'SM -', 'XY -', 'ME01:', 'ME:', 'SV:', 'EX '
    s = re.sub(r"^(?:sv|swsh|sm|xy|bw|hgss|dp|pl|me)\s*\d*(?:\.\d+)?[a-z]?\s*[:\-–]\s*", "", s)
    s = re.sub(r"^ex\s+", "", s)
    s = re.sub(r"\bpok[eé]mon\b", "", s)
    s = s.replace("&", "and")
    return re.sub(r"[^a-z0-9]", "", s)


def finish_key_to_bits(raw_key: str) -> int:
    """Map a TCGplayer/TCGCSV finish key to finish bitmask bits."""
    k = re.sub(r"[\s_]+", "-", raw_key.strip().lower())
    mask = 0
    if k in ("normal", "unlimited", "unlimited-normal"):
        mask |= BIT_NORMAL
    elif k in ("holofoil", "unlimited-holofoil"):
        mask |= BIT_HOLOFOIL
    elif k in ("reverse-holofoil", "reverse"):
        mask |= BIT_REVERSE_HOLOFOIL
    elif k in ("1st-edition-holofoil", "first-edition-holofoil"):
        mask |= BIT_HOLOFOIL | BIT_FIRST_EDITION
    elif k in ("1st-edition", "1st-edition-normal", "first-edition", "first-edition-normal"):
        mask |= BIT_NORMAL | BIT_FIRST_EDITION
    return mask


def is_promo_card(set_id: str, set_name: str, variants: dict[str, Any] | None, rarity: str | None) -> bool:
    if variants and variants.get("wPromo"):
        return True
    sid = set_id.lower()
    if sid in PROMO_SET_IDS or sid.startswith("pop"):
        return True
    if rarity and "promo" in rarity.lower():
        return True
    return False


def is_full_art_or_ultra(name: str, rarity: str | None) -> bool:
    r_low = (rarity or "").strip().lower()
    if r_low:
        for tok in ULTRA_RARITY_SUBSTRINGS:
            if tok in r_low:
                return True
        if ULTRA_RARITY_WORD_RE.search(r_low):
            return True
    if ULTRA_NAME_RE.search(name):
        return True
    if ENDS_WITH_V_RE.search(name):
        # Exclude non-V-mechanic cards such as DP Unown V (Uncommon)
        if (
            any(tok in r_low for tok in ("rare", "ultra", "holo", "promo", "secret", "hyper", "shiny", "rainbow", "gold"))
            or r_low == "none"
        ):
            return True
    return False


def build_tcgcsv_lookup(
    fallback_data: dict[str, Any],
) -> dict[tuple[str, str, str], set[str]]:
    """
    Index TCGCSV entries by (canonical_set_name, normalized_card_name, normalized_local_id)
    -> set of finish keys. Indexes both raw name and trailing '(num)'-stripped name so
    WotC/e-Card entries like 'Venomoth (13)' align cleanly with 'Venomoth' #13.
    """
    index: dict[tuple[str, str, str], set[str]] = {}
    for entry in fallback_data.values():
        if not isinstance(entry, dict):
            continue
        prices = entry.get("prices")
        if not isinstance(prices, dict) or not prices:
            continue
        set_canon = normalize_set_canonical(str(entry.get("setName") or ""))
        num_norm = normalize_local_id(str(entry.get("number") or ""))
        raw_name = str(entry.get("name") or "")
        if not set_canon or not num_norm or not raw_name:
            continue
        finishes = set(prices.keys())
        names_to_index = {normalize_name(raw_name)}
        stripped = strip_trailing_card_code(raw_name)
        if stripped != raw_name:
            names_to_index.add(normalize_name(stripped))
        for nm in names_to_index:
            if not nm:
                continue
            key = (set_canon, nm, num_norm)
            bucket = index.get(key)
            if bucket is None:
                index[key] = set(finishes)
            else:
                bucket.update(finishes)
    return index


def lookup_tcgcsv_finishes(
    tcgcsv_index: dict[tuple[str, str, str], set[str]],
    name: str,
    local_id: str,
    set_id: str,
    set_name: str,
) -> set[str]:
    if POCKET_SET_RE.match(set_id):
        return set()
    nm = normalize_name(name)
    num = normalize_local_id(local_id)
    if not nm or not num:
        return set()

    candidate_sets: set[str] = {normalize_set_canonical(set_name)}
    sid_low = set_id.lower()
    if sid_low in EXPLICIT_SET_ALIASES:
        candidate_sets.update(EXPLICIT_SET_ALIASES[sid_low])

    found: set[str] = set()
    for cs in candidate_sets:
        hits = tcgcsv_index.get((cs, nm, num))
        if hits:
            found.update(hits)
    return found


class TCGdexFetcher:
    def __init__(self, workers: int = 24, timeout: float = 15.0, max_retries: int = 5) -> None:
        self.workers = workers
        self.timeout = timeout
        self.max_retries = max_retries
        self._local = threading.local()

    def _get_session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            sess.headers.update({
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
            })
            self._local.session = sess
        return sess

    def fetch_card(self, card_id: str) -> tuple[str, dict[str, Any] | None, str]:
        url = TCGDEX_CARD_URL.format(card_id=urllib.parse.quote(card_id, safe=""))
        sess = self._get_session()
        last_status = "err"
        for attempt in range(self.max_retries):
            try:
                resp = sess.get(url, timeout=self.timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    tp_raw = ((data.get("pricing") or {}).get("tcgplayer") or {})
                    tp_keys = [k for k in tp_raw.keys() if k not in ("unit", "updated")]
                    vd = [v for v in (data.get("variants_detailed") or []) if isinstance(v, dict)]
                    vd_first_ed = any("1st-edition" in (v.get("stamp") or []) for v in vd)
                    # TCGdex synthesizes [{"type": "normal", "variantId": "generated"}] when
                    # a card's upstream variants were never populated (common in XY/SM/BWP/Pocket).
                    vd_generated_only = bool(vd) and all(v.get("variantId") == "generated" for v in vd)
                    compact = {
                        "rarity": data.get("rarity"),
                        "variants": data.get("variants") or {},
                        "tp_keys": tp_keys,
                        "vd_first_ed": vd_first_ed,
                        "vd_generated_only": vd_generated_only,
                    }
                    return card_id, compact, "ok"
                if resp.status_code == 404:
                    return card_id, None, "404"
                last_status = f"http_{resp.status_code}"
                backoff = min(8.0, (0.5 * (2 ** attempt)) + (1.0 if resp.status_code == 429 else 0.0))
                time.sleep(backoff)
            except Exception as exc:
                last_status = type(exc).__name__
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
        return card_id, None, last_status

    def fetch_all(
        self,
        card_ids: list[str],
        progress_every: int = 2000,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
        results: dict[str, dict[str, Any]] = {}
        status_counts: dict[str, int] = {}
        total = len(card_ids)
        t0 = time.time()
        done = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as ex:
            futures = [ex.submit(self.fetch_card, cid) for cid in card_ids]
            for fut in concurrent.futures.as_completed(futures):
                cid, compact, status = fut.result()
                done += 1
                status_counts[status] = status_counts.get(status, 0) + 1
                if compact is not None:
                    results[cid] = compact
                if done % progress_every == 0 or done == total:
                    elapsed = max(0.001, time.time() - t0)
                    rate = done / elapsed
                    print(
                        f"[tcgdex] Progress: {done:5d}/{total} ({100.0 * done / total:5.1f}%) "
                        f"| {elapsed:5.1f}s | {rate:5.1f} req/s | ok={status_counts.get('ok', 0)}",
                        flush=True,
                    )
        return results, status_counts


def compute_card_mask(
    card_id: str,
    name: str,
    local_id: str,
    set_id: str,
    set_name: str,
    tcgdex_info: dict[str, Any] | None,
    tcgcsv_finishes: set[str],
) -> tuple[int, dict[str, bool]]:
    """
    Compute the 1-byte finish bitmask for one card and return provenance flags.
    """
    mask = 0
    rarity: str | None = None
    variants: dict[str, Any] = {}
    used_tcgdex = False
    tcgdex_curated = False
    tcgdex_generated = False
    tcgcsv_enriched = False
    tcgdex_tp_enriched = False
    used_fallback = False

    if tcgdex_info is not None:
        used_tcgdex = True
        rarity = tcgdex_info.get("rarity")
        variants = tcgdex_info.get("variants") or {}
        tcgdex_generated = bool(tcgdex_info.get("vd_generated_only"))
        if not tcgdex_generated:
            tcgdex_curated = True
            if variants.get("normal"):
                mask |= BIT_NORMAL
            if variants.get("holo"):
                mask |= BIT_HOLOFOIL
            if variants.get("reverse"):
                mask |= BIT_REVERSE_HOLOFOIL
        if variants.get("firstEdition") or tcgdex_info.get("vd_first_ed"):
            mask |= BIT_FIRST_EDITION

    # Cross-check with same-set verified TCGCSV fallback finishes
    tcgcsv_bits = 0
    for fkey in tcgcsv_finishes:
        tcgcsv_bits |= finish_key_to_bits(fkey)
    if tcgcsv_bits:
        before = mask
        mask |= tcgcsv_bits
        if mask != before:
            tcgcsv_enriched = True

    # Cross-check TCGdex's own embedded tcgplayer pricing keys when present
    if tcgdex_info is not None:
        tp_bits = 0
        for fkey in tcgdex_info.get("tp_keys") or ():
            tp_bits |= finish_key_to_bits(fkey)
        if tp_bits:
            before = mask
            mask |= tp_bits
            if mask != before:
                tcgdex_tp_enriched = True

    # Promo flag (bit 4)
    if is_promo_card(set_id, set_name, variants, rarity):
        mask |= BIT_PROMO

    # Full-art / Ultra flag (bit 5)
    if is_full_art_or_ultra(name, rarity):
        mask |= BIT_FULL_ART_OR_ULTRA

    # Sensible fallback if no finish bit (normal/holofoil/reverseHolofoil) was set
    # (either TCGdex failed or TCGdex only had a synthetic "generated" placeholder
    # and neither TCGCSV nor TCGplayer pricing had entries for this card).
    if (mask & BIT_FINISH_ANY) == 0:
        used_fallback = True
        r_low = (rarity or "").strip().lower()
        if (
            (mask & BIT_FULL_ART_OR_ULTRA)
            or ("◇" in name)
            or ("holo" in r_low)
            or ("star" in r_low)
            or ("crown" in r_low)
            or ("four diamond" in r_low)
        ):
            mask |= BIT_HOLOFOIL
        else:
            mask |= BIT_NORMAL

    flags = {
        "tcgdex": used_tcgdex,
        "tcgdex_curated": tcgdex_curated,
        "tcgdex_generated": tcgdex_generated,
        "tcgcsv_enriched": tcgcsv_enriched,
        "tcgdex_tp_enriched": tcgdex_tp_enriched,
        "fallback": used_fallback,
    }
    return mask, flags


def update_manifest(manifest_path: Path, finishes_gz_size: int) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["cardFinishes"] = "data/card-finishes.bin.gz"
    manifest["sizesBytes"]["cardFinishes"] = int(finishes_gz_size)
    raw = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(raw, encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build docs/data/card-finishes.bin.gz bitmask")
    parser.add_argument(
        "--meta",
        default=str(repo_root / "docs" / "data" / "cards-meta.json.gz"),
        help="Path to cards-meta.json.gz",
    )
    parser.add_argument(
        "--tcgcsv",
        default=str(repo_root / "docs" / "data" / "tcgcsv-fallback.json.gz"),
        help="Path to tcgcsv-fallback.json.gz",
    )
    parser.add_argument(
        "--output",
        default=str(repo_root / "docs" / "data" / "card-finishes.bin.gz"),
        help="Output path for card-finishes.bin.gz",
    )
    parser.add_argument(
        "--manifest",
        default=str(repo_root / "docs" / "data" / "index-manifest.json"),
        help="Path to index-manifest.json",
    )
    parser.add_argument(
        "--no-manifest-update",
        action="store_true",
        help="Skip updating index-manifest.json",
    )
    parser.add_argument("--workers", type=int, default=24, help="Concurrent TCGdex workers (default: 24)")
    parser.add_argument(
        "--cache",
        default=None,
        help="Optional path to read/write fetched TCGdex metadata cache (.json.gz) outside repo",
    )
    args = parser.parse_args()

    meta_path = Path(args.meta)
    tcgcsv_path = Path(args.tcgcsv)
    out_path = Path(args.output)
    manifest_path = Path(args.manifest)

    print(f"[load] Reading {meta_path} ...")
    with gzip.open(meta_path, "rt", encoding="utf-8") as f:
        meta: list[list[Any]] = json.load(f)
    n_cards = len(meta)
    print(f"[load] Loaded {n_cards} catalog cards.")

    print(f"[load] Reading {tcgcsv_path} ...")
    with gzip.open(tcgcsv_path, "rt", encoding="utf-8") as f:
        tcgcsv_raw: dict[str, Any] = json.load(f)
    tcgcsv_index = build_tcgcsv_lookup(tcgcsv_raw)
    print(f"[load] Indexed {len(tcgcsv_index)} (set, name, number) keys from {len(tcgcsv_raw)} TCGCSV entries.")

    card_ids = [str(row[0]) for row in meta]
    tcgdex_map: dict[str, dict[str, Any]]
    status_counts: dict[str, int] = {}

    cache_path = Path(args.cache) if args.cache else None
    if cache_path and cache_path.exists():
        print(f"[cache] Loading cached TCGdex metadata from {cache_path} ...")
        with gzip.open(cache_path, "rt", encoding="utf-8") as f:
            tcgdex_map = json.load(f)
        status_counts = {"cached": len(tcgdex_map)}
    else:
        print(f"[tcgdex] Fetching {n_cards} cards from https://api.tcgdex.net/v2/en/cards/{{id}} ({args.workers} workers) ...")
        fetcher = TCGdexFetcher(workers=max(1, min(args.workers, 32)))
        tcgdex_map, status_counts = fetcher.fetch_all(card_ids, progress_every=2000)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_bytes = gzip.compress(
                json.dumps(tcgdex_map, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
                compresslevel=6,
            )
            cache_path.write_bytes(cache_bytes)
            print(f"[cache] Saved {len(tcgdex_map)} records to {cache_path} ({len(cache_bytes):,} bytes)")

    masks = bytearray(n_cards)
    stats = {
        "totalCards": n_cards,
        "tcgdexFetched": 0,
        "tcgdexMissing": 0,
        "tcgdexCuratedVariants": 0,
        "tcgdexGeneratedPlaceholder": 0,
        "tcgcsvMatchedAny": 0,
        "tcgcsvEnriched": 0,
        "tcgdexTpEnriched": 0,
        "fallbackUsedTotal": 0,
        "fallbackUsedPhysical": 0,
        "fallbackUsedPocket": 0,
        "bitCounts": {name: 0 for _, name in BIT_NAMES},
    }
    by_id_idx: dict[str, int] = {}

    for idx, row in enumerate(meta):
        card_id = str(row[0])
        name = str(row[1])
        local_id = str(row[2])
        set_id = str(row[3])
        set_name = str(row[4])
        by_id_idx[card_id] = idx

        tcgdex_info = tcgdex_map.get(card_id)
        tcgcsv_finishes = lookup_tcgcsv_finishes(tcgcsv_index, name, local_id, set_id, set_name)
        if tcgcsv_finishes:
            stats["tcgcsvMatchedAny"] += 1

        mask, flags = compute_card_mask(
            card_id=card_id,
            name=name,
            local_id=local_id,
            set_id=set_id,
            set_name=set_name,
            tcgdex_info=tcgdex_info,
            tcgcsv_finishes=tcgcsv_finishes,
        )
        masks[idx] = mask

        if flags["tcgdex"]:
            stats["tcgdexFetched"] += 1
        else:
            stats["tcgdexMissing"] += 1
        if flags["tcgdex_curated"]:
            stats["tcgdexCuratedVariants"] += 1
        if flags["tcgdex_generated"]:
            stats["tcgdexGeneratedPlaceholder"] += 1
        if flags["tcgcsv_enriched"]:
            stats["tcgcsvEnriched"] += 1
        if flags["tcgdex_tp_enriched"]:
            stats["tcgdexTpEnriched"] += 1
        if flags["fallback"]:
            stats["fallbackUsedTotal"] += 1
            if POCKET_SET_RE.match(set_id):
                stats["fallbackUsedPocket"] += 1
            else:
                stats["fallbackUsedPhysical"] += 1
        for bit, bname in BIT_NAMES:
            if mask & bit:
                stats["bitCounts"][bname] += 1

    # Integrity checks
    assert len(masks) == n_cards, f"Length mismatch: {len(masks)} != {n_cards}"
    zero_count = sum(1 for m in masks if m == 0 or (m & BIT_FINISH_ANY) == 0)
    assert zero_count == 0, f"Found {zero_count} cards with missing finish bits!"

    # Write deterministic gzipped binary
    gz_bytes = gzip.compress(bytes(masks), compresslevel=9, mtime=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".gz.tmp")
    tmp_out.write_bytes(gz_bytes)
    os.replace(tmp_out, out_path)

    print(f"\n[write] Wrote {out_path}: raw={len(masks):,} B, gzip={len(gz_bytes):,} B ({len(gz_bytes)/1024:.2f} KiB)")

    if not args.no_manifest_update:
        update_manifest(manifest_path, len(gz_bytes))
        print(f"[manifest] Updated {manifest_path} with cardFinishes ({len(gz_bytes):,} bytes)")

    print(f"\n[stats] TCGdex HTTP status counts: {json.dumps(status_counts)}")
    print(f"[stats] Coverage summary: {json.dumps(stats, indent=2)}")

    # Verify iconic cards
    print("\n[verify] Iconic verification cards:")
    for cid in ICONIC_VERIFY_IDS:
        idx = by_id_idx.get(cid)
        if idx is None:
            print(f"  {cid:12s} | NOT FOUND in cards-meta.json.gz!")
            continue
        row = meta[idx]
        m = masks[idx]
        info = tcgdex_map.get(cid) or {}
        rarity = info.get("rarity")
        flags_str = ", ".join(decode_mask(m)) or "(none)"
        print(
            f"  {cid:10s} | idx={idx:5d} | {row[1]:18s} | set={row[3]:7s} | "
            f"mask={m:2d} (0b{m:06b}) | [{flags_str}] | rarity={rarity}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
