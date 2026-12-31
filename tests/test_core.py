"""
Core unit & data integrity tests for the Pokemon Card Scanner & Portfolio PWA.
Runs via: python -m pytest tests/test_core.py

Tests skip gracefully when another lane's file has not yet been generated.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DATA = DOCS / "data"
JS = DOCS / "js"
CSS = DOCS / "css"


# ---------------------------------------------------------------------------
# Helpers: OCR serial normalization reference mirror + JS module bridge
# ---------------------------------------------------------------------------

_OCR_CHAR_MAP = str.maketrans({
    "O": "0",
    "o": "0",
    "Q": "0",
    "l": "1",
    "I": "1",
    "|": "1",
    "S": "5",
    "s": "5",
    "B": "8",
    "Z": "2",
})

_SERIAL_PATTERNS = [
    # Trainer Gallery / Galarian Gallery / Radiant Collection: TG05/TG30, GG45/GG70, RC21/RC25
    re.compile(r"\b((?:TG|GG|RC|SV|SH)\s*\d{1,3})\s*/\s*((?:TG|GG|RC|SV|SH)\s*\d{1,3})\b", re.I),
    # Promo codes: BW38, SWSH123, XY76, SVP 044, SM123, DP45, HGSS12
    re.compile(r"\b(SWSH|HGSS|SVP|BW|XY|SM|DP|MEP)\s*([0-9OoQlI]{1,4})\b", re.I),
    # Fraction serials: 51/99, 025/193, 102/102, 5l/99, O25/193
    re.compile(r"\b([0-9OoQlI|]{1,4})\s*/\s*([0-9OoQlI|]{1,4})\b"),
]


def _fix_digits(token: str) -> str:
    return token.translate(_OCR_CHAR_MAP)


def normalize_serial_ref(raw: str) -> str:
    """Reference OCR serial normalizer matching CONTRACTS.md test vectors."""
    if not raw:
        return ""
    text = raw.strip()

    # 1. Gallery subsets (TG/GG/RC/SV/SH)
    m = _SERIAL_PATTERNS[0].search(text)
    if m:
        left = re.sub(r"\s+", "", m.group(1)).upper()
        right = re.sub(r"\s+", "", m.group(2)).upper()
        return f"{left}/{right}"

    # 2. Promos
    m = _SERIAL_PATTERNS[1].search(text)
    if m:
        prefix = m.group(1).upper()
        digits = _fix_digits(m.group(2))
        if digits.isdigit():
            return f"{prefix}{digits}"

    # 3. Standard fraction
    m = _SERIAL_PATTERNS[2].search(text)
    if m:
        left = _fix_digits(m.group(1))
        right = _fix_digits(m.group(2))
        if left.isdigit() and right.isdigit():
            return f"{left}/{right}"

    return ""


def _run_node_eval(js_code: str) -> str | None:
    node = shutil.which("node")
    if not node:
        return None
    proc = subprocess.run(
        [node, "--input-type=module", "-e", js_code],
        capture_output=True,
        text=True,
        timeout=15,
        cwd=str(ROOT),
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node eval failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    return proc.stdout.strip()


# ---------------------------------------------------------------------------
# 1. Condition Guide static & behavioral contract tests
# ---------------------------------------------------------------------------

def test_condition_guide_files_exist():
    assert (JS / "condition-guide.js").is_file(), "Missing docs/js/condition-guide.js"
    assert (CSS / "condition-lab.css").is_file(), "Missing docs/css/condition-lab.css"


def test_condition_guide_static_exports_and_tiers():
    src = (JS / "condition-guide.js").read_text(encoding="utf-8")
    for symbol in [
        "export const CONDITIONS",
        "export function getConditionByCode",
        "export function renderConditionLab",
        "export function openConditionComparator",
    ]:
        assert symbol in src, f"Missing required export: {symbol}"

    expected = [
        ("NM", "Near Mint", 1.00, "#10b981"),
        ("LP", "Lightly Played", 0.85, "#84cc16"),
        ("MP", "Moderately Played", 0.68, "#f59e0b"),
        ("HP", "Heavily Played", 0.48, "#f97316"),
        ("DMG", "Damaged", 0.28, "#ef4444"),
    ]
    positions = []
    for code, label, mult, color in expected:
        pattern = re.compile(
            rf"code:\s*'{code}'.*?label:\s*'{re.escape(label)}'.*?defaultMultiplier:\s*{mult:.2f}.*?color:\s*'{color}'",
            re.S,
        )
        match = pattern.search(src)
        assert match, f"Condition {code} missing or mismatched contract fields"
        positions.append(match.start())

    assert positions == sorted(positions), "CONDITIONS must be ordered NM -> LP -> MP -> HP -> DMG"


def test_condition_guide_css_reuses_root_tokens():
    css = (CSS / "condition-lab.css").read_text(encoding="utf-8")
    for token in [
        "--bg-base",
        "--bg-surface",
        "--bg-elevated",
        "--border-subtle",
        "--text-primary",
        "--text-secondary",
        "--accent",
        "--amber",
        "--danger",
        "--radius",
    ]:
        assert f"var({token}" in css, f"CSS must reuse theme token {token}"


def test_condition_guide_runtime_via_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for direct ES module import test")

    out = _run_node_eval(
        """
        import { CONDITIONS, getConditionByCode } from './docs/js/condition-guide.js';
        const codes = CONDITIONS.map(c => c.code);
        const mults = CONDITIONS.map(c => c.defaultMultiplier);
        const bothSides = CONDITIONS.every(c =>
          c.hotspots.some(h => h.side === 'front') && c.hotspots.some(h => h.side === 'back')
        );
        const lookup = {
          lpLower: getConditionByCode('lp')?.code ?? null,
          dmgPad: getConditionByCode('  dmg ')?.code ?? null,
          unknown: getConditionByCode('MINT99')
        };
        console.log(JSON.stringify({ codes, mults, bothSides, lookup }));
        """
    )
    data = json.loads(out)
    assert data["codes"] == ["NM", "LP", "MP", "HP", "DMG"]
    assert data["mults"] == [1.0, 0.85, 0.68, 0.48, 0.28]
    assert data["mults"] == sorted(data["mults"], reverse=True)
    assert data["bothSides"] is True, "Every tier must have both front and back hotspot pins"
    assert data["lookup"] == {"lpLower": "LP", "dmgPad": "DMG", "unknown": None}


# ---------------------------------------------------------------------------
# 2. OCR Serial Regex & Typo Normalization
# ---------------------------------------------------------------------------

OCR_CASES = [
    ("BW38", "BW38"),
    ("SWSH123", "SWSH123"),
    ("XY76", "XY76"),
    ("SVP 044", "SVP044"),
    ("51/99", "51/99"),
    ("025/193", "025/193"),
    ("TG05/TG30", "TG05/TG30"),
    ("GG45/GG70", "GG45/GG70"),
    ("RC21/RC25", "RC21/RC25"),
    ("102/102", "102/102"),
    ("5l/99", "51/99"),
    ("O25/193", "025/193"),
]


@pytest.mark.parametrize("raw,expected", OCR_CASES)
def test_ocr_serial_reference_cases(raw, expected):
    assert normalize_serial_ref(raw) == expected


def test_ocr_parser_js_module_when_present():
    ocr_path = JS / "ocr-parser.js"
    if not ocr_path.is_file():
        pytest.skip("docs/js/ocr-parser.js not created yet")
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available to import docs/js/ocr-parser.js")

    src = ocr_path.read_text(encoding="utf-8")
    # Find exported serial parser function name flexibly
    fn_names = re.findall(r"export\s+(?:async\s+)?function\s+([A-Za-z0-9_]+)", src)
    parser_fn = next(
        (n for n in fn_names if "serial" in n.lower() or "parse" in n.lower()),
        None,
    )
    if not parser_fn:
        pytest.skip(f"No serial parser function export found in ocr-parser.js (found: {fn_names})")

    cases_json = json.dumps([raw for raw, _ in OCR_CASES])
    out = _run_node_eval(
        f"""
        import * as mod from './docs/js/ocr-parser.js';
        const inputs = {cases_json};
        const results = inputs.map(x => {{
          const r = mod.{parser_fn}(x);
          if (typeof r === 'string') return r;
          return r?.normalizedSerial ?? r?.serial ?? r?.normalized ?? '';
        }});
        console.log(JSON.stringify(results));
        """
    )
    results = json.loads(out)
    for (raw, expected), actual in zip(OCR_CASES, results):
        norm_actual = re.sub(r"\s+", "", str(actual)).upper()
        norm_expected = re.sub(r"\s+", "", expected).upper()
        assert norm_actual == norm_expected or norm_actual.lstrip("0") == norm_expected.lstrip("0"), (
            f"ocr-parser.{parser_fn}({raw!r}) -> {actual!r}, expected {expected!r}"
        )


# ---------------------------------------------------------------------------
# 3. Binary Index Decode Parity & V2 Manifest Sanity
# ---------------------------------------------------------------------------

def _assert_unit_norm_i8_bin(path: Path, count: int, dim: int, qscale: float, label: str):
    assert path.is_file(), f"Missing binary index file: {path}"
    raw = gzip.decompress(path.read_bytes())
    assert len(raw) == count * dim, f"{label} bytes {len(raw)} != {count * dim}"
    arr_i8 = np.frombuffer(raw, dtype=np.int8).reshape(count, dim)
    sample_idx = np.linspace(0, count - 1, num=min(500, count), dtype=int)
    arr_f32 = arr_i8[sample_idx].astype(np.float32) / qscale
    assert np.isfinite(arr_f32).all(), f"Non-finite values in decoded {label}"
    norms = np.linalg.norm(arr_f32, axis=1)
    assert float(np.median(norms)) == pytest.approx(1.0, abs=0.08), f"{label} unexpected median L2 norm: {np.median(norms)}"
    assert float(norms.min()) > 0.75 and float(norms.max()) < 1.25, (
        f"{label} L2 norm out of range: min={norms.min():.3f}, max={norms.max():.3f}"
    )


def test_binary_index_manifest_and_decode_parity():
    manifest_path = DATA / "index-manifest.json"
    if not manifest_path.is_file():
        pytest.skip("docs/data/index-manifest.json not generated yet")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ["version", "modelId", "dim", "count", "quantScale", "phashBytesPerCard", "files", "spatialConfig"]:
        assert key in manifest, f"Manifest missing key: {key}"

    assert manifest["version"] == "2.0.0", f"Expected V2 manifest version 2.0.0, got {manifest['version']}"
    count = int(manifest["count"])
    dim = int(manifest["dim"])
    spatial_dim = int(manifest["spatialConfig"]["dim"])
    qscale = float(manifest["quantScale"])
    phash_bytes = int(manifest["phashBytesPerCard"])

    assert count == 22127, f"Expected 22127 indexed cards, got {count}"
    assert dim == 384, f"Expected DINOv2-small dim=384, got {dim}"
    assert spatial_dim == 366, f"Expected spatial layout dim=366, got {spatial_dim}"
    assert phash_bytes == 28, f"Expected phashBytesPerCard=28, got {phash_bytes}"

    meta_path = DATA / "cards-meta.json.gz"
    emb_path = DATA / "embeddings-int8.bin.gz"
    blur_path = DATA / "embeddings-blur-int8.bin.gz"
    spatial_path = DATA / "spatial-layout-int8.bin.gz"
    phash_path = DATA / "phash-index.bin.gz"
    assert all(p.is_file() for p in (meta_path, emb_path, blur_path, spatial_path, phash_path))

    # V3 lean disk guardrail: docs/data/ <= 19.5 MB (actual ~17.98 MiB / 18.85 MB)
    total_data_bytes = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    assert total_data_bytes <= int(19.5 * 1024 * 1024), (
        f"docs/data/ exceeds V3 19.5 MiB guardrail: {total_data_bytes / (1024 * 1024):.2f} MiB"
    )

    # Meta tuple contract
    meta = json.loads(gzip.decompress(meta_path.read_bytes()).decode("utf-8"))
    assert isinstance(meta, list) and len(meta) == count, f"Meta length {len(meta)} != manifest count {count}"
    sample_row = meta[0]
    assert isinstance(sample_row, list) and len(sample_row) == 7, f"Expected 7-element tuple, got {sample_row}"
    assert all(isinstance(meta[i][0], str) and meta[i][0] for i in range(0, count, max(1, count // 50)))

    # Sharp & Blur DINOv2 embeddings decode & L2 norm sanity
    _assert_unit_norm_i8_bin(emb_path, count, dim, qscale, "embeddings-int8")
    _assert_unit_norm_i8_bin(blur_path, count, dim, qscale, "embeddings-blur-int8")

    # Spatial layout descriptor decode & non-degenerate variance
    sp_raw = gzip.decompress(spatial_path.read_bytes())
    assert len(sp_raw) == count * spatial_dim, f"spatial-layout bytes {len(sp_raw)} != {count * spatial_dim}"
    sp_arr = np.frombuffer(sp_raw, dtype=np.int8).reshape(count, spatial_dim)
    sp_sample = sp_arr[::max(1, count // 500)].astype(np.float32) / float(manifest["spatialConfig"]["quantScale"])
    assert np.isfinite(sp_sample).all(), "Non-finite values in spatial-layout-int8"
    assert float(sp_sample.std()) > 0.01, f"spatial-layout appears degenerate: std={sp_sample.std()}"

    # pHash binary size & non-degenerate byte distribution
    phash_raw = gzip.decompress(phash_path.read_bytes())
    assert len(phash_raw) == count * phash_bytes, f"pHash bytes {len(phash_raw)} != {count * phash_bytes}"
    phash_arr = np.frombuffer(phash_raw, dtype=np.uint8).reshape(count, phash_bytes)
    assert float(phash_arr[:, :16].std()) > 20.0, "dHash bytes appear degenerate/constant"
    assert float(phash_arr[:, 16:].std()) > 15.0, "2x2 RGB color bytes appear degenerate/constant"


def test_v2_adapter_weights_binary_integrity():
    import struct

    adapter_path = DATA / "adapter-weights.bin.gz"
    assert adapter_path.is_file(), "Missing docs/data/adapter-weights.bin.gz"
    comp_size = adapter_path.stat().st_size
    assert comp_size <= 500 * 1024, f"Adapter exceeds 500 KB cap: {comp_size} bytes"

    raw = gzip.decompress(adapter_path.read_bytes())
    assert len(raw) >= 32
    magic, ver, in_dim, rank, out_dim, flags, alpha_s, alpha_b = struct.unpack_from("<IIIIIIff", raw, 0)
    assert magic == 0x41445032, f"Bad adapter magic: {hex(magic)}"
    assert ver == 1, f"Unexpected adapter version: {ver}"
    assert (in_dim, out_dim) == (768, 384), f"Unexpected input/output dims: {(in_dim, out_dim)}"
    assert rank == 256, f"Expected promoted V3 rank-256 ADP2 adapter, got rank={rank}"
    assert math.isfinite(alpha_s) and math.isfinite(alpha_b) and alpha_s > 0 and alpha_b > 0

    off = 32
    def read_mat(rows, cols, name):
        nonlocal off
        q = np.frombuffer(raw, dtype=np.int8, count=rows * cols, offset=off).reshape(rows, cols)
        off += rows * cols
        sc = np.frombuffer(raw, dtype=np.float32, count=rows, offset=off)
        off += rows * 4
        assert np.isfinite(sc).all(), f"Non-finite scales in {name}"
        w = q.astype(np.float32) * sc[:, None]
        assert np.isfinite(w).all() and float(np.abs(w).max()) > 0.0, f"Invalid weights in {name}"

    def read_vec(n, name):
        nonlocal off
        v = np.frombuffer(raw, dtype=np.float32, count=n, offset=off)
        off += n * 4
        assert np.isfinite(v).all(), f"Non-finite bias in {name}"

    read_mat(in_dim, rank, "W1")
    read_vec(rank, "b1")
    read_mat(rank, out_dim, "W2s")
    read_vec(out_dim, "b2s")
    read_mat(rank, out_dim, "W2b")
    read_vec(out_dim, "b2b")
    assert off == len(raw), f"Trailing/missing adapter bytes: parsed {off} vs actual {len(raw)}"


def test_v2_currency_defaults_and_blurry_ocr_skip():
    from PIL import Image
    from ml.ocr import run_card_ocr

    portfolio_src = (JS / "portfolio.js").read_text(encoding="utf-8")
    assert "tcgplayerMarket: true" in portfolio_src
    assert "cardmarketTrendUsd: false" in portfolio_src
    assert "cardmarketAvg30Usd: false" in portfolio_src
    assert "tcgplayerLow: false" in portfolio_src
    assert "tcgplayerMid: false" in portfolio_src
    assert "${formatted} USD" in portfolio_src

    dummy = Image.new("RGB", (245, 342), (120, 120, 120))
    ocr_res = run_card_ocr(dummy, is_blurry=True)
    assert ocr_res.get("skippedLowSharpness") is True
    assert ocr_res.get("normalizedSerial") == ""
    assert ocr_res.get("rawName") == ""


def test_v2_zero_leakage_and_git_size_cap():
    held_out = set(json.loads((ROOT / "benchmarks" / "held_out_ids.json").read_text(encoding="utf-8")))
    assert len(held_out) == 394, f"Expected 394 held-out IDs, got {len(held_out)}"
    for fname in ("ground_truth.json", "ground_truth_v2.json", "gauntlet_manifest.json"):
        entries = json.loads((ROOT / "benchmarks" / fname).read_text(encoding="utf-8"))
        for row in entries:
            for cid in row.get("card_ids") or []:
                assert cid not in set() and cid in held_out, f"Test ID {cid} from {fname} missing from held_out_ids.json!"

    trainer_src = (ROOT / "ml" / "train_adapter.py").read_text(encoding="utf-8")
    assert "all_excluded_ids" in trainer_src and "held_out_ids" in trainer_src
    assert "is_held_out_test_card" in trainer_src

    # Working-tree tracked estimate < 25 MB (decimal)
    ignored = (".git", "ml/.cache", "benchmarks/raw_photos", "benchmarks/stress_images", "tmp", "tests/screenshots", ".pytest_cache")
    wt_bytes = 0
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if any(rel == ip or rel.startswith(ip + "/") for ip in ignored):
            continue
        if p.suffix in {".onnx", ".pyc", ".pyo", ".tmp", ".log"} or "__pycache__" in p.parts:
            continue
        wt_bytes += p.stat().st_size
    assert wt_bytes < 25 * 1024 * 1024, f"Estimated git-tracked repo exceeds 25 MB: {wt_bytes / (1024 * 1024):.2f} MiB"


def test_v3_fusion_config_modules_and_zero_leakage():
    fusion_cfg = json.loads((ROOT / "ml" / "fusion_config.json").read_text(encoding="utf-8"))
    assert fusion_cfg.get("version") == "5.0.0", f"Expected fusion_config v5.0.0, got {fusion_cfg.get('version')}"
    assert fusion_cfg.get("v2", {}).get("adapterEnabled") is True
    assert fusion_cfg.get("verifier", {}).get("enabled") is True

    # Required V3 Python & JS verifier exports
    py_ver = (ROOT / "ml" / "verifier.py").read_text(encoding="utf-8")
    for sym in ("VERIFIER_CONFIG", "def verify_candidates(", "def clear_verifier_cache("):
        assert sym in py_ver, f"Missing {sym!r} in ml/verifier.py"

    js_ver = (JS / "card-verifier.js").read_text(encoding="utf-8")
    for sym in (
        "export const VERIFIER_CONFIG",
        "export async function verifyCandidates(",
        "export function clearVerifierCache(",
    ):
        assert sym in js_ver, f"Missing {sym!r} in docs/js/card-verifier.js"

    # Required burst fusion exports
    py_enh = (ROOT / "ml" / "enhance.py").read_text(encoding="utf-8")
    assert "def fuse_burst_frames(" in py_enh, "Missing fuse_burst_frames in ml/enhance.py"
    js_enh = (JS / "image-enhance.js").read_text(encoding="utf-8")
    assert "export function fuseBurstFrames(" in js_enh, "Missing fuseBurstFrames in docs/js/image-enhance.js"

    # Service worker caches card-verifier.js
    sw_src = (DOCS / "sw.js").read_text(encoding="utf-8")
    assert "./js/card-verifier.js" in sw_src, "docs/sw.js must precache ./js/card-verifier.js"

    # V3 adapter training zero-leakage verification vs benchmarks/held_out_ids.json (394 IDs)
    held_out = set(json.loads((ROOT / "benchmarks" / "held_out_ids.json").read_text(encoding="utf-8")))
    assert len(held_out) == 394, f"Expected 394 held-out IDs, got {len(held_out)}"

    rep_text = (ROOT / "ml" / "adapter_v3_report.json").read_text(encoding="utf-8")
    rep = json.loads(rep_text)
    zl = rep.get("zeroLeakage", {})
    assert zl.get("heldOutIdsCount") == 394
    assert zl.get("allBenchmarkIdsExcluded") == 394
    assert zl.get("trainValOverlap") == 0
    assert zl.get("trainHeldOutOverlap") == 0
    assert zl.get("valHeldOutOverlap") == 0
    assert zl.get("hashMod5Excluded") is True
    assert zl.get("pocketCardsExcluded") is True
    assert rep.get("binaryFormat", {}).get("hidden") == 256
    assert rep.get("binaryFormat", {}).get("magic") == "ADP2"
    assert int(rep.get("candidateSizeBytes", 9999999)) <= 500 * 1024

    # Ensure no held-out card IDs appear anywhere in adapter_v3_report.json
    rep_ids = set(re.findall(r"\b[a-z]{1,6}[0-9.]*-[A-Za-z0-9]+\b", rep_text))
    assert not (rep_ids & held_out), f"Held-out IDs leaked into adapter_v3_report.json: {sorted(rep_ids & held_out)}"

    # Confirm V3 trainer explicitly enforces held-out exclusions
    tv3_src = (ROOT / "ml" / "train_adapter_v3.py").read_text(encoding="utf-8")
    assert "held_out_ids" in tv3_src and "is_held_out_test_card" in tv3_src


# ---------------------------------------------------------------------------
# 4. TCGCSV Fallback Lookup Verification
# ---------------------------------------------------------------------------

def test_tcgcsv_fallback_structure_and_zekrom_promo():
    fb_path = DATA / "tcgcsv-fallback.json.gz"
    if not fb_path.is_file():
        pytest.skip("docs/data/tcgcsv-fallback.json.gz not generated yet")

    data = json.loads(gzip.decompress(fb_path.read_bytes()).decode("utf-8"))
    assert isinstance(data, dict) and len(data) > 50, "tcgcsv-fallback appears empty or malformed"

    # Verify schema on a few entries
    for k, entry in list(data.items())[:10]:
        assert "|" in k, f"Expected normalized 'name|localId' key, got {k!r}"
        assert isinstance(entry, dict)
        assert "name" in entry and "prices" in entry and isinstance(entry["prices"], dict)

    # Verify Zekrom BW38 promo lookup
    zekrom_hits = [
        (k, v)
        for k, v in data.items()
        if "zekrom" in k.lower() and "bw38" in k.lower()
    ]
    assert zekrom_hits, "Expected Zekrom BW38 promo entry in tcgcsv-fallback.json.gz"
    _, z_entry = zekrom_hits[0]
    assert z_entry["prices"], "Zekrom BW38 entry has empty prices map"
    for finish, p in z_entry["prices"].items():
        if p.get("marketPrice") is not None:
            assert p["marketPrice"] > 0, f"Invalid marketPrice for {finish}: {p}"


# ---------------------------------------------------------------------------
# 5. Valuation & Haircut Math Parity
# ---------------------------------------------------------------------------

def blend_prices(values: list[float]) -> dict:
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(v) and v > 0)
    if not clean:
        return {"avg": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "divergenceFlag": False}
    n = len(clean)
    avg = sum(clean) / n
    med = clean[n // 2] if n % 2 == 1 else (clean[n // 2 - 1] + clean[n // 2]) / 2.0
    div_ratio = (clean[-1] - clean[0]) / med if med > 0 else 0.0
    return {
        "avg": round(avg, 2),
        "median": round(med, 2),
        "min": round(clean[0], 2),
        "max": round(clean[-1], 2),
        "divergenceFlag": div_ratio >= 0.60 or (n >= 2 and clean[-1] / clean[0] >= 2.0),
    }


def apply_condition(base_price: float, tier_code: str) -> float:
    mults = {"NM": 1.00, "LP": 0.85, "MP": 0.68, "HP": 0.48, "DMG": 0.28}
    return round(base_price * mults[tier_code], 2)


def online_net_payout(gross: float, fee_rate: float = 0.1325, fixed_fee: float = 0.30, shipping: float = 1.25) -> float:
    return round(max(0.0, gross * (1.0 - fee_rate) - fixed_fee - shipping), 2)


def tiered_wholesaler_payout(card_values: list[float]) -> float:
    """Standard tiered payout: <$5 -> 50%, $5-$20 -> 60%, $20-$100 -> 70%, >$100 -> 78%."""
    total = 0.0
    for v in card_values:
        if v < 5.0:
            rate = 0.50
        elif v < 20.0:
            rate = 0.60
        elif v < 100.0:
            rate = 0.70
        else:
            rate = 0.78
        total += v * rate
    return round(total, 2)


def test_valuation_blending_and_buyout_divergence():
    normal = blend_prices([18.0, 20.0, 21.0])
    assert normal["avg"] == pytest.approx(19.67, abs=0.01)
    assert normal["median"] == 20.0
    assert normal["divergenceFlag"] is False

    buyout = blend_prices([15.0, 18.0, 65.0])
    assert buyout["median"] == 18.0
    assert buyout["min"] == 15.0
    assert buyout["max"] == 65.0
    assert buyout["divergenceFlag"] is True


def test_condition_multiplier_and_haircut_math():
    base = 100.00
    assert apply_condition(base, "NM") == 100.00
    assert apply_condition(base, "LP") == 85.00
    assert apply_condition(base, "MP") == 68.00
    assert apply_condition(base, "HP") == 48.00
    assert apply_condition(base, "DMG") == 28.00

    # LGS Cash (60%) & Store Credit (75%)
    assert round(base * 0.60, 2) == 60.00
    assert round(base * 0.75, 2) == 75.00

    # Online Net
    assert online_net_payout(100.00, 0.1325, 0.30, 1.25) == 85.20
    assert online_net_payout(1.00, 0.1325, 0.30, 1.25) == 0.0

    # Tiered Wholesaler
    assert tiered_wholesaler_payout([2.0, 10.0, 50.0, 200.0]) == round(1.0 + 6.0 + 35.0 + 156.0, 2)


def _strip_js_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"(?m)//.*$", "", src)
    return src


def test_pricing_js_module_sanity_when_present():
    pricing_path = JS / "pricing.js"
    if not pricing_path.is_file():
        pytest.skip("docs/js/pricing.js not created yet")
    src = pricing_path.read_text(encoding="utf-8")
    code_only = _strip_js_comments(src)
    assert "pokemontcg.io" not in code_only, "pricing.js must NEVER call sunsetted pokemontcg.io API"
    assert "tcgdex" in code_only.lower(), "pricing.js should integrate TCGdex"


# ---------------------------------------------------------------------------
# 6. Hard Guardrails: No pokemontcg.io, no node_modules, lean repo
# ---------------------------------------------------------------------------

def test_no_forbidden_dependencies_or_endpoints():
    assert not (ROOT / "node_modules").exists(), "Zero-build constraint violated: node_modules found"
    for p in DOCS.rglob("*"):
        if p.is_file() and p.suffix in {".js", ".html", ".css", ".json"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert "api.pokemontcg.io" not in txt, f"Forbidden api.pokemontcg.io reference in {p}"
            if p.suffix == ".js":
                code_only = _strip_js_comments(txt)
                assert "tcgcsv.com" not in code_only, f"Forbidden browser tcgcsv.com fetch in {p}"
                assert "pokemontcg.io" not in code_only, f"Forbidden pokemontcg.io reference in {p}"


def test_intro_animation_wiring_and_size():
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    js = (JS / "intro.js").read_text(encoding="utf-8")
    sw = (DOCS / "sw.js").read_text(encoding="utf-8")
    assert html.index("js/intro.js") < html.index('class="app-shell"') < html.index("js/app.js")
    assert "css/intro.css" in html
    for name in ("intro-wide.mp4", "intro-tall.mp4"):
        clip = DOCS / "assets" / name
        assert f"./assets/{name}" in js
        assert 50_000 < clip.stat().st_size < 900_000, f"{name} is outside its size budget"
    assert "prefers-reduced-motion" in js and "START_LIMIT" in js
    version = re.search(r'src="js/intro\.js\?v=(\d+)"', html).group(1)
    assert f"'./js/intro.js?v={version}'" in sw, "index.html and sw.js must use the same intro version"
    assert "sessionStorage" not in js, "The intro must play on every page load"
    assert ".endsWith('.mp4')" in sw
