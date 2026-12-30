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
# 3. Binary Index Decode Parity & Manifest Sanity
# ---------------------------------------------------------------------------

def test_binary_index_manifest_and_decode_parity():
    manifest_path = DATA / "index-manifest.json"
    if not manifest_path.is_file():
        pytest.skip("docs/data/index-manifest.json not generated yet")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ["version", "modelId", "dim", "count", "quantScale", "phashBytesPerCard", "files"]:
        assert key in manifest, f"Manifest missing key: {key}"

    count = int(manifest["count"])
    dim = int(manifest["dim"])
    qscale = float(manifest["quantScale"])
    phash_bytes = int(manifest["phashBytesPerCard"])

    assert count > 1000, f"Unexpectedly small card index count: {count}"
    assert dim == 384, f"Expected DINOv2-small dim=384, got {dim}"
    assert phash_bytes == 28, f"Expected phashBytesPerCard=28, got {phash_bytes}"

    meta_path = DATA / "cards-meta.json.gz"
    emb_path = DATA / "embeddings-int8.bin.gz"
    phash_path = DATA / "phash-index.bin.gz"
    assert meta_path.is_file() and emb_path.is_file() and phash_path.is_file()

    # Lean disk guardrail: docs/data/ < 15 MB
    total_data_bytes = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    assert total_data_bytes < 15 * 1024 * 1024, (
        f"docs/data/ exceeds 15 MB guardrail: {total_data_bytes / (1024 * 1024):.2f} MB"
    )

    # Meta tuple contract
    meta = json.loads(gzip.decompress(meta_path.read_bytes()).decode("utf-8"))
    assert isinstance(meta, list) and len(meta) == count, f"Meta length {len(meta)} != manifest count {count}"
    sample_row = meta[0]
    assert isinstance(sample_row, list) and len(sample_row) == 7, f"Expected 7-element tuple, got {sample_row}"
    assert all(isinstance(meta[i][0], str) and meta[i][0] for i in range(0, count, max(1, count // 50)))

    # Embeddings decode & L2 norm sanity
    emb_raw = gzip.decompress(emb_path.read_bytes())
    assert len(emb_raw) == count * dim, f"Embeddings bytes {len(emb_raw)} != {count * dim}"
    emb_i8 = np.frombuffer(emb_raw, dtype=np.int8).reshape(count, dim)
    sample_idx = np.linspace(0, count - 1, num=min(500, count), dtype=int)
    emb_f32 = emb_i8[sample_idx].astype(np.float32) / qscale
    assert np.isfinite(emb_f32).all(), "Non-finite values in decoded embeddings"
    norms = np.linalg.norm(emb_f32, axis=1)
    assert float(np.median(norms)) == pytest.approx(1.0, abs=0.08), f"Unexpected median L2 norm: {np.median(norms)}"
    assert float(norms.min()) > 0.75 and float(norms.max()) < 1.25, (
        f"L2 norm out of range: min={norms.min():.3f}, max={norms.max():.3f}"
    )

    # pHash binary size & non-degenerate byte distribution
    phash_raw = gzip.decompress(phash_path.read_bytes())
    assert len(phash_raw) == count * phash_bytes, f"pHash bytes {len(phash_raw)} != {count * phash_bytes}"
    phash_arr = np.frombuffer(phash_raw, dtype=np.uint8).reshape(count, phash_bytes)
    assert float(phash_arr[:, :16].std()) > 20.0, "dHash bytes appear degenerate/constant"
    assert float(phash_arr[:, 16:].std()) > 15.0, "2x2 RGB color bytes appear degenerate/constant"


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
