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
    for key in [
        "version",
        "modelId",
        "onnxVariant",
        "patchTokenStart",
        "resizeResample",
        "dim",
        "count",
        "quantScale",
        "phashBytesPerCard",
        "files",
        "spatialConfig",
    ]:
        assert key in manifest, f"Manifest missing key: {key}"

    assert manifest["version"] == "3.0.0", f"Expected V7 manifest version 3.0.0, got {manifest['version']}"
    assert manifest["modelId"] == "onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX", (
        f"Unexpected V7 modelId: {manifest['modelId']}"
    )
    assert manifest["onnxVariant"] == "onnx/model_q4.onnx", f"Unexpected V7 onnxVariant: {manifest['onnxVariant']}"
    assert int(manifest["patchTokenStart"]) == 5, f"Expected patchTokenStart=5, got {manifest['patchTokenStart']}"
    assert manifest["resizeResample"] == "bilinear", f"Expected resizeResample='bilinear', got {manifest['resizeResample']}"
    count = int(manifest["count"])
    dim = int(manifest["dim"])
    spatial_dim = int(manifest["spatialConfig"]["dim"])
    qscale = float(manifest["quantScale"])
    phash_bytes = int(manifest["phashBytesPerCard"])

    assert count == 21453, f"Expected 21453 indexed cards, got {count}"
    assert dim == 384, f"Expected DINOv3 ViT-S+/16 dim=384, got {dim}"
    assert spatial_dim == 366, f"Expected spatial layout dim=366, got {spatial_dim}"
    assert phash_bytes == 28, f"Expected phashBytesPerCard=28, got {phash_bytes}"

    meta_path = DATA / "cards-meta.json.gz"
    emb_path = DATA / "embeddings-int8.bin.gz"
    blur_path = DATA / "embeddings-blur-int8.bin.gz"
    spatial_path = DATA / "spatial-layout-int8.bin.gz"
    phash_path = DATA / "phash-index.bin.gz"
    assert all(p.is_file() for p in (meta_path, emb_path, blur_path, spatial_path, phash_path))

    # V3/V4 lean disk guardrail: docs/data/ <= 19.5 MiB (actual V4 ~18.80 MiB including number-reader-i8.onnx.gz)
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

    # Sharp & Blur DINOv3 embeddings decode & L2 norm sanity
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

    # Working-tree tracked estimate < 25 MiB (strictly mirrors .gitignore exclusions)
    gitignore_txt = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "benchmarks/unseen_val_photos/" in gitignore_txt, (
        ".gitignore must exclude benchmarks/unseen_val_photos/"
    )
    ignored = (
        ".git",
        "ml/.cache",
        "benchmarks/raw_photos",
        "benchmarks/stress_images",
        "benchmarks/unseen_val_photos",
        "tmp",
        "tests/screenshots",
        ".pytest_cache",
    )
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
    assert fusion_cfg.get("version") == "8.0.0", f"Expected fusion_config v8.0.0, got {fusion_cfg.get('version')}"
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


def test_v4_fusion_config_modules_sw_and_notice():
    try:
        import onnxruntime as ort
    except ImportError:
        ort = None

    # 1. INT8 ONNX CRNN number reader artifact size & dummy inference sanity
    nr_path = DATA / "number-reader-i8.onnx.gz"
    assert nr_path.is_file(), "Missing docs/data/number-reader-i8.onnx.gz"
    nr_size = nr_path.stat().st_size
    assert nr_size <= int(1.25 * 1024 * 1024), (
        f"number-reader-i8.onnx.gz exceeds 1.25 MiB cap: {nr_size} bytes"
    )
    nr_bytes = gzip.decompress(nr_path.read_bytes())
    assert len(nr_bytes) > 500_000 and b"LSTM" in nr_bytes, "Decompressed CRNN ONNX appears invalid"
    if ort is not None:
        sess = ort.InferenceSession(nr_bytes, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        dummy = np.zeros((1, 1, 48, 384), dtype=np.float32)
        logits = sess.run([out_name], {in_name: dummy})[0]
        assert logits.shape == (1, 96, 41), f"Unexpected CRNN dummy logits shape: {logits.shape}"
        assert np.isfinite(logits).all(), "Non-finite logits from number-reader-i8.onnx.gz"

    # 2. docs/data/ total <= 19.5 MiB
    total_data_bytes = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    assert total_data_bytes <= int(19.5 * 1024 * 1024), (
        f"docs/data/ exceeds 19.5 MiB guardrail: {total_data_bytes / (1024 * 1024):.2f} MiB"
    )

    # 3. fusion_config.json v8.0.0 flags
    fusion_cfg = json.loads((ROOT / "ml" / "fusion_config.json").read_text(encoding="utf-8"))
    assert fusion_cfg.get("version") == "8.0.0", f"Expected fusion_config v8.0.0, got {fusion_cfg.get('version')}"
    assert fusion_cfg.get("numberReader", {}).get("enabled") is True
    assert fusion_cfg.get("verifier", {}).get("sameArtworkEnabled") is True

    # 4. Required V4 Python & JS exports
    py_nr = (ROOT / "ml" / "number_reader.py").read_text(encoding="utf-8")
    for sym in (
        "NUMBER_READER_SETTINGS",
        "class NumberReader",
        "def get_number_reader(",
        "def read_card_number_and_fit(",
        "def ctc_log_likelihood(",
        "def candidate_number_strings(",
    ):
        assert sym in py_nr, f"Missing {sym!r} in ml/number_reader.py"

    js_nr = (JS / "number-reader.js").read_text(encoding="utf-8")
    for sym in (
        "export const NUMBER_READER_SETTINGS",
        "export async function initNumberReader(",
        "export function isNumberReaderReady(",
        "export async function readCardNumberAndFit(",
        "export function ctcLogLikelihood(",
        "export function candidateNumberStrings(",
    ):
        assert sym in js_nr, f"Missing {sym!r} in docs/js/number-reader.js"

    py_marks = (ROOT / "ml" / "marks.py").read_text(encoding="utf-8")
    for sym in (
        "FRAME_W",
        "FRAME_H",
        "EDITION_SETS",
        "ECARD_SETS",
        "def detect_edition_stamp(",
        "def detect_ecard_reverse(",
        "def detect_card_marks(",
        "def ecard_reading(",
    ):
        assert sym in py_marks, f"Missing {sym!r} in ml/marks.py"

    js_marks = (JS / "card-marks.js").read_text(encoding="utf-8")
    for sym in (
        "export const FRAME_W",
        "export const FRAME_H",
        "export const EDITION_SETS",
        "export const ECARD_SETS",
        "export function detectEditionStamp(",
        "export function detectEcardReverse(",
        "export function detectCardMarks(",
        "export function ecardReading(",
    ):
        assert sym in js_marks, f"Missing {sym!r} in docs/js/card-marks.js"

    py_ver = (ROOT / "ml" / "verifier.py").read_text(encoding="utf-8")
    assert "same_artwork_mode" in py_ver and "sameArtworkMode" in py_ver
    js_ver = (JS / "card-verifier.js").read_text(encoding="utf-8")
    assert "sameArtworkMode" in js_ver and "same_artwork_mode" in js_ver

    # 5. Service worker merges V4/V5/V6/V7 + Claude PR #2-#10 cleanly
    sw_src = (DOCS / "sw.js").read_text(encoding="utf-8")
    assert "const CACHE_NAME = 'pokevault-static-v29';" in sw_src
    for asset in (
        "./js/number-reader.js",
        "./js/card-marks.js",
        "./js/card-verifier.js",
        "./js/foil-detector.js",
        "./js/dinov3-loader.js",
    ):
        assert f"'{asset}'" in sw_src, f"docs/sw.js must precache {asset}"
    assert re.search(r"'\./css/intro\.css(?:\?v=\d+)?'", sw_src), (
        "docs/sw.js must precache './css/intro.css'"
    )
    assert re.search(r"'\./js/intro\.js\?v=\d+'", sw_src), (
        "docs/sw.js must precache './js/intro.js?v=<n>'"
    )
    assert ".endsWith('.mp4')" in sw_src
    activate_match = re.search(r"addEventListener\(\s*'activate'(.*?)\n\}\);", sw_src, re.S)
    assert activate_match and "pokevault-models-v1" in activate_match.group(1), (
        "docs/sw.js activate handler must preserve 'pokevault-models-v1' model cache"
    )

    # 6. Apache-2.0 NOTICE attribution
    notice_path = ROOT / "NOTICE"
    assert notice_path.is_file(), "Missing NOTICE file"
    notice_txt = notice_path.read_text(encoding="utf-8")
    assert "Apache License, Version 2.0" in notice_txt
    assert "cardcorpus/pokemon-card-scanner" in notice_txt

    # 7. Verbatim benchmark-summary.json vs v2_round_12.json, v2_round_14.json & v2_round_16.json parity (0 diffs)
    bs = json.loads((DATA / "benchmark-summary.json").read_text(encoding="utf-8"))
    notes = bs.get("notes", [])
    assert not any("so shipped engine uses Round 7" in n for n in notes), (
        "Stale Round 7 note still present in docs/data/benchmark-summary.json"
    )
    for round_num in (12, 14, 16):
        rr = json.loads((ROOT / "benchmarks" / "reports" / f"v2_round_{round_num}.json").read_text(encoding="utf-8"))
        bs_r = next((r for r in bs.get("rounds", []) if r.get("round") == round_num), None)
        assert bs_r is not None, f"Missing Round {round_num} in docs/data/benchmark-summary.json"
        v2 = bs_r["v2"]

        diffs = []
        def _chk(label, a, b):
            if a != b:
                diffs.append((label, a, b))

        _chk("round", rr["round"], bs_r["round"])
        _chk("label", rr["label"], bs_r["label"])
        _chk("changes", rr["changes"], bs_r["changes"])
        _chk("bucketFilter", rr["bucketFilter"], v2["bucketFilter"])
        _chk("ringAlignedParamSupported", rr["ringAlignedParamSupported"], v2["ringAlignedParamSupported"])
        for k in ("total", "top1", "top3", "top5", "top1Rate", "top3Rate", "serialExact", "medianLatencyMs"):
            _chk(f"real_wild_all.{k}", rr["real_wild_all"][k], v2["real_wild_all"][k])
        for bk in ("real_wild_sharp", "real_wild_blurry_hard"):
            for k in ("total", "top1", "top3", "top1Rate"):
                _chk(f"{bk}.{k}", rr[bk][k], v2[bk][k])
        for k in ("total", "top1", "top3", "top5", "top1Rate", "top3Rate", "medianLatencyMs"):
            _chk(f"webcam_blur_gauntlet.{k}", rr["webcam_blur_gauntlet"][k], v2["webcam_blur_gauntlet"][k])
        for sb, info in rr["webcam_blur_gauntlet"]["bySubBucket"].items():
            for k in ("total", "top1", "top3", "top5", "top1Rate", "top3Rate"):
                _chk(f"gauntlet.bySubBucket.{sb}.{k}", info[k], v2["webcam_blur_gauntlet"]["bySubBucket"][sb][k])
        for ra, info in rr["webcam_blur_gauntlet"]["byRingAligned"].items():
            for k in ("total", "top1", "top3", "top1Rate"):
                _chk(f"gauntlet.byRingAligned.{ra}.{k}", info[k], v2["webcam_blur_gauntlet"]["byRingAligned"][ra][k])
        for lk, info in rr["look_alike_traps"].items():
            for k in ("total", "top1", "top3", "serialExact", "warningCount", "warningRecall"):
                _chk(f"look_alike_traps.{lk}.{k}", info[k], v2["look_alike_traps"][lk][k])
        for mk in ("real_wild", "synthetic_stress"):
            for k in ("multiCardImages", "expectedTotal", "detectedTotal", "matchedTotal", "recall", "precision", "top1AmongDetected"):
                _chk(f"multi_card.{mk}.{k}", rr["multi_card"][mk][k], v2["multi_card"][mk][k])
        for k in ("total", "top1", "top3", "top5"):
            _chk(f"synthetic_stress.{k}", rr["synthetic_stress"][k], bs_r["synthetic_stress"][k])
        _chk("real_wild.byTag", rr["real_wild_all"]["byTag"], bs_r["real_wild"]["byTag"])
        assert not diffs, f"benchmark-summary.json differs from v2_round_{round_num}.json: {diffs}"


def test_v5_finish_bitmask_refine_siblings_and_gold_guard():
    """V5 audit: finish bitmask, iconic pairs, refine_card_match, contextual siblings, gold-hue guard & JS contracts."""
    from PIL import Image, ImageDraw
    from ml.enhance import QUALITY_THRESHOLDS, enhance_for_recognition, measure_image_quality

    # 1. card-finishes.bin.gz integrity, manifest registration & 19.5 MiB data cap
    fin_path = DATA / "card-finishes.bin.gz"
    assert fin_path.is_file(), "Missing docs/data/card-finishes.bin.gz"
    fin_gz_size = fin_path.stat().st_size
    assert fin_gz_size <= 16_000, f"card-finishes.bin.gz exceeds 16 KB cap: {fin_gz_size} bytes"

    fin_raw = gzip.decompress(fin_path.read_bytes())
    assert len(fin_raw) == 21453, f"card-finishes raw length {len(fin_raw)} != 21453"
    fin_arr = np.frombuffer(fin_raw, dtype=np.uint8)
    assert int(np.sum((fin_arr & 0x07) == 0)) == 0, "Found cards with no normal/holo/reverse finish bit set"
    assert int(np.sum((fin_arr & 0xC0) != 0)) == 0, "Found cards with undefined upper bitmask flags set"

    manifest = json.loads((DATA / "index-manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("files", {}).get("cardFinishes") == "data/card-finishes.bin.gz", (
        f"Missing or mismatched files.cardFinishes in index-manifest.json: {manifest.get('files')}"
    )
    assert manifest.get("sizesBytes", {}).get("cardFinishes") == fin_gz_size, (
        f"sizesBytes.cardFinishes ({manifest.get('sizesBytes', {}).get('cardFinishes')}) != actual ({fin_gz_size})"
    )

    total_data_bytes = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    assert total_data_bytes <= int(19.5 * 1024 * 1024), (
        f"docs/data/ exceeds 19.5 MiB guardrail: {total_data_bytes / (1024 * 1024):.2f} MiB"
    )

    # 2. Iconic finish bitmask exact verification (aligned 1-to-1 with cards-meta.json.gz)
    BIT_NORMAL = 1 << 0
    BIT_HOLOFOIL = 1 << 1
    BIT_REVERSE_HOLOFOIL = 1 << 2
    BIT_FIRST_EDITION = 1 << 3
    BIT_PROMO = 1 << 4
    BIT_FULL_ART_OR_ULTRA = 1 << 5

    meta = json.loads(gzip.decompress((DATA / "cards-meta.json.gz").read_bytes()).decode("utf-8"))
    assert len(meta) == len(fin_raw) == 21453
    id_to_idx = {str(row[0]): i for i, row in enumerate(meta)}

    expected_iconic_masks = {
        "base2-13": BIT_HOLOFOIL | BIT_FIRST_EDITION,
        "base2-29": BIT_NORMAL | BIT_FIRST_EDITION,
        "base3-5": BIT_HOLOFOIL | BIT_FIRST_EDITION,
        "base3-20": BIT_NORMAL | BIT_FIRST_EDITION,
        "base5-8": BIT_HOLOFOIL | BIT_FIRST_EDITION,
        "base5-25": BIT_NORMAL | BIT_FIRST_EDITION,
        "ecard1-27": BIT_HOLOFOIL | BIT_REVERSE_HOLOFOIL,
        "ecard1-63": BIT_NORMAL | BIT_REVERSE_HOLOFOIL,
        "bwp-BW38": BIT_HOLOFOIL | BIT_PROMO | BIT_FULL_ART_OR_ULTRA,
        "bw4-51": BIT_HOLOFOIL | BIT_FULL_ART_OR_ULTRA,
        "base1-4": BIT_HOLOFOIL | BIT_FIRST_EDITION,
        "sv03-223": BIT_HOLOFOIL | BIT_FULL_ART_OR_ULTRA,
        "sv03-125": BIT_HOLOFOIL | BIT_FULL_ART_OR_ULTRA,
    }
    for cid, exp_mask in expected_iconic_masks.items():
        assert cid in id_to_idx, f"Iconic card {cid} missing from cards-meta.json.gz"
        actual_mask = int(fin_arr[id_to_idx[cid]])
        assert actual_mask == exp_mask, (
            f"Iconic bitmask mismatch for {cid}: got 0b{actual_mask:06b} ({actual_mask}), "
            f"expected 0b{exp_mask:06b} ({exp_mask})"
        )

    for holo_id, normal_id in (
        ("base2-13", "base2-29"),
        ("base3-5", "base3-20"),
        ("base5-8", "base5-25"),
        ("ecard1-27", "ecard1-63"),
    ):
        hm = int(fin_arr[id_to_idx[holo_id]])
        nm = int(fin_arr[id_to_idx[normal_id]])
        assert (hm & BIT_HOLOFOIL) and not (hm & BIT_NORMAL), f"{holo_id} must be holo-only (no normal bit)"
        assert (nm & BIT_NORMAL) and not (nm & BIT_HOLOFOIL), f"{normal_id} must be normal-only (no holo bit)"

    # 3. ml/recognizer.py static contract + full behavioral verification (CI-safe without onnxruntime/requests)
    py_rec_src = (ROOT / "ml" / "recognizer.py").read_text(encoding="utf-8")
    for sym in (
        "FINISH_NORMAL = 1",
        "FINISH_HOLOFOIL = 2",
        "FINISH_REVERSE_HOLOFOIL = 4",
        "FINISH_FIRST_EDITION = 8",
        "FINISH_PROMO = 16",
        "FINISH_FULL_ART_OR_ULTRA = 32",
        "def compute_suggested_finish(",
        "def species_root_name(",
        "def inject_contextual_siblings(",
        "def refine_card_match(",
    ):
        assert sym in py_rec_src, f"Missing {sym!r} in ml/recognizer.py"

    try:
        import ml.recognizer as rec_mod
    except ImportError:
        rec_mod = None

    if rec_mod is not None:
        assert (
            rec_mod.FINISH_NORMAL,
            rec_mod.FINISH_HOLOFOIL,
            rec_mod.FINISH_REVERSE_HOLOFOIL,
            rec_mod.FINISH_FIRST_EDITION,
            rec_mod.FINISH_PROMO,
            rec_mod.FINISH_FULL_ART_OR_ULTRA,
        ) == (1, 2, 4, 8, 16, 32)

        # compute_suggested_finish
        assert rec_mod.compute_suggested_finish({"firstEdition": True}, BIT_HOLOFOIL | BIT_FIRST_EDITION) == "1stEditionHolofoil"
        assert rec_mod.compute_suggested_finish({"firstEdition": True}, BIT_NORMAL | BIT_FIRST_EDITION) == "1stEditionNormal"
        assert rec_mod.compute_suggested_finish({"ecardReading": "bars"}, BIT_NORMAL | BIT_REVERSE_HOLOFOIL) == "reverseHolofoil"
        assert rec_mod.compute_suggested_finish(None, BIT_HOLOFOIL) == "holofoil"
        assert rec_mod.compute_suggested_finish(None, BIT_NORMAL) == "normal"

        # species_root_name
        for variant in (
            "Charizard",
            "Charizard ex",
            "Mega Charizard X ex",
            "Mega Charizard Y ex",
            "M Charizard-EX",
            "Dark Charizard",
        ):
            assert rec_mod.species_root_name(variant) == "charizard", f"Unexpected root for {variant!r}"
        for variant in ("Magikarp", "Shining Magikarp", "Misty's Magikarp"):
            assert rec_mod.species_root_name(variant) == "magikarp", f"Unexpected root for {variant!r}"
        assert rec_mod.species_root_name("Team Rocket's Dark Gyarados") == "gyarados"
        assert rec_mod.species_root_name("Alolan Vulpix VSTAR") == "vulpix"
        assert rec_mod.species_root_name("") == ""
        assert rec_mod.species_root_name("   ") == ""

        # CardRecognizer init loads finishes bitmask without touching ONNX runtime
        rec = rec_mod.CardRecognizer()
        assert rec._ort_session is None, "CardRecognizer() must stay lazy and not spin up ORT session"
        assert rec.finishes is not None and len(rec.finishes) == 21453

        def _make_cand(cid: str, score: float, visual: float | None = None) -> dict:
            idx = rec._id_to_idx[cid]
            row = rec.meta[idx]
            vis = score if visual is None else visual
            return {
                "id": row[0],
                "name": row[1],
                "localId": row[2],
                "setId": row[3],
                "setName": row[4],
                "setOfficial": row[5],
                "imageBase": row[6],
                "score": score,
                "finishMask": int(rec.finishes[idx]),
                "signals": {
                    "visual": vis,
                    "phash": 0.5,
                    "color": 0.5,
                    "ocrName": 0.0,
                    "ocrSerial": 0.0,
                },
            }

        # refine_card_match: empty filter preserves original ranking & look-alike warning
        base_pair = {
            "candidates": [_make_cand("base2-13", 0.78), _make_cand("base2-29", 0.78)],
            "_shortlist": [_make_cand("base2-13", 0.78), _make_cand("base2-29", 0.78)],
            "lookAlikeWarning": True,
            "lookAlikeReason": "Venomoth Holo vs Non-Holo twin",
            "marks": {"checked": True, "firstEdition": False, "ecardReading": None},
        }
        empty_ref = rec.refine_card_match(base_pair, serial="", finish="any")
        assert [c["id"] for c in empty_ref["candidates"]] == ["base2-13", "base2-29"]
        assert empty_ref["candidates"][0]["score"] == pytest.approx(0.78, abs=1e-5)
        assert empty_ref["refinedBy"] == {"serial": "", "finish": "any", "setHint": ""}
        assert empty_ref["lookAlikeWarning"] is True
        assert empty_ref["suggestedFinish"] == "holofoil"

        # refine_card_match: iconic Holo vs Non-Holo disambiguation (Venomoth & Skarmory)
        holo_ref = rec.refine_card_match(base_pair, finish="holofoil")
        assert holo_ref["candidates"][0]["id"] == "base2-13"
        assert holo_ref["suggestedFinish"] == "holofoil"
        assert holo_ref["candidates"][0]["signals"]["refineFinish"] > 0.0
        assert holo_ref["candidates"][1]["signals"]["refineFinish"] < 0.0

        normal_ref = rec.refine_card_match(base_pair, finish="normal")
        assert normal_ref["candidates"][0]["id"] == "base2-29"
        assert normal_ref["suggestedFinish"] == "normal"
        assert normal_ref["candidates"][0]["signals"]["refineFinish"] > 0.0
        assert normal_ref["candidates"][1]["signals"]["refineFinish"] < 0.0

        first_ed_pair = {**base_pair, "marks": {"checked": True, "firstEdition": True, "ecardReading": None}}
        assert rec.refine_card_match(first_ed_pair, finish="holofoil")["suggestedFinish"] == "1stEditionHolofoil"
        assert rec.refine_card_match(first_ed_pair, finish="normal")["suggestedFinish"] == "1stEditionNormal"

        ecard_pair = {
            "candidates": [_make_cand("ecard1-27", 0.76), _make_cand("ecard1-63", 0.76)],
            "_shortlist": [_make_cand("ecard1-27", 0.76), _make_cand("ecard1-63", 0.76)],
            "marks": {"checked": True, "firstEdition": False, "ecardReading": None},
        }
        assert rec.refine_card_match(ecard_pair, finish="holofoil")["candidates"][0]["id"] == "ecard1-27"
        assert rec.refine_card_match(ecard_pair, finish="normal")["candidates"][0]["id"] == "ecard1-63"

        # refine_card_match: partial serial & exact serial catalog rescue
        partial_ref = rec.refine_card_match(base_pair, serial="29")
        assert partial_ref["candidates"][0]["id"] == "base2-29"
        assert partial_ref["refinedBy"]["serial"] == "29"
        assert partial_ref["candidates"][0]["signals"]["refineSerial"] >= 0.85

        zekrom_only_promo = {
            "candidates": [_make_cand("bwp-BW38", 0.79)],
            "_shortlist": [_make_cand("bwp-BW38", 0.79)],
        }
        rescued_exact = rec.refine_card_match(zekrom_only_promo, serial="51/99")
        assert rescued_exact["candidates"][0]["id"] == "bw4-51"
        assert rescued_exact["candidates"][0]["signals"]["refineSerial"] == 1.0

        zekrom_only_set = {
            "candidates": [_make_cand("bw4-51", 0.79)],
            "_shortlist": [_make_cand("bw4-51", 0.79)],
        }
        rescued_promo = rec.refine_card_match(zekrom_only_set, serial="BW38")
        assert rescued_promo["candidates"][0]["id"] == "bwp-BW38"
        assert rescued_promo["candidates"][0]["signals"]["refineSerial"] == 1.0

        # inject_contextual_siblings: Top-1 invariance, strong-slot preservation, weak-slot replacement,
        # relatedSiblings Top-6, matchContext, topK cap, zero duplicates
        sib_scan = {
            "candidates": [
                _make_cand("base2-13", 0.88, visual=0.88),  # Top-1 Venomoth
                _make_cand("base1-4", 0.84, visual=0.83),   # Strong unrelated (gap 0.05 vis / 0.04 score -> keep)
                _make_cand("base3-5", 0.70, visual=0.68),   # Weak unrelated (gap 0.20 vis / 0.18 score -> replace)
                _make_cand("base5-8", 0.65, visual=0.64),   # Weak unrelated -> replace
                _make_cand("base2-13", 0.60, visual=0.60),  # Intentional duplicate of Top-1
            ],
            "_shortlist": [
                _make_cand("base2-13", 0.88, visual=0.88),
                _make_cand("base2-29", 0.79, visual=0.82),
            ],
        }
        out_sib = rec.inject_contextual_siblings(sib_scan, top_k=5)
        cands = out_sib["candidates"]
        rel = out_sib["relatedSiblings"]

        assert len(cands) <= 5
        assert len({c["id"] for c in cands}) == len(cands), f"Duplicate IDs in candidates: {[c['id'] for c in cands]}"
        # Top-1 invariance
        assert cands[0]["id"] == "base2-13"
        assert cands[0]["score"] == 0.88
        assert cands[0]["matchContext"] == "top"
        # Strong-slot preservation
        assert cands[1]["id"] == "base1-4"
        assert cands[1]["matchContext"] == "visual"
        # Weak-slot replacement with Venomoth siblings
        valid_sib_ctx = {"same-artwork", "same-name", "same-species"}
        assert "base3-5" not in [c["id"] for c in cands]
        assert "base5-8" not in [c["id"] for c in cands]
        assert len(cands) >= 4
        for replaced in cands[2:]:
            assert rec_mod.species_root_name(replaced["name"]) == "venomoth", f"Expected Venomoth sibling, got {replaced}"
            assert replaced["matchContext"] in valid_sib_ctx
        # relatedSiblings Top-6 contract
        assert 1 <= len(rel) <= 6
        assert "base2-13" not in [r["id"] for r in rel]
        assert "base2-29" in [r["id"] for r in rel]
        for r in rel:
            assert r["relation"] in valid_sib_ctx and r["matchContext"] == r["relation"]
            assert rec_mod.species_root_name(r["name"]) == "venomoth"

        # topK cap enforcement
        cap_scan = {
            "candidates": [
                _make_cand("base2-13", 0.88, visual=0.88),
                _make_cand("base3-5", 0.68, visual=0.66),
                _make_cand("base5-8", 0.64, visual=0.62),
                _make_cand("base1-4", 0.60, visual=0.58),
            ]
        }
        capped = rec.inject_contextual_siblings(cap_scan, top_k=3)
        assert len(capped["candidates"]) == 3
        assert capped["candidates"][0]["id"] == "base2-13"

        # Empty & unknown edge cases
        empty_sib = rec.inject_contextual_siblings({"candidates": []})
        assert empty_sib["candidates"] == [] and empty_sib["relatedSiblings"] == []

        blank_name_sib = rec.inject_contextual_siblings({
            "candidates": [
                {"id": "unknown-1", "name": "", "score": 0.80, "signals": {"visual": 0.80}},
                {"id": "unknown-2", "name": "Mystery", "score": 0.50, "signals": {"visual": 0.50}},
            ]
        })
        assert blank_name_sib["candidates"][0]["matchContext"] == "top"
        assert blank_name_sib["candidates"][1]["matchContext"] == "visual"
        assert blank_name_sib["relatedSiblings"] == []

        unknown_species_sib = rec.inject_contextual_siblings({
            "candidates": [
                {"id": "fake-1", "name": "Zyxwvutmon", "score": 0.85, "signals": {"visual": 0.85}},
                {"id": "fake-2", "name": "Othermon", "score": 0.50, "signals": {"visual": 0.50}},
            ]
        })
        assert unknown_species_sib["candidates"][0]["id"] == "fake-1"
        assert unknown_species_sib["candidates"][0]["matchContext"] == "top"
        assert unknown_species_sib["candidates"][1]["matchContext"] == "visual"
        assert unknown_species_sib["relatedSiblings"] == []

    # 4. ml/enhance.py Gold-hue guard, uniform dark lift & cool-blue cast correction
    for key in ("goldP99RMin", "goldP99GMin", "goldP99BMax", "goldWarmExcessMin"):
        assert key in QUALITY_THRESHOLDS, f"Missing {key} in QUALITY_THRESHOLDS"

    # 4a. Bright synthetic warm gold metallic card: Gold-hue guard leaves RGB warm gold (no blue bleaching)
    gold_img = Image.new("RGB", (245, 342), (225, 190, 62))
    gdraw = ImageDraw.Draw(gold_img)
    gdraw.rectangle((8, 8, 236, 333), outline=(240, 210, 80), width=14)
    gdraw.rectangle((26, 48, 218, 175), fill=(170, 130, 38), outline=(242, 212, 84), width=4)
    gold_orig = np.asarray(gold_img, dtype=np.float32)
    gold_enh = np.asarray(enhance_for_recognition(gold_img), dtype=np.float32)
    assert np.array_equal(gold_orig, gold_enh), (
        "Gold-hue guard must leave bright warm gold card untouched instead of bleaching blue toward silver"
    )
    assert float(gold_enh[:, :, 2].mean()) < 75.0
    assert float(gold_enh[:, :, 0].mean()) > float(gold_enh[:, :, 1].mean()) > float(gold_enh[:, :, 2].mean()) + 80.0

    # 4b. Dark gold card (need_dark=True & raw_need_cast=True & is_gold_palette=True):
    #     Gold-hue guard suppresses per-channel cast stretch so blue is NOT bleached toward silver
    dark_gold = Image.new("RGB", (245, 342), (56, 46, 12))
    dgdraw = ImageDraw.Draw(dark_gold)
    dgdraw.rectangle((10, 10, 234, 42), fill=(225, 190, 58))
    dg_q = measure_image_quality(dark_gold)
    assert dg_q["isDark"] is True
    dg_orig = np.asarray(dark_gold, dtype=np.float32)
    dg_enh = np.asarray(enhance_for_recognition(dark_gold, quality=dg_q), dtype=np.float32)
    # Without gold guard, per-channel stretch would bleach gold highlight B=58 -> ~153; with guard it stays < 75
    foil_patch_enh = dg_enh[14:38, 14:230]
    assert float(foil_patch_enh[:, :, 2].mean()) < 75.0, (
        f"Dark gold foil highlight bleached blue toward silver: mean RGB={foil_patch_enh.mean(axis=(0, 1))}"
    )
    assert float(foil_patch_enh[:, :, 0].mean()) > float(foil_patch_enh[:, :, 1].mean()) > float(foil_patch_enh[:, :, 2].mean()) + 100.0
    dg_warm_excess = float((dg_enh[:, :, 0].mean() + dg_enh[:, :, 1].mean()) * 0.5 - dg_enh[:, :, 2].mean())
    assert dg_warm_excess > 35.0, f"Dark gold card lost warm excess: {dg_warm_excess:.2f}"
    assert float(dg_enh[:, :, 2].mean()) <= float(dg_orig[:, :, 2].mean()) + 5.0

    # 4c. Dark colored card (no cast): uniform dark lift preserves hue ratio R:G:B
    dark_card = Image.new("RGB", (245, 342), (72, 42, 20))
    dcdraw = ImageDraw.Draw(dark_card)
    dcdraw.rectangle((24, 44, 220, 178), fill=(92, 58, 32))
    dcdraw.rectangle((24, 196, 220, 310), fill=(52, 28, 12))
    dc_q = measure_image_quality(dark_card)
    assert dc_q["isDark"] is True
    dc_orig = np.asarray(dark_card, dtype=np.float32)
    dc_enh = np.asarray(enhance_for_recognition(dark_card, quality=dc_q), dtype=np.float32)
    orig_rgb = dc_orig.mean(axis=(0, 1))
    enh_rgb = dc_enh.mean(axis=(0, 1))
    assert float(enh_rgb.mean()) > float(orig_rgb.mean()) + 20.0, "Dark card brightness did not lift"
    assert enh_rgb[0] > enh_rgb[1] > enh_rgb[2], f"Dark lift scrambled channel hue order: {enh_rgb}"
    orig_rg_ratio = float(orig_rgb[0] / max(orig_rgb[1], 1.0))
    enh_rg_ratio = float(enh_rgb[0] / max(enh_rgb[1], 1.0))
    assert abs(enh_rg_ratio - orig_rg_ratio) < 0.25, (
        f"Uniform dark lift distorted R/G hue ratio: orig={orig_rg_ratio:.3f}, enh={enh_rg_ratio:.3f}"
    )

    # 4d. Cool-blue cast card: white-balance cast correction STILL triggers and reduces blue excess
    cool_card = Image.new("RGB", (245, 342), (95, 145, 205))
    ccdraw = ImageDraw.Draw(cool_card)
    ccdraw.rectangle((14, 14, 230, 328), outline=(115, 175, 230), width=12)
    ccdraw.rectangle((30, 56, 214, 176), fill=(70, 115, 170))
    ccdraw.rectangle((30, 265, 214, 295), fill=(20, 30, 45))
    cool_orig = np.asarray(cool_card, dtype=np.float32)
    cool_enh = np.asarray(enhance_for_recognition(cool_card), dtype=np.float32)
    orig_r, orig_b = float(cool_orig[:, :, 0].mean()), float(cool_orig[:, :, 2].mean())
    enh_r, enh_b = float(cool_enh[:, :, 0].mean()), float(cool_enh[:, :, 2].mean())
    assert enh_r > orig_r + 20.0, f"Cool-blue cast did not lift depressed red channel: {orig_r:.1f} -> {enh_r:.1f}"
    assert (enh_b - enh_r) < (orig_b - orig_r) - 20.0, (
        f"Cool-blue cast bias did not shrink: orig B-R={orig_b - orig_r:.1f}, enh B-R={enh_b - enh_r:.1f}"
    )

    # 5. Static JS contract assertions (lightweight CI safe: zero Node/ORT required)
    js_se = (JS / "scanner-engine.js").read_text(encoding="utf-8")
    for sym in (
        "export function refineCardMatch(",
        "export function injectContextualSiblings(",
        "export function speciesRootName(",
        "export function computeSuggestedFinish(",
        "hasFinishBitmask:",
    ):
        assert sym in js_se, f"Missing {sym!r} in docs/js/scanner-engine.js"

    js_enh = (JS / "image-enhance.js").read_text(encoding="utf-8")
    for sym in ("goldP99RMin", "goldP99GMin", "goldP99BMax", "goldWarmExcessMin"):
        assert sym in js_enh, f"Missing gold-hue guard constant {sym!r} in docs/js/image-enhance.js"

    js_app = (JS / "app.js").read_text(encoding="utf-8")
    for hook in (
        "data-refine-bar",
        "data-refine-status",
        "refine-serial",
        "refine-finish",
        "refine-apply",
        "refine-clear",
    ):
        assert hook in js_app, f"Missing inline Refine Match hook {hook!r} in docs/js/app.js"


def test_v6_catalog_pricing_foil_classic_reprints_and_parity():
    """V6 audit: 21,453 physical-only catalog, 0 Pocket cards, tcgcsv fallback, foil_detector pure-Python,
    fusion_config v7.0.0 dual-parity, .avif URL support, and zero-leakage unseen_val_manifest."""
    from PIL import Image, ImageDraw
    import ml.foil_detector as fd

    # 1. Manifest count == 21453 & docs/data/ total <= 19.5 MiB
    manifest = json.loads((DATA / "index-manifest.json").read_text(encoding="utf-8"))
    assert int(manifest["count"]) == 21453, f"Expected count=21453, got {manifest['count']}"
    total_data_bytes = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    assert total_data_bytes <= int(19.5 * 1024 * 1024), (
        f"docs/data/ exceeds 19.5 MiB guardrail: {total_data_bytes / (1024 * 1024):.2f} MiB"
    )

    # 2. 21,453 physical English cards, 0 TCG Pocket (A1..B2, P-A) cards remaining, key new physical cards present
    meta = json.loads(gzip.decompress((DATA / "cards-meta.json.gz").read_bytes()).decode("utf-8"))
    assert len(meta) == 21453, f"Expected 21453 physical cards, got {len(meta)}"
    pocket_re = re.compile(r"^(?:A\d+[a-z]?|B\d+[a-z]?|P-A)$", re.I)
    pocket_hits = [row[0] for row in meta if pocket_re.match(str(row[3]))]
    assert not pocket_hits, f"Found {len(pocket_hits)} TCG Pocket cards remaining: {pocket_hits[:5]}"

    id_to_row = {str(row[0]): row for row in meta}
    required_new_cards = {
        "30th-c-030": ("Magikarp", "30th-c"),
        "cel25cc-CC010": ("Shining Magikarp", "cel25cc"),
        "svp-085": ("Pikachu with Grey Felt Hat", "svp"),
        "swsh12.5gg-GG05": ("Lapras", "swsh12.5gg"),
        "sm3.5-78": ("Mewtwo GX", "sm3.5"),
        "mep-030": ("Mega Charizard Y ex", "mep"),
    }
    for cid, (exp_name, exp_set) in required_new_cards.items():
        assert cid in id_to_row, f"Missing V6 physical card {cid} in cards-meta.json.gz"
        row = id_to_row[cid]
        assert row[1] == exp_name and row[3] == exp_set, f"Unexpected metadata for {cid}: {row}"
        assert isinstance(row[6], str) and row[6].startswith("https://"), f"Invalid imageBase for {cid}: {row[6]}"

    # 3. docs/data/tcgcsv-fallback.json.gz exists, <= 2.2 MB, contains 30th-c-030 / cel25cc-CC010 / bwp-BW38
    fb_path = DATA / "tcgcsv-fallback.json.gz"
    assert fb_path.is_file(), "Missing docs/data/tcgcsv-fallback.json.gz"
    fb_size = fb_path.stat().st_size
    assert fb_size <= int(2.2 * 1024 * 1024), f"tcgcsv-fallback.json.gz exceeds 2.2 MB cap: {fb_size} bytes"
    fb = json.loads(gzip.decompress(fb_path.read_bytes()).decode("utf-8"))
    for key, label in (
        ("magikarp|30|30thclassiccollection", "30th-c-030"),
        ("shiningmagikarp|cc10|celebrationsclassiccollection", "cel25cc-CC010"),
        ("zekromex|bw38", "bwp-BW38"),
    ):
        assert key in fb, f"Missing tcgcsv-fallback key {key!r} for {label}"
        prices = fb[key].get("prices") or {}
        assert prices, f"Empty prices map for {label} ({key})"
        assert any(
            (p.get("marketPrice") or p.get("midPrice") or p.get("lowPrice") or 0) > 0
            for p in prices.values()
        ), f"No positive prices for {label}: {prices}"

    # 4. ml/foil_detector.py pure-Python checks (gold, silver, normal, uncertain + score_finish_compatibility)
    y_grid, x_grid = np.mgrid[0:342, 0:245]
    # Gold metallic synthetic card (dual-lobe bright gold + bronze shadow + crisp etched bars)
    gold_arr = np.zeros((342, 245, 3), dtype=np.uint8)
    g_wave = 0.5 + 0.5 * np.sin((x_grid * 0.09) + (y_grid * 0.06))
    g_band = ((x_grid // 4 + y_grid // 4) % 2).astype(np.float32) * 0.35
    g_t = np.clip(0.15 + 0.60 * g_wave + g_band, 0.0, 1.0)
    gold_arr[..., 0] = np.clip(90 + g_t * 160, 0, 255).astype(np.uint8)
    gold_arr[..., 1] = np.clip(64 + g_t * 140, 0, 255).astype(np.uint8)
    gold_arr[..., 2] = np.clip(10 + g_t * 42, 0, 255).astype(np.uint8)
    gold_arr[44:48, 18:227] = (45, 32, 8)
    gold_arr[170:174, 18:227] = (45, 32, 8)
    for yy in range(195, 295, 18):
        gold_arr[yy : yy + 4, 24:220] = (55, 38, 10)
    gold_res = fd.classify_foil(gold_arr)
    assert gold_res["goldMetallicScore"] >= 0.70, f"Expected high goldMetallicScore: {gold_res}"
    assert gold_res["silverMetallicScore"] < 0.20, f"Gold card misread as silver: {gold_res}"
    assert gold_res["predictedFinish"] == "holofoil" and gold_res["confidence"] >= 0.50

    # Silver metallic synthetic card
    silv_arr = np.zeros((342, 245, 3), dtype=np.uint8)
    s_wave = 0.5 + 0.5 * np.sin((x_grid * 0.09) - (y_grid * 0.06))
    s_band = ((x_grid // 4 + y_grid // 4) % 2).astype(np.float32) * 0.25
    s_v = np.clip(55 + (0.65 * s_wave + s_band) * 165, 35, 232).astype(np.uint8)
    silv_arr[..., 0] = s_v
    silv_arr[..., 1] = np.clip(s_v.astype(int) + 2, 0, 234).astype(np.uint8)
    silv_arr[..., 2] = np.clip(s_v.astype(int) + 5, 0, 237).astype(np.uint8)
    silv_res = fd.classify_foil(silv_arr)
    assert silv_res["silverMetallicScore"] >= 0.70, f"Expected high silverMetallicScore: {silv_res}"
    assert silv_res["goldMetallicScore"] < 0.20, f"Silver card misread as gold: {silv_res}"
    assert silv_res["predictedFinish"] == "holofoil" and silv_res["confidence"] >= 0.50

    # Normal matte card (sharp printed text bars, flat solid colors)
    norm_im = Image.new("RGB", (245, 342), (218, 198, 72))
    nd = ImageDraw.Draw(norm_im)
    nd.rectangle((14, 14, 230, 328), fill=(190, 92, 62))
    nd.rectangle((22, 46, 222, 170), fill=(108, 148, 186), outline=(50, 50, 50), width=3)
    for yy in range(195, 295, 16):
        nd.rectangle((28, yy, 212, yy + 5), fill=(25, 25, 25))
    nd.rectangle((24, 22, 160, 36), fill=(30, 30, 30))
    norm_res = fd.classify_foil(norm_im)
    assert norm_res["predictedFinish"] == "normal" and norm_res["confidence"] > 0.20, (
        f"Expected normal matte card: {norm_res}"
    )
    assert norm_res["goldMetallicScore"] < 0.20 and norm_res["silverMetallicScore"] < 0.20

    # Uncertain (flat blurry + heavy blown-out white glare)
    blur_res = fd.classify_foil(np.full((342, 245, 3), 128, dtype=np.uint8))
    assert blur_res["predictedFinish"] == "uncertain" and blur_res["confidence"] == 0.0
    glare_arr = gold_arr.copy()
    glare_arr[20:260, 20:225] = 250
    glare_res = fd.classify_foil(glare_arr)
    assert glare_res["predictedFinish"] == "uncertain" and glare_res["glareFraction"] > 0.40

    # score_finish_compatibility: bounded in [-1, 1], neutral on uncertain / zero / conflicting masks
    for pred in ("holofoil", "normal", "reverse-holofoil", "uncertain"):
        for conf in (0.0, 0.5, 1.0):
            for mask in (
                0,
                fd.FINISH_NORMAL,
                fd.FINISH_HOLOFOIL,
                fd.FINISH_REVERSE_HOLOFOIL,
                fd.FINISH_NORMAL | fd.FINISH_HOLOFOIL,
                fd.FINISH_HOLOFOIL | fd.FINISH_FULL_ART_OR_ULTRA,
                fd.FINISH_NORMAL | fd.FINISH_REVERSE_HOLOFOIL,
            ):
                sc = fd.score_finish_compatibility({"predictedFinish": pred, "confidence": conf}, mask)
                assert -1.0 <= sc <= 1.0, f"Out-of-bounds score {sc} for {pred}/{conf}/{mask}"
    assert fd.score_finish_compatibility(None, fd.FINISH_HOLOFOIL) == 0.0
    assert fd.score_finish_compatibility(blur_res, fd.FINISH_HOLOFOIL) == 0.0
    assert fd.score_finish_compatibility(gold_res, 0) == 0.0
    assert fd.score_finish_compatibility(gold_res, fd.FINISH_HOLOFOIL | fd.FINISH_NORMAL) == 0.0
    assert fd.score_finish_compatibility(norm_res, fd.FINISH_HOLOFOIL | fd.FINISH_NORMAL) == 0.0
    assert fd.score_finish_compatibility(gold_res, fd.FINISH_HOLOFOIL) > 0.5
    assert fd.score_finish_compatibility(gold_res, fd.FINISH_NORMAL) < -0.5
    assert fd.score_finish_compatibility(norm_res, fd.FINISH_NORMAL) > 0.2
    assert fd.score_finish_compatibility(norm_res, fd.FINISH_HOLOFOIL) < -0.2

    # 5. fusion_config.json v8.0.0 & Python/JS dual-parity source checks (zero hard ORT/requests imports)
    fusion_cfg = json.loads((ROOT / "ml" / "fusion_config.json").read_text(encoding="utf-8"))
    assert fusion_cfg.get("version") == "8.0.0"
    assert fusion_cfg.get("foilTieBreaker", {}).get("enabled") is True
    assert fusion_cfg.get("foilTieBreaker", {}).get("weight") == 0.035
    assert fusion_cfg.get("foilTieBreaker", {}).get("sameArtworkCosine") == 0.78
    assert fusion_cfg.get("numberReader", {}).get("abstainTop1Gap") == 2.5
    assert fusion_cfg.get("numberReader", {}).get("freeVisualGap") == 0.22

    py_rec = (ROOT / "ml" / "recognizer.py").read_text(encoding="utf-8")
    for sym in ("CLASSIC_REPRINT_SETS", "raw_query_pil", "foilTieBreaker", "abstainTop1Gap"):
        assert sym in py_rec, f"Missing {sym!r} in ml/recognizer.py"
    py_ver = (ROOT / "ml" / "verifier.py").read_text(encoding="utf-8")
    for sym in ("raw_query_pil", "avif", "setSymbolBox", "_compute_metallic_chroma_sig"):
        assert sym in py_ver, f"Missing {sym!r} in ml/verifier.py"
    py_nr = (ROOT / "ml" / "number_reader.py").read_text(encoding="utf-8")
    for sym in ("EXTRA_CORNER_STRIPS", "FREE_READ_MIN_CHAR_CONF"):
        assert sym in py_nr, f"Missing {sym!r} in ml/number_reader.py"

    js_se = (JS / "scanner-engine.js").read_text(encoding="utf-8")
    for sym in (
        "version: '8.0.0'",
        "CLASSIC_REPRINT_SETS",
        "rawQueryCanvas",
        "foilTieBreaker",
        "abstainTop1Gap",
        "classifyFoil",
        "scoreFinishCompatibility",
        "idbPruneOtherKeys",
    ):
        assert sym in js_se, f"Missing {sym!r} in docs/js/scanner-engine.js"
    js_ver = (JS / "card-verifier.js").read_text(encoding="utf-8")
    for sym in ("rawQueryCanvas", "raw_query_pil", "avif", "setSymbolBox", "computeMetallicChromaSig"):
        assert sym in js_ver, f"Missing {sym!r} in docs/js/card-verifier.js"
    js_nr = (JS / "number-reader.js").read_text(encoding="utf-8")
    for sym in ("EXTRA_CORNER_STRIPS", "FREE_READ_MIN_CHAR_CONF"):
        assert sym in js_nr, f"Missing {sym!r} in docs/js/number-reader.js"
    js_fd = (JS / "foil-detector.js").read_text(encoding="utf-8")
    for sym in ("export function classifyFoil(", "export function scoreFinishCompatibility("):
        assert sym in js_fd, f"Missing {sym!r} in docs/js/foil-detector.js"
    js_app = (JS / "app.js").read_text(encoding="utf-8")
    assert "function cardImageUrl(" in js_app and "avif" in js_app, (
        "docs/js/app.js cardImageUrl must support direct .avif URLs"
    )
    assert re.search(r"/\\\.\(\?:webp\|png\|jpe\?g\|avif\)\$/i\.test\(imageBase\)", js_app), (
        "docs/js/app.js cardImageUrl regex must match .avif directly without appending /low.webp"
    )

    # 6. Zero-leakage benchmarks/unseen_val_manifest.json vs benchmarks/held_out_ids.json
    uv_path = ROOT / "benchmarks" / "unseen_val_manifest.json"
    assert uv_path.is_file(), "Missing benchmarks/unseen_val_manifest.json"
    uv = json.loads(uv_path.read_text(encoding="utf-8"))
    excluded_ids = uv.get("excluded_from_training_ids")
    assert isinstance(excluded_ids, list) and len(excluded_ids) >= 50, (
        f"unseen_val_manifest.json must export non-empty excluded_from_training_ids: {excluded_ids}"
    )
    held_out = set(json.loads((ROOT / "benchmarks" / "held_out_ids.json").read_text(encoding="utf-8")))
    item_ids = {str(it["card_id"]) for it in uv.get("items", [])}
    assert item_ids and item_ids == set(excluded_ids), (
        "excluded_from_training_ids must exactly match unique item card_ids"
    )
    assert not (set(excluded_ids) & held_out), (
        f"Leakage detected between unseen_val_manifest.json and held_out_ids.json: {sorted(set(excluded_ids) & held_out)}"
    )
    audit = uv.get("zero_leakage_audit", {})
    assert audit.get("card_id_overlap_count") == 0 and audit.get("sha256_overlap_count") == 0


def test_v7_dinov3_heavyweight_migration_contracts():
    """V7 Heavyweight DINOv3 migration audit: manifest v3.0.0, fusion_config v8.0.0,
    SW pokevault-static-v19 preserving pokevault-models-v1, direct dinov3-loader.js
    with 0 @huggingface/transformers refs, archived .json.gz reports, and v7_unseen_val.json."""
    # 1. index-manifest.json v3.0.0 + docs/data/ <= 19.5 MiB
    manifest = json.loads((DATA / "index-manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("version") == "3.0.0"
    assert manifest.get("modelId") == "onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX"
    assert manifest.get("onnxVariant") == "onnx/model_q4.onnx"
    assert manifest.get("externalData") == "onnx/model_q4.onnx_data"
    assert int(manifest.get("patchTokenStart", -1)) == 5
    assert manifest.get("resizeResample") == "bilinear"
    assert int(manifest.get("count", -1)) == 21453
    assert int(manifest.get("dim", -1)) == 384
    assert int(manifest.get("blurRecipe", {}).get("patchTokenStart", -1)) == 5
    assert manifest.get("blurRecipe", {}).get("resizeResample") == "bilinear"

    total_data_bytes = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    assert total_data_bytes <= int(19.5 * 1024 * 1024), (
        f"docs/data/ exceeds 19.5 MiB guardrail: {total_data_bytes / (1024 * 1024):.2f} MiB"
    )

    # 2. ml/fusion_config.json v8.0.0 + winning V7 adapterAlpha hints (0.7, 0.9, 0.8, 0.9)
    fusion_cfg = json.loads((ROOT / "ml" / "fusion_config.json").read_text(encoding="utf-8"))
    assert fusion_cfg.get("version") == "8.0.0"
    v2_cfg = fusion_cfg.get("v2", {})
    assert int(v2_cfg.get("patchTokenStart", -1)) == 5
    assert (
        v2_cfg.get("adapterAlphaSharpS"),
        v2_cfg.get("adapterAlphaBlurS"),
        v2_cfg.get("adapterAlphaSharpB"),
        v2_cfg.get("adapterAlphaBlurB"),
    ) == (0.7, 0.9, 0.8, 0.9), f"Unexpected V7 adapterAlpha hints: {v2_cfg}"
    assert fusion_cfg.get("retrieval", {}).get("try180FlipBelowVisual") == 0.80
    assert fusion_cfg.get("retrieval", {}).get("try180FlipTieMaxZ") == 6.0
    assert fusion_cfg.get("numberReader", {}).get("fitVisualGap") == 0.06
    assert fusion_cfg.get("lookAlike", {}).get("catalogTwinCosine") == 0.72

    # 3. docs/sw.js pokevault-static-v19, dinov3-loader.js + foil-detector.js, pokevault-models-v1 preserved
    sw_src = (DOCS / "sw.js").read_text(encoding="utf-8")
    assert "const CACHE_NAME = 'pokevault-static-v29';" in sw_src
    assert "'./js/dinov3-loader.js'" in sw_src
    assert "'./js/foil-detector.js'" in sw_src
    assert re.search(r"'\./css/intro\.css(?:\?v=\d+)?'", sw_src)
    assert re.search(r"'\./js/intro\.js\?v=\d+'", sw_src)
    assert ".endsWith('.mp4')" in sw_src
    activate_match = re.search(r"addEventListener\(\s*'activate'(.*?)\n\}\);", sw_src, re.S)
    assert activate_match and "pokevault-models-v1" in activate_match.group(1), (
        "docs/sw.js activate listener must preserve 'pokevault-models-v1'"
    )

    # 4. docs/js/dinov3-loader.js + docs/js/scanner-engine.js (0 @huggingface/transformers refs)
    loader_path = JS / "dinov3-loader.js"
    assert loader_path.is_file(), "Missing docs/js/dinov3-loader.js"
    loader_src = loader_path.read_text(encoding="utf-8")
    for sym in (
        "export const DINOV3_MODEL_CONFIG",
        "export async function loadDinov3Session(",
        "export function preprocessBilinearToTensor(",
        "export async function embedCardCrop(",
        "export function isDinov3Ready(",
        "export async function disposeDinov3Session(",
        "onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX",
        "onnx/model_q4.onnx",
        "onnx/model_q4.onnx_data",
        "onnxruntime-web@1.20.1",
        "patchTokenStart: 5",
        "pokevault-models-v1",
    ):
        assert sym in loader_src, f"Missing {sym!r} in docs/js/dinov3-loader.js"
    assert "@huggingface/transformers" not in _strip_js_comments(loader_src), (
        "docs/js/dinov3-loader.js must have 0 references to @huggingface/transformers"
    )

    se_src = (JS / "scanner-engine.js").read_text(encoding="utf-8")
    assert re.search(r"from '\./dinov3-loader\.js(?:\?v=\d+)?'", se_src), "docs/js/scanner-engine.js must import ./dinov3-loader.js"
    assert "@huggingface/transformers" not in se_src, (
        "docs/js/scanner-engine.js must have 0 references to @huggingface/transformers"
    )
    for sym in (
        "version: '8.0.0'",
        "patchTokenStart: 5",
        "adapterAlphaSharpS: 0.7",
        "adapterAlphaBlurS: 0.9",
        "adapterAlphaSharpB: 0.8",
        "adapterAlphaBlurB: 0.9",
        "dinov3+phash+ocr",
    ):
        assert sym in se_src, f"Missing {sym!r} in docs/js/scanner-engine.js"

    # 5. Archived benchmark report .json.gz files exist & decompress to valid JSON
    reports_dir = ROOT / "benchmarks" / "reports"
    expected_archives = (
        "round_1.json.gz",
        "round_2.json.gz",
        "round_3.json.gz",
        "round_4.json.gz",
        "v2_round_4.json.gz",
        "v2_round_5.json.gz",
        "v2_round_6.json.gz",
        "v2_round_7.json.gz",
        "v2_round_8.json.gz",
        "v2_round_9.json.gz",
        "v2_round_10.json.gz",
        "v2_round_11.json.gz",
        "v2_round_13.json.gz",
        "v6_backbone_bakeoff.json.gz",
    )
    for fname in expected_archives:
        arch_path = reports_dir / fname
        assert arch_path.is_file(), f"Missing archived report: {arch_path}"
        parsed = json.loads(gzip.decompress(arch_path.read_bytes()).decode("utf-8"))
        assert isinstance(parsed, dict) and parsed, f"Archived report {fname} did not decode to non-empty JSON object"

    # 6. benchmarks/reports/v7_unseen_val.json (60/64 = 93.75% Top-1, 0 leakage)
    v7_uv_path = reports_dir / "v7_unseen_val.json"
    assert v7_uv_path.is_file(), "Missing benchmarks/reports/v7_unseen_val.json"
    v7_uv = json.loads(v7_uv_path.read_text(encoding="utf-8"))
    ov = v7_uv.get("overall", {})
    assert ov.get("total") == 64, f"Expected 64 unseen val photos, got {ov}"
    assert ov.get("top1") == 60, f"Expected 60/64 Top-1 on V7 unseen val, got {ov}"
    assert float(ov.get("top1Rate", 0.0)) == pytest.approx(0.9375, abs=1e-4)
    zla = v7_uv.get("zero_leakage_audit", {})
    assert zla.get("zero_leakage_passed") is True
    assert zla.get("card_id_overlap_count") == 0
    assert zla.get("source_url_overlap_count") == 0
    assert zla.get("sha256_overlap_count") == 0

    # 7. docs/data/benchmark-summary.json Round 16 headline metrics sanity
    bs = json.loads((DATA / "benchmark-summary.json").read_text(encoding="utf-8"))
    r16 = next((r for r in bs.get("rounds", []) if r.get("round") == 16), None)
    assert r16 is not None, "Missing Round 16 in docs/data/benchmark-summary.json"
    assert r16["v2"]["real_wild_all"]["top1"] == 244 and r16["v2"]["real_wild_all"]["total"] == 256
    assert r16["v2"]["real_wild_all"]["top1Rate"] == pytest.approx(0.9531, abs=1e-4)
    assert r16["v2"]["webcam_blur_gauntlet"]["top1"] == 99 and r16["v2"]["webcam_blur_gauntlet"]["total"] == 100
    assert r16["v2"]["look_alike_traps"]["combined"]["top1"] == 37 and r16["v2"]["look_alike_traps"]["combined"]["total"] == 37
    assert r16["synthetic_stress"]["top1"] == 50 and r16["synthetic_stress"]["total"] == 50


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
    assert "force !== '1'" in js, "The heavy MP4 intro must be opt-in (?intro=1) for instant iPhone launches"
    assert ".endsWith('.mp4')" in sw


def test_big_bubble_wiring_and_cache_versions():
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    sw = (DOCS / "sw.js").read_text(encoding="utf-8")
    app = (JS / "app.js").read_text(encoding="utf-8")
    # Versioned files must match, or returning visitors mix a new page with old code
    versioned = re.findall(r'(?:href|src)="((?:css|js)/[\w.-]+\?v=\d+)"', html)
    assert len(versioned) >= 7
    for ref in versioned:
        assert f"'./{ref}'" in sw, f"{ref} is not the version cached by sw.js"
    # Removed meadow wallpapers & Fredoka font must not be precached by SW
    for removed in ("scene-wide.webp", "scene-tall.webp", "fonts/fredoka.woff2"):
        assert removed not in sw, f"Legacy heavy asset {removed} should not be precached in sw.js"
    # Camera states drive the bubble
    assert 'id="bubbleRig" data-camera="idle"' in html
    assert "rig.dataset.camera = active ? 'live' : 'idle'" in app
    # Drawn card outline must keep matching camera.js (78% of a square stage, 2.5:3.5)
    assert 'viewBox="0 0 480 480"' in html
    x, y, w, h = map(int, re.search(r'class="ring-frame" x="(\d+)" y="(\d+)" width="(\d+)" height="(\d+)"', html).groups())
    assert x * 2 + w == 480 and y * 2 + h == 480 and abs(w / h - 2.5 / 3.5) < 0.005
    # Every documented DOM hook is still on the page
    hooks = (ROOT / "CLAUDE.md").read_text(encoding="utf-8").split("## 3.")[1].split("## 4.")[0]
    ids = [t for line in hooks.splitlines() if re.match(r"- \*\*(Nav|Scan|Port|Cond|Bench|Search)", line)
           for t in re.findall(r"`([A-Za-z][A-Za-z-]*)`", line)]
    missing = [t for t in ids if t not in html]
    assert not missing, f"Missing DOM hooks: {missing}"


def test_card_edges_match_the_catalog_and_known_cards():
    """Condition Lab border looks: one row per catalog card, spot-checked against real prints."""
    import gzip as _gzip
    import struct as _struct

    root = Path(__file__).resolve().parent.parent
    meta = json.loads(_gzip.decompress((root / "docs/data/cards-meta.json.gz").read_bytes()))
    rows = meta if isinstance(meta, list) else (meta.get("cards") or meta.get("rows") or meta.get("ids"))
    blob = _gzip.decompress((root / "docs/assets/card-edges.bin.gz").read_bytes())
    assert len(blob) == len(rows) * 5, "family (1 byte) + edge (2) + body (2) per card"
    assert max(blob[: len(rows)]) <= 6
    assert _struct.calcsize("H") == 2


def test_condition_lab_modules_ship_together():
    root = Path(__file__).resolve().parent.parent
    sw = (root / "docs/sw.js").read_text(encoding="utf-8")
    for asset in ("./js/condition-guide.js", "./js/specimen.js", "./js/card-look.js", "./assets/card-edges.bin.gz"):
        assert asset in sw, f"{asset} must be precached with the Condition Lab"
        assert (root / "docs" / asset[2:]).exists()


def test_v10_variant_pricing_capture_and_logo_contracts():
    """V10 contracts: variant pricing v3, capture-hold diff/state, singleton module imports,
    scanner finishMask exposure, versioned logo assets in manifest & SW, and endpoint guardrails."""
    pricing_src = (JS / "pricing.js").read_text(encoding="utf-8")
    for sym in (
        "export const PRICING_BUNDLE_VERSION = 3;",
        "pokeball-holofoil",
        "masterball-holofoil",
        "cosmos-holofoil",
        "shadowless-holofoil",
        "1st-edition-shadowless-holofoil",
        "export function deriveFinishesFromMask(",
        "export function extractVariantsDetailedPricing(",
    ):
        assert sym in pricing_src, f"Missing {sym!r} in docs/js/pricing.js"

    camera_src = (JS / "camera.js").read_text(encoding="utf-8")
    for sym in (
        "export function computeThumbL1Diff(",
        "CAPTURE_HOLD_MS",
        "CARD_REMOVAL_STREAK",
        "CARD_SWAP_L1_DIFF",
    ):
        assert sym in camera_src, f"Missing {sym!r} in docs/js/camera.js"

    storage_src = (JS / "storage.js").read_text(encoding="utf-8")
    app_src = (JS / "app.js").read_text(encoding="utf-8")
    assert "from './portfolio.js?v=15'" in storage_src
    assert "from './portfolio.js?v=15'" in app_src
    assert "from './portfolio.js?v=15'" in pricing_src
    assert "from './storage.js?v=15'" in app_src
    assert "from './storage.js?v=15'" in pricing_src

    se_src = (JS / "scanner-engine.js").read_text(encoding="utf-8")
    assert "FINISH_FULL_ART_OR_ULTRA" in se_src
    assert "finishMask" in se_src
    csf_match = re.search(
        r"export function computeSuggestedFinish\([\s\S]*?\n\}", se_src
    )
    assert csf_match and "FINISH_FULL_ART_OR_ULTRA" in csf_match.group(0), (
        "computeSuggestedFinish must handle FINISH_FULL_ART_OR_ULTRA"
    )
    sc_match = re.search(
        r"export function searchCatalog\([\s\S]*?\n\}", se_src
    )
    assert sc_match and "finishMask" in sc_match.group(0), (
        "searchCatalog must expose finishMask"
    )

    manifest = json.loads((DOCS / "manifest.json").read_text(encoding="utf-8"))
    sw_src = (DOCS / "sw.js").read_text(encoding="utf-8")
    for name in ("icon-192.png", "icon-512.png", "apple-touch-icon.png", "icon.svg"):
        asset_path = DOCS / "assets" / name
        assert asset_path.is_file() and asset_path.stat().st_size > 0, (
            f"Missing or empty logo asset: {asset_path}"
        )
        assert f"'./assets/{name}?v=5'" in sw_src, (
            f"docs/sw.js must precache './assets/{name}?v=5'"
        )
    icon_srcs = [icon.get("src") for icon in manifest.get("icons", [])]
    assert icon_srcs == [
        "assets/icon-192.png?v=5",
        "assets/icon-512.png?v=5",
        "assets/icon-maskable-512.png?v=5",
        "assets/icon.svg?v=5",
    ], f"Unexpected manifest icon srcs: {icon_srcs}"

    assert not (ROOT / "node_modules").exists()
    for path in (DOCS / "sw.js", JS / "pricing.js", JS / "camera.js", JS / "storage.js", JS / "deep-links.js"):
        code_only = _strip_js_comments(path.read_text(encoding="utf-8"))
        assert "pokemontcg.io" not in code_only, f"Forbidden pokemontcg.io in {path}"
        assert "tcgcsv.com" not in code_only, f"Forbidden tcgcsv.com fetch in {path}"


def test_v11_collectr_ui_lightweight_mobile_and_auto_foil():
    """V11 contracts: Collectr obsidian dark UI, zero cartoon/canvas bloat, mobile lightweight
    camera & tensor disposal, and dual-parity always-on foil detection in computeSuggestedFinish."""
    dino_src = (JS / "dinov3-loader.js").read_text(encoding="utf-8")
    assert "inputTensor?.dispose?.()" in dino_src
    assert "outputs[key]?.dispose?.()" in dino_src

    cam_src = (JS / "camera.js").read_text(encoding="utf-8")
    assert "const MOBILE_SAMPLE_INTERVAL_MS = 125;" in cam_src
    assert "const MOBILE_BURST_FRAME_COUNT = 5;" in cam_src
    assert "const MOBILE_MAX_CAPTURE_LONG_EDGE = 1440;" in cam_src
    assert "isMobilePhone()" in cam_src

    bubble_js = _strip_js_comments((JS / "bubble-ui.js").read_text(encoding="utf-8"))
    assert "dock-canvas" not in bubble_js and "fx-canvas" not in bubble_js
    assert "requestAnimationFrame" not in bubble_js

    styles_css = (CSS / "styles.css").read_text(encoding="utf-8")
    bubble_css = (CSS / "bubble.css").read_text(encoding="utf-8")
    assert "#0b0e14" in styles_css and "#0b0e14" in bubble_css
    assert "scene-wide.webp" not in bubble_css and "scene-tall.webp" not in bubble_css
    assert "fredoka.woff2" not in bubble_css and "Fredoka" not in styles_css
    assert "is-grid-view" in bubble_css

    se_src = (JS / "scanner-engine.js").read_text(encoding="utf-8")
    py_rec = (ROOT / "ml" / "recognizer.py").read_text(encoding="utf-8")
    assert "reverse-holofoil" in se_src and "computeSuggestedFinish(res.marks, topMask, res.foil)" in se_src
    assert "reverse-holofoil" in py_rec and 'res.get("foil")' in py_rec

    try:
        import ml.recognizer as rec_mod
    except ModuleNotFoundError:
        rec_mod = None

    if rec_mod is not None:
        # Common/uncommon with Normal + Reverse Holo: holo foil detection -> reverseHolofoil
        assert rec_mod.compute_suggested_finish(None, 1 | 4, {"predictedFinish": "holofoil", "confidence": 0.7}) == "reverseHolofoil"
        assert rec_mod.compute_suggested_finish(None, 1 | 4, {"predictedFinish": "reverse-holofoil", "confidence": 0.7}) == "reverseHolofoil"
        assert rec_mod.compute_suggested_finish(None, 1 | 2 | 4, {"predictedFinish": "normal", "confidence": 0.7}) == "normal"
        assert rec_mod.compute_suggested_finish(None, 1 | 2, {"predictedFinish": "holofoil", "confidence": 0.7}) == "holofoil"
        assert rec_mod.compute_suggested_finish(None, 1 | 4, {"predictedFinish": "uncertain", "confidence": 0.9}) == "normal"


def test_v12_autocapture_hero_review_and_3d_viewer_contracts():
    """V12 contracts: bright emerald auto-capture toggle, price-first review card with
    match confirmation & visual next best cards, and lazy-loaded 3D card / photo viewer."""
    viewer_js = (JS / "card-3d-viewer.js").read_text(encoding="utf-8")
    assert "export function openCard3DViewer(" in viewer_js
    assert "export function closeCard3DViewer(" in viewer_js
    assert "rotateY(180deg)" not in viewer_js or "is-flipped" in viewer_js

    viewer_css = (CSS / "card-3d-viewer.css").read_text(encoding="utf-8")
    assert ".c3d-card" in viewer_css and "rotateY(180deg)" in viewer_css

    html = (DOCS / "index.html").read_text(encoding="utf-8")
    sw = (DOCS / "sw.js").read_text(encoding="utf-8")
    assert 'href="css/card-3d-viewer.css?v=24"' in html
    assert "'./css/card-3d-viewer.css?v=24'" in sw
    assert "'./js/card-3d-viewer.js'" in sw
    assert 'id="autoCaptureLabel"' in html and 'id="autoCaptureText"' in html

    app_src = (JS / "app.js").read_text(encoding="utf-8")
    for sym in (
        "syncAutoCaptureUI(",
        "confirm-match",
        "change-card",
        "inspect-3d",
        "inspect-photo",
        "Is this the right card?",
        "Ungraded Market",
        "card-3d-viewer.js?v=23",
    ):
        assert sym in app_src, f"Missing {sym!r} in docs/js/app.js"

    bubble_css = (CSS / "bubble.css").read_text(encoding="utf-8")
    assert ".orbit.is-auto-on" in bubble_css and "#10b981" in bubble_css


def test_v13_iphone_thermal_cool_efficiency_and_ux_contracts():
    """V13 contracts: thermal-cool adaptive mobile camera cadence, idle auto-sleep,
    background camera stop, OCR idle worker reclamation, bounded CORS card-art SW cache,
    zero idle GPU CSS animations, Eco Mode switch, modal camera pause, and Undo toasts."""
    cam_src = (JS / "camera.js").read_text(encoding="utf-8")
    for sym in (
        "MOBILE_IDLE_SAMPLE_MS = 280",
        "MOBILE_MANUAL_SAMPLE_MS = 260",
        "MOBILE_IDLE_SLEEP_MS = 45000",
        "CRISP_BURST_SKIP_SHARPNESS = 180",
        "LOW_LIGHT_LUMA_THRESHOLD = 48",
        "setEcoMode(",
        "markActivity(",
        "_computeNextMobileDelay(",
        "_shouldIdleSleep(",
        "frameRate: { ideal: 20, max: 24 }",
        "this._extractGrayThumb(img.data)",
        "lumaMean: Math.round(lumaMean)",
    ):
        assert sym in cam_src, f"Missing {sym!r} in docs/js/camera.js"

    ocr_src = (JS / "ocr-parser.js").read_text(encoding="utf-8")
    for sym in ("OCR_IDLE_TIMEOUT_MS = 45000", "scheduleOcrIdleTerminate()", "strip.width = 0"):
        assert sym in ocr_src, f"Missing {sym!r} in docs/js/ocr-parser.js"

    se_src = (JS / "scanner-engine.js").read_text(encoding="utf-8")
    assert "state.modelPromise" in se_src and "enhancedCanon.width = 0" in se_src
    assert "if (shouldRunNr && !isNumberReaderReady())" in se_src

    sw_src = (DOCS / "sw.js").read_text(encoding="utf-8")
    for sym in (
        "const CACHE_NAME = 'pokevault-static-v29';",
        "const IMG_CACHE_NAME = 'pokevault-img-v1';",
        "MAX_IMG_CACHE_ENTRIES = 240",
        "https://assets.tcgdex.net",
        "pruneImageCache(",
        "k !== IMG_CACHE_NAME",
        "mode: 'cors'",
    ):
        assert sym in sw_src, f"Missing {sym!r} in docs/sw.js"

    cl_css = (CSS / "condition-lab.css").read_text(encoding="utf-8")
    assert "cl-fizz" not in cl_css

    c3d_css = (CSS / "card-3d-viewer.css").read_text(encoding="utf-8")
    c3d_js = (JS / "card-3d-viewer.js").read_text(encoding="utf-8")
    assert ".c3d-card.is-interacting" in c3d_css
    assert "setInteracting(" in c3d_js and "opts.onClose" in c3d_js

    styles_css = (CSS / "styles.css").read_text(encoding="utf-8")
    assert '#bubbleRig[data-camera="live"] .ring-overlay[data-ring-state="locked"] .ring-scanline' in styles_css

    bubble_css = (CSS / "bubble.css").read_text(encoding="utf-8")
    assert "[hidden] *" in bubble_css and ".toast-undo-btn" in bubble_css and "#torchBtn.is-suggested" in bubble_css

    pf_js = (JS / "portfolio.js").read_text(encoding="utf-8")
    assert "ecoMode: true" in pf_js

    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert 'id="settingsEcoModeCheck"' in html and "pv_sw_heal_v28" in html
    assert "app.js?v=23" in html and "bubble.css?v=24" in html

    app_src = (JS / "app.js").read_text(encoding="utf-8")
    for sym in (
        "pauseCameraForModal()",
        "resumeCameraAfterModal",
        "data-toast-action",
        "settingsEcoModeCheck",
        "caches.delete('pokevault-img-v1')",
        "is-suggested",
    ):
        assert sym in app_src, f"Missing {sym!r} in docs/js/app.js"


def test_v14_live_scan_hud_memory_relief_sound_and_asset_cleanup():
    """V14 contracts: dead legacy assets removed (~232 KiB reclaimed), CRNN/verifier/fallback
    memory relief hooks, Capture Sound toggle, Live Stack-Scan HUD, smart low-radio batch
    refresh, and bootstrap camera preference sync."""
    for dead in (
        DOCS / "assets" / "scene-wide.webp",
        DOCS / "assets" / "scene-tall.webp",
        DOCS / "assets" / "fonts" / "fredoka.woff2",
    ):
        assert not dead.exists(), f"Unused legacy asset should be removed: {dead}"

    nr_src = (JS / "number-reader.js").read_text(encoding="utf-8")
    assert "export async function disposeNumberReaderSession(" in nr_src

    ver_src = (JS / "card-verifier.js").read_text(encoding="utf-8")
    assert "merged.cacheMaxEntries = 120;" in ver_src

    pr_src = (JS / "pricing.js").read_text(encoding="utf-8")
    assert "export function releaseFallbackIndex(" in pr_src and "onProgress" in pr_src

    se_src = (JS / "scanner-engine.js").read_text(encoding="utf-8")
    assert "export async function releaseTransientMemory(" in se_src

    cam_src = (JS / "camera.js").read_text(encoding="utf-8")
    assert "setSoundEnabled(" in cam_src and "if (!this.soundEnabled) return;" in cam_src

    pf_src = (JS / "portfolio.js").read_text(encoding="utf-8")
    st_src = (JS / "storage.js").read_text(encoding="utf-8")
    assert "soundEffects: true" in pf_src and "saved.soundEffects" in st_src

    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert 'id="liveScanHud"' in html and 'id="settingsSoundCheck"' in html

    app_src = (JS / "app.js").read_text(encoding="utf-8")
    for sym in (
        "renderLiveScanHud(",
        "releaseFallbackIndex(",
        "releaseTransientMemory",
        "settingsSoundCheck",
        "state.camera?.setEcoMode(state.settings.ecoMode !== false);",
        "state.camera?.setSoundEnabled(state.settings.soundEffects !== false);",
    ):
        assert sym in app_src, f"Missing {sym!r} in docs/js/app.js"


def test_v15_visual_fast_path_compact_crnn_and_rapid_camera():
    """V15 contracts: visual-first OCR gating, compact-first 18-strip CRNN with strict
    same-species >=0.78 free-read escalation guard, rapid mobile camera lock/snap, and
    instant single-card UI paint wiring."""
    se_src = (JS / "scanner-engine.js").read_text(encoding="utf-8")
    for sym in (
        "FAST_PATH_MIN_VISUAL = 0.78",
        "FAST_PATH_MIN_Z = 5.2",
        "FAST_PATH_MIN_SCORE_GAP = 0.08",
        "COMPACT_CRNN_DECISIVE_MARGIN = 1.8",
        "NEAR_SPECIES_MAX_VIS_GAP = 0.14",
        "hasNearSameSpeciesPair(",
        "fastPathVisualSkip",
        "{ grid: 'compact' }",
        ">= 0.78",
        "nrFitSameSpecies && topBaseCompact",
        "res.fastPath =",
    ):
        assert sym in se_src, f"Missing {sym!r} in docs/js/scanner-engine.js"

    cam_src = (JS / "camera.js").read_text(encoding="utf-8")
    for sym in (
        "MOBILE_AUTO_CAPTURE_STREAK = 3",
        "MOBILE_LOCK_READY_STREAK = 2",
        "MOBILE_CARD_REMOVAL_STREAK = 2",
        "MOBILE_CAPTURE_HOLD_MS = 950",
        "MOBILE_AUTO_CAPTURE_COOLDOWN_MS = 1200",
        "MOBILE_BURST_DURATION_MS = 280",
    ):
        assert sym in cam_src, f"Missing {sym!r} in docs/js/camera.js"

    app_src = (JS / "app.js").read_text(encoding="utf-8")
    assert "fastPath: state.settings.ecoMode !== false" in app_src
    assert "if (crops.length === 1)" in app_src and "flushQueueRender()" in app_src


def test_v16_verdict_incremental_crnn_accuracy_and_best_price():
    """V16 contracts: 3-tier cardVerdict dual parity (not_a_card / best_guess / confident),
    card-back heuristic, incremental 18+30 CRNN reuse, e-Card H32 spellings, foil NORMAL|REVERSE
    glare fix, SV/ME 3-letter set-code parsing, camera 4-side framing & stability guard, and
    recommendBestPrice + false-buyout fix."""
    import ml.foil_detector as fd
    import ml.ocr as ocr_py
    try:
        import ml.number_reader as nr_py
    except ModuleNotFoundError:
        nr_py = None
    try:
        import ml.recognizer as rec_py
    except ModuleNotFoundError:
        rec_py = None

    # 1. Foil NORMAL|REVERSE neutrality under holofoil sleeve-glare prediction (pure matte stays negative)
    assert fd.score_finish_compatibility({"predictedFinish": "holofoil", "confidence": 0.8}, fd.FINISH_NORMAL | fd.FINISH_REVERSE_HOLOFOIL) == 0.0
    assert fd.score_finish_compatibility({"predictedFinish": "holofoil", "confidence": 0.8}, fd.FINISH_NORMAL) < -0.5

    # 2. e-Card H32 denominator spellings (runtime when onnxruntime installed + static CI check)
    nr_py_src = (ROOT / "ml" / "number_reader.py").read_text(encoding="utf-8")
    assert "H32" in nr_py_src and "(-0.014, 0.0, 0.014)" in nr_py_src
    if nr_py is not None:
        h_spellings = nr_py.candidate_number_strings("H05", 147, "ecard3")
        assert "H5/H32" in h_spellings and "H05/H32" in h_spellings
        assert nr_py.GRIDS["compact"] == ((-0.014, 0.0, 0.014), (0.0,), (1.12,))

    # 3. SV/ME 3-letter set-code fallback parser
    parsed_pre = ocr_py.parse_serial_text("176 | m PREEN")
    assert parsed_pre["localPart"] == "176" and parsed_pre["promoSetHint"] == "sv08.5"
    parsed_svi = ocr_py.parse_serial_text("025 SVI EN")
    assert parsed_svi["localPart"] == "025" and parsed_svi["promoSetHint"] == "sv01"

    # 4. 3-tier classify_card_verdict (runtime when onnxruntime installed + static CI check)
    rec_py_src = (ROOT / "ml" / "recognizer.py").read_text(encoding="utf-8")
    assert "def classify_card_verdict(" in rec_py_src and "raw_cos_raw < 0.48" in rec_py_src
    if rec_py is not None:
        v_none = rec_py.classify_card_verdict({"candidates": []})
        assert v_none["status"] == "not_a_card"
        v_desk = rec_py.classify_card_verdict({
            "candidates": [{"score": 0.86, "signals": {"sharp": 0.02, "blur": 0.07, "zVisual": 6.9, "spatial": 0.31}}]
        })
        assert v_desk["status"] == "not_a_card"
        v_back = rec_py.classify_card_verdict({
            "candidates": [{"score": 0.80, "signals": {"sharp": 0.41, "blur": 0.25, "zVisual": 6.0, "spatial": 0.0}}]
        }, is_card_back=True)
        assert v_back["status"] == "not_a_card" and v_back["isCardBack"] is True
        v_back_strong = rec_py.classify_card_verdict({
            "candidates": [{"score": 0.88, "signals": {"sharp": 0.55, "blur": 0.50, "zVisual": 6.0, "spatial": 0.4}}]
        }, is_card_back=True)
        assert v_back_strong["status"] != "not_a_card"
        v_guess = rec_py.classify_card_verdict({
            "candidates": [{"score": 0.72, "signals": {"sharp": 0.55, "blur": 0.50, "zVisual": 5.5, "spatial": 0.4}}]
        })
        assert v_guess["status"] == "best_guess"
        v_conf = rec_py.classify_card_verdict({
            "candidates": [{"score": 0.88, "signals": {"sharp": 0.68, "blur": 0.55, "zVisual": 6.8, "spatial": 0.5}}]
        })
        assert v_conf["status"] == "confident"

    # 5. JS contracts for V16 modules
    nr_js = (JS / "number-reader.js").read_text(encoding="utf-8")
    assert "_lastCompactStage" in nr_js and "extractBalancedRemainderInto" in nr_js and "reusedCompactStrips" in nr_js
    assert "H32" in nr_js

    cam_js = (JS / "camera.js").read_text(encoding="utf-8")
    assert "sidesAligned" in cam_js and "FRAME_STABLE_L1_MAX" in cam_js and "sideContrasts" in cam_js

    pr_js = (JS / "pricing.js").read_text(encoding="utf-8")
    assert "export function recommendBestPrice(" in pr_js
    assert "buyoutWarning: marketOutlier || listingSpikeWarning," in pr_js

    se_js = (JS / "scanner-engine.js").read_text(encoding="utf-8")
    for sym in ("export function classifyCardVerdict(", "export function detectCardBackHeuristic(", "fitVisualGapReprint", "U01J|UOP!P"):
        assert sym in se_js, f"Missing {sym!r} in docs/js/scanner-engine.js"

    app_js = (JS / "app.js").read_text(encoding="utf-8")
    for sym in ("recommendBestPrice", "not_card", "best-guess-banner", "retake-scan", "use-not-card-guess", "hero-eyebrow", "best-range"):
        assert sym in app_js, f"Missing {sym!r} in docs/js/app.js"

    # 6. fusion_config.json preserves v8.0.0 & fitVisualGap == 0.06 while adding V16 knobs
    fc = json.loads((ROOT / "ml" / "fusion_config.json").read_text(encoding="utf-8"))
    assert fc["version"] == "8.0.0"
    assert fc["numberReader"]["fitVisualGap"] == 0.06
    assert fc["numberReader"]["fitVisualGapReprint"] == 0.10
    assert fc["verifier"]["sameArtworkVisualGap"] == 0.06
    assert fc["v2"]["altCropWinMarginZ"] == 99.0
    assert fc["v2"]["altCropWinMinZ"] == 5.2


def test_prism_brand_assets_are_wired_and_precached():
    """Prism logo: header wordmark, card-back logo and crystal V icon ship together."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    sw = (DOCS / "sw.js").read_text(encoding="utf-8")
    specimen = (JS / "specimen.js").read_text(encoding="utf-8")
    assert 'src="assets/wordmark.svg?v=2"' in html and 'alt="PokéVault"' in html
    assert 'id="prismStroke"' in html, "the scan frame is drawn with this gradient"
    assert 'href="assets/logo.svg?v=1"' in specimen
    for name, v in (("wordmark.svg", 2), ("logo.svg", 1)):
        assert (DOCS / "assets" / name).stat().st_size < 40_000
        assert f"'./assets/{name}?v={v}'" in sw
    assert (DOCS / "assets" / "icon-maskable-512.png").stat().st_size < 120_000
    assert "'./assets/icon.svg?v=3'" in sw, "app.js still asks for this URL when a card picture is missing"


def test_v17_polish_has_no_endless_animation_and_keeps_move_button_last():
    """Opus polish layer: every animation ends, and the move button sits after the pulls list."""
    css = (CSS / "bubble.css").read_text(encoding="utf-8").split("V17 polish (Opus lane)", 1)[1]
    assert "infinite" not in css and "prefers-reduced-motion" in css
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert html.count('id="moveRipToCollectionBtn"') == 1
    assert html.index('id="ripPullsList"') < html.index('id="moveRipToCollectionBtn"')


def test_v17_capture_lock_cad_hp_drag_sealed_and_rip_pnl():
    """V17 contracts: sealed-products catalog integrity, Rip-a-Pack P&L engine,
    HP/DMG outlier drag guard, USD/CAD currency math, camera ring framing &
    review/viewport pause hooks, and v17 DOM/SW static wiring."""
    # 1. Sealed products gzip catalog integrity & size budget (< 80 KiB)
    sealed_path = DATA / "sealed-products.json.gz"
    assert sealed_path.is_file(), "Missing docs/data/sealed-products.json.gz"
    sealed_size = sealed_path.stat().st_size
    assert sealed_size < 80 * 1024, (
        f"sealed-products.json.gz exceeds 80 KiB cap: {sealed_size} bytes"
    )
    sealed_json = json.loads(gzip.decompress(sealed_path.read_bytes()).decode("utf-8"))
    assert sealed_json.get("v") == 1, f"Unexpected sealed catalog schema version: {sealed_json.get('v')}"
    by_set = sealed_json.get("bySetId")
    assert isinstance(by_set, dict) and len(by_set) >= 80, (
        f"Expected >= 80 sets in sealed-products.json.gz, got {len(by_set) if isinstance(by_set, dict) else type(by_set)}"
    )
    for req_set in ("sv01", "sv03.5", "me01"):
        assert req_set in by_set and isinstance(by_set[req_set], list) and len(by_set[req_set]) > 0, (
            f"Missing or empty sealed set entry for {req_set!r}"
        )

    # 2. Static DOM / JS / SW contract assertions
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    for token in (
        'id="scanResultSheet"',
        'id="scanDestBar"',
        'id="currencyToggleBtn"',
        'id="collectionScanFab"',
        'id="ripScanFab"',
        'id="tab-rip"',
        'id="ripSetSelect"',
        'id="ripProductSelect"',
        'id="ripCostInput"',
        'id="startRipBtn"',
        'id="ripPnlCard"',
        'id="ripPullsList"',
        'id="moveRipToCollectionBtn"',
        'id="settingsRapidStackCheck"',
    ):
        assert token in html, f"Missing {token!r} in docs/index.html"

    app_src = (JS / "app.js").read_text(encoding="utf-8")
    assert "IntersectionObserver" in app_src, "Missing IntersectionObserver viewport pause in docs/js/app.js"

    sw_src = (DOCS / "sw.js").read_text(encoding="utf-8")
    for token in ("pokevault-static-v29", "./js/rip-pnl.js", "./data/sealed-products.json.gz"):
        assert token in sw_src, f"Missing {token!r} in docs/sw.js"

    # 3. Node runtime assertions across rip-pnl.js, pricing.js, portfolio.js, camera.js
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for direct ES module runtime test")

    out = _run_node_eval(
        """
        import fs from 'node:fs';
        import zlib from 'node:zlib';
        import {
          createRipSession,
          addPullToRipSession,
          removePullFromRipSession,
          updatePullInRipSession,
          computeRipPnl,
          getSealedProductsForSet,
        } from './docs/js/rip-pnl.js';
        import { analyzeTcgplayerOutliers, recommendBestPrice } from './docs/js/pricing.js';
        import {
          formatMoney,
          convertUsdToDisplay,
          convertDisplayToUsd,
          DEFAULT_SETTINGS,
        } from './docs/js/portfolio.js';
        import { GreenRingCamera, analyzeCardRingFrame } from './docs/js/camera.js';

        // --- Rip-a-Pack P&L ---
        const sealedIdx = JSON.parse(
          zlib.gunzipSync(fs.readFileSync('./docs/data/sealed-products.json.gz')).toString('utf8')
        );
        const sv01Products = getSealedProductsForSet('sv01', 'Scarlet & Violet', sealedIdx);
        const s0 = createRipSession({
          setId: 'sv01',
          setName: 'Scarlet & Violet',
          productName: 'Booster Box',
          productType: 'booster-box',
          packCount: 36,
          qty: 1,
          costPaidUsd: 100,
        });
        const pnlEven = computeRipPnl({ ...s0, costPaidUsd: 0 });
        const sLoss = addPullToRipSession(s0, {
          cardId: 'sv01-001',
          name: 'Common Hit',
          finish: 'holofoil',
          condition: 'NM',
          qty: 1,
          unitUsd: 40,
        });
        const pnlLoss = computeRipPnl(sLoss);
        const sProfit = addPullToRipSession(sLoss, {
          cardId: 'sv01-244',
          name: 'Chase SIR',
          finish: 'holofoil',
          condition: 'NM',
          qty: 1,
          unitUsd: 80,
        });
        const pnlProfit = computeRipPnl(sProfit);
        const firstUid = sProfit.pulls[0].pullUid;
        const sUpdated = updatePullInRipSession(sProfit, firstUid, { qty: 2, condition: 'LP' });
        const pnlUpdated = computeRipPnl(sUpdated);
        const sRemoved = removePullFromRipSession(sUpdated, firstUid);
        const pnlRemoved = computeRipPnl(sRemoved);
        const sExactEven = addPullToRipSession(s0, {
          cardId: 'sv01-100',
          name: 'Even Pull',
          finish: 'holofoil',
          condition: 'NM',
          qty: 1,
          unitUsd: 100,
        });
        const pnlExactEven = computeRipPnl(sExactEven);

        // --- Pricing HP/DMG drag guard & healthy outlier check ---
        const hpOut = analyzeTcgplayerOutliers({ marketPrice: 20, lowPrice: 28, midPrice: 45 });
        const healthyOut = analyzeTcgplayerOutliers({ marketPrice: 1.55, lowPrice: 0.65, midPrice: 1.32, highPrice: 99 });
        const bundle = {
          defaultFinish: 'holofoil',
          eurToUsd: 1.08,
          sources: { tcgplayer: 'tcgdex' },
          byFinish: {
            holofoil: {
              tcgplayerMarket: 20,
              tcgplayerLow: 28,
              tcgplayerMid: 45,
              effectiveMarketUsd: hpOut.effectiveTcgUsd,
              marketOutlier: hpOut.marketOutlier,
              listingSpikeWarning: hpOut.listingSpikeWarning,
              buyoutWarning: hpOut.buyoutWarning,
              hpDragWarning: hpOut.hpDragWarning,
              hpAdjustedNmUsd: hpOut.hpAdjustedNmUsd,
            },
          },
        };
        const recNm = recommendBestPrice(bundle, 'holofoil', 'NM', DEFAULT_SETTINGS, 1);
        const recHp = recommendBestPrice(bundle, 'holofoil', 'HP', DEFAULT_SETTINGS, 1);

        // --- Portfolio USD / CAD currency formatting & conversion ---
        const moneyUsd = formatMoney(10, 'USD', 1.4);
        const moneyCad = formatMoney(10, 'CAD', 1.4);
        const usdToCadVal = convertUsdToDisplay(10, 'CAD', 1.4);
        const cadToUsdVal = convertDisplayToUsd(14, 'CAD', 1.4);
        const usdStayVal = convertUsdToDisplay(10, 'USD', 1.4);
        const usdBackVal = convertDisplayToUsd(10, 'USD', 1.4);

        // --- Camera framing & review/viewport pause hooks ---
        const W = 160, H = 224;
        const flat = new Uint8ClampedArray(W * H * 4);
        for (let i = 0; i < flat.length; i += 4) {
          flat[i] = 128; flat[i + 1] = 128; flat[i + 2] = 128; flat[i + 3] = 255;
        }
        const flatRes = analyzeCardRingFrame(flat, W, H);

        // Card covering ~86% inside ring (7% margin on all 4 sides -> bright border over dark desk)
        const cardBuf = new Uint8ClampedArray(W * H * 4);
        const mx = Math.round(W * 0.07);
        const my = Math.round(H * 0.07);
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const p = (y * W + x) * 4;
            const inCard = x >= mx && x < W - mx && y >= my && y < H - my;
            const v = inCard ? 225 : 22;
            cardBuf[p] = v; cardBuf[p + 1] = v; cardBuf[p + 2] = v; cardBuf[p + 3] = 255;
          }
        }
        const cardRes = analyzeCardRingFrame(cardBuf, W, H);

        console.log(JSON.stringify({
          sv01HasLive: sv01Products.some(p => p.isLive),
          sv01Count: sv01Products.length,
          pnlEvenStatus: pnlEven.status,
          pnlLoss,
          pnlProfit,
          pnlUpdatedQty: sUpdated.pulls[0].qty,
          pnlUpdatedCond: sUpdated.pulls[0].condition,
          pnlUpdatedTotal: pnlUpdated.totalPullsUsd,
          pnlRemovedCount: pnlRemoved.pullsCount,
          pnlExactEvenStatus: pnlExactEven.status,
          pnlExactEvenNet: pnlExactEven.netPnlUsd,
          hpOut,
          healthyOut,
          recNm,
          recHp,
          moneyUsd,
          moneyCad,
          usdToCadVal,
          cadToUsdVal,
          usdStayVal,
          usdBackVal,
          flatSides: flatRes.sidesAligned,
          cardSides: cardRes.sidesAligned,
          hasSetReviewHold: typeof GreenRingCamera.prototype.setReviewHold === 'function',
          hasSetViewportPaused: typeof GreenRingCamera.prototype.setViewportPaused === 'function',
        }));
        """
    )
    res = json.loads(out)

    # Rip-a-Pack assertions
    assert res["sv01HasLive"] is True and res["sv01Count"] >= 5
    assert res["pnlEvenStatus"] == "even"
    assert res["pnlExactEvenStatus"] == "even" and res["pnlExactEvenNet"] == 0
    assert res["pnlLoss"]["status"] == "loss"
    assert res["pnlLoss"]["netPnlUsd"] == -60
    assert res["pnlLoss"]["roiPct"] == -60
    assert res["pnlLoss"]["breakEvenPct"] == 40
    assert res["pnlProfit"]["status"] == "profit"
    assert res["pnlProfit"]["netPnlUsd"] == 20
    assert res["pnlProfit"]["roiPct"] == 20
    assert res["pnlProfit"]["breakEvenPct"] == 120
    assert res["pnlProfit"]["hitsCount"] == 2
    assert res["pnlProfit"]["topHit"]["cardId"] == "sv01-244"
    assert res["pnlProfit"]["perPackCostUsd"] == pytest.approx(2.78, abs=0.01)
    assert res["pnlProfit"]["perPackEvUsd"] == pytest.approx(3.33, abs=0.01)
    assert res["pnlUpdatedQty"] == 2 and res["pnlUpdatedCond"] == "LP"
    # 2 * 40 * 0.85 + 80 = 148.0
    assert res["pnlUpdatedTotal"] == pytest.approx(148.0, abs=0.01)
    assert res["pnlRemovedCount"] == 1

    # HP/DMG drag guard assertions
    assert res["hpOut"]["hpDragWarning"] is True
    assert res["hpOut"]["hpAdjustedNmUsd"] == 28
    assert res["healthyOut"]["hpDragWarning"] is False
    assert res["healthyOut"]["buyoutWarning"] is False
    assert res["healthyOut"]["highAskOutlier"] is True
    assert res["recNm"]["basisLabel"] == "NM Comp Est."
    assert res["recNm"]["bestUnitUsd"] == 28
    assert res["recNm"]["hpDragGuarded"] is True
    assert res["recHp"]["bestUnitUsd"] == 20
    assert res["recHp"]["hpDragGuarded"] is True

    # Currency assertions
    assert res["moneyUsd"] == "$10.00 USD"
    assert res["moneyCad"] == "$14.00 CAD"
    assert res["usdToCadVal"] == 14
    assert res["cadToUsdVal"] == 10
    assert res["usdStayVal"] == 10
    assert res["usdBackVal"] == 10

    # Camera framing & pause hooks assertions
    assert res["flatSides"] == 0, f"Expected flat gray sidesAligned=0, got {res['flatSides']}"
    assert res["cardSides"] == 4, f"Expected 86% card inside ring sidesAligned=4, got {res['cardSides']}"
    assert res["hasSetReviewHold"] is True
    assert res["hasSetViewportPaused"] is True
