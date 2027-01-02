"""CardCorpus CRNN collector-number reader & constrained CTC scorer (Python / ONNX Runtime).

100% dual-parity mirror of ``docs/js/number-reader.js``.

Uses the Apache-2.0 ``cardcorpus/pokemon-card-scanner`` CRNN model converted to
symmetric INT8 ONNX opset-14 (``docs/data/number-reader-i8.onnx.gz``).
Supports:
  - Free consensus read (``read_logits``) across multi-slot bottom-strip crops
    with CardCorpus's denominator bonus (+6) and ``n/d`` preference (+2).
  - Exact constrained CTC forward log-likelihood (``ctc_log_likelihood``) across
    all candidate spellings (``candidate_number_strings``) for every candidate card,
    which disambiguates reprints even on blurry/glare/low-res cards where a free
    read fails.

Exports:
    NUMBER_READER_SETTINGS
    NumberReader
    get_number_reader
    read_card_number_and_fit
    ctc_log_likelihood
    candidate_number_strings
"""

from __future__ import annotations

import gzip
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "docs" / "data" / "number-reader-i8.onnx.gz"

# Embedded verbatim from cardcorpus/pokemon-card-scanner models/number-reader.json (Apache-2.0)
NUMBER_READER_SETTINGS: dict[str, Any] = {
    "charset": "0123456789/No.-ABCDEFGHIJKLMOPQRSTUVWXYZ",
    "strip": [48, 384],
    "slots": [
        {"cx": 0.2183, "cy": 0.9585, "w": 0.1, "h": 0.0149, "n": 4601},
        {"cx": 0.83, "cy": 0.9566, "w": 0.0984, "h": 0.0159, "n": 2540},
        {"cx": 0.161, "cy": 0.9497, "w": 0.1866, "h": 0.0254, "n": 1968},
        {"cx": 0.6829, "cy": 0.959, "w": 0.3802, "h": 0.0212, "n": 401},
        {"cx": 0.7219, "cy": 0.958, "w": 0.3594, "h": 0.0239, "n": 179},
        {"cx": 0.288, "cy": 0.9583, "w": 0.2115, "h": 0.0239, "n": 42},
    ],
    "denominators": [
        4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
        24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
        43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 58, 59, 60, 61, 62, 63,
        64, 66, 67, 68, 69, 70, 71, 72, 73, 75, 76, 78, 80, 81, 82, 83, 84, 86, 87,
        88, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 105, 106,
        107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 119, 122, 123, 124, 125,
        126, 127, 128, 129, 130, 131, 132, 135, 136, 138, 139, 140, 141, 142, 144,
        145, 146, 147, 149, 150, 151, 153, 154, 156, 157, 158, 159, 160, 162, 163,
        164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178,
        181, 182, 183, 184, 185, 186, 187, 189, 190, 191, 192, 193, 194, 195, 196,
        197, 198, 200, 202, 203, 204, 205, 207, 208, 214, 217, 222, 236, 264, 324,
        342, 414, 742,
    ],
}

CHARSET: str = NUMBER_READER_SETTINGS["charset"]
CHAR_TO_IDX: dict[str, int] = {ch: i + 1 for i, ch in enumerate(CHARSET)}
DENOMS: frozenset[int] = frozenset(NUMBER_READER_SETTINGS["denominators"])
STRIP_H, STRIP_W = NUMBER_READER_SETTINGS["strip"]

# Strip offset grids: (dys, dxs, scales)
# Default "balanced" = 36 base strips (6 slots x 3 dy x 1 dx x 2 scale) + 12 targeted corner strips = 48 strips.
GRIDS: dict[str, tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]] = {
    "compact": ((-0.014, 0.0, 0.014), (0.0,), (1.12,)),                  # 6*3*1*1 = 18 (exact subset of balanced)
    "balanced": ((-0.014, 0.0, 0.014), (0.0,), (0.92, 1.12)),           # 6*3*1*2 + 12 corner = 48
    "wide": ((-0.02, -0.01, 0.0, 0.01, 0.02), (0.0,), (0.92, 1.12)),    # 6*5*1*2 + 12 corner = 72
    "aligned": ((-0.008, 0.0, 0.008), (0.0,), (0.92, 1.12)),            # 6*3*1*2 = 36
    "box": ((-0.025, -0.012, 0.0, 0.012, 0.025), (-0.04, 0.0, 0.04), (0.92, 1.12)),  # 180
}
DEFAULT_GRID = "balanced"

# Targeted corner/e-Card/binder strips appended for "balanced" and "wide" grids: (cx, cy, w, h, scale).
# Recovers extreme bottom-right WOTC/LC/EX numbers, upper-right e-Card numbers above dot-code bars,
# and tight/binder-shifted bottom-left SV/ME/SWSH numbers (verbatim parity with docs/js/number-reader.js).
EXTRA_CORNER_STRIPS: tuple[tuple[float, float, float, float, float], ...] = (
    # Extreme bottom-right WOTC / LC / EX / e-Card corner
    (0.905, 0.950, 0.108, 0.017, 0.92),
    (0.905, 0.950, 0.108, 0.017, 1.12),
    (0.905, 0.964, 0.108, 0.017, 0.92),
    (0.905, 0.964, 0.108, 0.017, 1.12),
    (0.905, 0.976, 0.108, 0.017, 0.92),
    (0.905, 0.976, 0.108, 0.017, 1.12),
    # Mid-right shifted WOTC / binder pocket
    (0.870, 0.968, 0.102, 0.017, 1.12),
    # Upper-right e-Card dot-code clearance & tilted cards
    (0.830, 0.932, 0.102, 0.017, 1.12),
    (0.875, 0.932, 0.105, 0.017, 1.12),
    # Tight/binder extreme bottom-right wide footer
    (0.722, 0.983, 0.360, 0.023, 1.00),
    # Tight/binder extreme bottom-left SV / ME / SWSH corner
    (0.130, 0.976, 0.130, 0.020, 1.12),
    (0.161, 0.976, 0.187, 0.025, 1.00),
)
_GRIDS_WITH_CORNER_EXPANSION: frozenset[str] = frozenset({"balanced", "wide"})

# Minimum mean non-blank character probability required to cast a freeRead consensus vote.
# Eliminates CTC prior hallucinations ("1/123", "2/123") on dark/noisy strips while keeping true reads.
FREE_READ_MIN_CHAR_CONF: float = 0.72

_ND_RE = re.compile(r"^(\d{1,3})/(\d{1,3})$")
_CODE_RE = re.compile(r"^[0-9A-Z][0-9A-Z/.\-]{1,11}$")
_NUM_ONLY_RE = re.compile(r"^(\d{1,3})$")
_PREFIX_NUM_RE = re.compile(r"^([A-Za-z]+)(\d{1,3})([a-z]?)$")

_PROMO_SET_PREFIX: dict[str, str] = {
    "svp": "SVP",
    "bwp": "BW",
    "swshp": "SWSH",
    "xyp": "XY",
    "smp": "SM",
    "dpp": "DP",
    "hgssp": "HGSS",
    "mep": "MEP",
}


def _parse_nd(s: str) -> tuple[int, int] | None:
    m = _ND_RE.fullmatch(s)
    if not m:
        return None
    n, d = int(m.group(1)), int(m.group(2))
    if d < 10 or d > 300 or n < 1 or n > d + 60:
        return None
    return (n, d)


def _plausible_code(s: str) -> bool:
    return bool(_CODE_RE.fullmatch(s) and any(c.isdigit() for c in s) and len(s) >= 3)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32, copy=False)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _is_charset_ok(s: str) -> bool:
    return bool(s) and all(c in CHAR_TO_IDX for c in s)


def candidate_number_strings(
    local_id: str | None = None,
    set_total: int | None = None,
    set_id: str | None = None,
) -> list[str]:
    """Generate all plausible printed collector-number spellings for a catalog card.

    Supports:
      - Standard fractions: ``13/64``, ``013/64``, ``013/064``, ``5/62``, ``05/62``, ``005/062``
      - Promo codes: ``SVP044``, ``SVP44``, ``044``, ``BW38``, ``SWSH123``, ``XY01``, ``SM01``
      - Subset/gallery codes: ``SL1``, ``SL01``, ``SL1/95``, ``SL01/95``, ``TG05/TG30``, ``RC21/RC25``
      - Direct fraction input passed as ``local_id`` (e.g. ``"13/64"`` or ``"TG05/TG30"``)

    Mirrors ``candidateNumberStrings`` in ``docs/js/number-reader.js``.
    """
    lid = re.sub(r"\s+", "", str(local_id or ""))
    if not lid:
        return []
    sid = str(set_id or "").strip().lower()
    tot: int | None = None
    if set_total is not None:
        try:
            t_val = int(set_total)
            if t_val > 0:
                tot = t_val
        except (TypeError, ValueError):
            tot = None

    ordered: list[str] = []
    seen: set[str] = set()

    def push(s: str) -> None:
        if s and s not in seen and _is_charset_ok(s):
            seen.add(s)
            ordered.append(s)

    # Already a fraction (e.g. "13/64" or "TG05/TG30")
    if "/" in lid:
        push(lid)
        push(lid.upper())
        m = _ND_RE.fullmatch(lid)
        if m:
            ns, ds = m.group(1), m.group(2)
            n_int = int(ns)
            d_int = int(ds)
            d_unpad = str(d_int)
            d_pad3 = f"{d_int:03d}"
            push(f"{n_int}/{d_unpad}")
            push(f"{n_int:0{len(d_unpad)}d}/{d_unpad}")
            if len(d_unpad) <= 3:
                push(f"{n_int:03d}/{d_pad3}")
        return ordered

    # Pure numeric localId (e.g. "13", "005", "044", "223")
    m_num = _NUM_ONLY_RE.fullmatch(lid)
    if m_num:
        n_int = int(lid)
        n_unpad = str(n_int)
        if tot is not None:
            d_str = str(tot)
            push(f"{n_unpad}/{d_str}")
            push(f"{n_int:0{len(d_str)}d}/{d_str}")
            if len(d_str) < 3:
                push(f"{n_int:03d}/{tot:03d}")
            # If raw lid already has leading zeros (e.g. S&V "058"), include literal too
            if lid != n_unpad:
                push(f"{lid}/{d_str}")
        # Promo set handling (e.g. TCGdex svp stores localId="044", card prints "SVP 044" or "SVP044")
        promo_pfx = _PROMO_SET_PREFIX.get(sid)
        if promo_pfx:
            push(f"{promo_pfx}{lid}")
            push(f"{promo_pfx}{n_int:03d}")
            push(f"{promo_pfx}{n_unpad}")
            push(lid)
            push(n_unpad)
        elif tot is None:
            push(lid)
            push(n_unpad)
        return ordered

    # Prefixed code (e.g. "SL1", "BW01", "SWSH001", "TG05", "RC21", "SH1", "SV1")
    m_pfx = _PREFIX_NUM_RE.fullmatch(lid)
    if m_pfx:
        pfx = m_pfx.group(1).upper()
        num_raw = m_pfx.group(2)
        suffix = m_pfx.group(3).upper()
        n_int = int(num_raw)
        num_unpad = str(n_int)
        num_pad2 = f"{n_int:02d}"
        num_pad3 = f"{n_int:03d}"

        if tot is not None and pfx in {"SL", "SH", "SV", "RC", "TG", "GG", "AR", "RT", "H"}:
            d_str = str(tot)
            push(f"{pfx}{num_raw}/{d_str}")
            push(f"{pfx}{num_unpad}/{d_str}")
            push(f"{pfx}{num_pad2}/{d_str}")
            push(f"{pfx}{num_unpad}/{pfx}{d_str}")
            push(f"{pfx}{num_pad2}/{pfx}{d_str}")
        if sid in {"ecard2", "ecard3"} and pfx == "H":
            push(f"H{num_raw}/H32")
            push(f"H{num_unpad}/H32")
            push(f"H{num_pad2}/H32")
            push(f"H{num_unpad}/32")
            push(f"H{num_pad2}/32")
        push(f"{pfx}{num_raw}{suffix}")
        push(f"{pfx}{num_unpad}{suffix}")
        push(f"{pfx}{num_pad2}{suffix}")
        if pfx in {"SWSH", "SM", "SVP", "XY", "BW", "DP", "HGSS", "MEP"}:
            push(f"{pfx}{num_pad3}{suffix}")
        return ordered

    # Fallback literal (e.g. "28a", "ONE")
    push(lid.upper())
    return ordered


def ctc_log_likelihood(log_probs: np.ndarray, target_str: str) -> float:
    """Exact constrained CTC forward log-likelihood for ``target_str``.

    Args:
        log_probs: ``(T, C)`` array of log-softmax probabilities (class 0 = CTC blank).
        target_str: target string whose characters exist in ``CHARSET``.

    Returns:
        Scalar log P(target_str | frame_logits), or ``-inf`` if impossible/unsupported.
    """
    if not target_str:
        return -math.inf
    labels = []
    for ch in target_str:
        idx = CHAR_TO_IDX.get(ch)
        if idx is None:
            return -math.inf
        labels.append(idx)

    T = log_probs.shape[0]
    L = len(labels)
    if L == 0 or T < L:
        return -math.inf

    # Check minimum required timesteps (including mandatory blanks between repeated labels)
    repeats = sum(1 for i in range(1, L) if labels[i] == labels[i - 1])
    if T < L + repeats:
        return -math.inf

    # Extended state sequence: [blank, c_0, blank, c_1, ..., blank] (length S = 2L + 1)
    S = 2 * L + 1
    ext = np.zeros(S, dtype=np.int32)
    ext[1::2] = labels

    NEG_INF = -1e30
    prev = np.full(S, NEG_INF, dtype=np.float64)
    cur = np.full(S, NEG_INF, dtype=np.float64)

    lp = log_probs.astype(np.float64, copy=False)
    prev[0] = lp[0, 0]
    prev[1] = lp[0, ext[1]]

    # Precompute skip-2 mask: can transition from s-2 -> s iff s >= 3, s odd, ext[s] != ext[s-2]
    can_skip = np.zeros(S, dtype=np.bool_)
    for s in range(3, S, 2):
        if ext[s] != ext[s - 2]:
            can_skip[s] = True

    for t in range(1, T):
        row = lp[t]
        # Vectorized logaddexp of prev[s], prev[s-1], and (optionally) prev[s-2]
        m = prev.copy()
        m[1:] = np.maximum(m[1:], prev[:-1])
        skip_idx = np.nonzero(can_skip)[0]
        if skip_idx.size:
            m[skip_idx] = np.maximum(m[skip_idx], prev[skip_idx - 2])

        # Compute sum = exp(prev[s]-m) + exp(prev[s-1]-m) + exp(prev[s-2]-m)
        valid = m > NEG_INF * 0.5
        acc = np.zeros(S, dtype=np.float64)
        acc[valid] = np.exp(prev[valid] - m[valid])
        v1 = valid[1:]
        acc[1:][v1] += np.exp(prev[:-1][v1] - m[1:][v1])
        if skip_idx.size:
            vs = valid[skip_idx]
            si = skip_idx[vs]
            acc[si] += np.exp(prev[si - 2] - m[si])

        cur.fill(NEG_INF)
        cur[valid] = m[valid] + np.log(acc[valid]) + row[ext[valid]]
        prev, cur = cur, prev

    return float(_logaddexp(float(prev[S - 1]), float(prev[S - 2])))


def _ctc_log_likelihood_batch(log_probs_v_t_c: np.ndarray, target_str: str) -> np.ndarray:
    """Vectorized exact CTC forward log-likelihood over ``V`` strips simultaneously.

    Args:
        log_probs_v_t_c: ``(V, T, C)`` log-softmax probabilities (class 0 = blank).
        target_str: target string whose characters exist in ``CHARSET``.

    Returns:
        ``(V,)`` float64 array of log-likelihoods (all ``-inf`` if unsupported).
    """
    V, T, _ = log_probs_v_t_c.shape
    out = np.full(V, -math.inf, dtype=np.float64)
    if not target_str:
        return out
    labels = []
    for ch in target_str:
        idx = CHAR_TO_IDX.get(ch)
        if idx is None:
            return out
        labels.append(idx)
    L = len(labels)
    if L == 0 or T < L:
        return out
    repeats = sum(1 for i in range(1, L) if labels[i] == labels[i - 1])
    if T < L + repeats:
        return out

    S = 2 * L + 1
    ext = np.zeros(S, dtype=np.int32)
    ext[1::2] = labels
    skip_idx = np.array([s for s in range(3, S, 2) if ext[s] != ext[s - 2]], dtype=np.int32)

    lp_sel = log_probs_v_t_c[:, :, ext].astype(np.float64, copy=False)  # (V, T, S)
    NEG_INF = -1e30
    prev = np.full((V, S), NEG_INF, dtype=np.float64)
    cur = np.full((V, S), NEG_INF, dtype=np.float64)
    prev[:, 0] = lp_sel[:, 0, 0]
    prev[:, 1] = lp_sel[:, 0, 1]

    for t in range(1, T):
        m = prev.copy()
        np.maximum(m[:, 1:], prev[:, :-1], out=m[:, 1:])
        if skip_idx.size:
            m[:, skip_idx] = np.maximum(m[:, skip_idx], prev[:, skip_idx - 2])

        valid = m > (NEG_INF * 0.5)
        acc = np.zeros((V, S), dtype=np.float64)
        np.exp(np.where(valid, prev - m, -1e3), out=acc)
        acc[:, 1:] += np.exp(np.where(valid[:, 1:], prev[:, :-1] - m[:, 1:], -1e3))
        if skip_idx.size:
            acc[:, skip_idx] += np.exp(
                np.where(valid[:, skip_idx], prev[:, skip_idx - 2] - m[:, skip_idx], -1e3)
            )
        cur.fill(NEG_INF)
        safe_acc = np.where(valid, np.maximum(acc, 1e-300), 1.0)
        cur = np.where(valid, m + np.log(safe_acc) + lp_sel[:, t, :], NEG_INF)
        prev = cur

    a = prev[:, S - 1]
    b = prev[:, S - 2]
    m_end = np.maximum(a, b)
    res = m_end + np.log(np.exp(a - m_end) + np.exp(b - m_end))
    return np.where(m_end > (NEG_INF * 0.5), res, -math.inf)


def _decode_strip_with_char_conf(logits_t_c: np.ndarray) -> tuple[str, float, float]:
    best = np.argmax(logits_t_c, axis=-1)
    # Softmax max per timestep
    shifted = logits_t_c - np.max(logits_t_c, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    probs_max = np.max(exp_x, axis=-1) / np.sum(exp_x, axis=-1)
    conf = float(np.mean(probs_max))

    out: list[str] = []
    char_probs: list[float] = []
    prev = 0
    for idx_t, t in enumerate(best.tolist()):
        if t != 0 and t != prev:
            out.append(CHARSET[t - 1])
            char_probs.append(float(probs_max[idx_t]))
        prev = t
    char_conf = float(sum(char_probs) / len(char_probs)) if char_probs else 0.0
    return "".join(out), conf, char_conf


def _decode_strip(logits_t_c: np.ndarray) -> tuple[str, float]:
    text, conf, _ = _decode_strip_with_char_conf(logits_t_c)
    return text, conf


def read_logits(
    logits: np.ndarray,
    denoms: frozenset[int] | set[int] = DENOMS,
    min_char_conf: float = FREE_READ_MIN_CHAR_CONF,
) -> dict[str, Any] | None:
    """CardCorpus free consensus read over strip logits ``(V, T, C)``."""
    votes: dict[Any, dict[str, Any]] = {}
    for j in range(logits.shape[0]):
        text, conf, char_conf = _decode_strip_with_char_conf(logits[j])
        if char_conf < min_char_conf:
            continue
        nd = _parse_nd(text)
        key: Any = nd if nd is not None else (text if _plausible_code(text) else None)
        if key is not None:
            v = votes.get(key)
            if v is None:
                votes[key] = {"text": text, "conf": conf, "votes": 1}
            else:
                v["votes"] += 1
                if conf > v["conf"]:
                    v["conf"] = conf
    if not votes:
        return None

    def rank(kv: tuple[Any, dict[str, Any]]) -> tuple[int, float]:
        k, v = kv
        is_nd = isinstance(k, tuple)
        score = v["votes"]
        if is_nd and k[1] in denoms:
            score += 6
        if is_nd:
            score += 2
        return (score, v["conf"])

    best_key, v = max(votes.items(), key=rank)
    nd = best_key if isinstance(best_key, tuple) else None
    return {
        "text": v["text"],
        "n": nd[0] if nd else None,
        "d": nd[1] if nd else None,
        "code": None if nd else v["text"],
        "conf": round(float(v["conf"]), 3),
        "votes": int(v["votes"]),
    }


def _resize_pad_strip(crop_l: Image.Image, strip_h: int = STRIP_H, strip_w: int = STRIP_W) -> np.ndarray:
    w = min(strip_w, max(16, int(crop_l.width * strip_h / max(1, crop_l.height))))
    # Match Pillow default BICUBIC resize (same as CardCorpus upstream)
    resized = crop_l.resize((w, strip_h), resample=Image.Resampling.BICUBIC)
    arr = np.full((strip_h, strip_w), 0.5, dtype=np.float32)
    arr[:, :w] = np.asarray(resized, dtype=np.float32) / 255.0
    return arr[None]  # (1, H, W)


def extract_strips(
    image: Image.Image | np.ndarray,
    grid: str = DEFAULT_GRID,
    settings: dict[str, Any] = NUMBER_READER_SETTINGS,
) -> np.ndarray:
    """Extract multi-slot grayscale CRNN strips from an upright card image.

    Automatically uses ``image.info['ocr_crop']`` when present on a canonical PIL crop.
    Returns float32 array of shape ``(V, 1, 48, 384)`` in ``[0, 1]``.
    """
    if isinstance(image, np.ndarray):
        pil = Image.fromarray(image)
    else:
        pil = image
    src = pil.info.get("ocr_crop") if hasattr(pil, "info") else None
    if isinstance(src, Image.Image):
        pil = src
    gray = pil.convert("L")
    W, H = gray.size
    strip_h, strip_w = settings.get("strip", [STRIP_H, STRIP_W])
    slots = settings["slots"]
    dys, dxs, scs = GRIDS[grid]

    variants: list[np.ndarray] = []
    for s in slots:
        for dy in dys:
            for dx in dxs:
                for sc in scs:
                    bw = s["w"] * W * 1.55 * sc
                    bh = s["h"] * H * 2.1 * sc
                    cx = (s["cx"] + dx) * W
                    cy = (s["cy"] + dy) * H
                    box = (int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2))
                    variants.append(_resize_pad_strip(gray.crop(box), strip_h, strip_w))
    if grid in _GRIDS_WITH_CORNER_EXPANSION:
        for cx_f, cy_f, w_f, h_f, sc in EXTRA_CORNER_STRIPS:
            bw = w_f * W * 1.55 * sc
            bh = h_f * H * 2.1 * sc
            cx = cx_f * W
            cy = cy_f * H
            box = (int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2))
            variants.append(_resize_pad_strip(gray.crop(box), strip_h, strip_w))
    return np.stack(variants, axis=0)


class NumberReader:
    """ONNX Runtime wrapper for the CardCorpus CRNN collector-number reader."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, settings: dict[str, Any] | None = None):
        self.model_path = Path(model_path)
        self.settings = settings or NUMBER_READER_SETTINGS
        self.charset: str = self.settings["charset"]
        self.denoms: frozenset[int] = frozenset(self.settings["denominators"])

        raw = self.model_path.read_bytes()
        if self.model_path.suffix == ".gz" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(raw, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def run_strips(self, strips: np.ndarray, batch_size: int = 48) -> np.ndarray:
        """Run CRNN on ``(V, 1, 48, 384)`` float32 strips -> ``(V, 96, 41)`` logits."""
        V = strips.shape[0]
        if V <= batch_size:
            return self.session.run([self.output_name], {self.input_name: strips.astype(np.float32, copy=False)})[0]
        parts = []
        for i in range(0, V, batch_size):
            batch = strips[i : i + batch_size].astype(np.float32, copy=False)
            parts.append(self.session.run([self.output_name], {self.input_name: batch})[0])
        return np.concatenate(parts, axis=0)

    def strip_logits(self, image: Image.Image | np.ndarray, grid: str = DEFAULT_GRID) -> np.ndarray:
        strips = extract_strips(image, grid=grid, settings=self.settings)
        return self.run_strips(strips)

    def read_logits(self, logits: np.ndarray) -> dict[str, Any] | None:
        return read_logits(logits, self.denoms)

    def fit(self, logits: np.ndarray, candidates: list[Any]) -> dict[str, float]:
        """Compute constrained CTC log-likelihood for each candidate.

        Each item in ``candidates`` may be:
          - a ``str`` (card number or local_id spelling), or
          - a ``dict`` with keys ``id``/``card_id``, ``localId``/``local_id``/``number``,
            ``setTotal``/``set_total``, ``setId``/``set_id``.

        Returns ``{key: best_log_likelihood}`` (max over strip variants and spellings).
        """
        log_probs = _log_softmax(logits)  # (V, T, C)
        V = log_probs.shape[0]
        out: dict[str, float] = {}
        # Cache exact spelling -> best ll across V strips so duplicate numbers across reprints are free!
        spelling_cache: dict[str, float] = {}

        for item in candidates:
            if isinstance(item, str):
                key = item
                spellings = candidate_number_strings(item)
            elif isinstance(item, dict):
                key = str(item.get("id") or item.get("card_id") or item.get("cardId") or "")
                if not key:
                    continue
                lid = item.get("localId") or item.get("local_id") or item.get("number") or ""
                tot = item.get("setTotal")
                if tot is None:
                    tot = item.get("set_total")
                if tot is None:
                    tot = item.get("setOfficial")
                if tot is None:
                    tot = item.get("set_official")
                sid = item.get("setId") or item.get("set_id")
                spellings = candidate_number_strings(str(lid), tot, sid)
            else:
                continue

            best: float | None = None
            for sp in spellings:
                ll = spelling_cache.get(sp)
                if ll is None:
                    ll = float(np.max(_ctc_log_likelihood_batch(log_probs, sp)))
                    spelling_cache[sp] = ll
                if best is None or ll > best:
                    best = ll
            if best is not None and math.isfinite(best):
                out[key] = round(float(best), 3)
        return out

    def read_and_fit(
        self,
        image: Image.Image | np.ndarray,
        candidates: list[Any] | None = None,
        grid: str = DEFAULT_GRID,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        logits = self.strip_logits(image, grid=grid)
        free = self.read_logits(logits)
        fit_scores = self.fit(logits, candidates) if candidates else {}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "freeRead": free,
            "fit": fit_scores,
            "numStrips": int(logits.shape[0]),
            "grid": grid,
            "elapsedMs": round(elapsed_ms, 2),
        }


_SINGLETON: NumberReader | None = None


def get_number_reader(model_path: str | Path = DEFAULT_MODEL_PATH) -> NumberReader:
    global _SINGLETON
    if _SINGLETON is None or Path(model_path) != _SINGLETON.model_path:
        _SINGLETON = NumberReader(model_path=model_path)
    return _SINGLETON


def read_card_number_and_fit(
    image: Image.Image | np.ndarray,
    candidates: list[Any] | None = None,
    grid: str = DEFAULT_GRID,
) -> dict[str, Any]:
    """Read free consensus collector number and score candidate cards via constrained CTC."""
    return get_number_reader().read_and_fit(image, candidates=candidates, grid=grid)
