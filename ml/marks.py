"""Vintage Pokémon card copy-disambiguating marks detector (pure NumPy + Pillow).

Detects two vintage marks that distinguish identical-artwork prints:
  1. WOTC 1st Edition stamp (`detect_edition_stamp`) across `base1`..`neo4`.
  2. e-Card reverse-holo vs dot-code strips (`detect_ecard_reverse`) across
     `ecard1`, `ecard2`, and `ecard3`.

100% dual-parity mirror of `docs/js/card-marks.js` with zero OpenCV, zero
PyTorch, zero SciPy, zero external template files, and zero network calls.

Attribution (Apache-2.0):
  Algorithm and the embedded 48x36 grayscale 1st Edition stamp template
  (`EDITION_STAMP_B64`, sha256 9db211dbd5a7d3a4a3ef436037a2562501df42917e597f1476e285d8cb105b26)
  are adapted from `cardcorpus/pokemon-card-scanner` (`cardcorpus_scanner/marks.py`
  and `cardcorpus_scanner/edition-stamp.png`), licensed under the Apache License,
  Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
  Changes from upstream:
    - Embedded the 48x36 grayscale template directly as base64 (no file I/O).
    - Replaced OpenCV calls with pure NumPy 2D-FFT masked TM_CCOEFF_NORMED,
      exact separable sparse area/bilinear resampling, and exact separable
      BORDER_REFLECT_101 Gaussian blurs + Parseval-equivalent band-pass DFT.
    - Added smart set gating (`detect_card_marks`) and automatic `ocr_crop`
      upgrade for crisp 600x825 detail.
"""

from __future__ import annotations

import base64
import math
import threading
from typing import Any

import numpy as np
from PIL import Image

FRAME_W = 600
FRAME_H = 825

# Eligible vintage set IDs (lowercase)
EDITION_SETS: tuple[str, ...] = (
    "base1",
    "base2",
    "base3",
    "base5",
    "gym1",
    "gym2",
    "neo1",
    "neo2",
    "neo3",
    "neo4",
)
ECARD_SETS: tuple[str, ...] = (
    "ecard1",
    "ecard2",
    "ecard3",
)
_EDITION_SET_LOOKUP = frozenset(EDITION_SETS)
_ECARD_SET_LOOKUP = frozenset(ECARD_SETS)

# --- 1st Edition stamp constants (verbatim CardCorpus 600x825 coordinates) ---
TPL_W = 48
TPL_H = 36
STAMP_REGIONS: tuple[tuple[str, int, int, int, int, tuple[float, ...]], ...] = (
    ("pokemon", 0, 110, 355, 510, (0.9, 1.0, 1.1)),
    ("trainer", 60, 180, 700, 800, (0.6, 0.7, 0.8, 0.9)),
    ("energy", 450, 595, 15, 125, (0.6, 0.7, 0.8, 0.9, 1.0)),
)
MASK_DARK = 110
MASK_GROW = 5
STAMP_THRESHOLD = 0.60

# --- e-Card reverse holo constants (verbatim CardCorpus 600x825 coordinates) ---
ECARD_BOTTOM: tuple[int, int, int, int, int] = (260, 540, 735, 825, 30)
ECARD_LEFT: tuple[int, int, int, int, int] = (80, 720, 0, 75, 30)
ECARD_PERIODS: tuple[float, float] = (12.0, 28.0)
ECARD_SLIDE_STEP = 3
BARS_BOTTOM = 0.75
BARS_LEFT = 0.72
STANDARD_THRESHOLD = 0.60

# Embedded raw 48x36 uint8 grayscale pixels (1,728 bytes) from Apache-2.0
# cardcorpus_scanner/edition-stamp.png.
_EDITION_STAMP_B64 = (
    "qqqpqqqqqqusq6qop6ioqamoqKinpqamp6ampKKfnZqYlpKPjImFgX15dXFua2llq6qrq6qrq6yuraypqqmrqqmop6imp6Sb"
    "mpiZk5Gan5yamZWRjYqJhIB8eXVyb2xrqqqqqqqqqqutrauqq6utq6qqp6anpo1dUVRTS1F+nqCTj5STj4yJhYWAe3h0cnBt"
    "qqqqqaqqrKysrKurq6usrauYgYOiqX47JCIhIjl2pJdiUXGNk5CMiYaDf316d3VzqqqqqqurrKurrKytra6srJ5sOEiLq5dw"
    "UiwmSnWVpoI3IlWKlpOPi4iHhYJ+fHt6qqqqq6qqqqysrK2sra2sraRuKCpvpayhfTUoZp6poWsoKGmUl5WTkY6LiIaEgoB/"
    "q6urq6urq62ura2sr66tra6MQiNOkqyrhDQlZqOokU8gPYGcm5iVkJGQjYqJhYWDrKytra6trK2trq+tpqCjqrSnZigzdqav"
    "hzclYaGmfzchVpKglIFrYGyAkI6KiomHra2trq+vrq2usKeJZVNffqKyiTsiVJmzizkiXKGgZSUscZ6Ua0EmISxPgJGQj46K"
    "rq6tra+wr62xpntFKSEiNmSapF4kNH2tjjcgWaGTSB5AippoMRkmMyQrZJCUkpCPrq6urq6ura+ofUAkPVlCIi1po4M0IFmg"
    "lUw3Z6CCMx9cm4A6GzNqeUAiUo6Yl5SUrq6vr6+vra6eYykhSYeJTyI8jJxTM1+Yl3Jld5OBUUl+nF4hLXOaejUiWZKcmpmX"
    "rq6vsK+vra2ohlIqJ1SKgTspdqyQc21lUkI7PEhUYHSboFEeRIZ9QR44eZ6fnZybrq+vr6+urq2sqZBdLB9LajoteqqLXDol"
    "Hh0bGBkgLUZvjGImKUQyGy9nl6KgoZ+dr7CwsK+ur62rra2WYy4hLSVGhnlFJRwaGBkfKiQcHB8wVmdGJhsfOWmZqaaloqGi"
    "r6+wsK+ur7GwrrOvmWo2HDZrcDsfHBwgKjxcdEshHB0cKExsZ1ZjhqGqoZWJe4Sgr66vrq6ql5Kjra2vsKBvRmp6Qh4cHiNF"
    "cI6mpV4hGx4dHCxjmJ+XkoVzXk4/MFGUr62urq6fX0V5j3+PoZSFho9bJBwdHCdNcpizplwjHR0dHR84f5BWOS4mIx8cIE2U"
    "rq2urq+XRS1waDZhiE5Iin81HR0cHB8oPH2up1wiHBwbHhwiVXg3HSUiHx4lSXuira6urrCOPzJmUilgfzMzhGMmHR0cHB0c"
    "Lnewp10iGxwaHB0cOndxYFIxISM5Wm6JrK2ur66BNSM9MyZMWipBhVAfHRwbHR8dL3ewp10iGxwaGx4cLXqbdEgmHiEnKy9b"
    "rKysrKZ2NiEiHRwjJB1RhUMcHRwcGx8eLnaupVwjHBwbGx0eJWiDQRsZHyAlKjVjrKysq6iPc2VXS0IzJilhhT4dHx0cHB8e"
    "L3eupVwiGxscHR0dI2B3MyM3RlVoeoibrK2trKupqqedlo+Bc2yGjUIfHx0cHR8eLniupFsiHB0dHR8eJ2qTc3eKlaCnq6+w"
    "rKysrKurra2qqqqmpaOmmE4iHx8dHR8eMHivpVsjHh4dHiAhL3asqayusK+urq2traytrKuqqqmmqKimqqmsoWApHh8cHSEf"
    "L3ewplsiHh8dHyEhPYiwsbGwrq2tra2sra2trKqpp6ampqamqaipp3o3Hh8eHR8dLXavpVohHR8fICAmVJuyr6+tra2ura2s"
    "rK6tq6mnp6empqeoqKioqpRXJh0gHx4nRISwqG02Ix4gISE4eqyyr6+vrq6vrq6trK2tq6qop6enp6iop6imqaeAQSIeISlO"
    "epypppBrPiYhIC5hnbOwr7Cvr6+vrq2trKysq6yrqKioqKinp6inqK2hbzohHSVDXGFeYGFVNiEfK1ORs7OvsLCwsLCura2t"
    "ra2srK2sqamop6enqamqqKqsmm9CJhsgJCQjIyYlHx8wVoqutLCxs7GwsbCurq2ur62rrKyrqqmpqKioqaqqqqmrrKB8UzIj"
    "Hh0bGxseKEBokq6zr6+xsrCxsbCvrq6trqyrrKupqqqqqqmrq6yqq6uqrK2nlHddSDw0NT5QaIajsrSwr7CwsK+wsLGwr62s"
    "q6qqq6qpq6ysrKysra6tra2trq2uramhmI2Fho+bpa2zsrCvsLCvr6+vr7CwrqyrqKmqq6qpq62trK2sra6vra2trKqqra+x"
    "sK6sra6urq6urq6vr6+vr6+ur6+vr6yrqKmqq6usrK2rqqqrrK6vrKuqq6qpqq2vsLCwsLCura2trq6vr66vrq+vr66ura2t"
)

_CACHE_LOCK = threading.RLock()
_RESAMPLE_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_STAMP_PLAN_CACHE: list[dict[str, Any]] | None = None
_GAUSS_KERNEL_CACHE: dict[float, tuple[int, np.ndarray]] = {}
_DFT_TABLE_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _js_round(x: float) -> int:
    """Half-up rounding matching JavaScript `Math.round(x)` for non-negative inputs."""
    return int(math.floor(x + 0.5))


def _round4(x: float) -> float:
    r = round(float(x), 4)
    return 0.0 if r == 0.0 else r


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _skipped_result() -> dict[str, Any]:
    return {
        "checked": False,
        "firstEdition": False,
        "editionStampScore": 0.0,
        "editionStampRegion": None,
        "ecardReading": None,
        "ecardReverseScore": 0.0,
        "ecardBottom": 0.0,
        "ecardLeft": 0.0,
    }


def _select_best_source(crop: Any) -> Any:
    """Prefer attached hi-res `crop.info['ocr_crop']` when available and at least as wide."""
    if crop is None:
        return None
    info = getattr(crop, "info", None)
    if isinstance(info, dict):
        ocr_crop = info.get("ocr_crop")
        if ocr_crop is not None:
            src_w = crop.size[0] if isinstance(crop, Image.Image) else (
                crop.shape[1] if isinstance(crop, np.ndarray) and crop.ndim >= 2 else 0
            )
            ocr_w = ocr_crop.size[0] if isinstance(ocr_crop, Image.Image) else (
                ocr_crop.shape[1] if isinstance(ocr_crop, np.ndarray) and ocr_crop.ndim >= 2 else 0
            )
            if ocr_w >= src_w and ocr_w > 0:
                return ocr_crop
    return crop


def _to_gray_float32(src: Any) -> np.ndarray:
    """Convert PIL Image or numpy array to contiguous 2D float32 BT.601 grayscale [0, 255]."""
    if isinstance(src, Image.Image):
        if src.mode == "L":
            return np.asarray(src, dtype=np.float32)
        rgb = np.asarray(src.convert("RGB"), dtype=np.float32)
        return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    arr = np.asarray(src)
    if arr.ndim == 2:
        return arr.astype(np.float32, copy=False)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        f = arr.astype(np.float32, copy=False)
        return (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]).astype(np.float32)
    raise ValueError(f"Unsupported image shape for marks detection: {arr.shape}")


def _build_resample_taps(src_n: int, dst_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact separable continuous area downsampler / centered bilinear upsampler."""
    key = (src_n, dst_n)
    with _CACHE_LOCK:
        cached = _RESAMPLE_CACHE.get(key)
        if cached is not None:
            return cached

    starts = np.empty(dst_n, dtype=np.int32)
    counts = np.empty(dst_n, dtype=np.int32)
    weights_list: list[float] = []

    if src_n == dst_n:
        for i in range(dst_n):
            starts[i] = i
            counts[i] = 1
            weights_list.append(1.0)
    elif src_n > dst_n:
        scale = src_n / float(dst_n)
        for i in range(dst_n):
            f0 = i * scale
            f1 = (i + 1) * scale
            j0 = int(math.floor(f0))
            j1 = min(src_n - 1, int(math.ceil(f1)) - 1)
            starts[i] = j0
            local_w: list[float] = []
            total = 0.0
            for j in range(j0, j1 + 1):
                ov = min(f1, float(j + 1)) - max(f0, float(j))
                w = ov if ov > 0.0 else 0.0
                local_w.append(w)
                total += w
            counts[i] = len(local_w)
            inv = (1.0 / total) if total > 0.0 else 0.0
            weights_list.extend(w * inv for w in local_w)
    else:
        scale = src_n / float(dst_n)
        for i in range(dst_n):
            pos = (i + 0.5) * scale - 0.5
            if pos < 0.0:
                pos = 0.0
            elif pos > float(src_n - 1):
                pos = float(src_n - 1)
            j0 = int(math.floor(pos))
            j1 = min(src_n - 1, j0 + 1)
            frac = pos - j0
            if j0 == j1:
                starts[i] = j0
                counts[i] = 1
                weights_list.append(1.0)
            else:
                starts[i] = j0
                counts[i] = 2
                weights_list.append(1.0 - frac)
                weights_list.append(frac)

    taps = (starts, counts, np.asarray(weights_list, dtype=np.float64))
    with _CACHE_LOCK:
        if len(_RESAMPLE_CACHE) > 256:
            _RESAMPLE_CACHE.clear()
        _RESAMPLE_CACHE[key] = taps
    return taps


def _apply_resample_2d(src: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """Separable horizontal-then-vertical deterministic float64 resampling."""
    src_h, src_w = src.shape
    if src_w == dst_w and src_h == dst_h:
        return src.astype(np.float64, copy=False)

    sx_starts, sx_counts, sx_weights = _build_resample_taps(src_w, dst_w)
    sy_starts, sy_counts, sy_weights = _build_resample_taps(src_h, dst_h)

    src_f = src.astype(np.float64, copy=False)
    if src_w != dst_w:
        tmp = np.zeros((src_h, dst_w), dtype=np.float64)
        max_tx = int(sx_counts.max())
        padded_w = np.zeros((dst_w, max_tx), dtype=np.float64)
        padded_idx = np.zeros((dst_w, max_tx), dtype=np.int32)
        pos = 0
        for i in range(dst_w):
            c = int(sx_counts[i])
            s = int(sx_starts[i])
            padded_w[i, :c] = sx_weights[pos : pos + c]
            padded_idx[i, :c] = np.arange(s, s + c, dtype=np.int32)
            pos += c
        for t in range(max_tx):
            tmp += src_f[:, padded_idx[:, t]] * padded_w[:, t]
    else:
        tmp = src_f

    if src_h != dst_h:
        out = np.zeros((dst_h, dst_w), dtype=np.float64)
        max_ty = int(sy_counts.max())
        padded_w = np.zeros((dst_h, max_ty), dtype=np.float64)
        padded_idx = np.zeros((dst_h, max_ty), dtype=np.int32)
        pos = 0
        for i in range(dst_h):
            c = int(sy_counts[i])
            s = int(sy_starts[i])
            padded_w[i, :c] = sy_weights[pos : pos + c]
            padded_idx[i, :c] = np.arange(s, s + c, dtype=np.int32)
            pos += c
        for t in range(max_ty):
            out += tmp[padded_idx[:, t], :] * padded_w[:, t][:, None]
    else:
        out = tmp

    return out


def _resize_nearest(src: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """Nearest-neighbor resize matching OpenCV `INTER_NEAREST` index mapping."""
    src_h, src_w = src.shape
    ys = np.minimum(src_h - 1, np.floor(np.arange(dst_h, dtype=np.float64) * src_h / dst_h).astype(np.int32))
    xs = np.minimum(src_w - 1, np.floor(np.arange(dst_w, dtype=np.float64) * src_w / dst_w).astype(np.int32))
    return src[ys[:, None], xs[None, :]]


def _dilate_ones(binary: np.ndarray, ksize: int) -> np.ndarray:
    """Binary morphological dilation with a square `ksize x ksize` ones kernel (zero-padded)."""
    r = ksize // 2
    h, w = binary.shape
    padded = np.zeros((h + 2 * r, w + 2 * r), dtype=np.uint8)
    padded[r : r + h, r : r + w] = binary
    out = np.zeros((h, w), dtype=np.uint8)
    for dy in range(ksize):
        for dx in range(ksize):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def _get_stamp_plans() -> list[dict[str, Any]]:
    """Decode embedded template and precompute per-region FFT plans once."""
    global _STAMP_PLAN_CACHE
    with _CACHE_LOCK:
        if _STAMP_PLAN_CACHE is not None:
            return _STAMP_PLAN_CACHE

        raw = base64.b64decode(_EDITION_STAMP_B64)
        if len(raw) != TPL_W * TPL_H:
            raise ValueError(f"Embedded edition stamp template size mismatch: {len(raw)}")
        tpl = np.frombuffer(raw, dtype=np.uint8).reshape((TPL_H, TPL_W)).astype(np.float64)
        dark = (tpl < MASK_DARK).astype(np.uint8)
        mask = _dilate_ones(dark, MASK_GROW).astype(np.float64)

        plans: list[dict[str, Any]] = []
        for name, x0, x1, y0, y1, scales in STAMP_REGIONS:
            rh = y1 - y0
            rw = x1 - x0
            fy = _next_pow2(rh)
            fx = _next_pow2(rw)
            entries: list[dict[str, Any]] = []
            for s in scales:
                tw = _js_round(TPL_W * s)
                th = _js_round(TPL_H * s)
                t = _apply_resample_2d(tpl, tw, th)
                m = _resize_nearest(mask, tw, th)
                mask_sum = float(m.sum())
                if mask_sum <= 0.0:
                    continue
                t_mean = float((m * t).sum()) / mask_sum
                t_prime = m * (t - t_mean)
                t_energy = float((t_prime * t_prime).sum())
                if t_energy <= 1e-12:
                    continue

                k_tm = np.zeros((fy, fx), dtype=np.complex128)
                k_tm[:th, :tw] = t_prime + 1j * m
                k_m = np.zeros((fy, fx), dtype=np.float64)
                k_m[:th, :tw] = m
                entries.append(
                    {
                        "scale": float(s),
                        "tw": tw,
                        "th": th,
                        "mask_sum": mask_sum,
                        "t_energy": t_energy,
                        "fk_tm_conj": np.conj(np.fft.fft2(k_tm)),
                        "fk_m_conj": np.conj(np.fft.fft2(k_m)),
                    }
                )
            plans.append(
                {
                    "name": name,
                    "x0": x0,
                    "x1": x1,
                    "y0": y0,
                    "y1": y1,
                    "rh": rh,
                    "rw": rw,
                    "fy": fy,
                    "fx": fx,
                    "entries": entries,
                }
            )

        _STAMP_PLAN_CACHE = plans
        return plans


def _frame_to_600x825(crop: Any) -> np.ndarray:
    best_src = _select_best_source(crop)
    if best_src is None:
        raise ValueError("Cannot run marks detection on None image")
    gray = _to_gray_float32(best_src)
    return _apply_resample_2d(gray, FRAME_W, FRAME_H)


def _edition_stamp_from_frame(frame: np.ndarray) -> dict[str, Any]:
    plans = _get_stamp_plans()
    best_score = -1.0
    best_region: str | None = None
    best_x = 0
    best_y = 0
    best_scale = 1.0

    for plan in plans:
        region = frame[plan["y0"] : plan["y1"], plan["x0"] : plan["x1"]]
        rh = plan["rh"]
        rw = plan["rw"]
        fy = plan["fy"]
        fx = plan["fx"]

        pad_i = np.zeros((fy, fx), dtype=np.float64)
        pad_i[:rh, :rw] = region
        fi = np.fft.fft2(pad_i)

        pad_i2 = np.zeros((fy, fx), dtype=np.float64)
        pad_i2[:rh, :rw] = region * region
        fi2 = np.fft.fft2(pad_i2)

        for entry in plan["entries"]:
            tw = entry["tw"]
            th = entry["th"]
            vh = rh - th + 1
            vw = rw - tw + 1
            if vh <= 0 or vw <= 0:
                continue

            mask_sum = entry["mask_sum"]
            t_energy = entry["t_energy"]

            # corr(I, T' + iM) = sum(I*T') - i*sum(I*M)
            r_tm = np.fft.ifft2(fi * entry["fk_tm_conj"])[:vh, :vw]
            num = r_tm.real
            sum_mi = -r_tm.imag
            sum_mi2 = np.fft.ifft2(fi2 * entry["fk_m_conj"])[:vh, :vw].real

            var_i = sum_mi2 - (sum_mi * sum_mi) / mask_sum
            var_floor = np.maximum(1e-4, 1e-9 * sum_mi2)
            valid = (var_i > var_floor) & np.isfinite(num) & np.isfinite(var_i)

            scores = np.full((vh, vw), -1.0, dtype=np.float64)
            if np.any(valid):
                denom = np.sqrt(t_energy * var_i[valid])
                vals = np.clip(num[valid] / denom, -1.0, 1.0)
                scores[valid] = vals

            flat_idx = int(np.argmax(scores))
            ly, lx = divmod(flat_idx, vw)
            v = float(scores[ly, lx])
            if v > best_score:
                best_score = v
                best_region = plan["name"]
                best_x = plan["x0"] + lx
                best_y = plan["y0"] + ly
                best_scale = entry["scale"]

    score_r = _round4(best_score)
    return {
        "firstEdition": bool(score_r >= STAMP_THRESHOLD),
        "score": score_r,
        "region": best_region,
        "x": int(best_x),
        "y": int(best_y),
        "scale": float(best_scale),
    }


def _get_gaussian_kernel(sigma: float) -> tuple[int, np.ndarray]:
    """1D Gaussian kernel matching OpenCV CV_32F auto radius `ceil(4 * sigma)`."""
    with _CACHE_LOCK:
        cached = _GAUSS_KERNEL_CACHE.get(sigma)
        if cached is not None:
            return cached
    radius = int(math.ceil(4.0 * sigma))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / sigma) ** 2)
    k /= k.sum()
    val = (radius, k)
    with _CACHE_LOCK:
        _GAUSS_KERNEL_CACHE[sigma] = val
    return val


def _reflect101_indices(length: int, radius: int) -> np.ndarray:
    """BORDER_REFLECT_101 indices for a 1D slice of length `length` padded by `radius`."""
    if length <= 1:
        return np.zeros(length + 2 * radius, dtype=np.int32)
    period = 2 * (length - 1)
    idx = np.mod(np.arange(-radius, length + radius, dtype=np.int64), period)
    idx = np.where(idx >= length, period - idx, idx)
    return idx.astype(np.int32)


def _blur_axis1(arr: np.ndarray, sigma: float) -> np.ndarray:
    radius, kernel = _get_gaussian_kernel(sigma)
    idx = _reflect101_indices(arr.shape[1], radius)
    padded = arr[:, idx]
    klen = kernel.shape[0]
    out = np.zeros_like(arr, dtype=np.float64)
    for t in range(klen):
        out += padded[:, t : t + arr.shape[1]] * kernel[t]
    return out


def _blur_axis0(arr: np.ndarray, sigma: float) -> np.ndarray:
    radius, kernel = _get_gaussian_kernel(sigma)
    idx = _reflect101_indices(arr.shape[0], radius)
    padded = arr[idx, :]
    klen = kernel.shape[0]
    out = np.zeros_like(arr, dtype=np.float64)
    for t in range(klen):
        out += padded[t : t + arr.shape[0], :] * kernel[t]
    return out


def _get_dft_table(length: int) -> tuple[np.ndarray, np.ndarray]:
    """Precomputed cos/sin matrices for DFT bins whose period lies in [12, 28]."""
    with _CACHE_LOCK:
        cached = _DFT_TABLE_CACHE.get(length)
        if cached is not None:
            return cached
    p_lo, p_hi = ECARD_PERIODS
    k_max = length // 2
    ks = [k for k in range(1, k_max + 1) if p_lo <= (length / float(k)) <= p_hi]
    n = np.arange(length, dtype=np.float64)[None, :]
    k_arr = np.asarray(ks, dtype=np.float64)[:, None]
    ang = (-2.0 * math.pi / float(length)) * (k_arr * n)
    table = (np.cos(ang), np.sin(ang))
    with _CACHE_LOCK:
        _DFT_TABLE_CACHE[length] = table
    return table


def _band_strength(diff_band: np.ndarray, axis: int) -> float:
    spread = float(diff_band.std(ddof=0))
    if spread < 1e-3:
        return 0.0
    p = diff_band.mean(axis=axis)
    p = p - p.mean()
    cos_m, sin_m = _get_dft_table(p.shape[0])
    re = cos_m @ p
    im = sin_m @ p
    power_sum = float(np.sum(re * re + im * im))
    bp_std = math.sqrt(2.0 * power_sum) / float(p.shape[0])
    return bp_std / spread


def ecard_reading(result: dict[str, Any]) -> str | None:
    """Turn an e-Card reverse-holo result dict into 'bars', 'dot_code', or None."""
    bottom = float(result.get("bottom", result.get("ecardBottom", 0.0)))
    left = float(result.get("left", result.get("ecardLeft", 0.0)))
    score = float(result.get("score", result.get("ecardReverseScore", 0.0)))
    if bottom >= BARS_BOTTOM and left >= BARS_LEFT:
        return "bars"
    if score <= STANDARD_THRESHOLD:
        return "dot_code"
    return None


def _ecard_reverse_from_frame(frame: np.ndarray) -> dict[str, Any]:
    # Exact separable pre-pass optimization: horizontal blur along fixed x=[260:540]
    # does not depend on sliding y; vertical blur along fixed y=[80:720] does not
    # depend on sliding x. Per-band short-axis blur still uses that band's own
    # BORDER_REFLECT_101 boundaries, matching per-band GaussianBlur identically.
    x0, x1, ya, yb, h = ECARD_BOTTOM
    b_strip = frame[ya:yb, x0:x1]
    bx15 = _blur_axis1(b_strip, 1.5)
    bx80 = _blur_axis1(b_strip, 8.0)
    bottom = 0.0
    for y_rel in range(0, (yb - ya) - h + 1, ECARD_SLIDE_STEP):
        diff = _blur_axis0(bx15[y_rel : y_rel + h, :], 1.5) - _blur_axis0(bx80[y_rel : y_rel + h, :], 8.0)
        val = _band_strength(diff, 0)
        if val > bottom:
            bottom = val

    y0, y1, xa, xb, w = ECARD_LEFT
    l_strip = frame[y0:y1, xa:xb]
    ly15 = _blur_axis0(l_strip, 1.5)
    ly80 = _blur_axis0(l_strip, 8.0)
    left = 0.0
    for x_rel in range(0, (xb - xa) - w + 1, ECARD_SLIDE_STEP):
        diff = _blur_axis1(ly15[:, x_rel : x_rel + w], 1.5) - _blur_axis1(ly80[:, x_rel : x_rel + w], 8.0)
        val = _band_strength(diff, 1)
        if val > left:
            left = val

    bottom_r = _round4(bottom)
    left_r = _round4(left)
    score_r = _round4((bottom + left) / 2.0)
    out = {"score": score_r, "bottom": bottom_r, "left": left_r}
    out["reading"] = ecard_reading(out)
    return out


def detect_edition_stamp(crop: Any) -> dict[str, Any]:
    """Detect WOTC 1st Edition stamp on a straightened card crop (PIL or ndarray)."""
    frame = _frame_to_600x825(crop)
    return _edition_stamp_from_frame(frame)


def detect_ecard_reverse(crop: Any) -> dict[str, Any]:
    """Detect e-Card reverse-holo bars vs dot-code strips on a straightened card crop."""
    frame = _frame_to_600x825(crop)
    return _ecard_reverse_from_frame(frame)


def detect_card_marks(crop: Any, card_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Smart set-gated vintage marks check matching `docs/js/card-marks.js` verbatim."""
    set_id = ""
    if isinstance(card_meta, dict):
        raw_sid = card_meta.get("setId")
        if not raw_sid:
            raw_sid = card_meta.get("set_id")
        if isinstance(raw_sid, str):
            set_id = raw_sid.strip().lower()

    check_edition = set_id in _EDITION_SET_LOOKUP
    check_ecard = set_id in _ECARD_SET_LOOKUP
    if not check_edition and not check_ecard:
        return _skipped_result()

    frame = _frame_to_600x825(crop)
    result = _skipped_result()
    result["checked"] = True

    if check_edition:
        st = _edition_stamp_from_frame(frame)
        result["firstEdition"] = st["firstEdition"]
        result["editionStampScore"] = st["score"]
        result["editionStampRegion"] = st["region"]

    if check_ecard:
        ec = _ecard_reverse_from_frame(frame)
        result["ecardReading"] = ec["reading"]
        result["ecardReverseScore"] = ec["score"]
        result["ecardBottom"] = ec["bottom"]
        result["ecardLeft"] = ec["left"]

    return result
