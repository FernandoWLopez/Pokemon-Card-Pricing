"""Builds docs/assets/card-edges.bin.gz: the border and frame colour of every catalogue card.

Uses only data already in the repo. The stored layout grid (8 x 12 cells, normalised) and the 2 x 2 mean colours
together give back an approximate 8 x 12 colour picture of each card, and the outer cells give the border colour.

Output, rows in the same order as docs/data/cards-meta.json.gz, three planes of `count` values:
  uint8  family  (see FAMILIES)
  uint16 edge    RGB 4-4-4, only for families whose edge varies, else 0
  uint16 body    RGB 4-4-4, the frame behind the text

Run it again whenever cards-meta.json.gz changes:  python tools/build_card_edges.py
"""

import gzip
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data"
FAMILIES = ["yellow", "silver", "blue", "gold", "dark", "full", "other"]
SILVER_SETS = re.compile(r"^(sv|me|30th|A\d|B\d|P-A)")


def load(name, dtype=np.uint8):
    return np.frombuffer(gzip.open(DATA / name).read(), dtype)


def colour_grids(n):
    z = load("spatial-layout-int8.bin.gz", np.int8).reshape(n, -1)[:, :288].astype(float).reshape(n, 12, 8, 3)
    quads = load("phash-index.bin.gz").reshape(n, 28)[:, 16:].reshape(n, 2, 2, 3).astype(float)
    mean = quads.mean((1, 2))
    zq = np.stack([np.stack([z[:, a:b, c:d].mean((1, 2)) for c, d in ((0, 4), (4, 8))], 1) for a, b in ((0, 6), (6, 12))], 1)
    zq -= zq.mean((1, 2), keepdims=True)
    dq = quads - mean[:, None, None, :]
    # The spread per channel was normalised away. Recover it from the quadrants, leaning on the shared value when unclear
    num, den = (zq * dq).sum((1, 2)), (zq**2).sum((1, 2))
    shared = np.clip((num.sum(1) / (den.sum(1) + 1e-6))[:, None], 2.0, 9.0)
    lean = np.median(den) * 0.6
    spread = np.clip((num + lean * shared) / (den + lean), 1.5, 12)
    z = z - z.mean((1, 2), keepdims=True)
    return np.clip(mean[:, None, None, :] + z * spread[:, None, None, :], 0, 255)


def edge_and_body(g):
    """The border is about 9 px of a 245 px wide card, so un-mix it from each outer cell using the cell beside it."""
    n = len(g)
    bx, by = 9 / 30.6, 9 / 28.5
    side = (np.concatenate([g[:, 2:10, 0], g[:, 2:10, 7]], 1) - (1 - bx) * np.concatenate([g[:, 2:10, 1], g[:, 2:10, 6]], 1)) / bx
    share = 1 - (1 - bx) * (1 - by)
    outer = np.stack([g[:, 0, 0], g[:, 0, 7], g[:, 11, 0], g[:, 11, 7]], 1)
    inner = np.stack([g[:, 1, 1], g[:, 1, 6], g[:, 10, 1], g[:, 10, 6]], 1)
    corner = (outer - (1 - share) * inner) / share
    edge = np.clip(np.median(np.concatenate([corner, corner, side], 1), 1), 0, 255)
    return edge, np.clip(np.median(g[:, 7:11, 1:7].reshape(n, -1, 3), 1), 0, 255)


def is_secret(card):
    local, official = str(card[2]), card[5]
    if re.match(r"^(TG|GG|SV|RC|SH)\d", local):
        return True
    num = re.match(r"^\d+$", local)
    return bool(num and official and int(local) > int(official))


def family(card, e, b):
    r, g, bl = e
    lum = 0.3 * r + 0.59 * g + 0.11 * bl
    yellowish = r > bl + 45 and g > bl + 25 and r > 120
    silver_set = bool(SILVER_SETS.match(card[3]))
    if is_secret(card):
        if yellowish and b[0] > b[2] + 35 and b[1] > b[2] + 15 and r >= g:
            return "gold"
        return "full"
    if bl > r + 50 and bl > g + 20 and card[3] in ("bw8", "bw9", "bw10", "bwp"):
        return "blue"
    if silver_set:
        return "silver" if max(e) - min(e) < 70 else "full"
    if yellowish or (r > 95 and g > 90 and bl < max(r, g)):
        return "yellow"
    return "dark" if lum < 55 else "other"


def rgb444(c):
    r, g, b = (np.round(c / 17).astype(np.uint16)[:, i] for i in range(3))
    return r << 8 | g << 4 | b


def main():
    meta = json.load(gzip.open(DATA / "cards-meta.json.gz"))
    edge, body = edge_and_body(colour_grids(len(meta)))
    fam = np.array([FAMILIES.index(family(c, e, b)) for c, e, b in zip(meta, edge, body)], np.uint8)
    varies = np.isin(fam, [FAMILIES.index(f) for f in ("full", "other", "dark", "blue")])
    out = fam.tobytes() + np.where(varies, rgb444(edge), 0).astype("<u2").tobytes() + rgb444(body).astype("<u2").tobytes()
    path = ROOT / "docs" / "assets" / "card-edges.bin.gz"
    path.write_bytes(gzip.compress(out, 9, mtime=0))
    counts = {f: int((fam == i).sum()) for i, f in enumerate(FAMILIES)}
    print(f"{len(meta)} cards, {path.stat().st_size} bytes, {counts}")
    return meta, fam


if __name__ == "__main__":
    main()
