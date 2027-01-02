"""Builds the PokéVault app icon (an original crystal creature whose ears make a V) in docs/assets:
icon.svg, icon-512.png, icon-192.png, apple-touch-icon.png and icon-maskable-512.png.

Needs: pip install pillow playwright (uses installed Edge or Chrome, or Playwright's Chromium).

    python tools/build_icon.py

tools/build_brand.py imports calm() from here so the wordmark and card-back logo share these colours.
"""
import io
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets"
INK = "#0d1030"
STOPS = [(0, "#35e3cf"), (0.36, "#4db4ff"), (0.72, "#9a86ff"), (1, "#e58be6")]


def rgb(s):
    return tuple(int(s[i : i + 2], 16) for i in (1, 3, 5))


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def prism(t):
    """Prism ramp, left to right: mint, blue, violet, pink."""
    t = max(0, min(1, t))
    for (a, c), (b, d) in zip(STOPS, STOPS[1:]):
        if t <= b:
            return mix(rgb(c), rgb(d), (t - a) / (b - a))


def shade(c, k):
    return "#%02x%02x%02x" % (mix(c, (255, 255, 255), k) if k > 0 else mix(c, (14, 12, 44), -k))


def line(pts):
    return "M" + "L".join(f"{x:g},{y:g}" for x, y in pts) + "Z"


def mirror(pts):
    return [(512 - x, y) for x, y in pts]


def facet(pts, k):
    cx, cy = (sum(p[i] for p in pts) / len(pts) for i in (0, 1))
    c = shade(prism((cx - 70) / 372 * 0.9 + (cy - 256) / 2600 + 0.04), k)
    return f'<path d="{line(pts)}" fill="{c}" stroke="{c}" stroke-linejoin="round"/>'


def creature():
    tip, ear_out, ear_in, ear_mid = (84, 74), (104, 262), (206, 214), (150, 228)
    brow, cheek, jaw, chin, nose, eye = (256, 250), (122, 330), (190, 408), (256, 446), (256, 372), (196, 300)
    left = [
        ([tip, ear_mid, ear_out], -0.10), ([tip, ear_in, ear_mid], 0.38),
        ([ear_out, ear_mid, eye], 0.10), ([ear_mid, ear_in, eye], 0.26), ([ear_in, brow, eye], 0.50),
        ([ear_out, eye, cheek], -0.16), ([cheek, eye, jaw], -0.02), ([eye, nose, jaw], 0.18),
        ([eye, brow, nose], 0.34), ([jaw, nose, chin], -0.26),
    ]
    s = "".join(facet(p, k) for p, k in left) + "".join(facet(mirror(p), k - 0.10) for p, k in left)
    socket = [(146, 290), (176, 276), (214, 300), (222, 328), (186, 336), (158, 320)]
    for pts, x in ((socket, 194), (mirror(socket), 326)):
        s += f'<path d="{line(pts)}" fill="{INK}" stroke="{INK}" stroke-width="10" stroke-linejoin="round"/>'
        s += f'<circle cx="{x}" cy="299" r="11" fill="#fff"/><circle cx="{x - 18}" cy="317" r="5" fill="#8fd0ff"/>'
    s += f'<path d="M244,370L268,370L256,384Z" fill="{INK}" stroke="{INK}" stroke-width="5" stroke-linejoin="round"/>'
    x, y, r, q = 256, 128, 34, 4.4  # four-point sparkle
    star = [(x, y - r), (x + q, y - q), (x + r, y), (x + q, y + q), (x, y + r), (x - q, y + q), (x - r, y), (x - q, y - q)]
    return s + f'<path d="{line(star)}" fill="#fff"/>'


def icon(scale=1.0):
    bg = (
        '<defs><radialGradient id="g" cx=".5" cy=".42" r=".72"><stop stop-color="#26306a"/><stop offset=".5" stop-color="#141a38"/>'
        '<stop offset="1" stop-color="#0b0e14"/></radialGradient><radialGradient id="h"><stop stop-color="#6f8cff" stop-opacity=".42"/>'
        '<stop offset="1" stop-color="#6f8cff" stop-opacity="0"/></radialGradient></defs>'
        '<rect width="512" height="512" fill="url(#g)"/><ellipse cx="256" cy="262" rx="236" ry="220" fill="url(#h)"/>'
    )
    art = creature() if scale == 1 else f'<g transform="translate(256 256) scale({scale}) translate(-256 -262)">{creature()}</g>'
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" role="img" aria-label="PokéVault">{bg}{art}</svg>\n'


def calm(svg):
    """Recolours build_brand.py's random facets with the Prism ramp. Shapes stay the same."""
    x0, y0, w, h = (float(v) for v in re.search(r'viewBox="([^"]+)"', svg)[1].split())

    def one(m):
        d, fill = m[1], m[2].lower()
        if fill in ("#ffffff", "#fff", "#120a24", "#2b1a66"):  # outline, shine and shadow
            return m[0]
        pts = [tuple(map(float, q.split(","))) for q in re.findall(r"-?[\d.]+,-?[\d.]+", d)]
        cx, cy = (sum(p[i] for p in pts) / len(pts) for i in (0, 1))
        light = (max(rgb(fill)) + min(rgb(fill))) / 510
        k = (light - 0.68) * 0.9 + (0.45 - (cy - y0) / h) * 0.22
        return f'd="{d}" fill="{shade(prism((cx - x0) / w), max(-0.22, min(0.42, k)))}"'

    return re.sub(r'd="([^"]+)" fill="(#[0-9a-fA-F]{3,6})"', one, svg)


def launch(p):
    for kw in ({"channel": "msedge"}, {"channel": "chrome"}, {}):
        try:
            return p.chromium.launch(**kw)
        except Exception:
            continue
    raise RuntimeError("No Chromium browser found for the PNG export")


def main():
    from PIL import Image
    from playwright.sync_api import sync_playwright

    (OUT / "icon.svg").write_text(icon(), encoding="utf-8", newline="\n")
    jobs = ((icon(), (("icon-512", 512), ("icon-192", 192), ("apple-touch-icon", 180))), (icon(0.78), (("icon-maskable-512", 512),)))
    with sync_playwright() as p:
        b = launch(p)
        page = b.new_page(viewport={"width": 512, "height": 512}, device_scale_factor=2)
        for svg, files in jobs:
            page.set_content(f"<style>body{{margin:0}}svg{{display:block;width:512px}}</style>{svg}")
            shot = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
            for name, size in files:
                shot.resize((size, size), Image.LANCZOS).quantize(224).save(OUT / f"{name}.png", optimize=True)
        b.close()


if __name__ == "__main__":
    main()
