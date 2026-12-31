"""
Mobile (390x844) + Desktop (1440x900) Playwright E2E test suite.
Serves docs/ over localhost via Python http.server and captures screenshots to tests/screenshots/.

Runs via: python -m pytest tests/test_e2e_playwright.py
"""

from __future__ import annotations

import functools
import http.server
import io
import socketserver
import threading
import time
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SCREENSHOTS = ROOT / "tests" / "screenshots"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        return


def _start_static_server(directory: Path):
    handler = functools.partial(_QuietHandler, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    httpd.allow_reuse_address = True
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{port}"


def _make_synthetic_card_photo(path: Path) -> Path:
    """Generates a realistic crisp synthetic card photo on a dark desk background."""
    img = Image.new("RGB", (600, 820), (30, 34, 42))
    draw = ImageDraw.Draw(img)
    # Card outer gold border
    draw.rounded_rectangle((70, 60, 530, 740), radius=26, fill=(238, 196, 48), outline=(255, 240, 150), width=4)
    # Card interior
    draw.rounded_rectangle((96, 86, 504, 714), radius=14, fill=(24, 34, 58))
    # Art window
    draw.rectangle((112, 160, 488, 410), fill=(36, 128, 210), outline=(220, 232, 248), width=4)
    draw.ellipse((240, 210, 360, 330), fill=(250, 224, 96))
    draw.polygon([(112, 410), (220, 290), (310, 370), (390, 280), (488, 410)], fill=(15, 23, 42))
    # Header bar & text block lines
    draw.rectangle((112, 108, 340, 142), fill=(248, 250, 252))
    draw.rectangle((112, 445, 488, 635), fill=(15, 23, 42), outline=(100, 116, 139), width=2)
    draw.rectangle((132, 475, 420, 495), fill=(203, 213, 225))
    draw.rectangle((132, 515, 380, 530), fill=(148, 163, 184))
    draw.rectangle((132, 565, 440, 585), fill=(203, 213, 225))
    draw.rectangle((116, 668, 220, 694), fill=(248, 250, 252))
    img.save(path, format="JPEG", quality=92)
    return path


def _make_photo_data_url() -> str:
    import base64

    buf = io.BytesIO()
    img = Image.new("RGB", (250, 350), (238, 196, 48))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((12, 12, 238, 338), radius=8, fill=(24, 34, 58))
    draw.rectangle((22, 56, 228, 174), fill=(56, 189, 248))
    draw.ellipse((96, 78, 160, 142), fill=(250, 204, 21))
    draw.rectangle((22, 198, 228, 296), fill=(15, 23, 42))
    img.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@pytest.fixture(scope="module")
def docs_server():
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    httpd, base_url = _start_static_server(DOCS)
    yield base_url
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        last_err = None
        for kwargs in (
            {"headless": True, "channel": "msedge"},
            {"headless": True, "channel": "chrome"},
            {"headless": True},
        ):
            try:
                b = p.chromium.launch(**kwargs)
                yield b
                b.close()
                return
            except Exception as err:
                last_err = err
        raise RuntimeError(f"Could not launch Chromium/Edge/Chrome via Playwright: {last_err}")


def _attach_error_collectors(page: Page, base_url: str):
    console_errors: list[str] = []
    page_errors: list[str] = []
    local_404s: list[str] = []

    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "response",
        lambda res: local_404s.append(f"{res.status} {res.url}")
        if res.url.startswith(base_url) and res.status >= 400
        else None,
    )
    return console_errors, page_errors, local_404s


def _assert_no_horizontal_overflow(page: Page, label: str):
    overflow = page.evaluate(
        "() => ({ sw: document.documentElement.scrollWidth, iw: window.innerWidth })"
    )
    assert overflow["sw"] <= overflow["iw"] + 1, (
        f"Horizontal overflow on {label}: scrollWidth={overflow['sw']} > innerWidth={overflow['iw']}"
    )


def _run_condition_lab_interactions(page: Page, screenshot_prefix: str):
    """Drives all 5 tiers, hotspot pins, Front/Back toggle, and Defect Checklist Wizard."""
    # Click all 5 tiers & verify summary updates
    for code in ["NM", "LP", "MP", "HP", "DMG"]:
        page.locator(f'[data-tier-btn="{code}"]').first.click()
        page.wait_for_timeout(120)
        assert page.locator('[data-role="summary-code"]').first.inner_text().strip() == code

    # Switch to Both sides on desktop or verify Front/Back toggle
    page.locator('[data-side-btn="front"]').first.click()
    assert page.locator('[data-role="front-stage"] .cl-card-svg').first.is_visible()
    page.locator('[data-side-btn="back"]').first.click()
    assert page.locator('[data-role="back-stage"] .cl-card-svg').first.is_visible()

    # Tap hotspot pin on back (HP tier has crisp white edge chipping pins)
    page.locator('[data-tier-btn="HP"]').first.click()
    page.locator('[data-side-btn="back"]').first.click()
    page.wait_for_timeout(120)
    back_pin = page.locator('[data-role="back-stage"] .cl-hotspot-pin').first
    back_pin.click()
    page.wait_for_timeout(120)
    assert page.locator('[data-role="loupe-svg-slot"] svg').first.is_visible()
    assert "Tier Boundary" in page.locator('[data-role="callout-boundary"]').first.inner_text()
    # Photo card must stay hidden until a user photo is provided
    assert page.locator('[data-role="photo-card"]').first.is_hidden()

    # Screenshot HP Back + Loupe Callout
    page.locator('[data-role="back-stage"]').first.evaluate("e => e.scrollIntoView({ block: 'center' })")
    page.wait_for_timeout(120)
    page.screenshot(path=str(SCREENSHOTS / f"{screenshot_prefix}-condition-hp-back.png"), full_page=False)
    page.locator('[data-role="callout"]').first.evaluate("e => e.scrollIntoView({ block: 'center' })")
    page.wait_for_timeout(120)
    page.screenshot(path=str(SCREENSHOTS / f"{screenshot_prefix}-condition-loupe.png"), full_page=False)

    # Switch to DMG Both/Front for dramatic visual defect check
    page.locator('[data-tier-btn="DMG"]').first.click()
    if page.viewport_size["width"] >= 900:
        page.locator('[data-side-btn="both"]').first.click()
    else:
        page.locator('[data-side-btn="front"]').first.click()
    page.locator('[data-role="specimens-grid"]').first.evaluate("e => e.scrollIntoView({ block: 'center' })")
    page.wait_for_timeout(150)
    page.screenshot(path=str(SCREENSHOTS / f"{screenshot_prefix}-condition-dmg.png"), full_page=False)

    # Defect Checklist Wizard verification
    page.locator('[data-role="wizard-reset"]').first.click()
    assert page.locator('[data-role="rec-code"]').first.inner_text().strip() == "NM"

    # Stacking rule: 3 LP defects -> MP
    for item_id in ["w-ticks-3-plus", "w-edge-silver-lt", "w-holo-faint"]:
        page.locator(f'[data-check-input="{item_id}"]').first.check()
    assert page.locator('[data-role="rec-code"]').first.inner_text().strip() == "MP"

    # Micro-crease alone -> MP
    page.locator('[data-role="wizard-reset"]').first.click()
    page.locator('[data-check-input="w-micro-crease"]').first.check()
    assert page.locator('[data-role="rec-code"]').first.inner_text().strip() == "MP"

    # Visible crease breaking fibers -> HP
    page.locator('[data-check-input="w-crease-vis"]').first.check()
    assert page.locator('[data-role="rec-code"]').first.inner_text().strip() == "HP"

    # Water damage -> DMG
    page.locator('[data-check-input="w-water"]').first.check()
    assert page.locator('[data-role="rec-code"]').first.inner_text().strip() == "DMG"

    # Apply recommended DMG button updates active tier
    page.locator('[data-role="apply-recommended"]').first.click()
    assert page.locator('[data-role="summary-code"]').first.inner_text().strip() == "DMG"


# ---------------------------------------------------------------------------
# 1. Standalone Condition Lab & Comparator Modal Tests (always runnable!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("viewport,label", [
    ({"width": 390, "height": 844}, "mobile"),
    ({"width": 1440, "height": 900}, "desktop"),
])
def test_condition_lab_standalone_and_modal(docs_server: str, browser, viewport: dict, label: str):
    """Mounts docs/js/condition-guide.js directly on a clean dark host page."""
    ctx = browser.new_context(viewport=viewport)
    page = ctx.new_page()
    console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)

    # Intercept a synthetic harness URL so ES module imports resolve cleanly over docs_server
    harness_html = """<!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width,initial-scale=1" />
      <title>Condition Lab Harness</title>
      <link rel="stylesheet" href="/css/condition-lab.css" />
      <style>
        :root {
          --bg-base: #090d16; --bg-surface: #111827; --bg-elevated: #1a2335;
          --border-subtle: rgba(148,163,184,0.16); --text-primary: #f8fafc;
          --text-secondary: #94a3b8; --accent: #10b981; --accent-hover: #059669;
          --amber: #f59e0b; --danger: #ef4444; --radius: 14px;
        }
        body { margin: 0; padding: 14px; background: var(--bg-base); color: var(--text-primary); }
      </style>
    </head>
    <body>
      <div id="lab-root"></div>
      <script type="module">
        import { renderConditionLab, openConditionComparator } from '/js/condition-guide.js';
        window.__appliedTier = null;
        window.__modalSelected = null;
        window.__lab = renderConditionLab(document.getElementById('lab-root'), {
          initialTier: 'NM',
          onApplyTier: (code) => { window.__appliedTier = code; }
        });
        window.__openComp = (photoUrl) => openConditionComparator({
          userPhotoDataUrl: photoUrl,
          cardName: 'Zekrom-EX (BW38)',
          currentTier: 'LP',
          onSelect: (code) => { window.__modalSelected = code; }
        });
      </script>
    </body>
    </html>"""

    page.route(f"{docs_server}/__harness_condition.html", lambda route: route.fulfill(
        status=200, content_type="text/html; charset=utf-8", body=harness_html
    ))
    page.goto(f"{docs_server}/__harness_condition.html", wait_until="networkidle")
    page.wait_for_selector('[data-tier-btn="NM"]')

    _assert_no_horizontal_overflow(page, f"standalone-{label}")
    page.screenshot(path=str(SCREENSHOTS / f"{label}-condition-nm.png"), full_page=False)

    _run_condition_lab_interactions(page, label)
    _assert_no_horizontal_overflow(page, f"standalone-after-{label}")

    # Test openConditionComparator modal with photo zoom + tier apply
    data_url = _make_photo_data_url()
    page.evaluate("(u) => window.__openComp(u)", data_url)
    page.wait_for_selector(".cl-modal-backdrop")
    page.wait_for_selector('.cl-modal-backdrop [data-role="photo-img"]')

    # Slide zoom to 3x
    page.locator('.cl-modal-backdrop [data-zoom-preset="3"]').click()
    assert page.locator('.cl-modal-backdrop [data-role="zoom-readout"]').inner_text().strip() == "3.0×"

    # Toggle reticle ring
    page.locator('.cl-modal-backdrop [data-role="toggle-reticle"]').click()
    assert page.locator('.cl-modal-backdrop [data-role="photo-viewport"].show-reticle').count() == 1

    # Step tier LP -> MP and screenshot modal
    page.locator('.cl-modal-backdrop [data-role="next-tier"]').click()
    page.wait_for_timeout(120)
    page.screenshot(path=str(SCREENSHOTS / f"{label}-comparator-modal.png"), full_page=False)

    # Apply MP & verify callback
    page.locator(".cl-modal-backdrop [data-modal-apply]").click()
    page.wait_for_timeout(100)
    assert page.evaluate("() => window.__modalSelected") == "MP"
    assert page.locator(".cl-modal-backdrop").count() == 0

    assert not console_errors, f"Console errors ({label}): {console_errors}"
    assert not page_errors, f"Page errors ({label}): {page_errors}"
    assert not local_404s, f"Local 404s ({label}): {local_404s}"
    ctx.close()


# ---------------------------------------------------------------------------
# 2. Full PWA E2E Suite (Mobile 390x844 + Desktop 1440x900)
# ---------------------------------------------------------------------------

def _click_tab(page: Page, tab_id: str) -> bool:
    """Clicks a visible navigation tab matching data-tab exact id."""
    loc = page.locator(f'button[data-tab="{tab_id}"]')
    for i in range(loc.count()):
        el = loc.nth(i)
        if el.is_visible():
            el.click()
            page.wait_for_timeout(220)
            return True
    return False


def test_ocr_parser_vectors_in_browser(docs_server: str, browser):
    """Validates docs/js/ocr-parser.js directly in real Chrome (no Node required)."""
    if not (DOCS / "js" / "ocr-parser.js").is_file():
        pytest.skip("docs/js/ocr-parser.js not present")

    ctx = browser.new_context(viewport={"width": 800, "height": 600})
    page = ctx.new_page()
    harness = """<!doctype html><meta charset="utf-8"><script type="module">
      import * as ocr from '/js/ocr-parser.js';
      window.__ocrExports = Object.keys(ocr);
      window.__ocrMod = ocr;
    </script>"""
    page.route(f"{docs_server}/__harness_ocr.html", lambda r: r.fulfill(
        status=200, content_type="text/html; charset=utf-8", body=harness
    ))
    page.goto(f"{docs_server}/__harness_ocr.html", wait_until="networkidle")
    page.wait_for_function("() => Boolean(window.__ocrMod)")

    cases = [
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
    res = page.evaluate(
        """(inputs) => {
          const m = window.__ocrMod;
          const fn = m.normalizeSerial || m.parseSerial || m.extractSerial || Object.values(m).find(v => typeof v === 'function' && /serial/i.test(v.name));
          if (!fn) return { error: 'no_fn', exports: window.__ocrExports };
          return {
            fnName: fn.name,
            exports: window.__ocrExports,
            outputs: inputs.map(x => {
              const out = fn(x);
              if (typeof out === 'string') return out;
              return out?.normalizedSerial ?? out?.serial ?? out?.normalized ?? JSON.stringify(out);
            })
          };
        }""",
        [raw for raw, _ in cases],
    )
    ctx.close()
    assert "error" not in res, f"No serial parser found in ocr-parser.js: {res}"
    mismatches = []
    for (raw, expected), actual in zip(cases, res["outputs"]):
        a_norm = str(actual).replace(" ", "").upper()
        e_norm = expected.replace(" ", "").upper()
        if a_norm != e_norm and a_norm.lstrip("0") != e_norm.lstrip("0"):
            mismatches.append((raw, expected, actual))
    assert not mismatches, f"ocr-parser.{res['fnName']} mismatches: {mismatches} (exports: {res['exports']})"


def test_browser_wasm_dinov2_mew_ex_parity(docs_server: str, browser):
    """Regression guard against broken WebGPU q8 embeddings: rw_leo_03.jpg must resolve sv03.5-205 (Mew ex) #1 on WASM."""
    import base64

    photo_path = ROOT / "benchmarks" / "raw_photos" / "rw_leo_03.jpg"
    if not photo_path.is_file() or not (DOCS / "js" / "scanner-engine.js").is_file():
        pytest.skip("rw_leo_03.jpg or scanner-engine.js not available")

    photo_b64 = base64.b64encode(photo_path.read_bytes()).decode("ascii")
    ctx = browser.new_context(viewport={"width": 1024, "height": 768})
    page = ctx.new_page()
    console_errors: list[str] = []
    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
    page.route(
        f"{docs_server}/__harness_parity.html",
        lambda r: r.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="""<!doctype html><meta charset="utf-8"><script type="module">
              import { initScanner, detectCardsInImage, identifyCard, getScannerStatus } from '/js/scanner-engine.js';
              window.__se = { initScanner, detectCardsInImage, identifyCard, getScannerStatus };
            </script>""",
        ),
    )
    page.goto(f"{docs_server}/__harness_parity.html", wait_until="networkidle")
    res = page.evaluate(
        """async (b64) => {
          await window.__se.initScanner();
          for (let i = 0; i < 80; i++) {
            if (window.__se.getScannerStatus().modelReady) break;
            await new Promise(r => setTimeout(r, 250));
          }
          const bin = atob(b64); const u8 = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
          const bm = await createImageBitmap(new Blob([u8], { type: 'image/jpeg' }), { imageOrientation: 'from-image' });
          const c = document.createElement('canvas'); c.width = bm.width; c.height = bm.height;
          c.getContext('2d').drawImage(bm, 0, 0);
          const crops = await window.__se.detectCardsInImage(c, { maxCards: 1, assumeSingleCard: true });
          const rNoOcr = await window.__se.identifyCard(crops[0].cropCanvas, { topK: 3, useOcr: false });
          const rOcr = await window.__se.identifyCard(crops[0].cropCanvas, { topK: 3, useOcr: true });
          return {
            status: window.__se.getScannerStatus(),
            noOcrTop1: rNoOcr.candidates[0],
            ocrTop3: rOcr.candidates.slice(0, 3),
            ocr: rOcr.ocr
          };
        }""",
        photo_b64,
    )
    ctx.close()
    assert res["status"]["modelBackend"] == "wasm", f"Expected WASM backend, got: {res['status']}"
    assert res["status"].get("hasBlurIndex") is True, f"Expected hasBlurIndex=True, got: {res['status']}"
    assert res["status"].get("hasSpatialIndex") is True, f"Expected hasSpatialIndex=True, got: {res['status']}"
    assert res["status"].get("hasAdapter") is True, f"Expected hasAdapter=True, got: {res['status']}"
    assert res["status"].get("adapterRank") == 256, f"Expected adapterRank=256, got: {res['status']}"
    assert res["status"].get("fusionVersion") == "5.0.0", f"Expected fusionVersion='5.0.0', got: {res['status']}"
    assert res["noOcrTop1"]["id"] == "sv03.5-205", f"No-OCR expected sv03.5-205, got {res['noOcrTop1']}"
    assert res["noOcrTop1"]["signals"]["sharp"] > 0.70, f"Expected sharp cosine > 0.70, got {res['noOcrTop1']}"
    assert res["noOcrTop1"]["signals"]["visual"] > 0.55, f"Expected fused V3 visual score > 0.55, got {res['noOcrTop1']}"
    assert res["noOcrTop1"]["signals"]["zVisual"] > 3.0, f"Expected zVisual > 3.0, got {res['noOcrTop1']}"
    ocr_top3_ids = [c["id"] for c in res["ocrTop3"]]
    assert "sv03.5-205" in ocr_top3_ids, (
        f"Expected sv03.5-205 in OCR Top-3, got {ocr_top3_ids} (ocr={res['ocr']})"
    )
    assert not [e for e in console_errors if "onnxruntime" in e.lower()], f"Unexpected ORT console errors: {console_errors}"


def test_v3_quad_hires_ocr_canvas_and_preview(docs_server: str, browser, tmp_path: Path):
    """Validates V3 quad-detector.js outputs 490x684 _ocrCanvas & previewDataUrl when src >= 260px while keeping cropCanvas at 245x342."""
    import base64

    hi_path = _make_synthetic_card_photo(tmp_path / "synth_card_hi.jpg")
    lo_img = Image.open(hi_path).resize((200, 273), Image.Resampling.BILINEAR)
    lo_buf = io.BytesIO()
    lo_img.save(lo_buf, format="JPEG", quality=90)

    hi_b64 = base64.b64encode(hi_path.read_bytes()).decode("ascii")
    lo_b64 = base64.b64encode(lo_buf.getvalue()).decode("ascii")

    ctx = browser.new_context(viewport={"width": 1024, "height": 768})
    page = ctx.new_page()
    console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
    page.route(
        f"{docs_server}/__harness_v3_quad.html",
        lambda r: r.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="""<!doctype html><meta charset="utf-8"><script type="module">
              import { detectCardsInCanvas, CANONICAL_W, CANONICAL_H } from '/js/quad-detector.js';
              window.__qd = { detectCardsInCanvas, CANONICAL_W, CANONICAL_H };
            </script>""",
        ),
    )
    page.goto(f"{docs_server}/__harness_v3_quad.html", wait_until="networkidle")
    res = page.evaluate(
        """async ({ hiB64, loB64 }) => {
          async function runOne(b64) {
            const bin = atob(b64); const u8 = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
            const bm = await createImageBitmap(new Blob([u8], { type: 'image/jpeg' }));
            const c = document.createElement('canvas'); c.width = bm.width; c.height = bm.height;
            c.getContext('2d').drawImage(bm, 0, 0);
            const dets = await window.__qd.detectCardsInCanvas(c, { maxCards: 1, assumeSingleCard: true });
            const d = dets[0];
            const prevImg = new Image();
            await new Promise((resolve, reject) => {
              prevImg.onload = resolve;
              prevImg.onerror = reject;
              prevImg.src = d.previewDataUrl;
            });
            return {
              srcW: c.width,
              cropW: d.cropCanvas.width,
              cropH: d.cropCanvas.height,
              ocrW: d.cropCanvas._ocrCanvas ? d.cropCanvas._ocrCanvas.width : null,
              ocrH: d.cropCanvas._ocrCanvas ? d.cropCanvas._ocrCanvas.height : null,
              previewW: prevImg.naturalWidth,
              previewH: prevImg.naturalHeight,
              source: d.source,
            };
          }
          return {
            canonicalW: window.__qd.CANONICAL_W,
            canonicalH: window.__qd.CANONICAL_H,
            hi: await runOne(hiB64),
            lo: await runOne(loB64),
          };
        }""",
        {"hiB64": hi_b64, "loB64": lo_b64},
    )
    ctx.close()
    assert not console_errors, f"Console errors: {console_errors}"
    assert not page_errors, f"Page errors: {page_errors}"
    assert not local_404s, f"Local 404s: {local_404s}"
    assert (res["canonicalW"], res["canonicalH"]) == (245, 342)
    assert res["hi"]["cropW"] == 245 and res["hi"]["cropH"] == 342
    assert res["hi"]["ocrW"] == 490 and res["hi"]["ocrH"] == 684, f"Expected 490x684 _ocrCanvas: {res['hi']}"
    assert res["hi"]["previewW"] == 490 and res["hi"]["previewH"] == 684, f"Expected 490x684 previewDataUrl: {res['hi']}"
    assert res["lo"]["cropW"] == 245 and res["lo"]["cropH"] == 342
    assert res["lo"]["ocrW"] is None and res["lo"]["previewW"] == 245 and res["lo"]["previewH"] == 342


def test_v3_burst_fusion_alignment_and_shake_fallback(docs_server: str, browser):
    """Validates image-enhance.js fuseBurstFrames aligns jittered frames deterministically and falls back cleanly on big shake."""
    ctx = browser.new_context(viewport={"width": 800, "height": 600})
    page = ctx.new_page()
    console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
    page.route(
        f"{docs_server}/__harness_v3_burst.html",
        lambda r: r.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="""<!doctype html><meta charset="utf-8"><script type="module">
              import { fuseBurstFrames } from '/js/image-enhance.js';
              window.__bf = fuseBurstFrames;
            </script>""",
        ),
    )
    page.goto(f"{docs_server}/__harness_v3_burst.html", wait_until="networkidle")
    res = page.evaluate(
        """() => {
          const W = 220, H = 300;
          function makeFrame(dx, dy) {
            const base = document.createElement('canvas'); base.width = W + 120; base.height = H + 120;
            const bctx = base.getContext('2d');
            bctx.fillStyle = '#182238'; bctx.fillRect(0, 0, base.width, base.height);
            // Rich deterministic grid + geometric card artwork so NCC peak is unambiguous
            for (let y = 0; y < base.height; y += 22) {
              for (let x = 0; x < base.width; x += 22) {
                const v = (x * 13 + y * 29) % 180;
                bctx.fillStyle = `rgb(${40 + v}, ${70 + ((v * 3) % 140)}, ${110 + ((v * 5) % 130)})`;
                bctx.fillRect(x + 2, y + 2, 16, 16);
              }
            }
            bctx.fillStyle = '#facc15'; bctx.beginPath(); bctx.arc(170, 180, 46, 0, Math.PI * 2); bctx.fill();
            bctx.fillStyle = '#f8fafc'; bctx.fillRect(92, 92, 150, 26);
            bctx.fillStyle = '#0f172a'; bctx.fillRect(96, 98, 120, 14);
            bctx.strokeStyle = '#fbbf24'; bctx.lineWidth = 8; bctx.strokeRect(70, 70, 200, 280);

            const out = document.createElement('canvas'); out.width = W; out.height = H;
            out.getContext('2d').drawImage(base, 60 - dx, 60 - dy, W, H, 0, 0, W, H);
            return out;
          }

          const f0 = makeFrame(0, 0);
          const f1 = makeFrame(2, -1);
          const f2 = makeFrame(-1, 2);
          const rA = window.__bf([f0, f1, f2]);
          const rB = window.__bf([f0, f1, f2]);

          const pxA = rA.canvas.getContext('2d').getImageData(0, 0, rA.canvas.width, rA.canvas.height).data;
          const pxB = rB.canvas.getContext('2d').getImageData(0, 0, rB.canvas.width, rB.canvas.height).data;
          let identical = pxA.length === pxB.length;
          if (identical) {
            for (let i = 0; i < pxA.length; i++) {
              if (pxA[i] !== pxB[i]) { identical = false; break; }
            }
          }

          const bigShake = makeFrame(42, -38);
          const rShake = window.__bf([f0, bigShake]);
          return {
            jitter: {
              framesUsed: rA.framesUsed,
              framesRejected: rA.framesRejected,
              fallbackReason: rA.fallbackReason,
              deterministic: identical,
              shifts: rA.shifts.map(s => ({ dx: s.dx, dy: s.dy, accepted: s.accepted, ncc: Math.round(s.ncc * 1000) / 1000 })),
            },
            shake: {
              framesUsed: rShake.framesUsed,
              framesRejected: rShake.framesRejected,
              fallbackReason: rShake.fallbackReason,
              shifts: rShake.shifts.map(s => ({ dx: s.dx, dy: s.dy, accepted: s.accepted, reason: s.reason })),
            },
          };
        }"""
    )
    ctx.close()
    assert not console_errors, f"Console errors: {console_errors}"
    assert not page_errors, f"Page errors: {page_errors}"
    assert not local_404s, f"Local 404s: {local_404s}"
    assert res["jitter"]["framesUsed"] >= 2, f"Expected jittered frames stacked: {res['jitter']}"
    assert res["jitter"]["deterministic"] is True, f"Expected deterministic burst fusion output: {res['jitter']}"
    assert res["shake"]["framesUsed"] == 1, f"Expected single-frame fallback on big shake: {res['shake']}"
    assert res["shake"]["framesRejected"] >= 1, f"Expected shaken frame rejected: {res['shake']}"
    assert res["shake"]["fallbackReason"], f"Expected non-empty fallbackReason on big shake: {res['shake']}"


def test_v3_card_verifier_rw_gh_03_online_and_offline(docs_server: str, browser):
    """Validates card-verifier.js + identifyCard() flips rw_gh_03.jpg to xy12-20 online and degrades cleanly as strict no-op offline."""
    import base64

    photo_path = ROOT / "benchmarks" / "raw_photos" / "rw_gh_03.jpg"
    if not photo_path.is_file() or not (DOCS / "js" / "card-verifier.js").is_file():
        pytest.skip("rw_gh_03.jpg or card-verifier.js not available")

    photo_b64 = base64.b64encode(photo_path.read_bytes()).decode("ascii")
    ctx = browser.new_context(viewport={"width": 1024, "height": 768})

    # 1. Online run (with real TCGdex /low.webp reference thumbnail fetches)
    page_on = ctx.new_page()
    page_errors_on: list[str] = []
    page_on.on("pageerror", lambda err: page_errors_on.append(str(err)))
    page_on.route(
        f"{docs_server}/__harness_v3_ver.html",
        lambda r: r.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="""<!doctype html><meta charset="utf-8"><script type="module">
              import { initScanner, detectCardsInImage, identifyCard, getScannerStatus } from '/js/scanner-engine.js';
              import { verifyCandidates, clearVerifierCache, VERIFIER_CONFIG } from '/js/card-verifier.js';
              window.__se = { initScanner, detectCardsInImage, identifyCard, getScannerStatus };
              window.__cv = { verifyCandidates, clearVerifierCache, VERIFIER_CONFIG };
            </script>""",
        ),
    )
    page_on.goto(f"{docs_server}/__harness_v3_ver.html", wait_until="networkidle")
    res_on = page_on.evaluate(
        """async (b64) => {
          window.__cv.clearVerifierCache();
          await window.__se.initScanner();
          for (let i = 0; i < 80; i++) {
            if (window.__se.getScannerStatus().modelReady) break;
            await new Promise(r => setTimeout(r, 250));
          }
          const bin = atob(b64); const u8 = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
          const bm = await createImageBitmap(new Blob([u8], { type: 'image/jpeg' }), { imageOrientation: 'from-image' });
          const c = document.createElement('canvas'); c.width = bm.width; c.height = bm.height;
          c.getContext('2d').drawImage(bm, 0, 0);
          const crops = await window.__se.detectCardsInImage(c, { maxCards: 1, assumeSingleCard: true });
          const rNoVer = await window.__se.identifyCard(crops[0].cropCanvas, { topK: 5, useOcr: false, useVerifier: false });
          const rVer = await window.__se.identifyCard(crops[0].cropCanvas, { topK: 5, useOcr: false, useVerifier: true });
          return {
            status: window.__se.getScannerStatus(),
            verConfigMaxPrints: window.__cv.VERIFIER_CONFIG.maxPrints,
            noVerTop3: rNoVer.candidates.slice(0, 3).map(x => ({ id: x.id, score: x.score, visual: x.signals.visual })),
            verTop3: rVer.candidates.slice(0, 3).map(x => ({ id: x.id, score: x.score, visual: x.signals.visual, verifier: x.signals.verifier ?? null })),
            verifier: rVer.verifier,
          };
        }""",
        photo_b64,
    )
    page_on.close()

    # 2. Offline run (block assets.tcgdex.net to simulate offline/no-CORS failure)
    page_off = ctx.new_page()
    page_errors_off: list[str] = []
    page_off.on("pageerror", lambda err: page_errors_off.append(str(err)))
    page_off.route(
        f"{docs_server}/__harness_v3_ver_off.html",
        lambda r: r.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="""<!doctype html><meta charset="utf-8"><script type="module">
              import { initScanner, detectCardsInImage, identifyCard, getScannerStatus } from '/js/scanner-engine.js';
              import { clearVerifierCache } from '/js/card-verifier.js';
              window.__se = { initScanner, detectCardsInImage, identifyCard, getScannerStatus };
              window.__clearVer = clearVerifierCache;
            </script>""",
        ),
    )
    page_off.route("https://assets.tcgdex.net/**", lambda r: r.abort("failed"))
    page_off.goto(f"{docs_server}/__harness_v3_ver_off.html", wait_until="networkidle")
    res_off = page_off.evaluate(
        """async (b64) => {
          window.__clearVer();
          await window.__se.initScanner();
          for (let i = 0; i < 80; i++) {
            if (window.__se.getScannerStatus().modelReady) break;
            await new Promise(r => setTimeout(r, 250));
          }
          const bin = atob(b64); const u8 = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
          const bm = await createImageBitmap(new Blob([u8], { type: 'image/jpeg' }), { imageOrientation: 'from-image' });
          const c = document.createElement('canvas'); c.width = bm.width; c.height = bm.height;
          c.getContext('2d').drawImage(bm, 0, 0);
          const crops = await window.__se.detectCardsInImage(c, { maxCards: 1, assumeSingleCard: true });
          const rNoVer = await window.__se.identifyCard(crops[0].cropCanvas, { topK: 5, useOcr: false, useVerifier: false });
          const rVerOff = await window.__se.identifyCard(crops[0].cropCanvas, { topK: 5, useOcr: false, useVerifier: true });
          return {
            noVerTop1: rNoVer.candidates[0],
            verOffTop1: rVerOff.candidates[0],
            verifier: rVerOff.verifier,
          };
        }""",
        photo_b64,
    )
    page_off.close()
    ctx.close()

    assert not page_errors_on, f"Online verifier page errors: {page_errors_on}"
    assert not page_errors_off, f"Offline verifier page errors: {page_errors_off}"
    import json
    (SCREENSHOTS / "v3_verifier_report.json").write_text(
        json.dumps({"online": res_on, "offline": res_off}, indent=2),
        encoding="utf-8",
    )
    assert res_on["verConfigMaxPrints"] == 5
    assert res_on["status"]["adapterRank"] == 256
    assert res_on["status"]["fusionVersion"] == "5.0.0"
    assert res_on["verifier"]["ran"] is True and res_on["verifier"]["countOk"] >= 2, (
        f"Expected online verifier to run with >=2 fetched refs: {res_on}"
    )
    assert res_on["verifier"]["weight"] > 0, f"Expected positive verifier weight online: {res_on}"
    assert res_on["verTop3"][0]["id"] == "xy12-20", (
        f"Expected online verifier + identifyCard to resolve rw_gh_03.jpg to xy12-20 #1: {res_on}"
    )
    assert res_off["verifier"]["weight"] == 0 or res_off["verifier"]["countOk"] == 0, (
        f"Expected strict no-op verifier offline: {res_off}"
    )
    assert res_off["verOffTop1"]["id"] == res_off["noVerTop1"]["id"], (
        f"Expected offline verifier to preserve unverified #1: {res_off}"
    )
    assert res_off["verOffTop1"]["score"] == res_off["noVerTop1"]["score"], (
        f"Expected offline verifier to leave #1 score unchanged: {res_off}"
    )


def test_v2_blurry_gauntlet_live_browser_wasm(docs_server: str, browser):
    """Tests 1 webcam_320p + 1 defocus_r4 + 1 defocus_r6 blurry photo live inside the PWA Scan tab (WASM V2)."""
    import json

    gaunt_samples = [
        ("webcam_320p", ROOT / "benchmarks" / "stress_images" / "gauntlet" / "gnt_wc_01.jpg", "sm6-121", "Naganadel GX"),
        ("defocus_r4", ROOT / "benchmarks" / "stress_images" / "gauntlet" / "gnt_dr4_01.jpg", "me03-067", "Furfrou"),
        ("defocus_r6", ROOT / "benchmarks" / "stress_images" / "gauntlet" / "gnt_dr6_01.jpg", "swsh12-189", "Candice"),
    ]
    missing = [str(p) for _, p, _, _ in gaunt_samples if not p.is_file()]
    if missing:
        pytest.skip(f"Gauntlet images missing: {missing}")

    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    console_errors: list[str] = []
    page_errors: list[str] = []
    local_404s: list[str] = []
    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "response",
        lambda res: local_404s.append(f"{res.status} {res.url}")
        if res.url.startswith(docs_server) and res.status >= 400
        else None,
    )

    page.goto(docs_server + "/", wait_until="domcontentloaded", timeout=30000)
    page.wait_for_function(
        """() => {
          const b = document.querySelector('#settingsEngineModeBadge')?.textContent || '';
          const sub = document.querySelector('[data-engine-sub]')?.textContent || '';
          return /dinov2/i.test(b) || /ready \\(wasm\\)/i.test(sub);
        }""",
        timeout=60000,
    )

    results = []
    for sub_bucket, photo_path, expected_id, expected_name in gaunt_samples:
        clear_btn = page.locator("#clearQueueBtn")
        if clear_btn.count() > 0 and clear_btn.is_visible():
            clear_btn.click()
            page.wait_for_timeout(150)

        page.locator("#batchFileInput").set_input_files(str(photo_path))
        page.wait_for_selector('#scanQueueList [data-qaction="add-to-portfolio"]', timeout=45000)
        page.wait_for_timeout(1400)

        snap = page.evaluate(
            """() => {
              const card = document.querySelector('#scanQueueList .queue-card, #scanQueueList article');
              const blurWarn = document.querySelector('#scanQueueList [data-blur-warning]');
              return {
                text: (card ? card.innerText : document.querySelector('#scanQueueList').innerText).slice(0, 700),
                hasBlurWarning: Boolean(blurWarn && blurWarn.offsetParent !== null),
                blurWarningText: blurWarn ? blurWarn.innerText.trim() : '',
                hasUsdLabel: /\\$\\d+\\.\\d{2}\\s*USD/i.test(card ? card.innerText : '') || /\\bUSD\\b/.test(card ? card.innerText : '')
              };
            }"""
        )
        txt_l = snap["text"].lower()
        top1_hit = expected_id.lower() in txt_l.split("top matches")[0]
        top3_hit = expected_id.lower() in txt_l or expected_name.lower() in txt_l
        results.append({
            "subBucket": sub_bucket,
            "photo": photo_path.name,
            "expectedId": expected_id,
            "expectedName": expected_name,
            "top1Hit": top1_hit,
            "top3Hit": top3_hit,
            "hasBlurWarning": snap["hasBlurWarning"],
            "blurWarningText": snap["blurWarningText"],
            "hasUsdLabel": snap["hasUsdLabel"],
            "cardText": snap["text"],
        })
        if sub_bucket == "defocus_r6":
            page.locator("#scanQueueList").evaluate("e => e.scrollIntoView({ block: 'start' })")
            page.wait_for_timeout(200)
            page.screenshot(path=str(SCREENSHOTS / "pwa-desktop-v2-blurry-review.png"), full_page=False)

    (SCREENSHOTS / "v2_blur_report.json").write_text(json.dumps({
        "results": results,
        "consoleErrors": console_errors,
        "pageErrors": page_errors,
        "local404s": local_404s,
    }, indent=2), encoding="utf-8")
    ctx.close()

    assert not page_errors, f"Uncaught page errors: {page_errors}"
    assert not local_404s, f"Local 404s: {local_404s}"
    assert not [e for e in console_errors if "favicon" not in e.lower()], f"Console errors: {console_errors}"
    assert all(r["top3Hit"] for r in results), f"Expected all 3 blurry gauntlet cards in Top-3: {results}"
    assert any(r["hasBlurWarning"] for r in results), f"Expected blurry photo warning banner to render on blurry uploads: {results}"


@pytest.mark.parametrize("viewport,label", [
    ({"width": 390, "height": 844}, "mobile"),
    ({"width": 1440, "height": 900}, "desktop"),
])
def test_full_pwa_navigation_scan_portfolio_and_condition(
    docs_server: str, browser, tmp_path: Path, viewport: dict, label: str
):
    import json

    if not (DOCS / "index.html").is_file():
        pytest.skip("docs/index.html not created yet")

    ctx = browser.new_context(viewport=viewport, accept_downloads=True)
    page = ctx.new_page()
    console_errors: list[str] = []
    console_warnings: list[str] = []
    cdn_events: list[str] = []
    page_errors: list[str] = []
    local_404s: list[str] = []

    def on_console(msg):
        txt = msg.text
        if msg.type == "error":
            console_errors.append(txt)
        elif msg.type == "warning":
            console_warnings.append(txt)
        if any(k in txt.lower() for k in ("onnx", "dinov2", "transformers", "webgpu", "wasm", "cdn")):
            cdn_events.append(f"[{msg.type}] {txt[:200]}")

    def on_response(res):
        if res.url.startswith(docs_server) and res.status >= 400:
            local_404s.append(f"{res.status} {res.url}")
        if any(h in res.url for h in ("jsdelivr", "huggingface.co", "onnx")):
            cdn_events.append(f"[http {res.status}] {res.url[:160]}")

    page.on("console", on_console)
    page.on("requestfailed", lambda req: cdn_events.append(f"[FAILED {req.failure}] {req.url}"))
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on("response", on_response)

    report: dict = {"viewport": viewport, "label": label}

    page.goto(docs_server + "/", wait_until="domcontentloaded", timeout=30000)
    # Wait for local binary index decompression (phash-ready or full-ready)
    page.wait_for_function(
        """() => {
          const el = document.querySelector('#settingsIndexCount');
          const txt = el ? el.textContent.trim() : '';
          const lbl = document.querySelector('[data-engine-label]')?.textContent || '';
          return (txt && txt !== '—') || /phash|ready|full|22/i.test(lbl);
        }""",
        timeout=30000,
    )
    page.wait_for_timeout(1200)

    # Probe exact engine state & whether full DINOv2 model starts/loads
    report["initialEngine"] = page.evaluate(
        """() => ({
          label: document.querySelector('[data-engine-label]')?.textContent?.trim(),
          short: document.querySelector('[data-engine-short]')?.textContent?.trim(),
          sub: document.querySelector('[data-engine-sub]')?.textContent?.trim(),
          badge: document.querySelector('#settingsEngineModeBadge')?.textContent?.trim(),
          indexCount: document.querySelector('#settingsIndexCount')?.textContent?.trim(),
          modelState: document.querySelector('#settingsModelState')?.textContent?.trim(),
          hasDecompressionStream: typeof DecompressionStream !== 'undefined',
          hasWebGpu: Boolean(navigator.gpu)
        })"""
    )

    _assert_no_horizontal_overflow(page, f"pwa-home-{label}")

    # Verify all CLAUDE.md Section 3 DOM IDs & V3 camera hooks are intact in live DOM
    dom_audit = page.evaluate(
        """() => {
          const requiredIds = [
            'mainStage', 'tab-scan', 'tab-portfolio', 'tab-condition', 'tab-settings', 'toastContainer',
            'mobileEnginePill', 'mobileTotalChip', 'sidebarEngineCard',
            'viewfinderStage', 'cameraVideo', 'ringOverlay', 'cardCutoutMask', 'ringStatusPill', 'ringMetricsBadge',
            'cameraFallback', 'startCameraHeroBtn', 'toggleCameraBtn', 'toggleCameraLabel', 'switchCameraBtn',
            'torchBtn', 'shutterBtn', 'autoCaptureToggle', 'batchFileInput', 'dropZone', 'uploadTriggerBtn',
            'heroUploadBtn', 'manualAddScanBtn', 'scanProcessingBanner', 'scanProcessingText', 'scanQueueSection',
            'scanQueueList', 'queueCountPill', 'addAllHighConfBtn', 'clearQueueBtn',
            'nativeHdCameraInput', 'nativeHdCameraBtn', 'cameraZoomWrap', 'cameraZoomSlider', 'cameraZoomValue',
            'portfolioCurrencyBadge', 'portfolioCurrencyNote', 'portfolioKpiGrid', 'kpiMarket', 'kpiMarketSub',
            'kpiCash', 'kpiCashSub', 'kpiCredit', 'kpiCreditSub', 'kpiCount', 'kpiCountSub', 'portfolioSparkline',
            'portfolioPlatformPills', 'portfolioPresetPills', 'activePresetHint', 'portfolioBasisSelect',
            'portfolioCondFilter', 'portfolioSearchInput', 'portfolioSortSelect', 'portfolioSortDirBtn',
            'portfolioSpreadOnlyCheck', 'portfolioManualAddBtn', 'refreshAllPricesBtn', 'portfolioList',
            'exportCsvBtn', 'exportJsonBtn', 'importJsonBtn', 'importJsonInput',
            'conditionLabContainer',
            'benchmarksCard', 'benchmarksContent', 'reloadBenchmarksBtn', 'settingsEngineModeBadge',
            'settingsIndexCount', 'settingsModelState', 'settingsFxRate', 'preloadModelBtn', 'preloadStatusText',
            'settingsUseOcrCheck', 'settingsPlatformCheckboxes', 'conditionMultipliersEditor', 'resetMultipliersBtn',
            'presetsEditor', 'resetPresetsBtn', 'justTcgKeyInput', 'toggleJustTcgVisBtn', 'saveJustTcgKeyBtn',
            'clearJustTcgKeyBtn', 'geminiKeyInput', 'toggleGeminiVisBtn', 'saveGeminiKeyBtn', 'clearGeminiKeyBtn',
            'clearPriceCacheBtn', 'clearSnapshotsBtn', 'resetAllDataBtn',
            'searchModal', 'searchModalTitle', 'searchModalSub', 'closeSearchModalBtn', 'catalogSearchInput',
            'catalogSearchMeta', 'catalogSearchResults', 'directIdLookupBtn',
          ];
          const missingIds = requiredIds.filter(id => !document.getElementById(id));
          const hdInput = document.getElementById('nativeHdCameraInput');
          return {
            missingIds,
            nativeHdCaptureEnv: Boolean(hdInput && hdInput.getAttribute('capture') === 'environment'),
          };
        }"""
    )
    assert not dom_audit["missingIds"], f"Missing required DOM IDs ({label}): {dom_audit['missingIds']}"
    assert dom_audit["nativeHdCaptureEnv"] is True, "Expected #nativeHdCameraInput to have capture='environment'"
    report["domContract"] = dom_audit

    page.screenshot(path=str(SCREENSHOTS / f"pwa-{label}-scan.png"), full_page=False)

    # Upload real wild card photo (rw_edo_01.jpg -> ex1-95 Rainbow Energy)
    wild_photo = ROOT / "benchmarks" / "raw_photos" / "rw_edo_01.jpg"
    if not wild_photo.is_file():
        wild_photo = _make_synthetic_card_photo(tmp_path / "test_card.jpg")
    report["uploadedPhoto"] = wild_photo.name

    # Wait for full DINOv2 WASM model ready BEFORE uploading so we test the real full pipeline
    page.wait_for_function(
        """() => {
          const b = document.querySelector('#settingsEngineModeBadge')?.textContent || '';
          const sub = document.querySelector('[data-engine-sub]')?.textContent || '';
          return /dinov2/i.test(b) || /ready \\(wasm\\)/i.test(sub);
        }""",
        timeout=45000,
    )
    page.locator("#batchFileInput").set_input_files(str(wild_photo))
    page.wait_for_selector('#scanQueueList [data-qaction="add-to-portfolio"]', timeout=45000)
    page.wait_for_timeout(1500)  # allow live pricing fetch to populate finishes

    # Snapshot review card details & available finishes
    report["reviewCard"] = page.evaluate(
        """() => {
          const card = document.querySelector('#scanQueueList .queue-card, #scanQueueList article');
          const finishSel = document.querySelector('[data-qaction="change-finish"]');
          const finishes = finishSel ? Array.from(finishSel.options).map(o => ({ value: o.value, label: o.textContent.trim() })) : [];
          return {
            text: (card ? card.innerText : document.querySelector('#scanQueueList').innerText).slice(0, 600),
            finishes,
            queueCount: document.querySelector('#queueCountPill')?.textContent?.trim()
          };
        }"""
    )
    assert len(report["reviewCard"]["finishes"]) >= 1, "Expected at least 1 valid finish option"
    page.locator('#scanQueueList').evaluate("e => e.scrollIntoView({ block: 'start' })")
    page.wait_for_timeout(200)
    page.screenshot(path=str(SCREENSHOTS / f"pwa-{label}-scan-review.png"), full_page=False)

    if wild_photo.name == "rw_edo_01.jpg":
        review_txt = report["reviewCard"]["text"]
        assert "dinov2" in review_txt.lower(), f"Expected DINOv2 mode in review card, got:\n{review_txt}"
        assert "rainbow energy" in review_txt.lower() and "ex1-95" in review_txt.lower(), (
            f"Expected rw_edo_01.jpg to identify Rainbow Energy (ex1-95) #1 in browser WASM DINOv2 mode, got:\n{review_txt}"
        )
        assert "USD" in review_txt, f"Expected explicit USD currency clarity label on Scan Review card, got:\n{review_txt}"

    # Open Condition Comparator modal with the user's photo, apply LP
    comp_btn = page.locator('[data-qaction="compare-cond"]').first
    assert comp_btn.is_visible(), "Expected Condition Comparator button on Review Queue card"
    comp_btn.click()
    page.wait_for_selector(".cl-modal-backdrop")
    page.wait_for_selector('.cl-modal-backdrop [data-role="photo-img"]')
    modal_photo_src = page.locator('.cl-modal-backdrop [data-role="photo-img"]').get_attribute("src")
    assert modal_photo_src and modal_photo_src.startswith("data:image"), "Comparator modal should receive scanned card photo data URL"
    page.locator('.cl-modal-backdrop [data-tier-btn="MP"]').click()
    page.wait_for_timeout(100)
    page.locator('.cl-modal-backdrop [data-tier-btn="LP"]').click()
    page.wait_for_timeout(120)
    page.screenshot(path=str(SCREENSHOTS / f"pwa-{label}-comparator.png"), full_page=False)
    page.locator(".cl-modal-backdrop [data-modal-apply]").click()
    page.wait_for_timeout(200)
    assert page.locator(".cl-modal-backdrop").count() == 0

    cond_text_after = page.locator('[data-qaction="compare-cond"]').first.inner_text()
    assert "LP" in cond_text_after, f"Expected LP after applying from comparator, got: {cond_text_after!r}"

    # Add card to Portfolio
    page.locator('[data-qaction="add-to-portfolio"]').first.click()
    page.wait_for_timeout(350)

    # Switch to Portfolio tab & inspect KPIs, presets, search/sort, exports
    assert _click_tab(page, "portfolio"), "Could not click Portfolio tab"
    page.wait_for_timeout(350)
    _assert_no_horizontal_overflow(page, f"pwa-portfolio-{label}")

    kpi_count = page.locator("#kpiCount").inner_text().strip()
    assert kpi_count not in ("0", ""), f"Expected portfolio KPI count >= 1, got {kpi_count!r}"

    # Verify V2 currency clarity indicators on Portfolio tab
    cur_text = page.evaluate(
        """() => ({
          badge: document.querySelector('#portfolioCurrencyBadge')?.textContent?.trim() || '',
          note: document.querySelector('#portfolioCurrencyNote')?.textContent?.trim() || '',
          kpiMarket: document.querySelector('#kpiMarket')?.textContent?.trim() || ''
        })"""
    )
    report["currencyClarity"] = cur_text
    assert "USD" in cur_text["kpiMarket"], f"Expected explicit USD in KPI market value, got {cur_text}"
    assert "USD" in cur_text["badge"] and "EUR" in cur_text["note"], (
        f"Expected explicit USD badge and EUR reference note on Portfolio tab, got {cur_text}"
    )

    preset_payouts = {}
    for preset_label in ["LGS Cash", "LGS Store Credit", "Online Net", "Tiered Wholesaler"]:
        btn = page.locator(f'#portfolioPresetPills button:has-text("{preset_label}")')
        if btn.count() > 0:
            btn.first.click()
            page.wait_for_timeout(150)
            preset_payouts[preset_label] = {
                "market": page.locator("#kpiMarket").inner_text().strip(),
                "cash": page.locator("#kpiCash").inner_text().strip(),
                "credit": page.locator("#kpiCredit").inner_text().strip(),
                "presetHint": page.locator("#activePresetHint").inner_text().strip(),
                "cashSub": page.locator("#kpiCashSub").inner_text().strip(),
            }
    report["portfolioKpis"] = {"count": kpi_count, "presetPayouts": preset_payouts}
    page.screenshot(path=str(SCREENSHOTS / f"pwa-{label}-portfolio.png"), full_page=False)

    # Test Search & Sort controls
    page.locator("#portfolioSearchInput").fill("zzzznonexistent")
    page.wait_for_timeout(150)
    assert page.locator("#portfolioList .portfolio-item-card").count() == 0
    page.locator("#portfolioSearchInput").fill("")
    page.wait_for_timeout(150)
    assert page.locator("#portfolioList .portfolio-item-card").count() >= 1
    page.locator("#portfolioSortSelect").select_option("name")
    page.wait_for_timeout(120)

    # Test CSV & JSON export downloads
    with page.expect_download(timeout=5000) as csv_dl:
        page.locator("#exportCsvBtn").click()
    csv_name = csv_dl.value.suggested_filename
    assert csv_name.lower().endswith(".csv"), f"Unexpected CSV filename: {csv_name}"
    with page.expect_download(timeout=5000) as json_dl:
        page.locator("#exportJsonBtn").click()
    json_name = json_dl.value.suggested_filename
    assert json_name.lower().endswith(".json"), f"Unexpected JSON filename: {json_name}"
    report["exports"] = {"csv": csv_name, "json": json_name}

    # Switch to Condition Lab tab
    assert _click_tab(page, "condition"), "Could not click Condition Lab tab"
    page.wait_for_selector('[data-tier-btn="NM"]', timeout=8000)
    _assert_no_horizontal_overflow(page, f"pwa-condition-{label}")
    _run_condition_lab_interactions(page, f"pwa-{label}")

    # Switch to Benchmarks & Settings tab
    assert _click_tab(page, "settings"), "Could not click Benchmarks & Settings tab"
    page.wait_for_timeout(600)
    _assert_no_horizontal_overflow(page, f"pwa-benchmarks-{label}")
    bench_text = page.locator("#benchmarksContent").inner_text()
    assert "90.7" in bench_text or "68/75" in bench_text, f"Expected Round 4 real_wild score in Benchmarks tab: {bench_text[:400]}"
    assert "Round 1" in bench_text and "Round 7" in bench_text and "Round 10" in bench_text, (
        f"Expected Round 1..7..10 progression in Benchmarks tab: {bench_text[:800]}"
    )
    assert "90.6%" in bench_text and "96.1%" in bench_text, (
        f"Expected V3 Round 10 real_wild Top-1/Top-3 metrics in Benchmarks tab: {bench_text[:800]}"
    )
    assert "100.0%" in bench_text, (
        f"Expected V3 Round 10 synthetic_stress Top-1 metric in Benchmarks tab: {bench_text[:800]}"
    )
    # Also verify live served benchmark-summary.json exposes V3 Round 10 webcam_blur_gauntlet 97/100 verbatim
    bs_live = page.evaluate("async () => (await fetch('./data/benchmark-summary.json')).json()")
    r10_live = next(r for r in bs_live["rounds"] if r["round"] == 10)
    assert r10_live["v2"]["real_wild_all"]["top1"] == 232 and r10_live["v2"]["real_wild_all"]["total"] == 256
    assert r10_live["v2"]["webcam_blur_gauntlet"]["top1"] == 97 and r10_live["v2"]["webcam_blur_gauntlet"]["total"] == 100
    assert r10_live["synthetic_stress"]["top1"] == 50 and r10_live["synthetic_stress"]["total"] == 50
    page.locator("#benchmarksCard").evaluate("e => e.scrollIntoView({ block: 'start' })")
    page.wait_for_timeout(200)
    page.screenshot(path=str(SCREENSHOTS / f"pwa-{label}-benchmarks.png"), full_page=False)

    # Record final engine state (check whether DINOv2 finished loading in background)
    report["finalEngine"] = page.evaluate(
        """() => ({
          badge: document.querySelector('#settingsEngineModeBadge')?.textContent?.trim(),
          indexCount: document.querySelector('#settingsIndexCount')?.textContent?.trim(),
          modelState: document.querySelector('#settingsModelState')?.textContent?.trim(),
          fxRate: document.querySelector('#settingsFxRate')?.textContent?.trim()
        })"""
    )
    report["consoleErrors"] = console_errors
    report["consoleWarnings"] = console_warnings[:20]
    report["cdnEvents"] = cdn_events[:30]
    report["pageErrors"] = page_errors
    report["local404s"] = local_404s
    report["benchmarksExcerpt"] = bench_text[:500]

    (SCREENSHOTS / f"e2e_report_{label}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    assert not page_errors, f"Uncaught page errors ({label}): {page_errors}"
    assert not local_404s, f"Local HTTP 4xx/5xx responses ({label}): {local_404s}"
    # Surface ALL console errors strictly (excluding favicon)
    real_console_errors = [e for e in console_errors if "favicon" not in e.lower()]
    assert not real_console_errors, f"Console errors ({label}): {real_console_errors}"
    ctx.close()
