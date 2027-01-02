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


class _QuietHTTPServer(http.server.ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True


def _start_static_server(directory: Path):
    handler = functools.partial(_QuietHandler, directory=str(directory))
    httpd = _QuietHTTPServer(("127.0.0.1", 0), handler)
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

    tiny_svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="14"><rect width="10" height="14" fill="#1e293b"/></svg>'
    page.route(
        "https://assets.tcgdex.net/**",
        lambda route: route.fulfill(
            status=200,
            content_type="image/svg+xml",
            headers={"Access-Control-Allow-Origin": "*"},
            body=tiny_svg,
        ),
    )
    page.route(f"{docs_server}/__harness_condition.html", lambda route: route.fulfill(
        status=200, content_type="text/html; charset=utf-8", body=harness_html
    ))
    page.goto(f"{docs_server}/__harness_condition.html", wait_until="domcontentloaded")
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


def test_browser_wasm_dinov3_mew_ex_parity(docs_server: str, browser):
    """V7 DINOv3 ViT-S+/16 Q4 Chrome WASM parity & regression guard:
    - Verifies dinov3-loader.js + scanner-engine.js load and run cleanly on WASM.
    - Verifies Python onnxruntime vs Chrome WASM cosine >= 0.9999 for cls, patchMean, and blurProto.
    - Verifies rw_leo_03.jpg resolves sv03.5-205 (Mew ex) #1 with 0 console/page/willReadFrequently warnings & 0 4xx/5xx.
    """
    import base64
    import json
    import numpy as np
    from ml.quad_detector import detect_cards
    from ml.recognizer import CardRecognizer

    photo_path = ROOT / "benchmarks" / "raw_photos" / "rw_leo_03.jpg"
    if (
        not photo_path.is_file()
        or not (DOCS / "js" / "scanner-engine.js").is_file()
        or not (DOCS / "js" / "dinov3-loader.js").is_file()
    ):
        pytest.skip("rw_leo_03.jpg, dinov3-loader.js, or scanner-engine.js not available")

    # Compute reference Python onnxruntime DINOv3 embeddings on exact canonical 245x342 crop
    py_dets = detect_cards(str(photo_path), max_cards=1, assume_single_card=True)
    py_crop = py_dets[0]["crop"].convert("RGB")
    rec = CardRecognizer()
    py_cls, py_patch, py_blur = rec.embed_image_dual(py_crop)
    crop_buf = io.BytesIO()
    py_crop.save(crop_buf, format="PNG")
    crop_png_b64 = base64.b64encode(crop_buf.getvalue()).decode("ascii")

    photo_b64 = base64.b64encode(photo_path.read_bytes()).decode("ascii")
    ctx = browser.new_context(viewport={"width": 1024, "height": 768})
    page = ctx.new_page()
    console_errors: list[str] = []
    console_warnings: list[str] = []
    page_errors: list[str] = []
    http_errors: list[str] = []

    def _on_console(m):
        if m.type == "error":
            console_errors.append(m.text)
        elif m.type == "warning":
            console_warnings.append(m.text)

    page.on("console", _on_console)
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "response",
        lambda res: http_errors.append(f"{res.status} {res.url}")
        if res.status >= 400 and "favicon" not in res.url.lower()
        else None,
    )
    page.route(
        f"{docs_server}/__harness_parity.html",
        lambda r: r.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="""<!doctype html><meta charset="utf-8"><script type="module">
              import { initScanner, detectCardsInImage, identifyCard, getScannerStatus } from '/js/scanner-engine.js?v=13';
              import { DINOV3_MODEL_CONFIG, embedCardCrop, isDinov3Ready } from '/js/dinov3-loader.js?v=13';
              window.__se = { initScanner, detectCardsInImage, identifyCard, getScannerStatus };
              window.__d3 = { DINOV3_MODEL_CONFIG, embedCardCrop, isDinov3Ready };
            </script>""",
        ),
    )
    page.goto(f"{docs_server}/__harness_parity.html", wait_until="networkidle")
    res = page.evaluate(
        """async ({ photoB64, cropPngB64 }) => {
          function b64ToBytes(b64) {
            const bin = atob(b64);
            const u8 = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
            return u8;
          }
          await window.__se.initScanner();
          for (let i = 0; i < 240; i++) {
            const st = window.__se.getScannerStatus();
            if (st.modelReady && st.hasNumberReader) break;
            await new Promise(r => setTimeout(r, 250));
          }

          // 1. Direct dinov3-loader.js parity embedding on exact lossless Python crop PNG
          const cropBm = await createImageBitmap(new Blob([b64ToBytes(cropPngB64)], { type: 'image/png' }));
          const cropCan = document.createElement('canvas');
          cropCan.width = cropBm.width;
          cropCan.height = cropBm.height;
          cropCan.getContext('2d', { willReadFrequently: true }).drawImage(cropBm, 0, 0);
          const emb = await window.__d3.embedCardCrop(cropCan);

          // 2. End-to-end scanner-engine.js identification on rw_leo_03.jpg
          const bm = await createImageBitmap(
            new Blob([b64ToBytes(photoB64)], { type: 'image/jpeg' }),
            { imageOrientation: 'from-image' },
          );
          const c = document.createElement('canvas');
          c.width = bm.width;
          c.height = bm.height;
          c.getContext('2d', { willReadFrequently: true }).drawImage(bm, 0, 0);
          const crops = await window.__se.detectCardsInImage(c, { maxCards: 1, assumeSingleCard: true });
          const rNoOcr = await window.__se.identifyCard(crops[0].cropCanvas, { topK: 3, useOcr: false });
          const rOcr = await window.__se.identifyCard(crops[0].cropCanvas, { topK: 3, useOcr: true });
          return {
            status: window.__se.getScannerStatus(),
            dinov3Ready: window.__d3.isDinov3Ready(),
            dinov3Config: {
              modelId: window.__d3.DINOV3_MODEL_CONFIG.modelId,
              onnxFile: window.__d3.DINOV3_MODEL_CONFIG.onnxFile,
              patchTokenStart: window.__d3.DINOV3_MODEL_CONFIG.patchTokenStart,
            },
            emb: {
              cls: Array.from(emb.cls),
              patchMean: Array.from(emb.patchMean),
              blurProto: Array.from(emb.blurProto),
              seqLen: emb.seqLen,
              dim: emb.dim,
              latencyMs: Math.round(emb.latencyMs * 10) / 10,
              preprocessMs: Math.round(emb.preprocessMs * 10) / 10,
              inferenceMs: Math.round(emb.inferenceMs * 10) / 10,
            },
            noOcrMode: rNoOcr.mode,
            ocrMode: rOcr.mode,
            noOcrTop1: rNoOcr.candidates[0],
            ocrTop3: rOcr.candidates.slice(0, 3),
            ocr: rOcr.ocr,
          };
        }""",
        {"photoB64": photo_b64, "cropPngB64": crop_png_b64},
    )
    ctx.close()

    def _cos(a, b) -> float:
        va = np.asarray(a, dtype=np.float64)
        vb = np.asarray(b, dtype=np.float64)
        return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))

    cls_cos = _cos(py_cls, res["emb"]["cls"])
    patch_cos = _cos(py_patch, res["emb"]["patchMean"])
    blur_cos = _cos(py_blur, res["emb"]["blurProto"])

    (SCREENSHOTS / "v7_dinov3_wasm_parity.json").write_text(
        json.dumps(
            {
                "status": res["status"],
                "dinov3Config": res["dinov3Config"],
                "seqLen": res["emb"]["seqLen"],
                "dim": res["emb"]["dim"],
                "latencyMs": res["emb"]["latencyMs"],
                "preprocessMs": res["emb"]["preprocessMs"],
                "inferenceMs": res["emb"]["inferenceMs"],
                "cosCls": round(cls_cos, 7),
                "cosPatchMean": round(patch_cos, 7),
                "cosBlurProto": round(blur_cos, 7),
                "noOcrMode": res["noOcrMode"],
                "ocrMode": res["ocrMode"],
                "noOcrTop1": res["noOcrTop1"],
                "ocrTop3Ids": [c["id"] for c in res["ocrTop3"]],
                "consoleErrors": console_errors,
                "consoleWarnings": console_warnings,
                "pageErrors": page_errors,
                "httpErrors": http_errors,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    assert res["dinov3Ready"] is True
    assert res["dinov3Config"]["modelId"] == "onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX"
    assert res["dinov3Config"]["onnxFile"] == "onnx/model_q4.onnx"
    assert res["dinov3Config"]["patchTokenStart"] == 5
    assert res["emb"]["seqLen"] == 201 and res["emb"]["dim"] == 384
    assert cls_cos >= 0.9999, f"DINOv3 CLS Python-vs-WASM cosine {cls_cos:.7f} < 0.9999"
    assert patch_cos >= 0.9999, f"DINOv3 PatchMean Python-vs-WASM cosine {patch_cos:.7f} < 0.9999"
    assert blur_cos >= 0.9999, f"DINOv3 BlurProto Python-vs-WASM cosine {blur_cos:.7f} < 0.9999"

    assert res["status"]["modelBackend"] == "wasm", f"Expected WASM backend, got: {res['status']}"
    assert res["status"].get("version") == "3.0.0", f"Expected manifest version '3.0.0', got: {res['status']}"
    assert res["status"].get("modelId") == "onnx-community/dinov3-vits16plus-pretrain-lvd1689m-ONNX"
    assert res["status"].get("patchTokenStart") == 5
    assert res["status"].get("count") == 21453
    assert res["status"].get("hasBlurIndex") is True, f"Expected hasBlurIndex=True, got: {res['status']}"
    assert res["status"].get("hasSpatialIndex") is True, f"Expected hasSpatialIndex=True, got: {res['status']}"
    assert res["status"].get("hasAdapter") is True, f"Expected hasAdapter=True, got: {res['status']}"
    assert res["status"].get("adapterRank") == 256, f"Expected adapterRank=256, got: {res['status']}"
    assert res["status"].get("hasNumberReader") is True, f"Expected hasNumberReader=True, got: {res['status']}"
    assert res["status"].get("hasFinishBitmask") is True, f"Expected hasFinishBitmask=True, got: {res['status']}"
    assert res["status"].get("fusionVersion") == "8.0.0", f"Expected fusionVersion='8.0.0', got: {res['status']}"
    assert res["noOcrMode"] == "dinov3+phash", f"Expected dinov3+phash mode, got: {res['noOcrMode']}"
    assert res["ocrMode"] in ("dinov3+phash+ocr", "dinov3+phash"), f"Unexpected OCR mode: {res['ocrMode']}"
    assert res["noOcrTop1"]["id"] == "sv03.5-205", f"No-OCR expected sv03.5-205, got {res['noOcrTop1']}"
    assert res["noOcrTop1"]["signals"]["sharp"] > 0.70, f"Expected sharp cosine > 0.70, got {res['noOcrTop1']}"
    assert res["noOcrTop1"]["signals"]["visual"] > 0.55, f"Expected fused V7 visual score > 0.55, got {res['noOcrTop1']}"
    assert res["noOcrTop1"]["signals"]["zVisual"] > 3.0, f"Expected zVisual > 3.0, got {res['noOcrTop1']}"
    ocr_top3_ids = [c["id"] for c in res["ocrTop3"]]
    assert "sv03.5-205" in ocr_top3_ids, (
        f"Expected sv03.5-205 in OCR Top-3, got {ocr_top3_ids} (ocr={res['ocr']})"
    )
    assert not page_errors, f"Page errors during DINOv3 WASM parity test: {page_errors}"
    assert not http_errors, f"HTTP 4xx/5xx errors during DINOv3 WASM parity test: {http_errors}"
    assert not [e for e in console_errors if "favicon" not in e.lower()], (
        f"Console errors during DINOv3 WASM parity test: {console_errors}"
    )
    wrf_warnings = [w for w in console_warnings if "willreadfrequently" in w.lower()]
    assert not wrf_warnings, f"willReadFrequently warnings during DINOv3 WASM parity test: {wrf_warnings}"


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
          for (let i = 0; i < 240; i++) {
            const st = window.__se.getScannerStatus();
            if (st.modelReady && st.hasNumberReader) break;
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
          for (let i = 0; i < 240; i++) {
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
    assert res_on["status"]["modelBackend"] == "wasm"
    assert res_on["status"]["version"] == "3.0.0"
    assert res_on["status"]["patchTokenStart"] == 5
    assert res_on["status"]["adapterRank"] == 256
    assert res_on["status"]["hasNumberReader"] is True
    assert res_on["status"]["fusionVersion"] == "8.0.0"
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


def test_v4_number_reader_wasm_reprint_parity(docs_server: str, browser):
    """Validates docs/js/number-reader.js WASM CRNN + constrained CTC fit() matches Python ORT on real reprints."""
    import base64
    import json
    import numpy as np
    from ml.quad_detector import detect_cards
    from ml.number_reader import extract_strips, get_number_reader, read_card_number_and_fit

    cases = [
        {
            "label": "rw2_ddt_08_gengar",
            "photo": ROOT / "benchmarks" / "raw_photos" / "rw2_ddt_08.jpg",
            "expectedId": "base3-5",
            "candidates": [
                {"id": "base3-5", "localId": "5", "setId": "base3", "setTotal": 62},
                {"id": "base3-20", "localId": "20", "setId": "base3", "setTotal": 62},
            ],
        },
        {
            "label": "rw2_art_02_venomoth",
            "photo": ROOT / "benchmarks" / "raw_photos" / "rw2_art_02.jpg",
            "expectedId": "base2-13",
            "candidates": [
                {"id": "base2-13", "localId": "13", "setId": "base2", "setTotal": 64},
                {"id": "base2-29", "localId": "29", "setId": "base2", "setTotal": 64},
            ],
        },
    ]
    missing = [str(c["photo"]) for c in cases if not c["photo"].is_file()]
    if missing or not (DOCS / "js" / "number-reader.js").is_file():
        pytest.skip(f"Missing reprint photos or number-reader.js: {missing}")

    nr = get_number_reader()
    py_payload = []
    py_meta = []
    for c in cases:
        dets = detect_cards(str(c["photo"]), max_cards=1, assume_single_card=True)
        crop = dets[0]["crop"]
        ocr_img = crop.info.get("ocr_crop", crop).convert("RGB")
        buf = io.BytesIO()
        ocr_img.save(buf, format="PNG")
        png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        strips = extract_strips(ocr_img, grid="balanced")
        py_logits = nr.run_strips(strips)
        py_res = read_card_number_and_fit(ocr_img, c["candidates"], grid="balanced")
        py_payload.append({
            "label": c["label"],
            "expectedId": c["expectedId"],
            "pngB64": png_b64,
            "pyStripsB64": base64.b64encode(strips.astype(np.float32).tobytes()).decode("ascii"),
            "pyNumStrips": int(strips.shape[0]),
            "candidates": c["candidates"],
        })
        py_meta.append((c, py_logits, py_res))

    ctx = browser.new_context(viewport={"width": 1024, "height": 768})
    page = ctx.new_page()
    console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
    page.route(
        f"{docs_server}/__harness_v4_nr.html",
        lambda r: r.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="""<!doctype html><meta charset="utf-8"><script type="module">
              import {
                initNumberReader,
                isNumberReaderReady,
                readCardNumberAndFit,
                extractStrips,
                runStripBatch,
              } from '/js/number-reader.js';
              window.__nr = { initNumberReader, isNumberReaderReady, readCardNumberAndFit, extractStrips, runStripBatch };
            </script>""",
        ),
    )
    page.goto(f"{docs_server}/__harness_v4_nr.html", wait_until="networkidle")
    js_results = page.evaluate(
        """async (items) => {
          function encF32(arr) {
            const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
            let s = '';
            const step = 32768;
            for (let i = 0; i < bytes.length; i += step) {
              s += String.fromCharCode(...bytes.subarray(i, Math.min(bytes.length, i + step)));
            }
            return btoa(s);
          }
          await window.__nr.initNumberReader();
          const out = [];
          for (const item of items) {
            const bin = atob(item.pngB64);
            const u8 = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
            const bm = await createImageBitmap(new Blob([u8], { type: 'image/png' }));
            const c = document.createElement('canvas');
            c.width = bm.width;
            c.height = bm.height;
            c.getContext('2d', { willReadFrequently: true }).drawImage(bm, 0, 0);
            const fitRes = await window.__nr.readCardNumberAndFit(c, item.candidates, { grid: 'balanced' });
            const strips = window.__nr.extractStrips(c, 'balanced');
            const batch = await window.__nr.runStripBatch(strips.data, strips.numStrips, 48);

            // Exact same-strip ORT WASM parity (isolates WASM runtime from Canvas-vs-Pillow resampling)
            const sb = atob(item.pyStripsB64);
            const su8 = new Uint8Array(sb.length);
            for (let i = 0; i < sb.length; i++) su8[i] = sb.charCodeAt(i);
            const pf32 = new Float32Array(su8.buffer);
            const sameStripBatch = await window.__nr.runStripBatch(pf32, item.pyNumStrips, 48);

            out.push({
              label: item.label,
              ready: window.__nr.isNumberReaderReady(),
              freeRead: fitRes.freeRead,
              fit: fitRes.fit,
              numStrips: fitRes.numStrips,
              elapsedMs: fitRes.elapsedMs,
              logitsShape: [batch.numStrips, batch.T, batch.C],
              logitsF32B64: encF32(batch.logits),
              sameStripLogitsB64: encF32(sameStripBatch.logits),
            });
          }
          return out;
        }""",
        py_payload,
    )
    ctx.close()

    assert not console_errors, f"Console errors: {console_errors}"
    assert not page_errors, f"Page errors: {page_errors}"
    assert not local_404s, f"Local 404s: {local_404s}"

    from ml.number_reader import _log_softmax, candidate_number_strings, ctc_log_likelihood

    summary = []
    for (c, py_logits, py_res), js_res in zip(py_meta, js_results):
        assert js_res["ready"] is True
        js_logits = np.frombuffer(base64.b64decode(js_res["logitsF32B64"]), dtype=np.float32).reshape(js_res["logitsShape"])
        same_logits = np.frombuffer(base64.b64decode(js_res["sameStripLogitsB64"]), dtype=np.float32).reshape(js_res["logitsShape"])
        assert js_logits.shape == py_logits.shape, f"Shape mismatch {js_logits.shape} != {py_logits.shape}"

        def _cos(x, y):
            a = x.astype(np.float64).ravel()
            b = y.astype(np.float64).ravel()
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

        e2e_cos = _cos(py_logits, js_logits)
        same_cos = _cos(py_logits, same_logits)

        # CTC fit from same-strip WASM logits vs Python CPU logits
        slp = _log_softmax(same_logits)
        same_fit = {}
        for cd in c["candidates"]:
            sps = candidate_number_strings(cd["localId"], cd["setTotal"], cd["setId"])
            same_fit[cd["id"]] = round(
                max(float(ctc_log_likelihood(slp[v], sp)) for sp in sps for v in range(slp.shape[0])),
                3,
            )

        py_fit = py_res["fit"]
        js_fit = js_res["fit"]
        same_diffs = {k: round(abs(float(py_fit[k]) - float(same_fit[k])), 5) for k in py_fit}
        e2e_diffs = {k: round(abs(float(py_fit[k]) - float(js_fit[k])), 5) for k in py_fit}
        same_max_diff = max(same_diffs.values())
        e2e_max_diff = max(e2e_diffs.values())

        js_winner = max(js_fit.items(), key=lambda kv: kv[1])[0]
        py_winner = max(py_fit.items(), key=lambda kv: kv[1])[0]
        summary.append({
            "label": c["label"],
            "expectedId": c["expectedId"],
            "pyFreeRead": py_res["freeRead"],
            "jsFreeRead": js_res["freeRead"],
            "pyFit": py_fit,
            "sameStripWasmFit": same_fit,
            "jsEndToEndFit": js_fit,
            "pyWinner": py_winner,
            "jsWinner": js_winner,
            "sameStripLogitsCosine": round(same_cos, 6),
            "sameStripCtcMaxAbsDiff": same_max_diff,
            "endToEndLogitsCosine": round(e2e_cos, 6),
            "endToEndCtcMaxAbsDiff": e2e_max_diff,
            "numStrips": js_res["numStrips"],
            "elapsedMs": js_res["elapsedMs"],
        })
        assert py_winner == c["expectedId"], f"Python fit failed {c['label']}: {py_fit}"
        assert js_winner == c["expectedId"], f"WASM end-to-end fit failed {c['label']}: {js_fit}"
        assert same_cos >= 0.998, f"Same-strip CRNN logits cosine too low for {c['label']}: {same_cos}"
        assert same_max_diff < 0.05, f"Same-strip CTC score diff too high for {c['label']}: {same_diffs}"
        assert e2e_cos >= 0.998, f"End-to-end CRNN logits cosine too low for {c['label']}: {e2e_cos}"

    (SCREENSHOTS / "v4_number_reader_parity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def test_v4_verifier_same_artwork_mode_and_marks_parity(docs_server: str, browser):
    """Validates card-verifier.js sameArtworkMode parity (<1e-4) + offline no-op and card-marks.js parity (<0.005)."""
    import base64
    import json
    import time
    from ml.quad_detector import detect_cards
    from ml.verifier import verify_candidates, clear_verifier_cache
    from ml.marks import detect_card_marks

    def _pil_to_png_b64(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    # --- 1. Verifier sameArtworkMode parity on real photo + deterministic reference crops ---
    ver_photo = ROOT / "benchmarks" / "raw_photos" / "rw2_ddt_08.jpg"
    ver_dets = detect_cards(str(ver_photo), max_cards=1, assume_single_card=True)
    ver_crop = ver_dets[0]["crop"].convert("RGB")
    ver_ocr = ver_crop.info.get("ocr_crop")
    ver_query_for_py = ver_crop.copy()
    if ver_ocr is not None:
        ver_query_for_py.info["ocr_crop"] = ver_ocr.convert("RGB")

    # Build deterministic identical-artwork reprint pair refs (same art window, distinct footer/set band)
    ref_a = ver_crop.resize((245, 342), Image.Resampling.BILINEAR)
    ref_b = ref_a.copy()
    draw_b = ImageDraw.Draw(ref_b)
    # Alter footer collector number region & set-symbol mid-right band to simulate reprint twin
    draw_b.rectangle((14, 300, 110, 330), fill=(250, 250, 250))
    draw_b.rectangle((22, 306, 98, 322), fill=(20, 20, 20))
    draw_b.ellipse((190, 178, 224, 206), fill=(220, 40, 40), outline=(255, 255, 255), width=2)
    # Slight artwork foil tint difference to exercise artKeep masking
    draw_b.rectangle((26, 48, 218, 168), outline=(255, 230, 80), width=4)

    ver_cands = [
        {"id": "base3-5", "imageBase": "https://assets.tcgdex.net/en/base/base3/5"},
        {"id": "base3-20", "imageBase": "https://assets.tcgdex.net/en/base/base3/20"},
    ]
    clear_verifier_cache()
    py_ver = verify_candidates(
        ver_query_for_py,
        ver_cands,
        ref_loader={"base3-5": ref_a, "base3-20": ref_b},
        same_artwork_mode=True,
    )

    # --- 2. Marks parity on WOTC (base1), e-Card (ecard1 bars & dot_code), and modern (sv03 skipped) ---
    mark_specs = [
        ("base1_1st_ed", ROOT / "benchmarks" / "raw_photos" / "rw2_art_07.jpg", {"id": "base1-4", "setId": "base1"}),
        ("ecard1_bars", ROOT / "benchmarks" / "raw_photos" / "rw_edo_21.jpg", {"id": "ecard1-27", "setId": "ecard1"}),
        ("ecard1_dot_code", ROOT / "benchmarks" / "raw_photos" / "rw_edo_18.jpg", {"id": "ecard1-103", "setId": "ecard1"}),
        ("modern_sv03_skip", ROOT / "benchmarks" / "raw_photos" / "rw2_ddt_18.jpg", {"id": "sv03-223", "setId": "sv03"}),
    ]
    py_marks = []
    js_mark_inputs = []
    for label, pth, meta in mark_specs:
        dets = detect_cards(str(pth), max_cards=1, assume_single_card=True)
        crop = dets[0]["crop"]
        ocr = crop.info.get("ocr_crop")
        t0 = time.perf_counter()
        m = detect_card_marks(crop, meta)
        ms = round((time.perf_counter() - t0) * 1000, 3)
        py_marks.append({"label": label, "meta": meta, "result": m, "elapsedMs": ms})
        js_mark_inputs.append({
            "label": label,
            "meta": meta,
            "cropB64": _pil_to_png_b64(crop),
            "ocrB64": _pil_to_png_b64(ocr) if ocr is not None else None,
        })

    ctx = browser.new_context(viewport={"width": 1024, "height": 768})
    page = ctx.new_page()
    console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
    page.route("https://assets.tcgdex.net/**", lambda r: r.abort("failed"))
    page.route(
        f"{docs_server}/__harness_v4_vm.html",
        lambda r: r.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="""<!doctype html><meta charset="utf-8"><script type="module">
              import { verifyCandidates, clearVerifierCache } from '/js/card-verifier.js';
              import { detectCardMarks } from '/js/card-marks.js';
              window.__v4 = { verifyCandidates, clearVerifierCache, detectCardMarks };
            </script>""",
        ),
    )
    page.goto(f"{docs_server}/__harness_v4_vm.html", wait_until="networkidle")
    js_out = page.evaluate(
        """async ({ verQueryB64, verOcrB64, refAB64, refBB64, verCands, markInputs }) => {
          async function toCanvas(b64) {
            const bin = atob(b64);
            const u8 = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
            const bm = await createImageBitmap(new Blob([u8], { type: 'image/png' }));
            const c = document.createElement('canvas');
            c.width = bm.width;
            c.height = bm.height;
            c.getContext('2d', { willReadFrequently: true }).drawImage(bm, 0, 0);
            return c;
          }

          window.__v4.clearVerifierCache();
          const qCan = await toCanvas(verQueryB64);
          if (verOcrB64) qCan._ocrCanvas = await toCanvas(verOcrB64);
          const refCanA = await toCanvas(refAB64);
          const refCanB = await toCanvas(refBB64);
          const verSameArt = await window.__v4.verifyCandidates(qCan, verCands, {
            refCanvases: { 'base3-5': refCanA, 'base3-20': refCanB },
            sameArtworkMode: true,
          });
          const verOffline = await window.__v4.verifyCandidates(qCan, verCands, {
            sameArtworkMode: true,
          });

          const marksOut = [];
          for (const mi of markInputs) {
            const mc = await toCanvas(mi.cropB64);
            if (mi.ocrB64) mc._ocrCanvas = await toCanvas(mi.ocrB64);
            const t0 = performance.now();
            const res = window.__v4.detectCardMarks(mc, mi.meta);
            const elapsedMs = Math.round((performance.now() - t0) * 1000) / 1000;
            marksOut.push({ label: mi.label, result: res, elapsedMs });
          }
          return { verSameArt, verOffline, marksOut };
        }""",
        {
            "verQueryB64": _pil_to_png_b64(ver_crop),
            "verOcrB64": _pil_to_png_b64(ver_ocr) if ver_ocr is not None else None,
            "refAB64": _pil_to_png_b64(ref_a),
            "refBB64": _pil_to_png_b64(ref_b),
            "verCands": ver_cands,
            "markInputs": js_mark_inputs,
        },
    )
    ctx.close()

    assert not page_errors, f"Page errors: {page_errors}"
    assert not local_404s, f"Local 404s: {local_404s}"
    # Offline abort of assets.tcgdex.net is intentional in the no-op sub-check.
    non_tcg_console = [e for e in console_errors if "assets.tcgdex.net" not in e.lower() and "err_failed" not in e.lower()]
    assert not non_tcg_console, f"Unexpected console errors: {non_tcg_console}"

    # Verify sameArtworkMode numeric parity (< 1e-4)
    ver_diffs = {}
    ver_max_diff = 0.0
    for py_e, js_e in zip(py_ver, js_out["verSameArt"]):
        assert py_e["id"] == js_e["id"] and py_e["ok"] is True and js_e["ok"] is True
        assert py_e["alignmentShift"] == js_e["alignmentShift"], f"Shift mismatch: {py_e} vs {js_e}"
        d_map = {}
        for k in ("score", "artScore", "bandScore", "footerScore", "validMass"):
            diff = abs(float(py_e[k]) - float(js_e[k]))
            d_map[k] = round(diff, 7)
            if diff > ver_max_diff:
                ver_max_diff = diff
        ver_diffs[py_e["id"]] = d_map
    assert ver_max_diff < 1e-4, f"sameArtworkMode max_abs_diff {ver_max_diff} >= 1e-4: {ver_diffs}"
    assert js_out["verSameArt"][0]["score"] > js_out["verSameArt"][1]["score"], (
        f"Expected matching reprint ref base3-5 to beat altered base3-20: {js_out['verSameArt']}"
    )
    # Offline no-op check
    assert all((not r["ok"]) and r["score"] == 0.5 for r in js_out["verOffline"]), (
        f"Expected offline sameArtworkMode no-op: {js_out['verOffline']}"
    )

    # Verify marks parity (< 0.005)
    marks_summary = []
    marks_max_diff = 0.0
    for pm, jm in zip(py_marks, js_out["marksOut"]):
        pr, jr = pm["result"], jm["result"]
        assert pr["checked"] == jr["checked"]
        assert pr["firstEdition"] == jr["firstEdition"]
        assert pr["editionStampRegion"] == jr["editionStampRegion"]
        assert pr["ecardReading"] == jr["ecardReading"]
        f_diffs = {}
        for k in ("editionStampScore", "ecardReverseScore", "ecardBottom", "ecardLeft"):
            diff = abs(float(pr[k]) - float(jr[k]))
            f_diffs[k] = round(diff, 5)
            if diff > marks_max_diff:
                marks_max_diff = diff
        marks_summary.append({
            "label": pm["label"],
            "py": pr,
            "js": jr,
            "diffs": f_diffs,
            "pyMs": pm["elapsedMs"],
            "jsMs": jm["elapsedMs"],
        })
    assert marks_max_diff < 0.005, f"card-marks max_abs_diff {marks_max_diff} >= 0.005: {marks_summary}"
    assert marks_summary[0]["js"]["firstEdition"] is True, f"Expected base1 1st Edition detected: {marks_summary[0]}"
    assert marks_summary[1]["js"]["ecardReading"] == "bars", f"Expected ecard1 bars detected: {marks_summary[1]}"
    assert marks_summary[2]["js"]["ecardReading"] == "dot_code", f"Expected ecard1 dot_code detected: {marks_summary[2]}"
    assert marks_summary[3]["js"]["checked"] is False and marks_summary[3]["jsMs"] < 5.0, (
        f"Expected modern sv03 skipped instantaneously: {marks_summary[3]}"
    )

    (SCREENSHOTS / "v4_verifier_marks_parity.json").write_text(
        json.dumps(
            {
                "verifierSameArtwork": {
                    "py": py_ver,
                    "js": js_out["verSameArt"],
                    "diffs": ver_diffs,
                    "maxAbsDiff": round(ver_max_diff, 7),
                    "offlineNoOp": js_out["verOffline"],
                },
                "marks": {
                    "cases": marks_summary,
                    "maxAbsDiff": round(marks_max_diff, 5),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize("viewport,label", [
    ({"width": 390, "height": 844}, "mobile"),
    ({"width": 1440, "height": 900}, "desktop"),
])
def test_claude_intro_animation_plays_and_dismisses(docs_server: str, browser, viewport: dict, label: str):
    """Validates Claude Opus PR #2/#3 Vault opening animation mounts and dismisses cleanly with ?intro=1."""
    import json
    from urllib.parse import urlparse

    ctx = browser.new_context(viewport=viewport)
    page = ctx.new_page()
    console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
    mp4_events = []
    page.on(
        "response",
        lambda res: mp4_events.append({"status": res.status, "url": res.url})
        if urlparse(res.url).path.endswith(".mp4")
        else None,
    )

    page.goto(docs_server + "/?intro=1", wait_until="domcontentloaded", timeout=30000)
    mounted = page.evaluate(
        """() => ({
          hasIntroEl: Boolean(document.querySelector('.intro')),
          hasPlayingClass: document.documentElement.classList.contains('intro-playing'),
          videoSrc: document.querySelector('.intro-video')?.getAttribute('src') || null,
        })"""
    )
    max_ct = 0.0
    t0 = time.time()
    while time.time() - t0 < 12.0:
        st = page.evaluate(
            """() => {
              const v = document.querySelector('.intro-video');
              return {
                active: Boolean(document.querySelector('.intro')),
                playingClass: document.documentElement.classList.contains('intro-playing'),
                ct: v ? Number(v.currentTime || 0) : 0,
              };
            }"""
        )
        if st["ct"] > max_ct:
            max_ct = st["ct"]
        if not st["active"] and not st["playingClass"]:
            break
        page.wait_for_timeout(150)

    final = page.evaluate(
        """() => ({
          hasIntroEl: Boolean(document.querySelector('.intro')),
          hasPlayingClass: document.documentElement.classList.contains('intro-playing'),
          appVisible: Boolean(document.querySelector('.app-shell')),
        })"""
    )
    elapsed_s = round(time.time() - t0, 2)
    ctx.close()

    (SCREENSHOTS / f"v4_intro_check_{label}.json").write_text(
        json.dumps(
            {
                "viewport": viewport,
                "mounted": mounted,
                "maxVideoCurrentTime": round(max_ct, 3),
                "dismissElapsedSec": elapsed_s,
                "final": final,
                "mp4Events": mp4_events,
                "consoleErrors": console_errors,
                "pageErrors": page_errors,
                "local404s": local_404s,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    expected_clip = "intro-tall.mp4" if viewport["width"] / viewport["height"] < 0.85 else "intro-wide.mp4"
    assert not page_errors, f"Intro page errors ({label}): {page_errors}"
    assert not local_404s, f"Intro local 404s ({label}): {local_404s}"
    assert not [e for e in console_errors if "favicon" not in e.lower()], f"Intro console errors ({label}): {console_errors}"
    assert final["hasIntroEl"] is False and final["hasPlayingClass"] is False, (
        f"Intro did not dismiss cleanly ({label}): {final}"
    )
    assert final["appVisible"] is True
    assert any(expected_clip in ev["url"] and ev["status"] in (200, 206) for ev in mp4_events) or not mounted["hasIntroEl"], (
        f"Expected {expected_clip} HTTP 200/206 on ?intro=1 ({label}): {mp4_events}"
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

    page.goto(docs_server + "/?intro=0", wait_until="domcontentloaded", timeout=30000)
    page.wait_for_function(
        """() => {
          const b = document.querySelector('#settingsEngineModeBadge')?.textContent || '';
          const sub = document.querySelector('[data-engine-sub]')?.textContent || '';
          return /dinov3.*ready \\(wasm\\)/i.test(sub) || /dinov[23]/i.test(b) || /ready \\(wasm\\)/i.test(sub);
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
        if any(k in txt.lower() for k in ("onnx", "dinov2", "dinov3", "transformers", "webgpu", "wasm", "cdn")):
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

    page.goto(docs_server + "/?intro=0", wait_until="domcontentloaded", timeout=30000)
    # Wait for local binary index decompression (phash-ready or full-ready)
    page.wait_for_function(
        """() => {
          const el = document.querySelector('#settingsIndexCount');
          const txt = el ? el.textContent.trim() : '';
          const lbl = document.querySelector('[data-engine-label]')?.textContent || '';
          return (txt && txt !== '—') || /phash|ready|full|21|22/i.test(lbl);
        }""",
        timeout=30000,
    )
    page.wait_for_timeout(1200)

    # Probe exact engine state & whether full DINOv3 model starts/loads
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

    # Wait for full DINOv3 WASM model ready BEFORE uploading so we test the real full pipeline
    page.wait_for_function(
        """() => {
          const b = document.querySelector('#settingsEngineModeBadge')?.textContent || '';
          const sub = document.querySelector('[data-engine-sub]')?.textContent || '';
          return /dinov3.*ready \\(wasm\\)/i.test(sub) || /dinov[23]/i.test(b) || /ready \\(wasm\\)/i.test(sub);
        }""",
        timeout=60000,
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
        assert "dinov3" in review_txt.lower(), f"Expected DINOv3 mode in review card, got:\n{review_txt}"
        assert "rainbow energy" in review_txt.lower() and "ex1-95" in review_txt.lower(), (
            f"Expected rw_edo_01.jpg to identify Rainbow Energy (ex1-95) #1 in browser WASM DINOv3 mode, got:\n{review_txt}"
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
    drawers_closed = page.evaluate(
        """() => ({
          pricing: Boolean(document.getElementById('settingsPricingDrawer')?.open),
          keys: Boolean(document.getElementById('settingsKeysDrawer')?.open),
          benchmarks: Boolean(document.getElementById('settingsBenchmarksDrawer')?.open),
        })"""
    )
    assert drawers_closed == {"pricing": False, "keys": False, "benchmarks": False}, (
        f"Expected all Settings drawers closed by default ({label}), got {drawers_closed}"
    )
    page.locator("#settingsBenchmarksDrawer > summary").click()
    page.wait_for_selector("#benchmarksContent .bench-table", timeout=10000)
    _assert_no_horizontal_overflow(page, f"pwa-benchmarks-{label}")
    bench_text = page.locator("#benchmarksContent").inner_text()
    assert "90.7" in bench_text or "68/75" in bench_text, f"Expected Round 4 real_wild score in Benchmarks tab: {bench_text[:400]}"
    assert (
        "Round 1" in bench_text
        and "Round 7" in bench_text
        and "Round 10" in bench_text
        and "Round 12" in bench_text
        and "Round 14" in bench_text
        and "Round 16" in bench_text
    ), f"Expected Round 1..7..10..12..14..16 progression in Benchmarks tab: {bench_text[:800]}"
    assert "95.3%" in bench_text and "98.8%" in bench_text and "256" in bench_text, (
        f"Expected V7 Round 16 real_wild Top-1 (95.3%) / Top-3 (98.8%) / 256 metrics in Benchmarks tab: {bench_text[:800]}"
    )
    assert "100.0%" in bench_text, (
        f"Expected V7 Round 16 synthetic_stress Top-1 metric in Benchmarks tab: {bench_text[:800]}"
    )
    # Also verify live served benchmark-summary.json exposes Round 12, Round 14 & V7 Round 16 metrics verbatim
    bs_live = page.evaluate("async () => (await fetch('./data/benchmark-summary.json')).json()")
    r12_live = next(r for r in bs_live["rounds"] if r["round"] == 12)
    assert r12_live["v2"]["real_wild_all"]["top1"] == 236 and r12_live["v2"]["real_wild_all"]["total"] == 256
    assert r12_live["v2"]["webcam_blur_gauntlet"]["top1"] == 99 and r12_live["v2"]["webcam_blur_gauntlet"]["total"] == 100
    assert r12_live["v2"]["look_alike_traps"]["combined"]["top1"] == 37 and r12_live["v2"]["look_alike_traps"]["combined"]["total"] == 37
    assert r12_live["v2"]["multi_card"]["real_wild"]["matchedTotal"] == 48 and r12_live["v2"]["multi_card"]["real_wild"]["expectedTotal"] == 51
    assert r12_live["v2"]["multi_card"]["synthetic_stress"]["matchedTotal"] == 30 and r12_live["v2"]["multi_card"]["synthetic_stress"]["expectedTotal"] == 30
    assert r12_live["synthetic_stress"]["top1"] == 50 and r12_live["synthetic_stress"]["total"] == 50
    r14_live = next(r for r in bs_live["rounds"] if r["round"] == 14)
    assert r14_live["v2"]["real_wild_all"]["top1"] == 242 and r14_live["v2"]["real_wild_all"]["total"] == 256
    assert r14_live["v2"]["webcam_blur_gauntlet"]["top1"] == 99 and r14_live["v2"]["webcam_blur_gauntlet"]["total"] == 100
    assert r14_live["v2"]["look_alike_traps"]["combined"]["top1"] == 37 and r14_live["v2"]["look_alike_traps"]["combined"]["total"] == 37
    assert r14_live["v2"]["multi_card"]["real_wild"]["matchedTotal"] == 50 and r14_live["v2"]["multi_card"]["real_wild"]["expectedTotal"] == 51
    assert r14_live["v2"]["multi_card"]["synthetic_stress"]["matchedTotal"] == 30 and r14_live["v2"]["multi_card"]["synthetic_stress"]["expectedTotal"] == 30
    assert r14_live["synthetic_stress"]["top1"] == 50 and r14_live["synthetic_stress"]["total"] == 50
    r16_live = next(r for r in bs_live["rounds"] if r["round"] == 16)
    assert r16_live["v2"]["real_wild_all"]["top1"] == 244 and r16_live["v2"]["real_wild_all"]["total"] == 256
    assert r16_live["v2"]["real_wild_all"]["top1Rate"] == pytest.approx(0.9531, abs=1e-4)
    assert r16_live["v2"]["real_wild_all"]["top3"] == 253 and r16_live["v2"]["real_wild_all"]["top5"] == 255
    assert r16_live["v2"]["webcam_blur_gauntlet"]["top1"] == 99 and r16_live["v2"]["webcam_blur_gauntlet"]["total"] == 100
    assert r16_live["v2"]["look_alike_traps"]["combined"]["top1"] == 37 and r16_live["v2"]["look_alike_traps"]["combined"]["total"] == 37
    assert r16_live["v2"]["multi_card"]["real_wild"]["matchedTotal"] == 47 and r16_live["v2"]["multi_card"]["real_wild"]["expectedTotal"] == 51
    assert r16_live["v2"]["multi_card"]["synthetic_stress"]["matchedTotal"] == 30 and r16_live["v2"]["multi_card"]["synthetic_stress"]["expectedTotal"] == 30
    assert r16_live["synthetic_stress"]["top1"] == 50 and r16_live["synthetic_stress"]["total"] == 50
    page.locator("#benchmarksCard").evaluate("e => e.scrollIntoView({ block: 'start' })")
    page.wait_for_timeout(200)
    page.screenshot(path=str(SCREENSHOTS / f"pwa-{label}-benchmarks.png"), full_page=False)

    # Record final engine state (check whether DINOv3 finished loading in background)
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
    # Surface ALL console errors & willReadFrequently warnings strictly (excluding favicon)
    real_console_errors = [e for e in console_errors if "favicon" not in e.lower()]
    assert not real_console_errors, f"Console errors ({label}): {real_console_errors}"
    wrf_warnings = [w for w in console_warnings if "willreadfrequently" in w.lower()]
    assert not wrf_warnings, f"willReadFrequently warnings ({label}): {wrf_warnings}"
    ctx.close()


def test_v5_finish_bitmask_refine_siblings_and_gold_guard_browser(docs_server: str, browser, tmp_path: Path):
    """V5 live-browser check: card-finishes bitmask, refineCardMatch, inline Refine Match UI/focus,
    injectContextualSiblings, speciesRootName, and image-enhance.js Gold-hue guard."""
    # --- Part 1: Direct module runtime verification in real Chromium ---
    ctx = browser.new_context(viewport={"width": 1280, "height": 840})
    page = ctx.new_page()
    console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)

    page.route(
        f"{docs_server}/__harness_v5.html",
        lambda r: r.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="""<!doctype html><meta charset="utf-8"><script type="module">
              import {
                initScanner,
                getScannerStatus,
                refineCardMatch,
                injectContextualSiblings,
                speciesRootName,
                computeSuggestedFinish,
              } from '/js/scanner-engine.js';
              import {
                enhanceForRecognition,
                measureImageQuality,
                QUALITY_THRESHOLDS,
              } from '/js/image-enhance.js';
              window.__v5 = {
                initScanner,
                getScannerStatus,
                refineCardMatch,
                injectContextualSiblings,
                speciesRootName,
                computeSuggestedFinish,
                enhanceForRecognition,
                measureImageQuality,
                QUALITY_THRESHOLDS,
              };
            </script>""",
        ),
    )
    page.goto(f"{docs_server}/__harness_v5.html", wait_until="networkidle")
    mod_res = page.evaluate(
        """async () => {
          const v5 = window.__v5;
          await v5.initScanner();
          const status = v5.getScannerStatus();

          // 1. refineCardMatch: Holo vs Non-Holo disambiguation + serial rescue + empty filter
          const base2Holo = {
            id: 'base2-13', name: 'Venomoth', localId: '13', setId: 'base2',
            setName: 'Jungle', setOfficial: 64, imageBase: 'https://assets.tcgdex.net/en/base/base2/13',
            score: 0.78, signals: { visual: 0.78, phash: 0.5, color: 0.5, ocrName: 0, ocrSerial: 0 }
          };
          const base2Norm = {
            id: 'base2-29', name: 'Venomoth', localId: '29', setId: 'base2',
            setName: 'Jungle', setOfficial: 64, imageBase: 'https://assets.tcgdex.net/en/base/base2/29',
            score: 0.78, signals: { visual: 0.78, phash: 0.5, color: 0.5, ocrName: 0, ocrSerial: 0 }
          };
          const mockScan = {
            candidates: [base2Holo, base2Norm],
            _shortlist: [base2Holo, base2Norm],
            lookAlikeWarning: true,
            lookAlikeReason: 'Venomoth twin',
            marks: { checked: true, firstEdition: false, ecardReading: null },
          };
          const refEmpty = v5.refineCardMatch(mockScan, { serial: '', finish: 'any' });
          const refHolo = v5.refineCardMatch(mockScan, { finish: 'holofoil' });
          const refNorm = v5.refineCardMatch(mockScan, { finish: 'normal' });
          const refFirstEdNorm = v5.refineCardMatch(
            { ...mockScan, marks: { checked: true, firstEdition: true, ecardReading: null } },
            { finish: 'normal' },
          );
          const refPartialSerial = v5.refineCardMatch(mockScan, { serial: '29' });
          const refExactRescue = v5.refineCardMatch(
            {
              candidates: [{
                id: 'bwp-BW38', name: 'Zekrom-EX', localId: 'BW38', setId: 'bwp',
                setName: 'BW Black Star Promos', setOfficial: 101,
                imageBase: 'https://assets.tcgdex.net/en/bw/bwp/BW38',
                score: 0.79, signals: { visual: 0.79 }
              }],
              _shortlist: [],
            },
            { serial: '51/99' },
          );

          // 2. speciesRootName + injectContextualSiblings
          const roots = {
            megaCharizardX: v5.speciesRootName('Mega Charizard X ex'),
            mistysMagikarp: v5.speciesRootName("Misty's Magikarp"),
            shiningMagikarp: v5.speciesRootName('Shining Magikarp'),
            empty: v5.speciesRootName(''),
          };
          const sibInput = {
            candidates: [
              { id: 'base2-13', name: 'Venomoth', localId: '13', setId: 'base2', setName: 'Jungle', setOfficial: 64, imageBase: '', score: 0.88, signals: { visual: 0.88 } },
              { id: 'base1-4', name: 'Charizard', localId: '4', setId: 'base1', setName: 'Base Set', setOfficial: 102, imageBase: '', score: 0.84, signals: { visual: 0.83 } },
              { id: 'base3-5', name: 'Gengar', localId: '5', setId: 'base3', setName: 'Fossil', setOfficial: 62, imageBase: '', score: 0.70, signals: { visual: 0.68 } },
              { id: 'base5-8', name: 'Dark Gyarados', localId: '8', setId: 'base5', setName: 'Team Rocket', setOfficial: 82, imageBase: '', score: 0.65, signals: { visual: 0.64 } },
              { id: 'base2-13', name: 'Venomoth', localId: '13', setId: 'base2', setName: 'Jungle', setOfficial: 64, imageBase: '', score: 0.60, signals: { visual: 0.60 } },
            ],
            _shortlist: [
              { id: 'base2-13', name: 'Venomoth', localId: '13', setId: 'base2', setName: 'Jungle', setOfficial: 64, imageBase: '', score: 0.88, signals: { visual: 0.88 } },
              { id: 'base2-29', name: 'Venomoth', localId: '29', setId: 'base2', setName: 'Jungle', setOfficial: 64, imageBase: '', score: 0.79, signals: { visual: 0.82 } },
            ],
          };
          const sibOut = v5.injectContextualSiblings(sibInput, { topK: 5 });

          // 3. image-enhance.js Gold-hue guard + cool-blue cast check
          function meanRgb(canvas) {
            const d = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, canvas.width, canvas.height).data;
            let r = 0, g = 0, b = 0;
            const n = canvas.width * canvas.height;
            for (let i = 0, p = 0; i < n; i++, p += 4) { r += d[p]; g += d[p + 1]; b += d[p + 2]; }
            return [r / n, g / n, b / n];
          }
          const goldCan = document.createElement('canvas');
          goldCan.width = 245; goldCan.height = 342;
          const gctx = goldCan.getContext('2d', { willReadFrequently: true });
          gctx.fillStyle = 'rgb(225, 190, 62)';
          gctx.fillRect(0, 0, 245, 342);
          gctx.strokeStyle = 'rgb(240, 210, 80)';
          gctx.lineWidth = 14;
          gctx.strokeRect(10, 10, 225, 322);
          gctx.fillStyle = 'rgb(170, 130, 38)';
          gctx.fillRect(26, 48, 192, 128);
          const goldOrigMean = meanRgb(goldCan);
          const goldEnhCan = v5.enhanceForRecognition(goldCan);
          const goldEnhMean = meanRgb(goldEnhCan);

          const coolCan = document.createElement('canvas');
          coolCan.width = 245; coolCan.height = 342;
          const cctx = coolCan.getContext('2d', { willReadFrequently: true });
          cctx.fillStyle = 'rgb(95, 145, 205)';
          cctx.fillRect(0, 0, 245, 342);
          cctx.strokeStyle = 'rgb(115, 175, 230)';
          cctx.lineWidth = 12;
          cctx.strokeRect(14, 14, 216, 314);
          cctx.fillStyle = 'rgb(70, 115, 170)';
          cctx.fillRect(30, 56, 184, 120);
          cctx.fillStyle = 'rgb(20, 30, 45)';
          cctx.fillRect(30, 265, 184, 30);
          const coolOrigMean = meanRgb(coolCan);
          const coolEnhCan = v5.enhanceForRecognition(coolCan);
          const coolEnhMean = meanRgb(coolEnhCan);

          return {
            status,
            refEmpty: { ids: refEmpty.candidates.map(c => c.id), topScore: refEmpty.candidates[0]?.score, lookAlikeWarning: refEmpty.lookAlikeWarning },
            refHolo: { top1: refHolo.candidates[0]?.id, suggestedFinish: refHolo.suggestedFinish, delta0: refHolo.candidates[0]?.signals?.refineFinish },
            refNorm: { top1: refNorm.candidates[0]?.id, suggestedFinish: refNorm.suggestedFinish, delta0: refNorm.candidates[0]?.signals?.refineFinish },
            refFirstEdNorm: { top1: refFirstEdNorm.candidates[0]?.id, suggestedFinish: refFirstEdNorm.suggestedFinish },
            refPartialSerial: { top1: refPartialSerial.candidates[0]?.id, serial: refPartialSerial.refinedBy.serial },
            refExactRescue: { top1: refExactRescue.candidates[0]?.id, refineSerial: refExactRescue.candidates[0]?.signals?.refineSerial },
            roots,
            sib: {
              candidates: sibOut.candidates.map(c => ({ id: c.id, name: c.name, score: c.score, matchContext: c.matchContext })),
              relatedSiblings: sibOut.relatedSiblings.map(r => ({ id: r.id, name: r.name, relation: r.relation, matchContext: r.matchContext })),
            },
            gold: {
              sameCanvas: goldEnhCan === goldCan,
              origMean: goldOrigMean,
              enhMean: goldEnhMean,
              thresholdsPresent: Boolean(v5.QUALITY_THRESHOLDS.goldP99RMin && v5.QUALITY_THRESHOLDS.goldWarmExcessMin),
            },
            cool: {
              origMean: coolOrigMean,
              enhMean: coolEnhMean,
            },
          };
        }"""
    )

    assert not page_errors, f"V5 harness page errors: {page_errors}"
    assert not local_404s, f"V5 harness local 404s: {local_404s}"
    assert not [e for e in console_errors if "favicon" not in e.lower()], f"V5 harness console errors: {console_errors}"
    page.close()

    assert mod_res["status"]["hasFinishBitmask"] is True, f"Expected hasFinishBitmask=True: {mod_res['status']}"
    assert mod_res["status"]["indexLoaded"] is True and mod_res["status"]["count"] == 21453
    assert mod_res["refEmpty"]["ids"] == ["base2-13", "base2-29"]
    assert mod_res["refEmpty"]["topScore"] == pytest.approx(0.78, abs=1e-5)
    assert mod_res["refEmpty"]["lookAlikeWarning"] is True
    assert mod_res["refHolo"]["top1"] == "base2-13" and mod_res["refHolo"]["suggestedFinish"] == "holofoil"
    assert mod_res["refHolo"]["delta0"] > 0
    assert mod_res["refNorm"]["top1"] == "base2-29" and mod_res["refNorm"]["suggestedFinish"] == "normal"
    assert mod_res["refNorm"]["delta0"] > 0
    assert mod_res["refFirstEdNorm"]["top1"] == "base2-29" and mod_res["refFirstEdNorm"]["suggestedFinish"] == "1stEditionNormal"
    assert mod_res["refPartialSerial"]["top1"] == "base2-29" and mod_res["refPartialSerial"]["serial"] == "29"
    assert mod_res["refExactRescue"]["top1"] == "bw4-51" and mod_res["refExactRescue"]["refineSerial"] == 1.0

    assert mod_res["roots"] == {
        "megaCharizardX": "charizard",
        "mistysMagikarp": "magikarp",
        "shiningMagikarp": "magikarp",
        "empty": "",
    }
    sib_cands = mod_res["sib"]["candidates"]
    sib_rel = mod_res["sib"]["relatedSiblings"]
    assert len(sib_cands) <= 5
    assert len({c["id"] for c in sib_cands}) == len(sib_cands), f"Duplicate IDs in browser siblings: {sib_cands}"
    assert sib_cands[0]["id"] == "base2-13" and sib_cands[0]["score"] == 0.88 and sib_cands[0]["matchContext"] == "top"
    assert sib_cands[1]["id"] == "base1-4" and sib_cands[1]["matchContext"] == "visual"
    assert "base3-5" not in [c["id"] for c in sib_cands] and "base5-8" not in [c["id"] for c in sib_cands]
    valid_ctx = {"same-artwork", "same-name", "same-species"}
    assert all(c["matchContext"] in valid_ctx for c in sib_cands[2:])
    assert 1 <= len(sib_rel) <= 6
    assert "base2-13" not in [r["id"] for r in sib_rel] and "base2-29" in [r["id"] for r in sib_rel]
    assert all(r["relation"] in valid_ctx and r["matchContext"] == r["relation"] for r in sib_rel)

    assert mod_res["gold"]["thresholdsPresent"] is True
    assert mod_res["gold"]["sameCanvas"] is True, f"Gold-hue guard unexpectedly modified gold card: {mod_res['gold']}"
    g_r, g_g, g_b = mod_res["gold"]["enhMean"]
    assert g_b < 75.0 and g_r > g_g > g_b + 80.0, f"Gold card RGB bleached: {mod_res['gold']}"
    c_or, _, c_ob = mod_res["cool"]["origMean"]
    c_er, _, c_eb = mod_res["cool"]["enhMean"]
    assert c_er > c_or + 20.0 and (c_eb - c_er) < (c_ob - c_or) - 15.0, (
        f"Cool-blue cast was not corrected in browser: {mod_res['cool']}"
    )

    # --- Part 2: Live PWA inline Refine Match bar UI & focus preservation ---
    pwa_page = ctx.new_page()
    pwa_console_errors, pwa_page_errors, pwa_local_404s = _attach_error_collectors(pwa_page, docs_server)

    pwa_page.goto(docs_server + "/?intro=0", wait_until="domcontentloaded", timeout=30000)
    pwa_page.wait_for_function(
        """() => {
          const b = document.querySelector('#settingsEngineModeBadge')?.textContent || '';
          const sub = document.querySelector('[data-engine-sub]')?.textContent || '';
          return /dinov3.*ready \\(wasm\\)/i.test(sub) || /dinov[23]/i.test(b) || /ready \\(wasm\\)/i.test(sub);
        }""",
        timeout=60000,
    )

    photo_path = ROOT / "benchmarks" / "raw_photos" / "rw2_art_02.jpg"
    if not photo_path.is_file():
        photo_path = _make_synthetic_card_photo(tmp_path / "v5_refine_synth.jpg")

    pwa_page.locator("#batchFileInput").set_input_files(str(photo_path))
    pwa_page.wait_for_selector("#scanQueueList [data-refine-bar]", timeout=45000)

    serial_inp = pwa_page.locator('#scanQueueList [data-qaction="refine-serial"]').first
    finish_sel = pwa_page.locator('#scanQueueList [data-qaction="refine-finish"]').first
    apply_btn = pwa_page.locator('#scanQueueList [data-qaction="refine-apply"]').first
    clear_btn = pwa_page.locator('#scanQueueList [data-qaction="refine-clear"]').first
    assert serial_inp.is_visible() and finish_sel.is_visible() and apply_btn.is_visible() and clear_btn.is_visible()

    orig_card_id = pwa_page.locator("#scanQueueList .review-card code").first.inner_text().strip()

    # Focus & type into serial input immediately while async pricing loads, verifying focus/value survival
    serial_inp.click()
    serial_inp.fill("")
    serial_inp.type("29/64")
    pwa_page.wait_for_timeout(1400)
    focus_state = pwa_page.evaluate(
        """() => {
          const active = document.activeElement;
          return {
            isSerialFocused: Boolean(active && active.matches('[data-qaction="refine-serial"]')),
            value: active ? active.value : null,
            selStart: active ? active.selectionStart : null,
          };
        }"""
    )
    assert focus_state["isSerialFocused"] is True, f"Focus lost on Refine serial input across async re-render: {focus_state}"
    assert focus_state["value"] == "29/64", f"Manual Refine serial input lost value: {focus_state}"
    assert focus_state["selStart"] == 5

    # Apply serial refinement -> narrows to base2-29 (#29/64) and shows data-refine-status badge
    apply_btn.click()
    pwa_page.wait_for_selector("#scanQueueList [data-refine-status]", timeout=10000)
    status_txt = pwa_page.locator("#scanQueueList [data-refine-status]").first.inner_text().strip()
    assert "29/64" in status_txt, f"Unexpected refine status badge: {status_txt!r}"
    assert pwa_page.locator("#scanQueueList .review-card code").first.inner_text().strip() == "base2-29"

    # Reset clears refinement and restores original match
    clear_btn.click()
    pwa_page.wait_for_timeout(250)
    assert pwa_page.locator("#scanQueueList [data-refine-status]").count() == 0
    assert serial_inp.input_value() == ""
    assert finish_sel.input_value() == "any"
    assert pwa_page.locator("#scanQueueList .review-card code").first.inner_text().strip() == orig_card_id

    # Finish filter disambiguation (Holo vs Non-Holo) on rw2_art_02.jpg (Venomoth base2-13 vs base2-29)
    if photo_path.name == "rw2_art_02.jpg":
        finish_sel.select_option("normal")
        pwa_page.wait_for_selector("#scanQueueList [data-refine-status]", timeout=10000)
        assert "Non-Holo" in pwa_page.locator("#scanQueueList [data-refine-status]").first.inner_text()
        assert pwa_page.locator("#scanQueueList .review-card code").first.inner_text().strip() == "base2-29"

        finish_sel.select_option("holofoil")
        pwa_page.wait_for_timeout(250)
        assert "Holofoil" in pwa_page.locator("#scanQueueList [data-refine-status]").first.inner_text()
        assert pwa_page.locator("#scanQueueList .review-card code").first.inner_text().strip() == "base2-13"

        clear_btn.click()
        pwa_page.wait_for_timeout(200)
        assert pwa_page.locator("#scanQueueList [data-refine-status]").count() == 0

    assert not pwa_page_errors, f"V5 PWA page errors: {pwa_page_errors}"
    assert not pwa_local_404s, f"V5 PWA local 404s: {pwa_local_404s}"
    assert not [e for e in pwa_console_errors if "favicon" not in e.lower()], (
        f"V5 PWA console errors: {pwa_console_errors}"
    )
    pwa_page.close()
    ctx.close()


def test_v6_catalog_foil_pricing_avif_and_classic_reprint_browser(docs_server: str, browser):
    """V6 real-Chromium check: 21,453 physical catalog (0 Pocket), foil-detector.js Python-JS parity,
    pricing.js outlier guard / normalizeFinishKey / WotC Unlimited default / 30th-c & cel25cc fallback,
    cardImageUrl .avif direct URL handling, and zero willReadFrequently / console / page / HTTP errors."""
    import base64
    import json
    import numpy as np
    import ml.foil_detector as py_fd

    # --- Build deterministic synthetic cards for Python-vs-JS foil-detector parity ---
    y_grid, x_grid = np.mgrid[0:342, 0:245]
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

    silv_arr = np.zeros((342, 245, 3), dtype=np.uint8)
    s_wave = 0.5 + 0.5 * np.sin((x_grid * 0.09) - (y_grid * 0.06))
    s_band = ((x_grid // 4 + y_grid // 4) % 2).astype(np.float32) * 0.25
    s_v = np.clip(55 + (0.65 * s_wave + s_band) * 165, 35, 232).astype(np.uint8)
    silv_arr[..., 0] = s_v
    silv_arr[..., 1] = np.clip(s_v.astype(int) + 2, 0, 234).astype(np.uint8)
    silv_arr[..., 2] = np.clip(s_v.astype(int) + 5, 0, 237).astype(np.uint8)

    norm_im = Image.new("RGB", (245, 342), (218, 198, 72))
    nd = ImageDraw.Draw(norm_im)
    nd.rectangle((14, 14, 230, 328), fill=(190, 92, 62))
    nd.rectangle((22, 46, 222, 170), fill=(108, 148, 186), outline=(50, 50, 50), width=3)
    for yy in range(195, 295, 16):
        nd.rectangle((28, yy, 212, yy + 5), fill=(25, 25, 25))
    nd.rectangle((24, 22, 160, 36), fill=(30, 30, 30))
    norm_arr = np.asarray(norm_im, dtype=np.uint8)

    blur_arr = np.full((342, 245, 3), 128, dtype=np.uint8)

    def _rgb_to_png_b64(arr: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    py_foil_expected = {
        "gold": py_fd.classify_foil(gold_arr),
        "silver": py_fd.classify_foil(silv_arr),
        "normal": py_fd.classify_foil(norm_arr),
        "uncertain": py_fd.classify_foil(blur_arr),
    }

    # --- Part 1: Module harness (catalog, foil-detector.js, pricing.js, card-verifier.js) ---
    ctx = browser.new_context(viewport={"width": 1280, "height": 840})
    page = ctx.new_page()
    console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
    console_warnings: list[str] = []
    page.on("console", lambda m: console_warnings.append(m.text) if m.type == "warning" else None)

    # Deterministic mock routes for external pricing APIs so pricing.js exercises buildFinishRecord cleanly
    page.route(
        "https://api.frankfurter.dev/**",
        lambda r: r.fulfill(
            status=200,
            content_type="application/json",
            headers={"Access-Control-Allow-Origin": "*"},
            body=json.dumps({"base": "EUR", "rates": {"USD": 1.10}}),
        ),
    )

    def _mock_tcgdex_card(route):
        url = route.request.url
        if url.endswith("/base1-4"):
            body = {
                "id": "base1-4",
                "name": "Charizard",
                "localId": "4",
                "set": {"id": "base1", "name": "Base Set"},
                "variants": {"holo": True, "normal": False, "reverse": False, "firstEdition": True},
                "pricing": {
                    "tcgplayer": {
                        "1st-edition-holofoil": {"marketPrice": 5000.0, "midPrice": 4800.0, "lowPrice": 4200.0},
                        "unlimited-holofoil": {"marketPrice": 350.0, "midPrice": 360.0, "lowPrice": 290.0},
                    },
                    "cardmarket": {"trend": 250.0, "avg30": 240.0, "low": 200.0},
                },
            }
            route.fulfill(
                status=200,
                content_type="application/json",
                headers={"Access-Control-Allow-Origin": "*"},
                body=json.dumps(body),
            )
        elif url.endswith("/v6-buyout-test"):
            body = {
                "id": "v6-buyout-test",
                "name": "Test Buyout Card",
                "localId": "1",
                "set": {"id": "test", "name": "Test Set"},
                "variants": {"holo": True, "normal": False, "reverse": False, "firstEdition": False},
                "pricing": {
                    "tcgplayer": {
                        "holofoil": {"marketPrice": 180.0, "midPrice": 30.0, "lowPrice": 25.0, "highPrice": 999.0},
                    },
                    "cardmarket": {"trend": 24.0, "avg30": 23.0, "low": 19.0},
                },
            }
            route.fulfill(
                status=200,
                content_type="application/json",
                headers={"Access-Control-Allow-Origin": "*"},
                body=json.dumps(body),
            )
        else:
            # Return empty TCGplayer pricing (like 30th-c-030 / cel25cc-CC010) to trigger tcgcsv-fallback.json.gz
            route.fulfill(
                status=200,
                content_type="application/json",
                headers={"Access-Control-Allow-Origin": "*"},
                body=json.dumps({"id": "fallback-card", "pricing": {}}),
            )

    page.route("https://api.tcgdex.net/v2/en/cards/**", _mock_tcgdex_card)
    page.route(
        f"{docs_server}/__harness_v6.html",
        lambda r: r.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="""<!doctype html><meta charset="utf-8"><script type="module">
              import { initScanner, getScannerStatus, searchCatalog } from '/js/scanner-engine.js';
              import {
                classifyFoil,
                scoreFinishCompatibility,
                FINISH_NORMAL,
                FINISH_HOLOFOIL,
                FINISH_REVERSE_HOLOFOIL,
              } from '/js/foil-detector.js';
              import {
                analyzeTcgplayerOutliers,
                normalizeFinishKey,
                lookupFallbackPrice,
                fetchCardPricing,
                formatPriceSourceStrip,
              } from '/js/pricing.js';
              import { verifyCandidates, clearVerifierCache } from '/js/card-verifier.js';
              window.__v6 = {
                initScanner,
                getScannerStatus,
                searchCatalog,
                classifyFoil,
                scoreFinishCompatibility,
                FINISH_NORMAL,
                FINISH_HOLOFOIL,
                FINISH_REVERSE_HOLOFOIL,
                analyzeTcgplayerOutliers,
                normalizeFinishKey,
                lookupFallbackPrice,
                fetchCardPricing,
                formatPriceSourceStrip,
                verifyCandidates,
                clearVerifierCache,
              };
            </script>""",
        ),
    )

    page.goto(f"{docs_server}/__harness_v6.html", wait_until="networkidle")
    mod_res = page.evaluate(
        """async ({ foilPngs }) => {
          const v6 = window.__v6;
          await v6.initScanner();
          const status = v6.getScannerStatus();

          // 1. Verify full 21,453 physical catalog & 0 Pocket cards via decompressed meta + searchCatalog
          const metaResp = await fetch('/data/cards-meta.json.gz');
          const metaText = await new Response(metaResp.body.pipeThrough(new DecompressionStream('gzip'))).text();
          const metaRows = JSON.parse(metaText);
          const pocketRe = /^(?:A\\d+[a-z]?|B\\d+[a-z]?|P-A)$/i;
          const pocketCount = metaRows.filter(r => pocketRe.test(String(r[3]))).length;
          const targetIds = ['30th-c-030', 'cel25cc-CC010', 'svp-085', 'swsh12.5gg-GG05', 'sm3.5-78', 'mep-030'];
          const foundCards = {};
          for (const id of targetIds) {
            const hits = v6.searchCatalog(id, 5);
            foundCards[id] = hits.find(c => c.id === id) || null;
          }

          // 2. foil-detector.js in-browser runtime (classifyFoil + scoreFinishCompatibility)
          async function b64ToCanvas(b64) {
            const bin = atob(b64);
            const u8 = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
            const bm = await createImageBitmap(new Blob([u8], { type: 'image/png' }));
            const c = document.createElement('canvas');
            c.width = bm.width; c.height = bm.height;
            c.getContext('2d', { willReadFrequently: true }).drawImage(bm, 0, 0);
            return c;
          }
          const canvases = {};
          const foilResults = {};
          for (const [k, b64] of Object.entries(foilPngs)) {
            canvases[k] = await b64ToCanvas(b64);
            foilResults[k] = v6.classifyFoil(canvases[k]);
          }
          const compat = {
            goldOnHolo: v6.scoreFinishCompatibility(foilResults.gold, v6.FINISH_HOLOFOIL),
            goldOnNormal: v6.scoreFinishCompatibility(foilResults.gold, v6.FINISH_NORMAL),
            goldOnBoth: v6.scoreFinishCompatibility(foilResults.gold, v6.FINISH_HOLOFOIL | v6.FINISH_NORMAL),
            normOnNormal: v6.scoreFinishCompatibility(foilResults.normal, v6.FINISH_NORMAL),
            normOnHolo: v6.scoreFinishCompatibility(foilResults.normal, v6.FINISH_HOLOFOIL),
            uncertainOnHolo: v6.scoreFinishCompatibility(foilResults.uncertain, v6.FINISH_HOLOFOIL),
            zeroMask: v6.scoreFinishCompatibility(foilResults.gold, 0),
          };

          // 3. pricing.js checks: normalizeFinishKey, analyzeTcgplayerOutliers, buildFinishRecord (via fetchCardPricing),
          //    WotC Unlimited default, formatPriceSourceStrip, and fallback lookup for 30th-c-030 / cel25cc-CC010
          const normKeys = {
            firstEdHolo: v6.normalizeFinishKey('1stEditionHolofoil'),
            revHolo: v6.normalizeFinishKey('reverseHolofoil'),
            nonHolo: v6.normalizeFinishKey('Non-Holo'),
            unlimHolo: v6.normalizeFinishKey('Unlimited Holo'),
            holoShort: v6.normalizeFinishKey('holo'),
          };
          const outliers = {
            marketSpike: v6.analyzeTcgplayerOutliers({ marketPrice: 200, midPrice: 40, lowPrice: 35 }),
            listingSpike: v6.analyzeTcgplayerOutliers({ marketPrice: 262.48, midPrice: 2749.99, lowPrice: 250 }),
            highAsk: v6.analyzeTcgplayerOutliers({ marketPrice: 5, midPrice: 5, highPrice: 999 }),
            healthy: v6.analyzeTcgplayerOutliers({ marketPrice: 20, midPrice: 22, lowPrice: 18, highPrice: 35 }),
          };

          const wotcBundle = await v6.fetchCardPricing(
            { id: 'base1-4', name: 'Charizard', localId: '4', setName: 'Base Set', finishMask: 10 },
            { forceRefresh: true },
          );
          const buyoutBundle = await v6.fetchCardPricing(
            { id: 'v6-buyout-test', name: 'Test Buyout Card', localId: '1', setName: 'Test Set', finishMask: 2 },
            { forceRefresh: true },
          );
          const buyoutStrip = v6.formatPriceSourceStrip(buyoutBundle, 'holofoil');

          const fb30th = await v6.lookupFallbackPrice({
            name: 'Magikarp',
            localId: '030',
            setName: '30th Classic Collection',
          });
          const fbCel25cc = await v6.lookupFallbackPrice({
            name: 'Shining Magikarp',
            localId: 'CC010',
            setName: 'Celebrations Classic Collection',
          });
          const bundle30th = await v6.fetchCardPricing(
            { id: '30th-c-030', name: 'Magikarp', localId: '030', setName: '30th Classic Collection', finishMask: 2 },
            { forceRefresh: true },
          );
          const strip30th = v6.formatPriceSourceStrip(bundle30th, bundle30th.defaultFinish);
          const bundleCel25cc = await v6.fetchCardPricing(
            { id: 'cel25cc-CC010', name: 'Shining Magikarp', localId: 'CC010', setName: 'Celebrations Classic Collection', finishMask: 2 },
            { forceRefresh: true },
          );
          const stripCel25cc = v6.formatPriceSourceStrip(bundleCel25cc, bundleCel25cc.defaultFinish);

          // 4. Classic reprint sameArtworkMode + rawQueryCanvas pre-WB metallic Gold-vs-Silver verifier check
          v6.clearVerifierCache();
          const verOut = await v6.verifyCandidates(
            canvases.gold,
            [
              { id: '30th-c-030', imageBase: 'https://img.cardcorpus.com/s1/480/5bccd6cad4bbba38e69439208b9fefd9.avif' },
              { id: 'cel25cc-CC010', imageBase: 'https://img.cardcorpus.com/s1/480/b55fcd76bd218b1a30e5ea57e8f45c4f.avif' },
            ],
            {
              rawQueryCanvas: canvases.gold,
              refCanvases: { '30th-c-030': canvases.gold, 'cel25cc-CC010': canvases.silver },
              sameArtworkMode: true,
            },
          );

          return {
            status,
            metaCount: metaRows.length,
            pocketCount,
            foundCards,
            foilResults,
            compat,
            normKeys,
            outliers,
            wotcBundle: {
              defaultFinish: wotcBundle.defaultFinish,
              availableFinishes: wotcBundle.availableFinishes,
              firstEdCmUsd: wotcBundle.byFinish['1st-edition-holofoil']?.cardmarketTrendUsd ?? null,
              firstEdCmScope: wotcBundle.byFinish['1st-edition-holofoil']?.cardmarketScope ?? null,
              unlimCmUsd: wotcBundle.byFinish['unlimited-holofoil']?.cardmarketTrendUsd ?? null,
              unlimCmScope: wotcBundle.byFinish['unlimited-holofoil']?.cardmarketScope ?? null,
            },
            buyoutBundle: {
              buyoutWarning: buyoutBundle.buyoutWarning,
              marketOutlier: buyoutBundle.byFinish.holofoil?.marketOutlier,
              highAskOutlier: buyoutBundle.byFinish.holofoil?.highAskOutlier,
              effectiveMarketUsd: buyoutBundle.byFinish.holofoil?.effectiveMarketUsd,
              strip: buyoutStrip,
            },
            fb30th: fb30th ? { key: fb30th.key, setMatched: fb30th.setMatched, prices: fb30th.entry.prices } : null,
            fbCel25cc: fbCel25cc ? { key: fbCel25cc.key, setMatched: fbCel25cc.setMatched, prices: fbCel25cc.entry.prices } : null,
            bundle30th: { source: bundle30th.sources.tcgplayer, defaultFinish: bundle30th.defaultFinish, strip: strip30th },
            bundleCel25cc: { source: bundleCel25cc.sources.tcgplayer, defaultFinish: bundleCel25cc.defaultFinish, strip: stripCel25cc },
            verOut,
          };
        }""",
        {
            "foilPngs": {
                "gold": _rgb_to_png_b64(gold_arr),
                "silver": _rgb_to_png_b64(silv_arr),
                "normal": _rgb_to_png_b64(norm_arr),
                "uncertain": _rgb_to_png_b64(blur_arr),
            }
        },
    )

    assert not page_errors, f"V6 harness page errors: {page_errors}"
    assert not local_404s, f"V6 harness local 404s: {local_404s}"
    assert not [e for e in console_errors if "favicon" not in e.lower()], f"V6 harness console errors: {console_errors}"
    wrf_mod = [w for w in console_warnings if "willreadfrequently" in w.lower()]
    assert not wrf_mod, f"V6 harness willReadFrequently warnings: {wrf_mod}"
    page.close()

    # Validate catalog assertions
    assert mod_res["status"]["indexLoaded"] is True
    assert mod_res["status"]["hasFinishBitmask"] is True
    assert mod_res["status"]["count"] == 21453
    assert mod_res["status"]["version"] == "3.0.0"
    assert mod_res["status"]["patchTokenStart"] == 5
    assert mod_res["status"]["fusionVersion"] == "8.0.0"
    assert mod_res["metaCount"] == 21453
    assert mod_res["pocketCount"] == 0
    for cid in ("30th-c-030", "cel25cc-CC010", "svp-085", "swsh12.5gg-GG05", "sm3.5-78", "mep-030"):
        assert mod_res["foundCards"][cid] is not None, f"Missing {cid} from browser searchCatalog"

    # Validate foil-detector.js behavior + Python-vs-JS numeric parity (< 1e-4)
    for k in ("gold", "silver", "normal", "uncertain"):
        py_r = py_foil_expected[k]
        js_r = mod_res["foilResults"][k]
        assert js_r["predictedFinish"] == py_r["predictedFinish"], f"Foil pred mismatch for {k}: {js_r} vs {py_r}"
        for field in (
            "isHoloLikelihood",
            "isReverseLikelihood",
            "goldMetallicScore",
            "silverMetallicScore",
            "confidence",
            "glareFraction",
        ):
            assert abs(float(js_r[field]) - float(py_r[field])) < 1e-4, (
                f"Foil parity drift for {k}.{field}: js={js_r[field]} vs py={py_r[field]}"
            )
    assert mod_res["compat"]["goldOnHolo"] > 0.5
    assert mod_res["compat"]["goldOnNormal"] < -0.5
    assert mod_res["compat"]["goldOnBoth"] == 0.0
    assert mod_res["compat"]["normOnNormal"] > 0.2
    assert mod_res["compat"]["normOnHolo"] < -0.2
    assert mod_res["compat"]["uncertainOnHolo"] == 0.0
    assert mod_res["compat"]["zeroMask"] == 0.0

    # Validate pricing.js assertions
    assert mod_res["normKeys"] == {
        "firstEdHolo": "1st-edition-holofoil",
        "revHolo": "reverse-holofoil",
        "nonHolo": "normal",
        "unlimHolo": "unlimited-holofoil",
        "holoShort": "holofoil",
    }
    assert mod_res["outliers"]["marketSpike"]["marketOutlier"] is True
    assert mod_res["outliers"]["marketSpike"]["buyoutWarning"] is True
    assert mod_res["outliers"]["marketSpike"]["effectiveTcgUsd"] == 40.0
    assert mod_res["outliers"]["listingSpike"]["listingSpikeWarning"] is True
    assert mod_res["outliers"]["listingSpike"]["effectiveTcgUsd"] == 262.48
    assert mod_res["outliers"]["highAsk"]["highAskOutlier"] is True
    assert mod_res["outliers"]["healthy"]["buyoutWarning"] is False
    assert mod_res["outliers"]["healthy"]["effectiveTcgUsd"] == 20.0

    assert mod_res["wotcBundle"]["defaultFinish"] == "unlimited-holofoil", (
        f"WotC card must default to Unlimited, not 1st Edition: {mod_res['wotcBundle']}"
    )
    assert mod_res["wotcBundle"]["firstEdCmUsd"] is None
    assert mod_res["wotcBundle"]["firstEdCmScope"] == "blended-non-edition"
    assert mod_res["wotcBundle"]["unlimCmUsd"] == pytest.approx(275.0, abs=0.01)
    assert mod_res["wotcBundle"]["unlimCmScope"] == "exact"

    assert mod_res["buyoutBundle"]["buyoutWarning"] is True
    assert mod_res["buyoutBundle"]["marketOutlier"] is True
    assert mod_res["buyoutBundle"]["highAskOutlier"] is True
    assert mod_res["buyoutBundle"]["effectiveMarketUsd"] == 30.0
    assert "Outlier guard" in mod_res["buyoutBundle"]["strip"] and "$30.00 USD" in mod_res["buyoutBundle"]["strip"]

    assert mod_res["fb30th"] is not None and mod_res["fb30th"]["setMatched"] is True
    assert mod_res["fbCel25cc"] is not None and mod_res["fbCel25cc"]["setMatched"] is True
    assert mod_res["bundle30th"]["source"] == "tcgcsv-fallback"
    assert "TCGCSV Fallback (USD)" in mod_res["bundle30th"]["strip"]
    assert mod_res["bundleCel25cc"]["source"] == "tcgcsv-fallback"
    assert "TCGCSV Fallback (USD)" in mod_res["bundleCel25cc"]["strip"]

    # Validate Classic reprint verifier scores gold ref > silver ref on gold query
    assert mod_res["verOut"][0]["ok"] is True and mod_res["verOut"][1]["ok"] is True
    assert mod_res["verOut"][0]["score"] > mod_res["verOut"][1]["score"], (
        f"Expected gold ref to beat silver ref in Classic reprint verifier: {mod_res['verOut']}"
    )

    # --- Part 2: Live PWA cardImageUrl .avif direct URL verification ---
    pwa_page = ctx.new_page()
    pwa_console_errors, pwa_page_errors, pwa_local_404s = _attach_error_collectors(pwa_page, docs_server)
    pwa_warnings: list[str] = []
    pwa_page.on("console", lambda m: pwa_warnings.append(m.text) if m.type == "warning" else None)

    tiny_svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="14"><rect width="10" height="14" fill="#1e293b"/></svg>'
    pwa_page.route(
        "https://img.cardcorpus.com/**",
        lambda r: r.fulfill(status=200, content_type="image/svg+xml", body=tiny_svg),
    )
    pwa_page.route(
        "https://assets.tcgdex.net/**",
        lambda r: r.fulfill(status=200, content_type="image/svg+xml", body=tiny_svg),
    )

    pwa_page.goto(docs_server + "/?intro=0", wait_until="domcontentloaded", timeout=30000)
    pwa_page.wait_for_function(
        """() => {
          const txt = (document.querySelector('#settingsIndexCount')?.textContent || '').trim();
          return txt.includes('21,453') || txt.includes('21453');
        }""",
        timeout=30000,
    )

    # Open catalog search modal and verify .avif URLs are used directly (NO /low.webp appended)
    pwa_page.locator("#manualAddScanBtn").click()
    pwa_page.wait_for_selector("#searchModal:not(.hidden)", timeout=5000)

    pwa_page.locator("#catalogSearchInput").fill("30th-c-030")
    pwa_page.wait_for_selector("#catalogSearchResults img", timeout=5000)
    avif_src_30th = pwa_page.locator("#catalogSearchResults img").first.get_attribute("src")
    assert avif_src_30th is not None
    assert avif_src_30th.startswith("https://img.cardcorpus.com/") and avif_src_30th.endswith(".avif"), (
        f"Expected direct .avif URL for 30th-c-030 without /low.webp, got: {avif_src_30th!r}"
    )
    assert "/low.webp" not in avif_src_30th

    pwa_page.locator("#catalogSearchInput").fill("cel25cc-CC010")
    pwa_page.wait_for_function(
        """() => {
          const img = document.querySelector('#catalogSearchResults img');
          return img && /b55fcd76bd218b1a30e5ea57e8f45c4f\\.avif$/i.test(img.getAttribute('src') || '');
        }""",
        timeout=5000,
    )
    avif_src_cel = pwa_page.locator("#catalogSearchResults img").first.get_attribute("src")
    assert avif_src_cel.endswith(".avif") and "/low.webp" not in avif_src_cel

    # Verify standard TCGdex base URL still appends /low.webp
    pwa_page.locator("#catalogSearchInput").fill("base1-4")
    pwa_page.wait_for_function(
        """() => {
          const img = document.querySelector('#catalogSearchResults img');
          return img && /assets\\.tcgdex\\.net\\/en\\/base\\/base1\\/4\\/low\\.webp$/i.test(img.getAttribute('src') || '');
        }""",
        timeout=5000,
    )

    assert not pwa_page_errors, f"V6 PWA page errors: {pwa_page_errors}"
    assert not pwa_local_404s, f"V6 PWA local 404s: {pwa_local_404s}"
    assert not [e for e in pwa_console_errors if "favicon" not in e.lower()], (
        f"V6 PWA console errors: {pwa_console_errors}"
    )
    wrf_pwa = [w for w in pwa_warnings if "willreadfrequently" in w.lower()]
    assert not wrf_pwa, f"V6 PWA willReadFrequently warnings: {wrf_pwa}"
    pwa_page.close()
    ctx.close()


def test_v10_variant_pricing_capture_confirm_and_clean_settings(docs_server: str, browser):
    """V10 E2E check: sv08.5-001 4-finish distinct productIds + Master Ball deep-links,
    sv03-223 single holofoil print, computeThumbL1Diff & GreenRingCamera captured banner state,
    and clean Settings / zero-scroll-carry / zero-mobile-canvas on 390x844 and 1440x900."""
    import json

    # --- Part 1: Deterministic module harness (zero external network dependency) ---
    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    page = ctx.new_page()
    console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)

    sv085_mock = {
        "id": "sv08.5-001",
        "name": "Exeggcute",
        "localId": "001",
        "set": {"id": "sv08.5", "name": "Prismatic Evolutions"},
        "variants": {"normal": True, "reverse": True, "holo": False, "firstEdition": False},
        "variants_detailed": [
            {"variantId": "sv08.5-001-normal", "type": "normal", "size": "standard"},
            {"variantId": "sv08.5-001-reverse", "type": "reverse", "size": "standard"},
            {
                "variantId": "sv08.5-001-pokeball",
                "type": "reverse",
                "foil": "pokeball",
                "size": "standard",
                "thirdParty": {"tcgplayer": 610536},
                "pricing": {
                    "tcgplayer": {
                        "reverse-holofoil": {
                            "productId": 610536,
                            "marketPrice": 1.25,
                            "lowPrice": 0.90,
                            "midPrice": 1.40,
                            "highPrice": 3.00,
                        }
                    }
                },
            },
            {
                "variantId": "sv08.5-001-masterball",
                "type": "reverse",
                "foil": "masterball",
                "size": "standard",
                "thirdParty": {"tcgplayer": 610637},
                "pricing": {
                    "tcgplayer": {
                        "reverse-holofoil": {
                            "productId": 610637,
                            "marketPrice": 28.50,
                            "lowPrice": 24.00,
                            "midPrice": 30.00,
                            "highPrice": 45.00,
                        }
                    }
                },
            },
        ],
        "pricing": {
            "tcgplayer": {
                "normal": {
                    "productId": 610356,
                    "marketPrice": 0.12,
                    "lowPrice": 0.05,
                    "midPrice": 0.20,
                    "highPrice": 1.00,
                },
                "reverse-holofoil": {
                    "productId": 610356,
                    "marketPrice": 0.35,
                    "lowPrice": 0.15,
                    "midPrice": 0.45,
                    "highPrice": 1.50,
                },
            },
            "cardmarket": {"trend": 0.10, "avg30": 0.12, "low": 0.02, "trend-holo": 0.30},
        },
    }
    sv03_mock = {
        "id": "sv03-223",
        "name": "Charizard ex",
        "localId": "223",
        "set": {"id": "sv03", "name": "Obsidian Flames"},
        "variants": {"normal": False, "reverse": False, "holo": True, "firstEdition": False},
        "variants_detailed": [
            {"variantId": "sv03-223-holo", "type": "holo", "size": "standard"},
        ],
        "pricing": {
            "tcgplayer": {
                "holofoil": {
                    "productId": 509986,
                    "marketPrice": 52.00,
                    "lowPrice": 46.00,
                    "midPrice": 55.00,
                    "highPrice": 79.00,
                }
            },
            "cardmarket": {"trend": 48.00, "avg30": 47.00, "low": 39.00},
        },
    }

    page.route(
        "https://api.frankfurter.dev/**",
        lambda r: r.fulfill(
            status=200,
            content_type="application/json",
            body='{"amount":1.0,"base":"EUR","date":"2026-01-01","rates":{"USD":1.08}}',
        ),
    )
    page.route(
        "https://api.tcgdex.net/v2/en/cards/sv08.5-001",
        lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps(sv085_mock)),
    )
    page.route(
        "https://api.tcgdex.net/v2/en/cards/sv03-223",
        lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps(sv03_mock)),
    )

    page.route(
        f"{docs_server}/__harness_v10.html",
        lambda r: r.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="""<!doctype html><meta charset="utf-8">
            <div id="overlay" data-ring-state="idle">
              <span id="pill" data-ring-state="idle"></span>
              <div id="banner" hidden>Scan Captured</div>
            </div>
            <video id="vid"></video>
            <script type="module">
              import { fetchCardPricing } from './js/pricing.js?v=15';
              import { buildDeepLinks } from './js/deep-links.js?v=15';
              import { GreenRingCamera, computeThumbL1Diff } from './js/camera.js?v=15';
              window.__v10 = { fetchCardPricing, buildDeepLinks, GreenRingCamera, computeThumbL1Diff };
            </script>""",
        ),
    )
    page.goto(f"{docs_server}/__harness_v10.html", wait_until="networkidle")
    res = page.evaluate(
        """async () => {
          const { fetchCardPricing, buildDeepLinks, GreenRingCamera, computeThumbL1Diff } = window.__v10;
          const bSv085 = await fetchCardPricing(
            { id: 'sv08.5-001', name: 'Exeggcute', localId: '001', setName: 'Prismatic Evolutions', finishMask: 7 },
            { forceRefresh: true }
          );
          const linksMb = buildDeepLinks(
            { name: 'Exeggcute', localId: '001', setName: 'Prismatic Evolutions' },
            bSv085,
            'masterball-holofoil'
          );
          const bSv03 = await fetchCardPricing(
            { id: 'sv03-223', name: 'Charizard ex', localId: '223', setName: 'Obsidian Flames', finishMask: 6 },
            { forceRefresh: true }
          );

          const frameA = new Uint8Array(352).fill(40);
          const frameSame = new Uint8Array(352).fill(40);
          const frameSwap = new Uint8Array(352).fill(180);
          const diffSame = computeThumbL1Diff(frameA, frameSame);
          const diffSwap = computeThumbL1Diff(frameA, frameSwap);

          const overlayEl = document.getElementById('overlay');
          const statusPillEl = document.getElementById('pill');
          const bannerEl = document.getElementById('banner');
          const videoEl = document.getElementById('vid');
          let lastState = null;
          const cam = new GreenRingCamera({
            videoEl,
            overlayEl,
            statusPillEl,
            onCapture: () => {},
            onStateChange: (s) => {
              lastState = s;
              bannerEl.hidden = !(s.active && s.quality === 'captured');
            },
          });
          cam.active = true;
          cam._enterCapturedState('camera-auto');
          const camSnap = {
            qualityState: cam.qualityState,
            overlayState: overlayEl.dataset.ringState,
            pillState: statusPillEl.dataset.ringState,
            bannerHidden: bannerEl.hidden,
            lastQuality: lastState?.quality,
          };
          cam.active = false;
          if (cam._captureConfirmTimer !== null) {
            clearTimeout(cam._captureConfirmTimer);
            cam._captureConfirmTimer = null;
          }

          return {
            sv085: {
              finishes: bSv085.availableFinishes,
              pids: {
                normal: bSv085.byFinish['normal']?.tcgplayerProductId ?? null,
                reverse: bSv085.byFinish['reverse-holofoil']?.tcgplayerProductId ?? null,
                pokeball: bSv085.byFinish['pokeball-holofoil']?.tcgplayerProductId ?? null,
                masterball: bSv085.byFinish['masterball-holofoil']?.tcgplayerProductId ?? null,
              },
            },
            linksMb,
            sv03Finishes: bSv03.availableFinishes,
            diffSame,
            diffSwap,
            camSnap,
          };
        }"""
    )

    assert not page_errors, f"V10 harness page errors: {page_errors}"
    assert not local_404s, f"V10 harness local 404s: {local_404s}"
    assert not [e for e in console_errors if "favicon" not in e.lower()], (
        f"V10 harness console errors: {console_errors}"
    )
    page.close()
    ctx.close()

    assert set(res["sv085"]["finishes"]) == {
        "normal",
        "reverse-holofoil",
        "pokeball-holofoil",
        "masterball-holofoil",
    }, f"Expected 4 finishes on sv08.5-001, got {res['sv085']}"
    assert res["sv085"]["pids"] == {
        "normal": 610356,
        "reverse": 610356,
        "pokeball": 610536,
        "masterball": 610637,
    }, f"Unexpected sv08.5-001 productIds: {res['sv085']['pids']}"
    assert "product/610637" in res["linksMb"]["tcgplayer"], res["linksMb"]
    assert "Master%20Ball" in res["linksMb"]["ebaySold"], res["linksMb"]
    assert "Master%20Ball" in res["linksMb"]["priceCharting"], res["linksMb"]
    assert res["sv03Finishes"] == ["holofoil"], f"Expected strictly ['holofoil'] for sv03-223, got {res['sv03Finishes']}"
    assert res["diffSame"] == 0, f"Expected 0 L1 diff for identical frames, got {res['diffSame']}"
    assert res["diffSwap"] > 26, f"Expected > 26 L1 diff for swapped frames, got {res['diffSwap']}"
    assert res["camSnap"] == {
        "qualityState": "captured",
        "overlayState": "captured",
        "pillState": "captured",
        "bannerHidden": False,
        "lastQuality": "captured",
    }, f"Unexpected GreenRingCamera captured state: {res['camSnap']}"

    # --- Part 2: Live PWA navigation, clean Settings, scroll reset & mobile canvas checks ---
    for vp, label in [({"width": 390, "height": 844}, "mobile"), ({"width": 1440, "height": 900}, "desktop")]:
        pctx = browser.new_context(viewport=vp, is_mobile=(label == "mobile"), has_touch=(label == "mobile"))
        ppage = pctx.new_page()
        p_console_errors, p_page_errors, p_local_404s = _attach_error_collectors(ppage, docs_server)
        ppage.route(
            "https://api.frankfurter.dev/**",
            lambda r: r.fulfill(
                status=200,
                content_type="application/json",
                body='{"amount":1.0,"base":"EUR","date":"2026-01-01","rates":{"USD":1.08}}',
            ),
        )
        ppage.goto(docs_server + "/?intro=0", wait_until="domcontentloaded", timeout=30000)
        ppage.wait_for_function(
            """() => {
              const txt = (document.querySelector('#settingsIndexCount')?.textContent || '').trim();
              return txt.includes('21,453') || txt.includes('21453');
            }""",
            timeout=30000,
        )
        ppage.wait_for_timeout(200)

        for tab_id in ("portfolio", "condition", "settings", "scan"):
            ppage.evaluate("() => window.scrollTo(0, 320)")
            assert _click_tab(ppage, tab_id), f"Could not click tab {tab_id} on {label}"
            ppage.wait_for_timeout(150)
            scroll_y = ppage.evaluate("() => window.scrollY")
            assert scroll_y == 0, f"Expected window.scrollY === 0 on {tab_id} ({label}), got {scroll_y}"
            _assert_no_horizontal_overflow(ppage, f"v10-{tab_id}-{label}")
            if tab_id == "settings":
                settings_info = ppage.evaluate(
                    """() => {
                      const cards = Array.from(document.querySelectorAll('#tab-settings .settings-card'))
                        .filter(el => el.offsetParent !== null)
                        .map(el => el.querySelector('.card-title')?.textContent?.trim());
                      return {
                        cards,
                        drawers: {
                          pricing: Boolean(document.getElementById('settingsPricingDrawer')?.open),
                          keys: Boolean(document.getElementById('settingsKeysDrawer')?.open),
                          benchmarks: Boolean(document.getElementById('settingsBenchmarksDrawer')?.open),
                        },
                      };
                    }"""
                )
                assert settings_info["cards"] == ["Vision Engine", "Storage & Data"], (
                    f"Unexpected visible Settings cards ({label}): {settings_info['cards']}"
                )
                assert settings_info["drawers"] == {
                    "pricing": False,
                    "keys": False,
                    "benchmarks": False,
                }, f"Expected all 3 Settings drawers closed by default ({label}): {settings_info['drawers']}"

        if label == "mobile":
            canvas_counts = ppage.evaluate(
                """() => ({
                  dockCanvas: document.querySelectorAll('.dock-canvas').length,
                  fxCanvas: document.querySelectorAll('.fx-canvas').length,
                })"""
            )
            assert canvas_counts == {"dockCanvas": 0, "fxCanvas": 0}, (
                f"Expected 0 .dock-canvas and 0 .fx-canvas on mobile, got {canvas_counts}"
            )

        assert not p_page_errors, f"V10 PWA page errors ({label}): {p_page_errors}"
        assert not p_local_404s, f"V10 PWA local 404s ({label}): {p_local_404s}"
        assert not [e for e in p_console_errors if "favicon" not in e.lower()], (
            f"V10 PWA console errors ({label}): {p_console_errors}"
        )
        ppage.close()
        pctx.close()


def test_v11_collectr_dark_ui_lightweight_boot_binder_grid_and_auto_foil(docs_server: str, browser):
    """V11 real-Chromium verification: zero MP4/Fredoka/scene/canvas bloat on normal boot,
    Collectr obsidian theme + rectangular scanner, List<->Binder Grid toggle, and
    browser ESM computeSuggestedFinish auto-foil mapping."""
    for viewport, label, is_mobile in (
        ({"width": 390, "height": 844}, "mobile", True),
        ({"width": 1440, "height": 900}, "desktop", False),
    ):
        ctx = browser.new_context(viewport=viewport, is_mobile=is_mobile, has_touch=is_mobile)
        page = ctx.new_page()
        console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
        reqs: list[str] = []
        page.on("request", lambda r: reqs.append(r.url))

        # Normal launch (NO ?intro=0!) — must NOT load MP4, Fredoka, or meadow wallpapers
        page.goto(docs_server + "/", wait_until="domcontentloaded", timeout=30000)
        page.wait_for_selector("#tab-scan", timeout=15000)
        page.wait_for_timeout(450)

        heavy_reqs = [u for u in reqs if any(k in u.lower() for k in (".mp4", "fredoka", "scene-wide", "scene-tall"))]
        assert not heavy_reqs, f"Unexpected heavy startup assets on {label}: {heavy_reqs}"

        ui = page.evaluate(
            """() => {
              const vf = document.getElementById('viewfinderStage');
              const vfRect = vf?.getBoundingClientRect();
              const vfStyle = vf ? getComputedStyle(vf) : null;
              const bodyBg = getComputedStyle(document.body).backgroundColor;
              return {
                hasIntro: Boolean(document.querySelector('.intro')),
                dockCanvas: document.querySelectorAll('.dock-canvas').length,
                fxCanvas: document.querySelectorAll('.fx-canvas').length,
                bodyBg,
                vfRadius: vfStyle ? parseFloat(vfStyle.borderTopLeftRadius) : 999,
                vfW: vfRect ? vfRect.width : 0,
                vfH: vfRect ? vfRect.height : 0,
              };
            }"""
        )
        assert ui["hasIntro"] is False, f"Intro should be opt-in only on normal launch ({label})"
        assert ui["dockCanvas"] == 0 and ui["fxCanvas"] == 0, f"Expected 0 canvases on {label}, got {ui}"
        assert ui["bodyBg"] == "rgb(11, 14, 20)", f"Expected Collectr obsidian bg on {label}, got {ui['bodyBg']}"
        assert ui["vfRadius"] < 30, f"Expected rectangular viewfinder (radius < 30px) on {label}, got {ui['vfRadius']}"
        assert abs(ui["vfW"] - ui["vfH"]) <= 4, f"Expected square viewfinder on {label}, got {ui['vfW']}x{ui['vfH']}"

        for tab_id in ("portfolio", "condition", "settings", "scan"):
            assert _click_tab(page, tab_id), f"Failed to click {tab_id} ({label})"
            page.wait_for_timeout(120)
            _assert_no_horizontal_overflow(page, f"v11-{tab_id}-{label}")

        # Toggle Portfolio List <-> Binder Grid
        assert _click_tab(page, "portfolio")
        page.wait_for_timeout(100)
        page.locator('#portfolioViewToggle button[data-view-mode="grid"]').click()
        assert page.locator("#portfolioList.is-grid-view").count() == 1
        _assert_no_horizontal_overflow(page, f"v11-portfolio-grid-{label}")
        page.locator('#portfolioViewToggle button[data-view-mode="list"]').click()
        assert page.locator("#portfolioList.is-grid-view").count() == 0

        assert not page_errors, f"V11 page errors ({label}): {page_errors}"
        assert not local_404s, f"V11 404s ({label}): {local_404s}"
        assert not [e for e in console_errors if "favicon" not in e.lower()], f"V11 console errors ({label}): {console_errors}"
        ctx.close()

    # Verify browser ESM computeSuggestedFinish auto-foil dual parity
    ctx = browser.new_context(viewport={"width": 1024, "height": 768})
    page = ctx.new_page()
    page.goto(docs_server + "/?intro=0", wait_until="domcontentloaded", timeout=30000)
    res = page.evaluate(
        """async () => {
          const se = await import('/js/scanner-engine.js?v=13');
          return {
            normRevWithHolo: se.computeSuggestedFinish(null, 1 | 4, { predictedFinish: 'holofoil', confidence: 0.72 }),
            normRevWithRev: se.computeSuggestedFinish(null, 1 | 4, { predictedFinish: 'reverse-holofoil', confidence: 0.65 }),
            allWithNormal: se.computeSuggestedFinish(null, 1 | 2 | 4, { predictedFinish: 'normal', confidence: 0.80 }),
            normHoloWithHolo: se.computeSuggestedFinish(null, 1 | 2, { predictedFinish: 'holofoil', confidence: 0.75 }),
            uncertainFallback: se.computeSuggestedFinish(null, 1 | 4, { predictedFinish: 'uncertain', confidence: 0.90 }),
          };
        }"""
    )
    ctx.close()
    assert res == {
        "normRevWithHolo": "reverseHolofoil",
        "normRevWithRev": "reverseHolofoil",
        "allWithNormal": "normal",
        "normHoloWithHolo": "holofoil",
        "uncertainFallback": "normal",
    }, f"Unexpected computeSuggestedFinish auto-foil results: {res}"


def test_v12_autocapture_visual_hero_review_confirm_and_3d_viewer(docs_server: str, browser, tmp_path: Path):
    """V12 real-Chromium check: bright emerald Auto ON/OFF toggle, price-first Review Card
    with serial chip, finish/foil row, hero Ungraded Market USD price, match confirmation,
    visual Next Best Cards, variant-specific links, and interactive 3D Card / Photo modal."""
    photo_path = ROOT / "benchmarks" / "raw_photos" / "rw_edo_01.jpg"
    if not photo_path.is_file():
        photo_path = _make_synthetic_card_photo(tmp_path / "v12_card.jpg")

    for viewport, label, is_mobile in (
        ({"width": 390, "height": 844}, "mobile", True),
        ({"width": 1440, "height": 900}, "desktop", False),
    ):
        ctx = browser.new_context(viewport=viewport, is_mobile=is_mobile, has_touch=is_mobile)
        page = ctx.new_page()
        console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
        page.goto(docs_server + "/", wait_until="domcontentloaded", timeout=30000)
        page.wait_for_selector("#autoCaptureLabel", timeout=15000)

        # Wait for DINOv3 WASM model ready
        page.wait_for_function(
            """() => {
              const sub = document.querySelector('[data-engine-sub]')?.textContent || '';
              return /dinov3.*ready \\(wasm\\)/i.test(sub) || /ready \\(wasm\\)/i.test(sub);
            }""",
            timeout=60000,
        )

        # 1. Auto-Capture bright emerald toggle ON -> OFF
        lbl = page.locator("#autoCaptureLabel")
        lbl.click()
        page.wait_for_function(
            "() => getComputedStyle(document.getElementById('autoCaptureLabel')).backgroundColor === 'rgb(16, 185, 129)'",
            timeout=2000,
        )
        auto_on = page.evaluate(
            """() => {
              const el = document.getElementById('autoCaptureLabel');
              return {
                checked: Boolean(document.getElementById('autoCaptureToggle')?.checked),
                hasClass: Boolean(el?.classList.contains('is-auto-on')),
                text: document.getElementById('autoCaptureText')?.textContent?.trim(),
                bg: el ? getComputedStyle(el).backgroundColor : '',
              };
            }"""
        )
        assert auto_on == {
            "checked": True,
            "hasClass": True,
            "text": "Auto ON",
            "bg": "rgb(16, 185, 129)",
        }, f"Unexpected Auto ON state ({label}): {auto_on}"

        lbl.click()
        page.wait_for_timeout(120)
        assert page.locator("#autoCaptureText").inner_text().strip() == "Auto OFF"
        assert not page.locator("#autoCaptureLabel.is-auto-on").count()

        # 2. Upload card & verify price-first V12 Review Card hierarchy
        page.locator("#batchFileInput").set_input_files(str(photo_path))
        page.wait_for_selector('#scanQueueList [data-q="hero-price"]', timeout=45000)
        page.wait_for_timeout(1200)

        review = page.evaluate(
            """() => ({
              heroPrice: document.querySelector('[data-q="hero-price"]')?.textContent?.trim() || '',
              heroCaption: document.querySelector('[data-q="hero-price-caption"]')?.textContent?.trim() || '',
              serialChip: document.querySelector('[data-q="serial-chip"]')?.textContent?.trim() || '',
              confirmText: document.querySelector('[data-q="confirm-bar"]')?.textContent?.trim() || '',
              linksLabel: document.querySelector('[data-q="links-variant-label"]')?.textContent?.trim() || '',
              altThumbs: document.querySelectorAll('#scanQueueList .alt-card-thumb').length,
              hasLinks: ['tcgplayer', 'ebay', 'pc'].every(k => Boolean(document.querySelector(`[data-link="${k}"]`))),
            })"""
        )
        assert "Ungraded Market" in review["heroCaption"], f"Missing Ungraded Market caption: {review}"
        assert review["serialChip"].startswith(("Serial", "✓ Serial")), f"Missing serial chip: {review}"
        assert "Is this the right card?" in review["confirmText"], f"Missing match confirm prompt: {review}"
        assert review["linksLabel"].startswith("Check "), f"Missing variant links label: {review}"
        assert review["hasLinks"] is True, f"Missing marketplace deep links: {review}"
        assert review["altThumbs"] >= 1, f"Expected visual next best cards with thumbs: {review}"
        _assert_no_horizontal_overflow(page, f"v12-review-{label}")

        # 3. Confirm match -> Change card focuses/highlights refine bar
        page.locator('#scanQueueList [data-qaction="confirm-match"]').first.click()
        page.wait_for_timeout(120)
        assert "Right card confirmed" in page.locator('#scanQueueList [data-q="confirm-bar"]').first.inner_text()
        page.locator('#scanQueueList [data-qaction="change-card"]').first.click()
        page.wait_for_timeout(260)
        assert page.locator('#scanQueueList [data-refine-bar].is-changing-focus').count() >= 1

        # 4. Interactive 3D Card Viewer + Your Photo Lightbox
        page.locator('#scanQueueList [data-qaction="inspect-3d"]').first.click()
        page.wait_for_selector("#card3dModal:not([hidden])", timeout=10000)
        page.wait_for_timeout(150)

        stage_box = page.locator('#card3dModal [data-3d="stage"]').bounding_box()
        assert stage_box is not None
        cx = stage_box["x"] + stage_box["width"] / 2
        cy = stage_box["y"] + stage_box["height"] / 2
        page.mouse.move(cx, cy)
        page.mouse.down()
        page.mouse.move(cx + 80, cy - 50, steps=4)
        tilted = page.locator('#card3dModal [data-3d="card"]').evaluate("el => el.style.transform")
        page.mouse.up()
        assert "rotateX(" in tilted and "rotateY(" in tilted, f"Expected 3D tilt transform, got {tilted!r}"

        page.locator('#card3dModal [data-3d-action="flip"]').click()
        page.wait_for_timeout(120)
        assert page.locator('#card3dModal [data-3d="card"].is-flipped').count() == 1

        page.locator('#card3dModal [data-3d-zoom="2"]').click()
        page.wait_for_timeout(100)
        zoomed_tf = page.locator('#card3dModal [data-3d="card"]').evaluate("el => el.style.transform")
        assert "scale(2" in zoomed_tf, f"Expected 2x zoom scale, got {zoomed_tf!r}"

        page.locator('#card3dModal [data-3d-mode="photo"]').click()
        page.wait_for_timeout(120)
        photo_src = page.locator('#card3dModal [data-3d="photo-img"]').get_attribute("src") or ""
        assert photo_src.startswith("data:image"), f"Expected scanned photo data URL, got {photo_src[:40]!r}"
        _assert_no_horizontal_overflow(page, f"v12-3d-modal-{label}")

        page.keyboard.press("Escape")
        page.wait_for_timeout(120)
        assert page.locator("#card3dModal:not([hidden])").count() == 0

        assert not page_errors, f"V12 page errors ({label}): {page_errors}"
        assert not local_404s, f"V12 local 404s ({label}): {local_404s}"
        assert not [e for e in console_errors if "favicon" not in e.lower()], f"V12 console errors ({label}): {console_errors}"
        ctx.close()


def test_v13_cool_efficiency_idle_sleep_camera_pause_and_undo(docs_server: str, browser, tmp_path: Path):
    """V13 real-Chromium check: 0 idle CSS animations, Eco Mode switch defaults ON & persists,
    delete-and-Undo restores portfolio cards cleanly, and 3D viewer toggles will-change only
    while interacting."""
    photo_path = ROOT / "benchmarks" / "raw_photos" / "rw_edo_01.jpg"
    if not photo_path.is_file():
        photo_path = _make_synthetic_card_photo(tmp_path / "v13_card.jpg")

    for viewport, label, is_mobile in (
        ({"width": 390, "height": 844}, "mobile", True),
        ({"width": 1440, "height": 900}, "desktop", False),
    ):
        ctx = browser.new_context(viewport=viewport, is_mobile=is_mobile, has_touch=is_mobile)
        page = ctx.new_page()
        console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
        page.goto(docs_server + "/", wait_until="domcontentloaded", timeout=30000)
        page.wait_for_selector("#viewfinderStage", timeout=15000)
        page.wait_for_timeout(450)

        # 1. Zero continuously running CSS animations while idle
        running_anims = page.evaluate(
            "() => document.getAnimations({ subtree: true }).filter(a => a.playState === 'running').length"
        )
        assert running_anims == 0, f"Expected 0 running idle animations ({label}), got {running_anims}"

        # 2. Cool & Battery Saver defaults ON, toggles OFF -> ON, persists across reload
        page.locator('button[data-tab="settings"]:visible').click()
        page.wait_for_selector("#settingsEcoModeCheck", timeout=10000)
        assert page.locator("#settingsEcoModeCheck").is_checked() is True
        page.locator("#settingsEcoModeCheck").uncheck()
        page.wait_for_timeout(200)
        page.reload(wait_until="domcontentloaded", timeout=30000)
        page.locator('button[data-tab="settings"]:visible').click()
        page.wait_for_selector("#settingsEcoModeCheck", timeout=10000)
        assert page.locator("#settingsEcoModeCheck").is_checked() is False, f"ecoMode OFF did not persist ({label})"
        page.locator("#settingsEcoModeCheck").check()
        page.wait_for_timeout(200)

        # 3. Scan -> Add to Portfolio -> Delete -> Undo restores card cleanly
        page.locator('button[data-tab="scan"]:visible').click()
        page.wait_for_function(
            """() => {
              const sub = document.querySelector('[data-engine-sub]')?.textContent || '';
              return /dinov3.*ready \\(wasm\\)/i.test(sub) || /ready \\(wasm\\)/i.test(sub);
            }""",
            timeout=60000,
        )
        page.locator("#batchFileInput").set_input_files(str(photo_path))
        page.wait_for_selector('#scanQueueList [data-qaction="add-to-portfolio"]', timeout=45000)
        page.wait_for_timeout(500)

        # Verify 3D viewer toggles .is-interacting cleanly (no permanent will-change at rest)
        page.locator('#scanQueueList [data-qaction="inspect-3d"]').first.click()
        page.wait_for_selector("#card3dModal:not([hidden])", timeout=10000)
        page.wait_for_timeout(150)
        assert page.locator('#card3dModal [data-3d="card"].is-interacting').count() == 0
        page.keyboard.press("Escape")
        page.wait_for_timeout(120)

        page.locator('#scanQueueList [data-qaction="add-to-portfolio"]').first.click()
        page.wait_for_selector('#toastContainer [data-toast-action]', timeout=10000)
        page.locator('button[data-tab="portfolio"]:visible').click()
        page.wait_for_selector('#portfolioList .portfolio-item-card', timeout=10000)
        assert page.locator('#portfolioList .portfolio-item-card').count() == 1

        page.locator('#portfolioList [data-pfaction="delete"]').first.click()
        page.wait_for_selector('#portfolioList .empty-state-card', timeout=10000)
        page.locator('#toastContainer [data-toast-action]').last.click()
        page.wait_for_selector('#portfolioList .portfolio-item-card', timeout=10000)
        assert page.locator('#portfolioList .portfolio-item-card').count() == 1
        _assert_no_horizontal_overflow(page, f"v13-portfolio-{label}")

        # Verify Condition Lab has 0 infinite running animations
        page.locator('button[data-tab="condition"]:visible').click()
        page.wait_for_selector('#conditionLabContainer [data-tier-btn="NM"]', timeout=10000)
        page.wait_for_timeout(250)
        cl_anims = page.evaluate(
            "() => document.getAnimations({ subtree: true }).filter(a => a.playState === 'running').length"
        )
        assert cl_anims == 0, f"Expected 0 idle Condition Lab animations ({label}), got {cl_anims}"

        assert not page_errors, f"V13 page errors ({label}): {page_errors}"
        assert not local_404s, f"V13 local 404s ({label}): {local_404s}"
        assert not [e for e in console_errors if "favicon" not in e.lower()], f"V13 console errors ({label}): {console_errors}"
        ctx.close()


def test_v14_live_scan_hud_quick_add_sound_and_memory_relief(docs_server: str, browser, tmp_path: Path):
    """V14 real-Chromium check: Live Stack-Scan HUD hidden when empty, Capture Sound persists
    across reload, HUD appears with USD price after scan, quick-add moves card to Portfolio
    and hides HUD, Binder Grid renders cleanly with 0 overflow and 0 idle animations."""
    photo_path = ROOT / "benchmarks" / "raw_photos" / "rw_edo_01.jpg"
    if not photo_path.is_file():
        photo_path = _make_synthetic_card_photo(tmp_path / "v14_card.jpg")

    for viewport, label, is_mobile in (
        ({"width": 390, "height": 844}, "mobile", True),
        ({"width": 1440, "height": 900}, "desktop", False),
    ):
        ctx = browser.new_context(viewport=viewport, is_mobile=is_mobile, has_touch=is_mobile)
        page = ctx.new_page()
        console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
        page.goto(docs_server + "/", wait_until="domcontentloaded", timeout=30000)
        page.wait_for_selector("#viewfinderStage", timeout=15000)
        page.wait_for_timeout(350)

        assert page.locator("#liveScanHud[hidden]").count() == 1, f"Expected #liveScanHud hidden when empty ({label})"

        # Capture Sound defaults ON, persists OFF across reload, then restore ON
        page.locator('button[data-tab="settings"]:visible').click()
        page.wait_for_selector("#settingsSoundCheck", timeout=10000)
        assert page.locator("#settingsSoundCheck").is_checked() is True
        page.locator("#settingsSoundCheck").uncheck()
        page.wait_for_timeout(200)
        page.reload(wait_until="domcontentloaded", timeout=30000)
        page.locator('button[data-tab="settings"]:visible').click()
        page.wait_for_selector("#settingsSoundCheck", timeout=10000)
        assert page.locator("#settingsSoundCheck").is_checked() is False, f"soundEffects OFF did not persist ({label})"
        page.locator("#settingsSoundCheck").check()
        page.wait_for_timeout(150)

        # Scan card -> Live Stack-Scan HUD appears with USD price -> Quick-Add to Portfolio
        page.locator('button[data-tab="scan"]:visible').click()
        page.wait_for_function(
            "() => /dinov3.*ready \\(wasm\\)|ready \\(wasm\\)/i.test(document.querySelector('[data-engine-sub]')?.textContent || '')",
            timeout=60000,
        )
        page.locator("#batchFileInput").set_input_files(str(photo_path))
        page.wait_for_selector("#liveScanHud:not([hidden])", timeout=45000)
        page.wait_for_timeout(700)
        hud_txt = page.locator("#liveScanHud").inner_text()
        assert "USD" in hud_txt or "—" in hud_txt, f"Unexpected HUD text ({label}): {hud_txt!r}"
        _assert_no_horizontal_overflow(page, f"v14-hud-{label}")

        page.locator('#liveScanHud [data-hudaction="quick-add"]').click()
        page.wait_for_selector("#liveScanHud[hidden]", timeout=10000, state="attached")

        page.locator('button[data-tab="portfolio"]:visible').click()
        page.wait_for_selector('#portfolioList .portfolio-item-card', timeout=10000)
        page.locator('#portfolioViewToggle [data-view-mode="grid"]').click()
        page.wait_for_timeout(200)
        assert page.locator('#portfolioList.is-grid-view .portfolio-item-card').count() == 1
        _assert_no_horizontal_overflow(page, f"v14-binder-{label}")

        running_anims = page.evaluate(
            "() => document.getAnimations({ subtree: true }).filter(a => a.playState === 'running').length"
        )
        assert running_anims == 0, f"Expected 0 idle animations ({label}), got {running_anims}"
        assert not page_errors, f"V14 page errors ({label}): {page_errors}"
        assert not local_404s, f"V14 local 404s ({label}): {local_404s}"
        assert not [e for e in console_errors if "favicon" not in e.lower()], f"V14 console errors ({label}): {console_errors}"
        ctx.close()


def test_v15_visual_fast_path_speedup_and_reprint_accuracy(docs_server: str, browser):
    """V15 real-Chromium WASM benchmark & safety check: verifies visual-first fastPath
    cuts scan time on clear unique cards (or reports cleanly if look-alike) while NEVER
    skipping OCR/CRNN on look-alike reprints like Rainbow Energy (rw_edo_01.jpg)."""
    p_clear = ROOT / "benchmarks" / "raw_photos" / "rw_edo_02.jpg"
    p_reprint = ROOT / "benchmarks" / "raw_photos" / "rw_edo_01.jpg"
    if not p_clear.is_file() or not p_reprint.is_file():
        pytest.skip("rw_edo_01.jpg / rw_edo_02.jpg not present locally")

    import base64
    b64_clear = base64.b64encode(p_clear.read_bytes()).decode("ascii")
    b64_reprint = base64.b64encode(p_reprint.read_bytes()).decode("ascii")

    ctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    page = ctx.new_page()
    console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
    page.goto(docs_server + "/", wait_until="domcontentloaded", timeout=30000)
    page.wait_for_function(
        "() => /dinov3.*ready \\(wasm\\)|ready \\(wasm\\)/i.test(document.querySelector('[data-engine-sub]')?.textContent || '')",
        timeout=60000,
    )

    out = page.evaluate(
        """async ({ b64Clear, b64Reprint }) => {
          const se = await import('./js/scanner-engine.js?v=16');
          await se.initScanner();
          async function decodeCrop(b64) {
            const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
            const bm = await createImageBitmap(new Blob([bin], { type: 'image/jpeg' }), { imageOrientation: 'from-image' });
            const c = document.createElement('canvas');
            c.width = bm.width; c.height = bm.height;
            c.getContext('2d', { willReadFrequently: true }).drawImage(bm, 0, 0);
            const crops = await se.detectCardsInImage(c, { maxCards: 1, assumeSingleCard: true });
            return crops[0].cropCanvas;
          }
          const cClear = await decodeCrop(b64Clear);
          const cReprint = await decodeCrop(b64Reprint);

          const fullClear = await se.identifyCard(cClear, { topK: 5, useOcr: true, fastPath: false });
          const fastClear = await se.identifyCard(cClear, { topK: 5, useOcr: true, fastPath: true });

          const fullRep = await se.identifyCard(cReprint, { topK: 5, useOcr: true, fastPath: false });
          const fastRep = await se.identifyCard(cReprint, { topK: 5, useOcr: true, fastPath: true });

          return {
            clear: {
              fullTop1: fullClear.candidates?.[0]?.id,
              fastTop1: fastClear.candidates?.[0]?.id,
              fullMs: fullClear.timingsMs?.total,
              fastMs: fastClear.timingsMs?.total,
              fastMeta: fastClear.fastPath,
              fastOcrMs: fastClear.timingsMs?.ocr,
              fastNrRan: Boolean(fastClear.numberReader?.ran),
              lookAlike: Boolean(fastClear.lookAlikeWarning),
              vis0: fastClear.candidates?.[0]?.signals?.visual,
              z0: fastClear.candidates?.[0]?.signals?.zVisual,
            },
            reprint: {
              fullTop1: fullRep.candidates?.[0]?.id,
              fastTop1: fastRep.candidates?.[0]?.id,
              fullMs: fullRep.timingsMs?.total,
              fastMs: fastRep.timingsMs?.total,
              fastMeta: fastRep.fastPath,
              lookAlike: Boolean(fastRep.lookAlikeWarning),
            },
          };
        }""",
        {"b64Clear": b64_clear, "b64Reprint": b64_reprint},
    )
    print("V15_BENCH:", out)

    assert out["clear"]["fastTop1"] == out["clear"]["fullTop1"], f"Clear card top-1 diverged: {out['clear']}"
    assert out["reprint"]["fastTop1"] == out["reprint"]["fullTop1"], f"Reprint top-1 diverged: {out['reprint']}"
    assert out["reprint"]["lookAlike"] is True, f"Expected look-alike warning on rw_edo_01: {out['reprint']}"
    assert out["reprint"]["fastMeta"]["skippedOcr"] is False, f"Must NOT skip OCR on look-alike reprint: {out['reprint']}"

    if not out["clear"]["lookAlike"]:
        assert out["clear"]["fastMeta"]["skippedOcr"] is True, f"Expected fastPath OCR skip on clear card: {out['clear']}"
        assert out["clear"]["fastOcrMs"] == 0
        assert out["clear"]["fastNrRan"] is False
        assert out["clear"]["fastMs"] < out["clear"]["fullMs"] * 0.70, f"Expected >=30% speedup: {out['clear']}"

    assert not page_errors, f"V15 page errors: {page_errors}"
    assert not local_404s, f"V15 local 404s: {local_404s}"
    assert not [e for e in console_errors if "favicon" not in e.lower()], f"V15 console errors: {console_errors}"
    ctx.close()


def test_v16_not_a_card_best_guess_best_price_and_collectr_ui(docs_server: str, browser, tmp_path: Path):
    """V16 real-Chromium WASM check: rejects non-cards cleanly (with collapsible closest guess
    -> best_guess transition), renders unified Collectr Best-Price card on real cards without
    false high-ask buyout badges, verifies incremental 18+30 CRNN reuse & parity, checks zero
    clipped mobile Payout Presets, and saves screenshots to tests/screenshots/v16/."""
    import base64

    v16_dir = SCREENSHOTS / "v16"
    v16_dir.mkdir(parents=True, exist_ok=True)

    # Create a realistic synthetic non-card image (wooden desk / keyboard grid)
    desk_im = Image.new("RGB", (490, 684), (35, 38, 42))
    dr = ImageDraw.Draw(desk_im)
    for r in range(8):
        for c in range(6):
            dr.rounded_rectangle([24 + c * 74, 40 + r * 76, 84 + c * 74, 100 + r * 76], radius=8, fill=(62, 66, 72), outline=(20, 20, 22), width=2)
    desk_path = tmp_path / "non_card_keyboard.jpg"
    desk_im.save(desk_path, format="JPEG", quality=90)

    real_path = ROOT / "benchmarks" / "raw_photos" / "rw_edo_01.jpg"
    if not real_path.is_file():
        real_path = _make_synthetic_card_photo(tmp_path / "v16_real.jpg")

    for viewport, label, is_mobile in (
        ({"width": 390, "height": 844}, "mobile", True),
        ({"width": 1440, "height": 900}, "desktop", False),
    ):
        ctx = browser.new_context(viewport=viewport, is_mobile=is_mobile, has_touch=is_mobile)
        page = ctx.new_page()
        console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
        page.goto(docs_server + "/", wait_until="domcontentloaded", timeout=30000)
        page.wait_for_function(
            "() => /dinov3.*ready \\(wasm\\)|ready \\(wasm\\)/i.test(document.querySelector('[data-engine-sub]')?.textContent || '')",
            timeout=60000,
        )

        # 1. Non-card upload -> renders Not a Pokémon Card (no fake hero price, Retake Scan visible)
        page.locator("#batchFileInput").set_input_files(str(desk_path))
        page.wait_for_selector('#scanQueueList [data-card-kind="not_card"]', timeout=45000)
        page.wait_for_timeout(300)
        assert page.locator('#scanQueueList [data-q="hero-price"]').count() == 0, "Non-card must NOT show a fake hero price"
        assert page.locator('#scanQueueList [data-qaction="retake-scan"]').first.is_visible()
        assert "Not a Pokémon Card" in page.locator('#scanQueueList [data-card-kind="not_card"]').first.inner_text()
        assert page.locator("#liveScanHud.is-not-card").count() == 1
        _assert_no_horizontal_overflow(page, f"v16-not-card-{label}")
        page.locator('#scanQueueList [data-card-kind="not_card"]').first.scroll_into_view_if_needed()
        page.wait_for_timeout(150)
        page.screenshot(path=str(v16_dir / f"{label}_01_not_card.png"), full_page=False)

        # Expand closest visual guess drawer -> Inspect Guess -> transitions cleanly to best_guess matched card
        page.locator("#scanQueueList .not-card-guess-drawer > summary").first.click()
        page.wait_for_selector('#scanQueueList [data-qaction="use-not-card-guess"]', timeout=5000)
        page.locator('#scanQueueList [data-qaction="use-not-card-guess"]').first.click()
        page.wait_for_selector('#scanQueueList [data-card-kind="matched"].is-best-guess', timeout=10000)
        page.wait_for_timeout(250)
        assert page.locator("#scanQueueList [data-best-guess-banner]").count() >= 1
        assert page.locator("#liveScanHud.is-best-guess").count() == 1
        page.screenshot(path=str(v16_dir / f"{label}_02_best_guess.png"), full_page=False)

        # Clear queue and scan real card -> confident verdict + unified Collectr Best-Price card
        clear_btn = page.locator("#clearQueueBtn")
        if clear_btn.is_visible():
            clear_btn.click()
            page.wait_for_timeout(150)
        page.locator("#batchFileInput").set_input_files(str(real_path))
        page.wait_for_selector('#scanQueueList [data-q="hero-price"]', timeout=45000)
        page.wait_for_timeout(1400)
        card_snap = page.evaluate(
            """() => ({
              eyebrow: document.querySelector('[data-q="hero-eyebrow"]')?.textContent?.trim() || '',
              heroPrice: document.querySelector('[data-q="hero-price"]')?.textContent?.trim() || '',
              bestRange: document.querySelector('[data-q="best-range"]')?.textContent?.trim() || '',
              cash: document.querySelector('[data-wf="cash"]')?.textContent?.trim() || '',
              credit: document.querySelector('[data-wf="credit"]')?.textContent?.trim() || '',
              market: document.querySelector('[data-wf="market"]')?.textContent?.trim() || '',
              cond: document.querySelector('[data-wf="cond"]')?.textContent?.trim() || '',
              hasBestGuess: Boolean(document.querySelector('[data-best-guess-banner]')),
              badgesText: document.querySelector('[data-qslot="badges"]')?.textContent?.trim() || '',
            })"""
        )
        assert "BEST" in card_snap["eyebrow"] and "PRICE" in card_snap["eyebrow"], f"Missing Best Price eyebrow: {card_snap}"
        assert card_snap["hasBestGuess"] is False, f"Real card should be confident: {card_snap}"
        assert card_snap["bestRange"] != "" and card_snap["cash"] != "" and card_snap["credit"] != ""
        _assert_no_horizontal_overflow(page, f"v16-review-{label}")
        page.locator('#scanQueueList .review-card').first.scroll_into_view_if_needed()
        page.wait_for_timeout(150)
        page.screenshot(path=str(v16_dir / f"{label}_03_confident_review.png"), full_page=False)

        # Add to Portfolio and verify zero clipped Payout Presets at 390px + crisp Binder Grid
        page.locator('#scanQueueList [data-qaction="add-to-portfolio"]').first.click()
        page.wait_for_selector("#toastContainer .toast", timeout=10000)
        assert _click_tab(page, "portfolio")
        page.wait_for_selector("#portfolioList .portfolio-item-card", timeout=10000)
        page.wait_for_timeout(200)
        preset_bounds = page.evaluate(
            """() => {
              const vw = window.innerWidth;
              return Array.from(document.querySelectorAll('#portfolioPresetPills button')).map(b => {
                const r = b.getBoundingClientRect();
                return { text: b.textContent.trim(), left: r.left, right: r.right, clipped: r.right > vw + 1 || r.left < -1 };
              });
            }"""
        )
        assert len(preset_bounds) == 4 and all(not p["clipped"] for p in preset_bounds), (
            f"Clipped Payout Preset pill(s) on {label}: {preset_bounds}"
        )
        _assert_no_horizontal_overflow(page, f"v16-portfolio-{label}")
        page.screenshot(path=str(v16_dir / f"{label}_04_portfolio.png"), full_page=False)

        page.locator('#portfolioViewToggle [data-view-mode="grid"]').click()
        page.wait_for_timeout(150)
        _assert_no_horizontal_overflow(page, f"v16-binder-{label}")
        page.screenshot(path=str(v16_dir / f"{label}_05_binder.png"), full_page=False)

        running_anims = page.evaluate(
            "() => document.getAnimations({ subtree: true }).filter(a => a.playState === 'running').length"
        )
        assert running_anims == 0, f"Expected 0 idle animations ({label}), got {running_anims}"
        assert not page_errors, f"V16 page errors ({label}): {page_errors}"
        assert not local_404s, f"V16 local 404s ({label}): {local_404s}"
        assert not [e for e in console_errors if "favicon" not in e.lower()], f"V16 console errors ({label}): {console_errors}"
        ctx.close()

    # Incremental 18+30 CRNN reuse & parity check on rw_edo_01.jpg
    if real_path.name == "rw_edo_01.jpg":
        b64_real = base64.b64encode(real_path.read_bytes()).decode("ascii")
        ctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        page = ctx.new_page()
        page.goto(docs_server + "/", wait_until="domcontentloaded", timeout=30000)
        page.wait_for_function(
            "() => /dinov3.*ready \\(wasm\\)|ready \\(wasm\\)/i.test(document.querySelector('[data-engine-sub]')?.textContent || '')",
            timeout=60000,
        )
        nr_parity = page.evaluate(
            """async ({ b64 }) => {
              const se = await import('./js/scanner-engine.js?v=16');
              const nr = await import('./js/number-reader.js?v=16');
              await se.initScanner();
              await nr.initNumberReader();
              const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
              const bm = await createImageBitmap(new Blob([bin], { type: 'image/jpeg' }), { imageOrientation: 'from-image' });
              const c = document.createElement('canvas');
              c.width = bm.width; c.height = bm.height;
              c.getContext('2d', { willReadFrequently: true }).drawImage(bm, 0, 0);
              const crops = await se.detectCardsInImage(c, { maxCards: 1, assumeSingleCard: true });
              const crop = crops[0].cropCanvas;
              const cands = [
                { id: 'ex1-95', localId: '95', setOfficial: 109, setId: 'ex1' },
                { id: 'ex12-81', localId: '81', setOfficial: 92, setId: 'ex12' },
              ];
              const full = await nr.readCardNumberAndFit(crop, cands, { grid: 'balanced' });
              const st1 = await nr.readCardNumberAndFit(crop, cands, { grid: 'compact' });
              const st2 = await nr.readCardNumberAndFit(crop, cands, { grid: 'balanced' });
              return { full, st1: { numStrips: st1.numStrips, elapsedMs: st1.elapsedMs }, st2 };
            }""",
            {"b64": b64_real},
        )
        ctx.close()
        print("V16_NR_PARITY:", nr_parity)
        assert nr_parity["st1"]["numStrips"] == 18
        assert nr_parity["st2"]["reusedCompactStrips"] == 18
        assert nr_parity["st2"]["numStrips"] == 48
        assert nr_parity["st2"]["freeRead"] == nr_parity["full"]["freeRead"]
        for k, v in nr_parity["full"]["fit"].items():
            assert abs(float(nr_parity["st2"]["fit"][k]) - float(v)) < 1e-3, f"Incremental CRNN fit mismatch for {k}: {nr_parity}"


def test_v17_result_sheet_cad_collection_3d_and_rip_pnl_flow(docs_server: str, browser, tmp_path: Path):
    """V17 real-Chromium check: 5-tab dock zero overflow & 0 idle anims, default Price Check mode,
    USD <-> CAD currency toggle, Pack P&L sealed catalog + manual pull + move to Collection,
    Collection ticker + FAB + direct artwork tap -> 3D viewer, and Scan Result Bottom Sheet."""
    v17_dir = SCREENSHOTS / "v17"
    v17_dir.mkdir(parents=True, exist_ok=True)

    photo_path = ROOT / "benchmarks" / "raw_photos" / "rw_edo_01.jpg"
    if not photo_path.is_file():
        photo_path = _make_synthetic_card_photo(tmp_path / "v17_card.jpg")

    for viewport, label, is_mobile in (
        ({"width": 390, "height": 844}, "mobile", True),
        ({"width": 1440, "height": 900}, "desktop", False),
    ):
        ctx = browser.new_context(viewport=viewport, is_mobile=is_mobile, has_touch=is_mobile)
        page = ctx.new_page()
        console_errors, page_errors, local_404s = _attach_error_collectors(page, docs_server)
        page.goto(docs_server + "/", wait_until="domcontentloaded", timeout=30000)
        page.wait_for_selector("#scanDestBar", timeout=15000)
        page.wait_for_function(
            "() => /dinov3.*ready \\(wasm\\)|ready \\(wasm\\)/i.test(document.querySelector('[data-engine-sub]')?.textContent || '')",
            timeout=60000,
        )
        page.wait_for_timeout(300)

        # 1. Zero horizontal overflow (including 5-tab dock) and 0 idle animations
        _assert_no_horizontal_overflow(page, f"v17-dock-{label}")
        if is_mobile:
            dock_overflow = page.evaluate(
                """() => {
                  const nav = document.querySelector('.dock-bottom');
                  if (!nav) return { missing: true };
                  const nr = nav.getBoundingClientRect();
                  const btns = Array.from(nav.querySelectorAll('.mnav-btn'));
                  return {
                    missing: false,
                    count: btns.length,
                    scrollW: nav.scrollWidth,
                    clientW: nav.clientWidth,
                    clipped: btns.some(b => {
                      const r = b.getBoundingClientRect();
                      return r.right > nr.right + 1 || r.left < nr.left - 1;
                    }),
                  };
                }"""
            )
            assert dock_overflow["missing"] is False and dock_overflow["count"] == 5, (
                f"Expected 5-tab mobile dock: {dock_overflow}"
            )
            assert dock_overflow["scrollW"] <= dock_overflow["clientW"] + 1 and dock_overflow["clipped"] is False, (
                f"Mobile 5-tab dock overflowed at 390x844: {dock_overflow}"
            )

        running_anims = page.evaluate(
            "() => document.getAnimations({ subtree: true }).filter(a => a.playState === 'running').length"
        )
        assert running_anims == 0, f"Expected 0 running idle animations ({label}), got {running_anims}"

        # 2. Default #scanDestBar has Price Check active
        check_pill = page.locator('#scanDestBar [data-scan-mode="check"]')
        assert "is-active" in (check_pill.get_attribute("class") or ""), (
            f"Expected Price Check active by default ({label})"
        )
        assert check_pill.get_attribute("aria-pressed") == "true"
        if label == "mobile":
            page.screenshot(path=str(v17_dir / "mobile_01_scan_dest.png"), full_page=False)

        # 3. Toggle USD -> CAD -> USD via #currencyToggleBtn
        cur_btn = page.locator("#currencyToggleBtn")
        assert cur_btn.is_visible(), f"Expected #currencyToggleBtn visible ({label})"
        assert cur_btn.locator(".cur-opt.is-usd.is-selected").count() == 1 or "USD" in cur_btn.inner_text()
        cur_btn.click()
        page.wait_for_timeout(200)
        cad_state = page.evaluate(
            """() => ({
              aria: document.getElementById('currencyToggleBtn')?.getAttribute('aria-pressed') || '',
              btnText: document.getElementById('currencyToggleBtn')?.textContent?.trim() || '',
              activeCad: Boolean(document.querySelector('#currencyToggleBtn [data-cur-opt="CAD"].is-active, #currencyToggleBtn .is-cad.is-active')),
              ripTag: document.getElementById('ripCostCurrencyTag')?.textContent?.trim() || '',
              portfolioBadge: document.getElementById('portfolioCurrencyBadge')?.textContent?.trim() || '',
            })"""
        )
        assert cad_state["ripTag"] == "CAD" or "CAD" in cad_state["portfolioBadge"] or cad_state["activeCad"], (
            f"Currency toggle did not switch to CAD ({label}): {cad_state}"
        )
        cur_btn.click()
        page.wait_for_timeout(200)
        usd_tag = page.evaluate("() => document.getElementById('ripCostCurrencyTag')?.textContent?.trim() || ''")
        assert usd_tag == "USD", f"Currency toggle did not switch back to USD ({label}): {usd_tag!r}"

        # 4. Pack P&L tab: sealed catalog loads -> select modern Booster Box -> start -> add manual pull -> move to Collection
        assert _click_tab(page, "rip"), f"Failed to switch to Pack P&L tab ({label})"
        page.wait_for_function(
            """() => {
              const ss = document.getElementById('ripSetSelect');
              const ps = document.getElementById('ripProductSelect');
              return Boolean(ss && ss.options.length > 10 && ps && ps.options.length >= 1);
            }""",
            timeout=20000,
        )
        chosen_set = page.evaluate(
            """() => {
              const ss = document.getElementById('ripSetSelect');
              const opts = Array.from(ss.options).map(o => ({ val: o.value, text: o.textContent || '' }));
              const sv01 = opts.find(o => o.val === 'sv01');
              const live = opts.find(o => o.text.includes('Live'));
              const pick = sv01 || live || opts[0];
              if (pick) {
                ss.value = pick.val;
                ss.dispatchEvent(new Event('change', { bubbles: true }));
              }
              return pick;
            }"""
        )
        assert chosen_set is not None
        page.wait_for_timeout(250)
        page.evaluate(
            """() => {
              const ps = document.getElementById('ripProductSelect');
              if (!ps) return;
              const bbIdx = Array.from(ps.options).findIndex(o => /booster box/i.test(o.textContent || ''));
              if (bbIdx >= 0) {
                ps.selectedIndex = bbIdx;
                ps.dispatchEvent(new Event('change', { bubbles: true }));
              }
            }"""
        )
        page.wait_for_timeout(150)
        page.locator("#startRipBtn").click()
        page.wait_for_selector("#ripPnlCard:not([hidden])", timeout=10000)
        assert page.locator("#ripScanFab").is_visible(), f"Expected #ripScanFab visible ({label})"

        # Manual add pull via search modal
        page.locator("#ripManualAddBtn").click()
        page.wait_for_selector("#searchModal:not([hidden])", timeout=10000)
        page.locator("#catalogSearchInput").fill("Charizard")
        page.wait_for_selector('#catalogSearchResults button[data-pick-idx]', timeout=10000)
        page.locator('#catalogSearchResults button[data-pick-idx]').first.click()
        page.wait_for_selector('#ripPullsList .rip-pull-row', timeout=20000)
        page.wait_for_timeout(700)

        pnl_snap = page.evaluate(
            """() => ({
              netPnl: document.getElementById('ripNetPnl')?.textContent?.trim() || '',
              bePct: document.getElementById('ripBreakevenPct')?.textContent?.trim() || '',
              beVisible: Boolean(document.getElementById('ripBreakevenTrack')?.offsetParent),
              moveDisabled: Boolean(document.getElementById('moveRipToCollectionBtn')?.disabled),
            })"""
        )
        assert pnl_snap["netPnl"] != "" and "USD" in pnl_snap["netPnl"], f"Bad Rip Net P&L ({label}): {pnl_snap}"
        assert pnl_snap["bePct"].endswith("%") and pnl_snap["beVisible"] is True, f"Break-even bar hidden ({label}): {pnl_snap}"
        assert page.locator("#ripScanFab").is_visible() and pnl_snap["moveDisabled"] is False, f"Unexpected Rip controls ({label}): {pnl_snap}"
        _assert_no_horizontal_overflow(page, f"v17-rip-{label}")
        page.locator("#ripPnlCard").scroll_into_view_if_needed()
        page.wait_for_timeout(150)
        page.screenshot(path=str(v17_dir / f"{label}_04_rip_pnl.png"), full_page=False)

        page.locator("#moveRipToCollectionBtn").click()
        page.wait_for_selector("#toastContainer .toast", timeout=10000)
        page.wait_for_timeout(250)

        # 5. Collection tab: ticker value, FAB bottom-right (no dock/card clipping), tap artwork -> 3D viewer
        assert _click_tab(page, "portfolio"), f"Failed to switch to Collection tab ({label})"
        page.wait_for_selector(".collection-ticker-card", timeout=10000)
        page.wait_for_selector("#portfolioList .portfolio-item-card", timeout=10000)
        page.wait_for_timeout(250)

        ticker_txt = page.locator(".collection-ticker-card").inner_text()
        assert "USD" in ticker_txt, f"Expected USD total value in .collection-ticker-card ({label}): {ticker_txt!r}"
        fab = page.locator("#collectionScanFab")
        assert fab.is_visible(), f"Expected #collectionScanFab visible ({label})"
        if is_mobile:
            fab_check = page.evaluate(
                """() => {
                  const f = document.getElementById('collectionScanFab')?.getBoundingClientRect();
                  const nav = document.querySelector('.dock-bottom')?.getBoundingClientRect();
                  return {
                    fabBottom: f?.bottom ?? 9999,
                    fabRight: f?.right ?? 9999,
                    navTop: nav?.top ?? 0,
                    vw: window.innerWidth,
                  };
                }"""
            )
            assert fab_check["fabBottom"] <= fab_check["navTop"] + 2, (
                f"#collectionScanFab clips mobile dock: {fab_check}"
            )
            assert fab_check["fabRight"] <= fab_check["vw"] + 1, (
                f"#collectionScanFab clips right viewport edge: {fab_check}"
            )
        _assert_no_horizontal_overflow(page, f"v17-collection-{label}")
        if label == "mobile":
            page.screenshot(path=str(v17_dir / "mobile_03_collection_ticker.png"), full_page=False)

        # Tap artwork directly to open 3D Card Viewer, then close it
        page.locator('#portfolioList .pf-thumb-wrap[data-pfaction="inspect-3d"]').first.click()
        page.wait_for_selector("#card3dModal:not([hidden])", timeout=10000)
        page.wait_for_timeout(150)
        page.keyboard.press("Escape")
        page.wait_for_timeout(120)
        assert page.locator("#card3dModal:not([hidden])").count() == 0

        # 6. Scan tab: switch back to Price Check mode (startNewRipSession sets scanMode='rip'), upload photo -> open #scanResultSheet via Details -> verify & close with Scan Next Card
        assert _click_tab(page, "scan"), f"Failed to switch back to Scan tab ({label})"
        page.locator('#scanDestBar [data-scan-mode="check"]').click()
        page.wait_for_timeout(120)
        assert "is-active" in (page.locator('#scanDestBar [data-scan-mode="check"]').get_attribute("class") or "")
        page.locator("#batchFileInput").set_input_files(str(photo_path))
        page.wait_for_selector('#scanQueueList [data-qaction="open-sheet"]', timeout=45000)
        page.wait_for_timeout(900)
        page.locator('#scanQueueList [data-qaction="open-sheet"]').first.click()
        page.wait_for_selector("#scanResultSheet:not([hidden])", timeout=10000)
        page.wait_for_timeout(300)

        sheet_snap = page.evaluate(
            """() => ({
              status: document.getElementById('scanSheetStatusPill')?.textContent?.trim() || '',
              price: document.getElementById('scanSheetPrice')?.textContent?.trim() || '',
              thumbVisible: Boolean(document.getElementById('scanSheetThumbBtn')?.offsetParent),
              primaryBtn: document.getElementById('scanSheetPrimaryBtn')?.textContent?.trim() || '',
            })"""
        )
        assert any(s in sheet_snap["status"] for s in ("Scan Complete", "Best Guess")), (
            f"Unexpected #scanResultSheet status ({label}): {sheet_snap}"
        )
        assert sheet_snap["price"] != "", f"Missing price in #scanResultSheet ({label}): {sheet_snap}"
        assert sheet_snap["thumbVisible"] is True, f"Missing 3D thumb in #scanResultSheet ({label}): {sheet_snap}"
        assert sheet_snap["primaryBtn"] == "Scan Next Card", (
            f"Expected 'Scan Next Card' CTA in Price Check mode ({label}): {sheet_snap}"
        )
        if label == "mobile":
            page.screenshot(path=str(v17_dir / "mobile_02_result_sheet.png"), full_page=False)

        page.locator("#scanSheetPrimaryBtn").click()
        page.wait_for_timeout(150)
        assert page.locator("#scanResultSheet:not([hidden])").count() == 0

        assert not page_errors, f"V17 page errors ({label}): {page_errors}"
        assert not local_404s, f"V17 local 404s ({label}): {local_404s}"
        assert not [e for e in console_errors if "favicon" not in e.lower()], (
            f"V17 console errors ({label}): {console_errors}"
        )
        ctx.close()
