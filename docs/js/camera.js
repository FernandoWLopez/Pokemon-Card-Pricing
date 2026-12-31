/**
 * Live Rear Camera Green-Ring Card Scanner + Batch Upload / Drag-Drop / Clipboard Paste
 *
 * Samples video frames at ~5 Hz inside the 2.5:3.5 alignment ring to compute:
 *  - Laplacian sharpness variance + Tenengrad Sobel energy (focus check + blur coach)
 *  - Ring-edge contrast (card alignment presence check)
 *  - Glare ratio (overexposed specular highlight warning)
 *
 * Captures via Lucky-Imaging Burst (8 frames over ~500ms), selecting the single sharpest,
 * lowest-glare frame, and safely requests continuous autofocus/exposure/white-balance.
 */

const SAMPLE_W = 160;
const SAMPLE_H = 224; // exact 2.5:3.5 ratio (160 / 224 = 0.7143)
const SAMPLE_INTERVAL_MS = 200; // ~5 Hz
const AUTO_CAPTURE_STREAK = 3; // ~600ms steady lock
const AUTO_CAPTURE_COOLDOWN_MS = 2500;
const MAX_UPLOAD_LONG_EDGE = 1800;
const BURST_FRAME_COUNT = 8;
const BURST_DURATION_MS = 490;
const BLUR_SHARPNESS_HARD_MIN = 55;
const BLUR_SHARPNESS_SOFT_MIN = 80;
const BLUR_TENENGRAD_SOFT_MIN = 220;

export class GreenRingCamera {
  /**
   * @param {{
   *   videoEl: HTMLVideoElement,
   *   overlayEl: HTMLElement,
   *   statusPillEl: HTMLElement,
   *   torchBtnEl?: HTMLButtonElement|null,
   *   switchBtnEl?: HTMLButtonElement|null,
   *   shutterBtnEl?: HTMLButtonElement|null,
   *   fallbackEl?: HTMLElement|null,
   *   onCapture: (canvas: HTMLCanvasElement, meta: { source: string, assumeSingleCard: boolean }) => void,
   *   onStateChange?: (state: { active: boolean, quality: string, message: string, metrics?: object }) => void
   * }} opts
   */
  constructor(opts) {
    this.videoEl = opts.videoEl;
    this.overlayEl = opts.overlayEl;
    this.statusPillEl = opts.statusPillEl;
    this.torchBtnEl = opts.torchBtnEl || null;
    this.switchBtnEl = opts.switchBtnEl || null;
    this.shutterBtnEl = opts.shutterBtnEl || null;
    this.fallbackEl = opts.fallbackEl || null;
    this.onCapture = opts.onCapture;
    this.onStateChange = opts.onStateChange || null;

    this.stream = null;
    this.track = null;
    this.facingMode = 'environment';
    this.torchOn = false;
    this.torchSupported = false;
    this.autoCapture = false;
    this.active = false;
    this.qualityState = 'idle'; // 'idle' | 'searching' | 'aligning' | 'locked' | 'glare' | 'blurry' | 'capturing'
    this.lockStreak = 0;
    this.blurStreak = 0;
    this.lastAutoCaptureTs = 0;
    this.sampleTimer = null;
    this._capturingBurst = false;

    this.sampleCanvas = document.createElement('canvas');
    this.sampleCanvas.width = SAMPLE_W;
    this.sampleCanvas.height = SAMPLE_H;
    this.sampleCtx = this.sampleCanvas.getContext('2d', { willReadFrequently: true });
  }

  setAutoCapture(enabled) {
    this.autoCapture = Boolean(enabled);
    this.lockStreak = 0;
  }

  async start() {
    this.stop();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this._showFallback('Camera API unavailable in this browser or context (HTTPS required on mobile). Use Upload, Drag & Drop, or Ctrl+V Paste below.');
      return false;
    }

    const constraints = {
      video: {
        facingMode: { ideal: this.facingMode },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
      },
      audio: false,
    };

    try {
      this.stream = await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
      // Fallback to unconstrained video if exact rear camera fails on desktop
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      } catch (err2) {
        const msg =
          err2?.name === 'NotAllowedError'
            ? 'Camera permission denied. Allow camera access or use Upload / Drag & Drop / Ctrl+V below.'
            : 'No camera detected on this device. Use Photo Upload, Drag & Drop, or Ctrl+V Paste below.';
        this._showFallback(msg);
        return false;
      }
    }

    this.videoEl.setAttribute('playsinline', '');
    this.videoEl.setAttribute('autoplay', '');
    this.videoEl.setAttribute('muted', '');
    this.videoEl.muted = true;
    this.videoEl.srcObject = this.stream;

    try {
      await this.videoEl.play();
    } catch {
      // Autoplay handled on user gesture
    }

    this.track = this.stream.getVideoTracks()[0] || null;
    this.torchOn = false;
    await this._applyContinuousControls();
    this._detectTorchSupport();
    this._hideFallback();
    this.active = true;
    this.lockStreak = 0;
    this.blurStreak = 0;
    this._capturingBurst = false;
    this._setRingState('searching', 'Center card in ring');

    this.sampleTimer = window.setInterval(() => this._sampleFrame(), SAMPLE_INTERVAL_MS);
    return true;
  }

  async _applyContinuousControls() {
    if (!this.track || typeof this.track.applyConstraints !== 'function') return;
    try {
      const caps = this.track.getCapabilities?.();
      if (!caps || typeof caps !== 'object') return;
      const adv = {};
      if (Array.isArray(caps.focusMode) && caps.focusMode.includes('continuous')) {
        adv.focusMode = 'continuous';
      }
      if (Array.isArray(caps.exposureMode) && caps.exposureMode.includes('continuous')) {
        adv.exposureMode = 'continuous';
      }
      if (Array.isArray(caps.whiteBalanceMode) && caps.whiteBalanceMode.includes('continuous')) {
        adv.whiteBalanceMode = 'continuous';
      }
      if (Object.keys(adv).length > 0) {
        await this.track.applyConstraints({ advanced: [adv] });
      }
    } catch {
      // Unsupported constraint on this camera/browser — fail silently
    }
  }

  stop() {
    if (this.sampleTimer) {
      window.clearInterval(this.sampleTimer);
      this.sampleTimer = null;
    }
    if (this.stream) {
      for (const t of this.stream.getTracks()) {
        try {
          t.stop();
        } catch {
          // ignore
        }
      }
      this.stream = null;
      this.track = null;
    }
    if (this.videoEl) {
      this.videoEl.srcObject = null;
    }
    this.active = false;
    this.torchOn = false;
    this.lockStreak = 0;
    this.blurStreak = 0;
    this._capturingBurst = false;
    this._updateTorchButton();
    this._setRingState('idle', 'Camera paused');
  }

  async switchCamera() {
    this.facingMode = this.facingMode === 'environment' ? 'user' : 'environment';
    if (this.active) {
      await this.start();
    }
  }

  async toggleTorch() {
    if (!this.track || !this.torchSupported) return false;
    const next = !this.torchOn;
    try {
      await this.track.applyConstraints({ advanced: [{ torch: next }] });
      this.torchOn = next;
      this._updateTorchButton();
      return true;
    } catch {
      this.torchSupported = false;
      this._updateTorchButton();
      return false;
    }
  }

  /**
   * Lucky-Imaging Burst Capture (default: 8 frames over ~490ms):
   * Captures a small buffer of raw 2.5:3.5 ring crops (with ~10% outer margin so
   * quad-detector can refine corners), scores each by (Laplacian + Tenengrad)
   * penalized by glareRatio, and emits the single sharpest frame.
   */
  async captureFrame(sourceLabel = 'camera-manual', opts = {}) {
    if (!this.active || !this.videoEl || this.videoEl.videoWidth < 32) return null;
    if (this._capturingBurst) return null;

    const burstCount = Math.max(1, Math.min(12, Number(opts.burstFrames) || BURST_FRAME_COUNT));
    const totalMs = Math.max(0, Number(opts.burstDurationMs ?? BURST_DURATION_MS));
    const stepMs = burstCount > 1 ? Math.max(30, Math.round(totalMs / (burstCount - 1))) : 0;

    this._capturingBurst = true;
    if (this.shutterBtnEl) this.shutterBtnEl.disabled = true;
    if (burstCount > 1) {
      this._setRingState('capturing', 'Picking sharpest frame…');
    }

    const buffer = [];
    try {
      for (let i = 0; i < burstCount; i++) {
        if (!this.active || !this.videoEl || this.videoEl.readyState < 2 || this.videoEl.videoWidth < 32) {
          break;
        }

        const roi = this._computeVideoRingRect(0.10);
        const outCanvas = document.createElement('canvas');
        const scale = Math.min(1, MAX_UPLOAD_LONG_EDGE / Math.max(roi.w, roi.h));
        outCanvas.width = Math.max(120, Math.round(roi.w * scale));
        outCanvas.height = Math.max(168, Math.round(roi.h * scale));
        const ctx = outCanvas.getContext('2d');
        ctx.drawImage(
          this.videoEl,
          roi.x,
          roi.y,
          roi.w,
          roi.h,
          0,
          0,
          outCanvas.width,
          outCanvas.height
        );

        // Score the inner card ring region for sharpness (Laplacian + Tenengrad) & glare
        const innerRoi = this._computeVideoRingRect(0.03);
        this.sampleCtx.drawImage(
          this.videoEl,
          innerRoi.x,
          innerRoi.y,
          innerRoi.w,
          innerRoi.h,
          0,
          0,
          SAMPLE_W,
          SAMPLE_H
        );
        const img = this.sampleCtx.getImageData(0, 0, SAMPLE_W, SAMPLE_H);
        const metrics = analyzeCardRingFrame(img.data, SAMPLE_W, SAMPLE_H);
        const glarePenalty = Math.max(0.15, 1 - 2.0 * metrics.glareRatio);
        const score = (metrics.sharpness + 0.5 * metrics.tenengrad) * glarePenalty;

        buffer.push({ canvas: outCanvas, metrics, score });

        if (i < burstCount - 1 && stepMs > 0) {
          await new Promise((r) => window.setTimeout(r, stepMs));
        }
      }

      if (!buffer.length || !this.active) return null;

      let best = buffer[0];
      for (let i = 1; i < buffer.length; i++) {
        if (buffer[i].score > best.score) best = buffer[i];
      }

      const bestCanvas = best.canvas;
      const bestMetrics = {
        ...best.metrics,
        burstFrames: buffer.length,
        burstScore: Math.round(best.score),
      };

      // Release non-winning canvases immediately to keep mobile memory lean
      for (const entry of buffer) {
        if (entry.canvas !== bestCanvas) {
          entry.canvas.width = 0;
          entry.canvas.height = 0;
        }
      }
      buffer.length = 0;

      // Visual shutter flash + subtle mobile haptic
      this._triggerShutterFlash();
      if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
        try {
          navigator.vibrate(30);
        } catch {
          // ignore
        }
      }

      if (typeof this.onCapture === 'function') {
        this.onCapture(bestCanvas, {
          source: sourceLabel,
          assumeSingleCard: true,
          ringAligned: true,
          qualityMetrics: bestMetrics,
        });
      }
      return bestCanvas;
    } finally {
      this._capturingBurst = false;
      if (this.shutterBtnEl && this.active) {
        this.shutterBtnEl.disabled = false;
      }
      if (this.active) {
        this._setRingState('searching', 'Center card in ring');
      }
    }
  }

  _detectTorchSupport() {
    this.torchSupported = false;
    try {
      const caps = this.track?.getCapabilities?.();
      if (caps && 'torch' in caps) {
        this.torchSupported = Boolean(caps.torch);
      }
    } catch {
      this.torchSupported = false;
    }
    this._updateTorchButton();
  }

  _updateTorchButton() {
    if (!this.torchBtnEl) return;
    this.torchBtnEl.disabled = !this.active || !this.torchSupported;
    this.torchBtnEl.classList.toggle('is-active', this.torchOn);
    this.torchBtnEl.setAttribute('aria-pressed', String(this.torchOn));
  }

  _showFallback(message) {
    this.active = false;
    if (this.fallbackEl) {
      this.fallbackEl.hidden = false;
      const msgEl = this.fallbackEl.querySelector('[data-camera-fallback-msg]');
      if (msgEl) msgEl.textContent = message;
    }
    if (this.shutterBtnEl) this.shutterBtnEl.disabled = true;
    this._setRingState('idle', 'Camera unavailable');
  }

  _hideFallback() {
    if (this.fallbackEl) this.fallbackEl.hidden = true;
    if (this.shutterBtnEl) this.shutterBtnEl.disabled = false;
  }

  _triggerShutterFlash() {
    if (!this.overlayEl) return;
    this.overlayEl.classList.remove('shutter-flash');
    // Force reflow for replay
    void this.overlayEl.offsetWidth;
    this.overlayEl.classList.add('shutter-flash');
  }

  /**
   * Maps the visual 2.5:3.5 alignment ring from the rendered video box
   * (accounting for CSS object-fit: cover cropping) back into video pixel coordinates.
   */
  _computeVideoRingRect(padFraction = 0) {
    const vw = this.videoEl.videoWidth || 1280;
    const vh = this.videoEl.videoHeight || 720;
    const rect = this.videoEl.getBoundingClientRect();
    const cw = rect.width || vw;
    const ch = rect.height || vh;

    // Visible portion of video under object-fit: cover
    const videoAspect = vw / vh;
    const boxAspect = cw / ch;
    let visW = vw;
    let visH = vh;
    let visX = 0;
    let visY = 0;

    if (videoAspect > boxAspect) {
      visW = vh * boxAspect;
      visX = (vw - visW) / 2;
    } else {
      visH = vw / boxAspect;
      visY = (vh - visH) / 2;
    }

    // Ring spans 76% of the limiting dimension at exact 2.5:3.5 ratio
    const cardRatio = 2.5 / 3.5;
    let ringH = visH * 0.78;
    let ringW = ringH * cardRatio;
    if (ringW > visW * 0.80) {
      ringW = visW * 0.80;
      ringH = ringW / cardRatio;
    }

    const padW = ringW * padFraction;
    const padH = ringH * padFraction;
    const x = Math.max(0, visX + (visW - ringW) / 2 - padW);
    const y = Math.max(0, visY + (visH - ringH) / 2 - padH);
    const w = Math.min(vw - x, ringW + padW * 2);
    const h = Math.min(vh - y, ringH + padH * 2);

    return { x, y, w, h };
  }

  _sampleFrame() {
    if (this._capturingBurst || !this.active || !this.videoEl || this.videoEl.readyState < 2 || this.videoEl.videoWidth < 32) {
      return;
    }

    const roi = this._computeVideoRingRect(0.03);
    this.sampleCtx.drawImage(
      this.videoEl,
      roi.x,
      roi.y,
      roi.w,
      roi.h,
      0,
      0,
      SAMPLE_W,
      SAMPLE_H
    );

    const img = this.sampleCtx.getImageData(0, 0, SAMPLE_W, SAMPLE_H);
    const metrics = analyzeCardRingFrame(img.data, SAMPLE_W, SAMPLE_H);

    // Evaluate ring quality state + Focus / Blur Coach
    let nextState = 'searching';
    let message = 'Center card in ring';

    if (metrics.glareRatio > 0.22) {
      nextState = 'glare';
      message = 'Tilt slightly to cut glare';
      this.lockStreak = 0;
      this.blurStreak = 0;
    } else if (metrics.isBlurry && metrics.interiorStd >= 14) {
      this.blurStreak += 1;
      this.lockStreak = 0;
      if (this.blurStreak >= 3 || metrics.sharpness < 35) {
        nextState = 'blurry';
        message = 'Too blurry / too close — pull card back 2–4 in & hold steady';
      } else {
        nextState = 'aligning';
        message = 'Focus sharpening — hold steady';
      }
    } else if (metrics.edgeContrast >= 14 && metrics.sharpness >= 65 && !metrics.isBlurry && metrics.interiorStd >= 22) {
      this.blurStreak = 0;
      this.lockStreak += 1;
      if (this.lockStreak >= 2) {
        nextState = 'locked';
        message = this.autoCapture ? 'Locked — Auto-capturing…' : 'Locked — Ready!';
      } else {
        nextState = 'aligning';
        message = 'Hold steady…';
      }
    } else if (metrics.edgeContrast >= 10 && metrics.interiorStd >= 18) {
      this.blurStreak = 0;
      nextState = 'aligning';
      message = metrics.sharpness < 65 ? 'Focus sharpening — hold steady' : 'Align card edges inside ring';
      this.lockStreak = 0;
    } else {
      this.blurStreak = 0;
      nextState = 'searching';
      message = 'Center card in ring';
      this.lockStreak = 0;
    }

    this._setRingState(nextState, message, metrics);

    if (
      this.autoCapture &&
      nextState === 'locked' &&
      this.lockStreak >= AUTO_CAPTURE_STREAK &&
      Date.now() - this.lastAutoCaptureTs >= AUTO_CAPTURE_COOLDOWN_MS
    ) {
      this.lastAutoCaptureTs = Date.now();
      this.lockStreak = 0;
      this.captureFrame('camera-auto');
    }
  }

  _setRingState(state, message, metrics = null) {
    this.qualityState = state;
    // Map extended states onto existing ring CSS visual states cleanly
    const visualState = state === 'blurry' ? 'glare' : state === 'capturing' ? 'locked' : state;
    if (this.overlayEl) {
      this.overlayEl.dataset.ringState = visualState;
    }
    if (this.statusPillEl) {
      this.statusPillEl.textContent = message;
      this.statusPillEl.dataset.ringState = visualState;
    }
    if (typeof this.onStateChange === 'function') {
      this.onStateChange({ active: this.active, quality: state, message, metrics });
    }
  }
}

/**
 * Computes fast CV quality metrics on a ring ROI (typically 160×224):
 * - sharpness: variance of 4-neighbor Laplacian in card interior
 * - tenengrad: mean squared normalized Sobel gradient energy in card interior
 * - edgeContrast: mean gradient magnitude near the 4 perimeter strips
 * - glareRatio: fraction of near-white specular clipped pixels
 * - interiorStd: luma standard deviation (rejects flat walls/desks)
 * - isBlurry: calibrated blur flag (catches out-of-focus / close-up shots)
 */
export function analyzeCardRingFrame(rgba, w, h) {
  const n = w * h;
  const gray = new Float32Array(n);
  let glareCount = 0;

  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    if (r > 246 && g > 246 && b > 246) glareCount += 1;
  }

  // Interior sharpness (Laplacian variance + Tenengrad Sobel energy) + luma stddev
  const x0 = Math.max(1, Math.floor(w * 0.12));
  const x1 = Math.min(w - 1, Math.floor(w * 0.88));
  const y0 = Math.max(1, Math.floor(h * 0.10));
  const y1 = Math.min(h - 1, Math.floor(h * 0.90));

  let lapSum = 0;
  let lapSqSum = 0;
  let tenSum = 0;
  let lumaSum = 0;
  let lumaSqSum = 0;
  let count = 0;

  for (let y = y0; y < y1; y += 2) {
    const rowUp = (y - 1) * w;
    const row = y * w;
    const rowDn = (y + 1) * w;
    for (let x = x0; x < x1; x += 2) {
      const idx = row + x;
      const c = gray[idx];
      const lap = -4 * c + gray[idx - 1] + gray[idx + 1] + gray[rowUp + x] + gray[rowDn + x];
      const gx =
        (gray[rowUp + x + 1] + 2 * gray[row + x + 1] + gray[rowDn + x + 1]) -
        (gray[rowUp + x - 1] + 2 * gray[row + x - 1] + gray[rowDn + x - 1]);
      const gy =
        (gray[rowDn + x - 1] + 2 * gray[rowDn + x] + gray[rowDn + x + 1]) -
        (gray[rowUp + x - 1] + 2 * gray[rowUp + x] + gray[rowUp + x + 1]);
      const gxN = gx * 0.25;
      const gyN = gy * 0.25;
      lapSum += lap;
      lapSqSum += lap * lap;
      tenSum += gxN * gxN + gyN * gyN;
      lumaSum += c;
      lumaSqSum += c * c;
      count += 1;
    }
  }

  const lapMean = count > 0 ? lapSum / count : 0;
  const sharpness = count > 0 ? Math.max(0, lapSqSum / count - lapMean * lapMean) : 0;
  const tenengrad = count > 0 ? tenSum / count : 0;
  const lumaMean = count > 0 ? lumaSum / count : 0;
  const interiorStd = count > 0 ? Math.sqrt(Math.max(0, lumaSqSum / count - lumaMean * lumaMean)) : 0;

  // Edge contrast along the 4 ring borders (outer 9% band)
  const bx = Math.max(4, Math.floor(w * 0.08));
  const by = Math.max(4, Math.floor(h * 0.08));
  let gradSum = 0;
  let gradCount = 0;

  // Left & right border vertical edges
  for (let y = by; y < h - by; y += 2) {
    const row = y * w;
    for (let x = 2; x < bx; x += 2) {
      gradSum += Math.abs(gray[row + x + 1] - gray[row + x - 1]);
      gradCount += 1;
    }
    for (let x = w - bx; x < w - 2; x += 2) {
      gradSum += Math.abs(gray[row + x + 1] - gray[row + x - 1]);
      gradCount += 1;
    }
  }
  // Top & bottom border horizontal edges
  for (let x = bx; x < w - bx; x += 2) {
    for (let y = 2; y < by; y += 2) {
      gradSum += Math.abs(gray[(y + 1) * w + x] - gray[(y - 1) * w + x]);
      gradCount += 1;
    }
    for (let y = h - by; y < h - 2; y += 2) {
      gradSum += Math.abs(gray[(y + 1) * w + x] - gray[(y - 1) * w + x]);
      gradCount += 1;
    }
  }

  const edgeContrast = gradCount > 0 ? gradSum / gradCount : 0;
  const glareRatio = glareCount / Math.max(1, n);
  const sharpnessRounded = Math.round(sharpness);
  const tenengradRounded = Math.round(tenengrad);
  const isBlurry =
    sharpnessRounded < BLUR_SHARPNESS_HARD_MIN ||
    (sharpnessRounded < BLUR_SHARPNESS_SOFT_MIN && tenengradRounded < BLUR_TENENGRAD_SOFT_MIN);

  return {
    sharpness: sharpnessRounded,
    tenengrad: tenengradRounded,
    edgeContrast: Math.round(edgeContrast * 10) / 10,
    interiorStd: Math.round(interiorStd * 10) / 10,
    glareRatio: Math.round(glareRatio * 1000) / 1000,
    isBlurry,
  };
}

/**
 * Convenience helper to compute sharpness/blur/glare quality metrics on any
 * card crop canvas (including uploaded, dropped, or pasted photos).
 */
export function analyzeCanvasQuality(canvas) {
  if (!canvas || !canvas.width || !canvas.height) return null;
  const tmp = document.createElement('canvas');
  tmp.width = SAMPLE_W;
  tmp.height = SAMPLE_H;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'medium';
  ctx.drawImage(canvas, 0, 0, SAMPLE_W, SAMPLE_H);
  const img = ctx.getImageData(0, 0, SAMPLE_W, SAMPLE_H);
  return analyzeCardRingFrame(img.data, SAMPLE_W, SAMPLE_H);
}

// ── File Upload / Drag & Drop / Clipboard Paste Helpers ─────────────────────

/**
 * Loads an image File/Blob into a memory-safe HTMLCanvasElement.
 */
export async function imageBlobToCanvas(blob) {
  let bitmap = null;
  if (typeof createImageBitmap === 'function') {
    try {
      bitmap = await createImageBitmap(blob);
    } catch {
      bitmap = null;
    }
  }

  if (bitmap) {
    const scale = Math.min(1, MAX_UPLOAD_LONG_EDGE / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const ctx = canvas.getContext('2d');
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    return canvas;
  }

  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = reject;
      el.src = url;
    });
    const scale = Math.min(1, MAX_UPLOAD_LONG_EDGE / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas;
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Wires multi-file input, drag-and-drop zone, and Ctrl+V paste handler.
 * @param {{
 *   fileInputEl: HTMLInputElement,
 *   dropZoneEl: HTMLElement,
 *   isPasteEnabled: () => boolean,
 *   onImages: (items: Array<{ canvas: HTMLCanvasElement, filename: string, source: string }>) => void
 * }} opts
 */
export function wireBatchImageInputs({ fileInputEl, dropZoneEl, isPasteEnabled, onImages }) {
  async function handleFiles(fileList, source) {
    const files = Array.from(fileList || []).filter((f) => f && f.type.startsWith('image/'));
    if (!files.length) return;
    const loaded = [];
    for (const file of files) {
      try {
        const canvas = await imageBlobToCanvas(file);
        loaded.push({ canvas, filename: file.name || `${source}.jpg`, source });
      } catch (err) {
        console.warn('[camera] Could not decode image file:', file.name, err);
      }
    }
    if (loaded.length) {
      onImages(loaded);
    }
  }

  if (fileInputEl) {
    fileInputEl.addEventListener('change', async (ev) => {
      const files = ev.target.files;
      await handleFiles(files, 'upload');
      fileInputEl.value = '';
    });
  }

  if (dropZoneEl) {
    const prevent = (e) => {
      e.preventDefault();
      e.stopPropagation();
    };
    ['dragenter', 'dragover'].forEach((evt) => {
      dropZoneEl.addEventListener(evt, (e) => {
        prevent(e);
        dropZoneEl.classList.add('is-dragover');
      });
    });
    ['dragleave', 'drop'].forEach((evt) => {
      dropZoneEl.addEventListener(evt, (e) => {
        prevent(e);
        dropZoneEl.classList.remove('is-dragover');
      });
    });
    dropZoneEl.addEventListener('drop', (e) => {
      if (e.dataTransfer?.files?.length) {
        handleFiles(e.dataTransfer.files, 'drop');
      }
    });
  }

  document.addEventListener('paste', async (e) => {
    if (typeof isPasteEnabled === 'function' && !isPasteEnabled()) return;
    const tag = (document.activeElement?.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || document.activeElement?.isContentEditable) return;

    const items = e.clipboardData?.items;
    if (!items) return;
    const imageFiles = [];
    for (const item of items) {
      if (item.type && item.type.startsWith('image/')) {
        const blob = item.getAsFile();
        if (blob) imageFiles.push(blob);
      }
    }
    if (imageFiles.length) {
      e.preventDefault();
      await handleFiles(imageFiles, 'paste');
    }
  });
}
