/**
 * Live Rear Camera Green-Ring Card Scanner + Batch Upload / Drag-Drop / Clipboard Paste
 *
 * Samples video frames at ~5 Hz inside the 2.5:3.5 alignment ring to compute:
 *  - Laplacian sharpness variance + Tenengrad Sobel energy (focus check + blur coach)
 *  - Ring-edge contrast (card alignment presence check)
 *  - Glare ratio (overexposed specular highlight warning)
 *
 * V3 Hardware Capture Pipeline:
 *  - 4K -> 1080p -> unconstrained stream cascade + continuous AF/AE/AWB controls
 *  - Hardware optical/digital zoom detection & user-controlled clamping via getZoomCapabilities() / setZoom()
 *  - Path 1: Full-sensor still capture via ImageCapture.takePhoto() with exact 2.5:3.5 ring FOV mapping
 *  - Path 2: Deterministic 8-frame Lucky-Imaging burst + top-4 sub-pixel stacking via image-enhance.js fuseBurstFrames()
 */

const SAMPLE_W = 160;
const SAMPLE_H = 224; // exact 2.5:3.5 ratio (160 / 224 = 0.7143)
const SAMPLE_INTERVAL_MS = 75; // ~13.3 Hz capped desktop cadence while <video> renders at 60 FPS
const MOBILE_SAMPLE_INTERVAL_MS = 125; // ~8 Hz timer-paced mobile cadence (zero 60Hz rAF wakeups)
const MOBILE_IDLE_SAMPLE_MS = 280; // ~3.5 Hz idle thermal-cool mobile cadence
const MOBILE_MANUAL_SAMPLE_MS = 260; // ~3.8 Hz manual-shutter mobile cadence
const MOBILE_SWAP_SAMPLE_MS = 220; // ~4.5 Hz post-capture swap-watch cadence
const MOBILE_AUTO_CAPTURE_STREAK = 3; // Rapid mobile auto-lock streak
const MOBILE_LOCK_READY_STREAK = 2; // Rapid mobile Locked state streak
const MOBILE_CARD_REMOVAL_STREAK = 2; // Rapid mobile card-swap detection streak
const MOBILE_CAPTURE_HOLD_MS = 950; // Rapid mobile post-capture confirmation hold
const MOBILE_AUTO_CAPTURE_COOLDOWN_MS = 1200; // Rapid mobile auto-capture cooldown
const MOBILE_BURST_DURATION_MS = 280; // Shorter mobile burst window for soft/glary frames
const MOBILE_IDLE_SLEEP_MS = 45000; // Auto-rest rear camera after 45s idle searching on phone
const DESKTOP_IDLE_SLEEP_MS = 90000; // Auto-rest webcam after 90s idle searching on desktop
const IDLE_SEARCH_BACKOFF_FRAMES = 6; // Enter idle cadence after 6 empty search frames
const CRISP_BURST_SKIP_SHARPNESS = 180; // Skip CPU stacking when burst winner is already tack-sharp & low-glare
const LOW_LIGHT_LUMA_THRESHOLD = 48; // Zero-cost low-light coach cue from existing lumaMean
const AUTO_CAPTURE_STREAK = 6; // ~450-550ms steady lock at ~13.3 Hz
const LOCK_READY_STREAK = 4; // ~300ms steady lock before showing Locked
const BLUR_WARN_STREAK = 6; // ~450ms blurry before blur coach warning
const AUTO_CAPTURE_COOLDOWN_MS = 2500;
const MAX_UPLOAD_LONG_EDGE = 2400;
const MOBILE_MAX_CAPTURE_LONG_EDGE = 1440;
const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const MAX_UPLOAD_PIXELS = 64e6;
const IMAGE_FILE_EXT_RE = /\.(jpe?g|png|webp|heic|heif|gif)$/i;
const BURST_FRAME_COUNT = 8;
const MOBILE_BURST_FRAME_COUNT = 5;
const BURST_DURATION_MS = 500;
const BURST_TOP_STACK_COUNT = 4;
const MOBILE_BURST_TOP_STACK_COUNT = 3;

function isMobilePhone() {
  if (typeof window === 'undefined') return false;
  try {
    if (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) {
      return true;
    }
  } catch {
    // ignore
  }
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent || '' : '';
  return /iPhone|iPad|iPod|Android/i.test(ua);
}
const STILL_CAPTURE_TIMEOUT_MS = 2500;
const BLUR_SHARPNESS_HARD_MIN = 55;
const BLUR_SHARPNESS_SOFT_MIN = 80;
const BLUR_TENENGRAD_SOFT_MIN = 220;
const CAPTURE_HOLD_MS = 1800;
const CARD_REMOVAL_STREAK = 4; // ~300ms at 75ms cadence
const CARD_SWAP_L1_DIFF = 26;
const FRAME_STABLE_L1_MAX = 18;
const THUMB_W = 16;
const THUMB_H = 22;
const SHUTTER_REENABLE_MS = 450;

// Persistent reusable analysis scratch buffers (zero per-frame GC churn)
let _ringGrayBuf = null;
let _qualityCanvas = null;
let _qualityCtx = null;

function getRingGrayBuf(n) {
  if (!_ringGrayBuf || _ringGrayBuf.length < n) {
    _ringGrayBuf = new Float32Array(n);
  }
  return _ringGrayBuf;
}

function getQualityCanvas() {
  if (!_qualityCanvas) {
    _qualityCanvas = document.createElement('canvas');
    _qualityCanvas.width = SAMPLE_W;
    _qualityCanvas.height = SAMPLE_H;
    _qualityCtx = _qualityCanvas.getContext('2d', { willReadFrequently: true });
    _qualityCtx.imageSmoothingEnabled = true;
    _qualityCtx.imageSmoothingQuality = 'medium';
  }
  return _qualityCtx;
}

function defaultZoomCapabilities() {
  return { supported: false, min: 1, max: 1, step: 0.1, current: 1 };
}

function withTimeout(promise, ms, label = 'operation') {
  let timerId = null;
  const timeoutPromise = new Promise((_, reject) => {
    timerId = window.setTimeout(() => {
      reject(new Error(`${label} timed out after ${ms}ms`));
    }, ms);
  });
  return Promise.race([promise, timeoutPromise]).finally(() => {
    if (timerId !== null) window.clearTimeout(timerId);
  });
}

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
    this.zoomCaps = defaultZoomCapabilities();
    this.autoCapture = false;
    this.ecoMode = true;
    this.soundEnabled = true;
    this.autoPausedReason = null;
    this.active = false;
    this.qualityState = 'idle'; // 'idle' | 'searching' | 'aligning' | 'locked' | 'glare' | 'blurry' | 'capturing' | 'captured' | 'swap' | 'paused'
    this.lockStreak = 0;
    this.blurStreak = 0;
    this._idleSearchStreak = 0;
    this._lastActivityTs = 0;
    this._reviewHold = false;
    this._viewportPaused = false;
    this.lastAutoCaptureTs = 0;
    this.sampleTimer = null;
    this._sampleTimeout = null;
    this._rafId = null;
    this._lastSampleTs = 0;
    this._samplingFrame = false;
    this._lastVisualState = '';
    this._lastStatusMessage = '';
    this._capturingBurst = false;
    this._sessionId = 0;
    this._boundTrack = null;
    this._boundTrackEnded = null;
    this._boundVisibilityChange = null;
    this._boundResize = null;
    this._cachedVideoRect = null;
    this._cachedVideoRectTs = 0;
    this._captureConfirmUntil = 0;
    this._captureConfirmTimer = null;
    this._shutterEnableTimer = null;
    this._awaitingCardRemoval = false;
    this._removalStreak = 0;
    this._lastCaptureThumb = null;
    this._prevSampleThumb = null;
    this._lastSteadyCapture = false;
    this._audioCtx = null;

    this.sampleCanvas = document.createElement('canvas');
    this.sampleCanvas.width = SAMPLE_W;
    this.sampleCanvas.height = SAMPLE_H;
    this.sampleCtx = this.sampleCanvas.getContext('2d', { willReadFrequently: true });
  }

  setAutoCapture(enabled) {
    this.autoCapture = Boolean(enabled);
    this.lockStreak = 0;
    this._idleSearchStreak = 0;
    this.markActivity();
    if (!this.autoCapture) {
      this._awaitingCardRemoval = false;
      this._removalStreak = 0;
      this._lastCaptureThumb = null;
    }
  }

  setEcoMode(enabled) {
    this.ecoMode = Boolean(enabled);
    this._idleSearchStreak = 0;
    this.markActivity();
  }

  setSoundEnabled(enabled) {
    this.soundEnabled = Boolean(enabled);
    if (!this.soundEnabled && this._audioCtx && typeof this._audioCtx.suspend === 'function') {
      try {
        Promise.resolve(this._audioCtx.suspend()).catch(() => {});
      } catch {
        // ignore
      }
    }
  }

  markActivity() {
    this._lastActivityTs = Date.now();
  }

  setReviewHold(held) {
    const next = Boolean(held);
    if (next === this._reviewHold) return;
    this._reviewHold = next;
    this._syncPauseState();
  }

  setViewportPaused(paused) {
    const next = Boolean(paused);
    if (next === this._viewportPaused) return;
    this._viewportPaused = next;
    this._syncPauseState();
  }

  _syncPauseState() {
    if (this._reviewHold || this._viewportPaused) {
      this.lockStreak = 0;
      this.blurStreak = 0;
      this._captureConfirmUntil = 0;
      this._clearCaptureConfirmTimer();
      this._setRingState(
        'paused',
        this._reviewHold ? '✓ Scan Complete — Review card' : 'Camera paused while scrolling'
      );
      return;
    }
    if (this.active) {
      this._awaitingCardRemoval = false;
      this._removalStreak = 0;
      this._lastCaptureThumb = null;
      this._prevSampleThumb = null;
      this.lockStreak = 0;
      this.markActivity();
      this._setRingState('searching', 'Center card in ring');
    }
  }

  async start() {
    this.stop();
    const sessionId = ++this._sessionId;

    const stopLocalStream = (s) => {
      if (!s) return;
      for (const t of s.getTracks()) {
        try {
          t.stop();
        } catch {
          // ignore
        }
      }
    };

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this._showFallback('Camera API unavailable in this browser or context (HTTPS required on mobile). Use Upload, Drag & Drop, or Ctrl+V Paste below.');
      return false;
    }

    const mobile = isMobilePhone();
    const constraintAttempts = mobile
      ? [
          {
            video: {
              facingMode: { ideal: this.facingMode },
              width: { ideal: 1920 },
              height: { ideal: 1080 },
              ...(this.ecoMode ? { frameRate: { ideal: 20, max: 24 } } : {}),
            },
            audio: false,
          },
          {
            video: {
              facingMode: { ideal: this.facingMode },
              width: { ideal: 1920 },
              height: { ideal: 1080 },
            },
            audio: false,
          },
          { video: true, audio: false },
        ]
      : [
          {
            video: {
              facingMode: { ideal: this.facingMode },
              width: { ideal: 3840 },
              height: { ideal: 2160 },
            },
            audio: false,
          },
          {
            video: {
              facingMode: { ideal: this.facingMode },
              width: { ideal: 1920 },
              height: { ideal: 1080 },
            },
            audio: false,
          },
          { video: true, audio: false },
        ];

    let stream = null;
    let lastErr = null;
    for (const constraints of constraintAttempts) {
      if (sessionId !== this._sessionId) return false;
      try {
        const candidate = await navigator.mediaDevices.getUserMedia(constraints);
        if (sessionId !== this._sessionId) {
          stopLocalStream(candidate);
          return false;
        }
        stream = candidate;
        lastErr = null;
        break;
      } catch (err) {
        if (sessionId !== this._sessionId) return false;
        lastErr = err;
        if (
          err?.name === 'NotAllowedError' ||
          err?.name === 'PermissionDeniedError' ||
          err?.name === 'SecurityError' ||
          err?.name === 'NotReadableError' ||
          err?.name === 'TrackStartError'
        ) {
          break;
        }
      }
    }

    if (sessionId !== this._sessionId) {
      stopLocalStream(stream);
      return false;
    }

    if (!stream) {
      let msg;
      if (lastErr?.name === 'NotAllowedError' || lastErr?.name === 'PermissionDeniedError') {
        msg = 'Camera permission denied. Allow camera access or use Upload / Drag & Drop / Ctrl+V below.';
      } else if (lastErr?.name === 'SecurityError') {
        msg = 'Camera access requires a secure HTTPS connection. Use Photo Upload, Drag & Drop, or Ctrl+V Paste below.';
      } else if (lastErr?.name === 'NotReadableError' || lastErr?.name === 'TrackStartError') {
        msg = 'Camera is currently in use by another app or tab. Close it and retry, or use Photo Upload below.';
      } else {
        msg = 'No camera detected on this device. Use Photo Upload, Drag & Drop, or Ctrl+V Paste below.';
      }
      this._showFallback(msg);
      return false;
    }

    this.videoEl.playsInline = true;
    this.videoEl.defaultMuted = true;
    this.videoEl.muted = true;
    this.videoEl.setAttribute('playsinline', '');
    this.videoEl.setAttribute('webkit-playsinline', '');
    this.videoEl.setAttribute('autoplay', '');
    this.videoEl.setAttribute('muted', '');
    this.videoEl.srcObject = stream;

    let playFailed = false;
    try {
      await this.videoEl.play();
    } catch {
      playFailed = true;
    }

    if (sessionId !== this._sessionId) {
      stopLocalStream(stream);
      if (this.videoEl && this.videoEl.srcObject === stream) {
        this.videoEl.srcObject = null;
      }
      return false;
    }

    if (playFailed || this.videoEl.paused) {
      stopLocalStream(stream);
      if (this.videoEl && this.videoEl.srcObject === stream) {
        this.videoEl.srcObject = null;
      }
      this._showFallback('Camera preview could not autoplay. Tap Start Camera to resume or use Upload Photos below.');
      return false;
    }

    this.stream = stream;
    this.track = stream.getVideoTracks()[0] || null;
    this.torchOn = false;
    await this._applyContinuousControls();

    if (sessionId !== this._sessionId) {
      stopLocalStream(stream);
      if (this.stream === stream) {
        this.stream = null;
        this.track = null;
      }
      if (this.videoEl && this.videoEl.srcObject === stream) {
        this.videoEl.srcObject = null;
      }
      return false;
    }

    if (!this.track || this.track.readyState === 'ended') {
      stopLocalStream(stream);
      this.stream = null;
      this.track = null;
      if (this.videoEl && this.videoEl.srcObject === stream) {
        this.videoEl.srcObject = null;
      }
      this._showFallback('Camera stream ended unexpectedly. Tap Start Camera to retry or use Upload Photos below.');
      return false;
    }

    this._detectTorchSupport();
    this._detectZoomCapabilities();
    this._hideFallback();
    this.active = true;
    this.autoPausedReason = null;
    this._reviewHold = false;
    this._viewportPaused = false;
    this.lockStreak = 0;
    this.blurStreak = 0;
    this._idleSearchStreak = 0;
    this._lastActivityTs = Date.now();
    this._cachedVideoRect = null;
    this._cachedVideoRectTs = 0;
    this._capturingBurst = false;
    this._samplingFrame = false;
    this._lastSampleTs = 0;
    this._clearCaptureTimers();
    this._captureConfirmUntil = 0;
    this._awaitingCardRemoval = false;
    this._removalStreak = 0;
    this._lastCaptureThumb = null;
    this._prevSampleThumb = null;
    this._lastSteadyCapture = false;
    this._attachLifecycleListeners(sessionId);
    this._setRingState('searching', 'Center card in ring');

    this._scheduleAnalysisLoop();
    return true;
  }

  _attachLifecycleListeners(sessionId) {
    this._detachLifecycleListeners();

    if (this.track && typeof this.track.addEventListener === 'function') {
      const boundTrack = this.track;
      this._boundTrack = boundTrack;
      this._boundTrackEnded = () => {
        if (sessionId !== this._sessionId || !this.active) return;
        this.stop();
        this._showFallback('Camera stream ended. Tap Start Camera to resume or use Upload Photos below.');
      };
      boundTrack.addEventListener('ended', this._boundTrackEnded, { once: true });
    }

    if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
      this._boundVisibilityChange = () => {
        if (sessionId !== this._sessionId || !this.active) return;
        if (document.hidden) {
          this.lockStreak = 0;
          this.blurStreak = 0;
          if (this.ecoMode || isMobilePhone()) {
            this.stop();
            this.autoPausedReason = 'background';
            this._showFallback('Camera paused while in background — Tap Start to resume.');
          }
          return;
        }
        if (!this.track || this.track.readyState === 'ended') {
          this.stop();
          this._showFallback('Camera paused in background. Tap Start Camera to resume or use Upload Photos below.');
          return;
        }
        if (this.videoEl && this.videoEl.paused) {
          Promise.resolve(this.videoEl.play()).catch(() => {
            if (sessionId !== this._sessionId || !this.active) return;
            this.stop();
            this._showFallback('Camera paused in background. Tap Start Camera to resume or use Upload Photos below.');
          });
        }
      };
      document.addEventListener('visibilitychange', this._boundVisibilityChange);
    }

    if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
      this._boundResize = () => {
        this._cachedVideoRect = null;
        this._cachedVideoRectTs = 0;
      };
      window.addEventListener('resize', this._boundResize, { passive: true });
      window.addEventListener('orientationchange', this._boundResize, { passive: true });
    }
  }

  _detachLifecycleListeners() {
    if (this._boundTrack && this._boundTrackEnded) {
      try {
        this._boundTrack.removeEventListener('ended', this._boundTrackEnded);
      } catch {
        // ignore
      }
    }
    this._boundTrack = null;
    this._boundTrackEnded = null;

    if (this._boundVisibilityChange && typeof document !== 'undefined') {
      try {
        document.removeEventListener('visibilitychange', this._boundVisibilityChange);
      } catch {
        // ignore
      }
    }
    this._boundVisibilityChange = null;

    if (this._boundResize && typeof window !== 'undefined') {
      try {
        window.removeEventListener('resize', this._boundResize);
        window.removeEventListener('orientationchange', this._boundResize);
      } catch {
        // ignore
      }
    }
    this._boundResize = null;
  }

  _computeNextMobileDelay() {
    if (this._reviewHold || this._viewportPaused) {
      return 500;
    }
    if (Date.now() < this._captureConfirmUntil) {
      return Math.max(MOBILE_SAMPLE_INTERVAL_MS, this._captureConfirmUntil - Date.now() + 20);
    }
    if (!this.ecoMode) return MOBILE_SAMPLE_INTERVAL_MS;
    if (this._awaitingCardRemoval) return MOBILE_SWAP_SAMPLE_MS;
    if (!this.autoCapture) return MOBILE_MANUAL_SAMPLE_MS;
    if (this._idleSearchStreak >= IDLE_SEARCH_BACKOFF_FRAMES) return MOBILE_IDLE_SAMPLE_MS;
    return MOBILE_SAMPLE_INTERVAL_MS;
  }

  _shouldIdleSleep() {
    if (this._reviewHold) {
      this.markActivity();
      return false;
    }
    if (!this.ecoMode || this._capturingBurst || this._lastActivityTs <= 0) return false;
    const sleepLimit = isMobilePhone() ? MOBILE_IDLE_SLEEP_MS : DESKTOP_IDLE_SLEEP_MS;
    if (Date.now() - this._lastActivityTs < sleepLimit) return false;
    return (
      this.qualityState === 'searching' ||
      this.qualityState === 'swap' ||
      this.qualityState === 'idle'
    );
  }

  _scheduleAnalysisLoop() {
    this._cancelAnalysisLoop();
    const sessionId = this._sessionId;
    if (isMobilePhone()) {
      const mobileTick = () => {
        this._sampleTimeout = null;
        if (!this.active || sessionId !== this._sessionId) return;
        const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
        try {
          if (typeof document !== 'undefined' && document.hidden) {
            this.lockStreak = 0;
            this.blurStreak = 0;
          } else if (this._shouldIdleSleep()) {
            this.stop();
            this.autoPausedReason = 'idle-sleep';
            this._showFallback('Camera resting to keep phone cool — Tap viewfinder or Start to resume.');
            return;
          } else if (!this._samplingFrame && !this._capturingBurst) {
            if (this._lastSampleTs > 0 && now - this._lastSampleTs > 600) {
              this.lockStreak = 0;
              this.blurStreak = 0;
            }
            this._lastSampleTs = now;
            this._sampleFrame();
          }
        } catch {
          // Never allow a transient mobile frame read error to kill the loop
        } finally {
          if (this.active && sessionId === this._sessionId) {
            this._sampleTimeout = window.setTimeout(mobileTick, this._computeNextMobileDelay());
          }
        }
      };
      this._sampleTimeout = window.setTimeout(mobileTick, this._computeNextMobileDelay());
      return;
    }
    if (typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function') {
      const tick = (now) => {
        this._rafId = null;
        if (!this.active || sessionId !== this._sessionId) return;
        try {
          if (typeof document !== 'undefined' && document.hidden) {
            this.lockStreak = 0;
            this.blurStreak = 0;
          } else if (this._shouldIdleSleep()) {
            this.stop();
            this.autoPausedReason = 'idle-sleep';
            this._showFallback('Camera resting to keep phone cool — Tap viewfinder or Start to resume.');
            return;
          } else if (
            !this._samplingFrame &&
            !this._capturingBurst &&
            (this._lastSampleTs === 0 || now - this._lastSampleTs >= SAMPLE_INTERVAL_MS)
          ) {
            if (this._lastSampleTs > 0 && now - this._lastSampleTs > 500) {
              this.lockStreak = 0;
              this.blurStreak = 0;
            }
            this._lastSampleTs = now;
            this._sampleFrame();
          }
        } catch {
          // Never allow a transient mobile frame read error (e.g. InvalidStateError) to kill the rAF loop
        } finally {
          if (this.active && sessionId === this._sessionId) {
            this._rafId = window.requestAnimationFrame(tick);
          }
        }
      };
      this._rafId = window.requestAnimationFrame(tick);
    } else {
      this.sampleTimer = window.setInterval(() => {
        if (!this.active || sessionId !== this._sessionId) return;
        if (typeof document !== 'undefined' && document.hidden) {
          this.lockStreak = 0;
          this.blurStreak = 0;
          return;
        }
        const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
        if (this._lastSampleTs > 0 && now - this._lastSampleTs > 500) {
          this.lockStreak = 0;
          this.blurStreak = 0;
        }
        if (!this._samplingFrame && !this._capturingBurst) {
          this._lastSampleTs = now;
          try {
            this._sampleFrame();
          } catch {
            // ignore transient frame read errors
          }
        }
      }, SAMPLE_INTERVAL_MS);
    }
  }

  _cancelAnalysisLoop() {
    if (this._sampleTimeout !== null) {
      window.clearTimeout(this._sampleTimeout);
      this._sampleTimeout = null;
    }
    if (this._rafId !== null && typeof window !== 'undefined' && typeof window.cancelAnimationFrame === 'function') {
      window.cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    if (this.sampleTimer !== null) {
      window.clearInterval(this.sampleTimer);
      this.sampleTimer = null;
    }
  }

  getZoomCapabilities() {
    return { ...this.zoomCaps };
  }

  async setZoom(level) {
    if (
      !this.active ||
      !this.track ||
      !this.zoomCaps?.supported ||
      typeof this.track.applyConstraints !== 'function'
    ) {
      return null;
    }
    const num = Number(level);
    if (!Number.isFinite(num)) return null;
    const clamped = Math.max(this.zoomCaps.min, Math.min(this.zoomCaps.max, num));
    try {
      await this.track.applyConstraints({ advanced: [{ zoom: clamped }] });
      this.zoomCaps.current = clamped;
      return clamped;
    } catch {
      return null;
    }
  }

  _detectZoomCapabilities() {
    this.zoomCaps = defaultZoomCapabilities();
    try {
      const caps = this.track?.getCapabilities?.();
      const z = caps && typeof caps === 'object' ? caps.zoom : null;
      if (z && typeof z === 'object') {
        const min = Number(z.min);
        const max = Number(z.max);
        if (Number.isFinite(min) && Number.isFinite(max) && max > min) {
          const rawStep = Number(z.step);
          const step = Number.isFinite(rawStep) && rawStep > 0 ? rawStep : 0.1;
          const settingsZoom = Number(this.track?.getSettings?.()?.zoom);
          const defaultZoom = min <= 1 && max >= 1 ? 1 : min;
          const current = Number.isFinite(settingsZoom)
            ? Math.max(min, Math.min(max, settingsZoom))
            : defaultZoom;
          this.zoomCaps = { supported: true, min, max, step, current };
        }
      }
    } catch {
      this.zoomCaps = defaultZoomCapabilities();
    }
    return this.getZoomCapabilities();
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
    this._sessionId += 1;
    this._clearCaptureTimers();
    this._detachLifecycleListeners();
    this._cancelAnalysisLoop();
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
    this._reviewHold = false;
    this._viewportPaused = false;
    this.torchOn = false;
    this.torchSupported = false;
    this.zoomCaps = defaultZoomCapabilities();
    this.lockStreak = 0;
    this.blurStreak = 0;
    this._idleSearchStreak = 0;
    this._cachedVideoRect = null;
    this._cachedVideoRectTs = 0;
    this._capturingBurst = false;
    this._samplingFrame = false;
    this._lastSampleTs = 0;
    this._captureConfirmUntil = 0;
    this._awaitingCardRemoval = false;
    this._removalStreak = 0;
    this._lastCaptureThumb = null;
    this._prevSampleThumb = null;
    this._lastSteadyCapture = false;
    if (this._audioCtx && typeof this._audioCtx.suspend === 'function') {
      try {
        Promise.resolve(this._audioCtx.suspend()).catch(() => {});
      } catch {
        // ignore
      }
    }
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
   * V3 Capture Pipeline:
   *  - Path 1: Hardware full-sensor still via ImageCapture.takePhoto() (when supported & preferStill !== false),
   *    mapping exact 2.5:3.5 ring FOV from rendered <video> to full sensor resolution (up to 2400px).
   *  - Path 2: Deterministic 8-frame Lucky-Imaging burst (~500ms) -> keep top 4 sharpest low-glare frames ->
   *    safe sub-pixel stacking via image-enhance.js fuseBurstFrames() with automatic single-frame fallback.
   */
  async captureFrame(sourceLabel = 'camera-manual', opts = {}) {
    if (!this.active || !this.videoEl || this.videoEl.videoWidth < 32) return null;
    if (this._capturingBurst) return null;

    const sessionId = this._sessionId;
    this.lockStreak = 0;
    this.blurStreak = 0;
    this._clearCaptureTimers();
    this._captureConfirmUntil = 0;
    if (sourceLabel !== 'camera-auto') {
      // Manual shutter explicitly overrides any pending post-capture swap hold
      this._awaitingCardRemoval = false;
      this._removalStreak = 0;
      this._lastCaptureThumb = null;
    }

    const mobile = isMobilePhone();
    const defaultBurst = mobile ? MOBILE_BURST_FRAME_COUNT : BURST_FRAME_COUNT;
    const defaultBurstDuration = mobile && this.ecoMode ? MOBILE_BURST_DURATION_MS : BURST_DURATION_MS;
    const topStackCap = mobile ? MOBILE_BURST_TOP_STACK_COUNT : BURST_TOP_STACK_COUNT;
    const captureMaxEdge = mobile ? MOBILE_MAX_CAPTURE_LONG_EDGE : MAX_UPLOAD_LONG_EDGE;
    const burstCount = Math.max(1, Math.min(12, Number(opts.burstFrames) || defaultBurst));
    const totalMs = Math.max(0, Number(opts.burstDurationMs ?? defaultBurstDuration));
    const stepMs = burstCount > 1 ? Math.max(30, Math.round(totalMs / (burstCount - 1))) : 0;

    this._capturingBurst = true;
    if (this.shutterBtnEl) this.shutterBtnEl.disabled = true;

    const topEntries = [];
    let totalCaptured = 0;
    let capturedOk = false;
    try {
      // Path 1: Hardware full-sensor still capture via ImageCapture.takePhoto()
      const stillResult = await this._tryTakePhotoStill(sourceLabel, opts, sessionId);
      if (stillResult && stillResult.canvas) {
        capturedOk = true;
        if (typeof this.onCapture === 'function') {
          this.onCapture(stillResult.canvas, stillResult.options);
        }
        return stillResult.canvas;
      }

      if (sessionId !== this._sessionId || !this.active || !this.videoEl || this.videoEl.videoWidth < 32) {
        return null;
      }

      // Path 2: Deterministic 8-Frame Lucky-Imaging Burst + Sub-Pixel Stacking
      if (burstCount > 1) {
        this._setRingState('capturing', 'Picking sharpest frames…');
      }

      let lockedRoi = null;
      let lockedInnerRoi = null;
      let lockedOutW = 0;
      let lockedOutH = 0;

      for (let i = 0; i < burstCount; i++) {
        if (
          sessionId !== this._sessionId ||
          !this.active ||
          !this.videoEl ||
          this.videoEl.readyState < 2 ||
          this.videoEl.videoWidth < 32
        ) {
          break;
        }

        if (!lockedRoi) {
          lockedRoi = this._computeVideoRingRect(0.10);
          lockedInnerRoi = this._computeVideoRingRect(0.03);
          const scale = Math.min(1, captureMaxEdge / Math.max(lockedRoi.w, lockedRoi.h));
          lockedOutW = Math.max(120, Math.round(lockedRoi.w * scale));
          lockedOutH = Math.max(168, Math.round(lockedRoi.h * scale));
        }

        const outCanvas = document.createElement('canvas');
        outCanvas.width = lockedOutW;
        outCanvas.height = lockedOutH;
        const ctx = outCanvas.getContext('2d', { willReadFrequently: true });
        if (!ctx || !this.sampleCtx) {
          outCanvas.width = 0;
          outCanvas.height = 0;
          continue;
        }
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(
          this.videoEl,
          lockedRoi.x,
          lockedRoi.y,
          lockedRoi.w,
          lockedRoi.h,
          0,
          0,
          outCanvas.width,
          outCanvas.height
        );

        // Score the inner card ring region for sharpness (Laplacian + Tenengrad) & glare
        this.sampleCtx.drawImage(
          this.videoEl,
          lockedInnerRoi.x,
          lockedInnerRoi.y,
          lockedInnerRoi.w,
          lockedInnerRoi.h,
          0,
          0,
          SAMPLE_W,
          SAMPLE_H
        );
        const img = this.sampleCtx.getImageData(0, 0, SAMPLE_W, SAMPLE_H);
        const metrics = analyzeCardRingFrame(img.data, SAMPLE_W, SAMPLE_H);
        const glarePenalty = Math.max(0.15, 1 - 2.0 * metrics.glareRatio);
        const score = (metrics.sharpness + 0.5 * metrics.tenengrad) * glarePenalty;

        totalCaptured += 1;
        const entry = { canvas: outCanvas, metrics, score };
        // Keep only the top N canvases alive to avoid mobile RAM spikes
        if (topEntries.length < topStackCap) {
          topEntries.push(entry);
          topEntries.sort((a, b) => b.score - a.score);
        } else if (score > topEntries[topEntries.length - 1].score) {
          const evicted = topEntries.pop();
          if (evicted?.canvas) {
            evicted.canvas.width = 0;
            evicted.canvas.height = 0;
          }
          topEntries.push(entry);
          topEntries.sort((a, b) => b.score - a.score);
        } else {
          outCanvas.width = 0;
          outCanvas.height = 0;
        }

        if (
          mobile &&
          this.ecoMode &&
          !opts.burstFrames &&
          i <= 1 &&
          (metrics.sharpness >= CRISP_BURST_SKIP_SHARPNESS ||
            (metrics.sharpness >= 145 && this._lastSteadyCapture)) &&
          metrics.glareRatio < 0.08 &&
          !metrics.isBlurry
        ) {
          break;
        }

        if (i < burstCount - 1 && stepMs > 0) {
          await new Promise((r) => window.setTimeout(r, stepMs));
        }
      }

      if (!topEntries.length || !this.active || sessionId !== this._sessionId) {
        return null;
      }

      const best = topEntries[0];
      let resultCanvas = best.canvas;
      let usedStack = false;
      let framesUsed = 1;
      let qualityMetrics = {
        ...best.metrics,
        burstFrames: totalCaptured,
        burstScore: Math.round(best.score),
        framesUsed: 1,
      };

      const skipStackForCrisp =
        mobile &&
        this.ecoMode &&
        (best.metrics.sharpness >= CRISP_BURST_SKIP_SHARPNESS ||
          (best.metrics.sharpness >= 145 && this._lastSteadyCapture)) &&
        best.metrics.glareRatio < 0.08;

      if (topEntries.length >= 2 && !skipStackForCrisp) {
        const fuseFn = await this._loadBurstFuser(opts);
        if (sessionId !== this._sessionId || !this.active) {
          return null;
        }
        if (typeof fuseFn === 'function') {
          this._setRingState('capturing', 'Stacking sharpest frames…');
          try {
            const topCanvases = topEntries.map((e) => e.canvas);
            const topMetrics = topEntries.map((e) => e.metrics);
            const stackOpts = { maxOutLong: 1200, maxShiftPx: 10 };
            const fused =
              typeof opts.fuseBurstFrames === 'function' && opts.fuseBurstFrames.length === 2
                ? await fuseFn(topCanvases, stackOpts)
                : await fuseFn(topCanvases, topMetrics, stackOpts);
            if (sessionId !== this._sessionId || !this.active) {
              if (fused?.canvas && fused.canvas !== best.canvas) {
                fused.canvas.width = 0;
                fused.canvas.height = 0;
              }
              return null;
            }
            const fusedCount = Number(fused?.framesUsed ?? 0);
            if (
              fused &&
              fused.canvas &&
              fused.canvas.width >= 32 &&
              fused.canvas.height >= 32 &&
              Number.isFinite(fusedCount) &&
              fusedCount >= 2
            ) {
              resultCanvas = fused.canvas;
              usedStack = true;
              framesUsed = fusedCount;
              const stackedQuality = analyzeCanvasQuality(resultCanvas);
              qualityMetrics = {
                ...(stackedQuality || best.metrics),
                burstFrames: totalCaptured,
                burstScore: Math.round(best.score),
                framesUsed,
                stacked: true,
              };
            } else if (fused?.canvas && fused.canvas !== best.canvas) {
              fused.canvas.width = 0;
              fused.canvas.height = 0;
            }
          } catch {
            // Fall back cleanly to single sharpest burst frame
          }
        }
      }

      // Release all non-winning canvases immediately
      for (const entry of topEntries) {
        if (entry.canvas !== resultCanvas) {
          entry.canvas.width = 0;
          entry.canvas.height = 0;
        }
      }
      topEntries.length = 0;

      if (!this.active || sessionId !== this._sessionId) {
        resultCanvas.width = 0;
        resultCanvas.height = 0;
        return null;
      }

      this.lastAutoCaptureTs = Date.now();
      this._enterCapturedState(sourceLabel, sessionId);
      capturedOk = true;

      if (typeof this.onCapture === 'function') {
        this.onCapture(resultCanvas, {
          source: sourceLabel,
          assumeSingleCard: true,
          ringAligned: true,
          qualityMetrics,
          captureMeta: {
            method: usedStack ? 'burst-stack' : 'burst-best',
            framesUsed,
            burstCaptured: totalCaptured,
            width: resultCanvas.width,
            height: resultCanvas.height,
          },
        });
      }
      return resultCanvas;
    } finally {
      for (const entry of topEntries) {
        if (entry?.canvas) {
          entry.canvas.width = 0;
          entry.canvas.height = 0;
        }
      }
      topEntries.length = 0;
      if (sessionId === this._sessionId) {
        this._capturingBurst = false;
        if (capturedOk) {
          if (this.shutterBtnEl && this.active) {
            if (this._shutterEnableTimer !== null) {
              const clearT =
                typeof window !== 'undefined' && typeof window.clearTimeout === 'function'
                  ? window.clearTimeout.bind(window)
                  : clearTimeout;
              clearT(this._shutterEnableTimer);
              this._shutterEnableTimer = null;
            }
            const setT =
              typeof window !== 'undefined' && typeof window.setTimeout === 'function'
                ? window.setTimeout.bind(window)
                : setTimeout;
            this._shutterEnableTimer = setT(() => {
              this._shutterEnableTimer = null;
              if (sessionId !== this._sessionId || !this.active) return;
              if (this.shutterBtnEl && !this._capturingBurst) {
                this.shutterBtnEl.disabled = false;
              }
            }, SHUTTER_REENABLE_MS);
          }
        } else {
          if (this.shutterBtnEl && this.active) {
            this.shutterBtnEl.disabled = false;
          }
          if (this.active && !this._reviewHold && !this._viewportPaused) {
            this._setRingState('searching', 'Center card in ring');
          }
        }
      }
    }
  }

  async _tryTakePhotoStill(sourceLabel, opts = {}, sessionId = this._sessionId) {
    const ImageCaptureCtor =
      (typeof window !== 'undefined' && window.ImageCapture) ||
      (typeof globalThis !== 'undefined' && globalThis.ImageCapture) ||
      null;
    if (
      sessionId !== this._sessionId ||
      opts.preferStill === false ||
      typeof ImageCaptureCtor !== 'function' ||
      !this.track ||
      this.track.readyState === 'ended'
    ) {
      return null;
    }

    this._setRingState('capturing', 'Snapping HD photo…');

    let decoded = null;
    let outCanvas = null;
    try {
      const ic = new ImageCaptureCtor(this.track);
      if (!ic || typeof ic.takePhoto !== 'function') return null;

      const timeoutMs = Math.max(500, Number(opts.stillTimeoutMs) || STILL_CAPTURE_TIMEOUT_MS);
      const blob = await withTimeout(
        Promise.resolve().then(() => ic.takePhoto()),
        timeoutMs,
        'ImageCapture.takePhoto'
      );
      if (!blob || !this.active || sessionId !== this._sessionId) return null;

      decoded = await this._decodeBlobSource(blob);
      if (!decoded || decoded.width < 32 || decoded.height < 32 || !this.active || sessionId !== this._sessionId) {
        return null;
      }

      const stillRoi = this._computeStillRingRect(decoded.width, decoded.height, 0.10);
      const scale = Math.min(1, MAX_UPLOAD_LONG_EDGE / Math.max(stillRoi.w, stillRoi.h));
      outCanvas = document.createElement('canvas');
      outCanvas.width = Math.max(120, Math.round(stillRoi.w * scale));
      outCanvas.height = Math.max(168, Math.round(stillRoi.h * scale));
      const ctx = outCanvas.getContext('2d');
      if (!ctx) {
        outCanvas.width = 0;
        outCanvas.height = 0;
        outCanvas = null;
        return null;
      }
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(
        decoded.source,
        stillRoi.x,
        stillRoi.y,
        stillRoi.w,
        stillRoi.h,
        0,
        0,
        outCanvas.width,
        outCanvas.height
      );

      const qualityMetrics = analyzeCanvasQuality(outCanvas);
      if (!this.active || sessionId !== this._sessionId) {
        outCanvas.width = 0;
        outCanvas.height = 0;
        outCanvas = null;
        return null;
      }

      this.lastAutoCaptureTs = Date.now();
      this._enterCapturedState(sourceLabel, sessionId);

      const result = outCanvas;
      outCanvas = null;
      return {
        canvas: result,
        options: {
          source: 'camera-still-hd',
          assumeSingleCard: true,
          ringAligned: true,
          qualityMetrics,
          captureMeta: {
            method: 'takePhoto',
            width: result.width,
            height: result.height,
            sensorWidth: decoded.width,
            sensorHeight: decoded.height,
            trigger: sourceLabel,
          },
        },
      };
    } catch {
      if (outCanvas) {
        outCanvas.width = 0;
        outCanvas.height = 0;
        outCanvas = null;
      }
      // Unsupported or failed on this device/browser — fall through silently to burst path
      return null;
    } finally {
      if (decoded && typeof decoded.cleanup === 'function') {
        try {
          decoded.cleanup();
        } catch {
          // ignore
        }
      }
    }
  }

  async _decodeBlobSource(blob) {
    if (typeof createImageBitmap === 'function') {
      try {
        const bitmap = await createImageBitmap(blob);
        if (bitmap && bitmap.width >= 32 && bitmap.height >= 32) {
          return {
            source: bitmap,
            width: bitmap.width,
            height: bitmap.height,
            cleanup: () => bitmap.close(),
          };
        }
        if (bitmap && typeof bitmap.close === 'function') bitmap.close();
      } catch {
        // Fall through to <img> decoding
      }
    }

    const url = URL.createObjectURL(blob);
    try {
      const img = await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = reject;
        el.src = url;
      });
      if (img.naturalWidth < 32 || img.naturalHeight < 32) {
        URL.revokeObjectURL(url);
        return null;
      }
      return {
        source: img,
        width: img.naturalWidth,
        height: img.naturalHeight,
        cleanup: () => URL.revokeObjectURL(url),
      };
    } catch {
      URL.revokeObjectURL(url);
      return null;
    }
  }

  async _loadBurstFuser(opts = {}) {
    if (typeof opts.fuseBurstFrames === 'function') {
      return opts.fuseBurstFrames;
    }
    try {
      const mod = await import('./image-enhance.js?v=13');
      if (typeof mod?.fuseBurstFrames === 'function') {
        return mod.fuseBurstFrames;
      }
    } catch {
      // Graceful fallback when fuseBurstFrames is unavailable
    }
    return null;
  }

  _vibrate(ms = 30) {
    if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
      try {
        navigator.vibrate(ms);
      } catch {
        // ignore
      }
    }
  }

  _extractGrayThumb(rgbaData = null) {
    let data = rgbaData;
    if (!data || data.length < SAMPLE_W * SAMPLE_H * 4) {
      if (!this.sampleCtx || typeof this.sampleCtx.getImageData !== 'function') {
        return null;
      }
      try {
        const img = this.sampleCtx.getImageData(0, 0, SAMPLE_W, SAMPLE_H);
        data = img?.data;
      } catch {
        return null;
      }
    }
    if (!data || data.length < SAMPLE_W * SAMPLE_H * 4) {
      return null;
    }
    try {
      const out = new Uint8Array(THUMB_W * THUMB_H);
      for (let ty = 0; ty < THUMB_H; ty++) {
        const y0 = Math.floor((ty * SAMPLE_H) / THUMB_H);
        const y1 = Math.min(SAMPLE_H, Math.max(y0 + 1, Math.floor(((ty + 1) * SAMPLE_H) / THUMB_H)));
        for (let tx = 0; tx < THUMB_W; tx++) {
          const x0 = Math.floor((tx * SAMPLE_W) / THUMB_W);
          const x1 = Math.min(SAMPLE_W, Math.max(x0 + 1, Math.floor(((tx + 1) * SAMPLE_W) / THUMB_W)));
          let sum = 0;
          let count = 0;
          for (let y = y0; y < y1; y++) {
            let p = (y * SAMPLE_W + x0) * 4;
            for (let x = x0; x < x1; x++, p += 4) {
              sum += 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
              count += 1;
            }
          }
          out[ty * THUMB_W + tx] = count > 0 ? Math.round(sum / count) : 0;
        }
      }
      return out;
    } catch {
      return null;
    }
  }

  _playCaptureChime() {
    if (!this.soundEnabled) return;
    try {
      const AudioCtx =
        (typeof window !== 'undefined' && (window.AudioContext || window.webkitAudioContext)) ||
        (typeof globalThis !== 'undefined' && (globalThis.AudioContext || globalThis.webkitAudioContext)) ||
        null;
      if (!AudioCtx) return;

      if (!this._audioCtx) {
        if (
          typeof navigator !== 'undefined' &&
          navigator.userActivation &&
          navigator.userActivation.hasBeenActive === false
        ) {
          return;
        }
        this._audioCtx = new AudioCtx();
      }
      const ctx = this._audioCtx;
      if (!ctx) return;
      if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
        try {
          Promise.resolve(ctx.resume()).catch(() => {});
        } catch {
          // ignore
        }
      }
      if (ctx.state && ctx.state !== 'running') return;

      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(880, now);
      osc.frequency.exponentialRampToValueAtTime(1320, now + 0.06);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.045, now + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.06);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.onended = () => {
        try {
          osc.disconnect();
          gain.disconnect();
        } catch {
          // ignore
        }
      };
      osc.start(now);
      osc.stop(now + 0.065);
    } catch {
      // Safe no-op if AudioContext is missing, suspended, or blocked
    }
  }

  _clearCaptureConfirmTimer() {
    if (this._captureConfirmTimer !== null) {
      const clearT =
        typeof window !== 'undefined' && typeof window.clearTimeout === 'function'
          ? window.clearTimeout.bind(window)
          : clearTimeout;
      clearT(this._captureConfirmTimer);
      this._captureConfirmTimer = null;
    }
  }

  _clearCaptureTimers() {
    const clearT =
      typeof window !== 'undefined' && typeof window.clearTimeout === 'function'
        ? window.clearTimeout.bind(window)
        : clearTimeout;
    this._clearCaptureConfirmTimer();
    if (this._shutterEnableTimer !== null) {
      clearT(this._shutterEnableTimer);
      this._shutterEnableTimer = null;
    }
  }

  _enterCapturedState(sourceLabel, sessionId = this._sessionId) {
    this._clearCaptureConfirmTimer();

    const holdMs = isMobilePhone() && this.ecoMode ? MOBILE_CAPTURE_HOLD_MS : CAPTURE_HOLD_MS;
    this._lastCaptureThumb = this._extractGrayThumb();
    this._captureConfirmUntil = Date.now() + holdMs;
    this._awaitingCardRemoval = Boolean(this.autoCapture || sourceLabel === 'camera-auto');
    this._removalStreak = 0;

    this._triggerShutterFlash();
    this._vibrate([35, 30, 20]);
    this._playCaptureChime();
    this._setRingState('captured', '✓ Scan Captured — Move card away');

    const setT =
      typeof window !== 'undefined' && typeof window.setTimeout === 'function'
        ? window.setTimeout.bind(window)
        : setTimeout;
    this._captureConfirmTimer = setT(() => {
      this._captureConfirmTimer = null;
      if (
        sessionId !== this._sessionId ||
        !this.active ||
        this._capturingBurst ||
        this._reviewHold ||
        this._viewportPaused
      ) {
        return;
      }
      this._captureConfirmUntil = 0;
      if (this._awaitingCardRemoval) {
        this._setRingState('swap', 'Captured — Swap to next card');
      } else {
        this._setRingState('searching', 'Center card in ring');
      }
    }, holdMs);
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
    this.zoomCaps = defaultZoomCapabilities();
    if (this.fallbackEl) {
      this.fallbackEl.hidden = false;
      const msgEl = this.fallbackEl.querySelector('[data-camera-fallback-msg]');
      if (msgEl) msgEl.textContent = message;
      const uploadBtn = this.fallbackEl.querySelector('#heroUploadBtn');
      if (uploadBtn) uploadBtn.hidden = false;
    }
    if (this.shutterBtnEl) this.shutterBtnEl.disabled = true;
    this._setRingState('idle', 'Camera unavailable');
  }

  _hideFallback() {
    if (this.fallbackEl) {
      this.fallbackEl.hidden = true;
      const uploadBtn = this.fallbackEl.querySelector('#heroUploadBtn');
      if (uploadBtn) uploadBtn.hidden = true;
    }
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
    const now = Date.now();
    if (!this._cachedVideoRect || now - this._cachedVideoRectTs > 1500) {
      this._cachedVideoRect = this.videoEl.getBoundingClientRect();
      this._cachedVideoRectTs = now;
    }
    const rect = this._cachedVideoRect;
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

  /**
   * Maps the rendered 2.5:3.5 alignment ring from live <video> coordinates into
   * full-sensor still dimensions (accounting for preview-vs-sensor aspect ratio differences
   * as well as CSS object-fit: cover cropping).
   */
  _computeStillRingRect(stillW, stillH, padFraction = 0.10) {
    const vw = this.videoEl.videoWidth || stillW;
    const vh = this.videoEl.videoHeight || stillH;
    const videoRoi = this._computeVideoRingRect(padFraction);
    const nx = videoRoi.x / vw;
    const ny = videoRoi.y / vh;
    const nw = videoRoi.w / vw;
    const nh = videoRoi.h / vh;

    const videoAspect = vw / vh;
    const stillAspect = stillW / stillH;
    let frameW = stillW;
    let frameH = stillH;
    let frameX = 0;
    let frameY = 0;

    if (videoAspect > stillAspect) {
      // Video preview is wider than full sensor (e.g. 16:9 preview from 4:3 sensor)
      frameH = stillW / videoAspect;
      frameY = (stillH - frameH) / 2;
    } else if (videoAspect < stillAspect) {
      // Video preview is taller than full sensor
      frameW = stillH * videoAspect;
      frameX = (stillW - frameW) / 2;
    }

    const x = Math.max(0, Math.min(stillW - 1, frameX + nx * frameW));
    const y = Math.max(0, Math.min(stillH - 1, frameY + ny * frameH));
    const w = Math.max(1, Math.min(stillW - x, nw * frameW));
    const h = Math.max(1, Math.min(stillH - y, nh * frameH));
    return { x, y, w, h };
  }

  _sampleFrame() {
    if (this._reviewHold || this._viewportPaused) {
      return;
    }
    if (
      this._samplingFrame ||
      this._capturingBurst ||
      !this.active ||
      !this.sampleCtx ||
      !this.videoEl ||
      this.videoEl.readyState < 2 ||
      this.videoEl.videoWidth < 32
    ) {
      return;
    }

    // Guard 1: Keep post-capture confirmation rock-solid for CAPTURE_HOLD_MS
    if (Date.now() < this._captureConfirmUntil) {
      return;
    }

    this._samplingFrame = true;
    try {
      const mobileEco = isMobilePhone() && this.ecoMode;
      const removalReq = mobileEco ? MOBILE_CARD_REMOVAL_STREAK : CARD_REMOVAL_STREAK;
      const lockReadyReq = mobileEco ? MOBILE_LOCK_READY_STREAK : LOCK_READY_STREAK;
      const autoStreakReq = mobileEco ? MOBILE_AUTO_CAPTURE_STREAK : AUTO_CAPTURE_STREAK;
      const cooldownReq = mobileEco ? MOBILE_AUTO_CAPTURE_COOLDOWN_MS : AUTO_CAPTURE_COOLDOWN_MS;
      const roi = this._computeVideoRingRect(0.07);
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
      const curThumb = this._extractGrayThumb(img.data);
      const motionDiff =
        this._prevSampleThumb && curThumb
          ? computeThumbL1Diff(this._prevSampleThumb, curThumb)
          : 0;
      this._prevSampleThumb = curThumb;
      metrics.motionDiff = Math.round(motionDiff * 10) / 10;
      metrics.isSteady = motionDiff <= FRAME_STABLE_L1_MAX;
      this._lastSteadyCapture = Boolean(metrics.isSteady);

      // Guard 2: Anti-duplicate card-removal / card-swap gate after auto-capture
      if (this._awaitingCardRemoval) {
        const cardAbsent = metrics.edgeContrast < 11 || metrics.interiorStd < 16;
        const swapped =
          this._lastCaptureThumb && curThumb
            ? computeThumbL1Diff(this._lastCaptureThumb, curThumb) >= CARD_SWAP_L1_DIFF
            : false;
        if (cardAbsent || swapped) {
          this._removalStreak += 1;
        } else {
          this._removalStreak = 0;
        }
        if (this._removalStreak >= removalReq) {
          this._awaitingCardRemoval = false;
          this._lastCaptureThumb = null;
          this._removalStreak = 0;
          this._idleSearchStreak = 0;
          this.markActivity();
        } else {
          this.lockStreak = 0;
          this._setRingState('swap', 'Captured — Swap to next card', metrics);
          return;
        }
      }

      // Evaluate ring quality state + Focus / Blur Coach
      const edgesWellFramed =
        (metrics.sidesAligned ?? 4) >= 3 ||
        (metrics.edgeContrast >= 20 && (metrics.sidesAligned ?? 4) >= 2);
      let nextState = 'searching';
      let message = 'Center card in ring';

      if (metrics.glareRatio > 0.30) {
        nextState = 'glare';
        message = 'Tilt slightly to cut glare';
        this.lockStreak = 0;
        this.blurStreak = 0;
      } else if (metrics.isBlurry && metrics.interiorStd >= 14) {
        this.blurStreak += 1;
        this.lockStreak = 0;
        if (this.blurStreak >= BLUR_WARN_STREAK || metrics.sharpness < 35) {
          nextState = 'blurry';
          message = 'Too blurry / too close — pull card back 2–4 in & hold steady';
        } else {
          nextState = 'aligning';
          message = 'Focus sharpening — hold steady';
        }
      } else if (
        metrics.edgeContrast >= 14 &&
        edgesWellFramed &&
        metrics.sharpness >= 58 &&
        !metrics.isBlurry &&
        metrics.interiorStd >= 20
      ) {
        this.blurStreak = 0;
        if (!metrics.isSteady) {
          nextState = 'aligning';
          message = 'Hold still…';
          this.lockStreak = Math.max(0, this.lockStreak - 1);
        } else {
          this.lockStreak += 1;
          if (this.lockStreak >= lockReadyReq) {
            nextState = 'locked';
            message = this.autoCapture ? 'Locked — Auto-capturing…' : 'Locked — Ready!';
          } else {
            nextState = 'aligning';
            message = 'Hold steady…';
          }
        }
      } else if (metrics.edgeContrast >= 10 && metrics.interiorStd >= 18) {
        this.blurStreak = 0;
        nextState = 'aligning';
        if (!edgesWellFramed) {
          message = 'Align all 4 card edges';
        } else {
          message = metrics.sharpness < 58 ? 'Focus sharpening — hold steady' : 'Align card edges inside ring';
        }
        this.lockStreak = 0;
      } else {
        this.blurStreak = 0;
        nextState = 'searching';
        message =
          metrics.lumaMean < LOW_LIGHT_LUMA_THRESHOLD && metrics.interiorStd >= 10 && !this.torchOn
            ? (this.torchSupported ? 'Low light — tap Flash' : 'Low light — move to brighter area')
            : 'Center card in ring';
        this.lockStreak = 0;
      }

      if (nextState === 'searching') {
        this._idleSearchStreak += 1;
      } else {
        this._idleSearchStreak = 0;
        this.markActivity();
      }

      this._setRingState(nextState, message, metrics);

      if (
        this.autoCapture &&
        nextState === 'locked' &&
        this.lockStreak >= autoStreakReq &&
        Date.now() - this.lastAutoCaptureTs >= cooldownReq
      ) {
        this.lastAutoCaptureTs = Date.now();
        this.lockStreak = 0;
        this.captureFrame('camera-auto').catch(() => {});
      }
    } finally {
      this._samplingFrame = false;
    }
  }

  _setRingState(state, message, metrics = null) {
    this.qualityState = state;
    // Preserve 'captured', 'swap', and 'paused' as first-class visual states; map 'blurry' -> 'glare' and 'capturing' -> 'locked'
    const visualState = state === 'blurry' ? 'glare' : state === 'capturing' ? 'locked' : state;
    if (this.overlayEl && visualState !== this._lastVisualState) {
      this.overlayEl.dataset.ringState = visualState;
    }
    if (this.statusPillEl) {
      if (message !== this._lastStatusMessage) {
        this.statusPillEl.textContent = message;
      }
      if (visualState !== this._lastVisualState) {
        this.statusPillEl.dataset.ringState = visualState;
      }
    }
    this._lastVisualState = visualState;
    this._lastStatusMessage = message;
    if (typeof this.onStateChange === 'function') {
      const lowLight =
        this.active &&
        Boolean(metrics && Number.isFinite(metrics.lumaMean) && metrics.lumaMean < LOW_LIGHT_LUMA_THRESHOLD && !this.torchOn);
      this.onStateChange({
        active: this.active,
        quality: state,
        message,
        metrics,
        lowLight,
        zoom: this.getZoomCapabilities(),
      });
    }
  }
}

/**
 * Computes mean absolute pixel difference (0..255) between two equal-length
 * non-empty grayscale thumbnail buffers. Fails open with 255 on invalid input
 * so the scanner never locks up.
 */
export function computeThumbL1Diff(a, b) {
  if (
    !a ||
    !b ||
    typeof a !== 'object' ||
    typeof b !== 'object' ||
    typeof a.length !== 'number' ||
    typeof b.length !== 'number' ||
    a.length <= 0 ||
    a.length !== b.length
  ) {
    return 255;
  }
  const len = a.length;
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) {
      return 255;
    }
    sum += Math.abs(va - vb);
  }
  return sum / len;
}

/**
 * Computes fast CV quality metrics on a ring ROI (typically 160×224):
 * - sharpness: variance of 4-neighbor Laplacian in card interior
 * - tenengrad: mean squared normalized Sobel gradient energy in card interior
 * - edgeContrast: mean of the 4 sides' per-scanline peak 1D step-edge values
 * - glareRatio: fraction of near-white specular clipped pixels
 * - interiorStd: luma standard deviation (rejects flat walls/desks)
 * - isBlurry: calibrated blur flag (catches out-of-focus / close-up shots)
 */
export function analyzeCardRingFrame(rgba, w, h) {
  const n = w * h;
  const gray = getRingGrayBuf(n);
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

  // Edge contrast along the 4 ring borders (per-scanline peak 1D step-edge across outer 18% band)
  const bx = Math.max(8, Math.floor(w * 0.18));
  const by = Math.max(10, Math.floor(h * 0.18));
  let leftSum = 0;
  let leftCnt = 0;
  let rightSum = 0;
  let rightCnt = 0;
  let topSum = 0;
  let topCnt = 0;
  let botSum = 0;
  let botCnt = 0;

  const leftMaxX = Math.min(bx, w - 2);
  const rightMinX = Math.max(2, w - bx);
  const topMaxY = Math.min(by, h - 2);
  const botMinY = Math.max(2, h - by);

  // Left & right border vertical edges (per-scanline peak |gray[x+2] - gray[x-2]|)
  for (let y = by; y < h - by; y += 2) {
    const row = y * w;
    if (leftMaxX > 2) {
      let maxG = 0;
      for (let x = 2; x < leftMaxX; x += 1) {
        const g = Math.abs(gray[row + x + 2] - gray[row + x - 2]);
        if (g > maxG) maxG = g;
      }
      leftSum += maxG;
      leftCnt += 1;
    }
    if (rightMinX < w - 2) {
      let maxG = 0;
      for (let x = rightMinX; x < w - 2; x += 1) {
        const g = Math.abs(gray[row + x + 2] - gray[row + x - 2]);
        if (g > maxG) maxG = g;
      }
      rightSum += maxG;
      rightCnt += 1;
    }
  }
  // Top & bottom border horizontal edges (per-scanline peak |gray[y+2] - gray[y-2]|)
  for (let x = bx; x < w - bx; x += 2) {
    if (topMaxY > 2) {
      let maxG = 0;
      for (let y = 2; y < topMaxY; y += 1) {
        const g = Math.abs(gray[(y + 2) * w + x] - gray[(y - 2) * w + x]);
        if (g > maxG) maxG = g;
      }
      topSum += maxG;
      topCnt += 1;
    }
    if (botMinY < h - 2) {
      let maxG = 0;
      for (let y = botMinY; y < h - 2; y += 1) {
        const g = Math.abs(gray[(y + 2) * w + x] - gray[(y - 2) * w + x]);
        if (g > maxG) maxG = g;
      }
      botSum += maxG;
      botCnt += 1;
    }
  }

  const leftEdge = leftCnt > 0 ? Math.round((leftSum / leftCnt) * 10) / 10 : 0;
  const rightEdge = rightCnt > 0 ? Math.round((rightSum / rightCnt) * 10) / 10 : 0;
  const topEdge = topCnt > 0 ? Math.round((topSum / topCnt) * 10) / 10 : 0;
  const botEdge = botCnt > 0 ? Math.round((botSum / botCnt) * 10) / 10 : 0;
  const sideContrasts = [leftEdge, rightEdge, topEdge, botEdge];
  let sidesAligned = 0;
  for (let i = 0; i < 4; i++) {
    if (sideContrasts[i] >= 12.0) sidesAligned += 1;
  }
  const edgeContrast = Math.round(((leftEdge + rightEdge + topEdge + botEdge) / 4) * 10) / 10;
  const glareRatio = glareCount / Math.max(1, n);
  const sharpnessRounded = Math.round(sharpness);
  const tenengradRounded = Math.round(tenengrad);
  const isBlurry =
    sharpnessRounded < BLUR_SHARPNESS_HARD_MIN ||
    (sharpnessRounded < BLUR_SHARPNESS_SOFT_MIN && tenengradRounded < BLUR_TENENGRAD_SOFT_MIN);

  return {
    sharpness: sharpnessRounded,
    tenengrad: tenengradRounded,
    edgeContrast,
    sidesAligned,
    sideContrasts,
    interiorStd: Math.round(interiorStd * 10) / 10,
    lumaMean: Math.round(lumaMean),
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
  const ctx = getQualityCanvas();
  ctx.clearRect(0, 0, SAMPLE_W, SAMPLE_H);
  ctx.drawImage(canvas, 0, 0, SAMPLE_W, SAMPLE_H);
  const img = ctx.getImageData(0, 0, SAMPLE_W, SAMPLE_H);
  return analyzeCardRingFrame(img.data, SAMPLE_W, SAMPLE_H);
}

// ── File Upload / Drag & Drop / Clipboard Paste Helpers ─────────────────────

/**
 * Loads an image File/Blob into a memory-safe HTMLCanvasElement.
 */
export async function imageBlobToCanvas(blob) {
  if (!blob) {
    throw new Error('No image blob provided');
  }
  if (typeof blob.size === 'number' && blob.size > MAX_UPLOAD_BYTES) {
    throw new Error(`Image file too large (${(blob.size / (1024 * 1024)).toFixed(1)} MB; max 25 MB)`);
  }

  let bitmap = null;
  if (typeof createImageBitmap === 'function') {
    try {
      bitmap = await createImageBitmap(blob);
    } catch {
      bitmap = null;
    }
  }

  if (bitmap) {
    try {
      const w = bitmap.width;
      const h = bitmap.height;
      if (!(w > 0 && h > 0)) {
        throw new Error(`Invalid image dimensions (${w}x${h})`);
      }
      if (w * h > MAX_UPLOAD_PIXELS) {
        throw new Error(`Image resolution too large (${w}x${h}; max 64MP)`);
      }
      const scale = Math.min(1, MAX_UPLOAD_LONG_EDGE / Math.max(w, h));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(w * scale));
      canvas.height = Math.max(1, Math.round(h * scale));
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        canvas.width = 0;
        canvas.height = 0;
        throw new Error('Could not acquire 2D canvas context');
      }
      ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      return canvas;
    } finally {
      if (typeof bitmap.close === 'function') {
        bitmap.close();
      }
    }
  }

  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = reject;
      el.src = url;
    });
    const w = img.naturalWidth;
    const h = img.naturalHeight;
    if (!(w > 0 && h > 0)) {
      throw new Error(`Invalid image dimensions (${w}x${h})`);
    }
    if (w * h > MAX_UPLOAD_PIXELS) {
      throw new Error(`Image resolution too large (${w}x${h}; max 64MP)`);
    }
    const scale = Math.min(1, MAX_UPLOAD_LONG_EDGE / Math.max(w, h));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(w * scale));
    canvas.height = Math.max(1, Math.round(h * scale));
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      canvas.width = 0;
      canvas.height = 0;
      throw new Error('Could not acquire 2D canvas context');
    }
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function isAcceptedImageFile(file) {
  if (!file) return false;
  if (file.type && file.type.startsWith('image/')) return true;
  if (!file.type && typeof file.name === 'string' && IMAGE_FILE_EXT_RE.test(file.name)) return true;
  return false;
}

/**
 * Wires multi-file input, drag-and-drop zone, and Ctrl+V paste handler.
 * @param {{
 *   fileInputEl: HTMLInputElement,
 *   dropZoneEl: HTMLElement,
 *   isPasteEnabled: () => boolean,
 *   onImages: (items: Array<{ canvas: HTMLCanvasElement, filename: string, source: string }>) => void,
 *   onError?: (err: Error, file: File, source: string) => void
 * }} opts
 */
export function wireBatchImageInputs({ fileInputEl, dropZoneEl, isPasteEnabled, onImages, onError }) {
  async function handleFiles(fileList, source) {
    const files = Array.from(fileList || []).filter(isAcceptedImageFile);
    if (!files.length) return;
    const loaded = [];
    for (const file of files) {
      try {
        const canvas = await imageBlobToCanvas(file);
        loaded.push({ canvas, filename: file.name || `${source}.jpg`, source });
      } catch (err) {
        console.warn('[camera] Could not decode image file:', file.name, err);
        if (typeof onError === 'function') {
          try {
            onError(err, file, source);
          } catch {
            // ignore user onError callback errors
          }
        }
      }
    }
    if (loaded.length) {
      onImages(loaded);
    }
  }

  if (fileInputEl) {
    fileInputEl.addEventListener('change', async (ev) => {
      const files = Array.from(ev.target.files || []);
      fileInputEl.value = '';
      await handleFiles(files, 'upload');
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
    dropZoneEl.addEventListener('dragleave', (e) => {
      prevent(e);
      if (e.relatedTarget && dropZoneEl.contains(e.relatedTarget)) {
        return;
      }
      dropZoneEl.classList.remove('is-dragover');
    });
    dropZoneEl.addEventListener('drop', (e) => {
      prevent(e);
      dropZoneEl.classList.remove('is-dragover');
      if (e.dataTransfer?.files?.length) {
        handleFiles(Array.from(e.dataTransfer.files), 'drop');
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
      } else if (item.kind === 'file' && !item.type) {
        const blob = item.getAsFile();
        if (isAcceptedImageFile(blob)) imageFiles.push(blob);
      }
    }
    if (imageFiles.length) {
      e.preventDefault();
      await handleFiles(imageFiles, 'paste');
    }
  });
}
