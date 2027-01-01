/**
 * PokéVault V12 Interactive 3D Card & Scanned Photo Viewer (lazy-loaded).
 *
 * Zero dependencies, zero startup cost, GPU-composited transform3d tilt + foil sheen,
 * 2-finger pinch / wheel / double-tap / preset zoom, 180° flip to obsidian card back,
 * optional iOS DeviceOrientation tilt, and high-contrast user photo lightbox.
 */

const MODAL_ID = 'card3dModal';
const MAX_ROT_X = 24;
const MAX_ROT_Y = 28;
const MIN_ZOOM = 1;
const MAX_ZOOM = 3.5;

let _modalEl = null;
let _state = null;
let _rafId = 0;
let _activePointers = new Map();
let _dragStart = null;
let _pinchStart = null;
let _lastTapTs = 0;
let _boundKeydown = null;
let _boundOrient = null;
let _gyroOn = false;
let _prevBodyOverflow = '';

function resolveFoilKind(finish = '') {
  const s = String(finish || '').toLowerCase();
  if (!s || s === 'normal' || s === 'unlimited' || s === '1st-edition') return 'normal';
  if (s.includes('reverse')) return 'reverse';
  return 'holo';
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function ensureModalDom() {
  if (_modalEl && document.body.contains(_modalEl)) return _modalEl;
  const el = document.createElement('div');
  el.id = MODAL_ID;
  el.className = 'c3d-backdrop';
  el.setAttribute('role', 'dialog');
  el.setAttribute('aria-modal', 'true');
  el.setAttribute('aria-label', '3D Card Viewer');
  el.hidden = true;
  el.innerHTML = `
    <div class="c3d-shell">
      <div class="c3d-topbar">
        <div class="c3d-title-wrap">
          <h3 class="c3d-title" data-3d="title">Card</h3>
          <p class="c3d-sub" data-3d="sub"></p>
        </div>
        <div class="c3d-mode-toggle" data-3d="mode-toggle" role="group" aria-label="Viewer mode">
          <button type="button" class="c3d-seg-btn is-active" data-3d-mode="3d" aria-pressed="true">3D Card</button>
          <button type="button" class="c3d-seg-btn" data-3d-mode="photo" aria-pressed="false">Your Photo</button>
        </div>
        <button type="button" class="c3d-close-btn" data-3d-action="close" aria-label="Close 3D viewer">✕</button>
      </div>

      <div class="c3d-stage" data-3d="stage">
        <div class="c3d-scene" data-3d="scene">
          <div class="c3d-card" data-3d="card" data-foil-kind="holo">
            <div class="c3d-face c3d-front">
              <img class="c3d-art" data-3d="art-img" alt="" draggable="false" />
              <div class="c3d-foil" aria-hidden="true"></div>
              <div class="c3d-glare" aria-hidden="true"></div>
            </div>
            <div class="c3d-face c3d-back" aria-hidden="true">
              <div class="c3d-back-frame">
                <div class="c3d-back-emblem">
                  <span class="c3d-back-ring"></span>
                  <span class="c3d-back-line"></span>
                  <span class="c3d-back-core"></span>
                </div>
                <span class="c3d-back-wordmark">POKÉVAULT</span>
                <span class="c3d-back-sub">COLLECTOR ARCHIVE</span>
              </div>
            </div>
          </div>
          <span class="c3d-hint" data-3d="hint">Drag to tilt · Pinch or double-tap to zoom</span>
        </div>

        <div class="c3d-photo-pane" data-3d="photo-pane" hidden>
          <img class="c3d-photo-img" data-3d="photo-img" alt="Your scanned card photo" draggable="false" />
          <span class="c3d-hint">Drag to pan · Pinch or double-tap to zoom</span>
        </div>
      </div>

      <div class="c3d-controls">
        <div class="c3d-meta-pill">
          <span class="c3d-meta-finish" data-3d="finish-label">Holofoil</span>
          <strong class="c3d-meta-price" data-3d="price-label">—</strong>
        </div>

        <div class="c3d-btn-row">
          <div class="c3d-zoom-group" role="group" aria-label="Zoom level">
            <button type="button" class="c3d-ctrl-btn is-active" data-3d-zoom="1" aria-pressed="true">1×</button>
            <button type="button" class="c3d-ctrl-btn" data-3d-zoom="2" aria-pressed="false">2×</button>
            <button type="button" class="c3d-ctrl-btn" data-3d-zoom="3" aria-pressed="false">3×</button>
          </div>
          <div class="c3d-action-group" data-3d="card-actions">
            <button type="button" class="c3d-ctrl-btn" data-3d-action="flip">Flip</button>
            <button type="button" class="c3d-ctrl-btn" data-3d-action="gyro" hidden>Tilt</button>
            <button type="button" class="c3d-ctrl-btn" data-3d-action="reset">Reset</button>
          </div>
        </div>
      </div>
    </div>
  `;

  document.body.appendChild(el);
  _modalEl = el;
  wireModalEvents(el);
  return el;
}

function getEls() {
  if (!_modalEl) return null;
  const q = (s) => _modalEl.querySelector(s);
  return {
    title: q('[data-3d="title"]'),
    sub: q('[data-3d="sub"]'),
    modeToggle: q('[data-3d="mode-toggle"]'),
    stage: q('[data-3d="stage"]'),
    scene: q('[data-3d="scene"]'),
    card: q('[data-3d="card"]'),
    artImg: q('[data-3d="art-img"]'),
    photoPane: q('[data-3d="photo-pane"]'),
    photoImg: q('[data-3d="photo-img"]'),
    finishLabel: q('[data-3d="finish-label"]'),
    priceLabel: q('[data-3d="price-label"]'),
    cardActions: q('[data-3d="card-actions"]'),
    gyroBtn: q('[data-3d-action="gyro"]'),
    hint: q('[data-3d="hint"]'),
  };
}

function applyTransforms() {
  if (!_modalEl || !_state) return;
  const els = getEls();
  if (!els) return;

  const { mode, rx, ry, zoom, panX, panY, flipped } = _state;
  const rotYTotal = ry + (flipped ? 180 : 0);

  if (mode === '3d' && els.card) {
    els.card.style.transform =
      `translate3d(${panX.toFixed(1)}px, ${panY.toFixed(1)}px, 0) scale(${zoom.toFixed(3)}) rotateX(${rx.toFixed(2)}deg) rotateY(${rotYTotal.toFixed(2)}deg)`;
    const gx = clamp(50 + (ry / MAX_ROT_Y) * 42, 6, 94);
    const gy = clamp(50 - (rx / MAX_ROT_X) * 42, 6, 94);
    const foilAngle = 125 + ry * 1.9 - rx * 1.1;
    const tiltMag = clamp(Math.hypot(rx / MAX_ROT_X, ry / MAX_ROT_Y), 0, 1);
    const glareOp = 0.16 + 0.58 * tiltMag;
    els.card.style.setProperty('--gx', `${gx.toFixed(1)}%`);
    els.card.style.setProperty('--gy', `${gy.toFixed(1)}%`);
    els.card.style.setProperty('--foil-angle', `${foilAngle.toFixed(1)}deg`);
    els.card.style.setProperty('--glare-op', glareOp.toFixed(3));
    els.card.classList.toggle('is-flipped', flipped);
  }

  if (els.photoImg) {
    els.photoImg.style.transform =
      `translate3d(${panX.toFixed(1)}px, ${panY.toFixed(1)}px, 0) scale(${zoom.toFixed(3)})`;
  }

  for (const btn of _modalEl.querySelectorAll('[data-3d-zoom]')) {
    const z = Number(btn.getAttribute('data-3d-zoom')) || 1;
    const active = Math.abs(zoom - z) < 0.25;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-pressed', String(active));
  }
}

function clampPan() {
  if (!_state || !_modalEl) return;
  const maxX = Math.max(0, (_state.zoom - 1) * 165);
  const maxY = Math.max(0, (_state.zoom - 1) * 230);
  _state.panX = clamp(_state.panX, -maxX, maxX);
  _state.panY = clamp(_state.panY, -maxY, maxY);
}

function setInteracting(on) {
  if (!_modalEl) return;
  const active = Boolean(on);
  _modalEl.querySelector('[data-3d="card"]')?.classList.toggle('is-interacting', active);
  _modalEl.querySelector('[data-3d="photo-img"]')?.classList.toggle('is-interacting', active);
}

function stopSpring() {
  if (_rafId) {
    cancelAnimationFrame(_rafId);
    _rafId = 0;
  }
  if (_activePointers.size === 0 && !_gyroOn) {
    setInteracting(false);
  }
}

function springTo(targetRx, targetRy) {
  stopSpring();
  if (!_state) return;
  setInteracting(true);
  _state.targetRx = targetRx;
  _state.targetRy = targetRy;
  const step = () => {
    _rafId = 0;
    if (!_state || _modalEl?.hidden) {
      setInteracting(false);
      return;
    }
    const dx = _state.targetRx - _state.rx;
    const dy = _state.targetRy - _state.ry;
    _state.rx += dx * 0.2;
    _state.ry += dy * 0.2;
    applyTransforms();
    if (Math.abs(dx) > 0.08 || Math.abs(dy) > 0.08) {
      _rafId = requestAnimationFrame(step);
    } else {
      _state.rx = _state.targetRx;
      _state.ry = _state.targetRy;
      applyTransforms();
      if (_activePointers.size === 0 && !_gyroOn) setInteracting(false);
    }
  };
  _rafId = requestAnimationFrame(step);
}

function setMode(nextMode) {
  if (!_state || !_modalEl) return;
  const mode = nextMode === 'photo' && _state.hasPhoto ? 'photo' : '3d';
  _state.mode = mode;
  _state.panX = 0;
  _state.panY = 0;
  _state.zoom = 1;
  _state.rx = 0;
  _state.ry = 0;
  _state.flipped = false;
  stopSpring();

  const els = getEls();
  if (els?.scene) els.scene.hidden = mode !== '3d';
  if (els?.photoPane) els.photoPane.hidden = mode !== 'photo';
  if (els?.cardActions) els.cardActions.hidden = mode !== '3d';
  for (const btn of _modalEl.querySelectorAll('[data-3d-mode]')) {
    const on = btn.getAttribute('data-3d-mode') === mode;
    btn.classList.toggle('is-active', on);
    btn.setAttribute('aria-pressed', String(on));
  }
  applyTransforms();
}

function resetPose() {
  if (!_state) return;
  _state.zoom = 1;
  _state.panX = 0;
  _state.panY = 0;
  _state.flipped = false;
  springTo(0, 0);
  applyTransforms();
}

function toggleGyro() {
  const els = getEls();
  if (_gyroOn) {
    _gyroOn = false;
    if (_boundOrient) window.removeEventListener('deviceorientation', _boundOrient);
    els?.gyroBtn?.classList.remove('is-active');
    springTo(0, 0);
    return;
  }

  const startListening = () => {
    _gyroOn = true;
    setInteracting(true);
    els?.gyroBtn?.classList.add('is-active');
    if (!_boundOrient) {
      _boundOrient = (ev) => {
        if (!_state || !_gyroOn || _modalEl?.hidden || _state.mode !== '3d') return;
        if (_activePointers.size > 0) return;
        const beta = Number(ev.beta ?? 45);
        const gamma = Number(ev.gamma ?? 0);
        _state.rx = clamp((45 - beta) * 0.45, -MAX_ROT_X, MAX_ROT_X);
        _state.ry = clamp(gamma * 0.55, -MAX_ROT_Y, MAX_ROT_Y);
        applyTransforms();
      };
    }
    window.addEventListener('deviceorientation', _boundOrient, { passive: true });
  };

  if (typeof DeviceOrientationEvent !== 'undefined' && typeof DeviceOrientationEvent.requestPermission === 'function') {
    DeviceOrientationEvent.requestPermission()
      .then((res) => {
        if (res === 'granted') startListening();
      })
      .catch(() => {});
  } else {
    startListening();
  }
}

function pointerDistance(pts) {
  const arr = [...pts.values()];
  if (arr.length < 2) return 0;
  return Math.hypot(arr[1].x - arr[0].x, arr[1].y - arr[0].y);
}

function wireModalEvents(el) {
  el.addEventListener('click', (e) => {
    if (e.target === el) {
      closeCard3DViewer();
      return;
    }
    const modeBtn = e.target.closest('[data-3d-mode]');
    if (modeBtn) {
      setMode(modeBtn.getAttribute('data-3d-mode'));
      return;
    }
    const zoomBtn = e.target.closest('[data-3d-zoom]');
    if (zoomBtn && _state) {
      _state.zoom = clamp(Number(zoomBtn.getAttribute('data-3d-zoom')) || 1, MIN_ZOOM, MAX_ZOOM);
      clampPan();
      applyTransforms();
      return;
    }
    const actBtn = e.target.closest('[data-3d-action]');
    if (!actBtn || !_state) return;
    const action = actBtn.getAttribute('data-3d-action');
    if (action === 'close') closeCard3DViewer();
    else if (action === 'flip') {
      _state.flipped = !_state.flipped;
      applyTransforms();
    } else if (action === 'reset') {
      resetPose();
    } else if (action === 'gyro') {
      toggleGyro();
    }
  });

  const stage = el.querySelector('[data-3d="stage"]');
  if (!stage) return;

  stage.addEventListener('pointerdown', (e) => {
    if (!_state || el.hidden) return;
    stopSpring();
    setInteracting(true);
    _activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    try {
      stage.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }

    if (_activePointers.size === 2) {
      _pinchStart = { dist: pointerDistance(_activePointers), zoom: _state.zoom };
      _dragStart = null;
      return;
    }

    const now = performance.now();
    if (now - _lastTapTs < 290 && _activePointers.size === 1) {
      _state.zoom = _state.zoom > 1.3 ? 1 : 2.2;
      if (_state.zoom === 1) {
        _state.panX = 0;
        _state.panY = 0;
      }
      clampPan();
      applyTransforms();
      _lastTapTs = 0;
      return;
    }
    _lastTapTs = now;

    _dragStart = {
      x: e.clientX,
      y: e.clientY,
      rx: _state.rx,
      ry: _state.ry,
      panX: _state.panX,
      panY: _state.panY,
    };
  });

  stage.addEventListener('pointermove', (e) => {
    if (!_state || !_activePointers.has(e.pointerId)) return;
    _activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (_activePointers.size >= 2 && _pinchStart && _pinchStart.dist > 10) {
      const dist = pointerDistance(_activePointers);
      _state.zoom = clamp((_pinchStart.zoom * dist) / _pinchStart.dist, MIN_ZOOM, MAX_ZOOM);
      clampPan();
      applyTransforms();
      return;
    }

    if (!_dragStart) return;
    const dx = e.clientX - _dragStart.x;
    const dy = e.clientY - _dragStart.y;

    if (_state.mode === 'photo' || _state.zoom > 1.05) {
      _state.panX = _dragStart.panX + dx;
      _state.panY = _dragStart.panY + dy;
      if (_state.mode === '3d') {
        _state.ry = clamp(dx * 0.08, -10, 10);
        _state.rx = clamp(-dy * 0.08, -8, 8);
      }
      clampPan();
      applyTransforms();
    } else {
      const dir = _state.flipped ? -1 : 1;
      _state.ry = clamp(_dragStart.ry + dx * 0.22 * dir, -MAX_ROT_Y, MAX_ROT_Y);
      _state.rx = clamp(_dragStart.rx - dy * 0.2, -MAX_ROT_X, MAX_ROT_X);
      applyTransforms();
    }
  });

  const endPointer = (e) => {
    _activePointers.delete(e.pointerId);
    if (_activePointers.size < 2) _pinchStart = null;
    if (_activePointers.size === 0) {
      _dragStart = null;
      if (_state && _state.mode === '3d' && !_gyroOn && _state.zoom <= 1.05) {
        springTo(0, 0);
      } else if (!_gyroOn) {
        setInteracting(false);
      }
    }
  };

  stage.addEventListener('pointerup', endPointer);
  stage.addEventListener('pointercancel', endPointer);

  stage.addEventListener(
    'wheel',
    (e) => {
      if (!_state || el.hidden) return;
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.2 : -0.2;
      _state.zoom = clamp(_state.zoom + delta, MIN_ZOOM, MAX_ZOOM);
      clampPan();
      applyTransforms();
    },
    { passive: false }
  );
}

export function openCard3DViewer(opts = {}) {
  const el = ensureModalDom();
  const els = getEls();
  if (!els) return;

  stopSpring();
  _activePointers.clear();
  _dragStart = null;
  _pinchStart = null;

  const hasPhoto = Boolean(opts.userPhotoUrl);
  _state = {
    mode: opts.mode === 'photo' && hasPhoto ? 'photo' : '3d',
    hasPhoto,
    onClose: typeof opts.onClose === 'function' ? opts.onClose : null,
    rx: 0,
    ry: 0,
    targetRx: 0,
    targetRy: 0,
    zoom: 1,
    panX: 0,
    panY: 0,
    flipped: false,
  };

  const title = opts.cardName || 'Card';
  const serial = opts.serialText ? ` ${opts.serialText}` : '';
  els.title.textContent = `${title}${serial}`;
  els.sub.textContent = [opts.setLabel, opts.cardId].filter(Boolean).join(' · ');
  els.finishLabel.textContent = opts.finishLabel || 'Ungraded';
  els.priceLabel.textContent = opts.priceText || '—';

  if (els.modeToggle) els.modeToggle.hidden = !hasPhoto;
  if (els.gyroBtn) {
    els.gyroBtn.hidden = typeof DeviceOrientationEvent === 'undefined';
    els.gyroBtn.classList.remove('is-active');
  }

  const foilKind = resolveFoilKind(opts.finish);
  els.card.dataset.foilKind = foilKind;

  const fallbackSvg = 'assets/icon.svg?v=2';
  const lowUrl = opts.cardLowUrl || fallbackSvg;
  const highUrl = opts.cardHighUrl || '';
  els.artImg.onerror = () => {
    els.artImg.onerror = null;
    els.artImg.src = fallbackSvg;
  };
  els.artImg.alt = title;
  els.artImg.src = lowUrl;
  if (highUrl && highUrl !== lowUrl) {
    const hi = new Image();
    hi.onload = () => {
      if (_modalEl && !_modalEl.hidden && els.artImg.alt === title) {
        els.artImg.src = highUrl;
      }
    };
    hi.src = highUrl;
  }

  if (hasPhoto && els.photoImg) {
    els.photoImg.src = opts.userPhotoUrl;
  } else if (els.photoImg) {
    els.photoImg.removeAttribute('src');
  }

  _prevBodyOverflow = document.body.style.overflow;
  document.body.style.overflow = 'hidden';
  el.hidden = false;
  setMode(_state.mode);

  if (!_boundKeydown) {
    _boundKeydown = (e) => {
      if (e.key === 'Escape' && _modalEl && !_modalEl.hidden) {
        e.preventDefault();
        closeCard3DViewer();
      }
    };
  }
  document.addEventListener('keydown', _boundKeydown);
}

export function closeCard3DViewer() {
  if (!_modalEl || _modalEl.hidden) return;
  const onClose = _state?.onClose || null;
  stopSpring();
  _gyroOn = false;
  _activePointers.clear();
  _dragStart = null;
  _pinchStart = null;
  setInteracting(false);
  if (_boundOrient) window.removeEventListener('deviceorientation', _boundOrient);
  if (_boundKeydown) document.removeEventListener('keydown', _boundKeydown);
  _modalEl.hidden = true;
  document.body.style.overflow = _prevBodyOverflow;
  _state = null;
  if (onClose) {
    try {
      onClose();
    } catch {
      // ignore resume errors
    }
  }
}
