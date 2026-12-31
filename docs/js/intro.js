/**
 * PokéVault opening animation.
 *
 * A short muted video (Corin pitching the sunspark orb) plays over the app while the app boots
 * underneath. When the orb hits the glass, a canvas burst takes over and opens a circle onto the app.
 *
 * Classic script on purpose: it runs before the app module, so the app never flashes first.
 * It must never block the app. Any problem (no autoplay, slow network, no H.264) removes it.
 *
 * Plays on every page load. Skipped for reduced motion and data saver.
 * Add ?intro=1 to the address to force it, or ?intro=0 to skip it.
 *
 * After editing this file, raise the ?v= number in index.html and sw.js so returning visitors get it.
 */
(function () {
  'use strict';

  var HIT = 1.74;          // seconds into the video when the orb reaches the glass
  var OPEN = 0.86;         // seconds for the burst to open onto the app
  var START_LIMIT = 2500;  // give up if the video has not started by then (ms)
  var LEAVE_MS = 260;      // fallback cleanup delay matching the CSS GPU dissolve
  var MAX_DPR = 1.5;       // cap backing store density to prevent fill-rate jank on 2x/3x screens
  var TAU = Math.PI * 2;
  var RAY_COUNT = 16;
  var STAR_COUNT = 26;
  var STAR_PTS = 8;

  function wanted() {
    var force = new URLSearchParams(location.search).get('intro');
    if (force === '1') return true;
    if (force === '0') return false;
    if (window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches) return false;
    if (navigator.connection && navigator.connection.saveData) return false;
    return true;
  }
  if (!wanted() || !document.body) return;

  var canvas = document.createElement('canvas');
  canvas.className = 'intro-burst';
  var g = canvas.getContext('2d');
  if (!g) return;

  var root = document.createElement('div');
  root.className = 'intro';
  root.setAttribute('aria-hidden', 'true');
  var video = document.createElement('video');
  video.className = 'intro-video';
  video.muted = true;
  video.playsInline = true;
  video.setAttribute('muted', '');
  video.setAttribute('playsinline', '');
  video.preload = 'auto';
  root.append(video, canvas);
  document.body.appendChild(root);
  document.documentElement.classList.add('intro-playing');

  function clamp(x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
  function noise(i, k) {
    var s = Math.sin(i * 127.1 + k * 311.7) * 43758.5453;
    return s - Math.floor(s);
  }

  // Pre-allocated typed arrays for zero-allocation burst rendering
  var STAR_UNIT = new Float32Array(STAR_PTS * 2);
  var rayUnit = new Float32Array(RAY_COUNT * 4);
  var rayCoords = new Float32Array(RAY_COUNT * 4);
  var starCos = new Float32Array(STAR_COUNT);
  var starSin = new Float32Array(STAR_COUNT);
  var starDistFrac = new Float32Array(STAR_COUNT);
  var starRadFrac = new Float32Array(STAR_COUNT);
  var starDistOff = new Float32Array(STAR_COUNT);
  var starBaseRad = new Float32Array(STAR_COUNT);
  var starPhaseCos = new Float32Array(STAR_COUNT);
  var starPhaseSin = new Float32Array(STAR_COUNT);

  (function initGeometry() {
    var i, a, z, q, off;
    for (i = 0; i < STAR_PTS; i++) {
      a = i * TAU / STAR_PTS;
      q = (i & 1) ? 0.18 : 1;
      STAR_UNIT[i * 2] = Math.sin(a) * q;
      STAR_UNIT[i * 2 + 1] = -Math.cos(a) * q;
    }
    for (i = 0; i < RAY_COUNT; i++) {
      a = i * TAU / RAY_COUNT;
      z = 0.05 + noise(i, 2) * 0.07;
      off = i * 4;
      rayUnit[off] = Math.cos(a - z);
      rayUnit[off + 1] = Math.sin(a - z);
      rayUnit[off + 2] = Math.cos(a + z);
      rayUnit[off + 3] = Math.sin(a + z);
    }
    for (i = 0; i < STAR_COUNT; i++) {
      a = noise(i, 7) * TAU;
      starCos[i] = Math.cos(a);
      starSin[i] = Math.sin(a);
      starDistFrac[i] = 0.03 + 0.1 * noise(i, 8);
      starRadFrac[i] = 0.008 + 0.018 * noise(i, 9);
      starPhaseCos[i] = Math.cos(i);
      starPhaseSin[i] = Math.sin(i);
    }
  })();

  var w = 0;
  var h = 0;
  var cx = 0;
  var cy = 0;
  var m = 0;
  var glowOuterW = 0;
  var glowMidW = 0;
  var rimW = 0;
  var burstGradient = null;
  var needsResize = true;

  var started = false;
  var done = false;
  var tornDown = false;
  var videoHidden = false;
  var burstAt = 0;
  var rafId = 0;
  var startTimer = 0;
  var endTimer = 0;
  var leaveTimer = 0;

  function syncCanvasSize() {
    needsResize = false;
    if (!canvas || !g) return;
    var dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    var nextW = Math.max(1, Math.round(window.innerWidth * dpr));
    var nextH = Math.max(1, Math.round(window.innerHeight * dpr));
    if (nextW === w && nextH === h && burstGradient) return;
    w = nextW;
    h = nextH;
    canvas.width = w;
    canvas.height = h;
    cx = w * 0.5;
    cy = h * 0.5;
    m = Math.hypot(w, h);
    glowOuterW = m * 0.068;
    glowMidW = m * 0.038;
    rimW = m * 0.016;
    burstGradient = g.createRadialGradient(cx, cy, 0, cx, cy, m * 0.62);
    burstGradient.addColorStop(0, '#fffdf0');
    burstGradient.addColorStop(0.35, '#ffe694');
    burstGradient.addColorStop(1, '#f2a324');
    var i;
    for (i = 0; i < rayUnit.length; i++) {
      rayCoords[i] = rayUnit[i] * m;
    }
    for (i = 0; i < STAR_COUNT; i++) {
      starDistOff[i] = m * starDistFrac[i];
      starBaseRad[i] = m * starRadFrac[i];
    }
  }

  function detachListeners() {
    if (video) {
      video.removeEventListener('playing', begin);
      video.removeEventListener('ended', begin);
      video.removeEventListener('error', onVideoError);
    }
    window.removeEventListener('resize', onResize);
    window.removeEventListener('pagehide', onPageHide);
  }

  function teardown() {
    if (tornDown) return;
    tornDown = true;
    if (leaveTimer) { clearTimeout(leaveTimer); leaveTimer = 0; }
    if (root) root.removeEventListener('transitionend', onLeaveEnd);
    if (video) {
      try { video.pause(); } catch (_) {}
      video.removeAttribute('src');
      if (video.srcObject) video.srcObject = null;
      try { video.load(); } catch (_) {}
    }
    if (canvas) {
      canvas.width = 0;
      canvas.height = 0;
    }
    burstGradient = null;
    g = null;
    if (root && root.parentNode) root.parentNode.removeChild(root);
    root = null;
    video = null;
    canvas = null;
  }

  function onLeaveEnd(ev) {
    if (ev.target === root && ev.propertyName === 'opacity') teardown();
  }

  function finish(fade) {
    if (done) return;
    done = true;
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    if (startTimer) { clearTimeout(startTimer); startTimer = 0; }
    if (endTimer) { clearTimeout(endTimer); endTimer = 0; }
    detachListeners();
    document.documentElement.classList.remove('intro-playing');
    if (video) {
      try { video.pause(); } catch (_) {}
    }
    if (fade && root) {
      root.addEventListener('transitionend', onLeaveEnd);
      root.classList.add('is-leaving');
      leaveTimer = setTimeout(teardown, LEAVE_MS);
    } else {
      teardown();
    }
  }

  function onVideoError() { finish(true); }
  function onResize() { needsResize = true; }
  function onPageHide() { finish(false); }

  // s: seconds since the orb hit
  function burst(s) {
    if (needsResize) syncCanvasSize();
    if (!g || !burstGradient) return;

    var fadeIn = clamp((s + 0.035) / 0.045);
    if (fadeIn <= 0) return;

    g.setTransform(1, 0, 0, 1, 0, 0);
    g.globalCompositeOperation = 'source-over';
    g.clearRect(0, 0, w, h);

    // 1. Cached radial glow backdrop
    g.globalAlpha = fadeIn;
    g.fillStyle = burstGradient;
    g.fillRect(0, 0, w, h);

    // 2. All 16 rotating sunburst rays in one batched path
    var rot = 0.9 + s * 0.5;
    var cosR = Math.cos(rot);
    var sinR = Math.sin(rot);
    g.setTransform(cosR, sinR, -sinR, cosR, cx, cy);
    g.globalAlpha = fadeIn * 0.5;
    g.fillStyle = '#fffbe2';
    g.beginPath();
    var i;
    for (i = 0; i < RAY_COUNT * 4; i += 4) {
      g.moveTo(0, 0);
      g.lineTo(rayCoords[i], rayCoords[i + 1]);
      g.lineTo(rayCoords[i + 2], rayCoords[i + 3]);
    }
    g.fill();
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.globalAlpha = 1;

    var e = clamp((s - 0.1) / (OPEN - 0.1));
    if (e <= 0) return;
    var ease = e < 0.5 ? 4 * e * e * e : 1 - Math.pow(2 - 2 * e, 3) / 2;
    var rad = ease * m * 0.6;

    // 3. All 26 sparkle stars in one batched path (precomputed unit star + angle addition)
    var tw = s * 9;
    var sinTw = Math.sin(tw);
    var cosTw = Math.cos(tw);
    g.fillStyle = '#ffffff';
    g.beginPath();
    for (i = 0; i < STAR_COUNT; i++) {
      var pulse = sinTw * starPhaseCos[i] + cosTw * starPhaseSin[i];
      if (pulse < 0) pulse = -pulse;
      var sr = starBaseRad[i] * pulse;
      if (sr < 0.5) continue;
      var dist = rad + starDistOff[i];
      var sx = cx + starCos[i] * dist;
      var sy = cy + starSin[i] * dist;
      g.moveTo(sx + STAR_UNIT[0] * sr, sy + STAR_UNIT[1] * sr);
      for (var k = 2; k < STAR_PTS * 2; k += 2) {
        g.lineTo(sx + STAR_UNIT[k] * sr, sy + STAR_UNIT[k + 1] * sr);
      }
      g.closePath();
    }
    g.fill();

    // 4. Expanding glowing ring + destination-out portal (layered vector strokes, no offscreen blur)
    g.beginPath();
    g.arc(cx, cy, rad, 0, TAU);
    g.strokeStyle = 'rgba(255, 181, 46, 0.16)';
    g.lineWidth = glowOuterW;
    g.stroke();
    g.strokeStyle = 'rgba(255, 194, 72, 0.34)';
    g.lineWidth = glowMidW;
    g.stroke();
    g.strokeStyle = '#fffbe8';
    g.lineWidth = rimW;
    g.stroke();
    g.globalCompositeOperation = 'destination-out';
    g.fill();
  }

  function tick(now) {
    rafId = 0;
    if (done || !video) return;
    if (!burstAt) {
      if (video.currentTime >= HIT - 0.035 || video.ended) burstAt = now + 35;
    }
    if (burstAt) {
      var s = (now - burstAt) / 1000;
      if (s > 0.02 && !videoHidden) {
        videoHidden = true;
        video.style.visibility = 'hidden';
        try { video.pause(); } catch (_) {}
      }
      if (s >= OPEN) { finish(false); return; }
      burst(s);
    }
    if (!done) rafId = requestAnimationFrame(tick);
  }

  function begin() {
    if (started || done) return;
    started = true;
    if (startTimer) { clearTimeout(startTimer); startTimer = 0; }
    rafId = requestAnimationFrame(tick);
  }

  startTimer = setTimeout(function () {
    startTimer = 0;
    if (started || done) return;
    // The app booting can hold up the 'playing' event, so check the video itself before giving up
    if (video && video.currentTime > 0) begin(); else finish(true);
  }, START_LIMIT);
  endTimer = setTimeout(function () {
    endTimer = 0;
    finish(true);
  }, START_LIMIT + 6000);

  video.addEventListener('playing', begin);
  video.addEventListener('ended', begin);
  video.addEventListener('error', onVideoError);
  window.addEventListener('resize', onResize, { passive: true });
  window.addEventListener('pagehide', onPageHide, { passive: true });

  syncCanvasSize();
  video.src = (window.innerWidth / (window.innerHeight || 1)) < 0.85
    ? './assets/intro-tall.mp4?v=4'
    : './assets/intro-wide.mp4?v=4';
  try {
    var p = video.play();
    if (p && p.catch) p.catch(onVideoError);
  } catch (_) {
    finish(true);
  }
})();
