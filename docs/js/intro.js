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
  var TAU = Math.PI * 2;

  function wanted() {
    var force = new URLSearchParams(location.search).get('intro');
    if (force === '1') return true;
    if (force === '0') return false;
    if (window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches) return false;
    if (navigator.connection && navigator.connection.saveData) return false;
    return true;
  }
  if (!wanted()) return;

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
  var canvas = document.createElement('canvas');
  canvas.className = 'intro-burst';
  root.append(video, canvas);
  document.body.appendChild(root);
  document.documentElement.classList.add('intro-playing');

  var g = canvas.getContext('2d');
  var started = false;
  var done = false;
  var burstAt = 0;

  function finish(fade) {
    if (done) return;
    done = true;
    clearTimeout(startTimer);
    clearTimeout(endTimer);
    document.documentElement.classList.remove('intro-playing');
    if (fade) root.classList.add('is-leaving');
    setTimeout(function () {
      video.removeAttribute('src');
      video.load();
      root.remove();
    }, fade ? 260 : 0);
  }

  var startTimer = setTimeout(function () {
    if (started) return;
    // The app booting can hold up the 'playing' event, so check the video itself before giving up
    if (video.currentTime > 0) begin(); else finish(true);
  }, START_LIMIT);
  var endTimer = setTimeout(function () { finish(true); }, START_LIMIT + 6000);

  function clamp(x) { return Math.min(1, Math.max(0, x)); }
  function noise(i, k) { var s = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return s - Math.floor(s); }

  function star(x, y, r) {
    g.beginPath();
    for (var k = 0; k < 8; k++) {
      var a = k * TAU / 8;
      var q = k % 2 ? r * 0.18 : r;
      g.lineTo(x + Math.sin(a) * q, y - Math.cos(a) * q);
    }
    g.fill();
  }

  // s: seconds since the orb hit
  function burst(s) {
    var w = canvas.width, h = canvas.height, m = Math.hypot(w, h), i, a;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.globalCompositeOperation = 'source-over';
    g.clearRect(0, 0, w, h);
    g.globalAlpha = clamp((s + 0.035) / 0.045);
    var fill = g.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, m * 0.62);
    fill.addColorStop(0, '#fffdf0');
    fill.addColorStop(0.35, '#ffe694');
    fill.addColorStop(1, '#f2a324');
    g.fillStyle = fill;
    g.fillRect(0, 0, w, h);

    g.save();
    g.translate(w / 2, h / 2);
    g.rotate(0.9 + s * 0.5);
    g.globalAlpha *= 0.5;
    g.fillStyle = '#fffbe2';
    for (i = 0; i < 16; i++) {
      a = i * TAU / 16;
      var z = 0.05 + noise(i, 2) * 0.07;
      g.beginPath();
      g.moveTo(0, 0);
      g.lineTo(Math.cos(a - z) * m, Math.sin(a - z) * m);
      g.lineTo(Math.cos(a + z) * m, Math.sin(a + z) * m);
      g.fill();
    }
    g.restore();
    g.globalAlpha = 1;

    var e = clamp((s - 0.1) / (OPEN - 0.1));
    if (e <= 0) return;
    var ease = e < 0.5 ? 4 * e * e * e : 1 - Math.pow(2 - 2 * e, 3) / 2;
    var rad = ease * m * 0.6;
    g.fillStyle = '#ffffff';
    for (i = 0; i < 26; i++) {
      a = noise(i, 7) * TAU;
      var d = rad + m * (0.03 + 0.1 * noise(i, 8));
      star(w / 2 + Math.cos(a) * d, h / 2 + Math.sin(a) * d, m * (0.008 + 0.018 * noise(i, 9)) * Math.abs(Math.sin(s * 9 + i)));
    }
    g.beginPath();
    g.arc(w / 2, h / 2, rad, 0, TAU);
    g.shadowColor = '#ffb52e';
    g.shadowBlur = m * 0.04;
    g.lineWidth = m * 0.016;
    g.strokeStyle = '#fffbe8';
    g.stroke();
    g.shadowBlur = 0;
    g.globalCompositeOperation = 'destination-out';
    g.fill();
  }

  function tick(now) {
    if (done) return;
    if (!burstAt) {
      if (video.currentTime >= HIT - 0.035 || video.ended) burstAt = now + 35;
    }
    if (burstAt) {
      var s = (now - burstAt) / 1000;
      if (s > 0.02) video.style.visibility = 'hidden';
      if (s >= OPEN) { finish(false); return; }
      burst(s);
    }
    requestAnimationFrame(tick);
  }

  function begin() {
    if (started || done) return;
    started = true;
    clearTimeout(startTimer);
    requestAnimationFrame(tick);
  }
  video.addEventListener('playing', begin);
  video.addEventListener('error', function () { finish(true); });

  var dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(innerWidth * dpr);
  canvas.height = Math.round(innerHeight * dpr);
  video.src = innerWidth / innerHeight < 0.85 ? './assets/intro-tall.mp4?v=4' : './assets/intro-wide.mp4?v=4';
  var p = video.play();
  if (p && p.catch) p.catch(function () { finish(true); });
})();
