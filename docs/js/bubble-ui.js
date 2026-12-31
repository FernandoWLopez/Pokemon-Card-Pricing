/**
 * Big Bubble motion layer: scenery, the floating menu bubble, and pops.
 *
 * Decoration only. It watches the DOM that app.js already updates (active tab, camera state) and never
 * changes app state, so the app works the same if this file fails to load.
 */

const calm = matchMedia('(prefers-reduced-motion: reduce)');
const noise = (i, k) => {
  const s = Math.sin(i * 127.1 + k * 311.7) * 43758.5453;
  return s - Math.floor(s);
};

// ── Menu: a soft bar with a soft bubble in it ───────────────────────────────
//
// Both are simulated soap film. Each outline is a ring of points joined like a loop of string: a push at one spot
// travels round the edge as a ripple and dies away. The bubble's middle rides on springs, so it speeds up, drifts,
// overshoots a touch and settles, and every change of speed ripples its edge. The real buttons never move (only their
// icons and labels do), so they stay easy to tap.

class Film {
  constructor(points) {
    this.n = points;
    this.u = new Float32Array(points); // how far each point sits outside its resting place, in px
    this.v = new Float32Array(points);
    this.f = new Float32Array(points);
  }

  /** Resting outline of a w x h pill round 0,0. Point 0 is the middle of the top edge, then clockwise. */
  rest(w, h) {
    if (this.w === w && this.h === h) return this.base;
    this.w = w;
    this.h = h;
    const r = Math.min(w, h) / 2;
    const flat = Math.max(0, w - 2 * r);
    const arc = Math.PI * r;
    const total = 2 * flat + 2 * arc;
    this.base = Array.from({ length: this.n }, (_, i) => {
      let d = (i / this.n) * total;
      if (d < flat / 2) return [d, -r, 0, -1];
      d -= flat / 2;
      if (d < arc) {
        const a = -Math.PI / 2 + d / r;
        return [flat / 2 + Math.cos(a) * r, Math.sin(a) * r, Math.cos(a), Math.sin(a)];
      }
      d -= arc;
      if (d < flat) return [flat / 2 - d, r, 0, 1];
      d -= flat;
      if (d < arc) {
        const a = Math.PI / 2 + d / r;
        return [-flat / 2 + Math.cos(a) * r, Math.sin(a) * r, Math.cos(a), Math.sin(a)];
      }
      return [-flat / 2 + (d - arc), -r, 0, -1];
    });
    return this.base;
  }

  /** A push near x,y (relative to the middle). Negative presses the film in. */
  poke(x, y, speed, reach) {
    this.base?.forEach(([bx, by], i) => {
      const d = ((bx - x) ** 2 + (by - y) ** 2) / (reach * reach);
      if (d < 6) this.v[i] += speed * Math.exp(-d);
    });
  }

  step(dt, ax, ay) {
    const { n, u, v, f } = this;
    let mean = 0;
    for (let i = 0; i < n; i++) {
      const a = (i + n - 1) % n;
      const b = (i + 1) % n;
      const [, , nx, ny] = this.base[i];
      f[i] = 1900 * (u[a] - 2 * u[i] + u[b]) - 62 * u[i] - 3.1 * v[i] + 11 * (v[a] - 2 * v[i] + v[b]) - (ax * nx + ay * ny);
    }
    for (let i = 0; i < n; i++) {
      v[i] += f[i] * dt;
      u[i] = Math.max(-9, Math.min(9, u[i] + v[i] * dt));
      mean += u[i];
    }
    mean /= n; // the air inside keeps its volume
    for (let i = 0; i < n; i++) u[i] -= mean;
  }

  /** Traces the outline as one smooth closed curve. */
  trace(g, swell) {
    const pts = this.base.map(([x, y, nx, ny], i) => {
      const o = this.u[i] + swell(i / this.n, x);
      return [x + nx * o, y + ny * o];
    });
    const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    g.beginPath();
    g.moveTo(...mid(pts[this.n - 1], pts[0]));
    for (let i = 0; i < this.n; i++) g.quadraticCurveTo(...pts[i], ...mid(pts[i], pts[(i + 1) % this.n]));
    g.closePath();
  }
}

const FILM = ['#ff9ed0', '#ffc98a', '#fff2a0', '#9df2c4', '#86d8ff', '#b9a6ff', '#ff9ed0'];
const PAD = 44; // room round the bar for the bubble to rise into

function initDock(dock) {
  const still = dock.querySelector('.dock-bubble');
  const buttons = [...dock.querySelectorAll('[data-tab]')];
  const active = () => buttons.find((b) => b.classList.contains('is-active') && b.offsetWidth);
  const spot = (b) => ({ x: b.offsetLeft + b.offsetWidth / 2, y: b.offsetTop + b.offsetHeight / 2, w: b.offsetWidth, h: b.offsetHeight });

  // Plain version: a bubble that sits still. Used with reduced motion, or without canvas.
  const park = () => {
    const btn = active();
    if (!btn) return;
    const { x, y, w, h } = spot(btn);
    still.style.width = `${w}px`;
    still.style.height = `${h}px`;
    still.style.transform = `translate(${x - w / 2}px, ${y - h / 2}px)`;
  };

  const canvas = document.createElement('canvas');
  const g = canvas.getContext?.('2d');
  canvas.className = 'dock-film';
  canvas.setAttribute('aria-hidden', 'true');
  dock.prepend(canvas);

  const bar = new Film(96);
  const orb = new Film(56);
  let size = null; // the bar
  let me = null; // the bubble: position, speed, width
  let goal = null;
  let away = false; // travelling to a new tab
  let shed = 0;
  let raf = 0;
  let last = 0;
  let skipped = 0;
  let clock = Math.random() * 20;

  const measure = () => {
    if (!dock.offsetWidth) return false;
    const d = Math.min(2, devicePixelRatio || 1);
    size = { w: dock.offsetWidth, h: dock.offsetHeight, d };
    canvas.width = Math.round((size.w + PAD * 2) * d);
    canvas.height = Math.round((size.h + PAD * 2) * d);
    canvas.style.width = `${size.w + PAD * 2}px`;
    canvas.style.height = `${size.h + PAD * 2}px`;
    bar.rest(size.w, size.h);
    const btn = active();
    if (btn) {
      goal = spot(btn);
      me = { x: goal.x, y: 0, w: goal.w, vx: 0, vy: 0, vw: 0 };
      orb.rest(goal.w, goal.h);
    }
    return Boolean(me);
  };

  const send = () => {
    park();
    const btn = active();
    if (!btn || !me) return;
    const next = spot(btn);
    if (Math.abs(next.x - goal.x) < 1) return;
    goal = next;
    away = true;
    shed = 0;
    me.vy -= 95; // lifts off
    bar.poke(me.x - size.w / 2, -size.h / 2, 120, 46);
    wake();
  };

  const land = () => {
    away = false;
    me.vy += 60;
    bar.poke(goal.x - size.w / 2, -size.h / 2, -150, 50);
    bar.poke(goal.x - size.w / 2, size.h / 2, 130, 50);
    const box = dock.getBoundingClientRect();
    blow(box.left + goal.x - goal.w * 0.36, box.top + goal.y + goal.h * 0.34, 2);
    blow(box.left + goal.x + goal.w * 0.36, box.top + goal.y + goal.h * 0.34, 2);
  };

  const advance = (dt) => {
    const far = goal.x - me.x;
    const ax = 16 * far - 6 * me.vx;
    // Rises like a bubble while there is distance to cover, then sinks back in
    const lift = away ? -Math.min(1, Math.abs(far) / 46) * 15 : 0;
    const ay = 46 * (lift - me.y) - 6.2 * me.vy;
    me.vx += ax * dt;
    me.x += me.vx * dt;
    me.vy += ay * dt;
    me.y += me.vy * dt;
    me.vw += (60 * (goal.w - me.w) - 11 * me.vw) * dt;
    me.w += me.vw * dt;
    const cap = (v) => Math.max(-1500, Math.min(1500, v));
    orb.step(dt, cap(ax * 0.32), cap(ay * 0.55));
    bar.step(dt, 0, 0);
    if (away && Math.abs(far) < goal.w * 0.16) land();
    // The bar's surface is drawn up after the bubble as it passes
    if (away) bar.poke(me.x - size.w / 2, -size.h / 2, (-me.y * 16 + Math.abs(me.vx) * 0.12) * dt, 34);
  };

  const draw = () => {
    const { w, h, d } = size;
    const t = clock;
    const wave = (k, s, a) => Math.sin(t * s + k) * a;
    const sway = wave(0, 0.9, 2.1) + wave(2, 1.63, 0.9);
    const tilt = wave(1, 0.61, 0.0045);
    g.setTransform(d, 0, 0, d, 0, 0);
    g.clearRect(0, 0, w + PAD * 2, h + PAD * 2);

    // The bar
    g.save();
    g.translate(PAD + w / 2, PAD + h / 2 + sway);
    g.rotate(tilt);
    bar.trace(g, (k, x) => Math.sin(x * 0.021 + t * 1.25) * 0.95 + Math.sin(x * 0.037 - t * 0.9) * 0.5);
    g.shadowColor = 'rgba(74, 42, 60, 0.32)';
    g.shadowBlur = 26 * d;
    g.shadowOffsetY = 12 * d;
    g.fillStyle = 'rgba(255, 246, 234, 0.95)';
    g.fill();
    g.shadowColor = 'transparent';
    g.clip();
    const top = g.createLinearGradient(0, -h / 2, 0, h / 2);
    top.addColorStop(0, 'rgba(255,255,255,0.95)');
    top.addColorStop(0.45, 'rgba(255,255,255,0)');
    top.addColorStop(0.7, 'rgba(255,205,150,0)');
    top.addColorStop(1, 'rgba(255,196,130,0.42)');
    g.fillStyle = top;
    g.fillRect(-w, -h, w * 2, h * 2);
    const ends = g.createLinearGradient(-w / 2, 0, w / 2, 0);
    const reach = Math.min(0.3, 34 / w);
    ends.addColorStop(0, 'rgba(150,212,255,0.6)');
    ends.addColorStop(reach, 'rgba(150,212,255,0)');
    ends.addColorStop(1 - reach, 'rgba(255,170,206,0)');
    ends.addColorStop(1, 'rgba(255,170,206,0.6)');
    g.fillStyle = ends;
    g.fillRect(-w, -h, w * 2, h * 2);
    g.lineWidth = 4;
    g.strokeStyle = 'rgba(255,255,255,0.95)';
    g.stroke();
    g.restore();

    // The bubble. It stretches along its path and keeps its volume.
    const speed = Math.min(0.2, Math.abs(me.vx) / 2600);
    const breath = Math.sin(t * 1.35) * 0.012;
    const bw = goal.w;
    const bh = goal.h;
    const lean = Math.max(-0.1, Math.min(0.1, me.vx * me.vy * 0.0000022));
    const bx = me.x + wave(3, 0.8, 1.1);
    const by = goal.y + me.y + sway + wave(4, 1.35, 1.5) + (me.x - w / 2) * tilt;
    g.save();
    g.translate(PAD + bx, PAD + by);
    g.rotate(lean + tilt + wave(5, 0.7, 0.007));
    g.scale((me.w / bw) * (1 + speed + breath), (1 - speed * 0.72 - breath) * (away ? 0.95 : 1));
    orb.rest(bw, bh);
    orb.trace(g, (k) => Math.sin(k * 12.566 + t * 1.5) * 0.95 + Math.sin(k * 18.85 - t * 1.15) * 0.6);
    g.shadowColor = 'rgba(138, 74, 26, 0.38)';
    g.shadowBlur = (14 - me.y * 0.6) * d;
    g.shadowOffsetY = (7 - me.y * 0.7) * d;
    const sun = g.createLinearGradient(0, -bh / 2, 0, bh / 2);
    sun.addColorStop(0, '#ffe69a');
    sun.addColorStop(0.4, '#ffd05c');
    sun.addColorStop(1, '#f8b032');
    g.fillStyle = sun;
    g.fill();
    g.shadowColor = 'transparent';
    g.save();
    g.clip();
    const pool = g.createRadialGradient(bw * 0.16, bh * 0.62, 0, bw * 0.16, bh * 0.62, bw * 0.42);
    pool.addColorStop(0, 'rgba(255,243,176,0.95)');
    pool.addColorStop(1, 'rgba(255,243,176,0)');
    g.fillStyle = pool;
    g.fillRect(-bw, -bh, bw * 2, bh * 2);
    const film = g.createConicGradient ? g.createConicGradient(3.5 + t * 0.12, 0, 0) : null;
    if (film) FILM.forEach((c, i) => film.addColorStop(i / 6, c));
    g.globalAlpha = 0.74;
    g.lineWidth = 7;
    g.strokeStyle = film || '#fff2a0';
    g.stroke();
    g.globalAlpha = 1;
    g.lineWidth = 2;
    g.strokeStyle = 'rgba(255,255,255,0.8)';
    g.stroke();
    // Reflections slide a little against the movement
    const slip = Math.max(-7, Math.min(7, -me.vx * 0.014)) + wave(6, 1.1, 0.8);
    g.fillStyle = 'rgba(255,255,255,0.95)';
    g.beginPath();
    g.ellipse(-bw / 2 + bh * 0.42 + bw * 0.06 + slip, -bh * 0.31, Math.min(bw * 0.15, 24), bh * 0.085, -0.07, 0, 7);
    g.fill();
    g.beginPath();
    g.ellipse(bw / 2 - bh * 0.36 + slip * 0.6, bh * 0.31, bh * 0.1, bh * 0.05, -0.35, 0, 7);
    g.fill();
    g.restore();
    g.restore();

    // Icons and labels ride on the film under them
    for (const b of buttons) {
      const x = b.offsetLeft + b.offsetWidth / 2;
      const near = Math.max(0, 1 - Math.abs(x - bx) / (b.offsetWidth * 0.75));
      const y = sway + (x - w / 2) * tilt + near * (me.y * 0.75 + wave(4, 1.35, 1.5)) + Math.sin(x * 0.021 + t * 1.25) * 0.7;
      b.style.setProperty('--ride', `${y.toFixed(2)}px`);
    }
  };

  const tick = (now) => {
    raf = 0;
    if (!size || document.hidden || calm.matches || !dock.offsetWidth) return;
    const busy = away || Math.abs(me.vx) > 4 || Math.abs(me.vy) > 9;
    // At rest it only drifts, so half the frames are plenty; with the camera on it rests completely
    if (!busy && document.body.dataset.camera === 'live') return;
    raf = requestAnimationFrame(tick);
    if (!busy && (skipped = 1 - skipped)) return;
    const dt = Math.max(0, Math.min(0.05, (now - last) / 1000));
    last = now;
    clock += dt;
    for (let left = dt; left > 0; left -= 1 / 120) advance(Math.min(left, 1 / 120));
    if (away && Math.abs(me.vx) > 60 && (shed += dt) > 0.12) {
      shed = 0;
      const box = dock.getBoundingClientRect();
      blow(box.left + me.x - Math.sign(me.vx) * me.w * 0.4, box.top + goal.y + me.y + goal.h * 0.3, 1);
    }
    draw();
  };
  const wake = () => {
    if (raf || !g || calm.matches) return;
    last = performance.now();
    raf = requestAnimationFrame(tick);
  };

  const reset = () => {
    park();
    const soft = Boolean(g) && !calm.matches && measure();
    dock.classList.toggle('is-fluid', soft);
    if (soft) {
      draw();
      wake();
    }
  };

  // Touching the bar dents it; a passing cursor ruffles it
  const local = (e) => {
    const box = dock.getBoundingClientRect();
    return [e.clientX - box.left - size.w / 2, e.clientY - box.top - size.h / 2];
  };
  dock.addEventListener('pointerdown', (e) => {
    if (!size || !me) return;
    const [x, y] = local(e);
    bar.poke(x, Math.sign(y) * size.h * 0.5, -170, 40);
    orb.poke(x + size.w / 2 - me.x, y, -210, 34);
    wake();
  }, { passive: true });
  dock.addEventListener('pointermove', (e) => {
    if (!size || !me || e.pointerType !== 'mouse') return;
    const [x, y] = local(e);
    const push = Math.min(26, Math.abs(e.movementX) + Math.abs(e.movementY));
    bar.poke(x, y, push * 0.55, 34);
    orb.poke(x + size.w / 2 - me.x, y, push * 1.1, 26);
    wake();
  }, { passive: true });

  reset();
  const watch = new MutationObserver(send);
  buttons.forEach((b) => watch.observe(b, { attributes: true, attributeFilter: ['class'] }));
  new ResizeObserver(reset).observe(dock);
  calm.addEventListener?.('change', reset);
  document.addEventListener('visibilitychange', wake);
  new MutationObserver(wake).observe(document.body, { attributes: true, attributeFilter: ['data-camera'] });
}

// ── Pops: a ring of film that breaks into droplets ──────────────────────────

const COLOURS = {
  sun: ['#ffd05a', '#fff3c4', '#ffb52e', '#ffe9a8'],
  film: ['#ffffff', '#bfe4ff', '#ffc9de', '#ffe2ad'],
};
let fx = null;

function openFx() {
  if (!fx) {
    const canvas = document.createElement('canvas');
    canvas.className = 'fx-canvas';
    canvas.setAttribute('aria-hidden', 'true');
    document.body.append(canvas);
    fx = { canvas, g: canvas.getContext('2d'), bits: [], raf: 0, last: 0, d: 0 };
  }
  const d = Math.min(2, devicePixelRatio || 1);
  if (fx.canvas.width !== Math.round(innerWidth * d) || fx.canvas.height !== Math.round(innerHeight * d)) {
    fx.canvas.width = Math.round(innerWidth * d);
    fx.canvas.height = Math.round(innerHeight * d);
  }
  fx.d = d;
}

function runFx() {
  if (fx.raf) return;
  fx.last = performance.now();
  fx.raf = requestAnimationFrame(drawPops);
}

/** A few tiny bubbles that float up and go. */
function blow(x, y, count) {
  if (calm.matches) return;
  openFx();
  for (let i = 0; i < count; i++) {
    fx.bits.push({ kind: 'bubble', x: x + (Math.random() - 0.5) * 16, y, vx: (Math.random() - 0.5) * 30, vy: -26 - Math.random() * 44, r: 3 + Math.random() * 5.5, sway: Math.random() * 6, age: 0, life: 0.8 + Math.random() * 0.7 });
  }
  runFx();
}

function pop(rect, tone = 'sun', size = 1) {
  if (calm.matches || !rect?.width) return;
  openFx();
  const cx = rect.left + rect.width / 2;
  const cy = rect.top + rect.height / 2;
  const rx = rect.width / 2;
  const ry = rect.height / 2;
  const pal = COLOURS[tone];
  fx.bits.push({ kind: 'ring', x: cx, y: cy, rx, ry, age: 0, life: 0.34, c: pal[1] });
  const n = Math.round(26 * size);
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2 + Math.random() * 0.25;
    const v = (90 + Math.random() * 190) * Math.sqrt(size);
    fx.bits.push({
      kind: 'drop', x: cx + Math.cos(a) * rx, y: cy + Math.sin(a) * ry, vx: Math.cos(a) * v, vy: Math.sin(a) * v - 60,
      r: 2 + Math.random() * 5 * size, age: 0, life: 0.45 + Math.random() * 0.4, c: pal[i % pal.length],
    });
  }
  navigator.vibrate?.(12);
  runFx();
}

/** One soap bubble: clear middle, coloured rim, a window reflection and its small twin. */
function drawBubble(g, x, y, r) {
  const rim = g.createRadialGradient(x, y, r * 0.55, x, y, r);
  rim.addColorStop(0, 'rgba(255,255,255,0.05)');
  rim.addColorStop(0.72, 'rgba(255,190,225,0.35)');
  rim.addColorStop(0.88, 'rgba(150,220,255,0.6)');
  rim.addColorStop(1, 'rgba(255,255,255,0.95)');
  g.fillStyle = rim;
  g.beginPath();
  g.arc(x, y, r, 0, 7);
  g.fill();
  g.fillStyle = '#ffffff';
  g.beginPath();
  g.ellipse(x - r * 0.38, y - r * 0.42, r * 0.26, r * 0.15, -0.7, 0, 7);
  g.fill();
  g.beginPath();
  g.arc(x + r * 0.42, y + r * 0.44, r * 0.09, 0, 7);
  g.fill();
}

function drawPops(now) {
  const { g, d, canvas } = fx;
  const dt = Math.max(0, Math.min(0.04, (now - fx.last) / 1000));
  fx.last = now;
  g.setTransform(d, 0, 0, d, 0, 0);
  g.clearRect(0, 0, canvas.width, canvas.height);
  fx.bits = fx.bits.filter((b) => (b.age += dt) < b.life);
  for (const b of fx.bits) {
    const k = b.age / b.life;
    if (b.kind === 'bubble') {
      b.x += (b.vx + Math.sin(b.age * 7 + b.sway) * 22) * dt;
      b.y += b.vy * dt;
      const swell = k > 0.86 ? 1 + (k - 0.86) * 4 : Math.min(1, 0.05 + b.age * 9);
      g.globalAlpha = k > 0.86 ? (1 - k) / 0.14 : 1;
      drawBubble(g, b.x, b.y, b.r * swell);
    } else if (b.kind === 'ring') {
      // the film splits into arcs as it flies outward
      const grow = 1 + 0.32 * (1 - (1 - k) ** 3);
      g.globalAlpha = 1 - k;
      g.strokeStyle = b.c;
      g.lineWidth = 7 * (1 - k) + 1;
      g.lineCap = 'round';
      for (let i = 0; i < 9; i++) {
        const a = (i / 9) * Math.PI * 2;
        g.beginPath();
        g.ellipse(b.x, b.y, b.rx * grow, b.ry * grow, 0, a, a + 0.62 * (1 - k));
        g.stroke();
      }
    } else {
      b.vy += 420 * dt;
      b.vx *= 1 - 2.4 * dt;
      b.vy *= 1 - 1.2 * dt;
      b.x += b.vx * dt;
      b.y += b.vy * dt;
      const r = b.r * (1 - k * 0.6);
      g.globalAlpha = 1 - k * k;
      g.fillStyle = b.c;
      g.beginPath();
      g.arc(b.x, b.y, r, 0, 7);
      g.fill();
      g.fillStyle = '#ffffff';
      g.beginPath();
      g.arc(b.x - r * 0.3, b.y - r * 0.3, r * 0.3, 0, 7);
      g.fill();
    }
  }
  g.globalAlpha = 1;
  fx.raf = fx.bits.length ? requestAnimationFrame(drawPops) : 0;
  if (!fx.raf) g.clearRect(0, 0, canvas.width, canvas.height);
}

// ── Press feel: every bubble squashes under the finger and wobbles back ──────

const PRESSABLE = '.btn, .icon-btn, .engine-pill, .total-chip, .orbit, .stop-bubble, .start-bubble, .shutter-btn, .cond-btn, .alt-pill, .toggle-chip, .deep-link, .chip-checkbox, .nav-btn, .mnav-btn, .qty-stepper button, .search-result-btn, .switch-row, .checkbox-row, .cl-btn, .cl-seg-btn, .cl-tube-btn, .cl-defect-chip, .cl-hotspot-pin, .cl-knob, .cl-pick, .cl-check-item, .cl-matrix-tier-btn, .cl-modal-close';

function initPress() {
  if (!Element.prototype.animate) return;
  let held = null;

  // The squash leans towards the finger, then rings down like a real wobble: width and height out of step
  const amount = (el) => Math.min(1, 74 / Math.max(48, el.offsetWidth)); // wide rows move less than round buttons
  const squash = (el, side) => {
    const a = amount(el);
    return el.animate([{ scale: '1', rotate: '0deg' }, { scale: `${1 + 0.06 * a} ${1 - 0.16 * a}`, rotate: `${2.4 * a * side}deg` }], { duration: 120, easing: 'cubic-bezier(0.2, 0.7, 0.3, 1)', fill: 'forwards' });
  };
  const release = (el, press, side = 0) => {
    const a = amount(el);
    const frames = Array.from({ length: 31 }, (_, i) => {
      const t = (i / 30) * 0.95;
      const fade = Math.exp(-4.6 * t) * (1 - i / 30);
      const x = 0.06 * fade * Math.cos(17 * t - 0.5) * 1.14;
      const y = -0.16 * fade * Math.cos(17 * t);
      return { scale: `${1 + x * a} ${1 + y * a}`, rotate: `${2.4 * a * side * fade * Math.cos(12 * t)}deg` };
    });
    el.animate(frames, { duration: 950 });
    press?.cancel();
  };

  document.addEventListener('pointerdown', (e) => {
    const el = e.target.closest?.(PRESSABLE);
    if (!el || el.disabled || calm.matches || (e.pointerType === 'mouse' && e.button)) return;
    const box = el.getBoundingClientRect();
    const side = Math.max(-1, Math.min(1, ((e.clientX - box.left) / box.width - 0.5) * 2));
    held = { el, side, press: squash(el, side) };
    navigator.vibrate?.(6);
  }, { passive: true });
  const letGo = () => {
    if (!held) return;
    const { el, press, side } = held;
    held = null;
    if (el.isConnected) release(el, press, side);
  };
  addEventListener('pointerup', letGo, { passive: true });
  addEventListener('pointercancel', letGo, { passive: true });
  // Keyboard presses arrive as clicks with no pointer
  document.addEventListener('click', (e) => {
    if (e.detail || calm.matches) return;
    const el = e.target.closest?.(PRESSABLE);
    if (el && !el.disabled) release(el);
  });
}

function initPops() {
  const start = document.getElementById('startCameraHeroBtn');
  start?.addEventListener('click', () => {
    if (calm.matches) return;
    start.classList.add('is-popping');
    setTimeout(() => pop(start.getBoundingClientRect(), 'sun', 1.3), 110);
    setTimeout(() => start.classList.remove('is-popping'), 190);
  });
  document.getElementById('shutterBtn')?.addEventListener('click', (e) => pop(e.currentTarget.getBoundingClientRect(), 'film', 0.7));
  // Capture phase: the card is removed from the list by the app's own click handler
  document.addEventListener(
    'click',
    (e) => {
      const btn = e.target.closest?.('[data-qaction="add-to-portfolio"], #addAllHighConfBtn, [data-role="apply-recommended"], [data-modal-apply]');
      if (btn && !btn.disabled) pop(btn.getBoundingClientRect(), 'sun', 0.8);
    },
    true
  );
}

// ── Scenery: swaying grass, pollen, drifting bubbles ────────────────────────

function initMotes() {
  const box = document.getElementById('sceneMotes');
  if (!box) return;
  const n = innerWidth < 700 ? 26 : 46;
  for (let i = 0; i < n; i++) {
    const el = document.createElement('i');
    const bubble = i % 6 === 0;
    const size = bubble ? 12 + noise(i, 1) * 20 : 5 + noise(i, 1) * 11;
    const time = 17 + noise(i, 2) * 20;
    if (bubble) el.className = 'is-bubble';
    el.style.cssText = `--x:${(noise(i, 3) * 100).toFixed(1)}%;--s:${size.toFixed(1)}px;--t:${time.toFixed(1)}s;--d:${(-noise(i, 4) * time).toFixed(1)}s;--w:${((noise(i, 5) - 0.5) * 150).toFixed(0)}px;--o:${(0.55 + noise(i, 6) * 0.45).toFixed(2)}`;
    box.append(el);
  }
}

function initGrass() {
  const c = document.getElementById('sceneGrass');
  const g = c?.getContext('2d');
  if (!g) return;
  const cols = ['#8f9438', '#b3a83f', '#cfae45', '#e6c55c', '#f5dc86'];
  let blades = [];
  let w = 0;
  const h = 300;

  const plant = () => {
    w = c.clientWidth;
    const d = Math.min(innerWidth < 700 ? 2 : 1.5, devicePixelRatio || 1);
    c.width = Math.round(w * d);
    c.height = Math.round(h * d);
    g.setTransform(d, 0, 0, d, 0, 0);
    const n = Math.min(950, Math.round(w * 0.85));
    blades = Array.from({ length: n }, (_, i) => {
      const z = i / n;
      const x = noise(i, 1) * (w + 40) - 20;
      const tuft = 0.5 + 0.5 * Math.sin(x * 0.021 + 1.3) * Math.sin(x * 0.0083 + 0.4);
      return {
        x, y: h + 6 - (1 - z) * 26, len: (26 + noise(i, 2) * 44) * (0.45 + 0.85 * tuft) * (0.75 + z * 0.4),
        lean: (noise(i, 5) - 0.42) * 0.55, k: 1.7 + noise(i, 6) * 1.8, p: noise(i, 3), q: noise(i, 4) * 6,
        c: cols[Math.min(4, Math.floor(z * 3 + noise(i, 7) * 2.4))],
      };
    });
  };
  const draw = (ms) => {
    const t = ms / 1000;
    g.clearRect(0, 0, w, h);
    for (const b of blades) {
      const { x, y, len, k } = b;
      const s = (Math.sin(t * 1.1 - x * 0.012 + b.p) * 0.16 + Math.sin(t * 2.3 + x * 0.03 + b.q) * 0.05 + b.lean) * len;
      g.fillStyle = b.c;
      g.beginPath();
      g.moveTo(x - k, y);
      g.quadraticCurveTo(x - k * 0.5 + s * 0.2, y - len * 0.55, x + s, y - len);
      g.quadraticCurveTo(x + k * 0.9 + s * 0.25, y - len * 0.5, x + k, y);
      g.fill();
    }
  };
  let raf = 0;
  let last = 0;
  const loop = (now) => {
    if (now - last > 32) {
      last = now;
      draw(now);
    }
    raf = requestAnimationFrame(loop);
  };
  // Only the scan page shows the grass clearly, and the live camera needs the power more
  const sync = () => {
    cancelAnimationFrame(raf);
    raf = 0;
    const { view, camera } = document.body.dataset;
    if (!calm.matches && !document.hidden && view === 'scan' && camera !== 'live') raf = requestAnimationFrame(loop);
  };
  plant();
  draw(900);
  sync();
  new ResizeObserver(() => {
    if (c.clientWidth === w) return;
    plant();
    draw(900);
  }).observe(c);
  document.addEventListener('visibilitychange', sync);
  calm.addEventListener('change', sync);
  new MutationObserver(sync).observe(document.body, { attributes: true, attributeFilter: ['data-view', 'data-camera'] });
}

// ── Mirror app state onto <body> for the stylesheet ─────────────────────────

function mirrorState() {
  const { dataset } = document.body;
  const panels = [...document.querySelectorAll('.tab-panel')];
  const rig = document.getElementById('bubbleRig');
  const set = (key, value) => {
    if (dataset[key] !== value) dataset[key] = value;
  };
  const read = () => {
    set('view', panels.find((p) => !p.hidden)?.id.replace('tab-', '') || 'scan');
    set('camera', rig?.dataset.camera || 'idle');
  };
  read();
  const watch = new MutationObserver(read);
  panels.forEach((p) => watch.observe(p, { attributes: true, attributeFilter: ['hidden'] }));
  if (rig) watch.observe(rig, { attributes: true, attributeFilter: ['data-camera'] });
}

mirrorState();
document.querySelectorAll('.dock').forEach(initDock);
initPress();
initPops();
initMotes();
initGrass();
