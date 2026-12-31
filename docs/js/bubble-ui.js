/**
 * Big Bubble motion layer: scenery, the floating menu bubble, and pops.
 *
 * Decoration only. It watches the DOM that app.js already updates (active tab, camera state) and never
 * changes app state, so the app works the same if this file fails to load.
 */

const calm = matchMedia('(prefers-reduced-motion: reduce)');
const isCompactMobile = matchMedia('(max-width: 899px), (pointer: coarse)');
const noise = (i, k) => {
  const s = Math.sin(i * 127.1 + k * 311.7) * 43758.5453;
  return s - Math.floor(s);
};

// ── Menu: a soft bar with a soft bubble in it ───────────────────────────────
//
// Both are simulated soap film. Each outline is a ring of points joined like a loop of string: a push at one spot
// travels round the edge as a ripple and dies away. The bubble's middle rides on springs, so it speeds up, lifts,
// settles crisply, and auto-sleeps at 0% idle CPU/GPU once velocities settle. Real buttons never move (only their
// icons and labels do), so hit targets stay rock-steady.

class Film {
  constructor(points) {
    this.n = points;
    this.w = 0;
    this.h = 0;
    this.hasBase = false;
    // Pre-allocated scratch and geometry buffers (zero per-frame allocations)
    this.bx = new Float32Array(points);
    this.by = new Float32Array(points);
    this.nx = new Float32Array(points);
    this.ny = new Float32Array(points);
    this.px = new Float32Array(points);
    this.py = new Float32Array(points);
    this.u = new Float32Array(points); // radial displacement outside resting place, in px
    this.v = new Float32Array(points);
    this.f = new Float32Array(points);
  }

  /** Resting outline of a w x h pill round 0,0. Point 0 is the middle of the top edge, then clockwise. */
  rest(w, h) {
    if (this.hasBase && this.w === w && this.h === h) return;
    this.w = w;
    this.h = h;
    this.hasBase = true;
    const { n, bx, by, nx, ny } = this;
    const r = Math.min(w, h) / 2;
    const flat = Math.max(0, w - 2 * r);
    const halfFlat = flat * 0.5;
    const arc = Math.PI * r;
    const total = 2 * flat + 2 * arc;
    for (let i = 0; i < n; i++) {
      let d = (i / n) * total;
      if (d < halfFlat) {
        bx[i] = d;
        by[i] = -r;
        nx[i] = 0;
        ny[i] = -1;
      } else if ((d -= halfFlat) < arc) {
        const a = -Math.PI * 0.5 + d / r;
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        bx[i] = halfFlat + ca * r;
        by[i] = sa * r;
        nx[i] = ca;
        ny[i] = sa;
      } else if ((d -= arc) < flat) {
        bx[i] = halfFlat - d;
        by[i] = r;
        nx[i] = 0;
        ny[i] = 1;
      } else if ((d -= flat) < arc) {
        const a = Math.PI * 0.5 + d / r;
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        bx[i] = -halfFlat + ca * r;
        by[i] = sa * r;
        nx[i] = ca;
        ny[i] = sa;
      } else {
        bx[i] = -halfFlat + (d - arc);
        by[i] = -r;
        nx[i] = 0;
        ny[i] = -1;
      }
    }
  }

  /** A push near x,y (relative to the middle). Negative presses the film in. */
  poke(x, y, speed, reach) {
    if (!this.hasBase) return;
    const { n, bx, by, v } = this;
    const invR2 = 1 / (reach * reach);
    for (let i = 0; i < n; i++) {
      const dx = bx[i] - x;
      const dy = by[i] - y;
      const d = (dx * dx + dy * dy) * invR2;
      if (d < 6) v[i] += speed * Math.exp(-d);
    }
  }

  step(dt, ax, ay) {
    if (!this.hasBase) return;
    const { n, u, v, f, nx, ny } = this;
    const kLap = 1800;
    const kRest = 85;
    const cDamp = 7.5;
    const cLap = 14;
    let mean = 0;
    for (let i = 0; i < n; i++) {
      const a = i === 0 ? n - 1 : i - 1;
      const b = i === n - 1 ? 0 : i + 1;
      f[i] =
        kLap * (u[a] - 2 * u[i] + u[b]) -
        kRest * u[i] -
        cDamp * v[i] +
        cLap * (v[a] - 2 * v[i] + v[b]) -
        (ax * nx[i] + ay * ny[i]);
    }
    for (let i = 0; i < n; i++) {
      const vi = v[i] + f[i] * dt;
      v[i] = vi;
      let ui = u[i] + vi * dt;
      if (ui > 9) ui = 9;
      else if (ui < -9) ui = -9;
      u[i] = ui;
      mean += ui;
    }
    mean /= n; // the air inside keeps its volume
    for (let i = 0; i < n; i++) u[i] -= mean;
  }

  isSettled(uEps, vEps) {
    const { n, u, v } = this;
    for (let i = 0; i < n; i++) {
      if (Math.abs(u[i]) >= uEps || Math.abs(v[i]) >= vEps) return false;
    }
    return true;
  }

  zero() {
    this.u.fill(0);
    this.v.fill(0);
    this.f.fill(0);
  }

  /** Traces the outline as one smooth closed curve using pre-allocated buffers. */
  trace(g) {
    const { n, bx, by, nx, ny, u, px, py } = this;
    for (let i = 0; i < n; i++) {
      const o = u[i];
      px[i] = bx[i] + nx[i] * o;
      py[i] = by[i] + ny[i] * o;
    }
    g.beginPath();
    g.moveTo((px[n - 1] + px[0]) * 0.5, (py[n - 1] + py[0]) * 0.5);
    for (let i = 0; i < n; i++) {
      const next = i === n - 1 ? 0 : i + 1;
      g.quadraticCurveTo(px[i], py[i], (px[i] + px[next]) * 0.5, (py[i] + py[next]) * 0.5);
    }
    g.closePath();
  }
}

const FILM = ['#ff9ed0', '#ffc98a', '#fff2a0', '#9df2c4', '#86d8ff', '#b9a6ff', '#ff9ed0'];
const PAD = 44; // room round the bar for the bubble to rise into
const DOCK_POS_EPS = 0.08;
const DOCK_VEL_EPS = 0.05;
const DOCK_SLEEP_MS = 180;

function initDock(dock) {
  const still = dock.querySelector('.dock-bubble');
  const buttons = [...dock.querySelectorAll('[data-tab]')];
  const isBottomDock = dock.classList.contains('dock-bottom');
  const isSimpleMode = () => isBottomDock || isCompactMobile.matches;
  const canFluid = () => !isSimpleMode() && !calm.matches;

  let canvas = null;
  let g = null;
  let bar = null;
  let orb = null;
  let fluidUnavailable = false;
  let fluidListenersBound = false;
  let size = null;       // { w, h, d }
  let dockRect = null;   // { left, top } cached outside rAF
  let btnLayout = [];    // [{ el, children, x, y, w, h, lastY }]
  let barCache = null;   // { key, top, ends }
  let orbCache = null;   // { key, sun, pool, film }
  let me = null;         // bubble position, velocity, width
  let goal = null;
  let away = false;      // travelling to a new tab
  let shed = 0;
  let raf = 0;
  let last = 0;
  let quietMs = 0;
  let badgeRaf = 0;

  const active = () => btnLayout.find((item) => item.el.classList.contains('is-active') && item.w > 0);

  const refreshDockRect = () => {
    if (!size) return;
    const box = dock.getBoundingClientRect();
    dockRect = { left: box.left, top: box.top };
  };

  // Touching the bar dents it; a passing cursor ruffles it (desktop fine-pointer top dock only)
  const local = (e) => {
    if (!dockRect) refreshDockRect();
    return [e.clientX - dockRect.left - size.w * 0.5, e.clientY - dockRect.top - size.h * 0.5];
  };

  const ensureFluid = () => {
    if (!canFluid() || fluidUnavailable) return false;
    if (!canvas) {
      const nextCanvas = document.createElement('canvas');
      const nextCtx = nextCanvas.getContext?.('2d') || null;
      if (!nextCtx) {
        fluidUnavailable = true;
        return false;
      }
      canvas = nextCanvas;
      g = nextCtx;
      canvas.className = 'dock-film dock-canvas';
      canvas.setAttribute('aria-hidden', 'true');
      dock.prepend(canvas);
      bar = new Film(96);
      orb = new Film(56);
    }
    if (!fluidListenersBound) {
      fluidListenersBound = true;
      dock.addEventListener('pointerenter', () => {
        if (canFluid()) refreshDockRect();
      }, { passive: true });
      dock.addEventListener('pointerdown', (e) => {
        if (!canFluid() || !size || !me || !bar || !orb || e.pointerType === 'touch') return;
        refreshDockRect();
        const [x, y] = local(e);
        bar.poke(x, (Math.sign(y) || -1) * size.h * 0.5, -155, 38);
        orb.poke(x + size.w * 0.5 - me.x, y, -185, 32);
        wake();
      }, { passive: true });
      dock.addEventListener('pointermove', (e) => {
        if (!canFluid() || !size || !me || !bar || !orb || e.pointerType !== 'mouse') return;
        const move = Math.abs(e.movementX) + Math.abs(e.movementY);
        if (!move) return;
        const [x, y] = local(e);
        const push = Math.min(24, move);
        bar.poke(x, y, push * 0.5, 32);
        orb.poke(x + size.w * 0.5 - me.x, y, push * 0.95, 24);
        wake();
      }, { passive: true });
      dock.addEventListener('click', () => {
        if (canFluid() && size && me) wake();
      }, { passive: true });
      dock.addEventListener('focusin', (e) => {
        if (!canFluid() || !size || !me || !bar) return;
        const btn = e.target.closest?.('[data-tab]');
        const item = btn && btnLayout.find((entry) => entry.el === btn);
        if (item) {
          bar.poke(item.x - size.w * 0.5, -size.h * 0.5, 70, 36);
          wake();
        }
      });
      addEventListener('scroll', () => { dockRect = null; }, { passive: true });
    }
    return true;
  };

  const ensureBarGradients = (w, h, d) => {
    const key = `${w}x${h}x${d}`;
    if (barCache && barCache.key === key) return barCache;
    const top = g.createLinearGradient(0, -h * 0.5, 0, h * 0.5);
    top.addColorStop(0, 'rgba(255,255,255,0.92)');
    top.addColorStop(0.45, 'rgba(255,255,255,0)');
    top.addColorStop(0.75, 'rgba(255,205,150,0)');
    top.addColorStop(1, 'rgba(255,196,130,0.34)');
    const ends = g.createLinearGradient(-w * 0.5, 0, w * 0.5, 0);
    const reach = Math.min(0.28, 32 / Math.max(1, w));
    ends.addColorStop(0, 'rgba(150,212,255,0.48)');
    ends.addColorStop(reach, 'rgba(150,212,255,0)');
    ends.addColorStop(1 - reach, 'rgba(255,170,206,0)');
    ends.addColorStop(1, 'rgba(255,170,206,0.48)');
    barCache = { key, top, ends };
    return barCache;
  };

  const ensureOrbGradients = (bw, bh, d) => {
    const key = `${bw}x${bh}x${d}`;
    if (orbCache && orbCache.key === key) return orbCache;
    const sun = g.createLinearGradient(0, -bh * 0.5, 0, bh * 0.5);
    sun.addColorStop(0, '#ffe69a');
    sun.addColorStop(0.42, '#ffd05c');
    sun.addColorStop(1, '#f8b032');
    const pool = g.createRadialGradient(bw * 0.16, bh * 0.62, 0, bw * 0.16, bh * 0.62, bw * 0.42);
    pool.addColorStop(0, 'rgba(255,243,176,0.92)');
    pool.addColorStop(1, 'rgba(255,243,176,0)');
    const film = g.createConicGradient ? g.createConicGradient(3.5, 0, 0) : null;
    if (film) FILM.forEach((c, i) => film.addColorStop(i / 6, c));
    orbCache = { key, sun, pool, film: film || '#fff2a0' };
    return orbCache;
  };

  // Lightweight GPU-composited CSS bubble slide used on mobile/touch, bottom dock, reduced motion, or without canvas.
  const park = () => {
    const item = active();
    if (!item || !still) return;
    still.style.width = `${item.w}px`;
    still.style.height = `${item.h}px`;
    still.style.transform = `translate3d(${item.x - item.w * 0.5}px, ${item.y - item.h * 0.5}px, 0)`;
  };

  const clearButtonTransforms = () => {
    for (let i = 0; i < btnLayout.length; i++) {
      const item = btnLayout[i];
      if (item.lastY !== 0) {
        item.lastY = 0;
        const kids = item.children;
        for (let j = 0; j < kids.length; j++) kids[j].style.transform = '';
      }
    }
  };

  const stop = () => {
    if (raf) {
      cancelAnimationFrame(raf);
      raf = 0;
    }
  };

  // Only place where layout metrics are read — never called inside draw() or rAF tick()
  const measure = (preserveMotion = false) => {
    const w = dock.offsetWidth;
    const h = dock.offsetHeight;
    if (!w || !h) {
      size = null;
      dockRect = null;
      btnLayout = [];
      return false;
    }
    const soft = ensureFluid();
    const d = Math.min(2, devicePixelRatio || 1);
    const resized = !size || size.w !== w || size.h !== h || size.d !== d;
    size = { w, h, d };
    if (soft) {
      refreshDockRect();
    } else {
      dockRect = null;
    }

    const prevLastY = new Map(btnLayout.map((item) => [item.el, item.lastY]));
    btnLayout = buttons.map((el) => {
      const bw = el.offsetWidth;
      const bh = el.offsetHeight;
      return {
        el,
        children: [...el.children],
        x: el.offsetLeft + bw * 0.5,
        y: el.offsetTop + bh * 0.5,
        w: bw,
        h: bh,
        lastY: prevLastY.get(el) || 0,
      };
    });

    if (soft) {
      const targetCw = Math.round((w + PAD * 2) * d);
      const targetCh = Math.round((h + PAD * 2) * d);
      if (resized || !bar.hasBase || canvas.width !== targetCw || canvas.height !== targetCh) {
        canvas.width = targetCw;
        canvas.height = targetCh;
        canvas.style.width = `${w + PAD * 2}px`;
        canvas.style.height = `${h + PAD * 2}px`;
        bar.rest(w, h);
        barCache = null;
        orbCache = null;
        ensureBarGradients(w, h, d);
      }
    }

    const item = active();
    if (item) {
      goal = { x: item.x, y: item.y, w: item.w, h: item.h };
      if (!me || !preserveMotion) {
        me = { x: goal.x, y: 0, w: goal.w, vx: 0, vy: 0, vw: 0 };
        bar?.zero();
        orb?.zero();
        away = false;
      }
      if (soft) {
        orb.rest(goal.w, goal.h);
        ensureOrbGradients(goal.w, goal.h, d);
      }
    }
    return Boolean(me);
  };

  const applyButtonRide = (bx, my, forceZero = false) => {
    for (let i = 0; i < btnLayout.length; i++) {
      const item = btnLayout[i];
      let y = 0;
      if (!forceZero && item.w > 0 && my !== 0) {
        const near = Math.max(0, 1 - Math.abs(item.x - bx) / (item.w * 0.75));
        y = near * my * 0.75;
        if (Math.abs(y) < 0.05) y = 0;
      }
      if (Math.abs(y - item.lastY) > 0.05 || (y === 0 && item.lastY !== 0)) {
        item.lastY = y;
        const tf = y === 0 ? '' : `translate3d(0, ${y.toFixed(2)}px, 0)`;
        const kids = item.children;
        for (let j = 0; j < kids.length; j++) {
          kids[j].style.transform = tf;
        }
      }
    }
  };

  const isSettled = () => {
    if (!bar || !orb) return true;
    if (away || !me || !goal) return false;
    if (
      Math.abs(goal.x - me.x) >= DOCK_POS_EPS ||
      Math.abs(me.y) >= DOCK_POS_EPS ||
      Math.abs(goal.w - me.w) >= DOCK_POS_EPS ||
      Math.abs(me.vx) >= DOCK_VEL_EPS ||
      Math.abs(me.vy) >= DOCK_VEL_EPS ||
      Math.abs(me.vw) >= DOCK_VEL_EPS
    ) {
      return false;
    }
    if (!bar.isSettled(DOCK_POS_EPS, DOCK_VEL_EPS) || !orb.isSettled(DOCK_POS_EPS, DOCK_VEL_EPS)) {
      return false;
    }
    for (let i = 0; i < btnLayout.length; i++) {
      if (Math.abs(btnLayout[i].lastY) >= DOCK_POS_EPS) return false;
    }
    return true;
  };

  const land = () => {
    away = false;
    me.vy += 55;
    bar.poke(goal.x - size.w * 0.5, -size.h * 0.5, -140, 48);
    bar.poke(goal.x - size.w * 0.5, size.h * 0.5, 120, 48);
    if (dockRect) {
      blow(dockRect.left + goal.x - goal.w * 0.36, dockRect.top + goal.y + goal.h * 0.34, 2);
      blow(dockRect.left + goal.x + goal.w * 0.36, dockRect.top + goal.y + goal.h * 0.34, 2);
    }
  };

  const advance = (dt) => {
    const far = goal.x - me.x;
    const kx = 110;
    const cx = 16.5;
    const ky = 120;
    const cy = 14.5;
    const kw = 120;
    const cw = 18;
    const ax = kx * far - cx * me.vx;
    // Rises like a bubble while there is distance to cover, then sinks back in
    const lift = away ? -Math.min(1, Math.abs(far) / 46) * 14 : 0;
    const ay = ky * (lift - me.y) - cy * me.vy;
    me.vx += ax * dt;
    me.x += me.vx * dt;
    me.vy += ay * dt;
    me.y += me.vy * dt;
    me.vw += (kw * (goal.w - me.w) - cw * me.vw) * dt;
    me.w += me.vw * dt;
    const cap = (v) => (v > 1500 ? 1500 : v < -1500 ? -1500 : v);
    orb.step(dt, cap(ax * 0.24), cap(ay * 0.42));
    bar.step(dt, 0, 0);
    if (away && Math.abs(far) < goal.w * 0.16) land();
    if (away) bar.poke(me.x - size.w * 0.5, -size.h * 0.5, (-me.y * 16 + Math.abs(me.vx) * 0.1) * dt, 34);
  };

  const draw = (settled = false) => {
    if (!canFluid() || !size || !me || !goal || !g || !bar || !orb) return;
    const { w, h, d } = size;
    const barGrads = ensureBarGradients(w, h, d);
    const bw = goal.w;
    const bh = goal.h;
    const orbGrads = ensureOrbGradients(bw, bh, d);

    g.setTransform(d, 0, 0, d, 0, 0);
    g.clearRect(0, 0, w + PAD * 2, h + PAD * 2);

    // The bar — crisp opaque-frosted glass fill with subtle rim (zero canvas blur filter)
    g.save();
    g.translate(PAD + w * 0.5, PAD + h * 0.5);
    bar.trace(g);
    g.fillStyle = 'rgba(255, 248, 239, 0.94)';
    g.fill();
    g.save();
    g.clip();
    g.fillStyle = barGrads.top;
    g.fillRect(-w, -h, w * 2, h * 2);
    g.fillStyle = barGrads.ends;
    g.fillRect(-w, -h, w * 2, h * 2);
    g.lineWidth = 3;
    g.strokeStyle = 'rgba(255, 255, 255, 0.92)';
    g.stroke();
    g.restore();
    g.lineWidth = 1;
    g.strokeStyle = 'rgba(90, 70, 130, 0.14)';
    g.stroke();
    g.restore();

    // The bubble — stretches along its path and preserves volume
    const speed = settled ? 0 : Math.min(0.2, Math.abs(me.vx) / 2600);
    const lean = settled ? 0 : Math.max(-0.1, Math.min(0.1, me.vx * me.vy * 0.0000022));
    const bx = me.x;
    const by = goal.y + me.y;
    const sx = (me.w / bw) * (1 + speed);
    const sy = (1 - speed * 0.72) * (away ? 0.95 : 1);

    g.save();
    g.translate(PAD + bx, PAD + by);
    if (lean !== 0) g.rotate(lean);
    if (sx !== 1 || sy !== 1) g.scale(sx, sy);
    orb.rest(bw, bh);
    orb.trace(g);
    g.fillStyle = orbGrads.sun;
    g.fill();
    g.save();
    g.clip();
    g.fillStyle = orbGrads.pool;
    g.fillRect(-bw, -bh, bw * 2, bh * 2);
    g.globalAlpha = 0.68;
    g.lineWidth = 5;
    g.strokeStyle = orbGrads.film;
    g.stroke();
    g.globalAlpha = 1;
    g.lineWidth = 1.5;
    g.strokeStyle = 'rgba(255, 255, 255, 0.85)';
    g.stroke();
    // Reflections slide subtly against horizontal movement
    const slip = settled ? 0 : Math.max(-7, Math.min(7, -me.vx * 0.014));
    g.fillStyle = 'rgba(255, 255, 255, 0.92)';
    g.beginPath();
    g.ellipse(-bw * 0.5 + bh * 0.42 + bw * 0.06 + slip, -bh * 0.31, Math.min(bw * 0.14, 22), bh * 0.075, -0.07, 0, Math.PI * 2);
    g.fill();
    g.beginPath();
    g.ellipse(bw * 0.5 - bh * 0.36 + slip * 0.6, bh * 0.31, bh * 0.09, bh * 0.045, -0.35, 0, Math.PI * 2);
    g.fill();
    g.restore();
    // Crisp non-blurred warm amber edge separation
    g.lineWidth = 1;
    g.strokeStyle = 'rgba(155, 92, 24, 0.24)';
    g.stroke();
    g.restore();

    applyButtonRide(bx, me.y, settled);
  };

  const tick = (now) => {
    raf = 0;
    if (!canFluid() || !g || !size || !me || !goal || !bar || !orb || document.hidden) return;
    const dtMs = Math.max(0, Math.min(50, now - last));
    const dt = dtMs * 0.001;
    last = now;

    for (let left = dt; left > 0; left -= 1 / 120) {
      advance(Math.min(left, 1 / 120));
    }

    if (away && Math.abs(me.vx) > 60 && (shed += dt) > 0.12 && dockRect) {
      shed = 0;
      blow(dockRect.left + me.x - Math.sign(me.vx) * me.w * 0.4, dockRect.top + goal.y + me.y + goal.h * 0.3, 1);
    }

    if (isSettled()) {
      quietMs += dtMs;
      if (quietMs >= DOCK_SLEEP_MS) {
        me.x = goal.x;
        me.y = 0;
        me.w = goal.w;
        me.vx = 0;
        me.vy = 0;
        me.vw = 0;
        bar.zero();
        orb.zero();
        draw(true);
        return; // auto-sleep: 0% idle CPU/GPU
      }
    } else {
      quietMs = 0;
    }

    draw(false);
    raf = requestAnimationFrame(tick);
  };

  const wake = () => {
    if (!canFluid() || !g || !size || !me || !bar || !orb || document.hidden) return;
    quietMs = 0;
    if (raf) return;
    last = performance.now();
    raf = requestAnimationFrame(tick);
  };

  const send = () => {
    if (!size) measure(false);
    const item = active();
    if (!dock.classList.contains('is-fluid') || !canFluid()) {
      park();
      return;
    }
    if (!item || !me || !size || !bar || !orb) return;
    if (Math.abs(item.x - goal.x) < 1 && Math.abs(item.w - goal.w) < 1) return;
    refreshDockRect();
    goal = { x: item.x, y: item.y, w: item.w, h: item.h };
    away = true;
    shed = 0;
    me.vy -= 92; // lifts off
    bar.poke(me.x - size.w * 0.5, -size.h * 0.5, 115, 44);
    wake();
  };

  const reset = () => {
    stop();
    if (badgeRaf) {
      cancelAnimationFrame(badgeRaf);
      badgeRaf = 0;
    }
    const ok = measure(false);
    park();
    const fluid = canFluid() && Boolean(g) && ok;
    if (fluid) {
      dock.classList.add('is-fluid');
      draw(true);
    } else {
      dock.classList.remove('is-fluid');
      clearButtonTransforms();
      if (canvas && (canvas.width || canvas.height)) {
        canvas.width = 0;
        canvas.height = 0;
      }
    }
  };

  const handleBadgeMutation = () => {
    if (!size || badgeRaf) return;
    badgeRaf = requestAnimationFrame(() => {
      badgeRaf = 0;
      if (!size) return;
      const ok = measure(true);
      const fluid = dock.classList.contains('is-fluid') && canFluid() && Boolean(g) && ok;
      if (fluid) {
        draw(false);
        wake();
      } else {
        park();
      }
    });
  };

  reset();

  const classWatch = new MutationObserver(send);
  buttons.forEach((b) => classWatch.observe(b, { attributes: true, attributeFilter: ['class'] }));

  const badges = dock.querySelectorAll('[data-queue-badge], [data-portfolio-badge], .nav-badge, .mnav-badge');
  if (badges.length) {
    const badgeWatch = new MutationObserver(handleBadgeMutation);
    badges.forEach((badge) =>
      badgeWatch.observe(badge, { attributes: true, attributeFilter: ['hidden', 'class'], childList: true, characterData: true, subtree: true })
    );
  }

  new ResizeObserver((entries) => {
    const entry = entries[0];
    if (!entry) return;
    const cr = entry.contentRect;
    if (!cr.width || !cr.height) {
      if (size) reset();
      return;
    }
    const bb = entry.borderBoxSize?.[0];
    const rw = Math.round(bb ? bb.inlineSize : cr.width + cr.left * 2);
    const rh = Math.round(bb ? bb.blockSize : cr.height + cr.top * 2);
    const d = Math.min(2, devicePixelRatio || 1);
    if (size && size.w === rw && size.h === rh && size.d === d) return;
    reset();
  }).observe(dock);
  addEventListener('orientationchange', reset, { passive: true });
  document.fonts?.ready?.then(reset);
  calm.addEventListener?.('change', reset);
  isCompactMobile.addEventListener?.('change', reset);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stop();
    else if (canFluid() && dock.classList.contains('is-fluid') && !isSettled()) wake();
  });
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
    const g = canvas.getContext?.('2d');
    if (!g) return false;
    canvas.className = 'fx-canvas';
    canvas.setAttribute('aria-hidden', 'true');
    document.body.append(canvas);
    fx = { canvas, g, bits: [], raf: 0, last: 0, d: 0 };
  }
  const d = Math.min(2, devicePixelRatio || 1);
  if (fx.canvas.width !== Math.round(innerWidth * d) || fx.canvas.height !== Math.round(innerHeight * d)) {
    fx.canvas.width = Math.round(innerWidth * d);
    fx.canvas.height = Math.round(innerHeight * d);
  }
  fx.d = d;
  return true;
}

function clearFx() {
  if (!fx) return;
  if (fx.raf) {
    cancelAnimationFrame(fx.raf);
    fx.raf = 0;
  }
  fx.bits.length = 0;
  fx.canvas.width = 0;
  fx.canvas.height = 0;
  fx.canvas.remove();
  fx = null;
}

calm.addEventListener?.('change', () => {
  if (calm.matches) clearFx();
});
isCompactMobile.addEventListener?.('change', () => {
  if (isCompactMobile.matches) clearFx();
});

function runFx() {
  if (!fx || fx.raf) return;
  fx.last = performance.now();
  fx.raf = requestAnimationFrame(drawPops);
}

/** A few tiny bubbles that float up and go. */
function blow(x, y, count) {
  if (calm.matches || isCompactMobile.matches) return;
  if (!openFx()) return;
  for (let i = 0; i < count; i++) {
    fx.bits.push({ kind: 'bubble', x: x + (Math.random() - 0.5) * 16, y, vx: (Math.random() - 0.5) * 30, vy: -26 - Math.random() * 44, r: 3 + Math.random() * 5.5, sway: Math.random() * 6, age: 0, life: 0.7 + Math.random() * 0.6 });
  }
  runFx();
}

function pop(rect, tone = 'sun', size = 1) {
  if (calm.matches || isCompactMobile.matches) return;
  if (!rect?.width) return;
  if (!openFx()) return;
  const cx = rect.left + rect.width * 0.5;
  const cy = rect.top + rect.height * 0.5;
  const rx = rect.width * 0.5;
  const ry = rect.height * 0.5;
  const pal = COLOURS[tone];
  fx.bits.push({ kind: 'ring', x: cx, y: cy, rx, ry, age: 0, life: 0.3, c: pal[1] });
  const n = Math.round(22 * size);
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2 + Math.random() * 0.25;
    const v = (90 + Math.random() * 180) * Math.sqrt(size);
    fx.bits.push({
      kind: 'drop', x: cx + Math.cos(a) * rx, y: cy + Math.sin(a) * ry, vx: Math.cos(a) * v, vy: Math.sin(a) * v - 60,
      r: 2 + Math.random() * 4.5 * size, age: 0, life: 0.4 + Math.random() * 0.35, c: pal[i % pal.length],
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
  g.arc(x, y, r, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = '#ffffff';
  g.beginPath();
  g.ellipse(x - r * 0.38, y - r * 0.42, r * 0.26, r * 0.15, -0.7, 0, Math.PI * 2);
  g.fill();
  g.beginPath();
  g.arc(x + r * 0.42, y + r * 0.44, r * 0.09, 0, Math.PI * 2);
  g.fill();
}

function drawPops(now) {
  if (!fx || calm.matches || isCompactMobile.matches) {
    clearFx();
    return;
  }
  const { g, d, canvas } = fx;
  const dt = Math.max(0, Math.min(0.04, (now - fx.last) * 0.001));
  fx.last = now;
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, canvas.width, canvas.height);
  g.setTransform(d, 0, 0, d, 0, 0);
  fx.bits = fx.bits.filter((b) => (b.age += dt) < b.life);
  for (let idx = 0; idx < fx.bits.length; idx++) {
    const b = fx.bits[idx];
    const k = b.age / b.life;
    if (b.kind === 'bubble') {
      b.x += (b.vx + Math.sin(b.age * 7 + b.sway) * 22) * dt;
      b.y += b.vy * dt;
      const swell = k > 0.86 ? 1 + (k - 0.86) * 4 : Math.min(1, 0.05 + b.age * 9);
      g.globalAlpha = k > 0.86 ? (1 - k) / 0.14 : 1;
      drawBubble(g, b.x, b.y, b.r * swell);
    } else if (b.kind === 'ring') {
      const grow = 1 + 0.32 * (1 - (1 - k) ** 3);
      g.globalAlpha = 1 - k;
      g.strokeStyle = b.c;
      g.lineWidth = 6.5 * (1 - k) + 1;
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
      g.arc(b.x, b.y, r, 0, Math.PI * 2);
      g.fill();
      g.fillStyle = '#ffffff';
      g.beginPath();
      g.arc(b.x - r * 0.3, b.y - r * 0.3, r * 0.3, 0, Math.PI * 2);
      g.fill();
    }
  }
  g.globalAlpha = 1;
  fx.raf = fx.bits.length ? requestAnimationFrame(drawPops) : 0;
  if (!fx.raf) {
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, canvas.width, canvas.height);
  }
}

// ── Press feel: crisp pre-computed tactile bounce (zero per-tap allocations) ─

const PRESSABLE = '.btn, .icon-btn, .engine-pill, .total-chip, .orbit, .stop-bubble, .start-bubble, .shutter-btn, .cond-btn, .alt-pill, .toggle-chip, .deep-link, .chip-checkbox, .nav-btn, .mnav-btn, .qty-stepper button, .search-result-btn, .switch-row, .checkbox-row, .cl-btn, .cl-seg-btn, .cl-tube-btn, .cl-defect-chip, .cl-hotspot-pin, .cl-knob, .cl-pick, .cl-check-item, .cl-matrix-tier-btn, .cl-modal-close';

const PRESS_AMOUNTS = [0.35, 0.65, 1.0];
const PRESS_SIDES = [-1, 0, 1];
const SQUASH_KF = PRESS_AMOUNTS.map((a) =>
  PRESS_SIDES.map((s) => [
    { scale: '1 1', rotate: '0deg' },
    { scale: `${(1 + 0.045 * a).toFixed(4)} ${(1 - 0.11 * a).toFixed(4)}`, rotate: `${(1.8 * a * s).toFixed(2)}deg` },
  ])
);
const RELEASE_KF = PRESS_AMOUNTS.map((a) =>
  PRESS_SIDES.map((s) => [
    { scale: `${(1 + 0.045 * a).toFixed(4)} ${(1 - 0.11 * a).toFixed(4)}`, rotate: `${(1.8 * a * s).toFixed(2)}deg`, offset: 0 },
    { scale: `${(1 - 0.028 * a).toFixed(4)} ${(1 + 0.055 * a).toFixed(4)}`, rotate: `${(-0.8 * a * s).toFixed(2)}deg`, offset: 0.42 },
    { scale: `${(1 + 0.01 * a).toFixed(4)} ${(1 - 0.018 * a).toFixed(4)}`, rotate: `${(0.25 * a * s).toFixed(2)}deg`, offset: 0.74 },
    { scale: '1 1', rotate: '0deg', offset: 1 },
  ])
);
const SQUASH_OPT = { duration: 85, easing: 'cubic-bezier(0.2, 0.8, 0.3, 1)', fill: 'forwards' };
const RELEASE_OPT = { duration: 170, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' };

function initPress() {
  if (!Element.prototype.animate) return;
  let held = null;

  const sizeBucket = (w) => (w <= 84 ? 2 : w <= 180 ? 1 : 0);
  const sideBucket = (ratio) => (ratio < -0.25 ? 0 : ratio > 0.25 ? 2 : 1);

  document.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'touch' || isCompactMobile.matches || calm.matches) return;
    if (e.pointerType === 'mouse' && e.button) return;
    const el = e.target.closest?.(PRESSABLE);
    if (!el || el.disabled) return;
    held?.press?.cancel();
    const box = el.getBoundingClientRect();
    const sz = sizeBucket(box.width);
    const sd = sideBucket(((e.clientX - box.left) / Math.max(1, box.width) - 0.5) * 2);
    held = { el, sz, sd, press: el.animate(SQUASH_KF[sz][sd], SQUASH_OPT) };
    navigator.vibrate?.(6);
  }, { passive: true });

  const letGo = () => {
    if (!held) return;
    const { el, sz, sd, press } = held;
    held = null;
    if (el.isConnected && !calm.matches && !isCompactMobile.matches) {
      el.animate(RELEASE_KF[sz][sd], RELEASE_OPT);
    }
    press?.cancel();
  };
  addEventListener('pointerup', letGo, { passive: true });
  addEventListener('pointercancel', letGo, { passive: true });
  window.addEventListener('blur', letGo, { passive: true });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) letGo();
  });
  isCompactMobile.addEventListener?.('change', () => {
    if (isCompactMobile.matches) {
      held?.press?.cancel();
      held = null;
    }
  });

  // Keyboard presses arrive as clicks with no pointer
  document.addEventListener('click', (e) => {
    if (e.detail || calm.matches || isCompactMobile.matches) return;
    const el = e.target.closest?.(PRESSABLE);
    if (el && !el.disabled) el.animate(RELEASE_KF[sizeBucket(el.offsetWidth)][1], RELEASE_OPT);
  }, { passive: true });
}

function initPops() {
  const start = document.getElementById('startCameraHeroBtn');
  start?.addEventListener('click', () => {
    if (calm.matches || isCompactMobile.matches) return;
    start.classList.add('is-popping');
    setTimeout(() => pop(start.getBoundingClientRect(), 'sun', 1.3), 110);
    setTimeout(() => start.classList.remove('is-popping'), 190);
  }, { passive: true });
  document.getElementById('shutterBtn')?.addEventListener('click', (e) => {
    if (calm.matches || isCompactMobile.matches) return;
    pop(e.currentTarget.getBoundingClientRect(), 'film', 0.7);
  }, { passive: true });
  // Capture phase: the card is removed from the list by the app's own click handler
  document.addEventListener(
    'click',
    (e) => {
      if (calm.matches || isCompactMobile.matches) return;
      const btn = e.target.closest?.('[data-qaction="add-to-portfolio"], #addAllHighConfBtn, [data-role="apply-recommended"], [data-modal-apply]');
      if (btn && !btn.disabled) pop(btn.getBoundingClientRect(), 'sun', 0.8);
    },
    { capture: true, passive: true }
  );
}

// ── Scenery: batched swaying grass, crisp GPU motes ─────────────────────────

function initMotes() {
  const box = document.getElementById('sceneMotes');
  if (!box) return;
  const syncMotes = () => {
    if (isCompactMobile.matches || calm.matches) {
      if (box.childElementCount) box.replaceChildren();
      return;
    }
    if (box.childElementCount) return;
    const n = innerWidth < 700 ? 12 : 14;
    const frag = document.createDocumentFragment();
    for (let i = 0; i < n; i++) {
      const el = document.createElement('i');
      const bubble = i % 4 === 0;
      const size = bubble ? 13 + noise(i, 1) * 16 : 5 + noise(i, 1) * 8;
      const time = 18 + noise(i, 2) * 18;
      const cls = [];
      if (bubble) cls.push('is-bubble');
      if (i % 2 === 1) cls.push('is-alt');
      if (cls.length) el.className = cls.join(' ');
      el.style.cssText = `left:${(noise(i, 3) * 96 + 2).toFixed(1)}%;width:${size.toFixed(1)}px;height:${size.toFixed(1)}px;animation-duration:${time.toFixed(1)}s;animation-delay:${(-noise(i, 4) * time).toFixed(1)}s`;
      frag.append(el);
    }
    box.append(frag);
  };
  syncMotes();
  isCompactMobile.addEventListener?.('change', syncMotes);
  calm.addEventListener?.('change', syncMotes);
}

function initGrass() {
  const c = document.getElementById('sceneGrass');
  const g = c?.getContext('2d');
  if (!g) return;
  const cols = ['#8f9438', '#b3a83f', '#cfae45', '#e6c55c', '#f5dc86'];
  const STRIDE = 6;
  let buckets = [];
  let w = 0;
  let clearTop = 0;
  const h = 300;

  const plant = (nextW) => {
    w = Math.round(nextW ?? c.clientWidth);
    if (!w) {
      buckets = [];
      return;
    }
    const d = Math.min(1.5, window.devicePixelRatio || 1);
    c.width = Math.round(w * d);
    c.height = Math.round(h * d);
    g.setTransform(d, 0, 0, d, 0, 0);

    const n = Math.min(420, Math.round(w * 0.35));
    const lists = cols.map(() => []);
    let minY = h;
    for (let i = 0; i < n; i++) {
      const z = i / n;
      const x = noise(i, 1) * (w + 40) - 20;
      const tuft = 0.5 + 0.5 * Math.sin(x * 0.021 + 1.3) * Math.sin(x * 0.0083 + 0.4);
      const y = h + 6 - (1 - z) * 26;
      const len = (28 + noise(i, 2) * 44) * (0.48 + 0.85 * tuft) * (0.75 + z * 0.4);
      const lean = (noise(i, 5) - 0.42) * 0.52;
      const k = 2.6 + noise(i, 6) * 2.4;
      const p = noise(i, 3) * 6.283;
      const ci = Math.min(4, Math.floor(z * 3 + noise(i, 7) * 2.4));
      lists[ci].push(x, y, len, lean, k, p);
      const topY = y - len;
      if (topY < minY) minY = topY;
    }
    clearTop = Math.max(0, Math.floor(minY - 6));
    buckets = lists.map((arr) => new Float32Array(arr));
  };

  const draw = (ms) => {
    if (!w || !buckets.length) return;
    const t1 = ms * 0.0011;
    g.clearRect(0, clearTop, w, h - clearTop);

    // Batched into 5 fill() calls (one per color band) instead of ~950 individual draw calls
    for (let ci = 0; ci < buckets.length; ci++) {
      const buf = buckets[ci];
      const lenBuf = buf.length;
      if (!lenBuf) continue;
      g.fillStyle = cols[ci];
      g.beginPath();
      for (let i = 0; i < lenBuf; i += STRIDE) {
        const x = buf[i];
        const y = buf[i + 1];
        const len = buf[i + 2];
        const lean = buf[i + 3];
        const k = buf[i + 4];
        const p = buf[i + 5];
        const s = (Math.sin(t1 - x * 0.012 + p) * 0.18 + lean) * len;
        g.moveTo(x - k, y);
        g.quadraticCurveTo(x - k * 0.5 + s * 0.2, y - len * 0.55, x + s, y - len);
        g.quadraticCurveTo(x + k * 0.9 + s * 0.25, y - len * 0.5, x + k, y);
        g.closePath();
      }
      g.fill();
    }
  };

  let raf = 0;
  let timer = 0;
  const FRAME_MS = 80; // ~12.5fps ambient wind sway: lush slow breeze with minimal BeginMainFrame wakeups
  const canRun = () => {
    const { view, camera } = document.body.dataset;
    return Boolean(w) && !isCompactMobile.matches && !calm.matches && !document.hidden && view === 'scan' && camera !== 'live';
  };
  const scheduleNext = () => {
    if (!canRun() || timer || raf) return;
    timer = setTimeout(() => {
      timer = 0;
      if (canRun()) raf = requestAnimationFrame(step);
    }, FRAME_MS);
  };
  const step = (now) => {
    raf = 0;
    if (!canRun()) return;
    draw(now);
    scheduleNext();
  };
  // Pause grass rAF whenever off Scan tab, live camera, hidden tab, or reduced motion
  const sync = () => {
    if (timer) {
      clearTimeout(timer);
      timer = 0;
    }
    if (raf) {
      cancelAnimationFrame(raf);
      raf = 0;
    }
    if (canRun()) scheduleNext();
  };

  plant();
  draw(900);
  sync();
  new ResizeObserver((entries) => {
    const nextW = Math.round(entries[0]?.contentRect?.width ?? 0);
    if (nextW === w) return;
    plant(nextW);
    draw(900);
    sync();
  }).observe(c);
  document.addEventListener('visibilitychange', sync);
  calm.addEventListener?.('change', sync);
  isCompactMobile.addEventListener?.('change', sync);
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
