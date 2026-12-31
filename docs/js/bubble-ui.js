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

// ── Menu bubble: floats over to the new tab and settles ─────────────────────

function initDock(dock) {
  const bubble = dock.querySelector('.dock-bubble');
  const buttons = [...dock.querySelectorAll('[data-tab]')];
  let at = null;
  let flight = null;

  const place = (animate) => {
    const btn = buttons.find((b) => b.classList.contains('is-active'));
    if (!btn || !btn.offsetWidth) return;
    const to = { x: btn.offsetLeft, y: btn.offsetTop, w: btn.offsetWidth, h: btn.offsetHeight };
    const from = at;
    if (from && from.x === to.x && from.w === to.w && from.y === to.y) return;

    // If it is still in the air, carry on from where it is
    let start = from;
    if (flight && flight.playState === 'running') {
      const r = bubble.getBoundingClientRect();
      const d = dock.getBoundingClientRect();
      start = { x: r.left - d.left, y: r.top - d.top, w: r.width, h: r.height };
    }
    flight?.cancel();
    at = to;
    bubble.style.width = `${to.w}px`;
    bubble.style.height = `${to.h}px`;
    bubble.style.transform = `translate(${to.x}px, ${to.y}px)`;
    if (!animate || !start || calm.matches || !bubble.animate) return;

    const far = Math.abs(to.x - start.x) / Math.max(1, to.w);
    const lift = Math.min(16, 8 + far * 3);
    const step = (k, up, sx, sy) => {
      const w = start.w + (to.w - start.w) * k;
      const x = start.x + (to.x - start.x) * k + (w - to.w) / 2;
      return `translate(${x}px, ${to.y - up}px) scale(${(w / to.w) * sx}, ${sy})`;
    };
    flight = bubble.animate(
      [
        { transform: step(0, 0, 1, 1), easing: 'ease-in' },
        { transform: step(0.06, lift * 0.6, 0.9, 1.05), offset: 0.16, easing: 'cubic-bezier(0.45, 0, 0.35, 1)' },
        { transform: step(0.9, lift, 0.97, 0.93), offset: 0.7, easing: 'ease-in-out' },
        { transform: step(1.015, -1, 1.06, 0.92), offset: 0.85, easing: 'ease-out' },
        { transform: step(1, 0, 0.98, 1.03), offset: 0.94 },
        { transform: step(1, 0, 1, 1) },
      ],
      { duration: 760 + Math.min(3, far) * 130 }
    );
  };

  place(false);
  const watch = new MutationObserver(() => place(true));
  buttons.forEach((b) => watch.observe(b, { attributes: true, attributeFilter: ['class'] }));
  new ResizeObserver(() => {
    at = null;
    place(false);
  }).observe(dock);
}

// ── Pops: a ring of film that breaks into droplets ──────────────────────────

const COLOURS = {
  sun: ['#ffd05a', '#fff3c4', '#ffb52e', '#ffe9a8'],
  film: ['#ffffff', '#bfe4ff', '#ffc9de', '#ffe2ad'],
};
let fx = null;

function pop(rect, tone = 'sun', size = 1) {
  if (calm.matches || !rect?.width) return;
  if (!fx) {
    const canvas = document.createElement('canvas');
    canvas.className = 'fx-canvas';
    canvas.setAttribute('aria-hidden', 'true');
    document.body.append(canvas);
    fx = { canvas, g: canvas.getContext('2d'), bits: [], raf: 0, last: 0 };
  }
  const d = Math.min(2, devicePixelRatio || 1);
  fx.canvas.width = innerWidth * d;
  fx.canvas.height = innerHeight * d;
  fx.d = d;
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
  if (!fx.raf) {
    fx.last = performance.now();
    fx.raf = requestAnimationFrame(drawPops);
  }
}

function drawPops(now) {
  const { g, d, canvas } = fx;
  const dt = Math.min(0.04, (now - fx.last) / 1000);
  fx.last = now;
  g.setTransform(d, 0, 0, d, 0, 0);
  g.clearRect(0, 0, canvas.width, canvas.height);
  fx.bits = fx.bits.filter((b) => (b.age += dt) < b.life);
  for (const b of fx.bits) {
    const k = b.age / b.life;
    if (b.kind === 'ring') {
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
      const btn = e.target.closest?.('[data-qaction="add-to-portfolio"], #addAllHighConfBtn');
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
initPops();
initMotes();
initGrass();
