/**
 * Card specimens for the Condition Lab: authentic card front/back + true-scale photorealistic vector wear.
 *
 * Units: a real card is 63 x 88 mm, the drawing is 630 x 880, so 10 units = 1 mm. Wear lengths below are in mm
 * and match the sizes quoted on the pins in condition-guide.js. Zero SVG Gaussian blur filters for 60 FPS swaps.
 */

import { SAMPLE_LOOK } from './card-look.js?v=13';

const W = 630;
const H = 880;
const R = 30;
const PAPER = '#fbf8f0';

// ── Small helpers ───────────────────────────────────────────────────────────

function rng(seed) {
  let a = seed * 2654435761;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const f = (n) => Math.round(n * 10) / 10;
const pts = (list) => list.map(([x, y]) => `${f(x)},${f(y)}`).join(' ');

// The card outline as one line, measured clockwise in mm from the start of the top edge
const ARC = (Math.PI / 2) * 3;
const top = (x) => x - 3;
const right = (y) => 57 + ARC + y - 3;
const bottom = (x) => 57 + ARC + 82 + ARC + 60 - x;
const left = (y) => 57 + ARC + 82 + ARC + 57 + ARC + 85 - y;
const CORNER = { tr: 57 + ARC / 2, br: 139 + ARC * 1.5, bl: 196 + ARC * 2.5, tl: 278 + ARC * 3.5 };
const AROUND = 278 + ARC * 4;

function onEdge(mm) {
  let s = ((mm % AROUND) + AROUND) % AROUND;
  const straight = [
    [57, (t) => [R + t * 10, 0, 0, 1], [W - R, R, -90]],
    [82, (t) => [W, R + t * 10, -1, 0], [W - R, H - R, 0]],
    [57, (t) => [W - R - t * 10, H, 0, -1], [R, H - R, 90]],
    [82, (t) => [0, H - R - t * 10, 1, 0], [R, R, 180]],
  ];
  for (const [len, line, [cx, cy, a0]] of straight) {
    if (s <= len) return line(s);
    s -= len;
    if (s <= ARC) {
      const a = ((a0 + (s / ARC) * 90) * Math.PI) / 180;
      return [cx + Math.cos(a) * R, cy + Math.sin(a) * R, -Math.cos(a), -Math.sin(a)];
    }
    s -= ARC;
  }
  return [R, 0, 0, 1];
}

// ── Razor-sharp photorealistic wear overlays (zero feGaussianBlur) ──────────

/** Ink chipped off the edge: layered grey cut fiber + crisp bright white cardstock flecks. */
function chip(at, len, deep, seed) {
  const r = rng(seed);
  const n = Math.max(5, Math.round(len * 2.8));
  const rim = [];
  const lip = [];
  const core = [];
  let drift = 0.62;
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const [x, y, nx, ny] = onEdge(at - len / 2 + len * t);
    drift += (r() - 0.5) * 0.58;
    drift = Math.min(1, Math.max(0.22, drift));
    const envelope = Math.min(1, Math.sin(Math.PI * Math.min(1, Math.max(0, t))) * 2.5);
    const jag = 0.58 + r() * 0.62;
    const d = deep * 10 * envelope * drift * jag;
    rim.push([x - nx * 8, y - ny * 8]);
    lip.push([x + nx * d, y + ny * d]);
    core.push([x + nx * d * 0.44, y + ny * d * 0.44]);
  }
  let flecks = '';
  const count = Math.min(18, Math.round(len * 0.48 * Math.min(1.6, deep + 0.45)));
  for (let i = 0; i < count; i++) {
    const [x, y, nx, ny] = onEdge(at + (r() - 0.5) * len * 0.96);
    const d = deep * 10 * (0.75 + r() * 1.15);
    const px = x + nx * d;
    const py = y + ny * d;
    const sz = 0.9 + r() * 1.6;
    flecks += `<polygon points="${f(px - sz)},${f(py - sz * 0.6)} ${f(px + sz * 0.9)},${f(py - sz * 0.3)} ${f(px + sz * 0.4)},${f(py + sz)} ${f(px - sz * 0.7)},${f(py + sz * 0.5)}"/>`;
  }
  return `<g fill="WORN"><polygon points="${pts([...rim, ...lip.reverse()])}" stroke="#12102448" stroke-width="1.2" stroke-linejoin="round"/>${flecks}<polygon points="${pts([...rim, ...core.reverse()])}" fill="#d8d1c2" opacity=".82"/></g>`;
}

/** Ultra-fine tapered holo/surface hairline scratch with crisp offset specular sheen. */
function scratch(x, y, len, angle, width = 1.6, opacity = 0.65, bow = 0.04) {
  const a = (angle * Math.PI) / 180;
  const dx = Math.cos(a) * len * 5;
  const dy = Math.sin(a) * len * 5;
  const mx = x - dy * bow * 2;
  const my = y + dx * bow * 2;
  const ox = (-Math.sin(a) * width) / 1.4;
  const oy = (Math.cos(a) * width) / 1.4;
  const line = (k) => `M${f(x - dx)},${f(y - dy)} Q${f(mx + ox * k)},${f(my + oy * k)} ${f(x + dx)},${f(y + dy)}`;
  return `<path d="${line(1)} Q${f(mx - ox)},${f(my - oy)} ${f(x - dx)},${f(y - dy)}Z" fill="#fff" opacity="${opacity}"/><path d="${line(2.1)}" fill="none" stroke="#110d2450" stroke-width=".65" opacity="${opacity}"/>`;
}

/** Matte surface scuffing: crisp organic abrasion polygons + radial haze + directional micro-hairlines. */
function scuff(cx, cy, w, h, angle, amount, seed) {
  const r = rng(seed);
  const rx = w * 5;
  const ry = h * 5;
  // Soft radial matte dulling (GPU-fast gradient, zero blur)
  let out = `<ellipse cx="${cx}" cy="${cy}" rx="${f(rx * 1.08)}" ry="${f(ry * 1.08)}" fill="url(#ID-haze)" opacity="${f(amount * 0.42)}" transform="rotate(${angle} ${cx} ${cy})"/>`;
  // Layered subtle faceted matte scuff polygon
  const poly = [];
  for (let i = 0; i < 10; i++) {
    const a = (i / 10) * Math.PI * 2;
    const k = 0.65 + r() * 0.35;
    poly.push([Math.cos(a) * rx * k, Math.sin(a) * ry * k]);
  }
  out += `<polygon points="${pts(poly)}" fill="#f6f7fb" opacity="${f(amount * 0.13)}" transform="translate(${cx} ${cy}) rotate(${angle})"/>`;
  const rad = (angle * Math.PI) / 180;
  const cosR = Math.cos(rad);
  const sinR = Math.sin(rad);
  const n = Math.min(28, Math.round(w * h * 0.08 * amount + 10));
  for (let i = 0; i < n; i++) {
    const q = Math.sqrt(r());
    const a = r() * 6.283;
    const px = Math.cos(a) * q * rx;
    const py = Math.sin(a) * q * ry;
    out += scratch(
      cx + px * cosR - py * sinR,
      cy + px * sinR + py * cosR,
      1.6 + r() * 5.2,
      angle + (r() - 0.5) * 28,
      0.8 + r() * 1.1,
      f((0.2 + r() * 0.42) * 10) / 10
    );
  }
  return out;
}

/** Pressed-in binder/fingernail dent with crisp rim highlight (zero blur). */
function dent(x, y, w, h, angle = 0) {
  const rx = w * 5;
  const ry = h * 5;
  return `<g transform="translate(${x} ${y}) rotate(${angle})"><ellipse rx="${f(rx + 6)}" ry="${f(ry + 6)}" fill="url(#ID-haze)" opacity=".32"/><ellipse rx="${rx}" ry="${ry}" fill="url(#ID-dent)"/><path d="M${f(-rx * 0.84)},${f(ry * 0.48)} A${rx},${ry} 0 0 0 ${f(rx * 0.84)},${f(ry * 0.48)}" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" opacity=".82"/><path d="M${f(-rx * 0.72)},${f(-ry * 0.56)} A${rx},${ry} 0 0 1 ${f(rx * 0.72)},${f(-ry * 0.56)}" fill="none" stroke="#120d26" stroke-width="1.3" stroke-linecap="round" opacity=".48"/></g>`;
}

/** Sharp paper crease ridge: paired dark fold groove + specular edge + jagged snapped white paper fibers. */
function crease(line, crack, seed) {
  const r = rng(seed);
  const path = [];
  for (let i = 0; i < line.length - 1; i++) {
    const [x1, y1] = line[i];
    const [x2, y2] = line[i + 1];
    const n = Math.max(2, Math.round(Math.hypot(x2 - x1, y2 - y1) / 11));
    for (let k = 0; k < n; k++) {
      path.push([
        x1 + ((x2 - x1) * k) / n + (r() - 0.5) * 4.5,
        y1 + ((y2 - y1) * k) / n + (r() - 0.5) * 4.5,
      ]);
    }
  }
  path.push(line[line.length - 1]);
  const d = `M${pts(path).replace(/ /g, ' L')}`;
  const a = [];
  const b = [];
  path.forEach(([x, y], i) => {
    const [px, py] = path[Math.max(0, i - 1)];
    const [qx, qy] = path[Math.min(path.length - 1, i + 1)];
    const l = Math.hypot(qx - px, qy - py) || 1;
    const w = crack * 4.8 * (r() < 0.16 ? 0.15 : 0.42 + r() * 0.85);
    a.push([x - ((qy - py) / l) * w, y + ((qx - px) / l) * w]);
    b.push([x + ((qy - py) / l) * w, y - ((qx - px) / l) * w]);
  });
  const wide = 6 + crack * 8;
  return `<g fill="none" stroke-linejoin="round"><path d="${d}" stroke="#0f0b22" stroke-width="${f(wide * 1.4)}" opacity=".16"/><path d="${d}" stroke="#120d26" stroke-width="${f(wide * 0.7)}" opacity=".34"/><path d="${d}" stroke="#fff" stroke-width="${f(wide * 0.34)}" opacity=".52" transform="translate(-2.2 -3)"/><path d="${d}" stroke="#191333" stroke-width="1.4" opacity=".62"/>${crack ? `<polygon points="${pts([...a, ...b.reverse()])}" fill="${PAPER}" stroke="#231c3860" stroke-width=".75"/>` : ''}</g>`;
}

function fingerprint(x, y, angle) {
  let ridges = '';
  for (let i = 1; i < 10; i++) {
    ridges += `<path d="M${f(-i * 5.2)},${f(i * 3.3)} C${f(-i * 6.4)},${f(-i * 6.2)} ${f(i * 6.4)},${f(-i * 6.6)} ${f(i * 5.4)},${f(i * 3.7)}" stroke-dasharray="${16 + i * 6} ${3 + (i % 3) * 3}"/>`;
  }
  return `<g transform="translate(${x} ${y}) rotate(${angle})" opacity=".44"><ellipse rx="52" ry="64" cy="-6" fill="url(#ID-haze)" opacity=".55"/><g fill="none" stroke="#6b5f86" stroke-width="1.9" stroke-linecap="round" opacity=".72">${ridges}</g></g>`;
}

function grime(x, y, w, h, seed) {
  const r = rng(seed);
  let out = '';
  for (let i = 0; i < 8; i++) {
    out += `<ellipse cx="${f(x + (r() - 0.5) * w * 7.5)}" cy="${f(y + (r() - 0.5) * h * 7.5)}" rx="${f(w * (1.5 + r() * 2.1))}" ry="${f(h * (1.5 + r() * 2.1))}" fill="url(#ID-grime)" opacity="${f((0.22 + r() * 0.28) * 100) / 100}"/>`;
  }
  for (let i = 0; i < 14; i++) {
    out += `<circle cx="${f(x + (r() - 0.5) * w * 8)}" cy="${f(y + (r() - 0.5) * h * 8)}" r="${f(0.8 + r() * 1.8)}" fill="#5a3b1a" opacity="${f((0.2 + r() * 0.35) * 100) / 100}"/>`;
  }
  return `<g>${out}</g>`;
}

function water(seed) {
  const r = rng(seed);
  const edge = (y0, amp) => {
    let d = `M-10,${y0}`;
    for (let x = 0; x < 6; x++) {
      d += ` q${f(26 + r() * 20)},${f(-amp * (0.4 + r()))} ${f(64 + r() * 4)},${f((r() - 0.5) * amp)} t44,${f((r() - 0.5) * amp)}`;
    }
    return d;
  };
  const line = edge(690, 36);
  let ripple = '';
  for (let i = 0; i < 6; i++) {
    const rd = edge(722 + i * 28, 15);
    const col = i % 2 ? '#fff' : '#14102a';
    ripple += `<path d="${rd}" stroke="${col}" stroke-width="18" opacity="${i % 2 ? 0.08 : 0.07}"/><path d="${rd}" stroke="${col}" stroke-width="8" opacity="${i % 2 ? 0.14 : 0.12}"/>`;
  }
  return `<path d="${line} V900 H-10Z" fill="#a27036" opacity=".26"/><g fill="none">${ripple}</g><g fill="none"><path d="${line}" stroke="#7a4a1a" stroke-width="14" opacity=".14"/><path d="${line}" stroke="#6a3d12" stroke-width="6" opacity=".26"/><path d="${line}" stroke="#5c330d" stroke-width="2.6" opacity=".8"/><path d="${line}" stroke="#8a5a26" stroke-width="1.6" opacity=".48" transform="translate(4 20)"/></g>`;
}

const pinhole = (x, y) =>
  `<g transform="translate(${x} ${y})"><circle r="18" fill="url(#ID-dent)" opacity=".55"/><circle r="11" fill="${PAPER}" stroke="#342a4845" stroke-width="1"/><circle r="7" fill="#151024"/><path d="M-8,-8 L-14,-12 M8,-7 L14,-11 M8,8 L15,12 M-8,8 L-12,14" stroke="${PAPER}" stroke-width="2.2" stroke-linecap="round"/></g>`;

const penMark = `<g fill="none" stroke="#1e2d7d" stroke-linecap="round" stroke-linejoin="round" opacity=".92"><path d="M392,690 c4,-34 10,-58 14,-62 c26,-8 34,20 -8,30 c14,8 26,22 40,30" stroke-width="6.5"/><path d="M462,684 l1,1 M476,632 l-4,56 M476,656 c16,-12 26,-18 34,-24 M478,656 c14,12 26,22 38,30" stroke-width="6.5"/><path d="M380,712 c50,-10 100,-12 158,-6" stroke-width="4"/></g>`;

/** Top layer lifted off top-right corner (front, DMG) — crisp layered shadow, zero blur. */
const peel = `<g><path d="M470,-6 H636 V170 C600,120 548,60 470,-6Z" fill="#c6a777"/><g stroke="#9d7f51" stroke-width="1.5" opacity=".72"><path d="M510,10 l60,44 M548,8 l70,62 M590,6 l40,40 M566,72 l58,66 M596,70 l34,40"/></g><path d="M470,-6 C548,60 600,120 636,170" fill="none" stroke="${PAPER}" stroke-width="4.5"/><path d="M470,-6 C462,58 520,148 636,170 C590,108 540,52 470,-6Z" fill="#120e24" opacity=".14" transform="translate(-12 15)"/><path d="M470,-6 C464,55 524,144 636,170 C590,108 540,52 470,-6Z" fill="#120e24" opacity=".28" transform="translate(-6 8)"/><path d="M470,-6 C470,52 528,138 636,170 C594,112 542,54 470,-6Z" fill="url(#ID-curl)" stroke="#817896" stroke-width="1.1"/></g>`;

const fold = (seed, flip) => {
  const y = flip ? [452, 420, 446, 424, 440] : [440, 424, 446, 420, 452];
  return `<rect x="-5" y="430" width="640" height="460" fill="#141028" opacity=".16"/><rect x="-5" y="330" width="640" height="104" fill="url(#ID-fold)"/>${crease([[-6, y[0]], [150, y[1]], [310, y[2]], [470, y[3]], [636, y[4]]], 1.45, seed)}`;
};

// Factory roller print line across the art (manufacturing mark, not play wear)
const printLine = '<path d="M52,214 H578" stroke="#fff" stroke-width="1.35" opacity=".78"/>';

/** surface = shows best under angled light. solid = always visible. Back through-marks are mirrored. */
const WEAR = {
  NM: {
    front: () => ({ surface: printLine, solid: chip(right(35), 6, 0.35, 3) }),
    back: () => ({ surface: '', solid: chip(right(9), 1.3, 0.72, 5) + chip(CORNER.bl, 2.1, 0.45, 6) }),
  },
  LP: {
    front: () => ({
      surface: scratch(196, 262, 18, 32, 2.1, 0.82) + scratch(236, 250, 14, 29, 1.6, 0.68) + scratch(178, 306, 11, 35, 1.4, 0.58) + scratch(420, 336, 9, -20, 1.3, 0.48) + fingerprint(430, 612, 18),
      solid: chip(left(31), 26, 0.58, 11) + chip(right(66), 9, 0.42, 12),
    }),
    back: () => ({
      surface: scuff(400, 545, 26, 20, 34, 0.44, 21),
      solid: [20, 23.5, 26, 30, 33.5].map((y, i) => chip(right(y), 1.5 + (i % 2) * 0.8, 0.9, 30 + i)).join('') + chip(CORNER.bl, 7, 0.85, 36) + chip(CORNER.tr, 4, 0.55, 37) + chip(left(50), 1.6, 0.72, 38),
    }),
  },
  MP: {
    front: () => ({
      surface:
        [[250, 240, 46, 24], [300, 262, 42, -31], [212, 300, 30, 52], [380, 232, 28, 18], [396, 318, 34, -22], [160, 230, 20, 66], [470, 280, 24, 41], [330, 380, 26, 8]].map(([x, y, l, a], i) => scratch(x, y, l, a, 2.2, 0.64 + (i % 3) * 0.12)).join('') +
        dent(490, 580, 4.6, 4.4) + scuff(300, 640, 20, 9, -8, 0.42, 41),
      solid: chip(left(40), 44, 0.72, 42) + chip(top(32), 14, 0.62, 43) + chip(right(41), 5, 2.4, 44) + chip(CORNER.br, 8, 1.15, 45) + crease([[-4, 762], [52, 812], [104, 884]], 0.24, 46),
    }),
    back: () => ({
      surface: dent(240, 600, 6.4, 4.4, -18) + scuff(390, 330, 26, 14, 20, 0.52, 51),
      solid: chip(left(36), 42, 1.15, 52) + chip(right(60), 26, 0.92, 53) + chip(bottom(28), 18, 0.85, 54) + chip(CORNER.br, 12, 1.95, 55) + chip(CORNER.tr, 8, 1.25, 56) + chip(CORNER.bl, 7, 1.15, 57) + crease([[634, 762], [578, 812], [526, 884]], 0.32, 58),
    }),
  },
  HP: {
    front: () => ({
      surface: scuff(330, 290, 46, 26, 22, 1, 61) + scuff(230, 610, 34, 16, -14, 0.8, 62) + scuff(470, 720, 20, 18, 60, 0.7, 63) + dent(486, 520, 7, 5, 24) + dent(150, 720, 5, 6),
      solid:
        grime(310, 750, 34, 12, 64) + chip(left(46), 74, 1.55, 65) + chip(right(48), 70, 1.65, 66) + chip(top(38), 40, 1.35, 67) + chip(bottom(30), 48, 1.35, 68) + Object.values(CORNER).map((c, i) => chip(c, 13, 2.65, 69 + i)).join('') + crease([[238, -5], [186, 70], [112, 168], [-5, 252]], 0.65, 74),
    }),
    back: () => ({
      surface: scuff(410, 630, 40, 26, -24, 0.95, 81) + scuff(200, 330, 34, 24, 16, 0.82, 82) + dent(144, 520, 7, 5, -24),
      solid:
        chip(left(46), 78, 2.25, 83) + chip(right(48), 74, 2.05, 84) + chip(top(28), 44, 1.75, 85) + chip(bottom(32), 50, 1.95, 86) + Object.values(CORNER).map((c, i) => chip(c, 15, 3.55, 87 + i)).join('') + crease([[392, -5], [444, 70], [518, 168], [635, 252]], 0.88, 92),
    }),
  },
  DMG: {
    front: () => ({
      surface: scuff(300, 280, 44, 24, 18, 0.8, 101) + scuff(420, 540, 30, 14, -12, 0.7, 102),
      solid:
        water(103) + chip(left(44), 80, 1.85, 104) + chip(right(58), 40, 1.75, 105) + chip(top(24), 36, 1.55, 106) + chip(bottom(32), 50, 1.85, 107) + chip(CORNER.tl, 14, 2.85, 108) + chip(CORNER.bl, 15, 3.05, 109) + chip(CORNER.br, 15, 3.05, 110) + fold(111, false) + pinhole(104, 500) + penMark + peel,
    }),
    back: () => ({
      surface: scuff(330, 600, 40, 20, -20, 0.8, 121) + scuff(420, 260, 30, 20, 30, 0.7, 122),
      solid:
        water(123) + chip(left(60), 44, 2.25, 124) + chip(right(46), 80, 2.15, 125) + chip(top(34), 46, 1.95, 126) + chip(bottom(32), 50, 2.05, 127) + chip(CORNER.tl, 16, 3.65, 128) + chip(CORNER.tr, 15, 3.25, 129) + chip(CORNER.br, 16, 3.65, 130) + chip(CORNER.bl, 14, 3.05, 131) + fold(132, true) + pinhole(526, 500),
    }),
  },
};

// ── Realistic blank Pokémon-style card frame fallback (offline / image load fallback only) ──

const FRONT = `
  <rect width="630" height="880" fill="url(#ID-edge)"/>
  <rect x="24" y="24" width="582" height="832" rx="16" fill="url(#ID-body)" stroke="LINE" stroke-width="2"/>
  <rect x="28" y="28" width="574" height="824" rx="13" fill="none" stroke="#ffffff" stroke-opacity=".42" stroke-width="1.5"/>
  <rect x="44" y="46" width="66" height="22" rx="11" fill="#ffffff" fill-opacity=".62" stroke="LINE" stroke-width="1.4"/>
  <rect x="122" y="48" width="218" height="20" rx="8" fill="INK" opacity=".16"/>
  <rect x="478" y="48" width="62" height="20" rx="8" fill="INK" opacity=".16"/>
  <circle cx="566" cy="58" r="16" fill="url(#ID-edge)" stroke="#ffffff" stroke-opacity=".8" stroke-width="2"/>
  <rect x="42" y="96" width="546" height="340" rx="8" fill="url(#ID-edge)" stroke="LINE" stroke-width="1.5"/>
  <g clip-path="url(#ID-art)">
    <rect x="50" y="104" width="530" height="324" fill="url(#ID-artbg)"/>
    <path d="M50,428 L240,104 H360 L170,428 Z M380,428 L570,104 H610 L420,428 Z" fill="#ffffff" opacity=".06"/>
    <g transform="translate(315 266)" fill="none" stroke="#ffffff" stroke-opacity=".22">
      <circle r="76" stroke-width="5"/>
      <path d="M-76,0 H-22 M22,0 H76" stroke-width="6"/>
      <circle r="22" stroke-width="5"/>
      <circle r="10" fill="#ffffff" fill-opacity=".18" stroke="none"/>
    </g>
  </g>
  <rect x="50" y="104" width="530" height="324" rx="4" fill="none" stroke="#ffffff" stroke-opacity=".55" stroke-width="2"/>
  <rect x="44" y="448" width="542" height="24" rx="6" fill="url(#ID-edge)" opacity=".85"/>
  <g opacity=".15" fill="INK">
    <circle cx="66" cy="526" r="14"/><rect x="96" y="514" width="210" height="22" rx="7"/><rect x="522" y="514" width="56" height="22" rx="7"/>
    <rect x="52" y="556" width="440" height="12" rx="5"/><rect x="52" y="576" width="320" height="12" rx="5"/>
    <path d="M48,608 H582" stroke="LINE" stroke-width="2" fill="none" opacity="1"/>
    <circle cx="66" cy="650" r="14"/><circle cx="100" cy="650" r="14"/><rect x="130" y="638" width="236" height="22" rx="7"/><rect x="514" y="638" width="64" height="22" rx="7"/>
    <rect x="52" y="680" width="470" height="12" rx="5"/><rect x="52" y="700" width="280" height="12" rx="5"/>
    <path d="M44,744 H586" stroke="LINE" stroke-width="2" fill="none" opacity="1"/>
    <rect x="48" y="772" width="170" height="12" rx="5"/><rect x="444" y="772" width="136" height="12" rx="5"/>
    <rect x="48" y="822" width="96" height="12" rx="5"/><rect x="462" y="822" width="118" height="12" rx="5"/>
  </g>
  <path d="M0,0H630V880H0Z" fill="url(#ID-gloss)"/>`;

// ── Photorealistic classic blue Pokémon TCG card back (viewBox="0 0 250 350", ZERO blur, ZERO fake logo text) ──

const BACK_RAYS = Array.from({ length: 16 }, (_, i) => {
  const a = (i / 16) * Math.PI * 2;
  const spread = i % 2 === 0 ? 0.085 : 0.05;
  const rad = i % 2 === 0 ? 195 : 155;
  const p = (r, da) => `${f(125 + Math.cos(a + da) * r)},${f(175 + Math.sin(a + da) * r)}`;
  return `<polygon points="125,175 ${p(rad, -spread)} ${p(rad, spread)}" opacity="${i % 2 === 0 ? '.11' : '.07'}"/>`;
}).join('');

const BACK_SPARKS = [
  [54, 84, 5.5], [198, 74, 4.5], [46, 256, 4.8], [202, 266, 6],
  [164, 108, 3.8], [84, 240, 4.2], [72, 134, 3.2], [182, 214, 3.5],
].map(([x, y, s]) =>
  `<path d="M${x},${f(y - s)} L${f(x + s * 0.28)},${f(y - s * 0.28)} L${f(x + s)},${y} L${f(x + s * 0.28)},${f(y + s * 0.28)} L${x},${f(y + s)} L${f(x - s * 0.28)},${f(y + s * 0.28)} L${f(x - s)},${y} L${f(x - s * 0.28)},${f(y - s * 0.28)} Z"/>`
).join('');

const BACK = `
  <svg x="0" y="0" width="630" height="880" viewBox="0 0 250 350" preserveAspectRatio="none">
    <rect width="250" height="350" fill="url(#ID-bk-border)"/>
    <rect x="1.5" y="1.5" width="247" height="347" rx="11" fill="none" stroke="#09153b" stroke-width="3" opacity=".48"/>
    <rect x="9.5" y="9.5" width="231" height="331" rx="9" fill="none" stroke="#0c1b4c" stroke-width="2.2"/>
    <rect x="11" y="11" width="228" height="328" rx="8" fill="url(#ID-bk-keyline)"/>
    <g clip-path="url(#ID-bk-inner)">
      <rect x="13.5" y="13.5" width="223" height="323" fill="url(#ID-bk-field)"/>
      <g fill="#92c2ff">${BACK_RAYS}</g>

      <!-- Deep shadow vortex counter-swirls -->
      <g fill="none" stroke-linecap="round">
        <path d="M18,288 C74,316 164,296 196,228 C222,172 198,96 138,88 C86,81 54,126 70,174" stroke="#0c1d52" stroke-width="22" opacity=".42"/>
        <path d="M232,62 C176,34 86,54 54,122 C28,178 52,254 112,262 C164,269 196,224 180,176" stroke="#0c1d52" stroke-width="22" opacity=".42"/>
      </g>

      <!-- Mid royal-blue energy swirl bands -->
      <g fill="none" stroke-linecap="round">
        <path d="M14,268 C72,304 166,282 194,212 C216,158 186,92 128,92 C78,92 52,140 72,184" stroke="#2c5ecc" stroke-width="15" opacity=".78"/>
        <path d="M236,82 C178,46 84,68 56,138 C34,192 64,258 122,258 C172,258 198,210 178,166" stroke="#2c5ecc" stroke-width="15" opacity=".78"/>
        <path d="M26,70 C74,30 156,28 206,68" stroke="#376fd9" stroke-width="10" opacity=".62"/>
        <path d="M224,280 C176,320 94,322 44,282" stroke="#376fd9" stroke-width="10" opacity=".62"/>
      </g>

      <!-- Tapered bright electric-blue vortex ribbons -->
      <path d="M24,264 C84,290 162,266 188,204 C206,162 186,112 146,100 C180,118 192,162 174,198 C150,248 84,274 24,264 Z" fill="#67a0f5" opacity=".68"/>
      <path d="M226,86 C166,60 88,84 62,146 C44,188 64,238 104,250 C70,232 58,188 76,152 C100,102 166,76 226,86 Z" fill="#67a0f5" opacity=".68"/>
      <path d="M40,224 C74,256 142,256 172,212 C142,246 80,246 40,224 Z" fill="#a2cbff" opacity=".52"/>
      <path d="M210,126 C176,94 108,94 78,138 C108,104 170,104 210,126 Z" fill="#a2cbff" opacity=".52"/>

      <!-- Crisp orbital energy arcs & star glints -->
      <circle cx="125" cy="175" r="64" fill="none" stroke="#85baff" stroke-width="1.6" stroke-dasharray="42 22 18 28" opacity=".46"/>
      <circle cx="125" cy="175" r="54" fill="none" stroke="#b8dbff" stroke-width="1.1" stroke-dasharray="26 18" opacity=".38"/>
      <g fill="#e4f2ff" opacity=".76">${BACK_SPARKS}</g>

      <!-- Subtle architectural corner accents inside inner blue frame -->
      <g fill="none" stroke="#78aff8" stroke-width="1.2" opacity=".48">
        <path d="M22,38 V22 H38 M228,38 V22 H212 M22,312 V328 H38 M228,312 V328 H212"/>
        <rect x="17.5" y="17.5" width="215" height="315" rx="4.5" stroke="#9ac6ff" stroke-width=".7" opacity=".45"/>
      </g>
      <rect x="13.5" y="13.5" width="223" height="323" rx="6.5" fill="none" stroke="#0c1c4e" stroke-width="2.6" opacity=".68"/>

      <!-- Poké Ball aura + cast shadow (pure gradients, zero blur) -->
      <circle cx="125" cy="175" r="58" fill="url(#ID-bk-aura)"/>
      <circle cx="128.5" cy="180.5" r="47.5" fill="url(#ID-bk-bshad)"/>

      <!-- Centered glossy tilted Red / White / Charcoal Poké Ball -->
      <g transform="rotate(-16 125 175)">
        <g clip-path="url(#ID-bk-ball)">
          <rect x="78" y="128" width="94" height="54" fill="url(#ID-bk-red)"/>
          <rect x="78" y="178" width="94" height="45" fill="url(#ID-bk-white)"/>
          <circle cx="125" cy="175" r="45" fill="url(#ID-bk-sph)"/>
          <!-- Curved charcoal equator band -->
          <path d="M77,172.5 Q125,179.5 173,172.5 L173,182.2 Q125,189.2 77,182.2 Z" fill="#171b27"/>
          <path d="M78,172.9 Q125,179.9 172,172.9" fill="none" stroke="#3e475e" stroke-width="1.1" opacity=".85"/>
          <path d="M78,182.4 Q125,189.4 172,182.4" fill="none" stroke="#090c14" stroke-width="1.2" opacity=".9"/>
          <!-- Specular glossy highlight arc on red dome -->
          <path d="M91,158 C96,141 113,133 131,135.5 C116,138 103,146.5 97,160.5 Z" fill="#ffffff" opacity=".76"/>
          <ellipse cx="109" cy="145" rx="8.5" ry="3.8" transform="rotate(-26 109 145)" fill="#ffffff" opacity=".52"/>
          <!-- Subtle cool-blue lower rim bounce -->
          <path d="M133,214.5 C149.5,210.5 161,199.5 165.5,186" fill="none" stroke="#90c4ff" stroke-width="2.4" stroke-linecap="round" opacity=".52"/>
        </g>
        <circle cx="125" cy="175" r="45" fill="none" stroke="#0c1328" stroke-width="1.8"/>
        <circle cx="125" cy="175" r="43.8" fill="none" stroke="#ffffff" stroke-width=".75" opacity=".28"/>
        <!-- Beveled center button -->
        <circle cx="125" cy="180.5" r="14.2" fill="#141824" stroke="#384056" stroke-width="1"/>
        <circle cx="125" cy="180.5" r="10.2" fill="url(#ID-bk-btnring)" stroke="#0d111a" stroke-width="1.1"/>
        <circle cx="125" cy="180.5" r="7.4" fill="none" stroke="#7c89a3" stroke-width=".9"/>
        <circle cx="125" cy="180.5" r="6.1" fill="url(#ID-bk-btncap)"/>
        <circle cx="123" cy="178.4" r="1.7" fill="#ffffff" opacity=".92"/>
      </g>
    </g>
    <rect width="250" height="350" fill="url(#ID-gloss)"/>
  </svg>`;

const COMMON_DEFS = `
  <linearGradient id="ID-gloss" x2="1" y2=".8"><stop offset=".12" stop-color="#fff" stop-opacity="0"/><stop offset=".28" stop-color="#fff" stop-opacity=".16"/><stop offset=".35" stop-color="#fff" stop-opacity=".03"/><stop offset=".7" stop-color="#fff" stop-opacity="0"/></linearGradient>
  <radialGradient id="ID-haze" cx=".5" cy=".5" r=".5"><stop stop-color="#ffffff" stop-opacity=".82"/><stop offset=".55" stop-color="#f4f6fa" stop-opacity=".38"/><stop offset="1" stop-color="#ffffff" stop-opacity="0"/></radialGradient>
  <radialGradient id="ID-dent" cx=".62" cy=".7" r=".78"><stop stop-color="#140f2a" stop-opacity=".1"/><stop offset=".58" stop-color="#140f2a" stop-opacity=".28"/><stop offset="1" stop-color="#140f2a" stop-opacity=".62"/></radialGradient>
  <linearGradient id="ID-fold" x2="0" y2="1"><stop stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#fff" stop-opacity=".34"/></linearGradient>
  <linearGradient id="ID-rake" x2="1" y2=".25"><stop stop-color="#fff2c9" stop-opacity=".56"/><stop offset=".4" stop-color="#fff2c9" stop-opacity=".1"/><stop offset="1" stop-color="#fff2c9" stop-opacity="0"/></linearGradient>`;

const FRONT_DEFS = `
  <linearGradient id="ID-artbg" x2="1" y2="1"><stop stop-color="#223158"/><stop offset=".55" stop-color="#182442"/><stop offset="1" stop-color="#111930"/></linearGradient>
  <linearGradient id="ID-glint" x2="1" y2="1"><stop stop-color="#fff"/><stop offset=".3" stop-color="#c9ced9"/><stop offset=".5" stop-color="#fdfdff"/><stop offset=".72" stop-color="#b4bccb"/><stop offset="1" stop-color="#f4f6fa"/></linearGradient>
  <linearGradient id="ID-holo" x2="1" y2=".7"><stop stop-color="#7fe3ff"/><stop offset=".2" stop-color="#c7a4ff"/><stop offset=".4" stop-color="#ff9fcf"/><stop offset=".6" stop-color="#ffe07a"/><stop offset=".8" stop-color="#9ff0b4"/><stop offset="1" stop-color="#7fc8ff"/></linearGradient>
  <radialGradient id="ID-grime" cx=".5" cy=".5" r=".5"><stop stop-color="#6a4a26" stop-opacity=".75"/><stop offset=".6" stop-color="#6a4a26" stop-opacity=".32"/><stop offset="1" stop-color="#6a4a26" stop-opacity="0"/></radialGradient>
  <linearGradient id="ID-curl" x1="1" y1="0" x2="0" y2="1"><stop stop-color="#b9b0c4"/><stop offset=".45" stop-color="#fdfbf6"/><stop offset="1" stop-color="#9c93ac"/></linearGradient>
  <clipPath id="ID-art"><rect x="50" y="104" width="530" height="324" rx="4"/></clipPath>`;

const BACK_DEFS = `
  <linearGradient id="ID-bk-border" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#1e3d94"/><stop offset=".45" stop-color="#142969"/><stop offset=".8" stop-color="#1b388c"/><stop offset="1" stop-color="#102156"/></linearGradient>
  <linearGradient id="ID-bk-keyline" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#87bcff"/><stop offset=".35" stop-color="#457ee0"/><stop offset=".68" stop-color="#9cc9ff"/><stop offset="1" stop-color="#2c5ec2"/></linearGradient>
  <radialGradient id="ID-bk-field" cx=".5" cy=".5" r=".66"><stop stop-color="#6ca8ff"/><stop offset=".28" stop-color="#376fd9"/><stop offset=".6" stop-color="#1f48ad"/><stop offset=".86" stop-color="#142d78"/><stop offset="1" stop-color="#0e2058"/></radialGradient>
  <radialGradient id="ID-bk-aura" cx=".5" cy=".5" r=".5"><stop stop-color="#cce5ff" stop-opacity=".58"/><stop offset=".55" stop-color="#67a0f5" stop-opacity=".22"/><stop offset="1" stop-color="#376fd9" stop-opacity="0"/></radialGradient>
  <radialGradient id="ID-bk-bshad" cx=".5" cy=".5" r=".5"><stop stop-color="#07102e" stop-opacity=".62"/><stop offset=".75" stop-color="#07102e" stop-opacity=".28"/><stop offset="1" stop-color="#07102e" stop-opacity="0"/></radialGradient>
  <radialGradient id="ID-bk-red" cx=".34" cy=".24" r=".78"><stop stop-color="#ff6b63"/><stop offset=".34" stop-color="#e32222"/><stop offset=".76" stop-color="#b4111b"/><stop offset="1" stop-color="#7a0913"/></radialGradient>
  <radialGradient id="ID-bk-white" cx=".38" cy=".34" r=".82"><stop stop-color="#ffffff"/><stop offset=".48" stop-color="#eff4fb"/><stop offset=".82" stop-color="#ccd6e8"/><stop offset="1" stop-color="#90a1c0"/></radialGradient>
  <radialGradient id="ID-bk-sph" cx=".32" cy=".24" r=".76"><stop stop-color="#ffffff" stop-opacity=".14"/><stop offset=".6" stop-color="#000000" stop-opacity="0"/><stop offset="1" stop-color="#091026" stop-opacity=".28"/></radialGradient>
  <radialGradient id="ID-bk-btnring" cx=".35" cy=".3" r=".72"><stop stop-color="#ffffff"/><stop offset=".6" stop-color="#d8e1ef"/><stop offset="1" stop-color="#8d9ab2"/></radialGradient>
  <radialGradient id="ID-bk-btncap" cx=".35" cy=".28" r=".72"><stop stop-color="#ffffff"/><stop offset=".68" stop-color="#e5edf7"/><stop offset="1" stop-color="#aebbd0"/></radialGradient>
  <clipPath id="ID-bk-inner"><rect x="13.5" y="13.5" width="223" height="323" rx="6.5"/></clipPath>
  <clipPath id="ID-bk-ball"><circle cx="125" cy="175" r="45"/></clipPath>`;

/** Card outline. Worn cards have blunter corners, and DMG has a through-tear on one side. */
export function cardOutlinePath(tier, side) {
  const r = { NM: 30, LP: 30, MP: 34, HP: 44, DMG: 48 }[tier] ?? 30;
  if (tier !== 'DMG') return `M${r},0H${W - r}Q${W},0 ${W},${r}V${H - r}Q${W},${H} ${W - r},${H}H${r}Q0,${H} 0,${H - r}V${r}Q0,0 ${r},0Z`;
  const tear = [[0, 268], [34, 276], [28, 288], [66, 300], [92, 318], [60, 322], [48, 336], [22, 334], [0, 350]];
  const flip = side === 'front';
  const notch = (flip ? tear : [...tear].reverse()).map(([x, y]) => [flip ? W - x : x, y]);
  return flip
    ? `M${r},0H${W - 8}L${W},8L${pts(notch).replace(/ /g, 'L')}V${H - r}Q${W},${H} ${W - r},${H}H${r}Q0,${H} 0,${H - r}V${r}Q0,0 ${r},0Z`
    : `M${r},0H${W - r}Q${W},0 ${W},${r}V${H - r}Q${W},${H} ${W - r},${H}H${r}Q0,${H} 0,${H - r}L${pts(notch).replace(/ /g, 'L')}V${r}Q0,0 ${r},0Z`;
}

// ── Colours and foil that change with the card ──────────────────────────────

const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const mix = (h, to, k) => `#${rgb(h).map((c, i) => Math.round(c + (rgb(to)[i] - c) * k).toString(16).padStart(2, '0')).join('')}`;
const light = (h) => rgb(h).reduce((sum, c, i) => sum + c * [0.3, 0.59, 0.11][i], 0);
const inkOn = (h) => (light(h) > 128 ? '#241d38' : '#fffaf0');

const star = (x, y, r) => `<path d="M${x},${y - r}l${r * 0.2},${r * 0.8} ${r * 0.8},${r * 0.2} ${-r * 0.8},${r * 0.2} ${-r * 0.2},${r * 0.8} ${-r * 0.2},${-r * 0.8} ${-r * 0.8},${-r * 0.2} ${r * 0.8},${-r * 0.2}z"/>`;
const FOILS = {
  starlight: [90, 90, star(22, 26, 15) + star(66, 58, 21) + star(70, 14, 7) + star(14, 72, 8) + '<circle cx="44" cy="44" r="2"/><circle cx="50" cy="80" r="1.5"/>'],
  cosmos: [120, 120, '<circle cx="26" cy="30" r="15" opacity=".55"/><circle cx="86" cy="22" r="7"/><circle cx="66" cy="70" r="21" opacity=".4"/><circle cx="104" cy="88" r="10" opacity=".7"/><circle cx="22" cy="92" r="6"/><circle cx="52" cy="14" r="3"/><circle cx="46" cy="52" r="3.5"/><circle cx="98" cy="54" r="3"/><circle cx="40" cy="110" r="4"/><circle cx="78" cy="108" r="2.5"/>'],
  tinsel: [70, 24, '<rect width="70" height="4" opacity=".85"/><rect x="18" y="8" width="52" height="2.5" opacity=".5"/><rect y="14" width="44" height="5" opacity=".6"/><rect x="50" y="20" width="20" height="2"/>'],
  sheen: [150, 150, '<path d="M0,150L150,0H110L0,110zM150,60V20L20,150h40z" opacity=".55"/><path d="M150,150v-40l-40,40z" opacity=".8"/>'],
  web: [80, 80, '<path d="M0,20q20,-18 40,0t40,0M0,60q20,18 40,0t40,0M20,0q18,20 0,40t0,40M60,0q-18,20 0,40t0,40" fill="none" stroke="#fff" stroke-width="3.5"/>'],
  line: [22, 40, '<rect width="5" height="40" opacity=".75"/><rect x="11" width="2" height="40" opacity=".6"/>'],
  mirror: [200, 200, '<path d="M0,0h60L0,60zM200,0v60L60,200H0zM112,0h22L0,134v-22zM200,112v22l-66,66h-22z" opacity=".32"/>'],
  etch: [36, 36, '<path d="M0,9q9,-9 18,0t18,0M0,18q9,-9 18,0t18,0M0,27q9,-9 18,0t18,0M0,36q9,-9 18,0t18,0" fill="none" stroke="#fff" stroke-width="1.7"/>'],
};
const AREA = {
  art: '<rect x="50" y="104" width="530" height="324"/>',
  around: '<path fill-rule="evenodd" clip-rule="evenodd" d="M0,0H630V880H0ZM50,104V428H580V104Z"/>',
  all: '<rect width="630" height="880"/>',
};

function escapeAttr(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function sanitizeImageUrl(image) {
  if (!image) return '';
  const raw = String(image).trim();
  if (!raw || /[\s\u0000-\u001f]/.test(raw)) return '';
  if (/^https:\/\//i.test(raw)) {
    try {
      const parsed = new URL(raw);
      if (parsed.protocol === 'https:' && parsed.hostname) {
        return escapeAttr(raw);
      }
    } catch (_) {
      return '';
    }
    return '';
  }
  if (/^(?:\.\/)?assets\/(?!.*\.\.)[^\s"'<>\\]+$/.test(raw)) {
    return escapeAttr(raw);
  }
  return '';
}

function validIdPrefix(idPrefix, fallback) {
  return (typeof idPrefix === 'string' && /^[A-Za-z0-9_-]+$/.test(idPrefix)) ? idPrefix : fallback;
}

function foilLayer(foil = {}) {
  const { area, pattern } = foil || {};
  if (!AREA[area]) return '';
  const [w, h, art] = FOILS[pattern] || FOILS.mirror;
  return `<defs><pattern id="ID-foil" width="${w}" height="${h}" patternUnits="userSpaceOnUse"><g fill="#fff">${art}</g></pattern><clipPath id="ID-area">${AREA[area]}</clipPath></defs><g class="sp-holo" clip-path="url(#ID-area)"><rect class="sp-hue" x="-315" width="1260" height="880" fill="url(#ID-holo)"/><rect class="sp-tile" width="630" height="880" fill="url(#ID-foil)"/></g>`;
}

/** Builds ruler overlay markup for a close-up loupe measurement bar. */
export function rulerMarkup(measure, focusSize = 210) {
  if (!measure) return '';
  const [x1, y1, x2, y2] = measure;
  const k = focusSize / 210;
  const l = Math.hypot(x2 - x1, y2 - y1) || 1;
  const nx = (-(y2 - y1) / l) * 7 * k;
  const ny = ((x2 - x1) / l) * 7 * k;
  const d = `M${f(x1 - nx)},${f(y1 - ny)}L${f(x1 + nx)},${f(y1 + ny)}M${f(x1)},${f(y1)}L${f(x2)},${f(y2)}M${f(x2 - nx)},${f(y2 - ny)}L${f(x2 + nx)},${f(y2 + ny)}`;
  return `<g fill="none" stroke-linecap="round"><path d="${d}" stroke="#fff" stroke-width="${f(5.2 * k)}"/><path d="${d}" stroke="#e11d48" stroke-width="${f(2.4 * k)}"/></g>`;
}

const wearCache = new Map();
const MAX_SVG_CACHE = 40;
const svgBodyCache = new Map();
let serial = 0;

function getWear(tier, side) {
  const key = `${tier}-${side}`;
  let w = wearCache.get(key);
  if (!w) {
    w = WEAR[tier][side]();
    wearCache.set(key, w);
  }
  return w;
}

/** Returns wear-only SVG layer markup for in-place tier switches without rebuilding the card face. */
export function tierWearSvg(tier, side, { shiny = false, idPrefix = 'sp' } = {}) {
  const safeId = validIdPrefix(idPrefix, 'sp');
  const { surface, solid } = getWear(tier, side);
  const shape = cardOutlinePath(tier, side);
  const torn = tier === 'DMG'
    ? `<path d="${shape}" fill="none" stroke="${PAPER}" stroke-width="13" stroke-linejoin="round"/><path d="${shape}" fill="none" stroke="#c6a777" stroke-width="4.5" stroke-linejoin="round"/>`
    : '';
  return `<g class="sp-surface">${surface}</g><g class="sp-solid">${torn}${solid}</g>`
    .replace(/WORN/g, shiny ? 'url(#ID-glint)' : PAPER)
    .replaceAll('ID-', `${safeId}-`);
}

function getCachedBody({ tier, side, safeImage, look }) {
  const resolvedLook = look || SAMPLE_LOOK;
  const lookEdge = resolvedLook.edge || SAMPLE_LOOK.edge;
  const lookBody = resolvedLook.body || SAMPLE_LOOK.body;
  const foilSpec = resolvedLook.foil || {};
  const foilArea = foilSpec.area || 'none';
  const foilPattern = foilSpec.pattern || 'mirror';
  const cacheKey = side === 'back'
    ? `back|${tier}`
    : `front|${tier}|${safeImage}|${resolvedLook.family || ''}|${lookEdge}|${lookBody}|${foilArea}|${foilPattern}`;

  const hit = svgBodyCache.get(cacheKey);
  if (hit) {
    svgBodyCache.delete(cacheKey);
    svgBodyCache.set(cacheKey, hit);
    return hit;
  }

  const { surface, solid } = getWear(tier, side);
  const shape = cardOutlinePath(tier, side);
  const face = side === 'back'
    ? BACK
    : safeImage
      ? `${FRONT}<image class="sp-real" href="${safeImage}" width="630" height="880" preserveAspectRatio="none"/>`
      : FRONT;
  const foil = side === 'front' ? foilLayer(resolvedLook.foil || {}) : '';
  const shiny = side === 'front' && (foilArea === 'around' || foilArea === 'all');
  const grads = side === 'back'
    ? ''
    : `<linearGradient id="ID-edge" x2="1" y2="1"><stop stop-color="${mix(lookEdge, '#ffffff', 0.36)}"/><stop offset=".42" stop-color="${lookEdge}"/><stop offset=".74" stop-color="${mix(lookEdge, '#ffffff', 0.24)}"/><stop offset="1" stop-color="${mix(lookEdge, '#1a1433', 0.22)}"/></linearGradient><linearGradient id="ID-body" x2=".3" y2="1"><stop stop-color="${mix(lookBody, '#ffffff', 0.42)}"/><stop offset=".55" stop-color="${mix(lookBody, '#ffffff', 0.1)}"/><stop offset="1" stop-color="${mix(lookBody, '#1a1433', 0.08)}"/></linearGradient>`;
  const torn = tier === 'DMG'
    ? `<path d="${shape}" fill="none" stroke="${PAPER}" stroke-width="13" stroke-linejoin="round"/><path d="${shape}" fill="none" stroke="#c6a777" stroke-width="4.5" stroke-linejoin="round"/>`
    : '';

  const sideDefs = side === 'back' ? BACK_DEFS : FRONT_DEFS;
  const body = `<defs>${COMMON_DEFS}${sideDefs}${grads}<clipPath id="ID-card"><path class="sp-clip-path" d="${shape}"/></clipPath></defs><g clip-path="url(#ID-card)">${face}${foil}<rect class="sp-dim" width="630" height="880" fill="#141028"/><g class="sp-wear-layers"><g class="sp-tier-wear" data-wear-tier="${tier}"><g class="sp-surface">${surface}</g><g class="sp-solid">${torn}${solid}</g></g></g><rect class="sp-rake" width="630" height="880" fill="url(#ID-rake)"/></g><path class="sp-border-path" d="${shape}" fill="none" stroke="#1e243855" stroke-width="1.5"/>`
    .replace(/WORN/g, shiny ? 'url(#ID-glint)' : PAPER)
    .replace(/"INK"/g, `"${inkOn(mix(lookBody, '#ffffff', 0.15))}"`)
    .replace(/"LINE"/g, `"${mix(lookEdge, '#1a1433', 0.32)}"`);

  if (svgBodyCache.size >= MAX_SVG_CACHE) {
    const oldest = svgBodyCache.keys().next().value;
    svgBodyCache.delete(oldest);
  }
  svgBodyCache.set(cacheKey, body);
  return body;
}

/**
 * Renders a front or back card specimen SVG using the bounded template cache.
 * @param {{ tier: string, side: 'front'|'back', image?: string|null, focus?: { x: number, y: number, size: number }|null, label?: string, look?: object, measure?: number[]|null, idPrefix?: string, withRulerSlot?: boolean }} o
 */
export function specimenSvg({
  tier,
  side,
  image = null,
  focus = null,
  label = '',
  look = SAMPLE_LOOK,
  measure = null,
  idPrefix = '',
  withRulerSlot = false,
}) {
  serial += 1;
  const id = validIdPrefix(idPrefix, `sp${serial}`);
  const safeImage = sanitizeImageUrl(image);
  const safeLabel = label ? escapeAttr(label) : '';
  const body = getCachedBody({ tier, side, safeImage, look: look || SAMPLE_LOOK }).replaceAll('ID-', `${id}-`);
  const ruler = withRulerSlot
    ? `<g class="sp-ruler">${measure && focus ? rulerMarkup(measure, focus.size) : ''}</g>`
    : (measure && focus ? rulerMarkup(measure, focus.size) : '');
  const box = focus
    ? `${f(focus.x - focus.size / 2)} ${f(focus.y - focus.size / 2)} ${f(focus.size)} ${f(focus.size)}`
    : `0 0 ${W} ${H}`;
  return `<svg class="cl-card-svg" viewBox="${box}" xmlns="http://www.w3.org/2000/svg" ${safeLabel ? `role="img" aria-label="${safeLabel}"` : 'aria-hidden="true"'}>${body}${ruler}</svg>`;
}
