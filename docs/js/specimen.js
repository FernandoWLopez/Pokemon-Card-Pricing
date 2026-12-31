/**
 * Card specimens for the Condition Lab: an original card (front and back) with wear drawn at true scale.
 *
 * Units: a real card is 63 x 88 mm, the drawing is 630 x 880, so 10 units = 1 mm. Wear lengths below are in mm
 * and match the sizes quoted on the pins in condition-guide.js. Change one and change the other.
 */

import { SAMPLE_LOOK } from './card-look.js';

const W = 630;
const H = 880;
const R = 30;
const PAPER = '#fffdf6';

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

// ── Wear, one function per kind of flaw ─────────────────────────────────────

/** Ink chipped off the edge: exposes white paper. `at` = middle (mm along the outline), `len` and `deep` in mm. */
function chip(at, len, deep, seed) {
  const r = rng(seed);
  const n = Math.max(5, Math.round(len * 2.6));
  const rim = [];
  const lip = [];
  const core = [];
  let drift = 0.6;
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const [x, y, nx, ny] = onEdge(at - len / 2 + len * t);
    drift += (r() - 0.5) * 0.5;
    drift = Math.min(1, Math.max(0.2, drift));
    const d = deep * 10 * Math.min(1, Math.sin(Math.PI * Math.min(1, Math.max(0, t))) * 2.4) * drift * (0.65 + r() * 0.5);
    rim.push([x - nx * 8, y - ny * 8]);
    lip.push([x + nx * d, y + ny * d]);
    core.push([x + nx * d * 0.5, y + ny * d * 0.5]);
  }
  let specks = '';
  for (let i = 0; i < len * 0.5 * Math.min(1.6, deep + 0.4); i++) {
    const [x, y, nx, ny] = onEdge(at + (r() - 0.5) * len);
    const d = deep * 10 * (0.8 + r() * 1.3);
    specks += `<circle cx="${f(x + nx * d)}" cy="${f(y + ny * d)}" r="${f(0.7 + r() * 1.7)}"/>`;
  }
  return `<g fill="WORN"><polygon points="${pts([...rim, ...lip.reverse()])}" stroke="#2f274738" stroke-width="1.4" stroke-linejoin="round"/>${specks}<polygon points="${pts([...rim, ...core.reverse()])}" fill="#ded5c4" opacity=".7"/></g>`;
}

/** A tapered hairline. */
function scratch(x, y, len, angle, width = 2, opacity = 0.6, bow = 0.05) {
  const a = (angle * Math.PI) / 180;
  const dx = Math.cos(a) * len * 5;
  const dy = Math.sin(a) * len * 5;
  const mx = x - dy * bow * 2;
  const my = y + dx * bow * 2;
  const ox = (-Math.sin(a) * width) / 1.2;
  const oy = (Math.cos(a) * width) / 1.2;
  const line = (k) => `M${f(x - dx)},${f(y - dy)} Q${f(mx + ox * k)},${f(my + oy * k)} ${f(x + dx)},${f(y + dy)}`;
  return `<path d="${line(1)} Q${f(mx - ox)},${f(my - oy)} ${f(x - dx)},${f(y - dy)}Z" fill="#fff" opacity="${opacity}"/><path d="${line(2.6)}" fill="none" stroke="#1a143340" stroke-width=".7" opacity="${opacity}"/>`;
}

/** A rubbed, dulled patch: a haze plus many tiny scratches that mostly run one way. */
function scuff(cx, cy, w, h, angle, amount, seed) {
  const r = rng(seed);
  let out = `<ellipse cx="${cx}" cy="${cy}" rx="${w * 5}" ry="${h * 5}" fill="#fff" opacity="${f(amount * 2.6) / 10}" filter="url(#ID-soft)" transform="rotate(${angle} ${cx} ${cy})"/>`;
  const rad = (angle * Math.PI) / 180;
  const n = Math.round(w * h * 0.17 * amount + 14);
  for (let i = 0; i < n; i++) {
    const q = Math.sqrt(r());
    const a = r() * 6.283;
    const px = Math.cos(a) * q * w * 5;
    const py = Math.sin(a) * q * h * 5;
    out += scratch(cx + px * Math.cos(rad) - py * Math.sin(rad), cy + px * Math.sin(rad) + py * Math.cos(rad), 1.5 + r() * 6, angle + (r() - 0.5) * 34, 0.9 + r() * 1.5, f((0.18 + r() * 0.45) * 10) / 10);
  }
  return out;
}

/** A pressed-in mark, lit from the upper left. */
function dent(x, y, w, h, angle = 0) {
  const rx = w * 5;
  const ry = h * 5;
  return `<g transform="translate(${x} ${y}) rotate(${angle})"><ellipse rx="${rx + 5}" ry="${ry + 5}" fill="#fff" opacity=".22" filter="url(#ID-soft3)"/><ellipse rx="${rx}" ry="${ry}" fill="url(#ID-dent)"/><path d="M${f(-rx * 0.86)},${f(ry * 0.5)} A${rx},${ry} 0 0 0 ${f(rx * 0.86)},${f(ry * 0.5)}" fill="none" stroke="#fff" stroke-width="2.6" stroke-linecap="round" opacity=".75"/></g>`;
}

/** A crease along `line` ([x, y] points). `crack` is how wide the broken ink gets, in mm (0 = bent, not broken). */
function crease(line, crack, seed) {
  const r = rng(seed);
  const path = [];
  for (let i = 0; i < line.length - 1; i++) {
    const [x1, y1] = line[i];
    const [x2, y2] = line[i + 1];
    const n = Math.max(2, Math.round(Math.hypot(x2 - x1, y2 - y1) / 11));
    for (let k = 0; k < n; k++) path.push([x1 + ((x2 - x1) * k) / n + (r() - 0.5) * 5, y1 + ((y2 - y1) * k) / n + (r() - 0.5) * 5]);
  }
  path.push(line[line.length - 1]);
  const d = `M${pts(path).replace(/ /g, ' L')}`;
  const a = [];
  const b = [];
  path.forEach(([x, y], i) => {
    const [px, py] = path[Math.max(0, i - 1)];
    const [qx, qy] = path[Math.min(path.length - 1, i + 1)];
    const l = Math.hypot(qx - px, qy - py) || 1;
    const w = crack * 5 * (r() < 0.16 ? 0.12 : 0.4 + r() * 0.9);
    a.push([x - ((qy - py) / l) * w, y + ((qx - px) / l) * w]);
    b.push([x + ((qy - py) / l) * w, y - ((qx - px) / l) * w]);
  });
  const wide = 7 + crack * 9;
  return `<g fill="none" stroke-linejoin="round"><path d="${d}" stroke="#120d24" stroke-width="${f(wide * 1.7)}" opacity=".34" filter="url(#ID-soft3)"/><path d="${d}" stroke="#fff" stroke-width="${f(wide * 0.5)}" opacity=".4" transform="translate(-3 -4)" filter="url(#ID-soft1)"/><path d="${d}" stroke="#1a1433" stroke-width="1.6" opacity=".55"/>${crack ? `<polygon points="${pts([...a, ...b.reverse()])}" fill="${PAPER}" stroke="#2f274755" stroke-width=".8"/>` : ''}</g>`;
}

function fingerprint(x, y, angle) {
  let ridges = '';
  for (let i = 1; i < 10; i++) ridges += `<path d="M${-i * 5.4},${i * 3.4} C${-i * 6.6},${-i * 6.4} ${i * 6.6},${-i * 6.8} ${i * 5.6},${i * 3.8}" stroke-dasharray="${17 + i * 7} ${3 + (i % 3) * 3}"/>`;
  return `<g transform="translate(${x} ${y}) rotate(${angle})" opacity=".42"><ellipse rx="54" ry="66" cy="-6" fill="#fff" opacity=".32" filter="url(#ID-soft)"/><g fill="none" stroke="#6b5f86" stroke-width="2.2" stroke-linecap="round" opacity=".7">${ridges}</g></g>`;
}

function grime(x, y, w, h, seed) {
  const r = rng(seed);
  let out = '';
  for (let i = 0; i < 9; i++) out += `<ellipse cx="${f(x + (r() - 0.5) * w * 8)}" cy="${f(y + (r() - 0.5) * h * 8)}" rx="${f(w * (1.4 + r() * 2.2))}" ry="${f(h * (1.4 + r() * 2.2))}" opacity="${f((0.12 + r() * 0.2) * 100) / 100}"/>`;
  return `<g fill="#6a4a26" filter="url(#ID-soft3)">${out}</g>`;
}

function water(seed) {
  const r = rng(seed);
  const edge = (y0, amp) => {
    let d = `M-10,${y0}`;
    for (let x = 0; x < 6; x++) d += ` q${f(26 + r() * 20)},${f(-amp * (0.4 + r()))} ${f(64 + r() * 4)},${f((r() - 0.5) * amp)} t44,${f((r() - 0.5) * amp)}`;
    return d;
  };
  const line = edge(690, 38);
  let ripple = '';
  for (let i = 0; i < 6; i++) ripple += `<path d="${edge(722 + i * 28, 16)}" stroke="${i % 2 ? '#fff' : '#1a1433'}" stroke-width="13" opacity="${i % 2 ? 0.2 : 0.17}"/>`;
  return `<path d="${line} V900 H-10Z" fill="#a8763a" opacity=".3"/><g fill="none" filter="url(#ID-soft3)">${ripple}</g><g fill="none"><path d="${line}" stroke="#7a4a1a" stroke-width="15" opacity=".3" filter="url(#ID-soft3)"/><path d="${line}" stroke="#6a3d12" stroke-width="3.4" opacity=".75"/><path d="${line}" stroke="#8a5a26" stroke-width="2" opacity=".5" transform="translate(4 22)"/></g>`;
}

const pinhole = (x, y) =>
  `<g transform="translate(${x} ${y})"><circle r="19" fill="#1a1433" opacity=".25" filter="url(#ID-soft3)"/><circle r="11.5" fill="${PAPER}"/><circle r="7.5" fill="#1d1730"/><path d="M-8-8 L-15-13 M9-7 L15-12 M9 8 L16 13 M-8 9 L-13 15" stroke="${PAPER}" stroke-width="2.4" stroke-linecap="round"/></g>`;

const penMark = `<g fill="none" stroke="#23307a" stroke-linecap="round" stroke-linejoin="round" opacity=".92"><path d="M392,690 c4,-34 10,-58 14,-62 c26,-8 34,20 -8,30 c14,8 26,22 40,30" stroke-width="7"/><path d="M462,684 l1,1 M476,632 l-4,56 M476,656 c16,-12 26,-18 34,-24 M478,656 c14,12 26,22 38,30" stroke-width="7"/><path d="M380,712 c50,-10 100,-12 158,-6" stroke-width="4.5"/></g>`;

/** Top layer lifted off one corner (front, top right). */
const peel = `<g><path d="M470,-6 H636 V170 C600,120 548,60 470,-6Z" fill="#c8ab7c"/><g stroke="#a78a5c" stroke-width="1.5" opacity=".7"><path d="M510,10 l60,44 M548,8 l70,62 M590,6 l40,40 M566,72 l58,66 M596,70 l34,40"/></g><path d="M470,-6 C548,60 600,120 636,170" fill="none" stroke="${PAPER}" stroke-width="5"/><path d="M470,-6 C462,58 520,148 636,170 C590,108 540,52 470,-6Z" fill="#1a1433" opacity=".35" transform="translate(-9 12)" filter="url(#ID-soft3)"/><path d="M470,-6 C470,52 528,138 636,170 C594,112 542,54 470,-6Z" fill="url(#ID-curl)" stroke="#8f86a3" stroke-width="1"/></g>`;

const fold = (seed, flip) => {
  const y = flip ? [452, 420, 446, 424, 440] : [440, 424, 446, 420, 452];
  return `<rect x="-5" y="430" width="640" height="460" fill="#1a1433" opacity=".17"/><rect x="-5" y="330" width="640" height="104" fill="url(#ID-fold)"/>${crease([[-6, y[0]], [150, y[1]], [310, y[2]], [470, y[3]], [636, y[4]]], 1.5, seed)}`;
};

// Print line across the art on a fresh card: a factory mark, not wear
const printLine = '<path d="M52,214 H578" stroke="#fff" stroke-width="1.5" opacity=".75"/>';

/** surface = shows best under angled light. solid = always obvious. Back marks that go through the card are mirrored. */
const WEAR = {
  NM: {
    front: () => ({ surface: printLine, solid: chip(right(35), 6, 0.35, 3) }),
    back: () => ({ surface: '', solid: chip(right(9), 1.2, 0.7, 5) + chip(CORNER.bl, 2, 0.4, 6) }),
  },
  LP: {
    front: () => ({
      surface: scratch(196, 262, 18, 32, 2.4, 0.8) + scratch(236, 250, 14, 29, 1.8, 0.65) + scratch(178, 306, 11, 35, 1.6, 0.55) + scratch(420, 336, 9, -20, 1.4, 0.45) + fingerprint(430, 612, 18),
      solid: chip(left(31), 26, 0.55, 11) + chip(right(66), 9, 0.4, 12),
    }),
    back: () => ({
      surface: scuff(400, 545, 26, 20, 34, 0.42, 21),
      solid: [20, 23.5, 26, 30, 33.5].map((y, i) => chip(right(y), 1.4 + (i % 2) * 0.8, 0.85, 30 + i)).join('') + chip(CORNER.bl, 7, 0.8, 36) + chip(CORNER.tr, 4, 0.5, 37) + chip(left(50), 1.5, 0.7, 38),
    }),
  },
  MP: {
    front: () => ({
      surface:
        [[250, 240, 46, 24], [300, 262, 42, -31], [212, 300, 30, 52], [380, 232, 28, 18], [396, 318, 34, -22], [160, 230, 20, 66], [470, 280, 24, 41], [330, 380, 26, 8]].map(([x, y, l, a], i) => scratch(x, y, l, a, 2.6, 0.62 + (i % 3) * 0.12)).join('') +
        dent(490, 580, 4.6, 4.4) + scuff(300, 640, 20, 9, -8, 0.4, 41),
      solid: chip(left(40), 44, 0.7, 42) + chip(top(32), 14, 0.6, 43) + chip(right(41), 5, 2.4, 44) + chip(CORNER.br, 8, 1.1, 45) + crease([[-4, 762], [52, 812], [104, 884]], 0.22, 46),
    }),
    back: () => ({
      surface: dent(240, 600, 6.4, 4.4, -18) + scuff(390, 330, 26, 14, 20, 0.5, 51),
      solid: chip(left(36), 42, 1.1, 52) + chip(right(60), 26, 0.9, 53) + chip(bottom(28), 18, 0.8, 54) + chip(CORNER.br, 12, 1.9, 55) + chip(CORNER.tr, 8, 1.2, 56) + chip(CORNER.bl, 7, 1.1, 57) + crease([[634, 762], [578, 812], [526, 884]], 0.3, 58),
    }),
  },
  HP: {
    front: () => ({
      surface: scuff(330, 290, 46, 26, 22, 1, 61) + scuff(230, 610, 34, 16, -14, 0.8, 62) + scuff(470, 720, 20, 18, 60, 0.7, 63) + dent(486, 520, 7, 5, 24) + dent(150, 720, 5, 6),
      solid:
        grime(310, 750, 34, 12, 64) + chip(left(46), 74, 1.5, 65) + chip(right(48), 70, 1.6, 66) + chip(top(38), 40, 1.3, 67) + chip(bottom(30), 48, 1.3, 68) + Object.values(CORNER).map((c, i) => chip(c, 13, 2.6, 69 + i)).join('') + crease([[238, -5], [186, 70], [112, 168], [-5, 252]], 0.62, 74),
    }),
    back: () => ({
      surface: scuff(410, 630, 40, 26, -24, 0.95, 81) + scuff(200, 330, 34, 24, 16, 0.8, 82) + dent(144, 520, 7, 5, -24),
      solid:
        chip(left(46), 78, 2.2, 83) + chip(right(48), 74, 2, 84) + chip(top(28), 44, 1.7, 85) + chip(bottom(32), 50, 1.9, 86) + Object.values(CORNER).map((c, i) => chip(c, 15, 3.5, 87 + i)).join('') + crease([[392, -5], [444, 70], [518, 168], [635, 252]], 0.85, 92),
    }),
  },
  DMG: {
    front: () => ({
      surface: scuff(300, 280, 44, 24, 18, 0.8, 101) + scuff(420, 540, 30, 14, -12, 0.7, 102),
      solid:
        water(103) + chip(left(44), 80, 1.8, 104) + chip(right(58), 40, 1.7, 105) + chip(top(24), 36, 1.5, 106) + chip(bottom(32), 50, 1.8, 107) + chip(CORNER.tl, 14, 2.8, 108) + chip(CORNER.bl, 15, 3, 109) + chip(CORNER.br, 15, 3, 110) + fold(111, false) + pinhole(104, 500) + penMark + peel,
    }),
    back: () => ({
      surface: scuff(330, 600, 40, 20, -20, 0.8, 121) + scuff(420, 260, 30, 20, 30, 0.7, 122),
      solid:
        water(123) + chip(left(60), 44, 2.2, 124) + chip(right(46), 80, 2.1, 125) + chip(top(34), 46, 1.9, 126) + chip(bottom(32), 50, 2, 127) + chip(CORNER.tl, 16, 3.6, 128) + chip(CORNER.tr, 15, 3.2, 129) + chip(CORNER.br, 16, 3.6, 130) + chip(CORNER.bl, 14, 3, 131) + fold(132, true) + pinhole(526, 500),
    }),
  },
};

// ── The card itself: an original design ─────────────────────────────────────

const text = (x, y, size, str, extra = '') => `<text x="${x}" y="${y}" font-size="${size}" ${extra}>${str}</text>`;

const FRONT = `
  <rect width="630" height="880" fill="url(#ID-edge)"/>
  <rect x="24" y="24" width="582" height="832" rx="16" fill="url(#ID-body)" stroke="LINE" stroke-width="2"/>
  <g font-weight="600" fill="INK">
    <rect x="42" y="36" width="78" height="24" rx="12" fill="#fffaf0" stroke="LINE" stroke-width="2"/>${text(81, 54, 16, 'Basic', 'text-anchor="middle" font-weight="500" fill="#2f2747"')}
    ${text(42, 96, 38, 'Glimmerpuff')}
    ${text(478, 94, 19, 'HP', 'text-anchor="end"')}${text(546, 95, 37, '90', 'text-anchor="end"')}
  </g>
  <circle cx="573" cy="83" r="17" fill="url(#ID-orb)" stroke="#fff8e4" stroke-width="3"/><path d="M561,86c5-7 8 3 13-1s6-6 11-3" fill="none" stroke="#fffbe8" stroke-width="3.6" stroke-linecap="round"/>
  <rect x="42" y="110" width="546" height="326" rx="9" fill="url(#ID-edge)"/><rect x="42" y="110" width="546" height="326" rx="9" fill="none" stroke="#ffffff" stroke-opacity=".7" stroke-width="3"/>
  <g clip-path="url(#ID-art)">
    <image href="assets/scene-wide.webp" x="-20" y="80" width="670" height="419" preserveAspectRatio="xMidYMid slice"/>
    <circle cx="315" cy="268" r="176" fill="url(#ID-glow)"/>
    <ellipse cx="318" cy="396" rx="84" ry="12" fill="#3d2a4a" opacity=".38"/>
    <g stroke="#2f2747" stroke-width="5" stroke-linejoin="round" stroke-linecap="round">
      <path d="M392,330c44-10 62-52 40-76 -4 28-26 34-52 38z" fill="#ffd873"/>
      <path d="M262,214c-34-32-42-74-26-96 26 12 56 44 58 82z" fill="#ffe9c4"/><path d="M368,214c34-32 42-74 26-96 -26 12-56 44-58 82z" fill="#ffe9c4"/>
      <path d="M264,196c-16-22-22-42-18-58M366,196c16-22 22-42 18-58" stroke="#f29a72" stroke-width="9" opacity=".8"/>
      <circle cx="315" cy="290" r="98" fill="url(#ID-puff)"/>
      <path d="M262,380c-6 14 26 18 34 6M368,380c6 14-26 18-34 6" fill="#ffd873"/>
    </g>
    <ellipse cx="282" cy="286" rx="13" ry="17" fill="#2f2747"/><ellipse cx="348" cy="286" rx="13" ry="17" fill="#2f2747"/><circle cx="286" cy="279" r="5" fill="#fff"/><circle cx="352" cy="279" r="5" fill="#fff"/>
    <ellipse cx="256" cy="312" rx="14" ry="8" fill="#f58f7c" opacity=".7"/><ellipse cx="374" cy="312" rx="14" ry="8" fill="#f58f7c" opacity=".7"/>
    <path d="M304,312q11,12 22,0" fill="none" stroke="#2f2747" stroke-width="5" stroke-linecap="round"/>
    <path d="M240,262a82 82 0 0 1 48-46" fill="none" stroke="#fff" stroke-width="11" stroke-linecap="round" opacity=".9"/>
  </g>
  <rect x="42" y="446" width="546" height="30" rx="8" fill="url(#ID-edge)"/>${text(315, 467, 17, 'Bubble Spirit, floats at sunset, 31 cm, 0.4 kg', 'text-anchor="middle" font-weight="500" fill="BARINK"')}
  <g fill="INK">
    <circle cx="66" cy="528" r="15" fill="url(#ID-orb)" stroke="#8a5a14" stroke-width="2"/>${text(98, 540, 32, 'Pollen Pop', 'font-weight="600"')}${text(580, 540, 34, '30', 'text-anchor="end" font-weight="600"')}
    ${text(48, 574, 20.5, 'Flip a coin. If heads, the bubble bursts twice.')}
    <path d="M48,602H582" stroke="LINE" stroke-width="2" opacity=".6"/>
    <circle cx="66" cy="640" r="15" fill="url(#ID-orb)" stroke="#8a5a14" stroke-width="2"/><circle cx="100" cy="640" r="15" fill="#8fc7ee" stroke="#2f5a7a" stroke-width="2"/>${text(132, 652, 32, 'Golden Drift', 'font-weight="600"')}${text(580, 652, 34, '70', 'text-anchor="end" font-weight="600"')}
    ${text(48, 686, 20.5, 'Float past the grass and land behind the mill.')}
    <path d="M42,728H588" stroke="LINE" stroke-width="2" opacity=".6"/>
    ${text(48, 760, 19, 'Lab note: it hums when the wind changes.', 'font-weight="400"')}
    ${text(48, 836, 18, '001/100', 'font-weight="600"')}<path d="M126,820l3.8 8 8.8 1.200-6.4 6 1.6 8.800-7.800-4.200-7.8 4.2 1.600-8.800-6.400-6 8.800-1.200z"/>
    ${text(582, 836, 17, 'PokéVault Condition Lab', 'text-anchor="end"')}
  </g>
  <path d="M0,0H630V880H0Z" fill="url(#ID-gloss)"/>`;

const rays = Array.from({ length: 24 }, (_, i) => {
  const a = (i / 24) * 2 * Math.PI;
  const w = 0.055;
  const p = (r, k) => `${f(315 + Math.cos(a + k) * r)},${f(440 + Math.sin(a + k) * r)}`;
  return `<polygon points="${p(150, -w)} ${p(i % 2 ? 214 : 250, 0)} ${p(150, w)}"/>`;
}).join('');

const BACK = `
  <rect width="630" height="880" fill="url(#ID-navy)"/>
  <g fill="none" stroke="#6f97e6" stroke-linecap="round" opacity=".34"><path d="M60,700c150,70 330,40 400-90s-20-280-170-270-170,190-40,220" stroke-width="30"/><path d="M570,180c-150-70-330-40-400 90s20,280 170,270 170-190 40-220" stroke-width="30"/><path d="M96,120c90-60 220-60 300-10M534,760c-90,60-220,60-300,10" stroke-width="22"/></g>
  <rect x="34" y="34" width="562" height="812" rx="26" fill="none" stroke="#e9b949" stroke-width="5"/><rect x="45" y="45" width="540" height="790" rx="18" fill="none" stroke="#e9b949" stroke-width="1.6" opacity=".7"/>
  <g fill="#e9b949" opacity=".85">${rays}</g>
  <circle cx="315" cy="440" r="142" fill="#13204a"/><circle cx="315" cy="440" r="128" fill="url(#ID-ball)" stroke="#fff0be" stroke-width="5"/>
  <path d="M191,462c46-58 78,26 124-12s78-60 124-20" fill="none" stroke="#fffbe8" stroke-width="22" stroke-linecap="round"/><path d="M315,344v32M274,354l12 25M356,354l-12 25" stroke="#b86a1c" stroke-width="13" stroke-linecap="round"/><ellipse cx="250" cy="378" rx="26" ry="15" transform="rotate(-38 250 378)" fill="#fff" opacity=".9"/>
  <g font-weight="600" fill="#ffd873" text-anchor="middle" stroke="#0e1838" stroke-width="9" paint-order="stroke" stroke-linejoin="round">${text(315, 150, 70, 'PokéVault')}<g transform="rotate(180 315 440)">${text(315, 150, 70, 'PokéVault')}</g></g>
  <path d="M0,0H630V880H0Z" fill="url(#ID-gloss)"/>`;

const DEFS = `

  <radialGradient id="ID-orb" cx=".35" cy=".3"><stop stop-color="#fff0b8"/><stop offset="1" stop-color="#f09a24"/></radialGradient>
  <radialGradient id="ID-ball" cx=".34" cy=".26" r=".9"><stop stop-color="#fff0b0"/><stop offset=".5" stop-color="#ffc94a"/><stop offset="1" stop-color="#d9851c"/></radialGradient>
  <radialGradient id="ID-puff" cx=".36" cy=".28" r=".85"><stop stop-color="#fff"/><stop offset=".45" stop-color="#ffeecb"/><stop offset=".8" stop-color="#ffcfa0"/><stop offset="1" stop-color="#f2a5b4"/></radialGradient>
  <radialGradient id="ID-glow"><stop stop-color="#fff6d0" stop-opacity=".95"/><stop offset="1" stop-color="#fff6d0" stop-opacity="0"/></radialGradient>
  <linearGradient id="ID-glint" x2="1" y2="1"><stop stop-color="#fff"/><stop offset=".3" stop-color="#c9ced9"/><stop offset=".5" stop-color="#fdfdff"/><stop offset=".72" stop-color="#b4bccb"/><stop offset="1" stop-color="#f4f6fa"/></linearGradient>
  <linearGradient id="ID-holo" x2="1" y2=".7"><stop stop-color="#7fe3ff"/><stop offset=".2" stop-color="#c7a4ff"/><stop offset=".4" stop-color="#ff9fcf"/><stop offset=".6" stop-color="#ffe07a"/><stop offset=".8" stop-color="#9ff0b4"/><stop offset="1" stop-color="#7fc8ff"/></linearGradient>
  <linearGradient id="ID-navy" x2=".5" y2="1"><stop stop-color="#2c4da3"/><stop offset=".5" stop-color="#1c3277"/><stop offset="1" stop-color="#14245a"/></linearGradient>
  <linearGradient id="ID-gloss" x2="1" y2=".8"><stop offset=".12" stop-color="#fff" stop-opacity="0"/><stop offset=".3" stop-color="#fff" stop-opacity=".2"/><stop offset=".36" stop-color="#fff" stop-opacity=".04"/><stop offset=".7" stop-color="#fff" stop-opacity="0"/></linearGradient>
  <radialGradient id="ID-dent" cx=".62" cy=".7" r=".8"><stop stop-color="#1a1433" stop-opacity=".12"/><stop offset=".6" stop-color="#1a1433" stop-opacity=".3"/><stop offset="1" stop-color="#1a1433" stop-opacity=".62"/></radialGradient>
  <linearGradient id="ID-curl" x1="1" y1="0" x2="0" y2="1"><stop stop-color="#b9b0c4"/><stop offset=".45" stop-color="#fdfbf6"/><stop offset="1" stop-color="#9c93ac"/></linearGradient>
  <linearGradient id="ID-fold" x2="0" y2="1"><stop stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#fff" stop-opacity=".34"/></linearGradient>
  <linearGradient id="ID-rake" x2="1" y2=".25"><stop stop-color="#fff2c9" stop-opacity=".62"/><stop offset=".4" stop-color="#fff2c9" stop-opacity=".12"/><stop offset="1" stop-color="#fff2c9" stop-opacity="0"/></linearGradient>
  <clipPath id="ID-art"><rect x="50" y="118" width="530" height="310" rx="4"/></clipPath>
  <filter id="ID-soft" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="16"/></filter><filter id="ID-soft3" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="5"/></filter><filter id="ID-soft1" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="1.5"/></filter>`;

/** Card outline. Worn cards have blunter corners, and the damaged one has a tear right through one side. */
function outline(tier, side) {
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
  art: '<rect x="50" y="118" width="530" height="310"/>',
  around: '<path fill-rule="evenodd" clip-rule="evenodd" d="M0,0H630V880H0ZM50,118V428H580V118Z"/>',
  all: '<rect width="630" height="880"/>',
};

function foilLayer({ area, pattern }) {
  if (!AREA[area]) return '';
  const [w, h, art] = FOILS[pattern] || FOILS.mirror;
  return `<defs><pattern id="ID-foil" width="${w}" height="${h}" patternUnits="userSpaceOnUse"><g fill="#fff">${art}</g></pattern><clipPath id="ID-area">${AREA[area]}</clipPath></defs><g class="sp-holo" clip-path="url(#ID-area)"><rect class="sp-hue" x="-315" width="1260" height="880" fill="url(#ID-holo)"/><rect class="sp-tile" width="630" height="880" fill="url(#ID-foil)"/></g>`;
}

const cache = new Map();
let serial = 0;

/**
 * look: from card-look.js. measure: [x1, y1, x2, y2, 'text'] draws a ruler line across a flaw.
 * @param {{ tier: string, side: 'front'|'back', image?: string|null, focus?: { x: number, y: number, size: number }|null, label?: string }} o
 *   image: front picture of a real card, shown in place of the original art. focus: show only a square, in drawing units.
 */
export function specimenSvg({ tier, side, image = null, focus = null, label = '', look = SAMPLE_LOOK, measure = null }) {
  const key = `${tier}-${side}`;
  if (!cache.has(key)) cache.set(key, WEAR[tier][side]());
  const { surface, solid } = cache.get(key);
  serial += 1;
  const id = `sp${serial}`;
  const shape = outline(tier, side);
  const safeImage = image ? String(image).replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;') : '';
  const face = side === 'back' ? BACK : safeImage ? `<rect width="630" height="880" fill="#cfc6dd"/><image class="sp-real" href="${safeImage}" width="630" height="880" preserveAspectRatio="none"/>` : FRONT;
  const foil = side === 'front' ? foilLayer(look.foil) : '';
  const shiny = side === 'front' && (look.foil.area === 'around' || look.foil.area === 'all');
  const grads = `<linearGradient id="ID-edge" x2="1" y2="1"><stop stop-color="${mix(look.edge, '#ffffff', 0.42)}"/><stop offset=".4" stop-color="${look.edge}"/><stop offset=".7" stop-color="${mix(look.edge, '#ffffff', 0.3)}"/><stop offset="1" stop-color="${mix(look.edge, '#1a1433', 0.22)}"/></linearGradient><linearGradient id="ID-body" x2=".3" y2="1"><stop stop-color="${mix(look.body, '#ffffff', 0.45)}"/><stop offset=".55" stop-color="${mix(look.body, '#ffffff', 0.12)}"/><stop offset="1" stop-color="${mix(look.body, '#1a1433', 0.08)}"/></linearGradient>`;
  let ruler = '';
  if (measure && focus) {
    const [x1, y1, x2, y2] = measure;
    const k = focus.size / 210;
    const l = Math.hypot(x2 - x1, y2 - y1) || 1;
    const nx = (-(y2 - y1) / l) * 7 * k;
    const ny = ((x2 - x1) / l) * 7 * k;
    const d = `M${f(x1 - nx)},${f(y1 - ny)}L${f(x1 + nx)},${f(y1 + ny)}M${f(x1)},${f(y1)}L${f(x2)},${f(y2)}M${f(x2 - nx)},${f(y2 - ny)}L${f(x2 + nx)},${f(y2 + ny)}`;
    ruler = `<g fill="none" stroke-linecap="round"><path d="${d}" stroke="#fff" stroke-width="${f(5.5 * k)}"/><path d="${d}" stroke="#e0335e" stroke-width="${f(2.6 * k)}"/></g>`;
  }
  const torn = tier === 'DMG' ? `<path d="${shape}" fill="none" stroke="${PAPER}" stroke-width="13" stroke-linejoin="round"/><path d="${shape}" fill="none" stroke="#c8ab7c" stroke-width="5" stroke-linejoin="round"/>` : '';
  const box = focus ? `${f(focus.x - focus.size / 2)} ${f(focus.y - focus.size / 2)} ${focus.size} ${focus.size}` : `0 0 ${W} ${H}`;
  return `<svg class="cl-card-svg" viewBox="${box}" xmlns="http://www.w3.org/2000/svg" ${label ? `role="img" aria-label="${label}"` : 'aria-hidden="true"'} font-family="Fredoka, system-ui, sans-serif">
    <defs>${DEFS}${grads}<clipPath id="ID-card"><path d="${shape}"/></clipPath></defs>
    <g clip-path="url(#ID-card)">${face}${foil}<rect class="sp-dim" width="630" height="880" fill="#171130"/><g class="sp-surface">${surface}</g><g class="sp-solid">${torn}${solid}</g><rect class="sp-rake" width="630" height="880" fill="url(#ID-rake)"/></g>
    <path d="${shape}" fill="none" stroke="#2f274766" stroke-width="1.5"/>${ruler}</svg>`
    .replace(/WORN/g, shiny ? 'url(#ID-glint)' : PAPER)
    .replace(/BARINK/g, inkOn(look.edge))
    .replace(/"INK"/g, `"${inkOn(mix(look.body, '#ffffff', 0.15))}"`)
    .replace(/"LINE"/g, `"${mix(look.edge, '#1a1433', 0.35)}"`)
    .replace(/ID-/g, `${id}-`);
}
