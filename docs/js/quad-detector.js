/**
 * Pure zero-build Canvas/JS multi-card quadrilateral detector & perspective warper.
 *
 * V2 100% dual-parity mirror of ml/quad_detector.py:
 * - Multi-pathway segmentation: edge-enclosed flood-fill, border-color deviation,
 *   Otsu adaptive luminance, chroma/saturation foreground (separates cards from dark desks,
 *   blank white paper & diagonal glare beams), and local-mean binder-pocket splitter
 * - Coarse Pyramid Pass (workMaxSide=160, edgeSup>=0.18) triggered when measureImageQuality()
 *   reports isBlurry OR normal pass returns fallback / conf < 0.55 — rescues heavily defocused
 *   webcam photos with zero latency/regression impact on crisp photos
 * - Green-Ring Trust Mode (options.ringAligned=true): prevents partial interior boxes, white
 *   slab headers, or blurry edges from slicing cards aligned in the 2.5:3.5 camera ring; accepts
 *   only well-centered full-card quads (score>=0.68, areaFrac>=0.42, 0.56<=aspect<=0.84,
 *   distCenter<=0.20), otherwise returns clean 8%-trimmed inner-ring crop (confidence=0.72,
 *   source='ring-trust'), plus attaches optional `_ringCrop` canvas fallback when conf < 0.82
 * - Interior texture validation, card-back blue-oval penalty, PSA/CGC/BGS slab inner-card
 *   extraction, multi-card merged-blob splitting, and content-verified tight-scan guard
 */

import { measureImageQuality } from './image-enhance.js?v=13';

export const CANONICAL_W = 245;
export const CANONICAL_H = 342;
const CARD_ASPECT = CANONICAL_W / CANONICAL_H;
const OCR_HI_RES_MIN_WIDTH = 260;

const COARSE_WORK_MAX_SIDE = 160;
const RING_TRUST_TRIM_FRAC = 0.08;
const RING_TRUST_MIN_SCORE = 0.68;
const RING_TRUST_MIN_AREA = 0.42;
const RING_TRUST_MIN_ASPECT = 0.56;
const RING_TRUST_MAX_ASPECT = 0.84;
const RING_TRUST_MAX_DIST_CENTER = 0.20;
const RING_TRUST_FALLBACK_CONF = 0.72;
const RING_ALT_CROP_CONF_THRESHOLD = 0.82;
const LANDSCAPE_QUAD_RATIO = 1.18;
const ALT_CROP_CONF_THRESHOLD = 0.72;
const ALT_CROP_MIN_BBOX_AREA = 0.28;
const ALT_CENTER_FRAC = 0.80;
const ALT_FULL_TRIM_FRAC = 0.04;
const EDGE_PROJ_WORK_MAX_SIDE = 160;
const EDGE_PROJ_TRIGGER_CONF = 0.56;
const EDGE_PROJ_ACCEPT_SCORE = 1.01;
const EDGE_PROJ_EMPTY_ACCEPT_SCORE = 0.90;

// Persistent reusable offscreen working canvases (acquired with willReadFrequently: true)
const _workCanvases = {
  seg: { canvas: null, ctx: null },
  ep: { canvas: null, ctx: null },
};

function getWorkCanvasCtx(slotName, w, h) {
  const slot = _workCanvases[slotName];
  if (!slot.canvas) {
    slot.canvas = document.createElement('canvas');
    slot.canvas.width = w;
    slot.canvas.height = h;
    slot.ctx = slot.canvas.getContext('2d', { willReadFrequently: true });
  } else if (slot.canvas.width !== w || slot.canvas.height !== h) {
    slot.canvas.width = w;
    slot.canvas.height = h;
  } else {
    slot.ctx.clearRect(0, 0, w, h);
  }
  return slot.ctx;
}

// Grow-only named typed-array scratch pools returning exact-length views (zero per-frame GC churn)
const _f32Scratch = Object.create(null);
const _f64Scratch = Object.create(null);
const _u8Scratch = Object.create(null);
const _i32Scratch = Object.create(null);

function getF32(name, len) {
  let buf = _f32Scratch[name];
  if (!buf || buf.length < len) {
    buf = new Float32Array(len);
    _f32Scratch[name] = buf;
  }
  return buf.length === len ? buf : buf.subarray(0, len);
}

function getF64(name, len) {
  let buf = _f64Scratch[name];
  if (!buf || buf.length < len) {
    buf = new Float64Array(len);
    _f64Scratch[name] = buf;
  }
  return buf.length === len ? buf : buf.subarray(0, len);
}

function getU8(name, len) {
  let buf = _u8Scratch[name];
  if (!buf || buf.length < len) {
    buf = new Uint8Array(len);
    _u8Scratch[name] = buf;
  }
  return buf.length === len ? buf : buf.subarray(0, len);
}

function getI32(name, len) {
  let buf = _i32Scratch[name];
  if (!buf || buf.length < len) {
    buf = new Int32Array(len);
    _i32Scratch[name] = buf;
  }
  return buf.length === len ? buf : buf.subarray(0, len);
}

/**
 * Normalize HTMLCanvasElement | HTMLImageElement | ImageBitmap | HTMLVideoElement into a canvas.
 * @param {HTMLCanvasElement|HTMLImageElement|ImageBitmap|HTMLVideoElement} source
 * @returns {HTMLCanvasElement}
 */
export function sourceToCanvas(source) {
  if (typeof HTMLCanvasElement !== 'undefined' && source instanceof HTMLCanvasElement) {
    return source;
  }
  if (source && typeof source.getContext === 'function' && typeof source.width === 'number') {
    return source;
  }
  const w = source.naturalWidth || source.videoWidth || source.width || 0;
  const h = source.naturalHeight || source.videoHeight || source.height || 0;
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, w);
  canvas.height = Math.max(1, h);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function boxBlur3(arr, w, h, outBuf = null) {
  const n = w * h;
  const tmp = getF32('blurTmp', n);
  const out = outBuf || new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < w ? x + 1 : w - 1;
      tmp[row + x] = 0.25 * arr[row + xm] + 0.5 * arr[row + x] + 0.25 * arr[row + xp];
    }
  }
  for (let y = 0; y < h; y++) {
    const ym = (y > 0 ? y - 1 : 0) * w;
    const yc = y * w;
    const yp = (y + 1 < h ? y + 1 : h - 1) * w;
    for (let x = 0; x < w; x++) {
      out[yc + x] = 0.25 * tmp[ym + x] + 0.5 * tmp[yc + x] + 0.25 * tmp[yp + x];
    }
  }
  return out;
}

function boxMean2D(arr, w, h, radius) {
  const n = w * h;
  const r = Math.max(1, Math.min(radius, Math.floor(Math.min(w, h) / 2)));
  const tmp = getF32('bmTmp', n);
  const out = getF32('bmOut', n);
  const pref = getF64('bmPref', Math.max(w, h) + 1);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    pref[0] = 0;
    for (let x = 0; x < w; x++) pref[x + 1] = pref[x] + arr[row + x];
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(w, x + r + 1);
      tmp[row + x] = (pref[x1] - pref[x0]) / (x1 - x0);
    }
  }
  for (let x = 0; x < w; x++) {
    pref[0] = 0;
    for (let y = 0; y < h; y++) pref[y + 1] = pref[y] + tmp[y * w + x];
    for (let y = 0; y < h; y++) {
      const y0 = Math.max(0, y - r);
      const y1 = Math.min(h, y + r + 1);
      out[y * w + x] = (pref[y1] - pref[y0]) / (y1 - y0);
    }
  }
  return out;
}

function otsuThreshold(luma) {
  const hist = getF64('otsuHist', 256);
  hist.fill(0);
  const n = luma.length;
  for (let i = 0; i < n; i++) {
    const v = luma[i] < 0 ? 0 : (luma[i] > 255 ? 255 : luma[i] | 0);
    hist[v]++;
  }
  let sumTotal = 0;
  for (let t = 0; t < 256; t++) sumTotal += t * hist[t];
  let wBg = 0;
  let sumBg = 0;
  let bestVar = -1;
  let bestT = 128;
  for (let t = 0; t < 256; t++) {
    wBg += hist[t];
    if (wBg <= 0) continue;
    const wFg = n - wBg;
    if (wFg <= 0) break;
    sumBg += t * hist[t];
    const mBg = sumBg / wBg;
    const mFg = (sumTotal - sumBg) / wFg;
    const v = wBg * wFg * (mBg - mFg) * (mBg - mFg);
    if (v > bestVar) {
      bestVar = v;
      bestT = t;
    }
  }
  return bestT;
}

function sobelMag(ch, w, h, outBuf = null) {
  const out = outBuf || new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const ym = (y > 0 ? y - 1 : 0) * w;
    const yc = y * w;
    const yp = (y + 1 < h ? y + 1 : h - 1) * w;
    for (let x = 0; x < w; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < w ? x + 1 : w - 1;
      const gx =
        -ch[ym + xm] + ch[ym + xp] -
        2 * ch[yc + xm] + 2 * ch[yc + xp] -
        ch[yp + xm] + ch[yp + xp];
      const gy =
        -ch[ym + xm] - 2 * ch[ym + x] - ch[ym + xp] +
        ch[yp + xm] + 2 * ch[yp + x] + ch[yp + xp];
      out[yc + x] = Math.hypot(gx, gy) * 0.25;
    }
  }
  return out;
}

function computeGradients(rgba, w, h, skipPreblur = false, bank = 'norm') {
  const n = w * h;
  const r = getF32('cgR', n);
  const g = getF32('cgG', n);
  const b = getF32('cgB', n);
  const luma = getF32(`${bank}_luma`, n);
  const chroma = getF32(`${bank}_chroma`, n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const rv = rgba[p];
    const gv = rgba[p + 1];
    const bv = rgba[p + 2];
    r[i] = rv;
    g[i] = gv;
    b[i] = bv;
    luma[i] = 0.299 * rv + 0.587 * gv + 0.114 * bv;
    const mx = rv > gv ? (rv > bv ? rv : bv) : (gv > bv ? gv : bv);
    const mn = rv < gv ? (rv < bv ? rv : bv) : (gv < bv ? gv : bv);
    chroma[i] = mx - mn;
  }
  const rb = skipPreblur ? r : boxBlur3(r, w, h, getF32('cgRb', n));
  const gb = skipPreblur ? g : boxBlur3(g, w, h, getF32('cgGb', n));
  const bb = skipPreblur ? b : boxBlur3(b, w, h, getF32('cgBb', n));
  let lumaGradSrc;
  if (skipPreblur) {
    lumaGradSrc = luma;
  } else {
    lumaGradSrc = getF32('cgLumaBlur', n);
    for (let i = 0; i < n; i++) lumaGradSrc[i] = 0.299 * rb[i] + 0.587 * gb[i] + 0.114 * bb[i];
  }
  const gl = sobelMag(lumaGradSrc, w, h, getF32('cgGl', n));
  const gr = sobelMag(rb, w, h, getF32('cgGr', n));
  const gg = sobelMag(gb, w, h, getF32('cgGg', n));
  const gbb = sobelMag(bb, w, h, getF32('cgGbb', n));
  const grad = getF32(`${bank}_grad`, n);
  for (let i = 0; i < n; i++) {
    const gc = gr[i] > gg[i] ? (gr[i] > gbb[i] ? gr[i] : gbb[i]) : (gg[i] > gbb[i] ? gg[i] : gbb[i]);
    const gScaled = 0.85 * gc;
    grad[i] = gl[i] > gScaled ? gl[i] : gScaled;
  }
  return { grad, luma, chroma };
}

function percentile(arr, pct) {
  const n = arr.length;
  const step = Math.max(1, Math.floor(n / 8192));
  const sample = [];
  for (let i = 0; i < n; i += step) sample.push(arr[i]);
  sample.sort((a, b) => a - b);
  const idx = Math.min(sample.length - 1, Math.max(0, Math.floor((pct / 100) * sample.length)));
  return sample[idx];
}

function dilate3(mask, w, h, outBuf = null) {
  const out = outBuf || new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - 1);
    const y1 = Math.min(h - 1, y + 1);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - 1);
      const x1 = Math.min(w - 1, x + 1);
      let hit = 0;
      outer: for (let yy = y0; yy <= y1; yy++) {
        const row = yy * w;
        for (let xx = x0; xx <= x1; xx++) {
          if (mask[row + xx]) {
            hit = 1;
            break outer;
          }
        }
      }
      out[y * w + x] = hit;
    }
  }
  return out;
}

function erode3(mask, w, h, outBuf = null) {
  const out = outBuf || new Uint8Array(w * h);
  if (outBuf) out.fill(0);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      if (
        mask[idx] &&
        mask[idx - 1] && mask[idx + 1] &&
        mask[idx - w] && mask[idx - w - 1] && mask[idx - w + 1] &&
        mask[idx + w] && mask[idx + w - 1] && mask[idx + w + 1]
      ) {
        out[idx] = 1;
      }
    }
  }
  return out;
}

function floodBackgroundFromEdges(blocked, w, h) {
  const n = w * h;
  const visited = getU8('floodVisited', n);
  visited.fill(0);
  const queue = getI32('floodQueue', n);
  let head = 0;
  let tail = 0;

  const push = (idx) => {
    if (!visited[idx] && !blocked[idx]) {
      visited[idx] = 1;
      queue[tail++] = idx;
    }
  };

  for (let x = 0; x < w; x++) {
    push(x);
    push((h - 1) * w + x);
  }
  for (let y = 1; y < h - 1; y++) {
    push(y * w);
    push(y * w + (w - 1));
  }

  while (head < tail) {
    const idx = queue[head++];
    const x = idx % w;
    const y = (idx - x) / w;
    if (y > 0) push(idx - w);
    if (y + 1 < h) push(idx + w);
    if (x > 0) push(idx - 1);
    if (x + 1 < w) push(idx + 1);
  }
  return visited;
}

function connectedComponents(mask, w, h, minArea) {
  const n = w * h;
  const visited = getU8('ccVisited', n);
  visited.fill(0);
  const queue = getI32('ccQueue', n);
  const comps = [];

  for (let start = 0; start < w * h; start++) {
    if (!mask[start] || visited[start]) continue;
    visited[start] = 1;
    let head = 0;
    let tail = 0;
    queue[tail++] = start;
    const boundary = [];

    while (head < tail) {
      const idx = queue[head++];
      const x = idx % w;
      const y = (idx - x) / w;
      const isEdge =
        x === 0 || x === w - 1 || y === 0 || y === h - 1 ||
        !mask[idx - 1] || !mask[idx + 1] || !mask[idx - w] || !mask[idx + w];
      if (isEdge) boundary.push([x, y]);
      if (y > 0) {
        const ni = idx - w;
        if (mask[ni] && !visited[ni]) {
          visited[ni] = 1;
          queue[tail++] = ni;
        }
      }
      if (y + 1 < h) {
        const ni = idx + w;
        if (mask[ni] && !visited[ni]) {
          visited[ni] = 1;
          queue[tail++] = ni;
        }
      }
      if (x > 0) {
        const ni = idx - 1;
        if (mask[ni] && !visited[ni]) {
          visited[ni] = 1;
          queue[tail++] = ni;
        }
      }
      if (x + 1 < w) {
        const ni = idx + 1;
        if (mask[ni] && !visited[ni]) {
          visited[ni] = 1;
          queue[tail++] = ni;
        }
      }
    }

    if (tail >= minArea && boundary.length >= 12) {
      comps.push({ area: tail, boundary });
    }
  }
  return comps;
}

function convexHull(points) {
  if (points.length <= 3) return points.slice();
  const pts = points.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);

  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function polygonArea(pts) {
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    sum += a[0] * b[1] - a[1] * b[0];
  }
  return 0.5 * Math.abs(sum);
}

function minAreaRect(hull) {
  const n = hull.length;
  if (n < 3) return { quad: null, area: 0 };
  let bestArea = Infinity;
  let bestQuad = null;

  for (let i = 0; i < n; i++) {
    const p1 = hull[i];
    const p2 = hull[(i + 1) % n];
    const dx = p2[0] - p1[0];
    const dy = p2[1] - p1[1];
    const len = Math.hypot(dx, dy);
    if (len < 1e-9) continue;
    const ux = dx / len;
    const uy = dy / len;
    const vx = -uy;
    const vy = ux;

    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    for (let j = 0; j < n; j++) {
      const pu = hull[j][0] * ux + hull[j][1] * uy;
      const pv = hull[j][0] * vx + hull[j][1] * vy;
      if (pu < minU) minU = pu;
      if (pu > maxU) maxU = pu;
      if (pv < minV) minV = pv;
      if (pv > maxV) maxV = pv;
    }
    const area = (maxU - minU) * (maxV - minV);
    if (area < bestArea) {
      bestArea = area;
      bestQuad = [
        [minU * ux + minV * vx, minU * uy + minV * vy],
        [maxU * ux + minV * vx, maxU * uy + minV * vy],
        [maxU * ux + maxV * vx, maxU * uy + maxV * vy],
        [minU * ux + maxV * vx, minU * uy + maxV * vy],
      ];
    }
  }
  return { quad: bestQuad, area: bestArea };
}

function simplifyHullToQuad(hull, minOppRatio = 0) {
  if (hull.length < 4) return null;
  const pts = hull.map((p) => [p[0], p[1]]);

  let changed = true;
  while (changed && pts.length > 4) {
    changed = false;
    const n = pts.length;
    for (let i = 0; i < n; i++) {
      const prev = pts[(i - 1 + n) % n];
      const curr = pts[i];
      const next = pts[(i + 1) % n];
      const v1x = curr[0] - prev[0], v1y = curr[1] - prev[1];
      const v2x = next[0] - curr[0], v2y = next[1] - curr[1];
      const n1 = Math.hypot(v1x, v1y);
      const n2 = Math.hypot(v2x, v2y);
      if (n1 < 1e-6 || n2 < 1e-6) {
        pts.splice(i, 1);
        changed = true;
        break;
      }
      if ((v1x * v2x + v1y * v2y) / (n1 * n2) > 0.992) {
        pts.splice(i, 1);
        changed = true;
        break;
      }
    }
  }

  while (pts.length > 4) {
    const n = pts.length;
    let bestIdx = 0;
    let bestLoss = Infinity;
    for (let i = 0; i < n; i++) {
      const a = pts[(i - 1 + n) % n];
      const b = pts[i];
      const c = pts[(i + 1) % n];
      const loss = 0.5 * Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
      if (loss < bestLoss) {
        bestLoss = loss;
        bestIdx = i;
      }
    }
    pts.splice(bestIdx, 1);
  }

  for (let i = 0; i < 4; i++) {
    const prev = pts[(i + 3) % 4];
    const curr = pts[i];
    const next = pts[(i + 1) % 4];
    const ax = prev[0] - curr[0], ay = prev[1] - curr[1];
    const bx = next[0] - curr[0], by = next[1] - curr[1];
    const na = Math.hypot(ax, ay);
    const nb = Math.hypot(bx, by);
    if (na < 5 || nb < 5) return null;
    const cosT = Math.max(-1, Math.min(1, (ax * bx + ay * by) / (na * nb)));
    const deg = (Math.acos(cosT) * 180) / Math.PI;
    if (deg < 50 || deg > 130) return null;
  }
  if (minOppRatio > 0) {
    // In multi-card flat-lay photos, reject lopsided notched trapezoids (fall back to minAreaRect)
    const e0 = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]);
    const e1 = Math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]);
    const e2 = Math.hypot(pts[3][0] - pts[2][0], pts[3][1] - pts[2][1]);
    const e3 = Math.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1]);
    if (Math.min(e0, e2) / Math.max(e0, e2, 1e-6) < minOppRatio || Math.min(e1, e3) / Math.max(e1, e3, 1e-6) < minOppRatio) {
      return null;
    }
  }
  return pts;
}

function dist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

export function orderQuadPortrait(quad) {
  const cx = (quad[0][0] + quad[1][0] + quad[2][0] + quad[3][0]) * 0.25;
  const cy = (quad[0][1] + quad[1][1] + quad[2][1] + quad[3][1]) * 0.25;
  const sorted = quad
    .map((p) => [p[0], p[1]])
    .sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));

  let tlIdx = 0;
  let minSum = Infinity;
  for (let i = 0; i < 4; i++) {
    const s = sorted[i][0] + sorted[i][1];
    if (s < minSum) {
      minSum = s;
      tlIdx = i;
    }
  }
  let pts = [0, 1, 2, 3].map((k) => sorted[(tlIdx + k) % 4]);

  const vTopX = pts[1][0] - pts[0][0], vTopY = pts[1][1] - pts[0][1];
  const vLeftX = pts[3][0] - pts[0][0], vLeftY = pts[3][1] - pts[0][1];
  if (vTopX * vLeftY - vTopY * vLeftX < 0) {
    pts = [pts[0], pts[3], pts[2], pts[1]];
  }

  const wEst = 0.5 * (dist(pts[0], pts[1]) + dist(pts[3], pts[2]));
  const hEst = 0.5 * (dist(pts[0], pts[3]) + dist(pts[1], pts[2]));
  let wasRotated = false;
  if (wEst > hEst * 1.15) {
    pts = [pts[1], pts[2], pts[3], pts[0]];
    wasRotated = true;
  }
  pts._wasRotated = wasRotated;
  return pts;
}

function quadEdgeSupport(quad, grad, w, h, thresh) {
  let hits = 0;
  let total = 0;
  const steps = 18;
  for (let i = 0; i < 4; i++) {
    const p1 = quad[i];
    const p2 = quad[(i + 1) % 4];
    for (let s = 0; s < steps; s++) {
      const t = 0.08 + (0.84 * s) / (steps - 1);
      const x = Math.round(p1[0] + t * (p2[0] - p1[0]));
      const y = Math.round(p1[1] + t * (p2[1] - p1[1]));
      total++;
      if (x < 2 || x >= w - 2 || y < 2 || y >= h - 2) continue;
      let maxG = 0;
      const y0 = Math.max(1, y - 2), y1 = Math.min(h - 2, y + 2);
      const x0 = Math.max(1, x - 2), x1 = Math.min(w - 2, x + 2);
      for (let yy = y0; yy <= y1; yy++) {
        const row = yy * w;
        for (let xx = x0; xx <= x1; xx++) {
          if (grad[row + xx] > maxG) maxG = grad[row + xx];
        }
      }
      if (maxG >= thresh) hits++;
    }
  }
  return hits / Math.max(1, total);
}

function quadBBox(q) {
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
  for (const p of q) {
    if (p[0] < x1) x1 = p[0];
    if (p[1] < y1) y1 = p[1];
    if (p[0] > x2) x2 = p[0];
    if (p[1] > y2) y2 = p[1];
  }
  return [x1, y1, x2, y2];
}

function quadEdgesTouchingFrame(quad, w, h, frac = 0.025) {
  const [x1, y1, x2, y2] = quadBBox(quad);
  const mx = Math.max(3, w * frac);
  const my = Math.max(3, h * frac);
  let touches = 0;
  if (x1 <= mx) touches++;
  if (x2 >= w - 1 - mx) touches++;
  if (y1 <= my) touches++;
  if (y2 >= h - 1 - my) touches++;
  return touches;
}

function quadInteriorStats(quad, rgba, grad, w, h) {
  const [tl, tr, br, bl] = quad;
  const cols = 12, rows = 16;
  const n = cols * rows;
  let sumG = 0, sumR = 0, sumGr = 0, sumB = 0, sumChroma = 0;
  let sumR2 = 0, sumGr2 = 0, sumB2 = 0;
  let blueCnt = 0;

  for (let r = 0; r < rows; r++) {
    const v = 0.12 + (0.76 * r) / (rows - 1);
    const iv = 1 - v;
    for (let c = 0; c < cols; c++) {
      const u = 0.12 + (0.76 * c) / (cols - 1);
      const iu = 1 - u;
      const x = Math.max(0, Math.min(w - 1, Math.round(iu * iv * tl[0] + u * iv * tr[0] + u * v * br[0] + iu * v * bl[0])));
      const y = Math.max(0, Math.min(h - 1, Math.round(iu * iv * tl[1] + u * iv * tr[1] + u * v * br[1] + iu * v * bl[1])));
      const idx = y * w + x;
      const p = idx * 4;
      const rv = rgba[p], gv = rgba[p + 1], bv = rgba[p + 2];
      sumG += grad[idx];
      sumR += rv; sumGr += gv; sumB += bv;
      sumR2 += rv * rv; sumGr2 += gv * gv; sumB2 += bv * bv;
      const mx = Math.max(rv, gv, bv);
      const mn = Math.min(rv, gv, bv);
      sumChroma += mx - mn;
      if (bv > rv + 22 && bv > gv + 8 && bv > 70 && rv < 135) blueCnt++;
    }
  }

  const meanGrad = sumG / n;
  const stdR = Math.sqrt(Math.max(0, sumR2 / n - (sumR / n) ** 2));
  const stdG = Math.sqrt(Math.max(0, sumGr2 / n - (sumGr / n) ** 2));
  const stdB = Math.sqrt(Math.max(0, sumB2 / n - (sumB / n) ** 2));
  const meanRgbStd = (stdR + stdG + stdB) / 3;
  const meanChroma = sumChroma / n;
  const blueFrac = blueCnt / n;

  let rimBlue = 0;
  const rimN = 40;
  const sampleRim = (u, v) => {
    const iu = 1 - u, iv = 1 - v;
    const x = Math.max(0, Math.min(w - 1, Math.round(iu * iv * tl[0] + u * iv * tr[0] + u * v * br[0] + iu * v * bl[0])));
    const y = Math.max(0, Math.min(h - 1, Math.round(iu * iv * tl[1] + u * iv * tr[1] + u * v * br[1] + iu * v * bl[1])));
    const p = (y * w + x) * 4;
    // Require true deep-navy card-back rim (never cyan Water-type front cards or cool-lit acrylic borders)
    if (rgba[p + 2] > rgba[p] + 24 && rgba[p + 2] > rgba[p + 1] + 14 && rgba[p] < 110 && rgba[p + 2] > 65) rimBlue++;
  };
  for (let i = 0; i < 10; i++) {
    const t = 0.1 + (0.8 * i) / 9;
    sampleRim(t, 0.04);
    sampleRim(t, 0.96);
    sampleRim(0.04, t);
    sampleRim(0.96, t);
  }
  const rimBlueFrac = rimBlue / rimN;
  const looksLikeBack = (blueFrac >= 0.42 && rimBlueFrac >= 0.55) || (blueFrac >= 0.58 && rimBlueFrac >= 0.35);
  return { meanGrad, meanRgbStd, meanChroma, looksLikeBack };
}

function quadBBoxIoU(q1, q2) {
  const [x1a, y1a, x2a, y2a] = quadBBox(q1);
  const [x1b, y1b, x2b, y2b] = quadBBox(q2);
  const iw = Math.max(0, Math.min(x2a, x2b) - Math.max(x1a, x1b));
  const ih = Math.max(0, Math.min(y2a, y2b) - Math.max(y1a, y1b));
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const aa = Math.max(1e-6, (x2a - x1a) * (y2a - y1a));
  const ab = Math.max(1e-6, (x2b - x1b) * (y2b - y1b));
  return inter / (aa + ab - inter);
}

function quadCenterInside(qInner, qOuter) {
  const cx = (qInner[0][0] + qInner[1][0] + qInner[2][0] + qInner[3][0]) * 0.25;
  const cy = (qInner[0][1] + qInner[1][1] + qInner[2][1] + qInner[3][1]) * 0.25;
  const [x1, y1, x2, y2] = quadBBox(qOuter);
  return cx >= x1 && cx <= x2 && cy >= y1 && cy <= y2;
}

function quadMetricsOrig(quadOrig, origW, origH) {
  const wEst = 0.5 * (dist(quadOrig[0], quadOrig[1]) + dist(quadOrig[3], quadOrig[2]));
  const hEst = 0.5 * (dist(quadOrig[0], quadOrig[3]) + dist(quadOrig[1], quadOrig[2]));
  const aspect = wEst / Math.max(hEst, 1e-6);
  const areaFrac = polygonArea(quadOrig) / Math.max(1, origW * origH);
  const cxN = ((quadOrig[0][0] + quadOrig[1][0] + quadOrig[2][0] + quadOrig[3][0]) * 0.25) / Math.max(1, origW);
  const cyN = ((quadOrig[0][1] + quadOrig[1][1] + quadOrig[2][1] + quadOrig[3][1]) * 0.25) / Math.max(1, origH);
  const distCenter = Math.hypot(cxN - 0.5, cyN - 0.5);
  return { areaFrac, aspect, distCenter };
}

function solveLinear8(A, b) {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const pivot = M[col][col];
    if (Math.abs(pivot) < 1e-12) return null;
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / pivot;
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }
  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let sum = M[r][n];
    for (let c = r + 1; c < n; c++) sum -= M[r][c] * x[c];
    x[r] = sum / M[r][r];
  }
  return x;
}

function solvePerspectiveCoeffs(quad, outW, outH) {
  const dst = [[0, 0], [outW, 0], [outW, outH], [0, outH]];
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i++) {
    const [u, v] = dst[i];
    const [x, y] = quad[i];
    A.push([u, v, 1, 0, 0, 0, -u * x, -v * x]);
    b.push(x);
    A.push([0, 0, 0, u, v, 1, -u * y, -v * y]);
    b.push(y);
  }
  return solveLinear8(A, b);
}

function mapDstPointToSrc(h, u, v) {
  const denom = h[6] * u + h[7] * v + 1;
  return [(h[0] * u + h[1] * v + h[2]) / denom, (h[3] * u + h[4] * v + h[5]) / denom];
}

/**
 * Perspective-warp an ordered [TL, TR, BR, BL] quad from sourceCanvas to outW x outH canvas.
 */
export function warpCardQuad(sourceCanvas, quad, outW = CANONICAL_W, outH = CANONICAL_H, srcData = null) {
  const outCanvas = document.createElement('canvas');
  outCanvas.width = outW;
  outCanvas.height = outH;
  const outCtx = outCanvas.getContext('2d', { willReadFrequently: true });

  const h = solvePerspectiveCoeffs(quad, outW, outH);
  if (!h) {
    outCtx.imageSmoothingEnabled = true;
    outCtx.imageSmoothingQuality = 'high';
    outCtx.drawImage(sourceCanvas, 0, 0, outW, outH);
    return outCanvas;
  }

  const srcW = sourceCanvas.width;
  const srcH = sourceCanvas.height;
  const pxData =
    (srcData && srcData.length >= srcW * srcH * 4)
      ? srcData
      : sourceCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, srcW, srcH).data;
  const outImg = outCtx.createImageData(outW, outH);
  const outData = outImg.data;

  const [h0, h1, h2, h3, h4, h5, h6, h7] = h;
  const maxX = srcW - 1;
  const maxY = srcH - 1;

  for (let v = 0; v < outH; v++) {
    const rowOff = v * outW * 4;
    const h1v_h2 = h1 * v + h2;
    const h4v_h5 = h4 * v + h5;
    const h7v_1 = h7 * v + 1;
    for (let u = 0; u < outW; u++) {
      const denom = h6 * u + h7v_1;
      const sx = (h0 * u + h1v_h2) / denom;
      const sy = (h3 * u + h4v_h5) / denom;
      const oi = rowOff + u * 4;

      if (sx < 0 || sy < 0 || sx > maxX || sy > maxY) {
        const cx = Math.max(0, Math.min(maxX, Math.round(sx)));
        const cy = Math.max(0, Math.min(maxY, Math.round(sy)));
        const si = (cy * srcW + cx) * 4;
        outData[oi] = pxData[si];
        outData[oi + 1] = pxData[si + 1];
        outData[oi + 2] = pxData[si + 2];
        outData[oi + 3] = 255;
        continue;
      }

      const x0 = sx | 0;
      const y0 = sy | 0;
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const y1 = y0 < maxY ? y0 + 1 : maxY;
      const fx = sx - x0;
      const fy = sy - y0;
      const ifx = 1 - fx;
      const ify = 1 - fy;
      const w00 = ifx * ify;
      const w10 = fx * ify;
      const w01 = ifx * fy;
      const w11 = fx * fy;

      const row0 = y0 * srcW;
      const row1 = y1 * srcW;
      const i00 = (row0 + x0) * 4;
      const i10 = (row0 + x1) * 4;
      const i01 = (row1 + x0) * 4;
      const i11 = (row1 + x1) * 4;

      outData[oi] = (w00 * pxData[i00] + w10 * pxData[i10] + w01 * pxData[i01] + w11 * pxData[i11] + 0.5) | 0;
      outData[oi + 1] = (w00 * pxData[i00 + 1] + w10 * pxData[i10 + 1] + w01 * pxData[i01 + 1] + w11 * pxData[i11 + 1] + 0.5) | 0;
      outData[oi + 2] = (w00 * pxData[i00 + 2] + w10 * pxData[i10 + 2] + w01 * pxData[i01 + 2] + w11 * pxData[i11 + 2] + 0.5) | 0;
      outData[oi + 3] = 255;
    }
  }

  outCtx.putImageData(outImg, 0, 0);
  return outCanvas;
}

/**
 * Detect PSA/CGC/BGS graded slab header labels and re-project directly onto the inner card.
 * Mirrors ml/quad_detector.py _maybe_extract_slab_inner_quad().
 */
function maybeExtractSlabInnerQuad(srcCanvas, quadOrig, warpedCanvas, srcData = null) {
  const wEst = 0.5 * (dist(quadOrig[0], quadOrig[1]) + dist(quadOrig[3], quadOrig[2]));
  const hEst = 0.5 * (dist(quadOrig[0], quadOrig[3]) + dist(quadOrig[1], quadOrig[2]));
  if (hEst < 40) return { quad: quadOrig, canvas: warpedCanvas };
  const aspect = wEst / hEst;
  if (aspect < 0.50 || aspect > 0.69) return { quad: quadOrig, canvas: warpedCanvas };

  const W = warpedCanvas.width;
  const H = warpedCanvas.height;
  const data = warpedCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, W, H).data;
  const luma = getF32('slabLuma', W * H);
  const chroma = getF32('slabChroma', W * H);
  for (let i = 0, p = 0; i < W * H; i++, p += 4) {
    const r = data[p], g = data[p + 1], b = data[p + 2];
    luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    chroma[i] = Math.max(r, g, b) - Math.min(r, g, b);
  }

  const whiteLumaThr = Math.max(100, Math.min(145, percentile(luma, 60)));
  const hdrX0 = Math.floor(0.14 * W), hdrX1 = Math.floor(0.86 * W);
  const hdrY0 = Math.floor(0.05 * H), hdrY1 = Math.floor(0.20 * H);
  const bodyY0 = Math.floor(0.32 * H), bodyY1 = Math.floor(0.86 * H);

  let hdrWhite = 0, hdrSumL = 0, hdrCnt = 0;
  const hdrChromas = [];
  for (let y = hdrY0; y < hdrY1; y++) {
    for (let x = hdrX0; x < hdrX1; x++) {
      const idx = y * W + x;
      hdrSumL += luma[idx];
      hdrChromas.push(chroma[idx]);
      if (luma[idx] >= whiteLumaThr && chroma[idx] <= 48) hdrWhite++;
      hdrCnt++;
    }
  }
  hdrChromas.sort((a, b) => a - b);
  const hdrWhiteFrac = hdrWhite / Math.max(1, hdrCnt);
  const hdrMeanLuma = hdrSumL / Math.max(1, hdrCnt);
  const hdrMedChroma = hdrChromas[hdrChromas.length >> 1] || 0;

  let bodyWhite = 0, bodySumL = 0, bodyCnt = 0;
  for (let y = bodyY0; y < bodyY1; y++) {
    for (let x = hdrX0; x < hdrX1; x++) {
      const idx = y * W + x;
      bodySumL += luma[idx];
      if (luma[idx] >= whiteLumaThr && chroma[idx] <= 48) bodyWhite++;
      bodyCnt++;
    }
  }
  const bodyWhiteFrac = bodyWhite / Math.max(1, bodyCnt);
  const bodyMeanLuma = bodySumL / Math.max(1, bodyCnt);

  let bgSum = 0, bgSum2 = 0, bgCnt = 0;
  for (let y = Math.floor(0.08 * H); y < Math.floor(0.18 * H); y++) {
    for (let x = Math.floor(0.16 * W); x < Math.floor(0.84 * W); x++) {
      const p = (y * W + x) * 4;
      const d = data[p + 2] - data[p + 1];
      bgSum += d;
      bgSum2 += d * d;
      bgCnt++;
    }
  }
  const hdrBgStd = Math.sqrt(Math.max(0, bgSum2 / Math.max(1, bgCnt) - (bgSum / Math.max(1, bgCnt)) ** 2));

  const isNeutral =
    hdrWhiteFrac >= 0.38 &&
    hdrMeanLuma >= 95 &&
    hdrMedChroma <= 40 &&
    hdrBgStd <= 14.6 &&
    (hdrWhiteFrac >= bodyWhiteFrac + 0.12 || hdrMeanLuma >= bodyMeanLuma + 14);
  const isWb = hdrMeanLuma >= 95 && hdrMeanLuma >= bodyMeanLuma + 12 && hdrBgStd <= 12;
  if (!isNeutral && !isWb) return { quad: quadOrig, canvas: warpedCanvas };

  const firstOuterPeak = (prof, start, end, step, minVal, relFrac) => {
    const idxList = [];
    if (step > 0) {
      for (let i = start; i < end; i += step) {
        if (i >= 0 && i < prof.length) idxList.push(i);
      }
    } else {
      for (let i = start; i > end; i += step) {
        if (i >= 0 && i < prof.length) idxList.push(i);
      }
    }
    if (!idxList.length) return null;
    let mx = -Infinity;
    for (let k = 0; k < idxList.length; k++) {
      const v = prof[idxList[k]];
      if (v > mx) mx = v;
    }
    if (mx <= minVal) return null;
    const thr = Math.max(minVal, mx * relFrac);
    for (let k = 0; k < idxList.length; k++) {
      const idx = idxList[k];
      const v = prof[idx];
      if (v >= thr) {
        let bestI = idx, bestV = v;
        for (let dk = 1; dk < 4; dk++) {
          if (k + dk < idxList.length) {
            const ni = idxList[k + dk];
            const nv = prof[ni];
            if (nv >= bestV) {
              bestV = nv;
              bestI = ni;
            } else {
              break;
            }
          }
        }
        return bestI;
      }
    }
    return null;
  };

  const hdrSpan = Math.max(1, hdrX1 - hdrX0);
  const gy = new Float32Array(H - 2);
  const gyDrop = new Float32Array(H - 2);
  const gyChrRise = new Float32Array(H - 2);
  const gyChrDrop = new Float32Array(H - 2);
  for (let y = 0; y < H - 2; y++) {
    let sAbs = 0, sDrop = 0, sCr = 0, sCd = 0;
    const r0 = y * W;
    const r2 = (y + 2) * W;
    for (let x = hdrX0; x < hdrX1; x++) {
      const dL = luma[r2 + x] - luma[r0 + x];
      sAbs += Math.abs(dL);
      sDrop += -dL;
      const dC = chroma[r2 + x] - chroma[r0 + x];
      if (dC > 0) sCr += dC;
      if (dC < 0) sCd += -dC;
    }
    gy[y] = sAbs / hdrSpan;
    gyDrop[y] = sDrop / hdrSpan;
    gyChrRise[y] = sCr / hdrSpan;
    gyChrDrop[y] = sCd / hdrSpan;
  }

  const divY0 = Math.floor(0.14 * H), divY1 = Math.floor(0.27 * H);
  let divMax = 0, divMaxIdx = divY0;
  let dropMax = -Infinity, dropMaxIdx = divY0;
  for (let y = divY0; y < divY1 && y < gy.length; y++) {
    if (gy[y] > divMax) {
      divMax = gy[y];
      divMaxIdx = y;
    }
    if (gyDrop[y] > dropMax) {
      dropMax = gyDrop[y];
      dropMaxIdx = y;
    }
  }
  if (divMax < (isNeutral ? 10 : 16)) return { quad: quadOrig, canvas: warpedCanvas };
  const yLabelEnd = dropMax >= Math.max(8, divMax * 0.40) ? dropMaxIdx : divMaxIdx;

  // Left/right outer card borders: prefer argmax of neutral-acrylic -> colored-card chroma rise
  const gxY0 = Math.floor(0.32 * H), gxY1 = Math.floor(0.86 * H);
  const gxSpan = Math.max(1, gxY1 - gxY0);
  const gxLChr = new Float32Array(W - 2);
  const gxRChr = new Float32Array(W - 2);
  const gxLuma = new Float32Array(W - 2);
  for (let x = 0; x < W - 2; x++) {
    let sLc = 0, sRc = 0, sL = 0;
    for (let y = gxY0; y < gxY1; y++) {
      const row = y * W;
      const dC = chroma[row + x + 2] - chroma[row + x];
      if (dC > 0) sLc += dC;
      if (dC < 0) sRc += -dC;
      sL += Math.abs(luma[row + x + 2] - luma[row + x]);
    }
    gxLChr[x] = sLc / gxSpan;
    gxRChr[x] = sRc / gxSpan;
    gxLuma[x] = sL / gxSpan;
  }

  const maxAndArgmax = (arr, a, b) => {
    let bestV = -Infinity, bestI = a;
    for (let i = a; i < b && i < arr.length; i++) {
      if (arr[i] > bestV) {
        bestV = arr[i];
        bestI = i;
      }
    }
    return { max: bestV, idx: bestI };
  };

  const lS0 = Math.floor(0.04 * W);
  const lS1 = aspect >= 0.66 ? Math.floor(0.22 * W) : Math.floor(0.16 * W);
  const rS0 = aspect >= 0.66 ? Math.floor(0.75 * W) : Math.floor(0.84 * W);
  const rS1 = Math.floor(0.96 * W);

  let u0, u1;
  const lChrPeak = maxAndArgmax(gxLChr, lS0, lS1);
  if (lChrPeak.max >= 10) {
    u0 = lChrPeak.idx;
  } else {
    const u0P = firstOuterPeak(gxLuma, Math.floor(0.05 * W), lS1, 1, 8, 0.48);
    u0 = u0P !== null ? u0P : 0.095 * W;
  }

  const rChrPeak = maxAndArgmax(gxRChr, rS0, rS1);
  if (rChrPeak.max >= 10) {
    u1 = rChrPeak.idx;
  } else {
    const u1P = firstOuterPeak(gxLuma, Math.floor(0.95 * W) - 1, rS0 - 1, -1, 8, 0.48);
    u1 = u1P !== null ? u1P : 0.905 * W;
  }

  // Top card edge: prefer argmax of neutral-acrylic -> colored-card chroma rise
  const topS0 = Math.min(Math.floor(0.30 * H), Math.max(Math.floor(0.22 * H), yLabelEnd + Math.floor(0.03 * H)));
  const topS1 = Math.min(Math.floor(0.34 * H), topS0 + Math.floor(0.10 * H));
  let v0;
  const chrTopPeak = maxAndArgmax(gyChrRise, topS0, topS1);
  if (topS1 > topS0 && chrTopPeak.max >= 12) {
    v0 = chrTopPeak.idx;
  } else {
    const v0P = firstOuterPeak(gy, topS0, topS1, 1, 10, 0.48);
    v0 = v0P !== null ? v0P : Math.max(0.25 * H, yLabelEnd + 0.05 * H);
  }

  // Bottom card edge: prefer argmax of colored-card -> acrylic chroma drop around expected bottom
  const cardWOrig = (u1 - u0) * (wEst / W);
  const expectedVSpan = (cardWOrig / CARD_ASPECT) * (H / hEst);
  const v1Est = Math.min(0.992 * H, v0 + expectedVSpan);
  const botS0 = Math.max(Math.floor(0.86 * H), Math.floor(v1Est - 0.05 * H));
  const botS1 = Math.min(Math.floor(0.995 * H), Math.floor(v1Est + 0.04 * H));
  let v1;
  const botChrPeak = maxAndArgmax(gyChrDrop, botS0, botS1);
  if (botS1 > botS0 && botChrPeak.max >= 12) {
    v1 = botChrPeak.idx;
  } else {
    const gySafe = new Float32Array(gy.length);
    for (let y = 0; y < gy.length; y++) gySafe[y] = gyChrRise[y] > 12 ? 0 : gy[y];
    const v1P = firstOuterPeak(gySafe, botS1 - 1, botS0 - 1, -1, 10, 0.48);
    v1 = v1P !== null ? v1P : v1Est;
  }

  if (u1 - u0 < 0.58 * W || v1 - v0 < 0.52 * H) {
    u0 = 0.095 * W; u1 = 0.905 * W;
    v0 = 0.25 * H; v1 = 0.95 * H;
  }

  // Aspect sanity: prevent outer slab acrylic bevel from inflating inner card width (>0.78 aspect)
  const innerWOrig = (u1 - u0) * (wEst / W);
  const innerHOrig = (v1 - v0) * (hEst / H);
  if (innerHOrig > 1e-6 && innerWOrig / innerHOrig > 0.78) {
    const targetUSpan = (innerHOrig * CARD_ASPECT) * (W / Math.max(wEst, 1e-6));
    const uMid = 0.5 * (u0 + u1);
    u0 = Math.max(0.03 * W, uMid - 0.5 * targetUSpan);
    u1 = Math.min(0.97 * W, uMid + 0.5 * targetUSpan);
  }

  const coeffs = solvePerspectiveCoeffs(quadOrig, W, H);
  if (!coeffs) return { quad: quadOrig, canvas: warpedCanvas };
  const innerQuad = [
    mapDstPointToSrc(coeffs, u0, v0),
    mapDstPointToSrc(coeffs, u1, v0),
    mapDstPointToSrc(coeffs, u1, v1),
    mapDstPointToSrc(coeffs, u0, v1),
  ];
  const innerCanvas = warpCardQuad(srcCanvas, innerQuad, CANONICAL_W, CANONICAL_H, srcData);
  return { quad: innerQuad, canvas: innerCanvas };
}

function isTightCardScan(rgba, grad, w, h, origRatio, medR, medG, medB) {
  if (origRatio < 0.66 || origRatio > 0.78) return false;
  const edgeMed = (x0, y0, x1, y1) => {
    const rs = [], gs = [], bs = [];
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const p = (y * w + x) * 4;
        rs.push(rgba[p]); gs.push(rgba[p + 1]); bs.push(rgba[p + 2]);
      }
    }
    const m = (a) => { a.sort((u, v) => u - v); return a[a.length >> 1] || 0; };
    return [m(rs), m(gs), m(bs)];
  };
  const topMed = edgeMed(0, 0, w, 4);
  const botMed = edgeMed(0, Math.max(0, h - 4), w, h);
  const tbDiff = Math.hypot(topMed[0] - botMed[0], topMed[1] - botMed[1], topMed[2] - botMed[2]);
  if (tbDiff > 75) {
    return false;
  }
  const yOut0 = Math.max(2, Math.floor(0.07 * h)), yOut1 = Math.min(h - 2, Math.floor(0.93 * h));
  const yIn0 = Math.max(yOut0 + 2, Math.floor(0.16 * h)), yIn1 = Math.min(yOut1 - 2, Math.floor(0.84 * h));
  const xOut0 = Math.max(2, Math.floor(0.07 * w)), xOut1 = Math.min(w - 2, Math.floor(0.93 * w));
  const xIn0 = Math.max(xOut0 + 2, Math.floor(0.16 * w)), xIn1 = Math.min(xOut1 - 2, Math.floor(0.84 * w));

  let sumDist = 0, sumGrad = 0, sumR = 0, sumG = 0, sumB = 0, sumR2 = 0, sumG2 = 0, sumB2 = 0, cnt = 0;
  for (let y = yOut0; y < yOut1; y++) {
    for (let x = xOut0; x < xOut1; x++) {
      if (y >= yIn0 && y < yIn1 && x >= xIn0 && x < xIn1) continue;
      const idx = y * w + x;
      const p = idx * 4;
      const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
      sumDist += Math.hypot(r - medR, g - medG, b - medB);
      sumGrad += grad[idx];
      sumR += r; sumG += g; sumB += b;
      sumR2 += r * r; sumG2 += g * g; sumB2 += b * b;
      cnt++;
    }
  }
  if (cnt === 0) return false;
  const ringDist = sumDist / cnt;
  const ringGrad = sumGrad / cnt;
  const stdR = Math.sqrt(Math.max(0, sumR2 / cnt - (sumR / cnt) ** 2));
  const stdG = Math.sqrt(Math.max(0, sumG2 / cnt - (sumG / cnt) ** 2));
  const stdB = Math.sqrt(Math.max(0, sumB2 / cnt - (sumB / cnt) ** 2));
  const ringStd = (stdR + stdG + stdB) / 3;
  if (tbDiff > 58) {
    return ringGrad >= 18 && ringDist >= 65 && ringStd >= 38;
  }
  return ringGrad >= 11 && ringDist >= 32 && ringStd >= 28;
}

function smartFallbackQuad(origW, origH, grad, chroma, gw, gh) {
  const p55 = percentile(grad, 55);
  let wSum = 0, xSum = 0, ySum = 0;
  for (let y = 0; y < gh; y++) {
    const ny = (y / Math.max(1, gh) - 0.5) / 0.32;
    const py = Math.exp(-0.5 * ny * ny);
    const row = y * gw;
    for (let x = 0; x < gw; x++) {
      const idx = row + x;
      const sal = Math.max(0, grad[idx] - p55) + 0.35 * Math.max(0, chroma[idx] - 25);
      if (sal <= 0) continue;
      const nx = (x / Math.max(1, gw) - 0.5) / 0.32;
      const wgt = sal * py * Math.exp(-0.5 * nx * nx);
      wSum += wgt;
      xSum += wgt * x;
      ySum += wgt * y;
    }
  }

  let cxNorm = wSum > 1e-6 ? (xSum / wSum) / gw : 0.5;
  let cyNorm = wSum > 1e-6 ? (ySum / wSum) / gh : 0.5;
  cxNorm = Math.max(0.32, Math.min(0.68, cxNorm));
  cyNorm = Math.max(0.32, Math.min(0.68, cyNorm));

  const ratio = origW / Math.max(1, origH);
  let cropW, cropH;
  if (ratio > CARD_ASPECT) {
    cropH = origH * 0.84;
    cropW = cropH * CARD_ASPECT;
  } else {
    cropW = origW * 0.84;
    cropH = cropW / CARD_ASPECT;
  }
  const x0 = Math.max(0, Math.min(origW - cropW, cxNorm * origW - cropW * 0.5));
  const y0 = Math.max(0, Math.min(origH - cropH, cyNorm * origH - cropH * 0.5));

  return {
    quad: [[x0, y0], [x0 + cropW, y0], [x0 + cropW, y0 + cropH], [x0, y0 + cropH]],
    confidence: 0.35,
  };
}

function buildRingTrustQuad(origW, origH) {
  const padX = origW * RING_TRUST_TRIM_FRAC;
  const padY = origH * RING_TRUST_TRIM_FRAC;
  const innerW = Math.max(8, origW - 2 * padX);
  const innerH = Math.max(8, origH - 2 * padY);
  const innerRatio = innerW / innerH;

  let x0, y0, cw, ch;
  if (innerRatio >= 0.66 && innerRatio <= 0.77) {
    x0 = padX; y0 = padY; cw = innerW; ch = innerH;
  } else if (innerRatio > CARD_ASPECT) {
    ch = innerH;
    cw = ch * CARD_ASPECT;
    x0 = (origW - cw) * 0.5;
    y0 = padY;
  } else {
    cw = innerW;
    ch = cw / CARD_ASPECT;
    x0 = padX;
    y0 = (origH - ch) * 0.5;
  }
  return [[x0, y0], [x0 + cw, y0], [x0 + cw, y0 + ch], [x0, y0 + ch]];
}

function segmentAtScale(srcCanvas, origW, origH, origRatio, workMaxSide, assumeSingleCard, edgeSupMin, isCoarse, ringAligned) {
  const scale = Math.min(1, workMaxSide / Math.max(origW, origH));
  const workW = Math.max(32, Math.round(origW * scale));
  const workH = Math.max(32, Math.round(origH * scale));
  const workArea = workW * workH;

  const workCtx = getWorkCanvasCtx('seg', workW, workH);
  workCtx.drawImage(srcCanvas, 0, 0, workW, workH);
  const rgba = workCtx.getImageData(0, 0, workW, workH).data;

  const { grad, luma, chroma } = computeGradients(rgba, workW, workH, isCoarse, isCoarse ? 'coarse' : 'norm');
  const gP75 = percentile(grad, 75);
  const gP85 = percentile(grad, 85);
  const gThresh = isCoarse ? Math.max(6.5, gP85 * 0.62) : Math.max(12, gP85 * 0.68);

  const bPx = isCoarse ? Math.max(2, Math.min(4, Math.floor(Math.min(workW, workH) / 24))) : 4;
  const bR = [], bG = [], bB = [];
  for (let y = 0; y < workH; y++) {
    for (let x = 0; x < workW; x++) {
      if (y < bPx || y >= workH - bPx || x < bPx || x >= workW - bPx) {
        const p = (y * workW + x) * 4;
        bR.push(rgba[p]);
        bG.push(rgba[p + 1]);
        bB.push(rgba[p + 2]);
      }
    }
  }
  const med = (arr) => {
    const s = arr.slice().sort((a, b) => a - b);
    return s[s.length >> 1] || 0;
  };
  const stdOf = (arr, m) => {
    let acc = 0;
    for (let i = 0; i < arr.length; i++) {
      const d = arr[i] - m;
      acc += d * d;
    }
    return Math.sqrt(acc / Math.max(1, arr.length));
  };
  const medR = med(bR), medG = med(bG), medB = med(bB);
  const borderStd = (stdOf(bR, medR) + stdOf(bG, medG) + stdOf(bB, medB)) / 3;
  const borderLuma = 0.299 * medR + 0.587 * medG + 0.114 * medB;
  const tightScan = (ringAligned || isCoarse) ? false : isTightCardScan(rgba, grad, workW, workH, origRatio, medR, medG, medB);

  const masks = [];
  let maskSlot = 0;
  const nextMask = () => getU8(`segMask_${maskSlot++}`, workArea);
  const tmpA = getU8('segTmpA', workArea);
  const tmpB = getU8('segTmpB', workArea);
  const tmpC = getU8('segTmpC', workArea);

  // Pathway 1: Edge-enclosed regions
  const buildEnclosed = (thresh, doDilate) => {
    for (let i = 0; i < workArea; i++) tmpA[i] = grad[i] > thresh ? 1 : 0;
    const blocked = doDilate ? dilate3(tmpA, workW, workH, tmpB) : tmpA;
    const bg = floodBackgroundFromEdges(blocked, workW, workH);
    let bgCount = 0;
    for (let i = 0; i < workArea; i++) bgCount += bg[i];
    if (bgCount / workArea < 0.05) return null;
    const enc = isCoarse ? nextMask() : tmpA;
    for (let i = 0; i < workArea; i++) enc[i] = bg[i] ? 0 : 1;
    const eroded = erode3(enc, workW, workH, tmpC);
    const clean = dilate3(eroded, workW, workH, nextMask());
    return { clean, raw: enc };
  };
  const edgeSpecs = isCoarse
    ? [[Math.max(8.5, gP85), true], [Math.max(6.5, gP75 * 1.05), true], [Math.max(8.0, gP85 * 0.92), false]]
    : [[Math.max(16, gP85), true], [Math.max(11, gP75 * 1.05), true], [Math.max(15, gP85 * 0.95), false]];
  for (const [thr, dil] of edgeSpecs) {
    const res = buildEnclosed(thr, dil);
    if (res) {
      masks.push(res.clean);
      if (isCoarse) masks.push(res.raw);
    }
  }

  // Pathway 2: Border-color deviation
  if (borderStd < 62) {
    const cdist = getF32('segCdist', workArea);
    for (let i = 0, p = 0; i < workArea; i++, p += 4) {
      cdist[i] = Math.hypot(rgba[p] - medR, rgba[p + 1] - medG, rgba[p + 2] - medB);
    }
    const cdSpecs = isCoarse
      ? [Math.max(22, borderStd * 1.5), Math.max(36, borderStd * 2.2)]
      : [Math.max(24, borderStd * 1.6), Math.max(40, borderStd * 2.4)];
    for (const thr of cdSpecs) {
      const fg = isCoarse ? nextMask() : tmpA;
      for (let i = 0; i < workArea; i++) fg[i] = cdist[i] > thr ? 1 : 0;
      const eroded = erode3(fg, workW, workH, tmpC);
      masks.push(dilate3(eroded, workW, workH, nextMask()));
      if (isCoarse) masks.push(fg);
    }
  }

  // Pathway 3: Otsu global luminance
  const otsuT = otsuThreshold(luma);
  const hiThr = borderLuma < 130 ? Math.max(otsuT, borderLuma + (isCoarse ? 16 : 18)) : otsuT;
  for (let i = 0; i < workArea; i++) tmpA[i] = luma[i] > hiThr ? 1 : 0;
  if (!assumeSingleCard) {
    const eroHi = erode3(tmpA, workW, workH, nextMask());
    masks.push(dilate3(eroHi, workW, workH, nextMask()));
    masks.push(eroHi);
  } else {
    const eroHi = erode3(tmpA, workW, workH, tmpC);
    masks.push(dilate3(eroHi, workW, workH, nextMask()));
  }
  if (borderLuma > 140) {
    const loThr = Math.min(otsuT, borderLuma - (isCoarse ? 20 : 22));
    for (let i = 0; i < workArea; i++) tmpA[i] = luma[i] < loThr ? 1 : 0;
    const eroLo = erode3(tmpA, workW, workH, tmpC);
    masks.push(dilate3(eroLo, workW, workH, nextMask()));
  }

  // Pathway 4: Chroma / color-saturation foreground
  const chromaThrs = isCoarse ? [22, 34] : [26, 40];
  for (const cthr of chromaThrs) {
    for (let i = 0; i < workArea; i++) tmpA[i] = chroma[i] > cthr ? 1 : 0;
    const dilC = dilate3(tmpA, workW, workH, tmpB);
    const closed = erode3(dilC, workW, workH, nextMask());
    masks.push(closed);
    if (cthr === chromaThrs[0]) {
      const bgC = floodBackgroundFromEdges(closed, workW, workH);
      let bgCnt = 0;
      for (let i = 0; i < workArea; i++) bgCnt += bgC[i];
      if (bgCnt / workArea >= 0.08) {
        for (let i = 0; i < workArea; i++) tmpA[i] = bgC[i] ? 0 : 1;
        const eroF = erode3(tmpA, workW, workH, tmpC);
        masks.push(dilate3(eroF, workW, workH, nextMask()));
      }
    }
  }

  // Pathway 5: Local-mean adaptive binder-pocket separator
  const locRad = Math.max(isCoarse ? 8 : 14, Math.floor(Math.min(workW, workH) / 10));
  const locMean = boxMean2D(luma, workW, workH, locRad);
  const locDelta = isCoarse ? 6 : 8;
  const locChroma = isCoarse ? 40 : 46;
  for (let i = 0; i < workArea; i++) {
    const isBright = luma[i] > locMean[i] + locDelta ? 1 : 0;
    tmpA[i] = isBright;
    tmpB[i] = isBright || chroma[i] > locChroma ? 1 : 0;
  }
  masks.push(erode3(tmpA, workW, workH, nextMask()));
  masks.push(erode3(tmpB, workW, workH, nextMask()));

  const minAreaFrac = assumeSingleCard ? 0.045 : 0.018;
  const minAreaPx = Math.max(isCoarse ? 70 : 200, Math.floor(workArea * minAreaFrac));
  const minW = isCoarse ? 10 : 16;
  const minH = isCoarse ? 14 : 22;
  const candidates = [];

  for (const m of masks) {
    let onCount = 0;
    for (let i = 0; i < workArea; i++) onCount += m[i];
    const fracOn = onCount / workArea;
    if (fracOn < minAreaFrac || fracOn > 0.94) continue;

    const comps = connectedComponents(m, workW, workH, minAreaPx);
    for (const comp of comps) {
      const areaFrac = comp.area / workArea;
      if (areaFrac > 0.90) continue;
      const hull = convexHull(comp.boundary);
      if (hull.length < 4) continue;
      const { quad: rectQuad, area: rectArea } = minAreaRect(hull);
      if (!rectQuad || rectArea < minAreaPx) continue;

      let quad = rectQuad;
      let quadArea = rectArea;
      const simpQuad = simplifyHullToQuad(hull, assumeSingleCard ? 0 : 0.80);
      if (simpQuad) {
        const sa = polygonArea(simpQuad);
        if (sa > 0 && sa / rectArea >= 0.80 && sa / rectArea <= 1.15) {
          quad = simpQuad;
          quadArea = sa;
        }
      }

      const fillRatio = comp.area / Math.max(1, quadArea);
      if (fillRatio < 0.60) continue;

      const ordered = orderQuadPortrait(quad);
      const wasRotated = Boolean(ordered._wasRotated);
      const edgesHit = quadEdgesTouchingFrame(ordered, workW, workH);
      if (edgesHit >= 3) continue;
      if (tightScan && areaFrac > 0.25 && quadEdgesTouchingFrame(ordered, workW, workH, 0.05) >= 2) continue;

      const wEst = 0.5 * (dist(ordered[0], ordered[1]) + dist(ordered[3], ordered[2]));
      const hEst = 0.5 * (dist(ordered[0], ordered[3]) + dist(ordered[1], ordered[2]));
      if (wEst < minW || hEst < minH) continue;

      const aspect = wEst / hEst;
      if (aspect < 0.48 || aspect > 0.92) continue;

      let aspectScore;
      if (aspect >= 0.56 && aspect <= 0.66) {
        aspectScore = Math.max(0.55, 0.92 - (Math.abs(aspect - 0.61) / 0.61) * 1.4);
      } else {
        aspectScore = Math.max(0, 1 - (Math.abs(aspect - CARD_ASPECT) / CARD_ASPECT) * 2.2);
      }

      const edgeSup = quadEdgeSupport(ordered, grad, workW, workH, gThresh);
      if (edgeSup < edgeSupMin) continue;

      const { meanGrad, meanRgbStd, meanChroma, looksLikeBack } = quadInteriorStats(ordered, rgba, grad, workW, workH);
      let texScore, chromaBonus, edgeDenom;
      if (isCoarse) {
        if (meanGrad < 2.5 && meanRgbStd < 16.0) continue;
        if (meanRgbStd < 12.0) continue;
        texScore = Math.min(1, (meanGrad / 15) * 0.6 + (meanRgbStd / 42) * 0.4);
        chromaBonus = Math.min(0.06, (meanChroma / 60) * 0.06);
        edgeDenom = 0.85;
      } else {
        if (meanGrad < 5.0 && meanRgbStd < 18.0) continue;
        if (meanRgbStd < 14.0) continue;
        texScore = Math.min(1, (meanGrad / 16) * 0.6 + (meanRgbStd / 42) * 0.4);
        chromaBonus = Math.min(0.06, (meanChroma / 60) * 0.06);
        edgeDenom = 0.85;
      }

      const sizeBonus = Math.min(1, Math.sqrt(areaFrac / 0.16));

      let score =
        0.28 * aspectScore +
        0.28 * Math.min(1, edgeSup / edgeDenom) +
        0.18 * Math.min(1, fillRatio / 0.92) +
        0.18 * texScore +
        0.08 * sizeBonus +
        chromaBonus;

      if (looksLikeBack) score -= 0.42;

      const cxN = (ordered[0][0] + ordered[1][0] + ordered[2][0] + ordered[3][0]) * 0.25 / workW;
      const cyN = (ordered[0][1] + ordered[1][1] + ordered[2][1] + ordered[3][1]) * 0.25 / workH;
      const distC = Math.hypot(cxN - 0.5, cyN - 0.5);

      if (assumeSingleCard) {
        score += 0.16 * Math.max(0, 1 - distC / 0.52);
        if (edgesHit >= 1) score -= 0.14 * edgesHit;
        if (wasRotated && edgesHit >= 1) score -= 0.18;
      }

      if (ringAligned) {
        const polyAreaFrac = polygonArea(ordered) / workArea;
        if (
          score < RING_TRUST_MIN_SCORE ||
          polyAreaFrac < RING_TRUST_MIN_AREA ||
          aspect < RING_TRUST_MIN_ASPECT ||
          aspect > RING_TRUST_MAX_ASPECT ||
          distC > RING_TRUST_MAX_DIST_CENTER
        ) {
          continue;
        }
      }

      if (score >= 0.46) {
        candidates.push({
          score,
          quad: ordered,
          areaFrac,
          wasRotated,
          edgeSup,
          edgesHit,
          meanChroma,
          fillRatio,
          aspect,
        });
      }
    }
  }

  // NMS + merged-blob guard
  candidates.sort((a, b) => b.score - a.score);
  let kept = [];
  for (const cand of candidates) {
    if (!assumeSingleCard) {
      let enclosedCnt = 0;
      for (const k of kept) {
        if (quadCenterInside(k.quad, cand.quad) && k.areaFrac <= cand.areaFrac * 0.65) enclosedCnt++;
      }
      if (enclosedCnt >= 2) continue;
    }

    let dup = false;
    for (let k = 0; k < kept.length; k++) {
      const existing = kept[k];
      const iou = quadBBoxIoU(cand.quad, existing.quad);
      const candPolyArea = polygonArea(cand.quad);
      const existPolyArea = polygonArea(existing.quad);
      const perpOuterUpgrade =
        assumeSingleCard &&
        !ringAligned &&
        cand.wasRotated !== existing.wasRotated &&
        cand.score >= 0.62 &&
        candPolyArea / workArea <= 0.78 &&
        candPolyArea >= existPolyArea * 1.65;
      const borderOuterUpgrade =
        assumeSingleCard &&
        !ringAligned &&
        iou > 0.72 &&
        cand.areaFrac >= existing.areaFrac * 1.12 &&
        cand.areaFrac <= existing.areaFrac * 1.40 &&
        cand.score >= existing.score - 0.08 &&
        (cand.edgeSup >= existing.edgeSup + 0.05 || (cand.edgeSup >= 0.96 && existing.edgeSup < 0.95)) &&
        cand.aspect >= 0.65 &&
        cand.aspect <= 0.78 &&
        cand.fillRatio >= 0.90 &&
        cand.edgesHit <= existing.edgesHit &&
        (!cand.wasRotated || existing.wasRotated);
      const countOtherOverlaps = () => {
        let c = 0;
        for (let j = 0; j < kept.length; j++) {
          if (j !== k && (quadBBoxIoU(cand.quad, kept[j].quad) > 0.18 || quadCenterInside(kept[j].quad, cand.quad))) c++;
        }
        return c;
      };
      if (iou > 0.40) {
        if (
          ((cand.areaFrac > existing.areaFrac * 1.55 && cand.score >= existing.score - 0.12) || perpOuterUpgrade || borderOuterUpgrade) &&
          countOtherOverlaps() === 0
        ) {
          kept[k] = cand;
        }
        dup = true;
        break;
      }
      if (quadCenterInside(cand.quad, existing.quad) && cand.areaFrac < existing.areaFrac * 0.65) {
        dup = true;
        break;
      }
      if (
        quadCenterInside(existing.quad, cand.quad) &&
        ((existing.areaFrac < cand.areaFrac * 0.65 && cand.score >= existing.score - 0.12) || perpOuterUpgrade)
      ) {
        if (countOtherOverlaps() === 0) kept[k] = cand;
        dup = true;
        break;
      }
    }
    if (!dup) kept.push(cand);
  }

  // Single-card perpendicular inner-box containment promotion (mirrors ml/quad_detector.py verbatim)
  if (assumeSingleCard && !ringAligned && kept.length >= 2) {
    const k0 = kept[0];
    const paf0 = polygonArea(k0.quad) / workArea;
    let bestOuterIdx = -1;
    let bestOuterScore = -1;
    for (let i = 1; i < kept.length; i++) {
      const kk = kept[i];
      const pafk = polygonArea(kk.quad) / workArea;
      if (
        kk.wasRotated !== k0.wasRotated &&
        kk.score >= 0.62 &&
        pafk >= paf0 * 1.65 &&
        pafk <= 0.78 &&
        quadCenterInside(k0.quad, kk.quad) &&
        kk.score > bestOuterScore
      ) {
        bestOuterScore = kk.score;
        bestOuterIdx = i;
      }
    }
    if (bestOuterIdx > 0) {
      const [promoted] = kept.splice(bestOuterIdx, 1);
      kept.unshift(promoted);
    }
  }

  if (!assumeSingleCard && kept.length >= 3) {
    const areas = kept.map((item) => item.areaFrac).sort((a, b) => a - b);
    const medArea = areas[areas.length >> 1];
    const replacements = new Map();
    for (let k = 0; k < kept.length; k++) {
      if (kept[k].areaFrac < medArea * 1.65) continue;
      const subCands = [];
      for (const c of candidates) {
        if (c.areaFrac < medArea * 0.55 || c.areaFrac > medArea * 1.45) continue;
        if (!quadCenterInside(c.quad, kept[k].quad)) continue;
        if (subCands.every((s) => quadBBoxIoU(c.quad, s.quad) < 0.25)) subCands.push(c);
      }
      if (subCands.length >= 2) replacements.set(k, subCands);
    }
    if (replacements.size > 0) {
      const next = [];
      for (let k = 0; k < kept.length; k++) {
        if (replacements.has(k)) next.push(...replacements.get(k));
        else next.push(kept[k]);
      }
      kept = next;
    }
  }

  if (kept.length > 1 && !assumeSingleCard) {
    let maxA = 0;
    for (const item of kept) if (item.areaFrac > maxA) maxA = item.areaFrac;
    kept = kept.filter((item) => item.areaFrac >= maxA * 0.30);
  }

  const sx = origW / workW;
  const sy = origH / workH;
  const sourceTag = isCoarse ? 'quad-coarse' : 'quad';
  const keptOrig = kept.map((item) => ({
    score: item.score,
    areaFrac: item.areaFrac,
    source: sourceTag,
    wasRotated: Boolean(item.wasRotated),
    edgesHit: item.edgesHit || 0,
    meanChroma: item.meanChroma || 0,
    quad: item.quad.map(([x, y]) => [
      Math.max(0, Math.min(origW, x * sx)),
      Math.max(0, Math.min(origH, y * sy)),
    ]),
  }));

  return { keptWork: kept, keptOrig, tightScan, workW, workH, grad, chroma };
}

function selectMultiscaleKept(normalKept, coarseKept, origW, origH, assumeSingleCard, quality, ringAligned = false) {
  if (!normalKept.length) return coarseKept;
  if (!coarseKept.length) return normalKept;

  if (!assumeSingleCard) {
    if (normalKept[0].score < 0.55) return coarseKept;
    if (quality.isBlurry && coarseKept.length > normalKept.length && coarseKept[0].score >= 0.55) {
      return coarseKept;
    }
    return normalKept;
  }

  const n = normalKept[0];
  const c = coarseKept[0];

  if (n.score < 0.55 && c.score >= Math.max(0.46, n.score + 0.02)) return coarseKept;

  if (!ringAligned) {
    const origArea = Math.max(1, origW * origH);
    const nPaf = polygonArea(n.quad) / origArea;
    const nChr = n.meanChroma || 0;
    for (const item of coarseKept) {
      const cPaf = polygonArea(item.quad) / origArea;
      const cChr = item.meanChroma || 0;
      if (
        Boolean(item.wasRotated) !== Boolean(n.wasRotated) &&
        item.score >= 0.64 &&
        cChr >= Math.max(18, nChr * 0.45) &&
        cPaf >= nPaf * 1.70 &&
        cPaf <= 0.78 &&
        quadCenterInside(n.quad, item.quad)
      ) {
        return [item];
      }
    }
  }

  if (quality.isBlurry) {
    const cMetrics = quadMetricsOrig(c.quad, origW, origH);
    if (n.areaFrac < 0.14 && c.areaFrac >= 0.16 && c.score >= 0.55) return coarseKept;
    if (quadCenterInside(n.quad, c.quad) && c.areaFrac > n.areaFrac * 1.40 && c.areaFrac <= 0.72 && c.score >= n.score - 0.14) {
      return coarseKept;
    }
    if (n.areaFrac > 0.54 && n.score < 0.78 && c.areaFrac >= 0.15 && c.areaFrac <= 0.50 && c.score >= 0.65 && cMetrics.distCenter <= 0.24) {
      return coarseKept;
    }
    if (n.score < 0.82 && c.score >= n.score + 0.16 && c.areaFrac >= 0.16) {
      return coarseKept;
    }
  }

  return normalKept;
}

/**
 * Fast 160px inward-step + focus-sharpness directional rectangle finder for single-card rescue.
 * Mirrors ml/quad_detector.py _edge_projection_rescue() verbatim without touching srcCanvas.getImageData.
 */
function edgeProjectionRescue(srcCanvas, origW, origH) {
  const scale = Math.min(1, EDGE_PROJ_WORK_MAX_SIDE / Math.max(origW, origH));
  const ww = Math.max(48, Math.round(origW * scale));
  const wh = Math.max(48, Math.round(origH * scale));
  const workArea = ww * wh;

  const workCtx = getWorkCanvasCtx('ep', ww, wh);
  workCtx.drawImage(srcCanvas, 0, 0, ww, wh);
  const rgba = workCtx.getImageData(0, 0, ww, wh).data;

  const { grad, luma, chroma } = computeGradients(rgba, ww, wh, true, 'ep');
  const fgSig = getF32('epFgSig', workArea);
  for (let i = 0; i < workArea; i++) fgSig[i] = luma[i] + 0.65 * chroma[i];

  const stepLft = getF32('epStepLft', workArea);
  const stepRgt = getF32('epStepRgt', workArea);
  const stepTop = getF32('epStepTop', workArea);
  const stepBot = getF32('epStepBot', workArea);
  const cdistH = getF32('epCdistH', workArea);
  const cdistV = getF32('epCdistV', workArea);

  for (let y = 0; y < wh; y++) {
    const row = y * ww;
    const ym = Math.max(0, y - 2) * ww;
    const yp = Math.min(wh - 1, y + 2) * ww;
    for (let x = 0; x < ww; x++) {
      const xm = Math.max(0, x - 2);
      const xp = Math.min(ww - 1, x + 2);
      const idx = row + x;
      const dH = fgSig[row + xp] - fgSig[row + xm];
      stepLft[idx] = dH > 0 ? dH : 0;
      stepRgt[idx] = dH < 0 ? -dH : 0;
      const dV = fgSig[yp + x] - fgSig[ym + x];
      stepTop[idx] = dV > 0 ? dV : 0;
      stepBot[idx] = dV < 0 ? -dV : 0;

      const pL = (row + xm) * 4, pR = (row + xp) * 4;
      cdistH[idx] = Math.hypot(rgba[pR] - rgba[pL], rgba[pR + 1] - rgba[pL + 1], rgba[pR + 2] - rgba[pL + 2]);
      const pT = (ym + x) * 4, pB = (yp + x) * 4;
      cdistV[idx] = Math.hypot(rgba[pB] - rgba[pT], rgba[pB + 1] - rgba[pT + 1], rgba[pB + 2] - rgba[pT + 2]);
    }
  }

  // 2D Laplacian magnitude integral image
  const lap = getF32('epLap', workArea);
  const ww1 = ww + 1;
  const iiLap = getF32('epIiLap', (wh + 1) * ww1);
  const iiC = getF32('epIiC', (wh + 1) * ww1);
  iiLap.fill(0);
  iiC.fill(0);
  for (let y = 0; y < wh; y++) {
    const ym = (y > 0 ? y - 1 : 0) * ww;
    const yc = y * ww;
    const yp = (y + 1 < wh ? y + 1 : wh - 1) * ww;
    let rowLap = 0;
    let rowC = 0;
    const iRowPrev = y * ww1;
    const iRowCurr = (y + 1) * ww1;
    for (let x = 0; x < ww; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < ww ? x + 1 : ww - 1;
      const idx = yc + x;
      const lv = Math.abs(luma[ym + x] + luma[yp + x] + luma[yc + xm] + luma[yc + xp] - 4 * luma[idx]);
      lap[idx] = lv;
      rowLap += lv;
      iiLap[iRowCurr + x + 1] = iiLap[iRowPrev + x + 1] + rowLap;
      rowC += (chroma[idx] > 20 || luma[idx] > 105) ? 1 : 0;
      iiC[iRowCurr + x + 1] = iiC[iRowPrev + x + 1] + rowC;
    }
  }

  const rectMean = (ii, x0, y0, x1, y1) => {
    const ax0 = Math.max(0, Math.min(ww, x0));
    const ax1 = Math.max(0, Math.min(ww, x1));
    const ay0 = Math.max(0, Math.min(wh, y0));
    const ay1 = Math.max(0, Math.min(wh, y1));
    if (ax1 <= ax0 || ay1 <= ay0) return 0;
    const s = ii[ay1 * ww1 + ax1] - ii[ay0 * ww1 + ax1] - ii[ay1 * ww1 + ax0] + ii[ay0 * ww1 + ax0];
    return s / ((ax1 - ax0) * (ay1 - ay0));
  };

  const maxH = (arr, rad, name) => {
    const out = getF32(name, workArea);
    for (let y = 0; y < wh; y++) {
      const row = y * ww;
      for (let x = 0; x < ww; x++) {
        let mv = arr[row + x];
        const a = Math.max(0, x - rad), b = Math.min(ww - 1, x + rad);
        for (let k = a; k <= b; k++) {
          if (arr[row + k] > mv) mv = arr[row + k];
        }
        out[row + x] = mv;
      }
    }
    return out;
  };
  const maxV = (arr, rad, name) => {
    const out = getF32(name, workArea);
    for (let y = 0; y < wh; y++) {
      const a = Math.max(0, y - rad), b = Math.min(wh - 1, y + rad);
      const row = y * ww;
      for (let x = 0; x < ww; x++) {
        let mv = arr[row + x];
        for (let k = a; k <= b; k++) {
          const v = arr[k * ww + x];
          if (v > mv) mv = v;
        }
        out[row + x] = mv;
      }
    }
    return out;
  };

  const sThr = 38, cThr = 42;
  const mhLft = maxH(stepLft, 2, 'epMhLft');
  const mhRgt = maxH(stepRgt, 2, 'epMhRgt');
  const mhCh = maxH(cdistH, 2, 'epMhCh');
  const mvTop = maxV(stepTop, 2, 'epMvTop');
  const mvBot = maxV(stepBot, 2, 'epMvBot');
  const mvCv = maxV(cdistV, 2, 'epMvCv');

  // 1D prefix sums: csLft/csRgt indexed as y * ww + x for y in [0..wh], csTop/csBot as y * ww1 + x for x in [0..ww]
  const csLft = getF32('epCsLft', (wh + 1) * ww);
  const csRgt = getF32('epCsRgt', (wh + 1) * ww);
  const csTop = getF32('epCsTop', wh * ww1);
  const csBot = getF32('epCsBot', wh * ww1);
  csLft.fill(0, 0, ww);
  csRgt.fill(0, 0, ww);

  for (let y = 0; y < wh; y++) {
    const row = y * ww;
    const prevRow = y * ww;
    const nextRow = (y + 1) * ww;
    const hRow = y * ww1;
    csTop[hRow] = 0;
    csBot[hRow] = 0;
    let accTop = 0, accBot = 0;
    for (let x = 0; x < ww; x++) {
      const idx = row + x;
      const ch = Math.min(1, mhCh[idx] / cThr);
      const cv = Math.min(1, mvCv[idx] / cThr);
      const ml = 0.70 * Math.min(1, mhLft[idx] / sThr) + 0.30 * ch;
      const mr = 0.70 * Math.min(1, mhRgt[idx] / sThr) + 0.30 * ch;
      const mt = 0.70 * Math.min(1, mvTop[idx] / sThr) + 0.30 * cv;
      const mb = 0.70 * Math.min(1, mvBot[idx] / sThr) + 0.30 * cv;
      csLft[nextRow + x] = csLft[prevRow + x] + ml;
      csRgt[nextRow + x] = csRgt[prevRow + x] + mr;
      accTop += mt;
      accBot += mb;
      csTop[hRow + x + 1] = accTop;
      csBot[hRow + x + 1] = accBot;
    }
  }

  const stride = Math.max(3, Math.floor(Math.min(ww, wh) / 32));
  const xs = [];
  for (let x = 2; x < ww - 2; x += stride) xs.push(x);
  const ys = [];
  for (let y = 2; y < wh - 2; y += stride) ys.push(y);

  let bestScore = -1;
  let bestBox = null;
  const imgLapP80 = Math.max(12, percentile(lap, 80));

  for (let ix1 = 0; ix1 < xs.length; ix1++) {
    const x1 = xs[ix1];
    for (let ix2 = ix1 + 1; ix2 < xs.length; ix2++) {
      const x2 = xs[ix2];
      const bw = x2 - x1;
      if (bw < ww * 0.25 || bw > ww * 0.94) continue;
      const minBh = Math.max(Math.floor(wh * 0.24), Math.floor(bw / 0.80));
      const maxBh = Math.min(Math.floor(wh * 0.94), Math.floor(bw / 0.62));
      if (minBh > maxBh) continue;
      for (let iy1 = 0; iy1 < ys.length; iy1++) {
        const y1 = ys[iy1];
        if (y1 + minBh >= wh - 1) break;
        for (let iy2 = iy1 + 1; iy2 < ys.length; iy2++) {
          const y2 = ys[iy2];
          const bh = y2 - y1;
          if (bh < minBh) continue;
          if (bh > maxBh) break;
          const af = (bw * bh) / workArea;
          if (af < 0.10 || af > 0.78) continue;

          const sTop = (csTop[y1 * ww1 + x2] - csTop[y1 * ww1 + x1]) / bw;
          const sBot = (csBot[y2 * ww1 + x2] - csBot[y2 * ww1 + x1]) / bw;
          const sLft = (csLft[y2 * ww + x1] - csLft[y1 * ww + x1]) / bh;
          const sRgt = (csRgt[y2 * ww + x2] - csRgt[y1 * ww + x2]) / bh;
          const sides = [sTop, sBot, sLft, sRgt].sort((a, b) => a - b);
          if (sides[1] < 0.60 || sides[0] < 0.30) continue;

          const my = Math.max(2, Math.round(bh * 0.10));
          const mx = Math.max(2, Math.round(bw * 0.10));
          const cTop = rectMean(iiC, x1 + mx, y1 + 1, x2 - mx, y1 + my);
          const cBot = rectMean(iiC, x1 + mx, y2 - my, x2 - mx, y2 - 1);
          const cLft = rectMean(iiC, x1 + 1, y1 + my, x1 + mx, y2 - my);
          const cRgt = rectMean(iiC, x2 - mx, y1 + my, x2 - 1, y2 - my);
          const minRimC = Math.min(cTop, cBot, cLft, cRgt);
          if (minRimC < 0.40) continue;

          const aspect = bw / bh;
          const mean4 = 0.25 * (sTop + sBot + sLft + sRgt);
          const edgeComb = 0.55 * mean4 + 0.30 * sides[1] + 0.15 * sides[0];
          const aspErr = Math.abs(aspect - CARD_ASPECT) / CARD_ASPECT;
          const aspSc = Math.max(0, 1 - aspErr * 2.4);
          const cxN = ((x1 + x2) * 0.5) / ww;
          const cyN = ((y1 + y2) * 0.5) / wh;
          const distC = Math.hypot((cxN - 0.5) * 1.15, (cyN - 0.5) * 0.55);
          const rimSc = 0.5 * minRimC + 0.5 * (0.25 * (cTop + cBot + cLft + cRgt));
          const meanLap = rectMean(iiLap, x1 + mx, y1 + my, x2 - mx, y2 - my);
          const focusSc = Math.min(1, meanLap / Math.max(imgLapP80 * 1.35, 18));
          const preSc =
            0.44 * edgeComb +
            0.16 * aspSc +
            0.12 * rimSc +
            0.16 * focusSc +
            0.06 * Math.min(1, Math.sqrt(af / 0.22)) +
            0.08 * Math.max(0, 1 - distC / 0.55);

          if (preSc > bestScore - 0.12) {
            const quad = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
            const ehit = quadEdgesTouchingFrame(quad, ww, wh);
            if (ehit >= 3) continue;
            const { meanGrad, meanRgbStd, meanChroma, looksLikeBack } = quadInteriorStats(quad, rgba, grad, ww, wh);
            if (meanRgbStd < 18 || meanGrad < 5) continue;
            const texSc = Math.min(1, (meanGrad / 16) * 0.6 + (meanRgbStd / 42) * 0.4);
            let sc = preSc + 0.12 * texSc + Math.min(0.05, (meanChroma / 60) * 0.05) - 0.12 * ehit;
            if (looksLikeBack) sc -= 0.42;
            if (sc > bestScore) {
              bestScore = sc;
              bestBox = { x1, y1, x2, y2, af };
            }
          }
        }
      }
    }
  }

  if (!bestBox) return null;

  let { x1, y1, x2, y2, af } = bestBox;
  const evalRow = (arrStep, y) => {
    const row = y * ww;
    let s = 0;
    for (let x = x1; x < x2; x++) {
      s += 0.70 * Math.min(1, arrStep[row + x] / sThr) + 0.30 * Math.min(1, cdistV[row + x] / cThr);
    }
    return s / Math.max(1, x2 - x1);
  };
  const evalCol = (arrStep, x) => {
    let s = 0;
    for (let y = y1; y < y2; y++) {
      const idx = y * ww + x;
      s += 0.70 * Math.min(1, arrStep[idx] / sThr) + 0.30 * Math.min(1, cdistH[idx] / cThr);
    }
    return s / Math.max(1, y2 - y1);
  };
  const refine1D = (cur, lo, hi, fn) => {
    let bi = cur, bv = fn(cur);
    const a = Math.max(lo, cur - 4), b = Math.min(hi, cur + 5);
    for (let cand = a; cand < b; cand++) {
      const v = fn(cand);
      if (v > bv) {
        bv = v;
        bi = cand;
      }
    }
    return bi;
  };

  y1 = refine1D(y1, 1, y2 - 16, (y) => evalRow(stepTop, y));
  y2 = refine1D(y2, y1 + 16, wh - 2, (y) => evalRow(stepBot, y));
  x1 = refine1D(x1, 1, x2 - 12, (x) => evalCol(stepLft, x));
  x2 = refine1D(x2, x1 + 12, ww - 2, (x) => evalCol(stepRgt, x));

  const sx = origW / ww;
  const sy = origH / wh;
  return {
    score: bestScore,
    areaFrac: af,
    quad: [[x1 * sx, y1 * sy], [x2 * sx, y1 * sy], [x2 * sx, y2 * sy], [x1 * sx, y2 * sy]],
  };
}

function ensurePortraitQuad(quad) {
  const wQuad = 0.5 * (dist(quad[0], quad[1]) + dist(quad[2], quad[3]));
  const hQuad = 0.5 * (dist(quad[1], quad[2]) + dist(quad[3], quad[0]));
  if (wQuad > LANDSCAPE_QUAD_RATIO * hQuad) {
    return [quad[1], quad[2], quad[3], quad[0]];
  }
  return quad;
}

function quadBBoxAreaFrac(quad, origW, origH) {
  const [x1, y1, x2, y2] = quadBBox(quad);
  const cx1 = Math.max(0, Math.min(origW, x1));
  const cx2 = Math.max(0, Math.min(origW, x2));
  const cy1 = Math.max(0, Math.min(origH, y1));
  const cy2 = Math.max(0, Math.min(origH, y2));
  return (Math.max(0, cx2 - cx1) * Math.max(0, cy2 - cy1)) / Math.max(1, origW * origH);
}

function shouldEmitAltCrops(confidence, source, bboxAreaFrac, isFallback) {
  return (
    Boolean(isFallback) ||
    confidence < ALT_CROP_CONF_THRESHOLD ||
    source === 'quad-coarse' ||
    bboxAreaFrac < ALT_CROP_MIN_BBOX_AREA
  );
}

function buildAltCrops(srcCanvas, origW, origH, srcData = null) {
  // Alt 1: center-card — centered 5:7 portrait box covering 80% of limiting dimension
  const ratio = origW / Math.max(1, origH);
  let cw, ch;
  if (ratio > CARD_ASPECT) {
    ch = origH * ALT_CENTER_FRAC;
    cw = ch * CARD_ASPECT;
  } else {
    cw = origW * ALT_CENTER_FRAC;
    ch = cw / CARD_ASPECT;
  }
  const cx0 = (origW - cw) * 0.5;
  const cy0 = (origH - ch) * 0.5;
  const centerQuad = [[cx0, cy0], [cx0 + cw, cy0], [cx0 + cw, cy0 + ch], [cx0, cy0 + ch]];

  // Alt 2: full-card — 4%-trimmed full-frame quad, rolled 90 deg CCW if strongly landscape
  const fx0 = origW * ALT_FULL_TRIM_FRAC;
  const fx1 = origW * (1 - ALT_FULL_TRIM_FRAC);
  const fy0 = origH * ALT_FULL_TRIM_FRAC;
  const fy1 = origH * (1 - ALT_FULL_TRIM_FRAC);
  const fullQuad = ensurePortraitQuad([[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]]);

  const hiRes = origW >= OCR_HI_RES_MIN_WIDTH;
  const specs = [
    ['center-card', centerQuad],
    ['full-card', fullQuad],
  ];
  return specs.map(([altSource, altQuad]) => {
    const altCanvas = warpCardQuad(srcCanvas, altQuad, CANONICAL_W, CANONICAL_H, srcData);
    altCanvas._altSource = altSource;
    if (hiRes) {
      altCanvas._ocrCanvas = warpCardQuad(srcCanvas, altQuad, CANONICAL_W * 2, CANONICAL_H * 2, srcData);
    }
    return altCanvas;
  });
}

function quadAvgWidth(q) {
  return 0.5 * (dist(q[0], q[1]) + dist(q[3], q[2]));
}

/**
 * Detect 1 or more Pokémon cards in a photo and warp each to canonical 245x342.
 * @param {HTMLCanvasElement|HTMLImageElement|ImageBitmap|HTMLVideoElement} source
 * @param {{ maxCards?: number, assumeSingleCard?: boolean, ringAligned?: boolean }} [options]
 * @returns {Promise<Array<{ quad: Array<[number, number]>, cropCanvas: HTMLCanvasElement, previewDataUrl: string, confidence: number, source?: string, _ringCrop?: HTMLCanvasElement, altCrops?: HTMLCanvasElement[] }>>}
 */
export async function detectCardsInCanvas(source, options = {}) {
  const maxCards = options.maxCards ?? 16;
  const ringAligned = Boolean(options.ringAligned);
  const assumeSingleCard = Boolean(options.assumeSingleCard || ringAligned);

  const srcCanvas = sourceToCanvas(source);
  const ownsSrcCanvas = srcCanvas !== source;
  try {
    const origW = srcCanvas.width;
    const origH = srcCanvas.height;
    if (origW < 20 || origH < 20) return [];
    let sharedSrcData = null;
    const getSharedSrcData = () => {
      if (!sharedSrcData) {
        sharedSrcData = srcCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, origW, origH).data;
      }
      return sharedSrcData;
    };

    const origRatio = origW / origH;
    const quality = Math.max(origW, origH) <= 512
      ? measureImageQuality({ data: getSharedSrcData(), width: origW, height: origH })
      : measureImageQuality(srcCanvas);

  // Pass 1: Normal working scale (384px, 100% dual-parity with ml/quad_detector.py)
  const normalPass = segmentAtScale(
    srcCanvas,
    origW,
    origH,
    origRatio,
    384,
    assumeSingleCard,
    0.28,
    false,
    ringAligned
  );

  const makeFullFrameResult = (conf) => {
    const fullQuad = [[0, 0], [origW, 0], [origW, origH], [0, origH]];
    const cropCanvas = document.createElement('canvas');
    cropCanvas.width = CANONICAL_W;
    cropCanvas.height = CANONICAL_H;
    const cctx = cropCanvas.getContext('2d', { willReadFrequently: true });
    cctx.imageSmoothingEnabled = true;
    cctx.imageSmoothingQuality = 'high';
    cctx.drawImage(srcCanvas, 0, 0, CANONICAL_W, CANONICAL_H);
    if (origW >= OCR_HI_RES_MIN_WIDTH) {
      const hiCanvas = document.createElement('canvas');
      hiCanvas.width = CANONICAL_W * 2;
      hiCanvas.height = CANONICAL_H * 2;
      const hctx = hiCanvas.getContext('2d', { willReadFrequently: true });
      hctx.imageSmoothingEnabled = true;
      hctx.imageSmoothingQuality = 'high';
      hctx.drawImage(srcCanvas, 0, 0, hiCanvas.width, hiCanvas.height);
      cropCanvas._ocrCanvas = hiCanvas;
    }
    return [{
      quad: fullQuad,
      cropCanvas,
      previewDataUrl: (cropCanvas._ocrCanvas || cropCanvas).toDataURL('image/jpeg', 0.90),
      confidence: conf,
      source: 'tight-scan',
    }];
  };

  if (normalPass.tightScan) {
    const keptW = normalPass.keptWork;
    const { workW, workH } = normalPass;
    if (keptW.length === 0 || keptW[0].areaFrac > 0.76) {
      return makeFullFrameResult(0.92);
    }
    const [bx1, by1, bx2, by2] = quadBBox(keptW[0].quad);
    const sc0 = keptW[0].score;
    const a0 = keptW[0].areaFrac;
    const rot0 = Boolean(keptW[0].wasRotated);
    const pxW0 = bx2 - bx1;
    const pxH0 = by2 - by1;
    const w0 = pxW0 / workW;
    const h0 = pxH0 / workH;
    const cx0 = (bx1 + bx2) * 0.5 / workW;
    const cy0 = (by1 + by2) * 0.5 / workH;
    if (a0 < 0.55 && cx0 >= 0.34 && cx0 <= 0.66 && cy0 <= 0.45 && w0 >= 0.64) {
      return makeFullFrameResult(0.90);
    }
    const isStrongPortraitCard =
      a0 >= 0.08 &&
      sc0 >= 0.95 &&
      !rot0 &&
      pxH0 > pxW0 * 1.15 &&
      cx0 >= 0.34 &&
      cx0 <= 0.66;
    if (
      keptW.length === 1 &&
      !isStrongPortraitCard &&
      (a0 < 0.22 || (a0 < 0.45 && cx0 >= 0.34 && cx0 <= 0.66 && cy0 >= 0.16 && cy0 <= 0.58 && w0 > h0))
    ) {
      return makeFullFrameResult(0.88);
    }
  }

  // Pass 2: Coarse Pyramid Pass (160px, relaxed edgeSup=0.18) when blurry, weak/empty, or suspicious inner box
  const normalKept = normalPass.keptOrig;
  const normalTopConf = normalKept.length > 0 ? normalKept[0].score : 0;
  let suspiciousInner = false;
  if (assumeSingleCard && !ringAligned && normalKept.length > 0) {
    const nPaf = polygonArea(normalKept[0].quad) / Math.max(1, origW * origH);
    const nRot = Boolean(normalKept[0].wasRotated);
    suspiciousInner = nPaf < 0.22 || (nRot && nPaf < 0.36);
  }
  const needCoarse = Boolean(quality.isBlurry) || normalKept.length === 0 || normalTopConf < 0.55 || suspiciousInner;

  let kept;
  if (needCoarse) {
    const coarsePass = segmentAtScale(
      srcCanvas,
      origW,
      origH,
      origRatio,
      COARSE_WORK_MAX_SIDE,
      assumeSingleCard,
      0.18,
      true,
      ringAligned
    );
    kept = selectMultiscaleKept(normalKept, coarsePass.keptOrig, origW, origH, assumeSingleCard, quality, ringAligned);
  } else {
    kept = normalKept;
  }

  // Pass 3: Directional edge-projection rescue for sharp non-ring single cards when segmentation
  // failed, returned weak confidence (< 0.56), returned a weak edge-clipped rotated card, or
  // latched onto a tiny rotated landscape inner-artwork box inside an upright full card.
  if (assumeSingleCard && !ringAligned && !quality.isBlurry) {
    let epMode = '';
    if (kept.length === 0) {
      epMode = 'empty';
    } else {
      const top = kept[0];
      const topPaf = polygonArea(top.quad) / Math.max(1, origW * origH);
      const topRot = Boolean(top.wasRotated);
      const topEhit = top.edgesHit || 0;
      if (top.score < EDGE_PROJ_TRIGGER_CONF) epMode = 'weak';
      else if (topRot && topEhit >= 1 && top.score < 0.72) epMode = 'clipped_rot';
      else if (topRot && topPaf < 0.18) epMode = 'tiny_rot';
    }
    if (epMode) {
      const ep = edgeProjectionRescue(srcCanvas, origW, origH);
      if (ep) {
        let acceptEp = false;
        if (epMode === 'empty') {
          acceptEp = ep.score >= EDGE_PROJ_EMPTY_ACCEPT_SCORE;
        } else if (epMode === 'weak') {
          acceptEp = ep.score >= EDGE_PROJ_ACCEPT_SCORE;
        } else if (epMode === 'clipped_rot') {
          const epEhit = quadEdgesTouchingFrame(ep.quad, origW, origH);
          acceptEp = ep.score >= EDGE_PROJ_ACCEPT_SCORE && epEhit === 0 && ep.areaFrac >= 0.15;
        } else if (epMode === 'tiny_rot') {
          const topQ = kept[0].quad;
          const origArea = Math.max(1, origW * origH);
          const topPaf = polygonArea(topQ) / origArea;
          const epPaf = polygonArea(ep.quad) / origArea;
          acceptEp =
            ep.score >= EDGE_PROJ_ACCEPT_SCORE &&
            quadCenterInside(topQ, ep.quad) &&
            epPaf >= topPaf * 1.70 &&
            epPaf <= 0.78;
        }
        if (acceptEp) {
          kept = [{
            score: Math.min(0.95, ep.score * 0.85),
            areaFrac: ep.areaFrac,
            source: 'quad',
            wasRotated: false,
            edgesHit: 0,
            meanChroma: 0,
            quad: ep.quad,
          }];
        }
      }
    }
  }

  // Green-Ring Trust Mode
  if (ringAligned) {
    const ringQuad = buildRingTrustQuad(origW, origH);
    const ringQuadRounded = ringQuad.map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10]);

    let accepted = null;
    for (const item of kept) {
      const { areaFrac, aspect, distCenter } = quadMetricsOrig(item.quad, origW, origH);
      if (
        item.score >= RING_TRUST_MIN_SCORE &&
        areaFrac >= RING_TRUST_MIN_AREA &&
        aspect >= RING_TRUST_MIN_ASPECT &&
        aspect <= RING_TRUST_MAX_ASPECT &&
        distCenter <= RING_TRUST_MAX_DIST_CENTER
      ) {
        accepted = item;
        break;
      }
    }

    if (!accepted) {
      const sd = getSharedSrcData();
      const ringCanvas = warpCardQuad(srcCanvas, ringQuad, CANONICAL_W, CANONICAL_H, sd);
      if (quadAvgWidth(ringQuad) >= OCR_HI_RES_MIN_WIDTH) {
        ringCanvas._ocrCanvas = warpCardQuad(srcCanvas, ringQuad, CANONICAL_W * 2, CANONICAL_H * 2, sd);
      }
      return [{
        quad: ringQuadRounded,
        cropCanvas: ringCanvas,
        previewDataUrl: (ringCanvas._ocrCanvas || ringCanvas).toDataURL('image/jpeg', 0.90),
        confidence: RING_TRUST_FALLBACK_CONF,
        source: 'ring-trust',
      }];
    }

    const sd = getSharedSrcData();
    const acceptedQuad = ensurePortraitQuad(accepted.quad);
    const rawCrop = warpCardQuad(srcCanvas, acceptedQuad, CANONICAL_W, CANONICAL_H, sd);
    const { quad: qExtracted, canvas: cropCanvas } = maybeExtractSlabInnerQuad(srcCanvas, acceptedQuad, rawCrop, sd);
    if (cropCanvas !== rawCrop) {
      rawCrop.width = 0;
      rawCrop.height = 0;
    }
    const qFinal = ensurePortraitQuad(qExtracted);
    const qRounded = qFinal.map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10]);
    if (quadAvgWidth(qFinal) >= OCR_HI_RES_MIN_WIDTH) {
      cropCanvas._ocrCanvas = warpCardQuad(srcCanvas, qFinal, CANONICAL_W * 2, CANONICAL_H * 2, sd);
    }
    const confVal = Math.round(Math.min(0.99, accepted.score) * 1000) / 1000;
    const outObj = {
      quad: qRounded,
      cropCanvas,
      previewDataUrl: (cropCanvas._ocrCanvas || cropCanvas).toDataURL('image/jpeg', 0.90),
      confidence: confVal,
      source: accepted.source,
    };
    if (confVal < RING_ALT_CROP_CONF_THRESHOLD) {
      const ringCanvas = warpCardQuad(srcCanvas, ringQuad, CANONICAL_W, CANONICAL_H, sd);
      if (quadAvgWidth(ringQuad) >= OCR_HI_RES_MIN_WIDTH) {
        ringCanvas._ocrCanvas = warpCardQuad(srcCanvas, ringQuad, CANONICAL_W * 2, CANONICAL_H * 2, sd);
      }
      outObj._ringCrop = ringCanvas;
    }
    return [outObj];
  }

  const limit = assumeSingleCard ? 1 : Math.max(1, maxCards);
  if (kept.length > 0) {
    const top = kept.slice(0, limit);
    if (top.length > 1) {
      const rowUnit = Math.max(origH * 0.20, 1);
      top.sort((a, b) => {
        const ay = (a.quad[0][1] + a.quad[1][1] + a.quad[2][1] + a.quad[3][1]) * 0.25;
        const by = (b.quad[0][1] + b.quad[1][1] + b.quad[2][1] + b.quad[3][1]) * 0.25;
        const ra = Math.round(ay / rowUnit);
        const rb = Math.round(by / rowUnit);
        if (ra !== rb) return ra - rb;
        const ax = (a.quad[0][0] + a.quad[1][0] + a.quad[2][0] + a.quad[3][0]) * 0.25;
        const bx = (b.quad[0][0] + b.quad[1][0] + b.quad[2][0] + b.quad[3][0]) * 0.25;
        return ax - bx;
      });
    }

    const sd = getSharedSrcData();
    return top.map((item) => {
      let rawQuad = item.quad;
      let preserveBottomClipped = false;
      if (assumeSingleCard && !ringAligned && item.wasRotated && item.score < 0.58) {
        const [, minY, , maxY] = quadBBox(rawQuad);
        if (maxY >= origH * 0.96 && minY >= origH * 0.15) {
          rawQuad = [rawQuad[3], rawQuad[0], rawQuad[1], rawQuad[2]];
          preserveBottomClipped = true;
        }
      }
      const itemQuad = preserveBottomClipped ? rawQuad : ensurePortraitQuad(rawQuad);
      const rawCrop = warpCardQuad(srcCanvas, itemQuad, CANONICAL_W, CANONICAL_H, sd);
      const { quad: qExtracted, canvas: cropCanvas } = maybeExtractSlabInnerQuad(srcCanvas, itemQuad, rawCrop, sd);
      if (cropCanvas !== rawCrop) {
        rawCrop.width = 0;
        rawCrop.height = 0;
      }
      const qFinal = preserveBottomClipped ? qExtracted : ensurePortraitQuad(qExtracted);
      const qRounded = qFinal.map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10]);
      if (quadAvgWidth(qFinal) >= OCR_HI_RES_MIN_WIDTH) {
        cropCanvas._ocrCanvas = warpCardQuad(srcCanvas, qFinal, CANONICAL_W * 2, CANONICAL_H * 2, sd);
      }
      const confVal = Math.round(Math.min(0.99, item.score) * 1000) / 1000;
      const outObj = {
        quad: qRounded,
        cropCanvas,
        previewDataUrl: (cropCanvas._ocrCanvas || cropCanvas).toDataURL('image/jpeg', 0.90),
        confidence: confVal,
        source: item.source,
      };
      if (
        assumeSingleCard &&
        shouldEmitAltCrops(confVal, item.source, quadBBoxAreaFrac(qFinal, origW, origH), false)
      ) {
        const altCrops = buildAltCrops(srcCanvas, origW, origH, sd);
        outObj.altCrops = altCrops;
        cropCanvas._altCrops = altCrops;
      }
      return outObj;
    });
  }

  // Fallback crop
  const sd = getSharedSrcData();
  const fb = smartFallbackQuad(origW, origH, normalPass.grad, normalPass.chroma, normalPass.workW, normalPass.workH);
  const fbQuad = ensurePortraitQuad(fb.quad).map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10]);
  const fbCanvas = warpCardQuad(srcCanvas, fbQuad, CANONICAL_W, CANONICAL_H, sd);
  if (quadAvgWidth(fbQuad) >= OCR_HI_RES_MIN_WIDTH) {
    fbCanvas._ocrCanvas = warpCardQuad(srcCanvas, fbQuad, CANONICAL_W * 2, CANONICAL_H * 2, sd);
  }
  const fbObj = {
    quad: fbQuad,
    cropCanvas: fbCanvas,
    previewDataUrl: (fbCanvas._ocrCanvas || fbCanvas).toDataURL('image/jpeg', 0.90),
    confidence: fb.confidence,
    source: 'fallback',
  };
  if (assumeSingleCard) {
    const altCrops = buildAltCrops(srcCanvas, origW, origH, sd);
    fbObj.altCrops = altCrops;
    fbCanvas._altCrops = altCrops;
  }
  return [fbObj];
  } finally {
    if (ownsSrcCanvas && srcCanvas) {
      srcCanvas.width = 0;
      srcCanvas.height = 0;
    }
  }
}
