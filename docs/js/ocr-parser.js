/**
 * Pokémon TCG serial & name OCR parser + lazy Tesseract.js WebWorker runner.
 *
 * Dual-parity mirror of ml/ocr.py:
 * - Identical serial regexes (BW38, SWSH123, XY76, SVP 044, SM138, 51/99, 025/193,
 *   TG05/TG30, GG45/GG70, RC21/RC25, 102/102)
 * - Identical OCR typo normalizations (5l/99 -> 51/99, O25/193 -> 025/193, BVV38 -> BW38)
 * - Identical name cleaning & fuzzy/serial scoring
 * - Lazy-loaded Tesseract.js v5 WebWorker targeting only tiny Name & Serial strips
 */

const TESSERACT_CDN_URL = 'https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.esm.min.js';

const NAME_NOISE_WORDS = new Set([
  'basic', 'bask', 'baslc', 'stage', 'stage1', 'stage2', '5tage', '5tage1', '5tage2',
  'hp', 'trainer', 'item', 'supporter', 'stadium', 'tool', 'pokemon', 'pokémon',
  'evolves', 'from', 'rom', 'restored', 'fusion', 'strike', 'single', 'rapid',
  'ancient', 'future', 'ace', 'spec', 'energy', 'special', 'level', 'lv', 'put',
  'onto', 'active', 'certified', 'guaranty', 'comp', 'company', 'gem', 'mint',
  'cgc', 'psa', 'bgs', 'holo', 'game',
]);

const PROMO_PREFIX_FIXES = [
  [/\b(?:BVV|8W|B\\\/|B\\\/V|8VV)/gi, 'BW'],
  [/\b(?:SVVSH|5W5H|5WSH|SW5H|S\\\/SH)/gi, 'SWSH'],
  [/\b(?:5VP|SV8|5V8)/gi, 'SVP'],
  [/\b(?:5M)/gi, 'SM'],
  [/\b(?:H6SS|HG55|HG5S|HGS5)/gi, 'HGSS'],
  [/\b(?:0P)/gi, 'DP'],
];

const PROMO_CODE_RE = /\b(SWSH|HGSS|SVP|BW|XY|SM|DP|MEP)\s*(?:-|EN|EM|CN)?\s*([0-9OoIl|SBZgq]{1,4})\b/i;
const GALLERY_FRAC_RE = /\b(TG|GG|RC|SV|SH|SL|H)\s*([0-9OoIl|SB]{1,3})\s*[/\\|']\s*(?:TG|GG|RC|SV|SH|SL|H)?\s*([0-9OoIl|SB]{1,3})\b/i;
const STD_FRAC_RE = /(?:^|[^A-Za-z0-9])([0-9OoIl|SB]{1,3})\s*[/\\|']\s*([0-9OoIl|SB]{2,3})(?![A-Za-z0-9])/g;
const GALLERY_SOLO_RE = /\b(TG|GG|RC|SV)\s*([0-9OoIl|SB]{1,3})\b/i;

const DIGIT_MAP = {
  O: '0', o: '0', Q: '0', D: '0',
  I: '1', l: '1', '|': '1',
  S: '5', s: '5',
  B: '8',
  Z: '2', z: '2',
  g: '9', q: '9',
};

const PROMO_SET_MAP = {
  BW: 'bwp',
  SWSH: 'swshp',
  XY: 'xyp',
  SM: 'smp',
  SVP: 'svp',
  DP: 'dpp',
  HGSS: 'hgssp',
  MEP: 'mep',
};

function fixDigits(str) {
  let out = '';
  for (let i = 0; i < str.length; i++) {
    const ch = DIGIT_MAP[str[i]] ?? str[i];
    if (ch >= '0' && ch <= '9') out += ch;
  }
  return out;
}

export function normalizeAlnum(s) {
  return String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
}

export function stripLeadingZeros(s) {
  const trimmed = String(s || '').trim();
  const m = trimmed.match(/^([A-Za-z]*)0*([0-9]+)$/);
  if (m) return `${m[1].toUpperCase()}${m[2]}`;
  return trimmed.toUpperCase();
}

/**
 * Parse and normalize a Pokémon card serial from raw OCR text.
 * Mirrors ml/ocr.py parse_serial_text() identically.
 * @param {string} rawText
 * @returns {{ rawSerial: string, normalizedSerial: string, localPart: string, promoSetHint: string|null, setTotal: number|null }}
 */
export function parseSerialText(rawText) {
  const text = String(rawText || '').trim();
  if (!text) {
    return {
      rawSerial: '',
      normalizedSerial: '',
      localPart: '',
      promoSetHint: null,
      setTotal: null,
    };
  }

  let cleaned = text.replace(/[\r\n]+/g, ' ').replace(/\s+/g, ' ').trim();
  let cleanedNoYears = cleaned.replace(/\b(?:199[5-9]|20[0-3][0-9])\b/g, ' ');
  for (const [pat, repl] of PROMO_PREFIX_FIXES) {
    cleanedNoYears = cleanedNoYears.replace(pat, repl);
  }

  // 1. Gallery / subset fraction
  const mGal = cleanedNoYears.match(GALLERY_FRAC_RE);
  if (mGal) {
    const prefix = mGal[1].toUpperCase();
    const numS = fixDigits(mGal[2]);
    const denS = fixDigits(mGal[3]);
    if (numS && denS) {
      const numI = parseInt(numS, 10);
      const denI = parseInt(denS, 10);
      if (numI >= 1 && numI <= 350 && denI >= 1 && denI <= 350) {
        return {
          rawSerial: mGal[0].trim(),
          normalizedSerial: `${prefix}${numS}/${prefix}${denS}`,
          localPart: `${prefix}${numS}`,
          promoSetHint: null,
          setTotal: denI,
        };
      }
    }
  }

  // Strip orphaned denominator fragments after a slash (e.g. '/SV94', '/TG30', '/GG70')
  // so standalone promo/gallery matchers NEVER emit the set denominator as the card number!
  const cleanedNoDenom = cleanedNoYears.replace(
    /[/\\]\s*(?:TG|GG|RC|SV|SH|SL|H|BW|XY|SM|SWSH|SVP)?\s*[0-9OoIl|SB]{1,4}\b/gi,
    ' ',
  );

  // 2. Promo codes (BW38, SWSH123, XY76, SVP 044, SM138, DP51, HGSS01)
  const mPromo = cleanedNoDenom.match(PROMO_CODE_RE);
  if (mPromo) {
    const prefix = mPromo[1].toUpperCase();
    const numS = fixDigits(mPromo[2]);
    if (numS) {
      const numI = parseInt(numS, 10);
      if (numI >= 1 && numI <= 999) {
        const norm = `${prefix}${numS}`;
        const localPart = prefix === 'SVP' ? numS : norm;
        return {
          rawSerial: mPromo[0].trim(),
          normalizedSerial: norm,
          localPart,
          promoSetHint: PROMO_SET_MAP[prefix] || null,
          setTotal: null,
        };
      }
    }
  }

  // 3. Standard numeric fraction (51/99, 025/193, 102/102, 5l/99 -> 51/99, 205/'65 -> 205/165)
  const cleanedFrac = cleanedNoYears.replace(/(\/\s*)['`!]([0-9]{2}\b)/g, '$11$2');
  let bestStd = null;
  STD_FRAC_RE.lastIndex = 0;
  let mStd;
  while ((mStd = STD_FRAC_RE.exec(cleanedFrac)) !== null) {
    const numS = fixDigits(mStd[1]);
    const denS = fixDigits(mStd[2]);
    if (!numS || !denS) continue;
    const numI = parseInt(numS, 10);
    const denI = parseInt(denS, 10);
    if (numI >= 1 && numI <= 400 && denI >= 5 && denI <= 350) {
      const hasSlash = mStd[0].includes('/');
      const p1 = hasSlash ? 2 : 1;
      const p2 = numI <= denI + 80 ? 1 : 0;
      const score = p1 * 10 + p2;
      if (!bestStd || score > bestStd.score) {
        bestStd = {
          score,
          rawMatch: mStd[0].replace(/^[^A-Za-z0-9]+/, '').trim(),
          numS,
          denI,
        };
      }
    }
  }

  if (bestStd) {
    return {
      rawSerial: bestStd.rawMatch,
      normalizedSerial: `${bestStd.numS}/${bestStd.denI}`,
      localPart: bestStd.numS,
      promoSetHint: null,
      setTotal: bestStd.denI,
    };
  }

  // 4. Standalone gallery code (NEVER from denominator side of a slash!)
  const mGSolo = cleanedNoDenom.match(GALLERY_SOLO_RE);
  if (mGSolo) {
    const prefix = mGSolo[1].toUpperCase();
    const numS = fixDigits(mGSolo[2]);
    if (numS && parseInt(numS, 10) >= 1 && parseInt(numS, 10) <= 200) {
      const norm = `${prefix}${numS}`;
      return {
        rawSerial: mGSolo[0].trim(),
        normalizedSerial: norm,
        localPart: norm,
        promoSetHint: null,
        setTotal: null,
      };
    }
  }

  return {
    rawSerial: cleaned.slice(0, 40),
    normalizedSerial: '',
    localPart: '',
    promoSetHint: null,
    setTotal: null,
  };
}

/**
 * Clean top-strip OCR text by stripping stage labels, HP numbers, and punctuation noise.
 * @param {string} rawName
 * @returns {string}
 */
export function cleanOcrName(rawName) {
  if (!rawName) return '';
  let text = String(rawName).replace(/[\r\n]+/g, ' ');
  // Strip "Evolves from <PrevEvo>" and "Put <Name> on the" so pre-evolution names never hijack card name
  text = text.replace(/\bevolves\s+(?:from|rom)\s+[A-Za-z0-9'\-]+/gi, ' ');
  text = text.replace(/\bput\s+[A-Za-z0-9'\-]+\s+on\s+the\b/gi, ' ');
  text = text.replace(/\b[S5]TAGE\s*[0-9Il]?\b/gi, ' ');
  text = text.replace(/\bHP\s*\d{2,3}\b/gi, ' ');
  text = text.replace(/\b\d{2,3}\s*HP\b/gi, ' ');
  text = text.replace(/\b\d{2,4}\b/g, ' ');
  text = text.replace(/[^A-Za-z0-9'\-\s\u00e9\u00c9]/g, ' ');
  const tokens = [];
  for (const tok of text.split(/\s+/)) {
    const low = tok.toLowerCase().replace(/^[-']+|[-']+$/g, '');
    if (!low) continue;
    if (NAME_NOISE_WORDS.has(low)) continue;
    if (low.length === 1 && low !== 'v' && low !== 'x' && low !== 'n') continue;
    tokens.push(tok);
  }
  const cleaned = tokens.join(' ').trim();
  const alphaCount = (cleaned.match(/[A-Za-z]/g) || []).length;
  return alphaCount >= 3 ? cleaned : '';
}

function levenshtein(a, b) {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  let prev = new Uint16Array(n + 1);
  let curr = new Uint16Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      const del = prev[j] + 1;
      const ins = curr[j - 1] + 1;
      const sub = prev[j - 1] + cost;
      curr[j] = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

function fuzzRatio(a, b) {
  const total = a.length + b.length;
  if (total === 0) return 0;
  // Indel-like ratio matching RapidFuzz ratio scale closely
  const d = levenshtein(a, b);
  return Math.max(0, 1 - d / Math.max(a.length, b.length));
}

function fuzzPartialRatio(a, b) {
  const short = a.length <= b.length ? a : b;
  const long = a.length <= b.length ? b : a;
  if (!short.length) return 0;
  if (long.includes(short)) return 1.0;
  let best = 0;
  const sl = short.length;
  for (let i = 0; i <= long.length - sl; i++) {
    const r = fuzzRatio(short, long.slice(i, i + sl));
    if (r > best) best = r;
  }
  return best;
}

function fuzzTokenSetRatio(a, b) {
  const ta = new Set(a.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean));
  const tb = new Set(b.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean));
  if (!ta.size || !tb.size) return 0;
  const inter = [];
  const diffA = [];
  const diffB = [];
  for (const t of ta) (tb.has(t) ? inter : diffA).push(t);
  for (const t of tb) if (!ta.has(t)) diffB.push(t);
  inter.sort();
  diffA.sort();
  diffB.sort();
  const s0 = inter.join(' ');
  const s1 = inter.concat(diffA).join(' ').trim();
  const s2 = inter.concat(diffB).join(' ').trim();
  if (!s0) return fuzzRatio(s1, s2);
  return Math.max(fuzzRatio(s0, s1), fuzzRatio(s0, s2), fuzzRatio(s1, s2));
}

/**
 * Score similarity in [0, 1] between cleaned OCR name strip and catalog card name.
 * Mirrors ml/ocr.py score_ocr_name().
 */
export function scoreOcrName(cleanedOcrName, cardName) {
  if (!cleanedOcrName || cleanedOcrName.length < 2 || !cardName) return 0;
  const aSrc = String(cleanedOcrName).replace(/\u03b4/g, ' delta ');
  const bSrc = String(cardName).replace(/\u03b4/g, ' delta ');
  const a = normalizeAlnum(aSrc);
  const b = normalizeAlnum(bSrc);
  if (!a || !b || a.length < 2) return 0;
  if (a === b) return 1.0;

  const lenRatio = Math.min(a.length, b.length) / Math.max(a.length, b.length);
  const rFull = fuzzRatio(a, b);
  const rTokRaw = fuzzTokenSetRatio(aSrc, bSrc);
  const rTok = b.length > a.length + 2 ? rTokRaw * (0.58 + 0.42 * lenRatio) : rTokRaw * 0.96;
  let rPartAdj = rFull;
  if (b.length >= 4 && a.length >= 3) {
    const rPart = fuzzPartialRatio(a, b);
    rPartAdj = rPart * (0.64 + 0.36 * lenRatio);
  }
  return Math.max(rFull, rTok, rPartAdj);
}

/**
 * Score serial match in [0, 1] against a catalog card.
 * Mirrors ml/ocr.py score_ocr_serial() identically.
 */
export function scoreOcrSerial(parsedSerial, cardLocalId, cardSetId, cardSetOfficial) {
  const normSerial = parsedSerial?.normalizedSerial || '';
  const localPart = parsedSerial?.localPart || '';
  const promoHint = parsedSerial?.promoSetHint || null;
  const setTotal = parsedSerial?.setTotal ?? null;

  if (!normSerial || !localPart) return 0;

  const cLocalRaw = String(cardLocalId || '').trim().toUpperCase();
  const cLocalNz = stripLeadingZeros(cLocalRaw);
  const cSet = String(cardSetId || '').trim().toLowerCase();

  const qLocalRaw = localPart.trim().toUpperCase();
  const qLocalNz = stripLeadingZeros(qLocalRaw);
  const qNormNz = stripLeadingZeros(normSerial.split('/')[0]);

  if (promoHint) {
    const localMatch = cLocalRaw === qLocalRaw || cLocalNz === qLocalNz || cLocalNz === qNormNz;
    const setMatch = cSet === promoHint;
    if (localMatch && setMatch) return 1.0;
    if (localMatch) return 0.85;
    if (setMatch && Math.abs(cLocalNz.length - qLocalNz.length) <= 1) {
      if (fuzzRatio(cLocalNz, qLocalNz) >= 0.75) return 0.45;
    }
    return 0;
  }

  let localExact = cLocalRaw === qLocalRaw || cLocalNz === qLocalNz;
  if (!localExact && /^(TG|GG|RC|SV)/.test(qLocalRaw)) {
    const qDigits = qLocalRaw.replace(/[^0-9]/g, '').replace(/^0+/, '');
    const cDigits = cLocalRaw.replace(/[^0-9]/g, '').replace(/^0+/, '');
    if (qDigits && qDigits === cDigits && (cSet.includes('tg') || cSet.includes('gg') || /^(TG|GG|RC|SV)/.test(cLocalRaw))) {
      localExact = true;
    }
  }

  const hasOfficial = cardSetOfficial !== null && cardSetOfficial !== undefined;
  const totalExact = setTotal !== null && hasOfficial && Number(setTotal) === Number(cardSetOfficial);
  const totalConflict = setTotal !== null && hasOfficial && Number(setTotal) !== Number(cardSetOfficial);

  if (localExact && totalExact) return 1.0;
  if (localExact && !totalConflict) return 0.78;
  if (localExact && totalConflict) return 0.25;
  if (totalExact) {
    if (cLocalNz.length === qLocalNz.length) {
      let diffs = 0;
      for (let i = 0; i < cLocalNz.length; i++) if (cLocalNz[i] !== qLocalNz[i]) diffs++;
      if (diffs === 1) return 0.45;
    }
    if (
      Math.abs(cLocalNz.length - qLocalNz.length) === 1 &&
      (cLocalNz.endsWith(qLocalNz) || cLocalNz.startsWith(qLocalNz) || qLocalNz.endsWith(cLocalNz))
    ) {
      return 0.50;
    }
    return 0.12;
  }
  return 0;
}

// --- Lazy Tesseract.js WebWorker Runner ---

let _tesseractWorker = null;
let _tesseractPromise = null;
let _tesseractFailed = false;

async function getOcrWorker() {
  if (_tesseractFailed) return null;
  if (_tesseractWorker) return _tesseractWorker;
  if (_tesseractPromise) return _tesseractPromise;

  _tesseractPromise = (async () => {
    try {
      const mod = await import(/* @vite-ignore */ TESSERACT_CDN_URL);
      const createWorker = mod.createWorker || mod.default?.createWorker;
      if (!createWorker) throw new Error('Tesseract createWorker not found');
      const worker = await createWorker('eng', 1, { logger: () => {} });
      _tesseractWorker = worker;
      return worker;
    } catch (err) {
      console.warn('[ocr-parser] Tesseract.js unavailable (offline or blocked); skipping OCR:', err);
      _tesseractFailed = true;
      return null;
    }
  })();

  return _tesseractPromise;
}

export async function terminateOcrWorker() {
  if (_tesseractWorker) {
    try {
      await _tesseractWorker.terminate();
    } catch (_) {
      // ignore
    }
    _tesseractWorker = null;
    _tesseractPromise = null;
  }
}

const MIN_WORD_CONFIDENCE = 60;
const MIN_OVERALL_CONFIDENCE = 58;
const MIN_STRIP_SHARPNESS_BOTH = 18;
const MIN_STRIP_CONTRAST_BOTH = 22;
const MIN_SINGLE_STRIP_SHARPNESS = 14;
const MIN_SINGLE_STRIP_CONTRAST = 18;

function isGarbageOcrToken(token, allowSerialPunct = false) {
  const t = String(token || '').trim();
  if (!t) return true;
  if (allowSerialPunct && t === '/') return false;
  const alnumCount = (t.match(/[A-Za-z0-9\u00e9\u00c9]/g) || []).length;
  if (alnumCount === 0) return true;
  const allowedPattern = allowSerialPunct ? /[A-Za-z0-9/\-]/g : /[A-Za-z0-9'\-\u00e9\u00c9]/g;
  const allowedCount = (t.match(allowedPattern) || []).length;
  const noiseRatio = (t.length - allowedCount) / t.length;
  if (noiseRatio > (allowSerialPunct ? 0.35 : 0.40)) return true;
  return false;
}

/**
 * Extracts confident OCR text from a Tesseract.js recognition result.
 * Filters words by word.confidence >= 60 (or overall confidence >= 58 fallback)
 * and discards garbage punctuation-heavy tokens so noise never poisons ranking.
 */
export function extractConfidentOcrText(
  res,
  { minWordConf = MIN_WORD_CONFIDENCE, minOverallConf = MIN_OVERALL_CONFIDENCE, allowSerialPunct = false } = {},
) {
  const data = res?.data;
  if (!data) return '';

  if (Array.isArray(data.words) && data.words.length > 0) {
    const kept = [];
    for (const w of data.words) {
      const conf = Number(w?.confidence ?? -1);
      if (!Number.isFinite(conf) || conf < minWordConf) continue;
      const txt = String(w?.text || '').trim();
      if (!txt || isGarbageOcrToken(txt, allowSerialPunct)) continue;
      kept.push(txt);
    }
    return kept.join(' ').trim();
  }

  const overallConf = Number(data.confidence ?? 0);
  if (!Number.isFinite(overallConf) || overallConf < minOverallConf) {
    return '';
  }
  const raw = String(data.text || '').trim();
  if (!raw) return '';
  const kept = raw
    .split(/\s+/)
    .map((t) => t.trim())
    .filter((t) => t && !isGarbageOcrToken(t, allowSerialPunct));
  return kept.join(' ').trim();
}

/**
 * Measures canonical-scale (245x342) strip sharpness (Laplacian variance) and
 * robust 2%..98% contrast on a fractional box of a card crop canvas.
 */
function measureStripReadability(srcCanvas, box) {
  const canonW = 245;
  const canonH = 342;
  const x0 = Math.max(0, Math.round(box[0] * canonW));
  const y0 = Math.max(0, Math.round(box[1] * canonH));
  const x1 = Math.min(canonW, Math.max(x0 + 6, Math.round(box[2] * canonW)));
  const y1 = Math.min(canonH, Math.max(y0 + 6, Math.round(box[3] * canonH)));
  const cw = x1 - x0;
  const ch = y1 - y0;

  const tmp = document.createElement('canvas');
  tmp.width = cw;
  tmp.height = ch;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'medium';
  const sx0 = Math.max(0, Math.round(box[0] * srcCanvas.width));
  const sy0 = Math.max(0, Math.round(box[1] * srcCanvas.height));
  const sw = Math.max(4, Math.round((box[2] - box[0]) * srcCanvas.width));
  const sh = Math.max(4, Math.round((box[3] - box[1]) * srcCanvas.height));
  ctx.drawImage(srcCanvas, sx0, sy0, sw, sh, 0, 0, cw, ch);

  const d = ctx.getImageData(0, 0, cw, ch).data;
  const n = cw * ch;
  const gray = new Float32Array(n);
  const hist = new Uint32Array(256);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const l = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
    gray[i] = l;
    const bin = l < 0 ? 0 : (l > 255 ? 255 : Math.round(l));
    hist[bin]++;
  }

  const lowTarget = Math.floor(n * 0.02);
  const highTarget = Math.ceil(n * 0.98);
  let acc = 0;
  let p2 = 0;
  let p98 = 255;
  let foundLow = false;
  for (let b = 0; b < 256; b++) {
    acc += hist[b];
    if (!foundLow && acc >= lowTarget) {
      p2 = b;
      foundLow = true;
    }
    if (acc >= highTarget) {
      p98 = b;
      break;
    }
  }

  let lapSum = 0;
  let lapSqSum = 0;
  let cnt = 0;
  for (let y = 1; y < ch - 1; y++) {
    const row = y * cw;
    for (let x = 1; x < cw - 1; x++) {
      const idx = row + x;
      const lap = -4 * gray[idx] + gray[idx - 1] + gray[idx + 1] + gray[idx - cw] + gray[idx + cw];
      lapSum += lap;
      lapSqSum += lap * lap;
      cnt++;
    }
  }
  const mean = cnt > 0 ? lapSum / cnt : 0;
  const sharpness = cnt > 0 ? Math.max(0, lapSqSum / cnt - mean * mean) : 0;
  return { sharpness, contrast: Math.max(0, p98 - p2) };
}

function makeEnhancedStripCanvas(srcCanvas, box, scale, invert) {
  const sw = srcCanvas.width;
  const sh = srcCanvas.height;
  const x0 = Math.max(0, Math.round(box[0] * sw));
  const y0 = Math.max(0, Math.round(box[1] * sh));
  const x1 = Math.min(sw, Math.max(x0 + 4, Math.round(box[2] * sw)));
  const y1 = Math.min(sh, Math.max(y0 + 4, Math.round(box[3] * sh)));
  const cw = x1 - x0;
  const ch = y1 - y0;

  const pad = 10;
  const innerW = cw * scale;
  const innerH = ch * scale;
  const outW = innerW + pad * 2;
  const outH = innerH + pad * 2;
  const canvas = document.createElement('canvas');
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, outW, outH);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(srcCanvas, x0, y0, cw, ch, pad, pad, innerW, innerH);

  // Convert to grayscale + robust 2%..98% percentile stretch + gentle 3x3 unsharp mask
  const imgData = ctx.getImageData(pad, pad, innerW, innerH);
  const d = imgData.data;
  const n = innerW * innerH;
  const lumas = new Uint8Array(n);
  const hist = new Uint32Array(256);
  let minL = 255;
  let maxL = 0;

  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const l = Math.max(0, Math.min(255, Math.round(0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2])));
    lumas[i] = l;
    hist[l]++;
    if (l < minL) minL = l;
    if (l > maxL) maxL = l;
  }

  const lowTarget = Math.floor(n * 0.02);
  const highTarget = Math.ceil(n * 0.98);
  let acc = 0;
  let p2 = minL;
  let p98 = maxL;
  let foundLow = false;
  for (let b = 0; b < 256; b++) {
    acc += hist[b];
    if (!foundLow && acc >= lowTarget) {
      p2 = b;
      foundLow = true;
    }
    if (acc >= highTarget) {
      p98 = b;
      break;
    }
  }

  const low = p98 > p2 ? p2 : minL;
  const span = Math.max(1, (p98 > p2 ? p98 : maxL) - low);
  const stretched = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = ((lumas[i] - low) * 255) / span;
    if (v < 0) v = 0;
    else if (v > 255) v = 255;
    v = (v - 128) * 1.35 + 128;
    stretched[i] = v < 0 ? 0 : (v > 255 ? 255 : v);
  }

  // Gentle 3x3 unsharp mask (Gaussian [1,2,1;2,4,2;1,2,1]/16, amount = 0.65)
  const unsharpAmount = 0.65;
  for (let y = 0; y < innerH; y++) {
    const ym = (y > 0 ? y - 1 : 0) * innerW;
    const yc = y * innerW;
    const yp = (y + 1 < innerH ? y + 1 : innerH - 1) * innerW;
    for (let x = 0; x < innerW; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < innerW ? x + 1 : innerW - 1;
      const center = stretched[yc + x];
      const blur =
        (stretched[ym + xm] + 2 * stretched[ym + x] + stretched[ym + xp] +
          2 * stretched[yc + xm] + 4 * center + 2 * stretched[yc + xp] +
          stretched[yp + xm] + 2 * stretched[yp + x] + stretched[yp + xp]) *
        0.0625;
      let v = Math.round(center + unsharpAmount * (center - blur));
      if (v < 0) v = 0;
      else if (v > 255) v = 255;
      if (invert) v = 255 - v;
      const p = (yc + x) * 4;
      d[p] = v;
      d[p + 1] = v;
      d[p + 2] = v;
      d[p + 3] = 255;
    }
  }
  ctx.putImageData(imgData, pad, pad);
  return canvas;
}

/**
 * Run targeted zone OCR (Name Strip + Serial Strip corners) on a canonical ~245x342 canvas.
 * Skips immediately if opts.isBlurry is true or strips are too blurry/low-contrast for legible text.
 * @param {HTMLCanvasElement} cropCanvas
 * @param {{ isBlurry?: boolean }} [opts]
 * @returns {Promise<{ rawName: string, cleanedName: string, rawSerial: string, normalizedSerial: string, localPart: string, promoSetHint: string|null, setTotal: number|null, skippedLowSharpness: boolean }>}
 */
export async function runCardOcr(cropCanvas, opts = {}) {
  const empty = {
    rawName: '',
    cleanedName: '',
    rawSerial: '',
    normalizedSerial: '',
    localPart: '',
    promoSetHint: null,
    setTotal: null,
    skippedLowSharpness: false,
  };

  if (opts?.isBlurry) {
    return { ...empty, skippedLowSharpness: true };
  }

  const ocrSrc = cropCanvas?._ocrCanvas || cropCanvas;
  if (!ocrSrc || !ocrSrc.width || !ocrSrc.height) {
    return empty;
  }

  // Fast readability check before spinning up Tesseract.js so blurry crops never yield garbage OCR
  const nameRead = measureStripReadability(ocrSrc, [0.04, 0.02, 0.80, 0.15]);
  const serialRead = measureStripReadability(ocrSrc, [0.02, 0.86, 0.98, 0.99]);
  const bothTooBlurry =
    nameRead.sharpness < MIN_STRIP_SHARPNESS_BOTH &&
    serialRead.sharpness < MIN_STRIP_SHARPNESS_BOTH;
  const bothTooFlat =
    nameRead.contrast < MIN_STRIP_CONTRAST_BOTH &&
    serialRead.contrast < MIN_STRIP_CONTRAST_BOTH;
  if (bothTooBlurry || bothTooFlat) {
    return { ...empty, skippedLowSharpness: true };
  }

  const worker = await getOcrWorker();
  if (!worker) return empty;

  try {
    const nameScale = ocrSrc.width >= 450 ? 2 : 3;
    const serialScale = ocrSrc.width >= 450 ? 2 : 3;

    // 1. Name Strip (x: 0.04..0.80, y: 0.02..0.15)
    let bestRawName = '';
    let bestCleanName = '';
    let bestAlpha = 0;
    const canReadName =
      nameRead.sharpness >= MIN_SINGLE_STRIP_SHARPNESS &&
      nameRead.contrast >= MIN_SINGLE_STRIP_CONTRAST;

    if (canReadName) {
      for (const invert of [false, true]) {
        const strip = makeEnhancedStripCanvas(ocrSrc, [0.04, 0.02, 0.80, 0.15], nameScale, invert);
        const res = await worker.recognize(strip);
        const txt = extractConfidentOcrText(res, {
          minWordConf: MIN_WORD_CONFIDENCE,
          minOverallConf: MIN_OVERALL_CONFIDENCE,
          allowSerialPunct: false,
        });
        if (!txt) continue;
        const cl = cleanOcrName(txt);
        const alphaCount = (cl.match(/[A-Za-z]/g) || []).length;
        if (alphaCount > bestAlpha) {
          bestAlpha = alphaCount;
          bestRawName = txt;
          bestCleanName = cl;
        }
        if (bestAlpha >= 5) break;
      }
    }

    // 2. Serial Strips (tight bottom corners first to avoid flavor text, then wider & full)
    const serialZones = [
      [0.02, 0.90, 0.44, 0.99],
      [0.60, 0.90, 0.98, 0.99],
      [0.02, 0.86, 0.48, 0.99],
      [0.52, 0.86, 0.98, 0.99],
      [0.02, 0.86, 0.98, 0.99],
    ];
    let bestParsed = parseSerialText('');
    const rawSerials = [];
    const canReadSerial =
      serialRead.sharpness >= MIN_SINGLE_STRIP_SHARPNESS &&
      serialRead.contrast >= MIN_SINGLE_STRIP_CONTRAST;

    if (canReadSerial) {
      for (const zone of serialZones) {
        for (const invert of [false, true]) {
          const strip = makeEnhancedStripCanvas(ocrSrc, zone, serialScale, invert);
          const res = await worker.recognize(strip);
          const txt = extractConfidentOcrText(res, {
            minWordConf: MIN_WORD_CONFIDENCE,
            minOverallConf: MIN_OVERALL_CONFIDENCE,
            allowSerialPunct: true,
          });
          if (!txt) continue;
          rawSerials.push(txt);
          const parsed = parseSerialText(txt);
          if (parsed.normalizedSerial) {
            const curTier = parsed.setTotal !== null || parsed.promoSetHint ? 2 : 1;
            const bestTier = bestParsed.setTotal !== null || bestParsed.promoSetHint ? 2 : (bestParsed.normalizedSerial ? 1 : 0);
            if (curTier > bestTier || (curTier === bestTier && parsed.normalizedSerial.length > bestParsed.normalizedSerial.length)) {
              bestParsed = parsed;
            }
            if (curTier >= 2) break;
          }
        }
        if (bestParsed.setTotal !== null || bestParsed.promoSetHint) break;
      }
    }

    const rawSerialOut = bestParsed.rawSerial || rawSerials.filter((v, i, a) => a.indexOf(v) === i).join(' | ').slice(0, 60);
    return {
      rawName: bestRawName,
      cleanedName: bestCleanName,
      rawSerial: rawSerialOut,
      normalizedSerial: bestParsed.normalizedSerial,
      localPart: bestParsed.localPart,
      promoSetHint: bestParsed.promoSetHint,
      setTotal: bestParsed.setTotal,
      skippedLowSharpness: false,
    };
  } catch (err) {
    console.warn('[ocr-parser] OCR pass failed:', err);
    return empty;
  }
}
