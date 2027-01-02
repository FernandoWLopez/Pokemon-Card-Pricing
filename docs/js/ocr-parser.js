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
const GALLERY_SOLO_RE = /\b(?!SVI\b)(TG|GG|RC|SV)\s*([0-9OoIl|SB]{1,3})\b/i;
const MODERN_CODE_AFTER_RE = /\b(\d{1,3})\s*[^A-Za-z0-9]{0,5}\s*(?:[a-z]\s+)?(SVI|PAL|OBF|MEW|PAR|PAF|TEF|TWM|SFA|SCR|SSP|PRE|JTG|DRI|BLK|WHT|MEG|PFL|ASC)(?:\s*EN)?\b/i;
const MODERN_CODE_BEFORE_RE = /\b(SVI|PAL|OBF|MEW|PAR|PAF|TEF|TWM|SFA|SCR|SSP|PRE|JTG|DRI|BLK|WHT|MEG|PFL|ASC)(?:\s*EN)?\s*[-#]?\s*(\d{1,3})\b/i;

// Pre-compiled module-scope regexes (zero per-call compilation in hot parsing/scoring loops)
const NON_ALNUM_RE = /[^a-z0-9]/g;
const NEWLINES_RE = /[\r\n]+/g;
const WHITESPACE_RE = /\s+/g;
const YEAR_RE = /\b(?:199[5-9]|20[0-3][0-9])\b/g;
const ORPHAN_DENOM_RE = /[/\\]\s*(?:TG|GG|RC|SV|SH|SL|H|BW|XY|SM|SWSH|SVP)?\s*[0-9OoIl|SB]{1,4}\b/gi;
const FRAC_TICK_FIX_RE = /(\/\s*)['`!]([0-9]{2}\b)/g;
const LEADING_NON_ALNUM_RE = /^[^A-Za-z0-9]+/;
const EVOLVES_FROM_RE = /\bevolves\s+(?:from|rom)\s+[A-Za-z0-9'\-]+/gi;
const PUT_ON_THE_RE = /\bput\s+[A-Za-z0-9'\-]+\s+on\s+the\b/gi;
const STAGE_LABEL_RE = /\b[S5]TAGE\s*[0-9Il]?\b/gi;
const HP_PREFIX_RE = /\bHP\s*\d{2,3}\b/gi;
const HP_SUFFIX_RE = /\b\d{2,3}\s*HP\b/gi;
const STANDALONE_NUM_RE = /\b\d{2,4}\b/g;
const CLEAN_NAME_CHAR_RE = /[^A-Za-z0-9'\-\s\u00e9\u00c9]/g;
const EDGE_DASH_APOS_RE = /^[-']+|[-']+$/g;
const TOKEN_SEP_RE = /[^a-z0-9\s]/g;
const DELTA_RE = /\u03b4/g;
const GALLERY_PREFIX_RE = /^(?:TG|GG|RC|SV)/;
const NON_DIGIT_RE = /[^0-9]/g;
const LEADING_ZEROS_RE = /^0+/;

const NAME_STRIP_BOX = [0.04, 0.02, 0.80, 0.15];
const SERIAL_FULL_BOX = [0.02, 0.86, 0.98, 0.99];
const SERIAL_ZONES = [
  [0.02, 0.93, 0.36, 0.995],
  [0.64, 0.93, 0.98, 0.995],
  [0.02, 0.90, 0.44, 0.99],
  [0.60, 0.90, 0.98, 0.99],
  [0.02, 0.86, 0.48, 0.99],
  [0.52, 0.86, 0.98, 0.99],
  SERIAL_FULL_BOX,
];

// Reusable scratch buffers for Levenshtein DP (eliminates per-call Uint16Array allocations)
let _levPrev = new Uint16Array(64);
let _levCurr = new Uint16Array(64);

// Single-entry query caches for tight catalog scoring loops (same OCR query vs thousands of cards)
let _cachedNameRaw = null;
let _cachedNameSrc = '';
let _cachedNameNorm = '';
let _cachedNameTokens = null;

let _cachedSerialNorm = null;
let _cachedSerialLocal = null;
let _cachedSerialPromo = null;
let _cachedSerialTotal = null;
let _cachedSerialMeta = null;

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

const MODERN_SET_CODE_MAP = Object.freeze({
  SVI: 'sv01',
  PAL: 'sv02',
  OBF: 'sv03',
  MEW: 'sv03.5',
  PAR: 'sv04',
  PAF: 'sv04.5',
  TEF: 'sv05',
  TWM: 'sv06',
  SFA: 'sv06.5',
  SCR: 'sv07',
  SSP: 'sv08',
  PRE: 'sv08.5',
  JTG: 'sv09',
  DRI: 'sv10',
  BLK: 'sv10.5b',
  WHT: 'sv10.5w',
  MEG: 'me01',
  PFL: 'me02',
  ASC: 'me02.5',
  MEP: 'mep',
});

function fixDigits(str) {
  let out = '';
  for (let i = 0; i < str.length; i++) {
    const ch = DIGIT_MAP[str[i]] ?? str[i];
    if (ch >= '0' && ch <= '9') out += ch;
  }
  return out;
}

function countAsciiLetters(str) {
  let count = 0;
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    if ((c >= 65 && c <= 90) || (c >= 97 && c <= 122)) count++;
  }
  return count;
}

export function normalizeAlnum(s) {
  if (!s) return '';
  const str = typeof s === 'string' ? s : String(s);
  const len = str.length;
  let out = '';
  let cleanStart = 0;
  for (let i = 0; i < len; i++) {
    const c = str.charCodeAt(i);
    if ((c >= 97 && c <= 122) || (c >= 48 && c <= 57)) continue;
    if (c >= 128) {
      return str.toLowerCase().replace(NON_ALNUM_RE, '');
    }
    if (i > cleanStart) out += str.slice(cleanStart, i);
    if (c >= 65 && c <= 90) {
      out += String.fromCharCode(c + 32);
    }
    cleanStart = i + 1;
  }
  if (cleanStart === 0) return str;
  if (cleanStart < len) out += str.slice(cleanStart);
  return out;
}

export function stripLeadingZeros(s) {
  if (!s) return '';
  const trimmed = (typeof s === 'string' ? s : String(s)).trim();
  const len = trimmed.length;
  if (len === 0) return '';

  let i = 0;
  let hasLowerAlpha = false;
  while (i < len) {
    const c = trimmed.charCodeAt(i);
    if (c >= 65 && c <= 90) {
      i++;
    } else if (c >= 97 && c <= 122) {
      hasLowerAlpha = true;
      i++;
    } else {
      break;
    }
  }

  const alphaEnd = i;
  if (alphaEnd < len) {
    let allDigits = true;
    for (let j = alphaEnd; j < len; j++) {
      const c = trimmed.charCodeAt(j);
      if (c < 48 || c > 57) {
        allDigits = false;
        break;
      }
    }
    if (allDigits) {
      let digitStart = alphaEnd;
      while (digitStart < len - 1 && trimmed.charCodeAt(digitStart) === 48) {
        digitStart++;
      }
      if (!hasLowerAlpha && digitStart === alphaEnd) {
        return trimmed;
      }
      const prefix = alphaEnd > 0
        ? (hasLowerAlpha ? trimmed.slice(0, alphaEnd).toUpperCase() : trimmed.slice(0, alphaEnd))
        : '';
      return prefix + trimmed.slice(digitStart);
    }
  }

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

  const cleaned = text.replace(NEWLINES_RE, ' ').replace(WHITESPACE_RE, ' ').trim();
  let cleanedNoYears = cleaned.replace(YEAR_RE, ' ');
  for (let i = 0; i < PROMO_PREFIX_FIXES.length; i++) {
    const fix = PROMO_PREFIX_FIXES[i];
    cleanedNoYears = cleanedNoYears.replace(fix[0], fix[1]);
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
  const cleanedNoDenom = cleanedNoYears.replace(ORPHAN_DENOM_RE, ' ');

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
  const cleanedFrac = cleanedNoYears.replace(FRAC_TICK_FIX_RE, '$11$2');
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
          rawMatch: mStd[0].replace(LEADING_NON_ALNUM_RE, '').trim(),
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
    const numI = numS ? parseInt(numS, 10) : 0;
    if (numI >= 1 && numI <= 200) {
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

  // 5. Modern SV/ME 3-letter set-code fallback (e.g. "176 | m PREEN" -> 176, PRE -> sv08.5)
  const mModAfter = cleanedNoDenom.match(MODERN_CODE_AFTER_RE);
  if (mModAfter) {
    const numS = mModAfter[1];
    const code = mModAfter[2].toUpperCase();
    const numI = parseInt(numS, 10);
    if (numI >= 1 && numI <= 350 && Object.prototype.hasOwnProperty.call(MODERN_SET_CODE_MAP, code)) {
      return {
        rawSerial: mModAfter[0].trim(),
        normalizedSerial: `${code}${numS}`,
        localPart: numS,
        promoSetHint: MODERN_SET_CODE_MAP[code],
        setTotal: null,
      };
    }
  }

  const mModBefore = cleanedNoDenom.match(MODERN_CODE_BEFORE_RE);
  if (mModBefore) {
    const code = mModBefore[1].toUpperCase();
    const numS = mModBefore[2];
    const numI = parseInt(numS, 10);
    if (numI >= 1 && numI <= 350 && Object.prototype.hasOwnProperty.call(MODERN_SET_CODE_MAP, code)) {
      return {
        rawSerial: mModBefore[0].trim(),
        normalizedSerial: `${code}${numS}`,
        localPart: numS,
        promoSetHint: MODERN_SET_CODE_MAP[code],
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
  let text = String(rawName).replace(NEWLINES_RE, ' ');
  // Strip "Evolves from <PrevEvo>" and "Put <Name> on the" so pre-evolution names never hijack card name
  text = text.replace(EVOLVES_FROM_RE, ' ');
  text = text.replace(PUT_ON_THE_RE, ' ');
  text = text.replace(STAGE_LABEL_RE, ' ');
  text = text.replace(HP_PREFIX_RE, ' ');
  text = text.replace(HP_SUFFIX_RE, ' ');
  text = text.replace(STANDALONE_NUM_RE, ' ');
  text = text.replace(CLEAN_NAME_CHAR_RE, ' ');
  const rawTokens = text.split(WHITESPACE_RE);
  const tokens = [];
  for (let i = 0; i < rawTokens.length; i++) {
    const tok = rawTokens[i];
    if (!tok) continue;
    const low = tok.toLowerCase().replace(EDGE_DASH_APOS_RE, '');
    if (!low) continue;
    if (NAME_NOISE_WORDS.has(low)) continue;
    if (low.length === 1 && low !== 'v' && low !== 'x' && low !== 'n') continue;
    tokens.push(tok);
  }
  const cleaned = tokens.join(' ').trim();
  return countAsciiLetters(cleaned) >= 3 ? cleaned : '';
}

function ensureLevBuffers(need) {
  if (_levPrev.length < need) {
    const cap = Math.max(need, _levPrev.length * 2);
    _levPrev = new Uint16Array(cap);
    _levCurr = new Uint16Array(cap);
  }
}

function levenshtein(a, b) {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  if (a === b) return 0;
  ensureLevBuffers(n + 1);
  let prev = _levPrev;
  let curr = _levCurr;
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

function levenshteinWindow(short, long, offset, sl) {
  ensureLevBuffers(sl + 1);
  let prev = _levPrev;
  let curr = _levCurr;
  for (let j = 0; j <= sl; j++) prev[j] = j;
  for (let i = 1; i <= sl; i++) {
    curr[0] = i;
    const ca = short.charCodeAt(i - 1);
    for (let j = 1; j <= sl; j++) {
      const cost = ca === long.charCodeAt(offset + j - 1) ? 0 : 1;
      const del = prev[j] + 1;
      const ins = curr[j - 1] + 1;
      const sub = prev[j - 1] + cost;
      curr[j] = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[sl];
}

function fuzzRatio(a, b) {
  const total = a.length + b.length;
  if (total === 0) return 0;
  // Indel-like ratio matching RapidFuzz ratio scale closely
  const d = levenshtein(a, b);
  return Math.max(0, 1 - d / (a.length >= b.length ? a.length : b.length));
}

function fuzzPartialRatio(a, b) {
  const short = a.length <= b.length ? a : b;
  const long = a.length <= b.length ? b : a;
  const sl = short.length;
  if (sl === 0) return 0;
  if (long.includes(short)) return 1.0;
  let best = 0;
  const limit = long.length - sl;
  for (let i = 0; i <= limit; i++) {
    const d = levenshteinWindow(short, long, i, sl);
    const r = 1 - d / sl;
    if (r > best) best = r;
  }
  return best > 0 ? best : 0;
}

function tokenizeAlnumSet(str) {
  const set = new Set();
  const len = str.length;
  let tok = '';
  let tokStart = -1;
  for (let i = 0; i < len; i++) {
    const c = str.charCodeAt(i);
    if ((c >= 97 && c <= 122) || (c >= 48 && c <= 57)) {
      if (tokStart === -1) tokStart = i;
    } else if (c >= 65 && c <= 90) {
      if (tokStart !== -1 && i > tokStart) tok += str.slice(tokStart, i);
      tok += String.fromCharCode(c + 32);
      tokStart = i + 1;
    } else if (c >= 128) {
      // Non-ASCII fallback guarantees 100% Unicode parity with regex tokenization
      const parts = str.toLowerCase().replace(TOKEN_SEP_RE, ' ').split(WHITESPACE_RE);
      const fallbackSet = new Set();
      for (let j = 0; j < parts.length; j++) {
        if (parts[j]) fallbackSet.add(parts[j]);
      }
      return fallbackSet;
    } else {
      if (tokStart !== -1) {
        if (i > tokStart) tok += str.slice(tokStart, i);
        if (tok) set.add(tok);
        tok = '';
        tokStart = -1;
      }
    }
  }
  if (tokStart !== -1) {
    if (len > tokStart) tok += str.slice(tokStart);
    if (tok) set.add(tok);
  }
  return set;
}

function fuzzTokenSetRatioFromSets(ta, tb) {
  if (!ta.size || !tb.size) return 0;
  const inter = [];
  const diffA = [];
  const diffB = [];
  for (const t of ta) (tb.has(t) ? inter : diffA).push(t);
  for (const t of tb) if (!ta.has(t)) diffB.push(t);
  if (inter.length > 0 && (diffA.length === 0 || diffB.length === 0)) {
    return 1.0;
  }
  inter.sort();
  diffA.sort();
  diffB.sort();
  if (inter.length === 0) {
    return fuzzRatio(diffA.join(' '), diffB.join(' '));
  }
  const s0 = inter.join(' ');
  const s1 = `${s0} ${diffA.join(' ')}`;
  const s2 = `${s0} ${diffB.join(' ')}`;
  return Math.max(fuzzRatio(s0, s1), fuzzRatio(s0, s2), fuzzRatio(s1, s2));
}

/**
 * Score similarity in [0, 1] between cleaned OCR name strip and catalog card name.
 * Mirrors ml/ocr.py score_ocr_name().
 */
export function scoreOcrName(cleanedOcrName, cardName) {
  if (!cleanedOcrName || cleanedOcrName.length < 2 || !cardName) return 0;
  let aSrc;
  let a;
  let ta;
  if (cleanedOcrName === _cachedNameRaw) {
    aSrc = _cachedNameSrc;
    a = _cachedNameNorm;
    ta = _cachedNameTokens;
  } else {
    const rawStr = typeof cleanedOcrName === 'string' ? cleanedOcrName : String(cleanedOcrName);
    aSrc = rawStr.indexOf('\u03b4') !== -1 ? rawStr.replace(DELTA_RE, ' delta ') : rawStr;
    a = normalizeAlnum(aSrc);
    ta = null;
    _cachedNameRaw = cleanedOcrName;
    _cachedNameSrc = aSrc;
    _cachedNameNorm = a;
    _cachedNameTokens = null;
  }

  const bRaw = typeof cardName === 'string' ? cardName : String(cardName);
  const bSrc = bRaw.indexOf('\u03b4') !== -1 ? bRaw.replace(DELTA_RE, ' delta ') : bRaw;
  const b = normalizeAlnum(bSrc);
  if (!a || !b || a.length < 2) return 0;
  if (a === b) return 1.0;

  if (!ta) {
    ta = tokenizeAlnumSet(aSrc);
    _cachedNameTokens = ta;
  }
  const tb = tokenizeAlnumSet(bSrc);

  const aLen = a.length;
  const bLen = b.length;
  const lenRatio = (aLen < bLen ? aLen : bLen) / (aLen > bLen ? aLen : bLen);
  const rFull = fuzzRatio(a, b);
  const rTokRaw = fuzzTokenSetRatioFromSets(ta, tb);
  const rTok = bLen > aLen + 2 ? rTokRaw * (0.58 + 0.42 * lenRatio) : rTokRaw * 0.96;
  let rPartAdj = rFull;
  if (bLen >= 4 && aLen >= 3) {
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
  if (!normSerial || !localPart) return 0;

  const promoHint = parsedSerial?.promoSetHint || null;
  const setTotal = parsedSerial?.setTotal ?? null;

  let qMeta;
  if (
    _cachedSerialMeta &&
    _cachedSerialNorm === normSerial &&
    _cachedSerialLocal === localPart &&
    _cachedSerialPromo === promoHint &&
    _cachedSerialTotal === setTotal
  ) {
    qMeta = _cachedSerialMeta;
  } else {
    const qLocalRaw = localPart.trim().toUpperCase();
    const qLocalNz = stripLeadingZeros(qLocalRaw);
    const slashIdx = normSerial.indexOf('/');
    const normLeft = slashIdx === -1 ? normSerial : normSerial.slice(0, slashIdx);
    const qNormNz = stripLeadingZeros(normLeft);
    const qIsGallery = GALLERY_PREFIX_RE.test(qLocalRaw);
    const qDigits = qIsGallery ? qLocalRaw.replace(NON_DIGIT_RE, '').replace(LEADING_ZEROS_RE, '') : '';
    qMeta = { qLocalRaw, qLocalNz, qNormNz, qIsGallery, qDigits };
    _cachedSerialNorm = normSerial;
    _cachedSerialLocal = localPart;
    _cachedSerialPromo = promoHint;
    _cachedSerialTotal = setTotal;
    _cachedSerialMeta = qMeta;
  }

  const cLocalRaw = String(cardLocalId || '').trim().toUpperCase();
  const cLocalNz = stripLeadingZeros(cLocalRaw);

  if (promoHint) {
    const cSet = String(cardSetId || '').trim().toLowerCase();
    const localMatch = cLocalRaw === qMeta.qLocalRaw || cLocalNz === qMeta.qLocalNz || cLocalNz === qMeta.qNormNz;
    const setMatch = cSet === promoHint;
    if (localMatch && setMatch) return 1.0;
    if (localMatch) return 0.85;
    if (setMatch && Math.abs(cLocalNz.length - qMeta.qLocalNz.length) <= 1) {
      if (fuzzRatio(cLocalNz, qMeta.qLocalNz) >= 0.75) return 0.45;
    }
    return 0;
  }

  let localExact = cLocalRaw === qMeta.qLocalRaw || cLocalNz === qMeta.qLocalNz;
  if (!localExact && qMeta.qIsGallery && qMeta.qDigits) {
    const cDigits = cLocalRaw.replace(NON_DIGIT_RE, '').replace(LEADING_ZEROS_RE, '');
    if (qMeta.qDigits === cDigits) {
      const cSet = String(cardSetId || '').trim().toLowerCase();
      if (cSet.includes('tg') || cSet.includes('gg') || GALLERY_PREFIX_RE.test(cLocalRaw)) {
        localExact = true;
      }
    }
  }

  const hasOfficial = cardSetOfficial !== null && cardSetOfficial !== undefined;
  const totalExact = setTotal !== null && hasOfficial && Number(setTotal) === Number(cardSetOfficial);
  const totalConflict = setTotal !== null && hasOfficial && Number(setTotal) !== Number(cardSetOfficial);

  if (localExact && totalExact) return 1.0;
  if (localExact && !totalConflict) return 0.78;
  if (localExact && totalConflict) return 0.25;
  if (totalExact) {
    const qLocalNz = qMeta.qLocalNz;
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

export const OCR_IDLE_TIMEOUT_MS = 45000;

let _tesseractWorker = null;
let _tesseractPromise = null;
let _tesseractFailed = false;
let _ocrIdleTimer = null;
let _ocrLifecycleWired = false;
let _readabilityCanvas = null;
let _readabilityCtx = null;
let _readabilityGray = null;
const _readabilityHist = new Uint32Array(256);

function wireOcrLifecycleOnce() {
  if (_ocrLifecycleWired || typeof document === 'undefined') return;
  _ocrLifecycleWired = true;
  try {
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) terminateOcrWorker();
    });
  } catch {
    // ignore
  }
  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('pagehide', () => {
      terminateOcrWorker();
    });
  }
}

export function scheduleOcrIdleTerminate() {
  if (_ocrIdleTimer !== null) {
    clearTimeout(_ocrIdleTimer);
    _ocrIdleTimer = null;
  }
  if (!_tesseractWorker) return;
  _ocrIdleTimer = setTimeout(() => {
    _ocrIdleTimer = null;
    terminateOcrWorker();
  }, OCR_IDLE_TIMEOUT_MS);
  if (typeof _ocrIdleTimer === 'object' && typeof _ocrIdleTimer.unref === 'function') {
    _ocrIdleTimer.unref();
  }
}

async function getOcrWorker() {
  if (_tesseractFailed) return null;
  if (_tesseractWorker) return _tesseractWorker;
  if (_tesseractPromise) return _tesseractPromise;

  wireOcrLifecycleOnce();
  _tesseractPromise = (async () => {
    try {
      const mod = await import(/* @vite-ignore */ TESSERACT_CDN_URL);
      const createWorker = mod.createWorker || mod.default?.createWorker;
      if (!createWorker) throw new Error('Tesseract createWorker not found');
      const worker = await createWorker('eng', 1, { logger: () => {} });
      _tesseractWorker = worker;
      scheduleOcrIdleTerminate();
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
  if (_ocrIdleTimer !== null) {
    clearTimeout(_ocrIdleTimer);
    _ocrIdleTimer = null;
  }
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
  const len = t.length;
  if (len === 0) return true;
  if (allowSerialPunct && t === '/') return false;
  let alnumCount = 0;
  let allowedCount = 0;
  for (let i = 0; i < len; i++) {
    const c = t.charCodeAt(i);
    const isAsciiAlnum = (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || (c >= 48 && c <= 57);
    const isAccentE = c === 233 || c === 201;
    if (isAsciiAlnum || isAccentE) alnumCount++;
    if (allowSerialPunct) {
      if (isAsciiAlnum || c === 47 || c === 45) allowedCount++;
    } else {
      if (isAsciiAlnum || isAccentE || c === 39 || c === 45) allowedCount++;
    }
  }
  if (alnumCount === 0) return true;
  const noiseRatio = (len - allowedCount) / len;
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
    for (let i = 0; i < data.words.length; i++) {
      const w = data.words[i];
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
  const parts = raw.split(WHITESPACE_RE);
  const kept = [];
  for (let i = 0; i < parts.length; i++) {
    const t = parts[i];
    if (t && !isGarbageOcrToken(t, allowSerialPunct)) kept.push(t);
  }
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

  if (!_readabilityCanvas) {
    _readabilityCanvas = document.createElement('canvas');
    _readabilityCanvas.width = cw;
    _readabilityCanvas.height = ch;
    _readabilityCtx = _readabilityCanvas.getContext('2d', { willReadFrequently: true });
  } else if (_readabilityCanvas.width !== cw || _readabilityCanvas.height !== ch) {
    _readabilityCanvas.width = cw;
    _readabilityCanvas.height = ch;
  } else {
    _readabilityCtx.clearRect(0, 0, cw, ch);
  }
  const ctx = _readabilityCtx;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'medium';
  const sx0 = Math.max(0, Math.round(box[0] * srcCanvas.width));
  const sy0 = Math.max(0, Math.round(box[1] * srcCanvas.height));
  const sw = Math.max(4, Math.round((box[2] - box[0]) * srcCanvas.width));
  const sh = Math.max(4, Math.round((box[3] - box[1]) * srcCanvas.height));
  ctx.drawImage(srcCanvas, sx0, sy0, sw, sh, 0, 0, cw, ch);

  const d = ctx.getImageData(0, 0, cw, ch).data;
  const n = cw * ch;
  if (!_readabilityGray || _readabilityGray.length < n) {
    _readabilityGray = new Float32Array(n);
  }
  const gray = _readabilityGray;
  const hist = _readabilityHist;
  hist.fill(0);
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
  const nameRead = measureStripReadability(ocrSrc, NAME_STRIP_BOX);
  const serialRead = measureStripReadability(ocrSrc, SERIAL_FULL_BOX);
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
      for (let invIdx = 0; invIdx < 2; invIdx++) {
        const strip = makeEnhancedStripCanvas(ocrSrc, NAME_STRIP_BOX, nameScale, invIdx === 1);
        let res;
        try {
          res = await worker.recognize(strip);
        } finally {
          strip.width = 0;
          strip.height = 0;
        }
        const txt = extractConfidentOcrText(res, {
          minWordConf: MIN_WORD_CONFIDENCE,
          minOverallConf: MIN_OVERALL_CONFIDENCE,
          allowSerialPunct: false,
        });
        if (!txt) continue;
        const cl = cleanOcrName(txt);
        const alphaCount = countAsciiLetters(cl);
        if (alphaCount > bestAlpha) {
          bestAlpha = alphaCount;
          bestRawName = txt;
          bestCleanName = cl;
        }
        if (bestAlpha >= 5) break;
      }
    }

    // 2. Serial Strips (tight bottom corners first to avoid flavor text, then wider & full)
    let bestParsed = parseSerialText('');
    const rawSerials = [];
    const seenRawSerials = new Set();
    const canReadSerial =
      serialRead.sharpness >= MIN_SINGLE_STRIP_SHARPNESS &&
      serialRead.contrast >= MIN_SINGLE_STRIP_CONTRAST;

    if (canReadSerial) {
      for (let z = 0; z < SERIAL_ZONES.length; z++) {
        const zone = SERIAL_ZONES[z];
        for (let invIdx = 0; invIdx < 2; invIdx++) {
          const strip = makeEnhancedStripCanvas(ocrSrc, zone, serialScale, invIdx === 1);
          let res;
          try {
            res = await worker.recognize(strip);
          } finally {
            strip.width = 0;
            strip.height = 0;
          }
          const txt = extractConfidentOcrText(res, {
            minWordConf: MIN_WORD_CONFIDENCE,
            minOverallConf: MIN_OVERALL_CONFIDENCE,
            allowSerialPunct: true,
          });
          if (!txt) continue;
          if (!seenRawSerials.has(txt)) {
            seenRawSerials.add(txt);
            rawSerials.push(txt);
          }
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

    const rawSerialOut = bestParsed.rawSerial || rawSerials.join(' | ').slice(0, 60);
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
  } finally {
    scheduleOcrIdleTerminate();
  }
}
