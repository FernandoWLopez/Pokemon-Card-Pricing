/**
 * Zero-cost Live Pricing & Fallback Engine (V6 Market Parity)
 *
 * Sources (strictly CORS-safe in browser):
 *  1. Live TCGdex API (https://api.tcgdex.net/v2/en/cards/<id>, CORS: *)
 *     -> TCGplayer USD + Cardmarket EUR prices + real card variants
 *  2. Live Frankfurter FX (https://api.frankfurter.dev/v1/latest?base=EUR&symbols=USD)
 *     -> EUR to USD conversion cached 12h with fallback rate 1.08
 *  3. Static gzipped fallback (data/tcgcsv-fallback.json.gz) decompressed lazily
 *     via native DecompressionStream('gzip') whenever TCGdex pricing.tcgplayer is null
 *     or omits a finish present on the exact same TCGplayer product
 *  4. Optional user-supplied JustTCG API key (stored only in localStorage)
 *
 * NEVER calls tcgcsv.com or pokemontcg.io from browser JS.
 */

import { getCachedPrice, setCachedPrice, getJustTcgApiKey } from './storage.js';
import { formatUsd, formatEur, DEFAULT_SETTINGS } from './portfolio.js';

const TCGDEX_CARD_URL = 'https://api.tcgdex.net/v2/en/cards/';
const FX_URL = 'https://api.frankfurter.dev/v1/latest?base=EUR&symbols=USD';
const FALLBACK_GZ_URL = './data/tcgcsv-fallback.json.gz';
const FX_CACHE_KEY = 'pokescanner_eur_usd_fx_v1';
const FX_TTL_MS = 12 * 60 * 60 * 1000;
const FALLBACK_EUR_USD = 1.08;

export const PRICING_BUNDLE_VERSION = 2;

// V5/V6 card-finishes.bin.gz bitmask layout (aligned 1:1 with build_finish_bitmask.py & scanner-engine.js)
const BIT_NORMAL = 1 << 0;
const BIT_HOLOFOIL = 1 << 1;
const BIT_REVERSE_HOLOFOIL = 1 << 2;
const BIT_FIRST_EDITION = 1 << 3;

export const FINISH_LABELS = {
  normal: 'Normal',
  holofoil: 'Holofoil',
  'reverse-holofoil': 'Reverse Holo',
  '1st-edition-holofoil': '1st Ed. Holo',
  '1st-edition': '1st Edition',
  'unlimited-holofoil': 'Unlimited Holo',
  unlimited: 'Unlimited',
};

// Standard/Unlimited prints always precede 1st Edition so unscanned or non-stamped cards
// never default to rare 1st-Edition prices while keeping 1st Edition 1 click away.
export const FINISH_PRIORITY = [
  'holofoil',
  'unlimited-holofoil',
  'normal',
  'unlimited',
  'reverse-holofoil',
  '1st-edition-holofoil',
  '1st-edition',
];

const KNOWN_FINISH_KEYS = new Set(FINISH_PRIORITY);

const FINISH_KEY_ALIASES = {
  normal: 'normal',
  nonholo: 'normal',
  nonfoil: 'normal',
  standard: 'normal',
  regular: 'normal',
  holofoil: 'holofoil',
  holo: 'holofoil',
  foil: 'holofoil',
  reverseholofoil: 'reverse-holofoil',
  reverseholo: 'reverse-holofoil',
  reverse: 'reverse-holofoil',
  revholo: 'reverse-holofoil',
  rev: 'reverse-holofoil',
  '1steditionholofoil': '1st-edition-holofoil',
  firsteditionholofoil: '1st-edition-holofoil',
  '1stedholo': '1st-edition-holofoil',
  '1stedholofoil': '1st-edition-holofoil',
  '1stedition': '1st-edition',
  '1steditionnormal': '1st-edition',
  firstedition: '1st-edition',
  firsteditionnormal: '1st-edition',
  '1sted': '1st-edition',
  '1stednormal': '1st-edition',
  unlimitedholofoil: 'unlimited-holofoil',
  unlimitedholo: 'unlimited-holofoil',
  unlimited: 'unlimited',
  unlimitednormal: 'unlimited',
};

// Canonical set-slug alias table (kept 100% aligned with scripts/sync_fallback_prices.py)
const SET_CANONICAL_ALIASES = {
  expeditionbaseset: 'expedition',
  scarletandvioletbaseset: 'scarletandviolet',
  swordandshieldbaseset: 'swordandshield',
  smbaseset: 'sunandmoon',
  xybaseset: 'xy',
  scarletandviolet151: '151',
  scarletandvioletenergies: 'scarletandvioletenergy',
  megaevolutionenergies: 'megaevolutionenergy',
  '30thcelebrationclassiccollection': '30thclassiccollection',
  wizardsblackstarpromos: 'wotcpromo',
  nintendoblackstarpromos: 'nintendopromos',
  dpblackstarpromos: 'diamondandpearlpromos',
  hgssblackstarpromos: 'hgsspromos',
  bwblackstarpromos: 'blackandwhitepromos',
  xyblackstarpromos: 'xypromos',
  smblackstarpromos: 'smpromos',
  swshblackstarpromos: 'swordandshieldpromocards',
  svpblackstarpromos: 'scarletandvioletpromocards',
  mepblackstarpromos: 'megaevolutionpromo',
  bestofgame: 'bestofpromos',
  yellowaalternate: 'alternateartpromos',
  mcdonalds25thanniversarypromos: 'mcdonalds2021',
  mcdonaldscollection2021: 'mcdonalds2021',
  radiantcollection: 'legendarytreasuresradiantcollection',
  unseenforcesunowncollection: 'unseenforces',
};

let cachedFxRate = null;
let fallbackIndexPromise = null;

// ── FX Rate (EUR -> USD) ────────────────────────────────────────────────────

function sanitizeFxRate(rate) {
  const n = Number(rate);
  return Number.isFinite(n) && n > 0.5 && n < 3.0 ? n : FALLBACK_EUR_USD;
}

export async function getEurToUsdRate() {
  if (cachedFxRate && cachedFxRate > 0) return cachedFxRate;

  try {
    const raw = localStorage.getItem(FX_CACHE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed?.rate > 0.5 && parsed.rate < 3.0 && Date.now() - parsed.ts < FX_TTL_MS) {
        cachedFxRate = Number(parsed.rate);
        return cachedFxRate;
      }
    }
  } catch {
    // ignore
  }

  try {
    const resp = await fetch(FX_URL, { mode: 'cors' });
    if (resp.ok) {
      const data = await resp.json();
      const rate = Number(data?.rates?.USD);
      if (Number.isFinite(rate) && rate > 0.5 && rate < 3.0) {
        cachedFxRate = rate;
        try {
          localStorage.setItem(FX_CACHE_KEY, JSON.stringify({ rate, ts: Date.now() }));
        } catch {
          // ignore
        }
        return rate;
      }
    }
  } catch {
    // offline or transient failure -> fallback
  }

  cachedFxRate = FALLBACK_EUR_USD;
  return cachedFxRate;
}

// ── Lazy Gzipped TCGCSV Static Fallback ─────────────────────────────────────

export async function loadFallbackIndex() {
  if (fallbackIndexPromise) return fallbackIndexPromise;
  fallbackIndexPromise = (async () => {
    try {
      const resp = await fetch(FALLBACK_GZ_URL);
      if (!resp.ok) {
        console.warn('[pricing] Fallback index not available:', resp.status);
        return {};
      }
      if (typeof DecompressionStream !== 'undefined' && resp.body) {
        const decompressedStream = resp.body.pipeThrough(new DecompressionStream('gzip'));
        const text = await new Response(decompressedStream).text();
        return JSON.parse(text);
      }
      // If server auto-decompressed gzip via Content-Encoding
      const text = await resp.text();
      return JSON.parse(text);
    } catch (err) {
      console.warn('[pricing] Failed to load fallback index:', err);
      return {};
    }
  })();
  return fallbackIndexPromise;
}

export function normalizeFallbackName(name) {
  return String(name || '')
    .replace(/[☆★]/g, ' star ')
    .replace(/◇/g, ' prism star ')
    .replace(/♂/g, ' m ')
    .replace(/♀/g, ' f ')
    .replace(/δ/g, '')
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]/g, '');
}

export function normalizeFallbackLocalId(localId) {
  const base = String(localId || '').trim().split('/')[0].trim();
  const alnum = base.toLowerCase().replace(/[^a-z0-9]/g, '');
  if (!alnum) return '';
  return alnum.replace(/^([a-z]*)0+(\d+)$/, '$1$2');
}

export function normalizeFallbackSet(setName) {
  let s = String(setName || '')
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .trim();
  if (!s) return '';
  // Strip era/code prefixes like 'SV03:', 'SWSH09:', 'SM -', 'XY -', 'ME01:', 'ME:', 'SV:', 'SVE:', 'MEE:', 'EX '
  s = s.replace(/^(?:sv|swsh|sm|xy|bw|hgss|dp|pl|me|sve|mee)\s*\d*(?:\.\d+)?[a-z]?\s*[:\-–]\s*/i, '');
  s = s.replace(/^ex\s+/i, '');
  s = s.replace(/\bpokemon\b/g, '');
  s = s.replace(/&/g, 'and');
  const mcMatch = s.match(/mcdonald'?s\s+(?:collection|promos?)\s+(\d{4})/);
  if (mcMatch) {
    return `mcdonalds${mcMatch[1]}`;
  }
  const slug = s.replace(/[^a-z0-9]/g, '');
  return SET_CANONICAL_ALIASES[slug] || slug;
}

function isConsistentFallbackSet(requestedNormSet, entrySetName) {
  if (!requestedNormSet) return true;
  const entryNormSet = normalizeFallbackSet(entrySetName);
  if (!entryNormSet) return false;
  if (entryNormSet === requestedNormSet) return true;
  // Paired Trainer Kits (e.g. TCGdex 'XY trainer Kit (Sylveon)' vs TCGCSV 'XY Trainer Kit: Sylveon & Noivern')
  if (
    (requestedNormSet.includes('trainerkit') || requestedNormSet.includes('trainingkit')) &&
    (entryNormSet.includes('trainerkit') || entryNormSet.includes('trainingkit'))
  ) {
    const reqTail = requestedNormSet.replace(/.*train(?:er|ing)kit\d*/, '');
    if (reqTail && entryNormSet.includes(reqTail)) return true;
  }
  return false;
}

export async function lookupFallbackPrice({ name, localId, setName }) {
  const index = await loadFallbackIndex();
  if (!index || typeof index !== 'object') return null;

  const normName = normalizeFallbackName(name);
  const normNum = normalizeFallbackLocalId(localId);
  const rawAlnumNum = String(localId || '')
    .split('/')[0]
    .toLowerCase()
    .replace(/[^a-z0-9]/g, '');
  const normSet = normalizeFallbackSet(setName);

  if (!normName || !normNum) return null;

  const nameVariants = [normName];
  if (normName.endsWith('energy')) {
    if (normName.startsWith('basic')) {
      nameVariants.push(normName.slice(5));
    } else {
      nameVariants.push(`basic${normName}`);
    }
  }

  const numVariants = [normNum];
  if (rawAlnumNum && rawAlnumNum !== normNum) {
    numVariants.push(rawAlnumNum);
  }

  // Pass 1: exact set-disambiguated keys (zero cross-set contamination)
  if (normSet) {
    for (const nm of nameVariants) {
      for (const num of numVariants) {
        const key = `${nm}|${num}|${normSet}`;
        if (index[key]) {
          return { key, entry: index[key], setMatched: true };
        }
      }
    }
  }

  // Pass 2: primary key with strict set-consistency guard whenever setName is known
  for (const nm of nameVariants) {
    for (const num of numVariants) {
      const key = `${nm}|${num}`;
      const entry = index[key];
      if (!entry) continue;
      if (isConsistentFallbackSet(normSet, entry.setName)) {
        return { key, entry, setMatched: Boolean(normSet) };
      }
    }
  }

  return null;
}

// ── Optional User-Supplied JustTCG Lookup ───────────────────────────────────

async function fetchJustTcgConditions(tcgplayerProductId) {
  const apiKey = getJustTcgApiKey();
  if (!apiKey || !tcgplayerProductId) return { status: 'off', byFinish: null };

  try {
    const url = `https://api.justtcg.com/v1/cards?tcgplayerId=${encodeURIComponent(tcgplayerProductId)}`;
    const resp = await fetch(url, {
      headers: {
        'X-API-Key': apiKey,
        Accept: 'application/json',
      },
    });
    if (!resp.ok) {
      return { status: 'error', byFinish: null };
    }
    const payload = await resp.json();
    const cards = Array.isArray(payload?.data) ? payload.data : Array.isArray(payload) ? payload : [];
    const first = cards[0];
    if (!first || !Array.isArray(first.variants)) {
      return { status: 'live', byFinish: null };
    }

    const condMap = {
      'near mint': 'NM',
      nm: 'NM',
      'lightly played': 'LP',
      lp: 'LP',
      'moderately played': 'MP',
      mp: 'MP',
      'heavily played': 'HP',
      hp: 'HP',
      damaged: 'DMG',
      dmg: 'DMG',
    };

    const byFinish = {};
    for (const v of first.variants) {
      const pKey = normalizeFinishKey(v.printing) || 'holofoil';
      const cCode = condMap[String(v.condition || '').toLowerCase()];
      const price = toPosNum(v.price ?? v.marketPrice);
      if (cCode && price != null) {
        if (!byFinish[pKey]) byFinish[pKey] = {};
        byFinish[pKey][cCode] = price;
      }
    }
    return { status: 'live', byFinish: Object.keys(byFinish).length ? byFinish : null };
  } catch {
    return { status: 'error', byFinish: null };
  }
}

// ── Normalization, Outlier Guard & Finish Mapping ───────────────────────────

function toPosNum(val) {
  if (val == null || val === '') return null;
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? Math.round(n * 100) / 100 : null;
}

function round2(val) {
  return Math.round(val * 100) / 100;
}

export function normalizeFinishKey(rawKey) {
  const s = String(rawKey || '').trim();
  if (!s) return null;
  const dashed = s.toLowerCase().replace(/[\s_]+/g, '-');
  if (KNOWN_FINISH_KEYS.has(dashed)) return dashed;
  const compact = s.toLowerCase().replace(/[^a-z0-9]/g, '');
  return FINISH_KEY_ALIASES[compact] || null;
}

function isFirstEditionFinish(finish) {
  return finish === '1st-edition-holofoil' || finish === '1st-edition';
}

function isUnlimitedEditionFinish(finish) {
  return finish === 'unlimited-holofoil' || finish === 'unlimited';
}

export function analyzeTcgplayerOutliers(tcgData) {
  const market = toPosNum(tcgData?.tcgplayerMarket ?? tcgData?.marketPrice);
  const low = toPosNum(tcgData?.tcgplayerLow ?? tcgData?.lowPrice);
  const mid = toPosNum(tcgData?.tcgplayerMid ?? tcgData?.midPrice);
  const high = toPosNum(tcgData?.tcgplayerHigh ?? tcgData?.highPrice);

  let marketOutlier = false;
  let listingSpikeWarning = false;
  let highAskOutlier = false;
  let guardedTcgUsd = market;
  const reasons = [];

  // 1. Market price buyout spike vs Mid (primary) or Low (when Mid missing)
  if (market != null && mid != null && mid >= 1.0 && market > 3.0 * mid) {
    marketOutlier = true;
    guardedTcgUsd = mid;
    const ratio = round2(market / mid);
    reasons.push(`Market (${formatUsd(market)}) is ${ratio}× Mid (${formatUsd(mid)}) — possible buyout spike`);
  } else if (market != null && mid == null && low != null && low >= 1.0 && market > 3.0 * low) {
    marketOutlier = true;
    guardedTcgUsd = low;
    const ratio = round2(market / low);
    reasons.push(`Market (${formatUsd(market)}) is ${ratio}× Low (${formatUsd(low)}) — possible buyout spike`);
  }

  // 2. Active listing buyout / thin-supply spike above Market (e.g. col1-SL1 Mid $2,749.99 vs Mkt $262.48)
  if (market != null && market >= 2.0 && mid != null && mid > 3.0 * market) {
    listingSpikeWarning = true;
    const ratio = round2(mid / market);
    reasons.push(`Active Mid (${formatUsd(mid)}) is ${ratio}× Market (${formatUsd(market)}) — thin supply / active buyout listings`);
  } else if (market != null && market >= 2.0 && mid == null && low != null && low > 3.0 * market) {
    listingSpikeWarning = true;
    const ratio = round2(low / market);
    reasons.push(`Active Low (${formatUsd(low)}) is ${ratio}× Market (${formatUsd(market)}) — thin supply / active buyout listings`);
  } else if (market == null && mid != null && low != null && low >= 1.0 && mid > 3.0 * low) {
    listingSpikeWarning = true;
    guardedTcgUsd = low;
    const ratio = round2(mid / low);
    reasons.push(`Mid (${formatUsd(mid)}) is ${ratio}× Low (${formatUsd(low)}) — skewed active listings`);
  }

  // 3. Extreme High ask outlier (e.g. $999/$4,300 joke listing on a $5 card)
  if (high != null && mid != null && mid >= 1.0 && high > 10.0 * mid) {
    highAskOutlier = true;
    const ratio = round2(high / mid);
    reasons.push(`High ask (${formatUsd(high)}) is ${ratio}× Mid (${formatUsd(mid)}) — extreme ask outlier`);
  }

  const effectiveTcgUsd =
    guardedTcgUsd != null
      ? guardedTcgUsd
      : market != null
        ? market
        : mid != null
          ? mid
          : low;

  return {
    effectiveTcgUsd,
    buyoutWarning: marketOutlier || listingSpikeWarning || highAskOutlier,
    marketOutlier,
    listingSpikeWarning,
    highAskOutlier,
    outlierReason: reasons.length ? reasons.join('; ') : null,
  };
}

function extractTcgplayerMap(rawTcgplayer) {
  const map = {};
  let topProductId = null;
  if (!rawTcgplayer || typeof rawTcgplayer !== 'object') return { map, topProductId };

  for (const [rawKey, val] of Object.entries(rawTcgplayer)) {
    if (!val || typeof val !== 'object') continue;
    const normKey = normalizeFinishKey(rawKey);
    if (!normKey) continue;
    const market = toPosNum(val.marketPrice);
    const low = toPosNum(val.lowPrice);
    const mid = toPosNum(val.midPrice);
    const high = toPosNum(val.highPrice);
    const directLow = toPosNum(val.directLowPrice);
    const pid = Number.isFinite(Number(val.productId)) && Number(val.productId) > 0 ? Number(val.productId) : null;
    if (pid && !topProductId) topProductId = pid;

    if (market != null || low != null || mid != null) {
      map[normKey] = {
        tcgplayerMarket: market,
        tcgplayerLow: low,
        tcgplayerMid: mid,
        tcgplayerHigh: high,
        tcgplayerDirectLow: directLow,
        tcgplayerProductId: pid,
      };
    }
  }
  return { map, topProductId };
}

function inspectVariantsDetailed(variantsDetailed) {
  const vd = Array.isArray(variantsDetailed)
    ? variantsDetailed.filter((v) => v && typeof v === 'object')
    : [];
  const vdFirstEd = vd.some((v) => Array.isArray(v.stamp) && v.stamp.includes('1st-edition'));
  const vdGeneratedOnly = vd.length > 0 && vd.every((v) => v.variantId === 'generated');
  return { vdFirstEd, vdGeneratedOnly };
}

function deriveAvailableFinishes(variants, tcgMap, cardmarket, { variantsDetailed = null, finishMask = 0 } = {}) {
  const finishes = new Set(Object.keys(tcgMap));
  const mask = Number(finishMask) || 0;
  const { vdFirstEd, vdGeneratedOnly } = inspectVariantsDetailed(variantsDetailed);
  const curatedVariants = variants && typeof variants === 'object' && !vdGeneratedOnly ? variants : null;

  const hasReverseCm =
    toPosNum(cardmarket?.['trend-holo']) != null || toPosNum(cardmarket?.['avg30-holo']) != null;

  // Reverse Holo: add only when genuinely supported by curated TCGdex variants or V5 finish bitmask
  const supportsReverse = Boolean(
    curatedVariants?.reverse ||
      (!curatedVariants && !vdGeneratedOnly && variants?.reverse) ||
      (mask & BIT_REVERSE_HOLOFOIL)
  );
  if (
    supportsReverse &&
    (hasReverseCm || finishes.size === 0 || finishes.has('normal') || finishes.has('holofoil'))
  ) {
    finishes.add('reverse-holofoil');
  }

  // 1st Edition <-> Unlimited clarity when TCGdex omits one edition
  const hasFirstEd = Boolean(
    variants?.firstEdition || vdFirstEd || (mask & BIT_FIRST_EDITION)
  );
  const isHoloCard = Boolean(
    finishes.has('holofoil') ||
      finishes.has('unlimited-holofoil') ||
      finishes.has('1st-edition-holofoil') ||
      curatedVariants?.holo ||
      (mask & BIT_HOLOFOIL)
  );
  const isNormalCard = Boolean(
    finishes.has('normal') ||
      finishes.has('unlimited') ||
      finishes.has('1st-edition') ||
      curatedVariants?.normal ||
      (mask & BIT_NORMAL)
  );

  if (hasFirstEd) {
    if (isHoloCard && !finishes.has('1st-edition-holofoil')) {
      finishes.add('1st-edition-holofoil');
    }
    if (isNormalCard && !finishes.has('1st-edition')) {
      finishes.add('1st-edition');
    }
    // If TCGdex provided ONLY 1st-Edition pricing and omitted Unlimited, expose Unlimited explicitly
    if (finishes.has('1st-edition-holofoil') && !finishes.has('unlimited-holofoil') && !finishes.has('holofoil')) {
      finishes.add('unlimited-holofoil');
    }
    if (finishes.has('1st-edition') && !finishes.has('unlimited') && !finishes.has('normal')) {
      finishes.add('unlimited');
    }
  }

  // Only synthesize base normal/holofoil finishes when TCGplayer gave zero finish keys
  // (prevents synthetic TCGdex placeholders like bwp-BW38 normal:true from polluting promo options)
  if (finishes.size === 0) {
    if (mask > 0) {
      if (mask & BIT_HOLOFOIL) finishes.add('holofoil');
      if (mask & BIT_NORMAL) finishes.add('normal');
      if (mask & BIT_REVERSE_HOLOFOIL) finishes.add('reverse-holofoil');
    } else if (curatedVariants) {
      if (curatedVariants.holo) finishes.add('holofoil');
      if (curatedVariants.normal) finishes.add('normal');
      if (curatedVariants.reverse) finishes.add('reverse-holofoil');
    } else if (variants && typeof variants === 'object') {
      if (variants.holo) finishes.add('holofoil');
      if (variants.normal) finishes.add('normal');
      if (variants.reverse) finishes.add('reverse-holofoil');
    }
  }

  if (finishes.size === 0) {
    finishes.add('holofoil');
  }

  const ordered = Array.from(finishes).sort((a, b) => {
    const ia = FINISH_PRIORITY.indexOf(a);
    const ib = FINISH_PRIORITY.indexOf(b);
    return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
  });

  // Prefer the first finish (in Standard/Unlimited-first priority order) that actually has TCGplayer pricing
  const defaultFinish = ordered.find((f) => Boolean(tcgMap[f])) || ordered[0];
  return { availableFinishes: ordered, defaultFinish };
}

function findSiblingEditionRef(finish, allTcgMap) {
  if (!allTcgMap || typeof allTcgMap !== 'object') return null;
  let candidates = [];
  if (finish === '1st-edition-holofoil') {
    candidates = ['unlimited-holofoil', 'holofoil'];
  } else if (finish === '1st-edition') {
    candidates = ['unlimited', 'normal'];
  } else if (finish === 'unlimited-holofoil') {
    candidates = ['1st-edition-holofoil', 'holofoil'];
  } else if (finish === 'unlimited') {
    candidates = ['1st-edition', 'normal'];
  }
  for (const key of candidates) {
    const rec = allTcgMap[key];
    const refVal = rec?.tcgplayerMarket ?? rec?.tcgplayerMid ?? rec?.tcgplayerLow ?? null;
    if (refVal != null) {
      return { finish: key, label: formatFinishLabel(key), usd: refVal };
    }
  }
  return null;
}

function buildFinishRecord(
  finish,
  tcgData,
  cardmarket,
  eurToUsd,
  fallbackProductId,
  justTcgFinishMap,
  allTcgMap = null
) {
  const fx = sanitizeFxRate(eurToUsd);
  const isReverse = finish === 'reverse-holofoil';
  const isFirstEd = isFirstEditionFinish(finish);

  // Cardmarket API semantics:
  // - `trend`, `avg30`, `low`: primary printing (non-reverse Holo or Normal, predominantly Unlimited)
  // - `trend-holo`, `avg30-holo`, `low-holo`: Reverse Holo printing ONLY
  // - Cardmarket summary metrics do NOT separate 1st Edition from Unlimited, so for 1st-Edition
  //   finishes we NEVER populate `cardmarketTrendUsd` (preventing silent Unlimited-as-1st-Ed
  //   substitution in portfolio.js and false buyout-spread alerts); instead we expose the blended
  //   EU figure strictly as labeled reference metadata (`cardmarketBlendedEur` / `cardmarketBlendedUsd`).
  let cmTrendEur = null;
  let cmAvg30Eur = null;
  let cmLowEur = null;
  let cardmarketBlendedEur = null;
  let cardmarketBlendedUsd = null;
  let cardmarketScope = 'none';

  if (isFirstEd) {
    cardmarketBlendedEur = toPosNum(cardmarket?.trend);
    cardmarketBlendedUsd = cardmarketBlendedEur != null ? round2(cardmarketBlendedEur * fx) : null;
    cardmarketScope = cardmarketBlendedEur != null ? 'blended-non-edition' : 'none';
  } else if (isReverse) {
    cmTrendEur = toPosNum(cardmarket?.['trend-holo']);
    cmAvg30Eur = toPosNum(cardmarket?.['avg30-holo']);
    cmLowEur = toPosNum(cardmarket?.['low-holo']);
    cardmarketScope = cmTrendEur != null || cmAvg30Eur != null || cmLowEur != null ? 'reverse' : 'none';
  } else {
    cmTrendEur = toPosNum(cardmarket?.trend);
    cmAvg30Eur = toPosNum(cardmarket?.avg30);
    cmLowEur = toPosNum(cardmarket?.low);
    cardmarketScope = cmTrendEur != null || cmAvg30Eur != null || cmLowEur != null ? 'exact' : 'none';
  }

  // Strictly FX-converted EUR -> USD (never raw EUR as USD)
  const cmTrendUsd = cmTrendEur != null ? round2(cmTrendEur * fx) : null;
  const cmAvg30Usd = cmAvg30Eur != null ? round2(cmAvg30Eur * fx) : null;
  const cmLowUsd = cmLowEur != null ? round2(cmLowEur * fx) : null;

  const tcgMarket = tcgData?.tcgplayerMarket ?? null;
  const outliers = analyzeTcgplayerOutliers(tcgData);

  let spreadRatio = null;
  let spreadWarning = false;
  if (tcgMarket != null && cmTrendUsd != null && tcgMarket >= 2 && cmTrendUsd >= 2) {
    spreadRatio = round2(tcgMarket / cmTrendUsd);
    spreadWarning = tcgMarket > 1.6 * cmTrendUsd;
  }

  const justTcgByCondition = justTcgFinishMap?.[finish] || null;
  const effectiveMarketUsd = outliers.effectiveTcgUsd ?? cmTrendUsd ?? cmAvg30Usd ?? null;
  const finishPricingAvailable = Boolean(
    outliers.effectiveTcgUsd != null || cmTrendUsd != null || cmAvg30Usd != null || justTcgByCondition
  );

  let pricingNote = null;
  let siblingEditionRef = null;
  if (!tcgData && (isFirstEd || isUnlimitedEditionFinish(finish))) {
    siblingEditionRef = findSiblingEditionRef(finish, allTcgMap);
    const sibPart = siblingEditionRef
      ? ` (${siblingEditionRef.label} ref: ${formatUsd(siblingEditionRef.usd)})`
      : '';
    pricingNote = `No ${formatFinishLabel(finish)} price in TCGdex/TCGplayer${sibPart} — verify exact edition via TCGplayer / eBay Sold`;
  } else if (outliers.marketOutlier) {
    pricingNote = `Outlier guard: ${outliers.outlierReason} (guarded ref ${formatUsd(outliers.effectiveTcgUsd)})`;
  } else if (outliers.listingSpikeWarning) {
    pricingNote = `Buyout/thin-supply alert: ${outliers.outlierReason}`;
  } else if (outliers.highAskOutlier) {
    pricingNote = `Note: ${outliers.outlierReason}`;
  }

  return {
    tcgplayerMarket: tcgMarket,
    tcgplayerLow: tcgData?.tcgplayerLow ?? null,
    tcgplayerMid: tcgData?.tcgplayerMid ?? null,
    tcgplayerHigh: tcgData?.tcgplayerHigh ?? null,
    tcgplayerDirectLow: tcgData?.tcgplayerDirectLow ?? null,
    tcgplayerProductId: tcgData?.tcgplayerProductId ?? fallbackProductId ?? null,
    cardmarketTrendUsd: cmTrendUsd,
    cardmarketAvg30Usd: cmAvg30Usd,
    cardmarketLowUsd: cmLowUsd,
    cardmarketTrendEur: cmTrendEur,
    cardmarketAvg30Eur: cmAvg30Eur,
    cardmarketBlendedEur,
    cardmarketBlendedUsd,
    cardmarketScope,
    justTcgByCondition,
    spreadWarning,
    spreadRatio,
    effectiveMarketUsd,
    buyoutWarning: outliers.buyoutWarning,
    marketOutlier: outliers.marketOutlier,
    listingSpikeWarning: outliers.listingSpikeWarning,
    highAskOutlier: outliers.highAskOutlier,
    outlierReason: outliers.outlierReason,
    pricingNote,
    siblingEditionRef,
    finishPricingAvailable,
  };
}

// ── Public Main Entrypoint ──────────────────────────────────────────────────

export async function fetchCardPricing(card, { forceRefresh = false } = {}) {
  const cardId = card?.id || card?.cardId;
  if (!cardId) {
    throw new Error('fetchCardPricing requires a card with id/cardId');
  }

  if (!forceRefresh) {
    const cached = await getCachedPrice(cardId);
    if (cached && Number(cached.pricingVersion) >= PRICING_BUNDLE_VERSION) {
      return cached;
    }
  }

  const [rawEurToUsd, tcgdexData] = await Promise.all([
    getEurToUsdRate(),
    fetchTcgdexCard(cardId),
  ]);
  const eurToUsd = sanitizeFxRate(rawEurToUsd);

  const variants = tcgdexData?.variants || null;
  const variantsDetailed = tcgdexData?.variants_detailed || null;
  const finishMask = Number(card?.finishMask) || 0;
  const rawTcgplayer = tcgdexData?.pricing?.tcgplayer || null;
  const rawCardmarket = tcgdexData?.pricing?.cardmarket || null;

  let { map: tcgMap, topProductId } = extractTcgplayerMap(rawTcgplayer);
  let tcgplayerSource = Object.keys(tcgMap).length > 0 ? 'tcgdex-live' : 'none';
  let fallbackMeta = null;

  const lookupArgs = {
    name: tcgdexData?.name || card.name,
    localId: tcgdexData?.localId || card.localId,
    setName: tcgdexData?.set?.name || card.setName,
  };

  // Fallback to local gzipped TCGCSV snapshot whenever TCGdex has no TCGplayer pricing
  if (Object.keys(tcgMap).length === 0) {
    const fb = await lookupFallbackPrice(lookupArgs);
    if (fb?.entry?.prices) {
      const fbExtracted = extractTcgplayerMap(fb.entry.prices);
      tcgMap = fbExtracted.map;
      topProductId = fb.entry.productId || fbExtracted.topProductId || null;
      if (topProductId) {
        for (const rec of Object.values(tcgMap)) {
          if (!rec.tcgplayerProductId) rec.tcgplayerProductId = topProductId;
        }
      }
      if (Object.keys(tcgMap).length > 0) {
        tcgplayerSource = 'tcgcsv-fallback';
        fallbackMeta = {
          key: fb.key,
          productId: fb.entry.productId,
          setName: fb.entry.setName,
          updated: fb.entry.updated,
          setMatched: Boolean(fb.setMatched),
        };
      }
    }
  } else {
    // Safe same-product partial finish supplement: if TCGdex omitted an expected finish
    // (e.g. reverse-holofoil or 1st-edition) that exists on the EXACT SAME TCGplayer product
    // in our local snapshot, fill ONLY the missing finish without overwriting live data.
    const { vdFirstEd, vdGeneratedOnly } = inspectVariantsDetailed(variantsDetailed);
    const expectsReverse = Boolean((!vdGeneratedOnly && variants?.reverse) || (finishMask & BIT_REVERSE_HOLOFOIL));
    const expectsFirstEd = Boolean(variants?.firstEdition || vdFirstEd || (finishMask & BIT_FIRST_EDITION));
    const missingExpected =
      (expectsReverse && !tcgMap['reverse-holofoil']) ||
      (expectsFirstEd && !tcgMap['1st-edition-holofoil'] && !tcgMap['1st-edition']) ||
      (expectsFirstEd &&
        (tcgMap['1st-edition-holofoil'] || tcgMap['1st-edition']) &&
        !tcgMap['unlimited-holofoil'] &&
        !tcgMap['unlimited'] &&
        !tcgMap['holofoil'] &&
        !tcgMap['normal']);

    if (missingExpected) {
      const fb = await lookupFallbackPrice(lookupArgs);
      const sameProduct =
        fb?.entry?.prices &&
        fb.setMatched &&
        (!topProductId || !fb.entry.productId || Number(fb.entry.productId) === Number(topProductId));
      if (sameProduct) {
        const fbExtracted = extractTcgplayerMap(fb.entry.prices);
        const supplemented = [];
        for (const [fKey, fRec] of Object.entries(fbExtracted.map)) {
          if (!tcgMap[fKey]) {
            if (!fRec.tcgplayerProductId && (topProductId || fb.entry.productId)) {
              fRec.tcgplayerProductId = topProductId || fb.entry.productId;
            }
            tcgMap[fKey] = fRec;
            supplemented.push(fKey);
          }
        }
        if (supplemented.length > 0) {
          fallbackMeta = {
            key: fb.key,
            productId: fb.entry.productId,
            setName: fb.entry.setName,
            updated: fb.entry.updated,
            setMatched: true,
            supplementedFinishes: supplemented,
          };
        }
      }
    }
  }

  const hasCardmarket =
    rawCardmarket != null &&
    (toPosNum(rawCardmarket.trend) != null ||
      toPosNum(rawCardmarket.avg30) != null ||
      toPosNum(rawCardmarket['trend-holo']) != null ||
      toPosNum(rawCardmarket['avg30-holo']) != null);
  const cardmarketSource = hasCardmarket ? 'tcgdex-live' : 'none';

  // Optional JustTCG condition pricing if user configured an API key
  const justTcgRes = await fetchJustTcgConditions(topProductId);

  const { availableFinishes, defaultFinish } = deriveAvailableFinishes(
    variants,
    tcgMap,
    rawCardmarket,
    { variantsDetailed, finishMask }
  );

  const byFinish = {};
  for (const finish of availableFinishes) {
    byFinish[finish] = buildFinishRecord(
      finish,
      tcgMap[finish] || null,
      rawCardmarket,
      eurToUsd,
      topProductId,
      justTcgRes.byFinish,
      tcgMap
    );
  }

  const defaultMetrics = byFinish[defaultFinish] || {};
  const bundle = {
    pricingVersion: PRICING_BUNDLE_VERSION,
    cardId,
    availableFinishes,
    defaultFinish,
    byFinish,
    tcgplayerProductId: topProductId,
    cardmarketProductId: rawCardmarket?.idProduct ?? null,
    eurToUsd,
    sources: {
      tcgplayer: tcgplayerSource,
      cardmarket: cardmarketSource,
      justtcg: justTcgRes.status,
    },
    fallbackMeta,
    spreadWarning: Boolean(defaultMetrics.spreadWarning),
    spreadRatio: defaultMetrics.spreadRatio ?? null,
    buyoutWarning: Boolean(defaultMetrics.buyoutWarning),
    outlierReason: defaultMetrics.outlierReason ?? null,
    updatedAt: new Date().toISOString(),
  };

  await setCachedPrice(cardId, bundle);
  return bundle;
}

async function fetchTcgdexCard(cardId) {
  try {
    const resp = await fetch(`${TCGDEX_CARD_URL}${encodeURIComponent(cardId)}`, { mode: 'cors' });
    if (!resp.ok) return null;
    return await resp.json();
  } catch {
    return null;
  }
}

export function formatFinishLabel(finish) {
  const norm = normalizeFinishKey(finish);
  if (norm && FINISH_LABELS[norm]) return FINISH_LABELS[norm];
  return FINISH_LABELS[finish] || String(finish || 'Standard').replace(/-/g, ' ');
}

function resolveStripFinishRecord(pricingBundle, finish) {
  const byFinish = pricingBundle?.byFinish;
  if (!byFinish || typeof byFinish !== 'object') return { key: null, fm: null };

  if (finish) {
    if (byFinish[finish]) return { key: finish, fm: byFinish[finish] };
    const norm = normalizeFinishKey(finish);
    if (norm && byFinish[norm]) return { key: norm, fm: byFinish[norm] };
    // Safe equivalent non-edition alias only (never silently map 1st-edition <-> unlimited or reverse <-> holo)
    if (norm === 'holofoil' && byFinish['unlimited-holofoil']) {
      return { key: 'unlimited-holofoil', fm: byFinish['unlimited-holofoil'] };
    }
    if (norm === 'unlimited-holofoil' && byFinish.holofoil) {
      return { key: 'holofoil', fm: byFinish.holofoil };
    }
    if (norm === 'normal' && byFinish.unlimited) {
      return { key: 'unlimited', fm: byFinish.unlimited };
    }
    if (norm === 'unlimited' && byFinish.normal) {
      return { key: 'normal', fm: byFinish.normal };
    }
    return { key: norm || finish, fm: null };
  }

  if (pricingBundle.defaultFinish && byFinish[pricingBundle.defaultFinish]) {
    return { key: pricingBundle.defaultFinish, fm: byFinish[pricingBundle.defaultFinish] };
  }
  const firstKey = Object.keys(byFinish)[0];
  return firstKey ? { key: firstKey, fm: byFinish[firstKey] } : { key: null, fm: null };
}

/**
 * Formats an explicit, unambiguous Price Source & Currency Strip for UI cards:
 * e.g. "Source: TCGplayer Market (USD) · $31.16 USD (Low $13.99 USD) · EU ref: €10.69 EUR (≈ $11.33 USD @ 1.06)"
 * or   "Source: TCGCSV Fallback (USD) · $18.50 USD (Low $12.00 USD) · EU ref: €10.69 EUR (≈ $11.33 USD @ 1.08)"
 */
export function formatPriceSourceStrip(
  pricingBundle,
  finish,
  settings = DEFAULT_SETTINGS,
  { loading = false, condition = 'NM' } = {}
) {
  if (loading) {
    return 'Source: Fetching live TCGplayer (USD) & Cardmarket (EUR) pricing…';
  }
  if (!pricingBundle || !pricingBundle.byFinish) {
    return 'Source: Pricing unavailable — verify via TCGplayer / eBay links';
  }

  const { key: resolvedFinish, fm } = resolveStripFinishRecord(pricingBundle, finish);
  if (!fm) {
    const label = finish ? formatFinishLabel(finish) : 'this finish';
    return `Source: No ${label} pricing available — verify via TCGplayer / eBay links`;
  }

  const active = settings?.activePlatforms || DEFAULT_SETTINGS.activePlatforms;
  const fx = sanitizeFxRate(pricingBundle.eurToUsd);
  const supplemented = pricingBundle.fallbackMeta?.supplementedFinishes || [];
  const tcgIsFallback =
    pricingBundle.sources?.tcgplayer === 'tcgcsv-fallback' ||
    (resolvedFinish && supplemented.includes(resolvedFinish));
  const tcgSourcePrefix = tcgIsFallback ? 'TCGCSV Fallback' : 'TCGplayer';

  const hasTcgMkt = Number.isFinite(fm.tcgplayerMarket) && fm.tcgplayerMarket > 0;
  const hasTcgLow = Number.isFinite(fm.tcgplayerLow) && fm.tcgplayerLow > 0;
  const hasTcgMid = Number.isFinite(fm.tcgplayerMid) && fm.tcgplayerMid > 0;
  const anyTcgPrice = hasTcgMkt || hasTcgLow || hasTcgMid;

  const hasCmEur = Number.isFinite(fm.cardmarketTrendEur) && fm.cardmarketTrendEur > 0;
  const hasCmUsd = Number.isFinite(fm.cardmarketTrendUsd) && fm.cardmarketTrendUsd > 0;
  const hasBlendedCmEur = Number.isFinite(fm.cardmarketBlendedEur) && fm.cardmarketBlendedEur > 0;

  const tcgActive = Boolean(active.tcgplayerMarket || active.tcgplayerLow || active.tcgplayerMid);
  const cmActive = Boolean(active.cardmarketTrendUsd || active.cardmarketAvg30Usd);

  const parts = [];

  if (tcgActive && !cmActive && anyTcgPrice) {
    if (active.tcgplayerMarket && hasTcgMkt) {
      const label = tcgIsFallback ? 'TCGCSV Fallback (USD)' : 'TCGplayer Market (USD)';
      const lowNote = hasTcgLow ? ` (Low ${formatUsd(fm.tcgplayerLow)})` : '';
      parts.push(`Source: ${label} · ${formatUsd(fm.tcgplayerMarket)}${lowNote}`);
    } else if (active.tcgplayerLow && hasTcgLow) {
      const label = `${tcgSourcePrefix} Low (USD)`;
      const mktNote = hasTcgMkt ? ` (Mkt ${formatUsd(fm.tcgplayerMarket)})` : '';
      parts.push(`Source: ${label} · ${formatUsd(fm.tcgplayerLow)}${mktNote}`);
    } else if (active.tcgplayerMid && hasTcgMid) {
      const label = `${tcgSourcePrefix} Mid (USD)`;
      parts.push(`Source: ${label} · ${formatUsd(fm.tcgplayerMid)}`);
    } else {
      const fallbackVal = hasTcgMkt
        ? formatUsd(fm.tcgplayerMarket)
        : hasTcgLow
          ? `Low ${formatUsd(fm.tcgplayerLow)}`
          : `Mid ${formatUsd(fm.tcgplayerMid)}`;
      parts.push(`Source: ${tcgSourcePrefix} (USD) · ${fallbackVal}`);
    }
  } else if (tcgActive && cmActive && anyTcgPrice && hasCmUsd) {
    const tcgVal = hasTcgMkt
      ? `${formatUsd(fm.tcgplayerMarket)}${hasTcgLow ? ` (Low ${formatUsd(fm.tcgplayerLow)})` : ''}`
      : hasTcgLow
        ? `Low ${formatUsd(fm.tcgplayerLow)}`
        : `Mid ${formatUsd(fm.tcgplayerMid)}`;
    parts.push(`Source: Blended (${tcgSourcePrefix} USD ${tcgVal} + Cardmarket EUR→USD)`);
  } else if (hasCmEur || hasCmUsd) {
    const fbTag = tcgActive && !anyTcgPrice ? ' Fallback' : '';
    const scopeTag = fm.cardmarketScope === 'reverse' ? ' Reverse' : '';
    parts.push(`Source: Cardmarket${scopeTag} Trend${fbTag} (EUR→USD)`);
  } else if (anyTcgPrice) {
    const tcgVal = hasTcgMkt
      ? `${formatUsd(fm.tcgplayerMarket)}${hasTcgLow ? ` (Low ${formatUsd(fm.tcgplayerLow)})` : ''}`
      : hasTcgLow
        ? `Low ${formatUsd(fm.tcgplayerLow)}`
        : `Mid ${formatUsd(fm.tcgplayerMid)}`;
    parts.push(`Source: ${tcgSourcePrefix} (USD) · ${tcgVal}`);
  } else if (resolvedFinish && (isFirstEditionFinish(resolvedFinish) || isUnlimitedEditionFinish(resolvedFinish))) {
    parts.push(`Source: No ${formatFinishLabel(resolvedFinish)} TCGplayer price in TCGdex — verify via TCGplayer / eBay Sold`);
    if (fm.siblingEditionRef?.usd) {
      parts.push(`${fm.siblingEditionRef.label} ref: ${formatUsd(fm.siblingEditionRef.usd)}`);
    }
  } else {
    parts.push('Source: No US TCGplayer or EU Cardmarket price found');
  }

  // Surface severe intra-TCGplayer market or active-listing buyout outliers transparently
  if (fm.marketOutlier && Number.isFinite(fm.effectiveMarketUsd) && fm.effectiveMarketUsd > 0) {
    parts.push(`⚠ Outlier guard: Market spiked vs Mid/Low (guarded ref ${formatUsd(fm.effectiveMarketUsd)})`);
  } else if (fm.listingSpikeWarning) {
    parts.push('⚠ Buyout alert: active TCGplayer listings spiked above Market');
  }

  if (hasCmEur) {
    const cmUsdVal = hasCmUsd ? fm.cardmarketTrendUsd : round2(fm.cardmarketTrendEur * fx);
    const euLabel = fm.cardmarketScope === 'reverse' ? 'EU Reverse ref' : 'EU ref';
    parts.push(`${euLabel}: ${formatEur(fm.cardmarketTrendEur)} (≈ ${formatUsd(cmUsdVal)} @ ${fx.toFixed(2)})`);
  } else if (hasBlendedCmEur) {
    const blendedUsd =
      Number.isFinite(fm.cardmarketBlendedUsd) && fm.cardmarketBlendedUsd > 0
        ? fm.cardmarketBlendedUsd
        : round2(fm.cardmarketBlendedEur * fx);
    parts.push(
      `EU blended ref (non-1st Ed.): ${formatEur(fm.cardmarketBlendedEur)} (≈ ${formatUsd(blendedUsd)} @ ${fx.toFixed(2)})`
    );
  }

  const justTcgVal = condition ? fm.justTcgByCondition?.[condition] : null;
  if (Number.isFinite(justTcgVal) && justTcgVal > 0) {
    parts.push(`Cond ${condition}: JustTCG ${formatUsd(justTcgVal)}`);
  }

  return parts.join(' · ');
}
