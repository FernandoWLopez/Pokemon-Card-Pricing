/**
 * Zero-cost Live Pricing & Fallback Engine (V6 Market Parity)
 *
 * Sources (strictly CORS-safe in browser):
 *  1. Live TCGdex API (https://api.tcgdex.net/v2/en/cards/<id>, CORS: *)
 *     -> TCGplayer USD + Cardmarket EUR prices + real card variants
 *  2. Live Frankfurter FX (https://api.frankfurter.dev/v1/latest?base=EUR&symbols=USD,CAD)
 *     -> EUR to USD & USD to CAD conversion cached 12h with fallback rates 1.08 / 1.39
 *  3. Static gzipped fallback (data/tcgcsv-fallback.json.gz) decompressed lazily
 *     via native DecompressionStream('gzip') whenever TCGdex pricing.tcgplayer is null
 *     or omits a finish present on the exact same TCGplayer product
 *  4. Optional user-supplied JustTCG API key (stored only in localStorage)
 *
 * NEVER calls tcgcsv.com or pokemontcg.io from browser JS.
 */

import {
  getCachedPrice,
  setCachedPrice,
  getCachedPricesBatch,
  setCachedPricesBatch,
  getJustTcgApiKey,
} from './storage.js?v=15';
import { formatUsd, formatEur, DEFAULT_SETTINGS } from './portfolio.js?v=15';

const TCGDEX_CARD_URL = 'https://api.tcgdex.net/v2/en/cards/';
const FX_URL = 'https://api.frankfurter.dev/v1/latest?base=EUR&symbols=USD,CAD';
const FALLBACK_GZ_URL = './data/tcgcsv-fallback.json.gz';
const FX_CACHE_KEY = 'pokescanner_eur_usd_fx_v1';
const FX_CACHE_KEY_V2 = 'pokescanner_fx_rates_v2';
const FX_TTL_MS = 12 * 60 * 60 * 1000;
const FX_FALLBACK_BACKOFF_MS = 60 * 1000;
const FX_TIMEOUT_MS = 4000;
const FETCH_TIMEOUT_MS = 8000;
const FALLBACK_FETCH_TIMEOUT_MS = 15000;
const FALLBACK_EUR_USD = 1.08;
const FALLBACK_USD_CAD = 1.39;

export const PRICING_BUNDLE_VERSION = 3;

// V5/V6 card-finishes.bin.gz bitmask layout (aligned 1:1 with build_finish_bitmask.py & scanner-engine.js)
const BIT_NORMAL = 1 << 0;
const BIT_HOLOFOIL = 1 << 1;
const BIT_REVERSE_HOLOFOIL = 1 << 2;
const BIT_FIRST_EDITION = 1 << 3;

export const FINISH_LABELS = {
  normal: 'Normal',
  holofoil: 'Holofoil',
  'reverse-holofoil': 'Reverse Holo',
  'pokeball-holofoil': 'Poké Ball Holo',
  'masterball-holofoil': 'Master Ball Holo',
  'cosmos-holofoil': 'Cosmos Holo',
  'shadowless-holofoil': 'Shadowless Holo',
  '1st-edition-holofoil': '1st Ed. Holo',
  '1st-edition-shadowless-holofoil': '1st Ed. Shadowless',
  '1st-edition': '1st Edition',
  'unlimited-holofoil': 'Unlimited Holo',
  unlimited: 'Unlimited',
};

// Standard/Unlimited prints always precede special/1st-Edition prints so unscanned or
// non-stamped cards never default to rare chase/1st-Edition prices while keeping every
// real variant 1 click away.
export const FINISH_PRIORITY = [
  'holofoil',
  'unlimited-holofoil',
  'normal',
  'unlimited',
  'reverse-holofoil',
  'pokeball-holofoil',
  'masterball-holofoil',
  'cosmos-holofoil',
  'shadowless-holofoil',
  '1st-edition-holofoil',
  '1st-edition-shadowless-holofoil',
  '1st-edition',
];

const KNOWN_FINISH_KEYS = new Set(FINISH_PRIORITY);

const FINISH_PRIORITY_RANK = Object.assign(
  Object.create(null),
  Object.fromEntries(FINISH_PRIORITY.map((key, idx) => [key, idx]))
);

const FALLBACK_STAR_RE = /[☆★]/g;
const FALLBACK_PRISM_RE = /◇/g;
const FALLBACK_MALE_RE = /♂/g;
const FALLBACK_FEMALE_RE = /♀/g;
const FALLBACK_DELTA_RE = /δ/g;
const COMBINING_MARKS_RE = /[\u0300-\u036f]/g;
const NON_ALNUM_RE = /[^a-z0-9]/g;
const STRIP_NUM_ZEROS_RE = /^([a-z]*)0+(\d+)$/;
const SET_ERA_PREFIX_RE = /^(?:sv|swsh|sm|xy|bw|hgss|dp|pl|me|sve|mee)\s*\d*(?:\.\d+)?[a-z]?\s*[:\-–]\s*/i;
const SET_EX_PREFIX_RE = /^ex\s+/i;
const SET_POKEMON_WORD_RE = /\bpokemon\b/g;
const SET_AMP_RE = /&/g;
const SET_MCDONALDS_RE = /mcdonald'?s\s+(?:collection|promos?)\s+(\d{4})/;
const TRAINER_KIT_TAIL_RE = /.*train(?:er|ing)kit\d*/;
const FINISH_SPACE_UNDERSCORE_RE = /[\s_]+/g;
const DASH_RE = /-/g;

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
  pokeball: 'pokeball-holofoil',
  pokeballholo: 'pokeball-holofoil',
  pokeballholofoil: 'pokeball-holofoil',
  pokeballpattern: 'pokeball-holofoil',
  pokeballreverse: 'pokeball-holofoil',
  pokeballreverseholo: 'pokeball-holofoil',
  pokeballreverseholofoil: 'pokeball-holofoil',
  masterball: 'masterball-holofoil',
  masterballholo: 'masterball-holofoil',
  masterballholofoil: 'masterball-holofoil',
  masterballpattern: 'masterball-holofoil',
  masterballreverse: 'masterball-holofoil',
  masterballreverseholo: 'masterball-holofoil',
  masterballreverseholofoil: 'masterball-holofoil',
  cosmos: 'cosmos-holofoil',
  cosmosholo: 'cosmos-holofoil',
  cosmosholofoil: 'cosmos-holofoil',
  shadowless: 'shadowless-holofoil',
  shadowlessholo: 'shadowless-holofoil',
  shadowlessholofoil: 'shadowless-holofoil',
  '1steditionshadowless': '1st-edition-shadowless-holofoil',
  '1steditionshadowlessholo': '1st-edition-shadowless-holofoil',
  '1steditionshadowlessholofoil': '1st-edition-shadowless-holofoil',
  firsteditionshadowless: '1st-edition-shadowless-holofoil',
  firsteditionshadowlessholo: '1st-edition-shadowless-holofoil',
  firsteditionshadowlessholofoil: '1st-edition-shadowless-holofoil',
  '1stedshadowless': '1st-edition-shadowless-holofoil',
  '1stedshadowlessholo': '1st-edition-shadowless-holofoil',
  '1stedshadowlessholofoil': '1st-edition-shadowless-holofoil',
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

let cachedFxRates = null;
let fxRatePromise = null;
let fallbackIndexPromise = null;
let fallbackIndexMap = null;
const inFlightPricing = new Map();
const cardWriteGen = new Map();

function nextCardWriteGen(cardId) {
  const next = (cardWriteGen.get(cardId) || 0) + 1;
  cardWriteGen.set(cardId, next);
  return next;
}

async function fetchWithTimeout(url, opts = {}, timeoutMs = FETCH_TIMEOUT_MS) {
  const ms = Number.isFinite(Number(timeoutMs)) && Number(timeoutMs) > 0
    ? Number(timeoutMs)
    : FETCH_TIMEOUT_MS;
  if (typeof AbortController === 'undefined') {
    return fetch(url, opts);
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  const externalSignal = opts?.signal;
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      clearTimeout(timer);
      controller.abort();
    } else if (typeof externalSignal.addEventListener === 'function') {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }
  try {
    return await fetch(url, { ...opts, signal: controller.signal });
  } finally {
    clearTimeout(timer);
    if (externalSignal && typeof externalSignal.removeEventListener === 'function') {
      externalSignal.removeEventListener('abort', onExternalAbort);
    }
  }
}

// ── FX Rates (EUR -> USD, USD <-> CAD) ──────────────────────────────────────

function isValidEurToUsd(rate) {
  const n = Number(rate);
  return Number.isFinite(n) && n > 0.5 && n < 3.0;
}

function isValidUsdToCad(rate) {
  const n = Number(rate);
  return Number.isFinite(n) && n > 0.8 && n < 2.5;
}

function isValidEurToCad(rate) {
  const n = Number(rate);
  return Number.isFinite(n) && n > 0.5 && n < 5.0;
}

function sanitizeFxRate(rate) {
  const n = Number(rate);
  return isValidEurToUsd(n) ? n : FALLBACK_EUR_USD;
}

function round4(val) {
  return Math.round(val * 10000) / 10000;
}

function toPublicFxRates(rec) {
  return {
    eurToUsd: rec.eurToUsd,
    usdToCad: rec.usdToCad,
    eurToCad: rec.eurToCad,
    isFallback: Boolean(rec.isFallback),
  };
}

function parseStoredFxV2(parsed) {
  if (!parsed || typeof parsed !== 'object') return null;
  const eurToUsd = Number(parsed.eurToUsd);
  const usdToCad = Number(parsed.usdToCad);
  if (!isValidEurToUsd(eurToUsd) || !isValidUsdToCad(usdToCad)) return null;
  const rawEurToCad = Number(parsed.eurToCad);
  const eurToCad = isValidEurToCad(rawEurToCad)
    ? round4(rawEurToCad)
    : round4(eurToUsd * usdToCad);
  const ts = Number(parsed.ts);
  return {
    eurToUsd,
    usdToCad,
    eurToCad,
    ts: Number.isFinite(ts) ? ts : 0,
  };
}

export function getCachedUsdToCadRate() {
  if (cachedFxRates && isValidUsdToCad(cachedFxRates.usdToCad)) {
    return cachedFxRates.usdToCad;
  }
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem(FX_CACHE_KEY_V2);
      if (raw) {
        const parsed = parseStoredFxV2(JSON.parse(raw));
        if (parsed) return parsed.usdToCad;
      }
    }
  } catch {
    // ignore storage errors
  }
  return FALLBACK_USD_CAD;
}

export async function getFxRates() {
  const now = Date.now();
  if (cachedFxRates && isValidEurToUsd(cachedFxRates.eurToUsd) && isValidUsdToCad(cachedFxRates.usdToCad)) {
    const ttl = cachedFxRates.isFallback ? FX_FALLBACK_BACKOFF_MS : FX_TTL_MS;
    if (now - cachedFxRates.ts < ttl) {
      return toPublicFxRates(cachedFxRates);
    }
  }
  if (fxRatePromise) return fxRatePromise;

  const prevValidInMem =
    cachedFxRates &&
    !cachedFxRates.isFallback &&
    isValidEurToUsd(cachedFxRates.eurToUsd) &&
    isValidUsdToCad(cachedFxRates.usdToCad)
      ? cachedFxRates
      : null;

  let staleStoredRates = null;
  let staleLegacyEurToUsd = null;
  try {
    if (typeof localStorage !== 'undefined') {
      const rawV2 = localStorage.getItem(FX_CACHE_KEY_V2);
      if (rawV2) {
        const parsedV2 = parseStoredFxV2(JSON.parse(rawV2));
        if (parsedV2) {
          staleStoredRates = parsedV2;
          if (parsedV2.ts > 0 && now - parsedV2.ts < FX_TTL_MS) {
            cachedFxRates = {
              eurToUsd: parsedV2.eurToUsd,
              usdToCad: parsedV2.usdToCad,
              eurToCad: parsedV2.eurToCad,
              ts: parsedV2.ts,
              isFallback: false,
            };
            return toPublicFxRates(cachedFxRates);
          }
        }
      }
      if (!staleStoredRates) {
        const rawV1 = localStorage.getItem(FX_CACHE_KEY);
        if (rawV1) {
          const parsedV1 = JSON.parse(rawV1);
          const parsedRate = Number(parsedV1?.rate);
          if (isValidEurToUsd(parsedRate)) {
            staleLegacyEurToUsd = parsedRate;
          }
        }
      }
    }
  } catch {
    // ignore
  }

  fxRatePromise = (async () => {
    try {
      const resp = await fetchWithTimeout(FX_URL, { mode: 'cors' }, FX_TIMEOUT_MS);
      if (resp.ok) {
        const data = await resp.json();
        const rawUsd = Number(data?.rates?.USD);
        const rawCad = Number(data?.rates?.CAD);
        if (isValidEurToUsd(rawUsd)) {
          const computedUsdToCad = isValidUsdToCad(rawCad / rawUsd)
            ? round4(rawCad / rawUsd)
            : null;
          const computedEurToCad = isValidEurToCad(rawCad) ? round4(rawCad) : null;
          if (computedUsdToCad != null) {
            const fetchedAt = Date.now();
            const eurToCad = computedEurToCad ?? round4(rawUsd * computedUsdToCad);
            cachedFxRates = {
              eurToUsd: rawUsd,
              usdToCad: computedUsdToCad,
              eurToCad,
              ts: fetchedAt,
              isFallback: false,
            };
            try {
              if (typeof localStorage !== 'undefined') {
                localStorage.setItem(
                  FX_CACHE_KEY_V2,
                  JSON.stringify({
                    eurToUsd: rawUsd,
                    usdToCad: computedUsdToCad,
                    eurToCad,
                    ts: fetchedAt,
                  })
                );
              }
            } catch {
              // ignore
            }
            return toPublicFxRates(cachedFxRates);
          }
          // Fresh USD returned, CAD absent/invalid -> use fallback CAD with 60s retry backoff
          const fallbackCad =
            staleStoredRates?.usdToCad ?? prevValidInMem?.usdToCad ?? FALLBACK_USD_CAD;
          cachedFxRates = {
            eurToUsd: rawUsd,
            usdToCad: fallbackCad,
            eurToCad: round4(rawUsd * fallbackCad),
            ts: Date.now(),
            isFallback: true,
          };
          return toPublicFxRates(cachedFxRates);
        }
      }
    } catch {
      // offline or transient failure -> fallback
    }

    // Prefer stale localStorage rates over hardcoded fallback, with short 60s retry backoff
    const eurToUsd =
      staleStoredRates?.eurToUsd ??
      prevValidInMem?.eurToUsd ??
      staleLegacyEurToUsd ??
      FALLBACK_EUR_USD;
    const usdToCad =
      staleStoredRates?.usdToCad ?? prevValidInMem?.usdToCad ?? FALLBACK_USD_CAD;
    const eurToCad =
      staleStoredRates?.eurToCad ?? prevValidInMem?.eurToCad ?? round4(eurToUsd * usdToCad);
    cachedFxRates = {
      eurToUsd,
      usdToCad,
      eurToCad,
      ts: Date.now(),
      isFallback: true,
    };
    return toPublicFxRates(cachedFxRates);
  })().finally(() => {
    fxRatePromise = null;
  });

  return fxRatePromise;
}

export async function getEurToUsdRate() {
  return (await getFxRates()).eurToUsd;
}

// ── Lazy Gzipped TCGCSV Static Fallback ─────────────────────────────────────

function buildFallbackMap(parsed) {
  const map = new Map();
  if (parsed && typeof parsed === 'object') {
    for (const key in parsed) {
      if (Object.prototype.hasOwnProperty.call(parsed, key)) {
        map.set(key, parsed[key]);
      }
    }
  }
  fallbackIndexMap = map;
  return map;
}

async function decodeMaybeGzipResponse(resp) {
  if (typeof resp.arrayBuffer === 'function') {
    const buf = await resp.arrayBuffer();
    const bytes = new Uint8Array(buf);
    const isGzip = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
    if (isGzip) {
      if (typeof DecompressionStream === 'undefined') {
        throw new Error('DecompressionStream unavailable for gzipped fallback index');
      }
      const bodyStream =
        typeof Blob !== 'undefined' && typeof Blob.prototype.stream === 'function'
          ? new Blob([bytes]).stream()
          : new Response(bytes).body;
      const decompressedStream = bodyStream.pipeThrough(new DecompressionStream('gzip'));
      return await new Response(decompressedStream).text();
    }
    return new TextDecoder('utf-8').decode(bytes);
  }
  return await resp.text();
}

export function releaseFallbackIndex() {
  fallbackIndexMap = null;
  fallbackIndexPromise = null;
}

export async function loadFallbackIndex() {
  if (fallbackIndexMap && fallbackIndexMap.size > 0) return fallbackIndexMap;
  if (fallbackIndexPromise) return fallbackIndexPromise;
  const p = (async () => {
    try {
      const resp = await fetchWithTimeout(FALLBACK_GZ_URL, {}, FALLBACK_FETCH_TIMEOUT_MS);
      if (!resp.ok) {
        console.warn('[pricing] Fallback index not available:', resp.status);
        if (fallbackIndexPromise === p) fallbackIndexPromise = null;
        return new Map();
      }
      const text = await decodeMaybeGzipResponse(resp);
      const map = buildFallbackMap(JSON.parse(text));
      if (map.size === 0 && fallbackIndexPromise === p) {
        fallbackIndexPromise = null;
      }
      return map;
    } catch (err) {
      console.warn('[pricing] Failed to load fallback index:', err);
      if (fallbackIndexPromise === p) fallbackIndexPromise = null;
      return new Map();
    }
  })();
  fallbackIndexPromise = p;
  return p;
}

export function normalizeFallbackName(name) {
  return String(name || '')
    .replace(FALLBACK_STAR_RE, ' star ')
    .replace(FALLBACK_PRISM_RE, ' prism star ')
    .replace(FALLBACK_MALE_RE, ' m ')
    .replace(FALLBACK_FEMALE_RE, ' f ')
    .replace(FALLBACK_DELTA_RE, '')
    .normalize('NFKD')
    .replace(COMBINING_MARKS_RE, '')
    .toLowerCase()
    .replace(NON_ALNUM_RE, '');
}

export function normalizeFallbackLocalId(localId) {
  const raw = String(localId || '').trim();
  const slashIdx = raw.indexOf('/');
  const base = slashIdx === -1 ? raw : raw.slice(0, slashIdx).trim();
  const alnum = base.toLowerCase().replace(NON_ALNUM_RE, '');
  if (!alnum) return '';
  return alnum.replace(STRIP_NUM_ZEROS_RE, '$1$2');
}

export function normalizeFallbackSet(setName) {
  let s = String(setName || '')
    .normalize('NFKD')
    .replace(COMBINING_MARKS_RE, '')
    .toLowerCase()
    .trim();
  if (!s) return '';
  // Strip era/code prefixes like 'SV03:', 'SWSH09:', 'SM -', 'XY -', 'ME01:', 'ME:', 'SV:', 'SVE:', 'MEE:', 'EX '
  s = s.replace(SET_ERA_PREFIX_RE, '');
  s = s.replace(SET_EX_PREFIX_RE, '');
  s = s.replace(SET_POKEMON_WORD_RE, '');
  s = s.replace(SET_AMP_RE, 'and');
  const mcMatch = s.match(SET_MCDONALDS_RE);
  if (mcMatch) {
    return `mcdonalds${mcMatch[1]}`;
  }
  const slug = s.replace(NON_ALNUM_RE, '');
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
    const reqTail = requestedNormSet.replace(TRAINER_KIT_TAIL_RE, '');
    if (reqTail && entryNormSet.includes(reqTail)) return true;
  }
  return false;
}

export async function lookupFallbackPrice({ name, localId, setName }) {
  const indexMap = await loadFallbackIndex();
  if (!(indexMap instanceof Map) || indexMap.size === 0) return null;

  const normName = normalizeFallbackName(name);
  const normNum = normalizeFallbackLocalId(localId);
  const rawLocal = String(localId || '');
  const slashIdx = rawLocal.indexOf('/');
  const rawAlnumNum = (slashIdx === -1 ? rawLocal : rawLocal.slice(0, slashIdx))
    .toLowerCase()
    .replace(NON_ALNUM_RE, '');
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
    for (let i = 0; i < nameVariants.length; i++) {
      const nm = nameVariants[i];
      for (let j = 0; j < numVariants.length; j++) {
        const key = `${nm}|${numVariants[j]}|${normSet}`;
        const entry = indexMap.get(key);
        if (entry) {
          return { key, entry, setMatched: true };
        }
      }
    }
  }

  // Pass 2: primary key with strict set-consistency guard whenever setName is known
  for (let i = 0; i < nameVariants.length; i++) {
    const nm = nameVariants[i];
    for (let j = 0; j < numVariants.length; j++) {
      const key = `${nm}|${numVariants[j]}`;
      const entry = indexMap.get(key);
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
    const resp = await fetchWithTimeout(
      url,
      {
        headers: {
          'X-API-Key': apiKey,
          Accept: 'application/json',
        },
      },
      FETCH_TIMEOUT_MS
    );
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
  if (val == null || val === '' || typeof val === 'boolean') return null;
  const n = Number(val);
  if (!Number.isFinite(n) || n <= 0) return null;
  const rounded = Math.round(n * 100) / 100;
  return rounded > 0 ? rounded : null;
}

function round2(val) {
  return Math.round(val * 100) / 100;
}

export function normalizeFinishKey(rawKey) {
  const s = String(rawKey || '').trim();
  if (!s) return null;
  const lower = s.toLowerCase();
  if (KNOWN_FINISH_KEYS.has(lower)) return lower;
  const dashed = lower.replace(FINISH_SPACE_UNDERSCORE_RE, '-');
  if (KNOWN_FINISH_KEYS.has(dashed)) return dashed;
  const compact = lower
    .normalize('NFKD')
    .replace(COMBINING_MARKS_RE, '')
    .replace(NON_ALNUM_RE, '');
  return FINISH_KEY_ALIASES[compact] || null;
}

export function deriveFinishesFromMask(finishMask) {
  const mask = Number(finishMask) || 0;
  if (mask <= 0) return ['holofoil'];

  const hasNormal = (mask & BIT_NORMAL) !== 0;
  const hasHolo = (mask & BIT_HOLOFOIL) !== 0;
  const hasReverse = (mask & BIT_REVERSE_HOLOFOIL) !== 0;
  const hasFirstEd = (mask & BIT_FIRST_EDITION) !== 0;

  if (!hasNormal && !hasHolo && !hasReverse) {
    return ['holofoil'];
  }

  const finishes = new Set();
  if (hasHolo) finishes.add('holofoil');
  if (hasNormal) finishes.add('normal');
  if (hasReverse) finishes.add('reverse-holofoil');
  if (hasFirstEd) {
    if (hasHolo) finishes.add('1st-edition-holofoil');
    if (hasNormal) finishes.add('1st-edition');
  }

  return Array.from(finishes).sort(
    (a, b) => (FINISH_PRIORITY_RANK[a] ?? 99) - (FINISH_PRIORITY_RANK[b] ?? 99)
  );
}

function isFirstEditionFinish(finish) {
  return finish === '1st-edition-holofoil' || finish === '1st-edition';
}

function isUnlimitedEditionFinish(finish) {
  return finish === 'unlimited-holofoil' || finish === 'unlimited';
}

function isSpecialVariantFinish(finish) {
  return (
    finish === 'pokeball-holofoil' ||
    finish === 'masterball-holofoil' ||
    finish === 'cosmos-holofoil' ||
    finish === 'shadowless-holofoil' ||
    finish === '1st-edition-shadowless-holofoil'
  );
}

export function analyzeTcgplayerOutliers(tcgData, cmUsd = null) {
  const market = toPosNum(tcgData?.tcgplayerMarket ?? tcgData?.marketPrice);
  const low = toPosNum(tcgData?.tcgplayerLow ?? tcgData?.lowPrice);
  const mid = toPosNum(tcgData?.tcgplayerMid ?? tcgData?.midPrice);
  const high = toPosNum(tcgData?.tcgplayerHigh ?? tcgData?.highPrice);
  const cmUsdNum = toPosNum(cmUsd);

  let marketOutlier = false;
  let listingSpikeWarning = false;
  let highAskOutlier = false;
  let hpDragWarning = false;
  let hpAdjustedNmUsd = null;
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

  // 4. HP/DMG last-sold drag: Market depressed well below active Mid/Low or Cardmarket EU
  if (
    market != null &&
    mid != null &&
    market >= 2.0 &&
    market < 0.65 * mid &&
    ((low != null && low >= market * 1.15) ||
      (cmUsdNum != null && cmUsdNum >= market * 1.35))
  ) {
    const anchor = Math.max(
      low ?? 0,
      cmUsdNum != null ? cmUsdNum * 1.05 : 0,
      market * 1.25
    );
    const cand = round2(Math.min(mid, anchor));
    if (cand > market * 1.05) {
      hpDragWarning = true;
      hpAdjustedNmUsd = cand;
      reasons.push(
        `Market (${formatUsd(market)}) may reflect HP/DMG sales vs active comps (NM est. ${formatUsd(cand)})`
      );
    }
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
    buyoutWarning: marketOutlier || listingSpikeWarning,
    marketOutlier,
    listingSpikeWarning,
    highAskOutlier,
    hpDragWarning,
    hpAdjustedNmUsd,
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

function parsePositiveId(val) {
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? n : null;
}

function parseTcgPriceBucket(val, fallbackPid = null) {
  if (!val || typeof val !== 'object') return null;
  const market = toPosNum(val.marketPrice);
  const low = toPosNum(val.lowPrice);
  const mid = toPosNum(val.midPrice);
  const high = toPosNum(val.highPrice);
  const directLow = toPosNum(val.directLowPrice);
  const pid = parsePositiveId(val.productId) ?? parsePositiveId(fallbackPid);
  if (market == null && low == null && mid == null) return null;
  return {
    tcgplayerMarket: market,
    tcgplayerLow: low,
    tcgplayerMid: mid,
    tcgplayerHigh: high,
    tcgplayerDirectLow: directLow,
    tcgplayerProductId: pid,
  };
}

function hasCardmarketValues(cm) {
  return (
    cm != null &&
    typeof cm === 'object' &&
    (toPosNum(cm.trend) != null ||
      toPosNum(cm.avg30) != null ||
      toPosNum(cm.low) != null ||
      toPosNum(cm['trend-holo']) != null ||
      toPosNum(cm['avg30-holo']) != null ||
      toPosNum(cm['low-holo']) != null)
  );
}

function extractVariantTcgEntry(rawVariantTcg, specialFinish, thirdPartyPid = null) {
  const fallbackPid = parsePositiveId(thirdPartyPid);
  if (!rawVariantTcg || typeof rawVariantTcg !== 'object') {
    return { tcgRec: null, productId: fallbackPid };
  }

  let discoveredPid = fallbackPid;
  const preferredKeys = [
    specialFinish,
    'holofoil',
    'reverse-holofoil',
    'reverseHolofoil',
    'normal',
  ];

  for (const key of preferredKeys) {
    if (!key || !Object.prototype.hasOwnProperty.call(rawVariantTcg, key)) continue;
    const bucket = rawVariantTcg[key];
    if (!bucket || typeof bucket !== 'object') continue;
    const bPid = parsePositiveId(bucket.productId);
    if (bPid && !discoveredPid) discoveredPid = bPid;
    const parsed = parseTcgPriceBucket(bucket, discoveredPid);
    if (parsed) {
      return { tcgRec: parsed, productId: parsed.tcgplayerProductId ?? discoveredPid };
    }
  }

  for (const val of Object.values(rawVariantTcg)) {
    if (!val || typeof val !== 'object') continue;
    const bPid = parsePositiveId(val.productId);
    if (bPid && !discoveredPid) discoveredPid = bPid;
    const parsed = parseTcgPriceBucket(val, discoveredPid);
    if (parsed) {
      return { tcgRec: parsed, productId: parsed.tcgplayerProductId ?? discoveredPid };
    }
  }

  return { tcgRec: null, productId: discoveredPid };
}

export function extractVariantsDetailedPricing(variantsDetailed) {
  const allEntries = Array.isArray(variantsDetailed)
    ? variantsDetailed.filter((v) => v && typeof v === 'object')
    : [];
  const curated = allEntries.filter((v) => v.variantId !== 'generated');
  const standardCurated = curated.filter(
    (v) => !v.size || String(v.size).trim().toLowerCase() === 'standard'
  );
  const activeEntries = standardCurated.length > 0 ? standardCurated : curated;
  const hasCuratedVariantsDetailed = standardCurated.length > 0;

  const variantTcgMap = {};
  const variantCardmarketMap = {};
  const variantProductIdMap = {};
  const curatedSpecialFinishes = [];
  const seenSpecial = new Set();

  let vdHasPlainReverse = false;
  let vdHasPlainHolo = false;
  let vdHasPlainNormal = false;
  let vdHasNonShadowlessFirstEd = false;

  for (const v of activeEntries) {
    const foil = typeof v.foil === 'string' ? v.foil.trim().toLowerCase() : '';
    const subtype = typeof v.subtype === 'string' ? v.subtype.trim().toLowerCase() : '';
    const type = typeof v.type === 'string' ? v.type.trim().toLowerCase() : '';
    const hasFirstEdStamp =
      Array.isArray(v.stamp) &&
      v.stamp.some((s) => typeof s === 'string' && s.trim().toLowerCase() === '1st-edition');

    if (type === 'reverse' && !foil) {
      vdHasPlainReverse = true;
    } else if (type === 'holo' && !foil && subtype !== 'shadowless') {
      vdHasPlainHolo = true;
    } else if (type === 'normal' && !foil && subtype !== 'shadowless') {
      vdHasPlainNormal = true;
    }
    if (hasFirstEdStamp && subtype !== 'shadowless') {
      vdHasNonShadowlessFirstEd = true;
    }

    let specialFinish = null;
    if (foil === 'pokeball') {
      specialFinish = 'pokeball-holofoil';
    } else if (foil === 'masterball') {
      specialFinish = 'masterball-holofoil';
    } else if (foil === 'cosmos') {
      specialFinish = 'cosmos-holofoil';
    } else if (subtype === 'shadowless') {
      const isHoloOrUnset = !type || type === 'holo';
      if (hasFirstEdStamp) {
        specialFinish = isHoloOrUnset ? '1st-edition-shadowless-holofoil' : '1st-edition';
      } else if (isHoloOrUnset) {
        specialFinish = 'shadowless-holofoil';
      }
    }

    if (!specialFinish) continue;

    if (!seenSpecial.has(specialFinish)) {
      seenSpecial.add(specialFinish);
      curatedSpecialFinishes.push(specialFinish);
    }

    const thirdPartyPid = parsePositiveId(v.thirdParty?.tcgplayer);
    const { tcgRec, productId } = extractVariantTcgEntry(
      v.pricing?.tcgplayer,
      specialFinish,
      thirdPartyPid
    );
    if (tcgRec && !variantTcgMap[specialFinish]) {
      variantTcgMap[specialFinish] = tcgRec;
    }
    if (productId && !variantProductIdMap[specialFinish]) {
      variantProductIdMap[specialFinish] = productId;
    }

    const rawCm = v.pricing?.cardmarket;
    if (rawCm && typeof rawCm === 'object' && hasCardmarketValues(rawCm) && !variantCardmarketMap[specialFinish]) {
      variantCardmarketMap[specialFinish] = rawCm;
    }
  }

  return {
    variantTcgMap,
    variantCardmarketMap,
    variantProductIdMap,
    curatedSpecialFinishes,
    hasCuratedVariantsDetailed,
    vdHasPlainReverse,
    vdHasPlainHolo,
    vdHasPlainNormal,
    vdHasNonShadowlessFirstEd,
  };
}

function inspectVariantsDetailed(variantsDetailed) {
  const vd = Array.isArray(variantsDetailed)
    ? variantsDetailed.filter((v) => v && typeof v === 'object')
    : [];
  const vdFirstEd = vd.some((v) => Array.isArray(v.stamp) && v.stamp.includes('1st-edition'));
  const vdGeneratedOnly = vd.length > 0 && vd.every((v) => v.variantId === 'generated');
  return { vdFirstEd, vdGeneratedOnly };
}

function deriveAvailableFinishes(
  variants,
  tcgMap,
  cardmarket,
  {
    variantsDetailed = null,
    finishMask = 0,
    curatedSpecialFinishes = null,
    hasCuratedVariantsDetailed: hasCuratedArg = null,
    vdHasPlainReverse: vdPlainRevArg = null,
    vdHasPlainHolo: vdPlainHoloArg = null,
    vdHasPlainNormal: vdPlainNormArg = null,
    vdHasNonShadowlessFirstEd: vdNonShadFirstEdArg = null,
  } = {}
) {
  const finishes = new Set(Object.keys(tcgMap));
  const hasLiveTcg = finishes.size > 0;
  const mask = Number(finishMask) || 0;
  const { vdFirstEd, vdGeneratedOnly } = inspectVariantsDetailed(variantsDetailed);

  let hasCurated = hasCuratedArg;
  let vdHasPlainReverse = vdPlainRevArg;
  let vdHasPlainHolo = vdPlainHoloArg;
  let vdHasPlainNormal = vdPlainNormArg;
  let vdHasNonShadowlessFirstEd = vdNonShadFirstEdArg;
  let specialFinishes = curatedSpecialFinishes;

  if (
    hasCurated == null ||
    vdHasPlainReverse == null ||
    vdHasPlainHolo == null ||
    vdHasPlainNormal == null ||
    vdHasNonShadowlessFirstEd == null ||
    specialFinishes == null
  ) {
    const vdInfo = extractVariantsDetailedPricing(variantsDetailed);
    if (hasCurated == null) hasCurated = vdInfo.hasCuratedVariantsDetailed;
    if (vdHasPlainReverse == null) vdHasPlainReverse = vdInfo.vdHasPlainReverse;
    if (vdHasPlainHolo == null) vdHasPlainHolo = vdInfo.vdHasPlainHolo;
    if (vdHasPlainNormal == null) vdHasPlainNormal = vdInfo.vdHasPlainNormal;
    if (vdHasNonShadowlessFirstEd == null) {
      vdHasNonShadowlessFirstEd = vdInfo.vdHasNonShadowlessFirstEd;
    }
    if (specialFinishes == null) specialFinishes = vdInfo.curatedSpecialFinishes;
  }

  if (Array.isArray(specialFinishes)) {
    for (const sf of specialFinishes) {
      if (KNOWN_FINISH_KEYS.has(sf)) finishes.add(sf);
    }
  }

  const curatedVariants = variants && typeof variants === 'object' && !vdGeneratedOnly ? variants : null;

  const hasReverseCm =
    toPosNum(cardmarket?.['trend-holo']) != null || toPosNum(cardmarket?.['avg30-holo']) != null;

  // Reverse Holo: when curated variants_detailed exists, trust its explicit plain-reverse
  // presence so noisy bitmasks never inject bogus reverse options onto EX/IR/SIR holos.
  const supportsReverse = hasCurated
    ? Boolean(vdHasPlainReverse)
    : Boolean(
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
  const hasFirstEd = hasCurated
    ? Boolean(vdHasNonShadowlessFirstEd)
    : Boolean(variants?.firstEdition || vdFirstEd || (mask & BIT_FIRST_EDITION));

  const isHoloCard = Boolean(
    finishes.has('holofoil') ||
      finishes.has('unlimited-holofoil') ||
      finishes.has('1st-edition-holofoil') ||
      curatedVariants?.holo ||
      (!hasCurated && (mask & BIT_HOLOFOIL))
  );
  const isNormalCard = Boolean(
    finishes.has('normal') ||
      finishes.has('unlimited') ||
      finishes.has('1st-edition') ||
      curatedVariants?.normal ||
      (!hasCurated && (mask & BIT_NORMAL))
  );

  if (hasFirstEd) {
    if (
      isHoloCard &&
      !finishes.has('1st-edition-holofoil') &&
      !finishes.has('1st-edition-shadowless-holofoil')
    ) {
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

  // When curated variants_detailed exists with zero live TCGplayer entries, surface its plain base finishes
  if (hasCurated && !hasLiveTcg) {
    if (vdHasPlainHolo) finishes.add('holofoil');
    if (vdHasPlainNormal) finishes.add('normal');
    if (vdHasPlainReverse) finishes.add('reverse-holofoil');
  }

  // Only synthesize base normal/holofoil finishes when TCGplayer and curated variants gave zero finish keys
  // (prevents synthetic TCGdex placeholders like bwp-BW38 normal:true from polluting promo options)
  if (finishes.size === 0) {
    if (mask > 0) {
      for (const f of deriveFinishesFromMask(mask)) {
        finishes.add(f);
      }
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

  const ordered = Array.from(finishes).sort(
    (a, b) => (FINISH_PRIORITY_RANK[a] ?? 99) - (FINISH_PRIORITY_RANK[b] ?? 99)
  );

  // Prefer the first finish (in Standard/Unlimited-first priority order) that actually has TCGplayer pricing
  const defaultFinish = ordered.find((f) => Boolean(tcgMap[f])) || ordered[0];
  return { availableFinishes: ordered, defaultFinish };
}

function findSiblingEditionRef(finish, allTcgMap) {
  if (!allTcgMap || typeof allTcgMap !== 'object') return null;
  let candidates = [];
  if (finish === '1st-edition-holofoil') {
    candidates = ['unlimited-holofoil', 'holofoil'];
  } else if (finish === '1st-edition-shadowless-holofoil') {
    candidates = ['shadowless-holofoil', 'unlimited-holofoil', 'holofoil'];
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
  allTcgMap = null,
  { variantCardmarket = null } = {}
) {
  const fx = sanitizeFxRate(eurToUsd);
  const isReverse = finish === 'reverse-holofoil';
  const isFirstEd = isFirstEditionFinish(finish);
  const isSpecialBall = finish === 'pokeball-holofoil' || finish === 'masterball-holofoil';
  const isSpecialVariant = isSpecialVariantFinish(finish);
  const hasDedicatedCm = variantCardmarket != null && hasCardmarketValues(variantCardmarket);

  // Cardmarket API semantics:
  // - When a variant has its own dedicated Cardmarket object in `variants_detailed`
  //   (e.g. Poké Ball, Master Ball, Shadowless, 1st Ed. Shadowless, Cosmos), read directly
  //   from that variant's object (preferring `trend-holo` > `trend` for Poké/Master Ball).
  // - Otherwise, top-level Cardmarket metrics:
  //   - `trend`, `avg30`, `low`: primary printing (non-reverse Holo or Normal, predominantly Unlimited)
  //   - `trend-holo`, `avg30-holo`, `low-holo`: Reverse Holo printing ONLY
  //   - Cardmarket summary metrics do NOT separate 1st Edition from Unlimited, so for blended
  //     top-level 1st-Edition finishes we NEVER populate `cardmarketTrendUsd` (preventing silent
  //     Unlimited-as-1st-Ed substitution in portfolio.js and false buyout-spread alerts); instead we
  //     expose the blended EU figure strictly as labeled reference metadata.
  let cmTrendEur = null;
  let cmAvg30Eur = null;
  let cmLowEur = null;
  let cardmarketBlendedEur = null;
  let cardmarketBlendedUsd = null;
  let cardmarketScope = 'none';

  if (hasDedicatedCm) {
    if (isSpecialBall) {
      cmTrendEur = toPosNum(variantCardmarket['trend-holo']) ?? toPosNum(variantCardmarket.trend);
      cmAvg30Eur = toPosNum(variantCardmarket['avg30-holo']) ?? toPosNum(variantCardmarket.avg30);
      cmLowEur = toPosNum(variantCardmarket['low-holo']) ?? toPosNum(variantCardmarket.low);
    } else {
      cmTrendEur = toPosNum(variantCardmarket.trend) ?? toPosNum(variantCardmarket['trend-holo']);
      cmAvg30Eur = toPosNum(variantCardmarket.avg30) ?? toPosNum(variantCardmarket['avg30-holo']);
      cmLowEur = toPosNum(variantCardmarket.low) ?? toPosNum(variantCardmarket['low-holo']);
    }
    cardmarketScope =
      cmTrendEur != null || cmAvg30Eur != null || cmLowEur != null ? 'variant-dedicated' : 'none';
  } else if (isFirstEd) {
    cardmarketBlendedEur = toPosNum(cardmarket?.trend);
    cardmarketBlendedUsd = cardmarketBlendedEur != null ? round2(cardmarketBlendedEur * fx) : null;
    cardmarketScope = cardmarketBlendedEur != null ? 'blended-non-edition' : 'none';
  } else if (isSpecialVariant) {
    // Never borrow top-level base/unlimited Cardmarket prices for unpriced special variants
    cardmarketScope = 'none';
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
  const outliers = analyzeTcgplayerOutliers(tcgData, cmTrendUsd ?? cmAvg30Usd);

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
  if (!tcgData && !hasDedicatedCm && (isFirstEd || isUnlimitedEditionFinish(finish))) {
    siblingEditionRef = findSiblingEditionRef(finish, allTcgMap);
    const sibPart = siblingEditionRef
      ? ` (${siblingEditionRef.label} ref: ${formatUsd(siblingEditionRef.usd)})`
      : '';
    pricingNote = `No ${formatFinishLabel(finish)} price in TCGdex/TCGplayer${sibPart} — verify exact edition via TCGplayer / eBay Sold`;
  } else if (outliers.marketOutlier) {
    pricingNote = `Outlier guard: ${outliers.outlierReason} (guarded ref ${formatUsd(outliers.effectiveTcgUsd)})`;
  } else if (outliers.listingSpikeWarning) {
    pricingNote = `Buyout/thin-supply alert: ${outliers.outlierReason}`;
  } else if (outliers.hpDragWarning) {
    pricingNote = `HP/DMG drag alert: ${outliers.outlierReason}`;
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
    hpDragWarning: outliers.hpDragWarning,
    hpAdjustedNmUsd: outliers.hpAdjustedNmUsd,
    outlierReason: outliers.outlierReason,
    pricingNote,
    siblingEditionRef,
    finishPricingAvailable,
  };
}

// ── Public Main Entrypoint ──────────────────────────────────────────────────

async function fetchCardPricingUncached(card, cardId, { writeCache = true, gen = null } = {}) {
  const [rawEurToUsd, tcgdexRes] = await Promise.all([
    getEurToUsdRate(),
    fetchTcgdexCard(cardId),
  ]);
  const eurToUsd = sanitizeFxRate(rawEurToUsd);
  const tcgdexData = tcgdexRes?.data ?? null;
  const transientError = Boolean(tcgdexRes?.transientError);

  const variants = tcgdexData?.variants || null;
  const variantsDetailed = tcgdexData?.variants_detailed || null;
  const finishMask = Number(card?.finishMask) || 0;
  const rawTcgplayer = tcgdexData?.pricing?.tcgplayer || null;
  const rawCardmarket = tcgdexData?.pricing?.cardmarket || null;

  let { map: tcgMap, topProductId } = extractTcgplayerMap(rawTcgplayer);
  const {
    variantTcgMap,
    variantCardmarketMap,
    variantProductIdMap,
    curatedSpecialFinishes,
    hasCuratedVariantsDetailed,
    vdHasPlainReverse,
    vdHasPlainHolo,
    vdHasPlainNormal,
    vdHasNonShadowlessFirstEd,
  } = extractVariantsDetailedPricing(variantsDetailed);

  // Merge dedicated per-variant live TCGplayer pricing (never overwrite already-present live keys)
  let hasLiveVariantTcg = false;
  for (const [specialFinish, vRec] of Object.entries(variantTcgMap)) {
    if (!tcgMap[specialFinish]) {
      tcgMap[specialFinish] = vRec;
      hasLiveVariantTcg = true;
      if (!topProductId && vRec.tcgplayerProductId) {
        topProductId = vRec.tcgplayerProductId;
      }
    }
  }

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
    const expectsReverse = hasCuratedVariantsDetailed
      ? Boolean(vdHasPlainReverse)
      : Boolean((!vdGeneratedOnly && variants?.reverse) || (finishMask & BIT_REVERSE_HOLOFOIL));
    const expectsFirstEd = hasCuratedVariantsDetailed
      ? Boolean(vdHasNonShadowlessFirstEd)
      : Boolean(variants?.firstEdition || vdFirstEd || (finishMask & BIT_FIRST_EDITION));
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

  if (hasLiveVariantTcg) {
    tcgplayerSource = 'tcgdex-live';
  }

  const hasTopCardmarket =
    rawCardmarket != null &&
    (toPosNum(rawCardmarket.trend) != null ||
      toPosNum(rawCardmarket.avg30) != null ||
      toPosNum(rawCardmarket['trend-holo']) != null ||
      toPosNum(rawCardmarket['avg30-holo']) != null);
  const hasVariantCardmarket = Object.values(variantCardmarketMap).some(
    (cm) =>
      cm != null &&
      (toPosNum(cm.trend) != null ||
        toPosNum(cm.avg30) != null ||
        toPosNum(cm['trend-holo']) != null ||
        toPosNum(cm['avg30-holo']) != null)
  );
  const cardmarketSource = hasTopCardmarket || hasVariantCardmarket ? 'tcgdex-live' : 'none';

  // Optional JustTCG condition pricing if user configured an API key
  const justTcgRes = await fetchJustTcgConditions(topProductId);

  const { availableFinishes, defaultFinish } = deriveAvailableFinishes(
    variants,
    tcgMap,
    rawCardmarket,
    {
      variantsDetailed,
      finishMask,
      curatedSpecialFinishes,
      hasCuratedVariantsDetailed,
      vdHasPlainReverse,
      vdHasPlainHolo,
      vdHasPlainNormal,
      vdHasNonShadowlessFirstEd,
    }
  );

  const byFinish = {};
  for (const finish of availableFinishes) {
    const finishFallbackPid =
      variantProductIdMap[finish] ?? (isSpecialVariantFinish(finish) ? null : topProductId);
    byFinish[finish] = buildFinishRecord(
      finish,
      tcgMap[finish] || null,
      rawCardmarket,
      eurToUsd,
      finishFallbackPid,
      justTcgRes.byFinish,
      tcgMap,
      { variantCardmarket: variantCardmarketMap[finish] || null }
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

  const liveFailed = !tcgdexData;
  const hasAnyPrice =
    tcgplayerSource !== 'none' || cardmarketSource !== 'none' || justTcgRes.byFinish != null;
  const shouldCache = !transientError && !(liveFailed && !hasAnyPrice);

  if (writeCache && shouldCache && (gen == null || cardWriteGen.get(cardId) === gen)) {
    try {
      await setCachedPrice(cardId, bundle);
    } catch {
      // ignore IDB cache write failure
    }
  }
  return { bundle, shouldCache };
}

export async function fetchCardPricing(card, { forceRefresh = false } = {}) {
  const cardId = card?.id || card?.cardId;
  if (!cardId) {
    throw new Error('fetchCardPricing requires a card with id/cardId');
  }

  const forceKey = `${cardId}:1`;
  const normalKey = `${cardId}:0`;

  // In-flight request deduplication: share concurrent fetches for the same card
  if (inFlightPricing.has(forceKey)) {
    return inFlightPricing.get(forceKey);
  }
  if (!forceRefresh && inFlightPricing.has(normalKey)) {
    return inFlightPricing.get(normalKey);
  }

  const key = forceRefresh ? forceKey : normalKey;
  if (forceRefresh) {
    inFlightPricing.delete(normalKey);
  }
  const gen = nextCardWriteGen(cardId);
  const promise = (async () => {
    if (!forceRefresh) {
      try {
        const cached = await getCachedPrice(cardId);
        if (cached && Number(cached.pricingVersion) >= PRICING_BUNDLE_VERSION) {
          return cached;
        }
      } catch {
        // ignore IDB cache read error and proceed with live fetch
      }
    }
    const res = await fetchCardPricingUncached(card, cardId, { writeCache: true, gen });
    return res.bundle;
  })().finally(() => {
    if (inFlightPricing.get(key) === promise) {
      inFlightPricing.delete(key);
    }
  });

  inFlightPricing.set(key, promise);
  return promise;
}

/**
 * Batch pricing loader using single-transaction IndexedDB cache reads/writes
 * and bounded concurrent deduplicated live fetches for cache misses.
 * @param {Array<object>} cards
 * @param {{ forceRefresh?: boolean, concurrency?: number }} [opts]
 * @returns {Promise<Map<string, object>>} Map of cardId -> pricingBundle
 */
export async function fetchCardPricingBatch(
  cards,
  { forceRefresh = false, concurrency = 4, onProgress = null } = {}
) {
  const results = new Map();
  if (!Array.isArray(cards) || cards.length === 0) return results;

  const uniqueCards = [];
  const seenIds = new Set();
  for (let i = 0; i < cards.length; i++) {
    const card = cards[i];
    const cardId = card?.id || card?.cardId;
    if (!cardId || seenIds.has(cardId)) continue;
    seenIds.add(cardId);
    uniqueCards.push({ card, cardId });
  }
  if (uniqueCards.length === 0) return results;

  let cachedMap = null;
  if (!forceRefresh && typeof getCachedPricesBatch === 'function') {
    try {
      cachedMap = await getCachedPricesBatch(uniqueCards.map((c) => c.cardId));
    } catch {
      cachedMap = null;
    }
  }

  const misses = [];
  for (let i = 0; i < uniqueCards.length; i++) {
    const entry = uniqueCards[i];
    const hit = cachedMap ? cachedMap.get(entry.cardId) : null;
    if (hit && Number(hit.pricingVersion) >= PRICING_BUNDLE_VERSION) {
      results.set(entry.cardId, hit);
    } else {
      misses.push(entry);
    }
  }

  if (misses.length === 0) {
    if (typeof onProgress === 'function') {
      try {
        onProgress(uniqueCards.length, uniqueCards.length);
      } catch {
        // ignore progress listener errors
      }
    }
    return results;
  }

  let completedCount = uniqueCards.length - misses.length;
  const emitBatchProgress = () => {
    completedCount += 1;
    if (typeof onProgress === 'function') {
      try {
        onProgress(Math.min(completedCount, uniqueCards.length), uniqueCards.length);
      } catch {
        // ignore progress listener errors
      }
    }
  };
  if (completedCount > 0 && typeof onProgress === 'function') {
    try {
      onProgress(completedCount, uniqueCards.length);
    } catch {
      // ignore progress listener errors
    }
  }

  const freshToCache = [];
  const rawConcurrency = Number(concurrency);
  const clampedConcurrency = Number.isFinite(rawConcurrency)
    ? Math.max(1, Math.min(6, Math.trunc(rawConcurrency)))
    : 4;
  const workerCount = Math.max(1, Math.min(clampedConcurrency, misses.length));
  let cursor = 0;

  const runWorker = async () => {
    while (cursor < misses.length) {
      const idx = cursor++;
      const { card, cardId } = misses[idx];
      const forceKey = `${cardId}:1`;
      const normalKey = `${cardId}:0`;
      const existing = inFlightPricing.get(forceKey) || (!forceRefresh ? inFlightPricing.get(normalKey) : null);
      if (existing) {
        try {
          const bundle = await existing;
          if (bundle) results.set(cardId, bundle);
        } catch {
          // ignore individual failure in batch
        }
        continue;
      }

      const key = forceRefresh ? forceKey : normalKey;
      if (forceRefresh) {
        inFlightPricing.delete(normalKey);
      }
      const gen = nextCardWriteGen(cardId);
      let cacheEligible = false;
      const promise = fetchCardPricingUncached(card, cardId, { writeCache: false, gen })
        .then((res) => {
          cacheEligible = Boolean(res?.shouldCache);
          return res?.bundle || null;
        })
        .finally(() => {
          if (inFlightPricing.get(key) === promise) {
            inFlightPricing.delete(key);
          }
        });
      inFlightPricing.set(key, promise);

      try {
        const bundle = await promise;
        if (bundle) {
          results.set(cardId, bundle);
          if (cacheEligible && cardWriteGen.get(cardId) === gen) {
            freshToCache.push({ cardId, bundle, gen });
          }
        }
      } catch {
        // ignore individual failure in batch
      } finally {
        emitBatchProgress();
      }
    }
  };

  await Promise.all(Array.from({ length: workerCount }, runWorker));

  const toWrite = freshToCache.filter((entry) => cardWriteGen.get(entry.cardId) === entry.gen);
  if (toWrite.length > 0 && typeof setCachedPricesBatch === 'function') {
    try {
      await setCachedPricesBatch(toWrite);
    } catch {
      // ignore IDB cache write failure
    }
  }
  return results;
}

async function fetchTcgdexCard(cardId) {
  try {
    const resp = await fetchWithTimeout(
      `${TCGDEX_CARD_URL}${encodeURIComponent(cardId)}`,
      { mode: 'cors' },
      FETCH_TIMEOUT_MS
    );
    if (!resp.ok) {
      const transientError = resp.status === 429 || resp.status >= 500;
      return { data: null, transientError };
    }
    const data = await resp.json();
    return { data, transientError: false };
  } catch {
    return { data: null, transientError: true };
  }
}

export function formatFinishLabel(finish) {
  const norm = normalizeFinishKey(finish);
  if (norm && FINISH_LABELS[norm]) return FINISH_LABELS[norm];
  return FINISH_LABELS[finish] || String(finish || 'Standard').replace(DASH_RE, ' ');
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

  const hasCmTrendEur = Number.isFinite(fm.cardmarketTrendEur) && fm.cardmarketTrendEur > 0;
  const hasCmTrendUsd = Number.isFinite(fm.cardmarketTrendUsd) && fm.cardmarketTrendUsd > 0;
  const hasCmAvg30Eur = Number.isFinite(fm.cardmarketAvg30Eur) && fm.cardmarketAvg30Eur > 0;
  const hasCmAvg30Usd = Number.isFinite(fm.cardmarketAvg30Usd) && fm.cardmarketAvg30Usd > 0;
  const hasCmEur = hasCmTrendEur || hasCmAvg30Eur;
  const hasCmUsd = hasCmTrendUsd || hasCmAvg30Usd;
  const useAvg30Fallback = !hasCmTrendEur && !hasCmTrendUsd && (hasCmAvg30Eur || hasCmAvg30Usd);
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
    const metricLabel = useAvg30Fallback ? '30d Avg' : 'Trend';
    parts.push(`Source: Cardmarket${scopeTag} ${metricLabel}${fbTag} (EUR→USD)`);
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

  if (hasCmTrendEur) {
    const cmUsdVal = hasCmTrendUsd ? fm.cardmarketTrendUsd : round2(fm.cardmarketTrendEur * fx);
    const euLabel = fm.cardmarketScope === 'reverse' ? 'EU Reverse ref' : 'EU ref';
    parts.push(`${euLabel}: ${formatEur(fm.cardmarketTrendEur)} (≈ ${formatUsd(cmUsdVal)} @ ${fx.toFixed(2)})`);
  } else if (hasCmAvg30Eur) {
    const cmUsdVal = hasCmAvg30Usd ? fm.cardmarketAvg30Usd : round2(fm.cardmarketAvg30Eur * fx);
    const euLabel = fm.cardmarketScope === 'reverse' ? 'EU Reverse 30d ref' : 'EU 30d ref';
    parts.push(`${euLabel}: ${formatEur(fm.cardmarketAvg30Eur)} (≈ ${formatUsd(cmUsdVal)} @ ${fx.toFixed(2)})`);
  } else if (hasCmAvg30Usd) {
    const euLabel = fm.cardmarketScope === 'reverse' ? 'EU Reverse 30d ref' : 'EU 30d ref';
    parts.push(`${euLabel}: ${formatUsd(fm.cardmarketAvg30Usd)}`);
  } else if (hasCmTrendUsd) {
    const euLabel = fm.cardmarketScope === 'reverse' ? 'EU Reverse ref' : 'EU ref';
    parts.push(`${euLabel}: ${formatUsd(fm.cardmarketTrendUsd)}`);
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

const RECOMMENDED_PLATFORM_KEYS = [
  'tcgplayerMarket',
  'tcgplayerLow',
  'tcgplayerMid',
  'cardmarketTrendUsd',
  'cardmarketAvg30Usd',
];

/**
 * Recommends a single best USD price, concise basis label, rationale, and range
 * for the selected finish, condition, settings, and quantity.
 */
export function recommendBestPrice(
  pricingBundle,
  finish,
  condition = 'NM',
  settings = DEFAULT_SETTINGS,
  qty = 1
) {
  const emptyResult = {
    hasPrice: false,
    bestUnitUsd: null,
    bestTotalUsd: null,
    basisLabel: 'No Data',
    rationale: 'No live price — check links below',
    rangeText: '—',
    lowUsd: null,
    midUsd: null,
    euUsd: null,
    euEur: null,
    guarded: false,
    hpDragGuarded: false,
    rawTcgMarketUsd: null,
    buyoutWarning: false,
    spreadWarning: false,
  };

  if (!pricingBundle || !pricingBundle.byFinish) {
    return emptyResult;
  }

  const { key: resolvedFinish, fm } = resolveStripFinishRecord(pricingBundle, finish);
  if (!fm) {
    return emptyResult;
  }

  const rawCondMult =
    settings?.conditionMultipliers?.[condition] ??
    DEFAULT_SETTINGS.conditionMultipliers?.[condition] ??
    1.0;
  const condMult =
    Number.isFinite(Number(rawCondMult)) && Number(rawCondMult) >= 0
      ? Number(rawCondMult)
      : 1.0;
  const safeQty = Math.max(1, Math.trunc(Number(qty) || 1));
  const fx = sanitizeFxRate(pricingBundle.eurToUsd);

  const rawJustTcg = fm.justTcgByCondition?.[condition];
  const justTcgExact =
    Number.isFinite(rawJustTcg) && rawJustTcg > 0 ? rawJustTcg : null;

  const supplemented = pricingBundle.fallbackMeta?.supplementedFinishes || [];
  const tcgIsFallback =
    pricingBundle.sources?.tcgplayer === 'tcgcsv-fallback' ||
    (resolvedFinish && supplemented.includes(resolvedFinish));

  const tcgMkt = toPosNum(fm.tcgplayerMarket);
  const tcgLow = toPosNum(fm.tcgplayerLow);
  const tcgMid = toPosNum(fm.tcgplayerMid);
  const cmTrendEur = toPosNum(fm.cardmarketTrendEur);
  const cmAvg30Eur = toPosNum(fm.cardmarketAvg30Eur);
  const cmTrendUsd = toPosNum(fm.cardmarketTrendUsd);
  const cmAvg30Usd = toPosNum(fm.cardmarketAvg30Usd);
  const cmEur = cmTrendEur ?? cmAvg30Eur;
  const cmUsd =
    cmTrendUsd ??
    (cmTrendEur != null ? round2(cmTrendEur * fx) : null) ??
    cmAvg30Usd ??
    (cmAvg30Eur != null ? round2(cmAvg30Eur * fx) : null);

  const active = settings?.activePlatforms || DEFAULT_SETTINGS.activePlatforms;
  const basisMode = settings?.basisMode || 'blendedAvg';
  const activeVals = [];
  const usedActiveKeys = [];
  for (let i = 0; i < RECOMMENDED_PLATFORM_KEYS.length; i++) {
    const k = RECOMMENDED_PLATFORM_KEYS[i];
    if (!active[k]) continue;
    let v = toPosNum(fm[k]);
    if (v == null) {
      if (k === 'cardmarketTrendUsd' && cmTrendEur != null) {
        v = round2(cmTrendEur * fx);
      } else if (k === 'cardmarketAvg30Usd' && cmAvg30Eur != null) {
        v = round2(cmAvg30Eur * fx);
      }
    }
    if (v != null) {
      activeVals.push(v);
      usedActiveKeys.push(k);
    }
  }

  let basisRaw = null;
  if (activeVals.length > 0) {
    if (activeVals.length === 1) {
      basisRaw = activeVals[0];
    } else {
      const sorted = activeVals.slice().sort((a, b) => a - b);
      const midIdx = sorted.length >> 1;
      if (basisMode === 'rangeMin') {
        basisRaw = sorted[0];
      } else if (basisMode === 'rangeMax') {
        basisRaw = sorted[sorted.length - 1];
      } else if (basisMode === 'blendedMedian') {
        basisRaw =
          (sorted.length & 1) === 1
            ? sorted[midIdx]
            : (sorted[midIdx - 1] + sorted[midIdx]) * 0.5;
      } else {
        let sum = 0;
        for (let i = 0; i < sorted.length; i++) sum += sorted[i];
        basisRaw = sum / sorted.length;
      }
    }
  } else {
    basisRaw = toPosNum(fm.effectiveMarketUsd) ?? tcgMkt ?? cmUsd ?? tcgMid ?? tcgLow;
  }

  const activeCount = usedActiveKeys.length;
  const activeTcgOnlyOrPrimary =
    activeCount === 1
      ? usedActiveKeys[0] === 'tcgplayerMarket'
      : activeCount === 0 && tcgMkt != null;

  let bestUnitUsd = null;
  let basisLabel = 'No Data';
  let rationale = 'No live price — check links below';
  let guarded = false;
  let hpDragGuarded = false;

  if (justTcgExact != null) {
    bestUnitUsd = round2(justTcgExact);
    basisLabel = 'JustTCG Exact';
    rationale = `JustTCG ${condition} condition price`;
    guarded = false;
  } else if (fm.marketOutlier && toPosNum(fm.effectiveMarketUsd) != null) {
    bestUnitUsd = round2(toPosNum(fm.effectiveMarketUsd) * condMult);
    basisLabel = 'Guarded Mid';
    rationale = 'Buyout spike filtered — using Mid';
    guarded = true;
  } else if (
    fm.hpDragWarning &&
    toPosNum(fm.hpAdjustedNmUsd) != null &&
    activeTcgOnlyOrPrimary &&
    (condition === 'NM' || condition === 'LP')
  ) {
    bestUnitUsd = round2(toPosNum(fm.hpAdjustedNmUsd) * condMult);
    basisLabel = 'NM Comp Est.';
    rationale = 'TCGplayer Market dragged by HP/DMG sales — anchored to active comps';
    hpDragGuarded = true;
  } else if (
    fm.hpDragWarning &&
    toPosNum(fm.hpAdjustedNmUsd) != null &&
    activeTcgOnlyOrPrimary &&
    tcgMkt != null &&
    (condition === 'HP' || condition === 'DMG')
  ) {
    bestUnitUsd = round2(tcgMkt * (condition === 'DMG' ? 0.72 : 1.0));
    basisLabel = 'TCGplayer Market';
    rationale = 'Market already reflects played sales';
    hpDragGuarded = true;
  } else if (basisRaw != null) {
    bestUnitUsd = round2(basisRaw * condMult);
    guarded = false;
    if (fm.listingSpikeWarning) {
      basisLabel = tcgIsFallback ? 'Snapshot Market' : 'TCGplayer Market';
      rationale = 'Thin supply — listings above Market';
    } else if (tcgMkt != null && activeTcgOnlyOrPrimary) {
      basisLabel = tcgIsFallback ? 'TCGplayer Snapshot' : 'TCGplayer Market';
      rationale = tcgIsFallback ? 'Latest TCGplayer snapshot' : 'TCGplayer Market baseline';
    } else if (
      cmUsd != null &&
      (!tcgMkt ||
        (activeCount === 1 &&
          (usedActiveKeys[0] === 'cardmarketTrendUsd' ||
            usedActiveKeys[0] === 'cardmarketAvg30Usd')))
    ) {
      basisLabel =
        usedActiveKeys[0] === 'cardmarketAvg30Usd' && cmTrendUsd == null && cmTrendEur == null
          ? 'Cardmarket 30d Avg'
          : 'Cardmarket Trend';
      rationale =
        basisLabel === 'Cardmarket 30d Avg'
          ? 'Cardmarket EU 30d Avg (EUR→USD)'
          : 'Cardmarket EU Trend (EUR→USD)';
    } else if (activeCount > 1) {
      basisLabel = 'Blended Basis';
      rationale = 'Selected sources blend';
    } else {
      basisLabel =
        tcgLow != null && settings?.activePlatforms?.tcgplayerLow
          ? 'TCGplayer Low'
          : tcgMid != null && settings?.activePlatforms?.tcgplayerMid
            ? 'TCGplayer Mid'
            : 'TCGplayer';
      rationale = `${basisLabel} baseline`;
    }
  }

  const bestTotalUsd = bestUnitUsd != null ? round2(bestUnitUsd * safeQty) : null;
  const lowUsd = tcgLow != null ? round2(tcgLow * condMult * safeQty) : null;
  const midUsd = tcgMid != null ? round2(tcgMid * condMult * safeQty) : null;
  const euUsd = cmUsd != null ? round2(cmUsd * condMult * safeQty) : null;
  const euEur = cmEur != null ? round2(cmEur * condMult * safeQty) : null;

  let rangeText = '—';
  if (lowUsd != null && midUsd != null && midUsd >= lowUsd) {
    rangeText = `$${lowUsd.toFixed(2)} – $${midUsd.toFixed(2)}`;
  } else if (lowUsd != null) {
    rangeText = `From $${lowUsd.toFixed(2)}`;
  } else if (euUsd != null) {
    rangeText = `EU Ref $${euUsd.toFixed(2)}`;
  }

  return {
    hasPrice: bestUnitUsd != null,
    bestUnitUsd,
    bestTotalUsd,
    basisLabel,
    rationale,
    rangeText,
    lowUsd,
    midUsd,
    euUsd,
    euEur,
    guarded,
    hpDragGuarded,
    rawTcgMarketUsd: tcgMkt,
    buyoutWarning: Boolean(fm.buyoutWarning),
    spreadWarning: Boolean(fm.spreadWarning),
  };
}
