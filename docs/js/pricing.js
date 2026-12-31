/**
 * Zero-cost Live Pricing & Fallback Engine
 *
 * Sources (strictly CORS-safe in browser):
 *  1. Live TCGdex API (https://api.tcgdex.net/v2/en/cards/<id>, CORS: *)
 *     -> TCGplayer USD + Cardmarket EUR prices + real card variants
 *  2. Live Frankfurter FX (https://api.frankfurter.app/latest?from=EUR&to=USD)
 *     -> EUR to USD conversion cached 12h with fallback rate 1.08
 *  3. Static gzipped fallback (data/tcgcsv-fallback.json.gz) decompressed lazily
 *     via native DecompressionStream('gzip') whenever TCGdex pricing.tcgplayer is null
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

export const FINISH_LABELS = {
  normal: 'Normal',
  holofoil: 'Holofoil',
  'reverse-holofoil': 'Reverse Holo',
  '1st-edition-holofoil': '1st Ed. Holo',
  '1st-edition': '1st Edition',
  'unlimited-holofoil': 'Unlimited Holo',
  unlimited: 'Unlimited',
};

const FINISH_PRIORITY = [
  'holofoil',
  'normal',
  'reverse-holofoil',
  '1st-edition-holofoil',
  'unlimited-holofoil',
  '1st-edition',
  'unlimited',
];

const KNOWN_FINISH_KEYS = new Set(FINISH_PRIORITY);

let cachedFxRate = null;
let fallbackIndexPromise = null;

// ── FX Rate (EUR -> USD) ────────────────────────────────────────────────────

export async function getEurToUsdRate() {
  if (cachedFxRate && cachedFxRate > 0) return cachedFxRate;

  try {
    const raw = localStorage.getItem(FX_CACHE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed?.rate > 0 && Date.now() - parsed.ts < FX_TTL_MS) {
        cachedFxRate = parsed.rate;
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
  return String(setName || '')
    .toLowerCase()
    .replace(/^(sv|swsh|sm|xy|bw|hgss|dp|ex|me)\s*:\s*/i, '')
    .replace(/[^a-z0-9]/g, '');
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

  const candidateKeys = [];
  if (normSet) {
    candidateKeys.push(`${normName}|${normNum}|${normSet}`);
  }
  candidateKeys.push(`${normName}|${normNum}`);
  if (rawAlnumNum && rawAlnumNum !== normNum) {
    if (normSet) candidateKeys.push(`${normName}|${rawAlnumNum}|${normSet}`);
    candidateKeys.push(`${normName}|${rawAlnumNum}`);
  }

  for (const key of candidateKeys) {
    if (index[key]) {
      return { key, entry: index[key] };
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
    const printMap = {
      normal: 'normal',
      holofoil: 'holofoil',
      'reverse holofoil': 'reverse-holofoil',
      '1st edition holofoil': '1st-edition-holofoil',
      '1st edition': '1st-edition',
      'unlimited holofoil': 'unlimited-holofoil',
      unlimited: 'unlimited',
    };

    const byFinish = {};
    for (const v of first.variants) {
      const pKey = printMap[String(v.printing || '').toLowerCase()] || 'holofoil';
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

// ── Normalization & Spread Warning ──────────────────────────────────────────

function toPosNum(val) {
  if (val == null || val === '') return null;
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? Math.round(n * 100) / 100 : null;
}

function normalizeTcgplayerFinishKey(rawKey) {
  const k = String(rawKey || '').trim().toLowerCase().replace(/\s+/g, '-');
  if (KNOWN_FINISH_KEYS.has(k)) return k;
  if (k === 'reverseholofoil' || k === 'reverse-holo') return 'reverse-holofoil';
  if (k === '1steditionholofoil') return '1st-edition-holofoil';
  if (k === '1stedition' || k === '1st-edition-normal') return '1st-edition';
  if (k === 'unlimitedholofoil') return 'unlimited-holofoil';
  if (k === 'unlimited-normal') return 'unlimited';
  return null;
}

function extractTcgplayerMap(rawTcgplayer) {
  const map = {};
  let topProductId = null;
  if (!rawTcgplayer || typeof rawTcgplayer !== 'object') return { map, topProductId };

  for (const [rawKey, val] of Object.entries(rawTcgplayer)) {
    if (!val || typeof val !== 'object') continue;
    const normKey = normalizeTcgplayerFinishKey(rawKey);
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

function deriveAvailableFinishes(variants, tcgMap, cardmarket) {
  const finishes = new Set(Object.keys(tcgMap));

  const hasReverseCm = toPosNum(cardmarket?.['trend-holo']) != null || toPosNum(cardmarket?.['avg30-holo']) != null;
  if (variants && typeof variants === 'object') {
    if (variants.reverse && (hasReverseCm || finishes.size === 0 || finishes.has('normal') || finishes.has('holofoil'))) {
      finishes.add('reverse-holofoil');
    }
    if (variants.firstEdition) {
      if (variants.holo && !finishes.has('1st-edition-holofoil')) {
        finishes.add('1st-edition-holofoil');
      } else if (variants.normal && !finishes.has('1st-edition')) {
        finishes.add('1st-edition');
      }
    }
    // Only synthesize normal/holofoil from TCGdex variants when TCGplayer has no finish keys
    // (prevents erroneous TCGdex variant flags like bwp-BW38 normal:true from polluting promo options)
    if (finishes.size === 0) {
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

  // Prefer the first finish that actually has TCGplayer pricing
  const defaultFinish = ordered.find((f) => Boolean(tcgMap[f])) || ordered[0];
  return { availableFinishes: ordered, defaultFinish };
}

function buildFinishRecord(finish, tcgData, cardmarket, eurToUsd, fallbackProductId, justTcgFinishMap) {
  const isReverse = finish === 'reverse-holofoil';
  const cmTrendEur = isReverse
    ? toPosNum(cardmarket?.['trend-holo'])
    : toPosNum(cardmarket?.trend);
  const cmAvg30Eur = isReverse
    ? toPosNum(cardmarket?.['avg30-holo'])
    : toPosNum(cardmarket?.avg30);
  const cmLowEur = isReverse
    ? toPosNum(cardmarket?.['low-holo'])
    : toPosNum(cardmarket?.low);

  const cmTrendUsd = cmTrendEur != null ? Math.round(cmTrendEur * eurToUsd * 100) / 100 : null;
  const cmAvg30Usd = cmAvg30Eur != null ? Math.round(cmAvg30Eur * eurToUsd * 100) / 100 : null;
  const cmLowUsd = cmLowEur != null ? Math.round(cmLowEur * eurToUsd * 100) / 100 : null;

  const tcgMarket = tcgData?.tcgplayerMarket ?? null;
  let spreadRatio = null;
  let spreadWarning = false;
  if (tcgMarket != null && cmTrendUsd != null && tcgMarket >= 2 && cmTrendUsd >= 2) {
    spreadRatio = Math.round((tcgMarket / cmTrendUsd) * 100) / 100;
    spreadWarning = tcgMarket > 1.6 * cmTrendUsd;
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
    justTcgByCondition: justTcgFinishMap?.[finish] || null,
    spreadWarning,
    spreadRatio,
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
    if (cached) return cached;
  }

  const [eurToUsd, tcgdexData] = await Promise.all([
    getEurToUsdRate(),
    fetchTcgdexCard(cardId),
  ]);

  const variants = tcgdexData?.variants || null;
  const rawTcgplayer = tcgdexData?.pricing?.tcgplayer || null;
  const rawCardmarket = tcgdexData?.pricing?.cardmarket || null;

  let { map: tcgMap, topProductId } = extractTcgplayerMap(rawTcgplayer);
  let tcgplayerSource = Object.keys(tcgMap).length > 0 ? 'tcgdex-live' : 'none';
  let fallbackMeta = null;

  // Fallback to local gzipped TCGCSV snapshot whenever TCGdex has no TCGplayer pricing
  if (Object.keys(tcgMap).length === 0) {
    const fb = await lookupFallbackPrice({
      name: tcgdexData?.name || card.name,
      localId: tcgdexData?.localId || card.localId,
      setName: tcgdexData?.set?.name || card.setName,
    });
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
        };
      }
    }
  }

  const hasCardmarket =
    rawCardmarket != null &&
    (toPosNum(rawCardmarket.trend) != null ||
      toPosNum(rawCardmarket.avg30) != null ||
      toPosNum(rawCardmarket['trend-holo']) != null);
  const cardmarketSource = hasCardmarket ? 'tcgdex-live' : 'none';

  // Optional JustTCG condition pricing if user configured an API key
  const justTcgRes = await fetchJustTcgConditions(topProductId);

  const { availableFinishes, defaultFinish } = deriveAvailableFinishes(
    variants,
    tcgMap,
    rawCardmarket
  );

  const byFinish = {};
  for (const finish of availableFinishes) {
    byFinish[finish] = buildFinishRecord(
      finish,
      tcgMap[finish] || null,
      rawCardmarket,
      eurToUsd,
      topProductId,
      justTcgRes.byFinish
    );
  }

  const defaultMetrics = byFinish[defaultFinish] || {};
  const bundle = {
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
  return FINISH_LABELS[finish] || String(finish || 'Standard').replace(/-/g, ' ');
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

  const fm =
    (finish && pricingBundle.byFinish[finish]) ||
    (pricingBundle.defaultFinish && pricingBundle.byFinish[pricingBundle.defaultFinish]) ||
    Object.values(pricingBundle.byFinish)[0];
  if (!fm) {
    return 'Source: Pricing unavailable for this finish';
  }

  const active = settings?.activePlatforms || DEFAULT_SETTINGS.activePlatforms;
  const fx = Number(pricingBundle.eurToUsd || FALLBACK_EUR_USD);
  const tcgIsFallback = pricingBundle.sources?.tcgplayer === 'tcgcsv-fallback';
  const tcgSourcePrefix = tcgIsFallback ? 'TCGCSV Fallback' : 'TCGplayer';

  const hasTcgMkt = Number.isFinite(fm.tcgplayerMarket) && fm.tcgplayerMarket > 0;
  const hasTcgLow = Number.isFinite(fm.tcgplayerLow) && fm.tcgplayerLow > 0;
  const hasTcgMid = Number.isFinite(fm.tcgplayerMid) && fm.tcgplayerMid > 0;
  const anyTcgPrice = hasTcgMkt || hasTcgLow || hasTcgMid;

  const hasCmEur = Number.isFinite(fm.cardmarketTrendEur) && fm.cardmarketTrendEur > 0;
  const hasCmUsd = Number.isFinite(fm.cardmarketTrendUsd) && fm.cardmarketTrendUsd > 0;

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
    parts.push(`Source: Cardmarket Trend${fbTag} (EUR→USD)`);
  } else if (anyTcgPrice) {
    const tcgVal = hasTcgMkt
      ? `${formatUsd(fm.tcgplayerMarket)}${hasTcgLow ? ` (Low ${formatUsd(fm.tcgplayerLow)})` : ''}`
      : hasTcgLow
        ? `Low ${formatUsd(fm.tcgplayerLow)}`
        : `Mid ${formatUsd(fm.tcgplayerMid)}`;
    parts.push(`Source: ${tcgSourcePrefix} (USD) · ${tcgVal}`);
  } else {
    parts.push('Source: No US TCGplayer or EU Cardmarket price found');
  }

  if (hasCmEur) {
    const cmUsdVal = hasCmUsd ? fm.cardmarketTrendUsd : Math.round(fm.cardmarketTrendEur * fx * 100) / 100;
    parts.push(`EU ref: ${formatEur(fm.cardmarketTrendEur)} (≈ ${formatUsd(cmUsdVal)} @ ${fx.toFixed(2)})`);
  }

  const justTcgVal = condition ? fm.justTcgByCondition?.[condition] : null;
  if (Number.isFinite(justTcgVal) && justTcgVal > 0) {
    parts.push(`Cond ${condition}: JustTCG ${formatUsd(justTcgVal)}`);
  }

  return parts.join(' · ');
}
