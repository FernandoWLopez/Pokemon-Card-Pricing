/**
 * 1-click marketplace deep-link builders:
 * - TCGplayer direct product page (when productId is known) or filtered search
 * - eBay Sold & Completed listings
 * - PriceCharting price lookup
 * - Cardmarket search
 */

const COLLAPSE_WS_RE = /[^\S ]|\s{2,}/;
const MULTI_WS_RE = /\s+/g;

const TCGPLAYER_PRODUCT_PREFIX = 'https://www.tcgplayer.com/product/';
const TCGPLAYER_SEARCH_PREFIX =
  'https://www.tcgplayer.com/search/pokemon/product?productLineName=pokemon&q=';
const TCGPLAYER_SEARCH_SUFFIX = '&view=grid';

const EBAY_SOLD_PREFIX = 'https://www.ebay.com/sch/i.html?_nkw=';
const EBAY_SOLD_SUFFIX = '&LH_Sold=1&LH_Complete=1&_sop=13';

const PRICECHARTING_SEARCH_PREFIX = 'https://www.pricecharting.com/search-products?q=';
const PRICECHARTING_SEARCH_SUFFIX = '&type=prices';

const CARDMARKET_SEARCH_PREFIX =
  'https://www.cardmarket.com/en/Pokemon/Products/Search?searchString=';

const QUERY_PREFIX_POKEMON = 'Pokemon';
const ENCODED_POKEMON_SPACE = 'Pokemon%20';

const EBAY_FINISH_HINTS = Object.freeze(
  Object.assign(Object.create(null), {
    '1st-edition-holofoil': '1st Edition',
    '1st-edition': '1st Edition',
    'reverse-holofoil': 'Reverse Holo',
  })
);

const EBAY_ENCODED_FINISH_SUFFIXES = Object.freeze(
  Object.assign(Object.create(null), {
    '1st-edition-holofoil': '%201st%20Edition',
    '1st-edition': '%201st%20Edition',
    'reverse-holofoil': '%20Reverse%20Holo',
  })
);

const EMPTY_OBJECT = Object.freeze({});
const hasOwn = Object.prototype.hasOwnProperty;
const DEEP_LINKS_CACHE_MAX = 256;
const deepLinksCache = new Map();
let lastCacheKey = '';
let lastCacheValue = null;

function sanitizeSurrogates(str) {
  if (typeof str.toWellFormed === 'function') return str.toWellFormed();
  let out = '';
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = i + 1 < str.length ? str.charCodeAt(i + 1) : 0;
      if (next >= 0xdc00 && next <= 0xdfff) {
        out += str[i] + str[i + 1];
        i++;
      } else {
        out += '\uFFFD';
      }
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      out += '\uFFFD';
    } else {
      out += str[i];
    }
  }
  return out;
}

function encodeQueryParam(value) {
  if (!value) return '';
  try {
    return encodeURIComponent(value);
  } catch {
    return encodeURIComponent(sanitizeSurrogates(value));
  }
}

function cleanPart(part) {
  if (part == null) return '';
  const trimmed = typeof part === 'string' ? part.trim() : String(part).trim();
  if (trimmed.length === 0) return '';
  return COLLAPSE_WS_RE.test(trimmed) ? trimmed.replace(MULTI_WS_RE, ' ') : trimmed;
}

function joinParts(a, b) {
  if (!a) return b;
  if (!b) return a;
  return `${a} ${b}`;
}

function parseValidProductId(productId) {
  if (!productId) return 0;
  const numericId = Number(productId);
  return Number.isFinite(numericId) && numericId > 0 ? numericId : 0;
}

function toFieldString(value) {
  if (!value) return '';
  return typeof value === 'string' ? value : String(value);
}

export function buildTcgplayerUrl({ productId, name, localId, setName } = EMPTY_OBJECT) {
  const numericId = parseValidProductId(productId);
  if (numericId > 0) {
    return `${TCGPLAYER_PRODUCT_PREFIX}${numericId}`;
  }
  const q = joinParts(joinParts(cleanPart(name), cleanPart(localId)), cleanPart(setName));
  return `${TCGPLAYER_SEARCH_PREFIX}${encodeQueryParam(q)}${TCGPLAYER_SEARCH_SUFFIX}`;
}

export function buildEbaySoldUrl({ name, localId, setName, finish } = EMPTY_OBJECT) {
  const finishHint = typeof finish === 'string' ? EBAY_FINISH_HINTS[finish] || '' : '';
  const body = joinParts(joinParts(cleanPart(name), cleanPart(localId)), cleanPart(setName));
  const withPrefix = body ? `${QUERY_PREFIX_POKEMON} ${body}` : QUERY_PREFIX_POKEMON;
  const q = finishHint ? `${withPrefix} ${finishHint}` : withPrefix;
  return `${EBAY_SOLD_PREFIX}${encodeQueryParam(q)}${EBAY_SOLD_SUFFIX}`;
}

export function buildPriceChartingUrl({ name, localId, setName } = EMPTY_OBJECT) {
  const body = joinParts(joinParts(cleanPart(name), cleanPart(localId)), cleanPart(setName));
  const q = body ? `${QUERY_PREFIX_POKEMON} ${body}` : QUERY_PREFIX_POKEMON;
  return `${PRICECHARTING_SEARCH_PREFIX}${encodeQueryParam(q)}${PRICECHARTING_SEARCH_SUFFIX}`;
}

export function buildCardmarketUrl({ name, localId } = EMPTY_OBJECT) {
  const q = joinParts(cleanPart(name), cleanPart(localId));
  return `${CARDMARKET_SEARCH_PREFIX}${encodeQueryParam(q)}`;
}

export function buildDeepLinks(card = EMPTY_OBJECT, pricingBundle = null, finish = null) {
  const safeCard = card || EMPTY_OBJECT;
  const finishData =
    finish && pricingBundle?.byFinish && hasOwn.call(pricingBundle.byFinish, finish)
      ? pricingBundle.byFinish[finish]
      : null;
  const rawProductId = finishData?.tcgplayerProductId || pricingBundle?.tcgplayerProductId || null;
  const numericProductId = parseValidProductId(rawProductId);

  const name = toFieldString(safeCard.name);
  const localId = toFieldString(safeCard.localId);
  const setName = toFieldString(safeCard.setName);
  const resolvedFinish = finish || safeCard.finish || '';
  const encodedFinishSuffix =
    typeof resolvedFinish === 'string' ? EBAY_ENCODED_FINISH_SUFFIXES[resolvedFinish] || '' : '';

  const cacheKey = `${numericProductId}|${name.length}:${name}|${localId.length}:${localId}|${setName.length}:${setName}|${encodedFinishSuffix}`;
  if (cacheKey === lastCacheKey && lastCacheValue !== null) {
    return lastCacheValue;
  }

  const cached = deepLinksCache.get(cacheKey);
  if (cached !== undefined) {
    deepLinksCache.delete(cacheKey);
    deepLinksCache.set(cacheKey, cached);
    lastCacheKey = cacheKey;
    lastCacheValue = cached;
    return cached;
  }

  const cleanName = cleanPart(name);
  const cleanLocalId = cleanPart(localId);
  const cleanSetName = cleanPart(setName);

  const cardmarketQuery = joinParts(cleanName, cleanLocalId);
  const encodedCardmarket = encodeQueryParam(cardmarketQuery);
  const encodedSetName = encodeQueryParam(cleanSetName);
  const encodedTcg = encodedSetName
    ? encodedCardmarket
      ? `${encodedCardmarket}%20${encodedSetName}`
      : encodedSetName
    : encodedCardmarket;
  const encodedPc = encodedTcg
    ? `${ENCODED_POKEMON_SPACE}${encodedTcg}`
    : QUERY_PREFIX_POKEMON;
  const encodedEbay = encodedFinishSuffix
    ? `${encodedPc}${encodedFinishSuffix}`
    : encodedPc;

  const result = Object.freeze({
    tcgplayer:
      numericProductId > 0
        ? `${TCGPLAYER_PRODUCT_PREFIX}${numericProductId}`
        : `${TCGPLAYER_SEARCH_PREFIX}${encodedTcg}${TCGPLAYER_SEARCH_SUFFIX}`,
    ebaySold: `${EBAY_SOLD_PREFIX}${encodedEbay}${EBAY_SOLD_SUFFIX}`,
    priceCharting: `${PRICECHARTING_SEARCH_PREFIX}${encodedPc}${PRICECHARTING_SEARCH_SUFFIX}`,
    cardmarket: `${CARDMARKET_SEARCH_PREFIX}${encodedCardmarket}`,
  });

  if (deepLinksCache.size >= DEEP_LINKS_CACHE_MAX) {
    const oldestKey = deepLinksCache.keys().next().value;
    deepLinksCache.delete(oldestKey);
  }
  deepLinksCache.set(cacheKey, result);
  lastCacheKey = cacheKey;
  lastCacheValue = result;
  return result;
}
