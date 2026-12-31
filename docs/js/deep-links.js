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

const COMBINING_MARKS_RE = /[\u0300-\u036f]/g;
const NON_ALNUM_RE = /[^a-z0-9]/g;

const SPECIAL_FINISH_HINTS = Object.freeze(
  Object.assign(Object.create(null), {
    'masterball-holofoil': 'Master Ball',
    'pokeball-holofoil': 'Poké Ball',
    'cosmos-holofoil': 'Cosmos Holo',
    'reverse-holofoil': 'Reverse Holo',
    'shadowless-holofoil': 'Shadowless',
    '1st-edition-shadowless-holofoil': '1st Edition Shadowless',
    '1st-edition-holofoil': '1st Edition',
    '1st-edition': '1st Edition',
  })
);

const SPECIAL_FINISH_COMPACT_ALIASES = Object.freeze(
  Object.assign(Object.create(null), {
    masterball: 'masterball-holofoil',
    masterballholo: 'masterball-holofoil',
    masterballholofoil: 'masterball-holofoil',
    masterballpattern: 'masterball-holofoil',
    masterballreverse: 'masterball-holofoil',
    masterballreverseholo: 'masterball-holofoil',
    masterballreverseholofoil: 'masterball-holofoil',
    pokeball: 'pokeball-holofoil',
    pokeballholo: 'pokeball-holofoil',
    pokeballholofoil: 'pokeball-holofoil',
    pokeballpattern: 'pokeball-holofoil',
    pokeballreverse: 'pokeball-holofoil',
    pokeballreverseholo: 'pokeball-holofoil',
    pokeballreverseholofoil: 'pokeball-holofoil',
    cosmos: 'cosmos-holofoil',
    cosmosholo: 'cosmos-holofoil',
    cosmosholofoil: 'cosmos-holofoil',
    reverse: 'reverse-holofoil',
    reverseholo: 'reverse-holofoil',
    reverseholofoil: 'reverse-holofoil',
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
    '1steditionholofoil': '1st-edition-holofoil',
    firsteditionholofoil: '1st-edition-holofoil',
    '1stedholo': '1st-edition-holofoil',
    '1stedition': '1st-edition',
    firstedition: '1st-edition',
  })
);

const ENCODED_FINISH_SUFFIXES = Object.freeze(
  Object.assign(Object.create(null), {
    'masterball-holofoil': '%20Master%20Ball',
    'pokeball-holofoil': '%20Pok%C3%A9%20Ball',
    'cosmos-holofoil': '%20Cosmos%20Holo',
    'reverse-holofoil': '%20Reverse%20Holo',
    'shadowless-holofoil': '%20Shadowless',
    '1st-edition-shadowless-holofoil': '%201st%20Edition%20Shadowless',
    '1st-edition-holofoil': '%201st%20Edition',
    '1st-edition': '%201st%20Edition',
  })
);

function resolveCanonicalSpecialFinish(finish) {
  if (typeof finish !== 'string') return '';
  const trimmed = finish.trim();
  if (!trimmed) return '';
  if (SPECIAL_FINISH_HINTS[trimmed]) return trimmed;
  const lower = trimmed.toLowerCase();
  if (SPECIAL_FINISH_HINTS[lower]) return lower;
  const compact = lower
    .normalize('NFKD')
    .replace(COMBINING_MARKS_RE, '')
    .replace(NON_ALNUM_RE, '');
  return SPECIAL_FINISH_COMPACT_ALIASES[compact] || '';
}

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
  const canonicalSpecial = resolveCanonicalSpecialFinish(finish);
  const finishHint = canonicalSpecial ? SPECIAL_FINISH_HINTS[canonicalSpecial] || '' : '';
  const body = joinParts(joinParts(cleanPart(name), cleanPart(localId)), cleanPart(setName));
  const withPrefix = body ? `${QUERY_PREFIX_POKEMON} ${body}` : QUERY_PREFIX_POKEMON;
  const q = finishHint ? `${withPrefix} ${finishHint}` : withPrefix;
  return `${EBAY_SOLD_PREFIX}${encodeQueryParam(q)}${EBAY_SOLD_SUFFIX}`;
}

export function buildPriceChartingUrl({ name, localId, setName, finish } = EMPTY_OBJECT) {
  const canonicalSpecial = resolveCanonicalSpecialFinish(finish);
  const finishHint = canonicalSpecial ? SPECIAL_FINISH_HINTS[canonicalSpecial] || '' : '';
  const body = joinParts(joinParts(cleanPart(name), cleanPart(localId)), cleanPart(setName));
  const withPrefix = body ? `${QUERY_PREFIX_POKEMON} ${body}` : QUERY_PREFIX_POKEMON;
  const q = finishHint ? `${withPrefix} ${finishHint}` : withPrefix;
  return `${PRICECHARTING_SEARCH_PREFIX}${encodeQueryParam(q)}${PRICECHARTING_SEARCH_SUFFIX}`;
}

export function buildCardmarketUrl({ name, localId } = EMPTY_OBJECT) {
  const q = joinParts(cleanPart(name), cleanPart(localId));
  return `${CARDMARKET_SEARCH_PREFIX}${encodeQueryParam(q)}`;
}

export function buildDeepLinks(card = EMPTY_OBJECT, pricingBundle = null, finish = null) {
  const safeCard = card || EMPTY_OBJECT;
  const resolvedFinish = finish || safeCard.finish || '';
  const canonicalSpecial = resolveCanonicalSpecialFinish(resolvedFinish);
  const byFinish = pricingBundle?.byFinish;
  let finishData = null;
  if (byFinish && typeof byFinish === 'object') {
    if (resolvedFinish && hasOwn.call(byFinish, resolvedFinish)) {
      finishData = byFinish[resolvedFinish];
    } else if (canonicalSpecial && hasOwn.call(byFinish, canonicalSpecial)) {
      finishData = byFinish[canonicalSpecial];
    }
  }
  const isSpecialVariant =
    canonicalSpecial === 'pokeball-holofoil' ||
    canonicalSpecial === 'masterball-holofoil' ||
    canonicalSpecial === 'cosmos-holofoil' ||
    canonicalSpecial === 'shadowless-holofoil' ||
    canonicalSpecial === '1st-edition-shadowless-holofoil';
  const numericProductId =
    parseValidProductId(finishData?.tcgplayerProductId) ||
    (isSpecialVariant ? 0 : parseValidProductId(pricingBundle?.tcgplayerProductId));

  const name = toFieldString(safeCard.name);
  const localId = toFieldString(safeCard.localId);
  const setName = toFieldString(safeCard.setName);
  const encodedFinishSuffix = canonicalSpecial
    ? ENCODED_FINISH_SUFFIXES[canonicalSpecial] || ''
    : '';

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
  const encodedBase = encodedTcg
    ? `${ENCODED_POKEMON_SPACE}${encodedTcg}`
    : QUERY_PREFIX_POKEMON;
  const encodedWithFinish = encodedFinishSuffix
    ? `${encodedBase}${encodedFinishSuffix}`
    : encodedBase;

  const result = Object.freeze({
    tcgplayer:
      numericProductId > 0
        ? `${TCGPLAYER_PRODUCT_PREFIX}${numericProductId}`
        : `${TCGPLAYER_SEARCH_PREFIX}${encodedTcg}${TCGPLAYER_SEARCH_SUFFIX}`,
    ebaySold: `${EBAY_SOLD_PREFIX}${encodedWithFinish}${EBAY_SOLD_SUFFIX}`,
    priceCharting: `${PRICECHARTING_SEARCH_PREFIX}${encodedWithFinish}${PRICECHARTING_SEARCH_SUFFIX}`,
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
