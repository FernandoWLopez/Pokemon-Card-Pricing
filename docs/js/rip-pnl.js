/**
 * Rip-a-Pack P&L Engine & Sealed Product Catalog (pure ES6, zero deps)
 */

const SEALED_DATA_URL = './data/sealed-products.json.gz';

const PRODUCT_TYPE_ORDER = [
  'booster-box',
  'etb',
  'pc-etb',
  'booster-bundle',
  'blister-3',
  'sleeved-pack',
  'booster-pack',
  'mini-tin',
  'collection-box',
  'custom',
];

const PRODUCT_TYPE_RANK = Object.create(null);
for (let i = 0; i < PRODUCT_TYPE_ORDER.length; i++) {
  PRODUCT_TYPE_RANK[PRODUCT_TYPE_ORDER[i]] = i;
}

const CORE_FALLBACK_TYPES = [
  'booster-box',
  'etb',
  'booster-bundle',
  'blister-3',
  'booster-pack',
  'custom',
];

export const DEFAULT_SEALED_TEMPLATES = Object.freeze([
  Object.freeze({
    type: 'booster-box',
    name: 'Booster Box (36 packs)',
    packCount: 36,
    marketUsd: 161.64,
    isFallback: true,
  }),
  Object.freeze({
    type: 'etb',
    name: 'Elite Trainer Box (9 packs)',
    packCount: 9,
    marketUsd: 49.99,
    isFallback: true,
  }),
  Object.freeze({
    type: 'booster-bundle',
    name: 'Booster Bundle (6 packs)',
    packCount: 6,
    marketUsd: 26.94,
    isFallback: true,
  }),
  Object.freeze({
    type: 'blister-3',
    name: '3-Pack Blister (3 packs)',
    packCount: 3,
    marketUsd: 13.99,
    isFallback: true,
  }),
  Object.freeze({
    type: 'booster-pack',
    name: 'Single Booster Pack (1 pack)',
    packCount: 1,
    marketUsd: 4.49,
    isFallback: true,
  }),
  Object.freeze({
    type: 'custom',
    name: 'Custom Sealed Product',
    packCount: 1,
    marketUsd: 0.0,
    isFallback: true,
  }),
]);

const DEFAULT_CONDITION_MULTIPLIERS = Object.freeze({
  NM: 1.0,
  LP: 0.85,
  MP: 0.68,
  HP: 0.48,
  DMG: 0.28,
});

const DEFAULT_CASH_PRESET = Object.freeze({
  id: 'lgs_cash',
  type: 'flat',
  rate: 0.6,
  flatFee: 0,
});

const DEFAULT_CREDIT_PRESET = Object.freeze({
  id: 'lgs_credit',
  type: 'flat',
  rate: 0.75,
  flatFee: 0,
});

const FALLBACK_PRICE_KEYS = [
  'tcgplayerMarket',
  'tcgplayerMid',
  'tcgplayerLow',
  'cardmarketTrendUsd',
  'cardmarketAvg30Usd',
];

const HIT_THRESHOLD_USD = 2.0;

let cachedSealedIndex = null;
let inflightSealedPromise = null;
let idSeq = 0;

function round2(n) {
  const num = Number(n);
  if (!Number.isFinite(num)) return 0;
  const r = Math.round((num + Number.EPSILON) * 100) / 100;
  return Object.is(r, -0) ? 0 : r;
}

function sanitizePositiveInt(value, fallback = 1) {
  const n = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(n)) return fallback;
  const t = Math.trunc(n);
  return t >= 1 ? t : fallback;
}

function sanitizeNonNegUsd(value, fallback = 0) {
  if (value === null || value === undefined || value === '' || typeof value === 'boolean') {
    return fallback;
  }
  const n = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(n) || n < 0) return fallback;
  return round2(n);
}

function makeUid(prefix) {
  idSeq += 1;
  try {
    if (globalThis.crypto && typeof globalThis.crypto.randomUUID === 'function') {
      return `${prefix}_${globalThis.crypto.randomUUID()}`;
    }
  } catch {
    // Fallback below
  }
  const rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}_${Date.now().toString(36)}_${idSeq.toString(36)}_${rand}`;
}

function normalizeCondition(cond) {
  const s = String(cond || 'NM').trim().toUpperCase();
  return s || 'NM';
}

function normalizeFinish(finish) {
  const s = String(finish || '').trim().toLowerCase();
  return s || 'normal';
}

function normalizeSealedIndexShape(raw) {
  if (!raw || typeof raw !== 'object') {
    return { updated: null, bySetId: {} };
  }
  const bySetId = raw.bySetId && typeof raw.bySetId === 'object' ? raw.bySetId : {};
  const updated = typeof raw.updated === 'string' && raw.updated ? raw.updated : null;
  return { updated, bySetId };
}

function applyHaircut(unitValue, preset) {
  if (!Number.isFinite(unitValue) || unitValue <= 0 || !preset) return 0;
  if (preset.type === 'tiered' && Array.isArray(preset.tiers) && preset.tiers.length > 0) {
    const tiers = preset.tiers
      .filter((t) => t && typeof t === 'object')
      .slice()
      .sort((a, b) => {
        const am = a.max == null || a.max === '' ? Infinity : Number(a.max);
        const bm = b.max == null || b.max === '' ? Infinity : Number(b.max);
        return (Number.isFinite(am) ? am : Infinity) - (Number.isFinite(bm) ? bm : Infinity);
      });
    if (tiers.length === 0) return 0;
    let matched = tiers[tiers.length - 1];
    for (let i = 0; i < tiers.length; i++) {
      const m = tiers[i].max == null || tiers[i].max === '' ? null : Number(tiers[i].max);
      if (m == null || !Number.isFinite(m) || unitValue < m) {
        matched = tiers[i];
        break;
      }
    }
    const rateNum = Number(matched?.rate);
    const rate = Number.isFinite(rateNum) && rateNum > 0 ? Math.min(1, rateNum) : 0;
    const out = unitValue * rate;
    return out > 0 ? out : 0;
  }
  const rateNum = Number(preset.rate);
  const rate = Number.isFinite(rateNum) && rateNum > 0 ? Math.min(1, rateNum) : 0;
  const feeNum = Number(preset.flatFee);
  const flatFee = Number.isFinite(feeNum) && feeNum > 0 ? feeNum : 0;
  const out = unitValue * rate - flatFee;
  return out > 0 ? out : 0;
}

function extractStandaloneUnitUsd(pull) {
  if (!pull || typeof pull !== 'object') return 0;

  // Direct explicit price fields take priority for standalone pulls
  if (pull.unitUsd !== undefined && pull.unitUsd !== null && pull.unitUsd !== '') {
    const u = Number(pull.unitUsd);
    if (Number.isFinite(u) && u >= 0) return u;
  }
  if (pull.marketUsd !== undefined && pull.marketUsd !== null && pull.marketUsd !== '') {
    const m = Number(pull.marketUsd);
    if (Number.isFinite(m) && m >= 0) return m;
  }

  // Fallback extraction from a pricing bundle if present
  const byFinish = pull.pricing?.byFinish;
  if (byFinish && typeof byFinish === 'object') {
    const fin = pull.finish || pull.pricing?.defaultFinish || null;
    const metrics =
      (fin && Object.prototype.hasOwnProperty.call(byFinish, fin) && byFinish[fin]) ||
      (pull.pricing?.defaultFinish &&
        Object.prototype.hasOwnProperty.call(byFinish, pull.pricing.defaultFinish) &&
        byFinish[pull.pricing.defaultFinish]) ||
      Object.values(byFinish).find((v) => v && typeof v === 'object') ||
      null;
    if (metrics && typeof metrics === 'object') {
      for (let i = 0; i < FALLBACK_PRICE_KEYS.length; i++) {
        const v = Number(metrics[FALLBACK_PRICE_KEYS[i]]);
        if (Number.isFinite(v) && v > 0) return v;
      }
    }
  }

  return 0;
}

function resolveConditionMultiplier(condition, settings) {
  const map = settings?.conditionMultipliers || DEFAULT_CONDITION_MULTIPLIERS;
  if (map && Object.prototype.hasOwnProperty.call(map, condition)) {
    const n = Number(map[condition]);
    if (Number.isFinite(n) && n > 0) return n;
  }
  if (Object.prototype.hasOwnProperty.call(DEFAULT_CONDITION_MULTIPLIERS, condition)) {
    return DEFAULT_CONDITION_MULTIPLIERS[condition];
  }
  return 1.0;
}

function productSortRank(productType) {
  return Object.prototype.hasOwnProperty.call(PRODUCT_TYPE_RANK, productType)
    ? PRODUCT_TYPE_RANK[productType]
    : PRODUCT_TYPE_ORDER.length - 1;
}

/**
 * Lazy-load and cache compact sealed product pricing index.
 * Handles both raw gzipped bytes (via DecompressionStream) and already-decompressed JSON.
 */
export async function loadSealedProducts() {
  if (cachedSealedIndex) return cachedSealedIndex;
  if (inflightSealedPromise) return inflightSealedPromise;

  inflightSealedPromise = (async () => {
    try {
      if (typeof fetch !== 'function') {
        return { updated: null, bySetId: {} };
      }
      const resp = await fetch(SEALED_DATA_URL, { cache: 'default' });
      if (!resp.ok) {
        return { updated: null, bySetId: {} };
      }
      const buf = await resp.arrayBuffer();
      const bytes = new Uint8Array(buf);
      if (bytes.length === 0) {
        return { updated: null, bySetId: {} };
      }

      const isGzip = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
      let text = '';
      if (isGzip) {
        if (typeof DecompressionStream !== 'function') {
          return { updated: null, bySetId: {} };
        }
        const ds = new DecompressionStream('gzip');
        const stream = new Blob([bytes]).stream().pipeThrough(ds);
        text = await new Response(stream).text();
      } else {
        text = new TextDecoder('utf-8').decode(bytes);
      }

      const parsed = JSON.parse(text);
      const normalized = normalizeSealedIndexShape(parsed);
      cachedSealedIndex = normalized;
      return normalized;
    } catch {
      return { updated: null, bySetId: {} };
    } finally {
      inflightSealedPromise = null;
    }
  })();

  return inflightSealedPromise;
}

/**
 * Return live sealed products for a set merged with MSRP fallback templates
 * for missing core types, ordered logically.
 */
export function getSealedProductsForSet(setId, setName, sealedIndex) {
  const index = normalizeSealedIndexShape(sealedIndex);
  const rawRows =
    setId && Object.prototype.hasOwnProperty.call(index.bySetId, setId)
      ? index.bySetId[setId]
      : null;

  const byType = new Map();

  if (Array.isArray(rawRows)) {
    for (let i = 0; i < rawRows.length; i++) {
      const r = rawRows[i];
      if (!r || typeof r !== 'object') continue;
      const productType = String(r.t || r.productType || '').trim();
      if (!productType) continue;
      const marketUsd = sanitizeNonNegUsd(r.m ?? r.marketUsd, 0);
      const rawLow = r.l ?? r.lowUsd;
      const lowUsd =
        rawLow !== null && rawLow !== undefined && rawLow !== '' && Number.isFinite(Number(rawLow)) && Number(rawLow) >= 0
          ? round2(Number(rawLow))
          : null;
      const productIdRaw = r.pid ?? r.productId;
      const productId =
        productIdRaw !== null && productIdRaw !== undefined && productIdRaw !== ''
          ? productIdRaw
          : null;
      const item = {
        productType,
        name: String(r.n || r.name || productType).trim(),
        packCount: sanitizePositiveInt(r.p ?? r.packCount, 1),
        marketUsd,
        lowUsd,
        productId,
        isLive: true,
      };
      if (!byType.has(productType)) {
        byType.set(productType, item);
      }
    }
  }

  for (let i = 0; i < DEFAULT_SEALED_TEMPLATES.length; i++) {
    const tpl = DEFAULT_SEALED_TEMPLATES[i];
    if (!CORE_FALLBACK_TYPES.includes(tpl.type)) continue;
    if (!byType.has(tpl.type)) {
      byType.set(tpl.type, {
        productType: tpl.type,
        name: tpl.name,
        packCount: tpl.packCount,
        marketUsd: tpl.marketUsd,
        lowUsd: null,
        productId: null,
        isLive: false,
        isFallback: true,
      });
    }
  }

  const results = Array.from(byType.values());
  results.sort((a, b) => {
    const ra = productSortRank(a.productType);
    const rb = productSortRank(b.productType);
    if (ra !== rb) return ra - rb;
    return a.name.localeCompare(b.name);
  });

  // Preserve setName metadata subtly only if caller supplied none? No — keep exact schema clean.
  void setName;
  return results;
}

/**
 * Create a clean, serializable Rip-a-Pack session object.
 */
export function createRipSession({
  setId = '',
  setName = '',
  productName = '',
  productType = 'custom',
  packCount = 1,
  qty = 1,
  costPaidUsd = 0,
  marketBoxUsd = null,
  productId = null,
} = {}) {
  const now = new Date().toISOString();
  const safeMarketBox =
    marketBoxUsd === null || marketBoxUsd === undefined || marketBoxUsd === ''
      ? null
      : sanitizeNonNegUsd(marketBoxUsd, null);

  return {
    ripId: makeUid('rip'),
    createdAt: now,
    updatedAt: now,
    setId: String(setId || '').trim(),
    setName: String(setName || '').trim(),
    productName: String(productName || 'Custom Sealed Product').trim(),
    productType: String(productType || 'custom').trim(),
    packCount: sanitizePositiveInt(packCount, 1),
    qty: sanitizePositiveInt(qty, 1),
    costPaidUsd: sanitizeNonNegUsd(costPaidUsd, 0),
    marketBoxUsd: safeMarketBox,
    productId: productId !== null && productId !== undefined && productId !== '' ? productId : null,
    pulls: [],
  };
}

/**
 * Add a pull to a session immutably. Merges duplicate (cardId, finish, condition) quantities.
 */
export function addPullToRipSession(session, pull) {
  if (!session || typeof session !== 'object') {
    throw new TypeError('addPullToRipSession requires a valid session object');
  }
  const src = pull && typeof pull === 'object' ? pull : {};
  const existingPulls = Array.isArray(session.pulls) ? session.pulls : [];
  const cardId = String(src.cardId || '').trim();
  const finish = normalizeFinish(src.finish || src.pricing?.defaultFinish);
  const condition = normalizeCondition(src.condition);
  const addQty = sanitizePositiveInt(src.qty, 1);

  let merged = false;
  const nextPulls = existingPulls.map((row) => {
    if (
      !merged &&
      cardId &&
      String(row.cardId || '').trim() === cardId &&
      normalizeFinish(row.finish) === finish &&
      normalizeCondition(row.condition) === condition
    ) {
      merged = true;
      const mergedRow = {
        ...row,
        qty: sanitizePositiveInt(row.qty, 1) + addQty,
        finish,
        condition,
      };
      if (src.pricing && typeof src.pricing === 'object') mergedRow.pricing = src.pricing;
      if (src.unitUsd !== undefined && src.unitUsd !== null && src.unitUsd !== '') {
        mergedRow.unitUsd = sanitizeNonNegUsd(src.unitUsd, row.unitUsd ?? 0);
      }
      if (src.marketUsd !== undefined && src.marketUsd !== null && src.marketUsd !== '') {
        mergedRow.marketUsd = sanitizeNonNegUsd(src.marketUsd, row.marketUsd ?? 0);
      }
      if (src.imageUrl) mergedRow.imageUrl = src.imageUrl;
      if (src.name) mergedRow.name = src.name;
      if (src.localId) mergedRow.localId = src.localId;
      if (src.setId) mergedRow.setId = src.setId;
      if (src.setName) mergedRow.setName = src.setName;
      return mergedRow;
    }
    return { ...row };
  });

  if (!merged) {
    const newPull = {
      ...src,
      pullUid: src.pullUid ? String(src.pullUid) : makeUid('pull'),
      cardId,
      finish,
      condition,
      qty: addQty,
    };
    if (src.unitUsd !== undefined && src.unitUsd !== null && src.unitUsd !== '') {
      newPull.unitUsd = sanitizeNonNegUsd(src.unitUsd, 0);
    }
    if (src.marketUsd !== undefined && src.marketUsd !== null && src.marketUsd !== '') {
      newPull.marketUsd = sanitizeNonNegUsd(src.marketUsd, 0);
    }
    nextPulls.push(newPull);
  }

  return {
    ...session,
    updatedAt: new Date().toISOString(),
    pulls: nextPulls,
  };
}

/**
 * Remove a pull by pullUid immutably.
 */
export function removePullFromRipSession(session, pullUid) {
  if (!session || typeof session !== 'object') {
    throw new TypeError('removePullFromRipSession requires a valid session object');
  }
  const target = String(pullUid || '');
  const existingPulls = Array.isArray(session.pulls) ? session.pulls : [];
  const nextPulls = existingPulls.filter((row) => String(row?.pullUid || '') !== target).map((r) => ({ ...r }));

  return {
    ...session,
    updatedAt: new Date().toISOString(),
    pulls: nextPulls,
  };
}

/**
 * Update fields on a pull by pullUid immutably.
 */
export function updatePullInRipSession(session, pullUid, patch) {
  if (!session || typeof session !== 'object') {
    throw new TypeError('updatePullInRipSession requires a valid session object');
  }
  const target = String(pullUid || '');
  const safePatch = patch && typeof patch === 'object' ? { ...patch } : {};
  delete safePatch.pullUid;

  if (Object.prototype.hasOwnProperty.call(safePatch, 'qty')) {
    safePatch.qty = sanitizePositiveInt(safePatch.qty, 1);
  }
  if (Object.prototype.hasOwnProperty.call(safePatch, 'condition')) {
    safePatch.condition = normalizeCondition(safePatch.condition);
  }
  if (Object.prototype.hasOwnProperty.call(safePatch, 'finish')) {
    safePatch.finish = normalizeFinish(safePatch.finish);
  }
  if (Object.prototype.hasOwnProperty.call(safePatch, 'unitUsd') && safePatch.unitUsd !== null) {
    safePatch.unitUsd = sanitizeNonNegUsd(safePatch.unitUsd, 0);
  }
  if (Object.prototype.hasOwnProperty.call(safePatch, 'marketUsd') && safePatch.marketUsd !== null) {
    safePatch.marketUsd = sanitizeNonNegUsd(safePatch.marketUsd, 0);
  }

  const existingPulls = Array.isArray(session.pulls) ? session.pulls : [];
  const nextPulls = existingPulls.map((row) => {
    if (String(row?.pullUid || '') === target) {
      return {
        ...row,
        ...safePatch,
        pullUid: row.pullUid,
      };
    }
    return { ...row };
  });

  return {
    ...session,
    updatedAt: new Date().toISOString(),
    pulls: nextPulls,
  };
}

/**
 * Compute Rip-a-Pack P&L metrics.
 * Accepts an optional valuateFn(pull, settings) (e.g. portfolio.js valuateItem) for exact parity
 * with Portfolio valuation settings; falls back cleanly to standalone calculation when omitted.
 */
export function computeRipPnl(session, settings = null, valuateFn = null) {
  const pulls = Array.isArray(session?.pulls) ? session.pulls : [];
  const totalCostUsd = sanitizeNonNegUsd(session?.costPaidUsd, 0);
  const packCount = sanitizePositiveInt(session?.packCount, 1);
  const sessionQty = sanitizePositiveInt(session?.qty, 1);
  const totalPacks = packCount * sessionQty;

  const cashPreset = settings?.presets?.lgs_cash || DEFAULT_CASH_PRESET;
  const creditPreset = settings?.presets?.lgs_credit || DEFAULT_CREDIT_PRESET;

  let rawPullsUsd = 0;
  let rawCashUsd = 0;
  let rawCreditUsd = 0;
  let totalCardsQty = 0;
  let hitsCount = 0;
  let topHit = null;
  let topUnitUsd = -1;

  for (let i = 0; i < pulls.length; i++) {
    const pull = pulls[i];
    if (!pull || typeof pull !== 'object') continue;
    const qty = sanitizePositiveInt(pull.qty, 1);
    const condition = normalizeCondition(pull.condition);

    let unitUsd = 0;
    let linePullUsd = 0;
    let lineCashUsd = 0;
    let lineCreditUsd = 0;
    let usedValuateFn = false;

    if (typeof valuateFn === 'function') {
      const val = valuateFn(pull, settings);
      if (
        val &&
        typeof val === 'object' &&
        (val.hasPrice === true ||
          (Number.isFinite(val.totalCondAdj) && val.totalCondAdj > 0) ||
          (Number.isFinite(val.unitCondAdj) && val.unitCondAdj > 0))
      ) {
        usedValuateFn = true;
        unitUsd = Number.isFinite(val.unitCondAdj)
          ? val.unitCondAdj
          : Number.isFinite(val.totalCondAdj)
            ? val.totalCondAdj / qty
            : 0;
        linePullUsd = Number.isFinite(val.totalCondAdj) ? val.totalCondAdj : unitUsd * qty;
        lineCashUsd = Number.isFinite(val.totalCash)
          ? val.totalCash
          : applyHaircut(unitUsd, cashPreset) * qty;
        lineCreditUsd = Number.isFinite(val.totalCredit)
          ? val.totalCredit
          : applyHaircut(unitUsd, creditPreset) * qty;
      }
    }

    if (!usedValuateFn) {
      const baseUnit = extractStandaloneUnitUsd(pull);
      const condMult = resolveConditionMultiplier(condition, settings);
      unitUsd = baseUnit > 0 ? baseUnit * condMult : 0;
      linePullUsd = unitUsd * qty;
      lineCashUsd = applyHaircut(unitUsd, cashPreset) * qty;
      lineCreditUsd = applyHaircut(unitUsd, creditPreset) * qty;
    }

    rawPullsUsd += linePullUsd;
    rawCashUsd += lineCashUsd;
    rawCreditUsd += lineCreditUsd;
    totalCardsQty += qty;

    if (unitUsd >= HIT_THRESHOLD_USD) {
      hitsCount += qty;
    }

    if (unitUsd > 0 && unitUsd > topUnitUsd) {
      topUnitUsd = unitUsd;
      topHit = {
        pullUid: pull.pullUid || null,
        cardId: pull.cardId || '',
        name: pull.name || 'Unknown Card',
        localId: pull.localId || '',
        setId: pull.setId || '',
        setName: pull.setName || '',
        finish: normalizeFinish(pull.finish),
        condition,
        qty,
        unitUsd: round2(unitUsd),
        totalUsd: round2(linePullUsd),
        imageUrl: pull.imageUrl || null,
      };
    }
  }

  const totalPullsUsd = round2(rawPullsUsd);
  const totalCashUsd = round2(rawCashUsd);
  const totalCreditUsd = round2(rawCreditUsd);
  const netPnlUsd = round2(totalPullsUsd - totalCostUsd);

  let status = 'even';
  if (netPnlUsd > 0.01) status = 'profit';
  else if (netPnlUsd < -0.01) status = 'loss';

  const roiPct = totalCostUsd > 0 ? Math.round((netPnlUsd / totalCostUsd) * 1000) / 10 : 0;
  const breakEvenPct =
    totalCostUsd > 0
      ? Math.min(999, Math.round((totalPullsUsd / totalCostUsd) * 1000) / 10)
      : totalPullsUsd > 0
        ? 100
        : 0;

  const perPackCostUsd = totalPacks > 0 ? round2(totalCostUsd / totalPacks) : 0;
  const perPackEvUsd = totalPacks > 0 ? round2(totalPullsUsd / totalPacks) : 0;

  return {
    totalCostUsd,
    totalPullsUsd,
    totalCashUsd,
    totalCreditUsd,
    netPnlUsd,
    roiPct,
    breakEvenPct,
    status,
    pullsCount: pulls.length,
    totalCardsQty,
    hitsCount,
    topHit,
    perPackCostUsd,
    perPackEvUsd,
  };
}
