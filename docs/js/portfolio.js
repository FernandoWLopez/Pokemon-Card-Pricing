/**
 * Portfolio Valuation Math Engine, Haircut Presets, Ranking & SVG Sparkline
 */

export const CONDITION_ORDER = ['NM', 'LP', 'MP', 'HP', 'DMG'];

// Higher quality score = better condition, so 'desc' orders NM -> LP -> MP -> HP -> DMG
const CONDITION_RANK = Object.assign(Object.create(null), {
  NM: 4,
  LP: 3,
  MP: 2,
  HP: 1,
  DMG: 0,
});

const COMBINING_MARKS_RE = /[\u0300-\u036f]/g;

const PORTFOLIO_FINISH_ALIASES = Object.assign(Object.create(null), {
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
});

const ENRICHED_META = new WeakMap();

function escapeHtml(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function normalizePortfolioFinishKey(rawKey) {
  if (typeof rawKey !== 'string') return null;
  const trimmed = rawKey.trim();
  if (!trimmed) return null;
  const compact = trimmed
    .normalize('NFKD')
    .replace(COMBINING_MARKS_RE, '')
    .toLowerCase()
    .replace(/[^a-z0-9]/g, '');
  return PORTFOLIO_FINISH_ALIASES[compact] || trimmed.toLowerCase().replace(/[\s_]+/g, '-');
}

function findByFinishKey(byFinish, targetCanonical) {
  if (Object.prototype.hasOwnProperty.call(byFinish, targetCanonical) && byFinish[targetCanonical]) {
    return byFinish[targetCanonical];
  }
  for (const key in byFinish) {
    if (Object.prototype.hasOwnProperty.call(byFinish, key) && byFinish[key]) {
      if (normalizePortfolioFinishKey(key) === targetCanonical) {
        return byFinish[key];
      }
    }
  }
  return null;
}

function getSortedTiers(tiers) {
  if (!Array.isArray(tiers) || tiers.length === 0) return [];
  const finite = [];
  const openEnded = [];
  for (let i = 0; i < tiers.length; i++) {
    const t = tiers[i];
    if (!t || typeof t !== 'object') continue;
    if (t.max == null || t.max === '') {
      openEnded.push(t);
    } else {
      const m = Number(t.max);
      if (Number.isFinite(m)) {
        finite.push({ tier: t, max: m });
      } else {
        openEnded.push(t);
      }
    }
  }
  finite.sort((a, b) => a.max - b.max);
  const sorted = finite.map((x) => x.tier);
  for (let i = 0; i < openEnded.length; i++) sorted.push(openEnded[i]);
  return sorted;
}

function serializePresetSig(p) {
  if (!p || typeof p !== 'object') return '';
  if (p.type === 'tiered' && Array.isArray(p.tiers)) {
    return `T:${p.tiers.map((t) => `${t?.max ?? ''}@${t?.rate ?? ''}`).join(',')}`;
  }
  return `F:${p.rate ?? ''}@${p.flatFee ?? ''}`;
}

function computeSettingsSig(ctx) {
  const ap = ctx.activeKeys.join(',');
  const mm = ctx.multMap || {};
  const keys = Object.keys(mm).sort();
  const multParts = new Array(keys.length);
  for (let i = 0; i < keys.length; i++) {
    multParts[i] = `${keys[i]}=${mm[keys[i]]}`;
  }
  return [
    ap,
    ctx.basisMode,
    multParts.join(','),
    serializePresetSig(ctx.cashPreset),
    serializePresetSig(ctx.creditPreset),
    serializePresetSig(ctx.activePreset),
  ].join('|');
}

function isEnrichedCompatible(enriched, items, settings) {
  if (!Array.isArray(enriched)) return false;
  const meta = ENRICHED_META.get(enriched);
  if (!meta) {
    return !Array.isArray(items);
  }
  if (Array.isArray(items)) {
    if (meta.items !== items || items.length !== meta.len || enriched.length !== meta.len) {
      return false;
    }
  } else if (enriched.length !== meta.len) {
    return false;
  }
  const ctx = resolveSettingsContext(settings);
  return meta.settingsSig === computeSettingsSig(ctx);
}

const USD_FMT = new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: 'USD',
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

const EUR_FMT = new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: 'EUR',
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

let sparklineGradSeq = 0;

export const PLATFORM_DEFINITIONS = [
  { key: 'tcgplayerMarket', label: 'TCGplayer Market (USD)', shortLabel: 'TCG Mkt (USD)', group: 'TCGplayer', currency: 'USD' },
  { key: 'tcgplayerLow', label: 'TCGplayer Low (USD)', shortLabel: 'TCG Low (USD)', group: 'TCGplayer', currency: 'USD' },
  { key: 'tcgplayerMid', label: 'TCGplayer Mid (USD)', shortLabel: 'TCG Mid (USD)', group: 'TCGplayer', currency: 'USD' },
  { key: 'cardmarketTrendUsd', label: 'Cardmarket Trend (EUR→USD)', shortLabel: 'CM Trend (EUR→USD)', group: 'Cardmarket', currency: 'EUR→USD' },
  { key: 'cardmarketAvg30Usd', label: 'Cardmarket 30d Avg (EUR→USD)', shortLabel: 'CM 30d (EUR→USD)', group: 'Cardmarket', currency: 'EUR→USD' },
];

const PLATFORM_KEYS = PLATFORM_DEFINITIONS.map((def) => def.key);

export const DEFAULT_SETTINGS = {
  settingsVersion: 2,
  activePlatforms: {
    tcgplayerMarket: true,
    tcgplayerLow: false,
    tcgplayerMid: false,
    cardmarketTrendUsd: false,
    cardmarketAvg30Usd: false,
  },
  basisMode: 'blendedAvg', // 'blendedAvg' | 'blendedMedian' | 'rangeMin' | 'rangeMax'
  conditionMultipliers: {
    NM: 1.0,
    LP: 0.85,
    MP: 0.68,
    HP: 0.48,
    DMG: 0.28,
  },
  activePresetId: 'lgs_cash',
  presets: {
    lgs_cash: {
      id: 'lgs_cash',
      label: 'LGS Cash',
      type: 'flat',
      rate: 0.6,
      flatFee: 0,
    },
    lgs_credit: {
      id: 'lgs_credit',
      label: 'LGS Store Credit',
      type: 'flat',
      rate: 0.75,
      flatFee: 0,
    },
    online_net: {
      id: 'online_net',
      label: 'Online Net',
      type: 'flat',
      rate: 0.87,
      flatFee: 1.25,
    },
    tiered_wholesaler: {
      id: 'tiered_wholesaler',
      label: 'Tiered Wholesaler',
      type: 'tiered',
      tiers: [
        { max: 5, rate: 0.4 },
        { max: 25, rate: 0.6 },
        { max: 100, rate: 0.7 },
        { max: null, rate: 0.8 },
      ],
    },
  },
  autoCapture: false,
  ecoMode: true,
  soundEffects: true,
  useOcr: true,
  displayCurrency: 'USD',
  usdToCad: 1.39,
  rapidStackMode: false,
};

function resolveCurrencyAndRate(currencyOrSettings = 'USD', usdToCad = undefined) {
  const currency =
    typeof currencyOrSettings === 'string'
      ? currencyOrSettings.toUpperCase() === 'CAD'
        ? 'CAD'
        : 'USD'
      : currencyOrSettings?.displayCurrency === 'CAD'
        ? 'CAD'
        : 'USD';
  const rawRate =
    usdToCad !== undefined
      ? usdToCad
      : currencyOrSettings && typeof currencyOrSettings === 'object'
        ? currencyOrSettings.usdToCad
        : 1.39;
  const n = Number(rawRate);
  const rate = Number.isFinite(n) && n > 0.8 && n < 2.5 ? n : 1.39;
  return { currency, rate };
}

export function formatUsd(amount) {
  if (amount == null || !Number.isFinite(amount)) return '—';
  const safe = Math.abs(amount) < 0.005 ? 0 : amount;
  const formatted = USD_FMT.format(safe);
  return `${formatted} USD`;
}

export function formatCad(amount) {
  if (amount == null || !Number.isFinite(amount)) return '—';
  const safe = Math.abs(amount) < 0.005 ? 0 : amount;
  const formatted = USD_FMT.format(safe);
  return `${formatted} CAD`;
}

export function formatMoney(usdAmount, currencyOrSettings = 'USD', usdToCad = undefined) {
  if (usdAmount == null || !Number.isFinite(usdAmount)) return '—';
  const { currency, rate } = resolveCurrencyAndRate(currencyOrSettings, usdToCad);
  return currency === 'CAD' ? formatCad(usdAmount * rate) : formatUsd(usdAmount);
}

export function convertUsdToDisplay(usdAmount, currencyOrSettings = 'USD', usdToCad = undefined) {
  if (usdAmount == null || usdAmount === '' || typeof usdAmount === 'boolean') return null;
  const n = Number(usdAmount);
  if (!Number.isFinite(n)) return null;
  const { currency, rate } = resolveCurrencyAndRate(currencyOrSettings, usdToCad);
  const raw = currency === 'CAD' ? n * rate : n;
  const rounded = Math.round(raw * 100) / 100;
  return rounded === 0 ? 0 : rounded;
}

export function convertDisplayToUsd(displayAmount, currencyOrSettings = 'USD', usdToCad = undefined) {
  if (displayAmount == null || displayAmount === '' || typeof displayAmount === 'boolean') return null;
  const n = Number(displayAmount);
  if (!Number.isFinite(n)) return null;
  const { currency, rate } = resolveCurrencyAndRate(currencyOrSettings, usdToCad);
  const raw = currency === 'CAD' ? n / rate : n;
  const rounded = Math.round(raw * 100) / 100;
  return rounded === 0 ? 0 : rounded;
}

export function formatEur(amount) {
  if (amount == null || !Number.isFinite(amount)) return '—';
  const safe = Math.abs(amount) < 0.005 ? 0 : amount;
  const formatted = EUR_FMT.format(safe);
  return `${formatted} EUR`;
}

export function getFinishMetrics(pricingBundle, finish) {
  const byFinish = pricingBundle?.byFinish;
  if (!byFinish || typeof byFinish !== 'object') return null;

  if (finish != null && String(finish).trim() !== '') {
    const raw = String(finish).trim();
    if (Object.prototype.hasOwnProperty.call(byFinish, raw) && byFinish[raw]) {
      return byFinish[raw];
    }
    const norm = normalizePortfolioFinishKey(raw);
    if (norm) {
      const exactNorm = findByFinishKey(byFinish, norm);
      if (exactNorm) return exactNorm;
      // Safe non-edition aliases only (never silently map special variants like
      // pokeball/masterball/cosmos/shadowless/1st-edition-shadowless, 1st-edition <-> unlimited,
      // or reverse <-> holo)
      if (norm === 'holofoil') {
        const alt = findByFinishKey(byFinish, 'unlimited-holofoil');
        if (alt) return alt;
      } else if (norm === 'unlimited-holofoil') {
        const alt = findByFinishKey(byFinish, 'holofoil');
        if (alt) return alt;
      } else if (norm === 'normal') {
        const alt = findByFinishKey(byFinish, 'unlimited');
        if (alt) return alt;
      } else if (norm === 'unlimited') {
        const alt = findByFinishKey(byFinish, 'normal');
        if (alt) return alt;
      }
    }
    return null;
  }

  if (
    pricingBundle.defaultFinish &&
    Object.prototype.hasOwnProperty.call(byFinish, pricingBundle.defaultFinish) &&
    byFinish[pricingBundle.defaultFinish]
  ) {
    return byFinish[pricingBundle.defaultFinish];
  }
  for (const key in byFinish) {
    if (Object.prototype.hasOwnProperty.call(byFinish, key) && byFinish[key]) {
      return byFinish[key];
    }
  }
  return null;
}

function finalizePlatformStats(values, usedPlatforms, basisMode, usedFallbackPlatform) {
  const len = values.length;
  if (len === 0) {
    return {
      values: [],
      usedPlatforms: [],
      blendedAvg: null,
      blendedMedian: null,
      rangeMin: null,
      rangeMax: null,
      basisValue: null,
      usedFallbackPlatform: false,
    };
  }

  if (len === 1) {
    const v0 = values[0];
    return {
      values,
      usedPlatforms,
      blendedAvg: v0,
      blendedMedian: v0,
      rangeMin: v0,
      rangeMax: v0,
      basisValue: v0,
      usedFallbackPlatform,
    };
  }

  if (len === 2) {
    let v0 = values[0];
    let v1 = values[1];
    if (v0 > v1) {
      values[0] = v1;
      values[1] = v0;
      v0 = values[0];
      v1 = values[1];
    }
    const avg = (v0 + v1) * 0.5;
    let basisValue = avg;
    if (basisMode === 'rangeMin') basisValue = v0;
    else if (basisMode === 'rangeMax') basisValue = v1;
    return {
      values,
      usedPlatforms,
      blendedAvg: avg,
      blendedMedian: avg,
      rangeMin: v0,
      rangeMax: v1,
      basisValue,
      usedFallbackPlatform,
    };
  }

  // Insertion sort in-place (len <= 5): avoids array spread & comparator closure overhead
  for (let i = 1; i < len; i++) {
    const cur = values[i];
    let j = i - 1;
    while (j >= 0 && values[j] > cur) {
      values[j + 1] = values[j];
      j--;
    }
    values[j + 1] = cur;
  }

  let sum = 0;
  for (let i = 0; i < len; i++) sum += values[i];
  const blendedAvg = sum / len;
  const mid = len >> 1;
  const blendedMedian =
    (len & 1) === 1 ? values[mid] : (values[mid - 1] + values[mid]) * 0.5;
  const rangeMin = values[0];
  const rangeMax = values[len - 1];

  let basisValue = blendedAvg;
  if (basisMode === 'blendedMedian') basisValue = blendedMedian;
  else if (basisMode === 'rangeMin') basisValue = rangeMin;
  else if (basisMode === 'rangeMax') basisValue = rangeMax;

  return {
    values,
    usedPlatforms,
    blendedAvg,
    blendedMedian,
    rangeMin,
    rangeMax,
    basisValue,
    usedFallbackPlatform,
  };
}

function resolveSettingsContext(settings) {
  const s = settings || DEFAULT_SETTINGS;
  const activePlatforms = s.activePlatforms || DEFAULT_SETTINGS.activePlatforms;
  const activeKeys = [];
  for (let i = 0; i < PLATFORM_KEYS.length; i++) {
    const key = PLATFORM_KEYS[i];
    if (activePlatforms[key]) activeKeys.push(key);
  }
  const presets = s.presets || DEFAULT_SETTINGS.presets;
  const cashPreset = presets.lgs_cash || DEFAULT_SETTINGS.presets.lgs_cash;
  const creditPreset = presets.lgs_credit || DEFAULT_SETTINGS.presets.lgs_credit;
  const activePreset = presets[s.activePresetId] || cashPreset;
  return {
    activeKeys,
    singleActiveKey: activeKeys.length === 1 ? activeKeys[0] : null,
    basisMode: s.basisMode || 'blendedAvg',
    multMap: s.conditionMultipliers || DEFAULT_SETTINGS.conditionMultipliers,
    cashPreset,
    creditPreset,
    activePreset,
  };
}

function computePlatformStatsWithCtx(finishMetrics, ctx) {
  if (!finishMetrics) {
    return {
      values: [],
      usedPlatforms: [],
      blendedAvg: null,
      blendedMedian: null,
      rangeMin: null,
      rangeMax: null,
      basisValue: null,
      usedFallbackPlatform: false,
    };
  }

  // Ultra-fast single-active-platform path (default TCGplayer Market USD)
  if (ctx.singleActiveKey) {
    const k = ctx.singleActiveKey;
    const v = finishMetrics[k];
    if (Number.isFinite(v) && v > 0) {
      return {
        values: [v],
        usedPlatforms: [k],
        blendedAvg: v,
        blendedMedian: v,
        rangeMin: v,
        rangeMax: v,
        basisValue: v,
        usedFallbackPlatform: false,
      };
    }
  } else if (ctx.activeKeys.length > 0) {
    const values = [];
    const usedPlatforms = [];
    const keys = ctx.activeKeys;
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      const v = finishMetrics[k];
      if (Number.isFinite(v) && v > 0) {
        values.push(v);
        usedPlatforms.push(k);
      }
    }
    if (values.length > 0) {
      return finalizePlatformStats(values, usedPlatforms, ctx.basisMode, false);
    }
  }

  const values = [];
  const usedPlatforms = [];
  for (let i = 0; i < PLATFORM_KEYS.length; i++) {
    const k = PLATFORM_KEYS[i];
    const v = finishMetrics[k];
    if (Number.isFinite(v) && v > 0) {
      values.push(v);
      usedPlatforms.push(k);
    }
  }
  return finalizePlatformStats(values, usedPlatforms, ctx.basisMode, values.length > 0);
}

export function computePlatformStats(finishMetrics, settings = DEFAULT_SETTINGS) {
  const s = settings || DEFAULT_SETTINGS;
  const activePlatforms = s.activePlatforms || DEFAULT_SETTINGS.activePlatforms;
  const basisMode = s.basisMode || 'blendedAvg';

  if (!finishMetrics) {
    return {
      values: [],
      usedPlatforms: [],
      blendedAvg: null,
      blendedMedian: null,
      rangeMin: null,
      rangeMax: null,
      basisValue: null,
      usedFallbackPlatform: false,
    };
  }

  const values = [];
  const usedPlatforms = [];
  for (let i = 0; i < PLATFORM_KEYS.length; i++) {
    const k = PLATFORM_KEYS[i];
    if (activePlatforms[k]) {
      const v = finishMetrics[k];
      if (Number.isFinite(v) && v > 0) {
        values.push(v);
        usedPlatforms.push(k);
      }
    }
  }

  if (values.length > 0) {
    return finalizePlatformStats(values, usedPlatforms, basisMode, false);
  }

  for (let i = 0; i < PLATFORM_KEYS.length; i++) {
    const k = PLATFORM_KEYS[i];
    const v = finishMetrics[k];
    if (Number.isFinite(v) && v > 0) {
      values.push(v);
      usedPlatforms.push(k);
    }
  }
  return finalizePlatformStats(values, usedPlatforms, basisMode, values.length > 0);
}

export function applyHaircutPreset(unitValue, preset) {
  if (!Number.isFinite(unitValue) || unitValue <= 0 || !preset) return 0;

  if (preset.type === 'tiered' && Array.isArray(preset.tiers) && preset.tiers.length > 0) {
    const tiers = getSortedTiers(preset.tiers);
    if (tiers.length === 0) return 0;
    let matchedTier = tiers[tiers.length - 1];
    for (let i = 0; i < tiers.length; i++) {
      const tier = tiers[i];
      const maxNum = tier.max == null || tier.max === '' ? null : Number(tier.max);
      if (maxNum == null || !Number.isFinite(maxNum) || unitValue < maxNum) {
        matchedTier = tier;
        break;
      }
    }
    const rawRate = matchedTier?.rate;
    const rateNum = typeof rawRate === 'number' ? rawRate : Number(rawRate);
    const rate = Number.isFinite(rateNum) && rateNum > 0 ? (rateNum < 1 ? rateNum : 1) : 0;
    const out = unitValue * rate;
    return out > 0 ? out : 0;
  }

  const rawRate = preset.rate;
  const rateNum = typeof rawRate === 'number' ? rawRate : Number(rawRate);
  const rate = Number.isFinite(rateNum) && rateNum > 0 ? (rateNum < 1 ? rateNum : 1) : 0;
  const rawFee = preset.flatFee;
  const feeNum = typeof rawFee === 'number' ? rawFee : Number(rawFee);
  const flatFee = Number.isFinite(feeNum) && feeNum > 0 ? feeNum : 0;
  const out = unitValue * rate - flatFee;
  return out > 0 ? out : 0;
}

export function describePreset(preset) {
  if (!preset) return '';
  if (preset.type === 'tiered' && Array.isArray(preset.tiers)) {
    const tiers = getSortedTiers(preset.tiers);
    return tiers
      .map((t, idx) => {
        const prevRaw = idx > 0 ? tiers[idx - 1].max : 0;
        const prevMax = prevRaw != null && prevRaw !== '' && Number.isFinite(Number(prevRaw)) ? Number(prevRaw) : 0;
        const rateNum = Number(t.rate);
        const pct = Math.round((Number.isFinite(rateNum) && rateNum > 0 ? Math.min(1, rateNum) : 0) * 100);
        const maxVal = t.max != null && t.max !== '' && Number.isFinite(Number(t.max)) ? Number(t.max) : null;
        if (idx === 0 && maxVal != null) return `<$${maxVal} USD: ${pct}%`;
        if (maxVal == null) return `$${prevMax}+ USD: ${pct}%`;
        return `$${prevMax}–$${maxVal} USD: ${pct}%`;
      })
      .join(' · ');
  }
  const rateNum = Number(preset.rate);
  const pct = Math.round((Number.isFinite(rateNum) && rateNum > 0 ? Math.min(1, rateNum) : 0) * 100);
  const feeNum = Number(preset.flatFee);
  const fee = Number.isFinite(feeNum) && feeNum > 0 ? feeNum : 0;
  return fee > 0 ? `${pct}% − $${fee.toFixed(2)} USD ship` : `${pct}%`;
}

function valuateItemWithCtx(item, ctx) {
  const rawQty = item?.qty;
  const parsedQty =
    typeof rawQty === 'number'
      ? (Number.isFinite(rawQty) ? Math.trunc(rawQty) : 1)
      : (parseInt(rawQty, 10) || 1);
  const qty = parsedQty >= 1 ? parsedQty : 1;

  const condition = item?.condition || 'NM';
  const pricing = item?.pricing;
  const explicitFinish = item?.finish || pricing?.defaultFinish || null;
  const finish = explicitFinish || 'holofoil';
  const finishMetrics = getFinishMetrics(pricing, explicitFinish);
  const stats = computePlatformStatsWithCtx(finishMetrics, ctx);

  const rawMult = Object.prototype.hasOwnProperty.call(ctx.multMap, condition)
    ? ctx.multMap[condition]
    : undefined;
  const multNum =
    rawMult != null && rawMult !== '' && typeof rawMult !== 'boolean'
      ? (typeof rawMult === 'number' ? rawMult : Number(rawMult))
      : NaN;
  const defaultMult = Object.prototype.hasOwnProperty.call(
    DEFAULT_SETTINGS.conditionMultipliers,
    condition
  )
    ? DEFAULT_SETTINGS.conditionMultipliers[condition]
    : 1.0;
  const conditionMultiplier = Number.isFinite(multNum) && multNum > 0 ? multNum : defaultMult;

  const justTcgExact = finishMetrics?.justTcgByCondition?.[condition];
  const hasJustTcg = Number.isFinite(justTcgExact) && justTcgExact > 0;
  const hasPrice = stats.basisValue != null || hasJustTcg;

  const unitBasis =
    stats.basisValue ?? (hasJustTcg ? justTcgExact / (conditionMultiplier > 0.01 ? conditionMultiplier : 0.01) : 0);
  const unitCondAdj = hasJustTcg ? justTcgExact : hasPrice ? unitBasis * conditionMultiplier : 0;

  const unitCash = hasPrice ? applyHaircutPreset(unitCondAdj, ctx.cashPreset) : 0;
  const unitCredit = hasPrice
    ? (ctx.creditPreset === ctx.cashPreset ? unitCash : applyHaircutPreset(unitCondAdj, ctx.creditPreset))
    : 0;
  const unitActivePayout = hasPrice
    ? (ctx.activePreset === ctx.cashPreset
      ? unitCash
      : ctx.activePreset === ctx.creditPreset
        ? unitCredit
        : applyHaircutPreset(unitCondAdj, ctx.activePreset))
    : 0;

  const rawSr = finishMetrics?.spreadRatio;
  const sr = rawSr != null && rawSr !== '' && typeof rawSr !== 'boolean' ? Number(rawSr) : NaN;
  const spreadRatio = Number.isFinite(sr) && sr > 0 ? Math.round(sr * 100) / 100 : null;
  const spreadWarning = Boolean(finishMetrics?.spreadWarning);
  const buyoutWarning = Boolean(finishMetrics?.buyoutWarning);
  const marketOutlier = Boolean(finishMetrics?.marketOutlier);
  const listingSpikeWarning = Boolean(finishMetrics?.listingSpikeWarning);
  const outlierReason =
    typeof finishMetrics?.outlierReason === 'string' && finishMetrics.outlierReason
      ? finishMetrics.outlierReason
      : null;

  return {
    qty,
    finish,
    condition,
    hasPrice,
    unitBasis,
    conditionMultiplier,
    unitCondAdj,
    unitCash,
    unitCredit,
    unitActivePayout,
    totalMarket: unitBasis * qty,
    totalCondAdj: unitCondAdj * qty,
    totalCash: unitCash * qty,
    totalCredit: unitCredit * qty,
    totalActivePayout: unitActivePayout * qty,
    blendedAvg: stats.blendedAvg,
    blendedMedian: stats.blendedMedian,
    rangeMin: stats.rangeMin,
    rangeMax: stats.rangeMax,
    usedFallbackPlatform: stats.usedFallbackPlatform,
    usedPlatforms: stats.usedPlatforms,
    usedJustTcgCondition: hasJustTcg,
    spreadWarning,
    spreadRatio,
    buyoutWarning,
    marketOutlier,
    listingSpikeWarning,
    outlierReason,
    tcgplayerMarket: finishMetrics?.tcgplayerMarket ?? null,
    tcgplayerLow: finishMetrics?.tcgplayerLow ?? null,
    tcgplayerMid: finishMetrics?.tcgplayerMid ?? null,
    cardmarketTrendUsd: finishMetrics?.cardmarketTrendUsd ?? null,
    cardmarketTrendEur: finishMetrics?.cardmarketTrendEur ?? null,
    cardmarketAvg30Eur: finishMetrics?.cardmarketAvg30Eur ?? null,
    eurToUsd: pricing?.eurToUsd ?? null,
    sources: pricing?.sources || { tcgplayer: 'none', cardmarket: 'none', justtcg: 'off' },
  };
}

export function valuateItem(item, settings = DEFAULT_SETTINGS) {
  return valuateItemWithCtx(item, resolveSettingsContext(settings));
}

function accumulateSummary(entries, uniqueCards) {
  let totalMarket = 0;
  let totalCondAdj = 0;
  let totalCash = 0;
  let totalCredit = 0;
  let totalActivePayout = 0;
  let totalCards = 0;
  let unpricedCount = 0;
  let spreadWarningCount = 0;
  const conditionCounts = { NM: 0, LP: 0, MP: 0, HP: 0, DMG: 0 };

  for (let i = 0; i < entries.length; i++) {
    const v = entries[i].val;
    totalCards += v.qty;
    if (conditionCounts[v.condition] !== undefined) {
      conditionCounts[v.condition] += v.qty;
    }
    if (!v.hasPrice) {
      unpricedCount += 1;
      continue;
    }
    totalMarket += v.totalMarket;
    totalCondAdj += v.totalCondAdj;
    totalCash += v.totalCash;
    totalCredit += v.totalCredit;
    totalActivePayout += v.totalActivePayout;
    if (v.spreadWarning || v.buyoutWarning) spreadWarningCount += 1;
  }

  return {
    totalMarket,
    totalCondAdj,
    totalCash,
    totalCredit,
    totalActivePayout,
    totalCards,
    uniqueCards,
    unpricedCount,
    spreadWarningCount,
    conditionCounts,
  };
}

export function summarizePortfolio(items, settings = DEFAULT_SETTINGS, opts = null) {
  const precomputed = opts?.enriched || opts?.precomputed;
  if (isEnrichedCompatible(precomputed, items, settings)) {
    return accumulateSummary(precomputed, Array.isArray(items) ? items.length : precomputed.length);
  }

  const safeItems = Array.isArray(items) ? items : [];
  const ctx = resolveSettingsContext(settings);
  let totalMarket = 0;
  let totalCondAdj = 0;
  let totalCash = 0;
  let totalCredit = 0;
  let totalActivePayout = 0;
  let totalCards = 0;
  let unpricedCount = 0;
  let spreadWarningCount = 0;
  const conditionCounts = { NM: 0, LP: 0, MP: 0, HP: 0, DMG: 0 };

  for (let i = 0; i < safeItems.length; i++) {
    const v = valuateItemWithCtx(safeItems[i], ctx);
    totalCards += v.qty;
    if (conditionCounts[v.condition] !== undefined) {
      conditionCounts[v.condition] += v.qty;
    }
    if (!v.hasPrice) {
      unpricedCount += 1;
      continue;
    }
    totalMarket += v.totalMarket;
    totalCondAdj += v.totalCondAdj;
    totalCash += v.totalCash;
    totalCredit += v.totalCredit;
    totalActivePayout += v.totalActivePayout;
    if (v.spreadWarning || v.buyoutWarning) spreadWarningCount += 1;
  }

  return {
    totalMarket,
    totalCondAdj,
    totalCash,
    totalCredit,
    totalActivePayout,
    totalCards,
    uniqueCards: safeItems.length,
    unpricedCount,
    spreadWarningCount,
    conditionCounts,
  };
}

function matchesSearchQuery(item, lowerQuery) {
  if (item.name && String(item.name).toLowerCase().includes(lowerQuery)) {
    return true;
  }
  const hay = `${item.name} ${item.localId} ${item.setName} ${item.setId} ${item.cardId}`.toLowerCase();
  return hay.includes(lowerQuery);
}

function sortEnrichedRows(enriched, sortBy, sortDir) {
  if (enriched.length <= 1) return enriched;
  const dir = sortDir === 'asc' ? 1 : -1;
  const makeMonetaryCmp = (getVal) => (a, b) => {
    const aHas = Boolean(a.val.hasPrice);
    const bHas = Boolean(b.val.hasPrice);
    if (aHas !== bHas) return aHas ? -1 : 1; // unpriced rows always last
    return (getVal(a) - getVal(b)) * dir;
  };
  let cmpFn;
  switch (sortBy) {
    case 'value':
      cmpFn = makeMonetaryCmp((r) => r.val.totalCondAdj);
      break;
    case 'cash':
      cmpFn = makeMonetaryCmp((r) => r.val.totalCash);
      break;
    case 'credit':
      cmpFn = makeMonetaryCmp((r) => r.val.totalCredit);
      break;
    case 'payout':
      cmpFn = makeMonetaryCmp((r) => r.val.totalActivePayout);
      break;
    case 'spread':
      cmpFn = (a, b) => {
        const aHas = a.val.spreadRatio != null;
        const bHas = b.val.spreadRatio != null;
        if (aHas !== bHas) return aHas ? -1 : 1;
        return ((a.val.spreadRatio || 0) - (b.val.spreadRatio || 0)) * dir;
      };
      break;
    case 'condition':
      cmpFn = (a, b) => {
        const ra = CONDITION_RANK[a.val.condition];
        const rb = CONDITION_RANK[b.val.condition];
        const aKnown = ra !== undefined;
        const bKnown = rb !== undefined;
        if (aKnown !== bKnown) return aKnown ? -1 : 1; // unknown conditions always last
        if (!aKnown) return 0;
        return (ra - rb) * dir;
      };
      break;
    case 'set':
      cmpFn = (a, b) => (a.item.setName || '').localeCompare(b.item.setName || '') * dir;
      break;
    case 'name':
      cmpFn = (a, b) => (a.item.name || '').localeCompare(b.item.name || '') * dir;
      break;
    case 'addedAt':
    default:
      cmpFn = (a, b) => (a.item.addedAt || '').localeCompare(b.item.addedAt || '') * dir;
      break;
  }
  enriched.sort(cmpFn);
  return enriched;
}

export function filterAndSortItems(
  items,
  settings = DEFAULT_SETTINGS,
  {
    query = '',
    condition = 'ALL',
    finish = 'ALL',
    onlyWarnings = false,
    sortBy = 'value',
    sortDir = 'desc',
    precomputed = null,
    enriched: enrichedInput = null,
  } = {}
) {
  const lowerQuery = query ? String(query).trim().toLowerCase() : '';
  const candidateEnriched = Array.isArray(enrichedInput)
    ? enrichedInput
    : Array.isArray(precomputed)
      ? precomputed
      : null;
  const sourceEnriched = isEnrichedCompatible(candidateEnriched, items, settings)
    ? candidateEnriched
    : null;

  const filtered = [];
  if (sourceEnriched) {
    for (let i = 0; i < sourceEnriched.length; i++) {
      const entry = sourceEnriched[i];
      const item = entry.item;
      const val = entry.val;
      if (condition !== 'ALL' && val.condition !== condition) continue;
      if (finish !== 'ALL' && val.finish !== finish) continue;
      if (onlyWarnings && !val.spreadWarning && !val.buyoutWarning) continue;
      if (lowerQuery && !matchesSearchQuery(item, lowerQuery)) continue;
      filtered.push(entry);
    }
  } else {
    const safeItems = Array.isArray(items) ? items : [];
    const ctx = resolveSettingsContext(settings);
    for (let i = 0; i < safeItems.length; i++) {
      const item = safeItems[i];
      if (lowerQuery && !matchesSearchQuery(item, lowerQuery)) continue;
      const val = valuateItemWithCtx(item, ctx);
      if (condition !== 'ALL' && val.condition !== condition) continue;
      if (finish !== 'ALL' && val.finish !== finish) continue;
      if (onlyWarnings && !val.spreadWarning && !val.buyoutWarning) continue;
      filtered.push({ item, val });
    }
  }

  return sortEnrichedRows(filtered, sortBy, sortDir);
}

/**
 * Single-pass portfolio evaluator returning { summary, rows, enriched } without double-valuating items.
 */
export function evaluatePortfolio(items, settings = DEFAULT_SETTINGS, opts = {}) {
  const safeItems = Array.isArray(items) ? items : [];
  const ctx = resolveSettingsContext(settings);
  const len = safeItems.length;
  const enriched = new Array(len);

  let totalMarket = 0;
  let totalCondAdj = 0;
  let totalCash = 0;
  let totalCredit = 0;
  let totalActivePayout = 0;
  let totalCards = 0;
  let unpricedCount = 0;
  let spreadWarningCount = 0;
  const conditionCounts = { NM: 0, LP: 0, MP: 0, HP: 0, DMG: 0 };

  for (let i = 0; i < len; i++) {
    const item = safeItems[i];
    const v = valuateItemWithCtx(item, ctx);
    enriched[i] = { item, val: v };
    totalCards += v.qty;
    if (conditionCounts[v.condition] !== undefined) {
      conditionCounts[v.condition] += v.qty;
    }
    if (!v.hasPrice) {
      unpricedCount += 1;
      continue;
    }
    totalMarket += v.totalMarket;
    totalCondAdj += v.totalCondAdj;
    totalCash += v.totalCash;
    totalCredit += v.totalCredit;
    totalActivePayout += v.totalActivePayout;
    if (v.spreadWarning || v.buyoutWarning) spreadWarningCount += 1;
  }

  ENRICHED_META.set(enriched, {
    items: safeItems,
    len,
    settingsSig: computeSettingsSig(ctx),
  });

  const summary = {
    totalMarket,
    totalCondAdj,
    totalCash,
    totalCredit,
    totalActivePayout,
    totalCards,
    uniqueCards: len,
    unpricedCount,
    spreadWarningCount,
    conditionCounts,
  };

  const rows = filterAndSortItems(safeItems, settings, { ...opts, enriched });
  return { summary, rows, enriched };
}

export function buildSparklineSvg(snapshots, { currentMarket = null, width = 340, height = 74 } = {}) {
  const safeW = Number.isFinite(Number(width)) && Number(width) > 20 ? Number(width) : 340;
  const safeH = Number.isFinite(Number(height)) && Number(height) > 20 ? Number(height) : 74;
  const hasSnaps = Array.isArray(snapshots) && snapshots.length > 0;
  const start = hasSnaps ? Math.max(0, snapshots.length - 30) : 0;
  let len = hasSnaps ? snapshots.length - start : 0;
  const today = new Date().toISOString().slice(0, 10);
  const hasCurrentMarket =
    currentMarket != null && Number.isFinite(currentMarket) && currentMarket >= 0;

  let values;
  let labelLeft;
  let labelRight;

  if (len === 0) {
    if (!(hasCurrentMarket && currentMarket > 0)) {
      return `<div class="sparkline-empty">Scan &amp; add cards to track your daily portfolio value curve.</div>`;
    }
    len = 1;
    values = [currentMarket];
    labelLeft = today;
    labelRight = today;
  } else {
    values = new Array(len);
    for (let i = 0; i < len; i++) {
      const n = Number(snapshots[start + i]?.marketTotal);
      values[i] = Number.isFinite(n) && n >= 0 ? n : 0;
    }
    labelLeft = String(snapshots[start]?.date ?? '');
    labelRight = String(snapshots[start + len - 1]?.date ?? '');
    if (labelRight === today && hasCurrentMarket) {
      values[len - 1] = currentMarket;
    }
  }

  let minVal = values[0];
  let maxVal = values[0];
  for (let i = 1; i < len; i++) {
    const v = values[i];
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
  }
  const span = maxVal - minVal > 1 ? maxVal - minVal : 1;

  const padX = 10;
  const padY = 12;
  const innerW = safeW - padX * 2;
  const innerH = safeH - padY * 2;

  let linePath;
  let firstX;
  let lastX;
  let lastY;

  if (len === 1) {
    firstX = padX;
    lastX = padX + innerW;
    lastY = padY + innerH * 0.5;
    linePath = `M${firstX},${lastY} L${lastX},${lastY}`;
  } else {
    const invSpan = innerH / span;
    const stepX = innerW / (len - 1);
    linePath = '';
    for (let i = 0; i < len; i++) {
      const x = Math.round((padX + i * stepX) * 10) / 10;
      const y = Math.round((padY + innerH - (values[i] - minVal) * invSpan) * 10) / 10;
      if (i === 0) {
        firstX = x;
        linePath = `M${x},${y}`;
      } else {
        linePath += ` L${x},${y}`;
      }
      if (i === len - 1) {
        lastX = x;
        lastY = y;
      }
    }
  }

  const areaPath = `${linePath} L${lastX},${safeH - padY} L${firstX},${safeH - padY} Z`;

  const first = values[0];
  const last = values[len - 1];
  const rawDelta = last - first;
  const delta = Math.abs(rawDelta) < 0.005 ? 0 : rawDelta;
  const rawDeltaPct = first > 0 ? (delta / first) * 100 : 0;
  const deltaPct = Math.abs(rawDeltaPct) < 0.05 ? 0 : rawDeltaPct;
  const trendClass = delta >= 0 ? 'positive' : 'negative';
  const strokeColor = delta >= 0 ? '#10b981' : '#ef4444';
  const gradId = `sparkGrad_${++sparklineGradSeq}`;
  const safeLabelLeft = escapeHtml(labelLeft);
  const safeLabelRight = escapeHtml(labelRight);

  return `
    <div class="sparkline-box">
      <div class="sparkline-meta" style="flex-wrap:wrap;gap:4px 12px;">
        <span class="sparkline-title">Value History (${len}d)</span>
        <span class="sparkline-delta ${trendClass}">
          ${delta >= 0 ? '+' : ''}${formatUsd(delta)} (${delta >= 0 ? '+' : ''}${deltaPct.toFixed(1)}%)
        </span>
      </div>
      <svg class="sparkline-svg" viewBox="0 0 ${safeW} ${safeH}" preserveAspectRatio="none" role="img" aria-label="Portfolio value history chart">
        <defs>
          <linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${strokeColor}" stop-opacity="0.34" />
            <stop offset="100%" stop-color="${strokeColor}" stop-opacity="0.02" />
          </linearGradient>
        </defs>
        <path d="${areaPath}" fill="url(#${gradId})" />
        <path d="${linePath}" fill="none" stroke="${strokeColor}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke" />
        <circle cx="${lastX}" cy="${lastY}" r="3.6" fill="${strokeColor}" stroke="#090d16" stroke-width="1.5" />
      </svg>
      <div class="sparkline-axis" style="flex-wrap:wrap;gap:4px 12px;">
        <span>${safeLabelLeft} · Low ${formatUsd(minVal)}</span>
        <span>High ${formatUsd(maxVal)} · ${safeLabelRight}</span>
      </div>
    </div>
  `;
}
