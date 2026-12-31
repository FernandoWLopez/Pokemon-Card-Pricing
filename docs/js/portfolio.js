/**
 * Portfolio Valuation Math Engine, Haircut Presets, Ranking & SVG Sparkline
 */

export const CONDITION_ORDER = ['NM', 'LP', 'MP', 'HP', 'DMG'];

export const PLATFORM_DEFINITIONS = [
  { key: 'tcgplayerMarket', label: 'TCGplayer Market (USD)', shortLabel: 'TCG Mkt (USD)', group: 'TCGplayer', currency: 'USD' },
  { key: 'tcgplayerLow', label: 'TCGplayer Low (USD)', shortLabel: 'TCG Low (USD)', group: 'TCGplayer', currency: 'USD' },
  { key: 'tcgplayerMid', label: 'TCGplayer Mid (USD)', shortLabel: 'TCG Mid (USD)', group: 'TCGplayer', currency: 'USD' },
  { key: 'cardmarketTrendUsd', label: 'Cardmarket Trend (EUR→USD)', shortLabel: 'CM Trend (EUR→USD)', group: 'Cardmarket', currency: 'EUR→USD' },
  { key: 'cardmarketAvg30Usd', label: 'Cardmarket 30d Avg (EUR→USD)', shortLabel: 'CM 30d (EUR→USD)', group: 'Cardmarket', currency: 'EUR→USD' },
];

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
  useOcr: true,
};

export function formatUsd(amount) {
  if (amount == null || !Number.isFinite(amount)) return '—';
  const formatted = new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(amount);
  return `${formatted} USD`;
}

export function formatEur(amount) {
  if (amount == null || !Number.isFinite(amount)) return '—';
  const formatted = new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'EUR',
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(amount);
  return `${formatted} EUR`;
}

export function getFinishMetrics(pricingBundle, finish) {
  if (!pricingBundle || !pricingBundle.byFinish) return null;
  if (finish && pricingBundle.byFinish[finish]) {
    return pricingBundle.byFinish[finish];
  }
  if (pricingBundle.defaultFinish && pricingBundle.byFinish[pricingBundle.defaultFinish]) {
    return pricingBundle.byFinish[pricingBundle.defaultFinish];
  }
  const firstKey = Object.keys(pricingBundle.byFinish)[0];
  return firstKey ? pricingBundle.byFinish[firstKey] : null;
}

export function computePlatformStats(finishMetrics, settings = DEFAULT_SETTINGS) {
  const activePlatforms = settings.activePlatforms || DEFAULT_SETTINGS.activePlatforms;
  const basisMode = settings.basisMode || 'blendedAvg';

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

  let values = [];
  let usedPlatforms = [];
  for (const def of PLATFORM_DEFINITIONS) {
    if (activePlatforms[def.key]) {
      const v = finishMetrics[def.key];
      if (Number.isFinite(v) && v > 0) {
        values.push(v);
        usedPlatforms.push(def.key);
      }
    }
  }

  let usedFallbackPlatform = false;
  if (values.length === 0) {
    for (const def of PLATFORM_DEFINITIONS) {
      const v = finishMetrics[def.key];
      if (Number.isFinite(v) && v > 0) {
        values.push(v);
        usedPlatforms.push(def.key);
      }
    }
    if (values.length > 0) usedFallbackPlatform = true;
  }

  if (values.length === 0) {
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

  const sorted = [...values].sort((a, b) => a - b);
  const sum = sorted.reduce((acc, n) => acc + n, 0);
  const blendedAvg = sum / sorted.length;
  const mid = Math.floor(sorted.length / 2);
  const blendedMedian =
    sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  const rangeMin = sorted[0];
  const rangeMax = sorted[sorted.length - 1];

  let basisValue = blendedAvg;
  if (basisMode === 'blendedMedian') basisValue = blendedMedian;
  else if (basisMode === 'rangeMin') basisValue = rangeMin;
  else if (basisMode === 'rangeMax') basisValue = rangeMax;

  return {
    values: sorted,
    usedPlatforms,
    blendedAvg,
    blendedMedian,
    rangeMin,
    rangeMax,
    basisValue,
    usedFallbackPlatform,
  };
}

export function applyHaircutPreset(unitValue, preset) {
  if (!Number.isFinite(unitValue) || unitValue <= 0 || !preset) return 0;

  if (preset.type === 'tiered' && Array.isArray(preset.tiers) && preset.tiers.length > 0) {
    let matchedTier = preset.tiers[preset.tiers.length - 1];
    for (const tier of preset.tiers) {
      if (tier.max == null || unitValue < Number(tier.max)) {
        matchedTier = tier;
        break;
      }
    }
    const rate = Math.max(0, Math.min(1, Number(matchedTier?.rate) || 0));
    return Math.max(0, unitValue * rate);
  }

  const rate = Math.max(0, Math.min(1, Number(preset.rate) || 0));
  const flatFee = Math.max(0, Number(preset.flatFee) || 0);
  return Math.max(0, unitValue * rate - flatFee);
}

export function describePreset(preset) {
  if (!preset) return '';
  if (preset.type === 'tiered' && Array.isArray(preset.tiers)) {
    return preset.tiers
      .map((t, idx) => {
        const prevMax = idx > 0 ? preset.tiers[idx - 1].max : 0;
        const pct = Math.round((Number(t.rate) || 0) * 100);
        if (idx === 0 && t.max != null) return `<$${t.max}: ${pct}%`;
        if (t.max == null) return `$${prevMax}+: ${pct}%`;
        return `$${prevMax}–$${t.max}: ${pct}%`;
      })
      .join(' · ');
  }
  const pct = Math.round((Number(preset.rate) || 0) * 100);
  const fee = Number(preset.flatFee) || 0;
  return fee > 0 ? `${pct}% − $${fee.toFixed(2)} ship` : `${pct}%`;
}

export function valuateItem(item, settings = DEFAULT_SETTINGS) {
  const qty = Math.max(1, parseInt(item?.qty, 10) || 1);
  const condition = item?.condition || 'NM';
  const finish = item?.finish || item?.pricing?.defaultFinish || 'holofoil';
  const finishMetrics = getFinishMetrics(item?.pricing, finish);
  const stats = computePlatformStats(finishMetrics, settings);

  const multMap = settings.conditionMultipliers || DEFAULT_SETTINGS.conditionMultipliers;
  const conditionMultiplier =
    Number.isFinite(Number(multMap[condition])) ? Number(multMap[condition]) : 1.0;

  const justTcgExact = finishMetrics?.justTcgByCondition?.[condition];
  const hasJustTcg = Number.isFinite(justTcgExact) && justTcgExact > 0;
  const hasPrice = stats.basisValue != null || hasJustTcg;

  const unitBasis = stats.basisValue ?? (hasJustTcg ? justTcgExact / Math.max(conditionMultiplier, 0.01) : 0);
  const unitCondAdj = hasJustTcg ? justTcgExact : hasPrice ? unitBasis * conditionMultiplier : 0;

  const presets = settings.presets || DEFAULT_SETTINGS.presets;
  const cashPreset = presets.lgs_cash || DEFAULT_SETTINGS.presets.lgs_cash;
  const creditPreset = presets.lgs_credit || DEFAULT_SETTINGS.presets.lgs_credit;
  const activePreset = presets[settings.activePresetId] || cashPreset;

  const unitCash = hasPrice ? applyHaircutPreset(unitCondAdj, cashPreset) : 0;
  const unitCredit = hasPrice ? applyHaircutPreset(unitCondAdj, creditPreset) : 0;
  const unitActivePayout = hasPrice ? applyHaircutPreset(unitCondAdj, activePreset) : 0;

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
    spreadWarning: Boolean(finishMetrics?.spreadWarning),
    spreadRatio: finishMetrics?.spreadRatio ?? null,
    tcgplayerMarket: finishMetrics?.tcgplayerMarket ?? null,
    tcgplayerLow: finishMetrics?.tcgplayerLow ?? null,
    tcgplayerMid: finishMetrics?.tcgplayerMid ?? null,
    cardmarketTrendUsd: finishMetrics?.cardmarketTrendUsd ?? null,
    cardmarketTrendEur: finishMetrics?.cardmarketTrendEur ?? null,
    cardmarketAvg30Eur: finishMetrics?.cardmarketAvg30Eur ?? null,
    eurToUsd: item?.pricing?.eurToUsd ?? null,
    sources: item?.pricing?.sources || { tcgplayer: 'none', cardmarket: 'none', justtcg: 'off' },
  };
}

export function summarizePortfolio(items, settings = DEFAULT_SETTINGS) {
  let totalMarket = 0;
  let totalCondAdj = 0;
  let totalCash = 0;
  let totalCredit = 0;
  let totalActivePayout = 0;
  let totalCards = 0;
  let unpricedCount = 0;
  let spreadWarningCount = 0;
  const conditionCounts = { NM: 0, LP: 0, MP: 0, HP: 0, DMG: 0 };

  for (const item of items) {
    const v = valuateItem(item, settings);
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
    if (v.spreadWarning) spreadWarningCount += 1;
  }

  return {
    totalMarket,
    totalCondAdj,
    totalCash,
    totalCredit,
    totalActivePayout,
    totalCards,
    uniqueCards: items.length,
    unpricedCount,
    spreadWarningCount,
    conditionCounts,
  };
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
  } = {}
) {
  const q = String(query || '').trim().toLowerCase();
  const dir = sortDir === 'asc' ? 1 : -1;

  const enriched = items
    .map((item) => ({ item, val: valuateItem(item, settings) }))
    .filter(({ item, val }) => {
      if (condition !== 'ALL' && item.condition !== condition) return false;
      if (finish !== 'ALL' && item.finish !== finish) return false;
      if (onlyWarnings && !val.spreadWarning) return false;
      if (q) {
        const hay = `${item.name} ${item.localId} ${item.setName} ${item.setId} ${item.cardId}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

  enriched.sort((a, b) => {
    let cmp = 0;
    switch (sortBy) {
      case 'value':
        cmp = a.val.totalCondAdj - b.val.totalCondAdj;
        break;
      case 'cash':
        cmp = a.val.totalCash - b.val.totalCash;
        break;
      case 'credit':
        cmp = a.val.totalCredit - b.val.totalCredit;
        break;
      case 'payout':
        cmp = a.val.totalActivePayout - b.val.totalActivePayout;
        break;
      case 'spread':
        cmp = (a.val.spreadRatio || 0) - (b.val.spreadRatio || 0);
        break;
      case 'condition':
        cmp = CONDITION_ORDER.indexOf(a.item.condition) - CONDITION_ORDER.indexOf(b.item.condition);
        break;
      case 'set':
        cmp = (a.item.setName || '').localeCompare(b.item.setName || '');
        break;
      case 'name':
        cmp = (a.item.name || '').localeCompare(b.item.name || '');
        break;
      case 'addedAt':
      default:
        cmp = (a.item.addedAt || '').localeCompare(b.item.addedAt || '');
        break;
    }
    return cmp * dir;
  });

  return enriched;
}

export function buildSparklineSvg(snapshots, { currentMarket = 0, width = 340, height = 74 } = {}) {
  const pts = Array.isArray(snapshots) ? snapshots.slice(-30) : [];
  const today = new Date().toISOString().slice(0, 10);
  const series = pts.map((s) => ({ date: s.date, value: Number(s.marketTotal) || 0 }));

  if (series.length === 0 && currentMarket > 0) {
    series.push({ date: today, value: currentMarket });
  } else if (series.length > 0 && series[series.length - 1].date === today && currentMarket > 0) {
    series[series.length - 1].value = currentMarket;
  }

  if (series.length === 0) {
    return `<div class="sparkline-empty">Scan &amp; add cards to track your daily portfolio value curve.</div>`;
  }

  const values = series.map((d) => d.value);
  const minVal = Math.min(...values);
  const maxVal = Math.max(...values);
  const span = Math.max(maxVal - minVal, 1);

  const padX = 8;
  const padY = 10;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

  const coords =
    series.length === 1
      ? [
          [padX, padY + innerH * 0.5],
          [padX + innerW, padY + innerH * 0.5],
        ]
      : series.map((d, i) => {
          const x = padX + (i / (series.length - 1)) * innerW;
          const y = padY + innerH - ((d.value - minVal) / span) * innerH;
          return [Number(x.toFixed(1)), Number(y.toFixed(1))];
        });

  const linePath = coords.map((c, i) => `${i === 0 ? 'M' : 'L'}${c[0]},${c[1]}`).join(' ');
  const areaPath = `${linePath} L${coords[coords.length - 1][0]},${height - padY} L${coords[0][0]},${height - padY} Z`;

  const first = values[0];
  const last = values[values.length - 1];
  const delta = last - first;
  const deltaPct = first > 0 ? (delta / first) * 100 : 0;
  const trendClass = delta >= 0 ? 'positive' : 'negative';
  const strokeColor = delta >= 0 ? '#10b981' : '#ef4444';
  const gradId = `sparkGrad_${Math.random().toString(36).slice(2, 7)}`;

  const lastPt = coords[coords.length - 1];
  const labelLeft = series[0].date;
  const labelRight = series[series.length - 1].date;

  return `
    <div class="sparkline-box">
      <div class="sparkline-meta">
        <span class="sparkline-title">Value History (${series.length}d)</span>
        <span class="sparkline-delta ${trendClass}">
          ${delta >= 0 ? '+' : ''}${formatUsd(delta)} (${delta >= 0 ? '+' : ''}${deltaPct.toFixed(1)}%)
        </span>
      </div>
      <svg class="sparkline-svg" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" role="img" aria-label="Portfolio value history chart">
        <defs>
          <linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${strokeColor}" stop-opacity="0.34" />
            <stop offset="100%" stop-color="${strokeColor}" stop-opacity="0.02" />
          </linearGradient>
        </defs>
        <path d="${areaPath}" fill="url(#${gradId})" />
        <path d="${linePath}" fill="none" stroke="${strokeColor}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
        <circle cx="${lastPt[0]}" cy="${lastPt[1]}" r="3.6" fill="${strokeColor}" stroke="#090d16" stroke-width="1.5" />
      </svg>
      <div class="sparkline-axis">
        <span>${labelLeft} · Low ${formatUsd(minVal)}</span>
        <span>High ${formatUsd(maxVal)} · ${labelRight}</span>
      </div>
    </div>
  `;
}
