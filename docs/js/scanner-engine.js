/**
 * Browser-side Pokémon Card Scanner Engine — PokéVault V7 DINOv3 Multi-Domain Vision + OCR (pure ES6, zero-build).
 *
 * Implements CONTRACTS.md verbatim + 100% dual-parity with ml/recognizer.py & ml/fusion_config.json v8.0.0:
 *   - initScanner(onProgress)
 *   - getScannerStatus()
 *   - searchCatalog(query, limit)
 *   - detectCardsInImage(source, options)
 *   - identifyCard(cropCanvas, options)
 *
 * V7 Features:
 *   - Native DecompressionStream('gzip') decompression of V7 multi-domain assets (manifest v3.0.0):
 *       embeddings-int8.bin.gz (384-D sharp CLS), embeddings-blur-int8.bin.gz (384-D 3view_balanced CLS+0.60*PatchMean),
 *       spatial-layout-int8.bin.gz (366-D blur-immune spatial layout), phash-index.bin.gz (28B), cards-meta.json.gz
 *   - Low-RAM typed arrays (~26 MB total in browser) + IndexedDB persistence keyed by v7:manifest v3.0.0
 *   - Direct onnxruntime-web@1.20.1 DINOv3 ViT-S+/16 Q4 loader (`./dinov3-loader.js`) — zero external transformers wrapper
 *   - Single DINOv3 forward pass (bit-exact Pillow BILINEAR 224x224, patchTokenStart=5) extracts q_cls, q_patch, and q_blur
 *   - Bit-exact JS mirror of ml/spatial_layout.py (exact integer box-bins, per_channel_chroma, artWeight=0.85)
 *   - Per-query z-score calibration + sharpness-adaptive multi-domain fusion + smooth sigmoid calibration
 *   - Image quality assessment (measureImageQuality), gentle enhancement (enhanceForRecognition),
 *     blurry-crop OCR suppression (isBlurry), 88% center-crop TTA, and _ringCrop fallback view selection
 */

import {
  CANONICAL_W,
  CANONICAL_H,
  detectCardsInCanvas,
  sourceToCanvas,
} from './quad-detector.js?v=13';
import {
  measureImageQuality,
  enhanceForRecognition,
} from './image-enhance.js?v=13';
import {
  normalizeAlnum,
  parseSerialText,
  stripLeadingZeros,
  runCardOcr,
  scoreOcrName,
  scoreOcrSerial,
  terminateOcrWorker,
} from './ocr-parser.js?v=13';
import {
  initNumberReader,
  isNumberReaderReady,
  readCardNumberAndFit,
  disposeNumberReaderSession,
} from './number-reader.js?v=13';
import { verifyCandidates, clearVerifierCache } from './card-verifier.js?v=13';
import { detectCardMarks } from './card-marks.js?v=13';
import { classifyFoil, scoreFinishCompatibility } from './foil-detector.js?v=13';
import {
  DINOV3_MODEL_CONFIG,
  loadDinov3Session,
  embedCardCrop,
  isDinov3Ready,
} from './dinov3-loader.js?v=13';

const IDB_NAME = 'pokemon-card-scanner-index';
const IDB_VERSION = 1;
const IDB_STORE = 'blobs';

// Mirrors ml/fusion_config.json v8.0.0 identically
const FUSION_CONFIG = {
  version: '8.0.0',
  dinov2InputSize: 224,
  imagenetMean: [0.485, 0.456, 0.406],
  imagenetStd: [0.229, 0.224, 0.225],
  excludePocketByDefault: true,
  v2: {
    patchTokenStart: 5,
    patchMeanAlpha: 0.60,
    blurrySharpnessThreshold: 48.0,
    sharpRampLow: 20.0,
    sharpRampHigh: 62.0,
    crispSharpnessLow: 65.0,
    crispSharpnessHigh: 95.0,
    domainWeightsSharp: { sharp: 0.60, blur: 0.24, spatial: 0.16 },
    domainWeightsCrisp: { sharp: 0.64, blur: 0.22, spatial: 0.14 },
    domainWeightsBlurry: { sharp: 0.12, blur: 0.48, spatial: 0.40 },
    spatialConfLow: 0.38,
    spatialConfHigh: 0.72,
    spatialConfMin: 0.12,
    spatialZFloor: -0.5,
    discordantBlurLag: 1.6,
    discordantBlurDamp: 0.30,
    discordantSpatialLag: 1.6,
    discordantSpatialDamp: 0.25,
    zSigmoidMid: 3.0,
    zSigmoidScale: 2.05,
    ttaCropFrac: 0.88,
    ttaMarginOffset: 0.10,
    ttaTriggerSharpnessBelow: 48.0,
    ttaTriggerVisBelow: 0.68,
    ringCropTriggerSharpnessBelow: 60.0,
    ringCropTriggerVisBelow: 0.74,
    ringCropWinMargin: 0.08,
    altCropTriggerZBelow: 5.3,
    altCropTriggerVisBelow: 0.76,
    altCropWinMarginZ: 99.0,
    altCropWinMinZ: 5.2,
    altCropUnlockOcrNameMin: 0.55,
    altCropUnlockOcrNameMaxOrig: 0.25,
    altCropUnlockOcrMaxZDrop: 1.35,
    altCropUnlockMinZ: 3.5,
    adapterEnabled: true,
    adapterFile: 'data/adapter-weights.bin.gz',
    adapterAlphaSharpS: 0.7,
    adapterAlphaBlurS: 0.9,
    adapterAlphaSharpB: 0.8,
    adapterAlphaBlurB: 0.9,
  },
  numberReader: {
    enabled: true,
    grid: 'balanced',
    maxCandidates: 8,
    triggerScoreGap: 0.12,
    triggerVisualBelow: 0.80,
    votesGate: 5,
    numfitGate: -6.5,
    numfitScale: 5.0,
    abstainVotes: 10,
    abstainMargin: 0.8,
    abstainTop1Gap: 2.5,
    fitSameSpeciesOnly: true,
    fitVisualGap: 0.06,
    fitVisualGapReprint: 0.10,
    fitWeight: 0.12,
    freeWeight: 0.18,
    freeVisualGap: 0.22,
  },
  verifier: {
    enabled: true,
    maxPrints: 5,
    weight: 0.24,
    maxVisualToRun: 0.78,
    triggerScoreGap: 0.10,
    triggerVisualBelow: 0.72,
    clearOcrSerialTop1: 0.95,
    clearOcrSerialTop2Below: 0.50,
    minOkCandidates: 2,
    sameArtworkEnabled: true,
    sameArtworkMinSiblings: 2,
    sameArtworkMaxPrints: 5,
    sameArtworkScoreGap: 0.05,
    sameArtworkVisualGap: 0.06,
    sameArtworkMinMargin: 0.12,
    sameArtworkFallbackGeneral: true,
    sameArtworkCrnnFitSep: 0.35,
    sameArtworkWeight: 0.24,
    sameArtworkPoolSize: 6,
  },
  foilTieBreaker: {
    enabled: true,
    weight: 0.035,
    maxCandidates: 5,
    scoreGap: 0.035,
    visualGap: 0.045,
    sameArtworkCosine: 0.78,
    minConfidence: 0.25,
    sameSpeciesOnly: true,
    clearOcrSerialTop1: 0.95,
    clearOcrSerialTop2Below: 0.50,
    clearCrnnFitSep: 0.35,
  },
  phash: {
    fullWeight: 0.45,
    artworkWeight: 0.55,
    artworkBox: [0.08, 0.12, 0.92, 0.52],
  },
  retrieval: {
    shortlistSize: 220,
    ocrRescueLimit: 30,
    defaultTopK: 5,
    try180FlipBelowVisual: 0.80,
    try180FlipBelowPhash: 0.72,
    try180FlipTieMargin: 0.03,
    try180FlipTieMaxZ: 6.0,
    flipOrientGainMin: 0.045,
    try90FlipMaxZ: 4.2,
    try90FlipMaxOcrName: 0.35,
    try90FlipWinMarginZ: 0.80,
  },
  ocrVisualGate: {
    fullPowerGap: 0.08,
    decaySpan: 0.14,
    minGate: 0.15,
  },
  weights: {
    fullWithOcr: { visual: 0.60, phash: 0.05, color: 0.03, ocrName: 0.12, ocrSerial: 0.20 },
    fullWithNameOnly: { visual: 0.76, phash: 0.05, color: 0.04, ocrName: 0.15, ocrSerial: 0.00 },
    fullWithSerialOnly: { visual: 0.68, phash: 0.05, color: 0.03, ocrName: 0.00, ocrSerial: 0.24 },
    fullNoOcr: { visual: 0.90, phash: 0.06, color: 0.04, ocrName: 0.00, ocrSerial: 0.00 },
    blurNoOcr: { visual: 0.95, phash: 0.03, color: 0.02, ocrName: 0.00, ocrSerial: 0.00 },
    phashOnlyWithOcr: { visual: 0.00, phash: 0.42, color: 0.16, ocrName: 0.18, ocrSerial: 0.24 },
    phashOnlyNoOcr: { visual: 0.00, phash: 0.74, color: 0.26, ocrName: 0.00, ocrSerial: 0.00 },
  },
  lookAlike: {
    visualTopMargin: 0.045,
    visualMinHigh: 0.78,
    scoreTopMargin: 0.045,
    sameNameVisualMin: 0.56,
    sameNameVisualGap: 0.22,
    sameNameScoreGap: 0.18,
    speciesTokenGap: 0.14,
    catalogTwinCosine: 0.72,
    visualTensionMargin: 0.02,
  },
};

// V15 Visual-First Fast Path & Compact-First CRNN thresholds
const FAST_PATH_MIN_VISUAL = 0.78;
const FAST_PATH_MIN_Z = 5.2;
const FAST_PATH_MIN_SCORE_GAP = 0.08;
const COMPACT_CRNN_DECISIVE_MARGIN = 1.8;
const NEAR_SPECIES_MAX_VIS_GAP = 0.14;

const DEFAULT_SPATIAL_CONFIG = {
  dim: 366,
  fullGrid: [8, 12],
  useArtBox: true,
  artGrid: [6, 4],
  artBox: [0.08, 0.12, 0.92, 0.52],
  artWeight: 0.85,
  normMode: 'per_channel_chroma',
  chromaWeight: 0.35,
  eps: 0.001,
  resample: 'box',
  quantMode: 'fixed',
  quantScale: 127.0,
};

const POCKET_SET_RE = /^(?:A\d+[a-z]?|B\d+[a-z]?|P-[A-Z])$/;
const BASE_NAME_SUFFIX_RE = /(?:[\s\-]+(?:ex|gx|vmax|vstar|v-union|v|break|prime|legend|lv\.?\s*x|star|\u03b4|delta|prism\s*star|tag\s*team))+\s*$/i;
const SPECIES_POSSESSIVE_RE = /^.+?['\u2019]s\s+/i;
const SPECIES_PREFIX_RE = /^(?:mega|m|primal|shining|dark|light|radiant|alolan|galarian|hisuian|paldean|flying|surfing|detective|armored|origin\s+forme|shadow\s+rider|ice\s+rider|rapid\s+strike|single\s+strike|fusion\s+strike)\s+/i;
const SPECIES_SUFFIX_RE = /(?:[\s\-]+(?:ex|gx|vmax|vstar|v-union|v|break|prime|legend|lv\.?\s*x|star|\u2606|\u25c7|\u03b4|delta|prism\s*star|tag\s*team|x|y|gl|fb|e4|sp|g|c|4))+\s*$/i;
const UPSIDE_DOWN_CUE_RE = /(?:\bdH\b|lepeds|8Jeu3|qOVN|ezoz|T35V|39VLS|U01J|UOP!P)/i;
// Anniversary Classic Collection subsets whose physical cards print the original set's historical serial number
const CLASSIC_REPRINT_SETS = new Set(['30th-c', 'cel25cc']);

// V5 Contextual sibling surfacing constants (100% dual-parity with ml/recognizer.py)
const SIBLING_WEAK_VISUAL_GAP = 0.08;
const SIBLING_WEAK_SCORE_GAP = 0.06;
const SIBLING_MAX_RELATED = 6;

// V5 Card finish bitmask flags (1 byte per card in docs/data/card-finishes.bin.gz)
const FINISH_NORMAL = 1;
const FINISH_HOLOFOIL = 2;
const FINISH_REVERSE_HOLOFOIL = 4;
const FINISH_FIRST_EDITION = 8;
const FINISH_PROMO = 16;
const FINISH_FULL_ART_OR_ULTRA = 32;

const REFINE_DIGIT_MAP = { O: '0', o: '0', Q: '0', I: '1', l: '1', '|': '1' };
const REFINE_SUBSET_FRAC_RE = /^(TG|GG|RC|SV|SH|SL|AR|RT|H)\s*([0-9OoIl|]{1,3})\s*[/\\]\s*(TG|GG|RC|SV|SH|SL|AR|RT|H)?\s*([0-9OoIl|]{1,3})$/i;
const REFINE_PROMO_RE = /^(SWSH|HGSS|SVP|BW|XY|SM|DP|MEP)\s*(?:-|EN|EM|CN)?\s*([0-9OoIl|]{1,4})(?:\s*[/\\]\s*([0-9OoIl|]{1,3}))?$/i;
const REFINE_SUBSET_SOLO_RE = /^(TG|GG|RC|SV|SH|SL|AR|RT|H)\s*-?\s*([0-9OoIl|]{1,3})$/i;
const REFINE_STD_FRAC_RE = /^([0-9OoIl|]{1,4})\s*[/\\]\s*([0-9OoIl|]{1,4})$/;
const REFINE_NUM_ONLY_RE = /^([0-9OoIl|]{1,4})$/;
const REFINE_PROMO_SET_MAP = {
  BW: 'bwp',
  SWSH: 'swshp',
  XY: 'xyp',
  SM: 'smp',
  SVP: 'svp',
  DP: 'dpp',
  HGSS: 'hgssp',
  MEP: 'mep',
};
const FINISH_ALIASES = {
  '': 'any',
  any: 'any',
  all: 'any',
  auto: 'any',
  holo: 'holofoil',
  holofoil: 'holofoil',
  foil: 'holofoil',
  unlimitedholo: 'holofoil',
  unlimitedholofoil: 'holofoil',
  reverse: 'reverseHolofoil',
  reverseholo: 'reverseHolofoil',
  reverseholofoil: 'reverseHolofoil',
  rev: 'reverseHolofoil',
  revholo: 'reverseHolofoil',
  normal: 'normal',
  nonholo: 'normal',
  nonfoil: 'normal',
  standard: 'normal',
  regular: 'normal',
  unlimited: 'normal',
  '1st': 'firstEdition',
  '1sted': 'firstEdition',
  '1stedition': 'firstEdition',
  first: 'firstEdition',
  firstedition: 'firstEdition',
  '1steditionholofoil': 'firstEdition',
  '1steditionnormal': 'firstEdition',
  fullart: 'fullArt',
  ultra: 'fullArt',
  ultrarare: 'fullArt',
  fullartorultra: 'fullArt',
  sir: 'fullArt',
  ir: 'fullArt',
  sar: 'fullArt',
  altart: 'fullArt',
  secret: 'fullArt',
  secretrare: 'fullArt',
};

export function computeSuggestedFinish(marks, finishMask = 0, foilRes = null) {
  const mask = Number(finishMask) || 0;
  if (marks && marks.firstEdition) {
    return (mask & FINISH_HOLOFOIL) ? '1stEditionHolofoil' : '1stEditionNormal';
  }
  if (marks && marks.ecardReading === 'bars' && (mask & FINISH_REVERSE_HOLOFOIL)) {
    return 'reverseHolofoil';
  }
  if (foilRes && typeof foilRes === 'object') {
    const pred = String(foilRes.predictedFinish || 'uncertain').trim().toLowerCase();
    const conf = Number(foilRes.confidence || 0);
    if (pred !== 'uncertain' && conf >= 0.45) {
      if ((pred === 'reverse-holofoil' || pred === 'reverseholofoil') && (mask & FINISH_REVERSE_HOLOFOIL)) {
        return 'reverseHolofoil';
      }
      if (pred === 'holofoil') {
        if (mask & (FINISH_HOLOFOIL | FINISH_FULL_ART_OR_ULTRA)) {
          return 'holofoil';
        }
        if ((mask & FINISH_REVERSE_HOLOFOIL) && (mask & FINISH_NORMAL)) {
          return 'reverseHolofoil';
        }
      }
      if (pred === 'normal' && (mask & FINISH_NORMAL)) {
        return 'normal';
      }
    }
  }
  if ((mask & FINISH_HOLOFOIL) && !(mask & FINISH_NORMAL)) {
    return 'holofoil';
  }
  if ((mask & FINISH_NORMAL) && !(mask & FINISH_HOLOFOIL)) {
    return 'normal';
  }
  if ((mask & FINISH_REVERSE_HOLOFOIL) && !(mask & (FINISH_NORMAL | FINISH_HOLOFOIL | FINISH_FULL_ART_OR_ULTRA))) {
    return 'reverseHolofoil';
  }
  if (mask & FINISH_FULL_ART_OR_ULTRA) return 'holofoil';
  if (mask & FINISH_HOLOFOIL) return 'holofoil';
  if (mask & FINISH_NORMAL) return 'normal';
  return 'holofoil';
}

function normalizeFinish(rawFinish) {
  const key = String(rawFinish || '').trim().toLowerCase().replace(/[\s_\-]+/g, '');
  return FINISH_ALIASES[key] || 'any';
}

function fixRefineDigits(str) {
  let out = '';
  const s = String(str || '');
  for (let i = 0; i < s.length; i++) {
    const ch = REFINE_DIGIT_MAP[s[i]] ?? s[i];
    if (ch >= '0' && ch <= '9') out += ch;
  }
  return out;
}

function parseRefineSerial(rawSerial) {
  const empty = {
    rawSerial: '',
    normalizedSerial: '',
    localPart: '',
    promoSetHint: null,
    setTotal: null,
    isPartial: false,
  };
  const raw = String(rawSerial || '').trim();
  if (!raw) return empty;
  const cleaned = raw.replace(/^[\s#]+/, '').replace(/\s+/g, ' ').trim();
  if (!cleaned) return empty;

  // 1. Alphanumeric subset/gallery fraction (TG05/TG30, SL1/95, SL1/SL11, RC21/RC25, SV10/SV94, H1/H32)
  let m = cleaned.match(REFINE_SUBSET_FRAC_RE);
  if (m) {
    const prefix = m[1].toUpperCase();
    const numS = fixRefineDigits(m[2]);
    const denPrefix = (m[3] || '').toUpperCase();
    const denS = fixRefineDigits(m[4]);
    const numI = numS ? parseInt(numS, 10) : 0;
    const denI = denS ? parseInt(denS, 10) : 0;
    if (numI >= 1 && denI >= 1) {
      const localPart = `${prefix}${numS}`;
      const denDisplay = denPrefix ? `${denPrefix}${denS}` : String(denI);
      return {
        rawSerial: cleaned,
        normalizedSerial: `${localPart}/${denDisplay}`,
        localPart,
        promoSetHint: null,
        setTotal: denI,
        isPartial: false,
      };
    }
  }

  // 2. Known promo code (BW38, SWSH123, SVP 044, XY76, SM138, DP51, HGSS01, MEP001)
  m = cleaned.match(REFINE_PROMO_RE);
  if (m) {
    const prefix = m[1].toUpperCase();
    const numS = fixRefineDigits(m[2]);
    const denS = m[3] ? fixRefineDigits(m[3]) : '';
    const numI = numS ? parseInt(numS, 10) : 0;
    const denI = denS ? parseInt(denS, 10) : 0;
    if (numI >= 1) {
      const code = `${prefix}${numS}`;
      const norm = denI >= 1 ? `${code}/${denI}` : code;
      const localPart = prefix === 'SVP' ? numS : code;
      return {
        rawSerial: cleaned,
        normalizedSerial: norm,
        localPart,
        promoSetHint: REFINE_PROMO_SET_MAP[prefix] || null,
        setTotal: denI >= 1 ? denI : null,
        isPartial: false,
      };
    }
  }

  // 3. Standalone subset/gallery code (SL1, TG05, GG45, RC21, SV10, SH1, AR1, RT1, H1)
  m = cleaned.match(REFINE_SUBSET_SOLO_RE);
  if (m) {
    const prefix = m[1].toUpperCase();
    const numS = fixRefineDigits(m[2]);
    const numI = numS ? parseInt(numS, 10) : 0;
    if (numI >= 1) {
      const code = `${prefix}${numS}`;
      return {
        rawSerial: cleaned,
        normalizedSerial: code,
        localPart: code,
        promoSetHint: null,
        setTotal: null,
        isPartial: false,
      };
    }
  }

  // 4. Standard numeric fraction (51/99, 058/132, 223/197, O58/l32)
  m = cleaned.match(REFINE_STD_FRAC_RE);
  if (m) {
    const numS = fixRefineDigits(m[1]);
    const denS = fixRefineDigits(m[2]);
    const numI = numS ? parseInt(numS, 10) : 0;
    const denI = denS ? parseInt(denS, 10) : 0;
    if (numI >= 1 && denI >= 1) {
      return {
        rawSerial: cleaned,
        normalizedSerial: `${numS}/${denI}`,
        localPart: numS,
        promoSetHint: null,
        setTotal: denI,
        isPartial: false,
      };
    }
  }

  // 5. Partial bare numeric localId (13, 013, #13, O13, l3)
  m = cleaned.match(REFINE_NUM_ONLY_RE);
  if (m) {
    const numS = fixRefineDigits(m[1]);
    const numI = numS ? parseInt(numS, 10) : 0;
    if (numI >= 1) {
      return {
        rawSerial: cleaned,
        normalizedSerial: numS,
        localPart: numS,
        promoSetHint: null,
        setTotal: null,
        isPartial: true,
      };
    }
  }

  // 6. Fallback to OCR serial parser (handles BVV38, noisy phrases, etc.)
  const fallback = parseSerialText(cleaned);
  if (fallback && fallback.normalizedSerial) {
    return { ...fallback, isPartial: false };
  }
  return empty;
}

function fastStripZeros(s) {
  const u = String(s || '').trim().toUpperCase();
  if (u && /^[0-9]+$/.test(u)) {
    return u.replace(/^0+/, '') || '0';
  }
  return stripLeadingZeros(u);
}

function scoreRefineSerial(parsed, cardLocalId, cardSetId, cardSetOfficial) {
  const normSerial = parsed?.normalizedSerial || '';
  const localPart = parsed?.localPart || '';
  const promoHint = parsed?.promoSetHint || null;
  const setTotal = parsed?.setTotal ?? null;
  if (!normSerial || !localPart) return [0.0, false];

  const cLocalRaw = String(cardLocalId || '').trim().toUpperCase();
  const cLocalNz = fastStripZeros(cLocalRaw);
  const cSet = String(cardSetId || '').trim().toLowerCase();

  let qLocalRaw = parsed._qLocalRaw;
  let qLocalNz;
  let qNormNz;
  let hasAlpha;
  let isGal;
  let qDigits;
  if (qLocalRaw === undefined) {
    qLocalRaw = localPart.trim().toUpperCase();
    qLocalNz = fastStripZeros(qLocalRaw);
    qNormNz = fastStripZeros(normSerial.split('/')[0]);
    hasAlpha = /[A-Z]/.test(qLocalNz);
    isGal = /^(TG|GG|RC|SV)/.test(qLocalRaw);
    qDigits = isGal ? qLocalRaw.replace(/[^0-9]/g, '').replace(/^0+/, '') : '';
    parsed._qLocalRaw = qLocalRaw;
    parsed._qLocalNz = qLocalNz;
    parsed._qNormNz = qNormNz;
    parsed._hasAlpha = hasAlpha;
    parsed._isGal = isGal;
    parsed._qDigits = qDigits;
  } else {
    qLocalNz = parsed._qLocalNz;
    qNormNz = parsed._qNormNz;
    hasAlpha = parsed._hasAlpha;
    isGal = parsed._isGal;
    qDigits = parsed._qDigits;
  }

  const exactRaw = cLocalRaw === qLocalRaw;

  if (promoHint) {
    const localMatch = exactRaw || cLocalNz === qLocalNz || cLocalNz === qNormNz;
    const setMatch = cSet === promoHint;
    if (localMatch && setMatch) return [1.0, exactRaw];
    if (localMatch) return [0.90, exactRaw];
    return [0.0, false];
  }

  let localExact = exactRaw || cLocalNz === qLocalNz;
  if (!localExact && isGal && qDigits) {
    const cDigits = cLocalRaw.replace(/[^0-9]/g, '').replace(/^0+/, '');
    if (qDigits === cDigits && (cSet.includes('tg') || cSet.includes('gg') || /^(TG|GG|RC|SV)/.test(cLocalRaw))) {
      localExact = true;
    }
  }

  const hasOfficial = cardSetOfficial !== null && cardSetOfficial !== undefined;
  const totalExact = setTotal !== null && hasOfficial && Number(setTotal) === Number(cardSetOfficial);
  const totalConflict = setTotal !== null && hasOfficial && Number(setTotal) !== Number(cardSetOfficial);

  if (hasAlpha) {
    if (localExact && totalExact) return [1.0, exactRaw];
    if (localExact) return [0.96, exactRaw];
    return [0.0, false];
  }

  if (setTotal !== null) {
    if (localExact && totalExact) return [1.0, exactRaw];
    if (localExact && !totalConflict) return [0.82, exactRaw];
    if (localExact && totalConflict) return [0.20, false];
    if (totalExact) return [0.10, false];
    return [0.0, false];
  }

  // Partial numeric serial (e.g. "13" or "013")
  if (localExact) return [0.90, exactRaw];
  return [0.0, false];
}

function finishRefineDelta(normFinish, mask) {
  if (normFinish === 'holofoil') {
    if ((mask & FINISH_HOLOFOIL) && !(mask & FINISH_NORMAL)) return 0.32;
    if (mask & FINISH_HOLOFOIL) return 0.16;
    if (mask & FINISH_NORMAL) return -0.22;
    return -0.10;
  }
  if (normFinish === 'normal') {
    if ((mask & FINISH_NORMAL) && !(mask & FINISH_HOLOFOIL)) return 0.32;
    if (mask & FINISH_NORMAL) return 0.16;
    return -0.25;
  }
  if (normFinish === 'reverseHolofoil') {
    return (mask & FINISH_REVERSE_HOLOFOIL) ? 0.28 : -0.22;
  }
  if (normFinish === 'firstEdition') {
    return (mask & FINISH_FIRST_EDITION) ? 0.28 : -0.22;
  }
  if (normFinish === 'fullArt') {
    return (mask & FINISH_FULL_ART_OR_ULTRA) ? 0.30 : -0.20;
  }
  return 0.0;
}

function scoreSetHint(cleanSetHint, cardSetId, cardSetName) {
  if (!cleanSetHint) return 0.0;
  const hLow = cleanSetHint.toLowerCase();
  const sidLow = String(cardSetId || '').trim().toLowerCase();
  const snameLow = String(cardSetName || '').trim().toLowerCase();
  if (sidLow === hLow || snameLow === hLow) return 0.25;
  const hAlnum = normalizeAlnum(cleanSetHint);
  if (!hAlnum) return 0.0;
  const sidAlnum = normalizeAlnum(sidLow);
  const snameAlnum = normalizeAlnum(snameLow);
  if (sidAlnum === hAlnum || snameAlnum === hAlnum) return 0.25;
  if (hAlnum.length >= 4 && snameAlnum.includes(hAlnum)) return 0.18;
  return 0.0;
}

function compressRefineScore(rawScore) {
  if (rawScore <= 0.0) return 0.0;
  if (rawScore <= 0.94) return rawScore;
  return 0.94 + 0.058 * (1.0 - Math.exp(-(rawScore - 0.94) * 2.2));
}

function isPocketCard(setId, imageBase) {
  if (String(imageBase || '').includes('/tcgp/')) return true;
  return POCKET_SET_RE.test(String(setId || ''));
}

function basePokemonName(name) {
  const s = String(name || '').trim().replace(BASE_NAME_SUFFIX_RE, '').trim();
  return normalizeAlnum(s);
}

/**
 * Normalize a card name to its core species root for contextual sibling matching.
 * 100% dual-parity mirror of ml/recognizer.py `species_root_name()`.
 */
export function speciesRootName(name) {
  let s = String(name || '').trim();
  if (!s) return '';
  s = s.replace(SPECIES_POSSESSIVE_RE, '').trim();
  for (let i = 0; i < 3; i++) {
    const nxt = s.replace(SPECIES_PREFIX_RE, '').trim();
    if (!nxt || nxt === s) break;
    s = nxt;
  }
  for (let i = 0; i < 4; i++) {
    const nxt = s.replace(SPECIES_SUFFIX_RE, '').trim();
    if (!nxt || nxt === s) break;
    s = nxt;
  }
  return normalizeAlnum(s);
}

function hasUpsideDownCue(rawSerial) {
  return UPSIDE_DOWN_CUE_RE.test(String(rawSerial || ''));
}

function wholeSpeciesOverlap(baseA, nameB) {
  if (!baseA || baseA.length < 4) return false;
  const lowB = String(nameB || '').toLowerCase();
  if (!lowB.includes(baseA)) return false;
  const tokens = lowB.match(/[a-z0-9]+/g) || [];
  return tokens.includes(baseA);
}

function hasFullQualityMetrics(q) {
  return Boolean(
    q &&
    typeof q === 'object' &&
    typeof q.sharpnessScore === 'number' &&
    Number.isFinite(q.sharpnessScore) &&
    typeof q.brightness === 'number' &&
    Number.isFinite(q.brightness) &&
    typeof q.isBlurry === 'boolean'
  );
}

// Precomputed 256-entry popcount table
const POPCOUNT = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  let c = 0;
  let v = i;
  while (v) {
    v &= v - 1;
    c++;
  }
  POPCOUNT[i] = c;
}

// Engine singleton state (~26 MB total typed arrays for 22,127 cards)
const state = {
  manifest: null,
  meta: null,              // Array<[id, name, localId, setId, setName, setOfficial, imageBase]>
  embeddings: null,        // Int8Array (count * 384) - sharp CLS
  embNorms: null,          // Float32Array (count)
  embeddingsBlur: null,    // Int8Array (count * 384) - blur CLS + 0.60*PatchMean
  embBlurNorms: null,      // Float32Array (count)
  spatialLayout: null,     // Int8Array (count * 366) - blur-immune spatial layout
  spatialNorms: null,      // Float32Array (count)
  spatialConfig: DEFAULT_SPATIAL_CONFIG,
  spatialDim: 366,
  patchTokenStart: 5,
  patchMeanAlpha: 0.60,
  adapter: null,           // Parsed rank-256 contrastive adapter weights (optional, ~368 KB gz)
  phash: null,             // Uint8Array (count * 28)
  finishes: null,          // Uint8Array (count) - optional V5 1-byte per-card finish bitmask
  isPocket: null,          // Uint8Array (count) - 1 if digital TCG Pocket card
  hasPocketCards: false,   // Fast-path flag: true only if at least one catalog card is Pocket
  idToIdx: null,           // Map<string, number>
  speciesLookup: null,     // Map<string, number[]>
  rootSpeciesLookup: null, // Map<string, number[]> - V5 contextual sibling root-species index
  serialLookup: null,      // Map<string, number[]>
  localIdLookup: null,     // Map<string, number[]> - O(1) partial localId lookup for refineCardMatch()
  baseNames: null,         // Array<string> - precomputed basePokemonName per catalog card
  rootNames: null,         // Array<string> - precomputed speciesRootName per catalog card
  searchIndex: null,       // Lazy pre-normalized catalog search + CSR trigram inverted index
  count: 0,
  dim: 384,
  indexLoaded: false,
  modelReady: false,
  modelLoading: false,
  modelFailed: false,
  modelBackend: null,
  model: null,
  mode: 'loading',         // 'loading' | 'phash-ready' | 'full-ready' | 'error'
  error: null,
  initPromise: null,
  modelPromise: null,
  listeners: new Set(),
};

// --- Reusable Scratch Buffers & Float32Array Pool (zero GC churn, zero cross-call aliasing) ---

const _scratch = {
  // Synchronous-only intermediates inside scoreVisualDomains() (never returned/escaped)
  zSharp: null,
  zBlur: null,
  zSp: null,
  zRaw: null,
  // Synchronous-only buffers inside rankSingleOrientation() (never returned/escaped)
  baseScores: null,
  heapIdx: null,
  heapVal: null,
  // Synchronous-only internal buffers inside applyContrastiveAdapter() / dotInt8Matrix()
  adapterX: null,
  adapterH: null,
  q64: null,
  // Persistent canonical scratch canvases (willReadFrequently: true)
  spatialCanonCanvas: null,
  spatialCanonCtx: null,
  phashCanonCanvas: null,
  phashCanonCtx: null,
  ttaCanvas: null,
  ttaCtx: null,
  cardBackCanvas: null,
  cardBackCtx: null,
};

let _f32PoolLen = 0;
const _f32Pool = [];
const F32_POOL_MAX = 28;

function ensureScratchF32(key, len) {
  let buf = _scratch[key];
  if (!buf || buf.length !== len) {
    buf = new Float32Array(len);
    _scratch[key] = buf;
  }
  return buf;
}

function acquireF32(len) {
  if (_f32PoolLen !== len) {
    _f32Pool.length = 0;
    _f32PoolLen = len;
  }
  return _f32Pool.length > 0 ? _f32Pool.pop() : new Float32Array(len);
}

function releaseF32(buf) {
  if (!buf || buf.length !== _f32PoolLen || _f32Pool.length >= F32_POOL_MAX) return;
  _f32Pool.push(buf);
}

function releaseRankCtx(ctx) {
  if (!ctx || ctx._released) return;
  ctx._released = true;
  releaseF32(ctx.visualScores);
  releaseF32(ctx.zVis);
  releaseF32(ctx.sSharp);
  releaseF32(ctx.sBlur);
  releaseF32(ctx.sSpatial);
  releaseF32(ctx.phashScores);
  releaseF32(ctx.colorScores);
}

function getCanonScratchCtx(canvasKey, ctxKey, smoothingQuality = 'high') {
  let canvas = _scratch[canvasKey];
  let ctx = _scratch[ctxKey];
  if (!canvas) {
    canvas = document.createElement('canvas');
    canvas.width = CANONICAL_W;
    canvas.height = CANONICAL_H;
    ctx = canvas.getContext('2d', { willReadFrequently: true });
    _scratch[canvasKey] = canvas;
    _scratch[ctxKey] = ctx;
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = smoothingQuality;
  return ctx;
}

// Base-36 ASCII lookup table for fast normalizeAlnum & CSR trigram indexing
const ALNUM_CODE = new Int8Array(128);
ALNUM_CODE.fill(-1);
for (let c = 48; c <= 57; c++) ALNUM_CODE[c] = c - 48;       // '0'-'9' -> 0..9
for (let c = 97; c <= 122; c++) ALNUM_CODE[c] = c - 87;      // 'a'-'z' -> 10..35
const TRIGRAM_SPACE = 36 * 36 * 36; // 46656

function fastAlnumFromLower(str) {
  let out = '';
  for (let i = 0; i < str.length; i++) {
    const cc = str.charCodeAt(i);
    if (cc < 128 && ALNUM_CODE[cc] >= 0) {
      out += str[i];
    }
  }
  return out;
}

function emitProgress(stage, message, progress, mode = state.mode) {
  const payload = { stage, message, progress, mode };
  for (const fn of [...state.listeners]) {
    try {
      fn(payload);
    } catch (_) {
      // ignore listener errors
    }
  }
  if (stage === 'ready' || stage === 'phash-only' || stage === 'error') {
    state.listeners.clear();
  }
}

function resolveDataUrl(relPath) {
  const clean = String(relPath || '').replace(/^\/+/, '');
  return new URL(`../${clean}`, import.meta.url).href;
}

// --- IndexedDB Helpers ---

let _idbPromise = null;

function openIndexDB() {
  if (_idbPromise) return _idbPromise;
  _idbPromise = new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      resolve(null);
      return;
    }
    const req = indexedDB.open(IDB_NAME, IDB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onclose = () => {
        _idbPromise = null;
      };
      db.onversionchange = () => {
        try {
          db.close();
        } catch (_) {
          // ignore
        }
        _idbPromise = null;
      };
      resolve(db);
    };
    req.onerror = () => {
      _idbPromise = null;
      reject(req.error);
    };
  });
  return _idbPromise;
}

async function idbGet(key) {
  try {
    const db = await openIndexDB();
    if (!db) return null;
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => resolve(req.result ?? null);
      req.onerror = () => reject(req.error);
    });
  } catch (_) {
    return null;
  }
}

async function idbSet(key, value) {
  try {
    const db = await openIndexDB();
    if (!db) return;
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).put(value, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (_) {
    // quota exceeded or private browsing — gracefully continue without persistence
  }
}

async function idbDelete(key) {
  try {
    const db = await openIndexDB();
    if (!db) return;
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).delete(key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (_) {
    // non-fatal corrupt cache eviction
  }
}

async function idbPruneOtherKeys(keepKey) {
  try {
    const db = await openIndexDB();
    if (!db) return;
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      const store = tx.objectStore(IDB_STORE);
      const req = store.openCursor();
      req.onsuccess = () => {
        const cursor = req.result;
        if (cursor) {
          if (cursor.key !== keepKey) {
            cursor.delete();
          }
          cursor.continue();
        }
      };
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (_) {
    // non-fatal stale cache cleanup
  }
}

async function openDecompressedResponse(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);
  }

  // Stream directly from resp.body into DecompressionStream('gzip') without
  // buffering the compressed payload into an intermediate ArrayBuffer + Blob copy.
  if (resp.body && typeof resp.body.getReader === 'function') {
    const reader = resp.body.getReader();
    const headChunks = [];
    let headLen = 0;
    let done = false;
    while (headLen < 2) {
      const step = await reader.read();
      if (step.done) {
        done = true;
        break;
      }
      if (step.value && step.value.byteLength > 0) {
        headChunks.push(step.value);
        headLen += step.value.byteLength;
      }
    }

    if (headLen === 0) {
      return new Response(new ArrayBuffer(0));
    }

    const b0 = headChunks[0][0];
    const b1 = headChunks[0].byteLength >= 2
      ? headChunks[0][1]
      : (headChunks.length >= 2 ? headChunks[1][0] : -1);
    const isGzip = headLen >= 2 && b0 === 0x1f && b1 === 0x8b;
    if (isGzip && typeof DecompressionStream === 'undefined') {
      reader.cancel().catch(() => {});
      throw new Error('Browser does not support native DecompressionStream("gzip")');
    }

    let headIdx = 0;
    const rawStream = new ReadableStream({
      async pull(controller) {
        if (headIdx < headChunks.length) {
          controller.enqueue(headChunks[headIdx++]);
          return;
        }
        if (done) {
          controller.close();
          return;
        }
        while (true) {
          const step = await reader.read();
          if (step.done) {
            done = true;
            controller.close();
            return;
          }
          if (step.value && step.value.byteLength > 0) {
            controller.enqueue(step.value);
            return;
          }
        }
      },
      cancel(reason) {
        return reader.cancel(reason);
      },
    });

    const outStream = isGzip ? rawStream.pipeThrough(new DecompressionStream('gzip')) : rawStream;
    return new Response(outStream);
  }

  // Fallback for environments without streaming resp.body
  const rawBuf = await resp.arrayBuffer();
  const head = new Uint8Array(rawBuf, 0, Math.min(2, rawBuf.byteLength));
  const isGzip = head.length >= 2 && head[0] === 0x1f && head[1] === 0x8b;
  if (!isGzip) {
    return new Response(rawBuf);
  }
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Browser does not support native DecompressionStream("gzip")');
  }
  const ds = new DecompressionStream('gzip');
  const stream = new Blob([rawBuf]).stream().pipeThrough(ds);
  return new Response(stream);
}

async function fetchAndDecompressGzip(url) {
  const resp = await openDecompressedResponse(url);
  return await resp.arrayBuffer();
}

async function fetchAndDecompressGzipJson(url) {
  const resp = await openDecompressedResponse(url);
  return await resp.json();
}

function computeRowNormsInt8(arr, count, dim) {
  const norms = new Float32Array(count);
  const dim8 = dim & ~7;
  for (let i = 0; i < count; i++) {
    const off = i * dim;
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    let d = 0;
    for (; d < dim8; d += 8) {
      const o = off + d;
      const v0 = arr[o];
      const v1 = arr[o + 1];
      const v2 = arr[o + 2];
      const v3 = arr[o + 3];
      const v4 = arr[o + 4];
      const v5 = arr[o + 5];
      const v6 = arr[o + 6];
      const v7 = arr[o + 7];
      s0 += v0 * v0 + v4 * v4;
      s1 += v1 * v1 + v5 * v5;
      s2 += v2 * v2 + v6 * v6;
      s3 += v3 * v3 + v7 * v7;
    }
    let sumSq = (s0 + s1) + (s2 + s3);
    for (; d < dim; d++) {
      const v = arr[off + d];
      sumSq += v * v;
    }
    norms[i] = Math.sqrt(sumSq) || 1.0;
  }
  return norms;
}

function buildAuxLookups(precomputed = null) {
  const count = state.count;
  state.embNorms = (precomputed?.embNorms && precomputed.embNorms.length === count)
    ? precomputed.embNorms
    : computeRowNormsInt8(state.embeddings, count, state.dim);
  state.embBlurNorms = state.embeddingsBlur
    ? ((precomputed?.embBlurNorms && precomputed.embBlurNorms.length === count)
      ? precomputed.embBlurNorms
      : computeRowNormsInt8(state.embeddingsBlur, count, state.dim))
    : null;
  state.spatialNorms = state.spatialLayout
    ? ((precomputed?.spatialNorms && precomputed.spatialNorms.length === count)
      ? precomputed.spatialNorms
      : computeRowNormsInt8(state.spatialLayout, count, state.spatialDim))
    : null;

  const pocketMask = new Uint8Array(count);
  let pocketCount = 0;
  const idMap = new Map();
  const speciesMap = new Map();
  const rootSpeciesMap = new Map();
  const lookup = new Map();
  const localMap = new Map();
  const baseNames = new Array(count);
  const rootNames = new Array(count);
  const addKey = (map, k, idx) => {
    let arr = map.get(k);
    if (!arr) {
      arr = [];
      map.set(k, arr);
    }
    arr.push(idx);
  };
  for (let i = 0; i < count; i++) {
    const row = state.meta[i];
    idMap.set(row[0], i);
    const bname = basePokemonName(row[1]);
    const rname = speciesRootName(row[1]);
    baseNames[i] = bname;
    rootNames[i] = rname;
    const isPkt = isPocketCard(row[3], row[6]);
    if (isPkt) {
      pocketMask[i] = 1;
      pocketCount++;
    } else if (bname.length >= 3) {
      addKey(speciesMap, bname, i);
    }
    if (rname) {
      addKey(rootSpeciesMap, rname, i);
    }
    const lidNz = stripLeadingZeros(String(row[2]));
    const setId = String(row[3]).toLowerCase();
    const setOff = row[5];
    if (setOff !== null && setOff !== undefined) {
      addKey(lookup, `${lidNz}/${setOff}`, i);
    }
    addKey(lookup, `${setId}:${lidNz}`, i);
    if (lidNz) {
      addKey(localMap, lidNz, i);
      if (/[A-Z]/.test(lidNz)) {
        addKey(lookup, lidNz, i);
      }
    }
  }
  state.isPocket = pocketMask;
  state.hasPocketCards = pocketCount > 0;
  state.idToIdx = idMap;
  state.speciesLookup = speciesMap;
  state.rootSpeciesLookup = rootSpeciesMap;
  state.serialLookup = lookup;
  state.localIdLookup = localMap;
  state.baseNames = baseNames;
  state.rootNames = rootNames;
  state.searchIndex = null;
}

// --- Bit-Exact 366-D Blur-Immune Spatial Color Layout (mirrors ml/spatial_layout.py verbatim) ---

function exactBoxGridRgba(rgba, w, h, x0, y0, x1, y1, gw, gh) {
  const cx0 = Math.max(0, Math.min(x0, w - 1));
  const cx1 = Math.max(cx0 + 1, Math.min(x1, w));
  const cy0 = Math.max(0, Math.min(y0, h - 1));
  const cy1 = Math.max(cy0 + 1, Math.min(y1, h));
  const rw = cx1 - cx0;
  const rh = cy1 - cy0;

  const grid = new Float64Array(gh * gw * 3);
  for (let r = 0; r < gh; r++) {
    const ry0 = cy0 + Math.floor((r * rh) / gh);
    const ry1 = Math.max(ry0 + 1, cy0 + Math.floor(((r + 1) * rh) / gh));
    for (let c = 0; c < gw; c++) {
      const bx0 = cx0 + Math.floor((c * rw) / gw);
      const bx1 = Math.max(bx0 + 1, cx0 + Math.floor(((c + 1) * rw) / gw));
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let cnt = 0;
      for (let y = ry0; y < ry1; y++) {
        let p = (y * w + bx0) * 4;
        for (let x = bx0; x < bx1; x++, p += 4) {
          sr += rgba[p];
          sg += rgba[p + 1];
          sb += rgba[p + 2];
          cnt++;
        }
      }
      const inv = cnt > 0 ? 1 / cnt : 0;
      const gOff = (r * gw + c) * 3;
      grid[gOff] = sr * inv;
      grid[gOff + 1] = sg * inv;
      grid[gOff + 2] = sb * inv;
    }
  }
  return grid;
}

function normalizeSpatialGrid(grid, normMode, eps, chromaWeight) {
  const nVals = grid.length;
  const nCells = nVals / 3;
  const inv255 = 1.0 / 255.0;
  const g = new Float64Array(nVals);
  for (let i = 0; i < nVals; i++) g[i] = grid[i] * inv255;

  if (normMode === 'joint') {
    let mean = 0;
    for (let i = 0; i < nVals; i++) mean += g[i];
    mean /= nVals;
    let varSum = 0;
    for (let i = 0; i < nVals; i++) {
      const d = g[i] - mean;
      varSum += d * d;
    }
    const denom = Math.max(Math.sqrt(varSum / nVals), eps);
    const out = new Float32Array(nVals);
    for (let i = 0; i < nVals; i++) out[i] = (g[i] - mean) / denom;
    return out;
  }

  // Per-channel mean & population std (for both 'per_channel' and 'per_channel_chroma')
  const cMean = [0, 0, 0];
  for (let i = 0; i < nVals; i += 3) {
    cMean[0] += g[i];
    cMean[1] += g[i + 1];
    cMean[2] += g[i + 2];
  }
  cMean[0] /= nCells;
  cMean[1] /= nCells;
  cMean[2] /= nCells;

  const cVar = [0, 0, 0];
  for (let i = 0; i < nVals; i += 3) {
    const d0 = g[i] - cMean[0];
    const d1 = g[i + 1] - cMean[1];
    const d2 = g[i + 2] - cMean[2];
    cVar[0] += d0 * d0;
    cVar[1] += d1 * d1;
    cVar[2] += d2 * d2;
  }
  const denom0 = Math.max(Math.sqrt(cVar[0] / nCells), eps);
  const denom1 = Math.max(Math.sqrt(cVar[1] / nCells), eps);
  const denom2 = Math.max(Math.sqrt(cVar[2] / nCells), eps);

  const includeChroma = normMode === 'per_channel_chroma';
  const out = new Float32Array(includeChroma ? nVals + 3 : nVals);
  for (let i = 0; i < nVals; i += 3) {
    out[i] = (g[i] - cMean[0]) / denom0;
    out[i + 1] = (g[i + 1] - cMean[1]) / denom1;
    out[i + 2] = (g[i + 2] - cMean[2]) / denom2;
  }

  if (includeChroma) {
    const gMean = (cMean[0] + cMean[1] + cMean[2]) / 3.0;
    let gVar = 0;
    for (let i = 0; i < nVals; i++) {
      const d = g[i] - gMean;
      gVar += d * d;
    }
    const gStd = Math.max(Math.sqrt(gVar / nVals), eps);
    const scale = chromaWeight * Math.sqrt(nCells);
    out[nVals] = ((cMean[0] - gMean) / gStd) * scale;
    out[nVals + 1] = ((cMean[1] - gMean) / gStd) * scale;
    out[nVals + 2] = ((cMean[2] - gMean) / gStd) * scale;
  }
  return out;
}

/**
 * Compute L2-normalized float32 spatial layout descriptor matching ml/spatial_layout.py bit-for-bit.
 * @param {HTMLCanvasElement|ImageData} cropCanvasOrRgba
 * @param {object} [cfg]
 * @returns {Float32Array}
 */
export function computeSpatialFloat(cropCanvasOrRgba, cfg = state.spatialConfig || DEFAULT_SPATIAL_CONFIG) {
  let rgba;
  const w = CANONICAL_W;
  const h = CANONICAL_H;

  if (
    cropCanvasOrRgba &&
    cropCanvasOrRgba.data &&
    cropCanvasOrRgba.width === w &&
    cropCanvasOrRgba.height === h
  ) {
    rgba = cropCanvasOrRgba.data;
  } else if (cropCanvasOrRgba.width !== w || cropCanvasOrRgba.height !== h) {
    const cctx = getCanonScratchCtx('spatialCanonCanvas', 'spatialCanonCtx', 'medium');
    cctx.clearRect(0, 0, w, h);
    cctx.drawImage(cropCanvasOrRgba, 0, 0, w, h);
    rgba = cctx.getImageData(0, 0, w, h).data;
  } else {
    rgba = cropCanvasOrRgba.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;
  }

  const [fw, fh] = cfg.fullGrid || [8, 12];
  const normMode = cfg.normMode || 'per_channel_chroma';
  const eps = cfg.eps ?? 0.001;
  const chromaWeight = cfg.chromaWeight ?? 0.35;

  const fullGrid = exactBoxGridRgba(rgba, w, h, 0, 0, w, h, fw, fh);
  const fullVec = normalizeSpatialGrid(fullGrid, normMode, eps, chromaWeight);

  let artVec = null;
  if (cfg.useArtBox && cfg.artGrid && cfg.artGrid[0] > 0 && cfg.artGrid[1] > 0) {
    const [bx0, by0, bx1, by1] = cfg.artBox || [0.08, 0.12, 0.92, 0.52];
    const ax0 = Math.round(bx0 * w);
    const ax1 = Math.round(bx1 * w);
    const ay0 = Math.round(by0 * h);
    const ay1 = Math.round(by1 * h);
    const artGrid = exactBoxGridRgba(rgba, w, h, ax0, ay0, ax1, ay1, cfg.artGrid[0], cfg.artGrid[1]);
    artVec = normalizeSpatialGrid(artGrid, normMode, eps, chromaWeight);

    let fullSq = 0;
    for (let i = 0; i < fullVec.length; i++) fullSq += fullVec[i] * fullVec[i];
    let artSq = 0;
    for (let i = 0; i < artVec.length; i++) artSq += artVec[i] * artVec[i];
    const fullNorm = Math.sqrt(fullSq);
    const artNorm = Math.sqrt(artSq);
    const artWeight = cfg.artWeight ?? 0.85;
    if (artNorm > 1e-12 && fullNorm > 1e-12) {
      const mul = artWeight * (fullNorm / artNorm);
      for (let i = 0; i < artVec.length; i++) artVec[i] *= mul;
    }
  }

  const totalLen = fullVec.length + (artVec ? artVec.length : 0);
  const vec = new Float32Array(totalLen);
  vec.set(fullVec, 0);
  if (artVec) vec.set(artVec, fullVec.length);

  let normSq = 0;
  for (let i = 0; i < totalLen; i++) normSq += vec[i] * vec[i];
  const invNorm = 1 / Math.max(Math.sqrt(normSq), 1e-12);
  for (let i = 0; i < totalLen; i++) vec[i] *= invNorm;
  return vec;
}

// --- Bit-Exact 28-Byte Multi-Zone pHash + 2x2 RGB Color (mirrors ml/phash.py) ---

function dhashRegionRgba(rgba, w, h, x0, y0, x1, y1) {
  const cx0 = Math.max(0, Math.min(x0, w - 1));
  const cx1 = Math.max(cx0 + 1, Math.min(x1, w));
  const cy0 = Math.max(0, Math.min(y0, h - 1));
  const cy1 = Math.max(cy0 + 1, Math.min(y1, h));
  const rw = cx1 - cx0;
  const rh = cy1 - cy0;

  const grid = new Float64Array(8 * 9);
  for (let r = 0; r < 8; r++) {
    const ry0 = cy0 + Math.floor((r * rh) / 8);
    const ry1 = Math.max(ry0 + 1, cy0 + Math.floor(((r + 1) * rh) / 8));
    for (let c = 0; c < 9; c++) {
      const bx0 = cx0 + Math.floor((c * rw) / 9);
      const bx1 = Math.max(bx0 + 1, cx0 + Math.floor(((c + 1) * rw) / 9));
      let sum = 0;
      let cnt = 0;
      for (let y = ry0; y < ry1; y++) {
        let p = (y * w + bx0) * 4;
        for (let x = bx0; x < bx1; x++, p += 4) {
          sum += 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
          cnt++;
        }
      }
      grid[r * 9 + c] = cnt > 0 ? sum / cnt : 0;
    }
  }

  const out = new Uint8Array(8);
  for (let r = 0; r < 8; r++) {
    let b = 0;
    const rowOff = r * 9;
    for (let c = 0; c < 8; c++) {
      if (grid[rowOff + c] > grid[rowOff + c + 1]) {
        b |= 1 << (7 - c);
      }
    }
    out[r] = b;
  }
  return out;
}

export function computePhashBytes(cropCanvas) {
  const w = CANONICAL_W;
  const h = CANONICAL_H;
  let rgba;
  if (cropCanvas && cropCanvas.data && cropCanvas.width === w && cropCanvas.height === h) {
    rgba = cropCanvas.data;
  } else if (cropCanvas.width !== w || cropCanvas.height !== h) {
    const cctx = getCanonScratchCtx('phashCanonCanvas', 'phashCanonCtx', 'high');
    cctx.clearRect(0, 0, w, h);
    cctx.drawImage(cropCanvas, 0, 0, w, h);
    rgba = cctx.getImageData(0, 0, w, h).data;
  } else {
    rgba = cropCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data;
  }

  const out = new Uint8Array(28);
  out.set(dhashRegionRgba(rgba, w, h, 0, 0, w, h), 0);

  const ax0 = Math.round(0.08 * w);
  const ax1 = Math.round(0.92 * w);
  const ay0 = Math.round(0.12 * h);
  const ay1 = Math.round(0.52 * h);
  out.set(dhashRegionRgba(rgba, w, h, ax0, ay0, ax1, ay1), 8);

  const midX = w >> 1;
  const midY = h >> 1;
  const quads = [
    [0, 0, midX, midY],
    [midX, 0, w, midY],
    [0, midY, midX, h],
    [midX, midY, w, h],
  ];
  let offset = 16;
  for (const [qx0, qy0, qx1, qy1] of quads) {
    let sr = 0, sg = 0, sb = 0, cnt = 0;
    for (let y = qy0; y < qy1; y++) {
      let p = (y * w + qx0) * 4;
      for (let x = qx0; x < qx1; x++, p += 4) {
        sr += rgba[p];
        sg += rgba[p + 1];
        sb += rgba[p + 2];
        cnt++;
      }
    }
    const inv = cnt > 0 ? 1 / cnt : 0;
    out[offset++] = Math.max(0, Math.min(255, Math.round(sr * inv)));
    out[offset++] = Math.max(0, Math.min(255, Math.round(sg * inv)));
    out[offset++] = Math.max(0, Math.min(255, Math.round(sb * inv)));
  }

  return out;
}

// --- Lazy DINOv3 ViT-S+/16 Q4 Direct ONNX Loader & Single-Pass Dual-Domain Inference ---

async function loadDinov3ModelBackground() {
  if (state.modelReady) return true;
  if (state.modelPromise) return state.modelPromise;
  state.modelLoading = true;
  state.modelFailed = false;

  const promise = (async () => {
    try {
      emitProgress('model-import', 'Loading DINOv3 ViT-S+/16 vision runtime...', 0.68, 'phash-ready');
      const modelId = state.manifest?.modelId || DINOV3_MODEL_CONFIG.modelId;
      const onnxFile = state.manifest?.onnxVariant || DINOV3_MODEL_CONFIG.onnxFile;
      const externalDataFile = state.manifest?.externalData || DINOV3_MODEL_CONFIG.externalDataFile;
      const externalDataName = String(externalDataFile).split('/').pop() || DINOV3_MODEL_CONFIG.externalDataName;
      const baseUrl =
        modelId === DINOV3_MODEL_CONFIG.modelId
          ? DINOV3_MODEL_CONFIG.baseUrl
          : `https://huggingface.co/${modelId}/resolve/main`;

      const modelConfig = {
        modelId,
        baseUrl,
        onnxFile,
        externalDataFile,
        externalDataName,
        inputSize: FUSION_CONFIG.dinov2InputSize || DINOV3_MODEL_CONFIG.inputSize,
        dim: state.dim || DINOV3_MODEL_CONFIG.dim,
        patchTokenStart: state.patchTokenStart,
        patchMeanAlpha: state.patchMeanAlpha,
        imagenetMean: FUSION_CONFIG.imagenetMean,
        imagenetStd: FUSION_CONFIG.imagenetStd,
      };

      const progressCb = (info) => {
        if (!info || info.stage === 'ready') return;
        const pct = Math.max(0, Math.min(100, Number(info.pct) || 0));
        const overall = 0.70 + 0.28 * (pct / 100);
        const msg =
          info.stage === 'session'
            ? 'Initializing DINOv3 WASM session...'
            : info.stage === 'cache-hit'
              ? 'Loading cached DINOv3 ViT-S+/16 weights...'
              : `Downloading DINOv3 ViT-S+/16 (${Math.round(pct)}%)...`;
        emitProgress('model-download', msg, overall, 'phash-ready');
      };

      const loaded = await loadDinov3Session({ onProgress: progressCb, modelConfig });
      const backend = 'wasm';

      state.model = loaded.session;
      state.modelBackend = backend;
      state.modelReady = Boolean(loaded.ready && isDinov3Ready());
      state.modelLoading = false;
      state.modelFailed = !state.modelReady;
      state.mode = state.modelReady ? 'full-ready' : 'phash-ready';
      if (state.modelReady) {
        emitProgress('ready', `DINOv3 ViT-S+/16 V7 ready (${backend.toUpperCase()})`, 1.0, 'full-ready');
      } else if (state.indexLoaded) {
        emitProgress('phash-only', 'Offline/light mode: pHash + OCR ready', 1.0, 'phash-ready');
      }
      return state.modelReady;
    } catch (err) {
      console.warn('[scanner-engine] DINOv3 ViT-S+/16 unavailable; continuing in pHash+OCR mode:', err);
      state.modelLoading = false;
      state.modelReady = false;
      state.modelFailed = true;
      if (state.indexLoaded) {
        state.mode = 'phash-ready';
        emitProgress('phash-only', 'Offline/light mode: pHash + OCR ready', 1.0, 'phash-ready');
      }
      return false;
    } finally {
      if (state.modelPromise === promise) {
        state.modelPromise = null;
      }
    }
  })();

  state.modelPromise = promise;
  return promise;
}

/**
 * Single DINOv3 ViT-S+/16 Q4 forward pass returning unit-normalized `{ qCls, qPatch, qBlur }`.
 * Mirrors ml/recognizer.py `embed_image_dual()` bit-for-bit via `dinov3-loader.js`.
 */
async function computeVisualEmbeddings(cropCanvas) {
  const emb = await embedCardCrop(cropCanvas, {
    inputSize: FUSION_CONFIG.dinov2InputSize || DINOV3_MODEL_CONFIG.inputSize,
    dim: state.dim || DINOV3_MODEL_CONFIG.dim,
    patchTokenStart: state.patchTokenStart,
    patchMeanAlpha: state.patchMeanAlpha,
  });
  return {
    qCls: emb.cls,
    qPatch: emb.patchMean,
    qBlur: emb.blurProto,
  };
}

// --- Per-Query Z-Score & Multi-Domain Scoring Helpers (mirrors ml/recognizer.py) ---

function dotInt8Pair(mat, offA, offB, dim) {
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  let d = 0;
  const dim8 = dim & ~7;
  for (; d < dim8; d += 8) {
    const a = offA + d;
    const b = offB + d;
    s0 += mat[a] * mat[b] + mat[a + 4] * mat[b + 4];
    s1 += mat[a + 1] * mat[b + 1] + mat[a + 5] * mat[b + 5];
    s2 += mat[a + 2] * mat[b + 2] + mat[a + 6] * mat[b + 6];
    s3 += mat[a + 3] * mat[b + 3] + mat[a + 7] * mat[b + 7];
  }
  let dot = (s0 + s1) + (s2 + s3);
  for (; d < dim; d++) {
    dot += mat[offA + d] * mat[offB + d];
  }
  return dot;
}

function dotInt8Matrix(mat, norms, qVec, count, dim, outBuf = null) {
  const out = (outBuf && outBuf.length >= count) ? outBuf : new Float32Array(count);
  let q64 = _scratch.q64;
  if (!q64 || q64.length < dim) {
    q64 = new Float64Array(dim);
    _scratch.q64 = q64;
  }
  for (let d = 0; d < dim; d++) q64[d] = qVec[d];

  const dim8 = dim & ~7;
  const count4 = count & ~3;
  let i = 0;
  for (; i < count4; i += 4) {
    const off0 = i * dim;
    const off1 = off0 + dim;
    const off2 = off1 + dim;
    const off3 = off2 + dim;
    let r0 = 0;
    let r1 = 0;
    let r2 = 0;
    let r3 = 0;
    let d = 0;
    for (; d < dim8; d += 8) {
      const q0 = q64[d];
      const q1 = q64[d + 1];
      const q2 = q64[d + 2];
      const q3 = q64[d + 3];
      const q4 = q64[d + 4];
      const q5 = q64[d + 5];
      const q6 = q64[d + 6];
      const q7 = q64[d + 7];
      const a = off0 + d;
      r0 +=
        mat[a] * q0 + mat[a + 1] * q1 + mat[a + 2] * q2 + mat[a + 3] * q3 +
        mat[a + 4] * q4 + mat[a + 5] * q5 + mat[a + 6] * q6 + mat[a + 7] * q7;
      const b = off1 + d;
      r1 +=
        mat[b] * q0 + mat[b + 1] * q1 + mat[b + 2] * q2 + mat[b + 3] * q3 +
        mat[b + 4] * q4 + mat[b + 5] * q5 + mat[b + 6] * q6 + mat[b + 7] * q7;
      const c = off2 + d;
      r2 +=
        mat[c] * q0 + mat[c + 1] * q1 + mat[c + 2] * q2 + mat[c + 3] * q3 +
        mat[c + 4] * q4 + mat[c + 5] * q5 + mat[c + 6] * q6 + mat[c + 7] * q7;
      const e = off3 + d;
      r3 +=
        mat[e] * q0 + mat[e + 1] * q1 + mat[e + 2] * q2 + mat[e + 3] * q3 +
        mat[e + 4] * q4 + mat[e + 5] * q5 + mat[e + 6] * q6 + mat[e + 7] * q7;
    }
    for (; d < dim; d++) {
      const qd = q64[d];
      r0 += mat[off0 + d] * qd;
      r1 += mat[off1 + d] * qd;
      r2 += mat[off2 + d] * qd;
      r3 += mat[off3 + d] * qd;
    }
    out[i] = r0 / norms[i];
    out[i + 1] = r1 / norms[i + 1];
    out[i + 2] = r2 / norms[i + 2];
    out[i + 3] = r3 / norms[i + 3];
  }
  for (; i < count; i++) {
    const off = i * dim;
    let r = 0;
    let d = 0;
    for (; d < dim8; d += 8) {
      const a = off + d;
      r +=
        mat[a] * q64[d] + mat[a + 1] * q64[d + 1] + mat[a + 2] * q64[d + 2] + mat[a + 3] * q64[d + 3] +
        mat[a + 4] * q64[d + 4] + mat[a + 5] * q64[d + 5] + mat[a + 6] * q64[d + 6] + mat[a + 7] * q64[d + 7];
    }
    for (; d < dim; d++) {
      r += mat[off + d] * q64[d];
    }
    out[i] = r / norms[i];
  }
  return out;
}

function znormActive(scores, excludePocket, outBuf = null) {
  const n = scores.length;
  const pkt = (excludePocket && state.hasPocketCards) ? state.isPocket : null;
  let sum = 0;
  let cnt = 0;
  if (pkt) {
    for (let i = 0; i < n; i++) {
      if (pkt[i]) continue;
      sum += scores[i];
      cnt++;
    }
  } else {
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    let i = 0;
    const n8 = n & ~7;
    for (; i < n8; i += 8) {
      s0 += scores[i] + scores[i + 4];
      s1 += scores[i + 1] + scores[i + 5];
      s2 += scores[i + 2] + scores[i + 6];
      s3 += scores[i + 3] + scores[i + 7];
    }
    sum = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) sum += scores[i];
    cnt = n;
  }
  const out = (outBuf && outBuf.length >= n) ? outBuf : new Float32Array(n);
  if (cnt <= 0) {
    if (outBuf) out.fill(0, 0, n);
    return out;
  }
  const mu = sum / cnt;
  let varSum = 0;
  if (pkt) {
    for (let i = 0; i < n; i++) {
      if (pkt[i]) continue;
      const d = scores[i] - mu;
      varSum += d * d;
    }
  } else {
    let v0 = 0;
    let v1 = 0;
    let v2 = 0;
    let v3 = 0;
    let i = 0;
    const n8 = n & ~7;
    for (; i < n8; i += 8) {
      const d0 = scores[i] - mu;
      const d1 = scores[i + 1] - mu;
      const d2 = scores[i + 2] - mu;
      const d3 = scores[i + 3] - mu;
      const d4 = scores[i + 4] - mu;
      const d5 = scores[i + 5] - mu;
      const d6 = scores[i + 6] - mu;
      const d7 = scores[i + 7] - mu;
      v0 += d0 * d0 + d4 * d4;
      v1 += d1 * d1 + d5 * d5;
      v2 += d2 * d2 + d6 * d6;
      v3 += d3 * d3 + d7 * d7;
    }
    varSum = (v0 + v1) + (v2 + v3);
    for (; i < n; i++) {
      const d = scores[i] - mu;
      varSum += d * d;
    }
  }
  const invSd = 1 / Math.max(Math.sqrt(varSum / cnt), 1e-4);
  let i = 0;
  const n8 = n & ~7;
  for (; i < n8; i += 8) {
    out[i] = (scores[i] - mu) * invSd;
    out[i + 1] = (scores[i + 1] - mu) * invSd;
    out[i + 2] = (scores[i + 2] - mu) * invSd;
    out[i + 3] = (scores[i + 3] - mu) * invSd;
    out[i + 4] = (scores[i + 4] - mu) * invSd;
    out[i + 5] = (scores[i + 5] - mu) * invSd;
    out[i + 6] = (scores[i + 6] - mu) * invSd;
    out[i + 7] = (scores[i + 7] - mu) * invSd;
  }
  for (; i < n; i++) {
    out[i] = (scores[i] - mu) * invSd;
  }
  return out;
}

function zToCalibratedVisualScalar(z, zMid, zScale) {
  const s = Math.max(-20, Math.min(20, (z - zMid) / Math.max(zScale, 1e-4)));
  return 1 / (1 + Math.exp(-s));
}

function zToCalibratedVisualArray(zScores, zMid, zScale, outBuf = null) {
  const n = zScores.length;
  const out = (outBuf && outBuf.length >= n) ? outBuf : new Float32Array(n);
  const invScale = 1 / Math.max(zScale, 1e-4);
  for (let i = 0; i < n; i++) {
    let s = (zScores[i] - zMid) * invScale;
    if (s < -20) s = -20;
    else if (s > 20) s = 20;
    out[i] = 1 / (1 + Math.exp(-s));
  }
  return out;
}

/**
 * Bounded O(N + M log K) binary min-heap Top-K index selection over typed scores (scores > -1).
 * Reuses caller-provided heapIdx/heapVal typed arrays for zero allocations.
 */
function selectTopKIndices(scores, count, k, heapIdx, heapVal) {
  let size = 0;
  let i = 0;
  for (; i < count && size < k; i++) {
    const s = scores[i];
    if (s > -1) {
      heapIdx[size] = i;
      heapVal[size] = s;
      size++;
    }
  }
  if (size < k) {
    return size;
  }

  // Bottom-up Floyd min-heapify in O(k)
  for (let p = (size >> 1) - 1; p >= 0; p--) {
    let cur = p;
    const v = heapVal[cur];
    const idx = heapIdx[cur];
    while (true) {
      let left = (cur << 1) + 1;
      if (left >= size) break;
      let smallest = left;
      const right = left + 1;
      if (right < size && heapVal[right] < heapVal[left]) {
        smallest = right;
      }
      if (heapVal[smallest] >= v) break;
      heapVal[cur] = heapVal[smallest];
      heapIdx[cur] = heapIdx[smallest];
      cur = smallest;
    }
    heapVal[cur] = v;
    heapIdx[cur] = idx;
  }

  // Threshold sweep with O(log k) sift-down only on entries exceeding current min
  let minVal = heapVal[0];
  for (; i < count; i++) {
    const s = scores[i];
    if (s > minVal) {
      let cur = 0;
      while (true) {
        let left = (cur << 1) + 1;
        if (left >= size) break;
        let smallest = left;
        const right = left + 1;
        if (right < size && heapVal[right] < heapVal[left]) {
          smallest = right;
        }
        if (heapVal[smallest] >= s) break;
        heapVal[cur] = heapVal[smallest];
        heapIdx[cur] = heapIdx[smallest];
        cur = smallest;
      }
      heapVal[cur] = s;
      heapIdx[cur] = i;
      minVal = heapVal[0];
    }
  }
  return size;
}

function getDomainWeights(sharpnessScore) {
  const v2 = FUSION_CONFIG.v2;
  const t = Math.max(0, Math.min(1, (sharpnessScore - v2.sharpRampLow) / Math.max(v2.sharpRampHigh - v2.sharpRampLow, 1e-4)));
  const ws = v2.domainWeightsSharp;
  const wb = v2.domainWeightsBlurry;

  let wS = wb.sharp + (ws.sharp - wb.sharp) * t;
  let wB = wb.blur + (ws.blur - wb.blur) * t;
  let wSp = wb.spatial + (ws.spatial - wb.spatial) * t;

  const wc = v2.domainWeightsCrisp;
  if (wc) {
    const cLo = v2.crispSharpnessLow ?? 65.0;
    const cHi = v2.crispSharpnessHigh ?? 95.0;
    const ct = Math.max(0, Math.min(1, (sharpnessScore - cLo) / Math.max(cHi - cLo, 1e-4)));
    if (ct > 0) {
      wS += (wc.sharp - wS) * ct;
      wB += (wc.blur - wB) * ct;
      wSp += (wc.spatial - wSp) * ct;
    }
  }

  if (!state.embeddingsBlur) wB = 0;
  if (!state.spatialLayout) wSp = 0;
  const wSum = wS + wB + wSp;
  if (wSum <= 1e-8) return [1, 0, 0];
  return [wS / wSum, wB / wSum, wSp / wSum];
}

function ensureCanonicalCanvas(canvas) {
  if (canvas.width === CANONICAL_W && canvas.height === CANONICAL_H) {
    return canvas;
  }
  const out = document.createElement('canvas');
  out.width = CANONICAL_W;
  out.height = CANONICAL_H;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(canvas, 0, 0, CANONICAL_W, CANONICAL_H);
  return out;
}

function centerCropCanonicalImageData(canvas, frac = 0.88) {
  const w = canvas.width;
  const h = canvas.height;
  const mx = Math.max(1, Math.round(w * (1 - frac) * 0.5));
  const my = Math.max(1, Math.round(h * (1 - frac) * 0.5));
  const cw = Math.max(4, w - 2 * mx);
  const ch = Math.max(4, h - 2 * my);

  const ctx = getCanonScratchCtx('ttaCanvas', 'ttaCtx', 'high');
  ctx.clearRect(0, 0, CANONICAL_W, CANONICAL_H);
  ctx.drawImage(canvas, mx, my, cw, ch, 0, 0, CANONICAL_W, CANONICAL_H);
  return ctx.getImageData(0, 0, CANONICAL_W, CANONICAL_H);
}

// --- Compact Binary Contrastive Residual Adapter Loader & Forward Pass (mirrors ml/train_adapter.py) ---

const ADAPTER_MAGIC = 0x41445032; // "ADP2"
const ADAPTER_VERSION = 1;

function dequantizeRowI8(buf, qOff, sOff, rows, cols) {
  const q = new Int8Array(buf, qOff, rows * cols);
  const scales = (sOff % 4 === 0)
    ? new Float32Array(buf, sOff, rows)
    : new Float32Array(buf.slice(sOff, sOff + rows * 4));
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const sc = scales[r];
    const rowOff = r * cols;
    for (let c = 0; c < cols; c++) {
      out[rowOff + c] = q[rowOff + c] * sc;
    }
  }
  return out;
}

export function parseAdapterWeights(arrayBuffer) {
  if (
    !arrayBuffer ||
    typeof arrayBuffer.byteLength !== 'number' ||
    arrayBuffer.byteLength < 32 ||
    !(arrayBuffer instanceof ArrayBuffer || Object.prototype.toString.call(arrayBuffer) === '[object ArrayBuffer]')
  ) {
    return null;
  }
  const dv = new DataView(arrayBuffer);
  const magic = dv.getUint32(0, true);
  const ver = dv.getUint32(4, true);
  if (magic !== ADAPTER_MAGIC || ver !== ADAPTER_VERSION) {
    console.warn('[scanner-engine] Invalid adapter binary header');
    return null;
  }
  const inDim = dv.getUint32(8, true);
  const rank = dv.getUint32(12, true);
  const outDim = dv.getUint32(16, true);
  const flags = dv.getUint32(20, true);
  const alphaS = dv.getFloat32(24, true);
  const alphaB = dv.getFloat32(28, true);

  if (
    inDim === 0 ||
    rank === 0 ||
    outDim === 0 ||
    !Number.isFinite(alphaS) ||
    !Number.isFinite(alphaB)
  ) {
    console.warn('[scanner-engine] Invalid adapter binary dimensions');
    return null;
  }

  const expectedBytes =
    32 +
    (inDim * rank + inDim * 4) +
    (rank * 4) +
    2 * (rank * outDim + rank * 4 + outDim * 4);
  if (!Number.isSafeInteger(expectedBytes) || arrayBuffer.byteLength < expectedBytes) {
    console.warn(
      `[scanner-engine] Truncated adapter binary: got ${arrayBuffer.byteLength} bytes, expected >= ${expectedBytes}`,
    );
    return null;
  }

  let off = 32;
  const readMat = (rows, cols) => {
    const qOff = off;
    off += rows * cols;
    const sOff = off;
    off += rows * 4;
    return dequantizeRowI8(arrayBuffer, qOff, sOff, rows, cols);
  };
  const readF32 = (n) => {
    const arr = new Float32Array(arrayBuffer.slice(off, off + n * 4));
    off += n * 4;
    return arr;
  };

  const W1 = readMat(inDim, rank);
  const b1 = readF32(rank);
  const W2s = readMat(rank, outDim);
  const b2s = readF32(outDim);
  const W2b = readMat(rank, outDim);
  const b2b = readF32(outDim);

  return { inDim, rank, outDim, flags, alphaS, alphaB, W1, b1, W2s, b2s, W2b, b2b };
}

export function applyContrastiveAdapter(qCls, qPatch, qBlur, adapter, sharpnessScore = 100) {
  if (!adapter) return { qCls, qBlur };
  const v2 = FUSION_CONFIG.v2;
  const t = Math.max(0, Math.min(1, (sharpnessScore - v2.sharpRampLow) / Math.max(v2.sharpRampHigh - v2.sharpRampLow, 1e-4)));
  const aS = adapter.alphaS * (v2.adapterAlphaBlurS + (v2.adapterAlphaSharpS - v2.adapterAlphaBlurS) * t);
  const aB = adapter.alphaB * (v2.adapterAlphaBlurB + (v2.adapterAlphaSharpB - v2.adapterAlphaBlurB) * t);

  const dim = adapter.outDim;
  const inDim = adapter.inDim;
  const rank = adapter.rank;
  const x = ensureScratchF32('adapterX', inDim);
  x.set(qCls, 0);
  x.set(qPatch, dim);

  const h = ensureScratchF32('adapterH', rank);
  const W1 = adapter.W1;
  const b1 = adapter.b1;
  h.set(b1);
  const rank8 = rank & ~7;
  for (let i = 0; i < inDim; i++) {
    const xi = x[i];
    const rowOff = i * rank;
    let r = 0;
    for (; r < rank8; r += 8) {
      const o = rowOff + r;
      h[r] += xi * W1[o];
      h[r + 1] += xi * W1[o + 1];
      h[r + 2] += xi * W1[o + 2];
      h[r + 3] += xi * W1[o + 3];
      h[r + 4] += xi * W1[o + 4];
      h[r + 5] += xi * W1[o + 5];
      h[r + 6] += xi * W1[o + 6];
      h[r + 7] += xi * W1[o + 7];
    }
    for (; r < rank; r++) {
      h[r] += xi * W1[rowOff + r];
    }
  }
  for (let r = 0; r < rank; r++) {
    const z = h[r];
    const zc = z < -20 ? -20 : (z > 20 ? 20 : z);
    h[r] = z / (1 + Math.exp(-zc));
  }

  const outS = new Float32Array(dim);
  const outB = new Float32Array(dim);
  const W2s = adapter.W2s;
  const b2s = adapter.b2s;
  const W2b = adapter.W2b;
  const b2b = adapter.b2b;
  outS.set(b2s);
  outB.set(b2b);
  const dim8 = dim & ~7;
  for (let r = 0; r < rank; r++) {
    const hr = h[r];
    const rowOff = r * dim;
    let d = 0;
    for (; d < dim8; d += 8) {
      const o = rowOff + d;
      outS[d] += hr * W2s[o];
      outB[d] += hr * W2b[o];
      outS[d + 1] += hr * W2s[o + 1];
      outB[d + 1] += hr * W2b[o + 1];
      outS[d + 2] += hr * W2s[o + 2];
      outB[d + 2] += hr * W2b[o + 2];
      outS[d + 3] += hr * W2s[o + 3];
      outB[d + 3] += hr * W2b[o + 3];
      outS[d + 4] += hr * W2s[o + 4];
      outB[d + 4] += hr * W2b[o + 4];
      outS[d + 5] += hr * W2s[o + 5];
      outB[d + 5] += hr * W2b[o + 5];
      outS[d + 6] += hr * W2s[o + 6];
      outB[d + 6] += hr * W2b[o + 6];
      outS[d + 7] += hr * W2s[o + 7];
      outB[d + 7] += hr * W2b[o + 7];
    }
    for (; d < dim; d++) {
      outS[d] += hr * W2s[rowOff + d];
      outB[d] += hr * W2b[rowOff + d];
    }
  }

  let sqS = 0;
  let sqB = 0;
  for (let d = 0; d < dim; d++) {
    const vs = qCls[d] + aS * outS[d];
    const vb = qBlur[d] + aB * outB[d];
    outS[d] = vs;
    outB[d] = vb;
    sqS += vs * vs;
    sqB += vb * vb;
  }
  const invS = 1 / Math.max(Math.sqrt(sqS), 1e-12);
  const invB = 1 / Math.max(Math.sqrt(sqB), 1e-12);
  for (let d = 0; d < dim; d++) {
    outS[d] *= invS;
    outB[d] *= invB;
  }
  return { qCls: outS, qBlur: outB };
}

async function scoreVisualDomains(enhancedSource, excludePocket, wS, wB, wSp, sharpnessScore = 100) {
  const count = state.count;
  const v2 = FUSION_CONFIG.v2;
  let { qCls, qPatch, qBlur } = await computeVisualEmbeddings(enhancedSource);

  // Everything below runs 100% synchronously after the single await:
  // zSharp, zBlur, zSp, zRaw safely reuse persistent scratch buffers with zero aliasing;
  // returned sSharp, sBlur, sSpatial, zVis use distinct pooled Float32Arrays.
  if (v2.adapterEnabled && state.adapter) {
    const adapted = applyContrastiveAdapter(qCls, qPatch, qBlur, state.adapter, sharpnessScore);
    qCls = adapted.qCls;
    qBlur = adapted.qBlur;
  }

  const scoresSharp = acquireF32(count);
  const scoresBlur = acquireF32(count);
  const scoresSpatial = acquireF32(count);
  const zVisOut = acquireF32(count);

  const zSharpBuf = ensureScratchF32('zSharp', count);
  const zBlurBuf = ensureScratchF32('zBlur', count);
  const zSpBuf = ensureScratchF32('zSp', count);
  const zRawBuf = ensureScratchF32('zRaw', count);

  const sSharp = dotInt8Matrix(state.embeddings, state.embNorms, qCls, count, state.dim, scoresSharp);
  const zSharp = znormActive(sSharp, excludePocket, zSharpBuf);
  const pkt = (excludePocket && state.hasPocketCards) ? state.isPocket : null;

  const hasBlur = Boolean(state.embeddingsBlur && state.embBlurNorms && wB > 0);
  let sBlur;
  let zBlur;
  if (hasBlur) {
    sBlur = dotInt8Matrix(state.embeddingsBlur, state.embBlurNorms, qBlur, count, state.dim, scoresBlur);
    zBlur = znormActive(sBlur, excludePocket, zBlurBuf);
  } else {
    scoresBlur.fill(0);
    zBlurBuf.fill(0);
    sBlur = scoresBlur;
    zBlur = zBlurBuf;
  }

  let wSEff = wS;
  let wBEff = wB;
  let wSpEff = wSp;
  const hasSp = Boolean(state.spatialLayout && state.spatialNorms && wSp > 0);
  let sSpatial;
  let zSp;
  if (hasSp) {
    const qSp = computeSpatialFloat(enhancedSource, state.spatialConfig);
    sSpatial = dotInt8Matrix(state.spatialLayout, state.spatialNorms, qSp, count, state.spatialDim, scoresSpatial);
    let maxSpRaw = -Infinity;
    if (pkt) {
      for (let i = 0; i < count; i++) {
        if (pkt[i]) continue;
        if (sSpatial[i] > maxSpRaw) maxSpRaw = sSpatial[i];
      }
    } else {
      for (let i = 0; i < count; i++) {
        if (sSpatial[i] > maxSpRaw) maxSpRaw = sSpatial[i];
      }
    }
    if (!Number.isFinite(maxSpRaw)) maxSpRaw = 0;
    const spRamp = Math.max(0, Math.min(1, (maxSpRaw - v2.spatialConfLow) / Math.max(v2.spatialConfHigh - v2.spatialConfLow, 1e-4)));
    const spConf = v2.spatialConfMin + (1 - v2.spatialConfMin) * spRamp;
    wSpEff = wSp * spConf;
    const wTot = wSEff + wBEff + wSpEff;
    if (wTot > 1e-8) {
      wSEff /= wTot;
      wBEff /= wTot;
      wSpEff /= wTot;
    }
    zSp = znormActive(sSpatial, excludePocket, zSpBuf);
    const zFloor = v2.spatialZFloor;
    for (let i = 0; i < count; i++) {
      if (zSp[i] < zFloor) zSp[i] = zFloor;
    }
  } else {
    scoresSpatial.fill(0);
    zSpBuf.fill(0);
    sSpatial = scoresSpatial;
    zSp = zSpBuf;
  }

  // Discordant-branch outlier protection (anchor-relative Huber damping; mirrors ml/recognizer.py verbatim)
  const cLo = v2.crispSharpnessLow ?? 65.0;
  const cHi = v2.crispSharpnessHigh ?? 95.0;
  const crispT = Math.max(0, Math.min(1, (sharpnessScore - cLo) / Math.max(cHi - cLo, 1e-4)));
  const blurLag = v2.discordantBlurLag ?? 1.6;
  const blurDamp = v2.discordantBlurDamp ?? 1.0;
  const spLag = v2.discordantSpatialLag ?? 1.6;
  const spDamp = v2.discordantSpatialDamp ?? 1.0;

  let maxB = -Infinity;
  let maxSpZ = -Infinity;
  const doBlurDamp = hasBlur && crispT > 0 && blurDamp < 1.0;
  const doSpDamp = hasSp && spDamp < 1.0;
  if (doBlurDamp || doSpDamp) {
    if (pkt) {
      for (let i = 0; i < count; i++) {
        if (pkt[i]) continue;
        if (doBlurDamp && zBlur[i] > maxB) maxB = zBlur[i];
        if (doSpDamp && zSp[i] > maxSpZ) maxSpZ = zSp[i];
      }
    } else {
      for (let i = 0; i < count; i++) {
        if (doBlurDamp && zBlur[i] > maxB) maxB = zBlur[i];
        if (doSpDamp && zSp[i] > maxSpZ) maxSpZ = zSp[i];
      }
    }
  }
  const hasMaxB = Number.isFinite(maxB);
  const hasMaxSpZ = Number.isFinite(maxSpZ);
  const blurScale = crispT * (1.0 - blurDamp);
  const spScale = 1.0 - spDamp;

  const zRaw = zRawBuf;
  for (let i = 0; i < count; i++) {
    const zs = zSharp[i];
    const zb = zBlur[i];
    const zsp = zSp[i];

    let zbEff = zb;
    if (doBlurDamp && hasMaxB) {
      const zbThresh = (zs < maxB ? zs : maxB) - blurLag;
      if (zbThresh > 0 && zb < zbThresh) {
        zbEff = zb + blurScale * (zbThresh - zb);
      }
    }

    let zspEff = zsp;
    if (doSpDamp && hasMaxSpZ) {
      const zDino = hasBlur ? (zs > zb ? zs : zb) : zs;
      const zspThresh = (zDino < maxSpZ ? zDino : maxSpZ) - spLag;
      if (zspThresh > 0 && zsp < zspThresh) {
        zspEff = zsp + spScale * (zspThresh - zsp);
      }
    }

    zRaw[i] = wSEff * zs + wBEff * zbEff + wSpEff * zspEff;
  }
  const zVis = znormActive(zRaw, excludePocket, zVisOut);
  return { zVis, sSharp, sBlur, sSpatial };
}

function validateIndexBlobs({
  count,
  dim,
  spatialDim,
  hasBlurFile,
  hasSpatialFile,
  embeddingsBuf,
  embeddingsBlurBuf,
  spatialLayoutBuf,
  phashBuf,
}) {
  if (!Number.isInteger(count) || count <= 0) {
    throw new Error(`Invalid card index count: ${count}`);
  }
  const expectedEmbBytes = count * dim;
  if (!(embeddingsBuf instanceof ArrayBuffer) || embeddingsBuf.byteLength !== expectedEmbBytes) {
    throw new Error(
      `Invalid embeddings byteLength: got ${embeddingsBuf?.byteLength ?? 0}, expected ${expectedEmbBytes}`,
    );
  }
  if (hasBlurFile) {
    if (!(embeddingsBlurBuf instanceof ArrayBuffer) || embeddingsBlurBuf.byteLength !== expectedEmbBytes) {
      throw new Error(
        `Invalid embeddingsBlur byteLength: got ${embeddingsBlurBuf?.byteLength ?? 0}, expected ${expectedEmbBytes}`,
      );
    }
  }
  if (hasSpatialFile) {
    const expectedSpatialBytes = count * spatialDim;
    if (!(spatialLayoutBuf instanceof ArrayBuffer) || spatialLayoutBuf.byteLength !== expectedSpatialBytes) {
      throw new Error(
        `Invalid spatialLayout byteLength: got ${spatialLayoutBuf?.byteLength ?? 0}, expected ${expectedSpatialBytes}`,
      );
    }
  }
  const expectedPhashBytes = count * 28;
  if (!(phashBuf instanceof ArrayBuffer) || phashBuf.byteLength !== expectedPhashBytes) {
    throw new Error(
      `Invalid phash byteLength: got ${phashBuf?.byteLength ?? 0}, expected ${expectedPhashBytes}`,
    );
  }
}

// --- Main-thread yielding & constrained-mobile detection ---

const yieldToMain = () => new Promise((r) => setTimeout(r, 0));

const isMobileDevice = () =>
  (typeof navigator !== 'undefined') &&
  ((navigator.maxTouchPoints > 0) || ((navigator.hardwareConcurrency || 8) <= 4));

// --- Public Contract Functions (CONTRACTS.md) ---

/**
 * Initializes the V7 multi-domain card index (from IndexedDB cache or docs/data/*.gz)
 * and lazily loads DINOv3 ViT-S+/16 Q4 ONNX directly via `onnxruntime-web@1.20.1` (WASM).
 * @param {(info: { stage: string, message: string, progress: number, mode: 'loading'|'phash-ready'|'full-ready'|'error' }) => void} [onProgress]
 * @returns {Promise<{ count: number, modelReady: boolean, mode: string }>}
 */
export async function initScanner(onProgress) {
  const hasProgressCb = typeof onProgress === 'function';

  if (state.indexLoaded) {
    if (state.modelReady) {
      if (hasProgressCb) {
        try {
          onProgress({
            stage: 'ready',
            message: `Ready (${state.count.toLocaleString()} cards)`,
            progress: 1.0,
            mode: state.mode,
          });
        } catch (_) {
          // ignore listener errors
        }
      }
      return { count: state.count, modelReady: true, mode: state.mode };
    }

    if (!state.modelLoading) {
      if (hasProgressCb) state.listeners.add(onProgress);
      try {
        await loadDinov3ModelBackground();
      } finally {
        if (hasProgressCb) state.listeners.delete(onProgress);
      }
      return { count: state.count, modelReady: state.modelReady, mode: state.mode };
    }

    if (hasProgressCb) {
      try {
        onProgress({
          stage: 'phash-ready',
          message: `Index ready (${state.count.toLocaleString()} cards); vision model loading...`,
          progress: 0.70,
          mode: state.mode,
        });
      } catch (_) {
        // ignore listener errors
      }
      if (!state.modelReady && !state.modelFailed) {
        state.listeners.add(onProgress);
        state.modelPromise?.finally(() => {
          state.listeners.delete(onProgress);
        });
      }
    }
    return { count: state.count, modelReady: state.modelReady, mode: state.mode };
  }

  if (hasProgressCb) {
    state.listeners.add(onProgress);
  }

const LAST_INDEX_HINT_KEY = 'pokescanner_last_index_v7';

function readLastIndexHint(wantAdapter) {
  try {
    if (typeof localStorage === 'undefined') return null;
    const raw = localStorage.getItem(LAST_INDEX_HINT_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (
      !parsed ||
      typeof parsed.cacheKey !== 'string' ||
      !parsed.manifest ||
      typeof parsed.manifest !== 'object' ||
      parsed.fusionVersion !== FUSION_CONFIG.version ||
      Boolean(parsed.wantAdapter) !== Boolean(wantAdapter)
    ) {
      return null;
    }
    return parsed;
  } catch (_) {
    return null;
  }
}

function writeLastIndexHint(cacheKey, manifest, wantAdapter) {
  try {
    if (typeof localStorage === 'undefined') return;
    localStorage.setItem(LAST_INDEX_HINT_KEY, JSON.stringify({
      cacheKey,
      manifest,
      fusionVersion: FUSION_CONFIG.version,
      wantAdapter: Boolean(wantAdapter),
    }));
  } catch (_) {
    // ignore private-mode quota errors
  }
}

function clearLastIndexHint() {
  try {
    if (typeof localStorage === 'undefined') return;
    localStorage.removeItem(LAST_INDEX_HINT_KEY);
  } catch (_) {
    // ignore
  }
}

function unpackCachedNorms(buf, count) {
  if (!(buf instanceof ArrayBuffer) || buf.byteLength !== count * 4) return null;
  return new Float32Array(buf);
}

function applyManifestToState(manifest) {
  state.manifest = manifest;
  state.count = Number(manifest.count) || 0;
  state.dim = Number(manifest.dim) || 384;
  state.patchTokenStart = Number(
    manifest.patchTokenStart ?? manifest.blurRecipe?.patchTokenStart ?? FUSION_CONFIG.v2.patchTokenStart
  );
  state.patchMeanAlpha = Number(
    manifest.blurRecipe?.patchMeanAlpha ?? FUSION_CONFIG.v2.patchMeanAlpha
  );
  state.spatialConfig = manifest.spatialConfig || DEFAULT_SPATIAL_CONFIG;
  state.spatialDim = Number(state.spatialConfig.dim) || 366;
  return {
    hasBlurFile: Boolean(manifest.files?.embeddingsBlur),
    hasSpatialFile: Boolean(manifest.files?.spatialLayout),
    finishesUrl: resolveDataUrl(manifest.files?.cardFinishes || 'data/card-finishes.bin.gz'),
  };
}

function buildCacheKey(manifest, wantAdapter) {
  return `v7:${manifest.version}:${manifest.createdAt}:${manifest.count}:${FUSION_CONFIG.version}:${wantAdapter ? 'adp7' : 'base'}`;
}

function toExactBuffer(f32) {
  if (!f32) return null;
  return (f32.byteOffset === 0 && f32.byteLength === f32.buffer.byteLength)
    ? f32.buffer
    : f32.slice().buffer;
}

async function revalidateIndexManifestInBackground(activeCacheKey, wantAdapter) {
  try {
    const resp = await fetch(resolveDataUrl('data/index-manifest.json'), { cache: 'no-store' });
    if (!resp.ok) return;
    const remoteManifest = await resp.json();
    const remoteKey = buildCacheKey(remoteManifest, wantAdapter);
    if (remoteKey === activeCacheKey) return;

    // Newer index published: download & cache silently for the next reload without disrupting current session
    const rCount = Number(remoteManifest.count) || 0;
    const rDim = Number(remoteManifest.dim) || 384;
    const rSpatialDim = Number((remoteManifest.spatialConfig || DEFAULT_SPATIAL_CONFIG).dim) || 366;
    const rHasBlur = Boolean(remoteManifest.files?.embeddingsBlur);
    const rHasSpatial = Boolean(remoteManifest.files?.spatialLayout);
    const rAdapterUrl = wantAdapter ? resolveDataUrl(remoteManifest.files?.adapter || FUSION_CONFIG.v2.adapterFile) : null;
    const rFinUrl = resolveDataUrl(remoteManifest.files?.cardFinishes || 'data/card-finishes.bin.gz');

    const [metaParsed, embEntry, phashBuf, embBlurEntry, spatialEntry, adapterEntry, finishesBuf] = await Promise.all([
      fetchAndDecompressGzipJson(resolveDataUrl(remoteManifest.files.meta)),
      fetchAndDecompressGzip(resolveDataUrl(remoteManifest.files.embeddings)).then((buf) => {
        const arr = new Int8Array(buf);
        const n = Math.floor(arr.length / rDim);
        return { buf, norms: computeRowNormsInt8(arr, n, rDim) };
      }),
      fetchAndDecompressGzip(resolveDataUrl(remoteManifest.files.phash)),
      rHasBlur
        ? fetchAndDecompressGzip(resolveDataUrl(remoteManifest.files.embeddingsBlur)).then((buf) => {
          const arr = new Int8Array(buf);
          const n = Math.floor(arr.length / rDim);
          return { buf, norms: computeRowNormsInt8(arr, n, rDim) };
        })
        : Promise.resolve(null),
      rHasSpatial
        ? fetchAndDecompressGzip(resolveDataUrl(remoteManifest.files.spatialLayout)).then((buf) => {
          const arr = new Int8Array(buf);
          const n = Math.floor(arr.length / rSpatialDim);
          return { buf, norms: computeRowNormsInt8(arr, n, rSpatialDim) };
        })
        : Promise.resolve(null),
      rAdapterUrl
        ? fetchAndDecompressGzip(rAdapterUrl)
          .then((buf) => ({ buf, parsed: parseAdapterWeights(buf) }))
          .catch(() => null)
        : Promise.resolve(null),
      fetchAndDecompressGzip(rFinUrl).catch(() => null),
    ]);

    if (!Array.isArray(metaParsed) || metaParsed.length === 0 || (rCount > 0 && metaParsed.length !== rCount)) return;
    const dlCount = metaParsed.length;
    validateIndexBlobs({
      count: dlCount,
      dim: rDim,
      spatialDim: rSpatialDim,
      hasBlurFile: rHasBlur,
      hasSpatialFile: rHasSpatial,
      embeddingsBuf: embEntry.buf,
      embeddingsBlurBuf: embBlurEntry ? embBlurEntry.buf : null,
      spatialLayoutBuf: spatialEntry ? spatialEntry.buf : null,
      phashBuf,
    });
    const validFin = finishesBuf && finishesBuf.byteLength === dlCount ? finishesBuf : null;
    await idbSet(remoteKey, {
      meta: metaParsed,
      embeddings: embEntry.buf,
      embeddingsBlur: embBlurEntry ? embBlurEntry.buf : null,
      spatialLayout: spatialEntry ? spatialEntry.buf : null,
      adapter: (adapterEntry && adapterEntry.parsed) ? adapterEntry.buf : null,
      phash: phashBuf,
      cardFinishes: validFin,
      embNorms: toExactBuffer(embEntry.norms),
      embBlurNorms: embBlurEntry ? toExactBuffer(embBlurEntry.norms) : null,
      spatialNorms: spatialEntry ? toExactBuffer(spatialEntry.norms) : null,
    });
    writeLastIndexHint(remoteKey, remoteManifest, wantAdapter);
    idbPruneOtherKeys(remoteKey);
  } catch (_) {
    // Silent background revalidation failure keeps active cached index untouched
  }
}

  if (!state.initPromise) {
    state.initPromise = (async () => {
      try {
        state.mode = 'loading';
        emitProgress('manifest', 'Loading card catalog...', 0.05, 'loading');

        const wantAdapter = Boolean(FUSION_CONFIG.v2.adapterEnabled && FUSION_CONFIG.v2.adapterFile);
        const idbOpenPromise = openIndexDB().catch(() => null);
        let manifest = null;
        let hasBlurFile = false;
        let hasSpatialFile = false;
        let finishesUrl = '';
        let cacheKey = '';
        let cached = null;
        let usedSwrHint = false;
        let precomputedNorms = null;
        let restoredFromCache = false;
        let normsComplete = false;
        let pendingCacheUpgrade = null;

        // Instant Stale-While-Revalidate warm boot: restore directly from IndexedDB without waiting on network
        const hint = readLastIndexHint(wantAdapter);
        if (hint) {
          await idbOpenPromise;
          const hintCached = await idbGet(hint.cacheKey);
          if (hintCached) {
            manifest = hint.manifest;
            ({ hasBlurFile, hasSpatialFile, finishesUrl } = applyManifestToState(manifest));
            cacheKey = hint.cacheKey;
            cached = hintCached;
            usedSwrHint = true;
          } else {
            clearLastIndexHint();
          }
        }

        if (!cached) {
          const manifestResp = await fetch(resolveDataUrl('data/index-manifest.json'));
          if (!manifestResp.ok) {
            throw new Error(`Failed to fetch index-manifest.json (HTTP ${manifestResp.status})`);
          }
          manifest = await manifestResp.json();
          ({ hasBlurFile, hasSpatialFile, finishesUrl } = applyManifestToState(manifest));
          cacheKey = buildCacheKey(manifest, wantAdapter);
          emitProgress('cache-check', 'Checking local IndexedDB cache...', 0.12, 'loading');
          await idbOpenPromise;
          cached = await idbGet(cacheKey);
        }

        if (cached) {
          try {
            if (!Array.isArray(cached.meta) || cached.meta.length !== state.count) {
              throw new Error(`Cached meta length mismatch: got ${cached.meta?.length ?? 0}, expected ${state.count}`);
            }
            validateIndexBlobs({
              count: state.count,
              dim: state.dim,
              spatialDim: state.spatialDim,
              hasBlurFile,
              hasSpatialFile,
              embeddingsBuf: cached.embeddings,
              embeddingsBlurBuf: cached.embeddingsBlur,
              spatialLayoutBuf: cached.spatialLayout,
              phashBuf: cached.phash,
            });
            if (wantAdapter && cached.adapter !== null && !(cached.adapter instanceof ArrayBuffer)) {
              throw new Error('Cached adapter entry has invalid type');
            }
            let parsedAdapter = null;
            if (wantAdapter && cached.adapter instanceof ArrayBuffer) {
              parsedAdapter = parseAdapterWeights(cached.adapter);
              if (!parsedAdapter) {
                throw new Error('Cached adapter weights are corrupt or truncated');
              }
            }

            emitProgress('cache-hit', `Restoring ${state.count.toLocaleString()} cards from cache...`, 0.50, 'loading');
            state.meta = cached.meta;
            state.embeddings = new Int8Array(cached.embeddings);
            state.embeddingsBlur = hasBlurFile ? new Int8Array(cached.embeddingsBlur) : null;
            state.spatialLayout = hasSpatialFile ? new Int8Array(cached.spatialLayout) : null;
            state.adapter = parsedAdapter;
            state.phash = new Uint8Array(cached.phash);

            const cachedEmbNorms = unpackCachedNorms(cached.embNorms, state.count);
            const cachedBlurNorms = hasBlurFile ? unpackCachedNorms(cached.embBlurNorms, state.count) : null;
            const cachedSpNorms = hasSpatialFile ? unpackCachedNorms(cached.spatialNorms, state.count) : null;
            normsComplete = Boolean(
              cachedEmbNorms &&
              (!hasBlurFile || cachedBlurNorms) &&
              (!hasSpatialFile || cachedSpNorms)
            );
            precomputedNorms = {
              embNorms: cachedEmbNorms,
              embBlurNorms: cachedBlurNorms,
              spatialNorms: cachedSpNorms,
            };

            let validFin = null;
            let upgradedFinishes = false;
            if (cached.cardFinishes instanceof ArrayBuffer && cached.cardFinishes.byteLength === state.count) {
              state.finishes = new Uint8Array(cached.cardFinishes);
              validFin = cached.cardFinishes;
            } else {
              // Re-fetch only the tiny ~6 KB card-finishes.bin.gz and upgrade cache cleanly
              const finishesBuf = await fetchAndDecompressGzip(finishesUrl).catch(() => null);
              validFin = finishesBuf && finishesBuf.byteLength === state.count ? finishesBuf : null;
              state.finishes = validFin ? new Uint8Array(validFin) : null;
              upgradedFinishes = Boolean(validFin);
            }

            // Persist precomputed row norms (and finishes upgrade) asynchronously after buildAuxLookups runs
            if (!normsComplete || upgradedFinishes) {
              pendingCacheUpgrade = {
                cacheKey,
                manifest,
                embeddings: cached.embeddings,
                embeddingsBlur: cached.embeddingsBlur || null,
                spatialLayout: cached.spatialLayout || null,
                adapter: cached.adapter ?? null,
                phash: cached.phash,
                cardFinishes: validFin,
              };
            } else {
              writeLastIndexHint(cacheKey, manifest, wantAdapter);
            }
            restoredFromCache = true;
          } catch (cacheErr) {
            console.warn('[scanner-engine] Corrupt IndexedDB cache entry; evicting and re-downloading:', cacheErr);
            await idbDelete(cacheKey);
            clearLastIndexHint();
            state.meta = null;
            state.embeddings = null;
            state.embeddingsBlur = null;
            state.spatialLayout = null;
            state.adapter = null;
            state.phash = null;
            state.finishes = null;
            precomputedNorms = null;
            usedSwrHint = false;
            restoredFromCache = false;
            normsComplete = false;
            pendingCacheUpgrade = null;
          }
        }

        if (!restoredFromCache) {
          if (usedSwrHint || !manifest) {
            const manifestResp = await fetch(resolveDataUrl('data/index-manifest.json'));
            if (!manifestResp.ok) {
              throw new Error(`Failed to fetch index-manifest.json (HTTP ${manifestResp.status})`);
            }
            manifest = await manifestResp.json();
            ({ hasBlurFile, hasSpatialFile, finishesUrl } = applyManifestToState(manifest));
            cacheKey = buildCacheKey(manifest, wantAdapter);
          }
          emitProgress('download-index', `Downloading ${state.count.toLocaleString()}-card index...`, 0.20, 'loading');
          const adapterUrl = wantAdapter ? resolveDataUrl(manifest.files?.adapter || FUSION_CONFIG.v2.adapterFile) : null;
          const dim = state.dim;
          const spatialDim = state.spatialDim;

          // Parallelize all independent fetches + DecompressionStream AND overlap CPU parsing/norm
          // computation on smaller assets while large embedding blobs are still streaming/decompressing.
          const [metaParsed, embEntry, phashBuf, embBlurEntry, spatialEntry, adapterEntry, finishesBuf] = await Promise.all([
            fetchAndDecompressGzipJson(resolveDataUrl(manifest.files.meta)).then((parsed) => {
              if (Array.isArray(parsed) && parsed.length > 0) {
                state.meta = parsed;
                state.count = parsed.length;
                state.searchIndex = null;
                emitProgress(
                  'meta-ready',
                  `Catalog ready (${parsed.length.toLocaleString()} cards); downloading vision vectors...`,
                  0.35,
                  'loading',
                );
              }
              return parsed;
            }),
            fetchAndDecompressGzip(resolveDataUrl(manifest.files.embeddings)).then((buf) => {
              const arr = new Int8Array(buf);
              const n = Math.floor(arr.length / dim);
              return { buf, arr, norms: computeRowNormsInt8(arr, n, dim) };
            }),
            fetchAndDecompressGzip(resolveDataUrl(manifest.files.phash)),
            hasBlurFile
              ? fetchAndDecompressGzip(resolveDataUrl(manifest.files.embeddingsBlur)).then((buf) => {
                const arr = new Int8Array(buf);
                const n = Math.floor(arr.length / dim);
                return { buf, arr, norms: computeRowNormsInt8(arr, n, dim) };
              })
              : Promise.resolve(null),
            hasSpatialFile
              ? fetchAndDecompressGzip(resolveDataUrl(manifest.files.spatialLayout)).then((buf) => {
                const arr = new Int8Array(buf);
                const n = Math.floor(arr.length / spatialDim);
                return { buf, arr, norms: computeRowNormsInt8(arr, n, spatialDim) };
              })
              : Promise.resolve(null),
            adapterUrl
              ? fetchAndDecompressGzip(adapterUrl)
                .then((buf) => ({ buf, parsed: parseAdapterWeights(buf) }))
                .catch(() => null)
              : Promise.resolve(null),
            fetchAndDecompressGzip(finishesUrl).catch(() => null),
          ]);

          if (!Array.isArray(metaParsed) || metaParsed.length === 0) {
            throw new Error('Downloaded cards-meta.json is empty or malformed');
          }
          if (state.manifest?.count > 0 && metaParsed.length !== Number(state.manifest.count)) {
            throw new Error(`Downloaded meta length mismatch: got ${metaParsed.length}, expected ${state.manifest.count}`);
          }
          const downloadedCount = metaParsed.length;
          validateIndexBlobs({
            count: downloadedCount,
            dim,
            spatialDim,
            hasBlurFile,
            hasSpatialFile,
            embeddingsBuf: embEntry.buf,
            embeddingsBlurBuf: embBlurEntry ? embBlurEntry.buf : null,
            spatialLayoutBuf: spatialEntry ? spatialEntry.buf : null,
            phashBuf,
          });

          emitProgress('parse-index', 'Preparing multi-domain visual, spatial & pHash index...', 0.52, 'loading');
          state.meta = metaParsed;
          state.count = downloadedCount;
          state.embeddings = embEntry.arr;
          state.embeddingsBlur = embBlurEntry ? embBlurEntry.arr : null;
          state.spatialLayout = spatialEntry ? spatialEntry.arr : null;
          state.adapter = adapterEntry ? adapterEntry.parsed : null;
          state.phash = new Uint8Array(phashBuf);
          const validFin = finishesBuf && finishesBuf.byteLength === state.count ? finishesBuf : null;
          state.finishes = validFin ? new Uint8Array(validFin) : null;
          precomputedNorms = {
            embNorms: embEntry.norms,
            embBlurNorms: embBlurEntry ? embBlurEntry.norms : null,
            spatialNorms: spatialEntry ? spatialEntry.norms : null,
          };

          // Cache in IndexedDB (including precomputed row norms!) asynchronously without blocking scan readiness
          idbSet(cacheKey, {
            meta: state.meta,
            embeddings: embEntry.buf,
            embeddingsBlur: embBlurEntry ? embBlurEntry.buf : null,
            spatialLayout: spatialEntry ? spatialEntry.buf : null,
            adapter: (adapterEntry && adapterEntry.parsed) ? adapterEntry.buf : null,
            phash: phashBuf,
            cardFinishes: validFin,
            embNorms: toExactBuffer(embEntry.norms),
            embBlurNorms: embBlurEntry ? toExactBuffer(embBlurEntry.norms) : null,
            spatialNorms: spatialEntry ? toExactBuffer(spatialEntry.norms) : null,
          }).then(() => {
            writeLastIndexHint(cacheKey, manifest, wantAdapter);
            return idbPruneOtherKeys(cacheKey);
          });
        }

        // Yield 1 macrotask before heavy index lookup/norm work on cold boot or uncached norms
        // (keeping the already-warm SWR path with precomputed norms instant).
        if (!restoredFromCache || !normsComplete) {
          await yieldToMain();
        }
        buildAuxLookups(precomputedNorms);
        state.indexLoaded = true;
        state.mode = 'phash-ready';
        state.error = null;
        if (pendingCacheUpgrade) {
          const up = pendingCacheUpgrade;
          queueMicrotask(() => {
            if (!state.indexLoaded) return;
            idbSet(up.cacheKey, {
              meta: state.meta,
              embeddings: up.embeddings,
              embeddingsBlur: up.embeddingsBlur,
              spatialLayout: up.spatialLayout,
              adapter: up.adapter,
              phash: up.phash,
              cardFinishes: up.cardFinishes,
              embNorms: toExactBuffer(state.embNorms),
              embBlurNorms: toExactBuffer(state.embBlurNorms),
              spatialNorms: toExactBuffer(state.spatialNorms),
            });
            writeLastIndexHint(up.cacheKey, up.manifest, wantAdapter);
          });
        }
        // Mark modelLoading BEFORE emitting 'phash-ready' so UI never flashes "Offline Fast Mode"
        state.modelLoading = true;
        state.modelFailed = false;
        emitProgress(
          'phash-ready',
          `V7 Catalog ready (${state.count.toLocaleString()} cards). Loading DINOv3 ViT-S+/16...`,
          0.65,
          'phash-ready',
        );

        // Yield 1 macrotask after emitting 'phash-ready' so mobile Safari paints frames
        // and handles tab taps instantaneously before background WASM setup starts.
        await yieldToMain();
        loadDinov3ModelBackground();
        if (isMobileDevice()) {
          // Chain CRNN warmup after DINOv3 WASM settles so mobile Safari avoids peak RAM spikes.
          (state.modelPromise || Promise.resolve()).finally(() => {
            setTimeout(() => {
              initNumberReader().catch(() => false);
            }, 800);
          });
        } else {
          initNumberReader().catch(() => false);
        }
        if (usedSwrHint) {
          // Silently check for newer manifest in the background without blocking this instant warm boot
          revalidateIndexManifestInBackground(cacheKey, wantAdapter);
        }

        return { count: state.count, modelReady: state.modelReady, mode: state.mode };
      } catch (err) {
        state.mode = 'error';
        state.error = err?.message || String(err);
        state.modelLoading = false;
        emitProgress('error', `Scanner init failed: ${state.error}`, 0, 'error');
        state.initPromise = null;
        throw err;
      }
    })();
  }

  try {
    return await state.initPromise;
  } finally {
    if (hasProgressCb) {
      if (state.modelReady || state.modelFailed || !state.modelLoading) {
        state.listeners.delete(onProgress);
      } else {
        state.modelPromise?.finally(() => {
          state.listeners.delete(onProgress);
        });
      }
    }
  }
}

/**
 * Release transient search/verifier/OCR (and optionally CRNN) RAM when backgrounded on mobile.
 * Never touches `state.embeddings`, `state.meta`, or the active DINOv3 session.
 */
export async function releaseTransientMemory({ includeNumberReader = false } = {}) {
  state.searchIndex = null;
  try {
    clearVerifierCache();
  } catch {
    // ignore
  }
  await terminateOcrWorker().catch(() => {});
  if (includeNumberReader) {
    await disposeNumberReaderSession().catch(() => {});
  }
}

/**
 * Returns readiness and index stats.
 */
export function getScannerStatus() {
  const readyModel = Boolean(state.modelReady || isDinov3Ready());
  return {
    ready: state.indexLoaded,
    indexLoaded: state.indexLoaded,
    modelReady: readyModel,
    modelLoading: state.modelLoading,
    modelBackend: state.modelBackend,
    modelId: state.manifest?.modelId || DINOV3_MODEL_CONFIG.modelId,
    patchTokenStart: state.patchTokenStart,
    mode: state.mode,
    count: state.count,
    version: state.manifest?.version || null,
    createdAt: state.manifest?.createdAt || null,
    hasBlurIndex: Boolean(state.embeddingsBlur),
    hasSpatialIndex: Boolean(state.spatialLayout),
    hasAdapter: Boolean(state.adapter),
    adapterRank: state.adapter?.rank || 0,
    hasNumberReader: isNumberReaderReady(),
    hasFinishBitmask: Boolean(state.finishes),
    fusionVersion: FUSION_CONFIG.version,
    error: state.error,
  };
}

/**
 * Lazily builds a pre-normalized catalog search index + CSR trigram inverted index on first searchCatalog() call.
 * Soundness guarantee: normalizeAlnum is substring-preserving, so every match for any >=3-char alnum token
 * or qAlnum is guaranteed to appear in the posting list of every 3-gram of that substring (zero false negatives).
 */
function ensureSearchIndex() {
  const meta = state.meta;
  if (state.searchIndex && state.searchIndex.metaRef === meta) {
    return state.searchIndex;
  }
  const count = meta ? meta.length : 0;
  const lowerName = new Array(count);
  const lowerLocalId = new Array(count);
  const lowerSetId = new Array(count);
  const lowerSetName = new Array(count);
  const lowerCardId = new Array(count);
  const hay = new Array(count);
  const compactHay = new Array(count);

  const trigCounts = new Int32Array(TRIGRAM_SPACE);
  const lastSeen = new Int32Array(TRIGRAM_SPACE);
  lastSeen.fill(-1);
  let totalPostings = 0;

  for (let i = 0; i < count; i++) {
    const row = meta[i];
    const cidL = String(row[0]).toLowerCase();
    const nameL = String(row[1]).toLowerCase();
    const lidL = String(row[2]).toLowerCase();
    const sidL = String(row[3]).toLowerCase();
    const snameL = String(row[4]).toLowerCase();
    const h = `${nameL} ${lidL} ${snameL} ${sidL} ${cidL}`;

    lowerCardId[i] = cidL;
    lowerName[i] = nameL;
    lowerLocalId[i] = lidL;
    lowerSetId[i] = sidL;
    lowerSetName[i] = snameL;
    hay[i] = h;

    const chOut = h.replace(/[^a-z0-9]/g, '');
    compactHay[i] = chOut;
    const chLen = chOut.length;
    if (chLen >= 3) {
      let c0 = ALNUM_CODE[chOut.charCodeAt(0)];
      let c1 = ALNUM_CODE[chOut.charCodeAt(1)];
      for (let j = 2; j < chLen; j++) {
        const c2 = ALNUM_CODE[chOut.charCodeAt(j)];
        const tri = c0 * 1296 + c1 * 36 + c2;
        if (lastSeen[tri] !== i) {
          lastSeen[tri] = i;
          trigCounts[tri]++;
          totalPostings++;
        }
        c0 = c1;
        c1 = c2;
      }
    }
  }

  const trigOffsets = new Int32Array(TRIGRAM_SPACE + 1);
  let acc = 0;
  for (let t = 0; t < TRIGRAM_SPACE; t++) {
    trigOffsets[t] = acc;
    acc += trigCounts[t];
  }
  trigOffsets[TRIGRAM_SPACE] = acc;

  const trigPostings = new Int32Array(totalPostings);
  const cursor = new Int32Array(trigOffsets.subarray(0, TRIGRAM_SPACE));
  lastSeen.fill(-1);

  for (let i = 0; i < count; i++) {
    const ch = compactHay[i];
    const len = ch.length;
    if (len < 3) continue;
    let c0 = ALNUM_CODE[ch.charCodeAt(0)];
    let c1 = ALNUM_CODE[ch.charCodeAt(1)];
    for (let j = 2; j < len; j++) {
      const c2 = ALNUM_CODE[ch.charCodeAt(j)];
      const tri = c0 * 1296 + c1 * 36 + c2;
      if (lastSeen[tri] !== i) {
        lastSeen[tri] = i;
        trigPostings[cursor[tri]++] = i;
      }
      c0 = c1;
      c1 = c2;
    }
  }

  const collator = (typeof Intl !== 'undefined' && typeof Intl.Collator === 'function')
    ? new Intl.Collator()
    : null;

  state.searchIndex = {
    metaRef: meta,
    count,
    lowerName,
    lowerLocalId,
    lowerSetId,
    lowerSetName,
    lowerCardId,
    hay,
    compactHay,
    trigOffsets,
    trigPostings,
    seenStamp: new Uint32Array(count),
    stamp: 0,
    collator,
  };
  return state.searchIndex;
}

function rarestTrigram(alnumStr, trigOffsets) {
  const len = alnumStr.length;
  if (len < 3) return { tri: -1, count: Infinity };
  let bestTri = -1;
  let bestCount = Infinity;
  let c0 = ALNUM_CODE[alnumStr.charCodeAt(0)];
  let c1 = ALNUM_CODE[alnumStr.charCodeAt(1)];
  for (let j = 2; j < len; j++) {
    const c2 = ALNUM_CODE[alnumStr.charCodeAt(j)];
    const tri = c0 * 1296 + c1 * 36 + c2;
    const cnt = trigOffsets[tri + 1] - trigOffsets[tri];
    if (cnt < bestCount) {
      bestCount = cnt;
      bestTri = tri;
      if (cnt === 0) break;
    }
    c0 = c1;
    c1 = c2;
  }
  return { tri: bestTri, count: bestCount };
}

function selectSmallestIndicesByName(bucket, need, meta, cmpName) {
  const n = bucket.length;
  const cmpIdx = (a, b) => {
    const na = meta[a][1];
    const nb = meta[b][1];
    if (na !== nb) {
      const d = cmpName(na, nb);
      if (d !== 0) return d;
    }
    return a - b;
  };
  if (n <= need) {
    if (n > 1) bucket.sort(cmpIdx);
    return bucket;
  }
  if (n <= need * 4) {
    bucket.sort(cmpIdx);
    return bucket.slice(0, need);
  }
  // Bounded Top-K selection using a max-heap of size `need` (largest name at root)
  const heap = bucket.slice(0, need);
  const siftDown = (start) => {
    let cur = start;
    const val = heap[cur];
    while (true) {
      let left = (cur << 1) + 1;
      if (left >= need) break;
      let largest = left;
      const right = left + 1;
      if (right < need && cmpIdx(heap[right], heap[left]) > 0) {
        largest = right;
      }
      if (cmpIdx(heap[largest], val) <= 0) break;
      heap[cur] = heap[largest];
      cur = largest;
    }
    heap[cur] = val;
  };
  for (let p = (need >> 1) - 1; p >= 0; p--) siftDown(p);
  for (let i = need; i < n; i++) {
    const cand = bucket[i];
    if (cmpIdx(cand, heap[0]) < 0) {
      heap[0] = cand;
      siftDown(0);
    }
  }
  heap.sort(cmpIdx);
  return heap;
}

/**
 * Searches the loaded 22k+ card index by name / serial / set (for manual override).
 */
export function searchCatalog(query, limit = 20, includePocket = false) {
  if (!state.meta) return [];
  const q = String(query || '').trim().toLowerCase();
  if (!q) return [];
  const meta = state.meta;
  const count = meta.length;
  const lim = Math.min(count, Math.max(0, Math.floor(Number(limit) || 0)));
  if (lim <= 0) return [];

  const idx = ensureSearchIndex();
  const {
    lowerName,
    lowerLocalId,
    lowerCardId,
    hay,
    compactHay,
    trigOffsets,
    trigPostings,
    seenStamp,
    collator,
  } = idx;
  const pkt = (!includePocket && state.hasPocketCards) ? state.isPocket : null;
  const qAlnum = fastAlnumFromLower(q);
  const tokens = q.split(/\s+/).filter(Boolean);
  const tokLen = tokens.length;
  const wantBranch2 = qAlnum.length >= 3;

  // Find rarest trigram across tokens (for Branch 1) and across qAlnum (for Branch 2)
  let bestTri1 = -1;
  let bestCnt1 = Infinity;
  for (let t = 0; t < tokLen; t++) {
    const ta = fastAlnumFromLower(tokens[t]);
    if (ta.length >= 3) {
      const r = rarestTrigram(ta, trigOffsets);
      if (r.count < bestCnt1) {
        bestCnt1 = r.count;
        bestTri1 = r.tri;
        if (bestCnt1 === 0) break;
      }
    }
  }

  let bestTri2 = -1;
  let bestCnt2 = Infinity;
  if (wantBranch2) {
    const r2 = rarestTrigram(qAlnum, trigOffsets);
    bestTri2 = r2.tri;
    bestCnt2 = r2.count;
  }

  // 5 exact rank buckets: 3.0, 2.2, 1.6, 1.0, 0.8 (early lower-bucket pruning once higher buckets fill `lim`)
  const b3 = [];
  const b22 = [];
  const b16 = [];
  const b10 = [];
  const b08 = [];

  if (++idx.stamp === 0xffffffff) {
    seenStamp.fill(0);
    idx.stamp = 1;
  }
  const stamp = idx.stamp;

  const evalCardFull = (i, checkBranch2) => {
    if (pkt && pkt[i]) return;
    const h = hay[i];
    let match = true;
    for (let t = 0; t < tokLen; t++) {
      if (h.indexOf(tokens[t]) === -1) {
        match = false;
        break;
      }
    }
    if (match) {
      const nLow = lowerName[i];
      if (nLow === q || lowerLocalId[i] === q || lowerCardId[i] === q) {
        b3.push(i);
      } else if (b3.length < lim) {
        if (nLow.startsWith(q)) {
          b22.push(i);
        } else if (b3.length + b22.length < lim) {
          if (nLow.indexOf(q) !== -1) {
            b16.push(i);
          } else if (b3.length + b22.length + b16.length < lim) {
            b10.push(i);
          }
        }
      }
    } else if (checkBranch2 && b3.length + b22.length + b16.length + b10.length < lim) {
      if (compactHay[i].indexOf(qAlnum) !== -1) {
        b08.push(i);
      }
    }
  };

  if (bestTri1 >= 0) {
    if (bestCnt1 > 0) {
      const start = trigOffsets[bestTri1];
      const end = trigOffsets[bestTri1 + 1];
      const samePosting = wantBranch2 && bestTri2 === bestTri1;
      for (let p = start; p < end; p++) {
        const ci = trigPostings[p];
        seenStamp[ci] = stamp;
        evalCardFull(ci, wantBranch2);
      }
      if (
        wantBranch2 &&
        !samePosting &&
        bestTri2 >= 0 &&
        bestCnt2 > 0 &&
        b3.length + b22.length + b16.length + b10.length < lim
      ) {
        const start2 = trigOffsets[bestTri2];
        const end2 = trigOffsets[bestTri2 + 1];
        for (let p = start2; p < end2; p++) {
          const ci = trigPostings[p];
          if (seenStamp[ci] === stamp) continue;
          if (pkt && pkt[ci]) continue;
          if (compactHay[ci].indexOf(qAlnum) !== -1) {
            b08.push(ci);
          }
        }
      }
    } else if (wantBranch2 && bestTri2 >= 0 && bestCnt2 > 0) {
      // Branch 1 impossible; only check Branch 2 posting list
      const start2 = trigOffsets[bestTri2];
      const end2 = trigOffsets[bestTri2 + 1];
      for (let p = start2; p < end2; p++) {
        const ci = trigPostings[p];
        if (pkt && pkt[ci]) continue;
        if (compactHay[ci].indexOf(qAlnum) !== -1) {
          b08.push(ci);
        }
      }
    }
  } else {
    // Short-token query (all tokens < 3 alnum chars): tight pre-normalized scan for Branch 1
    for (let i = 0; i < count; i++) {
      if (pkt && pkt[i]) continue;
      const h = hay[i];
      let match = true;
      for (let t = 0; t < tokLen; t++) {
        if (h.indexOf(tokens[t]) === -1) {
          match = false;
          break;
        }
      }
      if (match) {
        seenStamp[i] = stamp;
        const nLow = lowerName[i];
        if (nLow === q || lowerLocalId[i] === q || lowerCardId[i] === q) {
          b3.push(i);
        } else if (b3.length < lim) {
          if (nLow.startsWith(q)) {
            b22.push(i);
          } else if (b3.length + b22.length < lim) {
            if (nLow.indexOf(q) !== -1) {
              b16.push(i);
            } else if (b3.length + b22.length + b16.length < lim) {
              b10.push(i);
            }
          }
        }
      }
    }
    if (
      wantBranch2 &&
      bestTri2 >= 0 &&
      bestCnt2 > 0 &&
      b3.length + b22.length + b16.length + b10.length < lim
    ) {
      const start2 = trigOffsets[bestTri2];
      const end2 = trigOffsets[bestTri2 + 1];
      for (let p = start2; p < end2; p++) {
        const ci = trigPostings[p];
        if (seenStamp[ci] === stamp) continue;
        if (pkt && pkt[ci]) continue;
        if (compactHay[ci].indexOf(qAlnum) !== -1) {
          b08.push(ci);
        }
      }
    }
  }

  const cmpName = collator ? (a, b) => collator.compare(a, b) : (a, b) => a.localeCompare(b);
  const buckets = [b3, b22, b16, b10, b08];
  const out = [];
  for (let b = 0; b < buckets.length && out.length < lim; b++) {
    const bkt = buckets[b];
    if (bkt.length === 0) continue;
    const need = lim - out.length;
    const picked = selectSmallestIndicesByName(bkt, need, meta, cmpName);
    for (let j = 0; j < picked.length; j++) {
      const row = meta[picked[j]];
      out.push({
        id: row[0],
        name: row[1],
        localId: row[2],
        setId: row[3],
        setName: row[4],
        setOfficial: row[5],
        imageBase: row[6],
        finishMask: state.finishes ? state.finishes[picked[j]] : 0,
      });
    }
  }
  return out;
}

/**
 * Detects 1 or more Pokémon cards in a photo canvas and warps each to 245x342.
 * Attaches optional `_ringCrop` and `_altCrops` fallbacks onto `cropCanvas` for automatic rescue in identifyCard().
 */
export async function detectCardsInImage(source, options = {}) {
  const results = await detectCardsInCanvas(source, options);
  if (Array.isArray(results)) {
    for (const det of results) {
      if (det && det.cropCanvas) {
        if (det._ringCrop) {
          det.cropCanvas._ringCrop = det._ringCrop;
        }
        if (Array.isArray(det.altCrops) && det.altCrops.length > 0) {
          det.cropCanvas._altCrops = det.altCrops;
        }
        if (det.confidence !== undefined) {
          det.cropCanvas._quadConfidence = det.confidence;
        }
        if (det.source !== undefined) {
          det.cropCanvas._quadSource = det.source;
        }
      }
    }
  }
  return results;
}

function getOcrRescueIndices(ocrInfo, excludePocket) {
  const out = new Set();
  if (!state.serialLookup) return out;
  const limit = FUSION_CONFIG.retrieval.ocrRescueLimit;
  const lid = stripLeadingZeros(ocrInfo.localPart || '');
  const setTotal = ocrInfo.setTotal;
  const promoHint = ocrInfo.promoSetHint;

  const pushKey = (k) => {
    const arr = state.serialLookup.get(k);
    if (!arr) return;
    for (let i = 0; i < arr.length && out.size < limit; i++) {
      const idx = arr[i];
      if (excludePocket && state.isPocket && state.isPocket[idx]) continue;
      out.add(idx);
    }
  };
  if (promoHint && lid) pushKey(`${promoHint}:${lid}`);
  if (lid && setTotal !== null && setTotal !== undefined) pushKey(`${lid}/${setTotal}`);
  if (lid && /[A-Z]/.test(lid)) pushKey(lid);
  return out;
}

function rotateCanvas180(canvas) {
  const out = document.createElement('canvas');
  out.width = canvas.width;
  out.height = canvas.height;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.translate(out.width, out.height);
  ctx.rotate(Math.PI);
  ctx.drawImage(canvas, 0, 0);
  if (canvas._ocrCanvas) {
    out._ocrCanvas = rotateCanvas180(canvas._ocrCanvas);
  }
  if (canvas._rawCanvas) {
    out._rawCanvas = rotateCanvas180(canvas._rawCanvas);
  }
  return out;
}

function rotateCanvas90(canvas, deg) {
  // deg === 90 matches PIL rotate(90, expand=True) (90 deg CCW); deg === 270 is 90 deg CW
  const out = document.createElement('canvas');
  out.width = canvas.height;
  out.height = canvas.width;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  if (deg === 90) {
    ctx.translate(0, out.height);
    ctx.rotate(-Math.PI / 2);
  } else {
    ctx.translate(out.width, 0);
    ctx.rotate(Math.PI / 2);
  }
  ctx.drawImage(canvas, 0, 0);
  if (canvas._ocrCanvas) {
    out._ocrCanvas = rotateCanvas90(canvas._ocrCanvas, deg);
  }
  if (canvas._rawCanvas) {
    out._rawCanvas = rotateCanvas90(canvas._rawCanvas, deg);
  }
  return out;
}

function mergeTimings(primary, secondary) {
  secondary.timingsMs = {
    total: Math.round(((primary.timingsMs?.total || 0) + (secondary.timingsMs?.total || 0)) * 100) / 100,
    embed: Math.round(((primary.timingsMs?.embed || 0) + (secondary.timingsMs?.embed || 0)) * 100) / 100,
    ocr: Math.round(((primary.timingsMs?.ocr || 0) + (secondary.timingsMs?.ocr || 0)) * 100) / 100,
    rank: Math.round(((primary.timingsMs?.rank || 0) + (secondary.timingsMs?.rank || 0)) * 100) / 100,
  };
}

async function rankSingleOrientation(cropCanvas, { topK, useOcr, forcePhashOnly, excludePocket, qualityMetrics = null, returnContext = false, fastPath = true }) {
  const t0 = performance.now();
  const count = state.count;
  const dim = state.dim;
  const v2 = FUSION_CONFIG.v2;
  const useDinov2 = (state.modelReady || isDinov3Ready()) && !forcePhashOnly;

  const cropCanon = ensureCanonicalCanvas(cropCanvas);
  let enhancedCanon = null;
  try {

  // 0. Image quality assessment + gentle non-destructive glare/dark/cast enhancement
  const quality = hasFullQualityMetrics(qualityMetrics) ? qualityMetrics : measureImageQuality(cropCanon);
  const sharpnessScore = Number(quality.sharpnessScore ?? 100);
  const isBlurry = Boolean(quality.isBlurry ?? (sharpnessScore < v2.blurrySharpnessThreshold));
  enhancedCanon = enhanceForRecognition(cropCanon, quality);

  // Read canonical RGBA once and share across DINOv3 preprocessing, spatial layout, and pHash
  const enhancedImgData = (enhancedCanon.width === CANONICAL_W && enhancedCanon.height === CANONICAL_H)
    ? enhancedCanon.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, CANONICAL_W, CANONICAL_H)
    : enhancedCanon;

  // 1. Multi-domain visual embedding (single pass + 366-D spatial layout + adaptive 88% TTA)
  const tEmb0 = performance.now();
  let zVis;
  let sSharp;
  let sBlur;
  let sSpatial;
  let visualScores;

  if (useDinov2) {
    const [wS, wB, wSp] = getDomainWeights(sharpnessScore);
    const d0 = await scoreVisualDomains(enhancedImgData, excludePocket, wS, wB, wSp, sharpnessScore);
    zVis = d0.zVis;
    sSharp = d0.sSharp;
    sBlur = d0.sBlur;
    sSpatial = d0.sSpatial;

    let top1Z0 = -Infinity;
    const pkt = (excludePocket && state.hasPocketCards) ? state.isPocket : null;
    if (pkt) {
      for (let i = 0; i < count; i++) {
        if (pkt[i]) continue;
        if (zVis[i] > top1Z0) top1Z0 = zVis[i];
      }
    } else {
      for (let i = 0; i < count; i++) {
        if (zVis[i] > top1Z0) top1Z0 = zVis[i];
      }
    }
    if (!Number.isFinite(top1Z0)) top1Z0 = 0;
    const top1Vis0 = zToCalibratedVisualScalar(top1Z0, v2.zSigmoidMid, v2.zSigmoidScale);

    // Multi-Crop TTA (88% center crop) on blurry or low-confidence shots
    if (sharpnessScore < v2.ttaTriggerSharpnessBelow || top1Vis0 < v2.ttaTriggerVisBelow) {
      const ttaImgData = centerCropCanonicalImageData(enhancedCanon, v2.ttaCropFrac);
      const dt = await scoreVisualDomains(ttaImgData, excludePocket, wS, wB, wSp, sharpnessScore);
      try {
        const offset = v2.ttaMarginOffset;
        const dtZ = dt.zVis;
        const dtS = dt.sSharp;
        const dtB = dt.sBlur;
        const dtSp = dt.sSpatial;
        for (let i = 0; i < count; i++) {
          const zt = dtZ[i] - offset;
          if (zt > zVis[i]) {
            zVis[i] = zt;
            sSharp[i] = dtS[i];
            sBlur[i] = dtB[i];
            sSpatial[i] = dtSp[i];
          }
        }
      } finally {
        releaseF32(dt.zVis);
        releaseF32(dt.sSharp);
        releaseF32(dt.sBlur);
        releaseF32(dt.sSpatial);
      }
    }

    visualScores = zToCalibratedVisualArray(zVis, v2.zSigmoidMid, v2.zSigmoidScale, acquireF32(count));
  } else {
    zVis = acquireF32(count);
    sSharp = acquireF32(count);
    sBlur = acquireF32(count);
    sSpatial = acquireF32(count);
    visualScores = acquireF32(count);
    zVis.fill(0);
    sSharp.fill(0);
    sBlur.fill(0);
    sSpatial.fill(0);
    visualScores.fill(0);
  }
  const embedMs = performance.now() - tEmb0;

  // 2. Multi-zone pHash + 2x2 color similarity (unrolled fixed 8+8+12 byte ops)
  const qPhash = computePhashBytes(enhancedImgData);
  const phashScores = acquireF32(count);
  const colorScores = acquireF32(count);
  const phIdx = state.phash;
  const inv64 = 1 / 64;
  const invColorDenom = 1 / (12 * 255);
  const q0 = qPhash[0], q1 = qPhash[1], q2 = qPhash[2], q3 = qPhash[3];
  const q4 = qPhash[4], q5 = qPhash[5], q6 = qPhash[6], q7 = qPhash[7];
  const q8 = qPhash[8], q9 = qPhash[9], q10 = qPhash[10], q11 = qPhash[11];
  const q12 = qPhash[12], q13 = qPhash[13], q14 = qPhash[14], q15 = qPhash[15];
  const c0 = qPhash[16], c1 = qPhash[17], c2 = qPhash[18], c3 = qPhash[19];
  const c4 = qPhash[20], c5 = qPhash[21], c6 = qPhash[22], c7 = qPhash[23];
  const c8 = qPhash[24], c9 = qPhash[25], c10 = qPhash[26], c11 = qPhash[27];

  for (let i = 0, off = 0; i < count; i++, off += 28) {
    const hamFull =
      POPCOUNT[phIdx[off] ^ q0] + POPCOUNT[phIdx[off + 1] ^ q1] +
      POPCOUNT[phIdx[off + 2] ^ q2] + POPCOUNT[phIdx[off + 3] ^ q3] +
      POPCOUNT[phIdx[off + 4] ^ q4] + POPCOUNT[phIdx[off + 5] ^ q5] +
      POPCOUNT[phIdx[off + 6] ^ q6] + POPCOUNT[phIdx[off + 7] ^ q7];
    const hamArt =
      POPCOUNT[phIdx[off + 8] ^ q8] + POPCOUNT[phIdx[off + 9] ^ q9] +
      POPCOUNT[phIdx[off + 10] ^ q10] + POPCOUNT[phIdx[off + 11] ^ q11] +
      POPCOUNT[phIdx[off + 12] ^ q12] + POPCOUNT[phIdx[off + 13] ^ q13] +
      POPCOUNT[phIdx[off + 14] ^ q14] + POPCOUNT[phIdx[off + 15] ^ q15];
    phashScores[i] = 0.45 * (1 - hamFull * inv64) + 0.55 * (1 - hamArt * inv64);

    let d0 = phIdx[off + 16] - c0; if (d0 < 0) d0 = -d0;
    let d1 = phIdx[off + 17] - c1; if (d1 < 0) d1 = -d1;
    let d2 = phIdx[off + 18] - c2; if (d2 < 0) d2 = -d2;
    let d3 = phIdx[off + 19] - c3; if (d3 < 0) d3 = -d3;
    let d4 = phIdx[off + 20] - c4; if (d4 < 0) d4 = -d4;
    let d5 = phIdx[off + 21] - c5; if (d5 < 0) d5 = -d5;
    let d6 = phIdx[off + 22] - c6; if (d6 < 0) d6 = -d6;
    let d7 = phIdx[off + 23] - c7; if (d7 < 0) d7 = -d7;
    let d8 = phIdx[off + 24] - c8; if (d8 < 0) d8 = -d8;
    let d9 = phIdx[off + 25] - c9; if (d9 < 0) d9 = -d9;
    let d10 = phIdx[off + 26] - c10; if (d10 < 0) d10 = -d10;
    let d11 = phIdx[off + 27] - c11; if (d11 < 0) d11 = -d11;
    const cSim = 1 - (d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7 + d8 + d9 + d10 + d11) * invColorDenom;
    colorScores[i] = cSim > 0 ? cSim : 0;
  }

  // 3. Targeted OCR (automatically suppressed on blurry crops or clear visual-first winners!)
  const pktMask = (excludePocket && state.hasPocketCards) ? state.isPocket : null;
  const baseScores = ensureScratchF32('baseScores', count);
  let fastPathVisualSkip = false;
  let fastPathNonCardSkip = false;

  if (useOcr && useDinov2 && fastPath) {
    const bw = isBlurry && FUSION_CONFIG.weights.blurNoOcr
      ? FUSION_CONFIG.weights.blurNoOcr
      : FUSION_CONFIG.weights.fullNoOcr;
    const bwV = bw.visual;
    const bwP = bw.phash;
    const bwC = bw.color;
    if (pktMask) {
      for (let i = 0; i < count; i++) {
        baseScores[i] = pktMask[i] ? -1 : (bwV * visualScores[i] + bwP * phashScores[i] + bwC * colorScores[i]);
      }
    } else {
      for (let i = 0; i < count; i++) {
        baseScores[i] = bwV * visualScores[i] + bwP * phashScores[i] + bwC * colorScores[i];
      }
    }
    const preK = Math.min(count, 12);
    if (preK >= 2) {
      if (!_scratch.heapIdx || _scratch.heapIdx.length < preK) {
        _scratch.heapIdx = new Int32Array(preK);
        _scratch.heapVal = new Float32Array(preK);
      }
      const preFilled = selectTopKIndices(baseScores, count, preK, _scratch.heapIdx, _scratch.heapVal);
      const preVisualTop12 = [];
      for (let k = 0; k < preFilled; k++) {
        const idx = _scratch.heapIdx[k];
        const row = state.meta[idx];
        preVisualTop12.push({
          idx,
          id: row[0],
          name: row[1],
          localId: row[2],
          setId: row[3],
          setName: row[4],
          setOfficial: row[5],
          score: Math.round(baseScores[idx] * 100000) / 100000,
          signals: {
            visual: Math.round(visualScores[idx] * 100000) / 100000,
            zVisual: Math.round(zVis[idx] * 10000) / 10000,
            ocrSerial: 0,
          },
        });
      }
      preVisualTop12.sort((a, b) => b.score - a.score);
      const topIdx0 = preVisualTop12.length > 0 ? preVisualTop12[0].idx : -1;
      const topRawCos = topIdx0 >= 0 ? Math.max(sSharp[topIdx0], sBlur[topIdx0]) : 0;
      if (topRawCos < 0.26) {
        fastPathVisualSkip = true;
        fastPathNonCardSkip = true;
      } else if (!isBlurry) {
        const preLa = computeLookAlike(preVisualTop12, {}, true);
        const clearVisualWinner =
          preVisualTop12.length >= 2 &&
          preVisualTop12[0].signals.visual >= FAST_PATH_MIN_VISUAL &&
          preVisualTop12[0].signals.zVisual >= FAST_PATH_MIN_Z &&
          (preVisualTop12[0].score - preVisualTop12[1].score) >= FAST_PATH_MIN_SCORE_GAP &&
          !preLa.lookAlikeWarning;
        if (clearVisualWinner) {
          fastPathVisualSkip = true;
        }
      }
    }
  }

  let ocrInfo = {
    rawName: '',
    cleanedName: '',
    rawSerial: '',
    normalizedSerial: '',
    localPart: '',
    promoSetHint: null,
    setTotal: null,
    skippedLowSharpness: false,
  };
  let ocrMs = 0;
  if (useOcr && !fastPathVisualSkip) {
    const tOcr0 = performance.now();
    ocrInfo = await runCardOcr(cropCanvas, { isBlurry });
    ocrMs = performance.now() - tOcr0;
  }

  // 4. Shortlist & Visual-Gated Multi-Signal Fusion (mirrors ml/recognizer.py)
  const tRank0 = performance.now();
  const hasName = Boolean(ocrInfo.cleanedName && ocrInfo.cleanedName.length >= 3);
  const hasSerial = Boolean(ocrInfo.normalizedSerial);

  let mode;
  let weights;
  if (!useDinov2) {
    mode = 'phash-only';
    weights = (hasName || hasSerial) ? { ...FUSION_CONFIG.weights.phashOnlyWithOcr } : { ...FUSION_CONFIG.weights.phashOnlyNoOcr };
    if (hasName !== hasSerial) {
      if (!hasName) weights.ocrName = 0;
      if (!hasSerial) weights.ocrSerial = 0;
      const wSum = weights.phash + weights.color + weights.ocrName + weights.ocrSerial;
      if (wSum > 0) {
        weights.phash /= wSum;
        weights.color /= wSum;
        weights.ocrName /= wSum;
        weights.ocrSerial /= wSum;
      }
    }
    if (pktMask) {
      for (let i = 0; i < count; i++) {
        baseScores[i] = pktMask[i] ? -1 : (0.74 * phashScores[i] + 0.26 * colorScores[i]);
      }
    } else {
      for (let i = 0; i < count; i++) {
        baseScores[i] = 0.74 * phashScores[i] + 0.26 * colorScores[i];
      }
    }
  } else {
    if (hasName && hasSerial) {
      weights = FUSION_CONFIG.weights.fullWithOcr;
      mode = 'dinov3+phash+ocr';
    } else if (hasSerial) {
      weights = FUSION_CONFIG.weights.fullWithSerialOnly;
      mode = 'dinov3+phash+ocr';
    } else if (hasName) {
      weights = FUSION_CONFIG.weights.fullWithNameOnly;
      mode = 'dinov3+phash+ocr';
    } else if (isBlurry && FUSION_CONFIG.weights.blurNoOcr) {
      weights = FUSION_CONFIG.weights.blurNoOcr;
      mode = 'dinov3+phash';
    } else {
      weights = FUSION_CONFIG.weights.fullNoOcr;
      mode = 'dinov3+phash';
    }
    if (!fastPathVisualSkip) {
      const bw = isBlurry && FUSION_CONFIG.weights.blurNoOcr
        ? FUSION_CONFIG.weights.blurNoOcr
        : FUSION_CONFIG.weights.fullNoOcr;
      const bwV = bw.visual;
      const bwP = bw.phash;
      const bwC = bw.color;
      if (pktMask) {
        for (let i = 0; i < count; i++) {
          baseScores[i] = pktMask[i] ? -1 : (bwV * visualScores[i] + bwP * phashScores[i] + bwC * colorScores[i]);
        }
      } else {
        for (let i = 0; i < count; i++) {
          baseScores[i] = bwV * visualScores[i] + bwP * phashScores[i] + bwC * colorScores[i];
        }
      }
    }
  }

  // Select top shortlistSize indices via O(N + M log K) reusable binary min-heap
  const shortlistSize = Math.min(count, FUSION_CONFIG.retrieval.shortlistSize);
  if (!_scratch.heapIdx || _scratch.heapIdx.length < shortlistSize) {
    _scratch.heapIdx = new Int32Array(shortlistSize);
    _scratch.heapVal = new Float32Array(shortlistSize);
  }
  const topIdx = _scratch.heapIdx;
  const topVal = _scratch.heapVal;
  const topFilled = selectTopKIndices(baseScores, count, shortlistSize, topIdx, topVal);

  const pool = new Set();
  for (let k = 0; k < topFilled; k++) {
    pool.add(topIdx[k]);
  }
  if (hasSerial) {
    for (const ridx of getOcrRescueIndices(ocrInfo, excludePocket)) pool.add(ridx);
  }

  let maxVis = 0;
  if (useDinov2) {
    for (const idx of pool) {
      if (visualScores[idx] > maxVis) maxVis = visualScores[idx];
    }
  }
  const { fullPowerGap, decaySpan, minGate } = FUSION_CONFIG.ocrVisualGate;

  const scored = [];
  for (const idx of pool) {
    const row = state.meta[idx];
    const visS = visualScores[idx];
    const phS = phashScores[idx];
    const colS = colorScores[idx];
    const nameS = hasName ? scoreOcrName(ocrInfo.cleanedName, row[1]) : 0;
    const serS = hasSerial ? scoreOcrSerial(ocrInfo, row[2], row[3], row[5]) : 0;

    let ocrGate = 1.0;
    if (useDinov2) {
      const vgap = Math.max(0, maxVis - visS);
      if (vgap > fullPowerGap) {
        ocrGate = Math.max(minGate, 1.0 - (vgap - fullPowerGap) / Math.max(1e-6, decaySpan));
      }
    }

    const score =
      weights.visual * visS +
      weights.phash * phS +
      weights.color * colS +
      ocrGate * (weights.ocrName * nameS + weights.ocrSerial * serS);

    const shClamp = Math.max(0, Math.min(1, sSharp[idx]));
    const blClamp = Math.max(0, Math.min(1, sBlur[idx]));
    const spClamp = Math.max(0, Math.min(1, sSpatial[idx]));

    scored.push({
      id: row[0],
      name: row[1],
      localId: row[2],
      setId: row[3],
      setName: row[4],
      setOfficial: row[5],
      imageBase: row[6],
      score: Math.round(score * 100000) / 100000,
      finishMask: state.finishes ? state.finishes[idx] : 0,
      signals: {
        visual: Math.round(visS * 100000) / 100000,
        sharp: Math.round(shClamp * 100000) / 100000,
        blur: Math.round(blClamp * 100000) / 100000,
        spatial: Math.round(spClamp * 100000) / 100000,
        zVisual: Math.round(zVis[idx] * 10000) / 10000,
        phash: Math.round(phS * 100000) / 100000,
        color: Math.round(colS * 100000) / 100000,
        ocrName: Math.round(nameS * 100000) / 100000,
        ocrSerial: Math.round(serS * 100000) / 100000,
      },
    });
  }

  scored.sort((a, b) => b.score - a.score);
  const candidates = scored.slice(0, Math.max(1, topK));

  // 5. High-recall Look-Alike ambiguity detection (scans top-12 + catalog twins)
  const { lookAlikeWarning, lookAlikeReason } = computeLookAlike(scored.slice(0, 12), ocrInfo, useDinov2);

  const rankMs = performance.now() - tRank0;
  const totalMs = performance.now() - t0;

  const out = {
    candidates,
    _shortlist: scored.slice(0, 60),
    lookAlikeWarning,
    lookAlikeReason,
    quality,
    ocr: {
      rawName: ocrInfo.rawName,
      rawSerial: ocrInfo.rawSerial,
      normalizedSerial: ocrInfo.normalizedSerial,
      setTotal: ocrInfo.setTotal,
      skippedLowSharpness: Boolean(ocrInfo.skippedLowSharpness),
    },
    mode,
    fastPathVisualSkip,
    fastPathNonCardSkip,
    timingsMs: {
      total: Math.round(totalMs * 100) / 100,
      embed: Math.round(embedMs * 100) / 100,
      ocr: Math.round(ocrMs * 100) / 100,
      rank: Math.round(rankMs * 100) / 100,
    },
  };
  if (returnContext) {
    out._ctx = {
      visualScores,
      zVis,
      sSharp,
      sBlur,
      sSpatial,
      phashScores,
      colorScores,
      maxVis,
      wVis: weights.visual,
      wPh: weights.phash,
      wCol: weights.color,
      wOn: weights.ocrName,
      wOs: weights.ocrSerial,
      fullGap: fullPowerGap,
      decaySpan,
      minGate,
      hasName,
      ocrInfo,
      forcePhashOnly: !useDinov2,
    };
  } else {
    releaseF32(visualScores);
    releaseF32(zVis);
    releaseF32(sSharp);
    releaseF32(sBlur);
    releaseF32(sSpatial);
    releaseF32(phashScores);
    releaseF32(colorScores);
  }
  return out;
  } finally {
    if (enhancedCanon && enhancedCanon !== cropCanon && enhancedCanon !== cropCanvas) {
      enhancedCanon.width = 0;
      enhancedCanon.height = 0;
    }
    if (cropCanon && cropCanon !== cropCanvas) {
      cropCanon.width = 0;
      cropCanon.height = 0;
    }
  }
}

function computeLookAlike(rankedList, ocrInfo, useDinov2) {
  const la = FUSION_CONFIG.lookAlike;
  const dim = state.dim;
  if (!Array.isArray(rankedList) || rankedList.length < 2) {
    return { lookAlikeWarning: false, lookAlikeReason: null };
  }

  const c1 = rankedList[0];
  const c2 = rankedList[1];
  const v1 = c1.signals.visual;
  const v2 = c2.signals.visual;
  const b1 = basePokemonName(c1.name);

  let sameSpeciesRival = null;
  for (let k = 1; k < Math.min(12, rankedList.length); k++) {
    const ck = rankedList[k];
    if (ck.id === c1.id) continue;
    const sameBase = Boolean(b1 && basePokemonName(ck.name) === b1);
    const tokOverlap = !sameBase && wholeSpeciesOverlap(b1, ck.name);
    if (!sameBase && !tokOverlap) continue;
    const vk = ck.signals.visual;
    if (useDinov2) {
      if (sameBase && vk >= la.sameNameVisualMin && ((v1 - vk) <= la.sameNameVisualGap || (c1.score - ck.score) <= la.sameNameScoreGap)) {
        sameSpeciesRival = ck;
        break;
      }
      if (tokOverlap && vk >= la.sameNameVisualMin && (v1 - vk) <= la.speciesTokenGap) {
        sameSpeciesRival = ck;
        break;
      }
    } else if (sameBase && (c1.score - ck.score) <= la.sameNameScoreGap) {
      sameSpeciesRival = ck;
      break;
    }
  }

  let catalogTwin = null;
  if (!sameSpeciesRival && useDinov2 && b1 && state.idToIdx && state.speciesLookup) {
    const idx1 = state.idToIdx.get(c1.id);
    const peers = state.speciesLookup.get(b1);
    if (idx1 !== undefined && peers && peers.length > 1) {
      const off1 = idx1 * dim;
      const n1 = state.embNorms[idx1];
      let bestSim = -1;
      let bestPeer = -1;
      for (let p = 0; p < peers.length; p++) {
        const j = peers[p];
        if (j === idx1) continue;
        const dot = dotInt8Pair(state.embeddings, off1, j * dim, dim);
        const cos = dot / (n1 * state.embNorms[j]);
        if (cos > bestSim) {
          bestSim = cos;
          bestPeer = j;
        }
      }
      if (bestSim >= la.catalogTwinCosine && bestPeer >= 0) {
        const tr = state.meta[bestPeer];
        catalogTwin = { id: tr[0], name: tr[1], localId: tr[2], setName: tr[4] };
      }
    }
  }

  if (sameSpeciesRival) {
    if (c1.signals.ocrSerial >= 0.95 && sameSpeciesRival.signals.ocrSerial < 0.5) {
      return {
        lookAlikeWarning: true,
        lookAlikeReason: `Near-identical artwork (${c1.name}: ${c1.setName} #${c1.localId} vs ${sameSpeciesRival.setName} #${sameSpeciesRival.localId}); disambiguated via OCR serial ${ocrInfo?.normalizedSerial || ''}.`,
      };
    }
    return {
      lookAlikeWarning: true,
      lookAlikeReason: `Multiple look-alike printings of ${c1.name} detected (${c1.setName} #${c1.localId} vs ${sameSpeciesRival.setName} #${sameSpeciesRival.localId}). Verify the set symbol and card number at the bottom.`,
    };
  }
  if (catalogTwin) {
    return {
      lookAlikeWarning: true,
      lookAlikeReason: `${c1.name} (${c1.setName} #${c1.localId}) has a visually close reprint/promo (${catalogTwin.setName} #${catalogTwin.localId}). Verify set symbol & card number.`,
    };
  }
  if (useDinov2 && (v2 - v1) >= la.visualTensionMargin) {
    return {
      lookAlikeWarning: true,
      lookAlikeReason: `Visual/OCR tension between ${c1.name} #${c1.localId} and ${c2.name} #${c2.localId}. Verify set symbol & card number.`,
    };
  }
  if (
    (useDinov2 && v1 >= la.visualMinHigh && (v1 - v2) <= la.visualTopMargin) ||
    (c1.score - c2.score) <= la.scoreTopMargin * 0.62
  ) {
    return {
      lookAlikeWarning: true,
      lookAlikeReason: `Top candidates are visually very close (${c1.name} #${c1.localId} vs ${c2.name} #${c2.localId}). Double-check card number & set symbol.`,
    };
  }
  return { lookAlikeWarning: false, lookAlikeReason: null };
}

function normalizeFreeRead(freeRead) {
  if (!freeRead || typeof freeRead !== 'object') return null;
  const text = String(freeRead.text || '').trim();
  if (text) {
    const parsed = parseSerialText(text);
    if (parsed && parsed.normalizedSerial) return parsed;
  }
  const nVal = freeRead.n;
  const dVal = freeRead.d;
  if (Number.isInteger(nVal) && Number.isInteger(dVal) && nVal >= 1 && dVal >= 10) {
    return {
      rawSerial: `${nVal}/${dVal}`,
      normalizedSerial: `${nVal}/${dVal}`,
      localPart: String(nVal),
      promoSetHint: null,
      setTotal: dVal,
    };
  }
  return null;
}

function hasSameSpeciesPair(cands) {
  const seen = new Set();
  for (const c of cands) {
    const b = basePokemonName(c?.name || '');
    if (!b) continue;
    if (seen.has(b)) return true;
    seen.add(b);
  }
  return false;
}

function hasNearSameSpeciesPair(cands, maxVisGap = NEAR_SPECIES_MAX_VIS_GAP) {
  if (!Array.isArray(cands) || cands.length < 2) return false;
  const b0 = basePokemonName(cands[0]?.name || '');
  if (!b0) return false;
  const visFloor = Number(cands[0]?.signals?.visual ?? 0) - maxVisGap;
  for (let i = 1; i < cands.length; i++) {
    const c = cands[i];
    if (basePokemonName(c?.name || '') !== b0) continue;
    if (Number(c?.signals?.visual ?? 0) >= visFloor) return true;
  }
  return false;
}

function buildCandidateFromCtx(idx, ctx) {
  const row = state.meta[idx];
  const visS = ctx.visualScores[idx];
  const phS = ctx.phashScores[idx];
  const colS = ctx.colorScores[idx];
  const ocrInfo = ctx.ocrInfo;
  const hasSerial = Boolean(ocrInfo.normalizedSerial);
  const nameS = ctx.hasName ? scoreOcrName(ocrInfo.cleanedName, row[1]) : 0;
  const serS = hasSerial ? scoreOcrSerial(ocrInfo, row[2], row[3], row[5]) : 0;
  const vgap = Math.max(0, ctx.maxVis - visS);
  const ocrGate = vgap <= ctx.fullGap
    ? 1.0
    : Math.max(ctx.minGate, 1.0 - (vgap - ctx.fullGap) / Math.max(1e-6, ctx.decaySpan));
  const score =
    ctx.wVis * visS +
    ctx.wPh * phS +
    ctx.wCol * colS +
    ocrGate * (ctx.wOn * nameS + ctx.wOs * serS);
  const shClamp = Math.max(0, Math.min(1, ctx.sSharp[idx]));
  const blClamp = Math.max(0, Math.min(1, ctx.sBlur[idx]));
  const spClamp = Math.max(0, Math.min(1, ctx.sSpatial[idx]));
  return {
    id: row[0],
    name: row[1],
    localId: row[2],
    setId: row[3],
    setName: row[4],
    setOfficial: row[5],
    imageBase: row[6],
    score: Math.round(score * 100000) / 100000,
    finishMask: state.finishes ? state.finishes[idx] : 0,
    signals: {
      visual: Math.round(visS * 100000) / 100000,
      sharp: Math.round(shClamp * 100000) / 100000,
      blur: Math.round(blClamp * 100000) / 100000,
      spatial: Math.round(spClamp * 100000) / 100000,
      zVisual: Math.round(ctx.zVis[idx] * 10000) / 10000,
      phash: Math.round(phS * 100000) / 100000,
      color: Math.round(colS * 100000) / 100000,
      ocrName: Math.round(nameS * 100000) / 100000,
      ocrSerial: Math.round(serS * 100000) / 100000,
    },
  };
}

function skippedMarks() {
  return {
    checked: false,
    firstEdition: false,
    editionStampScore: 0.0,
    editionStampRegion: null,
    ecardReading: null,
    ecardReverseScore: 0.0,
    ecardBottom: 0.0,
    ecardLeft: 0.0,
  };
}

/**
 * Detect classic blue Pokémon card backs using a 32x44 rim vs interior blue fraction.
 * Uses a reusable 32x44 scratch canvas with `{ willReadFrequently: true }`.
 * 100% dual-parity mirror of ml/recognizer.py `detect_card_back_heuristic()`.
 * @param {HTMLCanvasElement|HTMLImageElement|ImageBitmap} canvas
 * @returns {boolean}
 */
export function detectCardBackHeuristic(canvas) {
  if (!canvas || !canvas.width || !canvas.height) return false;
  let sc = _scratch.cardBackCanvas;
  let ctx = _scratch.cardBackCtx;
  if (!sc) {
    sc = document.createElement('canvas');
    sc.width = 32;
    sc.height = 44;
    ctx = sc.getContext('2d', { willReadFrequently: true });
    _scratch.cardBackCanvas = sc;
    _scratch.cardBackCtx = ctx;
  }
  if (!ctx) return false;
  try {
    ctx.clearRect(0, 0, 32, 44);
    ctx.drawImage(canvas, 0, 0, 32, 44);
    const data = ctx.getImageData(0, 0, 32, 44).data;
    let borderTotal = 0;
    let borderBlue = 0;
    let interiorTotal = 0;
    let interiorBlue = 0;
    for (let y = 0; y < 44; y++) {
      const isBorderY = y < 5 || y >= 39;
      for (let x = 0; x < 32; x++) {
        const off = (y * 32 + x) * 4;
        const r = data[off];
        const g = data[off + 1];
        const b = data[off + 2];
        const isBlue = b > 95 && b > r * 1.45 && b > g * 1.15;
        if (isBorderY || x < 4 || x >= 28) {
          borderTotal++;
          if (isBlue) borderBlue++;
        } else {
          interiorTotal++;
          if (isBlue) interiorBlue++;
        }
      }
    }
    const borderBlueFrac = borderTotal > 0 ? borderBlue / borderTotal : 0;
    const interiorBlueFrac = interiorTotal > 0 ? interiorBlue / interiorTotal : 0;
    return Boolean(borderBlueFrac >= 0.48 && interiorBlueFrac >= 0.28);
  } catch (_) {
    return false;
  }
}

/**
 * 3-tier card confidence verdict (`not_a_card` / `best_guess` / `confident`).
 * 100% dual-parity mirror of ml/recognizer.py `classify_card_verdict()`.
 * @param {object} scanResult
 * @param {{ useDinov2?: boolean, isCardBack?: boolean }} [options]
 * @returns {{ status: string, label: string, reason: string|null, rawCos: number, zVisual: number, isCardBack: boolean }}
 */
export function classifyCardVerdict(scanResult, { useDinov2 = true, isCardBack = false } = {}) {
  const candidates = Array.isArray(scanResult?.candidates) ? scanResult.candidates : [];
  const c0 = candidates[0];
  if (!c0) {
    return {
      status: 'not_a_card',
      label: 'Not a Pokémon Card',
      reason: 'No Pokémon card detected — center the full front of a card inside the frame.',
      rawCos: 0,
      zVisual: 0,
      isCardBack: false,
    };
  }
  const sig0 = c0?.signals || {};
  const rawCosRaw = Math.max(Number(sig0.sharp || 0), Number(sig0.blur || 0));
  const z0 = Number(sig0.zVisual || 0);
  const sp0 = Number(sig0.spatial || 0);
  const score0 = Number(c0?.score || 0);
  const ocrStrong =
    Number(sig0.ocrSerial || 0) >= 0.75 ||
    Number(sig0.crnnFree || 0) >= 0.75 ||
    Number(sig0.ocrName || 0) >= 0.75;
  const isBlurry = Boolean(scanResult?.quality?.isBlurry);
  const rawCos = Math.round(rawCosRaw * 10000) / 10000;
  const zVisual = Math.round(z0 * 100) / 100;

  const isNotACard = useDinov2
    ? (!ocrStrong && (
        rawCosRaw < 0.33 ||
        (rawCosRaw < 0.38 && z0 < 4.90 && sp0 < 0.25) ||
        (Boolean(isCardBack) && rawCosRaw < 0.48)
      ))
    : (!ocrStrong && score0 < 0.45);

  if (isNotACard) {
    return {
      status: 'not_a_card',
      label: isCardBack ? 'Card Back Detected' : 'Not a Pokémon Card',
      reason: isCardBack
        ? 'Looks like the back of a Pokémon card — flip it over to scan the front.'
        : 'No Pokémon card detected — center the full front of a card inside the frame.',
      rawCos,
      zVisual,
      isCardBack: Boolean(isCardBack),
    };
  }

  const isBestGuess = useDinov2
    ? (
        rawCosRaw < 0.48 ||
        z0 < 5.10 ||
        (!ocrStrong && score0 < 0.76) ||
        (isBlurry && rawCosRaw < 0.56 && !ocrStrong)
      )
    : (!ocrStrong && score0 < 0.65);

  if (isBestGuess) {
    return {
      status: 'best_guess',
      label: 'Best Guess',
      reason: isBlurry
        ? 'Photo is blurry — verify the card below or retake from 6–8 in away.'
        : 'Close match, but not 100% sure — verify card number or pick from Top Matches.',
      rawCos,
      zVisual,
      isCardBack: false,
    };
  }

  return {
    status: 'confident',
    label: ocrStrong ? 'Verified Match' : 'Confident Match',
    reason: null,
    rawCos,
    zVisual,
    isCardBack: false,
  };
}

/**
 * Identifies a single straightened card crop (canonical ~245x342 canvas).
 * V4: altCrops quad rescue + smart-gated CRNN collector number reader + 2-mode verifier + vintage marks.
 * @param {HTMLCanvasElement|HTMLImageElement|ImageBitmap} cropCanvas
 * @param {{
 *   topK?: number,
 *   useOcr?: boolean,
 *   forcePhashOnly?: boolean,
 *   allow180Flip?: boolean,
 *   allow90Flip?: boolean,
 *   useVerifier?: boolean,
 *   verifierOptions?: object,
 *   useNumberReader?: boolean,
 *   useMarks?: boolean,
 *   includePocket?: boolean,
 *   qualityMetrics?: object|null,
 *   ringCrop?: HTMLCanvasElement|null,
 *   altCrops?: Array<HTMLCanvasElement>|null
 * }} [options]
 */
export async function identifyCard(cropCanvas, options = {}) {
  if (!state.indexLoaded) {
    await initScanner();
  }
  const canvas = sourceToCanvas(cropCanvas);
  const topK = options.topK ?? FUSION_CONFIG.retrieval.defaultTopK;
  const useOcr = options.useOcr !== false;
  const forcePhashOnly = Boolean(options.forcePhashOnly);
  const allow180Flip = options.allow180Flip !== false;
  const allow90Flip = options.allow90Flip !== false;
  const useVerifier = options.useVerifier !== false;
  const useNumberReader = options.useNumberReader !== false;
  const useMarks = options.useMarks !== false;
  const useFoil = options.useFoil !== false;
  const useFastPath = options.fastPath !== false;
  const excludePocket = options.includePocket !== undefined
    ? !options.includePocket
    : Boolean(FUSION_CONFIG.excludePocketByDefault);
  const v2 = FUSION_CONFIG.v2;
  const nrCfg = FUSION_CONFIG.numberReader || {};
  const verCfg = FUSION_CONFIG.verifier || {};
  const useDinov2 = (state.modelReady || isDinov3Ready()) && !forcePhashOnly;
  const qualityMetrics = options.qualityMetrics || null;

  const nrMaxCands = Math.max(2, Math.round(nrCfg.maxCandidates ?? 8));
  const saPoolSize = Math.max(2, Math.round(verCfg.sameArtworkPoolSize ?? 6));
  const internalK = Math.max(topK, nrMaxCands, saPoolSize, 12);

  let winningCanvas = canvas;
  let res = await rankSingleOrientation(canvas, {
    topK: internalK,
    useOcr,
    forcePhashOnly,
    excludePocket,
    qualityMetrics,
    returnContext: true,
    fastPath: useFastPath,
  });
  let bestZ0180 = res.candidates.length > 0 ? Number(res.candidates[0].signals.zVisual ?? 0) : 0;
  const primSig0 = res.candidates.length > 0 ? (res.candidates[0].signals || {}) : {};
  const primRawCos = Math.max(Number(primSig0.sharp || 0), Number(primSig0.blur || 0));
  const primOcrStrong =
    Number(primSig0.ocrSerial || 0) >= 0.75 ||
    Number(primSig0.crnnFree || 0) >= 0.75 ||
    Number(primSig0.ocrName || 0) >= 0.75;
  const earlyNonCardSkip = useDinov2 && res.candidates.length > 0 && primRawCos < 0.26 && !primOcrStrong;

  // Optional _ringCrop fallback view check when quad was blurry or borderline
  const altRing = options.ringCrop || cropCanvas?._ringCrop || canvas._ringCrop || null;
  if (!earlyNonCardSkip && altRing && useDinov2 && res.candidates.length > 0) {
    const sig0 = res.candidates[0].signals;
    const sh0 = Number(res.quality?.sharpnessScore ?? 100);
    if (sh0 < v2.ringCropTriggerSharpnessBelow || sig0.visual < v2.ringCropTriggerVisBelow) {
      const ringCanvas = sourceToCanvas(altRing);
      if (altRing._ocrCanvas && !ringCanvas._ocrCanvas) ringCanvas._ocrCanvas = altRing._ocrCanvas;
      const resRing = await rankSingleOrientation(ringCanvas, {
        topK: internalK,
        useOcr,
        forcePhashOnly,
        excludePocket,
        returnContext: true,
        fastPath: useFastPath,
      });
      if (resRing.candidates.length > 0) {
        const r0 = resRing.candidates[0];
        const o0 = res.candidates[0];
        const zRing = Number(r0.signals.zVisual ?? 0);
        const zOrig = Number(o0.signals.zVisual ?? 0);
        const ringUnlockedOcr =
          r0.signals.ocrSerial >= 0.75 &&
          o0.signals.ocrSerial < 0.5 &&
          zRing >= zOrig - 0.15;
        if (zRing >= zOrig + v2.ringCropWinMargin || ringUnlockedOcr) {
          mergeTimings(res, resRing);
          releaseRankCtx(res._ctx);
          res = resRing;
          winningCanvas = ringCanvas;
          if (zRing > bestZ0180) bestZ0180 = zRing;
        } else {
          mergeTimings(resRing, res);
          releaseRankCtx(resRing._ctx);
        }
      } else {
        releaseRankCtx(resRing._ctx);
      }
    }
  }

  // V4 altCrops Quad Rescue (center-card 0.80 & full-card 0.04) on non-ring low-conf/coarse/tiny/fallback
  const quadRescueMeta = { tried: false, swapped: false, source: null };
  const alts = options.altCrops || cropCanvas?._altCrops || canvas._altCrops || null;
  if (!earlyNonCardSkip && Array.isArray(alts) && alts.length > 0 && useDinov2 && res.candidates.length > 0) {
    const sig0 = res.candidates[0].signals;
    const primZ = Number(sig0.zVisual ?? 0);
    const primVis = Number(sig0.visual ?? 0);
    const altTrigZ = Number(v2.altCropTriggerZBelow ?? 4.8);
    const altTrigVis = Number(v2.altCropTriggerVisBelow ?? 0.72);
    if ((primZ < altTrigZ || primVis < altTrigVis) && Number(sig0.ocrSerial ?? 0) === 0) {
      quadRescueMeta.tried = true;
      const altWinMargin = Number(v2.altCropWinMarginZ ?? 99.0);
      const altWinMinZ = Number(v2.altCropWinMinZ ?? 5.2);
      const altUnlockNameMin = Number(v2.altCropUnlockOcrNameMin ?? 0.55);
      const altUnlockNameMaxOrig = Number(v2.altCropUnlockOcrNameMaxOrig ?? 0.25);
      const altUnlockNameZDrop = Number(v2.altCropUnlockOcrMaxZDrop ?? 1.35);
      const altUnlockMinZ = Number(v2.altCropUnlockMinZ ?? 3.5);
      const orig0 = res.candidates[0];
      let bestAltRes = null;
      let bestAltCanvas = null;
      let bestAltSrc = null;
      let bestAltPrio = -1;
      let bestAltZ = -Infinity;

      for (const altItem of alts) {
        if (!altItem) continue;
        const altCanvas = sourceToCanvas(altItem);
        if (altItem._ocrCanvas && !altCanvas._ocrCanvas) altCanvas._ocrCanvas = altItem._ocrCanvas;
        const altSrcTag = String(altItem._altSource || altItem.altSource || 'alt');
        const resAlt = await rankSingleOrientation(altCanvas, {
          topK: internalK,
          useOcr,
          forcePhashOnly,
          excludePocket,
          returnContext: true,
          fastPath: useFastPath,
        });
        mergeTimings(resAlt, res);
        if (resAlt.candidates.length === 0) {
          releaseRankCtx(resAlt._ctx);
          continue;
        }
        const a0 = resAlt.candidates[0];
        const zAlt = Number(a0.signals.zVisual ?? 0);
        if (zAlt > bestZ0180) bestZ0180 = zAlt;

        const altUnlockedSer =
          Number(a0.signals.ocrSerial ?? 0) >= 0.75 &&
          Number(orig0.signals.ocrSerial ?? 0) < 0.50 &&
          zAlt >= primZ - 0.15;
        const altUnlockedName =
          altUnlockNameMin > 0 &&
          Number(a0.signals.ocrName ?? 0) >= altUnlockNameMin &&
          Number(orig0.signals.ocrName ?? 0) < altUnlockNameMaxOrig &&
          zAlt >= altUnlockMinZ &&
          zAlt >= primZ - altUnlockNameZDrop;
        const altWinsZ = zAlt >= primZ + altWinMargin && zAlt >= altWinMinZ;
        if (altWinsZ || altUnlockedSer || altUnlockedName) {
          const prio = altUnlockedSer ? 3 : (altWinsZ ? 2 : 1);
          if (prio > bestAltPrio || (prio === bestAltPrio && zAlt > bestAltZ)) {
            if (bestAltRes) releaseRankCtx(bestAltRes._ctx);
            bestAltPrio = prio;
            bestAltZ = zAlt;
            bestAltRes = resAlt;
            bestAltCanvas = altCanvas;
            bestAltSrc = altSrcTag;
          } else {
            releaseRankCtx(resAlt._ctx);
          }
        } else {
          releaseRankCtx(resAlt._ctx);
        }
      }
      if (bestAltRes && bestAltCanvas) {
        bestAltRes.timingsMs = { ...res.timingsMs };
        releaseRankCtx(res._ctx);
        res = bestAltRes;
        winningCanvas = bestAltCanvas;
        quadRescueMeta.swapped = true;
        quadRescueMeta.source = bestAltSrc;
      } else if (bestAltRes) {
        releaseRankCtx(bestAltRes._ctx);
      }
    }
  }

  // Automatic 180-degree flip check using apples-to-apples orientation scoring (0.80*visual + 0.20*phash)
  if (!earlyNonCardSkip && allow180Flip && useDinov2 && res.candidates.length > 0) {
    const sig0 = res.candidates[0].signals;
    const scoreGap = res.candidates.length >= 2 ? (res.candidates[0].score - res.candidates[1].score) : 1.0;
    const origInvCue = hasUpsideDownCue(res.ocr.rawSerial) && !res.ocr.rawName;
    const lowConfNoOcr =
      sig0.visual < FUSION_CONFIG.retrieval.try180FlipBelowVisual &&
      sig0.phash < FUSION_CONFIG.retrieval.try180FlipBelowPhash &&
      sig0.ocrSerial < 0.5 &&
      sig0.ocrName < 0.70;
    const symTieNoOcr =
      scoreGap <= FUSION_CONFIG.retrieval.try180FlipTieMargin &&
      sig0.ocrSerial === 0 &&
      Number(sig0.zVisual ?? 0) < (FUSION_CONFIG.retrieval.try180FlipTieMaxZ ?? 5.2);

    if (origInvCue || lowConfNoOcr || symTieNoOcr) {
      const flipped = rotateCanvas180(winningCanvas);
      const resFlip = await rankSingleOrientation(flipped, {
        topK: internalK,
        useOcr,
        forcePhashOnly,
        excludePocket,
        returnContext: true,
        fastPath: useFastPath,
      });
      if (resFlip.candidates.length > 0) {
        const f0 = resFlip.candidates[0];
        const orig0 = res.candidates[0];
        const zFlip = Number(f0.signals.zVisual ?? 0);
        if (zFlip > bestZ0180) bestZ0180 = zFlip;
        const flipInvCue = hasUpsideDownCue(resFlip.ocr.rawSerial) && !resFlip.ocr.rawName;
        const orientOrig = 0.80 * orig0.signals.visual + 0.20 * orig0.signals.phash;
        const orientFlip = 0.80 * f0.signals.visual + 0.20 * f0.signals.phash;
        const unlockedOcr =
          ((f0.signals.ocrSerial >= 0.75 && orig0.signals.ocrSerial < 0.5) ||
            (f0.signals.ocrName >= 0.80 && orig0.signals.ocrName < 0.5)) &&
          f0.signals.visual >= orig0.signals.visual - 0.02;
        const uprightOcrGuard =
          (orig0.signals.ocrName >= 0.50 && f0.signals.ocrName < 0.30) ||
          (orig0.signals.ocrSerial >= 0.50 && f0.signals.ocrSerial < 0.30);
        const strongOrientWin =
          orientFlip >= orientOrig + FUSION_CONFIG.retrieval.flipOrientGainMin &&
          !(flipInvCue && !origInvCue) &&
          !uprightOcrGuard;

        if (strongOrientWin || (unlockedOcr && !flipInvCue)) {
          mergeTimings(res, resFlip);
          releaseRankCtx(res._ctx);
          res = resFlip;
          winningCanvas = flipped;
        } else {
          mergeTimings(resFlip, res);
          releaseRankCtx(resFlip._ctx);
          if (flipped && flipped !== winningCanvas) {
            flipped.width = 0;
            flipped.height = 0;
          }
        }
      } else {
        releaseRankCtx(resFlip._ctx);
        if (flipped && flipped !== winningCanvas) {
          flipped.width = 0;
          flipped.height = 0;
        }
      }
    }
  }

  // Selective 90/270 orientation rescue (only when low-confidence AND no OCR name/serial)
  if (!earlyNonCardSkip && allow90Flip && useDinov2 && res.candidates.length > 0) {
    const sig0 = res.candidates[0].signals;
    const retCfg = FUSION_CONFIG.retrieval;
    const maxZ90 = retCfg.try90FlipMaxZ ?? 4.2;
    const maxOcrName90 = retCfg.try90FlipMaxOcrName ?? 0.35;
    const winMargin90 = retCfg.try90FlipWinMarginZ ?? 0.80;
    if (bestZ0180 < maxZ90 && sig0.ocrSerial === 0 && sig0.ocrName < maxOcrName90) {
      let bestSideRes = null;
      let bestSideCanvas = null;
      let bestSideZ = -Infinity;
      for (const deg of [90, 270]) {
        const rotCanvas = rotateCanvas90(winningCanvas, deg);
        const resRot = await rankSingleOrientation(rotCanvas, {
          topK: internalK,
          useOcr,
          forcePhashOnly,
          excludePocket,
          returnContext: true,
          fastPath: useFastPath,
        });
        mergeTimings(resRot, res);
        if (resRot.candidates.length > 0) {
          const zR = Number(resRot.candidates[0].signals.zVisual ?? 0);
          if (zR > bestSideZ) {
            if (bestSideRes) releaseRankCtx(bestSideRes._ctx);
            if (bestSideCanvas && bestSideCanvas !== winningCanvas) {
              bestSideCanvas.width = 0;
              bestSideCanvas.height = 0;
            }
            bestSideZ = zR;
            bestSideRes = resRot;
            bestSideCanvas = rotCanvas;
          } else {
            releaseRankCtx(resRot._ctx);
            if (rotCanvas && rotCanvas !== winningCanvas) {
              rotCanvas.width = 0;
              rotCanvas.height = 0;
            }
          }
        } else {
          releaseRankCtx(resRot._ctx);
          if (rotCanvas && rotCanvas !== winningCanvas) {
            rotCanvas.width = 0;
            rotCanvas.height = 0;
          }
        }
      }
      if (bestSideRes && bestSideCanvas && bestSideZ >= bestZ0180 + winMargin90) {
        bestSideRes.timingsMs = { ...res.timingsMs };
        releaseRankCtx(res._ctx);
        res = bestSideRes;
        winningCanvas = bestSideCanvas;
      } else if (bestSideRes) {
        releaseRankCtx(bestSideRes._ctx);
        if (bestSideCanvas && bestSideCanvas !== winningCanvas) {
          bestSideCanvas.width = 0;
          bestSideCanvas.height = 0;
        }
      }
    }
  }

  const rankCtx = res._ctx || null;
  delete res._ctx;

  try {

  // V4 Smart-Gated Neural Collector Number CRNN (CardCorpus INT8 ONNX WASM)
  const nrEnabled = Boolean(nrCfg.enabled ?? true) && useNumberReader;
  const nrGrid = String(nrCfg.grid || 'balanced');
  const nrTrigGap = Number(nrCfg.triggerScoreGap ?? 0.12);
  const nrTrigVis = Number(nrCfg.triggerVisualBelow ?? 0.80);
  const nrVotesGate = Math.round(nrCfg.votesGate ?? 5);
  const nrNumfitGate = Number(nrCfg.numfitGate ?? -6.5);
  const nrNumfitScale = Math.max(1e-4, Number(nrCfg.numfitScale ?? 5.0));
  const nrAbstainVotes = Math.round(nrCfg.abstainVotes ?? 10);
  const nrAbstainMargin = Number(nrCfg.abstainMargin ?? 0.8);
  const nrAbstainTop1Gap = Number(nrCfg.abstainTop1Gap ?? 2.5);
  const nrFitSameSpecies = Boolean(nrCfg.fitSameSpeciesOnly ?? true);
  const nrFitVisGap = Number(nrCfg.fitVisualGap ?? 0.06);
  const nrFitVisGapReprint = Number(nrCfg.fitVisualGapReprint ?? nrFitVisGap);
  const nrFitWeight = Number(nrCfg.fitWeight ?? 0.12);
  const nrFreeWeight = Number(nrCfg.freeWeight ?? 0.18);
  const nrFreeVisGap = Number(nrCfg.freeVisualGap ?? 0.22);

  const nrMeta = {
    ran: false,
    grid: nrGrid,
    freeRead: null,
    appliedFit: false,
    appliedFree: false,
    bestLl: null,
    margin: null,
    reusedCompactStrips: 0,
  };

  // Early non-card reject: skip CRNN, Verifier, Foil Tie-Breaker, and Marks cleanly
  const preVerdict = classifyCardVerdict(res, {
    useDinov2,
    isCardBack: detectCardBackHeuristic(winningCanvas),
  });
  if (preVerdict.status === 'not_a_card') {
    res.candidates = (res.candidates || []).slice(0, Math.max(1, topK));
    res.numberReader = nrMeta;
    res.fastPath = {
      enabled: useFastPath,
      skippedOcr: Boolean(res.fastPathVisualSkip),
      nonCardSkip: true,
      nrGrid: null,
    };
    res.quadRescue = quadRescueMeta;
    res.verifier = { ran: false, mode: null, weight: 0.0, countOk: 0 };
    res.foil = { ran: false, applied: false, predictedFinish: 'uncertain', confidence: 0.0 };
    res.marks = skippedMarks();
    res.relatedSiblings = [];
    res.cardVerdict = preVerdict;
    return res;
  }
  let cands = res.candidates || [];
  if (nrEnabled && useOcr && useDinov2 && cands.length >= 2) {
    const c0 = cands[0];
    const c1 = cands[1];
    const vis0 = Number(c0.signals.visual ?? 0);
    const clearOcrTop =
      Number(c0.signals.ocrSerial ?? 0) >= 0.95 &&
      Number(c1.signals.ocrSerial ?? 0) < 0.50;
    let nrTargets = cands.slice(0, nrMaxCands);
    const sameSpeciesTrigger = useFastPath
      ? hasNearSameSpeciesPair(nrTargets)
      : hasSameSpeciesPair(nrTargets);
    const shouldRunNr = (useFastPath && res.fastPathVisualSkip)
      ? false
      : (!clearOcrTop && (
        Boolean(res.lookAlikeWarning) ||
        (c0.score - c1.score) <= nrTrigGap ||
        vis0 < nrTrigVis ||
        sameSpeciesTrigger
      ));
    if (shouldRunNr && !isNumberReaderReady()) {
      await initNumberReader().catch(() => false);
    }
    if (shouldRunNr && isNumberReaderReady()) {
      const tNr0 = performance.now();
      let nrRes = { ok: false, freeRead: null, fit: {} };
      if (useFastPath && nrGrid === 'balanced') {
        try {
          nrRes = await readCardNumberAndFit(winningCanvas, nrTargets, { grid: 'compact' });
        } catch (_) {
          nrRes = { ok: false, freeRead: null, fit: {} };
        }
        const topBaseCompact = basePokemonName(c0?.name || '');
        let compactFreeHit = false;
        if (nrRes?.ok && nrRes.freeRead && Number(nrRes.freeRead.votes ?? 0) >= nrVotesGate) {
          const ocrFreeCompact = normalizeFreeRead(nrRes.freeRead);
          if (ocrFreeCompact && ocrFreeCompact.normalizedSerial) {
            for (const c of nrTargets) {
              if (!c) continue;
              if (topBaseCompact && basePokemonName(c.name || '') !== topBaseCompact) continue;
              if (Number(scoreOcrSerial(ocrFreeCompact, c.localId, c.setId, c.setOfficial)) >= 0.78) {
                compactFreeHit = true;
                break;
              }
            }
          }
        }
        let compactFitDecisive = false;
        if (nrRes?.ok && nrRes.fit && typeof nrRes.fit === 'object') {
          const compactLls = [];
          for (const c of nrTargets) {
            if (!c || !(c.id in nrRes.fit)) continue;
            if (nrFitSameSpecies && topBaseCompact && basePokemonName(c.name || '') !== topBaseCompact) continue;
            const rawLl = nrRes.fit[c.id];
            if (rawLl === null || rawLl === undefined || rawLl === '') continue;
            const llVal = Number(rawLl);
            if (Number.isFinite(llVal)) compactLls.push(llVal);
          }
          if (compactLls.length >= 2) {
            compactLls.sort((a, b) => b - a);
            compactFitDecisive =
              compactLls[0] >= nrNumfitGate &&
              (compactLls[0] - compactLls[1]) >= COMPACT_CRNN_DECISIVE_MARGIN;
          }
        }
        if (compactFreeHit || compactFitDecisive) {
          nrMeta.grid = 'compact';
        } else {
          try {
            nrRes = await readCardNumberAndFit(winningCanvas, nrTargets, { grid: nrGrid });
          } catch (_) {
            nrRes = { ok: false, freeRead: null, fit: {} };
          }
          nrMeta.grid = nrGrid;
        }
      } else {
        try {
          nrRes = await readCardNumberAndFit(winningCanvas, nrTargets, { grid: nrGrid });
        } catch (_) {
          nrRes = { ok: false, freeRead: null, fit: {} };
        }
      }
      const nrMs = performance.now() - tNr0;
      res.timingsMs.numberReader = Math.round(nrMs * 100) / 100;
      res.timingsMs.total = Math.round(((res.timingsMs.total || 0) + nrMs) * 100) / 100;

      if (nrRes && nrRes.ok) {
        const oldTop1Id = c0.id;
        const freeRead = nrRes.freeRead || null;
        const fitMap = nrRes.fit || {};
        nrMeta.ran = true;
        nrMeta.freeRead = freeRead;
        nrMeta.reusedCompactStrips = Number(nrRes.reusedCompactStrips || 0);
        const votes = freeRead ? Number(freeRead.votes ?? 0) : 0;

        // Free-read shortlist rescue + crnnFree boost (guarded by votesGate & freeVisualGap)
        if (nrFreeWeight > 0 && votes >= nrVotesGate) {
          const ocrFree = normalizeFreeRead(freeRead);
          if (ocrFree && ocrFree.normalizedSerial) {
            const maxVis = rankCtx ? Number(rankCtx.maxVis) : vis0;
            const freeFloor = maxVis - nrFreeVisGap;
            if (rankCtx) {
              const presentIds = new Set(cands.map((c) => c.id));
              for (const ridx of getOcrRescueIndices(ocrFree, excludePocket)) {
                const rcid = state.meta[ridx][0];
                if (presentIds.has(rcid)) continue;
                if (rankCtx.visualScores[ridx] >= freeFloor) {
                  cands.push(buildCandidateFromCtx(ridx, rankCtx));
                  presentIds.add(rcid);
                }
              }
            }
            let freeHitAny = false;
            for (const c of cands) {
              if (Number(c.signals.visual ?? 0) < freeFloor) continue;
              const fSc = Number(scoreOcrSerial(ocrFree, c.localId, c.setId, c.setOfficial));
              if (fSc > 0) {
                c.signals.crnnFree = Math.round(fSc * 100000) / 100000;
                c.score = Math.round(((1.0 - nrFreeWeight) * c.score + nrFreeWeight * fSc) * 100000) / 100000;
                freeHitAny = true;
              } else {
                c.signals.crnnFree = 0.0;
                c.score = Math.round(((1.0 - nrFreeWeight) * c.score) * 100000) / 100000;
              }
            }
            if (freeHitAny) {
              nrMeta.appliedFree = true;
              cands.sort((a, b) => b.score - a.score);
              nrTargets = cands.slice(0, nrMaxCands);
            } else {
              const invFree = 1.0 / Math.max(1e-6, 1.0 - nrFreeWeight);
              for (const c of cands) {
                if ('crnnFree' in c.signals) {
                  c.score = Math.round((c.score * invFree) * 100000) / 100000;
                  delete c.signals.crnnFree;
                }
              }
            }
          }
        }

        // Constrained CTC fit() fusion (strictly same-species + visual-gated + abstain-guarded)
        if (nrFitWeight > 0 && Object.keys(fitMap).length >= 2) {
          const topC = cands[0];
          const topBase = basePokemonName(topC?.name || '');
          const topVis = Number(topC.signals.visual ?? 0);
          let fitSlots = [];
          for (let si = 0; si < nrTargets.length; si++) {
            const c = nrTargets[si];
            const rawLl = fitMap[c.id];
            if (!(c.id in fitMap) || rawLl === null || rawLl === undefined || rawLl === '' || !Number.isFinite(Number(rawLl))) continue;
            if (nrFitSameSpecies && (!topBase || basePokemonName(c.name || '') !== topBase)) continue;
            if (si > 0 && (topVis - Number(c.signals.visual ?? 0)) > nrFitVisGap) continue;
            fitSlots.push([si, c]);
          }
          if (nrFitVisGapReprint > nrFitVisGap && topBase && votes >= Math.max(5, nrVotesGate)) {
            const widerSlots = [];
            for (let si = 0; si < nrTargets.length; si++) {
              const c = nrTargets[si];
              const rawLl = fitMap[c.id];
              if (!(c.id in fitMap) || rawLl === null || rawLl === undefined || rawLl === '' || !Number.isFinite(Number(rawLl))) continue;
              if (basePokemonName(c.name || '') !== topBase) continue;
              if (si > 0 && (topVis - Number(c.signals.visual ?? 0)) > nrFitVisGapReprint) continue;
              widerSlots.push([si, c]);
            }
            if (widerSlots.length >= 2 && widerSlots[0][0] === 0 && widerSlots.length > fitSlots.length) {
              const widerVals = widerSlots.map(([, c]) => Number(fitMap[c.id])).sort((a, b) => b - a);
              if (widerVals[0] >= nrNumfitGate && (widerVals[0] - widerVals[1]) >= 2.0) {
                fitSlots = widerSlots;
              }
            }
          }
          if (fitSlots.length >= 2 && fitSlots[0][0] === 0) {
            const fitVals = fitSlots.map(([, c]) => Number(fitMap[c.id])).sort((a, b) => b - a);
            const bestLl = fitVals[0];
            const secondLl = fitVals[1];
            const margin = bestLl - secondLl;
            const top1Ll = Number(fitMap[fitSlots[0][1].id]);
            const top1Rejected = nrAbstainTop1Gap > 0 && (bestLl - top1Ll) >= nrAbstainTop1Gap;
            nrMeta.bestLl = Math.round(bestLl * 1000) / 1000;
            nrMeta.margin = Math.round(margin * 1000) / 1000;
            const abstain = votes < nrAbstainVotes && margin < nrAbstainMargin && !top1Rejected;
            if (bestLl >= nrNumfitGate && !abstain) {
              const fitSlotIndices = fitSlots.map(([si]) => si);
              const fitCands = fitSlots.map(([, c]) => c);
              for (const c of fitCands) {
                const llI = Number(fitMap[c.id]);
                const cf = Math.exp(Math.max(-20, Math.min(0, (llI - bestLl) / nrNumfitScale)));
                c.signals.crnnFit = Math.round(cf * 100000) / 100000;
                c.score = Math.round(((1.0 - nrFitWeight) * c.score + nrFitWeight * cf) * 100000) / 100000;
              }
              fitCands.sort((a, b) => b.score - a.score);
              for (let i = 0; i < fitSlotIndices.length; i++) {
                cands[fitSlotIndices[i]] = fitCands[i];
              }
              res.candidates = cands;
              nrMeta.appliedFit = true;
            }
          }
        }

        if (nrMeta.appliedFree && !nrMeta.appliedFit) {
          res.candidates = cands;
        }
        if ((nrMeta.appliedFit || nrMeta.appliedFree) && res.candidates[0].id !== oldTop1Id) {
          const laNext = computeLookAlike(res.candidates, res.ocr || {}, useDinov2);
          if (laNext.lookAlikeWarning) {
            res.lookAlikeWarning = true;
            res.lookAlikeReason = laNext.lookAlikeReason;
          }
        }
      }
    }
  }

  res.numberReader = nrMeta;
  res.fastPath = {
    enabled: useFastPath,
    skippedOcr: Boolean(res.fastPathVisualSkip),
    nonCardSkip: false,
    nrGrid: nrMeta.ran ? nrMeta.grid : null,
  };
  res.quadRescue = quadRescueMeta;

  // Two-Mode Glare-Masked Visual Verifier (offline-safe no-op):
  //   Mode A: Same-Species Reprint (sameArtworkMode=true, 160x224, maxShift=3, runs EVEN when vis0 >= 0.78!)
  //   Mode B: General V3 Top-5 glare-masked verifier (sameArtworkMode=false, vis0 < 0.78)
  const verEnabled = Boolean(verCfg.enabled ?? true) && useVerifier;
  const verWeight = Number(verCfg.weight ?? 0.24);
  const verMaxPrints = Math.max(2, Math.round(verCfg.maxPrints ?? 5));
  const verMaxVis = Number(verCfg.maxVisualToRun ?? 0.78);
  const verGap = Number(verCfg.triggerScoreGap ?? 0.10);
  const verVisBelow = Number(verCfg.triggerVisualBelow ?? 0.72);
  const verClearOcr1 = Number(verCfg.clearOcrSerialTop1 ?? 0.95);
  const verClearOcr2 = Number(verCfg.clearOcrSerialTop2Below ?? 0.50);
  const verMinOk = Math.max(2, Math.round(verCfg.minOkCandidates ?? 2));

  const saEnabled = Boolean(verCfg.sameArtworkEnabled ?? true);
  const saMinSibs = Math.max(2, Math.round(verCfg.sameArtworkMinSiblings ?? 2));
  const saMaxPrints = Math.max(2, Math.round(verCfg.sameArtworkMaxPrints ?? 5));
  const saScoreGap = Number(verCfg.sameArtworkScoreGap ?? 0.05);
  const saVisGap = Number(verCfg.sameArtworkVisualGap ?? 0.06);
  const saMinMargin = Number(verCfg.sameArtworkMinMargin ?? 0.12);
  const saFallbackGen = Boolean(verCfg.sameArtworkFallbackGeneral ?? true);
  const saCrnnSep = Number(verCfg.sameArtworkCrnnFitSep ?? 0.35);
  const saWeight = Number(verCfg.sameArtworkWeight ?? 0.24);

  let verifierMeta = { ran: false, mode: null, weight: 0.0, countOk: 0 };
  cands = res.candidates || [];
  if (verEnabled && useDinov2 && cands.length >= 2) {
    let c0 = cands[0];
    let c1 = cands[1];
    let vis0 = Number(c0.signals.visual ?? 0);
    const base0 = basePokemonName(c0.name || '');
    const winVerQuery = ensureCanonicalCanvas(winningCanvas);
    if (winningCanvas._ocrCanvas && !winVerQuery._ocrCanvas) {
      winVerQuery._ocrCanvas = winningCanvas._ocrCanvas;
    }
    const rawVerQuery = winningCanvas._rawCanvas || winVerQuery;

    const siblingSlots = [];
    if (saEnabled && base0 && saWeight > 0) {
      for (let slotI = 0; slotI < Math.min(saPoolSize, cands.length); slotI++) {
        const cand = cands[slotI];
        if (basePokemonName(cand.name || '') !== base0) continue;
        const sDiff = c0.score - cand.score;
        const vDiff = vis0 - Number(cand.signals.visual ?? 0);
        if (slotI === 0 || sDiff <= saScoreGap || vDiff <= saVisGap) {
          siblingSlots.push([slotI, cand]);
        }
      }
    }

    const hasClassicReprint = siblingSlots.some(
      ([, cand]) => CLASSIC_REPRINT_SETS.has(String(cand.setId || '').toLowerCase())
    );
    let saClearOcr = false;
    let saClearCrnn = false;
    if (siblingSlots.length >= saMinSibs && !hasClassicReprint) {
      const s0 = siblingSlots[0][1];
      const s1 = siblingSlots[1][1];
      saClearOcr =
        (Number(s0.signals.ocrSerial ?? 0) >= verClearOcr1 && Number(s1.signals.ocrSerial ?? 0) < verClearOcr2) ||
        (Number(s0.signals.crnnFree ?? 0) >= 0.95 && Number(s1.signals.crnnFree ?? 0) < 0.50);
      saClearCrnn = Boolean(
        nrMeta.appliedFit &&
        (Number(s0.signals.crnnFit ?? 0) - Number(s1.signals.crnnFit ?? 0)) >= saCrnnSep
      );
    }

    const runSameArt = saEnabled && siblingSlots.length >= saMinSibs && saWeight > 0 && !saClearOcr && !saClearCrnn;
    let appliedSameArt = false;
    if (runSameArt) {
      const tVer0 = performance.now();
      const activeSlots = siblingSlots.slice(0, saMaxPrints);
      const slotIndices = activeSlots.map(([si]) => si);
      const verTargets = activeSlots.map(([, c]) => c);
      let verResults = [];
      try {
        const userVerOpts = options.verifierOptions || {};
        verResults = await verifyCandidates(winVerQuery, verTargets, {
          ...userVerOpts,
          rawQueryCanvas: userVerOpts.rawQueryCanvas ?? rawVerQuery,
          config: { ...(userVerOpts.config || {}), maxPrints: saMaxPrints, sameArtworkMode: true },
        });
      } catch (_) {
        verResults = [];
      }
      const verMs = performance.now() - tVer0;
      res.timingsMs.verify = Math.round(((res.timingsMs.verify || 0) + verMs) * 100) / 100;
      res.timingsMs.total = Math.round(((res.timingsMs.total || 0) + verMs) * 100) / 100;

      const okList = verResults.filter((v) => v && v.ok);
      const countOk = okList.length;
      verifierMeta = { ran: true, mode: 'same-artwork', weight: 0.0, countOk };
      if (countOk >= verMinOk) {
        const verById = new Map(verResults.map((v) => [v.id, v]));
        if (verById.get(verTargets[0].id)?.ok && verById.get(verTargets[1].id)?.ok) {
          const okScores = okList.map((v) => Number(v.score)).sort((a, b) => b - a);
          const verMargin = okScores[0] - okScores[1];
          verifierMeta.margin = Math.round(verMargin * 10000) / 10000;
          if (verMargin >= saMinMargin) {
            const oldTop1Id = cands[0].id;
            const meanOk = okScores.reduce((acc, s) => acc + s, 0) / countOk;
            let maxNonClassicSer = 0.0;
            let maxNonClassicFree = 0.0;
            if (hasClassicReprint) {
              for (const c of verTargets) {
                if (CLASSIC_REPRINT_SETS.has(String(c.setId || '').toLowerCase())) continue;
                const os = Number(c.signals.ocrSerial ?? 0);
                const cf = Number(c.signals.crnnFree ?? 0);
                if (os > maxNonClassicSer) maxNonClassicSer = os;
                if (cf > maxNonClassicFree) maxNonClassicFree = cf;
              }
            }
            const wOsEff = rankCtx ? Number(rankCtx.wOs ?? 0.20) : 0.20;
            for (const c of verTargets) {
              let baseSc = Number(c.score);
              if (hasClassicReprint && CLASSIC_REPRINT_SETS.has(String(c.setId || '').toLowerCase())) {
                if (maxNonClassicSer >= 0.75 && Number(c.signals.ocrSerial ?? 0) < 0.50) {
                  let og = 1.0;
                  if (rankCtx) {
                    const vg = Math.max(0, Number(rankCtx.maxVis) - Number(c.signals.visual ?? 0));
                    og = vg <= rankCtx.fullGap
                      ? 1.0
                      : Math.max(rankCtx.minGate, 1.0 - (vg - rankCtx.fullGap) / Math.max(1e-6, rankCtx.decaySpan));
                  }
                  let serComp = og * wOsEff * maxNonClassicSer;
                  if (nrMeta.appliedFree) serComp *= (1.0 - nrFreeWeight);
                  baseSc = Math.min(1.0, baseSc + serComp);
                }
                if (nrMeta.appliedFree && maxNonClassicFree >= 0.75 && Number(c.signals.crnnFree ?? 0) < 0.50) {
                  baseSc = Math.min(1.0, baseSc + nrFreeWeight * maxNonClassicFree);
                }
              }
              const vr = verById.get(c.id);
              if (vr && vr.ok) {
                const vSc = Number(vr.score);
                c.signals.verifier = Math.round(vSc * 100000) / 100000;
                c.score = Math.round(((1.0 - saWeight) * baseSc + saWeight * vSc) * 100000) / 100000;
              } else if (vr) {
                c.score = Math.round(((1.0 - saWeight) * baseSc + saWeight * meanOk) * 100000) / 100000;
              }
            }
            verTargets.sort((a, b) => b.score - a.score);
            for (let i = 0; i < slotIndices.length; i++) {
              cands[slotIndices[i]] = verTargets[i];
            }
            res.candidates = cands;
            verifierMeta.weight = saWeight;
            appliedSameArt = true;

            const newC0 = res.candidates[0];
            if (newC0.id !== oldTop1Id) {
              const wasWarned = Boolean(res.lookAlikeWarning);
              const laNext = computeLookAlike(res.candidates, res.ocr || {}, useDinov2);
              if (laNext.lookAlikeWarning) {
                res.lookAlikeWarning = true;
                res.lookAlikeReason = laNext.lookAlikeReason;
              } else if (wasWarned) {
                const newC1 = res.candidates[1];
                res.lookAlikeWarning = true;
                res.lookAlikeReason = `Close candidates refined by visual verifier (${newC0.name} ${newC0.setName} #${newC0.localId} vs ${newC1.name} ${newC1.setName} #${newC1.localId}). Verify set symbol & card number.`;
              }
            }
          }
        }
      }
    }

    c0 = res.candidates[0];
    c1 = res.candidates[1];
    vis0 = Number(c0.signals.visual ?? 0);
    const genClearOcr =
      (Number(c0.signals.ocrSerial ?? 0) >= verClearOcr1 && Number(c1.signals.ocrSerial ?? 0) < verClearOcr2) ||
      (Number(c0.signals.crnnFree ?? 0) >= 0.95 && Number(c1.signals.crnnFree ?? 0) < 0.50);
    const genClearCrnn = Boolean(
      nrMeta.appliedFit &&
      (Number(c0.signals.crnnFit ?? 0) - Number(c1.signals.crnnFit ?? 0)) >= saCrnnSep
    );
    const runGeneral = !appliedSameArt && (!runSameArt || saFallbackGen) && verWeight > 0 && !genClearOcr && !genClearCrnn && (vis0 < verMaxVis) && (
      ((c0.score - c1.score) <= verGap) ||
      Boolean(res.lookAlikeWarning) ||
      (vis0 < verVisBelow)
    );

    if (runGeneral) {
      const tVer0 = performance.now();
      const lim = Math.min(verMaxPrints, cands.length);
      const slotIndices = [];
      const verTargets = [];
      for (let si = 0; si < lim; si++) {
        slotIndices.push(si);
        verTargets.push(cands[si]);
      }
      let verResults = [];
      try {
        const userVerOpts = options.verifierOptions || {};
        verResults = await verifyCandidates(winVerQuery, verTargets, {
          ...userVerOpts,
          rawQueryCanvas: userVerOpts.rawQueryCanvas ?? rawVerQuery,
          config: { ...(userVerOpts.config || {}), maxPrints: verMaxPrints, sameArtworkMode: false },
        });
      } catch (_) {
        verResults = [];
      }
      const verMs = performance.now() - tVer0;
      res.timingsMs.verify = Math.round(((res.timingsMs.verify || 0) + verMs) * 100) / 100;
      res.timingsMs.total = Math.round(((res.timingsMs.total || 0) + verMs) * 100) / 100;

      const okList = verResults.filter((v) => v && v.ok);
      const countOk = okList.length;
      verifierMeta = { ran: true, mode: 'general', weight: 0.0, countOk };

      if (countOk >= verMinOk) {
        const verById = new Map(verResults.map((v) => [v.id, v]));
        if (verById.get(verTargets[0].id)?.ok && verById.get(verTargets[1].id)?.ok) {
          const oldTop1Id = cands[0].id;
          const meanOk = okList.reduce((acc, v) => acc + Number(v.score), 0) / countOk;
          for (const c of verTargets) {
            const vr = verById.get(c.id);
            if (vr && vr.ok) {
              const vSc = Number(vr.score);
              c.signals.verifier = Math.round(vSc * 100000) / 100000;
              c.score = Math.round(((1.0 - verWeight) * c.score + verWeight * vSc) * 100000) / 100000;
            } else if (vr) {
              c.score = Math.round(((1.0 - verWeight) * c.score + verWeight * meanOk) * 100000) / 100000;
            }
          }
          verTargets.sort((a, b) => b.score - a.score);
          for (let i = 0; i < slotIndices.length; i++) {
            cands[slotIndices[i]] = verTargets[i];
          }
          res.candidates = cands;
          verifierMeta.weight = verWeight;

          const newC0 = res.candidates[0];
          if (newC0.id !== oldTop1Id) {
            const wasWarned = Boolean(res.lookAlikeWarning);
            const laNext = computeLookAlike(res.candidates, res.ocr || {}, useDinov2);
            if (laNext.lookAlikeWarning) {
              res.lookAlikeWarning = true;
              res.lookAlikeReason = laNext.lookAlikeReason;
            } else if (wasWarned) {
              const newC1 = res.candidates[1];
              res.lookAlikeWarning = true;
              res.lookAlikeReason = `Close candidates refined by visual verifier (${newC0.name} ${newC0.setName} #${newC0.localId} vs ${newC1.name} ${newC1.setName} #${newC1.localId}). Verify set symbol & card number.`;
            }
          }
        }
      }
    }
  }

  res.verifier = verifierMeta;

  // V6 Bounded Foil/Finish Tie-Breaker (0.0 ms skip unless close same-artwork/species tie differs in NORMAL-only vs HOLOFOIL-only mask)
  const foilCfg = FUSION_CONFIG.foilTieBreaker || {};
  const foilEnabled = Boolean(foilCfg.enabled ?? true) && useFoil;
  const foilWeight = Number(foilCfg.weight ?? 0.035);
  const foilMaxCands = Math.max(2, Math.round(foilCfg.maxCandidates ?? 5));
  const foilScoreGap = Number(foilCfg.scoreGap ?? 0.035);
  const foilVisGap = Number(foilCfg.visualGap ?? 0.045);
  const foilSaCos = Number(foilCfg.sameArtworkCosine ?? 0.78);
  const foilMinConf = Number(foilCfg.minConfidence ?? 0.25);
  const foilSameSpecies = Boolean(foilCfg.sameSpeciesOnly ?? true);
  const foilClearOcr1 = Number(foilCfg.clearOcrSerialTop1 ?? 0.95);
  const foilClearOcr2 = Number(foilCfg.clearOcrSerialTop2Below ?? 0.50);
  const foilClearCrnnSep = Number(foilCfg.clearCrnnFitSep ?? 0.35);

  let foilMeta = {
    ran: false,
    applied: false,
    predictedFinish: 'uncertain',
    confidence: 0.0,
  };
  cands = res.candidates || [];
  if (foilEnabled && foilWeight > 0 && useDinov2 && cands.length >= 2) {
    const c0 = cands[0];
    const vis0 = Number(c0.signals.visual ?? 0);
    const score0 = Number(c0.score ?? 0);
    const base0 = basePokemonName(c0.name || '');
    const idx0 = state.idToIdx ? state.idToIdx.get(c0.id) : undefined;
    const foilSlots = [];
    for (let slotI = 0; slotI < Math.min(foilMaxCands, cands.length); slotI++) {
      const cand = cands[slotI];
      if (slotI === 0) {
        foilSlots.push([slotI, cand]);
        continue;
      }
      if (foilSameSpecies && (!base0 || basePokemonName(cand.name || '') !== base0)) continue;
      if ((score0 - Number(cand.score ?? 0)) > foilScoreGap || (vis0 - Number(cand.signals.visual ?? 0)) > foilVisGap) {
        continue;
      }
      if (foilSaCos > 0 && idx0 !== undefined && state.idToIdx && state.embeddings && state.embNorms) {
        const idxJ = state.idToIdx.get(cand.id);
        if (idxJ !== undefined) {
          const dim = state.dim;
          const dot = dotInt8Pair(state.embeddings, idx0 * dim, idxJ * dim, dim);
          const embCos = dot / (state.embNorms[idx0] * state.embNorms[idxJ]);
          if (embCos < foilSaCos) continue;
        }
      }
      foilSlots.push([slotI, cand]);
    }

    if (foilSlots.length >= 2) {
      const f0 = foilSlots[0][1];
      const f1 = foilSlots[1][1];
      const foilClearOcr =
        (Number(f0.signals.ocrSerial ?? 0) >= foilClearOcr1 && Number(f1.signals.ocrSerial ?? 0) < foilClearOcr2) ||
        (Number(f0.signals.crnnFree ?? 0) >= 0.95 && Number(f1.signals.crnnFree ?? 0) < 0.50);
      const foilClearCrnn = Boolean(
        nrMeta.appliedFit &&
        (Number(f0.signals.crnnFit ?? 0) - Number(f1.signals.crnnFit ?? 0)) >= foilClearCrnnSep
      );
      const hasNormalOnly = foilSlots.some(([, c]) => {
        const m = Number(c.finishMask || 0);
        return ((m & FINISH_NORMAL) !== 0) && ((m & (FINISH_HOLOFOIL | FINISH_REVERSE_HOLOFOIL | FINISH_FULL_ART_OR_ULTRA)) === 0);
      });
      const hasHoloOnly = foilSlots.some(([, c]) => {
        const m = Number(c.finishMask || 0);
        return ((m & (FINISH_HOLOFOIL | FINISH_FULL_ART_OR_ULTRA)) !== 0) && ((m & FINISH_NORMAL) === 0);
      });

      if (!foilClearOcr && !foilClearCrnn && hasNormalOnly && hasHoloOnly) {
        const rawFoilSrc = winningCanvas._rawCanvas || winningCanvas;
        const tF0 = performance.now();
        let foilRes = null;
        try {
          foilRes = classifyFoil(rawFoilSrc);
        } catch (_) {
          foilRes = null;
        }
        const foilMs = performance.now() - tF0;
        res.timingsMs.foil = Math.round(foilMs * 100) / 100;
        res.timingsMs.total = Math.round(((res.timingsMs.total || 0) + foilMs) * 100) / 100;

        if (foilRes && typeof foilRes === 'object') {
          const predF = String(foilRes.predictedFinish || 'uncertain');
          const confF = Number(foilRes.confidence || 0);
          foilMeta = {
            ran: true,
            applied: false,
            predictedFinish: predF,
            confidence: Math.round(confF * 10000) / 10000,
            isHoloLikelihood: Math.round(Number(foilRes.isHoloLikelihood || 0) * 10000) / 10000,
            isReverseLikelihood: Math.round(Number(foilRes.isReverseLikelihood || 0) * 10000) / 10000,
            goldMetallicScore: Math.round(Number(foilRes.goldMetallicScore || 0) * 10000) / 10000,
            silverMetallicScore: Math.round(Number(foilRes.silverMetallicScore || 0) * 10000) / 10000,
            glareFraction: Math.round(Number(foilRes.glareFraction || 0) * 10000) / 10000,
          };

          if (predF !== 'uncertain' && confF >= foilMinConf) {
            const compats = foilSlots.map(([, c]) => scoreFinishCompatibility(foilRes, Number(c.finishMask || 0)));
            const maxC = Math.max(...compats);
            const minC = Math.min(...compats);
            if (maxC - minC > 1e-6) {
              const oldTop1Id = cands[0].id;
              const slotIndices = foilSlots.map(([si]) => si);
              const foilCands = foilSlots.map(([, c]) => c);
              for (let i = 0; i < foilCands.length; i++) {
                const c = foilCands[i];
                const compatV = compats[i];
                c.signals.foilCompat = Math.round(compatV * 100000) / 100000;
                const newSc = Math.max(0.0, Math.min(1.0, Number(c.score) + foilWeight * compatV));
                c.score = Math.round(newSc * 100000) / 100000;
              }
              foilCands.sort((a, b) => b.score - a.score);
              for (let i = 0; i < slotIndices.length; i++) {
                cands[slotIndices[i]] = foilCands[i];
              }
              res.candidates = cands;
              foilMeta.applied = true;

              const newC0 = res.candidates[0];
              if (newC0.id !== oldTop1Id) {
                const wasWarned = Boolean(res.lookAlikeWarning);
                const laNext = computeLookAlike(res.candidates, res.ocr || {}, useDinov2);
                if (laNext.lookAlikeWarning) {
                  res.lookAlikeWarning = true;
                  res.lookAlikeReason = laNext.lookAlikeReason;
                } else if (wasWarned) {
                  const newC1 = res.candidates[1];
                  res.lookAlikeWarning = true;
                  res.lookAlikeReason = `Close finish variants refined by foil detector (${predF}: ${newC0.name} ${newC0.setName} #${newC0.localId} vs ${newC1.name} ${newC1.setName} #${newC1.localId}). Verify finish & card number.`;
                }
              }
            }
          }
        }
      }
    }
  }

  // V11 Always-on lightweight foil detection for finish pill & suggested default (never reorders candidates)
  if (!foilMeta.ran && res.candidates.length > 0) {
    const rawFoilSrc = winningCanvas._rawCanvas || winningCanvas;
    const tF0 = performance.now();
    let foilRes = null;
    try {
      foilRes = classifyFoil(rawFoilSrc);
    } catch (_) {
      foilRes = null;
    }
    const foilMs = performance.now() - tF0;
    res.timingsMs.foil = Math.round(foilMs * 100) / 100;
    res.timingsMs.total = Math.round(((res.timingsMs.total || 0) + foilMs) * 100) / 100;
    if (foilRes && typeof foilRes === 'object') {
      foilMeta = {
        ran: true,
        applied: false,
        predictedFinish: String(foilRes.predictedFinish || 'uncertain'),
        confidence: Math.round(Number(foilRes.confidence || 0) * 10000) / 10000,
        isHoloLikelihood: Math.round(Number(foilRes.isHoloLikelihood || 0) * 10000) / 10000,
        isReverseLikelihood: Math.round(Number(foilRes.isReverseLikelihood || 0) * 10000) / 10000,
        goldMetallicScore: Math.round(Number(foilRes.goldMetallicScore || 0) * 10000) / 10000,
        silverMetallicScore: Math.round(Number(foilRes.silverMetallicScore || 0) * 10000) / 10000,
        glareFraction: Math.round(Number(foilRes.glareFraction || 0) * 10000) / 10000,
      };
    }
  }

  res.foil = foilMeta;

  // Retain lightweight Top-60 shortlist (with any CRNN/verifier updates synced) before slicing to topK
  const rawShortlist = Array.isArray(res._shortlist) ? res._shortlist : [];
  const mergedShortlist = [];
  const seenSl = new Set();
  for (const c of res.candidates) {
    if (!c || !c.id || seenSl.has(c.id)) continue;
    seenSl.add(c.id);
    mergedShortlist.push({ ...c, signals: { ...(c.signals || {}) } });
  }
  for (const c of rawShortlist) {
    if (mergedShortlist.length >= 60) break;
    if (!c || !c.id || seenSl.has(c.id)) continue;
    seenSl.add(c.id);
    mergedShortlist.push({ ...c, signals: { ...(c.signals || {}) } });
  }
  res._shortlist = mergedShortlist.slice(0, 60);

  // Final slice to requested topK before marks detection
  res.candidates = res.candidates.slice(0, Math.max(1, topK));

  // Vintage Marks (0.0 ms skip on modern sets; WOTC 1st Ed & e-Card reverse strips)
  if (useMarks && res.candidates.length > 0) {
    const tM0 = performance.now();
    let marksRes;
    try {
      marksRes = detectCardMarks(winningCanvas, res.candidates[0]);
    } catch (_) {
      marksRes = skippedMarks();
    }
    const marksMs = performance.now() - tM0;
    if (marksRes && marksRes.checked) {
      res.timingsMs.marks = Math.round(marksMs * 100) / 100;
      res.timingsMs.total = Math.round(((res.timingsMs.total || 0) + marksMs) * 100) / 100;
    }
    res.marks = marksRes || skippedMarks();
  } else {
    res.marks = skippedMarks();
  }

  const topMask = res.candidates.length > 0 ? (Number(res.candidates[0].finishMask) || 0) : 0;
  res.suggestedFinish = computeSuggestedFinish(res.marks, topMask, res.foil);

  // V5 Contextual Sibling Surfacing (never alters candidates[0]; replaces weak unrelated slots 1..topK-1)
  injectContextualSiblings(res, {
    topK,
    rankCtx,
    includePocket: !excludePocket,
  });

  res.cardVerdict = classifyCardVerdict(res, { useDinov2, isCardBack: false });
  return res;
  } finally {
    releaseRankCtx(rankCtx);
  }
}

/**
 * Surface same-species / same-name / same-artwork siblings in `relatedSiblings` (Top-6)
 * and weak unrelated slots `candidates[1..topK-1]`.
 * 100% dual-parity mirror of ml/recognizer.py `CardRecognizer.inject_contextual_siblings()`.
 *
 * Invariants:
 *  - NEVER alters `candidates[0]` (Top-1) or its score/fields (only tags `matchContext: 'top'`).
 *  - NEVER reorders or displaces strong visual runners-up (`cand.visual >= c0.visual - 0.08`
 *    or `cand.score >= c0.score - 0.06`).
 *  - Replaces only weak unrelated slots (`cand.visual < c0.visual - 0.08 && cand.score < c0.score - 0.06`)
 *    with the highest-scoring contextual siblings not already present in `candidates`.
 *  - Zero duplicate IDs in `candidates`, `candidates.length <= topK`, zero extra model inference (< 1 ms).
 *
 * @param {object} scanResult
 * @param {{ topK?: number|null, rankCtx?: object|null, includePocket?: boolean }} [options]
 * @returns {object}
 */
export function injectContextualSiblings(
  scanResult,
  { topK = null, rankCtx = null, includePocket = undefined } = {},
) {
  if (!scanResult || typeof scanResult !== 'object') return scanResult;

  const origCands = Array.isArray(scanResult.candidates) ? scanResult.candidates.slice() : [];
  if (origCands.length === 0) {
    scanResult.relatedSiblings = [];
    return scanResult;
  }

  const k = (topK !== null && topK !== undefined)
    ? Math.max(1, Math.round(Number(topK) || 1))
    : Math.max(1, origCands.length);
  const excludePocket = includePocket !== undefined
    ? !includePocket
    : Boolean(FUSION_CONFIG.excludePocketByDefault);

  // Preserve Top-1 intact (only additive matchContext tag)
  const c0 = origCands[0];
  c0.matchContext = 'top';
  const c0Id = String(c0.id || '');
  const c0Name = String(c0.name || '');
  const c0Sigs = (c0.signals && typeof c0.signals === 'object') ? c0.signals : {};
  const c0Vis = Number(c0Sigs.visual ?? 0) || 0;
  const c0Score = Number(c0.score ?? 0) || 0;

  // Deduplicate initial candidates[0..k-1] while keeping c0 at index 0
  const work = [c0];
  const workSeen = new Set();
  if (c0Id) workSeen.add(c0Id);
  for (let i = 1; i < origCands.length && work.length < k; i++) {
    const cand = origCands[i];
    if (!cand || typeof cand !== 'object') continue;
    const cid = String(cand.id || '');
    if (cid && workSeen.has(cid)) continue;
    if (cid) workSeen.add(cid);
    work.push(cand);
  }

  const root0 = speciesRootName(c0Name);
  const normName0 = normalizeAlnum(c0Name);
  if (!root0) {
    for (let i = 1; i < work.length; i++) {
      work[i].matchContext = 'visual';
    }
    scanResult.candidates = work;
    scanResult.relatedSiblings = [];
    return scanResult;
  }

  // Fast lookup of already-scored candidates + _shortlist (first-seen preserves CRNN/verifier updates)
  const shortlistById = new Map();
  const slSources = [origCands, Array.isArray(scanResult._shortlist) ? scanResult._shortlist : []];
  for (const srcList of slSources) {
    for (const item of srcList) {
      if (!item || typeof item !== 'object') continue;
      const iid = String(item.id || '');
      if (iid && !shortlistById.has(iid)) {
        shortlistById.set(iid, item);
      }
    }
  }

  const idx0 = (c0Id && state.idToIdx) ? state.idToIdx.get(c0Id) : undefined;
  const twinThr = Number(FUSION_CONFIG.lookAlike?.catalogTwinCosine ?? 0.79);
  const hasEmb = Boolean(idx0 !== undefined && state.embeddings && state.embNorms);
  const forcePhash = Boolean(rankCtx && rankCtx.forcePhashOnly);
  const useCtxVis = Boolean(rankCtx && !forcePhash);
  const dim = state.dim;

  // Gather all catalog siblings sharing root0 (excluding c0 and Pocket if excludePocket)
  const rawPeers = (state.rootSpeciesLookup && state.meta)
    ? (state.rootSpeciesLookup.get(root0) || [])
    : [];
  const peerIndices = [];
  for (let p = 0; p < rawPeers.length; p++) {
    const j = rawPeers[p];
    if (j === idx0) continue;
    if (excludePocket && state.isPocket && state.isPocket[j]) continue;
    peerIndices.push(j);
  }

  const siblingEntries = [];
  const seenSib = new Set();
  if (c0Id) seenSib.add(c0Id);

  const off0 = hasEmb ? idx0 * dim : 0;
  const n0 = hasEmb ? state.embNorms[idx0] : 1.0;

  // Pass A: Catalog peers in state.rootSpeciesLookup.get(root0)
  for (let p = 0; p < peerIndices.length; p++) {
    const j = peerIndices[p];
    const row = state.meta[j];
    const cid = row[0];
    if (seenSib.has(cid)) continue;
    seenSib.add(cid);

    let embCos = 0.0;
    if (hasEmb) {
      const dot = dotInt8Pair(state.embeddings, off0, j * dim, dim);
      embCos = dot / (n0 * state.embNorms[j]);
    }

    let relation;
    if (hasEmb && embCos >= twinThr) {
      relation = 'same-artwork';
    } else if (normName0 && normalizeAlnum(row[1]) === normName0) {
      relation = 'same-name';
    } else {
      relation = 'same-species';
    }

    const existing = shortlistById.get(cid);
    let visScore;
    let candScore;
    let mask;
    let candTemplate;

    if (existing) {
      const exSigs = (existing.signals && typeof existing.signals === 'object') ? existing.signals : {};
      visScore = (typeof exSigs.visual === 'number' && Number.isFinite(exSigs.visual))
        ? exSigs.visual
        : (Number(existing.score ?? 0) || 0);
      if (useCtxVis && visScore <= 0.0) {
        visScore = Number(rankCtx.visualScores[j]);
      } else if (rankCtx && forcePhash) {
        visScore = 0.74 * Number(rankCtx.phashScores[j]) + 0.26 * Number(rankCtx.colorScores[j]);
      }
      candScore = Number(existing.score ?? 0) || 0;
      if (c0Score > 0.0 && candScore > c0Score) candScore = c0Score;
      mask = state.finishes ? state.finishes[j] : (Number(existing.finishMask) || 0);
      candTemplate = {
        ...existing,
        score: Math.round(candScore * 100000) / 100000,
        finishMask: mask,
        signals: { ...exSigs },
        matchContext: relation,
        relation,
      };
    } else if (rankCtx) {
      const built = buildCandidateFromCtx(j, rankCtx);
      visScore = useCtxVis
        ? Number(built.signals.visual)
        : (0.74 * Number(rankCtx.phashScores[j]) + 0.26 * Number(rankCtx.colorScores[j]));
      const rawSc = Number(built.score);
      candScore = c0Score > 0.0 ? Math.min(c0Score, rawSc) : rawSc;
      mask = Number(built.finishMask) || 0;
      built.score = Math.round(candScore * 100000) / 100000;
      built.matchContext = relation;
      built.relation = relation;
      candTemplate = built;
    } else {
      visScore = Math.max(0.0, Math.min(1.0, embCos * (c0Vis > 0.0 ? c0Vis : 1.0)));
      const rawSc = visScore * 0.90;
      candScore = c0Score > 0.0 ? Math.min(c0Score, rawSc) : rawSc;
      mask = state.finishes ? state.finishes[j] : 0;
      candTemplate = {
        id: row[0],
        name: row[1],
        localId: row[2],
        setId: row[3],
        setName: row[4],
        setOfficial: row[5],
        imageBase: row[6],
        score: Math.round(candScore * 100000) / 100000,
        finishMask: mask,
        signals: {
          visual: Math.round(visScore * 100000) / 100000,
          phash: 0.0,
          color: 0.0,
          ocrName: 0.0,
          ocrSerial: 0.0,
        },
        matchContext: relation,
        relation,
      };
    }

    siblingEntries.push({
      id: row[0],
      name: row[1],
      localId: row[2],
      setId: row[3],
      setName: row[4],
      setOfficial: row[5],
      imageBase: row[6],
      finishMask: mask,
      visScoreR: Math.round(visScore * 100000) / 100000,
      embCosR: Math.round(embCos * 100000) / 100000,
      candScoreR: Math.round(candScore * 100000) / 100000,
      relation,
      candidate: candTemplate,
    });
  }

  // Pass B: Non-catalog siblings already in candidates/_shortlist (supports synthetic fixtures)
  for (const [cid, ex] of shortlistById.entries()) {
    if (seenSib.has(cid)) continue;
    if (excludePocket && isPocketCard(ex.setId, ex.imageBase)) continue;
    const exName = String(ex.name || '');
    if (speciesRootName(exName) !== root0) continue;
    seenSib.add(cid);

    const exSigs = (ex.signals && typeof ex.signals === 'object') ? ex.signals : {};
    const visScore = (typeof exSigs.visual === 'number' && Number.isFinite(exSigs.visual))
      ? exSigs.visual
      : (Number(ex.score ?? 0) || 0);
    let candScore = Number(ex.score ?? 0) || 0;
    if (c0Score > 0.0 && candScore > c0Score) candScore = c0Score;
    const relation = (normName0 && normalizeAlnum(exName) === normName0) ? 'same-name' : 'same-species';
    const mask = Number(ex.finishMask) || 0;
    const candTemplate = {
      ...ex,
      score: Math.round(candScore * 100000) / 100000,
      finishMask: mask,
      signals: { ...exSigs },
      matchContext: relation,
      relation,
    };
    siblingEntries.push({
      id: cid,
      name: exName,
      localId: ex.localId || '',
      setId: ex.setId || '',
      setName: ex.setName || '',
      setOfficial: ex.setOfficial ?? null,
      imageBase: ex.imageBase || '',
      finishMask: mask,
      visScoreR: Math.round(visScore * 100000) / 100000,
      embCosR: 0.0,
      candScoreR: Math.round(candScore * 100000) / 100000,
      relation,
      candidate: candTemplate,
    });
  }

  // Deterministic sort: highest visualScore, then artwork cosine, then score, then ASCII id
  siblingEntries.sort((a, b) => {
    if (b.visScoreR !== a.visScoreR) return b.visScoreR - a.visScoreR;
    if (b.embCosR !== a.embCosR) return b.embCosR - a.embCosR;
    if (b.candScoreR !== a.candScoreR) return b.candScoreR - a.candScoreR;
    return a.id < b.id ? -1 : (a.id > b.id ? 1 : 0);
  });

  const siblingRelById = new Map();
  for (let i = 0; i < siblingEntries.length; i++) {
    siblingRelById.set(siblingEntries[i].id, siblingEntries[i].relation);
  }

  const relatedSiblings = siblingEntries.slice(0, SIBLING_MAX_RELATED).map((e) => ({
    id: e.id,
    name: e.name,
    localId: e.localId,
    number: e.localId,
    setId: e.setId,
    setCode: e.setId,
    setName: e.setName,
    set: e.setName,
    setOfficial: e.setOfficial,
    imageBase: e.imageBase,
    visualScore: e.visScoreR,
    score: e.candScoreR,
    finishMask: e.finishMask,
    relation: e.relation,
    matchContext: e.relation,
  }));

  // Tag strong slots & replace weak unrelated slots in candidates[1..k-1]
  if (k > 1) {
    const replaceableSlots = [];
    const keptIds = new Set();
    if (c0Id) keptIds.add(c0Id);

    for (let i = 1; i < work.length; i++) {
      const cand = work[i];
      const cid = String(cand.id || '');
      let sibRel = siblingRelById.get(cid) ?? null;
      if (sibRel === null && speciesRootName(cand.name || '') === root0) {
        sibRel = (normName0 && normalizeAlnum(cand.name || '') === normName0) ? 'same-name' : 'same-species';
      }
      const candSigs = (cand.signals && typeof cand.signals === 'object') ? cand.signals : {};
      const candVis = Number(candSigs.visual ?? 0) || 0;
      const candScore = Number(cand.score ?? 0) || 0;
      const isWeak =
        (c0Vis - candVis) > (SIBLING_WEAK_VISUAL_GAP + 1e-9) &&
        (c0Score - candScore) > (SIBLING_WEAK_SCORE_GAP + 1e-9);
      if (sibRel === null && isWeak) {
        replaceableSlots.push(i);
      } else {
        cand.matchContext = sibRel !== null ? sibRel : 'visual';
        if (sibRel !== null) cand.relation = sibRel;
        if (cid) keptIds.add(cid);
      }
    }

    const availableSibs = siblingEntries.filter((e) => !keptIds.has(e.id));
    let sibCursor = 0;
    for (let s = 0; s < replaceableSlots.length; s++) {
      const slotI = replaceableSlots[s];
      if (sibCursor < availableSibs.length) {
        const entry = availableSibs[sibCursor++];
        keptIds.add(entry.id);
        work[slotI] = entry.candidate;
      } else {
        work[slotI].matchContext = 'visual';
      }
    }

    while (work.length < k && sibCursor < availableSibs.length) {
      const entry = availableSibs[sibCursor++];
      if (keptIds.has(entry.id)) continue;
      keptIds.add(entry.id);
      work.push(entry.candidate);
    }
  }

  scanResult.candidates = work.slice(0, k);
  scanResult.relatedSiblings = relatedSiblings;
  return scanResult;
}

/**
 * Instant (<5 ms) user-assisted re-ranking by card serial, finish, and/or set hint.
 * 100% dual-parity with ml/recognizer.py CardRecognizer.refine_card_match().
 *
 * @param {object} scanResult - Result returned by identifyCard() (uses _shortlist / candidates + marks)
 * @param {{ serial?: string, finish?: string, setHint?: string, topK?: number, includePocket?: boolean }} [options]
 * @returns {{
 *   candidates: Array<object>,
 *   refinedBy: { serial: string, finish: string, setHint: string },
 *   suggestedFinish: string,
 *   lookAlikeWarning: boolean,
 *   lookAlikeReason: string|null
 * }}
 */
export function refineCardMatch(
  scanResult,
  { serial = '', finish = 'any', setHint = '', topK = 5, includePocket = false } = {},
) {
  const parsed = parseRefineSerial(serial);
  const normSerial = parsed.normalizedSerial;
  const hasSerial = Boolean(normSerial);
  const normFinish = normalizeFinish(finish);
  const cleanSetHint = String(setHint || '').trim();
  const hasSetHint = Boolean(cleanSetHint);
  const hasAnyRefinement = hasSerial || normFinish !== 'any' || hasSetHint;
  const k = Math.max(1, Math.round(topK || 5));
  const excludePocket = !includePocket;

  const origCands = (scanResult && Array.isArray(scanResult.candidates)) ? scanResult.candidates : [];
  const origShortlist = (scanResult && Array.isArray(scanResult._shortlist)) ? scanResult._shortlist : [];
  const c0 = origCands.length > 0 ? origCands[0] : (origShortlist.length > 0 ? origShortlist[0] : null);
  const c0NameRaw = c0 && typeof c0 === 'object' ? String(c0.name || '') : '';
  const c0BaseSpecies = c0NameRaw ? basePokemonName(c0NameRaw) : '';

  // 1. Seed pool from scanResult candidates + _shortlist (non-mutating, deduplicated)
  const pool = [];
  const seenIds = new Set();
  for (const srcList of [origCands, origShortlist]) {
    for (const c of srcList) {
      if (!c || typeof c !== 'object') continue;
      const cid = String(c.id || '');
      if (!cid || seenIds.has(cid)) continue;
      if (excludePocket && isPocketCard(c.setId, c.imageBase)) continue;
      seenIds.add(cid);
      const idx = state.idToIdx ? state.idToIdx.get(cid) : undefined;
      const mask = (state.finishes && idx !== undefined)
        ? state.finishes[idx]
        : (Number(c.finishMask) || 0);
      const origScore = Number(c.score ?? 0) || 0;
      const origSigs = { ...(c.signals || {}) };
      const baseVis = typeof origSigs.visual === 'number' && Number.isFinite(origSigs.visual)
        ? origSigs.visual
        : (origScore * 0.85);
      pool.push({
        id: cid,
        name: c.name || '',
        localId: c.localId || '',
        setId: c.setId || '',
        setName: c.setName || '',
        setOfficial: c.setOfficial ?? null,
        imageBase: c.imageBase || '',
        finishMask: mask,
        baseScore: origScore,
        baseVis,
        origSignals: origSigs,
      });
    }
  }

  // 2. Catalog serial rescue (+ O(1) partial localId lookup / linear scan fallback)
  const rescuedIndices = [];
  const seenRescue = new Set();
  const addRescueIdx = (ridx) => {
    if (seenRescue.has(ridx)) return;
    if (excludePocket && state.isPocket && state.isPocket[ridx]) return;
    seenRescue.add(ridx);
    rescuedIndices.push(ridx);
  };

  if (state.meta && state.meta.length > 0) {
    if (hasSerial) {
      const lidNz = stripLeadingZeros(parsed.localPart);
      const setTotal = parsed.setTotal;
      const promoHint = parsed.promoSetHint;
      const pushFromMap = (map, key) => {
        if (!map) return;
        const arr = map.get(key);
        if (!arr) return;
        for (let i = 0; i < arr.length; i++) addRescueIdx(arr[i]);
      };
      if (promoHint && lidNz) pushFromMap(state.serialLookup, `${promoHint}:${lidNz}`);
      if (lidNz && setTotal !== null) pushFromMap(state.serialLookup, `${lidNz}/${setTotal}`);
      if (hasSetHint && lidNz) pushFromMap(state.serialLookup, `${cleanSetHint.toLowerCase()}:${lidNz}`);
      if (lidNz && /[A-Z]/.test(lidNz)) pushFromMap(state.serialLookup, lidNz);
      if (lidNz && (parsed.isPartial || rescuedIndices.length === 0)) {
        if (state.localIdLookup) {
          pushFromMap(state.localIdLookup, lidNz);
        } else {
          for (let i = 0; i < state.meta.length; i++) {
            if (stripLeadingZeros(String(state.meta[i][2])) === lidNz) addRescueIdx(i);
          }
        }
      }
    }

    if (hasSetHint && c0BaseSpecies && state.speciesLookup) {
      const peers = state.speciesLookup.get(c0BaseSpecies);
      if (peers) {
        for (let i = 0; i < peers.length; i++) {
          const ridx = peers[i];
          const row = state.meta[ridx];
          if (scoreSetHint(cleanSetHint, row[3], row[4]) > 0) addRescueIdx(ridx);
        }
      }
    }

    for (let i = 0; i < rescuedIndices.length; i++) {
      const ridx = rescuedIndices[i];
      const row = state.meta[ridx];
      const cid = row[0];
      if (seenIds.has(cid)) continue;
      seenIds.add(cid);
      const candBase = (state.baseNames && ridx < state.baseNames.length)
        ? state.baseNames[ridx]
        : basePokemonName(row[1]);
      const sameSpecies = Boolean(c0BaseSpecies && candBase === c0BaseSpecies);
      const tokOverlap = !sameSpecies && Boolean(c0BaseSpecies) && (
        wholeSpeciesOverlap(c0BaseSpecies, row[1]) || wholeSpeciesOverlap(candBase, c0NameRaw)
      );
      const rescuedBase = sameSpecies ? 0.35 : (tokOverlap ? 0.22 : 0.05);
      const mask = state.finishes ? state.finishes[ridx] : 0;
      pool.push({
        id: cid,
        name: row[1],
        localId: row[2],
        setId: row[3],
        setName: row[4],
        setOfficial: row[5],
        imageBase: row[6],
        finishMask: mask,
        baseScore: rescuedBase,
        baseVis: rescuedBase,
        origSignals: {
          visual: Math.round(rescuedBase * 100000) / 100000,
          phash: 0.0,
          color: 0.0,
          ocrName: 0.0,
          ocrSerial: 0.0,
        },
      });
    }
  }

  const hasBitmask = Boolean(state.finishes) || pool.some((e) => e.finishMask > 0);

  // 3. Re-rank every candidate in pool
  const rankedEntries = [];
  for (let i = 0; i < pool.length; i++) {
    const entry = pool[i];
    const mask = entry.finishMask;
    const baseScore = entry.baseScore;

    let serMatch = 0.0;
    let serialDelta = 0.0;
    if (hasSerial) {
      let exactRaw = false;
      [serMatch, exactRaw] = scoreRefineSerial(parsed, entry.localId, entry.setId, entry.setOfficial);
      if (serMatch >= 0.85) {
        serialDelta = 0.85 * serMatch + (exactRaw ? 0.015 : 0.0);
      } else if (serMatch >= 0.50) {
        serialDelta = 0.50 * serMatch;
      } else if (serMatch > 0.0) {
        serialDelta = -0.15;
      } else {
        serialDelta = parsed.isPartial ? -0.20 : -0.25;
      }
    }

    const finishDelta = (normFinish !== 'any' && hasBitmask)
      ? finishRefineDelta(normFinish, mask)
      : 0.0;
    const setDelta = hasSetHint ? scoreSetHint(cleanSetHint, entry.setId, entry.setName) : 0.0;

    let rawScore;
    let displayScore;
    if (!hasAnyRefinement) {
      rawScore = baseScore;
      displayScore = Math.round(baseScore * 100000) / 100000;
    } else {
      rawScore = baseScore + serialDelta + finishDelta + setDelta;
      displayScore = Math.round(compressRefineScore(rawScore) * 100000) / 100000;
    }

    const sigs = { ...entry.origSignals };
    if (sigs.visual === undefined) {
      sigs.visual = Math.round(entry.baseVis * 100000) / 100000;
    }
    sigs.refineSerial = Math.round(serMatch * 100000) / 100000;
    sigs.refineFinish = Math.round(finishDelta * 100000) / 100000;
    if (hasSetHint) {
      sigs.refineSet = Math.round(setDelta * 100000) / 100000;
    }

    rankedEntries.push({
      rawScore,
      cand: {
        id: entry.id,
        name: entry.name,
        localId: entry.localId,
        setId: entry.setId,
        setName: entry.setName,
        setOfficial: entry.setOfficial,
        imageBase: entry.imageBase,
        score: displayScore,
        finishMask: mask,
        signals: sigs,
      },
    });
  }

  rankedEntries.sort((a, b) => (
    b.rawScore !== a.rawScore
      ? b.rawScore - a.rawScore
      : (Number(b.cand.signals.visual ?? 0) - Number(a.cand.signals.visual ?? 0))
  ));

  const topEntries = rankedEntries.slice(0, k);
  const topRawScores = topEntries.map((e) => e.rawScore);
  const topKList = topEntries.map((e) => e.cand);

  // 4. Smart suggestedFinish & updated look-alike warning
  const marks = (scanResult && typeof scanResult === 'object') ? (scanResult.marks || null) : null;
  const topMask = topKList.length > 0 ? (Number(topKList[0].finishMask) || 0) : 0;
  let suggestedFinish;
  if (normFinish === 'reverseHolofoil') {
    suggestedFinish = 'reverseHolofoil';
  } else if (normFinish === 'firstEdition') {
    suggestedFinish = (topMask & FINISH_HOLOFOIL) ? '1stEditionHolofoil' : '1stEditionNormal';
  } else if (normFinish === 'normal') {
    suggestedFinish = (marks && marks.firstEdition) ? '1stEditionNormal' : 'normal';
  } else if (normFinish === 'holofoil' || normFinish === 'fullArt') {
    suggestedFinish = (marks && marks.firstEdition) ? '1stEditionHolofoil' : 'holofoil';
  } else {
    suggestedFinish = computeSuggestedFinish(marks, topMask);
  }

  let lookAlikeWarning = false;
  let lookAlikeReason = null;
  if (!hasAnyRefinement) {
    lookAlikeWarning = Boolean(scanResult && scanResult.lookAlikeWarning);
    lookAlikeReason = (scanResult && scanResult.lookAlikeReason) ?? null;
  } else if (topKList.length >= 2) {
    const r0 = topKList[0];
    const r1 = topKList[1];
    const rawGap = topRawScores[0] - topRawScores[1];
    const b0 = basePokemonName(r0.name);
    let closeRival = null;
    for (let idxK = 1; idxK < topKList.length; idxK++) {
      const ck = topKList[idxK];
      const bk = basePokemonName(ck.name);
      if (b0 && bk === b0 && (topRawScores[0] - topRawScores[idxK]) <= 0.15) {
        closeRival = ck;
        break;
      }
    }
    if (closeRival) {
      lookAlikeWarning = true;
      lookAlikeReason = `Multiple look-alike printings of ${r0.name} still match (${r0.setName} #${r0.localId} vs ${closeRival.setName} #${closeRival.localId}). Try adding the card number or set.`;
    } else if (rawGap <= 0.04) {
      lookAlikeWarning = true;
      lookAlikeReason = `Top refined candidates are very close (${r0.name} #${r0.localId} vs ${r1.name} #${r1.localId}). Verify card number & set symbol.`;
    }
  }

  return {
    candidates: topKList,
    refinedBy: {
      serial: normSerial,
      finish: normFinish,
      setHint: cleanSetHint,
    },
    suggestedFinish,
    lookAlikeWarning,
    lookAlikeReason,
  };
}
