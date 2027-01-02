/**
 * Condition Lab: inspect worn real-card specimens, compare your own photo, and grade from a checklist.
 * Exports CONDITIONS, getConditionByCode(code), renderConditionLab(containerEl, opts), openConditionComparator(opts).
 */

import { specimenSvg, rulerMarkup, tierWearSvg, cardOutlinePath } from './specimen.js?v=14';
import { cardLook, loadCardEdges } from './card-look.js?v=13';

let instanceCounter = 0;

/** Four real Pokémon TCG reference presets (CORS: * high-res WebP from TCGdex, zero repo bloat). */
const REFERENCE_CARDS = [
  {
    id: 'base1-4',
    name: 'Charizard',
    shortName: 'Charizard',
    tag: 'Yellow Holo',
    swatch: 'linear-gradient(135deg, #f6cf45, #ea580c)',
    serial: '#4/102',
    setId: 'base1',
    setName: 'Base Set',
    finish: 'holofoil',
    family: 'yellow',
    image: 'https://assets.tcgdex.net/en/base/base1/4/high.webp',
  },
  {
    id: 'sv03-223',
    name: 'Charizard ex',
    shortName: 'Charizard ex',
    tag: 'Silver SIR',
    swatch: 'linear-gradient(135deg, #e2e8f0, #475569)',
    serial: '#223/197',
    setId: 'sv03',
    setName: 'Obsidian Flames',
    finish: 'holofoil',
    family: 'full',
    image: 'https://assets.tcgdex.net/en/sv/sv03/223/high.webp',
  },
  {
    id: 'sv02-203',
    name: 'Magikarp',
    shortName: 'Magikarp IR',
    tag: 'Full-Art IR',
    swatch: 'linear-gradient(135deg, #38bdf8, #f97316)',
    serial: '#203/193',
    setId: 'sv02',
    setName: 'Paldea Evolved',
    finish: 'holofoil',
    family: 'full',
    image: 'https://assets.tcgdex.net/en/sv/sv02/203/high.webp',
  },
  {
    id: 'base1-58',
    name: 'Pikachu',
    shortName: 'Pikachu',
    tag: 'Non-Holo',
    swatch: 'linear-gradient(135deg, #fde047, #eab308)',
    serial: '#58/102',
    setId: 'base1',
    setName: 'Base Set',
    finish: 'normal',
    family: 'yellow',
    image: 'https://assets.tcgdex.net/en/base/base1/58/high.webp',
  },
];

const REFERENCE_BY_ID = new Map(REFERENCE_CARDS.map((c) => [c.id, c]));
const MAX_IMAGE_URL_CACHE = 200;
const MAX_PHOTO_UPLOAD_BYTES = 25 * 1024 * 1024;
const MAX_PHOTO_UPLOAD_DIM = 1800;
const loadedImageUrls = new Set();
const failedImageUrls = new Set();
const inFlightImageLoads = new Map();
let cachedEdgeFinder = null;
let presetsPreloaded = false;
let defaultPresetWarmed = false;

function addBoundedUrl(set, url) {
  if (!url || set.has(url)) return;
  if (set.size >= MAX_IMAGE_URL_CACHE) {
    const oldest = set.values().next().value;
    if (oldest !== undefined) set.delete(oldest);
  }
  set.add(url);
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function nextUid(prefix = 'cl') {
  instanceCounter += 1;
  return `${prefix}-${instanceCounter}`;
}

function fmtMult(m) {
  return `${Math.round(m * 100)}%`;
}

function isOnline() {
  return typeof navigator === 'undefined' || navigator.onLine !== false;
}

function preloadCardImage(url, { priority = 'auto' } = {}) {
  if (!url || typeof url !== 'string') return Promise.resolve(false);
  if (loadedImageUrls.has(url)) return Promise.resolve(true);
  if (failedImageUrls.has(url) || typeof Image === 'undefined' || !isOnline()) {
    return Promise.resolve(false);
  }
  const pending = inFlightImageLoads.get(url);
  if (pending) return pending;

  let settled = false;
  const loadPromise = new Promise((resolve) => {
    let img = null;
    const finish = (ok) => {
      if (settled) return;
      settled = true;
      inFlightImageLoads.delete(url);
      if (img) {
        img.onload = null;
        img.onerror = null;
      }
      addBoundedUrl(ok ? loadedImageUrls : failedImageUrls, url);
      resolve(ok);
    };
    try {
      img = new Image();
      img.decoding = 'async';
      if (priority && 'fetchPriority' in img) {
        try { img.fetchPriority = priority; } catch (_) { /* ignore unsupported */ }
      }
      img.onload = () => finish(true);
      img.onerror = () => finish(false);
      img.src = url;
      if (img.complete && img.naturalWidth > 0) {
        finish(true);
      }
    } catch (_) {
      finish(false);
    }
  });

  if (!settled) {
    if (inFlightImageLoads.size >= MAX_IMAGE_URL_CACHE) {
      const oldest = inFlightImageLoads.keys().next().value;
      if (oldest !== undefined) inFlightImageLoads.delete(oldest);
    }
    inFlightImageLoads.set(url, loadPromise);
  }
  return loadPromise;
}

function preloadPresetImages() {
  if (presetsPreloaded || typeof Image === 'undefined' || !isOnline()) return;
  presetsPreloaded = true;
  const run = () => {
    for (const card of REFERENCE_CARDS) {
      if (!card.image || loadedImageUrls.has(card.image) || failedImageUrls.has(card.image)) continue;
      preloadCardImage(card.image);
    }
  };
  if (typeof window !== 'undefined' && typeof window.requestIdleCallback === 'function') {
    window.requestIdleCallback(run, { timeout: 1200 });
  } else {
    setTimeout(run, 550);
  }
}

if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  window.addEventListener('online', () => {
    failedImageUrls.clear();
    presetsPreloaded = false;
    defaultPresetWarmed = false;
    if (REFERENCE_CARDS[0]?.image) {
      preloadCardImage(REFERENCE_CARDS[0].image, { priority: 'high' });
    }
    preloadPresetImages();
  });
}

/** The five ungraded condition tiers, in CONTRACTS.md order. */
export const CONDITIONS = [
  {
    code: 'NM',
    label: 'Near Mint',
    shortLabel: 'Near Mint',
    defaultMultiplier: 1.00,
    color: '#10b981',
    summary: 'Pack fresh. At most 1–2 pinpoint marks.',
    passes: ['Sharp corners, clean ink', '1–2 pinpoint back ticks', 'Faint factory print lines', 'Lies flat'],
    disqualifies: ['3+ ticks or tick cluster', 'Face-on scratches', 'Any bend, crease, or stain'],
    defects: ['Factory print line', 'Tiny edge glint', 'One white tick', 'Corner speck'],
    hotspots: [
      { id: 'nm-f1', num: 1, side: 'front', x: 30, y: 24.3, px: 20, py: 19.5, title: 'Factory print line', severity: 'Minimal', size: 'Not wear',
        boundary: 'Straight press lines stay NM; wandering lines are scratches.',
        description: 'Hair-thin press line across foil; visible when tilted.' },
      { id: 'nm-f2', num: 2, side: 'front', x: 97.5, y: 40, px: 90, py: 40, title: 'Tiny edge glint', severity: 'Minimal', size: '6 mm',
        boundary: '≤20 mm total edge wear stays NM.',
        description: 'Micro sliver of bare paper along the cut edge.' },
      { id: 'nm-b1', num: 3, side: 'back', x: 97, y: 10.2, px: 89.5, py: 12, title: 'One white tick', severity: 'Minimal', size: '1 mm',
        boundary: '1–2 ticks = NM; 3+ or a cluster = LP.',
        description: 'Pinpoint white speck on the dark blue border.' },
      { id: 'nm-b2', num: 4, side: 'back', x: 3, y: 97.4, px: 11, py: 91.5, title: 'Corner speck', severity: 'Minimal', size: '2 mm',
        boundary: 'Pinpoint = NM; visible at arm’s length = LP.',
        description: 'Tiny corner fleck; tip stays razor sharp.' },
    ],
  },
  {
    code: 'LP',
    label: 'Lightly Played',
    shortLabel: 'Light Play',
    defaultMultiplier: 0.85,
    color: '#84cc16',
    summary: 'Light sleeve wear. Clean at arm’s length.',
    passes: ['≤80 mm light edge wear', 'Few faint foil hairlines', 'Light rub ≤50% of one side', 'Shallow bend ≤10 mm (no crease)'],
    disqualifies: ['Continuous white edge strip', 'Dulling foil scratches', 'Any crease, stain, or ink'],
    defects: ['Faint foil scratches', 'Light edge wear', 'Fingerprint', 'Cluster of white ticks', 'Corner whitening', 'Light rub'],
    hotspots: [
      { id: 'lp-f1', num: 1, side: 'front', x: 31, y: 30, px: 22, py: 23, title: 'Faint foil scratches', severity: 'Minor', size: '18 mm max',
        boundary: '≤40 mm faint hairlines = LP; longer = MP.',
        description: 'Fine sleeve hairlines caught under angled light.' },
      { id: 'lp-f2', num: 2, side: 'front', x: 2.5, y: 35, px: 10.5, py: 35, title: 'Light edge wear', severity: 'Minor', size: '26 mm',
        boundary: '≤80 mm total = LP; ≤160 mm = MP.',
        description: 'Thin line of ink loss exposing white rim.' },
      { id: 'lp-f3', num: 3, side: 'front', x: 68.5, y: 69, px: 80, py: 67, title: 'Fingerprint', severity: 'Minor', size: '11 × 13 mm',
        boundary: 'Dry-wipeable oil doesn’t count; permanent smudge = dirt.',
        description: 'Surface skin oil on gloss; never use liquid cleaner.' },
      { id: 'lp-b1', num: 4, side: 'back', x: 97, y: 30, px: 89, py: 30, title: 'Cluster of white ticks', severity: 'Minor', size: '5 ticks / 14 mm',
        boundary: '1–2 ticks = NM; cluster = LP; solid strip = MP.',
        description: 'Grouped pinpoint chips along the dark border.' },
      { id: 'lp-b2', num: 5, side: 'back', x: 3.5, y: 97, px: 11.5, py: 91, title: 'Corner whitening', severity: 'Minor', size: '7 mm',
        boundary: 'Thin white on sharp tip = LP; rounded tip = MP.',
        description: 'Light tip whitening; corner keeps its crisp shape.' },
      { id: 'lp-b3', num: 6, side: 'back', x: 65, y: 62, px: 80, py: 50, title: 'Light rub', severity: 'Minor', size: '410 mm²',
        boundary: '≤315 mm² = NM; up to half one side = LP.',
        description: 'Softly dulled gloss from sliding unsleeved.' },
    ],
  },
  {
    code: 'MP',
    label: 'Moderately Played',
    shortLabel: 'Mod Play',
    defaultMultiplier: 0.68,
    color: '#f59e0b',
    summary: 'Visible play wear, structurally solid.',
    passes: ['≤160 mm edge wear', 'Visible surface scratches', 'Dent ≤25 mm²', 'One crease ≤20 mm'],
    disqualifies: ['Full-perimeter whitening', 'Crease >20 mm or through art', 'Tears, holes, ink, or water'],
    defects: ['Crossing scratches', 'Fingernail dent', 'Edge nick', 'Corner crease', 'White edge strip', 'Rounded corner', 'Binder ring dent'],
    hotspots: [
      { id: 'mp-f1', num: 1, side: 'front', x: 45, y: 29, px: 34, py: 21, title: 'Crossing scratches', severity: 'Moderate', size: '48 mm max',
        boundary: '>40 mm = MP; frosted/dull foil = HP.',
        description: 'Multi-angle scratches visible face-on.' },
      { id: 'mp-f2', num: 2, side: 'front', x: 78, y: 66, px: 87, py: 63, title: 'Fingernail dent', severity: 'Moderate', size: '16 mm²',
        boundary: '≤25 mm² = MP; larger or through-back = HP.',
        description: 'Shallow indent popped out by angled light.' },
      { id: 'mp-f3', num: 3, side: 'front', x: 96.5, y: 46.6, px: 88.5, py: 46.6, title: 'Edge nick', severity: 'Moderate', size: '5 mm wide',
        boundary: 'Dinged rim = MP; torn or missing chunk = DMG.',
        description: 'Localized border knock removing a sliver of ink.' },
      { id: 'mp-f4', num: 4, side: 'front', x: 9, y: 93, px: 19, py: 88, title: 'Corner crease', severity: 'Moderate', size: '15 mm',
        boundary: '≤20 mm = MP; longer = HP. Any crease rules out LP.',
        description: 'Short stress bend cracking the corner ink.' },
      { id: 'mp-b1', num: 5, side: 'back', x: 3, y: 41, px: 11, py: 41, title: 'White edge strip', severity: 'Moderate', size: '42 mm',
        boundary: 'Up to 160 mm combined edge wear stays MP.',
        description: 'Ticks merged into a continuous white paper strip.' },
      { id: 'mp-b2', num: 6, side: 'back', x: 96.5, y: 97, px: 88, py: 90.5, title: 'Rounded corner', severity: 'Moderate', size: '12 mm',
        boundary: 'Slightly soft = MP; fuzzy swollen layers = HP.',
        description: 'Blunted tip missing both ink and sharpness.' },
      { id: 'mp-b3', num: 7, side: 'back', x: 38, y: 68, px: 49, py: 70, title: 'Binder ring dent', severity: 'Moderate', size: '22 mm²',
        boundary: '≤25 mm² = MP; larger = HP.',
        description: 'Oval pressure mark from a 3-ring binder.' },
    ],
  },
  {
    code: 'HP',
    label: 'Heavily Played',
    shortLabel: 'Heavy Play',
    defaultMultiplier: 0.48,
    color: '#f97316',
    summary: 'Heavy all-over wear, still sleeve-playable.',
    passes: ['Heavy perimeter whitening', 'Both-side scuffing', 'Long flat crease (>20 mm)', 'Multiple dents or dirt'],
    disqualifies: ['Any tear, hole, or missing piece', 'Hinged fold', 'Water, ink, or peeling layers'],
    defects: ['Long crease', 'Heavy scuffing', 'Flaking edge', 'Heavy edge chipping', 'Frayed corner', 'Crease showing through', 'Worn patch'],
    hotspots: [
      { id: 'hp-f1', num: 1, side: 'front', x: 27, y: 7.8, px: 34, py: 13.5, title: 'Long crease', severity: 'Major', size: '35 mm',
        boundary: '>20 mm = HP; hinged or split fold = DMG.',
        description: 'Snapped paper fibers leaving a raised white ridge.' },
      { id: 'hp-f2', num: 2, side: 'front', x: 52, y: 33, px: 64, py: 25, title: 'Heavy scuffing', severity: 'Major', size: '46 × 26 mm',
        boundary: 'Both-side scuffing = HP; raw scraped paper = DMG.',
        description: 'Cloudy abrasion dulling foil shine across art.' },
      { id: 'hp-f3', num: 3, side: 'front', x: 97, y: 54, px: 89, py: 54, title: 'Flaking edge', severity: 'Major', size: '70 mm side',
        boundary: '>160 mm total edge wear = HP.',
        description: 'Deep jagged ink flaking well into border.' },
      { id: 'hp-b1', num: 4, side: 'back', x: 3, y: 52, px: 11.5, py: 52, title: 'Heavy edge chipping', severity: 'Major', size: '78 mm side',
        boundary: '>160 mm total = HP; missing chunks = DMG.',
        description: 'Heavy unsleeved shuffle wear along dark back.' },
      { id: 'hp-b2', num: 5, side: 'back', x: 95.5, y: 96.5, px: 86.5, py: 90, title: 'Frayed corner', severity: 'Major', size: '15 mm',
        boundary: 'Soft/fuzzy = HP; liftable flap = DMG.',
        description: 'Blunt corner with swollen cardstock layers.' },
      { id: 'hp-b3', num: 6, side: 'back', x: 77, y: 14, px: 67.5, py: 18, title: 'Crease showing through', severity: 'Major', size: '35 mm',
        boundary: 'Through-card crease caps grade at HP.',
        description: 'Mirrored front crease visible on reverse.' },
      { id: 'hp-b4', num: 7, side: 'back', x: 65, y: 71.5, px: 77, py: 75, title: 'Worn patch', severity: 'Major', size: '40 × 26 mm',
        boundary: 'Scuffing on both sides = HP.',
        description: 'Faded matte zone from bare-table play.' },
    ],
  },
  {
    code: 'DMG',
    label: 'Damaged',
    shortLabel: 'Damaged',
    defaultMultiplier: 0.28,
    color: '#ef4444',
    summary: 'Torn, folded, soaked, holed, or inked.',
    passes: ['Authentic card sold as DMG', 'Disclose every flaw'],
    disqualifies: ['Large missing pieces (often unbuyable)'],
    defects: ['Fold right across', 'Peeling layer', 'Water damage', 'Pinhole', 'Pen mark', 'Torn edge', 'Fold from behind', 'Water line'],
    hotspots: [
      { id: 'dmg-f1', num: 1, side: 'front', x: 42, y: 50.3, px: 43, py: 42.5, title: 'Fold right across', severity: 'Severe', size: '63 mm',
        boundary: 'Any hinged fold is DMG regardless of edges.',
        description: 'Full-width bend; card no longer lies flat.' },
      { id: 'dmg-f2', num: 2, side: 'front', x: 88, y: 8, px: 74, py: 17, title: 'Peeling layer', severity: 'Severe', size: '17 mm',
        boundary: 'Layer separation exposing inner core = DMG.',
        description: 'Lifted top print layer curling off the core.' },
      { id: 'dmg-f3', num: 3, side: 'front', x: 20, y: 80, px: 22, py: 86, title: 'Water damage', severity: 'Severe', size: 'Full width',
        boundary: 'Any moisture stain or warping = DMG.',
        description: 'Swollen wavy paper with brown tide line.' },
      { id: 'dmg-f4', num: 4, side: 'front', x: 16.5, y: 56.8, px: 25.5, py: 57, title: 'Pinhole', severity: 'Severe', size: '1.5 mm hole',
        boundary: 'Any puncture through cardstock = DMG.',
        description: 'Through-hole that lets light pass cleanly.' },
      { id: 'dmg-f5', num: 5, side: 'front', x: 73, y: 76.5, px: 86, py: 74, title: 'Pen mark', severity: 'Severe', size: '15 mm',
        boundary: 'Any writing or edge-inking = DMG.',
        description: 'Permanent ink absorbed into card face.' },
      { id: 'dmg-b1', num: 6, side: 'back', x: 8, y: 35, px: 18, py: 35, title: 'Torn edge', severity: 'Severe', size: '9 mm deep',
        boundary: 'Any tear through border = DMG.',
        description: 'Jagged rip through all cardstock layers.' },
      { id: 'dmg-b2', num: 7, side: 'back', x: 58, y: 50.3, px: 57, py: 42.5, title: 'Fold from behind', severity: 'Severe', size: '63 mm',
        boundary: 'Any hinged fold is DMG.',
        description: 'Split ink along full-width fold line.' },
      { id: 'dmg-b3', num: 8, side: 'back', x: 62, y: 84, px: 64, py: 73, title: 'Water line', severity: 'Severe', size: 'Full width',
        boundary: 'Any moisture stain or ripple = DMG.',
        description: 'Tide stain and waves bled through to back.' },
    ],
  },
];

const TIER_ORDER = ['NM', 'LP', 'MP', 'HP', 'DMG'];
const TIER_RANK = { NM: 0, LP: 1, MP: 2, HP: 3, DMG: 4 };

export function getConditionByCode(code) {
  if (!code) return null;
  const norm = String(code).trim().toUpperCase();
  return CONDITIONS.find((c) => c.code === norm) || null;
}

/** Defect Checklist Wizard categories & conservative grading caps. */
const WIZARD_CATEGORIES = [
  {
    id: 'edges',
    title: 'Edges & Corners',
    items: [
      { id: 'w-ticks-1-2', label: '1–2 pinpoint back ticks', hint: 'Visible up close only', cap: 'NM' },
      { id: 'w-ticks-3-plus', label: '3+ ticks or whitening cluster', hint: 'Scattered back-edge specks', cap: 'LP' },
      { id: 'w-edge-silver-lt', label: 'Light border silvering', hint: 'Thin glint on 1–2 front edges', cap: 'LP' },
      { id: 'w-corner-pin', label: 'Pinpoint corner whitening', hint: 'Tiny tip dot, still sharp', cap: 'LP' },
      { id: 'w-edge-strip', label: 'White edge strips / chips', hint: 'Continuous partial whitening', cap: 'MP' },
      { id: 'w-corner-round', label: 'Light corner rounding / ding', hint: 'Slightly blunted tip', cap: 'MP' },
      { id: 'w-edge-heavy', label: 'Heavy continuous chipping', hint: 'Long white flaking on 1+ sides', cap: 'HP' },
      { id: 'w-corner-fray', label: 'Frayed / swollen corners', hint: 'Fuzzy separated paper tips', cap: 'HP' },
    ],
  },
  {
    id: 'surface',
    title: 'Surface & Holo',
    items: [
      { id: 'w-print-line', label: 'Factory roller print line', hint: 'Straight press line', cap: 'NM' },
      { id: 'w-holo-faint', label: '1–3 faint holo hairlines', hint: 'Visible under angled light', cap: 'LP' },
      { id: 'w-smudge-lt', label: 'Light fingerprint / smudge', hint: 'Minor surface oil sheen', cap: 'LP' },
      { id: 'w-rub-lt', label: 'Light sleeve rub', hint: 'Subtle gloss dulling', cap: 'LP' },
      { id: 'w-holo-mod', label: 'Crossing holo scratches', hint: 'Visible face-on in room light', cap: 'MP' },
      { id: 'w-grime-mod', label: 'Cloudy smudge / grime', hint: 'Noticeable matte patch', cap: 'MP' },
      { id: 'w-holo-heavy', label: 'Heavy frosted holo scuff', hint: 'Dense scratching hides shine', cap: 'HP' },
    ],
  },
  {
    id: 'structure',
    title: 'Structure & Creases',
    items: [
      { id: 'w-edge-nick', label: 'Small edge nick', hint: 'Pressed rim knock, no tear', cap: 'MP' },
      { id: 'w-dent-1', label: 'Shallow binder / nail dent', hint: 'Single dimple in angled light', cap: 'MP' },
      { id: 'w-micro-crease', label: 'Corner micro-crease (≤10 mm)', hint: 'Short stress bend', cap: 'MP' },
      { id: 'w-dent-multi', label: 'Multiple / deep dents', hint: 'Deep binder ring or pinch marks', cap: 'HP' },
      { id: 'w-crease-vis', label: 'Visible fiber-breaking crease', hint: 'White stress vein across card', cap: 'HP' },
      { id: 'w-fold-heavy', label: 'Deep hinged fold', hint: 'Card hinges / won’t lie flat', cap: 'DMG' },
    ],
  },
  {
    id: 'severe',
    title: 'Severe Damage',
    items: [
      { id: 'w-peeling', label: 'Peeling / delamination', hint: 'Print layer lifting from core', cap: 'DMG' },
      { id: 'w-pinhole', label: 'Pinhole / staple puncture', hint: 'Light passes through hole', cap: 'DMG' },
      { id: 'w-ink', label: 'Pen / marker / inked edge', hint: 'Foreign ink in cardstock', cap: 'DMG' },
      { id: 'w-water', label: 'Water stain / warping', hint: 'Wavy fibers or tide ring', cap: 'DMG' },
      { id: 'w-tear', label: 'Rip / tear / missing piece', hint: 'Split through border or core', cap: 'DMG' },
    ],
  },
];

const WIZARD_ITEM_MAP = new Map();
for (const cat of WIZARD_CATEGORIES) {
  for (const item of cat.items) {
    WIZARD_ITEM_MAP.set(item.id, item);
  }
}

/**
 * Conservative grading engine:
 * - Highest checked defect sets the ceiling (NM -> DMG).
 * - 3+ distinct LP defects stack down to MP; 3+ distinct MP defects stack down to HP.
 */
function evaluateChecklist(checkedIds) {
  const checked = Array.from(checkedIds)
    .map((id) => WIZARD_ITEM_MAP.get(id))
    .filter(Boolean);

  if (checked.length === 0) {
    return { tier: 'NM', reason: 'No flaws checked — defaults to Near Mint.', cappedBy: [] };
  }

  let worstRank = 0;
  const byTier = { NM: [], LP: [], MP: [], HP: [], DMG: [] };
  for (const item of checked) {
    byTier[item.cap].push(item);
    const r = TIER_RANK[item.cap];
    if (r > worstRank) worstRank = r;
  }

  let stackNote = '';
  if (worstRank === 1 && byTier.LP.length >= 3) {
    worstRank = 2;
    stackNote = ` ${byTier.LP.length} LP flaws stack down to MP.`;
  } else if (worstRank === 2 && byTier.MP.length >= 3) {
    worstRank = 3;
    stackNote = ` ${byTier.MP.length} MP flaws stack down to HP.`;
  }

  const tier = TIER_ORDER[worstRank];
  const baseWorstTier = TIER_ORDER[checked.reduce((mx, i) => Math.max(mx, TIER_RANK[i.cap]), 0)];
  const drivers = byTier[baseWorstTier];
  const driverText = drivers.map((d) => d.label).join(', ');

  const reason = tier === 'NM'
    ? `Factory-only marks (${driverText}) — stays NM.`
    : stackNote
      ? `Checked ${driverText}.${stackNote}`
      : `Capped at ${tier} by ${driverText}.`;

  return { tier, reason, cappedBy: drivers };
}

/** Close-up geometry per pin (10 drawing units = 1 mm). */
const EDGE_STOPS = [20, 80, 160];
const DENT_STOPS = [0.5, 4, 25];
const CREASE_STOPS = [0, 10, 20];
const CLOSEUPS = {
  'nm-f2': { line: [612, 320, 612, 380], span: 16, gauge: ['Edge wear (side)', 6, EDGE_STOPS, 'mm'] },
  'nm-b1': { line: [604, 84, 604, 96], span: 10 },
  'nm-b2': { span: 10, gauge: ['Edge wear (side)', 3, EDGE_STOPS, 'mm'] },
  'lp-f1': { line: [108, 232, 262, 328], span: 26 },
  'lp-f2': { line: [24, 180, 24, 440], span: 34, gauge: ['Edge wear (side)', 35, EDGE_STOPS, 'mm'] },
  'lp-f3': { line: [376, 690, 484, 690], span: 24 },
  'lp-b1': { line: [600, 192, 600, 342], span: 22, gauge: ['Edge wear (side)', 21, EDGE_STOPS, 'mm'] },
  'lp-b2': { span: 14 },
  'lp-b3': { line: [292, 474, 508, 620], span: 36, gauge: ['Scuffed area', 410, [315, 2772, 5544], 'mm²'] },
  'mp-f1': { line: [40, 148, 478, 345], span: 52 },
  'mp-f2': { line: [467, 612, 513, 612], span: 14, gauge: ['Dent area', 16, DENT_STOPS, 'mm²'] },
  'mp-f3': { line: [596, 385, 596, 435], span: 14 },
  'mp-f4': { line: [22, 768, 120, 862], span: 24, gauge: ['Crease length', 15, CREASE_STOPS, 'mm'] },
  'mp-b1': { line: [32, 150, 32, 570], span: 48, gauge: ['Edge wear (side)', 113, EDGE_STOPS, 'mm'] },
  'mp-b2': { span: 18, gauge: ['Edge wear (side)', 113, EDGE_STOPS, 'mm'] },
  'mp-b3': { line: [208, 636, 272, 616], span: 16, gauge: ['Dent area', 22, DENT_STOPS, 'mm²'] },
  'hp-f1': { line: [258, 12, 16, 268], span: 42, gauge: ['Crease length', 35, CREASE_STOPS, 'mm'] },
  'hp-f2': { line: [120, 200, 540, 376], span: 52 },
  'hp-f3': { span: 40, gauge: ['Edge wear (side)', 284, EDGE_STOPS, 'mm'] },
  'hp-b1': { span: 40, gauge: ['Edge wear (side)', 306, EDGE_STOPS, 'mm'] },
  'hp-b2': { span: 20 },
  'hp-b3': { line: [372, 12, 614, 268], span: 42, gauge: ['Crease length', 35, CREASE_STOPS, 'mm'] },
  'hp-b4': { span: 46 },
  'dmg-f1': { span: 40, gauge: ['Crease length', 63, CREASE_STOPS, 'mm'] },
  'dmg-f2': { line: [452, 6, 624, 186], span: 30 },
  'dmg-f3': { span: 40 },
  'dmg-f4': { line: [96, 522, 112, 522], span: 9 },
  'dmg-f5': { line: [380, 736, 538, 736], span: 26 },
  'dmg-b1': { line: [0, 362, 92, 362], span: 24 },
  'dmg-b2': { span: 40, gauge: ['Crease length', 63, CREASE_STOPS, 'mm'] },
  'dmg-b3': { span: 40 },
};

const LIMITS_SOURCE = 'https://help.tcgplayer.com/hc/en-us/articles/26141121045143-Understanding-Card-Condition-Imperfections-A-Comprehensive-Guide';
const MATRIX_ROWS = [
  { category: 'Edge & corners', hint: 'total length', NM: '≤20 mm', LP: '≤80 mm', MP: '≤160 mm', HP: '>160 mm', DMG: 'Any' },
  { category: 'Scratches', hint: 'longest', NM: '≤40 mm faint', LP: '≤40 mm', MP: '>40 mm', HP: 'Any', DMG: 'Any' },
  { category: 'Scuffing', hint: 'area', NM: '≤315 mm²', LP: '≤½ side', MP: '1 side', HP: 'Both sides', DMG: 'Any' },
  { category: 'Dents', hint: 'area', NM: '1 pinpoint', LP: '≤4 mm²', MP: '≤25 mm²', HP: '>25 mm²', DMG: 'Any' },
  { category: 'Bends & creases', hint: 'length', NM: 'None', LP: '≤10 mm bend', MP: '≤20 mm crease', HP: '>20 mm', DMG: 'Hinges' },
  { category: 'Dirt', hint: 'area', NM: 'None', LP: '≤2.5 mm²', MP: '≤27.5 mm²', HP: '>27.5 mm²', DMG: 'Any' },
  { category: 'Peeling layers', hint: 'area', NM: 'None', LP: 'None', MP: '≤2.5 mm²', HP: '≤10 mm²', DMG: '>10 mm²' },
  { category: 'Tear / hole / ink / water', hint: '', NM: 'None', LP: 'None', MP: 'None', HP: 'None', DMG: 'Any' },
];

function parseSvgNode(svgMarkup) {
  const tpl = document.createElement('template');
  tpl.innerHTML = svgMarkup.trim();
  return tpl.content.firstElementChild;
}

function lookSignature(look) {
  return `${look.family}|${look.edge}|${look.body}|${look.foil?.area || ''}|${look.foil?.pattern || ''}`;
}

export function renderConditionLab(containerEl, opts = {}) {
  if (!containerEl) return null;

  const uid = nextUid('cl');
  const initialTierObj = getConditionByCode(opts.initialTier) || CONDITIONS[0];
  const isModalMode = Boolean(opts.inModal);
  const defaultView = (typeof window !== 'undefined' && window.innerWidth > 720) ? 'both' : 'front';
  const initialCard = opts.card || REFERENCE_CARDS[0];

  // Eagerly warm-preload default Base Set Charizard (base1-4/high.webp) on first mount
  // before DOM/SVG construction so the real card appears as fast as possible.
  if (!defaultPresetWarmed && REFERENCE_CARDS[0]?.image) {
    defaultPresetWarmed = true;
    preloadCardImage(REFERENCE_CARDS[0].image, { priority: 'high' });
  }
  if (initialCard?.image && initialCard.image !== REFERENCE_CARDS[0]?.image) {
    preloadCardImage(initialCard.image, { priority: 'high' });
  }

  const initialRow = cachedEdgeFinder?.(initialCard.id) || null;

  const state = {
    tierCode: initialTierObj.code,
    viewSide: opts.initialSide || defaultView,
    activeHotspotId: initialTierObj.hotspots[0]?.id || null,
    userPhotoDataUrl: opts.userPhotoDataUrl || null,
    photoZoom: 1,
    photoPanX: 0,
    photoPanY: 0,
    showReticle: false,
    lamp: 'room',
    lens: false,
    scope: 1,
    card: initialCard,
    look: cardLook(initialCard, initialRow),
    picture: (initialCard.image && loadedImageUrls.has(initialCard.image)) ? initialCard.image : null,
    checkedDefects: new Set(),
  };

  function getTier() {
    return getConditionByCode(state.tierCode) || CONDITIONS[0];
  }

  function emitTierChange() {
    if (typeof opts.onTierChange === 'function') {
      opts.onTierChange(state.tierCode);
    }
  }

  // Shell DOM
  containerEl.innerHTML = '';
  const root = document.createElement('div');
  root.className = isModalMode ? 'cl-root is-modal' : 'cl-root';
  root.dataset.clUid = uid;
  root.style.setProperty('--cl-tier-color', initialTierObj.color);

  const fileInputId = `${uid}-photo-upload`;

  root.innerHTML = `
    ${isModalMode ? '' : `
      <header class="cl-header">
        <div>
          <h2 class="cl-title">Condition Lab</h2>
          <p class="cl-subtitle">Inspect real-card wear · NM → DMG</p>
        </div>
        <div>
          <input id="${fileInputId}" class="cl-file-input" type="file" accept="image/*" aria-label="Upload your card photo to compare" />
          <label for="${fileInputId}" class="cl-btn cl-btn-accent" data-role="upload-label">Compare photo</label>
        </div>
      </header>
      <p class="cl-upload-error" data-role="upload-error" role="alert" hidden></p>
    `}

    <!-- Condition tier rack -->
    <div class="cl-rack" role="tablist" aria-label="Card condition tiers">
      ${CONDITIONS.map((c) => `
        <button type="button" class="cl-tube-btn" role="tab" data-tier-btn="${c.code}" style="--tier:${c.color};--fill:${c.defaultMultiplier}" aria-selected="false" tabindex="-1">
          <span class="cl-tube" aria-hidden="true"><span class="cl-liquid"><i></i><i></i><i></i></span></span>
          <span class="cl-tube-text"><strong>${c.code}</strong><span>${c.shortLabel}</span><span class="cl-tube-value">${fmtMult(c.defaultMultiplier)}</span></span>
        </button>
      `).join('')}
    </div>

    <div class="cl-bench" data-role="compare-layout">
      <!-- User photo panel (shown when provided) -->
      <section class="cl-panel cl-photo-card" data-role="photo-card" hidden>
        <div class="cl-row">
          <h3 class="cl-h3">Your card</h3>
          <div class="cl-row">
            <button type="button" class="cl-btn cl-btn-sm" data-role="toggle-reticle" aria-pressed="false">Reticle</button>
            <button type="button" class="cl-btn cl-btn-sm" data-role="reset-photo">Reset</button>
            ${isModalMode ? '' : '<button type="button" class="cl-btn cl-btn-sm" data-role="remove-photo">Remove</button>'}
          </div>
        </div>
        <div class="cl-photo-viewport" data-role="photo-viewport">
          <img class="cl-photo-img" data-role="photo-img" alt="Your card photo" draggable="false" />
          <div class="cl-photo-reticle" aria-hidden="true"></div>
          <div class="cl-photo-hint" data-role="photo-hint">Double-tap zoom · Drag to pan</div>
        </div>
        <div class="cl-row cl-zoom-row">
          <input type="range" class="cl-zoom-slider" data-role="zoom-slider" min="1" max="4" step="0.1" value="1" aria-label="Photo zoom level" />
          <span class="cl-zoom-readout" data-role="zoom-readout">1.0×</span>
          <div class="cl-row cl-zoom-presets">${[1, 2, 3, 4].map((z) => `<button type="button" class="cl-btn cl-btn-sm" data-zoom-preset="${z}" aria-label="Zoom photo to ${z}x" aria-pressed="${z === 1 ? 'true' : 'false'}">${z}×</button>`).join('')}</div>
        </div>
      </section>

      <!-- Inspection stage -->
      <section class="cl-panel cl-stage-panel">
        <div class="cl-row cl-stage-bar">
          <div class="cl-segmented" role="group" aria-label="Card side">
            <button type="button" class="cl-seg-btn" data-side-btn="front">Front</button>
            <button type="button" class="cl-seg-btn" data-side-btn="back">Back</button>
            <button type="button" class="cl-seg-btn" data-side-btn="both">Both</button>
          </div>
          <div class="cl-segmented" role="group" aria-label="Lamp">
            <button type="button" class="cl-seg-btn" data-lamp="room" title="Room light"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-3.5 10.9V16h7v-2.1A6 6 0 0 0 12 3z"/></svg><span>Room</span></button>
            <button type="button" class="cl-seg-btn" data-lamp="rake" title="Angled light: reveals scratches & dents"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 5l5 4M2 11h6M4 17l5-3"/><circle cx="15" cy="12" r="4.5"/></svg><span>Angled</span></button>
            <button type="button" class="cl-seg-btn" data-lamp="map" title="Isolate wear"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12h3l2-6 4 13 2.5-7H20"/></svg><span>Wear</span></button>
          </div>
          <button type="button" class="cl-btn cl-btn-sm" data-role="lens-toggle" aria-pressed="false"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M20 20l-4.7-4.7"/></svg>Loupe</button>
        </div>

        <!-- 1-Tap Reference Card Preset Strip -->
        <div class="cl-preset-strip" data-role="preset-strip" role="group" aria-label="Reference card presets">
          ${REFERENCE_CARDS.map((p) => `
            <button type="button" class="cl-preset-btn" data-preset-id="${p.id}" aria-pressed="false">
              <span class="cl-preset-dot" style="background:${p.swatch}" aria-hidden="true"></span>
              <span class="cl-preset-meta"><strong>${escapeHtml(p.shortName)}</strong><small>${escapeHtml(p.tag)}</small></span>
            </button>
          `).join('')}
        </div>

        <div class="cl-stage" data-role="stage" data-lamp="room">
          <div class="cl-specimens-grid" data-role="specimens-grid">
            <figure class="cl-specimen-wrap" data-side="front">
              <div class="cl-card-stage" data-role="front-stage">
                <div class="cl-svg-host" data-role="front-svg"></div>
                <div class="cl-pins-host" data-role="front-pins"></div>
              </div>
              <figcaption>Front · <span data-role="front-pin-count"></span></figcaption>
            </figure>
            <figure class="cl-specimen-wrap" data-side="back">
              <div class="cl-card-stage" data-role="back-stage">
                <div class="cl-svg-host" data-role="back-svg"></div>
                <div class="cl-pins-host" data-role="back-pins"></div>
              </div>
              <figcaption>Back · <span data-role="back-pin-count"></span></figcaption>
            </figure>
          </div>
        </div>

        <div class="cl-step-group" role="group" aria-label="Step between conditions">
          <button type="button" class="cl-btn cl-btn-sm" data-role="prev-tier">← Better</button>
          <span class="cl-step-label" data-role="step-label"></span>
          <button type="button" class="cl-btn cl-btn-sm" data-role="next-tier">Worse →</button>
        </div>

        <div class="cl-row cl-card-bar">
          <div class="cl-card-id">
            <img data-role="card-thumb" alt="" hidden />
            <div><strong data-role="card-name"></strong><span data-role="card-look"></span></div>
          </div>
          <button type="button" class="cl-btn cl-btn-sm" data-role="swap-card" aria-expanded="false"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="5" width="9" height="13" rx="2"/><path d="M16 8l3 .8a1.5 1.5 0 0 1 1 1.9l-2.5 8.5a1.5 1.5 0 0 1-1.9 1l-3-.9"/></svg>Pick card</button>
        </div>
        <div class="cl-picker" data-role="picker" hidden>
          <input type="search" class="cl-search" data-role="picker-search" placeholder="Search catalog (e.g. Umbreon 215)" aria-label="Search any card" autocomplete="off" />
          <div class="cl-picker-list" data-role="picker-list"></div>
        </div>
      </section>

      <!-- Readout -->
      <section class="cl-panel cl-readout" data-role="tier-summary">
        <div class="cl-row">
          <div class="cl-row cl-tier-head"><span class="cl-tier-badge" data-role="summary-code">NM</span><h3 class="cl-h3" data-role="summary-name">Near Mint</h3></div>
          <span class="cl-worth"><strong data-role="summary-mult"></strong> NM</span>
        </div>
        <p class="cl-tier-desc" data-role="summary-desc"></p>

        <div class="cl-callout" data-role="callout" role="region" aria-live="polite" aria-label="Flaw close-up">
          <div class="cl-scope">
            <div class="cl-loupe-frame"><div data-role="loupe-svg-slot"></div><span class="cl-scale" aria-hidden="true"><i></i><span data-role="scale-label"></span></span></div>
            <div class="cl-scope-knobs" role="group" aria-label="Close-up zoom">
              <button type="button" class="cl-knob" data-role="scope-out" aria-label="Zoom out">−</button>
              <button type="button" class="cl-knob" data-role="scope-in" aria-label="Zoom in">+</button>
            </div>
          </div>
          <div class="cl-callout-body">
            <p class="cl-callout-meta"><span data-role="callout-side"></span><span data-role="callout-sev"></span></p>
            <h4 class="cl-callout-title" data-role="callout-title"></h4>
            <p class="cl-size"><span>Size</span><strong data-role="callout-size"></strong></p>
            <div data-role="callout-gauge"></div>
            <p class="cl-callout-desc" data-role="callout-desc"></p>
            <p class="cl-callout-boundary" data-role="callout-boundary"></p>
          </div>
        </div>
        <div class="cl-row cl-callout-nav">
          <button type="button" class="cl-btn cl-btn-sm" data-role="prev-pin" aria-label="Previous flaw">←</button>
          <span class="cl-callout-counter" data-role="callout-counter"></span>
          <button type="button" class="cl-btn cl-btn-sm" data-role="next-pin" aria-label="Next flaw">→</button>
        </div>
        <div class="cl-defect-strip" data-role="defect-strip" aria-label="Flaws on this card"></div>
      </section>
    </div>

    <section class="cl-panel cl-rules-card cl-notes" aria-label="Tier criteria">
      <div class="cl-rules-col is-pass">
        <h3 class="cl-h3" data-role="passes-title"></h3>
        <ul data-role="passes-list"></ul>
      </div>
      <div class="cl-rules-col is-fail">
        <h3 class="cl-h3">Drops tier</h3>
        <ul data-role="disqualifies-list"></ul>
      </div>
    </section>

    <!-- Checklist -->
    <section class="cl-panel cl-wizard-panel" data-role="wizard-section">
      <div class="cl-row cl-wizard-head">
        <div><h3 class="cl-h3">Grade your card</h3><p class="cl-subtitle">Check visible flaws — rounds conservatively.</p></div>
        <button type="button" class="cl-btn cl-btn-sm" data-role="wizard-reset">Clear</button>
      </div>
      <div class="cl-wizard-cats">
        ${WIZARD_CATEGORIES.map((cat) => `
          <div class="cl-wizard-cat" role="group" aria-labelledby="${uid}-cat-${cat.id}">
            <h4 id="${uid}-cat-${cat.id}" class="cl-wizard-cat-title">${escapeHtml(cat.title)}</h4>
            <div class="cl-check-list">
              ${cat.items.map((item) => `
                <label class="cl-check-item" style="--tier:${getConditionByCode(item.cap).color}" data-check-wrap="${item.id}">
                  <input type="checkbox" value="${item.id}" data-check-input="${item.id}" />
                  <span class="cl-check-text"><span>${escapeHtml(item.label)}</span><small>${escapeHtml(item.hint)}</small></span>
                  <span class="cl-check-cap">${item.cap}</span>
                </label>`).join('')}
            </div>
          </div>`).join('')}
      </div>
      <div class="cl-wizard-result" data-role="wizard-result" role="status" aria-live="polite">
        <div class="cl-rec-badge" data-role="rec-badge"><span data-role="rec-code">NM</span><small data-role="rec-mult">100%</small></div>
        <div class="cl-rec-copy"><strong data-role="rec-title"></strong><p data-role="rec-reason"></p></div>
        <button type="button" class="cl-btn cl-btn-accent" data-role="apply-recommended">Show NM</button>
      </div>
    </section>

    <!-- Condition limits table -->
    <section class="cl-panel cl-limits-panel">
      <div class="cl-section-head">
        <h3 class="cl-h3">Condition limits</h3>
        <p class="cl-subtitle">Max per tier (<a href="${LIMITS_SOURCE}" target="_blank" rel="noopener noreferrer">TCGplayer standard</a>).</p>
      </div>
      <div class="cl-matrix-scroll">
        <table class="cl-matrix">
          <thead><tr><th scope="col">Flaw</th>${CONDITIONS.map((c) => `<th scope="col" data-matrix-col="${c.code}"><button type="button" class="cl-matrix-tier-btn" data-matrix-tier="${c.code}" style="--tier:${c.color}" aria-label="Select ${escapeHtml(c.label)} (${c.code})" aria-pressed="false">${c.code}</button></th>`).join('')}</tr></thead>
          <tbody>${MATRIX_ROWS.map((row) => `<tr><th scope="row">${escapeHtml(row.category)}${row.hint ? `<small>${row.hint}</small>` : ''}</th>${CONDITIONS.map((c) => `<td data-matrix-col="${c.code}">${escapeHtml(row[c.code])}</td>`).join('')}</tr>`).join('')}</tbody>
        </table>
      </div>
    </section>
  `;

  containerEl.appendChild(root);

  // Cached element references (zero repeated root.querySelectorAll in hot paths)
  const q = (sel) => root.querySelector(sel);
  const qa = (sel) => Array.from(root.querySelectorAll(sel));

  const els = {
    summaryCode: q('[data-role="summary-code"]'),
    summaryName: q('[data-role="summary-name"]'),
    summaryMult: q('[data-role="summary-mult"]'),
    summaryDesc: q('[data-role="summary-desc"]'),
    passesList: q('[data-role="passes-list"]'),
    disqualifiesList: q('[data-role="disqualifies-list"]'),
    prevTier: q('[data-role="prev-tier"]'),
    nextTier: q('[data-role="next-tier"]'),
    stepLabel: q('[data-role="step-label"]'),
    compareLayout: q('[data-role="compare-layout"]'),
    photoCard: q('[data-role="photo-card"]'),
    photoViewport: q('[data-role="photo-viewport"]'),
    photoImg: q('[data-role="photo-img"]'),
    photoHint: q('[data-role="photo-hint"]'),
    zoomSlider: q('[data-role="zoom-slider"]'),
    zoomReadout: q('[data-role="zoom-readout"]'),
    toggleReticle: q('[data-role="toggle-reticle"]'),
    resetPhoto: q('[data-role="reset-photo"]'),
    removePhoto: q('[data-role="remove-photo"]'),
    fileInput: q(`#${fileInputId}`),
    uploadError: q('[data-role="upload-error"]'),
    specimensGrid: q('[data-role="specimens-grid"]'),
    frontStage: q('[data-role="front-stage"]'),
    backStage: q('[data-role="back-stage"]'),
    frontSvg: q('[data-role="front-svg"]'),
    backSvg: q('[data-role="back-svg"]'),
    frontPins: q('[data-role="front-pins"]'),
    backPins: q('[data-role="back-pins"]'),
    frontPinCount: q('[data-role="front-pin-count"]'),
    backPinCount: q('[data-role="back-pin-count"]'),
    presetStrip: q('[data-role="preset-strip"]'),
    defectStrip: q('[data-role="defect-strip"]'),
    loupeSvgSlot: q('[data-role="loupe-svg-slot"]'),
    calloutSide: q('[data-role="callout-side"]'),
    calloutSev: q('[data-role="callout-sev"]'),
    calloutTitle: q('[data-role="callout-title"]'),
    calloutDesc: q('[data-role="callout-desc"]'),
    calloutSize: q('[data-role="callout-size"]'),
    calloutGauge: q('[data-role="callout-gauge"]'),
    scaleLabel: q('[data-role="scale-label"]'),
    scaleWrap: q('[data-role="scale-label"]')?.parentElement,
    scopeIn: q('[data-role="scope-in"]'),
    scopeOut: q('[data-role="scope-out"]'),
    stage: q('[data-role="stage"]'),
    lensToggle: q('[data-role="lens-toggle"]'),
    cardThumb: q('[data-role="card-thumb"]'),
    cardName: q('[data-role="card-name"]'),
    cardLookText: q('[data-role="card-look"]'),
    swapCard: q('[data-role="swap-card"]'),
    picker: q('[data-role="picker"]'),
    pickerSearch: q('[data-role="picker-search"]'),
    pickerList: q('[data-role="picker-list"]'),
    passesTitle: q('[data-role="passes-title"]'),
    calloutBoundary: q('[data-role="callout-boundary"]'),
    calloutCounter: q('[data-role="callout-counter"]'),
    prevPin: q('[data-role="prev-pin"]'),
    nextPin: q('[data-role="next-pin"]'),
    wizardReset: q('[data-role="wizard-reset"]'),
    wizardResult: q('[data-role="wizard-result"]'),
    recBadge: q('[data-role="rec-badge"]'),
    recCode: q('[data-role="rec-code"]'),
    recMult: q('[data-role="rec-mult"]'),
    recTitle: q('[data-role="rec-title"]'),
    recReason: q('[data-role="rec-reason"]'),
    applyRecommended: q('[data-role="apply-recommended"]'),
  };

  const rackEl = q('.cl-rack');
  const tierBtns = qa('[data-tier-btn]');
  const sideBtns = qa('[data-side-btn]');
  const lampBtns = qa('button[data-lamp]');
  const presetBtns = qa('[data-preset-id]');
  const zoomPresetBtns = qa('[data-zoom-preset]');
  const matrixTierBtns = qa('[data-matrix-tier]');
  const matrixEl = q('.cl-matrix');
  const matrixColsByTier = new Map(TIER_ORDER.map((c) => [c, qa(`[data-matrix-col="${c}"]`)]));
  const checkWraps = qa('[data-check-wrap]');
  const checkInputs = qa('[data-check-input]');
  let activeMatrixTier = null;

  els.cardThumb.onerror = () => {
    els.cardThumb.hidden = true;
  };

  // ── Persistent SVG instances (in-place wear-layer swaps: zero card-image / Poké Ball rebuilds!) ──
  const stageSvgs = { front: null, back: null }; // { svg, clipPath, borderPath, layersHost, activeTier, idPrefix }
  const loupeSvgs = { front: null, back: null }; // { svg, clipPath, borderPath, layersHost, ruler, activeTier, idPrefix }

  let activePinEl = null;
  let activeChipEl = null;
  let pinMap = new Map();
  let chipMap = new Map();
  let pickerItems = [];

  // Reusable per-side magnifier lens state
  const lensMap = {
    front: { el: null, handle: null, faceKey: '', rect: null, rafId: 0, pending: null },
    back: { el: null, handle: null, faceKey: '', rect: null, rafId: 0, pending: null },
  };

  function isFrontShiny() {
    const a = state.look.foil?.area;
    return a === 'around' || a === 'all';
  }

  function makeSvgHandle(svg, idPrefix, tierCode) {
    return {
      svg,
      idPrefix,
      clipPath: svg.querySelector('.sp-clip-path'),
      borderPath: svg.querySelector('.sp-border-path'),
      layersHost: svg.querySelector('.sp-wear-layers'),
      ruler: svg.querySelector('.sp-ruler'),
      activeTier: tierCode,
      mountedTiers: new Map([[tierCode, svg.querySelector(`.sp-tier-wear[data-wear-tier="${tierCode}"]`)]]),
    };
  }

  function switchSvgTier(handle, side, tierCode, label = '') {
    if (!handle) return;
    if (label) handle.svg.setAttribute('aria-label', label);
    if (handle.activeTier === tierCode) return;
    const shape = cardOutlinePath(tierCode, side);
    if (handle.clipPath) handle.clipPath.setAttribute('d', shape);
    if (handle.borderPath) handle.borderPath.setAttribute('d', shape);

    const prevLayer = handle.mountedTiers.get(handle.activeTier);
    if (prevLayer) prevLayer.setAttribute('display', 'none');

    let nextLayer = handle.mountedTiers.get(tierCode);
    if (!nextLayer && handle.layersHost) {
      const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
      g.setAttribute('class', 'sp-tier-wear');
      g.setAttribute('data-wear-tier', tierCode);
      g.innerHTML = tierWearSvg(tierCode, side, {
        shiny: side === 'front' && isFrontShiny(),
        idPrefix: handle.idPrefix,
      });
      handle.layersHost.appendChild(g);
      handle.mountedTiers.set(tierCode, g);
      nextLayer = g;
    } else if (nextLayer) {
      nextLayer.removeAttribute('display');
    }
    handle.activeTier = tierCode;
  }

  function invalidateFrontCaches() {
    stageSvgs.front = null;
    loupeSvgs.front = null;
    lensMap.front.faceKey = '';
  }

  function ensureStageSvg(side, tier) {
    let handle = stageSvgs[side];
    const label = `${tier.label} card, ${side}`;
    if (!handle) {
      const idPrefix = `${uid}-${side[0]}s`;
      const svg = parseSvgNode(specimenSvg({
        tier: tier.code,
        side,
        look: state.look,
        image: side === 'front' ? state.picture : null,
        label,
        idPrefix,
      }));
      handle = makeSvgHandle(svg, idPrefix, tier.code);
      stageSvgs[side] = handle;
      const host = side === 'front' ? els.frontSvg : els.backSvg;
      host.replaceChildren(svg);
    } else {
      switchSvgTier(handle, side, tier.code, label);
    }
    return handle;
  }

  function ensureLoupeSvg(side, tier) {
    let handle = loupeSvgs[side];
    if (!handle) {
      const idPrefix = `${uid}-${side[0]}l`;
      const svg = parseSvgNode(specimenSvg({
        tier: tier.code,
        side,
        look: state.look,
        image: side === 'front' ? state.picture : null,
        focus: { x: 315, y: 440, size: 240 },
        label: `${tier.label} close-up`,
        idPrefix,
        withRulerSlot: true,
      }));
      handle = makeSvgHandle(svg, idPrefix, tier.code);
      loupeSvgs[side] = handle;
    } else {
      switchSvgTier(handle, side, tier.code);
    }
    return handle;
  }

  function applyTier(code, { notifyParent = false } = {}) {
    const target = getConditionByCode(code);
    if (!target) return;
    if (state.tierCode === target.code && !notifyParent) return;
    state.tierCode = target.code;
    state.activeHotspotId = target.hotspots[0]?.id || null;
    state.scope = 1;
    hideLens();
    updateTierView();
    emitTierChange();
    if (notifyParent && typeof opts.onApplyTier === 'function') {
      opts.onApplyTier(target.code);
    }
  }

  function selectHotspot(hotspotId, { autoSwitchSide = true } = {}) {
    const tier = getTier();
    const hs = tier.hotspots.find((h) => h.id === hotspotId);
    if (!hs) return;
    state.activeHotspotId = hs.id;
    state.scope = 1;
    if (autoSwitchSide && state.viewSide !== 'both' && state.viewSide !== hs.side) {
      state.viewSide = hs.side;
      updateSideToggleUi();
    }
    updateHotspotUi();
  }

  function updateSideToggleUi() {
    els.specimensGrid.classList.remove('view-front', 'view-back', 'view-both');
    els.specimensGrid.classList.add(`view-${state.viewSide}`);
    for (const btn of sideBtns) {
      const active = btn.dataset.sideBtn === state.viewSide;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
    lensMap.front.rect = null;
    lensMap.back.rect = null;
  }

  function updatePresetStripUi() {
    const curId = state.card?.id || '';
    for (const btn of presetBtns) {
      const active = btn.dataset.presetId === curId;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
  }

  function updateCardIdentityUi() {
    const c = state.card;
    els.cardName.textContent = c ? `${c.name} ${c.serial || ''}`.trim() : 'Reference card';
    els.cardLookText.textContent = c ? [c.setName, state.look.label].filter(Boolean).join(' · ') : state.look.label;
    els.cardThumb.hidden = !state.picture;
    if (state.picture && els.cardThumb.src !== state.picture) {
      els.cardThumb.src = state.picture;
    }
    updatePresetStripUi();
  }

  /** Fast O(1) pin highlight + zero-rebuild loupe viewBox update. */
  function updateHotspotUi() {
    const tier = getTier();
    const list = tier.hotspots;
    let idx = list.findIndex((h) => h.id === state.activeHotspotId);
    if (idx < 0) {
      idx = 0;
      state.activeHotspotId = list[0]?.id || null;
    }
    const active = list[idx];
    if (!active) return;

    if (activePinEl) {
      activePinEl.classList.remove('is-active');
      activePinEl.setAttribute('aria-pressed', 'false');
    }
    const nextPin = pinMap.get(active.id) || null;
    if (nextPin) {
      nextPin.classList.add('is-active');
      nextPin.setAttribute('aria-pressed', 'true');
    }
    activePinEl = nextPin;

    if (activeChipEl) {
      activeChipEl.classList.remove('is-active');
      activeChipEl.setAttribute('aria-pressed', 'false');
    }
    const nextChip = chipMap.get(active.id) || null;
    if (nextChip) {
      nextChip.classList.add('is-active');
      nextChip.setAttribute('aria-pressed', 'true');
    }
    activeChipEl = nextChip;

    updateScope(active, tier);
    els.calloutSide.textContent = active.side === 'front' ? 'Front' : 'Back';
    els.calloutSev.textContent = active.severity;
    els.calloutTitle.textContent = active.title;
    els.calloutSize.textContent = active.size;
    els.calloutGauge.innerHTML = gaugeHtml(CLOSEUPS[active.id]?.gauge);
    els.calloutDesc.textContent = active.description;
    els.calloutBoundary.innerHTML = `<strong>Tier Boundary</strong> ${escapeHtml(active.boundary)}`;
    els.calloutCounter.textContent = `${idx + 1} / ${list.length}`;
  }

  /** Updates cached loupe SVG viewBox & 2-path ruler directly — zero SVG rebuild on pin click or zoom! */
  function updateScope(hs, tier) {
    const extra = CLOSEUPS[hs.id] || {};
    const span = Math.max(5, Math.min(63, (extra.span || 24) * state.scope));
    const size = span * 10;
    const [x1, y1, x2, y2] = extra.line || [];
    const mid = extra.line ? [(x1 + x2) / 2, (y1 + y2) / 2] : [hs.x * 6.3, hs.y * 8.8];
    const x = extra.line ? mid[0] * 0.6 + hs.x * 6.3 * 0.4 : mid[0];
    const y = extra.line ? mid[1] * 0.6 + hs.y * 8.8 * 0.4 : mid[1];

    const entry = ensureLoupeSvg(hs.side, tier);
    if (els.loupeSvgSlot.firstElementChild !== entry.svg) {
      els.loupeSvgSlot.replaceChildren(entry.svg);
    }
    const vx = Math.round((x - size / 2) * 10) / 10;
    const vy = Math.round((y - size / 2) * 10) / 10;
    const vs = Math.round(size * 10) / 10;
    entry.svg.setAttribute('viewBox', `${vx} ${vy} ${vs} ${vs}`);
    entry.svg.setAttribute('aria-label', `${hs.title}, close-up`);
    if (entry.ruler) {
      entry.ruler.innerHTML = extra.line ? rulerMarkup(extra.line, size) : '';
    }

    const bar = [1, 2, 5, 10, 20].find((mm) => mm / span > 0.14) || 20;
    els.scaleLabel.textContent = `${bar} mm`;
    els.scaleWrap?.style.setProperty('--bar', `${(bar / span) * 100}%`);
    els.scopeIn.disabled = span <= 5;
    els.scopeOut.disabled = span >= 63;
  }

  function gaugeHtml(gauge) {
    if (!gauge) return '';
    const [label, value, stops, unit] = gauge;
    const codes = ['NM', 'LP', 'MP', 'HP'];
    let zone = stops.findIndex((s) => value <= s);
    if (zone < 0) zone = 3;
    const from = zone ? stops[zone - 1] : 0;
    const to = stops[zone] ?? Math.max(value * 1.3, from * 1.6);
    const at = (zone + Math.min(0.94, Math.max(0.06, (value - from) / (to - from || 1)))) * 25;
    return `<div class="cl-gauge" role="img" aria-label="${escapeHtml(label)}: ${value} ${unit}, in the ${codes[zone]} range"><span class="cl-gauge-label">${escapeHtml(label)}: <strong>${value} ${unit}</strong></span><div class="cl-gauge-bar">${codes.map((c, i) => `<span class="${i === zone ? 'is-on' : ''}" style="--tier:${getConditionByCode(c).color}">${c}</span>`).join('')}<i style="left:${at.toFixed(1)}%"></i></div><div class="cl-gauge-stops">${stops.map((s) => `<span>${s}</span>`).join('')}</div></div>`;
  }

  // ── Active card loading (real TCGdex image + card-edges.bin.gz border look) ──
  function refreshFrontStageAndLoupe() {
    invalidateFrontCaches();
    updateCardIdentityUi();
    const tier = getTier();
    ensureStageSvg('front', tier);
    const active = tier.hotspots.find((h) => h.id === state.activeHotspotId) || tier.hotspots[0];
    if (active && active.side === 'front') {
      updateScope(active, tier);
    }
  }

  function loadCardResources(target) {
    // 1. Load real card image smoothly (with cached/in-flight fast-path + graceful fallback on error)
    if (target.image && !failedImageUrls.has(target.image)) {
      if (loadedImageUrls.has(target.image)) {
        if (state.picture !== target.image && state.card === target && root.isConnected) {
          state.picture = target.image;
          refreshFrontStageAndLoupe();
        }
      } else {
        preloadCardImage(target.image, { priority: 'high' }).then((ok) => {
          if (!ok || state.card !== target || !root.isConnected) return;
          state.picture = target.image;
          refreshFrontStageAndLoupe();
        });
      }
    }

    // 2. Resolve true border family & edge/body color from card-edges.bin.gz
    if (cachedEdgeFinder) {
      const row = cachedEdgeFinder(target.id);
      if (row) {
        const nextLook = cardLook(target, row);
        if (lookSignature(nextLook) !== lookSignature(state.look)) {
          state.look = nextLook;
          refreshFrontStageAndLoupe();
        }
      }
      return;
    }

    loadCardEdges().then((find) => {
      if (!find) return;
      cachedEdgeFinder = find;
      if (state.card !== target || !root.isConnected) return;
      const row = find(target.id);
      if (!row) return;
      const nextLook = cardLook(target, row);
      if (lookSignature(nextLook) !== lookSignature(state.look) || nextLook.label !== state.look.label) {
        state.look = nextLook;
        refreshFrontStageAndLoupe();
      }
    }).catch(() => {});
  }

  async function setCard(card) {
    const target = card || REFERENCE_CARDS[0];
    const prevFrontKey = `${state.picture || ''}|${lookSignature(state.look)}`;
    state.card = target;
    const row = cachedEdgeFinder?.(target.id) || null;
    state.look = cardLook(target, row);
    state.picture = (target.image && loadedImageUrls.has(target.image)) ? target.image : null;

    const nextFrontKey = `${state.picture || ''}|${lookSignature(state.look)}`;
    if (nextFrontKey !== prevFrontKey) {
      refreshFrontStageAndLoupe();
    } else {
      updateCardIdentityUi();
    }
    loadCardResources(target);
  }

  function renderPicker() {
    const query = els.pickerSearch.value.trim();
    const mine = (opts.getCards?.() || []).slice(0, 12);
    const found = query.length > 1 ? (opts.searchCards?.(query) || []).slice(0, 12) : [];
    pickerItems = query.length > 1 ? found : [...REFERENCE_CARDS, ...mine.filter((c) => !REFERENCE_BY_ID.has(c.id))];

    const online = isOnline();
    const button = (c, i) => {
      const showImg = Boolean(c.image && online && !failedImageUrls.has(c.image));
      return `
      <button type="button" class="cl-pick" data-pick="${i}">
        ${showImg ? `<img src="${escapeHtml(c.image)}" alt="" loading="lazy" />` : '<span class="cl-pick-blank"></span>'}
        <span><strong>${escapeHtml(c.name)}</strong><small>${escapeHtml([c.serial, c.setName].filter(Boolean).join(' · '))}</small></span>
      </button>`;
    };

    els.pickerList.innerHTML = pickerItems.length
      ? pickerItems.map(button).join('')
      : '<p class="cl-subtitle">No match. Try name + number (e.g. Charizard 4).</p>';

    for (const img of els.pickerList.querySelectorAll('img')) {
      img.addEventListener('error', () => {
        const failedSrc = img.getAttribute('src');
        if (failedSrc) addBoundedUrl(failedImageUrls, failedSrc);
        const blank = document.createElement('span');
        blank.className = 'cl-pick-blank';
        img.replaceWith(blank);
      }, { once: true });
    }
  }

  function togglePicker(open) {
    els.picker.hidden = !open;
    els.swapCard.setAttribute('aria-expanded', String(open));
    if (open) renderPicker();
  }

  // ── 60 FPS GPU-composited Magnifier Lens (zero layout thrash) ─────────────
  const LENS_ZOOM = 3.2;
  const LENS_RADIUS = 84;
  const LENS_SPAN = Math.round((630 / LENS_ZOOM) * 10) / 10;

  function ensureLens(stageEl, side) {
    const entry = lensMap[side];
    const desiredFaceKey = side === 'front'
      ? `${state.picture || ''}|${lookSignature(state.look)}`
      : 'back';

    if (!entry.el) {
      const lensEl = document.createElement('div');
      lensEl.className = 'cl-lens';
      lensEl.hidden = true;
      stageEl.appendChild(lensEl);
      entry.el = lensEl;
    }
    if (!entry.handle || entry.faceKey !== desiredFaceKey) {
      const idPrefix = `${uid}-ln-${side[0]}`;
      const svg = parseSvgNode(specimenSvg({
        tier: state.tierCode,
        side,
        look: state.look,
        image: side === 'front' ? state.picture : null,
        focus: { x: 315, y: 440, size: LENS_SPAN },
        idPrefix,
      }));
      entry.el.replaceChildren(svg);
      entry.handle = makeSvgHandle(svg, idPrefix, state.tierCode);
      entry.faceKey = desiredFaceKey;
    } else {
      switchSvgTier(entry.handle, side, state.tierCode);
    }
    return entry;
  }

  function flushLens(stageEl, side) {
    const entry = lensMap[side];
    entry.rafId = 0;
    const p = entry.pending;
    if (!p || !state.lens) return;
    const box = entry.rect || (entry.rect = stageEl.getBoundingClientRect());
    const x = (p.clientX - box.left) / (box.width || 1);
    const y = (p.clientY - box.top) / (box.height || 1);
    if (x < 0 || y < 0 || x > 1 || y > 1) {
      if (entry.el) entry.el.hidden = true;
      return;
    }
    ensureLens(stageEl, side);
    const lift = p.pointerType === 'touch' ? 92 : 0;
    const tx = Math.round((x * box.width - LENS_RADIUS) * 10) / 10;
    const ty = Math.round((y * box.height - LENS_RADIUS - lift) * 10) / 10;
    const vx = Math.round((x * 630 - LENS_SPAN / 2) * 10) / 10;
    const vy = Math.round((y * 880 - LENS_SPAN / 2) * 10) / 10;

    entry.el.hidden = false;
    entry.el.style.transform = `translate3d(${tx}px, ${ty}px, 0)`;
    entry.handle.svg.setAttribute('viewBox', `${vx} ${vy} ${LENS_SPAN} ${LENS_SPAN}`);
  }

  function moveLens(stageEl, side, e) {
    if (!state.lens || e.target.closest('.cl-hotspot-pin')) return hideLens();
    const entry = lensMap[side];
    if (!entry.rect || e.type === 'pointerdown' || e.type === 'pointerenter') {
      entry.rect = stageEl.getBoundingClientRect();
    }
    entry.pending = { clientX: e.clientX, clientY: e.clientY, pointerType: e.pointerType };
    if (!entry.rafId) {
      entry.rafId = requestAnimationFrame(() => flushLens(stageEl, side));
    }
  }

  function hideLens() {
    for (const side of ['front', 'back']) {
      const entry = lensMap[side];
      if (entry.rafId) {
        cancelAnimationFrame(entry.rafId);
        entry.rafId = 0;
      }
      entry.pending = null;
      entry.rect = null;
      if (entry.el) entry.el.hidden = true;
    }
  }

  function updatePhotoTransform() {
    const zoomed = state.photoZoom > 1.01;
    const vw = els.photoViewport?.clientWidth || 280;
    const vh = els.photoViewport?.clientHeight || 390;
    const maxPanX = Math.max(0, (state.photoZoom - 1) * vw * 0.5);
    const maxPanY = Math.max(0, (state.photoZoom - 1) * vh * 0.5);
    state.photoPanX = Math.max(-maxPanX, Math.min(maxPanX, state.photoPanX));
    state.photoPanY = Math.max(-maxPanY, Math.min(maxPanY, state.photoPanY));
    els.photoViewport?.classList.toggle('is-zoomed', zoomed);
    els.photoImg.style.transform =
      `translate3d(calc(-50% + ${state.photoPanX.toFixed(1)}px), calc(-50% + ${state.photoPanY.toFixed(1)}px), 0) scale(${state.photoZoom.toFixed(2)})`;
    els.zoomSlider.value = String(state.photoZoom);
    els.zoomReadout.textContent = `${state.photoZoom.toFixed(1)}×`;
    els.photoHint.hidden = state.photoZoom > 1.05;
    for (const btn of zoomPresetBtns) {
      const z = parseFloat(btn.dataset.zoomPreset) || 1;
      const active = Math.abs(state.photoZoom - z) < 0.05;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
  }

  function updatePhotoVisibility() {
    const hasPhoto = Boolean(state.userPhotoDataUrl);
    els.compareLayout.classList.toggle('has-photo', hasPhoto);
    els.photoCard.hidden = !hasPhoto;
    if (!hasPhoto) {
      state.userPhotoDataUrl = null;
      els.photoImg.onerror = null;
      els.photoImg.removeAttribute('src');
    } else if (els.photoImg.src !== state.userPhotoDataUrl) {
      els.photoImg.onerror = () => {
        state.userPhotoDataUrl = null;
        els.photoImg.onerror = null;
        els.photoImg.removeAttribute('src');
        els.photoCard.hidden = true;
        els.compareLayout.classList.remove('has-photo');
      };
      els.photoImg.src = state.userPhotoDataUrl;
    }
    updatePhotoTransform();
  }

  function updateWizardUi() {
    const res = evaluateChecklist(state.checkedDefects);
    const tierObj = getConditionByCode(res.tier) || CONDITIONS[0];
    els.wizardResult.style.setProperty('--rec-color', tierObj.color);
    els.recCode.textContent = tierObj.code;
    els.recMult.textContent = fmtMult(tierObj.defaultMultiplier);
    els.recTitle.textContent = `${tierObj.label} (${tierObj.code})`;
    els.recReason.textContent = res.reason;
    els.applyRecommended.textContent = `${isModalMode ? 'Use' : 'Show'} ${tierObj.code}`;
    els.applyRecommended.dataset.targetTier = tierObj.code;

    for (const wrap of checkWraps) {
      wrap.classList.toggle('is-checked', state.checkedDefects.has(wrap.dataset.checkWrap));
    }
  }

  function renderPins(pinsHost, side, tier) {
    const list = tier.hotspots.filter((h) => h.side === side);
    pinsHost.innerHTML = list.map((h) => `
      <button type="button"
        class="cl-hotspot-pin"
        style="left:${h.px ?? h.x}%;top:${h.py ?? h.y}%;--tier:${tier.color}"
        data-hotspot-id="${h.id}"
        aria-label="Inspect flaw ${h.num}: ${escapeHtml(h.title)}"
        aria-pressed="false">${h.num}</button>
    `).join('');
    for (const pin of pinsHost.children) {
      pinMap.set(pin.dataset.hotspotId, pin);
    }
    return list.length;
  }

  function updateTierView() {
    const tier = getTier();
    const idx = TIER_RANK[tier.code];
    els.summaryCode.style.setProperty('--cl-tier-color', tier.color);
    els.defectStrip.style.setProperty('--cl-tier-color', tier.color);
    matrixEl?.style.setProperty('--cl-tier-color', tier.color);

    for (const btn of tierBtns) {
      const active = btn.dataset.tierBtn === tier.code;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
      btn.setAttribute('tabindex', active ? '0' : '-1');
    }

    for (const btn of matrixTierBtns) {
      const active = btn.dataset.matrixTier === tier.code;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }

    // Summary readout
    els.summaryCode.textContent = tier.code;
    els.summaryName.textContent = tier.label;
    els.summaryMult.textContent = fmtMult(tier.defaultMultiplier);
    els.passesTitle.textContent = `Passes ${tier.code}`;
    els.summaryDesc.textContent = tier.summary;
    els.passesList.innerHTML = tier.passes.map((p) => `<li>${escapeHtml(p)}</li>`).join('');
    els.disqualifiesList.innerHTML = tier.disqualifies.map((d) => `<li>${escapeHtml(d)}</li>`).join('');

    // Step controls
    els.prevTier.disabled = idx <= 0;
    els.nextTier.disabled = idx >= TIER_ORDER.length - 1;
    els.stepLabel.textContent = `${tier.code} · ${tier.label}`;

    // Front + Back persistent SVG specimens (in-place wear-layer switch, zero image re-decode!)
    ensureStageSvg('front', tier);
    ensureStageSvg('back', tier);

    pinMap.clear();
    activePinEl = null;
    const frontCount = renderPins(els.frontPins, 'front', tier);
    const backCount = renderPins(els.backPins, 'back', tier);
    els.frontPinCount.textContent = `${frontCount} flaw${frontCount === 1 ? '' : 's'}`;
    els.backPinCount.textContent = `${backCount} flaw${backCount === 1 ? '' : 's'}`;

    // Quick-select defect chips
    chipMap.clear();
    activeChipEl = null;
    els.defectStrip.innerHTML = tier.hotspots.map((h) => `
      <button type="button" class="cl-defect-chip" data-hotspot-id="${h.id}" aria-pressed="false">
        <span class="cl-defect-chip-num">${h.num}</span>
        <span>${escapeHtml(h.title)}</span>
      </button>
    `).join('');
    for (const chip of els.defectStrip.children) {
      chipMap.set(chip.dataset.hotspotId, chip);
    }

    // Matrix highlight (O(1) column toggle)
    if (activeMatrixTier !== tier.code) {
      if (activeMatrixTier) {
        for (const cell of matrixColsByTier.get(activeMatrixTier) || []) cell.classList.remove('is-active-col');
      }
      for (const cell of matrixColsByTier.get(tier.code) || []) cell.classList.add('is-active-col');
      activeMatrixTier = tier.code;
    }

    updateSideToggleUi();
    updateHotspotUi();
  }

  // ── Event bindings (delegated where dynamic) ──────────────────────────────
  for (const btn of tierBtns) {
    btn.addEventListener('click', () => applyTier(btn.dataset.tierBtn));
  }

  if (rackEl) {
    rackEl.addEventListener('keydown', (e) => {
      const currentBtn = e.target.closest('[data-tier-btn]');
      if (!currentBtn) return;
      const curIdx = tierBtns.indexOf(currentBtn);
      if (curIdx < 0) return;
      let nextIdx = -1;
      if (e.key === 'ArrowRight') nextIdx = (curIdx + 1) % tierBtns.length;
      else if (e.key === 'ArrowLeft') nextIdx = (curIdx - 1 + tierBtns.length) % tierBtns.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = tierBtns.length - 1;
      if (nextIdx < 0) return;
      e.preventDefault();
      const targetBtn = tierBtns[nextIdx];
      applyTier(targetBtn.dataset.tierBtn);
      targetBtn.focus();
    });
  }

  for (const btn of matrixTierBtns) {
    btn.addEventListener('click', () => applyTier(btn.dataset.matrixTier));
  }

  for (const btn of sideBtns) {
    btn.addEventListener('click', () => {
      state.viewSide = btn.dataset.sideBtn;
      updateSideToggleUi();
    });
  }

  function updateLamp() {
    root.dataset.lamp = state.lamp;
    els.stage.dataset.lamp = state.lamp;
    for (const btn of lampBtns) {
      const on = btn.dataset.lamp === state.lamp;
      btn.classList.toggle('is-active', on);
      btn.setAttribute('aria-pressed', String(on));
    }
  }
  for (const btn of lampBtns) {
    btn.addEventListener('click', () => {
      state.lamp = btn.dataset.lamp;
      updateLamp();
    });
  }

  // Delegated pin clicks (front + back) & defect chips — never rebuilds stage SVG!
  els.frontPins.addEventListener('click', (e) => {
    const pin = e.target.closest('.cl-hotspot-pin');
    if (pin) selectHotspot(pin.dataset.hotspotId, { autoSwitchSide: false });
  });
  els.backPins.addEventListener('click', (e) => {
    const pin = e.target.closest('.cl-hotspot-pin');
    if (pin) selectHotspot(pin.dataset.hotspotId, { autoSwitchSide: false });
  });
  els.defectStrip.addEventListener('click', (e) => {
    const chip = e.target.closest('.cl-defect-chip');
    if (chip) selectHotspot(chip.dataset.hotspotId, { autoSwitchSide: true });
  });

  // 1-Tap Reference Card Preset Strip
  els.presetStrip.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-preset-id]');
    if (!btn) return;
    const preset = REFERENCE_BY_ID.get(btn.dataset.presetId);
    if (preset) setCard(preset);
  });

  // Catalog/Portfolio picker delegation
  els.pickerList.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-pick]');
    if (!btn) return;
    const picked = pickerItems[Number(btn.dataset.pick)];
    if (picked) setCard(picked);
    togglePicker(false);
  });

  els.scopeIn.addEventListener('click', () => {
    state.scope *= 0.62;
    const tier = getTier();
    const active = tier.hotspots.find((h) => h.id === state.activeHotspotId) || tier.hotspots[0];
    if (active) updateScope(active, tier);
  });
  els.scopeOut.addEventListener('click', () => {
    state.scope /= 0.62;
    const tier = getTier();
    const active = tier.hotspots.find((h) => h.id === state.activeHotspotId) || tier.hotspots[0];
    if (active) updateScope(active, tier);
  });

  els.lensToggle.addEventListener('click', () => {
    state.lens = !state.lens;
    els.lensToggle.classList.toggle('is-active', state.lens);
    els.lensToggle.setAttribute('aria-pressed', String(state.lens));
    els.stage.classList.toggle('has-lens', state.lens);
    if (!state.lens) hideLens();
  });

  for (const [stageEl, side] of [[els.frontStage, 'front'], [els.backStage, 'back']]) {
    stageEl.addEventListener('pointerenter', (e) => moveLens(stageEl, side, e));
    stageEl.addEventListener('pointermove', (e) => moveLens(stageEl, side, e));
    stageEl.addEventListener('pointerdown', (e) => moveLens(stageEl, side, e));
    stageEl.addEventListener('pointerleave', hideLens);
    stageEl.addEventListener('pointercancel', hideLens);
  }

  els.swapCard.hidden = !opts.getCards && !opts.searchCards;
  els.swapCard.addEventListener('click', () => togglePicker(els.picker.hidden));
  els.pickerSearch.addEventListener('input', renderPicker);

  els.prevTier.addEventListener('click', () => {
    const idx = TIER_RANK[state.tierCode];
    if (idx > 0) applyTier(TIER_ORDER[idx - 1]);
  });
  els.nextTier.addEventListener('click', () => {
    const idx = TIER_RANK[state.tierCode];
    if (idx < TIER_ORDER.length - 1) applyTier(TIER_ORDER[idx + 1]);
  });

  els.prevPin.addEventListener('click', () => {
    const list = getTier().hotspots;
    if (!list.length) return;
    const idx = list.findIndex((h) => h.id === state.activeHotspotId);
    selectHotspot(list[(idx - 1 + list.length) % list.length].id, { autoSwitchSide: true });
  });
  els.nextPin.addEventListener('click', () => {
    const list = getTier().hotspots;
    if (!list.length) return;
    const idx = list.findIndex((h) => h.id === state.activeHotspotId);
    selectHotspot(list[(idx + 1) % list.length].id, { autoSwitchSide: true });
  });

  // Photo zoom + drag/touch pan
  els.zoomSlider.addEventListener('input', () => {
    state.photoZoom = parseFloat(els.zoomSlider.value) || 1;
    if (state.photoZoom <= 1.02) {
      state.photoPanX = 0;
      state.photoPanY = 0;
    }
    updatePhotoTransform();
  });

  for (const btn of zoomPresetBtns) {
    btn.addEventListener('click', () => {
      state.photoZoom = parseFloat(btn.dataset.zoomPreset) || 1;
      if (state.photoZoom <= 1.02) {
        state.photoPanX = 0;
        state.photoPanY = 0;
      }
      updatePhotoTransform();
    });
  }

  els.toggleReticle.addEventListener('click', () => {
    state.showReticle = !state.showReticle;
    els.photoViewport.classList.toggle('show-reticle', state.showReticle);
    els.toggleReticle.setAttribute('aria-pressed', String(state.showReticle));
  });

  els.resetPhoto.addEventListener('click', () => {
    state.photoZoom = 1;
    state.photoPanX = 0;
    state.photoPanY = 0;
    updatePhotoTransform();
  });

  function setUploadError(msg) {
    if (!els.uploadError) return;
    els.uploadError.textContent = msg || '';
    els.uploadError.hidden = !msg;
  }

  function applyLoadedPhoto(dataUrl) {
    if (!root.isConnected) return;
    setUploadError('');
    state.userPhotoDataUrl = dataUrl;
    state.photoZoom = 1;
    state.photoPanX = 0;
    state.photoPanY = 0;
    updatePhotoVisibility();
  }

  if (els.removePhoto) {
    els.removePhoto.addEventListener('click', () => {
      setUploadError('');
      state.userPhotoDataUrl = null;
      state.photoZoom = 1;
      state.photoPanX = 0;
      state.photoPanY = 0;
      if (els.fileInput) els.fileInput.value = '';
      updatePhotoVisibility();
    });
  }

  if (els.fileInput) {
    els.fileInput.addEventListener('change', () => {
      const file = els.fileInput.files && els.fileInput.files[0];
      els.fileInput.value = '';
      if (!file) return;
      if (file.type && !file.type.startsWith('image/')) {
        setUploadError('Please choose an image file (JPEG, PNG, or WebP).');
        return;
      }
      if (file.size > MAX_PHOTO_UPLOAD_BYTES) {
        setUploadError('Photo exceeds 25 MB limit. Please choose a smaller image.');
        return;
      }
      setUploadError('');
      const reader = new FileReader();
      reader.onerror = () => {
        if (!root.isConnected) return;
        setUploadError('Could not read that photo. Please try another image.');
      };
      reader.onload = () => {
        if (!root.isConnected) return;
        if (typeof reader.result !== 'string') {
          setUploadError('Could not read that photo. Please try another image.');
          return;
        }
        const rawUrl = reader.result;
        if (typeof Image === 'undefined' || typeof document === 'undefined') {
          applyLoadedPhoto(rawUrl);
          return;
        }
        const probe = new Image();
        probe.onload = () => {
          if (!root.isConnected) return;
          const nw = probe.naturalWidth || 0;
          const nh = probe.naturalHeight || 0;
          if (nw > MAX_PHOTO_UPLOAD_DIM || nh > MAX_PHOTO_UPLOAD_DIM) {
            try {
              const scale = MAX_PHOTO_UPLOAD_DIM / Math.max(nw, nh);
              const canvas = document.createElement('canvas');
              canvas.width = Math.max(1, Math.round(nw * scale));
              canvas.height = Math.max(1, Math.round(nh * scale));
              const ctx = canvas.getContext('2d');
              if (ctx) {
                ctx.drawImage(probe, 0, 0, canvas.width, canvas.height);
                applyLoadedPhoto(canvas.toDataURL('image/jpeg', 0.9));
                return;
              }
            } catch (_) { /* fall back to original data URL */ }
          }
          applyLoadedPhoto(rawUrl);
        };
        probe.onerror = () => {
          if (!root.isConnected) return;
          setUploadError('Could not decode that image. Please try JPEG, PNG, or WebP.');
        };
        probe.src = rawUrl;
      };
      reader.readAsDataURL(file);
    });
  }

  let dragActive = false;
  let dragStartX = 0;
  let dragStartY = 0;
  let originPanX = 0;
  let originPanY = 0;
  let lastTapMs = 0;

  els.photoViewport.addEventListener('pointerdown', (e) => {
    const now = Date.now();
    if (now - lastTapMs < 280) {
      state.photoZoom = state.photoZoom > 1.5 ? 1 : 2.5;
      if (state.photoZoom === 1) {
        state.photoPanX = 0;
        state.photoPanY = 0;
      }
      updatePhotoTransform();
      lastTapMs = 0;
      return;
    }
    lastTapMs = now;
    if (state.photoZoom <= 1.02) return;
    dragActive = true;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    originPanX = state.photoPanX;
    originPanY = state.photoPanY;
    els.photoViewport.classList.add('is-dragging');
    try { els.photoViewport.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
  });

  els.photoViewport.addEventListener('pointermove', (e) => {
    if (!dragActive) return;
    state.photoPanX = originPanX + (e.clientX - dragStartX);
    state.photoPanY = originPanY + (e.clientY - dragStartY);
    updatePhotoTransform();
  });

  const endDrag = () => {
    dragActive = false;
    els.photoViewport.classList.remove('is-dragging');
  };
  els.photoViewport.addEventListener('pointerup', endDrag);
  els.photoViewport.addEventListener('pointercancel', endDrag);

  // Defect checklist wizard bindings
  for (const input of checkInputs) {
    input.addEventListener('change', () => {
      if (input.checked) state.checkedDefects.add(input.value);
      else state.checkedDefects.delete(input.value);
      updateWizardUi();
    });
  }

  els.wizardReset.addEventListener('click', () => {
    state.checkedDefects.clear();
    for (const input of checkInputs) input.checked = false;
    updateWizardUi();
  });

  els.applyRecommended.addEventListener('click', () => {
    const targetTier = els.applyRecommended.dataset.targetTier || 'NM';
    applyTier(targetTier, { notifyParent: true });
    els.specimensGrid.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  });

  const onOnline = () => {
    if (!root.isConnected) return;
    if (state.card?.image && !state.picture) {
      loadCardResources(state.card);
    }
    if (!els.picker.hidden) {
      renderPicker();
    }
  };
  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('online', onOnline);
  }

  // Single clean initial mount (zero double SVG build!)
  updateCardIdentityUi();
  updateTierView();
  updateLamp();
  updatePhotoVisibility();
  updateWizardUi();
  loadCardResources(initialCard);
  preloadPresetImages();

  return {
    getTier: () => state.tierCode,
    setTier: (code) => applyTier(code),
    setCard,
    setUserPhoto: (dataUrl) => {
      setUploadError('');
      state.userPhotoDataUrl = dataUrl || null;
      state.photoZoom = 1;
      state.photoPanX = 0;
      state.photoPanY = 0;
      updatePhotoVisibility();
    },
    destroy: () => {
      if (typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
        window.removeEventListener('online', onOnline);
      }
      hideLens();
      pinMap.clear();
      chipMap.clear();
      pickerItems = [];
      activePinEl = null;
      activeChipEl = null;
      stageSvgs.front = null;
      stageSvgs.back = null;
      loupeSvgs.front = null;
      loupeSvgs.back = null;
      lensMap.front.el = null;
      lensMap.front.handle = null;
      lensMap.back.el = null;
      lensMap.back.handle = null;
      els.photoImg.onerror = null;
      els.photoImg.removeAttribute('src');
      els.cardThumb.onerror = null;
      state.userPhotoDataUrl = null;
      root.remove();
    },
  };
}

/* ==========================================================================
   Modal Side-by-Side Condition Comparator
   ========================================================================== */

let activeModalCleanup = null;
const MODAL_FOCUSABLE_SEL = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function openConditionComparator(opts = {}) {
  if (typeof activeModalCleanup === 'function') {
    activeModalCleanup();
  }

  const prevFocus = document.activeElement;
  const appShell = document.querySelector('.app-shell');
  const initialTierObj = getConditionByCode(opts.currentTier) || CONDITIONS[0];
  let selectedTier = initialTierObj.code;
  const cardTitle = opts.cardName ? String(opts.cardName).trim() : 'Compare condition';

  const backdrop = document.createElement('div');
  backdrop.className = 'cl-modal-backdrop';
  backdrop.setAttribute('role', 'dialog');
  backdrop.setAttribute('aria-modal', 'true');
  backdrop.setAttribute('aria-label', `${cardTitle} condition comparator`);

  backdrop.innerHTML = `
    <div class="cl-modal-dialog">
      <div class="cl-modal-header">
        <div class="cl-modal-title-group">
          <h2 class="cl-modal-title">${escapeHtml(cardTitle)}</h2>
          <p class="cl-modal-subtitle">Compare your card against each tier</p>
        </div>
        <button type="button" class="cl-modal-close" data-modal-close aria-label="Close condition comparator">×</button>
      </div>
      <div class="cl-modal-body" data-modal-body></div>
      <div class="cl-modal-footer">
        <div class="cl-modal-footer-status">Selected: <strong data-modal-selected-label>${initialTierObj.label} (${initialTierObj.code} · ${fmtMult(initialTierObj.defaultMultiplier)})</strong></div>
        <div style="display:flex;gap:8px;align-items:center;">
          <button type="button" class="cl-btn" data-modal-cancel>Cancel</button>
          <button type="button" class="cl-btn cl-btn-accent" data-modal-apply>Use ${initialTierObj.code}</button>
        </div>
      </div>
    </div>
  `;

  document.body.appendChild(backdrop);
  if (appShell) appShell.inert = true;
  const prevBodyOverflow = document.body.style.overflow;
  document.body.style.overflow = 'hidden';

  const bodyEl = backdrop.querySelector('[data-modal-body]');
  const selectedLabelEl = backdrop.querySelector('[data-modal-selected-label]');
  const applyBtn = backdrop.querySelector('[data-modal-apply]');

  const updateFooter = (code) => {
    const t = getConditionByCode(code) || CONDITIONS[0];
    selectedTier = t.code;
    selectedLabelEl.textContent = `${t.label} (${t.code} · ${fmtMult(t.defaultMultiplier)})`;
    applyBtn.textContent = `Use ${t.code}`;
  };

  const controller = renderConditionLab(bodyEl, {
    inModal: true,
    initialTier: selectedTier,
    initialSide: opts.userPhotoDataUrl ? 'front' : undefined,
    userPhotoDataUrl: opts.userPhotoDataUrl || null,
    card: opts.card || null,
    onTierChange: updateFooter,
    onApplyTier: (tierCode) => {
      updateFooter(tierCode);
    },
  });

  const getModalFocusables = () => Array.from(backdrop.querySelectorAll(MODAL_FOCUSABLE_SEL)).filter((el) => {
    if (el.hidden || el.closest('[hidden]')) return false;
    if (el.getAttribute('aria-hidden') === 'true') return false;
    const cs = typeof window !== 'undefined' && window.getComputedStyle ? window.getComputedStyle(el) : null;
    if (cs && (cs.display === 'none' || cs.visibility === 'hidden')) return false;
    return true;
  });

  let closed = false;
  const closeModal = () => {
    if (closed) return;
    closed = true;
    document.removeEventListener('keydown', onKeyDown);
    if (appShell) appShell.inert = false;
    document.body.style.overflow = prevBodyOverflow;
    if (controller) controller.destroy();
    backdrop.remove();
    if (activeModalCleanup === closeModal) activeModalCleanup = null;
    if (prevFocus && typeof prevFocus.focus === 'function' && prevFocus.isConnected !== false) {
      try { prevFocus.focus(); } catch (_) { /* ignore */ }
    }
  };

  const onKeyDown = (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      closeModal();
      return;
    }
    if (e.key !== 'Tab') return;
    const focusables = getModalFocusables();
    if (!focusables.length) {
      e.preventDefault();
      return;
    }
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    const active = document.activeElement;
    if (e.shiftKey) {
      if (active === first || !backdrop.contains(active)) {
        e.preventDefault();
        last.focus();
      }
    } else if (active === last || !backdrop.contains(active)) {
      e.preventDefault();
      first.focus();
    }
  };

  activeModalCleanup = closeModal;
  document.addEventListener('keydown', onKeyDown);

  backdrop.addEventListener('click', (e) => {
    if (e.target === backdrop) closeModal();
  });
  backdrop.querySelector('[data-modal-close]').addEventListener('click', closeModal);
  backdrop.querySelector('[data-modal-cancel]').addEventListener('click', closeModal);
  applyBtn.addEventListener('click', () => {
    if (typeof opts.onSelect === 'function') {
      opts.onSelect(selectedTier);
    }
    closeModal();
  });

  backdrop.querySelector('[data-modal-close]').focus();

  return { close: closeModal, setTier: (code) => controller && controller.setTier(code) };
}
