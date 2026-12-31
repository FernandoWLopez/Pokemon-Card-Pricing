/**
 * Condition Lab: inspect worn card specimens, compare your own photo, and grade a card from a checklist.
 * Exports CONDITIONS, getConditionByCode(code), renderConditionLab(containerEl, opts), openConditionComparator(opts).
 * The card drawings live in specimen.js, and card-look.js matches them to a real card's colours and foil. Sizes quoted on the pins match the sizes drawn there.
 */

import { specimenSvg } from './specimen.js';
import { cardLook, loadCardEdges, SAMPLE_LOOK } from './card-look.js';

let instanceCounter = 0;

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

/** The five ungraded condition tiers, in the order CONTRACTS.md defines. */
export const CONDITIONS = [
  {
    code: 'NM',
    label: 'Near Mint',
    shortLabel: 'Near Mint',
    defaultMultiplier: 1.00,
    color: '#10b981',
    summary: 'Looks pack fresh. At most a couple of tiny marks you have to hunt for.',
    passes: ['Sharp corners and clean colour right to the edge', 'One or two pinpoint white ticks', 'Faint factory print lines', 'Lies completely flat'],
    disqualifies: ['Three or more ticks, or a cluster of them', 'Scratches you can see face-on', 'Any bend, crease or stain'],
    defects: ['Factory print line', 'Tiny edge glint', 'One white tick', 'Corner speck'],
    hotspots: [
      { id: 'nm-f1', num: 1, side: 'front', x: 30, y: 24.3, title: 'Factory print line', severity: 'Minimal', size: 'Not wear',
        boundary: 'Dead straight lines come from the printing press, so they do not lower the grade. A line that wanders or crosses others is a scratch.',
        description: 'A hair-thin, perfectly straight line across the foil. Tilt the card to find it.' },
      { id: 'nm-f2', num: 2, side: 'front', x: 97.5, y: 40, title: 'Tiny edge glint', severity: 'Minimal', size: '6 mm',
        boundary: 'Up to 20 mm of edge wear is still NM.',
        description: 'The blade left a sliver of bare paper at the cut. You only see it up close.' },
      { id: 'nm-b1', num: 3, side: 'back', x: 97, y: 10.2, title: 'One white tick', severity: 'Minimal', size: '1 mm',
        boundary: 'One or two ticks are NM. Three or more, or a cluster, is LP.',
        description: 'A speck of white paper showing through the dark border. Common straight from the pack.' },
      { id: 'nm-b2', num: 4, side: 'back', x: 3, y: 97.4, title: 'Corner speck', severity: 'Minimal', size: '2 mm',
        boundary: 'A pinpoint is NM. White you notice at arm’s length is LP.',
        description: 'A tiny fleck on the corner. The corner itself is still sharp.' },
    ],
  },
  {
    code: 'LP',
    label: 'Lightly Played',
    shortLabel: 'Light Play',
    defaultMultiplier: 0.85,
    color: '#84cc16',
    summary: 'Light sleeve or binder wear. Still looks clean at arm’s length.',
    passes: ['Up to 80 mm of light edge wear in total', 'A few faint scratches', 'A light rub on up to half of one side', 'A shallow bend under 10 mm with no crease'],
    disqualifies: ['A continuous white strip along a side', 'Scratches that dull the foil', 'Any crease, stain or ink'],
    defects: ['Faint foil scratches', 'Light edge wear', 'Fingerprint', 'Cluster of white ticks', 'Corner whitening', 'Light rub'],
    hotspots: [
      { id: 'lp-f1', num: 1, side: 'front', x: 31, y: 30, title: 'Faint foil scratches', severity: 'Minor', size: '18 mm longest',
        boundary: 'Up to 40 mm is LP. Longer than that is MP.',
        description: 'A few fine hairlines from sliding in and out of a sleeve. Easiest to see under the angled lamp.' },
      { id: 'lp-f2', num: 2, side: 'front', x: 2.5, y: 35, title: 'Light edge wear', severity: 'Minor', size: '26 mm',
        boundary: 'Up to 80 mm is LP. Up to 160 mm is MP.',
        description: 'The outer rim has started to lose ink and shows thin white paper.' },
      { id: 'lp-f3', num: 3, side: 'front', x: 68.5, y: 69, title: 'Fingerprint', severity: 'Minor', size: '11 × 13 mm',
        boundary: 'If it wipes off with a dry microfibre cloth, it does not count. If it stays, treat it as dirt.',
        description: 'Skin oil sitting on the gloss. Never use water or cleaner on a card.' },
      { id: 'lp-b1', num: 4, side: 'back', x: 97, y: 30, title: 'Cluster of white ticks', severity: 'Minor', size: '5 ticks over 14 mm',
        boundary: 'One or two ticks are NM. A cluster like this is LP. Joined into a strip, it is MP.',
        description: 'Each chip is tiny, but together they stand out against the dark border.' },
      { id: 'lp-b2', num: 5, side: 'back', x: 3.5, y: 97, title: 'Corner whitening', severity: 'Minor', size: '7 mm',
        boundary: 'Thin white on a sharp corner is LP. A rounded corner is MP.',
        description: 'Ink worn off the tip. The corner still has its shape.' },
      { id: 'lp-b3', num: 6, side: 'back', x: 65, y: 62, title: 'Light rub', severity: 'Minor', size: '410 mm²',
        boundary: 'Up to 315 mm² can still be NM. Up to half of one side is LP.',
        description: 'Dulled gloss from sliding face to back in a stack.' },
    ],
  },
  {
    code: 'MP',
    label: 'Moderately Played',
    shortLabel: 'Mod Play',
    defaultMultiplier: 0.68,
    color: '#f59e0b',
    summary: 'Clearly used. You see the wear without looking for it, but the card is solid.',
    passes: ['Up to 160 mm of edge wear in total', 'Scratches you can see in normal light', 'A dent up to 25 mm²', 'One short crease, up to 20 mm'],
    disqualifies: ['White edges most of the way round', 'A long crease, or one through the art', 'Tears, holes, ink or water damage'],
    defects: ['Crossing scratches', 'Fingernail dent', 'Edge nick', 'Corner crease', 'White edge strip', 'Rounded corner', 'Binder ring dent'],
    hotspots: [
      { id: 'mp-f1', num: 1, side: 'front', x: 45, y: 29, title: 'Crossing scratches', severity: 'Moderate', size: '48 mm longest',
        boundary: 'Anything over 40 mm is MP. If the shine is gone, it is HP.',
        description: 'Scratches in several directions that catch the light at any angle.' },
      { id: 'mp-f2', num: 2, side: 'front', x: 78, y: 66, title: 'Fingernail dent', severity: 'Moderate', size: '16 mm²',
        boundary: 'Up to 25 mm² is MP. Bigger, or showing through the back, is HP.',
        description: 'A small pressed-in mark. Invisible face-on in flat light, obvious from the side.' },
      { id: 'mp-f3', num: 3, side: 'front', x: 96.5, y: 46.6, title: 'Edge nick', severity: 'Moderate', size: '5 mm wide',
        boundary: 'A dinged edge is MP. A missing or torn piece is Damaged.',
        description: 'The edge took a knock and lost a small bite of colour.' },
      { id: 'mp-f4', num: 4, side: 'front', x: 9, y: 93, title: 'Corner crease', severity: 'Moderate', size: '15 mm',
        boundary: 'Up to 20 mm is MP. Longer is HP.',
        description: 'A short bend that broke the ink. Any crease rules out LP.' },
      { id: 'mp-b1', num: 5, side: 'back', x: 3, y: 41, title: 'White edge strip', severity: 'Moderate', size: '42 mm',
        boundary: 'All edge wear together can reach 160 mm at MP.',
        description: 'The ticks have joined into one line of bare paper.' },
      { id: 'mp-b2', num: 6, side: 'back', x: 96.5, y: 97, title: 'Rounded corner', severity: 'Moderate', size: '12 mm',
        boundary: 'Slightly soft is MP. Fuzzy, with layers showing, is HP.',
        description: 'The corner has lost its point as well as its ink.' },
      { id: 'mp-b3', num: 7, side: 'back', x: 38, y: 68, title: 'Binder ring dent', severity: 'Moderate', size: '22 mm²',
        boundary: 'Up to 25 mm² is MP. Bigger is HP.',
        description: 'A binder ring pressed through the page and left an oval.' },
    ],
  },
  {
    code: 'HP',
    label: 'Heavily Played',
    shortLabel: 'Heavy Play',
    defaultMultiplier: 0.48,
    color: '#f97316',
    summary: 'Worn all over, but in one piece and safe to play in a sleeve.',
    passes: ['White edges most of the way round', 'Scuffing on both sides', 'A long crease, if the card still lies flat', 'Several dents or worn-in dirt'],
    disqualifies: ['Any tear, hole or missing piece', 'A fold that makes the card hinge', 'Water damage, ink or layers peeling apart'],
    defects: ['Long crease', 'Heavy scuffing', 'Flaking edge', 'Heavy edge chipping', 'Frayed corner', 'Crease showing through', 'Worn patch'],
    hotspots: [
      { id: 'hp-f1', num: 1, side: 'front', x: 27, y: 7.8, title: 'Long crease', severity: 'Major', size: '35 mm',
        boundary: 'Over 20 mm is HP. If the card hinges or splits there, it is Damaged.',
        description: 'The paper fibres have snapped, leaving a raised white line.' },
      { id: 'hp-f2', num: 2, side: 'front', x: 52, y: 33, title: 'Heavy scuffing', severity: 'Major', size: '46 × 26 mm',
        boundary: 'Scuffing on both sides is HP. Scraped down to bare paper is Damaged.',
        description: 'The foil has gone cloudy and the picture has lost its shine.' },
      { id: 'hp-f3', num: 3, side: 'front', x: 97, y: 54, title: 'Flaking edge', severity: 'Major', size: '70 mm this side',
        boundary: 'Over 160 mm in total is HP.',
        description: 'Ink is coming away in flakes, well into the border.' },
      { id: 'hp-b1', num: 4, side: 'back', x: 3, y: 52, title: 'Heavy edge chipping', severity: 'Major', size: '78 mm this side',
        boundary: 'Over 160 mm in total is HP. Missing chunks make it Damaged.',
        description: 'Years of shuffling without sleeves. The dark back shows it best.' },
      { id: 'hp-b2', num: 5, side: 'back', x: 95.5, y: 96.5, title: 'Frayed corner', severity: 'Major', size: '15 mm',
        boundary: 'Soft and fuzzy is HP. A flap you can lift is Damaged.',
        description: 'The corner is blunt and the paper layers have swollen.' },
      { id: 'hp-b3', num: 6, side: 'back', x: 77, y: 14, title: 'Crease showing through', severity: 'Major', size: '35 mm',
        boundary: 'A crease that shows on both sides is HP at best.',
        description: 'The same crease as the front, mirrored. Always check both sides.' },
      { id: 'hp-b4', num: 7, side: 'back', x: 65, y: 71.5, title: 'Worn patch', severity: 'Major', size: '40 × 26 mm',
        boundary: 'Scuffing on both sides is HP.',
        description: 'Rubbed on bare tables until the colour faded.' },
    ],
  },
  {
    code: 'DMG',
    label: 'Damaged',
    shortLabel: 'Damaged',
    defaultMultiplier: 0.28,
    color: '#ef4444',
    summary: 'Torn, soaked, folded, holed or written on. One of these is enough.',
    passes: ['Still the real card, sold as damaged', 'Photograph and describe every problem'],
    disqualifies: ['Missing large pieces: many shops will not take it at all'],
    defects: ['Fold right across', 'Peeling layer', 'Water damage', 'Pinhole', 'Pen mark', 'Torn edge', 'Fold from behind', 'Water line'],
    hotspots: [
      { id: 'dmg-f1', num: 1, side: 'front', x: 42, y: 50.3, title: 'Fold right across', severity: 'Severe', size: '63 mm',
        boundary: 'A fold that lets the card hinge is Damaged, whatever else it looks like.',
        description: 'Bent double at some point. The card no longer lies flat.' },
      { id: 'dmg-f2', num: 2, side: 'front', x: 88, y: 8, title: 'Peeling layer', severity: 'Severe', size: '17 mm',
        boundary: 'Once the layers split and show the core, it is Damaged.',
        description: 'The printed layer has lifted and curled away from the card.' },
      { id: 'dmg-f3', num: 3, side: 'front', x: 20, y: 80, title: 'Water damage', severity: 'Severe', size: 'Whole width',
        boundary: 'Any water stain or rippling is Damaged, even on a clean card.',
        description: 'The paper swelled and dried wavy, leaving a brown tide line.' },
      { id: 'dmg-f4', num: 4, side: 'front', x: 16.5, y: 56.8, title: 'Pinhole', severity: 'Severe', size: '1.5 mm hole',
        boundary: 'Any hole through the card is Damaged.',
        description: 'Pinned to a wall once. Hold it up to a light and it shines through.' },
      { id: 'dmg-f5', num: 5, side: 'front', x: 73, y: 76.5, title: 'Pen mark', severity: 'Severe', size: '15 mm',
        boundary: 'Any writing is Damaged. So is colouring in white edges to hide them.',
        description: 'A previous owner’s initials, soaked into the paper.' },
      { id: 'dmg-b1', num: 6, side: 'back', x: 8, y: 35, title: 'Torn edge', severity: 'Severe', size: '9 mm deep',
        boundary: 'Any tear is Damaged, even a short one.',
        description: 'Ripped right through every layer, so it shows on both sides.' },
      { id: 'dmg-b2', num: 7, side: 'back', x: 58, y: 50.3, title: 'Fold from behind', severity: 'Severe', size: '63 mm',
        boundary: 'A fold that lets the card hinge is Damaged.',
        description: 'The ink split along the whole fold.' },
      { id: 'dmg-b3', num: 8, side: 'back', x: 62, y: 84, title: 'Water line', severity: 'Severe', size: 'Whole width',
        boundary: 'Any water stain or rippling is Damaged.',
        description: 'The stain and the ripples go through to the back.' },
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

/**
 * Defect Checklist Wizard categories & grading rules.
 */
const WIZARD_CATEGORIES = [
  {
    id: 'edges',
    title: 'Edges & Corners',
    items: [
      { id: 'w-ticks-1-2', label: '1–2 tiny white ticks on the back edge', hint: 'Only visible when looking closely', cap: 'NM' },
      { id: 'w-ticks-3-plus', label: '3+ white ticks or small whitening cluster', hint: 'Scattered specks on the back border', cap: 'LP' },
      { id: 'w-edge-silver-lt', label: 'Light border silvering (scratch edges)', hint: 'Thin metallic glint along 1–2 front edges', cap: 'LP' },
      { id: 'w-corner-pin', label: 'Pinpoint corner whitening (1–2 corners)', hint: 'Tiny white dot, corners still sharp', cap: 'LP' },
      { id: 'w-edge-strip', label: 'Short white edge strips / chipping', hint: 'Continuous whitening on part of an edge', cap: 'MP' },
      { id: 'w-corner-round', label: 'Light corner rounding or edge ding', hint: 'Slightly blunted or bumped tip', cap: 'MP' },
      { id: 'w-edge-heavy', label: 'Heavy continuous edge chipping', hint: 'Long jagged white flaking along 1+ full sides', cap: 'HP' },
      { id: 'w-corner-fray', label: 'Frayed / blunted / fuzzy corners', hint: 'Swollen rounded paper layers on tips', cap: 'HP' }
    ]
  },
  {
    id: 'surface',
    title: 'Surface & Holo',
    items: [
      { id: 'w-print-line', label: 'Faint factory roller print line', hint: 'Razor-straight line from manufacturing', cap: 'NM' },
      { id: 'w-holo-faint', label: 'Faint holo hairline scratches (1–3)', hint: 'Only seen when tilted in bright light', cap: 'LP' },
      { id: 'w-smudge-lt', label: 'Light fingerprint or faint smudge', hint: 'Minor oil sheen, no permanent staining', cap: 'LP' },
      { id: 'w-rub-lt', label: 'Light surface rub / sleeve dulling', hint: 'Subtle back or text-box micro-scuff', cap: 'LP' },
      { id: 'w-holo-mod', label: 'Moderate crisscrossing holo scratches', hint: 'Noticeable straight-on in normal lighting', cap: 'MP' },
      { id: 'w-grime-mod', label: 'Noticeable grime / cloudy smudge patch', hint: 'Dulls glossy laminate noticeably', cap: 'MP' },
      { id: 'w-holo-heavy', label: 'Heavy frosted holo scuffing / flaking', hint: 'Dense opaque scratching hides holo shine', cap: 'HP' }
    ]
  },
  {
    id: 'structure',
    title: 'Structure & Creases',
    items: [
      { id: 'w-edge-nick', label: 'Small edge nick / tiny rim bite', hint: 'Minor pressed ding without paper tear', cap: 'MP' },
      { id: 'w-dent-1', label: 'Binder dent / fingernail indent (shallow)', hint: '1 curved dimple seen under raking light', cap: 'MP' },
      { id: 'w-micro-crease', label: 'Tiny hairline corner micro-crease', hint: 'Short (<1 cm) stress bend, no wide crack', cap: 'MP' },
      { id: 'w-dent-multi', label: 'Multiple or deep pressure dents', hint: 'Deep binder ring marks or pinched spots', cap: 'HP' },
      { id: 'w-crease-vis', label: 'Visible crease breaking ink / fibers', hint: 'Clear white stress vein across card', cap: 'HP' },
      { id: 'w-fold-heavy', label: 'Deep fold / hinged bend across card', hint: 'Card won’t lie flat or folds like a hinge', cap: 'DMG' }
    ]
  },
  {
    id: 'severe',
    title: 'Severe Damage',
    items: [
      { id: 'w-peeling', label: 'Peeling or corner delamination', hint: 'Top foil layer separating from inner core', cap: 'DMG' },
      { id: 'w-pinhole', label: 'Pinhole / thumbtack / staple puncture', hint: 'Light passes cleanly through a tiny hole', cap: 'DMG' },
      { id: 'w-ink', label: 'Ink / pen / marker / writing / inked edge', hint: 'Foreign ink absorbed into cardstock', cap: 'DMG' },
      { id: 'w-water', label: 'Water damage / wavy warping / tide stain', hint: 'Rippled fibers or brown moisture ring', cap: 'DMG' },
      { id: 'w-tear', label: 'Rip / tear / missing paper chunk', hint: 'Jagged split penetrating border or core', cap: 'DMG' }
    ]
  }
];

const WIZARD_ITEM_MAP = new Map();
for (const cat of WIZARD_CATEGORIES) {
  for (const item of cat.items) {
    WIZARD_ITEM_MAP.set(item.id, item);
  }
}

/**
 * Pure conservative grading recommendation engine.
 * Rules:
 *  - Highest severity checked defect sets the floor (NM -> DMG).
 *  - Stacking rule: 3+ distinct LP-level defects nudge conservatively to MP.
 *  - Stacking rule: 3+ distinct MP-level defects nudge conservatively to HP.
 */
function evaluateChecklist(checkedIds) {
  const checked = Array.from(checkedIds)
    .map((id) => WIZARD_ITEM_MAP.get(id))
    .filter(Boolean);

  if (checked.length === 0) {
    return {
      tier: 'NM',
      reason: 'Nothing ticked yet. A crisp, flat card with clean edges is Near Mint.',
      cappedBy: []
    };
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
    stackNote = ` ${byTier.LP.length} separate LP flaws together bring it down to MP.`;
  } else if (worstRank === 2 && byTier.MP.length >= 3) {
    worstRank = 3;
    stackNote = ` ${byTier.MP.length} separate MP flaws together bring it down to HP.`;
  }

  const tier = TIER_ORDER[worstRank];
  const baseWorstTier = TIER_ORDER[
    checked.reduce((mx, i) => Math.max(mx, TIER_RANK[i.cap]), 0)
  ];
  const drivers = byTier[baseWorstTier];
  const driverText = drivers.map((d) => `"${d.label}"`).join(', ');

  let reason;
  if (tier === 'NM') {
    reason = `Only factory-fresh marks ticked (${driverText}), so it is still Near Mint.`;
  } else if (stackNote) {
    reason = `You ticked ${driverText}.${stackNote}`;
  } else {
    reason = `${tier} is the best it can be, because you ticked ${driverText}.`;
  }

  return { tier, reason, cappedBy: drivers };
}

/**
 * Close-up extras per pin. line: the ruler, in drawing units (10 = 1 mm). span: how wide the close-up is, in mm.
 * gauge: a value against the most NM, LP and MP allow. HP covers everything above that, short of damage.
 */
const EDGE_STOPS = [20, 80, 160];
const DENT_STOPS = [0.5, 4, 25];
const CREASE_STOPS = [0, 10, 20];
const CLOSEUPS = {
  'nm-f2': { line: [612, 320, 612, 380], span: 16, gauge: ['Edge wear on this side', 6, EDGE_STOPS, 'mm'] },
  'nm-b1': { line: [604, 84, 604, 96], span: 10 },
  'nm-b2': { span: 10, gauge: ['Edge wear on this side', 3, EDGE_STOPS, 'mm'] },
  'lp-f1': { line: [108, 232, 262, 328], span: 26 },
  'lp-f2': { line: [24, 180, 24, 440], span: 34, gauge: ['Edge wear on this side', 35, EDGE_STOPS, 'mm'] },
  'lp-f3': { line: [376, 690, 484, 690], span: 24 },
  'lp-b1': { line: [600, 192, 600, 342], span: 22, gauge: ['Edge wear on this side', 21, EDGE_STOPS, 'mm'] },
  'lp-b2': { span: 14 },
  'lp-b3': { line: [292, 474, 508, 620], span: 36, gauge: ['Scuffed area', 410, [315, 2772, 5544], 'mm²'] },
  'mp-f1': { line: [40, 148, 478, 345], span: 52 },
  'mp-f2': { line: [467, 612, 513, 612], span: 14, gauge: ['Dent area', 16, DENT_STOPS, 'mm²'] },
  'mp-f3': { line: [596, 385, 596, 435], span: 14 },
  'mp-f4': { line: [22, 768, 120, 862], span: 24, gauge: ['Crease length', 15, CREASE_STOPS, 'mm'] },
  'mp-b1': { line: [32, 150, 32, 570], span: 48, gauge: ['Edge wear on this side', 113, EDGE_STOPS, 'mm'] },
  'mp-b2': { span: 18, gauge: ['Edge wear on this side', 113, EDGE_STOPS, 'mm'] },
  'mp-b3': { line: [208, 636, 272, 616], span: 16, gauge: ['Dent area', 22, DENT_STOPS, 'mm²'] },
  'hp-f1': { line: [258, 12, 16, 268], span: 42, gauge: ['Crease length', 35, CREASE_STOPS, 'mm'] },
  'hp-f2': { line: [120, 200, 540, 376], span: 52 },
  'hp-f3': { span: 40, gauge: ['Edge wear on this side', 284, EDGE_STOPS, 'mm'] },
  'hp-b1': { span: 40, gauge: ['Edge wear on this side', 306, EDGE_STOPS, 'mm'] },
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

/**
 * Measured limits from TCGplayer's Card Conditioning Standards (March 2025) and its card imperfections guide.
 * Each cell is the most a card can have and still make that grade.
 */
const LIMITS_SOURCE = 'https://help.tcgplayer.com/hc/en-us/articles/26141121045143-Understanding-Card-Condition-Imperfections-A-Comprehensive-Guide';
const MATRIX_ROWS = [
  { category: 'Edge and corner wear', hint: 'total length', NM: '20 mm', LP: '80 mm', MP: '160 mm', HP: 'Over 160 mm', DMG: 'Any' },
  { category: 'Scratches', hint: 'longest', NM: '40 mm, faint', LP: '40 mm', MP: 'Over 40 mm', HP: 'Any', DMG: 'Any' },
  { category: 'Scuffing', hint: 'area', NM: '315 mm²', LP: 'Half of one side', MP: 'One whole side', HP: 'Both sides', DMG: 'Any' },
  { category: 'Dents', hint: 'area', NM: 'One pinpoint', LP: '4 mm²', MP: '25 mm²', HP: 'Over 25 mm²', DMG: 'Any' },
  { category: 'Bends and creases', hint: 'length', NM: 'None', LP: '10 mm bend, no crease', MP: '20 mm, crease allowed', HP: 'Over 20 mm', DMG: 'Card hinges' },
  { category: 'Dirt', hint: 'area', NM: 'None', LP: '2.5 mm²', MP: '27.5 mm²', HP: 'Over 27.5 mm²', DMG: 'Any' },
  { category: 'Layers peeling', hint: 'area', NM: 'None', LP: 'None', MP: '2.5 mm²', HP: '10 mm²', DMG: 'Over 10 mm²' },
  { category: 'Tears, holes, ink, water', hint: '', NM: 'None', LP: 'None', MP: 'None', HP: 'None', DMG: 'Any' },
];

export function renderConditionLab(containerEl, opts = {}) {
  if (!containerEl) return null;

  const uid = nextUid('cl');
  const initialTierObj = getConditionByCode(opts.initialTier) || CONDITIONS[0];
  const isModalMode = Boolean(opts.inModal);
  const defaultView = (typeof window !== 'undefined' && window.innerWidth > 720) ? 'both' : 'front';

  const state = {
    tierCode: initialTierObj.code,
    viewSide: opts.initialSide || defaultView, // 'front' | 'back' | 'both'
    activeHotspotId: initialTierObj.hotspots[0]?.id || null,
    userPhotoDataUrl: opts.userPhotoDataUrl || null,
    photoZoom: 1,
    photoPanX: 0,
    photoPanY: 0,
    showReticle: false,
    lamp: 'room',
    lens: false,
    scope: 1,
    card: null, // { id, name, serial, setId, setName, finish, image }
    look: SAMPLE_LOOK,
    picture: null, // the card's real picture, once loaded
    checkedDefects: new Set()
  };

  function getTier() {
    return getConditionByCode(state.tierCode) || CONDITIONS[0];
  }

  function emitTierChange() {
    if (typeof opts.onTierChange === 'function') {
      opts.onTierChange(state.tierCode);
    }
  }

  function applyTier(code, { notifyParent = false } = {}) {
    const target = getConditionByCode(code);
    if (!target) return;
    state.tierCode = target.code;
    state.activeHotspotId = target.hotspots[0]?.id || null;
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
          <p class="cl-subtitle">Pick a condition, then inspect each flaw up close.</p>
        </div>
        <div>
          <input id="${fileInputId}" class="cl-file-input" type="file" accept="image/*" aria-label="Upload your card photo to compare" />
          <label for="${fileInputId}" class="cl-btn cl-btn-accent" data-role="upload-label">Compare your photo</label>
        </div>
      </header>
    `}

    <!-- Condition picker: test tubes filled to the share of Near Mint value -->
    <div class="cl-rack" role="tablist" aria-label="Card condition tiers">
      ${CONDITIONS.map((c) => `
        <button type="button" class="cl-tube-btn" role="tab" data-tier-btn="${c.code}" style="--tier:${c.color};--fill:${c.defaultMultiplier}" aria-selected="false">
          <span class="cl-tube" aria-hidden="true"><span class="cl-liquid"><i></i><i></i><i></i></span></span>
          <span class="cl-tube-text"><strong>${c.code}</strong><span>${c.shortLabel}</span><span class="cl-tube-value">${fmtMult(c.defaultMultiplier)}</span></span>
        </button>
      `).join('')}
    </div>

    <div class="cl-bench" data-role="compare-layout">
      <!-- Your photo (shown when one is given) -->
      <section class="cl-panel cl-photo-card" data-role="photo-card" hidden>
        <div class="cl-row">
          <h3 class="cl-h3">Your card</h3>
          <div class="cl-row">
            <button type="button" class="cl-btn cl-btn-sm" data-role="toggle-reticle" aria-pressed="false">Guide ring</button>
            <button type="button" class="cl-btn cl-btn-sm" data-role="reset-photo">Reset</button>
            ${isModalMode ? '' : '<button type="button" class="cl-btn cl-btn-sm" data-role="remove-photo">Remove</button>'}
          </div>
        </div>
        <div class="cl-photo-viewport" data-role="photo-viewport">
          <img class="cl-photo-img" data-role="photo-img" alt="Your card photo" draggable="false" />
          <div class="cl-photo-reticle" aria-hidden="true"></div>
          <div class="cl-photo-hint" data-role="photo-hint">Double-tap to zoom, drag to move</div>
        </div>
        <div class="cl-row cl-zoom-row">
          <input type="range" class="cl-zoom-slider" data-role="zoom-slider" min="1" max="4" step="0.1" value="1" aria-label="Photo zoom level" />
          <span class="cl-zoom-readout" data-role="zoom-readout">1.0×</span>
          <div class="cl-row cl-zoom-presets">${[1, 2, 3, 4].map((z) => `<button type="button" class="cl-btn cl-btn-sm" data-zoom-preset="${z}">${z}×</button>`).join('')}</div>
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
            <button type="button" class="cl-seg-btn" data-lamp="room" title="Room light"><svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-3.5 10.900V16h7v-2.100A6 6 0 0 0 12 3z"/></svg><span>Room</span></button>
            <button type="button" class="cl-seg-btn" data-lamp="rake" title="Angled light: shows scratches and dents"><svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 5l5 4M2 11h6M4 17l5-3"/><circle cx="15" cy="12" r="4.5"/></svg><span>Angled</span></button>
            <button type="button" class="cl-seg-btn" data-lamp="map" title="Only the wear"><svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12h3l2-6 4 13 2.5-7H20"/></svg><span>Wear</span></button>
          </div>
          <button type="button" class="cl-btn cl-btn-sm" data-role="lens-toggle" aria-pressed="false"><svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M20 20l-4.7-4.7"/></svg>Magnifier</button>
        </div>

        <div class="cl-stage" data-role="stage" data-lamp="room">
          <div class="cl-specimens-grid" data-role="specimens-grid">
            <figure class="cl-specimen-wrap" data-side="front"><div class="cl-card-stage" data-role="front-stage"></div><figcaption>Front <span data-role="front-pin-count"></span></figcaption></figure>
            <figure class="cl-specimen-wrap" data-side="back"><div class="cl-card-stage" data-role="back-stage"></div><figcaption>Back <span data-role="back-pin-count"></span></figcaption></figure>
          </div>
        </div>

        <div class="cl-step-group" role="group" aria-label="Step between conditions">
          <button type="button" class="cl-btn cl-btn-sm" data-role="prev-tier">← Better</button>
          <span class="cl-step-label" data-role="step-label"></span>
          <button type="button" class="cl-btn cl-btn-sm" data-role="next-tier">Worse →</button>
        </div>
        <div class="cl-row cl-card-bar">
          <div class="cl-card-id"><img data-role="card-thumb" alt="" hidden /><div><strong data-role="card-name">Sample card</strong><span data-role="card-look">Glimmerpuff, drawn for the lab</span></div></div>
          <button type="button" class="cl-btn cl-btn-sm" data-role="swap-card" aria-expanded="false"><svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="5" width="9" height="13" rx="2"/><path d="M16 8l3 .8a1.5 1.5 0 0 1 1 1.9l-2.5 8.5a1.5 1.5 0 0 1-1.9 1l-3-.9"/></svg>Change card</button>
        </div>
        <div class="cl-picker" data-role="picker" hidden>
          <input type="search" class="cl-search" data-role="picker-search" placeholder="Search any card, e.g. Absol 67" aria-label="Search any card" autocomplete="off" />
          <div class="cl-picker-list" data-role="picker-list"></div>
        </div>
      </section>

      <!-- Readout -->
      <section class="cl-panel cl-readout" data-role="tier-summary">
        <div class="cl-row">
          <div class="cl-row"><span class="cl-tier-badge" data-role="summary-code">NM</span><h3 class="cl-h3" data-role="summary-name">Near Mint</h3></div>
          <span class="cl-worth"><strong data-role="summary-mult"></strong> of NM value</span>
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

    <section class="cl-notes">
      <div class="cl-panel is-pass"><h3 class="cl-h3" data-role="passes-title"></h3><ul data-role="passes-list"></ul></div>
      <div class="cl-panel is-fail"><h3 class="cl-h3">Drops it lower</h3><ul data-role="disqualifies-list"></ul></div>
    </section>

    <!-- Checklist -->
    <section class="cl-panel" data-role="wizard-section">
      <div class="cl-row">
        <div><h3 class="cl-h3">Grade your card</h3><p class="cl-subtitle">Tick everything you can see. It rounds down when unsure, so buyers get no surprises.</p></div>
        <button type="button" class="cl-btn cl-btn-sm" data-role="wizard-reset">Clear</button>
      </div>
      <div class="cl-wizard-cats">
        ${WIZARD_CATEGORIES.map((cat) => `
          <fieldset class="cl-wizard-cat"><legend>${escapeHtml(cat.title)}</legend>
            ${cat.items.map((item) => `
              <label class="cl-check-item" style="--tier:${getConditionByCode(item.cap).color}" data-check-wrap="${item.id}">
                <input type="checkbox" value="${item.id}" data-check-input="${item.id}" />
                <span class="cl-check-text"><span>${escapeHtml(item.label)}</span><small>${escapeHtml(item.hint)}</small></span>
                <span class="cl-check-cap">${item.cap}</span>
              </label>`).join('')}
          </fieldset>`).join('')}
      </div>
      <div class="cl-wizard-result" data-role="wizard-result">
        <div class="cl-rec-badge" data-role="rec-badge"><span data-role="rec-code">NM</span><small data-role="rec-mult">100%</small></div>
        <div class="cl-rec-copy"><strong data-role="rec-title"></strong><p data-role="rec-reason"></p></div>
        <button type="button" class="cl-btn cl-btn-accent" data-role="apply-recommended">Show NM</button>
      </div>
    </section>

    <!-- Limits -->
    <section class="cl-panel">
      <h3 class="cl-h3">The most each condition allows</h3>
      <p class="cl-subtitle">Sizes from <a href="${LIMITS_SOURCE}" target="_blank" rel="noopener noreferrer">TCGplayer's grading guide</a>.</p>
      <div class="cl-matrix-scroll">
        <table class="cl-matrix">
          <thead><tr><th scope="col">Flaw</th>${CONDITIONS.map((c) => `<th scope="col" data-matrix-col="${c.code}"><button type="button" class="cl-matrix-tier-btn" data-matrix-tier="${c.code}" style="--tier:${c.color}">${c.code}</button></th>`).join('')}</tr></thead>
          <tbody>${MATRIX_ROWS.map((row) => `<tr><th scope="row">${escapeHtml(row.category)}${row.hint ? `<small>${row.hint}</small>` : ''}</th>${CONDITIONS.map((c) => `<td data-matrix-col="${c.code}">${escapeHtml(row[c.code])}</td>`).join('')}</tr>`).join('')}</tbody>
        </table>
      </div>
    </section>
  `;

  containerEl.appendChild(root);

  // Element references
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
    specimensGrid: q('[data-role="specimens-grid"]'),
    frontStage: q('[data-role="front-stage"]'),
    backStage: q('[data-role="back-stage"]'),
    frontPinCount: q('[data-role="front-pin-count"]'),
    backPinCount: q('[data-role="back-pin-count"]'),
    defectStrip: q('[data-role="defect-strip"]'),
    loupeSvgSlot: q('[data-role="loupe-svg-slot"]'),
    calloutSide: q('[data-role="callout-side"]'),
    calloutSev: q('[data-role="callout-sev"]'),
    calloutTitle: q('[data-role="callout-title"]'),
    calloutDesc: q('[data-role="callout-desc"]'),
    calloutSize: q('[data-role="callout-size"]'),
    calloutGauge: q('[data-role="callout-gauge"]'),
    scaleLabel: q('[data-role="scale-label"]'),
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
    applyRecommended: q('[data-role="apply-recommended"]')
  };

  function updateSideToggleUi() {
    els.specimensGrid.classList.remove('view-front', 'view-back', 'view-both');
    els.specimensGrid.classList.add(`view-${state.viewSide}`);
    for (const btn of qa('[data-side-btn]')) {
      const active = btn.dataset.sideBtn === state.viewSide;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
  }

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

    for (const pin of qa('.cl-hotspot-pin')) {
      const isAct = pin.dataset.hotspotId === active.id;
      pin.classList.toggle('is-active', isAct);
      pin.setAttribute('aria-pressed', String(isAct));
    }
    for (const chip of qa('.cl-defect-chip')) {
      const isAct = chip.dataset.hotspotId === active.id;
      chip.classList.toggle('is-active', isAct);
      chip.setAttribute('aria-pressed', String(isAct));
    }

    updateScope(active, tier);
    els.calloutSide.textContent = active.side === 'front' ? 'Front' : 'Back';
    els.calloutSev.textContent = active.severity;
    els.calloutTitle.textContent = active.title;
    els.calloutSize.textContent = active.size;
    els.calloutGauge.innerHTML = gaugeHtml(CLOSEUPS[active.id]?.gauge);
    els.calloutDesc.textContent = active.description;
    els.calloutBoundary.innerHTML = `<strong>Tier Boundary</strong> ${escapeHtml(active.boundary)}`;
    els.calloutCounter.textContent = `${idx + 1} of ${list.length}`;
  }

  // The close-up is the same drawing as the card, cropped around the flaw, so it is a true magnification
  function updateScope(hs, tier) {
    const extra = CLOSEUPS[hs.id] || {};
    const span = Math.max(5, Math.min(63, (extra.span || 24) * state.scope));
    const [x1, y1, x2, y2] = extra.line || [];
    const mid = extra.line ? [(x1 + x2) / 2, (y1 + y2) / 2] : [hs.x * 6.3, hs.y * 8.8];
    // Lean towards the flaw itself, which can sit beside its ruler
    const x = extra.line ? mid[0] * 0.6 + hs.x * 6.3 * 0.4 : mid[0];
    const y = extra.line ? mid[1] * 0.6 + hs.y * 8.8 * 0.4 : mid[1];
    els.loupeSvgSlot.innerHTML = specimenSvg({ tier: tier.code, side: hs.side, look: state.look, image: state.picture, focus: { x, y, size: span * 10 }, measure: extra.line, label: `${hs.title}, close up` });
    const bar = [1, 2, 5, 10, 20].find((mm) => mm / span > 0.14) || 20;
    els.scaleLabel.textContent = `${bar} mm`;
    els.scaleLabel.parentElement.style.setProperty('--bar', `${(bar / span) * 100}%`);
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

  // ── Which card is on the bench ────────────────────────────────────────────
  async function setCard(card) {
    state.card = card || null;
    state.look = card ? cardLook(card, null) : SAMPLE_LOOK;
    state.picture = null;
    refreshCard();
    if (!card) return;
    // Show the matching drawn card first, and the real picture once it has arrived
    if (card.image) {
      const pic = new Image();
      pic.onload = () => {
        if (state.card !== card || !root.isConnected) return;
        state.picture = card.image;
        refreshCard();
      };
      pic.src = card.image;
    }
    const find = await loadCardEdges();
    if (state.card !== card || !root.isConnected) return;
    const row = find?.(card.id);
    if (!row) return;
    state.look = cardLook(card, row);
    refreshCard();
  }

  function refreshCard() {
    const c = state.card;
    els.cardName.textContent = c ? `${c.name} ${c.serial || ''}`.trim() : 'Sample card';
    els.cardLookText.textContent = c ? [c.setName, state.look.label].filter(Boolean).join(' · ') : 'Glimmerpuff, drawn for the lab';
    els.cardThumb.hidden = !state.picture;
    if (state.picture) els.cardThumb.src = state.picture;
    const tier = getTier();
    renderSpecimenStage(els.frontStage, 'front', tier);
    renderSpecimenStage(els.backStage, 'back', tier);
    updateHotspotUi();
  }

  function renderPicker() {
    const query = els.pickerSearch.value.trim();
    const mine = (opts.getCards?.() || []).slice(0, 12);
    const found = query.length > 1 ? (opts.searchCards?.(query) || []).slice(0, 12) : [];
    const list = query.length > 1 ? found : mine;
    const button = (c, i) => `<button type="button" class="cl-pick" data-pick="${i}">${c.image ? `<img src="${escapeHtml(c.image)}" alt="" loading="lazy" onerror="this.className='cl-pick-blank';this.removeAttribute('src')" />` : '<span class="cl-pick-blank"></span>'}<span><strong>${escapeHtml(c.name)}</strong><small>${escapeHtml([c.serial, c.setName].filter(Boolean).join(' · '))}</small></span></button>`;
    els.pickerList.innerHTML = `${query.length > 1 ? '' : '<button type="button" class="cl-pick" data-pick="sample"><span class="cl-pick-blank"></span><span><strong>Sample card</strong><small>Drawn for the lab</small></span></button>'}${list.map(button).join('')}${query.length > 1 && !list.length ? '<p class="cl-subtitle">No card found. Try the name and number, like Absol 67.</p>' : ''}`;
    for (const btn of els.pickerList.querySelectorAll('[data-pick]')) {
      btn.addEventListener('click', () => {
        setCard(btn.dataset.pick === 'sample' ? null : list[Number(btn.dataset.pick)]);
        togglePicker(false);
      });
    }
  }

  function togglePicker(open) {
    els.picker.hidden = !open;
    els.swapCard.setAttribute('aria-expanded', String(open));
    if (open) renderPicker();
  }

  // ── Magnifier that follows the pointer over a card ────────────────────────
  const LENS = 3.2;
  function moveLens(stageEl, side, e) {
    if (!state.lens || e.target.closest('.cl-hotspot-pin')) return hideLens();
    const box = stageEl.getBoundingClientRect();
    const x = (e.clientX - box.left) / box.width;
    const y = (e.clientY - box.top) / box.height;
    if (x < 0 || y < 0 || x > 1 || y > 1) return hideLens();
    let lens = stageEl.querySelector('.cl-lens');
    if (!lens) {
      lens = document.createElement('div');
      lens.className = 'cl-lens';
      lens.innerHTML = `<div>${specimenSvg({ tier: state.tierCode, side, look: state.look, image: state.picture })}</div>`;
      stageEl.append(lens);
    }
    const lift = e.pointerType === 'touch' ? 92 : 0; // keep the view clear of the finger
    const r = lens.offsetWidth / 2 || 80;
    lens.hidden = false;
    lens.style.transform = `translate(${x * box.width - r}px, ${y * box.height - r - lift}px)`;
    const inner = lens.firstElementChild;
    inner.style.width = `${box.width * LENS}px`;
    inner.style.transform = `translate(${r - x * box.width * LENS}px, ${r - y * box.height * LENS}px)`;
  }
  function hideLens() {
    for (const lens of qa('.cl-lens')) lens.hidden = true;
  }

  function updatePhotoTransform() {
    const maxPan = Math.max(0, (state.photoZoom - 1) * 140);
    state.photoPanX = Math.max(-maxPan, Math.min(maxPan, state.photoPanX));
    state.photoPanY = Math.max(-maxPan, Math.min(maxPan, state.photoPanY));
    els.photoImg.style.transform =
      `translate(calc(-50% + ${state.photoPanX.toFixed(1)}px), calc(-50% + ${state.photoPanY.toFixed(1)}px)) scale(${state.photoZoom.toFixed(2)})`;
    els.zoomSlider.value = String(state.photoZoom);
    els.zoomReadout.textContent = `${state.photoZoom.toFixed(1)}×`;
    els.photoHint.hidden = state.photoZoom > 1.05;
  }

  function updatePhotoVisibility() {
    const hasPhoto = Boolean(state.userPhotoDataUrl);
    els.compareLayout.classList.toggle('has-photo', hasPhoto);
    els.photoCard.hidden = !hasPhoto;
    if (hasPhoto && els.photoImg.src !== state.userPhotoDataUrl) {
      els.photoImg.onerror = () => {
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
    els.recTitle.textContent = `Looks like ${tierObj.label}`;
    els.recReason.textContent = res.reason;
    els.applyRecommended.textContent = `${isModalMode ? 'Use' : 'Show'} ${tierObj.code}`;
    els.applyRecommended.dataset.targetTier = tierObj.code;

    for (const wrap of qa('[data-check-wrap]')) {
      const id = wrap.dataset.checkWrap;
      wrap.classList.toggle('is-checked', state.checkedDefects.has(id));
    }
  }

  function renderSpecimenStage(stageEl, side, tier) {
    const svg = specimenSvg({ tier: tier.code, side, look: state.look, image: state.picture, label: `${tier.label} card, ${side}` });
    const pins = tier.hotspots
      .filter((h) => h.side === side)
      .map((h) => `
        <button type="button"
          class="cl-hotspot-pin"
          style="left:${h.x}%;top:${h.y}%;--tier:${tier.color}"
          data-hotspot-id="${h.id}"
          aria-label="Inspect flaw ${h.num}: ${escapeHtml(h.title)}"
          aria-pressed="false">${h.num}</button>
      `).join('');
    stageEl.innerHTML = svg + pins;

    for (const pin of stageEl.querySelectorAll('.cl-hotspot-pin')) {
      pin.addEventListener('click', () => selectHotspot(pin.dataset.hotspotId, { autoSwitchSide: false }));
    }
  }

  function updateTierView() {
    const tier = getTier();
    const idx = TIER_RANK[tier.code];
    root.style.setProperty('--cl-tier-color', tier.color);

    // Tier selector pills
    for (const btn of qa('[data-tier-btn]')) {
      const active = btn.dataset.tierBtn === tier.code;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    }

    // Summary card
    els.summaryCode.textContent = tier.code;
    els.summaryName.textContent = tier.label;
    els.summaryMult.textContent = fmtMult(tier.defaultMultiplier);
    els.passesTitle.textContent = `Fine for ${tier.code}`;
    els.summaryDesc.textContent = tier.summary;
    els.passesList.innerHTML = tier.passes.map((p) => `<li>${escapeHtml(p)}</li>`).join('');
    els.disqualifiesList.innerHTML = tier.disqualifies.map((d) => `<li>${escapeHtml(d)}</li>`).join('');

    // Step controls
    els.prevTier.disabled = idx <= 0;
    els.nextTier.disabled = idx >= TIER_ORDER.length - 1;
    els.stepLabel.textContent = tier.label;

    // Front + Back Specimens
    renderSpecimenStage(els.frontStage, 'front', tier);
    renderSpecimenStage(els.backStage, 'back', tier);
    const frontCount = tier.hotspots.filter((h) => h.side === 'front').length;
    const backCount = tier.hotspots.filter((h) => h.side === 'back').length;
    els.frontPinCount.textContent = `${frontCount} flaw${frontCount === 1 ? '' : 's'}`;
    els.backPinCount.textContent = `${backCount} flaw${backCount === 1 ? '' : 's'}`;

    // Defect quick-selector chips
    els.defectStrip.innerHTML = tier.hotspots.map((h) => `
      <button type="button" class="cl-defect-chip" data-hotspot-id="${h.id}" aria-pressed="false">
        <span class="cl-defect-chip-num">${h.num}</span>
        <span>${escapeHtml(h.title)}</span>
      </button>
    `).join('');
    for (const chip of els.defectStrip.querySelectorAll('.cl-defect-chip')) {
      chip.addEventListener('click', () => selectHotspot(chip.dataset.hotspotId, { autoSwitchSide: true }));
    }

    // Matrix highlight
    for (const cell of qa('[data-matrix-col]')) {
      cell.classList.toggle('is-active-col', cell.dataset.matrixCol === tier.code);
    }

    updateSideToggleUi();
    updateHotspotUi();
  }

  // Event bindings
  for (const btn of qa('[data-tier-btn]')) {
    btn.addEventListener('click', () => applyTier(btn.dataset.tierBtn));
  }

  for (const btn of qa('[data-matrix-tier]')) {
    btn.addEventListener('click', () => applyTier(btn.dataset.matrixTier));
  }

  for (const btn of qa('[data-side-btn]')) {
    btn.addEventListener('click', () => {
      state.viewSide = btn.dataset.sideBtn;
      updateSideToggleUi();
    });
  }

  for (const btn of qa('[data-lamp]')) {
    if (btn === els.stage) continue;
    btn.addEventListener('click', () => {
      state.lamp = btn.dataset.lamp;
      updateLamp();
    });
  }
  function updateLamp() {
    root.dataset.lamp = state.lamp;
    els.stage.dataset.lamp = state.lamp;
    for (const btn of qa('button[data-lamp]')) {
      const on = btn.dataset.lamp === state.lamp;
      btn.classList.toggle('is-active', on);
      btn.setAttribute('aria-pressed', String(on));
    }
  }

  els.scopeIn.addEventListener('click', () => {
    state.scope *= 0.62;
    updateHotspotUi();
  });
  els.scopeOut.addEventListener('click', () => {
    state.scope /= 0.62;
    updateHotspotUi();
  });

  els.lensToggle.addEventListener('click', () => {
    state.lens = !state.lens;
    els.lensToggle.classList.toggle('is-active', state.lens);
    els.lensToggle.setAttribute('aria-pressed', String(state.lens));
    els.stage.classList.toggle('has-lens', state.lens);
    hideLens();
  });
  for (const [stageEl, side] of [[els.frontStage, 'front'], [els.backStage, 'back']]) {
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
    const tier = getTier();
    const list = tier.hotspots;
    if (!list.length) return;
    const idx = list.findIndex((h) => h.id === state.activeHotspotId);
    const prev = list[(idx - 1 + list.length) % list.length];
    selectHotspot(prev.id, { autoSwitchSide: true });
  });

  els.nextPin.addEventListener('click', () => {
    const tier = getTier();
    const list = tier.hotspots;
    if (!list.length) return;
    const idx = list.findIndex((h) => h.id === state.activeHotspotId);
    const next = list[(idx + 1) % list.length];
    selectHotspot(next.id, { autoSwitchSide: true });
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

  for (const btn of qa('[data-zoom-preset]')) {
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

  if (els.removePhoto) {
    els.removePhoto.addEventListener('click', () => {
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
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === 'string') {
          state.userPhotoDataUrl = reader.result;
          state.photoZoom = 1;
          state.photoPanX = 0;
          state.photoPanY = 0;
          updatePhotoVisibility();
        }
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
      // Double-tap zoom toggle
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
  for (const input of qa('[data-check-input]')) {
    input.addEventListener('change', () => {
      if (input.checked) state.checkedDefects.add(input.value);
      else state.checkedDefects.delete(input.value);
      updateWizardUi();
    });
  }

  els.wizardReset.addEventListener('click', () => {
    state.checkedDefects.clear();
    for (const input of qa('[data-check-input]')) input.checked = false;
    updateWizardUi();
  });

  els.applyRecommended.addEventListener('click', () => {
    const targetTier = els.applyRecommended.dataset.targetTier || 'NM';
    applyTier(targetTier, { notifyParent: true });
    els.specimensGrid.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  });

  // Initial render
  updateTierView();
  updateLamp();
  setCard(opts.card || null);
  updatePhotoVisibility();
  updateWizardUi();

  return {
    getTier: () => state.tierCode,
    setTier: (code) => applyTier(code),
    setCard,
    setUserPhoto: (dataUrl) => {
      state.userPhotoDataUrl = dataUrl || null;
      state.photoZoom = 1;
      state.photoPanX = 0;
      state.photoPanY = 0;
      updatePhotoVisibility();
    },
    destroy: () => {
      root.remove();
    }
  };
}

/* ==========================================================================
   Modal Side-by-Side Condition Comparator
   ========================================================================== */

let activeModalCleanup = null;

export function openConditionComparator(opts = {}) {
  if (typeof activeModalCleanup === 'function') {
    activeModalCleanup();
  }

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
          <p class="cl-modal-subtitle">Compare your card with each condition</p>
        </div>
        <button type="button" class="cl-modal-close" data-modal-close aria-label="Close condition comparator">×</button>
      </div>
      <div class="cl-modal-body" data-modal-body></div>
      <div class="cl-modal-footer">
        <div class="cl-modal-footer-status">Selected: <strong data-modal-selected-label>${initialTierObj.label} (${initialTierObj.code} · ${fmtMult(initialTierObj.defaultMultiplier)})</strong></div>
        <div style="display:flex;gap:8px;align-items:center;">
          <button type="button" class="cl-btn" data-modal-cancel>Cancel</button>
          <button type="button" class="cl-btn cl-btn-accent" data-modal-apply >Use ${initialTierObj.code}</button>
        </div>
      </div>
    </div>
  `;

  document.body.appendChild(backdrop);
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
    }
  });

  const closeModal = () => {
    document.removeEventListener('keydown', onKeyDown);
    document.body.style.overflow = prevBodyOverflow;
    if (controller) controller.destroy();
    backdrop.remove();
    activeModalCleanup = null;
  };

  const onKeyDown = (e) => {
    if (e.key === 'Escape') closeModal();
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

  // Focus close button for keyboard accessibility
  backdrop.querySelector('[data-modal-close]').focus();

  return { close: closeModal, setTier: (code) => controller && controller.setTier(code) };
}
