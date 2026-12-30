/**
 * Interactive Card Condition & Visual Defect Lab (Pure ES6, zero build).
 * Exports:
 *   - CONDITIONS
 *   - getConditionByCode(code)
 *   - renderConditionLab(containerEl, opts)
 *   - openConditionComparator(opts)
 */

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

/**
 * Exact 5 ungraded condition tiers aligned with TCGplayer standards & CONTRACTS.md.
 */
export const CONDITIONS = [
  {
    code: 'NM',
    label: 'Near Mint',
    shortLabel: 'Near Mint',
    defaultMultiplier: 1.00,
    color: '#10b981',
    summary: 'Fresh out of a booster pack or lightly handled. Looks crisp at arm’s length with at most 1–2 tiny, hard-to-spot specks or faint factory lines.',
    passes: [
      'Clean corners with sharp cuts and crisp blue ink to the edge',
      '0–2 pinpoint white ticks on the back edge only visible up close',
      'Clean holo foil with no visible scratching face-on (maybe 1 faint factory print line)',
      'Flat, rigid card stock with zero dents, bends, or moisture ripple'
    ],
    disqualifies: [
      '3+ scattered white specks or any whitening cluster along an edge',
      'Visible parallel holo scratches or cloudy smudged surface wear',
      'Any binder dent, fingernail indent, edge nick, or light corner crease',
      'Noticeable border silvering along multiple inches of the front rim'
    ],
    defects: [
      '1–2 pinpoint white edge ticks',
      'Faint factory roller print line',
      'Single microscopic surface speck',
      'Near-zero edge silvering'
    ],
    hotspots: [
      {
        id: 'nm-f1', num: 1, side: 'front', x: 64, y: 24,
        title: 'Faint Factory Print Line',
        defectType: 'print_line',
        severity: 'Minimal',
        boundary: '1–2 ultra-faint straight factory lines = still NM. Scratches that run diagonally or break the foil luster = LP or lower.',
        description: 'A razor-straight, gossamer-thin horizontal or vertical line left by the printing roller during pack manufacturing—not user wear.'
      },
      {
        id: 'nm-f2', num: 2, side: 'front', x: 94, y: 40,
        title: 'Microscopic Foil Rim Trace',
        defectType: 'edge_silvering',
        severity: 'Minimal',
        boundary: 'A single hairline glint at the foil cut = still NM. Visible shimmering strip along 1+ cm of border = LP.',
        description: 'Slight blade-cut exposure along the right holo edge, only noticeable when tilted sharply under a flashlight.'
      },
      {
        id: 'nm-b1', num: 3, side: 'back', x: 93, y: 8,
        title: 'Single Pinpoint White Tick',
        defectType: 'white_tick',
        severity: 'Minimal',
        boundary: '1–2 tiny specks = still NM; 3+ specks or a small cluster = LP; continuous white edge line = MP+.',
        description: 'A tiny speck of white paper stock peeking through the deep-blue back border. Common even straight from factory packs.'
      },
      {
        id: 'nm-b2', num: 4, side: 'back', x: 7, y: 84,
        title: 'Micro Corner Speck',
        defectType: 'corner_whitening',
        severity: 'Minimal',
        boundary: 'One barely perceptible corner pinpoint = still NM. Noticeable fuzzing or whitening on 2+ corners = LP.',
        description: 'A sub-millimeter white fleck right at the dark-blue corner curve with zero rounding or separation of layers.'
      }
    ]
  },
  {
    code: 'LP',
    label: 'Lightly Played',
    shortLabel: 'Light Play',
    defaultMultiplier: 0.85,
    color: '#84cc16',
    summary: 'Minor, honest sleeve or binder wear. Still looks very clean inside a binder or sleeve, with slight edge ticks, faint holo scratches, or light smudges.',
    passes: [
      '3–6 scattered tiny white ticks or light pinpoint whitening on 1–2 corners',
      'A few faint holo hairline scratches or a subtle light thumb smudge',
      'Minor border silvering or 1–2 very small edge nicks',
      'Completely flat card structure with zero creases, tears, or folds'
    ],
    disqualifies: [
      'Continuous white edge chipping spanning an entire side',
      'Dense crisscrossing holo scuffs that dull the artwork sheen',
      'Any visible crease, fold, peeling layer, pinhole, or ink mark',
      'Deep binder dents or bent/softened rounded corners'
    ],
    defects: [
      '3–6 scattered white edge ticks',
      'Light foil border silvering',
      'Faint parallel holo hairlines',
      'Light removable-looking thumb smudge',
      'Minor pinpoint corner whitening',
      'Tiny surface rub / sleeve scuff'
    ],
    hotspots: [
      {
        id: 'lp-f1', num: 1, side: 'front', x: 35, y: 31,
        title: 'Faint Holo Hairline Scratches',
        defectType: 'holo_scratches',
        severity: 'Minor',
        boundary: '2–5 light hairlines visible mainly at an angle = LP. Dense cloudy clusters visible head-on = MP–HP.',
        description: 'Fine parallel hairlines in the rainbow foil layer from sliding in and out of an unlined sleeve or stack.'
      },
      {
        id: 'lp-f2', num: 2, side: 'front', x: 6, y: 35,
        title: 'Light Border Silvering',
        defectType: 'edge_silvering',
        severity: 'Minor',
        boundary: 'Short intermittent foil glint on 1 side = LP. Thick continuous silver flake strip across borders = MP+.',
        description: 'Minor ink lift along the outer foil rim exposing sparkling metallic silver underneath, common on older WOTC/BW holos.'
      },
      {
        id: 'lp-f3', num: 3, side: 'front', x: 68, y: 69,
        title: 'Light Fingerprint Smudge',
        defectType: 'fingerprint',
        severity: 'Minor',
        boundary: 'Faint skin-oil sheen with clean card stock = LP. Sticky residue, dirt buildup, or staining = MP–HP.',
        description: 'A faint cloudy oil print on the glossy laminate layer. Never scrub aggressively with water—dry microfiber only, or leave graded conservatively.'
      },
      {
        id: 'lp-b1', num: 4, side: 'back', x: 93, y: 26,
        title: 'Scattered White Ticks (Cluster)',
        defectType: 'white_tick',
        severity: 'Minor',
        boundary: '1–2 tiny specks = still NM; 3+ specks or a small cluster = LP; continuous white edge line = MP+.',
        description: 'Multiple discrete pinpoint chips along the dark-blue contrast border. Each tick is small, yet together they push the card out of NM.'
      },
      {
        id: 'lp-b2', num: 5, side: 'back', x: 8, y: 92,
        title: 'Minor Corner Whitening',
        defectType: 'corner_whitening',
        severity: 'Minor',
        boundary: 'Pinpoint white lip on 1–2 corners = LP. Rounded, blunted, or frayed corners exposing cardboard = MP–HP.',
        description: 'Slight edge-blue wear exposing a thin crisp crescent of white stock at the corner tip while keeping the corner shape sharp.'
      },
      {
        id: 'lp-b3', num: 6, side: 'back', x: 64, y: 54,
        title: 'Light Back Surface Rub',
        defectType: 'surface_scuff',
        severity: 'Minor',
        boundary: 'Faint dulling patch only seen under angled light = LP. Heavy matte scratch trails or scuff whitening = MP–HP.',
        description: 'Very subtle matte abrasion lines caused by cards rubbing face-to-back in a storage box without sleeves.'
      }
    ]
  },
  {
    code: 'MP',
    label: 'Moderately Played',
    shortLabel: 'Mod Play',
    defaultMultiplier: 0.68,
    color: '#f59e0b',
    summary: 'Clearly used card with obvious border wear, whitening strips, noticeable holo scratches, minor dents, or a very small corner micro-crease.',
    passes: [
      'Noticeable whitening clusters, short edge strips, or light corner rounding',
      'Moderate crisscrossing holo scratches visible even without bright glare',
      'A small shallow binder dent / fingernail indent or edge nick',
      'At most one very short hairline edge/corner micro-crease (no big broken fold)'
    ],
    disqualifies: [
      'Long continuous heavy white edge chipping around most of the card',
      'Large structural crease crossing through artwork or cracking ink heavily',
      'Deep folds, peeling/delamination, pinholes, rips, or ink/marker',
      'Water warping, wavy cardstock, or brownish tide-line staining'
    ],
    defects: [
      'Whitening clusters & short white edge strips',
      'Moderate crisscrossing holo scratches',
      'Shallow binder dent / fingernail indent',
      'Continuous light border silvering',
      'Small edge nick or light corner rounding',
      'Tiny hairline corner micro-crease',
      'Cloudy surface smudge / grime'
    ],
    hotspots: [
      {
        id: 'mp-f1', num: 1, side: 'front', x: 45, y: 29,
        title: 'Crisscrossing Holo Scratches',
        defectType: 'holo_scratches',
        severity: 'Moderate',
        boundary: 'Visible scratches in normal room lighting = MP. Dense opaque frosting that hides holo sparkle = HP.',
        description: 'Multiple overlapping scratch directions across the foil window that clearly catch light at almost any viewing angle.'
      },
      {
        id: 'mp-f2', num: 2, side: 'front', x: 78, y: 63,
        title: 'Binder Dent / Fingernail Indent',
        defectType: 'dent_indent',
        severity: 'Moderate',
        boundary: '1 subtle shallow dimple with intact ink = MP. Multiple deep dents or ink-cracking pressure marks = HP.',
        description: 'A crescent-shaped depression pressed into the card fibers by a binder D-ring or fingernail, visible as a curved shadow under raking light.'
      },
      {
        id: 'mp-f3', num: 3, side: 'front', x: 96, y: 26,
        title: 'Edge Nick / Rim Ding',
        defectType: 'edge_nick',
        severity: 'Moderate',
        boundary: 'Minor dent along border without fiber split = MP. Torn/missing chunk or peeling lip = HP–DMG.',
        description: 'A tiny sharp bite or compressed bump on the outer yellow border where the card bumped a hard table or tin edge.'
      },
      {
        id: 'mp-f4', num: 4, side: 'front', x: 16, y: 88,
        title: 'Hairline Corner Micro-Crease',
        defectType: 'light_crease',
        severity: 'Moderate',
        boundary: 'Short (< 1 cm) hairline stress bend on border = MP (conservative sellers list HP). Crease into artwork or cracking white = HP–DMG.',
        description: 'A short subtle bend mark where cardstock fibers began to stress near the bottom corner without creating a full white crack.'
      },
      {
        id: 'mp-b1', num: 5, side: 'back', x: 7, y: 40,
        title: 'Short White Edge Strip',
        defectType: 'edge_chipping',
        severity: 'Moderate',
        boundary: 'Short intermittent white strips (< 1 side) = MP. Continuous heavy white border flaking around 2+ sides = HP.',
        description: 'Individual ticks have merged together into a continuous thin strip of exposed white cardstock along the blue border.'
      },
      {
        id: 'mp-b2', num: 6, side: 'back', x: 92, y: 92,
        title: 'Light Corner Rounding',
        defectType: 'corner_whitening',
        severity: 'Moderate',
        boundary: 'Noticeable whitening & slight softening = MP. Fuzzy blunted mushroomed corner exposing brown core = HP–DMG.',
        description: 'The factory-cut curve has started flattening out and lifting blue pigment around the tip of the corner.'
      },
      {
        id: 'mp-b3', num: 7, side: 'back', x: 38, y: 68,
        title: 'Back Ring-Binder Dimple',
        defectType: 'dent_indent',
        severity: 'Moderate',
        boundary: 'Visible pressure oval under tilt light = MP. Creased ring imprint cracking ink on the front = HP–DMG.',
        description: 'An indented oval impression transmitted through a stacked binder page, leaving a distinct shadow ring on the blue back.'
      }
    ]
  },
  {
    code: 'HP',
    label: 'Heavily Played',
    shortLabel: 'Heavy Play',
    defaultMultiplier: 0.48,
    color: '#f97316',
    summary: 'Heavy play wear visible across the whole card. Still intact, sleeve-playable, and authentic, but shows major chipping, heavy scuffs, multiple dents, or clear creases.',
    passes: [
      'Extensive white edge chipping and frayed/blunted rounded corners',
      'Dense holo scuffing or heavy surface cloudiness/grime across artwork',
      'Clear fiber-breaking crease (white vein line) still lying relatively flat',
      'Multiple deep binder dents or extensive foil silvering / flaking'
    ],
    disqualifies: [
      'Card ripped/torn, missing pieces, or split through the cardboard core',
      'Extreme deep 180° fold making the card hinge or fail to lie flat',
      'Pinhole, staple puncture, severe water warping/staining, or heavy ink/writing',
      'Peeling/delaminating front layer curling away from the backing'
    ],
    defects: [
      'Continuous heavy white edge chipping',
      'Frayed / blunted rounded corners',
      'Clear fiber-breaking crease with white vein',
      'Dense opaque holo scratching & scuffing',
      'Heavy border silvering & foil flaking',
      'Multiple deep dents & grime patches'
    ],
    hotspots: [
      {
        id: 'hp-f1', num: 1, side: 'front', x: 24, y: 22,
        title: 'Fiber-Breaking Crease',
        defectType: 'heavy_crease',
        severity: 'Major',
        boundary: 'Single flat crease cracking ink across corner/art = HP. Deep hinged fold, multiple crossing creases, or split paper = DMG.',
        description: 'A distinct crease line that snapped the ink coating and card fibers, showing a sharp white stress crack on the front artwork.'
      },
      {
        id: 'hp-f2', num: 2, side: 'front', x: 56, y: 36,
        title: 'Dense Holo Scuffing',
        defectType: 'surface_scuff',
        severity: 'Major',
        boundary: 'Heavy matte frosting dulling rainbow luster = HP. Scraped-through bare cardboard or peeling foil = DMG.',
        description: 'Heavy sliding wear has left dense frosted patches and opaque scrapes obscuring the card’s holographic pattern.'
      },
      {
        id: 'hp-f3', num: 3, side: 'front', x: 93, y: 58,
        title: 'Heavy Foil Flaking & Silvering',
        defectType: 'edge_silvering',
        severity: 'Major',
        boundary: 'Wide continuous silver strip flaking inward onto border = HP. Delaminated curled paper edge = DMG.',
        description: 'Thick chipped flakes along the border expose bright silver foil and raw white stock right up to the inner frame.'
      },
      {
        id: 'hp-b1', num: 4, side: 'back', x: 7, y: 52,
        title: 'Continuous Heavy Edge Chipping',
        defectType: 'edge_chipping',
        severity: 'Major',
        boundary: 'Long jagged white strip spanning entire edge = HP. Missing torn chunks or peeled core layers = DMG.',
        description: 'Heavy unsleeved shuffling chewed away continuous stretches of deep-blue ink down to rough exposed white stock.'
      },
      {
        id: 'hp-b2', num: 5, side: 'back', x: 92, y: 10,
        title: 'Frayed / Blunted Corner',
        defectType: 'corner_whitening',
        severity: 'Major',
        boundary: 'Softened, fuzzy, layered corner tip = HP. Split peeling flap you can lift with a fingernail = DMG.',
        description: 'The corner is heavily rounded and slightly fuzzy with swollen white paper plies visible around the arc.'
      },
      {
        id: 'hp-b3', num: 6, side: 'back', x: 30, y: 24,
        title: 'Back Crease Vein',
        defectType: 'heavy_crease',
        severity: 'Major',
        boundary: 'Visible cracked white vein on back matching front stress = HP. Hinged fold causing card to flop open = DMG.',
        description: 'Deep stress bends almost always push through both faces, popping out starkly as a bright jagged white crack on the dark-blue back.'
      },
      {
        id: 'hp-b4', num: 7, side: 'back', x: 66, y: 72,
        title: 'Deep Matte Scuff Patch',
        defectType: 'surface_scuff',
        severity: 'Major',
        boundary: 'Large cloudy rub patches reducing color saturation = HP. Ink bleed, permanent marker, or torn paper = DMG.',
        description: 'Extensive abrasion across the glossy blue laminate from years of tabletop play on bare wooden or laminate surfaces.'
      }
    ]
  },
  {
    code: 'DMG',
    label: 'Damaged',
    shortLabel: 'Damaged',
    defaultMultiplier: 0.28,
    color: '#ef4444',
    summary: 'Severe structural or liquid/ink damage affecting card integrity, flatness, or legality. Only appropriate for binder fillers, nostalgia copies, or heavy budget buyers.',
    passes: [
      'Authentic card showing severe structural, moisture, ink, or tear damage',
      'Always disclose the exact damage defect clearly with close-up photos'
    ],
    disqualifies: [
      'Note: Cards torn completely in half or missing large chunks may be unsellable / non-tournament-legal even in sleeves'
    ],
    defects: [
      'Heavy fold / hinged crease bisecting card',
      'Peeling / corner delamination',
      'Water warping & dried tide-line stain',
      'Pinhole / staple puncture',
      'Ink / pen / permanent marker stain',
      'Edge tear / missing paper bite'
    ],
    hotspots: [
      {
        id: 'dmg-f1', num: 1, side: 'front', x: 50, y: 49,
        title: 'Heavy Structural Fold / Hinge',
        defectType: 'heavy_fold',
        severity: 'Severe',
        boundary: 'Any 180° fold, crossing crease web, or hinged bend that prevents the card from lying flat = DMG automatically.',
        description: 'A deep crushed fold spanning edge-to-edge across the entire artwork. Fibers are fractured so severely that the card bends like a hinge.'
      },
      {
        id: 'dmg-f2', num: 2, side: 'front', x: 89, y: 12,
        title: 'Peeling / Corner Delamination',
        defectType: 'peeling',
        severity: 'Severe',
        boundary: 'Any separated foil/top ply curling away from the brown cardboard core = DMG immediately.',
        description: 'The laminated holo front layer has split and curled back from the inner black/tan cardstock core—very common on humid or pocket-washed cards.'
      },
      {
        id: 'dmg-f3', num: 3, side: 'front', x: 30, y: 84,
        title: 'Water Warping & Tide Stain',
        defectType: 'water_damage',
        severity: 'Severe',
        boundary: 'Any swollen wavy ripple, crusted edge, or dried brownish water tide line = DMG (even if the rest looks NM).',
        description: 'Liquid saturation swells paper fibers unevenly, creating permanent wavy ridges and a discolored brownish mineral ring when it dries.'
      },
      {
        id: 'dmg-f4', num: 4, side: 'front', x: 16, y: 56,
        title: 'Pinhole / Puncture',
        defectType: 'pinhole',
        severity: 'Severe',
        boundary: 'Even a single tiny thumbtack pinhole or staple punch-through = DMG automatically.',
        description: 'A clean tiny puncture hole through all cardstock layers, instantly visible as a bright dot when held up to a phone flashlight.'
      },
      {
        id: 'dmg-f5', num: 5, side: 'front', x: 72, y: 74,
        title: 'Ink / Permanent Marker Mark',
        defectType: 'ink_stain',
        severity: 'Severe',
        boundary: 'Any pen initials, marker scribble, paint, or ink edge-filling ("inking" repairs) = DMG automatically.',
        description: 'Foreign ink absorbed permanently into the paper fibers. Note: black/blue marker used to hide white edges is treated as altered/DMG.'
      },
      {
        id: 'dmg-b1', num: 6, side: 'back', x: 8, y: 34,
        title: 'Jagged Edge Tear / Split',
        defectType: 'card_tear',
        severity: 'Severe',
        boundary: 'Any rip or tear into the border (even 2 mm) or missing chipped corner = DMG automatically.',
        description: 'A jagged rip penetrating through the dark-blue back ink and inner core fibers, permanently compromising structural integrity.'
      },
      {
        id: 'dmg-b2', num: 7, side: 'back', x: 50, y: 49,
        title: 'Deep Crushed Back Fold',
        defectType: 'heavy_fold',
        severity: 'Severe',
        boundary: 'Hinged crease cracking wide white canyon across the full blue back = DMG.',
        description: 'A stark white fractured ravine splits straight across the dark-blue back, confirming the fold broke completely through both sides.'
      },
      {
        id: 'dmg-b3', num: 8, side: 'back', x: 64, y: 85,
        title: 'Swollen Water Tide Ring',
        defectType: 'water_damage',
        severity: 'Severe',
        boundary: 'Wavy rippled edge or discolored moisture stain ring on back stock = DMG.',
        description: 'Liquid damage weakens adhesive between paper plies and leaves crisp dark-brown rings and wavy ridges across the bottom edge.'
      }
    ]
  }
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
      { id: 'w-ticks-1-2', label: '1–2 tiny white ticks on back edge', hint: 'Only visible when looking closely', cap: 'NM' },
      { id: 'w-ticks-3-plus', label: '3+ white ticks or small whitening cluster', hint: 'Scattered specks on dark-blue back border', cap: 'LP' },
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
      reason: 'No wear defects checked yet. If the card is crisp and flat with clean edges, it grades Near Mint.',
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
    stackNote = ` Stacking rule: ${byTier.LP.length} separate LP-level defects combine conservatively to MP.`;
  } else if (worstRank === 2 && byTier.MP.length >= 3) {
    worstRank = 3;
    stackNote = ` Stacking rule: ${byTier.MP.length} separate MP-level defects combine conservatively to HP.`;
  }

  const tier = TIER_ORDER[worstRank];
  const baseWorstTier = TIER_ORDER[
    checked.reduce((mx, i) => Math.max(mx, TIER_RANK[i.cap]), 0)
  ];
  const drivers = byTier[baseWorstTier];
  const driverText = drivers.map((d) => `"${d.label}"`).join(', ');

  let reason;
  if (tier === 'NM') {
    reason = `Only pack-fresh tolerances checked (${driverText}) — still qualifies as Near Mint.`;
  } else if (stackNote) {
    reason = `Multiple minor defects checked (${driverText}).${stackNote}`;
  } else {
    reason = `Capped at ${tier} because you checked ${driverText}.`;
  }

  return { tier, reason, cappedBy: drivers };
}

/**
 * Full Tier-vs-Tier Comparison Matrix rows.
 */
const MATRIX_ROWS = [
  {
    category: 'Value Multiplier',
    NM: '100% (1.00×)',
    LP: '85% (0.85×)',
    MP: '68% (0.68×)',
    HP: '48% (0.48×)',
    DMG: '28% (0.28×)'
  },
  {
    category: 'Edge Whitening / Ticks',
    NM: '0–2 pinpoint specks',
    LP: '3–6 specks or light cluster',
    MP: 'Short white edge strips',
    HP: 'Long continuous chipping',
    DMG: 'Flaking, missing chunks'
  },
  {
    category: 'Corners',
    NM: 'Sharp; ≤1 micro fleck',
    LP: 'Pinpoint white on 1–2',
    MP: 'Light rounding / dings',
    HP: 'Blunted, frayed layers',
    DMG: 'Bent back, split, or torn'
  },
  {
    category: 'Holo Foil Scratches',
    NM: 'None visible face-on',
    LP: '1–5 faint tilt hairlines',
    MP: 'Moderate crisscrossing',
    HP: 'Dense frosted scuffing',
    DMG: 'Scraped bare / missing'
  },
  {
    category: 'Silvering & Print Lines',
    NM: '≤1 faint factory line',
    LP: 'Light rim silvering',
    MP: 'Noticeable silver strip',
    HP: 'Wide flaking silver edge',
    DMG: 'Exposed peeling foil'
  },
  {
    category: 'Fingerprints & Smudges',
    NM: 'Clean glossy surface',
    LP: 'Faint removable oil print',
    MP: 'Cloudy smudge / light grime',
    HP: 'Heavy grime or dull rub',
    DMG: 'Sticky residue / stains'
  },
  {
    category: 'Dents & Indents',
    NM: 'None',
    LP: 'None (maybe invisible)',
    MP: '1 shallow binder indent',
    HP: 'Multiple or deep dents',
    DMG: 'Crushed gouge / warp'
  },
  {
    category: 'Creases & Folds',
    NM: 'None — completely flat',
    LP: 'None — completely flat',
    MP: 'At most tiny edge micro-bend',
    HP: 'Flat fiber-breaking crease',
    DMG: 'Deep 180° hinged fold'
  },
  {
    category: 'Peeling, Tears & Pinholes',
    NM: 'None',
    LP: 'None',
    MP: 'None',
    HP: 'None',
    DMG: 'Any peel, tear, or pinhole'
  },
  {
    category: 'Water & Ink / Stains',
    NM: 'None',
    LP: 'None',
    MP: 'None',
    HP: 'Minimal tiny ink speck',
    DMG: 'Water warp, ring, or marker'
  }
];

/* ==========================================================================
   SVG Defect Layers — Front (Gold/Holo Card) & Back (Classic Dark-Blue Card)
   Coordinate space: viewBox="0 0 250 350"
   ========================================================================== */

function buildFrontDefectsSvg(tier, uid) {
  if (tier === 'NM') {
    return `
      <!-- Faint factory roller print line -->
      <line x1="22" y1="84" x2="228" y2="84" stroke="rgba(255,255,255,0.28)" stroke-width="0.65" />
      <!-- Microscopic right foil rim trace -->
      <line x1="242" y1="126" x2="242" y2="152" stroke="#f8fafc" stroke-width="0.9" opacity="0.55" />
    `;
  }

  if (tier === 'LP') {
    return `
      <!-- Light border silvering on left edge -->
      <path d="M8,104 L9,146 M8,158 L8.5,176" stroke="#f1f5f9" stroke-width="1.6" stroke-linecap="round" opacity="0.72" />
      <path d="M242,74 L241.5,108" stroke="#e2e8f0" stroke-width="1.2" stroke-linecap="round" opacity="0.52" />
      <!-- Faint parallel holo hairlines -->
      <g stroke="rgba(255,255,255,0.52)" stroke-width="0.75" stroke-linecap="round">
        <line x1="58" y1="92" x2="112" y2="122" />
        <line x1="68" y1="87" x2="119" y2="115" opacity="0.7" />
        <line x1="126" y1="118" x2="165" y2="96" opacity="0.55" />
        <line x1="88" y1="138" x2="140" y2="126" opacity="0.45" />
      </g>
      <!-- Light fingerprint smudge on text box -->
      <g transform="translate(170,242) rotate(-22)" opacity="0.28">
        <ellipse cx="0" cy="0" rx="18" ry="11" fill="#e2e8f0" />
        <path d="M-11,-2 Q0,-8 11,-2 M-13,2 Q0,-4 13,2 M-9,6 Q0,1 9,6" fill="none" stroke="#94a3b8" stroke-width="0.9" />
      </g>
    `;
  }

  if (tier === 'MP') {
    return `
      <!-- Noticeable intermittent silvering along edges -->
      <path d="M7,64 L8.5,186 M242.5,96 L241.5,212 M48,7 L104,7.5" stroke="#f1f5f9" stroke-width="2.1" stroke-linecap="round" opacity="0.78" />
      <!-- Moderate crisscrossing holo scratches -->
      <g stroke="rgba(255,255,255,0.68)" stroke-width="0.9" stroke-linecap="round">
        <line x1="42" y1="74" x2="148" y2="132" />
        <line x1="64" y1="68" x2="168" y2="120" opacity="0.85" />
        <line x1="158" y1="70" x2="72" y2="144" opacity="0.8" />
        <line x1="192" y1="84" x2="108" y2="146" opacity="0.65" />
        <line x1="46" y1="126" x2="132" y2="102" opacity="0.6" />
        <line x1="94" y1="74" x2="196" y2="142" opacity="0.55" />
      </g>
      <!-- Binder dent / fingernail crescent indent -->
      <g transform="translate(195,220)">
        <path d="M-11,-8 Q3,0 -8,11" fill="none" stroke="rgba(0,0,0,0.65)" stroke-width="2.6" stroke-linecap="round" />
        <path d="M-9,-8 Q5,0 -6,11" fill="none" stroke="rgba(255,255,255,0.48)" stroke-width="1.2" stroke-linecap="round" />
      </g>
      <!-- Edge nick along right border (clear of HP orb) -->
      <polygon points="246,84 246,101 236,92" fill="#f8fafc" opacity="0.94" />
      <polygon points="246,86 246,99 239,92" fill="#cbd5e1" />
      <!-- Hairline corner micro-crease bottom left -->
      <path d="M16,326 Q28,314 48,298" fill="none" stroke="rgba(15,23,42,0.55)" stroke-width="2.0" stroke-linecap="round" />
      <path d="M17,325 Q29,313 47,299" fill="none" stroke="rgba(248,250,252,0.75)" stroke-width="0.9" stroke-linecap="round" />
      <!-- Cloudy smudge patch -->
      <ellipse cx="145" cy="246" rx="26" ry="13" fill="rgba(226,232,240,0.16)" transform="rotate(-12 145 246)" />
    `;
  }

  if (tier === 'HP') {
    return `
    <!-- Heavy organic foil flaking & white edge wear (non-dashed) -->
      <path d="M3,26 L9,38 L6,58 L11,76 L7,104 L10,132 L6,158 L11,182 L7,212 L10,242 L6,268 L11,294 L7,320 L3,324 Z" fill="#f8fafc" opacity="0.88" />
      <path d="M247,32 L241,46 L243,72 L239,96 L243,124 L238,154 L242,188 L237,224 L242,258 L239,288 L244,316 L247,320 Z" fill="#f1f5f9" opacity="0.86" />
      <path d="M28,3 L48,8 L74,5 L106,9 L142,6 L178,9 L212,5 L224,3 Z" fill="#f8fafc" opacity="0.84" />
      <path d="M22,347 L46,341 L78,344 L118,340 L156,343 L192,340 L224,344 L228,347 Z" fill="#f1f5f9" opacity="0.84" />
      <!-- Deeper flaked edge bites -->
      <path d="M236,162 L246,170 L246,238 L236,232 L239,205 Z" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="0.6" />
      <path d="M4,112 L13,124 L10,168 L4,174 Z" fill="#e2e8f0" opacity="0.9" />
      <!-- Dense opaque holo scuffing -->
      <g stroke="rgba(255,255,255,0.68)" stroke-width="1.15" stroke-linecap="round">
        <line x1="34" y1="68" x2="176" y2="148" />
        <line x1="52" y1="64" x2="198" y2="140" />
        <line x1="204" y1="68" x2="48" y2="150" />
        <line x1="176" y1="62" x2="34" y2="136" />
        <line x1="36" y1="106" x2="210" y2="114" opacity="0.7" />
        <line x1="78" y1="62" x2="164" y2="156" opacity="0.8" />
        <line x1="138" y1="62" x2="84" y2="154" opacity="0.75" />
      </g>
      <!-- Frosted matte rub patches over art -->
      <ellipse cx="140" cy="118" rx="46" ry="26" fill="rgba(241,245,249,0.22)" transform="rotate(-14 140 118)" />
      <ellipse cx="96" cy="96" rx="28" ry="18" fill="rgba(226,232,240,0.18)" transform="rotate(18 96 96)" />
      <!-- Fiber-breaking crease cutting top-left across artwork -->
      <path d="M8,96 L38,80 L66,68 L104,48 L128,10" fill="none" stroke="rgba(15,23,42,0.75)" stroke-width="4.2" stroke-linejoin="round" />
      <path d="M8,96 L38,80 L66,68 L104,48 L128,10" fill="none" stroke="#f8fafc" stroke-width="1.65" stroke-linejoin="round" />
      <!-- Multiple heavy binder dents -->
      <g>
        <ellipse cx="78" cy="248" rx="13" ry="8" fill="rgba(0,0,0,0.34)" stroke="rgba(255,255,255,0.32)" stroke-width="1" />
        <path d="M168,266 Q180,278 194,264" fill="none" stroke="rgba(0,0,0,0.55)" stroke-width="2.6" stroke-linecap="round" />
        <path d="M169,264 Q180,275 193,262" fill="none" stroke="rgba(255,255,255,0.45)" stroke-width="1" />
      </g>
      <!-- Scuffed grime across lower text box -->
      <ellipse cx="122" cy="296" rx="58" ry="16" fill="rgba(120,113,108,0.24)" />
    `;
  }

  // DMG
  return `
    <!-- Heavy organic white edge wear & flaking -->
    <path d="M3,20 L10,36 L6,62 L12,86 L7,118 L11,148 L5,180 L11,210 L6,244 L12,278 L7,312 L10,330 L3,332 Z" fill="#f8fafc" opacity="0.92" />
    <path d="M247,42 L240,62 L243,92 L238,128 L243,164 L237,202 L242,238 L238,274 L243,308 L247,328 Z" fill="#f8fafc" opacity="0.9" />
    <path d="M18,3 L44,9 L76,5 L114,10 L152,5 L186,9 L204,3 Z" fill="#f8fafc" opacity="0.9" />
    <path d="M16,347 L46,340 L84,344 L126,339 L168,343 L206,339 L230,344 L232,347 Z" fill="#f8fafc" opacity="0.9" />
    <!-- Water warping & dried brown tide-line stain -->
    <path d="M6,268 Q34,252 68,274 T138,278 T206,260 T244,272 L244,344 L6,344 Z" fill="rgba(146,64,14,0.34)" />
    <path d="M6,268 Q34,252 68,274 T138,278 T206,260 T244,272" fill="none" stroke="rgba(120,53,15,0.88)" stroke-width="3.2" />
    <path d="M12,288 Q54,276 92,296 T174,292 T236,282" fill="none" stroke="rgba(255,255,255,0.24)" stroke-width="1.4" />
    <!-- Wavy shadow ripples -->
    <path d="M10,312 Q52,300 96,316 T188,308 T238,318" fill="none" stroke="rgba(0,0,0,0.4)" stroke-width="4" />
    <!-- Dense scratches across art -->
    <g stroke="rgba(255,255,255,0.62)" stroke-width="1.1">
      <line x1="36" y1="68" x2="188" y2="148" />
      <line x1="196" y1="64" x2="48" y2="146" />
      <line x1="124" y1="62" x2="96" y2="154" />
      <line x1="48" y1="118" x2="206" y2="108" />
    </g>
    <!-- Deep 180-degree hinged structural fold bisecting card -->
    <path d="M4,174 L48,166 L98,176 L146,162 L198,178 L246,168" fill="none" stroke="rgba(0,0,0,0.82)" stroke-width="6.5" stroke-linejoin="round" />
    <path d="M4,173 L48,165 L98,175 L146,161 L198,177 L246,167" fill="none" stroke="#f8fafc" stroke-width="2.4" stroke-linejoin="round" />
    <path d="M4,177 L48,169 L98,179 L146,165 L198,181 L246,171" fill="none" stroke="rgba(203,213,225,0.55)" stroke-width="1" stroke-linejoin="round" />
    <!-- Secondary diagonal crease branch -->
    <path d="M98,175 L126,112 L148,70" fill="none" stroke="rgba(0,0,0,0.65)" stroke-width="3.2" />
    <path d="M98,175 L126,112 L148,70" fill="none" stroke="#f1f5f9" stroke-width="1.25" />
    <!-- Peeling / delaminated top-right corner curling back -->
    <g>
      <!-- Raw tan cardboard core revealed -->
      <path d="M196,4 L236,4 Q246,4 246,14 L246,56 Z" fill="#c2a278" stroke="#7c5c36" stroke-width="1" />
      <path d="M204,8 L236,8 Q242,8 242,14 L242,46" fill="none" stroke="#8c6940" stroke-width="0.9" stroke-dasharray="3 2" />
      <!-- Curled foil flap shadow -->
      <path d="M196,4 L246,56 Q216,46 196,4 Z" fill="url(#${uid}-peel-grad)" stroke="#f8fafc" stroke-width="1.2" filter="drop-shadow(-2px 3px 3px rgba(0,0,0,0.6))" />
    </g>
    <!-- Pinhole puncture through left-middle -->
    <g transform="translate(60,196)">
      <circle cx="0" cy="0" r="6" fill="#e2e8f0" opacity="0.88" />
      <circle cx="0" cy="0" r="3.4" fill="#05070c" stroke="#94a3b8" stroke-width="0.8" />
    </g>
    <!-- Permanent blue/black marker scribble -->
    <path d="M150,248 Q168,236 178,256 T198,242 T214,264" fill="none" stroke="#1e1b4b" stroke-width="4.2" stroke-linecap="round" opacity="0.88" />
    <path d="M156,266 Q178,258 206,272" fill="none" stroke="#0f172a" stroke-width="3.2" stroke-linecap="round" opacity="0.78" />
  `;
}

function buildBackDefectsSvg(tier, uid) {
  if (tier === 'NM') {
    return `
      <!-- Single pinpoint white tick top-right -->
      <circle cx="234" cy="24" r="1.45" fill="#f8fafc" opacity="0.95" />
      <!-- Micro corner speck bottom-left -->
      <circle cx="15" cy="300" r="1.15" fill="#e2e8f0" opacity="0.9" />
    `;
  }

  if (tier === 'LP') {
    return `
      <!-- 3-5 scattered tiny white ticks along right & bottom dark-blue edges -->
      <circle cx="242" cy="78" r="1.7" fill="#f8fafc" />
      <circle cx="242.5" cy="91" r="1.4" fill="#f8fafc" />
      <circle cx="242" cy="103" r="1.9" fill="#f1f5f9" />
      <circle cx="242" cy="196" r="1.45" fill="#f8fafc" />
      <circle cx="7" cy="128" r="1.5" fill="#f8fafc" />
      <!-- Minor pinpoint corner whitening on bottom-left & top-right -->
      <path d="M11,334 Q16,343 27,344" fill="none" stroke="#f8fafc" stroke-width="2.1" stroke-linecap="round" />
      <path d="M226,6 Q239,7 242,18" fill="none" stroke="#e2e8f0" stroke-width="1.6" stroke-linecap="round" />
      <!-- Subtle back surface matte rub -->
      <g stroke="rgba(226,232,240,0.22)" stroke-width="0.9">
        <line x1="138" y1="172" x2="188" y2="208" />
        <line x1="146" y1="168" x2="194" y2="202" />
        <line x1="154" y1="178" x2="184" y2="214" />
      </g>
    `;
  }

  if (tier === 'MP') {
    return `
      <!-- Short white edge strip along left blue border -->
      <path d="M6.8,92 L6.8,164" stroke="#f8fafc" stroke-width="2.7" stroke-linecap="round" />
      <path d="M6.8,182 L6.8,202" stroke="#f1f5f9" stroke-width="2.1" stroke-linecap="round" />
      <!-- Multiple scattered white ticks right edge -->
      <path d="M242.5,58 L242.5,76 M242.5,112 L242.5,121 M242.5,244 L242.5,264" stroke="#f8fafc" stroke-width="2.4" stroke-linecap="round" />
      <circle cx="242" cy="144" r="1.8" fill="#f8fafc" />
      <circle cx="242" cy="186" r="2.0" fill="#f8fafc" />
      <!-- Corner whitening & slight rounding on 3 corners -->
      <path d="M214,6.5 Q242,6 243,32" fill="none" stroke="#f8fafc" stroke-width="3.2" stroke-linecap="round" />
      <path d="M214,343.5 Q241,344 243,316" fill="none" stroke="#f8fafc" stroke-width="3.8" stroke-linecap="round" />
      <path d="M7,316 Q8,342 32,343.5" fill="none" stroke="#e2e8f0" stroke-width="2.6" stroke-linecap="round" />
      <!-- Back ring-binder dimple -->
      <ellipse cx="94" cy="238" rx="16" ry="11" fill="rgba(4,9,24,0.48)" stroke="rgba(226,232,240,0.34)" stroke-width="1.3" />
      <ellipse cx="94" cy="238" rx="11" ry="7" fill="none" stroke="rgba(0,0,0,0.35)" stroke-width="1" />
      <!-- Sleeve pull rub lines -->
      <g stroke="rgba(241,245,249,0.28)" stroke-width="1.0">
        <line x1="68" y1="90" x2="182" y2="112" />
        <line x1="74" y1="102" x2="192" y2="124" />
        <line x1="142" y1="262" x2="210" y2="294" />
      </g>
    `;
  }

  if (tier === 'HP') {
    return `
      <!-- Organic jagged heavy white edge chipping on dark blue -->
      <path d="M3,22 L11,34 L6,52 L10,74 L5,96 L12,126 L6,154 L11,184 L5,212 L11,244 L6,272 L12,300 L7,322 L16,335 L3,334 Z" fill="#f8fafc" />
      <path d="M3,22 L8,38 L4,68 L9,102 L4,142 L9,176 L4,218 L8,260 L4,296 L9,326 L3,334 Z" fill="#cbd5e1" opacity="0.7" />
      <path d="M247,30 L240,46 L244,68 L239,96 L243,128 L238,162 L243,196 L239,232 L244,264 L239,296 L243,320 L247,324 Z" fill="#f8fafc" opacity="0.96" />
      <path d="M24,3 L44,9 L68,5 L96,10 L128,6 L158,10 L188,6 L216,9 L228,3 Z" fill="#f8fafc" opacity="0.95" />
      <path d="M22,347 L46,340 L76,344 L108,339 L144,343 L178,339 L208,343 L228,347 Z" fill="#f8fafc" opacity="0.96" />
      <!-- Light inner blue scuff erosion beside chipped edges -->
      <path d="M12,60 L12,285 M237,70 L237,270" stroke="rgba(226,232,240,0.22)" stroke-width="4" stroke-linecap="round" />
      <!-- Frayed blunted corners exposing white paper plies -->
      <path d="M206,3 L236,3 Q247,3 247,14 L247,44 L241,40 Q239,14 212,9 Z" fill="#f8fafc" />
      <path d="M214,4 L236,4 Q246,4 246,14 L246,34" fill="none" stroke="#d6bfa0" stroke-width="1.6" />
      <path d="M3,306 L3,336 Q3,347 14,347 L46,347 L40,340 Q14,340 9,312 Z" fill="#f8fafc" />
      <path d="M204,347 L236,347 Q247,347 247,336 L247,306 L240,312 Q240,339 212,341 Z" fill="#f8fafc" />
      <!-- Back crease vein matching front crease -->
      <path d="M122,10 L102,52 L66,74 L36,92 L6,108" fill="none" stroke="rgba(4,9,24,0.85)" stroke-width="4.5" stroke-linejoin="round" />
      <path d="M122,10 L102,52 L66,74 L36,92 L6,108" fill="none" stroke="#f8fafc" stroke-width="1.9" stroke-linejoin="round" />
      <!-- Heavy matte scuff patches -->
      <ellipse cx="164" cy="248" rx="44" ry="24" fill="rgba(226,232,240,0.2)" transform="rotate(-18 164 248)" />
      <g stroke="rgba(248,250,252,0.44)" stroke-width="1.2">
        <line x1="126" y1="262" x2="206" y2="226" />
        <line x1="132" y1="270" x2="212" y2="234" />
        <line x1="118" y1="248" x2="196" y2="216" />
      </g>
      <circle cx="88" cy="176" r="10" fill="rgba(0,0,0,0.34)" stroke="rgba(255,255,255,0.25)" stroke-width="1" />
    `;
  }

  // DMG
  return `
    <!-- Heavy organic flaking all around dark-blue border -->
    <path d="M3,20 L12,38 L6,66 L13,98 L6,136 L12,172 L5,210 L13,248 L6,286 L12,320 L3,332 Z" fill="#f8fafc" />
    <path d="M247,20 L238,44 L244,76 L237,114 L243,152 L236,192 L242,232 L237,270 L243,308 L247,330 Z" fill="#f8fafc" />
    <path d="M20,3 L52,11 L88,6 L128,11 L168,5 L206,10 L230,3 Z" fill="#f8fafc" />
    <path d="M18,347 L50,339 L92,344 L136,338 L178,343 L214,338 L232,347 Z" fill="#f8fafc" />
    <!-- Jagged edge tear / missing paper bite on left -->
    <polygon points="3,108 18,116 14,122 28,128 19,138 3,132" fill="#090d16" />
    <path d="M3,108 L18,116 L14,122 L28,128 L19,138 L3,132" fill="none" stroke="#c2a278" stroke-width="2.4" />
    <!-- Deep crushed back fold splitting dark-blue card stock -->
    <path d="M4,170 L52,162 L98,176 L152,164 L198,178 L246,166" fill="none" stroke="rgba(0,0,0,0.88)" stroke-width="7.2" stroke-linejoin="round" />
    <path d="M4,169 L52,161 L98,175 L152,163 L198,177 L246,165" fill="none" stroke="#f8fafc" stroke-width="2.8" stroke-linejoin="round" />
    <!-- Swollen water damage stain ring on bottom -->
    <path d="M6,274 Q52,254 96,282 T184,274 T244,264 L244,344 L6,344 Z" fill="rgba(120,53,15,0.42)" />
    <path d="M6,274 Q52,254 96,282 T184,274 T244,264" fill="none" stroke="rgba(217,119,6,0.68)" stroke-width="2.8" />
    <path d="M16,304 Q66,288 124,312 T234,298" fill="none" stroke="rgba(255,255,255,0.22)" stroke-width="1.5" />
    <!-- Back peeled corner matching delamination -->
    <path d="M4,4 L48,4 L4,48 Z" fill="#c2a278" />
    <path d="M4,4 L48,4 L4,48 Z" fill="url(#${uid}-peel-back)" opacity="0.45" />
    <!-- Pinhole exit dot -->
    <g transform="translate(190,196)">
      <circle cx="0" cy="0" r="6.5" fill="#e2e8f0" opacity="0.92" />
      <circle cx="0" cy="0" r="3.4" fill="#05070c" />
    </g>
  `;
}

/**
 * Crisp original non-copyrighted Front Holo Specimen SVG.
 */
function renderFrontCardSvg(tier, uid) {
  const defects = buildFrontDefectsSvg(tier, uid);
  return `
    <svg class="cl-card-svg" viewBox="0 0 250 350" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${tier} front card specimen">
      <defs>
        <linearGradient id="${uid}-gold" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#f7d560" />
          <stop offset="35%" stop-color="#eab308" />
          <stop offset="70%" stop-color="#facc15" />
          <stop offset="100%" stop-color="#b45309" />
        </linearGradient>
        <linearGradient id="${uid}-body" x1="0" y1="0" x2="0.8" y2="1">
          <stop offset="0%" stop-color="#1e293b" />
          <stop offset="50%" stop-color="#0f172a" />
          <stop offset="100%" stop-color="#172033" />
        </linearGradient>
        <linearGradient id="${uid}-holo" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#0ea5e9" />
          <stop offset="28%" stop-color="#6366f1" />
          <stop offset="55%" stop-color="#ec4899" />
          <stop offset="78%" stop-color="#10b981" />
          <stop offset="100%" stop-color="#f59e0b" />
        </linearGradient>
        <linearGradient id="${uid}-sheen" x1="0" y1="0" x2="1" y2="0.8">
          <stop offset="0%" stop-color="rgba(255,255,255,0)" />
          <stop offset="42%" stop-color="rgba(255,255,255,0.22)" />
          <stop offset="54%" stop-color="rgba(255,255,255,0.06)" />
          <stop offset="100%" stop-color="rgba(255,255,255,0)" />
        </linearGradient>
        <linearGradient id="${uid}-peel-grad" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#e2e8f0" />
          <stop offset="55%" stop-color="#94a3b8" />
          <stop offset="100%" stop-color="#facc15" />
        </linearGradient>
        <clipPath id="${uid}-card-clip">
          <rect x="3" y="3" width="244" height="344" rx="12" ry="12" />
        </clipPath>
        <clipPath id="${uid}-art-clip">
          <rect x="20" y="54" width="210" height="122" rx="4" />
        </clipPath>
      </defs>

      <g clip-path="url(#${uid}-card-clip)">
        <!-- Outer metallic gold border -->
        <rect x="3" y="3" width="244" height="344" rx="12" fill="url(#${uid}-gold)" />
        <!-- Inner foil rim highlight -->
        <rect x="13" y="13" width="224" height="324" rx="6" fill="url(#${uid}-body)" stroke="#fef08a" stroke-width="1.2" opacity="0.96" />

        <!-- Subtle card texture sheen -->
        <rect x="13" y="13" width="224" height="324" rx="6" fill="url(#${uid}-sheen)" />

        <!-- Header row: Stage + Name + HP -->
        <rect x="20" y="21" width="44" height="13" rx="6.5" fill="#334155" stroke="#eab308" stroke-width="0.9" />
        <text x="42" y="30.5" text-anchor="middle" font-size="6.4" font-weight="800" fill="#fef08a" font-family="sans-serif">STAGE 2</text>
        <text x="20" y="46" font-size="14" font-weight="800" fill="#f8fafc" font-family="sans-serif" letter-spacing="-0.2">Solarix</text>
        <text x="193" y="46" text-anchor="end" font-size="8" font-weight="700" fill="#cbd5e1" font-family="sans-serif">HP</text>
        <text x="218" y="46" text-anchor="end" font-size="14" font-weight="800" fill="#facc15" font-family="sans-serif">130</text>
        <circle cx="226" cy="41" r="6.8" fill="#0ea5e9" stroke="#e0f2fe" stroke-width="1" />
        <polygon points="226,36.5 229.5,41 226,45.5 222.5,41" fill="#e0f2fe" />

        <!-- Holo Artwork Window -->
        <rect x="18" y="52" width="214" height="126" rx="5" fill="#cbd5e1" />
        <g clip-path="url(#${uid}-art-clip)">
          <rect x="20" y="54" width="210" height="122" fill="url(#${uid}-holo)" opacity="0.88" />
          <!-- Deep twilight horizon -->
          <polygon points="20,176 20,126 76,92 124,132 178,86 230,122 230,176" fill="#0f172a" opacity="0.72" />
          <polygon points="20,176 68,128 118,154 166,118 230,152 230,176" fill="#020617" opacity="0.85" />
          <!-- Radiant Moon -->
          <circle cx="176" cy="84" r="22" fill="#fef08a" opacity="0.9" />
          <circle cx="182" cy="80" r="19" fill="url(#${uid}-holo)" opacity="0.32" />
          <!-- Abstract Crystal-Phoenix Silhouette (original artwork) -->
          <g fill="#f8fafc" opacity="0.92">
            <path d="M116,74 C106,86 102,102 108,118 L86,98 L62,106 L82,126 L58,136 L98,138 C110,148 124,148 136,138 L174,134 L148,120 L170,98 L142,104 L126,116 C132,100 128,84 116,74 Z" fill="#0f172a" stroke="#fef08a" stroke-width="1.6" stroke-linejoin="round" />
            <circle cx="116" cy="108" r="5" fill="#38bdf8" />
          </g>
          <!-- Cosmo holo sparkles -->
          <g fill="#ffffff" opacity="0.82">
            <circle cx="46" cy="72" r="2.2" />
            <circle cx="72" cy="142" r="1.4" />
            <circle cx="144" cy="78" r="1.8" />
            <circle cx="204" cy="136" r="2.0" />
            <path d="M56,110 l2,-6 2,6 6,2 -6,2 -2,6 -2,-6 -6,-2 z" />
            <path d="M196,74 l1.5,-4.5 1.5,4.5 4.5,1.5 -4.5,1.5 -1.5,4.5 -1.5,-4.5 -4.5,-1.5 z" />
          </g>
          <!-- Gloss sheen stripe -->
          <polygon points="36,54 96,54 58,176 4,176" fill="rgba(255,255,255,0.22)" />
        </g>

        <!-- Sub-art metadata bar -->
        <rect x="28" y="182" width="194" height="10" rx="3" fill="#eab308" opacity="0.88" />
        <text x="125" y="189.2" text-anchor="middle" font-size="5.8" font-weight="700" fill="#1e293b" font-family="sans-serif">PRISM WING SPECIMEN  ·  HT 5'08"  ·  WT 112 lbs</text>

        <!-- Lower Rules / Attack Box -->
        <rect x="20" y="200" width="210" height="92" rx="6" fill="rgba(15,23,42,0.72)" stroke="rgba(148,163,184,0.24)" stroke-width="0.9" />
        <!-- Attack 1 -->
        <circle cx="34" cy="218" r="5.5" fill="#0ea5e9" />
        <circle cx="47" cy="218" r="5.5" fill="#94a3b8" />
        <text x="61" y="221.5" font-size="10.2" font-weight="800" fill="#f8fafc" font-family="sans-serif">Prism Slash</text>
        <text x="218" y="221.5" text-anchor="end" font-size="10.5" font-weight="800" fill="#facc15" font-family="sans-serif">40</text>
        <line x1="29" y1="231" x2="220" y2="231" stroke="rgba(148,163,184,0.2)" stroke-width="0.8" />
        <line x1="29" y1="237" x2="188" y2="237" stroke="rgba(148,163,184,0.16)" stroke-width="0.8" />

        <!-- Attack 2 -->
        <circle cx="34" cy="256" r="5.5" fill="#0ea5e9" />
        <circle cx="47" cy="256" r="5.5" fill="#6366f1" />
        <circle cx="60" cy="256" r="5.5" fill="#f59e0b" />
        <text x="74" y="259.5" font-size="10.2" font-weight="800" fill="#f8fafc" font-family="sans-serif">Astral Flare</text>
        <text x="218" y="259.5" text-anchor="end" font-size="10.5" font-weight="800" fill="#facc15" font-family="sans-serif">120+</text>
        <line x1="29" y1="269" x2="220" y2="269" stroke="rgba(148,163,184,0.2)" stroke-width="0.8" />
        <line x1="29" y1="275" x2="205" y2="275" stroke="rgba(148,163,184,0.16)" stroke-width="0.8" />
        <line x1="29" y1="281" x2="154" y2="281" stroke="rgba(148,163,184,0.14)" stroke-width="0.8" />

        <!-- Weakness / Resistance / Retreat -->
        <rect x="20" y="299" width="210" height="17" rx="4" fill="rgba(30,41,59,0.9)" />
        <text x="28" y="310" font-size="6.4" font-weight="700" fill="#94a3b8" font-family="sans-serif">WEAK ×2</text>
        <circle cx="72" cy="307.5" r="4" fill="#ef4444" />
        <text x="102" y="310" font-size="6.4" font-weight="700" fill="#94a3b8" font-family="sans-serif">RESIST -30</text>
        <text x="172" y="310" font-size="6.4" font-weight="700" fill="#94a3b8" font-family="sans-serif">RETREAT</text>
        <circle cx="212" cy="307.5" r="3.6" fill="#cbd5e1" />
        <circle cx="221" cy="307.5" r="3.6" fill="#cbd5e1" />

        <!-- Footer serial -->
        <text x="24" y="329" font-size="7.4" font-weight="800" fill="#f8fafc" font-family="monospace">025/193</text>
        <polygon points="62,326.5 64,322.5 66,326.5 70,326.5 66.8,329 68,333 64,330.5 60,333 61.2,329 58,326.5" fill="#facc15" transform="translate(3,-1)" />
        <text x="226" y="329" text-anchor="end" font-size="6.0" fill="#94a3b8" font-family="sans-serif">SPECIMEN · ${tier}</text>

        <!-- Dynamic Defect Overlay Layer -->
        ${defects}

        <!-- Outer bevel crisp rim -->
        <rect x="3" y="3" width="244" height="344" rx="12" fill="none" stroke="rgba(255,255,255,0.2)" stroke-width="0.9" />
      </g>
    </svg>
  `;
}

/**
 * Classic deep-blue Back Specimen SVG designed for unmistakable whitening/edge contrast.
 */
function renderBackCardSvg(tier, uid) {
  const defects = buildBackDefectsSvg(tier, uid);
  return `
    <svg class="cl-card-svg" viewBox="0 0 250 350" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${tier} back card specimen">
      <defs>
        <linearGradient id="${uid}-back-border" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#173270" />
          <stop offset="50%" stop-color="#102454" />
          <stop offset="100%" stop-color="#0b1a3f" />
        </linearGradient>
        <radialGradient id="${uid}-back-field" cx="50%" cy="50%" r="62%">
          <stop offset="0%" stop-color="#3b82f6" />
          <stop offset="48%" stop-color="#1d4ed8" />
          <stop offset="100%" stop-color="#0f2559" />
        </radialGradient>
        <linearGradient id="${uid}-peel-back" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#f8fafc" />
          <stop offset="100%" stop-color="#94a3b8" />
        </linearGradient>
        <clipPath id="${uid}-back-clip">
          <rect x="3" y="3" width="244" height="344" rx="12" ry="12" />
        </clipPath>
      </defs>

      <g clip-path="url(#${uid}-back-clip)">
        <!-- Classic Deep-Blue Outer Contrast Border -->
        <rect x="3" y="3" width="244" height="344" rx="12" fill="url(#${uid}-back-border)" />
        <!-- Inner Gold Trim Line -->
        <rect x="19" y="19" width="212" height="312" rx="8" fill="url(#${uid}-back-field)" stroke="#60a5fa" stroke-width="1.2" opacity="0.96" />

        <!-- Subtle Swirling Energy Rings -->
        <g fill="none" stroke="rgba(191,219,254,0.22)" stroke-width="2">
          <ellipse cx="125" cy="175" rx="82" ry="118" transform="rotate(-14 125 175)" />
          <ellipse cx="125" cy="175" rx="64" ry="94" transform="rotate(12 125 175)" />
          <circle cx="125" cy="175" r="52" stroke="rgba(255,255,255,0.28)" stroke-width="1.6" />
        </g>

        <!-- Original Prism Sphere Centerpiece -->
        <g transform="translate(125,175)">
          <circle cx="0" cy="0" r="46" fill="#0f172a" stroke="#f8fafc" stroke-width="2.2" />
          <!-- Upper crimson-amber hemisphere -->
          <path d="M-44,0 A44,44 0 0,1 44,0 Z" fill="#dc2626" />
          <path d="M-44,0 A44,44 0 0,1 44,0 Z" fill="rgba(255,255,255,0.12)" transform="translate(-8,-10) scale(0.75)" />
          <!-- Lower cool silver-white hemisphere -->
          <path d="M-44,0 A44,44 0 0,0 44,0 Z" fill="#e2e8f0" />
          <!-- Equatorial band -->
          <rect x="-45" y="-5" width="90" height="10" fill="#0f172a" />
          <!-- Center prism ring -->
          <circle cx="0" cy="0" r="14" fill="#0f172a" stroke="#f8fafc" stroke-width="2.2" />
          <polygon points="0,-7 7,0 0,7 -7,0" fill="#38bdf8" />
        </g>

        <!-- Top & Bottom Emblem Banners -->
        <rect x="44" y="34" width="162" height="22" rx="11" fill="rgba(15,23,42,0.58)" stroke="#facc15" stroke-width="1.4" />
        <text x="125" y="48.5" text-anchor="middle" font-size="9.2" font-weight="900" fill="#fef08a" letter-spacing="1.6" font-family="sans-serif">COLLECTIBLE TCG</text>

        <rect x="44" y="294" width="162" height="22" rx="11" fill="rgba(15,23,42,0.58)" stroke="#facc15" stroke-width="1.4" />
        <text x="125" y="308.5" text-anchor="middle" font-size="9.2" font-weight="900" fill="#fef08a" letter-spacing="1.6" font-family="sans-serif">BACK CONTRAST</text>

        <!-- Dynamic Back Defect Layer -->
        ${defects}

        <!-- Crisp dark rim -->
        <rect x="3" y="3" width="244" height="344" rx="12" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="0.9" />
      </g>
    </svg>
  `;
}

/**
 * 3x Macro Circular Close-Up Loupe SVG tailored to each defect type.
 * viewBox="0 0 120 120"
 */
function renderLoupeDefectSvg(defectType, uid) {
  let body = '';
  switch (defectType) {
    case 'white_tick':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#090d16" />
        <rect x="14" y="0" width="76" height="120" fill="#173270" />
        <rect x="0" y="0" width="76" height="120" fill="#102454" />
        <!-- Crisp dark-blue border edge with bright white paper tick -->
        <line x1="76" y1="0" x2="76" y2="120" stroke="#08122b" stroke-width="2" />
        <path d="M76,34 Q68,38 71,44 Q73,47 76,47 Z" fill="#f8fafc" />
        <path d="M76,62 Q71,65 73,70 Q75,72 76,72 Z" fill="#f1f5f9" />
        <path d="M76,78 Q66,81 70,88 Q74,91 76,90 Z" fill="#f8fafc" />
        <rect x="12" y="0" width="44" height="120" fill="#1d4ed8" opacity="0.32" />
      `;
      break;
    case 'corner_whitening':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#090d16" />
        <!-- Dark-blue card corner curving across loupe -->
        <path d="M0,120 L0,26 Q0,18 18,18 L72,18 Q98,18 98,46 L98,120 Z" fill="#142d6b" stroke="#08122b" stroke-width="2" />
        <path d="M0,120 L0,38 Q0,32 16,32 L66,32 Q84,32 84,52 L84,120 Z" fill="#1e40af" opacity="0.55" />
        <!-- Exposed fuzzy white paper corner plies -->
        <path d="M62,18 Q98,18 98,56" fill="none" stroke="#f8fafc" stroke-width="11" stroke-linecap="round" />
        <path d="M65,19 Q96,20 96,54" fill="none" stroke="#cbd5e1" stroke-width="4" stroke-dasharray="3 3" />
        <path d="M70,20 Q93,22 93,50" fill="none" stroke="#d6bfa0" stroke-width="1.6" />
      `;
      break;
    case 'edge_silvering':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#090d16" />
        <rect x="28" y="0" width="92" height="120" fill="#eab308" />
        <rect x="44" y="0" width="76" height="120" fill="#1e293b" />
        <!-- Shimmering silver foil edge exposed -->
        <path d="M28,0 L35,14 L30,28 L39,46 L31,66 L41,84 L32,102 L38,120 L28,120 Z" fill="#f8fafc" />
        <path d="M31,10 L36,24 L32,48 L38,76 L31,100" fill="none" stroke="#94a3b8" stroke-width="2" />
        <circle cx="34" cy="40" r="2.2" fill="#ffffff" />
        <circle cx="36" cy="82" r="2.6" fill="#e0f2fe" />
      `;
      break;
    case 'holo_scratches':
      body = `
        <defs>
          <linearGradient id="${uid}-lh" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#0ea5e9" />
            <stop offset="45%" stop-color="#a855f7" />
            <stop offset="100%" stop-color="#10b981" />
          </linearGradient>
        </defs>
        <rect x="0" y="0" width="120" height="120" fill="url(#${uid}-lh)" />
        <g stroke="#ffffff" stroke-linecap="round">
          <line x1="8" y1="24" x2="112" y2="82" stroke-width="2.2" opacity="0.92" />
          <line x1="16" y1="16" x2="118" y2="70" stroke-width="1.3" opacity="0.72" />
          <line x1="108" y1="22" x2="14" y2="96" stroke-width="1.8" opacity="0.86" />
          <line x1="4" y1="68" x2="104" y2="42" stroke-width="1.1" opacity="0.65" />
          <line x1="28" y1="108" x2="96" y2="10" stroke-width="1.0" opacity="0.58" />
        </g>
        <g stroke="rgba(15,23,42,0.5)" stroke-width="0.9">
          <line x1="8" y1="26" x2="112" y2="84" />
          <line x1="108" y1="24" x2="14" y2="98" />
        </g>
      `;
      break;
    case 'print_line':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#1e3a8a" />
        <polygon points="0,0 120,0 120,120" fill="#6366f1" opacity="0.5" />
        <!-- Razor straight factory roller line -->
        <line x1="0" y1="60" x2="120" y2="60" stroke="#f8fafc" stroke-width="1.6" opacity="0.85" />
        <line x1="0" y1="61.5" x2="120" y2="61.5" stroke="rgba(0,0,0,0.4)" stroke-width="0.8" />
        <text x="60" y="48" text-anchor="middle" font-size="8" fill="#e2e8f0" font-family="sans-serif" font-weight="700">90° STRAIGHT</text>
      `;
      break;
    case 'fingerprint':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#1e293b" />
        <rect x="0" y="0" width="120" height="120" fill="rgba(56,189,248,0.12)" />
        <g fill="none" stroke="rgba(226,232,240,0.45)" stroke-width="2.2" transform="translate(60,60) rotate(-18)">
          <ellipse cx="0" cy="0" rx="10" ry="15" />
          <ellipse cx="0" cy="0" rx="18" ry="25" />
          <ellipse cx="0" cy="0" rx="26" ry="35" stroke-dasharray="18 6" />
          <ellipse cx="0" cy="0" rx="34" ry="44" stroke-dasharray="22 8" />
        </g>
        <ellipse cx="60" cy="60" rx="38" ry="26" fill="rgba(241,245,249,0.16)" transform="rotate(-18 60 60)" />
      `;
      break;
    case 'dent_indent':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#1d4ed8" />
        <ellipse cx="60" cy="60" rx="36" ry="24" fill="#0f2559" opacity="0.72" />
        <path d="M32,48 Q62,74 90,48" fill="none" stroke="rgba(0,0,0,0.72)" stroke-width="7" stroke-linecap="round" />
        <path d="M34,53 Q62,78 88,53" fill="none" stroke="rgba(255,255,255,0.58)" stroke-width="2.5" stroke-linecap="round" />
      `;
      break;
    case 'edge_chipping':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#090d16" />
        <rect x="34" y="0" width="86" height="120" fill="#173270" />
        <path d="M34,0 L48,12 L40,26 L54,42 L44,58 L56,74 L42,92 L50,108 L44,120 L34,120 Z" fill="#f8fafc" />
        <path d="M34,0 L41,14 L36,28 L46,44 L38,60 L48,76 L36,94 L42,110 L36,120 L34,120 Z" fill="#cbd5e1" />
      `;
      break;
    case 'edge_nick':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#090d16" />
        <path d="M0,34 L46,34 L58,52 L72,34 L120,34 L120,120 L0,120 Z" fill="#eab308" />
        <path d="M46,34 L58,52 L72,34" fill="none" stroke="#f8fafc" stroke-width="4" stroke-linejoin="round" />
        <rect x="0" y="58" width="120" height="62" fill="#1e293b" />
      `;
      break;
    case 'light_crease':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#eab308" />
        <polygon points="0,0 120,0 120,66 66,120 0,120" fill="#334155" opacity="0.4" />
        <!-- Short hairline bend mark -->
        <path d="M18,96 Q54,68 92,42" fill="none" stroke="rgba(15,23,42,0.68)" stroke-width="5" stroke-linecap="round" />
        <path d="M20,94 Q54,67 90,42" fill="none" stroke="#f8fafc" stroke-width="1.8" stroke-linecap="round" />
      `;
      break;
    case 'heavy_crease':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#1d4ed8" />
        <path d="M0,96 L32,74 L62,62 L88,36 L120,12" fill="none" stroke="#020617" stroke-width="11" stroke-linejoin="round" />
        <path d="M0,96 L32,74 L62,62 L88,36 L120,12" fill="none" stroke="#f8fafc" stroke-width="4.5" stroke-linejoin="round" />
        <path d="M0,99 L32,77 L62,65 L88,39 L120,15" fill="none" stroke="#cbd5e1" stroke-width="1.5" />
      `;
      break;
    case 'heavy_fold':
      body = `
        <rect x="0" y="0" width="120" height="58" fill="#1e3a8a" />
        <rect x="0" y="62" width="120" height="58" fill="#0f2559" />
        <!-- Deep hinged canyon -->
        <path d="M0,58 L28,54 L58,61 L88,53 L120,60" fill="none" stroke="#020617" stroke-width="14" stroke-linejoin="round" />
        <path d="M0,58 L28,54 L58,61 L88,53 L120,60" fill="none" stroke="#f8fafc" stroke-width="5.5" stroke-linejoin="round" />
        <path d="M0,62 L28,58 L58,65 L88,57 L120,64" fill="none" stroke="#d6bfa0" stroke-width="1.8" />
      `;
      break;
    case 'peeling':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#090d16" />
        <!-- Exposed tan cardboard core -->
        <rect x="18" y="18" width="102" height="102" rx="10" fill="#c2a278" stroke="#7c5c36" stroke-width="2" />
        <g stroke="#8c6940" stroke-width="1.2" stroke-dasharray="4 3">
          <line x1="22" y1="36" x2="100" y2="36" />
          <line x1="22" y1="54" x2="88" y2="54" />
        </g>
        <!-- Curled-back holo foil flap -->
        <path d="M18,118 L18,18 L112,18 Q58,52 118,118 Z" fill="#cbd5e1" stroke="#f8fafc" stroke-width="2.2" />
        <path d="M40,68 L116,118 L66,118 Z" fill="#94a3b8" opacity="0.65" />
      `;
      break;
    case 'water_damage':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#1e293b" />
        <path d="M0,54 Q26,38 56,62 T120,48 L120,120 L0,120 Z" fill="rgba(146,64,14,0.62)" />
        <path d="M0,54 Q26,38 56,62 T120,48" fill="none" stroke="#b45309" stroke-width="6" />
        <path d="M0,78 Q34,64 68,86 T120,76" fill="none" stroke="rgba(255,255,255,0.28)" stroke-width="3" />
        <path d="M0,98 Q36,84 74,104 T120,96" fill="none" stroke="rgba(0,0,0,0.42)" stroke-width="4" />
      `;
      break;
    case 'pinhole':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#334155" />
        <circle cx="60" cy="60" r="24" fill="#f8fafc" opacity="0.9" />
        <circle cx="60" cy="60" r="19" fill="#c2a278" />
        <circle cx="60" cy="60" r="13" fill="#05070c" stroke="#e2e8f0" stroke-width="1.5" />
      `;
      break;
    case 'ink_stain':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#cbd5e1" />
        <path d="M18,74 Q42,26 62,64 T102,42" fill="none" stroke="#1e1b4b" stroke-width="11" stroke-linecap="round" />
        <path d="M22,88 Q64,72 96,94" fill="none" stroke="#0f172a" stroke-width="7" stroke-linecap="round" opacity="0.82" />
        <circle cx="88" cy="36" r="10" fill="#1e1b4b" opacity="0.45" />
      `;
      break;
    case 'card_tear':
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#142d6b" />
        <polygon points="0,42 36,52 28,62 66,68 48,80 0,74" fill="#05070c" />
        <path d="M0,42 L36,52 L28,62 L66,68 L48,80 L0,74" fill="none" stroke="#d6bfa0" stroke-width="5" stroke-linejoin="round" />
        <path d="M0,42 L36,52 L28,62 L66,68 L48,80 L0,74" fill="none" stroke="#f8fafc" stroke-width="1.6" stroke-linejoin="round" />
      `;
      break;
    case 'surface_scuff':
    default:
      body = `
        <rect x="0" y="0" width="120" height="120" fill="#1e3a8a" />
        <ellipse cx="60" cy="60" rx="40" ry="26" fill="rgba(241,245,249,0.28)" transform="rotate(-18 60 60)" />
        <g stroke="#e2e8f0" stroke-width="2.2" opacity="0.68" stroke-linecap="round">
          <line x1="18" y1="74" x2="96" y2="34" />
          <line x1="26" y1="84" x2="104" y2="44" />
          <line x1="22" y1="60" x2="88" y2="28" />
          <line x1="34" y1="92" x2="98" y2="56" />
        </g>
      `;
      break;
  }

  return `
    <svg class="cl-loupe-svg" viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <defs>
        <radialGradient id="${uid}-glint" cx="28%" cy="26%" r="55%">
          <stop offset="0%" stop-color="rgba(255,255,255,0.26)" />
          <stop offset="60%" stop-color="rgba(255,255,255,0.02)" />
          <stop offset="100%" stop-color="rgba(0,0,0,0.34)" />
        </radialGradient>
      </defs>
      ${body}
      <!-- Subtle loupe crosshair ticks -->
      <g stroke="rgba(255,255,255,0.35)" stroke-width="0.9">
        <line x1="60" y1="6" x2="60" y2="14" />
        <line x1="60" y1="106" x2="60" y2="114" />
        <line x1="6" y1="60" x2="14" y2="60" />
        <line x1="106" y1="60" x2="114" y2="60" />
      </g>
      <circle cx="60" cy="60" r="60" fill="url(#${uid}-glint)" />
    </svg>
  `;
}

/* ==========================================================================
   Main Interactive Condition Lab Renderer
   ========================================================================== */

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
      <div class="cl-header">
        <div>
          <h2 class="cl-title">Condition Lab &amp; Visual Defect Guide</h2>
          <p class="cl-subtitle">Tap any tier below to compare Front &amp; Back defect specimens, zoom into real close-up loupes, or upload your card photo to grade side-by-side.</p>
        </div>
        <div class="cl-header-actions">
          <input id="${fileInputId}" class="cl-file-input" type="file" accept="image/*" aria-label="Upload your card photo to compare" />
          <label for="${fileInputId}" class="cl-btn cl-btn-accent" data-role="upload-label">Compare Your Photo</label>
        </div>
      </div>
    `}

    <!-- 5-Tier Selector Bar -->
    <div class="cl-tier-bar" role="tablist" aria-label="Card condition tiers">
      ${CONDITIONS.map((c) => `
        <button type="button"
          class="cl-tier-pill"
          role="tab"
          data-tier-btn="${c.code}"
          style="--pill-color:${c.color}"
          aria-selected="false">
          <span class="cl-tier-pill-code">${c.code}</span>
          <span class="cl-tier-pill-name">${c.shortLabel}</span>
          <span class="cl-tier-pill-mult">${fmtMult(c.defaultMultiplier)}</span>
        </button>
      `).join('')}
    </div>

    <!-- Tier Summary Card -->
    <section class="cl-panel cl-tier-summary" data-role="tier-summary">
      <div class="cl-tier-summary-head">
        <div class="cl-tier-heading-group">
          <span class="cl-tier-badge" data-role="summary-code">NM</span>
          <h3 class="cl-tier-name" data-role="summary-name">Near Mint</h3>
        </div>
        <div class="cl-tier-meta-pills">
          <span class="cl-meta-pill">Multiplier <strong data-role="summary-mult">1.00× (100%)</strong></span>
          <span class="cl-meta-pill"><strong data-role="summary-defect-count">4</strong> example defects</span>
        </div>
      </div>
      <p class="cl-tier-desc" data-role="summary-desc"></p>
      <div class="cl-pass-fail-grid">
        <div class="cl-rule-box is-pass">
          <p class="cl-rule-box-title">✓ What Passes</p>
          <ul class="cl-rule-list" data-role="passes-list"></ul>
        </div>
        <div class="cl-rule-box is-fail">
          <p class="cl-rule-box-title">✕ What Disqualifies</p>
          <ul class="cl-rule-list" data-role="disqualifies-list"></ul>
        </div>
      </div>
    </section>

    <!-- Visual Specimen & Photo Comparator Workspace -->
    <section class="cl-panel">
      <div class="cl-controls-row" style="margin-bottom:12px;">
        <div class="cl-segmented" role="group" aria-label="Specimen side view">
          <button type="button" class="cl-seg-btn" data-side-btn="front">Front</button>
          <button type="button" class="cl-seg-btn" data-side-btn="back">Back</button>
          <button type="button" class="cl-seg-btn" data-side-btn="both">Both</button>
        </div>
        <div class="cl-step-group" aria-label="Step between condition tiers">
          <button type="button" class="cl-btn cl-btn-sm" data-role="prev-tier">← Prev</button>
          <span class="cl-step-label" data-role="step-label">NM · 100%</span>
          <button type="button" class="cl-btn cl-btn-sm" data-role="next-tier">Next →</button>
        </div>
      </div>

      <div class="cl-compare-layout" data-role="compare-layout">
        <!-- User Photo Side-by-Side Loupe (shown when userPhotoDataUrl is present) -->
        <div class="cl-photo-card" data-role="photo-card" hidden>
          <div class="cl-photo-head">
            <span class="cl-photo-title">Your Card Photo</span>
            <div style="display:flex;gap:6px;align-items:center;">
              <button type="button" class="cl-btn cl-btn-sm cl-btn-ghost" data-role="toggle-reticle" aria-pressed="false">Loupe Ring</button>
              <button type="button" class="cl-btn cl-btn-sm cl-btn-ghost" data-role="reset-photo">Reset</button>
              ${isModalMode ? '' : '<button type="button" class="cl-btn cl-btn-sm cl-btn-ghost" data-role="remove-photo">Remove</button>'}
            </div>
          </div>
          <div class="cl-photo-viewport" data-role="photo-viewport" title="Drag to pan when zoomed, double-tap to zoom">
            <img class="cl-photo-img" data-role="photo-img" alt="Uploaded Pokémon card for condition inspection" draggable="false" />
            <div class="cl-photo-reticle" aria-hidden="true"></div>
            <div class="cl-photo-hint" data-role="photo-hint">Double-tap or slide to zoom 1×–4×</div>
          </div>
          <div class="cl-zoom-controls">
            <div class="cl-zoom-row">
              <span style="font-size:0.74rem;color:var(--cl-muted);">Zoom</span>
              <input type="range" class="cl-zoom-slider" data-role="zoom-slider" min="1" max="4" step="0.1" value="1" aria-label="Photo zoom level" />
              <span class="cl-zoom-readout" data-role="zoom-readout">1.0×</span>
            </div>
            <div class="cl-zoom-presets">
              <div class="cl-zoom-chip-group">
                ${[1, 2, 3, 4].map((z) => `<button type="button" class="cl-btn cl-btn-sm cl-btn-ghost" data-zoom-preset="${z}">${z}×</button>`).join('')}
              </div>
              <span style="font-size:0.7rem;color:var(--cl-muted);">Drag to pan · 1×–4×</span>
            </div>
          </div>
          <p class="cl-raking-tip"><strong>Pro Tip:</strong> Tilt holo cards ~30° under a warm phone flashlight to reveal shallow binder dents, faint scratches, and hairline creases.</p>
        </div>

        <!-- Front + Back Interactive Specimens & Callout -->
        <div class="cl-specimens-col">
          <div class="cl-specimens-grid" data-role="specimens-grid">
            <div class="cl-specimen-wrap" data-side="front">
              <div class="cl-specimen-label">
                <span>Front Specimen (Holo)</span>
                <span class="cl-specimen-label-count" data-role="front-pin-count"></span>
              </div>
              <div class="cl-card-stage" data-role="front-stage"></div>
            </div>
            <div class="cl-specimen-wrap" data-side="back">
              <div class="cl-specimen-label">
                <span>Back Specimen (Blue Edge)</span>
                <span class="cl-specimen-label-count" data-role="back-pin-count"></span>
              </div>
              <div class="cl-card-stage" data-role="back-stage"></div>
            </div>
          </div>

          <div class="cl-defect-strip" data-role="defect-strip" aria-label="Defect hotspots for selected tier"></div>

          <!-- Inline Hotspot Callout with 3x Zoomed Circular SVG Loupe -->
          <div class="cl-callout" data-role="callout" role="region" aria-live="polite" aria-label="Defect close-up loupe">
            <div class="cl-loupe-frame">
              <div data-role="loupe-svg-slot" style="width:100%;height:100%;"></div>
              <span class="cl-loupe-badge">3× LOUPE</span>
            </div>
            <div class="cl-callout-body">
              <div class="cl-callout-meta">
                <span class="cl-tag cl-tag-side" data-role="callout-side">FRONT</span>
                <span class="cl-tag cl-tag-sev" data-role="callout-sev">MINIMAL</span>
              </div>
              <h4 class="cl-callout-title" data-role="callout-title"></h4>
              <p class="cl-callout-desc" data-role="callout-desc"></p>
              <div class="cl-callout-boundary" data-role="callout-boundary"></div>
              <div class="cl-callout-nav">
                <button type="button" class="cl-btn cl-btn-sm cl-btn-ghost" data-role="prev-pin">← Prev Pin</button>
                <span class="cl-callout-counter" data-role="callout-counter"></span>
                <button type="button" class="cl-btn cl-btn-sm cl-btn-ghost" data-role="next-pin">Next Pin →</button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Interactive Defect Checklist Wizard -->
    <section class="cl-panel" data-role="wizard-section">
      <div class="cl-section-head">
        <div>
          <h3 class="cl-section-title">Help Me Grade This Card</h3>
          <p class="cl-section-sub">Check every defect you see under raking light. Our conservative algorithm caps the grade automatically.</p>
        </div>
        <button type="button" class="cl-btn cl-btn-sm cl-btn-ghost" data-role="wizard-reset">Reset Checklist</button>
      </div>
      <div class="cl-wizard-cats">
        ${WIZARD_CATEGORIES.map((cat) => `
          <div class="cl-wizard-cat">
            <h4 class="cl-wizard-cat-title"><span>${escapeHtml(cat.title)}</span><span>${cat.items.length} checks</span></h4>
            ${cat.items.map((item) => {
              const tierObj = getConditionByCode(item.cap);
              return `
                <label class="cl-check-item" style="--item-tier-color:${tierObj.color}" data-check-wrap="${item.id}">
                  <input type="checkbox" value="${item.id}" data-check-input="${item.id}" />
                  <span class="cl-check-text">
                    <span class="cl-check-label">${escapeHtml(item.label)}</span>
                    <span class="cl-check-hint">${escapeHtml(item.hint)}</span>
                  </span>
                  <span class="cl-check-cap">${item.cap}</span>
                </label>
              `;
            }).join('')}
          </div>
        `).join('')}
      </div>
      <div class="cl-wizard-result" data-role="wizard-result">
        <div class="cl-wizard-rec-info">
          <div class="cl-rec-badge" data-role="rec-badge">
            <span class="cl-rec-badge-code" data-role="rec-code">NM</span>
            <span class="cl-rec-badge-mult" data-role="rec-mult">100%</span>
          </div>
          <div class="cl-rec-copy">
            <p class="cl-rec-title" data-role="rec-title">Recommended Grade: Near Mint (NM)</p>
            <p class="cl-rec-reason" data-role="rec-reason"></p>
          </div>
        </div>
        <div class="cl-rec-actions">
          <button type="button" class="cl-btn cl-btn-primary" data-role="apply-recommended">Apply NM</button>
        </div>
      </div>
    </section>

    <!-- Full Tier-vs-Tier Comparison Matrix -->
    <section class="cl-panel">
      <div class="cl-section-head">
        <div>
          <h3 class="cl-section-title">Tier-vs-Tier Comparison Matrix</h3>
          <p class="cl-section-sub">Swipe horizontally on mobile to compare every defect category across NM through DMG.</p>
        </div>
      </div>
      <div class="cl-matrix-scroll">
        <table class="cl-matrix" aria-label="Condition tier comparison matrix">
          <thead>
            <tr>
              <th class="cl-col-sticky">Defect Category</th>
              ${CONDITIONS.map((c) => `
                <th data-matrix-col="${c.code}" style="--col-color:${c.color}">
                  <button type="button" class="cl-matrix-tier-btn" data-matrix-tier="${c.code}">
                    <span class="cl-matrix-dot" style="background:${c.color}"></span>
                    <span>${c.code}</span>
                  </button>
                </th>
              `).join('')}
            </tr>
          </thead>
          <tbody>
            ${MATRIX_ROWS.map((row) => `
              <tr>
                <td class="cl-col-sticky">${escapeHtml(row.category)}</td>
                ${CONDITIONS.map((c) => `<td data-matrix-col="${c.code}">${escapeHtml(row[c.code])}</td>`).join('')}
              </tr>
            `).join('')}
          </tbody>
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
    summaryDefectCount: q('[data-role="summary-defect-count"]'),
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

    els.loupeSvgSlot.innerHTML = renderLoupeDefectSvg(active.defectType, `${uid}-lp-${active.id}`);
    els.calloutSide.textContent = active.side.toUpperCase();
    els.calloutSev.textContent = active.severity.toUpperCase();
    els.calloutSev.dataset.sev = active.severity.toLowerCase();
    els.calloutTitle.textContent = `#${active.num} · ${active.title}`;
    els.calloutDesc.textContent = active.description;
    els.calloutBoundary.innerHTML = `<strong>Tier Boundary:</strong> ${escapeHtml(active.boundary)}`;
    els.calloutCounter.textContent = `${idx + 1} / ${list.length}`;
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
      els.photoImg.src = state.userPhotoDataUrl;
    }
    updatePhotoTransform();
  }

  function updateWizardUi() {
    const res = evaluateChecklist(state.checkedDefects);
    const tierObj = getConditionByCode(res.tier) || CONDITIONS[0];
    els.wizardResult.style.setProperty('--rec-color', tierObj.color);
    els.recBadge.style.background = tierObj.color;
    els.recCode.textContent = tierObj.code;
    els.recMult.textContent = fmtMult(tierObj.defaultMultiplier);
    els.recTitle.textContent = `Recommended Grade: ${tierObj.label} (${tierObj.code})`;
    els.recReason.textContent = res.reason;
    els.applyRecommended.textContent = `Apply ${tierObj.code}`;
    els.applyRecommended.style.background = tierObj.color;
    els.applyRecommended.dataset.targetTier = tierObj.code;

    for (const wrap of qa('[data-check-wrap]')) {
      const id = wrap.dataset.checkWrap;
      wrap.classList.toggle('is-checked', state.checkedDefects.has(id));
    }
  }

  function renderSpecimenStage(stageEl, side, tier) {
    const svg = side === 'front'
      ? renderFrontCardSvg(tier.code, `${uid}-f-${tier.code}`)
      : renderBackCardSvg(tier.code, `${uid}-b-${tier.code}`);
    const pins = tier.hotspots
      .filter((h) => h.side === side)
      .map((h) => `
        <button type="button"
          class="cl-hotspot-pin"
          style="left:${h.x}%;top:${h.y}%;--pin-color:${tier.color}"
          data-hotspot-id="${h.id}"
          aria-label="Inspect defect ${h.num}: ${escapeHtml(h.title)}"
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
    els.summaryMult.textContent = `${tier.defaultMultiplier.toFixed(2)}× (${fmtMult(tier.defaultMultiplier)})`;
    els.summaryDefectCount.textContent = String(tier.defects.length);
    els.summaryDesc.textContent = tier.summary;
    els.passesList.innerHTML = tier.passes.map((p) => `<li>${escapeHtml(p)}</li>`).join('');
    els.disqualifiesList.innerHTML = tier.disqualifies.map((d) => `<li>${escapeHtml(d)}</li>`).join('');

    // Step controls
    els.prevTier.disabled = idx <= 0;
    els.nextTier.disabled = idx >= TIER_ORDER.length - 1;
    els.stepLabel.textContent = `${tier.code} · ${fmtMult(tier.defaultMultiplier)}`;

    // Front + Back Specimens
    renderSpecimenStage(els.frontStage, 'front', tier);
    renderSpecimenStage(els.backStage, 'back', tier);
    const frontCount = tier.hotspots.filter((h) => h.side === 'front').length;
    const backCount = tier.hotspots.filter((h) => h.side === 'back').length;
    els.frontPinCount.textContent = `${frontCount} pin${frontCount === 1 ? '' : 's'}`;
    els.backPinCount.textContent = `${backCount} pin${backCount === 1 ? '' : 's'}`;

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
  updatePhotoVisibility();
  updateWizardUi();

  return {
    getTier: () => state.tierCode,
    setTier: (code) => applyTier(code),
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
  const cardTitle = opts.cardName ? String(opts.cardName).trim() : 'Card Condition Comparator';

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
          <p class="cl-modal-subtitle">Compare your photo side-by-side against TCGplayer ungraded standards</p>
        </div>
        <button type="button" class="cl-modal-close" data-modal-close aria-label="Close condition comparator">×</button>
      </div>
      <div class="cl-modal-body" data-modal-body></div>
      <div class="cl-modal-footer">
        <div class="cl-modal-footer-status">Selected: <strong data-modal-selected-label>${initialTierObj.label} (${initialTierObj.code} · ${fmtMult(initialTierObj.defaultMultiplier)})</strong></div>
        <div style="display:flex;gap:8px;align-items:center;">
          <button type="button" class="cl-btn cl-btn-ghost" data-modal-cancel>Cancel</button>
          <button type="button" class="cl-btn cl-btn-primary" data-modal-apply style="--cl-tier-color:${initialTierObj.color};background:${initialTierObj.color};color:#061018;">Apply ${initialTierObj.code}</button>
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
    applyBtn.textContent = `Apply ${t.code}`;
    applyBtn.style.background = t.color;
    applyBtn.style.setProperty('--cl-tier-color', t.color);
  };

  const controller = renderConditionLab(bodyEl, {
    inModal: true,
    initialTier: selectedTier,
    initialSide: opts.userPhotoDataUrl ? 'front' : undefined,
    userPhotoDataUrl: opts.userPhotoDataUrl || null,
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
