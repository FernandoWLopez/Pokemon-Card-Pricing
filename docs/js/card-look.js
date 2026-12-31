/**
 * Works out what a card looks like at the edges, so the Condition Lab can show wear on a matching card.
 *
 * Border and frame colours come from assets/card-edges.bin.gz (built by tools/build_card_edges.py from data already
 * in the repo, one row per card in the order of data/cards-meta.json.gz). Foil pattern follows the card's era.
 */

const FAMILIES = ['yellow', 'silver', 'blue', 'gold', 'dark', 'full', 'other'];
const EDGE = { yellow: '#f6cf45', silver: '#b9bcc4', blue: '#2f62ad', gold: '#d9a62e', dark: '#33303f', full: '#8a86a0', other: '#9a93a8' };
const EDGE_NAME = { yellow: 'Yellow border', silver: 'Silver border', blue: 'Blue border', gold: 'Gold border', dark: 'Dark border', full: 'Full art', other: 'Full art' };
const BODY = { yellow: '#ffe6b0', silver: '#e9e6ee', blue: '#4a6ea6', gold: '#f3cf73', dark: '#5a5570', full: '#8f8bb0', other: '#b8b0c8' };

/** Standard foil of each era. Names follow collectors' usage; sets not covered here use a plain mirror foil. */
function eraPattern(setId) {
  if (/^base[123]$/.test(setId)) return 'starlight';
  if (/^(base|gym|neo|ecard|ex\d|dp|pl|hgss|col|np|pop|si|lc|ru)/.test(setId)) return 'cosmos';
  if (/^(bw|dv|dc)/.test(setId)) return 'tinsel';
  if (/^(xy|g1|cel)/.test(setId)) return 'sheen';
  if (/^(sm|det)/.test(setId)) return 'web';
  if (/^(swsh|fut)/.test(setId)) return 'line';
  return 'mirror';
}
export const FOIL_NAME = { starlight: 'Starlight', cosmos: 'Cosmos', tinsel: 'Tinsel', sheen: 'Sheen', web: 'Water web', line: 'Line', mirror: 'Mirror', etch: 'Textured' };

const hex = (v) => `#${[v >> 8, (v >> 4) & 15, v & 15].map((c) => (c * 17).toString(16).padStart(2, '0')).join('')}`;

let table = null;
/** Loads the colour table once. Resolves to null when offline before it was ever cached. */
export function loadCardEdges() {
  if (typeof fetch !== 'function' || typeof DecompressionStream === 'undefined') {
    return Promise.resolve(null);
  }
  table ||= (async () => {
    const open = async (url) => {
      const res = await fetch(url);
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
      return new Response(res.body.pipeThrough(new DecompressionStream('gzip')));
    };
    const [raw, meta] = await Promise.all([
      open('./assets/card-edges.bin.gz').then((r) => r.arrayBuffer()),
      open('./data/cards-meta.json.gz').then((r) => r.json()),
    ]);
    const n = meta.length;
    if (raw.byteLength !== n * 5) return null; // built for a different catalogue
    const view = new DataView(raw);
    const rows = new Map(meta.map((c, i) => [c[0], i]));
    return (id) => {
      const i = rows.get(id);
      if (i === undefined) return null;
      return { family: FAMILIES[view.getUint8(i)] || 'other', edge: view.getUint16(n + i * 2, true), body: view.getUint16(n * 3 + i * 2, true) };
    };
  })().catch(() => {
    table = null;
    return null;
  });
  return table;
}

/** Best guess from the set alone, for when the colour table is not available. */
function familyFromSet(setId = '') {
  return /^(sv|me|30th|A\d|B\d|P-A)/.test(setId) ? 'silver' : 'yellow';
}

/**
 * @param {{ id?: string, setId?: string, finish?: string, family?: string }} card
 * @param {{ family: string, edge: number, body: number }|null} row  from loadCardEdges()
 */
export function cardLook(card = {}, row = null) {
  const family = row?.family || card.family || familyFromSet(card.setId);
  const whole = family === 'full' || family === 'other' || family === 'gold';
  const finish = String(card.finish || '').toLowerCase();
  let area = 'none';
  if (whole) area = 'all';
  else if (finish.includes('reverse')) area = 'around';
  else if (finish.includes('holo')) area = 'art';
  const pattern = whole ? 'etch' : area === 'around' ? 'mirror' : eraPattern(card.setId || '');
  const foilText = { none: 'Non-holo', art: `${FOIL_NAME[pattern]} holo`, around: 'Reverse holo', all: 'Textured foil' }[area];
  return {
    family,
    edge: row?.edge ? hex(row.edge) : EDGE[family],
    body: row ? hex(row.body) : BODY[family],
    borderless: family === 'full' || family === 'other',
    foil: { area, pattern },
    label: `${EDGE_NAME[family]} · ${foilText}`,
  };
}

/** Default fallback look (matches Base Set yellow holo frame). */
export const SAMPLE_LOOK = { family: 'yellow', edge: EDGE.yellow, body: BODY.yellow, borderless: false, foil: { area: 'art', pattern: 'starlight' }, label: 'Yellow border · Starlight holo' };
