/**
 * IndexedDB storage wrapper + JSON/CSV backup & restore.
 * Stores: portfolio, priceCache (24h TTL), snapshots, settings.
 * Optional JustTCG and Gemini API keys are stored strictly in localStorage (never exported).
 */

const DB_NAME = 'poke_scanner_pwa_v1';
const DB_VERSION = 1;
const STORES = {
  PORTFOLIO: 'portfolio',
  PRICE_CACHE: 'priceCache',
  SNAPSHOTS: 'snapshots',
  SETTINGS: 'settings',
};

const JUSTTCG_KEY_STORAGE = 'pokescanner_justtcg_api_key';
const GEMINI_KEY_STORAGE = 'pokescanner_gemini_api_key';
export const PRICE_CACHE_TTL_MS = 24 * 60 * 60 * 1000; // 24 hours

let dbPromise = null;
const memoryFallback = {
  portfolio: new Map(),
  priceCache: new Map(),
  snapshots: new Map(),
  settings: new Map(),
};

function openDB() {
  if (dbPromise) return dbPromise;
  if (typeof indexedDB === 'undefined') {
    dbPromise = Promise.resolve(null);
    return dbPromise;
  }
  dbPromise = new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = (ev) => {
        const db = ev.target.result;
        if (!db.objectStoreNames.contains(STORES.PORTFOLIO)) {
          const store = db.createObjectStore(STORES.PORTFOLIO, { keyPath: 'uid' });
          store.createIndex('cardId', 'cardId', { unique: false });
          store.createIndex('addedAt', 'addedAt', { unique: false });
        }
        if (!db.objectStoreNames.contains(STORES.PRICE_CACHE)) {
          db.createObjectStore(STORES.PRICE_CACHE, { keyPath: 'cardId' });
        }
        if (!db.objectStoreNames.contains(STORES.SNAPSHOTS)) {
          db.createObjectStore(STORES.SNAPSHOTS, { keyPath: 'date' });
        }
        if (!db.objectStoreNames.contains(STORES.SETTINGS)) {
          db.createObjectStore(STORES.SETTINGS, { keyPath: 'key' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => {
        console.warn('[storage] IndexedDB unavailable, using in-memory fallback.');
        resolve(null);
      };
    } catch {
      resolve(null);
    }
  });
  return dbPromise;
}

async function idbGet(storeName, key) {
  const db = await openDB();
  if (!db) return memoryFallback[storeName].get(key) ?? null;
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readonly');
    const req = tx.objectStore(storeName).get(key);
    req.onsuccess = () => resolve(req.result ?? null);
    req.onerror = () => reject(req.error);
  });
}

async function idbGetAll(storeName) {
  const db = await openDB();
  if (!db) return Array.from(memoryFallback[storeName].values());
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readonly');
    const req = tx.objectStore(storeName).getAll();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => reject(req.error);
  });
}

async function idbPut(storeName, value) {
  const db = await openDB();
  if (!db) {
    const kp = storeName === STORES.PORTFOLIO ? 'uid'
      : storeName === STORES.PRICE_CACHE ? 'cardId'
      : storeName === STORES.SNAPSHOTS ? 'date' : 'key';
    memoryFallback[storeName].set(value[kp], value);
    return value;
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readwrite');
    const req = tx.objectStore(storeName).put(value);
    req.onsuccess = () => resolve(value);
    req.onerror = () => reject(req.error);
  });
}

async function idbDelete(storeName, key) {
  const db = await openDB();
  if (!db) {
    memoryFallback[storeName].delete(key);
    return;
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readwrite');
    const req = tx.objectStore(storeName).delete(key);
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}

async function idbClear(storeName) {
  const db = await openDB();
  if (!db) {
    memoryFallback[storeName].clear();
    return;
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readwrite');
    const req = tx.objectStore(storeName).clear();
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}

export function generateUid() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `card_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 9)}`;
}

// ── Portfolio CRUD ──────────────────────────────────────────────────────────

export async function getPortfolioItems() {
  const rows = await idbGetAll(STORES.PORTFOLIO);
  return rows.sort((a, b) => (b.addedAt || '').localeCompare(a.addedAt || ''));
}

export async function savePortfolioItem(item) {
  const now = new Date().toISOString();
  const record = {
    uid: item.uid || generateUid(),
    cardId: String(item.cardId || ''),
    name: String(item.name || 'Unknown Card'),
    localId: String(item.localId || ''),
    setId: String(item.setId || ''),
    setName: String(item.setName || ''),
    setOfficial: item.setOfficial ?? null,
    imageBase: String(item.imageBase || ''),
    finish: String(item.finish || 'holofoil'),
    availableFinishes: Array.isArray(item.availableFinishes) && item.availableFinishes.length
      ? item.availableFinishes
      : [String(item.finish || 'holofoil')],
    condition: String(item.condition || 'NM'),
    qty: Math.max(1, parseInt(item.qty, 10) || 1),
    notes: String(item.notes || ''),
    pricing: item.pricing || null,
    addedAt: item.addedAt || now,
    updatedAt: now,
  };
  return idbPut(STORES.PORTFOLIO, record);
}

/**
 * Adds a card to the portfolio, merging quantity if an entry with the same
 * (cardId, finish, condition) already exists.
 */
export async function addOrMergePortfolioItem(item) {
  const existing = await getPortfolioItems();
  const match = existing.find(
    (row) =>
      row.cardId === item.cardId &&
      row.finish === item.finish &&
      row.condition === item.condition
  );
  if (match) {
    return savePortfolioItem({
      ...match,
      qty: (parseInt(match.qty, 10) || 1) + Math.max(1, parseInt(item.qty, 10) || 1),
      pricing: item.pricing || match.pricing,
      availableFinishes: item.availableFinishes?.length ? item.availableFinishes : match.availableFinishes,
    });
  }
  return savePortfolioItem(item);
}

export async function deletePortfolioItem(uid) {
  return idbDelete(STORES.PORTFOLIO, uid);
}

export async function clearPortfolio() {
  return idbClear(STORES.PORTFOLIO);
}

// ── Price Cache (24h TTL) ───────────────────────────────────────────────────

export async function getCachedPrice(cardId, ttlMs = PRICE_CACHE_TTL_MS) {
  if (!cardId) return null;
  const entry = await idbGet(STORES.PRICE_CACHE, cardId);
  if (!entry || !entry.bundle || !entry.fetchedAt) return null;
  if (Date.now() - entry.fetchedAt > ttlMs) return null;
  return entry.bundle;
}

export async function setCachedPrice(cardId, bundle) {
  if (!cardId || !bundle) return;
  await idbPut(STORES.PRICE_CACHE, {
    cardId,
    bundle,
    fetchedAt: Date.now(),
  });
}

export async function clearPriceCache() {
  return idbClear(STORES.PRICE_CACHE);
}

// ── Portfolio Value Snapshots ───────────────────────────────────────────────

export async function getSnapshots() {
  const list = await idbGetAll(STORES.SNAPSHOTS);
  return list.sort((a, b) => a.date.localeCompare(b.date));
}

export async function recordSnapshot({ marketTotal, cashTotal, creditTotal, cardCount, uniqueCount }) {
  const date = new Date().toISOString().slice(0, 10);
  const snap = {
    date,
    marketTotal: Number((marketTotal || 0).toFixed(2)),
    cashTotal: Number((cashTotal || 0).toFixed(2)),
    creditTotal: Number((creditTotal || 0).toFixed(2)),
    cardCount: parseInt(cardCount, 10) || 0,
    uniqueCount: parseInt(uniqueCount, 10) || 0,
    updatedAt: new Date().toISOString(),
  };
  return idbPut(STORES.SNAPSHOTS, snap);
}

export async function clearSnapshots() {
  return idbClear(STORES.SNAPSHOTS);
}

// ── Settings & Local-Only API Keys (JustTCG + Gemini) ───────────────────────

export async function loadSettings(defaults) {
  const row = await idbGet(STORES.SETTINGS, 'appSettings');
  if (!row || !row.value) return structuredClone(defaults);
  const savedVersion = Number(row.value.settingsVersion) || 1;
  const targetVersion = Number(defaults?.settingsVersion) || 1;
  const merged = deepMergeSettings(defaults, row.value);

  // Cleanly migrate v1 -> v2 default: stop silently blending Cardmarket EUR into default USD prices
  if (savedVersion < 2 && targetVersion >= 2) {
    if (merged.activePlatforms?.tcgplayerMarket) {
      merged.activePlatforms.cardmarketTrendUsd = false;
    }
    merged.settingsVersion = targetVersion;
    try {
      await saveSettings(merged);
    } catch {
      // ignore storage write error during migration
    }
  }
  return merged;
}

export async function saveSettings(settings) {
  return idbPut(STORES.SETTINGS, {
    key: 'appSettings',
    value: settings,
    updatedAt: new Date().toISOString(),
  });
}

function deepMergeSettings(base, saved) {
  const out = structuredClone(base);
  if (!saved || typeof saved !== 'object') return out;
  if (Number.isFinite(Number(saved.settingsVersion))) {
    out.settingsVersion = Number(saved.settingsVersion);
  }
  if (saved.activePlatforms && typeof saved.activePlatforms === 'object') {
    out.activePlatforms = { ...out.activePlatforms, ...saved.activePlatforms };
  }
  if (typeof saved.basisMode === 'string') out.basisMode = saved.basisMode;
  if (saved.conditionMultipliers && typeof saved.conditionMultipliers === 'object') {
    out.conditionMultipliers = { ...out.conditionMultipliers, ...saved.conditionMultipliers };
  }
  if (typeof saved.activePresetId === 'string') out.activePresetId = saved.activePresetId;
  if (saved.presets && typeof saved.presets === 'object') {
    for (const [k, v] of Object.entries(saved.presets)) {
      if (v && typeof v === 'object') {
        out.presets[k] = { ...(out.presets[k] || {}), ...v };
      }
    }
  }
  if (typeof saved.autoCapture === 'boolean') out.autoCapture = saved.autoCapture;
  if (typeof saved.useOcr === 'boolean') out.useOcr = saved.useOcr;
  return out;
}

export function getJustTcgApiKey() {
  try {
    return (localStorage.getItem(JUSTTCG_KEY_STORAGE) || '').trim();
  } catch {
    return '';
  }
}

export function setJustTcgApiKey(key) {
  try {
    const clean = String(key || '').trim();
    if (!clean) {
      localStorage.removeItem(JUSTTCG_KEY_STORAGE);
    } else {
      localStorage.setItem(JUSTTCG_KEY_STORAGE, clean);
    }
  } catch {
    // Ignore storage quota / private mode failures
  }
}

export function getGeminiApiKey() {
  try {
    return (localStorage.getItem(GEMINI_KEY_STORAGE) || '').trim();
  } catch {
    return '';
  }
}

export function setGeminiApiKey(key) {
  try {
    const clean = String(key || '').trim();
    if (!clean) {
      localStorage.removeItem(GEMINI_KEY_STORAGE);
    } else {
      localStorage.setItem(GEMINI_KEY_STORAGE, clean);
    }
  } catch {
    // Ignore storage quota / private mode failures
  }
}

export async function resetAllData() {
  await Promise.all([
    clearPortfolio(),
    clearPriceCache(),
    clearSnapshots(),
    idbClear(STORES.SETTINGS),
  ]);
}

// ── Export / Import ─────────────────────────────────────────────────────────

export async function exportPortfolioJSON(defaults) {
  const [portfolio, snapshots, settings] = await Promise.all([
    getPortfolioItems(),
    getSnapshots(),
    loadSettings(defaults),
  ]);
  return JSON.stringify(
    {
      schema: 'pokemon-card-scanner-backup-v1',
      exportedAt: new Date().toISOString(),
      portfolio,
      snapshots,
      settings,
    },
    null,
    2
  );
}

export async function importPortfolioJSON(jsonText, { merge = false } = {}) {
  const parsed = JSON.parse(jsonText);
  if (!parsed || !Array.isArray(parsed.portfolio)) {
    throw new Error('Invalid backup JSON: missing portfolio array.');
  }
  if (!merge) {
    await clearPortfolio();
  }
  let importedCount = 0;
  for (const raw of parsed.portfolio) {
    if (!raw || !raw.cardId) continue;
    if (merge) {
      await addOrMergePortfolioItem(raw);
    } else {
      await savePortfolioItem(raw);
    }
    importedCount += 1;
  }
  if (Array.isArray(parsed.snapshots)) {
    for (const snap of parsed.snapshots) {
      if (snap && typeof snap.date === 'string') {
        await idbPut(STORES.SNAPSHOTS, snap);
      }
    }
  }
  if (parsed.settings && typeof parsed.settings === 'object') {
    await saveSettings(parsed.settings);
  }
  return { importedCount };
}

function csvEscape(val) {
  const s = val == null ? '' : String(val);
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function exportPortfolioCSV(items, valuateFn) {
  const headers = [
    'Card ID',
    'Name',
    'Set',
    'Number',
    'Finish',
    'Condition',
    'Qty',
    'Basis Unit (USD)',
    'Cond-Adj Unit (USD)',
    'Cond-Adj Total (USD)',
    'Cash Payout (USD)',
    'Store Credit (USD)',
    'Active Preset Payout (USD)',
    'Spread Warning',
    'TCGplayer Source',
    'Cardmarket Source',
    'Added At',
  ];
  const lines = [headers.map(csvEscape).join(',')];
  for (const item of items) {
    const v = valuateFn(item);
    const row = [
      item.cardId,
      item.name,
      item.setName,
      item.localId,
      item.finish,
      item.condition,
      item.qty,
      v.hasPrice ? v.unitBasis.toFixed(2) : '',
      v.hasPrice ? v.unitCondAdj.toFixed(2) : '',
      v.hasPrice ? v.totalCondAdj.toFixed(2) : '',
      v.hasPrice ? v.totalCash.toFixed(2) : '',
      v.hasPrice ? v.totalCredit.toFixed(2) : '',
      v.hasPrice ? v.totalActivePayout.toFixed(2) : '',
      v.spreadWarning ? 'BUYOUT_SPREAD' : '',
      v.sources?.tcgplayer || 'none',
      v.sources?.cardmarket || 'none',
      item.addedAt || '',
    ];
    lines.push(row.map(csvEscape).join(','));
  }
  return lines.join('\r\n');
}
