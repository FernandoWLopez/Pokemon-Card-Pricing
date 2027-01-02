/**
 * IndexedDB storage wrapper + JSON/CSV backup & restore.
 * Stores: portfolio, priceCache (24h TTL), snapshots, settings.
 * Optional JustTCG and Gemini API keys are stored strictly in localStorage (never exported).
 */

import { DEFAULT_SETTINGS } from './portfolio.js?v=15';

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
const RIP_SESSIONS_KEY = 'pokevault_rip_sessions_v1';
export const PRICE_CACHE_TTL_MS = 24 * 60 * 60 * 1000; // 24 hours

const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const VALID_BASIS_MODES = new Set(['blendedAvg', 'blendedMedian', 'rangeMin', 'rangeMax']);
const SNAPSHOT_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

let dbPromise = null;
const memoryFallback = {
  portfolio: new Map(),
  priceCache: new Map(),
  snapshots: new Map(),
  settings: new Map(),
};

let memoryJustTcgKey = '';
let justTcgKeyStorageFailed = false;
let memoryGeminiKey = '';
let geminiKeyStorageFailed = false;
let memoryRipSessions = [];
let ripSessionsStorageFailed = false;

let settingsCacheGen = 0;
let settingsCacheValid = false;
let settingsCacheValue = null;
let settingsCacheDefaults = null;
let settingsCacheVersion = null;

function cloneRecord(val) {
  return val === undefined ? undefined : structuredClone(val);
}

function isPlainObject(val) {
  if (!val || typeof val !== 'object' || Array.isArray(val)) return false;
  const proto = Object.getPrototypeOf(val);
  return proto === Object.prototype || proto === null;
}

function sanitizeQty(rawQty) {
  if (rawQty === null || rawQty === undefined || rawQty === '' || typeof rawQty === 'boolean') {
    return 1;
  }
  const n = Number(rawQty);
  if (!Number.isFinite(n)) return 1;
  return Math.max(1, Math.trunc(n) || 1);
}

function sanitizeTtlMs(ttlMs) {
  if (ttlMs === null || ttlMs === undefined || ttlMs === '' || typeof ttlMs === 'boolean') {
    return PRICE_CACHE_TTL_MS;
  }
  const n = Number(ttlMs);
  return Number.isFinite(n) && n >= 0 ? n : PRICE_CACHE_TTL_MS;
}

function sanitizeAddedAt(raw, fallbackIso) {
  if (typeof raw === 'string' && raw.trim().length > 0 && !Number.isNaN(Date.parse(raw))) {
    return raw;
  }
  return fallbackIso;
}

const STORAGE_FINISH_ALIASES = {
  normal: 'normal',
  nonholo: 'normal',
  'non-holo': 'normal',
  standard: 'normal',
  regular: 'normal',
  holo: 'holofoil',
  holofoil: 'holofoil',
  foil: 'holofoil',
  'full-art': 'holofoil',
  fullart: 'holofoil',
  reverse: 'reverse-holofoil',
  'reverse-holo': 'reverse-holofoil',
  reverseholo: 'reverse-holofoil',
  'reverse-holofoil': 'reverse-holofoil',
  reverseholofoil: 'reverse-holofoil',
  pokeball: 'pokeball-holofoil',
  'pokeball-holo': 'pokeball-holofoil',
  pokeballholo: 'pokeball-holofoil',
  'pokeball-holofoil': 'pokeball-holofoil',
  pokeballholofoil: 'pokeball-holofoil',
  'poke-ball': 'pokeball-holofoil',
  'poke-ball-holo': 'pokeball-holofoil',
  'poke-ball-holofoil': 'pokeball-holofoil',
  masterball: 'masterball-holofoil',
  'masterball-holo': 'masterball-holofoil',
  masterballholo: 'masterball-holofoil',
  'masterball-holofoil': 'masterball-holofoil',
  masterballholofoil: 'masterball-holofoil',
  'master-ball': 'masterball-holofoil',
  'master-ball-holo': 'masterball-holofoil',
  'master-ball-holofoil': 'masterball-holofoil',
  cosmos: 'cosmos-holofoil',
  'cosmos-holo': 'cosmos-holofoil',
  cosmosholo: 'cosmos-holofoil',
  'cosmos-holofoil': 'cosmos-holofoil',
  cosmosholofoil: 'cosmos-holofoil',
  shadowless: 'shadowless-holofoil',
  'shadowless-holo': 'shadowless-holofoil',
  'shadowless-holofoil': 'shadowless-holofoil',
  shadowlessholofoil: 'shadowless-holofoil',
  '1st-edition-shadowless': '1st-edition-shadowless-holofoil',
  '1st-edition-shadowless-holo': '1st-edition-shadowless-holofoil',
  '1st-edition-shadowless-holofoil': '1st-edition-shadowless-holofoil',
  '1steditionshadowlessholofoil': '1st-edition-shadowless-holofoil',
  '1stedition': '1st-edition',
  '1st-edition': '1st-edition',
  'first-edition': '1st-edition',
  '1st-edition-holofoil': '1st-edition-holofoil',
  '1st-edition-holo': '1st-edition-holofoil',
  '1steditionholofoil': '1st-edition-holofoil',
  'first-edition-holofoil': '1st-edition-holofoil',
  unlimited: 'unlimited',
  'unlimited-holofoil': 'unlimited-holofoil',
  'unlimited-holo': 'unlimited-holofoil',
  unlimitedholofoil: 'unlimited-holofoil',
};

function canonicalizeStorageFinish(raw) {
  const s = String(raw || '')
    .trim()
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[\s_]+/g, '-');
  if (!s) return '';
  return STORAGE_FINISH_ALIASES[s] || STORAGE_FINISH_ALIASES[s.replace(/-/g, '')] || s;
}

function sanitizeFinishMask(raw) {
  const n = Number(raw);
  return Number.isFinite(n) && n > 0 ? (Math.trunc(n) & 0xff) : 0;
}

function normalizePortfolioRecord(item, now) {
  const finish =
    typeof item?.finish === 'string' && item.finish.trim().length > 0
      ? canonicalizeStorageFinish(item.finish) || 'holofoil'
      : 'holofoil';
  const rawFinishes = Array.isArray(item?.availableFinishes)
    ? Array.from(
        new Set(
          item.availableFinishes
            .filter((f) => typeof f === 'string' && f.trim().length > 0)
            .map((f) => canonicalizeStorageFinish(f))
            .filter(Boolean)
        )
      )
    : [];
  const availableFinishes = rawFinishes.length > 0 ? rawFinishes : [finish];
  const uid =
    typeof item?.uid === 'string' && item.uid.trim().length > 0
      ? item.uid.trim()
      : generateUid();
  const cardId =
    typeof item?.cardId === 'string'
      ? item.cardId.trim()
      : String(item?.cardId || '').trim();
  const condition =
    typeof item?.condition === 'string' && item.condition.trim().length > 0
      ? item.condition.trim()
      : 'NM';
  const pricing =
    item?.pricing && typeof item.pricing === 'object' && !Array.isArray(item.pricing)
      ? item.pricing
      : null;

  return {
    uid,
    cardId,
    name: String(item?.name || 'Unknown Card'),
    localId: item?.localId == null ? '' : String(item.localId),
    setId: item?.setId == null ? '' : String(item.setId),
    setName: item?.setName == null ? '' : String(item.setName),
    setOfficial: item?.setOfficial ?? null,
    imageBase: item?.imageBase == null ? '' : String(item.imageBase),
    finish,
    availableFinishes,
    finishMask: sanitizeFinishMask(item?.finishMask),
    condition,
    qty: sanitizeQty(item?.qty),
    notes: item?.notes == null ? '' : String(item.notes),
    pricing,
    addedAt: sanitizeAddedAt(item?.addedAt, now),
    updatedAt: now,
  };
}

function buildMergedPortfolioRecord(match, normalized, rawItem, now) {
  const base = normalizePortfolioRecord(match, now);
  const hasExplicitFinishes =
    Array.isArray(rawItem?.availableFinishes) &&
    rawItem.availableFinishes.some((f) => typeof f === 'string' && f.trim().length > 0);
  return {
    ...base,
    qty: Math.max(1, base.qty + normalized.qty),
    pricing: normalized.pricing || base.pricing,
    availableFinishes: hasExplicitFinishes ? normalized.availableFinishes : base.availableFinishes,
    finishMask: normalized.finishMask || base.finishMask || 0,
    updatedAt: now,
  };
}

function sanitizeImportedSnapshot(snap, nowIso) {
  if (!isPlainObject(snap)) return null;
  if (typeof snap.date !== 'string' || !SNAPSHOT_DATE_RE.test(snap.date)) return null;

  const parseFiniteField = (val, fallback) => {
    if (val === undefined) return fallback;
    if (val === null || val === '' || typeof val === 'boolean') return null;
    const n = Number(val);
    return Number.isFinite(n) ? n : null;
  };

  const marketTotal = parseFiniteField(snap.marketTotal, null);
  const cashTotal = parseFiniteField(snap.cashTotal, 0);
  const creditTotal = parseFiniteField(snap.creditTotal, 0);
  const cardCount = parseFiniteField(snap.cardCount, 0);
  const uniqueCount = parseFiniteField(snap.uniqueCount, 0);

  if (
    marketTotal === null ||
    cashTotal === null ||
    creditTotal === null ||
    cardCount === null ||
    uniqueCount === null
  ) {
    return null;
  }

  return {
    date: snap.date,
    marketTotal: Number(Math.max(0, marketTotal).toFixed(2)),
    cashTotal: Number(Math.max(0, cashTotal).toFixed(2)),
    creditTotal: Number(Math.max(0, creditTotal).toFixed(2)),
    cardCount: Math.max(0, Math.trunc(cardCount)),
    uniqueCount: Math.max(0, Math.trunc(uniqueCount)),
    updatedAt: sanitizeAddedAt(snap.updatedAt, nowIso),
  };
}

function invalidateSettingsCache() {
  settingsCacheGen += 1;
  settingsCacheValid = false;
  settingsCacheValue = null;
  settingsCacheDefaults = null;
  settingsCacheVersion = null;
}

function openDB() {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve) => {
    try {
      if (typeof indexedDB === 'undefined') {
        resolve(null);
        return;
      }
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = (ev) => {
        const db = ev.target.result;
        const tx = ev.target.transaction;
        let portfolioStore;
        if (!db.objectStoreNames.contains(STORES.PORTFOLIO)) {
          portfolioStore = db.createObjectStore(STORES.PORTFOLIO, { keyPath: 'uid' });
        } else {
          portfolioStore = tx.objectStore(STORES.PORTFOLIO);
        }
        if (!portfolioStore.indexNames.contains('cardId')) {
          portfolioStore.createIndex('cardId', 'cardId', { unique: false });
        }
        if (!portfolioStore.indexNames.contains('addedAt')) {
          portfolioStore.createIndex('addedAt', 'addedAt', { unique: false });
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
      req.onblocked = () => {
        console.warn('[storage] IndexedDB open blocked by another connection.');
      };
      req.onsuccess = () => {
        const db = req.result;
        db.onclose = () => {
          dbPromise = null;
        };
        db.onversionchange = () => {
          try {
            db.close();
          } catch {
            // ignore close failure
          }
          dbPromise = null;
        };
        resolve(db);
      };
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
  if (!db) {
    const val = memoryFallback[storeName].get(key);
    return val === undefined ? null : cloneRecord(val);
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readonly');
    const req = tx.objectStore(storeName).get(key);
    let result = null;
    req.onsuccess = () => {
      result = req.result ?? null;
    };
    tx.oncomplete = () => resolve(result);
    tx.onerror = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB get failed (${storeName})`));
    tx.onabort = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB get aborted (${storeName})`));
  });
}

async function idbGetAll(storeName) {
  const db = await openDB();
  if (!db) {
    return Array.from(memoryFallback[storeName].values(), (row) => cloneRecord(row));
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readonly');
    const req = tx.objectStore(storeName).getAll();
    let result = [];
    req.onsuccess = () => {
      result = req.result || [];
    };
    tx.oncomplete = () => resolve(result);
    tx.onerror = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB getAll failed (${storeName})`));
    tx.onabort = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB getAll aborted (${storeName})`));
  });
}

async function idbGetAllByIndex(storeName, indexName, query) {
  const db = await openDB();
  if (!db) {
    const matches = [];
    for (const row of memoryFallback[storeName].values()) {
      if (row?.[indexName] === query) matches.push(cloneRecord(row));
    }
    return matches;
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readonly');
    const store = tx.objectStore(storeName);
    const hasIndex = store.indexNames.contains(indexName);
    const req = hasIndex ? store.index(indexName).getAll(query) : store.getAll();
    let result = [];
    req.onsuccess = () => {
      const rows = req.result || [];
      result = hasIndex ? rows : rows.filter((r) => r?.[indexName] === query);
    };
    tx.oncomplete = () => resolve(result);
    tx.onerror = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB index read failed (${storeName})`));
    tx.onabort = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB index read aborted (${storeName})`));
  });
}

async function idbPut(storeName, value) {
  const db = await openDB();
  if (!db) {
    const kp = storeName === STORES.PORTFOLIO ? 'uid'
      : storeName === STORES.PRICE_CACHE ? 'cardId'
      : storeName === STORES.SNAPSHOTS ? 'date' : 'key';
    const cloned = cloneRecord(value);
    memoryFallback[storeName].set(cloned[kp], cloned);
    return cloneRecord(cloned);
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readwrite');
    tx.objectStore(storeName).put(value);
    tx.oncomplete = () => resolve(cloneRecord(value));
    tx.onerror = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB put failed (${storeName})`));
    tx.onabort = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB put aborted (${storeName})`));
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
    tx.objectStore(storeName).delete(key);
    tx.oncomplete = () => resolve();
    tx.onerror = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB delete failed (${storeName})`));
    tx.onabort = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB delete aborted (${storeName})`));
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
    tx.objectStore(storeName).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB clear failed (${storeName})`));
    tx.onabort = (ev) => reject(ev?.target?.error || tx.error || new Error(`IndexedDB clear aborted (${storeName})`));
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
  const record = normalizePortfolioRecord(item, now);
  return idbPut(STORES.PORTFOLIO, record);
}

/**
 * Adds a card to the portfolio, merging quantity if an entry with the same
 * (cardId, finish, condition) already exists.
 * Runs lookup, merge, qty clamp, and put inside a single readwrite transaction.
 */
export async function addOrMergePortfolioItem(item) {
  const now = new Date().toISOString();
  const normalized = normalizePortfolioRecord(item, now);
  const { cardId, finish, condition } = normalized;

  const db = await openDB();
  if (!db) {
    const store = memoryFallback[STORES.PORTFOLIO];
    let match = null;
    if (cardId) {
      for (const row of store.values()) {
        if (row && row.cardId === cardId && row.finish === finish && row.condition === condition) {
          match = row;
          break;
        }
      }
    }
    const record = match
      ? buildMergedPortfolioRecord(match, normalized, item, now)
      : normalized;
    const cloned = cloneRecord(record);
    store.set(cloned.uid, cloned);
    return cloneRecord(cloned);
  }

  return new Promise((resolve, reject) => {
    let finalRecord = null;
    try {
      const tx = db.transaction(STORES.PORTFOLIO, 'readwrite');
      const store = tx.objectStore(STORES.PORTFOLIO);

      const writeMerged = (candidates) => {
        const match = cardId
          ? candidates.find(
              (row) =>
                row &&
                row.cardId === cardId &&
                row.finish === finish &&
                row.condition === condition
            )
          : null;
        finalRecord = match
          ? buildMergedPortfolioRecord(match, normalized, item, now)
          : normalized;
        store.put(finalRecord);
      };

      if (cardId) {
        const hasIndex = store.indexNames.contains('cardId');
        const req = hasIndex ? store.index('cardId').getAll(cardId) : store.getAll();
        req.onsuccess = () => {
          const rows = req.result || [];
          const candidates = hasIndex ? rows : rows.filter((r) => r?.cardId === cardId);
          writeMerged(candidates);
        };
      } else {
        writeMerged([]);
      }

      tx.oncomplete = () => resolve(cloneRecord(finalRecord));
      tx.onerror = (ev) =>
        reject(ev?.target?.error || tx.error || new Error('IndexedDB addOrMerge failed'));
      tx.onabort = (ev) =>
        reject(ev?.target?.error || tx.error || new Error('IndexedDB addOrMerge aborted'));
    } catch (err) {
      reject(err);
    }
  });
}

export async function deletePortfolioItem(uid) {
  return idbDelete(STORES.PORTFOLIO, uid);
}

export async function clearPortfolio() {
  return idbClear(STORES.PORTFOLIO);
}

// ── Price Cache (24h TTL) ───────────────────────────────────────────────────

export async function getCachedPrice(cardId, ttlMs = PRICE_CACHE_TTL_MS) {
  if (typeof cardId !== 'string' || !cardId) return null;
  const effectiveTtl = sanitizeTtlMs(ttlMs);
  const entry = await idbGet(STORES.PRICE_CACHE, cardId);
  if (!entry || !entry.bundle || !entry.fetchedAt) return null;
  if (Date.now() - entry.fetchedAt > effectiveTtl) return null;
  return entry.bundle;
}

export async function setCachedPrice(cardId, bundle) {
  if (typeof cardId !== 'string' || !cardId || !bundle || typeof bundle !== 'object') return;
  await idbPut(STORES.PRICE_CACHE, {
    cardId,
    bundle,
    fetchedAt: Date.now(),
  });
}

/**
 * Batch-reads cached pricing bundles in a single readonly IndexedDB transaction.
 * @param {Iterable<string>} cardIds
 * @param {number} [ttlMs]
 * @returns {Promise<Map<string, object>>} Map of fresh cardId -> bundle hits
 */
export async function getCachedPricesBatch(cardIds, ttlMs = PRICE_CACHE_TTL_MS) {
  const result = new Map();
  if (
    !cardIds ||
    typeof cardIds === 'string' ||
    typeof cardIds[Symbol.iterator] !== 'function'
  ) {
    return result;
  }
  const effectiveTtl = sanitizeTtlMs(ttlMs);
  const uniqueIds = [];
  const seen = new Set();
  for (const rawId of cardIds) {
    if (typeof rawId !== 'string' || !rawId || seen.has(rawId)) continue;
    seen.add(rawId);
    uniqueIds.push(rawId);
  }
  if (uniqueIds.length === 0) return result;

  const db = await openDB();
  const now = Date.now();
  if (!db) {
    const store = memoryFallback[STORES.PRICE_CACHE];
    for (let i = 0; i < uniqueIds.length; i++) {
      const id = uniqueIds[i];
      const entry = store.get(id);
      if (entry && entry.bundle && entry.fetchedAt && now - entry.fetchedAt <= effectiveTtl) {
        result.set(id, cloneRecord(entry.bundle));
      }
    }
    return result;
  }

  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORES.PRICE_CACHE, 'readonly');
    const store = tx.objectStore(STORES.PRICE_CACHE);
    for (let i = 0; i < uniqueIds.length; i++) {
      const id = uniqueIds[i];
      const req = store.get(id);
      req.onsuccess = () => {
        const entry = req.result;
        if (entry && entry.bundle && entry.fetchedAt && now - entry.fetchedAt <= effectiveTtl) {
          result.set(id, entry.bundle);
        }
      };
    }
    tx.oncomplete = () => resolve(result);
    tx.onerror = (ev) =>
      reject(ev?.target?.error || tx.error || new Error('IndexedDB batch read failed'));
    tx.onabort = (ev) =>
      reject(ev?.target?.error || tx.error || new Error('IndexedDB batch read aborted'));
  });
}

/**
 * Batch-writes cached pricing bundles in a single readwrite IndexedDB transaction.
 * Accepts an iterable of `{ cardId, bundle }` objects, `[cardId, bundle]` pairs, or a `Map`.
 * @param {Iterable<{cardId: string, bundle: object}|[string, object]>} entries
 * @returns {Promise<number>} Count of written entries
 */
export async function setCachedPricesBatch(entries) {
  if (
    !entries ||
    typeof entries === 'string' ||
    typeof entries[Symbol.iterator] !== 'function'
  ) {
    return 0;
  }
  const deduped = new Map();
  for (const item of entries) {
    if (!item || typeof item !== 'object') continue;
    let cardId;
    let bundle;
    if (Array.isArray(item)) {
      cardId = item[0];
      bundle = item[1];
    } else {
      cardId = item.cardId;
      bundle = item.bundle;
    }
    if (typeof cardId !== 'string' || !cardId || !bundle || typeof bundle !== 'object') continue;
    deduped.set(cardId, bundle);
  }
  if (deduped.size === 0) return 0;

  const db = await openDB();
  const now = Date.now();
  const records = [];
  for (const [cardId, bundle] of deduped.entries()) {
    records.push({ cardId, bundle, fetchedAt: now });
  }

  if (!db) {
    const store = memoryFallback[STORES.PRICE_CACHE];
    for (let i = 0; i < records.length; i++) {
      const cloned = cloneRecord(records[i]);
      store.set(cloned.cardId, cloned);
    }
    return records.length;
  }

  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORES.PRICE_CACHE, 'readwrite');
    const store = tx.objectStore(STORES.PRICE_CACHE);
    for (let i = 0; i < records.length; i++) {
      store.put(records[i]);
    }
    tx.oncomplete = () => resolve(records.length);
    tx.onerror = (ev) =>
      reject(ev?.target?.error || tx.error || new Error('IndexedDB batch write failed'));
    tx.onabort = (ev) =>
      reject(ev?.target?.error || tx.error || new Error('IndexedDB batch write aborted'));
  });
}

export async function clearPriceCache() {
  return idbClear(STORES.PRICE_CACHE);
}

// ── Portfolio Value Snapshots ───────────────────────────────────────────────

export async function getSnapshots() {
  const list = await idbGetAll(STORES.SNAPSHOTS);
  return list.sort((a, b) => String(a?.date || '').localeCompare(String(b?.date || '')));
}

export async function recordSnapshot({ marketTotal, cashTotal, creditTotal, cardCount, uniqueCount }) {
  const date = new Date().toISOString().slice(0, 10);
  const safeNum = (v) => (Number.isFinite(Number(v)) ? Math.max(0, Number(v)) : 0);
  const snap = {
    date,
    marketTotal: Number(safeNum(marketTotal).toFixed(2)),
    cashTotal: Number(safeNum(cashTotal).toFixed(2)),
    creditTotal: Number(safeNum(creditTotal).toFixed(2)),
    cardCount: Math.max(0, parseInt(cardCount, 10) || 0),
    uniqueCount: Math.max(0, parseInt(uniqueCount, 10) || 0),
    updatedAt: new Date().toISOString(),
  };
  return idbPut(STORES.SNAPSHOTS, snap);
}

export async function clearSnapshots() {
  return idbClear(STORES.SNAPSHOTS);
}

// ── Settings & Local-Only API Keys (JustTCG + Gemini) ───────────────────────

export async function loadSettings(defaults) {
  const targetVersion = Number(defaults?.settingsVersion) || 1;
  if (
    settingsCacheValid &&
    settingsCacheDefaults === defaults &&
    settingsCacheVersion === targetVersion
  ) {
    return structuredClone(settingsCacheValue);
  }

  const startGen = settingsCacheGen;
  const row = await idbGet(STORES.SETTINGS, 'appSettings');
  if (!row || !row.value) {
    const cloned = structuredClone(defaults || {});
    if (settingsCacheGen === startGen) {
      settingsCacheValid = true;
      settingsCacheValue = structuredClone(cloned);
      settingsCacheDefaults = defaults;
      settingsCacheVersion = targetVersion;
    }
    return cloned;
  }

  const rawSavedVer = row.value.settingsVersion;
  const savedVersion =
    rawSavedVer !== undefined &&
    rawSavedVer !== null &&
    rawSavedVer !== '' &&
    typeof rawSavedVer !== 'boolean' &&
    Number.isFinite(Number(rawSavedVer))
      ? Number(rawSavedVer)
      : 1;
  const merged = deepMergeSettings(defaults, row.value);

  // Cleanly migrate v1 -> v2 default: stop silently blending Cardmarket EUR into default USD prices
  if (savedVersion < 2 && targetVersion >= 2) {
    if (merged.activePlatforms?.tcgplayerMarket) {
      merged.activePlatforms.cardmarketTrendUsd = false;
    }
    merged.settingsVersion = targetVersion;
    if (settingsCacheGen === startGen) {
      try {
        await saveSettings(merged);
      } catch {
        // ignore storage write error during migration
      }
    }
  }

  if (settingsCacheGen === startGen) {
    settingsCacheValid = true;
    settingsCacheValue = structuredClone(merged);
    settingsCacheDefaults = defaults;
    settingsCacheVersion = targetVersion;
  }
  return merged;
}

function normalizeCurrencyAndStackFields(settingsObj) {
  if (!isPlainObject(settingsObj)) return settingsObj;
  const next = { ...settingsObj };
  next.displayCurrency = settingsObj.displayCurrency === 'CAD' ? 'CAD' : 'USD';
  const rawFx = settingsObj.usdToCad;
  const fx =
    rawFx !== undefined && rawFx !== null && rawFx !== '' && typeof rawFx !== 'boolean'
      ? Number(rawFx)
      : NaN;
  next.usdToCad = Number.isFinite(fx) && fx > 0.8 && fx < 2.5 ? fx : 1.39;
  next.rapidStackMode = settingsObj.rapidStackMode === true;
  return next;
}

export async function saveSettings(settings) {
  invalidateSettingsCache();
  const normalized = normalizeCurrencyAndStackFields(settings);
  try {
    return await idbPut(STORES.SETTINGS, {
      key: 'appSettings',
      value: normalized,
      updatedAt: new Date().toISOString(),
    });
  } finally {
    invalidateSettingsCache();
  }
}

function deepMergeSettings(base, saved) {
  const safeBase = base && typeof base === 'object' ? base : {};
  const out = structuredClone(safeBase);
  if (!isPlainObject(saved)) return out;

  if (
    saved.settingsVersion !== undefined &&
    saved.settingsVersion !== null &&
    saved.settingsVersion !== '' &&
    typeof saved.settingsVersion !== 'boolean'
  ) {
    const ver = Number(saved.settingsVersion);
    if (Number.isFinite(ver)) {
      out.settingsVersion = ver;
    }
  }

  if (isPlainObject(saved.activePlatforms)) {
    const basePlats = isPlainObject(out.activePlatforms) ? out.activePlatforms : {};
    const hasBaseKeys = Object.keys(basePlats).length > 0;
    const mergedPlats = { ...basePlats };
    for (const [k, v] of Object.entries(saved.activePlatforms)) {
      if (FORBIDDEN_KEYS.has(k)) continue;
      if (hasBaseKeys && !Object.hasOwn(basePlats, k)) continue;
      if (typeof v === 'boolean') {
        mergedPlats[k] = v;
      }
    }
    out.activePlatforms = mergedPlats;
  }

  if (typeof saved.basisMode === 'string' && VALID_BASIS_MODES.has(saved.basisMode)) {
    out.basisMode = saved.basisMode;
  }

  if (isPlainObject(saved.conditionMultipliers)) {
    const baseMults = isPlainObject(out.conditionMultipliers) ? out.conditionMultipliers : {};
    const hasBaseKeys = Object.keys(baseMults).length > 0;
    const mergedMults = { ...baseMults };
    for (const [k, v] of Object.entries(saved.conditionMultipliers)) {
      if (FORBIDDEN_KEYS.has(k)) continue;
      if (hasBaseKeys && !Object.hasOwn(baseMults, k)) continue;
      if (v === null || v === '' || typeof v === 'boolean') continue;
      const n = Number(v);
      if (Number.isFinite(n) && n > 0) {
        mergedMults[k] = n;
      }
    }
    out.conditionMultipliers = mergedMults;
  }

  const basePresets = isPlainObject(safeBase.presets) ? safeBase.presets : null;
  if (basePresets && isPlainObject(saved.presets)) {
    if (!isPlainObject(out.presets)) out.presets = structuredClone(basePresets);
    for (const [k, v] of Object.entries(saved.presets)) {
      if (FORBIDDEN_KEYS.has(k) || !Object.hasOwn(basePresets, k)) continue;
      if (!isPlainObject(v)) continue;
      const basePreset = out.presets[k];
      if (!isPlainObject(basePreset)) continue;

      const nextPreset = structuredClone(basePreset);
      if (typeof v.label === 'string' && v.label.trim().length > 0) {
        nextPreset.label = v.label.trim();
      }

      if (basePreset.type === 'tiered' || Array.isArray(basePreset.tiers)) {
        if (Array.isArray(v.tiers) && v.tiers.length > 0) {
          const validTiers = [];
          let allValid = true;
          for (const tier of v.tiers) {
            if (!isPlainObject(tier)) {
              allValid = false;
              break;
            }
            let maxVal = null;
            if (tier.max !== null) {
              if (
                tier.max === undefined ||
                tier.max === '' ||
                typeof tier.max === 'boolean'
              ) {
                allValid = false;
                break;
              }
              const m = Number(tier.max);
              if (!Number.isFinite(m) || m < 0) {
                allValid = false;
                break;
              }
              maxVal = m;
            }
            if (
              tier.rate === null ||
              tier.rate === undefined ||
              tier.rate === '' ||
              typeof tier.rate === 'boolean'
            ) {
              allValid = false;
              break;
            }
            const r = Number(tier.rate);
            if (!Number.isFinite(r) || r < 0 || r > 1) {
              allValid = false;
              break;
            }
            validTiers.push({ max: maxVal, rate: r });
          }
          if (allValid && validTiers.length > 0) {
            nextPreset.tiers = validTiers;
          }
        }
      } else {
        if (
          v.rate !== undefined &&
          v.rate !== null &&
          v.rate !== '' &&
          typeof v.rate !== 'boolean'
        ) {
          const r = Number(v.rate);
          if (Number.isFinite(r) && r >= 0 && r <= 1) {
            nextPreset.rate = r;
          }
        }
        if (
          v.flatFee !== undefined &&
          v.flatFee !== null &&
          v.flatFee !== '' &&
          typeof v.flatFee !== 'boolean'
        ) {
          const f = Number(v.flatFee);
          if (Number.isFinite(f) && f >= 0) {
            nextPreset.flatFee = f;
          }
        }
      }
      out.presets[k] = nextPreset;
    }
  }

  if (typeof saved.activePresetId === 'string' && !FORBIDDEN_KEYS.has(saved.activePresetId)) {
    if (!basePresets || Object.hasOwn(basePresets, saved.activePresetId)) {
      out.activePresetId = saved.activePresetId;
    }
  }

  if (typeof saved.autoCapture === 'boolean') out.autoCapture = saved.autoCapture;
  if (typeof saved.ecoMode === 'boolean') out.ecoMode = saved.ecoMode;
  if (typeof saved.soundEffects === 'boolean') out.soundEffects = saved.soundEffects;
  if (typeof saved.useOcr === 'boolean') out.useOcr = saved.useOcr;

  if (saved.displayCurrency === 'CAD' || saved.displayCurrency === 'USD') {
    out.displayCurrency = saved.displayCurrency;
  } else if (out.displayCurrency !== 'CAD' && out.displayCurrency !== 'USD') {
    out.displayCurrency = 'USD';
  }

  if (
    saved.usdToCad !== undefined &&
    saved.usdToCad !== null &&
    saved.usdToCad !== '' &&
    typeof saved.usdToCad !== 'boolean'
  ) {
    const fx = Number(saved.usdToCad);
    if (Number.isFinite(fx) && fx > 0.8 && fx < 2.5) {
      out.usdToCad = fx;
    }
  }
  if (
    typeof out.usdToCad !== 'number' ||
    !Number.isFinite(out.usdToCad) ||
    out.usdToCad <= 0.8 ||
    out.usdToCad >= 2.5
  ) {
    out.usdToCad = 1.39;
  }

  if (typeof saved.rapidStackMode === 'boolean') {
    out.rapidStackMode = saved.rapidStackMode;
  } else if (typeof out.rapidStackMode !== 'boolean') {
    out.rapidStackMode = false;
  }

  return out;
}

export function getJustTcgApiKey() {
  if (justTcgKeyStorageFailed) return memoryJustTcgKey;
  try {
    return (localStorage.getItem(JUSTTCG_KEY_STORAGE) || '').trim();
  } catch {
    return memoryJustTcgKey;
  }
}

export function setJustTcgApiKey(key) {
  const clean = String(key || '').trim();
  memoryJustTcgKey = clean;
  try {
    if (!clean) {
      localStorage.removeItem(JUSTTCG_KEY_STORAGE);
    } else {
      localStorage.setItem(JUSTTCG_KEY_STORAGE, clean);
    }
    justTcgKeyStorageFailed = false;
  } catch {
    justTcgKeyStorageFailed = true;
  }
}

export function getGeminiApiKey() {
  if (geminiKeyStorageFailed) return memoryGeminiKey;
  try {
    return (localStorage.getItem(GEMINI_KEY_STORAGE) || '').trim();
  } catch {
    return memoryGeminiKey;
  }
}

export function setGeminiApiKey(key) {
  const clean = String(key || '').trim();
  memoryGeminiKey = clean;
  try {
    if (!clean) {
      localStorage.removeItem(GEMINI_KEY_STORAGE);
    } else {
      localStorage.setItem(GEMINI_KEY_STORAGE, clean);
    }
    geminiKeyStorageFailed = false;
  } catch {
    geminiKeyStorageFailed = true;
  }
}

// ── Rip Sessions Persistence (localStorage with safe memory fallback) ───────

function sanitizeRipSessionList(rawList) {
  if (!Array.isArray(rawList)) return [];
  const byId = new Map();
  for (let i = 0; i < rawList.length; i++) {
    const row = rawList[i];
    if (!isPlainObject(row)) continue;
    if (typeof row.ripId !== 'string') continue;
    const ripId = row.ripId.trim();
    if (!ripId) continue;
    const sanitized = { ...cloneRecord(row), ripId };
    const existing = byId.get(ripId);
    if (!existing) {
      byId.set(ripId, sanitized);
    } else {
      const prevTs = String(existing.updatedAt || existing.createdAt || '');
      const nextTs = String(sanitized.updatedAt || sanitized.createdAt || '');
      if (nextTs >= prevTs) byId.set(ripId, sanitized);
    }
  }
  return Array.from(byId.values()).sort((a, b) =>
    String(b.updatedAt || b.createdAt || '').localeCompare(
      String(a.updatedAt || a.createdAt || '')
    )
  );
}

function readRipSessionsRaw() {
  if (ripSessionsStorageFailed || typeof localStorage === 'undefined') {
    return sanitizeRipSessionList(memoryRipSessions);
  }
  try {
    const raw = localStorage.getItem(RIP_SESSIONS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return sanitizeRipSessionList(parsed);
  } catch {
    return sanitizeRipSessionList(memoryRipSessions);
  }
}

function writeRipSessionsRaw(sessions) {
  const clean = sanitizeRipSessionList(sessions);
  memoryRipSessions = cloneRecord(clean);
  if (typeof localStorage === 'undefined') return clean;
  try {
    localStorage.setItem(RIP_SESSIONS_KEY, JSON.stringify(clean));
    ripSessionsStorageFailed = false;
  } catch {
    ripSessionsStorageFailed = true;
  }
  return clean;
}

export function loadRipSessions() {
  return readRipSessionsRaw();
}

export function saveRipSession(session) {
  if (!isPlainObject(session) || typeof session.ripId !== 'string' || !session.ripId.trim()) {
    throw new Error('saveRipSession requires a plain object with a non-empty ripId.');
  }
  const now = new Date().toISOString();
  const ripId = session.ripId.trim();
  const current = readRipSessionsRaw();
  const existingIdx = current.findIndex((s) => s.ripId === ripId);
  const existing = existingIdx >= 0 ? current[existingIdx] : null;
  const savedRecord = {
    ...cloneRecord(session),
    ripId,
    createdAt: sanitizeAddedAt(session.createdAt ?? existing?.createdAt, now),
    updatedAt: now,
  };
  if (existingIdx >= 0) {
    current[existingIdx] = savedRecord;
  } else {
    current.push(savedRecord);
  }
  writeRipSessionsRaw(current);
  return cloneRecord(savedRecord);
}

export function deleteRipSession(ripId) {
  if (typeof ripId !== 'string' || !ripId.trim()) return false;
  const id = ripId.trim();
  const current = readRipSessionsRaw();
  const next = current.filter((s) => s.ripId !== id);
  if (next.length === current.length) return false;
  writeRipSessionsRaw(next);
  return true;
}

export function clearRipSessions() {
  memoryRipSessions = [];
  if (typeof localStorage === 'undefined') {
    ripSessionsStorageFailed = false;
    return;
  }
  try {
    localStorage.removeItem(RIP_SESSIONS_KEY);
    ripSessionsStorageFailed = false;
  } catch {
    ripSessionsStorageFailed = true;
  }
}

export async function resetAllData() {
  invalidateSettingsCache();
  try {
    await Promise.all([
      clearPortfolio(),
      clearPriceCache(),
      clearSnapshots(),
      idbClear(STORES.SETTINGS),
    ]);
  } finally {
    invalidateSettingsCache();
  }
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

export async function importPortfolioJSON(jsonText, { merge = false, defaults = DEFAULT_SETTINGS } = {}) {
  const parsed = JSON.parse(jsonText);
  if (!isPlainObject(parsed) || !Array.isArray(parsed.portfolio)) {
    throw new Error('Invalid backup JSON: missing portfolio array.');
  }

  // Validate & sanitize EVERYTHING before clearing or modifying IndexedDB
  const now = new Date().toISOString();
  const validPortfolio = [];
  for (const raw of parsed.portfolio) {
    if (!isPlainObject(raw)) continue;
    if (typeof raw.cardId !== 'string' || !raw.cardId.trim()) continue;
    validPortfolio.push({
      raw,
      record: normalizePortfolioRecord(raw, now),
    });
  }

  const validSnapshots = [];
  if (Array.isArray(parsed.snapshots)) {
    for (const snap of parsed.snapshots) {
      const cleanSnap = sanitizeImportedSnapshot(snap, now);
      if (cleanSnap) validSnapshots.push(cleanSnap);
    }
  }

  const sanitizedSettings = isPlainObject(parsed.settings)
    ? deepMergeSettings(defaults || DEFAULT_SETTINGS, parsed.settings)
    : null;

  const settingsRecord = sanitizedSettings
    ? { key: 'appSettings', value: sanitizedSettings, updatedAt: now }
    : null;

  if (settingsRecord) invalidateSettingsCache();

  try {
    const db = await openDB();
    if (!db) {
      const pfMap = memoryFallback[STORES.PORTFOLIO];
      if (!merge) {
        pfMap.clear();
        for (const { record } of validPortfolio) {
          const cloned = cloneRecord(record);
          pfMap.set(cloned.uid, cloned);
        }
      } else {
        const byComposite = new Map();
        for (const row of pfMap.values()) {
          if (row && row.cardId) {
            byComposite.set(`${row.cardId}\0${row.finish}\0${row.condition}`, row);
          }
        }
        for (const { raw, record } of validPortfolio) {
          const compositeKey = `${record.cardId}\0${record.finish}\0${record.condition}`;
          const existing = byComposite.get(compositeKey);
          if (existing) {
            const merged = cloneRecord(buildMergedPortfolioRecord(existing, record, raw, now));
            pfMap.set(merged.uid, merged);
            byComposite.set(compositeKey, merged);
          } else {
            const cloned = cloneRecord(record);
            if (pfMap.has(cloned.uid)) cloned.uid = generateUid();
            pfMap.set(cloned.uid, cloned);
            byComposite.set(compositeKey, cloned);
          }
        }
      }

      if (validSnapshots.length > 0) {
        const snapMap = memoryFallback[STORES.SNAPSHOTS];
        for (const snap of validSnapshots) {
          const cloned = cloneRecord(snap);
          snapMap.set(cloned.date, cloned);
        }
      }

      if (settingsRecord) {
        memoryFallback[STORES.SETTINGS].set('appSettings', cloneRecord(settingsRecord));
      }

      return { importedCount: validPortfolio.length };
    }

    const txStores = [STORES.PORTFOLIO];
    if (validSnapshots.length > 0) txStores.push(STORES.SNAPSHOTS);
    if (settingsRecord) txStores.push(STORES.SETTINGS);

    return await new Promise((resolve, reject) => {
      try {
        const tx = db.transaction(txStores, 'readwrite');
        const pfStore = tx.objectStore(STORES.PORTFOLIO);

        const writeAuxStores = () => {
          if (validSnapshots.length > 0) {
            const snapStore = tx.objectStore(STORES.SNAPSHOTS);
            for (const snap of validSnapshots) {
              snapStore.put(snap);
            }
          }
          if (settingsRecord) {
            tx.objectStore(STORES.SETTINGS).put(settingsRecord);
          }
        };

        if (!merge) {
          pfStore.clear();
          for (const { record } of validPortfolio) {
            pfStore.put(record);
          }
          writeAuxStores();
        } else {
          const req = pfStore.getAll();
          req.onsuccess = () => {
            const existingRows = req.result || [];
            const byComposite = new Map();
            const existingUids = new Set();
            for (const row of existingRows) {
              if (!row) continue;
              if (row.uid) existingUids.add(row.uid);
              if (row.cardId) {
                byComposite.set(`${row.cardId}\0${row.finish}\0${row.condition}`, row);
              }
            }
            const toPut = new Map();
            for (const { raw, record } of validPortfolio) {
              const compositeKey = `${record.cardId}\0${record.finish}\0${record.condition}`;
              const existing = byComposite.get(compositeKey);
              if (existing) {
                const merged = buildMergedPortfolioRecord(existing, record, raw, now);
                byComposite.set(compositeKey, merged);
                toPut.set(merged.uid, merged);
              } else {
                const next = existingUids.has(record.uid)
                  ? { ...record, uid: generateUid() }
                  : record;
                existingUids.add(next.uid);
                byComposite.set(compositeKey, next);
                toPut.set(next.uid, next);
              }
            }
            for (const rec of toPut.values()) {
              pfStore.put(rec);
            }
            writeAuxStores();
          };
        }

        tx.oncomplete = () => resolve({ importedCount: validPortfolio.length });
        tx.onerror = (ev) =>
          reject(ev?.target?.error || tx.error || new Error('IndexedDB import failed'));
        tx.onabort = (ev) =>
          reject(ev?.target?.error || tx.error || new Error('IndexedDB import aborted'));
      } catch (err) {
        reject(err);
      }
    });
  } finally {
    if (settingsRecord) invalidateSettingsCache();
  }
}

function csvEscape(val) {
  let s = val == null ? '' : String(val);
  if (/^[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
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
