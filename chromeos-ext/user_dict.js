// Lightweight IndexedDB store for Stage (3) user learning (committed history).
// Keeps the neural model weights frozen and promotes user-confirmed readings -> surfaces.

const DB_NAME = "japanese_ime_user_dict";
const DB_VERSION = 1;
const STORE_NAME = "history";

export class UserDictStore {
  constructor() {
    this._dbPromise = null;
    this._cache = new Map(); // reading -> Map(surface -> { count, lastUsed })
  }

  open() {
    if (this._dbPromise) return this._dbPromise;
    this._dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: ["reading", "surface"] });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    return this._dbPromise;
  }

  /** Records a confirmed (reading, surface) pair. */
  async record(reading, surface) {
    if (!reading || !surface) return;
    const now = Date.now();
    let bySurface = this._cache.get(reading);
    if (!bySurface) {
      bySurface = new Map();
      this._cache.set(reading, bySurface);
    }
    const prev = bySurface.get(surface) || { count: 0, lastUsed: 0 };
    const entry = {
      reading,
      surface,
      count: prev.count + 1,
      lastUsed: now,
    };
    bySurface.set(surface, { count: entry.count, lastUsed: entry.lastUsed });

    try {
      const db = await this.open();
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(entry);
    } catch (_) {
      // Ignore storage errors in ephemeral environments
    }
  }

  /** Returns user-learned surfaces for a reading, ordered by recency & frequency. */
  getPreferred(reading) {
    const bySurface = this._cache.get(reading);
    if (!bySurface) return [];
    return Array.from(bySurface.entries())
      .sort((a, b) => b[1].lastUsed - a[1].lastUsed || b[1].count - a[1].count)
      .map(([surface]) => surface);
  }
}
