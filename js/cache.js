/* ImgCull — persistent scan cache (IndexedDB).
 *
 * Stores the finished metrics (incl. the thumbnail data-URL) for every photo
 * that was analysed, keyed by file identity, so re-loading the same folder in
 * a later session skips the Python scan entirely.  Key layout (see app.js):
 *
 *     v<CACHE_VERSION>|<detector>|<basename>|<size>|<lastModified>
 *
 * Version/detector are part of the key, so bumping the engine version or
 * switching Haar <-> heuristic faces naturally invalidates old entries.
 */
"use strict";

window.ImgCache = (function () {
  const DB_NAME = "imgcull-cache";
  const DB_VERSION = 1;
  const STORE = "scans";
  let dbPromise = null;

  function open() {
    if (dbPromise) return dbPromise;
    dbPromise = new Promise((resolve, reject) => {
      if (!window.indexedDB) {
        reject(new Error("IndexedDB unavailable"));
        return;
      }
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE)) {
          db.createObjectStore(STORE, { keyPath: "key" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error("indexedDB.open failed"));
      req.onblocked = () => reject(new Error("indexedDB blocked"));
    });
    return dbPromise;
  }

  function requestAsPromise(req) {
    return new Promise((resolve, reject) => {
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function get(key) {
    const db = await open();
    const tx = db.transaction(STORE, "readonly");
    const result = await requestAsPromise(tx.objectStore(STORE).get(key));
    return result || null;
  }

  async function put(record) {
    const db = await open();
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).put(record);
    return new Promise((resolve, reject) => {
      tx.oncomplete = () => resolve(true);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error || new Error("transaction aborted"));
    });
  }

  async function clear() {
    const db = await open();
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).clear();
    return new Promise((resolve, reject) => {
      tx.oncomplete = () => resolve(true);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  }

  async function count() {
    const db = await open();
    const tx = db.transaction(STORE, "readonly");
    const result = await requestAsPromise(tx.objectStore(STORE).count());
    return result || 0;
  }

  return { get, put, clear, count };
})();
