/**
 * Local browser persistence (IndexedDB + in-memory cache) for serverless
 * `CHVC0001` cloned speaker packs (`BrowserSpeakerPack`, ~42 KB per voice, zero raw audio).
 */

import type { BrowserSpeakerPack } from "../webgpu/voiceCloneEngine.ts";

const DB_NAME = "chimera_voice_clone_v1";
const STORE_NAME = "packs";
const DB_VERSION = 1;

interface StoredPackRecord {
  id: string;
  name: string;
  f0PriorHz: number;
  sex: "male" | "female";
  cSpk: ArrayBuffer;
  rTot: ArrayBuffer;
}

const memCache = new Map<string, BrowserSpeakerPack>();
let dbPromise: Promise<IDBDatabase | null> | null = null;

function openDb(): Promise<IDBDatabase | null> {
  if (dbPromise) return dbPromise;
  if (typeof indexedDB === "undefined") {
    dbPromise = Promise.resolve(null);
    return dbPromise;
  }
  dbPromise = new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return dbPromise;
}

function toRecord(id: string, pack: BrowserSpeakerPack): StoredPackRecord {
  return {
    id,
    name: pack.name,
    f0PriorHz: pack.f0PriorHz,
    sex: pack.sex,
    cSpk: pack.cSpk.slice().buffer as ArrayBuffer,
    rTot: pack.rTot.slice().buffer as ArrayBuffer,
  };
}

function fromRecord(rec: StoredPackRecord): BrowserSpeakerPack {
  return {
    name: rec.name,
    f0PriorHz: rec.f0PriorHz,
    sex: rec.sex === "male" ? "male" : "female",
    cSpk: new Float32Array(rec.cSpk.slice(0)),
    rTot: new Float32Array(rec.rTot.slice(0)),
  };
}

export function getSpeakerPackSync(id: string): BrowserSpeakerPack | null {
  return memCache.get(id) ?? null;
}

export async function saveSpeakerPack(id: string, pack: BrowserSpeakerPack): Promise<void> {
  const copy: BrowserSpeakerPack = {
    name: pack.name,
    f0PriorHz: pack.f0PriorHz,
    sex: pack.sex,
    cSpk: pack.cSpk.slice(),
    rTot: pack.rTot.slice(),
  };
  memCache.set(id, copy);
  const db = await openDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(toRecord(id, copy));
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function loadSpeakerPack(id: string): Promise<BrowserSpeakerPack | null> {
  const cached = memCache.get(id);
  if (cached) return cached;
  const db = await openDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).get(id);
      req.onsuccess = () => {
        const rec = req.result as StoredPackRecord | undefined;
        if (!rec || !rec.cSpk || !rec.rTot) {
          resolve(null);
          return;
        }
        const pack = fromRecord(rec);
        memCache.set(id, pack);
        resolve(pack);
      };
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function deleteSpeakerPack(id: string): Promise<void> {
  memCache.delete(id);
  const db = await openDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}
