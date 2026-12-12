// Collections: collection -> areas -> spots. Offline-first: everything lives in a local key-value
// store (IndexedDB, memory fallback) and works with no signal. The collection total and interval
// come from the A9 estimator (`POST /collections/total`) and are only refreshed when online.
//
// Statistics contract (see countonce/collection.py): `sampled` and `calibration` are disjoint sets of
// spots. A spot the user hand-counted ("hand-count this spot") is a calibration spot; every other
// spot with a model count is a sampled spot. Spots must be a simple random sample of the collection.

const Z90 = 1.645;

export class MemoryKv {
  constructor() {
    this.m = new Map();
  }
  async all() {
    return [...this.m.values()].map((v) => structuredClone(v));
  }
  async put(doc) {
    this.m.set(doc.id, structuredClone(doc));
  }
  async remove(id) {
    this.m.delete(id);
  }
}

export class IdbKv {
  constructor(name = "countonce-collections") {
    this.name = name;
    this.dbp = null;
  }
  db() {
    this.dbp ??= new Promise((resolve, reject) => {
      const req = indexedDB.open(this.name, 1);
      req.onupgradeneeded = () => req.result.createObjectStore("collections", { keyPath: "id" });
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    return this.dbp;
  }
  async tx(mode, fn) {
    const db = await this.db();
    return new Promise((resolve, reject) => {
      const t = db.transaction("collections", mode);
      const r = fn(t.objectStore("collections"));
      t.oncomplete = () => resolve(r.result);
      t.onerror = () => reject(t.error);
    });
  }
  all() {
    return this.tx("readonly", (s) => s.getAll());
  }
  put(doc) {
    return this.tx("readwrite", (s) => s.put(doc));
  }
  remove(id) {
    return this.tx("readwrite", (s) => s.delete(id));
  }
}

export function newKv() {
  return typeof indexedDB === "undefined" ? new MemoryKv() : new IdbKv();
}

let seq = 0;
export const uid = (p) => `${p}${Date.now().toString(36)}${(seq++).toString(36)}${Math.random().toString(36).slice(2, 6)}`;

/** 1-sigma from a central interval (default level 0.9); 0 when the interval is unknown. */
export function sdFromInterval(interval) {
  if (interval?.low == null || interval?.high == null) return 0;
  const z = interval.level && interval.level > 0.9 ? 1.96 : Z90;
  return Math.max(interval.high - interval.low, 0) / (2 * z);
}

export class CollectionStore {
  /** @param {{kv?: any, now?: () => string}} o */
  constructor({ kv = new MemoryKv(), now = () => new Date().toISOString() } = {}) {
    this.kv = kv;
    this.now = now;
  }

  list() {
    return this.kv.all();
  }

  async get(id) {
    return (await this.kv.all()).find((c) => c.id === id) ?? null;
  }

  async create({ name, label = "", nSpots }) {
    if (!name?.trim()) throw new Error("A collection needs a name.");
    if (!Number.isInteger(nSpots) || nSpots < 1) throw new Error("Number of spots must be a whole number >= 1.");
    const c = { id: uid("c"), name: name.trim(), label, nSpots, createdAt: this.now(), areas: [], spots: [], total: null };
    await this.kv.put(c);
    return c;
  }

  async #mutate(id, fn) {
    const c = await this.get(id);
    if (!c) throw new Error("No such collection.");
    const out = fn(c);
    await this.kv.put(c);
    return out;
  }

  addArea(id, name) {
    return this.#mutate(id, (c) => {
      if (!name?.trim()) throw new Error("An area needs a name.");
      const a = { id: uid("a"), name: name.trim() };
      c.areas.push(a);
      return a;
    });
  }

  /** `gps` is optional: {lat, lon, accuracy}; a spot never needs a location. */
  addSpot(id, { areaId = null, name, gps = null }) {
    return this.#mutate(id, (c) => {
      if (areaId && !c.areas.some((a) => a.id === areaId)) throw new Error("No such area.");
      if (c.spots.length >= c.nSpots) throw new Error(`This collection has only ${c.nSpots} spots.`);
      const s = {
        id: uid("s"), areaId, name: name?.trim() || `Spot ${c.spots.length + 1}`,
        gps: gps && Number.isFinite(gps.lat) && Number.isFinite(gps.lon) ? { lat: gps.lat, lon: gps.lon, accuracy: gps.accuracy ?? null } : null,
        result: null, hand: null, createdAt: this.now(), updatedAt: this.now(),
      };
      c.spots.push(s);
      return s;
    });
  }

  /** Per-spot model result: {count, interval?, jobId?}. */
  recordResult(id, spotId, { count, interval = null, jobId = null }) {
    return this.#mutate(id, (c) => {
      const s = findSpot(c, spotId);
      if (!Number.isFinite(count) || count < 0) throw new Error("count must be a number >= 0");
      s.result = { count, interval, sd: sdFromInterval(interval), jobId };
      s.updatedAt = this.now();
      c.total = null; // stale
      return s;
    });
  }

  /** Calibration: the user counted this spot by hand. `null` clears it. */
  setHandCount(id, spotId, hand) {
    return this.#mutate(id, (c) => {
      const s = findSpot(c, spotId);
      if (hand != null && (!Number.isInteger(hand) || hand < 0)) throw new Error("A hand count is a whole number >= 0.");
      if (hand != null && !s.result) throw new Error("Count this spot with the camera first, then hand-count it.");
      s.hand = hand;
      s.updatedAt = this.now();
      c.total = null;
      return s;
    });
  }

  saveTotal(id, total) {
    return this.#mutate(id, (c) => {
      c.total = { ...total, at: this.now() };
    });
  }
}

function findSpot(c, spotId) {
  const s = c.spots.find((x) => x.id === spotId);
  if (!s) throw new Error("No such spot.");
  return s;
}

/** Body for `POST /collections/total`, or null when there is nothing to estimate yet. */
export function totalRequest(c, level = 0.9) {
  const counted = c.spots.filter((s) => s.result);
  const sampled = counted.filter((s) => s.hand == null).map((s) => ({ model_count: s.result.count, model_sd: s.result.sd }));
  const calibration = counted
    .filter((s) => s.hand != null)
    .map((s) => ({ model_count: s.result.count, hand_count: s.hand, model_sd: s.result.sd }));
  if (!sampled.length) return null;
  return { n_spots: c.nSpots, sampled, calibration, level };
}

/** Which spots to hand-count next: counted, not yet hand-counted. */
export const calibrationCandidates = (c) => c.spots.filter((s) => s.result && s.hand == null);

export async function fetchTotal({ root, key, body, fetch: f = (...a) => fetch(...a) }) {
  const res = await f(`${root.replace(/\/$/, "")}/collections/total`, {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const out = await res.json().catch(() => null);
  if (!res.ok) throw new Error(out?.error?.message ?? `HTTP ${res.status}`);
  return out;
}

// ---- export ---------------------------------------------------------------------------------
const q = (v) => {
  const s = v == null ? "" : String(v);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

export const CSV_HEADER = [
  "collection", "area", "spot", "lat", "lon", "gps_accuracy_m", "model_count", "low", "high", "hand_count", "role", "job_id", "updated_at",
];

export function toCsv(c) {
  const area = (id) => c.areas.find((a) => a.id === id)?.name ?? "";
  const rows = c.spots.map((s) => [
    c.name, area(s.areaId), s.name, s.gps?.lat, s.gps?.lon, s.gps?.accuracy,
    s.result?.count, s.result?.interval?.low, s.result?.interval?.high, s.hand,
    !s.result ? "uncounted" : s.hand != null ? "calibration" : "sampled", s.result?.jobId, s.updatedAt,
  ]);
  const lines = [CSV_HEADER, ...rows].map((r) => r.map(q).join(","));
  if (c.total) lines.push("", ["total", c.total.total, "low", c.total.interval.low, "high", c.total.interval.high, "level", c.total.interval.level].map(q).join(","));
  return `${lines.join("\n")}\n`;
}

export function toJson(c) {
  return JSON.stringify({ format: "countonce-collection/1", ...c }, null, 2);
}
