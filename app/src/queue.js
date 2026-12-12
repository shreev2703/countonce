// Offline upload queue. Photos are kept in IndexedDB (memory fallback) until the server accepts
// them, in order. Retryable failures back off; permanent ones (4xx other than 408/429) are dropped
// from the queue and reported so the UI can tell the user.

export class MemoryStore {
  constructor() {
    this.items = [];
  }
  async all() {
    return [...this.items];
  }
  async put(item) {
    this.items.push(item);
  }
  async remove(id) {
    this.items = this.items.filter((i) => i.id !== id);
  }
}

export class IdbStore {
  constructor(name = "countonce-capture") {
    this.name = name;
    this.dbp = null;
  }
  db() {
    this.dbp ??= new Promise((resolve, reject) => {
      const req = indexedDB.open(this.name, 1);
      req.onupgradeneeded = () => req.result.createObjectStore("photos", { keyPath: "id" });
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    return this.dbp;
  }
  async tx(mode, fn) {
    const db = await this.db();
    return new Promise((resolve, reject) => {
      const t = db.transaction("photos", mode);
      const r = fn(t.objectStore("photos"));
      t.oncomplete = () => resolve(r.result);
      t.onerror = () => reject(t.error);
    });
  }
  async all() {
    return ((await this.tx("readonly", (s) => s.getAll())) ?? []).sort((a, b) => a.seq - b.seq);
  }
  async put(item) {
    await this.tx("readwrite", (s) => s.put(item));
  }
  async remove(id) {
    await this.tx("readwrite", (s) => s.delete(id));
  }
}

export function isRetryable(err) {
  if (err?.retryable === true) return true;
  const s = err?.status;
  return s == null || s === 408 || s === 429 || s >= 500;
}

export class UploadQueue {
  /**
   * @param {{send:(item:object)=>Promise<any>, store?:object, onChange?:(s:object)=>void,
   *   onSent?:(item:object,res:any)=>void, onDropped?:(item:object,err:any)=>void,
   *   baseDelayMs?:number, maxDelayMs?:number, setTimer?:Function}} o
   */
  constructor(o) {
    this.send = o.send;
    this.store = o.store ?? new MemoryStore();
    this.onChange = o.onChange ?? (() => {});
    this.onSent = o.onSent ?? (() => {});
    this.onDropped = o.onDropped ?? (() => {});
    this.baseDelay = o.baseDelayMs ?? 1000;
    this.maxDelay = o.maxDelayMs ?? 30000;
    this.setTimer = o.setTimer ?? ((fn, ms) => setTimeout(fn, ms));
    this.seq = 0;
    this.pending = 0;
    this.failures = 0;
    this.running = false;
    this.timer = null;
  }

  async init() {
    const items = await this.store.all();
    this.seq = items.reduce((m, i) => Math.max(m, i.seq + 1), 0);
    this.pending = items.length;
    this.emit();
    return items.length;
  }

  emit() {
    this.onChange({ pending: this.pending, failures: this.failures, running: this.running });
  }

  async add(payload) {
    const item = { id: `${Date.now()}-${this.seq}`, seq: this.seq++, ...payload };
    await this.store.put(item);
    this.pending++;
    this.emit();
    this.flush();
    return item;
  }

  /** Send queued photos in order; stops at the first retryable failure and schedules a retry. */
  async flush() {
    if (this.running) return;
    this.running = true;
    this.emit();
    try {
      for (;;) {
        const [item] = await this.store.all();
        if (!item) break;
        try {
          const res = await this.send(item);
          await this.store.remove(item.id);
          this.pending--;
          this.failures = 0;
          this.onSent(item, res);
        } catch (err) {
          if (isRetryable(err)) {
            this.failures++;
            const wait = Math.min(this.maxDelay, this.baseDelay * 2 ** (this.failures - 1));
            clearTimeout(this.timer);
            this.timer = this.setTimer(() => this.flush(), wait);
            break;
          }
          await this.store.remove(item.id);
          this.pending--;
          this.onDropped(item, err);
        }
        this.emit();
      }
    } finally {
      this.running = false;
      this.emit();
    }
  }

  /** Call when the browser comes back online: retry now instead of waiting for the timer. */
  kick() {
    clearTimeout(this.timer);
    return this.flush();
  }

  async drain(timeoutMs = 15000) {
    const end = Date.now() + timeoutMs;
    while (this.pending > 0 && Date.now() < end) {
      await this.kick();
      if (this.pending > 0) await new Promise((r) => setTimeout(r, 100));
    }
    return this.pending === 0;
  }
}
