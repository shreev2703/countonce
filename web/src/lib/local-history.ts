/**
 * Browser-local run history for deployments with no server-side database (the direct GPU worker
 * flow). Each finished count from /new is kept in localStorage, so the list belongs to this browser
 * only: another device, a private window or clearing site data starts empty.
 *
 * Only a small summary is stored (no photos, no instances), and the list is capped, so it stays
 * well inside the storage quota. Reads never throw: unreadable or foreign entries are skipped.
 */
import { z } from "zod";

import { confidenceBadge } from "@/lib/result-view/model";
import type { Result } from "@/lib/schemas/result";

export const HISTORY_KEY = "co:history:v1";
export const HISTORY_LIMIT = 50;
/** Fired on `window` after this tab changes the list (the `storage` event covers other tabs). */
const CHANGE_EVENT = "co:history-change";

const LocalRunSchema = z.object({
  id: z.string().min(1),
  /** Epoch milliseconds when the count finished. */
  at: z.number().finite(),
  prompt: z.string(),
  exclusions: z.array(z.string()),
  count: z.number().int().min(0),
  low: z.number().int(),
  high: z.number().int(),
  /** Coverage of the range, 0 to 1 (0.9 means a 90% range). */
  level: z.number().gt(0).lt(1),
  confidence: z.enum(["High", "Medium", "Low"]),
  reason: z.string(),
});

export type LocalRun = z.infer<typeof LocalRunSchema>;

/** The summary stored for one finished count. */
export function runFromResult(result: Result, at: number = Date.now(), id: string = newId()): LocalRun {
  const conf = confidenceBadge(result);
  return {
    id,
    at,
    prompt: result.prompt.trim(),
    exclusions: result.negative_prompts.map((s) => s.trim()).filter(Boolean),
    count: result.count,
    low: result.interval.low,
    high: result.interval.high,
    level: result.interval.level,
    confidence: conf.level,
    reason: conf.reason,
  };
}

function newId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") return crypto.randomUUID();
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

/** Parse the stored list, newest first, dropping anything that does not match the schema. */
export function parseRuns(raw: string | null): LocalRun[] {
  if (!raw) return [];
  let data: unknown;
  try {
    data = JSON.parse(raw);
  } catch {
    return [];
  }
  if (!Array.isArray(data)) return [];
  const runs: LocalRun[] = [];
  for (const item of data) {
    const r = LocalRunSchema.safeParse(item);
    if (r.success) runs.push(r.data);
  }
  return runs.sort((a, b) => b.at - a.at);
}

function read(store: Storage): LocalRun[] {
  try {
    return parseRuns(store.getItem(HISTORY_KEY));
  } catch {
    return []; // storage blocked (some privacy modes throw on access)
  }
}

/** Write the list; false when storage is unavailable or full. */
function write(store: Storage, runs: LocalRun[]): boolean {
  try {
    if (runs.length === 0) store.removeItem(HISTORY_KEY);
    else store.setItem(HISTORY_KEY, JSON.stringify(runs));
  } catch {
    return false;
  }
  if (typeof window !== "undefined") window.dispatchEvent(new Event(CHANGE_EVENT));
  return true;
}

export function loadRuns(store: Storage): LocalRun[] {
  return read(store);
}

/** Add a run at the top, keeping at most `HISTORY_LIMIT`. Returns false if it could not be saved. */
export function saveRun(store: Storage, run: LocalRun): boolean {
  const rest = read(store).filter((r) => r.id !== run.id);
  return write(store, [run, ...rest].slice(0, HISTORY_LIMIT));
}

export function removeRun(store: Storage, id: string): boolean {
  return write(store, read(store).filter((r) => r.id !== id));
}

export function clearRuns(store: Storage): boolean {
  return write(store, []);
}

/** For `useSyncExternalStore`: notify on changes from this tab and from other tabs. */
export function subscribeRuns(onChange: () => void): () => void {
  const onStorage = (e: StorageEvent) => {
    if (e.key === null || e.key === HISTORY_KEY) onChange();
  };
  window.addEventListener(CHANGE_EVENT, onChange);
  window.addEventListener("storage", onStorage);
  return () => {
    window.removeEventListener(CHANGE_EVENT, onChange);
    window.removeEventListener("storage", onStorage);
  };
}

let cachedRaw: string | null | undefined;
let cachedRuns: LocalRun[] = [];

/** For `useSyncExternalStore`: a stable array until the stored text changes. */
export function runsSnapshot(): LocalRun[] {
  let raw: string | null;
  try {
    raw = window.localStorage.getItem(HISTORY_KEY);
  } catch {
    raw = null;
  }
  if (raw !== cachedRaw) {
    cachedRaw = raw;
    cachedRuns = parseRuns(raw);
  }
  return cachedRuns;
}
