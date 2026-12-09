/**
 * Direct browser -> Modal worker client, used by /new when NEXT_PUBLIC_WORKER_URL is set
 * (deploy/MODAL_DEPLOY.md). The worker allows the site origin via CORS and takes base64 JPEG/PNG
 * frames; the result is the standard `result.json` payload, validated with `parseResult`.
 */
import { parseResult, type Result } from "@/lib/schemas/result";

/** The worker's own limits (deploy/modal_worker.py). */
export const WORKER_MAX_IMAGES = 64;
export const WORKER_MIN_IMAGES = 2;
export const WORKER_TIMEOUT_MS = 10 * 60 * 1000; // covers a cold start plus a 900 s job cap's typical case

export type WorkerErrorKind = "not_configured" | "network" | "timeout" | "auth" | "invalid" | "server" | "bad_response";

export class WorkerError extends Error {
  constructor(
    public readonly kind: WorkerErrorKind,
    message: string,
    public readonly tip?: string,
  ) {
    super(message);
    this.name = "WorkerError";
  }
}

/** Configured worker URL without a trailing slash, or null when the BFF/queue flow should be used. */
export function workerUrl(raw: string | undefined = process.env.NEXT_PUBLIC_WORKER_URL): string | null {
  const v = raw?.trim();
  if (!v) return null;
  try {
    const u = new URL(v);
    if (u.protocol !== "https:" && u.protocol !== "http:") return null;
  } catch {
    return null;
  }
  return v.replace(/\/+$/, "");
}

export async function fileToBase64(file: Blob): Promise<string> {
  const buf = new Uint8Array(await file.arrayBuffer());
  let bin = "";
  for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode(...buf.subarray(i, i + 0x8000));
  return btoa(bin);
}

export interface CountOptions {
  url?: string | null;
  assoc?: "v1" | "v2";
  token?: string;
  fetchImpl?: typeof fetch;
  signal?: AbortSignal;
  timeoutMs?: number;
}

function detailOf(body: unknown, fallback: string): string {
  const d = (body as { detail?: unknown } | null)?.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d)) return d.map((x) => (x as { msg?: string }).msg ?? "").filter(Boolean).join("; ") || fallback;
  return fallback;
}

/** Send photos to the worker and return the parsed result. Throws `WorkerError` with a plain-language message. */
export async function countOnWorker(files: Blob[], prompt: string, opts: CountOptions = {}): Promise<Result> {
  const base = opts.url === undefined ? workerUrl() : opts.url;
  if (!base) throw new WorkerError("not_configured", "The GPU worker is not configured.", "Set NEXT_PUBLIC_WORKER_URL and redeploy.");
  if (files.length < WORKER_MIN_IMAGES || files.length > WORKER_MAX_IMAGES) {
    throw new WorkerError("invalid", `Send between ${WORKER_MIN_IMAGES} and ${WORKER_MAX_IMAGES} photos (you chose ${files.length}).`);
  }
  const frames = await Promise.all(files.map(fileToBase64));
  const headers: Record<string, string> = { "content-type": "application/json" };
  if (opts.token) headers.authorization = `Bearer ${opts.token}`;

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort("timeout"), opts.timeoutMs ?? WORKER_TIMEOUT_MS);
  opts.signal?.addEventListener("abort", () => ctrl.abort(opts.signal?.reason));
  let res: Response;
  try {
    res = await (opts.fetchImpl ?? fetch)(base, {
      method: "POST",
      headers,
      body: JSON.stringify({ frames_b64: frames, prompt: prompt.trim(), assoc: opts.assoc ?? "v2" }),
      signal: ctrl.signal,
    });
  } catch (err) {
    if (ctrl.signal.reason === "timeout") {
      throw new WorkerError("timeout", "The worker took too long to answer.", "A cold GPU can take a few minutes; try again.");
    }
    if ((err as Error).name === "AbortError") throw err;
    // fetch rejects with a bare TypeError for offline, DNS failure and a CORS rejection alike.
    throw new WorkerError(
      "network",
      "Could not reach the GPU worker.",
      "Check your connection. If it persists, the worker's allowed origins may not include this site.",
    );
  } finally {
    clearTimeout(timer);
  }

  const body: unknown = await res.json().catch(() => null);
  if (res.status === 401) throw new WorkerError("auth", "The worker rejected the request (not authorised).");
  if (res.status === 422) throw new WorkerError("invalid", detailOf(body, "The worker could not use these photos."));
  if (!res.ok) {
    throw new WorkerError("server", `The worker failed (HTTP ${res.status}).`, "Try again in a minute.");
  }
  try {
    return parseResult(body);
  } catch {
    throw new WorkerError("bad_response", "The worker returned an unexpected result.", "The frontend and worker versions may differ.");
  }
}
