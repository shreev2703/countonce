/**
 * Direct browser -> Modal worker client, used by /new when NEXT_PUBLIC_WORKER_URL is set
 * (deploy/MODAL_DEPLOY.md). The worker allows the site origin via CORS and takes base64 JPEG/PNG
 * frames; the result is the standard `result.json` payload, validated with `parseResult`.
 */
import { parseResult, type Result } from "@/lib/schemas/result";

import { parseFrameBoxes, type FrameBoxes } from "./frame-boxes";

/** The worker's own limits (deploy/modal_worker.py). */
export const WORKER_MAX_IMAGES = 32; // hard per-job frame cap (MAX_FRAMES)
export const WORKER_MIN_IMAGES = 2;
export const WORKER_MAX_IMAGE_BYTES = 25 * 1024 * 1024;
export const WORKER_MAX_REQUEST_BYTES = 96 * 1024 * 1024; // whole JSON body (MAX_REQUEST_BYTES)
export const WORKER_MAX_LONG_SIDE_PX = 1568; // larger photos are downscaled before upload
export const WORKER_TIMEOUT_MS = 10 * 60 * 1000; // covers a cold start plus a 900 s job cap's typical case

export type WorkerErrorKind =
  | "not_configured"
  | "network"
  | "timeout"
  | "auth"
  | "invalid"
  | "too_large"
  | "busy"
  | "server"
  | "bad_response";

export class WorkerError extends Error {
  constructor(
    public readonly kind: WorkerErrorKind,
    message: string,
    public readonly tip?: string,
    /** Stable machine code from the worker (e.g. `too_many_frames`), when it sent one. */
    public readonly code?: string,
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
  /** Sent as `X-Invite-Code` when the worker is invite-only (COUNTONCE_INVITE_CODES). */
  inviteCode?: string;
  fetchImpl?: typeof fetch;
  signal?: AbortSignal;
  timeoutMs?: number;
  /** Downscale photos in the browser first (default true). Tests turn it off. */
  shrink?: boolean;
  /** Ask for per-photo detection boxes (`frame_boxes`); a worker without them simply omits them. */
  frameBoxes?: boolean;
  /** "Do not count" phrases, sent as `negative_prompts`; the result's `negative_prompts` says which applied. */
  exclusions?: string[];
}

export interface WorkerCount {
  result: Result;
  /** Per-photo boxes, or null when not asked for, not sent, or unreadable. */
  frameBoxes: FrameBoxes | null;
}

/**
 * Downscale a photo so its longer side is at most `WORKER_MAX_LONG_SIDE_PX`, re-encoded as JPEG.
 * Photos already small enough, and environments without canvas support, pass through unchanged.
 */
export async function shrinkImage(file: Blob, maxSide = WORKER_MAX_LONG_SIDE_PX): Promise<Blob> {
  if (typeof createImageBitmap !== "function" || typeof document === "undefined") return file;
  let bmp: ImageBitmap;
  try {
    bmp = await createImageBitmap(file);
  } catch {
    return file; // the worker will report an unreadable image with a typed error
  }
  try {
    const scale = maxSide / Math.max(bmp.width, bmp.height);
    if (scale >= 1) return file;
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(bmp.width * scale));
    canvas.height = Math.max(1, Math.round(bmp.height * scale));
    canvas.getContext("2d")?.drawImage(bmp, 0, 0, canvas.width, canvas.height);
    const out = await new Promise<Blob | null>((r) => canvas.toBlob(r, "image/jpeg", 0.92));
    return out ?? file;
  } finally {
    bmp.close();
  }
}

function codeOf(body: unknown): string | undefined {
  const d = (body as { detail?: unknown } | null)?.detail;
  const c = (d as { code?: unknown } | null)?.code;
  return typeof c === "string" ? c : undefined;
}

function tipOf(body: unknown): string | undefined {
  const t = ((body as { detail?: unknown } | null)?.detail as { tip?: unknown } | null)?.tip;
  return typeof t === "string" ? t : undefined;
}

function detailOf(body: unknown, fallback: string): string {
  const d = (body as { detail?: unknown } | null)?.detail;
  if (typeof d === "string") return d;
  const m = (d as { message?: unknown } | null)?.message;
  if (typeof m === "string") return m;
  if (Array.isArray(d)) return d.map((x) => (x as { msg?: string }).msg ?? "").filter(Boolean).join("; ") || fallback;
  return fallback;
}

/** Send photos to the worker and return the parsed result. Throws `WorkerError` with a plain-language message. */
export async function countOnWorker(files: Blob[], prompt: string, opts: CountOptions = {}): Promise<Result> {
  return (await countOnWorkerDetailed(files, prompt, opts)).result;
}

/** As `countOnWorker`, plus the optional per-photo detection boxes when `opts.frameBoxes` is set. */
export async function countOnWorkerDetailed(files: Blob[], prompt: string, opts: CountOptions = {}): Promise<WorkerCount> {
  const base = opts.url === undefined ? workerUrl() : opts.url;
  if (!base) throw new WorkerError("not_configured", "The GPU worker is not configured.", "Set NEXT_PUBLIC_WORKER_URL and redeploy.");
  if (files.length < WORKER_MIN_IMAGES || files.length > WORKER_MAX_IMAGES) {
    throw new WorkerError("invalid", `Send between ${WORKER_MIN_IMAGES} and ${WORKER_MAX_IMAGES} photos (you chose ${files.length}).`);
  }
  const oversized = files.findIndex((f) => f.size > WORKER_MAX_IMAGE_BYTES);
  if (oversized >= 0) {
    throw new WorkerError(
      "too_large",
      `Photo ${oversized + 1} is over ${WORKER_MAX_IMAGE_BYTES / 1024 / 1024} MB.`,
      "Resize or re-export it smaller.",
      "image_too_large",
    );
  }
  const prepared = opts.shrink === false ? files : await Promise.all(files.map((f) => shrinkImage(f)));
  const estimated = Math.ceil((prepared.reduce((n, f) => n + f.size, 0) * 4) / 3); // base64 inflation
  if (estimated > WORKER_MAX_REQUEST_BYTES) {
    throw new WorkerError(
      "too_large",
      `These photos add up to about ${(estimated / 1024 / 1024).toFixed(0)} MB; the limit is ${WORKER_MAX_REQUEST_BYTES / 1024 / 1024} MB.`,
      "Use fewer or smaller photos.",
      "request_too_large",
    );
  }
  const frames = await Promise.all(prepared.map(fileToBase64));
  const payloadJson = JSON.stringify({
    frames_b64: frames,
    prompt: prompt.trim(),
    assoc: opts.assoc ?? "v2",
    ...(opts.frameBoxes ? { frame_boxes: true } : {}),
    ...(opts.exclusions?.length ? { negative_prompts: opts.exclusions } : {}),
  });
  const headers: Record<string, string> = { "content-type": "application/json" };
  if (opts.token) headers.authorization = `Bearer ${opts.token}`;
  if (opts.inviteCode?.trim()) headers["x-invite-code"] = opts.inviteCode.trim();

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort("timeout"), opts.timeoutMs ?? WORKER_TIMEOUT_MS);
  opts.signal?.addEventListener("abort", () => ctrl.abort(opts.signal?.reason));
  let res: Response;
  try {
    res = await (opts.fetchImpl ?? fetch)(base, {
      method: "POST",
      headers,
      body: payloadJson,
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
  const code = codeOf(body);
  if (res.status === 403) throw new WorkerError("auth", detailOf(body, "The worker refused the request."), tipOf(body), code);
  if (res.status === 422) throw new WorkerError("invalid", detailOf(body, "The worker could not use these photos."), undefined, code);
  if (res.status === 413) {
    throw new WorkerError("too_large", detailOf(body, "The upload is too large."), "Use fewer or smaller photos.", code);
  }
  if (res.status === 429) {
    throw new WorkerError("busy", "The worker is busy right now.", "Wait a minute and try again.", code ?? "busy");
  }
  if (!res.ok) {
    throw new WorkerError("server", `The worker failed (HTTP ${res.status}).`, "Try again in a minute.");
  }
  // `frame_boxes` sits beside the result.json fields; the strict result schema must not see it.
  const obj = body && typeof body === "object" && !Array.isArray(body) ? (body as Record<string, unknown>) : null;
  const { frame_boxes: rawBoxes, ...resultBody } = obj ?? {};
  let result: Result;
  try {
    result = parseResult(obj ? resultBody : body);
  } catch {
    throw new WorkerError("bad_response", "The worker returned an unexpected result.", "The frontend and worker versions may differ.");
  }
  return { result, frameBoxes: opts.frameBoxes ? parseFrameBoxes(rawBoxes) : null };
}
