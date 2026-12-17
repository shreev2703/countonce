import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";

import {
  countOnWorker,
  countOnWorkerDetailed,
  fileToBase64,
  WORKER_MAX_IMAGES,
  WORKER_MAX_IMAGE_BYTES,
  WorkerError,
  workerUrl,
} from "./client";

const fixture = JSON.parse(readFileSync(join(__dirname, "../../../../tests/fixtures/schemas/v1.1/result.json"), "utf8"));
const A = new Blob(["a"]);
const B = new Blob(["b"]);
const files = [A, B];
const URL_ = "https://w.modal.run";
const reply = (status: number, body: unknown) => vi.fn(async () => new Response(JSON.stringify(body), { status }));
const kind = async (p: Promise<unknown>) => ((await p.catch((e) => e)) as WorkerError).kind;

describe("workerUrl", () => {
  it("is null when unset, blank or not http(s)", () => {
    expect(workerUrl(undefined)).toBeNull();
    expect(workerUrl("  ")).toBeNull();
    expect(workerUrl("ftp://x.test")).toBeNull();
    expect(workerUrl("nonsense")).toBeNull();
  });
  it("trims trailing slashes", () => expect(workerUrl("https://w.modal.run//")).toBe("https://w.modal.run"));
});

describe("countOnWorker", () => {
  it("sends the Do not count list as negative_prompts", async () => {
    const f = reply(200, { ...fixture, negative_prompts: ["thermos", "tumbler"] });
    const r = await countOnWorkerDetailed(files, "bottles", { url: URL_, fetchImpl: f as unknown as typeof fetch, exclusions: ["thermos", "tumbler"] });
    const [, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(JSON.parse(init.body as string).negative_prompts).toEqual(["thermos", "tumbler"]);
    expect(r.result.negative_prompts).toEqual(["thermos", "tumbler"]);
  });

  it("asks for frame boxes only when told to, and keeps them out of the strict result", async () => {
    const boxes = {
      version: 1,
      photos_used: [0, 1],
      truncated: false,
      boxes: [{ id: "0:0", photo: 0, box: [0.1, 0.2, 0.3, 0.4], kept: true, object: 0, status: "new", reason: null }],
    };
    const f = reply(200, { ...fixture, frame_boxes: boxes });
    const r = await countOnWorkerDetailed(files, "apples", { url: URL_, fetchImpl: f as unknown as typeof fetch, frameBoxes: true });
    expect(r.result.count).toBe(fixture.count);
    expect(r.frameBoxes?.boxes[0]?.box).toEqual([0.1, 0.2, 0.3, 0.4]);
    const [, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(JSON.parse(init.body as string).frame_boxes).toBe(true);

    expect(JSON.parse(init.body as string).negative_prompts).toBeUndefined(); // none given: not sent

    // An older worker sends no boxes; a malformed overlay is dropped without failing the count.
    for (const extra of [{}, { frame_boxes: { version: 1, boxes: [{ photo: 0, box: [2, 0, 1, 1] }] } }]) {
      const g = reply(200, { ...fixture, ...extra });
      const out = await countOnWorkerDetailed(files, "apples", { url: URL_, fetchImpl: g as unknown as typeof fetch, frameBoxes: true });
      expect(out.result.count).toBe(fixture.count);
      expect(out.frameBoxes).toBeNull();
    }
  });

  it("posts base64 frames as JSON and parses the result", async () => {
    const f = reply(200, fixture);
    const r = await countOnWorker(files, " apples ", { url: URL_, fetchImpl: f as unknown as typeof fetch, token: "t" });
    expect(r.count).toBe(fixture.count);
    const [url, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(URL_);
    expect((init.headers as Record<string, string>).authorization).toBe("Bearer t");
    expect(JSON.parse(init.body as string)).toEqual({
      frames_b64: [await fileToBase64(A), await fileToBase64(B)],
      prompt: "apples",
      assoc: "v2",
    });
  });

  it("maps failures to typed errors", async () => {
    const run = (f: unknown, o = {}) => countOnWorker(files, "x", { url: URL_, fetchImpl: f as typeof fetch, ...o });
    expect(await kind(run(reply(401, {})))).toBe("auth");
    expect(await kind(run(reply(422, { detail: "need 2" })))).toBe("invalid");
    expect((await run(reply(422, { detail: "need 2" })).catch((e) => e)).message).toBe("need 2");
    expect(await kind(run(reply(502, {})))).toBe("server");
    expect(await kind(run(reply(200, { nope: 1 })))).toBe("bad_response");
    expect(await kind(run(vi.fn(async () => Promise.reject(new TypeError("Failed to fetch")))))).toBe("network");
  });

  it("times out", async () => {
    const hang = (_u: string, init: RequestInit) =>
      new Promise((_, rej) => init.signal?.addEventListener("abort", () => rej(new DOMException("x", "AbortError"))));
    expect(await kind(countOnWorker(files, "x", { url: URL_, fetchImpl: hang as unknown as typeof fetch, timeoutMs: 10 }))).toBe("timeout");
  });

  it("rejects unconfigured URL and bad photo counts without calling fetch", async () => {
    const f = vi.fn();
    expect(await kind(countOnWorker(files, "x", { url: null, fetchImpl: f as unknown as typeof fetch }))).toBe("not_configured");
    expect(await kind(countOnWorker([A], "x", { url: URL_, fetchImpl: f as unknown as typeof fetch }))).toBe("invalid");
    expect(f).not.toHaveBeenCalled();
  });
});

describe("cost guardrails", () => {
  const f = () => vi.fn();
  const opts = (fn: unknown) => ({ url: URL_, fetchImpl: fn as unknown as typeof fetch });

  it("rejects more than the frame cap before any network call", async () => {
    const fn = f();
    const err = (await countOnWorker(Array(WORKER_MAX_IMAGES + 1).fill(A), "x", opts(fn)).catch((e) => e)) as WorkerError;
    expect(err).toBeInstanceOf(WorkerError);
    expect(err.kind).toBe("invalid");
    expect(fn).not.toHaveBeenCalled();
  });

  it("rejects an oversized photo with a typed too_large error", async () => {
    const fn = f();
    const big = { size: WORKER_MAX_IMAGE_BYTES + 1 } as Blob;
    const err = (await countOnWorker([A, big], "x", opts(fn)).catch((e) => e)) as WorkerError;
    expect([err.kind, err.code]).toEqual(["too_large", "image_too_large"]);
    expect(fn).not.toHaveBeenCalled();
  });

  it("rejects a request body over the size limit before sending", async () => {
    const fn = f();
    const fat = new Blob([new Uint8Array(20 * 1024 * 1024)]); // under the per-photo cap, 4 of them overflow the body cap
    const err = (await countOnWorker([fat, fat, fat, fat], "x", { ...opts(fn), shrink: false }).catch((e) => e)) as WorkerError;
    expect([err.kind, err.code]).toEqual(["too_large", "request_too_large"]);
    expect(fn).not.toHaveBeenCalled();
  });

  it("maps server 413 and 429 to typed errors, keeping the worker's code and message", async () => {
    const run = (status: number, body: unknown) => countOnWorker(files, "x", opts(reply(status, body))).then(() => { throw new Error("expected rejection"); }, (e: WorkerError) => e);
    const tooLarge = await run(413, { detail: { code: "image_too_large", message: "image 1 exceeds 25 MiB" } });
    expect([tooLarge.kind, tooLarge.code, tooLarge.message]).toEqual(["too_large", "image_too_large", "image 1 exceeds 25 MiB"]);
    const busy = await run(429, { detail: { code: "busy", message: "at capacity" } });
    expect([busy.kind, busy.code]).toEqual(["busy", "busy"]);
    const frames = await run(422, { detail: { code: "too_many_frames", message: "at most 32 images per job, got 33" } });
    expect([frames.kind, frames.code, frames.message]).toEqual(["invalid", "too_many_frames", "at most 32 images per job, got 33"]);
  });

  it("sends the invite code and maps a 403 to the worker's friendly message, code and tip", async () => {
    const ok = reply(200, fixture);
    await countOnWorker(files, "x", { ...opts(ok), inviteCode: " alpha " });
    const [, init] = ok.mock.calls[0] as unknown as [string, RequestInit];
    expect((init.headers as Record<string, string>)["x-invite-code"]).toBe("alpha");

    const none = reply(200, fixture);
    await countOnWorker(files, "x", { ...opts(none), inviteCode: "  " });
    expect((none.mock.calls[0] as unknown as [string, RequestInit])[1].headers).not.toHaveProperty("x-invite-code");

    const detail = { code: "ERR_INVITE_REQUIRED", message: "This preview is invite-only. Enter your invite code to upload.", tip: "Ask for a code." };
    const e = (await countOnWorker(files, "x", opts(reply(403, { detail }))).catch((x) => x)) as WorkerError;
    expect([e.kind, e.code, e.message, e.tip]).toEqual(["auth", "ERR_INVITE_REQUIRED", detail.message, "Ask for a code."]);
  });
});
