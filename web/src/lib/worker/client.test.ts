import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";

import { countOnWorker, fileToBase64, WorkerError, workerUrl } from "./client";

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
