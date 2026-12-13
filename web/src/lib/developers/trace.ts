/**
 * Server-side builder for the /developers replay.
 * REST: request/response shapes from `openapi.json` and `countonce/api/v1.py`, values from the
 * committed `public/demo/fruitnerf-tree-01/result.json`. Job id and key are placeholders.
 * MCP: the recorded stdio session in `content/mcp/mcp_demo_transcript.json` (copied from
 * docs/assets/ by `scripts/sync-results.mjs`; its backend is the fake worker).
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { loadDemoSceneServer } from "@/lib/result-view/demo-server";

export interface TraceStep {
  /** Direction of travel, shown as a chip. */
  kind: "request" | "response" | "note";
  title: string;
  body: string;
  /** 0-1 job progress while this step is current. */
  progress: number;
  /** Count to show once the step has arrived. */
  count: number | null;
}

export interface Trace {
  id: "rest" | "mcp";
  label: string;
  provenance: string;
  thumbs: string[];
  unit: string;
  steps: TraceStep[];
}

const json = (v: unknown) => JSON.stringify(v, null, 2);
const SCENE = "fruitnerf-tree-01";
const JOB = "JOB_ID";

function restTrace(): Trace {
  const { result, manifest, base } = loadDemoSceneServer(SCENE);
  const n = manifest.frames.length;
  const status = (s: string, stage: string | null, progress: number | null, extra: unknown = null) =>
    json({ id: JOB, status: s, stage, progress, error_code: null, error_message: null, tip: null, result: extra });
  const seconds = (k: string) => `${(result.timings[k] ?? 0).toFixed(1)} s`;
  return {
    id: "rest",
    label: "POST /v1/jobs",
    provenance: `Replay built from the committed result.json of the ${manifest.label} run (${n} photos, ${seconds("total")} of pipeline time). Field names follow the OpenAPI schema; the job id and key are placeholders and the pacing is sped up.`,
    thumbs: manifest.frames.map((f) => `${base}/thumbs/${f}.jpg`),
    unit: `${result.prompt}s`,
    steps: [
      {
        kind: "request",
        title: "POST /v1/jobs",
        body: `Authorization: Bearer co_live_REPLACE_ME\nIdempotency-Key: 6f1c…\n\n${json({ prompt: result.prompt, photos_b64: [`<${manifest.frames[0]}, base64>`, `… ${n - 1} more`] })}`,
        progress: 0,
        count: null,
      },
      {
        kind: "response",
        title: "202 Accepted",
        body: json({ id: JOB, status: "queued", n_photos: n, idempotent_replay: false, poll: `/v1/jobs/${JOB}` }),
        progress: 0,
        count: null,
      },
      { kind: "response", title: "GET /v1/jobs/{id} · running", body: status("running", "pipeline", 0.1), progress: 0.1, count: null },
      {
        kind: "note",
        title: "What the worker was doing",
        body: `detect      ${seconds("detect")}\nreconstruct ${seconds("recon")}\nassociate   ${seconds("associate")}\nconfidence  ${seconds("confidence")}`,
        progress: 0.6,
        count: null,
      },
      { kind: "response", title: "GET /v1/jobs/{id} · export", body: status("running", "export", 0.95), progress: 0.95, count: null },
      {
        kind: "response",
        title: "GET /v1/jobs/{id} · done",
        body: status("done", null, 1, {
          count: result.count,
          interval: { low: result.interval.low, high: result.interval.high, level: result.interval.level, method: result.interval.method },
          zero_count: result.zero_count,
          warnings: result.warnings,
          schema_version: result.schema_version,
        }),
        progress: 1,
        count: result.count,
      },
    ],
  };
}

interface Transcript {
  note: string;
  recorded: string;
  exchange: { method: string; params?: { name: string; arguments: Record<string, unknown> }; result: { name?: string; text?: string }[] }[];
}

function mcpTrace(): Trace {
  const t = JSON.parse(readFileSync(join(process.cwd(), "content", "mcp", "mcp_demo_transcript.json"), "utf8")) as Transcript;
  const list = t.exchange.find((e) => e.method === "tools/list")!;
  const call = t.exchange.find((e) => e.method === "tools/call")!;
  const text = call.result[0]?.text ?? "{}";
  const reply = JSON.parse(text) as { count: number; objects?: unknown };
  const args = { ...call.params!.arguments, photos: (call.params!.arguments.photos as string[]).map((p) => p.split("/").pop()) };
  return {
    id: "mcp",
    label: "MCP count_objects",
    provenance: `A real MCP stdio session recorded on ${t.recorded} and replayed here. Its backend is the fake worker, which returns one object per photo: it proves the wiring and the response shape, not accuracy. Local file paths are shortened.`,
    thumbs: [],
    unit: "objects (fake worker: one per photo)",
    steps: [
      { kind: "request", title: "tools/list", body: json({ method: "tools/list" }), progress: 0, count: null },
      { kind: "response", title: "1 tool", body: json({ tools: list.result.map((r) => r.name) }), progress: 0.2, count: null },
      { kind: "request", title: "tools/call", body: json({ method: "tools/call", params: { name: call.params!.name, arguments: args } }), progress: 0.4, count: null },
      { kind: "response", title: "tool result", body: text, progress: 1, count: reply.count },
    ],
  };
}

export const loadTraces = (): Trace[] => [restTrace(), mcpTrace()];
