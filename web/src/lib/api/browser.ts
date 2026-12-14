/** Browser-side API helpers. Everything goes through the same-origin BFF proxy at /api/backend. */
import { ApiError } from "./client";
import type { components } from "./schema.gen";

export const BFF = "/api/backend";

export type JobView = {
  id: string;
  prompt: string;
  status: string;
  stage: string | null;
  progress: number;
  error_code: string | null;
  error_message: string | null;
  tip?: string;
  attempts: number;
  created_at: number;
  finished_at: number | null;
  negative_prompts: string[];
  options: Record<string, unknown>;
  files?: number;
};
export type Health = { status: string; workers_online: number; processing_paused: boolean; queue: { queued: number; running: number } };
export type PublicStatus = Omit<Health, "status"> & {
  worker?: { online: number; last_heartbeat_age_s: number | null; queue_oldest_wait_s: number | null };
  spend?: { spent_usd: number; cap_usd: number | null; fraction: number | null; per_key_cap_usd: number | null; busiest_key_fraction: number | null; alert: boolean; capped: boolean };
  alerts?: { code: string; message: string }[];
  recent: { status: string; finished_at: number; wait_s: number | null; run_s: number | null }[];
};
/** What `/status` gives when the API is unreachable: the BFF answers 200 rather than 502. */
export type StatusOffline = { offline: true };
export type StatusResult = PublicStatus | StatusOffline;
export const isOffline = (s: StatusResult): s is StatusOffline => "offline" in s && s.offline === true;
export type { components };

export async function bff(path: string, init?: RequestInit): Promise<Response> {
  const res = await fetch(`${BFF}${path}`, init);
  if (res.status === 401 && typeof window !== "undefined") {
    // eslint-disable-next-line @next/next/no-location-assign-relative-destination -- full reload clears client state
    window.location.href = `/signin?next=${encodeURIComponent(window.location.pathname)}`;
  }
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { error?: { code?: string; message?: string; tip?: string; retryable?: boolean } };
    const e = new ApiError(res.status, body.error?.code ?? "http_error", body.error?.message ?? res.statusText, body.error?.retryable ?? res.status >= 500);
    (e as ApiError & { tip?: string }).tip = body.error?.tip;
    throw e;
  }
  return res;
}

const json = async <T>(p: string, init?: RequestInit) => (await bff(p, init)).json() as Promise<T>;
const post = (body: unknown, headers: Record<string, string> = {}): RequestInit => ({
  method: "POST",
  headers: { "content-type": "application/json", ...headers },
  body: JSON.stringify(body),
});

/** "reject" is "not one", "add" is "missed one" (the id is `<photo>:u<x>,<y>` in photo pixels). */
export type CorrectionAction = "reject" | "merge" | "split" | "add";
/** The model's count and what the user changed, kept apart. */
export type CorrectionSummary = { model_count: number; corrected_count: number; user_added: number; user_removed: number };
export type CorrectionsView = { corrections: { action: string; detection_ids: string[] }[]; corrected_count: number | null } & Partial<CorrectionSummary>;

export const api = {
  health: () => json<Health>("/health"),
  status: () => json<StatusResult>("/status"),
  listJobs: () => json<{ jobs: JobView[] }>("/jobs"),
  getJob: (id: string) => json<JobView>(`/jobs/${id}`),
  createJob: (body: { prompt: string; negative_prompts: string[]; options: Record<string, unknown> }, idempotencyKey: string) =>
    json<{ id: string; status: string; idempotent_replay: boolean }>("/jobs", post(body, { "idempotency-key": idempotencyKey })),
  submit: (id: string, idempotencyKey: string) =>
    json<JobView & { idempotent_replay: boolean }>(`/jobs/${id}/submit`, post({}, { "idempotency-key": idempotencyKey })),
  deleteJob: (id: string) => json<{ id: string }>(`/jobs/${id}`, { method: "DELETE" }),
  getResult: (id: string) => json<{ job: JobView; result: { result_json: unknown; warnings_json: unknown }; outputs: { id: string; name: string; bytes: number; url: string }[] }>(`/jobs/${id}/result`),
  share: (id: string) => json<{ token: string; url: string }>(`/jobs/${id}/share`, post({})),
  feedback: (id: string, body: { correct: boolean; user_count?: number | null; comment?: string | null }) =>
    json<{ id: string }>(`/jobs/${id}/feedback`, post(body)),
  corrections: (id: string) => json<CorrectionsView>(`/jobs/${id}/corrections`),
  correct: (id: string, body: { action: CorrectionAction; detection_ids: string[]; consent?: boolean }) =>
    json<CorrectionSummary & { corrections: number; idempotent_replay: boolean }>(`/jobs/${id}/corrections`, post(body)),
  /** Consented "missed one" / "not one" taps as COCO JSON. */
  correctionsCoco: (id: string) => json<unknown>(`/jobs/${id}/corrections/coco`),
};

export const TERMINAL = ["done", "failed", "dead_letter", "deleted"];
