"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { bff } from "@/lib/api/browser";
import { exclusionProblem, exclusionsDropped, parseExclusions } from "@/lib/exclusions";
import { runFromResult, saveRun } from "@/lib/local-history";
import { canSubmit, probeImage, runPreflight, type Check, type FileInfo } from "@/lib/upload/preflight";
import { clearUploadState, uploadFile } from "@/lib/upload/resumable";
import type { Result } from "@/lib/schemas/result";
import { countOnWorkerDetailed, WorkerError, workerUrl } from "@/lib/worker/client";
import type { FrameBoxes } from "@/lib/worker/frame-boxes";
import { useLeaveGuard } from "@/lib/use-leave-guard";
import { cn } from "@/lib/utils";

import { CaptureGuide } from "./capture-guide";
import { DetectionOverlay } from "./detection-overlay";
import { ExampleBox, type Box } from "./example-box";
import { UploadLimits } from "./upload-limits";

const LEVEL_STYLE = { pass: "text-status-new", warn: "text-status-duplicate", fail: "text-status-rejected" } as const;
const LEVEL_MARK = { pass: "OK", warn: "Check", fail: "Fix" } as const;
const ATTEMPT_KEY = "co:new:attempt";
const INVITE_KEY = "co:invite";
const INVITE_ONLY = process.env.NEXT_PUBLIC_INVITE_ONLY === "1";
const INVITE_ERRORS = new Set(["ERR_INVITE_REQUIRED", "ERR_INVITE_INVALID"]);
const STAY_MESSAGE = "Counting on GPU — stay on this page until finished so your result is saved to History.";

/** The BFF fetcher plus the invite code header, when there is a code. */
function withInvite(code: string) {
  const c = code.trim();
  return (path: string, init?: RequestInit) => {
    if (!c) return bff(path, init);
    const headers = new Headers(init?.headers);
    headers.set("x-invite-code", c);
    return bff(path, { ...init, headers });
  };
}

const postJson = (body: unknown, idempotencyKey: string): RequestInit => ({
  method: "POST",
  headers: { "content-type": "application/json", "idempotency-key": idempotencyKey },
  body: JSON.stringify(body),
});

interface Attempt {
  idempotencyKey: string;
  jobId?: string;
}

function loadAttempt(): Attempt {
  const raw = sessionStorage.getItem(ATTEMPT_KEY);
  if (raw) return JSON.parse(raw) as Attempt;
  const a = { idempotencyKey: crypto.randomUUID() };
  sessionStorage.setItem(ATTEMPT_KEY, JSON.stringify(a));
  return a;
}

export function NewJobForm() {
  const router = useRouter();
  const [files, setFiles] = useState<File[]>([]);
  const [infos, setInfos] = useState<FileInfo[]>([]);
  const [online, setOnline] = useState(true);
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [box, setBox] = useState<Box | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<{ message: string; tip?: string } | null>(null);
  const [invite, setInvite] = useState("");
  const [askInvite, setAskInvite] = useState(INVITE_ONLY);
  const [progress, setProgress] = useState<Record<string, number>>({});
  const [direct, setDirect] = useState<Result | null>(null);
  const [saved, setSaved] = useState<boolean | null>(null);
  // The photos the worker counted (in the order it got them) and its boxes on each, when it sent them.
  const [overlay, setOverlay] = useState<{ photos: File[]; boxes: FrameBoxes } | null>(null);
  // What the visitor asked not to count on the last worker run, to compare with what was applied.
  const [asked, setAsked] = useState<string[]>([]);
  const submitting = useRef(false);
  const worker = workerUrl();
  const lastFiles = useRef<File[]>([]);

  useEffect(() => {
    const on = () => setOnline(navigator.onLine);
    on();
    window.addEventListener("online", on);
    window.addEventListener("offline", on);
    return () => {
      window.removeEventListener("online", on);
      window.removeEventListener("offline", on);
    };
  }, []);

  useEffect(() => {
    let live = true;
    void Promise.all(files.map(probeImage)).then((r) => live && setInfos(r));
    return () => {
      live = false;
    };
  }, [files]);

  const firstImage = useMemo(() => files.find((f) => f.type.startsWith("image/")), [files]);
  const previewUrl = useMemo(() => (firstImage ? URL.createObjectURL(firstImage) : null), [firstImage]);
  useEffect(() => () => void (previewUrl && URL.revokeObjectURL(previewUrl)), [previewUrl]);

  const checks: Check[] = useMemo(
    () =>
      runPreflight(files.length === infos.length ? infos : files.map((f) => ({ name: f.name, size: f.size })), {
        online,
        hasCrypto: typeof crypto !== "undefined" && !!crypto.randomUUID,
        hasSlice: typeof Blob !== "undefined" && "slice" in Blob.prototype,
      }),
    [files, infos, online],
  );
  const exclusions = useMemo(() => parseExclusions(negative), [negative]);
  const exclusionError = exclusionProblem(exclusions);
  const ready = canSubmit(checks) && prompt.trim().length > 0 && !exclusionError && !busy;
  // A worker count lives only in this tab until it is saved to History: leaving loses it.
  useLeaveGuard(busy && worker !== null, STAY_MESSAGE);

  const add = (list: FileList | null) => {
    if (!list) return;
    setFiles((cur) => [...cur, ...Array.from(list)]);
  };

  const showError = (err: unknown) => {
    const e2 = err as Error & { tip?: string; code?: string };
    if (e2.code && INVITE_ERRORS.has(e2.code)) {
      setAskInvite(true);
      localStorage.removeItem(INVITE_KEY); // forget a code the server refused
    }
    setError({ message: e2.message, tip: e2.tip });
  };

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (submitting.current || !ready) return; // a double tap must not create two jobs
    submitting.current = true;
    setBusy(true);
    setError(null);
    // The code is remembered until the server refuses it, so a returning visitor need not retype it.
    const code = invite.trim() || localStorage.getItem(INVITE_KEY) || "";
    if (code) localStorage.setItem(INVITE_KEY, code);
    if (worker) {
      try {
        const photos = files.filter((f) => f.type.startsWith("image/"));
        const { result, frameBoxes } = await countOnWorkerDetailed(photos, prompt, { inviteCode: code, frameBoxes: true, exclusions });
        setAsked(exclusions);
        setDirect(result);
        setOverlay(frameBoxes ? { photos, boxes: frameBoxes } : null);
        // No server keeps worker runs, so the browser does: /history lists them.
        setSaved(saveRun(localStorage, runFromResult(result)));
      } catch (err) {
        showError(err instanceof WorkerError ? err : { message: (err as Error).message });
      } finally {
        submitting.current = false;
        setBusy(false);
      }
      return;
    }
    try {
      const attempt = loadAttempt();
      const call = withInvite(code);
      const created = await call(
        "/jobs",
        postJson(
          {
            prompt: prompt.trim(),
            negative_prompts: exclusions,
            options: box ? { example_box: { file: firstImage?.name, ...box } } : {},
          },
          attempt.idempotencyKey,
        ),
      );
      const job = (await created.json()) as { id: string };
      sessionStorage.setItem(ATTEMPT_KEY, JSON.stringify({ ...attempt, jobId: job.id }));
      lastFiles.current = files;
      for (const f of files) {
        await uploadFile(f, {
          api: call,
          store: localStorage,
          jobId: job.id,
          onProgress: (sent, total) => setProgress((p) => ({ ...p, [f.name + f.size]: sent / total })),
        });
      }
      await call(`/jobs/${job.id}/submit`, postJson({}, attempt.idempotencyKey));
      clearUploadState(localStorage, job.id);
      sessionStorage.removeItem(ATTEMPT_KEY);
      router.push(`/jobs/${job.id}`);
    } catch (err) {
      showError(err);
      submitting.current = false;
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="flex flex-col gap-6" aria-label="New count">
      <UploadLimits video={!worker} inviteOnly={INVITE_ONLY} />
      <CaptureGuide />

      <Card className="flex flex-col gap-3">
        <h2 className="text-lg font-semibold">1. Add your photos</h2>
        <div className="flex flex-wrap gap-2">
          <label className="inline-flex h-11 cursor-pointer items-center rounded-md border border-border bg-card px-4 text-sm font-medium hover:bg-muted focus-within:ring-2 focus-within:ring-ring">
            Choose photos or video
            <input type="file" multiple accept="image/jpeg,image/png,image/webp,image/bmp,video/*" className="sr-only" data-testid="file-input" onChange={(e) => add(e.target.files)} />
          </label>
          <label className="inline-flex h-11 cursor-pointer items-center rounded-md border border-border bg-card px-4 text-sm font-medium hover:bg-muted focus-within:ring-2 focus-within:ring-ring">
            Take a photo
            <input type="file" accept="image/*" capture="environment" className="sr-only" data-testid="camera-input" onChange={(e) => add(e.target.files)} />
          </label>
          {files.length > 0 && (
            <Button type="button" variant="ghost" onClick={() => setFiles([])}>
              Clear all
            </Button>
          )}
        </div>
        <p aria-live="polite" className="text-sm text-muted-foreground">
          {files.length} file{files.length === 1 ? "" : "s"} selected
        </p>
        <ul aria-label="Pre-flight checks" className="flex flex-col gap-1.5" data-testid="preflight">
          {checks.map((c) => (
            <li key={c.id} data-level={c.level} className="text-sm">
              <span className={cn("mr-2 inline-block w-12 font-semibold", LEVEL_STYLE[c.level])}>{LEVEL_MARK[c.level]}</span>
              <span className="font-medium">{c.title}.</span> <span className="text-muted-foreground">{c.detail}</span>
            </li>
          ))}
        </ul>
      </Card>

      <Card className="flex flex-col gap-3">
        <h2 className="text-lg font-semibold">2. What should we count?</h2>
        <label className="flex flex-col gap-1 text-sm font-medium">
          Count these
          <input required value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="e.g. red apples" className="h-11 rounded-md border border-border bg-background px-3 text-base font-normal" data-testid="prompt" />
        </label>
        <label className="flex flex-col gap-1 text-sm font-medium">
          Do not count (optional, one per line or separated by commas)
          <textarea
            value={negative}
            onChange={(e) => setNegative(e.target.value)}
            rows={2}
            placeholder="e.g. thermos, metal bottle"
            aria-invalid={exclusionError ? true : undefined}
            aria-describedby="negative-help"
            className="rounded-md border border-border bg-background px-3 py-2 text-base font-normal"
            data-testid="negative"
          />
        </label>
        <p id="negative-help" className={cn("-mt-1 text-sm", exclusionError ? "text-status-rejected" : "text-muted-foreground")} data-testid="negative-help">
          {exclusionError ?? "Look-alikes to leave out. A box that looks more like one of these is not counted."}
        </p>
        {previewUrl && (
          <div>
            <p className="text-sm font-medium">Show one example (optional)</p>
            <p id="example-box-help" className="mb-2 text-sm text-muted-foreground">
              Click and drag a box around one object in the photo to guide detection. One clear example is enough.
            </p>
            <ExampleBox src={previewUrl} value={box} onChange={setBox} describedBy="example-box-help" />
          </div>
        )}
      </Card>

      {askInvite && (
        <label className="flex max-w-sm flex-col gap-1 text-sm font-medium">
          Invite code
          <input
            value={invite}
            onChange={(e) => setInvite(e.target.value)}
            autoComplete="off"
            autoCapitalize="off"
            spellCheck={false}
            placeholder="From the person who shared this site"
            className="h-11 rounded-md border border-border bg-background px-3 text-base font-normal"
            data-testid="invite-code"
          />
        </label>
      )}
      {error && (
        <div role="alert" className="rounded-md border border-status-rejected p-3 text-sm" data-testid="submit-error">
          <p className="font-medium">{error.message}</p>
          {error.tip && <p className="text-muted-foreground">{error.tip}</p>}
          <p className="mt-1 text-muted-foreground">{worker ? "Nothing is stored: press the button again to retry." : "Nothing is lost: press the button again and the upload continues where it stopped."}</p>
        </div>
      )}
      {direct && (
        <div role="status" className="rounded-md border border-border p-3 text-sm" data-testid="direct-result">
          <p className="text-lg font-semibold">{direct.count} found</p>
          <p className="text-muted-foreground">
            Likely range {direct.interval.low} to {direct.interval.high} ({Math.round(direct.interval.level * 100)}%).
          </p>
          {direct.negative_prompts.length > 0 && (
            <p className="text-muted-foreground" data-testid="direct-exclusions">
              Not counting: {direct.negative_prompts.join(", ")}.
            </p>
          )}
          {exclusionsDropped(asked, direct.negative_prompts) && (
            <p className="mt-1 text-status-duplicate" data-testid="direct-exclusions-ignored">
              Your &ldquo;Do not count&rdquo; list was not applied by this worker, so look-alikes may be included in the count.
            </p>
          )}
          {saved !== null && (
            <p className="mt-1 text-muted-foreground" data-testid="direct-saved">
              {saved ? (
                <>
                  Saved to{" "}
                  <Link href="/history" className="underline underline-offset-4">
                    your history in this browser
                  </Link>
                  .
                </>
              ) : (
                "This browser would not save it to your history (storage is full or blocked)."
              )}
            </p>
          )}
        </div>
      )}
      {direct && overlay && <DetectionOverlay photos={overlay.photos} frameBoxes={overlay.boxes} exclusions={direct.negative_prompts} />}
      {busy && worker && (
        <div role="status" className="rounded-md border border-status-duplicate p-3 text-sm" data-testid="worker-progress">
          <p className="font-medium">{STAY_MESSAGE}</p>
          <p className="text-muted-foreground">A cold start can take a few minutes. Leaving or reloading now loses this count.</p>
        </div>
      )}
      {busy && !worker && (
        <div role="status" className="text-sm" data-testid="upload-progress">
          Uploading…{" "}
          {files.map((f) => (
            <span key={f.name + f.size} className="mr-2">
              {Math.round((progress[f.name + f.size] ?? 0) * 100)}%
            </span>
          ))}
        </div>
      )}
      <Button type="submit" size="lg" disabled={!ready} data-testid="submit" className="self-start">
        {busy ? "Working…" : "Count"}
      </Button>
    </form>
  );
}
