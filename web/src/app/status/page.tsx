import type { Metadata } from "next";

import { PageShell } from "@/components/chrome/site-chrome";
import { ShowcaseMode } from "@/components/status/showcase-mode";
import { StatusPanel } from "@/components/status/status-panel";
import { workerUrl } from "@/lib/worker/client";

export const metadata: Metadata = {
  title: "Status · CountOnce",
  description: "Whether the processing worker is online, the queue length and recent job times.",
};

/**
 * Three deployments: a self-hosted API with a queue (live status, polled), a serverless worker only
 * (nothing to poll: pinging it would wake a GPU), or neither (showcase mode). Decided at build time,
 * like /new, from the same NEXT_PUBLIC_* variables.
 */
function backendMode(): "api" | "worker" | "none" {
  if (process.env.NEXT_PUBLIC_UPLOADS_ENABLED === "1") return "api";
  return workerUrl() ? "worker" : "none";
}

const INTRO = {
  api: "Photos are processed by a single GPU worker that is not always switched on. This page refreshes by itself.",
  worker: "Photos go straight to a serverless GPU worker that starts on demand.",
  none: "Whether a GPU worker is attached to this deployment, and how to attach one.",
};

export default function StatusPage() {
  const mode = backendMode();
  return (
    <PageShell>
      <div className="mx-auto max-w-3xl px-4 py-10">
        <h1 className="display-xl">Status</h1>
        <p className="mt-2 text-muted-foreground">{INTRO[mode]}</p>
        {mode === "api" && <StatusPanel />}
        {mode === "worker" && (
          <p className="mt-6 rounded-lg border border-border bg-card p-6 text-muted-foreground" data-testid="status-worker">
            The worker scales to zero when idle, so there is no queue to show. The first count after a quiet spell
            includes a cold start of a few minutes.
          </p>
        )}
        {mode === "none" && <ShowcaseMode reason="not_configured" testId="status-showcase" />}
      </div>
    </PageShell>
  );
}
