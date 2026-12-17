"use client";

import Link from "next/link";
import { useSyncExternalStore } from "react";

import { Button } from "@/components/ui/button";
import { clearRuns, removeRun, runsSnapshot, subscribeRuns, type LocalRun } from "@/lib/local-history";
import { cn } from "@/lib/utils";

const BADGE = {
  High: "border-solid text-status-new",
  Medium: "border-dashed text-status-duplicate",
  Low: "border-dotted text-status-rejected",
} as const;

const serverSnapshot = () => null;

function when(at: number): string {
  return new Date(at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function RunItem({ run }: { run: LocalRun }) {
  const pct = Math.round(run.level * 100);
  return (
    <li className="flex items-start justify-between gap-4 rounded-lg border border-border bg-card p-4" data-testid="local-run">
      <div className="min-w-0 flex-1">
        <p className="font-medium break-words">{run.prompt}</p>
        {run.exclusions.length > 0 && (
          <p className="text-sm text-muted-foreground break-words" data-testid="local-run-exclusions">
            Excluding {run.exclusions.join(", ")}
          </p>
        )}
        <p className="mt-1 text-xs text-muted-foreground">
          <time dateTime={new Date(run.at).toISOString()}>{when(run.at)}</time>
        </p>
        <p className="mt-2 text-sm">
          <span className={cn("inline-flex rounded-full border-2 px-2 py-0.5 text-xs font-semibold", BADGE[run.confidence])}>{run.confidence} confidence</span>{" "}
          <span className="text-muted-foreground">
            likely {run.low}–{run.high} ({pct}% range)
          </span>
        </p>
        <p className="mt-1 text-xs text-muted-foreground">Because {run.reason}.</p>
      </div>
      <div className="flex flex-col items-end gap-2">
        <p className="text-3xl font-semibold leading-none tabular-nums" aria-label={`Count: ${run.count}`} data-testid="local-run-count">
          {run.count}
        </p>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          aria-label={`Remove ${run.prompt} from this browser's history`}
          onClick={() => removeRun(window.localStorage, run.id)}
        >
          Remove
        </Button>
      </div>
    </li>
  );
}

/** History kept in this browser's localStorage, for deployments with no server-side database. */
export function LocalHistoryList({ canCount = true }: { canCount?: boolean }) {
  const runs = useSyncExternalStore(subscribeRuns, runsSnapshot, serverSnapshot);

  if (runs === null) return <p role="status">Loading…</p>;

  const note = (
    <p className="text-sm text-muted-foreground" data-testid="local-history-note">
      Saved in this browser only. Counts you run on another device or in a private window do not appear here, and clearing site data removes them.
    </p>
  );

  if (runs.length === 0) {
    return (
      <div className="flex flex-col gap-3" data-testid="history-empty">
        <p>No counts saved in this browser yet.</p>
        {note}
        {canCount && (
          <Button asChild className="self-start">
            <Link href="/new">Count something</Link>
          </Button>
        )}
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        {note}
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() => {
            if (window.confirm("Remove every count saved in this browser?")) clearRuns(window.localStorage);
          }}
        >
          Clear history
        </Button>
      </div>
      <ul className="flex flex-col gap-2" data-testid="local-history" aria-label="Counts saved in this browser">
        {runs.map((r) => (
          <RunItem key={r.id} run={r} />
        ))}
      </ul>
    </div>
  );
}
