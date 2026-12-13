"use client";

import { LIVE_STAGES, liveStageIndex } from "@/lib/result-view/live";
import { cn } from "@/lib/utils";

/** The four staged-progress steps: done steps are ticked, the current one pulses. */
export function StageProgress({ stage, status }: { stage: string | null | undefined; status: string }) {
  const at = liveStageIndex(stage, status);
  return (
    <ol className="flex flex-col gap-2 sm:flex-row sm:gap-4" aria-label="Stages" data-testid="stages" data-current={at}>
      {LIVE_STAGES.map((label, i) => {
        const state = i < at ? "done" : i === at ? "active" : "todo";
        return (
          <li
            key={label}
            data-testid={`stage-${i}`}
            data-state={state}
            aria-current={state === "active" ? "step" : undefined}
            className={cn("flex flex-1 items-center gap-2 text-sm", state === "todo" && "text-muted-foreground", state === "active" && "font-semibold")}
          >
            <span
              aria-hidden
              className={cn(
                "inline-flex size-5 shrink-0 items-center justify-center rounded-full border-2 text-[10px]",
                state === "done" && "border-status-new bg-status-new text-ground",
                state === "active" && "animate-pulse border-accent",
              )}
            >
              {state === "done" ? "✓" : i + 1}
            </span>
            {label}
          </li>
        );
      })}
    </ol>
  );
}
