"use client";

import { useState, type ReactNode } from "react";

import { Button } from "@/components/ui/button";

export type WalkStage = {
  title: string;
  /** One line with this stage's numbers from the run, shown in the left rail while it is active. */
  note?: string;
  content: ReactNode;
};

/**
 * Step-through of the pipeline. With `intro`, it fills both columns of a `.row`: the intro, the run
 * summary and the active stage's note on the left (sticky on desktop), the stage card on the right.
 */
export function Walkthrough({ stages, intro, summary }: { stages: WalkStage[]; intro?: ReactNode; summary?: string }) {
  const [i, setI] = useState(0);
  const active = stages[i];

  const steps = (
    <div>
      <ol className="flex flex-wrap gap-2" aria-label="Pipeline stages">
        {stages.map((s, n) => (
          <li key={s.title}>
            <Button type="button" size="sm" variant={n === i ? "default" : "outline"} aria-current={n === i ? "step" : undefined} onClick={() => setI(n)}>
              {n + 1}. {s.title}
            </Button>
          </li>
        ))}
      </ol>
      <section aria-live="polite" className="mt-4 rounded-lg border border-border bg-card p-6">
        <h2 className="text-xl font-semibold">{active?.title}</h2>
        {active?.content}
      </section>
      <div className="mt-3 flex gap-2">
        <Button type="button" variant="outline" disabled={i === 0} onClick={() => setI(i - 1)}>
          Back
        </Button>
        <Button type="button" disabled={i === stages.length - 1} onClick={() => setI(i + 1)}>
          Next stage
        </Button>
      </div>
    </div>
  );

  if (!intro) return steps;
  return (
    <>
      <div className="lg:sticky lg:top-24 lg:self-start">
        {intro}
        {summary && (
          <p
            className="tabular mt-6 inline-flex items-center gap-2 rounded-full border border-[var(--hairline)] bg-[var(--surface-1)] px-3.5 py-1.5 text-[0.8125rem] text-ink"
            data-testid="run-summary"
          >
            <span aria-hidden className="size-1.5 shrink-0 rounded-full bg-emerald" />
            {summary}
          </p>
        )}
        {active?.note && (
          <p className="mt-4 max-w-[36ch] border-l-2 border-ink pl-3 text-sm leading-snug text-ink-2" data-testid="stage-note">
            <span className="font-medium text-ink">
              Stage {i + 1} of {stages.length}, {active.title}:
            </span>{" "}
            {active.note}
          </p>
        )}
      </div>
      <div className="min-w-0">{steps}</div>
    </>
  );
}
