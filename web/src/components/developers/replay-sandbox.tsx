"use client";

/** Plays a prepared API/MCP trace step by step. No network calls: everything is in the page. */
import { m } from "framer-motion";
import { useEffect, useState } from "react";

import { MotionProvider } from "@/components/motion/motion-provider";
import type { Trace } from "@/lib/developers/trace";
import { useMedia } from "@/lib/use-media";
import { cn } from "@/lib/utils";

const STEP_MS = 1100;

const KIND = { request: "Send", response: "Receive", note: "Server" } as const;
const KIND_TONE = { request: "text-optic", response: "text-emerald", note: "text-ink-2" } as const;

export function ReplaySandbox({ traces }: { traces: Trace[] }) {
  const [id, setId] = useState<Trace["id"]>(traces[0]!.id);
  const trace = traces.find((t) => t.id === id)!;
  const last = trace.steps.length - 1;
  /** Index of the newest step shown; -1 before anything has been sent. */
  const [at, setAt] = useState(-1);
  const [playing, setPlaying] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const reduced = useMedia("(prefers-reduced-motion: reduce)");

  useEffect(() => {
    if (!playing || at >= last) return;
    const t = window.setTimeout(() => {
      setAt((a) => a + 1);
      if (at + 1 >= last) setPlaying(false);
    }, at < 0 ? 0 : STEP_MS);
    return () => window.clearTimeout(t);
  }, [playing, at, last]);

  const run = () => {
    setPicked(null);
    if (reduced) {
      setAt(last);
      return;
    }
    setAt(-1);
    setPlaying(true);
  };
  const open = picked ?? at;
  const step = trace.steps[open];
  const progress = at < 0 ? 0 : trace.steps[at]!.progress;
  const count = at < 0 ? null : trace.steps[at]!.count;

  return (
    <MotionProvider>
      <div data-testid="sandbox" className="theme-film mt-4 min-w-0 overflow-hidden rounded-[6px] border border-border bg-ground p-4 shadow-[0_40px_80px_-40px_rgb(0_0_0/0.8)] sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div role="tablist" aria-label="Trace to replay" className="flex gap-1 rounded-full border border-border bg-ground p-1">
            {traces.map((t) => (
              <button
                key={t.id}
                type="button"
                role="tab"
                id={`trace-tab-${t.id}`}
                aria-selected={id === t.id}
                aria-controls="trace-panel"
                data-testid={`sandbox-tab-${t.id}`}
                onClick={() => {
                  setId(t.id);
                  setAt(-1);
                  setPlaying(false);
                  setPicked(null);
                }}
                className={cn("relative rounded-full px-3 py-1.5 font-mono text-xs font-medium sm:text-sm", id !== t.id && "text-muted-foreground")}
              >
                {id === t.id && (
                  <m.span aria-hidden layoutId="trace-pill" className="absolute inset-0 rounded-full bg-surface-2 shadow-[inset_0_0_0_1px_var(--hairline-strong)]" transition={{ type: "spring", stiffness: 480, damping: 38 }} />
                )}
                <span className="relative">{t.label}</span>
              </button>
            ))}
          </div>
          <button
            type="button"
            data-testid="sandbox-run"
            onClick={run}
            disabled={playing}
            className="btn btn-primary btn-sm disabled:opacity-50"
          >
            {playing ? "Replaying…" : at >= 0 ? "Replay" : "Run replay"}
          </button>
        </div>

        <div role="tabpanel" id="trace-panel" aria-labelledby={`trace-tab-${id}`}>
          <p className="mt-3 text-xs text-muted-foreground" data-testid="sandbox-provenance">
            {trace.provenance}
          </p>
          {trace.thumbs.length > 0 && (
            <ul aria-label="Photos sent" className="mt-3 grid grid-cols-6 gap-1 sm:grid-cols-12">
              {trace.thumbs.map((src, i) => (
                <li key={src}>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={src} alt={`Photo ${i + 1}`} width={160} height={107} loading="lazy" className="w-full rounded-md" />
                </li>
              ))}
            </ul>
          )}
          <div className="mt-4 h-px overflow-hidden bg-hairline-strong" role="progressbar" aria-label="Job progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress * 100)}>
            <div className="h-full origin-left bg-emerald transition-transform duration-700" style={{ transform: `scaleX(${progress})` }} />
          </div>

          <div className="mt-3 grid gap-3 md:grid-cols-[14rem_minmax(0,1fr)]">
            <ol className="flex flex-col gap-1" aria-label="Trace steps">
              {trace.steps.map((s, i) => (
                <li key={s.title}>
                  <button
                    type="button"
                    disabled={i > at}
                    aria-current={i === open ? "step" : undefined}
                    onClick={() => setPicked(i)}
                    className={cn(
                      "w-full rounded-lg border-l-2 border-transparent px-3 py-1.5 text-left text-sm transition-[background-color,opacity,border-color]",
                      i === open && "border-optic bg-surface-1",
                      i > at && "opacity-40",
                    )}
                  >
                    <span className={cn("block font-mono text-[10px] font-medium uppercase tracking-[0.08em]", KIND_TONE[s.kind])}>{KIND[s.kind]}</span>
                    {s.title}
                  </button>
                </li>
              ))}
            </ol>
            <div className="min-w-0">
              <pre tabIndex={0} aria-label="Selected step" data-testid="sandbox-body" className="h-72 overflow-auto rounded-[6px] border border-border bg-ground p-4 font-mono text-[0.75rem] leading-relaxed text-ink/90">
                <code>{step ? step.body : "Press “Run replay” to send the request."}</code>
              </pre>
              <p className="mt-2 min-h-10 text-sm" aria-live="polite" data-testid="sandbox-result">
                {count !== null && (
                  <>
                    <span className="tabular-nums text-3xl font-medium text-emerald">{count}</span> {trace.unit}
                  </>
                )}
              </p>
            </div>
          </div>
        </div>
      </div>
    </MotionProvider>
  );
}
