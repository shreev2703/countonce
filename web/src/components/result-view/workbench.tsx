"use client";

/**
 * The proof workbench under the viewer: photo-count scrubber, failure-autopsy lenses and the
 * sightline / next-photo toggles. All values come from the scene's committed files (see
 * `lib/result-view/proof.ts`).
 */
import { m } from "framer-motion";

import { AnimatedNumber } from "@/components/motion/animated-number";
import type { NextView } from "@/lib/result-view/live";
import type { DemoScene } from "@/lib/result-view/demo";
import { LENSES, type Autopsy, type Lens } from "@/lib/result-view/proof";
import { cn } from "@/lib/utils";

const LENS_LABEL: Record<Lens, string> = {
  all: "All",
  uncertain: "High uncertainty",
  merged: "Multi-view merged",
  single: "Single view only",
  split: "Split / high error",
};

function lensHelp(lens: Lens, a: Autopsy): string {
  switch (lens) {
    case "all":
      return "Every counted object.";
    case "uncertain":
      return `Confidence ${a.confCut.toFixed(2)} or lower: the least confident quarter of this scene.`;
    case "merged":
      return "Seen in two or more photos and counted once.";
    case "single":
      return "Seen in one photo only, so nothing in 3D could confirm it or merge it.";
    case "split":
      return `Possibly one object counted twice: a refused sighting matched within ${a.acceptedPairCut.toFixed(0)} px (as well as the worst accepted pair), or a kept one is off by more than ${a.errorCut.toFixed(1)} px.`;
  }
}

export interface Readout {
  countonce: number;
  sum: number;
  max: number;
  hand: number | null;
}

function Tile({ label, value, testId, strong }: { label: string; value: number | null; testId: string; strong?: boolean }) {
  return (
    <div className="bg-white p-3">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className={cn("mt-0.5 font-display text-2xl font-semibold sm:text-3xl", strong && "text-cobalt")}>
        {value === null ? <span data-testid={testId}>n/a</span> : <AnimatedNumber value={value} testId={testId} />}
      </dd>
    </div>
  );
}

export function Workbench({
  k,
  photos,
  onK,
  readout,
  reruns,
  autopsy,
  lens,
  onLens,
  shown,
  rays,
  onRays,
  ghost,
  onGhost,
  nextView,
  onLookFromGhost,
  noAngles,
}: {
  k: number;
  photos: number;
  onK: (k: number) => void;
  readout: Readout;
  reruns: DemoScene["reruns"];
  autopsy: Autopsy;
  lens: Lens;
  onLens: (l: Lens) => void;
  /** Objects currently drawn. */
  shown: number;
  rays: boolean;
  onRays: (on: boolean) => void;
  ghost: boolean;
  onGhost: (on: boolean) => void;
  nextView: NextView | null;
  onLookFromGhost: () => void;
  /** True when the run stored no triangulation angle for any object. */
  noAngles: boolean;
}) {
  return (
    <section aria-label="Proof workbench" data-testid="workbench" className="surface flex min-w-0 flex-col gap-5 rounded-[22px] p-4 sm:p-5">
      <div>
        <div className="flex items-baseline justify-between gap-3">
          <label htmlFor="k-scrubber" className="text-sm font-semibold">
            Photos in play
          </label>
          <p className="text-sm tabular-nums text-muted-foreground" data-testid="k-label">
            {k === 1 ? "photo 1" : `photos 1–${k}`} of {photos}
          </p>
        </div>
        <input
          id="k-scrubber"
          data-testid="k-scrubber"
          type="range"
          min={1}
          max={photos}
          step={1}
          value={k}
          onChange={(e) => onK(Number(e.target.value))}
          className="mt-2 h-6 w-full accent-[var(--cobalt)]"
        />
        <dl aria-live="polite" className="mt-2 grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-border bg-border sm:grid-cols-4">
          <Tile label="CountOnce" value={readout.countonce} testId="k-countonce" strong />
          <Tile label="Sum of photos" value={readout.sum} testId="k-sum" />
          <Tile label="Max of one photo" value={readout.max} testId="k-max" />
          <Tile label={readout.hand === null ? "Ground truth" : "Ground truth (whole scene)"} value={readout.hand} testId="k-hand" />
        </dl>
        <p className="mt-2 text-xs text-muted-foreground">
          This is not a rerun on fewer photos: CountOnce here is the {photos}-photo result limited to objects the first{" "}
          {k === 1 ? "photo sees" : `${k} photos see`}. Sum and Max use the per-photo counts.
        </p>
        {reruns && (
          <p className="mt-1.5 text-xs text-muted-foreground" data-testid="reruns">
            Real reruns of this scene (CountOnce v4, a newer config than this demo, several photo samples):{" "}
            {reruns.map((r, i) => (
              <span key={r.k} className="tabular-nums">
                {i > 0 && "; "}k={r.k}: {r.low}–{r.high}
              </span>
            ))}
            . Source: results/pivot_a_v4/sweep.csv.
          </p>
        )}
      </div>

      <div className="border-t border-border pt-4">
        <p className="text-sm font-semibold" id="autopsy-label">
          Failure autopsy
        </p>
        <div role="group" aria-labelledby="autopsy-label" className="mt-2 flex flex-wrap gap-1.5">
          {LENSES.map((l) => (
            <button
              key={l}
              type="button"
              data-testid={`lens-${l}`}
              aria-pressed={lens === l}
              onClick={() => onLens(l)}
              className={cn(
                "relative rounded-full border px-3 py-1 text-sm font-medium transition-colors",
                lens === l ? "border-transparent text-white" : "border-border bg-white hover:border-foreground/30",
              )}
            >
              {lens === l && (
                <m.span aria-hidden layoutId="lens-pill" className="absolute inset-0 rounded-full bg-ink" transition={{ type: "spring", stiffness: 480, damping: 38 }} />
              )}
              <span className="relative">
                {LENS_LABEL[l]} <span className="tabular-nums opacity-70">{autopsy.ids[l].length}</span>
              </span>
            </button>
          ))}
        </div>
        <p className="mt-2 text-xs text-muted-foreground" data-testid="lens-help">
          {lensHelp(lens, autopsy)} Showing <span className="tabular-nums">{shown}</span>.
        </p>
      </div>

      <div className="flex flex-col gap-2 border-t border-border pt-4 text-sm">
        <label className="flex items-center gap-2">
          <input type="checkbox" data-testid="rays-toggle" checked={rays} onChange={(e) => onRays(e.target.checked)} className="h-4 w-4 accent-[var(--cobalt)]" />
          Sightlines for the selected object
        </label>
        {nextView && (
          <>
            <label className="flex items-center gap-2">
              <input type="checkbox" data-testid="ghost-toggle" checked={ghost} onChange={(e) => onGhost(e.target.checked)} className="h-4 w-4 accent-[var(--cobalt)]" />
              Suggest the next photo (ghost camera)
            </label>
            {ghost && (
              <div data-testid="ghost-hint" className="rounded-2xl bg-muted p-3">
                <p className="font-medium">{nextView.instruction}</p>
                <p className="mt-1 text-xs text-muted-foreground">
                  Would give a new angle on <span className="tabular-nums">{nextView.helps.length}</span> uncertain objects
                  {noAngles && " (this run recorded no triangulation angles, so every object counts as uncertain)"}. A
                  geometric heuristic relative to the last photo; it has only been tested in a synthetic simulation, not
                  on real photos.
                </p>
                <button type="button" data-testid="ghost-look" onClick={onLookFromGhost} className="mt-2 rounded-full border border-border bg-white px-3 py-1 text-xs font-medium hover:border-foreground/30">
                  Look from there
                </button>
              </div>
            )}
          </>
        )}
      </div>
    </section>
  );
}
