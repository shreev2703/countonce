"use client";

import { useState } from "react";

import type { DemoScene } from "@/lib/result-view/demo";
import { confidenceBadge, csvForResult } from "@/lib/result-view/model";
import { groundTruthLine, plainInterval, usesTestBackends } from "@/lib/result-view/plain";
import { MethodBar } from "./method-bar";
import { cn } from "@/lib/utils";

const BADGE = {
  High: "border-solid text-status-new",
  Medium: "border-dashed text-status-duplicate",
  Low: "border-dotted text-status-rejected",
} as const;

const plural = (word: string, n: number) => (n === 1 || word.endsWith("s") ? word : `${word}s`);

/** The answer: one number, how it was reached (sightings to objects), how sure it is, and exports. */
export function CountCard({ scene }: { scene: DemoScene }) {
  const { result } = scene;
  const conf = confidenceBadge(result);
  const [shared, setShared] = useState(false);
  const sightings = Object.values(result.per_frame_counts).reduce((s, n) => s + n, 0);
  const photos = scene.manifest.frames.length;
  const truth = groundTruthLine(result.count, scene.manifest.gt_count, scene.provenance.synthetic);

  const downloadCsv = () => {
    const url = URL.createObjectURL(new Blob([csvForResult(result)], { type: "text/csv" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `${scene.manifest.scene_id}-count.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };
  const share = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setShared(true);
    } catch {
      setShared(false);
    }
  };
  const action = "rounded-full border border-border bg-white px-3.5 py-1.5 text-sm font-medium transition-colors hover:border-foreground/30";

  return (
    <section aria-labelledby="count-heading" className="surface flex flex-col gap-6 rounded-[22px] p-6">
      <div>
        <h2 id="count-heading" className="sr-only">
          Count result
        </h2>
        {truth && (
          <p
            data-testid="ground-truth"
            className={cn(
              "mb-3 inline-flex rounded-full border-2 px-3 py-1 text-sm font-semibold",
              result.count === scene.manifest.gt_count ? "border-solid text-status-new" : "border-dashed text-status-duplicate",
            )}
          >
            {truth}
          </p>
        )}
        <p className="text-sm text-muted-foreground">Counting &ldquo;{result.prompt}&rdquo;</p>
        <p
          data-testid="count"
          className="tabular mt-1 font-display text-[5.5rem] font-semibold leading-[0.9] text-cobalt"
          aria-label={`Count: ${result.count} ${result.prompt}, ${plainInterval(result)}`}
        >
          {result.count}
        </p>
        <p className="mt-2 font-medium">
          {plural(result.prompt, result.count)}, each counted once
        </p>
      </div>

      <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-border bg-border text-sm">
        <div className="bg-white p-3">
          <dt className="text-muted-foreground">Found across photos</dt>
          <dd className="tabular mt-0.5 font-display text-2xl font-semibold text-amber">{sightings}</dd>
        </div>
        <div className="bg-white p-3">
          <dt className="text-muted-foreground">Photos used</dt>
          <dd className="tabular mt-0.5 font-display text-2xl font-semibold">{photos}</dd>
        </div>
      </dl>
      <p className="-mt-3 text-sm text-muted-foreground">
        {sightings - result.count > 0
          ? `${sightings - result.count} of the ${sightings} sightings were the same object seen again, so they were merged.`
          : "No sighting was a repeat of another."}
      </p>

      <div className="border-t border-border pt-5 text-sm">
        <p className="font-medium">How much this depends on settings</p>
        <p className="mt-2">
          <span
            data-testid="confidence"
            className={cn("mr-2 inline-flex rounded-full border-2 px-2.5 py-0.5 text-xs font-semibold", BADGE[conf.level])}
          >
            {conf.level} confidence
          </span>
          <span data-testid="interval" className="text-muted-foreground">
            The real count is {plainInterval(result)}
          </span>
        </p>
        <p className="mt-2 text-muted-foreground">Because {conf.reason}.</p>
        {usesTestBackends(result) && (
          <p className="mt-3 rounded-xl bg-muted p-3 text-muted-foreground">
            This example uses a simple colour detector and known camera positions. It shows how merging works, not how
            accurate CountOnce is on real photos.
          </p>
        )}
      </div>

      {scene.comparison && <MethodBar comparison={scene.comparison} synthetic={scene.provenance.synthetic} />}

      <div className="flex flex-wrap gap-2 border-t border-border pt-5">
        <button type="button" className={action} onClick={downloadCsv}>
          Download CSV
        </button>
        <button type="button" className={action} onClick={share}>
          {shared ? "Link copied" : "Copy link"}
        </button>
        <button type="button" className={action} onClick={() => window.print()}>
          Print
        </button>
      </div>
    </section>
  );
}
