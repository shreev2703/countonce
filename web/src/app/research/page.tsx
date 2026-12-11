import type { Metadata } from "next";
import Link from "next/link";

import { PageShell } from "@/components/chrome/site-chrome";
import { ResearchHeader } from "@/components/research/research-tabs";
import { ErrorVsViews } from "@/components/research/error-vs-views";
import { LimitsBox } from "@/components/research/limits-box";
import { PivotAPanel } from "@/components/benchmark/pivot-a-panel";
import { PreFixNotice } from "@/components/benchmark/prefix-notice";
import { loadErrorViews, loadFuji } from "@/lib/benchmark";

export const metadata: Metadata = {
  title: "Research · CountOnce",
  description: "The problem CountOnce tackles, how the pipeline works, measured results on real apple trees, and its limits.",
};

export const dynamic = "force-static";

const PIPELINE = [
  {
    stage: "Detect",
    what: "An open-vocabulary detector finds the prompt (“apple”) in every photo on its own.",
    tech: "GroundingDINO-tiny today; CountGD and CountGD++ planned.",
  },
  {
    stage: "Reconstruct",
    what: "A feed-forward 3D model estimates every camera and a depth map straight from the photos.",
    tech: "VGGT-1B. No depth sensor, no COLMAP run needed.",
  },
  {
    stage: "Lift",
    what: "Each detection becomes a point with a size in one shared 3D scene.",
    tech: "Mask or box pixels back-projected with the predicted depth.",
  },
  {
    stage: "Associate",
    what: "Detections that are the same physical object are merged. Two detections in one photo never are.",
    tech: "v1 3D clustering, v2 reprojection + Hungarian matching (default), v3 learned matcher.",
  },
  {
    stage: "Count",
    what: "One number, a range showing how sensitive it is to settings, warnings, and the reason for every merge.",
    tech: "Sensitivity range over merge strictness and detector thresholds.",
  },
];

const METHODS: [string, string][] = [
  ["countonce_v2", "CountOnce v2"],
  ["countonce_v1", "CountOnce v1"],
  ["sum", "Sum of photos"],
  ["max", "Max of photos"],
  ["median", "Median of photos"],
];

const LIMITS = [
  "Static scenes only. Objects that move between photos are counted twice or missed.",
  "The detector is the largest error source, followed by duplicates left by association.",
  "VGGT is sensitive to photo order, so re-running with shuffled photos can change the count.",
  "The range is a sensitivity range, not a statistical guarantee. Warnings are uncalibrated heuristics.",
];

const NEXT = [
  "Real-photo demo scenes from Fuji-SfM trees and own captures.",
  "20 to 30 hand-counted captures, including scenes with none of the target.",
  "Fix the largest error source the error breakdown shows, then re-benchmark.",
  "Upload flow, so anyone can count their own photos.",
];

export default function ResearchOverview() {
  const fuji = loadFuji();
  const ks = fuji ? [...new Set(fuji.cells.filter((c) => c.metric === "mae").map((c) => c.k))].sort((a, b) => a - b) : [];
  const cell = (m: string, k: number) => fuji?.cells.find((c) => c.method === m && c.k === k && c.metric === "mae");
  const best = (k: number) => Math.min(...METHODS.map(([m]) => cell(m, k)?.estimate ?? Infinity));

  return (
    <PageShell>
      <div className="mx-auto max-w-6xl px-5 py-12">
        <ResearchHeader
          current="/research"
          title="Counting from many views, once"
          intro="Counting objects in one photo is a solved-looking problem. Counting them across many photos is not: add the photos up and every object seen twice is counted twice; take the best single photo and everything it can't see is missed. CountOnce merges the photos in 3D first, then counts."
        />

        <section aria-labelledby="pipeline" className="mt-16">
          <h2 id="pipeline" className="font-display text-3xl font-semibold">
            The pipeline
          </h2>
          <ol className="mt-8 divide-y divide-border border-y border-border">
            {PIPELINE.map((p, i) => (
              <li key={p.stage} className="grid gap-2 py-6 md:grid-cols-[3rem_12rem_1fr_1fr] md:gap-6">
                <span className="tabular font-display text-2xl font-semibold text-cobalt">{i + 1}</span>
                <h3 className="font-display text-xl font-semibold">{p.stage}</h3>
                <p>{p.what}</p>
                <p className="text-sm text-muted-foreground">{p.tech}</p>
              </li>
            ))}
          </ol>
          <p className="mt-4 text-sm">
            <Link href="/how-it-works" className="font-medium text-cobalt underline-offset-4 hover:underline">
              Step through a recorded run
            </Link>
          </p>
        </section>

        <section aria-labelledby="results" className="mt-20">
          <h2 id="results" className="font-display text-3xl font-semibold">
            Results on real apple trees
          </h2>
          <p className="mt-3 max-w-2xl text-muted-foreground">
            Average miss in apples on the held-out Fuji-SfM test trees, by number of photos. Lower is better; the best
            method in each column is in bold. Settings were frozen on other trees first.
          </p>
          {fuji && <PreFixNotice className="mt-4 max-w-2xl" />}
          {fuji ? (
            <div className="surface mt-6 overflow-x-auto rounded-[22px]" tabIndex={0} role="region" aria-label="Results by number of photos">
              <table className="tabular w-full min-w-[36rem] text-sm">
                <thead>
                  <tr className="border-b border-border text-left text-muted-foreground">
                    <th scope="col" className="px-5 py-3 font-medium">Method</th>
                    {ks.map((k) => (
                      <th key={k} scope="col" className="px-5 py-3 text-right font-medium">
                        {k} photos
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {METHODS.map(([m, label]) => (
                    <tr key={m} className="border-b border-border last:border-0">
                      <th scope="row" className={`px-5 py-3 text-left ${m.startsWith("countonce") ? "font-semibold" : "font-normal"}`}>
                        {label}
                      </th>
                      {ks.map((k) => {
                        const c = cell(m, k);
                        const top = c && c.estimate === best(k);
                        return (
                          <td key={k} className={`px-5 py-3 text-right ${top ? "font-semibold text-cobalt" : ""}`}>
                            {c ? c.estimate.toFixed(1) : "–"}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="mt-6 rounded-[22px] border border-dashed border-border p-6 text-muted-foreground">
              Benchmark in progress. Numbers appear here once a run has produced them.
            </p>
          )}
          <ErrorVsViews data={loadErrorViews()} />
          <p className="mt-4 max-w-2xl text-sm">
            <Link href="/benchmark" className="font-medium text-cobalt underline-offset-4 hover:underline">
              Intervals, metrics and per-slice results
            </Link>
          </p>
        </section>

        <PivotAPanel />

        <LimitsBox className="mt-20" />

        <section aria-label="Limits and next steps" className="mt-20 grid gap-12 md:grid-cols-2">
          <div>
            <h2 className="font-display text-3xl font-semibold">Known limits</h2>
            <ul className="mt-6 space-y-4">
              {LIMITS.map((l) => (
                <li key={l} className="border-l-2 border-status-rejected/60 pl-4">
                  {l}
                </li>
              ))}
            </ul>
          </div>
          <div>
            <h2 className="font-display text-3xl font-semibold">Next</h2>
            <ul className="mt-6 space-y-4">
              {NEXT.map((l) => (
                <li key={l} className="border-l-2 border-cobalt/60 pl-4">
                  {l}
                </li>
              ))}
            </ul>
          </div>
        </section>

        <section aria-labelledby="code" className="mt-20 rounded-[22px] bg-ink p-8 text-white sm:p-10">
          <h2 id="code" className="font-display text-3xl font-semibold">
            Code and data
          </h2>
          <p className="mt-3 max-w-2xl text-white/70">
            Everything is open: the pipeline, the benchmark harness, and the exact settings behind every number on this
            site. Fuji-SfM images are not shown here (CC BY-NC-SA 4.0).
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a
              href="https://github.com/shreev2703/countonce"
              className="inline-flex h-11 items-center rounded-full bg-white px-5 font-medium text-ink transition-colors hover:bg-white/90"
            >
              View on GitHub
            </a>
            <Link
              href="/benchmark"
              className="inline-flex h-11 items-center rounded-full border border-white/25 px-5 font-medium transition-colors hover:border-white/60"
            >
              Full benchmark
            </Link>
          </div>
        </section>
      </div>
    </PageShell>
  );
}
