import type { Metadata } from "next";
import Link from "next/link";

import { Cite } from "@/components/cite";
import { PageShell } from "@/components/chrome/site-chrome";
import { ResearchHeader } from "@/components/research/research-tabs";
import { ErrorVsViews } from "@/components/research/error-vs-views";
import { LimitsBox } from "@/components/research/limits-box";
import { PivotFinding, PivotHeat, PivotTracking } from "@/components/benchmark/pivot-a-panel";
import { PreFixNotice } from "@/components/benchmark/prefix-notice";
import { MatchedSynth } from "@/components/benchmark/matched-synth";
import { loadErrorViews, loadFuji, loadSynthPooled } from "@/lib/benchmark";
import { pct, pivotRows } from "@/lib/pivot-a";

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
    tech: "v1 3D clustering, v2 reprojection + Hungarian matching (live default), v3 learned matcher, v4 triangulated association (evaluated, not yet the default).",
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

const NEXT = [
  "Stop v4 error rising from 10 to 20 photos. The pre-registered v5 (trim each track's worst boxes) cut the 20-photo error from 72.9% to 60.0% but still failed its apple test (17.0% at 10 photos, 101.0% at 20), so it is not adopted; closed-loop association (v6) is pre-registered and not yet run.",
  "Next-best-view on real captures: the simulation gain is small, so test whether people following the guide beat a random next photo.",
  "20 to 30 hand-counted captures, including scenes with none of the target.",
  "Real-photo demo scenes beyond the three FruitNeRF trees, and an upload flow so anyone can count their own photos.",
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

        <PivotFinding className="mt-20" />

        <section aria-labelledby="why-worse" className="mt-20" data-testid="why-worse">
          <h2 id="why-worse" className="font-display text-3xl font-semibold">
            Why more photos made it worse
          </h2>
          <ul className="mt-4 max-w-2xl list-disc space-y-2 pl-5">
            <li>On the apple tree, CountOnce v2 over-counts more with every extra photo: 1.5 times the visible fruit at 3 photos, 5.4 times at 20.</li>
            <li>The cause is depth, not camera pose: giving v2 perfect cameras changes the count from 1430 to 1404, while better depth cuts it by 37%.</li>
            <li>For v2, each extra photo adds detections whose 3D position is off by several fruit widths, so they never merge and each becomes a new object.</li>
          </ul>
          <Cite files="results/k20_diagnosis/summary.csv" />
          <figure className="mt-6">
            <a href="/figures/k20_diagnosis.png" className="block overflow-hidden rounded-[22px] border border-border bg-surface-1 p-3" aria-label="Open the diagnosis figure at full size">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src="/figures/k20_diagnosis.png"
                alt="Three panels. A: reprojection residuals of true matches against non-matches, with the v2 gate at 0.5. B: the over-count ratio rises from about 1.5 at 3 views to about 5.4 at 20 views with VGGT depth, and only to 3.3 with proxy true depth. C: the share of true matches v2 can accept is about 10% with VGGT depth and 89% with proxy depth."
                width={2400}
                height={700}
                loading="lazy"
                decoding="async"
                /* A light matplotlib figure, shown dark: inverted, then hue-rotated so the series keep their colours. */
                className="w-full rounded-xl bg-white p-2 [filter:invert(0.93)_hue-rotate(180deg)_saturate(1.3)]"
              />
            </a>
            <figcaption className="mt-2 max-w-2xl text-xs text-muted-foreground">
              One scene (apple, 283 fruit), and the &ldquo;true depth&rdquo; arm is a proxy, so read this as a diagnosis, not a proof.
              Source: docs/K20_DIAGNOSIS.md. Select the figure to open it full size.
            </figcaption>
          </figure>
        </section>

        <section aria-labelledby="v4" className="mt-20" data-testid="v4-results">
          <h2 id="v4" className="font-display text-3xl font-semibold">
            The v4 fix
          </h2>
          <p className="mt-3 max-w-2xl text-muted-foreground">
            v4 matches detections between photos using camera geometry and appearance, then triangulates each matched object
            instead of trusting one photo&apos;s depth. It removes most of the blow-up at 20 photos, but it is worse than v2 at 3
            and 5 photos, and engine gate G-A is not yet met.
          </p>
          <dl className="mt-6 grid gap-px overflow-hidden rounded-2xl border border-border bg-border sm:grid-cols-2 lg:grid-cols-4">
            {pivotRows().map((r) => (
              <div key={r.k} className="bg-card p-5">
                <dt className="text-sm text-muted-foreground">{r.k} photos</dt>
                <dd className="tabular mt-1 font-display text-4xl font-semibold">{pct(r.v4)}</dd>
                <dd className="tabular mt-1 text-sm text-muted-foreground">
                  v2: {pct(r.v2)} · {r.v4 < r.v2 ? "v4 better" : "v4 worse"}
                </dd>
              </div>
            ))}
          </dl>
          <Cite files="results/pivot_a_v4/finding.json, results/pivot_a_v4/before_after.csv" />
        </section>

        <MatchedSynth pooled={loadSynthPooled()} compact className="mt-20" />

        <section aria-labelledby="nbv" className="mt-20" data-testid="nbv-results">
          <h2 id="nbv" className="font-display text-3xl font-semibold">
            Choosing the next photo
          </h2>
          <p className="mt-3 max-w-2xl text-muted-foreground">
            In simulation only (147 SparseCount-Synth scenes, oracle association, protocol frozen before the run), picking the
            next photo by expected uncertainty reduction has lower error than a random next photo by 0.7 points at 5 photos (1.5% against
            2.2%), but the paired 95% interval, [-1.36, +0.03] points, just reaches zero, so the benefit is not demonstrated. It is
            ahead at 4 photos (-1.1 points) and level by 8. Not yet tried on real photos or with people following the
            instruction.
          </p>
          <Cite files="results/nbv/paired.csv, results/nbv/summary.csv, docs/NBV_PROTOCOL.md" />
        </section>

        <PivotTracking className="mt-20" />

        <PivotHeat className="mt-4" />

        <LimitsBox className="mt-20" />

        <section aria-label="Next steps" className="mt-20">
          <h2 className="font-display text-3xl font-semibold">Next</h2>
          <Cite files="results/pivot_a_v5/before_after.csv, results/pivot_a_v5/per_tree.csv, configs/pivot_a_v5.yaml" />
          <ul className="mt-6 grid gap-4 md:grid-cols-2">
            {NEXT.map((l) => (
              <li key={l} className="border-l-2 border-cobalt/60 pl-4">
                {l}
              </li>
            ))}
          </ul>
        </section>

        <section aria-labelledby="results" className="mt-20" data-testid="fuji-appendix">
          <details>
            <summary id="results" className="cursor-pointer font-display text-2xl font-semibold">
              Appendix: pre-fix results on Fuji-SfM apple trees
            </summary>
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
            <div className="mt-4">
              <ErrorVsViews data={loadErrorViews()} />
            </div>
            <p className="mt-4 max-w-2xl text-sm">
              <Link href="/benchmark" className="font-medium text-cobalt underline-offset-4 hover:underline">
                Intervals, metrics and per-slice results
              </Link>
            </p>
          </details>
        </section>

        <section aria-labelledby="code" className="surface mt-20 rounded-[22px] p-8 sm:p-10">
          <h2 id="code" className="font-display text-3xl font-semibold">
            Code and data
          </h2>
          <p className="mt-3 max-w-2xl text-muted-foreground">
            Everything is open: the pipeline, the benchmark harness, and the exact settings behind every number on this
            site. Fuji-SfM images are not shown here (CC BY-NC-SA 4.0).
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a
              href="https://github.com/shreev2703/countonce"
              className="btn btn-primary"
            >
              View on GitHub
            </a>
            <Link
              href="/benchmark"
              className="btn btn-secondary"
            >
              Full benchmark
            </Link>
          </div>
        </section>
      </div>
    </PageShell>
  );
}
