import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";

import { Cite } from "@/components/cite";
import { DarkIntro, PageShell } from "@/components/chrome/site-chrome";
import { BenchmarkExplorer } from "@/components/benchmark/explorer";
import { LeaderboardSection } from "@/components/benchmark/leaderboard";
import { SliceWins, SynthTable } from "@/components/benchmark/tables";
import { FailureAutopsy } from "@/components/research/failure-autopsy";
import { JumpBar } from "@/components/research/jump-bar";
import { ErrorVsViews } from "@/components/research/error-vs-views";
import { LimitsBox } from "@/components/research/limits-box";
import { Sam3VideoBaseline } from "@/components/research/sam3-video-baseline";
import { ResearchArc } from "@/components/research/research-arc";
import { PivotFinding, PivotHeat, PivotTracking } from "@/components/benchmark/pivot-a-panel";
import { PreFixNotice } from "@/components/benchmark/prefix-notice";
import { MatchedSynth } from "@/components/benchmark/matched-synth";
import { loadErrorViews, loadFuji, loadLeaderboard, loadSynth, loadSynthPooled } from "@/lib/benchmark";
import { byKSeries } from "@/components/research/by-k-chart";
import { pct, pivotA, pivotRows } from "@/lib/pivot-a";
import { LINKEDIN_URL, REPO_URL, repoPublic } from "@/lib/site";

export const metadata: Metadata = {
  title: "Research · CountOnce",
  description: "How CountOnce counts across photos, every benchmark we have run (failures included), and its limits.",
};

export const dynamic = "force-static";

const PIPELINE = [
  {
    stage: "Detect",
    what: "An open-vocabulary detector finds the prompt (“apple”) in every photo on its own.",
    tech: "GroundingDINO-tiny in the live default; CountGD++ won the detector comparison and is the evaluated stack’s detector.",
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

const PARTS = [
  ["overview", "Overview"],
  ["benchmarks", "Benchmarks"],
  ["failure-autopsy", "Failure autopsy"],
  ["limitations", "Limits & next steps"],
] as const;

/** Numbered part heading, the same rhythm as the home page's section openers. */
function Part({ n, id, title, children }: { n: number; id: string; title: string; children?: ReactNode }) {
  return (
    <header className="max-w-3xl">
      <p className="section-index">{String(n).padStart(2, "0")} / {PARTS[n - 1]![1]}</p>
      <h2 id={`${id}-title`} className="display-lg">
        {title}
      </h2>
      {children && <p className="lede mt-5">{children}</p>}
    </header>
  );
}

const NEXT = [
  "Stop v4 error rising from 10 to 20 photos. The oracle check showed this is merging, not detection: with perfect boxes v4 still gets worse as photos are added. Every hand-built fix so far failed its own rule (v5 track trimming, v6 closed loop, mask lifting, v7 singleton pruning), so the next candidate is a learned matcher behind the existing assoc: learned seam, judged on the oracle protocol first.",
  "Register a detector threshold grid above 0.4. The final rerun picked 0.4, the top of its grid, in every fold.",
  "Next-best-view on real captures: the simulation gain is small, so test whether people following the guide beat a random next photo.",
  "20 to 30 hand-counted captures, including scenes with none of the target.",
  "Real-photo demo scenes beyond the three FruitNeRF trees, and an upload flow so anyone can count their own photos.",
];

export default function Research() {
  const fuji = loadFuji();
  const synth = loadSynth();
  const ks = fuji ? [...new Set(fuji.cells.filter((c) => c.metric === "mae").map((c) => c.k))].sort((a, b) => a - b) : [];
  const cell = (m: string, k: number) => fuji?.cells.find((c) => c.method === m && c.k === k && c.metric === "mae");
  const best = (k: number) => Math.min(...METHODS.map(([m]) => cell(m, k)?.estimate ?? Infinity));

  // Where the engine stands today: the headline numbers and our own gate, each from a committed file.
  const pooled = loadSynthPooled();
  const synthMape = (m: string) => pooled?.get(m)?.mape;
  const nSynth = pooled?.get("countonce-v4")?.nScenes;
  const at = (k: string) => pivotA.by_k[k]!.mape;
  const chartKs = byKSeries().ks;
  const bestK = chartKs.reduce((a, b) => (at(String(a)).co_v4_vggt! <= at(String(b)).co_v4_vggt! ? a : b));
  const lastK = chartKs[chartKs.length - 1]!;
  const standing = [
    { value: pct(at(String(bestK)).co_v4_vggt!), text: `CountOnce v4's lowest count error, reached at ${bestK} photos.`, src: "results/pivot_a_v4/finding.json" },
    { value: pct(at(String(lastK)).co_v4_vggt!), text: `At ${lastK} photos the error climbs again: past ${bestK}, more photos make v4 worse.`, src: "results/pivot_a_v4/finding.json" },
    synthMape("countonce-v4") !== undefined && synthMape("baseline-max") !== undefined
      ? {
          value: `${synthMape("countonce-v4")!.toFixed(1)}%`,
          text: `v4 on the matched ${nSynth} synthetic scenes, against ${synthMape("baseline-max")!.toFixed(1)}% for simply taking the biggest single-photo count (${synthMape("countonce-v4-knowncam")?.toFixed(1)}% when v4 is given the true cameras).`,
          src: "bench/sparsecount/submissions/synth_only_pooled.csv",
        }
      : null,
  ].filter(Boolean) as { value: string; text: string; src: string }[];

  return (
    <PageShell bleed>
      <DarkIntro eyebrow="Research" title="Counting from many views, once">
        Counting objects in one photo is a solved-looking problem. Counting them across many photos is not: add the photos up and
        every object seen twice is counted twice; take the best single photo and everything it can&apos;t see is missed. CountOnce
        merges the photos in 3D first, then counts. Below: how, what we measured, and where it fails.
      </DarkIntro>
      <div className="bg-[var(--sheet)]">
        <JumpBar items={PARTS} />
        <div className="mx-auto max-w-[80rem] px-5 sm:px-8">
          <section id="overview" aria-labelledby="overview-title" className="research-part [--part-pad-top:4rem]">
            <Part n={1} id="overview" title="The pipeline, and why more photos hurt">
              Five stages, each with its own failure mode. The one that matters most so far: bad depth makes extra photos add
              objects instead of confirming them.
            </Part>
            <ol className="mt-12 border-y border-[var(--hairline)]" aria-label="Pipeline stages" id="pipeline">
              {PIPELINE.map((p, i) => (
                <li key={p.stage} className="grid gap-2 border-t border-[var(--hairline)] py-6 first:border-t-0 md:grid-cols-[4rem_11rem_1fr_1fr] md:gap-6">
                  <span className="method-num">{String(i + 1).padStart(2, "0")}</span>
                  <h3 className="text-lg font-medium tracking-[-0.02em]">{p.stage}</h3>
                  <p className="text-ink-2">{p.what}</p>
                  <p className="text-sm text-ink-2">{p.tech}</p>
                </li>
              ))}
            </ol>
            <p className="mt-4 text-sm">
              <Link href="/how-it-works" className="font-medium underline underline-offset-4">
                Step through a recorded run
              </Link>
            </p>

            <section aria-labelledby="why-worse" className="mt-20" data-testid="why-worse">
              <h3 id="why-worse" className="subhead">Why more photos made it worse</h3>
              <ul className="mt-4 max-w-2xl list-disc space-y-2 pl-5 text-ink-2">
                <li>On the apple tree, CountOnce v2 over-counts more with every extra photo: 1.5 times the visible fruit at 3 photos, 5.4 times at 20.</li>
                <li>The cause is depth, not camera pose: giving v2 perfect cameras changes the count from 1430 to 1404, while better depth cuts it by 37%.</li>
                <li>For v2, each extra photo adds detections whose 3D position is off by several fruit widths, so they never merge and each becomes a new object.</li>
              </ul>
              <Cite files="results/k20_diagnosis/summary.csv" />
              <figure className="mt-6">
                <a href="/figures/k20_diagnosis.png" className="block overflow-hidden rounded-[6px] bg-white p-3 shadow-[inset_0_0_0_1px_var(--hairline)]" aria-label="Open the diagnosis figure at full size">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src="/figures/k20_diagnosis.png"
                    alt="Three panels. A: reprojection residuals of true matches against non-matches, with the v2 gate at 0.5. B: the over-count ratio rises from about 1.5 at 3 views to about 5.4 at 20 views with VGGT depth, and only to 3.3 with proxy true depth. C: the share of true matches v2 can accept is about 10% with VGGT depth and 89% with proxy depth."
                    width={2400}
                    height={700}
                    loading="lazy"
                    decoding="async"
                    className="w-full"
                  />
                </a>
                <figcaption className="caption mt-2 max-w-2xl">
                  One scene (apple, 283 fruit), and the &ldquo;true depth&rdquo; arm is a proxy, so read this as a diagnosis, not a proof.
                  Source: docs/K20_DIAGNOSIS.md. Select the figure to open it full size.
                </figcaption>
              </figure>
            </section>

            <section aria-labelledby="v4" className="mt-20" data-testid="v4-results">
              <h3 id="v4" className="subhead">The v4 fix</h3>
              <p className="mt-3 max-w-2xl text-ink-2">
                v4 matches detections between photos using camera geometry and appearance, then triangulates each matched object
                instead of trusting one photo&apos;s depth. It removes most of the blow-up at 20 photos, but it is worse than v2 at 3
                and 5 photos, and engine gate G-A is not yet met.
              </p>
              <dl className="statements mt-8">
                {pivotRows().map((r) => (
                  <div key={r.k} className="statement">
                    <dt className="statement-num tabular">{pct(r.v4)}</dt>
                    <dd className="statement-text">
                      <span className="font-medium text-ink">{r.k} photos.</span> v2: {pct(r.v2)} · {r.v4 < r.v2 ? "v4 better" : "v4 worse"}
                    </dd>
                  </div>
                ))}
              </dl>
              <Cite files="results/pivot_a_v4/finding.json, results/pivot_a_v4/before_after.csv" />
            </section>

            <section aria-labelledby="nbv" className="mt-20" data-testid="nbv-results">
              <h3 id="nbv" className="subhead">Choosing the next photo</h3>
              <p className="mt-3 max-w-2xl text-ink-2">
                In simulation only (147 SparseCount-Synth scenes, oracle association, protocol frozen before the run), picking the
                next photo by expected uncertainty reduction has lower error than a random next photo by 0.7 points at 5 photos (1.5% against
                2.2%), but the paired 95% interval, [-1.36, +0.03] points, just reaches zero, so the benefit is not demonstrated. It is
                ahead at 4 photos (-1.1 points) and level by 8. Not yet tried on real photos or with people following the
                instruction.
              </p>
              <Cite files="results/nbv/paired.csv, results/nbv/summary.csv, docs/NBV_PROTOCOL.md" />
            </section>
          </section>

          <section id="benchmarks" aria-labelledby="benchmarks-title" className="research-part" data-testid="benchmarks">
            <Part n={2} id="benchmarks" title="Every benchmark, failures included">
              CountOnce against the obvious shortcuts: adding up per-photo counts (Sum), taking the largest (Max) or the middle one
              (Median). Results are shown as measured, including where CountOnce does worse. Lower is better throughout.
            </Part>
            <div className="mt-12" data-testid="pivot-a">
              <PivotFinding className="" headingClassName="subhead" />
              <PivotHeat className="mt-4" />
              <PivotTracking className="mt-4" />
              <Sam3VideoBaseline className="mt-4" />
              <ResearchArc className="mt-20" />
            </div>

            <MatchedSynth pooled={loadSynthPooled()} className="mt-20" />

            <section aria-labelledby="fuji" className="mt-20" data-testid="fuji-appendix">
              <details>
              <summary className="cursor-pointer">
                <h3 id="fuji" className="subhead inline">Appendix: pre-fix results on real apple trees (Fuji-SfM)</h3>
              </summary>
              {fuji ? (
                <>
                  <PreFixNotice className="mt-3 max-w-2xl" />
                  <p className="mb-4 mt-3 max-w-2xl text-sm text-ink-2">
                    Held-out test trees of the public Fuji-SfM dataset (research use, CC BY-NC-SA; no images shown), with settings
                    frozen on other trees first. Errors are large, and no method here is accurate enough to rely on.
                  </p>
                  <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Results by number of photos">
                    <table className="tabular w-full min-w-[36rem] text-sm">
                      <caption className="caption pb-2 text-left">Average miss in apples, by number of photos; best in each column in bold.</caption>
                      <thead>
                        <tr className="border-b border-[var(--hairline)] text-left text-ink-2">
                          <th scope="col" className="py-2 pr-4 font-normal">Method</th>
                          {ks.map((k) => (
                            <th key={k} scope="col" className="py-2 pr-4 text-right font-normal">
                              {k} photos
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {METHODS.map(([m, label]) => (
                          <tr key={m} className="border-b border-[var(--hairline)]">
                            <th scope="row" className="py-2.5 pr-4 text-left font-normal">
                              {label}
                            </th>
                            {ks.map((k) => {
                              const c = cell(m, k);
                              const top = c && c.estimate === best(k);
                              return (
                                <td key={k} className={`py-2.5 pr-4 text-right ${top ? "font-semibold text-ink" : ""}`}>
                                  {c ? c.estimate.toFixed(1) : "–"}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <div className="mt-8">
                    <BenchmarkExplorer cells={fuji.cells} />
                  </div>
                  <SliceWins fuji={fuji} />
                  <div className="mt-8">
                    <ErrorVsViews data={loadErrorViews()} />
                  </div>
                  <p className="caption mt-4">
                    Protocol {fuji.protocol}. Runs dated {fuji.date} at commit {fuji.commit}
                    {fuji.dirty ? " with uncommitted changes in the working tree" : ""}.
                  </p>
                </>
              ) : (
                <p data-testid="benchmark-empty" className="mt-4 text-ink-2">
                  Benchmark in progress. Numbers appear here once a run has produced them.
                </p>
              )}
              </details>
            </section>

            <section aria-labelledby="synth" className="mt-20">
              <h3 id="synth" className="subhead">Matcher component test (synthetic only)</h3>
              {synth ? (
                <>
                  <p className="mt-3 max-w-2xl text-sm text-ink-2">
                    Generated scenes, testing only the step that decides which detections are the same object. v3 is a learned
                    matcher trained on synthetic data; v1 and v2 were not tuned for this test, and the test has no occlusion check. It
                    says nothing about accuracy on real photos. {synth[0]?.n} test episodes, mean [95% interval].
                  </p>
                  <SynthTable rows={synth} />
                </>
              ) : (
                <p className="mt-4 text-sm text-ink-2">No committed scores for this test yet.</p>
              )}
            </section>

            <LeaderboardSection board={loadLeaderboard()} />

            <section aria-labelledby="missing" className="mt-20">
              <h3 id="missing" className="subhead">Not measured yet</h3>
              <ul className="mt-3 list-disc pl-5 text-sm text-ink-2">
                <li>Our own captured scenes, including scenes with none of the target object.</li>
                <li>End-to-end count variance when the photos are reordered, and results by scene type.</li>
                <li>Real photos of anything other than fruit; every non-fruit number above is from rendered scenes.</li>
              </ul>
            </section>
          </section>

          <section id="failure-autopsy" aria-labelledby="failure-autopsy-title" className="research-part">
            <Part n={3} id="failure-autopsy" title="Failure autopsy">
              What we tried that did not work, and where the remaining error actually comes from.
            </Part>
            <FailureAutopsy className="mt-12" />
          </section>

          <section id="limitations" aria-labelledby="limitations-title" className="research-part">
            <Part n={4} id="limitations" title="Current Limits & Next Engineering Steps">
              Where the engine stands against the bar we set ourselves, what it cannot do yet, and what comes next.
            </Part>
            <dl className="statements mt-12" data-testid="bench-kpis">
              {standing.map((f) => (
                <div key={f.text} className="statement">
                  <dt className="statement-num tabular">{f.value}</dt>
                  <dd className="statement-text">
                    {f.text}
                    <Cite files={f.src} />
                  </dd>
                </div>
              ))}
              <div className="statement" data-testid="gate-ga">
                <dt className="statement-num">Not met</dt>
                <dd className="statement-text">
                  <span className="font-medium text-ink">Gate G-A.</span> Our own bar for the engine: no worse at 20 photos than at 10,
                  and better than summing or taking the max from 5 photos on.
                </dd>
              </div>
            </dl>
            <p className="caption mt-6 max-w-3xl" data-testid="roadmap-note">
              Real photos are measured on fruit trees only. Shelves, boxes and row crops are next and not yet measured; six
              non-fruit domains are measured in simulation only.
            </p>
            <LimitsBox className="mt-12" headingClassName="subhead" />
            <section aria-label="Next steps" className="mt-16">
              <h3 className="subhead">Next</h3>
              <Cite files="results/pivot_a_v5/before_after.csv, results/pivot_a_v6_full/finding.json, results/mask_lift/finding.json, results/pivot_a_v7/finding.json, results/oracle/finding.json, results/pivot_a_q5/thresholds.json" />
              <ol className="mt-6 border-t border-[var(--hairline)]">
                {NEXT.map((l, i) => (
                  <li key={l} className="grid gap-2 border-b border-[var(--hairline)] py-5 md:grid-cols-[4rem_1fr]">
                    <span className="method-num">{String(i + 1).padStart(2, "0")}</span>
                    <span className="max-w-3xl">{l}</span>
                  </li>
                ))}
              </ol>
            </section>
            <section aria-labelledby="code" className="mt-16">
              <h3 id="code" className="subhead">Code and data</h3>
              <p className="mt-3 max-w-2xl text-ink-2">
                {repoPublic()
                  ? "Everything is open: the pipeline, the benchmark harness, and the exact settings behind every number on this site."
                  : "The pipeline, the benchmark harness and the exact settings behind every number on this site are in one repository, shared on request for now."}{" "}
                Fuji-SfM images are not shown here (CC BY-NC-SA 4.0).
              </p>
              <div className="mt-6 flex flex-wrap gap-3">
                {repoPublic() ? (
                  <a href={REPO_URL} className="btn btn-primary">
                    View on GitHub
                  </a>
                ) : (
                  <a href={LINKEDIN_URL} className="btn btn-primary" data-repo-private="link">
                    Code available on request
                  </a>
                )}
                <Link href="/developers" className="btn btn-secondary">
                  Developer docs
                </Link>
              </div>
            </section>
          </section>
        </div>
      </div>
    </PageShell>
  );
}
