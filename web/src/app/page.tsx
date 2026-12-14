import Link from "next/link";
import type { ReactNode } from "react";

import { Cite } from "@/components/cite";
import { PageShell } from "@/components/chrome/site-chrome";
import { FruitNerfAttribution } from "@/components/attribution";
import { CinemaHero } from "@/components/landing/cinema-hero";
import { ProofStage } from "@/components/landing/proof-stage";
import { LimitsBox } from "@/components/research/limits-box";
import { MotionProvider } from "@/components/motion/motion-provider";
import { byKSeries } from "@/components/research/by-k-chart";
import { KChart } from "@/components/research/k-chart";
import { PhotoCrop } from "@/components/result-view/photo-crop";
import { CapturePlan, ContactSheet, sheetSubject, TriangulateSketch } from "@/components/landing/sheet";
import { countingAvailable } from "@/lib/counting-available";
import { loadSynthPooled } from "@/lib/benchmark";
import { loadStageData } from "@/lib/hero/stage";
import { objectLabel } from "@/lib/result-view/model";
import { pct, pivotA } from "@/lib/pivot-a";

const WORKBENCH = "/demo/fruitnerf-tree-01";

const AUDIENCES = [
  { id: "teams", title: "For teams", body: "Upload 3 to 5 photos, get one count with a range and the reason behind each merge. Treat it as a second opinion next to a hand count, not a replacement.", href: "/new", cta: "Start a count" },
  { id: "developers", title: "For developers", body: "Submit photos over the HTTP API and read back counts and per-object explanations as JSON, or replay both traces offline.", href: "/developers", cta: "Developer docs" },
  { id: "researchers", title: "For researchers", body: "The benchmark, the sweep over number of photos, the failures and the open problems are all published with the code.", href: "/research", cta: "Read the research" },
];

/** Section opener: wide display headline and an optional lede. */
function Opener({ id, title, children }: { id: string; title: string; children?: ReactNode }) {
  return (
    <header className="max-w-3xl">
      <h2 id={id} className="display-lg">
        {title}
      </h2>
      {children && <p className="lede mt-5">{children}</p>}
    </header>
  );
}

const photoNo = (v: number) => v + 1;
const joinAnd = (xs: (string | number)[]) => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);

export default function Home() {
  const stage = loadStageData();
  const pooled = loadSynthPooled();
  const synth = (m: string) => pooled?.get(m)?.mape;
  const nSynth = pooled?.get("countonce-v4")?.nScenes;
  const at = (k: string) => pivotA.by_k[k]!.mape;
  const chart = byKSeries();
  const ks = chart.ks;
  const bestK = ks.reduce((a, b) => (at(String(a)).co_v4_vggt! <= at(String(b)).co_v4_vggt! ? a : b));
  const lastK = ks[ks.length - 1]!;

  const subject = sheetSubject(stage);
  const proof = subject?.proof;
  const refusal = subject?.refusal;
  const camOf = (v: number) => stage.cameras.find((c) => c.view === v);
  const photoOf = (v: number) => (stage.photoBase ? `${stage.photoBase}/${stage.frames[v]}.webp` : `${stage.base}/thumbs/${stage.frames[v]}.jpg`);
  const errorPx = proof?.meanErrorPx != null ? `${proof.meanErrorPx.toFixed(1)} px` : "";
  const refusedPx = refusal ? `${refusal.reprojectionPx.toFixed(0)} px` : null;

  const findings = [
    { value: pct(at(String(bestK)).co_v4_vggt!), text: `CountOnce v4's lowest count error, reached at ${bestK} photos.`, src: "results/pivot_a_v4/finding.json" },
    { value: pct(at(String(lastK)).co_v4_vggt!), text: `At ${lastK} photos the error climbs again: past ${bestK}, more photos make v4 worse.`, src: "results/pivot_a_v4/finding.json" },
    synth("countonce-v4") !== undefined && synth("baseline-max") !== undefined
      ? {
          value: `${synth("countonce-v4")!.toFixed(1)}%`,
          text: `v4 on the matched ${nSynth} synthetic scenes, against ${synth("baseline-max")!.toFixed(1)}% for simply taking the biggest single-photo count (${synth("countonce-v4-knowncam")?.toFixed(1)}% when v4 is given the true cameras).`,
          src: "bench/sparsecount/submissions/synth_only_pooled.csv",
        }
      : null,
  ].filter(Boolean) as { value: string; text: string; src: string }[];

  return (
    <PageShell bleed>
      <MotionProvider>
        <CinemaHero facts={{ photos: stage.counts.photos, sightings: stage.counts.sightings, unique: stage.counts.unique, sum: stage.counts.sum, hand: stage.counts.hand }} workbenchHref={WORKBENCH} stageHref="#proof-stage" />
        <Cite files="web/public/demo/fruitnerf-tree-01/result.json, web/public/demo/fruitnerf-tree-01/comparison.json" />

        <div className="mx-auto max-w-[76rem] px-5 sm:px-6">
          <section id="sheet" aria-labelledby="sheet-title" className="pt-20 sm:pt-28">
            <Opener id="sheet-title" title="Circle each apple once, across every photo.">
              The tree was shot from {stage.counts.photos} positions, so most apples turn up in several frames. Add up the
              per-photo counts and you get {stage.counts.sum}; a person counted {stage.counts.hand ?? "n/a"} by hand. CountOnce
              works out which sightings are the same apple and counts each one once.
            </Opener>
            <figure className="mt-10 sm:mt-12">
              <ContactSheet stage={stage} />
              {proof && subject && (
                <figcaption className="caption mt-3 max-w-3xl">
                  Circled: object {objectLabel(proof.id)}, kept in photos {joinAnd(subject.marks.filter((m) => m.kind === "kept").map((m) => photoNo(m.view)))}, where
                  its sightlines meet within {errorPx}.
                  {refusal && (
                    <>
                      {" "}
                      Struck: a sighting in photo {photoNo(refusal.otherView)} that CountOnce refused, {refusal.reprojectionPx.toFixed(1)} px off.
                    </>
                  )}
                </figcaption>
              )}
            </figure>
          </section>
        </div>

        <div className="mx-auto max-w-[76rem] px-5 pt-24 sm:px-6 sm:pt-32">
          <ProofStage data={stage} workbenchHref={WORKBENCH} />
          <FruitNerfAttribution className="mt-3" />
        </div>

        <div className="mx-auto max-w-[76rem] px-5 sm:px-6">
          <section id="architecture" aria-labelledby="architecture-title" className="scroll-mt-24 pt-24 sm:pt-32">
            <Opener id="architecture-title" title="Three steps, every one checkable">
              No depth sensor and no markers. Ordinary photos go in; one count comes out, with the geometry behind every merge.
            </Opener>
            <ol className="method mt-12" data-testid="architecture">
              <li className="method-step">
                <span className="method-num block" aria-hidden>1</span>
                <div className="method-art p-3">
                  <CapturePlan stage={stage} />
                </div>
                <h3 className="subhead">Take a handful of photos</h3>
                <p>
                  Walk around and shoot from different sides. Above: the {stage.counts.photos} positions the demo tree was shot from,
                  around its {stage.counts.unique} counted apples. Three to ten photos is the range we have measured.
                </p>
              </li>
              <li className="method-step">
                <span className="method-num block" aria-hidden>2</span>
                <div className="method-art p-3">
                  <TriangulateSketch errorPx={errorPx} refusedPx={refusedPx} />
                </div>
                <h3 className="subhead">Rebuild the scene, line up the sightings</h3>
                <p>
                  The cameras are recovered from the photos themselves. Each sighting becomes a line of sight; where lines from
                  different photos meet, that is one object. A match that misses by more than a few pixels is refused.
                </p>
              </li>
              <li className="method-step">
                <span className="method-num block" aria-hidden>3</span>
                <div className="method-art grid place-items-center p-3">
                  {proof && (
                    <div className="grid w-full max-w-[17rem] grid-cols-3 gap-2">
                      {proof.observations.map((o) => {
                        const cam = camOf(o.view);
                        const uv = stage.uv[o.det];
                        return cam && uv ? (
                          <figure key={o.det}>
                            <PhotoCrop src={photoOf(o.view)} uv={uv} width={cam.width} height={cam.height} tone="kept" className="rounded-[3px]" />
                            <figcaption className="tabular mt-1 text-[0.75rem] font-semibold [font-stretch:87.5%]">
                              Photo {photoNo(o.view)}
                              <span className="block font-normal text-ink-2">{o.errorPx?.toFixed(1)} px</span>
                            </figcaption>
                          </figure>
                        ) : null;
                      })}
                      {proof.refusals.slice(0, 1).map((r) => {
                        const cam = camOf(r.otherView);
                        const uv = stage.uv[r.other];
                        return cam && uv ? (
                          <figure key={r.other}>
                            <PhotoCrop src={photoOf(r.otherView)} uv={uv} width={cam.width} height={cam.height} tone="refused" className="rounded-[3px]" />
                            <figcaption className="tabular mt-1 text-[0.75rem] font-semibold text-coral [font-stretch:87.5%]">
                              Photo {photoNo(r.otherView)}
                              <span className="block font-normal">refused</span>
                            </figcaption>
                          </figure>
                        ) : null;
                      })}
                    </div>
                  )}
                </div>
                <h3 className="subhead">Keep the proof</h3>
                <p>
                  Every merge keeps the pixels it came from and how closely its sightlines met; every refusal keeps its reason.
                  Open any apple in the workbench and check it yourself.
                </p>
              </li>
            </ol>
            <p className="caption mt-10 max-w-3xl" data-testid="roadmap-note">
              Real photos are measured on fruit trees only. Shelves, boxes and row crops are next and not yet measured; six
              non-fruit domains are measured in simulation only.
            </p>
          </section>

          <section id="benchmark" aria-labelledby="benchmark-title" className="scroll-mt-16 pt-24 sm:pt-32">
            <Opener id="benchmark-title" title="What we have measured, failures included">
              Leave-one-scene-out on {pivotA.n_scenes} FruitNeRF scenes ({pivotA.n_synthetic} synthetic, {pivotA.n_real} real), plus a
              matched set of {nSynth ?? "n/a"} synthetic scenes. Lower is better on every chart here.
            </Opener>
            <Cite files="results/pivot_a_v4/finding.json" />

            <div className="mt-12 grid gap-x-12 gap-y-12 lg:grid-cols-[minmax(0,1fr)_21rem]">
              <figure data-testid="by-k-chart">
                <figcaption>
                  <span className="subhead block">Count error against number of photos</span>
                  <span className="caption mt-1 block">Pivot A v4, {pivotA.n_scenes} FruitNeRF scenes, leave-one-scene-out</span>
                </figcaption>
                <div className="mt-6">
                  <KChart {...chart} note={`Verified finding: ${pivotA.finding.split(". ")[0]}.`} />
                </div>
              </figure>

              <div className="grid content-start gap-8" data-testid="bench-kpis">
                {findings.map((f) => (
                  <div key={f.text} className="finding">
                    <p className="finding-num tabular">{f.value}</p>
                    <p className="mt-2 leading-snug text-ink-2">{f.text}</p>
                    <Cite files={f.src} />
                  </div>
                ))}
                <div className="finding" data-testid="gate-ga">
                  <p className="subhead">Gate G-A: not met</p>
                  <p className="mt-2 leading-snug text-ink-2">
                    Our own bar for the engine: no worse at 20 photos than at 10, and better than summing or taking the max from 5
                    photos on.
                  </p>
                </div>
              </div>
            </div>

            <LimitsBox variant="accordion" className="mt-16" />
            <div className="mt-8 flex flex-wrap gap-3">
              <Link href="/benchmark" className="btn btn-secondary btn-sm">
                Full benchmark
              </Link>
              <Link href="/research" className="btn btn-secondary btn-sm">
                Read the research
              </Link>
            </div>
          </section>

          <section aria-label="Who it is for" className="py-24 sm:py-32">
            <div className="grid gap-10 md:grid-cols-3 md:gap-10">
              {AUDIENCES.map((a) => (
                <div key={a.id} id={a.id} className="finding">
                  <h2 className="subhead">{a.title}</h2>
                  <p className="mt-3 leading-relaxed text-ink-2">{a.body}</p>
                  {a.href === "/new" && !countingAvailable() && (
                    <p className="caption mt-2">Uploads are not switched on for this site yet.</p>
                  )}
                  <Link href={a.href} className="link mt-4 inline-flex">
                    {a.cta}
                  </Link>
                </div>
              ))}
            </div>
          </section>
        </div>
      </MotionProvider>
    </PageShell>
  );
}
