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

/** Section opener: mono eyebrow, display headline, optional lede. */
function Opener({ id, eyebrow, title, children }: { id: string; eyebrow: string; title: string; children?: ReactNode }) {
  return (
    <header className="max-w-3xl">
      <p className="eyebrow">{eyebrow}</p>
      <h2 id={id} className="display-lg mt-4">
        {title}
      </h2>
      {children && <p className="mt-5 max-w-2xl text-base leading-relaxed text-muted-foreground sm:text-lg">{children}</p>}
    </header>
  );
}

/** 02: two cameras, the epipolar line one sighting draws in the other photo, and the rays meeting. */
function EpipolarArt({ errorPx }: { errorPx: string }) {
  return (
    <svg viewBox="0 0 320 150" aria-hidden className="h-auto w-full">
      <defs>
        <linearGradient id="ray-a" x1="0" x2="1">
          <stop offset="0" stopColor="var(--emerald)" stopOpacity="0.15" />
          <stop offset="1" stopColor="var(--emerald)" stopOpacity="0.95" />
        </linearGradient>
        <radialGradient id="hit">
          <stop offset="0" stopColor="var(--emerald)" stopOpacity="0.55" />
          <stop offset="1" stopColor="var(--emerald)" stopOpacity="0" />
        </radialGradient>
      </defs>
      {/* Image planes. */}
      <path d="M28 52 L86 34 L86 104 L28 122 Z" fill="rgb(142 174 255 / 0.06)" stroke="var(--hairline-strong)" />
      <path d="M234 34 L292 52 L292 122 L234 104 Z" fill="rgb(142 174 255 / 0.06)" stroke="var(--hairline-strong)" />
      {/* Epipolar line in the right photo. */}
      <line x1="238" y1="58" x2="288" y2="98" stroke="var(--optic)" strokeOpacity="0.7" strokeDasharray="3 3" />
      <circle cx="263" cy="78" r="4.5" fill="none" stroke="var(--emerald)" strokeWidth="1.5" />
      <circle cx="57" cy="74" r="4.5" fill="none" stroke="var(--emerald)" strokeWidth="1.5" />
      {/* Rays through each sighting, meeting at the object. */}
      <line x1="8" y1="88" x2="160" y2="40" stroke="url(#ray-a)" strokeWidth="1.5" />
      <line x1="312" y1="88" x2="160" y2="40" stroke="var(--emerald)" strokeOpacity="0.8" strokeWidth="1.5" />
      <circle cx="160" cy="40" r="20" fill="url(#hit)" />
      <circle cx="160" cy="40" r="5" fill="var(--emerald)" />
      {/* A refused candidate: its ray misses. */}
      <line x1="312" y1="88" x2="190" y2="16" stroke="var(--coral)" strokeOpacity="0.85" strokeWidth="1.2" strokeDasharray="4 3" />
      <circle cx="190" cy="16" r="3.5" fill="none" stroke="var(--coral)" strokeWidth="1.3" />
      <text x="160" y="76" textAnchor="middle" fontSize="11" fill="var(--emerald)" className="tabular">
        {errorPx}
      </text>
      <text x="57" y="140" textAnchor="middle" fontSize="10" fill="var(--ink-2)" className="tabular">
        photo A
      </text>
      <text x="263" y="140" textAnchor="middle" fontSize="10" fill="var(--ink-2)" className="tabular">
        photo B
      </text>
    </svg>
  );
}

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

  // The architecture strip's examples are the stage's own curated picks.
  const pick = stage.picks.find((p) => p.kind === "merged") ?? stage.picks[0];
  const proof = pick ? stage.proofs[pick.id] : undefined;
  const refusedPick = stage.picks.find((p) => p.kind === "refused");
  const refusedProof = refusedPick ? stage.proofs[refusedPick.id] : undefined;
  const camOf = (v: number) => stage.cameras.find((c) => c.view === v);
  const photoOf = (v: number) => (stage.photoBase ? `${stage.photoBase}/${stage.frames[v]}.webp` : `${stage.base}/thumbs/${stage.frames[v]}.jpg`);
  const errorPx = proof?.meanErrorPx != null ? `${proof.meanErrorPx.toFixed(1)} px` : "";

  const kpis = [
    { value: pct(at(String(bestK)).co_v4_vggt!), label: `CountOnce v4 error at k=${bestK}, its best`, tone: "text-ink", src: "results/pivot_a_v4/finding.json" },
    { value: pct(at(String(lastK)).co_v4_vggt!), label: `at k=${lastK}: more photos, worse again`, tone: "text-coral", src: "results/pivot_a_v4/finding.json" },
    synth("countonce-v4") !== undefined && synth("baseline-max") !== undefined
      ? {
          value: `${synth("countonce-v4")!.toFixed(1)}%`,
          label: `v4 on the matched ${nSynth} Synth scenes, against ${synth("baseline-max")!.toFixed(1)}% for the biggest single photo (${synth("countonce-v4-knowncam")?.toFixed(1)}% with true cameras)`,
          tone: "text-ink",
          src: "bench/sparsecount/submissions/synth_only_pooled.csv",
        }
      : null,
  ].filter(Boolean) as { value: string; label: string; tone: string; src: string }[];

  return (
    <PageShell bleed>
      <MotionProvider>
        <CinemaHero facts={{ photos: stage.counts.photos, sightings: stage.counts.sightings, unique: stage.counts.unique, sum: stage.counts.sum, hand: stage.counts.hand }} workbenchHref={WORKBENCH} stageHref="#proof-stage" />
        <Cite files="web/public/demo/fruitnerf-tree-01/result.json, web/public/demo/fruitnerf-tree-01/comparison.json" />

        <div className="relative z-[1] mx-auto max-w-[88rem] px-3 pt-2 sm:px-5">
          <ProofStage data={stage} workbenchHref={WORKBENCH} />
          <FruitNerfAttribution className="mt-3 px-2" />
        </div>

        <div className="mx-auto max-w-[76rem] px-5 sm:px-6">
          <section id="architecture" aria-labelledby="architecture-title" className="reveal scroll-mt-24 pt-24 sm:pt-32">
            <Opener id="architecture-title" eyebrow="Method" title="Three steps, every one checkable">
              No depth sensor, no markers. Ordinary photos go in; one count comes out with the geometry that justifies it.
            </Opener>
            <ol className="arch-strip mt-12" data-testid="architecture">
              <li className="arch-step">
                <div className="arch-art">
                  <div className="arch-fan" aria-hidden>
                    {stage.frames.slice(0, 7).map((f, i) => (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img key={f} src={`${stage.base}/thumbs/${f}.jpg`} alt="" width={160} height={107} loading="lazy" decoding="async" style={{ ["--i" as string]: i - 3 }} />
                    ))}
                  </div>
                </div>
                <div className="arch-body">
                  <p className="tabular text-xs text-optic">01</p>
                  <h3>Multi-view capture</h3>
                  <p>
                    Walk around and take a handful of phone photos. The demo tree uses <span className="tabular">{stage.counts.photos}</span>; three to
                    ten is the range we have measured.
                  </p>
                </div>
              </li>
              <li className="arch-step">
                <div className="arch-art">
                  <EpipolarArt errorPx={errorPx} />
                </div>
                <div className="arch-body">
                  <p className="tabular text-xs text-optic">02</p>
                  <h3>3D epipolar triangulation</h3>
                  <p>
                    Cameras are recovered from the photos. Sightings are paired along epipolar lines and triangulated; a match that reprojects
                    more than a few pixels off is refused.
                  </p>
                </div>
              </li>
              <li className="arch-step">
                <div className="arch-art !items-stretch !p-4 sm:!p-5">
                  {proof && pick && (
                    <div className="arch-proof">
                      <div className="flex items-center justify-between text-[0.6875rem]">
                        <span className="tabular text-ink">Object {objectLabel(proof.id)}</span>
                        <span className="rounded-full border border-emerald/40 bg-emerald/10 px-2 py-px text-emerald">counted once</span>
                      </div>
                      <div className="mx-auto mt-2.5 grid max-w-[15rem] grid-cols-3 gap-1.5">
                        {proof.observations.map((o) => {
                          const cam = camOf(o.view);
                          const uv = stage.uv[o.det];
                          return cam && uv ? (
                            <figure key={o.det}>
                              <PhotoCrop src={photoOf(o.view)} uv={uv} width={cam.width} height={cam.height} tone="kept" className="rounded-md" />
                              <figcaption className="tabular mt-1 text-[0.625rem] text-emerald">P{String(o.view + 1).padStart(2, "0")} · {o.errorPx?.toFixed(1)} px</figcaption>
                            </figure>
                          ) : null;
                        })}
                        {proof.refusals.slice(0, 1).map((r) => {
                          const cam = camOf(r.otherView);
                          const uv = stage.uv[r.other];
                          return cam && uv ? (
                            <figure key={r.other}>
                              <PhotoCrop src={photoOf(r.otherView)} uv={uv} width={cam.width} height={cam.height} tone="refused" className="rounded-md" />
                              <figcaption className="tabular mt-1 text-[0.625rem] text-coral">P{String(r.otherView + 1).padStart(2, "0")} · refused</figcaption>
                            </figure>
                          ) : null;
                        })}
                      </div>
                    </div>
                  )}
                </div>
                <div className="arch-body">
                  <p className="tabular text-xs text-optic">03</p>
                  <h3>Verifiable merge proof</h3>
                  <p>
                    Every merge keeps its pixels and its reprojection error, and every refusal its reason
                    {refusedProof?.refusals[0] && (
                      <>
                        {" "}
                        (the closest refused match on the demo tree missed by{" "}
                        <span className="tabular">{refusedProof.refusals[0].reprojectionPx.toFixed(1)} px</span>)
                      </>
                    )}
                    .
                  </p>
                </div>
              </li>
            </ol>
            <p className="mt-5 flex items-start gap-2.5 text-sm text-muted-foreground" data-testid="roadmap-note">
              <span aria-hidden className="mt-[0.45rem] size-1.5 shrink-0 rounded-full border border-ink-2" />
              <span>
                Roadmap: real photos are measured on fruit trees only. Shelves, boxes and row crops are planned next and not yet measured;
                six non-fruit domains are measured in simulation only (below).
              </span>
            </p>
          </section>
        </div>

        <section id="benchmark" aria-labelledby="benchmark-title" className="bench-band reveal mt-24 scroll-mt-16 sm:mt-32">
          <div className="mx-auto max-w-[76rem] px-5 py-20 sm:px-6 sm:py-24">
            <Opener id="benchmark-title" eyebrow="Benchmark & failure autopsy" title="What we have measured, failures included">
              Leave-one-scene-out on {pivotA.n_scenes} FruitNeRF scenes ({pivotA.n_synthetic} synthetic, {pivotA.n_real} real), plus a matched{" "}
              {nSynth ?? "n/a"}-scene synthetic set. v4 is at its best at k={bestK} and gets worse again with more photos.
            </Opener>
            <Cite files="results/pivot_a_v4/finding.json" />

            <div className="mt-12 grid gap-4 lg:grid-cols-[minmax(0,1fr)_20rem]">
              <figure className="bench-card p-5 sm:p-7" data-testid="by-k-chart">
                <figcaption className="flex flex-wrap items-baseline justify-between gap-2">
                  <span className="text-lg font-semibold tracking-[-0.02em]">Count error against number of photos</span>
                  <span className="tabular text-xs text-ink-2">
                    Pivot A v4 · {pivotA.n_scenes} FruitNeRF scenes · leave-one-scene-out
                  </span>
                </figcaption>
                <div className="mt-5">
                  <KChart
                    {...chart}
                    note={`Verified finding: ${pivotA.finding.split(". ")[0]}. Lower is better.`}
                  />
                </div>
              </figure>

              <dl className="grid gap-4 sm:grid-cols-2 lg:grid-cols-1" data-testid="bench-kpis">
                {kpis.map((k) => (
                  <div key={k.label} className="bench-card flex flex-col p-5">
                    <dd className={`tabular text-[2.5rem] font-medium leading-none tracking-[-0.05em] ${k.tone}`}>{k.value}</dd>
                    <dt className="mt-2.5 text-sm leading-snug text-muted-foreground">{k.label}</dt>
                    <Cite files={k.src} />
                  </div>
                ))}
                <div className="bench-card flex flex-col p-5" data-testid="gate-ga">
                  <dd className="flex items-center gap-2.5">
                    <span className="rounded-full border border-coral/50 bg-coral/10 px-2.5 py-0.5 text-sm font-medium text-coral">Not met</span>
                    <span className="tabular text-xs text-ink-2">engine gate G-A</span>
                  </dd>
                  <dt className="mt-2.5 text-sm leading-snug text-muted-foreground">
                    Our own bar: no worse at k=20 than at k=10, and better than Sum and Max from k=5 on.
                  </dt>
                </div>
              </dl>
            </div>

            <LimitsBox variant="accordion" className="mt-12" />
            <div className="mt-8 flex flex-wrap gap-3">
              <Link href="/benchmark" className="btn btn-secondary btn-sm">
                Full benchmark
              </Link>
              <Link href="/research" className="btn btn-secondary btn-sm">
                Read the research
              </Link>
            </div>
          </div>
        </section>

        <div className="mx-auto max-w-[76rem] px-5 sm:px-6">
          <section aria-label="Who it is for" className="reveal py-20 sm:py-28">
            <div className="grid gap-10 md:grid-cols-3 md:gap-8">
              {AUDIENCES.map((a) => (
                <div key={a.id} id={a.id} className="border-t border-border pt-6">
                  <h2 className="text-2xl font-semibold tracking-[-0.03em]">{a.title}</h2>
                  <p className="mt-3 leading-relaxed text-muted-foreground">{a.body}</p>
                  {a.href === "/new" && !countingAvailable() && (
                    <p className="mt-2 text-sm text-muted-foreground">Uploads are not switched on for this site yet.</p>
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
