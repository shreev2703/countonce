import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { Metadata } from "next";
import Link from "next/link";

import { Cite } from "@/components/cite";
import { DarkIntro, PageShell } from "@/components/chrome/site-chrome";
import { CapturePlan, sheetSubject, TriangulateSketch } from "@/components/landing/sheet";
import { ProofStage } from "@/components/landing/proof-stage";
import { MotionProvider } from "@/components/motion/motion-provider";
import { Walkthrough } from "@/components/explain/walkthrough";
import { listDemoScenes, type DemoCard } from "@/lib/demo-index";
import { loadStageData } from "@/lib/hero/stage";
import { parseResult } from "@/lib/schemas/result";

const WORKBENCH = "/demo/fruitnerf-tree-01";

export const metadata: Metadata = {
  title: "How it works · CountOnce",
  description: "Walk through detection, 3D lifting, merging and counting on a real run of the pipeline.",
};

export const dynamic = "force-static";

const fixed = (v: number) => v.toFixed(2);
const photo = (member: string) => Number(member.split(":")[0]) + 1;

function stagesFor(scene: DemoCard) {
  const dir = join(process.cwd(), "public", "demo", scene.id);
  const result = parseResult(JSON.parse(readFileSync(join(dir, "result.json"), "utf8")));
  const manifest = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8")) as { frames: string[] };
  const perPhoto = Object.entries(result.per_frame_counts).sort(([a], [b]) => Number(a) - Number(b));
  const summed = perPhoto.reduce((s, [, n]) => s + n, 0);
  const lifted = result.detections.filter((d) => d.xyz);
  const merged = result.match_evidence.find((e) => e.merged);

  return [
    {
      title: "Detect",
      content: (
        <>
          <p className="mt-2 text-muted-foreground">
            A detector looks for “{result.prompt}” in each photo on its own. It found {summed} boxes across{" "}
            {perPhoto.length} photos.
          </p>
          <ul className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-5">
            {manifest.frames.map((frame, n) => (
              <li key={frame}>
                <figure>
                  {/* eslint-disable-next-line @next/next/no-img-element -- tiny static thumbnail */}
                  <img src={`/demo/${scene.id}/thumbs/${frame}.jpg`} alt={`Photo ${n + 1} with detections drawn on it`} width={160} height={120} loading="lazy" decoding="async" className="w-full rounded-md border border-border" />
                  <figcaption className="text-sm text-muted-foreground">
                    Photo {n + 1}: {result.per_frame_counts[String(n)] ?? 0} found
                  </figcaption>
                </figure>
              </li>
            ))}
          </ul>
        </>
      ),
    },
    {
      title: "Lift to 3D",
      content: (
        <>
          <p className="mt-2 text-muted-foreground">
            The 3D reconstruction gives every photo a camera position and a depth, so each box becomes a point with a
            size in one shared scene. {lifted.length} of {result.detections.length} detections were placed. The first
            photo’s, in scene units:
          </p>
          <table className="tabular mt-3 w-full max-w-lg text-sm">
            <thead>
              <tr className="border-b border-border text-left">
                <th scope="col" className="py-1 pr-4">Detection</th>
                <th scope="col" className="py-1 pr-4">Position (x, y, z)</th>
                <th scope="col" className="py-1">Size</th>
              </tr>
            </thead>
            <tbody>
              {lifted
                .filter((d) => d.view === 0)
                .map((d, n) => (
                  <tr key={d.id} className="border-b border-border">
                    <td className="py-1 pr-4">Photo 1, box {n + 1}</td>
                    <td className="py-1 pr-4">{d.xyz?.map(fixed).join(", ")}</td>
                    <td className="py-1">{d.size == null ? "unknown" : fixed(d.size)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </>
      ),
    },
    {
      title: "Merge",
      content: (
        <>
          <p className="mt-2 text-muted-foreground">
            Detections that land on the same physical object are merged. Two boxes in one photo can never be the same
            object. Each line below is one object and the photos it was seen in.
          </p>
          <ul className="tabular mt-3 text-sm">
            {result.instances.map((inst, n) => (
              <li key={inst.id} className="border-b border-border py-1">
                Object {n + 1}: photos {inst.members.map(photo).join(", ")}
              </li>
            ))}
          </ul>
          {merged && (
            <p className="mt-3 text-sm text-muted-foreground">
              One recorded decision: a box in photo {photo(merged.det_a)} and a box in photo {photo(merged.det_b)} were
              merged. They were {fixed(merged.dist_3d_norm)} object sizes apart, with match probability{" "}
              {fixed(merged.match_prob)}.
            </p>
          )}
        </>
      ),
    },
    {
      title: "Count",
      content: (
        <>
          <p className="mt-2 text-muted-foreground">
            The count is the number of merged objects. Adding up the photos would have given {summed}.
          </p>
          <p className="tabular mt-3 text-4xl font-semibold">{result.count}</p>
          <p className="text-sm text-muted-foreground">
            {scene.gtCount === null ? "" : `True number: ${scene.gtCount}. `}
            Range from changing the settings: {result.interval.low} to {result.interval.high}. A wide range like this
            is a reason to check the result.
          </p>
          <p className="mt-4">
            <Link href={`/demo/${scene.id}`} className="underline underline-offset-4">
              Explore this scene in 3D
            </Link>
          </p>
        </>
      ),
    },
  ];
}

const chapterText = (photos: number) => [
  `01 Capture. ${photos} ordinary photos, taken along one arc around the tree. No depth sensor, no markers.`,
  "02 Detect. A detector finds apples in each photo on its own; summed, those boxes overcount.",
  "03 Triangulate. Each box becomes a line of sight from its camera. Where lines from different photos meet, that is one apple.",
  "04 Verify. A match whose sightlines miss by more than a few pixels is refused, and the refusal is kept with its reason.",
];

export default function HowItWorks() {
  const scene = listDemoScenes()[0];
  const stage = loadStageData();
  const subject = sheetSubject(stage);
  const proof = subject?.proof;
  const refusal = subject?.refusal;
  const errorPx = proof?.meanErrorPx != null ? `${proof.meanErrorPx.toFixed(1)} px` : "";
  const refusedPx = refusal ? `${refusal.reprojectionPx.toFixed(0)} px` : null;
  return (
    <PageShell bleed>
      <MotionProvider>
        <DarkIntro eyebrow="How it works" title="From a handful of photos to one honest count." className="dark-intro--flush">
          Step through the real run on FruitNeRF tree 1: {stage.counts.photos} photos, {stage.counts.sightings} raw sightings,{" "}
          {stage.counts.unique} apples counted once. Pick a chapter, or let the tour play.
        </DarkIntro>
        <ProofStage
          data={stage}
          workbenchHref={WORKBENCH}
          id="pipeline"
          chapterText={chapterText(stage.counts.photos)}
          heading={
            <h2 id="pipeline-title" className="sr-only">
              The pipeline, chapter by chapter
            </h2>
          }
        />
        <Cite files="web/public/demo/fruitnerf-tree-01/result.json" />

        <div className="bg-[var(--sheet)]">
          <div className="rows mx-auto max-w-[80rem] px-5 pt-16 sm:px-8">
            <section className="row" aria-labelledby="ring-title">
              <div>
                <p className="section-index">01 / Capture</p>
                <h2 id="ring-title" className="display-lg !text-[clamp(1.75rem,3.2vw,2.5rem)]">
                  Where the photos were taken
                </h2>
                <p className="lede mt-4">
                  Seen from above: the {stage.counts.photos} camera positions recovered from the photos themselves, each pointing at
                  the tree, around the {stage.counts.unique} apples that were counted. They do not close a full circle, which is
                  typical of a quick capture.
                </p>
              </div>
              <div className="row-art" data-testid="ring-map">
                <CapturePlan stage={stage} />
              </div>
            </section>
            <section className="row" aria-labelledby="epipolar-title">
              <div>
                <p className="section-index">03 / Triangulate</p>
                <h2 id="epipolar-title" className="display-lg !text-[clamp(1.75rem,3.2vw,2.5rem)]">
                  Two sightlines, one apple
                </h2>
                <p className="lede mt-4">
                  A box in one photo is a line of sight in 3D. Drawn into a second photo, that line becomes the epipolar line: the
                  same apple has to sit on it. Sightlines that meet within {errorPx || "a few pixels"} are merged
                  {refusedPx ? `; a candidate ${refusedPx} off the line is refused` : ""}.
                </p>
              </div>
              <div className="row-art aspect-[16/9]" data-testid="epipolar">
                <TriangulateSketch errorPx={errorPx} refusedPx={refusedPx} />
              </div>
            </section>
            {scene && (
              <section className="row" aria-labelledby="run-title">
                <div>
                  <p className="section-index">02–04 / The run, in numbers</p>
                  <h2 id="run-title" className="display-lg !text-[clamp(1.75rem,3.2vw,2.5rem)]">
                    Every stage, on one scene
                  </h2>
                  {scene.synthetic && (
                    <p className="caption mt-4">
                      This example is a synthetic test scene, run with a simple colour detector and known geometry. It shows what each
                      stage does, not how accurate CountOnce is on real photos. Real photos use GroundingDINO for detection and VGGT
                      for reconstruction.
                    </p>
                  )}
                </div>
                <div>
                  <Walkthrough stages={stagesFor(scene)} />
                </div>
              </section>
            )}
            <section className="row" aria-labelledby="cta-title">
              <div>
                <h2 id="cta-title" className="display-lg !text-[clamp(1.75rem,3.2vw,2.5rem)]">
                  Check any apple yourself
                </h2>
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <Link href={WORKBENCH} className="btn btn-primary">
                  Open the 3D workbench
                </Link>
                <Link href="/research" className="btn btn-secondary">
                  Read the research
                </Link>
              </div>
            </section>
          </div>
          <div className="h-24" />
        </div>
      </MotionProvider>
    </PageShell>
  );
}
