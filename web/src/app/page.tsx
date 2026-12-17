import Link from "next/link";
import type { ReactNode } from "react";

import { Cite } from "@/components/cite";
import { PageShell } from "@/components/chrome/site-chrome";
import { FruitNerfAttribution } from "@/components/attribution";
import { CinemaHero } from "@/components/landing/cinema-hero";
import { ProofStage } from "@/components/landing/proof-stage";
import { MotionProvider } from "@/components/motion/motion-provider";
import { RepoLink } from "@/components/repo-link";
import { PhotoCrop } from "@/components/result-view/photo-crop";
import { CapturePlan, ContactSheet, sheetSubject, TriangulateSketch } from "@/components/landing/sheet";
import { loadStageData } from "@/lib/hero/stage";
import { objectLabel } from "@/lib/result-view/model";
import { repoPublic } from "@/lib/site";

const WORKBENCH = "/demo/fruitnerf-tree-01";

/** The three ways to run CountOnce, each with its first command (docs/SELF_HOSTING.md has all three).
 * `repo` cards link into the repository, which renders "Code available on request" while it is private. */
const STACK = [
  {
    key: "api",
    index: "01",
    title: "REST API & MCP",
    body: "Send a few photos of one scene, get one count back with its range and warnings. The same service is an MCP tool, so assistants such as Claude Desktop can count instead of guessing.",
    code: "POST /v1/jobs  ·  countonce-mcp",
    href: "/developers",
    repo: null,
    cta: "API and MCP quick start",
  },
  {
    key: "cli",
    index: "02",
    title: "Local Python CLI",
    body: "Run the whole pipeline on your own photos or a short video, with annotated views and a result.json you can inspect.",
    code: 'countonce run --images photos/ --prompt "apple"',
    href: null,
    repo: "#reproduce",
    cta: "Install and run",
  },
  {
    key: "selfhost",
    index: "03",
    title: "Self-hosted Docker or serverless GPU",
    body: "Run the site, API and GPU worker on any Linux GPU box with one command, or put the worker on a scale-to-zero serverless GPU that costs nothing while idle.",
    code: "docker compose -f deploy/docker-compose.selfhost.yml up -d",
    href: null,
    repo: "docs/SELF_HOSTING.md",
    cta: "Self-hosting guide",
  },
] as const;

/** Section opener: wide display headline and an optional lede. */
function Opener({ id, index, title, children }: { id: string; index: string; title: string; children?: ReactNode }) {
  return (
    <header className="max-w-3xl">
      <p className="section-index">{index}</p>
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

  const subject = sheetSubject(stage);
  const proof = subject?.proof;
  const refusal = subject?.refusal;
  const camOf = (v: number) => stage.cameras.find((c) => c.view === v);
  const photoOf = (v: number) => (stage.photoBase ? `${stage.photoBase}/${stage.frames[v]}.webp` : `${stage.base}/thumbs/${stage.frames[v]}.jpg`);
  const errorPx = proof?.meanErrorPx != null ? `${proof.meanErrorPx.toFixed(1)} px` : "";
  const refusedPx = refusal ? `${refusal.reprojectionPx.toFixed(0)} px` : null;


  return (
    <PageShell bleed>
      <MotionProvider>
        <CinemaHero stageHref="#proof-stage" />
        <Cite files="web/public/demo/fruitnerf-tree-01/result.json, web/public/demo/fruitnerf-tree-01/comparison.json" />

        <div className="mx-auto max-w-[80rem] px-5 sm:px-8">
          <section id="sheet" aria-labelledby="sheet-title" className="pb-24 pt-4 sm:pb-32">
            <Opener id="sheet-title" index="01 / Example run · FruitNeRF tree 1 (apples)" title="Circle each object once, across every photo.">
              Name whatever you want counted, from apples on a tree to boxes on a shelf, and CountOnce works out which sightings
              across your photos are the same object, so each one is counted once. For example, on FruitNeRF tree 1 the tree
              was shot from {stage.counts.photos} positions, so most apples turn up in several frames. Add up the per-photo counts
              and you get {stage.counts.sum}. CountOnce counts {stage.counts.unique}; a person counted {stage.counts.hand ?? "n/a"} by
              hand.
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

        <ProofStage data={stage} workbenchHref={WORKBENCH} />
        <div className="mx-auto max-w-[80rem] px-5 sm:px-8">
          <FruitNerfAttribution className="mt-3" />
        </div>

        <div className="mx-auto max-w-[80rem] px-5 sm:px-8">
          <section id="architecture" aria-labelledby="architecture-title" className="scroll-mt-24 pt-24 sm:pt-32">
            <Opener id="architecture-title" index="02 / The method" title="Three steps, every one checkable">
              No depth sensor and no markers. Ordinary photos go in; one count comes out, with the geometry behind every merge.
            </Opener>
            <ol className="method mt-12" data-testid="architecture">
              <li className="method-step">
                <span className="method-num block" aria-hidden>01 / 03</span>
                <div className="method-art p-3">
                  <CapturePlan stage={stage} />
                </div>
                <h3 className="subhead">Name it, then take a handful of photos</h3>
                <p>
                  Type what to count, or draw a box around one example, then walk around and shoot from different sides. Above: the{" "}
                  {stage.counts.photos} positions the example tree was shot from, around its {stage.counts.unique} counted apples.
                  Three to ten photos is the range we have measured.
                </p>
              </li>
              <li className="method-step">
                <span className="method-num block" aria-hidden>02 / 03</span>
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
                <span className="method-num block" aria-hidden>03 / 03</span>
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
                <h3 className="subhead">Review it, keep what counts</h3>
                <p>
                  Every merge keeps the pixels it came from and how closely its sightlines met; every refusal keeps its reason. On
                  your own run you go through the detections, mark any that is not one, tap in any it missed, and keep the count you
                  agree with. Open any object from the example run in the workbench and check it yourself.
                </p>
              </li>
            </ol>
          </section>

          <section id="use-it" aria-labelledby="use-it-title" className="scroll-mt-16 pt-24 sm:pt-32" data-testid="stack">
            <Opener id="use-it-title" index="03 / Use it" title="Bring CountOnce to your stack">
              The same pipeline that produced the run above is {repoPublic() ? "open source" : "available on request"}. Call it as a
              service, run it on your own machine, or host the whole thing yourself.
            </Opener>

            <div className="stack-run mt-12" data-testid="verified-run">
              <p className="section-index !mb-0">Verified example run · FruitNeRF tree 1 (apples)</p>
              <p className="stack-run-line tabular">
                {stage.counts.photos} photos <span aria-hidden>·</span> {stage.counts.sightings} sightings{" "}
                <span aria-hidden>→</span> {stage.counts.unique} unique
              </p>
              <p className="caption">Every merge behind that number is open in the 3D workbench, down to the pixels.</p>
              <Cite files="web/public/demo/fruitnerf-tree-01/result.json" />
            </div>

            <ul className="stack-grid mt-10">
              {STACK.map((w) => (
                <li key={w.title} className="stack-card" data-testid={`stack-${w.key}`}>
                  <p className="method-num">{w.index}</p>
                  <h3 className="subhead">{w.title}</h3>
                  <p className="text-ink-2">{w.body}</p>
                  <pre className="stack-code">
                    <code>{w.code}</code>
                  </pre>
                  {w.href ? (
                    <Link href={w.href} className="stack-link">
                      {w.cta} <span aria-hidden>→</span>
                    </Link>
                  ) : (
                    <RepoLink path={w.repo ?? ""} className="stack-link">
                      {w.cta} <span aria-hidden>→</span>
                    </RepoLink>
                  )}
                </li>
              ))}
            </ul>

            <div className="mt-10 flex flex-wrap gap-3">
              <Link href="/developers" className="btn btn-primary">
                For Developers
              </Link>
              <Link href="/research" className="btn btn-secondary">
                Read the research
              </Link>
            </div>
          </section>

        </div>
      </MotionProvider>
    </PageShell>
  );
}
