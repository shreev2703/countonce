import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";

import { FruitNerfAttribution } from "@/components/attribution";
import { DarkIntro, PageShell } from "@/components/chrome/site-chrome";
import { Cite } from "@/components/cite";
import { RepoLink } from "@/components/repo-link";
import { CODE_ON_REQUEST, LINKEDIN_URL, PROFILE_URL, repoLink, repoPublic } from "@/lib/site";

export const metadata: Metadata = {
  title: "About & Works Cited · CountOnce",
  description:
    "Who built CountOnce, how it was made, the works and licences it depends on, and how to get help or report a problem.",
};

const SECTIONS = [
  ["author", "Who built this"],
  ["how-it-was-built", "How it was made"],
  ["works-cited", "Works cited & licences"],
  ["support", "Support & contact"],
] as const;

function Section({ id, index, title, children }: { id: string; index: string; title: string; children: ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="row scroll-mt-24">
      <header>
        <p className="section-index">{index}</p>
        <h2 id={`${id}-title`} className="display-lg">
          {title}
        </h2>
      </header>
      <div className="grid gap-5 text-[0.9375rem] leading-relaxed text-ink-2">{children}</div>
    </section>
  );
}

function Ext({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noopener noreferrer" className="font-medium text-ink underline underline-offset-4">
      {children}
    </a>
  );
}

/** One step of the build story: what was tried, and what the evidence said. */
function Step({ tag, title, children }: { tag: string; title: string; children: ReactNode }) {
  return (
    <li className="grid gap-1.5 border-t border-hairline pt-4 first:border-t-0 first:pt-0">
      <p className="font-mono text-[0.6875rem] uppercase tracking-[0.14em] text-ink-2">{tag}</p>
      <h3 className="text-base font-semibold text-ink">{title}</h3>
      <p>{children}</p>
    </li>
  );
}

/** A file in the CountOnce repository named in a sentence; plain text while the repository is private. */
function RepoFile({ path, children }: { path: string; children: ReactNode }) {
  return (
    <RepoLink path={path} inline external className="font-medium text-ink underline underline-offset-4">
      {children}
    </RepoLink>
  );
}

/** A reference: authors, title, venue and identifier, then the licence note that matters here. */
function Ref({
  authors,
  title,
  where,
  href,
  licence,
  children,
}: {
  authors: string;
  title: string;
  where: string;
  /** Omitted: the work has no public link yet (the CountOnce repository while it is private). */
  href?: string;
  licence: ReactNode;
  children?: ReactNode;
}) {
  return (
    <li className="grid gap-1 border-t border-hairline pt-4 first:border-t-0 first:pt-0">
      <p className="text-ink">
        {authors}. <cite className="italic">{title}</cite>. {where}.{" "}
        {href ? (
          <a href={href} target="_blank" rel="noopener noreferrer" className="break-all underline underline-offset-4">
            {href.replace(/^https:\/\//, "")}
          </a>
        ) : (
          <span data-repo-private="link">{CODE_ON_REQUEST}.</span>
        )}
      </p>
      <p className="text-sm">
        <span className="font-medium text-ink">Licence:</span> {licence}
      </p>
      {children && <p className="text-sm">{children}</p>}
    </li>
  );
}

export default function About() {
  return (
    <PageShell bleed>
      <DarkIntro eyebrow="About & Works Cited" title="One researcher, every number checkable.">
        CountOnce is an open research project that counts objects from a few photos by placing every sighting in one 3D
        scene, so an object seen in several photos is counted once. It is a prototype, not a product.
      </DarkIntro>

      <div className="mx-auto max-w-[80rem] px-5 sm:px-8">
        <nav aria-label="On this page" className="flex flex-wrap gap-x-6 gap-y-2 border-b border-hairline pb-5">
          {SECTIONS.map(([id, label], i) => (
            <a key={id} href={`#${id}`} className="site-footer-link">
              <span className="tabular mr-1.5">0{i + 1}</span>
              {label}
            </a>
          ))}
        </nav>

        <div className="rows">
          <Section id="author" index="01 / Author" title="Who built this">
            <p>
              CountOnce is designed, built and evaluated by{" "}
              <strong className="font-semibold text-ink">Shreevatson Babu Sreegeetha</strong>, a Computer Science student at
              Cal Poly San Luis Obispo. The pipeline, the benchmark, the evaluation protocol and this site are all in one
              repository{repoPublic() ? "" : ", shared on request for now"}.
            </p>
            <ul className="flex flex-wrap gap-x-6 gap-y-2">
              <li>
                <RepoLink external className="font-medium text-ink underline underline-offset-4">
                  GitHub repository
                </RepoLink>
              </li>
              <li>
                <Ext href={PROFILE_URL}>GitHub profile</Ext>
              </li>
              <li>
                <Ext href={LINKEDIN_URL}>LinkedIn</Ext>
              </li>
              <li>
                <Ext href="https://github.com/shreev2703/vggtProject">Earlier work: VGGT against COLMAP on sparse views</Ext>
              </li>
            </ul>
            {repoPublic() ? (
              <p>
                To get in touch, send a message on LinkedIn. For bugs, wrong numbers or questions about the method, open a
                GitHub issue (see{" "}
                <a href="#support" className="underline underline-offset-4">
                  Support
                </a>{" "}
                below), so the answer is public for the next person.
              </p>
            ) : (
              <p>To get in touch, about a bug, a wrong number or the method, send a message on LinkedIn.</p>
            )}
          </Section>

          <Section id="how-it-was-built" index="02 / Method history" title="How CountOnce was made">
            <p>
              Each version was kept or dropped on evidence written down before it ran, and the losses stay in the record.
              The full tables are on{" "}
              <Link href="/research" className="underline underline-offset-4">
                Research
              </Link>{" "}
              and in <RepoFile path="docs/REPORT.md">docs/REPORT.md</RepoFile>.
            </p>
            <ol className="grid gap-4">
              <Step tag="v2 · the default" title="Lift every detection into 3D, then merge neighbours">
                VGGT recovers cameras and depth from the photos; each detection is lifted to a 3D point and nearby points
                are merged. It is still the pipeline&rsquo;s default and what the demo scenes use. Adding photos made it
                worse past ten, and a diagnosis traced that to depth: VGGT&rsquo;s cameras were good enough, its
                single-photo depth was not.
              </Step>
              <Step tag="v4 · triangulated association" title="Trust the cameras, not the depth">
                Pairs of photos are matched by epipolar geometry from VGGT&rsquo;s cameras plus DINOv2 appearance
                similarity, assigned with the Hungarian algorithm, joined into tracks with union-find and triangulated.
                Detections seen only once fall back to depth and are flagged. It beat the best single-photo count at 3, 5
                and 10 photos on the FruitNeRF sweep but not at 20, so the &ldquo;engine works&rdquo; gate is still not
                met.
              </Step>
              <Step tag="v5 · leave-one-scene-out audit" title="A pre-registered fix that failed its own test">
                v5 tuned v4 with each scene held out in turn and success criteria fixed in advance. It missed the first
                criterion (the apple tree still over-counts at 20 photos), so it was not adopted, and the negative result
                is reported as one.
              </Step>
              <Step tag="G7 · where the error comes from" title="Detection is the larger error source">
                Swapping in perfect inputs on the synthetic validation split showed which stage costs most: with perfect
                detections v4&rsquo;s error falls by about two thirds, with near-perfect geometry by about a fifth.
                <Cite files="results/failure_sources_sparsecount.json (v4 MAE 33.1 full, 11.3 with oracle detections; perturbed-oracle geometry removes 22%)" />
              </Step>
              <Step tag="v6 · closed-loop association" title="Better with perfect boxes, rejected on real detections">
                v6 adds pose refinement and noise-aware gating. It failed its pre-registered test on real detections (the
                apple tree still over-counts at 20 photos) and costs about four times v4&rsquo;s runtime, so it was not
                adopted.
                <Cite files="results/pivot_a_v6_full/finding.json, results/pivot_a_v6_full/cost.csv" />
              </Step>
              <Step tag="Q3 · detector comparison" title="CountGD++ beats GroundingDINO and SAM 3">
                On identical frames CountGD++ passed all three registered criteria, raising detection F1 from 0.32 to 0.55 on the
                synthetic validation scenes and lowering real-tree error; SAM 3 found too few objects at eight times the
                cost.
                <Cite files="results/detector_comparison/finding.json, results/detector_comparison/synthetic_summary.csv" />
              </Step>
              <Step tag="Q4 · oracle check" title="Merging still needs work">
                With ground-truth boxes on the same reconstructions, v4&rsquo;s error at 5 photos drops by 81%, but it
                still rises as photos are added. Detection is the larger share today; the 20-photo problem is merging.
                <Cite files="results/oracle/finding.json" />
              </Step>
              <Step tag="Q5 · final rerun" title="The engine gate is still not met">
                v4 with CountGD++ and a leave-one-scene-out threshold improved at 3, 5 and 10 photos but is worse at 20
                than at 10, and does not beat Sum at 5 photos or Max at 20. Mask-based lifting (Q6) and v7 singleton
                pruning (Q9) failed their own rules. MapAnything metric reconstruction is CPU-tested and not yet scored.
                <Cite files="results/pivot_a_q5/finding.json, results/mask_lift/finding.json, results/pivot_a_v7/finding.json" />
              </Step>
              <Step tag="The proof workbench" title="Every merge can be audited">
                Each demo ships the 3D scene, where every photo was taken, the sightlines behind every merge and the
                matches that were refused, so any single count can be checked instead of trusted.{" "}
                <Link href="/demo/fruitnerf-tree-01" className="underline underline-offset-4">
                  Open the workbench
                </Link>
                .
              </Step>
            </ol>
          </Section>

          <Section id="works-cited" index="03 / References" title="Works cited & licences">
            <p>
              CountOnce builds on the work below. Licences are as recorded in{" "}
              <RepoFile path="docs/MODEL_CARD.md">docs/MODEL_CARD.md</RepoFile>, which also lists the entries not yet
              verified. The CountOnce code is GPL-3.0-only; that does not change any model&rsquo;s licence.
            </p>
            <p className="rounded-[6px] border border-hairline-strong bg-surface-1 p-4 text-ink" data-testid="noncommercial-note">
              <strong className="font-semibold">Non-commercial:</strong> the default VGGT-1B weights are released under CC
              BY-NC 4.0, so this demo and its results are for research and non-commercial use only.
            </p>
            <ol className="grid gap-4">
              <Ref
                authors="Lukas Meyer, Andreas Gilson, Ute Schmid and Marc Stamminger"
                title="FruitNeRF: A Unified Neural Radiance Field based Fruit Counting Framework"
                where="arXiv:2408.06190, 2024"
                href="https://arxiv.org/abs/2408.06190"
                licence="dataset CC BY 4.0 (Zenodo, doi:10.5281/zenodo.10869455)."
              >
                The real-tree demo photographs and hand counts come from the FruitNeRF dataset. The counts shown next to
                them are CountOnce results, not the authors&rsquo; own.
              </Ref>
              <Ref
                authors="Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht and David Novotny"
                title="VGGT: Visual Geometry Grounded Transformer"
                where="CVPR 2025, arXiv:2503.11651"
                href="https://arxiv.org/abs/2503.11651"
                licence={
                  <>
                    weights <code>facebook/VGGT-1B</code> are CC BY-NC 4.0:{" "}
                    <strong className="font-semibold text-ink">non-commercial research use only</strong>.
                  </>
                }
              >
                The default backbone for cameras and depth.
              </Ref>
              <Ref
                authors="Maxime Oquab, Timothée Darcet, Théo Moutakanni et al."
                title="DINOv2: Learning Robust Visual Features without Supervision"
                where="Transactions on Machine Learning Research, 2024, arXiv:2304.07193"
                href="https://arxiv.org/abs/2304.07193"
                licence="code Apache-2.0; weights stated Apache-2.0 upstream, not verified here."
              >
                Appearance features for matching sightings across photos in v4.
              </Ref>
              <Ref
                authors="Niki Amini-Naieni and Andrew Zisserman"
                title="CountGD++: Generalized Prompting for Open-World Counting"
                where="arXiv:2512.23351, 2025"
                href="https://arxiv.org/abs/2512.23351"
                licence={
                  <>
                    model <code>nikigoli/CountGDPlusPlus</code> MIT.
                  </>
                }
              >
                The detector of the evaluated stack: it won the pre-registered detector comparison (Q3).
              </Ref>
              <Ref
                authors="Nicolas Carion, Laura Gustafson, Yuan-Ting Hu et al."
                title="SAM 3: Segment Anything with Concepts"
                where="arXiv:2511.16719, 2025"
                href="https://arxiv.org/abs/2511.16719"
                licence={
                  <>
                    weights <code>facebook/sam3</code> under Meta&rsquo;s SAM License (gated; terms in{" "}
                    <RepoFile path="docs/MODEL_CARD.md">docs/MODEL_CARD.md</RepoFile>).
                  </>
                }
              >
                Compared as a detector (Q3), used for mask-based lifting (Q6) and run as a video-tracking baseline (Q7). Off by
                default.
              </Ref>
              <Ref
                authors="Nikhil Keetha, Norman Müller, Johannes Schönberger et al."
                title="MapAnything: Universal Feed-Forward Metric 3D Reconstruction"
                where="arXiv:2509.13414, 2025"
                href="https://arxiv.org/abs/2509.13414"
                licence={
                  <>
                    code Apache-2.0; weights <code>facebook/map-anything-apache</code> Apache-2.0 (the CC BY-NC{" "}
                    <code>facebook/map-anything</code> weights are not used).
                  </>
                }
              >
                A candidate metric reconstruction backbone in the v6 ablations; CPU-tested, no result yet.
              </Ref>
              <Ref
                authors="Shreevatson Babu Sreegeetha"
                title="SparseCount: a benchmark for counting from a few views"
                where="CountOnce repository, bench/sparsecount"
                href={repoPublic() ? repoLink("bench/sparsecount/") : undefined}
                licence="Apache-2.0 for its own synthetic scenes and code. Its real scenes are FruitNeRF and keep the CC BY 4.0 credit above."
              >
                SparseCount-Synth is procedural: it measures association and counting logic, not real-world accuracy (
                <RepoFile path="docs/SPARSECOUNT_DATASHEET.md">datasheet</RepoFile>).
              </Ref>
            </ol>
            <p className="text-sm">
              Also used: GroundingDINO for text-prompted detection (Apache-2.0). To cite CountOnce itself, use{" "}
              <RepoFile path="CITATION.cff">CITATION.cff</RepoFile>.
            </p>
            <FruitNerfAttribution />
          </Section>

          <Section id="support" index="04 / Help" title="Support & contact">
            <ul className="grid gap-3">
              <li>
                <span className="font-medium text-ink">Found a bug or a wrong number?</span>{" "}
                {repoPublic() ? <Ext href={repoLink("issues/new")}>Open a GitHub issue</Ext> : <>Send a message on <Ext href={LINKEDIN_URL}>LinkedIn</Ext></>}{" "}
                with the page, what you expected and what you saw. Every number on this site traces to a committed file, so a
                report that names the figure is quick to check.
              </li>
              <li>
                <span className="font-medium text-ink">A question about the method or the results?</span>{" "}
                {repoPublic() ? (
                  <>
                    Search or ask in <Ext href={repoLink("issues")}>the issues</Ext>, or read{" "}
                    <Ext href={repoLink("docs/STATUS.md")}>docs/STATUS.md</Ext> for what has and has not been run.
                  </>
                ) : (
                  <>
                    Read <Link href="/research" className="underline underline-offset-4">Research</Link> for what has and has
                    not been run, or ask on <Ext href={LINKEDIN_URL}>LinkedIn</Ext>.
                  </>
                )}
              </li>
              <li>
                <span className="font-medium text-ink">Anything else, or to collaborate?</span> Send a message on{" "}
                <Ext href={LINKEDIN_URL}>LinkedIn</Ext>.
              </li>
              <li>
                <span className="font-medium text-ink">Your data:</span> what is stored and for how long is on{" "}
                <Link href="/privacy" className="underline underline-offset-4">
                  Privacy
                </Link>
                . To have a job removed, delete it from History, or {repoPublic() ? "ask in an issue" : "ask on LinkedIn"} without
                attaching any photos.
              </li>
              <li>
                <span className="font-medium text-ink">Is it up?</span> See{" "}
                <Link href="/status" className="underline underline-offset-4">
                  Status
                </Link>
                .
              </li>
            </ul>
          </Section>
        </div>
      </div>
    </PageShell>
  );
}
