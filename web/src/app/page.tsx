import Link from "next/link";
import type { ReactNode } from "react";

import { Cite } from "@/components/cite";
import { PageShell } from "@/components/chrome/site-chrome";
import { FruitNerfAttribution } from "@/components/attribution";
import { CinemaHero } from "@/components/landing/cinema-hero";
import { HeroStill } from "@/components/landing/hero-still";
import { LimitsBox } from "@/components/research/limits-box";
import { MotionProvider } from "@/components/motion/motion-provider";
import { ByKChart } from "@/components/research/by-k-chart";
import { countingAvailable } from "@/lib/counting-available";
import { listDemoScenes } from "@/lib/demo-index";
import { loadHeroData, loadHeroPoints } from "@/lib/hero/data";
import { pivotA } from "@/lib/pivot-a";

const DOMAINS = [
  { title: "Boxes on shelves", status: "Not measured", body: "The method is not specific to fruit, but we have no committed result for it." },
  { title: "Plants in a row", status: "Not measured", body: "Same caveat: planned, not claimed." },
  { title: "Anything static you can walk around", status: "Requirement", body: "Photos from different sides, and objects that do not move between shots." },
];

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
      {children && <p className="mt-5 max-w-2xl text-lg leading-relaxed text-muted-foreground">{children}</p>}
    </header>
  );
}

/* Three small diagrams for the steps, drawn in the same hairline language as the workbench. */
function StepPhotos() {
  return (
    <svg viewBox="0 0 240 120" aria-hidden className="h-auto w-full">
      {[0, 1, 2, 3].map((i) => (
        <g key={i} transform={`translate(${28 + i * 46} ${22 + (i % 2) * 10}) rotate(${(i - 1.5) * 5})`}>
          <rect width="64" height="48" rx="5" fill="var(--surface-2)" stroke="var(--hairline-strong)" />
          <circle cx={20 + (i % 3) * 8} cy="22" r="5" fill="none" stroke="var(--optic)" strokeWidth="1.5" />
          <circle cx={40 - (i % 2) * 6} cy="30" r="5" fill="none" stroke="var(--optic)" strokeWidth="1.5" />
        </g>
      ))}
    </svg>
  );
}
function StepScene() {
  const cams = [
    [30, 96],
    [80, 108],
    [160, 108],
    [210, 96],
  ];
  return (
    <svg viewBox="0 0 240 120" aria-hidden className="h-auto w-full">
      {cams.map(([x, y]) => (
        <line key={x} x1={x} y1={y} x2="120" y2="40" stroke="var(--emerald)" strokeOpacity="0.55" strokeWidth="1" />
      ))}
      <line x1="210" y1="96" x2="150" y2="22" stroke="var(--coral)" strokeOpacity="0.8" strokeWidth="1" strokeDasharray="3 3" />
      {cams.map(([x, y]) => (
        <path key={x} d={`M${x! - 7} ${y! + 6}L${x} ${y! - 4}L${x! + 7} ${y! + 6}Z`} fill="var(--surface-2)" stroke="var(--hairline-strong)" />
      ))}
      <circle cx="120" cy="40" r="7" fill="var(--emerald)" />
      <circle cx="150" cy="22" r="4" fill="none" stroke="var(--coral)" strokeWidth="1.5" />
    </svg>
  );
}
function StepCount({ value }: { value: number }) {
  return (
    <svg viewBox="0 0 240 120" aria-hidden className="h-auto w-full">
      <text x="120" y="76" textAnchor="middle" fontSize="54" fontWeight="500" fill="var(--ink)" className="tabular">
        {value}
      </text>
      <line x1="64" x2="176" y1="94" y2="94" stroke="var(--hairline-strong)" />
      <line x1="84" x2="156" y1="94" y2="94" stroke="var(--optic)" strokeWidth="2" />
      <text x="120" y="112" textAnchor="middle" fontSize="11" fill="var(--ink-2)" className="tabular">
        range and reasons
      </text>
    </svg>
  );
}

const steps = (unique: number) => [
  { title: "Take a few photos", body: "Walk around the tree, shelf or field and take a handful of ordinary phone photos. No depth sensor, no markers. More is not always better yet.", art: <StepPhotos /> },
  { title: "Rebuild the scene", body: "Every detection is lifted into one shared 3D scene. Sightlines that meet are merged; the ones that do not are refused, with the pixel error recorded.", art: <StepScene /> },
  { title: "One number you can check", body: "You get a count, a range showing how much it depends on settings, and the reason behind every merge and every refusal.", art: <StepCount value={unique} /> },
];

export default function Home() {
  const scenes = listDemoScenes();
  // Prefer a real FruitNeRF tree for the demo link; fall back to any scene.
  const hero = scenes.find((s) => s.fruitnerf && !s.synthetic && s.poster) ?? scenes.find((s) => s.poster) ?? scenes[0];
  const demoHref = hero ? `/demo/${hero.id}` : "/demo";
  const story = loadHeroData();
  const inspectHref = `/demo/${story.sceneId}?rays=1${story.merged[0] ? `&obj=${story.merged[0].id + 1}` : ""}`;

  const metrics = [
    { value: story.photos, label: "photos of one real apple tree" },
    { value: story.sightings, label: "sightings across those photos" },
    { value: story.unique, label: "objects after merging", accent: true },
    { value: story.hand ?? "n/a", label: "apples counted by hand" },
  ];

  return (
    <PageShell bleed>
      <MotionProvider>
        <CinemaHero facts={{ photos: story.photos, unique: story.unique, sum: story.sum, hand: story.hand }} demoHref={demoHref} inspectHref={inspectHref} />

        <div className="mx-auto max-w-[76rem] px-5 sm:px-6">
          {/* Metric strip: the one real run the rest of the page keeps returning to. */}
          <section aria-label="One real run in numbers" className="reveal -mt-px border-y border-border">
            <dl className="grid grid-cols-2 lg:grid-cols-4">
              {metrics.map((m, i) => (
                <div key={m.label} className={`flex flex-col-reverse justify-end py-8 sm:py-10 ${i % 2 === 1 ? "pl-5 sm:pl-8" : ""} ${i > 0 ? "lg:border-l lg:border-border lg:pl-8" : ""} ${i < 2 ? "max-lg:border-b max-lg:border-border" : ""} ${i % 2 === 1 ? "max-lg:border-l max-lg:border-border" : ""}`}>
                  <dt className="mt-3 max-w-[12rem] text-sm text-muted-foreground">{m.label}</dt>
                  <dd className={`tabular text-[2.5rem] font-medium leading-none tracking-[-0.05em] sm:text-6xl ${m.accent ? "text-optic" : "text-ink"}`}>{m.value}</dd>
                </div>
              ))}
            </dl>
            <Cite files="public/demo/fruitnerf-tree-01/result.json, manifest.json" />
          </section>
          <FruitNerfAttribution className="mt-4" />

          <section aria-labelledby="domains" className="reveal pt-28 sm:pt-36">
            <Opener id="domains" eyebrow="Scope" title="Count anything you can walk around">
              Measured on fruit trees so far. Everything else is a plan, and labelled as one.
            </Opener>
            <div className="mt-14 grid gap-4 lg:grid-cols-12">
              <figure className="surface relative overflow-hidden rounded-[22px] lg:col-span-7 lg:row-span-2">
                <div className="flex items-start justify-between gap-4 p-6 sm:p-7">
                  <div>
                    <p className="eyebrow !text-emerald">Measured · real run</p>
                    <figcaption className="mt-2 text-xl font-semibold tracking-[-0.02em]">Fruit on trees</figcaption>
                    <p className="mt-2 max-w-md text-sm leading-relaxed text-muted-foreground">
                      FruitNeRF tree 1 in 3D: the {story.photos} cameras, and sightlines to the {story.merged.length} apples seen in more
                      than one photo. {pivotA.n_scenes} scenes measured in all, {pivotA.n_real} real and {pivotA.n_synthetic} synthetic.
                    </p>
                  </div>
                  <Link href={inspectHref} className="btn btn-secondary btn-sm shrink-0 max-sm:hidden">
                    Inspect in 3D
                  </Link>
                </div>
                <div className="relative aspect-[5/4] w-full bg-[radial-gradient(60%_60%_at_50%_45%,var(--surface-2),transparent)] sm:aspect-[16/11]">
                  <div className="absolute inset-0 px-4 pb-4">
                    <HeroStill data={story} points={loadHeroPoints(1400)} />
                  </div>
                </div>
                <div className="flex flex-wrap gap-x-5 gap-y-1 border-t border-border px-6 py-4 text-xs text-muted-foreground sm:px-7">
                  <span className="flex items-center gap-2">
                    <span aria-hidden className="size-2 rounded-full bg-emerald" /> merged across photos
                  </span>
                  <span className="flex items-center gap-2">
                    <span aria-hidden className="h-px w-3 bg-emerald/70" /> sightline
                  </span>
                  <span className="flex items-center gap-2">
                    <span aria-hidden className="size-2 rounded-[2px] border border-ink-2" /> camera
                  </span>
                  <Link href={inspectHref} className="link sm:hidden">
                    Inspect in 3D
                  </Link>
                </div>
              </figure>
              <ul className="grid gap-4 lg:col-span-5 lg:row-span-2">
                {DOMAINS.map((d) => (
                  <li key={d.title} className="surface flex flex-col justify-between gap-6 rounded-[22px] p-6 sm:p-7">
                    <p className="eyebrow">{d.status}</p>
                    <div>
                      <h3 className="text-lg font-semibold tracking-[-0.02em]">{d.title}</h3>
                      <p className="mt-1.5 text-sm leading-relaxed text-muted-foreground">{d.body}</p>
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          </section>

          <section aria-labelledby="how" className="reveal pt-28 sm:pt-36">
            <Opener id="how" eyebrow="Method" title="How it works" />
            <ol className="mt-14 grid gap-px overflow-hidden rounded-[22px] border border-border bg-border md:grid-cols-3">
              {steps(story.unique).map((s, i) => (
                <li key={s.title} className="flex flex-col bg-card">
                  <div className="border-b border-border bg-ground/60 px-6 py-8">{s.art}</div>
                  <div className="p-6 sm:p-7">
                    <p className="tabular text-xs text-optic">0{i + 1}</p>
                    <h3 className="mt-3 text-lg font-semibold tracking-[-0.02em]">{s.title}</h3>
                    <p className="mt-2 text-sm leading-relaxed text-muted-foreground">{s.body}</p>
                  </div>
                </li>
              ))}
            </ol>
          </section>

          <section aria-labelledby="proof" className="reveal pt-28 sm:pt-36">
            <Opener id="proof" eyebrow="Evidence" title="What we have measured">
              {pivotA.finding.split(". ")[0]}.
            </Opener>
            <Cite files="results/pivot_a_v4/finding.json" />
            <ByKChart />
            <Link href="/research" className="link mt-6 inline-flex">
              Read the research
            </Link>
          </section>

          <section aria-label="Who it is for" className="reveal pt-28 sm:pt-36">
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

          <div className="reveal pt-28 sm:pt-36">
            <LimitsBox />
          </div>
        </div>
      </MotionProvider>
    </PageShell>
  );
}
