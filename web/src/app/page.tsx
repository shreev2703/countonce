import { PreFixNotice } from "@/components/benchmark/prefix-notice";
import Link from "next/link";

import { PageShell } from "@/components/chrome/site-chrome";
import { CountScroll } from "@/components/landing/count-scroll";
import { LimitsBox } from "@/components/research/limits-box";
import { MotionProvider } from "@/components/motion/motion-provider";
import { loadFuji, type FujiSummary } from "@/lib/benchmark";
import { listDemoScenes } from "@/lib/demo-index";
import { pivotA } from "@/lib/pivot-a";

const PHOTOS = 10;

const STEPS = [
  {
    title: "Take a few photos",
    body: "Walk around the tree, shelf or field and take 5 to 20 ordinary phone photos. No depth sensor, no markers.",
  },
  {
    title: "CountOnce rebuilds the scene",
    body: "It finds every apple, box or plant in each photo, then places each one in a single shared 3D scene.",
  },
  {
    title: "Get one number you can check",
    body: "Sightings in the same spot are merged. You get a count, a range, and the reason behind every merge.",
  },
];

/** The 10-photo Fuji-SfM row, or null when the benchmark has not been run. */
function evidence(fuji: FujiSummary | null) {
  const mae = (method: string) =>
    fuji?.cells.find((c) => c.method === method && c.k === PHOTOS && c.metric === "mae");
  const rows = [
    { label: "CountOnce", cell: mae("countonce_v2"), ours: true },
    { label: "Adding up every photo", cell: mae("sum"), ours: false },
    { label: "Biggest single photo", cell: mae("max"), ours: false },
  ];
  if (rows.some((r) => !r.cell)) return null;
  return { rows: rows as { label: string; cell: NonNullable<(typeof rows)[number]["cell"]>; ours: boolean }[], n: rows[0]!.cell!.n };
}

export default function Home() {
  const scenes = listDemoScenes();
  // Prefer a real FruitNeRF tree for the poster; fall back to any scene.
  const hero = scenes.find((s) => s.fruitnerf && !s.synthetic && s.poster) ?? scenes.find((s) => s.poster) ?? scenes[0];
  const demoHref = hero ? `/demo/${hero.id}` : "/demo";
  const ev = evidence(loadFuji());
  const max = ev ? Math.max(...ev.rows.map((r) => r.cell.estimate)) : 1;

  return (
    <PageShell>
      <MotionProvider>
        <CountScroll demoHref={demoHref} />

        <section aria-labelledby="how" className="mx-auto max-w-6xl px-5 pt-24">
          <h2 id="how" className="font-display text-4xl font-semibold sm:text-5xl">
            How it works
          </h2>
          <ol className="mt-12 grid gap-10 md:grid-cols-3 md:gap-8">
            {STEPS.map((s, i) => (
              <li key={s.title} className="relative border-t border-border pt-6">
                <span className="absolute -top-px left-0 h-px w-16 bg-cobalt" aria-hidden />
                <p className="tabular font-display text-5xl font-semibold text-cobalt/90">{i + 1}</p>
                <h3 className="mt-4 text-lg font-semibold">{s.title}</h3>
                <p className="mt-2 max-w-sm text-muted-foreground">{s.body}</p>
              </li>
            ))}
          </ol>
        </section>

        {hero && (
          <section aria-labelledby="demo" className="mx-auto max-w-6xl px-5 pt-28">
            <Link
              href={demoHref}
              className="group relative grid overflow-hidden rounded-[28px] bg-ink text-white md:grid-cols-[1fr_1.25fr]"
            >
              <div className="relative z-10 flex flex-col justify-between gap-10 p-8 sm:p-10">
                <div>
                  <h2 id="demo" className="font-display text-3xl font-semibold sm:text-4xl">
                    Orbit a run in 3D
                  </h2>
                  <p className="mt-3 max-w-sm text-white/70">
                    Fly to any object, stand where each photo was taken, and see exactly which sightings were merged
                    and why.
                  </p>
                </div>
                <div>
                  <p className="tabular font-display text-5xl font-semibold">
                    {hero.count}
                    <span className="ml-3 align-middle font-sans text-base font-normal tracking-normal text-white/60">
                      {hero.prompt}s from {hero.nFrames} photos
                    </span>
                  </p>
                  <p className="mt-6 inline-flex items-center rounded-full bg-white px-5 py-2.5 text-sm font-medium text-ink transition-transform group-hover:translate-x-1">
                    Open the demo
                  </p>
                </div>
              </div>
              <div className="relative m-2 min-h-72 overflow-hidden rounded-[22px] bg-[#f3f5fa] md:min-h-[26rem]">
                {/* eslint-disable-next-line @next/next/no-img-element -- static poster of the 3D view */}
                <img
                  src={hero.poster ?? hero.thumb ?? ""}
                  alt=""
                  className="absolute inset-0 h-full w-full object-cover transition-transform duration-700 group-hover:scale-[1.03]"
                />
              </div>
            </Link>
            {hero.synthetic && (
              <p className="mt-3 text-sm text-muted-foreground">
                This demo is a synthetic test scene. Real-photo scenes are added once they have been run and checked.
              </p>
            )}
          </section>
        )}

        <section aria-labelledby="proof" className="mx-auto max-w-6xl px-5 pt-28">
          <div className="grid gap-10 md:grid-cols-[1fr_1.2fr] md:items-start">
            <div>
              <h2 id="proof" className="font-display text-4xl font-semibold sm:text-5xl">
                Numbers so far (pre-fix)
              </h2>
              <p className="mt-4 max-w-md text-muted-foreground">
                {pivotA.finding} The Fuji apple-tree numbers below are from before a bug fix and are being rerun. Every result,
                including where CountOnce loses, is on the research page.
              </p>
              <Link href="/research" className="mt-6 inline-flex font-medium text-cobalt underline-offset-4 hover:underline">
                Read the research
              </Link>
            </div>
            {ev ? (
              <figure className="surface rounded-[22px] p-6 sm:p-8">
                <PreFixNotice className="mb-5" />
                <figcaption className="text-sm text-muted-foreground">
                  Average miss on {ev.n} held-out apple trees, {PHOTOS} photos each. Lower is better.
                </figcaption>
                <ul className="mt-6 space-y-5">
                  {ev.rows.map((r) => (
                    <li key={r.label}>
                      <div className="flex items-baseline justify-between gap-4 text-sm">
                        <span className={r.ours ? "font-semibold" : "text-muted-foreground"}>{r.label}</span>
                        <span className="tabular font-medium">{r.cell.estimate.toFixed(1)} apples</span>
                      </div>
                      <div className="mt-2 h-2.5 rounded-full bg-muted">
                        <div
                          className={r.ours ? "h-full rounded-full bg-cobalt" : "h-full rounded-full bg-foreground/25"}
                          style={{ width: `${(r.cell.estimate / max) * 100}%` }}
                        />
                      </div>
                    </li>
                  ))}
                </ul>
                <p className="mt-6 text-xs text-muted-foreground">Fuji-SfM dataset. Intervals and every other setting are on the benchmark page.</p>
              </figure>
            ) : (
              <p className="rounded-[22px] border border-dashed border-border p-8 text-muted-foreground">
                Benchmark numbers appear here once a run has produced them.
              </p>
            )}
          </div>
        </section>

        <div className="mx-auto max-w-6xl px-5 pt-28">
          <LimitsBox />
        </div>
      </MotionProvider>
    </PageShell>
  );
}
