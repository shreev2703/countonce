import Image from "next/image";
import Link from "next/link";

import { Cite } from "@/components/cite";
import { PageShell } from "@/components/chrome/site-chrome";
import { CountScroll } from "@/components/landing/count-scroll";
import { LimitsBox } from "@/components/research/limits-box";
import { MotionProvider } from "@/components/motion/motion-provider";
import { ByKChart } from "@/components/research/by-k-chart";
import { countingAvailable } from "@/lib/counting-available";
import { listDemoScenes } from "@/lib/demo-index";
import { pivotA } from "@/lib/pivot-a";


const STEPS = [
  {
    title: "Take a few photos",
    body: "Walk around the tree, shelf or field and take a handful of ordinary phone photos. No depth sensor, no markers. More is not always better yet.",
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

const DOMAINS = [
  { title: "Fruit on trees", body: "Measured: 9 FruitNeRF scenes, 3 real and 6 synthetic. Results are on the research page, including where CountOnce loses." },
  { title: "Boxes on shelves", body: "Not measured yet. The method is not specific to fruit, but we have no committed result for it." },
  { title: "Plants in a row", body: "Not measured yet. Same caveat: planned, not claimed." },
  { title: "Anything static you can walk around", body: "Needs photos from different sides and objects that do not move between shots." },
];

const AUDIENCES = [
  { id: "teams", title: "For teams", body: "Upload 3 to 5 photos, get one count with a range and the reason behind each merge. Treat it as a second opinion next to a hand count, not a replacement.", href: "/new", cta: "Start a count" },
  { id: "developers", title: "For developers", body: "Submit photos over the HTTP API and read back counts and per-object explanations as JSON.", href: "/developers", cta: "Developer docs" },
  { id: "researchers", title: "For researchers", body: "The benchmark, the sweep over number of photos, the failures and the open problems are all published with the code.", href: "/research", cta: "Read the research" },
];

export default function Home() {
  const scenes = listDemoScenes();
  // Prefer a real FruitNeRF tree for the poster; fall back to any scene.
  const hero = scenes.find((s) => s.fruitnerf && !s.synthetic && s.poster) ?? scenes.find((s) => s.poster) ?? scenes[0];
  const demoHref = hero ? `/demo/${hero.id}` : "/demo";

  return (
    <PageShell>
      <MotionProvider>
        <CountScroll demoHref={demoHref} />

        <section aria-labelledby="domains" className="mx-auto max-w-6xl px-5 pt-24">
          <h2 id="domains" className="font-display text-4xl font-semibold sm:text-5xl">
            Count anything you can walk around
          </h2>
          <ul className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {DOMAINS.map((d) => (
              <li key={d.title} className="surface rounded-[22px] p-6">
                <h3 className="font-semibold">{d.title}</h3>
                <p className="mt-2 text-sm text-muted-foreground">{d.body}</p>
              </li>
            ))}
          </ul>
        </section>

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
                <Image
                  src={hero.poster ?? hero.thumb ?? ""}
                  alt=""
                  fill
                  sizes="(min-width: 1024px) 50vw, 100vw"
                  className="object-cover transition-transform duration-700 group-hover:scale-[1.03]"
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
          <h2 id="proof" className="font-display text-4xl font-semibold sm:text-5xl">
            What we have measured
          </h2>
          <p className="mt-4 max-w-2xl text-muted-foreground">{pivotA.finding.split(". ")[0]}.</p>
          <Cite files="results/pivot_a_v4/finding.json" />
          <ByKChart />
          <Link href="/research" className="mt-6 inline-flex font-medium text-cobalt underline-offset-4 hover:underline">
            Read the research
          </Link>
        </section>

        <section aria-label="Who it is for" className="mx-auto max-w-6xl px-5 pt-28">
          <div className="grid gap-6 md:grid-cols-3">
            {AUDIENCES.map((a) => (
              <div key={a.id} id={a.id} className="border-t border-border pt-6">
                <h2 className="font-display text-2xl font-semibold">{a.title}</h2>
                <p className="mt-3 text-muted-foreground">{a.body}</p>
                {a.href === "/new" && !countingAvailable() && (
                  <p className="mt-2 text-sm text-muted-foreground">Uploads are not switched on for this site yet.</p>
                )}
                <Link href={a.href} className="mt-4 inline-flex font-medium text-cobalt underline-offset-4 hover:underline">
                  {a.cta}
                </Link>
              </div>
            ))}
          </div>
        </section>

        <div className="mx-auto max-w-6xl px-5 pt-28">
          <LimitsBox />
        </div>
      </MotionProvider>
    </PageShell>
  );
}
