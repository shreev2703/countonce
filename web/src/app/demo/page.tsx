import type { Metadata } from "next";
import Link from "next/link";

import { FruitNerfAttribution } from "@/components/attribution";
import { DemoSceneCard } from "@/components/chrome/demo-card";
import { Cite } from "@/components/cite";
import { PageShell } from "@/components/chrome/site-chrome";
import { listDemoScenes } from "@/lib/demo-index";

export const metadata: Metadata = {
  title: "Demo gallery · CountOnce",
  description:
    "Precomputed CountOnce examples you can open without signing in.",
};

export default async function DemoGallery({
  searchParams,
}: {
  searchParams: Promise<{ domain?: string | string[] }>;
}) {
  const all = listDemoScenes();
  const raw = (await searchParams).domain;
  const wanted = Array.isArray(raw) ? raw[0] : raw;
  // Real domains only; synthetic merging scenes always sit last, outside the filter.
  const domains = [...new Set(all.filter((s) => !s.synthetic).map((s) => s.domain))].sort();
  const active = wanted && domains.includes(wanted) ? wanted : null;
  const scenes = all.filter((s) => !s.synthetic && (!active || s.domain === active));
  const synthetic = all.filter((s) => s.synthetic);
  return (
    <PageShell>
      <div className="mx-auto max-w-[76rem] px-5 py-16 sm:px-6">
        <h1 className="display-xl">
          Demo gallery
        </h1>
        <p className="lede mt-5">
          Precomputed runs of the real pipeline. Open one to orbit the 3D scene,
          stand where each photo was taken, and see why every object was counted
          once. No sign-in needed.
        </p>
        <p className="caption mt-3 max-w-3xl" data-testid="demo-version-note">
          Why v2 here: these scenes were exported with the pipeline&rsquo;s default matcher, v2. The research page leads
          with v4, which is still being evaluated and has not replaced the default (gate G-A is not met), so the demos
          have not been re-run with it.
        </p>
        <Cite files="web/public/demo/fruitnerf-tree-01/result.json, countonce/config.py, docs/GATES.md, results/pivot_a_v4/finding.json" />
        {all.length === 0 ? (
          <p className="mt-10 rounded-[6px] border border-dashed border-border p-6 text-muted-foreground">
            No demo scenes have been exported yet. Run{" "}
            <code>scripts/build_demo.py</code>.
          </p>
        ) : (
          <>
            {/* A filter with a single option filters nothing, so it only appears once there are two domains. */}
            {domains.length > 1 && (
              <nav aria-label="Filter by domain" className="mt-8 flex flex-wrap gap-2">
                {[null, ...domains].map((d) => (
                  <Link
                    key={d ?? "all"}
                    href={d ? `/demo?domain=${encodeURIComponent(d)}` : "/demo"}
                    aria-current={d === active ? "true" : undefined}
                    className={`rounded-[4px] border px-4 py-1.5 text-sm transition-colors ${d === active ? "border-transparent bg-ink text-ground" : "border-border text-muted-foreground hover:border-hairline-strong hover:text-foreground"}`}
                  >
                    {d ?? "All domains"}
                  </Link>
                ))}
              </nav>
            )}
            <h2 className="sr-only">Real scenes</h2>
            <ul className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
              {scenes.map((s, i) => (
                <li key={s.id}>
                  <DemoSceneCard scene={s} eager={i < 3} />
                </li>
              ))}
            </ul>
          </>
        )}
        {synthetic.length > 0 && (
          <section aria-labelledby="synthetic-heading" className="mt-14">
            <h2
              id="synthetic-heading"
              className="font-display text-2xl font-semibold"
            >
              How merging works (synthetic)
            </h2>
            <p className="mt-2 max-w-2xl text-muted-foreground">
              Built scenes with a known true count. They show how repeat
              sightings are merged, not how accurate CountOnce is on real
              photos.
            </p>
            <ul className={`mt-6 grid gap-5 ${synthetic.length > 1 ? "sm:grid-cols-2 lg:grid-cols-3" : ""}`}>
              {synthetic.map((s) => (
                <li key={s.id}>
                  <DemoSceneCard scene={s} wide={synthetic.length === 1} eager />
                </li>
              ))}
            </ul>
          </section>
        )}
        <p className="mt-8 text-sm text-muted-foreground">
          Each real tree uses a subset of its photos, so the count can sit below
          the hand count for the whole tree.
        </p>
        {all.some((s) => s.fruitnerf) && (
          <FruitNerfAttribution className="mt-4" />
        )}
      </div>
    </PageShell>
  );
}
