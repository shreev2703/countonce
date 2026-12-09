import type { Metadata } from "next";

import { DemoSceneCard } from "@/components/chrome/demo-card";
import { PageShell } from "@/components/chrome/site-chrome";
import { listDemoScenes } from "@/lib/demo-index";

export const metadata: Metadata = {
  title: "Demo gallery · CountOnce",
  description: "Precomputed CountOnce examples you can open without signing in.",
};

export default function DemoGallery() {
  const scenes = listDemoScenes();
  return (
    <PageShell>
      <div className="mx-auto max-w-6xl px-5 py-12">
        <h1 className="font-display text-4xl font-semibold sm:text-5xl">Demo gallery</h1>
        <p className="mt-4 max-w-2xl text-lg text-muted-foreground">
          Precomputed runs of the real pipeline. Open one to orbit the 3D scene, stand where each photo was taken, and
          see why every object was counted once. No sign-in needed.
        </p>
        {scenes.length === 0 ? (
          <p className="mt-10 rounded-[22px] border border-dashed border-border p-6 text-muted-foreground">
            No demo scenes have been exported yet. Run <code>scripts/build_demo.py</code>.
          </p>
        ) : (
          <ul className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {scenes.map((s) => (
              <li key={s.id}>
                <DemoSceneCard scene={s} />
              </li>
            ))}
          </ul>
        )}
        <p className="mt-8 text-sm text-muted-foreground">
          Real-photo scenes (Fuji-SfM apple trees, own captures) are added once they have been run and checked.
        </p>
      </div>
    </PageShell>
  );
}
