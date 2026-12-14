import type { Metadata } from "next";
import { readdirSync } from "node:fs";
import { join } from "node:path";

import { PageShell } from "@/components/chrome/site-chrome";
import { ResultsExperience } from "@/components/result-view/results-experience";
import { listDemoScenes } from "@/lib/demo-index";
import { loadDemoSceneServer } from "@/lib/result-view/demo-server";

export const dynamicParams = false;

/** One static page per exported demo scene under `public/demo/` (no backend needed). */
export function generateStaticParams() {
  const dir = join(process.cwd(), "public", "demo");
  return readdirSync(dir, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => ({ scene: e.name }));
}

export async function generateMetadata({ params }: { params: Promise<{ scene: string }> }): Promise<Metadata> {
  const { scene } = await params;
  const card = listDemoScenes().find((s) => s.id === scene);
  const label = card?.label ?? scene;
  return {
    title: `${label} · Demo · CountOnce`,
    description: card
      ? `A precomputed CountOnce run on ${card.nFrames} photos (${label}): orbit the 3D scene and check why each object was counted once.`
      : "A precomputed CountOnce run: orbit the 3D scene and check why each object was counted once.",
  };
}

export default async function DemoPage({ params }: { params: Promise<{ scene: string }> }) {
  const { scene } = await params;
  return (
    <PageShell film auth={false}>
      <ResultsExperience scene={loadDemoSceneServer(scene)} />
    </PageShell>
  );
}
