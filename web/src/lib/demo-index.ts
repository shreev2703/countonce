/** Build-time index of the precomputed demo scenes in `public/demo/` (server components only). */
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";

import { DemoManifest } from "@/lib/schemas/demo";

export interface DemoCard {
  id: string;
  label: string;
  prompt: string;
  count: number;
  gtCount: number | null;
  nFrames: number;
  thumb: string | null;
  /** A still of the 3D view (`poster.png`), when one has been rendered for the scene. */
  poster: string | null;
  synthetic: boolean;
  fruitnerf: boolean;
  /** Showcase domain used by the gallery filter (`provenance.domain`, else inferred). */
  domain: string;
}

export function inferDomain(prov: { domain?: unknown; source?: { dataset?: unknown } } | null, prompt: string): string {
  if (prov && typeof prov.domain === "string" && prov.domain) return prov.domain;
  if (prov?.source?.dataset === "FruitNeRF") return "Orchard fruit";
  const p = prompt.toLowerCase();
  if (/apple|fruit|orange|tree/.test(p)) return "Orchard fruit";
  return "Other";
}

export function listDemoScenes(root = join(process.cwd(), "public", "demo")): DemoCard[] {
  if (!existsSync(root)) return [];
  const cards: DemoCard[] = [];
  for (const e of readdirSync(root, { withFileTypes: true })) {
    if (!e.isDirectory()) continue;
    const dir = join(root, e.name);
    const manifestPath = join(dir, "manifest.json");
    if (!existsSync(manifestPath)) continue;
    const m = DemoManifest.parse(JSON.parse(readFileSync(manifestPath, "utf8")));
    const first = m.frames[0];
    const thumb = first && existsSync(join(dir, "thumbs", `${first}.jpg`))
      ? `/demo/${e.name}/thumbs/${first}.jpg`
      : null;
    let synthetic = false;
    let fruitnerf = false;
    let prov: Parameters<typeof inferDomain>[0] = null;
    const provPath = join(dir, "provenance.json");
    if (existsSync(provPath)) {
      prov = JSON.parse(readFileSync(provPath, "utf8"));
      synthetic = Boolean((prov as { synthetic?: unknown }).synthetic);
      fruitnerf = prov?.source?.dataset === "FruitNeRF";
    }
    cards.push({
      id: m.scene_id,
      label: m.label,
      prompt: m.prompt,
      count: m.count,
      gtCount: m.gt_count ?? null,
      nFrames: m.frames.length,
      thumb,
      poster: existsSync(join(dir, "poster.png")) ? `/demo/${e.name}/poster.png` : null,
      synthetic,
      fruitnerf,
      domain: synthetic ? "How merging works" : inferDomain(prov, m.prompt),
    });
  }
  return cards.sort((a, b) => a.id.localeCompare(b.id));
}
