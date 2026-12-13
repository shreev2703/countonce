/** Server-side loader for one precomputed demo scene (static build, no backend, PLAN 17.4). */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { ComparisonFile, DemoManifest, EvidenceFile } from "@/lib/schemas/demo";
import { parseMarkers, parseResult } from "@/lib/schemas/result";

import type { DemoScene } from "./demo";
import { suggestNextView } from "./live";

export function loadDemoSceneServer(scene: string): DemoScene {
  const dir = join(process.cwd(), "public", "demo", scene);
  const json = (name: string): unknown => JSON.parse(readFileSync(join(dir, name), "utf8"));
  const manifest = DemoManifest.parse(json("manifest.json"));
  EvidenceFile.parse(json("evidence.json"));
  const prov = json("provenance.json") as { synthetic?: boolean; source?: { dataset?: string }; run?: { git_commit?: string; timestamp_utc?: string } };
  // Only trusted when it agrees with the manifest it is hashed into; otherwise hidden.
  let comparison = null;
  if (existsSync(join(dir, "comparison.json"))) {
    const c = ComparisonFile.parse(json("comparison.json"));
    if (c.countonce === manifest.count && c.hand_count === manifest.gt_count && c.n_photos === manifest.frames.length) {
      comparison = c;
    }
  }
  const result = parseResult(json("result.json"));
  // Written by scripts/sync-results.mjs from results/pivot_a_v4/sweep.csv.
  const rerunPath = join(process.cwd(), "content", "pivot_a_v4", "real_tree_reruns.json");
  const reruns = existsSync(rerunPath)
    ? ((JSON.parse(readFileSync(rerunPath, "utf8")) as { scenes: Record<string, NonNullable<DemoScene["reruns"]>> }).scenes[scene] ?? null)
    : null;
  return {
    base: `/demo/${encodeURIComponent(scene)}`,
    photoBase: existsSync(join(dir, "photos")) ? `/demo/${encodeURIComponent(scene)}/photos` : null,
    manifest,
    comparison,
    nextView: suggestNextView(result),
    reruns,
    result,
    markers: parseMarkers(json("markers.json")),
    provenance: {
      synthetic: Boolean(prov.synthetic),
      fruitnerf: prov.source?.dataset === "FruitNeRF",
      commit: prov.run?.git_commit ?? "unknown",
      timestamp: prov.run?.timestamp_utc ?? "unknown",
    },
  };
}
