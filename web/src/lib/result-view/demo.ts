/** Demo scene types and the lazy point-cloud loader (client-safe: no zod). Scene JSON is loaded by `demo-server.ts`. */
import { parsePoints } from "@/lib/schemas/points";
import type { Comparison, DemoManifest } from "@/lib/schemas/demo";
import type { MarkersDoc, Result } from "@/lib/schemas/result";
import type { NextView } from "@/lib/result-view/live";

export interface DemoScene {
  base: string;
  /** Folder of sharper 1024 px photos (scripts/export-demo-photos.mjs), or null: use the thumbs. */
  photoBase?: string | null;
  manifest: ReturnType<typeof DemoManifest.parse>;
  result: Result;
  markers: MarkersDoc;
  /** Same-photo baselines; absent on scenes without comparison data. */
  comparison: Comparison | null;
  /** Next-best-view suggestion, computed at build from result.json (mirrors countonce/nbv.py). */
  nextView: NextView | null;
  /** Spread of real reruns at other photo counts, from results/pivot_a_v4/sweep.csv. */
  reruns: { k: number; low: number; high: number; samples: number }[] | null;
  provenance: { synthetic: boolean; commit: string; timestamp: string; fruitnerf: boolean };
}

/**
 * Fetch and decode the point cloud. Kept apart from the scene so the 3D payload is only requested
 * once the viewer is activated (first paint and the count need no points). `parsePoints` only wraps
 * typed-array views over the buffer, so there is no heavy decode to move to a worker.
 */
export async function loadDemoPoints(base: string): Promise<{ xyz: Float32Array; rgb: Uint8Array }> {
  const r = await fetch(`${base}/points.bin`);
  if (!r.ok) throw new Error(`points.bin: HTTP ${r.status}`);
  return parsePoints(await r.arrayBuffer());
}
