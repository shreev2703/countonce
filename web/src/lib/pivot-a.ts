/** Verified Pivot A v4 numbers (controlled FruitNeRF sweep), copied from results/pivot_a_v4/finding.json. */
import data from "../../content/pivot_a_v4/finding.json";

interface Versus {
  ci95: [number, number];
  scenes_a_better: number;
  n_scenes: number;
}

export interface PivotA {
  summary: {
    n_scenes: number;
    n_synthetic: number;
    n_real: number;
    pooled_mape: Record<string, number>;
    by_k: Record<string, { mape: Record<string, number>; v4_vs: Record<string, Versus> }>;
  };
  finding: string;
}

const raw = data as unknown as PivotA;
export const pivotA = { ...raw.summary, finding: raw.finding };

export const pct = (x: number) => `${(x * 100).toFixed(1)}%`;

export function pivotRows() {
  return Object.keys(pivotA.by_k)
    .map(Number)
    .sort((a, b) => a - b)
    .map((k) => {
      const v = pivotA.by_k[String(k)]!;
      const vsMax = v.v4_vs.max!;
      return { k, v4: v.mape.co_v4_vggt!, v2: v.mape.co_v2_vggt!, max: v.mape.max!, sum: v.mape.sum!, wins: vsMax.scenes_a_better, n: vsMax.n_scenes, ci: vsMax.ci95 };
    });
}

import tracking from "../../content/pivot_a_v4/tracking_table.json";

export interface TrackingCell { domain: "real" | "synthetic"; method: string; k: string; n_scenes: number; signed: number; mape: number }
export const trackingTable = tracking as unknown as { labels: Record<string, string>; rows: TrackingCell[] };
export const TRACKING_METHODS = ["sum", "max", "median", "tracking", "co_v2_vggt", "co_v4_vggt"] as const;
export const TRACKING_KS = ["3", "5", "10", "20", "all"] as const;

export const signedPct = (x: number) => `${x >= 0 ? "+" : "-"}${Math.abs(x * 100).toFixed(1)}%`;

export function trackingCell(domain: string, method: string, k: string) {
  return trackingTable.rows.find((r) => r.domain === domain && r.method === method && r.k === k);
}

/** Per-scene MAPE by method and k, parsed from results/pivot_a_v4/per_tree.csv (server components only). */
export interface HeatRow { scene: string; domain: string; gt: number; k: number; mape: Record<string, number> }

export function parsePerTree(csv: string): HeatRow[] {
  const [head, ...lines] = csv.trim().split(/\r?\n/);
  const cols = head!.split(",");
  return lines.map((line) => {
    const v = line.split(",");
    const get = (name: string) => v[cols.indexOf(name)]!;
    const mape: Record<string, number> = {};
    for (const m of TRACKING_METHODS) mape[m] = Number(get(`mape_${m}`));
    return { scene: get("scene_id"), domain: get("domain"), gt: Number(get("gt")), k: Number(get("k")), mape };
  });
}

/** Heat colour for a MAPE: 0 is pale, 1.0 (100% error) and above is the darkest. */
export function heatShade(mape: number): { bg: string; dark: boolean } {
  const t = Math.min(Math.max(mape, 0) / 1.0, 1);
  let light = 96 - t * 66; // 96% -> 30% lightness
  // White text needs lightness <= 54 and ink text (#101b33) >= 64 to reach 4.5:1; skip the band in between.
  if (light > 54 && light < 64) light = light > 59 ? 64 : 54;
  const dark = light <= 54;
  return { bg: `hsl(222 70% ${light.toFixed(1)}%)`, dark };
}

/** The method with the lowest MAPE for one domain and k (or "all"). */
export function bestMethod(domain: string, k: string) {
  return TRACKING_METHODS.reduce((a, b) => (trackingCell(domain, a, k)!.mape <= trackingCell(domain, b, k)!.mape ? a : b));
}

export const sceneLabel = (id: string) =>
  id.replace("fruitnerf_", "").replace(/_/g, " ").replace(/\btree 0?(\d)/, "tree $1");
