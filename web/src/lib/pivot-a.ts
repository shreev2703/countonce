/** Verified Pivot A (controlled FruitNeRF sweep) numbers, copied from results/pivot_a/finding.json. */
import data from "../../content/pivot_a/finding.json";

export interface PivotA {
  metric: string;
  n_scenes: number;
  n_synthetic: number;
  n_real: number;
  pooled_mape: Record<string, number>;
  runs_3d_beats_max: [number, number];
  by_k: Record<string, { mape: Record<string, number>; scenes_3d_beats_max: number; n_scenes: number; advantage_ci95: [number, number] }>;
  finding: string;
}

export const pivotA = data as unknown as PivotA;

export const PIVOT_FIGURE = "/figures/pivot_a_where_3d_beats_max.png";

export const pct = (x: number) => `${(x * 100).toFixed(1)}%`;

export function pivotRows(p: PivotA = pivotA) {
  return Object.keys(p.by_k)
    .map(Number)
    .sort((a, b) => a - b)
    .map((k) => {
      const v = p.by_k[String(k)]!;
      return { k, v2: v.mape.co_v2_vggt ?? NaN, max: v.mape.max ?? NaN, wins: v.scenes_3d_beats_max, n: v.n_scenes, ci: v.advantage_ci95 };
    });
}

import tracking from "../../content/pivot_a/tracking_table.json";

export interface TrackingCell { domain: "real" | "synthetic"; method: string; k: string; n_scenes: number; signed: number; mape: number }
export const trackingTable = tracking as unknown as { labels: Record<string, string>; rows: TrackingCell[] };
export const TRACKING_METHODS = ["sum", "max", "median", "tracking", "co_v2_vggt"] as const;
export const TRACKING_KS = ["3", "5", "10", "20", "all"] as const;

export const signedPct = (x: number) => `${x >= 0 ? "+" : "-"}${Math.abs(x * 100).toFixed(1)}%`;

export function trackingCell(domain: string, method: string, k: string) {
  return trackingTable.rows.find((r) => r.domain === domain && r.method === method && r.k === k);
}

/** Per-scene MAPE by method and k, parsed from results/pivot_a/per_tree.csv (server components only). */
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

export const sceneLabel = (id: string) =>
  id.replace("fruitnerf_", "").replace(/_/g, " ").replace(/\btree 0?(\d)/, "tree $1");
