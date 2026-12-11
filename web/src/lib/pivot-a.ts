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
