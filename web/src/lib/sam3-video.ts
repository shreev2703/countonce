/** Q7 SAM 3 video tracking baseline, copied from results/sam3_video/finding.json by `npm run sync:results`. */
import data from "../../content/sam3_video/finding.json";

export const SAM3_METHODS = ["sam3_video", "co_v4_vggt", "tracking", "max"] as const;
export type Sam3Method = (typeof SAM3_METHODS)[number];

interface Versus {
  mean_advantage: number;
  ci95: [number, number];
  scenes_a_better: number;
  n_scenes: number;
}

interface ByK {
  n_units: number;
  status: { ok: number; oom: number; timeout: number };
  mape_matched: Record<string, number | null>;
  signed_sam3_video: number | null;
  v4_vs_sam3_video: Versus;
}

const raw = data as unknown as { by_k: Record<string, ByK>; countvid: string };

export const sam3Labels: Record<Sam3Method, string> = {
  sam3_video: "SAM 3 video tracks (baseline)",
  co_v4_vggt: "CountOnce v4",
  tracking: "Tracking (ByteTrack)",
  max: "Max per photo",
};

/** One row per k: MAPE of each method on the scenes where SAM 3 video finished, plus failures. */
export function sam3Rows() {
  return Object.keys(raw.by_k)
    .map(Number)
    .sort((a, b) => a - b)
    .map((k) => {
      const b = raw.by_k[String(k)]!;
      return {
        k,
        finished: b.status.ok,
        units: b.n_units,
        failed: b.status.oom + b.status.timeout,
        mape: Object.fromEntries(SAM3_METHODS.map((m) => [m, b.mape_matched[m] ?? null])) as Record<Sam3Method, number | null>,
        v4: b.v4_vs_sam3_video,
      };
    });
}
