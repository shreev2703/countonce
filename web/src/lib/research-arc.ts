/**
 * The completed study queue behind /research: Q3 detector comparison, Q4 oracle check, Q5 final
 * Pivot A rerun, Q6 mask lifting and Q9 v7 singleton pruning. Every value is read from the copies
 * of results/<study>/ that `npm run sync:results` puts in content/; nothing here is typed in by hand.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

import detector from "../../content/detector_comparison/finding.json";
import maskLift from "../../content/mask_lift/finding.json";
import oracleData from "../../content/oracle/finding.json";
import q5Data from "../../content/pivot_a_q5/finding.json";
import v7Data from "../../content/pivot_a_v7/finding.json";
import { parseCsv } from "@/lib/benchmark";

export const ARC_KS = ["3", "5", "10", "20"] as const;

interface Versus {
  mean_advantage: number;
  ci95: [number, number];
  scenes_a_better: number;
  n_scenes: number;
}

interface GateCheck {
  scenes_better: number;
  ci95: [number, number];
  pass: boolean;
}

/** Q5: fractions (0.574 = 57.4%). */
const q5 = q5Data as unknown as {
  thresholds: Record<string, number>;
  sweep_check: { n_rows: number; status_counts: Record<string, number> };
  by_k: Record<string, { mape: Record<string, number>; v4_vs: Record<string, Versus> }>;
  gate_ga_part1: { i_k20_le_k10: boolean; ii_checks: Record<string, GateCheck>; ii_pass: boolean; met: boolean };
  decision: string;
};

/** Q9: fractions. */
const v7 = v7Data as unknown as {
  selected_cell_counts: Record<string, number>;
  by_k: Record<string, { mape: Record<string, number>; v7_vs: Record<string, Versus> }>;
  false_drops: Record<string, { synthetic_pruned: number; synthetic_on_fruit: number; synthetic_on_fruit_frac: number; real_pruned: number }>;
  adoption: { a: boolean; b: boolean; c: boolean; adopted: boolean };
  decision: string;
};

/** Q4: percentages (30.9 = 30.9%). */
const oracle = oracleData as unknown as {
  outcome: string;
  n_runs: Record<string, number>;
  v4: { synth_mape: Record<string, number>; O3_numbers: { real_k5: number; oracle_k5: number; removed_share: number } };
  v6: { synth_mape: Record<string, number> };
};

/** Q6: percentages. */
const mask = maskLift as unknown as {
  adopted: boolean;
  decision: string;
  by_k: Record<string, { mape_box: number; mape_mask: number; advantage_mask: number; ci95: [number, number] }>;
  mechanism: { detections: number; empty_mask_share: number; centre_shift_over_size_median: number; centre_shift_over_size_p90: number };
};

/** Q3. */
const q3 = detector as unknown as {
  outcome: string;
  winner: string;
  verdicts: Record<string, { W1: boolean; W2: boolean; W3: boolean; real_diff_points: Record<string, number> }>;
};

const content = (...p: string[]) => readFileSync(join(process.cwd(), "content", ...p), "utf8");

/** Rows of the Q5 table: the final stack, v7 and v6 next to the per-photo baselines, by k. */
export const Q5_METHODS: [string, string][] = [
  ["co_v4_vggt", "CountOnce v4 (final stack)"],
  ["co_v7_vggt", "v7 singleton pruning (Q9, not adopted)"],
  ["co_v6_vggt", "v6 closed loop (not adoptable)"],
  ["sum", "Sum of photos"],
  ["max", "Max of photos"],
  ["tracking", "Tracking (ByteTrack)"],
];

export function finalRerunTable() {
  return Q5_METHODS.map(([m, label]) => ({
    method: m,
    label,
    mape: ARC_KS.map((k) => (m === "co_v7_vggt" ? v7.by_k[k]?.mape[m] : q5.by_k[k]?.mape[m]) ?? null),
  }));
}

export function finalRerun() {
  const thresholds = [...new Set(Object.values(q5.thresholds))].sort();
  const failed = Object.entries(q5.gate_ga_part1.ii_checks)
    .filter(([, c]) => !c.pass)
    .map(([key, c]) => {
      const [, k, base] = key.match(/^k(\d+)_(sum|max)$/)!;
      return { k: k!, baseline: base === "sum" ? "Sum" : "Max", ...c };
    });
  return {
    met: q5.gate_ga_part1.met,
    decision: q5.decision,
    k10: q5.by_k["10"]!.mape.co_v4_vggt!,
    k20: q5.by_k["20"]!.mape.co_v4_vggt!,
    thresholds,
    nScenes: Object.keys(q5.thresholds).length,
    runs: q5.sweep_check.n_rows,
    runsOk: q5.sweep_check.status_counts.ok ?? 0,
    failed,
  };
}

export function v7Result() {
  const k20 = v7.by_k["20"]!.v7_vs.co_v4_vggt!;
  const fd = v7.false_drops["20"]!;
  return {
    adopted: v7.adoption.adopted,
    decision: v7.decision,
    vsV4At20: k20,
    worseThanV4At: ARC_KS.filter((k) => v7.by_k[k]!.mape.co_v7_vggt! > v7.by_k[k]!.mape.co_v4_vggt!),
    pruned20: fd.synthetic_pruned,
    onFruit20: fd.synthetic_on_fruit,
    onFruitFrac20: fd.synthetic_on_fruit_frac,
  };
}

export function oracleResult() {
  return {
    outcome: oracle.outcome,
    runs: Object.values(oracle.n_runs).reduce((a, b) => a + b, 0),
    synthRuns: oracle.n_runs.synth ?? 0,
    appleRuns: oracle.n_runs.apple ?? 0,
    removedShare: oracle.v4.O3_numbers.removed_share,
    realK5: oracle.v4.O3_numbers.real_k5,
    oracleK5: oracle.v4.O3_numbers.oracle_k5,
    v4: ARC_KS.map((k) => oracle.v4.synth_mape[k]!),
    v6: ARC_KS.map((k) => oracle.v6.synth_mape[k]!),
  };
}

export function maskLiftResult() {
  return {
    adopted: mask.adopted,
    decision: mask.decision,
    k10: mask.by_k["10"]!,
    k20: mask.by_k["20"]!,
    detections: mask.mechanism.detections,
    shiftMedian: mask.mechanism.centre_shift_over_size_median,
    shiftP90: mask.mechanism.centre_shift_over_size_p90,
  };
}

const DETECTOR_LABEL: Record<string, string> = { gdino: "GroundingDINO-tiny", countgdpp: "CountGD++", sam3: "SAM 3" };

export function detectorResult() {
  const synth = parseCsv(content("detector_comparison", "synthetic_summary.csv")).filter((r) => r.dataset === "sc_val");
  const timing = parseCsv(content("detector_comparison", "timing.csv")).filter((r) => r.dataset === "real");
  const rows = ["gdino", "countgdpp", "sam3"].map((d) => {
    const s = synth.find((r) => r.detector === d)!;
    const t = timing.find((r) => r.detector === d)!;
    const v = q3.verdicts[d];
    return {
      detector: d,
      label: DETECTOR_LABEL[d]!,
      f1: Number(s.pooled_f1),
      f1Diff: s.f1_diff_vs_gdino ? Number(s.f1_diff_vs_gdino) : null,
      ci: s.ci_low ? ([Number(s.ci_low), Number(s.ci_high)] as [number, number]) : null,
      secPerPhoto: Number(t.sec_per_frame_median),
      realDiffMean: v ? v.real_diff_points.mean! : null,
      passed: v ? v.W1 && v.W2 && v.W3 : null,
    };
  });
  return { outcome: q3.outcome, winner: DETECTOR_LABEL[q3.winner] ?? q3.winner, rows };
}
