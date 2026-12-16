import { Cite } from "@/components/cite";
import { pct } from "@/lib/pivot-a";
import { ARC_KS, detectorResult, finalRerun, finalRerunTable, maskLiftResult, oracleResult, v7Result } from "@/lib/research-arc";

const pts = (x: number) => `${x >= 0 ? "+" : "-"}${Math.abs(x * 100).toFixed(1)}`;
const ci = ([lo, hi]: [number, number]) => `[${pts(lo)}, ${pts(hi)}]`;
const p1 = (x: number) => `${x.toFixed(1)}%`;
/** Half-up to 3 decimals: the CSV holds 4 (0.1025), and toFixed alone would print 0.102 where GATES says 0.103. */
const f3 = (x: number) => (Math.round(x * 1000 + 1e-6) / 1000).toFixed(3);

/**
 * The completed study queue (Q3, Q4, Q5, Q6, Q9), each pre-registered with its decision rule before
 * any run. Q7 (the SAM 3 video baseline) has its own table just above. Numbers come from content/.
 */
export function ResearchArc({ className = "" }: { className?: string }) {
  const det = detectorResult();
  const gd = det.rows.find((r) => r.detector === "gdino")!;
  const cg = det.rows.find((r) => r.detector === "countgdpp")!;
  const s3 = det.rows.find((r) => r.detector === "sam3")!;
  const orc = oracleResult();
  const q5 = finalRerun();
  const ml = maskLiftResult();
  const v7 = v7Result();
  const table = finalRerunTable();
  const best = ARC_KS.map((_, i) => Math.min(...table.filter((r) => r.method !== "co_v6_vggt" && r.method !== "co_v7_vggt").map((r) => r.mape[i] ?? Infinity)));

  const steps = [
    {
      id: "q3",
      value: det.winner,
      title: "Detector comparison (Q3).",
      text: `On identical cached frames, ${cg.label} beat ${gd.label} on SparseCount-Synth F1 (${f3(cg.f1)} against ${f3(gd.f1)}, +${f3(cg.f1Diff!)} [${f3(cg.ci![0])}, ${f3(cg.ci![1])}]) and lowered real-tree v4 error at the shared threshold by ${Math.abs(cg.realDiffMean!).toFixed(1)} points, passing all three registered criteria. ${s3.label} failed (F1 ${f3(s3.f1)}) at ${s3.secPerPhoto.toFixed(1)} s per 24 MP photo against ${cg.secPerPhoto.toFixed(1)} s.`,
      src: "results/detector_comparison/finding.json, results/detector_comparison/synthetic_summary.csv, results/detector_comparison/timing.csv",
    },
    {
      id: "q4",
      value: `${Math.round(orc.removedShare * 100)}%`,
      title: "Oracle check (Q4).",
      text: `${orc.runs.toLocaleString("en-US")} runs with ground-truth boxes on the same VGGT reconstructions. True boxes remove ${Math.round(orc.removedShare * 100)}% of v4's error at 5 photos (${p1(orc.realK5)} to ${p1(orc.oracleK5)}), so the detector is the larger share. But with perfect boxes v4 still gets worse as photos are added (${orc.v4.map((x) => x.toFixed(1)).join(" / ")}% at ${ARC_KS.join(" / ")} photos). Registered outcome: ${orc.outcome}.`,
      src: "results/oracle/finding.json",
    },
    {
      id: "q5",
      value: q5.met ? "Met" : "Not met",
      title: "Final Pivot A rerun (Q5), Gate G-A part 1.",
      text: `${det.winner} with a leave-one-scene-out threshold (${q5.thresholds.join(", ")} in all ${q5.nScenes} folds), box lifting, VGGT and v4; ${q5.runsOk} of ${q5.runs} runs ok. v4 is ${pct(q5.k20)} at 20 photos against ${pct(q5.k10)} at 10, and it does not beat ${q5.failed.map((f) => `${f.baseline} at ${f.k} photos (${f.scenes_better} of ${q5.nScenes} scenes, ${ci(f.ci95)} points)`).join(" or ")}.`,
      src: "results/pivot_a_q5/finding.json",
    },
    {
      id: "q6",
      value: ml.adopted ? "Adopted" : "Not adopted",
      title: "Mask-based lifting (Q6).",
      text: `SAM 3 mask centroids instead of box centres came out slightly worse at 10 photos (${p1(ml.k10.mape_mask)} against ${p1(ml.k10.mape_box)}) and 20 (${p1(ml.k20.mape_mask)} against ${p1(ml.k20.mape_box)}). Over ${ml.detections.toLocaleString("en-US")} detections the median centroid sits ${Math.round(ml.shiftMedian * 100)}% of a box from its centre, far inside v4's gates, so masks could not change which detections merge.`,
      src: "results/mask_lift/finding.json",
    },
    {
      id: "q9",
      value: v7.adopted ? "Adopted" : "Not adopted",
      title: "v7 singleton pruning (Q9).",
      text: `v4 plus dropping single-photo objects that other photos should have seen, tuned leave-one-scene-out. It helps only at 20 photos (${pts(v7.vsV4At20.mean_advantage)} ${ci(v7.vsV4At20.ci95)} points against v4) and is worse at ${v7.worseThanV4At.join(", ")} photos. On synthetic trees at 20 photos, ${v7.onFruit20.toLocaleString("en-US")} of the ${v7.pruned20.toLocaleString("en-US")} detections it prunes (${pct(v7.onFruitFrac20)}) lie on a real fruit. Tuned on these nine scenes, it is never counted as passing a gate.`,
      src: "results/pivot_a_v7/finding.json",
    },
  ];

  return (
    <section aria-labelledby="study-queue" className={className} data-testid="research-arc">
      <h3 id="study-queue" className="subhead">What the study queue settled</h3>
      <p className="lede mt-3 max-w-3xl">
        Five more studies, each with its decision rule committed before any run, on the same nine FruitNeRF scenes and on rendered
        scenes. One detector change was adopted; nothing else passed its own rule, and the engine gate is still not met.
      </p>
      <dl className="statements mt-8">
        {steps.map((s) => (
          <div key={s.id} className="statement" data-testid={`arc-${s.id}`}>
            <dt className="statement-num tabular">{s.value}</dt>
            <dd className="statement-text">
              <span className="font-medium text-ink">{s.title}</span> {s.text}
              <Cite files={s.src} />
            </dd>
          </div>
        ))}
      </dl>

      <div className="mt-10 overflow-x-auto" tabIndex={0} role="region" aria-label="Final Pivot A rerun by number of photos">
        <table className="tabular w-full min-w-[36rem] max-w-4xl text-sm" data-testid="final-rerun-table">
          <caption className="caption pb-2 text-left">
            Final Pivot A rerun on the same {det.winner} detections: mean absolute percentage error over {q5.nScenes} scenes, four view
            samples each. Lower is better; best adoptable method or baseline in each column in bold.
          </caption>
          <thead>
            <tr className="border-b border-[var(--hairline)] text-left text-ink-2">
              <th scope="col" className="py-2 pr-4 font-normal">Method</th>
              {ARC_KS.map((k) => (
                <th key={k} scope="col" className="py-2 pr-4 text-right font-normal">
                  {k} photos
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.map((r) => (
              <tr key={r.method} className="border-b border-[var(--hairline)]">
                <th scope="row" className="py-2.5 pr-4 text-left font-normal">{r.label}</th>
                {r.mape.map((v, i) => (
                  <td key={ARC_KS[i]} className={`py-2.5 pr-4 text-right ${v !== null && v === best[i] ? "font-semibold text-ink" : ""}`}>
                    {v === null ? "n/a" : pct(v)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="caption mt-3 max-w-3xl">
        v6 and v7 are shown for comparison only: v6 failed its own registration earlier, and v7 was tuned on these scenes.
      </p>
      <Cite files="results/pivot_a_q5/finding.json, results/pivot_a_v7/finding.json, results/pivot_a_q5/before_after.csv" />
    </section>
  );
}
