import { readFileSync } from "node:fs";
import { join } from "node:path";

import { Cite } from "@/components/cite";
import { parseCsv } from "@/lib/benchmark";
import { pct, pivotA } from "@/lib/pivot-a";

type Row = { condition: string; method: string; mae: number; duplicates: number; missed: number; false_positives: number };
type Attribution = { method: string; mae_full: number; removed_by_oracle_detections: number; removed_by_oracle_geometry: number };

const CONDITIONS: [string, string][] = [
  ["full", "Real detections, estimated geometry"],
  ["oracle_det__est_geom", "Perfect detections, estimated geometry"],
  ["real_det__oracle_geom", "Real detections, perfect geometry"],
  ["oracle_det__oracle_geom", "Perfect detections, perfect geometry"],
];

const read = (...p: string[]) => readFileSync(join(process.cwd(), "content", ...p), "utf8");

/**
 * Failure autopsy: the pre-registered v5 fix that did not pass (G6), and where v4's error comes
 * from on the SparseCount-Synth validation split (G7). Every number is read from content/.
 */
export function FailureAutopsy({ className = "" }: { className?: string }) {
  const v5 = parseCsv(read("pivot_a_v5", "before_after.csv"));
  const g7 = JSON.parse(read("failure_sources", "sparsecount.json")) as { summary: (Row & { n_scenes: number })[]; attribution: Attribution[] };
  const v4a = g7.attribution.find((a) => a.method === "v4")!;
  const share = (x: number) => `${Math.round((100 * x) / v4a.mae_full)}%`;
  const cells = g7.summary[0]?.n_scenes;
  const bars = [
    { label: "v4 error, as run", value: v4a.mae_full, tone: "bg-ink" },
    { label: "removed by perfect detections", value: v4a.removed_by_oracle_detections, tone: "bg-[#e11d48]" },
    { label: "removed by perfect geometry", value: v4a.removed_by_oracle_geometry, tone: "bg-[#2563eb]" },
  ];
  return (
    <div className={className} data-testid="failure-autopsy">
      <section aria-labelledby="v5-title" data-testid="v5-result">
        <h3 id="v5-title" className="subhead">The pre-registered fix that failed (v5)</h3>
        <p className="lede mt-3 max-w-3xl">
          v5 is v4 with one change fixed before the run: a track of four or more boxes drops its worst quarter by reprojection
          error. It lowered the 20-photo error, but failed its apple test (17.0% at 10 photos, 101.0% at 20, against a bound of
          27.0%), so by the registered rule it is not adopted and no second candidate was tried.
        </p>
        <table className="tabular mt-8 w-full max-w-3xl text-sm">
          <thead>
            <tr className="border-b border-[var(--hairline)] text-left text-ink-2">
              <th scope="col" className="py-2 pr-4 font-normal">Photos</th>
              <th scope="col" className="py-2 pr-4 font-normal">v4</th>
              <th scope="col" className="py-2 pr-4 font-normal">v5</th>
              <th scope="col" className="py-2 font-normal">Change</th>
            </tr>
          </thead>
          <tbody>
            {v5.map((r) => {
              const before = pivotA.by_k[r.k!]?.mape.co_v4_vggt;
              const after = Number(r.mape_v4);
              return (
                <tr key={r.k} className="border-b border-[var(--hairline)]">
                  <th scope="row" className="py-2.5 pr-4 text-left font-normal">{r.k}</th>
                  <td className="py-2.5 pr-4">{before === undefined ? "n/a" : pct(before)}</td>
                  <td className="py-2.5 pr-4 text-ink">{pct(after)}</td>
                  <td className="py-2.5 text-ink-2">
                    {before === undefined ? "" : `${after - before > 0 ? "+" : ""}${(100 * (after - before)).toFixed(1)} pts`}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <p className="caption mt-3 max-w-3xl">
          Mean absolute percentage error, {pivotA.n_scenes} FruitNeRF scenes, leave-one-scene-out. Gate G-A part 1 is still not met: the
          20-photo error stays above the 10-photo error.
        </p>
        <Cite files="results/pivot_a_v5/before_after.csv, results/pivot_a_v4/finding.json, configs/pivot_a_v5.yaml" />
      </section>

      <section aria-labelledby="g7-title" className="mt-20" data-testid="g7-result">
        <h3 id="g7-title" className="subhead">Where the error comes from (G7)</h3>
        <p className="lede mt-3 max-w-3xl">
          On {cells} SparseCount-Synth validation cells we swapped in perfect detections, perfect geometry, or both. For v4, perfect
          detections remove {share(v4a.removed_by_oracle_detections)} of the error and perfect geometry {share(v4a.removed_by_oracle_geometry)}:
          the detector is the larger source.
        </p>
        <div className="mt-8 max-w-3xl space-y-4" role="img" aria-label={`v4 mean absolute error ${v4a.mae_full.toFixed(1)}; perfect detections remove ${v4a.removed_by_oracle_detections.toFixed(1)}, perfect geometry removes ${v4a.removed_by_oracle_geometry.toFixed(1)}.`}>
          {bars.map((b) => (
            <div key={b.label} className="grid grid-cols-[minmax(0,1fr)_3.5rem] items-center gap-x-4 gap-y-1.5 sm:grid-cols-[15rem_minmax(0,1fr)_3.5rem]">
              <span className="col-span-2 text-sm text-ink-2 sm:col-span-1">{b.label}</span>
              <span className="h-2 rounded-full bg-[var(--hairline)]">
                <span className={`block h-full rounded-full ${b.tone}`} style={{ width: `${(100 * b.value) / v4a.mae_full}%` }} />
              </span>
              <span className="tabular text-right text-sm text-ink">{b.value.toFixed(1)}</span>
            </div>
          ))}
        </div>
        <table className="tabular mt-10 w-full max-w-3xl text-sm">
          <caption className="caption pb-2 text-left">Mean per cell, v4 (v2 in brackets). Lower is better.</caption>
          <thead>
            <tr className="border-b border-[var(--hairline)] text-left text-ink-2">
              <th scope="col" className="py-2 pr-4 font-normal">Condition</th>
              <th scope="col" className="py-2 pr-4 text-right font-normal">Error</th>
              <th scope="col" className="py-2 pr-4 text-right font-normal">Duplicates</th>
              <th scope="col" className="py-2 text-right font-normal">Missed</th>
            </tr>
          </thead>
          <tbody>
            {CONDITIONS.map(([key, label]) => {
              const v4 = g7.summary.find((r) => r.condition === key && r.method === "v4");
              const v2 = g7.summary.find((r) => r.condition === key && r.method === "v2");
              if (!v4) return null;
              const cell = (f: keyof Row) => `${(v4[f] as number).toFixed(1)}${v2 ? ` (${(v2[f] as number).toFixed(1)})` : ""}`;
              return (
                <tr key={key} className="border-b border-[var(--hairline)]">
                  <th scope="row" className="py-2.5 pr-4 text-left font-normal">{label}</th>
                  <td className="py-2.5 pr-4 text-right text-ink">{cell("mae")}</td>
                  <td className="py-2.5 pr-4 text-right">{cell("duplicates")}</td>
                  <td className="py-2.5 text-right">{cell("missed")}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <p className="caption mt-3 max-w-3xl">
          The &ldquo;estimated geometry&rdquo; arm is a fixed perturbation of the true cameras and depth (1° rotation, 3% translation, 4%
          depth scale), not VGGT, so the geometry share is a rough guide, not a measurement of VGGT. Rendered scenes only.
        </p>
        <Cite files="results/failure_sources_sparsecount.json" />
      </section>
    </div>
  );
}
