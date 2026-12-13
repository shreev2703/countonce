import { Cite } from "@/components/cite";
import type { SynthPooled } from "@/lib/benchmark";

/** Display order and labels; methods missing from the file are skipped. */
const ROWS: [string, string][] = [
  ["baseline-median", "Median of photos"],
  ["baseline-max", "Max of photos"],
  ["countonce-v4-knowncam", "CountOnce v4, true cameras (control)"],
  ["countonce-v2-knowncam", "CountOnce v2, true cameras (control)"],
  ["countonce-v4", "CountOnce v4"],
  ["countonce-v2", "CountOnce v2"],
];

const pct = (v: number | undefined) => (v === undefined ? "n/a" : `${v.toFixed(1)}%`);

/**
 * The matched comparison on the 70 SparseCount-Synth test scenes. The true-camera controls exist on
 * Synth only, so every method is pooled over those same scenes before they are compared.
 */
export function MatchedSynth({ pooled, compact = false, className = "" }: { pooled: SynthPooled | null; compact?: boolean; className?: string }) {
  if (!pooled) return null;
  const m = (id: string) => pooled.get(id)?.mape;
  const rows = ROWS.flatMap(([id, label]) => {
    const r = pooled.get(id);
    return r ? [{ ...r, label }] : [];
  });
  const n = pooled.get("countonce-v4")?.nScenes ?? rows[0]?.nScenes;
  const maxMape = Math.max(...rows.map((r) => r.mape), 1);
  return (
    <section aria-labelledby="matched" className={className} data-testid="matched-synth">
      <h2 id="matched" className={compact ? "font-display text-3xl font-semibold" : "text-2xl font-semibold"}>
        Seven synthetic domains: the same {n} scenes
      </h2>
      <p className="mt-3 max-w-2xl text-sm leading-relaxed text-muted-foreground">
        SparseCount-Synth test split, 5 photos per scene, six non-fruit domains plus a synthetic fruit tree. True cameras and
        depth lower v4 from {pct(m("countonce-v4"))} to {pct(m("countonce-v4-knowncam"))} (v2 from {pct(m("countonce-v2"))} to{" "}
        {pct(m("countonce-v2-knowncam"))}), so geometry is a real error source. Even with true geometry, v4 stays above the
        per-photo Max ({pct(m("baseline-max"))}) and Median ({pct(m("baseline-median"))}), which both under-count. With the
        detector at validation box precision 0.33 and recall 0.32, the detector still bounds the score. Engine gate G-A part 2
        is not met.
      </p>
      <div className="mt-5 overflow-x-auto" tabIndex={0} role="region" aria-label="Matched 70-scene comparison">
        <table className="tabular w-full min-w-[32rem] text-sm">
          <thead>
            <tr className="border-b border-border text-left text-muted-foreground">
              <th scope="col" className="py-2 pr-4 font-medium">Method</th>
              <th scope="col" className="py-2 pr-4 font-medium">MAPE</th>
              <th scope="col" className="hidden py-2 pr-4 font-medium sm:table-cell">
                <span className="sr-only">MAPE bar</span>
              </th>
              <th scope="col" className="py-2 pr-4 text-right font-medium">Signed error</th>
              {!compact && <th scope="col" className="py-2 pr-4 text-right font-medium">MAE</th>}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const ours = r.method.startsWith("countonce");
              return (
                <tr key={r.method} className="border-b border-border" data-testid="matched-row">
                  <th scope="row" className={`py-2.5 pr-4 text-left ${ours ? "font-semibold" : "font-normal"}`}>
                    {r.label}
                  </th>
                  <td className="py-2.5 pr-4">{r.mape.toFixed(1)}%</td>
                  <td className="hidden w-[38%] py-2.5 pr-4 sm:table-cell" aria-hidden>
                    <div className="h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
                      <div className={`h-full rounded-full ${ours ? "bg-ink-2/60" : "bg-optic"}`} style={{ width: `${(100 * r.mape) / maxMape}%` }} />
                    </div>
                  </td>
                  <td className="py-2.5 pr-4 text-right">{r.signed > 0 ? "+" : ""}{r.signed.toFixed(1)}</td>
                  {!compact && <td className="py-2.5 pr-4 text-right">{r.mae.toFixed(1)}</td>}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-2 max-w-2xl text-xs text-muted-foreground">
        MAPE is the mean absolute percentage error (lower is better). Signed error is the mean of predicted minus true count, in
        objects per scene; negative means under-counting. All rows are scored on the same {n} scenes.
      </p>
      <Cite files="bench/sparsecount/submissions/synth_only_pooled.csv, scripts/pool_synth_scores.py, configs/sparsecount/detector_frozen.yaml" />
    </section>
  );
}
