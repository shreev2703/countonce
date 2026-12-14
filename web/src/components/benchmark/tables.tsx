import type { FujiSummary, SynthRow } from "@/lib/benchmark";

export function Empty() {
  return (
    <p data-testid="benchmark-empty" className="mt-4 rounded-lg border border-dashed border-border p-6 text-muted-foreground">
      Benchmark in progress. Numbers appear here once a run has produced them.
    </p>
  );
}

export function SliceWins({ fuji }: { fuji: FujiSummary }) {
  const wins = fuji.cells.filter((c) => c.metric.startsWith("slices_won_vs_"));
  if (wins.length === 0) return null;
  const ks = [...new Set(wins.map((c) => c.k))].sort((a, b) => a - b);
  const rows = ["countonce_v1", "countonce_v2"].flatMap((m) =>
    ["sum", "max"].map((b) => ({ m, b, label: `${m === "countonce_v1" ? "v1" : "v2"} beats ${b === "sum" ? "Sum" : "Max"}` })),
  );
  return (
    <>
      <h3 className="mt-8 text-lg font-semibold">Where merging in 3D helps, and where it does not</h3>
      <p className="mt-1 text-sm text-muted-foreground">
        Number of test slices (one side of one tree) where CountOnce had a strictly smaller error than the baseline.
      </p>
      <div className="mt-2 overflow-x-auto" tabIndex={0} role="region" aria-label="Slices won">
        <table className="tabular w-full text-sm">
          <thead>
            <tr className="border-b border-border text-left">
              <th scope="col" className="py-2 pr-4">Comparison</th>
              {ks.map((k) => (
                <th key={k} scope="col" className="py-2 pr-4">{k} photos</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label} className="border-b border-border">
                <th scope="row" className="py-2 pr-4 text-left font-medium">{r.label}</th>
                {ks.map((k) => {
                  const c = wins.find((w) => w.method === r.m && w.k === k && w.metric === `slices_won_vs_${r.b}`);
                  return (
                    <td key={k} className="py-2 pr-4">{c ? `${c.estimate} of ${c.n}` : "not measured"}</td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

const SYNTH_METRICS = [
  ["count_error", "Absolute count error", 1],
  ["duplicate_rate", "Duplicate rate", 3],
  ["miss_rate", "Miss rate", 3],
  ["assoc_f1", "Association F1", 3],
] as const;

export function SynthTable({ rows }: { rows: SynthRow[] }) {
  const methods = [...new Set(rows.map((r) => r.method))];
  return (
    <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Synthetic component test values">
      <table className="tabular w-full text-sm">
        <thead>
          <tr className="border-b border-border text-left">
            <th scope="col" className="py-2 pr-4">Matcher</th>
            {SYNTH_METRICS.map(([id, label]) => (
              <th key={id} scope="col" className="py-2 pr-4">{label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {methods.map((m) => (
            <tr key={m} className="border-b border-border">
              <th scope="row" className="py-2 pr-4 text-left font-medium">{m}</th>
              {SYNTH_METRICS.map(([id, , digits]) => {
                const r = rows.find((x) => x.method === m && x.metric === id);
                return (
                  <td key={id} className="whitespace-nowrap py-2 pr-4">
                    {r ? `${r.mean.toFixed(digits)} [${r.lo.toFixed(digits)}, ${r.hi.toFixed(digits)}]` : "not measured"}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
