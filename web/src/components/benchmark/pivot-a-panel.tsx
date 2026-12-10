import { PIVOT_FIGURE, pct, pivotA, pivotRows } from "@/lib/pivot-a";

/** Pivot A: verified controlled-sweep numbers, shown with their caveats. */
export function PivotAPanel({ headingId = "pivot-a" }: { headingId?: string }) {
  const rows = pivotRows();
  return (
    <section aria-labelledby={headingId} className="mt-14" data-testid="pivot-a">
      <h2 id={headingId} className="font-display text-3xl font-semibold">
        Where 3D merging beats the biggest photo
      </h2>
      <p className="mt-3 max-w-2xl text-muted-foreground">{pivotA.finding}</p>
      <div className="mt-4 overflow-x-auto" tabIndex={0} role="region" aria-label="Pivot A error by number of views">
        <table className="tabular w-full max-w-2xl text-sm">
          <thead>
            <tr className="border-b border-border text-left">
              <th scope="col" className="py-2 pr-4">Views (k)</th>
              <th scope="col" className="py-2 pr-4">CountOnce v2</th>
              <th scope="col" className="py-2 pr-4">Max of photos</th>
              <th scope="col" className="py-2 pr-4">Scenes v2 wins</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.k} className="border-b border-border">
                <th scope="row" className="py-2 pr-4 text-left font-medium">{r.k}</th>
                <td className="py-2 pr-4">{pct(r.v2)}</td>
                <td className="py-2 pr-4">{pct(r.max)}</td>
                <td className="py-2 pr-4">{r.wins} of {r.n}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 max-w-2xl text-xs text-muted-foreground">
        Mean absolute percentage error of the count; lower is better. Only {pivotA.n_scenes} scenes ({pivotA.n_synthetic} synthetic, {pivotA.n_real} real
        FruitNeRF trees), so treat this as a pilot, not a conclusion. FruitNeRF data is CC BY 4.0 (Meyer et al.).
      </p>
      {/* eslint-disable-next-line @next/next/no-img-element -- static figure */}
      <img src={PIVOT_FIGURE} alt="Per-scene error of CountOnce v2 versus Max of photos at each number of views" className="mt-6 w-full max-w-3xl rounded-xl border border-border" />
    </section>
  );
}
