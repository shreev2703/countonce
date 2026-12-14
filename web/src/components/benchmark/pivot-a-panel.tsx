import { readFileSync } from "node:fs";
import { join } from "node:path";

import { Cite } from "@/components/cite";
import { ByKChart } from "@/components/research/by-k-chart";
import { PivotHeatmap } from "@/components/research/pivot-heatmap";
import { TRACKING_KS, TRACKING_METHODS, bestMethod, parsePerTree, pct, pivotA, pivotRows, signedPct, trackingCell, trackingTable } from "@/lib/pivot-a";

/** Pivot A: verified controlled-sweep numbers, shown with their caveats. */
export function PivotAPanel({ headingId = "pivot-a" }: { headingId?: string }) {
  return (
    <div className="mt-14" data-testid="pivot-a">
      <PivotFinding headingId={headingId} chart={false} className="" />
      <PivotTracking />
      <PivotHeat />
    </div>
  );
}

/** Headline finding, by-k table and (optionally) the by-k chart. */
export function PivotFinding({
  headingId = "pivot-a",
  chart = true,
  className = "mt-14",
  headingClassName = "display-lg",
}: {
  headingId?: string;
  chart?: boolean;
  className?: string;
  headingClassName?: string;
}) {
  const rows = pivotRows();
  return (
    <section aria-labelledby={headingId} className={className}>
      <h2 id={headingId} className={headingClassName}>
        Where 3D merging beats the biggest photo
      </h2>
      <p className="mt-3 max-w-2xl text-muted-foreground">{pivotA.finding}</p>
      {chart && <ByKChart />}
      <div className="mt-4 overflow-x-auto" tabIndex={0} role="region" aria-label="Pivot A error by number of views">
        <table className="tabular w-full max-w-2xl text-sm">
          <thead>
            <tr className="border-b border-border text-left">
              <th scope="col" className="py-2 pr-4">Views (k)</th>
              <th scope="col" className="py-2 pr-4">v4</th>
              <th scope="col" className="py-2 pr-4">v2</th>
              <th scope="col" className="py-2 pr-4">Max</th>
              <th scope="col" className="py-2 pr-4">v4 beats Max</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.k} className="border-b border-border">
                <th scope="row" className="py-2 pr-4 text-left font-medium">{r.k}</th>
                <td className="py-2 pr-4 font-semibold">{pct(r.v4)}</td>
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
        FruitNeRF trees), so treat this as a pilot, not a conclusion. FruitNeRF data is CC BY 4.0 (Meyer, Gilson, Schmid, Stamminger).
      </p>
      <Cite files="results/pivot_a_v4/finding.json" />
    </section>
  );
}

const bestList = (domain: string) =>
  TRACKING_KS.map((k) => `${trackingTable.labels[bestMethod(domain, k)]} ${k === "all" ? "pooled" : `at ${k}`}`).join(", ");

/** Tracking comparison tables. */
export function PivotTracking({ className = "" }: { className?: string }) {
  return (
    <div className={className}>
      <h3 className="mt-10 font-display text-2xl font-semibold">Tracking and the other baselines</h3>
      <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
        Signed error (negative = undercount) and MAPE of every method, real and synthetic trees separately; the lowest MAPE
        in each column is bold. Lowest on the real trees: {bestList("real")}. On the synthetic trees: {bestList("synthetic")}.
        Every method gets the same sampled photos; tracking on continuous video was not run, and would probably do better
        because consecutive frames would be close together.
      </p>
      <Cite files="results/pivot_a_v4/sweep.csv" />
      {(["real", "synthetic"] as const).map((dom) => (
        <div key={dom} className="relative mt-4 overflow-x-auto" tabIndex={0} role="region" aria-label={`Signed error by method, ${dom} trees`} data-testid={`tracking-${dom}`}>
          <table className="tabular w-full max-w-3xl text-xs sm:text-sm">
            <caption className="pb-1 text-left font-medium capitalize">{dom} trees ({trackingCell(dom, "max", "all")?.n_scenes} scenes): signed / MAPE</caption>
            <thead>
              <tr className="border-b border-border text-left">
                <th scope="col" className="sticky left-0 bg-background py-2 pr-2 sm:pr-4">Method</th>
                {TRACKING_KS.map((k) => (
                  <th key={k} scope="col" className="whitespace-nowrap py-2 pr-1.5 sm:pr-4">{k === "all" ? "Pooled" : `k=${k}`}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {TRACKING_METHODS.map((m) => (
                <tr key={m} className="border-b border-border">
                  <th scope="row" className="sticky left-0 bg-background py-2 pr-2 text-left font-medium sm:whitespace-nowrap sm:pr-4">{trackingTable.labels[m]}</th>
                  {TRACKING_KS.map((k) => {
                    const c = trackingCell(dom, m, k)!;
                    const best = TRACKING_METHODS.every((o) => trackingCell(dom, o, k)!.mape >= c.mape);
                    return (
                      <td key={k} className={`whitespace-nowrap py-2 pr-1.5 sm:pr-4 ${best ? "font-semibold" : ""}`}>
                        <span className="block sm:inline">{signedPct(c.signed)}</span>
                        <span className="hidden sm:inline"> / </span>
                        <span className="block text-muted-foreground sm:inline sm:text-inherit">{pct(c.mape)}</span>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  );
}

/** Scene by k heatmap. */
export function PivotHeat({ className = "" }: { className?: string }) {
  const heatRows = parsePerTree(readFileSync(join(process.cwd(), "content", "pivot_a_v4", "per_tree.csv"), "utf8"));
  return (
    <div className={className}>
      <h3 className="mt-10 font-display text-2xl font-semibold">Every scene, every view count</h3>
      <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
        Count error for each of the {pivotA.n_scenes} FruitNeRF scenes at each number of views. Switch the method, hover a
        cell to compare all six.
      </p>
      <PivotHeatmap rows={heatRows} />
      <Cite files="results/pivot_a_v4/per_tree.csv" />
    </div>
  );
}
