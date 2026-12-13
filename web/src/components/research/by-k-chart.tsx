import { Cite } from "@/components/cite";
import { pct, pivotA, pivotRows } from "@/lib/pivot-a";

import { KChart, type KSeries } from "./k-chart";

const SERIES = [
  { id: "co_v4_vggt", label: "CountOnce v4", color: "var(--series-1)", width: 3 },
  { id: "co_v2_vggt", label: "CountOnce v2", color: "var(--series-5)", width: 2, dash: "5 4" },
  { id: "max", label: "Max of photos", color: "var(--series-3)", width: 2 },
  { id: "sum", label: "Sum of photos", color: "var(--series-2)", width: 2 },
  { id: "tracking", label: "Tracking", color: "var(--series-4)", width: 2 },
] as const;

/** The Pivot A v4 sweep as chart series (fractions), in legend order. */
export function byKSeries(): { ks: number[]; series: KSeries[] } {
  const ks = pivotRows().map((r) => r.k);
  return {
    ks,
    series: SERIES.map((s) => ({ ...s, dash: "dash" in s ? s.dash : undefined, values: ks.map((k) => pivotA.by_k[String(k)]!.mape[s.id]!) })),
  };
}

/** Count error by number of photos, from the verified FruitNeRF Pivot A v4 sweep. */
export function ByKChart() {
  const at = (k: string) => pivotA.by_k[k]!.mape.co_v4_vggt!;
  const stats = [
    { value: pct(at("10")), label: "v4 error at 10 photos, its best" },
    { value: pct(at("20")), label: "v4 error at 20 photos, worse again" },
    { value: "Not met", label: "engine gate G-A" },
  ];
  return (
    <figure className="viz mt-8 overflow-hidden rounded-[22px] border border-border bg-card" data-testid="by-k-chart">
      <div className="grid gap-px bg-border lg:grid-cols-[1fr_16rem]">
        <div className="bg-card p-5 sm:p-7">
          <figcaption className="text-lg font-semibold tracking-[-0.02em]">FruitNeRF: count error against number of photos</figcaption>
          <div className="mt-4">
            <KChart
              {...byKSeries()}
              note={`Mean absolute percentage error over ${pivotA.n_scenes} scenes (${pivotA.n_synthetic} synthetic, ${pivotA.n_real} real), leave-one-scene-out; lower is better.`}
            />
          </div>
        </div>
        <dl className="grid grid-cols-3 gap-px bg-border lg:grid-cols-1">
          {stats.map((s) => (
            <div key={s.label} className="flex flex-col justify-center bg-card p-4 sm:p-6">
              <dt className="order-2 mt-1 text-xs text-muted-foreground sm:text-sm">{s.label}</dt>
              <dd className="tabular text-xl font-medium text-ink sm:text-4xl">{s.value}</dd>
            </div>
          ))}
        </dl>
      </div>
      <Cite files="results/pivot_a_v4/finding.json" />
    </figure>
  );
}
