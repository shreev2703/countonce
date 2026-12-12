import { Cite } from "@/components/cite";
import { pct, pivotA, pivotRows } from "@/lib/pivot-a";

const M = { l: 44, r: 12, t: 12, b: 40 };
const SERIES = [
  { id: "co_v4_vggt", label: "CountOnce v4", color: "var(--series-1)", width: 3 },
  { id: "co_v2_vggt", label: "CountOnce v2", color: "var(--series-5)", width: 1.5, dash: "5 4" },
  { id: "max", label: "Max of photos", color: "var(--series-3)", width: 1.5 },
  { id: "sum", label: "Sum of photos", color: "var(--series-2)", width: 1.5 },
  { id: "tracking", label: "Tracking", color: "var(--series-4)", width: 1.5 },
] as const;

function Plot({ W, H, className }: { W: number; H: number; className: string }) {
  const ks = pivotRows().map((r) => r.k);
  const get = (id: string, k: number) => pivotA.by_k[String(k)]!.mape[id]!;
  const top = Math.ceil(Math.max(...SERIES.flatMap((s) => ks.map((k) => get(s.id, k)))) * 2) / 2;
  const x = (k: number) => M.l + (ks.indexOf(k) / Math.max(ks.length - 1, 1)) * (W - M.l - M.r);
  const y = (v: number) => H - M.b - (v / top) * (H - M.t - M.b);
  const ticks = Array.from({ length: top * 2 + 1 }, (_, i) => i / 2);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Mean absolute percentage error against number of photos for each method on nine FruitNeRF scenes. Hover a point for its value." className={className}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} stroke="var(--border)" />
          <text x={M.l - 6} y={y(t) + 4} textAnchor="end" fontSize="11" fill="var(--muted-foreground)">
            {t * 100}%
          </text>
        </g>
      ))}
      {ks.map((k) => (
        <text key={k} x={x(k)} y={H - M.b + 16} textAnchor="middle" fontSize="11" fill="var(--muted-foreground)">
          {k}
        </text>
      ))}
      <text x={(M.l + W - M.r) / 2} y={H - 6} textAnchor="middle" fontSize="11" fill="var(--muted-foreground)">
        photos (k)
      </text>
      {[...SERIES].reverse().map((s) => (
        <g key={s.id}>
          <polyline fill="none" stroke={s.color} strokeWidth={s.width} strokeDasharray={"dash" in s ? s.dash : undefined} points={ks.map((k) => `${x(k)},${y(get(s.id, k))}`).join(" ")} />
          {ks.map((k) => (
            <circle key={k} cx={x(k)} cy={y(get(s.id, k))} r="3.5" fill={s.color}>
              <title>{`${s.label}, ${k} photos: ${pct(get(s.id, k))}`}</title>
            </circle>
          ))}
        </g>
      ))}
    </svg>
  );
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
    <figure className="viz mt-6 overflow-hidden rounded-2xl border border-border bg-card" data-testid="by-k-chart">
      <div className="grid gap-px bg-border lg:grid-cols-[1fr_16rem]">
        <div className="bg-card p-4 sm:p-6">
          <figcaption className="font-display text-lg font-semibold">FruitNeRF: count error against number of photos</figcaption>
          <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-sm" aria-label="Legend">
            {SERIES.map((s) => (
              <li key={s.id} className="flex items-center gap-2">
                <span aria-hidden className="inline-block size-3 rounded-full" style={{ background: s.color }} />
                {s.label}
              </li>
            ))}
          </ul>
          <Plot W={340} H={260} className="mt-3 w-full sm:hidden" />
          <Plot W={720} H={300} className="mt-3 hidden w-full sm:block" />
          <p className="mt-2 text-xs text-muted-foreground">
            Mean absolute percentage error over {pivotA.n_scenes} scenes ({pivotA.n_synthetic} synthetic, {pivotA.n_real} real), leave-one-scene-out; lower is better.
          </p>
        </div>
        <dl className="grid grid-cols-3 gap-px bg-border lg:grid-cols-1">
          {stats.map((s) => (
            <div key={s.label} className="flex flex-col justify-center bg-card p-4 sm:p-5">
              <dt className="order-2 mt-1 text-xs text-muted-foreground sm:text-sm">{s.label}</dt>
              <dd className="tabular font-display text-2xl font-semibold sm:text-4xl">{s.value}</dd>
            </div>
          ))}
        </dl>
      </div>
      <Cite files="results/pivot_a_v4/finding.json" />
    </figure>
  );
}
