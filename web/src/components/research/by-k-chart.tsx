import { Cite } from "@/components/cite";
import { pct, pivotA, pivotRows } from "@/lib/pivot-a";

const M = { l: 46, r: 14, t: 14, b: 42 };
const SERIES = [
  { id: "co_v4_vggt", label: "CountOnce v4", color: "var(--series-1)", width: 2.5 },
  { id: "co_v2_vggt", label: "CountOnce v2", color: "var(--series-5)", width: 2, dash: "5 4" },
  { id: "max", label: "Max of photos", color: "var(--series-3)", width: 2 },
  { id: "sum", label: "Sum of photos", color: "var(--series-2)", width: 2 },
  { id: "tracking", label: "Tracking", color: "var(--series-4)", width: 2 },
] as const;

function Plot({ W, H, className, font = 11 }: { W: number; H: number; className: string; font?: number }) {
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
          <line x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} stroke={t === 0 ? "var(--hairline-strong)" : "var(--grid)"} />
          <text x={M.l - 8} y={y(t) + 4} textAnchor="end" fontSize={font} fill="var(--axis)" className="tabular">
            {t * 100}%
          </text>
        </g>
      ))}
      {ks.map((k) => (
        <text key={k} x={x(k)} y={H - M.b + 18} textAnchor="middle" fontSize={font} fill="var(--axis)" className="tabular">
          {k}
        </text>
      ))}
      <text x={(M.l + W - M.r) / 2} y={H - 4} textAnchor="middle" fontSize={font} fill="var(--axis)">
        photos (k)
      </text>
      {[...SERIES].reverse().map((s) => (
        <g key={s.id}>
          <polyline fill="none" stroke={s.color} strokeWidth={s.width} strokeDasharray={"dash" in s ? s.dash : undefined} points={ks.map((k) => `${x(k)},${y(get(s.id, k))}`).join(" ")} />
          {ks.map((k) => (
            <circle key={k} cx={x(k)} cy={y(get(s.id, k))} r={s.id === "co_v4_vggt" ? 5 : 4} fill={s.color} stroke="var(--card)" strokeWidth="2">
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
    <figure className="viz mt-8 overflow-hidden rounded-[22px] border border-border bg-card" data-testid="by-k-chart">
      <div className="grid gap-px bg-border lg:grid-cols-[1fr_16rem]">
        <div className="bg-card p-5 sm:p-7">
          <figcaption className="text-lg font-semibold tracking-[-0.02em]">FruitNeRF: count error against number of photos</figcaption>
          <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-1.5 text-[0.8125rem] text-muted-foreground" aria-label="Legend">
            {SERIES.map((s) => (
              <li key={s.id} className="flex items-center gap-2">
                <span aria-hidden className="inline-block h-0.5 w-4 rounded-full" style={{ background: s.color, height: s.id === "co_v4_vggt" ? 3 : 2 }} />
                {s.label}
              </li>
            ))}
          </ul>
          <Plot W={340} H={280} font={12} className="mt-4 w-full sm:hidden" />
          <Plot W={760} H={320} className="mt-4 hidden w-full sm:block" />
          <p className="mt-2 text-xs text-muted-foreground">
            Mean absolute percentage error over {pivotA.n_scenes} scenes ({pivotA.n_synthetic} synthetic, {pivotA.n_real} real), leave-one-scene-out; lower is better.
          </p>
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
