import { pct, pivotA, pivotRows } from "@/lib/pivot-a";

const W = 520;
const H = 280;
const M = { l: 52, r: 16, t: 14, b: 42 };
const SERIES = [
  { id: "co_v2_vggt", label: "CountOnce v2", color: "var(--series-1)" },
  { id: "max", label: "Max of photos", color: "var(--series-3)" },
  { id: "sum", label: "Sum of photos", color: "var(--series-2)" },
  { id: "tracking", label: "Tracking", color: "var(--series-4)" },
] as const;

/** Count error by number of photos, from the verified FruitNeRF Pivot A sweep (replaces the empty FruitNeRF panel). */
export function ByKChart() {
  const ks = pivotRows().map((r) => r.k);
  const get = (id: string, k: number) => pivotA.by_k[String(k)]?.mape[id];
  const vals = SERIES.flatMap((s) => ks.map((k) => get(s.id, k) ?? 0));
  const top = Math.max(0.5, ...vals) * 1.08;
  const x = (k: number) => M.l + (ks.length > 1 ? (ks.indexOf(k) / (ks.length - 1)) * (W - M.l - M.r) : 0);
  const y = (v: number) => H - M.b - (v / top) * (H - M.t - M.b);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * top);
  return (
    <figure className="viz surface mt-6 rounded-[22px] p-4" data-testid="by-k-chart">
      <figcaption className="font-display text-lg font-semibold">FruitNeRF: count error against number of photos</figcaption>
      <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-sm" aria-label="Legend">
        {SERIES.map((s) => (
          <li key={s.id} className="flex items-center gap-2">
            <span aria-hidden className="inline-block size-3 rounded-full" style={{ background: s.color }} />
            {s.label}
          </li>
        ))}
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Mean absolute percentage error against number of photos for each method on nine FruitNeRF scenes. Values are in the table below." className="mt-2 w-full max-w-2xl">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} stroke="var(--border)" />
            <text x={M.l - 6} y={y(t) + 4} textAnchor="end" fontSize="11" fill="var(--muted-foreground)">
              {Math.round(t * 100)}%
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
        {SERIES.map((s) => (
          <g key={s.id}>
            <polyline fill="none" stroke={s.color} strokeWidth="2" points={ks.map((k) => `${x(k)},${y(get(s.id, k) ?? 0)}`).join(" ")} />
            {ks.map((k) => (
              <circle key={k} cx={x(k)} cy={y(get(s.id, k) ?? 0)} r="3.5" fill={s.color}>
                <title>{`${s.label}, ${k} photos: ${pct(get(s.id, k) ?? 0)}`}</title>
              </circle>
            ))}
          </g>
        ))}
      </svg>
      <p className="mt-1 text-xs text-muted-foreground">
        Mean absolute percentage error over {pivotA.n_scenes} scenes; lower is better. CountOnce v2 gets worse again past 10 photos; the next section says why.
      </p>
    </figure>
  );
}
