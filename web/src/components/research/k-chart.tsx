"use client";

/**
 * Error against number of photos, with a hover / keyboard crosshair that reads every series at one
 * k. Values arrive as props from a server component (lib/pivot-a.ts, results/pivot_a_v4/finding.json);
 * nothing is computed here beyond layout.
 */
import { useId, useState, type CSSProperties } from "react";

export interface KSeries {
  id: string;
  label: string;
  color: string;
  width: number;
  dash?: string;
  /** One value per k, as a fraction (0.475 = 47.5%). */
  values: number[];
}

const M = { l: 48, r: 18, t: 18, b: 44 };
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;

/** Tooltip beside the crosshair of point `i` (desktop plot geometry), on the side with more room. */
function tipPlace(i: number, n: number): CSSProperties {
  const W = 760;
  const xPct = ((M.l + (i / Math.max(n - 1, 1)) * (W - M.l - M.r)) / W) * 100;
  return i < n / 2 ? { left: `calc(${xPct.toFixed(2)}% + 14px)` } : { right: `calc(${(100 - xPct).toFixed(2)}% + 14px)` };
}

function Plot({ ks, series, W, H, font, active, onActive, className, focus }: { ks: number[]; series: KSeries[]; W: number; H: number; font: number; active: number | null; onActive: (i: number | null) => void; className: string; focus: string }) {
  const top = Math.ceil(Math.max(...series.flatMap((s) => s.values)) * 2) / 2;
  const x = (i: number) => M.l + (i / Math.max(ks.length - 1, 1)) * (W - M.l - M.r);
  const y = (v: number) => H - M.b - (v / top) * (H - M.t - M.b);
  const ticks = Array.from({ length: Math.round(top * 2) + 1 }, (_, i) => i / 2);
  const band = (W - M.l - M.r) / Math.max(ks.length - 1, 1);
  const lead = series[0]!;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className={className} role="img" aria-label="Count error (MAPE) against number of photos, per method. Use the buttons below the chart, or hover, to read values at each k." onPointerLeave={() => onActive(null)}>
      <defs>
        <linearGradient id={`${focus}-area`} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" stopColor={lead.color} stopOpacity="0.22" />
          <stop offset="1" stopColor={lead.color} stopOpacity="0" />
        </linearGradient>
      </defs>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} stroke={t === 0 ? "var(--hairline-strong)" : "var(--grid)"} />
          <text x={M.l - 10} y={y(t) + 4} textAnchor="end" fontSize={font} fill="var(--axis)" className="tabular">
            {Math.round(t * 100)}%
          </text>
        </g>
      ))}
      {ks.map((k, i) => (
        <text key={k} x={x(i)} y={H - M.b + 20} textAnchor="middle" fontSize={font} fill={active === i ? "var(--ink)" : "var(--axis)"} className="tabular">
          k={k}
        </text>
      ))}
      <path d={`M${x(0)},${y(0)} ${lead.values.map((v, i) => `L${x(i)},${y(v)}`).join(" ")} L${x(ks.length - 1)},${y(0)}Z`} fill={`url(#${focus}-area)`} />
      {active !== null && <line x1={x(active)} x2={x(active)} y1={M.t - 6} y2={H - M.b} stroke="rgb(255 255 255 / 0.28)" strokeDasharray="3 3" />}
      {[...series].reverse().map((s) => (
        <g key={s.id} opacity={active === null || s.id === lead.id ? 1 : 0.85}>
          <polyline fill="none" stroke={s.color} strokeWidth={s.width} strokeDasharray={s.dash} strokeLinejoin="round" strokeLinecap="round" points={s.values.map((v, i) => `${x(i)},${y(v)}`).join(" ")} />
          {s.values.map((v, i) => (
            <circle key={i} cx={x(i)} cy={y(v)} r={active === i ? (s.id === lead.id ? 6 : 5) : s.id === lead.id ? 4.5 : 3.5} fill={s.color} stroke="var(--card)" strokeWidth="2" />
          ))}
        </g>
      ))}
      {ks.map((k, i) => (
        <rect key={k} x={x(i) - band / 2} y={M.t} width={band} height={H - M.t - M.b} fill="transparent" onPointerEnter={() => onActive(i)} onPointerDown={() => onActive(i)} />
      ))}
    </svg>
  );
}

export function KChart({ ks, series, note }: { ks: number[]; series: KSeries[]; note?: string }) {
  const [active, setActive] = useState<number | null>(null);
  const id = useId().replace(/:/g, "");
  const shown = active ?? null;
  const rows = shown === null ? [] : [...series].map((s) => ({ ...s, v: s.values[shown]! })).sort((a, b) => a.v - b.v);
  return (
    <div className="viz relative" data-testid="k-chart">
      <ul className="flex flex-wrap gap-x-5 gap-y-1.5 text-[0.8125rem] text-muted-foreground" aria-label="Legend">
        {series.map((s, i) => (
          <li key={s.id} className="flex items-center gap-2">
            <svg aria-hidden width="18" height="6" className="shrink-0">
              <line x1="1" x2="17" y1="3" y2="3" stroke={s.color} strokeWidth={i === 0 ? 3 : 2} strokeDasharray={s.dash} strokeLinecap="round" />
            </svg>
            <span className={i === 0 ? "font-medium text-ink" : undefined}>{s.label}</span>
          </li>
        ))}
      </ul>
      <div className="relative mt-4">
        <Plot ks={ks} series={series} W={360} H={280} font={12} active={active} onActive={setActive} className="w-full touch-pan-y sm:hidden" focus={`${id}s`} />
        <Plot ks={ks} series={series} W={760} H={330} font={11} active={active} onActive={setActive} className="hidden w-full sm:block" focus={`${id}l`} />
        {shown !== null && (
          <div
            role="status"
            data-testid="k-tooltip"
            className="glass pointer-events-none z-10 mt-2 rounded-xl p-3 text-xs sm:absolute sm:top-2 sm:mt-0 sm:w-[13.5rem]"
            style={tipPlace(shown, ks.length)}
          >
            <p className="tabular font-medium text-ink">{ks[shown]} photos</p>
            <ul className="mt-2 space-y-1">
              {rows.map((r, i) => (
                <li key={r.id} className="flex items-center justify-between gap-3">
                  <span className="flex min-w-0 items-center gap-1.5 text-ink-2">
                    <span aria-hidden className="size-2 shrink-0 rounded-full" style={{ background: r.color }} />
                    <span className={r.id === series[0]!.id ? "font-medium text-ink" : "truncate"}>{r.label}</span>
                  </span>
                  <span className={`tabular ${i === 0 ? "text-emerald" : "text-ink"}`}>{pct(r.v)}</span>
                </li>
              ))}
            </ul>
            <p className="mt-2 text-[0.6875rem] text-ink-2">Lowest first. Lower is better.</p>
          </div>
        )}
      </div>
      <div role="group" aria-label="Read values at a photo count" className="mt-3 flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-xs text-muted-foreground">Read at</span>
        {ks.map((k, i) => (
          <button
            key={k}
            type="button"
            aria-pressed={active === i}
            onClick={() => setActive(i)}
            onFocus={() => setActive(i)}
            className={`tabular rounded-full border px-2.5 py-0.5 text-xs transition-colors ${active === i ? "border-optic/60 bg-optic/15 text-ink" : "border-border text-ink-2 hover:border-hairline-strong hover:text-ink"}`}
          >
            k={k}
          </button>
        ))}
      </div>
      {note && <p className="mt-3 text-xs text-muted-foreground">{note}</p>}
    </div>
  );
}
