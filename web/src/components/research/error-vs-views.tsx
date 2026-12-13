import { PreFixNotice } from "@/components/benchmark/prefix-notice";
import type { ErrorViews, ErrorViewsPanel } from "@/lib/benchmark";

const M = { l: 48, r: 14, t: 14, b: 42 };
const SERIES_VAR = ["--series-1", "--series-2", "--series-3", "--series-4"];

function Plot({
  panel,
  methods,
  W,
  H,
  font,
  className,
}: {
  panel: ErrorViewsPanel;
  methods: ErrorViews["methods"];
  W: number;
  H: number;
  font: number;
  className: string;
}) {
  const ks = [...new Set(panel.points.map((p) => p.k))].sort((a, b) => a - b);
  const top = Math.max(1, ...panel.points.map((p) => p.high ?? p.mae)) * 1.05;
  const x = (k: number) => {
    const i = ks.indexOf(k);
    return (
      M.l +
      (ks.length > 1
        ? (i / (ks.length - 1)) * (W - M.l - M.r)
        : (W - M.l - M.r) / 2)
    );
  };
  const y = (v: number) => H - M.b - (v / top) * (H - M.t - M.b);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * top);
  return (
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`${panel.title}: mean absolute error against number of photos, per method. Full values are in the table below.`}
        className={className}
      >
        {ticks.map((t) => (
          <g key={t}>
            <line
              x1={M.l}
              x2={W - M.r}
              y1={y(t)}
              y2={y(t)}
              stroke={t === 0 ? "var(--hairline-strong)" : "var(--grid)"}
            />
            <text
              x={M.l - 6}
              y={y(t) + 4}
              textAnchor="end"
              fontSize={font}
              fill="var(--axis)"
            >
              {t.toFixed(0)}
            </text>
          </g>
        ))}
        {ks.map((k) => (
          <text
            key={k}
            x={x(k)}
            y={H - M.b + 18}
            textAnchor="middle"
            fontSize={font}
            fill="var(--axis)"
          >
            {k}
          </text>
        ))}
        <text
          x={(M.l + W - M.r) / 2}
          y={H - 4}
          textAnchor="middle"
          fontSize={font}
          fill="var(--axis)"
        >
          photos (k)
        </text>
        {methods.map((m, i) => {
          const pts = panel.points
            .filter((p) => p.method === m.id)
            .sort((a, b) => a.k - b.k);
          if (pts.length === 0) return null;
          const color = `var(${SERIES_VAR[i % SERIES_VAR.length]})`;
          return (
            <g key={m.id}>
              {pts.length > 1 && (
                <polyline
                  fill="none"
                  stroke={color}
                  strokeWidth="2"
                  points={pts.map((p) => `${x(p.k)},${y(p.mae)}`).join(" ")}
                />
              )}
              {pts.map((p) => (
                <g key={p.k}>
                  {p.low !== null && p.high !== null && (
                    <line
                      x1={x(p.k)}
                      x2={x(p.k)}
                      y1={y(p.low)}
                      y2={y(p.high)}
                      stroke={color}
                      strokeWidth="1.5"
                      opacity="0.55"
                    />
                  )}
                  <circle cx={x(p.k)} cy={y(p.mae)} r="4" fill={color} stroke="var(--card)" strokeWidth="2" />
                </g>
              ))}
            </g>
          );
        })}
      </svg>
  );
}

/** One dataset: a phone-sized plot (larger type) and a wide one, so labels never shrink below ~11px. */
function Panel({ panel, methods }: { panel: ErrorViewsPanel; methods: ErrorViews["methods"] }) {
  return (
    <figure className="surface rounded-[22px] p-5">
      <figcaption className="text-lg font-semibold tracking-[-0.02em]">{panel.title}</figcaption>
      {panel.dataset === "fuji_sfm" && <PreFixNotice className="mt-3" />}
      <Plot panel={panel} methods={methods} W={330} H={260} font={12} className="mt-3 w-full sm:hidden" />
      <Plot panel={panel} methods={methods} W={440} H={270} font={11} className="mt-3 hidden w-full sm:block" />
    </figure>
  );
}

export function ErrorVsViews({ data }: { data: ErrorViews | null }) {
  const panels = (data?.panels ?? []).filter((p) => p.points.length > 0);
  if (!data || panels.length === 0) {
    return (
      <p className="mt-6 rounded-[22px] border border-dashed border-border p-6 text-muted-foreground">
        The error-versus-photos chart appears here once the benchmark summary
        has results to plot.
      </p>
    );
  }
  const { methods } = data;
  return (
    <div className="viz mt-6">
      <h3 className="font-display text-xl font-semibold">
        Error against number of photos
      </h3>
      <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
        Mean absolute error in fruit per tree, with the 95% confidence interval
        as a vertical bar. Lower is better.
      </p>
      <ul
        className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-sm"
        aria-label="Legend"
      >
        {methods.map((m, i) => (
          <li key={m.id} className="flex items-center gap-2">
            <span
              aria-hidden
              className="inline-block size-3 rounded-full"
              style={{
                background: `var(${SERIES_VAR[i % SERIES_VAR.length]})`,
              }}
            />
            {m.label}
          </li>
        ))}
      </ul>
      <div className="mt-4 grid gap-4 md:grid-cols-2">
        {panels.map((p) => (
          <Panel key={p.dataset} panel={p} methods={methods} />
        ))}
      </div>
      {panels
        .filter((p) => p.points.length > 0)
        .map((p) => (
          <details key={p.dataset} className="mt-4">
            <summary className="cursor-pointer text-sm font-medium text-cobalt">
              Table: {p.title}
            </summary>
            <div
              className="surface mt-2 overflow-x-auto rounded-[22px]"
              tabIndex={0}
              role="region"
              aria-label={`${p.title} values`}
            >
              <table className="tabular w-full min-w-[28rem] text-sm">
                <caption className="sr-only">
                  MAE with 95% CI by method and number of photos, {p.title}
                </caption>
                <thead>
                  <tr className="border-b border-border text-left text-muted-foreground">
                    <th scope="col" className="px-4 py-2 font-medium">
                      Method
                    </th>
                    <th
                      scope="col"
                      className="px-4 py-2 text-right font-medium"
                    >
                      Photos
                    </th>
                    <th
                      scope="col"
                      className="px-4 py-2 text-right font-medium"
                    >
                      MAE
                    </th>
                    <th
                      scope="col"
                      className="px-4 py-2 text-right font-medium"
                    >
                      95% CI
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {methods.flatMap((m) =>
                    p.points
                      .filter((pt) => pt.method === m.id)
                      .sort((a, b) => a.k - b.k)
                      .map((pt) => (
                        <tr
                          key={`${m.id}-${pt.k}`}
                          className="border-b border-border last:border-0"
                        >
                          <th
                            scope="row"
                            className="px-4 py-2 text-left font-normal"
                          >
                            {m.label}
                          </th>
                          <td className="px-4 py-2 text-right">{pt.k}</td>
                          <td className="px-4 py-2 text-right">
                            {pt.mae.toFixed(1)}
                          </td>
                          <td className="px-4 py-2 text-right">
                            {pt.low !== null && pt.high !== null
                              ? `${pt.low.toFixed(1)} to ${pt.high.toFixed(1)}`
                              : "–"}
                          </td>
                        </tr>
                      )),
                  )}
                </tbody>
              </table>
            </div>
          </details>
        ))}
    </div>
  );
}
