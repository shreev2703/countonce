"use client";

import { useState } from "react";

import { TRACKING_METHODS, heatShade, pct, sceneLabel, type HeatRow } from "@/lib/pivot-a";

const LABELS: Record<string, string> = {
  sum: "Sum",
  max: "Max",
  median: "Median",
  tracking: "Tracking",
  co_v2_vggt: "CountOnce v2",
  co_v4_vggt: "CountOnce v4",
};

/** Scene x k heatmap of count error (MAPE) for one method at a time; hover or focus a cell to compare all five. */
export function PivotHeatmap({ rows }: { rows: HeatRow[] }) {
  const [method, setMethod] = useState<string>("co_v4_vggt");
  const [active, setActive] = useState<{ scene: string; k: number } | null>(null);
  const scenes = [...new Set(rows.map((r) => r.scene))];
  const ks = [...new Set(rows.map((r) => r.k))].sort((a, b) => a - b);
  const cell = (scene: string, k: number) => rows.find((r) => r.scene === scene && r.k === k);
  const shown = active ? cell(active.scene, active.k) : undefined;

  return (
    <div data-testid="pivot-heatmap" className="mt-6">
      <fieldset className="flex flex-wrap gap-2">
        <legend className="mb-2 text-sm text-muted-foreground">Method shown in the cells</legend>
        {TRACKING_METHODS.map((m) => (
          <label
            key={m}
            className={`inline-flex h-9 cursor-pointer items-center rounded-[4px] border px-4 text-sm has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-cobalt ${
              method === m ? "border-transparent bg-ink text-ground" : "border-border text-muted-foreground hover:text-foreground"
            }`}
          >
            <input
              type="radio"
              name="heat-method"
              value={m}
              checked={method === m}
              onChange={() => setMethod(m)}
              className="sr-only"
              data-testid={`heat-method-${m}`}
            />
            {LABELS[m]}
          </label>
        ))}
      </fieldset>

      <div className="mt-4 overflow-x-auto" tabIndex={0} role="region" aria-label="Error heatmap by scene and number of views">
        <div className="grid max-w-3xl gap-1" style={{ gridTemplateColumns: `minmax(5.5rem, 9rem) repeat(${ks.length}, minmax(0, 1fr))` }}>
          <span />
          {ks.map((k) => (
            <span key={k} className="pb-1 text-center text-xs text-muted-foreground">
              k={k}
            </span>
          ))}
          {scenes.map((s) => (
            <div key={s} className="contents">
              <span className="self-center pr-2 text-sm capitalize">{sceneLabel(s)}</span>
              {ks.map((k) => {
                const c = cell(s, k);
                if (!c) return <span key={k} />;
                const v = c.mape[method]!;
                const { bg, dark } = heatShade(v);
                const on = active?.scene === s && active.k === k;
                return (
                  <button
                    key={k}
                    type="button"
                    data-testid={`heat-${s}-${k}`}
                    onMouseEnter={() => setActive({ scene: s, k })}
                    onFocus={() => setActive({ scene: s, k })}
                    onMouseLeave={() => setActive(null)}
                    onBlur={() => setActive(null)}
                    style={{ backgroundColor: bg }}
                    aria-label={`${sceneLabel(s)}, ${k} views, ${LABELS[method]}: ${pct(v)} error`}
                    className={`tabular h-9 rounded text-xs font-medium focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-cobalt ${
                      dark ? "text-[#f4f6fa]" : "text-[#05070d]"
                    } ${on ? "ring-2 ring-ink" : ""}`}
                  >
                    {pct(v)}
                  </button>
                );
              })}
            </div>
          ))}
        </div>
      </div>

      <div className="mt-3 min-h-24 max-w-3xl rounded-[6px] border border-border bg-card p-3 text-sm" aria-live="polite" data-testid="heat-detail">
        {shown ? (
          <>
            <p className="font-medium capitalize">
              {sceneLabel(shown.scene)}, {shown.k} views <span className="font-normal text-muted-foreground">(hand count {shown.gt})</span>
            </p>
            <ul className="tabular mt-1 flex flex-wrap gap-x-5 gap-y-1">
              {TRACKING_METHODS.map((m) => (
                <li key={m} className={Math.min(...TRACKING_METHODS.map((o) => shown.mape[o]!)) === shown.mape[m] ? "font-semibold" : ""}>
                  {LABELS[m]} {pct(shown.mape[m]!)}
                </li>
              ))}
            </ul>
          </>
        ) : (
          <p className="text-muted-foreground">Hover or focus a cell to compare all six methods on that scene. Cells show count error (MAPE); lower and darker is better. Brightest is 100% or more.</p>
        )}
      </div>

      <details className="mt-3 max-w-3xl">
        <summary className="cursor-pointer text-sm font-medium text-cobalt">Show as a table</summary>
        <div className="mt-2 overflow-x-auto" tabIndex={0} role="region" aria-label="Error by scene, views and method (table)">
          <table className="tabular w-full text-xs">
            <thead>
              <tr className="border-b border-border text-left">
                <th scope="col" className="py-2 pr-3">Scene</th>
                <th scope="col" className="py-2 pr-3">k</th>
                {TRACKING_METHODS.map((m) => (
                  <th key={m} scope="col" className="py-2 pr-3">{LABELS[m]}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={`${r.scene}-${r.k}`} className="border-b border-border">
                  <th scope="row" className="py-1.5 pr-3 text-left font-normal capitalize">{sceneLabel(r.scene)}</th>
                  <td className="py-1.5 pr-3">{r.k}</td>
                  {TRACKING_METHODS.map((m) => (
                    <td key={m} className="py-1.5 pr-3">{pct(r.mape[m]!)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
