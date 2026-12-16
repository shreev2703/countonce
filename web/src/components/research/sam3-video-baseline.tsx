import { Cite } from "@/components/cite";
import { pct } from "@/lib/pivot-a";
import { SAM3_METHODS, sam3Labels, sam3Rows } from "@/lib/sam3-video";

const pts = (x: number) => `${x >= 0 ? "+" : "-"}${Math.abs(x * 100).toFixed(1)}`;

/** Q7: SAM 3 video tracking as a baseline row on the Pivot A photo sequences (never the CountOnce method). */
export function Sam3VideoBaseline({ className = "" }: { className?: string }) {
  const rows = sam3Rows();
  return (
    <section aria-labelledby="sam3-video" className={className} data-testid="sam3-video-baseline">
      <h3 id="sam3-video" className="mt-10 font-display text-2xl font-semibold">
        A modern video tracker as a baseline: SAM 3
      </h3>
      <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
        SAM 3&apos;s video mode, with its default settings and one fruit name per scene, tracked the fruit through the same
        photos in the same order, and we counted its distinct tracks. This is a baseline, not CountOnce. It is compared
        with the final Pivot A rerun (CountGD++ detections) on one view sample per scene, so these numbers differ from
        the tables above. It finds few fruit per photo and none on the mango and plum renders. On the real trees every
        new view starts new tracks, so its count grows with the number of photos. CountOnce v4 is better at 3 and 5
        photos. At 10 and 20 the difference is within noise. At 20 photos, two scenes ran out of memory on an 8 GB GPU.
      </p>
      <div className="relative mt-4 overflow-x-auto" tabIndex={0} role="region" aria-label="SAM 3 video tracking baseline by number of photos">
        <table className="tabular w-full max-w-3xl text-xs sm:text-sm">
          <caption className="pb-1 text-left font-medium">MAPE on the scenes where SAM 3 finished (lower is better)</caption>
          <thead>
            <tr className="border-b border-border text-left">
              <th scope="col" className="py-2 pr-2 sm:pr-4">Photos (k)</th>
              {SAM3_METHODS.map((m) => (
                <th key={m} scope="col" className="py-2 pr-2 sm:pr-4">{sam3Labels[m]}</th>
              ))}
              <th scope="col" className="py-2 pr-2 sm:pr-4">v4 advantage, points (95% CI)</th>
              <th scope="col" className="py-2 pr-2 sm:pr-4">SAM 3 finished</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.k} className="border-b border-border">
                <th scope="row" className="py-2 pr-2 text-left font-medium sm:pr-4">{r.k}</th>
                {SAM3_METHODS.map((m) => {
                  const v = r.mape[m];
                  return (
                    <td key={m} className={`whitespace-nowrap py-2 pr-2 sm:pr-4 ${m === "sam3_video" ? "font-semibold" : ""}`}>
                      {v === null ? "n/a" : pct(v)}
                    </td>
                  );
                })}
                <td className="whitespace-nowrap py-2 pr-2 sm:pr-4">
                  {pts(r.v4.mean_advantage)} [{pts(r.v4.ci95[0])}, {pts(r.v4.ci95[1])}]
                </td>
                <td className="whitespace-nowrap py-2 pr-2 sm:pr-4">
                  {r.finished} of {r.units}
                  {r.failed > 0 ? " (out of memory)" : ""}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 max-w-2xl text-xs text-muted-foreground">
        A positive advantage means CountOnce v4 had the lower error. CountVid was not run.
      </p>
      <Cite files="results/sam3_video/finding.json, results/sam3_video/per_unit.csv, configs/sam3_video_q7.yaml" />
    </section>
  );
}
