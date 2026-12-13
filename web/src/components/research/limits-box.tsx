import { Cite } from "@/components/cite";
import { loadSynthPooled } from "@/lib/benchmark";
import { pct, pivotA } from "@/lib/pivot-a";

/** "What CountOnce can't do yet": every line is backed by results/pivot_a_v4 or the detector-limited report. */
export function LimitsBox({ className = "", variant = "grid" }: { className?: string; variant?: "grid" | "accordion" }) {
  const at = (k: string) => pivotA.by_k[k]!.mape;
  const pooled = loadSynthPooled();
  const synth = (m: string) => pooled?.get(m)?.mape.toFixed(1);
  const part2 =
    synth("countonce-v4") && synth("baseline-max")
      ? ` Across seven synthetic domains (part 2, ${pooled?.get("countonce-v4")?.nScenes} scenes), v4 also loses to the biggest photo: ${synth("countonce-v4")}% against ${synth("baseline-max")}%.`
      : "";
  const items = [
    {
      title: "Static scenes only",
      body: "Anything that moves between photos (fruit swaying, people, vehicles) is counted twice or missed.",
    },
    {
      title: "Struggles above about 300 objects",
      body: "The two largest scenes (synthetic mango, 1150 fruit, and plum, 781) are also the ones the detector fails on, so we cannot yet say how much of the error is scale and how much is detection.",
    },
    {
      title: "Detector-limited fruit, like mango and plum",
      body: "In a probe of 25 photos per synthetic scene, the detector found 14.6% of the visible mangoes and 4.0% of the plums. When it misses that much, no amount of 3D merging can recover the count.",
      source: "results/detector_pr_domains.csv",
    },
    {
      title: "More than 10 photos is not better, yet",
      body: `In evaluation, v4 error is ${pct(at("10").co_v4_vggt!)} at 10 photos and ${pct(at("20").co_v4_vggt!)} at 20. The upload flow still uses v2 matching (${pct(at("5").co_v2_vggt!)} at 5 photos, ${pct(at("20").co_v2_vggt!)} at 20), so use 3 to 5 photos there.`,
      source: "results/pivot_a_v4/finding.json",
    },
    {
      title: "Photo order and the size of the range",
      body: "VGGT is sensitive to photo order, so shuffling the photos can change the count. The range is a sensitivity range, not a statistical guarantee, and the warnings are uncalibrated heuristics.",
    },
    {
      title: "Engine gate G-A: not yet met",
      body: `The bar we set ourselves: error at 20 photos no higher than at 10, and better than adding up or taking the biggest photo from 5 photos on. v4 fails the first (${pct(at("20").co_v4_vggt!)} against ${pct(at("10").co_v4_vggt!)}) and loses to adding up at 5 (${pct(at("5").co_v4_vggt!)} against ${pct(at("5").sum!)}).${part2}`,
      source: "results/pivot_a_v4/finding.json, results/pivot_a_v4/before_after.csv, bench/sparsecount/submissions/synth_only_pooled.csv",
    },
  ];
  if (variant === "accordion")
    return (
      <section aria-labelledby="cant-do" data-testid="limits-box" className={className}>
        <div className="flex flex-wrap items-end justify-between gap-3">
          <h3 id="cant-do" className="text-lg font-semibold tracking-[-0.02em]">
            What CountOnce can&apos;t do yet
          </h3>
          <p className="text-xs text-muted-foreground">Open any line for the evidence.</p>
        </div>
        <ul className="mt-4 grid gap-2 md:grid-cols-2">
          {items.map((i, n) => (
            <li key={i.title}>
              <details className="limit-item group h-full rounded-2xl border border-border bg-surface-1/70 open:bg-surface-1">
                <summary className="flex cursor-pointer list-none items-center gap-3 px-4 py-3.5 [&::-webkit-details-marker]:hidden">
                  <span className="tabular text-xs text-coral">0{n + 1}</span>
                  <span className="min-w-0 flex-1 text-sm font-medium text-ink">{i.title}</span>
                  <svg aria-hidden viewBox="0 0 16 16" className="size-3.5 shrink-0 text-ink-2 transition-transform group-open:rotate-45">
                    <path d="M8 3v10M3 8h10" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
                  </svg>
                </summary>
                <p className="px-4 pb-4 pl-[2.6rem] text-sm leading-relaxed text-muted-foreground">{i.body}</p>
                {i.source && <Cite files={i.source} />}
              </details>
            </li>
          ))}
        </ul>
      </section>
    );
  return (
    <section aria-labelledby="cant-do" data-testid="limits-box" className={className}>
      <p className="eyebrow !text-coral">Limits</p>
      <h2 id="cant-do" className="display-lg mt-4">
        What CountOnce can&apos;t do yet
      </h2>
      <ul className="mt-12 grid gap-px overflow-hidden rounded-[22px] border border-border bg-border sm:grid-cols-2 lg:grid-cols-3">
        {items.map((i, n) => (
          <li key={i.title} className="bg-card p-6 sm:p-7">
            <p className="tabular text-xs text-ink-2">0{n + 1}</p>
            <h3 className="mt-3 font-semibold leading-snug tracking-[-0.01em]">{i.title}</h3>
            <p className="mt-2 text-sm leading-relaxed text-muted-foreground">{i.body}</p>
            {i.source && <Cite files={i.source} />}
          </li>
        ))}
      </ul>
    </section>
  );
}
