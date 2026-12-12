import { pct, pivotA } from "@/lib/pivot-a";

/** "What CountOnce can't do yet": every line is backed by results/pivot_a or the detector-limited report. */
export function LimitsBox({ className = "" }: { className?: string }) {
  const k10 = pivotA.by_k["10"]!;
  const k20 = pivotA.by_k["20"]!;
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
      body: "The detector finds only a few percent of the fruit in a photo (mango 5.3%, plum 2.9% at best-photo recall). When it misses that much, no amount of 3D merging can recover the count.",
    },
    {
      title: "More than 10 photos is not better, yet",
      body: `At 20 views CountOnce v2 is worse than simply taking the biggest photo (${pct(k20.mape.co_v2_vggt!)} vs ${pct(k20.mape.max!)} error), and at 10 views the advantage is not statistically clear (${pct(k10.mape.co_v2_vggt!)} vs ${pct(k10.mape.max!)}). A fix is planned but has not been verified, so use 3 to 5 photos for now.`,
    },
    {
      title: "Photo order and the size of the range",
      body: "VGGT is sensitive to photo order, so shuffling the photos can change the count. The range is a sensitivity range, not a statistical guarantee, and the warnings are uncalibrated heuristics.",
    },
  ];
  return (
    <section
      aria-labelledby="cant-do"
      data-testid="limits-box"
      className={`rounded-[22px] border border-status-rejected/40 bg-status-rejected/5 p-6 sm:p-8 ${className}`}
    >
      <h2 id="cant-do" className="font-display text-3xl font-semibold">
        What CountOnce can&apos;t do yet
      </h2>
      <ul className="mt-6 grid gap-6 md:grid-cols-2">
        {items.map((i) => (
          <li key={i.title}>
            <h3 className="font-semibold">{i.title}</h3>
            <p className="mt-1 text-sm text-muted-foreground">{i.body}</p>
          </li>
        ))}
      </ul>
    </section>
  );
}
