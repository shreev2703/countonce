const ALIGNMENT_NOTE =
  "https://github.com/shreev2703/countonce/blob/main/docs/RESULTS_FUJI.md#known-problem-window-alignment-rotation-found-2026-11-25-code-fixed-2026-11-26-rows-not-rerun";

export const PREFIX_LABEL = "Pre-fix alignment — rerun not published";

/** Marks Fuji numbers produced before the window-alignment fix. Remove once post-fix CSVs are synced. */
export function PreFixNotice({ className = "" }: { className?: string }) {
  return (
    <p
      role="note"
      className={`rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-sm text-foreground ${className}`}
    >
      <strong className="font-semibold">{PREFIX_LABEL}.</strong> These Fuji numbers were measured before a window
      alignment bug was fixed and are not final.{" "}
      <a href={ALIGNMENT_NOTE} className="font-medium text-cobalt underline underline-offset-4">
        Read the alignment note
      </a>
      .
    </p>
  );
}
