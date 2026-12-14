import { repoLink, repoPublic } from "@/lib/site";

const ALIGNMENT_NOTE = "docs/RESULTS_FUJI.md#known-problem-window-alignment-rotation-found-2026-11-25-code-fixed-2026-11-26-rows-not-rerun";

export const PREFIX_LABEL = "Pre-fix alignment — rerun not published";

/** Marks Fuji numbers produced before the window-alignment fix. Remove once post-fix CSVs are synced. */
export function PreFixNotice({ className = "" }: { className?: string }) {
  return (
    <p
      role="note"
      className={`rounded-[6px] border border-coral/35 bg-coral/[0.07] px-3 py-2 text-sm text-foreground ${className}`}
    >
      <strong className="font-semibold">{PREFIX_LABEL}.</strong> These Fuji numbers were measured before a window
      alignment bug was fixed and are not final.
      {repoPublic() && (
        <>
          {" "}
          <a href={repoLink(ALIGNMENT_NOTE)} className="font-medium text-cobalt underline underline-offset-4">
            Read the alignment note
          </a>
          .
        </>
      )}
    </p>
  );
}
