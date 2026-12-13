/** Small corner key for the 3D view: what each dot and ring means. */
export function Legend({ hasOutliers, rays = false }: { hasOutliers: boolean; rays?: boolean }) {
  const item = "flex items-center gap-1.5";
  const dot = "inline-block h-2.5 w-2.5 shrink-0 rounded-full";
  return (
    <div
      role="group"
      aria-label="Legend"
      data-testid="viewer-legend"
      className="glass pointer-events-none absolute bottom-16 left-3 z-10 flex flex-col gap-1 rounded-xl px-2.5 py-2 text-xs"
    >
      <span className={item}>
        <span aria-hidden className={dot} style={{ background: "#fbbf24" }} />
        Detection in one photo
      </span>
      <span className={item}>
        <span aria-hidden className={`${dot} border-2`} style={{ borderColor: "#2546f0", background: "rgba(37,70,240,0.25)" }} />
        Merged object
      </span>
      <span className={item}>
        <span aria-hidden className={dot} style={{ background: "#64748b" }} />
        Seen once
      </span>
      <span className={item}>
        <span aria-hidden className={dot} style={{ background: "#dc2626", opacity: 0.5 }} />
        Discarded
      </span>
      {rays && (
        <>
          <span className={item}>
            <span aria-hidden className="inline-block h-0.5 w-2.5 shrink-0" style={{ background: "#2546f0" }} />
            Kept sightline
          </span>
          <span className={item}>
            <span aria-hidden className="inline-block w-2.5 shrink-0 border-t-2 border-dashed" style={{ borderColor: "#dc2626" }} />
            Refused candidate
          </span>
        </>
      )}
      {hasOutliers && (
        <span className={item}>
          <span aria-hidden className={dot} style={{ background: "#d946ef" }} />
          Wrong place (depth error)
        </span>
      )}
    </div>
  );
}
