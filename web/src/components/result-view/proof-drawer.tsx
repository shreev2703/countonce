"use client";

import { m } from "framer-motion";

import { objectLabel } from "@/lib/result-view/model";
import { MAX_REFUSALS_SHOWN, type ObjectProof } from "@/lib/result-view/proof";

const px = (v: number | null) => (v === null ? "n/a" : `${v.toFixed(1)} px`);

/** The inspector for one object: what each camera saw, and which sightings were refused. */
export function ProofDrawer({
  proof,
  base,
  frames,
  onSelect,
  onClose,
}: {
  proof: ObjectProof;
  base: string;
  frames: string[];
  onSelect: (id: number) => void;
  onClose: () => void;
}) {
  const thumb = (view: number) => (
    // eslint-disable-next-line @next/next/no-img-element
    <img src={`${base}/thumbs/${frames[view]}.jpg`} alt="" width={56} height={38} className="h-[38px] w-14 shrink-0 rounded-md object-cover" />
  );
  const refused = proof.refusals.slice(0, MAX_REFUSALS_SHOWN);
  return (
    <m.section
      key={proof.id}
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ type: "spring", stiffness: 380, damping: 32 }}
      aria-label={`Proof for object ${objectLabel(proof.id)}`}
      data-testid="proof-drawer"
      className="surface min-w-0 rounded-[22px] p-4 sm:p-5"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="font-display text-xl font-semibold">Object {objectLabel(proof.id)}</h2>
          <p className="text-sm text-muted-foreground" data-testid="proof-summary">
            {proof.views.length} view{proof.views.length === 1 ? "" : "s"} · mean reprojection error{" "}
            <span className="tabular-nums">{px(proof.meanErrorPx)}</span> · confidence{" "}
            <span className="tabular-nums">{proof.conf.toFixed(2)}</span>
          </p>
        </div>
        <button type="button" onClick={onClose} className="rounded-full border border-border bg-white px-3 py-1 text-sm hover:border-foreground/30">
          Close
        </button>
      </div>

      <h3 className="mt-4 text-sm font-semibold text-cobalt">Kept sightings</h3>
      <ul className="mt-2 grid gap-2 sm:grid-cols-2" data-testid="proof-inliers">
        {proof.observations.map((o) => (
          <li key={o.det} className="flex items-center gap-3 rounded-xl border border-border p-2 text-sm">
            {thumb(o.view)}
            <span>
              Photo {o.view + 1}
              <span className="block tabular-nums text-muted-foreground">{px(o.errorPx)}</span>
            </span>
          </li>
        ))}
      </ul>

      <h3 className="mt-4 text-sm font-semibold text-status-rejected">Refused candidates</h3>
      {refused.length === 0 ? (
        <p className="mt-1 text-sm text-muted-foreground">No sighting from another photo was compared with this object and refused.</p>
      ) : (
        <ul className="mt-2 grid gap-2 sm:grid-cols-2" data-testid="proof-refused">
          {refused.map((r) => (
            <li key={r.other} className="flex items-center gap-3 rounded-xl border border-dashed border-border p-2 text-sm">
              {thumb(r.otherView)}
              <span>
                Photo {r.otherView + 1} · <span className="tabular-nums">{r.reprojectionPx.toFixed(1)} px</span>
                <span className="block text-muted-foreground">
                  {r.reason === "above_threshold" ? "too far to match" : r.reason.replaceAll("_", " ")}
                  {r.otherObject !== null && (
                    <>
                      , counted as{" "}
                      <button type="button" onClick={() => onSelect(r.otherObject!)} className="font-medium text-cobalt underline underline-offset-2">
                        {objectLabel(r.otherObject)}
                      </button>
                    </>
                  )}
                </span>
              </span>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-3 text-xs text-muted-foreground">
        Kept errors are recomputed in your browser: the 3D position projected with each stored camera, against the
        detection centre. Refused errors are the values recorded in result.json.
      </p>
    </m.section>
  );
}
