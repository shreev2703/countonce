"use client";

import { m } from "framer-motion";

import { objectLabel, type CameraPose } from "@/lib/result-view/model";

import { PhotoCrop } from "./photo-crop";
import { MAX_REFUSALS_SHOWN, type ObjectProof } from "@/lib/result-view/proof";

const px = (v: number | null) => (v === null ? "n/a" : `${v.toFixed(1)} px`);

/** The inspector for one object: what each camera saw, and which sightings were refused. */
export function ProofDrawer({
  proof,
  base,
  frames,
  onSelect,
  onClose,
  photoSrc,
  uvOf,
  cameras,
}: {
  proof: ObjectProof;
  base: string;
  frames: string[];
  /** Sharper photo for a view, when the scene has one; crops fall back to the thumbs. */
  photoSrc: (view: number) => string;
  /** Detection centre in image pixels. */
  uvOf: (det: string) => [number, number] | null;
  cameras: CameraPose[];
  onSelect: (id: number) => void;
  onClose: () => void;
}) {
  const thumb = (view: number, det: string, tone: "kept" | "refused") => {
    const uv = uvOf(det);
    const cam = cameras.find((c) => c.view === view);
    if (uv && cam) return <PhotoCrop src={photoSrc(view)} uv={uv} width={cam.width} height={cam.height} tone={tone} className="size-14 shrink-0 rounded-lg" />;
    // eslint-disable-next-line @next/next/no-img-element
    return <img src={`${base}/thumbs/${frames[view]}.jpg`} alt="" width={56} height={38} className="h-[38px] w-14 shrink-0 rounded-md object-cover" />;
  };
  const refused = proof.refusals.slice(0, MAX_REFUSALS_SHOWN);
  return (
    <m.section
      key={proof.id}
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ type: "spring", stiffness: 380, damping: 32 }}
      aria-label={`Proof for object ${objectLabel(proof.id)}`}
      data-testid="proof-drawer"
      className="min-w-0 p-5"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="eyebrow">Sightline proof</p>
          <h2 className="mt-1.5 text-xl font-semibold tracking-[-0.02em]">Object <span className="tabular">{objectLabel(proof.id)}</span></h2>
          <p className="text-sm text-muted-foreground" data-testid="proof-summary">
            {proof.views.length} view{proof.views.length === 1 ? "" : "s"} · mean reprojection error{" "}
            <span className="tabular-nums">{px(proof.meanErrorPx)}</span> · confidence{" "}
            <span className="tabular-nums">{proof.conf.toFixed(2)}</span>
          </p>
        </div>
        <button type="button" onClick={onClose} className="btn btn-secondary btn-sm">
          Close
        </button>
      </div>

      <h3 className="mt-4 flex items-center gap-2 text-sm font-semibold text-emerald"><span aria-hidden className="h-0.5 w-3 bg-emerald" />Kept sightings</h3>
      <ul className="mt-2 grid gap-2 @md:grid-cols-2" data-testid="proof-inliers">
        {proof.observations.map((o) => (
          <li key={o.det} className="flex items-center gap-3 rounded-xl border border-emerald/20 bg-emerald/[0.04] p-2 text-sm">
            {thumb(o.view, o.det, "kept")}
            <span>
              Photo {o.view + 1}
              <span className="block tabular-nums text-muted-foreground">{px(o.errorPx)}</span>
            </span>
          </li>
        ))}
      </ul>

      <h3 className="mt-4 flex items-center gap-2 text-sm font-semibold text-coral"><span aria-hidden className="w-3 border-t-2 border-dashed border-coral" />Refused candidates</h3>
      {refused.length === 0 ? (
        <p className="mt-1 text-sm text-muted-foreground">No sighting from another photo was compared with this object and refused.</p>
      ) : (
        <ul className="mt-2 grid gap-2 @md:grid-cols-2" data-testid="proof-refused">
          {refused.map((r) => (
            <li key={r.other} className="flex items-center gap-3 rounded-xl border border-dashed border-coral/30 bg-coral/[0.04] p-2 text-sm">
              {thumb(r.otherView, r.other, "refused")}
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
