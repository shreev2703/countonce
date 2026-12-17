/**
 * Optional per-photo detection boxes from the GPU worker (`frame_boxes` beside the result when the
 * request sets `"frame_boxes": true`; `frame_boxes_payload` in deploy/modal_worker.py). Boxes are
 * [x0, y0, x1, y1] fractions of the uploaded photo, so they scale to any rendered size.
 *
 * This is a display aid only: parsing is lenient, and anything unreadable yields `null` (no
 * overlay) rather than failing the count.
 */
import { z } from "zod";

const unit = z.number().min(0).max(1);

const FrameBox = z.object({
  id: z.string(),
  photo: z.number().int().min(0),
  box: z.tuple([unit, unit, unit, unit]),
  score: z.number().min(0).max(1).optional(),
  kept: z.boolean(),
  object: z.number().int().nullable().optional(),
  status: z.string(),
  reason: z.string().nullable().optional(),
});

const FrameBoxesSchema = z.object({
  version: z.literal(1),
  photos_used: z.array(z.number().int().min(0)).default([]),
  truncated: z.boolean().default(false),
  boxes: z.array(FrameBox),
});

export type FrameBox = z.infer<typeof FrameBox>;
export type FrameBoxes = z.infer<typeof FrameBoxesSchema>;

export function parseFrameBoxes(raw: unknown): FrameBoxes | null {
  if (raw === undefined || raw === null) return null;
  const r = FrameBoxesSchema.safeParse(raw);
  return r.success ? r.data : null;
}

/** Boxes for one uploaded photo, excluded ones first so counted boxes paint on top of them. */
export function boxesForPhoto(fb: FrameBoxes, photo: number): FrameBox[] {
  return fb.boxes.filter((b) => b.photo === photo).sort((a, b) => Number(a.kept) - Number(b.kept));
}

/** True for a box the user's "Do not count" list removed (as opposed to one the 3D merge refused). */
export function isUserExcluded(b: FrameBox): boolean {
  return b.reason === "matches_exclusion";
}

/** Plain-language reason a detection was left out. */
export function excludedReason(b: FrameBox, exclusions: string[] = []): string {
  switch (b.reason) {
    case "matches_exclusion":
      return exclusions.length ? `looks more like ${exclusions.join(" or ")}` : "matches something you excluded";
    case "low_conf":
      return "too uncertain in 3D";
    case "privacy_mask":
      return "inside a blurred face or plate";
    case "too_few_pixels":
      return "too small to place in 3D";
    case "outside_recon":
      return "outside the reconstructed scene";
    case "no_xyz":
      return "could not be placed in 3D";
    case "hallucination":
      return "seen in only one photo, not confirmed by the others";
    default:
      return b.reason ? b.reason.replaceAll("_", " ") : "not counted";
  }
}
