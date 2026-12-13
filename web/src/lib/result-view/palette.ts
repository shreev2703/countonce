/** 3D workbench colours, shared by the viewer (three.js) and the HTML legend without bundling three. */
export { CONFIDENT_COLOR, LOW_CONFIDENCE_COLOR, MOVING_COLOR } from "./model";

/** Objects that landed far from any scene point (depth error). */
export const OUTLIER_COLOR = "#e879f9";
/** Confident, seen in one photo only: nothing in 3D confirmed it. */
export const SEEN_ONCE_COLOR = "#8a9bbd";
/** Confident and merged from two or more photos. */
export const MERGED_COLOR = "#34d399";
/** A single photo's detection, before merging. */
export const SIGHTING_COLOR = "#dbe6ff";
/** Refused candidates and discarded detections. */
export const REJECTED_COLOR = "#ff9f6e";
/** Kept sightlines (inliers). */
export const INLIER_COLOR = "#34d399";
/** The suggested next photo. */
export const GHOST_COLOR = "#8eaeff";
