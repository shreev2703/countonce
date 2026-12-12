/**
 * Demo asset manifest (`web/public/demo/<scene>/manifest.json`), written by
 * `scripts/build_demo.py` (countonce/export/demo.py). Versions must match the backend:
 * `SUPPORTED_VERSIONS` from result.ts, the `CPC1` point format below.
 */
import { z } from "zod";
import { SUPPORTED_VERSIONS } from "./result";
import { POINTS_FORMAT_VERSION } from "./points";

export { parsePoints, POINTS_FORMAT_VERSION, POINTS_HEADER_BYTES } from "./points";

export const DEMO_FORMAT_VERSION = "1";

export const DemoManifest = z.strictObject({
  demo_format_version: z.literal(DEMO_FORMAT_VERSION),
  // Stored demo assets keep the version they were built at; parseResult upgrades them on load.
  schema_version: z.enum(SUPPORTED_VERSIONS),
  points_format_version: z.literal(POINTS_FORMAT_VERSION),
  scene_id: z.string(),
  label: z.string(),
  prompt: z.string(),
  count: z.number().int().min(0),
  gt_count: z.number().int().nullable(),
  n_points: z.number().int().min(0),
  frames: z.array(z.string()),
  files: z.record(z.string(), z.string().regex(/^[0-9a-f]{64}$/)),
});


export const EvidenceFile = z.strictObject({
  // Stored demo assets keep the version they were built at; parseResult upgrades them on load.
  schema_version: z.enum(SUPPORTED_VERSIONS),
  scene_id: z.string(),
  evidence: z.array(
    z.strictObject({
      det_a: z.string(),
      det_b: z.string(),
      dist_3d_norm: z.number(),
      reproj_error_px: z.number(),
      appearance_sim: z.number(),
      match_prob: z.number(),
      merged: z.boolean(),
      reason: z.string(),
    }),
  ),
});

/** `comparison.json`: Sum/Max/Median/Tracking on the same photos as the demo (build_demo.py). */
export const ComparisonFile = z.strictObject({
  schema: z.literal("comparison/1"),
  scene_id: z.string(),
  n_photos: z.number().int().min(1),
  per_photo_counts: z.array(z.number().int().min(0)),
  score_threshold: z.number(),
  nms_iou: z.number(),
  hand_count: z.number().int().nullable(),
  countonce: z.number().int().min(0),
  methods: z.strictObject({
    sum: z.number().min(0),
    max: z.number().min(0),
    median: z.number().min(0),
    tracking: z.number().min(0),
  }),
  /** 0-based photos that show a calibration marker rather than the subject (contracts/README.md). */
  marker_photos: z.array(z.number().int().min(0)).optional(),
  note: z.string(),
});
export type Comparison = z.infer<typeof ComparisonFile>;
