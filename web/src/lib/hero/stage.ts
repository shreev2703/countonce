/**
 * Server-side payload for the home page's interactive proof stage, all from one committed demo
 * run (`public/demo/fruitnerf-tree-01/`). Floats are rounded so the payload stays small; nothing is
 * recomputed beyond what the demo workbench itself derives in the browser (lib/result-view/proof).
 */
import { loadDemoSceneServer } from "@/lib/result-view/demo-server";
import { buildCameras, buildDetections, type CameraPose, type Detection } from "@/lib/result-view/model";
import { buildProofs, MAX_REFUSALS_SHOWN, photoCounts, type ObjectProof } from "@/lib/result-view/proof";
import type { MarkersDoc } from "@/lib/schemas/result";

/** The one committed demo run the home page is built from. */
export const HERO_SCENE = "fruitnerf-tree-01";

export type PickKind = "merged" | "refused" | "dense";

export interface StagePick {
  kind: PickKind;
  id: number;
  label: string;
  detail: string;
}

export interface StageData {
  sceneId: string;
  base: string;
  /** Folder of the 1024 px photos (scripts/export-demo-photos.mjs), or null to use the thumbs. */
  photoBase: string | null;
  frames: string[];
  cameras: CameraPose[];
  markers: MarkersDoc["markers"];
  sightings: Detection[];
  proofs: Record<number, ObjectProof>;
  /** Detection centre in image pixels, for every detection a proof refers to. */
  uv: Record<string, [number, number]>;
  picks: StagePick[];
  counts: { photos: number; sightings: number; unique: number; merged: number; hand: number | null; sum: number; max: number };
}

const r4 = (v: number) => Math.round(v * 1e4) / 1e4;
const v3 = (v: readonly number[]) => [r4(v[0]!), r4(v[1]!), r4(v[2]!)] as [number, number, number];

export function loadStageData(): StageData {
  const scene = loadDemoSceneServer(HERO_SCENE);
  const { result, comparison, manifest } = scene;
  const proofMap = buildProofs(result);
  const detections = buildDetections(result);
  const counts = photoCounts(result, comparison, manifest.gt_count);
  const markers = scene.markers.markers;

  const proofs: Record<number, ObjectProof> = {};
  const uvIds = new Set<string>();
  for (const [id, p] of proofMap) {
    const refusals = p.refusals.slice(0, MAX_REFUSALS_SHOWN).map((r) => ({ ...r, otherXyz: r.otherXyz && v3(r.otherXyz), reprojectionPx: r4(r.reprojectionPx) }));
    proofs[id] = {
      ...p,
      centroid: v3(p.centroid),
      observations: p.observations.map((o) => ({ ...o, errorPx: o.errorPx === null ? null : r4(o.errorPx) })),
      maxErrorPx: p.maxErrorPx === null ? null : r4(p.maxErrorPx),
      meanErrorPx: p.meanErrorPx === null ? null : r4(p.meanErrorPx),
      conf: r4(p.conf),
      refusals,
    };
    for (const o of p.observations) uvIds.add(o.det);
    for (const r of refusals) uvIds.add(r.other);
  }
  const uv: Record<string, [number, number]> = {};
  for (const d of detections) if (d.uv && uvIds.has(d.id)) uv[d.id] = [Math.round(d.uv[0] * 10) / 10, Math.round(d.uv[1] * 10) / 10];

  // Curated starting points, each chosen by a rule over the run's own data.
  const all = [...proofMap.values()];
  const merged = all
    .filter((p) => p.views.length >= 2)
    // Prefer a merge whose closest refused rival is a near miss: both kinds of sightline, close together.
    .sort((a, b) => (a.refusals[0]?.reprojectionPx ?? 1e9) - (b.refusals[0]?.reprojectionPx ?? 1e9) || (a.meanErrorPx ?? 1e9) - (b.meanErrorPx ?? 1e9))[0];
  const refused = all.filter((p) => p.refusals.length).sort((a, b) => a.refusals[0]!.reprojectionPx - b.refusals[0]!.reprojectionPx)[0];
  // Densest canopy: most other objects within a tenth of the scene's spread.
  const xyz = markers.map((m) => m.xyz);
  const spread = Math.max(...[0, 1, 2].map((k) => Math.max(...xyz.map((p) => p[k]!)) - Math.min(...xyz.map((p) => p[k]!))));
  const near = (a: number[], b: number[]) => Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!) < spread * 0.1;
  const dense = markers
    .map((m) => ({ id: m.id, n: xyz.filter((p) => near(p, m.xyz)).length - 1 }))
    .filter((d) => d.id !== merged?.id && d.id !== refused?.id)
    .sort((a, b) => b.n - a.n)[0];
  const picks: StagePick[] = [];
  if (merged)
    picks.push({ kind: "merged", id: merged.id, label: `Merged across ${merged.views.length} views`, detail: `${merged.meanErrorPx?.toFixed(1) ?? "n/a"} px mean error` });
  if (refused)
    picks.push({ kind: "refused", id: refused.id, label: "Rejected outlier", detail: `refused at ${refused.refusals[0]!.reprojectionPx.toFixed(1)} px` });
  if (dense) picks.push({ kind: "dense", id: dense.id, label: "Dense canopy cluster", detail: `${dense.n} objects close by` });

  const sightings = detections
    .filter((d) => d.objectId !== null)
    .map((d) => ({ ...d, xyz: d.xyz && v3(d.xyz), uv: d.uv && ([Math.round(d.uv[0] * 10) / 10, Math.round(d.uv[1] * 10) / 10] as [number, number]) }));
  const nSightings = result.instances.reduce((n, i) => n + i.members.length, 0);
  return {
    sceneId: HERO_SCENE,
    base: scene.base,
    photoBase: scene.photoBase ?? null,
    frames: manifest.frames,
    cameras: buildCameras(result).map((c) => ({ ...c, center: v3(c.center), forward: v3(c.forward), up: v3(c.up) })),
    markers: markers.map((m) => ({ ...m, xyz: v3(m.xyz), size: r4(m.size), conf: r4(m.conf) })),
    sightings,
    proofs,
    uv,
    picks,
    counts: {
      photos: manifest.frames.length,
      sightings: nSightings,
      unique: result.instances.length,
      merged: nSightings - result.instances.length,
      hand: counts.hand,
      sum: counts.perPhoto.reduce((a, b) => a + b, 0),
      max: Math.max(...counts.perPhoto),
    },
  };
}
