/**
 * Pure helpers behind the proof workbench: reprojection, refused candidates, the failure-autopsy
 * lenses, the photo-count restriction, deep links and exports. Everything is derived from the
 * committed `result.json` / `comparison.json` of a scene; nothing here reruns the pipeline.
 */
import type { Comparison } from "@/lib/schemas/demo";
import type { Result } from "@/lib/schemas/result";

import type { CameraPose } from "./model";

type Vec3 = [number, number, number];

/** Project a world point with a scene camera (`x_cam = R X + t`, pinhole). Null behind the camera. */
export function projectPoint(cam: Result["cameras"][number], X: readonly number[]): [number, number] | null {
  const E = cam.extrinsics;
  const c = [0, 1, 2].map((i) => [0, 1, 2].reduce((s, j) => s + (E[i]?.[j] ?? 0) * (X[j] ?? 0), E[i]?.[3] ?? 0));
  if ((c[2] ?? 0) <= 0) return null;
  const K = cam.intrinsics;
  return [(K[0]?.[0] ?? 0) * (c[0]! / c[2]!) + (K[0]?.[2] ?? 0), (K[1]?.[1] ?? 0) * (c[1]! / c[2]!) + (K[1]?.[2] ?? 0)];
}

export interface Observation {
  det: string;
  view: number;
  /** Pixel distance between the object's projected 3D position and the detection centre. */
  errorPx: number | null;
}

export interface Refusal {
  /** The member of the object that was compared. */
  det: string;
  /** The sighting that was refused. */
  other: string;
  otherView: number;
  otherXyz: Vec3 | null;
  /** Object the refused sighting ended up in, if any. */
  otherObject: number | null;
  /** Recorded in `result.json` `match_evidence`. */
  reprojectionPx: number;
  reason: string;
}

export interface ObjectProof {
  id: number;
  centroid: Vec3;
  views: number[];
  conf: number;
  observations: Observation[];
  maxErrorPx: number | null;
  meanErrorPx: number | null;
  /** Refused candidates, best (lowest recorded reprojection error) first. */
  refusals: Refusal[];
}

export const MAX_REFUSALS_SHOWN = 3;

export function buildProofs(result: Result): Map<number, ObjectProof> {
  const det = new Map(result.detections.map((d) => [d.id, d]));
  const cam = new Map(result.cameras.map((c) => [c.view, c]));
  const owner = new Map<string, number>();
  for (const i of result.instances) for (const m of i.members) owner.set(m, i.id);

  const refusals = new Map<number, Refusal[]>();
  for (const e of result.match_evidence) {
    if (e.merged) continue;
    for (const [mine, theirs] of [[e.det_a, e.det_b], [e.det_b, e.det_a]] as const) {
      const obj = owner.get(mine);
      const other = det.get(theirs);
      if (obj === undefined || !other || owner.get(theirs) === obj) continue;
      const list = refusals.get(obj) ?? [];
      list.push({
        det: mine,
        other: theirs,
        otherView: other.view,
        otherXyz: (other.xyz as Vec3 | null | undefined) ?? null,
        otherObject: owner.get(theirs) ?? null,
        reprojectionPx: e.reproj_error_px,
        reason: e.reason,
      });
      refusals.set(obj, list);
    }
  }

  const out = new Map<number, ObjectProof>();
  for (const i of result.instances) {
    const observations: Observation[] = i.members.map((id) => {
      const d = det.get(id);
      const view = d?.view ?? Number(id.split(":")[0]);
      const c = cam.get(view);
      const uv = c ? projectPoint(c, i.xyz) : null;
      return { det: id, view, errorPx: uv && d?.uv ? Math.hypot(uv[0] - d.uv[0], uv[1] - d.uv[1]) : null };
    });
    const errs = observations.flatMap((o) => (o.errorPx === null ? [] : [o.errorPx]));
    out.set(i.id, {
      id: i.id,
      centroid: [...i.xyz] as Vec3,
      views: [...new Set(observations.map((o) => o.view))].sort((a, b) => a - b),
      conf: i.conf,
      observations,
      maxErrorPx: errs.length ? Math.max(...errs) : null,
      meanErrorPx: errs.length ? errs.reduce((a, b) => a + b, 0) / errs.length : null,
      refusals: (refusals.get(i.id) ?? []).sort((a, b) => a.reprojectionPx - b.reprojectionPx),
    });
  }
  return out;
}

export function quantile(values: number[], q: number): number {
  if (!values.length) return 0;
  const s = [...values].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.ceil(q * s.length) - 1))]!;
}

export const LENSES = ["all", "uncertain", "merged", "single", "split"] as const;
export type Lens = (typeof LENSES)[number];

export interface Autopsy {
  ids: Record<Lens, number[]>;
  /** Thresholds, derived from this scene's own distribution, shown next to the filter. */
  confCut: number;
  errorCut: number;
  acceptedPairCut: number;
}

/**
 * The failure lenses. Thresholds come from the scene itself:
 * uncertain = confidence in the lowest quarter; split = a refused candidate matched at least as well
 * as the worst accepted pair, or a member above the 95th percentile of reprojection error.
 */
export function autopsy(result: Result, proofs: Map<number, ObjectProof>): Autopsy {
  const all = [...proofs.values()];
  const confCut = quantile(all.map((p) => p.conf), 0.25);
  const errorCut = quantile(all.flatMap((p) => p.observations.flatMap((o) => (o.errorPx === null ? [] : [o.errorPx]))), 0.95);
  const accepted = result.match_evidence.filter((e) => e.merged).map((e) => e.reproj_error_px);
  const acceptedPairCut = accepted.length ? Math.max(...accepted) : 0;
  const pick = (f: (p: ObjectProof) => boolean) => all.filter(f).map((p) => p.id);
  return {
    confCut,
    errorCut,
    acceptedPairCut,
    ids: {
      all: all.map((p) => p.id),
      uncertain: pick((p) => p.conf <= confCut),
      merged: pick((p) => p.views.length >= 2),
      single: pick((p) => p.views.length === 1),
      split: pick(
        (p) =>
          (p.refusals[0] !== undefined && p.refusals[0].reprojectionPx <= acceptedPairCut) ||
          (p.views.length >= 2 && (p.maxErrorPx ?? 0) > errorCut),
      ),
    },
  };
}

export interface PhotoCounts {
  /** Detections per photo, the input to Sum and Max. */
  perPhoto: number[];
  source: string;
  hand: number | null;
}

export function photoCounts(result: Result, comparison: Comparison | null, gt: number | null): PhotoCounts {
  if (comparison) return { perPhoto: comparison.per_photo_counts, source: "comparison.json", hand: comparison.hand_count };
  const perPhoto = result.cameras.map((c) => result.detections.filter((d) => d.view === c.view && result.detection_status[d.id] !== "rejected").length);
  return { perPhoto, source: "result.json", hand: gt };
}

/** Objects with at least one member in the first `k` photos of the full solution. */
export function seenByFirst(proofs: Map<number, ObjectProof>, k: number): Set<number> {
  return new Set([...proofs.values()].filter((p) => p.views.some((v) => v < k)).map((p) => p.id));
}

export function countsAt(counts: PhotoCounts, proofs: Map<number, ObjectProof>, k: number) {
  const first = counts.perPhoto.slice(0, k);
  return {
    countonce: seenByFirst(proofs, k).size,
    sum: first.reduce((a, b) => a + b, 0),
    max: first.length ? Math.max(...first) : 0,
    hand: counts.hand,
  };
}

export interface DeepLink {
  obj: number | null;
  k: number | null;
  rays: boolean;
  lens: Lens;
  ghost: boolean;
}

/** `?obj=` is the 1-based number shown on screen (`#n`); internally ids are 0-based. */
export function parseDeepLink(search: string, nViews: number, ids: number[]): DeepLink {
  const q = new URLSearchParams(search);
  const int = (name: string) => {
    const v = q.get(name);
    return v !== null && /^\d+$/.test(v) ? Number(v) : null;
  };
  const obj = int("obj");
  const k = int("k");
  const lens = q.get("lens") as Lens | null;
  return {
    obj: obj !== null && ids.includes(obj - 1) ? obj - 1 : null,
    k: k !== null && k >= 1 && k <= nViews ? k : null,
    rays: q.get("rays") !== "0",
    lens: lens && LENSES.includes(lens) ? lens : "all",
    ghost: q.get("ghost") === "1",
  };
}

export function formatDeepLink(s: DeepLink, nViews: number): string {
  const q = new URLSearchParams();
  if (s.obj !== null) q.set("obj", String(s.obj + 1));
  if (s.k !== null && s.k < nViews) q.set("k", String(s.k));
  if (!s.rays) q.set("rays", "0");
  else if (s.obj !== null) q.set("rays", "1");
  if (s.lens !== "all") q.set("lens", s.lens);
  if (s.ghost) q.set("ghost", "1");
  const str = q.toString();
  return str ? `?${str}` : "";
}

export function objectsCsv(proofs: Map<number, ObjectProof>, result: Result, a: Autopsy): string {
  const head = "object,x,y,z,size,n_views,confidence,mean_reproj_px,max_reproj_px,refused_candidates,lenses";
  const f = (v: number | null) => (v === null ? "" : v.toFixed(3));
  const rows = result.instances.map((i) => {
    const p = proofs.get(i.id)!;
    const lenses = LENSES.filter((l) => l !== "all" && a.ids[l].includes(i.id)).join(" ");
    return [i.id + 1, ...i.xyz, i.size, i.n_views, i.conf, f(p.meanErrorPx), f(p.maxErrorPx), p.refusals.length, lenses].join(",");
  });
  return [head, ...rows].join("\n") + "\n";
}

/**
 * COCO JSON of the kept detections. The pipeline stores a centre and a 3D size, not 2D boxes, so
 * each box is the square that size projects to; `info` says so.
 */
export function cocoJson(sceneId: string, result: Result, cameras: CameraPose[], frames: string[]): string {
  const cam = new Map(cameras.map((c) => [c.view, c]));
  const rawCam = new Map(result.cameras.map((c) => [c.view, c]));
  const owner = new Map<string, number>();
  for (const i of result.instances) for (const m of i.members) owner.set(m, i.id);
  const images = cameras.map((c) => ({ id: c.view + 1, file_name: `${frames[c.view] ?? `frame_${c.view}`}.jpg`, width: c.width, height: c.height }));
  const annotations = result.detections.flatMap((d) => {
    const c = cam.get(d.view);
    const raw = rawCam.get(d.view);
    const obj = owner.get(d.id);
    if (!c || !raw || !d.uv || !d.xyz || !d.size || obj === undefined) return [];
    const E = raw.extrinsics;
    const depth = [0, 1, 2].reduce((s, j) => s + (E[2]?.[j] ?? 0) * d.xyz![j]!, E[2]?.[3] ?? 0);
    if (depth <= 0) return [];
    const side = (c.fx * d.size) / depth;
    const bbox = [d.uv[0] - side / 2, d.uv[1] - side / 2, side, side].map((v) => Math.round(v * 100) / 100);
    return [{ image_id: d.view + 1, category_id: 1, bbox, area: Math.round(side * side * 100) / 100, iscrowd: 0, object_id: obj + 1, detection_id: d.id }];
  });
  return JSON.stringify(
    {
      info: {
        description: `CountOnce demo scene ${sceneId}`,
        bbox_note: "Boxes are squares derived from each detection's centre and projected 3D size; they are not the detector's 2D boxes.",
        coordinate_space: "Pixels of the reconstruction input (width/height per image), not the thumbnail JPEGs.",
        count: result.count,
      },
      images,
      categories: [{ id: 1, name: result.prompt }],
      annotations: annotations.map((a, i) => ({ id: i + 1, ...a })),
    },
    null,
    1,
  );
}

export function pythonReproducer(origin: string, sceneId: string, count: number): string {
  return `# Re-check this scene from the committed result.json (standard library only).
import json, math, urllib.request

url = "${origin}/demo/${sceneId}/result.json"
r = json.load(urllib.request.urlopen(url))
cams = {c["view"]: c for c in r["cameras"]}
dets = {d["id"]: d for d in r["detections"]}

def project(cam, X):
    E, K = cam["extrinsics"], cam["intrinsics"]
    x, y, z = (sum(E[i][j] * X[j] for j in range(3)) + E[i][3] for i in range(3))
    return K[0][0] * x / z + K[0][2], K[1][1] * y / z + K[1][2]

errors = [math.dist(project(cams[dets[m]["view"]], o["xyz"]), dets[m]["uv"])
          for o in r["instances"] for m in o["members"]]

print("objects:", len(r["instances"]), "(stored count: ${count})")
print("sightings merged:", len(errors) - len(r["instances"]))
print("max reprojection error: %.2f px" % max(errors))
`;
}
