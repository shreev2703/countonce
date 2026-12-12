/**
 * Pure helpers for the live result page (B7): the four staged-progress steps, per-object
 * uncertainty (mirrors `countonce/nbv.py::object_uncertainty`), a top-down map of the scene and a
 * small next-best-view suggestion (ghost camera) computed from `result.json` alone.
 */
import type { Result } from "@/lib/schemas/result";

export const LIVE_STAGES = ["Finding objects", "Building 3D", "Matching across photos", "Counting"] as const;

const STAGE_INDEX: Record<string, number> = {
  queued: 0,
  draft: 0,
  ingest: 0,
  detecting: 0,
  recon: 1,
  reconstructing: 1,
  lifting: 1,
  matching: 2,
  counting: 3,
  done: 4,
};

/** Index of the stage in progress (0-3); 4 means every stage is finished. */
export function liveStageIndex(stage: string | null | undefined, status: string): number {
  if (status === "done") return 4;
  return STAGE_INDEX[stage ?? status] ?? STAGE_INDEX[status] ?? 0;
}

export type Certainty = "seen_once" | "weak" | "solid";

export const TRI_GOOD_DEG = 30;

export function objectUncertainty(nViews: number, triAngleDeg: number | null | undefined): number {
  if (nViews <= 0 || nViews === 1 || triAngleDeg == null) return 1;
  const frac = Math.min(Math.max(triAngleDeg, 0), TRI_GOOD_DEG) / TRI_GOOD_DEG;
  return Math.max(0.05, 0.8 * (1 - frac));
}

type Inst = Result["instances"][number];

export function certaintyOf(i: Inst): Certainty {
  if (i.seen_once || i.n_views <= 1) return "seen_once";
  return objectUncertainty(i.n_views, i.tri_angle_deg) > 0.5 ? "weak" : "solid";
}

export const CERTAINTY_LABEL: Record<Certainty, string> = {
  seen_once: "Seen in one photo only",
  weak: "Seen from similar angles",
  solid: "Seen from several angles",
};

export interface MapPoint {
  id: number;
  x: number;
  y: number;
  certainty: Certainty;
}

export interface SceneMap {
  objects: MapPoint[];
  cameras: { view: number; x: number; y: number }[];
  ghost: { x: number; y: number; heading: number } | null;
}

type Vec3 = [number, number, number];

function camCenter(ext: number[][]): Vec3 {
  const R = [0, 1, 2].map((r) => [ext[r]?.[0] ?? 0, ext[r]?.[1] ?? 0, ext[r]?.[2] ?? 0]);
  const t = [0, 1, 2].map((r) => ext[r]?.[3] ?? 0);
  return [0, 1, 2].map((j) => -((R[0]![j] ?? 0) * t[0]! + (R[1]![j] ?? 0) * t[1]! + (R[2]![j] ?? 0) * t[2]!)) as Vec3;
}

/** Scene frame: world "up" from the cameras (image y points down), plus two horizontal axes. */
function sceneFrame(result: Result): { up: Vec3; e1: Vec3; e2: Vec3 } {
  const acc: Vec3 = [0, 0, 0];
  for (const c of result.cameras) for (let k = 0; k < 3; k++) acc[k] = acc[k]! - (c.extrinsics[1]?.[k] ?? 0);
  const up = norm(acc);
  const seed: Vec3 = Math.abs(up[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const d = dot(seed, up);
  const e1 = norm([seed[0] - d * up[0], seed[1] - d * up[1], seed[2] - d * up[2]]);
  const e2: Vec3 = [up[1] * e1[2] - up[2] * e1[1], up[2] * e1[0] - up[0] * e1[2], up[0] * e1[1] - up[1] * e1[0]];
  return { up, e1, e2 };
}

export interface NextView {
  instruction: string;
  /** World-space ghost camera centre and the point it looks at. */
  center: Vec3;
  target: Vec3;
  /** Uncertain objects this view would help (ids, 0-based). */
  helps: number[];
}

const deg = (r: number) => (r * 180) / Math.PI;

/**
 * Pick the viewpoint on a ring around the objects that best separates the views of uncertain
 * objects, and describe it relative to the last camera. Null when nothing is uncertain.
 */
export function suggestNextView(result: Result): NextView | null {
  const cams = result.cameras;
  if (!cams.length || !result.instances.length) return null;
  const centers = new Map(cams.map((c) => [c.view, camCenter(c.extrinsics)]));
  const uncertain = result.instances.filter((i) => certaintyOf(i) !== "solid");
  if (!uncertain.length) return null;

  const mean = (pts: Vec3[]): Vec3 => [0, 1, 2].map((k) => pts.reduce((s, p) => s + p[k]!, 0) / pts.length) as Vec3;
  const look = mean(result.instances.map((i) => i.xyz));
  const camPts = [...centers.values()];
  const cMean = mean(camPts);
  // Ring around the objects in the horizontal plane, at the radius/height of the cameras so far.
  const { up, e1, e2 } = sceneFrame(result);
  const rel = sub(cMean, look);
  const h1 = dot(rel, e1);
  const h2 = dot(rel, e2);
  const hUp = dot(rel, up);
  const radius = Math.max(Math.hypot(h1, h2), 1e-3);
  const az0 = Math.atan2(h2, h1);
  const last = cams[cams.length - 1]!;
  const lastC = centers.get(last.view)!;
  const at = (az: number, h: number): Vec3 =>
    [0, 1, 2].map((k) => look[k]! + radius * Math.cos(az) * e1[k]! + radius * Math.sin(az) * e2[k]! + h * up[k]!) as Vec3;

  let best: { score: number; center: Vec3; helps: number[] } | null = null;
  for (const elev of [0, 0.35, -0.3]) {
    for (let k = 0; k < 12; k++) {
      const az = az0 + (k * 2 * Math.PI) / 12;
      const center = at(az, hUp + elev * radius);
      let score = 0;
      const helps: number[] = [];
      for (const o of uncertain) {
        const u = objectUncertainty(o.n_views, o.tri_angle_deg);
        const toCand = norm(sub(center, o.xyz));
        let minSep = Math.PI;
        for (const m of o.members) {
          const view = Number(m.split(":")[0]);
          const c = centers.get(view);
          if (!c) continue;
          const a = Math.acos(Math.max(-1, Math.min(1, dot(toCand, norm(sub(c, o.xyz))))));
          minSep = Math.min(minSep, a);
        }
        const gain = u * Math.min(1, deg(minSep) / TRI_GOOD_DEG);
        if (gain > 0.2) helps.push(o.id);
        score += gain;
      }
      // Prefer a nearby move over walking all the way round.
      score -= (0.02 * Math.hypot(...sub(center, lastC))) / radius;
      if (!best || score > best.score) best = { score, center, helps };
    }
  }
  if (!best) return null;
  return { instruction: instructionFor(last.extrinsics, best.center, look, up), center: best.center, target: look, helps: best.helps };
}

const sub = (a: readonly number[], b: readonly number[]): Vec3 => [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
const dot = (a: readonly number[], b: readonly number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
const norm = (a: readonly number[]): Vec3 => {
  const n = Math.hypot(a[0]!, a[1]!, a[2]!) || 1;
  return [a[0]! / n, a[1]! / n, a[2]! / n];
};

/** Camera-relative wording ("Step to your left and aim slightly up"). The scene scale is unknown, so no distances. */
export function instructionFor(ext: number[][], center: Vec3, target: Vec3, up: Vec3 = [0, -1, 0]): string {
  const R = [0, 1, 2].map((r) => [ext[r]?.[0] ?? 0, ext[r]?.[1] ?? 0, ext[r]?.[2] ?? 0]);
  const here = camCenter(ext);
  const d = sub(center, here);
  // camera axes: x right, y down, z forward
  const right = dot(R[0]!, d);
  const fwd = dot(R[2]!, d);
  const move: string[] = [];
  const horiz = Math.hypot(right, fwd);
  if (horiz > 1e-6) {
    if (Math.abs(right) > 0.35 * horiz) move.push(`to your ${right > 0 ? "right" : "left"}`);
    if (Math.abs(fwd) > 0.35 * horiz) move.push(fwd > 0 ? "forward" : "back");
  }
  const aim = sub(target, center);
  const f = norm(aim);
  const ca = norm(sub(target, here));
  const pitch = deg(Math.asin(Math.max(-1, Math.min(1, dot(f, up))))) - deg(Math.asin(Math.max(-1, Math.min(1, dot(ca, up)))));
  const aimParts: string[] = [];
  if (Math.abs(pitch) >= 4) aimParts.push(`${Math.abs(pitch) < 12 ? "slightly " : ""}${pitch > 0 ? "up" : "down"}`);
  const step = move.length ? `Step ${move.join(" and ")}` : "Stay where you are";
  const text = aimParts.length ? `${step} and aim ${aimParts.join(" and ")}` : `${step} and take one more photo`;
  return `${text}.`;
}

/** Top-down map (x, y) of objects, cameras and the ghost camera, scaled into [0,1]. */
export function sceneMap(result: Result, next: NextView | null): SceneMap {
  const { e1, e2 } = sceneFrame(result);
  const proj = (p: readonly number[]) => ({ x: dot(p, e1), y: dot(p, e2) });
  const camPos = result.cameras.map((c) => ({ view: c.view, ...proj(camCenter(c.extrinsics)) }));
  const objs = result.instances.map((i) => ({ i, ...proj(i.xyz) }));
  const ghost = next ? proj(next.center) : null;
  const raw = [...camPos, ...objs, ...(ghost ? [ghost] : [])];
  if (!raw.length) return { objects: [], cameras: [], ghost: null };
  const xs = raw.map((p) => p.x);
  const ys = raw.map((p) => p.y);
  const x0 = Math.min(...xs);
  const y0 = Math.min(...ys);
  const span = Math.max(Math.max(...xs) - x0, Math.max(...ys) - y0, 1e-6);
  const nx = (x: number) => 0.08 + (0.84 * (x - x0)) / span;
  const ny = (y: number) => 0.92 - (0.84 * (y - y0)) / span;
  return {
    objects: objs.map((o) => ({ id: o.i.id, x: nx(o.x), y: ny(o.y), certainty: certaintyOf(o.i) })),
    cameras: camPos.map((c) => ({ view: c.view, x: nx(c.x), y: ny(c.y) })),
    ghost: next && ghost ? (() => {
      const t = proj(next.target);
      return { x: nx(ghost.x), y: ny(ghost.y), heading: deg(Math.atan2(-(t.y - ghost.y), t.x - ghost.x)) };
    })() : null,
  };
}
