/**
 * Pure view-model helpers for the results experience (PLAN 17.5). No React, no three.js:
 * everything here is unit-tested in model.test.ts.
 */
import type { MarkersDoc, Result } from "@/lib/schemas/result";

export type Status = "new" | "duplicate" | "rejected";
export type Vec3 = [number, number, number];

export interface Detection {
  id: string;
  view: number;
  uv: [number, number] | null;
  xyz: Vec3 | null;
  size: number | null;
  status: Status;
  /** Object number this detection belongs to (null when rejected or unassigned). */
  objectId: number | null;
  reason: string | null;
}

export interface CameraPose {
  view: number;
  center: Vec3;
  /** Unit viewing direction in world coordinates. */
  forward: Vec3;
  up: Vec3;
  /** Image size in pixels, from the principal point (assumes it is centred). */
  width: number;
  height: number;
  fx: number;
  fy: number;
}

const v3 = (a: readonly number[]): Vec3 => [a[0] ?? 0, a[1] ?? 0, a[2] ?? 0];
const num = (a: readonly number[] | undefined, i: number): number => a?.[i] ?? 0;

export function objectLabel(id: number): string {
  return `#${id + 1}`;
}

/** Extrinsics are world-to-camera [R | t] (OpenCV: x right, y down, z forward). */
export function cameraPose(
  view: number,
  intrinsics: number[][],
  extrinsics: number[][],
): CameraPose {
  const R = [0, 1, 2].map((r) => v3(extrinsics[r] ?? []));
  const t = [0, 1, 2].map((r) => num(extrinsics[r], 3));
  // C = -R^T t; world direction of camera axis a = R^T e_a = row a of R.
  const center = v3([0, 1, 2].map((j) => -(num(R[0], j) * num(t, 0) + num(R[1], j) * num(t, 1) + num(R[2], j) * num(t, 2))));
  const forward = v3(R[2] ?? []);
  const up = v3((R[1] ?? []).map((v) => -v));
  return {
    view,
    center,
    forward,
    up,
    width: Math.round(num(intrinsics[0], 2) * 2 + 1),
    height: Math.round(num(intrinsics[1], 2) * 2 + 1),
    fx: num(intrinsics[0], 0),
    fy: num(intrinsics[1], 1),
  };
}

export function buildCameras(result: Result): CameraPose[] {
  return result.cameras.map((c) => cameraPose(c.view, c.intrinsics, c.extrinsics));
}

export function buildDetections(result: Result): Detection[] {
  const owner = new Map<string, number>();
  for (const inst of result.instances) for (const m of inst.members) owner.set(m, inst.id);
  return result.detections.map((d) => {
    const raw = result.detection_status[d.id];
    const status: Status = raw === "new" || raw === "duplicate" || raw === "rejected" ? raw : "rejected";
    return {
      id: d.id,
      view: d.view,
      uv: d.uv ?? null,
      xyz: (d.xyz as Vec3 | null | undefined) ?? null,
      size: d.size ?? null,
      status,
      objectId: owner.get(d.id) ?? null,
      reason: result.reject_reasons[d.id] ?? null,
    };
  });
}

export type ConfidenceLevel = "High" | "Medium" | "Low";

/** Confidence badge with the reason shown next to it. Thresholds are documented in the UI text. */
export function confidenceBadge(result: Result): { level: ConfidenceLevel; reason: string } {
  const { low, high } = result.interval;
  const width = high - low;
  const rel = result.count > 0 ? width / result.count : width;
  const n = result.warnings.length;
  if (rel > 1) return { level: "Low", reason: `the plausible range (${low}–${high}) is much wider than the count` };
  if (rel > 0.2 || n > 0) {
    const why = rel > 0.2 ? `the range is ${low}–${high}` : `${n} warning${n === 1 ? "" : "s"}`;
    return { level: "Medium", reason: why };
  }
  return { level: "High", reason: "a narrow range and no warnings" };
}

export function intervalText(result: Result): string {
  const { low, high, level, method, n_calibration } = result.interval;
  const pct = Math.round(level * 100);
  const how = method === "sensitivity" ? "sensitivity to settings" : method.replaceAll("_", " ");
  const cal = n_calibration ? `, n = ${n_calibration} calibration scenes` : "";
  return `likely ${low}–${high}, ${pct}% range, ${how}${cal}`;
}

export function csvForResult(result: Result): string {
  const rows = ["object,x,y,z,size,n_views,confidence"];
  for (const i of result.instances) {
    rows.push([i.id + 1, ...i.xyz, i.size, i.n_views, i.conf].join(","));
  }
  return rows.join("\n") + "\n";
}

export interface Explanation {
  sentence: string;
  distanceInSizes: number | null;
  reprojectionPx: number | null;
  appearance: number | null;
  matchProb: number | null;
  decision: "same" | "different";
  rule: string;
}

function dist(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

/**
 * "Explain this match" for any two detections. Uses the stored pairwise evidence when it exists
 * and otherwise falls back to what can be computed from the detections themselves.
 */
export function explainPair(result: Result, a: Detection, b: Detection): Explanation {
  const ev = result.match_evidence.find(
    (e) => (e.det_a === a.id && e.det_b === b.id) || (e.det_a === b.id && e.det_b === a.id),
  );
  const sameObject = a.objectId !== null && a.objectId === b.objectId;
  let distanceInSizes = ev?.dist_3d_norm ?? null;
  if (distanceInSizes === null && a.xyz && b.xyz) {
    const sizes = [a.size, b.size].filter((s): s is number => typeof s === "number" && s > 0);
    if (sizes.length) distanceInSizes = dist(a.xyz, b.xyz) / (sizes.reduce((p, q) => p + q, 0) / sizes.length);
  }
  let rule: string;
  if (a.view === b.view) rule = "Same photo, can't be the same object (cannot-link).";
  else if (ev) rule = ev.merged ? `Merged by the associator (${ev.reason}).` : `Kept apart (${ev.reason}).`;
  else if (sameObject) rule = "Merged transitively through another detection of the same object.";
  else rule = "No pairwise decision was recorded; they ended up in different objects.";
  const decision = sameObject ? "same" : "different";
  const where = a.view === b.view ? "the same photo" : `photos ${a.view + 1} and ${b.view + 1}`;
  const sentence = sameObject
    ? `The two sightings (${where}) are the same physical object, counted once as ${objectLabel(a.objectId as number)}.`
    : `The two sightings (${where}) are different objects${a.view === b.view ? " because one photo cannot show the same object twice" : ""}.`;
  return {
    sentence,
    distanceInSizes,
    reprojectionPx: ev?.reproj_error_px ?? null,
    appearance: ev?.appearance_sim ?? null,
    matchProb: ev?.match_prob ?? null,
    decision,
    rule,
  };
}

/** Next object id when stepping with the arrow keys (wraps; null selection starts at the ends). */
export function stepObject(ids: number[], current: number | null, dir: 1 | -1): number | null {
  if (!ids.length) return null;
  if (current === null) return (dir === 1 ? ids[0] : ids[ids.length - 1]) ?? null;
  const i = ids.indexOf(current);
  if (i < 0) return ids[0] ?? null;
  return ids[(i + dir + ids.length) % ids.length] ?? null;
}

/** Evenly strided subsample so at most `max` points are drawn (LOD, PLAN 17.5). */
export function lodStride(n: number, max: number): number {
  return n <= max ? 1 : Math.ceil(n / max);
}

export const MAX_POINTS_PHONE = 300_000;
export const MAX_POINTS_DESKTOP = 1_000_000;

export function sceneBounds(points: Float32Array, markers: MarkersDoc["markers"]): { center: Vec3; radius: number } {
  const lo: Vec3 = [Infinity, Infinity, Infinity];
  const hi: Vec3 = [-Infinity, -Infinity, -Infinity];
  const add = (v: Vec3) => {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(num(lo, k), num(v, k));
      hi[k] = Math.max(num(hi, k), num(v, k));
    }
  };
  for (let i = 0; i + 2 < points.length; i += 3) add([num(points as unknown as number[], i), num(points as unknown as number[], i + 1), num(points as unknown as number[], i + 2)]);
  for (const m of markers) add(m.xyz);
  if (!Number.isFinite(lo[0])) return { center: [0, 0, 0], radius: 1 };
  const center = v3(lo.map((l, k) => (l + num(hi, k)) / 2));
  const radius = Math.max(0.5, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2);
  return { center, radius };
}

/**
 * Bounds used to frame the default view: the 2nd to 98th percentile of the point cloud on each axis,
 * so a few stray points or far "wrong place" objects do not shrink the scene on screen. Falls back to
 * `sceneBounds` when the cloud is too small to trim. Fog, far plane and frustum size keep the full
 * bounds.
 */
export function framingBounds(points: Float32Array, markers: MarkersDoc["markers"]): { center: Vec3; radius: number } {
  const n = Math.floor(points.length / 3);
  if (n < 50) return sceneBounds(points, markers);
  const stride = Math.max(1, Math.floor(n / 20000));
  const lo: number[] = [];
  const hi: number[] = [];
  for (let k = 0; k < 3; k++) {
    const axis: number[] = [];
    for (let i = 0; i < n; i += stride) axis.push(points[i * 3 + k]!);
    axis.sort((a, b) => a - b);
    lo.push(axis[Math.floor(axis.length * 0.02)]!);
    hi.push(axis[Math.min(axis.length - 1, Math.floor(axis.length * 0.98))]!);
  }
  const full = sceneBounds(points, markers);
  const center = v3(lo.map((l, k) => (l + hi[k]!) / 2));
  const radius = Math.max(full.radius * 0.2, Math.hypot(hi[0]! - lo[0]!, hi[1]! - lo[1]!, hi[2]! - lo[2]!) / 2);
  return { center, radius };
}

/**
 * Upright frame for the 3D scene. Reconstruction world axes are arbitrary, so "up" is taken from
 * the mean camera up-vector (phones are held roughly upright). Returns a unit `up` and the
 * unit `side` / `back` offsets used to place the default viewpoint; falls back to +Z.
 */
export function sceneFrame(cameras: CameraPose[]): { up: Vec3; side: Vec3; back: Vec3 } {
  const sum: Vec3 = [0, 0, 0];
  for (const c of cameras) for (let k = 0; k < 3; k++) sum[k] = num(sum, k) + num(c.up, k);
  const len = Math.hypot(sum[0], sum[1], sum[2]);
  const up: Vec3 = len > 1e-6 ? [sum[0] / len, sum[1] / len, sum[2] / len] : [0, 0, 1];
  // Any vector not parallel to `up` seeds the horizontal basis.
  const seed: Vec3 = Math.abs(up[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  const s0 = cross(up, seed);
  const sl = Math.hypot(s0[0], s0[1], s0[2]) || 1;
  const side: Vec3 = [s0[0] / sl, s0[1] / sl, s0[2] / sl];
  const back = cross(side, up);
  return { up, side, back };
}

/** Median of a list (0 for an empty one). */
function median(xs: number[]): number {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[s.length >> 1]!;
}

export interface Establishing {
  /** Point the orbit turns around: the middle of the counted objects. */
  target: Vec3;
  /** Camera position. */
  position: Vec3;
  fov: number;
  /** Guide ring under the photo positions, at the foot of the objects: centre, radius, normal. */
  ring: { center: Vec3; radius: number; up: Vec3 };
  /** Height (along the ring's normal, relative to `target`) under which points are ground. */
  groundLevel: number;
}

/**
 * The default shot: eye level (a few degrees above the objects' middle), turned about 30 degrees off
 * the middle of the arc the photos were taken from, so the scene reads as a 3/4 view of what the
 * photos saw and never as a look down onto the ground. Framed on the objects (median centre, 85th
 * percentile spread), so stray far objects and ground points do not shrink it.
 */
export function establishingView(cameras: CameraPose[], markers: MarkersDoc["markers"], fov = 38, aspect = 1.6): Establishing {
  const { up, side, back } = sceneFrame(cameras);
  const dot = (a: readonly number[], b: readonly number[]) => num(a, 0) * num(b, 0) + num(a, 1) * num(b, 1) + num(a, 2) * num(b, 2);
  const pts: Vec3[] = markers.length ? markers.map((m) => v3(m.xyz)) : cameras.map((c) => v3(c.center));
  const target: Vec3 = [median(pts.map((p) => p[0])), median(pts.map((p) => p[1])), median(pts.map((p) => p[2]))];
  const rel = (p: readonly number[]) => [num(p, 0) - target[0], num(p, 1) - target[1], num(p, 2) - target[2]];
  // Spread: horizontal and vertical extent of the bulk of the objects.
  const spreadH = pts.map((p) => Math.hypot(dot(rel(p), side), dot(rel(p), back))).sort((a, b) => a - b);
  const spreadV = pts.map((p) => Math.abs(dot(rel(p), up))).sort((a, b) => a - b);
  const q = (xs: number[], f: number) => xs[Math.min(xs.length - 1, Math.floor(xs.length * f))] ?? 0.5;
  const halfW = Math.max(q(spreadH, 0.85), 0.05);
  const halfH = Math.max(q(spreadV, 0.85), 0.05);
  // Mean direction of the cameras around the target, in the ground plane.
  let sx = 0;
  let sy = 0;
  const radii: number[] = [];
  for (const c of cameras) {
    const d = rel(c.center);
    const x = dot(d, side);
    const y = dot(d, back);
    const r = Math.hypot(x, y) || 1;
    sx += x / r;
    sy += y / r;
    radii.push(r);
  }
  const mean = cameras.length && Math.hypot(sx, sy) > 1e-6 ? Math.atan2(sy, sx) : Math.PI / 4;
  const az = mean + (30 * Math.PI) / 180;
  const el = (11 * Math.PI) / 180;
  // Far enough back to hold the objects and the ring of photo positions around them: the ring's
  // near side is closer to the lens, so half its radius is added on top of the fit distance.
  const ringR = radii.length ? median(radii) : halfW * 2;
  const t = Math.tan(((fov / 2) * Math.PI) / 180);
  const across = Math.max(halfW, ringR * 1.02);
  const tall = halfH * 1.6;
  const dist = Math.max(tall / (0.86 * t), across / (0.9 * t * Math.max(0.55, aspect))) + ringR * 0.55;
  const dir = [0, 1, 2].map((k) => Math.cos(el) * (Math.cos(az) * num(side, k) + Math.sin(az) * num(back, k)) + Math.sin(el) * num(up, k));
  // Aim a little under the objects' middle so the ring at their foot stays in frame.
  const look = v3(target.map((c, k) => c - num(up, k) * 0.4 * halfH));
  const position = v3(look.map((c, k) => c + dir[k]! * dist));
  // The ring lies at the foot of the objects, so from eye level it reads as an ellipse under the
  // cameras (each joined to it by a leader) instead of an edge-on line through the scene.
  const foot = -1.1 * halfH;
  const ring = { center: v3(target.map((c, k) => c + num(up, k) * foot)), radius: ringR, up };
  // Points below this height (along `up`, from the target) are ground, drawn dimmer.
  return { target: look, position, fov, ring, groundLevel: -0.45 * halfH };
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** Four image-plane corners of a camera frustum drawn `depth` in front of the camera centre. */
export function frustumCorners(cam: CameraPose, depth: number): Vec3[] {
  const down: Vec3 = [-cam.up[0], -cam.up[1], -cam.up[2]];
  const right = cross(down, cam.forward); // OpenCV: x = y × z
  const hw = (cam.width / 2 / cam.fx) * depth;
  const hh = (cam.height / 2 / cam.fy) * depth;
  const mid = v3(cam.center.map((c, k) => c + num(cam.forward, k) * depth));
  return ([[-1, -1], [1, -1], [1, 1], [-1, 1]] as const).map(([sx, sy]) =>
    v3(mid.map((m, k) => m + num(right, k) * hw * sx - num(cam.up, k) * hh * sy)),
  );
}

/** Vertical field of view (degrees) that reproduces a camera's framing. */
export function cameraFovDeg(cam: CameraPose): number {
  return (2 * Math.atan(cam.height / 2 / cam.fy) * 180) / Math.PI;
}

/** Indices (into `dists`) that get a number chip: every `focus` index plus the `near` nearest. */
export function labelPlan(dists: number[], focus: number[], near: number): Set<number> {
  const order = dists.map((_, i) => i).sort((a, b) => dists[a]! - dists[b]!);
  const out = new Set<number>(focus);
  for (const i of order.slice(0, near)) out.add(i);
  return out;
}

export const CONFIDENT_COLOR = "#8eaeff";
export const LOW_CONFIDENCE_COLOR = "#e8c36a";
export const MOVING_COLOR = "#c084fc";

/** Dot colour: accent blue = confident, amber = low confidence, violet = possibly moving. */
export function markerStatusColor(m: { conf: number; possibly_moving?: boolean }): string {
  if (m.possibly_moving) return MOVING_COLOR;
  return m.conf < 0.4 ? LOW_CONFIDENCE_COLOR : CONFIDENT_COLOR;
}

/** At most this many objects get the chip bar; more switch to the "Object N of M" navigator. */
export const CHIP_BAR_MAX = 20;

/** Resolve typed text (1-based position) to an object id; null when it is not a valid position. */
export function jumpToPosition(ids: number[], text: string): number | null {
  const n = Number(text.trim());
  if (!text.trim() || !Number.isInteger(n) || n < 1 || n > ids.length) return null;
  return ids[n - 1] ?? null;
}

export interface MethodBarRow {
  key: "sum" | "max" | "median" | "tracking" | "countonce";
  label: string;
  value: number;
  /** Bar length, 0-100, on a shared scale. */
  pct: number;
}

/** Rows for the compact method bar, plus the true count's position on the same scale (or null). */
export function methodBarRows(c: {
  countonce: number;
  hand_count: number | null;
  methods: { sum: number; max: number; median: number; tracking: number };
}): { rows: MethodBarRow[]; truePct: number | null } {
  const vals = [c.methods.sum, c.methods.max, c.methods.median, c.methods.tracking, c.countonce];
  const top = Math.max(1, ...vals, c.hand_count ?? 0);
  const pct = (v: number) => Math.min(100, (v / top) * 100);
  const spec: [MethodBarRow["key"], string, number][] = [
    ["sum", "Sum", c.methods.sum],
    ["max", "Max", c.methods.max],
    ["median", "Median", c.methods.median],
    ["tracking", "Tracking", c.methods.tracking],
    ["countonce", "CountOnce", c.countonce],
  ];
  return {
    rows: spec.map(([key, label, value]) => ({ key, label, value, pct: pct(value) })),
    truePct: c.hand_count === null ? null : pct(c.hand_count),
  };
}

const BASELINE_NAMES = { sum: "Sum", max: "Max", median: "Median", tracking: "Tracking" } as const;

/**
 * One generated line explaining why a baseline beats CountOnce, or null when CountOnce is the
 * closest (or there is no hand count). Numbers only; the reason is chosen by which baseline wins.
 */
export function methodBarNote(
  c: { countonce: number; hand_count: number | null; methods: { sum: number; max: number; median: number; tracking: number } },
  sightings: number,
): string | null {
  if (c.hand_count === null) return null;
  const truth = c.hand_count;
  const own = Math.abs(c.countonce - truth);
  let best: keyof typeof BASELINE_NAMES | null = null;
  let bestErr = own;
  for (const k of ["sum", "tracking", "median", "max"] as const) {
    const e = Math.abs(c.methods[k] - truth);
    if (e < bestErr) {
      best = k;
      bestErr = e;
    }
  }
  if (best === null) return null;
  const merged = Math.max(0, sightings - c.countonce);
  const name = BASELINE_NAMES[best];
  const v = c.methods[best];
  const lead = `${name} (${fmtNum(v)}) is closer to the hand count of ${truth} than CountOnce (${c.countonce})`;
  const tally = `${sightings} sightings, ${merged} merged`;
  if (best === "sum") {
    return `${lead}: Sum is close here because missed objects cancel out double counts: ${tally}.`;
  }
  if (best === "tracking") {
    return `${lead}: Tracking merges sightings along the photo order, and here that happens to land nearer. CountOnce: ${tally}.`;
  }
  return `${lead} by coincidence: ${name} reads one photo, not the whole scene. CountOnce: ${tally}.`;
}

const fmtNum = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(1));

export interface LabelRect {
  /** Index into the marker list. */
  i: number;
  x: number;
  y: number;
  w: number;
  h: number;
}

const rectsOverlap = (a: LabelRect, b: LabelRect, gap: number) =>
  a.x < b.x + b.w + gap && b.x < a.x + a.w + gap && a.y < b.y + b.h + gap && b.y < a.y + a.h + gap;

/**
 * Greedy label placement. `candidates` must already be in priority order (selected, hovered, then
 * nearest first). A candidate is kept unless its screen rect overlaps one already kept, so the
 * result never contains two overlapping rects. At most `max` are kept.
 */
export function pickLabels(candidates: LabelRect[], max: number, gap = 2): LabelRect[] {
  const kept: LabelRect[] = [];
  for (const c of candidates) {
    if (kept.length >= max) break;
    if (kept.every((k) => !rectsOverlap(c, k, gap))) kept.push(c);
  }
  return kept;
}

/** Tooltip shown for an object whose 3D position is implausibly far from the scene's points. */
export const DEPTH_ERROR_TIP = "This one landed in the wrong place; depth error";

/**
 * Marker ids lifted farther than `widths` object-widths from the nearest scene point. Uses a
 * uniform grid (cell = one search radius) so it stays fast for a million points.
 */
export function depthOutliers(xyz: Float32Array, markers: MarkersDoc["markers"], widths = 2): Set<number> {
  const out = new Set<number>();
  const n = xyz.length / 3;
  if (n === 0 || markers.length === 0) return out;
  const stride = Math.max(1, Math.ceil(n / 200_000));
  const radius = (m: MarkersDoc["markers"][number]) => widths * Math.max(m.size, 1e-6);
  const cell = Math.max(1e-6, Math.min(...markers.map(radius)));
  const key = (x: number, y: number, z: number) => `${x},${y},${z}`;
  const grid = new Map<string, number[]>();
  for (let p = 0; p < n; p += stride) {
    const k = key(Math.floor(xyz[p * 3]! / cell), Math.floor(xyz[p * 3 + 1]! / cell), Math.floor(xyz[p * 3 + 2]! / cell));
    const bucket = grid.get(k);
    if (bucket) bucket.push(p);
    else grid.set(k, [p]);
  }
  for (const m of markers) {
    const r = radius(m);
    const reach = Math.ceil(r / cell);
    const [mx, my, mz] = m.xyz;
    const cx = Math.floor(mx / cell);
    const cy = Math.floor(my / cell);
    const cz = Math.floor(mz / cell);
    let near = false;
    if ((2 * reach + 1) ** 3 > grid.size * 4) {
      // Search radius spans more cells than exist: scan the occupied cells instead.
      for (const bucket of grid.values()) {
        for (const p of bucket) {
          if (Math.hypot(xyz[p * 3]! - mx, xyz[p * 3 + 1]! - my, xyz[p * 3 + 2]! - mz) <= r) near = true;
          if (near) break;
        }
        if (near) break;
      }
    } else {
      search: for (let a = -reach; a <= reach; a++)
        for (let b = -reach; b <= reach; b++)
          for (let c = -reach; c <= reach; c++) {
            const bucket = grid.get(key(cx + a, cy + b, cz + c));
            if (!bucket) continue;
            for (const p of bucket) {
              if (Math.hypot(xyz[p * 3]! - mx, xyz[p * 3 + 1]! - my, xyz[p * 3 + 2]! - mz) <= r) {
                near = true;
                break search;
              }
            }
          }
    }
    if (!near) out.add(m.id);
  }
  return out;
}
