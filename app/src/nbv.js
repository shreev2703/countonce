// Next-best-view hint from a result.json (cameras + instances). A small port of the heuristic on
// the web result page (web/src/lib/result-view/live.ts), which mirrors countonce/nbv.py's
// uncertainty. Scale is unknown, so the wording gives directions, not metres.

const TRI_GOOD_DEG = 30;
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => {
  const n = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / n, a[1] / n, a[2] / n];
};
const deg = (r) => (r * 180) / Math.PI;

export function objectUncertainty(nViews, triAngleDeg) {
  if (nViews <= 1 || triAngleDeg == null) return 1;
  const frac = Math.min(Math.max(triAngleDeg, 0), TRI_GOOD_DEG) / TRI_GOOD_DEG;
  return Math.max(0.05, 0.8 * (1 - frac));
}

function camCenter(ext) {
  const R = [0, 1, 2].map((r) => [0, 1, 2].map((c) => ext[r]?.[c] ?? 0));
  const t = [0, 1, 2].map((r) => ext[r]?.[3] ?? 0);
  return [0, 1, 2].map((j) => -(R[0][j] * t[0] + R[1][j] * t[1] + R[2][j] * t[2]));
}

function sceneFrame(cameras) {
  const acc = [0, 0, 0];
  for (const c of cameras) for (let k = 0; k < 3; k++) acc[k] -= c.extrinsics[1]?.[k] ?? 0;
  const up = norm(acc);
  const seed = Math.abs(up[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const d = dot(seed, up);
  const e1 = norm([seed[0] - d * up[0], seed[1] - d * up[1], seed[2] - d * up[2]]);
  const e2 = [up[1] * e1[2] - up[2] * e1[1], up[2] * e1[0] - up[0] * e1[2], up[0] * e1[1] - up[1] * e1[0]];
  return { up, e1, e2 };
}

export function instructionFor(ext, center, target, up = [0, -1, 0]) {
  const R = [0, 1, 2].map((r) => [0, 1, 2].map((c) => ext[r]?.[c] ?? 0));
  const here = camCenter(ext);
  const d = sub(center, here);
  const right = dot(R[0], d);
  const fwd = dot(R[2], d);
  const horiz = Math.hypot(right, fwd);
  const move = [];
  if (horiz > 1e-6) {
    if (Math.abs(right) > 0.35 * horiz) move.push(`to your ${right > 0 ? "right" : "left"}`);
    if (Math.abs(fwd) > 0.35 * horiz) move.push(fwd > 0 ? "forward" : "back");
  }
  const clamp = (v) => Math.max(-1, Math.min(1, v));
  const pitch =
    deg(Math.asin(clamp(dot(norm(sub(target, center)), up)))) -
    deg(Math.asin(clamp(dot(norm(sub(target, here)), up))));
  const step = move.length ? `Step ${move.join(" and ")}` : "Stay where you are";
  if (Math.abs(pitch) >= 4) {
    return `${step} and aim ${Math.abs(pitch) < 12 ? "slightly " : ""}${pitch > 0 ? "up" : "down"}.`;
  }
  return `${step} and take one more photo.`;
}

/**
 * @returns {{instruction:string, arrow:number, helps:number[]}|null}
 * `arrow` is degrees clockwise from straight ahead (0 = forward, 90 = right) for the on-screen arrow.
 */
export function suggestNextView(result) {
  const cams = result?.cameras ?? [];
  const insts = result?.instances ?? [];
  if (!cams.length || !insts.length) return null;
  const uncertain = insts.filter((i) => i.seen_once || i.n_views <= 1 || objectUncertainty(i.n_views, i.tri_angle_deg) > 0.5);
  if (!uncertain.length) return null;
  const centers = new Map(cams.map((c) => [c.view, camCenter(c.extrinsics)]));
  const mean = (pts) => [0, 1, 2].map((k) => pts.reduce((s, p) => s + p[k], 0) / pts.length);
  const look = mean(insts.map((i) => i.xyz));
  const { up, e1, e2 } = sceneFrame(cams);
  const rel = sub(mean([...centers.values()]), look);
  const radius = Math.max(Math.hypot(dot(rel, e1), dot(rel, e2)), 1e-3);
  const az0 = Math.atan2(dot(rel, e2), dot(rel, e1));
  const hUp = dot(rel, up);
  const last = cams[cams.length - 1];
  const lastC = centers.get(last.view);
  let best = null;
  for (const elev of [0, 0.35, -0.3]) {
    for (let k = 0; k < 12; k++) {
      const az = az0 + (k * 2 * Math.PI) / 12;
      const center = [0, 1, 2].map(
        (j) => look[j] + radius * Math.cos(az) * e1[j] + radius * Math.sin(az) * e2[j] + (hUp + elev * radius) * up[j],
      );
      let score = 0;
      const helps = [];
      for (const o of uncertain) {
        const toCand = norm(sub(center, o.xyz));
        let minSep = Math.PI;
        for (const m of o.members ?? []) {
          const c = centers.get(Number(String(m).split(":")[0]));
          if (c) minSep = Math.min(minSep, Math.acos(Math.max(-1, Math.min(1, dot(toCand, norm(sub(c, o.xyz)))))));
        }
        const gain = objectUncertainty(o.n_views, o.tri_angle_deg) * Math.min(1, deg(minSep) / TRI_GOOD_DEG);
        if (gain > 0.2) helps.push(o.id);
        score += gain;
      }
      score -= (0.02 * Math.hypot(...sub(center, lastC))) / radius;
      if (!best || score > best.score) best = { score, center, helps };
    }
  }
  const R = [0, 1, 2].map((r) => [0, 1, 2].map((c) => last.extrinsics[r]?.[c] ?? 0));
  const d = sub(best.center, lastC);
  const arrow = deg(Math.atan2(dot(R[0], d), dot(R[2], d)));
  return { instruction: instructionFor(last.extrinsics, best.center, look, up), arrow, helps: best.helps };
}
