/** Shared by the static SVG frame (server) and the WebGL hero (client). No three.js here. */
export type Vec3 = [number, number, number];

export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a: Vec3): Vec3 => scale(a, 1 / (Math.hypot(...a) || 1));

export const clamp01 = (t: number) => (t < 0 ? 0 : t > 1 ? 1 : t);
/** Smoothstep of `t` over [a, b]. */
export const ramp = (t: number, a: number, b: number) => {
  const x = clamp01((t - a) / (b - a));
  return x * x * (3 - 2 * x);
};

export interface OrbitFrame {
  center: Vec3;
  up: Vec3;
  side: Vec3;
  back: Vec3;
}

/** A viewpoint on the sphere around the scene: azimuth and elevation in radians. */
export function orbit(f: OrbitFrame, azimuth: number, elevation: number, distance: number): Vec3 {
  const flat = add(scale(f.back, Math.cos(azimuth)), scale(f.side, Math.sin(azimuth)));
  return add(f.center, add(scale(flat, Math.cos(elevation) * distance), scale(f.up, Math.sin(elevation) * distance)));
}

/**
 * The camera over the whole sequence, `p` in [0, 1]: starts close behind the first photo's side of
 * the tree, pulls back, and sweeps round it.
 */
export function heroView(f: OrbitFrame, p: number): { azimuth: number; elevation: number; distance: number; position: Vec3 } {
  const azimuth = HERO_AZIMUTH + 2.1 * ramp(p, 0.08, 1);
  const elevation = 0.22 + 0.3 * ramp(p, 0.1, 0.6) - 0.1 * ramp(p, 0.75, 1);
  const distance = 1.9 + 0.9 * ramp(p, 0.05, 0.35) - 0.4 * ramp(p, 0.5, 0.8);
  return { azimuth, elevation, distance, position: orbit(f, azimuth, elevation, distance) };
}

export const HERO_AZIMUTH = -1.25;
export const HERO_FOV = 42;
export const FRUSTUM_DEPTH = 0.17;

/** Four image-plane corners of a camera drawn `depth` in front of its centre. */
export function imagePlane(cam: { center: Vec3; forward: Vec3; up: Vec3; width: number; height: number; fx: number; fy: number }, depth: number) {
  const right = norm(cross(cam.forward, cam.up));
  const up = norm(cross(right, cam.forward));
  const w = (cam.width / cam.fx) * depth;
  const h = (cam.height / cam.fy) * depth;
  const mid = add(cam.center, scale(cam.forward, depth));
  const corner = (sx: number, sy: number) => add(mid, add(scale(right, (sx * w) / 2), scale(up, (sy * h) / 2)));
  return { mid, right, up, w, h, corners: [corner(-1, 1), corner(1, 1), corner(1, -1), corner(-1, -1)] };
}

/** Pinhole projection from `eye` looking at `target`, into pixel coordinates of a `w` x `h` view. */
export function projector(eye: Vec3, target: Vec3, upHint: Vec3, fovDeg: number, w: number, h: number) {
  const fwd = norm(sub(target, eye));
  const right = norm(cross(fwd, upHint));
  const up = cross(right, fwd);
  const focal = h / 2 / Math.tan((fovDeg * Math.PI) / 360);
  return (X: Vec3): { x: number; y: number; depth: number } | null => {
    const d = sub(X, eye);
    const z = dot(d, fwd);
    if (z <= 0.05) return null;
    return { x: w / 2 + (dot(d, right) * focal) / z, y: h / 2 - (dot(d, up) * focal) / z, depth: z };
  };
}
