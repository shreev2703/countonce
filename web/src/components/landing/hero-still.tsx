/**
 * One frame of the hero drawn as SVG at build time from the committed run: shown while the 3D scene
 * loads, when WebGL is unavailable, and as the whole picture under reduced motion.
 */
import type { HeroData } from "@/lib/hero/data";
import { FRUSTUM_DEPTH, HERO_FOV, heroView, imagePlane, projector } from "@/lib/hero/math";

const W = 800;
const H = 640;
const STILL_AT = 0.72;

export function HeroStill({ data, points }: { data: HeroData; points: { xyz: [number, number, number]; color: string }[] }) {
  const view = heroView(data, STILL_AT);
  const p = projector(view.position, data.center, data.up, HERO_FOV, W, H);
  const r = (v: number) => Math.round(v * 10) / 10;
  const cams = data.cameras.map((c) => ({ view: c.view, c: p(c.center), corners: imagePlane(c, FRUSTUM_DEPTH).corners.map(p) }));
  const byView = new Map(cams.map((c) => [c.view, c]));
  // Frame the cameras and merged objects, so the picture fills whatever box it is given.
  const framed = [...cams.flatMap((c) => [c.c, ...c.corners]), ...data.merged.map((m) => p(m.xyz))].flatMap((s) => (s ? [s] : []));
  const xs = framed.map((s) => s.x);
  const ys = framed.map((s) => s.y);
  const PAD = 24;
  const box = [Math.min(...xs) - PAD, Math.min(...ys) - PAD, Math.max(...xs) - Math.min(...xs) + 2 * PAD, Math.max(...ys) - Math.min(...ys) + 2 * PAD].map(r).join(" ");
  return (
    <svg
      viewBox={box}
      preserveAspectRatio="xMidYMid meet"
      className="h-full w-full"
      role="img"
      aria-label={`One FruitNeRF apple tree in 3D with the positions of its ${data.photos} photos. Sightlines join photos to the ${data.merged.length} apples seen more than once.`}
    >
      <g opacity="0.72">
        {points.map((pt, i) => {
          const s = p(pt.xyz);
          return s && <circle key={i} cx={r(s.x)} cy={r(s.y)} r="1.5" fill={pt.color} />;
        })}
      </g>
      <g stroke="#34d399" strokeOpacity="0.45" strokeWidth="1">
        {data.merged.flatMap((m) =>
          m.views.map((v) => {
            const a = byView.get(v)?.c;
            const b = p(m.xyz);
            return a && b && <line key={`${m.id}-${v}`} x1={r(a.x)} y1={r(a.y)} x2={r(b.x)} y2={r(b.y)} />;
          }),
        )}
      </g>
      <g fill="none" stroke="#94a3b8" strokeOpacity="0.55" strokeWidth="1">
        {cams.map((cam) => {
          const c = cam.c;
          if (!c || cam.corners.some((q) => !q)) return null;
          const q = cam.corners.map((x) => x!);
          return (
            <path
              key={cam.view}
              d={`M${q.map((x) => `${r(x.x)} ${r(x.y)}`).join("L")}Z ${q.map((x) => `M${r(c.x)} ${r(c.y)}L${r(x.x)} ${r(x.y)}`).join("")}`}
            />
          );
        })}
      </g>
      <g fill="#34d399">
        {data.merged.map((m) => {
          const s = p(m.xyz);
          return s && <circle key={m.id} cx={r(s.x)} cy={r(s.y)} r="5" stroke="#05070d" strokeWidth="2" />;
        })}
      </g>
    </svg>
  );
}
