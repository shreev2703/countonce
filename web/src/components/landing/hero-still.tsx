/**
 * One frame of the committed tree 1 run drawn as SVG at build time: the point cloud shaded by depth,
 * each camera's own photo on its image plane, sightlines into the apples seen from more than one
 * photo, and every other counted apple as a faint mark. Static, so it costs no script and reads the
 * same with or without motion.
 */
import type { HeroData } from "@/lib/hero/data";
import { FRUSTUM_DEPTH, HERO_FOV, heroView, imagePlane, projector } from "@/lib/hero/math";

const W = 800;
const H = 640;
const STILL_AT = 0.72;
/** Depth bands for the point cloud, far to near: dot size and opacity grow towards the viewer. */
const BANDS = [
  { width: 1.6, opacity: 0.38 },
  { width: 2.2, opacity: 0.6 },
  { width: 2.9, opacity: 0.85 },
];

const r = (v: number) => Math.round(v * 10) / 10;

/** Nudge a point colour into the lit range and snap it to a coarse palette, so dots share paths. */
function bucket(color: string): string {
  const m = color.match(/\d+/g)?.map(Number) ?? [120, 140, 120];
  const lift = (c: number) => Math.min(255, Math.round((40 + c * 1.15) / 24) * 24);
  return `rgb(${lift(m[0]!)},${lift(m[1]!)},${lift(m[2]!)})`;
}

export function HeroStill({ data, points }: { data: HeroData; points: { xyz: [number, number, number]; color: string }[] }) {
  const view = heroView(data, STILL_AT);
  const p = projector(view.position, data.center, data.up, HERO_FOV, W, H);
  const cams = data.cameras.map((c) => ({ view: c.view, c: p(c.center), corners: imagePlane(c, FRUSTUM_DEPTH).corners.map(p) }));
  const byView = new Map(cams.map((c) => [c.view, c]));
  // Frame the cameras and merged objects, so the picture fills whatever box it is given.
  const framed = [...cams.flatMap((c) => [c.c, ...c.corners]), ...data.merged.map((m) => p(m.xyz))].flatMap((s) => (s ? [s] : []));
  const xs = framed.map((s) => s.x);
  const ys = framed.map((s) => s.y);
  const PAD = 24;
  const box = [Math.min(...xs) - PAD, Math.min(...ys) - PAD, Math.max(...xs) - Math.min(...xs) + 2 * PAD, Math.max(...ys) - Math.min(...ys) + 2 * PAD].map(r).join(" ");

  // Point cloud as one path per (depth band, colour): zero-length round-capped segments are dots,
  // at a fraction of the markup of one <circle> each.
  const projected = points.flatMap((pt) => {
    const s = p(pt.xyz);
    return s ? [{ s, color: bucket(pt.color) }] : [];
  });
  const depths = projected.map((q) => q.s.depth).sort((a, b) => a - b);
  const cut = [depths[Math.floor(depths.length / 3)] ?? 0, depths[Math.floor((2 * depths.length) / 3)] ?? 0];
  const paths = new Map<string, string[]>();
  for (const { s, color } of projected) {
    const band = s.depth > cut[1]! ? 0 : s.depth > cut[0]! ? 1 : 2;
    const key = `${band}|${color}`;
    const list = paths.get(key) ?? [];
    list.push(`M${r(s.x)} ${r(s.y)}h0`);
    paths.set(key, list);
  }
  const cloud = [...paths.entries()].sort(([a], [b]) => a.localeCompare(b));

  const mergedIds = new Set(data.merged.map((m) => m.xyz.join(",")));
  const singles = data.objects.filter((o) => !mergedIds.has(o.join(","))).flatMap((o) => p(o) ?? []);

  return (
    <svg
      viewBox={box}
      preserveAspectRatio="xMidYMid meet"
      className="h-full w-full"
      role="img"
      aria-label={`One FruitNeRF apple tree in 3D with its ${data.photos} photos placed where they were taken. Sightlines join photos to the ${data.merged.length} apples seen more than once; ${data.unique} apples are counted in all.`}
    >
      <defs>
        <radialGradient id="still-halo">
          <stop offset="0" stopColor="#34d399" stopOpacity="0.55" />
          <stop offset="1" stopColor="#34d399" stopOpacity="0" />
        </radialGradient>
      </defs>
      <g fill="none" strokeLinecap="round">
        {cloud.map(([key, d]) => {
          const [band, color] = key.split("|");
          const b = BANDS[Number(band)]!;
          return <path key={key} d={d.join("")} stroke={color} strokeWidth={b.width} strokeOpacity={b.opacity} />;
        })}
      </g>
      <g fill="#cbd5e1" fillOpacity="0.5">
        {singles.map((s, i) => (
          <circle key={i} cx={r(s.x)} cy={r(s.y)} r="1.9" />
        ))}
      </g>
      <g stroke="#34d399" strokeOpacity="0.5" strokeWidth="1">
        {data.merged.flatMap((m) =>
          m.views.map((v) => {
            const a = byView.get(v)?.c;
            const b = p(m.xyz);
            return a && b && <line key={`${m.id}-${v}`} x1={r(a.x)} y1={r(a.y)} x2={r(b.x)} y2={r(b.y)} />;
          }),
        )}
      </g>
      {cams.map((cam) => {
        const c = cam.c;
        if (!c || cam.corners.some((q) => !q)) return null;
        const [tl, tr, br, bl] = cam.corners.map((x) => x!) as [typeof c, typeof c, typeof c, typeof c];
        const thumb = data.thumbs[cam.view];
        // Affine fit of the unit square to the projected image plane (close enough at this frustum size).
        const m = [tr.x - tl.x, tr.y - tl.y, bl.x - tl.x, bl.y - tl.y, tl.x, tl.y].map((v) => Math.round(v * 100) / 100).join(" ");
        return (
          <g key={cam.view}>
            {thumb && <image href={thumb} x="0" y="0" width="1" height="1" preserveAspectRatio="none" opacity="0.92" transform={`matrix(${m})`} />}
            <path
              d={`M${[tl, tr, br, bl].map((x) => `${r(x.x)} ${r(x.y)}`).join("L")}Z ${[tl, tr, br, bl].map((x) => `M${r(c.x)} ${r(c.y)}L${r(x.x)} ${r(x.y)}`).join("")}`}
              fill="none"
              stroke="#cbd5e1"
              strokeOpacity="0.6"
              strokeWidth="1"
            />
            <circle cx={r(c.x)} cy={r(c.y)} r="1.8" fill="#8eaeff" />
          </g>
        );
      })}
      <g>
        {data.merged.map((m) => {
          const s = p(m.xyz);
          return (
            s && (
              <g key={m.id}>
                <circle cx={r(s.x)} cy={r(s.y)} r="14" fill="url(#still-halo)" />
                <circle cx={r(s.x)} cy={r(s.y)} r="5" fill="#34d399" stroke="#05070d" strokeWidth="2" />
              </g>
            )
          );
        })}
      </g>
    </svg>
  );
}
