/**
 * The home page's "sheet" pieces, drawn on the server from the real demo run (lib/hero/stage):
 * a contact sheet of the 12 photos with china-marker loops at the true pixel position of one object,
 * a plan view of where the 12 photos were taken, and the triangulation sketch.
 */
import { sceneFrame } from "@/lib/result-view/model";
import type { StageData } from "@/lib/hero/stage";

type Pt = [number, number];

/** A small deterministic generator so every loop wobbles differently but renders the same each time. */
function rand(seed: number) {
  let t = seed * 2654435761;
  return () => {
    t = (t + 0x6d2b79f5) | 0;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * A hand-drawn china-marker loop around (cx, cy): slightly egg-shaped, a little tilted, and drawn
 * a bit more than once round so the end overshoots the start, the way a quick loop does.
 */
export function loopPath(cx: number, cy: number, r: number, seed: number): string {
  const rnd = rand(seed);
  const tilt = (rnd() - 0.5) * 0.6;
  const stretch = 1.08 + rnd() * 0.18;
  const start = rnd() * Math.PI * 2;
  const sweep = Math.PI * 2 + 0.55 + rnd() * 0.35;
  const n = 36;
  const pts: Pt[] = [];
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const a = start - t * sweep;
    // Radius grows a touch along the stroke so the overshoot does not land on the start.
    const rr = r * (1 + 0.07 * Math.sin(3 * a + seed) + 0.1 * t);
    const x = Math.cos(a) * rr * stretch;
    const y = Math.sin(a) * rr;
    pts.push([cx + x * Math.cos(tilt) - y * Math.sin(tilt), cy + x * Math.sin(tilt) + y * Math.cos(tilt)]);
  }
  // Smooth through the points with Catmull-Rom segments.
  let d = `M${pts[0]![0].toFixed(1)} ${pts[0]![1].toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)]!;
    const p1 = pts[i]!;
    const p2 = pts[i + 1]!;
    const p3 = pts[Math.min(pts.length - 1, i + 2)]!;
    const c1: Pt = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6];
    const c2: Pt = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
    d += ` C${c1[0].toFixed(1)} ${c1[1].toFixed(1)} ${c2[0].toFixed(1)} ${c2[1].toFixed(1)} ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`;
  }
  return d;
}

/** A struck-out mark: one quick diagonal through the loop. */
function strikePath(cx: number, cy: number, r: number): string {
  return `M${(cx - r * 1.5).toFixed(1)} ${(cy + r * 1.25).toFixed(1)} Q${cx.toFixed(1)} ${(cy + r * 0.1).toFixed(1)} ${(cx + r * 1.6).toFixed(1)} ${(cy - r * 1.3).toFixed(1)}`;
}

/** A stable number from a detection id, to seed its loop. */
const seedOf = (id: string, salt: number) => [...id].reduce((h, ch) => (h * 31 + ch.charCodeAt(0)) | 0, salt) >>> 0;

interface Mark {
  view: number;
  uv: Pt;
  kind: "kept" | "refused";
  seed: number;
}

/**
 * The object the sheet circles. Among merged objects (seen in 2+ photos), prefer one whose closest
 * refused sighting is in a different photo, with every mark well inside its frame so the loops read
 * clearly at contact-sheet size; then the lowest mean error. Chosen from the data, not by hand.
 */
export function sheetSubject(stage: StageData) {
  const size = (v: number) => {
    const c = stage.cameras.find((x) => x.view === v);
    return [c?.width ?? 518, c?.height ?? 350] as const;
  };
  const inset = (v: number, uv: Pt) => {
    const [W, H] = size(v);
    return Math.min(uv[0] / W, 1 - uv[0] / W, uv[1] / H, 1 - uv[1] / H);
  };
  let best: { score: number; proof: StageData["proofs"][number]; marks: Mark[]; refusal?: StageData["proofs"][number]["refusals"][number] } | null = null;
  for (const proof of Object.values(stage.proofs)) {
    if (proof.views.length < 2) continue;
    const marks: Mark[] = [];
    for (const o of proof.observations) {
      const uv = stage.uv[o.det];
      if (uv) marks.push({ view: o.view, uv, kind: "kept", seed: seedOf(o.det, 7) });
    }
    if (marks.length < 2) continue;
    const kept = new Set(marks.map((m) => m.view));
    const refusal = proof.refusals.find((r) => !kept.has(r.otherView) && stage.uv[r.other] && inset(r.otherView, stage.uv[r.other]!) > 0.12);
    if (refusal) marks.push({ view: refusal.otherView, uv: stage.uv[refusal.other]!, kind: "refused", seed: seedOf(refusal.other, 3) });
    const margin = Math.min(...marks.map((m) => inset(m.view, m.uv)));
    if (margin < 0.12) continue;
    const score = (refusal ? 10 : 0) + margin * 4 - (proof.meanErrorPx ?? 9) / 10;
    if (!best || score > best.score) best = { score, proof, marks, refusal };
  }
  if (!best) return null;
  best.marks.sort((a, b) => a.view - b.view);
  return { proof: best.proof, marks: best.marks, refusal: best.refusal };
}

export function ContactSheet({ stage }: { stage: StageData }) {
  const subject = sheetSubject(stage);
  const cam = (v: number) => stage.cameras.find((c) => c.view === v);
  const src = (v: number) => (stage.photoBase ? `${stage.photoBase}/${stage.frames[v]}.webp` : `${stage.base}/thumbs/${stage.frames[v]}.jpg`);
  const views = stage.frames.map((_, i) => i);
  const strips = [views.slice(0, 6), views.slice(6, 12)];

  return (
    <div className="contact" data-testid="contact-sheet">
      {strips.map((strip, s) => (
        <div key={s}>
          <div aria-hidden className="film-sprockets" />
          <ol className="contact-strip" start={strip[0]! + 1}>
            {strip.map((v) => {
              const c = cam(v);
              const W = c?.width ?? 518;
              const H = c?.height ?? 350;
              const marks = subject?.marks.filter((m) => m.view === v) ?? [];
              const r = W * 0.075;
              return (
                <li key={v} className="contact-cell" data-marked={marks.length > 0 || undefined}>
                  <div className="contact-frame">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={src(v)} alt={`Photo ${v + 1} of ${stage.frames.length}`} width={W} height={H} loading="lazy" decoding="async" />
                  {marks.length > 0 && (
                    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden>
                      {marks.map((m) => (
                        <g key={`${m.kind}-${m.seed}`} data-mark={m.kind}>
                          <path className="marker-loop" d={loopPath(m.uv[0], m.uv[1], r, m.seed)} />
                          {m.kind === "refused" && <path className="marker-loop" d={strikePath(m.uv[0], m.uv[1], r)} />}
                        </g>
                      ))}
                    </svg>
                  )}
                  </div>
                  <p aria-hidden className="contact-edge">
                    <span>&#9656;{v + 1}</span>
                    <span className="opacity-70">{v + 1}A</span>
                  </p>
                </li>
              );
            })}
          </ol>
          <div aria-hidden className="film-sprockets" />
        </div>
      ))}
    </div>
  );
}

/** Step 1: where the 12 photos were taken, seen from above, around the counted objects. */
export function CapturePlan({ stage }: { stage: StageData }) {
  const { side, back } = sceneFrame(stage.cameras);
  const dot = (p: readonly number[], a: readonly number[]) => p[0]! * a[0]! + p[1]! * a[1]! + p[2]! * a[2]!;
  const objs = stage.markers.map((m) => [dot(m.xyz, side), dot(m.xyz, back)] as Pt);
  const cams = stage.cameras.map((c) => ({ view: c.view, p: [dot(c.center, side), dot(c.center, back)] as Pt, f: [dot(c.forward, side), dot(c.forward, back)] as Pt }));
  const all = [...objs, ...cams.map((c) => c.p)];
  const xs = all.map((p) => p[0]);
  const ys = all.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const W = 320;
  const H = 180;
  const pad = 22;
  const k = Math.min((W - 2 * pad) / (x1 - x0 || 1), (H - 2 * pad) / (y1 - y0 || 1));
  const ox = (W - (x1 - x0) * k) / 2;
  const oy = (H - (y1 - y0) * k) / 2;
  const at = (p: Pt): Pt => [ox + (p[0] - x0) * k, oy + (p[1] - y0) * k];

  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Plan view: ${stage.cameras.length} photo positions around ${stage.markers.length} counted objects`} className="h-full w-full">
      {objs.map((p, i) => {
        const [x, y] = at(p);
        return <circle key={i} cx={x} cy={y} r={1.6} fill="var(--ink)" fillOpacity={0.55} />;
      })}
      {cams.map((c) => {
        const [x, y] = at(c.p);
        const len = Math.hypot(c.f[0], c.f[1]) || 1;
        const fx = c.f[0] / len;
        const fy = c.f[1] / len;
        // A small wedge pointing where the camera looked.
        const spread = 0.42;
        const L = 13;
        const a = [x + L * (fx * Math.cos(spread) - fy * Math.sin(spread)), y + L * (fx * Math.sin(spread) + fy * Math.cos(spread))];
        const b = [x + L * (fx * Math.cos(-spread) - fy * Math.sin(-spread)), y + L * (fx * Math.sin(-spread) + fy * Math.cos(-spread))];
        return (
          <g key={c.view}>
            <path d={`M${x} ${y} L${a[0]} ${a[1]} L${b[0]} ${b[1]} Z`} fill="var(--ink)" fillOpacity={0.12} stroke="var(--ink)" strokeWidth={1} strokeLinejoin="round" />
            <text x={x - fx * 9} y={y - fy * 9 + 3.5} textAnchor="middle" fontSize={9.5} fontWeight={650} fill="var(--ink-2)" style={{ fontStretch: "75%" }}>
              {c.view + 1}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/** Step 2: two photos, one sightline each, meeting at the object; a refused candidate that misses. */
export function TriangulateSketch({ errorPx, refusedPx }: { errorPx: string; refusedPx: string | null }) {
  return (
    <svg viewBox="0 0 320 180" aria-hidden className="h-full w-full">
      <path d="M30 70 L92 50 L92 128 L30 148 Z" fill="var(--surface-1)" stroke="var(--ink)" strokeWidth="1.2" />
      <path d="M228 50 L290 70 L290 148 L228 128 Z" fill="var(--surface-1)" stroke="var(--ink)" strokeWidth="1.2" />
      <line x1="232" y1="76" x2="286" y2="122" stroke="var(--ink-2)" strokeDasharray="3 3" />
      <line x1="6" y1="112" x2="160" y2="44" stroke="var(--ink)" strokeWidth="1.4" />
      <line x1="314" y1="112" x2="160" y2="44" stroke="var(--ink)" strokeWidth="1.4" />
      <circle cx="61" cy="98" r="3" fill="var(--ink)" />
      <circle cx="259" cy="98" r="3" fill="var(--ink)" />
      <line x1="314" y1="112" x2="200" y2="18" stroke="var(--coral)" strokeWidth="1.3" strokeDasharray="5 4" />
      <circle cx="200" cy="18" r="3.2" fill="none" stroke="var(--coral)" strokeWidth="1.3" />
      <path className="marker-loop" d={loopPath(160, 44, 11, 5)} />
      <text x="160" y="80" textAnchor="middle" fontSize="12" fontWeight={650} fill="var(--ink)" className="tabular">
        {errorPx}
      </text>
      {refusedPx && (
        <text x="214" y="22" fontSize="11" fontWeight={600} fill="var(--coral)" className="tabular">
          refused, {refusedPx}
        </text>
      )}
      <text x="61" y="168" textAnchor="middle" fontSize="11" fill="var(--ink-2)" style={{ fontStretch: "87.5%" }}>
        photo A
      </text>
      <text x="259" y="168" textAnchor="middle" fontSize="11" fill="var(--ink-2)" style={{ fontStretch: "87.5%" }}>
        photo B
      </text>
    </svg>
  );
}
